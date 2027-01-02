"""Late bufferization of 5-op Value-Level SSA IR into verified `ir.Function`.

Key guarantees:
* **View-across-mutation & Copy-On-Write (COW)**:
  Exact backward liveness analysis with `SliceView.view_of` ancestor
  propagation decides for every functional update (`SetItem`, `SetSlice`,
  `ssa.Scatter`) whether the base buffer can be reused **in-place** (zero
  extra allocation when the prior SSA version and all views rooted in it are
  dead and the backing buffer is writable) or requires a minimal **copy-on-write**
  allocation (when an earlier SSA value or view is still live past the mutation
  or the base is a read-only input parameter).
* **5-op lowering**:
  - `ssa.Map` -> `Alloc` + `IndexMap`
  - `ssa.Reduce` -> `IndexReduce` (preserving `Fold` + `Carry` + `where`)
  - `ssa.Recur` -> `IndexScan` when `rank == 1` and `offsets == ((-1,),)`,
    else `IndexWavefront` (negating causal offsets back to positive
    predecessor step vectors, preserving multi-field DP, boundaries, and band)
  - `ssa.Expand` -> `IndexFilter` when `is_filter=True`, else `IndexExpand`
    (preserving exact `offsets` and `total`)
  - `ssa.Scatter` -> `IndexScatter` (forcing `parallel=False` whenever
    `ordered=True` or `op == "assign"`)
"""

from __future__ import annotations

from dataclasses import dataclass

from ..ndtypes import BufType, Int64, ScalarType
from ..syntax import ir, ops
from . import ir as ssa
from .analysis import rebuild_index_scatter
from .ir import (
  SetItem,
  SetSlice,
  SliceView,
  TensorGet,
  TensorType,
  ssa_stmt_reads,
  walk_ssa_expr,
  walk_ssa_stmts,
)


def _const_int(e: ir.Expr) -> int | None:
  if isinstance(e, ir.Const) and isinstance(e.value, int) and not isinstance(e.value, bool):
    return int(e.value)
  return None


def _slices_statically_disjoint(
  starts1: tuple[ir.Expr, ...],
  stops1: tuple[ir.Expr, ...],
  steps1: tuple[ir.Expr, ...],
  starts2: tuple[ir.Expr, ...],
  stops2: tuple[ir.Expr, ...],
  steps2: tuple[ir.Expr, ...],
) -> bool:
  """Return True iff two slices over the same base are statically proven strictly disjoint."""
  if len(starts1) != len(starts2):
    return False
  for a1, b1, t1, a2, b2, t2 in zip(starts1, stops1, steps1, starts2, stops2, steps2):
    ca1, cb1, ct1 = _const_int(a1), _const_int(b1), _const_int(t1)
    ca2, cb2, ct2 = _const_int(a2), _const_int(b2), _const_int(t2)
    if None in (ca1, cb1, ct1, ca2, cb2, ct2):
      continue
    assert ca1 is not None and cb1 is not None and ct1 is not None
    assert ca2 is not None and cb2 is not None and ct2 is not None
    if ct1 <= 0 or ct2 <= 0:
      continue
    if ca1 >= cb1 or ca2 >= cb2:
      return True
    last1 = ca1 + ((cb1 - ca1 - 1) // ct1) * ct1
    last2 = ca2 + ((cb2 - ca2 - 1) // ct2) * ct2
    if last1 < ca2 or last2 < ca1:
      return True
  return False


def _is_const(e: ir.Expr, val: int) -> bool:
  return isinstance(e, ir.Const) and e.value == val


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


def _flat_size(shape: tuple[ir.Expr, ...]) -> ir.Expr:
  if not shape:
    return ops.ONE
  acc = shape[0]
  for d in shape[1:]:
    acc = ops.imul(acc, d)
  return acc


def _expr_eq_comm(a: ir.Expr, b: ir.Expr) -> bool:
  if _expr_eq(a, b):
    return True
  if isinstance(a, ir.Prim) and isinstance(b, ir.Prim) and a.op == b.op and a.op in ("mul", "add"):
    if len(a.args) == 2 and len(b.args) == 2:
      return (_expr_eq_comm(a.args[0], b.args[0]) and _expr_eq_comm(a.args[1], b.args[1])) or (
        _expr_eq_comm(a.args[0], b.args[1]) and _expr_eq_comm(a.args[1], b.args[0])
      )
  return False


def _expr_eq_comm_eq(a: ir.Expr, b: ir.Expr, eq_map: dict[int, int] | None = None) -> bool:
  if eq_map:
    if isinstance(a, ir.Var) and isinstance(b, ir.Var):
      ua, ub = a.uid, b.uid
      while eq_map.get(ua, ua) != ua:
        ua = eq_map[ua]
      while eq_map.get(ub, ub) != ub:
        ub = eq_map[ub]
      if ua == ub:
        return True
  return _expr_eq_comm(a, b)


def _mul_factors(e: ir.Expr, defs: dict[int, ir.Expr] | None = None, depth: int = 4) -> list[ir.Expr]:
  if defs and depth > 0 and isinstance(e, ir.Var) and e.uid in defs:
    return _mul_factors(defs[e.uid], defs, depth - 1)
  if isinstance(e, ir.Prim) and e.op == "mul" and len(e.args) == 2:
    return _mul_factors(e.args[0], defs, depth) + _mul_factors(e.args[1], defs, depth)
  if _is_const(e, 1):
    return []
  return [e]


def _mul_expr_eq(
  a: ir.Expr,
  b: ir.Expr,
  defs: dict[int, ir.Expr] | None = None,
  eq_map: dict[int, int] | None = None,
) -> bool:
  if _expr_eq_comm_eq(a, b, eq_map):
    return True
  fa = _mul_factors(a, defs)
  fb = _mul_factors(b, defs)
  if len(fa) != len(fb):
    return False
  used = [False] * len(fb)
  for xa in fa:
    found = False
    for j, xb in enumerate(fb):
      if not used[j] and _expr_eq_comm_eq(xa, xb, eq_map):
        used[j] = True
        found = True
        break
    if not found:
      return False
  return True


def _matches_pos_stride(
  div_e: ir.Expr,
  stride_e: ir.Expr,
  defs: dict[int, ir.Expr] | None = None,
  eq_map: dict[int, int] | None = None,
) -> bool:
  if _mul_expr_eq(div_e, stride_e, defs, eq_map):
    return True
  if isinstance(div_e, ir.Prim) and div_e.op == "max" and len(div_e.args) == 2:
    if _is_const(div_e.args[1], 1) and _mul_expr_eq(div_e.args[0], stride_e, defs, eq_map):
      return True
    if _is_const(div_e.args[0], 1) and _mul_expr_eq(div_e.args[1], stride_e, defs, eq_map):
      return True
  return False


def _flatten_distributed_add(e: ir.Expr) -> list[ir.Expr]:
  """Flatten additive terms of `e`, distributing `mul` over `add` so Horner forms
  like `((i * T + j) * C + k)` expand cleanly to `[i * T * C, j * C, k]`."""
  if isinstance(e, ir.Prim) and e.op == "add" and len(e.args) == 2:
    return _flatten_distributed_add(e.args[0]) + _flatten_distributed_add(e.args[1])
  if isinstance(e, ir.Prim) and e.op == "mul" and len(e.args) == 2:
    lhs_terms = _flatten_distributed_add(e.args[0])
    rhs_terms = _flatten_distributed_add(e.args[1])
    if len(lhs_terms) > 1 or len(rhs_terms) > 1:
      if len(lhs_terms) * len(rhs_terms) <= 16:
        out: list[ir.Expr] = []
        for lt in lhs_terms:
          for rt in rhs_terms:
            if not _is_const(lt, 0) and not _is_const(rt, 0):
              out.append(rt if _is_const(lt, 1) else (lt if _is_const(rt, 1) else ops.imul(lt, rt)))
        return out
  if _is_const(e, 0):
    return []
  return [e]


def _simplify_euclidean_scatter_target(
  target: ir.Expr,
  body: list[ir.Stmt],
  indices: tuple[ir.Var, ...],
  shape: tuple[ir.Expr, ...],
  defs: dict[int, ir.Expr] | None = None,
  eq_map: dict[int, int] | None = None,
) -> ir.Expr:
  """Simplify Euclidean reshape/unravel round-trips in a scatter `target` expression
  (e.g. `(si0 * M + si1) // M -> si0` when `0 <= si1 < M`, and `(q * T + (x - q * T)) -> x`)
  so bijective affine targets are recognized cleanly as `IndexMap` / `IndexReduce`."""
  idx_bounds = {iv.uid: dim for iv, dim in zip(indices, shape)}
  local_simp: dict[int, ir.Expr] = {}

  def _flatten_signed(e: ir.Expr, sign: int = 1, depth: int = 0) -> list[tuple[int, ir.Expr]]:
    if depth > 16:
      return [(sign, e)]
    if isinstance(e, ir.Prim) and len(e.args) == 2:
      if e.op == "add":
        return _flatten_signed(e.args[0], sign, depth + 1) + _flatten_signed(e.args[1], sign, depth + 1)
      if e.op == "sub":
        return _flatten_signed(e.args[0], sign, depth + 1) + _flatten_signed(e.args[1], -sign, depth + 1)
    if _is_const(e, 0):
      return []
    return [(sign, e)]

  def _cancel_signed(terms: list[tuple[int, ir.Expr]]) -> ir.Expr:
    pos: list[ir.Expr] = []
    neg: list[ir.Expr] = []
    for sgn, t in terms:
      if _is_const(t, 0):
        continue
      if sgn > 0:
        # Cancel against matching negative term if present
        hit = next((k for k, nt in enumerate(neg) if _mul_expr_eq(t, nt, defs, eq_map)), -1)
        if hit >= 0:
          neg.pop(hit)
        else:
          pos.append(t)
      else:
        hit = next((k for k, pt in enumerate(pos) if _mul_expr_eq(t, pt, defs, eq_map)), -1)
        if hit >= 0:
          pos.pop(hit)
        else:
          neg.append(t)
    acc: ir.Expr | None = None
    for p in pos:
      acc = p if acc is None else ops.iadd(acc, p)
    for n in neg:
      acc = ops.isub(ops.ZERO, n) if acc is None else ops.isub(acc, n)
    return ops.ZERO if acc is None else acc

  def _div_exact_factor(term: ir.Expr, d: ir.Expr) -> ir.Expr | None:
    if _mul_expr_eq(term, d, defs, eq_map):
      return ops.ONE
    factors = _mul_factors(term, None)
    for fi, f in enumerate(factors):
      if _mul_expr_eq(f, d, defs, eq_map):
        rem = [x for k, x in enumerate(factors) if k != fi]
        if not rem:
          return ops.ONE
        res = rem[0]
        for x in rem[1:]:
          res = ops.imul(res, x)
        return res
    return None

  def _simp(e: ir.Expr, depth: int = 0) -> ir.Expr:
    if depth > 24:
      return e
    if isinstance(e, ir.Var) and e.uid in local_simp:
      return local_simp[e.uid]
    if not isinstance(e, ir.Prim):
      return e
    args = tuple(_simp(a, depth + 1) for a in e.args)
    if len(args) == 2 and e.op in ("add", "sub"):
      raw = ir.Prim(e.op, args, e.type)
      return _cancel_signed(_flatten_signed(raw))
    if len(args) == 2 and e.op == "mul":
      a, b = args
      if _is_const(a, 0) or _is_const(b, 0):
        return ops.ZERO
      if _is_const(a, 1):
        return b
      if _is_const(b, 1):
        return a
      return ops.imul(a, b)
    if len(args) == 2 and e.op == "floordiv":
      num, d = args
      signed = _flatten_signed(num)
      if signed and all(sgn > 0 for sgn, _ in signed):
        q_terms: list[ir.Expr] = []
        r_terms: list[ir.Expr] = []
        for _, t in signed:
          qt = _div_exact_factor(t, d)
          if qt is not None:
            q_terms.append(qt)
          else:
            r_terms.append(t)
        if not r_terms or (
          len(r_terms) == 1
          and isinstance(r_terms[0], ir.Var)
          and r_terms[0].uid in idx_bounds
          and _mul_expr_eq(idx_bounds[r_terms[0].uid], d, defs, eq_map)
        ):
          if not q_terms:
            return ops.ZERO
          acc = q_terms[0]
          for qt in q_terms[1:]:
            acc = ops.iadd(acc, qt)
          return acc
      return ir.Prim("floordiv", (num, d), e.type)
    return ir.Prim(e.op, args, e.type)

  for st in body:
    if isinstance(st, ir.Assign) and not isinstance(st.var.type, ir.BufType) and st.var.type.kind in ("i", "u"):
      local_simp[st.var.uid] = _simp(st.value)
  return _simp(target)


def _decompose_bijective_scatter_target(
  target: ir.Expr,
  indices: tuple[ir.Var, ...],
  shape: tuple[ir.Expr, ...],
  dest_size: ir.Expr,
  defs: dict[int, ir.Expr] | None = None,
  eq_map: dict[int, int] | None = None,
) -> tuple[tuple[ir.Var, ...], tuple[ir.Expr, ...], tuple[ir.Var, ...], tuple[ir.Expr, ...]] | None:
  """If `target` is a bijective row-major affine index over a subset of `indices`
  covering `[0, dest_size)` exactly, return `(out_vars, out_shape, red_vars, red_shape)`.
  """
  idx_to_pos = {iv.uid: pos for pos, iv in enumerate(indices)}
  idx_uids = set(idx_to_pos)

  def _uses_any_idx(e: ir.Expr) -> bool:
    return any(isinstance(n, ir.Var) and n.uid in idx_uids for n in ir.walk_expr(e))

  terms = _flatten_distributed_add(target)
  if not terms:
    return None

  # Each additive term must be `idx_var * stride` (or `idx_var` with stride 1)
  matched: list[tuple[ir.Var, ir.Expr, ir.Expr]] = []  # (var, dim, stride)
  seen_uids: set[int] = set()
  for t in terms:
    if isinstance(t, ir.Var) and t.uid in idx_to_pos:
      iv = t
      st_expr: ir.Expr = ops.ONE
    else:
      factors = _mul_factors(t, None)
      iv_found: ir.Var | None = None
      other_factors: list[ir.Expr] = []
      for f in factors:
        if isinstance(f, ir.Var) and f.uid in idx_to_pos and iv_found is None:
          iv_found = f
        elif _uses_any_idx(f):
          return None
        else:
          other_factors.append(f)
      if iv_found is None:
        return None
      iv = iv_found
      if not other_factors:
        st_expr = ops.ONE
      else:
        st_expr = other_factors[0]
        for of in other_factors[1:]:
          st_expr = ops.imul(st_expr, of)
    if iv.uid in seen_uids:
      return None
    seen_uids.add(iv.uid)
    matched.append((iv, shape[idx_to_pos[iv.uid]], st_expr))

  # Peel row-major dimensions right-to-left starting from stride 1
  remaining = list(matched)
  out_vars_rev: list[ir.Var] = []
  out_shape_rev: list[ir.Expr] = []
  expected: ir.Expr = ops.ONE
  while remaining:
    pick_i = -1
    for i, (_, dim_e, st_e) in enumerate(remaining):
      if _mul_expr_eq(st_e, expected, defs, eq_map):
        pick_i = i
        if _is_const(dim_e, 1):
          break
    if pick_i < 0:
      return None
    iv, dim_e, _ = remaining.pop(pick_i)
    out_vars_rev.append(iv)
    out_shape_rev.append(dim_e)
    expected = dim_e if _is_const(expected, 1) else (expected if _is_const(dim_e, 1) else ops.imul(expected, dim_e))

  if not _mul_expr_eq(expected, dest_size, defs, eq_map):
    return None

  out_vars = tuple(reversed(out_vars_rev))
  out_shape = tuple(reversed(out_shape_rev))
  out_uid_set = {v.uid for v in out_vars}
  red_vars = tuple(v for v in indices if v.uid not in out_uid_set)
  red_shape = tuple(shape[pos] for pos, v in enumerate(indices) if v.uid not in out_uid_set)
  return out_vars, out_shape, red_vars, red_shape


def _flat_index(
  offset: ir.Expr,
  coords: tuple[ir.Expr, ...],
  strides: tuple[ir.Expr, ...],
  *,
  shape: tuple[ir.Expr, ...] | None = None,
  defs: dict[int, ir.Expr] | None = None,
) -> ir.Expr:
  # Collapse Euclidean unravel-then-re-ravel on row-major buffers at any adjacent pair:
  # (X // max(d, 1)) * (d * s) + (X % max(d, 1)) * s == X * s whenever strides are row-major
  # (all non-negative products of buffer dimensions; if any dim is 0 the access is unreachable).
  if shape is not None and len(coords) >= 2 and len(coords) == len(strides) == len(shape) and _is_const(strides[-1], 1):
    rm = _row_major_strides(shape)
    if all(_mul_expr_eq(st, r, defs) for st, r in zip(strides, rm)):
      items: list[tuple[ir.Expr, ir.Expr, ir.Expr]] = list(zip(coords, strides, shape))
      collapsed = False
      merged = True
      while merged and len(items) >= 2:
        merged = False
        for p in range(len(items) - 2, -1, -1):
          ck, _st_k, ext_k = items[p]
          cn, st_n, ext_n = items[p + 1]
          if (
            isinstance(ck, ir.Prim)
            and ck.op == "floordiv"
            and len(ck.args) == 2
            and isinstance(cn, ir.Prim)
            and cn.op == "mod"
            and len(cn.args) == 2
            and _expr_eq(ck.args[0], cn.args[0])
            and _expr_eq(ck.args[1], cn.args[1])
            and _matches_pos_stride(ck.args[1], ext_n, defs)
          ):
            new_ext = ext_n if _is_const(ext_k, 1) else (ext_k if _is_const(ext_n, 1) else ops.imul(ext_k, ext_n))
            items[p : p + 2] = [(ck.args[0], st_n, new_ext)]
            collapsed = True
            merged = True
            break
      if collapsed:
        acc: ir.Expr | None = None if _is_const(offset, 0) else offset
        for c, st, _ in items:
          if _is_const(c, 0):
            continue
          term = c if _is_const(st, 1) else ops.imul(c, st)
          acc = term if acc is None else ops.iadd(acc, term)
        return ops.ZERO if acc is None else acc

  acc = None if _is_const(offset, 0) else offset
  for c, st in zip(coords, strides):
    if _is_const(c, 0):
      continue
    term = c if _is_const(st, 1) else ops.imul(c, st)
    acc = term if acc is None else ops.iadd(acc, term)
  return ops.ZERO if acc is None else acc


def _expr_eq(a: ir.Expr, b: ir.Expr) -> bool:
  if a is b:
    return True
  if type(a) is not type(b):
    return False
  if isinstance(a, ir.Const) and isinstance(b, ir.Const):
    return a.value == b.value and a.type == b.type
  if isinstance(a, ir.Var) and isinstance(b, ir.Var):
    return a.uid == b.uid
  if isinstance(a, ir.Prim) and isinstance(b, ir.Prim):
    return a.op == b.op and len(a.args) == len(b.args) and all(_expr_eq(x, y) for x, y in zip(a.args, b.args))
  if isinstance(a, ir.Cast) and isinstance(b, ir.Cast):
    return a.type == b.type and _expr_eq(a.arg, b.arg)
  return False


def _cast_if_needed(e: ir.Expr, target: ScalarType) -> ir.Expr:
  if isinstance(e.type, ScalarType) and e.type.strong is target.strong:
    return e
  return ir.Cast(e, target.strong)


@dataclass(slots=True)
class _BufferBinding:
  buf_var: ir.Var
  offset: ir.Expr
  shape: tuple[ir.Expr, ...]
  strides: tuple[ir.Expr, ...]
  writable: bool = True


# ---------------------------------------------------------------------------
# View-Lineage & Exact Backward Liveness Analysis
# ---------------------------------------------------------------------------


def _build_view_ancestors(fn: ssa.Function) -> dict[int, set[int]]:
  """Map each `SliceView` (and tensor `ssa.Phi`) result uid to all transitive ancestor `ssa.Val` uids it aliases."""
  ancestors: dict[int, set[int]] = {}
  for s in walk_ssa_stmts(fn.body):
    t = type(s)
    if t is SliceView:
      anc = ancestors.setdefault(s.result.uid, set())  # type: ignore[union-attr]
      anc.add(s.base.uid)  # type: ignore[union-attr]
      if s.view_of is not None:  # type: ignore[union-attr]
        anc.add(s.view_of.uid)  # type: ignore[union-attr]
    elif t is ssa.If:
      for p in s.phis:  # type: ignore[union-attr]
        if isinstance(p.result.ty, TensorType):
          anc = ancestors.setdefault(p.result.uid, set())
          for br in (p.then_val, p.else_val):
            if isinstance(br, ssa.Val):
              anc.add(br.uid)
    elif t is ssa.StopGrad:
      if isinstance(s.result.ty, TensorType) and isinstance(s.value, ssa.Val):  # type: ignore[union-attr]
        ancestors.setdefault(s.result.uid, set()).add(s.value.uid)  # type: ignore[union-attr]
    elif t is ssa.Checkpoint:
      for r, y in zip(s.results, s.yields):  # type: ignore[union-attr]
        if isinstance(r.ty, TensorType) and isinstance(y, ssa.Val):
          ancestors.setdefault(r.uid, set()).add(y.uid)
    elif t is ssa.CustomAD:
      for r, y in zip((*s.outputs, *s.residuals), (*s.primal_yields, *s.residual_yields)):  # type: ignore[union-attr]
        if isinstance(r.ty, TensorType) and isinstance(y, ssa.Val):
          ancestors.setdefault(r.uid, set()).add(y.uid)
  if not ancestors:
    return ancestors
  # Transitive closure (required because walk_ssa_stmts visits ssa.If before its arms)
  changed = True
  while changed:
    changed = False
    for uid, anc in ancestors.items():
      extra: set[int] = set()
      for a in anc:
        parent_anc = ancestors.get(a)
        if parent_anc:
          extra.update(parent_anc)
      extra.discard(uid)
      if not extra.issubset(anc):
        anc.update(extra)
        changed = True
  return ancestors


def _collect_ssa_reads_stmt(s: ssa.Stmt) -> set[int]:
  """Collect every `ssa.Val.uid` read anywhere inside `s` (including nested blocks)."""
  reads: set[int] = set()
  val_t = ssa.Val

  def _add_expr(e: ir.Expr) -> None:
    if type(e) is val_t:
      reads.add(e.uid)  # type: ignore[union-attr]
      return
    for node in walk_ssa_expr(e):
      if type(node) is val_t:
        reads.add(node.uid)  # type: ignore[union-attr]

  for sub in walk_ssa_stmts([s]):
    for e in ssa_stmt_reads(sub):
      _add_expr(e)
    t = type(sub)
    if t is ssa.Reduce:
      for f in sub.folds:  # type: ignore[union-attr]
        for st in f.combine:
          for ex in ir.stmt_exprs(st):
            _add_expr(ex)
    elif t is ssa.Recur and sub.scan_fold is not None:  # type: ignore[union-attr]
      for st in sub.scan_fold.combine:  # type: ignore[union-attr]
        for ex in ir.stmt_exprs(st):
          _add_expr(ex)
  return reads


def _compute_block_last_use(
  block: list[ssa.Stmt],
  exit_live_uids: set[int],
  ancestors: dict[int, set[int]],
) -> dict[int, int]:
  """O(N) last-use index map for a block given `exit_live_uids` live at exit."""
  n = len(block)
  last_use: dict[int, int] = {}

  def _mark(uid: int, pos: int) -> None:
    if pos > last_use.get(uid, -1):
      last_use[uid] = pos
    anc_set = ancestors.get(uid)
    if anc_set:
      for anc in anc_set:
        if pos > last_use.get(anc, -1):
          last_use[anc] = pos

  for uid in exit_live_uids:
    _mark(uid, n)
  for k in range(n - 1, -1, -1):
    for uid in _collect_ssa_reads_stmt(block[k]):
      _mark(uid, k)
  return last_use


def _live_after_pos(
  block: list[ssa.Stmt],
  pos: int,
  exit_live: set[int],
) -> set[int]:
  """Exact set of `ssa.Val` uids defined at or before `block[pos]` that are read after `pos`."""
  live = set(exit_live)
  for k in range(len(block) - 1, pos, -1):
    st = block[k]
    for sub in walk_ssa_stmts([st]):
      for dv in ssa.ssa_stmt_defs(sub):
        live.discard(dv.uid)
      if isinstance(sub, (ssa.ForRange, ssa.While)):
        for c in sub.carries:
          live.discard(c.iter_arg.uid)
    live.update(_collect_ssa_reads_stmt(st))
  return live


def _fn_exit_live(fn: ssa.Function) -> set[int]:
  val_t = ssa.Val
  exit_live: set[int] = set()
  for r in fn.results:
    if isinstance(r, ir.ArrayResult):
      for ex in (r.buf, r.offset, *r.shape, *r.strides):
        for node in walk_ssa_expr(ex):
          if type(node) is val_t:
            exit_live.add(node.uid)  # type: ignore[union-attr]
    elif isinstance(r, ir.Expr):
      for node in walk_ssa_expr(r):
        if type(node) is val_t:
          exit_live.add(node.uid)  # type: ignore[union-attr]
  return exit_live


def _compute_last_use(fn: ssa.Function, ancestors: dict[int, set[int]]) -> dict[int, int]:
  """Compute `last_use[uid]` = highest top-level stmt index reading `uid` (or
  `len(fn.body)` if live at function exit), propagated through `ancestors`.

  In strict SSA form, a value `u` defined at or before top-level statement `k`
  is live after `k` iff `last_use.get(u, -1) > k` — exact backward liveness
  in O(N) time and O(N) space without O(N^2) per-statement set copies.
  """
  return _compute_block_last_use(fn.body, _fn_exit_live(fn), ancestors)


# ---------------------------------------------------------------------------
# Bufferizer
# ---------------------------------------------------------------------------


def _loads_inputs_only(fn: ir.Function) -> bool:
  """Prove that no input pointer is written, returned or passed on to another operation."""
  params = {v.uid for v in fn.params if isinstance(v, ir.Var) and isinstance(v.type, BufType)}
  if any(isinstance(v, ir.ArrayParam) for v in fn.params):
    return False

  def escapes(e: ir.Expr) -> bool:
    if isinstance(e, ir.Load):
      return escapes(e.index)
    if isinstance(e, ir.Var):
      return e.uid in params
    return any(escapes(c) for c in ir.children(e))

  if any(not isinstance(v, ir.Var) or v.uid in params for v in fn.results):
    return False
  for st in ir.walk_stmts(fn.body):
    if any(v.uid in params for v in ir.stmt_defs(st)) or any(escapes(e) for e in ir.stmt_exprs(st)):
      return False
  return True


def _runtime_calls_use_local_buffers(block: list[ir.Stmt]) -> bool:
  """Only allow impure runtime calls on buffers allocated earlier in the same block."""
  local: set[int] = set()
  for st in block:
    for expr in ir.stmt_exprs(st):
      for e in ir.walk_expr(expr):
        if isinstance(e, ir.RtCall) and not e.pure:
          buffers = {v.uid for v in ir.walk_expr(e) if isinstance(v, ir.Var) and isinstance(v.type, BufType)}
          if not buffers or not buffers <= local:
            return False
    for child in ir.sub_blocks(st):
      if not _runtime_calls_use_local_buffers(child):
        return False
      local.difference_update(v.uid for sub in ir.walk_stmts(child) for v in ir.stmt_defs(sub))
    local.difference_update(v.uid for v in ir.stmt_defs(st))
    if isinstance(st, ir.Alloc):
      local.add(st.var.uid)
  return True


class _Bufferizer:
  def __init__(self, ssa_fn: ssa.Function, *, preserve_stop_grad: bool = False, is_subfunction: bool = False) -> None:
    self.ssa_fn = ssa_fn
    self.preserve_stop_grad = preserve_stop_grad
    self._is_subfunction = is_subfunction
    self._sub_buf_params_abi: dict[int, tuple[ir.Expr, tuple[ir.Expr, ...], tuple[ir.Expr, ...], bool]] = {}
    self._bufferized_subs: list[ir.Function] = []
    self._top_sub_remap: dict[int, int] = {}
    self._load_only_subs: dict[int, bool] = {}
    has_top_liveness_need = any(
      type(s) in (SetItem, SetSlice, ssa.Scatter, ssa.ForRange, ssa.While, ssa.If, ssa.BridgeToBuf)
      or (
        type(s) is ssa.Map
        and len(s.results) == 1
        and not s.ordered
        and not s.body
        and len(s.yields) == 1
        and type(s.yields[0]) is TensorGet
      )
      for s in ssa_fn.body
    )
    if has_top_liveness_need:
      self.ancestors = _build_view_ancestors(ssa_fn)
      self.exit_live: set[int] | None = _fn_exit_live(ssa_fn)
      self.last_use: dict[int, int] | None = _compute_block_last_use(ssa_fn.body, self.exit_live, self.ancestors)
    else:
      self.ancestors = {}
      self.exit_live = None
      self.last_use = None
    self.fn_scope = ir.Scope("function")
    self._fn_owned_uids: set[int] = set()

    # ssa.Val.uid -> _BufferBinding (for tensor values) or ir.Var (for scalar values)
    self.tensor_bindings: dict[int, _BufferBinding] = {}
    # SliceView result uid -> (root_ssa_uid, starts, stops, steps) for static disjointness checks
    self.slice_specs: dict[int, tuple[int, tuple[ir.Expr, ...], tuple[ir.Expr, ...], tuple[ir.Expr, ...]]] = {}
    self.scalar_vars: dict[int, ir.Var] = {}
    self.const_defs: dict[int, ir.Expr] = {}
    self.dim_eq: dict[int, int] = {}
    self.zero_tensors: set[int] = set()
    self.allocated_buf_uids: set[int] = set()
    self.cow_alloc_count: int = 0
    self.inplace_reuse_count: int = 0

    # Prepare ir.Function parameters
    self.ir_params: list[ir.Var | ir.ArrayParam] = []
    self._init_params()
    if self._is_subfunction:
      self._param_buf_uids: set[int] = {
        p.uid for p in self.ir_params if isinstance(p, ir.Var) and isinstance(p.type, BufType)
      }
      self._non_disjoint_param_uids: set[int] = set(self._param_buf_uids)
    else:
      self._param_buf_uids = {p.buf.uid for p in self.ir_params if isinstance(p, ir.ArrayParam)}
      self._non_disjoint_param_uids = {
        p.buf.uid for p in self.ir_params if isinstance(p, ir.ArrayParam) and not p.disjoint
      }

  def _init_params(self) -> None:
    if self._is_subfunction:
      # Flat-Var ABI for CallSub subfunctions: every param is a scalar or BufType ir.Var.
      # Pass 1: create scalar ir.Var params first so tensor shapes/layouts can lower against them.
      ir_params_flat: list[ir.Var | None] = [None] * len(self.ssa_fn.params)
      for pi, p in enumerate(self.ssa_fn.params):
        if isinstance(p, ssa.Val) and p.is_scalar:
          sv = ir.Var(p.name, p.dtype)
          self.scalar_vars[p.uid] = sv
          ir_params_flat[pi] = sv
        elif isinstance(p, ir.Var) and not isinstance(p.type, BufType):
          ir_params_flat[pi] = p
      # Pass 2: create BufType ir.Var params and register their TensorType _BufferBindings.
      for pi, p in enumerate(self.ssa_fn.params):
        if isinstance(p, ssa.Val) and isinstance(p.ty, TensorType):
          bv = ir.Var(p.name, BufType(p.ty.dtype))
          self.allocated_buf_uids.add(bv.uid)
          ir_params_flat[pi] = bv
          bshape = tuple(self._lower_expr(d) for d in p.ty.shape)
          layout = self.ssa_fn.param_layouts.get(p.uid)
          if layout is not None:
            l_off, l_strides = layout
            off_ir = self._lower_expr(l_off)
            str_ir = tuple(self._lower_expr(se) for se in l_strides)
            is_contig = False
          else:
            off_ir = ops.ZERO
            str_ir = _row_major_strides(bshape)
            is_contig = True
          self.tensor_bindings[p.uid] = _BufferBinding(bv, off_ir, bshape, str_ir, writable=False)
          self._sub_buf_params_abi[pi] = (off_ir, bshape, str_ir, is_contig)
        elif isinstance(p, ir.Var) and isinstance(p.type, BufType):
          self.allocated_buf_uids.add(p.uid)
          ir_params_flat[pi] = p
      self.ir_params = [p for p in ir_params_flat if p is not None]
      return

    if self.ssa_fn.ir_params:
      self.ir_params = list(self.ssa_fn.ir_params)
      for p in self.ir_params:
        if isinstance(p, ir.ArrayParam):
          self.allocated_buf_uids.add(p.buf.uid)
      return

    # Direct ssa.Function construction: turn ssa.Val params into ArrayParam / scalar Var
    # Track already-claimed ir.Var uids so shared symbolic dimensions (e.g. N appearing
    # as both an explicit scalar param and in multiple ArrayParam shapes) are never
    # emitted twice as conflicting C parameter declarations.
    claimed_var_uids: set[int] = set()
    for p in self.ssa_fn.params:
      if isinstance(p, ir.Var):
        claimed_var_uids.add(p.uid)
      elif isinstance(p, ir.ArrayParam):
        claimed_var_uids.add(p.buf.uid)
        for v in (p.offset, *p.shape, *(p.strides or ())):
          if isinstance(v, ir.Var):
            claimed_var_uids.add(v.uid)

    for p in self.ssa_fn.params:
      if isinstance(p, ssa.Val):
        if isinstance(p.ty, TensorType):
          buf = ir.Var(p.name, BufType(p.ty.dtype))
          layout = self.ssa_fn.param_layouts.get(p.uid)
          if layout is not None:
            l_off, l_strides = layout
            off = (
              l_off
              if isinstance(l_off, ir.Var) and l_off.uid not in claimed_var_uids
              else ir.Var(f"{p.name}_off", Int64)
            )
            claimed_var_uids.add(off.uid)
          else:
            off = ir.Var(f"{p.name}_off", Int64)
          shape_vars: list[ir.Var] = []
          bound_shape: list[ir.Expr] = []
          for ax, d in enumerate(p.ty.shape):
            if isinstance(d, ir.Var) and d.uid not in claimed_var_uids:
              shape_vars.append(d)
              claimed_var_uids.add(d.uid)
              bound_shape.append(d)
            else:
              sv_dim = ir.Var(f"{p.name}_n{ax}", Int64)
              shape_vars.append(sv_dim)
              has_ssa_val = any(isinstance(n, ssa.Val) for n in ssa.walk_ssa_expr(d))
              bound_shape.append(sv_dim if has_ssa_val else d)
          bshape_t = tuple(bound_shape)
          if layout is not None:
            l_off, l_strides = layout
            stride_vars: list[ir.Var] = []
            for ax, st_e in enumerate(l_strides):
              if isinstance(st_e, ir.Var) and st_e.uid not in claimed_var_uids:
                stride_vars.append(st_e)
                claimed_var_uids.add(st_e.uid)
              else:
                stride_vars.append(ir.Var(f"{p.name}_s{ax}", Int64))
            ap = ir.ArrayParam(buf, off, tuple(shape_vars), tuple(stride_vars), writes=False, disjoint=False)
            self.ir_params.append(ap)
            self.allocated_buf_uids.add(buf.uid)
            bound_strides = tuple(
              sv_st if any(isinstance(n, ssa.Val) for n in ssa.walk_ssa_expr(st_e)) else st_e
              for st_e, sv_st in zip(l_strides, stride_vars)
            )
            self.tensor_bindings[p.uid] = _BufferBinding(
              buf_var=buf,
              offset=l_off if isinstance(l_off, ir.Expr) else off,
              shape=bshape_t,
              strides=bound_strides,
              writable=False,
            )
          else:
            ap = ir.ArrayParam(buf, off, tuple(shape_vars), None, writes=False, disjoint=False)
            self.ir_params.append(ap)
            self.allocated_buf_uids.add(buf.uid)
            strides = _row_major_strides(bshape_t)
            self.tensor_bindings[p.uid] = _BufferBinding(
              buf_var=buf,
              offset=off,
              shape=bshape_t,
              strides=strides,
              writable=False,
            )
        else:
          v = ir.Var(p.name, p.ty)
          self.ir_params.append(v)
          self.scalar_vars[p.uid] = v
      else:
        self.ir_params.append(p)
        if isinstance(p, ir.ArrayParam):
          self.allocated_buf_uids.add(p.buf.uid)

  def _alloc_buf_var(self, val: ssa.Val, suffix: str = "") -> ir.Var:
    hint = self.ssa_fn.val_to_ir_var.get(val.uid)
    if hint is not None and isinstance(hint.type, BufType) and hint.uid not in self.allocated_buf_uids:
      self.allocated_buf_uids.add(hint.uid)
      return hint
    v = ir.Var(f"{val.name}{suffix}", BufType(val.dtype))
    self.allocated_buf_uids.add(v.uid)
    return v

  def _scalar_var(self, val: ssa.Val, preferred: ir.Var | None = None) -> ir.Var:
    if val.uid in self.scalar_vars:
      return self.scalar_vars[val.uid]
    if preferred is not None:
      self.scalar_vars[val.uid] = preferred
      return preferred
    hint = self.ssa_fn.val_to_ir_var.get(val.uid)
    if hint is not None and not isinstance(hint.type, BufType):
      self.scalar_vars[val.uid] = hint
      return hint
    v = ir.Var(val.name, val.dtype)
    self.scalar_vars[val.uid] = v
    return v

  def _lower_expr(self, e: ir.Expr) -> ir.Expr:
    t = type(e)
    if t is ir.Const or t is ir.Var or t is ir.Null:
      return e
    if t is TensorGet:
      b = self.tensor_bindings[e.tensor.uid]  # type: ignore[union-attr]
      coords = tuple(self._lower_expr(c) for c in e.coords)  # type: ignore[union-attr]
      idx = _flat_index(b.offset, coords, b.strides, shape=b.shape, defs=self.const_defs)
      return ir.Load(b.buf_var, idx)
    if t is ssa.Val:
      uid = e.uid  # type: ignore[union-attr]
      sv = self.scalar_vars.get(uid)
      if sv is not None:
        return sv
      tb = self.tensor_bindings.get(uid)
      if tb is not None:
        return tb.buf_var
      return self._scalar_var(e)  # type: ignore[arg-type]
    if t is ir.Prim:
      old_args = e.args  # type: ignore[union-attr]
      new_args = tuple(self._lower_expr(a) for a in old_args)
      if all(a is b for a, b in zip(new_args, old_args)):
        return e
      return ir.Prim(e.op, new_args, e.type)  # type: ignore[union-attr]
    if t is ir.Cast:
      arg = self._lower_expr(e.arg)  # type: ignore[union-attr]
      return e if arg is e.arg else ir.Cast(arg, e.type)  # type: ignore[union-attr]
    if t is ir.Load:
      idx = self._lower_expr(e.index)  # type: ignore[union-attr]
      return e if idx is e.index else ir.Load(e.buf, idx)  # type: ignore[union-attr]
    if t is ir.RtCall:
      old_args = e.args  # type: ignore[union-attr]
      new_args = tuple(self._lower_expr(a) for a in old_args)
      if all(a is b for a, b in zip(new_args, old_args)):
        return e
      return ir.RtCall(e.name, new_args, e.type, e.pure)  # type: ignore[union-attr]
    return e

  def _lower_legacy_stmt(self, s: ir.Stmt) -> ir.Stmt:
    """Lower any ssa.Val expressions embedded inside an `ssa.LegacyStmt` back to pure `ir.Expr`."""
    lx = self._lower_expr
    if isinstance(s, ir.Assign):
      return ir.Assign(s.var, lx(s.value))
    if isinstance(s, ir.Store):
      return ir.Store(s.buf, lx(s.index), lx(s.value), s.atomic)
    if isinstance(s, ir.Check):
      return ir.Check(lx(s.cond), s.err, tuple(lx(a) for a in s.args))
    if isinstance(s, ir.If):
      return ir.If(
        lx(s.cond),
        [self._lower_legacy_stmt(t) for t in s.then],
        [self._lower_legacy_stmt(t) for t in s.orelse],
      )
    if isinstance(s, ir.ForRange):
      return ir.ForRange(
        s.var,
        lx(s.start),
        lx(s.stop),
        lx(s.step),
        [self._lower_legacy_stmt(t) for t in s.body],
        s.scope,
        s.simd,
        s.reduction,
      )
    if isinstance(s, ir.While):
      return ir.While([self._lower_legacy_stmt(t) for t in s.body], s.scope)
    if isinstance(s, ir.Alloc):
      if s.var.uid not in self.allocated_buf_uids:
        self.allocated_buf_uids.add(s.var.uid)
      return ir.Alloc(s.var, lx(s.count), s.zero, s.stack)
    if isinstance(s, ir.IndexMap):
      return ir.IndexMap(
        tuple(lx(d) for d in s.shape),
        s.index,
        [self._lower_legacy_stmt(t) for t in s.body],
        s.scope,
        s.ordered,
        s.parallel,
        s.loc,
        warp_reduce=s.warp_reduce,
        schedule=s.schedule,
        column_reduce=s.column_reduce,
        schedule_hint=self._lower_tile_hint(s.schedule_hint),
      )
    if isinstance(s, ir.IndexReduce):
      return ir.IndexReduce(
        tuple(lx(d) for d in s.shape),
        s.index,
        [self._lower_legacy_stmt(t) for t in s.body],
        [self._lower_fold(f) for f in s.folds],
        s.scope,
        s.home,
        s.parallel,
        s.loc,
        [self._lower_legacy_stmt(t) for t in s.pre],
        None if s.where is None else lx(s.where),
        schedule=s.schedule,
        schedule_hint=self._lower_tile_hint(s.schedule_hint),
      )
    if isinstance(s, ir.IndexScatter):
      return rebuild_index_scatter(
        s,
        subst_expr=lx,
        subst_buf=lambda b: b,
        subst_stmt=self._lower_legacy_stmt,
        subst_fold=self._lower_fold,
        schedule_hint=self._lower_tile_hint(s.schedule_hint),
      )
    if isinstance(s, ir.IndexScan):
      return ir.IndexScan(
        lx(s.n),
        s.index,
        [self._lower_legacy_stmt(t) for t in s.body],
        self._lower_fold(s.fold),
        [self._lower_legacy_stmt(t) for t in s.emit],
        s.scope,
        s.parallel,
        s.loc,
        schedule=s.schedule,
        schedule_hint=self._lower_tile_hint(s.schedule_hint),
      )
    if isinstance(s, ir.IndexFilter):
      return ir.IndexFilter(
        lx(s.n),
        s.index,
        [self._lower_legacy_stmt(t) for t in s.body],
        lx(s.keep),
        s.out,
        s.count,
        s.scope,
        s.parallel,
        s.loc,
        schedule=s.schedule,
        schedule_hint=self._lower_tile_hint(s.schedule_hint),
      )
    if isinstance(s, ir.IndexExpand):
      return ir.IndexExpand(
        lx(s.n),
        s.index,
        [self._lower_legacy_stmt(t) for t in s.count_body],
        lx(s.count),
        s.emit_index,
        [self._lower_legacy_stmt(t) for t in s.emit_body],
        [(b, lx(v)) for b, v in s.values],
        s.offsets,
        s.total,
        s.count_scope,
        s.emit_scope,
        s.parallel,
        s.loc,
        schedule=s.schedule,
        schedule_hint=self._lower_tile_hint(s.schedule_hint),
      )
    if isinstance(s, ir.IndexWavefront):
      return ir.IndexWavefront(
        tuple(lx(d) for d in s.shape),
        s.coords,
        s.offsets,
        s.predecessors,
        tuple(tuple(lx(e) for e in grp) for grp in s.boundaries),
        tuple(lx(e) for e in s.initial),
        [self._lower_legacy_stmt(t) for t in s.body],
        tuple(lx(e) for e in s.next_vals),
        s.results,
        s.scope,
        s.normal,
        s.legacy_edges,
        None if s.band is None else lx(s.band),
        s.track_max,
        s.max_val,
        s.best_i,
        s.best_j,
        s.loc,
        schedule=s.schedule,
        schedule_hint=self._lower_tile_hint(s.schedule_hint),
      )
    if isinstance(s, ir.CallSub):
      return ir.CallSub(s.sub_idx, tuple(lx(a) for a in s.args), s.outs, s.slot_base)
    if isinstance(s, ir.Incref):
      return ir.Incref(lx(s.buf))
    if isinstance(s, ir.ParLoop):
      return ir.ParLoop(
        lx(s.total),
        lx(s.nchunks),
        s.chunk,
        s.start,
        s.stop,
        [self._lower_legacy_stmt(t) for t in s.body],
        s.scope,
        s.kind,
        s.loc,
        s.heavy,
        None if s.work is None else lx(s.work),
        s.shared_tile,
        s.monoidal_tile,
        s.warp_reduce,
        s.column_reduce,
      )
    if isinstance(s, ir.IndexTile):

      def _lower_stage(st: ir.TileStage) -> ir.TileStage:
        return ir.TileStage(
          st.buf,
          tuple(lx(d) for d in st.shape),
          st.index,
          [self._lower_legacy_stmt(t) for t in st.body],
          lx(st.value),
          st.scope,
        )

      new_stages = [_lower_stage(st) for st in s.stages]
      mt = s.monoidal_tile
      if mt is not None:
        mt = ir.MonoidalTilePlan(
          kind=mt.kind,
          elt=mt.elt,
          batch_shape=tuple(lx(d) for d in mt.batch_shape),
          batch_index=mt.batch_index,
          m_dim=lx(mt.m_dim),
          n_dim=lx(mt.n_dim),
          k_dim=lx(mt.k_dim),
          d_dim=None if mt.d_dim is None else lx(mt.d_dim),
          stages={k: _lower_stage(st) for k, st in mt.stages.items()},
          score_op=mt.score_op,
          score_scale=None if mt.score_scale is None else lx(mt.score_scale),
          mask_cond=None if mt.mask_cond is None else lx(mt.mask_cond),
          mask_index_vars=mt.mask_index_vars,
          mask_buf=mt.mask_buf if mt.mask_buf is None or not isinstance(lx(mt.mask_buf), ir.Var) else lx(mt.mask_buf),  # type: ignore[arg-type]
          mask_index=None if mt.mask_index is None else lx(mt.mask_index),
          mask_fill=None if mt.mask_fill is None else lx(mt.mask_fill),
          tile_false_guard=None if mt.tile_false_guard is None else lx(mt.tile_false_guard),
          tile_true_guard=None if mt.tile_true_guard is None else lx(mt.tile_true_guard),
          tile_origin_vars=mt.tile_origin_vars,
          out_bufs={k: (lx(v) if isinstance(lx(v), ir.Var) else v) for k, v in mt.out_bufs.items()},  # type: ignore[misc]
          aux_exprs={k: lx(v) for k, v in mt.aux_exprs.items()},
          split_k=mt.split_k,
        )
      return ir.IndexTile(
        tuple(lx(d) for d in s.shape),
        tuple(None if d is None else lx(d) for d in s.tile_shape),
        s.origin,
        s.extent,
        new_stages,
        [self._lower_legacy_stmt(t) for t in s.body],
        s.scope,
        s.level,
        s.parallel,
        s.loc,
        s.shared_tile,
        mt,
        s.schedule,
      )
    return s

  def _lower_tile_hint(self, hint: object | None) -> ssa.IndexTileHint | None:
    if not isinstance(hint, ssa.IndexTileHint):
      return None
    lowered_tile = tuple(self._lower_expr(t) if isinstance(t, ir.Expr) else t for t in hint.tile_shape)
    return ssa.IndexTileHint(tile_shape=lowered_tile, stages=hint.stages, monoidal_tile=hint.monoidal_tile)

  def _lower_fold(self, f: ir.Fold) -> ir.Fold:
    lx = self._lower_expr
    new_combine = [self._lower_legacy_stmt(st) for st in f.combine]
    new_carries = [
      ir.Carry(
        result=c.result,
        value=lx(c.value),
        a=c.a,
        b=c.b,
        combined=lx(c.combined),
        init=None if c.init is None else lx(c.init),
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
      init=None if f.init is None else lx(f.init),
      op=f.op,
      empty=f.empty,
      carries=new_carries,
    )

  def _emit_copy_tensor(
    self,
    src: _BufferBinding,
    dst_buf: ir.Var,
    dst_offset: ir.Expr,
    dst_strides: tuple[ir.Expr, ...],
    scope: ir.Scope,
    out: list[ir.Stmt],
  ) -> None:
    """Emit an `ir.IndexMap` copying all elements of `src` into `dst_buf`."""
    rank = len(src.shape)
    if rank == 0:
      val = _cast_if_needed(ir.Load(src.buf_var, src.offset), dst_buf.type.elt)
      out.append(ir.Store(dst_buf, dst_offset, val))
      return
    indices = tuple(ir.Var(f"cp_i{k}", Int64) for k in range(rank))
    src_idx = _flat_index(src.offset, indices, src.strides)
    dst_idx = _flat_index(dst_offset, indices, dst_strides)
    val = _cast_if_needed(ir.Load(src.buf_var, src_idx), dst_buf.type.elt)
    cp_scope = ir.Scope("map", parent=scope)
    out.append(
      ir.IndexMap(src.shape, indices, [ir.Store(dst_buf, dst_idx, val)], cp_scope, ordered=False, parallel=True)
    )

  def _prepare_mutated_binding(
    self,
    base: ssa.Val,
    result: ssa.Val,
    stmt_idx: int | None,
    scope: ir.Scope,
    out: list[ir.Stmt],
    *,
    force_cow: bool = False,
    last_use_map: dict[int, int] | None = None,
  ) -> _BufferBinding:
    """Implement the View-Across-Mutation / Copy-On-Write buffer reuse rule.

    Reuses `base`'s buffer **in-place** iff:
      1. `not force_cow` (no overlapping self-read on `base` during the update),
      2. `base` (and every `SliceView` rooted in `base`) has NO live
         consumer after this statement (`last_use.get(base.uid, -1) <= stmt_idx`), AND
      3. `base`'s backing buffer is writable (not a read-only input param).
    Otherwise allocates a fresh buffer and copies `base` into it before mutation.
    """
    base_b = self.tensor_bindings[base.uid]
    lu = self.last_use if last_use_map is None else last_use_map
    can_reuse_inplace = (
      (not force_cow)
      and base_b.writable
      and lu is not None
      and stmt_idx is not None
      and (lu.get(base.uid, -1) <= stmt_idx)
    )
    if can_reuse_inplace:
      self.inplace_reuse_count += 1
      self.tensor_bindings[result.uid] = _BufferBinding(
        buf_var=base_b.buf_var,
        offset=base_b.offset,
        shape=base_b.shape,
        strides=base_b.strides,
        writable=True,
      )
      return self.tensor_bindings[result.uid]

    # Copy-on-write: allocate a fresh owned buffer and copy base into it
    self.cow_alloc_count += 1
    assert isinstance(result.ty, TensorType)
    shape = tuple(self._lower_expr(d) for d in result.ty.shape)
    strides = _row_major_strides(shape)
    cow_buf = ir.Var(f"{result.name}_cow", BufType(result.ty.dtype))
    self.allocated_buf_uids.add(cow_buf.uid)
    out.append(ir.Alloc(cow_buf, _flat_size(shape), zero=False))
    self._own_buf(scope, cow_buf)
    self._emit_copy_tensor(base_b, cow_buf, ops.ZERO, strides, scope, out)
    b = _BufferBinding(buf_var=cow_buf, offset=ops.ZERO, shape=shape, strides=strides, writable=True)
    self.tensor_bindings[result.uid] = b
    return b

  def _own_buf(self, scope: ir.Scope, v: ir.Var) -> None:
    if scope is self.fn_scope:
      if v.uid not in self._fn_owned_uids:
        self._fn_owned_uids.add(v.uid)
        scope.owned.append(v)
    elif v not in scope.owned:
      scope.owned.append(v)

  def _is_host_scope(self, scope: ir.Scope) -> bool:
    cur: ir.Scope | None = scope
    while cur is not None:
      if cur.kind not in ("function", "loop"):
        return False
      cur = cur.parent
    return True

  def _emit_loop_carry_updates(
    self,
    carry_slots: list[tuple[ssa.LoopCarry, ir.Var, _BufferBinding | None]],
    loop_scope: ir.Scope,
    body: list[ir.Stmt],
  ) -> None:
    """Emit parallel-assignment updates for all `ForRange` / `While` carries.

    Semantics of `LoopCarry` are simultaneous (e.g. `u, nxt = nxt, u`).
    - Scalar carries with read-after-write conflicts are staged through temps.
    - Host-level tensor buffer permutations among owned buffers (such as
      Jacobi ping-pong `u, nxt = nxt, u`) compile to O(1) zero-copy pointer
      swaps.
    - All other conflicting tensor updates snapshot read sources before
      overwriting destination slots.
    """
    # 1. Scalar carries (simultaneous assignment)
    scalar_updates: list[tuple[ir.Var, ir.Expr, ScalarType]] = []
    for c, slot_var, cb in carry_slots:
      if cb is None:
        rhs = _cast_if_needed(self._lower_expr(c.next_val), c.result.dtype)
        scalar_updates.append((slot_var, rhs, c.result.dtype))
    if scalar_updates:
      written_uids: set[int] = set()
      needs_tmp = False
      for slot_var, rhs, _ in scalar_updates:
        if written_uids:
          read_uids = {v.uid for v in ir.walk_expr(rhs) if isinstance(v, ir.Var)}
          if read_uids & written_uids:
            needs_tmp = True
            break
        written_uids.add(slot_var.uid)
      if needs_tmp:
        tmps: list[tuple[ir.Var, ir.Var]] = []
        for idx_s, (slot_var, rhs, dtype) in enumerate(scalar_updates):
          tmp_v = ir.Var(f"{slot_var.name}_ctmp_{idx_s}", dtype)
          body.append(ir.Assign(tmp_v, rhs))
          tmps.append((slot_var, tmp_v))
        for slot_var, tmp_v in tmps:
          body.append(ir.Assign(slot_var, tmp_v))
      else:
        for slot_var, rhs, _ in scalar_updates:
          body.append(ir.Assign(slot_var, rhs))

    # 2. Tensor carries (simultaneous assignment, O(1) swap for host permutations)
    tensor_updates: list[tuple[ssa.LoopCarry, ir.Var, _BufferBinding, _BufferBinding]] = []
    for c, slot_var, cb in carry_slots:
      if cb is None:
        continue
      assert isinstance(c.next_val, ssa.Val)
      nb = self.tensor_bindings[c.next_val.uid]
      self.tensor_bindings[c.result.uid] = cb
      same_binding = (
        nb.buf_var.uid == slot_var.uid
        and _expr_eq(nb.offset, cb.offset)
        and len(nb.strides) == len(cb.strides)
        and all(_expr_eq(a, b) for a, b in zip(nb.strides, cb.strides))
      )
      if not same_binding:
        tensor_updates.append((c, slot_var, cb, nb))

    if not tensor_updates:
      return

    # Identify closed buffer-pointer permutations eligible for O(1) host swap
    swapped_dest_uids: set[int] = set()
    if self._is_host_scope(loop_scope):
      loop_owned_uids = {v.uid for v in loop_scope.owned}
      by_dest: dict[int, tuple[ssa.LoopCarry, ir.Var, _BufferBinding, _BufferBinding]] = {}
      eligible = True
      for upd in tensor_updates:
        _, slot_var, cb, nb = upd
        if slot_var.uid in by_dest:
          eligible = False
          break
        by_dest[slot_var.uid] = upd
      if eligible:
        # Check maximal cycles where every dest is an enclosing-scope owned buffer
        # receiving another carry's slot_var with matching layout and dtype.
        visited: set[int] = set()
        for start_uid in list(by_dest):
          if start_uid in visited:
            continue
          chain: list[int] = []
          chain_idx: dict[int, int] = {}
          cur = start_uid
          while cur in by_dest and cur not in visited and cur not in chain_idx:
            chain_idx[cur] = len(chain)
            chain.append(cur)
            _, slot_v, cb_v, nb_v = by_dest[cur]
            cur = nb_v.buf_var.uid
          if cur in chain_idx:
            cycle = chain[chain_idx[cur] :]
            # Verify every node in the cycle is swappable and not read by an outside update
            cycle_set = set(cycle)
            cycle_ok = len(cycle) >= 2
            if cycle_ok:
              for uid in cycle:
                _, slot_v, cb_v, nb_v = by_dest[uid]
                if (
                  slot_v.uid not in self.allocated_buf_uids
                  or slot_v.uid in self._param_buf_uids
                  or slot_v.uid in loop_owned_uids
                  or (cb_v.writable and not nb_v.writable)
                  or slot_v.type != nb_v.buf_var.type
                  or not _expr_eq(cb_v.offset, nb_v.offset)
                  or len(cb_v.shape) != len(nb_v.shape)
                  or not all(_expr_eq(a, b) for a, b in zip(cb_v.shape, nb_v.shape))
                  or len(cb_v.strides) != len(nb_v.strides)
                  or not all(_expr_eq(a, b) for a, b in zip(cb_v.strides, nb_v.strides))
                ):
                  cycle_ok = False
                  break
            if cycle_ok:
              # Ensure no non-cycle update reads any buffer in this cycle
              for uid_o, (_, _, _, nb_o) in by_dest.items():
                if uid_o not in cycle_set and nb_o.buf_var.uid in cycle_set:
                  cycle_ok = False
                  break
            if cycle_ok:
              slot0 = by_dest[cycle[0]][1]
              tmp_buf = ir.Var(f"{slot0.name}_swap", slot0.type)
              body.append(ir.Assign(tmp_buf, slot0))
              for k in range(len(cycle) - 1):
                body.append(ir.Assign(by_dest[cycle[k]][1], by_dest[cycle[k + 1]][1]))
              body.append(ir.Assign(by_dest[cycle[-1]][1], tmp_buf))
              swapped_dest_uids.update(cycle_set)
          visited.update(chain)

    remaining = [u for u in tensor_updates if u[1].uid not in swapped_dest_uids]
    if not remaining:
      return

    # O(1) zero-copy ownership transfer for host carries receiving a uniquely-used
    # loop-allocated buffer — including both direct updates (`a = a * 0.5 + 1.0`)
    # and shift-register chains (`prev, cur = cur, prev + cur`, `x, y, z = y, z, x`).
    # Crucially, a carry slot may ONLY be released/overwritten in-place once no
    # remaining carry still reads its previous buffer (prevents use-after-overwrite
    # on multi-carry recurrences where one carry shifts from another).
    moved_dest_uids: set[int] = set()
    if self._is_host_scope(loop_scope):
      loop_owned_uids = {v.uid for v in loop_scope.owned}
      rem_dest_uids = {u[1].uid for u in remaining}
      reserved_buf_uids = set(swapped_dest_uids)
      for _c, sv_all, cb_all in carry_slots:
        if cb_all is not None and sv_all.uid not in rem_dest_uids:
          reserved_buf_uids.add(sv_all.uid)
      src_counts: dict[int, int] = {}
      dest_counts: dict[int, int] = {}
      by_dest_rem: dict[int, tuple[ssa.LoopCarry, ir.Var, _BufferBinding, _BufferBinding]] = {}
      for upd in remaining:
        _, sv_u, _, nb_u = upd
        dest_counts[sv_u.uid] = dest_counts.get(sv_u.uid, 0) + 1
        src_counts[nb_u.buf_var.uid] = src_counts.get(nb_u.buf_var.uid, 0) + 1
        by_dest_rem[sv_u.uid] = upd

      def _can_move_edge(sv: ir.Var, cb_v: _BufferBinding, nb_v: _BufferBinding) -> bool:
        return (
          sv.uid in self.allocated_buf_uids
          and sv.uid not in self._param_buf_uids
          and sv.uid not in loop_owned_uids
          and sv.uid not in reserved_buf_uids
          and dest_counts.get(sv.uid, 0) == 1
          and (not cb_v.writable or nb_v.writable)
          and nb_v.buf_var.type == sv.type
          and len(nb_v.strides) == len(cb_v.strides)
          and all(_expr_eq(a, b) for a, b in zip(nb_v.strides, cb_v.strides))
          and (_expr_eq(nb_v.offset, cb_v.offset) or isinstance(cb_v.offset, ir.Var))
        )

      for head_uid in list(by_dest_rem):
        if head_uid in moved_dest_uids or src_counts.get(head_uid, 0) != 0:
          continue
        chain: list[tuple[ssa.LoopCarry, ir.Var, _BufferBinding, _BufferBinding]] = []
        seen_uids: set[int] = set()
        cur_uid = head_uid
        fresh_var: ir.Var | None = None
        while cur_uid in by_dest_rem and cur_uid not in seen_uids and cur_uid not in moved_dest_uids:
          upd = by_dest_rem[cur_uid]
          _, sv_c, cb_c, nb_c = upd
          if not _can_move_edge(sv_c, cb_c, nb_c):
            break
          seen_uids.add(cur_uid)
          chain.append(upd)
          nxt_uid = nb_c.buf_var.uid
          if nxt_uid in loop_owned_uids:
            if nxt_uid not in rem_dest_uids and nxt_uid not in reserved_buf_uids and src_counts.get(nxt_uid, 0) == 1:
              fresh_var = nb_c.buf_var
            break
          if nxt_uid in by_dest_rem and src_counts.get(nxt_uid, 0) == 1:
            cur_uid = nxt_uid
          else:
            break
        if fresh_var is not None and chain:
          body.append(ir.Release(chain[0][1]))
          for _, sv_c, cb_c, nb_c in chain:
            body.append(ir.Assign(sv_c, nb_c.buf_var))
            if isinstance(cb_c.offset, ir.Var) and not _expr_eq(cb_c.offset, nb_c.offset):
              body.append(ir.Assign(cb_c.offset, nb_c.offset))
            moved_dest_uids.add(sv_c.uid)
          body.append(ir.Assign(fresh_var, ir.Null(fresh_var.type)))

    remaining = [u for u in remaining if u[1].uid not in moved_dest_uids]
    if not remaining:
      return

    # For remaining tensor updates, snapshot any source whose buffer is written by an earlier update
    dest_uids_written: set[int] = set()
    conflict_src_uids: set[int] = set()
    for _, slot_var, _, nb in remaining:
      if nb.buf_var.uid in dest_uids_written:
        conflict_src_uids.add(nb.buf_var.uid)
      dest_uids_written.add(slot_var.uid)

    snapshots: dict[int, _BufferBinding] = {}
    if conflict_src_uids:
      for c, _, _, nb in remaining:
        if nb.buf_var.uid in conflict_src_uids and nb.buf_var.uid not in snapshots:
          snap_strides = _row_major_strides(nb.shape)
          snap_buf = self._alloc_buf_var(c.result, suffix="_csnap")
          body.append(ir.Alloc(snap_buf, _flat_size(nb.shape), zero=False))
          self._own_buf(loop_scope, snap_buf)
          self._emit_copy_tensor(nb, snap_buf, ops.ZERO, snap_strides, loop_scope, body)
          snapshots[nb.buf_var.uid] = _BufferBinding(snap_buf, ops.ZERO, nb.shape, snap_strides, writable=False)

    for c, slot_var, cb, nb in remaining:
      src_b = snapshots.get(nb.buf_var.uid, nb)
      if not cb.writable:
        # Read-only refcounted carry: never mutate potentially aliased slot_var in place
        fresh_strides = _row_major_strides(cb.shape)
        fresh_buf = self._alloc_buf_var(c.result, suffix="_lcn")
        body.append(ir.Alloc(fresh_buf, _flat_size(cb.shape), zero=False))
        self._emit_copy_tensor(src_b, fresh_buf, ops.ZERO, fresh_strides, loop_scope, body)
        body.append(ir.Release(slot_var))
        body.append(ir.Assign(slot_var, fresh_buf))
        if isinstance(cb.offset, ir.Var) and not _is_const(cb.offset, 0):
          body.append(ir.Assign(cb.offset, ops.ZERO))
      else:
        self._emit_copy_tensor(src_b, slot_var, cb.offset, cb.strides, loop_scope, body)

  def _buf_may_be_written_in(self, buf_uid: int, stmts: list[ssa.Stmt]) -> bool:
    """Return True if any statement in `stmts` could mutate `buf_uid` (or an aliased param)."""
    is_param = buf_uid in self._param_buf_uids
    is_non_disjoint = buf_uid in self._non_disjoint_param_uids

    def _may_alias_buf(other_uid: int) -> bool:
      if other_uid == buf_uid:
        return True
      if is_param and other_uid in self._param_buf_uids:
        return is_non_disjoint or other_uid in self._non_disjoint_param_uids
      return False

    for st in walk_ssa_stmts(stmts):
      if isinstance(st, ssa.BridgeToBuf):
        if _may_alias_buf(st.buf.uid):
          return True
      elif isinstance(st, (SetItem, SetSlice, ssa.Scatter, ssa.CallSub)):
        return True
      elif isinstance(st, ssa.LegacyStmt):
        checked_calls = False
        for lst in ir.walk_stmts([st.stmt]):
          if any(_may_alias_buf(v.uid) for v in ir.stmt_defs(lst) if isinstance(v.type, BufType)):
            return True
          if isinstance(lst, ir.Store):
            if _may_alias_buf(lst.buf.uid):
              return True
          elif isinstance(lst, ir.IndexScatter):
            if any(_may_alias_buf(u.buf.uid) for u in lst.updates):
              return True
          elif isinstance(lst, ir.IndexTile) and lst.monoidal_tile is not None:
            if any(_may_alias_buf(v.uid) for v in lst.monoidal_tile.out_bufs.values()):
              return True
          elif isinstance(lst, ir.Assign) and isinstance(lst.var.type, BufType):
            # Rebinding the live slot changes future reads. Copying its
            # pointer can also introduce a new name for a later write.
            if any(isinstance(e, ir.Var) and _may_alias_buf(e.uid) for e in ir.walk_expr(lst.value)):
              return True
          elif isinstance(lst, ir.CallSub):
            idx = lst.sub_idx
            if not 0 <= idx < len(self._bufferized_subs):
              return True
            if idx not in self._load_only_subs:
              self._load_only_subs[idx] = _loads_inputs_only(self._bufferized_subs[idx])
            if not self._load_only_subs[idx]:
              return True
          if not checked_calls and any(
            isinstance(e, ir.RtCall) and not e.pure for expr in ir.stmt_exprs(lst) for e in ir.walk_expr(expr)
          ):
            checked_calls = True
            if not _runtime_calls_use_local_buffers([st.stmt]):
              return True
    return False

  def _export_tensor(
    self, export: ssa.BridgeToBuf, tail: list[ssa.Stmt] | None, scope: ir.Scope, out: list[ir.Stmt]
  ) -> None:
    """Choose between an identical read-only view and an independent strided copy."""
    src = self.tensor_bindings[export.tensor.uid]
    dst = export.buf
    offset = ops.ZERO if export.offset is None else self._lower_expr(export.offset)
    strides = (
      _row_major_strides(src.shape) if export.strides is None else tuple(self._lower_expr(st) for st in export.strides)
    )
    same_layout = (
      (_expr_eq(src.offset, offset) or (_is_const(src.offset, 0) and _is_const(offset, 0)))
      and len(strides) == len(src.strides)
      and all(_expr_eq(a, b) for a, b in zip(src.strides, strides))
    )
    if src.buf_var.uid == dst.uid:
      if same_layout:
        return
      # Copy from a snapshot if the destination overlaps a differently strided source.
      snapshot = ir.Var("export_snapshot", src.buf_var.type)
      out.append(ir.Alloc(snapshot, _flat_size(src.shape), zero=False))
      self._own_buf(scope, snapshot)
      contiguous = _row_major_strides(src.shape)
      self._emit_copy_tensor(src, snapshot, ops.ZERO, contiguous, scope, out)
      src = _BufferBinding(snapshot, ops.ZERO, src.shape, contiguous, writable=False)
    if export.define_buf and dst.uid not in self.allocated_buf_uids:
      self.allocated_buf_uids.add(dst.uid)
      if (
        same_layout
        and src.buf_var.type == dst.type
        and tail is not None
        and not self._buf_may_be_written_in(dst.uid, tail)
        and not self._buf_may_be_written_in(src.buf_var.uid, tail)
      ):
        out.append(ir.Assign(dst, src.buf_var))
        return
      # One past the largest reachable offset, including gaps in padded layouts.
      if export.strides is None:
        extent = ops.iadd(offset, _flat_size(src.shape))
      else:
        extent = ops.iadd(offset, ops.ONE)
        for dim, stride in zip(src.shape, strides, strict=True):
          span = ops.imul(ops.imax(ops.ZERO, ops.isub(dim, ops.ONE)), ops.imax(ops.ZERO, stride))
          extent = ops.iadd(extent, span)
        extent = ops.select(ops.cmp("eq", _flat_size(src.shape), ops.ZERO), ops.ZERO, extent)
      # A legacy loop may rebind the exported pointer and keep its new value
      # alive in a separate refcount slot. Own the original allocation under
      # a stable name so scope cleanup cannot release that later value twice.
      rebound = tail is None or any(
        isinstance(sub, ir.Assign) and sub.var.uid == dst.uid
        for later in walk_ssa_stmts(tail)
        if isinstance(later, ssa.LegacyStmt)
        for sub in ir.walk_stmts([later.stmt])
      )
      storage = ir.Var("export_storage", dst.type) if rebound else dst
      out.append(ir.Alloc(storage, extent, zero=False))
      self._own_buf(scope, storage)
      if rebound:
        out.append(ir.Assign(dst, storage))
    self._emit_copy_tensor(src, dst, offset, strides, scope, out)

  def _try_fuse_map_bridge_to_buf(
    self,
    s: ssa.Map,
    btb: ssa.BridgeToBuf,
    stmt_idx: int | None,
    cur_last_use: dict[int, int] | None,
    tail_stmts: list[ssa.Stmt] | None,
    scope: ir.Scope,
    out: list[ir.Stmt],
  ) -> bool:
    """Directly emit `tmp = ssa.Map(...); BridgeToBuf(tmp, dst_buf, ...)` into `dst_buf`
    ONLY when:
    1. `s` does not read `dst_buf` (or any potentially aliased param) and layout matches, AND
    2. EITHER liveness proves `tmp` (and any view aliases) has no uses past `btb`,
       OR `tail_stmts` is the complete remainder of the function (`top_level=True`) and
       no statement in `tail_stmts` can ever mutate `dst_buf`."""
    if len(s.results) != 1 or s.ordered or btb.tensor is not s.results[0] or btb.define_buf:
      return False
    dies_at_bridge = (
      cur_last_use is not None and stmt_idx is not None and cur_last_use.get(s.results[0].uid, -1) <= stmt_idx + 1
    )
    dst_immutable_after = tail_stmts is not None and not self._buf_may_be_written_in(btb.buf.uid, tail_stmts)
    if not dies_at_bridge and not dst_immutable_after:
      return False
    if btb.strides is not None and len(btb.strides) != len(s.shape):
      return False
    for ex_m in (*s.yields, *(ex for sub in walk_ssa_stmts(s.body) for ex in ssa_stmt_reads(sub))):
      for node in walk_ssa_expr(ex_m):
        if isinstance(node, TensorGet):
          tb = self.tensor_bindings.get(node.tensor.uid)
          if tb is not None and (
            tb.buf_var.uid == btb.buf.uid
            or (
              tb.buf_var.uid in self._param_buf_uids
              and btb.buf.uid in self._param_buf_uids
              and (tb.buf_var.uid in self._non_disjoint_param_uids or btb.buf.uid in self._non_disjoint_param_uids)
            )
          ):
            return False
        elif isinstance(node, ir.Load) and (
          node.buf.uid == btb.buf.uid
          or (
            node.buf.uid in self._param_buf_uids
            and btb.buf.uid in self._param_buf_uids
            and (node.buf.uid in self._non_disjoint_param_uids or btb.buf.uid in self._non_disjoint_param_uids)
          )
        ):
          return False
    shape = tuple(self._lower_expr(d) for d in s.shape)
    dst_off = ops.ZERO if btb.offset is None else self._lower_expr(btb.offset)
    dst_strides = (
      _row_major_strides(shape) if btb.strides is None else tuple(self._lower_expr(st) for st in btb.strides)
    )
    self.tensor_bindings[s.results[0].uid] = _BufferBinding(btb.buf, dst_off, shape, dst_strides, writable=True)
    m_scope = ir.Scope("map", parent=scope)
    body = self._lower_block(s.body, m_scope, top_level=False)
    dst_flat = _flat_index(dst_off, s.indices, dst_strides)
    val = _cast_if_needed(self._lower_expr(s.yields[0]), btb.buf.type.elt)
    body.append(ir.Store(btb.buf, dst_flat, val))
    if m_scope.owned:
      body.append(ir.ReleaseScope(m_scope))
    map_par = s.op_schedule.is_parallel if s.op_schedule is not None else s.parallel
    out.append(
      ir.IndexMap(
        shape,
        s.indices,
        body,
        m_scope,
        ordered=False,
        parallel=map_par,
        loc=s.loc,
        schedule=s.op_schedule,
        schedule_hint=self._lower_tile_hint(s.schedule_hint),
      )
    )
    return True

  def _lower_block(
    self,
    block: list[ssa.Stmt],
    scope: ir.Scope,
    *,
    top_level: bool = False,
    block_last_use: dict[int, int] | None = None,
    block_exit_live: set[int] | None = None,
    idx_offset: int = 0,
    continuation: list[ssa.Stmt] | None = None,
  ) -> list[ir.Stmt]:
    def remaining(start: int) -> list[ssa.Stmt] | None:
      # Single-execution regions share the caller's continuation. A loop
      # may revisit earlier writes, so its local suffix is insufficient.
      if top_level:
        return self.ssa_fn.body[idx_offset + start :]
      if continuation is not None:
        return block[start:] + continuation
      return None

    out: list[ir.Stmt] = []
    cur_last_use = self.last_use if top_level else block_last_use
    cur_exit_live = self.exit_live if top_level else block_exit_live
    skip_next = False
    for idx, s in enumerate(block):
      if skip_next:
        skip_next = False
        continue
      stmt_idx = (idx + idx_offset) if cur_last_use is not None else None

      if isinstance(s, ssa.BridgeFromBuf):
        assert isinstance(s.result.ty, TensorType)
        shape = tuple(self._lower_expr(d) for d in s.result.ty.shape)
        offset = self._lower_expr(s.offset)
        strides = _row_major_strides(shape) if s.strides is None else tuple(self._lower_expr(st) for st in s.strides)
        self.tensor_bindings[s.result.uid] = _BufferBinding(
          buf_var=s.buf,
          offset=offset,
          shape=shape,
          strides=strides,
          writable=s.writable,
        )

      elif isinstance(s, ssa.BridgeToBuf):
        self._export_tensor(s, remaining(idx + 1), scope, out)

      elif isinstance(s, ssa.LiteralTensor):
        assert isinstance(s.result.ty, TensorType)
        shape = tuple(self._lower_expr(d) for d in s.result.ty.shape)
        strides = _row_major_strides(shape)
        if s.backing_buf is not None and s.backing_buf.uid not in self.allocated_buf_uids:
          buf = s.backing_buf
          self.allocated_buf_uids.add(buf.uid)
        else:
          buf = self._alloc_buf_var(s.result)
        out.append(ir.Alloc(buf, _flat_size(shape), zero=s.zero, stack=s.stack))
        if not s.stack:
          if not (
            s.backing_buf is not None
            and buf is s.backing_buf
            and buf.uid in self.ssa_fn.legacy_bufs
            and self.ssa_fn.orig_owned_bufs
            and buf.uid not in self.ssa_fn.orig_owned_bufs
          ):
            self._own_buf(scope, buf)
        if s.fill_value is not None:
          fval = _cast_if_needed(self._lower_expr(s.fill_value), s.result.ty.dtype)
          fill_idx = tuple(ir.Var(f"fill_i{k}", Int64) for k in range(len(shape)))
          f_scope = ir.Scope("map", parent=scope)
          out.append(
            ir.IndexMap(
              shape,
              fill_idx,
              [ir.Store(buf, _flat_index(ops.ZERO, fill_idx, strides), fval)],
              f_scope,
              ordered=False,
              parallel=True,
            )
          )
        self.tensor_bindings[s.result.uid] = _BufferBinding(buf, ops.ZERO, shape, strides, writable=True)
        if s.zero or (s.fill_value is not None and isinstance(s.fill_value, ir.Const) and s.fill_value.value == 0):
          self.zero_tensors.add(s.result.uid)

      elif isinstance(s, ssa.Const):
        v = self._scalar_var(s.result, preferred=s.ir_var)
        val_e = self._lower_expr(s.value)
        self.const_defs[v.uid] = val_e
        out.append(ir.Assign(v, val_e))

      elif isinstance(s, SliceView):
        assert isinstance(s.result.ty, TensorType)
        base_b = self.tensor_bindings[s.base.uid]
        starts = tuple(self._lower_expr(a) for a in s.starts)
        stops = tuple(self._lower_expr(b) for b in s.stops)
        steps = tuple(self._lower_expr(c) for c in s.steps)
        new_off = _flat_index(base_b.offset, starts, base_b.strides)
        new_strides = tuple(
          bs if _is_const(st, 1) else (st if _is_const(bs, 1) else ops.imul(st, bs))
          for st, bs in zip(steps, base_b.strides)
        )
        new_shape = tuple(self._lower_expr(d) for d in s.result.ty.shape)
        self.tensor_bindings[s.result.uid] = _BufferBinding(
          buf_var=base_b.buf_var,
          offset=new_off,
          shape=new_shape,
          strides=new_strides,
          writable=False,
        )
        # Track slice coordinates relative to root tensor for static overlap analysis
        if s.base.uid in self.slice_specs:
          root_uid, b_starts, b_stops, b_steps = self.slice_specs[s.base.uid]
          comp_ok = True
          c_starts: list[ir.Expr] = []
          c_stops: list[ir.Expr] = []
          c_steps: list[ir.Expr] = []
          for ba, bb, bt, a, b, t in zip(b_starts, b_stops, b_steps, starts, stops, steps):
            cba, cbb, cbt = _const_int(ba), _const_int(bb), _const_int(bt)
            ca, cb, ct = _const_int(a), _const_int(b), _const_int(t)
            if None in (cba, cbb, cbt, ca, cb, ct) or cbt <= 0 or ct <= 0:  # type: ignore[operator]
              comp_ok = False
              break
            assert cba is not None and cbb is not None and cbt is not None
            assert ca is not None and cb is not None and ct is not None
            c_starts.append(ir.Const(cba + ca * cbt, Int64))
            c_stops.append(ir.Const(min(cbb, cba + cb * cbt), Int64))
            c_steps.append(ir.Const(ct * cbt, Int64))
          if comp_ok:
            self.slice_specs[s.result.uid] = (root_uid, tuple(c_starts), tuple(c_stops), tuple(c_steps))
        else:
          self.slice_specs[s.result.uid] = (s.base.uid, starts, stops, steps)

      elif isinstance(s, SetItem):
        dst_b = self._prepare_mutated_binding(s.base, s.result, stmt_idx, scope, out, last_use_map=cur_last_use)
        coords = tuple(self._lower_expr(c) for c in s.coords)
        flat_idx = _flat_index(dst_b.offset, coords, dst_b.strides)
        val = _cast_if_needed(self._lower_expr(s.value), dst_b.buf_var.type.elt)
        out.append(ir.Store(dst_b.buf_var, flat_idx, val))

      elif isinstance(s, SetSlice):
        starts = tuple(self._lower_expr(a) for a in s.starts)
        stops = tuple(self._lower_expr(b) for b in s.stops)
        steps = tuple(self._lower_expr(c) for c in s.steps)
        base_b = self.tensor_bindings[s.base.uid]
        # Detect aliasing between RHS and base: unless statically proven strictly
        # disjoint, force copy-on-write so overlapping reads never see partial writes!
        overlap_hazard = False
        if isinstance(s.value, ssa.Val) and s.value.is_tensor:
          src_b = self.tensor_bindings[s.value.uid]
          aliases_base = (
            src_b.buf_var.uid == base_b.buf_var.uid
            or (
              src_b.buf_var.uid in self._param_buf_uids
              and base_b.buf_var.uid in self._param_buf_uids
              and (
                src_b.buf_var.uid in self._non_disjoint_param_uids
                or base_b.buf_var.uid in self._non_disjoint_param_uids
              )
            )
            or s.value.uid == s.base.uid
            or s.base.uid in self.ancestors.get(s.value.uid, ())
          )
          if aliases_base:
            spec = self.slice_specs.get(s.value.uid)
            if spec is not None and spec[0] == s.base.uid:
              overlap_hazard = not _slices_statically_disjoint(spec[1], spec[2], spec[3], starts, stops, steps)
            else:
              overlap_hazard = True
        else:
          for node in walk_ssa_expr(s.value):
            if isinstance(node, TensorGet):
              tb = self.tensor_bindings.get(node.tensor.uid)
              if tb is not None and tb.buf_var.uid == base_b.buf_var.uid:
                overlap_hazard = True
                break
        dst_b = self._prepare_mutated_binding(
          s.base, s.result, stmt_idx, scope, out, force_cow=overlap_hazard, last_use_map=cur_last_use
        )
        # Compute slice extent along each axis
        sl_shape: list[ir.Expr] = []
        for a, b, st in zip(starts, stops, steps):
          if _is_const(st, 1) and _expr_eq(b, ops.iadd(a, ops.ONE)):
            sl_len: ir.Expr = ops.ONE
          else:
            diff = ops.isub(b, a)
            sl_len = ops.imax(
              ops.ZERO, diff if _is_const(st, 1) else ops.idiv(ops.iadd(diff, ops.isub(st, ops.ONE)), st)
            )
          sl_shape.append(sl_len)
        sl_shape_t = tuple(sl_shape)
        idxs = tuple(ir.Var(f"ss_i{k}", Int64) for k in range(len(sl_shape_t)))
        dst_coords = tuple(
          ops.iadd(a, idx_v if _is_const(st, 1) else ops.imul(idx_v, st)) for a, st, idx_v in zip(starts, steps, idxs)
        )
        dst_flat = _flat_index(dst_b.offset, dst_coords, dst_b.strides)
        if isinstance(s.value, ssa.Val) and s.value.is_tensor:
          src_b = self.tensor_bindings[s.value.uid]
          src_flat = _flat_index(src_b.offset, idxs, src_b.strides)
          val_e: ir.Expr = _cast_if_needed(ir.Load(src_b.buf_var, src_flat), dst_b.buf_var.type.elt)
        else:
          val_e = _cast_if_needed(self._lower_expr(s.value), dst_b.buf_var.type.elt)
        m_scope = ir.Scope("map", parent=scope)
        out.append(
          ir.IndexMap(
            sl_shape_t,
            idxs,
            [ir.Store(dst_b.buf_var, dst_flat, val_e)],
            m_scope,
            ordered=False,
            parallel=True,
          )
        )

      elif isinstance(s, ssa.Map):
        # Fuse single-use `tmp = ssa.Map(...); SetSlice(res, base, starts, stops, steps, tmp)`
        # directly into one IndexMap storing into the destination slice (zero temp buffer!).
        if (
          len(s.results) == 1
          and not s.ordered
          and idx + 1 < len(block)
          and isinstance(block[idx + 1], SetSlice)
          and block[idx + 1].value is s.results[0]  # type: ignore[union-attr]
          and cur_last_use is not None
          and stmt_idx is not None
          and cur_last_use.get(s.results[0].uid, -1) <= stmt_idx + 1
        ):
          ss = block[idx + 1]
          assert isinstance(ss, SetSlice)
          starts = tuple(self._lower_expr(a) for a in ss.starts)
          stops = tuple(self._lower_expr(b) for b in ss.stops)
          steps = tuple(self._lower_expr(c) for c in ss.steps)
          shape = tuple(self._lower_expr(d) for d in s.shape)
          dst_coords = tuple(
            a
            if _is_const(dim_k, 1)
            else (
              idx_v
              if _is_const(a, 0) and _is_const(st, 1)
              else ops.iadd(a, idx_v if _is_const(st, 1) else ops.imul(idx_v, st))
            )
            for a, st, dim_k, idx_v in zip(starts, steps, shape, s.indices)
          )
          base_b = self.tensor_bindings[ss.base.uid]
          overlap_hazard = False
          for ex_m in (*s.yields, *(ex for sub in walk_ssa_stmts(s.body) for ex in ssa_stmt_reads(sub))):
            for node in walk_ssa_expr(ex_m):
              if isinstance(node, TensorGet):
                tb = self.tensor_bindings.get(node.tensor.uid)
                if tb is not None and (
                  tb.buf_var.uid == base_b.buf_var.uid
                  or (
                    tb.buf_var.uid in self._param_buf_uids
                    and base_b.buf_var.uid in self._param_buf_uids
                    and (
                      tb.buf_var.uid in self._non_disjoint_param_uids
                      or base_b.buf_var.uid in self._non_disjoint_param_uids
                    )
                  )
                ):
                  same_pt = (
                    tb is base_b
                    and len(node.coords) == len(dst_coords)
                    and all(
                      _expr_eq(self._lower_expr(nc), dc)
                      or (
                        _is_const(dim_k, 1)
                        and _expr_eq(
                          self._lower_expr(nc),
                          ops.iadd(a, idx_v if _is_const(st, 1) else ops.imul(idx_v, st)),
                        )
                      )
                      for nc, dc, a, st, dim_k, idx_v in zip(node.coords, dst_coords, starts, steps, shape, s.indices)
                    )
                  )
                  if not same_pt:
                    overlap_hazard = True
                    break
            if overlap_hazard:
              break
          dst_b = self._prepare_mutated_binding(
            ss.base, ss.result, stmt_idx + 1, scope, out, force_cow=overlap_hazard, last_use_map=cur_last_use
          )
          m_scope = ir.Scope("map", parent=scope)
          body = self._lower_block(s.body, m_scope, top_level=False)
          dst_flat = _flat_index(dst_b.offset, dst_coords, dst_b.strides)
          val = _cast_if_needed(self._lower_expr(s.yields[0]), dst_b.buf_var.type.elt)
          body.append(ir.Store(dst_b.buf_var, dst_flat, val))
          if m_scope.owned:
            body.append(ir.ReleaseScope(m_scope))
          map_par = s.op_schedule.is_parallel if s.op_schedule is not None else s.parallel
          out.append(
            ir.IndexMap(
              shape,
              s.indices,
              body,
              m_scope,
              ordered=False,
              parallel=map_par,
              loc=s.loc,
              schedule=s.op_schedule,
              schedule_hint=self._lower_tile_hint(s.schedule_hint),
            )
          )
          skip_next = True
          continue

        # Fuse `tmp = ssa.Map(...); BridgeToBuf(tmp, dst_buf, offset=..., strides=...)`
        # directly into one IndexMap writing straight into `dst_buf` when `s` does not read
        # `dst_buf` and either `tmp` dies at `BridgeToBuf` or `dst_buf` is never written again.
        if (
          idx + 1 < len(block)
          and isinstance(block[idx + 1], ssa.BridgeToBuf)
          and self._try_fuse_map_bridge_to_buf(
            s,
            block[idx + 1],  # type: ignore[arg-type]
            stmt_idx,
            cur_last_use,
            self.ssa_fn.body[idx + idx_offset + 2 :] if top_level else None,
            scope,
            out,
          )
        ):
          skip_next = True
          continue

        # Elide pure identity-copy `r = ssa.Map(shape, idxs, body=[], yields=(TensorGet(src, idxs),))`
        # (e.g. shape-unification casts at the end of a ForRange carry body) ONLY on a proven
        # sole-ownership transfer of a freshly owned, contiguous, compiler-allocated buffer whose
        # aliases are all dead after this statement (never aliasing live/returned tensors).
        if (
          len(s.results) == 1
          and not s.ordered
          and not s.body
          and len(s.yields) == 1
          and isinstance(s.yields[0], TensorGet)
          and len(s.yields[0].coords) == len(s.indices)
          and all(isinstance(c, ir.Var) and c.uid == iv.uid for c, iv in zip(s.yields[0].coords, s.indices))
        ):
          tg = s.yields[0]
          src_b = self.tensor_bindings.get(tg.tensor.uid)
          r0 = s.results[0]
          if (
            src_b is not None
            and src_b.writable
            and src_b.buf_var.uid not in self._param_buf_uids
            and _is_const(src_b.offset, 0)
            and isinstance(r0.ty, TensorType)
            and src_b.buf_var.type.elt.strong is r0.ty.dtype.strong
            and len(src_b.shape) == len(s.shape)
            and cur_last_use is not None
            and stmt_idx is not None
            and cur_last_use.get(tg.tensor.uid, -1) <= stmt_idx
          ):
            src_rm = _row_major_strides(src_b.shape)
            src_contig = len(src_b.strides) == len(src_rm) and all(
              _expr_eq(a, b) for a, b in zip(src_b.strides, src_rm)
            )
            no_live_alias = all(
              cur_last_use.get(uid, -1) <= stmt_idx
              for uid, tb in self.tensor_bindings.items()
              if tb.buf_var.uid == src_b.buf_var.uid
            )
            if src_contig and no_live_alias:
              new_shape = tuple(self._lower_expr(d) for d in s.shape)
              self.tensor_bindings[r0.uid] = _BufferBinding(
                buf_var=src_b.buf_var,
                offset=src_b.offset,
                shape=new_shape,
                strides=_row_major_strides(new_shape),
                writable=True,
              )
              continue

        shape = tuple(self._lower_expr(d) for d in s.shape)
        strides = _row_major_strides(shape)
        out_bufs: list[ir.Var] = []
        for r in s.results:
          buf = self._alloc_buf_var(r)
          out.append(ir.Alloc(buf, _flat_size(shape), zero=False))
          self._own_buf(scope, buf)
          self.tensor_bindings[r.uid] = _BufferBinding(buf, ops.ZERO, shape, strides, writable=True)
          out_bufs.append(buf)
        m_scope = ir.Scope("map", parent=scope)
        # Hoist pure loop-invariant ssa.Consts referenced by nested ssa.Reduce shapes before IndexMap
        # so tiling/lowering never see an IndexReduce.shape defined inside the IndexMap body!
        idx_uids = {iv.uid for iv in s.indices}
        red_shape_uids: set[int] = set()
        for sub in walk_ssa_stmts(s.body):
          if isinstance(sub, ssa.Reduce):
            for rd in sub.shape:
              for n in walk_ssa_expr(rd):
                if isinstance(n, ssa.Val):
                  red_shape_uids.add(n.uid)
        hoisted_consts: list[ssa.Stmt] = []
        inner_stmts: list[ssa.Stmt] = []
        inner_def_uids: set[int] = set()
        if red_shape_uids:
          for bst in s.body:
            if (
              isinstance(bst, ssa.Const)
              and bst.result.uid in red_shape_uids
              and not any(
                (isinstance(n, ir.Var) and n.uid in idx_uids)
                or (isinstance(n, ssa.Val) and n.uid in inner_def_uids)
                or isinstance(n, (TensorGet, ir.Load))
                for n in walk_ssa_expr(bst.value)
              )
            ):
              hoisted_consts.append(bst)
            else:
              inner_stmts.append(bst)
              for dv in ssa.ssa_stmt_defs(bst):
                inner_def_uids.add(dv.uid)
        else:
          inner_stmts = s.body
        if hoisted_consts:
          out.extend(self._lower_block(hoisted_consts, scope, top_level=False))
        body = self._lower_block(inner_stmts, m_scope, top_level=False)
        flat_idx = _flat_index(ops.ZERO, s.indices, strides)
        for buf, y in zip(out_bufs, s.yields):
          val = _cast_if_needed(self._lower_expr(y), buf.type.elt)
          body.append(ir.Store(buf, flat_idx, val))
        if m_scope.owned:
          body.append(ir.ReleaseScope(m_scope))
        map_par = s.op_schedule.is_parallel if s.op_schedule is not None else s.parallel
        out.append(
          ir.IndexMap(
            shape,
            s.indices,
            body,
            m_scope,
            ordered=s.ordered,
            parallel=map_par,
            loc=s.loc,
            schedule=s.op_schedule,
            schedule_hint=self._lower_tile_hint(s.schedule_hint),
          )
        )

      elif isinstance(s, ssa.Reduce):
        shape = tuple(self._lower_expr(d) for d in s.shape)
        r_scope = ir.Scope("reduce", parent=scope)
        pre = self._lower_block(s.pre, r_scope, top_level=False)
        where = None if s.where is None else self._lower_expr(s.where)
        body = self._lower_block(s.body, r_scope, top_level=False)
        if r_scope.owned:
          body.append(ir.ReleaseScope(r_scope))
        folds = [self._lower_fold(f) for f in s.folds]
        res_pos = 0
        for f in folds:
          self.scalar_vars[s.results[res_pos].uid] = f.result
          res_pos += 1
          for c in f.carries:
            self.scalar_vars[s.results[res_pos].uid] = c.result
            res_pos += 1
        red_par = s.op_schedule.is_parallel if s.op_schedule is not None else s.parallel
        out.append(
          ir.IndexReduce(
            shape,
            s.indices,
            body,
            folds,
            r_scope,
            home=scope,
            parallel=red_par,
            loc=s.loc,
            pre=pre,
            where=where,
            schedule=s.op_schedule,
            schedule_hint=self._lower_tile_hint(s.schedule_hint),
          )
        )

      elif isinstance(s, ssa.Recur):
        self._lower_recur(s, scope, out)

      elif isinstance(s, ssa.Expand):
        self._lower_expand(s, scope, out)

      elif isinstance(s, ssa.Scatter):
        self._lower_scatter(s, stmt_idx, scope, out, last_use_map=cur_last_use)

      elif isinstance(s, ssa.Check):
        cond_e = self._lower_expr(s.cond)
        if top_level and isinstance(cond_e, ir.Prim) and cond_e.op == "eq" and len(cond_e.args) == 2:
          a_e, b_e = cond_e.args
          if isinstance(a_e, ir.Var) and isinstance(b_e, ir.Var):
            ua, ub = a_e.uid, b_e.uid
            while self.dim_eq.get(ua, ua) != ua:
              ua = self.dim_eq[ua]
            while self.dim_eq.get(ub, ub) != ub:
              ub = self.dim_eq[ub]
            if ua != ub:
              self.dim_eq[ub] = ua
        out.append(ir.Check(cond_e, s.err, tuple(self._lower_expr(a) for a in s.args)))

      elif isinstance(s, ssa.If):
        if cur_exit_live is not None:
          after_if = _live_after_pos(block, idx, cur_exit_live)
          phi_uids = {p.result.uid for p in s.phis}
          base_after = after_if - phi_uids
          then_exit = set(base_after)
          else_exit = set(base_after)
          for p in s.phis:
            if p.result.uid in after_if:
              for n in walk_ssa_expr(p.then_val):
                if isinstance(n, ssa.Val):
                  then_exit.add(n.uid)
              for n in walk_ssa_expr(p.else_val):
                if isinstance(n, ssa.Val):
                  else_exit.add(n.uid)
          then_lu = _compute_block_last_use(s.then, then_exit, self.ancestors)
          else_lu = _compute_block_last_use(s.orelse, else_exit, self.ancestors)
        else:
          then_exit = None
          else_exit = None
          then_lu = None
          else_lu = None
        then_b = self._lower_block(s.then, scope, top_level=False, block_last_use=then_lu, block_exit_live=then_exit)
        else_b = self._lower_block(s.orelse, scope, top_level=False, block_last_use=else_lu, block_exit_live=else_exit)
        # Lower scalar Phis first so dynamic-shape tensor Phis can reference shape Phis from the same If.
        for phi in s.phis:
          if not isinstance(phi.result.ty, TensorType):
            pv = self._scalar_var(phi.result)
            then_b.append(ir.Assign(pv, self._lower_expr(phi.then_val)))
            else_b.append(ir.Assign(pv, self._lower_expr(phi.else_val)))
        for phi in s.phis:
          if isinstance(phi.result.ty, TensorType):
            assert isinstance(phi.then_val, ssa.Val) and isinstance(phi.else_val, ssa.Val)
            tb = self.tensor_bindings[phi.then_val.uid]
            eb = self.tensor_bindings[phi.else_val.uid]
            shape = tuple(self._lower_expr(d) for d in phi.result.ty.shape)
            strides = _row_major_strides(shape)
            tb_rm = _row_major_strides(tb.shape)
            eb_rm = _row_major_strides(eb.shape)
            tb_contig = (
              _is_const(tb.offset, 0)
              and tb.buf_var.type.elt == phi.result.dtype
              and len(tb.strides) == len(tb_rm)
              and all(_expr_eq(ts, st) for ts, st in zip(tb.strides, tb_rm))
            )
            eb_contig = (
              _is_const(eb.offset, 0)
              and eb.buf_var.type.elt == phi.result.dtype
              and len(eb.strides) == len(eb_rm)
              and all(_expr_eq(es, st) for es, st in zip(eb.strides, eb_rm))
            )
            if tb_contig and eb_contig and tb.buf_var.uid == eb.buf_var.uid and _expr_eq(tb.offset, eb.offset):
              self.tensor_bindings[phi.result.uid] = _BufferBinding(
                tb.buf_var,
                tb.offset,
                shape,
                strides,
                writable=tb.writable and eb.writable,
              )
            else:
              phi_buf = self._alloc_buf_var(phi.result)
              if tb_contig:
                then_b.append(ir.Assign(phi_buf, tb.buf_var))
              else:
                t_tmp = ir.Var(f"{phi_buf.name}_t", phi_buf.type)
                then_b.append(ir.Alloc(t_tmp, _flat_size(tb.shape), zero=False))
                self._own_buf(scope, t_tmp)
                self._emit_copy_tensor(tb, t_tmp, ops.ZERO, tb_rm, scope, then_b)
                then_b.append(ir.Assign(phi_buf, t_tmp))
              if eb_contig:
                else_b.append(ir.Assign(phi_buf, eb.buf_var))
              else:
                e_tmp = ir.Var(f"{phi_buf.name}_e", phi_buf.type)
                else_b.append(ir.Alloc(e_tmp, _flat_size(eb.shape), zero=False))
                self._own_buf(scope, e_tmp)
                self._emit_copy_tensor(eb, e_tmp, ops.ZERO, eb_rm, scope, else_b)
                else_b.append(ir.Assign(phi_buf, e_tmp))
              self.tensor_bindings[phi.result.uid] = _BufferBinding(phi_buf, ops.ZERO, shape, strides, writable=False)
        out.append(ir.If(self._lower_expr(s.cond), then_b, else_b))

      elif isinstance(s, ssa.ForRange):
        f_scope = s.scope if s.scope is not None else ir.Scope("loop", parent=scope)
        carry_slots: list[tuple[ssa.LoopCarry, ir.Var, _BufferBinding | None]] = []
        stolen_buf_uids: set[int] = set()
        host_for = self._is_host_scope(f_scope)
        mutated_iter_uids: set[int] = set()
        if host_for and any(c.iter_arg.is_tensor for c in s.carries):
          for sub_m in walk_ssa_stmts(s.body):
            if isinstance(sub_m, (SetItem, SetSlice)):
              mutated_iter_uids.add(sub_m.base.uid)
            elif isinstance(sub_m, ssa.Scatter):
              if isinstance(sub_m.init_tensor, tuple):
                mutated_iter_uids.update(t.uid for t in sub_m.init_tensor)
              else:
                mutated_iter_uids.add(sub_m.init_tensor.uid)
        for c in s.carries:
          if c.iter_arg.is_tensor:
            assert isinstance(c.iter_arg.ty, TensorType) and isinstance(c.init, ssa.Val)
            init_b = self.tensor_bindings[c.init.uid]
            shape = tuple(self._lower_expr(d) for d in c.iter_arg.ty.shape)
            strides = _row_major_strides(shape)
            can_steal = (
              init_b.writable
              and init_b.buf_var.uid not in stolen_buf_uids
              and cur_last_use is not None
              and stmt_idx is not None
              and (cur_last_use.get(c.init.uid, -1) <= stmt_idx)
            )
            can_refcount_init = (
              not can_steal
              and host_for
              and c.iter_arg.uid not in mutated_iter_uids
              and len(init_b.strides) == len(strides)
              and all(_expr_eq(a, b) for a, b in zip(init_b.strides, strides))
            )
            if can_steal:
              stolen_buf_uids.add(init_b.buf_var.uid)
              cbuf = init_b.buf_var
              cb = _BufferBinding(cbuf, init_b.offset, shape, init_b.strides, writable=True)
            elif can_refcount_init:
              cbuf = self._alloc_buf_var(c.result, suffix="_lc")
              out.append(ir.Assign(cbuf, init_b.buf_var))
              out.append(ir.Incref(cbuf))
              self._own_buf(scope, cbuf)
              if _is_const(init_b.offset, 0):
                cb_off: ir.Expr = ops.ZERO
              else:
                cb_off_v = ir.Var(f"{c.result.name}_lcoff", Int64)
                out.append(ir.Assign(cb_off_v, init_b.offset))
                cb_off = cb_off_v
              cb = _BufferBinding(cbuf, cb_off, shape, strides, writable=False)
            else:
              cbuf = self._alloc_buf_var(c.result, suffix="_lc")
              out.append(ir.Alloc(cbuf, _flat_size(shape), zero=False))
              self._own_buf(scope, cbuf)
              self._emit_copy_tensor(init_b, cbuf, ops.ZERO, strides, scope, out)
              cb = _BufferBinding(cbuf, ops.ZERO, shape, strides, writable=True)
            self.tensor_bindings[c.iter_arg.uid] = cb
            carry_slots.append((c, cbuf, cb))
          else:
            cv = self._scalar_var(c.result)
            out.append(ir.Assign(cv, _cast_if_needed(self._lower_expr(c.init), c.result.dtype)))
            self.scalar_vars[c.iter_arg.uid] = cv
            carry_slots.append((c, cv, None))
        if cur_exit_live is not None:
          exit_live = _live_after_pos(block, idx, cur_exit_live)
        elif cur_last_use is not None:
          exit_live = {u for u, pos in cur_last_use.items() if pos > idx}
        else:
          exit_live = set()
        # Any outer-defined SSA value read inside the loop body (other than carries) stays live across iterations
        for_local_defs: set[int] = {c.iter_arg.uid for c in s.carries}
        for sub_f in walk_ssa_stmts(s.body):
          for dv in ssa.ssa_stmt_defs(sub_f):
            for_local_defs.add(dv.uid)
          if isinstance(sub_f, (ssa.ForRange, ssa.While)):
            for ic in sub_f.carries:
              for_local_defs.add(ic.iter_arg.uid)
        for st_f in s.body:
          for u_rd in _collect_ssa_reads_stmt(st_f):
            if u_rd not in for_local_defs:
              exit_live.add(u_rd)
        for c in s.carries:
          for n in walk_ssa_expr(c.next_val):
            if isinstance(n, ssa.Val):
              exit_live.add(n.uid)
        body_lu = _compute_block_last_use(s.body, exit_live, self.ancestors) if s.carries else None
        body = self._lower_block(
          s.body,
          f_scope,
          top_level=False,
          block_last_use=body_lu,
          block_exit_live=exit_live if s.carries else None,
        )
        self._emit_loop_carry_updates(carry_slots, f_scope, body)
        if f_scope.owned and not any(isinstance(st, ir.ReleaseScope) and st.scope is f_scope for st in body):
          body.append(ir.ReleaseScope(f_scope))
        out.append(
          ir.ForRange(
            s.var,
            self._lower_expr(s.start),
            self._lower_expr(s.stop),
            self._lower_expr(s.step),
            body,
            f_scope,
            s.simd,
            s.reduction,
          )
        )

      elif isinstance(s, ssa.While):
        w_scope = s.scope if s.scope is not None else ir.Scope("loop", parent=scope)
        carry_slots_w: list[tuple[ssa.LoopCarry, ir.Var, _BufferBinding | None]] = []
        stolen_buf_uids_w: set[int] = set()
        for c in s.carries:
          if c.iter_arg.is_tensor:
            assert isinstance(c.iter_arg.ty, TensorType) and isinstance(c.init, ssa.Val)
            init_b = self.tensor_bindings[c.init.uid]
            shape = tuple(self._lower_expr(d) for d in c.iter_arg.ty.shape)
            strides = _row_major_strides(shape)
            can_steal = (
              init_b.writable
              and init_b.buf_var.uid not in stolen_buf_uids_w
              and cur_last_use is not None
              and stmt_idx is not None
              and (cur_last_use.get(c.init.uid, -1) <= stmt_idx)
            )
            if can_steal:
              stolen_buf_uids_w.add(init_b.buf_var.uid)
              cbuf = init_b.buf_var
              cb = _BufferBinding(cbuf, init_b.offset, shape, init_b.strides, writable=True)
            else:
              cbuf = self._alloc_buf_var(c.result, suffix="_wc")
              out.append(ir.Alloc(cbuf, _flat_size(shape), zero=False))
              self._own_buf(scope, cbuf)
              self._emit_copy_tensor(init_b, cbuf, ops.ZERO, strides, scope, out)
              cb = _BufferBinding(cbuf, ops.ZERO, shape, strides, writable=True)
            self.tensor_bindings[c.iter_arg.uid] = cb
            carry_slots_w.append((c, cbuf, cb))
          else:
            cv = self._scalar_var(c.result)
            out.append(ir.Assign(cv, _cast_if_needed(self._lower_expr(c.init), c.result.dtype)))
            self.scalar_vars[c.iter_arg.uid] = cv
            carry_slots_w.append((c, cv, None))
        w_body: list[ir.Stmt] = []
        if s.cond_body:
          w_body.extend(self._lower_block(s.cond_body, w_scope, top_level=False))
        if s.cond is not None:
          w_body.append(ir.If(ops.lnot(self._lower_expr(s.cond)), [ir.Break()], []))
        if cur_exit_live is not None:
          exit_live_w = _live_after_pos(block, idx, cur_exit_live)
        elif cur_last_use is not None:
          exit_live_w = {u for u, pos in cur_last_use.items() if pos > idx}
        else:
          exit_live_w = set()
        w_local_defs: set[int] = {c.iter_arg.uid for c in s.carries}
        for sub_w in walk_ssa_stmts(s.body):
          for dv in ssa.ssa_stmt_defs(sub_w):
            w_local_defs.add(dv.uid)
          if isinstance(sub_w, (ssa.ForRange, ssa.While)):
            for ic in sub_w.carries:
              w_local_defs.add(ic.iter_arg.uid)
        for st_w in s.body:
          for u_rd in _collect_ssa_reads_stmt(st_w):
            if u_rd not in w_local_defs:
              exit_live_w.add(u_rd)
        for c in s.carries:
          for n in walk_ssa_expr(c.next_val):
            if isinstance(n, ssa.Val):
              exit_live_w.add(n.uid)
        body_lu_w = _compute_block_last_use(s.body, exit_live_w, self.ancestors) if s.carries else None
        w_body.extend(
          self._lower_block(
            s.body,
            w_scope,
            top_level=False,
            block_last_use=body_lu_w,
            block_exit_live=exit_live_w if s.carries else None,
          )
        )
        self._emit_loop_carry_updates(carry_slots_w, w_scope, w_body)
        if w_scope.owned and not any(isinstance(st, ir.ReleaseScope) and st.scope is w_scope for st in w_body):
          w_body.append(ir.ReleaseScope(w_scope))
        out.append(ir.While(w_body, w_scope))

      elif isinstance(s, ssa.StopGrad):
        if s.result.is_tensor:
          assert isinstance(s.value, ssa.Val)
          bb = self.tensor_bindings[s.value.uid]
          if self.preserve_stop_grad:
            sg_buf = ir.Var(f"{s.result.name}_sg", bb.buf_var.type)
            out.append(ir.Assign(sg_buf, ir.RtCall("__pk_stop_grad_buf", (bb.buf_var,), bb.buf_var.type, pure=True)))
            self.tensor_bindings[s.result.uid] = _BufferBinding(sg_buf, bb.offset, bb.shape, bb.strides, writable=False)
          else:
            self.tensor_bindings[s.result.uid] = _BufferBinding(
              bb.buf_var, bb.offset, bb.shape, bb.strides, writable=False
            )
        else:
          sv = self._scalar_var(s.result)
          val_e = _cast_if_needed(self._lower_expr(s.value), s.result.dtype)
          if self.preserve_stop_grad:
            out.append(ir.Assign(sv, ir.RtCall("__pk_stop_grad", (val_e,), s.result.dtype, pure=True)))
          else:
            out.append(ir.Assign(sv, val_e))

      elif isinstance(s, ssa.Checkpoint):
        out.extend(self._lower_block(s.body, scope, continuation=remaining(idx + 1)))
        for r, y in zip(s.results, s.yields):
          if r.is_tensor:
            assert isinstance(y, ssa.Val)
            self.tensor_bindings[r.uid] = self.tensor_bindings[y.uid]
          else:
            sv = self._scalar_var(r)
            out.append(ir.Assign(sv, _cast_if_needed(self._lower_expr(y), r.dtype)))

      elif isinstance(s, ssa.CustomAD):
        out.extend(self._lower_block(s.primal_body, scope, continuation=remaining(idx + 1)))
        pairs_cad = list(zip((*s.outputs, *s.residuals), (*s.primal_yields, *s.residual_yields)))
        for r, y in pairs_cad:
          if not r.is_tensor:
            sv = self._scalar_var(r)
            out.append(ir.Assign(sv, _cast_if_needed(self._lower_expr(y), r.dtype)))
        for r, y in pairs_cad:
          if r.is_tensor:
            assert isinstance(y, ssa.Val) and isinstance(r.ty, TensorType)
            y_bb = self.tensor_bindings[y.uid]
            r_shape = tuple(self._lower_expr(d) for d in r.ty.shape)
            self.tensor_bindings[r.uid] = _BufferBinding(
              y_bb.buf_var, y_bb.offset, r_shape, _row_major_strides(r_shape), writable=False
            )

      elif isinstance(s, ssa.CallSub):
        orig_sub = self.ssa_fn.subfunctions[s.sub_idx] if 0 <= s.sub_idx < len(self.ssa_fn.subfunctions) else None
        if isinstance(orig_sub, ssa.Function):
          ir_args: list[ir.Expr] = []
          for pi, a in enumerate(s.args):
            if isinstance(a, ssa.Val) and a.is_tensor:
              bb = self.tensor_bindings[a.uid]
              sub_p = orig_sub.params[pi] if pi < len(orig_sub.params) else None
              expects_contig = isinstance(sub_p, ssa.Val) and (sub_p.uid not in orig_sub.param_layouts)
              if expects_contig and not self._is_contiguous_zero_offset(bb):
                cbuf = self._emit_contig_copy(bb, scope, out, own_in_scope=True)
                ir_args.append(cbuf)
              else:
                ir_args.append(bb.buf_var)
            else:
              ir_args.append(self._lower_expr(a))
          outs_vars_opt: list[ir.Var | None] = [None] * len(s.outs)
          # Define scalar outs first so tensor out shapes referencing them resolve cleanly
          for idx_o, sv in enumerate(s.outs):
            if sv.is_scalar:
              pref = s.ir_outs[idx_o] if idx_o < len(s.ir_outs) else None
              outs_vars_opt[idx_o] = self._scalar_var(sv, preferred=pref)
          for idx_o, sv in enumerate(s.outs):
            if sv.is_tensor:
              assert isinstance(sv.ty, TensorType)
              ov = ir.Var(sv.name, BufType(sv.ty.dtype))
              self.allocated_buf_uids.add(ov.uid)
              self._own_buf(scope, ov)
              o_shp = tuple(self._lower_expr(d) for d in sv.ty.shape)
              self.tensor_bindings[sv.uid] = _BufferBinding(
                ov, ops.ZERO, o_shp, _row_major_strides(o_shp), writable=True
              )
              outs_vars_opt[idx_o] = ov
          target_sub_idx = self._top_sub_remap.get(s.sub_idx, s.sub_idx)
          out.append(ir.CallSub(target_sub_idx, tuple(ir_args), tuple(outs_vars_opt), s.slot_base))  # type: ignore[arg-type]
        else:
          args = tuple(self._lower_expr(a) for a in s.args)
          outs_vars: list[ir.Var] = []
          for idx_o, sv in enumerate(s.outs):
            pref = s.ir_outs[idx_o] if idx_o < len(s.ir_outs) else None
            if isinstance(sv.ty, BufType):
              ov = pref if pref is not None else ir.Var(sv.name, sv.ty)
              self.allocated_buf_uids.add(ov.uid)
              if ov.uid in self.ssa_fn.orig_owned_bufs:
                self._own_buf(scope, ov)
            else:
              ov = self._scalar_var(sv, preferred=pref)
            outs_vars.append(ov)
          target_sub_idx = self._top_sub_remap.get(s.sub_idx, s.sub_idx)
          out.append(ir.CallSub(target_sub_idx, args, tuple(outs_vars), s.slot_base))

      elif isinstance(s, ssa.LegacyStmt):
        ls = self._lower_legacy_stmt(s.stmt)
        if isinstance(ls, ir.Alloc) and not ls.stack:
          self._own_buf(scope, ls.var)
        elif isinstance(ls, (ir.If, ir.ForRange, ir.While, ir.Release, ir.Assign)) and self.ssa_fn.orig_owned_bufs:
          # Preserve top-level ownership of any buffers or refcount slots inside legacy
          # statements that originally belonged to fn.scope.owned (e.g. Alloc/Filter/Expand/
          # CallSub inside ir.If or ping-pong keep_* slots released inside ir.ForRange/While).
          for st in ir.walk_stmts([ls]):
            if isinstance(st, ir.Alloc) and not st.stack:
              if st.var.uid in self.ssa_fn.orig_owned_bufs:
                self._own_buf(self.fn_scope, st.var)
            elif isinstance(st, ir.IndexFilter):
              if st.out.uid in self.ssa_fn.orig_owned_bufs:
                self._own_buf(self.fn_scope, st.out)
            elif isinstance(st, ir.IndexExpand):
              for bv in (st.offsets, *(b for b, _ in st.values)):
                if bv.uid in self.ssa_fn.orig_owned_bufs:
                  self._own_buf(self.fn_scope, bv)
            elif isinstance(st, ir.CallSub):
              for ov in st.outs:
                if isinstance(ov.type, BufType) and ov.uid in self.ssa_fn.orig_owned_bufs:
                  self._own_buf(self.fn_scope, ov)
            elif isinstance(st, ir.Release):
              if st.var.uid in self.ssa_fn.orig_owned_bufs:
                self._own_buf(self.fn_scope, st.var)
            elif isinstance(st, ir.Assign) and isinstance(st.var.type, BufType):
              if st.var.uid in self.ssa_fn.orig_owned_bufs:
                self._own_buf(self.fn_scope, st.var)
        out.append(ls)

    return out

  def _lower_recur_hyperplane(
    self, s: ssa.Recur, shape: tuple[ir.Expr, ...], scope: ir.Scope, out: list[ir.Stmt]
  ) -> None:
    """Lower a tensor-returning or negative-normal `ssa.Recur` via hyperplane sweep.

    Supports arbitrary rank (>= 1), arbitrary strictly-causal offsets (positive or
    negative under `s.normal`), multi-field state, boundary `init_regions`,
    and optional 2D diagonal `band`.
    """
    from ..ndtypes import Bool

    rank = len(shape)
    normal = s.normal if s.normal is not None else tuple(1 for _ in shape)
    strides = _row_major_strides(shape)
    total_elems = _flat_size(shape)
    band = None if s.band is None else self._lower_expr(s.band)

    # Allocate one contiguous buffer per state field (zero-initialized when banded or scalar-only)
    field_bufs: list[ir.Var] = []
    for f_idx, r in enumerate(s.results):
      buf = self._alloc_buf_var(r, suffix="" if r.is_tensor else f"_grid{f_idx}")
      out.append(ir.Alloc(buf, total_elems, zero=band is not None))
      self._own_buf(scope, buf)
      if r.is_tensor:
        self.tensor_bindings[r.uid] = _BufferBinding(buf, ops.ZERO, shape, strides, writable=True)
      field_bufs.append(buf)

    # Default scalar results when domain is empty
    boundaries = tuple(tuple(self._lower_expr(e) for e in reg.values) for reg in s.init_regions)
    initial = tuple(self._lower_expr(e) for e in s.initial) if s.initial else (boundaries[0] if boundaries else ())
    scalar_res_vars: list[ir.Var | None] = []
    for f_idx, r in enumerate(s.results):
      if r.is_scalar:
        rv = self._scalar_var(r)
        init_e = initial[f_idx] if f_idx < len(initial) else ir.Const(0, r.dtype)
        out.append(ir.Assign(rv, _cast_if_needed(init_e, r.dtype)))
        scalar_res_vars.append(rv)
      else:
        scalar_res_vars.append(None)

    nonempty: ir.Expr = ops.cmp("gt", shape[0], ops.ZERO)
    for d in shape[1:]:
      nonempty = ops.land(nonempty, ops.cmp("gt", d, ops.ZERO))

    # Hyperplane geometry (matches lower_stencil)
    pivot = min((i for i, h in enumerate(normal) if h), key=lambda i: abs(normal[i]))
    others = tuple(i for i in range(rank) if i != pivot)
    lo: ir.Expr = ops.ZERO
    hi: ir.Expr = ops.ZERO
    for weight, extent in zip(normal, shape):
      contrib = ops.imul(ir.Const(weight, Int64), ops.isub(extent, ops.ONE))
      if weight < 0:
        lo = ops.iadd(lo, contrib)
      else:
        hi = ops.iadd(hi, contrib)
    first_plane = ir.Var("rec_p0", Int64)
    span = ir.Var("rec_span", Int64)
    plane = ir.Var("rec_plane", Int64)

    live_blk: list[ir.Stmt] = [
      ir.Assign(first_plane, lo),
      ir.Assign(span, ops.iadd(ops.isub(hi, first_plane), ops.ONE)),
    ]

    wf_scope = ir.Scope("wavefront", parent=scope)
    cell_blk: list[ir.Stmt] = []
    for k_off, (delta, preds, reg) in enumerate(zip(s.offsets, s.predecessors, s.init_regions)):
      # Neighbor coordinate is `coords + delta` (delta is strictly causal: dot(normal, delta) < 0)
      nbr_coords: list[ir.Expr] = []
      inside: ir.Expr = ir.Const(True, Bool)
      for coord, dim, d_off in zip(s.indices, shape, delta):
        nc = coord if d_off == 0 else ops.iadd(coord, ir.Const(d_off, Int64))
        nbr_coords.append(nc)
        if d_off < 0:
          inside = ops.land(inside, ops.cmp("ge", nc, ops.ZERO))
        elif d_off > 0:
          inside = ops.land(inside, ops.cmp("lt", nc, dim))
      if band is not None and rank == 2:
        if s.legacy_edges:
          if k_off == 0:
            inside = ops.land(inside, ops.cmp("le", ops.isub(s.indices[1], ops.isub(s.indices[0], ops.ONE)), band))
          elif k_off == 1:
            inside = ops.land(inside, ops.cmp("le", ops.isub(s.indices[0], ops.isub(s.indices[1], ops.ONE)), band))
        else:
          diff_nbr = ops.isub(nbr_coords[0], nbr_coords[1])
          abs_nbr = ops.imax(diff_nbr, ops.isub(ops.ZERO, diff_nbr))
          inside = ops.land(inside, ops.cmp("le", abs_nbr, band))
      nbr_flat = _flat_index(ops.ZERO, tuple(nbr_coords), strides)
      then_b = [ir.Assign(pv, _cast_if_needed(ir.Load(buf, nbr_flat), pv.type)) for pv, buf in zip(preds, field_bufs)]
      else_b = self._lower_block(reg.body, wf_scope, top_level=False)
      for f_i, (pv, bv) in enumerate(zip(preds, reg.values)):
        if s.legacy_edges and k_off == 2 and len(s.init_regions) >= 3:
          top_e = _cast_if_needed(self._lower_expr(s.init_regions[0].values[f_i]), pv.type)
          left_e = _cast_if_needed(self._lower_expr(s.init_regions[1].values[f_i]), pv.type)
          cor_e = _cast_if_needed(initial[f_i] if f_i < len(initial) else self._lower_expr(bv), pv.type)
          bnd_val = ops.select(
            ops.cmp("gt", s.indices[1], ops.ZERO),
            top_e,
            ops.select(ops.cmp("gt", s.indices[0], ops.ZERO), left_e, cor_e),
          )
        else:
          bnd_val = _cast_if_needed(self._lower_expr(bv), pv.type)
        else_b.append(ir.Assign(pv, bnd_val))
      cell_blk.append(ir.If(inside, then_b, else_b))

    cell_blk.extend(self._lower_block(s.step_body, wf_scope, top_level=False))
    cur_flat = _flat_index(ops.ZERO, s.indices, strides)
    for buf, nv in zip(field_bufs, s.next_vals):
      cell_blk.append(ir.Store(buf, cur_flat, _cast_if_needed(self._lower_expr(nv), buf.type.elt)))

    first_var = s.indices[pivot]
    numerator: ir.Expr = ops.iadd(plane, first_plane)
    for i_ax in others:
      numerator = ops.isub(numerator, ops.imul(ir.Const(normal[i_ax], Int64), s.indices[i_ax]))
    coeff = normal[pivot]
    if coeff == 1:
      first_expr = numerator
    elif coeff == -1:
      first_expr = ops.isub(ops.ZERO, numerator)
    else:
      first_expr = ops.idiv(numerator, ir.Const(coeff, Int64))

    valid: ir.Expr = ops.land(ops.cmp("ge", first_var, ops.ZERO), ops.cmp("lt", first_var, shape[pivot]))
    if abs(coeff) != 1:
      valid = ops.land(valid, ops.cmp("eq", ops.imul(first_var, ir.Const(coeff, Int64)), numerator))
    if band is not None and rank == 2:
      diff_cur = ops.isub(s.indices[0], s.indices[1])
      abs_cur = ops.imax(diff_cur, ops.isub(ops.ZERO, diff_cur))
      valid = ops.land(valid, ops.cmp("le", abs_cur, band))

    # Single-axis recurrence (rank >= 2, unbanded): all non-pivot axes have zero
    # normal weight and zero offset across every dependency, so every lane along
    # `others` is completely independent — hoist IndexMap(others) OUTSIDE the
    # sequential scan loop along `pivot` for a single parallel launch.
    if (
      rank >= 2
      and band is None
      and abs(normal[pivot]) == 1
      and all(normal[i_ax] == 0 for i_ax in others)
      and all(delta[i_ax] == 0 for delta in s.offsets for i_ax in others)
    ):
      lane_scope = ir.Scope("map", parent=scope)
      scan_loop_scope = ir.Scope("loop", parent=lane_scope)
      first_var = s.indices[pivot]
      coord_expr: ir.Expr = plane if normal[pivot] == 1 else ops.isub(ops.isub(shape[pivot], ops.ONE), plane)
      step_stmts = [ir.Assign(first_var, coord_expr), *cell_blk, ir.ReleaseScope(scan_loop_scope)]
      lane_body: list[ir.Stmt] = [
        ir.ForRange(plane, ops.ZERO, shape[pivot], ops.ONE, step_stmts, scan_loop_scope),
        ir.ReleaseScope(lane_scope),
      ]
      tail_shape = tuple(shape[i_ax] for i_ax in others)
      tail_axes = tuple(s.indices[i_ax] for i_ax in others)
      live_blk = [ir.IndexMap(tail_shape, tail_axes, lane_body, lane_scope, ordered=False, parallel=True, loc=s.loc)]
      if any(rv is not None for rv in scalar_res_vars):
        corner = tuple(ops.isub(d, ops.ONE) for d in shape)
        corner_flat = _flat_index(ops.ZERO, corner, strides)
        for rv, buf in zip(scalar_res_vars, field_bufs):
          if rv is not None:
            live_blk.append(ir.Assign(rv, _cast_if_needed(ir.Load(buf, corner_flat), rv.type)))
      out.append(ir.If(nonempty, live_blk, []))
      return

    step_body: list[ir.Stmt] = [ir.Assign(first_var, first_expr), ir.If(valid, cell_blk, [])]
    if rank == 1:
      loop_body = step_body
    else:
      tail_shape = tuple(shape[i_ax] for i_ax in others)
      tail_axes = tuple(s.indices[i_ax] for i_ax in others)
      loop_body = [ir.IndexMap(tail_shape, tail_axes, step_body, wf_scope, ordered=False, parallel=True, loc=s.loc)]

    live_blk.append(ir.ForRange(plane, ops.ZERO, span, ops.ONE, loop_body, ir.Scope("loop", parent=scope)))

    # Read final corner for any scalar results (always (dim - 1, ..., dim - 1) matching IndexWavefront)
    if any(rv is not None for rv in scalar_res_vars):
      corner = tuple(ops.isub(d, ops.ONE) for d in shape)
      corner_flat = _flat_index(ops.ZERO, corner, strides)
      for rv, buf in zip(scalar_res_vars, field_bufs):
        if rv is not None:
          live_blk.append(ir.Assign(rv, _cast_if_needed(ir.Load(buf, corner_flat), rv.type)))

    out.append(ir.If(nonempty, live_blk, []))

  def _lower_recur(self, s: ssa.Recur, scope: ir.Scope, out: list[ir.Stmt]) -> None:
    """Lower `ssa.Recur`:
    * `rank == 1` and `offsets == ((-1,),)` -> `ir.IndexScan` (enabling 3-stage parallel chunk scan)
    * N-D scalar-returning with non-negative normal -> `ir.IndexWavefront` (negating causal offsets)
    * tensor-returning or negative-normal `ssa.Recur` -> hyperplane sweep storing into output buffers.
    """
    shape = tuple(self._lower_expr(d) for d in s.shape)

    if s.is_1d_scan:
      n_expr = shape[0]
      idx_v = s.indices[0]
      sc_scope = ir.Scope("scan", parent=scope)
      body = self._lower_block(s.step_body, sc_scope, top_level=False)

      if s.scan_fold is not None:
        fold = self._lower_fold(s.scan_fold)
        fold_res_vars = [fold.result, *(c.result for c in fold.carries)]
        if any(r.is_tensor for r in s.results):
          emit: list[ir.Stmt] = []
          for r, rv in zip(s.results, fold_res_vars):
            if r.is_tensor:
              buf = self._alloc_buf_var(r)
              out.append(ir.Alloc(buf, n_expr, zero=False))
              self._own_buf(scope, buf)
              self.tensor_bindings[r.uid] = _BufferBinding(buf, ops.ZERO, (n_expr,), (ops.ONE,), writable=True)
              emit.append(ir.Store(buf, idx_v, _cast_if_needed(rv, buf.type.elt)))
            else:
              self.scalar_vars[r.uid] = rv
        else:
          emit = self._lower_block(s.scan_emit, sc_scope, top_level=False)
          for r, rv in zip(s.results, fold_res_vars):
            self.scalar_vars[r.uid] = rv
        scan_par = s.op_schedule.is_parallel if s.op_schedule is not None else s.parallel
        out.append(
          ir.IndexScan(
            n_expr,
            idx_v,
            body,
            fold,
            emit,
            sc_scope,
            parallel=scan_par,
            loc=s.loc,
            schedule=s.op_schedule,
            schedule_hint=self._lower_tile_hint(s.schedule_hint),
          )
        )
        return

      # Direct 1D ssa.Recur without pre-built scan_fold: synthesize ir.Fold (+ ir.Carry for multi-field)!
      k_fields = len(s.fields)
      ft0 = s.fields[0]
      a_var0 = s.predecessors[0][0] if s.predecessors else ir.Var("scan_a0", ft0)
      b_var0 = ir.Var("scan_b0", ft0)
      res_var0 = ir.Var("scan_run0", ft0)
      init_expr0 = self._lower_expr(s.init_regions[0].values[0]) if s.init_regions else None
      nv_expr0 = self._lower_expr(s.next_vals[0]) if s.next_vals else b_var0
      carries: list[ir.Carry] = []
      res_vars: list[ir.Var] = [res_var0]
      for f_idx in range(1, k_fields):
        ftf = s.fields[f_idx]
        af = s.predecessors[0][f_idx] if s.predecessors else ir.Var(f"scan_a{f_idx}", ftf)
        bf = ir.Var(f"scan_b{f_idx}", ftf)
        rf = ir.Var(f"scan_run{f_idx}", ftf)
        init_f = self._lower_expr(s.init_regions[0].values[f_idx]) if s.init_regions else None
        nv_f = self._lower_expr(s.next_vals[f_idx]) if f_idx < len(s.next_vals) else bf
        carries.append(
          ir.Carry(
            result=rf,
            value=ir.Const(0, ftf),
            a=af,
            b=bf,
            combined=_cast_if_needed(nv_f, ftf),
            init=init_f,
          )
        )
        res_vars.append(rf)
      # Move step_body into fold.combine so all predecessor vars are in scope!
      fold = ir.Fold(
        result=res_var0,
        value=ir.Const(0, ft0),
        a=a_var0,
        b=b_var0,
        combine=body,
        combined=_cast_if_needed(nv_expr0, ft0),
        init=init_expr0,
        op=None,
        carries=carries,
      )
      emit = []
      scalar_out_bufs: list[tuple[ssa.Val, ir.Var, ir.Expr]] = []
      for f_idx, (r, rv) in enumerate(zip(s.results, res_vars)):
        if r.is_tensor:
          buf = self._alloc_buf_var(r)
          out.append(ir.Alloc(buf, n_expr, zero=False))
          self._own_buf(scope, buf)
          self.tensor_bindings[r.uid] = _BufferBinding(buf, ops.ZERO, (n_expr,), (ops.ONE,), writable=True)
          emit.append(ir.Store(buf, idx_v, _cast_if_needed(rv, buf.type.elt)))
        else:
          # IndexScan only binds fold.result inside emit; stash final scalar via 1-element cell
          cell = ir.Var(f"{r.name}_last", BufType(r.dtype))
          out.append(ir.Alloc(cell, ops.ONE, zero=False))
          self._own_buf(scope, cell)
          init_e = (
            self._lower_expr(s.initial[f_idx])
            if f_idx < len(s.initial)
            else (self._lower_expr(s.init_regions[0].values[f_idx]) if s.init_regions else ir.Const(0, r.dtype))
          )
          out.append(ir.Store(cell, ops.ZERO, _cast_if_needed(init_e, r.dtype)))
          emit.append(ir.Store(cell, ops.ZERO, _cast_if_needed(rv, r.dtype)))
          scalar_out_bufs.append((r, cell, init_e))
      scan_par = s.op_schedule.is_parallel if s.op_schedule is not None else s.parallel
      out.append(
        ir.IndexScan(
          n_expr,
          idx_v,
          [],
          fold,
          emit,
          sc_scope,
          parallel=scan_par,
          loc=s.loc,
          schedule=s.op_schedule,
          schedule_hint=self._lower_tile_hint(s.schedule_hint),
        )
      )
      for r, cell, _ in scalar_out_bufs:
        sv = self._scalar_var(r)
        out.append(ir.Assign(sv, ir.Load(cell, ops.ZERO)))
      return

    if s.scan_fold is not None and len(shape) >= 2 and len(s.offsets) == 1:
      ax_hits = [d for d, o in enumerate(s.offsets[0]) if o == -1]
      if len(ax_hits) == 1 and all(o == 0 for d, o in enumerate(s.offsets[0]) if d != ax_hits[0]):
        scan_ax = ax_hits[0]
        strides = _row_major_strides(shape)
        total_elems = _flat_size(shape)
        map_scope = ir.Scope("map", parent=scope)
        sc_scope = ir.Scope("scan", parent=map_scope)
        body = self._lower_block(s.step_body, sc_scope, top_level=False)
        fold = self._lower_fold(s.scan_fold)
        fold_res_vars = [fold.result, *(c.result for c in fold.carries)]
        full_flat = _flat_index(ops.ZERO, s.indices, strides)
        emit_stmts: list[ir.Stmt] = []
        for r, rv in zip(s.results, fold_res_vars):
          if r.is_tensor:
            buf = self._alloc_buf_var(r)
            out.append(ir.Alloc(buf, total_elems, zero=False))
            self._own_buf(scope, buf)
            self.tensor_bindings[r.uid] = _BufferBinding(buf, ops.ZERO, shape, strides, writable=True)
            emit_stmts.append(ir.Store(buf, full_flat, _cast_if_needed(rv, buf.type.elt)))
          else:
            self.scalar_vars[r.uid] = rv
        lead_axes = [d for d in range(len(shape)) if d != scan_ax]
        lead_shape = tuple(shape[d] for d in lead_axes)
        lead_vars = tuple(s.indices[d] for d in lead_axes)
        sc_stmt = ir.IndexScan(
          shape[scan_ax],
          s.indices[scan_ax],
          body,
          fold,
          emit_stmts,
          sc_scope,
          parallel=False,
          loc=s.loc,
          schedule=s.op_schedule,
          schedule_hint=self._lower_tile_hint(s.schedule_hint),
        )
        out.append(
          ir.IndexMap(
            lead_shape,
            lead_vars,
            [sc_stmt, ir.ReleaseScope(map_scope)],
            map_scope,
            ordered=False,
            parallel=s.parallel,
            loc=s.loc,
          )
        )
        return

    # Tensor-returning, 1D non-standard, or non-legacy banded ssa.Recur -> hyperplane sweep
    normal = s.normal if s.normal is not None else tuple(1 for _ in shape)
    if len(shape) < 2 or any(r.is_tensor for r in s.results) or (s.band is not None and not s.legacy_edges):
      self._lower_recur_hyperplane(s, shape, scope, out)
      return

    # N-D scalar causal recurrence -> IndexWavefront (negate negative causal offsets back to positive step vectors!)
    pos_offsets = tuple(tuple(-d for d in delta) for delta in s.offsets)
    wf_scope = ir.Scope("wavefront", parent=scope)
    boundaries = tuple(tuple(self._lower_expr(e) for e in reg.values) for reg in s.init_regions)
    initial = tuple(self._lower_expr(e) for e in s.initial) if s.initial else (boundaries[0] if boundaries else ())
    step_body = self._lower_block(s.step_body, wf_scope, top_level=False)
    next_vals = tuple(self._lower_expr(e) for e in s.next_vals)
    res_vars = tuple(self._scalar_var(r) for r in s.results)
    band = None if s.band is None else self._lower_expr(s.band)
    max_val = best_i = best_j = None
    if s.track_max and s.max_results is not None:
      max_val = self._scalar_var(s.max_results[0])
      best_i = self._scalar_var(s.max_results[1])
      best_j = self._scalar_var(s.max_results[2])
    out.append(
      ir.IndexWavefront(
        shape=shape,
        coords=s.indices,
        offsets=pos_offsets,
        predecessors=s.predecessors,
        boundaries=boundaries,
        initial=initial,
        body=step_body,
        next_vals=next_vals,
        results=res_vars,
        scope=wf_scope,
        normal=normal,
        legacy_edges=s.legacy_edges,
        band=band,
        track_max=s.track_max,
        max_val=max_val,
        best_i=best_i,
        best_j=best_j,
        loc=s.loc,
        schedule=s.op_schedule,
        schedule_hint=self._lower_tile_hint(s.schedule_hint),
      )
    )

  def _lower_expand(self, s: ssa.Expand, scope: ir.Scope, out: list[ir.Stmt]) -> None:
    shape = tuple(self._lower_expr(d) for d in s.shape)
    n_expr = shape[0]
    idx_v = s.indices[0]

    if s.is_filter:
      assert s.keep_expr is not None
      f_scope = ir.Scope("filter", parent=scope)
      body = self._lower_block(s.count_body, f_scope, top_level=False)
      keep = self._lower_expr(s.keep_expr)
      out_buf = self._alloc_buf_var(s.flat_results[0])
      cnt_var = self._scalar_var(s.total_result)
      self._own_buf(scope, out_buf)
      self.tensor_bindings[s.flat_results[0].uid] = _BufferBinding(
        out_buf, ops.ZERO, (cnt_var,), (ops.ONE,), writable=True
      )
      filt_par = s.op_schedule.is_parallel if s.op_schedule is not None else s.parallel
      out.append(
        ir.IndexFilter(
          n_expr,
          idx_v,
          body,
          keep,
          out_buf,
          cnt_var,
          f_scope,
          parallel=filt_par,
          loc=s.loc,
          schedule=s.op_schedule,
          schedule_hint=self._lower_tile_hint(s.schedule_hint),
        )
      )
      return

    assert s.count_expr is not None
    c_scope = ir.Scope("expand_count", parent=scope)
    e_scope = ir.Scope("expand_emit", parent=scope)
    c_body = self._lower_block(s.count_body, c_scope, top_level=False)
    c_expr = self._lower_expr(s.count_expr)
    emit_idx = s.emit_index if s.emit_index is not None else ir.Var("emit_k", Int64)
    e_body = self._lower_block(s.emit_body, e_scope, top_level=False)
    e_exprs = [self._lower_expr(e) for e in s.emit_exprs]

    total_var = self._scalar_var(s.total_result)
    if s.offsets_result is not None:
      off_buf = self._alloc_buf_var(s.offsets_result)
      self.tensor_bindings[s.offsets_result.uid] = _BufferBinding(
        off_buf, ops.ZERO, (ops.iadd(n_expr, ops.ONE),), (ops.ONE,), writable=True
      )
    else:
      off_buf = ir.Var("exp_off", BufType(Int64))
      self.allocated_buf_uids.add(off_buf.uid)
    self._own_buf(scope, off_buf)

    val_pairs: list[tuple[ir.Var, ir.Expr]] = []
    for fr, ee in zip(s.flat_results, e_exprs):
      vbuf = self._alloc_buf_var(fr)
      self._own_buf(scope, vbuf)
      self.tensor_bindings[fr.uid] = _BufferBinding(vbuf, ops.ZERO, (total_var,), (ops.ONE,), writable=True)
      val_pairs.append((vbuf, _cast_if_needed(ee, vbuf.type.elt)))

    out.append(
      ir.IndexExpand(
        n_expr,
        idx_v,
        c_body,
        c_expr,
        emit_idx,
        e_body,
        val_pairs,
        off_buf,
        total_var,
        c_scope,
        e_scope,
        parallel=s.op_schedule.is_parallel if s.op_schedule is not None else s.parallel,
        loc=s.loc,
        schedule=s.op_schedule,
        schedule_hint=self._lower_tile_hint(s.schedule_hint),
      )
    )

  def _lower_scatter(
    self,
    s: ssa.Scatter,
    stmt_idx: int | None,
    scope: ir.Scope,
    out: list[ir.Stmt],
    *,
    last_use_map: dict[int, int] | None = None,
  ) -> None:
    shape = tuple(self._lower_expr(d) for d in s.shape)
    # Check whether any TensorGet inside body/dests/where/updates reads an alias of init_tensor
    read_buf_uids: set[int] = set()
    scatter_exprs: list[ir.Expr] = [*s.dests, *(u.value for u in s.updates)]
    if s.where is not None:
      scatter_exprs.append(s.where)
    for sub in walk_ssa_stmts(s.body):
      scatter_exprs.extend(ssa_stmt_reads(sub))
    for ex in scatter_exprs:
      for node in walk_ssa_expr(ex):
        if isinstance(node, TensorGet):
          tb = self.tensor_bindings.get(node.tensor.uid)
          if tb is not None:
            read_buf_uids.add(tb.buf_var.uid)

    dst_bindings: list[_BufferBinding] = []
    claimed_buf_uids: set[int] = set()
    for init_t, res_t in zip(s.init_tensors, s.result_tensors):
      init_b = self.tensor_bindings[init_t.uid]
      buf_uid = init_b.buf_var.uid
      must_cow = (buf_uid in read_buf_uids) or (buf_uid in claimed_buf_uids)
      db = self._prepare_mutated_binding(
        init_t, res_t, stmt_idx, scope, out, force_cow=must_cow, last_use_map=last_use_map
      )
      if db.buf_var.uid == buf_uid:
        claimed_buf_uids.add(buf_uid)
      dst_bindings.append(db)

    sc_scope = ir.Scope("scatter", parent=scope)
    body = self._lower_block(s.body, sc_scope, top_level=False)
    dests = tuple(self._lower_expr(d) for d in s.dests)
    target = (
      dests[0]
      if len(dests) == 1 and _is_const(dst_bindings[0].offset, 0) and _is_const(dst_bindings[0].strides[0], 1)
      else _flat_index(
        dst_bindings[0].offset, dests, dst_bindings[0].strides, shape=dst_bindings[0].shape, defs=self.const_defs
      )
    )
    dest_size = self._lower_expr(s.dest_size) if s.dest_size is not None else _flat_size(dst_bindings[0].shape)
    where = None if s.where is None else self._lower_expr(s.where)

    ir_updates: list[ir.ScatterUpdate] = []
    has_assign = False
    for u, db in zip(s.updates, dst_bindings):
      op_name = u.op
      lowered_fold = None if u.fold is None else self._lower_fold(u.fold)
      if (
        op_name == "fold"
        and lowered_fold is not None
        and lowered_fold.b.type == db.buf_var.type.elt
        and lowered_fold.op in ("add", "mul", "min", "max", "bitand", "bitor", "bitxor", "and", "or", "xor")
        and not lowered_fold.combine
        and not lowered_fold.carries
      ):
        op_name = lowered_fold.op
        lowered_fold = None
      if op_name == "assign":
        has_assign = True
      ir_updates.append(
        ir.ScatterUpdate(
          db.buf_var,
          _cast_if_needed(
            self._lower_expr(u.value), lowered_fold.b.type if lowered_fold is not None else db.buf_var.type.elt
          ),
          op_name,
          lowered_fold,
          u.associative,
          u.commutative,
        )
      )

    # Critical invariant: ordered=True, op="assign", or non-commutative/non-associative combiners MUST NEVER parallelize!
    is_parallel = (
      bool(s.parallel)
      and (not s.ordered)
      and (not has_assign)
      and all(u.associative and u.commutative for u in ir_updates)
    )

    # Fast path: when a parallel additive Scatter has a bijective row-major affine target
    # over a subset of its indices covering [0, dest_size) (e.g., backward matmul dX = dY @ W^T
    # into a reshaped 3D activation buffer), lower directly to IndexMap + IndexReduce so
    # shared-memory tiling, BLAS SGEMM, cuBLAS/WMMA, and monoid backward fusion match it!
    if (
      len(ir_updates) == 1
      and ir_updates[0].op == "add"
      and where is None
      and not s.ordered
      and not sc_scope.owned
      and _is_const(dst_bindings[0].offset, 0)
      and len(s.indices) >= 1
      and dst_bindings[0].buf_var.type.elt.kind in ("f", "i", "u")
      and not any(
        isinstance(
          st,
          (
            ir.Store,
            ir.Alloc,
            ir.Release,
            ir.CallSub,
            ir.IndexScatter,
            ir.IndexTile,
            ir.IndexScan,
            ir.IndexFilter,
            ir.IndexExpand,
          ),
        )
        for st in ir.walk_stmts(body)
      )
    ):
      simp_target = _simplify_euclidean_scatter_target(target, body, s.indices, shape, self.const_defs, self.dim_eq)
      decomp = _decompose_bijective_scatter_target(
        simp_target, s.indices, shape, dest_size, self.const_defs, self.dim_eq
      )
      if decomp is not None:
        out_vars, out_shape, red_vars, red_shape = decomp
        db = dst_bindings[0]
        elt = db.buf_var.type.elt
        upd_val = ir_updates[0].value
        init_is_zero = s.init_tensors[0].uid in self.zero_tensors
        # When `init_is_zero` and we overwrite every element of `db.buf_var` via a bijective
        # IndexMap, clear `zero=True` on its freshly emitted Alloc (if unused since allocation)
        # so downstream lift/bufferize sees a clean uninitialized map target without a redundant copy.
        if init_is_zero:
          for k_out in range(len(out) - 1, -1, -1):
            prev_st = out[k_out]
            if isinstance(prev_st, ir.Alloc) and prev_st.var.uid == db.buf_var.uid:
              if prev_st.zero:
                out[k_out] = ir.Alloc(prev_st.var, prev_st.count, zero=False, stack=prev_st.stack)
              break
            if any(
              isinstance(n, ir.Var) and n.uid == db.buf_var.uid
              for sub_st in ir.walk_stmts([prev_st])
              for ex in ir.stmt_exprs(sub_st)
              for n in ir.walk_expr(ex)
            ):
              break
        map_scope = ir.Scope("map", parent=scope)
        if not red_vars:
          store_val = upd_val if init_is_zero else ir.Prim("add", (ir.Load(db.buf_var, simp_target), upd_val), elt)
          out.append(
            ir.IndexMap(
              out_shape,
              out_vars,
              [*body, ir.Store(db.buf_var, simp_target, store_val)],
              map_scope,
              ordered=False,
              parallel=is_parallel,
              loc=s.loc,
            )
          )
          return
        zero_c = ir.Const(0 if elt.kind in ("i", "u") else 0.0, elt)
        fold_res = ir.Var(f"{db.buf_var.name}_acc", elt)
        fa = ir.Var("sc_fa", elt)
        fb = ir.Var("sc_fb", elt)
        fold = ir.Fold(
          result=fold_res,
          value=upd_val,
          a=fa,
          b=fb,
          combine=[],
          combined=ir.Prim("add", (fa, fb), elt),
          init=zero_c,
          op="add",
          empty=None,
        )
        red_scope = ir.Scope("reduce", parent=map_scope)
        red_stmt = ir.IndexReduce(
          red_shape,
          red_vars,
          body,
          [fold],
          red_scope,
          home=map_scope,
          parallel=False,
          loc=s.loc,
        )
        if init_is_zero:
          out.append(
            ir.IndexMap(
              out_shape,
              out_vars,
              [red_stmt, ir.Store(db.buf_var, simp_target, fold_res)],
              map_scope,
              ordered=False,
              parallel=is_parallel,
              loc=s.loc,
            )
          )
          return
        # Accumulating into an existing non-zero buffer (e.g. dX_q + dX_k + dX_v):
        # emit a pure beta=0 GEMM into a temporary buffer, then accumulate elementwise!
        tmp_buf = ir.Var(f"{db.buf_var.name}_gemm", db.buf_var.type)
        self.allocated_buf_uids.add(tmp_buf.uid)
        out.append(ir.Alloc(tmp_buf, dest_size, zero=False))
        self._own_buf(scope, tmp_buf)
        out.append(
          ir.IndexMap(
            out_shape,
            out_vars,
            [red_stmt, ir.Store(tmp_buf, simp_target, fold_res)],
            map_scope,
            ordered=False,
            parallel=is_parallel,
            loc=s.loc,
          )
        )
        add_idx = tuple(ir.Var(f"sa_i{k}", Int64) for k in range(len(out_shape)))
        add_target = _flat_index(ops.ZERO, add_idx, _row_major_strides(out_shape))
        add_scope = ir.Scope("map", parent=scope)
        out.append(
          ir.IndexMap(
            out_shape,
            add_idx,
            [
              ir.Store(
                db.buf_var,
                add_target,
                ir.Prim("add", (ir.Load(db.buf_var, add_target), ir.Load(tmp_buf, add_target)), elt),
              )
            ],
            add_scope,
            ordered=False,
            parallel=is_parallel,
            loc=s.loc,
          )
        )
        return

    sc_par = s.op_schedule.is_parallel if s.op_schedule is not None else is_parallel
    if s.injective and not s.ordered and where is None and all(u.op == "assign" for u in ir_updates):
      sc_scope.kind = "map"
      for k_u, (u, db) in enumerate(zip(ir_updates, dst_bindings)):
        u_tgt = (
          target
          if k_u == 0
          else (
            dests[0]
            if len(dests) == 1 and _is_const(db.offset, 0) and _is_const(db.strides[0], 1)
            else _flat_index(db.offset, dests, db.strides, shape=db.shape, defs=self.const_defs)
          )
        )
        body.append(ir.Store(db.buf_var, u_tgt, u.value))
      if sc_scope.owned:
        body.append(ir.ReleaseScope(sc_scope))
      out.append(
        ir.IndexMap(
          shape=shape,
          index=s.indices,
          body=body,
          scope=sc_scope,
          ordered=False,
          parallel=s.op_schedule.is_parallel if s.op_schedule is not None else s.parallel,
          loc=s.loc,
          schedule=s.op_schedule,
          schedule_hint=self._lower_tile_hint(s.schedule_hint),
        )
      )
      return
    out.append(
      ir.IndexScatter(
        shape=shape,
        index=s.indices,
        body=body,
        dest_size=dest_size,
        target=target,
        updates=ir_updates,
        scope=sc_scope,
        parallel=sc_par,
        loc=s.loc,
        where=where,
        schedule=s.op_schedule,
        schedule_hint=self._lower_tile_hint(s.schedule_hint),
      )
    )

  def _is_contiguous_zero_offset(self, bb: _BufferBinding) -> bool:
    if not _is_const(bb.offset, 0):
      return False
    rm = _row_major_strides(bb.shape)
    return len(bb.strides) == len(rm) and all(ir.same(a, b) for a, b in zip(bb.strides, rm))

  def _emit_contig_copy(self, bb: _BufferBinding, scope: ir.Scope, out: list[ir.Stmt], *, own_in_scope: bool) -> ir.Var:
    elt = bb.buf_var.type.elt
    cbuf = ir.Var(f"{bb.buf_var.name}_c", BufType(elt))
    self.allocated_buf_uids.add(cbuf.uid)
    if not bb.shape:
      out.append(ir.Alloc(cbuf, ops.ONE))
      out.append(ir.Store(cbuf, ops.ZERO, ir.Load(bb.buf_var, bb.offset)))
    else:
      rm = _row_major_strides(bb.shape)
      out.append(ir.Alloc(cbuf, _flat_size(bb.shape)))
      idxs = tuple(ir.Var(f"cp{k}", Int64) for k in range(len(bb.shape)))
      src_i = _flat_index(bb.offset, idxs, bb.strides, shape=bb.shape, defs=self.const_defs)
      dst_i = _flat_index(ops.ZERO, idxs, rm, shape=bb.shape, defs=self.const_defs)
      m_scope = ir.Scope("map", parent=scope)
      out.append(
        ir.IndexMap(
          bb.shape,
          idxs,
          [ir.Store(cbuf, dst_i, ir.Load(bb.buf_var, src_i))],
          m_scope,
          ordered=False,
          parallel=True,
        )
      )
    if own_in_scope:
      self._own_buf(scope, cbuf)
    return cbuf

  def run(self) -> ir.Function:
    # Bufferize any value-level SSA subfunctions ONCE into flat-Var ir.Functions.
    # Top-level ir.Functions maintain a flat subfunctions table for downstream C/CUDA codegen,
    # while nested ssa.Functions preserve per-function subfunctions tables for verify_ssa().
    self._bufferized_subs = []
    if self._is_subfunction:
      for sub in self.ssa_fn.subfunctions:
        if isinstance(sub, ssa.Function):
          buf_sub = _Bufferizer(sub, preserve_stop_grad=self.preserve_stop_grad, is_subfunction=True).run()
          self._bufferized_subs.append(buf_sub)
        else:
          self._bufferized_subs.append(sub)
    else:
      top_remap: dict[int, int] = {}

      def _flatten_ir_sub(sub_ir: ir.Function) -> int:
        if sub_ir.subfunctions:
          nested_map: dict[int, int] = {}
          for ni, nsub in enumerate(sub_ir.subfunctions):
            nested_map[ni] = _flatten_ir_sub(nsub)
          for st in ir.walk_stmts(sub_ir.body):
            if isinstance(st, ir.CallSub):
              st.sub_idx = nested_map[st.sub_idx]
          sub_ir.subfunctions = []
        idx = len(self._bufferized_subs)
        self._bufferized_subs.append(sub_ir)
        return idx

      for si, sub in enumerate(self.ssa_fn.subfunctions):
        if isinstance(sub, ssa.Function):
          buf_sub = _Bufferizer(sub, preserve_stop_grad=self.preserve_stop_grad, is_subfunction=True).run()
          top_remap[si] = _flatten_ir_sub(buf_sub)
        else:
          top_remap[si] = len(self._bufferized_subs)
          self._bufferized_subs.append(sub)
      self._top_sub_remap = top_remap

    split_at = (getattr(self.ssa_fn, "_ssa_ad_meta", None) or {}).get("n_fwd_stmts")
    if isinstance(split_at, int) and 0 <= split_at <= len(self.ssa_fn.body):
      fwd_body = self._lower_block(self.ssa_fn.body[:split_at], self.fn_scope, top_level=True, idx_offset=0)
      vjp_split_idx: int | None = len(fwd_body)
      bwd_body = self._lower_block(self.ssa_fn.body[split_at:], self.fn_scope, top_level=True, idx_offset=split_at)
      body = fwd_body + bwd_body
    else:
      vjp_split_idx = None
      body = self._lower_block(self.ssa_fn.body, self.fn_scope, top_level=True)

    # Lower results: flat-Var ownership-transfer ABI for subfunctions, ArrayResult+Incref for top-level
    results: list[ir.Expr | ir.ArrayResult] = []
    buf_results_abi: dict[int, tuple[ir.Expr, tuple[ir.Expr, ...], tuple[ir.Expr, ...], ScalarType, bool]] = {}
    if self._is_subfunction:
      returned_buf_uids: set[int] = set()
      for k, r in enumerate(self.ssa_fn.results):
        if isinstance(r, ssa.Val) and r.is_tensor:
          b = self.tensor_bindings[r.uid]
          if (
            b.buf_var.uid in self._param_buf_uids
            or b.buf_var.uid in returned_buf_uids
            or not self._is_contiguous_zero_offset(b)
          ):
            res_buf = self._emit_contig_copy(b, self.fn_scope, body, own_in_scope=False)
          else:
            res_buf = b.buf_var
          returned_buf_uids.add(res_buf.uid)
          results.append(res_buf)
          buf_results_abi[k] = (ops.ZERO, b.shape, _row_major_strides(b.shape), res_buf.type.elt, True)
        else:
          re = self._lower_expr(r)
          if not isinstance(re, ir.Var):
            rv = ir.Var(f"sr{k}", re.type.strong)
            body.append(ir.Assign(rv, re))
            re = rv
          results.append(re)
    else:
      for r in self.ssa_fn.results:
        if isinstance(r, ir.ArrayResult):
          if isinstance(r.buf, ssa.Val) and r.buf.uid in self.tensor_bindings:
            b = self.tensor_bindings[r.buf.uid]
            buf_expr: ir.Expr = b.buf_var
            off_expr = (
              self._lower_expr(r.offset)
              if not isinstance(r.buf, ssa.Val)
              else (b.offset if _is_const(self._lower_expr(r.offset), 0) else self._lower_expr(r.offset))
            )
            shp_exprs = tuple(self._lower_expr(d) for d in r.shape)
            str_exprs = tuple(self._lower_expr(st) for st in r.strides)
          else:
            buf_expr = self._lower_expr(r.buf)
            off_expr = self._lower_expr(r.offset)
            shp_exprs = tuple(self._lower_expr(d) for d in r.shape)
            str_exprs = tuple(self._lower_expr(st) for st in r.strides)
          body.append(ir.Incref(buf_expr))
          results.append(ir.ArrayResult(buf_expr, off_expr, shp_exprs, str_exprs, r.elt))
        elif isinstance(r, ssa.Val) and r.is_tensor:
          b = self.tensor_bindings[r.uid]
          body.append(ir.Incref(b.buf_var))
          results.append(ir.ArrayResult(b.buf_var, b.offset, b.shape, b.strides, b.buf_var.type.elt))
        else:
          results.append(self._lower_expr(r))

    # Outlined/modular subfunctions transfer ownership of returned raw BufType ir.Vars to
    # their CallSub caller without Incref; never release them on subfunction exit.
    returned_raw_buf_uids = {r.uid for r in results if isinstance(r, ir.Var) and isinstance(r.type, BufType)}
    if returned_raw_buf_uids:
      self.fn_scope.owned = [v for v in self.fn_scope.owned if v.uid not in returned_raw_buf_uids]

    # Map dim_samples and dim_facts from ssa.Val param uids to lowered ir.Var param uids
    dim_samples_out = dict(self.ssa_fn.dim_samples)
    dim_facts_out = dict(self.ssa_fn.dim_facts)
    if self._is_subfunction:
      for sp, ip in zip(self.ssa_fn.params, self.ir_params):
        if isinstance(sp, ssa.Val) and isinstance(ip, ir.Var):
          if sp.uid in self.ssa_fn.dim_samples:
            dim_samples_out[ip.uid] = self.ssa_fn.dim_samples[sp.uid]
          if sp.uid in self.ssa_fn.dim_facts:
            dim_facts_out[ip.uid] = self.ssa_fn.dim_facts[sp.uid]

    fn = ir.Function(
      name=self.ssa_fn.name,
      params=self.ir_params,
      body=body,
      results=results,
      scope=self.fn_scope,
      loc=self.ssa_fn.loc,
      dim_facts=dim_facts_out,
      dim_samples=dim_samples_out,
      order_guards=list(self.ssa_fn.order_guards),
      dim_guards=set(self.ssa_fn.dim_guards),
      subfunctions=list(self._bufferized_subs),
    )
    if self._is_subfunction:
      from ..frontend.modular import SubABI
      from ..transforms.outline import _build_outline_summary

      fn._is_subfunction = True  # type: ignore[attr-defined]
      fn._sub_abi = SubABI(buf_params=self._sub_buf_params_abi, buf_results=buf_results_abi)  # type: ignore[attr-defined]
      fn._outline_summary = _build_outline_summary(fn)  # type: ignore[attr-defined]
    fn._ssa_bufferize_stats = {
      "cow_allocs": self.cow_alloc_count,
      "inplace_reuses": self.inplace_reuse_count,
    }
    fn._vjp_split_idx = vjp_split_idx
    return fn


def bufferize_ssa_to_ir(ssa_fn: ssa.Function, *, preserve_stop_grad: bool = False) -> ir.Function:
  """Lower a verified 5-op `Function` into a verified `ir.Function`."""
  return _Bufferizer(ssa_fn, preserve_stop_grad=preserve_stop_grad).run()


__all__ = ["bufferize_ssa_to_ir"]
