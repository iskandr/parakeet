"""Precompute pure indexed-bucket computations when query count exceeds unique domain size.

Given a 1-D :class:`IndexMap` over ``Q`` queries whose body computes a scalar integer
index ``key_var`` and then executes a pure, total, loop-bearing suffix (such as a CSR /
ragged bucket reduction or 2-D table row reduction) that depends solely on ``key_var``
and loop-invariant state, this pass hoists the suffix into a parallel precomputation
``IndexMap`` over the proven safe domain ``[0, U)`` (plus optional sentinel ``-1`` at
slot ``U`` so GPU kernels need zero host reads) whenever ``Q > 2 * U`` and
``0 < U <= 1_048_576``.

The pass is completely operator-agnostic: any user-defined combiner, ``IndexReduce``,
or counted ``ForRange`` loop inside the suffix is precomputed unchanged on both CPU and GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..ndtypes import BufType, Int64, ScalarType
from ..syntax import ir
from ..syntax.clone import Cloner
from ..syntax.ir import (
  Alloc,
  ArrayParam,
  Assign,
  Cast,
  Comment,
  Const,
  Expr,
  ForRange,
  If,
  IndexMap,
  IndexReduce,
  Load,
  Prim,
  Release,
  ReleaseScope,
  RtCall,
  Scope,
  Stmt,
  Store,
  Var,
)
from ..syntax.ops import ONE, ZERO, I, cmp, iadd, imin, imul, isub, land, select

_MAX_CACHE_DOMAIN = 1_048_576
_MIN_QUERY_RATIO = 2


# ---------------------------------------------------------------------------
# Small expression / statement helpers
# ---------------------------------------------------------------------------


def _is_const_int(e: Expr, val: int | None = None) -> int | None:
  if isinstance(e, Const) and not isinstance(e.value, bool):
    try:
      iv = int(e.value)
    except (TypeError, ValueError):
      return None
    if val is None or iv == val:
      return iv
  return None


def _expr_equal(a: Expr, b: Expr) -> bool:
  if type(a) is not type(b):
    return False
  if isinstance(a, Var):
    return a.uid == b.uid  # type: ignore[union-attr]
  if isinstance(a, Const):
    return type(a.value) is type(b.value) and a.value == b.value and a.type == b.type  # type: ignore[union-attr]
  if isinstance(a, Cast):
    return a.type == b.type and _expr_equal(a.arg, b.arg)  # type: ignore[union-attr]
  if isinstance(a, Prim):
    return (
      a.op == b.op  # type: ignore[union-attr]
      and a.type == b.type
      and len(a.args) == len(b.args)  # type: ignore[union-attr]
      and all(_expr_equal(x, y) for x, y in zip(a.args, b.args))  # type: ignore[union-attr]
    )
  if isinstance(a, Load):
    return a.buf.uid == b.buf.uid and _expr_equal(a.index, b.index)  # type: ignore[union-attr]
  return False


def _strip_int_cast(e: Expr) -> Expr:
  while isinstance(e, Cast) and e.type.strong.kind in "iu" and e.arg.type.strong.kind in "iu":
    e = e.arg
  return e


def _expr_vars(e: Expr) -> set[int]:
  return {sub.uid for sub in ir.walk_expr(e) if isinstance(sub, Var)}


def _iter_stmt_all_exprs(s: Stmt):
  """Yield every expression attached to ``s`` (including Fold/Carry sub-expressions)."""
  yield from ir.stmt_exprs(s)
  if isinstance(s, IndexReduce):
    for f in s.folds:
      yield f.value
      yield f.combined
      if f.init is not None:
        yield f.init
      for cy in f.carries:
        yield cy.value
        yield cy.combined
        if cy.init is not None:
          yield cy.init


def _iter_stmt_all_subblocks(s: Stmt):
  yield from ir.sub_blocks(s)
  if isinstance(s, IndexReduce):
    if s.pre:
      yield s.pre
    for f in s.folds:
      if f.combine:
        yield f.combine


def _walk_stmts_full(stmts: list[Stmt]):
  for s in stmts:
    yield s
    for sub in _iter_stmt_all_subblocks(s):
      yield from _walk_stmts_full(sub)


def _stmt_defs_full(stmts: list[Stmt]) -> dict[int, Var]:
  defs: dict[int, Var] = {}
  for s in _walk_stmts_full(stmts):
    for v in ir.stmt_defs(s):
      defs[v.uid] = v
    if isinstance(s, IndexReduce):
      for f in s.folds:
        defs[f.a.uid] = f.a
        defs[f.b.uid] = f.b
        defs[f.result.uid] = f.result
        for cy in f.carries:
          defs[cy.a.uid] = cy.a
          defs[cy.b.uid] = cy.b
          defs[cy.result.uid] = cy.result
  return defs


def _used_vars_full(stmts: list[Stmt]) -> set[int]:
  used: set[int] = set()
  for s in _walk_stmts_full(stmts):
    for e in _iter_stmt_all_exprs(s):
      for sub in ir.walk_expr(e):
        if isinstance(sub, Var):
          used.add(sub.uid)
  return used


def _free_vars_slice(stmts: list[Stmt]) -> set[int]:
  """Return UIDs read in ``stmts`` that are not locally defined inside ``stmts``."""
  local_defs = set(_stmt_defs_full(stmts))
  return _used_vars_full(stmts) - local_defs


# ---------------------------------------------------------------------------
# Buffer length tracking (static Alloc / ArrayParam + lazy phi length synthesis)
# ---------------------------------------------------------------------------


@dataclass
class _PhiDefSite:
  block: list[Stmt]
  stmt: Stmt
  len_expr: Expr


class _BufSizeInfo:
  """Tracks exact element counts for buffers across ``fn`` (with lazy phi-length synthesis)."""

  def __init__(self, fn: ir.Function) -> None:
    self.fn = fn
    self.def_counts: dict[int, int] = {}
    self.param_1d: dict[int, tuple[Expr, Expr]] = {}  # buf_uid -> (len_expr, offset_expr)
    self.param_2d: dict[int, tuple[Expr, Expr, Expr]] = {}  # buf_uid -> (n0, n1, offset_expr)
    self.alloc_count: dict[int, Expr] = {}
    self.phi_sites: dict[int, list[_PhiDefSite]] = {}
    self.phi_invalid: set[int] = set()
    self._materialized_len: dict[int, Var] = {}
    self._analyze()

  def _analyze(self) -> None:
    visible_params: set[int] = set()
    for p in self.fn.params:
      if isinstance(p, ArrayParam):
        visible_params.add(p.buf.uid)
        visible_params.add(p.offset.uid)
        for d in p.shape:
          visible_params.add(d.uid)
        if p.strides is not None:
          for st in p.strides:
            visible_params.add(st.uid)
        if p.strides is None:
          if len(p.shape) == 1:
            self.param_1d[p.buf.uid] = (p.shape[0], p.offset)
          elif len(p.shape) == 2:
            self.param_2d[p.buf.uid] = (p.shape[0], p.shape[1], p.offset)
      else:
        visible_params.add(p.uid)

    for s in _walk_stmts_full(self.fn.body):
      for v in ir.stmt_defs(s):
        self.def_counts[v.uid] = self.def_counts.get(v.uid, 0) + 1
      if isinstance(s, Alloc):
        self.alloc_count[s.var.uid] = s.count

    # Walk straight-line & If blocks to record buffer definition sites with visible lengths.
    def _scan_block(blk: list[Stmt], visible: set[int], in_loop: bool) -> set[int]:
      vis = set(visible)
      for s in blk:
        if isinstance(s, Alloc):
          uid = s.var.uid
          if in_loop or not (_expr_vars(s.count) <= vis):
            self.phi_invalid.add(uid)
          else:
            self.phi_sites.setdefault(uid, []).append(_PhiDefSite(blk, s, s.count))
          vis.add(uid)
        elif isinstance(s, Assign):
          uid = s.var.uid
          if isinstance(s.var.type, BufType):
            if in_loop:
              self.phi_invalid.add(uid)
            else:
              src_len = self._direct_len_of_expr(s.value)
              if src_len is not None and _expr_vars(src_len) <= vis:
                self.phi_sites.setdefault(uid, []).append(_PhiDefSite(blk, s, src_len))
              else:
                self.phi_invalid.add(uid)
          vis.add(uid)
        elif isinstance(s, If):
          vt = _scan_block(s.then, vis, in_loop)
          ve = _scan_block(s.orelse, vis, in_loop)
          vis = vis | (vt & ve)
        else:
          # Any buffer mutated inside a loop cannot be tracked via straight-line phi sites.
          for sub in _iter_stmt_all_subblocks(s):
            _scan_block(sub, vis, in_loop=True)
          for v in ir.stmt_defs(s):
            if isinstance(v.type, BufType):
              self.phi_invalid.add(v.uid)
            vis.add(v.uid)
      return vis

    _scan_block(self.fn.body, visible_params, in_loop=False)

  def _direct_len_of_expr(self, e: Expr) -> Expr | None:
    if not isinstance(e, Var):
      return None
    uid = e.uid
    if uid in self.alloc_count and self.def_counts.get(uid, 0) == 1:
      cnt = self.alloc_count[uid]
      if all(self.def_counts.get(u, 0) <= 1 for u in _expr_vars(cnt)):
        return cnt
    if uid in self.param_1d:
      length, off = self.param_1d[uid]
      if _is_const_int(off, 0) is not None:
        return length
    return None

  def can_get_1d_len(self, buf_uid: int) -> bool:
    if buf_uid in self.param_1d:
      return True
    if buf_uid in self.alloc_count and self.def_counts.get(buf_uid, 0) == 1:
      cnt = self.alloc_count[buf_uid]
      if all(self.def_counts.get(u, 0) <= 1 for u in _expr_vars(cnt)):
        return True
    if buf_uid not in self.phi_invalid and buf_uid in self.phi_sites:
      sites = self.phi_sites[buf_uid]
      return len(sites) >= 1 and all(
        all(self.def_counts.get(u, 0) <= 1 for u in _expr_vars(site.len_expr)) for site in sites
      )
    return False

  def get_1d_len_and_offset(self, buf_uid: int) -> tuple[Expr, Expr] | None:
    """Return ``(len_expr, offset_expr)`` (materializing a phi length variable if needed)."""
    if buf_uid in self.param_1d:
      return self.param_1d[buf_uid]
    if buf_uid in self.alloc_count and self.def_counts.get(buf_uid, 0) == 1:
      cnt = self.alloc_count[buf_uid]
      if all(self.def_counts.get(u, 0) <= 1 for u in _expr_vars(cnt)):
        return cnt, ZERO
    if buf_uid in self._materialized_len:
      return self._materialized_len[buf_uid], ZERO
    if buf_uid not in self.phi_invalid and buf_uid in self.phi_sites:
      sites = self.phi_sites[buf_uid]
      if not sites:
        return None
      if not all(all(self.def_counts.get(u, 0) <= 1 for u in _expr_vars(site.len_expr)) for site in sites):
        return None
      mg_len = Var("mg_len", I)
      for site in sites:
        idx = site.block.index(site.stmt)
        site.block.insert(idx + 1, Assign(mg_len, site.len_expr))
      self._materialized_len[buf_uid] = mg_len
      return mg_len, ZERO
    return None


# ---------------------------------------------------------------------------
# Suffix purity, totality, and bounds-safety analysis
# ---------------------------------------------------------------------------


def _is_pure_total_expr(e: Expr) -> bool:
  for sub in ir.walk_expr(e):
    if isinstance(sub, RtCall):
      return False
    if isinstance(sub, Prim):
      if sub.op in ("floordiv", "mod", "fmod"):
        is_int = sub.type.strong.kind in "iu" or any(a.type.strong.kind in "iu" for a in sub.args)
        if is_int:
          c = _is_const_int(sub.args[1])
          if c is None or c == 0:
            return False
      elif sub.op == "div":
        if sub.type.strong.kind in "iu":
          c = _is_const_int(sub.args[1])
          if c is None or c == 0:
            return False
  return True


def _is_pure_total_suffix(stmts: list[Stmt]) -> bool:
  """Return True iff ``stmts`` is side-effect-free, exception-free, alloc-free,
  terminating, and contains at least one ``IndexReduce`` or counted ``ForRange``."""
  has_loop = False
  allowed = (Assign, IndexReduce, ForRange, If, Comment, ReleaseScope)
  for s in _walk_stmts_full(stmts):
    if not isinstance(s, allowed):
      return False
    if isinstance(s, IndexReduce):
      has_loop = True
      if any(f.empty is not None for f in s.folds):
        return False
    elif isinstance(s, ForRange):
      has_loop = True
      step = _is_const_int(s.step)
      if step is None or step == 0:
        return False
    for e in _iter_stmt_all_exprs(s):
      if not _is_pure_total_expr(e):
        return False
  return has_loop


def _expand_expr(e: Expr, env: dict[int, Expr], depth: int = 0) -> Expr:
  """Expand local single-def scalar variables in ``e`` (stopping at ``Load``s)."""
  if depth > 12:
    return e
  if isinstance(e, Var):
    rhs = env.get(e.uid)
    if rhs is not None and not isinstance(rhs, Load):
      return _expand_expr(rhs, env, depth + 1)
    return e
  if isinstance(e, Cast):
    nx = _expand_expr(e.arg, env, depth + 1)
    return e if nx is e.arg else Cast(nx, e.type)
  if isinstance(e, Prim):
    nargs = tuple(_expand_expr(a, env, depth + 1) for a in e.args)
    if all(na is oa for na, oa in zip(nargs, e.args)):
      return e
    return Prim(e.op, nargs, e.type)
  return e


def _match_key_plus_const(e: Expr, key_uid: int) -> int | None:
  """Match ``key`` (returns 0) or ``key + c`` / ``c + key`` for integer const ``c >= 0``."""
  e = _strip_int_cast(e)
  if isinstance(e, Var) and e.uid == key_uid:
    return 0
  if isinstance(e, Prim) and e.op == "add":
    a, b = _strip_int_cast(e.args[0]), _strip_int_cast(e.args[1])
    if isinstance(a, Var) and a.uid == key_uid:
      c = _is_const_int(b)
      if c is not None and c >= 0:
        return c
    if isinstance(b, Var) and b.uid == key_uid:
      c = _is_const_int(a)
      if c is not None and c >= 0:
        return c
  return None


def _match_clamped_zero_hi(e: Expr) -> Expr | None:
  """Match ``min(max(_, 0), hi)`` or ``max(min(_, hi), 0)`` and return ``hi``."""
  e = _strip_int_cast(e)
  if isinstance(e, Prim) and e.op == "min":
    a, b = _strip_int_cast(e.args[0]), _strip_int_cast(e.args[1])
    for inner, hi in ((a, b), (b, a)):
      if isinstance(inner, Prim) and inner.op == "max":
        ia, ib = _strip_int_cast(inner.args[0]), _strip_int_cast(inner.args[1])
        if _is_const_int(ia, 0) is not None or _is_const_int(ib, 0) is not None:
          return hi
  if isinstance(e, Prim) and e.op == "max":
    a, b = _strip_int_cast(e.args[0]), _strip_int_cast(e.args[1])
    for inner, z in ((a, b), (b, a)):
      if _is_const_int(z, 0) is not None and isinstance(inner, Prim) and inner.op == "min":
        # Wait: max(min(x, hi), 0) <= hi only when hi >= 0 (checked by caller's 0 <= hi guard).
        return _strip_int_cast(inner.args[1])
  return None


def _match_slice_length(len_e: Expr, start_e: Expr) -> Expr | None:
  """Match ``max(end - start, 0)`` where ``end = min(max(_, 0), hi)`` and ``start = min(max(_, 0), hi)``;
  return ``hi``."""
  hi_start = _match_clamped_zero_hi(start_e)
  if hi_start is None:
    return None
  len_e = _strip_int_cast(len_e)
  if not (isinstance(len_e, Prim) and len_e.op == "max"):
    return None
  a, b = _strip_int_cast(len_e.args[0]), _strip_int_cast(len_e.args[1])
  diff = a if _is_const_int(b, 0) is not None else (b if _is_const_int(a, 0) is not None else None)
  if diff is None or not (isinstance(diff, Prim) and diff.op == "sub"):
    return None
  end_e, sub_start = _strip_int_cast(diff.args[0]), _strip_int_cast(diff.args[1])
  if not _expr_equal(sub_start, _strip_int_cast(start_e)):
    return None
  hi_end = _match_clamped_zero_hi(end_e)
  if hi_end is None or not _expr_equal(hi_end, hi_start):
    return None
  return hi_start


def _flatten_adds(e: Expr) -> list[Expr]:
  e = _strip_int_cast(e)
  if isinstance(e, Prim) and e.op == "add":
    return _flatten_adds(e.args[0]) + _flatten_adds(e.args[1])
  return [e]


def _strip_offset(e: Expr, off: Expr) -> Expr | None:
  """If ``off`` is 0 return ``e``; otherwise remove one matching ``off`` addend from an associative add tree."""
  if _is_const_int(off, 0) is not None:
    return e
  terms = _flatten_adds(e)
  off_s = _strip_int_cast(off)
  for idx, t in enumerate(terms):
    if _expr_equal(t, off_s):
      rem = terms[:idx] + terms[idx + 1 :]
      if not rem:
        return ZERO
      acc = rem[0]
      for r in rem[1:]:
        acc = iadd(acc, r)
      return acc
  return None


@dataclass
class _LoadBoundSpec:
  """Deferred domain bound spec (resolved lazily only when rewrite is committed)."""

  kind: str  # "1d_key", "2d_row", "clamped_slice"
  buf_uid: int
  const_shift: int = 0  # for "1d_key": bound is L_buf - const_shift
  row_bound: Expr | None = None  # for "2d_row"
  clamp_hi: Expr | None = None  # for "clamped_slice": needs 0 <= clamp_hi <= L_buf
  ok_minus_one: bool = False


def _analyze_suffix_loads(
  suffix: list[Stmt],
  key_uid: int,
  buf_info: _BufSizeInfo,
) -> list[_LoadBoundSpec] | None:
  """Verify every ``Load`` in ``suffix`` is provably bounds-safe for all ``key in [0, U)``.

  Returns a non-empty list of :class:`_LoadBoundSpec` (containing at least one domain
  bound on ``key``) or ``None`` if any load cannot be proven safe.
  """
  # Count definitions inside suffix so we only substitute single-def local aliases.
  local_def_counts: dict[int, int] = {}
  for s in _walk_stmts_full(suffix):
    for v in ir.stmt_defs(s):
      local_def_counts[v.uid] = local_def_counts.get(v.uid, 0) + 1

  specs: list[_LoadBoundSpec] = []
  has_domain_bound = False

  def _check_load(ld: Load, env: dict[int, Expr], iv_bounds: dict[int, Expr], in_if: bool) -> bool:
    nonlocal has_domain_bound
    raw_idx = ld.index
    exp_idx = _expand_expr(raw_idx, env)
    used = _expr_vars(exp_idx)
    buf_uid = ld.buf.uid

    # Pattern 4: Loop-invariant load outside conditional branches.
    if key_uid not in used and not (used & set(iv_bounds)) and not in_if:
      return True

    # Pattern 1: 1-D direct index of key_var (with optional max(..., 0), +c, negative wrap).
    if key_uid in used and not (used & set(iv_bounds)) and buf_info.can_get_1d_len(buf_uid):
      off = buf_info.param_1d[buf_uid][1] if buf_uid in buf_info.param_1d else ZERO
      idx_rel = _strip_offset(exp_idx, off)
      if idx_rel is not None:
        idx_rel = _strip_int_cast(idx_rel)
        # 1a: key + c (not clamped -> unsafe at -1 unless c >= 1)
        c = _match_key_plus_const(idx_rel, key_uid)
        if c is not None:
          specs.append(_LoadBoundSpec("1d_key", buf_uid, const_shift=c, ok_minus_one=(c >= 1)))
          has_domain_bound = True
          return True
        # 1b: max(key + c, 0) (clamped at 0 -> safe at -1 whenever U = L - c > 0)
        if isinstance(idx_rel, Prim) and idx_rel.op == "max":
          ma, mb = _strip_int_cast(idx_rel.args[0]), _strip_int_cast(idx_rel.args[1])
          inner = ma if _is_const_int(mb, 0) is not None else (mb if _is_const_int(ma, 0) is not None else None)
          if inner is not None:
            c2 = _match_key_plus_const(inner, key_uid)
            if c2 is not None:
              specs.append(_LoadBoundSpec("1d_key", buf_uid, const_shift=c2, ok_minus_one=True))
              has_domain_bound = True
              return True
        # 1c: select(key < 0, key + L, key)
        if (
          isinstance(idx_rel, Prim)
          and idx_rel.op == "select"
          and len(idx_rel.args) == 3
          and isinstance(idx_rel.args[0], Prim)
          and idx_rel.args[0].op == "lt"
        ):
          s_cond, s_a, s_b = idx_rel.args
          ca, cb = _strip_int_cast(s_cond.args[0]), _strip_int_cast(s_cond.args[1])
          if (
            isinstance(ca, Var)
            and ca.uid == key_uid
            and _is_const_int(cb, 0) is not None
            and isinstance(_strip_int_cast(s_b), Var)
            and _strip_int_cast(s_b).uid == key_uid  # type: ignore[union-attr]
            and buf_uid in buf_info.param_1d
          ):
            len_e = buf_info.param_1d[buf_uid][0]
            sa = _strip_int_cast(s_a)
            if isinstance(sa, Prim) and sa.op == "add":
              x0, x1 = _strip_int_cast(sa.args[0]), _strip_int_cast(sa.args[1])
              if (isinstance(x0, Var) and x0.uid == key_uid and _expr_equal(x1, _strip_int_cast(len_e))) or (
                isinstance(x1, Var) and x1.uid == key_uid and _expr_equal(x0, _strip_int_cast(len_e))
              ):
                specs.append(_LoadBoundSpec("1d_key", buf_uid, const_shift=0, ok_minus_one=True))
                has_domain_bound = True
                return True

    # Pattern 2: 2-D contiguous ArrayParam row index: offset + key * n1 + iv (0 <= iv < n1)
    if buf_uid in buf_info.param_2d and key_uid in used:
      n0, n1, off = buf_info.param_2d[buf_uid]
      idx_rel = _strip_offset(exp_idx, off)
      if idx_rel is not None:
        idx_rel = _strip_int_cast(idx_rel)
        if isinstance(idx_rel, Prim) and idx_rel.op == "add":
          a, b = _strip_int_cast(idx_rel.args[0]), _strip_int_cast(idx_rel.args[1])
          for row_part, col_part in ((a, b), (b, a)):
            if (
              isinstance(col_part, Var)
              and col_part.uid in iv_bounds
              and _expr_equal(_strip_int_cast(iv_bounds[col_part.uid]), _strip_int_cast(n1))
              and isinstance(row_part, Prim)
              and row_part.op == "mul"
            ):
              ma, mb = _strip_int_cast(row_part.args[0]), _strip_int_cast(row_part.args[1])
              if (isinstance(ma, Var) and ma.uid == key_uid and _expr_equal(mb, _strip_int_cast(n1))) or (
                isinstance(mb, Var) and mb.uid == key_uid and _expr_equal(ma, _strip_int_cast(n1))
              ):
                specs.append(_LoadBoundSpec("2d_row", buf_uid, row_bound=n0, ok_minus_one=False))
                has_domain_bound = True
                return True

    # Pattern 3: Clamped 1-D slice load `offset + start + iv` with `0 <= iv < max(end - start, 0)`
    if buf_info.can_get_1d_len(buf_uid):
      off = buf_info.param_1d[buf_uid][1] if buf_uid in buf_info.param_1d else ZERO
      idx_rel = _strip_offset(exp_idx, off)
      if idx_rel is not None:
        idx_rel = _strip_int_cast(idx_rel)
        if isinstance(idx_rel, Prim) and idx_rel.op == "add":
          a, b = _strip_int_cast(idx_rel.args[0]), _strip_int_cast(idx_rel.args[1])
          for start_e, iv_e in ((a, b), (b, a)):
            if isinstance(iv_e, Var) and iv_e.uid in iv_bounds:
              len_e = iv_bounds[iv_e.uid]
              hi_e = _match_slice_length(len_e, start_e)
              if hi_e is not None and key_uid not in _expr_vars(hi_e) and not (_expr_vars(hi_e) & set(iv_bounds)):
                specs.append(_LoadBoundSpec("clamped_slice", buf_uid, clamp_hi=hi_e, ok_minus_one=True))
                return True

    return False

  def _walk_check(blk: list[Stmt], env: dict[int, Expr], iv_bounds: dict[int, Expr], in_if: bool) -> bool:
    cur_env = dict(env)
    for s in blk:
      # Check every expression directly on ``s``.
      for e in _iter_stmt_all_exprs(s):
        for sub in ir.walk_expr(e):
          if isinstance(sub, Load):
            if not _check_load(sub, cur_env, iv_bounds, in_if):
              return False
      if isinstance(s, Assign):
        if not in_if and local_def_counts.get(s.var.uid, 0) == 1:
          cur_env[s.var.uid] = s.value
      elif isinstance(s, IndexReduce):
        if s.pre and not _walk_check(s.pre, cur_env, iv_bounds, in_if):
          return False
        sub_iv = dict(iv_bounds)
        for iv, dim in zip(s.index, s.shape):
          sub_iv[iv.uid] = _expand_expr(dim, cur_env)
        if not _walk_check(s.body, cur_env, sub_iv, in_if):
          return False
        for f in s.folds:
          if f.combine and not _walk_check(f.combine, cur_env, sub_iv, in_if):
            return False
      elif isinstance(s, ForRange):
        sub_iv = dict(iv_bounds)
        if _is_const_int(s.start, 0) is not None and _is_const_int(s.step, 1) is not None:
          sub_iv[s.var.uid] = _expand_expr(s.stop, cur_env)
        if not _walk_check(s.body, cur_env, sub_iv, in_if):
          return False
      elif isinstance(s, If):
        if not _walk_check(s.then, cur_env, iv_bounds, in_if=True):
          return False
        if not _walk_check(s.orelse, cur_env, iv_bounds, in_if=True):
          return False
    return True

  if not _walk_check(suffix, {}, {}, in_if=False):
    return None
  if not has_domain_bound:
    return None
  return specs


# ---------------------------------------------------------------------------
# Candidate discovery & IndexMap rewrite
# ---------------------------------------------------------------------------


@dataclass
class _MemoPlan:
  k: int
  m: int
  key_var: Var
  out_vars: list[Var]
  specs: list[_LoadBoundSpec]


def _find_memo_plan(s: IndexMap, buf_info: _BufSizeInfo) -> _MemoPlan | None:
  if (
    len(s.shape) != 1
    or s.ordered
    or s.warp_reduce is not None
    or s.column_reduce is not None
    or s.block_resident is not None
  ):
    return None
  q_const = _is_const_int(s.shape[0])
  if q_const is not None and q_const <= 8:
    return None

  body = [st for st in s.body if not (isinstance(st, ReleaseScope) and st.scope is s.scope)]
  if len(body) < 2:
    return None

  # Locate the first top-level loop (IndexReduce or ForRange) inside the map body.
  loop_idx = -1
  for idx, st in enumerate(body):
    if isinstance(st, (IndexReduce, ForRange)):
      loop_idx = idx
      break
  if loop_idx <= 0:
    return None

  q_var = s.index[0]

  # Precompute prefix definitions up to each split index k.
  prefix_defs_at: list[dict[int, Var]] = []
  running: dict[int, Var] = {q_var.uid: q_var}
  for st in body:
    prefix_defs_at.append(dict(running))
    running.update(_stmt_defs_full([st]))

  # Extend m past pure scalar post-processing assignments after the loop (stopping before Store / non-Assign).
  # Prefer the largest valid m that keeps a single key dependency, or fall back to loop_idx + 1.
  max_m = loop_idx + 1
  while max_m < len(body):
    st = body[max_m]
    if isinstance(st, Assign) and isinstance(st.var.type, ScalarType) and _is_pure_total_expr(st.value):
      max_m += 1
    else:
      break

  for m in range(max_m, loop_idx, -1):
    post_used = _used_vars_full(body[m:])
    for k in range(loop_idx, 0, -1):
      cand = body[k:m]
      if not _is_pure_total_suffix(cand):
        # Once body[k] itself is impure/disallowed (e.g. Check/While/Store), earlier k will also include it.
        if not isinstance(body[k], (Assign, IndexReduce, ForRange, If, Comment, ReleaseScope)):
          break
        continue
      pdefs = prefix_defs_at[k]
      free = _free_vars_slice(cand)
      dep = free & set(pdefs)
      if len(dep) != 1:
        continue
      key_uid = next(iter(dep))
      if key_uid == q_var.uid:
        continue
      key_var = pdefs[key_uid]
      if not isinstance(key_var.type, ScalarType) or key_var.type.strong.kind not in "iu":
        continue
      cand_defs = _stmt_defs_full(cand)
      live_out = [cand_defs[u] for u in cand_defs if u in post_used]
      if not live_out or len(live_out) > 4:
        continue
      if not all(isinstance(v.type, ScalarType) for v in live_out):
        continue
      specs = _analyze_suffix_loads(cand, key_uid, buf_info)
      if specs is not None:
        return _MemoPlan(k=k, m=m, key_var=key_var, out_vars=live_out, specs=specs)
  return None


def _clone_stmts_fresh(
  stmts: list[Stmt],
  subst: dict[int, Expr],
  old_parent: Scope,
  new_parent: Scope,
) -> tuple[list[Stmt], Cloner]:
  cl = Cloner(dict(subst))
  cl.scopes[id(old_parent)] = new_parent
  for v in _stmt_defs_full(stmts).values():
    if v.uid not in cl.m:
      cl.var(v)
  cloned = cl.block(stmts)
  for st in _walk_stmts_full(cloned):
    sc = getattr(st, "scope", None)
    if sc is not None and sc.parent is not None:
      sc.parent = cl.scopes.get(id(sc.parent), sc.parent)
    if isinstance(st, IndexReduce) and st.home is not None:
      st.home = cl.scopes.get(id(st.home), st.home)
  return cloned, cl


def _rewrite_map(s: IndexMap, plan: _MemoPlan, owner: Scope, buf_info: _BufSizeInfo) -> tuple[If, Assign] | None:
  body = [st for st in s.body if not (isinstance(st, ReleaseScope) and st.scope is s.scope)]
  prefix = body[: plan.k]
  suffix = body[plan.k : plan.m]
  post_suffix = body[plan.m :]

  # Materialize domain bounds and extra slice-clamp safety checks.
  bound_exprs: list[Expr] = []
  extra_guards: list[Expr] = []
  minus_one_safe = True

  for sp in plan.specs:
    if sp.kind == "1d_key":
      res = buf_info.get_1d_len_and_offset(sp.buf_uid)
      if res is None:
        return None
      len_e, _ = res
      b_e = len_e if sp.const_shift == 0 else isub(len_e, Const(sp.const_shift, I))
      bound_exprs.append(b_e)
      if not sp.ok_minus_one:
        minus_one_safe = False
    elif sp.kind == "2d_row":
      assert sp.row_bound is not None
      bound_exprs.append(sp.row_bound)
      minus_one_safe = False
    elif sp.kind == "clamped_slice":
      res = buf_info.get_1d_len_and_offset(sp.buf_uid)
      if res is None:
        return None
      len_e, _ = res
      assert sp.clamp_hi is not None
      if not _expr_equal(_strip_int_cast(sp.clamp_hi), _strip_int_cast(len_e)):
        extra_guards.append(cmp("ge", sp.clamp_hi, ZERO))
        extra_guards.append(cmp("le", sp.clamp_hi, len_e))

  if not bound_exprs:
    return None

  u_expr = bound_exprs[0]
  for b_e in bound_exprs[1:]:
    if not _expr_equal(_strip_int_cast(b_e), _strip_int_cast(u_expr)):
      u_expr = imin(u_expr, b_e)

  q_len = s.shape[0]
  u_var = Var("mg_u", I)
  cond = land(
    land(cmp("gt", u_var, ZERO), cmp("le", u_var, Const(_MAX_CACHE_DOMAIN, I))),
    cmp("gt", q_len, imul(u_var, Const(_MIN_QUERY_RATIO, I))),
  )
  for g in extra_guards:
    cond = land(cond, g)

  then_blk: list[Stmt] = []
  if minus_one_safe:
    cache_len = Var("mg_clen", I)
    then_blk.append(Assign(cache_len, iadd(u_var, ONE)))
  else:
    cache_len = u_var
  caches: list[Var] = []
  for ov in plan.out_vars:
    cbuf = Var("mg_cache", BufType(ov.type.strong))
    owner.owned.append(cbuf)
    then_blk.append(Alloc(cbuf, cache_len, zero=False))
    caches.append(cbuf)

  # 1. Parallel precomputation IndexMap over (U + 1,) [if minus_one_safe] or (U,).
  r_var = Var("mg_r", I)
  pre_scope = Scope("loop", parent=owner, depth=owner.depth + 1)
  pre_body: list[Stmt] = []
  key_t = plan.key_var.type.strong
  if minus_one_safe:
    k_r = Var("mg_k", key_t)
    r_cast = r_var if key_t == I else Cast(r_var, key_t)
    pre_body.append(Assign(k_r, select(cmp("lt", r_var, u_var), r_cast, Const(-1, key_t))))
    key_sub: Expr = k_r
  else:
    key_sub = r_var if key_t == I else Cast(r_var, key_t)

  pre_suffix, pre_cl = _clone_stmts_fresh(suffix, {plan.key_var.uid: key_sub}, s.scope, pre_scope)
  pre_body.extend(pre_suffix)
  for ov, cbuf in zip(plan.out_vars, caches):
    val = pre_cl.m[ov.uid]
    if val.type != cbuf.type.elt:
      val = Cast(val, cbuf.type.elt)
    pre_body.append(Store(cbuf, r_var, val))
  pre_body.append(ReleaseScope(pre_scope))
  then_blk.append(IndexMap((cache_len,), (r_var,), pre_body, pre_scope, ordered=False, parallel=True, loc=s.loc))

  # 2. Fast query IndexMap over (Q,): O(1) lookup into precomputed cache(s).
  q_new = Var("mg_q", I)
  fast_scope = Scope("loop", parent=owner, depth=owner.depth + 1)
  fast_body: list[Stmt] = []
  pref_cloned, pref_cl = _clone_stmts_fresh(prefix, {s.index[0].uid: q_new}, s.scope, fast_scope)
  fast_body.extend(pref_cloned)

  k_new = pref_cl.m[plan.key_var.uid]
  k_i64 = k_new if k_new.type.strong == Int64 else Cast(k_new, Int64)
  u_i64 = u_var if u_var.type.strong == Int64 else Cast(u_var, Int64)

  out_temps = [Var("mg_val", ov.type) for ov in plan.out_vars]
  hit_blk: list[Stmt] = []
  if minus_one_safe:
    hit_cond = land(cmp("ge", k_i64, Const(-1, Int64)), cmp("lt", k_i64, u_i64))
    c_idx = Var("mg_cidx", I)
    hit_blk.append(Assign(c_idx, select(cmp("lt", k_i64, Const(0, Int64)), u_var, Cast(k_i64, I))))
    for ot, cbuf in zip(out_temps, caches):
      ld = Load(cbuf, c_idx)
      hit_blk.append(Assign(ot, ld if ld.type == ot.type else Cast(ld, ot.type)))
  else:
    hit_cond = land(cmp("ge", k_i64, Const(0, Int64)), cmp("lt", k_i64, u_i64))
    c_idx_e = k_i64 if k_i64.type == I else Cast(k_i64, I)
    for ot, cbuf in zip(out_temps, caches):
      ld = Load(cbuf, c_idx_e)
      hit_blk.append(Assign(ot, ld if ld.type == ot.type else Cast(ld, ot.type)))

  # Fallback branch for out-of-range key values (guarantees 100% semantic equivalence).
  fb_subst = dict(pref_cl.m)
  fb_subst[plan.key_var.uid] = k_new
  fb_suffix, fb_cl = _clone_stmts_fresh(suffix, fb_subst, s.scope, fast_scope)
  for ov, ot in zip(plan.out_vars, out_temps):
    fv = fb_cl.m[ov.uid]
    fb_suffix.append(Assign(ot, fv if fv.type == ot.type else Cast(fv, ot.type)))

  fast_body.append(If(hit_cond, hit_blk, fb_suffix))

  post_subst = dict(pref_cl.m)
  for ov, ot in zip(plan.out_vars, out_temps):
    post_subst[ov.uid] = ot
  post_cloned, _ = _clone_stmts_fresh(post_suffix, post_subst, s.scope, fast_scope)
  fast_body.extend(post_cloned)
  fast_body.append(ReleaseScope(fast_scope))
  then_blk.append(IndexMap(s.shape, (q_new,), fast_body, fast_scope, ordered=False, parallel=s.parallel, loc=s.loc))

  for cbuf in caches:
    then_blk.append(Release(cbuf))

  return If(cond, then_blk, [s]), Assign(u_var, u_expr)


def _rewrite_block(stmts: list[Stmt], owner: Scope, buf_info: _BufSizeInfo, changed: list[bool]) -> None:
  i = 0
  while i < len(stmts):
    s = stmts[i]
    if isinstance(s, If):
      _rewrite_block(s.then, owner, buf_info, changed)
      _rewrite_block(s.orelse, owner, buf_info, changed)
      i += 1
    elif isinstance(s, IndexMap):
      plan = _find_memo_plan(s, buf_info)
      if plan is not None:
        rewritten = _rewrite_map(s, plan, owner, buf_info)
        if rewritten is not None:
          if_stmt, u_assign = rewritten
          # Re-locate s in stmts in case get_1d_len_and_offset inserted mg_len earlier in this same block.
          pos = stmts.index(s)
          stmts[pos : pos + 1] = [u_assign, if_stmt]
          changed[0] = True
          i = pos + 2
          continue
      i += 1
    else:
      i += 1


def memoize_gather(fn: ir.Function, options=None, ctx=None) -> None:
  """Precompute pure indexed-bucket loop suffixes in 1-D ``IndexMap``s when ``Q > 2 * U``."""
  if options is not None and not getattr(options, "fusion", True):
    return
  buf_info = _BufSizeInfo(fn)
  changed = [False]
  _rewrite_block(fn.body, fn.scope, buf_info, changed)
  if changed[0] and ctx is not None:
    ctx.notify_block_changed()


__all__ = ["memoize_gather"]
