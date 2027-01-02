"""Unified middle-end dataflow, affine index, alias, and cost analyses.

Provides three compact, composable abstractions shared across normalization,
fusion, tiling, and lowering—replacing duplicated bounded tree-walkers with
one canonical representation:

* `AffineExpr` & `IndexFacts`: scoped union-find for proven
  scalar equalities (from `Assign` and `Check(a == b)`) plus canonical
  multivariate polynomial normal form for integer index expressions.
  Handles `i * n + j == j + n * i`, `x + 0 == x`, stride queries,
  loop-invariant lifting, and provably-in-bounds row-major coordinate
  decomposition.
* `BufferInfo`: single-pass buffer root-allocation, read-only param,
  escape (`fn.results` / `Incref`), reader-count, and alias analysis.
* `op_cost`: lightweight middle-end cost model for deciding when
  multi-consumer fusion of a cheap producer is profitable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..ndtypes import ScalarType
from ..shape_lattice import MAX_ALIGN, DimInfo, _combine_align_gcd, pow2_align
from ..shape_lattice import TOP as DIM_TOP
from ..syntax import ir, ops
from ..syntax.ir import Assign, Const, Expr, Load, Prim, Var

# ---------------------------------------------------------------------------
# Canonical multivariate polynomial / affine form for integer expressions
# ---------------------------------------------------------------------------


def is_lossless_int_cast(src: ir.Type, dst: ir.Type) -> bool:
  """Return True iff every value of integer type `src` is represented identically by integer type `dst`."""
  if isinstance(src, ir.BufType) or isinstance(dst, ir.BufType):
    return False
  s, d = src.strong, dst.strong
  if s.kind not in "iu" or d.kind not in "iu":
    return False
  if s.kind == d.kind:
    return d.bits >= s.bits
  return s.kind == "u" and d.kind == "i" and d.bits > s.bits


# A Factor is either ("v", canonical_uid) or ("o", opaque_expr_key).
# A Monomial is a sorted tuple of Factors (empty tuple () == constant 1).
Factor = tuple
Monomial = tuple[Factor, ...]

CHEAP_FUSE_COST = 8  # matches frontend CHEAP_COST intuition: arith/loads yes, exp/sin/loops no
LOOP_COST = 10_000

_EXPENSIVE_PRIMS = frozenset(
  {
    "sin",
    "cos",
    "tan",
    "arcsin",
    "arccos",
    "arctan",
    "arctan2",
    "sinh",
    "cosh",
    "tanh",
    "arcsinh",
    "arccosh",
    "arctanh",
    "exp",
    "exp2",
    "expm1",
    "log",
    "log2",
    "log10",
    "log1p",
    "sqrt",
    "cbrt",
    "pow",
    "erf",
    "hypot",
    "fmod",
  }
)


@dataclass(frozen=True, slots=True)
class AffineExpr:
  """Canonical polynomial normal form `sum(coeff * prod(factors))` over integer
  expressions (with nonlinear sub-expressions represented as opaque factors)."""

  terms: tuple[tuple[Monomial, int], ...]

  @staticmethod
  def const(v: int) -> AffineExpr:
    return AffineExpr((((), v),) if v else ())

  @staticmethod
  def factor(f: Factor) -> AffineExpr:
    return AffineExpr((((f,), 1),))

  @staticmethod
  def from_dict(d: dict[Monomial, int]) -> AffineExpr:
    return AffineExpr(tuple(sorted((m, c) for m, c in d.items() if c != 0)))

  def as_dict(self) -> dict[Monomial, int]:
    return dict(self.terms)

  def is_const(self) -> int | None:
    if not self.terms:
      return 0
    if len(self.terms) == 1 and self.terms[0][0] == ():
      return self.terms[0][1]
    return None

  def add(self, other: AffineExpr, sign: int = 1) -> AffineExpr:
    d = self.as_dict()
    for m, c in other.terms:
      nc = d.get(m, 0) + sign * c
      if nc:
        d[m] = nc
      else:
        d.pop(m, None)
    return AffineExpr.from_dict(d)

  def neg(self) -> AffineExpr:
    return AffineExpr(tuple((m, -c) for m, c in self.terms))

  def mul(self, other: AffineExpr) -> AffineExpr:
    if not self.terms or not other.terms:
      return AffineExpr(())
    d: dict[Monomial, int] = {}
    for m1, c1 in self.terms:
      for m2, c2 in other.terms:
        m = tuple(sorted(m1 + m2))
        nc = d.get(m, 0) + c1 * c2
        if nc:
          d[m] = nc
        else:
          d.pop(m, None)
    return AffineExpr.from_dict(d)


# ---------------------------------------------------------------------------
# IndexFacts: scoped equalities, bounds, strides, and row-major decomposition
# ---------------------------------------------------------------------------


_COW_DEFS = 1
_COW_BOUNDS = 2
_COW_GUARDED = 4
_COW_EXPRS = 8
_COW_DIMS = 16
_COW_POLY = 32
_COW_MUTABLE = 64
_COW_DEF_DEPS = 128
_COW_ALL = 255


def _collect_key_vars(k: object, out: set[int]) -> None:
  if isinstance(k, tuple):
    if len(k) == 2 and k[0] == "v" and isinstance(k[1], int):
      out.add(k[1])
    else:
      for item in k:
        _collect_key_vars(item, out)


class IndexFacts:
  """Scoped symbolic facts over integer expressions and checked equalities.

  Fork with `fork` when entering a nested block or branch so local
  definitions and checked equalities never leak across sibling branches.
  Forks are O(1) copy-on-write and preserve the normalized polynomial cache.
  """

  __slots__ = (
    "defs",
    "vars_by_uid",
    "bounds",
    "guarded_eqs",
    "expr_eqs",
    "dim_facts",
    "used_guards",
    "mutable",
    "_def_deps",
    "_eq_vars",
    "_poly_cache",
    "_eq_rep",
    "_cow",
  )

  def __init__(
    self,
    defs: dict[int, Expr] | None = None,
    vars_by_uid: dict[int, Var] | None = None,
    bounds: dict[int, Expr] | None = None,
    guarded_eqs: list[tuple[frozenset[object], Expr, Expr]] | None = None,
    expr_eqs: set[tuple[object, object]] | None = None,
    dim_facts: dict[int, tuple[DimInfo, frozenset[tuple]]] | None = None,
    used_guards: set[tuple] | None = None,
    mutable: set[int] | None = None,
  ) -> None:
    self.defs: dict[int, Expr] = {} if defs is None else dict(defs)
    self.vars_by_uid: dict[int, Var] = {} if vars_by_uid is None else dict(vars_by_uid)
    self.bounds: dict[int, Expr] = {} if bounds is None else dict(bounds)
    self.guarded_eqs: list[tuple[frozenset[object], Expr, Expr]] = [] if guarded_eqs is None else list(guarded_eqs)
    self.expr_eqs: set[tuple[object, object]] = set() if expr_eqs is None else set(expr_eqs)
    self.dim_facts: dict[int, tuple[DimInfo, frozenset[tuple]]] = {} if dim_facts is None else dict(dim_facts)
    self.used_guards: set[tuple] = set() if used_guards is None else used_guards
    self.mutable: set[int] = set() if mutable is None else set(mutable)
    self._def_deps: dict[int, frozenset[int]] | None = None
    self._eq_vars: set[int] = set()
    if self.expr_eqs:
      for a, b in self.expr_eqs:
        _collect_key_vars(a, self._eq_vars)
        _collect_key_vars(b, self._eq_vars)
    self._poly_cache: dict[int, AffineExpr] = {}
    self._eq_rep: dict[object, object] | None = None
    self._cow: int = 0

  def _build_def_deps(self) -> dict[int, frozenset[int]]:
    tmp: dict[int, set[int]] = {}
    for k, rhs in self.defs.items():
      for x in ir.walk_expr(rhs):
        if isinstance(x, Var):
          s = tmp.get(x.uid)
          if s is None:
            tmp[x.uid] = {k}
          else:
            s.add(k)
    dd = {dep: frozenset(ks) for dep, ks in tmp.items()}
    self._def_deps = dd
    self._cow &= ~_COW_DEF_DEPS
    return dd

  def _mut_def_deps(self) -> dict[int, frozenset[int]]:
    if self._def_deps is None:
      return self._build_def_deps()
    if self._cow & _COW_DEF_DEPS:
      self._def_deps = dict(self._def_deps)
      self._cow &= ~_COW_DEF_DEPS
    return self._def_deps

  def _set_def(self, uid: int, rhs: Expr) -> None:
    self._mut_defs()[uid] = rhs
    if self._def_deps is not None:
      dd: dict[int, frozenset[int]] | None = None
      for x in ir.walk_expr(rhs):
        if isinstance(x, Var):
          if dd is None:
            dd = self._mut_def_deps()
          prev = dd.get(x.uid)
          if prev is None:
            dd[x.uid] = frozenset((uid,))
          elif uid not in prev:
            dd[x.uid] = prev | frozenset((uid,))

  def _mut_mutable(self) -> set[int]:
    if self._cow & _COW_MUTABLE:
      self.mutable = set(self.mutable)
      self._cow &= ~_COW_MUTABLE
    return self.mutable

  def _mut_defs(self) -> dict[int, Expr]:
    if self._cow & _COW_DEFS:
      self.defs = dict(self.defs)
      self._cow &= ~_COW_DEFS
    return self.defs

  def _mut_bounds(self) -> dict[int, Expr]:
    if self._cow & _COW_BOUNDS:
      self.bounds = dict(self.bounds)
      self._cow &= ~_COW_BOUNDS
    return self.bounds

  def _mut_guarded(self) -> list[tuple[frozenset[object], Expr, Expr]]:
    if self._cow & _COW_GUARDED:
      self.guarded_eqs = list(self.guarded_eqs)
      self._cow &= ~_COW_GUARDED
    return self.guarded_eqs

  def _mut_expr_eqs(self) -> set[tuple[object, object]]:
    if self._cow & _COW_EXPRS:
      self.expr_eqs = set(self.expr_eqs)
      self._eq_vars = set(self._eq_vars)
      self._cow &= ~_COW_EXPRS
    self._eq_rep = None
    return self.expr_eqs

  def _mut_dims(self) -> dict[int, tuple[DimInfo, frozenset[tuple]]]:
    if self._cow & _COW_DIMS:
      self.dim_facts = dict(self.dim_facts)
      self._cow &= ~_COW_DIMS
    return self.dim_facts

  def _clear_poly(self) -> None:
    if self._cow & _COW_POLY:
      self._poly_cache = {}
      self._cow &= ~_COW_POLY
    elif self._poly_cache:
      self._poly_cache.clear()

  @classmethod
  def from_function(cls, fn: ir.Function) -> IndexFacts:
    """Seed facts from single-assignment integer definitions and array shape
    buckets in `fn`."""
    counts: dict[int, int] = {}
    values: dict[int, Expr] = {}
    vmap: dict[int, Var] = {}
    dfacts: dict[int, tuple[DimInfo, frozenset[tuple]]] = {}

    def _unpack_dim_fact(entry: tuple) -> tuple[DimInfo, frozenset[tuple]]:
      if len(entry) == 2:
        info, guards = entry
        return info, frozenset(guards)
      leaf_idx, axis, info = entry
      return info, frozenset({(leaf_idx, axis, info)})

    for p in fn.params:
      if isinstance(p, Var):
        vmap[p.uid] = p
        entry = fn.dim_facts.get(p.uid)
        if entry is not None:
          dfacts[p.uid] = _unpack_dim_fact(entry)
      else:
        vmap[p.offset.uid] = p.offset
        if p.strides is None:
          # C-contiguous array parameter always has offset == 0 (already in type_key)
          dfacts[p.offset.uid] = (DimInfo(0, 0, 0), frozenset())
        for d in p.shape:
          vmap[d.uid] = d
          entry = fn.dim_facts.get(d.uid)
          if entry is not None:
            dfacts[d.uid] = _unpack_dim_fact(entry)
        if p.strides:
          for st in p.strides:
            vmap[st.uid] = st
    subfns = getattr(fn, "subfunctions", ())
    for s in ir.walk_stmts(fn.body):
      for v in ir.stmt_defs(s):
        vmap[v.uid] = v
      if isinstance(s, Assign) and not isinstance(s.var.type, ir.BufType) and s.var.type.kind in "iu":
        if isinstance(s.value, Var) and s.value.uid == s.var.uid:
          continue
        uid = s.var.uid
        counts[uid] = counts.get(uid, 0) + 1
        values[uid] = s.value
      elif isinstance(s, ir.CallSub) and 0 <= s.sub_idx < len(subfns):
        sub = subfns[s.sub_idx]
        summary = getattr(sub, "_outline_summary", None)
        if summary is not None and summary.out_exprs:
          from ..syntax.clone import subst_expr

          amap = {p.uid: a for p, a in zip(sub.params, s.args) if isinstance(p, Var)}
          for out_v, oe in zip(s.outs, summary.out_exprs):
            if oe is not None and not isinstance(out_v.type, ir.BufType) and out_v.type.kind in "iu":
              uid = out_v.uid
              counts[uid] = counts.get(uid, 0) + 1
              values[uid] = subst_expr(oe, amap)
    mutable = {u for u, c in counts.items() if c > 1}
    # Never treat a definition that reads a mutable integer as a function-wide invariant.
    pure = {
      u: values[u]
      for u, c in counts.items()
      if c == 1
      and is_pure_expr(values[u])
      and not any(isinstance(x, Var) and x.uid in mutable for x in ir.walk_expr(values[u]))
    }
    param_defs = getattr(fn, "_param_defs", None)
    if param_defs:
      for u, expr in param_defs.items():
        if u not in counts and is_pure_expr(expr):
          pure[u] = expr
    facts = cls(pure, vmap, dim_facts=dfacts, used_guards=fn.dim_guards, mutable=mutable)
    if mutable and pure:
      facts._build_def_deps()
    param_eqs = getattr(fn, "_param_eqs", None)
    if param_eqs:
      for lhs, rhs in param_eqs:
        facts.record_equality(lhs, rhs)
    for s in fn.body:
      facts.record_stmt(s)
      if isinstance(s, ir.CallSub) and 0 <= s.sub_idx < len(subfns):
        sub = subfns[s.sub_idx]
        summary = getattr(sub, "_outline_summary", None)
        if summary is not None and summary.check_conds:
          from ..syntax.clone import subst_expr

          amap = {p.uid: a for p, a in zip(sub.params, s.args) if isinstance(p, Var)}
          for cond in summary.check_conds:
            facts.record_stmt(ir.Check(subst_expr(cond, amap), ir.ErrorInfo("ValueError", ""), ()))
    return facts

  def fork(self) -> IndexFacts:
    child = object.__new__(IndexFacts)
    child.defs = self.defs
    child.vars_by_uid = self.vars_by_uid  # monotonic uid -> Var table; safe to share
    child.bounds = self.bounds
    child.guarded_eqs = self.guarded_eqs
    child.expr_eqs = self.expr_eqs
    child.dim_facts = self.dim_facts
    child.used_guards = self.used_guards
    child.mutable = self.mutable
    child._def_deps = self._def_deps
    child._eq_vars = self._eq_vars
    child._poly_cache = self._poly_cache
    child._eq_rep = self._eq_rep
    self._cow = _COW_ALL
    child._cow = _COW_ALL
    return child

  def has_dim_facts(self) -> bool:
    return bool(self.dim_facts)

  def _dim_info_checked(
    self,
    e: Expr,
    extra: dict[int, DimInfo] | None = None,
    extra_defs: dict[int, Expr] | None = None,
    budget: int = 24,
  ) -> tuple[DimInfo, frozenset[tuple], bool]:
    """Soundly evaluate `e` in the `DimInfo` shape/divisibility domain,
    returning `(info, guard_deps, known_nonneg)` without committing guards yet.

    `known_nonneg` is `True` only when `e` is provably `>= 0` (never for
    unconstrained signed integers, preventing `DIM_TOP.lo == 0` from leaking into
    lower-bound proofs on signed arithmetic such as `x + 1` or `a - b`).
    """
    if budget <= 0:
      return DIM_TOP, frozenset(), False
    if isinstance(e, Const):
      if not isinstance(e.value, bool) and isinstance(e.value, int):
        v = int(e.value)
        if v >= 0:
          return DimInfo.from_const(v), frozenset(), True
        return DimInfo(0, None, pow2_align(v)), frozenset(), False
      return DIM_TOP, frozenset(), False
    if isinstance(e, Var):
      if extra is not None and e.uid in extra:
        return extra[e.uid], frozenset(), True
      u_nonneg = isinstance(e.type, ScalarType) and e.type.kind == "u"
      in_bounds = e.uid in self.bounds
      direct = self.dim_facts.get(e.uid)
      d = extra_defs.get(e.uid) if (extra_defs is not None and e.uid in extra_defs) else self.defs.get(e.uid)
      if d is not None:
        d_info, d_deps, d_nn = self._dim_info_checked(d, extra, extra_defs, budget - 1)
        if direct is not None:
          if d_nn:
            return direct[0].meet(d_info), direct[1] | d_deps, True
          return direct[0], direct[1], True
        return d_info, d_deps, d_nn or in_bounds or u_nonneg
      if direct is not None:
        return direct[0], direct[1], True
      if in_bounds or u_nonneg:
        return DIM_TOP, frozenset(), True
      return DIM_TOP, frozenset(), False
    if isinstance(e, ir.Cast):
      if is_lossless_int_cast(e.arg.type, e.type):
        return self._dim_info_checked(e.arg, extra, extra_defs, budget - 1)
      if isinstance(e.type, ScalarType) and e.type.kind == "u":
        return DIM_TOP, frozenset(), True
      return DIM_TOP, frozenset(), False
    if isinstance(e, Prim):
      if len(e.args) == 2:
        a_info, a_deps, a_nn = self._dim_info_checked(e.args[0], extra, extra_defs, budget - 1)
        b_info, b_deps, b_nn = self._dim_info_checked(e.args[1], extra, extra_defs, budget - 1)
        deps = a_deps | b_deps
        if e.op == "add":
          if a_nn and b_nn:
            return a_info.add(b_info), deps, True
          return DimInfo(0, None, _combine_align_gcd(a_info.align, b_info.align)), deps, False
        if e.op == "sub":
          if a_nn and b_nn and b_info.hi is not None and a_info.lo >= b_info.hi:
            return a_info.sub(b_info), deps, True
          return DimInfo(0, None, _combine_align_gcd(a_info.align, b_info.align)), deps, False
        if e.op == "mul":
          if a_nn and b_nn:
            return a_info.mul(b_info), deps, True
          al = 0 if (a_info.align == 0 or b_info.align == 0) else min(MAX_ALIGN, a_info.align * b_info.align)
          return DimInfo(0, None, al), deps, False
        if e.op == "floordiv":
          k = b_info.exact
          if a_nn and b_nn and k is not None and k > 0:
            return a_info.floordiv_const(k), deps, True
          return DIM_TOP, frozenset(), False
        if e.op == "min":
          if a_nn and b_nn:
            return a_info.imin(b_info), deps, True
          return DIM_TOP, frozenset(), False
        if e.op == "max":
          if a_nn and b_nn:
            return a_info.imax(b_info), deps, True
          if a_nn:
            return DimInfo(a_info.lo, None, 1), a_deps, True
          if b_nn:
            return DimInfo(b_info.lo, None, 1), b_deps, True
          return DIM_TOP, frozenset(), False
    return DIM_TOP, frozenset(), False

  def dim_info(
    self,
    e: Expr,
    extra: dict[int, DimInfo] | None = None,
    extra_defs: dict[int, Expr] | None = None,
    budget: int = 24,
  ) -> tuple[DimInfo, frozenset[tuple]]:
    """Soundly evaluate `e` in the `DimInfo` shape/divisibility domain,
    returning `(info, guard_deps)` without committing guards yet."""
    info, deps, _ = self._dim_info_checked(e, extra, extra_defs, budget)
    return info, deps

  def is_proven_nonneg(
    self,
    e: Expr,
    *,
    extra_nonneg: set[int] | None = None,
    commit_guards: bool = True,
  ) -> bool:
    """Return True iff `e` is soundly proven `>= 0` (never True for unknown signed ints)."""
    extra = {u: DIM_TOP for u in extra_nonneg} if extra_nonneg else None
    info, deps, nn = self._dim_info_checked(e, extra=extra)
    if nn and commit_guards and deps:
      self.commit_weakened_dim_guards(e, deps, lambda _info, is_nn: is_nn, extra=extra, keep_align=False)
    return nn

  def is_proven_positive(
    self,
    e: Expr,
    *,
    extra_nonneg: set[int] | None = None,
    commit_guards: bool = True,
  ) -> bool:
    """Return True iff `e` is soundly proven `>= 1` (committing minimal dim guards used)."""
    extra = {u: DIM_TOP for u in extra_nonneg} if extra_nonneg else None
    info, deps, nn = self._dim_info_checked(e, extra=extra)
    if nn and info.lo >= 1:
      if commit_guards and deps:
        self.commit_weakened_dim_guards(
          e, deps, lambda inf, is_nn: is_nn and inf.lo >= 1, extra=extra, keep_align=False
        )
      return True
    return False

  def commit_dim_guards(self, deps: frozenset[tuple]) -> None:
    if deps:
      self.used_guards.update(deps)

  def commit_weakened_dim_guards(
    self,
    e: Expr,
    deps: frozenset[tuple],
    predicate,
    *,
    extra: dict[int, DimInfo] | None = None,
    extra_defs: dict[int, Expr] | None = None,
    budget: int = 24,
    keep_align: bool = False,
    hint_hi: int | None = None,
  ) -> None:
    """Commit the weakest sound `DimInfo` guard per contributing input dimension in `deps`
    that still proves `predicate(info, known_nonneg)` on `e`.

    Never attaches alignment (`align > 1`) when `keep_align=False`, and drops guards
    entirely when `predicate` already holds under `DIM_TOP`.
    """
    if not deps:
      return

    # Group contributing guards by (leaf_idx, axis), meeting if multiple exist.
    raw_by_key: dict[tuple[int, int], DimInfo] = {}
    for li, ax, info in deps:
      k = (li, ax)
      prev = raw_by_key.get(k)
      raw_by_key[k] = info if prev is None else prev.meet(info)

    # Identify which uids in self.dim_facts are direct single-guard facts vs derived/multi-guard facts.
    direct_uids: dict[tuple[int, int], list[int]] = {}
    derived_keys: set[tuple[int, int]] = set()
    derived_uids: list[int] = []
    for uid, (df_info, df_guards) in self.dim_facts.items():
      if not df_guards:
        continue
      relevant = [g for g in df_guards if (g[0], g[1]) in raw_by_key]
      if not relevant:
        continue
      if len(df_guards) == 1 and len(relevant) == 1 and df_info == relevant[0][2]:
        k = (relevant[0][0], relevant[0][1])
        direct_uids.setdefault(k, []).append(uid)
      else:
        for g in relevant:
          derived_keys.add((g[0], g[1]))
        derived_uids.append(uid)

    cur_map: dict[tuple[int, int], DimInfo] = dict(raw_by_key)

    def _holds_under(cand_map: dict[tuple[int, int], DimInfo]) -> bool:
      patched = dict(self.dim_facts)
      for k, c_info in cand_map.items():
        if k in derived_keys:
          continue
        for uid in direct_uids.get(k, ()):
          g_tuple = frozenset() if c_info.is_top else frozenset({(k[0], k[1], c_info)})
          patched[uid] = (c_info, g_tuple)
      if not keep_align and derived_uids:
        for uid in derived_uids:
          df_info, df_guards = self.dim_facts[uid]
          w_info = df_info if df_info.hi == df_info.lo else DimInfo(df_info.lo, df_info.hi, 1)
          patched[uid] = (w_info, df_guards)
      saved = self.dim_facts
      self.dim_facts = patched
      try:
        inf, _d, nn = self._dim_info_checked(e, extra, extra_defs, budget)
        return bool(predicate(inf, nn))
      finally:
        self.dim_facts = saved

    for k in sorted(raw_by_key):
      raw = raw_by_key[k]
      if k in derived_keys:
        if not keep_align and raw.hi != raw.lo and raw.align > 1:
          cur_map[k] = DimInfo(raw.lo, raw.hi, 1)
        continue

      # 1. Try dropping this guard completely (DIM_TOP).
      cur_map[k] = DIM_TOP
      if _holds_under(cur_map):
        continue

      if not keep_align:
        # 2. Try lower-bound-only guard (no hi, no align) with minimal lo.
        if raw.lo >= 1:
          cur_map[k] = DimInfo(raw.lo, None, 1)
          if _holds_under(cur_map):
            # Fast paths for the two overwhelmingly common cases: >= 1 and >= 2.
            cur_map[k] = DimInfo(1, None, 1)
            if _holds_under(cur_map):
              continue
            if raw.lo >= 2:
              cur_map[k] = DimInfo(2, None, 1)
              if _holds_under(cur_map):
                continue
            lo_low, lo_high = 2 if raw.lo >= 2 else 1, raw.lo
            while lo_low + 1 < lo_high:
              mid = (lo_low + lo_high) // 2
              cur_map[k] = DimInfo(mid, None, 1)
              if _holds_under(cur_map):
                lo_high = mid
              else:
                lo_low = mid
            cur_map[k] = DimInfo(lo_high, None, 1)
            continue
        # 3. Try upper-bound-only guard (no lo, no align).
        if raw.hi is not None:
          if hint_hi is not None and hint_hi >= raw.hi:
            cur_map[k] = DimInfo(0, hint_hi, 1)
            if _holds_under(cur_map):
              continue
          cur_map[k] = DimInfo(0, raw.hi, 1)
          if _holds_under(cur_map):
            continue
        # 4. Try stripping alignment only.
        if raw.hi != raw.lo and raw.align > 1:
          cur_map[k] = DimInfo(raw.lo, raw.hi, 1)
          if _holds_under(cur_map):
            continue
        cur_map[k] = raw
      else:
        # Alignment-sensitive predicate: try pure alignment guard (no lo/hi) with minimal power-of-2 divisor.
        found = False
        a = 2
        while a <= MAX_ALIGN:
          if raw.align == 0 or (a <= raw.align and (raw.align % a) == 0):
            cur_map[k] = DimInfo(0, None, a)
            if _holds_under(cur_map):
              found = True
              break
          a *= 2
        if found:
          continue
        # Try keeping range bounds with minimal alignment.
        a = 1
        while a <= MAX_ALIGN:
          if a == 1 or raw.align == 0 or (a <= raw.align and (raw.align % a) == 0):
            cur_map[k] = DimInfo(raw.lo, raw.hi, a)
            if _holds_under(cur_map):
              found = True
              break
          a *= 2
        if not found:
          cur_map[k] = raw

    for (li, ax), g_info in cur_map.items():
      if not g_info.is_top:
        self.used_guards.add((li, ax, g_info))

  def commit_range_guards(
    self,
    e: Expr,
    deps: frozenset[tuple],
    *,
    lo_ge: int | None = None,
    hi_le: int | None = None,
    hi_lt: int | None = None,
    extra: dict[int, DimInfo] | None = None,
    extra_defs: dict[int, Expr] | None = None,
  ) -> None:
    """Commit minimal alignment-free range guards proving `e` satisfies `[lo_ge, hi_le]`."""
    eff_hi = hi_le
    if hi_lt is not None:
      eff_hi = hi_lt - 1 if eff_hi is None else min(eff_hi, hi_lt - 1)

    def _pred(inf: DimInfo, is_nn: bool) -> bool:
      if lo_ge is not None and not (is_nn and inf.lo >= lo_ge):
        return False
      if eff_hi is not None and not (inf.hi is not None and inf.hi <= eff_hi):
        return False
      return True

    self.commit_weakened_dim_guards(
      e, deps, _pred, extra=extra, extra_defs=extra_defs, keep_align=False, hint_hi=eff_hi
    )

  def require_dim_info(self, e: Expr) -> DimInfo:
    """Evaluate `dim_info(e)` and commit its contributing input guards when
    the result is strictly more informative than `TOP`."""
    info, deps = self.dim_info(e)
    if not info.is_top and deps:
      self.used_guards.update(deps)
    return info

  def stage_index_div4(
    self,
    stage_body: list[ir.Stmt],
    raw_idx: Expr,
    fast_var: Var,
    slow_var: Var,
  ) -> bool:
    """Return True if `raw_idx` is provably divisible by 4 whenever
    `fast_var` is a multiple of 4 (committing minimal divisibility guards if True)."""
    local_defs = {s.var.uid: s.value for s in stage_body if isinstance(s, Assign)}
    extra = {
      fast_var.uid: DimInfo(0, None, 4),
      slow_var.uid: DimInfo(0, None, 1),
    }
    info, deps = self.dim_info(raw_idx, extra=extra, extra_defs=local_defs)
    if info.divisible_by(4):
      self.commit_weakened_dim_guards(
        raw_idx,
        deps,
        lambda inf, _nn: inf.divisible_by(4),
        extra=extra,
        extra_defs=local_defs,
        keep_align=True,
      )
      return True
    return False

  def note_var(self, v: Var) -> None:
    self.vars_by_uid[v.uid] = v

  def bind_index(self, v: Var, bound: Expr) -> None:
    """Record that loop index `v` ranges over `[0, bound)`."""
    self.vars_by_uid[v.uid] = v
    self._mut_bounds()[v.uid] = bound

  def _canon_var(self, v: Var, budget: int = 20) -> Expr:
    self.vars_by_uid[v.uid] = v
    cur: Expr = v
    steps = 0
    while isinstance(cur, Var) and cur.uid in self.defs and steps < budget:
      nxt = self.defs[cur.uid]
      if isinstance(nxt, Var):
        self.vars_by_uid[nxt.uid] = nxt
        cur = nxt
        steps += 1
      elif isinstance(nxt, Const):
        return nxt
      else:
        break
    return cur

  def record_equality(self, a: Expr, b: Expr) -> None:
    """Record a proven equality `a == b` (oriented acyclic: higher uid -> lower uid or Const)."""
    ra = self.resolve(a)
    rb = self.resolve(b)
    if ra is rb:
      return
    tra, trb = type(ra), type(rb)
    if tra is Var and trb is Var and ra.uid == rb.uid:  # type: ignore[union-attr]
      return
    if tra is Const and trb is Const and ra.value == rb.value:  # type: ignore[union-attr]
      return
    if tra is Var and trb is Const and type(ra.type) is not ir.BufType and ra.type.kind in "iu":  # type: ignore[union-attr]
      if ra.uid not in self.defs:
        self._set_def(ra.uid, rb)
        self.vars_by_uid[ra.uid] = ra
        self._clear_poly()
    elif isinstance(rb, Var) and isinstance(ra, Const) and not isinstance(rb.type, ir.BufType) and rb.type.kind in "iu":
      if rb.uid not in self.defs:
        self._set_def(rb.uid, ra)
        self.vars_by_uid[rb.uid] = rb
        self._clear_poly()
    elif (
      isinstance(ra, Var)
      and isinstance(rb, Var)
      and ra.uid != rb.uid
      and not isinstance(ra.type, ir.BufType)
      and not isinstance(rb.type, ir.BufType)
      and ra.type.kind in "iu"
      and rb.type.kind in "iu"
    ):
      hi, lo = (ra, rb) if ra.uid > rb.uid else (rb, ra)
      if hi.uid not in self.defs:
        self._set_def(hi.uid, lo)
        self.vars_by_uid[hi.uid] = hi
        self.vars_by_uid[lo.uid] = lo
        self._clear_poly()
        if hi.uid in self.dim_facts:
          hi_info, hi_deps = self.dim_facts[hi.uid]
          df = self._mut_dims()
          if lo.uid in df:
            lo_info, lo_deps = df[lo.uid]
            df[lo.uid] = (lo_info.meet(hi_info), lo_deps | hi_deps)
          else:
            df[lo.uid] = (hi_info, hi_deps)
    elif (
      isinstance(a, Var)
      and isinstance(rb, (Var, Const))
      and not isinstance(a.type, ir.BufType)
      and a.type.kind in "iu"
      and not isinstance(ra, (Var, Const))
    ):
      # A Check(a == rb) where a was previously bound to a complex expr (e.g. select) simplifies a -> rb
      self._set_def(a.uid, rb)
      self.vars_by_uid[a.uid] = a
      if isinstance(rb, Var):
        self.vars_by_uid[rb.uid] = rb
      self._clear_poly()
    elif (
      isinstance(b, Var)
      and isinstance(ra, (Var, Const))
      and not isinstance(b.type, ir.BufType)
      and b.type.kind in "iu"
      and not isinstance(rb, (Var, Const))
    ):
      self._set_def(b.uid, ra)
      self.vars_by_uid[b.uid] = b
      if isinstance(ra, Var):
        self.vars_by_uid[ra.uid] = ra
      self._clear_poly()
    else:
      ka, kb = self.expr_key(a), self.expr_key(b)
      if ka != kb:
        eqs = self._mut_expr_eqs()
        eqs.add((ka, kb))
        eqs.add((kb, ka))
        _collect_key_vars(ka, self._eq_vars)
        _collect_key_vars(kb, self._eq_vars)
      # Cancel common multiplicative factors under non-empty positivity guards:
      # `(c_1 * ... * c_m) * A == (c_1 * ... * c_m) * B` implies `A == B` whenever every c_i > 0.
      fa = self._collect_mul_factors(ra)
      fb = self._collect_mul_factors(rb)
      if len(fa) >= 2 and len(fb) >= 2:
        fb_pool = list(fb)
        common_keys: list[object] = []
        rem_a: list[Expr] = []
        for x in fa:
          kx = self.expr_key(x)
          hit = next((j for j, y in enumerate(fb_pool) if self.expr_key(y) == kx), -1)
          if hit >= 0:
            fb_pool.pop(hit)
            if not (isinstance(x, Const) and x.value > 0):
              common_keys.append(kx)
          else:
            rem_a.append(x)
        rem_b = fb_pool
        if rem_a and rem_b and (len(rem_a) < len(fa) or len(rem_b) < len(fb)):
          lhs_rem = rem_a[0]
          for x in rem_a[1:]:
            lhs_rem = Prim("mul", (lhs_rem, x), lhs_rem.type)
          rhs_rem = rem_b[0]
          for x in rem_b[1:]:
            rhs_rem = Prim("mul", (rhs_rem, x), rhs_rem.type)
          if not common_keys:
            self.record_equality(lhs_rem, rhs_rem)
          else:
            self._mut_guarded().append((frozenset(common_keys), lhs_rem, rhs_rem))

  def _collect_mul_factors(self, e: Expr) -> list[Expr]:
    out: list[Expr] = []
    stack: list[Expr] = [e]
    while stack:
      cur = self.resolve(stack.pop())
      if isinstance(cur, Prim) and cur.op == "mul" and len(cur.args) == 2:
        stack.append(cur.args[1])
        stack.append(cur.args[0])
      else:
        out.append(cur)
    return out

  def _invalidate_var_refs(self, uid: int) -> None:
    """Drop cached checked equalities and dependent local defs mentioning `uid` when a mutable scalar is reassigned."""
    if self.defs:
      dd = self._def_deps if self._def_deps is not None else self._build_def_deps()
      dep_uids = dd.get(uid)
      if uid in self.defs or dep_uids:
        d = self._mut_defs()
        d.pop(uid, None)
        if dep_uids:
          for k in dep_uids:
            d.pop(k, None)
          self._mut_def_deps().pop(uid, None)
        self._clear_poly()
    if self.expr_eqs and uid in self._eq_vars:
      vkey = ("v", uid)

      def _mentions(k: object) -> bool:
        if k == vkey:
          return True
        if isinstance(k, tuple):
          return any(_mentions(item) for item in k)
        return False

      keep = {(a, b) for a, b in self.expr_eqs if not (_mentions(a) or _mentions(b))}
      if len(keep) != len(self.expr_eqs):
        self.expr_eqs = keep
        new_vars: set[int] = set()
        for a, b in keep:
          _collect_key_vars(a, new_vars)
          _collect_key_vars(b, new_vars)
        self._eq_vars = new_vars
        self._cow &= ~_COW_EXPRS
        self._eq_rep = None

  def record_stmt(self, s: ir.Stmt) -> None:
    """Absorb integer definitions and checked equalities from `s`."""
    if isinstance(s, Assign) and not isinstance(s.var.type, ir.BufType) and s.var.type.kind in "iu":
      if isinstance(s.value, Var) and s.value.uid == s.var.uid:
        return
      uid = s.var.uid
      was_seen = uid in self.vars_by_uid
      self.vars_by_uid[uid] = s.var
      if uid in self.mutable:
        self._invalidate_var_refs(uid)
        return
      if uid in self.defs:
        # Reassignment after a prior recorded definition: mark mutable and drop stale def/refs.
        if self.defs[uid] is not s.value:
          self._mut_mutable().add(uid)
          self._invalidate_var_refs(uid)
        return
      if is_pure_expr(s.value):
        self._set_def(uid, s.value)
        if was_seen:
          self._clear_poly()
    elif isinstance(s, ir.Check) and isinstance(s.cond, Prim) and s.cond.op == "eq" and len(s.cond.args) == 2:
      self.record_equality(s.cond.args[0], s.cond.args[1])
    elif isinstance(s, ir.Check) and isinstance(s.cond, Prim) and s.cond.op == "ne" and len(s.cond.args) == 2:
      # For a provably non-negative integer variable (e.g. array shape dim), `x != 0` implies `x >= 1`.
      v_nz, z_c = s.cond.args
      if isinstance(z_c, Const) and z_c.value == 0 and isinstance(v_nz, Var):
        cur_info, cur_deps, cur_nn = self._dim_info_checked(v_nz)
        if cur_nn and cur_info.lo == 0:
          self._mut_dims()[v_nz.uid] = (cur_info.meet(DimInfo(1, None, 1)), cur_deps)
      elif isinstance(v_nz, Const) and v_nz.value == 0 and isinstance(z_c, Var):
        cur_info, cur_deps, cur_nn = self._dim_info_checked(z_c)
        if cur_nn and cur_info.lo == 0:
          self._mut_dims()[z_c.uid] = (cur_info.meet(DimInfo(1, None, 1)), cur_deps)
    elif isinstance(s, ir.If) and not s.orelse and s.then and all(isinstance(t, ir.Check) for t in s.then):
      # Guarded hoisted check: `if prod(dims) > 0: check (a == b)`
      guard_dims = self._positive_product_dims(s.cond)
      if guard_dims is not None:
        geqs = self._mut_guarded()
        for t in s.then:
          if isinstance(t, ir.Check) and isinstance(t.cond, Prim) and t.cond.op == "eq" and len(t.cond.args) == 2:
            geqs.append((guard_dims, t.cond.args[0], t.cond.args[1]))

  def activate_nonempty(self, shape: tuple[Expr, ...]) -> None:
    """Activate any guarded `if prod(dims) > 0: check (a == b)` equalities
    implied when entering an operator over non-empty `shape`."""
    if not self.guarded_eqs:
      return
    shape_keys = frozenset(self.expr_key(d) for d in shape)
    for guard_dims, a, b in self.guarded_eqs:
      if guard_dims <= shape_keys:
        self.record_equality(a, b)

  def _positive_product_dims(self, cond: Expr) -> frozenset[object] | None:
    """If `cond` is `prod(d_0, ..., d_k) > 0`, return the set of keys `{key(d_i)}`."""
    if not (isinstance(cond, Prim) and cond.op == "gt" and len(cond.args) == 2):
      return None
    if not (isinstance(cond.args[1], Const) and cond.args[1].value == 0):
      return None
    dims: list[object] = []

    def collect(e: Expr) -> None:
      if isinstance(e, Prim) and e.op == "mul" and len(e.args) == 2:
        collect(e.args[0])
        collect(e.args[1])
      elif isinstance(e, Const) and e.value > 0:
        return
      else:
        dims.append(self.expr_key(e))

    collect(cond.args[0])
    return frozenset(dims) if dims else None

  def resolve(self, e: Expr, budget: int = 20) -> Expr:
    """Substitute single-assignment integer definitions and fold trivial identities."""
    t = type(e)
    if t is Const or t is Load or t is ir.Null:
      return e
    if t is Var:
      uid = e.uid  # type: ignore[union-attr]
      self.vars_by_uid[uid] = e  # type: ignore[assignment]
      d = self.defs.get(uid)
      return e if d is None or budget <= 0 else self.resolve(d, budget - 1)
    if t is Prim:
      raw_args = e.args  # type: ignore[union-attr]
      n = len(raw_args)
      if n == 2:
        a = self.resolve(raw_args[0], budget - 1)
        b = self.resolve(raw_args[1], budget - 1)
        ta, tb = type(a), type(b)
        op = e.op  # type: ignore[union-attr]
        if op == "add":
          if ta is Const and a.value == 0:  # type: ignore[union-attr]
            return b
          if tb is Const and b.value == 0:  # type: ignore[union-attr]
            return a
          if ta is Const and tb is Const:
            return Const(a.value + b.value, e.type)  # type: ignore[union-attr]
        elif op == "sub":
          if tb is Const and b.value == 0:  # type: ignore[union-attr]
            return a
          if ta is Const and tb is Const:
            return Const(a.value - b.value, e.type)  # type: ignore[union-attr]
        elif op == "mul":
          if ta is Const and a.value == 1:  # type: ignore[union-attr]
            return b
          if tb is Const and b.value == 1:  # type: ignore[union-attr]
            return a
          if (ta is Const and a.value == 0) or (tb is Const and b.value == 0):  # type: ignore[union-attr]
            return Const(0, e.type)
          if ta is Const and tb is Const:
            return Const(a.value * b.value, e.type)  # type: ignore[union-attr]
        if a is raw_args[0] and b is raw_args[1]:
          return e
        return Prim(op, (a, b), e.type)
      next_b = min(budget - 1, 4) if e.op == "select" else budget - 1  # type: ignore[union-attr]
      args = tuple(self.resolve(x, next_b) for x in raw_args)
      if all(x is y for x, y in zip(args, raw_args)):
        return e
      return Prim(e.op, args, e.type)  # type: ignore[union-attr]
    if t is ir.Cast:
      inner = self.resolve(e.arg, budget - 1)  # type: ignore[union-attr]
      if inner.type is e.type:
        return inner
      return e if inner is e.arg else ir.Cast(inner, e.type)  # type: ignore[union-attr]
    return e

  def affine(self, e: Expr, budget: int = 20) -> AffineExpr:
    """Normalize integer expression `e` to canonical `AffineExpr`."""
    t = type(e)
    if t is Const:
      v = e.value  # type: ignore[union-attr]
      if type(v) is int:
        return AffineExpr.const(v)
      return AffineExpr.factor(("o", self._struct_key(e, budget)))
    if t is Var:
      uid = e.uid  # type: ignore[union-attr]
      self.vars_by_uid[uid] = e  # type: ignore[assignment]
      cached = self._poly_cache.get(uid)
      if cached is not None:
        return cached
      d = self.defs.get(uid)
      if d is not None and budget > 0:
        res = self.affine(d, budget - 1)
        if not (self._cow & _COW_POLY):
          self._poly_cache[uid] = res
        return res
      return AffineExpr.factor(("v", uid))
    if t is Prim and budget > 0:
      op = e.op  # type: ignore[union-attr]
      args = e.args  # type: ignore[union-attr]
      if len(args) == 2:
        if op == "add":
          return self.affine(args[0], budget - 1).add(self.affine(args[1], budget - 1), 1)
        if op == "sub":
          return self.affine(args[0], budget - 1).add(self.affine(args[1], budget - 1), -1)
        if op == "mul":
          return self.affine(args[0], budget - 1).mul(self.affine(args[1], budget - 1))
      elif op == "neg" and len(args) == 1:
        return self.affine(args[0], budget - 1).neg()
    elif t is ir.Cast and is_lossless_int_cast(e.arg.type, e.type):  # type: ignore[union-attr]
      return self.affine(e.arg, budget - 1)  # type: ignore[union-attr]
    return AffineExpr.factor(("o", self._struct_key(e, budget)))

  def axis_stride(self, index: Expr, axis: Var) -> int | None:
    """Constant change in an address for a unit step along an iteration axis."""
    coefficient = 0
    factor = ("v", axis.uid)
    for term, scale in self.affine(index).terms:
      if any(k == "o" and _key_mentions_uid(payload, axis.uid) for k, payload in term):
        return None
      if factor in term:
        if term != (factor,):
          return None
        coefficient += scale
    return coefficient

  def _struct_key(self, e: Expr, budget: int = 20) -> object:
    t = type(e)
    if t is Var:
      uid = e.uid  # type: ignore[union-attr]
      self.vars_by_uid[uid] = e  # type: ignore[assignment]
      d = self.defs.get(uid)
      return ("v", uid) if d is None or budget <= 0 else self._struct_key(d, budget - 1)
    if t is Const:
      return ("c", e.value, e.type)  # type: ignore[union-attr]
    if t is Prim:
      args = e.args  # type: ignore[union-attr]
      if len(args) == 2:
        return ("p", e.op, (self._struct_key(args[0], budget - 1), self._struct_key(args[1], budget - 1)))  # type: ignore[union-attr]
      next_b = min(budget - 1, 4) if e.op == "select" else budget - 1  # type: ignore[union-attr]
      return ("p", e.op, tuple(self._struct_key(a, next_b) for a in args))  # type: ignore[union-attr]
    if t is ir.Cast:
      return ("t", e.type, self._struct_key(e.arg, budget - 1))  # type: ignore[union-attr]
    if t is Load:
      return ("l", e.buf.uid, self._struct_key(e.index, budget - 1))  # type: ignore[union-attr]
    if t is ir.RtCall:
      return ("r", e.name, e.type, tuple(self._struct_key(a, budget - 1) for a in e.args))  # type: ignore[union-attr]
    return ("?", id(e))

  def expr_key(self, e: Expr) -> object:
    """Canonical equality key for `e` (polynomial-normal for integers, structural otherwise)."""
    et = e.type
    if not isinstance(et, ir.BufType) and et.kind in "iu":
      te = type(e)
      if te is Var:
        uid = e.uid  # type: ignore[union-attr]
        if uid not in self.defs:
          self.vars_by_uid[uid] = e  # type: ignore[assignment]
          return ("aff", (((("v", uid),), 1),))
      elif te is Const and not isinstance(e.value, bool):  # type: ignore[union-attr]
        v = int(e.value)  # type: ignore[union-attr]
        return ("aff", (((), v),) if v else ())
      return ("aff", self.affine(e).terms)
    return self._struct_key(e)

  def _build_eq_rep(self) -> dict[object, object]:
    rep: dict[object, object] = {}
    if self.expr_eqs:
      adj: dict[object, list[object]] = {}
      for x, y in self.expr_eqs:
        adj.setdefault(x, []).append(y)
      for node in adj:
        if node in rep:
          continue
        stack = [node]
        rep[node] = node
        while stack:
          cur = stack.pop()
          for nxt in adj.get(cur, ()):
            if nxt not in rep:
              rep[nxt] = node
              stack.append(nxt)
    self._eq_rep = rep
    return rep

  def canon_key(self, e: Expr) -> object:
    """Canonical equality key for `e` modulo recorded `expr_eqs`."""
    k = self.expr_key(e)
    if not self.expr_eqs:
      return k
    rep = self._eq_rep
    if rep is None:
      rep = self._build_eq_rep()
    return rep.get(k, k)

  def _same_key(self, ka: object, kb: object) -> bool:
    if ka == kb:
      return True
    if not self.expr_eqs:
      return False
    rep = self._eq_rep
    if rep is None:
      rep = self._build_eq_rep()
    return rep.get(ka, ka) == rep.get(kb, kb)

  def same_expr(self, a: Expr, b: Expr) -> bool:
    return self._same_key(self.expr_key(a), self.expr_key(b))

  def same_shape(self, a: tuple[Expr, ...], b: tuple[Expr, ...]) -> bool:
    return len(a) == len(b) and all(self.same_expr(x, y) for x, y in zip(a, b))

  def same_iteration_shape(self, a: tuple[Expr, ...], b: tuple[Expr, ...]) -> bool:
    """True if two loop shapes execute the exact same index space.

    Extends `same_shape` with sound factor cancellation: if `a` and `b`
    have the same rank, match on every axis except one, and `prod(a) == prod(b)`
    is proven, then either a shared axis is 0 (both loops execute 0 times) or all
    shared axes are positive (proving the remaining axis equal)."""
    n = len(a)
    if n != len(b):
      return False
    diff_count = 0
    for x, y in zip(a, b):
      if not self._same_key(self.expr_key(x), self.expr_key(y)):
        diff_count += 1
        if diff_count > 1 or n < 2:
          return False
    if diff_count == 0:
      return True
    return self.same_expr(ops.iprod(a), ops.iprod(b))

  def _rebuild_expr(self, poly: AffineExpr) -> Expr | None:
    """Rebuild an `Expr` from an `AffineExpr` if every factor is a known Var."""
    if not poly.terms:
      return ops.ZERO
    acc: Expr | None = None
    for mon, coeff in poly.terms:
      term: Expr | None = None
      for kind, payload in mon:
        if kind != "v" or payload not in self.vars_by_uid:
          return None
        v = self.vars_by_uid[payload]
        term = v if term is None else ops.imul(term, v)
      if term is None:
        part: Expr = Const(coeff, ops.I)
      elif coeff == 1:
        part = term
      elif coeff == -1:
        part = ops.isub(ops.ZERO, term)
      else:
        part = ops.imul(Const(coeff, ops.I), term)
      acc = part if acc is None else ops.iadd(acc, part)
    return ops.ZERO if acc is None else acc

  def stride_of(self, e: Expr, var: Var) -> Expr | None:
    """Affine coefficient (stride) of `var` in integer expression `e`, or `None` if nonlinear."""
    cv = self._canon_var(var)
    if not isinstance(cv, Var):
      return ops.ZERO
    target = ("v", cv.uid)
    poly = self.affine(e)
    out: dict[Monomial, int] = {}
    for mon, coeff in poly.terms:
      cnt = mon.count(target)
      if cnt > 1:
        return None
      if cnt == 1:
        idx = mon.index(target)
        rem = mon[:idx] + mon[idx + 1 :]
        out[rem] = out.get(rem, 0) + coeff
      else:
        # Check whether an opaque factor inside `mon` mentions `var`
        for kind, payload in mon:
          if kind == "o" and _key_mentions_uid(payload, cv.uid):
            return None
    return self._rebuild_expr(AffineExpr.from_dict(out))

  def lift_outside(self, e: Expr, inner: set[int], budget: int = 40) -> Expr | None:
    """Rewrite `e` without variables in `inner` by substituting pure definitions;
    return `None` if `e` genuinely depends on `inner`."""
    if isinstance(e, Const):
      return e
    if isinstance(e, Var):
      if e.uid not in inner:
        return e
      d = self.defs.get(e.uid)
      if d is None or budget <= 0:
        return None
      return self.lift_outside(d, inner, budget - 1)
    if isinstance(e, Prim):
      args = [self.lift_outside(a, inner, budget - 1) for a in e.args]
      if any(a is None for a in args):
        return None
      return ops.prim(e.op, tuple(args), e.type)  # type: ignore[arg-type]
    if isinstance(e, ir.Cast):
      a = self.lift_outside(e.arg, inner, budget - 1)
      return None if a is None else ops.cast(a, e.type)
    return None

  def _is_in_bounds(self, coord: Expr, dim: Expr) -> bool:
    """Conservatively prove `0 <= coord < dim` using recorded loop bounds and affine identities."""
    p_coord = self.affine(coord)
    p_dim = self.affine(dim)
    # 1. Constant coordinate: 0 <= c < dim (for Const dim, or c == 0 for symbolic dim inside non-empty consumer)
    c_val = p_coord.is_const()
    d_val = p_dim.is_const()
    if c_val is not None:
      if c_val < 0:
        return False
      if d_val is not None:
        return c_val < d_val
      return c_val == 0
    # 2. Single loop variable with optional constant shift: v + off (or (dim - 1) - v)
    var_terms = [(m, c) for m, c in p_coord.terms if m != ()]
    off = dict(p_coord.terms).get((), 0)
    if len(var_terms) == 1 and len(var_terms[0][0]) == 1 and var_terms[0][0][0][0] == "v":
      v_uid = var_terms[0][0][0][1]
      coeff = var_terms[0][1]
      bound = self.bounds.get(v_uid)
      if bound is None:
        return False
      p_bound = self.affine(bound)
      if coeff == 1 and off >= 0:
        # 0 <= v + off < dim  <==  bound + off <= dim  <==  dim - (bound + off) >= 0 (const >= 0)
        diff = p_dim.add(p_bound.add(AffineExpr.const(off), 1), -1).is_const()
        return diff is not None and diff >= 0
    # 3. Reversed index: (dim - 1 - off) - v where v < bound and bound + off <= dim
    if len(var_terms) >= 1:
      # Check if dim - 1 - coord == v + k with k >= 0 and bound + k <= dim
      rev = p_dim.add(AffineExpr.const(-1), 1).add(p_coord, -1)
      rev_vars = [(m, c) for m, c in rev.terms if m != ()]
      rev_off = dict(rev.terms).get((), 0)
      if len(rev_vars) == 1 and len(rev_vars[0][0]) == 1 and rev_vars[0][0][0][0] == "v":
        v_uid = rev_vars[0][0][0][1]
        if rev_vars[0][1] == 1 and rev_off >= 0 and v_uid in self.bounds:
          diff = p_dim.add(self.affine(self.bounds[v_uid]).add(AffineExpr.const(rev_off), 1), -1).is_const()
          return diff is not None and diff >= 0
    return False

  def decompose_row_major(
    self, idx: Expr, shape: tuple[Expr, ...], require_bounds: bool = True
  ) -> tuple[Expr, ...] | None:
    """Decompose flat row-major index `idx` into coordinates `(c_0, ..., c_{r-1})`
    such that `row_major(c, shape) == idx`.

    When `require_bounds` is True (default for rank >= 2), every coordinate is
    provably in `[0, shape[k])` so flat reshapes or out-of-range strides cannot
    be mis-decomposed."""
    rank = len(shape)
    if rank == 0:
      return () if self.affine(idx).is_const() == 0 else None
    if rank == 1:
      # In 1D, row_major((idx,), (N,)) is the identity: any valid Load(buf, idx)
      # in the consumer already addresses a valid element of the 1D producer.
      return (idx,)

    # Compute row-major strides S_k = prod(shape[k+1:])
    strides: list[AffineExpr] = [AffineExpr.const(1)] * rank
    for k in range(rank - 2, -1, -1):
      strides[k] = strides[k + 1].mul(self.affine(shape[k + 1]))

    rem = self.affine(idx)
    coords: list[Expr] = []
    for k in range(rank - 1):
      sk = strides[k]
      if len(sk.terms) != 1:
        return None
      s_mon, s_coeff = sk.terms[0]
      if s_coeff == 0:
        return None
      # Extract terms of `rem` divisible by s_mon (and s_coeff)
      q_terms: dict[Monomial, int] = {}
      left_terms: dict[Monomial, int] = {}
      for mon, coeff in rem.terms:
        q_mon = _monomial_div(mon, s_mon)
        if q_mon is not None and coeff % s_coeff == 0:
          q_terms[q_mon] = q_terms.get(q_mon, 0) + (coeff // s_coeff)
        else:
          left_terms[mon] = left_terms.get(mon, 0) + coeff
      # For constant stride (s_mon == ()), avoid pulling a constant offset into c_k
      # unless no symbolic stride handles it; only strip constant term if dim is const.
      if s_mon == ():
        # Constant strides like (M, 4): handle via non-constant terms divisible by s_coeff
        q_const = q_terms.pop((), 0)
        if q_const:
          left_terms[()] = left_terms.get((), 0) + q_const * s_coeff
      q_expr = self._rebuild_expr(AffineExpr.from_dict(q_terms))
      if q_expr is None:
        return None
      coords.append(q_expr)
      rem = AffineExpr.from_dict(left_terms)

    last_expr = self._rebuild_expr(rem)
    if last_expr is None:
      return None
    coords.append(last_expr)

    # Verify exact row-major reconstruction
    recon = self.affine(coords[0])
    for c, d in zip(coords[1:], shape[1:]):
      recon = recon.mul(self.affine(d)).add(self.affine(c), 1)
    if recon.terms != self.affine(idx).terms:
      return None
    if require_bounds and not all(self._is_in_bounds(c, d) for c, d in zip(coords, shape)):
      return None
    return tuple(coords)


def _monomial_div(num: Monomial, den: Monomial) -> Monomial | None:
  """Return `num / den` as a sorted Monomial if `den` divides `num`, else `None`."""
  if not den:
    return num
  rem = list(num)
  for f in den:
    try:
      rem.remove(f)
    except ValueError:
      return None
  return tuple(rem)


def _key_mentions_uid(k: object, uid: int) -> bool:
  if not isinstance(k, tuple):
    return False
  if len(k) == 2 and k[0] == "v":
    return k[1] == uid
  return any(_key_mentions_uid(x, uid) for x in k)


# ---------------------------------------------------------------------------
# BufferInfo: alias, root allocation, escape, and reader analysis
# ---------------------------------------------------------------------------


def is_pure_expr(e: Expr) -> bool:
  t = type(e)
  if t is Const or t is Var or t is ir.Null:
    return True
  rt_t = ir.RtCall
  if t is rt_t:
    return bool(e.pure)  # type: ignore[union-attr]
  for x in ir.walk_expr(e):
    if type(x) is rt_t and not x.pure:  # type: ignore[union-attr]
      return False
  return True


def buffer_accesses(stmts: list, *, implicit_scatter_reads: bool = True) -> tuple[set[int], set[int]]:
  """Return the buffers read and written, including accumulator reads by default.

  Sibling fusion checks the implicit accumulator separately from explicit
  loads, even if both refer to the same destination.
  """
  reads: set[int] = set()
  writes: set[int] = set()
  load_t = Load
  var_t = Var
  buf_t = ir.BufType
  store_t = ir.Store
  scatter_t = ir.IndexScatter
  expand_t = ir.IndexExpand
  callsub_t = ir.CallSub
  const_t = Const
  prim_t = ir.Prim
  rt_t = ir.RtCall
  cast_t = ir.Cast
  null_t = ir.Null
  add_r = reads.add
  add_w = writes.add

  def _scan_expr_loads(e: Expr) -> None:
    et = type(e)
    if et is const_t or et is var_t or et is null_t:
      return
    stack = [e]
    pop = stack.pop
    extend = stack.extend
    append = stack.append
    while stack:
      cur = pop()
      ct = type(cur)
      if ct is load_t:
        add_r(cur.buf.uid)  # type: ignore[union-attr]
        append(cur.index)  # type: ignore[union-attr]
      elif ct is prim_t or ct is rt_t:
        extend(cur.args)  # type: ignore[union-attr]
      elif ct is cast_t:
        append(cur.arg)  # type: ignore[union-attr]
      elif ct is not const_t and ct is not var_t and ct is not null_t:
        ch = ir.children(cur)
        if ch:
          extend(ch)

  def _scan_expr_all(e: Expr) -> None:
    et = type(e)
    if et is const_t or et is null_t:
      return
    if et is var_t:
      if type(e.type) is buf_t:
        add_r(e.uid)  # type: ignore[union-attr]
      return
    stack = [e]
    pop = stack.pop
    extend = stack.extend
    append = stack.append
    while stack:
      cur = pop()
      ct = type(cur)
      if ct is load_t:
        add_r(cur.buf.uid)  # type: ignore[union-attr]
        append(cur.index)  # type: ignore[union-attr]
      elif ct is var_t:
        if type(cur.type) is buf_t:
          add_r(cur.uid)  # type: ignore[union-attr]
      elif ct is prim_t or ct is rt_t:
        extend(cur.args)  # type: ignore[union-attr]
      elif ct is cast_t:
        append(cur.arg)  # type: ignore[union-attr]
      elif ct is not const_t and ct is not null_t:
        ch = ir.children(cur)
        if ch:
          extend(ch)

  for s in ir.walk_stmts(stmts):
    st = type(s)
    if st is store_t:
      add_w(s.buf.uid)  # type: ignore[union-attr]
      _scan_expr_loads(s.index)  # type: ignore[union-attr]
      _scan_expr_loads(s.value)  # type: ignore[union-attr]
    elif st is scatter_t:
      for u in s.updates:  # type: ignore[union-attr]
        add_w(u.buf.uid)
        if implicit_scatter_reads and u.op != "assign":
          add_r(u.buf.uid)
        if u.fold is not None:
          # walk_stmts visits the combiner statements but not their yields.
          for fold_field in (u.fold, *u.fold.carries):
            _scan_expr_all(fold_field.value)
            _scan_expr_all(fold_field.combined)
            if fold_field.init is not None:
              _scan_expr_all(fold_field.init)
        _scan_expr_all(u.value)
        if u.target is not None:
          _scan_expr_all(u.target)
      for d in s.shape:  # type: ignore[union-attr]
        _scan_expr_all(d)
      _scan_expr_all(s.dest_size)  # type: ignore[union-attr]
      _scan_expr_all(s.target)  # type: ignore[union-attr]
      if s.where is not None:  # type: ignore[union-attr]
        _scan_expr_all(s.where)  # type: ignore[union-attr]
    elif st is expand_t:
      add_w(s.offsets.uid)  # type: ignore[union-attr]
      _scan_expr_all(s.n)  # type: ignore[union-attr]
      _scan_expr_all(s.count)  # type: ignore[union-attr]
      for buf, val in s.values:  # type: ignore[union-attr]
        add_w(buf.uid)
        _scan_expr_all(val)
    elif st is callsub_t:
      for v in s.outs:  # type: ignore[union-attr]
        if type(v.type) is buf_t:
          add_w(v.uid)
      for a in s.args:  # type: ignore[union-attr]
        for x in ir.walk_expr(a):
          if type(x) is var_t and type(x.type) is buf_t:
            add_r(x.uid)  # type: ignore[union-attr]
            add_w(x.uid)  # type: ignore[union-attr]
    else:
      for e in ir.stmt_exprs(s):
        _scan_expr_all(e)
  return reads, writes


@dataclass
class BufferInfo:
  """Single-pass summary of buffer allocations, possible alias roots, escapes, stores, and reads."""

  local_allocs: set[int] = field(default_factory=set)
  root_alloc: dict[int, int] = field(default_factory=dict)
  possible_roots: dict[int, frozenset[int]] = field(default_factory=dict)
  same_point_disjoint: frozenset[tuple[int, int]] = field(default_factory=frozenset)
  readonly_params: set[int] = field(default_factory=set)
  disjoint_params: set[int] = field(default_factory=set)
  escapes: set[int] = field(default_factory=set)
  store_counts: dict[int, int] = field(default_factory=dict)
  readers: dict[int, int] = field(default_factory=dict)
  _alias_roots: dict[int, frozenset[int]] = field(default_factory=dict, repr=False, compare=False)
  _local_or_disjoint: set[int] = field(default_factory=set, repr=False, compare=False)

  def __post_init__(self) -> None:
    if self.possible_roots and not self._alias_roots:
      self._alias_roots = {u: rs for u, rs in self.possible_roots.items() if rs != frozenset({u})}
    elif self.root_alloc and not self._alias_roots:
      self._alias_roots = {u: frozenset({r}) for u, r in self.root_alloc.items() if r != u}
      if not self.possible_roots:
        self.possible_roots = {u: frozenset({r}) for u, r in self.root_alloc.items()}
    if not self._local_or_disjoint and (self.local_allocs or self.disjoint_params):
      self._local_or_disjoint = self.local_allocs | self.disjoint_params

  def roots_of(self, uid: int) -> frozenset[int]:
    """Return the set of all possible underlying root buffer UIDs for `uid`."""
    return self._alias_roots.get(uid) or frozenset({uid})

  @classmethod
  def analyze(cls, fn: ir.Function) -> BufferInfo:
    info = cls(disjoint_params=fn.disjoint_params)
    root_sets: dict[int, set[int]] = {}
    copy_edges: list[tuple[int, int]] = []
    for p in fn.params:
      if isinstance(p, ir.ArrayParam):
        root_sets[p.buf.uid] = {p.buf.uid}
        if not p.writes:
          info.readonly_params.add(p.buf.uid)
      elif isinstance(p.type, ir.BufType):
        root_sets[p.uid] = {p.uid}

    readers = info.readers
    _var_t = Var
    _const_t = Const
    _null_t = ir.Null
    _prim_t = Prim
    _load_t = Load
    _cast_t = ir.Cast
    _rtcall_t = ir.RtCall
    stack: list[Expr] = []
    pop = stack.pop
    append = stack.append
    extend = stack.extend

    def note_expr(e) -> None:
      t = type(e)
      if t is _var_t:
        u = e.uid
        readers[u] = readers.get(u, 0) + 1
        return
      if t is _const_t or t is _null_t:
        return
      if t is tuple or t is list:
        for item in e:
          note_expr(item)
        return
      if t is _prim_t or t is _rtcall_t:
        extend(e.args)
      elif t is _load_t:
        append(e.buf)
        append(e.index)
      elif t is _cast_t:
        append(e.arg)
      elif isinstance(e, Expr):
        append(e)
      else:
        return
      while stack:
        cur = pop()
        ct = type(cur)
        if ct is _var_t:
          u = cur.uid
          readers[u] = readers.get(u, 0) + 1
        elif ct is _const_t or ct is _null_t:
          continue
        elif ct is _prim_t or ct is _rtcall_t:
          extend(cur.args)
        elif ct is _load_t:
          append(cur.buf)
          append(cur.index)
        elif ct is _cast_t:
          append(cur.arg)
        else:
          ch = ir.children(cur)
          if ch:
            extend(ch)

    def _collect_buf_srcs(e: Expr, out_srcs: list[int]) -> bool:
      """Extract all Var buffer sources flowing into `e`; return False if opaque."""
      if isinstance(e, Var):
        out_srcs.append(e.uid)
        return True
      if isinstance(e, ir.Null):
        return True
      if isinstance(e, Prim) and e.op == "select" and len(e.args) == 3:
        return _collect_buf_srcs(e.args[1], out_srcs) and _collect_buf_srcs(e.args[2], out_srcs)
      return False

    for s in ir.walk_stmts(fn.body):
      if isinstance(s, ir.Alloc):
        info.local_allocs.add(s.var.uid)
        root_sets.setdefault(s.var.uid, set()).add(s.var.uid)
      elif isinstance(s, Assign) and isinstance(s.var.type, ir.BufType):
        srcs: list[int] = []
        if _collect_buf_srcs(s.value, srcs):
          for su in srcs:
            copy_edges.append((s.var.uid, su))
        else:
          root_sets.setdefault(s.var.uid, set()).add(s.var.uid)
      elif isinstance(s, ir.Store):
        info.store_counts[s.buf.uid] = info.store_counts.get(s.buf.uid, 0) + 1
        note_expr(s.index)
        note_expr(s.value)
        continue
      elif isinstance(s, ir.IndexScatter):
        for u in s.updates:
          info.store_counts[u.buf.uid] = info.store_counts.get(u.buf.uid, 0) + 1
        for e in (
          *s.shape,
          s.dest_size,
          s.target,
          *(u.value for u in s.updates),
          *(u.target for u in s.updates if u.target is not None),
          *(() if s.where is None else (s.where,)),
        ):
          note_expr(e)
        continue
      elif isinstance(s, ir.IndexExpand):
        info.local_allocs.add(s.offsets.uid)
        root_sets.setdefault(s.offsets.uid, set()).add(s.offsets.uid)
        info.store_counts[s.offsets.uid] = info.store_counts.get(s.offsets.uid, 0) + 1
        for buf, val in s.values:
          info.local_allocs.add(buf.uid)
          root_sets.setdefault(buf.uid, set()).add(buf.uid)
          info.store_counts[buf.uid] = info.store_counts.get(buf.uid, 0) + 1
          note_expr(val)
        note_expr(s.n)
        note_expr(s.count)
        continue
      elif isinstance(s, ir.Incref) and isinstance(s.buf, Var):
        info.escapes.add(s.buf.uid)
      elif isinstance(s, ir.CallSub):
        subfns = getattr(fn, "subfunctions", ())
        summary = getattr(subfns[s.sub_idx], "_outline_summary", None) if 0 <= s.sub_idx < len(subfns) else None
        for out_i, v in enumerate(s.outs):
          if isinstance(v.type, ir.BufType):
            if summary is not None and out_i in summary.passthru_outs:
              src_arg = s.args[summary.passthru_outs[out_i]]
              if isinstance(src_arg, Var):
                copy_edges.append((v.uid, src_arg.uid))
              info.escapes.add(v.uid)
            else:
              info.local_allocs.add(v.uid)
              root_sets.setdefault(v.uid, set()).add(v.uid)
              info.store_counts[v.uid] = info.store_counts.get(v.uid, 0) + 1
              if summary is None:
                info.escapes.add(v.uid)
        for arg_i, a in enumerate(s.args):
          if isinstance(a, Var) and isinstance(a.type, ir.BufType):
            if summary is None or arg_i in summary.written_param_indices:
              info.store_counts[a.uid] = info.store_counts.get(a.uid, 0) + 1
              info.escapes.add(a.uid)
            elif arg_i in summary.escaped_param_indices:
              info.escapes.add(a.uid)
        note_expr(s.args)
        continue
      note_expr(ir.stmt_exprs(s))

    # Propagate sets of possible allocation/parameter roots through buffer copies across
    # branches and loop backedges to a fixed point.
    if copy_edges:
      copy_dsts = {d for d, _ in copy_edges}
      changed = True
      while changed:
        changed = False
        for dst_u, src_u in copy_edges:
          src_set = root_sets.get(src_u)
          if not src_set:
            if src_u in copy_dsts:
              continue
            src_set = {src_u}
          dst_set = root_sets.setdefault(dst_u, set())
          before_n = len(dst_set)
          dst_set.update(src_set)
          if len(dst_set) != before_n:
            changed = True
      for d in copy_dsts:
        if not root_sets.get(d):
          root_sets[d] = {d}

    for u, rset in root_sets.items():
      if not rset:
        continue
      fs = frozenset(rset)
      info.possible_roots[u] = fs
      if len(fs) == 1:
        r_only = next(iter(fs))
        info.root_alloc[u] = r_only
        if r_only != u:
          info._alias_roots[u] = fs
      else:
        info._alias_roots[u] = fs

    for r in fn.results:
      if isinstance(r, Expr):
        note_expr(r)
        if isinstance(r, Var) and isinstance(r.type, ir.BufType):
          info.escapes.add(r.uid)
      else:
        for name in getattr(type(r), "__dataclass_fields__", ()):
          val = getattr(r, name)
          note_expr(val)
        if isinstance(r, ir.ArrayResult) and isinstance(r.buf, Var):
          info.escapes.add(r.buf.uid)
    info._local_or_disjoint = info.local_allocs | info.disjoint_params if info.disjoint_params else info.local_allocs
    info.same_point_disjoint = cls._detect_ping_pong_disjoint_pairs(fn, info)
    return info

  @staticmethod
  def _detect_ping_pong_disjoint_pairs(fn: ir.Function, info: BufferInfo) -> frozenset[tuple[int, int]]:
    """Detect pairs of buffer variables `(a, b)` initialized to disjoint fresh local
    allocations outside a loop and updated exclusively by a simultaneous swap at the
    tail of the loop body (e.g. `u, nxt = nxt, u` in Jacobi/stencil loops).

    By induction on iteration count, `a` and `b` never refer to the same allocation
    at any single program point inside the loop body (`same_point=True`), even though
    they share possible roots across different iterations (`same_point=False`)."""
    pairs: set[tuple[int, int]] = set()
    # Map top-level (outside loops) single-assignment buffer roots: uid -> root_uid (must be local_alloc)
    outer_defs: dict[int, list[int]] = {}
    loop_stmts: list[ir.Stmt] = []
    for s in fn.body:
      if isinstance(s, ir.Alloc):
        outer_defs.setdefault(s.var.uid, []).append(s.var.uid)
      elif isinstance(s, Assign) and isinstance(s.var.type, ir.BufType) and isinstance(s.value, Var):
        outer_defs.setdefault(s.var.uid, []).append(s.value.uid)
      elif isinstance(s, (ir.ForRange, ir.While)):
        loop_stmts.append(s)

    def _outer_unique_local_root(uid: int) -> int | None:
      seen: set[int] = set()
      cur = uid
      while cur not in seen:
        seen.add(cur)
        defs_u = outer_defs.get(cur)
        if not defs_u or len(defs_u) != 1:
          return cur if cur in info.local_allocs else None
        nxt = defs_u[0]
        if nxt == cur:
          return cur if cur in info.local_allocs else None
        cur = nxt
      return None

    # Count all buffer assignments across the function to ensure (a, b) aren't mutated outside the swap
    all_buf_assigns: dict[int, int] = {}
    for s in ir.walk_stmts(fn.body):
      if isinstance(s, Assign) and isinstance(s.var.type, ir.BufType):
        all_buf_assigns[s.var.uid] = all_buf_assigns.get(s.var.uid, 0) + 1

    for lp in loop_stmts:
      body = lp.body
      # Collect all buffer assignments inside the loop (must be top-level straight-line only, none in If/nested loops)
      nested_buf_assigns: set[int] = set()
      for st in body:
        for b in ir.sub_blocks(st):
          for sub in ir.walk_stmts(b):
            if isinstance(sub, Assign) and isinstance(sub.var.type, ir.BufType):
              nested_buf_assigns.add(sub.var.uid)
      top_buf_assigns: list[tuple[int, int, int]] = []  # (stmt_idx, dst_uid, src_uid)
      for idx_s, st in enumerate(body):
        if isinstance(st, Assign) and isinstance(st.var.type, ir.BufType):
          if isinstance(st.value, Var):
            top_buf_assigns.append((idx_s, st.var.uid, st.value.uid))
          else:
            nested_buf_assigns.add(st.var.uid)
      # Simulate straight-line symbolic buffer state from the first assignment to any swapped var
      # to recognize both 3-assign swaps (t=a; a=b; b=t) and 4-assign snapshot swaps (s1=a; s2=b; b=s1; a=s2).
      assign_counts_in_loop: dict[int, int] = {}
      for _, d, _ in top_buf_assigns:
        assign_counts_in_loop[d] = assign_counts_in_loop.get(d, 0) + 1
      # Symbolic state: cur_val[uid] = initial uid flowing into uid at end of loop body
      cur_val: dict[int, int] = {}
      first_write_idx: dict[int, int] = {}
      for idx_s, d, src in top_buf_assigns:
        if d in nested_buf_assigns:
          continue
        first_write_idx.setdefault(d, idx_s)
        cur_val[d] = cur_val.get(src, src)
      # Find 2-cycles: cur_val[a] == b and cur_val[b] == a
      for a, dst_of_a in cur_val.items():
        b = dst_of_a
        if a >= b or cur_val.get(b) != a:
          continue
        if a in nested_buf_assigns or b in nested_buf_assigns:
          continue
        if assign_counts_in_loop.get(a, 0) != 1 or assign_counts_in_loop.get(b, 0) != 1:
          continue
        # Ensure neither a nor b is read or written AFTER the swap starts in the loop body
        swap_start = min(first_write_idx[a], first_write_idx[b])
        if any(
          isinstance(st_after, (ir.Store, ir.IndexMap, ir.IndexReduce, ir.IndexScatter, ir.ForRange, ir.While, ir.If))
          for st_after in body[swap_start:]
        ):
          continue
        # Ensure outside the loop, a and b are initialized at most once each to disjoint local Allocs
        if all_buf_assigns.get(a, 0) > 2 or all_buf_assigns.get(b, 0) > 2:
          continue
        ra = _outer_unique_local_root(a)
        rb = _outer_unique_local_root(b)
        if ra is not None and rb is not None and ra != rb:
          pairs.add((a, b))
    return frozenset(pairs)

  def _pair_may_alias(self, u: int, v: int, *, same_point: bool) -> bool:
    if u == v:
      return True
    if same_point and self.same_point_disjoint:
      key = (u, v) if u < v else (v, u)
      if key in self.same_point_disjoint:
        return False
    alias_roots = self._alias_roots
    r1 = alias_roots.get(u, frozenset({u}))
    r2 = alias_roots.get(v, frozenset({v}))
    if not r1.isdisjoint(r2):
      return True
    local_allocs = self.local_allocs
    if r1 <= local_allocs or r2 <= local_allocs:
      return False
    if not self.disjoint_params:
      return True
    local_or_disjoint = self._local_or_disjoint
    return not (r1 <= local_or_disjoint and r2 <= local_or_disjoint)

  def may_alias(self, first: set[int], second: set[int], *, same_point: bool = True) -> bool:
    """True if any buffer in `first` could alias a buffer in `second`.

    Distinct local `Alloc` roots never alias each other or any external
    parameter; branch/loop-merged aliases carry their full set of possible roots;
    non-local parameters conservatively may alias each other. When `same_point=True`
    (default), ping-pong loop-swapped pairs initialized to disjoint local allocations
    are proven disjoint at any single program point; set `same_point=False` for
    cross-iteration queries (such as hoisting a load out of an enclosing loop)."""
    if not first or not second:
      return False
    if not first.isdisjoint(second):
      return True
    alias_roots = self._alias_roots
    local_allocs = self.local_allocs
    if not alias_roots or (first.isdisjoint(alias_roots) and second.isdisjoint(alias_roots)):
      if len(first) <= len(second):
        if first <= local_allocs or second <= local_allocs:
          return False
      elif second <= local_allocs or first <= local_allocs:
        return False
      if not self.disjoint_params:
        return True
      local_or_disjoint = self._local_or_disjoint
      return not (first <= local_or_disjoint and second <= local_or_disjoint)
    if same_point and self.same_point_disjoint:
      return any(self._pair_may_alias(u, v, same_point=True) for u in first for v in second)
    r1 = first if first.isdisjoint(alias_roots) else {r for u in first for r in alias_roots.get(u, (u,))}
    r2 = second if second.isdisjoint(alias_roots) else {r for u in second for r in alias_roots.get(u, (u,))}
    if not r1.isdisjoint(r2):
      return True
    if r1 <= local_allocs or r2 <= local_allocs:
      return False
    if not self.disjoint_params:
      return True
    local_or_disjoint = self._local_or_disjoint
    return not (r1 <= local_or_disjoint and r2 <= local_or_disjoint)


# ---------------------------------------------------------------------------
# Lightweight middle-end cost model
# ---------------------------------------------------------------------------


def expr_cost(e: Expr) -> int:
  """Approximate scalar compute cost of `e` (used for multi-consumer fusion)."""
  cost = 0
  for x in ir.walk_expr(e):
    if isinstance(x, Load):
      cost += 2
    elif isinstance(x, Prim):
      cost += 12 if x.op in _EXPENSIVE_PRIMS else 1
    elif isinstance(x, ir.RtCall):
      cost += 12
  return cost


def op_cost(stmts: list[ir.Stmt]) -> int:
  """Approximate cost of a straight-line operator body; loops/operators return `LOOP_COST`."""
  total = 0
  for s in stmts:
    if isinstance(s, (ir.Comment, ir.ReleaseScope)):
      continue
    if isinstance(s, Assign):
      total += expr_cost(s.value)
    elif isinstance(s, ir.Store):
      total += expr_cost(s.index) + expr_cost(s.value)
    elif isinstance(s, ir.Check):
      total += expr_cost(s.cond)
    else:
      return LOOP_COST
  return total


# ---------------------------------------------------------------------------
# Law 5: Affine Tile-Interval Bounds & Predicate Propagation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TileInterval:
  """Closed integer interval `[lo, hi]` over symbolic IR expressions."""

  lo: Expr
  hi: Expr


def _bool_and(a: Expr, b: Expr) -> Expr:
  from ..ndtypes import Bool

  if isinstance(a, Const) and not a.value:
    return Const(False, Bool)
  if isinstance(b, Const) and not b.value:
    return Const(False, Bool)
  if isinstance(a, Const) and a.value:
    return b
  if isinstance(b, Const) and b.value:
    return a
  return ops.prim("and", (a, b), Bool)


def _bool_or(a: Expr, b: Expr) -> Expr:
  from ..ndtypes import Bool

  if isinstance(a, Const) and a.value:
    return Const(True, Bool)
  if isinstance(b, Const) and b.value:
    return Const(True, Bool)
  if isinstance(a, Const) and not a.value:
    return b
  if isinstance(b, Const) and not b.value:
    return a
  return ops.prim("or", (a, b), Bool)


def _simplify_cmp(op: str, lhs: Expr, rhs: Expr, facts: IndexFacts) -> Expr:
  from ..ndtypes import Bool

  diff = facts.affine(lhs).add(facts.affine(rhs), -1).is_const()
  if diff is not None:
    if op == "le":
      return Const(diff <= 0, Bool)
    if op == "lt":
      return Const(diff < 0, Bool)
    if op == "ge":
      return Const(diff >= 0, Bool)
    if op == "gt":
      return Const(diff > 0, Bool)
    if op == "eq":
      return Const(diff == 0, Bool)
    if op == "ne":
      return Const(diff != 0, Bool)
  return ops.cmp(op, lhs, rhs)


def eval_interval(
  e: Expr,
  var_intervals: dict[int, TileInterval],
  facts: IndexFacts,
  budget: int = 24,
) -> TileInterval | None:
  """Compute a sound symbolic closed interval `[lo, hi]` for integer `e`
  given tile intervals for index variables (e.g. `i in [i0, i0 + BM - 1]`)."""
  if budget <= 0:
    return None
  if isinstance(e, Const) and not isinstance(e.value, bool) and isinstance(e.value, int):
    return TileInterval(e, e)
  if isinstance(e, Var):
    iv = var_intervals.get(e.uid)
    if iv is not None:
      return iv
    d = facts.defs.get(e.uid)
    if d is not None:
      return eval_interval(d, var_intervals, facts, budget - 1)
    return TileInterval(e, e)
  if isinstance(e, ir.Cast) and is_lossless_int_cast(e.arg.type, e.type):
    return eval_interval(e.arg, var_intervals, facts, budget - 1)
  if isinstance(e, Prim):
    if e.op == "neg" and len(e.args) == 1:
      iv = eval_interval(e.args[0], var_intervals, facts, budget - 1)
      return None if iv is None else TileInterval(ops.isub(ops.ZERO, iv.hi), ops.isub(ops.ZERO, iv.lo))
    if e.op == "add" and len(e.args) == 2:
      a = eval_interval(e.args[0], var_intervals, facts, budget - 1)
      b = eval_interval(e.args[1], var_intervals, facts, budget - 1)
      if a is None or b is None:
        return None
      return TileInterval(facts.resolve(ops.iadd(a.lo, b.lo)), facts.resolve(ops.iadd(a.hi, b.hi)))
    if e.op == "sub" and len(e.args) == 2:
      a = eval_interval(e.args[0], var_intervals, facts, budget - 1)
      b = eval_interval(e.args[1], var_intervals, facts, budget - 1)
      if a is None or b is None:
        return None
      return TileInterval(facts.resolve(ops.isub(a.lo, b.hi)), facts.resolve(ops.isub(a.hi, b.lo)))
    if e.op == "mul" and len(e.args) == 2:
      a = eval_interval(e.args[0], var_intervals, facts, budget - 1)
      b = eval_interval(e.args[1], var_intervals, facts, budget - 1)
      if a is None or b is None:
        return None
      ca = facts.affine(e.args[0]).is_const()
      cb = facts.affine(e.args[1]).is_const()
      if ca is not None:
        c = Const(ca, ops.I)
        if ca >= 0:
          return TileInterval(facts.resolve(ops.imul(c, b.lo)), facts.resolve(ops.imul(c, b.hi)))
        return TileInterval(facts.resolve(ops.imul(c, b.hi)), facts.resolve(ops.imul(c, b.lo)))
      if cb is not None:
        c = Const(cb, ops.I)
        if cb >= 0:
          return TileInterval(facts.resolve(ops.imul(a.lo, c)), facts.resolve(ops.imul(a.hi, c)))
        return TileInterval(facts.resolve(ops.imul(a.hi, c)), facts.resolve(ops.imul(a.lo, c)))
      return None
    if e.op == "min" and len(e.args) == 2:
      a = eval_interval(e.args[0], var_intervals, facts, budget - 1)
      b = eval_interval(e.args[1], var_intervals, facts, budget - 1)
      if a is None or b is None:
        return None
      return TileInterval(ops.imin(a.lo, b.lo), ops.imin(a.hi, b.hi))
    if e.op == "max" and len(e.args) == 2:
      a = eval_interval(e.args[0], var_intervals, facts, budget - 1)
      b = eval_interval(e.args[1], var_intervals, facts, budget - 1)
      if a is None or b is None:
        return None
      return TileInterval(ops.imax(a.lo, b.lo), ops.imax(a.hi, b.hi))
  return None


def tile_predicate_guards(
  cond: Expr,
  var_intervals: dict[int, TileInterval],
  facts: IndexFacts,
  budget: int = 24,
) -> tuple[Expr, Expr]:
  """Derive symbolic tile-level guards `(always_false, always_true)` for
  boolean predicate `cond` over tile intervals `var_intervals` (Law 5).

  * If `always_false` evaluates to True for a tile `(i0, j0)`, every point
    in the tile fails `cond` -> skip the entire tile.
  * If `always_true` evaluates to True for a tile `(i0, j0)`, every point
    in the tile satisfies `cond` -> elide per-element masking inside the tile.
  """
  from ..ndtypes import Bool

  false_c = Const(False, Bool)
  true_c = Const(True, Bool)
  if budget <= 0:
    return (false_c, false_c)
  if isinstance(cond, Const):
    return (false_c, true_c) if cond.value else (true_c, false_c)
  if isinstance(cond, Var):
    d = facts.defs.get(cond.uid)
    if d is not None:
      return tile_predicate_guards(d, var_intervals, facts, budget - 1)
    return (false_c, false_c)
  if isinstance(cond, ir.Cast) and cond.type is Bool:
    return tile_predicate_guards(cond.arg, var_intervals, facts, budget - 1)
  if not isinstance(cond, Prim):
    return (false_c, false_c)

  op = cond.op
  if op == "not" and len(cond.args) == 1:
    af, at = tile_predicate_guards(cond.args[0], var_intervals, facts, budget - 1)
    return (at, af)
  if op in ("and", "bitand") and len(cond.args) == 2:
    af1, at1 = tile_predicate_guards(cond.args[0], var_intervals, facts, budget - 1)
    af2, at2 = tile_predicate_guards(cond.args[1], var_intervals, facts, budget - 1)
    return (_bool_or(af1, af2), _bool_and(at1, at2))
  if op in ("or", "bitor") and len(cond.args) == 2:
    af1, at1 = tile_predicate_guards(cond.args[0], var_intervals, facts, budget - 1)
    af2, at2 = tile_predicate_guards(cond.args[1], var_intervals, facts, budget - 1)
    return (_bool_and(af1, af2), _bool_or(at1, at2))

  # Rewrite abs(x) <= W / abs(x) < W / abs(x) >= W / abs(x) > W into exact linear clauses
  if op in ("le", "lt", "ge", "gt") and len(cond.args) == 2:
    lhs, rhs = cond.args
    if isinstance(lhs, Prim) and lhs.op == "abs" and len(lhs.args) == 1:
      x = lhs.args[0]
      nx = ops.isub(ops.ZERO, x)
      if op in ("le", "lt"):
        c1 = ops.cmp(op, x, rhs)
        c2 = ops.cmp(op, nx, rhs)
        return tile_predicate_guards(ops.prim("and", (c1, c2), Bool), var_intervals, facts, budget - 1)
      c1 = ops.cmp(op, x, rhs)
      c2 = ops.cmp(op, nx, rhs)
      return tile_predicate_guards(ops.prim("or", (c1, c2), Bool), var_intervals, facts, budget - 1)
    if isinstance(rhs, Prim) and rhs.op == "abs" and len(rhs.args) == 1:
      flip = {"le": "ge", "lt": "gt", "ge": "le", "gt": "lt"}[op]
      return tile_predicate_guards(ops.cmp(flip, rhs, lhs), var_intervals, facts, budget - 1)

  if op in ("le", "lt", "ge", "gt", "eq", "ne") and len(cond.args) == 2:
    lhs, rhs = cond.args
    a = eval_interval(lhs, var_intervals, facts, budget - 1)
    b = eval_interval(rhs, var_intervals, facts, budget - 1)
    if a is None or b is None:
      return (false_c, false_c)
    if op == "le":
      return (_simplify_cmp("gt", a.lo, b.hi, facts), _simplify_cmp("le", a.hi, b.lo, facts))
    if op == "lt":
      return (_simplify_cmp("ge", a.lo, b.hi, facts), _simplify_cmp("lt", a.hi, b.lo, facts))
    if op == "ge":
      return (_simplify_cmp("lt", a.hi, b.lo, facts), _simplify_cmp("ge", a.lo, b.hi, facts))
    if op == "gt":
      return (_simplify_cmp("le", a.hi, b.lo, facts), _simplify_cmp("gt", a.lo, b.hi, facts))
    if op == "eq":
      af = _bool_or(_simplify_cmp("lt", a.hi, b.lo, facts), _simplify_cmp("lt", b.hi, a.lo, facts))
      at = _bool_and(
        _bool_and(_simplify_cmp("eq", a.lo, a.hi, facts), _simplify_cmp("eq", b.lo, b.hi, facts)),
        _simplify_cmp("eq", a.lo, b.lo, facts),
      )
      return (af, at)
    if op == "ne":
      at = _bool_or(_simplify_cmp("lt", a.hi, b.lo, facts), _simplify_cmp("lt", b.hi, a.lo, facts))
      af = _bool_and(
        _bool_and(_simplify_cmp("eq", a.lo, a.hi, facts), _simplify_cmp("eq", b.lo, b.hi, facts)),
        _simplify_cmp("eq", a.lo, b.lo, facts),
      )
      return (af, at)
  return (false_c, false_c)


__all__ = [
  "CHEAP_FUSE_COST",
  "LOOP_COST",
  "AffineExpr",
  "BufferInfo",
  "IndexFacts",
  "TileInterval",
  "buffer_accesses",
  "eval_interval",
  "expr_cost",
  "is_pure_expr",
  "op_cost",
  "tile_predicate_guards",
]
