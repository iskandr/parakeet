"""Tiling and reduction interchange for map-of-reduction operators.

*reduction interchange* (`PermuteReductions`)::

    map i.., j over (.., m):
      reduce k.. over (K..):
        fold(op, x[.., k, j])        # unit stride in j, strided in k

When the inner reduction walks memory with a large stride while the map's last
index `j` has unit stride (`np.sum(X, axis=0)`, `np.mean(X, axis=0)`),
interchanging the loops over L1-sized tiles of `j` turns every load and
accumulator update into a contiguous SIMD loop.

*tiling and jamming* (`TiledMap`)::

    map i.., j over (.., m):          # any rank >= 2
      straight-line code
      reduce k.. over (K..):          # one reduction, of any rank,
        fold(...), fold(...)          #   with any number of folds
      straight-line code              # the "epilogue": sqrt, tanh, a store, ...

Evaluated row by row, every row of the result sweeps over all of the `j`
operand, which stops fitting in cache long before the arrays are large.
Cutting `j` into cache-sized tiles and jamming a 2x4 block of reductions
into one multi-fold `IndexReduce` keeps the `j` tile in cache and reuses
every loaded value.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from ..ndtypes import Bool, BufType, ScalarType
from ..syntax import ir, ops
from ..syntax.clone import Cloner, defined
from ..syntax.ir import (
  Alloc,
  Assign,
  Const,
  Expr,
  ForRange,
  If,
  IndexMap,
  IndexReduce,
  IndexScatter,
  IndexTile,
  Load,
  Prim,
  ReleaseScope,
  RtCall,
  Scope,
  Stmt,
  Store,
  Var,
)
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, idiv, imax, imin, imul, iprod, isub
from .algebraic_properties import (
  CoupledGroupLaw,
  analyze_combiner_ir,
  analyze_fold_properties,
  infer_fold_sign_fields,
  is_associative_fold,
  is_associative_primitive,
  is_commutative_fold,
  lookup_primitive_axiom,
)
from .analysis import BufferInfo, IndexFacts, buffer_accesses, is_pure_expr
from .contraction_layout import match_matrix_unit_plan
from .lowering import Loops, identity, outer_expr, pure_defs, row_major_index

UNROLL_I = 2
UNROLL_J = 4
ROW_TILE = 32  # cache-tile row strip height for multi-core rectangular tiling
MIN_STATIC_SIZE = 256  # maps known to be smaller than this are not worth tiling
INTERCHANGE_TILE = 256  # L1-sized strip of contiguous output columns (256 * 8B = 2 KiB)
GPU_REDUCE_SCALAR_TYPES = frozenset({"float32", "float64", "int32", "uint32", "int64", "uint64", "bool"})
MAX_MONOID_STATE_REGS = 8

STRAIGHT = (ir.Assign, ir.Store, ir.Check, ir.Comment)


@dataclass(frozen=True)
class FoldMonoidInfo:
  """Algebraic summary for a single `Fold` (plus its `Carry` tuple)."""

  associative: bool
  commutative: bool
  primitive_op: str | None = None
  is_witnessed_arg: bool = False  # canonical leftmost-wins, first-NaN-wins argmin/argmax with monotonic index carry
  witnessed_arg_op: str | None = None  # "argmin" | "argmax" when is_witnessed_arg is True
  has_safe_identity: bool = False  # exact identity safe to initialize without has_val guard
  n_state_regs: int = 1
  laws: tuple[CoupledGroupLaw, ...] = ()


def _match_canonical_witnessed_arg_combine(f: ir.Fold) -> str | None:
  """Verify that `f`'s combiner implements exact leftmost-wins, first-NaN-wins `argmin`/`argmax`.

  Rejects non-strict `<=`/`>=` (rightmost-wins), NaN-ignoring float comparators,
  seeded folds, or custom tie-breaking logic so GPU backends never override user semantics.
  """
  if len(f.carries) != 1 or f.init is not None:
    return None
  c = f.carries[0]
  if c.init is not None or c.a.type.kind not in "iu":
    return None
  local_defs: dict[int, Expr] = {}
  for st in f.combine:
    if isinstance(st, ir.Comment):
      continue
    if not isinstance(st, Assign) or st.var.uid in local_defs:
      return None
    local_defs[st.var.uid] = st.value

  def _resolve(e: Expr, depth: int = 16) -> Expr:
    cur = e
    while depth > 0 and isinstance(cur, Var) and cur.uid in local_defs:
      cur = local_defs[cur.uid]
      depth -= 1
    return cur

  def _is_var(e: Expr, target: Var) -> bool:
    r = _resolve(e)
    return isinstance(r, Var) and r.uid == target.uid

  pv = _resolve(f.combined)
  pc = _resolve(c.combined)
  if not (isinstance(pv, ir.Prim) and pv.op == "select" and len(pv.args) == 3):
    return None
  if not (isinstance(pc, ir.Prim) and pc.op == "select" and len(pc.args) == 3):
    return None
  if not (_is_var(pv.args[1], f.b) and _is_var(pv.args[2], f.a)):
    return None
  if not (_is_var(pc.args[1], c.b) and _is_var(pc.args[2], c.a)):
    return None
  cond_v = _resolve(pv.args[0])
  cond_c = _resolve(pc.args[0])
  if not ir.same(cond_v, cond_c):
    return None

  def _match_strict_cmp(e: Expr) -> str | None:
    r = _resolve(e)
    if not (isinstance(r, ir.Prim) and r.op in ("lt", "gt") and len(r.args) == 2):
      return None
    x, y = r.args
    if _is_var(x, f.b) and _is_var(y, f.a):
      return "argmin" if r.op == "lt" else "argmax"
    if _is_var(x, f.a) and _is_var(y, f.b):
      return "argmax" if r.op == "lt" else "argmin"
    return None

  def _is_isnan_of(e: Expr, target: Var) -> bool:
    r = _resolve(e)
    return isinstance(r, ir.Prim) and r.op == "isnan" and len(r.args) == 1 and _is_var(r.args[0], target)

  def _is_not_isnan_of(e: Expr, target: Var) -> bool:
    r = _resolve(e)
    return isinstance(r, ir.Prim) and r.op == "not" and len(r.args) == 1 and _is_isnan_of(r.args[0], target)

  if f.a.type.kind == "f":
    # Exact NumPy first-NaN-wins: ((b < a) | isnan(b)) & !isnan(a)
    if not (isinstance(cond_v, ir.Prim) and cond_v.op == "and" and len(cond_v.args) == 2):
      return None
    lhs, rhs = _resolve(cond_v.args[0]), _resolve(cond_v.args[1])
    if _is_not_isnan_of(rhs, f.a):
      or_e = lhs
    elif _is_not_isnan_of(lhs, f.a):
      or_e = rhs
    else:
      return None
    if not (isinstance(or_e, ir.Prim) and or_e.op == "or" and len(or_e.args) == 2):
      return None
    o0, o1 = _resolve(or_e.args[0]), _resolve(or_e.args[1])
    if _is_isnan_of(o1, f.b):
      return _match_strict_cmp(o0)
    if _is_isnan_of(o0, f.b):
      return _match_strict_cmp(o1)
    return None

  return _match_strict_cmp(cond_v)


def _is_monotonic_index_carry(
  carry_val: Expr,
  red_indices: tuple[Var, ...],
  red_shape: tuple[Expr, ...] | None,
  red_body: list[ir.Stmt] | None,
) -> bool:
  """True when `carry_val` is the strictly increasing source coordinate of the reduction."""
  if not red_indices:
    return False
  defs: dict[int, Expr] = {}
  if red_body:
    counts: dict[int, int] = {}
    for st in ir.walk_stmts(red_body):
      if isinstance(st, Assign):
        counts[st.var.uid] = counts.get(st.var.uid, 0) + 1
        defs[st.var.uid] = st.value
    defs = {uid: val for uid, val in defs.items() if counts.get(uid, 0) == 1}
  cur = carry_val
  for _ in range(16):
    if isinstance(cur, ir.Cast) and cur.type.kind in "iu" and cur.arg.type.kind in "iu":
      cur = cur.arg
      continue
    if isinstance(cur, Var) and cur.uid in defs:
      cur = defs[cur.uid]
      continue
    break
  if len(red_indices) == 1:
    return isinstance(cur, Var) and cur.uid == red_indices[0].uid
  if red_shape is not None and len(red_shape) == len(red_indices):
    flat = red_indices[0]
    for idx_v, dim_e in zip(red_indices[1:], red_shape[1:], strict=True):
      flat = iadd(imul(flat, dim_e), idx_v)
    return ir.same(cur, flat)
  return False


def _combine_is_pure_gpu_scalar(f: ir.Fold) -> bool:
  """True when `f.combine` and output expressions are pure scalar IR safe for GPU registers."""
  for st in ir.walk_stmts(f.combine):
    if not isinstance(st, (Assign, If, ir.Comment)):
      return False
    if isinstance(st, Assign) and isinstance(st.var.type, BufType):
      return False
    for e in ir.stmt_exprs(st):
      for x in ir.walk_expr(e):
        if isinstance(x, (Load, RtCall)):
          return False
  for out_e in (f.combined, *(cy.combined for cy in f.carries)):
    for x in ir.walk_expr(out_e):
      if isinstance(x, (Load, RtCall)):
        return False
  return True


def _has_safe_primitive_identity(op: str | None, elt) -> bool:
  """True when primitive `op` has a finite, NaN-safe identity representable by `identity(op, elt)`."""
  if op is None:
    return False
  ax = lookup_primitive_axiom(op, elt)
  if ax is None or ax.identity is None:
    return False
  val = ax.identity.value
  if isinstance(val, float) and not math.isfinite(val):
    return False
  if "nan-propagation" in ax.identity.caveats:
    return False
  # Order extrema (min/max) on integers use INT_MIN/INT_MAX; keep unseeded empty/NaN guards conservative
  # by requiring non-extrema or matching lowering.identity().
  if op in ("min", "max"):
    return False
  return identity(op, elt) is not None


def analyze_fold_monoid(
  f: ir.Fold,
  *,
  red_indices: tuple[Var, ...] | None = None,
  red_shape: tuple[Expr, ...] | None = None,
  red_body: list[ir.Stmt] | None = None,
) -> FoldMonoidInfo:
  """Infer associativity, commutativity, and register footprint of `f` (including `Carry` states)."""
  state_types = [f.a.type, *(cy.a.type for cy in f.carries)]
  if any(isinstance(t, BufType) for t in state_types):
    return FoldMonoidInfo(associative=False, commutative=False, n_state_regs=len(state_types))
  n_regs = len(state_types)

  # Fast path: single built-in associative primitive with no carries or custom combine block
  if not f.combine and not f.carries and is_associative_primitive(f.op, f.a.type):
    summary = analyze_fold_properties(f, red_body or ())
    return FoldMonoidInfo(
      associative=summary.associative.holds,
      commutative=summary.commutative.holds,
      primitive_op=f.op,
      has_safe_identity=_has_safe_primitive_identity(f.op, f.a.type),
      n_state_regs=1,
      laws=summary.laws,
    )

  if not _combine_is_pure_gpu_scalar(f):
    return FoldMonoidInfo(associative=False, commutative=False, n_state_regs=n_regs)

  # Canonical witnessed extreme (exact leftmost-wins, first-NaN-wins argmin / argmax).
  # Only sets is_witnessed_arg=True when BOTH the combiner semantics AND the carry witness
  # (monotonic source index) are proven; otherwise falls back to exact user f.combine.
  canon_arg_op = _match_canonical_witnessed_arg_combine(f)
  if canon_arg_op is not None:
    is_mono_witness = red_indices is not None and _is_monotonic_index_carry(
      f.carries[0].value, red_indices, red_shape, red_body
    )
    return FoldMonoidInfo(
      associative=True,
      commutative=False,
      primitive_op=None,
      is_witnessed_arg=is_mono_witness,
      witnessed_arg_op=canon_arg_op if is_mono_witness else None,
      has_safe_identity=False,
      n_state_regs=2,
    )

  # General Fold + Carry symbolic proof via algebraic_properties.analyze_combiner_ir
  left_vars = [f.a, *(cy.a for cy in f.carries)]
  right_vars = [f.b, *(cy.b for cy in f.carries)]
  out_exprs = [f.combined, *(cy.combined for cy in f.carries)]
  val_exprs = [f.value, *(cy.value for cy in f.carries)]
  init_exprs = [f.init, *(cy.init for cy in f.carries)]
  pos_f, nn_f = infer_fold_sign_fields(val_exprs, red_body or (), init_exprs)
  laws = analyze_combiner_ir(f.combine, left_vars, right_vars, out_exprs, positive_fields=pos_f, nonneg_fields=nn_f)
  assoc = bool(laws) and all(law.associative for law in laws)
  comm = assoc and all(law.commutative for law in laws)
  prim_op: str | None = None
  has_safe_id = False
  if (
    assoc
    and not f.carries
    and not f.combine
    and len(laws) == 1
    and is_associative_primitive(laws[0].canonical_op, f.a.type)
  ):
    prim_op = laws[0].canonical_op
    has_safe_id = _has_safe_primitive_identity(prim_op, f.a.type)
  return FoldMonoidInfo(
    associative=assoc,
    commutative=comm,
    primitive_op=prim_op,
    has_safe_identity=has_safe_id,
    n_state_regs=n_regs,
    laws=laws,
  )


def _fold_state_types(f: ir.Fold) -> tuple:
  return (f.a.type, *(cy.a.type for cy in f.carries))


def _emit_fold_combine(
  lp: Loops,
  f: ir.Fold,
  info: FoldMonoidInfo,
  acc: Var,
  val: Expr,
  c_accs: list[Var],
  c_vals: list[Expr],
) -> None:
  """Emit one associative combine step `(acc, *c_accs) = combine((acc, *c_accs), (val, *c_vals))`."""
  if info.primitive_op is not None and not f.combine and not f.carries:
    lp.emit(Assign(acc, cast(ops.prim(info.primitive_op, (acc, val), f.a.type), f.a.type)))
    return
  from .lowering import emit_online_lse_1exp_step

  if emit_online_lse_1exp_step(lp, f, acc, val, c_accs, c_vals):
    return
  subst: dict[int, Expr] = {f.a.uid: acc, f.b.uid: lp.tmp(val, "x")}
  for cy, ca, cv in zip(f.carries, c_accs, c_vals, strict=True):
    subst[cy.a.uid] = ca
    subst[cy.b.uid] = lp.tmp(cv, "cx")
  cl = Cloner(subst)
  lp.block.extend(cl.block(f.combine))
  dests = [acc, *c_accs]
  vals = [cast(cl.expr(f.combined), f.a.type), *(cast(cl.expr(cy.combined), cy.a.type) for cy in f.carries)]
  if f.carries:
    saved = [Var("next", v.type) for v in vals]
    lp.block.extend(Assign(tmp, v) for tmp, v in zip(saved, vals, strict=True))
    vals = saved
  lp.block.extend(Assign(dst, v) for dst, v in zip(dests, vals, strict=True))


def _target_supports_warp_reduce(target) -> bool:
  """True when `target` is a GPU target with 32-lane warps / simdgroups."""
  if target is None or not getattr(target, "is_gpu", False):
    return False
  return getattr(target, "vector_width", 0) == 32


def _same_domain(s1: tuple[Expr, ...], s2: tuple[Expr, ...], local_facts: IndexFacts) -> bool:
  """True when two reduction/epilogue shapes cover the same flattened domain."""
  if len(s1) == len(s2) and all(local_facts.same_expr(a, b) for a, b in zip(s1, s2, strict=True)):
    return True
  return local_facts.same_expr(iprod(s1), iprod(s2))


class Shape:
  """What `match` found: the map is `before; reduce; after`."""

  __slots__ = ("after", "before", "extent", "reduce")


def match(s: ir.Stmt, defs: dict[int, Expr], min_rank: int = 2) -> Shape | None:
  """Is `s` a map whose element is one reduction and straight-line code,
  over an index space that does not depend on the element?"""
  if not isinstance(s, IndexMap) or s.ordered or len(s.shape) < min_rank or s.scope.owned:
    return None
  if (
    min_rank >= 2
    and all(isinstance(d, Const) for d in s.shape)
    and math.prod(d.value for d in s.shape) < MIN_STATIC_SIZE
  ):
    return None
  body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  where = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]

  def store_choice(t):
    return isinstance(t, Store) or (
      isinstance(t, If) and len(t.then) == len(t.orelse) == 1 and store_choice(t.then[0]) and store_choice(t.orelse[0])
    )

  if len(where) != 1 or not all(
    isinstance(t, STRAIGHT) or (k > where[0] and store_choice(t)) for k, t in enumerate(body) if k != where[0]
  ):
    return None
  red = body[where[0]]
  if red.where is not None:
    return None
  if any(isinstance(t.var.type, ir.BufType) for t in body if isinstance(t, Assign)):
    return None
  if any(isinstance(t, ir.Store) for t in body[: where[0]]):
    return None
  inner = set(defined(s.body)) | {v.uid for v in s.index}
  extent = [outer_expr(defs, d, inner) for d in red.shape]
  if any(d is None for d in extent):
    return None  # ragged: elements fold different numbers of terms
  m = Shape()
  m.before, m.reduce, m.after, m.extent = body[: where[0]], red, body[where[0] + 1 :], tuple(extent)
  return m


# ---------------------------------------------------------------------------
# reduction interchange (PermuteReductions)
# ---------------------------------------------------------------------------


def linear_stride(e: Expr, v: Var, defs: dict[int, Expr], budget: int = 20) -> Expr | None:
  """Return the affine coefficient of `v` in integer expression `e`, or `None`."""
  facts = IndexFacts(defs)
  for x in ir.walk_expr(e):
    if isinstance(x, Var):
      facts.note_var(x)
  for d in defs.values():
    for x in ir.walk_expr(d):
      if isinstance(x, Var):
        facts.note_var(x)
  facts.note_var(v)
  return facts.stride_of(e, v)


def is_const(e: Expr | None, val: int) -> bool:
  """True if `e` is a constant equal to `val`."""
  return isinstance(e, Const) and e.value == val


def should_interchange(s: IndexMap, m: Shape, defs: dict[int, Expr]) -> bool:
  """True when the reduction is associative+commutative and walks memory
  strided along its own inner index while `s.index[-1]` has unit stride."""
  red = m.reduce
  if red.scope.owned:
    return False
  if isinstance(s.shape[-1], Const) and s.shape[-1].value < 4:
    return False
  if not all(not f.carries and is_commutative_fold(f, red.body) for f in red.folds):
    return False
  if len({f.init is not None for f in red.folds}) != 1:
    return False
  if not all(isinstance(t, (Assign, ir.Comment)) for t in m.before + red.body):
    return False
  inner = set(defined(s.body)) | {v.uid for v in s.index}
  if any(f.init is not None and outer_expr(defs, f.init, inner) is None for f in red.folds):
    return False
  local_defs = dict(defs)
  for t in m.before + red.body:
    if isinstance(t, Assign) and not isinstance(t.var.type, BufType) and t.var.type.kind in "iu":
      local_defs[t.var.uid] = t.value
  map_inner, reduce_inner = s.index[-1], red.index[-1]
  outer_uids = {v.uid for v in s.index[:-1]}
  outer_dep_uids: set[int] = set(outer_uids)
  j_dep_uids: set[int] = {map_inner.uid}
  for t in m.before + red.body:
    if isinstance(t, Assign):
      t_uids = {x.uid for x in ir.walk_expr(t.value) if isinstance(x, Var)}
      if t_uids & outer_dep_uids:
        outer_dep_uids.add(t.var.uid)
      if t_uids & j_dep_uids:
        j_dep_uids.add(t.var.uid)
  # For a 1-D output reduction (no outer map axes), any load invariant to `map_inner`
  # (`map_stride == 0`) is a 1-D broadcast vector that LICM hoists out of the inner
  # `j` SIMD tile, whereas strided `map_stride == 1` loads stream the entire 2-D+ array.
  allow_bcast_red_load = len(s.shape) == 1
  scan_exprs = [*(e for t in ir.walk_stmts(red.body) for e in ir.stmt_exprs(t)), *(f.value for f in red.folds)]
  unit_map_strided_keys: set[tuple[int, str]] = set()
  unit_red_keys: set[tuple[int, str]] = set()
  has_outer_only_load = False
  for e in scan_exprs:
    for x in ir.walk_expr(e):
      if isinstance(x, Load):
        reduce_stride = linear_stride(x.index, reduce_inner, local_defs)
        map_stride = linear_stride(x.index, map_inner, local_defs)
        idx_uids = {u.uid for u in ir.walk_expr(x.index) if isinstance(u, Var)}
        if (idx_uids & outer_dep_uids) and not (idx_uids & j_dep_uids):
          has_outer_only_load = True
        load_key = (x.buf.uid, repr(x.index))
        if is_const(reduce_stride, 1) and not (allow_bcast_red_load and is_const(map_stride, 0)):
          unit_red_keys.add(load_key)
        if is_const(map_stride, 1) and reduce_stride is not None and not is_const(reduce_stride, 0):
          unit_map_strided_keys.add(load_key)
  if not unit_map_strided_keys:
    return False
  if not unit_red_keys:
    return True
  # When a non-contraction reduction has strictly more unit-stride map-axis loads (strided
  # along the reduction axis) than unit-stride reduction loads — e.g. 3-D finite-difference
  # reductions against a transposed 2-D weight table — interchanging vectorizes the dominant
  # DRAM streams while exposing (outer * column-strip) parallelism across all CPU cores.
  return not has_outer_only_load and len(unit_map_strided_keys) > len(unit_red_keys)


def interchanged(
  s: IndexMap, m: Shape, defs: dict[int, Expr], owner: Scope, tile_width_val: int = INTERCHANGE_TILE
) -> list:
  """Swap `m.reduce` outside an L1-cached strip of `s.index[-1]` so the
  innermost loop walks both the input and the tile accumulator with stride 1."""
  out: list = []
  lp = Loops(out, defs, owner)
  red = m.reduce
  folds = red.folds
  seeded = folds[0].init is not None
  lead = tuple(lp.tmp(d, "n") for d in s.shape[:-1])
  ncols = lp.tmp(s.shape[-1], "n_j")
  n_rows = lp.tmp(iprod(lead), "rows") if lead else ONE
  tile_width = Const(tile_width_val, I)
  n_tiles = lp.tmp(idiv(iadd(ncols, tile_width_val - 1), tile_width), "ntiles")
  total = lp.tmp(imul(n_rows, n_tiles), "total")
  acc_stride = lp.tmp(imin(tile_width, ncols), "tstride")
  extent = tuple(lp.tmp(d, "k") for d in m.extent)
  total_k = lp.tmp(iprod(extent), "k_total")

  can_simd_step = not any(isinstance(st, If) for f in folds for st in ir.walk_stmts(f.combine))
  inner_uids = set(defined(s.body)) | {v.uid for v in s.index}
  fold_inits = [outer_expr(defs, f.init, inner_uids) if f.init is not None else None for f in folds]
  before_defs = defined(m.before)
  after_uses = {
    x.uid for st in ir.walk_stmts(m.after) for e in ir.stmt_exprs(st) for x in ir.walk_expr(e) if isinstance(x, Var)
  }

  def _combine_fold(step_lp: Loops, f: ir.Fold, cur: Expr, val: Expr) -> Expr:
    if not f.combine and f.op is not None and is_associative_primitive(f.op, f.a.type):
      return ops.prim(f.op, (cur, val), f.a.type)
    c_cloner = Cloner({f.a.uid: cur, f.b.uid: step_lp.tmp(val, "x")})
    step_lp.block.extend(c_cloner.block(f.combine))
    return c_cloner.expr(f.combined)

  def emit_tile_step(
    step_lp: Loops,
    row_coords: tuple[Expr, ...],
    j0: Expr,
    t: Var,
    k_coords: tuple[Expr, ...],
    base: Expr,
    acc_bufs: list[Var],
    init_only: bool,
  ) -> None:
    """Evaluate the reduction body at `(row_coords, j0 + t, k_coords)` and
    either initialize or fold into `acc_bufs`."""
    j = iadd(j0, t)
    subst = {v.uid: e for v, e in zip(s.index, (*row_coords, j))}
    subst.update({v.uid: e for v, e in zip(red.index, k_coords)})
    cloner = Cloner(subst)
    for v in defined(m.before + red.body).values():
      cloner.var(v)
    step_lp.block.extend(cloner.stmt(st) for st in m.before)
    step_lp.block.extend(cloner.stmt(st) for st in red.body)
    pos = iadd(base, t)
    for f, buf in zip(folds, acc_bufs):
      val = cast(cloner.expr(f.value), f.a.type)
      if init_only:
        step_lp.emit(Store(buf, pos, cast(val, f.a.type.strong)))
      else:
        cur = cast(Load(buf, pos), f.a.type)
        merged = _combine_fold(step_lp, f, cur, val)
        step_lp.emit(Store(buf, pos, cast(merged, f.a.type.strong)))

  def emit_tile(inner: Loops, row_coords: tuple[Expr, ...], j0: Expr, tile_len: Expr, base: Expr, acc_bufs: list[Var]):
    """Compute one `tile_len`-wide strip of columns for `row_coords`."""
    # 1. Initialize tile accumulators
    init_body: list = []
    t_init = Var("t", I)
    if seeded:
      for f, init_e, buf in zip(folds, fold_inits, acc_bufs):
        assert init_e is not None
        init_body.append(Store(buf, iadd(base, t_init), cast(init_e, f.a.type.strong)))
    else:
      emit_tile_step(inner.sub(init_body), row_coords, j0, t_init, (ZERO,) * len(extent), base, acc_bufs, True)
    inner.emit(ForRange(t_init, ZERO, tile_len, ONE, init_body, Scope("loop"), simd=True))

    # 2. Sweep the reduction space, vectorizing across the contiguous tile of j
    def step_k(k_lp: Loops, k_coords: tuple[Expr, ...]) -> None:
      t_step = Var("t", I)
      step_body: list = []
      emit_tile_step(k_lp.sub(step_body), row_coords, j0, t_step, k_coords, base, acc_bufs, False)
      k_lp.emit(ForRange(t_step, ZERO, tile_len, ONE, step_body, Scope("loop"), simd=can_simd_step))

    if seeded:
      k_vars = tuple(Var("k", I) for _ in extent)
      body_k: list = []
      step_k(inner.sub(body_k), k_vars)
      inner.nest(extent, k_vars, body_k, Scope("loop"))
    else:
      k_flat = Var("kf", I)
      body_k = []
      k_lp = inner.sub(body_k)
      k_coords = (k_flat,) if len(extent) == 1 else k_lp.unravel(k_flat, extent)
      step_k(k_lp, k_coords)
      inner.emit(ForRange(k_flat, ONE, total_k, ONE, body_k, Scope("loop")))

    # 3. Epilogue (store / mean division / sqrt / ...)
    t_end = Var("t", I)
    epilogue: list = []
    subst = {v.uid: e for v, e in zip(s.index, (*row_coords, iadd(j0, t_end)))}
    epilogue_cloner = Cloner(subst)
    if before_defs.keys() & after_uses:
      for v in before_defs.values():
        epilogue_cloner.var(v)
      epilogue.extend(epilogue_cloner.stmt(st) for st in m.before)
    for v in defined(m.after).values():
      epilogue_cloner.var(v)
    for f, buf in zip(folds, acc_bufs):
      epilogue.append(Assign(epilogue_cloner.var(f.result), cast(Load(buf, iadd(base, t_end)), f.result.type)))
    epilogue.extend(epilogue_cloner.stmt(st) for st in m.after)
    inner.emit(
      ForRange(
        t_end, ZERO, tile_len, ONE, epilogue, Scope("loop"), simd=not any(isinstance(st, ir.Check) for st in m.after)
      )
    )

  def run_range(inner: Loops, start: Expr, stop: Expr, base: Expr, acc_bufs: list[Var]) -> None:
    def one_tile(body_lp: Loops, flat: Var) -> None:
      if lead:
        row = body_lp.tmp(idiv(flat, n_tiles), "row")
        tile_idx = body_lp.tmp(isub(flat, imul(row, n_tiles)), "ti")
        row_coords = (row,) if len(lead) == 1 else body_lp.unravel(row, lead)
      else:
        tile_idx = flat
        row_coords = ()
      j0 = body_lp.tmp(imul(tile_idx, tile_width), "j0")
      tile_len = body_lp.tmp(imin(tile_width, isub(ncols, j0)), "tlen")
      emit_tile(body_lp, row_coords, j0, tile_len, base, acc_bufs)

    loop(inner, start, stop, one_tile, name="tile")

  def emit_col_parallel(dst_lp: Loops, dst_owner: Scope, nchunks: Var) -> None:
    acc_bufs = []
    for f in folds:
      buf = Var("tile_acc", BufType(f.a.type.strong))
      dst_lp.emit(Alloc(buf, imul(nchunks, acc_stride)))
      dst_owner.owned.append(buf)
      acc_bufs.append(buf)
    dst_lp.parallel(
      total,
      lambda inner, chunk, start, stop: run_range(
        inner, start, stop, inner.tmp(imul(chunk, acc_stride), "base"), acc_bufs
      ),
      kind="reduce",
      nchunks=nchunks,
      loc=s.loc,
      heavy=True,
      work=imul(acc_stride, total_k),
    )
    for buf in acc_bufs:
      dst_lp.emit(ir.Release(buf))

  def emit_row_split_parallel(dst_lp: Loops, dst_owner: Scope, nchunks_k: Var) -> None:
    """Split the reduction domain across all cores into per-partition L1-tiled
    column accumulators, then merge partitions using the exact fold combiner."""
    padded = dst_lp.tmp(imul(idiv(iadd(ncols, Const(15, I)), Const(16, I)), Const(16, I)), "pstride")
    part_bufs = []
    for f in folds:
      pbuf = Var("part_acc", BufType(f.a.type.strong))
      dst_lp.emit(Alloc(pbuf, imul(nchunks_k, padded)))
      dst_owner.owned.append(pbuf)
      part_bufs.append(pbuf)

    def run_k_chunk(inner: Loops, chunk: Var, k_start: Var, k_stop: Var) -> None:
      p_base = inner.tmp(imul(chunk, padded), "pbase")

      def one_strip(strip_lp: Loops, tile_idx: Var) -> None:
        j0 = strip_lp.tmp(imul(tile_idx, tile_width), "j0")
        tile_len = strip_lp.tmp(imin(tile_width, isub(ncols, j0)), "tlen")
        t_base = strip_lp.tmp(iadd(p_base, j0), "tbase")
        init_body: list = []
        t_init = Var("t", I)
        # Always seed each non-empty partition from its first element `k_start` so
        # non-identity user `init` values (e.g. `initial=10.0`) are applied once
        # during the final merge rather than once per partition.
        k0_coords = (k_start,) if len(extent) == 1 else strip_lp.unravel(k_start, extent)
        emit_tile_step(strip_lp.sub(init_body), (), j0, t_init, k0_coords, t_base, part_bufs, True)
        strip_lp.emit(ForRange(t_init, ZERO, tile_len, ONE, init_body, Scope("loop"), simd=True))

        k_flat = Var("kf", I)
        k_body: list = []
        k_lp = strip_lp.sub(k_body)
        k_coords = (k_flat,) if len(extent) == 1 else k_lp.unravel(k_flat, extent)
        t_step = Var("t", I)
        step_body: list = []
        emit_tile_step(k_lp.sub(step_body), (), j0, t_step, k_coords, t_base, part_bufs, False)
        k_lp.emit(ForRange(t_step, ZERO, tile_len, ONE, step_body, Scope("loop"), simd=can_simd_step))
        strip_lp.emit(ForRange(k_flat, iadd(k_start, ONE), k_stop, ONE, k_body, Scope("loop")))

      loop(inner, ZERO, n_tiles, one_strip, name="ptile")

    dst_lp.parallel(total_k, run_k_chunk, kind="reduce", nchunks=nchunks_k, loc=s.loc, heavy=True, work=ncols)

    # Merge the `nchunks_k` partition strips (applying `f.init` once if seeded)
    # and execute the original epilogue. Emitting the merge as a single-chunk
    # ParLoop keeps it at full -O3 -march=native (and deduplicated across
    # layers/shapes via canonical worker caching) while leaving the host entry
    # function loop-free for fast -O0/-O1 orchestration compilation.
    def run_merge(inner: Loops, _chunk: Var, j_start: Var, j_stop: Var) -> None:
      j_m = Var("jm", I)
      merge_body: list = []
      merge_lp = inner.sub(merge_body)
      acc_vars: list[Var] = []
      for f, init_e, pbuf in zip(folds, fold_inits, part_bufs):
        av = Var("macc", f.a.type)
        if seeded:
          assert init_e is not None
          merge_lp.emit(Assign(av, cast(init_e, f.a.type)))
        else:
          merge_lp.emit(Assign(av, cast(Load(pbuf, j_m), f.a.type)))
        acc_vars.append(av)
      p_idx = Var("pi", I)
      p_body: list = []
      p_lp = merge_lp.sub(p_body)
      p_off = p_lp.tmp(iadd(imul(p_idx, padded), j_m), "poff")
      for f, pbuf, av in zip(folds, part_bufs, acc_vars):
        pv = cast(Load(pbuf, p_off), f.a.type)
        p_lp.emit(Assign(av, _combine_fold(p_lp, f, av, pv)))
      merge_lp.emit(ForRange(p_idx, ZERO if seeded else ONE, nchunks_k, ONE, p_body, Scope("loop")))

      ep_cloner = Cloner({s.index[-1].uid: j_m})
      if before_defs.keys() & after_uses:
        for v in before_defs.values():
          ep_cloner.var(v)
        merge_body.extend(ep_cloner.stmt(st) for st in m.before)
      for v in defined(m.after).values():
        ep_cloner.var(v)
      for f, av in zip(folds, acc_vars):
        merge_body.append(Assign(ep_cloner.var(f.result), cast(av, f.result.type)))
      merge_body.extend(ep_cloner.stmt(st) for st in m.after)
      inner.emit(ForRange(j_m, j_start, j_stop, ONE, merge_body, Scope("loop")))

    dst_lp.parallel(ncols, run_merge, kind="map", nchunks=ONE, loc=s.loc, work=nchunks_k)
    for pbuf in part_bufs:
      dst_lp.emit(ir.Release(pbuf))

  work: list = []
  work_lp = lp.sub(work)
  if not seeded:
    for f in folds:
      if f.empty is not None:
        work_lp.emit(ir.Check(cmp("gt", total_k, 0), f.empty))
        break
  if s.parallel:
    nchunks = work_lp.tmp(RtCall("num_chunks", (total, Const(True, Bool)), I), "nchunks")
    if not lead:
      nchunks_k = work_lp.tmp(RtCall("num_chunks", (total_k, Const(True, Bool)), I), "nchunks_k")
      can_split = ops.prim(
        "and",
        (
          ops.prim("and", (cmp("gt", nchunks_k, nchunks), cmp("gt", nchunks_k, ONE)), Bool),
          ops.prim(
            "and",
            (
              cmp("le", ncols, Const(16384, I)),
              ops.prim(
                "and", (cmp("ge", total_k, Const(64, I)), cmp("ge", total_k, imul(nchunks_k, Const(2, I)))), Bool
              ),
            ),
            Bool,
          ),
        ),
        Bool,
      )
      split_sc = Scope("loop", owner)
      split_body: list = []
      emit_row_split_parallel(work_lp.sub(split_body), split_sc, nchunks_k)
      split_body.append(ir.ReleaseScope(split_sc))
      col_sc = Scope("loop", owner)
      col_body: list = []
      emit_col_parallel(work_lp.sub(col_body), col_sc, nchunks)
      col_body.append(ir.ReleaseScope(col_sc))
      work_lp.emit(If(can_split, split_body, col_body))
    else:
      emit_col_parallel(work_lp, owner, nchunks)
  else:
    acc_bufs = []
    for f in folds:
      buf = Var("tile_acc", BufType(f.a.type.strong))
      work_lp.emit(Alloc(buf, acc_stride))
      owner.owned.append(buf)
      acc_bufs.append(buf)
    run_range(work_lp, ZERO, total, ZERO, acc_bufs)
    for buf in acc_bufs:
      work_lp.emit(ir.Release(buf))
  lp.emit(If(cmp("gt", total, 0), work, []))
  return out


def interchange_block(
  block: list, defs: dict[int, Expr], owner: Scope, metal_f64_only: bool = False, tile_width_val: int = INTERCHANGE_TILE
) -> list:
  """Rewrite eligible strided map-of-reduction statements throughout `block`."""
  out: list = []
  for s in block:
    if isinstance(s, If):
      s.then[:] = interchange_block(s.then, defs, owner, metal_f64_only, tile_width_val)
      s.orelse[:] = interchange_block(s.orelse, defs, owner, metal_f64_only, tile_width_val)
    elif isinstance(s, IndexReduce):
      s.body[:] = interchange_block(s.body, defs, s.scope, metal_f64_only, tile_width_val)
    elif isinstance(s, (IndexMap, ForRange, ir.While, ir.ParLoop)):
      s.body[:] = interchange_block(s.body, defs, s.scope, metal_f64_only, tile_width_val)
    m = match(s, defs, min_rank=1)
    if (
      m is not None
      and (not metal_f64_only or any(f.a.type.name == "float64" for f in m.reduce.folds))
      and should_interchange(s, m, defs)  # type: ignore[arg-type]
    ):
      out.extend(interchanged(s, m, defs, owner, tile_width_val))  # type: ignore[arg-type]
    else:
      out.append(s)
  return out


def should_split_gpu_reduce(
  s: IndexMap,
  m: Shape,
  defs: dict[int, Expr],
  target,
  facts: IndexFacts | None = None,
) -> bool:
  """True when an `IndexMap` wrapping an associative `IndexReduce` is a
  non-contraction axis reduction on GPU that benefits from 2D Split-K
  parallelism when its outer grid is smaller than the GPU's compute capacity
  (e.g. backward bias/LayerNorm reductions `sum(x, axis=(0, 1))`, bitwise
  reductions, `argmin`/`argmax`, `online_lse`, Welford, or custom
  associative `Fold`+`Carry` monoids)."""
  red = m.reduce
  if s.ordered or not s.parallel or s.scope.owned or red.scope.owned:
    return False
  if not red.folds:
    return False
  if not target.supports_float64 and any(t.name == "float64" for f in red.folds for t in _fold_state_types(f)):
    return False
  infos = [analyze_fold_monoid(f, red_indices=red.index, red_shape=red.shape, red_body=red.body) for f in red.folds]
  if not all(info.associative for info in infos):
    return False
  if sum(info.n_state_regs for info in infos) > MAX_MONOID_STATE_REGS:
    return False
  if not all(isinstance(t, (Assign, ir.Comment)) for t in m.before + red.body):
    return False
  if any(isinstance(t, ir.Check) for t in ir.walk_stmts(m.after)):
    return False
  # Static tiny reduction or already huge static outer grid: skip
  if all(isinstance(d, Const) for d in m.extent) and math.prod(d.value for d in m.extent) < 128:
    return False
  is_warp_row = extract_warp_reduce_plan(s, m, target) is not None
  min_threads = max(target.num_compute_units * 8, 256) if is_warp_row else max(target.num_compute_units * 256, 4096)
  if all(isinstance(d, Const) for d in s.shape) and math.prod(d.value for d in s.shape) >= min_threads:
    return False
  if facts is not None and facts.has_dim_facts():
    red_expr = iprod(m.extent)
    red_info, red_deps = facts.dim_info(red_expr)
    if red_info.hi is not None and red_info.hi < 128:
      facts.commit_range_guards(red_expr, red_deps, hi_lt=128)
      return False
    out_expr = iprod(s.shape)
    out_info, out_deps = facts.dim_info(out_expr)
    if out_info.lo >= min_threads:
      facts.commit_range_guards(out_expr, out_deps, lo_ge=min_threads)
      return False
  # Leave 2D+ contractions (matmul / allpairs / einsum) for SharedTilePlan GPU tiling!
  if len(s.shape) >= 2 and extract_shared_tile_plan(s, m, s.shape, m.extent) is not None:
    return False
  return True


def _match_atomic_add_after(
  m: Shape,
  folds: list[ir.Fold],
  block_allocs: dict[int, Alloc],
  store_counts: dict[int, int],
) -> list[tuple[ir.Store, list[ir.Stmt]]] | None:
  """Check if `m.after` simply stores each float32 `add` fold result directly
  to a freshly allocated same-block buffer (eligible for single-pass CUDA atomicAdd)."""
  if not all(
    f.op == "add"
    and not f.combine
    and not f.carries
    and f.a.type.name == "float32"
    and (f.init is None or (isinstance(f.init, Const) and f.init.value == 0.0))
    for f in folds
  ):
    return None
  fold_by_uid = {f.result.uid: i for i, f in enumerate(folds)}
  # Disallow any reads of the output buffers inside before/reduce/after
  stores: list[ir.Store] = []
  for st in m.after:
    if isinstance(st, (Assign, ir.Comment)):
      continue
    if isinstance(st, Store) and st.atomic is None:
      stores.append(st)
      continue
    return None
  if len(stores) != len(folds):
    return None
  seen_bufs: set[int] = set()
  seen_folds: set[int] = set()
  for st in stores:
    if st.buf.uid not in block_allocs or store_counts.get(st.buf.uid, 0) != 1 or st.buf.uid in seen_bufs:
      return None
    if not isinstance(st.value, Var) or st.value.uid not in fold_by_uid:
      return None
    fi = fold_by_uid[st.value.uid]
    if fi in seen_folds:
      return None
    seen_bufs.add(st.buf.uid)
    seen_folds.add(fi)
  # Ensure none of the output buffers are read anywhere in before/reduce/after
  for st in ir.walk_stmts([*m.before, m.reduce, *m.after]):
    exprs = (st.index, st.value) if isinstance(st, Store) else ir.stmt_exprs(st)
    for e in exprs:
      for x in ir.walk_expr(e):
        if isinstance(x, Load) and x.buf.uid in seen_bufs:
          return None
  return [(st, []) for st in stores]


def split_gpu_reduce(
  s: IndexMap,
  m: Shape,
  defs: dict[int, Expr],
  owner: Scope,
  target,
  block_allocs: dict[int, Alloc] | None = None,
  store_counts: dict[int, int] | None = None,
  facts: IndexFacts | None = None,
) -> list:
  """Rewrite a low-occupancy GPU axis reduction into a runtime-guarded Split-K
  reduction.

  On CUDA, when all folds are float32 sums stored directly into freshly
  allocated same-block buffers, emits a **single-pass** atomic-add kernel (zero
  temporary partial buffers and 1 kernel launch instead of 2).  Otherwise emits
  a general 2-pass Split-K reduction:

  * Pass 1: parallel `IndexMap` over `(split, *out_shape)` (with
    `out_shape[-1]` fastest for 100% warp-coalesced HBM reads), reducing
    balanced slices `[p*R/split, (p+1)*R/split)` into `partials`.
  * Pass 2: parallel `IndexMap` over `out_shape` combining `split`
    partials and running `m.after`.
  """
  out: list = []
  lp = Loops(out, defs, owner)
  red = m.reduce
  folds = red.folds
  out_shape = tuple(lp.tmp(d, "n") for d in s.shape)
  out_total = lp.tmp(iprod(out_shape), "out_n")
  red_shape = tuple(lp.tmp(d, "k") for d in m.extent)
  red_total = lp.tmp(iprod(red_shape), "red_n")
  min_threads = max(target.num_compute_units * 256, 4096)
  is_warp_row = extract_warp_reduce_plan(s, m, target) is not None
  row_thresh = max(target.num_compute_units * 8, 256) if is_warp_row else min_threads
  always_split = False
  if facts is not None and facts.has_dim_facts():
    out_expr = iprod(s.shape)
    red_expr = iprod(m.extent)
    out_info, out_deps = facts.dim_info(out_expr)
    red_info, red_deps = facts.dim_info(red_expr)
    if (
      out_info.lo >= 1
      and out_info.hi is not None
      and out_info.hi < row_thresh
      and (red_info.lo >= 1024 or (red_info.lo >= 128 and red_info.lo > out_info.hi))
    ):
      if red_info.lo >= 1024:
        facts.commit_range_guards(out_expr, out_deps, lo_ge=1, hi_lt=row_thresh)
        facts.commit_range_guards(red_expr, red_deps, lo_ge=1024)
      else:
        facts.commit_range_guards(out_expr, out_deps, lo_ge=1, hi_lt=min(row_thresh, red_info.lo))
        facts.commit_range_guards(red_expr, red_deps, lo_ge=max(128, out_info.hi + 1))
      always_split = True
  # Only pay for a Split-K reduction when the outer grid truly under-fills
  # the GPU AND the reduction is long enough to amortize it
  # (e.g. backward bias/gain sum over (B, T)=4096 for C=256, NOT LayerNorm over C=256 for B*T=4096).
  long_red = ops.prim(
    "or",
    (
      cmp("ge", red_total, Const(1024, I)),
      ops.prim("and", (cmp("ge", red_total, Const(128, I)), cmp("gt", red_total, out_total)), Bool),
    ),
    Bool,
  )
  cond = ops.prim(
    "and",
    (
      ops.prim("and", (cmp("gt", out_total, ZERO), cmp("lt", out_total, Const(row_thresh, I))), Bool),
      long_red,
    ),
    Bool,
  )

  then_blk: list = []
  tlp = Loops(then_blk, defs, owner)
  want = idiv(iadd(Const(min_threads, I), isub(out_total, ONE)), out_total)
  split = tlp.tmp(imin(Const(64, I), imin(idiv(red_total, Const(32, I)), imax(want, Const(2, I)))), "split")

  infos = [
    analyze_fold_monoid(f, red_indices=m.reduce.index, red_shape=m.reduce.shape, red_body=m.reduce.body) for f in folds
  ]
  use_atomic = (
    target.kind == "cuda"
    and block_allocs is not None
    and store_counts is not None
    and _match_atomic_add_after(m, folds, block_allocs, store_counts) is not None
  )

  pbufs: list[Var] = []
  cpbufs: list[list[Var]] = []
  if not use_atomic:
    part_n = tlp.tmp(imul(split, out_total), "part_n")
    for f in folds:
      pb = Var("gpart", BufType(f.a.type.strong))
      owner.owned.append(pb)
      tlp.emit(Alloc(pb, part_n, zero=False))
      pbufs.append(pb)
      c_pbs: list[Var] = []
      for cy in f.carries:
        cpb = Var("gcpart", BufType(cy.a.type.strong))
        owner.owned.append(cpb)
        tlp.emit(Alloc(cpb, part_n, zero=False))
        c_pbs.append(cpb)
      cpbufs.append(c_pbs)

  # Pass 1: parallel over (split, *out_shape) -> coalesced along out_shape[-1]
  p_var = Var("p", I)
  p_out_idx = tuple(Var("i", I) for _ in out_shape)
  p1_scope = Scope("loop")
  p1_body: list = []
  p1_lp = Loops(p1_body, defs, p1_scope)
  k0 = p1_lp.tmp(idiv(imul(p_var, red_total), split), "k0")
  k1 = p1_lp.tmp(idiv(imul(iadd(p_var, ONE), red_total), split), "k1")

  # Clone m.before onto p_out_idx (keep map of before-var uids for red.body)
  b_subst = {v.uid: u for v, u in zip(s.index, p_out_idx)}
  b_cloner = Cloner(b_subst)
  for v in defined(m.before).values():
    b_cloner.var(v)
  p1_body.extend(b_cloner.stmt(t) for t in m.before)

  def emit_step(
    step_lp: Loops, r_coords: tuple[Expr, ...], accs: list[Var], c_accs: list[list[Var]], init_only: bool
  ) -> None:
    r_cloner = Cloner(dict(b_cloner.m))
    for v, e in zip(red.index, r_coords):
      r_cloner.m[v.uid] = e
    for v in defined(red.body).values():
      r_cloner.var(v)
    step_lp.block.extend(r_cloner.stmt(t) for t in red.body)
    for f, info, acc, cas in zip(folds, infos, accs, c_accs, strict=True):
      val = cast(r_cloner.expr(f.value), f.a.type)
      c_vals = [cast(r_cloner.expr(cy.value), cy.a.type) for cy in f.carries]
      if init_only:
        step_lp.emit(Assign(acc, val))
        for ca, cv in zip(cas, c_vals, strict=True):
          step_lp.emit(Assign(ca, cv))
      else:
        _emit_fold_combine(step_lp, f, info, acc, val, cas, c_vals)

  accs = [Var("acc", f.a.type) for f in folds]
  c_accs = [[Var("cacc", cy.a.type) for cy in f.carries] for f in folds]
  all_id = all(info.has_safe_identity for info in infos)
  if all_id:
    for f, info, acc in zip(folds, infos, accs, strict=True):
      id_val = identity(info.primitive_op, f.a.type)
      assert id_val is not None
      p1_lp.emit(Assign(acc, cast(id_val, f.a.type)))
    k_start = k0
  else:
    # Unseeded / carried / custom monoid: seed from k0 (guaranteed k0 < k1 since split <= red_total // 32)
    r0 = (k0,) if len(red_shape) == 1 else p1_lp.unravel(k0, red_shape)
    emit_step(p1_lp, r0, accs, c_accs, init_only=True)
    k_start = iadd(k0, ONE)

  kf = Var("kf", I)
  k_blk: list = []
  k_scope = Scope("loop")
  k_lp = Loops(k_blk, defs, k_scope)
  r_coords = (kf,) if len(red_shape) == 1 else k_lp.unravel(kf, red_shape)
  emit_step(k_lp, r_coords, accs, c_accs, init_only=False)
  k_blk.append(ir.ReleaseScope(k_scope))
  p1_lp.emit(ForRange(kf, k_start, k1, ONE, k_blk, k_scope, simd=False))

  if use_atomic:
    assert block_allocs is not None
    after_cloner = Cloner(dict(b_cloner.m))
    for f, acc in zip(folds, accs):
      after_cloner.m[f.result.uid] = acc
    for v in defined(m.after).values():
      after_cloner.var(v)
    for t in m.after:
      if isinstance(t, Store):
        block_allocs[t.buf.uid].zero = True
        p1_body.append(Store(t.buf, after_cloner.expr(t.index), after_cloner.expr(t.value), atomic="add"))
      else:
        p1_body.append(after_cloner.stmt(t))
    p1_body.append(ir.ReleaseScope(p1_scope))
    tlp.emit(IndexMap((split, *out_shape), (p_var, *p_out_idx), p1_body, p1_scope, False, True, s.loc))
    if always_split:
      out.extend(then_blk)
    else:
      lp.emit(If(cond, then_blk, [s]))
    return out

  out_flat1 = row_major_index(p_out_idx, out_shape)
  part_pos1 = p1_lp.tmp(iadd(imul(p_var, out_total), out_flat1), "ppos")
  for f, acc, pb, cas, cpbs in zip(folds, accs, pbufs, c_accs, cpbufs, strict=True):
    p1_lp.emit(Store(pb, part_pos1, cast(acc, f.a.type.strong)))
    for cy, ca, cpb in zip(f.carries, cas, cpbs, strict=True):
      p1_lp.emit(Store(cpb, part_pos1, cast(ca, cy.a.type.strong)))
  p1_body.append(ir.ReleaseScope(p1_scope))
  tlp.emit(IndexMap((split, *out_shape), (p_var, *p_out_idx), p1_body, p1_scope, False, True, s.loc))

  # Pass 2: parallel over out_shape combining the split partials + running m.after
  c_out_idx = tuple(Var("j", I) for _ in out_shape)
  p2_scope = Scope("loop")
  p2_body: list = []
  p2_lp = Loops(p2_body, defs, p2_scope)
  b2_cloner = Cloner({v.uid: u for v, u in zip(s.index, c_out_idx)})
  for v in defined(m.before).values():
    b2_cloner.var(v)
  p2_body.extend(b2_cloner.stmt(t) for t in m.before)

  out_flat2 = p2_lp.tmp(row_major_index(c_out_idx, out_shape), "oflat")
  accs2 = [Var("cacc", f.a.type) for f in folds]
  c_accs2 = [[Var("ccacc", cy.a.type) for cy in f.carries] for f in folds]
  seeded_all = all(f.init is not None and all(cy.init is not None for cy in f.carries) for f in folds)
  if seeded_all:
    for f, acc, cas in zip(folds, accs2, c_accs2, strict=True):
      p2_lp.emit(Assign(acc, cast(b2_cloner.expr(f.init), f.a.type)))  # type: ignore[arg-type]
      for cy, ca in zip(f.carries, cas, strict=True):
        p2_lp.emit(Assign(ca, cast(b2_cloner.expr(cy.init), cy.a.type)))  # type: ignore[arg-type]
    p_start = ZERO
  else:
    for f, info, acc, pb, cas, cpbs in zip(folds, infos, accs2, pbufs, c_accs2, cpbufs, strict=True):
      v0 = cast(Load(pb, out_flat2), f.a.type)
      cv0s = [cast(Load(cpb, out_flat2), cy.a.type) for cy, cpb in zip(f.carries, cpbs, strict=True)]
      if f.init is not None and all(cy.init is not None for cy in f.carries):
        p2_lp.emit(Assign(acc, cast(b2_cloner.expr(f.init), f.a.type)))
        for cy, ca in zip(f.carries, cas, strict=True):
          p2_lp.emit(Assign(ca, cast(b2_cloner.expr(cy.init), cy.a.type)))  # type: ignore[arg-type]
        _emit_fold_combine(p2_lp, f, info, acc, v0, cas, cv0s)
      else:
        p2_lp.emit(Assign(acc, v0))
        for ca, cv0 in zip(cas, cv0s, strict=True):
          p2_lp.emit(Assign(ca, cv0))
    p_start = ONE

  pc = Var("pc", I)
  c_blk: list = []
  c_scope = Scope("loop")
  c_lp = Loops(c_blk, defs, c_scope)
  p_pos2 = c_lp.tmp(iadd(imul(pc, out_total), out_flat2), "ppos")
  for f, info, acc, pb, cas, cpbs in zip(folds, infos, accs2, pbufs, c_accs2, cpbufs, strict=True):
    pv = cast(Load(pb, p_pos2), f.a.type)
    cpvs = [cast(Load(cpb, p_pos2), cy.a.type) for cy, cpb in zip(f.carries, cpbs, strict=True)]
    _emit_fold_combine(c_lp, f, info, acc, pv, cas, cpvs)
  c_blk.append(ir.ReleaseScope(c_scope))
  p2_lp.emit(ForRange(pc, p_start, split, ONE, c_blk, c_scope, simd=False))

  after_cloner = Cloner(dict(b2_cloner.m))
  for f, acc, cas in zip(folds, accs2, c_accs2, strict=True):
    after_cloner.m[f.result.uid] = acc
    for cy, ca in zip(f.carries, cas, strict=True):
      after_cloner.m[cy.result.uid] = ca
  for v in defined(m.after).values():
    after_cloner.var(v)
  p2_body.extend(after_cloner.stmt(t) for t in m.after)
  p2_body.append(ir.ReleaseScope(p2_scope))
  tlp.emit(IndexMap(out_shape, c_out_idx, p2_body, p2_scope, False, True, s.loc))

  for pb in pbufs:
    tlp.emit(ir.Release(pb))
  for cpbs in cpbufs:
    for cpb in cpbs:
      tlp.emit(ir.Release(cpb))

  if always_split:
    out.extend(then_blk)
  else:
    lp.emit(If(cond, then_blk, [s]))
  return out


def split_gpu_reduce_block(
  block: list,
  defs: dict[int, Expr],
  owner: Scope,
  target,
  store_counts: dict[int, int] | None = None,
  facts: IndexFacts | None = None,
) -> list:
  """Apply `split_gpu_reduce` across eligible axis reductions in `block`."""
  block_allocs: dict[int, Alloc] = {}
  out: list = []
  for s in block:
    if isinstance(s, Alloc):
      block_allocs[s.var.uid] = s
      out.append(s)
      continue
    if isinstance(s, If):
      s.then[:] = split_gpu_reduce_block(s.then, defs, owner, target, store_counts, facts)
      s.orelse[:] = split_gpu_reduce_block(s.orelse, defs, owner, target, store_counts, facts)
    elif isinstance(s, IndexReduce):
      s.body[:] = split_gpu_reduce_block(s.body, defs, s.scope, target, store_counts, facts)
    elif isinstance(s, (IndexMap, ForRange, ir.While, ir.ParLoop)):
      s.body[:] = split_gpu_reduce_block(s.body, defs, s.scope, target, store_counts, facts)
    if isinstance(s, IndexMap) and s.column_reduce is not None:
      out.append(s)
      continue
    m = match(s, defs, min_rank=1)
    if m is not None and should_split_gpu_reduce(s, m, defs, target, facts):  # type: ignore[arg-type]
      out.extend(split_gpu_reduce(s, m, defs, owner, target, block_allocs, store_counts, facts))  # type: ignore[arg-type]
    else:
      out.append(s)
  return out


ROW_STREAM_MAX_D = 4096
ROW_STREAM_STRIPS = 64


class _ReplaceBufAtIndex(Cloner):
  """Clone IR statements/expressions, replacing every `Load(buf, idx)` for any
  `buf.uid in repls` whose pre-substitution index matches `target_key`."""

  def __init__(self, subst: dict[int, Expr], repls: dict[int, Var], target_key, facts: IndexFacts):
    super().__init__(subst)
    self.repls = repls
    self.target_key = target_key
    self.facts = facts
    self.ok = True
    self.replaced = 0

  def expr(self, e: Expr) -> Expr:
    if isinstance(e, Load):
      repl = self.repls.get(e.buf.uid)
      if repl is not None:
        if self.facts.expr_key(e.index) == self.target_key:
          self.replaced += 1
          return cast(repl, e.type) if e.type is not repl.type else repl
        self.ok = False
        return e
      return Load(self.expr(e.buf), self.expr(e.index))  # type: ignore[arg-type]
    if isinstance(e, Var) and e.uid in self.repls:
      self.ok = False
      return e
    if isinstance(e, Prim):
      return Prim(e.op, tuple(self.expr(a) for a in e.args), e.type)
    if isinstance(e, ir.Cast):
      return ir.Cast(self.expr(e.arg), e.type)
    if isinstance(e, RtCall):
      return RtCall(e.name, tuple(self.expr(a) for a in e.args), e.type, e.pure)
    return super().expr(e)


def _row_stream_fold_identity(fold: ir.Fold, body: list) -> Expr | None:
  """Return a constant monoid identity for a single-field associative fold via general IR analysis."""
  if fold.carries or fold.empty is not None or fold.init is None:
    return None
  ok, laws = is_associative_fold(fold, body)
  if not ok or len(laws) != 1 or not laws[0].identity or len(laws[0].identity) != 1:
    return None
  val = laws[0].identity[0]
  if not isinstance(val, (int, float, bool)):
    return None
  return Const(val, fold.result.type.strong)


def _emit_rs_fold_combine(fold: ir.Fold, acc_expr: Expr, val_expr: Expr) -> tuple[list[Stmt], Expr]:
  """Instantiate `fold`'s binary combiner on `(acc_expr, val_expr)`."""
  if fold.combine or fold.combined is not None:
    cl = Cloner({fold.a.uid: acc_expr, fold.b.uid: val_expr})
    stmts = cl.block(list(fold.combine))
    res = cl.expr(fold.combined)
    return stmts, res
  assert fold.op is not None
  return [], ops.prim(fold.op, (acc_expr, val_expr), fold.a.type)


def _clone_merge_fold(fold: ir.Fold, val_expr: Expr, result_var: Var, init_expr: Expr) -> ir.Fold:
  """Clone `fold` for the post-strip merge reduction over chunk partials."""
  na = Var(fold.a.name.rsplit("_", 1)[0], fold.a.type)
  nb = Var(fold.b.name.rsplit("_", 1)[0], fold.b.type)
  cl = Cloner({fold.a.uid: na, fold.b.uid: nb})
  comb = cl.block(list(fold.combine))
  combined = cl.expr(fold.combined) if fold.combined is not None else None
  return ir.Fold(result_var, val_expr, na, nb, comb, combined, init_expr, fold.op, None, [])


def _split_col_reduce_map(
  s: IndexMap,
) -> tuple[list[Stmt], IndexReduce, list[Stmt]] | None:
  """Split a 1-D `IndexMap` into `(before, unique_reduce, after)` if it contains exactly one top-level `IndexReduce`."""
  if len(s.shape) != 1 or s.ordered or s.scope.owned:
    return None
  body = [
    t for t in s.body if not (isinstance(t, ReleaseScope) and t.scope is s.scope) and not isinstance(t, ir.Comment)
  ]
  pos = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  if len(pos) != 1:
    return None
  k = pos[0]
  red = body[k]
  assert isinstance(red, IndexReduce)
  return body[:k], red, body[k + 1 :]


def _fuse_row_streaming_block(
  block: list[Stmt],
  owner: Scope,
  binfo: BufferInfo,
  facts: IndexFacts,
  target,
) -> tuple[list[Stmt], bool]:
  """Fuse a 1-D row producer `IndexMap(N)` with downstream associative scalar
  `IndexReduce(N)` and column `IndexMap(D)(IndexReduce(N))` consumers that share
  an input matrix (e.g. `X @ w -> elem -> X.T @ diff + sum(diff)`) into a single
  L1-streaming chunked pass over `0..N` (guarded by `D <= ROW_STREAM_MAX_D`)."""
  from .fusion import _is_row_major_store, count_reads_in, match_single_output_map

  any_changed = False
  # First descend into nested blocks (e.g. training loops like `for _ in range(n_steps)`).
  for st in block:
    if isinstance(st, If):
      st.then[:], c1 = _fuse_row_streaming_block(st.then, owner, binfo, facts.fork(), target)
      st.orelse[:], c2 = _fuse_row_streaming_block(st.orelse, owner, binfo, facts.fork(), target)
      any_changed = any_changed or c1 or c2
    elif isinstance(st, (ForRange, ir.While)):
      st.body[:], c1 = _fuse_row_streaming_block(st.body, st.scope, binfo, facts.fork(), target)
      any_changed = any_changed or c1

  walk_facts = facts.fork()
  out: list[Stmt] = []
  i = 0
  n = len(block)

  while i < n:
    s = block[i]
    if isinstance(s, IndexMap) and len(s.shape) == 1:
      mm = match_single_output_map(s, walk_facts, binfo.local_allocs, binfo.store_counts)
    else:
      mm = None

    if mm is not None:
      assert isinstance(s, IndexMap)
      prefix, buf, store_index, _store_key, value = mm
      total_buf_reads = binfo.readers.get(buf.uid, 0)
      if (
        total_buf_reads > 0
        and buf.uid not in binfo.escapes
        and _is_row_major_store(store_index, s, walk_facts)
        and not any(isinstance(t, (ir.Check, Alloc, Store, IndexScatter)) for t in ir.walk_stmts(prefix))
      ):
        n_dim = s.shape[0]
        prod_reads, _ = buffer_accesses([s])
        stream_bufs: dict[int, Var] = {buf.uid: buf}
        matched_reads: dict[int, int] = {buf.uid: 0}
        mid_maps: list[tuple[int, IndexMap, list[Stmt], Var, Expr]] = []
        scalar_reds: list[tuple[int, IndexReduce, list[Expr]]] = []
        col_maps: list[tuple[int, IndexMap, list[Stmt], IndexReduce, list[Stmt], list[Expr]]] = []
        pre_stmts: list[Stmt] = []
        post_stmts: list[Stmt] = []
        r_def_uids: set[int] = set()
        post_def_uids: set[int] = set()
        last_idx = i
        scan_ok = True
        d_dim: Expr | None = None

        for j in range(i + 1, n):
          st = block[j]
          reads_per_sb = {uid: count_reads_in([st], sb) for uid, sb in stream_bufs.items()}
          st_reads_total = sum(reads_per_sb.values())
          if st_reads_total == 0:
            if isinstance(st, ir.Comment):
              continue
            if isinstance(st, Alloc):
              cnt_uids = {x.uid for x in ir.walk_expr(st.count) if isinstance(x, Var)}
              if cnt_uids & (r_def_uids | post_def_uids):
                break
              pre_stmts.append(st)
              continue
            if isinstance(st, Assign) and not isinstance(st.var.type, BufType) and is_pure_expr(st.value):
              val_uids = {x.uid for x in ir.walk_expr(st.value) if isinstance(x, Var)}
              if val_uids & (r_def_uids | post_def_uids):
                post_stmts.append(st)
                post_def_uids.add(st.var.uid)
              else:
                pre_stmts.append(st)
              continue
            break

          # Statement reads one or more streamed 1-D buffers.
          if isinstance(st, IndexReduce):
            if (
              not walk_facts.same_shape(st.shape, (n_dim,))
              or st.pre
              or st.where is not None
              or st.scope.owned
              or any(isinstance(t, (ir.Check, Alloc, Store, IndexScatter, IndexReduce)) for t in ir.walk_stmts(st.body))
            ):
              scan_ok = False
              break
            st_uids = {
              x.uid
              for sub in ir.walk_stmts([st])
              for e in ir.stmt_exprs(sub)
              for x in ir.walk_expr(e)
              if isinstance(x, Var)
            }
            if st_uids & post_def_uids:
              scan_ok = False
              break
            ids: list[Expr] = []
            bad_fold = False
            for f in st.folds:
              ic_exprs = [e for sub in ir.walk_stmts(f.combine) for e in ir.stmt_exprs(sub)]
              if f.init is not None:
                ic_exprs.append(f.init)
              if any(isinstance(x, Var) and x.uid in stream_bufs for e in ic_exprs for x in ir.walk_expr(e)):
                bad_fold = True
                break
              id_e = _row_stream_fold_identity(f, st.body)
              if id_e is None:
                bad_fold = True
                break
              ids.append(id_e)
            if bad_fold:
              scan_ok = False
              break
            rf = walk_facts.fork()
            for b_st in st.body:
              rf.record_stmt(b_st)
            tkey = rf.expr_key(st.index[0])
            chk_repls = {uid: Var("_chk", sb.type.elt) for uid, sb in stream_bufs.items()}
            chk_cl = _ReplaceBufAtIndex({}, chk_repls, tkey, rf)
            chk_cl.block(list(st.body))
            for f in st.folds:
              chk_cl.expr(f.value)
            if not chk_cl.ok or chk_cl.replaced != st_reads_total:
              scan_ok = False
              break
            scalar_reds.append((j, st, ids))
            for f in st.folds:
              r_def_uids.add(f.result.uid)
            for uid, cnt in reads_per_sb.items():
              matched_reads[uid] += cnt
            last_idx = j
          elif isinstance(st, IndexMap):
            sp = _split_col_reduce_map(st)
            if sp is not None:
              c_before, c_red, c_after = sp
              if (
                not walk_facts.same_shape(c_red.shape, (n_dim,))
                or c_red.pre
                or c_red.where is not None
                or c_red.scope.owned
                or any(
                  count_reads_in(c_before, sb) > 0 or count_reads_in(c_after, sb) > 0 for sb in stream_bufs.values()
                )
                or any(
                  not isinstance(t, Assign) or isinstance(t.var.type, BufType) or not is_pure_expr(t.value)
                  for t in c_before
                )
                or any(
                  isinstance(t, (ir.Check, Alloc, Store, IndexScatter, IndexReduce)) for t in ir.walk_stmts(c_red.body)
                )
              ):
                scan_ok = False
                break
              if d_dim is None:
                d_dim = st.shape[0]
              elif not walk_facts.same_expr(st.shape[0], d_dim):
                scan_ok = False
                break
              st_uids = {
                x.uid
                for sub in ir.walk_stmts([st])
                for e in ir.stmt_exprs(sub)
                for x in ir.walk_expr(e)
                if isinstance(x, Var)
              }
              if st_uids & post_def_uids:
                scan_ok = False
                break
              ids = []
              bad_fold = False
              for f in c_red.folds:
                ic_exprs = [e for sub in ir.walk_stmts(f.combine) for e in ir.stmt_exprs(sub)]
                if f.init is not None:
                  ic_exprs.append(f.init)
                if any(isinstance(x, Var) and x.uid in stream_bufs for e in ic_exprs for x in ir.walk_expr(e)):
                  bad_fold = True
                  break
                id_e = _row_stream_fold_identity(f, c_red.body)
                if id_e is None:
                  bad_fold = True
                  break
                ids.append(id_e)
              if bad_fold:
                scan_ok = False
                break
              cf = walk_facts.fork()
              for b_st in c_before:
                cf.record_stmt(b_st)
              for b_st in c_red.body:
                cf.record_stmt(b_st)
              tkey = cf.expr_key(c_red.index[0])
              chk_repls = {uid: Var("_chk", sb.type.elt) for uid, sb in stream_bufs.items()}
              chk_cl = _ReplaceBufAtIndex({}, chk_repls, tkey, cf)
              chk_cl.block(list(c_red.body))
              for f in c_red.folds:
                chk_cl.expr(f.value)
              if not chk_cl.ok or chk_cl.replaced != st_reads_total:
                scan_ok = False
                break
              col_maps.append((j, st, c_before, c_red, c_after, ids))
              for uid, cnt in reads_per_sb.items():
                matched_reads[uid] += cnt
              last_idx = j
            elif len(st.shape) == 1 and walk_facts.same_shape(st.shape, (n_dim,)):
              # Pure 1-D elementwise intermediate map over streamed values (e.g. `diff = sigmoid(logits) - y`).
              m_mm = match_single_output_map(st, walk_facts, binfo.local_allocs, binfo.store_counts)
              if m_mm is None:
                scan_ok = False
                break
              m_prefix, m_buf, m_sidx, _, m_val = m_mm
              if (
                m_buf.uid in stream_bufs
                or m_buf.uid in binfo.escapes
                or binfo.readers.get(m_buf.uid, 0) == 0
                or not _is_row_major_store(m_sidx, st, walk_facts)
                or any(
                  isinstance(t, (ir.Check, Alloc, Store, IndexScatter, IndexReduce, IndexMap))
                  for t in ir.walk_stmts(m_prefix)
                )
              ):
                scan_ok = False
                break
              st_uids = {
                x.uid
                for sub in ir.walk_stmts([st])
                for e in ir.stmt_exprs(sub)
                for x in ir.walk_expr(e)
                if isinstance(x, Var)
              }
              if st_uids & post_def_uids:
                scan_ok = False
                break
              mf = walk_facts.fork()
              for b_st in m_prefix:
                mf.record_stmt(b_st)
              tkey = mf.expr_key(st.index[0])
              chk_repls = {uid: Var("_chk", sb.type.elt) for uid, sb in stream_bufs.items()}
              chk_cl = _ReplaceBufAtIndex({}, chk_repls, tkey, mf)
              chk_cl.block(list(m_prefix))
              chk_cl.expr(m_val)
              if not chk_cl.ok or chk_cl.replaced != st_reads_total:
                scan_ok = False
                break
              mid_maps.append((j, st, m_prefix, m_buf, m_val))
              for uid, cnt in reads_per_sb.items():
                matched_reads[uid] += cnt
              stream_bufs[m_buf.uid] = m_buf
              matched_reads[m_buf.uid] = 0
              last_idx = j
            else:
              scan_ok = False
              break
          else:
            scan_ok = False
            break

          if all(matched_reads[uid] == binfo.readers.get(uid, 0) for uid in stream_bufs):
            break

        # Check profitability & aliasing: require >= 1 column consumer sharing an input buffer with producer.
        all_bufs_consumed = all(matched_reads[uid] == binfo.readers.get(uid, 0) for uid in stream_bufs)
        if scan_ok and all_bufs_consumed and col_maps and d_dim is not None:
          stream_uids = set(stream_bufs.keys())
          col_red_reads = set()
          for _, _, _, c_red, _, _ in col_maps:
            cr, _ = buffer_accesses([c_red])
            col_red_reads |= cr
          shared_inputs = (prod_reads - stream_uids) & (col_red_reads - stream_uids)
          all_cons_stmts: list[Stmt] = [st for _, st, _ in scalar_reds] + [st for _, st, _, _, _, _ in col_maps]
          _, all_writes = buffer_accesses(all_cons_stmts)
          all_writes -= stream_uids
          post_reads, _ = buffer_accesses(post_stmts)
          fresh_alloc_uids = {ps.var.uid for ps in pre_stmts if isinstance(ps, Alloc)} - stream_uids
          # Buffers freshly allocated inside pre_stmts cannot alias pre-existing inputs (e.g. loop-carried
          # buffer swaps like `w = w_next` at loop tail), and all column epilogues (`c_after`) run strictly
          # after the chunked streaming pass over `0..N` has finished reading all inputs.
          multi_col_hazard = len(col_maps) > 1 and binfo.may_alias(
            col_red_reads - stream_uids, all_writes - fresh_alloc_uids
          )
          post_hazard = bool(post_reads) and binfo.may_alias(post_reads, all_writes)
          if shared_inputs and not multi_col_hazard and not post_hazard:
            # Move Alloc(sb, ...) for streamed buffers into else_blk so then_blk skips O(N) allocations.
            moved_allocs: list[Alloc] = []
            for a_k in range(len(out) - 1, -1, -1):
              st_a = out[a_k]
              if isinstance(st_a, Alloc) and st_a.var.uid in stream_uids:
                if count_reads_in(out[a_k + 1 :], st_a.var) == 0:
                  moved_allocs.append(st_a)
                  out.pop(a_k)
            kept_pre: list[Stmt] = []
            for ps in pre_stmts:
              if isinstance(ps, Alloc) and ps.var.uid in stream_uids:
                moved_allocs.append(ps)
              else:
                kept_pre.append(ps)

            # Emit non-streamed pre_stmts (e.g. Alloc of destination arrays) before the branch.
            for ps in kept_pre:
              out.append(ps)
              walk_facts.record_stmt(ps)

            # Build else_blk: original unfused sequence for huge D > ROW_STREAM_MAX_D.
            orig_by_pos: list[tuple[int, Stmt]] = (
              [(p, st) for p, st, _, _, _ in mid_maps]
              + [(p, st) for p, st, _ in scalar_reds]
              + [(p, st) for p, st, _, _, _, _ in col_maps]
            )
            orig_by_pos.sort(key=lambda pair: pair[0])
            else_blk: list[Stmt] = [*moved_allocs, s, *(st for _, st in orig_by_pos)]
            for ma in moved_allocs:
              else_blk.append(ir.Release(ma.var))

            # Build then_blk: single-pass L1-streaming chunked fusion over 0..N.
            then_blk: list[Stmt] = []
            is_par = (
              s.parallel
              and all(mm_st.parallel for _, mm_st, _, _, _ in mid_maps)
              and all(cm.parallel for _, cm, _, _, _, _ in col_maps)
            )
            n_cores = int(getattr(target, "num_compute_units", 0) or 0)
            max_strips = 1 if not is_par else min(128, max(ROW_STREAM_STRIPS, n_cores * 2))
            n_strips = Var("rs_strips", I)
            chunk_sz = Var("rs_chunk", I)
            then_blk.append(Assign(n_strips, imin(n_dim, Const(max_strips, I))))
            then_blk.append(Assign(chunk_sz, imax(idiv(iadd(n_dim, isub(n_strips, ONE)), imax(n_strips, ONE)), ONE)))

            part_bufs: list[Var] = []
            r_parts: list[list[Var]] = []
            for _, sr, _ in scalar_reds:
              p_list: list[Var] = []
              for f in sr.folds:
                pb = Var(f"rs_pr_{f.result.name.rsplit('_', 1)[0]}", BufType(f.result.type.strong))
                owner.owned.append(pb)
                part_bufs.append(pb)
                then_blk.append(Alloc(pb, n_strips))
                p_list.append(pb)
              r_parts.append(p_list)

            c_parts: list[list[Var]] = []
            for _, _, _, c_red, _, _ in col_maps:
              p_list = []
              for f in c_red.folds:
                pb = Var(f"rs_pc_{f.result.name.rsplit('_', 1)[0]}", BufType(f.result.type.strong))
                owner.owned.append(pb)
                part_bufs.append(pb)
                then_blk.append(Alloc(pb, imul(n_strips, d_dim)))
                p_list.append(pb)
              c_parts.append(p_list)

            # Chunked streaming IndexMap over c in 0..n_strips.
            map_sc = Scope("loop", owner)
            c_var = Var("rs_c", I)
            lo_var = Var("rs_lo", I)
            len_var = Var("rs_len", I)
            c_base = Var("rs_base", I)
            map_body: list[Stmt] = [
              Assign(lo_var, imin(imul(c_var, chunk_sz), n_dim)),
              Assign(len_var, imin(chunk_sz, isub(n_dim, lo_var))),
              Assign(c_base, imul(c_var, d_dim)),
            ]

            # Initialize thread-private column partial buffers for this strip.
            j_init = Var("rs_ji", I)
            j_init_sc = Scope("loop", map_sc)
            init_stores: list[Stmt] = []
            for (_, _, _, _, _, ids), p_list in zip(col_maps, c_parts, strict=True):
              for id_e, pb in zip(ids, p_list, strict=True):
                init_stores.append(Store(pb, iadd(c_base, j_init), id_e))
            map_body.append(ForRange(j_init, ZERO, d_dim, ONE, init_stores, j_init_sc, simd=True))

            # Initialize thread-private scalar accumulators.
            r_accs: list[list[Var]] = []
            for _, sr, ids in scalar_reds:
              a_list: list[Var] = []
              for f, id_e in zip(sr.folds, ids, strict=True):
                av = Var(f"rs_ra_{f.result.name.rsplit('_', 1)[0]}", f.result.type.strong)
                map_body.append(Assign(av, id_e))
                a_list.append(av)
              r_accs.append(a_list)

            # Inner row loop over off_i in 0..len_var.
            off_i = Var("rs_off", I)
            row_sc = Scope("loop", map_sc)
            i_var = Var("rs_i", I)
            row_body: list[Stmt] = [Assign(i_var, iadd(lo_var, off_i))]

            # 1. Producer row body -> v_p, plus any intermediate 1-D pure elementwise maps.
            p_cl = Cloner({s.index[0].uid: i_var}, home=row_sc)
            p_cl.scopes[id(s.scope)] = row_sc
            row_body.extend(p_cl.block(prefix))
            v_p = Var("rs_val", buf.type.elt)
            row_body.append(Assign(v_p, p_cl.expr(value)))
            row_repls: dict[int, Var] = {buf.uid: v_p}

            for _, m_st, m_prefix, m_buf, m_val in mid_maps:
              mf = walk_facts.fork()
              for b_st in m_prefix:
                mf.record_stmt(b_st)
              tkey = mf.expr_key(m_st.index[0])
              m_cl = _ReplaceBufAtIndex({m_st.index[0].uid: i_var}, row_repls, tkey, mf)
              row_body.extend(m_cl.block(list(m_prefix)))
              v_m = Var("rs_mid", m_buf.type.elt)
              row_body.append(Assign(v_m, m_cl.expr(m_val)))
              row_repls[m_buf.uid] = v_m

            # 2. Scalar reduction updates in registers.
            for (_, sr, _), a_list in zip(scalar_reds, r_accs, strict=True):
              rf = walk_facts.fork()
              for b_st in sr.body:
                rf.record_stmt(b_st)
              tkey = rf.expr_key(sr.index[0])
              r_cl = _ReplaceBufAtIndex({sr.index[0].uid: i_var}, row_repls, tkey, rf)
              row_body.extend(r_cl.block(list(sr.body)))
              for f, av in zip(sr.folds, a_list, strict=True):
                r_val = r_cl.expr(f.value)
                c_stmts, combined = _emit_rs_fold_combine(f, av, r_val)
                row_body.extend(c_stmts)
                row_body.append(Assign(av, combined))

            # 3. Column reduction updates (SIMD across j in 0..D while X[i, :] is hot in L1).
            j_upd = Var("rs_j", I)
            j_upd_sc = Scope("loop", row_sc)
            col_upd_body: list[Stmt] = []
            for (_, cm, c_before, c_red, _, _), p_list in zip(col_maps, c_parts, strict=True):
              cf = walk_facts.fork()
              for b_st in c_before:
                cf.record_stmt(b_st)
              for b_st in c_red.body:
                cf.record_stmt(b_st)
              tkey = cf.expr_key(c_red.index[0])
              c_cl = _ReplaceBufAtIndex({c_red.index[0].uid: i_var, cm.index[0].uid: j_upd}, row_repls, tkey, cf)
              col_upd_body.extend(c_cl.block(list(c_before)))
              col_upd_body.extend(c_cl.block(list(c_red.body)))
              for f, pb in zip(c_red.folds, p_list, strict=True):
                c_val = c_cl.expr(f.value)
                cur_v = Var("rs_cur", f.result.type.strong)
                slot = iadd(c_base, j_upd)
                col_upd_body.append(Assign(cur_v, Load(pb, slot)))
                c_stmts, combined = _emit_rs_fold_combine(f, cur_v, c_val)
                col_upd_body.extend(c_stmts)
                col_upd_body.append(Store(pb, slot, combined))
            row_body.append(ForRange(j_upd, ZERO, d_dim, ONE, col_upd_body, j_upd_sc, simd=True))

            map_body.append(ForRange(off_i, ZERO, len_var, ONE, row_body, row_sc, simd=False))

            # Flush thread-private scalar accumulators to part_R[c].
            for a_list, p_list in zip(r_accs, r_parts, strict=True):
              for av, pb in zip(a_list, p_list, strict=True):
                map_body.append(Store(pb, c_var, av))
            map_body.append(ReleaseScope(map_sc))
            then_blk.append(IndexMap((n_strips,), (c_var,), map_body, map_sc, False, is_par, s.loc))

            # Merge tiny scalar partials over 0..n_strips into original R result vars.
            for (_, sr, _), p_list in zip(scalar_reds, r_parts, strict=True):
              cm_v = Var("rs_mc", I)
              m_sc = Scope("reduce", owner)
              m_body: list[Stmt] = []
              m_folds: list[ir.Fold] = []
              for f, pb in zip(sr.folds, p_list, strict=True):
                mv = Var("rs_mv", f.result.type.strong)
                m_body.append(Assign(mv, Load(pb, cm_v)))
                assert f.init is not None
                m_folds.append(_clone_merge_fold(f, mv, f.result, f.init))
              then_blk.append(IndexReduce((n_strips,), (cm_v,), m_body, m_folds, m_sc, owner, False, sr.loc))

            # Merge tiny column partials over 0..n_strips + run each C_q's epilogue.
            for (_, cm, c_before, c_red, c_after, _), p_list in zip(col_maps, c_parts, strict=True):
              jm_v = Var("rs_mj", I)
              cm_map_sc = Scope("map", owner)
              cm_cl = Cloner({cm.index[0].uid: jm_v}, home=cm_map_sc)
              cm_cl.scopes[id(cm.scope)] = cm_map_sc
              cm_body: list[Stmt] = cm_cl.block(list(c_before))
              cr_v = Var("rs_mc", I)
              cr_sc = Scope("reduce", cm_map_sc)
              cr_body: list[Stmt] = []
              cr_folds: list[ir.Fold] = []
              for f, pb in zip(c_red.folds, p_list, strict=True):
                mv = Var("rs_mv", f.result.type.strong)
                cr_body.append(Assign(mv, Load(pb, iadd(imul(cr_v, d_dim), jm_v))))
                m_res = cm_cl.var(f.result)
                assert f.init is not None
                cr_folds.append(_clone_merge_fold(f, mv, m_res, cm_cl.expr(f.init)))
              cm_body.append(IndexReduce((n_strips,), (cr_v,), cr_body, cr_folds, cr_sc, cm_map_sc, False, c_red.loc))
              cm_body.extend(cm_cl.block(list(c_after)))
              cm_body.append(ReleaseScope(cm_map_sc))
              then_blk.append(IndexMap((d_dim,), (jm_v,), cm_body, cm_map_sc, False, False, cm.loc))

            for pb in part_bufs:
              then_blk.append(ir.Release(pb))

            out.append(If(cmp("le", d_dim, Const(ROW_STREAM_MAX_D, I)), then_blk, else_blk))
            for ps in post_stmts:
              out.append(ps)
              walk_facts.record_stmt(ps)
            any_changed = True
            i = last_idx + 1
            continue

    out.append(s)
    walk_facts.record_stmt(s)
    i += 1

  return out, any_changed


def interchange(fn: ir.Function, options, ctx=None) -> None:
  """PermuteReductions on CPU, and 2D Split-K parallelization of low-occupancy
  axis reductions on GPU targets."""
  if not options.tiling:
    return
  invert_injective_scatters(fn, options, ctx=ctx)
  target = getattr(options, "target", None)
  tw = target.interchange_tile() if target is not None else INTERCHANGE_TILE
  before = tuple(id(s) for s in ir.walk_stmts(fn.body)) if ctx is not None else ()
  if target is not None and not target.prefer_interchange:
    from .analysis import BufferInfo

    binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
    facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
    if not target.supports_float64:
      fn.body[:] = interchange_block(fn.body, pure_defs(fn.body), fn.scope, metal_f64_only=True, tile_width_val=tw)
      if ctx is not None and tuple(id(s) for s in ir.walk_stmts(fn.body)) != before:
        ctx.notify_block_changed()
        before = tuple(id(s) for s in ir.walk_stmts(fn.body))
        binfo = ctx.buffer_info
        facts = ctx.fork_index_facts()
    fn.body[:] = split_gpu_reduce_block(fn.body, pure_defs(fn.body), fn.scope, target, binfo.store_counts, facts)
    if ctx is not None and tuple(id(s) for s in ir.walk_stmts(fn.body)) != before:
      ctx.notify_block_changed()
    return
  if options.fusion:
    binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
    facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
    fn.body[:], rs_changed = _fuse_row_streaming_block(fn.body, fn.scope, binfo, facts, target)
    if rs_changed and ctx is not None:
      ctx.notify_block_changed()
      before = tuple(id(s) for s in ir.walk_stmts(fn.body))
  fn.body[:] = interchange_block(fn.body, pure_defs(fn.body), fn.scope, tile_width_val=tw)
  if ctx is not None and tuple(id(s) for s in ir.walk_stmts(fn.body)) != before:
    ctx.notify_block_changed()


# ---------------------------------------------------------------------------
# tiling and jamming (IndexTile)
# ---------------------------------------------------------------------------


def loop(lp: Loops, start: Expr, stop: Expr, fill, step: Expr = ONE, name: str = "i") -> None:
  v = Var(name, I)
  blk: list = []
  scope = Scope("loop")
  fill(lp.sub(blk, scope), v)
  lp.emit(ForRange(v, start, stop, step, blk, scope))


MAX_CPU_COL_TILE = 256


def tile_size(lp: Loops, length: Expr, itemsize: int, tile_bytes: int, max_cols: int | None = None) -> Expr:
  """How many `j` rows of `length` elements make one tile."""
  budget = max(tile_bytes // max(itemsize, 1), 1)
  rows = idiv(Const(budget, I), imax(length, 1))
  if max_cols is not None:
    rows = imin(rows, Const(max_cols, I))
  whole = imul(idiv(rows, UNROLL_J), UNROLL_J)
  size = lp.tmp(imax(whole, UNROLL_J), "tile")
  if isinstance(size, Const):  # the printed IR says so either way
    v = Var("tile", I)
    lp.emit(Assign(v, size))
    size = v
  return size


def _stage_load_index(st: ir.TileStage) -> Expr | None:
  """Return the global `Load.index` if `st` is a single pure float32 Load."""
  if len(st.index) != 2 or st.buf.type.elt.name != "float32":
    return None
  local_defs: dict[int, Expr] = {}
  for s in st.body:
    if isinstance(s, ir.Comment):
      continue
    if not isinstance(s, Assign):
      return None
    local_defs[s.var.uid] = s.value
  val: Expr = st.value
  for _ in range(8):
    if isinstance(val, ir.Cast) and val.type.name == "float32":
      val = val.arg
    elif isinstance(val, Var) and val.uid in local_defs:
      val = local_defs[val.uid]
    else:
      break
  if not isinstance(val, Load) or val.buf.type.elt.name != "float32":
    return None
  return val.index


def extract_shared_tile_plan(
  s: IndexMap,
  m: Shape,
  shape: tuple[Expr, ...],
  extent: tuple[Expr, ...],
  facts: IndexFacts | None = None,
  target=None,
) -> ir.SharedTilePlan | None:
  """Analyze a map-of-reduction `(s, m)` and extract a general
  `SharedTilePlan` for GPU `__shared__` /
  `threadgroup` block tiling.

  Automatically discovers every maximal pure sub-expression in the inner
  reduction that loads from memory along `(batch..., row, k)`,
  `(batch..., col, k)`, or `(k,)` — including fused prologues like
  `sin(a) @ cos(b)`, `allpairs`, multi-input contractions, and batched 3D+
  matmul — and lifts each into a `TileStage`.
  """
  red = m.reduce
  if not s.parallel or len(shape) < 2 or len(extent) != 1:
    return None
  if red.scope.owned or red.where is not None:
    return None
  if any(isinstance(t, ir.Check) for t in red.body):
    return None

  i_var, j_var = s.index[-2], s.index[-1]
  k_var = red.index[0]
  i_uid, j_uid, k_uid = i_var.uid, j_var.uid, k_var.uid
  k_dim = extent[0]

  all_assigns = [t for t in m.before + red.body if isinstance(t, Assign)]
  def_map: dict[int, Assign] = {t.var.uid: t for t in all_assigns}
  order_map: dict[int, int] = {t.var.uid: idx for idx, t in enumerate(all_assigns)}
  mask_cache: dict[int, tuple[bool, bool, bool, bool, bool]] = {}

  def expr_mask(e: Expr) -> tuple[bool, bool, bool, bool, bool]:
    """Return `(uses_i, uses_j, uses_k, has_load, is_pure)`."""
    if isinstance(e, Var):
      uid = e.uid
      if uid == i_uid:
        return (True, False, False, False, True)
      if uid == j_uid:
        return (False, True, False, False, True)
      if uid == k_uid:
        return (False, False, True, False, True)
      if uid in mask_cache:
        return mask_cache[uid]
      d = def_map.get(uid)
      if d is None:
        return (False, False, False, False, True)
      res = expr_mask(d.value)
      mask_cache[uid] = res
      return res
    if isinstance(e, Const):
      return (False, False, False, False, True)
    if isinstance(e, Load):
      ui, uj, uk, _, p = expr_mask(e.index)
      return (ui, uj, uk, True, p)
    if isinstance(e, ir.Prim):
      ui = uj = uk = hl = False
      p = True
      for a in e.args:
        ai, aj, ak, al, ap = expr_mask(a)
        ui |= ai
        uj |= aj
        uk |= ak
        hl |= al
        p &= ap
      return (ui, uj, uk, hl, p)
    if isinstance(e, ir.Cast):
      return expr_mask(e.arg)
    if isinstance(e, ir.RtCall):
      ui = uj = uk = hl = False
      p = e.pure
      for a in e.args:
        ai, aj, ak, al, ap = expr_mask(a)
        ui |= ai
        uj |= aj
        uk |= ak
        hl |= al
        p &= ap
      return (ui, uj, uk, hl, p)
    return (False, False, False, False, False)

  def stage_side(e: Expr) -> str | None:
    if isinstance(e.type, BufType):
      return None
    ui, uj, uk, hl, p = expr_mask(e)
    if not (p and hl and uk):
      return None
    if ui and not uj:
      return "row"
    if uj and not ui:
      return "col"
    if not ui and not uj:
      return "k"
    return None

  def expr_key(e: Expr):
    if isinstance(e, Var):
      return ("v", e.uid)
    if isinstance(e, Const):
      return ("c", e.value, e.type)
    if isinstance(e, Load):
      return ("l", e.buf.uid, expr_key(e.index))
    if isinstance(e, ir.Prim):
      return ("p", e.op, e.type, tuple(expr_key(a) for a in e.args))
    if isinstance(e, ir.Cast):
      return ("t", e.type, expr_key(e.arg))
    if isinstance(e, ir.RtCall):
      return ("r", e.name, e.type, tuple(expr_key(a) for a in e.args))
    return ("?", id(e))

  def collect_deps(e: Expr, seen: set[int]) -> None:
    for x in ir.walk_expr(e):
      if isinstance(x, Var) and x.uid in def_map and x.uid not in seen:
        seen.add(x.uid)
        collect_deps(def_map[x.uid].value, seen)

  stages: list[ir.TileStage] = []
  stage_sides: list[str] = []
  stage_vars: list[Var] = []
  staged_by_key: dict[object, Var] = {}

  def make_stage(e: Expr, side: str) -> Var:
    ek = (side, expr_key(e))
    existing = staged_by_key.get(ek)
    if existing is not None:
      return existing
    dep_uids: set[int] = set()
    collect_deps(e, dep_uids)
    dep_stmts = [def_map[u] for u in sorted(dep_uids, key=lambda u: order_map[u])]
    st_k = Var("sk", I)
    if side == "row":
      st_i = Var("si", I)
      st_index: tuple[Var, ...] = (st_i, st_k)
      st_shape: tuple[Expr, ...] = (shape[-2], k_dim)
      subst: dict[int, Expr] = {i_uid: st_i, k_uid: st_k}
    elif side == "col":
      st_j = Var("sj", I)
      st_index = (st_j, st_k)
      st_shape = (shape[-1], k_dim)
      subst = {j_uid: st_j, k_uid: st_k}
    else:
      st_index = (st_k,)
      st_shape = (k_dim,)
      subst = {k_uid: st_k}
    cl = Cloner(subst)
    for st in dep_stmts:
      cl.var(st.var)
    st_body = [cl.stmt(st) for st in dep_stmts]
    st_val = cl.expr(e)
    idx = len(stages)
    sbuf = Var(f"sh_{idx}", BufType(e.type.strong))
    svar = Var(f"sv_{idx}", e.type)
    stages.append(ir.TileStage(sbuf, st_shape, st_index, st_body, st_val, Scope("stage")))
    stage_sides.append(side)
    stage_vars.append(svar)
    staged_by_key[ek] = svar
    return svar

  def rewrite_expr(e: Expr) -> Expr:
    side = stage_side(e)
    if side is not None:
      return make_stage(e, side)
    if isinstance(e, ir.Prim):
      return ir.Prim(e.op, tuple(rewrite_expr(a) for a in e.args), e.type)
    if isinstance(e, ir.Cast):
      return ir.Cast(rewrite_expr(e.arg), e.type)
    if isinstance(e, Load):
      return Load(e.buf, rewrite_expr(e.index))
    if isinstance(e, ir.RtCall):
      return ir.RtCall(e.name, tuple(rewrite_expr(a) for a in e.args), e.type, e.pure)
    return e

  # Rewrite only mixed statements in red.body and fold values; single-side assigns
  # are subsumed by maximal staged expressions unless still referenced by mixed code.
  mixed_body: list[ir.Stmt] = []
  emitted_uids: set[int] = set()
  for st in red.body:
    if isinstance(st, ir.Comment):
      continue
    if isinstance(st, Assign) and stage_side(st.value) is not None:
      continue
    if isinstance(st, Assign):
      mixed_body.append(Assign(st.var, rewrite_expr(st.value)))
      emitted_uids.add(st.var.uid)
    else:
      return None

  mixed_folds: list[ir.Fold] = []
  for f in red.folds:
    new_carries = [ir.Carry(c.result, rewrite_expr(c.value), c.a, c.b, c.combined) for c in f.carries]
    mixed_folds.append(
      ir.Fold(f.result, rewrite_expr(f.value), f.a, f.b, f.combine, f.combined, f.init, f.op, f.empty, new_carries)
    )

  if "row" not in stage_sides or "col" not in stage_sides:
    return None

  # Collect uniform (i,j,k-invariant, load-free) checks from m.before; reject any non-uniform ones
  pre_checks: list[ir.Check] = []
  local_uids = set(def_map) | {i_uid, j_uid, k_uid}
  for t in m.before:
    if isinstance(t, ir.Check):
      for e in (t.cond, *t.args):
        ui, uj, uk, hl, p = expr_mask(e)
        if ui or uj or uk or hl or not p or any(isinstance(x, Var) and x.uid in local_uids for x in ir.walk_expr(e)):
          return None
      pre_checks.append(t)

  # Pull in any remaining non-staged local Assigns from m.before + red.body still
  # referenced by mixed_body / mixed_folds (e.g. a non-k invariant or 3D mixed load).
  needed: set[int] = set()
  for st in mixed_body:
    for e in ir.stmt_exprs(st):
      collect_deps(e, needed)
  for f in mixed_folds:
    collect_deps(f.value, needed)
    for c in f.carries:
      collect_deps(c.value, needed)
  prefix_deps = [def_map[u] for u in sorted(needed - emitted_uids, key=lambda u: order_map[u])]
  full_mixed_body = prefix_deps + mixed_body
  has_mixed_loads = any(
    isinstance(x, Load) for st in full_mixed_body for e in ir.stmt_exprs(st) for x in ir.walk_expr(e)
  ) or any(
    isinstance(x, Load) for f in mixed_folds for e in (f.value, *(c.value for c in f.carries)) for x in ir.walk_expr(e)
  )
  dim_hints = None
  stage_align4: tuple[tuple[bool, bool], ...] = ()
  if facts is not None and target is not None and target.is_gpu and facts.has_dim_facts():
    m_info = facts.require_dim_info(s.shape[-2])
    n_info = facts.require_dim_info(s.shape[-1])
    k_info = facts.require_dim_info(m.extent[0])
    dim_hints = (m_info, n_info, k_info)
    align_pairs: list[tuple[bool, bool]] = []
    for st in stages:
      raw_idx = _stage_load_index(st)
      if raw_idx is None:
        align_pairs.append((False, False))
      else:
        a0 = facts.stage_index_div4(st.body, raw_idx, st.index[0], st.index[1])
        a1 = facts.stage_index_div4(st.body, raw_idx, st.index[1], st.index[0])
        align_pairs.append((a0, a1))
    stage_align4 = tuple(align_pairs)
  return ir.SharedTilePlan(
    shape=shape,
    index=s.index,
    before=list(m.before),
    reduce=ir.IndexReduce(extent, red.index, red.body, red.folds, red.scope, red.home, False, red.loc),
    after=list(m.after),
    stages=stages,
    stage_sides=tuple(stage_sides),
    stage_vars=tuple(stage_vars),
    mixed_body=full_mixed_body,
    mixed_folds=mixed_folds,
    has_mixed_loads=has_mixed_loads,
    pre_checks=pre_checks,
    dim_hints=dim_hints,
    stage_align4=stage_align4,
  )


def _has_unit_k_load(stmts: list[ir.Stmt], extra_exprs: list[Expr], k_uid: int, local_defs: dict[int, Expr]) -> bool:
  """True when at least one global Load in `stmts` / `extra_exprs` has unit stride along `k_uid`."""

  def _has_unit_k(e: Expr, depth: int = 10) -> bool:
    if depth <= 0:
      return False
    if isinstance(e, Var):
      if e.uid == k_uid:
        return True
      if e.uid in local_defs:
        return _has_unit_k(local_defs[e.uid], depth - 1)
      return False
    if isinstance(e, ir.Prim):
      if e.op in ("add", "sub"):
        return any(_has_unit_k(a, depth - 1) for a in e.args)
      if e.op == "mul" and len(e.args) == 2:
        a, b = e.args
        if isinstance(a, Const) and a.value == 1:
          return _has_unit_k(b, depth - 1)
        if isinstance(b, Const) and b.value == 1:
          return _has_unit_k(a, depth - 1)
    return False

  for st in stmts:
    for e in ir.stmt_exprs(st):
      for x in ir.walk_expr(e):
        if isinstance(x, Load) and _has_unit_k(x.index):
          return True
  for e in extra_exprs:
    for x in ir.walk_expr(e):
      if isinstance(x, Load) and _has_unit_k(x.index):
        return True
  return False


def _has_strided_k_unit_outer_load(
  stmts: list[ir.Stmt], extra_exprs: list[Expr], k_uid: int, outer_uid: int, local_defs: dict[int, Expr]
) -> bool:
  """True when a global Load has unit stride along `outer_uid` and non-unit
  stride along `k_uid` (e.g. column reduction `C[k * N + j]` along `k`),
  where 1-warp-per-row would suffer stride-N uncoalesced memory transactions."""

  def _has_unit_var(e: Expr, target_uid: int, depth: int = 10) -> bool:
    if depth <= 0:
      return False
    if isinstance(e, Var):
      if e.uid == target_uid:
        return True
      if e.uid in local_defs:
        return _has_unit_var(local_defs[e.uid], target_uid, depth - 1)
      return False
    if isinstance(e, ir.Prim):
      if e.op in ("add", "sub"):
        return any(_has_unit_var(a, target_uid, depth - 1) for a in e.args)
      if e.op == "mul" and len(e.args) == 2:
        a, b = e.args
        if isinstance(a, Const) and a.value == 1:
          return _has_unit_var(b, target_uid, depth - 1)
        if isinstance(b, Const) and b.value == 1:
          return _has_unit_var(a, target_uid, depth - 1)
    return False

  def _uses_var(e: Expr, target_uid: int, depth: int = 10) -> bool:
    if depth <= 0:
      return False
    if isinstance(e, Var):
      if e.uid == target_uid:
        return True
      if e.uid in local_defs:
        return _uses_var(local_defs[e.uid], target_uid, depth - 1)
      return False
    if isinstance(e, ir.Prim):
      return any(_uses_var(a, target_uid, depth - 1) for a in e.args)
    if isinstance(e, ir.Cast):
      return _uses_var(e.arg, target_uid, depth - 1)
    return False

  def _is_col_load(idx: Expr) -> bool:
    return _has_unit_var(idx, outer_uid) and _uses_var(idx, k_uid) and not _has_unit_var(idx, k_uid)

  for st in stmts:
    for e in ir.stmt_exprs(st):
      for x in ir.walk_expr(e):
        if isinstance(x, Load) and _is_col_load(x.index):
          return True
  for e in extra_exprs:
    for x in ir.walk_expr(e):
      if isinstance(x, Load) and _is_col_load(x.index):
        return True
  return False


def _column_reduce_plan(s: IndexMap, target=None) -> ir.ColumnReducePlan | None:
  """Tile the retained unit-stride axis and distribute the reduced axes over lanes."""
  if not s.parallel or s.ordered or s.scope.owned or len(s.shape) != 1 or not isinstance(s.shape[0], (Const, Var)):
    return None
  body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  reductions = [i for i, t in enumerate(body) if isinstance(t, IndexReduce)]
  if len(reductions) != 1:
    return None
  i = reductions[0]
  red = body[i]
  before, after = body[:i], body[i + 1 :]
  if len(red.shape) < 1 or red.scope.owned or red.pre or red.where is not None or not red.folds:
    return None
  if not all(isinstance(d, (Const, Var)) for d in red.shape):
    return None
  infos = [analyze_fold_monoid(f, red_indices=red.index, red_shape=red.shape, red_body=red.body) for f in red.folds]
  if not all(info.associative and (info.commutative or info.is_witnessed_arg) for info in infos):
    return None
  if sum(info.n_state_regs for info in infos) > MAX_MONOID_STATE_REGS:
    return None
  supports_f64 = True if target is None else bool(getattr(target, "supports_float64", True))
  for f in red.folds:
    for t in _fold_state_types(f):
      if t.name not in GPU_REDUCE_SCALAR_TYPES:
        return None
      if not supports_f64 and t.name == "float64":
        return None
  if not all(isinstance(t, (Assign, ir.Check, ir.Comment)) for t in (*before, *red.body)):
    return None
  if not all(isinstance(t, (Assign, Store, ir.Comment)) for t in after):
    return None
  if any(
    isinstance(x, RtCall) for stmt in (*before, *red.body, *after) for e in ir.stmt_exprs(stmt) for x in ir.walk_expr(e)
  ):
    return None
  defs = {t.var.uid: t.value for t in (*before, *red.body) if isinstance(t, Assign)}
  fold_vals = [e for f in red.folds for e in (f.value, *(cy.value for cy in f.carries))]
  if not _has_unit_k_load(red.body, fold_vals, s.index[0].uid, defs):
    return None
  # Kernel parameters describe the domain before any per-output computation.
  bound = {s.index[0].uid, *(t.var.uid for t in before if isinstance(t, Assign))}
  if any(isinstance(d, Var) and d.uid in bound for d in red.shape):
    return None
  return ir.ColumnReducePlan(s.shape[0], s.index[0], before, red, after)


def _is_i64_type(t) -> bool:
  return not isinstance(t, BufType) and getattr(t, "name", None) == "int64"


def _address_polynomial(expr, mutable):
  return all(
    _is_i64_type(x.type)
    and (
      isinstance(x, Const)
      or isinstance(x, Var)
      and x.uid not in mutable
      or isinstance(x, ir.Prim)
      and x.op in ("add", "sub", "mul", "neg")
    )
    for x in ir.walk_expr(expr)
  )


def _record_address(facts, s, mutable):
  if isinstance(s, Assign) and s.var.uid not in mutable and _address_polynomial(s.value, mutable):
    facts.record_stmt(s)
  elif isinstance(s, ir.Check) and isinstance(s.cond, ir.Prim) and s.cond.op == "eq":
    if all(_address_polynomial(a, mutable) for a in s.cond.args):
      facts.record_stmt(s)


def _pointwise_key(value, defs, facts, flat, mutable, depth=0):
  """Compare scalar expressions across two bijections onto the same flat domain."""
  if depth > 36 or isinstance(value, Var) and value.uid in mutable:
    return None
  if isinstance(value, Var):
    expr = defs.get(value.uid)
    return ("var", value.uid) if expr is None else _pointwise_key(expr, defs, facts, flat, mutable, depth + 1)
  if isinstance(value, Const):
    return ("const", value.type, repr(value.value))
  if isinstance(value, Load):
    if _address_polynomial(value.index, mutable):
      offset = facts.affine(value.index).add(facts.affine(flat), -1)
      return ("load", value.buf.uid, offset.terms)
    return None
  if isinstance(value, (ir.Prim, ir.Cast)):
    args = [_pointwise_key(x, defs, facts, flat, mutable, depth + 1) for x in ir.children(value)]
    if None not in args:
      return (getattr(value, "op", "cast"), value.type, *args)
  return None


def _store_fold_input(plan, point_map, facts, mutable):
  """Emit a matching full-size map output alongside a projected reduction."""
  red = plan.reduce
  if point_map.ordered or point_map.scope.owned:
    return False
  body = [
    s
    for s in point_map.body
    if not (isinstance(s, ir.Comment) or isinstance(s, ir.ReleaseScope) and s.scope is point_map.scope)
  ]
  if not body or not isinstance(body[-1], Store) or not all(isinstance(s, Assign) for s in body[:-1]):
    return False
  store = body[-1]
  if store.atomic:
    return False
  reduce_shape = (*red.shape, plan.columns)
  if not all(_address_polynomial(d, mutable) for d in (*reduce_shape, *point_map.shape)):
    return False
  if not facts.same_expr(iprod(reduce_shape), iprod(point_map.shape)):
    return False
  rf, mf = facts.fork(), facts.fork()
  rp = [*plan.before, *red.body]
  if any(isinstance(t, ir.Check) for t in rp):
    return False
  for inner, stmts in ((rf, rp), (mf, body[:-1])):
    for stmt in stmts:
      _record_address(inner, stmt, mutable)
  rflat = row_major_index((*red.index, plan.column_index), reduce_shape)
  mflat = row_major_index(point_map.index, point_map.shape)
  if not _address_polynomial(store.index, mutable) or not mf.same_expr(store.index, mflat):
    return False
  mdefs = {s.var.uid: s.value for s in body[:-1]}
  rdefs = {s.var.uid: s.value for s in rp if isinstance(s, Assign)}
  signature = _pointwise_key(store.value, mdefs, mf, mflat, mutable)
  if signature is None:
    return False
  for fold in red.folds:
    if signature == _pointwise_key(fold.value, rdefs, rf, rflat, mutable):
      red.body.append(Store(store.buf, rflat, fold.value))
      return True
  return False


def _share_projected_traversals(fn, info: BufferInfo | None = None):
  # Only fresh allocations and pure SSA size calculations may separate the
  # two maps. Every written buffer must be local and disjoint from peer reads.
  if not any(isinstance(s, IndexMap) and s.column_reduce is not None for s in fn.body):
    return
  if info is None:
    info = BufferInfo.analyze(fn)
  facts = IndexFacts()
  counts = Counter(v.uid for s in ir.walk_stmts(fn.body) for v in ir.stmt_defs(s))
  mutable = {uid for uid, count in counts.items() if count > 1}
  block = fn.body
  i = 0
  while i < len(block):
    stmt = block[i]
    _record_address(facts, stmt, mutable)
    i += 1
    if not isinstance(stmt, IndexMap):
      continue
    j = i
    while j < len(block):
      other = block[j]
      if not (
        isinstance(other, Alloc)
        or isinstance(other, Assign)
        and _is_i64_type(other.var.type)
        and other.var.uid not in mutable
      ):
        break
      if any(isinstance(x, (Load, RtCall)) for e in ir.stmt_exprs(other) for x in ir.walk_expr(e)):
        break
      j += 1
    if j >= len(block) or not isinstance(block[j], IndexMap):
      continue
    second = block[j]
    reduce_map, point_map = (stmt, second) if stmt.column_reduce else (second, stmt)
    if reduce_map.column_reduce is None or point_map.column_reduce is not None:
      continue
    red_reads, red_writes = buffer_accesses(reduce_map.body)
    reads, writes = buffer_accesses(point_map.body)
    if not (red_writes | writes) <= info.local_allocs:
      continue
    if info.may_alias(red_reads | red_writes, writes) or info.may_alias(reads, red_writes):
      continue
    if any(isinstance(x, RtCall) for s in point_map.body for e in ir.stmt_exprs(s) for x in ir.walk_expr(e)):
      continue
    scoped = facts.fork()
    for other in block[i:j]:
      _record_address(scoped, other, mutable)
    if _store_fold_input(reduce_map.column_reduce, point_map, scoped, mutable):
      block[i - 1 : j + 1] = [*block[i:j], reduce_map]
      facts = scoped
      i = j


def tile_projected_reductions(fn: ir.Function, options, ctx=None) -> None:
  target = getattr(options, "target", None)
  if not options.tiling or "tiling" in getattr(options, "skip", ()) or target is None or target.kind != "cuda":
    return
  before = tuple(id(s) for s in ir.walk_stmts(fn.body)) if ctx is not None else ()
  info = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
  defs = pure_defs(fn.body)

  has_col_reduce = False

  def visit(block):
    nonlocal has_col_reduce
    allocs = {stmt.var.uid: stmt for stmt in block if isinstance(stmt, Alloc)}
    for stmt in block:
      if isinstance(stmt, IndexMap):
        plan = _column_reduce_plan(stmt, target=target)
        stmt.column_reduce = plan
        if plan is not None:
          has_col_reduce = True
          m = match(stmt, defs, min_rank=1)
          if m is not None:
            stores = _match_atomic_add_after(m, plan.reduce.folds, allocs, info.store_counts)
            if stores and all(t.index is plan.column_index for t, _ in stores):
              sm_count = max(1, target.num_compute_units)
              plan.partitions = 64 if sm_count >= 64 else (16 if sm_count >= 16 else 8)
              if isinstance(plan.columns, Const) and all(isinstance(d, Const) for d in plan.reduce.shape):
                # Eight warps cover 32 adjacent columns. Keep several blocks
                # per SM available, with enough rows per block to amortize the atomic.
                column_tiles = max(1, (int(plan.columns.value) + 31) // 32)
                rows = math.prod(int(d.value) for d in plan.reduce.shape)
                saturation = (sm_count * 8 + column_tiles - 1) // column_tiles
                plan.partitions = max(1, min(saturation, (rows + 63) // 64))
              for t, _ in stores:
                allocs[t.buf.uid].zero = True
      for nested in ir.sub_blocks(stmt):
        visit(nested)

  visit(fn.body)
  if has_col_reduce:
    _share_projected_traversals(fn, info=info)
  if ctx is not None and tuple(id(s) for s in ir.walk_stmts(fn.body)) != before:
    ctx.notify_block_changed()


def extract_warp_row_pipeline_plan(
  s: IndexMap, defs: dict[int, Expr], target, facts: IndexFacts | None = None
) -> ir.WarpRowReducePlan | None:
  """Return a GPU 1-warp/simdgroup-per-row coalesced plan when `s` is a
  non-contraction `IndexMap` containing 1+ sequential contiguous
  `IndexReduce` stages over the same inner domain (1-D or flattened multi-axis
  such as GroupNorm over `(C//G, H, W)` or 2-D LayerNorm) plus an optional
  trailing `IndexMap` epilogue over that domain."""
  from .analysis import IndexFacts

  if not _target_supports_warp_reduce(target):
    return None
  if not isinstance(s, IndexMap) or not s.parallel or s.ordered or s.scope.owned:
    return None
  body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  if not body:
    return None

  local_facts = IndexFacts(defs) if facts is None else facts.fork()
  for t in body:
    local_facts.record_stmt(t)

  supports_f64 = bool(getattr(target, "supports_float64", True))

  # Split body into sequential [before_i, IndexReduce_i, after_i] stages + optional trailing IndexMap epilogue
  epilogue: IndexMap | None = None
  if isinstance(body[-1], IndexMap):
    ep = body[-1]
    if ep.ordered or ep.scope.owned or len(ep.shape) < 1:
      return None
    if any(isinstance(t, (IndexMap, IndexReduce, ir.Check, ir.ForRange, ir.While)) for t in ir.walk_stmts(ep.body)):
      return None
    epilogue = ep
    body = body[:-1]

  red_positions = [i for i, t in enumerate(body) if isinstance(t, IndexReduce)]
  if not red_positions:
    return None

  first_shape: tuple[Expr, ...] | None = None
  k_dim: Expr | None = None
  raw_stages: list[tuple[list[ir.Stmt], IndexReduce, list[ir.Stmt]]] = []
  prev_end = 0
  for idx_pos, pos in enumerate(red_positions):
    red = body[pos]
    assert isinstance(red, IndexReduce)
    if red.scope.owned or len(red.shape) < 1 or red.pre or red.where is not None or not red.folds:
      return None
    infos = [analyze_fold_monoid(f, red_indices=red.index, red_shape=red.shape, red_body=red.body) for f in red.folds]
    if not all(info.associative for info in infos):
      return None
    if sum(info.n_state_regs for info in infos) > MAX_MONOID_STATE_REGS:
      return None
    for f in red.folds:
      for t in _fold_state_types(f):
        if t.name not in GPU_REDUCE_SCALAR_TYPES:
          return None
        if not supports_f64 and t.name == "float64":
          return None
    if first_shape is None:
      first_shape = red.shape
      k_dim = red.shape[0] if len(red.shape) == 1 else iprod(red.shape)
    elif not _same_domain(first_shape, red.shape, local_facts):
      return None
    nxt_pos = red_positions[idx_pos + 1] if idx_pos + 1 < len(red_positions) else len(body)
    before = body[prev_end:pos] if idx_pos == 0 else []
    after = body[pos + 1 : nxt_pos]
    prev_end = nxt_pos
    if not all(isinstance(t, (Assign, ir.Comment)) for t in before):
      return None

    def _is_pure_inner_reduce(st: ir.Stmt) -> bool:
      if not isinstance(st, IndexReduce):
        return False
      if st.scope.owned or st.pre or st.where is not None or not st.folds:
        return False
      if any(f.empty is not None for f in st.folds):
        return False
      if not all(isinstance(b, (Assign, ir.Comment)) for b in st.body):
        return False
      return not any(isinstance(sub, (ir.Store, ir.Check, ir.Alloc, ir.IndexScatter)) for sub in ir.walk_stmts(st.body))

    if not all(isinstance(t, (Assign, ir.Comment)) or _is_pure_inner_reduce(t) for t in red.body):
      return None
    if any(isinstance(t, (IndexMap, IndexReduce, ir.Check, ir.ForRange, ir.While)) for t in ir.walk_stmts(after)):
      return None
    if any(isinstance(t, (ir.Store, ir.IndexScatter)) for t in ir.walk_stmts(before)):
      return None
    local_defs = {t.var.uid: t.value for t in (*before, *red.body) if isinstance(t, Assign)}
    fold_vals = [e for f in red.folds for e in (f.value, *(cy.value for cy in f.carries))]
    if not _has_unit_k_load(red.body, fold_vals, red.index[-1].uid, local_defs):
      return None
    if s.index and _has_strided_k_unit_outer_load(red.body, fold_vals, red.index[-1].uid, s.index[-1].uid, local_defs):
      return None
    raw_stages.append((before, red, after))

  assert first_shape is not None and k_dim is not None
  if epilogue is not None and not _same_domain(first_shape, epilogue.shape, local_facts):
    return None
  if isinstance(k_dim, Const) and int(k_dim.value) < 16:
    return None

  # Determine which scalar variables defined in stage i's `after` (or fold / carry results)
  # are read by later stages or the epilogue, so lane 0 broadcasts them to all 32 lanes.
  stages: list[ir.WarpRowStage] = []
  for si, (before, red, after) in enumerate(raw_stages):
    later_stmts: list[ir.Stmt] = []
    for sj in range(si + 1, len(raw_stages)):
      later_stmts.extend(raw_stages[sj][0])
      later_stmts.append(raw_stages[sj][1])
      later_stmts.extend(raw_stages[sj][2])
    if epilogue is not None:
      later_stmts.append(epilogue)
    later_used: set[int] = set()
    for st in ir.walk_stmts(later_stmts):
      for e in ir.stmt_exprs(st):
        for x in ir.walk_expr(e):
          if isinstance(x, Var):
            later_used.add(x.uid)
    bcast: list[Var] = []
    seen_b: set[int] = set()
    for f in red.folds:
      if f.result.uid in later_used and f.result.uid not in seen_b:
        bcast.append(f.result)
        seen_b.add(f.result.uid)
      for cy in f.carries:
        if cy.result.uid in later_used and cy.result.uid not in seen_b:
          bcast.append(cy.result)
          seen_b.add(cy.result.uid)
    for t in after:
      if (
        isinstance(t, Assign)
        and not isinstance(t.var.type, BufType)
        and t.var.uid in later_used
        and t.var.uid not in seen_b
      ):
        bcast.append(t.var)
        seen_b.add(t.var.uid)
    stages.append(ir.WarpRowStage(before=list(before), reduce=red, after=list(after), broadcast_vars=bcast))

  dim_hints = None
  if facts is not None and facts.has_dim_facts():
    n_info = local_facts.require_dim_info(s.shape[-1])
    k_info = local_facts.require_dim_info(k_dim)
    dim_hints = (n_info, k_info)
  return ir.WarpRowReducePlan(
    shape=s.shape,
    index=s.index,
    k_dim=k_dim,
    stages=stages,
    epilogue=epilogue,
    dim_hints=dim_hints,
  )


def extract_warp_reduce_plan(s: IndexMap, m: Shape, target) -> ir.WarpRowReducePlan | None:
  """Return a CUDA 1-warp-per-row coalesced reduction plan when `s` is a
  non-contraction GPU `IndexMap` wrapping a 1-D contiguous associative
  `IndexReduce` (e.g. LayerNorm `mu`/`var`/`g_mean`+`gx_mean`,
  softmax `max`/`sum`, or FlashAttention `D_i`)."""
  return extract_warp_row_pipeline_plan(s, {}, target)


def _choose_cpu_tile_axes(s: IndexMap, m: Shape) -> tuple[int, int]:
  """Choose the two outer axes `(m_ax, n_ax)` for CPU cache + register tiling.

  For rank-2 maps this is always `(0, 1)`. For higher-rank contractions where a
  batch axis is not leading (e.g. `einsum("bpi,poi->bpo", patches, w)` where `p`
  appears in both operands while `b` and `o` each index only one operand), picking
  the two single-operand axes gives true outer-product register reuse across the jammed
  micro-tile instead of jamming a batch axis with zero reuse.
  """
  rank = len(s.shape)
  if rank <= 2:
    return rank - 2, rank - 1
  idx_pos = {v.uid: k for k, v in enumerate(s.index)}
  local_defs: dict[int, Expr] = {}
  for st in (*m.before, *m.reduce.body):
    if isinstance(st, Assign) and not isinstance(st.var.type, ir.BufType):
      local_defs[st.var.uid] = st.value

  def _axis_deps(expr: Expr, seen: set[int] | None = None) -> set[int]:
    out_ax: set[int] = set()
    vis = set() if seen is None else seen
    for x in ir.walk_expr(expr):
      if isinstance(x, Var):
        if x.uid in idx_pos:
          out_ax.add(idx_pos[x.uid])
        elif x.uid in local_defs and x.uid not in vis:
          vis.add(x.uid)
          out_ax.update(_axis_deps(local_defs[x.uid], vis))
    return out_ax

  buf_axes: dict[int, set[int]] = {}
  for st in (*m.reduce.body,):
    for e in ir.stmt_exprs(st):
      for x in ir.walk_expr(e):
        if isinstance(x, Load) and isinstance(x.buf, Var):
          buf_axes.setdefault(x.buf.uid, set()).update(_axis_deps(x.index))
  for f in m.reduce.folds:
    for ex in (f.value, *(c.value for c in f.carries)):
      for x in ir.walk_expr(ex):
        if isinstance(x, Load) and isinstance(x.buf, Var):
          buf_axes.setdefault(x.buf.uid, set()).update(_axis_deps(x.index))

  if len(buf_axes) < 2:
    return rank - 2, rank - 1

  # Map each outer axis to the set of distinct loaded buffers that depend on it
  axis_bufs: dict[int, set[int]] = {k: set() for k in range(rank)}
  for buid, axes in buf_axes.items():
    for ax in axes:
      axis_bufs[ax].add(buid)

  # Pick single-operand axes (axes indexing exactly 1 buffer), preferring innermost per buffer
  priv_by_buf: dict[int, int] = {}
  for ax in range(rank):
    if len(axis_bufs[ax]) == 1:
      buid = next(iter(axis_bufs[ax]))
      priv_by_buf[buid] = ax  # keeps rightmost (most contiguous) axis per buffer
  if len(priv_by_buf) >= 2:
    # Prefer the two innermost distinct-buffer private axes
    chosen = sorted(priv_by_buf.values())[-2:]
    return chosen[0], chosen[1]
  return rank - 2, rank - 1


def _has_2d_contraction_reuse(s: IndexMap, m: Shape, m_ax: int = -2, n_ax: int = -1) -> bool:
  """True iff `m.reduce` has at least one `Load` depending on `s.index[m_ax]` without
  `s.index[n_ax]`, or `s.index[n_ax]` without `s.index[m_ax]` (classic 2-D matrix / pairwise
  data reuse). Pure row reductions over a `(B, T, C)` tensor (e.g. LayerNorm / RMSNorm /
  Softmax) access `x[b, t, c]` depending on both `b` and `t`, so 32x32 CPU cache-tiling
  adds overhead with zero spatial reuse."""
  if len(s.index) < 2:
    return False
  i_uid = s.index[m_ax].uid
  j_uid = s.index[n_ax].uid
  local_deps: dict[int, set[int]] = {i_uid: {i_uid}, j_uid: {j_uid}}
  for st in ir.walk_stmts(s.body):
    if isinstance(st, ir.Assign):
      deps: set[int] = set()
      for x in ir.walk_expr(st.value):
        if isinstance(x, Var):
          deps |= local_deps.get(x.uid, set())
      if deps:
        local_deps[st.var.uid] = deps
  for st in ir.walk_stmts([m.reduce]):
    for e in ir.stmt_exprs(st):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load):
          idx_deps: set[int] = set()
          for u in ir.walk_expr(x.index):
            if isinstance(u, Var):
              idx_deps |= local_deps.get(u.uid, set())
          has_i = i_uid in idx_deps
          has_j = j_uid in idx_deps
          if has_i != has_j:
            return True
  return False


def tiled(
  s: IndexMap,
  m: Shape,
  defs: dict[int, Expr],
  owner: Scope,
  tile_bytes: int,
  target=None,
  facts: IndexFacts | None = None,
  in_parallel: bool = False,
) -> list:
  """Rewrite a matmul-shaped `IndexMap` into nested `IndexTile`
  operators: an outer L2 `level="cache"` tile over rows and columns wrapping
  an inner `level="register"` micro-tile (`UNROLL_I x UNROLL_J`), with an
  optional `SharedTilePlan` for GPU shared-memory
  block tiling."""
  out: list = []
  lp = Loops(out, defs, owner)
  rank = len(s.shape)
  shape = tuple(lp.tmp(d, "n") for d in s.shape)
  extent = tuple(lp.tmp(d, "k") for d in m.extent)
  length = lp.tmp(iprod(extent), "len")
  itemsize = m.reduce.folds[0].a.type.bits // 8
  shared_plan = extract_shared_tile_plan(s, m, shape, extent, facts=facts, target=target)
  if target is not None and target.is_gpu and shared_plan is None:
    # On GPU, never wrap a non-contraction map-of-reduction (e.g. LayerNorm / Softmax)
    # in a CPU cache-tile loop: that would collapse thousands of parallel GPU threads
    # into a handful of serial 32x32 cache-tile threads.
    if target.supports_float64 or not any(t.name == "float64" for f in m.reduce.folds for t in _fold_state_types(f)):
      wp = extract_warp_row_pipeline_plan(s, defs, target, facts=facts)
      if wp is not None:
        s.warp_reduce = wp
      return [s]
  m_ax, n_ax = _choose_cpu_tile_axes(s, m) if shared_plan is None else (rank - 2, rank - 1)
  if target is None or not target.is_gpu:
    if not _has_2d_contraction_reuse(s, m, m_ax, n_ax):
      # Pure row reduction over (B, T, C) with zero cross-(B, T) spatial reuse: keep as a
      # clean contiguous row-wise IndexMap so CPU lowers it to SIMD L1-resident row loops.
      return [s]
    # Skip CPU cache/register tiling when a statically bounded contraction dimension
    # cannot execute even a single UNROLL_I x UNROLL_J micro-tile (or is a tiny
    # sequential inner matmul inside an already-parallel map, e.g. 3x3 Kabsch SVD).
    m_dim_e, n_dim_e = s.shape[m_ax], s.shape[n_ax]
    if facts is not None:
      m_info, m_deps = facts.dim_info(m_dim_e)
      n_info, n_deps = facts.dim_info(n_dim_e)
      m_hi, n_hi = m_info.hi, n_info.hi
    else:
      m_hi = int(m_dim_e.value) if isinstance(m_dim_e, Const) else None
      n_hi = int(n_dim_e.value) if isinstance(n_dim_e, Const) else None
      m_deps = n_deps = frozenset()
    if m_hi is not None and m_hi < UNROLL_I:
      if facts is not None and m_deps:
        facts.commit_range_guards(m_dim_e, m_deps, hi_lt=UNROLL_I)
      return [s]
    if n_hi is not None and n_hi < UNROLL_J:
      if facts is not None and n_deps:
        facts.commit_range_guards(n_dim_e, n_deps, hi_lt=UNROLL_J)
      return [s]
    if in_parallel and not s.parallel and m_hi is not None and n_hi is not None and m_hi * n_hi <= 64:
      if facts is not None and (m_deps or n_deps):
        facts.commit_range_guards(ops.imul(m_dim_e, n_dim_e), m_deps | n_deps, hi_le=64)
      return [s]
  col_tile = tile_size(
    lp,
    length,
    itemsize,
    tile_bytes,
    max_cols=None if (target is not None and target.is_gpu) else MAX_CPU_COL_TILE,
  )
  unroll_i = 4 if (shared_plan is None and itemsize <= 4 and (m_ax, n_ax) != (rank - 2, rank - 1)) else UNROLL_I

  # Outer cache tile: step batch axes 1-by-1, tile m_ax by ROW_TILE and n_ax by col_tile
  cache_tile_list: list[Expr | None] = [ONE] * rank
  cache_tile_list[m_ax] = Const(ROW_TILE, I)
  cache_tile_list[n_ax] = col_tile
  cache_tile_shape: tuple[Expr | None, ...] = tuple(cache_tile_list)
  cache_origin = tuple(Var("t0", I) for _ in range(rank))
  cache_extent = tuple(Var("te", I) for _ in range(rank))

  # Inner register micro-tile over the cache tile's clamped extent
  reg_tile_list: list[Expr | None] = [None] * rank
  reg_tile_list[m_ax] = Const(unroll_i, I)
  reg_tile_list[n_ax] = Const(UNROLL_J, I)
  reg_tile_shape: tuple[Expr | None, ...] = tuple(reg_tile_list)
  reg_origin = tuple(Var("r0", I) for _ in range(rank))
  reg_extent = tuple(Var("re", I) for _ in range(rank))

  # Single-element IndexMap inside the register tile (coords = cache_origin + reg_origin + elem_idx)
  elem_index = tuple(Var("u", I) for _ in range(rank))
  subst = {v.uid: iadd(iadd(co, ro), u) for v, co, ro, u in zip(s.index, cache_origin, reg_origin, elem_index)}
  cloner = Cloner(subst)
  elem_body = cloner.block(m.before + [m.reduce] + m.after)
  elem_scope = Scope("loop")
  elem_body.append(ir.ReleaseScope(elem_scope))
  elem_map = IndexMap(reg_extent, elem_index, elem_body, elem_scope, False, False, s.loc)

  reg_scope = Scope("loop")
  reg_tile = IndexTile(
    cache_extent,
    reg_tile_shape,
    reg_origin,
    reg_extent,
    [],
    [elem_map, ir.ReleaseScope(reg_scope)],
    reg_scope,
    level="register",
    parallel=False,
    loc=s.loc,
  )
  cache_scope = Scope("loop")
  cache_tile = IndexTile(
    shape,
    cache_tile_shape,
    cache_origin,
    cache_extent,
    [],
    [reg_tile, ir.ReleaseScope(cache_scope)],
    cache_scope,
    level="cache",
    parallel=s.parallel,
    loc=s.loc,
    shared_tile=shared_plan,
  )
  out.append(cache_tile)
  return out


def split_dense_epilogue(s, m, defs, owner, tile_bytes, target, facts, allocations):
  """Trade an intermediate for a library contraction and a parallel pointwise map.

  The extra write and read cost eight bytes per output. A long float32
  contraction can amortize that traffic and an extra launch. Keep short
  folds, indirect inputs and potentially observable stores inside the tile.
  """
  if len(m.extent) != 1 or len(m.reduce.folds) != 1 or facts is None:
    return None
  depth_rng = facts.dim_info(m.extent[0])[0]
  elem_rngs = [facts.dim_info(d)[0] for d in s.shape]
  depth = depth_rng.lo
  elements = math.prod(r.lo for r in elem_rngs)
  # Any non-additive floating-point epilogue (e.g. activations or custom user
  # nonlinearities) cannot be fused into a dense library contraction epilogue;
  # split dynamically shaped contractions unless statically proven small.
  has_nonlinear_epilogue = any(
    isinstance(x, ir.Prim) and isinstance(x.type, ScalarType) and x.type.is_float and x.op != "add"
    for t in m.after
    for e in ir.stmt_exprs(t)
    for x in ir.walk_expr(e)
  )
  # When tensor_cores=False (FP32 exact), cuBLASLt already fuses pure additive
  # bias/residual epilogues directly without splitting; only split nonlinear
  # floating-point epilogues that cuBLASLt cannot absorb.
  if not target.tensor_cores and not has_nonlinear_epilogue:
    return None
  if depth < 256 or elements < 65536:
    if not has_nonlinear_epilogue:
      return None
    if (depth_rng.hi is not None and depth_rng.hi < 256) or (
      all(r.hi is not None for r in elem_rngs) and math.prod(r.hi for r in elem_rngs) < 65536
    ):
      return None
  stores = [t for t in m.after if isinstance(t, Store)]
  if len(stores) != 1 or stores[0].atomic is not None or stores[0].buf.uid not in allocations:
    return None
  fold = m.reduce.folds[0]
  if isinstance(stores[0].value, Var) and stores[0].value.uid == fold.result.uid:
    return None
  if any(not isinstance(t, (Assign, Store, ir.Comment)) for t in (*m.before, *m.after)):
    return None
  if any(not is_pure_expr(e) for t in (*m.before, *m.after) for e in ir.stmt_exprs(t)):
    return None
  reads, _ = buffer_accesses([s])
  if stores[0].buf.uid in reads:
    return None
  plan = extract_shared_tile_plan(s, m, s.shape, m.extent, target=target)
  if plan is None or plan.pre_checks or match_matrix_unit_plan(plan) is None:
    return None
  # Transformed, indirect or combined stage loads need the custom tile.
  for stage in plan.stages:
    stage_defs = {t.var.uid: t.value for t in stage.body if isinstance(t, Assign)}
    value = stage.value
    while isinstance(value, Var) and value.uid in stage_defs:
      value = stage_defs[value.uid]
    if not isinstance(value, Load):
      return None
  # If m.after adds a 1D column bias `bias[j]` to `fold.result` before a further
  # nonlinear epilogue (e.g. `tanh(A @ B + b)`), keep `fold.result + bias[j]` inside
  # `pure` so cuBLASLt fuses the bias epilogue for free and `post` becomes a flat
  # 1-input elementwise map with zero index divmod and zero bias reload.
  col_var = s.index[-1]
  col_uid = col_var.uid
  col_dim = s.shape[-1]
  other_idx_uids = {v.uid for v in s.index[:-1]}
  after_defs = {t.var.uid: t.value for t in (*m.before, *m.after) if isinstance(t, Assign)}

  def _same_dim(a: Expr, b: Expr) -> bool:
    if isinstance(a, Var) and isinstance(b, Var):
      return a.uid == b.uid
    if isinstance(a, Const) and isinstance(b, Const):
      return a.value == b.value
    return False

  def _unwrap_def(expr: Expr) -> Expr:
    cur = expr
    seen: set[int] = set()
    while isinstance(cur, Var) and cur.uid in after_defs and cur.uid not in seen:
      seen.add(cur.uid)
      cur = after_defs[cur.uid]
    return cur

  def _is_flat_mod_col(expr: Expr) -> bool:
    """Recognize `flat - floordiv(flat, N) * N` or `mod(flat, N)` where `N == s.shape[-1]`
    and `flat == (...) * N + col_var`, which algebraically equals `col_var`."""
    e = _unwrap_def(expr)
    while isinstance(e, ir.Prim) and e.op == "add" and len(e.args) == 2:
      if isinstance(e.args[0], Const) and e.args[0].value == 0:
        e = _unwrap_def(e.args[1])
      elif isinstance(e.args[1], Const) and e.args[1].value == 0:
        e = _unwrap_def(e.args[0])
      else:
        break
    if isinstance(e, Var) and e.uid == col_uid:
      return True
    if isinstance(e, ir.Prim) and e.op == "sub" and len(e.args) == 2:
      lhs, rhs = e.args
      r_e = _unwrap_def(rhs)
      if isinstance(r_e, ir.Prim) and r_e.op == "mul" and len(r_e.args) == 2:
        q_c, n_c = r_e.args
        if _same_dim(n_c, col_dim):
          q_e = _unwrap_def(q_c)
        elif _same_dim(q_c, col_dim):
          q_e = _unwrap_def(n_c)
        else:
          q_e = None
        if (
          isinstance(q_e, ir.Prim)
          and q_e.op in ("floordiv", "div")
          and len(q_e.args) == 2
          and _same_dim(q_e.args[1], col_dim)
        ):
          flat_a = _unwrap_def(lhs)
          flat_b = _unwrap_def(q_e.args[0])
          if (isinstance(lhs, Var) and isinstance(q_e.args[0], Var) and lhs.uid == q_e.args[0].uid) or (
            flat_a is flat_b
          ):
            if isinstance(flat_a, ir.Prim) and flat_a.op == "add" and len(flat_a.args) == 2:
              fa0, fa1 = flat_a.args
              if isinstance(fa1, Var) and fa1.uid == col_uid:
                hi = _unwrap_def(fa0)
                if isinstance(hi, ir.Prim) and hi.op == "mul" and any(_same_dim(x, col_dim) for x in hi.args):
                  return True
              if isinstance(fa0, Var) and fa0.uid == col_uid:
                hi = _unwrap_def(fa1)
                if isinstance(hi, ir.Prim) and hi.op == "mul" and any(_same_dim(x, col_dim) for x in hi.args):
                  return True
    return False

  def _extract_col_bias_load(expr: Expr) -> Load | None:
    cur = _unwrap_def(expr)
    if not isinstance(cur, Load) or cur.buf.uid == stores[0].buf.uid or cur.type != fold.result.type:
      return None
    if _is_flat_mod_col(cur.index):
      return Load(cur.buf, col_var)
    work = [cur.index]
    visited: set[int] = set()
    saw_col = False
    while work:
      ex = work.pop()
      for x in ir.walk_expr(ex):
        if isinstance(x, Var):
          if x.uid in other_idx_uids or x.uid == fold.result.uid:
            return None
          if x.uid == col_uid:
            saw_col = True
          elif x.uid in after_defs and x.uid not in visited:
            visited.add(x.uid)
            work.append(after_defs[x.uid])
        elif isinstance(x, Load):
          return None
    return cur if saw_col else None

  # Track trivial copy aliases of fold.result (e.g. `v = fold.result`) in m.after
  fold_aliases: set[int] = {fold.result.uid}
  for t in m.after:
    if isinstance(t, Assign) and isinstance(t.value, Var) and t.value.uid in fold_aliases:
      fold_aliases.add(t.var.uid)

  fold_real_uses = 0
  bias_add_node: ir.Prim | None = None
  bias_load_clean: Load | None = None
  for t in m.after:
    if isinstance(t, Assign) and t.var.uid in fold_aliases and isinstance(t.value, Var) and t.value.uid in fold_aliases:
      continue
    for e in ir.stmt_exprs(t):
      for x in ir.walk_expr(e):
        if isinstance(x, Var) and x.uid in fold_aliases:
          fold_real_uses += 1
        elif isinstance(x, ir.Prim) and x.op == "add" and len(x.args) == 2 and x.type == fold.result.type:
          a0, a1 = x.args
          if isinstance(a0, Var) and a0.uid in fold_aliases:
            bl = _extract_col_bias_load(a1)
            if bl is not None:
              bias_add_node = x
              bias_load_clean = bl
          elif isinstance(a1, Var) and a1.uid in fold_aliases:
            bl = _extract_col_bias_load(a0)
            if bl is not None:
              bias_add_node = x
              bias_load_clean = bl

  # Only fold bias into `pure` if fold.result (via aliases) appears solely in that add
  # and there is still a non-trivial operation after the add.
  if fold_real_uses != 1 or bias_add_node is None or bias_load_clean is None or stores[0].value is bias_add_node:
    bias_add_node = None
  elif isinstance(stores[0].value, Var) and after_defs.get(stores[0].value.uid) is bias_add_node:
    bias_add_node = None

  scope = Scope("loop", owner)
  temp = Var("contraction_values", BufType(fold.result.type))
  owner.owned.append(temp)
  pos = row_major_index(s.index, s.shape)

  if bias_add_node is not None and bias_load_clean is not None:
    pure_val = ir.Prim("add", (fold.result, bias_load_clean), fold.result.type)
    need_uids: set[int] = {x.uid for x in ir.walk_expr(bias_load_clean.index) if isinstance(x, Var)}
    changed_u = True
    while changed_u:
      changed_u = False
      for t in m.after:
        if isinstance(t, Assign) and t.var.uid in need_uids:
          for x in ir.walk_expr(t.value):
            if isinstance(x, Var) and x.uid not in need_uids:
              need_uids.add(x.uid)
              changed_u = True
    pure_bias_stmts = [t for t in m.after if isinstance(t, Assign) and t.var.uid in need_uids]
    pure = IndexMap(
      s.shape,
      s.index,
      [*m.before, m.reduce, *pure_bias_stmts, Store(temp, pos, pure_val), ir.ReleaseScope(s.scope)],
      s.scope,
      parallel=True,
      loc=s.loc,
    )
    shape = match(pure, defs)
    assert shape is not None
    indices = tuple(Var("post_i", I) for _ in s.index)
    temp_load_var = Var("contraction_biased", fold.result.type)
    target_id = id(bias_add_node)

    def _replace_bias_add(expr: Expr) -> Expr:
      if id(expr) == target_id:
        return temp_load_var
      if isinstance(expr, ir.Prim):
        na = tuple(_replace_bias_add(a) for a in expr.args)
        return ir.Prim(expr.op, na, expr.type) if any(x is not y for x, y in zip(na, expr.args)) else expr
      if isinstance(expr, ir.Cast):
        nv = _replace_bias_add(expr.arg)
        return ir.Cast(nv, expr.type) if nv is not expr.arg else expr
      if isinstance(expr, Load):
        ni = _replace_bias_add(expr.index)
        return Load(expr.buf, ni) if ni is not expr.index else expr
      return expr

    rewritten_after: list[ir.Stmt] = []
    for t in m.after:
      if isinstance(t, Assign):
        nv = _replace_bias_add(t.value)
        rewritten_after.append(Assign(t.var, nv) if nv is not t.value else t)
      elif isinstance(t, Store):
        ni = _replace_bias_add(t.index)
        nv = _replace_bias_add(t.value)
        rewritten_after.append(Store(t.buf, ni, nv, atomic=t.atomic) if (ni is not t.index or nv is not t.value) else t)
      else:
        rewritten_after.append(t)
    live_uids: set[int] = set()
    for t in reversed([*m.before, *rewritten_after]):
      if isinstance(t, Store):
        live_uids |= {x.uid for x in ir.walk_expr(t.index) if isinstance(x, Var)}
        live_uids |= {x.uid for x in ir.walk_expr(t.value) if isinstance(x, Var)}
      elif isinstance(t, Assign) and t.var.uid in live_uids:
        live_uids |= {x.uid for x in ir.walk_expr(t.value) if isinstance(x, Var)}
    pruned = [t for t in (*m.before, *rewritten_after) if not isinstance(t, Assign) or t.var.uid in live_uids]
    subst = {i.uid: j for i, j in zip(s.index, indices, strict=True)}
    subst[temp_load_var.uid] = Load(temp, row_major_index(indices, s.shape))
    clone = Cloner(subst, scope)
    body = clone.block(pruned)
    post = IndexMap(s.shape, indices, [*body, ir.ReleaseScope(scope)], scope, parallel=True, loc=s.loc)
  else:
    pure = IndexMap(
      s.shape,
      s.index,
      [*m.before, m.reduce, Store(temp, pos, fold.result), ir.ReleaseScope(s.scope)],
      s.scope,
      parallel=True,
      loc=s.loc,
    )
    shape = match(pure, defs)
    assert shape is not None
    indices = tuple(Var("post_i", I) for _ in s.index)
    subst = {i.uid: j for i, j in zip(s.index, indices, strict=True)}
    subst[fold.result.uid] = Load(temp, row_major_index(indices, s.shape))
    clone = Cloner(subst, scope)
    body = clone.block([*m.before, *m.after])
    post = IndexMap(s.shape, indices, [*body, ir.ReleaseScope(scope)], scope, parallel=True, loc=s.loc)
  return [
    Alloc(temp, iprod(s.shape)),
    *tiled(pure, shape, defs, owner, tile_bytes, target, facts),
    post,
    ir.Release(temp),
  ]


def _replace_buf_index_linear(
  e: Expr,
  buf_uid: int,
  old_base: Expr,
  new_buf: Var,
  new_base: Expr,
  facts: IndexFacts,
  inner_var: Var,
) -> Expr:
  """Rewrite loads of `buf_uid[old_base + inner_var]` to `new_buf[new_base + inner_var]`."""
  if isinstance(e, ir.Load):
    if e.buf.uid == buf_uid and facts.same_expr(e.index, iadd(old_base, inner_var)):
      return ir.Load(new_buf, iadd(new_base, inner_var))
    return ir.Load(e.buf, _replace_buf_index_linear(e.index, buf_uid, old_base, new_buf, new_base, facts, inner_var))
  if isinstance(e, ir.Prim):
    return ir.Prim(
      e.op,
      tuple(_replace_buf_index_linear(a, buf_uid, old_base, new_buf, new_base, facts, inner_var) for a in e.args),
      e.type,
    )
  if isinstance(e, ir.Cast):
    return ir.Cast(_replace_buf_index_linear(e.arg, buf_uid, old_base, new_buf, new_base, facts, inner_var), e.type)
  return e


def _try_gpu_split_slice_accum_map(
  s: IndexMap,
  owner: Scope,
  target,
  facts: IndexFacts | None,
) -> list[ir.Stmt] | None:
  """Split a small-domain GPU `IndexMap(M)` (`1 <= M <= 256`) whose body runs a
  `ForRange(i, lo, hi, 1)` accumulating pure sums into per-chunk scalar(s) and
  zero-initialized per-chunk slice buffer(s) (e.g. chunked `par.parfor` reductions
  like `logreg_train_fused_par`).

  Splits `[lo, hi)` across `S` sub-chunks (bounded by a 16 MB scratch cap),
  increasing GPU parallelism from `M` threads (e.g. 64) to `M * S` threads
  (e.g. 4,096) with deterministic reduction and zero atomics."""
  if target is None or not getattr(target, "is_gpu", False):
    return None
  if not s.parallel or s.ordered or s.scope.owned or len(s.shape) != 1:
    return None
  m_expr = s.shape[0]
  if not (isinstance(m_expr, Const) and 1 <= int(m_expr.value) <= 256):
    return None
  m_val = int(m_expr.value)
  c_var = s.index[0]
  body = [t for t in s.body if not isinstance(t, (ir.Comment, ir.ReleaseScope))]
  for_positions = [idx for idx, t in enumerate(body) if isinstance(t, ForRange)]
  if len(for_positions) != 1:
    return None
  f_pos = for_positions[0]
  loop = body[f_pos]
  assert isinstance(loop, ForRange)
  if not (isinstance(loop.step, Const) and int(loop.step.value) == 1):
    return None

  prefix = body[:f_pos]
  suffix = body[f_pos + 1 :]
  if not suffix or any(not isinstance(t, Store) or t.atomic is not None for t in suffix):
    return None

  local_facts = IndexFacts() if facts is None else facts.fork()
  # Parse prefix: pure range setup, zero-init slice maps, and zero-init scalar accumulators
  range_setup: list[ir.Stmt] = []
  slice_inits: dict[int, tuple[Var, Expr, IndexMap]] = {}  # buf.uid -> (buf, D_dim, init_map)
  scalar_inits: dict[int, Assign] = {}  # var.uid -> Assign(v, 0.0)
  for st in prefix:
    if isinstance(st, IndexMap):
      if st.ordered or st.scope.owned or len(st.shape) != 1:
        return None
      mb = [x for x in st.body if not isinstance(x, (ir.Comment, ir.ReleaseScope))]
      m_stores = [x for x in mb if isinstance(x, Store)]
      if len(m_stores) != 1 or any(not isinstance(x, (Assign, Store)) for x in mb):
        return None
      ms = m_stores[0]
      if ms.atomic is not None or not (isinstance(ms.value, Const) and float(ms.value.value) == 0.0):
        return None
      mf = local_facts.fork()
      for x in mb:
        if isinstance(x, Assign):
          mf.record_stmt(x)
      d_dim = st.shape[0]
      j_v = st.index[0]
      if not mf.same_expr(ms.index, iadd(imul(c_var, d_dim), j_v)):
        return None
      if ms.buf.uid in slice_inits:
        return None
      slice_inits[ms.buf.uid] = (ms.buf, d_dim, st)
    elif isinstance(st, Assign) and isinstance(st.value, Const) and float(st.value.value) == 0.0:
      scalar_inits[st.var.uid] = st
      range_setup.append(st)
      local_facts.record_stmt(st)
    elif isinstance(st, (Assign, If)):
      if any(
        isinstance(x, (Store, Alloc, ForRange, ir.While, IndexMap, IndexReduce, ir.Check)) for x in ir.walk_stmts([st])
      ):
        return None
      range_setup.append(st)
      local_facts.record_stmt(st)
    else:
      return None

  if not slice_inits:
    return None

  # Match suffix: each store writes a zero-initialized scalar accumulator to s_buf[c_var]
  scalar_outs: list[tuple[Var, Var]] = []  # (acc_var, s_buf)
  scalar_acc_uids: set[int] = set()
  for st in suffix:
    assert isinstance(st, Store)
    if not (isinstance(st.value, Var) and st.value.uid in scalar_inits):
      return None
    if not local_facts.same_expr(st.index, c_var):
      return None
    if st.buf.uid in slice_inits or st.value.uid in scalar_acc_uids:
      return None
    scalar_outs.append((st.value, st.buf))
    scalar_acc_uids.add(st.value.uid)

  # Remove matched scalar_inits from range_setup (they are initialized per sub-chunk)
  range_setup = [st for st in range_setup if not (isinstance(st, Assign) and st.var.uid in scalar_acc_uids)]
  # Ensure range_setup does not reference any scalar_acc or written buffers
  written_uids = set(slice_inits) | {b.uid for _, b in scalar_outs}
  for st in ir.walk_stmts(range_setup):
    for e in ir.stmt_exprs(st):
      for x in ir.walk_expr(e):
        if isinstance(x, Var) and x.uid in scalar_acc_uids:
          return None
        if isinstance(x, ir.Load) and x.buf.uid in written_uids:
          return None

  # Verify loop.body only accumulates += into scalar_acc_uids and slice_inits buffers
  loop_body = [x for x in loop.body if not isinstance(x, (ir.Comment, ir.ReleaseScope))]
  if not loop_body:
    return None
  loop_defs = {x.var.uid: x.value for x in loop_body if isinstance(x, Assign) and x.var.uid not in scalar_acc_uids}
  # Identify intermediate temps `t = acc + delta` immediately copied back via `acc = t`
  acc_temp_uids: set[int] = set()
  for st in loop_body:
    if (
      isinstance(st, Assign)
      and st.var.uid in scalar_acc_uids
      and isinstance(st.value, Var)
      and st.value.uid in loop_defs
    ):
      acc_temp_uids.add(st.value.uid)
  slice_accum_maps: dict[int, IndexMap] = {}
  outer_def_uids = {v.uid for st in ir.walk_stmts(range_setup) for v in ir.stmt_defs(st)} | {c_var.uid}
  for st in loop_body:
    if isinstance(st, (Alloc, ForRange, ir.While, ir.IndexScatter, ir.IndexScan)):
      return None
    if isinstance(st, Store):
      return None
    if isinstance(st, IndexMap):
      if st.ordered or st.scope.owned or len(st.shape) != 1:
        return None
      mb = [x for x in st.body if not isinstance(x, (ir.Comment, ir.ReleaseScope))]
      m_stores = [x for x in mb if isinstance(x, Store)]
      if len(m_stores) != 1 or any(not isinstance(x, (Assign, Store)) for x in mb):
        return None
      ms = m_stores[0]
      if ms.atomic is not None or ms.buf.uid not in slice_inits:
        return None
      _, d_dim, _ = slice_inits[ms.buf.uid]
      if not local_facts.same_expr(st.shape[0], d_dim):
        return None
      mf = local_facts.fork()
      for x in mb:
        if isinstance(x, Assign):
          mf.record_stmt(x)
      j_v = st.index[0]
      expected_idx = iadd(imul(c_var, d_dim), j_v)
      if not mf.same_expr(ms.index, expected_idx):
        return None
      # Value must be add(Load(buf, expected_idx), delta) or add(delta, Load(buf, expected_idx))
      m_vals = {x.var.uid: x.value for x in mb if isinstance(x, Assign)}
      sv = ms.value
      if isinstance(sv, Var) and sv.uid in m_vals:
        sv = m_vals[sv.uid]
      if not (isinstance(sv, ir.Prim) and sv.op == "add" and len(sv.args) == 2):
        return None
      a0, a1 = sv.args
      a0_r = m_vals.get(a0.uid, a0) if isinstance(a0, Var) else a0
      a1_r = m_vals.get(a1.uid, a1) if isinstance(a1, Var) else a1
      if isinstance(a0_r, ir.Load) and a0_r.buf.uid == ms.buf.uid and mf.same_expr(a0_r.index, expected_idx):
        delta = a1
      elif isinstance(a1_r, ir.Load) and a1_r.buf.uid == ms.buf.uid and mf.same_expr(a1_r.index, expected_idx):
        delta = a0
      else:
        return None
      # Ensure delta (and its defs) don't load written_uids or read scalar_acc_uids
      for x in mb:
        if isinstance(x, Assign):
          # Skip the single load of ms.buf used for accumulation
          if (
            isinstance(x.value, ir.Load) and x.value.buf.uid == ms.buf.uid and mf.same_expr(x.value.index, expected_idx)
          ):
            continue
          for w in ir.walk_expr(x.value):
            if isinstance(w, ir.Load) and w.buf.uid in written_uids:
              return None
            if isinstance(w, Var) and (w.uid in scalar_acc_uids or w.uid in acc_temp_uids):
              return None
      for w in ir.walk_expr(delta):
        if isinstance(w, ir.Load) and w.buf.uid in written_uids:
          return None
        if isinstance(w, Var) and (w.uid in scalar_acc_uids or w.uid in acc_temp_uids):
          return None
      slice_accum_maps[id(st)] = st
    elif isinstance(st, Assign) and st.var.uid in scalar_acc_uids:
      # Must be `acc = acc + delta` (or `acc = t` where `t = acc + delta`) with delta independent of scalar_acc_uids / written_uids
      rhs = loop_defs[st.value.uid] if (isinstance(st.value, Var) and st.value.uid in acc_temp_uids) else st.value
      if not (isinstance(rhs, ir.Prim) and rhs.op == "add" and len(rhs.args) == 2):
        return None
      a0, a1 = rhs.args
      if isinstance(a0, Var) and a0.uid == st.var.uid:
        delta = a1
      elif isinstance(a1, Var) and a1.uid == st.var.uid:
        delta = a0
      else:
        return None
      for w in ir.walk_expr(delta):
        if isinstance(w, Var) and (w.uid in scalar_acc_uids or w.uid in acc_temp_uids):
          return None
        if isinstance(w, ir.Load) and w.buf.uid in written_uids:
          return None
    elif isinstance(st, Assign) and st.var.uid in acc_temp_uids:
      # Validated when checking the matching `acc = t` assignment above
      continue
    else:
      # Any other statement inside loop.body must not write outer vars/written_uids or read scalar_acc_uids/written_uids
      for sub in ir.walk_stmts([st]):
        if isinstance(sub, Store):
          return None
        if isinstance(sub, Assign) and (sub.var.uid in scalar_acc_uids or sub.var.uid in outer_def_uids):
          return None
        for e in ir.stmt_exprs(sub):
          for w in ir.walk_expr(e):
            if isinstance(w, Var) and (w.uid in scalar_acc_uids or w.uid in acc_temp_uids):
              return None
            if isinstance(w, ir.Load) and w.buf.uid in written_uids:
              return None

  if not slice_accum_maps:
    return None

  # Build dynamic sub-chunk factor S bounded by a 16 MB scratch budget
  out_stmts: list[ir.Stmt] = []
  total_bytes_per_chunk: Expr = ZERO
  for w_buf, d_dim, _ in slice_inits.values():
    item_b = Const(w_buf.type.elt.bits // 8, I)
    total_bytes_per_chunk = iadd(total_bytes_per_chunk, imul(d_dim, item_b))
  for acc_v, _ in scalar_outs:
    total_bytes_per_chunk = iadd(total_bytes_per_chunk, Const(acc_v.type.bits // 8, I))
  denom_v = Var("gsp_den", I)
  s_dim = Var("gsp_s", I)
  out_stmts.append(Assign(denom_v, ops.imax(imul(Const(m_val, I), total_bytes_per_chunk), ONE)))
  out_stmts.append(Assign(s_dim, ops.imin(Const(64, I), ops.imax(ops.idiv(Const(16_777_216, I), denom_v), ONE))))

  # Allocate sub-chunk scratch buffers
  sub_w_bufs: dict[int, Var] = {}
  for uid, (w_buf, d_dim, _) in slice_inits.items():
    sw = Var(f"gsp_{w_buf.name}", w_buf.type)
    owner.owned.append(sw)
    out_stmts.append(Alloc(sw, imul(imul(Const(m_val, I), s_dim), d_dim), zero=False))
    sub_w_bufs[uid] = sw
  sub_s_bufs: dict[int, Var] = {}
  for acc_v, s_buf in scalar_outs:
    ss = Var(f"gsp_{s_buf.name}", s_buf.type)
    owner.owned.append(ss)
    out_stmts.append(Alloc(ss, imul(Const(m_val, I), s_dim), zero=False))
    sub_s_bufs[acc_v.uid] = ss

  # Kernel 1: IndexMap(shape=(M, S), index=(c_v, s_v), parallel=True)
  k1_scope = Scope("loop", owner)
  c_v = Var(c_var.name, I)
  s_v = Var("gsp_k", I)
  slot_v = Var("gsp_slot", I)
  k1_body: list[ir.Stmt] = [Assign(slot_v, iadd(imul(c_v, s_dim), s_v))]

  cl = Cloner({c_var.uid: c_v}, home=k1_scope)
  for st in ir.walk_stmts(range_setup):
    for v in ir.stmt_defs(st):
      if v.uid not in cl.m:
        cl.var(v)
  k1_body.extend(cl.stmt(st) for st in range_setup)

  # Sub-range [sub_lo, sub_hi)
  lo_e = cl.expr(loop.start)
  hi_e = cl.expr(loop.stop)
  sub_len = Var("gsp_len", I)
  sub_lo = Var("gsp_lo", I)
  sub_hi = Var("gsp_hi", I)
  k1_body.append(Assign(sub_len, ops.imax(ops.isub(hi_e, lo_e), ZERO)))
  k1_body.append(Assign(sub_lo, iadd(lo_e, ops.idiv(imul(s_v, sub_len), s_dim))))
  k1_body.append(Assign(sub_hi, iadd(lo_e, ops.idiv(imul(iadd(s_v, ONE), sub_len), s_dim))))

  # Zero-init sub_w[slot, 0..D] and scalar accs
  for uid, (w_buf, d_dim, _) in slice_inits.items():
    sw = sub_w_bufs[uid]
    z_sc = Scope("loop", k1_scope)
    zj = Var("gsp_zj", I)
    k1_body.append(
      IndexMap(
        shape=(d_dim,),
        index=(zj,),
        body=[Store(sw, iadd(imul(slot_v, d_dim), zj), Const(0.0, w_buf.type.elt)), ir.ReleaseScope(z_sc)],
        scope=z_sc,
        parallel=False,
      )
    )
  for acc_v, _ in scalar_outs:
    nv = cl.var(acc_v)
    k1_body.append(Assign(nv, Const(0.0, acc_v.type)))

  # Clone loop over [sub_lo, sub_hi), redirecting slice_accum_maps to sub_w[slot * D + j]
  loop_sc = Scope("loop", k1_scope)
  cl_lp = Cloner(dict(cl.m), home=loop_sc)
  new_iv = cl_lp.var(loop.var)
  for st in ir.walk_stmts(loop_body):
    for v in ir.stmt_defs(st):
      if v.uid not in cl_lp.m:
        cl_lp.var(v)

  new_loop_body: list[ir.Stmt] = []
  for st in loop_body:
    if id(st) in slice_accum_maps:
      assert isinstance(st, IndexMap)
      mb = [x for x in st.body if not isinstance(x, (ir.Comment, ir.ReleaseScope))]
      ms = next(x for x in mb if isinstance(x, Store))
      w_uid = ms.buf.uid
      w_buf, d_dim, _ = slice_inits[w_uid]
      sw = sub_w_bufs[w_uid]
      am_sc = Scope("loop", loop_sc)
      am_cl = Cloner(dict(cl_lp.m), home=am_sc)
      nj = am_cl.var(st.index[0])
      for x in mb:
        if isinstance(x, Assign):
          am_cl.var(x.var)
      old_base = imul(c_v, d_dim)
      new_base = imul(slot_v, d_dim)
      am_facts = local_facts.fork()
      am_body: list[ir.Stmt] = []
      for x in mb:
        if isinstance(x, Assign):
          val_c = _replace_buf_index_linear(am_cl.expr(x.value), w_uid, old_base, sw, new_base, am_facts, nj)
          nv = am_cl.m[x.var.uid]
          assert isinstance(nv, Var)
          am_body.append(Assign(nv, val_c))
          am_facts.record_stmt(Assign(nv, val_c))
        elif isinstance(x, Store):
          val_c = _replace_buf_index_linear(am_cl.expr(x.value), w_uid, old_base, sw, new_base, am_facts, nj)
          am_body.append(Store(sw, iadd(new_base, nj), val_c))
      am_body.append(ir.ReleaseScope(am_sc))
      new_loop_body.append(IndexMap(shape=(d_dim,), index=(nj,), body=am_body, scope=am_sc, parallel=False))
    else:
      new_loop_body.append(cl_lp.stmt(st))
  new_loop_body.append(ir.ReleaseScope(loop_sc))
  k1_body.append(ForRange(new_iv, sub_lo, sub_hi, ONE, new_loop_body, loop_sc))

  for acc_v, _ in scalar_outs:
    ss = sub_s_bufs[acc_v.uid]
    k1_body.append(Store(ss, slot_v, cl.expr(acc_v)))
  k1_body.append(ir.ReleaseScope(k1_scope))
  out_stmts.append(
    IndexMap(
      shape=(Const(m_val, I), s_dim),
      index=(c_v, s_v),
      body=k1_body,
      scope=k1_scope,
      parallel=True,
      loc=s.loc,
      split_slice_rows=m_val,
    )
  )

  # Kernel 2: Reduce sub_w[c, 0..S, j] -> w_buf[c, j]
  for uid, (w_buf, d_dim, _) in slice_inits.items():
    sw = sub_w_bufs[uid]
    elt = w_buf.type.elt
    r2_map_sc = Scope("loop", owner)
    r2_red_sc = Scope("loop", r2_map_sc)
    c2, j2, s2 = Var("gsp_c2", I), Var("gsp_j2", I), Var("gsp_s2", I)
    v2 = Var("gsp_v2", elt)
    res2, a2, b2 = Var("gsp_res2", elt), Var("gsp_a2", elt), Var("gsp_b2", elt)
    fold2 = ir.Fold(res2, v2, a2, b2, [], ops.prim("add", (a2, b2), elt), Const(0.0, elt), "add", None, [])
    red2 = IndexReduce(
      shape=(s_dim,),
      index=(s2,),
      body=[Assign(v2, ir.Load(sw, iadd(imul(iadd(imul(c2, s_dim), s2), d_dim), j2)))],
      folds=[fold2],
      scope=r2_red_sc,
      home=r2_map_sc,
      parallel=False,
    )
    out_stmts.append(
      IndexMap(
        shape=(Const(m_val, I), d_dim),
        index=(c2, j2),
        body=[red2, Store(w_buf, iadd(imul(c2, d_dim), j2), res2), ir.ReleaseScope(r2_map_sc)],
        scope=r2_map_sc,
        parallel=True,
        loc=s.loc,
      )
    )

  # Kernel 3: Reduce sub_s[c, 0..S] -> s_buf[c]
  for acc_v, s_buf in scalar_outs:
    ss = sub_s_bufs[acc_v.uid]
    elt = s_buf.type.elt
    r3_map_sc = Scope("loop", owner)
    r3_red_sc = Scope("loop", r3_map_sc)
    c3, s3 = Var("gsp_c3", I), Var("gsp_s3", I)
    v3 = Var("gsp_v3", elt)
    res3, a3, b3 = Var("gsp_res3", elt), Var("gsp_a3", elt), Var("gsp_b3", elt)
    fold3 = ir.Fold(res3, v3, a3, b3, [], ops.prim("add", (a3, b3), elt), Const(0.0, elt), "add", None, [])
    red3 = IndexReduce(
      shape=(s_dim,),
      index=(s3,),
      body=[Assign(v3, ir.Load(ss, iadd(imul(c3, s_dim), s3)))],
      folds=[fold3],
      scope=r3_red_sc,
      home=r3_map_sc,
      parallel=False,
    )
    out_stmts.append(
      IndexMap(
        shape=(Const(m_val, I),),
        index=(c3,),
        body=[red3, Store(s_buf, c3, res3), ir.ReleaseScope(r3_map_sc)],
        scope=r3_map_sc,
        parallel=True,
        loc=s.loc,
      )
    )

  for sw in sub_w_bufs.values():
    out_stmts.append(ir.Release(sw))
  for ss in sub_s_bufs.values():
    out_stmts.append(ir.Release(ss))
  return out_stmts


def tile_block(
  block: list,
  defs: dict[int, Expr],
  owner: Scope,
  tile_bytes: int,
  target=None,
  facts: IndexFacts | None = None,
  allow_epilogue_split: bool = True,
  in_parallel: bool = False,
) -> list:
  out: list = []
  # A root copied into a differently named pointer may be read indirectly.
  # Restrict reordering to fresh unaliased stores in the current block.
  aliases = {
    t.value.uid
    for t in ir.walk_stmts(block)
    if isinstance(t, Assign) and isinstance(t.var.type, BufType) and isinstance(t.value, Var)
  }
  allocations = {t.var.uid for t in block if isinstance(t, Alloc)} - aliases
  for s in block:
    if isinstance(s, If):
      s.then[:] = tile_block(s.then, defs, owner, tile_bytes, target, facts, allow_epilogue_split, in_parallel)
      s.orelse[:] = tile_block(s.orelse, defs, owner, tile_bytes, target, facts, allow_epilogue_split, in_parallel)
    elif isinstance(s, IndexReduce):
      s.body[:] = tile_block(s.body, defs, s.scope, tile_bytes, target, facts, allow_epilogue_split, in_parallel)
    elif isinstance(s, IndexMap):
      s.body[:] = tile_block(
        s.body, defs, s.scope, tile_bytes, target, facts, allow_epilogue_split, in_parallel or s.parallel
      )
    elif isinstance(s, ir.ParLoop):
      s.body[:] = tile_block(s.body, defs, s.scope, tile_bytes, target, facts, allow_epilogue_split, True)
    elif isinstance(s, (ForRange, ir.While)):
      s.body[:] = tile_block(s.body, defs, s.scope, tile_bytes, target, facts, allow_epilogue_split, in_parallel)
    if isinstance(s, IndexMap) and s.column_reduce is not None:
      out.append(s)
      continue
    if isinstance(s, IndexMap):
      gpu_split = _try_gpu_split_slice_accum_map(s, owner, target, facts)
      if gpu_split is not None:
        out.extend(gpu_split)
        continue
    m = match(s, defs)
    if m is None:
      if _target_supports_warp_reduce(target) and isinstance(s, IndexMap):
        wp = extract_warp_row_pipeline_plan(s, defs, target, facts=facts)
        if wp is not None:
          s.warp_reduce = wp
      out.append(s)
    else:
      separate = None
      if allow_epilogue_split and target is not None and target.kind == "cuda":
        separate = split_dense_epilogue(s, m, defs, owner, tile_bytes, target, facts, allocations)
      out.extend(
        separate
        if separate is not None
        else tiled(s, m, defs, owner, tile_bytes, target, facts=facts, in_parallel=in_parallel)  # type: ignore[arg-type]
      )
  return out


def _invert_injective_scatter(
  s: IndexScatter,
  facts: IndexFacts,
  fresh_zero_bufs: set[int],
  owner: Scope,
) -> IndexMap | None:
  """Invert an `IndexScatter` whose `target` is a provably injective mixed-radix
  affine function of a subset of its iteration axes into a parallel `IndexMap`
  (wrapping an `IndexReduce` over the remaining axes when non-empty).

  Works uniformly for all built-in associative/commutative scatter ops and arbitrary
  user-defined `Fold` combiners (properties verified via `analyze_combiner_ir`).
  """
  from .lowering import identity

  if not s.updates or s.scope.owned:
    return None

  # Require pure straight-line Assign body (no nested control flow, Stores, Checks, or impure RtCalls).
  local_defs: dict[int, Expr] = {}
  body_assigns: list[Assign] = []
  for st in s.body:
    if isinstance(st, ReleaseScope) and st.scope is s.scope:
      continue
    if not isinstance(st, Assign) or isinstance(st.var.type, BufType):
      return None
    if any(isinstance(n, RtCall) and not n.pure for n in ir.walk_expr(st.value)):
      return None
    if st.var.uid in local_defs:
      return None
    local_defs[st.var.uid] = st.value
    body_assigns.append(st)

  dest_uids = [u.buf.uid for u in s.updates]
  if len(set(dest_uids)) != len(dest_uids) or any(u.target is not None for u in s.updates):
    return None
  dest_uid_set = set(dest_uids)

  # Ensure none of the destination buffers are read anywhere inside the scatter.
  def _reads_dest(e: Expr) -> bool:
    return any(isinstance(n, Load) and isinstance(n.buf, Var) and n.buf.uid in dest_uid_set for n in ir.walk_expr(e))

  if _reads_dest(s.target) or (s.where is not None and _reads_dest(s.where)):
    return None
  if any(_reads_dest(st.value) for st in body_assigns) or any(_reads_dest(u.value) for u in s.updates):
    return None

  # Inline pure local scalar Assigns into `s.target` (only expressions without Load/RtCall).
  def _inline_target(e: Expr, depth: int = 0) -> Expr:
    if depth > 16:
      return e
    if isinstance(e, Var) and e.uid in local_defs:
      rhs = local_defs[e.uid]
      if not any(isinstance(n, (Load, RtCall)) for n in ir.walk_expr(rhs)):
        return _inline_target(rhs, depth + 1)
      return e
    if isinstance(e, Prim):
      return Prim(e.op, tuple(_inline_target(a, depth + 1) for a in e.args), e.type)
    if isinstance(e, ir.Cast):
      return ir.Cast(_inline_target(e.arg, depth + 1), e.type)
    return e

  # Positive dimensions inside the scatter body: all shape extents and their multiplicative factors.
  pos_dims: list[Expr] = list(s.shape)
  for d in list(pos_dims):
    cur = facts.defs.get(d.uid) if isinstance(d, Var) else None
    if isinstance(cur, Prim) and cur.op == "mul" and len(cur.args) == 2:
      pos_dims.extend(cur.args)

  def _is_pos_dim(e: Expr) -> bool:
    if isinstance(e, Const) and isinstance(e.value, int) and e.value >= 1:
      return True
    return any(facts.same_expr(e, pd) for pd in pos_dims)

  idx_by_uid = {v.uid: k for k, v in enumerate(s.index)}
  idx_uids = set(idx_by_uid)

  def _is_nonneg_expr(e: Expr) -> bool:
    if isinstance(e, Const) and isinstance(e.value, int):
      return e.value >= 0
    if isinstance(e, Var):
      return e.uid in idx_uids or _is_pos_dim(e) or e.uid in facts.nonneg
    if isinstance(e, Prim) and e.op in ("add", "mul", "floordiv", "mod", "max"):
      return all(_is_nonneg_expr(a) for a in e.args)
    if isinstance(e, ir.Cast) and e.type.kind == "i":
      return _is_nonneg_expr(e.arg)
    return False

  def _simplify_idx_expr(e: Expr) -> Expr:
    if isinstance(e, ir.Cast) and e.type.kind == "i" and e.arg.type.kind == "i":
      return _simplify_idx_expr(e.arg)
    if not isinstance(e, Prim):
      return e
    args = tuple(_simplify_idx_expr(a) for a in e.args)
    e2 = Prim(e.op, args, e.type)
    # max(d, 1) -> d when d >= 1 inside the loop body
    if e2.op == "max" and len(args) == 2:
      if isinstance(args[1], Const) and args[1].value == 1 and _is_pos_dim(args[0]):
        return args[0]
      if isinstance(args[0], Const) and args[0].value == 1 and _is_pos_dim(args[1]):
        return args[1]
    # (q * d + r) // d -> q  and  (q * d + r) % d -> r  when q >= 0 and 0 <= r < d
    if e2.op in ("floordiv", "mod") and len(args) == 2 and _is_pos_dim(args[1]):
      num, den = args
      if isinstance(num, Prim) and num.op == "add" and len(num.args) == 2:
        for lhs, rhs in ((num.args[0], num.args[1]), (num.args[1], num.args[0])):
          if isinstance(rhs, Var) and rhs.uid in idx_by_uid and facts.same_expr(s.shape[idx_by_uid[rhs.uid]], den):
            if isinstance(lhs, Prim) and lhs.op == "mul" and len(lhs.args) == 2:
              for fa, fb in ((lhs.args[0], lhs.args[1]), (lhs.args[1], lhs.args[0])):
                if facts.same_expr(fb, den) and _is_nonneg_expr(fa):
                  return fa if e2.op == "floordiv" else rhs
    # (x // d) * d + (x % d) -> x  when x >= 0 and d >= 1
    if e2.op == "add" and len(args) == 2:
      for lhs, rhs in ((args[0], args[1]), (args[1], args[0])):
        if isinstance(rhs, Prim) and rhs.op == "mod" and len(rhs.args) == 2 and _is_pos_dim(rhs.args[1]):
          x_e, d_e = rhs.args
          if isinstance(lhs, Prim) and lhs.op == "mul" and len(lhs.args) == 2:
            for fa, fb in ((lhs.args[0], lhs.args[1]), (lhs.args[1], lhs.args[0])):
              if (
                facts.same_expr(fb, d_e)
                and isinstance(fa, Prim)
                and fa.op == "floordiv"
                and len(fa.args) == 2
                and facts.same_expr(fa.args[0], x_e)
                and facts.same_expr(fa.args[1], d_e)
                and _is_nonneg_expr(x_e)
              ):
                return x_e
    return e2

  tgt_expr = _simplify_idx_expr(_inline_target(s.target))

  # Parse affine form: base + sum_{ax} stride[ax] * s.index[ax]
  forbidden_uids = idx_uids | set(local_defs)

  def _is_invariant(e: Expr) -> bool:
    for n in ir.walk_expr(e):
      if isinstance(n, (Load, RtCall)):
        return False
      if isinstance(n, Var) and n.uid in forbidden_uids:
        return False
    return True

  terms: dict[int, list[Expr]] = {}
  base_terms: list[Expr] = []

  def _parse_affine(e: Expr, scale: Expr | None) -> bool:
    if _is_invariant(e):
      base_terms.append(e if scale is None else imul(scale, e))
      return True
    if isinstance(e, Var) and e.uid in idx_by_uid:
      ax = idx_by_uid[e.uid]
      terms.setdefault(ax, []).append(ONE if scale is None else scale)
      return True
    if isinstance(e, Prim) and e.op == "add" and len(e.args) == 2:
      return _parse_affine(e.args[0], scale) and _parse_affine(e.args[1], scale)
    if isinstance(e, Prim) and e.op == "mul" and len(e.args) == 2:
      a0, a1 = e.args
      if _is_invariant(a0):
        return _parse_affine(a1, a0 if scale is None else imul(scale, a0))
      if _is_invariant(a1):
        return _parse_affine(a0, a1 if scale is None else imul(scale, a1))
      return False
    if isinstance(e, ir.Cast) and e.type.kind == "i" and e.arg.type.kind == "i":
      return _parse_affine(e.arg, scale)
    return False

  if not _parse_affine(tgt_expr, None) or not terms:
    return None

  # Each axis may appear at most once in the affine form (no duplicate/ambiguous strides).
  strides_by_ax: dict[int, Expr] = {}
  for ax, slist in terms.items():
    if len(slist) != 1:
      return None
    strides_by_ax[ax] = slist[0]

  # Prove strict injectivity via contiguous mixed-radix chain starting from unit stride (1).
  remaining = set(strides_by_ax)
  ordered_inner_to_outer: list[int] = []
  running: Expr = ONE
  while remaining:
    found_ax: int | None = None
    for ax in sorted(remaining):
      if facts.same_expr(strides_by_ax[ax], running):
        found_ax = ax
        break
    if found_ax is None:
      return None
    ordered_inner_to_outer.append(found_ax)
    remaining.remove(found_ax)
    running = imul(running, s.shape[found_ax])

  out_axes = tuple(reversed(ordered_inner_to_outer))
  out_axis_set = set(out_axes)
  red_axes = tuple(ax for ax in range(len(s.shape)) if ax not in out_axis_set)

  # Build base expression (usually ZERO).
  if not base_terms:
    base_expr: Expr = ZERO
  else:
    base_expr = base_terms[0]
    for bt in base_terms[1:]:
      base_expr = iadd(base_expr, bt)

  # Validate updates and construct Fold objects when red_axes is non-empty.
  out_vars = tuple(s.index[ax] for ax in out_axes)
  out_shape = tuple(s.shape[ax] for ax in out_axes)
  red_vars = tuple(s.index[ax] for ax in red_axes)
  red_shape = tuple(s.shape[ax] for ax in red_axes)
  red_uid_set = {v.uid for v in red_vars}

  # Reconstruct canonical row-major position expression: base + row_major(out_vars, out_shape).
  pos_expr: Expr = ZERO
  for ov, od in zip(out_vars, out_shape):
    pos_expr = ov if pos_expr is ZERO else iadd(imul(pos_expr, od), ov)
  if not (isinstance(base_expr, Const) and base_expr.value == 0):
    pos_expr = iadd(base_expr, pos_expr)

  def _is_zero_const(e: Expr | None) -> bool:
    return isinstance(e, Const) and (e.value == 0 or e.value is False)

  map_scope = Scope("map")

  if not red_axes:
    # Pure bijective permutation/copy scatter -> direct parallel IndexMap!
    stores: list[Stmt] = []
    for u in s.updates:
      if u.op == "fold_carry":
        return None
      elt = u.buf.type.elt.strong
      if u.op == "assign":
        stores.append(Store(u.buf, pos_expr, u.value))
      elif u.op == "fold":
        if u.fold is None or u.fold.carries:
          return None
        if u.buf.uid in fresh_zero_bufs and _is_zero_const(u.fold.init):
          stores.append(Store(u.buf, pos_expr, u.value))
        else:
          cl = Cloner({u.fold.a.uid: Load(u.buf, pos_expr), u.fold.b.uid: u.value})
          stores.extend(cl.block(u.fold.combine))
          stores.append(Store(u.buf, pos_expr, cl.expr(u.fold.combined)))
      else:
        ident = identity(u.op, elt)
        if ident is None:
          return None
        if u.buf.uid in fresh_zero_bufs and _is_zero_const(ident):
          stores.append(Store(u.buf, pos_expr, u.value))
        else:
          stores.append(Store(u.buf, pos_expr, Prim(u.op, (Load(u.buf, pos_expr), u.value), elt)))
    body_stmts: list[Stmt] = list(body_assigns)
    if s.where is not None:
      body_stmts.append(If(s.where, stores, []))
    else:
      body_stmts.extend(stores)
    body_stmts.append(ReleaseScope(map_scope))
    return IndexMap(out_shape, out_vars, body_stmts, map_scope, parallel=s.parallel, loc=s.loc)

  # General reduction case (len(red_axes) > 0): require associative + commutative updates
  # (all built-in ops or arbitrary user-defined Fold combiners analyzed via analyze_combiner_ir).
  folds: list[ir.Fold] = []
  post_stores: list[Stmt] = []
  for ui, u in enumerate(s.updates):
    if u.op in ("assign", "fold_carry"):
      return None
    elt = u.buf.type.elt.strong
    res_v = Var(f"scinv_r{ui}", elt)
    if u.op == "fold":
      if u.fold is None or u.fold.carries or u.fold.init is None:
        return None
      props = analyze_fold_properties(u.fold)
      if not (props.associative and props.commutative):
        return None
      a_v = Var(f"scinv_a{ui}", elt)
      b_v = Var(f"scinv_b{ui}", elt)
      cl_f = Cloner({u.fold.a.uid: a_v, u.fold.b.uid: b_v})
      comb_stmts = cl_f.block(u.fold.combine)
      comb_expr = cl_f.expr(u.fold.combined)
      folds.append(ir.Fold(res_v, u.value, a_v, b_v, comb_stmts, comb_expr, init=u.fold.init, op=u.fold.op))
      if u.buf.uid in fresh_zero_bufs and _is_zero_const(u.fold.init):
        post_stores.append(Store(u.buf, pos_expr, res_v))
      else:
        cl_m = Cloner({u.fold.a.uid: Load(u.buf, pos_expr), u.fold.b.uid: res_v})
        post_stores.extend(cl_m.block(u.fold.combine))
        post_stores.append(Store(u.buf, pos_expr, cl_m.expr(u.fold.combined)))
    else:
      if not (u.associative and u.commutative):
        return None
      ident = identity(u.op, elt)
      if ident is None:
        return None
      a_v = Var(f"scinv_a{ui}", elt)
      b_v = Var(f"scinv_b{ui}", elt)
      folds.append(ir.Fold(res_v, u.value, a_v, b_v, [], Prim(u.op, (a_v, b_v), elt), init=ident, op=u.op))
      if u.buf.uid in fresh_zero_bufs and _is_zero_const(ident):
        post_stores.append(Store(u.buf, pos_expr, res_v))
      else:
        post_stores.append(Store(u.buf, pos_expr, Prim(u.op, (Load(u.buf, pos_expr), res_v), elt)))

  # Partition s.body into statements independent of red_vars (outer map) vs dependent (inner reduce).
  out_pre: list[Stmt] = []
  red_body: list[Stmt] = []
  red_dep_uids = set(red_uid_set)
  for st in body_assigns:
    uses_red = any(isinstance(n, Var) and n.uid in red_dep_uids for n in ir.walk_expr(st.value))
    if uses_red:
      red_body.append(st)
      red_dep_uids.add(st.var.uid)
    else:
      out_pre.append(st)

  # If s.where only depends on out_vars, gate the reduction; otherwise pass where into IndexReduce,
  # moving any red_body assigns that s.where transitively depends on into IndexReduce.pre.
  where_uses_red = s.where is not None and any(
    isinstance(n, Var) and n.uid in red_dep_uids for n in ir.walk_expr(s.where)
  )
  red_pre: list[Stmt] = []
  if where_uses_red and s.where is not None:
    needed: set[int] = {n.uid for n in ir.walk_expr(s.where) if isinstance(n, Var)}
    pre_uids: set[int] = set()
    for st in reversed(red_body):
      if st.var.uid in needed:
        pre_uids.add(st.var.uid)
        for n in ir.walk_expr(st.value):
          if isinstance(n, Var):
            needed.add(n.uid)
    if pre_uids:
      red_pre = [st for st in red_body if st.var.uid in pre_uids]
      red_body = [st for st in red_body if st.var.uid not in pre_uids]
  red_scope = Scope("reduce")
  red_stmt = IndexReduce(
    red_shape,
    red_vars,
    red_body,
    folds,
    red_scope,
    map_scope,
    parallel=False,
    loc=s.loc,
    where=s.where if where_uses_red else None,
    pre=red_pre,
  )
  map_body: list[Stmt] = [*out_pre]
  if s.where is not None and not where_uses_red:
    map_body.append(If(s.where, [red_stmt, *post_stores], []))
  else:
    map_body.append(red_stmt)
    map_body.extend(post_stores)
  map_body.append(ReleaseScope(map_scope))
  return IndexMap(out_shape, out_vars, map_body, map_scope, parallel=s.parallel, loc=s.loc)


def _invert_injective_scatters_block(
  block: list[Stmt],
  facts: IndexFacts,
  owner: Scope,
  fresh_zero_bufs: set[int] | None = None,
) -> tuple[list[Stmt], bool]:
  out: list[Stmt] = []
  changed = False
  wf = facts.fork()
  fresh = set() if fresh_zero_bufs is None else set(fresh_zero_bufs)

  def _touch_uids(st: Stmt) -> set[int]:
    uids: set[int] = set()
    for sub in ir.walk_stmts([st]):
      if isinstance(sub, Store) and isinstance(sub.buf, Var):
        uids.add(sub.buf.uid)
      elif isinstance(sub, IndexScatter):
        for u in sub.updates:
          uids.add(u.buf.uid)
      elif isinstance(sub, ir.CallSub):
        for a in sub.args:
          if isinstance(a, Var):
            uids.add(a.uid)
      for e in ir.stmt_exprs(sub):
        for n in ir.walk_expr(e):
          if isinstance(n, Var) and isinstance(n.type, BufType):
            uids.add(n.uid)
    return uids

  for s in block:
    if isinstance(s, Alloc):
      if s.zero:
        fresh.add(s.var.uid)
      else:
        fresh.discard(s.var.uid)
      wf.record_stmt(s)
      out.append(s)
      continue
    if isinstance(s, IndexScatter):
      inv = _invert_injective_scatter(s, wf, fresh, owner)
      if inv is not None:
        changed = True
        s = inv
    elif isinstance(s, If):
      nt, cht = _invert_injective_scatters_block(s.then, wf.fork(), owner, fresh)
      ne, che = _invert_injective_scatters_block(s.orelse, wf.fork(), owner, fresh)
      if cht or che:
        s = If(s.cond, nt, ne)
        changed = True
    elif isinstance(s, ForRange):
      nb, chb = _invert_injective_scatters_block(s.body, wf.fork(), owner, set())
      if chb:
        s = ForRange(s.var, s.start, s.stop, s.step, nb, s.scope, s.simd, s.reduction)
        changed = True
    elif isinstance(s, ir.While):
      nb, chb = _invert_injective_scatters_block(s.body, wf.fork(), owner, set())
      if chb:
        s = ir.While(nb, s.scope)
        changed = True
    fresh -= _touch_uids(s)
    wf.record_stmt(s)
    out.append(s)
  return out, changed


def invert_injective_scatters(fn: ir.Function, options, ctx=None) -> None:
  """Invert injective affine `IndexScatter` statements into `IndexMap` (+ `IndexReduce`)."""
  if not options.fusion and not options.tiling:
    return
  facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
  new_body, changed = _invert_injective_scatters_block(fn.body, facts, fn.scope)
  if changed:
    fn.body[:] = new_body
    if ctx is not None:
      ctx.notify_block_changed()


def tiling(fn: ir.Function, options, ctx=None) -> None:
  """TiledMap: tile and jam every matmul-shaped map of `fn`."""
  if options.tiling:
    invert_injective_scatters(fn, options, ctx=ctx)
    before = tuple(id(s) for s in ir.walk_stmts(fn.body)) if ctx is not None else ()
    facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
    from ..config import config as _cfg

    allow_split = bool(_cfg.blas and _cfg.vendor_libs)
    fn.body[:] = tile_block(
      fn.body,
      pure_defs(fn.body),
      fn.scope,
      options.tile_bytes,
      getattr(options, "target", None),
      facts=facts,
      allow_epilogue_split=allow_split,
    )
    if ctx is not None and tuple(id(s) for s in ir.walk_stmts(fn.body)) != before:
      ctx.notify_block_changed()


__all__ = [
  "INTERCHANGE_TILE",
  "ROW_TILE",
  "UNROLL_I",
  "UNROLL_J",
  "extract_shared_tile_plan",
  "interchange",
  "interchange_block",
  "interchanged",
  "invert_injective_scatters",
  "linear_stride",
  "match",
  "should_interchange",
  "tile_block",
  "tile_size",
  "tiled",
  "tiling",
]
