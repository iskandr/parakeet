"""Forward-mode (JVP) and checkpointed reverse-mode (VJP) AD for ``IndexWavefront``."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from ..errors import UnsupportedError
from ..ndtypes import CUDA_ATOMIC_ADD_TYPES, Bool, BufType, Float32, Float64, ScalarType
from ..syntax import ir, ops
from ..syntax.clone import Cloner, subst_expr
from ..syntax.ir import (
  Alloc,
  Assign,
  Cast,
  Check,
  Comment,
  Const,
  Expr,
  If,
  IndexWavefront,
  Load,
  Prim,
  ReleaseScope,
  Stmt,
  Store,
  Var,
)
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, idiv, imax, imin, imul, isub
from .derivatives import _USES_RESULT, is_float, partials, pushforward
from .wavefront_blocking import WavefrontBlockPlan, plan_wavefront_blocking

# Ops whose partial derivative can divide by zero / evaluate to +-inf or NaN at
# boundary points (e.g. sqrt(0.0), log(0.0), x / 0.0). Guarding `adj * p` with
# `adj == 0.0 ? 0.0 : adj * p` stops zero cotangents from producing 0 * inf = NaN.
_SINGULAR_PARTIAL_OPS = frozenset(
  {
    "div",
    "pow",
    "sqrt",
    "cbrt",
    "log",
    "log2",
    "log10",
    "log1p",
    "arcsin",
    "arccos",
    "arccosh",
    "arctanh",
    "hypot",
    "arctan2",
  }
)

_FLAT_OPS = frozenset({"floor", "ceil", "trunc", "rint", "floordiv"})


def _collect_body_assigned(block, out: set[int]) -> None:
  for stmt in block:
    if isinstance(stmt, ir.Assign):
      out.add(stmt.var.uid)
    elif isinstance(stmt, ir.If):
      _collect_body_assigned(stmt.then, out)
      _collect_body_assigned(stmt.orelse, out)


def linearize(el, wf, ctx):
  """Forward-mode linearization of a causal scalar recurrence over the same hyperplanes."""
  float_fields = [i for i, r in enumerate(wf.results) if r.type.kind == "f"]
  if not float_fields:
    return wf

  step_local_uids: set[int] = {v.uid for group in wf.predecessors for v in group}
  _collect_body_assigned(wf.body, step_local_uids)

  def expr_active(e: ir.Expr, active_uids: set[int]) -> bool:
    if isinstance(e, ir.Const) or e.type.kind != "f":
      return False
    if isinstance(e, ir.Var):
      if e.uid in active_uids:
        return True
      if e.uid in step_local_uids:
        return False
      return ctx.has_tangent_expr(el, e)
    if isinstance(e, ir.Load):
      return ctx.has_tangent_expr(el, e)
    if isinstance(e, ir.Cast):
      return e.arg.type.kind == "f" and expr_active(e.arg, active_uids)
    if isinstance(e, ir.Prim):
      if e.op in _FLAT_OPS:
        return False
      if e.op == "select":
        return expr_active(e.args[1], active_uids) or expr_active(e.args[2], active_uids)
      if e.op == "copysign":
        return expr_active(e.args[0], active_uids)
      if e.op == "pow" and isinstance(e.args[1], ir.Const) and e.args[1].value == 0:
        return False
      return any(a.type.kind == "f" and expr_active(a, active_uids) for a in e.args)
    return False

  active_fields: set[int] = set()
  for i in float_fields:
    if expr_active(wf.initial[i], set()) or any(expr_active(b[i], set()) for b in wf.boundaries):
      active_fields.add(i)

  active_uids: set[int] = set()
  for i in active_fields:
    for pred in wf.predecessors:
      active_uids.add(pred[i].uid)

  def propagate_block(block) -> bool:
    changed = False
    for stmt in block:
      if isinstance(stmt, ir.Assign) and stmt.var.type.kind == "f":
        if stmt.var.uid not in active_uids and expr_active(stmt.value, active_uids):
          active_uids.add(stmt.var.uid)
          changed = True
      elif isinstance(stmt, ir.If):
        if propagate_block(stmt.then):
          changed = True
        if propagate_block(stmt.orelse):
          changed = True
      elif not isinstance(stmt, (ir.Assign, ir.Check, ir.Comment, ir.ReleaseScope)):
        raise el.error(UnsupportedError, f"wavefront differentiation requires a scalar step, got {type(stmt).__name__}")
    return changed

  while True:
    changed = propagate_block(wf.body)
    for i in float_fields:
      if i not in active_fields and expr_active(wf.next_vals[i], active_uids):
        active_fields.add(i)
        for pred in wf.predecessors:
          active_uids.add(pred[i].uid)
        changed = True
    if not changed:
      break

  fields = [i for i in float_fields if i in active_fields]
  if not fields:
    return wf
  if wf.track_max:
    raise el.error(UnsupportedError, "differentiating a wavefront with tracked maximum is unsupported")
  local = {}

  def pair(var):
    d = local.get(var.uid)
    if d is None:
      d = local[var.uid] = ir.Var("d_" + var.name, var.type)
    return d

  def tangent(x):
    def lookup(v):
      if v.uid in local:
        return local[v.uid]
      if v.uid in step_local_uids:
        return None
      return ctx.tangent_var(el, v)

    dx = pushforward(el, x, lookup, lambda ld: ctx.tangent_load(el, ld))
    return dx if dx is not None else ir.Const(0.0, x.type)

  def extend(values, deriv):
    return (*values, *(deriv(values[i]) for i in fields))

  def step(block, out):
    with el.in_block(out, wf.scope, loop=True):
      for stmt in block:
        if isinstance(stmt, ir.Assign) and stmt.var.type.kind == "f" and stmt.var.uid in active_uids:
          # Compute d(rhs) while both the primal and tangent still hold the old
          # value. Branches may assign the same target more than once.
          d = el.copy_scalar(tangent(stmt.value), "d_next")
          out.extend((stmt, ir.Assign(pair(stmt.var), d)))
        elif isinstance(stmt, ir.If):
          yes, no = [], []
          step(stmt.then, yes)
          step(stmt.orelse, no)
          out.append(ir.If(stmt.cond, yes, no))
        elif isinstance(stmt, (ir.Assign, ir.Check, ir.Comment, ir.ReleaseScope)):
          out.append(stmt)
        else:
          raise el.error(
            UnsupportedError, f"wavefront differentiation requires a scalar step, got {type(stmt).__name__}"
          )

  with ctx.computing(el):
    boundaries = tuple(extend(v, tangent) for v in wf.boundaries)
    initial = extend(wf.initial, tangent)
    predecessors = tuple(extend(v, pair) for v in wf.predecessors)
    body = []
    step(wf.body, body)
    with el.in_block(body, wf.scope, loop=True):
      values = extend(wf.next_vals, tangent)
    results = extend(wf.results, pair)
  for i in fields:
    ctx.scalar_t[wf.results[i].uid] = pair(wf.results[i])
  return replace(
    wf, boundaries=boundaries, initial=initial, predecessors=predecessors, body=body, next_vals=values, results=results
  )


# ---------------------------------------------------------------------------
# Checkpointed reverse-mode AD (VJP) for general 2D and N-D IndexWavefront
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _WavefrontGeom:
  lags: tuple[int, ...]
  max_lag: int
  pivot: int
  others: tuple[int, ...]
  tail: tuple[Expr, ...]
  disps: tuple[Expr, ...]
  nonempty: Expr
  width: Expr
  safe_width: Expr
  first_plane: Expr
  span: Expr
  safe_span: Expr
  stride: Expr
  n_segs: Expr
  n_ckpts: Expr


def _row_major_index(index: tuple[Expr, ...], shape: tuple[Expr, ...]) -> Expr:
  if not index:
    return ZERO
  acc = index[0]
  for idx, dim in zip(index[1:], shape[1:]):
    acc = iadd(imul(acc, dim), idx)
  return acc


def _isqrt_ir(el, n: Expr) -> Expr:
  pos = imax(n, ONE)
  r = cast(ops.prim("sqrt", (cast(pos, Float64),), Float64), I)
  return el.tmp(imax(r, ONE), "wf_isqrt")


def _atomic_elt(elt: ScalarType) -> ScalarType:
  return elt if elt.name in CUDA_ATOMIC_ADD_TYPES else Float32


def _validate_wavefront_for_vjp(el, wf: IndexWavefront) -> None:
  if wf.track_max:
    raise el.error(UnsupportedError, "differentiating a wavefront with tracked maximum is unsupported")
  for stmt in ir.walk_stmts(wf.body):
    if not isinstance(stmt, (Assign, If, Check, Comment, ReleaseScope)):
      raise el.error(UnsupportedError, f"wavefront differentiation requires a scalar step, got {type(stmt).__name__}")


def is_wavefront_active(el, wf: IndexWavefront) -> bool:
  """Return True if ``wf`` has at least one float result and depends on differentiated values."""
  from .autodiff import depends

  if not any(is_float(r) for r in wf.results):
    return False
  if any(depends(el, e) for e in (*wf.initial, *(e for grp in wf.boundaries for e in grp), *wf.next_vals)):
    return True
  return any(depends(el, e) for st in ir.walk_stmts(wf.body) for e in ir.stmt_exprs(st))


def _plan_geom(el, wf: IndexWavefront) -> _WavefrontGeom:
  rank = len(wf.shape)
  lags = tuple(sum(a * b for a, b in zip(wf.normal, d)) for d in wf.offsets)
  max_lag = max(lags)
  pivot = min((i for i, h in enumerate(wf.normal) if h), key=lambda i: abs(wf.normal[i]))
  others = tuple(i for i in range(rank) if i != pivot)
  tail = tuple(el.tmp(wf.shape[i], f"wf_t{i}") for i in others)
  disps = tuple(
    el.tmp(_row_major_index(tuple(Const(d[i], I) for i in others), tail), f"wf_d{k}") for k, d in enumerate(wf.offsets)
  )

  nonempty: Expr = cmp("gt", wf.shape[0], ZERO)
  for d in wf.shape[1:]:
    nonempty = ops.land(nonempty, cmp("gt", d, ZERO))
  nonempty = el.tmp(nonempty, "wf_ne")

  width = el.tmp(ops.iprod(tail), "wf_w")
  safe_width = el.tmp(imax(width, ONE), "wf_sw")

  lo: Expr = ZERO
  hi: Expr = ZERO
  for weight, extent in zip(wf.normal, wf.shape):
    contrib = imul(Const(weight, I), isub(extent, ONE))
    if weight < 0:
      lo = iadd(lo, contrib)
    else:
      hi = iadd(hi, contrib)
  first_plane = el.tmp(lo, "wf_p0")
  span = el.tmp(iadd(isub(hi, first_plane), ONE), "wf_span")
  safe_span = el.tmp(imax(span, ONE), "wf_sspan")

  stride = el.tmp(imax(Const(max_lag, I), _isqrt_ir(el, safe_span)), "wf_stride")
  n_segs = el.tmp(idiv(isub(iadd(safe_span, stride), ONE), stride), "wf_nsegs")
  n_ckpts = el.tmp(imax(isub(n_segs, ONE), ZERO), "wf_nckpts")
  return _WavefrontGeom(
    lags=lags,
    max_lag=max_lag,
    pivot=pivot,
    others=others,
    tail=tail,
    disps=disps,
    nonempty=nonempty,
    width=width,
    safe_width=safe_width,
    first_plane=first_plane,
    span=span,
    safe_span=safe_span,
    stride=stride,
    n_segs=n_segs,
    n_ckpts=n_ckpts,
  )


def _cell_coords_and_valid(
  el, wf: IndexWavefront, geom: _WavefrontGeom, plane: Expr, axes: tuple[Var, ...]
) -> tuple[tuple[Expr, ...], Expr, Expr, Expr]:
  """Compute ``(coords, lane, valid, corner)`` on ``plane`` at ``others`` coordinates ``axes``."""
  lane = el.tmp(_row_major_index(axes, geom.tail), "wf_lane")
  numerator: Expr = iadd(plane, geom.first_plane)
  for axis_idx, coord_v in zip(geom.others, axes):
    h_i = wf.normal[axis_idx]
    if h_i:
      numerator = isub(numerator, imul(Const(h_i, I), coord_v))
  coeff = wf.normal[geom.pivot]
  first_val = idiv(numerator, Const(coeff, I)) if coeff != 1 else numerator
  first = el.tmp(first_val, "wf_piv")

  coords_list: list[Expr] = [ZERO] * len(wf.shape)
  coords_list[geom.pivot] = first
  for axis_idx, coord_v in zip(geom.others, axes):
    coords_list[axis_idx] = coord_v
  coords = tuple(coords_list)

  valid: Expr = ops.land(cmp("ge", first, ZERO), cmp("lt", first, wf.shape[geom.pivot]))
  if abs(coeff) != 1:
    valid = ops.land(valid, cmp("eq", imul(first, Const(coeff, I)), numerator))
  if wf.band is not None:
    diff_ij = imax(isub(coords[0], coords[1]), isub(coords[1], coords[0]))
    valid = ops.land(valid, cmp("le", diff_ij, wf.band))
  valid = el.tmp(valid, "wf_val")

  corner: Expr = cmp("eq", coords[0], isub(wf.shape[0], ONE))
  for c, dim in zip(coords[1:], wf.shape[1:]):
    corner = ops.land(corner, cmp("eq", c, isub(dim, ONE)))
  return coords, lane, valid, corner


def _pred_inside_cond(wf: IndexWavefront, coords: tuple[Expr, ...], k: int) -> Expr:
  delta = wf.offsets[k]
  inside: Expr = Const(True, Bool)
  for coord, dim, dist in zip(coords, wf.shape, delta):
    if dist > 0:
      inside = ops.land(inside, cmp("ge", coord, Const(dist, I)))
    elif dist < 0:
      inside = ops.land(inside, cmp("lt", coord, iadd(dim, Const(dist, I))))
  if wf.band is not None and wf.legacy_edges:
    if k == 0:
      inside = ops.land(inside, cmp("le", isub(coords[1], isub(coords[0], ONE)), wf.band))
    elif k == 1:
      inside = ops.land(inside, cmp("le", isub(coords[0], isub(coords[1], ONE)), wf.band))
  return inside


def _succ_inside_cond(wf: IndexWavefront, coords: tuple[Expr, ...], k: int) -> Expr:
  delta = wf.offsets[k]
  inside: Expr = Const(True, Bool)
  for coord, dim, dist in zip(coords, wf.shape, delta):
    if dist > 0:
      inside = ops.land(inside, cmp("lt", coord, isub(dim, Const(dist, I))))
    elif dist < 0:
      inside = ops.land(inside, cmp("ge", coord, Const(-dist, I)))
  if wf.band is not None and wf.legacy_edges:
    if k == 0:
      inside = ops.land(inside, cmp("le", isub(iadd(coords[0], ONE), coords[1]), wf.band))
    elif k == 1:
      inside = ops.land(inside, cmp("le", isub(iadd(coords[1], ONE), coords[0]), wf.band))
  return inside


def _boundary_expr(wf: IndexWavefront, coords: tuple[Expr, ...], k: int, f: int) -> Expr:
  ft = wf.results[f].type.strong
  if wf.legacy_edges and k == 2:
    return ops.select(
      cmp("gt", coords[1], ZERO),
      cast(wf.boundaries[0][f], ft),
      ops.select(cmp("gt", coords[0], ZERO), cast(wf.boundaries[1][f], ft), cast(wf.initial[f], ft)),
    )
  return cast(wf.boundaries[k][f], ft)


def _emit_load_predecessors(
  el,
  wf: IndexWavefront,
  geom: _WavefrontGeom,
  coords: tuple[Expr, ...],
  lane: Expr,
  src_bufs: list[Var],
  pred_bases: dict[int, Expr],
  prefix: str,
) -> tuple[tuple[tuple[Var, ...], ...], list[Expr]]:
  """Emit predecessor loads from ``src_bufs`` (or boundary fallbacks), returning ``(preds, inside_vars)``."""
  k_fields = len(wf.results)
  preds: list[tuple[Var, ...]] = []
  insides: list[Expr] = []
  for k, lag in enumerate(geom.lags):
    in_k = el.tmp(_pred_inside_cond(wf, coords, k), f"{prefix}_in{k}")
    insides.append(in_k)
    pvars = tuple(Var(f"{prefix}_p{k}_{f}", wf.results[f].type.strong) for f in range(k_fields))
    at = iadd(pred_bases[lag], isub(lane, geom.disps[k]))
    then_blk = [Assign(v, Load(src_bufs[f], at)) for f, v in enumerate(pvars)]
    else_blk = [Assign(v, _boundary_expr(wf, coords, k, f)) for f, v in enumerate(pvars)]
    el.emit(If(in_k, then_blk, else_blk))
    preds.append(pvars)
  return tuple(preds), insides


def _clean_wf_body(wf: IndexWavefront) -> list[Stmt]:
  return [s for s in wf.body if not (isinstance(s, ReleaseScope) and s.scope is wf.scope)]


def _clone_and_eval_step(
  el, wf: IndexWavefront, coords: tuple[Expr, ...], preds: tuple[tuple[Var, ...], ...]
) -> list[Expr]:
  subst: dict[int, Expr] = {c.uid: cv for c, cv in zip(wf.coords, coords)}
  for orig_grp, new_grp in zip(wf.predecessors, preds):
    for ov, nv in zip(orig_grp, new_grp):
      subst[ov.uid] = nv
  cl = Cloner(subst)
  cloned_body = cl.block(_clean_wf_body(wf))
  for st in cloned_body:
    el.emit(st)
  return [el.tmp(cast(cl.expr(nv), wf.results[f].type.strong), f"wf_v{f}") for f, nv in enumerate(wf.next_vals)]


# ---------------------------------------------------------------------------
# Forward pass with O(sqrt(span)) hyperplane checkpointing
# ---------------------------------------------------------------------------


def record_wavefront(tape, el, wf: IndexWavefront) -> None:
  """Elaborate an active ``IndexWavefront`` with ``O(sqrt(span))`` hyperplane checkpoints and record on ``tape``."""
  from .autodiff import Node, ScalarAdj

  _validate_wavefront_for_vjp(el, wf)
  tape.first_order(el, "a wavefront recurrence")
  if el.jvp is not None and not el.jvp.muted:
    raise el.error(UnsupportedError, "forward-over-reverse HVP through a wavefront recurrence is not yet supported")

  block_plan = plan_wavefront_blocking(wf, target=el.options.target, tiling=el.options.tiling, for_vjp=True)
  if block_plan is not None:
    _record_wavefront_blocked_2d(tape, el, wf, block_plan)
    return

  k_fields = len(wf.results)
  with tape.computing(el):
    geom = _plan_geom(el, wf)
    for r, init_e in zip(wf.results, wf.initial):
      el.emit(Assign(r, cast(init_e, r.type)))

    ckpt_len = el.tmp(imax(imul(imul(geom.n_ckpts, Const(geom.max_lag, I)), geom.safe_width), ONE), "wf_cklen")
    ckpt_bufs = [
      el.alloc_array(r.type.strong, (ckpt_len,), zero=False, label=f"wf_ck{f}") for f, r in enumerate(wf.results)
    ]

    ne_blk: list[Stmt] = []
    ne_scope = el.new_scope("if")
    with el.in_block(ne_blk, ne_scope):
      slots = el.tmp(imin(Const(1 + geom.max_lag, I), geom.safe_span), "wf_slots")
      capacity = el.tmp(imul(slots, geom.safe_width), "wf_cap")
      rings = [
        el.alloc_array(r.type.strong, (iadd(capacity, ONE),), zero=False, label=f"wf_r{f}")
        for f, r in enumerate(wf.results)
      ]
      ring_bufs = [r.buf for r in rings]
      unique_lags = sorted({0, *geom.lags})
      ckpt_thresh = el.tmp(isub(geom.stride, Const(geom.max_lag, I)), "wf_ckth")

      def fwd_plane(plane: Var) -> None:
        bases = {
          lag: el.tmp(imul(ops.imod(isub(plane, Const(lag, I)), slots), geom.width), f"wf_b{lag}")
          for lag in unique_lags
        }
        rem = el.tmp(ops.imod(plane, geom.stride), "wf_rem")
        ck_idx = el.tmp(idiv(plane, geom.stride), "wf_cki")
        save_ck = el.tmp(ops.land(cmp("ge", rem, ckpt_thresh), cmp("lt", ck_idx, geom.n_ckpts)), "wf_svck")
        ck_slot = isub(rem, ckpt_thresh)
        ck_base = el.tmp(
          ops.select(save_ck, imul(iadd(imul(ck_idx, Const(geom.max_lag, I)), ck_slot), geom.width), ZERO),
          "wf_ckb",
        )

        def fwd_cell(axes: tuple[Var, ...]) -> None:
          coords, lane, valid, corner = _cell_coords_and_valid(el, wf, geom, plane, axes)
          cell_blk: list[Stmt] = []
          with el.in_block(cell_blk):
            preds, _ = _emit_load_predecessors(el, wf, geom, coords, lane, ring_bufs, bases, "f")
            vals = _clone_and_eval_step(el, wf, coords, preds)
            cur_at = el.tmp(iadd(bases[0], lane), "wf_cat")
            for f, v in enumerate(vals):
              el.emit(Store(ring_bufs[f], cur_at, v))
            save_blk = [Store(ckpt_bufs[f].buf, iadd(ck_base, lane), vals[f]) for f in range(k_fields)]
            el.emit(If(save_ck, save_blk, []))
            corner_blk = [Store(ring_bufs[f], capacity, vals[f]) for f in range(k_fields)]
            el.emit(If(corner, corner_blk, []))
          el.emit(If(valid, cell_blk, []))

        el.index_map(geom.tail, fwd_cell, ordered=False)

      el.for_range(ZERO, geom.span, fwd_plane, name="plane")
      read_final = [Assign(r, cast(Load(ring_bufs[f], capacity), r.type)) for f, r in enumerate(wf.results)]
      if wf.band is not None:
        in_band = cmp("le", imax(isub(wf.shape[0], wf.shape[1]), isub(wf.shape[1], wf.shape[0])), wf.band)
        el.emit(If(in_band, read_final, []))
      else:
        for st in read_final:
          el.emit(st)
      el.emit(ReleaseScope(ne_scope))

    el.emit(If(geom.nonempty, ne_blk, []))
    for ck in ckpt_bufs:
      el.record_store(ck)

  node = Node("wavefront", (), None)
  tape.record(el, node)
  holders: list[Any] = []
  for r in wf.results:
    if is_float(r):
      h = tape.scalars[r.uid] = ScalarAdj(tape, r, node)
      el.ad_vars.add(r.uid)
      el.tainted_vars.pop(r.uid, None)
      holders.append(h)
    else:
      holders.append(None)
  node.info = (wf, holders, geom, ckpt_bufs)


# ---------------------------------------------------------------------------
# Field activity analysis (prevents inactive fields like sqrt(0.0) from running)
# ---------------------------------------------------------------------------


def _live_wavefront_fields(wf: IndexWavefront, seed_fields: set[int]) -> set[int]:
  """Backward-reachable float state field indices from ``seed_fields``."""
  if not seed_fields:
    return set()
  k_fields = len(wf.results)
  var_deps: dict[int, set[int]] = {}
  for grp in wf.predecessors:
    for f, pv in enumerate(grp):
      if is_float(pv):
        var_deps[pv.uid] = {f}

  def expr_deps(e: Expr) -> set[int]:
    out: set[int] = set()
    stack = [e]
    while stack:
      cur = stack.pop()
      if isinstance(cur, Const) or not is_float(cur):
        continue
      if isinstance(cur, Var):
        d = var_deps.get(cur.uid)
        if d:
          out.update(d)
      elif isinstance(cur, Cast):
        if is_float(cur.arg):
          stack.append(cur.arg)
      elif isinstance(cur, Prim):
        if cur.op == "select":
          stack.append(cur.args[1])
          stack.append(cur.args[2])
        else:
          stack.extend(cur.args)
    return out

  def walk_block(stmts: list[Stmt]) -> None:
    for st in stmts:
      if isinstance(st, Assign) and is_float(st.var):
        d = expr_deps(st.value)
        if d:
          var_deps.setdefault(st.var.uid, set()).update(d)
      elif isinstance(st, If):
        walk_block(st.then)
        walk_block(st.orelse)

  walk_block(wf.body)
  step_deps = [expr_deps(wf.next_vals[f]) if is_float(wf.results[f]) else set() for f in range(k_fields)]

  live = set(seed_fields)
  changed = True
  while changed:
    changed = False
    for f_out in list(live):
      for f_in in step_deps[f_out]:
        if f_in not in live:
          live.add(f_in)
          changed = True
  return live


# ---------------------------------------------------------------------------
# SSA forward replay + exact reverse differentiation of a scalar cell body
# ---------------------------------------------------------------------------


def _block_assigned_vars(stmts: list[Stmt]) -> list[tuple[int, Var]]:
  seen: dict[int, Var] = {}
  for st in ir.walk_stmts(stmts):
    if isinstance(st, Assign) and st.var.uid not in seen:
      seen[st.var.uid] = st.var
  return list(seen.items())


def _ssa_forward_block(el, stmts: list[Stmt], env: dict[int, Var]) -> tuple[list[Stmt], list[tuple], dict[int, Var]]:
  """Emit SSA-versioned forward replay of ``stmts`` and return ``(ir_stmts, trace, out_env)``."""
  ir_out: list[Stmt] = []
  trace: list[tuple] = []
  cur = dict(env)
  with el.in_block(ir_out):
    for st in stmts:
      if isinstance(st, Assign):
        rhs = subst_expr(st.value, cur)
        v_new = Var(f"s_{st.var.name}", st.var.type)
        el.emit(Assign(v_new, rhs))
        cur[st.var.uid] = v_new
        trace.append(("assign", v_new, rhs))
      elif isinstance(st, If):
        cond = el.tmp(subst_expr(st.cond, cur), "wf_c")
        env_before = dict(cur)
        then_ir, then_trace, env_then = _ssa_forward_block(el, st.then, env_before)
        else_ir, else_trace, env_else = _ssa_forward_block(el, st.orelse, env_before)
        mut_candidates = _block_assigned_vars(st.then) + _block_assigned_vars(st.orelse)
        seen_uids: set[int] = set()
        muts_info: list[tuple[Var, Var | None, Var | None]] = []
        for uid, orig_v in mut_candidates:
          if uid in seen_uids:
            continue
          seen_uids.add(uid)
          in_before = uid in env_before
          in_then = uid in env_then
          in_else = uid in env_else
          if not (in_before or (in_then and in_else)):
            continue
          t_var = env_then.get(uid)
          e_var = env_else.get(uid)
          if t_var is e_var:
            continue
          m_var = Var(f"m_{orig_v.name}", orig_v.type)
          if t_var is not None:
            then_ir.append(Assign(m_var, t_var))
          if e_var is not None:
            else_ir.append(Assign(m_var, e_var))
          cur[uid] = m_var
          muts_info.append((m_var, t_var, e_var))
        el.emit(If(cond, then_ir, else_ir))
        trace.append(("if", cond, muts_info, then_trace, else_trace))
      elif isinstance(st, (Check, Comment, ReleaseScope)):
        continue
  return ir_out, trace, cur


def _backprop_scalar_expr(
  el,
  root: Expr,
  bound: Var | None,
  seed: Expr,
  on_var,
  on_load,
) -> None:
  """Push scalar cotangent ``seed`` down pure expression ``root`` with zero-safe singular-op guards."""
  val_memo: dict[int, Expr] = {}
  if bound is not None:
    val_memo[id(root)] = bound

  def eval_once(e: Expr) -> Expr:
    hit = val_memo.get(id(e))
    if hit is not None:
      return hit
    if isinstance(e, Prim):
      args = tuple(eval_once(a) if isinstance(a, Prim) and a.op in _USES_RESULT else a for a in e.args)
      rebuilt = e if all(x is y for x, y in zip(args, e.args)) else Prim(e.op, args, e.type)
      v = el.tmp(rebuilt, "r")
      val_memo[id(e)] = v
      return v
    return e

  stack: list[tuple[Expr, Expr]] = [(root, seed)]
  while stack:
    e, adj = stack.pop()
    if isinstance(e, Const) or not is_float(e):
      continue
    if isinstance(e, Var):
      on_var(e, adj)
    elif isinstance(e, Load):
      on_load(e, adj)
    elif isinstance(e, Cast):
      if is_float(e.arg):
        stack.append((e.arg, cast(adj, e.arg.type)))
    elif isinstance(e, Prim):
      t = e.type
      if e.op == "select":
        c, a, b = e.args
        zero = Const(0.0, t)
        adj = el.tmp(adj, "adj")
        stack.append((a, ops.select(c, adj, zero)))
        stack.append((b, ops.select(c, zero, adj)))
        continue
      r = eval_once(e) if e.op in _USES_RESULT else e
      parts = partials(el, e, r)
      singular = e.op in _SINGULAR_PARTIAL_OPS
      if sum(1 for p in parts if p is not None) > 1 or singular:
        adj = el.tmp(adj, "adj")
      for arg, p in zip(e.args, parts):
        if p is None or not is_float(arg) or isinstance(arg, Const):
          continue
        if isinstance(p, Const) and p.value == 0.0:
          continue
        if isinstance(p, Const) and p.value == 1.0:
          contrib = cast(adj, arg.type)
        elif isinstance(p, Const) and p.value == -1.0:
          contrib = cast(ops.prim("neg", (adj,), t), arg.type)
        else:
          prod = ops.prim("mul", (adj, cast(p, t)), t)
          if singular and not isinstance(p, Const):
            zero = Const(0.0, t)
            prod = ops.select(cmp("eq", adj, zero), zero, prod)
          contrib = cast(prod, arg.type)
        stack.append((arg, contrib))


def _reverse_ssa_trace(
  el,
  trace: list[tuple],
  adj: dict[int, Expr],
  var_objs: dict[int, Var],
  local_uids: set[int],
  on_outer_var,
  on_load,
) -> None:
  """Walk an SSA trace in reverse, updating ``adj`` for local/outer vars and emitting input adjoints."""

  def add_local(v: Var, contrib: Expr) -> None:
    if not is_float(v):
      return
    if v.uid not in local_uids:
      on_outer_var(v, contrib)
      return
    var_objs[v.uid] = v
    prev = adj.get(v.uid)
    c = cast(contrib, v.type)
    adj[v.uid] = c if prev is None else el.tmp(ops.prim("add", (prev, c), v.type), "da")

  for item in reversed(trace):
    kind = item[0]
    if kind == "assign":
      _, v_new, rhs = item
      g_v = adj.pop(v_new.uid, None)
      if g_v is None or not is_float(v_new):
        continue
      g_v = el.tmp(g_v, "gv")
      _backprop_scalar_expr(el, rhs, v_new, g_v, add_local, on_load)
    elif kind == "if":
      _, cond, muts_info, then_trace, else_trace = item
      # Keep branch-local definitions scoped strictly to their own branch
      then_local = local_uids | _block_defined_uids(then_trace)
      else_local = local_uids | _block_defined_uids(else_trace)

      then_adj: dict[int, Expr] = {}
      else_adj: dict[int, Expr] = {}
      branch_vars: dict[int, Var] = {}
      any_seed = False
      for m_var, t_var, e_var in muts_info:
        g_m = adj.pop(m_var.uid, None)
        if g_m is None or not is_float(m_var):
          continue
        any_seed = True
        g_m = el.tmp(g_m, "gm")
        if t_var is not None and is_float(t_var):
          branch_vars[t_var.uid] = t_var
          prev = then_adj.get(t_var.uid)
          then_adj[t_var.uid] = g_m if prev is None else ops.prim("add", (prev, cast(g_m, t_var.type)), t_var.type)
        if e_var is not None and is_float(e_var):
          branch_vars[e_var.uid] = e_var
          prev = else_adj.get(e_var.uid)
          else_adj[e_var.uid] = g_m if prev is None else ops.prim("add", (prev, cast(g_m, e_var.type)), e_var.type)
      if not any_seed:
        continue

      then_bwd: list[Stmt] = []
      with el.in_block(then_bwd):
        _reverse_ssa_trace(el, then_trace, then_adj, branch_vars, then_local, on_outer_var, on_load)
      else_bwd: list[Stmt] = []
      with el.in_block(else_bwd):
        _reverse_ssa_trace(el, else_trace, else_adj, branch_vars, else_local, on_outer_var, on_load)

      # Merge contributions to variables defined BEFORE this If (i.e. in local_uids)
      outer_uids = sorted((set(then_adj) | set(else_adj)) & local_uids)
      merged_pairs: list[tuple[Var, Var]] = []
      for uid in outer_uids:
        orig_v = branch_vars.get(uid) or var_objs[uid]
        dv = Var(f"di_{orig_v.name}", orig_v.type)
        t_val = then_adj.get(uid, Const(0.0, orig_v.type))
        e_val = else_adj.get(uid, Const(0.0, orig_v.type))
        then_bwd.append(Assign(dv, cast(t_val, orig_v.type)))
        else_bwd.append(Assign(dv, cast(e_val, orig_v.type)))
        merged_pairs.append((orig_v, dv))

      if then_bwd or else_bwd:
        el.emit(If(cond, then_bwd, else_bwd))
      for orig_v, dv in merged_pairs:
        add_local(orig_v, dv)


def _block_defined_uids(trace: list[tuple]) -> set[int]:
  uids: set[int] = set()
  for item in trace:
    if item[0] == "assign":
      uids.add(item[1].uid)
    elif item[0] == "if":
      for m_var, _, _ in item[2]:
        uids.add(m_var.uid)
  return uids


# ---------------------------------------------------------------------------
# Checkpointed reverse-mode VJP backward pass
# ---------------------------------------------------------------------------


def adjoint_wavefront(tape, el, node, _g) -> None:
  """Checkpointed reverse-hyperplane VJP for general 2D and N-D ``IndexWavefront``."""
  if isinstance(node.info, tuple) and len(node.info) == 7 and node.info[0] == "blocked2d":
    _adjoint_wavefront_blocked_2d(tape, el, node, _g)
    return

  from .autodiff import _tainted, depends

  wf, holders, geom, ckpt_bufs = node.info
  tape.stale(el, node)

  k_fields = len(wf.results)
  n_offsets = len(wf.offsets)

  g_results: list[Expr | None] = []
  seed_fields: set[int] = set()
  for f, h in enumerate(holders):
    g = None if h is None else h.total(el)
    if g is not None and isinstance(g, Const) and g.value == 0.0:
      g = None
    if g is not None:
      g = el.tmp(cast(g, wf.results[f].type.strong), f"wf_gr{f}")
      seed_fields.add(f)
    g_results.append(g)

  live_fields = _live_wavefront_fields(wf, seed_fields)
  if not live_fields:
    return
  live_sorted = sorted(live_fields)

  outer_scope = el.scope
  alloc_blk: list[Stmt] = []
  d_bufs: dict[int, Any] = {}
  active_roots: dict[int, Any] = {}
  d_free: dict[int, tuple[Var, Any]] = {}

  def get_d_buf(buf: Var):
    uid = buf.uid
    if uid in d_bufs:
      return d_bufs[uid], active_roots[uid]
    if uid in el.tainted_bufs:
      raise _tainted(el, el.tainted_bufs[uid])
    root = tape.find_root(uid)
    if root is None:
      return None, None
    acc_elt = _atomic_elt(root.arr.elt)
    with el.in_block(alloc_blk, outer_scope):
      d_arr = el.alloc_array(acc_elt, root.arr.shape, zero=True, label="wf_din")
    d_bufs[uid] = d_arr
    active_roots[uid] = root
    return d_arr, root

  def get_d_free(v: Var):
    uid = v.uid
    if uid in d_free:
      return d_free[uid][1]
    acc_elt = _atomic_elt(v.type.strong)
    with el.in_block(alloc_blk, outer_scope):
      d_arr = el.alloc_array(acc_elt, (ONE,), zero=True, label="wf_dfree")
    d_free[uid] = (v, d_arr)
    return d_arr

  # Allocate per-live-field boundary/initial adjoint accumulators when needed
  d_bnd: dict[int, Any] = {}
  for f in live_sorted:
    has_bnd_dep = depends(el, wf.initial[f]) or any(depends(el, wf.boundaries[k][f]) for k in range(n_offsets))
    if has_bnd_dep:
      acc_elt = _atomic_elt(wf.results[f].type.strong)
      d_bnd[f] = el.alloc_array(acc_elt, (Const(n_offsets + 1, I),), zero=True, label=f"wf_dbnd{f}")

  insert_pos = len(el.block)

  # Empty domain branch: results[f] == initial[f]
  bwd_empty: list[Stmt] = []
  with el.in_block(bwd_empty):
    for f in live_sorted:
      if f in d_bnd and g_results[f] is not None:
        el.emit(Store(d_bnd[f].buf, Const(n_offsets, I), cast(g_results[f], d_bnd[f].elt)))

  # Non-empty domain branch: reverse segment sweep with O(sqrt(span)) rematerialization
  bwd_live: list[Stmt] = []
  bwd_scope = el.new_scope("if")
  with el.in_block(bwd_live, bwd_scope):
    # If banded and corner (m-1, n-1) is out of band, results came from initial[f]
    corner_in_band = None
    if wf.band is not None:
      corner_in_band = el.tmp(
        cmp("le", imax(isub(wf.shape[0], wf.shape[1]), isub(wf.shape[1], wf.shape[0])), wf.band), "wf_cib"
      )
      oob_blk: list[Stmt] = []
      with el.in_block(oob_blk):
        for f in live_sorted:
          if f in d_bnd and g_results[f] is not None:
            el.emit(Store(d_bnd[f].buf, Const(n_offsets, I), cast(g_results[f], d_bnd[f].elt)))
      el.emit(If(ops.lnot(corner_in_band), oob_blk, []))

    win_size = el.tmp(imul(iadd(Const(geom.max_lag, I), geom.stride), geom.safe_width), "wf_winsz")
    win = [el.alloc_array(r.type.strong, (win_size,), zero=False, label=f"wf_win{f}") for f, r in enumerate(wf.results)]
    win_bufs = [w.buf for w in win]

    # Pull-based per-edge adjoint rings: edge_ring[k][f] has (1 + lags[k]) * width entries.
    # Every cell writes its own unique (plane % (1 + lag_k), lane) and reads successors at
    # ((plane + lag_k) % (1 + lag_k), lane + disp_k): 100% race-free parallel hyperplanes.
    edge_ring: dict[tuple[int, int], Any] = {}
    for k, lag in enumerate(geom.lags):
      er_size = el.tmp(imul(Const(1 + lag, I), geom.safe_width), f"wf_ersz{k}")
      for f in live_sorted:
        edge_ring[(k, f)] = el.alloc_array(wf.results[f].type.strong, (er_size,), zero=False, label=f"wf_er{k}_{f}")

    unique_lags = sorted(set(geom.lags))
    clean_body = _clean_wf_body(wf)

    def run_sweep() -> None:
      def seg_body(seg_rev: Var) -> None:
        seg = el.tmp(isub(isub(geom.n_segs, ONE), seg_rev), "wf_seg")
        seg_start = el.tmp(imul(seg, geom.stride), "wf_s0")
        seg_len = el.tmp(imin(geom.stride, isub(geom.span, seg_start)), "wf_slen")

        # 1. Restore max_lag planes before seg_start from checkpoint (seg - 1) into win[0..max_lag-1]
        load_ck_blk: list[Stmt] = []
        with el.in_block(load_ck_blk):
          ck_off = el.tmp(imul(imul(isub(seg, ONE), Const(geom.max_lag, I)), geom.width), "wf_ckoff")
          ck_cnt = el.tmp(imul(Const(geom.max_lag, I), geom.width), "wf_ckcnt")

          def copy_ck(idx: tuple[Var, ...]) -> None:
            pos = idx[0]
            for f in range(k_fields):
              el.emit(Store(win_bufs[f], pos, Load(ckpt_bufs[f].buf, iadd(ck_off, pos))))

          el.index_map((ck_cnt,), copy_ck, ordered=False)
        el.emit(If(cmp("gt", seg, ZERO), load_ck_blk, []))

        # 2. Short forward replay u = 0 .. seg_len - 1 into win[max_lag + u]
        def replay_plane(ru: Var) -> None:
          plane = el.tmp(iadd(seg_start, ru), "wf_rp")
          cur_slot = iadd(Const(geom.max_lag, I), ru)
          cur_base = el.tmp(imul(cur_slot, geom.width), "wf_wcur")
          pred_bases = {
            lag: el.tmp(imul(isub(cur_slot, Const(lag, I)), geom.width), f"wf_wp{lag}") for lag in unique_lags
          }

          def replay_cell(axes: tuple[Var, ...]) -> None:
            coords, lane, valid, _ = _cell_coords_and_valid(el, wf, geom, plane, axes)
            cell_blk: list[Stmt] = []
            with el.in_block(cell_blk):
              preds, _ = _emit_load_predecessors(el, wf, geom, coords, lane, win_bufs, pred_bases, "r")
              vals = _clone_and_eval_step(el, wf, coords, preds)
              cur_at = el.tmp(iadd(cur_base, lane), "wf_rcat")
              for f, v in enumerate(vals):
                el.emit(Store(win_bufs[f], cur_at, v))
            el.emit(If(valid, cell_blk, []))

          el.index_map(geom.tail, replay_cell, ordered=False)

        el.for_range(ZERO, seg_len, replay_plane, name="ru")

        # 3. Reverse sweep bu = seg_len - 1 down to 0 over parallel hyperplanes
        def back_plane(bu_rev: Var) -> None:
          bu = el.tmp(isub(isub(seg_len, ONE), bu_rev), "wf_bu")
          plane = el.tmp(iadd(seg_start, bu), "wf_bp")
          cur_slot = iadd(Const(geom.max_lag, I), bu)
          pred_bases = {
            lag: el.tmp(imul(isub(cur_slot, Const(lag, I)), geom.width), f"wf_bwp{lag}") for lag in unique_lags
          }
          read_bases = [
            el.tmp(imul(ops.imod(iadd(plane, Const(lag, I)), Const(1 + lag, I)), geom.width), f"wf_erb{k}")
            for k, lag in enumerate(geom.lags)
          ]
          write_bases = [
            el.tmp(imul(ops.imod(plane, Const(1 + lag, I)), geom.width), f"wf_ewb{k}")
            for k, lag in enumerate(geom.lags)
          ]

          def back_cell(axes: tuple[Var, ...]) -> None:
            coords, lane, valid, corner = _cell_coords_and_valid(el, wf, geom, plane, axes)
            cell_blk: list[Stmt] = []
            with el.in_block(cell_blk):
              # (a) Gather incoming adjoints for each live field from corner seed and successors
              g_cells: dict[int, Var] = {}
              for f in live_sorted:
                ft = wf.results[f].type.strong
                gf = Var(f"wf_gc{f}", ft)
                el.mutables.add(gf.uid)
                init_g = (
                  ops.select(corner, g_results[f], Const(0.0, ft)) if g_results[f] is not None else Const(0.0, ft)
                )
                el.emit(Assign(gf, init_g))
                g_cells[f] = gf
              for k in range(n_offsets):
                succ_in = _succ_inside_cond(wf, coords, k)
                succ_at = iadd(read_bases[k], iadd(lane, geom.disps[k]))
                add_stmts = [
                  Assign(
                    g_cells[f],
                    ops.prim("add", (g_cells[f], Load(edge_ring[(k, f)].buf, succ_at)), g_cells[f].type),
                  )
                  for f in live_sorted
                ]
                el.emit(If(succ_in, add_stmts, []))

              # (b) Load predecessor values from replayed window (all fields needed for forward replay)
              preds, pred_insides = _emit_load_predecessors(el, wf, geom, coords, lane, win_bufs, pred_bases, "b")

              # (c) SSA-versioned forward replay of wf.body + exact reverse pass
              env: dict[int, Var] = {}
              local_uids: set[int] = set()
              var_objs: dict[int, Var] = {}
              for orig_c, new_c in zip(wf.coords, coords):
                if isinstance(new_c, Var):
                  env[orig_c.uid] = new_c
                else:
                  cv = Var("wf_cc", I)
                  el.emit(Assign(cv, new_c))
                  env[orig_c.uid] = cv
              for orig_grp, new_grp in zip(wf.predecessors, preds):
                for ov, nv in zip(orig_grp, new_grp):
                  env[ov.uid] = nv
                  local_uids.add(nv.uid)
                  var_objs[nv.uid] = nv

              fwd_ir, trace, end_env = _ssa_forward_block(el, clean_body, env)
              el.block.extend(fwd_ir)
              local_uids.update(_block_defined_uids(trace))

              local_adj: dict[int, Expr] = {}

              def on_outer_var(v: Var, contrib: Expr) -> None:
                if not is_float(v) or not depends(el, v):
                  return
                d_arr = get_d_free(v)
                el.emit(Store(d_arr.buf, ZERO, cast(contrib, d_arr.elt), atomic="add"))

              def on_load(ld: Load, contrib: Expr) -> None:
                if not is_float(ld) or ld.buf.uid not in el.ad_bufs:
                  return
                d_arr, root = get_d_buf(ld.buf)
                if d_arr is None:
                  return
                pos = isub(ld.index, root.arr.offset)
                el.emit(Store(d_arr.buf, pos, cast(contrib, d_arr.elt), atomic="add"))

              def add_cell_var(v: Var, contrib: Expr) -> None:
                if not is_float(v):
                  return
                if v.uid not in local_uids:
                  on_outer_var(v, contrib)
                  return
                var_objs[v.uid] = v
                prev = local_adj.get(v.uid)
                c = cast(contrib, v.type)
                local_adj[v.uid] = c if prev is None else el.tmp(ops.prim("add", (prev, c), v.type), "da")

              # Seed local_adj ONLY from live_sorted next_vals
              for f in live_sorted:
                nv_ssa = subst_expr(wf.next_vals[f], end_env)
                _backprop_scalar_expr(el, nv_ssa, None, g_cells[f], add_cell_var, on_load)

              _reverse_ssa_trace(el, trace, local_adj, var_objs, local_uids, on_outer_var, on_load)

              # (d) Write predecessor adjoints to edge_ring (for in-bounds) and d_bnd (for out-of-bounds)
              for k in range(n_offsets):
                w_at = el.tmp(iadd(write_bases[k], lane), f"wf_wat{k}")
                oob_stmts: list[Stmt] = []
                for f in live_sorted:
                  ft = wf.results[f].type.strong
                  gp = local_adj.get(preds[k][f].uid)
                  el.emit(Store(edge_ring[(k, f)].buf, w_at, cast(gp, ft) if gp is not None else Const(0.0, ft)))
                  if gp is not None and f in d_bnd:
                    d_arr = d_bnd[f]
                    gp_c = cast(gp, d_arr.elt)
                    if wf.legacy_edges and k == 2:
                      # diag fallback: j > 0 -> boundaries[0], i > 0 -> boundaries[1], else -> initial
                      b0 = [Store(d_arr.buf, ZERO, gp_c, atomic="add")] if depends(el, wf.boundaries[0][f]) else []
                      b1 = [Store(d_arr.buf, ONE, gp_c, atomic="add")] if depends(el, wf.boundaries[1][f]) else []
                      bi = (
                        [Store(d_arr.buf, Const(n_offsets, I), gp_c, atomic="add")]
                        if depends(el, wf.initial[f])
                        else []
                      )
                      inner_if = [If(cmp("gt", coords[0], ZERO), b1, bi)] if (b1 or bi) else []
                      if b0 or inner_if:
                        oob_stmts.append(If(cmp("gt", coords[1], ZERO), b0, inner_if))
                    elif depends(el, wf.boundaries[k][f]):
                      oob_stmts.append(Store(d_arr.buf, Const(k, I), gp_c, atomic="add"))
                if oob_stmts:
                  el.emit(If(ops.lnot(pred_insides[k]), oob_stmts, []))

            el.emit(If(valid, cell_blk, []))

          el.index_map(geom.tail, back_cell, ordered=False)

        el.for_range(ZERO, seg_len, back_plane, name="bu_rev")

      el.for_range(ZERO, geom.n_segs, seg_body, name="seg_rev")

    if corner_in_band is not None:
      sweep_blk: list[Stmt] = []
      with el.in_block(sweep_blk):
        run_sweep()
      el.emit(If(corner_in_band, sweep_blk, []))
    else:
      run_sweep()

    el.emit(ReleaseScope(bwd_scope))

  el.emit(If(geom.nonempty, bwd_live, bwd_empty))
  if alloc_blk:
    el.block[insert_pos:insert_pos] = alloc_blk

  # Accumulate collected input adjoints back onto the tape
  for uid, d_arr in d_bufs.items():
    el.record_store(d_arr)
    root = active_roots[uid]
    out_arr = d_arr if d_arr.elt is root.arr.elt else el.cast_array(d_arr, root.arr.elt)
    tape.add(el, root.arr, out_arr)

  for orig_v, d_arr in d_free.values():
    el.record_store(d_arr)
    tape.push(el, orig_v, cast(Load(d_arr.buf, ZERO), orig_v.type))

  for f, d_arr in d_bnd.items():
    el.record_store(d_arr)
    for k in range(n_offsets):
      if depends(el, wf.boundaries[k][f]):
        tape.push(el, wf.boundaries[k][f], cast(Load(d_arr.buf, Const(k, I)), wf.boundaries[k][f].type))
    if depends(el, wf.initial[f]):
      tape.push(el, wf.initial[f], cast(Load(d_arr.buf, Const(n_offsets, I)), wf.initial[f].type))


# ---------------------------------------------------------------------------
# Blocked 2D macro-tile checkpointed VJP (forward + reverse macro-diagonals)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _Blocked2DGeom:
  m: Expr
  n: Expr
  m_m1: Expr
  n_m1: Expr
  nonempty: Expr
  t0: Expr
  t1: Expr
  t0_m1: Expr
  t1_m1: Expr
  num_td: Expr
  stride: Expr
  n_segs: Expr
  n_ckpts: Expr
  r0_n: Expr
  r1_m: Expr


def _plan_blocked_2d_geom(el, wf: IndexWavefront, plan: WavefrontBlockPlan) -> _Blocked2DGeom:
  b0, b1 = plan.tile_shape
  r0, r1 = plan.max_lags
  m = el.tmp(wf.shape[0], "wfb_m")
  n = el.tmp(wf.shape[1], "wfb_n")
  m_m1 = el.tmp(isub(m, ONE), "wfb_mm1")
  n_m1 = el.tmp(isub(n, ONE), "wfb_nm1")
  nonempty = el.tmp(ops.land(cmp("gt", m, ZERO), cmp("gt", n, ZERO)), "wfb_ne")
  safe_m = el.tmp(imax(m, ONE), "wfb_sm")
  safe_n = el.tmp(imax(n, ONE), "wfb_sn")
  t0 = el.tmp(idiv(iadd(safe_m, Const(b0 - 1, I)), Const(b0, I)), "wfb_t0")
  t1 = el.tmp(idiv(iadd(safe_n, Const(b1 - 1, I)), Const(b1, I)), "wfb_t1")
  t0_m1 = el.tmp(isub(t0, ONE), "wfb_t0m1")
  t1_m1 = el.tmp(isub(t1, ONE), "wfb_t1m1")
  num_td = el.tmp(iadd(t0_m1, t1), "wfb_ntd")
  stride = el.tmp(imax(Const(2, I), _isqrt_ir(el, num_td)), "wfb_stride")
  n_segs = el.tmp(idiv(isub(iadd(num_td, stride), ONE), stride), "wfb_nsegs")
  n_ckpts = el.tmp(imax(isub(n_segs, ONE), ZERO), "wfb_nckpts")
  r0_n = el.tmp(imul(Const(r0, I), safe_n), "wfb_r0n") if r0 > 0 else ZERO
  r1_m = el.tmp(imul(Const(r1, I), safe_m), "wfb_r1m") if r1 > 0 else ZERO
  return _Blocked2DGeom(
    m=m,
    n=n,
    m_m1=m_m1,
    n_m1=n_m1,
    nonempty=nonempty,
    t0=t0,
    t1=t1,
    t0_m1=t0_m1,
    t1_m1=t1_m1,
    num_td=num_td,
    stride=stride,
    n_segs=n_segs,
    n_ckpts=n_ckpts,
    r0_n=r0_n,
    r1_m=r1_m,
  )


def _emit_blocked_2d_fwd_tile(
  el,
  wf: IndexWavefront,
  plan: WavefrontBlockPlan,
  g: _Blocked2DGeom,
  td: Expr,
  ti_lo: Expr,
  idx: Var,
  h_bufs: list[Var],
  v_bufs: list[Var],
  h_cur_base: Expr,
  h_p1_base: Expr,
  h_p2_base: Expr,
  v_cur_base: Expr,
  v_p1_base: Expr,
  *,
  ckpt_h_bufs: list[Var] | None = None,
  ckpt_v_bufs: list[Var] | None = None,
  save_ck_h: Expr | None = None,
  save_ck_v: Expr | None = None,
  ck_h_base: Expr | None = None,
  ck_v_base: Expr | None = None,
  res_bufs: list[Var] | None = None,
  res_idx: Expr | None = None,
  prefix: str = "bf",
) -> None:
  """Execute one 2D macro-tile in row-major order, reading/writing H and V halo strips."""
  k_fields = len(wf.results)
  b0, b1 = plan.tile_shape
  r0, r1 = plan.max_lags
  sweep_dir = plan.sweep_dir
  sweep_offsets = plan.sweep_offsets

  # Branchless 1D row-buffer + register-carry fast path when r0 <= 1, r1 <= 1 and
  # boundaries are compatible (eliminates per-cell modulo & boundary selects).
  can_reg_carry = (
    r0 <= 1
    and r1 <= 1
    and (
      (wf.legacy_edges and sweep_dir > 0 and sweep_offsets == ((1, 0), (0, 1), (1, 1)))
      or (not wf.legacy_edges and all(b == wf.boundaries[0] for b in wf.boundaries[1:]))
    )
  )
  if can_reg_carry:
    top_bnd = [
      el.tmp(cast(wf.boundaries[0][f], wf.results[f].type.strong), f"{prefix}_tbnd{f}") for f in range(k_fields)
    ]
    left_bnd = [
      el.tmp(
        cast(wf.boundaries[1][f] if wf.legacy_edges else wf.boundaries[0][f], wf.results[f].type.strong),
        f"{prefix}_lbnd{f}",
      )
      for f in range(k_fields)
    ]
    corner_bnd = [
      el.tmp(
        cast(wf.initial[f] if wf.legacy_edges else wf.boundaries[0][f], wf.results[f].type.strong), f"{prefix}_cbnd{f}"
      )
      for f in range(k_fields)
    ]

    row_bufs = [Var(f"{prefix}_rb{f}", BufType(r.type.strong)) for f, r in enumerate(wf.results)] if r0 > 0 else []
    for rb in row_bufs:
      el.emit(Alloc(rb, Const(b1, I), zero=False, stack=True))

    ti = el.tmp(iadd(ti_lo, idx), f"{prefix}_ti")
    tj = el.tmp(isub(td, ti), f"{prefix}_tj")
    q0_lo = el.tmp(imul(ti, Const(b0, I)), f"{prefix}_q0l")
    q1_lo = el.tmp(imul(tj, Const(b1, I)), f"{prefix}_q1l")
    tile_h = el.tmp(imin(Const(b0, I), isub(g.m, q0_lo)), f"{prefix}_th")
    tile_w = el.tmp(imin(Const(b1, I), isub(g.n, q1_lo)), f"{prefix}_tw")

    nw_regs = [Var(f"{prefix}_nw{f}", r.type.strong) for f, r in enumerate(wf.results)] if (r0 > 0 and r1 > 0) else []
    left_regs = [Var(f"{prefix}_lr{f}", r.type.strong) for f, r in enumerate(wf.results)] if r1 > 0 else []
    diag_regs = [Var(f"{prefix}_dr{f}", r.type.strong) for f, r in enumerate(wf.results)] if (r0 > 0 and r1 > 0) else []
    prev_wests = (
      [Var(f"{prefix}_pw{f}", r.type.strong) for f, r in enumerate(wf.results)] if (r0 > 0 and r1 > 0) else []
    )
    first_vals = (
      [Var(f"{prefix}_fv{f}", r.type.strong) for f, r in enumerate(wf.results)] if (r0 == 0 and sweep_dir < 0) else []
    )
    for v in (*nw_regs, *left_regs, *diag_regs, *prev_wests, *first_vals):
      el.mutables.add(v.uid)

    if r0 > 0:
      north_blk: list[Stmt] = []
      with el.in_block(north_blk):
        h_n_base = el.tmp(iadd(h_p1_base, q1_lo), f"{prefix}_hnb")

        def ld_north(lu1: Var) -> None:
          src = iadd(h_n_base, lu1)
          for f in range(k_fields):
            el.emit(Store(row_bufs[f], lu1, Load(h_bufs[f], src)))

        el.for_range(ZERO, tile_w, ld_north, simd=True, name=f"{prefix}_nu")
        if r1 > 0:
          h_nw_idx = el.tmp(iadd(h_p2_base, isub(q1_lo, ONE)), f"{prefix}_hnwi")
          for f in range(k_fields):
            el.emit(Assign(nw_regs[f], ops.select(cmp("gt", tj, ZERO), Load(h_bufs[f], h_nw_idx), left_bnd[f])))

      top_init_blk: list[Stmt] = []
      with el.in_block(top_init_blk):

        def fill_top(fu1: Var) -> None:
          for f in range(k_fields):
            el.emit(Store(row_bufs[f], fu1, top_bnd[f]))

        el.for_range(ZERO, tile_w, fill_top, simd=True, name=f"{prefix}_fu")
        if r1 > 0:
          for f in range(k_fields):
            el.emit(Assign(nw_regs[f], ops.select(cmp("gt", tj, ZERO), top_bnd[f], corner_bnd[f])))

      el.emit(If(cmp("gt", ti, ZERO), north_blk, top_init_blk))

    def reg_row_step(u0: Var) -> None:
      q0 = el.tmp(iadd(q0_lo, u0), f"{prefix}_q0")
      c0 = el.tmp(q0 if sweep_dir > 0 else isub(g.m_m1, q0), f"{prefix}_c0")
      if r1 > 0:
        v_read_idx = el.tmp(iadd(v_p1_base, q0), f"{prefix}_vr")
        has_west = el.tmp(cmp("gt", tj, ZERO), f"{prefix}_hw")
        for f in range(k_fields):
          el.emit(Assign(left_regs[f], ops.select(has_west, Load(v_bufs[f], v_read_idx), left_bnd[f])))
          if r0 > 0:
            el.emit(Assign(prev_wests[f], left_regs[f]))
            el.emit(Assign(diag_regs[f], nw_regs[f]))

      def reg_col_step(u1: Var) -> None:
        q1 = el.tmp(iadd(q1_lo, u1), f"{prefix}_q1")
        c1 = el.tmp(q1 if sweep_dir > 0 else isub(g.n_m1, q1), f"{prefix}_c1")
        top_regs = [el.tmp(Load(row_bufs[f], u1), f"{prefix}_tr{f}") for f in range(k_fields)] if r0 > 0 else []
        preds_rc: list[tuple[Var, ...]] = []
        for m0, m1 in sweep_offsets:
          if m0 == 1 and m1 == 0:
            preds_rc.append(tuple(top_regs))
          elif m0 == 0 and m1 == 1:
            preds_rc.append(tuple(left_regs))
          else:
            preds_rc.append(tuple(diag_regs))
        vals = _clone_and_eval_step(el, wf, (c0, c1), tuple(preds_rc))
        for f, v in enumerate(vals):
          if r0 > 0:
            el.emit(Store(row_bufs[f], u1, v))
          if r0 > 0 and r1 > 0:
            el.emit(Assign(diag_regs[f], top_regs[f]))
          if r1 > 0:
            el.emit(Assign(left_regs[f], v))
        if r0 == 0 and sweep_dir < 0:
          el.emit(If(cmp("eq", u1, ZERO), [Assign(first_vals[f], vals[f]) for f in range(k_fields)], []))

      el.for_range(ZERO, tile_w, reg_col_step, simd=(r1 == 0), name=f"{prefix}_u1")

      if res_bufs is not None and res_idx is not None and sweep_dir < 0:
        is_rc = ops.land(ops.land(cmp("eq", ti, ZERO), cmp("eq", tj, ZERO)), cmp("eq", u0, ZERO))
        rev_vals = [Load(row_bufs[f], ZERO) for f in range(k_fields)] if r0 > 0 else first_vals
        el.emit(If(is_rc, [Store(res_bufs[f], res_idx, rev_vals[f]) for f in range(k_fields)], []))

      if r1 > 0:
        east_blk: list[Stmt] = []
        with el.in_block(east_blk):
          v_write_idx = el.tmp(iadd(v_cur_base, q0), f"{prefix}_vw")
          for f in range(k_fields):
            el.emit(Store(v_bufs[f], v_write_idx, left_regs[f]))
          if ckpt_v_bufs is not None and save_ck_v is not None and ck_v_base is not None:
            ckv_idx = iadd(ck_v_base, q0)
            el.emit(If(save_ck_v, [Store(ckpt_v_bufs[f], ckv_idx, left_regs[f]) for f in range(k_fields)], []))
        el.emit(If(cmp("lt", tj, g.t1_m1), east_blk, []))
        if r0 > 0:
          for f in range(k_fields):
            el.emit(Assign(nw_regs[f], prev_wests[f]))

    el.for_range(ZERO, tile_h, reg_row_step, simd=False, name=f"{prefix}_u0")

    if r0 > 0:
      south_blk: list[Stmt] = []
      with el.in_block(south_blk):
        h_dst_base = el.tmp(iadd(h_cur_base, q1_lo), f"{prefix}_hdb")

        def st_south(su1: Var) -> None:
          dst = iadd(h_dst_base, su1)
          for f in range(k_fields):
            el.emit(Store(h_bufs[f], dst, Load(row_bufs[f], su1)))

        el.for_range(ZERO, tile_w, st_south, simd=True, name=f"{prefix}_su")
        if ckpt_h_bufs is not None and save_ck_h is not None and ck_h_base is not None:
          ckh_blk: list[Stmt] = []
          with el.in_block(ckh_blk):
            ckh_dst = el.tmp(iadd(ck_h_base, q1_lo), f"{prefix}_ckhb")

            def st_ckh(cu1: Var) -> None:
              dst = iadd(ckh_dst, cu1)
              for f in range(k_fields):
                el.emit(Store(ckpt_h_bufs[f], dst, Load(row_bufs[f], cu1)))

            el.for_range(ZERO, tile_w, st_ckh, simd=True, name=f"{prefix}_cu")
          el.emit(If(save_ck_h, ckh_blk, []))
      el.emit(If(cmp("lt", ti, g.t0_m1), south_blk, []))

    if res_bufs is not None and res_idx is not None and sweep_dir > 0:
      is_fc = ops.land(cmp("eq", ti, g.t0_m1), cmp("eq", tj, g.t1_m1))
      last_vals = [Load(row_bufs[f], isub(tile_w, ONE)) for f in range(k_fields)] if r0 > 0 else left_regs
      el.emit(If(is_fc, [Store(res_bufs[f], res_idx, last_vals[f]) for f in range(k_fields)], []))
    return

  d_buf = r0 + 1
  w_buf = b1 + r1
  tile_buf_size = d_buf * w_buf
  distinct_m0 = sorted({m0 for m0, _ in sweep_offsets})

  tile_bufs = [Var(f"{prefix}_tb{f}", BufType(r.type.strong)) for f, r in enumerate(wf.results)]
  for tb in tile_bufs:
    el.emit(Alloc(tb, Const(tile_buf_size, I), zero=True, stack=True))

  ti = el.tmp(iadd(ti_lo, idx), f"{prefix}_ti")
  tj = el.tmp(isub(td, ti), f"{prefix}_tj")
  q0_lo = el.tmp(imul(ti, Const(b0, I)), f"{prefix}_q0l")
  q1_lo = el.tmp(imul(tj, Const(b1, I)), f"{prefix}_q1l")
  tile_h = el.tmp(imin(Const(b0, I), isub(g.m, q0_lo)), f"{prefix}_th")
  tile_w = el.tmp(imin(Const(b1, I), isub(g.n, q1_lo)), f"{prefix}_tw")

  # 1. Load North (and NW) halos into tile_bufs[0..r0-1]
  if r0 > 0:
    north_blk: list[Stmt] = []
    with el.in_block(north_blk):
      for r in range(r0):
        slot_off = Const(r * w_buf, I)
        h_n_base = el.tmp(iadd(iadd(h_p1_base, imul(Const(r, I), g.n)), q1_lo), f"{prefix}_hnb{r}")

        def load_north(lu1: Var, _r=r, _base=h_n_base) -> None:
          dst = iadd(Const(_r * w_buf + r1, I), lu1)
          src = iadd(_base, lu1)
          for f in range(k_fields):
            el.emit(Store(tile_bufs[f], dst, Load(h_bufs[f], src)))

        el.for_range(ZERO, tile_w, load_north, simd=True, name=f"{prefix}_nu{r}")
        if r1 > 0:
          nw_blk: list[Stmt] = []
          with el.in_block(nw_blk):
            h_nw_base = el.tmp(
              iadd(iadd(h_p2_base, imul(Const(r, I), g.n)), isub(q1_lo, Const(r1, I))), f"{prefix}_hnwb{r}"
            )
            for c in range(r1):
              for f in range(k_fields):
                el.emit(Store(tile_bufs[f], iadd(slot_off, Const(c, I)), Load(h_bufs[f], iadd(h_nw_base, Const(c, I)))))
          el.emit(If(cmp("gt", tj, ZERO), nw_blk, []))
    el.emit(If(cmp("gt", ti, ZERO), north_blk, []))

  # 2. Sequential row-major sweep u0 in [0, tile_h), u1 in [0, tile_w)
  def row_step(u0: Var) -> None:
    q0 = el.tmp(iadd(q0_lo, u0), f"{prefix}_q0")
    c0 = el.tmp(q0 if sweep_dir > 0 else isub(g.m_m1, q0), f"{prefix}_c0")
    u0_plus_r0 = el.tmp(iadd(u0, Const(r0, I)), f"{prefix}_u0r") if r0 > 0 else ZERO
    cur_row_off = (
      el.tmp(imul(ops.imod(u0_plus_r0, Const(d_buf, I)), Const(w_buf, I)), f"{prefix}_cro") if r0 > 0 else ZERO
    )
    pred_row_off: dict[int, Expr] = {}
    for m0 in distinct_m0:
      if m0 == 0:
        pred_row_off[0] = cur_row_off
      else:
        pred_row_off[m0] = el.tmp(
          imul(ops.imod(isub(u0_plus_r0, Const(m0, I)), Const(d_buf, I)), Const(w_buf, I)),
          f"{prefix}_pro{m0}",
        )

    if r1 > 0:
      west_blk: list[Stmt] = []
      with el.in_block(west_blk):
        v_read_row = el.tmp(iadd(v_p1_base, imul(q0, Const(r1, I))), f"{prefix}_vr")
        for c in range(r1):
          for f in range(k_fields):
            el.emit(Store(tile_bufs[f], iadd(cur_row_off, Const(c, I)), Load(v_bufs[f], iadd(v_read_row, Const(c, I)))))
      el.emit(If(cmp("gt", tj, ZERO), west_blk, []))

    row_ok = {m0: el.tmp(cmp("ge", q0, Const(m0, I)), f"{prefix}_rok{m0}") for m0 in distinct_m0 if m0 > 0}

    def col_step(u1: Var) -> None:
      q1 = el.tmp(iadd(q1_lo, u1), f"{prefix}_q1")
      c1 = el.tmp(q1 if sweep_dir > 0 else isub(g.n_m1, q1), f"{prefix}_c1")
      coords = (c0, c1)
      preds: list[tuple[Var, ...]] = []
      for k, (m0, m1) in enumerate(sweep_offsets):
        cond_parts: list[Expr] = []
        if m0 > 0:
          cond_parts.append(row_ok[m0])
        if m1 > 0:
          cond_parts.append(cmp("ge", q1, Const(m1, I)))
        in_k = el.tmp(
          cond_parts[0] if len(cond_parts) == 1 else ops.land(cond_parts[0], cond_parts[1]), f"{prefix}_in{k}"
        )
        col_shift = r1 - m1
        col_idx = iadd(u1, Const(col_shift, I)) if col_shift != 0 else u1
        load_at = iadd(pred_row_off[m0], col_idx)
        pvars = tuple(Var(f"{prefix}_p{k}_{f}", wf.results[f].type.strong) for f in range(k_fields))
        for f, pv in enumerate(pvars):
          el.emit(Assign(pv, ops.select(in_k, Load(tile_bufs[f], load_at), _boundary_expr(wf, coords, k, f))))
        preds.append(pvars)

      vals = _clone_and_eval_step(el, wf, coords, tuple(preds))
      cur_col_idx = iadd(u1, Const(r1, I)) if r1 > 0 else u1
      cur_at = el.tmp(iadd(cur_row_off, cur_col_idx), f"{prefix}_sat")
      for f, v in enumerate(vals):
        el.emit(Store(tile_bufs[f], cur_at, v))

    el.for_range(ZERO, tile_w, col_step, simd=(r1 == 0), name=f"{prefix}_u1")

    # Reverse-sweep corner capture at (ti=0, tj=0, u0=0, u1=0)
    if res_bufs is not None and res_idx is not None and sweep_dir < 0:
      is_rc = ops.land(ops.land(cmp("eq", ti, ZERO), cmp("eq", tj, ZERO)), cmp("eq", u0, ZERO))
      rev_at = iadd(cur_row_off, Const(r1, I))
      el.emit(If(is_rc, [Store(res_bufs[f], res_idx, Load(tile_bufs[f], rev_at)) for f in range(k_fields)], []))

    # Save West->East halo for row u0 (and optional V checkpoint)
    if r1 > 0:
      east_blk: list[Stmt] = []
      with el.in_block(east_blk):
        v_write_row = el.tmp(iadd(v_cur_base, imul(q0, Const(r1, I))), f"{prefix}_vw")
        for c in range(r1):
          for f in range(k_fields):
            val_e = Load(tile_bufs[f], iadd(cur_row_off, Const(b1 + c, I)))
            el.emit(Store(v_bufs[f], iadd(v_write_row, Const(c, I)), val_e))
        if ckpt_v_bufs is not None and save_ck_v is not None and ck_v_base is not None:
          ckv_blk: list[Stmt] = []
          with el.in_block(ckv_blk):
            ckv_row = el.tmp(iadd(ck_v_base, imul(q0, Const(r1, I))), f"{prefix}_ckvw")
            for c in range(r1):
              for f in range(k_fields):
                val_e = Load(tile_bufs[f], iadd(cur_row_off, Const(b1 + c, I)))
                el.emit(Store(ckpt_v_bufs[f], iadd(ckv_row, Const(c, I)), val_e))
          el.emit(If(save_ck_v, ckv_blk, []))
      el.emit(If(cmp("lt", tj, g.t1_m1), east_blk, []))

  el.for_range(ZERO, tile_h, row_step, simd=False, name=f"{prefix}_u0")

  # 3. Save bottom r0 rows to H (and optional H checkpoint)
  if r0 > 0:
    south_blk: list[Stmt] = []
    with el.in_block(south_blk):
      for r in range(r0):
        src_slot = (b0 + r) % d_buf
        src_base = Const(src_slot * w_buf + r1, I)
        h_dst_base = el.tmp(iadd(iadd(h_cur_base, imul(Const(r, I), g.n)), q1_lo), f"{prefix}_hdb{r}")

        def store_south(su1: Var, _src=src_base, _dst=h_dst_base) -> None:
          for f in range(k_fields):
            el.emit(Store(h_bufs[f], iadd(_dst, su1), Load(tile_bufs[f], iadd(_src, su1))))

        el.for_range(ZERO, tile_w, store_south, simd=True, name=f"{prefix}_su{r}")
        if ckpt_h_bufs is not None and save_ck_h is not None and ck_h_base is not None:
          ckh_blk: list[Stmt] = []
          with el.in_block(ckh_blk):
            ckh_dst = el.tmp(iadd(iadd(ck_h_base, imul(Const(r, I), g.n)), q1_lo), f"{prefix}_ckhb{r}")

            def store_ckh(cu1: Var, _src=src_base, _dst=ckh_dst) -> None:
              for f in range(k_fields):
                el.emit(Store(ckpt_h_bufs[f], iadd(_dst, cu1), Load(tile_bufs[f], iadd(_src, cu1))))

            el.for_range(ZERO, tile_w, store_ckh, simd=True, name=f"{prefix}_cu{r}")
          el.emit(If(save_ck_h, ckh_blk, []))
    el.emit(If(cmp("lt", ti, g.t0_m1), south_blk, []))

  # 4. Forward-sweep corner capture at (ti = t0 - 1, tj = t1 - 1)
  if res_bufs is not None and res_idx is not None and sweep_dir > 0:
    is_fc = ops.land(cmp("eq", ti, g.t0_m1), cmp("eq", tj, g.t1_m1))
    last_slot = ops.imod(iadd(isub(tile_h, ONE), Const(r0, I)), Const(d_buf, I)) if r0 > 0 else ZERO
    last_at = iadd(imul(last_slot, Const(w_buf, I)), iadd(Const(r1, I), isub(tile_w, ONE)))
    el.emit(If(is_fc, [Store(res_bufs[f], res_idx, Load(tile_bufs[f], last_at)) for f in range(k_fields)], []))


def _record_wavefront_blocked_2d(tape, el, wf: IndexWavefront, plan: WavefrontBlockPlan) -> None:
  """Blocked 2D macro-tile forward pass with ``O(sqrt(T0 + T1))`` boundary strip checkpoints."""
  from .autodiff import Node, ScalarAdj

  r0, r1 = plan.max_lags
  with tape.computing(el):
    g = _plan_blocked_2d_geom(el, wf, plan)
    for r, init_e in zip(wf.results, wf.initial):
      el.emit(Assign(r, cast(init_e, r.type)))

    ckpt_h: list[Any] = []
    ckpt_v: list[Any] = []
    if r0 > 0:
      ck_h_len = el.tmp(imax(imul(imul(g.n_ckpts, Const(2, I)), g.r0_n), ONE), "wfb_ckhl")
      ckpt_h = [
        el.alloc_array(r.type.strong, (ck_h_len,), zero=False, label=f"wfb_ckh{f}") for f, r in enumerate(wf.results)
      ]
    if r1 > 0:
      ck_v_len = el.tmp(imax(imul(g.n_ckpts, g.r1_m), ONE), "wfb_ckvl")
      ckpt_v = [
        el.alloc_array(r.type.strong, (ck_v_len,), zero=False, label=f"wfb_ckv{f}") for f, r in enumerate(wf.results)
      ]

    ne_blk: list[Stmt] = []
    ne_scope = el.new_scope("if")
    with el.in_block(ne_blk, ne_scope):
      h_data_len = (
        el.tmp(ops.select(cmp("gt", g.t0, ONE), imul(Const(3, I), g.r0_n), ZERO), "wfb_hl") if r0 > 0 else ZERO
      )
      v_data_len = (
        el.tmp(ops.select(cmp("gt", g.t1, ONE), imul(Const(2, I), g.r1_m), ZERO), "wfb_vl") if r1 > 0 else ZERO
      )
      res_in_h = r0 > 0
      res_idx = h_data_len if res_in_h else v_data_len

      h_arrs = (
        [
          el.alloc_array(r.type.strong, (iadd(h_data_len, ONE),), zero=False, label=f"wfb_h{f}")
          for f, r in enumerate(wf.results)
        ]
        if r0 > 0
        else []
      )
      v_arrs = (
        [
          el.alloc_array(
            r.type.strong,
            (iadd(v_data_len, ONE) if not res_in_h else imax(v_data_len, ONE),),
            zero=False,
            label=f"wfb_v{f}",
          )
          for f, r in enumerate(wf.results)
        ]
        if r1 > 0
        else []
      )
      h_bufs = [a.buf for a in h_arrs]
      v_bufs = [a.buf for a in v_arrs]
      res_bufs = h_bufs if res_in_h else v_bufs
      ckpt_h_bufs = [a.buf for a in ckpt_h] if r0 > 0 else None
      ckpt_v_bufs = [a.buf for a in ckpt_v] if r1 > 0 else None

      def fwd_macro_diag(td: Var) -> None:
        ti_lo = el.tmp(imax(ZERO, isub(td, g.t1_m1)), "wfb_tilo")
        ti_hi = el.tmp(imin(g.t0, iadd(td, ONE)), "wfb_tihi")
        ntiles = el.tmp(isub(ti_hi, ti_lo), "wfb_nt")
        if r0 > 0:
          h_cur = el.tmp(imul(ops.imod(td, Const(3, I)), g.r0_n), "wfb_hc")
          h_p1 = el.tmp(imul(ops.imod(iadd(td, Const(2, I)), Const(3, I)), g.r0_n), "wfb_hp1")
          h_p2 = el.tmp(imul(ops.imod(iadd(td, ONE), Const(3, I)), g.r0_n), "wfb_hp2")
        else:
          h_cur = h_p1 = h_p2 = ZERO
        if r1 > 0:
          v_cur = el.tmp(imul(ops.imod(td, Const(2, I)), g.r1_m), "wfb_vc")
          v_p1 = el.tmp(imul(ops.imod(iadd(td, ONE), Const(2, I)), g.r1_m), "wfb_vp1")
        else:
          v_cur = v_p1 = ZERO

        rem = el.tmp(ops.imod(td, g.stride), "wfb_rem")
        ck_idx = el.tmp(idiv(td, g.stride), "wfb_cki")
        in_ck = cmp("lt", ck_idx, g.n_ckpts)
        save_h0 = el.tmp(ops.land(cmp("eq", rem, isub(g.stride, Const(2, I))), in_ck), "wfb_sh0")
        save_h1 = el.tmp(ops.land(cmp("eq", rem, isub(g.stride, ONE)), in_ck), "wfb_sh1")
        save_h = el.tmp(ops.lor(save_h0, save_h1), "wfb_sh")
        ck_h_base = (
          el.tmp(
            ops.select(
              save_h,
              imul(iadd(imul(ck_idx, Const(2, I)), ops.select(save_h1, ONE, ZERO)), g.r0_n),
              ZERO,
            ),
            "wfb_ckhb",
          )
          if r0 > 0
          else ZERO
        )
        ck_v_base = el.tmp(ops.select(save_h1, imul(ck_idx, g.r1_m), ZERO), "wfb_ckvb") if r1 > 0 else ZERO

        def fwd_tile(axes: tuple[Var, ...]) -> None:
          _emit_blocked_2d_fwd_tile(
            el,
            wf,
            plan,
            g,
            td,
            ti_lo,
            axes[0],
            h_bufs,
            v_bufs,
            h_cur,
            h_p1,
            h_p2,
            v_cur,
            v_p1,
            ckpt_h_bufs=ckpt_h_bufs,
            ckpt_v_bufs=ckpt_v_bufs,
            save_ck_h=save_h,
            save_ck_v=save_h1,
            ck_h_base=ck_h_base,
            ck_v_base=ck_v_base,
            res_bufs=res_bufs,
            res_idx=res_idx,
            prefix="bf",
          )

        el.index_map((ntiles,), fwd_tile, ordered=False)

      el.for_range(ZERO, g.num_td, fwd_macro_diag, name="wfb_td")
      for f, r in enumerate(wf.results):
        el.emit(Assign(r, cast(Load(res_bufs[f], res_idx), r.type)))
      el.emit(ReleaseScope(ne_scope))

    el.emit(If(g.nonempty, ne_blk, []))
    for ck in (*ckpt_h, *ckpt_v):
      el.record_store(ck)

  node = Node("wavefront", (), None)
  tape.record(el, node)
  holders: list[Any] = []
  for r in wf.results:
    if is_float(r):
      h = tape.scalars[r.uid] = ScalarAdj(tape, r, node)
      el.ad_vars.add(r.uid)
      el.tainted_vars.pop(r.uid, None)
      holders.append(h)
    else:
      holders.append(None)
  node.info = ("blocked2d", wf, holders, plan, g, ckpt_h, ckpt_v)


def _adjoint_wavefront_blocked_2d(tape, el, node, _g) -> None:
  """Blocked 2D macro-tile checkpointed reverse-mode VJP."""
  from .autodiff import _tainted, depends

  _, wf, holders, plan, g, ckpt_h, ckpt_v = node.info
  tape.stale(el, node)

  k_fields = len(wf.results)
  n_offsets = len(wf.offsets)
  b0, b1 = plan.tile_shape
  r0, r1 = plan.max_lags
  sweep_dir = plan.sweep_dir
  sweep_offsets = plan.sweep_offsets
  full_w = b1 + r1
  full_elems = (b0 + r0) * full_w

  g_results: list[Expr | None] = []
  seed_fields: set[int] = set()
  for f, h in enumerate(holders):
    gv = None if h is None else h.total(el)
    if gv is not None and isinstance(gv, Const) and gv.value == 0.0:
      gv = None
    if gv is not None:
      gv = el.tmp(cast(gv, wf.results[f].type.strong), f"wfb_gr{f}")
      seed_fields.add(f)
    g_results.append(gv)

  live_fields = _live_wavefront_fields(wf, seed_fields)
  if not live_fields:
    return
  live_sorted = sorted(live_fields)

  outer_scope = el.scope
  alloc_blk: list[Stmt] = []
  d_bufs: dict[int, Any] = {}
  active_roots: dict[int, Any] = {}
  d_free: dict[int, tuple[Var, Any]] = {}

  def get_d_buf(buf: Var):
    uid = buf.uid
    if uid in d_bufs:
      return d_bufs[uid], active_roots[uid]
    if uid in el.tainted_bufs:
      raise _tainted(el, el.tainted_bufs[uid])
    root = tape.find_root(uid)
    if root is None:
      return None, None
    acc_elt = _atomic_elt(root.arr.elt)
    with el.in_block(alloc_blk, outer_scope):
      d_arr = el.alloc_array(acc_elt, root.arr.shape, zero=True, label="wfb_din")
    d_bufs[uid] = d_arr
    active_roots[uid] = root
    return d_arr, root

  def get_d_free(v: Var):
    uid = v.uid
    if uid in d_free:
      return d_free[uid][1]
    acc_elt = _atomic_elt(v.type.strong)
    with el.in_block(alloc_blk, outer_scope):
      d_arr = el.alloc_array(acc_elt, (ONE,), zero=True, label="wfb_dfree")
    d_free[uid] = (v, d_arr)
    return d_arr

  d_bnd: dict[int, Any] = {}
  for f in live_sorted:
    has_bnd_dep = depends(el, wf.initial[f]) or any(depends(el, wf.boundaries[k][f]) for k in range(n_offsets))
    if has_bnd_dep:
      acc_elt = _atomic_elt(wf.results[f].type.strong)
      d_bnd[f] = el.alloc_array(acc_elt, (Const(n_offsets + 1, I),), zero=True, label=f"wfb_dbnd{f}")

  insert_pos = len(el.block)

  bwd_empty: list[Stmt] = []
  with el.in_block(bwd_empty):
    for f in live_sorted:
      if f in d_bnd and g_results[f] is not None:
        el.emit(Store(d_bnd[f].buf, Const(n_offsets, I), cast(g_results[f], d_bnd[f].elt)))

  bwd_live: list[Stmt] = []
  bwd_scope = el.new_scope("if")
  with el.in_block(bwd_live, bwd_scope):
    # Segment forward-replay halo windows:
    # h_win[f]: (stride + 1) * r0_n (slots 0=td0-2, 1=td0-1, 2..stride=td0..td0+stride-2)
    # v_win[f]: stride * r1_m (slots 0=td0-1, 1..stride-1=td0..td0+stride-2)
    h_win = (
      [
        el.alloc_array(r.type.strong, (imax(imul(iadd(g.stride, ONE), g.r0_n), ONE),), zero=False, label=f"wfb_hw{f}")
        for f, r in enumerate(wf.results)
      ]
      if r0 > 0
      else []
    )
    v_win = (
      [
        el.alloc_array(r.type.strong, (imax(imul(g.stride, g.r1_m), ONE),), zero=False, label=f"wfb_vw{f}")
        for f, r in enumerate(wf.results)
      ]
      if r1 > 0
      else []
    )
    h_win_bufs = [w.buf for w in h_win]
    v_win_bufs = [w.buf for w in v_win]

    # Pull-based cross-tile adjoint strips for live fields
    dh_buf: dict[int, Var] = {}
    dv_buf: dict[int, Var] = {}
    dc_buf: dict[int, Var] = {}
    r0_r1 = r0 * r1
    dc_plane = el.tmp(imul(g.t1, Const(r0_r1, I)), "wfb_dcp") if (r0 > 0 and r1 > 0) else ZERO
    for f in live_sorted:
      ft = wf.results[f].type.strong
      if r0 > 0:
        dh_buf[f] = el.alloc_array(ft, (imax(imul(Const(2, I), g.r0_n), ONE),), zero=False, label=f"wfb_dh{f}").buf
      if r1 > 0:
        dv_buf[f] = el.alloc_array(ft, (imax(imul(Const(2, I), g.r1_m), ONE),), zero=False, label=f"wfb_dv{f}").buf
      if r0 > 0 and r1 > 0:
        dc_buf[f] = el.alloc_array(ft, (imax(imul(Const(3, I), dc_plane), ONE),), zero=False, label=f"wfb_dc{f}").buf

    clean_body = _clean_wf_body(wf)

    def seg_body(seg_rev: Var) -> None:
      seg = el.tmp(isub(isub(g.n_segs, ONE), seg_rev), "wfb_seg")
      seg_start = el.tmp(imul(seg, g.stride), "wfb_s0")
      seg_len = el.tmp(imin(g.stride, isub(g.num_td, seg_start)), "wfb_slen")

      # 1. Restore checkpoint (seg - 1) into h_win[0..1] and v_win[0]
      load_ck_blk: list[Stmt] = []
      with el.in_block(load_ck_blk):
        seg_m1 = el.tmp(isub(seg, ONE), "wfb_sm1")
        if r0 > 0:
          ck_h_cnt = el.tmp(imul(Const(2, I), g.r0_n), "wfb_ckhc")
          ck_h_off = el.tmp(imul(seg_m1, ck_h_cnt), "wfb_ckho")

          def copy_ckh(idx: tuple[Var, ...]) -> None:
            pos = idx[0]
            for f in range(k_fields):
              el.emit(Store(h_win_bufs[f], pos, Load(ckpt_h[f].buf, iadd(ck_h_off, pos))))

          el.index_map((ck_h_cnt,), copy_ckh, ordered=False)
        if r1 > 0:
          ck_v_off = el.tmp(imul(seg_m1, g.r1_m), "wfb_ckvo")

          def copy_ckv(idx: tuple[Var, ...]) -> None:
            pos = idx[0]
            for f in range(k_fields):
              el.emit(Store(v_win_bufs[f], pos, Load(ckpt_v[f].buf, iadd(ck_v_off, pos))))

          el.index_map((g.r1_m,), copy_ckv, ordered=False)
      el.emit(If(cmp("gt", seg, ZERO), load_ck_blk, []))

      # 2. Short forward replay ru = 0 .. seg_len - 2 into h_win[2 + ru] and v_win[1 + ru]
      replay_len = el.tmp(imax(isub(seg_len, ONE), ZERO), "wfb_rlen")

      def replay_diag(ru: Var) -> None:
        td = el.tmp(iadd(seg_start, ru), "wfb_rtd")
        ti_lo = el.tmp(imax(ZERO, isub(td, g.t1_m1)), "wfb_rtilo")
        ti_hi = el.tmp(imin(g.t0, iadd(td, ONE)), "wfb_rtihi")
        ntiles = el.tmp(isub(ti_hi, ti_lo), "wfb_rnt")
        h_cur = el.tmp(imul(iadd(ru, Const(2, I)), g.r0_n), "wfb_rhc") if r0 > 0 else ZERO
        h_p1 = el.tmp(imul(iadd(ru, ONE), g.r0_n), "wfb_rhp1") if r0 > 0 else ZERO
        h_p2 = el.tmp(imul(ru, g.r0_n), "wfb_rhp2") if r0 > 0 else ZERO
        v_cur = el.tmp(imul(iadd(ru, ONE), g.r1_m), "wfb_rvc") if r1 > 0 else ZERO
        v_p1 = el.tmp(imul(ru, g.r1_m), "wfb_rvp1") if r1 > 0 else ZERO

        def replay_tile(axes: tuple[Var, ...]) -> None:
          _emit_blocked_2d_fwd_tile(
            el, wf, plan, g, td, ti_lo, axes[0], h_win_bufs, v_win_bufs, h_cur, h_p1, h_p2, v_cur, v_p1, prefix="br"
          )

        el.index_map((ntiles,), replay_tile, ordered=False)

      el.for_range(ZERO, replay_len, replay_diag, name="wfb_ru")

      # 3. Reverse sweep bu = seg_len - 1 down to 0 over parallel macro-diagonals
      def back_diag(bu_rev: Var) -> None:
        bu = el.tmp(isub(isub(seg_len, ONE), bu_rev), "wfb_bu")
        td = el.tmp(iadd(seg_start, bu), "wfb_btd")
        ti_lo = el.tmp(imax(ZERO, isub(td, g.t1_m1)), "wfb_btilo")
        ti_hi = el.tmp(imin(g.t0, iadd(td, ONE)), "wfb_btihi")
        ntiles = el.tmp(isub(ti_hi, ti_lo), "wfb_bnt")

        h_p1 = el.tmp(imul(iadd(bu, ONE), g.r0_n), "wfb_bhp1") if r0 > 0 else ZERO
        h_p2 = el.tmp(imul(bu, g.r0_n), "wfb_bhp2") if r0 > 0 else ZERO
        v_p1 = el.tmp(imul(bu, g.r1_m), "wfb_bvp1") if r1 > 0 else ZERO

        dh_w = el.tmp(imul(ops.imod(td, Const(2, I)), g.r0_n), "wfb_dhw") if r0 > 0 else ZERO
        dh_r = el.tmp(imul(ops.imod(iadd(td, ONE), Const(2, I)), g.r0_n), "wfb_dhr") if r0 > 0 else ZERO
        dv_w = el.tmp(imul(ops.imod(td, Const(2, I)), g.r1_m), "wfb_dvw") if r1 > 0 else ZERO
        dv_r = el.tmp(imul(ops.imod(iadd(td, ONE), Const(2, I)), g.r1_m), "wfb_dvr") if r1 > 0 else ZERO
        dc_w = el.tmp(imul(ops.imod(td, Const(3, I)), dc_plane), "wfb_dcw") if (r0 > 0 and r1 > 0) else ZERO
        dc_r = (
          el.tmp(imul(ops.imod(iadd(td, Const(2, I)), Const(3, I)), dc_plane), "wfb_dcr")
          if (r0 > 0 and r1 > 0)
          else ZERO
        )

        def back_tile(axes: tuple[Var, ...]) -> None:
          primal = [Var(f"bb_pr{f}", BufType(r.type.strong)) for f, r in enumerate(wf.results)]
          for pb in primal:
            el.emit(Alloc(pb, Const(full_elems, I), zero=True, stack=True))
          adj_tile = {f: Var(f"bb_aj{f}", BufType(wf.results[f].type.strong)) for f in live_sorted}
          for ab in adj_tile.values():
            el.emit(Alloc(ab, Const(full_elems, I), zero=True, stack=True))

          ti = el.tmp(iadd(ti_lo, axes[0]), "bb_ti")
          tj = el.tmp(isub(td, ti), "bb_tj")
          q0_lo = el.tmp(imul(ti, Const(b0, I)), "bb_q0l")
          q1_lo = el.tmp(imul(tj, Const(b1, I)), "bb_q1l")
          tile_h = el.tmp(imin(Const(b0, I), isub(g.m, q0_lo)), "bb_th")
          tile_w = el.tmp(imin(Const(b1, I), isub(g.n, q1_lo)), "bb_tw")

          # (a) Load North, NW, and West primal halos into primal[f]
          if r0 > 0:
            n_blk: list[Stmt] = []
            with el.in_block(n_blk):
              for r in range(r0):
                h_nb = el.tmp(iadd(iadd(h_p1, imul(Const(r, I), g.n)), q1_lo), f"bb_hnb{r}")

                def ld_n(lu1: Var, _r=r, _nb=h_nb) -> None:
                  dst = iadd(Const(_r * full_w + r1, I), lu1)
                  src = iadd(_nb, lu1)
                  for f in range(k_fields):
                    el.emit(Store(primal[f], dst, Load(h_win_bufs[f], src)))

                el.for_range(ZERO, tile_w, ld_n, simd=True, name=f"bb_nu{r}")
                if r1 > 0:
                  nw_blk: list[Stmt] = []
                  with el.in_block(nw_blk):
                    h_nwb = el.tmp(iadd(iadd(h_p2, imul(Const(r, I), g.n)), isub(q1_lo, Const(r1, I))), f"bb_nwb{r}")
                    for c in range(r1):
                      for f in range(k_fields):
                        el.emit(
                          Store(primal[f], Const(r * full_w + c, I), Load(h_win_bufs[f], iadd(h_nwb, Const(c, I))))
                        )
                  el.emit(If(cmp("gt", tj, ZERO), nw_blk, []))
            el.emit(If(cmp("gt", ti, ZERO), n_blk, []))

          if r1 > 0:
            w_blk: list[Stmt] = []
            with el.in_block(w_blk):

              def ld_w(lu0: Var) -> None:
                v_rr = el.tmp(iadd(v_p1, imul(iadd(q0_lo, lu0), Const(r1, I))), "bb_vrr")
                dst_row = imul(iadd(Const(r0, I), lu0), Const(full_w, I))
                for c in range(r1):
                  for f in range(k_fields):
                    el.emit(Store(primal[f], iadd(dst_row, Const(c, I)), Load(v_win_bufs[f], iadd(v_rr, Const(c, I)))))

              el.for_range(ZERO, tile_h, ld_w, simd=False, name="bb_wu")
            el.emit(If(cmp("gt", tj, ZERO), w_blk, []))

          # (b) Local forward replay of the tile into primal[f]
          def fwd_u0(u0: Var) -> None:
            q0 = el.tmp(iadd(q0_lo, u0), "bb_fq0")
            c0 = el.tmp(q0 if sweep_dir > 0 else isub(g.m_m1, q0), "bb_fc0")
            cur_row = el.tmp(imul(iadd(Const(r0, I), u0), Const(full_w, I)), "bb_fcr")

            def fwd_u1(u1: Var) -> None:
              q1 = el.tmp(iadd(q1_lo, u1), "bb_fq1")
              c1 = el.tmp(q1 if sweep_dir > 0 else isub(g.n_m1, q1), "bb_fc1")
              coords = (c0, c1)
              preds: list[tuple[Var, ...]] = []
              for k, (m0, m1) in enumerate(sweep_offsets):
                cond_parts: list[Expr] = []
                if m0 > 0:
                  cond_parts.append(cmp("ge", q0, Const(m0, I)))
                if m1 > 0:
                  cond_parts.append(cmp("ge", q1, Const(m1, I)))
                in_k = el.tmp(
                  cond_parts[0] if len(cond_parts) == 1 else ops.land(cond_parts[0], cond_parts[1]), f"bb_fin{k}"
                )
                p_row = imul(iadd(Const(r0 - m0, I), u0), Const(full_w, I))
                p_col = iadd(Const(r1 - m1, I), u1)
                load_at = iadd(p_row, p_col)
                pvars = tuple(Var(f"bb_fp{k}_{f}", wf.results[f].type.strong) for f in range(k_fields))
                for f, pv in enumerate(pvars):
                  el.emit(Assign(pv, ops.select(in_k, Load(primal[f], load_at), _boundary_expr(wf, coords, k, f))))
                preds.append(pvars)

              vals = _clone_and_eval_step(el, wf, coords, tuple(preds))
              dst = iadd(cur_row, iadd(Const(r1, I), u1))
              for f, v in enumerate(vals):
                el.emit(Store(primal[f], dst, v))

            el.for_range(ZERO, tile_w, fwd_u1, simd=False, name="bb_fu1")

          el.for_range(ZERO, tile_h, fwd_u0, simd=False, name="bb_fu0")

          # (c) Seed adj_tile[f] from corner + South, East, SE incoming adjoints
          if sweep_dir > 0:
            is_corner = ops.land(cmp("eq", ti, g.t0_m1), cmp("eq", tj, g.t1_m1))
            corner_at = iadd(
              imul(iadd(Const(r0, I), isub(tile_h, ONE)), Const(full_w, I)), iadd(Const(r1, I), isub(tile_w, ONE))
            )
          else:
            is_corner = ops.land(cmp("eq", ti, ZERO), cmp("eq", tj, ZERO))
            corner_at = Const(r0 * full_w + r1, I)
          seed_stmts = [Store(adj_tile[f], corner_at, g_results[f]) for f in live_sorted if g_results[f] is not None]
          if seed_stmts:
            el.emit(If(is_corner, seed_stmts, []))

          if r0 > 0:
            s_blk: list[Stmt] = []
            with el.in_block(s_blk):
              for r in range(r0):
                dh_sb = el.tmp(iadd(iadd(dh_r, imul(Const(r, I), g.n)), q1_lo), f"bb_dhs{r}")

                def add_south(su1: Var, _r=r, _sb=dh_sb) -> None:
                  dst = iadd(Const((b0 + _r) * full_w + r1, I), su1)
                  src = iadd(_sb, su1)
                  for f in live_sorted:
                    ft = wf.results[f].type.strong
                    el.emit(
                      Store(adj_tile[f], dst, ops.prim("add", (Load(adj_tile[f], dst), Load(dh_buf[f], src)), ft))
                    )

                el.for_range(ZERO, tile_w, add_south, simd=True, name=f"bb_asu{r}")
            el.emit(If(cmp("lt", ti, g.t0_m1), s_blk, []))

          if r1 > 0:
            e_blk: list[Stmt] = []
            with el.in_block(e_blk):

              def add_east(eu0: Var) -> None:
                dv_er = el.tmp(iadd(dv_r, imul(iadd(q0_lo, eu0), Const(r1, I))), "bb_dve")
                dst_row = imul(iadd(Const(r0, I), eu0), Const(full_w, I))
                for c in range(r1):
                  dst = iadd(dst_row, Const(b1 + c, I))
                  src = iadd(dv_er, Const(c, I))
                  for f in live_sorted:
                    ft = wf.results[f].type.strong
                    el.emit(
                      Store(adj_tile[f], dst, ops.prim("add", (Load(adj_tile[f], dst), Load(dv_buf[f], src)), ft))
                    )

              el.for_range(ZERO, tile_h, add_east, simd=False, name="bb_aeu")
            el.emit(If(cmp("lt", tj, g.t1_m1), e_blk, []))

          if r0 > 0 and r1 > 0:
            se_blk: list[Stmt] = []
            with el.in_block(se_blk):
              dc_sb = el.tmp(iadd(dc_r, imul(iadd(tj, ONE), Const(r0_r1, I))), "bb_dcse")
              for r in range(r0):
                for c in range(r1):
                  dst = Const((b0 + r) * full_w + (b1 + c), I)
                  src = iadd(dc_sb, Const(r * r1 + c, I))
                  for f in live_sorted:
                    ft = wf.results[f].type.strong
                    el.emit(
                      Store(adj_tile[f], dst, ops.prim("add", (Load(adj_tile[f], dst), Load(dc_buf[f], src)), ft))
                    )
            el.emit(If(ops.land(cmp("lt", ti, g.t0_m1), cmp("lt", tj, g.t1_m1)), se_blk, []))

          # (d) Local reverse sweep u0 = tile_h - 1 .. 0, u1 = tile_w - 1 .. 0
          def rev_u0(u0_rev: Var) -> None:
            u0 = el.tmp(isub(isub(tile_h, ONE), u0_rev), "bb_u0")
            q0 = el.tmp(iadd(q0_lo, u0), "bb_q0")
            c0 = el.tmp(q0 if sweep_dir > 0 else isub(g.m_m1, q0), "bb_c0")
            cur_row = el.tmp(imul(iadd(Const(r0, I), u0), Const(full_w, I)), "bb_bcr")

            def rev_u1(u1_rev: Var) -> None:
              u1 = el.tmp(isub(isub(tile_w, ONE), u1_rev), "bb_u1")
              q1 = el.tmp(iadd(q1_lo, u1), "bb_q1")
              c1 = el.tmp(q1 if sweep_dir > 0 else isub(g.n_m1, q1), "bb_c1")
              coords = (c0, c1)

              cur_at = el.tmp(iadd(cur_row, iadd(Const(r1, I), u1)), "bb_cat")
              g_cells = {f: el.tmp(Load(adj_tile[f], cur_at), f"bb_gc{f}") for f in live_sorted}

              preds: list[tuple[Var, ...]] = []
              pred_insides: list[Expr] = []
              pred_ats: list[Expr] = []
              for k, (m0, m1) in enumerate(sweep_offsets):
                cond_parts: list[Expr] = []
                if m0 > 0:
                  cond_parts.append(cmp("ge", q0, Const(m0, I)))
                if m1 > 0:
                  cond_parts.append(cmp("ge", q1, Const(m1, I)))
                in_k = el.tmp(
                  cond_parts[0] if len(cond_parts) == 1 else ops.land(cond_parts[0], cond_parts[1]), f"bb_bin{k}"
                )
                pred_insides.append(in_k)
                p_at = el.tmp(
                  iadd(imul(iadd(Const(r0 - m0, I), u0), Const(full_w, I)), iadd(Const(r1 - m1, I), u1)), f"bb_pat{k}"
                )
                pred_ats.append(p_at)
                pvars = tuple(Var(f"bb_bp{k}_{f}", wf.results[f].type.strong) for f in range(k_fields))
                for f, pv in enumerate(pvars):
                  el.emit(Assign(pv, ops.select(in_k, Load(primal[f], p_at), _boundary_expr(wf, coords, k, f))))
                preds.append(pvars)

              # SSA forward replay + exact reverse pass for this cell
              env: dict[int, Var] = {}
              local_uids: set[int] = set()
              var_objs: dict[int, Var] = {}
              for orig_c, new_c in zip(wf.coords, coords):
                if isinstance(new_c, Var):
                  env[orig_c.uid] = new_c
                else:
                  cv = Var("bb_cc", I)
                  el.emit(Assign(cv, new_c))
                  env[orig_c.uid] = cv
              for orig_grp, new_grp in zip(wf.predecessors, preds):
                for ov, nv in zip(orig_grp, new_grp):
                  env[ov.uid] = nv
                  local_uids.add(nv.uid)
                  var_objs[nv.uid] = nv

              fwd_ir, trace, end_env = _ssa_forward_block(el, clean_body, env)
              el.block.extend(fwd_ir)
              local_uids.update(_block_defined_uids(trace))

              local_adj: dict[int, Expr] = {}

              def on_outer_var(v: Var, contrib: Expr) -> None:
                if not is_float(v) or not depends(el, v):
                  return
                d_arr = get_d_free(v)
                el.emit(Store(d_arr.buf, ZERO, cast(contrib, d_arr.elt), atomic="add"))

              def on_load(ld: Load, contrib: Expr) -> None:
                if not is_float(ld) or ld.buf.uid not in el.ad_bufs:
                  return
                d_arr, root = get_d_buf(ld.buf)
                if d_arr is None:
                  return
                pos = isub(ld.index, root.arr.offset)
                el.emit(Store(d_arr.buf, pos, cast(contrib, d_arr.elt), atomic="add"))

              def add_cell_var(v: Var, contrib: Expr) -> None:
                if not is_float(v):
                  return
                if v.uid not in local_uids:
                  on_outer_var(v, contrib)
                  return
                var_objs[v.uid] = v
                prev = local_adj.get(v.uid)
                c = cast(contrib, v.type)
                local_adj[v.uid] = c if prev is None else el.tmp(ops.prim("add", (prev, c), v.type), "bb_da")

              for f in live_sorted:
                nv_ssa = subst_expr(wf.next_vals[f], end_env)
                _backprop_scalar_expr(el, nv_ssa, None, g_cells[f], add_cell_var, on_load)

              _reverse_ssa_trace(el, trace, local_adj, var_objs, local_uids, on_outer_var, on_load)

              # Accumulate predecessor adjoints into stack-local adj_tile (in-bounds) or d_bnd (OOB)
              for k in range(n_offsets):
                in_stmts: list[Stmt] = []
                oob_stmts: list[Stmt] = []
                for f in live_sorted:
                  ft = wf.results[f].type.strong
                  gp = local_adj.get(preds[k][f].uid)
                  if gp is None:
                    continue
                  in_stmts.append(
                    Store(
                      adj_tile[f],
                      pred_ats[k],
                      ops.prim("add", (Load(adj_tile[f], pred_ats[k]), cast(gp, ft)), ft),
                    )
                  )
                  if f in d_bnd:
                    d_arr = d_bnd[f]
                    gp_c = cast(gp, d_arr.elt)
                    if wf.legacy_edges and k == 2:
                      b0_s = [Store(d_arr.buf, ZERO, gp_c, atomic="add")] if depends(el, wf.boundaries[0][f]) else []
                      b1_s = [Store(d_arr.buf, ONE, gp_c, atomic="add")] if depends(el, wf.boundaries[1][f]) else []
                      bi_s = (
                        [Store(d_arr.buf, Const(n_offsets, I), gp_c, atomic="add")]
                        if depends(el, wf.initial[f])
                        else []
                      )
                      inner_if = [If(cmp("gt", coords[0], ZERO), b1_s, bi_s)] if (b1_s or bi_s) else []
                      if b0_s or inner_if:
                        oob_stmts.append(If(cmp("gt", coords[1], ZERO), b0_s, inner_if))
                    elif depends(el, wf.boundaries[k][f]):
                      oob_stmts.append(Store(d_arr.buf, Const(k, I), gp_c, atomic="add"))
                if in_stmts or oob_stmts:
                  el.emit(If(pred_insides[k], in_stmts, oob_stmts))

            el.for_range(ZERO, tile_w, rev_u1, simd=False, name="bb_ru1")

          el.for_range(ZERO, tile_h, rev_u0, simd=False, name="bb_ru0")

          # (e) Export outgoing adjoint halos from adj_tile[f]
          if r0 > 0:
            ex_n_blk: list[Stmt] = []
            with el.in_block(ex_n_blk):
              for r in range(r0):
                dh_nb = el.tmp(iadd(iadd(dh_w, imul(Const(r, I), g.n)), q1_lo), f"bb_exn{r}")

                def st_n(nu1: Var, _r=r, _nb=dh_nb) -> None:
                  src = iadd(Const(_r * full_w + r1, I), nu1)
                  dst = iadd(_nb, nu1)
                  for f in live_sorted:
                    el.emit(Store(dh_buf[f], dst, Load(adj_tile[f], src)))

                el.for_range(ZERO, tile_w, st_n, simd=True, name=f"bb_enu{r}")
                if r1 > 0:
                  ex_nw_blk: list[Stmt] = []
                  with el.in_block(ex_nw_blk):
                    dc_nwb = el.tmp(iadd(dc_w, imul(tj, Const(r0_r1, I))), f"bb_exnw{r}")
                    for c in range(r1):
                      src = Const(r * full_w + c, I)
                      dst = iadd(dc_nwb, Const(r * r1 + c, I))
                      for f in live_sorted:
                        el.emit(Store(dc_buf[f], dst, Load(adj_tile[f], src)))
                  el.emit(If(cmp("gt", tj, ZERO), ex_nw_blk, []))
            el.emit(If(cmp("gt", ti, ZERO), ex_n_blk, []))

          if r1 > 0:
            ex_w_blk: list[Stmt] = []
            with el.in_block(ex_w_blk):

              def st_w(wu0: Var) -> None:
                dv_wr = el.tmp(iadd(dv_w, imul(iadd(q0_lo, wu0), Const(r1, I))), "bb_exw")
                src_row = imul(iadd(Const(r0, I), wu0), Const(full_w, I))
                for c in range(r1):
                  src = iadd(src_row, Const(c, I))
                  dst = iadd(dv_wr, Const(c, I))
                  for f in live_sorted:
                    el.emit(Store(dv_buf[f], dst, Load(adj_tile[f], src)))

              el.for_range(ZERO, tile_h, st_w, simd=False, name="bb_ewu")
            el.emit(If(cmp("gt", tj, ZERO), ex_w_blk, []))

        el.index_map((ntiles,), back_tile, ordered=False)

      el.for_range(ZERO, seg_len, back_diag, name="wfb_bu_rev")

    el.for_range(ZERO, g.n_segs, seg_body, name="wfb_seg_rev")
    el.emit(ReleaseScope(bwd_scope))

  el.emit(If(g.nonempty, bwd_live, bwd_empty))
  if alloc_blk:
    el.block[insert_pos:insert_pos] = alloc_blk

  for uid, d_arr in d_bufs.items():
    el.record_store(d_arr)
    root = active_roots[uid]
    out_arr = d_arr if d_arr.elt is root.arr.elt else el.cast_array(d_arr, root.arr.elt)
    tape.add(el, root.arr, out_arr)

  for orig_v, d_arr in d_free.values():
    el.record_store(d_arr)
    tape.push(el, orig_v, cast(Load(d_arr.buf, ZERO), orig_v.type))

  for f, d_arr in d_bnd.items():
    el.record_store(d_arr)
    for k in range(n_offsets):
      if depends(el, wf.boundaries[k][f]):
        tape.push(el, wf.boundaries[k][f], cast(Load(d_arr.buf, Const(k, I)), wf.boundaries[k][f].type))
    if depends(el, wf.initial[f]):
      tape.push(el, wf.initial[f], cast(Load(d_arr.buf, Const(n_offsets, I)), wf.initial[f].type))
