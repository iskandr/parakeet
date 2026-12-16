"""2D / banded anti-diagonal wavefront semiring DP and checkpointed differentiable alignment."""

from __future__ import annotations

import math

from ..errors import TypeInferenceError, UnsupportedError
from ..ndtypes import Int64
from ..syntax import ir, ops
from ..syntax.ir import Assign, Const, Expr, ForRange, If, IndexWavefront, Load, Store, Var
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, idiv, imax, imin, imul, isub
from ..syntax.records import record_type
from ..syntax.values import ArrayVal, describe
from .adverbs import libfunction


def _flatten_state(el, v, what: str) -> tuple[list[Expr], object]:
  if isinstance(v, Expr):
    return [v], lambda xs: xs[0]
  if isinstance(v, ArrayVal) and v.rank == 0:
    return [el.as_scalar(v, what)], lambda xs: xs[0]
  if rec := record_type(v):
    leaves, rb = _flatten_state(el, rec.values(v), what)
    return leaves, lambda xs, _r=rec, _rb=rb: _r.build(_rb(xs))
  if isinstance(v, tuple):
    parts = [_flatten_state(el, x, what) for x in v]
    flat: list[Expr] = []
    cnts: list[int] = []
    for ls, _ in parts:
      flat.extend(ls)
      cnts.append(len(ls))

    def rebuild(xs, _parts=parts, _cnts=cnts):
      out = []
      pos = 0
      for (_, rb), c in zip(_parts, _cnts):
        out.append(rb(xs[pos : pos + c]))
        pos += c
      return tuple(out)

    return flat, rebuild
  raise el.error(TypeInferenceError, f"{what} must be a scalar or tuple/record of scalars, got {describe(v)}")


def _emit_wavefront(el, wf: IndexWavefront) -> None:
  el.emit(wf)


@libfunction("wavefront")
def wavefront(
  el,
  step_fn,
  shape,
  init_top,
  init_left=None,
  *,
  init_corner=None,
  band=None,
  track_max=False,
  offsets=None,
  normal=None,
):
  """2D / banded anti-diagonal wavefront dynamic programming (O(M) memory, zero M x N table).

  ``step_fn(top, left, diag, i, j) -> next_state`` computes cell ``(i, j)`` from its
  three causal predecessors.  State may be a scalar or a ``NamedTuple`` / frozen
  ``@dataclass`` / tuple of scalars (e.g. 3-state Gotoh affine-gap alignment).
  When ``track_max=True``, returns ``(final_state, max_val, best_i, best_j)``.
  """
  sh = el.shape_tuple(shape, "wavefront shape")
  if offsets is not None:
    if init_left is not None or init_corner is not None or band is not None or el.static_bool(track_max, "track_max"):
      raise el.error(UnsupportedError, "wavefront(offsets=...) takes one boundary state for out-of-domain neighbors")
    return _stencil(el, step_fn, sh, init_top, offsets, normal)
  if normal is not None:
    raise el.error(TypeInferenceError, "wavefront normal requires explicit offsets")
  if init_left is None:
    raise el.error(TypeInferenceError, "legacy 2D wavefront requires init_left")
  if len(sh) != 2:
    raise el.error(TypeInferenceError, f"wavefront() shape must have 2 dimensions, got {len(sh)}")
  m, n = el.tmp(sh[0], "m"), el.tmp(sh[1], "n")
  top_leaves, rebuild = _flatten_state(el, init_top, "init_top")
  left_leaves, _ = _flatten_state(el, init_left, "init_left")
  corner_leaves = top_leaves if init_corner is None else _flatten_state(el, init_corner, "init_corner")[0]
  if not (len(top_leaves) == len(left_leaves) == len(corner_leaves)):
    raise el.error(TypeInferenceError, "wavefront() init_top, init_left, and init_corner must have matching shapes")

  from ..ndtypes import join

  field_types = [join(join(a.type, b.type), c.type).strong for a, b, c in zip(top_leaves, left_leaves, corner_leaves)]
  k_fields = len(field_types)
  band_e = None if band is None else el.as_index(band, "band")
  do_max = el.static_bool(track_max, "track_max") if not isinstance(track_max, bool) else track_max

  i_var = Var("wf_i", I)
  j_var = Var("wf_j", I)
  el.nonneg.update((i_var.uid, j_var.uid))
  el.upper[i_var.uid] = m
  el.upper[j_var.uid] = n

  top_vars = tuple(Var(f"top_{f}", field_types[f]) for f in range(k_fields))
  left_vars = tuple(Var(f"left_{f}", field_types[f]) for f in range(k_fields))
  diag_vars = tuple(Var(f"diag_{f}", field_types[f]) for f in range(k_fields))

  wf_scope = el.new_scope("wavefront")
  body: list = []
  with el.in_block(body, wf_scope, loop=True):
    nxt = el.call(step_fn, [rebuild(top_vars), rebuild(left_vars), rebuild(diag_vars), i_var, j_var])
    nxt_leaves, _ = _flatten_state(el, nxt, "wavefront step_fn")
    if len(nxt_leaves) != k_fields:
      raise el.error(TypeInferenceError, f"wavefront step_fn returned {len(nxt_leaves)} fields, expected {k_fields}")
    nxt_cast = tuple(cast(v, field_types[f]) for f, v in enumerate(nxt_leaves))

  res_vars = tuple(Var(f"wf_res{f}", field_types[f]) for f in range(k_fields))
  for rv in res_vars:
    el.mutables.add(rv.uid)

  max_var = best_i = best_j = None
  if do_max:
    max_var = Var("wf_max", field_types[0])
    best_i = Var("wf_bi", Int64)
    best_j = Var("wf_bj", Int64)
    el.mutables.update((max_var.uid, best_i.uid, best_j.uid))

  _emit_wavefront(
    el,
    IndexWavefront(
      (m, n),
      (i_var, j_var),
      ((1, 0), (0, 1), (1, 1)),
      (top_vars, left_vars, diag_vars),
      tuple(
        tuple(cast(x, t) for x, t in zip(fields, field_types)) for fields in (top_leaves, left_leaves, corner_leaves)
      ),
      tuple(cast(x, t) for x, t in zip(corner_leaves, field_types)),
      body,
      nxt_cast,
      res_vars,
      wf_scope,
      legacy_edges=True,
      band=band_e,
      track_max=do_max,
      max_val=max_var,
      best_i=best_i,
      best_j=best_j,
      loc=el.loc(),
    ),
  )
  final_state = rebuild(res_vars)
  if do_max:
    return (final_state, max_var, best_i, best_j)
  return final_state


def _schedule_normal(el, deltas, rank, requested):
  """Find an integer separating normal. Verify every lag before accepting it."""
  if requested is not None:
    if not isinstance(requested, tuple) or len(requested) != rank:
      raise el.error(TypeInferenceError, "wavefront normal must have one integer per dimension")
    h = [el.static_int(x, "wavefront normal") for x in requested]
  else:
    h = [1] * rank
    for _ in range(256):
      violated = next((d for d in deltas if sum(a * b for a, b in zip(h, d)) <= 0), None)
      if violated is None:
        break
      h = [a + b for a, b in zip(h, violated)]
  if any(sum(a * b for a, b in zip(h, d)) <= 0 for d in deltas):
    raise el.error(UnsupportedError, "wavefront needs a normal with positive lag for every offset")
  gcd = math.gcd(*h)
  return tuple(n // gcd for n in h)


def _stencil(el, step, shape, boundary, offsets, normal):
  rank = len(shape)
  if rank < 2 or not isinstance(offsets, tuple) or not offsets:
    raise el.error(TypeInferenceError, "wavefront offsets require a nonempty static tuple on a rank >= 2 domain")
  deltas = []
  for offset in offsets:
    if not isinstance(offset, tuple) or len(offset) != rank:
      raise el.error(TypeInferenceError, f"wavefront offsets must have {rank} components")
    delta = tuple(el.static_int(x, "wavefront offset") for x in offset)
    if not any(delta):
      raise el.error(UnsupportedError, "wavefront offsets must be nonzero")
    deltas.append(delta)
  normal = _schedule_normal(el, deltas, rank, normal)
  dims = el.check_dims(shape)
  fields, rebuild = _flatten_state(el, boundary, "wavefront boundary")
  coords = tuple(Var("wf_coord", I) for _ in dims)
  for coord, dim in zip(coords, dims):
    el.nonneg.add(coord.uid)
    el.upper[coord.uid] = dim
  predecessors = tuple(tuple(Var("wf_prev", e.type.strong) for e in fields) for _ in deltas)
  scope = el.new_scope("wavefront")
  body = []
  with el.in_block(body, scope, loop=True):
    value = el.call(step, [tuple(rebuild(pred) for pred in predecessors), coords])
    nxt, _ = _flatten_state(el, value, "wavefront step")
    if len(nxt) != len(fields):
      raise el.error(TypeInferenceError, "wavefront step must return one value for every boundary state field")

  expressions = [e for stmt in ir.walk_stmts(body) for e in ir.stmt_exprs(stmt)]
  if any(not isinstance(stmt, (Assign, If, ir.Check, ir.Comment)) for stmt in ir.walk_stmts(body)) or any(
    isinstance(x, ir.RtCall) and not x.pure for e in (*expressions, *nxt) for x in ir.walk_expr(e)
  ):
    raise el.error(UnsupportedError, "wavefront step must be a pure scalar computation")
  results = tuple(Var("wf_result", e.type.strong) for e in fields)
  el.mutables.update(v.uid for v in results)
  init = tuple(cast(e, v.type) for e, v in zip(fields, results))
  _emit_wavefront(
    el,
    IndexWavefront(
      dims,
      coords,
      tuple(deltas),
      predecessors,
      (init,) * len(deltas),
      init,
      body,
      tuple(cast(e, v.type) for e, v in zip(nxt, results)),
      results,
      scope,
      normal=normal,
      loc=el.loc(),
    ),
  )
  return rebuild(results)


@libfunction("batched_wavefront")
def batched_wavefront(
  el, step_fn, m_lens, n_lens, init_top, init_left, *, init_corner=None, band=None, track_max=False
):
  """GPU- and multicore-friendly batched 2D anti-diagonal DP over ``B`` variable-length pairs.

  Allocates a single contiguous ``(B, 3, max_m)`` ring buffer before the parallel
  batch loop so all ``B`` alignments run concurrently on CPU, CUDA, and Apple Metal
  GPUs with zero per-thread allocation.
  ``step_fn(b, top, left, diag, i, j) -> next_state``.
  """
  ms = el.as_concrete(el.as_array(m_lens, "m_lens"))
  ns = el.as_concrete(el.as_array(n_lens, "n_lens"))
  if ms.rank != 1 or ns.rank != 1:
    raise el.error(TypeInferenceError, "batched_wavefront() expects 1D length arrays m_lens and n_lens")
  B = ms.shape[0]
  if el.options.bounds_check:
    el.check(cmp("eq", B, ns.shape[0]), "ValueError", "m_lens and n_lens must have the same batch length")

  top_leaves, rebuild = _flatten_state(el, init_top, "init_top")
  left_leaves, _ = _flatten_state(el, init_left, "init_left")
  corner_leaves = top_leaves if init_corner is None else _flatten_state(el, init_corner, "init_corner")[0]
  from ..ndtypes import join

  field_types = [join(join(a.type, b.type), c.type).strong for a, b, c in zip(top_leaves, left_leaves, corner_leaves)]
  k_fields = len(field_types)
  band_e = None if band is None else el.as_index(band, "band")
  do_max = el.static_bool(track_max, "track_max") if not isinstance(track_max, bool) else track_max

  # Compute max_m = max(1, max(m_lens)) once outside the parallel loop (safe on empty batch B == 0)
  from .numpy_lib import amax

  max_m = Var("max_m", I)
  el.mutables.add(max_m.uid)
  el.emit(Assign(max_m, ONE))
  bm_blk: list = []
  with el.in_block(bm_blk):
    el.emit(Assign(max_m, imax(ONE, cast(el.as_scalar(amax(el, ms, None, keepdims=False)), I))))
  el.emit(If(cmp("gt", B, ZERO), bm_blk, []))
  stride_b = el.tmp(imul(Const(3, I), max_m), "wf_sb")
  rings = [el.alloc_array(field_types[f], (imul(B, stride_b),), label=f"bwf_r{f}") for f in range(k_fields)]
  out_fields = [el.alloc_array(field_types[f], (B,), label=f"bwf_out{f}") for f in range(k_fields)]
  out_max = el.alloc_array(field_types[0], (B,), label="bwf_max") if do_max else None
  out_bi = el.alloc_array(Int64, (B,), label="bwf_bi") if do_max else None
  out_bj = el.alloc_array(Int64, (B,), label="bwf_bj") if do_max else None

  def run_one(idx):
    b = idx[0]
    m = el.tmp(cast(el.elem(ms, (b,)), I), "m")
    n = el.tmp(cast(el.elem(ns, (b,)), I), "n")
    b_off = el.tmp(imul(b, stride_b), "boff")
    for f in range(k_fields):
      el.emit(Store(out_fields[f].buf, b, cast(corner_leaves[f], field_types[f])))
    if do_max:
      el.emit(Store(out_max.buf, b, cast(corner_leaves[0], field_types[0])))
      el.emit(Store(out_bi.buf, b, Const(-1, Int64)))
      el.emit(Store(out_bj.buf, b, Const(-1, Int64)))

    non_empty: list = []
    with el.in_block(non_empty):
      mval = Var("bmv", field_types[0]) if do_max else None
      bi = Var("bbi", Int64) if do_max else None
      bj = Var("bbj", Int64) if do_max else None
      if do_max:
        el.mutables.update((mval.uid, bi.uid, bj.uid))
        el.emit(Assign(mval, cast(corner_leaves[0], field_types[0])))
        el.emit(Assign(bi, Const(-1, Int64)))
        el.emit(Assign(bj, Const(-1, Int64)))
      num_d = el.tmp(isub(iadd(m, n), ONE), "nd")
      d = Var("d", I)
      el.nonneg.add(d.uid)
      dsc = el.new_scope("loop")
      dbody: list = []
      with el.in_block(dbody, dsc, loop=True):
        cs = el.tmp(iadd(b_off, imul(ops.imod(d, Const(3, I)), max_m)), "cs")
        p1 = el.tmp(iadd(b_off, imul(ops.imod(iadd(d, Const(2, I)), Const(3, I)), max_m)), "p1")
        p2 = el.tmp(iadd(b_off, imul(ops.imod(iadd(d, ONE), Const(3, I)), max_m)), "p2")
        ilo = imax(ZERO, isub(d, isub(n, ONE)))
        ihi = imin(isub(m, ONE), d)
        if band_e is not None:
          ilo = imax(ilo, idiv(iadd(isub(d, band_e), ONE), Const(2, I)))
          ihi = imin(ihi, idiv(iadd(d, band_e), Const(2, I)))
        ilo_v = el.tmp(ilo, "ilo")
        ihi_v = el.tmp(iadd(ihi, ONE), "ihi")
        iv = Var("i", I)
        el.nonneg.add(iv.uid)
        isc = el.new_scope("loop")
        ibody: list = []
        with el.in_block(ibody, isc, loop=True):
          jv = el.tmp(isub(d, iv), "j")
          ht = cmp("gt", iv, ZERO)
          hl = cmp("gt", jv, ZERO)
          if band_e is not None:
            ht = ops.land(ht, cmp("le", isub(jv, isub(iv, ONE)), band_e))
            hl = ops.land(hl, cmp("le", isub(iv, isub(jv, ONE)), band_e))
          hd = ops.land(cmp("gt", iv, ZERO), cmp("gt", jv, ZERO))
          sim1 = el.tmp(imax(isub(iv, ONE), ZERO), "im1")
          tvs, lvs, dvs = [], [], []
          for f in range(k_fields):
            ft = field_types[f]
            rb = rings[f].buf
            df = ops.select(
              cmp("gt", jv, ZERO),
              cast(top_leaves[f], ft),
              ops.select(cmp("gt", iv, ZERO), cast(left_leaves[f], ft), cast(corner_leaves[f], ft)),
            )
            tvs.append(el.tmp(ops.select(ht, Load(rb, iadd(p1, sim1)), cast(top_leaves[f], ft)), f"t{f}"))
            lvs.append(el.tmp(ops.select(hl, Load(rb, iadd(p1, iv)), cast(left_leaves[f], ft)), f"l{f}"))
            dvs.append(el.tmp(ops.select(hd, Load(rb, iadd(p2, sim1)), df), f"dg{f}"))
          nxt = el.call(step_fn, [b, rebuild(tvs), rebuild(lvs), rebuild(dvs), iv, jv])
          nleaves, _ = _flatten_state(el, nxt, "batched_wavefront step_fn")
          for f in range(k_fields):
            nv = el.tmp(cast(nleaves[f], field_types[f]), f"nv{f}")
            el.emit(Store(rings[f].buf, iadd(cs, iv), nv))
            if f == 0 and do_max:
              el.emit(
                If(
                  cmp("gt", nv, mval), [Assign(mval, nv), Assign(bi, cast(iv, Int64)), Assign(bj, cast(jv, Int64))], []
                )
              )
        el.emit(ForRange(iv, ilo_v, ihi_v, ONE, ibody, isc))
      el.emit(ForRange(d, ZERO, num_d, ONE, dbody, dsc))
      last_base = el.tmp(iadd(b_off, imul(ops.imod(isub(num_d, ONE), Const(3, I)), max_m)), "lb")
      last_pos = el.tmp(iadd(last_base, isub(m, ONE)), "lp")
      store_last = [Store(out_fields[f].buf, b, Load(rings[f].buf, last_pos)) for f in range(k_fields)]
      if band_e is not None:
        el.emit(If(cmp("le", imax(isub(m, n), isub(n, m)), band_e), store_last, []))
      else:
        for st in store_last:
          el.emit(st)
      if do_max:
        el.emit(Store(out_max.buf, b, mval))
        el.emit(Store(out_bi.buf, b, bi))
        el.emit(Store(out_bj.buf, b, bj))

    el.emit(If(ops.land(cmp("gt", m, ZERO), cmp("gt", n, ZERO)), non_empty, []))

  el.index_map((B,), run_one, ordered=False)
  final_out = rebuild(out_fields)
  if do_max:
    return (final_out, out_max, out_bi, out_bj)
  return final_out


# ---------------------------------------------------------------------------
# Differentiable Soft-Smith-Waterman / Soft-Needleman-Wunsch (Law 2 checkpointed)
# ---------------------------------------------------------------------------


def _lse2(a: Expr, b: Expr, inv_tau: Expr, tau: Expr, elt) -> Expr:
  m = ops.prim("max", (a, b), elt)
  da = ops.prim("mul", (ops.prim("sub", (a, m), elt), inv_tau), elt)
  db = ops.prim("mul", (ops.prim("sub", (b, m), elt), inv_tau), elt)
  s = ops.prim("add", (ops.prim("exp", (da,), elt), ops.prim("exp", (db,), elt)), elt)
  return ops.select(
    ops.prim("isfinite", (m,), ops.Bool),
    ops.prim("add", (m, ops.prim("mul", (tau, ops.prim("log", (s,), elt)), elt)), elt),
    m,
  )


def _lse3(a: Expr, b: Expr, c: Expr, inv_tau: Expr, tau: Expr, elt) -> Expr:
  m = ops.prim("max", (ops.prim("max", (a, b), elt), c), elt)
  ea = ops.prim("exp", (ops.prim("mul", (ops.prim("sub", (a, m), elt), inv_tau), elt),), elt)
  eb = ops.prim("exp", (ops.prim("mul", (ops.prim("sub", (b, m), elt), inv_tau), elt),), elt)
  ec = ops.prim("exp", (ops.prim("mul", (ops.prim("sub", (c, m), elt), inv_tau), elt),), elt)
  s = ops.prim("add", (ops.prim("add", (ea, eb), elt), ec), elt)
  return ops.select(
    ops.prim("isfinite", (m,), ops.Bool),
    ops.prim("add", (m, ops.prim("mul", (tau, ops.prim("log", (s,), elt)), elt)), elt),
    m,
  )


def _lse4(a: Expr, b: Expr, c: Expr, d: Expr, inv_tau: Expr, tau: Expr, elt) -> Expr:
  m = ops.prim("max", (ops.prim("max", (a, b), elt), ops.prim("max", (c, d), elt)), elt)
  ea = ops.prim("exp", (ops.prim("mul", (ops.prim("sub", (a, m), elt), inv_tau), elt),), elt)
  eb = ops.prim("exp", (ops.prim("mul", (ops.prim("sub", (b, m), elt), inv_tau), elt),), elt)
  ec = ops.prim("exp", (ops.prim("mul", (ops.prim("sub", (c, m), elt), inv_tau), elt),), elt)
  ed = ops.prim("exp", (ops.prim("mul", (ops.prim("sub", (d, m), elt), inv_tau), elt),), elt)
  s = ops.prim("add", (ops.prim("add", (ea, eb), elt), ops.prim("add", (ec, ed), elt)), elt)
  return ops.select(
    ops.prim("isfinite", (m,), ops.Bool),
    ops.prim("add", (m, ops.prim("mul", (tau, ops.prim("log", (s,), elt)), elt)), elt),
    m,
  )


def _emit_soft_row_step(
  el,
  scores: ArrayVal,
  gap: Expr,
  inv_tau: Expr,
  tau: Expr,
  elt,
  is_local: bool,
  band: Expr | None,
  i: Expr,
  N: Expr,
  prev_buf: Var,
  prev_off: Expr,
  cur_buf: Var,
  cur_off: Expr,
  tot_var: Var | None,
) -> None:
  """Compute row ``i`` of soft-SW / soft-NW from ``prev_buf`` into ``cur_buf``."""
  jlo = ZERO if band is None else el.tmp(imax(ZERO, isub(i, band)), "jlo")
  jhi = N if band is None else el.tmp(imin(N, iadd(iadd(i, band), ONE)), "jhi")
  zero_f = Const(0.0, elt)
  neginf = Const(-math.inf, elt)
  j = Var("j", I)
  el.nonneg.add(j.uid)
  jsc = el.new_scope("loop")
  jbody: list = []
  with el.in_block(jbody, jsc, loop=True):
    jm1 = el.tmp(imax(isub(j, ONE), ZERO), "jm1")
    top_in_band = ops.TRUE if band is None else cmp("le", isub(j, isub(i, ONE)), band)
    left_in_band = ops.TRUE if band is None else cmp("le", isub(i, isub(j, ONE)), band)

    top_bnd = zero_f if is_local else ops.prim("mul", (cast(iadd(j, ONE), elt), gap), elt)
    left_bnd = zero_f if is_local else ops.prim("mul", (cast(iadd(i, ONE), elt), gap), elt)
    diag_bnd = (
      zero_f
      if is_local
      else ops.select(
        cmp("gt", j, ZERO),
        ops.prim("mul", (cast(j, elt), gap), elt),
        ops.select(cmp("gt", i, ZERO), ops.prim("mul", (cast(i, elt), gap), elt), zero_f),
      )
    )
    oob_val = zero_f if is_local else neginf

    top_v = el.tmp(
      ops.select(cmp("gt", i, ZERO), ops.select(top_in_band, Load(prev_buf, iadd(prev_off, j)), oob_val), top_bnd),
      "topv",
    )
    left_v = el.tmp(
      ops.select(cmp("gt", j, ZERO), ops.select(left_in_band, Load(cur_buf, iadd(cur_off, jm1)), oob_val), left_bnd),
      "leftv",
    )
    diag_v = el.tmp(
      ops.select(ops.land(cmp("gt", i, ZERO), cmp("gt", j, ZERO)), Load(prev_buf, iadd(prev_off, jm1)), diag_bnd),
      "diagv",
    )

    c_diag = el.tmp(ops.prim("add", (diag_v, el.elem(scores, (i, j))), elt), "cd")
    c_top = el.tmp(ops.prim("add", (top_v, gap), elt), "ct")
    c_left = el.tmp(ops.prim("add", (left_v, gap), elt), "cl")
    if is_local:
      h_ij = el.tmp(_lse4(zero_f, c_diag, c_top, c_left, inv_tau, tau, elt), "hij")
      if tot_var is not None:
        el.emit(Assign(tot_var, _lse2(tot_var, h_ij, inv_tau, tau, elt)))
    else:
      h_ij = el.tmp(_lse3(c_diag, c_top, c_left, inv_tau, tau, elt), "hij")
    el.emit(Store(cur_buf, iadd(cur_off, j), h_ij))
  el.emit(ForRange(j, jlo, jhi, ONE, jbody, jsc))


@libfunction("soft_align")
def soft_align(el, scores, gap_penalty, *, temperature=1.0, band=None, local=True):
  """Differentiable smooth log-semiring alignment (Soft-Smith-Waterman / Soft-Needleman-Wunsch).

  Uses O(N) rolling row memory in forward inference and **Law 2 checkpointed
  rematerialization** (O(sqrt(M) * N) memory, zero M x N tape) under ``pk.grad``.
  """
  sc = el.as_concrete(el.as_array(scores, "scores"))
  if sc.rank != 2 or sc.elt.kind != "f":
    raise el.error(TypeInferenceError, f"soft_align() expects a 2D float score matrix, got {describe(sc)}")
  elt = sc.elt
  gap_in = el.as_scalar(gap_penalty, "gap_penalty")
  gap = el.tmp(cast(gap_in, elt), "gap")
  tau = el.tmp(cast(el.as_scalar(temperature, "temperature"), elt), "tau")
  inv_tau = el.tmp(ops.prim("div", (Const(1.0, elt), tau), elt), "inv_tau")
  is_local = el.static_bool(local, "local") if not isinstance(local, bool) else local
  band_e = None if band is None else el.tmp(el.as_index(band, "band"), "band")
  M, N = sc.shape

  row0 = el.alloc_array(elt, (imax(N, ONE),), zero=True, label="sa_r0")
  row1 = el.alloc_array(elt, (imax(N, ONE),), zero=True, label="sa_r1")
  out_var = Var("sa_out", elt)
  el.mutables.add(out_var.uid)
  el.emit(Assign(out_var, Const(-math.inf if is_local else 0.0, elt)))

  non_empty: list = []
  with el.in_block(non_empty):
    i = Var("i", I)
    el.nonneg.add(i.uid)
    isc = el.new_scope("loop")
    ibody: list = []
    with el.in_block(ibody, isc, loop=True):
      use_even = cmp("eq", ops.imod(i, Const(2, I)), ZERO)
      even_blk: list = []
      with el.in_block(even_blk):
        _emit_soft_row_step(
          el,
          sc,
          gap,
          inv_tau,
          tau,
          elt,
          is_local,
          band_e,
          i,
          N,
          row1.buf,
          ZERO,
          row0.buf,
          ZERO,
          out_var if is_local else None,
        )
      odd_blk: list = []
      with el.in_block(odd_blk):
        _emit_soft_row_step(
          el,
          sc,
          gap,
          inv_tau,
          tau,
          elt,
          is_local,
          band_e,
          i,
          N,
          row0.buf,
          ZERO,
          row1.buf,
          ZERO,
          out_var if is_local else None,
        )
      el.emit(If(use_even, even_blk, odd_blk))
    el.emit(ForRange(i, ZERO, M, ONE, ibody, isc))
    if not is_local:
      last_even = cmp("eq", ops.imod(isub(M, ONE), Const(2, I)), ZERO)
      last_j = isub(N, ONE)
      last_val = ops.select(last_even, Load(row0.buf, last_j), Load(row1.buf, last_j))
      if band_e is not None:
        in_band = cmp("le", imax(isub(M, N), isub(N, M)), band_e)
        last_val = ops.select(in_band, last_val, Const(-math.inf, elt))
      el.emit(Assign(out_var, last_val))

  el.emit(If(ops.land(cmp("gt", M, ZERO), cmp("gt", N, ZERO)), non_empty, []))
  return out_var
