"""Hyperplane / wavefront macro-tile blocking for 2D and N-D ``IndexWavefront``.

Groups cells of causal (all non-negative offsets) and symmetrically reversed
(all non-positive offsets) ``IndexWavefront`` recurrences into axis-aligned
macro-tiles ``B_0 x ... x B_{r-1}`` and sweeps macro-hyperplanes ``td = sum(t_a)``:

- Reduces parallel barrier / kernel-launch counts by ``~B`` (e.g. 32x in 2D).
- Executes each macro-tile sequentially in row-major lexicographical order,
  preserving 100% dependency legality while delivering contiguous L1 cache hits.
- Marks the macro-hyperplane ``ParLoop`` as ``heavy=True`` so CPU multicore
  threads parallelize across macro-tiles even at moderate grid sizes.
- Preserves ``O(M + N)`` cross-tile frontier memory in 2D (triple-buffered
  horizontal strip ``H`` + double-buffered vertical strip ``V`` + tiny rolling
  stack buffer ``(R0 + 1) * (B1 + R1)`` per tile) and ``O(B * surface)`` rolling
  macro-tile ring memory in 3D+.
- Falls back cleanly (returns ``None``) whenever any offset has mixed signs
  (e.g. ``(+1, -1)`` or ``((1, -2), (0, 1))``), when ``band`` / ``track_max``
  is active, or when ``tiling=False``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

from ..ndtypes import Bool, BufType
from ..syntax import ir, ops
from ..syntax.ir import Alloc, Assign, Const, Expr, ForRange, If, Load, Scope, Store, Var
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, idiv, imax, imin, imul, iprod, isub

# GPU backends allow stack-allocated arrays up to 4096 elements per thread.
_MAX_STACK_ELEMS = 4096

# Static domains with max extent <= this threshold skip blocking overhead.
_MIN_STATIC_DIM = 8

# Default macro-tile edge lengths per target and rank.
_CPU_TILE_2D = 64
_GPU_TILE_2D = 8
_CPU_TILE_3D = 12
_GPU_TILE_3D = 4
_CPU_TILE_ND = 4
_GPU_TILE_ND = 2

# Default macro-tile edge lengths for checkpointed reverse-mode VJP (needs both
# full primal tile and adjoint tile in thread-local stack memory).
_CPU_VJP_TILE_2D = 32
_GPU_VJP_TILE_2D = 8


@dataclass(frozen=True, slots=True)
class WavefrontBlockPlan:
  """Verified macro-tile blocking plan for an ``IndexWavefront``."""

  rank: int
  sweep_dir: int  # +1 for all-nonneg forward causal, -1 for all-nonpos reverse/adjoint
  sweep_offsets: tuple[tuple[int, ...], ...]  # non-negative offsets in sweep coordinates
  max_lags: tuple[int, ...]  # per-axis max displacement in sweep coordinates
  tile_shape: tuple[int, ...]  # macro-tile edge lengths B_a >= max(max_lags[a], 1)
  is_gpu: bool


def _env_tile_override() -> int | None:
  raw = os.environ.get("PARAKEET_WAVEFRONT_TILE")
  if not raw:
    return None
  try:
    val = int(raw.strip())
  except ValueError:
    return None
  return val if val > 0 else None


def check_blocking_legality(
  offsets: tuple[tuple[int, ...], ...],
) -> tuple[int, tuple[tuple[int, ...], ...]] | None:
  """Verify strict dependency legality for axis-aligned macro-tile blocking.

  Returns ``(sweep_dir, sweep_offsets)`` where ``sweep_dir in (+1, -1)`` and
  every offset ``m`` in ``sweep_offsets`` satisfies:

  1. ``m[a] >= 0`` for every axis ``a``, and
  2. ``sum(m) > 0`` (strictly causal predecessor).

  Under this condition, every predecessor ``q' = q - m`` of a cell ``q`` in
  macro-tile ``t`` lies either in a strictly earlier macro-hyperplane
  (``sum(t') < sum(t)``) or strictly earlier in row-major lexicographical order
  within the same macro-tile ``t``.

  Returns ``None`` if offsets have mixed signs (e.g. ``(+1, -1)`` or
  ``((1, -2), (0, 1))``), forcing safe fallback to unblocked anti-diagonal
  hyperplane lowering.
  """
  if not offsets:
    return None
  rank = len(offsets[0])
  if rank < 2:
    return None
  for off in offsets:
    if len(off) != rank or not any(d != 0 for d in off):
      return None

  if all(d >= 0 for off in offsets for d in off):
    return (1, offsets)
  if all(d <= 0 for off in offsets for d in off):
    return (-1, tuple(tuple(-d for d in off) for off in offsets))
  return None


def plan_wavefront_blocking(
  s: ir.IndexWavefront,
  target=None,
  *,
  tiling: bool = True,
  tile_override: int | None = None,
  for_vjp: bool = False,
) -> WavefrontBlockPlan | None:
  """Return a verified :class:`WavefrontBlockPlan`, or ``None`` to fall back unblocked."""
  if not tiling:
    return None
  if s.band is not None or s.track_max:
    return None
  legal = check_blocking_legality(s.offsets)
  if legal is None:
    return None
  sweep_dir, sweep_offsets = legal
  rank = len(s.shape)
  if for_vjp and rank != 2:
    return None

  # Skip blocking overhead for statically tiny or statically empty grids.
  if all(isinstance(d, Const) for d in s.shape):
    static_dims = tuple(int(d.value) for d in s.shape)
    if any(d <= 0 for d in static_dims):
      return None
    if max(static_dims) <= _MIN_STATIC_DIM:
      return None

  is_gpu = bool(getattr(target, "is_gpu", False))
  max_lags = tuple(max(off[a] for off in sweep_offsets) for a in range(rank))

  override = tile_override if tile_override is not None else _env_tile_override()
  if override is not None:
    if override < 2:
      return None
    base = override
  elif for_vjp:
    base = _GPU_VJP_TILE_2D if is_gpu else _CPU_VJP_TILE_2D
  elif rank == 2:
    base = _GPU_TILE_2D if is_gpu else _CPU_TILE_2D
  elif rank == 3:
    base = _GPU_TILE_3D if is_gpu else _CPU_TILE_3D
  else:
    base = _GPU_TILE_ND if is_gpu else _CPU_TILE_ND

  tile_shape = tuple(max(base, lag, 1) for lag in max_lags)

  # Enforce thread-local stack and tile-volume bounds.
  if for_vjp:
    # Blocked 2D VJP keeps both primal and adjoint (B0 + R0) x (B1 + R1) stack tiles.
    buf_elems = (tile_shape[0] + max_lags[0]) * (tile_shape[1] + max_lags[1])
    if buf_elems > _MAX_STACK_ELEMS or len(s.results) > 6:
      return None
  elif rank == 2:
    # Forward 2D keeps a rolling (R0 + 1) x (B1 + R1) stack buffer per field.
    buf_elems = (max_lags[0] + 1) * (tile_shape[1] + max_lags[1])
    if buf_elems > _MAX_STACK_ELEMS:
      return None
  else:
    # Forward N-D uses a rolling macro-tile ring; cap tile volume to keep cache hot.
    if math.prod(tile_shape) > _MAX_STACK_ELEMS:
      return None

  return WavefrontBlockPlan(
    rank=rank,
    sweep_dir=sweep_dir,
    sweep_offsets=sweep_offsets,
    max_lags=max_lags,
    tile_shape=tile_shape,
    is_gpu=is_gpu,
  )


def _select_from_table(idx: Expr, table: list[Expr]) -> Expr:
  """Branch-free select chain for ``table[idx]`` with small static ``len(table)``."""
  acc = table[-1]
  for i in range(len(table) - 2, -1, -1):
    acc = ops.select(cmp("eq", idx, Const(i, I)), table[i], acc)
  return acc


def _can_use_reg_carry_2d(s: ir.IndexWavefront, plan: WavefrontBlockPlan) -> bool:
  """True when a 2D wavefront can use the branchless 1D row-buffer + register-carry fast path.

  Requires max lags <= 1 along both axes and compatible boundary semantics (either
  all offsets share the same boundary tuple, or standard ``legacy_edges=True``).
  """
  r0, r1 = plan.max_lags
  if r0 > 1 or r1 > 1:
    return False
  if s.legacy_edges:
    return plan.sweep_dir > 0 and plan.sweep_offsets == ((1, 0), (0, 1), (1, 1))
  b0_bnd = s.boundaries[0]
  return all(b == b0_bnd for b in s.boundaries[1:])


def _emit_2d_reg_carry_tile_chunk(
  inner,
  s: ir.IndexWavefront,
  plan: WavefrontBlockPlan,
  m: Expr,
  n: Expr,
  m_m1: Expr,
  n_m1: Expr,
  t0_m1: Expr,
  t1_m1: Expr,
  td: Expr,
  ti_lo: Expr,
  start: Var,
  stop: Var,
  h_bufs: list[Var],
  v_bufs: list[Var],
  res_bufs: list[Var],
  res_idx: Expr,
  h_cur_base: Expr,
  h_p1_base: Expr,
  h_p2_base: Expr,
  v_cur_base: Expr,
  v_p1_base: Expr,
  bnd_vals: list[list[Expr]],
  init_vals: list[Expr],
) -> None:
  """Branchless 1D row-buffer + scalar register-carry inner tile for ``r0 <= 1, r1 <= 1``."""
  k_fields = len(s.results)
  b0, b1 = plan.tile_shape
  r0, r1 = plan.max_lags
  sweep_dir = plan.sweep_dir
  sweep_offsets = plan.sweep_offsets

  top_bnd = [bnd_vals[0][f] for f in range(k_fields)]
  left_bnd = [bnd_vals[1][f] if s.legacy_edges else bnd_vals[0][f] for f in range(k_fields)]
  corner_bnd = [init_vals[f] if s.legacy_edges else bnd_vals[0][f] for f in range(k_fields)]

  row_bufs = [Var(f"wf_rb{f}", BufType(rvar.type.strong)) for f, rvar in enumerate(s.results)] if r0 > 0 else []
  for rb in row_bufs:
    inner.emit(Alloc(rb, Const(b1, I), zero=False, stack=True))

  idx_var = Var("wf_tk", I)
  tb_lp = inner.sub([])
  ti = tb_lp.tmp(iadd(ti_lo, idx_var), "wf_ti")
  tj = tb_lp.tmp(isub(td, ti), "wf_tj")

  q0_lo = tb_lp.tmp(imul(ti, Const(b0, I)), "wf_q0lo")
  q1_lo = tb_lp.tmp(imul(tj, Const(b1, I)), "wf_q1lo")
  tile_h = tb_lp.tmp(imin(Const(b0, I), isub(m, q0_lo)), "wf_th")
  tile_w = tb_lp.tmp(imin(Const(b1, I), isub(n, q1_lo)), "wf_tw")

  nw_regs = [Var(f"wf_nw{f}", rvar.type.strong) for f, rvar in enumerate(s.results)] if (r0 > 0 and r1 > 0) else []
  left_regs = [Var(f"wf_lr{f}", rvar.type.strong) for f, rvar in enumerate(s.results)] if r1 > 0 else []
  diag_regs = [Var(f"wf_dr{f}", rvar.type.strong) for f, rvar in enumerate(s.results)] if (r0 > 0 and r1 > 0) else []
  prev_wests = [Var(f"wf_pw{f}", rvar.type.strong) for f, rvar in enumerate(s.results)] if (r0 > 0 and r1 > 0) else []
  first_vals = (
    [Var(f"wf_fv{f}", rvar.type.strong) for f, rvar in enumerate(s.results)] if (r0 == 0 and sweep_dir < 0) else []
  )

  # Phase 1: Initialize row_bufs[f][0..tile_w-1] and nw_regs[f].
  if r0 > 0:
    north_lp = tb_lp.sub([])
    h_n_base = north_lp.tmp(iadd(h_p1_base, q1_lo), "wf_hnb")
    lu1 = Var("wf_nu", I)
    load_n_body = [Store(row_bufs[f], lu1, Load(h_bufs[f], iadd(h_n_base, lu1))) for f in range(k_fields)]
    north_lp.emit(ForRange(lu1, ZERO, tile_w, ONE, load_n_body, Scope("loop"), simd=True))
    if r1 > 0:
      h_nw_idx = north_lp.tmp(iadd(h_p2_base, isub(q1_lo, ONE)), "wf_hnwi")
      for f in range(k_fields):
        north_lp.emit(Assign(nw_regs[f], ops.select(cmp("gt", tj, ZERO), Load(h_bufs[f], h_nw_idx), left_bnd[f])))

    top_init_lp = tb_lp.sub([])
    fu1 = Var("wf_fu", I)
    fill_body = [Store(row_bufs[f], fu1, top_bnd[f]) for f in range(k_fields)]
    top_init_lp.emit(ForRange(fu1, ZERO, tile_w, ONE, fill_body, Scope("loop"), simd=True))
    if r1 > 0:
      for f in range(k_fields):
        top_init_lp.emit(Assign(nw_regs[f], ops.select(cmp("gt", tj, ZERO), top_bnd[f], corner_bnd[f])))

    tb_lp.emit(If(cmp("gt", ti, ZERO), north_lp.block, top_init_lp.block))

  # Phase 2: Sequential row-major sweep with scalar register carry.
  u0 = Var("wf_u0", I)
  row_lp = tb_lp.sub([])
  q0 = row_lp.tmp(iadd(q0_lo, u0), "wf_q0")
  c0_expr = q0 if sweep_dir > 0 else isub(m_m1, q0)
  row_lp.emit(Assign(s.coords[0], c0_expr))

  if r1 > 0:
    v_read_idx = row_lp.tmp(iadd(v_p1_base, q0), "wf_vr")
    has_west = row_lp.tmp(cmp("gt", tj, ZERO), "wf_hw")
    for f in range(k_fields):
      row_lp.emit(Assign(left_regs[f], ops.select(has_west, Load(v_bufs[f], v_read_idx), left_bnd[f])))
      if r0 > 0:
        row_lp.emit(Assign(prev_wests[f], left_regs[f]))
        row_lp.emit(Assign(diag_regs[f], nw_regs[f]))

  u1 = Var("wf_u1", I)
  col_lp = row_lp.sub([], s.scope)
  q1 = col_lp.tmp(iadd(q1_lo, u1), "wf_q1")
  c1_expr = q1 if sweep_dir > 0 else isub(n_m1, q1)
  col_lp.emit(Assign(s.coords[1], c1_expr))

  top_regs = [col_lp.tmp(Load(row_bufs[f], u1), f"wf_tr{f}") for f in range(k_fields)] if r0 > 0 else []
  for (m0, m1), pred_vars in zip(sweep_offsets, s.predecessors):
    for f, pv in enumerate(pred_vars):
      if m0 == 1 and m1 == 0:
        col_lp.emit(Assign(pv, top_regs[f]))
      elif m0 == 0 and m1 == 1:
        col_lp.emit(Assign(pv, left_regs[f]))
      else:
        col_lp.emit(Assign(pv, diag_regs[f]))

  col_lp.block.extend(s.body)
  next_vals_f = [col_lp.tmp(cast(s.next_vals[f], s.results[f].type.strong), f"wf_nv{f}") for f in range(k_fields)]
  for f, val_f in enumerate(next_vals_f):
    if r0 > 0:
      col_lp.emit(Store(row_bufs[f], u1, val_f))
    if r0 > 0 and r1 > 0:
      col_lp.emit(Assign(diag_regs[f], top_regs[f]))
    if r1 > 0:
      col_lp.emit(Assign(left_regs[f], val_f))
  if r0 == 0 and sweep_dir < 0:
    col_lp.emit(If(cmp("eq", u1, ZERO), [Assign(first_vals[f], next_vals_f[f]) for f in range(k_fields)], []))
  if s.scope.owned:
    col_lp.emit(ir.ReleaseScope(s.scope))

  row_lp.emit(ForRange(u1, ZERO, tile_w, ONE, col_lp.block, s.scope, simd=(r1 == 0)))

  if sweep_dir < 0:
    is_rev_corner = ops.land(ops.land(cmp("eq", ti, ZERO), cmp("eq", tj, ZERO)), cmp("eq", u0, ZERO))
    rev_vals = [Load(row_bufs[f], ZERO) for f in range(k_fields)] if r0 > 0 else first_vals
    row_lp.emit(If(is_rev_corner, [Store(res_bufs[f], res_idx, rev_vals[f]) for f in range(k_fields)], []))

  if r1 > 0:
    east_lp = row_lp.sub([])
    v_write_idx = east_lp.tmp(iadd(v_cur_base, q0), "wf_vw")
    for f in range(k_fields):
      east_lp.emit(Store(v_bufs[f], v_write_idx, left_regs[f]))
    row_lp.emit(If(cmp("lt", tj, t1_m1), east_lp.block, []))
    if r0 > 0:
      for f in range(k_fields):
        row_lp.emit(Assign(nw_regs[f], prev_wests[f]))

  tb_lp.emit(ForRange(u0, ZERO, tile_h, ONE, row_lp.block, Scope("loop"), simd=False))

  # Phase 3: Export bottom row to H[td % 3] and capture forward corner.
  if r0 > 0:
    south_lp = tb_lp.sub([])
    h_dst_base = south_lp.tmp(iadd(h_cur_base, q1_lo), "wf_hdb")
    su1 = Var("wf_su", I)
    store_s_body = [Store(h_bufs[f], iadd(h_dst_base, su1), Load(row_bufs[f], su1)) for f in range(k_fields)]
    south_lp.emit(ForRange(su1, ZERO, tile_w, ONE, store_s_body, Scope("loop"), simd=True))
    tb_lp.emit(If(cmp("lt", ti, t0_m1), south_lp.block, []))

  if sweep_dir > 0:
    is_fwd_corner = ops.land(cmp("eq", ti, t0_m1), cmp("eq", tj, t1_m1))
    last_vals = [Load(row_bufs[f], isub(tile_w, ONE)) for f in range(k_fields)] if r0 > 0 else left_regs
    tb_lp.emit(If(is_fwd_corner, [Store(res_bufs[f], res_idx, last_vals[f]) for f in range(k_fields)], []))

  inner.emit(ForRange(idx_var, start, stop, ONE, tb_lp.block, Scope("loop"), simd=False))


def lower_blocked_wavefront_2d(lp, s: ir.IndexWavefront, plan: WavefrontBlockPlan) -> None:
  """Lower a 2D causal or reverse-causal ``IndexWavefront`` with macro-tile blocking.

  Uses ``O(M + N)`` cross-tile boundary strips (triple-buffered ``H`` for north/NW
  halos and double-buffered ``V`` for west halos) plus a tiny ``(R0 + 1) * (B1 + R1)``
  thread-local rolling stack buffer per state field.
  """
  m = lp.tmp(s.shape[0], "wf_m")
  n = lp.tmp(s.shape[1], "wf_n")
  k_fields = len(s.results)
  b0, b1 = plan.tile_shape
  r0, r1 = plan.max_lags
  d_buf = r0 + 1
  w_buf = b1 + r1
  tile_buf_size = d_buf * w_buf
  sweep_dir = plan.sweep_dir
  sweep_offsets = plan.sweep_offsets

  # Default outputs for empty domain (m == 0 or n == 0).
  for rvar, ic in zip(s.results, s.initial):
    lp.emit(Assign(rvar, cast(ic, rvar.type)))

  nonempty = ops.land(cmp("gt", m, ZERO), cmp("gt", n, ZERO))
  live = lp.sub([])

  # Pre-evaluate loop-invariant boundary / initial expressions once outside the sweep.
  bnd_vals = [
    [live.tmp(cast(s.boundaries[k][f], s.results[f].type.strong), f"wf_b{k}_{f}") for f in range(k_fields)]
    for k in range(len(s.offsets))
  ]
  init_vals = (
    [live.tmp(cast(s.initial[f], s.results[f].type.strong), f"wf_i{f}") for f in range(k_fields)]
    if s.legacy_edges
    else []
  )

  t0 = live.tmp(idiv(iadd(m, Const(b0 - 1, I)), Const(b0, I)), "wf_t0")
  t1 = live.tmp(idiv(iadd(n, Const(b1 - 1, I)), Const(b1, I)), "wf_t1")
  t0_m1 = live.tmp(isub(t0, ONE), "wf_t0m1")
  t1_m1 = live.tmp(isub(t1, ONE), "wf_t1m1")
  num_td = live.tmp(iadd(t0_m1, t1), "wf_ntd")
  m_m1 = live.tmp(isub(m, ONE), "wf_mm1")
  n_m1 = live.tmp(isub(n, ONE), "wf_nm1")

  # Global cross-tile halo buffers (O(M + N)) with final corner slot packed at the end.
  # When T0 == 1 (or T1 == 1), H (or V) halo data is never touched, so only a 1-element
  # allocation is made.
  r0_n = live.tmp(imul(Const(r0, I), n), "wf_r0n") if r0 > 0 else ZERO
  r1_m = live.tmp(imul(Const(r1, I), m), "wf_r1m") if r1 > 0 else ZERO
  h_data_len = live.tmp(ops.select(cmp("gt", t0, ONE), imul(Const(3, I), r0_n), ZERO), "wf_hlen") if r0 > 0 else ZERO
  v_data_len = live.tmp(ops.select(cmp("gt", t1, ONE), imul(Const(2, I), r1_m), ZERO), "wf_vlen") if r1 > 0 else ZERO

  res_in_h = r0 > 0
  res_idx = h_data_len if res_in_h else v_data_len

  h_bufs: list[Var] = []
  v_bufs: list[Var] = []
  if r0 > 0:
    h_alloc_len = live.tmp(iadd(h_data_len, ONE), "wf_hsz")
    for f, rvar in enumerate(s.results):
      hb = Var(f"wf_h{f}", BufType(rvar.type.strong))
      live.emit(Alloc(hb, h_alloc_len))
      lp.owner.owned.append(hb)
      h_bufs.append(hb)
  if r1 > 0:
    v_alloc_len = live.tmp(iadd(v_data_len, ONE) if not res_in_h else imax(v_data_len, ONE), "wf_vsz")
    for f, rvar in enumerate(s.results):
      vb = Var(f"wf_v{f}", BufType(rvar.type.strong))
      live.emit(Alloc(vb, v_alloc_len))
      lp.owner.owned.append(vb)
      v_bufs.append(vb)

  res_bufs = h_bufs if res_in_h else v_bufs
  distinct_m0 = sorted({m0 for m0, _ in sweep_offsets})

  td = Var("wf_td", I)
  db = live.sub([])
  ti_lo = db.tmp(imax(ZERO, isub(td, t1_m1)), "wf_tilo")
  ti_hi = db.tmp(imin(t0, iadd(td, ONE)), "wf_tihi")
  ntiles = db.tmp(isub(ti_hi, ti_lo), "wf_ntiles")

  if r0 > 0:
    h_cur_base = db.tmp(imul(ops.imod(td, Const(3, I)), r0_n), "wf_hc")
    h_p1_base = db.tmp(imul(ops.imod(iadd(td, Const(2, I)), Const(3, I)), r0_n), "wf_hp1")
    h_p2_base = db.tmp(imul(ops.imod(iadd(td, ONE), Const(3, I)), r0_n), "wf_hp2")
  else:
    h_cur_base = h_p1_base = h_p2_base = ZERO

  if r1 > 0:
    v_cur_base = db.tmp(imul(ops.imod(td, Const(2, I)), r1_m), "wf_vc")
    v_p1_base = db.tmp(imul(ops.imod(iadd(td, ONE), Const(2, I)), r1_m), "wf_vp1")
  else:
    v_cur_base = v_p1_base = ZERO

  use_reg_carry = _can_use_reg_carry_2d(s, plan)

  def emit_tile_chunk(inner, _chunk: Var, start: Var, stop: Var) -> None:
    if use_reg_carry:
      _emit_2d_reg_carry_tile_chunk(
        inner,
        s,
        plan,
        m,
        n,
        m_m1,
        n_m1,
        t0_m1,
        t1_m1,
        td,
        ti_lo,
        start,
        stop,
        h_bufs,
        v_bufs,
        res_bufs,
        res_idx,
        h_cur_base,
        h_p1_base,
        h_p2_base,
        v_cur_base,
        v_p1_base,
        bnd_vals,
        init_vals,
      )
      return

    # Thread-local rolling row buffer: (R0 + 1) x (B1 + R1) per state field.
    tile_bufs = [Var(f"wf_tb{f}", BufType(rvar.type.strong)) for f, rvar in enumerate(s.results)]
    for tb in tile_bufs:
      inner.emit(Alloc(tb, Const(tile_buf_size, I), zero=True, stack=True))

    idx_var = Var("wf_tk", I)
    tb_lp = inner.sub([])
    ti = tb_lp.tmp(iadd(ti_lo, idx_var), "wf_ti")
    tj = tb_lp.tmp(isub(td, ti), "wf_tj")

    q0_lo = tb_lp.tmp(imul(ti, Const(b0, I)), "wf_q0lo")
    q1_lo = tb_lp.tmp(imul(tj, Const(b1, I)), "wf_q1lo")
    tile_h = tb_lp.tmp(imin(Const(b0, I), isub(m, q0_lo)), "wf_th")
    tile_w = tb_lp.tmp(imin(Const(b1, I), isub(n, q1_lo)), "wf_tw")

    # Phase 1: Load North (and NW) halo rows into tile_bufs slots 0..R0-1.
    if r0 > 0:
      north_lp = tb_lp.sub([])
      for r in range(r0):
        slot_off = Const(r * w_buf, I)
        h_row_off = Const(r, I)
        h_n_base = north_lp.tmp(iadd(iadd(h_p1_base, imul(h_row_off, n)), q1_lo), f"wf_hnb{r}")
        lu1 = Var(f"wf_nu{r}", I)
        load_n_body = [
          Store(tile_bufs[f], iadd(Const(r * w_buf + r1, I), lu1), Load(h_bufs[f], iadd(h_n_base, lu1)))
          for f in range(k_fields)
        ]
        north_lp.emit(ForRange(lu1, ZERO, tile_w, ONE, load_n_body, Scope("loop"), simd=True))
        if r1 > 0:
          nw_lp = north_lp.sub([])
          h_nw_base = nw_lp.tmp(
            iadd(iadd(h_p2_base, imul(h_row_off, n)), isub(q1_lo, Const(r1, I))),
            f"wf_hnwb{r}",
          )
          for c in range(r1):
            for f in range(k_fields):
              nw_lp.emit(
                Store(tile_bufs[f], iadd(slot_off, Const(c, I)), Load(h_bufs[f], iadd(h_nw_base, Const(c, I))))
              )
          north_lp.emit(If(cmp("gt", tj, ZERO), nw_lp.block, []))
      tb_lp.emit(If(cmp("gt", ti, ZERO), north_lp.block, []))

    # Phase 2: Sequential row-major sweep inside the macro-tile.
    u0 = Var("wf_u0", I)
    row_lp = tb_lp.sub([])
    q0 = row_lp.tmp(iadd(q0_lo, u0), "wf_q0")
    c0_expr = q0 if sweep_dir > 0 else isub(m_m1, q0)
    row_lp.emit(Assign(s.coords[0], c0_expr))

    u0_plus_r0 = row_lp.tmp(iadd(u0, Const(r0, I)), "wf_u0r") if r0 > 0 else ZERO
    cur_row_off = row_lp.tmp(imul(ops.imod(u0_plus_r0, Const(d_buf, I)), Const(w_buf, I)), "wf_cro") if r0 > 0 else ZERO
    pred_row_off: dict[int, Expr] = {}
    for m0 in distinct_m0:
      if m0 == 0:
        pred_row_off[0] = cur_row_off
      else:
        pred_row_off[m0] = row_lp.tmp(
          imul(ops.imod(isub(u0_plus_r0, Const(m0, I)), Const(d_buf, I)), Const(w_buf, I)),
          f"wf_pro{m0}",
        )

    # Load West halo for row u0 into tile_bufs[cur_row_off + 0..R1-1].
    if r1 > 0:
      west_lp = row_lp.sub([])
      v_read_row = west_lp.tmp(iadd(v_p1_base, imul(q0, Const(r1, I))), "wf_vr")
      for c in range(r1):
        for f in range(k_fields):
          west_lp.emit(
            Store(tile_bufs[f], iadd(cur_row_off, Const(c, I)), Load(v_bufs[f], iadd(v_read_row, Const(c, I))))
          )
      row_lp.emit(If(cmp("gt", tj, ZERO), west_lp.block, []))

    # Hoist row-level domain guards out of the inner u1 loop.
    row_ok: dict[int, Expr] = {}
    for m0 in distinct_m0:
      if m0 > 0:
        row_ok[m0] = row_lp.tmp(cmp("ge", q0, Const(m0, I)), f"wf_rok{m0}")

    # Innermost contiguous u1 loop.
    u1 = Var("wf_u1", I)
    col_lp = row_lp.sub([], s.scope)
    q1 = col_lp.tmp(iadd(q1_lo, u1), "wf_q1")
    c1_expr = q1 if sweep_dir > 0 else isub(n_m1, q1)
    col_lp.emit(Assign(s.coords[1], c1_expr))

    for k, ((m0, m1), pred_vars) in enumerate(zip(sweep_offsets, s.predecessors)):
      cond_parts: list[Expr] = []
      if m0 > 0:
        cond_parts.append(row_ok[m0])
      if m1 > 0:
        cond_parts.append(cmp("ge", q1, Const(m1, I)))
      in_k = cond_parts[0] if len(cond_parts) == 1 else ops.land(cond_parts[0], cond_parts[1])
      in_k_v = col_lp.tmp(in_k, f"wf_in{k}")
      col_shift = r1 - m1
      col_idx = iadd(u1, Const(col_shift, I)) if col_shift != 0 else u1
      load_at = iadd(pred_row_off[m0], col_idx)
      for f, pv in enumerate(pred_vars):
        if s.legacy_edges and k == 2:
          bnd_e = ops.select(
            cmp("gt", s.coords[1], ZERO),
            bnd_vals[0][f],
            ops.select(cmp("gt", s.coords[0], ZERO), bnd_vals[1][f], init_vals[f]),
          )
        else:
          bnd_e = bnd_vals[k][f]
        col_lp.emit(Assign(pv, ops.select(in_k_v, Load(tile_bufs[f], load_at), bnd_e)))

    col_lp.block.extend(s.body)
    cur_col_idx = iadd(u1, Const(r1, I)) if r1 > 0 else u1
    cur_store_at = col_lp.tmp(iadd(cur_row_off, cur_col_idx), "wf_sat")
    for f in range(k_fields):
      val_f = col_lp.tmp(cast(s.next_vals[f], s.results[f].type.strong), f"wf_nv{f}")
      col_lp.emit(Store(tile_bufs[f], cur_store_at, val_f))
    if s.scope.owned:
      col_lp.emit(ir.ReleaseScope(s.scope))

    row_lp.emit(ForRange(u1, ZERO, tile_w, ONE, col_lp.block, s.scope, simd=(r1 == 0)))

    # Reverse-sweep corner capture: (c0, c1) == (M - 1, N - 1) is (ti=0, tj=0, u0=0, u1=0).
    if sweep_dir < 0:
      is_rev_corner = ops.land(ops.land(cmp("eq", ti, ZERO), cmp("eq", tj, ZERO)), cmp("eq", u0, ZERO))
      rev_at = iadd(cur_row_off, Const(r1, I))
      row_lp.emit(
        If(
          is_rev_corner,
          [Store(res_bufs[f], res_idx, Load(tile_bufs[f], rev_at)) for f in range(k_fields)],
          [],
        )
      )

    # Save West->East halo for row u0 while it is hot in L1/stack (only when tj < T1 - 1,
    # which guarantees tile_w == B1 >= R1).
    if r1 > 0:
      east_lp = row_lp.sub([])
      v_write_row = east_lp.tmp(iadd(v_cur_base, imul(q0, Const(r1, I))), "wf_vw")
      for c in range(r1):
        for f in range(k_fields):
          east_lp.emit(
            Store(
              v_bufs[f],
              iadd(v_write_row, Const(c, I)),
              Load(tile_bufs[f], iadd(cur_row_off, Const(b1 + c, I))),
            )
          )
      row_lp.emit(If(cmp("lt", tj, t1_m1), east_lp.block, []))

    tb_lp.emit(ForRange(u0, ZERO, tile_h, ONE, row_lp.block, Scope("loop"), simd=False))

    # Phase 3: Save bottom R0 rows to H[td % 3] (only when ti < T0 - 1, which guarantees
    # tile_h == B0 >= R0, and those last R0 rows remain intact in tile_bufs).
    if r0 > 0:
      south_lp = tb_lp.sub([])
      for r in range(r0):
        src_slot = (b0 + r) % d_buf
        src_base = Const(src_slot * w_buf + r1, I)
        h_dst_base = south_lp.tmp(iadd(iadd(h_cur_base, imul(Const(r, I), n)), q1_lo), f"wf_hdb{r}")
        su1 = Var(f"wf_su{r}", I)
        store_s_body = [
          Store(h_bufs[f], iadd(h_dst_base, su1), Load(tile_bufs[f], iadd(src_base, su1))) for f in range(k_fields)
        ]
        south_lp.emit(ForRange(su1, ZERO, tile_w, ONE, store_s_body, Scope("loop"), simd=True))
      tb_lp.emit(If(cmp("lt", ti, t0_m1), south_lp.block, []))

    # Forward-sweep corner capture: (M - 1, N - 1) is the very last cell of tile (T0 - 1, T1 - 1).
    if sweep_dir > 0:
      is_fwd_corner = ops.land(cmp("eq", ti, t0_m1), cmp("eq", tj, t1_m1))
      last_slot = ops.imod(iadd(isub(tile_h, ONE), Const(r0, I)), Const(d_buf, I)) if r0 > 0 else ZERO
      last_at = iadd(imul(last_slot, Const(w_buf, I)), iadd(Const(r1, I), isub(tile_w, ONE)))
      tb_lp.emit(
        If(
          is_fwd_corner,
          [Store(res_bufs[f], res_idx, Load(tile_bufs[f], last_at)) for f in range(k_fields)],
          [],
        )
      )

    inner.emit(ForRange(idx_var, start, stop, ONE, tb_lp.block, Scope("loop"), simd=False))

  db.parallel(ntiles, emit_tile_chunk, kind="map", loc=s.loc, work=Const(b0 * b1, I), heavy=True)
  live.emit(ForRange(td, ZERO, num_td, ONE, db.block, Scope("loop", lp.owner)))

  for f, rvar in enumerate(s.results):
    live.emit(Assign(rvar, cast(Load(res_bufs[f], res_idx), rvar.type)))
  for hb in h_bufs:
    live.emit(ir.Release(hb))
  for vb in v_bufs:
    live.emit(ir.Release(vb))

  lp.emit(If(nonempty, live.block, []))


def lower_blocked_wavefront_nd(lp, s: ir.IndexWavefront, plan: WavefrontBlockPlan) -> None:
  """Lower a rank >= 3 causal or reverse-causal ``IndexWavefront`` with macro-tile blocking.

  Sweeps macro-hyperplanes ``td = sum(t_a)`` using a rolling macro-tile hyperplane ring
  of depth ``1 + max_tile_lag`` and clamped tile extents ``eff_B_a = min(B_a, N_a)``
  so small axes pay zero padding overhead.
  """
  from .lowering import row_major_index

  rank = plan.rank
  dims = tuple(lp.tmp(d, f"wf_n{a}") for a, d in enumerate(s.shape))
  k_fields = len(s.results)
  tile_shape = plan.tile_shape
  sweep_dir = plan.sweep_dir
  sweep_offsets = plan.sweep_offsets

  for rvar, ic in zip(s.results, s.initial):
    lp.emit(Assign(rvar, cast(ic, rvar.type)))

  nonempty: Expr = cmp("gt", dims[0], ZERO)
  for d in dims[1:]:
    nonempty = ops.land(nonempty, cmp("gt", d, ZERO))

  live = lp.sub([])

  # Pre-evaluate loop-invariant boundary expressions once outside the sweep.
  bnd_vals = [
    [live.tmp(cast(s.boundaries[k][f], s.results[f].type.strong), f"wf_b{k}_{f}") for f in range(k_fields)]
    for k in range(len(s.offsets))
  ]

  dim_m1 = tuple(live.tmp(isub(d, ONE), f"wf_nm1_{a}") for a, d in enumerate(dims))
  t_counts = tuple(
    live.tmp(idiv(iadd(d, Const(b - 1, I)), Const(b, I)), f"wf_tc{a}") for a, (d, b) in enumerate(zip(dims, tile_shape))
  )
  t_m1 = tuple(live.tmp(isub(tc, ONE), f"wf_tcm1_{a}") for a, tc in enumerate(t_counts))
  eff_b = tuple(live.tmp(imin(Const(b, I), d), f"wf_eb{a}") for a, (d, b) in enumerate(zip(dims, tile_shape)))
  tile_vol = live.tmp(iprod(eff_b), "wf_tvol")

  # Pick pivot axis: largest static dimension if all static, else axis 0.
  if all(isinstance(d, Const) for d in s.shape):
    pivot = max(range(rank), key=lambda a: int(s.shape[a].value))
  else:
    pivot = 0
  others = tuple(a for a in range(rank) if a != pivot)
  tail_t = tuple(t_counts[a] for a in others)
  p_tiles = live.tmp(iprod(tail_t), "wf_ptiles")

  # Tile-lane strides for each axis in `others`.
  tail_strides: dict[int, Expr] = {}
  stride_acc: Expr = ONE
  for idx_o in range(len(others) - 1, -1, -1):
    ax = others[idx_o]
    tail_strides[ax] = stride_acc
    stride_acc = live.tmp(imul(stride_acc, tail_t[idx_o]), f"wf_ts{ax}") if idx_o > 0 else stride_acc

  num_td_expr: Expr = ONE
  for tm in t_m1:
    num_td_expr = iadd(num_td_expr, tm)
  num_td = live.tmp(num_td_expr, "wf_ntd")

  max_tile_lag = max(sum(1 for x in m if x > 0) for m in sweep_offsets)
  slots = live.tmp(imin(Const(1 + max_tile_lag, I), num_td), "wf_slots")
  plane_elems = live.tmp(imul(p_tiles, tile_vol), "wf_pelems")
  ring_cap = live.tmp(imul(slots, plane_elems), "wf_rcap")

  rings = [Var(f"wf_nring{f}", BufType(rvar.type.strong)) for f, rvar in enumerate(s.results)]
  for rb in rings:
    live.emit(Alloc(rb, iadd(ring_cap, ONE)))
    lp.owner.owned.append(rb)

  td = Var("wf_td", I)
  db = live.sub([])
  slot_bases = [
    db.tmp(imul(ops.imod(isub(td, Const(lag, I)), slots), plane_elems), f"wf_sb{lag}")
    for lag in range(max_tile_lag + 1)
  ]

  def emit_nd_chunk(inner, _chunk: Var, start: Var, stop: Var) -> None:
    t_other_vars = tuple(Var(f"wf_to{a}", I) for a in others)
    tile_body_lp = inner.sub([])
    t_piv_expr: Expr = td
    for tv in t_other_vars:
      t_piv_expr = isub(t_piv_expr, tv)
    t_piv = tile_body_lp.tmp(t_piv_expr, "wf_tpiv")

    t_coords_list: list[Expr] = [ZERO] * rank
    t_coords_list[pivot] = t_piv
    for ax, tv in zip(others, t_other_vars):
      t_coords_list[ax] = tv
    t_coords = tuple(t_coords_list)

    valid = ops.land(cmp("ge", t_piv, ZERO), cmp("lt", t_piv, t_counts[pivot]))
    val_lp = tile_body_lp.sub([])

    t_lane = val_lp.tmp(row_major_index(t_other_vars, tail_t), "wf_tlane")
    cur_tile_base = val_lp.tmp(iadd(slot_bases[0], imul(t_lane, tile_vol)), "wf_ctb")
    q_lo = tuple(val_lp.tmp(imul(t_coords[a], Const(tile_shape[a], I)), f"wf_ql{a}") for a in range(rank))
    tile_len = tuple(
      val_lp.tmp(imin(Const(tile_shape[a], I), isub(dims[a], q_lo[a])), f"wf_tlen{a}") for a in range(rank)
    )

    u_vars = tuple(Var(f"wf_u{a}", I) for a in range(rank))
    q_vars = tuple(Var(f"wf_q{a}", I) for a in range(rank))

    # Build innermost cell body over u_0 .. u_{r-1}.
    cell_lp = val_lp.sub([], s.scope)
    cur_local = cell_lp.tmp(row_major_index(u_vars, eff_b), "wf_cloc")

    for k, (m_off, pred_vars) in enumerate(zip(sweep_offsets, s.predecessors)):
      inside: Expr = Const(True, Bool)
      for a, ma in enumerate(m_off):
        if ma > 0:
          inside = ops.land(inside, cmp("ge", q_vars[a], Const(ma, I)))

      load_lp = cell_lp.sub([])
      u_prev: list[Expr] = []
      e_sum: Expr = ZERO
      lane_delta: Expr = ZERO
      for a, ma in enumerate(m_off):
        if ma == 0:
          u_prev.append(u_vars[a])
        else:
          cross = load_lp.tmp(cmp("lt", u_vars[a], Const(ma, I)), f"wf_cr{k}_{a}")
          ea = ops.select(cross, ONE, ZERO)
          e_sum = iadd(e_sum, ea)
          if a in tail_strides:
            lane_delta = iadd(lane_delta, ops.select(cross, tail_strides[a], ZERO))
          up = ops.select(cross, isub(iadd(eff_b[a], u_vars[a]), Const(ma, I)), isub(u_vars[a], Const(ma, I)))
          u_prev.append(up)

      if max_tile_lag <= 3:
        pred_slot_base = _select_from_table(e_sum, slot_bases)
      else:
        pred_slot_base = imul(ops.imod(isub(td, e_sum), slots), plane_elems)
      pred_lane = isub(t_lane, lane_delta)
      pred_local = row_major_index(tuple(u_prev), eff_b)
      pred_at = load_lp.tmp(iadd(iadd(pred_slot_base, imul(pred_lane, tile_vol)), pred_local), f"wf_pat{k}")
      for f, pv in enumerate(pred_vars):
        load_lp.emit(Assign(pv, Load(rings[f], pred_at)))

      else_blk = [Assign(pv, bnd_vals[k][f]) for f, pv in enumerate(pred_vars)]
      cell_lp.emit(If(inside, load_lp.block, else_blk))

    cell_lp.block.extend(s.body)
    cur_at = cell_lp.tmp(iadd(cur_tile_base, cur_local), "wf_cat")
    for f in range(k_fields):
      val_f = cell_lp.tmp(cast(s.next_vals[f], s.results[f].type.strong), f"wf_nv{f}")
      cell_lp.emit(Store(rings[f], cur_at, val_f))
    if s.scope.owned:
      cell_lp.emit(ir.ReleaseScope(s.scope))

    # Wrap cell_lp in nested row-major ForRange loops u_0 .. u_{r-1}, assigning q_a & s.coords[a]
    # at each loop level so outer coordinate computation is hoisted cleanly.
    blk = cell_lp.block
    sc = s.scope
    for a in range(rank - 1, -1, -1):
      q_expr = iadd(q_lo[a], u_vars[a])
      c_expr = q_vars[a] if sweep_dir > 0 else isub(dim_m1[a], q_vars[a])
      body_a = [Assign(q_vars[a], q_expr), Assign(s.coords[a], c_expr), *blk]
      is_last = a == rank - 1
      loop_a = ForRange(u_vars[a], ZERO, tile_len[a], ONE, body_a, sc, simd=is_last and plan.max_lags[-1] == 0)
      blk, sc = [loop_a], Scope("loop")
    val_lp.block.extend(blk)

    # Capture final corner (N_0 - 1, ..., N_{r-1} - 1) once per corner tile.
    if sweep_dir > 0:
      is_corner: Expr = cmp("eq", t_coords[0], t_m1[0])
      for a in range(1, rank):
        is_corner = ops.land(is_corner, cmp("eq", t_coords[a], t_m1[a]))
      corner_local = row_major_index(tuple(isub(tl, ONE) for tl in tile_len), eff_b)
      corner_at = iadd(cur_tile_base, corner_local)
    else:
      is_corner = cmp("eq", t_coords[0], ZERO)
      for a in range(1, rank):
        is_corner = ops.land(is_corner, cmp("eq", t_coords[a], ZERO))
      corner_at = cur_tile_base
    val_lp.emit(If(is_corner, [Store(rings[f], ring_cap, Load(rings[f], corner_at)) for f in range(k_fields)], []))

    tile_body_lp.emit(If(valid, val_lp.block, []))
    inner.chunk(tail_t, t_other_vars, start, stop, tile_body_lp.block, Scope("loop"), simd=False)

  work_est = Const(math.prod(tile_shape), I)
  db.parallel(p_tiles, emit_nd_chunk, kind="map", loc=s.loc, work=work_est, heavy=True)
  live.emit(ForRange(td, ZERO, num_td, ONE, db.block, Scope("loop", lp.owner)))

  for f, rvar in enumerate(s.results):
    live.emit(Assign(rvar, cast(Load(rings[f], ring_cap), rvar.type)))
    live.emit(ir.Release(rings[f]))

  lp.emit(If(nonempty, live.block, []))


def lower_blocked_wavefront(lp, s: ir.IndexWavefront, target=None, *, tiling: bool = True) -> bool:
  """Attempt macro-tile blocked lowering for ``IndexWavefront``.

  Returns ``True`` if blocked lowering was emitted, or ``False`` if the caller
  should fall back to unblocked anti-diagonal hyperplane lowering.
  """
  plan = plan_wavefront_blocking(s, target=target, tiling=tiling)
  if plan is None:
    return False
  if plan.rank == 2:
    lower_blocked_wavefront_2d(lp, s, plan)
    return True
  lower_blocked_wavefront_nd(lp, s, plan)
  return True


__all__ = [
  "WavefrontBlockPlan",
  "check_blocking_legality",
  "lower_blocked_wavefront",
  "lower_blocked_wavefront_2d",
  "lower_blocked_wavefront_nd",
  "plan_wavefront_blocking",
]
