"""Checkpointed O(sqrt(span)) hyperplane-band VJP tests for scalar-returning N-D ssa.Recur (#116).

Verifies:
1. Central finite-difference numerical gradient parity across:
   - 2D smooth single-field and multi-field coupled DP (NamedTuple / dataclass / @par.record soft-Gotoh)
   - 2D banded ``par.wavefront(band=...)`` (general N-D banded and legacy 2D banded)
   - 3D ``par.wavefront`` with unit offsets ``((1,0,0), (0,1,0), (0,0,1))``
   - Non-unit offset lags ``((2,0), (0,2), (1,1))`` (``max_lag = 2``)
   - Non-positive / signed normal (skewed ``((1,-1), (0,1))`` and negative-normal 3D)
   - Boundary init gradients, outer input tensor gradients, outer scalar gradients, and
     empty-domain (``shape=(3, 0, 4)``) gradients
2. Zero copy-on-write (COW) bufferization of ``SetSlice`` and ``Scatter`` on the emitted
   checkpointed VJP SSA IR (``cow_alloc_count == 0``).
3. Static peak temporary memory bounds (``spec.footprint.peak_temp_bytes`` with zero
   ``unknown_allocs``):
   - ``2048 x 2048`` 2D scalar-returning ``par.wavefront`` VJP stays strictly ``O(N * sqrt(N))``
     (``< 8 MiB`` vs ``> 64 MiB`` naive full-grid VJP).
   - ``64 x 64 x 64`` and ``128 x 128 x 128`` 3D ``par.wavefront`` VJPs stay strictly sub-cubic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pytest

import parakeet as par
from parakeet.ndtypes import Float64, Int64
from parakeet.ssa import RecurInitRegion, TensorGet, TensorType, ssa_vjp, verify_ssa
from parakeet.ssa import ir as ssa
from parakeet.ssa.bufferize import _Bufferizer
from parakeet.syntax import ir, ops

MIB = 1024 * 1024


class SoftGotohState(NamedTuple):
  m: float
  ix: float
  iy: float


@par.record
@dataclass(frozen=True)
class CoupledRecord:
  u: float
  v: float


def _fd_scalar(fn, args, pos: int, eps: float = 1e-5) -> float:
  ap = list(args)
  am = list(args)
  ap[pos] = args[pos] + eps
  am[pos] = args[pos] - eps
  return float((fn(*ap) - fn(*am)) / (2.0 * eps))


def _fd_elem(fn, args, pos: int, idx: tuple[int, ...], eps: float = 1e-5) -> float:
  ap = list(args)
  am = list(args)
  xp = args[pos].copy()
  xm = args[pos].copy()
  xp[idx] += eps
  xm[idx] -= eps
  ap[pos] = xp
  am[pos] = xm
  return float((fn(*ap) - fn(*am)) / (2.0 * eps))


# ---------------------------------------------------------------------------
# Workload definitions (top-level so Parakeet reads source cleanly)
# ---------------------------------------------------------------------------


def _wf_2d_smooth_single(a, b, score, b_init, alpha):
  def step(p, coord):
    i, j = coord
    top, left, diag = p[0], p[1], p[2]
    return score[i, j] + a[i] * b[j] + alpha * np.tanh(0.3 * top + 0.25 * left + 0.2 * diag)

  return par.wavefront(step, score.shape, b_init, offsets=((1, 0), (0, 1), (1, 1)))


def _wf_2d_soft_gotoh(a, b, gap_open, gap_ext, init_m, init_gap):
  def _soft_max(x, y):
    hi = np.maximum(x, y)
    return hi + np.log(np.exp(x - hi) + np.exp(y - hi))

  def step(prev, coord):
    i, j = coord
    top, left, diag = prev
    match_score = np.tanh(a[i] * b[j])
    m_prev = _soft_max(diag.m, _soft_max(diag.ix, diag.iy))
    m_val = match_score + 0.5 * m_prev
    ix_val = _soft_max(top.m - gap_open, top.ix - gap_ext)
    iy_val = _soft_max(left.m - gap_open, left.iy - gap_ext)
    return SoftGotohState(m_val, ix_val, iy_val)

  st = par.wavefront(
    step,
    (a.shape[0], b.shape[0]),
    SoftGotohState(init_m, init_gap, init_gap),
    offsets=((1, 0), (0, 1), (1, 1)),
  )
  return st.m + 0.3 * st.ix - 0.2 * st.iy


def _wf_2d_record_state(x, bias):
  def step(prev, coord):
    top, left = prev
    u = np.tanh(x[coord] + 0.3 * top.u + 0.2 * left.v)
    v = 0.25 * top.v - 0.15 * left.u + 0.4 * u
    return CoupledRecord(u, v)

  out = par.wavefront(step, x.shape, CoupledRecord(bias, -0.5 * bias), offsets=((1, 0), (0, 1)))
  return out.u + 0.7 * out.v


def _wf_2d_banded(x, bias):
  def step(top, left, diag, i, j):
    return x[i, j] + np.tanh(0.3 * top + 0.25 * left + 0.2 * diag)

  return par.wavefront(step, x.shape, bias, bias, init_corner=bias, band=3)


def _wf_2d_banded_multifield(x, bias):
  def step(top, left, diag, i, j):
    u = x[i, j] + np.tanh(0.3 * top.u + 0.2 * left.v + 0.1 * diag.u)
    v = 0.25 * top.v - 0.15 * left.u + 0.2 * diag.v + 0.3 * u
    return CoupledRecord(u, v)

  init = CoupledRecord(bias, -0.5 * bias)
  out = par.wavefront(step, x.shape, init, init, init_corner=init, band=3)
  return out.u + 0.6 * out.v


def _wf_2d_legacy_banded(x, t0, l0, c0):
  def step(top, left, diag, i, j):
    return x[i, j] + np.tanh(0.3 * top + 0.25 * left + 0.15 * diag)

  return par.wavefront(step, x.shape, t0, l0, init_corner=c0, band=3)


def _wf_3d_unit(grid, a, b, c, bias):
  def step(p, coord):
    i, j, k = coord
    return grid[i, j, k] + 0.2 * (a[i] + b[j] + c[k]) + np.tanh(0.25 * p[0] + 0.2 * p[1] + 0.15 * p[2])

  return par.wavefront(step, grid.shape, bias, offsets=((1, 0, 0), (0, 1, 0), (0, 0, 1)))


def _wf_2d_lag2(x, bias):
  def step(p, coord):
    i, j = coord
    return x[i, j] + np.tanh(0.25 * p[0] + 0.2 * p[1] + 0.3 * p[2])

  return par.wavefront(step, x.shape, bias, offsets=((2, 0), (0, 2), (1, 1)))


def _wf_2d_signed_skew(x, bias):
  def step(p, coord):
    i, j = coord
    return x[i, j] + np.tanh(0.3 * p[0] + 0.25 * p[1])

  return par.wavefront(step, x.shape, bias, offsets=((1, -1), (0, 1)))


def _wf_3d_negative_normal(x, bias):
  def step(p, coord):
    return x[coord] + np.tanh(0.25 * p[0] + 0.2 * p[1] + 0.15 * p[2])

  return par.wavefront(
    step,
    x.shape,
    bias,
    offsets=((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    normal=(1, -1, 1),
  )


def _wf_3d_empty_safe(grid, bias):
  def step(p, coord):
    return grid[coord] + 0.2 * p[0] + 0.15 * p[1] + 0.1 * p[2]

  return par.wavefront(step, grid.shape, bias, offsets=((1, 0, 0), (0, 1, 0), (0, 0, 1)))


# Large-shape workloads for static peak-memory footprint checks
def _wf_2d_large_seq(a, b, bias):
  def step(p, coord):
    i, j = coord
    return np.tanh(0.3 * p[0] + 0.3 * p[1] + 0.2 * p[2] + a[i] * b[j])

  return par.wavefront(step, (a.shape[0], b.shape[0]), bias, offsets=((1, 0), (0, 1), (1, 1)))


def _wf_2d_large_grid_bias(x, bias):
  def step(p, coord):
    i, j = coord
    return np.tanh(0.3 * p[0] + 0.3 * p[1] + 0.2 * p[2] + x[i, j])

  return par.wavefront(step, x.shape, bias, offsets=((1, 0), (0, 1), (1, 1)))


def _wf_3d_large_seq(a, b, c, bias):
  def step(p, coord):
    i, j, k = coord
    return np.tanh(0.25 * p[0] + 0.25 * p[1] + 0.25 * p[2] + a[i] + b[j] + c[k])

  return par.wavefront(step, (a.shape[0], b.shape[0], c.shape[0]), bias, offsets=((1, 0, 0), (0, 1, 0), (0, 0, 1)))


# ---------------------------------------------------------------------------
# 1. Finite-difference numerical gradient parity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ("c", "multicore"))
def test_checkpointed_2d_smooth_single_and_multifield_soft_gotoh(backend):
  rng = np.random.default_rng(11610)
  m, n = 14, 15  # span = 28 -> multi-segment checkpoint replay
  a = rng.normal(size=(m,))
  b = rng.normal(size=(n,))
  score = rng.normal(size=(m, n))
  b_init, alpha = 0.3, 0.75

  with par.options(backend=backend, verify=True):
    # Single-field smooth 2D wavefront
    val, (ga, gb, gsc, gbi, gal) = par.value_and_grad(_wf_2d_smooth_single, argnum=(0, 1, 2, 3, 4))(
      a, b, score, b_init, alpha
    )
    fn_s = par.jit(_wf_2d_smooth_single)
    args_s = (a, b, score, b_init, alpha)
    np.testing.assert_allclose(val, fn_s(*args_s))
    for i in (0, 6, m - 1):
      np.testing.assert_allclose(ga[i], _fd_elem(fn_s, args_s, 0, (i,)), rtol=1e-5, atol=1e-6)
    for j in (0, 7, n - 1):
      np.testing.assert_allclose(gb[j], _fd_elem(fn_s, args_s, 1, (j,)), rtol=1e-5, atol=1e-6)
    for idx in ((0, 0), (5, 9), (10, 4), (m - 1, n - 1)):
      np.testing.assert_allclose(gsc[idx], _fd_elem(fn_s, args_s, 2, idx), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gbi, _fd_scalar(fn_s, args_s, 3), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gal, _fd_scalar(fn_s, args_s, 4), rtol=1e-5, atol=1e-6)

    # Multi-field coupled soft-Gotoh (NamedTuple state with 3 coupled fields)
    ag = rng.normal(size=(11,)) * 0.5
    bg = rng.normal(size=(12,)) * 0.5
    args_g = (ag, bg, 0.8, 0.25, 0.1, -0.4)
    val_g, grads_g = par.value_and_grad(_wf_2d_soft_gotoh, argnum=(0, 1, 2, 3, 4, 5))(*args_g)
    fn_g = par.jit(_wf_2d_soft_gotoh)
    np.testing.assert_allclose(val_g, fn_g(*args_g))
    for i in (0, 5, 10):
      np.testing.assert_allclose(grads_g[0][i], _fd_elem(fn_g, args_g, 0, (i,)), rtol=1e-5, atol=1e-6)
    for j in (0, 6, 11):
      np.testing.assert_allclose(grads_g[1][j], _fd_elem(fn_g, args_g, 1, (j,)), rtol=1e-5, atol=1e-6)
    for pos in (2, 3, 4, 5):
      np.testing.assert_allclose(grads_g[pos], _fd_scalar(fn_g, args_g, pos), rtol=1e-5, atol=1e-6)

    # Multi-field @par.record dataclass state
    xr = rng.normal(size=(12, 13))
    args_r = (xr, 0.4)
    val_r, (gxr, gbr) = par.value_and_grad(_wf_2d_record_state, argnum=(0, 1))(*args_r)
    fn_r = par.jit(_wf_2d_record_state)
    np.testing.assert_allclose(val_r, fn_r(*args_r))
    for idx in ((0, 0), (4, 8), (11, 12)):
      np.testing.assert_allclose(gxr[idx], _fd_elem(fn_r, args_r, 0, idx), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gbr, _fd_scalar(fn_r, args_r, 1), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("backend", ("c", "multicore"))
def test_checkpointed_2d_banded_general_and_legacy(backend):
  rng = np.random.default_rng(11611)
  x = rng.normal(size=(15, 15))
  with par.options(backend=backend, verify=True):
    # Banded 2D single-field wavefront
    args_b = (x, 0.35)
    val_b, (gx_b, gb_b) = par.value_and_grad(_wf_2d_banded, argnum=(0, 1))(*args_b)
    fn_b = par.jit(_wf_2d_banded)
    np.testing.assert_allclose(val_b, fn_b(*args_b))
    for idx in ((0, 0), (2, 4), (7, 7), (10, 13), (0, 8), (14, 14)):
      np.testing.assert_allclose(gx_b[idx], _fd_elem(fn_b, args_b, 0, idx), rtol=1e-5, atol=1e-6)
    # Out-of-band cells must have exact zero gradient
    assert gx_b[0, 8] == 0.0 and gx_b[12, 2] == 0.0
    np.testing.assert_allclose(gb_b, _fd_scalar(fn_b, args_b, 1), rtol=1e-5, atol=1e-6)

    # Banded 2D multi-field @par.record wavefront
    val_bm, (gx_bm, gb_bm) = par.value_and_grad(_wf_2d_banded_multifield, argnum=(0, 1))(*args_b)
    fn_bm = par.jit(_wf_2d_banded_multifield)
    np.testing.assert_allclose(val_bm, fn_bm(*args_b))
    for idx in ((0, 0), (3, 5), (9, 8), (0, 9), (14, 14)):
      np.testing.assert_allclose(gx_bm[idx], _fd_elem(fn_bm, args_b, 0, idx), rtol=1e-5, atol=1e-6)
    assert gx_bm[0, 9] == 0.0 and gx_bm[13, 1] == 0.0
    np.testing.assert_allclose(gb_bm, _fd_scalar(fn_bm, args_b, 1), rtol=1e-5, atol=1e-6)

    # Legacy 2D banded wavefront with distinct top/left/corner boundaries
    args_l = (x, 0.5, -0.3, 0.7)
    val_l, (gx_l, gt_l, gl_l, gc_l) = par.value_and_grad(_wf_2d_legacy_banded, argnum=(0, 1, 2, 3))(*args_l)
    fn_l = par.jit(_wf_2d_legacy_banded)
    np.testing.assert_allclose(val_l, fn_l(*args_l))
    for idx in ((0, 0), (3, 5), (8, 6), (0, 9), (14, 14)):
      np.testing.assert_allclose(gx_l[idx], _fd_elem(fn_l, args_l, 0, idx), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gt_l, _fd_scalar(fn_l, args_l, 1), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gl_l, _fd_scalar(fn_l, args_l, 2), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gc_l, _fd_scalar(fn_l, args_l, 3), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("backend", ("c", "multicore"))
def test_checkpointed_3d_unit_and_nonunit_lag2(backend):
  rng = np.random.default_rng(11612)
  with par.options(backend=backend, verify=True):
    # 3D unit offsets ((1,0,0), (0,1,0), (0,0,1)) with grid + 1D outer inputs + scalar boundary
    grid = rng.normal(size=(7, 8, 9))
    a = rng.normal(size=(7,))
    b = rng.normal(size=(8,))
    c = rng.normal(size=(9,))
    args_3d = (grid, a, b, c, 0.25)
    val_3d, (gg, ga, gb, gc, gbi) = par.value_and_grad(_wf_3d_unit, argnum=(0, 1, 2, 3, 4))(*args_3d)
    fn_3d = par.jit(_wf_3d_unit)
    np.testing.assert_allclose(val_3d, fn_3d(*args_3d))
    for idx in ((0, 0, 0), (2, 4, 5), (5, 3, 7), (6, 7, 8)):
      np.testing.assert_allclose(gg[idx], _fd_elem(fn_3d, args_3d, 0, idx), rtol=1e-5, atol=1e-6)
    for i in (0, 3, 6):
      np.testing.assert_allclose(ga[i], _fd_elem(fn_3d, args_3d, 1, (i,)), rtol=1e-5, atol=1e-6)
    for j in (0, 4, 7):
      np.testing.assert_allclose(gb[j], _fd_elem(fn_3d, args_3d, 2, (j,)), rtol=1e-5, atol=1e-6)
    for k in (0, 5, 8):
      np.testing.assert_allclose(gc[k], _fd_elem(fn_3d, args_3d, 3, (k,)), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gbi, _fd_scalar(fn_3d, args_3d, 4), rtol=1e-5, atol=1e-6)

    # Non-unit lag L = 2: offsets=((2,0), (0,2), (1,1))
    x2 = rng.normal(size=(16, 17))
    args_l2 = (x2, -0.2)
    val_l2, (gx2, gb2) = par.value_and_grad(_wf_2d_lag2, argnum=(0, 1))(*args_l2)
    fn_l2 = par.jit(_wf_2d_lag2)
    np.testing.assert_allclose(val_l2, fn_l2(*args_l2))
    for idx in ((0, 0), (1, 2), (7, 9), (12, 14), (15, 16)):
      np.testing.assert_allclose(gx2[idx], _fd_elem(fn_l2, args_l2, 0, idx), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gb2, _fd_scalar(fn_l2, args_l2, 1), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("backend", ("c", "multicore"))
def test_checkpointed_signed_normal_and_empty_domain(backend):
  rng = np.random.default_rng(11613)
  with par.options(backend=backend, verify=True):
    # Skewed offset ((1, -1), (0, 1)) -> non-standard normal
    xs = rng.normal(size=(12, 13))
    args_sk = (xs, 0.45)
    val_sk, (gxs, gbs) = par.value_and_grad(_wf_2d_signed_skew, argnum=(0, 1))(*args_sk)
    fn_sk = par.jit(_wf_2d_signed_skew)
    np.testing.assert_allclose(val_sk, fn_sk(*args_sk))
    for idx in ((0, 0), (3, 7), (8, 5), (11, 12)):
      np.testing.assert_allclose(gxs[idx], _fd_elem(fn_sk, args_sk, 0, idx), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gbs, _fd_scalar(fn_sk, args_sk, 1), rtol=1e-5, atol=1e-6)

    # 3D negative normal=(1, -1, 1) with early corner
    xn = rng.normal(size=(6, 7, 6))
    args_n = (xn, -0.3)
    val_n, (gxn, gbn) = par.value_and_grad(_wf_3d_negative_normal, argnum=(0, 1))(*args_n)
    fn_n = par.jit(_wf_3d_negative_normal)
    np.testing.assert_allclose(val_n, fn_n(*args_n))
    for idx in ((0, 6, 0), (2, 6, 3), (5, 6, 5), (3, 2, 4)):
      np.testing.assert_allclose(gxn[idx], _fd_elem(fn_n, args_n, 0, idx), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gbn, _fd_scalar(fn_n, args_n, 1), rtol=1e-5, atol=1e-6)

    # Empty 3D domain shape=(3, 0, 4): value == bias, d/dgrid == empty zeros, d/dbias == 1.0
    empty_g = np.empty((3, 0, 4), dtype=np.float64)
    val_e, (dg_e, db_e) = par.value_and_grad(_wf_3d_empty_safe, argnum=(0, 1))(empty_g, 0.77)
    np.testing.assert_allclose(val_e, 0.77)
    assert dg_e.shape == (3, 0, 4)
    np.testing.assert_allclose(db_e, 1.0)


# ---------------------------------------------------------------------------
# 2. Zero-COW in-place SetSlice / Scatter bufferization check
# ---------------------------------------------------------------------------


def test_checkpointed_recur_vjp_zero_cow_bufferization():
  """Every SetSlice and Scatter in checkpointed N-D Recur VJP must lower in-place (zero COW)."""
  m, n = ir.Var("M", Int64), ir.Var("N", Int64)
  score = ssa.Val("score", TensorType(Float64, (m, n)))
  b_top = ssa.Val("b_top", Float64)
  b_left = ssa.Val("b_left", Float64)
  wi, wj = ir.Var("i", Int64), ir.Var("j", Int64)
  pt, pl, pd = ir.Var("pt", Float64), ir.Var("pl", Float64), ir.Var("pd", Float64)
  res = ssa.Val("dp_out", Float64)
  nv = ops.prim(
    "add",
    (
      ops.prim("mul", (ir.Const(0.3, Float64), pt), Float64),
      ops.prim(
        "add",
        (
          ops.prim("mul", (ir.Const(0.3, Float64), pl), Float64),
          ops.prim(
            "add", (ops.prim("mul", (ir.Const(0.2, Float64), pd), Float64), TensorGet(score, (wi, wj))), Float64
          ),
        ),
        Float64,
      ),
    ),
    Float64,
  )
  wf = ssa.Recur(
    shape=(m, n),
    indices=(wi, wj),
    offsets=((-1, 0), (0, -1), (-1, -1)),
    fields=(Float64,),
    init_regions=(
      RecurInitRegion((b_top,)),
      RecurInitRegion((b_left,)),
      RecurInitRegion((ir.Const(0.1, Float64),)),
    ),
    step_body=[],
    results=(res,),
    predecessors=((pt,), (pl,), (pd,)),
    next_vals=(nv,),
    initial=(ir.Const(0.0, Float64),),
  )
  fn = ssa.Function("wf_2d_zero_cow", [m, n, score, b_top, b_left], [wf], [res])
  vjp_fn = verify_ssa(ssa_vjp(fn, wrt=[2, 3, 4]), "checkpointed_wf_vjp")
  bz = _Bufferizer(vjp_fn)
  bz.run()
  assert bz.cow_alloc_count == 0, f"expected 0 COW allocations, got {bz.cow_alloc_count}"
  assert bz.inplace_reuse_count >= 7, f"expected >= 7 in-place reuses, got {bz.inplace_reuse_count}"


# ---------------------------------------------------------------------------
# 3. Static peak-memory footprint bounds: O(N * sqrt(N)) vs O(N^2) / O(N^3)
# ---------------------------------------------------------------------------


def _vjp_footprint(fn, argnum, *args):
  grad_fn = par.grad(fn, argnum=argnum)

  @par.jit
  def wrapper(*xs):
    return grad_fn(*xs)

  return wrapper.specialize(*args).footprint


def test_peak_memory_2d_2048x2048_subquadratic():
  """2048 x 2048 scalar-returning 2D wavefront VJP must allocate O(N * sqrt(N)) (< 8 MiB),
  NOT O(N^2) (> 64 MiB for full primal + reverse grids)."""
  a64 = np.empty(2048, dtype=np.float64)
  b64 = np.empty(2048, dtype=np.float64)
  fp_seq = _vjp_footprint(_wf_2d_large_seq, (0, 1, 2), a64, b64, 0.1)
  assert fp_seq.unknown_allocs == ()
  assert fp_seq.peak_temp_bytes < 8 * MIB, f"expected < 8 MiB, got {fp_seq.peak_temp_bytes / MIB:.2f} MiB"
  assert fp_seq.peak_temp_bytes > 0

  # Grid input with scalar gradient (output is scalar -> temps purely checkpointed bands/rings)
  x32 = np.empty((2048, 2048), dtype=np.float32)
  fp_grid = _vjp_footprint(_wf_2d_large_grid_bias, 1, x32, np.float32(0.1))
  assert fp_grid.unknown_allocs == ()
  assert fp_grid.peak_temp_bytes < 4 * MIB, f"expected < 4 MiB, got {fp_grid.peak_temp_bytes / MIB:.2f} MiB"


def test_peak_memory_3d_subcubic():
  """64 x 64 x 64 and 128 x 128 x 128 3D wavefront VJPs must stay strictly sub-cubic
  (O(N^2 * sqrt(N)) vs 5 * N^3 naive full-grid VJP)."""
  a64 = np.empty(64, dtype=np.float64)
  b64 = np.empty(64, dtype=np.float64)
  c64 = np.empty(64, dtype=np.float64)
  fp_64 = _vjp_footprint(_wf_3d_large_seq, (0, 1, 2, 3), a64, b64, c64, 0.1)
  assert fp_64.unknown_allocs == ()
  # Naive 64^3 full-grid VJP allocates >= 5 * 2 MiB = 10 MiB; checkpointed is ~1.3 MiB (< 3 MiB)
  assert fp_64.peak_temp_bytes < 3 * MIB, f"expected < 3 MiB, got {fp_64.peak_temp_bytes / MIB:.2f} MiB"

  a128 = np.empty(128, dtype=np.float64)
  b128 = np.empty(128, dtype=np.float64)
  c128 = np.empty(128, dtype=np.float64)
  fp_128 = _vjp_footprint(_wf_3d_large_seq, (0, 1, 2, 3), a128, b128, c128, 0.1)
  assert fp_128.unknown_allocs == ()
  # Naive 128^3 full-grid VJP allocates >= 5 * 16 MiB = 80 MiB; checkpointed is ~6.8 MiB (< 12 MiB)
  assert fp_128.peak_temp_bytes < 12 * MIB, f"expected < 12 MiB, got {fp_128.peak_temp_bytes / MIB:.2f} MiB"
