"""Tests for Wave 4C (#116): hyperplane / wavefront macro-tile blocking & tiling."""

from __future__ import annotations

import contextlib
import os
from typing import NamedTuple

import numpy as np
import pytest

import parakeet as par
from parakeet.ndtypes import Float64, Int64
from parakeet.syntax import ir
from parakeet.transforms.wavefront_blocking import check_blocking_legality, plan_wavefront_blocking


class _PairState(NamedTuple):
  u: float
  v: float


CPU_BACKENDS = ("c", "multicore")
ALL_BACKENDS = (
  "c",
  "multicore",
  pytest.param(
    "cuda",
    marks=pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires POSIX"),
  ),
)


@contextlib.contextmanager
def _cuda_simulator(monkeypatch):
  """Isolate CUDA simulator state from other tests running in the same xdist worker."""
  from parakeet.api import _backends
  from parakeet.backends import cuda

  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  cuda.CudaDevice._instance = None
  _backends.pop("cuda", None)
  try:
    yield cuda.CudaDevice
  finally:
    cuda.CudaDevice._instance = None
    _backends.pop("cuda", None)


def _backend_opts(backend: str, *, tiling: bool) -> dict:
  opts = {"backend": backend, "tiling": tiling, "verify": True}
  if backend == "cuda":
    opts["device_threshold"] = 1
    opts["device_fallback"] = "error"
  return opts


# ---------------------------------------------------------------------------
# 1. Dependency legality & planner unit tests
# ---------------------------------------------------------------------------


def test_blocking_legality_and_mixed_sign_rejection():
  # Standard forward causal offsets
  assert check_blocking_legality(((1, 0), (0, 1), (1, 1))) == (1, ((1, 0), (0, 1), (1, 1)))
  assert check_blocking_legality(((2, 0, 0), (0, 1, 0), (1, 0, 2))) == (
    1,
    ((2, 0, 0), (0, 1, 0), (1, 0, 2)),
  )
  assert check_blocking_legality(((0, 1),)) == (1, ((0, 1),))

  # Symmetrically reversed adjoint offsets (all non-positive)
  assert check_blocking_legality(((-1, 0), (0, -1), (-1, -1))) == (-1, ((1, 0), (0, 1), (1, 1)))
  assert check_blocking_legality(((-2, 0, 0), (0, -1, 0), (0, 0, -3))) == (
    -1,
    ((2, 0, 0), (0, 1, 0), (0, 0, 3)),
  )

  # Mixed-sign offsets MUST be rejected so lowering falls back safely to unblocked
  assert check_blocking_legality(((1, -1),)) is None
  assert check_blocking_legality(((1, -1), (0, 1))) is None
  assert check_blocking_legality(((1, -2), (0, 1))) is None
  assert check_blocking_legality(((1, 0), (-1, 0))) is None
  assert check_blocking_legality(((0, -1, 0, 0), (1, 0, 0, 1))) is None

  # Invalid / degenerate offsets rejected
  assert check_blocking_legality(()) is None
  assert check_blocking_legality(((0, 0),)) is None
  assert check_blocking_legality(((1,),)) is None


def test_planner_threshold_and_tiling_flag():
  i, j = ir.Var("i", Int64), ir.Var("j", Int64)
  p0 = ir.Var("p0", Float64)
  res = ir.Var("r", Float64)
  zero = ir.Const(0.0, Float64)

  def _make_wf(m_dim, n_dim, offsets=((1, 0), (0, 1)), band=None, track_max=False):
    preds = tuple((ir.Var(f"p{k}", Float64),) for k in range(len(offsets)))
    bnds = ((zero,),) * len(offsets)
    return ir.IndexWavefront(
      shape=(m_dim, n_dim),
      coords=(i, j),
      offsets=offsets,
      predecessors=preds,
      boundaries=bnds,
      initial=(zero,),
      body=[],
      next_vals=(p0,),
      results=(res,),
      scope=ir.Scope("wavefront"),
      normal=(1, 1),
      band=band,
      track_max=track_max,
    )

  # Tiny static grid skips blocking overhead
  tiny = _make_wf(ir.Const(4, Int64), ir.Const(6, Int64))
  assert plan_wavefront_blocking(tiny, tiling=True) is None

  # Larger static grid activates blocking
  big = _make_wf(ir.Const(128, Int64), ir.Const(128, Int64))
  plan = plan_wavefront_blocking(big, tiling=True)
  assert plan is not None and plan.rank == 2 and plan.sweep_dir == 1
  assert plan_wavefront_blocking(big, tiling=False) is None

  # Banded, track_max, and mixed-sign fall back cleanly
  assert plan_wavefront_blocking(_make_wf(ir.Const(128, Int64), ir.Const(128, Int64), band=ir.Const(4, Int64))) is None
  assert plan_wavefront_blocking(_make_wf(ir.Const(128, Int64), ir.Const(128, Int64), track_max=True)) is None
  assert (
    plan_wavefront_blocking(_make_wf(ir.Const(128, Int64), ir.Const(128, Int64), offsets=((1, -1), (0, 1)))) is None
  )


# ---------------------------------------------------------------------------
# 2. 2D causal DP parity (Needleman-Wunsch, 2D IIR, multi-lag, multi-field, edge sizes)
# ---------------------------------------------------------------------------


@par.jit
def _nw_edit_distance(a, b):
  def step(p, coord):
    i, j = coord
    sub = 2.0 if a[i] == b[j] else -1.0
    return max(p[2] + sub, p[0] - 2.0, p[1] - 2.0)

  return par.wavefront(step, (len(a), len(b)), 0.0, offsets=((1, 0), (0, 1), (1, 1)))


@par.jit
def _legacy_nw_distinct_boundaries(x, t0, l0, c0):
  def step(top, left, diag, i, j):
    return x[i, j] + 0.3 * top + 0.2 * left + 0.1 * diag

  return par.wavefront(step, x.shape, t0, l0, init_corner=c0)


@par.jit
def _iir_2d_multilag(x):
  def step(p, coord):
    return x[coord] + 0.25 * p[0] + 0.2 * p[1] + 0.15 * p[2]

  return par.wavefront(step, x.shape, 0.3, offsets=((2, 0), (0, 3), (1, 2)))


@par.jit
def _multifield_2d(x, bias):
  def step(prev, coord):
    top, left, diag = prev
    u = x[coord] + 0.3 * top.u + 0.2 * left.v + 0.1 * diag.u
    v = np.tanh(0.25 * top.v - 0.15 * left.u + 0.1 * diag.v + 0.4 * x[coord])
    if x[coord] > 0.0:
      u = np.tanh(u + 0.35 * v)
    return _PairState(u, v + 0.2 * u)

  return par.wavefront(step, x.shape, _PairState(bias, -0.5 * bias), offsets=((1, 0), (0, 1), (1, 1)))


@par.jit
def _single_axis_row(x):
  return par.wavefront(lambda p, c: x[c] + 0.5 * p[0], x.shape, 0.25, offsets=((1, 0),))


@par.jit
def _single_axis_col(x):
  return par.wavefront(lambda p, c: x[c] + 0.5 * p[0], x.shape, 0.25, offsets=((0, 1),))


@par.jit
def _reverse_2d(x):
  def step(p, coord):
    return x[coord] + 0.25 * p[0] + 0.2 * p[1] + 0.1 * p[2]

  return par.wavefront(step, x.shape, 0.4, offsets=((-1, 0), (0, -1), (-1, -1)), normal=(-1, -1))


@par.jit
def _reverse_2d_multilag(x):
  def step(p, coord):
    return x[coord] + 0.25 * p[0] + 0.2 * p[1]

  return par.wavefront(step, x.shape, 0.3, offsets=((-2, 0), (0, -2)), normal=(-1, -1))


@par.jit
def _lifted_dp_nonzero_lb(x):
  m, n = x.shape
  dp = np.zeros((m, n), dtype=np.float64)
  for i in range(1, m):
    for j in range(2, n):
      dp[i, j] = x[i, j] + 0.3 * dp[i - 1, j] + 0.2 * dp[i, j - 1] + 0.1 * dp[i - 1, j - 2]
  return dp[m - 1, n - 1]


@pytest.mark.parametrize(
  "shape",
  [(0, 10), (10, 0), (1, 1), (1, 100), (100, 1), (37, 53), (65, 129)],
)
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_blocked_2d_parity_across_shapes_and_backends(monkeypatch, shape, backend):
  # Use a small tile size on CPU so (37, 53) and (1, 100) exercise multiple full & partial tiles.
  if backend != "cuda":
    monkeypatch.setenv("PARAKEET_WAVEFRONT_TILE", "16")

  rng = np.random.default_rng(4041)
  x = rng.normal(size=shape).astype(np.float64)
  a = rng.integers(0, 4, size=shape[0], dtype=np.int32)
  b = rng.integers(0, 4, size=shape[1], dtype=np.int32)

  ctx = _cuda_simulator(monkeypatch) if backend == "cuda" else contextlib.nullcontext()
  with ctx:
    with par.options(**_backend_opts(backend, tiling=False)):
      nw_ref = _nw_edit_distance(a, b)
      leg_ref = _legacy_nw_distinct_boundaries(x, 0.5, -0.3, 0.7)
      ml_ref = _iir_2d_multilag(x)
      mf_ref = _multifield_2d(x, 0.25)
      row_ref = _single_axis_row(x)
      col_ref = _single_axis_col(x)
      rev_ref = _reverse_2d(x)
      rml_ref = _reverse_2d_multilag(x)

    with par.options(**_backend_opts(backend, tiling=True)):
      nw_blk = _nw_edit_distance(a, b)
      leg_blk = _legacy_nw_distinct_boundaries(x, 0.5, -0.3, 0.7)
      ml_blk = _iir_2d_multilag(x)
      mf_blk = _multifield_2d(x, 0.25)
      row_blk = _single_axis_row(x)
      col_blk = _single_axis_col(x)
      rev_blk = _reverse_2d(x)
      rml_blk = _reverse_2d_multilag(x)

  np.testing.assert_allclose(nw_blk, nw_ref, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(leg_blk, leg_ref, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(ml_blk, ml_ref, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(np.asarray(mf_blk), np.asarray(mf_ref), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(row_blk, row_ref, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(col_blk, col_ref, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(rev_blk, rev_ref, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(rml_blk, rml_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shape", [(2, 3), (37, 53), (70, 75)])
def test_lifted_2d_dp_nonzero_lower_bounds_blocked_parity(monkeypatch, shape):
  monkeypatch.setenv("PARAKEET_WAVEFRONT_TILE", "16")
  rng = np.random.default_rng(4042)
  x = rng.normal(size=shape)
  with par.options(backend="multicore", tiling=False, verify=True):
    ref = _lifted_dp_nonzero_lb(x)
  with par.options(backend="multicore", tiling=True, verify=True):
    sp = _lifted_dp_nonzero_lb.specialize(x)
    got = _lifted_dp_nonzero_lb(x)
  assert "wf_td" in sp.module.source
  np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. 3D causal & reverse wavefront blocking parity
# ---------------------------------------------------------------------------


@par.jit
def _wf_3d_causal(x):
  def step(p, coord):
    return 0.4 * x[coord] + 0.3 * p[0] + 0.2 * p[1] + 0.1 * p[2]

  return par.wavefront(step, x.shape, 0.25, offsets=((2, 0, 0), (0, 1, 0), (1, 0, 2)))


@par.jit
def _wf_3d_reverse(x):
  def step(p, coord):
    return 0.4 * x[coord] + 0.25 * p[0] + 0.2 * p[1] + 0.15 * p[2]

  return par.wavefront(step, x.shape, 0.2, offsets=((-1, 0, 0), (0, -1, 0), (0, 0, -2)), normal=(-1, -1, -1))


@pytest.mark.parametrize("shape", [(5, 0, 7), (1, 19, 1), (13, 17, 19), (20, 16, 24)])
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_blocked_3d_parity(monkeypatch, shape, backend):
  if backend != "cuda":
    monkeypatch.setenv("PARAKEET_WAVEFRONT_TILE", "6")
  rng = np.random.default_rng(4043)
  x = rng.normal(size=shape)
  ctx = _cuda_simulator(monkeypatch) if backend == "cuda" else contextlib.nullcontext()
  with ctx:
    with par.options(**_backend_opts(backend, tiling=False)):
      ref_fwd = _wf_3d_causal(x)
      ref_rev = _wf_3d_reverse(x)
    with par.options(**_backend_opts(backend, tiling=True)):
      got_fwd = _wf_3d_causal(x)
      got_rev = _wf_3d_reverse(x)
  np.testing.assert_allclose(got_fwd, ref_fwd, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(got_rev, ref_rev, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Negative test: mixed-sign offsets cleanly fall back without miscompiling
# ---------------------------------------------------------------------------


@par.jit
def _mixed_sign_wavefront(x):
  def step(p, coord):
    return x[coord] + 0.3 * p[0] + 0.2 * p[1]

  return par.wavefront(step, x.shape, 0.0, offsets=((1, -1), (0, 1)))


def test_mixed_sign_offset_falls_back_cleanly():
  rng = np.random.default_rng(4044)
  x = rng.normal(size=(23, 29))
  with par.options(backend="multicore", tiling=True, verify=True):
    sp = _mixed_sign_wavefront.specialize(x)
    got = _mixed_sign_wavefront(x)
  # Mixed-sign offsets must fall back to unblocked hyperplane lowering (no macro-tile loop).
  assert "wf_td" not in sp.module.source

  # Exact reference (normal is (2, 1) -> sweep i ascending, j ascending).
  expected = np.zeros_like(x)
  for i in range(x.shape[0]):
    for j in range(x.shape[1]):
      p0 = expected[i - 1, j + 1] if (i >= 1 and j + 1 < x.shape[1]) else 0.0
      p1 = expected[i, j - 1] if j >= 1 else 0.0
      expected[i, j] = x[i, j] + 0.3 * p0 + 0.2 * p1
  np.testing.assert_allclose(got, expected[-1, -1], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Blocked vs unblocked AD parity: JVP and checkpointed reverse-mode VJP
# ---------------------------------------------------------------------------


def _vjp_single_2d(x, w, bias):
  def step(p, coord):
    i, j = coord
    return x[i, j] + w[i] + np.tanh(0.3 * p[0] + 0.2 * p[1] + 0.1 * p[2])

  return par.wavefront(step, x.shape, bias, offsets=((1, 0), (0, 1), (1, 1)))


def _vjp_multifield_2d(x, bias):
  def step(prev, coord):
    top, left, diag = prev
    u = x[coord] + 0.3 * top[0] + 0.2 * left[1] + 0.1 * diag[0]
    v = np.tanh(0.25 * top[1] - 0.15 * left[0] + 0.1 * diag[1] + 0.4 * x[coord])
    if x[coord] > 0.0:
      u = np.tanh(u + 0.35 * v)
    return (u, v + 0.2 * u)

  u, v = par.wavefront(step, x.shape, (bias, -0.5 * bias), offsets=((1, 0), (0, 1), (1, 1)))
  return u + 0.6 * v


def _vjp_multilag_2d(x, bias):
  def step(p, coord):
    return x[coord] + np.tanh(0.25 * p[0] + 0.2 * p[1] + 0.1 * p[2])

  return par.wavefront(step, x.shape, bias, offsets=((2, 0), (0, 2), (1, 1)))


def _vjp_reverse_2d(x, bias):
  def step(p, coord):
    return x[coord] + np.tanh(0.25 * p[0] + 0.2 * p[1] + 0.1 * p[2])

  return par.wavefront(step, x.shape, bias, offsets=((-1, 0), (0, -1), (-1, -1)), normal=(-1, -1))


def _vjp_legacy_2d(x, t0, l0, c0):
  def step(top, left, diag, i, j):
    return x[i, j] + np.tanh(0.3 * top + 0.2 * left + 0.1 * diag)

  return par.wavefront(step, x.shape, t0, l0, init_corner=c0)


@pytest.mark.parametrize("shape", [(0, 10), (1, 35), (37, 53)])
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_blocked_2d_vjp_parity_single_multifield_multilag_reverse_legacy(monkeypatch, shape, backend):
  if backend != "cuda":
    monkeypatch.setenv("PARAKEET_WAVEFRONT_TILE", "12")

  rng = np.random.default_rng(4045)
  x = rng.normal(size=shape).astype(np.float64)
  w = rng.normal(size=(shape[0],)).astype(np.float64)
  bias = 0.3

  ctx = _cuda_simulator(monkeypatch) if backend == "cuda" else contextlib.nullcontext()
  with ctx:
    with par.options(**_backend_opts(backend, tiling=False)):
      v1_u, (gx1_u, gw1_u, gb1_u) = par.value_and_grad(_vjp_single_2d, argnum=(0, 1, 2))(x, w, bias)
      v2_u, (gx2_u, gb2_u) = par.value_and_grad(_vjp_multifield_2d, argnum=(0, 1))(x, bias)
      v3_u, (gx3_u, gb3_u) = par.value_and_grad(_vjp_multilag_2d, argnum=(0, 1))(x, bias)
      v4_u, (gx4_u, gb4_u) = par.value_and_grad(_vjp_reverse_2d, argnum=(0, 1))(x, bias)
      v5_u, (gx5_u, gt5_u, gl5_u, gc5_u) = par.value_and_grad(_vjp_legacy_2d, argnum=(0, 1, 2, 3))(x, 0.5, -0.3, 0.7)

    with par.options(**_backend_opts(backend, tiling=True)):
      v1_b, (gx1_b, gw1_b, gb1_b) = par.value_and_grad(_vjp_single_2d, argnum=(0, 1, 2))(x, w, bias)
      v2_b, (gx2_b, gb2_b) = par.value_and_grad(_vjp_multifield_2d, argnum=(0, 1))(x, bias)
      v3_b, (gx3_b, gb3_b) = par.value_and_grad(_vjp_multilag_2d, argnum=(0, 1))(x, bias)
      v4_b, (gx4_b, gb4_b) = par.value_and_grad(_vjp_reverse_2d, argnum=(0, 1))(x, bias)
      v5_b, (gx5_b, gt5_b, gl5_b, gc5_b) = par.value_and_grad(_vjp_legacy_2d, argnum=(0, 1, 2, 3))(x, 0.5, -0.3, 0.7)

  np.testing.assert_allclose(v1_b, v1_u, rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(gx1_b, gx1_u, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gw1_b, gw1_u, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gb1_b, gb1_u, rtol=1e-10, atol=1e-10)

  np.testing.assert_allclose(v2_b, v2_u, rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(gx2_b, gx2_u, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gb2_b, gb2_u, rtol=1e-10, atol=1e-10)

  np.testing.assert_allclose(v3_b, v3_u, rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(gx3_b, gx3_u, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gb3_b, gb3_u, rtol=1e-10, atol=1e-10)

  np.testing.assert_allclose(v4_b, v4_u, rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(gx4_b, gx4_u, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gb4_b, gb4_u, rtol=1e-10, atol=1e-10)

  np.testing.assert_allclose(v5_b, v5_u, rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(gx5_b, gx5_u, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gt5_b, gt5_u, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gl5_b, gl5_u, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gc5_b, gc5_u, rtol=1e-10, atol=1e-10)


def test_blocked_2d_jvp_parity(monkeypatch):
  monkeypatch.setenv("PARAKEET_WAVEFRONT_TILE", "16")
  rng = np.random.default_rng(4046)
  x = rng.normal(size=(37, 53))
  dx = rng.normal(size=(37, 53))

  def f(arr, b):
    def step(p, c):
      return arr[c] + np.tanh(0.3 * p[0] + 0.2 * p[1] + 0.1 * p[2])

    return par.wavefront(step, arr.shape, b, offsets=((1, 0), (0, 1), (1, 1)))

  with par.options(backend="multicore", tiling=False, verify=True):
    val_u, dval_u = par.jvp(f, (x, 0.25), (dx, 0.5))
  with par.options(backend="multicore", tiling=True, verify=True):
    val_b, dval_b = par.jvp(f, (x, 0.25), (dx, 0.5))
  np.testing.assert_allclose(val_b, val_u, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(dval_b, dval_u, rtol=1e-11, atol=1e-11)


# ---------------------------------------------------------------------------
# 6. Verify reduced macro-diagonal barrier / kernel launch count in IR & CUDA sim
# ---------------------------------------------------------------------------


@par.jit
def _static_256_wf(x):
  def step(p, c):
    return x[c] + 0.3 * p[0] + 0.2 * p[1] + 0.1 * p[2]

  return par.wavefront(step, (256, 256), 0.0, offsets=((1, 0), (0, 1), (1, 1)))


def test_blocked_ir_reduces_macro_diagonal_barriers():
  x = np.zeros((256, 256), dtype=np.float64)
  with par.options(backend="multicore", tiling=True, verify=True):
    sp = _static_256_wf.specialize(x)

  # Lowered IR must have a ForRange over macro-diagonals `wf_td` containing a heavy ParLoop.
  outer_loops = [
    s for s in ir.walk_stmts(sp.function.body) if isinstance(s, ir.ForRange) and s.var.name.startswith("wf_td")
  ]
  assert len(outer_loops) == 1
  td_loop = outer_loops[0]
  par_loops = [s for s in ir.walk_stmts(td_loop.body) if isinstance(s, ir.ParLoop)]
  assert len(par_loops) == 1
  assert par_loops[0].heavy is True

  # Static macro-diagonal count for 256x256 with B=64 is (4 + 4 - 1) = 7 << (256 + 256 - 1) = 511.
  # Check via constant defs in function body.
  defs = {s.var.uid: s.value for s in ir.walk_stmts(sp.function.body) if isinstance(s, ir.Assign)}

  def _eval_const(e: ir.Expr) -> int:
    if isinstance(e, ir.Const):
      return int(e.value)
    if isinstance(e, ir.Var) and e.uid in defs:
      return _eval_const(defs[e.uid])
    if isinstance(e, ir.Prim):
      a, b = _eval_const(e.args[0]), _eval_const(e.args[1])
      if e.op == "add":
        return a + b
      if e.op == "sub":
        return a - b
      if e.op == "floordiv":
        return a // b
    raise AssertionError(f"cannot evaluate {e}")

  macro_diags = _eval_const(td_loop.stop)
  assert macro_diags == 7
  assert macro_diags < 256 + 256 - 1


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires POSIX")
def test_blocked_cuda_launch_count_reduced(monkeypatch):
  rng = np.random.default_rng(4047)
  x = rng.normal(size=(64, 64))

  @par.jit
  def wf_cuda(arr):
    def step(p, c):
      return arr[c] + 0.3 * p[0] + 0.2 * p[1] + 0.1 * p[2]

    return par.wavefront(step, arr.shape, 0.0, offsets=((1, 0), (0, 1), (1, 1)))

  with _cuda_simulator(monkeypatch) as CudaDevice:
    with par.options(backend="cuda", device_threshold=1, device_fallback="error", tiling=False, verify=True):
      wf_cuda(x)  # warmup compile
      dev = CudaDevice.get()
      before_u = dev.launches
      ref = wf_cuda(x)
      launches_unblocked = dev.launches - before_u

    with par.options(backend="cuda", device_threshold=1, device_fallback="error", tiling=True, verify=True):
      wf_cuda(x)  # warmup compile
      dev = CudaDevice.get()
      before_b = dev.launches
      got = wf_cuda(x)
      launches_blocked = dev.launches - before_b

  np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
  # Unblocked 64x64 issues 64 + 64 - 1 = 127 launches; GPU blocked (B=8) issues 8 + 8 - 1 = 15 launches!
  assert launches_unblocked == 127
  assert launches_blocked == 15
  assert launches_blocked < launches_unblocked // 4
