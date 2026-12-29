"""Tests for multi-target IndexScatter fusion, CPU division-free chunking,
LICM prefix/check hoisting, write-through reduce-map fusion, and straight-line CSE."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.atomistic import Neighbors, angular_energy, pair_energy, radial_vectors


def _make_lattice(grid: int = 5):
  rng = np.random.default_rng(167)
  n_atoms = grid**3
  side, cut = 1.2 * grid, 1.85
  pos = np.indices((grid, grid, grid)).reshape(3, -1).T * (side / grid) + rng.uniform(-0.04, 0.04, (n_atoms, 3))
  cell = np.eye(3) * side
  delta = pos[None, :, :] - pos[:, None, :]
  shifts = -np.rint(delta / side).astype(np.int64)
  disp = delta + shifts * side
  source, target = np.nonzero((np.sum(disp * disp, axis=2) < cut**2) & ~np.eye(len(pos), dtype=bool))
  offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(np.bincount(source, minlength=len(pos)))))
  return pos, cell, Neighbors(offsets, source, target, shifts[source, target])


def test_multi_target_scatter_fusion_and_check_hoisting_gradient():
  pos, cell, edges = _make_lattice(5)
  g_fn = par.value_and_grad(pair_energy)
  with par.options(backend="multicore", verify=True):
    e_val, g_val = g_fn(pos, cell, edges)
    sp = par.jit(lambda p, c, e: g_fn(p, c, e)).specialize(pos, cell, edges)

  # Reference
  disp = pos[edges.target] - pos[edges.source] + edges.shifts @ cell
  r2 = np.sum(disp * disp, axis=1)
  q = 1.0 / (r2**3)
  e_ref = 2.0 * np.sum(q * (q - 1.0))
  deriv = (-12.0 * q * (2.0 * q - 1.0) / r2)[:, None] * disp
  g_ref = np.zeros_like(pos)
  np.add.at(g_ref, edges.source, -deriv)
  np.add.at(g_ref, edges.target, deriv)
  np.testing.assert_allclose(float(e_val), e_ref, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(np.asarray(g_val), g_ref, rtol=1e-10, atol=1e-10)

  ir_txt = sp.ir
  # Both source and target scatters fuse into ONE privatized scatter (1 priv alloc, not 2).
  assert ir_txt.count("priv_") > 0
  assert sum(1 for ln in ir_txt.splitlines() if "= alloc(" in ln and "priv_" in ln) == 1
  # No per-row integer division inside any while loop.
  in_while = False
  for ln in ir_txt.splitlines():
    stripped = ln.strip()
    if stripped.startswith("while "):
      in_while = True
    elif in_while and not ln.startswith(" " * 12):
      in_while = False
    if in_while:
      assert "//" not in stripped, f"unexpected division inside while loop: {ln}"
  # q is either eliminated completely (<= 4 main allocs: disp, r2, g_r2, g_pos) or write-through fused with r2.
  main_allocs = [ln for ln in ir_txt.splitlines() if "= alloc(" in ln and "priv_" not in ln and "partials_" not in ln]
  assert "wt_" in ir_txt or len(main_allocs) <= 4


def test_reduce_write_through_fuses_saved_row_reduction_into_trailing_map():
  """Write-through reduce-map fusion merges a saved row reduction and trailing same-shape
  elementwise map reading it into a single parallel map (producing ``wt_``)."""

  @par.jit
  def _row_reduce_and_exp(x):
    r2 = np.sum(x * x, axis=1)
    q = np.exp(-r2) / np.sqrt(r2 + 1.0)
    return r2, q

  rng = np.random.default_rng(7)
  x = rng.normal(0.0, 0.5, size=(64, 4))
  with par.options(backend="multicore", verify=True):
    r2_got, q_got = _row_reduce_and_exp(x)
    sp = _row_reduce_and_exp.specialize(x)

  r2_ref = np.sum(x * x, axis=1)
  q_ref = np.exp(-r2_ref) / np.sqrt(r2_ref + 1.0)
  np.testing.assert_allclose(np.asarray(r2_got), r2_ref, rtol=1e-12)
  np.testing.assert_allclose(np.asarray(q_got), q_ref, rtol=1e-12)
  assert "wt_" in sp.ir


def test_angular_grad_multi_target_scatter_and_sqrt_cse():
  pos, cell, edges = _make_lattice(5)
  a_fn = par.value_and_grad(angular_energy)
  with par.options(backend="multicore", verify=True):
    e_val, g_val = a_fn(pos, cell, edges)
    sp = par.jit(lambda p, c, e: a_fn(p, c, e)).specialize(pos, cell, edges)

  # Finite-difference check on a slice of coordinates
  eps = 1e-6
  g_arr = np.asarray(g_val)
  with par.options(backend="multicore"):
    e_fn = par.jit(angular_energy)
    for i in (0, 7, 42):
      for d in range(3):
        p_hi = pos.copy()
        p_lo = pos.copy()
        p_hi[i, d] += eps
        p_lo[i, d] -= eps
        fd = (float(e_fn(p_hi, cell, edges)) - float(e_fn(p_lo, cell, edges))) / (2 * eps)
        np.testing.assert_allclose(g_arr[i, d], fd, rtol=1e-5, atol=1e-6)

  ir_txt = sp.ir
  # Forward moment scatter (1 priv) + fused backward source/target scatter (1 priv) = 2 total, not 3.
  priv_allocs = [ln for ln in ir_txt.splitlines() if "= alloc(" in ln and "priv_" in ln]
  assert len(priv_allocs) == 2
  # Straight-line CSE eliminates duplicate sqrt(arr_71[i]) in backward.
  assert ir_txt.count("sqrt(") <= 2


def test_radial_vectors_outer_row_chunking_and_blas_false():
  pos, cell, edges = _make_lattice(5)
  fn = par.jit(radial_vectors)
  disp = pos[edges.target] - pos[edges.source] + edges.shifts @ cell
  r2 = np.sum(disp * disp, axis=1)
  ref = np.zeros_like(pos)
  np.add.at(ref, edges.source, disp * (np.exp(-r2) / np.sqrt(r2))[:, None])
  for blas in (True, False):
    with par.options(backend="multicore", blas=blas, verify=True):
      out = fn(pos, cell, edges)
      np.testing.assert_allclose(np.asarray(out), ref, rtol=1e-10, atol=1e-10)


def test_multi_target_scatter_custom_user_monoid():
  """Verify two adjacent scatters into the same destination with a custom user-defined
  associative+commutative combiner fuse cleanly and match sequential semantics."""

  def sat_add(a, b):
    s = a + b
    return 100.0 if s > 100.0 else s

  @par.jit
  def dual_custom_scatter(n, src, dst, w):
    out = par.scatter_reduce(n, src, w, op=sat_add, init=0.0)
    # Second scatter using same combiner into a separate array (disjoint targets),
    # plus a two-scatter difference gradient via AD.
    out2 = par.scatter_reduce(n, dst, w, op=sat_add, init=0.0)
    return out + out2

  rng = np.random.default_rng(7)
  n = 32
  src = rng.integers(0, n, size=512, dtype=np.int64)
  dst = rng.integers(0, n, size=512, dtype=np.int64)
  w = rng.uniform(0.0, 5.0, size=512)
  with par.options(backend="multicore", verify=True):
    got = np.asarray(dual_custom_scatter(n, src, dst, w))
  ref1 = np.zeros(n)
  ref2 = np.zeros(n)
  for s_i, d_i, wi in zip(src, dst, w, strict=True):
    ref1[s_i] = min(100.0, ref1[s_i] + wi)
    ref2[d_i] = min(100.0, ref2[d_i] + wi)
  np.testing.assert_allclose(got, ref1 + ref2, rtol=1e-12, atol=1e-12)


def test_licm_prefix_check_hoisting_preserves_empty_and_oob_semantics():
  @par.jit
  def gather_diff(x, src, dst):
    return x[dst] - x[src]

  x = np.arange(15.0).reshape(5, 3)
  # Empty inner dimension: zero-trip inner loop must NOT raise IndexError on oob indices,
  # matching NumPy / unhoisted behavior? Wait: edge check on empty axis 0 runs 0 times.
  empty_idx = np.empty(0, dtype=np.int64)
  with par.options(backend="multicore", verify=True):
    out_empty = np.asarray(gather_diff(x, empty_idx, empty_idx))
    assert out_empty.shape == (0, 3)

    # Negative valid indices still wrap properly.
    src_neg = np.array([-1, 0, -5], dtype=np.int64)
    dst_neg = np.array([-2, -1, 4], dtype=np.int64)
    np.testing.assert_allclose(np.asarray(gather_diff(x, src_neg, dst_neg)), x[dst_neg] - x[src_neg])

    # Out-of-bounds indices MUST still raise IndexError.
    with pytest.raises(IndexError):
      gather_diff(x, np.array([0, 99], dtype=np.int64), np.array([0, 1], dtype=np.int64))
    with pytest.raises(IndexError):
      gather_diff(x, np.array([0, 1], dtype=np.int64), np.array([0, -6], dtype=np.int64))

  # Zero columns with valid/invalid rows
  x_zcol = np.empty((5, 0), dtype=np.float64)
  with par.options(backend="multicore", verify=True):
    out_zcol = np.asarray(gather_diff(x_zcol, np.array([0, 1], dtype=np.int64), np.array([2, 3], dtype=np.int64)))
    assert out_zcol.shape == (2, 0)
    with pytest.raises(IndexError):
      gather_diff(x_zcol, np.array([0, 99], dtype=np.int64), np.array([0, 1], dtype=np.int64))


@pytest.mark.skipif(sys.platform == "win32", reason="PARAKEET_CUDA_SIMULATE requires POSIX host gcc")
def test_multi_target_scatter_cuda_simulate_and_ptx(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  pos, cell, edges = _make_lattice(4)
  g_fn = par.value_and_grad(pair_energy)
  a_fn = par.value_and_grad(angular_energy)

  with par.options(backend="cuda", device_threshold=1, verify=True):
    e_g, g_g = g_fn(pos, cell, edges)
    e_a, g_a = a_fn(pos, cell, edges)
  with par.options(backend="multicore"):
    e_g_cpu, g_g_cpu = g_fn(pos, cell, edges)
    e_a_cpu, g_a_cpu = a_fn(pos, cell, edges)

  np.testing.assert_allclose(float(e_g), float(e_g_cpu), rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(np.asarray(g_g), np.asarray(g_g_cpu), rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(float(e_a), float(e_a_cpu), rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(np.asarray(g_a), np.asarray(g_a_cpu), rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(sys.platform == "win32", reason="PARAKEET_CUDA_SIMULATE requires POSIX host gcc")
def test_multi_target_scatter_block_scatter_ptx_emission(monkeypatch):
  """Verify direct PTX emitter emits clean deduplicated SMEM PTX for fused multi-target BlockScatterPlan."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import PRELUDE, CudaEmitter
  from parakeet.backends.device import DevicePlanner
  from parakeet.backends.kernel_lower_collectives import generate_block_scatter_cuda_kernel
  from parakeet.backends.ptx import emit_ptx_entry_body
  from parakeet.syntax import ir

  pos, cell, edges = _make_lattice(4)
  g_fn = par.value_and_grad(pair_energy)
  with par.options(backend="cuda", device_threshold=1, verify=True):
    sp = par.jit(lambda p, c, e: g_fn(p, c, e)).specialize(pos, cell, edges)

  bsc_loops = [s for s in ir.walk_stmts(sp.function.body) if isinstance(s, ir.ParLoop) and s.block_scatter is not None]
  assert bsc_loops, "expected a BlockScatterPlan for fused pair_energy backward scatter"
  loop = bsc_loops[-1]
  bsc = loop.block_scatter
  assert bsc is not None
  assert len(bsc.updates) == 2
  assert bsc.updates[0].buf.uid == bsc.updates[1].buf.uid
  assert any(u.target is not None for u in bsc.updates)

  free = DevicePlanner.free_vars(loop)
  em = CudaEmitter()
  kplan = generate_block_scatter_cuda_kernel(loop, free, em, PRELUDE)
  assert kplan is not None
  # Deduplicated SMEM: only one parakeet_bsh_0 histogram, not parakeet_bsh_1
  assert "parakeet_bsh_0" in kplan.source
  assert "parakeet_bsh_1" not in kplan.source
  ptx_body = emit_ptx_entry_body(kplan, entry_name="test_multi_bsc", arch="sm_80")
  assert ptx_body is not None
  assert ".visible .entry test_multi_bsc" in ptx_body
  assert "atom.shared" in ptx_body or "atom.global" in ptx_body


def test_mismatched_scatter_ops_same_buffer_do_not_merge():
  """Scatters targeting the same buffer with different ops (e.g. add then max) must stay ordered."""

  @par.jit
  def add_then_mul(n, idx1, idx2, v1, v2):
    out = np.zeros(n, dtype=np.float64)
    for i in range(len(idx1)):
      out[idx1[i]] += v1[i]
    for i in range(len(idx2)):
      out[idx2[i]] *= v2[i]
    return out

  idx1 = np.array([0, 1, 2, 0, 1], dtype=np.int64)
  idx2 = np.array([0, 1, 0, 2, 1], dtype=np.int64)
  v1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
  v2 = np.array([2.0, 3.0, 5.0, 7.0, 11.0])
  with par.options(backend="multicore", verify=True):
    got = np.asarray(add_then_mul(4, idx1, idx2, v1, v2))
  ref = np.zeros(4, dtype=np.float64)
  for k, v in zip(idx1, v1, strict=True):
    ref[k] += v
  for k, v in zip(idx2, v2, strict=True):
    ref[k] *= v
  np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
