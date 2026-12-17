"""Regression tests for delayed stack_arrays, small-constant IndexReduce unrolling,
broadcast semilattice canonicalization, triangular bounds/work, and SIMD expf."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from examples.bio_extended import (
  contact_map_comp,
  contact_map_loop,
  dihedral_backbone_numpy,
  dihedral_backbone_par,
)
from examples.diverse_algorithms import bilateral_filter_comp, bilateral_filter_par
from parakeet.backends import toolchain


def test_dihedral_backbone_numpy_eliminates_stack_allocs_and_matches_par():
  rng = np.random.default_rng(7)
  n_c = rng.standard_normal((16, 32, 3))
  ca_c = rng.standard_normal((16, 32, 3))
  c_c = rng.standard_normal((16, 32, 3))

  phi_np, psi_np = dihedral_backbone_numpy(n_c, ca_c, c_c)
  phi_p, psi_p = dihedral_backbone_par(n_c, ca_c, c_c)
  np.testing.assert_allclose(phi_np, phi_p, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(psi_np, psi_p, rtol=1e-12, atol=1e-12)

  ir_s = str(dihedral_backbone_numpy.specialize(n_c, ca_c, c_c).ir)
  assert "stack_" not in ir_s
  assert "def sub_" not in ir_s
  assert ir_s.count("alloc(") <= 4


def test_delayed_stack_const_dynamic_aliasing_and_empty():
  @par.jit
  def stack_const_and_dynamic(a, b, c, idx):
    s = np.stack((a, b, c), axis=-1)
    const_sum = s[:, 0] + 2.0 * s[:, 1] + 3.0 * s[:, 2]
    dyn = np.empty(a.shape[0], dtype=np.float64)
    for i in range(a.shape[0]):
      dyn[i] = s[i, idx[i]]
    return const_sum, dyn

  rng = np.random.default_rng(11)
  a = rng.standard_normal(19)
  b = rng.standard_normal(19)
  c = rng.standard_normal(19)
  idx = rng.integers(0, 3, size=19, dtype=np.int64)
  cs, dy = stack_const_and_dynamic(a, b, c, idx)
  ref_s = np.stack((a, b, c), axis=-1)
  np.testing.assert_allclose(cs, ref_s[:, 0] + 2.0 * ref_s[:, 1] + 3.0 * ref_s[:, 2], rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(dy, ref_s[np.arange(19), idx], rtol=1e-12, atol=1e-12)

  # Empty shape
  empty = np.empty(0, dtype=np.float64)
  empty_i = np.empty(0, dtype=np.int64)
  cs0, dy0 = stack_const_and_dynamic(empty, empty, empty, empty_i)
  assert cs0.shape == (0,) and dy0.shape == (0,)

  # Copy-on-write / mutation isolation: mutating input after stack must not affect stack
  @par.jit
  def mutate_input_after_stack(x, y):
    a_loc = x.copy()
    s = np.stack((a_loc, y), axis=-1)
    a_loc[0] = 999.0
    return s[:, 0] + s[:, 1]

  got = mutate_input_after_stack(a, b)
  np.testing.assert_allclose(got, a + b, rtol=1e-12, atol=1e-12)

  # Mutating stacked output must not affect input
  @par.jit
  def mutate_stack_output(x, y):
    a_loc = x.copy()
    s = np.stack((a_loc, y), axis=-1)
    s[0, 0] = -777.0
    return a_loc, s

  a_out, s_out = mutate_stack_output(a, b)
  np.testing.assert_allclose(a_out, a, rtol=1e-12, atol=1e-12)
  assert s_out[0, 0] == -777.0


def test_delayed_stack_and_small_const_reduce_value_and_grad():
  def loss_fn(a, b):
    cx = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    cy = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    cz = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    c = np.stack((cx, cy, cz), axis=-1)
    return np.sum(np.sum(c * c, axis=-1))

  vg = par.value_and_grad(loss_fn, wrt=(0, 1))
  rng = np.random.default_rng(13)
  a = rng.standard_normal((12, 3))
  b = rng.standard_normal((12, 3))
  val, (ga, gb) = vg(a, b)

  ref_c = np.cross(a, b)
  np.testing.assert_allclose(val, float(np.sum(ref_c * ref_c)), rtol=1e-11, atol=1e-11)
  eps = 1e-6
  for i in range(4):
    for j in range(3):
      ap, am = a.copy(), a.copy()
      ap[i, j] += eps
      am[i, j] -= eps
      fd_a = (np.sum(np.cross(ap, b) ** 2) - np.sum(np.cross(am, b) ** 2)) / (2 * eps)
      np.testing.assert_allclose(ga[i, j], fd_a, rtol=1e-6, atol=1e-6)
      bp, bm = b.copy(), b.copy()
      bp[i, j] += eps
      bm[i, j] -= eps
      fd_b = (np.sum(np.cross(a, bp) ** 2) - np.sum(np.cross(a, bm) ** 2)) / (2 * eps)
      np.testing.assert_allclose(gb[i, j], fd_b, rtol=1e-6, atol=1e-6)


def test_small_const_reduce_unroll_custom_combiner():
  @par.jit
  def custom_3vec_reduce(a, b, c):
    s = np.stack((a, b, c), axis=-1)

    def comb(acc, x):
      return acc * 0.5 + x * x + 1.0

    return par.map(lambda row: par.reduce(comb, row, init=0.25), s)

  rng = np.random.default_rng(17)
  a = rng.standard_normal(23)
  b = rng.standard_normal(23)
  c = rng.standard_normal(23)
  got = custom_3vec_reduce(a, b, c)
  acc = np.full(23, 0.25)
  for col in (a, b, c):
    acc = acc * 0.5 + col * col + 1.0
  np.testing.assert_allclose(got, acc, rtol=1e-12, atol=1e-12)


def test_broadcast_semilattice_soundness_and_control_flow_scoping():
  @par.jit
  def triple_bcast(a, b, c):
    ab = a + b
    bc = b + c
    abc1 = ab + bc
    abc2 = ab + c
    return abc1 + abc2

  rng = np.random.default_rng(19)
  a5 = rng.standard_normal(5)
  b1 = rng.standard_normal(1)
  c5 = rng.standard_normal(5)
  c7 = rng.standard_normal(7)
  np.testing.assert_allclose(triple_bcast(a5, b1, c5), 2.0 * a5 + 3.0 * b1 + 2.0 * c5, rtol=1e-12, atol=1e-12)

  # Incompatible shapes across transitive broadcast (5, 1, 7) MUST still raise ValueError
  with pytest.raises(ValueError, match="broadcast"):
    triple_bcast(a5, b1, c7)

  # Zero-sized broadcast (0, 1, 0) works; (0, 1, 5) raises ValueError
  a0 = np.empty(0, dtype=np.float64)
  assert triple_bcast(a0, b1, a0).shape == (0,)
  with pytest.raises(ValueError, match="broadcast"):
    triple_bcast(a0, b1, c5)

  # Control-flow scoping: broadcast created inside an if-branch must never leak out of scope
  @par.jit
  def branch_bcast(a, b, flag):
    acc = 0.0
    if flag > 0:
      ab = a + b
      acc = float(np.sum(ab))
    return acc + float(np.sum(a + b))

  np.testing.assert_allclose(branch_bcast(a5, b1, 1), 2.0 * float(np.sum(a5 + b1)), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(branch_bcast(a5, b1, 0), float(np.sum(a5 + b1)), rtol=1e-12, atol=1e-12)

  # Slice length canonicalization: x[1:] - x[:-1] matches NumPy on empty, singleton, and general inputs
  @par.jit
  def diff1(x):
    return x[1:] - x[:-1]

  for n in (0, 1, 2, 17):
    x = rng.standard_normal(n)
    np.testing.assert_allclose(diff1(x), x[1:] - x[:-1], rtol=1e-12, atol=1e-12)


def test_triangular_bounds_elim_and_work_contact_map():
  rng = np.random.default_rng(23)
  for n in (0, 1, 2, 5, 128):
    coords = rng.standard_normal((n, 3)) * 10.0
    r1, c1 = contact_map_comp(coords, 8.0)
    r2, c2 = contact_map_loop(coords, 8.0)
    np.testing.assert_array_equal(r1, r2)
    np.testing.assert_array_equal(c1, c2)

  # Verify inner triangular j-loops have zero checks and triangular work uses N // 2 (not Const(8))
  coords = rng.standard_normal((64, 3)) * 10.0
  ir_s = str(contact_map_comp.specialize(coords, 8.0).ir)
  assert "// 2" in ir_s
  lines = ir_s.splitlines()
  for idx, line in enumerate(lines):
    if "for j_" in line:
      indent = len(line) - len(line.lstrip())
      for sub in lines[idx + 1 :]:
        if sub.strip() and (len(sub) - len(sub.lstrip())) <= indent:
          break
        assert "check " not in sub, f"unexpected inner bounds check in triangular loop: {sub}"

  # Out-of-bounds second dimension must still raise IndexError (hoisted checks preserved)
  bad_coords = rng.standard_normal((16, 2))
  with pytest.raises(IndexError):
    contact_map_comp(bad_coords, 8.0)


def test_simd_expf_fma_accuracy_and_bilateral_parity():
  @par.jit
  def exp_f32(x):
    return np.exp(x)

  edge = np.array(
    [0.0, -0.0, 1.0, -1.0, -87.3, -95.0, -103.5, -104.5, -120.0, 88.0, 88.7, 89.0, 100.0, np.inf, -np.inf, np.nan],
    dtype=np.float32,
  )
  got_edge = exp_f32(edge)
  with np.errstate(over="ignore"):
    ref_edge = np.exp(edge)
  assert np.isnan(got_edge[-1])
  assert np.isposinf(got_edge[-3])
  assert got_edge[-2] == 0.0
  finite_mask = np.isfinite(ref_edge) & (ref_edge > 0.0)
  np.testing.assert_allclose(got_edge[finite_mask], ref_edge[finite_mask], rtol=1e-6, atol=0.0)

  grid = np.linspace(-88.0, 88.0, 10001, dtype=np.float32)
  got_grid = exp_f32(grid)
  ref_grid = np.exp(grid.astype(np.float64)).astype(np.float32)
  ulps = np.abs(got_grid.view(np.int32) - ref_grid.view(np.int32))
  assert int(np.max(ulps)) <= 2

  # Bilateral filter parity & generated C checks
  rng = np.random.default_rng(29)
  img = rng.standard_normal((48, 48)).astype(np.float32)
  out_p = bilateral_filter_par(img, 2, 1.5, 0.5)
  out_c = bilateral_filter_comp(img, 2, 1.5, 0.5)
  np.testing.assert_allclose(out_p, out_c, rtol=1e-5, atol=1e-5)
  src = bilateral_filter_par.specialize(img, 2, 1.5, 0.5).source
  assert "PARAKEET_FMAF" in src
  if toolchain.supports_simd_pragmas():
    assert "#pragma omp simd" in src
