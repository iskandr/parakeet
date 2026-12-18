"""Regression and soundness tests for adaptive budget-capped AoS thread-privatized CPU scatter."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par


@par.jit
def _multi_same_dtype_scatter(idx, a, b, c, n):
  s0 = par.scatter_add(n, idx, a)
  s1 = par.scatter_add(n, idx, b)
  s2 = par.scatter_add(n, idx, c)
  return s0, s1, s2


@par.jit
def _mixed_identity_same_dtype_scatter(idx, x, n):
  s_add = par.scatter_add(n, idx, x)
  s_max = par.scatter_reduce(n, idx, x, np.maximum, init=np.float32(-np.inf))
  return s_add, s_max


@par.jit
def _mixed_dtype_scatter(idx, iv, fv, n):
  s_i = par.scatter_add(n, idx, iv)
  s_f = par.scatter_add(n, idx, fv)
  return s_i, s_f


@par.jit
def _custom_user_fold_scatter(idx, vals, n):
  def _lse_combine(a, b):
    m = np.maximum(a, b)
    return np.where(m == np.float32(-np.inf), m, m + np.log1p(np.exp(-np.abs(a - b))))

  return par.scatter_reduce(n, idx, vals, _lse_combine, init=np.float32(-np.inf))


@par.jit
def _custom_multi_field_fold_scatter(idx, vals, n):
  def _comb(a, b):
    return (a[0] + b[0], a[1] + b[1])

  return par.scatter_reduce(
    n,
    idx,
    (vals, np.ones_like(vals)),
    _comb,
    init=(np.float64(0.0), np.float64(0.0)),
  )


@par.jit
def _non_comm_scatter(idx, vals, n):
  def _last_plus(a, b):
    return a * np.int64(3) + b

  return par.scatter_reduce(n, idx, vals, _last_plus, init=np.int64(0))


def test_aos_codegen_and_large_dest_parallel_pileup():
  from examples.bio_gallery import single_pass_pileup

  rng = np.random.default_rng(42)
  n_obs = 120_000
  dsize = 30_000
  pos = rng.integers(0, dsize, size=n_obs, dtype=np.int64)
  bases = rng.integers(0, 4, size=n_obs, dtype=np.int64)
  phred = rng.integers(10, 42, size=n_obs, dtype=np.int64)
  is_rev = rng.integers(0, 2, size=n_obs, dtype=np.int64)

  ref = single_pass_pileup(pos, bases, phred, is_rev, dsize, _backend="c")
  got = single_pass_pileup(pos, bases, phred, is_rev, dsize, _backend="multicore")
  for r, g in zip(ref, got, strict=True):
    np.testing.assert_array_equal(g, r)

  src = single_pass_pileup.specializations[-1].source
  assert "priv_aos_" in src
  assert "mem_cap_" in src
  assert "work_cap_" in src


def test_mixed_identity_and_mixed_dtype_large_scatters():
  rng = np.random.default_rng(7)
  n_obs = 100_000
  dsize = 25_000
  idx = rng.integers(0, dsize, size=n_obs, dtype=np.int64)
  xf = rng.standard_normal(n_obs).astype(np.float32)
  xi = rng.integers(-50, 50, size=n_obs, dtype=np.int64)
  xd = rng.standard_normal(n_obs).astype(np.float64)

  # Same-dtype mixed identity (0.0 + -inf) exercises AoS non-uniform init loop
  a_ref, m_ref = _mixed_identity_same_dtype_scatter(idx, xf, dsize, _backend="c")
  a_got, m_got = _mixed_identity_same_dtype_scatter(idx, xf, dsize, _backend="multicore")
  np.testing.assert_allclose(a_got, a_ref, rtol=1e-4, atol=1e-4)
  np.testing.assert_array_equal(m_got, m_ref)
  assert "priv_aos_" in _mixed_identity_same_dtype_scatter.specializations[-1].source

  # Mixed-dtype (int64 + float64) uses SoA parallel first-touch + c-outer merge
  i_ref, f_ref = _mixed_dtype_scatter(idx, xi, xd, dsize, _backend="c")
  i_got, f_got = _mixed_dtype_scatter(idx, xi, xd, dsize, _backend="multicore")
  np.testing.assert_array_equal(i_got, i_ref)
  np.testing.assert_allclose(f_got, f_ref, rtol=1e-12, atol=1e-12)
  assert "priv_aos_" not in _mixed_dtype_scatter.specializations[-1].source


def test_custom_user_fold_and_multi_field_large_scatter():
  rng = np.random.default_rng(13)
  n_obs = 80_000
  dsize = 20_000
  idx = rng.integers(0, dsize, size=n_obs, dtype=np.int64)
  vals = rng.standard_normal(n_obs).astype(np.float32)

  # Scalar user-defined associative+commutative combiner (logaddexp)
  got_lse = _custom_user_fold_scatter(idx, vals, dsize, _backend="multicore")
  ref_lse = _custom_user_fold_scatter(idx, vals, dsize, _backend="c")
  np.testing.assert_allclose(got_lse, ref_lse, rtol=1e-4, atol=1e-4)

  # Multi-field user-defined combiner with carries -> AoS packed pair
  v64 = vals.astype(np.float64)
  s_ref, c_ref = _custom_multi_field_fold_scatter(idx, v64, dsize, _backend="c")
  s_got, c_got = _custom_multi_field_fold_scatter(idx, v64, dsize, _backend="multicore")
  np.testing.assert_allclose(s_got, s_ref, rtol=1e-12, atol=1e-12)
  np.testing.assert_array_equal(c_got, c_ref)


def test_non_commutative_sparse_empty_and_oob_edge_cases():
  rng = np.random.default_rng(29)

  # Non-commutative combiner MUST execute in deterministic sequential order even at large N
  idx_nc = rng.integers(0, 64, size=10_000, dtype=np.int64)
  vals_nc = rng.integers(1, 5, size=10_000, dtype=np.int64)
  ref_nc = _non_comm_scatter(idx_nc, vals_nc, 64, _backend="c")
  got_nc = _non_comm_scatter(idx_nc, vals_nc, 64, _backend="multicore")
  np.testing.assert_array_equal(got_nc, ref_nc)

  # Sparse large-dest scatter (total < dsize) cleanly falls back to sequential without over-allocating
  idx_sp = rng.integers(0, 100_000, size=5000, dtype=np.int64)
  a_sp = rng.integers(1, 10, size=5000, dtype=np.int64)
  r0, r1, r2 = _multi_same_dtype_scatter(idx_sp, a_sp, a_sp, a_sp, 100_000, _backend="c")
  g0, g1, g2 = _multi_same_dtype_scatter(idx_sp, a_sp, a_sp, a_sp, 100_000, _backend="multicore")
  np.testing.assert_array_equal(g0, r0)
  np.testing.assert_array_equal(g1, r1)
  np.testing.assert_array_equal(g2, r2)

  # Empty destination (dsize == 0) with empty inputs
  empty_i = np.empty(0, dtype=np.int64)
  e0, e1, e2 = _multi_same_dtype_scatter(empty_i, empty_i, empty_i, empty_i, 0, _backend="multicore")
  assert e0.shape == (0,) and e1.shape == (0,) and e2.shape == (0,)

  # Negative wrap-around and out-of-bounds error handling preserved
  idx_neg = np.array([-1, -2, 0, 1] * 2500, dtype=np.int64)
  v_neg = np.ones(10_000, dtype=np.int64)
  r0, _, _ = _multi_same_dtype_scatter(idx_neg, v_neg, v_neg, v_neg, 16, _backend="c")
  g0, _, _ = _multi_same_dtype_scatter(idx_neg, v_neg, v_neg, v_neg, 16, _backend="multicore")
  np.testing.assert_array_equal(g0, r0)

  idx_oob = np.zeros(10_000, dtype=np.int64)
  idx_oob[7777] = 20
  with pytest.raises(IndexError):
    _multi_same_dtype_scatter(idx_oob, v_neg, v_neg, v_neg, 16, _backend="multicore")


@pytest.mark.parametrize("outline", [False, True])
def test_serial_fallback_keeps_custom_combiner_semantics(monkeypatch, outline):
  # A sparse destination rules out private copies even above the work threshold.
  from parakeet.syntax import ir
  from parakeet.transforms import lowering

  if outline:
    monkeypatch.setattr(lowering, "_OUTLINE_MIN_BUFFERS", 0)

  # Keep the forced outline separate from the default specialization.
  @par.jit
  def wrapped(idx, vals, size):
    return _custom_multi_field_fold_scatter(idx, vals, size)

  compiled = wrapped if outline else _custom_multi_field_fold_scatter
  idx = np.arange(8192, dtype=np.int64) % 37
  vals = np.arange(len(idx), dtype=np.float64)
  args = (idx, vals, 32768)
  expected = _custom_multi_field_fold_scatter(*args, _backend="c")
  with par.options(backend="multicore", num_threads=4):
    actual = compiled(*args)
    fn = compiled.specialize(*args).function
  for x, y in zip(actual, expected, strict=True):
    np.testing.assert_array_equal(x, y)
  single_worker = any(
    isinstance(stmt, ir.ParLoop) and isinstance(stmt.nchunks, ir.Const) and stmt.nchunks.value == 1
    for stmt in ir.walk_stmts(fn.body)
  )
  assert single_worker == outline
