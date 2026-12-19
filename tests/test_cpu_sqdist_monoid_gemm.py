"""Regression & soundness tests for CPU tiled GEMM lowering of ``sqdist``,
general ``bias`` / ``score_post`` monoidal tiles (``flash_monoid``, ``monoid_lse``),
and dense ``dot`` / ``sqdist`` ``pairwise_fold`` reductions (both ``blas=True``
and pure-compiled ``blas=False``)."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from examples.algebraic_gallery import (
  nearest_comp,
  nearest_numpy,
  nearest_par,
  rbf_regression_comp,
  rbf_regression_helpers,
  rbf_regression_numpy,
  rbf_regression_par,
)
from examples.diverse_algorithms import sinkhorn_log_numpy
from parakeet.backends import blas as cpu_blas


@pytest.mark.parametrize("blas", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cpu_tiled_sqdist_flash_monoid_rbf_all_variants(blas, dtype):
  rng = np.random.default_rng(101 + int(blas))
  xq = rng.standard_normal((73, 19)).astype(dtype)
  xt = rng.standard_normal((131, 19)).astype(dtype)
  yt = rng.standard_normal((131, 11)).astype(dtype)
  neg_gamma = dtype(-0.25)

  d2 = np.sum((xq.astype(np.float64)[:, None, :] - xt.astype(np.float64)[None, :, :]) ** 2, axis=-1)
  s = d2 * (-0.25)
  e = np.exp(s - np.max(s, axis=-1, keepdims=True))
  ref = ((e / np.sum(e, axis=-1, keepdims=True)) @ yt.astype(np.float64)).astype(dtype)
  tol = 1e-4 if dtype == np.float32 else 1e-10

  expected_op = "parakeet_gemm_acc(" if blas else "parakeet_micro_gemm_acc("
  with par.options(backend="multicore", blas=blas, verify=True):
    for fn in (rbf_regression_numpy, rbf_regression_helpers, rbf_regression_comp, rbf_regression_par):
      spec = fn.specialize(xq, xt, yt, neg_gamma)
      assert expected_op in spec.module.source, f"{fn.__name__} missed CPU tiled GEMM"
      got = fn(xq, xt, yt, neg_gamma)
      np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("blas", [True, False])
def test_cpu_tiled_flash_monoid_bias_and_softcap_score_post(blas):
  """General additive bias (Tier 1) and arbitrary score_post softcap (Tier 2) run on CPU tiled GEMM."""
  rng = np.random.default_rng(202)
  b, h, m, n, d = 2, 2, 67, 71, 24
  q = (rng.standard_normal((b, h, m, d)) * 0.25).astype(np.float32)
  k = (rng.standard_normal((b, h, n, d)) * 0.25).astype(np.float32)
  v = (rng.standard_normal((b, h, n, d)) * 0.25).astype(np.float32)
  bias = (rng.standard_normal((m, n)) * 0.3).astype(np.float32)

  @par.jit
  def biased_attn(q_, k_, v_, bias_):
    s = np.matmul(q_, np.swapaxes(k_, -1, -2)) * np.float32(d**-0.5) + bias_[None, None, :, :]
    mx = np.max(s, axis=-1, keepdims=True)
    e = np.exp(s - mx)
    return np.matmul(e / np.sum(e, axis=-1, keepdims=True), v_)

  @par.jit
  def softcap_attn(q_, k_, v_):
    s = np.tanh(np.matmul(q_, np.swapaxes(k_, -1, -2)) * np.float32(0.25)) * np.float32(5.0)
    mx = np.max(s, axis=-1, keepdims=True)
    e = np.exp(s - mx)
    return np.matmul(e / np.sum(e, axis=-1, keepdims=True), v_)

  expected_op = "parakeet_gemm_acc(" if blas else "parakeet_micro_gemm_acc("
  for fn, args in ((biased_attn, (q, k, v, bias)), (softcap_attn, (q, k, v))):
    with par.options(backend="c", fusion=False, tiling=False, blas=False):
      ref = fn(*args)
    with par.options(backend="multicore", blas=blas, verify=True):
      spec = fn.specialize(*args)
      assert expected_op in spec.module.source
      got = fn(*args)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("blas", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cpu_tiled_sqdist_monoid_lse_and_sinkhorn(blas, dtype):
  """Euclidean log-sum-exp with column bias and matrix-free Sinkhorn use CPU tiled GEMM."""
  rng = np.random.default_rng(303)
  x = rng.standard_normal((137, 16)).astype(dtype)
  y = rng.standard_normal((149, 16)).astype(dtype)
  g = rng.standard_normal((149,)).astype(dtype)

  @par.jit
  def sqdist_lse_bias(xa, ya, ga):
    d2 = np.sum((xa[:, None, :] - ya[None, :, :]) ** dtype(2.0), axis=-1)
    s = d2 * dtype(-0.5) + ga[None, :]
    mx = np.max(s, axis=1)
    return mx + np.log(np.sum(np.exp(s - mx[:, None]), axis=1))

  d2_ref = np.sum((x.astype(np.float64)[:, None, :] - y.astype(np.float64)[None, :, :]) ** 2, axis=-1)
  s_ref = d2_ref * (-0.5) + g.astype(np.float64)[None, :]
  m_ref = np.max(s_ref, axis=1)
  ref = (m_ref + np.log(np.sum(np.exp(s_ref - m_ref[:, None]), axis=1))).astype(dtype)
  tol = 1e-4 if dtype == np.float32 else 1e-10

  expected_op = "parakeet_gemm_acc(" if blas else "parakeet_micro_gemm_acc("
  with par.options(backend="multicore", blas=blas, verify=True):
    spec = sqdist_lse_bias.specialize(x, y, g)
    assert expected_op in spec.module.source
    got = sqdist_lse_bias(x, y, g)
  np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)

  if dtype == np.float32:
    with par.options(backend="c", fusion=False, tiling=False, blas=False):
      ref_f, ref_g = sinkhorn_log_numpy(x, y, 0.5, 6)
    with par.options(backend="multicore", blas=blas, verify=True):
      sp_sk = sinkhorn_log_numpy.specialize(x, y, 0.5, 6)
      assert expected_op in sp_sk.module.source
      got_f, got_g = sinkhorn_log_numpy(x, y, 0.5, 6)
    np.testing.assert_allclose(got_f, ref_f, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(got_g, ref_g, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("blas", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cpu_tiled_pairwise_fold_sqdist_and_dot_gemm(blas, dtype):
  """Direct distances and tiled dot and post-op folds preserve the nearest index."""
  rng = np.random.default_rng(404)
  q = rng.standard_normal((75, 24)).astype(dtype)
  r = rng.standard_normal((195, 24)).astype(dtype)
  expected_nn = np.argmin(
    np.sum((q.astype(np.float64)[:, None, :] - r.astype(np.float64)[None, :, :]) ** 2, axis=-1), axis=1
  )

  @par.jit
  def max_inner_product(qa, ra):
    return np.argmax(np.sum(qa[:, None, :] * ra[None, :, :], axis=-1), axis=1)

  @par.jit
  def min_l2_with_post_bias(qa, ra, pen):
    d2 = np.sum((qa[:, None, :] - ra[None, :, :]) ** dtype(2.0), axis=-1)
    return np.argmin(np.sqrt(d2 + dtype(1e-6)) + pen[None, :], axis=1)

  pen = rng.standard_normal((195,)).astype(dtype) * dtype(0.25)
  expected_mip = np.argmax(q.astype(np.float64) @ r.astype(np.float64).T, axis=1)
  d2_64 = np.sum((q.astype(np.float64)[:, None, :] - r.astype(np.float64)[None, :, :]) ** 2, axis=-1)
  expected_post = np.argmin(np.sqrt(d2_64 + 1e-6) + pen.astype(np.float64)[None, :], axis=1)

  expected_op = "@gemm_acc(" if blas and cpu_blas.available() else "@micro_gemm_acc("
  with par.options(backend="multicore", blas=blas, verify=True):
    for fn in (nearest_numpy, nearest_comp, nearest_par):
      sp = fn.specialize(q, r)
      code = str(sp.ir)
      assert "@gemm_acc(" not in code and "@micro_gemm_acc(" not in code
      np.testing.assert_array_equal(fn(q, r), expected_nn)
    sp_mip = max_inner_product.specialize(q, r)
    assert expected_op in str(sp_mip.ir)
    np.testing.assert_array_equal(max_inner_product(q, r), expected_mip)
    sp_post = min_l2_with_post_bias.specialize(q, r, pen)
    assert expected_op in str(sp_post.ir)
    np.testing.assert_array_equal(min_l2_with_post_bias(q, r, pen), expected_post)


@pytest.mark.parametrize("blas", [True, False])
def test_custom_winner_fold_across_query_and_reference_tails(blas):
  # A full query strip plus a tail. Ties cross a reference tile boundary.
  rng = np.random.default_rng(812)
  queries = rng.normal(size=(35, 32)).astype(np.float32)
  references = rng.normal(size=(259, 32)).astype(np.float32)
  references[127] = references[128] = queries[16]
  references[258] = queries[-1]
  with par.options(backend="multicore", num_threads=2, blas=blas, verify=True):
    for q in (queries, queries[::-1]):
      distances = np.square(q[:, None, :] - references[None, :, :]).sum(axis=2)
      np.testing.assert_array_equal(nearest_par(q, references), np.argmin(distances, axis=1))
    references[130, 0] = references[256, 1] = np.nan
    np.testing.assert_array_equal(nearest_par(queries, references), np.full(len(queries), 130))


@pytest.mark.parametrize("blas", [True, False])
def test_cpu_distance_strategy_across_cached_widths(blas):
  """An initially narrow specialization must leave wide BLAS available."""
  rng = np.random.default_rng(405)

  @par.jit
  def nearest(q, r):
    return np.argmin(np.sum((q[:, None, :] - r[None, :, :]) ** 2, axis=-1), axis=1)

  wide = None
  use_blas = blas and cpu_blas.available()
  with par.options(backend="multicore", blas=blas, verify=True):
    for width in (32, 128, 256, 512, 32):
      q = rng.standard_normal((35, width), dtype=np.float32)
      r = rng.standard_normal((73, width), dtype=np.float32)
      spec = nearest.specialize(q, r)
      code = str(spec.ir)
      assert "@micro_gemm_acc(" not in code
      if use_blas and width >= 128:
        # These widths share a shape bucket across both sides of the crossover.
        assert "@gemm_acc(" in code and " < 256)" in code
        if wide is None:
          wide = spec
        assert spec is wide
      elif wide is None:
        assert "@gemm_acc(" not in code
      expected = np.argmin(np.sum((q[:, None, :] - r[None, :, :]) ** 2, axis=-1), axis=1)
      np.testing.assert_array_equal(nearest(q, r), expected)


@pytest.mark.parametrize("blas", [True, False])
def test_sqdist_exact_refinement_cancellation_overflow_zeros_nans_and_neg_strides(blas):
  """Adversarial numerical & layout soundness: shifted clusters (cancellation), self-kernel
  exact zeros, huge norms (overflowing ||x||^2), all-zero rows, NaNs, and negative strides."""
  rng = np.random.default_rng(505)

  # 1. Catastrophic-cancellation regime: huge common offset 1e5 with 1e-2 separation in float32
  q_shift = (np.float32(1e5) + rng.standard_normal((40, 16)).astype(np.float32) * np.float32(1e-2)).astype(np.float32)
  r_shift = (np.float32(1e5) + rng.standard_normal((90, 16)).astype(np.float32) * np.float32(1e-2)).astype(np.float32)
  v_shift = rng.standard_normal((90, 8)).astype(np.float32)

  # 2. Exact self-kernel with ties and all-zero rows
  q_self = rng.standard_normal((36, 12)).astype(np.float32)
  q_self[5] = 0.0
  q_self[17] = q_self[3]  # exact tie

  # 3. Overflowing squared norm (1e25^2 = inf in f32) where (x - y)^2 is finite 0.0
  q_huge = np.full((8, 8), np.float32(1e25), dtype=np.float32)
  r_huge = np.full((12, 8), np.float32(1e25), dtype=np.float32)
  r_huge[4] = np.float32(1e25) * np.float32(1.0001)
  v_huge = np.arange(12 * 4, dtype=np.float32).reshape(12, 4)

  # 4. NaN propagation
  r_nan = r_shift.copy()
  r_nan[13, 3] = np.nan

  @par.jit
  def sqdist_lse(xa, ya):
    d2 = np.sum((xa[:, None, :] - ya[None, :, :]) ** np.float32(2.0), axis=-1)
    s = d2 * np.float32(-1.0)
    mx = np.max(s, axis=1)
    return mx + np.log(np.sum(np.exp(s - mx[:, None]), axis=1))

  with par.options(backend="multicore", blas=blas, verify=True):
    # Shifted cancellation: exact match on nearest_numpy, rbf_regression_numpy, sqdist_lse
    d2_ref = np.sum((q_shift[:, None, :] - r_shift[None, :, :]) ** 2, axis=-1)
    np.testing.assert_array_equal(nearest_numpy(q_shift, r_shift), np.argmin(d2_ref, axis=1))
    s_ref = d2_ref.astype(np.float64) * (-1.0)
    e_ref = np.exp(s_ref - s_ref.max(axis=1, keepdims=True))
    rbf_ref = ((e_ref / e_ref.sum(axis=1, keepdims=True)) @ v_shift.astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(
      rbf_regression_numpy(q_shift, r_shift, v_shift, np.float32(-1.0)), rbf_ref, rtol=1e-4, atol=1e-4
    )
    lse_ref = (s_ref.max(axis=1) + np.log(e_ref.sum(axis=1))).astype(np.float32)
    np.testing.assert_allclose(sqdist_lse(q_shift, r_shift), lse_ref, rtol=1e-4, atol=1e-4)

    # Self-kernel ties + zero rows
    d2_self = np.sum((q_self[:, None, :] - q_self[None, :, :]) ** 2, axis=-1)
    np.testing.assert_array_equal(nearest_numpy(q_self, q_self), np.argmin(d2_self, axis=1))
    assert nearest_numpy(q_self, q_self)[17] == 3  # strict left-to-right tie-break

    # Overflowing ||x||^2: exact (1e25 - 1e25)^2 = 0.0 -> finite output (no NaN from inf - inf!)
    out_huge = rbf_regression_numpy(q_huge, r_huge, v_huge, np.float32(-1.0))
    assert np.all(np.isfinite(out_huge))
    assert nearest_numpy(q_huge, r_huge)[0] == 0

    # NaN propagation matches NumPy argmin (first NaN index wins)
    np.testing.assert_array_equal(nearest_numpy(q_shift, r_nan), np.full(len(q_shift), 13, dtype=np.int64))
    assert np.all(np.isnan(sqdist_lse(q_shift, r_nan)))

    # Negative-stride reversed views fall back cleanly with exact parity
    r_rev = r_shift[::-1]
    v_rev = v_shift[::-1]
    d2_rev = np.sum((q_shift[:, None, :] - r_rev[None, :, :]) ** 2, axis=-1)
    s_rev = d2_rev.astype(np.float64) * (-1.0)
    e_rev = np.exp(s_rev - s_rev.max(axis=1, keepdims=True))
    rbf_rev_ref = ((e_rev / e_rev.sum(axis=1, keepdims=True)) @ v_rev.astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(
      rbf_regression_numpy(q_shift, r_rev, v_rev, np.float32(-1.0)), rbf_rev_ref, rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
      sqdist_lse(q_shift, r_rev),
      (s_rev.max(axis=1) + np.log(e_rev.sum(axis=1))).astype(np.float32),
      rtol=1e-4,
      atol=1e-4,
    )
    np.testing.assert_array_equal(nearest_numpy(q_shift, r_rev), np.argmin(d2_rev, axis=1))


def test_sqdist_flash_monoid_and_lse_autodiff_parity():
  """AD backward through CPU tiled sqdist flash_monoid and monoid_lse matches untiled reference."""
  rng = np.random.default_rng(606)
  xq = (rng.standard_normal((24, 10)) * 0.5).astype(np.float32)
  xt = (rng.standard_normal((32, 10)) * 0.5).astype(np.float32)
  yt = (rng.standard_normal((32, 6)) * 0.5).astype(np.float32)

  def rbf_loss(q_, k_, v_):
    d2 = np.sum((q_[:, None, :] - k_[None, :, :]) ** np.float32(2.0), axis=-1)
    s = d2 * np.float32(-0.5)
    e = np.exp(s - np.max(s, axis=-1, keepdims=True))
    out = (e / np.sum(e, axis=-1, keepdims=True)) @ v_
    return np.sum(out * out)

  vg = par.value_and_grad(rbf_loss, argnum=(0, 1, 2))
  with par.options(backend="c", fusion=False, tiling=False, blas=False):
    ref_l, ref_g = vg(xq, xt, yt)
  for blas in (True, False):
    with par.options(backend="multicore", blas=blas, verify=True):
      got_l, got_g = vg(xq, xt, yt)
    np.testing.assert_allclose(got_l, ref_l, rtol=1e-4, atol=1e-4)
    for g, r in zip(got_g, ref_g, strict=True):
      np.testing.assert_allclose(g, r, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("blas", [True, False])
def test_direct_pairwise_strips_account_for_worker_count(blas):
  from examples.bio_gallery import tanimoto_nearest_hit
  from parakeet.syntax import ir

  rng = np.random.default_rng(617)
  queries, refs = (rng.integers(0, 1 << 63, size=(n, 4), dtype=np.uint64) for n in (257, 133))
  intersection = np.bitwise_count(queries[:, None] & refs).sum(axis=2)
  union = np.bitwise_count(queries[:, None] | refs).sum(axis=2)
  expected = np.argmax(intersection / union, axis=1)
  with par.options(backend="multicore", num_threads=2, blas=blas, verify=True):
    # A float32 score over uint64 inputs retains the smaller fixed tile.
    wide = tanimoto_nearest_hit.specialize(queries, refs)
    assert "parakeet_num_threads(rt)" not in wide.module.source
    np.testing.assert_array_equal(tanimoto_nearest_hit(queries, refs), expected)
    q, r = (x.astype(np.float32) / np.float32(2**63) for x in (queries, refs))
    nearest = np.argmin(np.square(q[:, None] - r).sum(axis=2), axis=1)
    spec = nearest_par.specialize(q, r)
    # The strip size must stay a runtime choice even with a cached plan.
    strips = [
      s.value
      for s in spec.function.body
      if isinstance(s, ir.Assign)
      and isinstance(s.value, ir.Prim)
      and s.value.op == "select"
      and any(isinstance(e, ir.RtCall) and e.name == "num_threads" for e in ir.walk_expr(s.value))
    ]
    assert any(tuple(getattr(x, "value", None) for x in strip.args[1:]) == (8, 16) for strip in strips)
    for n in (1, 127, 128, 129, 256, 257):
      np.testing.assert_array_equal(nearest_par(q[:n], r), nearest[:n])
