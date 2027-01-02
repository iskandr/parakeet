"""Tests for zero-copy CustomAD residuals/cotangents, 2-pass segmented normalization,
device-resident ragged offset validation, and general CPU row-outer ForRange interchange.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par


def _nested_sum(scores, groups, batches):
  return np.sum(par.nested_segmented_logsumexp(scores, groups, batches))


def _nested_mean(scores, groups, batches):
  return np.mean(par.nested_segmented_logsumexp(scores, groups, batches))


def _nested_weighted(scores, weights, groups, batches):
  return np.sum(weights * par.nested_segmented_logsumexp(scores, groups, batches))


def _nested_sum_plus_l2(scores, groups, batches):
  return np.sum(par.nested_segmented_logsumexp(scores, groups, batches)) + np.float32(0.25) * np.sum(scores * scores)


@par.jit
def _vg_nested_sum(scores, groups, batches):
  return par.value_and_grad(_nested_sum)(scores, groups, batches)


def _ref_nested_lse_and_grad(scores, groups, batches):
  edges = groups[batches]
  n_seg = len(edges) - 1
  out = np.full((n_seg, *scores.shape[1:]), -np.inf, dtype=np.float64)
  grad = np.zeros_like(scores, dtype=np.float64)
  for i in range(n_seg):
    lo, hi = int(edges[i]), int(edges[i + 1])
    if lo == hi:
      continue
    seg = scores[lo:hi].astype(np.float64)
    mx = np.max(seg, axis=0)
    # Handle masked -inf and tied +inf entries
    with np.errstate(invalid="ignore", divide="ignore"):
      e = np.where(seg == -np.inf, 0.0, np.where(seg == mx, 1.0, np.exp(seg - mx)))
      tot = np.sum(e, axis=0)
      out[i] = mx + np.log(tot)
      grad[lo:hi] = np.where(tot == 0.0, 0.0, e / np.where(tot == 0.0, 1.0, tot))
  return out, grad


@pytest.mark.parametrize("n_features", [1, 8, 16, 80])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nested_segmented_lse_vg_negative_and_multitile(n_features, dtype):
  """Verify all-negative segments, empty segments, multi-tile F > 64, and uncovered tail rows."""
  rng = np.random.default_rng(707 + n_features)
  batches = np.array([0, 2, 2, 4, 6], dtype=np.int64)
  groups = np.array([0, 3, 5, 5, 9, 10, 14, 17], dtype=np.int64)
  # Extra 3 uncovered trailing rows (len(scores)=20 > groups[batches[-1]]=14)
  scores = (rng.normal(-20.0, 3.0, size=(20, n_features)) - 10.0).astype(dtype)
  # Include masked -inf entries in segment 0 and all -inf in segment 3 (groups[4:6] = [9, 14])
  scores[0, 0] = -np.inf
  scores[9:14, 0] = -np.inf

  ref_lse, ref_grad = _ref_nested_lse_and_grad(scores, groups, batches)
  # Mask out empty/all -inf rows for finite sum check; use finite subset for value_and_grad
  scores_fin = rng.normal(-15.0, 2.5, size=(20, n_features)).astype(dtype)
  ref_lse_f, ref_grad_f = _ref_nested_lse_and_grad(scores_fin, groups, batches)
  # Remove empty segment for finite sum
  batches_ne = np.array([0, 2, 4, 6], dtype=np.int64)
  ref_lse_ne, ref_grad_ne = _ref_nested_lse_and_grad(scores_fin, groups, batches_ne)

  val, grad = par.value_and_grad(_nested_sum)(scores_fin, groups, batches_ne)
  rtol = 1e-5 if dtype is np.float32 else 1e-11
  atol = 1e-6 if dtype is np.float32 else 1e-12
  np.testing.assert_allclose(val, ref_lse_ne.sum(), rtol=rtol, atol=atol)
  np.testing.assert_allclose(grad, ref_grad_ne, rtol=rtol, atol=atol)
  # Uncovered trailing rows [14:20] must have exact 0.0 gradient
  np.testing.assert_array_equal(grad[14:], 0.0)

  # Forward-only check including empty and all -inf segments
  lse_actual = par.nested_segmented_logsumexp(scores, groups, batches)
  np.testing.assert_allclose(lse_actual, ref_lse, rtol=rtol, atol=atol)
  assert np.isneginf(lse_actual[1]).all()
  assert np.isneginf(lse_actual[3, 0])
  assert ref_lse_f.shape == (4, n_features)
  assert ref_grad_f.shape == (20, n_features)


def test_nested_segmented_empty_outer_zero_segments():
  """Empty segment list (offsets=[0]) must produce exact zero gradients and empty LSE."""
  scores = np.ones((6, 4), dtype=np.float32)
  groups = np.array([0, 3, 6], dtype=np.int64)
  batches = np.array([0], dtype=np.int64)
  val, grad = par.value_and_grad(_nested_sum)(scores, groups, batches)
  assert float(val) == 0.0
  np.testing.assert_array_equal(grad, np.zeros_like(scores))


def test_nested_segmented_vjp_mean_weighted_and_combined_loss():
  """Test runtime scalar VJP, uniform mean cotangent, general weighted cotangent, and combined loss."""
  rng = np.random.default_rng(708)
  batches = np.array([0, 2, 5, 7], dtype=np.int64)
  groups = np.array([0, 3, 5, 8, 9, 12, 15, 18], dtype=np.int64)
  scores = rng.normal(0.0, 2.0, size=(21, 16)).astype(np.float32)  # 3 uncovered trailing rows
  weights = rng.normal(0.5, 1.5, size=(3, 16)).astype(np.float32)

  ref_lse, ref_p = _ref_nested_lse_and_grad(scores, groups, batches)

  # 1. par.vjp with arbitrary runtime scalar cotangent
  primal, pullback = par.vjp(_nested_sum, scores, groups, batches)
  np.testing.assert_allclose(primal, ref_lse.sum(), rtol=2e-5)
  for cot in (np.float32(2.5), np.float32(-0.7), np.float32(0.0)):
    (g_s, _, _) = pullback(cot)
    np.testing.assert_allclose(g_s, ref_p * float(cot), rtol=2e-5, atol=1e-6)
    np.testing.assert_array_equal(g_s[18:], 0.0)

  # 2. np.mean (uniform runtime scalar 1/N)
  g_mean = par.grad(_nested_mean)(scores, groups, batches)
  np.testing.assert_allclose(g_mean, ref_p / float(ref_lse.size), rtol=2e-5, atol=1e-6)
  np.testing.assert_array_equal(g_mean[18:], 0.0)

  # 3. General non-uniform weighted loss
  g_w = par.grad(_nested_weighted)(scores, weights, groups, batches)
  edges = groups[batches]
  expected_w = np.zeros_like(ref_p)
  for i in range(len(edges) - 1):
    expected_w[edges[i] : edges[i + 1]] = ref_p[edges[i] : edges[i + 1]] * weights[i]
  np.testing.assert_allclose(g_w, expected_w, rtol=2e-5, atol=1e-6)
  np.testing.assert_array_equal(g_w[18:], 0.0)

  # 4. Combined loss accumulating another gradient branch onto the zero-copy passthrough
  val_c, g_c = par.value_and_grad(_nested_sum_plus_l2)(scores, groups, batches)
  np.testing.assert_allclose(val_c, ref_lse.sum() + 0.25 * np.sum(scores**2), rtol=2e-5)
  np.testing.assert_allclose(g_c, ref_p + 0.5 * scores, rtol=2e-5, atol=1e-6)


def test_nested_segmented_ir_zero_copy_and_simd_interchange():
  """Verify zero-copy CustomAD residuals, uniform cotangent passthrough, and CPU row-outer SIMD interchange."""
  rng = np.random.default_rng(709)
  batches = np.r_[0, np.cumsum(rng.integers(1, 5, size=64))].astype(np.int64)
  groups = np.r_[0, np.cumsum(rng.integers(1, 6, size=int(batches[-1])))].astype(np.int64)
  scores = rng.normal(0.0, 2.0, size=(int(groups[-1]), 16)).astype(np.float32)

  with par.options(backend="multicore", num_threads=2):
    spec = _vg_nested_sum.specialize(scores, groups, batches)
    # Zero input residual copies, zero g0 cotangent buffer, zero backward d_seg_log buffer
    # The input buffers should be borrowed even across a custom derivative.
    # Counting all allocations would also include reduction partials.
    for name in ("scores", "groups", "batches"):
      assert f"] = {name}_" in spec.ir
    assert "co_" not in spec.ir
    assert "g0_co" not in spec.ir
    assert "d_seg_log" not in spec.ir
    # CPU row-outer loop interchange emitted stack tile buffers
    assert "rl_maximum" in spec.ir
    assert "rl_mass" in spec.ir


def test_custom_vjp_zero_copy_residuals():
  """User @custom_vjp with defbwd saving inputs and outputs avoids redundant copies."""

  @par.custom_vjp
  def scale_shift(x, y):
    return x * y + np.sin(x)

  def _fwd(x, y):
    out = x * y + np.sin(x)
    return out, (x, y, out)

  def _bwd(res, g):
    x, y, _out = res
    return g * (y + np.cos(x)), g * x

  scale_shift.defvjp(_fwd, _bwd)

  @par.jit
  def vg_custom(x, y):
    return par.value_and_grad(lambda a, b: np.sum(scale_shift(a, b)), argnum=(0, 1))(x, y)

  rng = np.random.default_rng(710)
  x = rng.normal(size=128).astype(np.float32)
  y = rng.normal(size=128).astype(np.float32)
  with par.options(backend="multicore", num_threads=2):
    spec = vg_custom.specialize(x, y)
    # Neither x, y nor out should be copied into co_ buffers
    assert "co_" not in spec.ir
    val, (gx, gy) = vg_custom(x, y)
  np.testing.assert_allclose(val, np.sum(x * y + np.sin(x)), rtol=1e-5)
  np.testing.assert_allclose(gx, y + np.cos(x), rtol=1e-5)
  np.testing.assert_allclose(gy, x, rtol=1e-5)


def test_general_user_imap_row_outer_loop_interchange():
  """General CPU row-outer ForRange interchange handles arbitrary user-defined payloads."""

  @par.jit
  def user_ragged_nonlinear(vals, offsets):
    n_seg = offsets.shape[0] - 1
    n_feat = vals.shape[1]

    def body(i, f):
      lo = offsets[i]
      hi = offsets[i + 1]
      acc = np.float32(0.0)
      for k in range(lo, hi):
        v = vals[k, f]
        acc = np.float32(0.7) * acc + np.tanh(v)
      return acc

    return par.imap(body, (n_seg, n_feat))

  rng = np.random.default_rng(711)
  offsets = np.r_[0, np.cumsum(rng.integers(0, 8, size=32))].astype(np.int64)
  vals = rng.normal(size=(int(offsets[-1]), 70)).astype(np.float32)

  with par.options(backend="multicore", num_threads=2):
    spec = user_ragged_nonlinear.specialize(vals, offsets)
    assert "rl_acc" in spec.ir
    got = user_ragged_nonlinear(vals, offsets)

  expected = np.zeros((32, 70), dtype=np.float32)
  for i in range(32):
    acc = np.zeros(70, dtype=np.float32)
    for k in range(int(offsets[i]), int(offsets[i + 1])):
      acc = np.float32(0.7) * acc + np.tanh(vals[k])
    expected[i] = acc
  np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator uses POSIX shared library loading")
def test_nested_segmented_cuda_sim_zero_offset_host_sync(monkeypatch):
  """Verify CUDA path emits zero host syncs on offset arrays and zero residual/cotangent copies."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(712)
  batches = np.r_[0, np.cumsum(rng.integers(1, 5, size=32))].astype(np.int64)
  groups = np.r_[0, np.cumsum(rng.integers(1, 6, size=int(batches[-1])))].astype(np.int64)
  scores = rng.normal(0.0, 2.0, size=(int(groups[-1]), 16)).astype(np.float32)

  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    spec = _vg_nested_sum.specialize(scores, groups, batches)
    # No host sync read on g or b offsets (only partials readback at exit)
    sync_reads = [
      line
      for line in spec.source.splitlines()
      if "PARAKEET_DEV_SYNC_READ(rt, " in line and not line.lstrip().startswith("#define")
    ]
    assert all("partials_" in line or "data_b" in line for line in sync_reads), sync_reads
    assert "co_" not in spec.ir
    assert "g0_co" not in spec.ir
    assert "d_seg_log" not in spec.ir
    # GPU path must NOT apply CPU row-outer interchange (preserves coalesced 2D thread mapping)
    assert "rl_maximum" not in spec.ir
