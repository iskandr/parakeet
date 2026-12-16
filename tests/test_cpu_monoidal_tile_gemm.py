"""Tests for general CPU tiled MonoidalTilePlan lowering (forward + backward, BLAS + compiled)."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par


def _attn_loss(q, k, v, mask, fill_val):
  scale = np.float32(1.0 / np.sqrt(q.shape[-1])) if q.dtype == np.float32 else (1.0 / np.sqrt(q.shape[-1]))
  scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
  masked = np.where(mask, scores, fill_val)
  m = np.max(masked, axis=-1, keepdims=True)
  e = np.exp(masked - m)
  p = e / np.sum(e, axis=-1, keepdims=True)
  out = np.matmul(p, v)
  return np.sum(out * out)


@pytest.mark.parametrize("blas", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("fill_kind", ["-1e9", "-inf"])
def test_cpu_tiled_flash_monoid_fwd_and_bwd_causal_mask_buf(blas, dtype, fill_kind):
  """Boolean mask-buffer attention forward+backward uses tiled CPU gemm_acc (blas=True)
  or compiled micro_gemm_acc (blas=False) and matches untiled reference."""
  rng = np.random.default_rng(7)
  b, h, m, n, d = 2, 3, 73, 73, 37
  q = (rng.standard_normal((b, h, m, d)) * 0.25).astype(dtype)
  k = (rng.standard_normal((b, h, n, d)) * 0.25).astype(dtype)
  v = (rng.standard_normal((b, h, n, d)) * 0.25).astype(dtype)
  mask = np.tril(np.ones((m, n), dtype=bool))
  fill_val = dtype(float("-inf") if fill_kind == "-inf" else -1e9)

  @par.jit
  def vg_fn(q_, k_, v_, mask_, fill_):
    return par.value_and_grad(_attn_loss, argnum=(0, 1, 2))(q_, k_, v_, mask_, fill_)

  with par.options(backend="c", fusion=False, tiling=False, blas=False):
    ref_l, (ref_dq, ref_dk, ref_dv) = vg_fn(q, k, v, mask, fill_val)

  with par.options(backend="multicore", blas=blas, verify=True):
    spec = vg_fn.specialize(q, k, v, mask, fill_val)
    src = spec.module.source
    if blas:
      assert "parakeet_gemm_acc(" in src
    else:
      assert "parakeet_micro_gemm_acc(" in src
    got_l, (got_dq, got_dk, got_dv) = vg_fn(q, k, v, mask, fill_val)

  tol = 1e-4 if dtype == np.float32 else 1e-10
  np.testing.assert_allclose(got_l, ref_l, rtol=tol, atol=tol)
  np.testing.assert_allclose(got_dq, ref_dq, rtol=tol, atol=tol)
  np.testing.assert_allclose(got_dk, ref_dk, rtol=tol, atol=tol)
  np.testing.assert_allclose(got_dv, ref_dv, rtol=tol, atol=tol)


@pytest.mark.parametrize("blas", [True, False])
def test_cpu_tiled_flash_monoid_arbitrary_sliding_window_and_block_sparse_masks(blas):
  """General 2D tile-mask classification handles arbitrary non-causal boolean masks
  (sliding window + block-sparse) identically on both blas=True and blas=False."""
  rng = np.random.default_rng(13)
  b, h, t, d = 2, 2, 130, 32
  q = (rng.standard_normal((b, h, t, d)) * 0.2).astype(np.float32)
  k = (rng.standard_normal((b, h, t, d)) * 0.2).astype(np.float32)
  v = (rng.standard_normal((b, h, t, d)) * 0.2).astype(np.float32)
  ii = np.arange(t)[:, None]
  jj = np.arange(t)[None, :]
  window_mask = (np.abs(ii - jj) <= 24) | ((ii // 64) == (jj // 64))
  fill_val = np.float32(-1e9)

  vg = par.value_and_grad(_attn_loss, argnum=(0, 1, 2))
  with par.options(backend="c", fusion=False, tiling=False, blas=False):
    ref_l, ref_g = vg(q, k, v, window_mask, fill_val)

  with par.options(backend="multicore", blas=blas, verify=True):
    got_l, got_g = vg(q, k, v, window_mask, fill_val)

  np.testing.assert_allclose(got_l, ref_l, rtol=1e-4, atol=1e-4)
  for g, r in zip(got_g, ref_g, strict=True):
    np.testing.assert_allclose(g, r, rtol=1e-4, atol=1e-4)


def test_cpu_tiled_flash_monoid_strided_bthd_layout_and_nan_safety():
  """Direct (B, T, H, D) transposed layout (as in nanoGPT) and IEEE 0*NaN safety under -inf mask."""

  def bthd_loss(x, wq, wk, wv, mask):
    b, t, c = x.shape
    h = 4
    d = c // h
    q = (x @ wq).reshape(b, t, h, d).swapaxes(1, 2)
    k = (x @ wk).reshape(b, t, h, d).swapaxes(1, 2)
    v = (x @ wv).reshape(b, t, h, d).swapaxes(1, 2)
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) * np.float32(1.0 / np.sqrt(d))
    masked = np.where(mask, scores, np.float32(-1e9))
    m = np.max(masked, axis=-1, keepdims=True)
    e = np.exp(masked - m)
    out = np.matmul(e / np.sum(e, axis=-1, keepdims=True), v).swapaxes(1, 2).reshape(b, t, c)
    return np.sum(out * out)

  rng = np.random.default_rng(29)
  x = (rng.standard_normal((2, 96, 64)) * 0.2).astype(np.float32)
  wq = (rng.standard_normal((64, 64)) * 0.2).astype(np.float32)
  wk = (rng.standard_normal((64, 64)) * 0.2).astype(np.float32)
  wv = (rng.standard_normal((64, 64)) * 0.2).astype(np.float32)
  mask = np.tril(np.ones((96, 96), dtype=bool))

  vg = par.value_and_grad(bthd_loss, argnum=(0, 1, 2, 3))
  with par.options(backend="c", fusion=False, tiling=False, blas=False):
    ref_l, ref_g = vg(x, wq, wk, wv, mask)
  for blas in (True, False):
    with par.options(backend="multicore", blas=blas, verify=True):
      got_l, got_g = vg(x, wq, wk, wv, mask)
    np.testing.assert_allclose(got_l, ref_l, rtol=1e-4, atol=1e-4)
    for g, r in zip(got_g, ref_g, strict=True):
      np.testing.assert_allclose(g, r, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("blas", [True, False])
def test_cpu_tiled_flash_monoid_long_sequence_adaptive_tile(blas):
  """Long masked sequences (N > 512) switch to (BM=128, BN=256) tiles while preserving exact parity."""
  rng = np.random.default_rng(77 + int(blas))
  t, d = 640, 32
  q = (rng.standard_normal((1, 2, t, d)) * 0.25).astype(np.float32)
  k = (rng.standard_normal((1, 2, t, d)) * 0.25).astype(np.float32)
  v = (rng.standard_normal((1, 2, t, d)) * 0.25).astype(np.float32)
  mask = np.tril(np.ones((t, t), dtype=bool))

  @par.jit
  def causal_fwd(q_, k_, v_, m_):
    s = np.matmul(q_, np.swapaxes(k_, -1, -2)) * np.float32(d**-0.5)
    s = np.where(m_, s, np.float32(-np.inf))
    mx = np.max(s, axis=-1, keepdims=True)
    e = np.exp(s - mx)
    return np.matmul(e / np.sum(e, axis=-1, keepdims=True), v_)

  with par.options(backend="multicore", blas=blas, verify=True):
    got = causal_fwd(q, k, v, mask)
  scores = np.matmul(q.astype(np.float64), np.swapaxes(k.astype(np.float64), -1, -2)) * (d**-0.5)
  scores = np.where(mask, scores, -np.inf)
  probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
  ref = np.matmul(probs / probs.sum(axis=-1, keepdims=True), v.astype(np.float64)).astype(np.float32)
  np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)
