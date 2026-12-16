"""Tests for 2-bit bitwise-OR monoid 2D mask-tile classification in FlashAttention."""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as par
from parakeet.syntax import ir

pytestmark = pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires a POSIX C++ toolchain")


def _attn_ref(q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray, fill: float = -np.inf) -> np.ndarray:
  scale = np.float32(1.0 / np.sqrt(q.shape[-1]))
  scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
  scores = np.where(mask, scores, np.float32(fill))
  m = np.max(scores, axis=-1, keepdims=True)
  e = np.exp(scores - m)
  p = e / np.sum(e, axis=-1, keepdims=True)
  return np.matmul(p, v)


def _attn_bwd_ref(
  q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray, fill: float = -np.inf
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  q64, k64, v64 = q.astype(np.float64), k.astype(np.float64), v.astype(np.float64)
  scale = 1.0 / np.sqrt(q64.shape[-1])
  scores = np.matmul(q64, np.swapaxes(k64, -1, -2)) * scale
  scores = np.where(mask, scores, float(fill))
  m = np.max(scores, axis=-1, keepdims=True)
  e = np.exp(scores - m)
  p = e / np.sum(e, axis=-1, keepdims=True)
  o = np.matmul(p, v64)
  # Loss = sum(o * o) * 0.5 -> dO = o
  do = o
  dv = np.matmul(np.swapaxes(p, -1, -2), do)
  dp = np.matmul(do, np.swapaxes(v64, -1, -2))
  d_row = np.sum(p * dp, axis=-1, keepdims=True)
  ds = p * (dp - d_row)
  ds = np.where(mask, ds, 0.0) * scale
  dq = np.matmul(ds, k64)
  dk = np.matmul(np.swapaxes(ds, -1, -2), q64)
  return dq.astype(np.float32), dk.astype(np.float32), dv.astype(np.float32)


def _count_mask_cls(fn: ir.Function) -> tuple[int, int]:
  allocs = sum(1 for s in ir.walk_stmts(fn.body) if isinstance(s, ir.Alloc) and s.var.name.startswith("mask_cls"))
  attached = sum(
    1
    for s in ir.walk_stmts(fn.body)
    if isinstance(s, ir.ParLoop) and s.monoidal_tile is not None and "mask_tile_cls_buf" in s.monoidal_tile.aux_exprs
  )
  return allocs, attached


@pytest.mark.parametrize("tensor_cores", [False, True])
@pytest.mark.parametrize("fill", [-np.inf, -1e9])
def test_mask_tile_cls_causal_fwd_bwd_and_non_multiple_32(monkeypatch, tensor_cores, fill):
  """Causal & non-multiple-of-32 shapes attach 2D mask_tile_cls for fwd+bwd with exact parity."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(101)
  b, m, n, d = 2, 73, 73, 32
  q = (rng.standard_normal((b, m, d)) * 0.3).astype(np.float32)
  k = (rng.standard_normal((b, n, d)) * 0.3).astype(np.float32)
  v = (rng.standard_normal((b, n, d)) * 0.3).astype(np.float32)
  mask = np.tril(np.ones((m, n), dtype=bool))
  scale = np.float32(1.0 / np.sqrt(d))
  mfill = np.float32(fill)

  @par.jit
  def loss_grad(q_, k_, v_, mask_):
    def loss_fn(qq, kk, vv):
      scores = np.matmul(qq, np.swapaxes(kk, -1, -2)) * scale
      scores = np.where(mask_, scores, mfill)
      mx = np.max(scores, axis=-1, keepdims=True)
      ex = np.exp(scores - mx)
      out = np.matmul(ex / np.sum(ex, axis=-1, keepdims=True), vv)
      return np.float32(0.5) * np.sum(out * out)

    return par.grad(loss_fn, wrt=(0, 1, 2))(q_, k_, v_)

  with par.options(backend="cuda", device_threshold=1, tensor_cores=tensor_cores, verify=True):
    spec = loss_grad.specialize(q, k, v, mask)
    dq, dk, dv = loss_grad(q, k, v, mask)

  allocs, attached = _count_mask_cls(spec.function)
  assert allocs == 1, f"expected single shared mask_cls for fwd+bwd, got {allocs}"
  assert attached >= 2, f"expected mask_cls attached to fwd and bwd, got {attached}"

  ref_dq, ref_dk, ref_dv = _attn_bwd_ref(q, k, v, mask, fill=fill)
  np.testing.assert_allclose(np.asarray(dq), ref_dq, rtol=1e-3, atol=1e-3)
  np.testing.assert_allclose(np.asarray(dk), ref_dk, rtol=1e-3, atol=1e-3)
  np.testing.assert_allclose(np.asarray(dv), ref_dv, rtol=1e-3, atol=1e-3)


def test_mask_tile_cls_arbitrary_and_runtime_changing_masks(monkeypatch):
  """Works for arbitrary 2D boolean masks (sliding window, block-sparse, prefix-LM, runtime swap)."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(202)
  b, t, d = 2, 96, 32
  q = (rng.standard_normal((b, t, d)) * 0.25).astype(np.float32)
  k = (rng.standard_normal((b, t, d)) * 0.25).astype(np.float32)
  v = (rng.standard_normal((b, t, d)) * 0.25).astype(np.float32)
  scale = np.float32(1.0 / np.sqrt(d))

  @par.jit
  def fwd(q_, k_, v_, mask_):
    scores = np.matmul(q_, np.swapaxes(k_, -1, -2)) * scale
    scores = np.where(mask_, scores, np.float32(-np.inf))
    mx = np.max(scores, axis=-1, keepdims=True)
    ex = np.exp(scores - mx)
    return np.matmul(ex / np.sum(ex, axis=-1, keepdims=True), v_)

  # 1. Sliding window mask
  idx = np.arange(t)
  win_mask = np.abs(idx[:, None] - idx[None, :]) <= 16
  # 2. Block-sparse mask (only tiles (0,2), (1,0), (2,2) active + diagonal fallback)
  blk_mask = np.zeros((t, t), dtype=bool)
  blk_mask[0:32, 64:96] = True
  blk_mask[32:64, 0:32] = True
  blk_mask[64:96, 64:96] = True
  # 3. Prefix-LM mask (bidirectional on first 40 tokens, causal afterwards)
  prefix_mask = (idx[:, None] >= idx[None, :]) | (idx[None, :] < 40)

  with par.options(backend="cuda", device_threshold=1, tensor_cores=False, verify=True):
    spec = fwd.specialize(q, k, v, win_mask)
    allocs, attached = _count_mask_cls(spec.function)
    assert allocs == 1 and attached >= 1
    for m in (win_mask, blk_mask, prefix_mask):
      out = np.asarray(fwd(q, k, v, m))
      ref = _attn_ref(q, k, v, m)
      np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)


def test_mask_tile_cls_mutation_invalidates_cache(monkeypatch):
  """Mutating the mask buffer between two attentions invalidates and recomputes mask_cls."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(303)
  b, t, d = 2, 64, 32
  q = (rng.standard_normal((b, t, d)) * 0.25).astype(np.float32)
  k = (rng.standard_normal((b, t, d)) * 0.25).astype(np.float32)
  v = (rng.standard_normal((b, t, d)) * 0.25).astype(np.float32)
  mask_init = np.tril(np.ones((t, t), dtype=bool))
  scale = np.float32(1.0 / np.sqrt(d))

  @par.jit
  def two_attns_with_mutation(q_, k_, v_, mask_):
    m = mask_.copy()
    s1 = np.where(m, np.matmul(q_, np.swapaxes(k_, -1, -2)) * scale, np.float32(-np.inf))
    e1 = np.exp(s1 - np.max(s1, axis=-1, keepdims=True))
    o1 = np.matmul(e1 / np.sum(e1, axis=-1, keepdims=True), v_)
    # Flip upper-right 32x32 block from all-false to all-true
    m[0:32, 32:64] = True
    s2 = np.where(m, np.matmul(q_, np.swapaxes(k_, -1, -2)) * scale, np.float32(-np.inf))
    e2 = np.exp(s2 - np.max(s2, axis=-1, keepdims=True))
    o2 = np.matmul(e2 / np.sum(e2, axis=-1, keepdims=True), v_)
    return o1, o2

  with par.options(backend="cuda", device_threshold=1, tensor_cores=False, verify=True):
    spec = two_attns_with_mutation.specialize(q, k, v, mask_init)
    o1, o2 = two_attns_with_mutation(q, k, v, mask_init)

  allocs, attached = _count_mask_cls(spec.function)
  assert allocs == 2 and attached >= 2
  m2 = mask_init.copy()
  m2[0:32, 32:64] = True
  np.testing.assert_allclose(np.asarray(o1), _attn_ref(q, k, v, mask_init), rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(np.asarray(o2), _attn_ref(q, k, v, m2), rtol=1e-4, atol=1e-4)


def test_mask_tile_cls_3d_batch_varying_mask_not_shared(monkeypatch):
  """A 3D per-batch mask (B, T, T) must NOT be misclassified as 2D batch-invariant."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(404)
  b, t, d = 2, 64, 32
  q = (rng.standard_normal((b, t, d)) * 0.25).astype(np.float32)
  k = (rng.standard_normal((b, t, d)) * 0.25).astype(np.float32)
  v = (rng.standard_normal((b, t, d)) * 0.25).astype(np.float32)
  mask3d = np.stack([np.tril(np.ones((t, t), dtype=bool)), np.triu(np.ones((t, t), dtype=bool))], axis=0)
  scale = np.float32(1.0 / np.sqrt(d))

  @par.jit
  def fwd3d(q_, k_, v_, mask_):
    scores = np.matmul(q_, np.swapaxes(k_, -1, -2)) * scale
    scores = np.where(mask_, scores, np.float32(-np.inf))
    mx = np.max(scores, axis=-1, keepdims=True)
    ex = np.exp(scores - mx)
    return np.matmul(ex / np.sum(ex, axis=-1, keepdims=True), v_)

  with par.options(backend="cuda", device_threshold=1, tensor_cores=False, verify=True):
    spec = fwd3d.specialize(q, k, v, mask3d)
    out = np.asarray(fwd3d(q, k, v, mask3d))

  allocs, attached = _count_mask_cls(spec.function)
  assert allocs == 0 and attached == 0
  np.testing.assert_allclose(out, _attn_ref(q, k, v, mask3d), rtol=1e-4, atol=1e-4)
