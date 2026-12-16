"""Tests for linear-time consumer-indexed inlining in pre_ad_simplify_ssa."""

from __future__ import annotations

import numpy as np

import parakeet as par
import parakeet.ssa.autodiff as ad


def test_pre_ad_simplify_scales_linearly_with_depth(monkeypatch):
  """Pass 2 of pre_ad_simplify_ssa should scale linearly with statement count, not quadratically."""

  def _count_walks(depth: int) -> int:
    orig_walk = ad.walk_ssa_stmts
    calls = 0

    def counting_walk(stmts):
      nonlocal calls
      calls += len(stmts)
      return orig_walk(stmts)

    monkeypatch.setattr(ad, "walk_ssa_stmts", counting_walk)

    def fn(x):
      y = x
      for _ in range(depth):
        y = np.tanh(y + np.float32(0.1))
        y = y * np.float32(0.99) + x
      return np.sum(y)

    vg = par.value_and_grad(fn)

    @par.jit
    def step(a):
      return vg(a)

    x = np.ones((4, 8), dtype=np.float32)
    with par.options(backend="c", verify=False):
      step.specialize(x)
    return calls

  walks_small = _count_walks(6)
  walks_large = _count_walks(24)
  # 4x deeper chain should do far less than 16x (quadratic) statement walks.
  assert walks_large < walks_small * 7, f"expected linear scaling: depth=6 -> {walks_small}, depth=24 -> {walks_large}"


def test_pre_ad_simplify_multi_use_and_online_lse_grad_matches_fd():
  """Consumer-indexed Pass 2 preserves multi-use arithmetic maps and fused attention softmax gradients."""

  def fn(params):
    q, k, v, b = params
    scores = (q @ k.T) * np.float32(0.5)
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=-1, keepdims=True)
    out = probs @ v
    # Multi-use intermediate (both residual and squared branch)
    h = np.tanh(out + b)
    return np.sum(h * h + h)

  rng = np.random.default_rng(42)
  q = rng.normal(0.0, 0.3, (6, 4)).astype(np.float32)
  k = rng.normal(0.0, 0.3, (6, 4)).astype(np.float32)
  v = rng.normal(0.0, 0.3, (6, 4)).astype(np.float32)
  b = rng.normal(0.0, 0.1, (4,)).astype(np.float32)

  vg = par.value_and_grad(fn)

  @par.jit
  def step(params):
    return vg(params)

  with par.options(backend="c"):
    loss, (dq, dk, dv, db) = step((q, k, v, b))

  eps = np.float32(1e-3)
  for arr, grad in ((q, dq), (k, dk), (v, dv), (b, db)):
    fd = np.zeros_like(arr)
    for idx in np.ndindex(arr.shape):
      p = arr.copy()
      m = arr.copy()
      p[idx] += eps
      m[idx] -= eps
      args_p = tuple(p if a is arr else a for a in (q, k, v, b))
      args_m = tuple(m if a is arr else a for a in (q, k, v, b))
      fd[idx] = (fn(args_p) - fn(args_m)) / (2.0 * eps)
    np.testing.assert_allclose(grad, fd, rtol=5e-3, atol=5e-3)
  assert np.isfinite(float(loss))
