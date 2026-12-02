"""Tests for VRAM footprint estimation & out-of-core chunked streaming (#214)."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par


def test_estimate_memory_footprint_flash_vs_materialized():
  rng = np.random.default_rng(0)
  n, d = 512, 32
  Q = rng.normal(size=(n, d)).astype(np.float32)
  K = rng.normal(size=(n, d)).astype(np.float32)
  V = rng.normal(size=(n, d)).astype(np.float32)

  # Online FlashAttention eliminates the O(N^2) score matrix
  @par.jit
  def flash_attn(q, k, v):
    s = (q @ k.T) / np.float32(np.sqrt(d))
    m = np.max(s, axis=-1, keepdims=True)
    e = np.exp(s - m)
    return (e / np.sum(e, axis=-1, keepdims=True)) @ v

  # Unfused N x N materialization returns the full score matrix
  @par.jit
  def gram_matrix(x):
    return x @ x.T

  with par.options(blas=False):
    rep_flash = par.estimate_memory_footprint(flash_attn, Q, K, V)
  rep_gram = par.estimate_memory_footprint(gram_matrix, Q)
  assert rep_flash.peak_temp_bytes < n * n * 4
  assert rep_gram.peak_temp_bytes >= n * n * 4
  assert "FootprintReport(" in rep_flash.format()


def test_vram_budget_streams_pointwise_maps_reductions_and_scans():
  rng = np.random.default_rng(1)
  N, D = 4096, 32
  X = rng.normal(size=(N, D)).astype(np.float32)  # 512 KiB
  W = rng.normal(size=(D, 16)).astype(np.float32)  # 2 KiB
  v = rng.normal(size=(16384,)).astype(np.float32)  # 64 KiB

  @par.jit
  def affine_relu(x, w):
    return np.maximum(x @ w, np.float32(0.0))

  @par.jit
  def sum_sq(x):
    return np.sum(x * x)

  @par.jit
  def lse_axis0(x):
    return par.reduce(np.logaddexp, x, axis=0)

  @par.jit
  def prefix_sum(a):
    return np.cumsum(a)

  ref_map = np.maximum(X @ W, np.float32(0.0))
  ref_sum = np.sum(X * X)
  ref_lse = np.logaddexp.reduce(X, axis=0)
  ref_scan = np.cumsum(v)

  # Set a tight budget (~128 KiB for 512 KiB X, ~24 KiB for 64 KiB v) to force chunked streaming
  with par.options(vram_budget_bytes=128 * 1024):
    got_map = affine_relu(X, W)
    got_sum = sum_sq(X)
    got_lse = lse_axis0(X)

  with par.options(vram_budget_bytes=24 * 1024):
    got_scan = prefix_sum(v)

  np.testing.assert_allclose(got_map, ref_map, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_sum, ref_sum, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_lse, ref_lse, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_scan, ref_scan, rtol=1e-4, atol=1e-4)


def test_vram_budget_unstreamable_raises_diagnostic_memory_error():
  rng = np.random.default_rng(2)
  X = rng.normal(size=(256, 32)).astype(np.float32)

  @par.jit
  def gram(x):
    return x @ x.T  # 256x256x4 = 256 KiB intermediate, non-pointwise along axis 0!

  with par.options(vram_budget_bytes=64 * 1024):
    with pytest.raises(MemoryError, match=r"vram_budget_bytes=.*Largest live buffers"):
      gram(X)


def test_vram_budget_rejects_extent_dependent_map_and_streams_tuple_maps():
  x = np.arange(128, dtype=np.int64)  # 1024 bytes

  @par.jit
  def add_len(a):
    return a + a.shape[0]

  @par.jit
  def add_coord(a):
    return a + np.arange(a.shape[0], dtype=np.int64)

  @par.jit
  def tuple_map(a):
    return a + 1, a + 2

  # Must NOT silently observe chunk length instead of full 128
  with par.options(vram_budget_bytes=256):
    with pytest.raises(MemoryError, match=r"full leading extent or global row index"):
      add_len(x)
    with pytest.raises(MemoryError, match=r"full leading extent or global row index"):
      add_coord(x)

  # Maps returning tuples must reassemble each array leaf separately along axis 0
  with par.options(vram_budget_bytes=512):
    got_a, got_b = tuple_map(x)
  np.testing.assert_array_equal(got_a, x + 1)
  np.testing.assert_array_equal(got_b, x + 2)
