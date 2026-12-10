"""Tests for SMEM-privatized row-indexed 2D CUDA atomic scatter kernels."""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as par


def _cuda_sim_available() -> bool:
  return os.name == "posix"


def test_cuda_row_scatter_embedding_bwd_smem_and_large_fallback(monkeypatch):
  """Embedding gather backward triggers SMEM-privatized row-scatter for both small V<=256
  (SMEM path) and large V>256 (coalesced global fallback), matching CPU."""
  if not _cuda_sim_available():
    pytest.skip("CUDA simulator requires POSIX")
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  def emb_loss(w, idx, scale):
    return np.sum(w[idx] * scale)

  @par.jit
  def grad_emb(w, idx, scale):
    return par.grad(emb_loss, wrt=0)(w, idx, scale)

  rng = np.random.default_rng(7)
  for vocab, n_rows, cols in ((65, 512, 64), (320, 256, 48)):
    w = rng.standard_normal((vocab, cols)).astype(np.float32)
    idx = rng.integers(0, vocab, size=n_rows, dtype=np.int64)
    scale = rng.standard_normal((n_rows, cols)).astype(np.float32)

    with par.options(backend="c"):
      ref = grad_emb(w, idx, scale)

    with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
      spec = grad_emb.specialize(w, idx, scale)
      has_smem = any(
        k.device is not None and "parakeet_use_smem" in (k.device.source or "") for k in spec.module.kernels
      )
      assert has_smem, f"Expected SMEM row-scatter kernel for vocab={vocab}"
      got = grad_emb(w, idx, scale)
      np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_cuda_row_scatter_broadcast_positional_bwd(monkeypatch):
  """Broadcasted 3D->2D positional embedding backward (row % T) triggers SMEM row-scatter
  and matches CPU."""
  if not _cuda_sim_available():
    pytest.skip("CUDA simulator requires POSIX")
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  def pos_loss(wpe, scale):
    return np.sum(wpe[None, :, :] * scale)

  grad_pos = par.grad(pos_loss, wrt=0)
  rng = np.random.default_rng(11)
  wpe = rng.standard_normal((32, 64)).astype(np.float32)
  scale = rng.standard_normal((8, 32, 64)).astype(np.float32)

  with par.options(backend="c"):
    ref = grad_pos(wpe, scale)

  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    got = grad_pos(wpe, scale)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_cuda_row_scatter_custom_associative_commutative_combiner(monkeypatch):
  """User-defined associative+commutative scatter combiner (not just built-in add) works
  identically on CUDA simulator and CPU."""
  if not _cuda_sim_available():
    pytest.skip("CUDA simulator requires POSIX")
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  def combine(a, b):
    return a + b + np.float32(0.01) * a * b

  @par.jit
  def custom_row_scatter(idx, vals, v_size):
    cols = vals.shape[1]
    flat_idx = (idx[:, None] * cols + np.arange(cols)[None, :]).reshape(-1)
    return par.scatter_reduce(v_size * cols, flat_idx, vals.reshape(-1), combine, init=np.float32(0.0)).reshape(
      (v_size, cols)
    )

  rng = np.random.default_rng(19)
  v_size, n_rows, cols = 17, 128, 40
  idx = rng.integers(0, v_size, size=n_rows, dtype=np.int64)
  vals = (rng.standard_normal((n_rows, cols)) * 0.1).astype(np.float32)

  with par.options(backend="c"):
    ref = custom_row_scatter(idx, vals, v_size)

  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    got = custom_row_scatter(idx, vals, v_size)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_cuda_row_scatter_oob_index_error_no_deadlock(monkeypatch):
  """Out-of-bounds index inside SMEM row-scatter reports IndexError cleanly without
  deadlocking at __syncthreads()."""
  if not _cuda_sim_available():
    pytest.skip("CUDA simulator requires POSIX")
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  def emb_loss(w, idx, scale):
    return np.sum(w[idx] * scale)

  @par.jit
  def grad_emb(w, idx, scale):
    return par.grad(emb_loss, wrt=0)(w, idx, scale)

  w = np.ones((16, 32), dtype=np.float32)
  idx = np.zeros(64, dtype=np.int64)
  idx[7] = 99  # out of bounds
  scale = np.ones((64, 32), dtype=np.float32)

  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    with pytest.raises(IndexError):
      grad_emb(w, idx, scale)


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires a POSIX C++ toolchain")
def test_cuda_row_scatter_rejects_row_dependent_base_offset(monkeypatch):
  """Multi-batch scatters whose destination index adds a row-dependent batch offset
  (like GroupNorm VJP) must NOT fold distinct batch slices into the same SMEM row."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def gn_loss(x):
    n, c, h, w = x.shape
    xg = x.reshape((n, 2, c // 2, h, w))
    mean = np.mean(xg, axis=(2, 3, 4), keepdims=True)
    var = np.mean((xg - mean) ** 2, axis=(2, 3, 4), keepdims=True)
    y = ((xg - mean) / np.sqrt(var + np.float32(1e-5))).reshape((n, c, h, w))
    return np.sum(y * y * np.float32(0.5) + y * x)

  rng = np.random.default_rng(501)
  img = rng.standard_normal((2, 4, 3, 3)).astype(np.float32) * np.float32(0.6)
  with par.options(backend="c", blas=False, verify=True):
    val_c, dx_c = par.value_and_grad(gn_loss, argnum=0)(img)
  with par.options(backend="cuda", blas=False, device_threshold=1, device_fallback="error", verify=True):
    val_g, dx_g = par.value_and_grad(gn_loss, argnum=0)(img)
  np.testing.assert_allclose(val_g, val_c, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(dx_g, dx_c, rtol=1e-4, atol=1e-4)


def test_cuda_row_scatter_ptx_falls_back_cleanly(monkeypatch):
  """SMEM row-scatter plans carry custom tiled launch geometry in plan.extra['tiled'];
  emit_ptx_entry_body must return None so cuda_compiler='ptx' falls back to NVRTC
  rather than emitting a plain ParLoop kernel with a mismatched grid."""
  if not _cuda_sim_available():
    pytest.skip("CUDA simulator requires POSIX")
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.ptx import emit_ptx_entry_body

  def emb_loss(w, idx, scale):
    return np.sum(w[idx] * scale)

  @par.jit
  def grad_emb(w, idx, scale):
    return par.grad(emb_loss, wrt=0)(w, idx, scale)

  rng = np.random.default_rng(23)
  w = rng.standard_normal((65, 64)).astype(np.float32)
  idx = rng.integers(0, 65, size=256, dtype=np.int64)
  scale = rng.standard_normal((256, 64)).astype(np.float32)

  with par.options(backend="cuda", cuda_compiler="ptx", device_threshold=1, device_fallback="error"):
    spec = grad_emb.specialize(w, idx, scale)
    smem_plans = [
      k.device for k in spec.module.kernels if k.device is not None and "parakeet_use_smem" in (k.device.source or "")
    ]
    assert smem_plans, "Expected an SMEM row-scatter KernelPlan"
    for plan in smem_plans:
      assert emit_ptx_entry_body(plan) is None
