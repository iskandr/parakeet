"""Tests for the thread-safe CPU large-buffer slab pool in parakeet/backends/runtime_c.py."""

from __future__ import annotations

import concurrent.futures
import ctypes
import gc

import numpy as np

import parakeet as par


def _pool_stats(spec) -> tuple[int, int, int]:
  lib = spec.module.lib
  fn = lib.parakeet_cpu_pool_stats
  fn.argtypes = [ctypes.POINTER(ctypes.c_int64)]
  fn.restype = None
  out = (ctypes.c_int64 * 3)()
  fn(out)
  return int(out[0]), int(out[1]), int(out[2])


def _pool_clear(spec) -> None:
  lib = spec.module.lib
  fn = lib.parakeet_cpu_pool_clear
  fn.argtypes = []
  fn.restype = None
  fn()


def test_cpu_slab_pool_reuses_large_intermediates_and_clears():
  """Repeated calls with >= 64 KiB intermediates reuse pooled slabs and clear cleanly."""

  @par.jit(backend="multicore")
  def two_step(x, w):
    # Nonlinearity between matmuls materializes a (256, 256) float32 buffer (256 KiB >= 64 KiB).
    a = np.tanh(x @ w)
    b = a @ w.T
    return np.sum(b)

  rng = np.random.default_rng(0)
  x = rng.standard_normal((256, 256)).astype(np.float32)
  w = rng.standard_normal((256, 256)).astype(np.float32) * np.float32(0.05)
  ref = float(np.sum(np.tanh(x @ w) @ w.T))

  out1 = float(two_step(x, w))
  np.testing.assert_allclose(out1, ref, rtol=1e-3, atol=1e-3)
  spec = two_step.specialize(x, w)

  for _ in range(3):
    out = float(two_step(x, w))
    np.testing.assert_allclose(out, ref, rtol=1e-3, atol=1e-3)

  count, nbytes, hits = _pool_stats(spec)
  assert hits >= 2, f"Expected slab pool hits across repeated calls, got stats={(count, nbytes, hits)}"
  assert count >= 1 and nbytes >= 256 * 256 * 4

  _pool_clear(spec)
  count2, nbytes2, _ = _pool_stats(spec)
  assert count2 == 0 and nbytes2 == 0


def test_cpu_slab_pool_zero_init_never_leaks_stale_bytes():
  """Reusing a previously non-zero pooled slab for a zero=True allocation must
  strictly zero-initialize it (never expose stale floats)."""

  @par.jit(backend="multicore")
  def fill_then_scatter(idx, vals, mode):
    n = idx.shape[0]
    if mode == 0:
      # Allocates a 256 KiB float32 buffer filled with 7.0f and returns it.
      return np.full(n, np.float32(7.0), dtype=np.float32)
    # Allocates a zero-initialized 256 KiB float32 buffer and only writes index 0.
    out = np.zeros(n, dtype=np.float32)
    out[idx[0]] = vals[0]
    return out

  n = 65_536  # 256 KiB float32
  idx = np.zeros(n, dtype=np.int64)
  vals = np.array([3.5], dtype=np.float32)

  # Step 1: allocate and drop a 256 KiB slab filled with 7.0f so it enters the pool.
  a = fill_then_scatter(idx, vals, 0)
  assert float(a[0]) == 7.0 and float(a[-1]) == 7.0
  del a
  gc.collect()

  # Step 2: allocate zero-initialized 256 KiB buffer of identical size -> must be 0.0 everywhere except idx[0].
  b = fill_then_scatter(idx, vals, 1)
  assert float(b[0]) == 3.5
  assert float(np.max(np.abs(b[1:]))) == 0.0


def test_cpu_slab_pool_env_disable_and_multithreaded_safety(monkeypatch):
  """PARAKEET_CPU_POOL_MB=0 disables caching; concurrent threads calling a pooled
  function produce exact results without data races."""
  monkeypatch.setenv("PARAKEET_CPU_POOL_MB", "0")

  @par.jit(backend="multicore")
  def disabled_fn(x):
    return x + np.float32(1.0)

  x = np.ones(65_536, dtype=np.float32)
  y = disabled_fn(x)
  del y
  gc.collect()
  spec_dis = disabled_fn.specialize(x)
  count, nbytes, hits = _pool_stats(spec_dis)
  assert count == 0 and nbytes == 0 and hits == 0

  # Concurrent multi-threaded execution with pooling enabled.
  monkeypatch.setenv("PARAKEET_CPU_POOL_MB", "16")

  @par.jit(backend="multicore")
  def concurrent_fn(a, scale):
    tmp = a * scale + np.float32(1.0)
    return tmp * tmp

  arr = np.arange(65_536, dtype=np.float32) / np.float32(65_536.0)
  # Warm compile on main thread first
  _ = concurrent_fn(arr, np.float32(2.0))

  def worker(s: float) -> float:
    res = concurrent_fn(arr, np.float32(s))
    return float(np.sum(res))

  scales = [float(i + 1) for i in range(16)]
  with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    got = list(ex.map(worker, scales))
  for s, g in zip(scales, got, strict=True):
    ref = float(np.sum((arr * np.float32(s) + np.float32(1.0)) ** 2))
    np.testing.assert_allclose(g, ref, rtol=1e-4, atol=1e-4)
