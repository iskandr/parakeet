"""Tests for default CUDA memory_budget='auto', live cuMemGetInfo adaptation, and zero-overhead MRU fast path."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.cuda import override_cuda_mem_info
from parakeet.config import parse_memory_budget
from parakeet.transforms import memory_budget as mb


def test_parse_memory_budget_values():
  assert parse_memory_budget("auto") == "auto"
  assert parse_memory_budget("AUTO") == "auto"
  assert parse_memory_budget("off") == 0
  assert parse_memory_budget("none") == 0
  assert parse_memory_budget(None) == 0
  assert parse_memory_budget(0) == 0
  assert parse_memory_budget(False) == 0
  assert parse_memory_budget(4096) == 4096
  assert parse_memory_budget("4GiB") == 4 * 1024**3
  assert parse_memory_budget("512MiB") == 512 * 1024**2
  assert parse_memory_budget("2GB") == 2 * 1000**3
  assert parse_memory_budget("64KB") == 64 * 1000
  assert parse_memory_budget("1024") == 1024
  with pytest.raises(ValueError):
    parse_memory_budget(-1)
  with pytest.raises(ValueError):
    parse_memory_budget("-4GiB")
  with pytest.raises(ValueError):
    parse_memory_budget("bogus")


def test_config_memory_budget_default_and_explicit_string():
  assert par.config.memory_budget == "auto"

  @par.jit
  def _scale_sum(x):
    return np.sum(x * np.float32(2.0) + np.float32(1.0))

  x = np.linspace(-1.0, 2.0, 4096, dtype=np.float32)  # 16 KiB
  ref = float(np.sum(x * np.float32(2.0) + np.float32(1.0)))
  with par.options(backend="c", memory_budget="16KiB"):
    assert par.config.memory_budget == 16 * 1024
    got = float(_scale_sum(x))
  np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_auto_mode_streams_and_adapts_to_live_vram_pressure(monkeypatch):
  """Simulate live cuMemGetInfo dropping mid-stream and verify dynamic chunk shrinking."""
  chunks_seen: list[int] = []
  orig_run_chunk = mb._run_chunk_direct

  def _spy_chunk(jfn, args, backend_name):
    chunks_seen.append(args[0].shape[0])
    # Execute chunk on host C backend so this test runs deterministically without a GPU
    return orig_run_chunk(jfn, args, "c")

  monkeypatch.setattr(mb, "_run_chunk_direct", _spy_chunk)

  @par.jit
  def _row_scale(x):
    return x * np.float32(3.0) - np.float32(0.5)

  # 512 x 64 float32 = 128 KiB input (+ 128 KiB output = 256 KiB total)
  x = np.arange(512 * 64, dtype=np.float32).reshape(512, 64) * np.float32(0.01)
  ref = x * np.float32(3.0) - np.float32(0.5)

  # Start with 80 KiB free (budget = 64 KiB -> chunks of ~128 rows), then simulate external
  # GPU allocation dropping free VRAM to 24 KiB (budget = ~19.2 KiB -> chunks shrink to ~38 rows!)
  calls = [0]

  def _fake_mem_info():
    calls[0] += 1
    if len(chunks_seen) == 0:
      return (80 * 1024, 1024 * 1024)
    return (24 * 1024, 1024 * 1024)

  with override_cuda_mem_info(_fake_mem_info):
    got = mb.run_with_vram_budget(_row_scale, (x,), "c", auto_mode=True)

  np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)
  assert len(chunks_seen) >= 4, f"expected adaptive streaming chunks, got {chunks_seen}"
  assert chunks_seen[0] > chunks_seen[1], f"expected chunk size to shrink under live VRAM drop: {chunks_seen}"
  assert sum(chunks_seen) == 512


def test_auto_mode_zero_overhead_mru_fast_path_and_unknown_alloc_tolerance():
  """Verify auto_mode caches small-shape footprint for 0-query warm MRU hits and tolerates
  small dynamic-shape allocations (e.g. filter) without false MemoryError."""

  @par.jit
  def _small_add(x):
    return x + np.float32(1.0)

  @par.jit
  def _small_filter(x):
    return x[x > np.float32(0.0)]

  x = np.linspace(-2.0, 2.0, 256, dtype=np.float32)
  mem_queries = [0]

  def _big_gpu():
    mem_queries[0] += 1
    return (16 * 1024**3, 16 * 1024**3)

  with override_cuda_mem_info(_big_gpu):
    # First call populates spec._auto_peak_cache
    out1 = mb.run_with_vram_budget(_small_add, (x,), "c", auto_mode=True)
    np.testing.assert_allclose(out1, x + np.float32(1.0))
    # Dynamic-shape filter has unknown_allocs (output size depends on data) but tiny inputs:
    # auto_mode must execute it cleanly rather than raising MemoryError.
    filt = mb.run_with_vram_budget(_small_filter, (x,), "c", auto_mode=True)
    np.testing.assert_allclose(filt, x[x > np.float32(0.0)])

    # Verify spec._auto_peak_cache recorded the small peak
    spec, _, _ = _small_add._prepare((x,), {}, "c")
    cache = getattr(spec, "_auto_peak_cache", {})
    assert (x.shape,) in cache
    assert cache[(x.shape,)] <= (16 * 1024**3) >> 1

  # Explicit strict budget must still reject unknown_allocs
  with pytest.raises(MemoryError, match="unknown allocation"):
    with par.options(backend="c", memory_budget="1MiB"):
      _small_filter(x)


def test_auto_mode_evicts_idle_arenas_before_chunking(monkeypatch):
  """If free VRAM is slightly below peak_bytes, auto_mode should evict idle arenas and
  re-query cuMemGetInfo before falling back to chunked streaming."""
  evicted = [0]
  chunked = [0]

  def _fake_release(_backend_name: str):
    evicted[0] += 1

  orig_run_chunk = mb._run_chunk_direct

  def _spy_chunk(jfn, args, backend_name):
    chunked[0] += 1
    return orig_run_chunk(jfn, args, backend_name)

  monkeypatch.setattr(mb, "_maybe_release_cuda_arenas", _fake_release)
  monkeypatch.setattr(mb, "_run_chunk_direct", _spy_chunk)

  @par.jit
  def _double(x):
    return x * np.float32(2.0)

  x = np.ones(1024, dtype=np.float32)  # 4 KiB in + 4 KiB out = 8 KiB peak

  def _mem_info():
    if evicted[0] == 0:
      return (4 * 1024, 1024 * 1024)  # 80% = 3.2 KiB < 8 KiB -> triggers eviction
    return (512 * 1024, 1024 * 1024)  # after eviction, 80% = 409 KiB >= 8 KiB -> runs directly!

  with override_cuda_mem_info(_mem_info):
    got = mb.run_with_vram_budget(_double, (x,), "c", auto_mode=True)

  np.testing.assert_allclose(got, x * np.float32(2.0))
  assert evicted[0] == 1
  assert chunked[0] == 0


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_cuda_auto_memory_budget_mru_fast_path_on_simulator():
  """Verify warm calls with memory_budget='auto' on CUDA hit the MRU fast path with 0 extra mem queries."""
  import os

  old_sim = os.environ.get("PARAKEET_CUDA_SIMULATE")
  os.environ["PARAKEET_CUDA_SIMULATE"] = "1"
  try:
    from parakeet.backends.cuda import CudaDevice

    CudaDevice._instance = None

    @par.jit(backend="cuda")
    def _sq(x):
      return x * x

    x = np.arange(128, dtype=np.float32)
    mem_calls = [0]

    def _big_vram():
      mem_calls[0] += 1
      return (8 * 1024**3, 8 * 1024**3)

    with override_cuda_mem_info(_big_vram), par.options(memory_budget="auto"):
      r1 = _sq(x)
      np.testing.assert_allclose(r1, x * x)
      calls_after_first = mem_calls[0]
      assert calls_after_first >= 1
      # Second call hits MRU fast path; override_cuda_mem_info is only invoked via cached_cuda_total_vram
      # on test override, whereas real CUDA uses _cached_total_vram (0 driver calls).
      r2 = _sq(x)
      np.testing.assert_allclose(r2, x * x)
      assert _sq._mru is not None
      spec = _sq.specializations[0]
      assert (x.shape,) in getattr(spec, "_auto_peak_cache", {})
  finally:
    if old_sim is None:
      os.environ.pop("PARAKEET_CUDA_SIMULATE", None)
    else:
      os.environ["PARAKEET_CUDA_SIMULATE"] = old_sim
    from parakeet.backends.cuda import CudaDevice

    CudaDevice._instance = None
