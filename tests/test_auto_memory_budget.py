"""Tests for default CUDA memory_budget='auto', live cuMemGetInfo adaptation, and zero-overhead MRU fast path."""

from __future__ import annotations

import sys

from contextlib import contextmanager

import numpy as np
import pytest

import parakeet as par
import parakeet.api as par_api
from parakeet.backends.cuda import override_cuda_mem_info
from parakeet.config import parse_memory_budget
from parakeet.transforms import memory_budget as mb


@contextmanager
def _cuda_sim_session():
  import os

  from parakeet.backends.cuda import CudaDevice

  old_sim = os.environ.get("PARAKEET_CUDA_SIMULATE")
  os.environ["PARAKEET_CUDA_SIMULATE"] = "1"
  par_api._backends.pop("cuda", None)
  CudaDevice._instance = None
  try:
    yield CudaDevice
  finally:
    if old_sim is None:
      os.environ.pop("PARAKEET_CUDA_SIMULATE", None)
    else:
      os.environ["PARAKEET_CUDA_SIMULATE"] = old_sim
    par_api._backends.pop("cuda", None)
    CudaDevice._instance = None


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


def test_auto_mode_mru_fast_path_and_bounded_filter():
  """Verify auto_mode caches small-shape footprint for warm MRU hits and proves exact
  upper bounds for boolean IndexFilter (`x[x > 0]`) while rejecting genuinely unbounded allocs."""

  @par.jit
  def _small_add(x):
    return x + np.float32(1.0)

  @par.jit
  def _small_filter(x):
    return x[x > np.float32(0.0)]

  @par.jit
  def _unbounded_arange(x):
    return np.arange(x[0])

  x = np.linspace(-2.0, 2.0, 256, dtype=np.float32)

  def _big_gpu():
    return (16 * 1024**3, 16 * 1024**3)

  # Boolean filter output has a proven <= len(x) upper bound (no unknown_allocs!)
  filt_rep = par.estimate_memory_footprint(_small_filter, x, backend="c")
  assert filt_rep.unknown_allocs == ()
  assert filt_rep.peak_bytes >= 2 * x.nbytes

  with override_cuda_mem_info(_big_gpu):
    # First call populates spec._auto_peak_cache
    out1 = mb.run_with_vram_budget(_small_add, (x,), "c", auto_mode=True)
    np.testing.assert_allclose(out1, x + np.float32(1.0))
    # Bounded boolean filter succeeds cleanly in auto_mode
    filt = mb.run_with_vram_budget(_small_filter, (x,), "c", auto_mode=True)
    np.testing.assert_allclose(filt, x[x > np.float32(0.0)])

    # Verify spec._auto_peak_cache recorded the small peak under the full cache key
    spec, _, _ = _small_add._prepare((x,), {}, "c")
    cache = getattr(spec, "_auto_peak_cache", {})
    key = mb.auto_footprint_cache_key((x,))
    assert key in cache
    assert cache[key] <= (16 * 1024**3) >> 1

  # Bounded boolean filter passes directly within 1 MiB, streams in chunks within 512 B,
  # and raises MemoryError when even a 1-element chunk cannot fit.
  with par.options(backend="c", memory_budget="1MiB"):
    np.testing.assert_allclose(_small_filter(x), x[x > np.float32(0.0)])
  with par.options(backend="c", memory_budget=512):
    np.testing.assert_allclose(_small_filter(x), x[x > np.float32(0.0)])
  with pytest.raises(MemoryError):
    with par.options(backend="c", memory_budget=1):
      _small_filter(x)

  # Explicit numeric memory budgets strictly reject unknown dynamic allocations even when
  # known static footprint fits, whereas default `memory_budget="auto"` runs dynamic-alloc
  # workloads directly when known static footprint fits within live VRAM (skipping peak-cache
  # memoization) and still rejects unknown dynamic allocs when static footprint exceeds budget.
  idx_arr = np.array([32], dtype=np.int64)
  with override_cuda_mem_info(lambda: (65536, 1048576)):
    got_dyn = mb.run_with_vram_budget(_unbounded_arange, (idx_arr,), "c", auto_mode=True)
    np.testing.assert_array_equal(got_dyn, np.arange(32, dtype=np.int64))
  big_idx = np.full(16384, 32, dtype=np.int64)  # 128 KiB input > 51.2 KiB auto budget
  with override_cuda_mem_info(lambda: (65536, 1048576)):
    with pytest.raises(MemoryError, match="unknown allocation"):
      mb.run_with_vram_budget(_unbounded_arange, (big_idx,), "c", auto_mode=True)
  with pytest.raises(MemoryError, match="unknown allocation"):
    with par.options(backend="c", memory_budget="1MiB"):
      _unbounded_arange(idx_arr)


def test_nested_loop_counter_not_undercounted_as_outer_trip_bound():
  """Codex PR #282 Round-3 regression: a counter incremented inside a nested loop
  (n = 0; for i in range(16): for j in range(64): n += 1; Alloc(int64, n))
  must NOT be bounded by the outer trip count (16 * 8 = 128 B vs true 8192 B)."""
  from parakeet.ndtypes import BufType, Int64
  from parakeet.syntax import ir

  v_n = ir.Var("n", Int64)
  v_i = ir.Var("i", Int64)
  v_j = ir.Var("j", Int64)
  v_buf = ir.Var("nested_buf", BufType(Int64))
  fn = ir.Function(
    name="nested_counter_alloc",
    params=[],
    body=[
      ir.Assign(v_n, ir.Const(0, Int64)),
      ir.ForRange(
        v_i,
        ir.Const(0, Int64),
        ir.Const(16, Int64),
        ir.Const(1, Int64),
        [
          ir.ForRange(
            v_j,
            ir.Const(0, Int64),
            ir.Const(64, Int64),
            ir.Const(1, Int64),
            [ir.Assign(v_n, ir.Prim("add", (v_n, ir.Const(1, Int64)), Int64))],
            ir.Scope("inner"),
          )
        ],
        ir.Scope("outer"),
      ),
      ir.Alloc(v_buf, v_n),
      ir.Release(v_buf),
    ],
    results=[],
    scope=ir.Scope("fn"),
  )
  rep = mb.estimate_peak_footprint(fn, [])
  assert v_buf.name in rep.unknown_allocs

  # Double increment on the same straight-line path must also be rejected
  v_n2 = ir.Var("n2", Int64)
  v_i2 = ir.Var("i2", Int64)
  v_buf2 = ir.Var("double_inc_buf", BufType(Int64))
  fn2 = ir.Function(
    name="double_inc_alloc",
    params=[],
    body=[
      ir.Assign(v_n2, ir.Const(0, Int64)),
      ir.ForRange(
        v_i2,
        ir.Const(0, Int64),
        ir.Const(16, Int64),
        ir.Const(1, Int64),
        [
          ir.Assign(v_n2, ir.Prim("add", (v_n2, ir.Const(1, Int64)), Int64)),
          ir.Assign(v_n2, ir.Prim("add", (v_n2, ir.Const(1, Int64)), Int64)),
        ],
        ir.Scope("loop2"),
      ),
      ir.Alloc(v_buf2, v_n2),
      ir.Release(v_buf2),
    ],
    results=[],
    scope=ir.Scope("fn2"),
  )
  rep2 = mb.estimate_peak_footprint(fn2, [])
  assert v_buf2.name in rep2.unknown_allocs


def test_parallel_filter_count_stale_write_invalidation():
  """Codex PR #282 Round-4 regression: parallel filter-count upper bound must certify the
  standard filter pattern (128 output bytes, 136 total) while rejecting all stale-write variants:
  1. Intervening write counts[0] = 1024 between producer ParLoop and prefix ForRange.
  2. Overwriting t = 1024 between t = counts[j] and running += t inside the prefix loop.
  3. Storing cnt = 1024 to counts[chunk] before resetting cnt = 0 inside the producer ParLoop.
  4. Writing through a buffer alias between producer ParLoop and prefix ForRange."""
  from parakeet.ndtypes import BufType, Int64
  from parakeet.syntax import ir

  def _build(variant: str):
    v_nc = ir.Var("nchunks", Int64)
    v_chunk = ir.Var("chunk", Int64)
    v_start = ir.Var("start", Int64)
    v_stop = ir.Var("stop", Int64)
    v_i = ir.Var("i", Int64)
    v_cnt = ir.Var("cnt", Int64)
    v_j = ir.Var("j", Int64)
    v_t = ir.Var("t", Int64)
    v_run = ir.Var("running", Int64)
    v_counts = ir.Var("counts", BufType(Int64))
    v_alias = ir.Var("counts_alias", BufType(Int64))
    v_out = ir.Var("out", BufType(Int64))

    inner_count = ir.ForRange(
      v_i,
      v_start,
      v_stop,
      ir.Const(1, Int64),
      [ir.Assign(v_cnt, ir.Prim("add", (v_cnt, ir.Const(1, Int64)), Int64))],
      ir.Scope("inner"),
    )
    if variant == "store_before_reset":
      par_body = [
        ir.Assign(v_cnt, ir.Const(1024, Int64)),
        ir.Store(v_counts, v_chunk, v_cnt),
        ir.Assign(v_cnt, ir.Const(0, Int64)),
        inner_count,
      ]
    else:
      par_body = [
        ir.Assign(v_cnt, ir.Const(0, Int64)),
        inner_count,
        ir.Store(v_counts, v_chunk, v_cnt),
      ]

    prefix_body = [ir.Assign(v_t, ir.Load(v_counts, v_j))]
    if variant == "overwrite_loaded_t":
      prefix_body.append(ir.Assign(v_t, ir.Const(1024, Int64)))
    prefix_body.append(ir.Assign(v_run, ir.Prim("add", (v_run, v_t), Int64)))

    body: list[ir.Stmt] = [
      ir.Assign(v_nc, ir.Const(1, Int64)),
      ir.Alloc(v_counts, v_nc),
      ir.ParLoop(ir.Const(16, Int64), v_nc, v_chunk, v_start, v_stop, par_body, ir.Scope("par")),
    ]
    if variant == "intervening_store":
      body.append(ir.Store(v_counts, ir.Const(0, Int64), ir.Const(1024, Int64)))
    elif variant == "alias_store":
      body.append(ir.Assign(v_alias, v_counts))
      body.append(ir.Store(v_alias, ir.Const(0, Int64), ir.Const(1024, Int64)))
    body.extend(
      [
        ir.Assign(v_run, ir.Const(0, Int64)),
        ir.ForRange(v_j, ir.Const(0, Int64), v_nc, ir.Const(1, Int64), prefix_body, ir.Scope("prefix")),
        ir.Alloc(v_out, v_run),
        ir.Release(v_counts),
        ir.Release(v_out),
      ]
    )
    fn = ir.Function(name=f"par_filter_{variant}", params=[], body=body, results=[], scope=ir.Scope("fn"))
    return fn, v_out.name

  # Positive baseline: standard parallel filter count proves <= 16 elements (128 B + 8 B counts = 136 B)
  fn_ok, out_ok = _build("valid")
  rep_ok = mb.estimate_peak_footprint(fn_ok, [])
  assert rep_ok.unknown_allocs == ()
  assert rep_ok.peak_temp_bytes == 136

  # All 4 stale-write negative variants MUST decline the bound and report unknown_allocs
  for variant in ("intervening_store", "overwrite_loaded_t", "store_before_reset", "alias_store"):
    fn_bad, out_bad = _build(variant)
    rep_bad = mb.estimate_peak_footprint(fn_bad, [])
    assert out_bad in rep_bad.unknown_allocs, f"variant={variant} erroneously certified {rep_bad}"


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
  """Verify warm calls with memory_budget='auto' on CUDA reuse cached footprints with live VRAM checks."""
  with _cuda_sim_session():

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
      r2 = _sq(x)
      np.testing.assert_allclose(r2, x * x)
      assert _sq._mru is not None
      spec = _sq.specializations[0]
      key = mb.auto_footprint_cache_key((x,))
      assert key in getattr(spec, "_auto_peak_cache", {})


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_codex_pr282_scalar_extents_live_pressure_kwargs_and_exact_alloc(monkeypatch):
  """Regression tests for all 4 Codex Round-1 findings on PR #282:
  1. Scalar allocation extents (make(8) -> make(16384)) must not reuse cached small peak.
  2. Warm MRU call under live free VRAM drop must re-enter chunked streaming (and refused calls are never cached).
  3. Keyword calls (make(n=16384), row_scale(x=arr)) must honor both auto and explicit budgets.
  4. Explicit memory_budget='...' and vram_budget_bytes=... must configure exact_alloc identically."""
  with _cuda_sim_session() as CudaDevice:
    # 1 & 3. Scalar allocation extents + keyword calls (both auto and explicit budgets)
    @par.jit(backend="cuda")
    def _make(n):
      return np.arange(n)

    with override_cuda_mem_info(lambda: (65536, 1048576)), par.options(memory_budget="auto"):
      out_small = _make(8)
      np.testing.assert_array_equal(out_small, np.arange(8))
      with pytest.raises(MemoryError):
        _make(16384)
      # Retry must still raise MemoryError (never cached after refusal)
      with pytest.raises(MemoryError):
        _make(16384)
      # Keyword call must also enforce budget
      with pytest.raises(MemoryError):
        _make(n=16384)

    with par.options(backend="c", memory_budget=51200):
      with pytest.raises(MemoryError):
        _make(n=16384)

    # Keyword call that IS streamable must stream cleanly under explicit & auto budgets
    @par.jit(backend="c")
    def _kw_scale(x, factor=np.float32(2.0)):
      return x * factor

    arr = np.arange(512, dtype=np.float32)
    with par.options(memory_budget=1024):
      got_kw = _kw_scale(x=arr)
    np.testing.assert_allclose(got_kw, arr * np.float32(2.0))

    # 2. Warm MRU call must re-enter streaming when live free VRAM drops
    par_api._backends.pop("cuda", None)
    CudaDevice._instance = None

    @par.jit(backend="cuda")
    def _sq(x):
      return x * x

    x4k = np.arange(4096, dtype=np.float32)
    live_free = [65536]
    chunks_seen: list[int] = []
    orig_run_chunk = mb._run_chunk_direct

    def _spy_chunk(jfn, cargs, bname):
      chunks_seen.append(cargs[0].shape[0])
      return orig_run_chunk(jfn, cargs, bname)

    monkeypatch.setattr(mb, "_run_chunk_direct", _spy_chunk)

    with override_cuda_mem_info(lambda: (live_free[0], 1048576)), par.options(memory_budget="auto"):
      r_warm = _sq(x4k)
      np.testing.assert_allclose(r_warm, x4k * x4k)
      assert chunks_seen == []  # fit in 64 KiB * 0.8 = 51.2 KiB (32 KiB peak)
      # Drop live free VRAM to 8 KiB -> identical warm call must stream in chunks!
      live_free[0] = 8192
      r_pressured = _sq(x4k)
      np.testing.assert_allclose(r_pressured, x4k * x4k)
      assert len(chunks_seen) >= 4
      assert sum(chunks_seen) == 4096

    # 4. Explicit memory_budget="4GiB" and vram_budget_bytes=4*1024**3 both enable exact_alloc
    with par.options(vram_budget_bytes=0, memory_budget="4GiB"):
      assert CudaDevice._is_budget_mode() is True
    with par.options(vram_budget_bytes=4 * 1024**3, memory_budget="auto"):
      assert CudaDevice._is_budget_mode() is True
    with par.options(vram_budget_bytes=0, memory_budget="auto"):
      assert CudaDevice._is_budget_mode() is False


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_codex_pr282_round2_unbounded_alloc_and_resident_device_array():
  """Regression tests for Codex Round-2 findings on PR #282:
  1. Unbounded data-dependent allocation (np.arange(x[0])) must fail in auto_mode on both cold and retry calls.
  2. Resident CUDA DeviceArray inputs must not be double-counted against cuMemGetInfo free VRAM:
     lookup(d) with 0 extra allocation succeeds when free_vram < d.nbytes, while d * 2.0 (needing d.nbytes output)
     still triggers budget enforcement."""
  with _cuda_sim_session():

    @par.jit(backend="cuda")
    def _gen(x):
      return np.arange(x[0])

    @par.jit(backend="cuda")
    def _lookup(d):
      return d[0]

    @par.jit(backend="cuda")
    def _double(d):
      return d * np.float32(2.0)

    @par.jit(backend="cuda")
    def _filt_cuda(x):
      return x[x > np.float32(0.0)]

    # 1. Explicit numeric budget strictly rejects unknown dynamic allocations (cold & retry);
    # default `memory_budget="auto"` executes dynamic-alloc kernels when known footprint fits
    # (without poisoning _auto_peak_cache) and rejects them when known footprint exceeds budget.
    x_dyn = np.array([32], dtype=np.int64)
    with par.options(memory_budget="64KiB"):
      with pytest.raises(MemoryError, match="unknown allocation"):
        _gen(x_dyn)
      with pytest.raises(MemoryError, match="unknown allocation"):
        _gen(x_dyn)
    big_dyn = np.full(16384, 32, dtype=np.int64)  # 128 KiB input > 51.2 KiB auto budget
    with override_cuda_mem_info(lambda: (65536, 1048576)), par.options(memory_budget="auto"):
      np.testing.assert_array_equal(_gen(x_dyn), np.arange(32, dtype=np.int64))
      with pytest.raises(MemoryError, match="unknown allocation"):
        _gen(big_dyn)
      with pytest.raises(MemoryError, match="unknown allocation"):
        _gen(big_dyn)

    # Bounded CUDA boolean filter succeeds when within budget
    xf = np.linspace(-1.0, 1.0, 256, dtype=np.float32)
    with override_cuda_mem_info(lambda: (1048576, 4 * 1048576)), par.options(memory_budget="auto"):
      np.testing.assert_allclose(_filt_cuda(xf), xf[xf > np.float32(0.0)])

    # 2. Resident CUDA DeviceArray: 131,072 bytes already resident, 65,536 bytes remaining free
    d = par.to_device(np.ones(32768, dtype=np.float32), backend="cuda")
    assert d.on_device is True
    assert d.nbytes == 131072
    key_dev = mb.auto_footprint_cache_key((d,))
    key_host = mb.auto_footprint_cache_key((np.ones(32768, dtype=np.float32),))
    assert key_dev is not None and key_dev != key_host

    with override_cuda_mem_info(lambda: (65536, 1048576)), par.options(memory_budget="auto"):
      # Zero additional VRAM required -> succeeds on cold and warm MRU calls!
      assert float(_lookup(d)) == pytest.approx(1.0)
      assert float(_lookup(d)) == pytest.approx(1.0)
      # Additional 131,072-byte output exceeds 65,536 * 0.8 = 52,428 bytes -> caught!
      with pytest.raises(MemoryError):
        _double(d)


def test_auto_mode_warm_cache_skips_re_estimation_for_containers_and_backend_kwarg(monkeypatch):
  """Warm auto-mode calls with container inputs (`dict`/`Table`) or `_backend=...`
  must hit `spec._auto_peak_cache` on flattened `leaves` without re-walking IR."""
  est_calls = [0]
  orig_est = mb.estimate_peak_footprint

  def _counting_est(*args, **kwargs):
    est_calls[0] += 1
    return orig_est(*args, **kwargs)

  monkeypatch.setattr(mb, "estimate_peak_footprint", _counting_est)

  @par.jit
  def _sum_dict(d):
    return np.sum(d["a"] + d["b"])

  @par.jit
  def _scale(x):
    return x * np.float32(2.0)

  d = {"a": np.ones(64, dtype=np.float32), "b": np.full(64, 2.0, dtype=np.float32)}
  x = np.ones(64, dtype=np.float32)

  with override_cuda_mem_info(lambda: (16 * 1024**3, 16 * 1024**3)):
    assert float(mb.run_with_vram_budget(_sum_dict, (d,), "c", auto_mode=True)) == pytest.approx(192.0)
    assert est_calls[0] == 1
    # Subsequent warm calls with the same container shapes must hit _auto_peak_cache (0 extra IR walks)
    for _ in range(5):
      assert float(mb.run_with_vram_budget(_sum_dict, (d,), "c", auto_mode=True)) == pytest.approx(192.0)
    assert est_calls[0] == 1

    # Passing _backend= as sole kwarg still enters the warm MRU path cleanly
    np.testing.assert_allclose(_scale(x, _backend="c"), x * np.float32(2.0))
    np.testing.assert_allclose(_scale(x, _backend="c"), x * np.float32(2.0))


def test_unknown_alloc_is_never_cached_in_auto_peak_cache(monkeypatch):
  """Dynamic/unknown-size allocations (e.g. ``np.arange(x[0])``) must never write
  into ``spec._auto_peak_cache`` so warm calls cannot bypass live checks via a tiny
  static estimate."""
  est_calls = [0]
  orig_est = mb.estimate_peak_footprint

  def _counting_est(*args, **kwargs):
    est_calls[0] += 1
    return orig_est(*args, **kwargs)

  monkeypatch.setattr(mb, "estimate_peak_footprint", _counting_est)

  @par.jit
  def _dyn_arange(x):
    return np.arange(x[0])

  x_small = np.array([1], dtype=np.int64)
  with override_cuda_mem_info(lambda: (65536, 1048576)):
    out1 = mb.run_with_vram_budget(_dyn_arange, (x_small,), "c", auto_mode=True)
    np.testing.assert_array_equal(out1, np.arange(1, dtype=np.int64))
    spec = _dyn_arange.specializations[0]
    assert not getattr(spec, "_auto_peak_cache", None)
    assert est_calls[0] == 1
    # Warm call with same shape must re-run estimation rather than trusting a cached 8-byte peak
    out2 = mb.run_with_vram_budget(_dyn_arange, (x_small,), "c", auto_mode=True)
    np.testing.assert_array_equal(out2, np.arange(1, dtype=np.int64))
    assert est_calls[0] == 2
    assert not getattr(spec, "_auto_peak_cache", None)


def test_query_cuda_mem_info_fast_scopes_cache_to_active_cuda_context(monkeypatch):
  """The 50 ms ``query_cuda_mem_info_fast`` cache must be scoped to the active CUDA
  context so switching contexts never reuses another context's free-VRAM reading."""
  from types import SimpleNamespace

  from parakeet.backends import cuda as cuda_mod

  gib = 1024**3
  state = {"ctx": ("native", 0x1001), "free": 16 * gib, "total": 16 * gib, "calls": 0}

  class _FakeNative:
    def current_context_key(self):
      return state["ctx"]

    def mem_info(self):
      state["calls"] += 1
      return (state["free"], state["total"])

  fake_dev = SimpleNamespace(simulated=False, _native=_FakeNative(), driver=SimpleNamespace(cp=None))
  monkeypatch.setattr(cuda_mod.CudaDevice, "_instance", fake_dev)
  monkeypatch.setattr(cuda_mod, "_cuda_mem_info_override", None)
  monkeypatch.setattr(cuda_mod, "_cached_total_vram", None)
  monkeypatch.setattr(cuda_mod, "_cached_mem_info_by_ctx", {})

  # Cold query on context A (16 GiB free)
  assert cuda_mod.query_cuda_mem_info_fast(2 * gib) == (16 * gib, 16 * gib)
  assert state["calls"] == 1
  # Warm query on same context A with >= 4x headroom reuses cache
  assert cuda_mod.query_cuda_mem_info_fast(2 * gib) == (16 * gib, 16 * gib)
  assert state["calls"] == 1

  # Switch to context B (1 GiB free): 2 GiB request must NOT reuse context A's 16 GiB reading
  state["ctx"] = ("native", 0x2002)
  state["free"] = 1 * gib
  assert cuda_mod.query_cuda_mem_info_fast(2 * gib) == (1 * gib, 16 * gib)
  assert state["calls"] == 2

  # If context identity cannot be determined, always fall back to live query
  state["ctx"] = None
  state["free"] = 8 * gib
  assert cuda_mod.query_cuda_mem_info_fast(1024) == (8 * gib, 16 * gib)
  assert state["calls"] == 3
  assert cuda_mod.query_cuda_mem_info_fast(1024) == (8 * gib, 16 * gib)
  assert state["calls"] == 4


def test_auto_footprint_cache_key_ignores_non_alloc_scalar_step_counter(monkeypatch):
  """Adam-like step counters that do not affect any allocation, branch-guarded allocation,
  loop bound, or vendor workspace dimension must NOT cause per-step auto-footprint cache misses,
  while shape-affecting and alloc-branch-guard scalars must still key on their exact value."""
  from parakeet.transforms import memory_budget as mb

  @par.jit
  def adam_like_update(x, step):
    bc = np.float32(1.0) - np.float32(0.9) ** np.float32(step)
    return x / bc

  @par.jit
  def alloc_sized_by_n(x, n):
    tmp = np.cumsum(np.arange(n, dtype=np.float32))
    return np.sum(x) + np.sum(tmp)

  @par.jit
  def alloc_guarded_by_flag(x, flag):
    if flag:
      big = np.cumsum(x)
      return np.sum(big)
    return np.float32(0.0)

  x = np.ones(64, dtype=np.float32)

  # 1. Step counter only feeds float math -> identical cache key across step = 1, 2, 3, 100
  spec_step, leaves1, _ = adam_like_update._prepare((x, 1), {}, "c")
  _, leaves2, _ = adam_like_update._prepare((x, 2), {}, "c")
  _, leaves100, _ = adam_like_update._prepare((x, 100), {}, "c")
  k1 = mb.auto_footprint_cache_key(tuple(leaves1), spec=spec_step)
  k2 = mb.auto_footprint_cache_key(tuple(leaves2), spec=spec_step)
  k100 = mb.auto_footprint_cache_key(tuple(leaves100), spec=spec_step)
  assert k1 is not None and k1 == k2 == k100

  # Verify auto_mode hits _auto_peak_cache on steps 2..5 with only 1 estimate_peak_footprint call!
  est_calls = [0]
  orig_est = mb.estimate_peak_footprint

  def _counting_est(*a, **kw):
    est_calls[0] += 1
    return orig_est(*a, **kw)

  monkeypatch.setattr(mb, "estimate_peak_footprint", _counting_est)
  gib = 1024**3
  for step in range(1, 6):
    out = mb.run_with_vram_budget(adam_like_update, (x, step), "c", auto_mode=True, mem_info=(16 * gib, 16 * gib))
    np.testing.assert_allclose(out, x / np.float32(1.0 - 0.9**step), rtol=1e-5)
  assert est_calls[0] == 1

  # 2. Allocation-size scalar n -> distinct cache keys for n=16 vs n=32
  spec_n, ln16, _ = alloc_sized_by_n._prepare((x, 16), {}, "c")
  _, ln32, _ = alloc_sized_by_n._prepare((x, 32), {}, "c")
  kn16 = mb.auto_footprint_cache_key(tuple(ln16), spec=spec_n)
  kn32 = mb.auto_footprint_cache_key(tuple(ln32), spec=spec_n)
  assert kn16 is not None and kn32 is not None and kn16 != kn32

  # 3. Branch-guard bool gating an allocation -> distinct cache keys for True vs False
  spec_f, lf_t, _ = alloc_guarded_by_flag._prepare((x, True), {}, "c")
  _, lf_f, _ = alloc_guarded_by_flag._prepare((x, False), {}, "c")
  kf_t = mb.auto_footprint_cache_key(tuple(lf_t), spec=spec_f)
  kf_f = mb.auto_footprint_cache_key(tuple(lf_f), spec=spec_f)
  assert kf_t is not None and kf_f is not None and kf_t != kf_f


def test_dynamic_body_analysis_reuses_only_matching_bounds(monkeypatch):
  @par.jit
  def dynamic(x, n):
    return np.arange(x[0]), np.arange(n)

  original = mb._analyze_body_footprint
  walks = 0

  def count_body(*args, **kwargs):
    nonlocal walks
    if "synth_counter" not in kwargs:
      walks += 1
    return original(*args, **kwargs)

  monkeypatch.setattr(mb, "_analyze_body_footprint", count_body)

  def call(x, n):
    return mb.run_with_vram_budget(dynamic, (x, n), "c", auto_mode=True)

  free = 65536
  with override_cuda_mem_info(lambda: (free, 1048576)):
    x = np.array([2, 0], dtype=np.int64)
    np.testing.assert_array_equal(call(x, 8)[0], np.arange(2))
    spec = dynamic.specializations[0]
    assert walks == 1
    x[0] = 19
    np.testing.assert_array_equal(call(x, 8)[0], np.arange(19))
    assert walks == 1
    assert not getattr(spec, "_auto_peak_cache", None)

    # Scheduling bounds enter the body analysis even when shapes match.
    with par.options(num_threads=par.config.num_threads + 1):
      np.testing.assert_array_equal(call(x, 8)[0], np.arange(19))
    assert walks == 2
    np.testing.assert_array_equal(call(x, 8)[0], np.arange(19))
    assert walks == 3

    # The unproven allocation still requires fresh budget admission.
    free = 32
    with pytest.raises(MemoryError, match="unknown allocation"):
      call(x, 8)
    free = 65536
    for args in ((np.ones(16384, dtype=np.int64), 8), (x, 16384)):
      with pytest.raises(MemoryError, match="unknown allocation"):
        call(*args)

    with pytest.raises(MemoryError, match="unknown allocation"):
      mb.run_with_vram_budget(dynamic, (x, 8), "c", budget_override=free)
