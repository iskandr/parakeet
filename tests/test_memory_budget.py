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


def test_vram_budget_rejects_non_identity_axis0_indexing():
  """Maps with reversal, shift/wrap, or non-unit stride along axis 0 must NOT chunk-stream."""
  rng = np.random.default_rng(10)
  X = rng.normal(size=(512, 16)).astype(np.float32)  # 32 KiB
  v = rng.normal(size=(4096,)).astype(np.float32)  # 16 KiB

  @par.jit
  def reversed_rows(x):
    return x[::-1] + np.float32(1.0)

  @par.jit
  def circular_shift(x):
    idx = (np.arange(x.shape[0]) + 1) % x.shape[0]
    return x[idx] + np.float32(1.0)

  @par.jit
  def strided_rows(x):
    return x[::2] + np.float32(1.0)

  @par.jit
  def shifted_slice(a):
    return a[1:] + np.float32(1.0)

  with par.options(vram_budget_bytes=4 * 1024):
    with pytest.raises(MemoryError):
      reversed_rows(X)
    with pytest.raises(MemoryError):
      circular_shift(X)
    with pytest.raises(MemoryError):
      strided_rows(X)
    with pytest.raises(MemoryError):
      shifted_slice(v)


def test_vram_budget_rejects_unsound_reductions_and_scans():
  """Non-identity initial values, masked reductions, cross-row upstream ops,
  and non-axis-0 scans must NOT chunk-stream."""
  rng = np.random.default_rng(11)
  X = rng.normal(size=(512, 16)).astype(np.float32)  # 32 KiB
  v = rng.normal(size=(4096,)).astype(np.float32)  # 16 KiB

  @par.jit
  def sum_with_initial(x):
    return np.sum(x, initial=np.float32(10.0))

  @par.jit
  def sum_after_cumsum(a):
    return np.sum(np.cumsum(a))

  @par.jit
  def sum_shifted_by_max(a):
    return np.sum(a - np.max(a))

  @par.jit
  def masked_sum(a):
    return np.sum(a[a > np.float32(0.0)])

  @par.jit
  def scan_with_init(a):
    return par.scan(np.add, a, init=np.float32(5.0))

  @par.jit
  def scan_of_reversed(a):
    return np.cumsum(a[::-1])

  @par.jit
  def scan_of_axis0_sum(x):
    return np.cumsum(np.sum(x, axis=0))

  with par.options(vram_budget_bytes=4 * 1024):
    with pytest.raises(MemoryError):
      sum_with_initial(X)
    with pytest.raises(MemoryError):
      sum_after_cumsum(v)
    with pytest.raises(MemoryError):
      sum_shifted_by_max(v)
    with pytest.raises(MemoryError):
      masked_sum(v)
    with pytest.raises(MemoryError):
      scan_with_init(v)
    with pytest.raises(MemoryError):
      scan_of_reversed(v)
    with pytest.raises(MemoryError):
      scan_of_axis0_sum(X)


def test_vram_budget_summary_cache_separates_scalar_and_closure_values():
  """_SUMMARY_CACHE must distinguish scalar arguments (e.g. axis=0 vs axis=1) and closures."""
  rng = np.random.default_rng(12)
  X = rng.normal(size=(1024, 32)).astype(np.float32)  # 128 KiB

  @par.jit
  def sum_axis(x, axis):
    return np.sum(x, axis=axis)

  ref0 = np.sum(X, axis=0)
  ref1 = np.sum(X, axis=1)

  # Calling axis=0 (reduction) then axis=1 (axis-0 map) on same shape must NOT collide in _SUMMARY_CACHE!
  with par.options(vram_budget_bytes=32 * 1024):
    got0 = sum_axis(X, 0)
    got1 = sum_axis(X, 1)
  np.testing.assert_allclose(got0, ref0, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got1, ref1, rtol=1e-4, atol=1e-4)

  # Closures sharing the same __code__ object must not collide either
  def make_sum(axis: int):
    @par.jit
    def f(x):
      return np.sum(x, axis=axis)

    return f

  sum0_fn = make_sum(0)
  sum1_fn = make_sum(1)
  with par.options(vram_budget_bytes=32 * 1024):
    got_c0 = sum0_fn(X)
    got_c1 = sum1_fn(X)
  np.testing.assert_allclose(got_c0, ref0, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_c1, ref1, rtol=1e-4, atol=1e-4)


def test_estimate_peak_footprint_accounts_for_outlined_subfunctions():
  """estimate_peak_footprint must recurse into CallSub / fn.subfunctions instead of reporting 0 temp bytes."""
  from examples.nanogpt_functional import init_params, loss

  rng = np.random.default_rng(13)
  tokens = rng.integers(0, 32, size=(2, 8), dtype=np.int64)
  targets = rng.integers(0, 32, size=(2, 8), dtype=np.int64)
  mask = np.tril(np.ones((8, 8), dtype=np.bool_))
  params = init_params(32, 8, 16, 6, rng)

  jloss = par.jit(loss)
  spec = jloss.specialize(params, tokens, targets, mask)
  assert len(spec.function.subfunctions) >= 1, "expected outlined subfunctions"

  rep_outlined = par.estimate_memory_footprint(jloss, params, tokens, targets, mask)
  with par.options(skip_transforms=("block outlining",)):
    rep_inlined = par.estimate_memory_footprint(par.jit(loss), params, tokens, targets, mask)

  assert rep_outlined.peak_temp_bytes > 0
  # Outlined peak temp bytes should be in the same ballpark as inlined (not near-zero)
  assert rep_outlined.peak_temp_bytes >= rep_inlined.peak_temp_bytes * 0.25


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_chunked_map_structures_match_direct(backend):
  from collections import namedtuple
  from dataclasses import dataclass

  Pair = namedtuple("Pair", "a b")

  @dataclass(frozen=True)
  class Record:
    a: np.ndarray
    b: np.ndarray

  @par.jit
  def mapping(x):
    return {"z": x + 1, "a": x + 2}

  @par.jit
  def nested(x):
    return x + 1, (x + 2, x + 3)

  @par.jit
  def named(x):
    return Pair(x + 1, x + 2)

  @par.jit
  def record(x):
    return Record(x + 1, x + 2)

  def compare(got, want):
    assert type(got) is type(want)
    if isinstance(want, dict):
      assert list(got) == list(want)
      for k in want:
        compare(got[k], want[k])
    elif isinstance(want, tuple):
      for a, b in zip(got, want, strict=True):
        compare(a, b)
    elif isinstance(want, Record):
      compare(got.a, want.a)
      compare(got.b, want.b)
    else:
      np.testing.assert_array_equal(got, want, strict=True)

  x = np.arange(131, dtype=np.int64)
  for f in (mapping, nested, named, record):
    with par.options(backend=backend, disk_cache=False, vram_budget_bytes=0):
      expected = f(x)
    with par.options(backend=backend, disk_cache=False, vram_budget_bytes=512):
      compare(f(x), expected)
