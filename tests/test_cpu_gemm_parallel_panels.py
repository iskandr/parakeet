"""Tests for panel-parallel CPU BLAS GEMM and parallel batched CPU BLAS GEMMs."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import blas


@pytest.fixture
def blas_thread_control(monkeypatch):
  if blas.find() is None:
    pytest.skip("CPU BLAS unavailable")

  # Provide a mock blas_ctrl when running on platforms without OpenBLAS/MKL thread setters (e.g. Accelerate)
  calls: list[int] = []
  cur = [8]

  @ctypes.CFUNCTYPE(ctypes.c_int)
  def mock_get():
    return cur[0]

  @ctypes.CFUNCTYPE(None, ctypes.c_int)
  def mock_set(nt):
    calls.append(int(nt))
    cur[0] = int(nt)

  ctrl = (ctypes.c_int64 * 5)(
    ctypes.cast(mock_get, ctypes.c_void_p).value,
    ctypes.cast(mock_set, ctypes.c_void_p).value,
    0,
    0,
    0,
  )
  monkeypatch.setattr(blas, "thread_ctrl", lambda: ctypes.addressof(ctrl))
  # Keep the ctypes callbacks alive until native calls have returned.
  yield calls, cur, ctrl


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_projection_dispatch_across_pool_sizes(blas_thread_control, dtype):
  """One specialization may reuse a matching pool or run panels on another call."""
  changes, current, ctrl = blas_thread_control

  @par.jit
  def projections(x, a, b, c):
    return x @ a, x @ b.T, x @ c

  rng = np.random.default_rng(612)
  args = [rng.normal(size=shape).astype(dtype) for shape in [(513, 129), (129, 128), (97, 129), (129, 65)]]
  expected = projections.fn(*args)
  with par.options(backend="multicore", num_threads=4, verify=True, blas=True):
    for pool in (4, 8, 4):
      current[0] = pool
      changes.clear()
      for product, ref in zip(projections(*args), expected, strict=True):
        np.testing.assert_allclose(product, ref, atol=1e-4, rtol=1e-4)
      assert current[0] == pool and ctrl[2] == ctrl[3] == 0
      if pool == 4:
        assert not changes


@pytest.mark.parametrize("pool_threads", [4, 8])
def test_straight_line_products_reuse_only_matching_blas_threads(blas_thread_control, pool_threads):
  """A matching pool needs no writes. A mismatched pool must be restored."""
  changes, current, ctrl = blas_thread_control
  current[0] = pool_threads

  @par.jit
  def products(a, b, c):
    return a @ b, a @ c

  rng = np.random.default_rng(612)
  x, y, z = (rng.standard_normal(shape, dtype=np.float32) for shape in [(512, 128), (128, 128), (128, 97)])
  with par.options(backend="multicore", num_threads=4, verify=True):
    for output, w in zip(products(x, y, z), (y, z), strict=True):
      np.testing.assert_allclose(output, x @ w, atol=1e-4, rtol=1e-4)
  if pool_threads == 4:
    assert not changes
  else:
    assert changes and changes == [1, pool_threads] * (len(changes) // 2)
  assert current[0] == pool_threads
  assert ctrl[2] == ctrl[3] == 0


def test_panel_parallel_gemm_all_transposes_and_shapes(blas_thread_control):
  """Exercise parakeet_gemm's 2D (tm x tn) panel-parallel path and refcounted single-thread BLAS."""
  calls, cur, ctrl = blas_thread_control

  @par.jit
  def mm_nn(a, b):
    return a @ b

  @par.jit
  def mm_nt(a, b):
    return a @ b.T

  @par.jit
  def mm_tn(a, b):
    return a.T @ b

  @par.jit
  def mm_tt(a, b):
    return a.T @ b.T

  rng = np.random.default_rng(581)
  shapes = [
    (17, 29, 31),  # tiny odd -> inline single tile
    (300, 300, 300),  # medium square -> 2D (tm x tn) panels
    (128, 128, 1024),  # weight-gradient shape -> 2D panels with cache-line aligned nb
    (1024, 128, 256),  # forward linear shape -> row-panel split (tn == 1)
    (19, 513, 384),  # wide skinny N -> column-panel split (tm == 1)
    (73, 197, 257),  # non-multiple-of-16 M, N, K
  ]

  with par.options(backend="multicore", num_threads=4, verify=True):
    for dt in (np.float32, np.float64):
      tol = 1e-4 if dt is np.float32 else 1e-10
      for m, k, n in shapes:
        a = rng.normal(size=(m, k)).astype(dt)
        b = rng.normal(size=(k, n)).astype(dt)
        np.testing.assert_allclose(mm_nn(a, b), a @ b, rtol=tol, atol=tol)
        np.testing.assert_allclose(mm_nt(a, np.ascontiguousarray(b.T)), a @ b, rtol=tol, atol=tol)
        np.testing.assert_allclose(mm_tn(np.ascontiguousarray(a.T), b), a @ b, rtol=tol, atol=tol)
        np.testing.assert_allclose(
          mm_tt(np.ascontiguousarray(a.T), np.ascontiguousarray(b.T)), a @ b, rtol=tol, atol=tol
        )

  # Single-thread BLAS scope must have been entered and cleanly restored to initial thread count
  assert 1 in calls
  assert cur[0] == 8
  assert ctrl[3] == 0


def test_parallel_batched_gemm_f32_f64_f16_and_broadcast():
  """Batched CPU BLAS GEMMs parallelize across >= 8 batch slices (including f16 widening) and keep small batches exact."""
  if blas.find() is None:
    pytest.skip("CPU BLAS unavailable")

  @par.jit
  def bmm(a, b):
    return a @ b

  @par.jit
  def bmm_bcast(a, w):
    return a @ w

  rng = np.random.default_rng(582)
  with par.options(backend="multicore", num_threads=4, verify=True):
    # Both >= 8 (batch-parallel ParLoop) and < 8 (panel-parallel per-slice) batches, plus 2D batch dims
    for batch_shape in ((3,), (16,), (4, 3)):
      for dt, tol in ((np.float32, 1e-4), (np.float64, 1e-10), (np.float16, 1e-2)):
        a = rng.normal(scale=0.5, size=(*batch_shape, 23, 37)).astype(dt)
        b = rng.normal(scale=0.5, size=(*batch_shape, 37, 29)).astype(dt)
        w = rng.normal(scale=0.5, size=(37, 29)).astype(dt)
        ref = a.astype(np.float32) @ b.astype(np.float32) if dt is np.float16 else a @ b
        got = bmm(a, b)
        assert got.dtype == dt and got.shape == ref.shape
        np.testing.assert_allclose(got.astype(np.float32) if dt is np.float16 else got, ref, rtol=tol, atol=tol)

        ref_w = a.astype(np.float32) @ w.astype(np.float32) if dt is np.float16 else a @ w
        got_w = bmm_bcast(a, w)
        assert got_w.dtype == dt and got_w.shape == ref_w.shape
        np.testing.assert_allclose(got_w.astype(np.float32) if dt is np.float16 else got_w, ref_w, rtol=tol, atol=tol)
