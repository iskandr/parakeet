"""Tests for parallel CPU SIMD GEMV dispatch and 1-D broadcast-reduction loop interchange."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import blas


@par.jit
def _mv_nt(a, v):
  return a @ v


@par.jit
def _mv_t(a, v):
  return a.T @ v


@par.jit
def _vm_nt(v, a):
  return v @ a


@par.jit
def _vm_t(v, a):
  return v @ a.T


@par.jit
def _mm_2d(a, b):
  return a @ b


@par.jit
def _weighted_col_sum(w, x):
  return np.sum(w[:, None] * x, axis=0)


@par.jit
def _tropical_col_max(w, x):
  return np.max(w[:, None] + x, axis=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("blas_flag", [True, False])
@pytest.mark.parametrize("threads", [1, 4])
def test_gemv_all_orientations_and_shapes(dtype, blas_flag, threads):
  """All 4 matvec orientations and dynamic 2D M=1/N=1 contractions match NumPy across edge shapes."""
  rng = np.random.default_rng(724)
  rtol = 1e-4 if dtype is np.float32 else 1e-11
  atol = 1e-5 if dtype is np.float32 else 1e-12

  with par.options(backend="multicore", num_threads=threads, blas=blas_flag, device_threshold=1):
    for m, k in ((1, 1), (7, 13), (33, 65), (129, 97), (257, 131), (0, 16), (16, 0)):
      a = rng.normal(size=(m, k)).astype(dtype)
      v_k = rng.normal(size=(k,)).astype(dtype)
      v_m = rng.normal(size=(m,)).astype(dtype)

      np.testing.assert_allclose(np.asarray(_mv_nt(a, v_k)), a @ v_k, rtol=rtol, atol=atol)
      np.testing.assert_allclose(np.asarray(_mv_t(a, v_m)), a.T @ v_m, rtol=rtol, atol=atol)
      np.testing.assert_allclose(np.asarray(_vm_nt(v_m, a)), v_m @ a, rtol=rtol, atol=atol)
      np.testing.assert_allclose(np.asarray(_vm_t(v_k, a)), v_k @ a.T, rtol=rtol, atol=atol)

      # Dynamic 2-D rank-1 contractions (M=1 and N=1, including 1x1 and strided slices)
      b_n1 = rng.normal(size=(k, 3)).astype(dtype)[:, :1]
      a_m1 = rng.normal(size=(3, k)).astype(dtype)[:1, :]
      np.testing.assert_allclose(np.asarray(_mm_2d(a, b_n1)), a @ b_n1, rtol=rtol, atol=atol)
      np.testing.assert_allclose(np.asarray(_mm_2d(a_m1, a.T)), a_m1 @ a.T, rtol=rtol, atol=atol)
      if k > 0:
        np.testing.assert_allclose(np.asarray(_mm_2d(a_m1, b_n1)), a_m1 @ b_n1, rtol=rtol, atol=atol)


def test_gemv_avoids_blas_thread_pool_churn(monkeypatch):
  """Large CPU GEMV dispatches directly to Parakeet's SIMD GEMV without toggling BLAS thread pools."""
  if blas.find() is None:
    pytest.skip("CPU BLAS unavailable")

  calls: list[int] = []
  cur = [16]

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

  rng = np.random.default_rng(725)
  a = rng.normal(size=(512, 512)).astype(np.float32)
  v = rng.normal(size=(512,)).astype(np.float32)

  with par.options(backend="multicore", num_threads=4, blas=True, device_threshold=1):
    for fn, args, ref in (
      (_mv_nt, (a, v), a @ v),
      (_mv_t, (a, v), a.T @ v),
      (_vm_nt, (v, a), v @ a),
      (_vm_t, (v, a), v @ a.T),
    ):
      assert "@gemm(" in str(fn.specialize(*args).ir)
      np.testing.assert_allclose(np.asarray(fn(*args)), ref, rtol=1e-4, atol=1e-5)

  assert calls == []
  assert cur[0] == 16
  assert ctrl[2] == ctrl[3] == 0


def test_1d_broadcast_reduction_interchanges_general_combiners():
  """1-D reductions with a broadcast vector load interchange for general combiners (sum, tropical max, v @ A)."""
  rng = np.random.default_rng(726)
  w = rng.normal(size=(256,)).astype(np.float32)
  x = rng.normal(size=(256, 384)).astype(np.float32)

  with par.options(backend="multicore", num_threads=4, blas=False, device_threshold=1):
    for fn, ref in (
      (_vm_nt, w @ x),
      (_weighted_col_sum, np.sum(w[:, None] * x, axis=0)),
      (_tropical_col_max, np.max(w[:, None] + x, axis=0)),
    ):
      spec = fn.specialize(w, x)
      ir_txt = str(spec.ir)
      assert "ntiles_" in ir_txt and "tstride_" in ir_txt, f"Expected interchanged L1 tiles for {fn.fn.__name__}"
      np.testing.assert_allclose(np.asarray(fn(w, x)), ref, rtol=1e-4, atol=1e-5)
