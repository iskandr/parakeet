"""Regression tests for _VJPBuilder._vjp_map bound reuse and dense epilogue splitting."""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as par
from parakeet.syntax import ir


def test_vjp_map_reuses_saved_tanh_output():
  """VJP of a 2-layer MLP reuses the saved tanh activation instead of recomputing tanh."""

  @par.jit
  def mlp_loss_and_grad(x, w1, b1, w2, b2):
    def f(params):
      x_, w1_, b1_, w2_, b2_ = params
      h = np.tanh(x_ @ w1_ + b1_)
      y = h @ w2_ + b2_
      return np.sum(y * y * 0.5)

    return par.value_and_grad(f)((x, w1, b1, w2, b2))

  rng = np.random.default_rng(7)
  x = rng.standard_normal((16, 32)).astype(np.float32) * 0.3
  w1 = rng.standard_normal((32, 24)).astype(np.float32) * 0.3
  b1 = rng.standard_normal((24,)).astype(np.float32) * 0.1
  w2 = rng.standard_normal((24, 12)).astype(np.float32) * 0.3
  b2 = rng.standard_normal((12,)).astype(np.float32) * 0.1

  h = np.tanh(x @ w1 + b1)
  y = h @ w2 + b2
  ref_loss = float(np.sum(y * y * 0.5))
  dy = y
  ref_dw2 = h.T @ dy
  ref_db2 = np.sum(dy, axis=0)
  dh = dy @ w2.T
  dz = dh * (1.0 - h * h)
  ref_dx = dz @ w1.T
  ref_dw1 = x.T @ dz
  ref_db1 = np.sum(dz, axis=0)

  for backend in ("c", "multicore"):
    with par.options(backend=backend, verify=True):
      val, (dx, dw1, db1, dw2, db2) = mlp_loss_and_grad(x, w1, b1, w2, b2)
      assert np.allclose(val, ref_loss, rtol=1e-4, atol=1e-5)
      assert np.allclose(dx, ref_dx, rtol=1e-4, atol=1e-4)
      assert np.allclose(dw1, ref_dw1, rtol=1e-4, atol=1e-4)
      assert np.allclose(db1, ref_db1, rtol=1e-4, atol=1e-4)
      assert np.allclose(dw2, ref_dw2, rtol=1e-4, atol=1e-4)
      assert np.allclose(db2, ref_db2, rtol=1e-4, atol=1e-4)

  # Verify the lowered IR computes tanh only once (primal), not again in backward.
  # (Checking lowered IR rather than C text avoids false positives when outer-SIMD
  # strip-mining emits a main vector strip and a scalar tail for the same primal loop.)
  with par.options(backend="c", tiling=False, verify=True):
    spec = mlp_loss_and_grad.specialize(x, w1, b1, w2, b2)
    tanh_count = spec.ir.count("tanh(")
    assert tanh_count == 1, f"Expected backward to reuse saved tanh output, got {tanh_count} tanh ops in IR"


def test_monoid_bwd_scalar_reduce_post_hoist_scope():
  """Scalar-reduce epilogue fusion defers hoist statements that depend on the scalar result."""

  @par.jit
  def loss_and_grad(x, w, b):
    def f(params):
      x_, w_, b_ = params
      h = np.tanh(x_ @ w_ + b_)
      return np.sum(h * h * 0.5)

    return par.value_and_grad(f)((x, w, b))

  rng = np.random.default_rng(19)
  x = rng.standard_normal((16, 32)).astype(np.float32) * 0.3
  w = rng.standard_normal((32, 24)).astype(np.float32) * 0.3
  b = rng.standard_normal((24,)).astype(np.float32) * 0.1

  h = np.tanh(x @ w + b)
  ref_loss = float(np.sum(h * h * 0.5))
  dz = h * (1.0 - h * h)
  ref_dx = dz @ w.T
  ref_dw = x.T @ dz
  ref_db = np.sum(dz, axis=0)

  for backend in ("c", "multicore"):
    with par.options(backend=backend, verify=True):
      val, (dx, dw, db) = loss_and_grad(x, w, b)
      assert np.allclose(val, ref_loss, rtol=1e-4, atol=1e-5)
      assert np.allclose(dx, ref_dx, rtol=1e-4, atol=1e-4)
      assert np.allclose(dw, ref_dw, rtol=1e-4, atol=1e-4)
      assert np.allclose(db, ref_db, rtol=1e-4, atol=1e-4)


def test_vjp_map_reuses_saved_exp_and_custom_activation():
  """General user-defined nonlinear activations (exp, sigmoid-like) stay exact under bound reuse."""

  @par.jit
  def loss_and_grad(x, w):
    def f(params):
      x_, w_ = params
      z = x_ @ w_
      e = np.exp(z * 0.25)
      s = e / (1.0 + e)
      return np.sum(s * np.tanh(z))

    return par.value_and_grad(f)((x, w))

  rng = np.random.default_rng(11)
  x = rng.standard_normal((8, 12)).astype(np.float32) * 0.5
  w = rng.standard_normal((12, 10)).astype(np.float32) * 0.5

  val, (dx, dw) = loss_and_grad(x, w)
  eps = 1e-3
  for i in range(3):
    for j in range(3):
      xp = x.copy()
      xm = x.copy()
      xp[i, j] += eps
      xm[i, j] -= eps
      vp, _ = loss_and_grad(xp, w)
      vm, _ = loss_and_grad(xm, w)
      fd = (float(vp) - float(vm)) / (2 * eps)
      assert np.isclose(dx[i, j], fd, rtol=2e-2, atol=2e-3)


@pytest.mark.skipif(os.name == "nt", reason="CUDA simulator is POSIX-only")
def test_split_dense_epilogue_respects_blas_flag(monkeypatch):
  """Dynamic dense GEMM + nonlinear epilogue splits only when blas=True, keeping blas=False fused."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def mlp_act(x, w, b):
    return np.tanh(x @ w + b)

  rng = np.random.default_rng(3)
  x = rng.standard_normal((16, 32)).astype(np.float32)
  w = rng.standard_normal((32, 24)).astype(np.float32)
  b = rng.standard_normal((24,)).astype(np.float32)
  ref = np.tanh(x @ w + b)

  for blas_flag in (True, False):
    with par.options(
      backend="cuda",
      device_threshold=1,
      device_fallback="error",
      verify=True,
      tensor_cores=True,
      shape_specialization=False,
      blas=blas_flag,
    ):
      out = mlp_act(x, w, b)
      assert np.allclose(np.asarray(out), ref, rtol=1e-4, atol=1e-4)
      spec = mlp_act.specialize(x, w, b)
      has_split = any(
        isinstance(t, ir.Alloc) and t.var.name.startswith("contraction_values")
        for t in ir.walk_stmts(spec.function.body)
      )
      if blas_flag:
        assert has_split, "Expected dynamic dense GEMM + nonlinear epilogue to split when blas=True"
      else:
        assert not has_split, "Expected dynamic dense GEMM + nonlinear epilogue to remain fused when blas=False"
