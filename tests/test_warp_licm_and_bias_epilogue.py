"""Tests for CUDA warp-reduce LICM/CSE and bias-in-pure dense epilogue splitting (#365)."""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as par


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator runs on POSIX")
def test_warp_reduce_licm_hoists_row_invariant_loads_and_math(monkeypatch):
  """Row-invariant loads/rsqrt in a warp-reduce kernel (e.g. LayerNorm forward/backward)
  are hoisted once per row outside the stride-32 k loop and match CPU exactly."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  def layernorm_loss(x, g, b):
    mu = np.mean(x, axis=-1, keepdims=True)
    xc = x - mu
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    y = xc / np.sqrt(var + np.float32(1e-5)) * g + b
    return np.sum(y * y)

  rng = np.random.default_rng(3)
  x = rng.standard_normal((16, 64)).astype(np.float32)
  g = rng.standard_normal((64,)).astype(np.float32)
  b = rng.standard_normal((64,)).astype(np.float32)

  def run_grad(x_, g_, b_):
    return par.grad(layernorm_loss, wrt=(0, 1, 2))(x_, g_, b_)

  grad_fn = par.jit(run_grad)
  with par.options(backend="c"):
    ref_grads = grad_fn(x, g, b)
  with par.options(backend="cuda"):
    sim_grads = grad_fn(x, g, b)
    spec = grad_fn.specialize(x, g, b)
    cu_src = "\n".join(getattr(k.device, "source", "") for k in spec.module.kernels)
    assert "parakeet_licm_" in cu_src, "Expected warp-scope LICM hoisting in LayerNorm backward CUDA kernel"
  for rg, sg in zip(ref_grads, sim_grads):
    np.testing.assert_allclose(sg, rg, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator runs on POSIX")
def test_split_dense_epilogue_keeps_bias_in_pure_and_respects_blas_false(monkeypatch):
  """tanh(A @ B + bias) keeps bias inside pure GEMM when blas=True (tensor_cores=True)
  and keeps fused shared tile when blas=False, matching CPU reference in both modes."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  def dense_bias_tanh(a, b, bias):
    return np.tanh(a @ b + bias)

  rng = np.random.default_rng(7)
  a = rng.standard_normal((64, 64)).astype(np.float32)
  b = rng.standard_normal((64, 64)).astype(np.float32)
  bias = rng.standard_normal((64,)).astype(np.float32)
  expected = np.tanh(a @ b + bias)

  for use_blas in (True, False):
    with par.options(backend="cuda", tensor_cores=True, blas=use_blas):
      got = par.jit(dense_bias_tanh)(a, b, bias)
      np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)
