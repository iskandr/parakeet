"""Tests for CUDA FP32 (tensor_cores=False) dense contraction nonlinear epilogue splitting."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.syntax import ir


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulation requires POSIX")
def test_cuda_fp32_splits_nonlinear_epilogue_and_keeps_pure_bias_fused(monkeypatch):
  """Under tensor_cores=False and blas=True, large/dynamic dense contractions with
  arbitrary nonlinear epilogues split so cuBLASLt FP32 handles the contraction,
  while pure additive bias stays a single fused cuBLASLt FP32+bias call."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def mlp_tanh(x, w, b):
    return np.tanh(x @ w + b)

  @par.jit
  def mlp_custom(x, w, b):
    z = x @ w + b
    return z / (1.0 + np.abs(z))

  @par.jit
  def dense_bias_only(x, w, b):
    return x @ w + b

  rng = np.random.default_rng(7)
  x = rng.standard_normal((16, 32)).astype(np.float32)
  w = rng.standard_normal((32, 24)).astype(np.float32)
  b = rng.standard_normal((24,)).astype(np.float32)

  with par.options(
    backend="cuda",
    device_threshold=1,
    device_fallback="error",
    verify=True,
    tensor_cores=False,
    shape_specialization=False,
    blas=True,
  ):
    for fn, ref in (
      (mlp_tanh, np.tanh(x @ w + b)),
      (mlp_custom, (x @ w + b) / (1.0 + np.abs(x @ w + b))),
    ):
      out = fn(x, w, b)
      np.testing.assert_allclose(np.asarray(out), ref, rtol=1e-4, atol=1e-4)
      spec = fn.specialize(x, w, b)
      has_split = any(
        isinstance(t, ir.Alloc) and t.var.name.startswith("contraction_values")
        for t in ir.walk_stmts(spec.function.body)
      )
      assert has_split, f"Expected {fn.fn.__name__} to split nonlinear epilogue under FP32 blas=True"

    # Pure additive bias must stay unsplit so cuBLASLt FP32 fuses bias directly.
    out_bias = dense_bias_only(x, w, b)
    np.testing.assert_allclose(np.asarray(out_bias), x @ w + b, rtol=1e-4, atol=1e-4)
    spec_bias = dense_bias_only.specialize(x, w, b)
    has_split_bias = any(
      isinstance(t, ir.Alloc) and t.var.name.startswith("contraction_values")
      for t in ir.walk_stmts(spec_bias.function.body)
    )
    assert not has_split_bias, "Expected pure additive bias to stay fused in cuBLASLt FP32"


@pytest.mark.skipif(os.name == "nt", reason="CUDA simulator is POSIX-only")
def test_cuda_fp32_split_respects_blas_false_and_small_static_shapes(monkeypatch):
  """Under blas=False or statically tiny shapes, FP32 contractions stay fused."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def mlp_tanh(x, w, b):
    return np.tanh(x @ w + b)

  rng = np.random.default_rng(11)
  x = rng.standard_normal((16, 32)).astype(np.float32)
  w = rng.standard_normal((32, 24)).astype(np.float32)
  b = rng.standard_normal((24,)).astype(np.float32)
  ref = np.tanh(x @ w + b)

  # blas=False keeps compiled FP32 tile fused.
  with par.options(
    backend="cuda",
    device_threshold=1,
    device_fallback="error",
    verify=True,
    tensor_cores=False,
    shape_specialization=False,
    blas=False,
  ):
    out = mlp_tanh(x, w, b)
    np.testing.assert_allclose(np.asarray(out), ref, rtol=1e-4, atol=1e-4)
    spec = mlp_tanh.specialize(x, w, b)
    assert not any(
      isinstance(t, ir.Alloc) and t.var.name.startswith("contraction_values") for t in ir.walk_stmts(spec.function.body)
    )

  # Statically tiny bound shape (8x8) stays fused even when blas=True.
  xs = np.ones((8, 8), np.float32)
  ws = np.ones((8, 8), np.float32)
  bs = np.ones((8,), np.float32)
  with par.options(backend="cuda", device_threshold=1, tensor_cores=False, blas=True, verify=True):
    bound = mlp_tanh.bind(xs, ws, bs)
    spec_small = next(c.cell_contents for c in bound.__closure__ if isinstance(c.cell_contents, par.api.Specialization))
    assert not any(
      isinstance(t, ir.Alloc) and t.var.name.startswith("contraction_values")
      for t in ir.walk_stmts(spec_small.function.body)
    )
    np.testing.assert_allclose(np.asarray(bound()), np.tanh(xs @ ws + bs), rtol=1e-4, atol=1e-4)
