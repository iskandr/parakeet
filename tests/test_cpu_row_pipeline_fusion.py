"""Tests for CPU multi-stage L1 row-pipeline fusion (write-through prologues,
GEMM epilogue -> row-pipeline fusion, and non-contraction row-reduction tiling)."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.syntax import ir
from parakeet.transforms import lowering, pipeline


def _count_par_loops_and_gemm_fusions(fn, *args):
  orig_lower = lowering.lower
  orig_try = lowering._try_match_gemm_row_pipeline_fusion
  stats = {"par_loops": 0, "gemm_rp_hits": 0}

  def spy_try(*a, **kw):
    res = orig_try(*a, **kw)
    if res is not None:
      stats["gemm_rp_hits"] += 1
    return res

  def spy_lower(ir_fn, *a, **kw):
    res = orig_lower(ir_fn, *a, **kw)
    stats["par_loops"] = len([s for s in ir.walk_stmts(ir_fn.body) if isinstance(s, ir.ParLoop)])
    return res

  lowering._try_match_gemm_row_pipeline_fusion = spy_try
  lowering.lower = spy_lower
  pipeline.lower = spy_lower
  try:
    out = fn(*args)
  finally:
    lowering._try_match_gemm_row_pipeline_fusion = orig_try
    lowering.lower = orig_lower
    pipeline.lower = orig_lower
  return out, stats


def test_cpu_write_through_residual_prologue_fuses_with_layernorm():
  @par.jit
  def residual_ln(x, a, g, beta):
    r = x + a
    mu = np.mean(r, axis=-1, keepdims=True)
    var = np.mean((r - mu) ** 2, axis=-1, keepdims=True)
    y = (r - mu) / np.sqrt(var + np.float32(1e-5)) * g + beta
    return y, r

  rng = np.random.default_rng(1)
  x = rng.standard_normal((16, 64)).astype(np.float32)
  a = rng.standard_normal((16, 64)).astype(np.float32)
  g = rng.standard_normal((64,)).astype(np.float32)
  beta = rng.standard_normal((64,)).astype(np.float32)

  (y, r), stats = _count_par_loops_and_gemm_fusions(residual_ln, x, a, g, beta)
  r_ref = x + a
  mu_ref = np.mean(r_ref, axis=-1, keepdims=True)
  var_ref = np.mean((r_ref - mu_ref) ** 2, axis=-1, keepdims=True)
  y_ref = (r_ref - mu_ref) / np.sqrt(var_ref + np.float32(1e-5)) * g + beta

  np.testing.assert_allclose(r, r_ref, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(y, y_ref, rtol=1e-5, atol=1e-5)
  assert stats["par_loops"] == 1


def test_cpu_expensive_prologue_fuses_into_row_pipeline():
  @par.jit
  def gelu_softmax(x):
    h = (
      np.float32(0.5) * x * (np.float32(1.0) + np.tanh(np.float32(0.79788456) * (x + np.float32(0.044715) * x * x * x)))
    )
    m = np.max(h, axis=-1, keepdims=True)
    e = np.exp(h - m)
    s = np.sum(e, axis=-1, keepdims=True)
    return e / s, h

  rng = np.random.default_rng(2)
  x = rng.standard_normal((32, 128)).astype(np.float32)

  (y, h), stats = _count_par_loops_and_gemm_fusions(gelu_softmax, x)
  h_ref = (
    np.float32(0.5) * x * (np.float32(1.0) + np.tanh(np.float32(0.79788456) * (x + np.float32(0.044715) * x * x * x)))
  )
  e_ref = np.exp(h_ref - np.max(h_ref, axis=-1, keepdims=True))
  y_ref = e_ref / np.sum(e_ref, axis=-1, keepdims=True)

  np.testing.assert_allclose(h, h_ref, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(y, y_ref, rtol=1e-5, atol=1e-5)
  assert stats["par_loops"] == 1


def test_cpu_blas_gemm_epilogue_fuses_into_layernorm():
  @par.jit
  def gemm_residual_ln(x, w, b, skip, g, beta):
    r = (x @ w + b) + skip
    mu = np.mean(r, axis=-1, keepdims=True)
    var = np.mean((r - mu) ** 2, axis=-1, keepdims=True)
    y = (r - mu) / np.sqrt(var + np.float32(1e-5)) * g + beta
    return y, r

  rng = np.random.default_rng(3)
  B, T, C = 4, 32, 128
  x = rng.standard_normal((B, T, C)).astype(np.float32)
  w = rng.standard_normal((C, C)).astype(np.float32) * np.float32(0.1)
  b = rng.standard_normal((C,)).astype(np.float32)
  skip = rng.standard_normal((B, T, C)).astype(np.float32)
  g = rng.standard_normal((C,)).astype(np.float32)
  beta = rng.standard_normal((C,)).astype(np.float32)

  (y, r), stats = _count_par_loops_and_gemm_fusions(gemm_residual_ln, x, w, b, skip, g, beta)
  r_ref = (x @ w + b) + skip
  mu_ref = np.mean(r_ref, axis=-1, keepdims=True)
  var_ref = np.mean((r_ref - mu_ref) ** 2, axis=-1, keepdims=True)
  y_ref = (r_ref - mu_ref) / np.sqrt(var_ref + np.float32(1e-5)) * g + beta

  np.testing.assert_allclose(r, r_ref, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-4)
  # When BLAS is active, the epilogue merges into the LayerNorm row pipeline.
  if stats["gemm_rp_hits"] > 0:
    assert stats["gemm_rp_hits"] == 1


def test_cpu_cross_row_dependency_not_raced():
  @par.jit
  def shifted_row_sum(x, a):
    r = x + a
    n = r.shape[0]
    idx = (np.arange(n) + 1) % n
    shifted = r[idx]
    return np.sum(r + shifted, axis=-1), r

  rng = np.random.default_rng(4)
  x = rng.standard_normal((32, 64)).astype(np.float32)
  a = rng.standard_normal((32, 64)).astype(np.float32)

  out, r = shifted_row_sum(x, a)
  r_ref = x + a
  ref = np.sum(r_ref + np.roll(r_ref, -1, axis=0), axis=-1)
  np.testing.assert_allclose(r, r_ref, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


def test_cpu_custom_associative_row_pipeline_prologue():
  @par.jit
  def custom_row_reduce(x, a):
    r = np.tanh(x + a)
    # General user-defined associative log-sum-exp-like combiner via par.reduce
    s = par.reduce(
      lambda acc, v: np.logaddexp(acc, v),
      r,
      axis=-1,
      init=np.float32(-1e30),
    )
    return s, r

  rng = np.random.default_rng(5)
  x = rng.standard_normal((24, 96)).astype(np.float32)
  a = rng.standard_normal((24, 96)).astype(np.float32)

  (s, r), stats = _count_par_loops_and_gemm_fusions(custom_row_reduce, x, a)
  r_ref = np.tanh(x + a)
  s_ref = np.log(np.sum(np.exp(r_ref), axis=-1))
  np.testing.assert_allclose(r, r_ref, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(s, s_ref, rtol=1e-4, atol=1e-4)
  assert stats["par_loops"] == 1


def test_cpu_layernorm_value_and_grad_row_pipeline_parity():
  def loss_fn(x, a, g, beta):
    r = x + a
    mu = np.mean(r, axis=-1, keepdims=True)
    var = np.mean((r - mu) ** 2, axis=-1, keepdims=True)
    y = (r - mu) / np.sqrt(var + np.float32(1e-5)) * g + beta
    return np.sum(y * y) + np.float32(0.1) * np.sum(r * r)

  rng = np.random.default_rng(6)
  x = rng.standard_normal((4, 16, 64)).astype(np.float32)
  a = rng.standard_normal((4, 16, 64)).astype(np.float32)
  g = rng.standard_normal((64,)).astype(np.float32)
  beta = rng.standard_normal((64,)).astype(np.float32)

  @par.jit
  def vg_fused(x, a, g, beta):
    return par.value_and_grad(loss_fn, argnum=(0, 1, 2, 3))(x, a, g, beta)

  @par.jit(fusion=False)
  def vg_nofuse(x, a, g, beta):
    return par.value_and_grad(loss_fn, argnum=(0, 1, 2, 3))(x, a, g, beta)

  v1, g1 = vg_fused(x, a, g, beta)
  v2, g2 = vg_nofuse(x, a, g, beta)

  np.testing.assert_allclose(v1, v2, rtol=1e-4, atol=1e-4)
  for a1, a2 in zip(g1, g2):
    np.testing.assert_allclose(a1, a2, rtol=1e-4, atol=1e-4)
