"""Tests for same-lane row-pipeline overwrite fusion, unit-reduce unrolling, and LayerNorm backward fusion."""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.ptx import bundle_ptx_module, emit_ptx_entry_body, verify_ptx
from parakeet.syntax import ir

pytestmark = pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires a POSIX C++ toolchain")


def _layernorm_loss(x, gamma, beta, dy):
  mu = np.mean(x, axis=-1, keepdims=True)
  xc = x - mu
  var = np.mean(xc * xc, axis=-1, keepdims=True)
  y = (xc / np.sqrt(var + np.float32(1e-5))) * gamma + beta
  return np.sum(y * dy)


def test_layernorm_backward_fuses_into_single_two_stage_warp_reduce(monkeypatch):
  """LayerNorm backward collapses its two row reductions, unit-axis scale, and dx map
  into a single 2-stage WarpRowReducePlan with trailing epilogue and valid Direct PTX."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(42)
  x = rng.standard_normal((8, 32, 128)).astype(np.float32)
  gamma = rng.standard_normal((128,)).astype(np.float32)
  beta = rng.standard_normal((128,)).astype(np.float32)
  dy = rng.standard_normal((8, 32, 128)).astype(np.float32)

  vg = par.value_and_grad(_layernorm_loss, wrt=(0, 1, 2))

  @par.jit
  def compiled_vg(x_, g_, b_, dy_):
    return vg(x_, g_, b_, dy_)

  with par.options(backend="c", verify=True):
    loss_cpu, grads_cpu = compiled_vg(x, gamma, beta, dy)

  with par.options(backend="cuda", device_threshold=1, verify=True, tensor_cores=False):
    spec = compiled_vg.specialize(x, gamma, beta, dy)
    loss_gpu, grads_gpu = compiled_vg(x, gamma, beta, dy)

  np.testing.assert_allclose(float(loss_gpu), float(loss_cpu), rtol=1e-5, atol=1e-5)
  for gg, gc in zip(grads_gpu, grads_cpu, strict=True):
    np.testing.assert_allclose(gg, gc, rtol=1e-4, atol=1e-4)

  warp_loops = [s for s in ir.walk_stmts(spec.function.body) if isinstance(s, ir.ParLoop) and s.warp_reduce is not None]
  fused_bwd = [s for s in warp_loops if len(s.warp_reduce.stages) >= 2 and s.warp_reduce.epilogue is not None]
  assert fused_bwd, "expected LayerNorm backward to fuse into a 2-stage WarpRowReducePlan with epilogue"

  planner = par.api.get_backend("cuda").device().planner()
  for idx, ki in enumerate(spec.module.kernels):
    if ki.loop.warp_reduce is not None:
      kp = planner.generate(ki.loop, ki.free)
      body = emit_ptx_entry_body(kp, f"wr_{idx}", arch="sm_80")
      assert body is not None
      verify_ptx(bundle_ptx_module([body]))


def test_row_pipeline_escaping_intermediate_preserves_write_through(monkeypatch):
  """When a row-pipeline intermediate is returned to the caller, fusion must retain its write-through store."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(9)
  x = rng.standard_normal((16, 64)).astype(np.float32)

  @par.jit
  def fn(a):
    m = np.mean(a, axis=-1, keepdims=True)
    xc = a - m
    v = np.mean(xc * xc, axis=-1, keepdims=True)
    y = xc / np.sqrt(v + np.float32(1e-5))
    return y, m

  with par.options(backend="c", verify=True):
    y_cpu, m_cpu = fn(x)
  with par.options(backend="cuda", device_threshold=1, verify=True, tensor_cores=False):
    y_gpu, m_gpu = fn(x)

  np.testing.assert_allclose(y_gpu, y_cpu, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(m_gpu, m_cpu, rtol=1e-5, atol=1e-5)
