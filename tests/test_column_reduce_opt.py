"""Tests for GPU column-reduce 1D/ND planning, contiguous row-chunk unrolling, and PTX approx rsqrt."""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.ptx import bundle_ptx_module, emit_ptx_entry_body, verify_ptx
from parakeet.syntax import ir

pytestmark = pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires a POSIX C++ toolchain")


@pytest.mark.parametrize("m,n", [(17, 13), (73, 37), (512, 192)])
def test_2d_column_reduce_plans_and_verifies_ptx(monkeypatch, m, n):
  """2-D (M, N) -> (N,) column reductions now match ColumnReducePlan and emit valid 4x-unrolled PTX."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(m * 100 + n)
  x = rng.standard_normal((m, n)).astype(np.float32)

  @par.jit
  def col_sum(a):
    return np.sum(a, axis=0)

  with par.options(backend="cuda", device_threshold=1, verify=True, tensor_cores=False):
    spec = col_sum.specialize(x)
    got = col_sum(x)

  np.testing.assert_allclose(got, np.sum(x, axis=0), rtol=1e-5, atol=1e-5)
  col_loops = [
    s for s in ir.walk_stmts(spec.function.body) if isinstance(s, ir.ParLoop) and s.column_reduce is not None
  ]
  assert col_loops, "expected 2-D column reduction to attach ColumnReducePlan"
  assert len(col_loops[0].column_reduce.reduce.shape) == 1

  planner = par.api.get_backend("cuda").device().planner()
  for idx, ki in enumerate(spec.module.kernels):
    if ki.loop.column_reduce is not None:
      kp = planner.generate(ki.loop, ki.free)
      body = emit_ptx_entry_body(kp, f"col_{idx}", arch="sm_80")
      assert body is not None
      verify_ptx(bundle_ptx_module([body]))
      assert "L_col_uh" in body, "expected 4x-unrolled column-reduce main loop in PTX"


def test_ptx_approx_math_emits_rsqrt_for_div_sqrt(monkeypatch):
  """approx_math=True emits rsqrt.approx.f32 for a / sqrt(x) (including across Assign); approx_math=False stays exact."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(7)
  x = rng.standard_normal((64, 128)).astype(np.float32)
  v = (rng.uniform(0.5, 2.0, size=(64, 1))).astype(np.float32)

  @par.jit
  def norm_col_sum(a, var):
    inv = np.sqrt(var + np.float32(1e-5))
    return np.sum(a / inv, axis=0)

  with par.options(backend="cuda", device_threshold=1, verify=True, tensor_cores=False):
    spec = norm_col_sum.specialize(x, v)
    got = norm_col_sum(x, v)

  np.testing.assert_allclose(got, np.sum(x / np.sqrt(v + np.float32(1e-5)), axis=0), rtol=1e-5, atol=1e-5)
  planner = par.api.get_backend("cuda").device().planner()
  col_ki = next(ki for ki in spec.module.kernels if ki.loop.column_reduce is not None)
  kp = planner.generate(col_ki.loop, col_ki.free)

  kp.extra["approx_math"] = False
  ptx_exact = emit_ptx_entry_body(kp, "k_exact", arch="sm_80")
  assert ptx_exact is not None
  verify_ptx(bundle_ptx_module([ptx_exact]))
  assert "rsqrt.approx.f32" not in ptx_exact
  assert "sqrt.rn.f32" in ptx_exact

  kp.extra["approx_math"] = True
  ptx_approx = emit_ptx_entry_body(kp, "k_approx", arch="sm_80")
  assert ptx_approx is not None
  verify_ptx(bundle_ptx_module([ptx_approx]))
  assert "rsqrt.approx.f32" in ptx_approx
