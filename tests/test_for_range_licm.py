"""Tests for lowered ForRange LICM and expression CSE (parakeet/transforms/licm.py)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.ndtypes import BufType, Float32, Int64
from parakeet.syntax import ir
from parakeet.syntax.ops import ONE, ZERO
from parakeet.transforms.licm import hoist_for_range_invariants


def test_licm_hoists_sqrt_and_mean_in_layernorm_fwd_and_bwd():
  """LayerNorm forward and VJP backward must hoist row-invariant sqrtf/div out
  of inner feature loops and match finite-difference gradients."""

  def ln_loss(params):
    x, gamma, beta = params
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    y = ((x - mean) / np.sqrt(var + np.float32(1e-5))) * gamma + beta
    return np.sum(y * y)

  @par.jit(backend="multicore")
  def val_and_grad(params):
    return par.value_and_grad(ln_loss)(params)

  rng = np.random.default_rng(123)
  x = rng.standard_normal((16, 64)).astype(np.float32)
  gamma = rng.standard_normal((64,)).astype(np.float32)
  beta = rng.standard_normal((64,)).astype(np.float32)

  val, (gx, gg, gb) = val_and_grad((x, gamma, beta))
  # Reference forward
  mean = np.mean(x, axis=-1, keepdims=True)
  var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
  y = ((x - mean) / np.sqrt(var + np.float32(1e-5))) * gamma + beta
  np.testing.assert_allclose(val, np.sum(y * y), rtol=1e-4, atol=1e-4)

  # Float64 finite-difference reference check (avoids float32 cancellation in sum(y*y))
  def _ref_loss_f64(xv, gv, bv):
    x64, g64, b64 = xv.astype(np.float64), gv.astype(np.float64), bv.astype(np.float64)
    m64 = np.mean(x64, axis=-1, keepdims=True)
    v64 = np.mean((x64 - m64) ** 2, axis=-1, keepdims=True)
    y64 = ((x64 - m64) / np.sqrt(v64 + 1e-5)) * g64 + b64
    return float(np.sum(y64 * y64))

  eps = 1e-5
  for r, c in ((0, 0), (3, 17), (15, 63)):
    xp = x.astype(np.float64)
    xm = x.astype(np.float64)
    xp[r, c] += eps
    xm[r, c] -= eps
    fd = (_ref_loss_f64(xp, gamma, beta) - _ref_loss_f64(xm, gamma, beta)) / (2 * eps)
    np.testing.assert_allclose(float(gx[r, c]), fd, rtol=1e-3, atol=1e-3)
  for c in (0, 19, 63):
    gp = gamma.astype(np.float64)
    gm = gamma.astype(np.float64)
    gp[c] += eps
    gm[c] -= eps
    fd = (_ref_loss_f64(x, gp, beta) - _ref_loss_f64(x, gm, beta)) / (2 * eps)
    np.testing.assert_allclose(float(gg[c]), fd, rtol=1e-3, atol=1e-3)

  spec = val_and_grad.specialize((x, gamma, beta))
  src = spec.source
  # Verify LICM hoisted sqrtf(...) into licm_* scalar preheaders outside inner row loops.
  hoisted_sqrts = [line for line in src.splitlines() if "licm_" in line and "sqrtf(" in line]
  assert len(hoisted_sqrts) >= 2, f"Expected >=2 hoisted sqrtf preheaders, got:\n{hoisted_sqrts}"


def test_licm_general_user_transcendental_and_empty_slices():
  """Arbitrary user-defined row-invariant float expressions hoist cleanly and
  handle zero-trip (empty) slices without speculative OOB reads."""

  @par.jit(backend="multicore")
  def custom_row_scale(x, s, b):
    # General user payload: row-invariant exp(s) + tanh(b) broadcast across columns.
    return x / (np.exp(s[:, None]) + np.float32(1.0)) + np.tanh(b[:, None])

  rng = np.random.default_rng(9)
  for shape in ((12, 37), (1, 1), (4, 0), (0, 8)):
    x = rng.standard_normal(shape).astype(np.float32)
    s = rng.uniform(-1.0, 1.0, size=(shape[0],)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=(shape[0],)).astype(np.float32)
    out = custom_row_scale(x, s, b)
    ref = x / (np.exp(s[:, None]) + np.float32(1.0)) + np.tanh(b[:, None])
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)

  spec = custom_row_scale.specialize(
    np.ones((12, 37), np.float32), np.ones((12,), np.float32), np.ones((12,), np.float32)
  )
  assert "licm_" in spec.source


def test_licm_soundness_rejects_aliased_param_load_and_conditional_select_load():
  """Soundness checks:
  1. Never hoist a load from an external non-disjoint ArrayParam when another
     external ArrayParam is written inside the loop (possible aliasing).
  2. Never hoist a conditional Load out of a select branch without an
     unconditional matching-size proof."""
  a_buf = ir.Var("a", BufType(Float32))
  b_buf = ir.Var("b", BufType(Float32))
  a_off = ir.Var("a_off", Int64)
  b_off = ir.Var("b_off", Int64)
  n_v = ir.Var("n", Int64)
  idx_v = ir.Var("idx", Int64)
  j_v = ir.Var("j", Int64)
  val_v = ir.Var("val", Float32)
  loop_scope = ir.Scope("loop")
  fn_scope = ir.Scope("function")

  # Case 1: writes to a_buf (non-disjoint param), reads b_buf[0] (non-disjoint param)
  loop1 = ir.ForRange(
    j_v,
    ZERO,
    n_v,
    ONE,
    [
      ir.Assign(val_v, ir.Prim("sqrt", (ir.Load(b_buf, ZERO),), Float32)),
      ir.Store(a_buf, j_v, val_v),
    ],
    loop_scope,
  )
  fn1 = ir.Function(
    name="aliased_params",
    params=[
      ir.ArrayParam(a_buf, a_off, (n_v,), None, writes=True, disjoint=False),
      ir.ArrayParam(b_buf, b_off, (n_v,), None, writes=False, disjoint=False),
    ],
    body=[loop1],
    results=[],
    scope=fn_scope,
  )
  hoist_for_range_invariants(fn1)
  # Nothing should be hoisted because b_buf may alias a_buf!
  assert len(fn1.body) == 1 and fn1.body[0] is loop1

  # Case 2: conditional select load b_buf[idx] with no unconditional load of b_buf
  out_buf = ir.Var("out", BufType(Float32))
  loop2 = ir.ForRange(
    j_v,
    ZERO,
    n_v,
    ONE,
    [
      ir.Assign(
        val_v,
        ir.Prim(
          "select",
          (
            ir.Prim("lt", (idx_v, n_v), ir.Bool),
            ir.Prim("sqrt", (ir.Load(b_buf, idx_v),), Float32),
            ir.Const(0.0, Float32),
          ),
          Float32,
        ),
      ),
      ir.Store(out_buf, j_v, val_v),
    ],
    ir.Scope("loop"),
  )
  fn2 = ir.Function(
    name="cond_select_load",
    params=[
      ir.ArrayParam(b_buf, b_off, (n_v,), None, writes=False, disjoint=True),
      idx_v,
    ],
    body=[ir.Alloc(out_buf, n_v), loop2],
    results=[ir.ArrayResult(out_buf, ZERO, (n_v,), (ONE,), Float32)],
    scope=ir.Scope("function"),
  )
  hoist_for_range_invariants(fn2)
  # The conditional load b_buf[idx] must NOT be hoisted out of select!
  assert len(fn2.body) == 2 and fn2.body[1] is loop2


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX")
def test_licm_preserves_gpu_grid_stride_maps(monkeypatch):
  """On GPU, LICM must preserve outer grid-stride map ParLoops for match_grid_stride_map."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import match_grid_stride_map

  @par.jit
  def row_norm_map(x, s):
    return x / np.sqrt(s[:, None] + np.float32(1e-5))

  rng = np.random.default_rng(5)
  x = rng.standard_normal((16, 32)).astype(np.float32)
  s = np.abs(rng.standard_normal((16,)).astype(np.float32))
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    out = row_norm_map(x, s)
    np.testing.assert_allclose(np.asarray(out), x / np.sqrt(s[:, None] + np.float32(1e-5)), rtol=1e-4, atol=1e-4)
    spec = row_norm_map.specialize(x, s)
    map_loops = [st for st in ir.walk_stmts(spec.function.body) if isinstance(st, ir.ParLoop) and st.kind == "map"]
    assert map_loops and all(match_grid_stride_map(pl) is not None for pl in map_loops)
