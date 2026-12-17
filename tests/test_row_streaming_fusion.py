"""Regression tests for single-pass CPU row-streaming producer + reduction fusion.

Covers fusing a 1-D row producer ``IndexMap(N)`` (e.g. ``X @ w -> elem``) with
downstream associative scalar ``IndexReduce(N)`` and column ``IndexMap(D)(IndexReduce(N))``
consumers (e.g. ``X.T @ diff`` + ``sum(diff)``) that share an input matrix into a
single L1-streaming chunked pass over ``0..N``.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

import parakeet as par
from examples.diverse_algorithms import logreg_train_fused_par, logreg_train_grad, logreg_train_manual


@par.jit
def _huber_grad_no_bias(X, y, w, delta):
  r = X @ w - y
  ar = np.abs(r)
  grad_r = np.where(ar <= delta, r, delta * np.where(r >= 0.0, 1.0, -1.0))
  return X.T @ grad_r


@par.jit
def _two_scalar_and_col_vjp(X, y, w, b):
  z = X @ w + b
  p = 1.0 / (1.0 + np.exp(-z))
  diff = p - y
  loss = np.sum(diff * diff)
  gb = np.sum(diff)
  gw = X.T @ (diff * np.abs(diff))
  return loss, gb, gw


@par.jit
def _non_identity_seed_stream(X, y, w):
  diff = X @ w - y
  s = par.reduce(lambda a, b: a + b, diff, init=10.0)
  gw = X.T @ diff
  return s, gw


@par.jit
def _custom_max_combiner_stream(X, y, w):
  diff = np.abs(X @ w - y)
  m_scalar = par.reduce(lambda a, b: np.maximum(a, b), diff, init=-1e30)

  def _col_max(j):
    return par.reduce(lambda a, b: np.maximum(a, b), X[:, j] * diff, init=-1e30)

  col_m = par.map(_col_max, np.arange(X.shape[1]))
  return m_scalar, col_m


@par.jit
def _non_assoc_stream_guard(X, y, w):
  diff = X @ w - y
  s = par.reduce(lambda a, b: 0.5 * a - b, diff, init=0.0)
  gw = X.T @ diff
  return s, gw


@par.jit
def _escaped_buf_guard(X, y, w):
  diff = X @ w - y
  gw = X.T @ diff
  return diff, gw


@pytest.mark.parametrize("backend", ["c", "multicore"])
@pytest.mark.parametrize("blas", [True, False])
def test_logreg_manual_and_grad_row_streaming_fusion(backend, blas):
  rng = np.random.default_rng(7)
  X = rng.standard_normal((1500, 32))
  y = (rng.random(1500) > 0.5).astype(np.float64)
  w_ref, b_ref = logreg_train_fused_par(X, y, 0.5, 1e-3, 4)

  with par.options(blas=blas):
    for fn in (logreg_train_manual, logreg_train_grad):
      w, b = fn(X, y, 0.5, 1e-3, 4, _backend=backend)
      np.testing.assert_allclose(w, w_ref, rtol=1e-10, atol=1e-10)
      np.testing.assert_allclose(b, b_ref, rtol=1e-10, atol=1e-10)
      spec_ir = fn.specialize(X, y, 0.5, 1e-3, 4, _backend=backend).ir
      assert "rs_strips_" in spec_ir and "rs_pc_" in spec_ir


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_general_user_payloads_and_multi_consumers(backend):
  rng = np.random.default_rng(13)
  X = rng.standard_normal((513, 24))
  y = rng.standard_normal(513)
  w = rng.standard_normal(24)

  # 1. Zero scalar consumers (Huber loss gradient, X @ w -> elem -> X.T @ diff).
  delta = 1.25
  r = X @ w - y
  ref_huber = X.T @ np.where(np.abs(r) <= delta, r, delta * np.where(r >= 0.0, 1.0, -1.0))
  got_huber = _huber_grad_no_bias(X, y, w, delta, _backend=backend)
  np.testing.assert_allclose(got_huber, ref_huber, rtol=1e-10, atol=1e-10)
  assert "rs_strips_" in _huber_grad_no_bias.specialize(X, y, w, delta, _backend=backend).ir

  # 2. Multiple scalar reductions + multi-read of diff in both R and C.
  b = 0.25
  p = 1.0 / (1.0 + np.exp(-(X @ w + b)))
  diff = p - y
  loss, gb, gw = _two_scalar_and_col_vjp(X, y, w, b, _backend=backend)
  np.testing.assert_allclose(loss, float(np.sum(diff * diff)), rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gb, float(np.sum(diff)), rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gw, X.T @ (diff * np.abs(diff)), rtol=1e-10, atol=1e-10)
  assert "rs_strips_" in _two_scalar_and_col_vjp.specialize(X, y, w, b, _backend=backend).ir

  # 3. Non-identity seed (init=10.0) must be applied ONCE, not once per strip!
  s_got, gw_got = _non_identity_seed_stream(X, y, w, _backend=backend)
  np.testing.assert_allclose(s_got, 10.0 + float(np.sum(X @ w - y)), rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gw_got, X.T @ (X @ w - y), rtol=1e-10, atol=1e-10)
  assert "rs_strips_" in _non_identity_seed_stream.specialize(X, y, w, _backend=backend).ir

  # 4. Non-add associative combiner (user max).
  d_abs = np.abs(X @ w - y)
  ms_got, cm_got = _custom_max_combiner_stream(X, y, w, _backend=backend)
  np.testing.assert_allclose(ms_got, float(np.max(d_abs)), rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(cm_got, np.max(X * d_abs[:, None], axis=0), rtol=1e-10, atol=1e-10)


def test_row_streaming_edge_shapes_and_soundness_guards():
  rng = np.random.default_rng(29)

  # Edge shapes: N=0, D=0, N=1, N=65 (65 % 64 == 1 tail strips), and D > ROW_STREAM_MAX_D fallback.
  for N, D in [(0, 8), (10, 0), (0, 0), (1, 12), (65, 16), (32, 4200)]:
    X = rng.standard_normal((N, D))
    y = rng.standard_normal(N)
    w = rng.standard_normal(D)
    ref = X.T @ (X @ w - y) if (N > 0 and D > 0) else np.zeros(D, dtype=np.float64)
    for bk in ("c", "multicore"):
      got = _huber_grad_no_bias(X, y, w, 1e9, _backend=bk)
      assert got.shape == (D,)
      np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-9)

  # Non-associative scalar reduction must NOT fuse and must preserve sequential semantics.
  X = rng.standard_normal((40, 8))
  y = rng.standard_normal(40)
  w = rng.standard_normal(8)
  diff = X @ w - y
  ref_s = 0.0
  for v in diff:
    ref_s = 0.5 * ref_s - float(v)
  for bk in ("c", "multicore"):
    s_got, gw_got = _non_assoc_stream_guard(X, y, w, _backend=bk)
    np.testing.assert_allclose(s_got, ref_s, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gw_got, X.T @ diff, rtol=1e-10, atol=1e-10)
    assert "rs_strips_" not in _non_assoc_stream_guard.specialize(X, y, w, _backend=bk).ir

  # Escaped intermediate buffer must remain materialized.
  d_got, gw_got = _escaped_buf_guard(X, y, w, _backend="multicore")
  np.testing.assert_allclose(d_got, diff, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gw_got, X.T @ diff, rtol=1e-10, atol=1e-10)
  assert "rs_strips_" not in _escaped_buf_guard.specialize(X, y, w, _backend="multicore").ir


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test runs on POSIX")
def test_cuda_unaffected_by_cpu_row_streaming_fusion():
  code = """
import numpy as np
from examples.diverse_algorithms import logreg_train_manual, logreg_train_fused_par
rng = np.random.default_rng(5)
X = rng.standard_normal((128, 16))
y = (rng.random(128) > 0.5).astype(np.float64)
w_ref, b_ref = logreg_train_fused_par(X, y, 0.5, 1e-3, 2)
w_cu, b_cu = logreg_train_manual(X, y, 0.5, 1e-3, 2, _backend="cuda")
np.testing.assert_allclose(np.asarray(w_cu), w_ref, rtol=1e-9, atol=1e-9)
np.testing.assert_allclose(float(b_cu), float(b_ref), rtol=1e-9, atol=1e-9)
assert "rs_strips_" not in logreg_train_manual.specialize(X, y, 0.5, 1e-3, 2, _backend="cuda").ir
"""
  env = {**os.environ, "PARAKEET_CUDA_SIMULATE": "1", "PARAKEET_VERIFY": "1"}
  subprocess.run([sys.executable, "-c", code], env=env, check=True)
