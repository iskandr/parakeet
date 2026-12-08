"""Tests for Issue #301: Consolidated Unified Tiled Streaming Monoid.

Covers:
1. Elimination of closed associativity allowlists — 100% of folds (primitive,
   coupled multi-field, sorted-merge top-k, and arbitrary user-defined
   combiners) routed through ``analyze_combiner_ir`` via ``is_associative_fold``.
2. Unified rectangular ``(ROWS=16, COLUMNS=128)`` register/SRAM tiling for
   general pairwise scores + associative row monoids (fixing the phase-ordering
   issue where untiled ``tile_shape=(1,)`` blocked rectangular tiling).
3. Generalized ``MonoidalTilePlan`` & ``monoidal_gpu.py`` SRAM-tiled GPU
   lowering for non-dot/non-sqdist pairwise scores (L1 distance, Cauchy kernel,
   weighted feature dot, custom nonlinear feature score, L-infinity score) on
   both CPU and simulated CUDA.
4. Zero ``O(N^2)`` HBM materialization (``peak_temp_bytes < 16 MiB`` on large
   ``4096 x 4096`` pairwise shapes) and strict rejection of non-associative
   user combiners.
"""

from __future__ import annotations

import os
from typing import NamedTuple

import numpy as np
import pytest

import parakeet as pk
from parakeet import dsl, jit
from parakeet.syntax import ir
from parakeet.transforms import monoid_tile, pairwise_fold
from parakeet.transforms.algebraic_properties import is_associative_fold
from parakeet.transforms.pairwise_fold import COLUMNS, ROWS

MIB = 1024 * 1024


# ---------------------------------------------------------------------------
# User-defined associative & non-associative combiners
# ---------------------------------------------------------------------------


def _poly_monoid(a, b):
  """Associative non-primitive polynomial monoid: a + b + a * b (identity 0)."""
  return a + b + a * b


class _CoupledBest(NamedTuple):
  score: np.float32
  idx: np.int64
  aux: np.float32


def _best_lift(val, idx):
  return _CoupledBest(val, idx, val * np.float32(0.5))


def _best_merge(a, b):
  take_a = np.isnan(a.score) | ((~np.isnan(b.score)) & (a.score <= b.score))
  return _CoupledBest(
    np.where(take_a, a.score, b.score),
    np.where(take_a, a.idx, b.idx),
    np.where(take_a, a.aux, b.aux),
  )


class _OnlineLSE(NamedTuple):
  m: np.float32
  l: np.float32


def _olse_lift(s):
  return _OnlineLSE(s, np.float32(1.0))


def _olse_merge(a, b):
  m = np.maximum(a.m, b.m)
  l = a.l * np.exp(a.m - m) + b.l * np.exp(b.m - m)
  return _OnlineLSE(m, l)


# ---------------------------------------------------------------------------
# Pairwise score + streaming monoid workloads
# ---------------------------------------------------------------------------


@jit
def _l1_poly_monoid(x, y):
  d1 = np.sum(np.abs(x[:, None, :] - y[None, :, :]), axis=-1)
  w = np.exp(-np.float32(0.5) * d1) * np.float32(0.05)
  return pk.reduce(_poly_monoid, w, axis=1)


@jit
def _cauchy_coupled_argmin(x, y):
  d2 = np.sum((x[:, None, :] - y[None, :, :]) ** np.float32(2.0), axis=-1)
  score = -np.float32(1.0) / (np.float32(1.0) + d2)
  return dsl.fold(
    _best_lift,
    _best_merge,
    score,
    axis=1,
    indexed=True,
    emit=lambda st: (st.score, st.idx, st.aux),
  )


@jit
def _l1_custom_online_lse(x, y):
  d1 = -np.sum(np.abs(x[:, None, :] - y[None, :, :]), axis=-1) * np.float32(0.25)
  return dsl.fold(
    _olse_lift,
    _olse_merge,
    d1,
    axis=1,
    emit=lambda st: st.m + np.log(st.l),
  )


@jit
def _l1_softmax_attn(q, k, v):
  s = -np.sum(np.abs(q[:, None, :] - k[None, :, :]), axis=-1) * np.float32(0.5)
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  return (e / np.sum(e, axis=-1, keepdims=True)) @ v


@jit
def _weighted_dot_softmax_attn(q, k, v, fw):
  s = np.sum((q[:, None, :] * k[None, :, :]) * fw[None, None, :], axis=-1)
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  return (e / np.sum(e, axis=-1, keepdims=True)) @ v


@jit
def _custom_nonlinear_score_attn(q, k, v):
  diff = q[:, None, :] - k[None, :, :]
  denom = np.float32(1.0) + np.abs(q[:, None, :]) + np.abs(k[None, :, :])
  s = -np.sum((diff * diff) / denom, axis=-1)
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  return (e / np.sum(e, axis=-1, keepdims=True)) @ v


@jit
def _cauchy_lse(x, y):
  d2 = np.sum((x[:, None, :] - y[None, :, :]) ** np.float32(2.0), axis=-1)
  s = -np.log(np.float32(1.0) + d2)
  m = np.max(s, axis=-1, keepdims=True)
  return m[:, 0] + np.log(np.sum(np.exp(s - m), axis=-1))


@jit
def _cauchy_direct_smooth(x, y, v):
  d2 = np.sum((x[:, None, :] - y[None, :, :]) ** np.float32(2.0), axis=-1)
  w = np.float32(1.0) / (np.float32(1.0) + d2)
  return w @ v


@jit
def _linf_lse(x, y):
  s = -np.max(np.abs(x[:, None, :] - y[None, :, :]), axis=-1)
  m = np.max(s, axis=-1, keepdims=True)
  return m[:, 0] + np.log(np.sum(np.exp(s - m), axis=-1))


@jit
def _weighted_cauchy_lse(x, y, w):
  d2 = np.sum((x[:, None, :] - y[None, :, :]) ** np.float32(2.0), axis=-1)
  s = -np.log(np.float32(1.0) + d2)
  m = np.max(s, axis=-1, keepdims=True)
  return m[:, 0] + np.log(np.sum(w[None, :] * np.exp(s - m), axis=-1))


@jit
def _two_reduce_score_attn(q, k, a, b, v):
  """Unfactored 2-reduction pairwise score exercising the general stages['score'] GPU path."""
  s = (q @ k.T) * np.float32(0.25) - np.sum(np.abs(a[:, None, :] - b[None, :, :]), axis=-1) * np.float32(0.1)
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  return (e / np.sum(e, axis=-1, keepdims=True)) @ v


@jit
def _non_assoc_sub_fold(x, y):
  d2 = np.sum((x[:, None, :] - y[None, :, :]) ** np.float32(2.0), axis=-1)
  return pk.reduce(lambda a, b: a - b, d2, axis=1)


@jit
def _non_assoc_affine_fold(x, y):
  d1 = np.sum(np.abs(x[:, None, :] - y[None, :, :]), axis=-1)
  return pk.reduce(lambda a, b: np.float32(2.0) * a + b, d1, axis=1)


# ---------------------------------------------------------------------------
# 1. Zero hardcoded associativity allowlists + general IR associativity proof
# ---------------------------------------------------------------------------


def test_no_closed_associativity_allowlists():
  assert not hasattr(pairwise_fold, "_KNOWN_ASSOC_OPS")
  assert not hasattr(monoid_tile, "_GENERAL_ASSOC_OPS")
  assert pairwise_fold.tile_pairwise_folds is monoid_tile.tile_pairwise_folds
  assert pairwise_fold.ROWS == ROWS and pairwise_fold.COLUMNS == COLUMNS


def test_is_associative_fold_rejects_non_associative_and_proves_associative():
  from parakeet.ndtypes import Float32
  from parakeet.syntax import ops

  a = ir.Var("a", Float32)
  b = ir.Var("b", Float32)
  res = ir.Var("res", Float32)
  val = ir.Var("val", Float32)

  # Associative non-primitive polynomial: a + b + a * b
  poly_expr = ops.prim("add", (ops.prim("add", (a, b), Float32), ops.prim("mul", (a, b), Float32)), Float32)
  f_poly = ir.Fold(res, val, a, b, [], poly_expr, ir.Const(0.0, Float32), None, None, [])
  ok_poly, laws_poly = is_associative_fold(f_poly)
  assert ok_poly and laws_poly and all(law.associative for law in laws_poly)

  # Non-associative subtraction: a - b
  f_sub = ir.Fold(res, val, a, b, [], ops.prim("sub", (a, b), Float32), None, None, None, [])
  ok_sub, laws_sub = is_associative_fold(f_sub)
  assert not ok_sub
  assert any(law.counterexample is not None for law in laws_sub)

  # Non-associative affine: 2*a + b
  aff_expr = ops.prim("add", (ops.prim("mul", (ir.Const(2.0, Float32), a), Float32), b), Float32)
  f_aff = ir.Fold(res, val, a, b, [], aff_expr, None, None, None, [])
  ok_aff, laws_aff = is_associative_fold(f_aff)
  assert not ok_aff
  assert any(law.counterexample is not None for law in laws_aff)


# ---------------------------------------------------------------------------
# 2. Custom user combiners + general pairwise scores on CPU & rectangular tiling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_custom_associative_combiners_rectangular_tiling_and_parity(backend):
  rng = np.random.default_rng(301)
  x = rng.standard_normal((21, 6)).astype(np.float32) * np.float32(0.4)
  y = rng.standard_normal((COLUMNS + 19, 6)).astype(np.float32) * np.float32(0.4)

  def _saw_register_tile(fn) -> bool:
    found = False

    def _inspect(name, fun):
      nonlocal found
      if name in ("monoidal tiling", "pairwise fold tiling"):
        if any(isinstance(s, ir.IndexTile) and s.level == "register" for s in ir.walk_stmts(fun.body)):
          found = True

    fn.trace_passes(x, y, _trace=_inspect, _backend=backend)
    return found

  # 1. Custom non-primitive polynomial monoid a + b + a*b over L1 scores
  with pk.options(backend=backend, blas=False, verify=True):
    assert _saw_register_tile(_l1_poly_monoid)
    got_poly = _l1_poly_monoid(x, y)
  d1 = np.sum(np.abs(x.astype(np.float64)[:, None, :] - y.astype(np.float64)[None, :, :]), axis=-1)
  w = np.exp(-0.5 * d1) * 0.05
  # Product of (1 + w) - 1 equals exact fold of a + b + a*b
  ref_poly = np.prod(1.0 + w, axis=1) - 1.0
  np.testing.assert_allclose(got_poly, ref_poly, rtol=1e-4, atol=1e-4)

  # 2. Custom coupled 3-field (score, idx, aux) argmin over Cauchy scores
  with pk.options(backend=backend, blas=False, verify=True):
    assert _saw_register_tile(_cauchy_coupled_argmin)
    sc_got, idx_got, aux_got = _cauchy_coupled_argmin(x, y)
  d2 = np.sum((x.astype(np.float64)[:, None, :] - y.astype(np.float64)[None, :, :]) ** 2, axis=-1)
  c_scores = -1.0 / (1.0 + d2)
  ref_idx = np.argmin(c_scores, axis=1)
  ref_sc = c_scores[np.arange(len(x)), ref_idx]
  np.testing.assert_array_equal(idx_got, ref_idx)
  np.testing.assert_allclose(sc_got, ref_sc, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(aux_got, ref_sc * 0.5, rtol=1e-5, atol=1e-5)

  # 3. Custom user online (m, l) monoid over L1 scores
  with pk.options(backend=backend, blas=False, verify=True):
    assert _saw_register_tile(_l1_custom_online_lse)
    got_lse = _l1_custom_online_lse(x, y)
  s1 = -d1 * 0.25
  m1 = s1.max(axis=1, keepdims=True)
  ref_lse = m1[:, 0] + np.log(np.sum(np.exp(s1 - m1), axis=1))
  np.testing.assert_allclose(got_lse, ref_lse, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_non_associative_combiners_strictly_rejected(backend):
  rng = np.random.default_rng(302)
  x = rng.standard_normal((11, 5)).astype(np.float32)
  y = rng.standard_normal((19, 5)).astype(np.float32)

  for fn, ref_op in [
    (_non_assoc_sub_fold, lambda a, b: a - b),
    (_non_assoc_affine_fold, lambda a, b: 2.0 * a + b),
  ]:
    with pk.options(backend=backend, blas=False, verify=True):
      rep = dsl.show_rewrite(fn, x, y, backend=backend)
      assert "Pairwise map and ordered tile-summary fold" not in rep.laws_triggered
      got = fn(x, y)
    # Exact left-to-right sequential reference
    if fn is _non_assoc_sub_fold:
      mat = np.sum((x.astype(np.float64)[:, None, :] - y.astype(np.float64)[None, :, :]) ** 2, axis=-1)
    else:
      mat = np.sum(np.abs(x.astype(np.float64)[:, None, :] - y.astype(np.float64)[None, :, :]), axis=-1)
    acc = mat[:, 0].copy()
    for j in range(1, mat.shape[1]):
      acc = ref_op(acc, mat[:, j])
    np.testing.assert_allclose(got, acc.astype(np.float32), rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. General pairwise scores on CPU + Zero O(N^2) peak_temp_bytes (< 16 MiB)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_general_pairwise_scores_cpu_parity(backend):
  rng = np.random.default_rng(303)
  q = rng.standard_normal((37, 12)).astype(np.float32) * np.float32(0.4)
  k = rng.standard_normal((53, 12)).astype(np.float32) * np.float32(0.4)
  v = rng.standard_normal((53, 9)).astype(np.float32) * np.float32(0.4)
  fw = (np.abs(rng.standard_normal((12,)).astype(np.float32)) + np.float32(0.2)).astype(np.float32)

  with pk.options(backend=backend, blas=False, verify=True):
    np.testing.assert_allclose(_l1_softmax_attn(q, k, v), _l1_softmax_attn.fn(q, k, v), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
      _weighted_dot_softmax_attn(q, k, v, fw), _weighted_dot_softmax_attn.fn(q, k, v, fw), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
      _custom_nonlinear_score_attn(q, k, v), _custom_nonlinear_score_attn.fn(q, k, v), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(_cauchy_lse(q, k), _cauchy_lse.fn(q, k), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(_cauchy_direct_smooth(q, k, v), _cauchy_direct_smooth.fn(q, k, v), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(_linf_lse(q, k), _linf_lse.fn(q, k), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
      _two_reduce_score_attn(q, k, q, k, v), _two_reduce_score_attn.fn(q, k, q, k, v), rtol=1e-4, atol=1e-4
    )
  w_row = (np.abs(rng.standard_normal((53,)).astype(np.float32)) + np.float32(0.2)).astype(np.float32)
  with pk.options(backend=backend, blas=False, fast_math=True, verify=True):
    np.testing.assert_allclose(
      _weighted_cauchy_lse(q, k, w_row), _weighted_cauchy_lse.fn(q, k, w_row), rtol=1e-4, atol=1e-4
    )


def test_zero_on2_peak_temp_bytes_large_shapes():
  """On 4096 x 4096 pairwise shapes (naive float32 score matrix = 64 MiB),
  every unified streaming monoid keeps peak_temp_bytes strictly < 16 MiB."""
  m, n, k, d = 4096, 4096, 32, 32
  q = np.empty((m, k), dtype=np.float32)
  kv = np.empty((n, k), dtype=np.float32)
  v = np.empty((n, d), dtype=np.float32)
  fw = np.empty((k,), dtype=np.float32)

  workloads = [
    (_l1_poly_monoid, (q, kv)),
    (_cauchy_coupled_argmin, (q, kv)),
    (_l1_custom_online_lse, (q, kv)),
    (_l1_softmax_attn, (q, kv, v)),
    (_weighted_dot_softmax_attn, (q, kv, v, fw)),
    (_custom_nonlinear_score_attn, (q, kv, v)),
    (_cauchy_lse, (q, kv)),
    (_cauchy_direct_smooth, (q, kv, v)),
    (_linf_lse, (q, kv)),
  ]
  with pk.options(backend="c", blas=False):
    for fn, args in workloads:
      spec = fn.specialize(*args)
      peak_mib = spec.footprint.peak_temp_bytes / MIB
      assert peak_mib < 16.0, f"{fn.__name__} materialized {peak_mib:.2f} MiB (expected < 16 MiB)"


# ---------------------------------------------------------------------------
# 4. Simulated CUDA GPU SRAM-tiled execution & numerical parity
# ---------------------------------------------------------------------------


def _run_cuda_monoidal_checks() -> None:
  rng = np.random.default_rng(304)
  q = rng.standard_normal((41, 14)).astype(np.float32) * np.float32(0.35)
  k = rng.standard_normal((73, 14)).astype(np.float32) * np.float32(0.35)
  v = rng.standard_normal((73, 11)).astype(np.float32) * np.float32(0.35)
  fw = (np.abs(rng.standard_normal((14,)).astype(np.float32)) + np.float32(0.2)).astype(np.float32)

  # Also test K > 64 (chunked BK=32 SMEM path)
  q_bigk = rng.standard_normal((35, 70)).astype(np.float32) * np.float32(0.25)
  k_bigk = rng.standard_normal((45, 70)).astype(np.float32) * np.float32(0.25)
  v_bigk = rng.standard_normal((45, 16)).astype(np.float32) * np.float32(0.25)

  with pk.options(backend="cuda", blas=False, device_fallback="error", device_threshold=1, verify=True):
    gpu_cases = [
      (_l1_softmax_attn, (q, k, v), True),
      (_l1_softmax_attn, (q_bigk, k_bigk, v_bigk), True),
      (_weighted_dot_softmax_attn, (q, k, v, fw), True),
      (_custom_nonlinear_score_attn, (q, k, v), True),
      (_cauchy_lse, (q, k), True),
      (_cauchy_direct_smooth, (q, k, v), True),
      (_linf_lse, (q, k), True),
      (_two_reduce_score_attn, (q, k, q, k, v), True),
      (_l1_poly_monoid, (q, k), False),
      (_cauchy_coupled_argmin, (q, k), False),
      (_l1_custom_online_lse, (q, k), False),
    ]
    for fn, args, expect_smem_monoid in gpu_cases:
      spec = fn.specialize(*args)
      assert spec.kernels, f"{fn.__name__} emitted no CUDA kernel"
      if expect_smem_monoid:
        assert any("__shared__" in src for src in spec.kernels), (
          f"{fn.__name__} did not emit a cooperative __shared__ GPU kernel"
        )
      dev_args = pk.to_device(args, backend="cuda")
      got = pk.to_host(fn(*dev_args))
      if fn is _l1_poly_monoid:
        d1 = np.sum(np.abs(q.astype(np.float64)[:, None, :] - k.astype(np.float64)[None, :, :]), axis=-1)
        ref = (np.prod(1.0 + np.exp(-0.5 * d1) * 0.05, axis=1) - 1.0).astype(np.float32)
        np.testing.assert_allclose(got, ref, rtol=1e-3, atol=1e-3)
      elif fn is _cauchy_coupled_argmin:
        d2 = np.sum((q.astype(np.float64)[:, None, :] - k.astype(np.float64)[None, :, :]) ** 2, axis=-1)
        sc = -1.0 / (1.0 + d2)
        ref_idx = np.argmin(sc, axis=1)
        ref_sc = sc[np.arange(len(q)), ref_idx].astype(np.float32)
        np.testing.assert_array_equal(got[1], ref_idx)
        np.testing.assert_allclose(got[0], ref_sc, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(got[2], ref_sc * np.float32(0.5), rtol=1e-4, atol=1e-4)
      elif fn is _l1_custom_online_lse:
        d1 = -np.sum(np.abs(q.astype(np.float64)[:, None, :] - k.astype(np.float64)[None, :, :]), axis=-1) * 0.25
        m1 = d1.max(axis=1, keepdims=True)
        ref = (m1[:, 0] + np.log(np.sum(np.exp(d1 - m1), axis=1))).astype(np.float32)
        np.testing.assert_allclose(got, ref, rtol=1e-3, atol=1e-3)
      else:
        ref = fn.fn(*args)
        np.testing.assert_allclose(got, ref, rtol=1e-3, atol=1e-3)

  w_row = (np.abs(rng.standard_normal((73,)).astype(np.float32)) + np.float32(0.2)).astype(np.float32)
  with pk.options(backend="cuda", blas=False, fast_math=True, device_fallback="error", device_threshold=1, verify=True):
    spec_wlse = _weighted_cauchy_lse.specialize(q, k, w_row)
    assert any("__shared__" in src for src in spec_wlse.kernels)
    got_wlse = pk.to_host(_weighted_cauchy_lse(*pk.to_device((q, k, w_row), backend="cuda")))
    np.testing.assert_allclose(got_wlse, _weighted_cauchy_lse.fn(q, k, w_row), rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires a POSIX C++ toolchain")
def test_cuda_simulated_unified_streaming_monoids(tmp_path):
  from tests.test_backends import run_script

  proc = run_script(
    tmp_path,
    "from tests.test_issue_301_unified_monoid import _run_cuda_monoidal_checks\n_run_cuda_monoidal_checks()",
    PARAKEET_CUDA_SIMULATE="1",
  )
  assert proc.returncode == 0, proc.stdout + proc.stderr
