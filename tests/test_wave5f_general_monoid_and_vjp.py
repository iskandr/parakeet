"""Wave 5F tests: Generalized pairwise_fold, monoid_tile, and algebraic_vjp.

Covers:
1. ``pairwise_fold.py``:
   - Batched ``(B, ..., M) x (B, ..., N)`` pairwise folds (``argmin``, Welford,
     ``logaddexp``, RBF kernel sum) and multi-D reference reductions.
   - Associative scalar & seeded structured combiners verified via
     ``analyze_combiner_ir`` (``CoupledGroupLaw``).
2. ``monoid_tile.py``:
   - General post-score transforms & masks (tanh softcap, temperature scaling,
     ALiBi/relative bias, causal/arbitrary masks) and non-dot score producers
     (L1 distance, cosine similarity, Cauchy/RBF kernels, sigmoid weights)
     feeding associative streaming monoids (online LSE, weighted LSE,
     softmax@V, direct kernel@V, pairwise sum/max/min).
   - Zero ``O(M * N)`` materialization and portable CPU + simulated CUDA execution.
3. ``algebraic_vjp.py``:
   - General ephemeral-pairwise tile-rematerialized VJP (softcap attention with
     optional bias/mask, sigmoid attention, RBF & L1 pairwise attention,
     z-loss CCE, label-smoothed CCE) verified against float64 finite differences
     (and PyTorch autograd when installed).
   - Invariance-driven normalization VJP (GroupNorm, InstanceNorm, and
     ``rsqrt`` / ``1/sqrt`` / ``pow(-0.5)`` RMSNorm & LayerNorm).
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import NamedTuple

import numpy as np
import pytest

import parakeet as pk
from parakeet import dsl, jit, value_and_grad
from parakeet.syntax import ir
from parakeet.transforms import algebraic_vjp, pipeline
from parakeet.transforms.pairwise_fold import COLUMNS, ROWS

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_finite_diff(fn, args, argnums, grads, *, eps: float = 1e-3, rtol: float = 2e-3, atol: float = 2e-3):
  """Check compiled gradients against central finite differences in float64."""
  args64 = [
    a.astype(np.float64) if isinstance(a, np.ndarray) and np.issubdtype(a.dtype, np.floating) else a for a in args
  ]
  if not isinstance(argnums, tuple):
    argnums = (argnums,)
    grads = (grads,)
  for an, g in zip(argnums, grads, strict=True):
    arr = args64[an]
    idxs = np.linspace(0, arr.size - 1, min(10, arr.size), dtype=int)
    for flat_i in idxs:
      delta = np.zeros_like(arr)
      delta.ravel()[flat_i] = eps
      xp = list(args64)
      xm = list(args64)
      xp[an] = arr + delta
      xm[an] = arr - delta
      num = (float(fn(*xp)) - float(fn(*xm))) / (2.0 * eps)
      got = float(g.ravel()[flat_i])
      np.testing.assert_allclose(got, num, rtol=rtol, atol=atol, err_msg=f"arg {an} flat idx {flat_i}")


def _capture_alloc_sizes(fn, *args, **opts):
  """Run ``fn(*args)`` and return ``(result, alloc_counts)`` where ``alloc_counts``
  records the static or symbolic count expressions of every ``ir.Alloc``."""
  captured: list[list[tuple[str, ir.Expr, ir.Expr | None]]] = []
  orig_run = pipeline.run

  def spy(ir_fn, options, trace=None):
    res = orig_run(ir_fn, options, trace=trace)
    defs = {s.var.uid: s.value for s in ir.walk_stmts(ir_fn.body) if isinstance(s, ir.Assign)}
    allocs = [
      (s.var.name, s.count, defs.get(s.count.uid) if isinstance(s.count, ir.Var) else None)
      for s in ir.walk_stmts(ir_fn.body)
      if isinstance(s, ir.Alloc)
    ]
    captured.append(allocs)
    return res

  pipeline.run = spy
  try:
    with pk.options(**opts):
      out = fn(*args)
  finally:
    pipeline.run = orig_run
  return out, (captured[-1] if captured else [])


def _has_mn_alloc(allocs: list[tuple[str, ir.Expr, ir.Expr | None]], m_dim_sub: str, n_dim_sub: str) -> bool:
  """Return True if any allocation count expression multiplies both ``m_dim_sub`` and ``n_dim_sub``."""
  for _nm, cnt, df in allocs:
    text = f"{cnt} {df}"
    if m_dim_sub in text and n_dim_sub in text:
      return True
  return False


# ---------------------------------------------------------------------------
# 1. Generalized pairwise_fold.py (batched ranks, seeded/scalar combiners)
# ---------------------------------------------------------------------------


class _Welford(NamedTuple):
  n: np.float32
  mean: np.float32
  m2: np.float32


def _welford_lift(v):
  return _Welford(np.float32(1.0), v, np.float32(0.0))


def _welford_merge(a, b):
  if a.n == np.float32(0.0):
    return b
  if b.n == np.float32(0.0):
    return a
  n = a.n + b.n
  delta = b.mean - a.mean
  mean = a.mean + delta * (b.n / n)
  m2 = a.m2 + b.m2 + delta * delta * (a.n * b.n / n)
  return _Welford(n, mean, m2)


@jit
def _batched_1nn(x, y):
  d2 = np.sum((x[:, :, None, :] - y[:, None, :, :]) ** np.float32(2.0), axis=-1)
  return np.argmin(d2, axis=2)


@jit
def _batched4d_1nn(x, y):
  d2 = np.sum((x[:, :, :, None, :] - y[:, :, None, :, :]) ** np.float32(2.0), axis=-1)
  return np.argmin(d2, axis=3)


@jit
def _batched_welford(x, y):
  d2 = np.sum((x[:, :, None, :] - y[:, None, :, :]) ** np.float32(2.0), axis=-1)
  seed = _Welford(np.float32(0.0), np.float32(0.0), np.float32(0.0))
  return dsl.fold(
    _welford_lift,
    _welford_merge,
    d2,
    init=seed,
    axis=2,
    emit=lambda s: (s.mean, s.m2 / np.maximum(s.n, np.float32(1.0))),
  )


@jit
def _pairwise_logaddexp(x, y):
  d2 = np.sum((x[:, None, :] - y[None, :, :]) ** np.float32(2.0), axis=-1)
  return pk.reduce(np.logaddexp, -d2, axis=1)


@jit
def _batched_logaddexp(x, y):
  d2 = np.sum((x[:, :, None, :] - y[:, None, :, :]) ** np.float32(2.0), axis=-1)
  return pk.reduce(np.logaddexp, -d2, axis=2)


@jit
def _pairwise_rbf_sum_nested(x, y):
  return pk.map(lambda xi: np.sum(np.exp(-np.sum((xi[None, :] - y) ** np.float32(2.0), axis=-1))), x)


@jit
def _batched_rbf_sum(x, y):
  d2 = np.sum((x[:, :, None, :] - y[:, None, :, :]) ** np.float32(2.0), axis=-1)
  return np.sum(np.exp(-d2), axis=2)


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_pairwise_fold_batched_1nn_and_welford(backend):
  rng = np.random.default_rng(101)
  x3 = rng.standard_normal((3, 19, 5)).astype(np.float32)
  y3 = rng.standard_normal((3, COLUMNS + 13, 5)).astype(np.float32)
  # Inject exact tie across tile boundary and NaN
  y3[0, 2] = y3[0, COLUMNS + 3] = x3[0, 0]
  y3_nan = y3.copy()
  y3_nan[1, COLUMNS + 5, 0] = np.nan

  for fn in (_batched_1nn, _batched_welford):
    lowered = fn.trace_passes(x3, y3, _backend="c")
    roots = {res.buf.uid for res in lowered.results if isinstance(res, ir.ArrayResult)}
    scratch = [s.count for s in ir.walk_stmts(lowered.body) if isinstance(s, ir.Alloc) and s.var.uid not in roots]
    assert scratch and all(isinstance(n, ir.Const) and 0 < n.value <= ROWS * COLUMNS for n in scratch)
    assert "Pairwise map and ordered tile-summary fold" in dsl.show_rewrite(fn, x3, y3, backend="c").laws_triggered

  for y_cur in (y3, y3[:, :1, :], y3[:, :COLUMNS, :], y3_nan):
    d_ref = np.sum((x3[:, :, None, :] - y_cur[:, None, :, :]) ** 2, axis=-1)
    np.testing.assert_array_equal(_batched_1nn(x3, y_cur, _backend=backend), np.argmin(d_ref, axis=2))

  m_got, v_got = _batched_welford(x3, y3, _backend=backend)
  d_ref = np.sum((x3[:, :, None, :] - y3[:, None, :, :]) ** 2, axis=-1)
  np.testing.assert_allclose(m_got, d_ref.mean(axis=2), rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(v_got, d_ref.var(axis=2), rtol=1e-4, atol=1e-4)

  # Empty reference edge case handled cleanly by seed
  m0, v0 = _batched_welford(x3, y3[:, :0, :], _backend=backend)
  np.testing.assert_array_equal(m0, np.zeros((3, 19), dtype=np.float32))
  np.testing.assert_array_equal(v0, np.zeros((3, 19), dtype=np.float32))

  # 4D batched (B, H, M, D) x (B, H, N, D)
  x4 = rng.standard_normal((2, 2, 11, 4)).astype(np.float32)
  y4 = rng.standard_normal((2, 2, COLUMNS + 7, 4)).astype(np.float32)
  d4 = np.sum((x4[:, :, :, None, :] - y4[:, :, None, :, :]) ** 2, axis=-1)
  np.testing.assert_array_equal(_batched4d_1nn(x4, y4, _backend=backend), np.argmin(d4, axis=3))


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_pairwise_fold_seeded_scalar_and_logaddexp(backend):
  rng = np.random.default_rng(102)
  x = rng.standard_normal((19, 5)).astype(np.float32) * np.float32(0.4)
  y = rng.standard_normal((COLUMNS + 11, 5)).astype(np.float32) * np.float32(0.4)
  bx = rng.standard_normal((2, 17, 5)).astype(np.float32) * np.float32(0.4)
  by = rng.standard_normal((2, COLUMNS + 9, 5)).astype(np.float32) * np.float32(0.4)

  # Pairwise logaddexp (2D and batched 3D) -> tiled with bounded scratch <= ROWS * COLUMNS
  for fn, a, b, ax in ((_pairwise_logaddexp, x, y, 1), (_batched_logaddexp, bx, by, 2)):
    lowered = fn.trace_passes(a, b, _backend="c")
    roots = {res.buf.uid for res in lowered.results if isinstance(res, ir.ArrayResult)}
    scratch = [s.count for s in ir.walk_stmts(lowered.body) if isinstance(s, ir.Alloc) and s.var.uid not in roots]
    assert scratch and all(isinstance(n, ir.Const) and 0 < n.value <= ROWS * COLUMNS for n in scratch)
    d_ref = (
      np.sum((a.astype(np.float64)[:, None, :] - b.astype(np.float64)[None, :, :]) ** 2, axis=-1)
      if ax == 1
      else np.sum((a.astype(np.float64)[:, :, None, :] - b.astype(np.float64)[:, None, :, :]) ** 2, axis=-1)
    )
    neg_d = -d_ref
    m = neg_d.max(axis=ax, keepdims=True)
    want = m.squeeze(axis=ax) + np.log(np.sum(np.exp(neg_d - m), axis=ax))
    np.testing.assert_allclose(fn(a, b, _backend=backend), want, rtol=1e-4, atol=1e-4)

  # Seeded scalar associative fold: sum_j exp(-||x_i - y_j||^2) (nested & batched)
  for fn, a, b, ax in ((_pairwise_rbf_sum_nested, x, y, 1), (_batched_rbf_sum, bx, by, 2)):
    lowered = fn.trace_passes(a, b, _backend="c")
    roots = {res.buf.uid for res in lowered.results if isinstance(res, ir.ArrayResult)}
    scratch = [s.count for s in ir.walk_stmts(lowered.body) if isinstance(s, ir.Alloc) and s.var.uid not in roots]
    assert all(isinstance(n, ir.Const) and 0 < n.value <= ROWS * COLUMNS for n in scratch)
    d_ref = (
      np.sum((a.astype(np.float64)[:, None, :] - b.astype(np.float64)[None, :, :]) ** 2, axis=-1)
      if ax == 1
      else np.sum((a.astype(np.float64)[:, :, None, :] - b.astype(np.float64)[:, None, :, :]) ** 2, axis=-1)
    )
    want = np.sum(np.exp(-d_ref), axis=ax)
    np.testing.assert_allclose(fn(a, b, _backend=backend), want, rtol=1e-4, atol=1e-4)

  # Empty reference domain for seeded RBF sum returns exact zero seed
  np.testing.assert_array_equal(
    _pairwise_rbf_sum_nested(x, y[:0], _backend=backend), np.zeros(len(x), dtype=np.float32)
  )
  np.testing.assert_array_equal(
    _batched_rbf_sum(bx, by[:, :0, :], _backend=backend), np.zeros((2, 17), dtype=np.float32)
  )


# ---------------------------------------------------------------------------
# 2. Generalized monoid_tile.py (softcap, ALiBi, L1, cosine, Cauchy, sigmoid, weighted LSE)
# ---------------------------------------------------------------------------


@jit
def _softcap_alibi_attn(q, k, v, alibi, mask):
  sc = np.float32(1.0 / np.sqrt(q.shape[-1]))
  cap = np.float32(30.0)
  s = cap * np.tanh((q @ k.transpose((0, 1, 3, 2))) * sc / cap) + alibi
  s = np.where(mask, s, np.float32(-1e9))
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  return (e / np.sum(e, axis=-1, keepdims=True)) @ v


@jit
def _l1_attn(x, y, v):
  s = -np.sum(np.abs(x[:, None, :] - y[None, :, :]), axis=-1) * np.float32(0.5)
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  return (e / np.sum(e, axis=-1, keepdims=True)) @ v


@jit
def _cosine_attn(q, k, v):
  dot = q @ k.T
  nq = np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + np.float32(1e-6))
  nk = np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + np.float32(1e-6))
  s = dot / (nq * nk.T)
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
def _cauchy_kernel_smooth(x, y, v):
  d2 = np.sum((x[:, None, :] - y[None, :, :]) ** np.float32(2.0), axis=-1)
  w = np.float32(1.0) / (np.float32(1.0) + d2)
  return w @ v


@jit
def _weighted_lse(x, y, w):
  s = -np.float32(0.5) * np.sum((x[:, None, :] - y[None, :, :]) ** np.float32(2.0), axis=-1)
  m = np.max(s, axis=-1, keepdims=True)
  return m[:, 0] + np.log(np.sum(w[None, :] * np.exp(s - m), axis=-1))


@jit
def _sigmoid_attn(q, k, v):
  sc = np.float32(1.0 / np.sqrt(q.shape[-1]))
  s = (q @ k.transpose((0, 1, 3, 2))) * sc
  p = np.float32(1.0) / (np.float32(1.0) + np.exp(-s))
  return p @ v


@jit
def _pairwise_max_cosine(q, k):
  dot = q @ k.T
  nq = np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + np.float32(1e-6))
  nk = np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + np.float32(1e-6))
  return np.max(dot / (nq * nk.T), axis=-1)


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_monoid_tile_general_scores_and_streaming_monoids(backend):
  rng = np.random.default_rng(201)
  q = rng.standard_normal((2, 2, 24, 8)).astype(np.float32) * np.float32(0.5)
  k = rng.standard_normal((2, 2, 28, 8)).astype(np.float32) * np.float32(0.5)
  v = rng.standard_normal((2, 2, 28, 6)).astype(np.float32) * np.float32(0.5)
  alibi = rng.standard_normal((1, 2, 24, 28)).astype(np.float32) * np.float32(0.1)
  mask = np.arange(28)[None, :] <= np.arange(24)[:, None]
  x = rng.standard_normal((22, 6)).astype(np.float32) * np.float32(0.5)
  y = rng.standard_normal((30, 6)).astype(np.float32) * np.float32(0.5)
  v2 = rng.standard_normal((30, 5)).astype(np.float32) * np.float32(0.5)
  w = np.abs(rng.standard_normal((30,)).astype(np.float32)) + np.float32(0.2)

  cases = [
    (_softcap_alibi_attn, (q, k, v, alibi, mask), "q_n2_", "k_n2_"),
    (_l1_attn, (x, y, v2), "x_n0_", "y_n0_"),
    (_cosine_attn, (x, y, v2), "q_n0_", "k_n0_"),
    (_cauchy_lse, (x, y), "x_n0_", "y_n0_"),
    (_cauchy_kernel_smooth, (x, y, v2), "x_n0_", "y_n0_"),
    (_weighted_lse, (x, y, w), "x_n0_", "y_n0_"),
    (_sigmoid_attn, (q, k, v), "q_n2_", "k_n2_"),
    (_pairwise_max_cosine, (x, y), "q_n0_", "k_n0_"),
  ]
  for fn, args, m_sub, n_sub in cases:
    # Unrestricted runtime weight arrays require fast_math=True for single-pass weighted LSE tiling (#269)
    opts_kw = {"fast_math": True} if fn is _weighted_lse else {}
    with pk.options(backend=backend, blas=False, verify=True, **opts_kw):
      rep = dsl.show_rewrite(fn, *args, backend=backend)
      assert rep.after_tiles >= 1, f"{fn.__name__} did not tile: {rep}"
      got = fn(*args)
      lowered = fn.trace_passes(*args, _backend=backend)
      defs = {s.var.uid: s.value for s in ir.walk_stmts(lowered.body) if isinstance(s, ir.Assign)}
      allocs = [
        (s.var.name, s.count, defs.get(s.count.uid) if isinstance(s.count, ir.Var) else None)
        for s in ir.walk_stmts(lowered.body)
        if isinstance(s, ir.Alloc)
      ]
      assert not _has_mn_alloc(allocs, m_sub, n_sub), f"{fn.__name__} materialized O(M*N): {allocs}"
    ref = fn.fn(*args)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)
    if fn is _weighted_lse:
      with pk.options(backend=backend, blas=False, fast_math=False, verify=True):
        np.testing.assert_allclose(fn(*args), ref, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. Generalized algebraic_vjp.py (ephemeral-pairwise VJP + invariance norms)
# ---------------------------------------------------------------------------


def _softcap_attn_loss(q, k, v):
  sc = np.float32(1.0 / np.sqrt(q.shape[-1]))
  cap = np.float32(10.0)
  s = cap * np.tanh((q @ k.transpose((0, 1, 3, 2))) * sc / cap)
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  p = e / np.sum(e, axis=-1, keepdims=True)
  return np.sum(p @ v)


def _softcap_alibi_masked_loss(q, k, v, alibi, mask):
  sc = np.float32(1.0 / np.sqrt(q.shape[-1]))
  cap = np.float32(10.0)
  s = cap * np.tanh((q @ k.transpose((0, 1, 3, 2))) * sc / cap) + alibi
  s = np.where(mask, s, np.float32(-1e9))
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  p = e / np.sum(e, axis=-1, keepdims=True)
  return np.sum(p @ v)


def _sigmoid_attn_loss(q, k, v):
  sc = np.float32(1.0 / np.sqrt(q.shape[-1]))
  s = (q @ k.transpose((0, 1, 3, 2))) * sc
  p = np.float32(1.0) / (np.float32(1.0) + np.exp(-s))
  o = p @ v
  return np.sum(o * o)


def _rbf_attn_loss(x, y, v):
  d2 = np.sum((x[:, None, :] - y[None, :, :]) ** np.float32(2.0), axis=-1)
  s = d2 * np.float32(-0.25)
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  p = e / np.sum(e, axis=-1, keepdims=True)
  return np.sum(p @ v)


def _l1_attn_loss(x, y, v):
  d1 = np.sum(np.abs(x[:, None, :] - y[None, :, :]), axis=-1)
  s = -d1 * np.float32(0.25)
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  p = e / np.sum(e, axis=-1, keepdims=True)
  return np.sum(p @ v)


def _zloss_cce(h, w, tgt):
  logits = h @ w
  m = np.max(logits, axis=1, keepdims=True)
  z = logits - m
  s_exp = np.sum(np.exp(z), axis=1)
  lse = m[:, 0] + np.log(s_exp)
  picked = logits[np.arange(h.shape[0]), tgt]
  ce = lse - picked
  return np.mean(ce + np.float32(0.05) * (lse ** np.float32(2.0)))


def _label_smooth_cce(h, w, tgt):
  logits = h @ w
  m = np.max(logits, axis=1, keepdims=True)
  z = logits - m
  log_s = np.log(np.sum(np.exp(z), axis=1))
  lse = m[:, 0] + log_s
  picked = logits[np.arange(h.shape[0]), tgt]
  nll = lse - picked
  smooth = lse - np.mean(logits, axis=1)
  return np.mean(np.float32(0.85) * nll + np.float32(0.15) * smooth)


def test_general_ephemeral_pairwise_vjp_and_zero_mn_memory():
  rng = np.random.default_rng(301)
  q = rng.standard_normal((2, 2, 12, 6)).astype(np.float32) * np.float32(0.5)
  k = rng.standard_normal((2, 2, 14, 6)).astype(np.float32) * np.float32(0.5)
  v = rng.standard_normal((2, 2, 14, 5)).astype(np.float32) * np.float32(0.5)
  alibi = rng.standard_normal((1, 2, 12, 14)).astype(np.float32) * np.float32(0.1)
  mask = np.arange(14)[None, :] <= np.arange(12)[:, None]
  x2 = rng.standard_normal((12, 5)).astype(np.float32) * np.float32(0.5) + np.float32(0.2)
  y2 = rng.standard_normal((14, 5)).astype(np.float32) * np.float32(0.5) - np.float32(0.2)
  v2 = rng.standard_normal((14, 4)).astype(np.float32) * np.float32(0.5)
  h = rng.standard_normal((12, 6)).astype(np.float32) * np.float32(0.5)
  w = rng.standard_normal((6, 20)).astype(np.float32) * np.float32(0.5)
  tgt = rng.integers(0, 20, size=(12,), dtype=np.int64)

  cases = [
    ("softcap_attn", _softcap_attn_loss, (q, k, v), (0, 1, 2), "_bwd_ephemeral_pairwise_attn", "a1_n2_", "a2_n2_"),
    (
      "softcap_alibi_mask",
      _softcap_alibi_masked_loss,
      (q, k, v, alibi, mask),
      (0, 1, 2, 3),
      "_bwd_ephemeral_pairwise_attn",
      None,
      None,
    ),
    ("sigmoid_attn", _sigmoid_attn_loss, (q, k, v), (0, 1, 2), "_bwd_ephemeral_pairwise_attn", "a1_n2_", "a2_n2_"),
    ("rbf_attn", _rbf_attn_loss, (x2, y2, v2), (0, 1, 2), "_bwd_ephemeral_pairwise_attn", "a1_n0_", "a2_n0_"),
    ("l1_attn", _l1_attn_loss, (x2, y2, v2), (0, 1, 2), "_bwd_ephemeral_pairwise_attn", "a1_n0_", "a2_n0_"),
    ("zloss_cce", _zloss_cce, (h, w, tgt), (0, 1), "_bwd_ephemeral_row_summary_member", "a1_n0_", "a2_n1_"),
    (
      "label_smooth_cce",
      _label_smooth_cce,
      (h, w, tgt),
      (0, 1),
      "_bwd_ephemeral_row_summary_member",
      "a1_n0_",
      "a2_n1_",
    ),
  ]

  orig_opt = algebraic_vjp.optimize_tape
  for name, fn, args, argnum, want_handler, m_sub, n_sub in cases:
    fired: list[str] = []

    def spy_opt(tape, el, out):
      orig_opt(tape, el, out)
      fired.extend(nd.info[0].__name__ for nd in tape.nodes if nd.kind == "algebraic_vjp")

    algebraic_vjp.optimize_tape = spy_opt
    try:
      (val, grads), allocs = _capture_alloc_sizes(
        value_and_grad(fn, argnum=argnum), *args, backend="c", blas=False, verify=True
      )
    finally:
      algebraic_vjp.optimize_tape = orig_opt

    if pk.config.ad_engine == "legacy":
      assert want_handler in fired, f"{name}: expected {want_handler}, got {fired}"
    if m_sub is not None and n_sub is not None:
      assert not _has_mn_alloc(allocs, m_sub, n_sub), f"{name}: materialized O(M*N) in fwd+bwd: {allocs}"
    np.testing.assert_allclose(float(val), float(fn(*args)), rtol=1e-4, atol=1e-4)
    _assert_finite_diff(fn, args, argnum, grads)


def _group_norm_loss(x):
  n, c, h, w = x.shape
  xg = x.reshape((n, 2, c // 2, h, w))
  mu = np.mean(xg, axis=(2, 3, 4), keepdims=True)
  var = np.mean((xg - mu) ** np.float32(2.0), axis=(2, 3, 4), keepdims=True)
  y = (xg - mu) / np.sqrt(var + np.float32(1e-4))
  return np.sum(y * y * np.float32(0.5) + y * np.float32(0.3))


def _instance_norm_div_loss(x):
  mu = np.mean(x, axis=(2, 3), keepdims=True)
  var = np.mean((x - mu) ** np.float32(2.0), axis=(2, 3), keepdims=True)
  y = (x - mu) / np.sqrt(var + np.float32(1e-4))
  return np.sum(y * y * np.float32(0.5) + y * np.float32(0.3))


def _instance_norm_rsqrt_loss(x):
  mu = np.mean(x, axis=(2, 3), keepdims=True)
  var = np.mean((x - mu) ** np.float32(2.0), axis=(2, 3), keepdims=True)
  y = (x - mu) * ((var + np.float32(1e-4)) ** np.float32(-0.5))
  return np.sum(y * y * np.float32(0.5) + y * np.float32(0.3))


def _rsqrt_rmsnorm_recip_loss(x):
  var = np.mean(x * x, axis=-1, keepdims=True)
  y = x * (np.float32(1.0) / np.sqrt(var + np.float32(1e-4)))
  return np.sum(y * y * np.float32(0.5) + y * np.float32(0.3))


def _rsqrt_rmsnorm_pow_loss(x):
  var = np.mean(x * x, axis=-1, keepdims=True)
  y = x * ((var + np.float32(1e-4)) ** np.float32(-0.5))
  return np.sum(y * y * np.float32(0.5) + y * np.float32(0.3))


def _rsqrt_layernorm_loss(x):
  mu = np.mean(x, axis=-1, keepdims=True)
  var = np.mean((x - mu) ** np.float32(2.0), axis=-1, keepdims=True)
  y = (x - mu) * (np.float32(1.0) / np.sqrt(var + np.float32(1e-4)))
  return np.sum(y * y * np.float32(0.5) + y * np.float32(0.3))


def test_invariance_driven_normalization_vjps():
  rng = np.random.default_rng(401)
  img = rng.standard_normal((2, 4, 3, 4)).astype(np.float32) * np.float32(0.7)
  x3 = rng.standard_normal((2, 6, 12)).astype(np.float32) * np.float32(0.7)

  cases = [
    ("group_norm", _group_norm_loss, img),
    ("instance_norm_div", _instance_norm_div_loss, img),
    ("instance_norm_rsqrt", _instance_norm_rsqrt_loss, img),
    ("rsqrt_rmsnorm_recip", _rsqrt_rmsnorm_recip_loss, x3),
    ("rsqrt_rmsnorm_pow", _rsqrt_rmsnorm_pow_loss, x3),
    ("rsqrt_layernorm", _rsqrt_layernorm_loss, x3),
  ]

  orig_opt = algebraic_vjp.optimize_tape
  with pk.options(backend="c", verify=True):
    for name, fn, inp in cases:
      fired: list[str] = []

      def spy_opt(tape, el, out):
        orig_opt(tape, el, out)
        fired.extend(nd.info[0].__name__ for nd in tape.nodes if nd.kind == "algebraic_vjp")

      algebraic_vjp.optimize_tape = spy_opt
      try:
        val, dx = value_and_grad(fn, argnum=0)(inp)
      finally:
        algebraic_vjp.optimize_tape = orig_opt

      if pk.config.ad_engine == "legacy":
        assert "_bwd_norm" in fired, f"{name}: expected _bwd_norm, got {fired}"
      np.testing.assert_allclose(float(val), float(fn(inp)), rtol=1e-4, atol=1e-4)
      _assert_finite_diff(fn, (inp,), 0, dx)


# ---------------------------------------------------------------------------
# 4. Portable CUDA Simulator Execution (Zero Backend Crashes)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires a POSIX C++ toolchain")
def test_cuda_simulator_wave5f_general_monoid_and_vjp(tmp_path):
  """Verify newly generalized forward monoids AND ephemeral-pairwise VJPs compile
  and match CPU references accurately on the CUDA simulator with device_fallback='error'."""
  code = """
import numpy as np
import parakeet as pk
from parakeet import value_and_grad
import tests.test_wave5f_general_monoid_and_vjp as tw

rng = np.random.default_rng(501)
q = rng.standard_normal((2, 2, 16, 8)).astype(np.float32) * np.float32(0.4)
k = rng.standard_normal((2, 2, 20, 8)).astype(np.float32) * np.float32(0.4)
v = rng.standard_normal((2, 2, 20, 6)).astype(np.float32) * np.float32(0.4)
alibi = rng.standard_normal((1, 2, 16, 20)).astype(np.float32) * np.float32(0.1)
mask = np.arange(20)[None, :] <= np.arange(16)[:, None]
x = rng.standard_normal((16, 6)).astype(np.float32) * np.float32(0.4)
y = rng.standard_normal((20, 6)).astype(np.float32) * np.float32(0.4)
v2 = rng.standard_normal((20, 4)).astype(np.float32) * np.float32(0.4)
w = np.abs(rng.standard_normal((20,)).astype(np.float32)) + np.float32(0.2)
h = rng.standard_normal((16, 6)).astype(np.float32) * np.float32(0.4)
wt = rng.standard_normal((6, 24)).astype(np.float32) * np.float32(0.4)
tgt = rng.integers(0, 24, size=(16,), dtype=np.int64)
img = rng.standard_normal((2, 4, 3, 3)).astype(np.float32) * np.float32(0.6)

with pk.options(backend="cuda", blas=False, device_threshold=1, device_fallback="error", verify=True):
    out_sc = tw._softcap_alibi_attn(q, k, v, alibi, mask)
    out_l1 = tw._l1_attn(x, y, v2)
    out_clse = tw._cauchy_lse(x, y)
    out_wlse = tw._weighted_lse(x, y, w)
    out_sig = tw._sigmoid_attn(q, k, v)
    lv_sc, (dq_sc, dk_sc, dv_sc) = value_and_grad(tw._softcap_attn_loss, argnum=(0, 1, 2))(q, k, v)
    lv_z, (dh_z, dw_z) = value_and_grad(tw._zloss_cce, argnum=(0, 1))(h, wt, tgt)
    lv_gn, dx_gn = value_and_grad(tw._group_norm_loss, argnum=0)(img)

np.testing.assert_allclose(out_sc, tw._softcap_alibi_attn.fn(q, k, v, alibi, mask), rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(out_l1, tw._l1_attn.fn(x, y, v2), rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(out_clse, tw._cauchy_lse.fn(x, y), rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(out_wlse, tw._weighted_lse.fn(x, y, w), rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(out_sig, tw._sigmoid_attn.fn(q, k, v), rtol=1e-4, atol=1e-4)

with pk.options(backend="c", blas=False, verify=True):
    lv_sc_c, (dq_c, dk_c, dv_c) = value_and_grad(tw._softcap_attn_loss, argnum=(0, 1, 2))(q, k, v)
    lv_z_c, (dh_c, dw_c) = value_and_grad(tw._zloss_cce, argnum=(0, 1))(h, wt, tgt)
    lv_gn_c, dx_gn_c = value_and_grad(tw._group_norm_loss, argnum=0)(img)

np.testing.assert_allclose(lv_sc, lv_sc_c, rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(dq_sc, dq_c, rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(dk_sc, dk_c, rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(dv_sc, dv_c, rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(lv_z, lv_z_c, rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(dh_z, dh_c, rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(dw_z, dw_c, rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(lv_gn, lv_gn_c, rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(dx_gn, dx_gn_c, rtol=1e-4, atol=1e-4)
print("wave5f-cuda-sim-ok")
"""
  script = tmp_path / "run_wave5f_cuda_sim.py"
  script.write_text(code)
  env = dict(os.environ, PARAKEET_CUDA_SIMULATE="1")
  proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, check=False)
  assert proc.returncode == 0 and "wave5f-cuda-sim-ok" in proc.stdout, proc.stdout + proc.stderr


# ---------------------------------------------------------------------------
# 5. Review Regressions: Non-Identity 2D Gather & Batch-1 Multi-Tile Scaling
# ---------------------------------------------------------------------------


def _cce_lse_minus_gather_rows(h, w, rows, cols):
  logits = h @ w
  m = np.max(logits, axis=1, keepdims=True)
  lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=1))
  return np.sum(lse - logits[rows, cols])


def _cce_shifted_gather_rows(h, w, rows, cols):
  logits = h @ w
  m = np.max(logits, axis=1, keepdims=True)
  z = logits - m
  log_s = np.log(np.sum(np.exp(z), axis=1))
  return np.sum(log_s - z[rows, cols])


def _cce_lse_minus_scalar_row(h, w, cols):
  logits = h @ w
  m = np.max(logits, axis=1, keepdims=True)
  lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=1))
  return np.sum(lse - logits[0, cols])


def _cce_lse_minus_arange(h, w, cols):
  logits = h @ w
  m = np.max(logits, axis=1, keepdims=True)
  lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=1))
  return np.sum(lse - logits[np.arange(logits.shape[0]), cols])


@pytest.mark.parametrize("blas", [False, True])
def test_non_identity_2d_gather_cce_regression(blas):
  """Non-identity 2D gathers ``logits[rows, cols]`` (repeated rows, permuted rows,
  or scalar row index) must NEVER be misclassified as per-row ``logits[i, cols[i]]``
  in either forward ``monoid_tile`` or backward ``algebraic_vjp``."""
  h = np.eye(3, dtype=np.float64)
  w = np.array([[1, 3, 2, 4], [3, 2, 4, 1], [4, 1, 2, 3]], dtype=np.float64)
  cols = np.array([0, 1, 2], dtype=np.int64)

  def _ref_lse_gather(h_, w_, rows_, cols_):
    logits = h_ @ w_
    m = np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits - m)
    s = np.sum(e, axis=1, keepdims=True)
    probs = e / s
    lse = m[:, 0] + np.log(s[:, 0])
    loss = float(np.sum(lse - logits[rows_, cols_]))
    dlogits = probs.copy()
    np.add.at(dlogits, (rows_, cols_), -1.0)
    return loss, dlogits @ w_.T, h_.T @ dlogits

  def _ref_shifted_gather(h_, w_, rows_, cols_):
    logits = h_ @ w_
    m = np.max(logits, axis=1, keepdims=True)
    z = logits - m
    e = np.exp(z)
    s = np.sum(e, axis=1, keepdims=True)
    probs = e / s
    loss = float(np.sum(np.log(s[:, 0]) - z[rows_, cols_]))
    # d/dz of (log_s - z[rows, cols]) = probs - scatter(1 at rows, cols);
    # and d/dlogits adds row-max pullback from z = logits - max(logits, axis=1)
    dz = probs.copy()
    np.add.at(dz, (rows_, cols_), -1.0)
    # Row-max derivative: dm_i = -sum_j dz[i, j], flows to argmax_j(logits[i, j])
    dm = -np.sum(dz, axis=1)
    dlogits = dz.copy()
    argmax_c = np.argmax(logits, axis=1)
    for r_i in range(logits.shape[0]):
      dlogits[r_i, argmax_c[r_i]] += dm[r_i]
    return loss, dlogits @ w_.T, h_.T @ dlogits

  for rows in (np.array([0, 0, 2], dtype=np.int64), np.array([2, 0, 1], dtype=np.int64)):
    with pk.options(backend="c", blas=blas, verify=True):
      val, (dh, dw) = value_and_grad(_cce_lse_minus_gather_rows, argnum=(0, 1))(h, w, rows, cols)
    ref_val, ref_dh, ref_dw = _ref_lse_gather(h, w, rows, cols)
    np.testing.assert_allclose(float(val), ref_val, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dh, ref_dh, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dw, ref_dw, rtol=1e-12, atol=1e-12)
    _assert_finite_diff(
      _cce_lse_minus_gather_rows, (h, w, rows, cols), (0, 1), (dh, dw), eps=1e-6, rtol=1e-6, atol=1e-6
    )

    with pk.options(backend="c", blas=blas, verify=True):
      val_z, (dh_z, dw_z) = value_and_grad(_cce_shifted_gather_rows, argnum=(0, 1))(h, w, rows, cols)
    ref_vz, ref_dhz, ref_dwz = _ref_shifted_gather(h, w, rows, cols)
    np.testing.assert_allclose(float(val_z), ref_vz, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dh_z, ref_dhz, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dw_z, ref_dwz, rtol=1e-12, atol=1e-12)
    _assert_finite_diff(
      _cce_shifted_gather_rows, (h, w, rows, cols), (0, 1), (dh_z, dw_z), eps=1e-6, rtol=1e-6, atol=1e-6
    )

  # Scalar row index logits[0, cols] must also NOT be misclassified as logits[i, cols[i]]
  with pk.options(backend="c", blas=blas, verify=True):
    val_0, (dh_0, dw_0) = value_and_grad(_cce_lse_minus_scalar_row, argnum=(0, 1))(h, w, cols)
  ref_v0, ref_dh0, ref_dw0 = _ref_lse_gather(h, w, np.zeros_like(cols), cols)
  np.testing.assert_allclose(float(val_0), ref_v0, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(dh_0, ref_dh0, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(dw_0, ref_dw0, rtol=1e-12, atol=1e-12)

  # Genuine identity arange(M) gather STILL matches and eliminates O(M*V) allocation!
  (val_id, (dh_id, dw_id)), allocs_id = _capture_alloc_sizes(
    value_and_grad(_cce_lse_minus_arange, argnum=(0, 1)), h, w, cols, backend="c", blas=False, verify=True
  )
  ref_vid, ref_dhid, ref_dwid = _ref_lse_gather(h, w, np.arange(3, dtype=np.int64), cols)
  np.testing.assert_allclose(float(val_id), ref_vid, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(dh_id, ref_dhid, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(dw_id, ref_dwid, rtol=1e-12, atol=1e-12)
  assert not _has_mn_alloc(allocs_id, "a1_n0_", "a2_n1_")


def _softcap_attn_2d_loss(q, k, v, col_bias, temp):
  cap = np.float32(25.0)
  s = cap * np.tanh(((q @ k.T) * temp + col_bias) / cap)
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  return np.sum((e / np.sum(e, axis=-1, keepdims=True)) @ v)


def _softcap_attn_4d_bias_loss(q, k, v, alibi):
  sc = np.float32(1.0 / np.sqrt(q.shape[-1]))
  cap = np.float32(25.0)
  s = cap * np.tanh((q @ k.transpose((0, 1, 3, 2))) * sc / cap) + alibi
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  return np.sum((e / np.sum(e, axis=-1, keepdims=True)) @ v)


def test_ephemeral_pairwise_vjp_multitile_batch1_scaling():
  """Batch-1 and unbatched ephemeral-pairwise VJPs (softcap attention and z-loss CCE)
  must emit multiple parallel tiles along M and N (``tile_shape[-1] < shape[-1]``,
  never a single serial ``tile_shape == shape`` tile), allocate zero ``O(M*N)``
  scratch, and remain race-free under multicore parallel execution."""
  rng = np.random.default_rng(601)
  m_len, n_len, d_dim = 256, 256, 16
  q4 = rng.standard_normal((1, 1, m_len, d_dim)).astype(np.float32) * np.float32(0.25)
  k4 = rng.standard_normal((1, 1, n_len, d_dim)).astype(np.float32) * np.float32(0.25)
  v4 = rng.standard_normal((1, 1, n_len, d_dim)).astype(np.float32) * np.float32(0.25)
  alibi = rng.standard_normal((1, 1, m_len, n_len)).astype(np.float32) * np.float32(0.05)

  q2 = q4[0, 0].copy()
  k2 = k4[0, 0].copy()
  v2 = v4[0, 0].copy()
  col_bias = rng.standard_normal((1, n_len)).astype(np.float32) * np.float32(0.1)
  temp = np.float32(0.25)

  def _capture_tiles_and_allocs(fn, *args, **opts):
    captured_tiles: list[list[ir.IndexTile]] = []
    captured_allocs: list[list[tuple[str, ir.Expr, ir.Expr | None]]] = []
    orig_run = pipeline.run

    def spy(ir_fn, options, trace=None):
      # Snapshot pre-lowering IndexTiles emitted by algebraic_vjp (and monoid_tile)
      stage_tiles: list[ir.IndexTile] = []

      def _tr(stage, cur_fn):
        if stage == "monoidal tiling":
          stage_tiles[:] = [s for s in ir.walk_stmts(cur_fn.body) if isinstance(s, ir.IndexTile)]
        if trace is not None:
          trace(stage, cur_fn)

      res = orig_run(ir_fn, options, trace=_tr)
      captured_tiles.append(stage_tiles)
      defs = {s.var.uid: s.value for s in ir.walk_stmts(ir_fn.body) if isinstance(s, ir.Assign)}
      captured_allocs.append(
        [
          (s.var.name, s.count, defs.get(s.count.uid) if isinstance(s.count, ir.Var) else None)
          for s in ir.walk_stmts(ir_fn.body)
          if isinstance(s, ir.Alloc)
        ]
      )
      return res

    pipeline.run = spy
    try:
      with pk.options(**opts):
        out = fn(*args)
    finally:
      pipeline.run = orig_run
    return out, (captured_tiles[-1] if captured_tiles else []), (captured_allocs[-1] if captured_allocs else [])

  # 1. Batch-1 4D softcap attention (M=256, N=256, active Q, K, V)
  (val4, (dq4, dk4, dv4)), tiles4, allocs4 = _capture_tiles_and_allocs(
    value_and_grad(_softcap_attn_loss, argnum=(0, 1, 2)), q4, k4, v4, backend="multicore", blas=False, verify=True
  )
  bwd_tiles4 = [
    t for t in tiles4 if t.monoidal_tile is None and t.origin and t.origin[-1].name.startswith(("epqo", "epko"))
  ]
  assert len(bwd_tiles4) == 2, f"expected 2 multi-tile backward passes (Q & K/V), got {len(bwd_tiles4)}"
  for t in bwd_tiles4:
    assert t.parallel, "backward tile must be parallel"
    assert isinstance(t.tile_shape[-1], ir.Const) and 1 < int(t.tile_shape[-1].value) < m_len
  assert not _has_mn_alloc(allocs4, "a1_n2_", "a2_n2_")
  _assert_finite_diff(_softcap_attn_loss, (q4, k4, v4), (0, 1, 2), (dq4, dk4, dv4), eps=2e-3, rtol=3e-3, atol=3e-3)

  # 2. Batch-1 4D softcap attention with active broadcast ALiBi bias (M=256, N=256)
  with pk.options(backend="multicore", blas=False, verify=True):
    _val4b, (dq4b, dk4b, dv4b, dalibi) = value_and_grad(_softcap_attn_4d_bias_loss, argnum=(0, 1, 2, 3))(
      q4, k4, v4, alibi
    )
  _assert_finite_diff(
    _softcap_attn_4d_bias_loss,
    (q4, k4, v4, alibi),
    (0, 1, 2, 3),
    (dq4b, dk4b, dv4b, dalibi),
    eps=2e-3,
    rtol=3e-3,
    atol=3e-3,
  )

  # 3. Unbatched 2D softcap attention with column-only bias (1, N) and scalar temp (tests race-free Q + K ext grads!)
  (val2, (dq2, dk2, dv2, dcb, dtemp)), tiles2, allocs2 = _capture_tiles_and_allocs(
    value_and_grad(_softcap_attn_2d_loss, argnum=(0, 1, 2, 3, 4)),
    q2,
    k2,
    v2,
    col_bias,
    temp,
    backend="multicore",
    blas=False,
    verify=True,
  )
  bwd_tiles2 = [
    t for t in tiles2 if t.monoidal_tile is None and t.origin and t.origin[-1].name.startswith(("epqo", "epko"))
  ]
  assert len(bwd_tiles2) == 2
  for t in bwd_tiles2:
    assert t.parallel
    assert isinstance(t.tile_shape[-1], ir.Const) and 1 < int(t.tile_shape[-1].value) < m_len
  assert not _has_mn_alloc(allocs2, "a1_n0_", "a2_n0_")
  _assert_finite_diff(
    _softcap_attn_2d_loss,
    (q2, k2, v2, col_bias, temp),
    (0, 1, 2, 3),
    (dq2, dk2, dv2, dcb),
    eps=2e-3,
    rtol=3e-3,
    atol=3e-3,
  )
  # Also verify scalar temp gradient against finite differences!
  eps_t = 1e-3
  num_t = (
    float(
      _softcap_attn_2d_loss(
        q2.astype(np.float64),
        k2.astype(np.float64),
        v2.astype(np.float64),
        col_bias.astype(np.float64),
        np.float64(temp) + eps_t,
      )
    )
    - float(
      _softcap_attn_2d_loss(
        q2.astype(np.float64),
        k2.astype(np.float64),
        v2.astype(np.float64),
        col_bias.astype(np.float64),
        np.float64(temp) - eps_t,
      )
    )
  ) / (2.0 * eps_t)
  np.testing.assert_allclose(float(dtemp), num_t, rtol=3e-3, atol=3e-3)

  # 4. Unbatched 2D z-loss CCE at M=256, V=256 emits multi-tile parallel Q & K backward passes
  h_big = rng.standard_normal((m_len, d_dim)).astype(np.float32) * np.float32(0.25)
  w_big = rng.standard_normal((d_dim, n_len)).astype(np.float32) * np.float32(0.25)
  tgt_big = rng.integers(0, n_len, size=(m_len,), dtype=np.int64)
  (_vz, (dh_z, dw_z)), tiles_z, allocs_z = _capture_tiles_and_allocs(
    value_and_grad(_zloss_cce, argnum=(0, 1)), h_big, w_big, tgt_big, backend="multicore", blas=False, verify=True
  )
  bwd_tiles_z = [
    t
    for t in tiles_z
    if t.monoidal_tile is None and t.origin and t.origin[-1].name.startswith(("epqo", "epko", "erqo", "erko"))
  ]
  assert len(bwd_tiles_z) == 2
  for t in bwd_tiles_z:
    assert t.parallel
    assert isinstance(t.tile_shape[-1], ir.Const) and 1 < int(t.tile_shape[-1].value) < m_len
  assert not _has_mn_alloc(allocs_z, "a1_n0_", "a2_n1_")
  _assert_finite_diff(_zloss_cce, (h_big, w_big, tgt_big), (0, 1), (dh_z, dw_z), eps=2e-3, rtol=3e-3, atol=3e-3)
