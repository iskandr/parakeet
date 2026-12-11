"""Tests for MonoidalTilePlan transpose-copy elision (o_out_rs, dO inlining) and CCE materialized logits reuse."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from examples.nanogpt import NanoGPT, loss as nanogpt_loss
from parakeet.syntax import ir


@pytest.mark.parametrize("blas", [False, True])
def test_elide_flash_transpose_copies_nanogpt_parity_and_o_out_rs(blas):
  rng = np.random.default_rng(70 + int(blas))
  model = NanoGPT(vocab=48, context=16, width=32, layers=1, heads=2, rng=rng)
  tok = rng.integers(0, 48, size=(2, 16), dtype=np.int64)
  tgt = rng.integers(0, 48, size=(2, 16), dtype=np.int64)
  mask = np.tril(np.ones((16, 16), dtype=bool))

  vg_core = par.value_and_grad(nanogpt_loss, argnum=0)

  @par.jit
  def vg(m_, tok_, tgt_, mask_):
    return vg_core(m_, tok_, tgt_, mask_)

  with par.options(backend="multicore", blas=blas, verify=True):
    spec = vg.specialize(model, tok, tgt, mask)
    got_loss, got_grads = vg(model, tok, tgt, mask)
  with par.options(backend="c", fusion=False):
    ref_loss, ref_grads = par.value_and_grad(nanogpt_loss, argnum=0)(model, tok, tgt, mask)

  np.testing.assert_allclose(float(got_loss), float(ref_loss), rtol=1e-4, atol=1e-4)
  got_leaves = par.tree.tree_leaves(got_grads)
  ref_leaves = par.tree.tree_leaves(ref_grads)
  assert len(got_leaves) == len(ref_leaves) and len(got_leaves) > 0
  checked_arrays = 0
  for g, r in zip(got_leaves, ref_leaves):
    if not isinstance(r, (np.ndarray, np.floating, float)):
      assert g == r
      continue
    np.testing.assert_allclose(g, r, rtol=1e-4, atol=1e-4)
    checked_arrays += 1
  assert checked_arrays > 0

  fwd_tiles = [
    s.monoidal_tile
    for s in ir.walk_stmts(spec.function.body)
    if isinstance(s, ir.ParLoop) and s.monoidal_tile is not None and s.monoidal_tile.kind == "flash_monoid"
  ]
  assert fwd_tiles, "Expected flash_monoid tile in NanoGPT training step"
  assert any("o_out_rs" in p.aux_exprs for p in fwd_tiles)


@pytest.mark.parametrize("blas", [False, True])
def test_elide_flash_transpose_copies_unmasked_cpu_blas_o_out_rs(blas):
  rng = np.random.default_rng(91 + int(blas))
  b, t, h, d = 2, 16, 2, 16
  c = h * d
  q = rng.standard_normal((b, h, t, d)).astype(np.float32) * 0.25
  k = rng.standard_normal((b, h, t, d)).astype(np.float32) * 0.25
  v = rng.standard_normal((b, h, t, d)).astype(np.float32) * 0.25
  wo = rng.standard_normal((c, c)).astype(np.float32) * 0.15

  def unmasked_mha(q_, k_, v_, wo_):
    scores = np.matmul(q_, np.transpose(k_, (0, 1, 3, 2))) * np.float32(d**-0.5)
    m = np.max(scores, axis=-1, keepdims=True)
    p = np.exp(scores - m)
    p = p / np.sum(p, axis=-1, keepdims=True)
    y = np.matmul(p, v_)
    # Return y_t alongside projected output so the transpose buffer is materialized and elided via o_out_rs
    y_t = np.transpose(y, (0, 2, 1, 3)).reshape(b, t, c)
    return y_t, y_t @ wo_

  fn = par.jit(unmasked_mha)
  with par.options(backend="multicore", blas=blas, verify=True):
    got_y, got_out = fn(q, k, v, wo)
  with par.options(backend="c", fusion=False):
    ref_y, ref_out = unmasked_mha(q, k, v, wo)

  np.testing.assert_allclose(got_y, ref_y, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_out, ref_out, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("blas", [False, True])
def test_cce_bwd_reuses_materialized_logits(blas):
  rng = np.random.default_rng(123 + int(blas))
  m, k, v = 32, 24, 48
  h = rng.standard_normal((m, k)).astype(np.float32) * 0.25
  w = rng.standard_normal((k, v)).astype(np.float32) * 0.25
  targets = rng.integers(0, v, size=(m,), dtype=np.int64)

  def loss_with_logits(h_, w_, tgt_):
    logits = h_ @ w_
    # Use logits in an auxiliary term so the forward logits matrix stays materialized
    mx = np.max(logits, axis=-1, keepdims=True)
    lse = mx[:, 0] + np.log(np.sum(np.exp(logits - mx), axis=-1))
    nll = np.mean(lse - logits[np.arange(m), tgt_])
    reg = np.float32(1e-3) * np.mean(logits * logits)
    return nll + reg

  vg_core = par.value_and_grad(loss_with_logits, argnum=(0, 1))

  @par.jit
  def vg(h_, w_, tgt_):
    return vg_core(h_, w_, tgt_)

  with par.options(backend="multicore", blas=blas, verify=True):
    spec = vg.specialize(h, w, targets)
    got_loss, (got_dh, got_dw) = vg(h, w, targets)
  with par.options(backend="c", fusion=False):
    ref_loss, (ref_dh, ref_dw) = par.value_and_grad(loss_with_logits, argnum=(0, 1))(h, w, targets)

  np.testing.assert_allclose(float(got_loss), float(ref_loss), rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_dh, ref_dh, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_dw, ref_dw, rtol=1e-4, atol=1e-4)

  cce_bwd_tiles = [
    s
    for s in ir.walk_stmts(spec.function.body)
    if isinstance(s, ir.ParLoop) and s.monoidal_tile is not None and s.monoidal_tile.kind == "cce_bwd"
  ]
  assert cce_bwd_tiles == []
