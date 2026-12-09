"""Tests for direct strided output layouts in ``flash_monoid_bwd``."""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as par
from parakeet.syntax import ir


def _mha_loss(x, wq, wk, wv, mask, n_head):
  batch, seq, width = x.shape
  head_dim = width // n_head
  q = (x @ wq).reshape((batch, seq, n_head, head_dim)).transpose((0, 2, 1, 3))
  k = (x @ wk).reshape((batch, seq, n_head, head_dim)).transpose((0, 2, 1, 3))
  v = (x @ wv).reshape((batch, seq, n_head, head_dim)).transpose((0, 2, 1, 3))
  scale = np.float32(head_dim**-0.5)
  scores = (q @ k.transpose((0, 1, 3, 2))) * scale
  masked = np.where(mask, scores, np.float32(-1e9))
  shifted = np.exp(masked - np.max(masked, axis=-1, keepdims=True))
  weights = shifted / np.sum(shifted, axis=-1, keepdims=True)
  out = (weights @ v).transpose((0, 2, 1, 3)).reshape((batch, seq, width))
  return np.sum(out * out)


def _mha_shared_input_loss(x, w, mask, n_head):
  batch, seq, width = x.shape
  head_dim = width // n_head
  proj = x @ w
  q = proj.reshape((batch, seq, n_head, head_dim)).transpose((0, 2, 1, 3))
  scale = np.float32(head_dim**-0.5)
  scores = (q @ q.transpose((0, 1, 3, 2))) * scale
  masked = np.where(mask, scores, np.float32(-1e9))
  shifted = np.exp(masked - np.max(masked, axis=-1, keepdims=True))
  weights = shifted / np.sum(shifted, axis=-1, keepdims=True)
  out = (weights @ q).transpose((0, 2, 1, 3)).reshape((batch, seq, width))
  return np.sum(out * out)


def _mha_residual_grad_loss(x, wq, wk, wv, mask, n_head):
  batch, seq, width = x.shape
  head_dim = width // n_head
  qp = x @ wq
  kp = x @ wk
  vp = x @ wv
  q = qp.reshape((batch, seq, n_head, head_dim)).transpose((0, 2, 1, 3))
  k = kp.reshape((batch, seq, n_head, head_dim)).transpose((0, 2, 1, 3))
  v = vp.reshape((batch, seq, n_head, head_dim)).transpose((0, 2, 1, 3))
  scale = np.float32(head_dim**-0.5)
  scores = (q @ k.transpose((0, 1, 3, 2))) * scale
  masked = np.where(mask, scores, np.float32(-1e9))
  shifted = np.exp(masked - np.max(masked, axis=-1, keepdims=True))
  weights = shifted / np.sum(shifted, axis=-1, keepdims=True)
  out = (weights @ v).transpose((0, 2, 1, 3)).reshape((batch, seq, width))
  return np.sum(out * out) + np.float32(0.5) * np.sum(kp * kp) + np.float32(0.25) * np.sum(vp * vp)


@par.jit
def _mha_loss_grad(x, wq, wk, wv, mask, n_head):
  return par.grad(_mha_loss, wrt=(0, 1, 2, 3))(x, wq, wk, wv, mask, n_head)


@par.jit
def _mha_shared_grad(x, w, mask, n_head):
  return par.grad(_mha_shared_input_loss, wrt=(0, 1))(x, w, mask, n_head)


@par.jit
def _mha_residual_grad(x, wq, wk, wv, mask, n_head):
  return par.grad(_mha_residual_grad_loss, wrt=(0, 1, 2, 3))(x, wq, wk, wv, mask, n_head)


@pytest.mark.parametrize("backend", ["c", "multicore"])
@pytest.mark.parametrize("d_head", [16, 72])
def test_flash_bwd_direct_strided_outputs_cpu(backend, d_head):
  rng = np.random.default_rng(42 + d_head)
  b, t, h = 2, 16, 2
  w = h * d_head
  x = rng.standard_normal((b, t, w)).astype(np.float32) * 0.25
  wq = rng.standard_normal((w, w)).astype(np.float32) * 0.1
  wk = rng.standard_normal((w, w)).astype(np.float32) * 0.1
  wv = rng.standard_normal((w, w)).astype(np.float32) * 0.1
  mask = np.tril(np.ones((t, t), dtype=bool))

  with par.options(backend=backend):
    grads = _mha_loss_grad(x, wq, wk, wv, mask, h)
    spec = _mha_loss_grad.specialize(x, wq, wk, wv, mask, h)
  with par.options(backend="c", fusion=False):
    refs = _mha_loss_grad(x, wq, wk, wv, mask, h)

  for g, r in zip(grads, refs):
    np.testing.assert_allclose(g, r, rtol=1e-4, atol=1e-4)

  fb_allocs = [s.var.name for s in ir.walk_stmts(spec.function.body) if isinstance(s, ir.Alloc) and "fb_" in s.var.name]
  assert fb_allocs == [], f"Expected direct strided flash_monoid_bwd outputs, found temp allocs: {fb_allocs}"
  if backend == "multicore":
    tiles = [s for s in ir.walk_stmts(spec.function.body) if getattr(s, "monoidal_tile", None) is not None]
    assert any(
      t.monoidal_tile.kind == "flash_monoid_bwd"
      and "dq_out_rs" in t.monoidal_tile.aux_exprs
      and "dk_out_rs" in t.monoidal_tile.aux_exprs
      and "dv_out_rs" in t.monoidal_tile.aux_exprs
      for t in tiles
    )


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_flash_bwd_shared_input_aliasing_guard(backend):
  rng = np.random.default_rng(7)
  b, t, h, d = 2, 16, 2, 16
  w = h * d
  x = rng.standard_normal((b, t, w)).astype(np.float32) * 0.25
  wt = rng.standard_normal((w, w)).astype(np.float32) * 0.1
  mask = np.tril(np.ones((t, t), dtype=bool))

  with par.options(backend=backend):
    dx, dw = _mha_shared_grad(x, wt, mask, h)
  with par.options(backend="c", fusion=False):
    dx_ref, dw_ref = _mha_shared_grad(x, wt, mask, h)
  np.testing.assert_allclose(dx, dx_ref, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(dw, dw_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_flash_bwd_strided_accum_preserves_residual_grad(backend):
  rng = np.random.default_rng(11)
  b, t, h, d = 2, 16, 2, 16
  w = h * d
  x = rng.standard_normal((b, t, w)).astype(np.float32) * 0.25
  wq = rng.standard_normal((w, w)).astype(np.float32) * 0.1
  wk = rng.standard_normal((w, w)).astype(np.float32) * 0.1
  wv = rng.standard_normal((w, w)).astype(np.float32) * 0.1
  mask = np.tril(np.ones((t, t), dtype=bool))

  with par.options(backend=backend):
    grads = _mha_residual_grad(x, wq, wk, wv, mask, h)
  with par.options(backend="c", fusion=False):
    refs = _mha_residual_grad(x, wq, wk, wv, mask, h)
  for g, r in zip(grads, refs):
    np.testing.assert_allclose(g, r, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires a POSIX C++ toolchain")
@pytest.mark.parametrize("tensor_cores", [False, True])
def test_flash_bwd_direct_strided_cuda_codegen(tensor_cores, monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(19)
  b, t, h, d = 2, 32, 2, 32
  w = h * d
  x = rng.standard_normal((b, t, w)).astype(np.float32) * 0.25
  wq = rng.standard_normal((w, w)).astype(np.float32) * 0.1
  wk = rng.standard_normal((w, w)).astype(np.float32) * 0.1
  wv = rng.standard_normal((w, w)).astype(np.float32) * 0.1
  mask = np.tril(np.ones((t, t), dtype=bool))

  with par.options(backend="cuda", tensor_cores=tensor_cores):
    spec = _mha_loss_grad.specialize(x, wq, wk, wv, mask, h)

  fb_allocs = [s.var.name for s in ir.walk_stmts(spec.function.body) if isinstance(s, ir.Alloc) and "fb_" in s.var.name]
  assert fb_allocs == []
  assert any(
    k.device is not None
    and "parakeet_dq_base" in k.device.source
    and "parakeet_dk_base" in k.device.source
    and "parakeet_dv_base" in k.device.source
    for k in spec.module.kernels
  )
