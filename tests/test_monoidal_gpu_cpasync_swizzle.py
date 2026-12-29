"""Tests for Flash-monoid GPU cp.async.cg pipelining, XOR-swizzled sh_v, and Q-in-RF TF32 preconversion."""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as par

pytestmark = pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires a POSIX C++ toolchain")


def _ref_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
  scale = np.float32(1.0 / np.sqrt(q.shape[-1]))
  scores = np.einsum("bhtd,bhsd->bhts", q, k) * scale
  if mask is not None:
    scores = np.where(mask[None, None, :, :], scores, np.float32(-1e9))
  m = scores.max(axis=-1, keepdims=True)
  e = np.exp(scores - m)
  return np.einsum("bhts,bhsd->bhtd", e / e.sum(axis=-1, keepdims=True), v)


@pytest.mark.parametrize("d_head", [64, 80])
@pytest.mark.parametrize("use_mask", [True, False])
def test_flash_monoid_cpasync_swizzle_qrf_fwd_bwd_parity(monkeypatch, d_head: int, use_mask: bool):
  """Verify cp.async.cg pipelining, XOR-swizzled sh_v, and Q-in-RF/to_tf32 across D<=64 and D>64."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(700 + d_head + int(use_mask))
  b, h, t = 1, 2, 64
  q = rng.standard_normal((b, h, t, d_head)).astype(np.float32) * 0.25
  k = rng.standard_normal((b, h, t, d_head)).astype(np.float32) * 0.25
  v = rng.standard_normal((b, h, t, d_head)).astype(np.float32) * 0.25
  scale = np.float32(1.0 / np.sqrt(d_head))

  if use_mask:
    mask = np.tril(np.ones((t, t), dtype=bool))

    @par.jit
    def loss_fn(q_, k_, v_, m_):
      s = np.einsum("bhtd,bhsd->bhts", q_, k_) * scale
      s = np.where(m_[None, None, :, :], s, np.float32(-1e9))
      mx = np.max(s, axis=-1, keepdims=True)
      e = np.exp(s - mx)
      o = np.einsum("bhts,bhsd->bhtd", e / np.sum(e, axis=-1, keepdims=True), v_)
      return np.sum(o * o)

    args = (q, k, v, mask)
  else:
    mask = None

    @par.jit
    def loss_fn(q_, k_, v_):
      s = np.einsum("bhtd,bhsd->bhts", q_, k_) * scale
      mx = np.max(s, axis=-1, keepdims=True)
      e = np.exp(s - mx)
      o = np.einsum("bhts,bhsd->bhtd", e / np.sum(e, axis=-1, keepdims=True), v_)
      return np.sum(o * o)

    args = (q, k, v)

  vg = par.value_and_grad(loss_fn, argnum=(0, 1, 2))
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", tensor_cores=True, blas=False):
    val, (dq, dk, dv) = vg(*args)
  with par.options(backend="c", tensor_cores=False, blas=False):
    ref_val, (ref_dq, ref_dk, ref_dv) = vg(*args)

  out_ref = _ref_attention(q, k, v, mask)
  np.testing.assert_allclose(float(val), float(np.sum(out_ref * out_ref)), rtol=2e-2, atol=2e-2)
  np.testing.assert_allclose(float(val), float(ref_val), rtol=2e-2, atol=2e-2)
  np.testing.assert_allclose(dq, ref_dq, rtol=3e-2, atol=3e-2)
  np.testing.assert_allclose(dk, ref_dk, rtol=3e-2, atol=3e-2)
  np.testing.assert_allclose(dv, ref_dv, rtol=3e-2, atol=3e-2)


def test_flash_monoid_emits_cpasync_and_swizzle_v_in_source():
  """Verify generated Flash-monoid codegen includes cp.async.cg, XOR-swizzled sh_v, and TF32 uint4 loads."""
  from parakeet.backends import kernel_lower_monoidal

  src_text = open(kernel_lower_monoidal.__file__, encoding="utf-8").read()
  assert "parakeet_cp_async_16" in src_text
  assert "parakeet_cp_async_wait_1" in src_text
  assert "swizzle_v" in src_text
  assert "((parakeet_lr & 3) << 3)" in src_text
  assert "const uint4 parakeet_u4" in src_text
