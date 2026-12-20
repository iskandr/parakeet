"""Unit tests for Phase 5 Direct PTX, coalesced grid-stride maps, __restrict__, and register-shuffle FlashAttention."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.ptx import emit_ptx_kernel, verify_ptx


@par.jit
def _signed_divmod_ptx(a, b):
  return a // b, a % b


@par.jit
def _tanh_bias_3d(x, b):
  return np.tanh(x + b)


@par.jit
def _adam_like_multi_out(w, m, v, g, lr, b1, b2):
  m_new = b1 * m + (np.float32(1.0) - b1) * g
  v_new = b2 * v + (np.float32(1.0) - b2) * g * g
  w_new = w - lr * m_new / (np.sqrt(v_new) + np.float32(1e-8))
  return w_new, m_new, v_new


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_ptx_divmod_fast_path_and_signed_semantics():
  a = np.array([-100, -7, -6, -1, 0, 1, 6, 7, 64, 65, 1023, 1024, 1 << 33], dtype=np.int64)
  b_pos = np.array([64, 3, 3, 3, 64, 64, 3, 3, 64, 64, 256, 256, 64], dtype=np.int64)
  b_neg = -np.abs(b_pos)

  prev_sim = os.environ.get("PARAKEET_CUDA_SIMULATE")
  os.environ["PARAKEET_CUDA_SIMULATE"] = "1"
  try:
    with par.options(backend="cuda", device_threshold=1, verify=False):
      spec, _, _ = _signed_divmod_ptx._prepare((a, b_pos), {}, "cuda")
      saw_fast_div = False
      for k in spec.module.kernels:
        p = k.device
        if p is None:
          continue
        ptx = emit_ptx_kernel(p, arch="sm_80")
        assert ptx is not None
        verify_ptx(ptx)
        if "div.u32" in ptx and "bfind.u32" in ptx and "div.s64" in ptx:
          saw_fast_div = True
      assert saw_fast_div, "int64 floordiv/mod should emit u32/pow2 fast path with exact s64 fallback"

      q_pos, r_pos = _signed_divmod_ptx(a, b_pos)
      np.testing.assert_array_equal(np.asarray(q_pos), a // b_pos)
      np.testing.assert_array_equal(np.asarray(r_pos), a % b_pos)

      q_neg, r_neg = _signed_divmod_ptx(a, b_neg)
      np.testing.assert_array_equal(np.asarray(q_neg), a // b_neg)
      np.testing.assert_array_equal(np.asarray(r_neg), a % b_neg)
  finally:
    if prev_sim is None:
      os.environ.pop("PARAKEET_CUDA_SIMULATE", None)
    else:
      os.environ["PARAKEET_CUDA_SIMULATE"] = prev_sim


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_ptx_hardware_tanh_grid_stride_and_ro_cse():
  rng = np.random.default_rng(31)
  x = rng.standard_normal((8, 12, 16)).astype(np.float32)
  b = rng.standard_normal((16,)).astype(np.float32)

  w = rng.standard_normal((1024,)).astype(np.float32)
  m = rng.standard_normal((1024,)).astype(np.float32)
  v = np.abs(rng.standard_normal((1024,)).astype(np.float32)) + np.float32(0.1)
  g = rng.standard_normal((1024,)).astype(np.float32)

  prev_sim = os.environ.get("PARAKEET_CUDA_SIMULATE")
  os.environ["PARAKEET_CUDA_SIMULATE"] = "1"
  try:
    with par.options(backend="cuda", device_threshold=1, verify=False, tensor_cores=False):
      spec_fp32, _, _ = _tanh_bias_3d._prepare((x, b), {}, "cuda")
      for k in spec_fp32.module.kernels:
        p = k.device
        if p is None:
          continue
        ptx_fp32 = emit_ptx_kernel(p, arch="sm_80")
        assert ptx_fp32 is not None
        verify_ptx(ptx_fp32)
        # Strict FP32 mode must use accurate polynomial tanh, never approximate MUFU.TANH.
        assert "tanh.approx.f32" not in ptx_fp32

    with par.options(backend="cuda", device_threshold=1, verify=False, tensor_cores=True):
      spec_t, _, _ = _tanh_bias_3d._prepare((x, b), {}, "cuda")
      saw_hw_tanh = False
      saw_sw_tanh = False
      saw_gs = False
      for k in spec_t.module.kernels:
        p = k.device
        if p is None:
          continue
        ptx80 = emit_ptx_kernel(p, arch="sm_80")
        ptx70 = emit_ptx_kernel(p, arch="sm_70")
        assert ptx80 is not None and ptx70 is not None
        verify_ptx(ptx80)
        verify_ptx(ptx70)
        if "tanh.approx.f32" in ptx80:
          saw_hw_tanh = True
        if "tanh.approx.f32" not in ptx70:
          saw_sw_tanh = True
        if p.extra.get("grid_stride") and "%nctaid.x" in ptx80:
          saw_gs = True
        assert "__restrict__" in p.source
      assert saw_hw_tanh and saw_sw_tanh and saw_gs
      np.testing.assert_allclose(np.asarray(_tanh_bias_3d(x, b)), np.tanh(x + b), rtol=1e-6, atol=1e-6)

      spec_a, _, _ = _adam_like_multi_out._prepare(
        (w, m, v, g, np.float32(1e-3), np.float32(0.9), np.float32(0.99)), {}, "cuda"
      )
      for k in spec_a.module.kernels:
        p = k.device
        if p is None:
          continue
        ptx = emit_ptx_kernel(p, arch="sm_80")
        assert ptx is not None
        verify_ptx(ptx)
        # 4 input arrays (w, m, v, g) must each be loaded once via ld.global.nc.v4.f32 in the vectorized path
        # (and at most once per scalar tail / unaligned fallback), with zero uncached ld.global.f32.
        assert ptx.count("ld.global.nc.v4.f32") == 4, (
          f"expected 4 cached v4 RO loads, got {ptx.count('ld.global.nc.v4.f32')}"
        )
        assert ptx.count("st.global.v4.f32") == 3
        assert ptx.count("ld.global.f32") == 0
      w_out, m_out, v_out = _adam_like_multi_out(w, m, v, g, np.float32(1e-3), np.float32(0.9), np.float32(0.99))
      m_ref = np.float32(0.9) * m + np.float32(0.1) * g
      v_ref = np.float32(0.99) * v + np.float32(0.01) * g * g
      w_ref = w - np.float32(1e-3) * m_ref / (np.sqrt(v_ref) + np.float32(1e-8))
      np.testing.assert_allclose(np.asarray(w_out), w_ref, rtol=1e-5, atol=1e-6)
      np.testing.assert_allclose(np.asarray(m_out), m_ref, rtol=1e-5, atol=1e-6)
      np.testing.assert_allclose(np.asarray(v_out), v_ref, rtol=1e-5, atol=1e-6)
  finally:
    if prev_sim is None:
      os.environ.pop("PARAKEET_CUDA_SIMULATE", None)
    else:
      os.environ["PARAKEET_CUDA_SIMULATE"] = prev_sim


@par.jit
def _flash_attn_fwd_only(q, k, v, mask):
  scale = np.float32(q.shape[-1] ** -0.5)
  scores = (q @ k.transpose((0, 1, 3, 2))) * scale
  masked = np.where(mask, scores, np.float32(-1e9))
  shifted = np.exp(masked - np.max(masked, axis=-1, keepdims=True))
  weights = shifted / np.sum(shifted, axis=-1, keepdims=True)
  return weights @ v


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_flash_register_shuffle_pv_d64_and_d80_parity():
  rng = np.random.default_rng(43)
  prev_sim = os.environ.get("PARAKEET_CUDA_SIMULATE")
  os.environ["PARAKEET_CUDA_SIMULATE"] = "1"
  try:
    for D in (64, 80):
      B, H, T = 1, 2, 48
      q = rng.standard_normal((B, H, T, D)).astype(np.float32) * 0.2
      k = rng.standard_normal((B, H, T, D)).astype(np.float32) * 0.2
      v = rng.standard_normal((B, H, T, D)).astype(np.float32) * 0.2
      mask = np.tril(np.ones((T, T), dtype=np.bool_))
      with par.options(backend="c", verify=False):
        ref = np.asarray(_flash_attn_fwd_only(q, k, v, mask))
      with par.options(backend="cuda", device_threshold=1, tensor_cores=True, verify=False):
        spec, _, _ = _flash_attn_fwd_only._prepare((q, k, v, mask), {}, "cuda")
        saw_flash = False
        for ker in spec.module.kernels:
          p = ker.device
          if p is not None and p.loop.monoidal_tile is not None:
            saw_flash = True
            assert "parakeet_shfl_bcast" in p.source
            assert (p.extra.get("tiled") or {}).get("dynamic_smem_bytes", 0) <= 53248
            assert "__restrict__" in p.source
        assert saw_flash
        out = np.asarray(_flash_attn_fwd_only(q, k, v, mask))
      np.testing.assert_allclose(out, ref, rtol=5e-3, atol=5e-3)
  finally:
    if prev_sim is None:
      os.environ.pop("PARAKEET_CUDA_SIMULATE", None)
    else:
      os.environ["PARAKEET_CUDA_SIMULATE"] = prev_sim


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
@pytest.mark.parametrize("width,values", [(37, 45), (64, 131), (80, 32)])
def test_fp32_attention_partial_tiles_and_finite_fill(monkeypatch, width, values):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(365)
  q, k = rng.normal(0, 0.2, (2, 1, 2, 39, width)).astype("f")
  v = rng.normal(0, 0.2, (1, 2, 39, values)).astype("f")
  mask = np.tri(39, dtype=bool)
  mask[3] = False
  scores = np.where(mask, (q @ k.swapaxes(-1, -2)) * np.float32(width**-0.5), np.float32(-1e9))
  numer = np.exp(scores - scores.max(axis=-1, keepdims=True))
  expected = (numer / numer.sum(axis=-1, keepdims=True)) @ v
  with par.options(backend="cuda", tensor_cores=False, device_threshold=1, device_fallback="error", verify=True):
    result = _flash_attn_fwd_only(q, k, v, mask)
    spec = _flash_attn_fwd_only.specialize(q, k, v, mask)
    assert any("parakeet_pv[8]" in plan.device.source for plan in spec.module.kernels if plan.device is not None)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)
