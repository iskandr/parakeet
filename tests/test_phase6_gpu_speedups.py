"""Tests for Phase 6 GPU speedups:
- Direct PTX v4.f32 vectorization for flat and chunk grid-stride maps (aligned, odd-tail, odd-width).
- Hoisted 32-bit/pow2 PTX unravel and read-only cache (`ld.global.nc`) in column_reduce & warp_reduce.
- Register-direct bn=64, bm=32 TF32 FlashAttention backward (D<=64 hoisted & D>64 fallback) and
  register-blocked FP32 FlashAttention backward.
- TF32 ldmatrix.x4 + fused float2 GEMM epilogue stores + `const __restrict__` read-only pointers.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.ptx import emit_ptx_kernel, verify_ptx


@par.jit
def _flat_elem_f32(a, b, c):
  return (a * np.float32(0.9) + b * np.float32(0.1)) / (np.sqrt(c) + np.float32(1e-5))


@par.jit
def _chunk_row_add_f32(x, bias):
  return x + bias


@par.jit
def _col_sum_3d(x):
  return np.sum(x, axis=(0, 1))


@par.jit
def _fused_gemm_tanh_bwd(dout, w, h_pre, b):
  t = np.tanh(h_pre + b)
  return (dout @ w.T) * (np.float32(1.0) - t * t)


@par.jit
def _attn_loss_masked(q, k, v, mask):
  scale = np.float32(q.shape[-1] ** -0.5)
  s = (q @ k.transpose((0, 1, 3, 2))) * scale
  s = np.where(mask, s, np.float32(-1e9))
  e = np.exp(s - np.max(s, axis=-1, keepdims=True))
  p = e / np.sum(e, axis=-1, keepdims=True)
  o = p @ v
  return np.sum(o * o)


@par.jit
def _attn_loss_unmasked(q, k, v):
  scale = np.float32(q.shape[-1] ** -0.5)
  s = (q @ k.transpose((0, 1, 3, 2))) * scale
  e = np.exp(s - np.max(s, axis=-1, keepdims=True))
  p = e / np.sum(e, axis=-1, keepdims=True)
  o = p @ v
  return np.sum(o * o)


_grad_attn_masked = par.grad(_attn_loss_masked, argnum=(0, 1, 2))
_grad_attn_unmasked = par.grad(_attn_loss_unmasked, argnum=(0, 1, 2))


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_ptx_vec4_flat_and_chunk_and_col_reduce_fast_unravel():
  rng = np.random.default_rng(61)
  prev_sim = os.environ.get("PARAKEET_CUDA_SIMULATE")
  os.environ["PARAKEET_CUDA_SIMULATE"] = "1"
  try:
    with par.options(backend="cuda", device_threshold=1, verify=False):
      # Flat v4.f32 map (aligned multiple of 4 and odd tail)
      for n in (256, 259):
        a = rng.standard_normal(n).astype(np.float32)
        b = rng.standard_normal(n).astype(np.float32)
        c = np.abs(rng.standard_normal(n)).astype(np.float32) + np.float32(0.1)
        spec, _, _ = _flat_elem_f32._prepare((a, b, c), {}, "cuda")
        ptx_list = [emit_ptx_kernel(k.device, arch="sm_80") for k in spec.module.kernels if k.device is not None]
        assert any(t and "ld.global.nc.v4.f32" in t and "st.global.v4.f32" in t for t in ptx_list)
        for t in ptx_list:
          if t:
            verify_ptx(t)
        got = np.asarray(_flat_elem_f32(a, b, c))
        ref = (a * np.float32(0.9) + b * np.float32(0.1)) / (np.sqrt(c) + np.float32(1e-5))
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)

      # Chunk v4.f32 map (width multiple of 4 and odd width fallback)
      for w in (32, 35):
        x = rng.standard_normal((16, w)).astype(np.float32)
        bias = rng.standard_normal((w,)).astype(np.float32)
        spec, _, _ = _chunk_row_add_f32._prepare((x, bias), {}, "cuda")
        ptx_list = [emit_ptx_kernel(k.device, arch="sm_80") for k in spec.module.kernels if k.device is not None]
        assert any(t and "st.global.v4.f32" in t for t in ptx_list)
        for t in ptx_list:
          if t:
            verify_ptx(t)
        np.testing.assert_allclose(np.asarray(_chunk_row_add_f32(x, bias)), x + bias, rtol=1e-6, atol=1e-6)

      # Column reduce: hoisted fast divmod + ld.global.nc (no raw rem.s64 in unravel)
      x3 = rng.standard_normal((8, 64, 64)).astype(np.float32)
      spec_c, _, _ = _col_sum_3d._prepare((x3,), {}, "cuda")
      saw_col = False
      for k in spec_c.module.kernels:
        p = k.device
        if p is not None and p.loop.column_reduce is not None:
          saw_col = True
          ptx = emit_ptx_kernel(p, arch="sm_80")
          assert ptx is not None
          verify_ptx(ptx)
          assert "ld.global.nc.f32" in ptx
          # Vectorized linearized v4.f32 loads or hoisted fast unsigned divmod replace raw rem.s64 in unravel
          assert "rem.s64" not in ptx
          assert "ld.global.nc.v4.f32" in ptx or "L_udm_" in ptx or "shr.u64" in ptx or "bfind.u32" in ptx
      assert saw_col
      np.testing.assert_allclose(np.asarray(_col_sum_3d(x3)), np.sum(x3, axis=(0, 1)), rtol=1e-4, atol=1e-4)
  finally:
    if prev_sim is None:
      os.environ.pop("PARAKEET_CUDA_SIMULATE", None)
    else:
      os.environ["PARAKEET_CUDA_SIMULATE"] = prev_sim


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_tf32_ldmatrix_and_fused_float2_epilogue():
  rng = np.random.default_rng(62)
  M, K, N = 128, 64, 128
  dout = rng.standard_normal((M, K)).astype(np.float32) * 0.25
  w = rng.standard_normal((N, K)).astype(np.float32) * 0.25
  h_pre = rng.standard_normal((M, N)).astype(np.float32) * 0.25
  b = rng.standard_normal((N,)).astype(np.float32) * 0.25
  prev_sim = os.environ.get("PARAKEET_CUDA_SIMULATE")
  os.environ["PARAKEET_CUDA_SIMULATE"] = "1"
  try:
    with par.options(backend="cuda", device_threshold=1, tensor_cores=True, blas=False, verify=False):
      spec, _, _ = _fused_gemm_tanh_bwd._prepare((dout, w, h_pre, b), {}, "cuda")
      saw_ldm = False
      saw_vec2 = False
      saw_const_restrict = False
      for k in spec.module.kernels:
        p = k.device
        if p is not None and p.loop.shared_tile is not None:
          if "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in p.source:
            saw_ldm = True
          if "make_float2(parakeet_v0, parakeet_v1)" in p.source:
            saw_vec2 = True
          if "const float* __restrict__" in p.source:
            saw_const_restrict = True
      assert saw_ldm and saw_vec2 and saw_const_restrict
      got = np.asarray(_fused_gemm_tanh_bwd(dout, w, h_pre, b))
    t = np.tanh(h_pre + b)
    ref = (dout @ w.T) * (np.float32(1.0) - t * t)
    np.testing.assert_allclose(got, ref, rtol=1e-3, atol=1e-3)
  finally:
    if prev_sim is None:
      os.environ.pop("PARAKEET_CUDA_SIMULATE", None)
    else:
      os.environ["PARAKEET_CUDA_SIMULATE"] = prev_sim


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_flash_bwd_bn64_bm32_tf32_and_fp32_register_blocked():
  rng = np.random.default_rng(63)
  prev_sim = os.environ.get("PARAKEET_CUDA_SIMULATE")
  os.environ["PARAKEET_CUDA_SIMULATE"] = "1"
  try:
    for T, D, masked, tc in ((64, 64, True, True), (70, 80, True, True), (48, 64, False, False)):
      q = rng.standard_normal((1, 2, T, D)).astype(np.float32) * 0.25
      k = rng.standard_normal((1, 2, T, D)).astype(np.float32) * 0.25
      v = rng.standard_normal((1, 2, T, D)).astype(np.float32) * 0.25
      if masked:
        m = np.tril(np.ones((T, T), dtype=np.bool_))
        with par.options(backend="c", verify=False):
          ref = _grad_attn_masked(q, k, v, m)
        with par.options(backend="cuda", device_threshold=1, tensor_cores=tc, verify=False):
          got = _grad_attn_masked(q, k, v, m)
      else:
        with par.options(backend="c", verify=False):
          ref = _grad_attn_unmasked(q, k, v)
        with par.options(backend="cuda", device_threshold=1, tensor_cores=tc, verify=False):
          got = _grad_attn_unmasked(q, k, v)
      for a, b in zip(ref, got, strict=True):
        a_np, b_np = np.asarray(a), np.asarray(b)
        rel = float(np.max(np.abs(a_np - b_np))) / max(1e-6, float(np.max(np.abs(a_np))))
        assert rel < 1e-2, f"T={T} D={D} masked={masked} tc={tc}: rel={rel}"
  finally:
    if prev_sim is None:
      os.environ.pop("PARAKEET_CUDA_SIMULATE", None)
    else:
      os.environ["PARAKEET_CUDA_SIMULATE"] = prev_sim


def _scalar_ce_loss(x, labels):
  keep = labels != -100
  shifted = x - np.max(x, axis=1, keepdims=True)
  log_denom = np.log(np.sum(np.exp(shifted), axis=1))
  picked = shifted[np.arange(x.shape[0]), labels]
  losses = np.where(keep, -(picked - log_denom), 0)
  total = np.sum(losses.reshape((1, -1)), axis=1)
  count = np.sum(keep.reshape((1, -1)), axis=1).astype(x.dtype)
  return (total / count).reshape(())


def test_split_vjp_preserves_0d_reshaped_output():
  from parakeet.transforms.vjp_split import compile_split_vjp

  rng = np.random.default_rng(64)
  x = rng.standard_normal((16, 32)).astype(np.float32)
  labels = rng.integers(0, 32, size=(16,), dtype=np.int64)
  built = compile_split_vjp(par.jit(_scalar_ce_loss), (x, labels), "multicore")
  assert built is not None
  split, passed = built
  raw_out, saved_bufs, saved_scalars = split.fwd_spec.run(passed)
  assert np.asarray(raw_out).shape == ()
  ct = np.array(1.0, dtype=np.float32)
  grads = split.bwd_spec.run([*passed, *saved_bufs, *saved_scalars, ct])
  ref_val, ref_grad = par.value_and_grad(_scalar_ce_loss)(x, labels)
  np.testing.assert_allclose(raw_out, ref_val, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(grads[0], ref_grad, rtol=1e-5, atol=1e-5)


def test_fast_args_accepts_device_array_subclass():
  from parakeet.api import DeviceArray

  class _SubDeviceArray(DeviceArray):
    pass

  @par.jit
  def _add_one(x):
    return x + np.float32(1.0)

  x = np.arange(8, dtype=np.float32)
  spec, _, _ = _add_one._prepare((x,), {}, "c")
  sub = _SubDeviceArray(x, None, 0)
  out = spec.run([sub])
  np.testing.assert_allclose(out, x + 1.0)
