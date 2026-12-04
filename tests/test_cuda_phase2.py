"""Tests for Phase 2 CUDA upgrades: 3-stage BK=32 XOR-swizzled dynamic-SMEM GEMM,
vectorized float2 epilogues, and fast ex2.approx.ftz FlashAttention / online CCE."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from parakeet.backends import cuda_rt

_KEEP_CALLBACKS: list = []


def test_native_cuda_rt_dynamic_smem_forwarding():
  """Verify parakeet_cu_dispatch forwards variant dynamic_smem_bytes to cuLaunchKernel."""
  import ctypes

  try:
    rt = cuda_rt.NativeCudaRuntime(init_driver=False)
  except Exception as exc:  # noqa: BLE001
    pytest.skip(f"native cuda_rt unavailable: {exc}")

  recorded_smem: list[int] = []
  recorded_fn: list[int] = []

  LAUNCH_CB = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
  )
  ALLOC_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
  FREE_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64)
  MEMSET_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t, ctypes.c_void_p)
  HTOD_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
  DTOH_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
  SYNC_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)

  next_ptr = [0x2000_0000]

  def _launch(fn, gx, gy, gz, bx, by, bz, smem, stream, params, extra):
    recorded_fn.append(int(fn or 0))
    recorded_smem.append(int(smem))
    return 0

  def _alloc(out_p, nb):
    out_p[0] = next_ptr[0]
    next_ptr[0] += ((int(nb) + 255) & ~255) or 256
    return 0

  cbs = (
    LAUNCH_CB(_launch),
    ALLOC_CB(_alloc),
    FREE_CB(lambda p: 0),
    MEMSET_CB(lambda p, v, n, s: 0),
    HTOD_CB(lambda d, h, n, s: 0),
    DTOH_CB(lambda h, d, n: 0),
    SYNC_CB(lambda s: 0),
  )
  _KEEP_CALLBACKS.append(cbs)
  assert rt.lib.parakeet_cu_init_custom(*[ctypes.cast(cb, ctypes.c_void_p).value for cb in cbs]) == 0

  class ParakeetBuf(ctypes.Structure):
    _fields_ = [
      ("data", ctypes.c_void_p),
      ("nbytes", ctypes.c_int64),
      ("refcount", ctypes.c_int64),
      ("flags", ctypes.c_int64),
    ]

  class Ctx(ctypes.Structure):
    _fields_ = [("m", ctypes.c_int64), ("n", ctypes.c_int64), ("out", ctypes.POINTER(ParakeetBuf))]

  out_mem = (ctypes.c_float * (128 * 128))()
  parakeet_out = ParakeetBuf(ctypes.addressof(out_mem), ctypes.sizeof(out_mem), 1, 2)
  ctx = Ctx(128, 128, ctypes.pointer(parakeet_out))

  descs = (cuda_rt.ParakeetCuKDesc * 1)()
  d = descs[0]
  d.cu_fn = 0x1001
  d.is_tiled = 1
  d.block_threads = 256
  d.dynamic_smem_bytes = 98304
  d.bm = 128
  d.bn = 128
  d.n_dims = 2
  d.dim_is_var[0] = 1
  d.dim_val[0] = Ctx.m.offset
  d.dim_is_var[1] = 1
  d.dim_val[1] = Ctx.n.offset
  d.n_bufs = 1
  d.buf_offsets[0] = Ctx.out.offset
  d.buf_written[0] = 1
  d.n_variants = 2
  d.var_fn[0] = 0x1001
  d.var_bm[0] = 128
  d.var_bn[0] = 128
  d.var_bk[0] = 32
  d.var_threads[0] = 256
  d.var_smem[0] = 98304
  d.var_fn[1] = 0x1002
  d.var_bm[1] = 64
  d.var_bn[1] = 64
  d.var_bk[1] = 32
  d.var_threads[1] = 128
  d.var_smem[1] = 49152

  rt.lib.parakeet_cu_begin_call(1, 108, 0, ctypes.addressof(descs), 1, 0x9000, 0x9100, 0x9200, 0x9300, 16)
  rt.lib.parakeet_cu_begin_call_ex(0xBEEF, 0, 0)
  assert rt.lib.parakeet_cu_dispatch(0, ctypes.byref(ctx), 1, 1) == 0
  # 128x128 on 108 SMs should pick 64x64 variant (4 blocks vs 1 block) with 49152B dynamic SMEM
  assert recorded_fn == [0x1002]
  assert recorded_smem == [49152]

  # Clean up call state
  n_err = ctypes.c_int32(0)
  err_k = (ctypes.c_int32 * 4)()
  stats = (ctypes.c_int64 * 7)()
  rt.lib.parakeet_cu_end_call(None, None, 0, stats, ctypes.byref(n_err), err_k)


def test_cuda_sim_3stage_bk32_xor_swizzle_and_vec2_epilogue(tmp_path):
  """Run 3-stage BK=32 XOR-swizzled dynamic-SMEM TF32 GEMM across NN/NT/TN/TT in CUDA simulator."""
  if os.name == "nt":
    pytest.skip("CUDA simulator requires POSIX toolchain")
  script = tmp_path / "sim_p2_gemm.py"
  script.write_text("""
import numpy as np
import parakeet as par

@par.jit
def mm_nn(a, b):
  return a @ b

@par.jit
def mm_nt(a, b):
  return a @ b.T

@par.jit
def mm_tn(a, b):
  return a.T @ b

@par.jit
def mm_tt(a, b):
  return a.T @ b.T

@par.jit
def mm_fused_ep(a, b, bias):
  return np.tanh(a @ b + bias)

rng = np.random.default_rng(42)
from parakeet.backends.cuda import CudaDevice
with par.options(backend="cuda", tensor_cores=True, device_threshold=1, device_fallback="error"):
  dev = CudaDevice.get()
  launches0 = dev.launches
  for M, N, K in [(64, 64, 32), (64, 64, 64), (64, 64, 96), (64, 64, 128), (37, 53, 71)]:
    A = rng.standard_normal((M, K)).astype(np.float32)
    B = rng.standard_normal((K, N)).astype(np.float32)
    np.testing.assert_allclose(np.asarray(mm_nn(A, B)), A @ B, atol=2e-2, rtol=1e-2)
    B_t = np.ascontiguousarray(B.T)
    np.testing.assert_allclose(np.asarray(mm_nt(A, B_t)), A @ B, atol=2e-2, rtol=1e-2)
    A_t = np.ascontiguousarray(A.T)
    np.testing.assert_allclose(np.asarray(mm_tn(A_t, B)), A @ B, atol=2e-2, rtol=1e-2)
    np.testing.assert_allclose(np.asarray(mm_tt(A_t, B_t)), A @ B, atol=2e-2, rtol=1e-2)
    bias = rng.standard_normal((1, N)).astype(np.float32)
    np.testing.assert_allclose(np.asarray(mm_fused_ep(A, B, bias)), np.tanh(A @ B + bias), atol=2e-2, rtol=1e-2)
  assert dev.launches > launches0, "expected GEMM kernels to execute on CUDA"

  A64 = rng.standard_normal((64, 64)).astype(np.float32)
  B64 = rng.standard_normal((64, 64)).astype(np.float32)
  spec = mm_nn.specialize(A64, B64)
  src = spec.module.kernels[0].device.source
  assert "PARAKEET_EXTERN_SMEM(parakeet_dyn_smem);" in src
  assert "parakeet_cp_async_wait_1();" in src
  assert "make_float2(" in src
  assert spec.module.kernels[0].device.extra["tiled"]["dynamic_smem_bytes"] >= 36864
print("OK")
""")
  env = dict(os.environ)
  env.setdefault("PARAKEET_CUDA_SIMULATE", "1")
  proc = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=False)
  assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
  assert "OK" in proc.stdout


def test_cuda_sim_flash_attn_and_cce_phase2(tmp_path):
  """Verify FlashAttention-2 register-direct fwd/bwd and BK=32 XOR-swizzled online CCE in CUDA simulator."""
  if os.name == "nt":
    pytest.skip("CUDA simulator requires POSIX toolchain")
  script = tmp_path / "sim_p2_monoidal.py"
  script.write_text("""
import numpy as np
import parakeet as par

@par.jit
def causal_attn_fwd(q, k, v):
  t = q.shape[1]
  d = q.shape[2]
  scale = np.float32(d ** -0.5)
  scores = (q @ k.transpose((0, 2, 1))) * scale
  i_idx = np.arange(t)[:, None]
  j_idx = np.arange(t)[None, :]
  masked = np.where(j_idx <= i_idx, scores, np.float32(-1e9))
  m = np.max(masked, axis=-1, keepdims=True)
  e = np.exp(masked - m)
  w = e / np.sum(e, axis=-1, keepdims=True)
  return w @ v

def _attn_loss(q, k, v):
  return np.sum(causal_attn_fwd(q, k, v) ** 2)

@par.jit
def causal_attn_vg(q, k, v):
  return par.value_and_grad(_attn_loss, wrt=(0, 1, 2))(q, k, v)

@par.jit
def masked_attn_fwd(q, k, v, mask):
  d = q.shape[2]
  scale = np.float32(d ** -0.5)
  scores = (q @ k.transpose((0, 2, 1))) * scale
  masked = np.where(mask, scores, np.float32(-1e9))
  m = np.max(masked, axis=-1, keepdims=True)
  e = np.exp(masked - m)
  w = e / np.sum(e, axis=-1, keepdims=True)
  return w @ v

@par.jit
def linear_ce_fwd(h, w, tgt):
  logits = h @ w.T
  m = np.max(logits, axis=-1, keepdims=True)
  lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=-1))
  picked = logits[np.arange(h.shape[0]), tgt]
  return np.mean(lse - picked)

def _ce_loss(h, w, tgt):
  return linear_ce_fwd(h, w, tgt)

@par.jit
def linear_ce_vg(h, w, tgt):
  return par.value_and_grad(_ce_loss, wrt=(0, 1))(h, w, tgt)

rng = np.random.default_rng(7)
from parakeet.backends.cuda import CudaDevice
with par.options(backend="cuda", tensor_cores=True, device_threshold=1, device_fallback="error"):
  dev = CudaDevice.get()
  launches0 = dev.launches
  # 1. Causal FlashAttention forward + backward (D=64 hoisted fast path, D=32, and D=96 fallback)
  for B, T, D in [(2, 64, 64), (1, 96, 32), (1, 96, 96)]:
    q = (rng.standard_normal((B, T, D)) * 0.25).astype(np.float32)
    k = (rng.standard_normal((B, T, D)) * 0.25).astype(np.float32)
    v = (rng.standard_normal((B, T, D)) * 0.25).astype(np.float32)
    # Reference on numpy
    s_ref = (q @ k.transpose((0, 2, 1))) * np.float32(D ** -0.5)
    mask = np.arange(T)[None, :] <= np.arange(T)[:, None]
    s_ref = np.where(mask, s_ref, np.float32(-1e9))
    m_ref = np.max(s_ref, axis=-1, keepdims=True)
    e_ref = np.exp(s_ref - m_ref)
    p_ref = e_ref / np.sum(e_ref, axis=-1, keepdims=True)
    o_ref = p_ref @ v
    o_gpu = np.asarray(causal_attn_fwd(q, k, v))
    np.testing.assert_allclose(o_gpu, o_ref, atol=5e-3, rtol=5e-3)

    # Compare value_and_grad against CPU backend
    loss_g, (dq_g, dk_g, dv_g) = causal_attn_vg(q, k, v)
    with par.options(backend="c"):
      loss_c, (dq_c, dk_c, dv_c) = causal_attn_vg(q, k, v)
    np.testing.assert_allclose(float(loss_g), float(loss_c), atol=1e-2, rtol=1e-2)
    np.testing.assert_allclose(np.asarray(dq_g), np.asarray(dq_c), atol=1e-2, rtol=1e-2)
    np.testing.assert_allclose(np.asarray(dk_g), np.asarray(dk_c), atol=1e-2, rtol=1e-2)
    np.testing.assert_allclose(np.asarray(dv_g), np.asarray(dv_c), atol=1e-2, rtol=1e-2)

  # 1b. Explicit boolean mask buffer (exercises 64-bit unsigned long long parakeet_sh_mask for BN=64)
  qm = (rng.standard_normal((1, 96, 64)) * 0.25).astype(np.float32)
  km = (rng.standard_normal((1, 96, 64)) * 0.25).astype(np.float32)
  vm = (rng.standard_normal((1, 96, 64)) * 0.25).astype(np.float32)
  mask_buf = (np.arange(96)[None, :] <= np.arange(96)[:, None]) & (np.arange(96)[None, :] >= np.arange(96)[:, None] - 48)
  s_m = np.where(mask_buf, (qm @ km.transpose((0, 2, 1))) * np.float32(64 ** -0.5), np.float32(-1e9))
  m_m = np.max(s_m, axis=-1, keepdims=True)
  e_m = np.exp(s_m - m_m)
  o_m_ref = (e_m / np.sum(e_m, axis=-1, keepdims=True)) @ vm
  np.testing.assert_allclose(np.asarray(masked_attn_fwd(qm, km, vm, mask_buf)), o_m_ref, atol=5e-3, rtol=5e-3)
  assert dev.launches > launches0, "expected FlashAttention kernels to execute on CUDA"

  # Verify Phase 2 fast ex2.approx.ftz + BN=64 dynamic SMEM + float4 coalesced loads FlashAttention codegen
  spec_fa = causal_attn_fwd.specialize(qm, km, vm)
  fa_srcs = [k_.device.source for k_ in spec_fa.module.kernels if k_.device is not None]
  assert any("parakeet_exp2_approx_f32" in s and "PARAKEET_EXTERN_SMEM(parakeet_dyn_smem);" in s and "*(const float4*)parakeet_gp" in s for s in fa_srcs)

  # 2. Cut Cross-Entropy forward + backward (BK=32 XOR-swizzled dynamic SMEM + ex2.approx.ftz)
  launches_ce = dev.launches
  M, K, V = 64, 64, 160
  h = (rng.standard_normal((M, K)) * 0.25).astype(np.float32)
  w = (rng.standard_normal((V, K)) * 0.25).astype(np.float32)
  tgt = rng.integers(0, V, size=(M,), dtype=np.int64)
  logits_ref = h @ w.T
  m_r = np.max(logits_ref, axis=-1, keepdims=True)
  lse_r = m_r[:, 0] + np.log(np.sum(np.exp(logits_ref - m_r), axis=-1))
  ce_ref = float(np.mean(lse_r - logits_ref[np.arange(M), tgt]))
  ce_gpu = float(linear_ce_fwd(h, w, tgt))
  np.testing.assert_allclose(ce_gpu, ce_ref, atol=5e-3, rtol=5e-3)

  ce_g, (dh_g, dw_g) = linear_ce_vg(h, w, tgt)
  with par.options(backend="c"):
    ce_c, (dh_c, dw_c) = linear_ce_vg(h, w, tgt)
  np.testing.assert_allclose(float(ce_g), float(ce_c), atol=1e-2, rtol=1e-2)
  np.testing.assert_allclose(np.asarray(dh_g), np.asarray(dh_c), atol=1e-2, rtol=1e-2)
  np.testing.assert_allclose(np.asarray(dw_g), np.asarray(dw_c), atol=1e-2, rtol=1e-2)
  assert dev.launches > launches_ce, "expected CCE kernels to execute on CUDA"

  spec_ce = linear_ce_fwd.specialize(h, w, tgt)
  ce_srcs = [k_.device.source for k_ in spec_ce.module.kernels if k_.device is not None]
  assert any("parakeet_exp2_approx_f32" in s and "PARAKEET_EXTERN_SMEM(parakeet_dyn_smem);" in s for s in ce_srcs)

print("OK_MONOIDAL")
""")
  env = dict(os.environ)
  env.setdefault("PARAKEET_CUDA_SIMULATE", "1")
  proc = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=False)
  assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
  assert "OK_MONOIDAL" in proc.stdout
