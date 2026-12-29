"""Hardware-agnostic CUDA verification suite driven purely by TargetProfile.

Runs identically on any attached NVIDIA GPU (SM75 T4, SM80 A100, SM89 L4/4090,
SM90a H100, SM100a B200, SM120 RTX 50-series) or in the CUDA simulator
(``PARAKEET_CUDA_SIMULATE=1``), without hardcoding GPU names or architecture
flags in user code. Automatically exercises:
  1. TargetProfile self-consistency and driver capability probes.
  2. Auto-selected compiled GEMM (FP32 SIMT, TF32, FP16, optional BF16) across
     full, short-K, Split-K (256x256x64), prime/edge, transposed, batched, and
     fused bias+ReLU/GELU epilogues against float64 NumPy.
  3. Causal FlashAttention (full + edge sequence lengths) and Direct PTX JIT.
  4. When ``profile.async_copy_kind == "tma"`` (Hopper SM90a / Blackwell SM100a):
     warp-specialized TMA + CTA cluster multicast, odd-grid non-cluster fallback,
     GPU-resident same-pointer distinct-stride TMA views, and explicit modern
     MMA (``wgmma`` / ``tcgen05`` + TMEM) parity.
  5. Specialization cache key separation across matrix-unit override policies.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import cuda as cuda_mod
from parakeet.backends import kernel_lower_tiled as tiled_gpu
from parakeet.backends.kernel_lower_tiled import select_cuda_matrix_unit_backend


def _cuda_usable() -> bool:
  return os.environ.get("PARAKEET_CUDA_SIMULATE") == "1" or par.available_backends().get("cuda") == "ok"


_REQUIRE_CUDA = pytest.mark.skipif(not _cuda_usable(), reason="CUDA backend/simulator unavailable")


def test_call_key_and_bound_pins_resist_spec_address_reuse():
  """Both unbound _call_key and BoundPins must use one stable per-specialization UID."""
  from parakeet.backends.device import BoundPins, spec_uid

  class _DummySpec:
    pass

  class _DummyPin:
    def __init__(self, arr):
      self._host = arr
      self._dev_buf = None
      self._addr = arr.ctypes.data
      self._nbytes = arr.nbytes

  arr = np.zeros((16, 16), dtype=np.float32)
  pin_obj = _DummyPin(arr)

  seen_uids: set[int] = set()
  seen_unbound: set[int] = set()
  seen_bound_empty: set[int] = set()
  seen_bound_empty_ctrl: set[int] = set()
  seen_bound_pinned: set[int] = set()
  seen_bound_pinned_ctrl: set[int] = set()
  seen_ids: set[int] = set()
  reused_addr = False

  for _ in range(64):
    sp = _DummySpec()
    if id(sp) in seen_ids:
      reused_addr = True
    seen_ids.add(id(sp))

    uid = spec_uid(sp)
    assert uid == cuda_mod.CudaDevice._spec_uid(sp)
    assert uid not in seen_uids
    seen_uids.add(uid)

    # Unbound key matches BoundPins(empty) key for the same specialization & layout
    bp_empty = BoundPins([], sp, [arr])
    bp_pinned = BoundPins([(pin_obj, False)], sp, [arr])
    k_unbound = cuda_mod.CudaDevice._call_key(sp, [arr], pinned=[])
    k_bound_empty = cuda_mod.CudaDevice._call_key(sp, [arr], pinned=bp_empty)
    assert k_unbound == k_bound_empty

    k_unbound_ctrl = cuda_mod.CudaDevice._call_key(sp, [arr], pinned=[], ctrl_scalars=(1, 7))
    k_bound_empty_ctrl = cuda_mod.CudaDevice._call_key(sp, [arr], pinned=bp_empty, ctrl_scalars=(1, 7))
    assert k_unbound_ctrl == k_bound_empty_ctrl
    assert k_bound_empty_ctrl != k_bound_empty

    k_bound_pin = cuda_mod.CudaDevice._call_key(sp, [arr], pinned=bp_pinned)
    k_bound_pin_ctrl = cuda_mod.CudaDevice._call_key(sp, [arr], pinned=bp_pinned, ctrl_scalars=(1, 7))
    assert k_bound_pin != k_bound_empty
    assert k_bound_pin_ctrl != k_bound_pin

    assert k_unbound not in seen_unbound
    assert k_bound_empty not in seen_bound_empty
    assert k_bound_empty_ctrl not in seen_bound_empty_ctrl
    assert k_bound_pin not in seen_bound_pinned
    assert k_bound_pin_ctrl not in seen_bound_pinned_ctrl

    seen_unbound.add(k_unbound)
    seen_bound_empty.add(k_bound_empty)
    seen_bound_empty_ctrl.add(k_bound_empty_ctrl)
    seen_bound_pinned.add(k_bound_pin)
    seen_bound_pinned_ctrl.add(k_bound_pin_ctrl)
    del sp, bp_empty, bp_pinned

  assert reused_addr, "expected CPython allocator to reuse a short-lived spec address"


@par.jit
def _mm(a, b):
  return a @ b


@par.jit
def _mm_nt(a, b):
  return a @ b.T


@par.jit
def _mm_tn(a, b):
  return a.T @ b


@par.jit
def _mm_bias_relu(a, b, bias):
  return np.maximum(a @ b + bias, np.float32(0.0))


@par.jit
def _mm_bias_gelu(a, b, bias):
  return par.nn.gelu(a @ b + bias)


@par.jit
def _causal_attn(q, k, v):
  scale = np.float32(1.0 / np.sqrt(q.shape[-1]))
  scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
  t = q.shape[-2]
  mask = np.arange(t)[:, None] >= np.arange(t)[None, :]
  masked = np.where(mask, scores, np.float32(-1e9))
  m = np.max(masked, axis=-1, keepdims=True)
  w = np.exp(masked - m)
  w = w / np.sum(w, axis=-1, keepdims=True)
  return np.matmul(w, v)


@_REQUIRE_CUDA
def test_target_profile_and_cache_key_consistency(monkeypatch):
  prof = par.target_profile("cuda")
  assert prof.kind == "cuda"
  cc = prof.compute_capability
  if cc >= (9, 0):
    assert prof.async_copy_kind == "tma"
    assert prof.supports_stmatrix is True
    assert prof.supports_tma_store is True
    if cc < (12, 0):
      assert prof.max_cluster_size >= 16
      assert prof.has_dsmem is True
  if (10, 0) <= cc < (12, 0):
    assert prof.tmem_columns == 512
    assert prof.ptx_target.startswith("sm_100")
  elif cc == (9, 0):
    assert prof.ptx_target == "sm_90a"

  # Auto mode promotes verified Hopper SM90a wgmma and Blackwell SM100a tcgen05 on GEMMs
  # (gated on uses_tma=True in tiled_gpu), while keeping FlashAttention and tiny shapes on mma.sync.
  want_auto_gemm = (
    "tcgen05"
    if ((10, 0) <= cc < (12, 0) and prof.tmem_columns > 0 and prof.supports_arch_accelerated())
    else ("wgmma" if (cc == (9, 0) and prof.supports_arch_accelerated()) else None)
  )
  assert select_cuda_matrix_unit_backend(prof, "float32", workload="gemm") == want_auto_gemm
  assert select_cuda_matrix_unit_backend(prof, "float16", workload="gemm") == want_auto_gemm
  assert select_cuda_matrix_unit_backend(prof, "float32", m_hi=32, n_hi=32, k_hi=32, workload="gemm") is None
  assert select_cuda_matrix_unit_backend(prof, "float32", workload="flash") is None

  # Backend cache_key differentiates PARAKEET_CUDA_MODERN_MMA policy
  from parakeet.api import get_backend

  bk = get_backend("cuda")
  monkeypatch.delenv("PARAKEET_CUDA_MODERN_MMA", raising=False)
  k_auto = bk.cache_key()
  monkeypatch.setenv("PARAKEET_CUDA_MODERN_MMA", "1")
  k_on = bk.cache_key()
  monkeypatch.setenv("PARAKEET_CUDA_MODERN_MMA", "0")
  k_off = bk.cache_key()
  assert len({k_auto, k_on, k_off}) == 3

  # Native runtime fallback dispatch never retains a stale device callback across resets
  from parakeet.backends import cuda_rt as cuda_rt_mod

  assert "rt->py_fallback = NULL;" in cuda_rt_mod.CUDA_RT_SOURCE
  assert "t_rt.py_fallback = (parakeet_py_fallback_fn)py_fallback;" in cuda_rt_mod.CUDA_RT_SOURCE


@_REQUIRE_CUDA
@pytest.mark.parametrize(
  ("dt_name", "np_dt", "tc", "rtol", "atol"),
  [
    ("fp32", np.float32, False, 1e-3, 1e-3),
    ("tf32", np.float32, True, 3e-2, 3e-2),
    ("fp16", np.float16, False, 2e-2, 2e-2),
  ],
)
def test_hardware_agnostic_compiled_gemm_and_epilogues(dt_name, np_dt, tc, rtol, atol):
  rng = np.random.default_rng(2026)
  # Includes (256, 256, 64) Split-K + multi-stage cp.async, short-K (8, 16), and prime edge tiles.
  shapes = [(256, 256, 64), (128, 128, 8), (128, 128, 16), (131, 137, 67), (65, 63, 17)]
  with par.options(backend="cuda", blas=False, tensor_cores=tc, device_threshold=1, device_fallback="error"):
    for m, n, k in shapes:
      a = (rng.standard_normal((m, k)) * 0.15).astype(np_dt)
      b = (rng.standard_normal((k, n)) * 0.15).astype(np_dt)
      ref = a.astype(np.float64) @ b.astype(np.float64)
      got = np.asarray(_mm(a, b), dtype=np.float64)
      np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol)

    # Transposed, fused bias+ReLU, fused bias+GELU, and batched GEMM
    a = (rng.standard_normal((131, 67)) * 0.15).astype(np_dt)
    bt = (rng.standard_normal((137, 67)) * 0.15).astype(np_dt)
    np.testing.assert_allclose(
      np.asarray(_mm_nt(a, bt), dtype=np.float64), a.astype(np.float64) @ bt.astype(np.float64).T, rtol=rtol, atol=atol
    )
    at = (rng.standard_normal((67, 131)) * 0.15).astype(np_dt)
    b = (rng.standard_normal((67, 137)) * 0.15).astype(np_dt)
    np.testing.assert_allclose(
      np.asarray(_mm_tn(at, b), dtype=np.float64), at.astype(np.float64).T @ b.astype(np.float64), rtol=rtol, atol=atol
    )
    bias = (rng.standard_normal((137,)) * 0.1).astype(np.float32)
    x_ref = a.astype(np.float64) @ b.astype(np.float64) + bias.astype(np.float64)
    np.testing.assert_allclose(
      np.asarray(_mm_bias_relu(a, b, bias), dtype=np.float64), np.maximum(x_ref, 0.0), rtol=rtol, atol=atol
    )
    gelu_ref = 0.5 * x_ref * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x_ref + 0.044715 * x_ref**3)))
    np.testing.assert_allclose(np.asarray(_mm_bias_gelu(a, b, bias), dtype=np.float64), gelu_ref, rtol=rtol, atol=atol)
    ba = (rng.standard_normal((3, 64, 32)) * 0.15).astype(np_dt)
    bb = (rng.standard_normal((3, 32, 64)) * 0.15).astype(np_dt)
    np.testing.assert_allclose(
      np.asarray(_mm(ba, bb), dtype=np.float64), ba.astype(np.float64) @ bb.astype(np.float64), rtol=rtol, atol=atol
    )


@_REQUIRE_CUDA
def test_hardware_agnostic_causal_flash_and_direct_ptx():
  rng = np.random.default_rng(77)
  for b, h, t, d in ((2, 2, 128, 64), (1, 2, 71, 64)):
    q = (rng.standard_normal((b, h, t, d)) * 0.2).astype(np.float32)
    k = (rng.standard_normal((b, h, t, d)) * 0.2).astype(np.float32)
    v = (rng.standard_normal((b, h, t, d)) * 0.2).astype(np.float32)
    qd, kd, vd = q.astype(np.float64), k.astype(np.float64), v.astype(np.float64)
    sc = (qd @ np.swapaxes(kd, -1, -2)) / np.sqrt(d)
    sc = np.where(np.arange(t)[:, None] >= np.arange(t)[None, :], sc, -1e9)
    sc -= np.max(sc, axis=-1, keepdims=True)
    w = np.exp(sc)
    w /= np.sum(w, axis=-1, keepdims=True)
    ref = w @ vd
    with par.options(backend="cuda", blas=False, tensor_cores=True, device_threshold=1, device_fallback="error"):
      got = np.asarray(_causal_attn(q, k, v), dtype=np.float64)
    np.testing.assert_allclose(got, ref, rtol=3e-2, atol=3e-2)

  # Direct PTX JIT path (FP32 + FP16)
  for dt, tol in ((np.float32, 1e-3), (np.float16, 2e-2)):
    a = (rng.standard_normal((131, 67)) * 0.15).astype(dt)
    b = (rng.standard_normal((67, 137)) * 0.15).astype(dt)
    ref = a.astype(np.float64) @ b.astype(np.float64)
    with par.options(
      backend="cuda", blas=False, tensor_cores=False, cuda_compiler="ptx", device_threshold=1, device_fallback="error"
    ):
      got = np.asarray(_mm(a, b), dtype=np.float64)
    np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)


@_REQUIRE_CUDA
def test_hardware_agnostic_tma_cluster_and_modern_mma_when_supported(monkeypatch):
  prof = par.target_profile("cuda")
  if prof.async_copy_kind != "tma":
    pytest.skip(f"Device {prof.name} (cc={prof.compute_capability}) does not support TMA/clusters")

  rng = np.random.default_rng(99)
  orig_gen = tiled_gpu.generate_tiled_gpu_kernel

  def _ws_gen(*args, **kwargs):
    kwargs["warp_specialized"] = True
    return orig_gen(*args, **kwargs)

  monkeypatch.setattr(tiled_gpu, "generate_tiled_gpu_kernel", _ws_gen)
  monkeypatch.setattr(cuda_mod, "generate_tiled_gpu_kernel", _ws_gen)

  @par.jit
  def _mm_ws(x, y):
    return x @ y

  @par.jit
  def _mm_stride2(a_full, b_mat):
    return a_full[::2, :] @ b_mat

  @par.jit
  def _mm_stride1(a_full, b_mat):
    return a_full[:128, :] @ b_mat

  with par.options(backend="cuda", blas=False, tensor_cores=False, device_threshold=1, device_fallback="error"):
    # Even cluster grid, odd-grid non-cluster fallback, and edge tile
    for m, n, k in ((256, 256, 128), (192, 192, 128), (131, 137, 67)):
      a = (rng.standard_normal((m, k)) * 0.15).astype(np.float16)
      b = (rng.standard_normal((k, n)) * 0.15).astype(np.float16)
      got = np.asarray(_mm_ws(a, b), dtype=np.float64)
      np.testing.assert_allclose(got, a.astype(np.float64) @ b.astype(np.float64), rtol=2e-2, atol=2e-2)

    # GPU-resident views sharing the same base pointer with distinct row strides
    big = (rng.standard_normal((256, 256)) * 0.15).astype(np.float16)
    b2 = (rng.standard_normal((256, 256)) * 0.15).astype(np.float16)
    big_d = par.to_device(big, backend="cuda")
    b2_d = par.to_device(b2, backend="cuda")
    np.testing.assert_allclose(
      np.asarray(_mm_stride2(big_d, b2_d), dtype=np.float64),
      big[::2, :].astype(np.float64) @ b2.astype(np.float64),
      rtol=2e-2,
      atol=2e-2,
    )
    np.testing.assert_allclose(
      np.asarray(_mm_stride1(big_d, b2_d), dtype=np.float64),
      big[:128, :].astype(np.float64) @ b2.astype(np.float64),
      rtol=2e-2,
      atol=2e-2,
    )

  # Explicit modern MMA (wgmma on SM90a / tcgen05+TMEM on SM100a)
  monkeypatch.setattr(tiled_gpu, "generate_tiled_gpu_kernel", orig_gen)
  monkeypatch.setattr(cuda_mod, "generate_tiled_gpu_kernel", orig_gen)
  monkeypatch.setenv("PARAKEET_CUDA_MODERN_MMA", "1")
  a = (rng.standard_normal((256, 128)) * 0.15).astype(np.float16)
  b = (rng.standard_normal((128, 256)) * 0.15).astype(np.float16)
  with par.options(backend="cuda", blas=False, tensor_cores=False, device_threshold=1, device_fallback="error"):
    got = np.asarray(_mm(a, b), dtype=np.float64)
  np.testing.assert_allclose(got, a.astype(np.float64) @ b.astype(np.float64), rtol=2e-2, atol=2e-2)
