"""Tests for hardware matrix-unit monoidal GPU kernels
(CUDA ``64x32x32`` ``nvcuda::wmma`` TF32 Tensor Cores and Apple Metal ``32x32x32`` ``simdgroup_matrix``)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

import parakeet as pk
from examples.algebraic_gallery import (
  causal_flash_attention,
  cut_cross_entropy,
  gqa_attention,
  sliding_window_attention,
)


@pk.jit
def _bool_masked_attention(q, k, v, mask):
  scale = np.float32(1.0 / np.sqrt(np.float32(q.shape[-1])))
  s = np.where(mask, (q @ k.T) * scale, np.float32(-1e9))
  e = np.exp(s - np.max(s, axis=-1, keepdims=True))
  return (e / np.sum(e, axis=-1, keepdims=True)) @ v


@pk.jit
def _plain_attention(q, k, v):
  scale = np.float32(1.0 / np.sqrt(np.float32(q.shape[-1])))
  s = (q @ k.T) * scale
  e = np.exp(s - np.max(s, axis=-1, keepdims=True))
  return (e / np.sum(e, axis=-1, keepdims=True)) @ v


def _causal_attn_loss(q, k, v, mask):
  s = (q @ k.swapaxes(-1, -2)) * np.float32(1.0 / np.sqrt(np.float32(q.shape[-1])))
  s = np.where(mask, s, np.float32(-1e9))
  e = np.exp(s - np.max(s, axis=-1, keepdims=True))
  out = (e / np.sum(e, axis=-1, keepdims=True)) @ v
  return np.sum(out * out)


def _cce_loss(h, w, tgt):
  logits = h @ w
  shifted = logits - np.max(logits, axis=1, keepdims=True)
  lse = np.log(np.sum(np.exp(shifted), axis=1))
  picked = shifted[np.arange(h.shape[0]), tgt]
  return -np.mean(picked - lse)


def _cuda_available() -> bool:
  return os.environ.get("PARAKEET_CUDA_SIMULATE") == "1" or pk.available_backends().get("cuda") == "ok"


def _metal_available() -> bool:
  return sys.platform == "darwin" and pk.available_backends().get("metal") == "ok"


def _ref_attn(q, k, v, mask=None, fill=-1e9):
  s = (q.astype("d") @ k.astype("d").swapaxes(-1, -2)) / np.sqrt(q.shape[-1])
  if mask is not None:
    s = np.where(mask, s, fill)
  e = np.exp(s - s.max(-1, keepdims=True))
  return ((e / e.sum(-1, keepdims=True)) @ v.astype("d")).astype(np.float32)


def _run_matrix_unit_checks(backend: str, *, tensor_cores: bool, marker: str | None) -> None:
  rng = np.random.default_rng(19)
  opts = {"backend": backend, "blas": False, "device_fallback": "error", "device_threshold": 1}
  if backend == "cuda":
    opts["tensor_cores"] = tensor_cores

  with pk.options(**opts):
    # 1. Causal attention: non-multiple of 64, K!=D, and D > MAX_REG_D (140 > 128)
    for shape_q, shape_kv in [
      ((1, 2, 73, 64), (1, 2, 73, 64)),
      ((1, 1, 130, 37), (1, 1, 130, 37)),
      ((1, 1, 65, 140), (1, 1, 65, 140)),
    ]:
      q = rng.standard_normal(shape_q, dtype=np.float32) * np.float32(0.2)
      k = rng.standard_normal(shape_kv, dtype=np.float32) * np.float32(0.2)
      v = rng.standard_normal(shape_kv, dtype=np.float32) * np.float32(0.2)
      spec = causal_flash_attention.specialize(q, k, v)
      if marker is not None:
        assert any(marker in src for src in spec.kernels), f"expected {marker} in generated kernel"
      out = pk.to_host(causal_flash_attention(*pk.to_device((q, k, v), backend=backend)))
      T = shape_q[-2]
      ref = _ref_attn(q, k, v, mask=np.tril(np.ones((T, T), dtype=bool)))
      np.testing.assert_allclose(out, ref, rtol=1e-3, atol=1e-3)

    # 2. Sliding-window attention (Law 5 tile skipping)
    q = rng.standard_normal((1, 2, 135, 32), dtype=np.float32) * np.float32(0.2)
    k = rng.standard_normal((1, 2, 135, 32), dtype=np.float32) * np.float32(0.2)
    v = rng.standard_normal((1, 2, 135, 32), dtype=np.float32) * np.float32(0.2)
    out = pk.to_host(sliding_window_attention(*pk.to_device((q, k, v), backend=backend), 20))
    idx = np.arange(135)
    sw_mask = (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) <= 20)
    np.testing.assert_allclose(out, _ref_attn(q, k, v, mask=sw_mask), rtol=1e-3, atol=1e-3)

    # 3. Runtime boolean-mask attention (bit-packed mask with all-false tiles!)
    M, N, K, D = 70, 140, 32, 48
    q2 = rng.standard_normal((M, K), dtype=np.float32) * np.float32(0.2)
    k2 = rng.standard_normal((N, K), dtype=np.float32) * np.float32(0.2)
    v2 = rng.standard_normal((N, D), dtype=np.float32) * np.float32(0.2)
    bmask = np.zeros((M, N), dtype=bool)
    bmask[:, :64] = rng.random((M, 64)) > 0.3
    bmask[:, 0] = True  # ensure every row has at least one valid entry
    # Leave cols 64..127 completely False to exercise all-false tile skipping
    bmask[:, 128:] = rng.random((M, N - 128)) > 0.5
    spec_bm = _bool_masked_attention.specialize(q2, k2, v2, bmask)
    if marker is not None:
      assert any(marker in src for src in spec_bm.kernels)
    out_bm = pk.to_host(_bool_masked_attention(*pk.to_device((q2, k2, v2, bmask), backend=backend)))
    np.testing.assert_allclose(out_bm, _ref_attn(q2, k2, v2, mask=bmask), rtol=1e-3, atol=1e-3)

    # 4. Split-K FlashDecoding (small T_q=4, long T_kv=260)
    qd = rng.standard_normal((4, 64), dtype=np.float32) * np.float32(0.2)
    kd = rng.standard_normal((260, 64), dtype=np.float32) * np.float32(0.2)
    vd = rng.standard_normal((260, 48), dtype=np.float32) * np.float32(0.2)
    out_dec = pk.to_host(_plain_attention(*pk.to_device((qd, kd, vd), backend=backend)))
    np.testing.assert_allclose(out_dec, _ref_attn(qd, kd, vd), rtol=1e-3, atol=1e-3)

    # 5. GQA shared-KV head-group tiling
    qg = rng.standard_normal((1, 2, 4, 35, 32), dtype=np.float32) * np.float32(0.2)
    kg = rng.standard_normal((1, 2, 1, 70, 32), dtype=np.float32) * np.float32(0.2)
    vg = rng.standard_normal((1, 2, 1, 70, 32), dtype=np.float32) * np.float32(0.2)
    out_gqa = pk.to_host(gqa_attention(*pk.to_device((qg, kg, vg), backend=backend)))
    np.testing.assert_allclose(out_gqa, _ref_attn(qg, kg, vg), rtol=1e-3, atol=1e-3)

    # 6. Cut Cross-Entropy (monoid_lse with non-multiple of 64 M, K, V and negative targets)
    h = rng.standard_normal((71, 35), dtype=np.float32) * np.float32(0.2)
    w = rng.standard_normal((35, 197), dtype=np.float32) * np.float32(0.2)
    tgt = rng.integers(197, size=71, dtype=np.int64)
    tgt[0] = -1  # negative target index wrap check
    cce = pk.jit(cut_cross_entropy)
    spec_cce = cce.specialize(h, w, tgt)
    if marker is not None:
      cce_marker = "parakeet_mma_m16n8k8_tf32(" if (backend == "cuda" and tensor_cores) else marker
      assert any(cce_marker in src.split("parakeet_kernel(", 1)[-1] for src in spec_cce.kernels)
    if backend == "cuda" and tensor_cores:
      assert any("parakeet_cp_async_16(" in src.split("parakeet_kernel(", 1)[-1] for src in spec_cce.kernels)
    loss = cce(*pk.to_device((h, w, tgt), backend=backend))
    logits = h.astype("d") @ w.astype("d")
    z = logits - logits.max(1, keepdims=True)
    ref_loss = np.mean(np.log(np.exp(z).sum(1)) - z[np.arange(71), tgt])
    np.testing.assert_allclose(float(loss), float(ref_loss), rtol=1e-3, atol=1e-3)

    # 7. Transposed W (h @ w.T -> b_col_major=True) and transposed H (h.T @ w -> a_col_major=True)
    wt = np.ascontiguousarray(w.T)
    ht = np.ascontiguousarray(h.T)

    @pk.jit
    def cce_wt(h_in, wt_in, t_in):
      return cut_cross_entropy(h_in, wt_in.T, t_in)

    @pk.jit
    def cce_ht(ht_in, w_in, t_in):
      return cut_cross_entropy(ht_in.T, w_in, t_in)

    loss_wt = cce_wt(*pk.to_device((h, wt, tgt), backend=backend))
    loss_ht = cce_ht(*pk.to_device((ht, w, tgt), backend=backend))
    np.testing.assert_allclose(float(loss_wt), float(ref_loss), rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(float(loss_ht), float(ref_loss), rtol=1e-3, atol=1e-3)


def _symbolic_causal_attn_loss(q, k, v):
  t = q.shape[0]
  idx = np.arange(t)
  causal = idx[:, None] >= idx[None, :]
  s = np.where(causal, (q @ k.T) * np.float32(0.125), np.float32(-np.inf))
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  o = (e / np.sum(e, axis=-1, keepdims=True)) @ v
  return np.sum(o * o)


def test_monoidal_bwd_mma_cuda():
  if not _cuda_available():
    pytest.skip("CUDA backend/simulator unavailable")
  rng = np.random.default_rng(42)
  _vg_attn = pk.value_and_grad(_causal_attn_loss, argnum=(0, 1, 2))

  @pk.jit
  def vg_attn(q, k, v, mask):
    return _vg_attn(q, k, v, mask)

  for shape_q, shape_v in [
    ((1, 2, 40, 32), (1, 2, 40, 32)),
    ((1, 1, 36, 64), (1, 1, 36, 64)),
    ((1, 1, 36, 80), (1, 1, 36, 80)),
    ((1, 1, 37, 37), (1, 1, 37, 45)),  # non-multiple-of-8 K, D
    ((1, 1, 36, 80), (1, 1, 36, 32)),  # asymmetric K > 64, D <= 64
    ((1, 1, 36, 32), (1, 1, 36, 80)),  # asymmetric K <= 64, D > 64
  ]:
    q = (rng.standard_normal(shape_q) * 0.2).astype(np.float32)
    k = (rng.standard_normal(shape_q) * 0.2).astype(np.float32)
    v = (rng.standard_normal(shape_v) * 0.2).astype(np.float32)
    mask = np.tril(np.ones((shape_q[-2], shape_q[-2]), dtype=bool))
    with pk.options(backend="c"):
      l_ref, (dq_ref, dk_ref, dv_ref) = vg_attn(q, k, v, mask)
    with pk.options(backend="cuda", blas=False, device_fallback="error", device_threshold=1, tensor_cores=True):
      spec = vg_attn.specialize(q, k, v, mask)
      assert any("parakeet_mma_m16n8k8_tf32(" in src.split("parakeet_kernel(", 1)[-1] for src in spec.kernels)
      l_gpu, (dq_gpu, dk_gpu, dv_gpu) = vg_attn(q, k, v, mask)
    np.testing.assert_allclose(l_gpu, l_ref, rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(dq_gpu, dq_ref, rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(dk_gpu, dk_ref, rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(dv_gpu, dv_ref, rtol=5e-3, atol=5e-3)

  # Symbolic causal mask with -inf fill (Law 5 affine skip) + partial argnum (dQ only)
  _vg_sym = pk.value_and_grad(_symbolic_causal_attn_loss, argnum=(0, 1, 2))
  vg_q_only = pk.value_and_grad(_symbolic_causal_attn_loss, argnum=0)

  @pk.jit
  def vg_sym(q, k, v):
    return _vg_sym(q, k, v)

  qs = (rng.standard_normal((40, 32)) * 0.2).astype(np.float32)
  ks = (rng.standard_normal((40, 32)) * 0.2).astype(np.float32)
  vs = (rng.standard_normal((40, 32)) * 0.2).astype(np.float32)
  with pk.options(backend="c"):
    ls_ref, (dqs_ref, dks_ref, dvs_ref) = vg_sym(qs, ks, vs)
  with pk.options(backend="cuda", blas=False, device_fallback="error", device_threshold=1, tensor_cores=True):
    spec_s = vg_sym.specialize(qs, ks, vs)
    assert any("parakeet_mma_m16n8k8_tf32(" in src.split("parakeet_kernel(", 1)[-1] for src in spec_s.kernels)
    ls_gpu, (dqs_gpu, dks_gpu, dvs_gpu) = vg_sym(qs, ks, vs)
    _, dqs_only = vg_q_only(qs, ks, vs)
  np.testing.assert_allclose(ls_gpu, ls_ref, rtol=5e-3, atol=5e-3)
  np.testing.assert_allclose(dqs_gpu, dqs_ref, rtol=5e-3, atol=5e-3)
  np.testing.assert_allclose(dks_gpu, dks_ref, rtol=5e-3, atol=5e-3)
  np.testing.assert_allclose(dvs_gpu, dvs_ref, rtol=5e-3, atol=5e-3)
  np.testing.assert_allclose(dqs_only, dqs_ref, rtol=5e-3, atol=5e-3)

  _vg_cce = pk.value_and_grad(_cce_loss, argnum=(0, 1))
  vg_cce_w = pk.value_and_grad(_cce_loss, argnum=1)

  @pk.jit
  def vg_cce(h, w, tgt):
    return _vg_cce(h, w, tgt)

  for m_dim, k_dim, v_dim in [(40, 37, 70), (132, 64, 96)]:
    h = (rng.standard_normal((m_dim, k_dim)) * 0.1).astype(np.float32)
    w = (rng.standard_normal((k_dim, v_dim)) * 0.1).astype(np.float32)
    tgt = rng.integers(v_dim, size=m_dim, dtype=np.int64)
    tgt[0] = -1  # negative target index wrap check
    with pk.options(backend="c"):
      l_ref, (dh_ref, dw_ref) = vg_cce(h, w, tgt)
    with pk.options(backend="cuda", blas=False, device_fallback="error", device_threshold=1, tensor_cores=True):
      spec_c = vg_cce.specialize(h, w, tgt)
      assert any("parakeet_mma_m16n8k8_tf32(" in src.split("parakeet_kernel(", 1)[-1] for src in spec_c.kernels)
      l_gpu, (dh_gpu, dw_gpu) = vg_cce(h, w, tgt)
      _, dw_only = vg_cce_w(h, w, tgt)
    np.testing.assert_allclose(l_gpu, l_ref, rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(dh_gpu, dh_ref, rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(dw_gpu, dw_ref, rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(dw_only, dw_ref, rtol=5e-3, atol=5e-3)


def test_monoidal_wmma_cuda():
  if not _cuda_available():
    pytest.skip("CUDA backend/simulator unavailable")
  _run_matrix_unit_checks("cuda", tensor_cores=True, marker="parakeet_mma_16x16x8")

  # Confirm tensor_cores=False keeps exact FP32 SIMT path (no mma.sync)
  q = np.zeros((64, 64), dtype=np.float32)
  with pk.options(backend="cuda", blas=False, device_fallback="error", device_threshold=1, tensor_cores=False):
    spec = _plain_attention.specialize(q, q, q)
    assert not any("parakeet_mma_16x16x8_row_row(" in src.split("parakeet_kernel(", 1)[-1] for src in spec.kernels)


def test_monoidal_simdgroup_metal():
  if not _metal_available():
    pytest.skip("Metal backend unavailable")
  mu = pk.target_profile("metal").matrix_unit
  has_simdgroup = mu is not None and mu.kind == "simdgroup_matrix"
  _run_matrix_unit_checks("metal", tensor_cores=False, marker="simdgroup_float8x8" if has_simdgroup else None)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulation requires POSIX")
def test_monoidal_simdgroup_metal_msl_address_space_qualifiers(monkeypatch):
  """Headless static MSL check: every pointer inside a Metal monoidal simdgroup_matrix kernel
  must carry an explicit MSL address-space qualifier (e.g. ``threadgroup`` / ``device``)."""
  import re

  from parakeet.backends.kernel_lower_monoidal import generate_monoidal_gpu_kernel
  from parakeet.backends.metal import PRELUDE as METAL_PRELUDE, MetalEmitter
  from parakeet.target import MatrixUnit, TargetProfile

  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  q = np.zeros((2, 64, 64), dtype=np.float32)
  with pk.options(backend="cuda", blas=False, device_fallback="error", device_threshold=1, tensor_cores=False):
    spec = causal_flash_attention.specialize(q, q, q)
  mon_k = next(k for k in spec.module.kernels if k.loop.monoidal_tile is not None)
  metal_prof = TargetProfile(
    kind="metal",
    name="Apple Silicon test",
    num_compute_units=0,
    l2_bytes=0,
    shared_mem_bytes=32 * 1024,
    supports_float64=False,
    matrix_unit=MatrixUnit("simdgroup_matrix", 8, 8, 8, ("float32",), ("float32",), scope="simdgroup"),
  )
  kp = generate_monoidal_gpu_kernel(
    mon_k.loop, mon_k.free, "metal", MetalEmitter(), METAL_PRELUDE, max_buffers=28, profile=metal_prof
  )
  assert kp is not None
  assert "simdgroup_float8x8" in kp.source
  body = kp.source.split("kernel void parakeet_kernel", 1)[1]
  unqual_ptr = re.compile(r"^\s*(?:const\s+)?(?:float|int|uint|half|char|void|long|short|unsigned\s+\w+)\s*\*")
  bad = [ln for ln in body.splitlines() if unqual_ptr.match(ln)]
  assert not bad, f"Unqualified MSL pointer declaration(s) in Metal monoidal kernel: {bad}"
