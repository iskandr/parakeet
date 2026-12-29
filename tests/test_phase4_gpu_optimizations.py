"""Unit tests for Phase 4 general compiler & GPU optimizations:

1. Cast-transparent unit-stride detection & piecewise ``cp.async_16`` + multi-output Split-K.
2. Algebraic div-mod index simplification & flat chunk-loop collapse in ``index_simplify.py``.
3. Shared expensive adjoint hoisting & div-mod coordinate resolution in ``ssa/autodiff.py``.
4. Coalesced warp-ballot FlashAttention mask forward & backward parity (arbitrary user masks).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

import parakeet as par


@par.jit
def _fill_3d(x):
  return np.ones_like(x)


@par.jit
def _add_bias_tanh_3d(x, b):
  return np.tanh(x + b)


@par.jit
def _signed_floordiv(a, b):
  return a // b


def test_index_simplify_eliminates_redundant_floordivs_and_preserves_signed_semantics():
  # 1. 3D fill collapses chunk-unravel loop to flat ForRange with 0 floordivs
  x = np.zeros((5, 7, 13), dtype=np.float32)
  out_fill = _fill_3d(x)
  np.testing.assert_allclose(out_fill, np.ones_like(x))
  spec_fill = _fill_3d.specializations[-1]
  from parakeet.syntax import ir

  fdivs_fill = sum(
    1
    for s in ir.walk_stmts(spec_fill.function.body)
    for e in ir.stmt_exprs(s)
    for n in ir.walk_expr(e)
    if isinstance(n, ir.Prim) and n.op == "floordiv"
  )
  assert fdivs_fill == 0

  # 2. 3D bias + tanh preserves exact values on non-power-of-2 shapes
  rng = np.random.default_rng(7)
  a = rng.standard_normal((5, 7, 13)).astype(np.float32)
  b = rng.standard_normal((13,)).astype(np.float32)
  np.testing.assert_allclose(_add_bias_tanh_3d(a, b), np.tanh(a + b), rtol=1e-6, atol=1e-6)

  # 3. General signed floordiv semantics must remain 100% intact (never unsoundly simplified)
  ia = np.array([-7, -6, -1, 0, 1, 6, 7], dtype=np.int64)
  ib = np.array([3, 3, 3, 3, 3, 3, 3], dtype=np.int64)
  np.testing.assert_array_equal(_signed_floordiv(ia, ib), ia // ib)
  ib_neg = np.array([-3, -3, -3, -3, -3, -3, -3], dtype=np.int64)
  np.testing.assert_array_equal(_signed_floordiv(ia, ib_neg), ia // ib_neg)


def _mlp_loss(x, w1, b1, w2):
  h = np.tanh(x @ w1 + b1)
  return np.mean((h @ w2) ** 2)


_vg_mlp = par.value_and_grad(_mlp_loss, argnum=(0, 1, 2, 3))


@par.jit
def _mlp_vg_jit(x, w1, b1, w2):
  return _vg_mlp(x, w1, b1, w2)


def test_shared_expensive_adjoint_hoisting_and_parity():
  rng = np.random.default_rng(11)
  x = rng.standard_normal((4, 6, 16)).astype(np.float32) * 0.2
  w1 = rng.standard_normal((16, 32)).astype(np.float32) * 0.2
  b1 = rng.standard_normal((32,)).astype(np.float32) * 0.1
  w2 = rng.standard_normal((32, 16)).astype(np.float32) * 0.2

  loss, (gx, gw1, gb1, gw2) = _mlp_vg_jit(x, w1, b1, w2)

  # Finite-difference check on b1 and w1
  eps = np.float32(1e-3)
  num_gb1 = np.zeros_like(b1)
  for j in range(4):
    bp = b1.copy()
    bm = b1.copy()
    bp[j] += eps
    bm[j] -= eps
    num_gb1[j] = (_mlp_loss(x, w1, bp, w2) - _mlp_loss(x, w1, bm, w2)) / (2.0 * eps)
  np.testing.assert_allclose(gb1[:4], num_gb1[:4], rtol=2e-2, atol=1e-4)
  assert np.isfinite(float(loss))
  assert np.all(np.isfinite(gx)) and np.all(np.isfinite(gw1)) and np.all(np.isfinite(gw2))

  # In CUDA simulated mode, verify zero atomic tanhf kernels (db1 uses column_reduce, not atomic scatter!)
  if sys.platform != "win32":
    prev_sim = os.environ.get("PARAKEET_CUDA_SIMULATE")
    os.environ["PARAKEET_CUDA_SIMULATE"] = "1"
    try:
      with par.options(backend="cuda", device_threshold=1, tensor_cores=True, verify=False, blas=True):
        spec, _, _ = _mlp_vg_jit._prepare((x, w1, b1, w2), {}, "cuda")
        for k in spec.module.kernels:
          p = k.device
          if p is None:
            continue
          idx = p.source.find('extern "C" __global__')
          body = p.source[idx:] if idx >= 0 else ""
          if "tanhf" in body:
            assert "atomicAdd" not in body, "db1 should not duplicate tanhf into an atomic scatter"
            if p.loop.shared_tile is not None:
              assert "floordiv" not in body, "fused shared_tile epilogue should eliminate redundant floordivs"
    finally:
      if prev_sim is None:
        os.environ.pop("PARAKEET_CUDA_SIMULATE", None)
      else:
        os.environ["PARAKEET_CUDA_SIMULATE"] = prev_sim


def _qkv_loss(x, wq, wk, wv, gq, gk, gv):
  q = x @ wq
  k = x @ wk
  v = x @ wv
  return np.sum(q * gq + k * gk + v * gv)


_vg_qkv = par.value_and_grad(_qkv_loss, argnum=(0, 1, 2, 3))


@par.jit
def _qkv_vg_jit(x, wq, wk, wv, gq, gk, gv):
  return _vg_qkv(x, wq, wk, wv, gq, gk, gv)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
@pytest.mark.parametrize("tensor_cores", [True, False])
def test_piecewise_cp_async_and_multi_output_split_k_codegen(tensor_cores):
  rng = np.random.default_rng(19)
  x = rng.standard_normal((128, 64)).astype(np.float32) * 0.1
  wq = rng.standard_normal((64, 64)).astype(np.float32) * 0.1
  wk = rng.standard_normal((64, 64)).astype(np.float32) * 0.1
  wv = rng.standard_normal((64, 64)).astype(np.float32) * 0.1
  gq = rng.standard_normal((128, 64)).astype(np.float32) * 0.1
  gk = rng.standard_normal((128, 64)).astype(np.float32) * 0.1
  gv = rng.standard_normal((128, 64)).astype(np.float32) * 0.1

  prev_sim = os.environ.get("PARAKEET_CUDA_SIMULATE")
  os.environ["PARAKEET_CUDA_SIMULATE"] = "1"
  try:
    with par.options(backend="cuda", device_threshold=1, tensor_cores=tensor_cores, verify=False, blas=False):
      spec, _, _ = _qkv_vg_jit._prepare((x, wq, wk, wv, gq, gk, gv), {}, "cuda")
      saw_multi_out_sk = False
      saw_partitioned_cp_async = False
      for k in spec.module.kernels:
        p = k.device
        if p is None or p.loop.shared_tile is None:
          continue
        sk = (p.extra.get("tiled") or {}).get("split_k" if tensor_cores else "simt_split_k")
        if sk and sk.get("out_buf_idx") == -2 and sk.get("out_buf_mask", 0) != 0:
          assert sk["out_buf_mask"].bit_count() == 3
          assert "atomicAdd(" in p.source[p.source.rfind('extern "C"') :]
          saw_multi_out_sk = True
        idx = p.source.find('extern "C" __global__')
        body = p.source[idx:] if idx >= 0 else ""
        if body.count("parakeet_cp_async_16") >= 12:
          saw_partitioned_cp_async = True
      assert saw_multi_out_sk, "horizontally-fused multi-output GEMM (dWq, dWk, dWv) should enable multi-output Split-K"
      if tensor_cores:
        assert saw_partitioned_cp_async, "horizontally-fused 3-piece Select GEMM should emit cp.async_16 on all pieces"
  finally:
    if prev_sim is None:
      os.environ.pop("PARAKEET_CUDA_SIMULATE", None)
    else:
      os.environ["PARAKEET_CUDA_SIMULATE"] = prev_sim


@par.jit
def _project_pair(x, left, right):
  return x @ left, x @ right


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_piecewise_simt_edge_tiles_avoid_duplicate_store_paths(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  inputs = tuple(np.ones(shape, dtype=np.float32) for shape in ((512, 256), (256, 128), (256, 193)))
  with par.options(backend="cuda", device_threshold=1, tensor_cores=False, verify=False, blas=False):
    spec, _, _ = _project_pair._prepare(inputs, {}, "cuda")
  plans = [k.device for k in spec.module.kernels if k.device and k.device.loop.shared_tile is not None]
  assert len(plans) == 1
  plan = plans[0]
  assert not plan.extra["tiled"].get("simt_split_k")
  assert "atomicAdd(" not in plan.source[plan.source.rfind('extern "C"') :]


def _masked_attn_loss(q, k, v, mask):
  scale = np.float32(q.shape[-1] ** -0.5)
  scores = (q @ k.transpose((0, 1, 3, 2))) * scale
  masked = np.where(mask, scores, np.float32(-1e9))
  shifted = np.exp(masked - np.max(masked, axis=-1, keepdims=True))
  weights = shifted / np.sum(shifted, axis=-1, keepdims=True)
  return np.sum((weights @ v) ** 2)


_vg_attn = par.value_and_grad(_masked_attn_loss, argnum=(0, 1, 2))


@par.jit
def _attn_vg_jit(q, k, v, mask):
  return _vg_attn(q, k, v, mask)


def test_coalesced_flash_mask_arbitrary_user_masks_parity():
  rng = np.random.default_rng(23)
  B, H, T, D = 2, 2, 40, 32
  q = rng.standard_normal((B, H, T, D)).astype(np.float32) * 0.2
  k = rng.standard_normal((B, H, T, D)).astype(np.float32) * 0.2
  v = rng.standard_normal((B, H, T, D)).astype(np.float32) * 0.2

  # Test both causal mask AND a non-causal sliding-window + diagonal mask
  causal = np.tril(np.ones((T, T), dtype=np.bool_))
  idx = np.arange(T)
  sliding = np.abs(idx[:, None] - idx[None, :]) <= 8

  for mask in (causal, sliding):
    with par.options(backend="c", verify=False):
      l_cpu, (dq_cpu, dk_cpu, dv_cpu) = _attn_vg_jit(q, k, v, mask)
    if sys.platform != "win32":
      prev_sim = os.environ.get("PARAKEET_CUDA_SIMULATE")
      os.environ["PARAKEET_CUDA_SIMULATE"] = "1"
      try:
        with par.options(backend="cuda", device_threshold=1, tensor_cores=True, verify=False):
          l_gpu, (dq_gpu, dk_gpu, dv_gpu) = _attn_vg_jit(q, k, v, mask)
        np.testing.assert_allclose(float(l_gpu), float(l_cpu), rtol=5e-3, atol=5e-3)
        np.testing.assert_allclose(np.asarray(dq_gpu), np.asarray(dq_cpu), rtol=1e-2, atol=5e-3)
        np.testing.assert_allclose(np.asarray(dk_gpu), np.asarray(dk_cpu), rtol=1e-2, atol=5e-3)
        np.testing.assert_allclose(np.asarray(dv_gpu), np.asarray(dv_cpu), rtol=1e-2, atol=5e-3)
      finally:
        if prev_sim is None:
          os.environ.pop("PARAKEET_CUDA_SIMULATE", None)
        else:
          os.environ["PARAKEET_CUDA_SIMULATE"] = prev_sim


def test_split_stores_require_stable_destinations_and_plain_writes():
  from types import SimpleNamespace

  from parakeet.backends.kernel_lower_tiled import _match_piecewise_pure_store_epilogue, _split_k_output_mask
  from parakeet.ndtypes import Bool, BufType, Float32, Int64
  from parakeet.syntax import ir

  acc = ir.Var("sum", Float32)
  flag, branch = ir.Var("flag", Bool), ir.Var("branch", Bool)
  index = ir.Var("index", Int64)
  buffers = [ir.Var("output", BufType(Float32)) for _ in range(65)]
  assert _split_k_output_mask(buffers, [buffers[i].uid for i in (0, 63)]) == 1 | (1 << 63)
  assert _split_k_output_mask(buffers, [buffers[i].uid for i in (0, 64)]) == 0

  fold = SimpleNamespace(result=acc)
  left, right = (ir.Store(b, index, acc) for b in buffers[:2])
  choose = ir.If(branch, [left], [right])
  plan = SimpleNamespace(before=[], after=[ir.Assign(branch, flag), choose])
  assert _match_piecewise_pure_store_epilogue(plan, fold) is not None
  # An alias can capture a partial sum even if its source is overwritten later.
  dependent = ir.Assign(flag, ir.Prim("gt", (acc, ir.Const(0.0, Float32)), Bool))
  plan.after = [dependent, ir.Assign(branch, flag), ir.Assign(flag, ir.Const(True, Bool)), choose]
  assert _match_piecewise_pure_store_epilogue(plan, fold) is None
  plan.after = [ir.Assign(index, ir.Cast(acc, Int64)), choose]
  assert _match_piecewise_pure_store_epilogue(plan, fold) is None
  plan.after = [choose]
  left.atomic_fold = fold
  assert _match_piecewise_pure_store_epilogue(plan, fold) is None
