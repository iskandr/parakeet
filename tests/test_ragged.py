"""Tests for #47: first-class RaggedArray, segmented operators, varlen FlashAttention, and AD."""

from __future__ import annotations

import dataclasses
import os
from typing import NamedTuple

import numpy as np
import pytest

import parakeet as pk
from parakeet import RaggedArray, dsl


class AtomSoA(NamedTuple):
  xyz: np.ndarray
  charge: np.ndarray


@dataclasses.dataclass(frozen=True)
class ResidueSoA:
  coord: np.ndarray
  bfactor: np.ndarray


# ---------------------------------------------------------------------------
# 1. Construction, Python API, indexing, iteration, nested & SoA RaggedArray
# ---------------------------------------------------------------------------


def test_ragged_python_api_and_boundary():
  r = RaggedArray.from_sequences([[1.0, 2.0, 3.0], [], [4.0], [5.0, 6.0]], dtype=np.float32)
  assert len(r) == 4
  assert r.num_segments == 4
  np.testing.assert_array_equal(r.lengths, np.array([3, 0, 1, 2], dtype=np.int64))
  np.testing.assert_array_equal(r[0], np.array([1.0, 2.0, 3.0], dtype=np.float32))
  np.testing.assert_array_equal(r[1], np.array([], dtype=np.float32))
  np.testing.assert_array_equal(r[-1], np.array([5.0, 6.0], dtype=np.float32))
  padded, mask = r.to_padded(fill=-1.0, return_mask=True)
  assert padded.shape == (4, 3)
  assert mask.shape == (4, 3)
  assert padded[1, 0] == -1.0 and not mask[1, 0]

  @pk.jit
  def seg_sums(rag):
    out = np.empty(len(rag), dtype=np.float32)
    for i in range(len(rag)):
      out[i] = np.sum(rag[i])
    return out

  np.testing.assert_allclose(seg_sums(r), np.array([6.0, 0.0, 4.0, 11.0], dtype=np.float32))

  @pk.jit
  def sum_via_iter_and_neg_index(rag):
    total = np.float32(0.0)
    for seg in rag:
      total += np.sum(seg)
    return total + np.sum(rag[-1]), rag.lengths, rag.num_segments

  tot, lens, nseg = sum_via_iter_and_neg_index(r)
  np.testing.assert_allclose(tot, 21.0 + 11.0)
  np.testing.assert_array_equal(lens, np.array([3, 0, 1, 2], dtype=np.int64))
  assert nseg == 4


def test_ragged_empty_nested_and_soa():
  # Empty RaggedArray (0 segments) and all-empty segments
  empty0 = RaggedArray(np.empty(0, dtype=np.float32), np.array([0], dtype=np.int64))
  empty_segs = RaggedArray(np.empty(0, dtype=np.float32), np.array([0, 0, 0], dtype=np.int64))

  @pk.jit
  def reduce_with_init(rag):
    return dsl.segmented_reduce("add", rag, init=np.float32(0.0))

  assert reduce_with_init(empty0).shape == (0,)
  np.testing.assert_array_equal(reduce_with_init(empty_segs), np.zeros(2, dtype=np.float32))

  # 2-level nested RaggedArray (Batch -> Chains -> Residues)
  inner = RaggedArray.from_sequences([[1.0, 2.0], [3.0], [], [4.0, 5.0, 6.0]], dtype=np.float32)
  outer = RaggedArray(inner, np.array([0, 2, 4], dtype=np.int64))

  @pk.jit
  def batch_totals(nested):
    out = np.empty(len(nested), dtype=np.float32)
    for b in range(len(nested)):
      chains = nested[b]
      s = np.float32(0.0)
      for c in range(len(chains)):
        s += np.sum(chains[c])
      out[b] = s
    return out

  np.testing.assert_allclose(batch_totals(outer), np.array([6.0, 15.0], dtype=np.float32))

  # SoA RaggedArray of NamedTuple and frozen dataclass
  xyz = np.arange(15, dtype=np.float32).reshape(5, 3)
  charge = np.array([1.0, -0.5, 0.25, 2.0, -1.0], dtype=np.float32)
  mol = RaggedArray(AtomSoA(xyz, charge), np.array([0, 2, 5], dtype=np.int64))

  @pk.jit
  def net_charges(m):
    out = np.empty(len(m), dtype=np.float32)
    for i in range(len(m)):
      atoms = m[i]
      out[i] = np.sum(atoms.charge) + atoms.xyz[0, 0]
    return out

  np.testing.assert_allclose(net_charges(mol), np.array([0.5 + 0.0, 1.25 + 6.0], dtype=np.float32))

  res = RaggedArray(ResidueSoA(xyz, charge), np.array([0, 3, 5], dtype=np.int64))

  @pk.jit
  def bfactor_sums(r):
    out = np.empty(len(r), dtype=np.float32)
    for i, chain in enumerate(r):
      out[i] = np.sum(chain.bfactor)
    return out

  np.testing.assert_allclose(bfactor_sums(res), np.array([0.75, 1.0], dtype=np.float32))


def test_ragged_invalid_offsets_checked():
  @pk.jit
  def sum_rag(rag):
    return dsl.segmented_reduce("add", rag, init=0.0)

  # Non-monotonic offsets
  bad_mono = RaggedArray(np.ones(4, dtype=np.float32), np.array([0, 3, 2, 4], dtype=np.int64))
  with pytest.raises(ValueError, match="non-decreasing"):
    sum_rag(bad_mono)

  # offsets[-1] > len(values)
  bad_oob = RaggedArray(np.ones(4, dtype=np.float32), np.array([0, 2, 5], dtype=np.int64))
  with pytest.raises(ValueError, match="exceeds"):
    sum_rag(bad_oob)

  # offsets[0] != 0
  bad_start = RaggedArray(np.ones(4, dtype=np.float32), np.array([1, 2, 4], dtype=np.int64))
  with pytest.raises(ValueError, match="offsets\\[0\\]"):
    sum_rag(bad_start)


# ---------------------------------------------------------------------------
# 2. Segmented operators: map, reduce, scan, softmax, segment_ids
# ---------------------------------------------------------------------------


def test_segmented_operators():
  r = RaggedArray.from_sequences([[1.0, 2.0, 3.0], [], [4.0], [-2.0, 5.0, 1.0]], dtype=np.float32)

  @pk.jit
  def run_all(rag):
    mapped = dsl.segmented_map(lambda x: x * np.float32(2.0), rag)
    sums = dsl.segmented_reduce("add", mapped, init=np.float32(0.0))
    means = dsl.segmented_reduce("mean", rag, init=np.float32(0.0))
    inc = dsl.segmented_scan("add", rag)
    exc = dsl.segmented_scan("add", rag, exclusive=True)
    sm = dsl.segmented_softmax(rag)
    sids = dsl.segment_ids(rag)
    return mapped, sums, means, inc, exc, sm, sids

  mapped, sums, means, inc, exc, sm, sids = run_all(r)
  assert isinstance(mapped, RaggedArray)
  np.testing.assert_allclose(mapped.values, r.values * 2.0)
  np.testing.assert_allclose(sums, np.array([12.0, 0.0, 8.0, 8.0], dtype=np.float32))
  np.testing.assert_allclose(means, np.array([2.0, 0.0, 4.0, 4.0 / 3.0], dtype=np.float32), rtol=1e-6)
  np.testing.assert_allclose(inc.values, np.array([1.0, 3.0, 6.0, 4.0, -2.0, 3.0, 4.0], dtype=np.float32))
  np.testing.assert_allclose(exc.values, np.array([0.0, 1.0, 3.0, 0.0, 0.0, -2.0, 3.0], dtype=np.float32))
  np.testing.assert_array_equal(sids, np.array([0, 0, 0, 2, 3, 3, 3], dtype=np.int64))

  # Verify per-segment softmax
  for b in range(len(r)):
    seg = r[b]
    if len(seg) > 0:
      e = np.exp(seg - seg.max())
      np.testing.assert_allclose(sm[b], e / e.sum(), rtol=1e-6, atol=1e-6)

  # GNN-style scatter pooling using segment_ids
  @pk.jit
  def gnn_pool(rag):
    sids = dsl.segment_ids(rag)
    return pk.scatter_add(rag.num_segments, sids, rag.values)

  np.testing.assert_allclose(gnn_pool(r), np.array([6.0, 0.0, 4.0, 4.0], dtype=np.float32))


# ---------------------------------------------------------------------------
# 3. Reverse-mode AD through RaggedArray & segmented operators
# ---------------------------------------------------------------------------


def _num_grad(fn, x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
  g = np.zeros_like(x)
  flat_x = x.ravel()
  flat_g = g.ravel()
  for i in range(flat_x.size):
    orig = flat_x[i]
    flat_x[i] = orig + eps
    fp = float(fn(x))
    flat_x[i] = orig - eps
    fm = float(fn(x))
    flat_x[i] = orig
    flat_g[i] = (fp - fm) / (2 * eps)
  return g


def test_autodiff_segmented_reduce_and_softmax():
  offsets = np.array([0, 3, 3, 5, 8], dtype=np.int64)
  vals = np.array([0.3, -1.2, 0.7, 2.1, -0.4, 0.5, 1.1, -0.8], dtype=np.float64)
  weights = np.array([1.0, -0.5, 2.0, 0.3, 1.5, -1.0, 0.8, 0.4], dtype=np.float64)
  r = RaggedArray(vals, offsets)

  def loss_reduce(rag):
    s = dsl.segmented_reduce("add", rag, init=0.0)
    m = dsl.segmented_reduce("mean", rag, init=0.0)
    return np.sum(s * s) + np.sum(m)

  def loss_softmax(rag):
    p = dsl.segmented_softmax(rag)
    return np.sum(p.values * weights)

  g_red = pk.grad(loss_reduce)(r)
  assert isinstance(g_red, RaggedArray)
  np.testing.assert_array_equal(g_red.offsets, offsets)
  ref_red = _num_grad(lambda v: pk.jit(loss_reduce)(RaggedArray(v.copy(), offsets)), vals.copy())
  np.testing.assert_allclose(g_red.values, ref_red, rtol=1e-5, atol=1e-5)

  g_sm = pk.grad(loss_softmax)(r)
  assert isinstance(g_sm, RaggedArray)
  ref_sm = _num_grad(lambda v: pk.jit(loss_softmax)(RaggedArray(v.copy(), offsets)), vals.copy())
  np.testing.assert_allclose(g_sm.values, ref_sm, rtol=1e-5, atol=1e-5)

  # Max reduction gradient
  offsets_ne = np.array([0, 3, 5, 8], dtype=np.int64)
  r_ne = RaggedArray(vals, offsets_ne)

  def loss_max(rag):
    return np.sum(dsl.segmented_reduce("max", rag))

  g_max = pk.grad(loss_max)(r_ne)
  ref_max = _num_grad(lambda v: pk.jit(loss_max)(RaggedArray(v.copy(), offsets_ne)), vals.copy())
  np.testing.assert_allclose(g_max.values, ref_max, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Varlen FlashAttention forward + Law 2 D_i-recomputed backward
# ---------------------------------------------------------------------------


def _ref_varlen_attn(q, k, v, cu_seqlens, *, scale=None, causal=False, window=None):
  total, H, D = q.shape
  out = np.zeros((total, H, v.shape[-1]), dtype=np.float64)
  sc = (1.0 / np.sqrt(D)) if scale is None else float(scale)
  for b in range(len(cu_seqlens) - 1):
    s, e = int(cu_seqlens[b]), int(cu_seqlens[b + 1])
    if s == e:
      continue
    L = e - s
    qb = q[s:e].astype(np.float64).transpose(1, 0, 2)  # (H, L, D)
    kb = k[s:e].astype(np.float64).transpose(1, 0, 2)
    vb = v[s:e].astype(np.float64).transpose(1, 0, 2)
    scores = np.matmul(qb, np.swapaxes(kb, -1, -2)) * sc
    idx = np.arange(L)
    mask = np.ones((L, L), dtype=bool)
    if causal:
      mask &= idx[:, None] >= idx[None, :]
    if window is not None:
      mask &= (idx[:, None] - idx[None, :]) <= window
      if not causal:
        mask &= (idx[None, :] - idx[:, None]) <= window
    scores = np.where(mask[None, :, :], scores, -np.inf)
    scores -= scores.max(axis=-1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(axis=-1, keepdims=True)
    out[s:e] = np.matmul(p, vb).transpose(1, 0, 2)
  return out.astype(q.dtype)


@pytest.mark.parametrize("causal,window", [(False, None), (True, None), (True, 3), (False, 2)])
def test_varlen_flash_attention_forward_and_backward(causal, window):
  rng = np.random.default_rng(42)
  lengths = [5, 0, 1, 7, 4]
  cu = np.zeros(len(lengths) + 1, dtype=np.int64)
  np.cumsum(lengths, out=cu[1:])
  total = int(cu[-1])
  H, K_dim, D_dim = 2, 6, 4
  q = rng.standard_normal((total, H, K_dim)).astype(np.float64) * 0.3
  k = rng.standard_normal((total, H, K_dim)).astype(np.float64) * 0.3
  v = rng.standard_normal((total, H, D_dim)).astype(np.float64) * 0.3
  w_loss = rng.standard_normal((total, H, D_dim)).astype(np.float64)

  @pk.jit
  def fwd(q_, k_, v_, cu_):
    return dsl.varlen_flash_attention(q_, k_, v_, cu_, causal=causal, window=window)

  out = fwd(q, k, v, cu)
  ref = _ref_varlen_attn(q, k, v, cu, causal=causal, window=window)
  np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6)

  # RaggedArray wrapper form + Law 2 backward via pk.grad
  def loss_fn(q_, k_, v_):
    o = dsl.varlen_flash_attention(q_, k_, v_, cu, causal=causal, window=window)
    return np.sum(o * w_loss)

  dq, dk, dv = pk.grad(loss_fn, argnum=(0, 1, 2))(q, k, v)
  ref_dq = _num_grad(
    lambda x: float(np.sum(_ref_varlen_attn(x, k, v, cu, causal=causal, window=window) * w_loss)), q.copy()
  )
  ref_dk = _num_grad(
    lambda x: float(np.sum(_ref_varlen_attn(q, x, v, cu, causal=causal, window=window) * w_loss)), k.copy()
  )
  ref_dv = _num_grad(
    lambda x: float(np.sum(_ref_varlen_attn(q, k, x, cu, causal=causal, window=window) * w_loss)), v.copy()
  )
  np.testing.assert_allclose(dq, ref_dq, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(dk, ref_dk, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(dv, ref_dv, rtol=1e-4, atol=1e-4)

  # RaggedArray direct call + grad w.r.t. RaggedArray
  rq = RaggedArray(q, cu)
  rk = RaggedArray(k, cu)
  rv = RaggedArray(v, cu)
  ro = pk.jit(lambda a, b, c: dsl.varlen_flash_attention(a, b, c, causal=causal, window=window))(rq, rk, rv)
  assert isinstance(ro, RaggedArray)
  np.testing.assert_allclose(ro.values, ref, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. GPU verification (to_device/to_host, segmented ops, varlen FlashAttention)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["cuda", "metal"])
def test_ragged_and_varlen_attention_on_gpu(backend):
  if backend == "cuda" and not os.environ.get("PARAKEET_CUDA_SIMULATE"):
    if pk.available_backends().get("cuda") != "ok":
      pytest.skip("CUDA not available")
  if backend == "metal" and pk.available_backends().get("metal") != "ok":
    pytest.skip("Metal not available")

  rng = np.random.default_rng(11)
  lengths = [12, 0, 7, 19, 5]
  cu = np.zeros(len(lengths) + 1, dtype=np.int64)
  np.cumsum(lengths, out=cu[1:])
  total = int(cu[-1])
  vals = rng.standard_normal(total).astype(np.float32)
  rag = RaggedArray(vals, cu)

  q = rng.standard_normal((total, 4, 16)).astype(np.float32) * np.float32(0.25)
  k = rng.standard_normal((total, 4, 16)).astype(np.float32) * np.float32(0.25)
  v = rng.standard_normal((total, 4, 16)).astype(np.float32) * np.float32(0.25)

  @pk.jit(backend=backend)
  def gpu_seg_ops(r):
    sm = dsl.segmented_softmax(r)
    red = dsl.segmented_reduce("add", sm, init=np.float32(0.0))
    return sm, red

  @pk.jit(backend=backend)
  def gpu_vfa(q_, k_, v_, cu_):
    return dsl.varlen_flash_attention(q_, k_, v_, cu_, causal=True)

  rag_dev = pk.to_device(rag, backend=backend)
  with pk.options(device_fallback="error", device_threshold=1):
    sm_dev, red_dev = gpu_seg_ops(rag_dev)
    sm_h, red_h = pk.to_host((sm_dev, red_dev))
    out_dev = gpu_vfa(*pk.to_device((q, k, v, cu), backend=backend))
    out_h = pk.to_host(out_dev)

  assert isinstance(sm_h, RaggedArray)
  np.testing.assert_allclose(red_h, np.array([1.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float32), rtol=1e-5, atol=1e-5)
  ref = _ref_varlen_attn(q, k, v, cu, causal=True)
  np.testing.assert_allclose(out_h, ref, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 6. Ragged / variable-size grouped GEMM (ragged_matmul & grouped_matmul)
# ---------------------------------------------------------------------------


def test_ragged_matmul_exports():
  from parakeet.ragged import grouped_matmul as rag_grouped_matmul
  from parakeet.ragged import ragged_matmul as rag_ragged_matmul

  assert pk.ragged_matmul is rag_ragged_matmul is pk.ragged.ragged_matmul is dsl.ragged_matmul
  assert pk.grouped_matmul is rag_grouped_matmul is pk.ragged.grouped_matmul is dsl.grouped_matmul
  assert "ragged_matmul" in pk.__all__
  assert "grouped_matmul" in pk.__all__


@pytest.mark.parametrize("weight_rank", [2, 3])
@pytest.mark.parametrize("bias_mode", [None, "1d", "2d"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.float16])
def test_ragged_matmul_shared_and_per_group_with_bias(weight_rank, bias_mode, dtype):
  rng = np.random.default_rng(1520 + weight_rank * 10)
  offsets = np.array([0, 0, 3, 3, 9, 10, 10], dtype=np.int64)
  groups, d_in, d_out = len(offsets) - 1, 8, 5
  x = (rng.integers(-8, 9, size=(int(offsets[-1]), d_in)) / 4).astype(dtype)
  rag = RaggedArray(x, offsets)
  if weight_rank == 2:
    w = (rng.integers(-8, 9, size=(d_in, d_out)) / 4).astype(dtype)
  else:
    w = (rng.integers(-8, 9, size=(groups, d_in, d_out)) / 4).astype(dtype)
  if bias_mode is None:
    b = None
  elif bias_mode == "1d":
    b = (rng.integers(-8, 9, size=(d_out,)) / 4).astype(dtype)
  else:
    b = (rng.integers(-8, 9, size=(groups, d_out)) / 4).astype(dtype)

  out = pk.ragged_matmul(rag, w, bias=b)
  assert isinstance(out, RaggedArray)
  assert out.values.dtype == np.dtype(dtype)
  np.testing.assert_array_equal(out.offsets, offsets)
  tol = 1e-2 if dtype is np.float16 else 1e-5
  for g in range(groups):
    wg = w if weight_rank == 2 else w[g]
    expected = rag[g].astype(np.float64) @ wg.astype(np.float64)
    if b is not None:
      expected = expected + (b if bias_mode == "1d" else b[g]).astype(np.float64)
    np.testing.assert_allclose(out[g].astype(np.float64), expected, rtol=tol, atol=tol)

  # Also check grouped_matmul parity with bias=
  out_gm = pk.ragged.grouped_matmul(rag, w, bias=b)
  np.testing.assert_array_equal(out_gm.values, out.values)


def test_ragged_matmul_empty_and_validation():
  # All-empty segments and 0-segment RaggedArray
  empty_segs = RaggedArray(np.empty((0, 4), dtype=np.float32), np.array([0, 0, 0], dtype=np.int64))
  w2 = np.ones((4, 3), dtype=np.float32)
  w3 = np.ones((2, 4, 3), dtype=np.float32)
  b1 = np.ones((3,), dtype=np.float32)
  b2 = np.ones((2, 3), dtype=np.float32)
  for w, b in ((w2, None), (w2, b1), (w2, b2), (w3, None), (w3, b1), (w3, b2)):
    res = pk.ragged_matmul(empty_segs, w, bias=b)
    assert res.values.shape == (0, 3)
    np.testing.assert_array_equal(res.offsets, empty_segs.offsets)

  zero_seg = RaggedArray(np.empty((0, 4), dtype=np.float32), np.array([0], dtype=np.int64))
  res0 = pk.ragged_matmul(zero_seg, np.ones((0, 4, 3), dtype=np.float32), bias=np.ones((0, 3), dtype=np.float32))
  assert res0.values.shape == (0, 3)

  # Shape mismatch checks
  rag = RaggedArray(np.ones((3, 4), dtype=np.float32), np.array([0, 1, 3], dtype=np.int64))
  with pytest.raises(ValueError, match="inner dimensions"):
    pk.ragged_matmul(rag, np.ones((5, 3), dtype=np.float32))
  with pytest.raises(ValueError, match="bias width"):
    pk.ragged_matmul(rag, w2, bias=np.ones((4,), dtype=np.float32))
  with pytest.raises(ValueError, match="bias group counts"):
    pk.ragged_matmul(rag, w3, bias=np.ones((3, 3), dtype=np.float32))
  with pytest.raises(ValueError, match="bias width"):
    pk.ragged_matmul(rag, w3, bias=np.ones((2, 4), dtype=np.float32))


def test_ragged_matmul_bfloat16():
  bf16 = pytest.importorskip("ml_dtypes").bfloat16
  rng = np.random.default_rng(1521)
  offsets = np.array([0, 0, 4, 4, 11], dtype=np.int64)
  x = (rng.integers(-16, 17, size=(11, 32)) / 16).astype(bf16)
  w2 = (rng.integers(-16, 17, size=(32, 7)) / 16).astype(bf16)
  w3 = (rng.integers(-16, 17, size=(4, 32, 7)) / 16).astype(bf16)
  b1 = (rng.integers(-16, 17, size=(7,)) / 16).astype(bf16)
  b2 = (rng.integers(-16, 17, size=(4, 7)) / 16).astype(bf16)
  rag = RaggedArray(x, offsets)

  out2 = pk.ragged_matmul(rag, w2, bias=b1)
  assert out2.values.dtype == np.dtype(bf16)
  ref2 = (x.astype(np.float32) @ w2.astype(np.float32)).astype(bf16).astype(np.float32) + b1.astype(np.float32)
  np.testing.assert_allclose(out2.values.astype(np.float32), ref2.astype(bf16).astype(np.float32), rtol=1e-2, atol=1e-2)

  out3 = pk.ragged_matmul(rag, w3, bias=b2)
  assert out3.values.dtype == np.dtype(bf16)
  for g in range(4):
    ref_g = (rag[g].astype(np.float32) @ w3[g].astype(np.float32)).astype(bf16).astype(np.float32) + b2[g].astype(
      np.float32
    )
    np.testing.assert_allclose(out3[g].astype(np.float32), ref_g.astype(bf16).astype(np.float32), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("weight_rank", [2, 3])
@pytest.mark.parametrize("bias_mode", ["1d", "2d"])
def test_ragged_matmul_vjp_gradients(weight_rank, bias_mode):
  rng = np.random.default_rng(1522 + weight_rank * 3)
  offsets = np.array([0, 2, 2, 5, 6], dtype=np.int64)
  groups, d_in, d_out = len(offsets) - 1, 4, 3
  vals = rng.standard_normal((int(offsets[-1]), d_in)).astype(np.float64)
  w = (
    rng.standard_normal((d_in, d_out)).astype(np.float64)
    if weight_rank == 2
    else rng.standard_normal((groups, d_in, d_out)).astype(np.float64)
  )
  b = (
    rng.standard_normal((d_out,)).astype(np.float64)
    if bias_mode == "1d"
    else rng.standard_normal((groups, d_out)).astype(np.float64)
  )
  cot = rng.standard_normal((int(offsets[-1]), d_out)).astype(np.float64)
  rag = RaggedArray(vals, offsets)

  def loss(r, weight, bias):
    return np.sum(pk.ragged_matmul(r, weight, bias=bias).values * cot)

  dr, dw, db = pk.grad(loss, argnum=(0, 1, 2))(rag, w, b)
  assert isinstance(dr, RaggedArray)
  np.testing.assert_array_equal(dr.offsets, offsets)

  ref_dx = np.zeros_like(vals)
  ref_dw = np.zeros_like(w)
  ref_db = np.zeros_like(b)
  for g in range(groups):
    s, e = int(offsets[g]), int(offsets[g + 1])
    if s == e:
      continue
    wg = w if weight_rank == 2 else w[g]
    ref_dx[s:e] = cot[s:e] @ wg.T
    if weight_rank == 2:
      ref_dw += vals[s:e].T @ cot[s:e]
    else:
      ref_dw[g] = vals[s:e].T @ cot[s:e]
    if bias_mode == "1d":
      ref_db += cot[s:e].sum(axis=0)
    else:
      ref_db[g] = cot[s:e].sum(axis=0)

  np.testing.assert_allclose(dr.values, ref_dx, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(dw, ref_dw, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(db, ref_db, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(os.name != "posix", reason="the CUDA simulator requires a POSIX C++ toolchain")
def test_ragged_matmul_cuda_zero_fallback(tmp_path):
  import subprocess
  import sys

  script = tmp_path / "ragged_cuda_check.py"
  script.write_text(
    """
import numpy as np
import parakeet as pk
from parakeet import RaggedArray

@pk.jit(backend="cuda")
def run_shared_bias(rag, w, b):
  return pk.ragged_matmul(rag, w, bias=b)

@pk.jit(backend="cuda")
def run_grouped_bias(rag, w, b):
  return pk.ragged_matmul(rag, w, bias=b)

rng = np.random.default_rng(1523)
offsets = np.array([0, 0, 4, 4, 12, 16, 16], dtype=np.int64)
for dt in (np.float32, np.float64, np.float16):
  x = (rng.integers(-8, 9, size=(16, 16)) / 4).astype(dt)
  w2 = (rng.integers(-8, 9, size=(16, 16)) / 4).astype(dt)
  w3 = (rng.integers(-8, 9, size=(6, 16, 16)) / 4).astype(dt)
  b1 = (rng.integers(-8, 9, size=(16,)) / 4).astype(dt)
  b2 = (rng.integers(-8, 9, size=(6, 16)) / 4).astype(dt)
  rag = RaggedArray(x, offsets)
  with pk.options(device_threshold=1, device_fallback="error", blas=False, tensor_cores=True):
    out2 = run_shared_bias(rag, w2, b1)
    out3 = run_grouped_bias(rag, w3, b2)
    out3_1d = run_grouped_bias(rag, w3, b1)
    if dt is np.float16:
      spec = run_shared_bias.specialize(rag, w2, b1)
      metas = [k.device.extra.get("tiled", {}) for k in spec.module.kernels if k.device]
      assert any(m.get("dense_gemm") and m.get("gemm_bias") and m.get("gemm_storage") == "float16" for m in metas), metas
  tol = 1e-2 if dt is np.float16 else 1e-5
  np.testing.assert_allclose(out2.values.astype(np.float64), x.astype(np.float64) @ w2.astype(np.float64) + b1.astype(np.float64), rtol=tol, atol=tol)
  for g in range(6):
    np.testing.assert_allclose(out3[g].astype(np.float64), rag[g].astype(np.float64) @ w3[g].astype(np.float64) + b2[g].astype(np.float64), rtol=tol, atol=tol)
    np.testing.assert_allclose(out3_1d[g].astype(np.float64), rag[g].astype(np.float64) @ w3[g].astype(np.float64) + b1.astype(np.float64), rtol=tol, atol=tol)
print("ragged-cuda-ok")
"""
  )
  env = dict(os.environ, PARAKEET_CUDA_SIMULATE="1")
  proc = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=False)
  assert proc.returncode == 0 and "ragged-cuda-ok" in proc.stdout, proc.stdout + proc.stderr
