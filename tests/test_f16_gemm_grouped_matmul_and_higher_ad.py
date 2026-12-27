"""Tests for hardware float16 conversion & pure-compiled CPU f16/bf16 GEMM widening,
per-group CPU GEMM lowering for grouped_matmul/ragged_matmul, and higher-order AD
through CustomAD saved-output/passthrough residuals."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par


@par.jit
def _f16_roundtrip(x):
  return x.astype(np.float32).astype(np.float16)


@par.jit
def _f16_matmul(a, b):
  return a @ b


def test_f16_exhaustive_roundtrip_and_blas_false_gemm_widening():
  # Exhaustive check over all 65,536 IEEE binary16 bit patterns
  all_u16 = np.arange(65536, dtype=np.uint16)
  all_f16 = all_u16.view(np.float16)
  with par.options(backend="multicore", num_threads=2):
    got = np.asarray(_f16_roundtrip(all_f16))
  ref = all_f16.astype(np.float32).astype(np.float16)
  finite_or_inf = ~np.isnan(ref)
  np.testing.assert_array_equal(got.view(np.uint16)[finite_or_inf], ref.view(np.uint16)[finite_or_inf])
  np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))

  # Pure-compiled CPU (blas=False) float16 GEMM widens operands once (O(MK + KN))
  # instead of unpacking float16 inside the O(MNK) inner contraction loop.
  rng = np.random.default_rng(31)
  a = (rng.standard_normal((64, 48)) * 0.25).astype(np.float16)
  b = (rng.standard_normal((48, 32)) * 0.25).astype(np.float16)
  with par.options(backend="multicore", num_threads=2, blas=False):
    out = np.asarray(_f16_matmul(a, b))
    ir_txt = _f16_matmul.specialize(a, b).ir
  ref_mm = (a.astype(np.float32) @ b.astype(np.float32)).astype(np.float16)
  np.testing.assert_allclose(out.astype(np.float32), ref_mm.astype(np.float32), rtol=2e-2, atol=2e-2)
  # Both float32 widened buffers are materialized before the tiled contraction
  assert ir_txt.count("= alloc(float32,") >= 2

  # Batched 3D float16 matmul with blas=False also widens cleanly
  a3 = (rng.standard_normal((4, 16, 24)) * 0.25).astype(np.float16)
  b3 = (rng.standard_normal((4, 24, 12)) * 0.25).astype(np.float16)
  with par.options(backend="multicore", num_threads=2, blas=False):
    out3 = np.asarray(_f16_matmul(a3, b3))
  ref3 = (a3.astype(np.float32) @ b3.astype(np.float32)).astype(np.float16)
  np.testing.assert_allclose(out3.astype(np.float32), ref3.astype(np.float32), rtol=2e-2, atol=2e-2)


@par.jit
def _grouped_mm(rag, w):
  return par.grouped_matmul(rag, w)


@par.jit
def _grouped_mm_bias(rag, w, b):
  return par.ragged_matmul(rag, w, bias=b)


@pytest.mark.parametrize("blas_flag", [True, False])
@pytest.mark.parametrize("bias_mode", ["none", "1d", "2d"])
def test_grouped_matmul_cpu_per_group_gemm(blas_flag: bool, bias_mode: str):
  rng = np.random.default_rng(77)
  sizes = np.array([0, 1, 17, 0, 35, 8, 0], dtype=np.int32)
  offsets = np.concatenate((np.zeros(1, dtype=np.int32), np.cumsum(sizes, dtype=np.int32)))
  g, k, n = len(sizes), 24, 16
  vals = rng.standard_normal((int(offsets[-1]), k)).astype(np.float32)
  wts = rng.standard_normal((g, k, n)).astype(np.float32)
  rag = par.RaggedArray(vals, offsets)

  if bias_mode == "none":
    bias = None
  elif bias_mode == "1d":
    bias = rng.standard_normal((n,)).astype(np.float32)
  else:
    bias = rng.standard_normal((g, n)).astype(np.float32)

  expected = np.concatenate(
    [
      (
        vals[a:b].astype(np.float64) @ wts[gi].astype(np.float64)
        + (0.0 if bias is None else (bias if bias_mode == "1d" else bias[gi]).astype(np.float64))
      )
      for gi, (a, b) in enumerate(zip(offsets[:-1], offsets[1:], strict=True))
    ]
  )

  with par.options(backend="multicore", num_threads=2, blas=blas_flag):
    if bias is None:
      res = _grouped_mm(rag, wts)
      ir_txt = _grouped_mm.specialize(rag, wts).ir
    else:
      res = _grouped_mm_bias(rag, wts, bias)
      ir_txt = _grouped_mm_bias.specialize(rag, wts, bias).ir

  np.testing.assert_array_equal(np.asarray(res.offsets), offsets)
  np.testing.assert_allclose(np.asarray(res.values), expected, rtol=2e-5, atol=3e-5)
  # Per-group GEMM emits no binary search (mid = lo + ((hi - lo) >> 1))
  assert ">> 1" not in ir_txt
  from parakeet.backends import blas as cpu_blas

  if blas_flag and cpu_blas.available():
    assert "@gemm(" in ir_txt


def _seg_lse_loss(v, off):
  return np.sum(par.segmented_logsumexp(par.RaggedArray(v, off)) ** 2)


def _seg_sm_loss(v, off):
  w = np.array([1.0, -0.5, 2.0, 0.25, -1.5], dtype=np.float64)
  return np.sum((par.segmented_softmax(par.RaggedArray(v, off)).values * w) ** 2)


def _seg_logsm_loss(v, off):
  w = np.array([0.5, 1.0, -0.25, 1.5, 0.75], dtype=np.float64)
  return np.sum(par.segmented_log_softmax(par.RaggedArray(v, off)).values * w)


_g1_lse = par.grad(_seg_lse_loss)
_g1_sm = par.grad(_seg_sm_loss)
_g1_logsm = par.grad(_seg_logsm_loss)


def _g2_lse_obj(v, off):
  return np.sum(_g1_lse(v, off) ** 2)


def _g2_sm_obj(v, off):
  return np.sum(_g1_sm(v, off) ** 2)


def _g2_logsm_obj(v, off):
  return np.sum(_g1_logsm(v, off) ** 2)


@pytest.mark.parametrize(
  ("obj_fn", "name"),
  [
    (_g2_lse_obj, "segmented_logsumexp"),
    (_g2_sm_obj, "segmented_softmax"),
    (_g2_logsm_obj, "segmented_log_softmax"),
  ],
)
def test_higher_order_grad_segmented_custom_ad(obj_fn, name: str):
  v = np.array([1.0, 2.0, 3.0, -1.0, 0.5], dtype=np.float64)
  off = np.array([0, 3, 5], dtype=np.int64)
  g2 = par.grad(obj_fn)
  with par.options(backend="multicore", num_threads=2, verify_contracts=True, verify_analysis=True):
    got = np.asarray(g2(v, off))

  eps = 1e-6
  fd = np.zeros_like(v)
  for i in range(len(v)):
    vp, vm = v.copy(), v.copy()
    vp[i] += eps
    vm[i] -= eps
    fd[i] = (float(obj_fn(vp, off)) - float(obj_fn(vm, off))) / (2.0 * eps)
  np.testing.assert_allclose(got, fd, rtol=1e-4, atol=1e-5, err_msg=f"2nd-order grad mismatch on {name}")
