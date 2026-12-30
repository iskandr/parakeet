"""CPU-only tests for the direct PTX 7.8 emitter, PtxTidy, and PtxCheck verifier."""

from __future__ import annotations

import os
import re
import struct
import sys

import numpy as np
import pytest

_SKIP_WIN32_SIM = pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX C++")
_SKIP_NON_POSIX = pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires POSIX")

import parakeet as par
from parakeet.backends.cuda import _canonicalize_cuda_kernel
from parakeet.backends.ptx import (
  PtxCheckError,
  PtxEntry,
  PtxInst,
  bundle_ptx_module,
  emit_ptx_entry_body,
  emit_ptx_kernel,
  format_ptx_entry,
  ptx_check,
  ptx_tidy,
  verify_ptx,
)


def _cuda_plans(fn, *args, **opts):
  base = dict(backend="cuda", device_threshold=1, device_fallback="silent", verify=False)
  base.update(opts)
  with par.options(**base):
    spec = fn.specialize(*args)
  return [k.device for k in spec.module.kernels if k.device is not None]


@_SKIP_WIN32_SIM
def test_ptx_plain_elementwise_sqrt_and_where(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  CudaDevice._instance = None
  try:

    @par.jit
    def adam_step(p, g, m, v, lr, b1, b2, bc1, bc2):
      mn = b1 * m + (np.float32(1.0) - b1) * g
      vn = b2 * v + (np.float32(1.0) - b2) * g * g
      pn = p - (lr * mn / bc1) / (np.sqrt(vn / bc2) + np.float32(1e-8))
      return np.where(pn > np.float32(-10.0), pn, np.float32(-10.0)), mn, vn

    x = np.ones(4096, dtype=np.float32)
    s = np.float32(0.1)
    plans = _cuda_plans(adam_step, x, x, x, x, s, s, s, s, s)
    assert plans
    for plan in plans:
      ptx = emit_ptx_kernel(plan)
      assert ptx is not None
      verify_ptx(ptx)
      assert "sqrt.rn.f32" in ptx
      assert "div.rn.f32" in ptx
      assert "selp.f32" in ptx
  finally:
    CudaDevice._instance = None


@_SKIP_WIN32_SIM
def test_ptx_integer_ops_and_bounds_check(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  CudaDevice._instance = None
  try:

    @par.jit
    def int_kernel(a, b, table, idx):
      q = (a // np.maximum(b, np.int64(1))) + (a % np.maximum(b, np.int64(1)))
      bits = (a & b) ^ (a | np.int64(3))
      sh = (a << np.int64(2)) + (b >> np.int64(1))
      return q + bits + sh + table[idx]

    a = np.arange(1, 2049, dtype=np.int64)
    b = np.arange(2, 2050, dtype=np.int64)
    table = np.arange(2048, dtype=np.int64)
    idx = np.arange(2048, dtype=np.int64)
    plans = _cuda_plans(int_kernel, a, b, table, idx, bounds_check=True)
    assert plans
    ptx = emit_ptx_kernel(plans[0])
    assert ptx is not None
    verify_ptx(ptx)
    assert "atom.global.cas.b32" in ptx
    assert "div.s64" in ptx
    assert "rem.s64" in ptx
    assert "xor.b64" in ptx
  finally:
    CudaDevice._instance = None


@_SKIP_WIN32_SIM
def test_ptx_atomic_scatter_and_split_reduce(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  CudaDevice._instance = None
  try:

    @par.jit
    def scatter_hist(bins, vals):
      return par.scatter_add(256, bins, vals)

    bins = np.arange(4096, dtype=np.int64) % 256
    vals = np.ones(4096, dtype=np.float32)
    plans = _cuda_plans(scatter_hist, bins, vals)
    assert plans
    ptx_texts = [emit_ptx_kernel(p) for p in plans]
    assert any(t is not None and "atom.global.add.f32" in t for t in ptx_texts)
    for dtype in (np.int64, np.uint64):
      wide = np.full(len(bins), 1 << 32, dtype=dtype)
      wide[::3] = np.array(-17).astype(dtype)
      plans = _cuda_plans(scatter_hist, bins, wide)
      assert any("atom.global.add.u64" in (emit_ptx_kernel(p) or "") for p in plans)
      expected = np.zeros(256, dtype=dtype)
      np.add.at(expected, bins, wide)
      with par.options(backend="cuda", device_threshold=1):
        np.testing.assert_array_equal(scatter_hist(bins, wide), expected)
    for t in ptx_texts:
      if t is not None:
        verify_ptx(t)
  finally:
    CudaDevice._instance = None


@_SKIP_WIN32_SIM
def test_ptx_warp_row_reduce_layernorm_and_max(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  CudaDevice._instance = None
  try:

    @par.jit
    def layer_norm(x, g, b):
      mu = np.mean(x, axis=1, keepdims=True)
      var = np.mean((x - mu) ** np.float32(2.0), axis=1, keepdims=True)
      return (x - mu) / np.sqrt(var + np.float32(1e-5)) * g + b

    @par.jit
    def row_max_f64(x):
      return np.max(x, axis=1)

    x32 = np.ones((64, 128), dtype=np.float32)
    g32 = np.ones(128, dtype=np.float32)
    b32 = np.zeros(128, dtype=np.float32)
    ln_plans = _cuda_plans(layer_norm, x32, g32, b32)
    assert any(p.loop.warp_reduce is not None for p in ln_plans)
    for p in ln_plans:
      ptx = emit_ptx_kernel(p)
      assert ptx is not None
      verify_ptx(ptx)
      if p.loop.warp_reduce is not None:
        assert "shfl.sync.down.b32" in ptx
        assert "shfl.sync.idx.b32" in ptx
        assert "sqrt.rn.f32" in ptx

    x64 = np.ones((64, 96), dtype=np.float64)
    max_plans = _cuda_plans(row_max_f64, x64)
    assert max_plans
    for p in max_plans:
      ptx = emit_ptx_kernel(p)
      assert ptx is not None
      verify_ptx(ptx)
      if p.loop.warp_reduce is not None:
        assert "shfl.sync.down.b32" in ptx
        assert "mov.b64 {" in ptx
  finally:
    CudaDevice._instance = None


@_SKIP_WIN32_SIM
def test_ptx_fallback_on_libm_and_tiled_gemm(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  CudaDevice._instance = None
  try:

    @par.jit
    def with_sin(x):
      return np.sin(x)

    @par.jit
    def with_tanh_f64(x):
      return np.tanh(x)

    @par.jit
    def matmul_f32(a, b):
      return a @ b

    x = np.ones(4096, dtype=np.float32)
    sin_plans = _cuda_plans(with_sin, x)
    assert sin_plans and emit_ptx_kernel(sin_plans[0]) is None

    x64 = np.ones(4096, dtype=np.float64)
    tanh64_plans = _cuda_plans(with_tanh_f64, x64)
    assert tanh64_plans and emit_ptx_kernel(tanh64_plans[0]) is None

    a = np.ones((128, 128), dtype=np.float32)
    # Default SIMT SharedTilePlan emits direct PTX
    mm_plans = _cuda_plans(matmul_f32, a, a)
    assert mm_plans and any(p.loop.shared_tile is not None for p in mm_plans)
    for p in mm_plans:
      if p.loop.shared_tile is not None:
        ptx = emit_ptx_kernel(p)
        assert ptx is not None
        verify_ptx(ptx)

    # WMMA tensor-core SharedTilePlan cleanly falls back to NVRTC (returns None)
    mm_wmma_plans = _cuda_plans(matmul_f32, a, a, tensor_cores=True)
    assert mm_wmma_plans and any(p.extra.get("tiled", {}).get("matrix_unit") == "wmma" for p in mm_wmma_plans)
    assert all(
      emit_ptx_kernel(p) is None for p in mm_wmma_plans if p.extra.get("tiled", {}).get("matrix_unit") == "wmma"
    )
  finally:
    CudaDevice._instance = None


@_SKIP_WIN32_SIM
def test_ptx_math_exp_log_tanh_sigmoid_softmax_gelu(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  CudaDevice._instance = None
  try:

    @par.jit
    def activations(x):
      e = np.exp(x) + np.exp2(x)
      lg = np.log(np.abs(x) + np.float32(1.0)) + np.log2(np.abs(x) + np.float32(1.0))
      th = np.tanh(x)
      sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-x))
      return e + lg + th + sig + par.nn.gelu(x)

    @par.jit
    def row_softmax(x):
      return par.nn.softmax(x, axis=1)

    @par.jit
    def row_log_softmax(x):
      return par.nn.log_softmax(x, axis=1)

    x1d = np.linspace(-3.0, 3.0, 4096, dtype=np.float32)
    act_plans = _cuda_plans(activations, x1d)
    assert act_plans
    for p in act_plans:
      ptx = emit_ptx_kernel(p)
      assert ptx is not None, "expected direct PTX emission with zero NVRTC fallback"
      verify_ptx(ptx)
      assert "ex2.approx.ftz.f32" in ptx
      assert "fma.rn.f32" in ptx
      assert "cvt.rni.f32.f32" in ptx
      assert "div.rn.f32" in ptx

    x2d = np.linspace(-2.0, 2.0, 64 * 128, dtype=np.float32).reshape(64, 128)
    for fn in (row_softmax, row_log_softmax):
      plans = _cuda_plans(fn, x2d)
      assert plans
      for p in plans:
        ptx = emit_ptx_kernel(p)
        assert ptx is not None, f"expected direct PTX emission for {fn.fn.__name__}"
        verify_ptx(ptx)
      assert any("ex2.approx.ftz.f32" in (emit_ptx_kernel(p) or "") for p in plans)
      assert any("shfl.sync.down.b32" in (emit_ptx_kernel(p) or "") for p in plans)
  finally:
    CudaDevice._instance = None


@_SKIP_WIN32_SIM
def test_ptx_float16_elementwise_cast_and_reduction(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  CudaDevice._instance = None
  try:

    @par.jit
    def ew_f16(x, y):
      return np.tanh(x + y * np.float16(2.0))

    @par.jit
    def cast_f16_to_f32(x):
      return x.astype(np.float32)

    @par.jit
    def cast_f32_to_f16(x):
      return x.astype(np.float16)

    @par.jit
    def cast_f64_to_f16(x):
      return x.astype(np.float16)

    @par.jit
    def row_sum_f16(x):
      return np.sum(x, axis=1)

    @par.jit
    def row_max_f16(x):
      return np.max(x, axis=1)

    @par.jit
    def col_sum_f16(x):
      return np.sum(x, axis=0)

    @par.jit
    def ln_f16(x, g, b):
      mu = np.mean(x, axis=1, keepdims=True)
      var = np.mean((x - mu) * (x - mu), axis=1, keepdims=True)
      return (x - mu) / np.sqrt(var + np.float16(1e-3)) * g + b

    a16 = np.ones(4096, dtype=np.float16)
    a32 = np.ones(4096, dtype=np.float32)
    a64 = np.ones(4096, dtype=np.float64)
    m16 = np.ones((64, 128), dtype=np.float16)
    g16 = np.ones(128, dtype=np.float16)
    b16 = np.zeros(128, dtype=np.float16)

    ew_plans = _cuda_plans(ew_f16, a16, a16)
    assert ew_plans
    for p in ew_plans:
      ptx = emit_ptx_kernel(p)
      assert ptx is not None
      verify_ptx(ptx)
      assert "ld.global.u16" in ptx or "ld.global.nc.u16" in ptx
      assert "st.global.u16" in ptx
      assert "cvt.f32.f16" in ptx
      assert "cvt.rn.f16.f32" in ptx

    p_widen = _cuda_plans(cast_f16_to_f32, a16)
    assert p_widen
    ptx_w = emit_ptx_kernel(p_widen[0])
    assert ptx_w is not None
    verify_ptx(ptx_w)
    assert (
      ("ld.global.u16" in ptx_w or "ld.global.nc.u16" in ptx_w) and "cvt.f32.f16" in ptx_w and "st.global.f32" in ptx_w
    )

    p_narrow = _cuda_plans(cast_f32_to_f16, a32)
    assert p_narrow
    ptx_n = emit_ptx_kernel(p_narrow[0])
    assert ptx_n is not None
    verify_ptx(ptx_n)
    assert (
      ("ld.global.f32" in ptx_n or "ld.global.nc.f32" in ptx_n)
      and "cvt.rn.f16.f32" in ptx_n
      and "st.global.u16" in ptx_n
    )

    # float64 -> float16 stays on NVRTC single-rounding helper to avoid double rounding
    p_f64 = _cuda_plans(cast_f64_to_f16, a64)
    assert p_f64 and emit_ptx_kernel(p_f64[0]) is None

    for fn, args in [
      (row_sum_f16, (m16,)),
      (row_max_f16, (m16,)),
      (col_sum_f16, (m16,)),
      (ln_f16, (m16, g16, b16)),
    ]:
      plans = _cuda_plans(fn, *args)
      assert plans
      emitted = [emit_ptx_kernel(p) for p in plans]
      assert all(t is not None for t in emitted), f"NVRTC fallback on {fn.fn.__name__}"
      for t in emitted:
        verify_ptx(t)
      assert any(("ld.global.u16" in t or "ld.global.nc.u16" in t) and "cvt.f32.f16" in t for t in emitted)
  finally:
    CudaDevice._instance = None


def test_ptx_bfloat16_elementwise_cast_and_reduction():
  from parakeet.backends.device import KernelPlan
  from parakeet.ndtypes import BFloat16, BufType, Float32, Int64
  from parakeet.syntax import ir, ops

  # 1. Elementwise bfloat16 kernel: out[i] = exp(x[i] + scale) with bfloat16 scalar param & const
  chunk = ir.Var("chunk", Int64)
  start = ir.Var("start", Int64)
  stop = ir.Var("stop", Int64)
  iv = ir.Var("i", Int64)
  x_buf = ir.Var("x", BufType(BFloat16))
  out_buf = ir.Var("out", BufType(BFloat16))
  scale = ir.Var("scale", BFloat16)
  sum_e = ir.Prim("add", (ir.Load(x_buf, iv), scale), BFloat16)
  exp_e = ir.Prim("exp", (sum_e,), BFloat16)
  loop_ew = ir.ParLoop(
    total=ir.Const(1024, Int64),
    nchunks=ir.Const(4, Int64),
    chunk=chunk,
    start=start,
    stop=stop,
    body=[ir.ForRange(iv, start, stop, ops.ONE, [ir.Store(out_buf, iv, exp_e)], ir.Scope("loop"))],
    scope=ir.Scope("parloop"),
  )
  plan_ew = KernelPlan(
    loop=loop_ew, scalars=[scale], bufs=[x_buf, out_buf], written={out_buf.uid}, errors=[], source=""
  )

  # SM 8.0+ uses native cvt.rn.bf16.f32 + shl.b32/mov.b32 unpack
  ptx_sm80 = emit_ptx_kernel(plan_ew, arch="sm_80")
  assert ptx_sm80 is not None
  verify_ptx(ptx_sm80)
  assert "ld.param.u16" in ptx_sm80
  assert "ld.global.u16" in ptx_sm80
  assert "shl.b32" in ptx_sm80
  assert "cvt.rn.bf16.f32" in ptx_sm80
  assert "st.global.u16" in ptx_sm80
  assert "ex2.approx.ftz.f32" in ptx_sm80

  # Pre-SM 8.0 uses portable IEEE RNE bit-rounding fallback (no cvt.rn.bf16.f32)
  ptx_sm75 = emit_ptx_kernel(plan_ew, arch="sm_75")
  assert ptx_sm75 is not None
  verify_ptx(ptx_sm75)
  assert "cvt.rn.bf16.f32" not in ptx_sm75
  assert "ld.global.u16" in ptx_sm75
  assert "st.global.u16" in ptx_sm75
  assert "0x7fff" in ptx_sm75

  # 2. Warp-row reduction on bfloat16 input -> bfloat16 output (sum in f32, store bf16)
  row_i = ir.Var("row_i", Int64)
  k_i = ir.Var("k_i", Int64)
  n_rows = ir.Var("n_rows", Int64)
  n_cols = ir.Var("n_cols", Int64)
  in2d = ir.Var("in2d", BufType(BFloat16))
  out1d = ir.Var("out1d", BufType(BFloat16))
  acc_a = ir.Var("acc_a", Float32)
  acc_b = ir.Var("acc_b", Float32)
  res_v = ir.Var("res_v", Float32)
  idx_expr = ir.Prim("add", (ir.Prim("mul", (row_i, n_cols), Int64), k_i), Int64)
  par_scope = ir.Scope("parloop")
  red = ir.IndexReduce(
    shape=(n_cols,),
    index=(k_i,),
    body=[],
    folds=[
      ir.Fold(
        result=res_v,
        value=ir.Cast(ir.Load(in2d, idx_expr), Float32),
        a=acc_a,
        b=acc_b,
        combine=[],
        combined=ir.Prim("add", (acc_a, acc_b), Float32),
        init=None,
        op="add",
      )
    ],
    scope=ir.Scope("reduce"),
    home=par_scope,
  )
  stage = ir.WarpRowStage(
    before=[],
    reduce=red,
    after=[ir.Store(out1d, row_i, ir.Cast(res_v, BFloat16))],
    broadcast_vars=[],
  )
  wplan = ir.WarpRowReducePlan(shape=(n_rows,), index=(row_i,), k_dim=n_cols, stages=[stage], epilogue=None)
  loop_wr = ir.ParLoop(
    total=n_rows,
    nchunks=ir.Const(1, Int64),
    chunk=ir.Var("c", Int64),
    start=ir.Var("s", Int64),
    stop=ir.Var("e", Int64),
    body=[],
    scope=par_scope,
    warp_reduce=wplan,
  )
  plan_wr = KernelPlan(
    loop=loop_wr, scalars=[n_rows, n_cols], bufs=[in2d, out1d], written={out1d.uid}, errors=[], source=""
  )
  for arch, expect_cvt in (("sm_80", True), ("sm_75", False)):
    ptx_wr = emit_ptx_kernel(plan_wr, arch=arch)
    assert ptx_wr is not None
    verify_ptx(ptx_wr)
    assert "ld.global.u16" in ptx_wr
    assert "st.global.u16" in ptx_wr
    assert "shfl.sync.down.b32" in ptx_wr
    assert ("cvt.rn.bf16.f32" in ptx_wr) is expect_cvt


def test_ptx_inline_math_and_bf16_bit_accuracy():
  """Validate the exact float32 PTX polynomial/bit algorithms against NumPy across edge cases."""
  from parakeet.backends.ptx import (
    _EXP2_COEFFS_F32,
    _EXP_COEFFS_F32,
    _EXP_OVF_F32,
    _EXP_UDF_F32,
    _LN2_HI_F32,
    _LN2_LO_F32,
    _LOG2E_F32,
    _LOG_COEFFS_F32,
    _TANH_COEFFS_F32,
    _TANH_SAT_THRESH_F32,
    _TANH_SMALL_THRESH_F32,
  )

  def f32(v):
    return np.float32(v)

  def fma32(a, b, c):
    with np.errstate(all="ignore"):
      return np.float32(np.float64(a) * np.float64(b) + np.float64(c))

  def f32_bits(x):
    return np.asarray(x, dtype=np.float32).view(np.uint32)

  def bits_f32(u):
    return np.asarray(u, dtype=np.uint32).view(np.float32)

  def ptx_exp(x):
    x = np.asarray(x, dtype=np.float32)
    k = np.rint(x * f32(_LOG2E_F32)).astype(np.float32)
    r = fma32(-k, f32(_LN2_HI_F32), x)
    r = fma32(-k, f32(_LN2_LO_F32), r)
    p = f32(_EXP_COEFFS_F32[4])
    for c in (_EXP_COEFFS_F32[3], _EXP_COEFFS_F32[2], _EXP_COEFFS_F32[1], _EXP_COEFFS_F32[0], 1.0, 1.0):
      p = fma32(p, r, f32(c))
    k1 = np.rint(k * f32(0.5)).astype(np.float32)
    with np.errstate(all="ignore"):
      k2 = (k - k1).astype(np.float32)
      res = ((p * np.exp2(k1).astype(np.float32)).astype(np.float32) * np.exp2(k2).astype(np.float32)).astype(
        np.float32
      )
    res = np.where(x >= f32(_EXP_OVF_F32), f32(np.inf), res)
    res = np.where(x <= f32(_EXP_UDF_F32), f32(0.0), res)
    return res.astype(np.float32)

  def ptx_exp2(x):
    x = np.asarray(x, dtype=np.float32)
    k = np.rint(x).astype(np.float32)
    with np.errstate(all="ignore"):
      r = (x - k).astype(np.float32)
    p = f32(_EXP2_COEFFS_F32[5])
    for c in (*reversed(_EXP2_COEFFS_F32[:5]), 1.0):
      p = fma32(p, r, f32(c))
    k1 = np.rint(k * f32(0.5)).astype(np.float32)
    with np.errstate(all="ignore"):
      k2 = (k - k1).astype(np.float32)
      res = ((p * np.exp2(k1).astype(np.float32)).astype(np.float32) * np.exp2(k2).astype(np.float32)).astype(
        np.float32
      )
    res = np.where(x >= f32(128.0), f32(np.inf), res)
    res = np.where(x <= f32(-150.0), f32(0.0), res)
    return res.astype(np.float32)

  def ptx_log_common(x):
    x = np.asarray(x, dtype=np.float32)
    is_sub = x < bits_f32(np.uint32(0x00800000))
    with np.errstate(all="ignore"):
      x_norm = np.where(is_sub, (x * f32(16777216.0)).astype(np.float32), x)
    bias = np.where(is_sub, np.int32(151), np.int32(127))
    u = f32_bits(x_norm)
    u_adj = (u + np.uint32(0x004AFB0D)).astype(np.uint32)
    e = ((u_adj >> np.uint32(23)).astype(np.int32) - bias).astype(np.float32)
    m = bits_f32(((u_adj & np.uint32(0x007FFFFF)) + np.uint32(0x3F3504F3)).astype(np.uint32))
    with np.errstate(all="ignore"):
      s = ((m - f32(1.0)) / (m + f32(1.0))).astype(np.float32)
    z = (s * s).astype(np.float32)
    p = f32(_LOG_COEFFS_F32[3])
    for c in (_LOG_COEFFS_F32[2], _LOG_COEFFS_F32[1], _LOG_COEFFS_F32[0]):
      p = fma32(p, z, f32(c))
    ln_m = fma32((s * z).astype(np.float32), p, (s + s).astype(np.float32))
    return e, ln_m

  def ptx_log_specials(x, res):
    res = np.where(x == f32(np.inf), f32(np.inf), res)
    res = np.where(x == f32(0.0), f32(-np.inf), res)
    return np.where((x < f32(0.0)) | np.isnan(x), f32(np.nan), res).astype(np.float32)

  def ptx_log(x):
    e, ln_m = ptx_log_common(x)
    res = fma32(e, f32(_LN2_HI_F32), fma32(e, f32(_LN2_LO_F32), ln_m))
    return ptx_log_specials(x, res)

  def ptx_log2(x):
    e, ln_m = ptx_log_common(x)
    res = fma32(ln_m, f32(_LOG2E_F32), e)
    return ptx_log_specials(x, res)

  def ptx_tanh(x):
    x = np.asarray(x, dtype=np.float32)
    a = np.abs(x)
    z = (a * a).astype(np.float32)
    p = f32(_TANH_COEFFS_F32[4])
    for c in reversed(_TANH_COEFFS_F32[:4]):
      p = fma32(p, z, f32(c))
    small = fma32((a * z).astype(np.float32), p, a)
    t = ptx_exp((f32(-2.0) * a).astype(np.float32))
    with np.errstate(all="ignore"):
      med = (f32(1.0) - ((t + t).astype(np.float32) / (t + f32(1.0)).astype(np.float32))).astype(np.float32)
    mag = np.where(a < f32(_TANH_SMALL_THRESH_F32), small, med)
    mag = np.where(a >= f32(_TANH_SAT_THRESH_F32), f32(1.0), mag)
    return bits_f32(f32_bits(mag) | (f32_bits(x) & np.uint32(0x80000000)))

  def ptx_sigmoid(x):
    with np.errstate(all="ignore"):
      return (f32(1.0) / (f32(1.0) + ptx_exp(-np.asarray(x, dtype=np.float32)))).astype(np.float32)

  edges = np.array(
    [
      0.0,
      -0.0,
      1e-45,
      1e-38,
      1e-7,
      -1e-7,
      1e-4,
      -1e-4,
      0.5,
      -0.5,
      0.55,
      -0.55,
      1.0,
      -1.0,
      2.0,
      -2.0,
      9.0,
      -9.0,
      9.02,
      -9.02,
      10.0,
      -10.0,
      88.0,
      88.72283,
      88.72284,
      100.0,
      -87.3,
      -100.0,
      -103.972,
      -104.0,
      np.inf,
      -np.inf,
      np.nan,
    ],
    dtype=np.float32,
  )

  for sim_fn, ref_fn, sweep in [
    (ptx_exp, np.exp, np.concatenate([edges, np.linspace(-104, 89, 20000, dtype=np.float32)])),
    (ptx_exp2, np.exp2, np.concatenate([edges, np.linspace(-151, 129, 20000, dtype=np.float32)])),
    (
      ptx_log,
      np.log,
      np.concatenate(
        [
          edges,
          np.exp(np.linspace(-103, 88, 20000)).astype(np.float32),
          np.array([2.0**k for k in range(-149, 128)], dtype=np.float32),
        ]
      ),
    ),
    (
      ptx_log2,
      np.log2,
      np.concatenate(
        [
          edges,
          np.exp(np.linspace(-103, 88, 20000)).astype(np.float32),
          np.array([2.0**k for k in range(-149, 128)], dtype=np.float32),
        ]
      ),
    ),
    (ptx_tanh, np.tanh, np.concatenate([edges, np.linspace(-12, 12, 20000, dtype=np.float32)])),
    (
      ptx_sigmoid,
      lambda z: (f32(1.0) / (f32(1.0) + np.exp(-z))).astype(np.float32),
      np.concatenate([edges, np.linspace(-20, 20, 20000, dtype=np.float32)]),
    ),
  ]:
    got = sim_fn(sweep)
    with np.errstate(all="ignore"):
      ref = ref_fn(sweep).astype(np.float32)
    assert np.array_equal(np.isnan(got), np.isnan(ref))
    assert np.array_equal(np.isinf(got), np.isinf(ref))
    assert np.array_equal(np.sign(got[np.isinf(ref)]), np.sign(ref[np.isinf(ref)]))
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)

  # Preserve -0.0 signbit for tanh(-0.0)
  assert np.signbit(ptx_tanh(np.array([-0.0], dtype=np.float32))[0])

  # Validate portable bf16 bit-rounding formula matches parakeet.prims._py_f32_to_bf16 bit-for-bit
  from parakeet.prims import _py_bf16_to_f32, _py_f32_to_bf16

  bf16_vals = np.array(
    [0.0, -0.0, 1.0, -1.0, 1.5, 1.0 + 2.0**-8, 1.0 + 3.0 * 2.0**-8, 3.38953139e38, np.inf, -np.inf, np.nan],
    dtype=np.float32,
  )
  for v in bf16_vals:
    u = int(f32_bits(v))
    if (u & 0x7FFFFFFF) > 0x7F800000:
      h = ((u >> 16) | 0x0040) & 0xFFFF
    else:
      h = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
    assert h == _py_f32_to_bf16(float(v))
    unpacked = float(bits_f32(np.uint32(h) << np.uint32(16)))
    if np.isnan(v):
      assert np.isnan(unpacked)
    else:
      assert unpacked == _py_bf16_to_f32(h)


def test_ptx_tidy_prunes_dead_registers_and_keeps_side_effects():
  entry = PtxEntry(
    name="parakeet_test",
    params=[(".u64", "p_out")],
    reg_types={"%rd0": ".b64", "%f0": ".f32", "%f1": ".f32", "%f2": ".f32", "%f3": ".f32"},
    insts=[
      PtxInst("ld.param.u64 %rd0, [p_out];", defs=("%rd0",)),
      PtxInst("mov.f32 %f0, 0f3F800000;", defs=("%f0",)),
      PtxInst("add.f32 %f1, %f0, %f0;", defs=("%f1",), uses=("%f0",)),  # dead
      PtxInst("mul.f32 %f2, %f1, %f0;", defs=("%f2",), uses=("%f1", "%f0")),  # dead
      PtxInst("atom.global.add.f32 %f3, [%rd0], %f0;", defs=("%f3",), uses=("%rd0", "%f0"), side_effect=True),
      PtxInst("ret;", side_effect=True),
    ],
  )
  tidied = ptx_tidy(entry)
  text = bundle_ptx_module([format_ptx_entry(tidied)])
  verify_ptx(text)
  assert "%f1" not in tidied.reg_types
  assert "%f2" not in tidied.reg_types
  assert "%f3" in tidied.reg_types  # side-effecting atom destination preserved
  assert len(tidied.insts) == 4


def test_ptx_check_catches_invalid_ptx():
  assert ptx_check(".visible .entry foo() { ret; }")  # missing header
  bad_reg = """
.version 7.8
.target sm_80
.address_size 64
.visible .entry k(.param .u64 p0)
{
  .reg .b64 %rd0;
  ld.param.u64 %rd0, [p0];
  add.s64 %rd1, %rd0, 1;
  ret;
}
"""
  errs = ptx_check(bad_reg)
  assert any("undeclared register %rd1" in e for e in errs)

  bad_op = """
.version 7.8
.target sm_80
.address_size 64
.visible .entry k(.param .s32 p0)
{
  .reg .b32 %r0, %r1;
  ld.param.s32 %r0, [p0];
  mul.s32 %r1, %r0, %r0;
  and.s32 %r1, %r0, 7;
  bra L_missing;
  ret;
}
"""
  errs = ptx_check(bad_op)
  assert any("mul requires .lo" in e for e in errs)
  assert any("bitwise op" in e for e in errs)
  assert any("undefined label L_missing" in e for e in errs)
  bad_cas = """
.version 7.8
.target sm_80
.address_size 64
.visible .entry k(.param .u64 p0)
{
  .reg .b64 %rd0;
  .reg .b32 %r0;
  ld.param.u64 %rd0, [p0];
  atom.global.cas.b32 %r0, [%rd0], 0, 1;
  ret;
}
"""
  assert any("requires register operands" in e for e in ptx_check(bad_cas))
  bad_bf16_arch = """
.version 7.8
.target sm_75
.address_size 64
.visible .entry k(.param .f32 p0)
{
  .reg .f32 %f0;
  .reg .b16 %h0;
  ld.param.f32 %f0, [p0];
  cvt.rn.bf16.f32 %h0, %f0;
  fma.f32 %f0, %f0, %f0, %f0;
  ex2.f32 %f0, %f0;
  ret;
}
"""
  errs_bf16 = ptx_check(bad_bf16_arch)
  assert any("requires .target sm_80" in e for e in errs_bf16)
  assert any("requires rounding mode" in e for e in errs_bf16)
  assert any("requires .approx" in e for e in errs_bf16)

  bad_smem = """
.version 7.8
.target sm_80
.address_size 64
.visible .entry k(.param .s64 p0)
{
  .shared .align 12 .b8 parakeet_smem[65536];
  ret;
}
"""
  errs_smem = ptx_check(bad_smem)
  assert any("non-power-of-two .shared alignment" in e for e in errs_smem)
  assert any("static shared memory" in e for e in errs_smem)

  with pytest.raises(PtxCheckError):
    verify_ptx(bad_op)


@_SKIP_WIN32_SIM
def test_ptx_nanogpt_coverage_and_bundled_module(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  CudaDevice._instance = None
  try:
    from examples import nanogpt

    rng = np.random.default_rng(0)
    model = nanogpt.NanoGPT(vocab=65, context=64, width=128, layers=2, heads=4, rng=rng, dtype=np.float32)
    tok = rng.integers(0, 65, size=(16, 64), dtype=np.int64)
    tgt = rng.integers(0, 65, size=(16, 64), dtype=np.int64)
    cas = par.nn.causal_mask(64)

    @par.jit
    def compiled_vg(m, t, y, c):
      return nanogpt.loss_and_grad(m, t, y, c)

    # With tensor_cores=True, WMMA kernels stay on NVRTC while all non-tiled kernels emit PTX
    plans = _cuda_plans(compiled_vg, model, tok, tgt, cas, tensor_cores=True)
    unique_by_canon = {}
    for p in plans:
      unique_by_canon.setdefault(_canonicalize_cuda_kernel(p.source), p)

    bodies = []
    for idx, p in enumerate(unique_by_canon.values()):
      body = emit_ptx_entry_body(p, entry_name=f"parakeet_ptx_{idx}")
      if body is not None:
        bodies.append(body)

    assert len(bodies) >= 0.50 * len(unique_by_canon), (len(bodies), len(unique_by_canon))
    bundled = bundle_ptx_module(bodies, arch="sm_80")
    verify_ptx(bundled)

    # With tensor_cores=False (default), SIMT SharedTilePlan GEMMs also emit direct PTX.
    # Custom-launch NVRTC-only kernels (monoidal_tile FlashAttention and SMEM row-scatter)
    # carry custom geometry in plan.extra["tiled"] and intentionally stay on NVRTC.
    CudaDevice._instance = None
    plans_simt = _cuda_plans(compiled_vg, model, tok, tgt, cas, tensor_cores=False)
    unique_simt = {}
    for p in plans_simt:
      unique_simt.setdefault(_canonicalize_cuda_kernel(p.source), p)
    simt_bodies = []
    for idx, p in enumerate(unique_simt.values()):
      body = emit_ptx_entry_body(p, entry_name=f"parakeet_simt_{idx}")
      if body is not None:
        simt_bodies.append(body)
    assert len(simt_bodies) >= 0.85 * len(unique_simt), (len(simt_bodies), len(unique_simt))
    bundled_simt = bundle_ptx_module(simt_bodies, arch="sm_80")
    verify_ptx(bundled_simt)
    assert ".shared .align 16 .b8 parakeet_smem[" in bundled_simt
    assert "fma.rn.f32" in bundled_simt
  finally:
    CudaDevice._instance = None


def _has_real_cuda() -> bool:
  import os

  if os.environ.get("PARAKEET_CUDA_SIMULATE", "").strip().lower() not in ("", "0", "false", "no"):
    return False
  try:
    import cupy

    return cupy.cuda.runtime.getDeviceCount() > 0
  except Exception:  # noqa: BLE001
    return False


def _reset_cuda_backend():
  from parakeet.backends.cuda import CudaDevice

  CudaDevice._instance = None
  par.api._backends.pop("cuda", None)


@pytest.mark.skipif(not _has_real_cuda(), reason="requires physical CUDA GPU")
def test_ptx_real_gpu_differential_parity_and_cu_module_load():
  from parakeet.backends.cuda import CudaDevice
  from parakeet.backends.cuda_rt import try_load_native_cuda_rt

  @par.jit
  def ptx_suite(x, y, bins, a, b, h, ma, mb, mbias):
    # Element-wise + sqrt + exp/log/tanh/softmax + float16 + warp LayerNorm + row max + atomic scatter + integer div/mod + SharedTilePlan GEMM
    mu = np.mean(x, axis=1, keepdims=True)
    var = np.mean((x - mu) ** np.float32(2.0), axis=1, keepdims=True)
    ln = (x - mu) / np.sqrt(var + np.float32(1e-5))
    sm = par.nn.softmax(x, axis=1)
    act = np.exp(y) + np.log(np.abs(y) + np.float32(0.5)) + np.tanh(y)
    h_out = np.tanh(h + np.float16(0.5))
    rmax = np.max(x, axis=1)
    hist = par.scatter_add(64, bins, y)
    q = (a // b) + (a % b) + ((a & b) ^ (a | np.int64(5)))
    gemm_out = np.tanh(ma @ mb + mbias)
    return ln, rmax, hist, q, sm, act, h_out, gemm_out

  rng = np.random.default_rng(7)
  x = rng.standard_normal((128, 128)).astype(np.float32)
  y = rng.standard_normal(4096).astype(np.float32)
  bins = rng.integers(0, 64, size=4096, dtype=np.int64)
  a = rng.integers(-500, 500, size=4096, dtype=np.int64)
  b = rng.integers(1, 37, size=4096, dtype=np.int64) * rng.choice(np.array([-1, 1], dtype=np.int64), size=4096)
  h = rng.standard_normal(4096).astype(np.float16)
  ma = rng.standard_normal((71, 53)).astype(np.float32) * np.float32(0.1)
  mb = rng.standard_normal((53, 67)).astype(np.float32) * np.float32(0.1)
  mbias = rng.standard_normal(67).astype(np.float32) * np.float32(0.1)

  # Run with direct PTX enabled
  _reset_cuda_backend()
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=False, cuda_compiler="ptx"):
    out_ptx = ptx_suite(x, y, bins, a, b, h, ma, mb, mbias)
    dev_ptx = CudaDevice.get()
    assert dev_ptx.driver.last_ptx_error is None, dev_ptx.driver.last_ptx_error
    assert dev_ptx.driver.ptx_compiled_count >= 6

  # Run with NVRTC only (differential reference)
  _reset_cuda_backend()
  par.api._tables.pop(ptx_suite.fn.__code__, None)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=False, cuda_compiler="nvrtc"):
    out_nvrtc = ptx_suite(x, y, bins, a, b, h, ma, mb, mbias)

  np.testing.assert_allclose(out_ptx[0], out_nvrtc[0], rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(out_ptx[1], out_nvrtc[1], rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(out_ptx[2], out_nvrtc[2], rtol=1e-4, atol=1e-4)
  np.testing.assert_array_equal(out_ptx[3], out_nvrtc[3])
  np.testing.assert_allclose(out_ptx[4], out_nvrtc[4], rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(out_ptx[5], out_nvrtc[5], rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(out_ptx[6].astype(np.float32), out_nvrtc[6].astype(np.float32), rtol=1e-3, atol=1e-3)
  np.testing.assert_allclose(out_ptx[7], out_nvrtc[7], rtol=1e-5, atol=1e-5)

  # Verify native cuModuleLoadDataEx / cuModuleGetFunction / cuModuleUnload directly
  native = try_load_native_cuda_rt()
  if native is not None:
    minimal_ptx = (
      ".version 7.8\n.target sm_80\n.address_size 64\n.visible .entry parakeet_noop() {\n  ret;\n}\n"
    ).encode("utf-8") + b"\x00"
    mod_h, funcs = native.load_ptx_module(minimal_ptx, ["parakeet_noop"])
    assert mod_h and funcs["parakeet_noop"]
    native.unload_module(mod_h)


@_SKIP_WIN32_SIM
def test_cuda_compiler_modes_isolate_specializations(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def scale(x):
    return x * 3

  x = np.arange(3, dtype=np.float32)
  seen = []
  for mode in ("ptx", "nvrtc", "nvcc", "ptx"):
    with par.options(backend="cuda", cuda_compiler=mode):
      seen.append(scale.specialize(x))
  assert seen[0] is seen[-1]
  assert len({id(spec) for spec in seen}) == 3


# ---------------------------------------------------------------------------
# Direct PTX 7.8 execution verifier and SharedTilePlan tests
# ---------------------------------------------------------------------------


def _ptx_s64(v: int) -> int:
  v &= 0xFFFFFFFFFFFFFFFF
  return v - 0x10000000000000000 if v >= 0x8000000000000000 else v


def _ptx_s32(v: int) -> int:
  v &= 0xFFFFFFFF
  return v - 0x100000000 if v >= 0x80000000 else v


def _ptx_trunc_divmod(a: int, b: int) -> tuple[int, int]:
  q = abs(a) // abs(b)
  if (a < 0) ^ (b < 0):
    q = -q
  return q, a - q * b


def _f32_to_u32(x: float) -> int:
  return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _u32_to_f32(u: int) -> float:
  return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _f32_to_bf16_u16(x: float) -> int:
  u = _f32_to_u32(x)
  if (u & 0x7FFFFFFF) > 0x7F800000:
    return ((u >> 16) | 0x0040) & 0xFFFF
  return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def _parse_ptx_entry(ptx_source: str):
  """Parse a single-entry PTX module into (params, reg_types, smem_size, labels, insts)."""
  params: list[tuple[str, str]] = []
  reg_types: dict[str, str] = {}
  shared_sizes: dict[str, int] = {}
  labels: dict[str, int] = {}
  insts: list[tuple[tuple[str, bool] | None, str, tuple[str, ...]]] = []

  lines = [ln.strip() for ln in ptx_source.splitlines()]
  i = 0
  while i < len(lines) and not lines[i].startswith(".visible .entry"):
    if lines[i].startswith(".extern "):
      m = re.match(r"^\.extern\s+\.shared\s+(?:\.align\s+\d+\s+)?\.b8\s+([a-zA-Z_][a-zA-Z0-9_]*)\[\s*\];$", lines[i])
      assert m, lines[i]
      shared_sizes[m.group(1)] = -1
    i += 1
  assert i < len(lines), "missing .visible .entry"
  while i < len(lines):
    for m in re.finditer(r"\.param\s+(\.[a-z0-9]+)\s+([a-zA-Z_][a-zA-Z0-9_]*)", lines[i]):
      params.append((m.group(1), m.group(2)))
    if ")" in lines[i]:
      i += 1
      break
    i += 1
  while i < len(lines) and lines[i] != "{":
    i += 1
  i += 1
  while i < len(lines) and lines[i] != "}":
    ln = lines[i]
    i += 1
    if not ln or ln.startswith("//"):
      continue
    if ln.startswith(".reg "):
      m = re.match(r"^\.reg\s+(\.[a-z0-9]+)\s+([^;]+);$", ln)
      assert m, ln
      for tok in m.group(2).split(","):
        reg_types[tok.strip()] = m.group(1)
    elif ln.startswith(".extern "):
      m = re.match(r"^\.extern\s+\.shared\s+(?:\.align\s+\d+\s+)?\.b8\s+([a-zA-Z_][a-zA-Z0-9_]*)\[\s*\];$", ln)
      assert m, ln
      shared_sizes[m.group(1)] = -1
    elif ln.startswith(".shared "):
      m = re.match(r"^\.shared\s+(?:\.align\s+\d+\s+)?\.b8\s+([a-zA-Z_][a-zA-Z0-9_]*)\[(\d+)\];$", ln)
      assert m, ln
      shared_sizes[m.group(1)] = int(m.group(2))
    elif ln.endswith(":"):
      labels[ln[:-1]] = len(insts)
    else:
      assert ln.endswith(";"), ln
      body = ln[:-1].strip()
      pred: tuple[str, bool] | None = None
      if body.startswith("@"):
        ptok, body = body.split(None, 1)
        if ptok.startswith("@!"):
          pred = (ptok[2:], True)
        else:
          pred = (ptok[1:], False)
      parts = body.split(None, 1)
      op = parts[0]
      args = tuple(a.strip() for a in parts[1].split(",")) if len(parts) > 1 else ()
      insts.append((pred, op, args))
  return params, reg_types, shared_sizes, labels, insts


def _execute_ptx_kernel(ptx_source: str, raw_args: list, grid: int, block: int, *, shared_mem: int = 0) -> None:
  """Execute an emitted PTX kernel across ``grid`` CTAs x ``block`` threads.

  Enforces strict byte-level bounds checking on both global buffers and static/dynamic
  shared memory, genuine ``cp.async`` commit/wait-group staging semantics, and strict
  lock-step CTA barrier verification on ``bar.sync 0``.
  """
  from collections import deque

  params, reg_types, shared_sizes, labels, insts = _parse_ptx_entry(ptx_source)
  assert len(params) == len(raw_args), (len(params), len(raw_args))

  # Map each ndarray buffer to a distinct 1 TiB virtual address region for strict OOB checks
  param_vals: dict[str, object] = {}
  buf_views: list[memoryview] = []
  for (pty, pname), val in zip(params, raw_args, strict=True):
    if isinstance(val, np.ndarray):
      buf_id = len(buf_views)
      buf_views.append(memoryview(val.view(np.uint8).ravel()))
      param_vals[pname] = (buf_id + 1) << 40
    elif pty == ".f32":
      param_vals[pname] = float(np.float32(val))
    elif pty == ".f64":
      param_vals[pname] = float(val)
    elif pty == ".u16":
      if isinstance(val, np.floating):
        param_vals[pname] = int(np.asarray(val, dtype=np.float16).view(np.uint16))
      else:
        param_vals[pname] = int(val) & 0xFFFF
    else:
      param_vals[pname] = int(val)

  shared_bases: dict[str, int] = {}
  total_smem = 0
  has_extern = False
  for sym, sz in shared_sizes.items():
    if sz < 0:
      has_extern = True
      continue
    shared_bases[sym] = total_smem
    total_smem = (total_smem + sz + 15) & ~15
  if has_extern:
    assert shared_mem > 0, "kernel uses .extern .shared but shared_mem=0 was passed"
    for sym, sz in shared_sizes.items():
      if sz < 0:
        shared_bases[sym] = total_smem
    total_smem += shared_mem

  def parse_imm(tok: str):
    if tok.startswith("0f"):
      return _u32_to_f32(int(tok[2:], 16))
    if tok.startswith("0d"):
      return struct.unpack("<d", struct.pack("<Q", int(tok[2:], 16)))[0]
    if tok.startswith("0x") or tok.startswith("0X"):
      return int(tok, 16)
    if tok.endswith("U"):
      return int(tok[:-1])
    return int(tok)

  def parse_mem(tok: str, regs: dict[str, object]) -> int:
    assert tok.startswith("[") and tok.endswith("]"), tok
    inner = tok[1:-1].strip()
    if "+" in inner:
      base_tok, off_tok = inner.split("+", 1)
      return int(regs[base_tok.strip()]) + int(off_tok.strip())
    return int(regs[inner])

  def g_read(addr: int, nbytes: int) -> bytes:
    buf_id = (addr >> 40) - 1
    off = addr & ((1 << 40) - 1)
    assert 0 <= buf_id < len(buf_views), f"invalid global address {addr:#x}"
    mv = buf_views[buf_id]
    assert 0 <= off and off + nbytes <= len(mv), (
      f"global OOB read: buf={buf_id}, off={off}, size={nbytes}, len={len(mv)}"
    )
    return mv[off : off + nbytes].tobytes()

  def g_write(addr: int, data: bytes) -> None:
    buf_id = (addr >> 40) - 1
    off = addr & ((1 << 40) - 1)
    assert 0 <= buf_id < len(buf_views), f"invalid global address {addr:#x}"
    mv = buf_views[buf_id]
    assert 0 <= off and off + len(data) <= len(mv), (
      f"global OOB write: buf={buf_id}, off={off}, size={len(data)}, len={len(mv)}"
    )
    mv[off : off + len(data)] = data

  def load_typed(raw: bytes, ty: str):
    if ty == "f32":
      return struct.unpack("<f", raw)[0]
    if ty == "f64":
      return struct.unpack("<d", raw)[0]
    if ty == "u16":
      return struct.unpack("<H", raw)[0]
    if ty == "u8":
      return raw[0]
    if ty == "s32":
      return struct.unpack("<i", raw)[0]
    if ty == "u32":
      return struct.unpack("<I", raw)[0]
    if ty == "s64":
      return struct.unpack("<q", raw)[0]
    if ty == "u64":
      return struct.unpack("<Q", raw)[0]
    raise AssertionError(f"unsupported load type {ty}")

  def store_typed(val, ty: str) -> bytes:
    if ty == "f32":
      return struct.pack("<f", float(val))
    if ty == "f64":
      return struct.pack("<d", float(val))
    if ty == "u16":
      return struct.pack("<H", int(val) & 0xFFFF)
    if ty == "u8":
      return bytes([int(val) & 0xFF])
    if ty == "s32":
      return struct.pack("<i", _ptx_s32(int(val)))
    if ty == "u32":
      return struct.pack("<I", int(val) & 0xFFFFFFFF)
    if ty == "s64":
      return struct.pack("<q", _ptx_s64(int(val)))
    if ty == "u64":
      return struct.pack("<Q", int(val) & 0xFFFFFFFFFFFFFFFF)
    raise AssertionError(f"unsupported store type {ty}")

  ty_size = {"u8": 1, "u16": 2, "s32": 4, "u32": 4, "f32": 4, "s64": 8, "u64": 8, "f64": 8}

  for cta in range(grid):
    smem = bytearray(total_smem)
    pcs = [0] * block
    states: list[dict[str, object]] = [
      {"%ctaid.x": cta, "%nctaid.x": grid, "%ntid.x": block, "%tid.x": tid} for tid in range(block)
    ]
    pending_async: list[list[tuple[int, bytes]]] = [[] for _ in range(block)]
    committed_async: list[deque[list[tuple[int, bytes]]]] = [deque() for _ in range(block)]

    while True:
      stopped_at_bar = 0
      finished = 0
      for tid in range(block):
        pc = pcs[tid]
        regs = states[tid]
        while True:
          pred, op, args = insts[pc]
          pc += 1
          if pred is not None:
            pname, negated = pred
            cond = bool(regs[pname])
            if negated:
              cond = not cond
            if not cond:
              continue

          if op == "ret":
            finished += 1
            pcs[tid] = pc
            break
          if op == "bar.sync":
            stopped_at_bar += 1
            pcs[tid] = pc
            break
          if op == "bra":
            pc = labels[args[0]]
            continue

          def val(tok: str):
            return regs[tok] if tok.startswith("%") else parse_imm(tok)

          if op.startswith("ld.param."):
            pname = args[1][1:-1].strip()
            regs[args[0]] = param_vals[pname]
          elif op.startswith("mov."):
            mty = op.split(".")[1]
            dst, src = args[0], args[1]
            if src in shared_bases:
              regs[dst] = shared_bases[src]
            elif mty == "b32":
              sv = val(src)
              if reg_types.get(dst) == ".f32" and not isinstance(sv, float):
                regs[dst] = _u32_to_f32(int(sv))
              elif reg_types.get(dst) != ".f32" and isinstance(sv, float):
                regs[dst] = _f32_to_u32(sv)
              else:
                regs[dst] = sv
            else:
              regs[dst] = val(src)
          elif op.startswith("ld.global."):
            ty = op.split(".")[-1]
            addr = parse_mem(args[1], regs)
            regs[args[0]] = load_typed(g_read(addr, ty_size[ty]), ty)
          elif op.startswith("st.global."):
            ty = op.split(".")[2]
            addr = parse_mem(args[0], regs)
            g_write(addr, store_typed(val(args[1]), ty))
          elif op.startswith("ld.shared."):
            ty = op.split(".")[2]
            addr = parse_mem(args[1], regs)
            nb = ty_size[ty]
            assert 0 <= addr and addr + nb <= len(smem), f"shared OOB read: {addr}+{nb} > {len(smem)}"
            regs[args[0]] = load_typed(bytes(smem[addr : addr + nb]), ty)
          elif op.startswith("st.shared."):
            ty = op.split(".")[2]
            addr = parse_mem(args[0], regs)
            data = store_typed(val(args[1]), ty)
            assert 0 <= addr and addr + len(data) <= len(smem), f"shared OOB write: {addr}+{len(data)} > {len(smem)}"
            smem[addr : addr + len(data)] = data
          elif op in ("cp.async.cg.shared.global", "cp.async.ca.shared.global"):
            sh_addr = parse_mem(args[0], regs)
            g_addr = parse_mem(args[1], regs)
            nbytes = int(val(args[2]))
            if ".cg." in op:
              assert nbytes == 16, f"cp.async.cg requires 16 bytes, got {nbytes}"
              assert sh_addr % 16 == 0, f"unaligned cp.async.cg shared addr {sh_addr}"
              assert (g_addr & 15) == 0, f"unaligned cp.async.cg global addr {g_addr:#x}"
            else:
              assert nbytes in (4, 8, 16), f"cp.async.ca invalid size {nbytes}"
              assert sh_addr % nbytes == 0, f"unaligned cp.async.ca shared addr {sh_addr}"
              assert (g_addr % nbytes) == 0, f"unaligned cp.async.ca global addr {g_addr:#x}"
            assert 0 <= sh_addr and sh_addr + nbytes <= len(smem), (
              f"cp.async shared OOB: {sh_addr}+{nbytes} > {len(smem)}"
            )
            pending_async[tid].append((sh_addr, g_read(g_addr, nbytes)))
          elif op == "cp.async.commit_group":
            committed_async[tid].append(pending_async[tid])
            pending_async[tid] = []
          elif op == "cp.async.wait_group":
            keep = int(val(args[0]))
            while len(committed_async[tid]) > keep:
              grp = committed_async[tid].popleft()
              for sh_a, raw_b in grp:
                smem[sh_a : sh_a + len(raw_b)] = raw_b
          elif op == "cvta.to.shared.u64":
            regs[args[0]] = int(val(args[1])) & 0xFFFFFFFFFFFFFFFF
          elif op == "fma.rn.f32":
            a, b, c = float(val(args[1])), float(val(args[2])), float(val(args[3]))
            regs[args[0]] = float(np.float32(np.float64(a) * np.float64(b) + np.float64(c)))
          elif op == "fma.rn.f64":
            regs[args[0]] = float(val(args[1])) * float(val(args[2])) + float(val(args[3]))
          elif op.startswith("add."):
            ty = op.split(".")[1]
            a, b = val(args[1]), val(args[2])
            if ty == "f32":
              regs[args[0]] = float(np.float32(np.float32(a) + np.float32(b)))
            elif ty == "f64":
              regs[args[0]] = float(a) + float(b)
            elif ty == "s64":
              regs[args[0]] = _ptx_s64(int(a) + int(b))
            elif ty == "u64":
              regs[args[0]] = (int(a) + int(b)) & 0xFFFFFFFFFFFFFFFF
            elif ty == "s32":
              regs[args[0]] = _ptx_s32(int(a) + int(b))
            elif ty == "u32":
              regs[args[0]] = (int(a) + int(b)) & 0xFFFFFFFF
            else:
              raise AssertionError(op)
          elif op.startswith("sub."):
            ty = op.split(".")[1]
            a, b = val(args[1]), val(args[2])
            if ty == "f32":
              regs[args[0]] = float(np.float32(np.float32(a) - np.float32(b)))
            elif ty == "f64":
              regs[args[0]] = float(a) - float(b)
            elif ty == "s64":
              regs[args[0]] = _ptx_s64(int(a) - int(b))
            elif ty == "s32":
              regs[args[0]] = _ptx_s32(int(a) - int(b))
            else:
              raise AssertionError(op)
          elif op == "mul.f32":
            regs[args[0]] = float(np.float32(np.float32(val(args[1])) * np.float32(val(args[2]))))
          elif op == "mul.f64":
            regs[args[0]] = float(val(args[1])) * float(val(args[2]))
          elif op == "mul.lo.s64":
            regs[args[0]] = _ptx_s64(int(val(args[1])) * int(val(args[2])))
          elif op == "mul.lo.s32":
            regs[args[0]] = _ptx_s32(int(val(args[1])) * int(val(args[2])))
          elif op == "div.s64":
            q, _ = _ptx_trunc_divmod(_ptx_s64(int(val(args[1]))), _ptx_s64(int(val(args[2]))))
            regs[args[0]] = _ptx_s64(q)
          elif op == "rem.s64":
            _, r = _ptx_trunc_divmod(_ptx_s64(int(val(args[1]))), _ptx_s64(int(val(args[2]))))
            regs[args[0]] = _ptx_s64(r)
          elif op == "div.u32":
            regs[args[0]] = ((int(val(args[1])) & 0xFFFFFFFF) // (int(val(args[2])) & 0xFFFFFFFF)) & 0xFFFFFFFF
          elif op == "rem.u32":
            regs[args[0]] = ((int(val(args[1])) & 0xFFFFFFFF) % (int(val(args[2])) & 0xFFFFFFFF)) & 0xFFFFFFFF
          elif op == "bfind.u32":
            v32 = int(val(args[1])) & 0xFFFFFFFF
            regs[args[0]] = (v32.bit_length() - 1) if v32 else 0xFFFFFFFF
          elif op == "or.b64":
            regs[args[0]] = (int(val(args[1])) | int(val(args[2]))) & 0xFFFFFFFFFFFFFFFF
          elif op == "sub.u32":
            regs[args[0]] = (int(val(args[1])) - int(val(args[2]))) & 0xFFFFFFFF
          elif op == "tanh.approx.f32":
            regs[args[0]] = float(np.tanh(np.float32(val(args[1]))))
          elif op == "cvt.u32.u64":
            regs[args[0]] = int(val(args[1])) & 0xFFFFFFFF
          elif op == "div.rn.f32":
            with np.errstate(all="ignore"):
              regs[args[0]] = float(np.float32(np.float32(val(args[1])) / np.float32(val(args[2]))))
          elif op == "div.rn.f64":
            regs[args[0]] = float(val(args[1])) / float(val(args[2]))
          elif op == "sqrt.rn.f32":
            regs[args[0]] = float(np.sqrt(np.float32(val(args[1]))))
          elif op == "ex2.approx.ftz.f32":
            with np.errstate(all="ignore"):
              regs[args[0]] = float(np.exp2(np.float32(val(args[1]))))
          elif op == "neg.f32":
            regs[args[0]] = float(-np.float32(val(args[1])))
          elif op == "abs.f32":
            regs[args[0]] = float(np.abs(np.float32(val(args[1]))))
          elif op == "min.s64":
            regs[args[0]] = min(_ptx_s64(int(val(args[1]))), _ptx_s64(int(val(args[2]))))
          elif op == "max.s64":
            regs[args[0]] = max(_ptx_s64(int(val(args[1]))), _ptx_s64(int(val(args[2]))))
          elif op == "shl.b64":
            regs[args[0]] = (int(val(args[1])) << int(val(args[2]))) & 0xFFFFFFFFFFFFFFFF
          elif op == "shl.b32":
            regs[args[0]] = (int(val(args[1])) << int(val(args[2]))) & 0xFFFFFFFF
          elif op == "shr.s64":
            regs[args[0]] = _ptx_s64(int(val(args[1]))) >> int(val(args[2]))
          elif op == "shr.u64":
            regs[args[0]] = (int(val(args[1])) & 0xFFFFFFFFFFFFFFFF) >> int(val(args[2]))
          elif op == "shr.u32":
            regs[args[0]] = (int(val(args[1])) & 0xFFFFFFFF) >> int(val(args[2]))
          elif op == "and.b64":
            regs[args[0]] = (int(val(args[1])) & int(val(args[2]))) & 0xFFFFFFFFFFFFFFFF
          elif op == "xor.b64":
            regs[args[0]] = (int(val(args[1])) ^ int(val(args[2]))) & 0xFFFFFFFFFFFFFFFF
          elif op == "and.b32":
            regs[args[0]] = (int(val(args[1])) & int(val(args[2]))) & 0xFFFFFFFF
          elif op == "xor.b32":
            regs[args[0]] = (int(val(args[1])) ^ int(val(args[2]))) & 0xFFFFFFFF
          elif op == "or.b32":
            regs[args[0]] = (int(val(args[1])) | int(val(args[2]))) & 0xFFFFFFFF
          elif op == "and.pred":
            regs[args[0]] = bool(val(args[1])) and bool(val(args[2]))
          elif op == "or.pred":
            regs[args[0]] = bool(val(args[1])) or bool(val(args[2]))
          elif op == "not.pred":
            regs[args[0]] = not bool(val(args[1]))
          elif op.startswith("setp."):
            _, cmp_op, ty = op.split(".")
            a, b = val(args[1]), val(args[2])
            if ty in ("f32", "f64"):
              fa, fb = float(a), float(b)
              nan = np.isnan(fa) or np.isnan(fb)
              if cmp_op == "eq":
                res = (not nan) and fa == fb
              elif cmp_op == "ne":
                res = (not nan) and fa != fb
              elif cmp_op == "neu":
                res = nan or fa != fb
              elif cmp_op == "lt":
                res = (not nan) and fa < fb
              elif cmp_op == "ltu":
                res = nan or fa < fb
              elif cmp_op == "le":
                res = (not nan) and fa <= fb
              elif cmp_op == "gt":
                res = (not nan) and fa > fb
              elif cmp_op == "ge":
                res = (not nan) and fa >= fb
              else:
                raise AssertionError(op)
            else:
              ia = (
                _ptx_s64(int(a)) if ty == "s64" else (_ptx_s32(int(a)) if ty == "s32" else int(a) & 0xFFFFFFFFFFFFFFFF)
              )
              ib = (
                _ptx_s64(int(b)) if ty == "s64" else (_ptx_s32(int(b)) if ty == "s32" else int(b) & 0xFFFFFFFFFFFFFFFF)
              )
              res = {
                "eq": ia == ib,
                "ne": ia != ib,
                "lt": ia < ib,
                "le": ia <= ib,
                "gt": ia > ib,
                "ge": ia >= ib,
              }[cmp_op]
            regs[args[0]] = res
          elif op.startswith("selp."):
            regs[args[0]] = val(args[1]) if bool(val(args[3])) else val(args[2])
          elif op == "cvt.u64.u32":
            regs[args[0]] = int(val(args[1])) & 0xFFFFFFFF
          elif op == "cvt.s64.s32":
            regs[args[0]] = _ptx_s32(int(val(args[1])))
          elif op == "cvt.u32.u16":
            regs[args[0]] = int(val(args[1])) & 0xFFFF
          elif op == "cvt.u16.u32":
            regs[args[0]] = int(val(args[1])) & 0xFFFF
          elif op == "cvt.f32.f16":
            regs[args[0]] = float(np.uint16(int(val(args[1])) & 0xFFFF).view(np.float16).astype(np.float32))
          elif op == "cvt.rn.f16.f32":
            with np.errstate(all="ignore"):
              regs[args[0]] = int(np.float32(val(args[1])).astype(np.float16).view(np.uint16))
          elif op == "cvt.rn.bf16.f32":
            regs[args[0]] = _f32_to_bf16_u16(float(val(args[1])))
          elif op == "cvt.rni.f32.f32":
            regs[args[0]] = float(np.rint(np.float32(val(args[1]))))
          elif op == "cvt.rn.f32.s32":
            regs[args[0]] = float(np.float32(_ptx_s32(int(val(args[1])))))
          elif op == "cvt.f64.f32":
            regs[args[0]] = float(np.float32(val(args[1])))
          elif op == "cvt.rn.f32.f64":
            regs[args[0]] = float(np.float32(val(args[1])))
          else:
            raise AssertionError(f"PTX VM unsupported instruction: {op} {args}")

      if finished == block:
        break
      assert stopped_at_bar == block, f"CTA barrier divergence: bar={stopped_at_bar}, ret={finished}, block={block}"


def _assert_ptx_param_abi(ptx_source: str, plan) -> None:
  """Verify the emitted PTX .param signature matches cuda.py launch descriptor ABI."""
  from parakeet.backends.ptx import _PTX_PARAM_TYPE

  params, _, _, _, _ = _parse_ptx_entry(ptx_source)
  expected_types = [
    ".s64",
    ".s64",
    *[_PTX_PARAM_TYPE[v.type.name] for v in plan.scalars],
    ".u64",
    ".u64",
    *[".u64" for _ in plan.bufs],
  ]
  assert [pty for pty, _ in params] == expected_types


@_SKIP_NON_POSIX
def test_ptx_shared_tile_gemm_variants_and_execution(monkeypatch):
  """Verify Direct PTX emission, static validation, ABI layout, and exact PTX VM execution
  across 2D, transposed, fused-epilogue, batched 3D, float16, and non-multiple-of-tile GEMMs."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice, SimulatorDriver

  orig_compile = SimulatorDriver.compile
  orig_launch = SimulatorDriver.launch
  executed_ptx: list[str] = []

  def ptx_intercept_compile(self, plan, source=None):
    if plan.loop.shared_tile is not None and emit_ptx_kernel(plan) is not None:
      return object()
    return orig_compile(self, plan, source=source)

  def ptx_intercept_launch(self, kernel, plan, n, args, *, block_threads=None, shared_mem=0):
    if plan.loop.shared_tile is not None:
      ptx = emit_ptx_kernel(plan)
      assert ptx is not None, "expected direct PTX for SIMT SharedTilePlan"
      verify_ptx(ptx)
      _assert_ptx_param_abi(ptx, plan)
      assert (
        ".shared .align 16 .b8 parakeet_smem[" in ptx or ".extern .shared .align 16 .b8 parakeet_dyn_smem[];" in ptx
      )
      assert "st.shared." in ptx or "cp.async." in ptx
      assert "ld.shared." in ptx
      assert "bar.sync 0;" in ptx
      assert "fma.rn.f32" in ptx or "fma.rn.f64" in ptx
      tiled_meta = plan.extra["tiled"]
      thr = int(block_threads if block_threads is not None else tiled_meta["threads"])
      dyn_smem = int(shared_mem if shared_mem > 0 else tiled_meta.get("dynamic_smem_bytes", 0))
      _execute_ptx_kernel(ptx, args, grid=int(n), block=thr, shared_mem=dyn_smem)
      executed_ptx.append(ptx)
      return
    return orig_launch(self, kernel, plan, n, args, block_threads=block_threads, shared_mem=shared_mem)

  monkeypatch.setattr(SimulatorDriver, "compile", ptx_intercept_compile)
  monkeypatch.setattr(SimulatorDriver, "launch", ptx_intercept_launch)
  CudaDevice._instance = None
  par.api._backends.pop("cuda", None)
  try:

    @par.jit
    def gemm_2d(a, b):
      return a @ b

    @par.jit
    def gemm_nt(a, b):
      return a @ b.T

    @par.jit
    def gemm_tn(a, b):
      return a.T @ b

    @par.jit
    def gemm_bias_relu(a, b, bias):
      return np.maximum(a @ b + bias, np.float32(0.0))

    @par.jit
    def gemm_tanh(a, b):
      return np.tanh(a @ b)

    @par.jit
    def gemm_bias_gelu(a, b, bias):
      return par.nn.gelu(a @ b + bias)

    @par.jit
    def gemm_f16_bias(a, b, bias):
      return a @ b + bias

    rng = np.random.default_rng(42)

    cases = [
      # Standard 2D float32 (tile-multiple, multi-CTA + multi-K non-multiple-of-tile, small tail, and K=0)
      (
        gemm_2d,
        (
          rng.standard_normal((64, 32)).astype(np.float32) * 0.2,
          rng.standard_normal((32, 64)).astype(np.float32) * 0.2,
        ),
        1e-5,
        1e-5,
      ),
      (
        gemm_2d,
        (
          rng.standard_normal((67, 35)).astype(np.float32) * 0.2,
          rng.standard_normal((35, 65)).astype(np.float32) * 0.2,
        ),
        1e-5,
        1e-5,
      ),
      (
        gemm_2d,
        (
          rng.standard_normal((19, 13)).astype(np.float32) * 0.2,
          rng.standard_normal((13, 23)).astype(np.float32) * 0.2,
        ),
        1e-5,
        1e-5,
      ),
      (gemm_2d, (np.zeros((17, 0), dtype=np.float32), np.zeros((0, 19), dtype=np.float32)), 1e-5, 1e-5),
      # Transposed operands (A @ B.T, A.T @ B) with non-multiple-of-tile shapes
      (
        gemm_nt,
        (
          rng.standard_normal((23, 19)).astype(np.float32) * 0.2,
          rng.standard_normal((21, 19)).astype(np.float32) * 0.2,
        ),
        1e-5,
        1e-5,
      ),
      (
        gemm_tn,
        (
          rng.standard_normal((19, 23)).astype(np.float32) * 0.2,
          rng.standard_normal((19, 21)).astype(np.float32) * 0.2,
        ),
        1e-5,
        1e-5,
      ),
      # Fused epilogues: bias + ReLU, tanh, bias + GELU
      (
        gemm_bias_relu,
        (
          rng.standard_normal((23, 19)).astype(np.float32) * 0.2,
          rng.standard_normal((19, 25)).astype(np.float32) * 0.2,
          rng.standard_normal(25).astype(np.float32) * 0.1,
        ),
        1e-5,
        1e-5,
      ),
      (
        gemm_tanh,
        (
          rng.standard_normal((19, 17)).astype(np.float32) * 0.2,
          rng.standard_normal((17, 21)).astype(np.float32) * 0.2,
        ),
        1e-5,
        1e-5,
      ),
      (
        gemm_bias_gelu,
        (
          rng.standard_normal((17, 15)).astype(np.float32) * 0.2,
          rng.standard_normal((15, 19)).astype(np.float32) * 0.2,
          rng.standard_normal(19).astype(np.float32) * 0.1,
        ),
        1e-4,
        1e-4,
      ),
      # Batched 3D GEMM with non-multiple-of-tile dimensions
      (
        gemm_2d,
        (
          rng.standard_normal((3, 19, 17)).astype(np.float32) * 0.2,
          rng.standard_normal((3, 17, 21)).astype(np.float32) * 0.2,
        ),
        1e-5,
        1e-5,
      ),
      # float16 storage with float32 accumulation (pure & fused bias)
      (
        gemm_2d,
        (
          rng.standard_normal((21, 35)).astype(np.float16) * np.float16(0.2),
          rng.standard_normal((35, 19)).astype(np.float16) * np.float16(0.2),
        ),
        5e-3,
        5e-3,
      ),
      (
        gemm_f16_bias,
        (
          rng.standard_normal((19, 17)).astype(np.float16) * np.float16(0.2),
          rng.standard_normal((17, 23)).astype(np.float16) * np.float16(0.2),
          rng.standard_normal(23).astype(np.float16) * np.float16(0.1),
        ),
        5e-3,
        5e-3,
      ),
      # float64 GEMM (fma.rn.f64)
      (
        gemm_2d,
        (
          rng.standard_normal((19, 17)).astype(np.float64) * 0.2,
          rng.standard_normal((17, 21)).astype(np.float64) * 0.2,
        ),
        1e-12,
        1e-12,
      ),
    ]

    with par.options(
      backend="cuda", device_threshold=1, device_fallback="error", verify=False, tensor_cores=False, disk_cache=False
    ):
      from dataclasses import replace

      dev = CudaDevice.get()
      sm80_prof = dev.profile
      pre_ampere_prof = replace(sm80_prof, compute_capability=(7, 5), matrix_unit=None)
      for fn, args, rtol, atol in cases:
        is_f16 = any(a.dtype == np.float16 for a in args)
        # On sm_80+, float16 contractions use native mma.sync.m16n8k16 Tensor Cores (NVRTC);
        # simulate pre-Ampere (sm_75, no matrix unit) to verify direct SIMT PTX float16 execution.
        dev.profile = pre_ampere_prof if is_f16 else sm80_prof
        before = len(executed_ptx)
        got = fn(*args)
        assert len(executed_ptx) == before + 1, f"expected PTX SharedTilePlan execution for {fn.fn.__name__}"
        if is_f16:
          ref_args = tuple(a.astype(np.float32) for a in args)
          ref = fn.fn(*ref_args).astype(np.float16)
          np.testing.assert_allclose(got.astype(np.float32), ref.astype(np.float32), rtol=rtol, atol=atol)
        else:
          ref = fn.fn(*args)
          np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol)
      dev.profile = sm80_prof
  finally:
    CudaDevice._instance = None
    par.api._backends.pop("cuda", None)


def test_ptx_shared_tile_bfloat16_sm80_and_sm75():
  """Verify bfloat16 SharedTilePlan emission and numerical execution on both sm_80 and sm_75."""
  from parakeet.backends.device import KernelPlan
  from parakeet.ndtypes import BFloat16, BufType, Float32, Int64
  from parakeet.syntax import ir

  m_v, n_v, k_v = ir.Var("M", Int64), ir.Var("N", Int64), ir.Var("K", Int64)
  i_v, j_v, kk_v = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("k", Int64)
  ri_v, rk_v = ir.Var("ri", Int64), ir.Var("rk", Int64)
  cj_v, ck_v = ir.Var("cj", Int64), ir.Var("ck", Int64)
  a_buf = ir.Var("a", BufType(BFloat16))
  b_buf = ir.Var("b", BufType(BFloat16))
  c_buf = ir.Var("c", BufType(BFloat16))
  sh_a = ir.Var("sh_a", BufType(Float32))
  sh_b = ir.Var("sh_b", BufType(Float32))
  sv_a, sv_b = ir.Var("sv_a", Float32), ir.Var("sv_b", Float32)
  acc_a, acc_b, res_v = ir.Var("acc_a", Float32), ir.Var("acc_b", Float32), ir.Var("res", Float32)
  prod_v = ir.Var("prod", Float32)

  a_idx = ir.Prim("add", (ir.Prim("mul", (ri_v, k_v), Int64), rk_v), Int64)
  b_idx = ir.Prim("add", (ir.Prim("mul", (ck_v, n_v), Int64), cj_v), Int64)
  c_idx = ir.Prim("add", (ir.Prim("mul", (i_v, n_v), Int64), j_v), Int64)

  st_a = ir.TileStage(
    buf=sh_a,
    shape=(m_v, k_v),
    index=(ri_v, rk_v),
    body=[],
    value=ir.Cast(ir.Load(a_buf, a_idx), Float32),
    scope=ir.Scope("sa"),
  )
  st_b = ir.TileStage(
    buf=sh_b,
    shape=(n_v, k_v),
    index=(cj_v, ck_v),
    body=[],
    value=ir.Cast(ir.Load(b_buf, b_idx), Float32),
    scope=ir.Scope("sb"),
  )
  fold = ir.Fold(
    result=res_v,
    value=prod_v,
    a=acc_a,
    b=acc_b,
    combine=[],
    combined=ir.Prim("add", (acc_a, acc_b), Float32),
    init=ir.Const(0.0, Float32),
    op="add",
  )
  par_scope = ir.Scope("par")
  red = ir.IndexReduce(shape=(k_v,), index=(kk_v,), body=[], folds=[fold], scope=ir.Scope("red"), home=par_scope)
  stplan = ir.SharedTilePlan(
    shape=(m_v, n_v),
    index=(i_v, j_v),
    before=[],
    reduce=red,
    after=[ir.Store(c_buf, c_idx, ir.Cast(res_v, BFloat16))],
    stages=[st_a, st_b],
    stage_sides=("row", "col"),
    stage_vars=(sv_a, sv_b),
    mixed_body=[ir.Assign(prod_v, ir.Prim("mul", (sv_a, sv_b), Float32))],
    mixed_folds=[fold],
  )
  loop = ir.ParLoop(
    total=ir.Prim("mul", (m_v, n_v), Int64),
    nchunks=ir.Const(1, Int64),
    chunk=ir.Var("c", Int64),
    start=ir.Var("s", Int64),
    stop=ir.Var("e", Int64),
    body=[],
    scope=par_scope,
    shared_tile=stplan,
  )
  plan = KernelPlan(
    loop=loop,
    scalars=[m_v, n_v, k_v],
    bufs=[a_buf, b_buf, c_buf],
    written={c_buf.uid},
    errors=[],
    source="",
    extra={
      "tiled": {"bm": 64, "bn": 64, "bk": 16, "tm": 4, "tn": 4, "threads": 256, "shape": [("v", "M"), ("v", "N")]}
    },
  )

  rng = np.random.default_rng(99)
  m_dim, n_dim, k_dim = 19, 17, 23
  a_f32 = (rng.standard_normal((m_dim, k_dim)) * 0.25).astype(np.float32)
  b_f32 = (rng.standard_normal((k_dim, n_dim)) * 0.25).astype(np.float32)
  a_u16 = np.array([[_f32_to_bf16_u16(float(x)) for x in row] for row in a_f32], dtype=np.uint16)
  b_u16 = np.array([[_f32_to_bf16_u16(float(x)) for x in row] for row in b_f32], dtype=np.uint16)
  a_bf_f32 = (a_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
  b_bf_f32 = (b_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
  ref_f32 = a_bf_f32 @ b_bf_f32
  ref_u16 = np.array([[_f32_to_bf16_u16(float(x)) for x in row] for row in ref_f32], dtype=np.uint16)

  for arch, expect_bf16_cvt in (("sm_80", True), ("sm_75", False)):
    ptx = emit_ptx_kernel(plan, arch=arch)
    assert ptx is not None
    verify_ptx(ptx)
    _assert_ptx_param_abi(ptx, plan)
    assert ".shared .align 16 .b8 parakeet_smem[" in ptx
    assert "bar.sync 0;" in ptx
    assert "fma.rn.f32" in ptx
    assert "ld.global.u16" in ptx
    assert "st.global.u16" in ptx
    assert ("cvt.rn.bf16.f32" in ptx) is expect_bf16_cvt

    c_u16 = np.zeros((m_dim, n_dim), dtype=np.uint16)
    flag = np.zeros(1, dtype=np.int32)
    info = np.zeros(4, dtype=np.int64)
    _execute_ptx_kernel(
      ptx, [m_dim * n_dim, 1, m_dim, n_dim, k_dim, flag, info, a_u16, b_u16, c_u16], grid=1, block=256
    )
    got_f32 = (c_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    ref_out_f32 = (ref_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    np.testing.assert_allclose(got_f32, ref_out_f32, rtol=1e-2, atol=1e-2)


@_SKIP_NON_POSIX
def test_ptx_shared_tile_clean_fallbacks(monkeypatch):
  """Verify SharedTilePlan cleanly declines (returns None) for unsupported schedules/limits."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from dataclasses import replace

  from parakeet.backends.cuda import CudaDevice
  from parakeet.syntax import ir

  CudaDevice._instance = None
  try:

    @par.jit
    def mm_plain(a, b):
      return a @ b

    @par.jit
    def mm_sin_epilogue(a, b):
      return np.sin(a @ b)

    a = np.ones((64, 64), dtype=np.float32)
    # 1. Baseline SIMT plan emits PTX
    plans = _cuda_plans(mm_plain, a, a, tensor_cores=False)
    tiled_plan = next(p for p in plans if p.loop.shared_tile is not None)
    assert emit_ptx_kernel(tiled_plan) is not None

    # 2. WMMA / matrix_unit plan declines
    wmma_plans = _cuda_plans(mm_plain, a, a, tensor_cores=True)
    wmma_plan = next(p for p in wmma_plans if p.extra.get("tiled", {}).get("matrix_unit") == "wmma")
    assert emit_ptx_kernel(wmma_plan) is None

    # 3. row_fold declines
    dummy_rf = ir.TileRowFold(
      scores=ir.Var("sc", tiled_plan.bufs[0].type),
      origin=(ir.Var("r0", ir.Const(0, tiled_plan.scalars[0].type).type), ir.Var("c0", tiled_plan.scalars[0].type)),
      width=ir.Var("w", tiled_plan.scalars[0].type),
      rows=ir.IndexMap(shape=(), index=(), body=[], scope=ir.Scope("rf")),
      tile_config=(64, 64, 16, 4, 4),
    )
    rf_plan = replace(
      tiled_plan, loop=replace(tiled_plan.loop, shared_tile=replace(tiled_plan.loop.shared_tile, row_fold=dummy_rf))
    )
    assert emit_ptx_kernel(rf_plan) is None

    # 4. pre_checks declines
    dummy_chk = ir.Check(
      cond=ir.Const(True, tiled_plan.scalars[0].type),
      err=ir.ErrorInfo("ValueError", "bad"),
      args=(),
    )
    pc_plan = replace(
      tiled_plan,
      loop=replace(tiled_plan.loop, shared_tile=replace(tiled_plan.loop.shared_tile, pre_checks=[dummy_chk])),
    )
    assert emit_ptx_kernel(pc_plan) is None

    # 5. split_k declines
    sk_extra = dict(tiled_plan.extra)
    sk_extra["tiled"] = {**tiled_plan.extra["tiled"], "split_k": {"k_dim": ("c", 64), "out_buf_idx": 2}}
    assert emit_ptx_kernel(replace(tiled_plan, extra=sk_extra)) is None

    # 6. Shared memory > 48 KiB static limit declines
    big_extra = dict(tiled_plan.extra)
    big_extra["tiled"] = {**tiled_plan.extra["tiled"], "bm": 128, "bn": 128, "bk": 64, "tm": 8, "tn": 8}
    assert emit_ptx_kernel(replace(tiled_plan, extra=big_extra)) is None

    # 7. Unsupported op in epilogue (sin) declines
    sin_plans = _cuda_plans(mm_sin_epilogue, a, a, tensor_cores=False)
    sin_tiled = [p for p in sin_plans if p.loop.shared_tile is not None]
    assert sin_tiled and all(emit_ptx_kernel(p) is None for p in sin_tiled)
  finally:
    CudaDevice._instance = None


@_SKIP_NON_POSIX
def test_warp_reduce_stage0_before_defines_k_dim(monkeypatch):
  """Stage-0 prelude must emit before parakeet_K so loop-lifted k_dim vars are in scope (CUDA C++ & PTX)."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from benchmarks.scientific_suite import nbody_par
  from parakeet.backends.cuda import CudaDevice

  rng = np.random.default_rng(7)
  pos = rng.normal(size=(64, 3)).astype(np.float64)
  mass = rng.uniform(0.5, 2.0, size=(64,)).astype(np.float64)
  CudaDevice._instance = None
  par.api._backends.pop("cuda", None)
  try:
    with par.options(device_threshold=1, device_fallback="error"):
      fn_cu = par.jit(nbody_par, backend="cuda")
      fn_c = par.jit(nbody_par, backend="c")
      out_cu = np.asarray(fn_cu(pos, mass, 1e-4))
      out_c = np.asarray(fn_c(pos, mass, 1e-4))
      np.testing.assert_allclose(out_cu, out_c, rtol=1e-5, atol=1e-5)
      spec = fn_cu.specialize(pos, mass, 1e-4)
      plans = [k.device for k in spec.module.kernels if k.device is not None]
      warp_plans = [p for p in plans if p.loop.warp_reduce is not None]
      assert warp_plans
      for p in warp_plans:
        ptx = emit_ptx_kernel(p)
        assert ptx is not None
        verify_ptx(ptx)
  finally:
    CudaDevice._instance = None
    par.api._backends.pop("cuda", None)
