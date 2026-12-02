"""CPU-only tests for the direct PTX 7.8 emitter, PtxTidy, and PtxCheck verifier."""

from __future__ import annotations

import sys

import numpy as np
import pytest

_SKIP_WIN32_SIM = pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX C++")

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
    mm_plans = _cuda_plans(matmul_f32, a, a)
    assert mm_plans and any(p.loop.shared_tile is not None for p in mm_plans)
    assert all(emit_ptx_kernel(p) is None for p in mm_plans if p.loop.shared_tile is not None)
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
      assert "ld.global.u16" in ptx
      assert "st.global.u16" in ptx
      assert "cvt.f32.f16" in ptx
      assert "cvt.rn.f16.f32" in ptx

    p_widen = _cuda_plans(cast_f16_to_f32, a16)
    assert p_widen
    ptx_w = emit_ptx_kernel(p_widen[0])
    assert ptx_w is not None
    verify_ptx(ptx_w)
    assert "ld.global.u16" in ptx_w and "cvt.f32.f16" in ptx_w and "st.global.f32" in ptx_w

    p_narrow = _cuda_plans(cast_f32_to_f16, a32)
    assert p_narrow
    ptx_n = emit_ptx_kernel(p_narrow[0])
    assert ptx_n is not None
    verify_ptx(ptx_n)
    assert "ld.global.f32" in ptx_n and "cvt.rn.f16.f32" in ptx_n and "st.global.u16" in ptx_n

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
      assert any("ld.global.u16" in t and "cvt.f32.f16" in t for t in emitted)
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
    name="pk_test",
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

    plans = _cuda_plans(compiled_vg, model, tok, tgt, cas, tensor_cores=True)
    unique_by_canon = {}
    for p in plans:
      unique_by_canon.setdefault(_canonicalize_cuda_kernel(p.source), p)

    bodies = []
    for idx, p in enumerate(unique_by_canon.values()):
      body = emit_ptx_entry_body(p, entry_name=f"pk_ptx_{idx}")
      if body is not None:
        bodies.append(body)

    assert len(bodies) >= 0.50 * len(unique_by_canon), (len(bodies), len(unique_by_canon))
    bundled = bundle_ptx_module(bodies, arch="sm_80")
    verify_ptx(bundled)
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
  def ptx_suite(x, y, bins, a, b, h):
    # Element-wise + sqrt + exp/log/tanh/softmax + float16 + warp LayerNorm + row max + atomic scatter + integer div/mod
    mu = np.mean(x, axis=1, keepdims=True)
    var = np.mean((x - mu) ** np.float32(2.0), axis=1, keepdims=True)
    ln = (x - mu) / np.sqrt(var + np.float32(1e-5))
    sm = par.nn.softmax(x, axis=1)
    act = np.exp(y) + np.log(np.abs(y) + np.float32(0.5)) + np.tanh(y)
    h_out = np.tanh(h + np.float16(0.5))
    rmax = np.max(x, axis=1)
    hist = par.scatter_add(64, bins, y)
    q = (a // b) + (a % b) + ((a & b) ^ (a | np.int64(5)))
    return ln, rmax, hist, q, sm, act, h_out

  rng = np.random.default_rng(7)
  x = rng.standard_normal((128, 128)).astype(np.float32)
  y = rng.standard_normal(4096).astype(np.float32)
  bins = rng.integers(0, 64, size=4096, dtype=np.int64)
  a = rng.integers(-500, 500, size=4096, dtype=np.int64)
  b = rng.integers(1, 37, size=4096, dtype=np.int64) * rng.choice(np.array([-1, 1], dtype=np.int64), size=4096)
  h = rng.standard_normal(4096).astype(np.float16)

  # Run with direct PTX enabled
  _reset_cuda_backend()
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=False, cuda_compiler="ptx"):
    out_ptx = ptx_suite(x, y, bins, a, b, h)
    dev_ptx = CudaDevice.get()
    assert dev_ptx.driver.last_ptx_error is None, dev_ptx.driver.last_ptx_error
    assert dev_ptx.driver.ptx_compiled_count >= 5

  # Run with NVRTC only (differential reference)
  _reset_cuda_backend()
  par.api._tables.pop(ptx_suite.fn.__code__, None)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=False, cuda_compiler="nvrtc"):
    out_nvrtc = ptx_suite(x, y, bins, a, b, h)

  np.testing.assert_allclose(out_ptx[0], out_nvrtc[0], rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(out_ptx[1], out_nvrtc[1], rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(out_ptx[2], out_nvrtc[2], rtol=1e-4, atol=1e-4)
  np.testing.assert_array_equal(out_ptx[3], out_nvrtc[3])
  np.testing.assert_allclose(out_ptx[4], out_nvrtc[4], rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(out_ptx[5], out_nvrtc[5], rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(out_ptx[6].astype(np.float32), out_nvrtc[6].astype(np.float32), rtol=1e-3, atol=1e-3)

  # Verify native cuModuleLoadDataEx / cuModuleGetFunction / cuModuleUnload directly
  native = try_load_native_cuda_rt()
  if native is not None:
    minimal_ptx = (".version 7.8\n.target sm_80\n.address_size 64\n.visible .entry pk_noop() {\n  ret;\n}\n").encode(
      "utf-8"
    ) + b"\x00"
    mod_h, funcs = native.load_ptx_module(minimal_ptx, ["pk_noop"])
    assert mod_h and funcs["pk_noop"]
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
