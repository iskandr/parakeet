"""Tests for Issue #732: direct PTX dynamic SMEM, multi-stage cp.async, XOR swizzling,
L2 snake CTA swizzling, 8x8 micro-tiling, and SM80-SM100a PTX helpers / static verifier."""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.cuda import CuPyDriver, CudaDevice
from parakeet.backends.device import KernelPlan
from parakeet.backends.ptx import (
  PtxCheckError,
  PtxEmitter,
  PtxEntry,
  _pick_ptx_simt_swizzle,
  _swizzle_mask_const,
  bundle_ptx_module,
  emit_ptx_kernel,
  format_ptx_entry,
  ptx_check,
  ptx_tidy,
  verify_ptx,
)
from parakeet.ndtypes import BufType, Float32, Int64
from parakeet.syntax import ir
from parakeet.target import TargetProfile
from tests.test_ptx_backend import _assert_ptx_param_abi, _execute_ptx_kernel

_SKIP_NON_POSIX = pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires POSIX")
_SKIP_WIN32_SIM = pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX C++")


def _cuda_plans(fn, *args, **opts):
  base = dict(
    backend="cuda", device_threshold=1, device_fallback="silent", verify=False, tensor_cores=False, disk_cache=False
  )
  base.update(opts)
  with par.options(**base):
    spec = fn.specialize(*args)
  return [k.device for k in spec.module.kernels if k.device is not None]


def _run_ptx_shared_tile(fn, args, *, monkeypatch, arch: str = "sm_80", tiled_override: dict | None = None):
  """Compile ``fn(*args)`` for CUDA simulator, intercept the SharedTilePlan kernel with direct PTX,
  validate with ``verify_ptx`` and ABI check, and execute it numerically in ``_execute_ptx_kernel``."""
  from parakeet.backends.cuda import SimulatorDriver

  orig_compile = SimulatorDriver.compile
  orig_launch = SimulatorDriver.launch
  captured: list[tuple[str, dict]] = []

  def _patch_plan(plan: KernelPlan) -> KernelPlan:
    if tiled_override and plan.loop.shared_tile is not None:
      extra = dict(plan.extra)
      extra["tiled"] = {**plan.extra["tiled"], **tiled_override}
      return replace(plan, extra=extra)
    return plan

  def ptx_compile(self, plan, source=None):
    p2 = _patch_plan(plan)
    if p2.loop.shared_tile is not None and emit_ptx_kernel(p2, arch=arch) is not None:
      return object()
    return orig_compile(self, plan, source=source)

  def ptx_launch(self, kernel, plan, n, launch_args, *, block_threads=None, shared_mem=0):
    p2 = _patch_plan(plan)
    if p2.loop.shared_tile is not None:
      ptx = emit_ptx_kernel(p2, arch=arch)
      assert ptx is not None, f"expected direct PTX emission for {fn.fn.__name__} on {arch}"
      verify_ptx(ptx)
      _assert_ptx_param_abi(ptx, p2)
      tm = p2.extra["tiled"]
      thr = int(block_threads if block_threads is not None else tm["threads"])
      if tiled_override and "dynamic_smem_bytes" in tiled_override:
        dyn_smem = int(tm.get("dynamic_smem_bytes", 0))
      else:
        dyn_smem = int(shared_mem if shared_mem > 0 else tm.get("dynamic_smem_bytes", 0))
      bm, bn = int(tm["bm"]), int(tm["bn"])
      # Recompute grid when tiled_override changes bm/bn
      if tiled_override and ("bm" in tiled_override or "bn" in tiled_override):
        shape_meta = tm["shape"]
        scalar_vals = {v.name: int(launch_args[2 + idx]) for idx, v in enumerate(p2.scalars)}
        dims = [int(val) if kind == "c" else scalar_vals[val] for kind, val in shape_meta]
        batch = 1
        for d in dims[:-2]:
          batch *= d
        n = batch * ((dims[-2] + bm - 1) // bm) * ((dims[-1] + bn - 1) // bn)
      _execute_ptx_kernel(ptx, launch_args, grid=int(n), block=thr, shared_mem=dyn_smem)
      captured.append((ptx, tm))
      return
    return orig_launch(self, kernel, plan, n, launch_args, block_threads=block_threads, shared_mem=shared_mem)

  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  monkeypatch.setattr(SimulatorDriver, "compile", ptx_compile)
  monkeypatch.setattr(SimulatorDriver, "launch", ptx_launch)
  CudaDevice._instance = None
  par.api._backends.pop("cuda", None)
  par.api._tables.pop(fn.fn.__code__, None)
  try:
    with par.options(
      backend="cuda",
      device_threshold=1,
      device_fallback="error",
      verify=False,
      tensor_cores=False,
      blas=False,
      disk_cache=False,
    ):
      out = fn(*args)
    return np.asarray(out), captured
  finally:
    CudaDevice._instance = None
    par.api._backends.pop("cuda", None)
    par.api._tables.pop(fn.fn.__code__, None)


# ---------------------------------------------------------------------------
# 1. SharedTilePlan: 64x64x32, 128x128x16 (8x8), dynamic SMEM, cp.async, XOR & L2 snake swizzle
# ---------------------------------------------------------------------------


@_SKIP_NON_POSIX
def test_ptx_shared_tile_64x64x32_xor_swizzle_dynamic_and_static_smem(monkeypatch):
  """64x64x32 contraction emits 3-stage cp.async + dynamic .extern .shared + XOR + L2 snake swizzle
  and executes accurately across tile-multiple and odd tail shapes."""

  @par.jit
  def matmul_f32(a, b):
    return a @ b

  rng = np.random.default_rng(73201)
  for m, k, n in ((64, 96, 64), (73, 100, 61)):
    a = (rng.standard_normal((m, k)) * 0.2).astype(np.float32)
    b = (rng.standard_normal((k, n)) * 0.2).astype(np.float32)
    ref = a @ b

    # 3-stage dynamic SMEM (3 * 16 KiB = 48 KiB <= 64 KiB dynamic_smem_bytes; K=100 wraps all 3 slots!)
    got_dyn, cap_dyn = _run_ptx_shared_tile(
      matmul_f32,
      (a, b),
      monkeypatch=monkeypatch,
      arch="sm_80",
      tiled_override={
        "bm": 64,
        "bn": 64,
        "bk": 32,
        "tm": 4,
        "tn": 4,
        "threads": 256,
        "dynamic_smem_bytes": 64 * 1024,
        "swizzle_group": 4,
      },
    )
    np.testing.assert_allclose(got_dyn, ref, rtol=1e-4, atol=1e-4)
    assert len(cap_dyn) == 1
    ptx_dyn = cap_dyn[0][0]
    assert ".extern .shared .align 16 .b8 parakeet_dyn_smem[];" in ptx_dyn
    assert ".shared .align 16 .b8 parakeet_smem[" not in ptx_dyn
    assert "cp.async.cg.shared.global" in ptx_dyn
    assert "cp.async.commit_group;" in ptx_dyn
    assert "cp.async.wait_group 1;" in ptx_dyn  # 3-stage ring!
    assert "and.b64" in ptx_dyn and "shl.b64" in ptx_dyn and "xor.b64" in ptx_dyn  # XOR swizzle
    assert "selp.s64" in ptx_dyn  # L2 snake CTA swizzle

    # Static SMEM (2-stage = 32 KiB <= 48 KiB static limit)
    got_st, cap_st = _run_ptx_shared_tile(
      matmul_f32,
      (a, b),
      monkeypatch=monkeypatch,
      arch="sm_80",
      tiled_override={
        "bm": 64,
        "bn": 64,
        "bk": 32,
        "tm": 4,
        "tn": 4,
        "threads": 256,
        "dynamic_smem_bytes": 0,
      },
    )
    np.testing.assert_allclose(got_st, ref, rtol=1e-4, atol=1e-4)
    ptx_st = cap_st[0][0]
    assert ".shared .align 16 .b8 parakeet_smem[32768];" in ptx_st
    assert ".extern .shared" not in ptx_st
    assert "cp.async.cg.shared.global" in ptx_st
    assert "cp.async.wait_group 0;" in ptx_st  # 2-stage static ring!

  # Verify sm_90a and sm_100a headers pass verify_ptx on dynamic SMEM + 3-stage cp.async
  plans = _cuda_plans(matmul_f32, a, b, blas=False)
  st_plan = next(p for p in plans if p.loop.shared_tile is not None)
  dyn_extra = dict(st_plan.extra)
  dyn_extra["tiled"] = {
    **st_plan.extra["tiled"],
    "bm": 64,
    "bn": 64,
    "bk": 32,
    "tm": 4,
    "tn": 4,
    "threads": 256,
    "dynamic_smem_bytes": 64 * 1024,
  }
  dyn_plan = replace(st_plan, extra=dyn_extra)
  for arch, ver in (("sm_80", "7.8"), ("sm_90a", "8.4"), ("sm_100a", "8.7")):
    ptx = emit_ptx_kernel(dyn_plan, arch=arch)
    assert ptx is not None
    assert ptx.startswith(f".version {ver}\n.target {arch}\n.address_size 64\n")
    verify_ptx(ptx)


@_SKIP_NON_POSIX
def test_ptx_shared_tile_128x128x16_8x8_microtile_static_and_dynamic_smem(monkeypatch):
  """128x128x16 (tm=8, tn=8, 256 threads) compiles directly to PTX without NVRTC fallback,
  in both 2-stage static SMEM and 3-stage dynamic SMEM, and executes accurately."""

  @par.jit
  def matmul_f32(a, b):
    return a @ b

  rng = np.random.default_rng(73202)
  # 2-stage static SMEM (128x128x16: 2 * 18 KiB = 36 KiB <= 48 KiB) on full tile
  a_full = (rng.standard_normal((128, 32)) * 0.2).astype(np.float32)
  b_full = (rng.standard_normal((32, 128)) * 0.2).astype(np.float32)
  got_2s, cap_2s = _run_ptx_shared_tile(
    matmul_f32,
    (a_full, b_full),
    monkeypatch=monkeypatch,
    arch="sm_80",
    tiled_override={"bm": 128, "bn": 128, "bk": 16, "tm": 8, "tn": 8, "threads": 256, "dynamic_smem_bytes": 0},
  )
  np.testing.assert_allclose(got_2s, a_full @ b_full, rtol=1e-4, atol=1e-4)
  ptx_2s = cap_2s[0][0]
  assert ".shared .align 16 .b8 parakeet_smem[" in ptx_2s
  assert "cp.async.cg.shared.global" in ptx_2s
  assert "cp.async.wait_group 0;" in ptx_2s
  assert "xor.b64" in ptx_2s  # Stage B has fast_dim=128 >= 32 -> XOR swizzled!

  # 3-stage dynamic SMEM (128x128x16: 3 * 18 KiB = 54 KiB > 48 KiB static!) with 4 K-tiles & tail bounds
  a_tail = (rng.standard_normal((131, 51)) * 0.2).astype(np.float32)
  b_tail = (rng.standard_normal((51, 67)) * 0.2).astype(np.float32)
  got_3s, cap_3s = _run_ptx_shared_tile(
    matmul_f32,
    (a_tail, b_tail),
    monkeypatch=monkeypatch,
    arch="sm_80",
    tiled_override={"bm": 128, "bn": 128, "bk": 16, "tm": 8, "tn": 8, "threads": 256, "dynamic_smem_bytes": 64 * 1024},
  )
  np.testing.assert_allclose(got_3s, a_tail @ b_tail, rtol=1e-4, atol=1e-4)
  ptx_3s = cap_3s[0][0]
  assert ".extern .shared .align 16 .b8 parakeet_dyn_smem[];" in ptx_3s
  assert "cp.async.cg.shared.global" in ptx_3s
  assert "cp.async.wait_group 1;" in ptx_3s

  # Auto-selected 8x8 tile config for large FP32 blas=False compiles directly to PTX (no NVRTC fallback)
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  CudaDevice._instance = None
  try:
    a_big = np.ones((512, 64), dtype=np.float32)
    b_big = np.ones((64, 512), dtype=np.float32)
    big_plans = _cuda_plans(matmul_f32, a_big, b_big, blas=False)
    st_big = next(p for p in big_plans if p.loop.shared_tile is not None)
    tm_big = st_big.extra["tiled"]
    assert (tm_big["bm"], tm_big["bn"], tm_big["bk"], tm_big["tm"], tm_big["tn"]) == (128, 128, 16, 8, 8)
    ptx_big = emit_ptx_kernel(st_big, arch="sm_80")
    assert ptx_big is not None
    verify_ptx(ptx_big)
    assert "cp.async.cg.shared.global" in ptx_big
  finally:
    CudaDevice._instance = None


@_SKIP_NON_POSIX
def test_ptx_shared_tile_custom_semirings_min_plus_sqdist_and_multicarry(monkeypatch):
  """Arbitrary user-defined SharedTilePlan payloads (tropical min_plus, pairwise sqdist,
  multi-carry argmin, custom semiring combiner) compile to multi-stage cp.async PTX
  (including 8x8 128x128x16) and execute accurately with zero operator allowlists."""
  rng = np.random.default_rng(73203)

  @par.jit
  def min_plus(a, b):
    return np.min(a[:, None, :] + b.T[None, :, :], axis=2)

  @par.jit
  def sqdist(x, y):
    d = x[:, None, :] - y[None, :, :]
    return np.sum(d * d, axis=2)

  @par.jit
  def argmin_plus(a, b):
    return np.argmin(a[:, None, :] + b.T[None, :, :], axis=2)

  def _soft_add_combine(acc, val):
    return np.maximum(acc, val) + np.float32(0.01) * np.minimum(acc, val)

  @par.jit
  def custom_semiring(a, b):
    return par.reduce(_soft_add_combine, a[:, None, :] + b.T[None, :, :], axis=2)

  a = (rng.standard_normal((131, 35)) * 0.3).astype(np.float32)
  b = (rng.standard_normal((35, 67)) * 0.3).astype(np.float32)
  y = (rng.standard_normal((67, 35)) * 0.3).astype(np.float32)

  # 1. Tropical min_plus with 8x8 (128x128x16) micro-tiling
  got_mp, cap_mp = _run_ptx_shared_tile(
    min_plus,
    (a, b),
    monkeypatch=monkeypatch,
    arch="sm_80",
    tiled_override={"bm": 128, "bn": 128, "bk": 16, "tm": 8, "tn": 8, "threads": 256},
  )
  ref_mp = np.min(a[:, None, :] + b.T[None, :, :], axis=2)
  np.testing.assert_allclose(got_mp, ref_mp, rtol=1e-5, atol=1e-5)
  assert "cp.async.cg.shared.global" in cap_mp[0][0]

  # 2. Pairwise sqdist with 8x8 (128x128x16): mixes 16B cp.async.cg (row) + 4B cp.async.ca (col)!
  got_sq, cap_sq = _run_ptx_shared_tile(
    sqdist,
    (a, y),
    monkeypatch=monkeypatch,
    arch="sm_80",
    tiled_override={"bm": 128, "bn": 128, "bk": 16, "tm": 8, "tn": 8, "threads": 256},
  )
  ref_sq = np.sum((a[:, None, :] - y[None, :, :]) ** 2, axis=2)
  np.testing.assert_allclose(got_sq, ref_sq, rtol=1e-4, atol=1e-4)
  ptx_sq = cap_sq[0][0]
  assert "cp.async.cg.shared.global" in ptx_sq
  assert "cp.async.ca.shared.global" in ptx_sq
  assert "cp.async.commit_group;" in ptx_sq

  # 3. Multi-carry fold (argmin) on non-multiple shape
  a_sm = (rng.standard_normal((37, 41)) * 0.5).astype(np.float32)
  b_sm = (rng.standard_normal((41, 39)) * 0.5).astype(np.float32)
  got_am, cap_am = _run_ptx_shared_tile(argmin_plus, (a_sm, b_sm), monkeypatch=monkeypatch, arch="sm_80")
  ref_am = np.argmin(a_sm[:, None, :] + b_sm.T[None, :, :], axis=2)
  np.testing.assert_array_equal(got_am, ref_am)
  assert "cp.async.cg.shared.global" in cap_am[0][0]

  # 4. Arbitrary user-defined par.reduce combiner (zero allowlists!)
  got_cs, cap_cs = _run_ptx_shared_tile(custom_semiring, (a_sm, b_sm), monkeypatch=monkeypatch, arch="sm_80")
  pair = a_sm[:, None, :] + b_sm.T[None, :, :]
  ref_cs = pair[:, :, 0].copy()
  for k_i in range(1, pair.shape[2]):
    v = pair[:, :, k_i]
    ref_cs = np.maximum(ref_cs, v) + np.float32(0.01) * np.minimum(ref_cs, v)
  np.testing.assert_allclose(got_cs, ref_cs, rtol=1e-4, atol=1e-4)
  assert "cp.async.cg.shared.global" in cap_cs[0][0]


@_SKIP_NON_POSIX
def test_ptx_shared_tile_fused_prologues_epilogues_3d_batch_and_snake_grid(monkeypatch):
  """Fused prologues cleanly mix sync cooperative staging with async raw cp.async staging in the
  same multi-stage ring; fused epilogues, 3D batched contractions, and multi-group snake grids
  all pass verify_ptx and execute accurately."""
  rng = np.random.default_rng(73204)

  @par.jit
  def fused_prologue_relu(a, b):
    return np.maximum(a, np.float32(0.0)) @ b

  @par.jit
  def fused_prologue_sin_cos(a, b):
    return np.sin(a) @ np.cos(b)

  @par.jit
  def fused_epilogue_tanh_bias(a, b, c):
    return np.tanh(a @ b + c)

  @par.jit
  def batched_mm(a, b):
    return a @ b

  a = (rng.standard_normal((67, 51)) * 0.25).astype(np.float32)
  b = (rng.standard_normal((51, 71)) * 0.25).astype(np.float32)
  c = (rng.standard_normal((71,)) * 0.1).astype(np.float32)

  # 1. Fused prologue relu(a) @ b: stage A sync (st.shared.f32) + stage B async (cp.async.cg) in same multi-stage ring!
  got_pro, cap_pro = _run_ptx_shared_tile(fused_prologue_relu, (a, b), monkeypatch=monkeypatch, arch="sm_80")
  np.testing.assert_allclose(got_pro, np.maximum(a, np.float32(0.0)) @ b, rtol=1e-4, atol=1e-4)
  ptx_pro = cap_pro[0][0]
  assert "st.shared.f32" in ptx_pro  # sync prologue stage A
  assert "cp.async.cg.shared.global" in ptx_pro  # async raw stage B in the exact same ring!
  assert "cp.async.commit_group;" in ptx_pro

  # sin(a) @ cos(b): sin/cos are libm-only in PTX, so SharedTilePlan cleanly falls back to NVRTC if fused
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  CudaDevice._instance = None
  try:
    sin_plans = _cuda_plans(fused_prologue_sin_cos, a, b, blas=False)
    assert sin_plans
    assert any(emit_ptx_kernel(p) is None for p in sin_plans)
  finally:
    CudaDevice._instance = None

  # 2. Fused epilogue tanh(a @ b + c)
  got_ep, cap_ep = _run_ptx_shared_tile(fused_epilogue_tanh_bias, (a, b, c), monkeypatch=monkeypatch, arch="sm_80")
  np.testing.assert_allclose(got_ep, np.tanh(a @ b + c), rtol=1e-4, atol=1e-4)
  assert "cp.async.cg.shared.global" in cap_ep[0][0]
  assert "ex2.approx.ftz.f32" in cap_ep[0][0]

  # 4. Native 16-bit (float16) 64x64x32 XOR-swizzled + 3-stage 16B cp.async.cg (8 halves/chunk) execution
  from parakeet.ndtypes import Float16

  m_v, n_v, k_v = ir.Var("M", Int64), ir.Var("N", Int64), ir.Var("K", Int64)
  i_v, j_v, kk_v = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("k", Int64)
  ri_v, rk_v = ir.Var("ri", Int64), ir.Var("rk", Int64)
  cj_v, ck_v = ir.Var("cj", Int64), ir.Var("ck", Int64)
  a16_b = ir.Var("a", BufType(Float16))
  b16_b = ir.Var("b", BufType(Float16))
  c32_b = ir.Var("c", BufType(Float32))
  sh_a16, sh_b16 = ir.Var("sh_a", BufType(Float16)), ir.Var("sh_b", BufType(Float16))
  sv_a16, sv_b16 = ir.Var("sv_a", Float16), ir.Var("sv_b", Float16)
  aa_v, ab_v, res16_v, prod16_v = (
    ir.Var("aa", Float32),
    ir.Var("ab", Float32),
    ir.Var("res", Float32),
    ir.Var("prod", Float32),
  )
  st_a16 = ir.TileStage(
    buf=sh_a16,
    shape=(m_v, k_v),
    index=(ri_v, rk_v),
    body=[],
    value=ir.Load(a16_b, ir.Prim("add", (ir.Prim("mul", (ri_v, k_v), Int64), rk_v), Int64)),
    scope=ir.Scope("sa16"),
  )
  st_b16 = ir.TileStage(
    buf=sh_b16,
    shape=(n_v, k_v),
    index=(cj_v, ck_v),
    body=[],
    value=ir.Load(b16_b, ir.Prim("add", (ir.Prim("mul", (ck_v, n_v), Int64), cj_v), Int64)),
    scope=ir.Scope("sb16"),
  )
  fold16 = ir.Fold(
    result=res16_v,
    value=prod16_v,
    a=aa_v,
    b=ab_v,
    combine=[],
    combined=ir.Prim("add", (aa_v, ab_v), Float32),
    init=ir.Const(0.0, Float32),
    op="add",
  )
  ps16 = ir.Scope("par16")
  red16 = ir.IndexReduce(shape=(k_v,), index=(kk_v,), body=[], folds=[fold16], scope=ir.Scope("red16"), home=ps16)
  stplan16 = ir.SharedTilePlan(
    shape=(m_v, n_v),
    index=(i_v, j_v),
    before=[],
    reduce=red16,
    after=[ir.Store(c32_b, ir.Prim("add", (ir.Prim("mul", (i_v, n_v), Int64), j_v), Int64), res16_v)],
    stages=[st_a16, st_b16],
    stage_sides=("row", "col"),
    stage_vars=(sv_a16, sv_b16),
    mixed_body=[ir.Assign(prod16_v, ir.Prim("mul", (ir.Cast(sv_a16, Float32), ir.Cast(sv_b16, Float32)), Float32))],
    mixed_folds=[fold16],
  )
  loop16 = ir.ParLoop(
    total=ir.Prim("mul", (m_v, n_v), Int64),
    nchunks=ir.Const(1, Int64),
    chunk=ir.Var("c16", Int64),
    start=ir.Var("s16", Int64),
    stop=ir.Var("e16", Int64),
    body=[],
    scope=ps16,
    shared_tile=stplan16,
  )
  plan16 = KernelPlan(
    loop=loop16,
    scalars=[m_v, n_v, k_v],
    bufs=[a16_b, b16_b, c32_b],
    written={c32_b.uid},
    errors=[],
    source="",
    extra={
      "tiled": {"bm": 64, "bn": 64, "bk": 32, "tm": 4, "tn": 4, "threads": 256, "shape": [("v", "M"), ("v", "N")]}
    },
  )
  ptx16 = emit_ptx_kernel(plan16, arch="sm_80")
  assert ptx16 is not None
  verify_ptx(ptx16)
  assert "cp.async.cg.shared.global" in ptx16
  assert "cp.async.wait_group 1;" in ptx16  # 3 * 8 KiB = 24 KiB <= 36 KiB static SMEM!
  assert "xor.b64" in ptx16  # xor16_32 on A and xor16_64 on B!
  m16, n16, k16 = 37, 41, 69
  a16_arr = (rng.standard_normal((m16, k16)) * 0.25).astype(np.float16)
  b16_arr = (rng.standard_normal((k16, n16)) * 0.25).astype(np.float16)
  c32_arr = np.zeros((m16, n16), dtype=np.float32)
  _execute_ptx_kernel(
    ptx16,
    [m16 * n16, 1, m16, n16, k16, np.zeros(1, dtype=np.int32), np.zeros(4, dtype=np.int64), a16_arr, b16_arr, c32_arr],
    grid=1,
    block=256,
  )
  np.testing.assert_allclose(c32_arr, a16_arr.astype(np.float32) @ b16_arr.astype(np.float32), rtol=1e-3, atol=1e-3)

  # 3. 3D batched contraction with multi-group L2 snake CTA swizzling (nb_m=3, nb_n=3, group_m=2 -> odd reversed group + tail group!)
  a3 = (rng.standard_normal((3, 73, 35)) * 0.2).astype(np.float32)
  b3 = (rng.standard_normal((3, 35, 79)) * 0.2).astype(np.float32)
  got_3d, cap_3d = _run_ptx_shared_tile(
    batched_mm,
    (a3, b3),
    monkeypatch=monkeypatch,
    arch="sm_80",
    tiled_override={"bm": 32, "bn": 32, "bk": 16, "tm": 2, "tn": 2, "threads": 256, "swizzle_group": 2},
  )
  np.testing.assert_allclose(got_3d, a3 @ b3, rtol=1e-4, atol=1e-4)
  assert "selp.s64" in cap_3d[0][0]
  assert "cp.async.cg.shared.global" in cap_3d[0][0]


@_SKIP_NON_POSIX
def test_ptx_shared_tile_sm75_sync_fallback(monkeypatch):
  """Targeting sm_75 emits 1-stage synchronous PTX with zero cp.async instructions and exact execution."""
  rng = np.random.default_rng(73205)

  @par.jit
  def matmul_f32(a, b):
    return a @ b

  @par.jit
  def sqdist_f32(x, y):
    d = x[:, None, :] - y[None, :, :]
    return np.sum(d * d, axis=2)

  a = (rng.standard_normal((71, 67)) * 0.2).astype(np.float32)
  b = (rng.standard_normal((67, 73)) * 0.2).astype(np.float32)
  y = (rng.standard_normal((73, 67)) * 0.2).astype(np.float32)

  got_mm, cap_mm = _run_ptx_shared_tile(
    matmul_f32,
    (a, b),
    monkeypatch=monkeypatch,
    arch="sm_75",
    tiled_override={"bm": 64, "bn": 64, "bk": 32, "tm": 4, "tn": 4, "threads": 256},
  )
  np.testing.assert_allclose(got_mm, a @ b, rtol=1e-4, atol=1e-4)
  ptx_mm = cap_mm[0][0]
  assert ".target sm_75\n" in ptx_mm
  assert "cp.async" not in ptx_mm
  assert "st.shared.f32" in ptx_mm
  assert "xor.b64" in ptx_mm  # XOR swizzle still active on sm_75!

  got_sq, cap_sq = _run_ptx_shared_tile(sqdist_f32, (a, y), monkeypatch=monkeypatch, arch="sm_75")
  np.testing.assert_allclose(got_sq, np.sum((a[:, None, :] - y[None, :, :]) ** 2, axis=2), rtol=1e-4, atol=1e-4)
  assert "cp.async" not in cap_sq[0][0]


def test_ptx_xor_swizzle_zero_bank_conflicts_all_modes():
  """Mathematically verify every PTX SIMT XOR swizzle mode stays strictly in-bounds, preserves
  16B vector contiguity when required, and achieves 0-way SMEM bank conflicts across all 32 lanes."""
  cases = [
    # (fast_dim, itemsize, side, nat_t, exp_mode, vec_elts)
    (32, 4, "row", False, "xor32_vec4", 4),
    (64, 4, "col", True, "xor32_vec4", 4),
    (128, 4, "col", True, "xor32_vec4", 4),
    (32, 4, "col", False, "xor32_elem", 1),
    (64, 4, "col", False, "xor32_elem", 1),
    (32, 2, "row", False, "xor16_32", 8),
    (64, 2, "row", False, "xor16_64", 8),
    (64, 2, "col", True, "xor16_64", 8),
    (32, 2, "col", False, "xor16_elem32", 1),
    (64, 2, "col", False, "xor16_elem64", 1),
  ]
  for fast_dim, itemsize, side, nat_t, exp_mode, vec_elts in cases:
    mode, stride = _pick_ptx_simt_swizzle(fast_dim, itemsize, side=side, nat_t=nat_t)
    assert mode == exp_mode and stride == fast_dim

    # 1. Bijection & 16B vector contiguity on [0, fast_dim)
    for row in range(64):
      mask = _swizzle_mask_const(row, mode)
      mapped = [col ^ mask for col in range(fast_dim)]
      assert sorted(mapped) == list(range(fast_dim))
      if vec_elts > 1:
        for base in range(0, fast_dim, vec_elts):
          for v in range(vec_elts):
            assert ((base + v) ^ mask) == (base ^ mask) + v

    # 2. Phase 2 warp bank conflicts (32 banks x 4 bytes; identical word addresses broadcast freely)
    def _bank_word(row: int, col: int) -> tuple[int, int]:
      byte_addr = (row * stride + (col ^ _swizzle_mask_const(row, mode))) * itemsize
      word = byte_addr // 4
      return word % 32, word

    for warp in range(8):
      for step_idx in range(4):
        for tk in range(min(fast_dim, 32)):
          bank_to_words: dict[int, set[int]] = {}
          for lane in range(32):
            tid = warp * 32 + lane
            tx, ty = tid & 15, tid >> 4
            mn = (ty if side == "row" else tx) + step_idx * 16
            r_idx, c_idx = (tk, mn) if nat_t else (mn, tk)
            b, w = _bank_word(r_idx, c_idx)
            bank_to_words.setdefault(b, set()).add(w)
          max_way = max(len(ws) for ws in bank_to_words.values())
          assert max_way == 1, f"bank conflict {max_way}-way for {mode} (side={side}, nat_t={nat_t}, tk={tk})"

  # Smaller bk=16 or 64-bit stages intentionally return no XOR swizzle (use padded stride instead)
  assert _pick_ptx_simt_swizzle(16, 4, side="row", nat_t=False) == ("", 0)
  assert _pick_ptx_simt_swizzle(32, 8, side="row", nat_t=False) == ("", 0)


# ---------------------------------------------------------------------------
# 2. Modern PtxEmitter helpers (SM80, SM90a, SM100a) & ptx_check negative gates
# ---------------------------------------------------------------------------


def _build_entry(em: PtxEmitter, name: str, params: list[tuple[str, str]], decls: list[str] | None = None) -> str:
  em.emit("ret;", side_effect=True)
  entry = PtxEntry(name=name, params=params, reg_types=em.reg_types, insts=em.insts, declarations=decls or [])
  return format_ptx_entry(ptx_tidy(entry))


def test_ptx_emitter_sm80_helpers_and_arch_gates():
  """Test cp.async, mbarrier (init/test_wait/try_wait), ldmatrix.x4 (SM75+), and mma.sync helpers with
  instruction-specific target gates."""
  em = PtxEmitter(arch="sm_80")
  params = [(".u64", "p_g"), (".u64", "p_gen")]
  r_g = em.new_b64()
  r_gen = em.new_b64()
  em.emit(f"ld.param.u64 {r_g}, [p_g];", defs=(r_g,))
  em.emit(f"ld.param.u64 {r_gen}, [p_gen];", defs=(r_gen,))

  sh_base = em.new_b64()
  em.emit(f"mov.u64 {sh_base}, parakeet_smem;", defs=(sh_base,))
  sh32 = em.emit_cvta_to_shared(r_gen)

  em.emit_cp_async(sh_base, r_g, 16, cache_op="cg")
  em.emit_cp_async(sh32, r_g, 8, cache_op="ca")
  em.emit_cp_async(sh32, r_g, 4, cache_op="ca")
  em.emit_cp_async_commit()
  em.emit_cp_async_wait(0)

  em.emit_mbarrier_init(sh_base, 1)
  r_par = em.new_b32()
  em.emit(f"mov.u32 {r_par}, 0;", defs=(r_par,))
  em.emit_mbarrier_wait_parity(sh_base, r_par)

  ld_a = [em.new_b32() for _ in range(4)]
  ld_b = [em.new_b32() for _ in range(4)]
  em.emit_ldmatrix_x4(ld_a, sh_base, trans=False)
  em.emit_ldmatrix_x4(ld_b, sh32, trans=True)

  c_regs = [em.new_f32() for _ in range(4)]
  for r in c_regs:
    em.emit(f"mov.f32 {r}, 0f00000000;", defs=(r,))
  em.emit_mma_sync_m16n8k8_tf32(c_regs, ld_a, ld_b[:2], c_regs)
  em.emit_mma_sync_m16n8k16(c_regs, ld_a, ld_b[:2], c_regs, ab_type="f16", cd_type="f32")
  em.emit_mma_sync_m16n8k16(c_regs, ld_a, ld_b[:2], c_regs, ab_type="bf16", cd_type="f32")

  body = _build_entry(em, "k_sm80", params, decls=[".shared .align 16 .b8 parakeet_smem[1024];"])
  for ok_arch in ("sm_80", "sm_89", "sm_90a", "sm_100a"):
    ptx = bundle_ptx_module([body], arch=ok_arch)
    verify_ptx(ptx)
    assert "cp.async.cg.shared.global" in ptx
    assert "cp.async.ca.shared.global" in ptx
    assert "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in ptx
    assert "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16" in ptx
    assert "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32" in ptx
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in ptx
    assert "mbarrier.init.shared.b64" in ptx
    assert "mbarrier.test_wait.parity.shared.b64" in ptx

  for bad_arch in ("sm_70", "sm_75"):
    errs = ptx_check(bundle_ptx_module([body], arch=bad_arch))
    assert any("cp.async.cg.shared.global" in e and "sm_80" in e for e in errs)
    assert any("mma.sync" in e and "sm_80" in e for e in errs)
    assert any("mbarrier" in e and "sm_80" in e for e in errs)
    if bad_arch == "sm_70":
      assert any("ldmatrix" in e and "sm_75" in e for e in errs)
    else:
      assert not any("ldmatrix" in e for e in errs)

  # Isolated ldmatrix.sync.aligned.m8n8.x4.shared.b16 (independent of cp.async):
  # valid on Turing sm_75+ and rejected on Volta sm_70.
  em_ldm = PtxEmitter(arch="sm_75")
  sh_ldm = em_ldm.new_b64()
  em_ldm.emit(f"mov.u64 {sh_ldm}, parakeet_smem;", defs=(sh_ldm,))
  ld_iso = [em_ldm.new_b32() for _ in range(4)]
  em_ldm.emit_ldmatrix_x4(ld_iso, sh_ldm, trans=False)
  body_ldm = _build_entry(em_ldm, "k_ldm75", [], decls=[".shared .align 16 .b8 parakeet_smem[256];"])
  for ok_arch in ("sm_75", "sm_80", "sm_89", "sm_90"):
    verify_ptx(bundle_ptx_module([body_ldm], arch=ok_arch))
  errs_ldm70 = ptx_check(bundle_ptx_module([body_ldm], arch="sm_70"))
  assert any("ldmatrix" in e and "sm_75" in e for e in errs_ldm70), errs_ldm70

  # Isolated mbarrier.try_wait.parity.shared.b64 (PTX ISA §9.7.15.16.19):
  # requires sm_90+ and PTX >= 7.8; rejected on sm_80/sm_89 and pre-7.8 headers.
  em_tw = PtxEmitter(arch="sm_90")
  sh_tw = em_tw.new_b64()
  em_tw.emit(f"mov.u64 {sh_tw}, parakeet_smem;", defs=(sh_tw,))
  r_p90 = em_tw.new_b32()
  em_tw.emit(f"mov.u32 {r_p90}, 0;", defs=(r_p90,))
  em_tw.emit_mbarrier_wait_parity(sh_tw, r_p90)
  body_tw = _build_entry(em_tw, "k_mbar_try_wait", [], decls=[".shared .align 16 .b8 parakeet_smem[64];"])
  assert "mbarrier.try_wait.parity.shared.b64" in body_tw
  for ok_arch in ("sm_90", "sm_90a", "sm_100a"):
    verify_ptx(bundle_ptx_module([body_tw], arch=ok_arch))
  for bad_arch in ("sm_75", "sm_80", "sm_89"):
    errs_tw = ptx_check(bundle_ptx_module([body_tw], arch=bad_arch))
    assert any("mbarrier.try_wait" in e and "sm_90" in e for e in errs_tw), (bad_arch, errs_tw)
  errs_tw77 = ptx_check(bundle_ptx_module([body_tw], arch="sm_90", version="7.7"))
  assert any("mbarrier.try_wait" in e and "7.8" in e for e in errs_tw77), errs_tw77


def test_ptx_emitter_sm90a_helpers_and_arch_gates():
  """Test TMA, fence.proxy.async, mbarrier.arrive.expect_tx, stmatrix.x4, setmaxnreg, and wgmma
  helpers on sm_90a / sm_100a and verify arch-accelerated and version gates."""
  # 1. Non-'a' SM90+ ops: fence.proxy.async, mbarrier.arrive.expect_tx, cp.async.bulk.tensor
  em90 = PtxEmitter(arch="sm_90a")
  desc = em90.new_b64()
  c0, c1, tx = em90.new_b32(), em90.new_b32(), em90.new_b32()
  em90.emit(f"ld.param.u64 {desc}, [p_desc];", defs=(desc,))
  em90.emit(f"mov.u32 {c0}, 0;", defs=(c0,))
  em90.emit(f"mov.u32 {c1}, 0;", defs=(c1,))
  em90.emit(f"mov.u32 {tx}, 4096;", defs=(tx,))
  sh = em90.new_b64()
  em90.emit(f"mov.u64 {sh}, parakeet_dyn_smem;", defs=(sh,))
  em90.emit_mbarrier_arrive_expect_tx(sh, tx)
  em90.emit_tma_load_2d(sh, desc, sh, c0, c1)
  em90.emit_fence_proxy_async_shared()
  em90.emit_tma_store_2d(desc, sh, c0, c1)
  body90 = _build_entry(em90, "k_sm90_tma", [(".u64", "p_desc")])

  for ok_arch in ("sm_90", "sm_90a", "sm_100", "sm_100a"):
    verify_ptx(bundle_ptx_module([body90], arch=ok_arch))
  for bad_arch in ("sm_75", "sm_80"):
    errs = ptx_check(bundle_ptx_module([body90], arch=bad_arch))
    assert any("cp.async.bulk.tensor" in e and "sm_90" in e for e in errs)
    assert any("fence.proxy.async" in e and "sm_90" in e for e in errs)
    assert any("mbarrier.arrive.expect_tx" in e and "sm_90" in e for e in errs)
  # PTX version < 8.0 rejected even on sm_90
  errs_v78 = ptx_check(bundle_ptx_module([body90], arch="sm_90", version="7.8"))
  assert any(".version 8.0" in e for e in errs_v78)

  # 2. stmatrix works on sm_90, sm_90a, sm_100, sm_100a, sm_120, sm_120a (and requires .shared::cta)
  em_st = PtxEmitter(arch="sm_90")
  sh_st = em_st.new_b64()
  em_st.emit(f"mov.u64 {sh_st}, parakeet_dyn_smem;", defs=(sh_st,))
  srcs_st = [em_st.new_b32() for _ in range(4)]
  for r in srcs_st:
    em_st.emit(f"mov.b32 {r}, 0;", defs=(r,))
  em_st.emit_stmatrix_x4(sh_st, srcs_st, trans=False)
  em_st.emit_stmatrix_x4(sh_st, srcs_st, trans=True)
  body_st = _build_entry(em_st, "k_stmatrix", [])
  for ok_arch in ("sm_90", "sm_90a", "sm_100", "sm_100a", "sm_120", "sm_120a"):
    verify_ptx(bundle_ptx_module([body_st], arch=ok_arch))
  errs_st80 = ptx_check(bundle_ptx_module([body_st], arch="sm_80"))
  assert any("stmatrix" in e and "sm_90" in e for e in errs_st80), errs_st80

  # 3. Arch-accelerated Hopper-only wgmma (sm_90a only) & setmaxnreg (sm_90a/sm_100a only)
  em90a = PtxEmitter(arch="sm_90a")
  em90a.emit_setmaxnreg(40, dec=True)
  em90a.emit_setmaxnreg(232, dec=False)
  em90a.emit_wgmma_fence()
  em90a.emit_wgmma_commit_group()
  em90a.emit_wgmma_wait_group(0)
  body90a = _build_entry(em90a, "k_sm90a", [])

  verify_ptx(bundle_ptx_module([body90a], arch="sm_90a"))
  # Reject wgmma on sm_80, non-'a' sm_90, sm_100, sm_100a, AND sm_120a!
  for bad_arch in ("sm_80", "sm_90", "sm_100", "sm_100a", "sm_120a"):
    errs = ptx_check(bundle_ptx_module([body90a], arch=bad_arch))
    assert any("wgmma" in e and "sm_90a" in e for e in errs), (bad_arch, errs)
  for bad_arch in ("sm_80", "sm_90", "sm_100", "sm_120a"):
    errs = ptx_check(bundle_ptx_module([body90a], arch=bad_arch))
    assert any("setmaxnreg" in e for e in errs), (bad_arch, errs)


def test_ptx_emitter_sm100a_helpers_and_arch_gates():
  """Test Blackwell tcgen05.* and clusterlaunchcontrol.* helpers on sm_100a and reject on sm_80/sm_90a/sm_100."""
  em = PtxEmitter(arch="sm_100a")
  sh = em.new_b64()
  em.emit(f"mov.u64 {sh}, parakeet_dyn_smem;", defs=(sh,))
  taddr = em.new_b32()
  mask = em.new_b16()
  em.emit(f"mov.b32 {taddr}, 0;", defs=(taddr,))
  em.emit(f"mov.b16 {mask}, 3;", defs=(mask,))

  em.emit_tcgen05_alloc(sh, 128, cta_group=1)
  em.emit_tcgen05_alloc(sh, 256, cta_group=2)
  em.emit_tcgen05_commit(sh, cta_group=1)
  em.emit_tcgen05_commit(sh, cta_group=2, multicast_mask_r=mask)
  em.emit_tcgen05_dealloc(taddr, 128, cta_group=1)

  em.emit_clc_try_cancel(sh, sh, multicast=False)
  em.emit_clc_try_cancel(sh, sh, multicast=True)

  resp_q = em.new_b128()
  lo64, hi64 = em.new_b64(), em.new_b64()
  em.emit(f"mov.b64 {lo64}, 0;", defs=(lo64,))
  em.emit(f"mov.b64 {hi64}, 0;", defs=(hi64,))
  em.emit(f"mov.b128 {resp_q}, {{{lo64}, {hi64}}};", defs=(resp_q,), uses=(lo64, hi64))
  p_canc = em.new_pred()
  cta_x = em.new_b32()
  cta_y = em.new_b32()
  em.emit_clc_query_cancel(p_canc, resp_q, query="is_canceled")
  em.emit_clc_query_cancel(cta_x, resp_q, query="x")
  em.emit_clc_query_cancel(cta_y, (lo64, hi64), query="get_first_ctaid::y")

  body = _build_entry(em, "k_sm100a", [])
  ptx = bundle_ptx_module([body], arch="sm_100a")
  verify_ptx(ptx)
  assert ".version 8.7\n.target sm_100a\n" in ptx
  assert ".reg .b128 " in ptx
  assert "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32" in ptx
  assert "tcgen05.dealloc.cta_group::1.sync.aligned.b32" in ptx
  assert "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64" in ptx
  assert "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128" in ptx
  assert "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128" in ptx
  assert "clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128" in ptx

  for bad_arch in ("sm_80", "sm_90a", "sm_100", "sm_120a"):
    errs = ptx_check(bundle_ptx_module([body], arch=bad_arch))
    assert any("tcgen05" in e and "sm_100a" in e for e in errs), (bad_arch, errs)
    assert any("clusterlaunchcontrol" in e and "sm_100a" in e for e in errs), (bad_arch, errs)


def test_ptx_check_invalid_immediates_and_extern_shared():
  """Verify ptx_check catches invalid cp.async sizes, negative wait_group, bad setmaxnreg,
  bad tcgen05 nCols, bad .extern .shared align, and accepts valid .extern .shared."""
  # Emitter-level ValueError guards
  em = PtxEmitter(arch="sm_100a")
  r32, r64 = em.new_b32(), em.new_b64()
  with pytest.raises(ValueError, match="nbytes == 16"):
    em.emit_cp_async(r32, r64, 8, cache_op="cg")
  with pytest.raises(ValueError, match="4, 8, 16"):
    em.emit_cp_async(r32, r64, 2, cache_op="ca")
  with pytest.raises(ValueError, match="non-negative"):
    em.emit_cp_async_wait(-1)
  with pytest.raises(ValueError, match="divisible by 8"):
    em.emit_setmaxnreg(30)
  with pytest.raises(ValueError, match="divisible by 8"):
    em.emit_setmaxnreg(16)
  with pytest.raises(ValueError, match="divisible by 8"):
    em.emit_setmaxnreg(264)
  with pytest.raises(ValueError, match="power-of-two"):
    em.emit_tcgen05_alloc(r32, 48)

  # Static validator catches raw PTX mistakes directly
  bad_sm80 = """\
.version 7.8
.target sm_80
.address_size 64
.visible .entry bad_async(.param .u64 p0)
{
  .extern .shared .align 12 .b8 parakeet_dyn_smem[];
  .reg .b32 %r0;
  .reg .b64 %rd0;
  ld.param.u64 %rd0, [p0];
  mov.u32 %r0, 0;
  cp.async.cg.shared.global [%r0], [%rd0], 8;
  cp.async.ca.shared.global [%r0], [%rd0], 2;
  cp.async.wait_group -1;
  ret;
}
"""
  errs = ptx_check(bad_sm80)
  assert any("module scope" in e for e in errs)
  assert any("non-power-of-two .extern .shared alignment" in e for e in errs)
  assert any("requires copy size 16 bytes" in e for e in errs)
  assert any("requires copy size 4, 8, or 16 bytes" in e for e in errs)
  assert any("non-negative integer immediate" in e for e in errs)

  # Malformed predicate with no opcode must report error cleanly (not crash)
  bad_pred = (
    ".version 7.8\n.target sm_80\n.address_size 64\n.visible .entry bad_p()\n{\n  .reg .pred %p0;\n  @%p0;\n  ret;\n}\n"
  )
  errs_pred = ptx_check(bad_pred)
  assert any("malformed predicated instruction" in e for e in errs_pred)

  bad_sm90a = """\
.version 8.4
.target sm_90a
.address_size 64
.visible .entry bad_reg()
{
  setmaxnreg.dec.sync.aligned.u32 30;
  setmaxnreg.inc.sync.aligned.u32 16;
  setmaxnreg.inc.sync.aligned.u32 264;
  wgmma.wait_group.sync.aligned -2;
  ret;
}
"""
  errs90 = ptx_check(bad_sm90a)
  assert sum("divisible by 8 in [24, 256]" in e for e in errs90) == 3
  assert any("wgmma.wait_group" in e for e in errs90)

  bad_sm100a = """\
.version 8.7
.target sm_100a
.address_size 64
.visible .entry bad_tc()
{
  .reg .b32 %r0;
  mov.b32 %r0, 0;
  tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], 48;
  ret;
}
"""
  errs100 = ptx_check(bad_sm100a)
  assert any("power-of-two column count" in e for e in errs100)
  with pytest.raises(PtxCheckError):
    verify_ptx(bad_sm100a)

  # sm_120 requires PTX >= 8.7; sm_103 requires PTX >= 8.8
  bad_sm120 = ".version 8.6\n.target sm_120a\n.address_size 64\n.visible .entry e()\n{\n  ret;\n}\n"
  assert any("8.7 or higher" in e for e in ptx_check(bad_sm120))
  ok_sm120 = ".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry e()\n{\n  ret;\n}\n"
  assert ptx_check(ok_sm120) == []

  bad_sm103 = ".version 8.7\n.target sm_103a\n.address_size 64\n.visible .entry e()\n{\n  ret;\n}\n"
  assert any("8.8 or higher" in e for e in ptx_check(bad_sm103))
  ok_sm103 = ".version 8.8\n.target sm_103a\n.address_size 64\n.visible .entry e()\n{\n  ret;\n}\n"
  assert ptx_check(ok_sm103) == []

  # Valid module-scope .extern .shared is NOT counted against the 48 KiB static limit alongside a 48 KiB static array
  ok_extern = """\
.version 7.8
.target sm_80
.address_size 64
.extern .shared .align 16 .b8 parakeet_dyn_smem[];
.visible .entry ok_dyn()
{
  .shared .align 16 .b8 parakeet_smem[49152];
  ret;
}
"""
  verify_ptx(ok_extern)


# ---------------------------------------------------------------------------
# 3. CuPyDriver sets CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES for direct PTX
# ---------------------------------------------------------------------------


def test_cuda_driver_sets_max_dynamic_smem_for_direct_ptx():
  """CuPyDriver.compile, compile_module, and launch configure CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES (8)
  for direct-PTX kernels with dynamic_smem_bytes > 0."""
  m_v, n_v, k_v = ir.Var("M", Int64), ir.Var("N", Int64), ir.Var("K", Int64)
  i_v, j_v, kk_v = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("k", Int64)
  ri_v, rk_v = ir.Var("ri", Int64), ir.Var("rk", Int64)
  cj_v, ck_v = ir.Var("cj", Int64), ir.Var("ck", Int64)
  a_buf = ir.Var("a", BufType(Float32))
  b_buf = ir.Var("b", BufType(Float32))
  c_buf = ir.Var("c", BufType(Float32))
  sh_a, sh_b = ir.Var("sh_a", BufType(Float32)), ir.Var("sh_b", BufType(Float32))
  sv_a, sv_b = ir.Var("sv_a", Float32), ir.Var("sv_b", Float32)
  acc_a, acc_b, res_v = ir.Var("acc_a", Float32), ir.Var("acc_b", Float32), ir.Var("res", Float32)
  prod_v = ir.Var("prod", Float32)

  st_a = ir.TileStage(
    buf=sh_a,
    shape=(m_v, k_v),
    index=(ri_v, rk_v),
    body=[],
    value=ir.Load(a_buf, ir.Prim("add", (ir.Prim("mul", (ri_v, k_v), Int64), rk_v), Int64)),
    scope=ir.Scope("sa"),
  )
  st_b = ir.TileStage(
    buf=sh_b,
    shape=(n_v, k_v),
    index=(cj_v, ck_v),
    body=[],
    value=ir.Load(b_buf, ir.Prim("add", (ir.Prim("mul", (ck_v, n_v), Int64), cj_v), Int64)),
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
    after=[ir.Store(c_buf, ir.Prim("add", (ir.Prim("mul", (i_v, n_v), Int64), j_v), Int64), res_v)],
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
  dyn_bytes = 64 * 1024
  plan = KernelPlan(
    loop=loop,
    scalars=[m_v, n_v, k_v],
    bufs=[a_buf, b_buf, c_buf],
    written={c_buf.uid},
    errors=[],
    source='extern "C" __global__ void parakeet_kernel() {}',
    extra={
      "tiled": {
        "bm": 64,
        "bn": 64,
        "bk": 32,
        "tm": 4,
        "tn": 4,
        "threads": 256,
        "dynamic_smem_bytes": dyn_bytes,
        "shape": [("v", "M"), ("v", "N")],
      }
    },
  )

  attr_calls: list[tuple[int, int, int]] = []
  launch_calls: list[tuple[tuple, tuple, int]] = []

  class _FakeCuFunc:
    def __init__(self, ptr: int):
      self.ptr = ptr

    def __call__(self, grid, block, args, *, shared_mem=0):
      launch_calls.append((grid, block, shared_mem))

  drv = object.__new__(CuPyDriver)
  drv.profile = TargetProfile.for_cuda_arch((8, 0))
  drv._ptx_arch = "sm_80"
  drv._ptx_version = "7.8"
  drv._cache_lock = threading.Lock()
  drv._compiled_cache = {}
  drv._effective_compiler = lambda: "ptx"
  drv.ptx_compiled_count = drv.nvrtc_compiled_count = drv.nvcc_compiled_count = 0
  drv.cp = SimpleNamespace(
    cuda=SimpleNamespace(driver=SimpleNamespace(funcSetAttribute=lambda p, a, v: attr_calls.append((p, a, v))))
  )
  fake_fn = _FakeCuFunc(0xCAFEBABE)
  loaded_ptx: list[str] = []

  def _fake_load(binary: bytes):
    loaded_ptx.append(binary.rstrip(b"\x00").decode("utf-8"))
    return SimpleNamespace(get_function=lambda _name: fake_fn)

  drv._load_binary_module = _fake_load

  # 1. compile() compiles via direct PTX and sets attribute 8 to the PTX kernel's exact dynamic SMEM
  fn = drv.compile(plan)
  assert fn is fake_fn
  assert plan.extra.get("compiled_by_ptx") is True
  assert loaded_ptx and ".extern .shared .align 16 .b8 parakeet_dyn_smem[];" in loaded_ptx[0]
  expected_ptx_smem = int(plan.extra["tiled"]["ptx_dynamic_smem_bytes"])
  assert 0 < expected_ptx_smem <= dyn_bytes
  assert (0xCAFEBABE, 8, expected_ptx_smem) in attr_calls

  # 2. launch() passes shared_mem=expected_ptx_smem (and cache hits preserve ptx_dynamic_smem_bytes)
  drv.launch(fn, plan, 4, [])
  assert launch_calls == [((4,), (256,), expected_ptx_smem)]
  plan_hit = replace(
    plan,
    compiled=None,
    extra={"tiled": {k: v for k, v in plan.extra["tiled"].items() if k != "ptx_dynamic_smem_bytes"}},
  )
  fn_hit = drv.compile(plan_hit)
  assert fn_hit is fake_fn
  assert plan_hit.extra["tiled"]["ptx_dynamic_smem_bytes"] == expected_ptx_smem

  # 3. compile_module() also sets attribute 8 for freshly loaded batched direct-PTX entries
  attr_calls.clear()
  drv._compiled_cache.clear()
  drv._smem_configured.clear()
  plan2 = replace(
    plan,
    compiled=None,
    extra={"tiled": {k: v for k, v in plan.extra["tiled"].items() if k != "ptx_dynamic_smem_bytes"}},
  )
  drv.compile_module([plan2])
  assert plan2.compiled is fake_fn
  assert plan2.extra.get("compiled_by_ptx") is True
  assert (0xCAFEBABE, 8, expected_ptx_smem) in attr_calls
