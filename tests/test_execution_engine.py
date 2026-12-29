"""Comprehensive tests for Parakeet's cohesive runtime ExecutionEngine and
its integration into out-of-core memory budgeting and 2-stream CUDA overlap."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager

import numpy as np
import pytest

import parakeet as par
import parakeet.api as par_api
from parakeet.backends import cuda as cuda_backend
from parakeet.backends.cuda import CudaDevice, override_cuda_mem_info
from parakeet.backends.cuda_overlap import OverlapStats, TwoStreamChunkPipeline
from parakeet.backends.cuda_rt import NativeCudaRuntime
from parakeet.backends.vendor_libs import (
  VendorCandidate,
  VendorOpKind,
  get_vendor_registry,
)
from parakeet.ndtypes import BufType, Float32, Int64
from parakeet.runtime import (
  CUBLASLT_WORKSPACE_BYTES,
  DEFAULT_MIN_OVERLAP_BYTES,
  ExecutionEngine,
  ExecutionMode,
  ExecutionPlan,
  PressureStep,
  VendorWorkspaceEstimate,
  build_shape_env,
  get_execution_engine,
)
from parakeet.syntax import ir
from parakeet.transforms import memory_budget as mb
from parakeet.transforms.memory_budget import FootprintReport


@pytest.fixture(autouse=True, scope="module")
def _restore_native_cuda_driver_after_mocks():
  """Restore ``libcuda.so`` driver hooks after mock-driver tests so subsequent
  real-GPU CUDA tests in the same pytest process never jump into GC'd mock
  ``CFUNCTYPE`` callbacks."""
  yield
  if sys.platform != "win32":
    NativeCudaRuntime(init_driver=False).restore_driver()
  CudaDevice._instance = None
  par_api._backends.pop("cuda", None)


@contextmanager
def _cuda_sim_session():
  old_sim = os.environ.get("PARAKEET_CUDA_SIMULATE")
  os.environ["PARAKEET_CUDA_SIMULATE"] = "1"
  par_api._backends.pop("cuda", None)
  CudaDevice._instance = None
  try:
    yield CudaDevice
  finally:
    if old_sim is None:
      os.environ.pop("PARAKEET_CUDA_SIMULATE", None)
    else:
      os.environ["PARAKEET_CUDA_SIMULATE"] = old_sim
    par_api._backends.pop("cuda", None)
    CudaDevice._instance = None


def _make_synthetic_cublaslt_fn(m: int, n: int, k: int) -> ir.Function:
  """Construct a minimal IR function containing a synthetic ``cublasLt`` RtCall."""
  v_a = ir.Var("a", BufType(Float32))
  v_b = ir.Var("b", BufType(Float32))
  v_c = ir.Var("c", BufType(Float32))
  v_rc = ir.Var("rc", Int64)
  call = ir.RtCall(
    "cublasLt",
    (v_c, v_a, v_b, ir.Const(m, Int64), ir.Const(n, Int64), ir.Const(k, Int64)),
    Int64,
  )
  return ir.Function(
    name="synth_cublaslt",
    params=[],
    body=[ir.Assign(v_rc, call)],
    results=[],
    scope=ir.Scope("fn"),
  )


# ---------------------------------------------------------------------------
# 1. Direct mode & vendor workspace accounting
# ---------------------------------------------------------------------------


def test_direct_mode_fits_in_budget_zero_eviction(monkeypatch):
  """When peak + vendor_workspace <= budget, ExecutionEngine selects DIRECT mode
  and run_with_vram_budget performs zero arena evictions."""
  engine = ExecutionEngine()
  report = FootprintReport(peak_bytes=8 * 1024, input_bytes=4 * 1024, peak_temp_bytes=4 * 1024, buffers=())
  plan = engine.plan(
    None,
    report,
    "cuda",
    budget_bytes=64 * 1024,
    free_vram_bytes=80 * 1024,
    total_vram_bytes=1024 * 1024,
  )
  assert isinstance(plan, ExecutionPlan)
  assert plan.mode is ExecutionMode.DIRECT
  assert plan.vendor_workspace_bytes == 0
  assert plan.effective_budget_bytes == 64 * 1024
  assert plan.chunk_size is None
  assert plan.chunk_shape is None
  assert plan.num_chunks == 1
  assert plan.overlap_enabled is False
  assert plan.overlap_reason == "fits_in_budget"
  assert plan.chunk_vendor_decisions == ()
  assert plan.pressure_history == ()
  assert engine.last_plan == plan

  # End-to-end auto_mode: zero arena eviction when workload fits in live VRAM
  evictions = [0]
  monkeypatch.setattr(mb, "_maybe_release_cuda_arenas", lambda _be: evictions.__setitem__(0, evictions[0] + 1) or 0)

  @par.jit
  def _scale(x):
    return x * np.float32(2.0) + np.float32(1.0)

  x = np.arange(512, dtype=np.float32)
  with override_cuda_mem_info(lambda: (1024 * 1024, 4 * 1024 * 1024)):
    got = mb.run_with_vram_budget(_scale, (x,), "c", auto_mode=True)

  np.testing.assert_allclose(got, x * np.float32(2.0) + np.float32(1.0))
  assert evictions[0] == 0
  last = get_execution_engine().last_plan
  assert last is not None
  assert last.mode is ExecutionMode.DIRECT
  assert last.overlap_reason == "fits_in_budget"


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_vendor_workspace_accounting_cublaslt_vs_elementwise_and_flags():
  """CUDA matmul reserves 32 MiB cuBLASLt workspace; elementwise ops, non-CUDA
  backends, fused non-native epilogues, and disabled config flags reserve 0."""
  engine = ExecutionEngine()
  assert engine.vendor_registry is get_vendor_registry()

  # Synthetic cublasLt RtCall
  fn_lt = _make_synthetic_cublaslt_fn(1024, 1024, 1024)
  est_cu = engine.estimate_vendor_workspace(fn_lt, "cuda")
  assert isinstance(est_cu, VendorWorkspaceEstimate)
  assert est_cu.workspace_bytes == CUBLASLT_WORKSPACE_BYTES == 32 * 1024 * 1024
  assert est_cu.matched_ops == 1
  assert len(est_cu.decisions) == 1
  assert est_cu.decisions[0].use_vendor is True
  assert est_cu.decisions[0].library == "cublasLt"

  # Non-CUDA backend reserves 0 cuBLASLt workspace
  est_cpu = engine.estimate_vendor_workspace(fn_lt, "cpu")
  assert est_cpu.workspace_bytes == 0

  # Config flags config.vendor_libs=False and config.blas=False disable workspace reservation
  with par.options(vendor_libs=False, blas=True):
    est_no_vlibs = engine.estimate_vendor_workspace(fn_lt, "cuda")
    assert est_no_vlibs.workspace_bytes == 0
    assert est_no_vlibs.matched_ops == 0

  with par.options(vendor_libs=True, blas=False):
    est_no_blas = engine.estimate_vendor_workspace(fn_lt, "cuda")
    assert est_no_blas.workspace_bytes == 0
    assert est_no_blas.matched_ops == 0

  # Real compiled CUDA IR: large matmul vs elementwise vs fused tanh epilogue
  with _cuda_sim_session():

    @par.jit(backend="cuda")
    def _mm(a, b):
      return a @ b

    @par.jit(backend="cuda")
    def _mm_bias(a, b, bias):
      return a @ b + bias

    @par.jit(backend="cuda")
    def _elem(x):
      return x * np.float32(3.0) - np.float32(1.0)

    @par.jit(backend="cuda")
    def _fused_tanh(a, b):
      return np.tanh(a @ b)

    a = np.ones((512, 512), dtype=np.float32)
    b = np.ones((512, 512), dtype=np.float32)
    bias = np.ones((512,), dtype=np.float32)

    # Pure float32 matmul now attaches float32_exact dense_gemm when blas=True -> 32 MiB workspace;
    # disabling blas skips dense_gemm -> 0 workspace on the compiled spec.
    spec_f32_blas, leaves_f32_blas, _ = _mm._prepare((a, b), {}, "cuda")
    env_f32_blas = build_shape_env(spec_f32_blas.function, leaves_f32_blas)
    assert (
      engine.estimate_vendor_workspace(spec_f32_blas, "cuda", env_f32_blas).workspace_bytes == CUBLASLT_WORKSPACE_BYTES
    )
    with par.options(blas=False):
      spec_simt, leaves_simt, _ = _mm._prepare((a, b), {}, "cuda")
      env_simt = build_shape_env(spec_simt.function, leaves_simt)
      assert engine.estimate_vendor_workspace(spec_simt, "cuda", env_simt).workspace_bytes == 0
    assert (
      engine.estimate_vendor_workspace(spec_simt.function, "cuda", env_simt).workspace_bytes == CUBLASLT_WORKSPACE_BYTES
    )

    # float32 matmul + bias attaches dense_gemm on CUDA -> compiled spec reserves 32 MiB cuBLASLt workspace!
    spec_mm, leaves_mm, _ = _mm_bias._prepare((a, b, bias), {}, "cuda")
    env_mm = build_shape_env(spec_mm.function, leaves_mm)
    est_mm = engine.estimate_vendor_workspace(spec_mm, "cuda", env_mm)
    assert est_mm.workspace_bytes == CUBLASLT_WORKSPACE_BYTES
    assert est_mm.matched_ops == 1

    # Direct vs chunked accounting: 3 MiB tensors fit in 40 MiB (3+32=35 <= 40),
    # but exceed 34 MiB (3+32=35 > 34) because of the 32 MiB cuBLASLt workspace!
    rep_mm = FootprintReport(
      peak_bytes=3 * 1024 * 1024, input_bytes=2 * 1024 * 1024, peak_temp_bytes=1024 * 1024, buffers=()
    )
    plan_fits = engine.plan(spec_mm, rep_mm, "cuda", budget_bytes=40 * 1024 * 1024, shape_env=env_mm)
    assert plan_fits.mode is ExecutionMode.DIRECT
    assert plan_fits.vendor_workspace_bytes == CUBLASLT_WORKSPACE_BYTES
    assert plan_fits.effective_budget_bytes == 40 * 1024 * 1024 - CUBLASLT_WORKSPACE_BYTES

    plan_exceeds = engine.plan(
      spec_mm,
      rep_mm,
      "cuda",
      budget_bytes=34 * 1024 * 1024,
      chunk_size=16,
      extent=512,
      chunk_peak_bytes=128 * 1024,
      shape_env=env_mm,
    )
    assert plan_exceeds.mode is not ExecutionMode.DIRECT

    spec_el, leaves_el, _ = _elem._prepare((a,), {}, "cuda")
    est_el = engine.estimate_vendor_workspace(spec_el, "cuda", build_shape_env(spec_el.function, leaves_el))
    assert est_el.workspace_bytes == 0
    assert est_el.matched_ops == 0

    @par.jit(backend="cuda")
    def _custom_semiring(a, b):
      return np.sum(np.abs(a[:, None, :] - b[None, :, :]), axis=-1)

    # Large FP32 tanh(a @ b) splits its nonlinear epilogue under blas=True (reserving 32 MiB cuBLASLt workspace),
    # whereas blas=False or a non-bilinear contraction stays a fused compiled tile (0 workspace).
    spec_th, leaves_th, _ = _fused_tanh._prepare((a, b), {}, "cuda")
    est_th = engine.estimate_vendor_workspace(spec_th, "cuda", build_shape_env(spec_th.function, leaves_th))
    assert est_th.workspace_bytes == CUBLASLT_WORKSPACE_BYTES
    assert est_th.matched_ops == 1

    with par.options(blas=False):
      spec_th_nb, leaves_th_nb, _ = _fused_tanh._prepare((a, b), {}, "cuda")
      est_th_nb = engine.estimate_vendor_workspace(
        spec_th_nb, "cuda", build_shape_env(spec_th_nb.function, leaves_th_nb)
      )
      assert est_th_nb.workspace_bytes == 0
      assert est_th_nb.matched_ops == 0

    spec_nb, leaves_nb, _ = _custom_semiring._prepare((a[:64, :32], b[:64, :32]), {}, "cuda")
    est_nb = engine.estimate_vendor_workspace(spec_nb, "cuda", build_shape_env(spec_nb.function, leaves_nb))
    assert est_nb.workspace_bytes == 0
    assert est_nb.matched_ops == 0


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_compiled_cuda_dense_gemm_32x32_fp16_reserves_32mib_workspace():
  """Codex P1 regression: a 32x32 float16 CUDA matmul whose compiled kernel attaches
  ``extra['tiled']['dense_gemm']`` MUST reserve the 32 MiB cuBLASLt workspace in both
  estimate_vendor_workspace() and plan() — and reject a 64 KiB budget — so planner and
  native CUDA runtime (parakeet_pool_lt) never disagree."""
  engine = ExecutionEngine()
  with _cuda_sim_session():

    @par.jit(backend="cuda")
    def _mm16(a, b):
      return a @ b

    a16 = np.ones((32, 32), dtype=np.float16)
    b16 = np.ones((32, 32), dtype=np.float16)

    with par.options(blas=True, vendor_libs=True, device_threshold=1):
      spec, leaves, _ = _mm16._prepare((a16, b16), {}, "cuda")
      tiled_metas = [
        k.device.extra["tiled"]
        for k in spec.module.kernels
        if k.device is not None and isinstance(k.device.extra.get("tiled"), dict)
      ]
      assert any(m.get("dense_gemm") is not None for m in tiled_metas), (
        f"expected compiled 32x32 float16 CUDA kernel to attach dense_gemm, got {tiled_metas}"
      )

      env = build_shape_env(spec.function, leaves)
      est = engine.estimate_vendor_workspace(spec, "cuda", env)
      assert est.workspace_bytes == CUBLASLT_WORKSPACE_BYTES
      assert est.matched_ops >= 1

      rep = mb.estimate_peak_footprint(spec.function, leaves)
      plan = engine.plan(spec, rep, "cuda", budget_bytes=64 * 1024, shape_env=env)
      assert plan.mode is not ExecutionMode.DIRECT
      assert plan.vendor_workspace_bytes == CUBLASLT_WORKSPACE_BYTES

      # Under a 64 KiB budget, 32 MiB cuBLASLt workspace cannot fit even after chunking
      with pytest.raises(MemoryError, match="workspace|budget"):
        mb.run_with_vram_budget(_mm16, (a16, b16), "cuda", budget_override=64 * 1024)

    # Disabling BLAS removes dense_gemm -> 0 vendor workspace -> 32x32 fp16 fits directly in 64 KiB
    @par.jit(backend="cuda")
    def _mm16_noblas(a, b):
      return a @ b

    with par.options(blas=False, device_threshold=1):
      spec_off, leaves_off, _ = _mm16_noblas._prepare((a16, b16), {}, "cuda")
      est_off = engine.estimate_vendor_workspace(spec_off, "cuda", build_shape_env(spec_off.function, leaves_off))
      assert est_off.workspace_bytes == 0
      got_off = mb.run_with_vram_budget(_mm16_noblas, (a16, b16), "cuda", budget_override=64 * 1024)
      np.testing.assert_allclose(got_off, (a16.astype(np.float32) @ b16.astype(np.float32)).astype(np.float16))


# ---------------------------------------------------------------------------
# 2. Late chunk-shape re-evaluation via VendorLibRegistry
# ---------------------------------------------------------------------------


def test_late_chunk_shape_reevaluation_via_vendor_registry():
  """Full GEMM (1024x256x256) selects cublasLt, whereas chunking M down to 8
  re-evaluates VendorLibRegistry on (8x256x256) and stays on compiled SIMT kernel."""
  engine = ExecutionEngine()
  full_cand = VendorCandidate(kind=VendorOpKind.GEMM, dtype="float32", m=1024, n=256, k=256)
  # Confirm full shape uses cublasLt via select()
  full_dec = engine.vendor_registry.select("cuda", full_cand)
  assert full_dec.use_vendor is True
  assert full_dec.library == "cublasLt"

  report = FootprintReport(
    peak_bytes=64 * 1024 * 1024,
    input_bytes=32 * 1024 * 1024,
    peak_temp_bytes=32 * 1024 * 1024,
    buffers=(),
  )

  # Tiny chunk M=8 -> launch-bound -> falls back to compiled SIMT kernel (0 vendor workspace!)
  plan_tiny = engine.plan(
    None,
    report,
    "cuda",
    budget_bytes=8 * 1024 * 1024,
    stream_mode="map",
    chunk_size=8,
    extent=1024,
    chunk_peak_bytes=512 * 1024,
    chunk_staging_bytes=512 * 1024,
    overlap_available=True,
    vendor_candidates=(full_cand,),
  )
  assert len(plan_tiny.chunk_vendor_decisions) == 1
  assert plan_tiny.chunk_vendor_decisions[0].use_vendor is False
  assert plan_tiny.vendor_workspace_bytes == 0
  assert plan_tiny.effective_budget_bytes == 8 * 1024 * 1024
  assert plan_tiny.mode is ExecutionMode.CHUNKED_2STREAM

  # Large chunk M=512 on (4096x2048x2048) -> still compute-bound -> keeps cublasLt & reserves 32 MiB!
  huge_cand = VendorCandidate(kind=VendorOpKind.GEMM, dtype="float32", m=4096, n=2048, k=2048)
  plan_large_chunk = engine.plan(
    None,
    report,
    "cuda",
    budget_bytes=128 * 1024 * 1024,
    stream_mode="map",
    chunk_size=512,
    extent=4096,
    chunk_peak_bytes=24 * 1024 * 1024,
    chunk_staging_bytes=24 * 1024 * 1024,
    overlap_available=True,
    vendor_candidates=(huge_cand,),
  )
  assert len(plan_large_chunk.chunk_vendor_decisions) == 1
  assert plan_large_chunk.chunk_vendor_decisions[0].use_vendor is True
  assert plan_large_chunk.chunk_vendor_decisions[0].library == "cublasLt"
  assert plan_large_chunk.vendor_workspace_bytes == CUBLASLT_WORKSPACE_BYTES
  assert plan_large_chunk.effective_budget_bytes == 128 * 1024 * 1024 - CUBLASLT_WORKSPACE_BYTES
  # 24 MiB live + 2 * 24 MiB staging + 32 MiB workspace = 104 MiB <= 128 MiB -> 2-stream enabled!
  assert plan_large_chunk.mode is ExecutionMode.CHUNKED_2STREAM


# ---------------------------------------------------------------------------
# 3. Roofline-gated 2-stream vs 1-stream selection, live-output accounting &
#    compute-vs-transfer overlap benefit gate
# ---------------------------------------------------------------------------


def test_roofline_gating_two_stream_vs_one_stream():
  """Verify every roofline gate controlling CHUNKED_2STREAM vs CHUNKED_1STREAM."""
  engine = ExecutionEngine()
  report = FootprintReport(
    peak_bytes=4 * 1024 * 1024, input_bytes=2 * 1024 * 1024, peak_temp_bytes=2 * 1024 * 1024, buffers=()
  )
  # 128 KiB live chunk + 2 * 128 KiB staging slots = 384 KiB <= 512 KiB budget
  base_kw = dict(
    budget_bytes=512 * 1024,
    chunk_size=64,
    extent=256,
    chunk_peak_bytes=128 * 1024,
    chunk_staging_bytes=128 * 1024,
    overlap_available=True,
  )

  # Independent multi-chunk CUDA map, reduce, fresh_merge scatter, concat -> CHUNKED_2STREAM
  for smode in ("map", "reduce", "scatter", "concat"):
    p = engine.plan(None, report, "cuda", stream_mode=smode, **base_kw)
    assert p.mode is ExecutionMode.CHUNKED_2STREAM
    assert p.overlap_enabled is True
    assert p.overlap_reason == "2stream_roofline_ok"
    assert p.num_chunks == 4

  # Sequential carry dependencies: scan, copy_chain/inplace scatter, explicit flag -> CHUNKED_1STREAM
  for smode, seq_flag in [
    ("scan", False),
    ("scatter_copy_chain", False),
    ("scatter_inplace", False),
    ("map", True),
  ]:
    p = engine.plan(None, report, "cuda", stream_mode=smode, has_sequential_chunk_dep=seq_flag, **base_kw)
    assert p.mode is ExecutionMode.CHUNKED_1STREAM
    assert p.overlap_enabled is False
    assert p.overlap_reason == "sequential_dependency"

  # config.cuda_overlap=False -> CHUNKED_1STREAM ("overlap_disabled")
  with par.options(cuda_overlap=False):
    p_cfg = engine.plan(None, report, "cuda", stream_mode="map", **base_kw)
    assert p_cfg.mode is ExecutionMode.CHUNKED_1STREAM
    assert p_cfg.overlap_reason == "overlap_disabled"

  p_ov_false = engine.plan(None, report, "cuda", stream_mode="map", overlap_config=False, **base_kw)
  assert p_ov_false.mode is ExecutionMode.CHUNKED_1STREAM
  assert p_ov_false.overlap_reason == "overlap_disabled"

  # Driver unavailable -> CHUNKED_1STREAM ("driver_unavailable")
  p_drv = engine.plan(None, report, "cuda", stream_mode="map", **{**base_kw, "overlap_available": False})
  assert p_drv.mode is ExecutionMode.CHUNKED_1STREAM
  assert p_drv.overlap_reason == "driver_unavailable"

  # Single chunk -> CHUNKED_1STREAM ("single_chunk")
  p_single = engine.plan(None, report, "cuda", stream_mode="map", **{**base_kw, "chunk_size": 256, "extent": 256})
  assert p_single.mode is ExecutionMode.CHUNKED_1STREAM
  assert p_single.overlap_reason == "single_chunk"

  # Non-CUDA backends -> CHUNKED_1STREAM ("non_cuda_backend")
  for be in ("c", "cpu", "metal", "multicore"):
    p_be = engine.plan(None, report, be, stream_mode="map", **base_kw)
    assert p_be.mode is ExecutionMode.CHUNKED_1STREAM
    assert p_be.overlap_reason == "non_cuda_backend"


def test_two_stream_accounts_for_live_output_buffer_during_copy():
  """Codex P1 regression: an equal-sized input+output map needs both double-buffered
  staging slots PLUS the live computed output during staging copy. When 4 buffers fit
  but 5+ do not, plan() MUST decline 2-stream and select CHUNKED_1STREAM."""
  engine = ExecutionEngine()
  # One equal-sized chunk: 64 KiB input + 64 KiB output = 128 KiB per slot (2 buffers)
  buf_b = 64 * 1024
  slot_b = 2 * buf_b  # 128 KiB
  report = FootprintReport(peak_bytes=16 * buf_b, input_bytes=8 * buf_b, peak_temp_bytes=8 * buf_b, buffers=())

  # Tight budget: 4 buffers (256 KiB) fit, 5 buffers (320 KiB) do NOT -> must decline 2-stream!
  p_4buf = engine.plan(
    None,
    report,
    "cuda",
    budget_bytes=4 * buf_b,
    stream_mode="map",
    chunk_size=64,
    extent=256,
    chunk_peak_bytes=slot_b,
    chunk_staging_bytes=slot_b,
    overlap_available=True,
  )
  assert p_4buf.mode is ExecutionMode.CHUNKED_1STREAM
  assert p_4buf.overlap_enabled is False
  assert p_4buf.overlap_reason == "insufficient_double_buffer_headroom"

  # Budget of 5 buffers (320 KiB) is still below conservative 2*slot + chunk_peak (384 KiB)
  p_5buf = engine.plan(
    None,
    report,
    "cuda",
    budget_bytes=5 * buf_b,
    stream_mode="map",
    chunk_size=64,
    extent=256,
    chunk_peak_bytes=slot_b,
    chunk_staging_bytes=slot_b,
    overlap_available=True,
  )
  assert p_5buf.mode is ExecutionMode.CHUNKED_1STREAM
  assert p_5buf.overlap_reason == "insufficient_double_buffer_headroom"

  # Budget of 6 buffers (384 KiB == chunk_peak + 2 * chunk_staging) admits 2-stream
  p_6buf = engine.plan(
    None,
    report,
    "cuda",
    budget_bytes=6 * buf_b,
    stream_mode="map",
    chunk_size=64,
    extent=256,
    chunk_peak_bytes=slot_b,
    chunk_staging_bytes=slot_b,
    overlap_available=True,
  )
  assert p_6buf.mode is ExecutionMode.CHUNKED_2STREAM
  assert p_6buf.overlap_enabled is True
  assert p_6buf.overlap_reason == "2stream_roofline_ok"
  assert p_6buf.estimated_peak_bytes == 6 * buf_b


def test_roofline_overlap_benefit_gate_zero_and_low_benefit():
  """Codex P2 regression: plan() must decline 2-stream when chunk_staging_bytes == 0
  ('zero_transfer_bytes') or when transfer/compute roofline shows negligible overlap
  benefit ('no_overlap_benefit'), even if double-buffered slots fit easily in VRAM."""
  engine = ExecutionEngine()
  report = FootprintReport(
    peak_bytes=4 * 1024 * 1024, input_bytes=2 * 1024 * 1024, peak_temp_bytes=2 * 1024 * 1024, buffers=()
  )

  # 1. Zero transfer bytes -> "zero_transfer_bytes"
  p_zero = engine.plan(
    None,
    report,
    "cuda",
    budget_bytes=2 * 1024 * 1024,
    stream_mode="map",
    chunk_size=64,
    extent=256,
    chunk_peak_bytes=128 * 1024,
    chunk_staging_bytes=0,
    overlap_available=True,
  )
  assert p_zero.mode is ExecutionMode.CHUNKED_1STREAM
  assert p_zero.overlap_enabled is False
  assert p_zero.overlap_reason == "zero_transfer_bytes"

  # 2. Transfer payload below DEFAULT_MIN_OVERLAP_BYTES (64 KiB) -> "no_overlap_benefit"
  p_small_xfer = engine.plan(
    None,
    report,
    "cuda",
    budget_bytes=2 * 1024 * 1024,
    stream_mode="map",
    chunk_size=64,
    extent=256,
    chunk_peak_bytes=16 * 1024,
    chunk_staging_bytes=16 * 1024,
    overlap_available=True,
  )
  assert p_small_xfer.mode is ExecutionMode.CHUNKED_1STREAM
  assert p_small_xfer.overlap_reason == "no_overlap_benefit"

  # 3. Trivial compute compared to PCIe transfer (compute_time_s < 0.05 * transfer_time_s)
  p_tiny_compute = engine.plan(
    None,
    report,
    "cuda",
    budget_bytes=4 * 1024 * 1024,
    stream_mode="map",
    chunk_size=64,
    extent=256,
    chunk_peak_bytes=256 * 1024,
    chunk_staging_bytes=256 * 1024,
    chunk_flops=1000,
    overlap_available=True,
  )
  assert p_tiny_compute.mode is ExecutionMode.CHUNKED_1STREAM
  assert p_tiny_compute.overlap_reason == "no_overlap_benefit"

  # 4. Overwhelmingly compute-bound (transfer_time_s < 0.05 * compute_time_s)
  p_huge_compute = engine.plan(
    None,
    report,
    "cuda",
    budget_bytes=4 * 1024 * 1024,
    stream_mode="map",
    chunk_size=64,
    extent=256,
    chunk_peak_bytes=DEFAULT_MIN_OVERLAP_BYTES,
    chunk_staging_bytes=DEFAULT_MIN_OVERLAP_BYTES,
    chunk_flops=10**12,
    overlap_available=True,
  )
  assert p_huge_compute.mode is ExecutionMode.CHUNKED_1STREAM
  assert p_huge_compute.overlap_reason == "no_overlap_benefit"


# ---------------------------------------------------------------------------
# 4. Smooth live-VRAM pressure degradation ladder & min-chunk OOM guard
# ---------------------------------------------------------------------------


def test_smooth_pressure_degradation_ladder():
  """Verify deterministic 3-step pressure ladder:
  0. Fits -> NONE
  1. Evict idle arenas suffices -> EVICT_IDLE_ARENAS (keeps 2-stream & chunk_size)
  2. Eviction insufficient for 2-stream, 1-stream fits -> DROP_TO_1STREAM (keeps chunk_size!)
  3. Even 1-stream exceeds live budget -> SHRINK_CHUNK (proportionally shrinks chunk_size)."""
  engine = ExecutionEngine()
  report = FootprintReport(
    peak_bytes=4 * 1024 * 1024, input_bytes=2 * 1024 * 1024, peak_temp_bytes=2 * 1024 * 1024, buffers=()
  )
  # 100 KiB live + 2 * 100 KiB staging = 300 KiB 2-stream peak; fits in 400 KiB budget
  plan_2s = engine.plan(
    None,
    report,
    "cuda",
    budget_bytes=400 * 1024,
    free_vram_bytes=500 * 1024,
    total_vram_bytes=4 * 1024 * 1024,
    stream_mode="map",
    chunk_size=128,
    extent=512,
    chunk_peak_bytes=100 * 1024,
    chunk_staging_bytes=100 * 1024,
    overlap_available=True,
  )
  assert plan_2s.mode is ExecutionMode.CHUNKED_2STREAM

  # Step 0: Sufficient free VRAM (400 KiB * 0.8 = 320 KiB >= 300 KiB needed) -> NONE
  evict_calls = [0]
  p0, step0 = engine.adapt_under_pressure(
    plan_2s,
    live_free_bytes=400 * 1024,
    chunk_peak_bytes=100 * 1024,
    chunk_staging_bytes=100 * 1024,
    current_chunk_size=128,
    evict_fn=lambda: evict_calls.__setitem__(0, evict_calls[0] + 1) or 0,
  )
  assert step0 is PressureStep.NONE
  assert p0 == plan_2s
  assert evict_calls[0] == 0

  # Step 1: Pressure hits (300 KiB * 0.8 = 240 KiB < 300 KiB), eviction frees to 400 KiB -> stays 2-stream!
  evict_calls[0] = 0
  p1, step1 = engine.adapt_under_pressure(
    plan_2s,
    live_free_bytes=300 * 1024,
    chunk_peak_bytes=100 * 1024,
    chunk_staging_bytes=100 * 1024,
    current_chunk_size=128,
    evict_fn=lambda: evict_calls.__setitem__(0, evict_calls[0] + 1) or 100 * 1024,
    requery_free_fn=lambda: 400 * 1024,
  )
  assert step1 is PressureStep.EVICT_IDLE_ARENAS
  assert evict_calls[0] == 1
  assert p1.mode is ExecutionMode.CHUNKED_2STREAM
  assert p1.overlap_enabled is True
  assert p1.chunk_size == 128
  assert p1.pressure_history == (PressureStep.EVICT_IDLE_ARENAS,)

  # Step 2: Eviction only reaches 150 KiB (budget = 120 KiB: < 300 KiB 2-stream, >= 100 KiB 1-stream)
  # -> drops to 1-stream WITHOUT shrinking chunk_size!
  evict_calls[0] = 0
  p2, step2 = engine.adapt_under_pressure(
    plan_2s,
    live_free_bytes=140 * 1024,
    chunk_peak_bytes=100 * 1024,
    chunk_staging_bytes=100 * 1024,
    current_chunk_size=128,
    evict_fn=lambda: evict_calls.__setitem__(0, evict_calls[0] + 1) or 10 * 1024,
    requery_free_fn=lambda: 150 * 1024,
  )
  assert step2 is PressureStep.DROP_TO_1STREAM
  assert evict_calls[0] == 1
  assert p2.mode is ExecutionMode.CHUNKED_1STREAM
  assert p2.overlap_enabled is False
  assert p2.chunk_size == 128  # chunk NOT shrunk!
  assert p2.pressure_history == (PressureStep.EVICT_IDLE_ARENAS, PressureStep.DROP_TO_1STREAM)

  # Step 3: Live free drops sharply to 40 KiB (budget = 32 KiB < 100 KiB 1-stream)
  # -> shrinks chunk_size proportionally (min(128//2=64, int(128 * 32/100)=40) = 40)
  p3, step3 = engine.adapt_under_pressure(
    p2,
    live_free_bytes=40 * 1024,
    chunk_peak_bytes=100 * 1024,
    chunk_staging_bytes=100 * 1024,
    current_chunk_size=128,
    min_chunk_size=4,
    evict_fn=lambda: 0,
    requery_free_fn=lambda: 40 * 1024,
  )
  assert step3 is PressureStep.SHRINK_CHUNK
  assert p3.mode is ExecutionMode.CHUNKED_1STREAM
  assert p3.chunk_size is not None
  assert 4 <= p3.chunk_size <= 41
  assert p3.estimated_peak_bytes <= 32 * 1024
  assert p3.pressure_history[-1] is PressureStep.SHRINK_CHUNK


def test_adapt_under_pressure_raises_memory_error_when_min_chunk_exceeds_budget():
  """Codex P1 regression: with 1,000 B free (800 B budget) and a 1-row chunk needing
  1,536 B, adapt_under_pressure() MUST raise MemoryError instead of returning an
  over-budget SHRINK_CHUNK plan."""
  engine = ExecutionEngine()
  report = FootprintReport(peak_bytes=64 * 1024, input_bytes=32 * 1024, peak_temp_bytes=32 * 1024, buffers=())
  plan_1row = engine.plan(
    None,
    report,
    "cuda",
    budget_bytes=2048,
    free_vram_bytes=2560,
    total_vram_bytes=64 * 1024,
    stream_mode="map",
    chunk_size=1,
    extent=16,
    chunk_peak_bytes=1536,
    chunk_staging_bytes=1536,
    overlap_available=False,
  )

  with pytest.raises(MemoryError, match="minimum chunk size"):
    engine.adapt_under_pressure(
      plan_1row,
      live_free_bytes=1000,
      chunk_peak_bytes=1536,
      chunk_staging_bytes=1536,
      current_chunk_size=1,
      min_chunk_size=1,
    )

  # Also verify custom estimate_chunk_peak_fn (e.g. fixed weights) raises MemoryError
  with pytest.raises(MemoryError, match="minimum chunk size"):
    engine.adapt_under_pressure(
      plan_1row,
      live_free_bytes=2000,  # live_budget = 1600 B
      chunk_peak_bytes=4096,
      chunk_staging_bytes=0,
      current_chunk_size=8,
      min_chunk_size=1,
      estimate_chunk_peak_fn=lambda sz: 2048 + sz * 256,  # even 1-row needs 2304 B > 1600 B!
    )


# ---------------------------------------------------------------------------
# 5. 2D tiled execution plan reporting
# ---------------------------------------------------------------------------


def test_2d_tiled_execution_plan_reports_chunk_shape_tiles_and_tile_peak(monkeypatch):
  """Codex P2 regression: 257x32 @ 32x259 matmul under 20 KiB budget executes 2D
  tiles; last_plan MUST accurately report chunk_shape=(c0, c1), total tile count
  num_chunks == tiles_executed (45), and single-tile peak <= 20 KiB."""
  tiles_seen: list[tuple[int, int]] = []
  orig_run_chunk = mb._run_chunk_direct

  def _spy_chunk(jfn, cargs, bname):
    tiles_seen.append((cargs[0].shape[0], cargs[1].shape[1]))
    return orig_run_chunk(jfn, cargs, bname)

  monkeypatch.setattr(mb, "_run_chunk_direct", _spy_chunk)

  @par.jit(backend="c")
  def _mm2d(a, b):
    return a @ b

  rng = np.random.default_rng(257)
  a = (rng.standard_normal((257, 32)) * 0.25).astype(np.float32)
  b = (rng.standard_normal((32, 259)) * 0.25).astype(np.float32)
  ref = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)

  budget = 20 * 1024
  got = mb.run_with_vram_budget(_mm2d, (a, b), "c", budget_override=budget)
  np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)

  plan = get_execution_engine().last_plan
  assert plan is not None
  assert plan.mode is ExecutionMode.CHUNKED_1STREAM
  assert plan.chunk_shape is not None and len(plan.chunk_shape) == 2
  c0, c1 = plan.chunk_shape
  assert c0 > 0 and c1 > 0
  assert plan.num_chunks == len(tiles_seen), (
    f"expected last_plan.num_chunks ({plan.num_chunks}) == actual tiles ({len(tiles_seen)})"
  )
  assert plan.num_chunks > 10
  assert plan.estimated_peak_bytes <= budget, (
    f"expected single-tile peak ({plan.estimated_peak_bytes}) <= budget ({budget})"
  )


# ---------------------------------------------------------------------------
# 6. End-to-end integration: Mock NativeCudaRuntime + TwoStreamChunkPipeline
#    through run_with_vram_budget
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_end_to_end_two_stream_map_and_reduce_through_run_with_vram_budget(monkeypatch):
  """End-to-end integration test driving real TwoStreamChunkPipeline + mock
  NativeCudaRuntime through run_with_vram_budget for chunked map, chunked reduce,
  sequential scan/scatter gating, mid-stream live-VRAM fallback, and zero leaks."""
  from tests.test_cuda_two_stream_overlap import _MockCudaOverlapDriver

  rt = NativeCudaRuntime(init_driver=False)
  drv = _MockCudaOverlapDriver(rt)
  created_pipes: list[TwoStreamChunkPipeline] = []

  def _make_mock_pipe(**kwargs):
    pipe = TwoStreamChunkPipeline(rt, **kwargs)
    created_pipes.append(pipe)
    return pipe

  with _cuda_sim_session():
    monkeypatch.setattr(cuda_backend, "cuda_overlap_available", lambda: bool(par.config.cuda_overlap))
    monkeypatch.setattr(cuda_backend, "create_two_stream_pipeline", _make_mock_pipe)

    @par.jit(backend="cuda")
    def _chunked_map(x):
      return x * np.float32(2.5) - np.float32(0.75)

    @par.jit(backend="cuda")
    def _chunked_map_pair(x):
      return x + np.float32(1.0), x * x

    @par.jit(backend="cuda")
    def _chunked_red_vec(x):
      return np.sum(x * x, axis=0)

    @par.jit(backend="cuda")
    def _chunked_red_scalar(x):
      return np.sum(x * np.float32(3.0))

    @par.jit(backend="cuda")
    def _chunked_red_mean(x):
      return np.mean(x, axis=0)

    @par.jit(backend="cuda")
    def _chunked_scan(x):
      return np.cumsum(x)

    rng = np.random.default_rng(2026)

    # --- 1. Overlapped 2-stream chunked map (1 MiB input -> chunks >= 64 KiB, uneven tail!) ---
    x_map = rng.standard_normal((2000, 64)).astype(np.float32)  # ~500 KiB in, ~1000 KiB total
    ref_map = x_map * np.float32(2.5) - np.float32(0.75)
    drv.trace.clear()
    # 512 KiB budget -> 1/3 ~ 170 KiB chunk_peak (~85 KiB in + 85 KiB out >= 64 KiB) -> 2-stream!
    got_map = mb.run_with_vram_budget(_chunked_map, (x_map,), "cuda", budget_override=512 * 1024)
    np.testing.assert_allclose(got_map, ref_map, rtol=1e-6, atol=1e-6)

    engine = get_execution_engine()
    plan_map = engine.last_plan
    stats_map = engine.last_overlap_stats
    assert plan_map is not None
    assert plan_map.mode is ExecutionMode.CHUNKED_2STREAM
    assert plan_map.overlap_enabled is True
    assert plan_map.overlap_reason == "2stream_roofline_ok"
    assert plan_map.num_chunks >= 3
    assert isinstance(stats_map, OverlapStats)
    assert stats_map.chunks_overlapped == plan_map.num_chunks
    assert stats_map.chunks_serial_fallback == 0
    assert stats_map.h2d_async_count >= plan_map.num_chunks
    assert stats_map.dtoh_async_count >= plan_map.num_chunks
    assert stats_map.event_waits == 2 * plan_map.num_chunks

    # Prove from recorded native C trace that H2D(i+1) on copy_stream is enqueued BEFORE
    # D2H(i) and BEFORE compute_stream synchronizes (true overlapped H2D / Compute / D2H!)
    pipe0 = created_pipes[-1]
    assert pipe0.closed is True
    dtoh_entries = [(idx, s) for idx, (op, s, _) in enumerate(drv.trace) if op == "dtoh_async"]
    assert len(dtoh_entries) == plan_map.num_chunks
    copy_s = dtoh_entries[0][1]
    h2d_copy_indices = [idx for idx, (op, s, _) in enumerate(drv.trace) if op == "htod_async" and s == copy_s]
    dtoh_indices = [idx for idx, _ in dtoh_entries]
    comp_sync_indices = [idx for idx, (op, s, _) in enumerate(drv.trace) if op == "stream_sync" and s != copy_s]
    wait_ops = [t for t in drv.trace if t[0] == "stream_wait_event"]
    assert len(h2d_copy_indices) == plan_map.num_chunks
    assert len(wait_ops) == 2 * plan_map.num_chunks
    for i in range(plan_map.num_chunks - 1):
      assert h2d_copy_indices[i + 1] < dtoh_indices[i], (
        f"expected H2D({i + 1}) before D2H({i}) on copy_stream: {h2d_copy_indices}, {dtoh_indices}"
      )
      assert all(cs > h2d_copy_indices[i + 1] for cs in comp_sync_indices)
    drv.assert_zero_leaks()

    # --- 2. Overlapped 2-stream multi-output tuple map ---
    got_p0, got_p1 = mb.run_with_vram_budget(_chunked_map_pair, (x_map,), "cuda", budget_override=640 * 1024)
    np.testing.assert_allclose(got_p0, x_map + np.float32(1.0), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(got_p1, x_map * x_map, rtol=1e-6, atol=1e-6)
    assert engine.last_plan is not None and engine.last_plan.mode is ExecutionMode.CHUNKED_2STREAM
    assert engine.last_overlap_stats is not None and engine.last_overlap_stats.chunks_overlapped >= 3
    drv.assert_zero_leaks()

    # --- 3. Overlapped 2-stream vector reduction, scalar reduction, and weighted mean ---
    got_red_vec = mb.run_with_vram_budget(_chunked_red_vec, (x_map,), "cuda", budget_override=384 * 1024)
    np.testing.assert_allclose(got_red_vec, np.sum(x_map * x_map, axis=0), rtol=1e-4, atol=1e-4)
    assert engine.last_plan is not None and engine.last_plan.mode is ExecutionMode.CHUNKED_2STREAM
    assert engine.last_overlap_stats is not None and engine.last_overlap_stats.chunks_overlapped >= 3
    drv.assert_zero_leaks()

    x_1d = rng.standard_normal(131072).astype(np.float32)  # 512 KiB
    got_red_sc = mb.run_with_vram_budget(_chunked_red_scalar, (x_1d,), "cuda", budget_override=384 * 1024)
    np.testing.assert_allclose(float(got_red_sc), float(np.sum(x_1d * np.float32(3.0))), rtol=1e-4, atol=1e-4)
    assert engine.last_plan is not None and engine.last_plan.mode is ExecutionMode.CHUNKED_2STREAM
    assert engine.last_overlap_stats is not None and engine.last_overlap_stats.chunks_overlapped >= 3
    drv.assert_zero_leaks()

    got_mean = mb.run_with_vram_budget(_chunked_red_mean, (x_map,), "cuda", budget_override=384 * 1024)
    np.testing.assert_allclose(got_mean, np.mean(x_map, axis=0), rtol=1e-5, atol=1e-5)
    assert engine.last_plan is not None and engine.last_plan.mode is ExecutionMode.CHUNKED_2STREAM
    assert engine.last_overlap_stats is not None and engine.last_overlap_stats.chunks_overlapped >= 3
    drv.assert_zero_leaks()

    # --- 4. Sequential prefix scan & copy-chained scatter MUST stay on CHUNKED_1STREAM ---
    x_scan = rng.standard_normal(4096).astype(np.float32)
    pipes_before_scan = len(created_pipes)
    got_scan = mb.run_with_vram_budget(_chunked_scan, (x_scan,), "cuda", budget_override=8 * 1024)
    np.testing.assert_allclose(got_scan, np.cumsum(x_scan), rtol=1e-4, atol=1e-4)
    assert engine.last_plan is not None
    assert engine.last_plan.mode is ExecutionMode.CHUNKED_1STREAM
    assert engine.last_plan.overlap_reason == "sequential_dependency"
    assert len(created_pipes) == pipes_before_scan
    drv.assert_zero_leaks()

    @par.jit(backend="cuda")
    def _copy_chain_scatter(target, idx, vals):
      out = np.copy(target)
      np.add.at(out, idx, vals)
      return out

    tgt_sc = np.zeros(32, dtype=np.float32)
    idx_sc = rng.integers(0, 32, size=2048, dtype=np.int64)
    vals_sc = rng.standard_normal(2048).astype(np.float32)
    ref_sc = np.zeros(32, dtype=np.float32)
    np.add.at(ref_sc, idx_sc, vals_sc)
    pipes_before_sc = len(created_pipes)
    got_sc = mb.run_with_vram_budget(_copy_chain_scatter, (tgt_sc, idx_sc, vals_sc), "cuda", budget_override=8 * 1024)
    np.testing.assert_allclose(got_sc, ref_sc, rtol=1e-4, atol=1e-4)
    assert engine.last_plan is not None
    assert engine.last_plan.mode is ExecutionMode.CHUNKED_1STREAM
    assert engine.last_plan.overlap_reason == "sequential_dependency"
    assert len(created_pipes) == pipes_before_sc
    drv.assert_zero_leaks()

    # --- 5. Mid-stream live-VRAM drop during 2-stream auto_mode degrades cleanly ---
    live_queries = [0]

    def _dropping_vram():
      live_queries[0] += 1
      # Start with 640 KiB free (512 KiB budget -> 2-stream chunks), then drop to 200 KiB free mid-stream
      if live_queries[0] <= 3:
        return (640 * 1024, 4 * 1024 * 1024)
      return (200 * 1024, 4 * 1024 * 1024)

    with override_cuda_mem_info(_dropping_vram):
      got_drop = mb.run_with_vram_budget(_chunked_map, (x_map,), "cuda", auto_mode=True)

    np.testing.assert_allclose(got_drop, ref_map, rtol=1e-6, atol=1e-6)
    assert engine.last_plan is not None
    assert engine.last_plan.mode is ExecutionMode.CHUNKED_1STREAM
    assert any(
      step in (PressureStep.DROP_TO_1STREAM, PressureStep.SHRINK_CHUNK) for step in engine.last_plan.pressure_history
    )
    drv.assert_zero_leaks()


def test_engine_singleton_effective_budget_bounds_and_no_legacy_prefix():
  """Verify get_execution_engine() singleton, effective_budget_bytes >= 1 floor,
  and that parakeet.runtime introduces zero ``pk_`` prefixed symbols."""
  import parakeet.runtime as rt_pkg
  import parakeet.runtime.engine as rt_engine

  assert get_execution_engine() is get_execution_engine()
  for mod in (rt_pkg, rt_engine):
    bad = [name for name in dir(mod) if name.startswith("pk_")]
    assert bad == [], f"unexpected pk_ symbols in {mod.__name__}: {bad}"

  engine = ExecutionEngine()
  report = FootprintReport(peak_bytes=64 * 1024, input_bytes=32 * 1024, peak_temp_bytes=32 * 1024, buffers=())
  huge_cand = VendorCandidate(kind=VendorOpKind.GEMM, dtype="float32", m=2048, n=2048, k=2048)
  plan = engine.plan(
    None,
    report,
    "cuda",
    budget_bytes=16 * 1024 * 1024,  # smaller than 32 MiB cuBLASLt workspace!
    stream_mode="map",
    chunk_size=1024,
    extent=2048,
    chunk_peak_bytes=8 * 1024 * 1024,
    chunk_staging_bytes=8 * 1024 * 1024,
    overlap_available=True,
    vendor_candidates=(huge_cand,),
  )
  assert plan.vendor_workspace_bytes == CUBLASLT_WORKSPACE_BYTES
  assert plan.effective_budget_bytes == 1
  assert plan.mode is ExecutionMode.CHUNKED_1STREAM
  assert plan.overlap_reason == "insufficient_double_buffer_headroom"


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_live_vram_pressure_shrink_respects_vendor_workspace_in_fp16_cuda_matmul(monkeypatch):
  """Codex Round-2 P1 regression: in simulated CUDA FP16 matmul with a 32 MiB cuBLASLt
  workspace reservation, when live free VRAM drops so remaining headroom after the
  32 MiB workspace is only 16 KiB, every subsequent launched chunk MUST strictly fit
  within ``live_budget - 32 MiB`` (never recomputed against the gross 32 MiB + 16 KiB budget!)."""
  ws = CUBLASLT_WORKSPACE_BYTES
  chunks_seen: list[int] = []
  chunk_peaks: list[int] = []
  orig_run_chunk = mb._run_chunk_direct

  with _cuda_sim_session():

    @par.jit(backend="cuda")
    def _mm16_stream(a, b):
      return a @ b

    rng = np.random.default_rng(1450)
    a16 = (rng.standard_normal((512, 32)) * 0.25).astype(np.float16)
    b16 = (rng.standard_normal((32, 32)) * 0.25).astype(np.float16)
    ref = (a16.astype(np.float32) @ b16.astype(np.float32)).astype(np.float16)

    with par.options(blas=True, vendor_libs=True, device_threshold=1):
      spec, _, _ = _mm16_stream._prepare((a16, b16), {}, "cuda")

      def _spy_chunk(jfn, cargs, bname):
        chunks_seen.append(int(cargs[0].shape[0]))
        chunk_peaks.append(mb.estimate_peak_footprint(spec.function, list(cargs)).peak_bytes)
        return orig_run_chunk(jfn, cargs, bname)

      monkeypatch.setattr(mb, "_run_chunk_direct", _spy_chunk)

      # Initial live_budget = 32 MiB + 48 KiB (free = budget / 0.80);
      # after chunk 0 launches, live_budget drops to 32 MiB + 16 KiB!
      init_budget = ws + 48 * 1024
      drop_budget = ws + 16 * 1024
      init_free = int(init_budget / 0.80) + 1
      drop_free = int(drop_budget / 0.80) + 1
      total_vram = ws + 64 * 1024 * 1024

      def _fake_mem_info():
        if len(chunks_seen) == 0:
          return (init_free, total_vram)
        return (drop_free, total_vram)

      with override_cuda_mem_info(_fake_mem_info):
        got = mb.run_with_vram_budget(_mm16_stream, (a16, b16), "cuda", auto_mode=True)

  np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)
  assert sum(chunks_seen) == 512
  assert len(chunks_seen) >= 4
  assert chunks_seen[0] > chunks_seen[1], f"expected chunk shrink under pressure, got {chunks_seen}"
  assert chunk_peaks[0] <= 48 * 1024
  for idx, pk in enumerate(chunk_peaks[1:], start=1):
    assert pk <= 16 * 1024, (
      f"chunk {idx} ({chunks_seen[idx]} rows) peak {pk} B exceeded 16 KiB post-workspace headroom!"
    )


def test_2d_tiled_last_plan_updates_on_mid_row_live_vram_shrink(monkeypatch):
  """Codex Round-2 P2 regression: when live VRAM drops from 20 KiB to 2 KiB mid-2D-execution,
  last_plan MUST update chunk_shape, budget_bytes, estimated_peak_bytes, pressure_history,
  and num_chunks to match the actual executed tiles."""
  tiles_seen: list[tuple[int, int]] = []
  orig_run_chunk = mb._run_chunk_direct

  def _spy_chunk(jfn, cargs, bname):
    tiles_seen.append((int(cargs[0].shape[0]), int(cargs[1].shape[1])))
    return orig_run_chunk(jfn, cargs, bname)

  monkeypatch.setattr(mb, "_run_chunk_direct", _spy_chunk)

  @par.jit(backend="c")
  def _mm2d_shrink(a, b):
    return a @ b

  rng = np.random.default_rng(2048)
  a = (rng.standard_normal((257, 32)) * 0.25).astype(np.float32)
  b = (rng.standard_normal((32, 259)) * 0.25).astype(np.float32)
  ref = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)

  # Start at 20 KiB budget (25 KiB free), drop after tile 0 to 2 KiB budget (2.5 KiB free)
  def _fake_2d_mem_info():
    if len(tiles_seen) == 0:
      return (25 * 1024, 1024 * 1024)
    return (2560, 1024 * 1024)

  with override_cuda_mem_info(_fake_2d_mem_info):
    got = mb.run_with_vram_budget(_mm2d_shrink, (a, b), "c", auto_mode=True)

  np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)
  plan = get_execution_engine().last_plan
  assert plan is not None
  assert plan.budget_bytes == 2048
  assert plan.chunk_shape is not None and len(plan.chunk_shape) == 2
  assert plan.chunk_shape[0] < tiles_seen[0][0]
  assert plan.chunk_shape[1] < tiles_seen[0][1]
  assert plan.estimated_peak_bytes <= 2048
  assert plan.num_chunks == len(tiles_seen)
  assert plan.num_chunks > 100
  assert PressureStep.SHRINK_CHUNK in plan.pressure_history


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_compiled_cuda_gemm_chunk_vendor_reevaluation_and_nonzero_chunk_flops():
  """Codex Round-2 P2 regression: for a compiled CUDA GEMM specialization with dense_gemm
  attached, plan() must still extract chunk-shape VendorCandidates to re-evaluate
  VendorLibRegistry on chunk dims and derive nonzero chunk_flops for roofline gating,
  while keeping the 32 MiB cuBLASLt workspace reservation."""
  engine = ExecutionEngine()
  with _cuda_sim_session():

    @par.jit(backend="cuda")
    def _mm16_plan(a, b):
      return a @ b

    a16 = np.ones((512, 256), dtype=np.float16)
    b16 = np.ones((256, 256), dtype=np.float16)

    with par.options(blas=True, vendor_libs=True, device_threshold=1):
      spec, leaves, _ = _mm16_plan._prepare((a16, b16), {}, "cuda")
      full_env = build_shape_env(spec.function, leaves)
      chunk_a = a16[:8, :]
      chunk_env = build_shape_env(spec.function, [chunk_a, b16])
      rep = mb.estimate_peak_footprint(spec.function, leaves)

      # Tiny 8-row chunk -> VendorLibRegistry re-evaluated on (8x256x256) says compiled SIMT,
      # chunk_flops == 2 * 8 * 256 * 256 (nonzero!), yet 32 MiB workspace still reserved for compiled dense_gemm!
      plan_small = engine.plan(
        spec,
        rep,
        "cuda",
        budget_bytes=64 * 1024 * 1024,
        stream_mode="map",
        chunk_size=8,
        extent=512,
        chunk_peak_bytes=256 * 1024,
        chunk_staging_bytes=256 * 1024,
        overlap_available=True,
        shape_env=full_env,
        chunk_shape_env=chunk_env,
      )
      assert plan_small.vendor_workspace_bytes == CUBLASLT_WORKSPACE_BYTES
      assert len(plan_small.chunk_vendor_decisions) == 1
      assert plan_small.chunk_vendor_decisions[0].use_vendor is False
      assert plan_small.chunk_flops == 2 * 8 * 256 * 256

      # Large 512x512x512 chunk -> re-evaluated decision selects cublasLt and derives exact FLOPs!
      big_a = np.ones((512, 512), dtype=np.float16)
      big_b = np.ones((512, 512), dtype=np.float16)
      big_chunk_env = build_shape_env(spec.function, [big_a, big_b])
      plan_big = engine.plan(
        spec,
        rep,
        "cuda",
        budget_bytes=128 * 1024 * 1024,
        stream_mode="map",
        chunk_size=512,
        extent=2048,
        chunk_peak_bytes=2 * 1024 * 1024,
        chunk_staging_bytes=2 * 1024 * 1024,
        overlap_available=True,
        shape_env=full_env,
        chunk_shape_env=big_chunk_env,
      )
      assert plan_big.vendor_workspace_bytes == CUBLASLT_WORKSPACE_BYTES
      assert len(plan_big.chunk_vendor_decisions) == 1
      assert plan_big.chunk_vendor_decisions[0].use_vendor is True
      assert plan_big.chunk_flops == 2 * 512 * 512 * 512


@pytest.mark.skipif(sys.platform == "win32", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_two_stream_pressure_handoff_remeasures_chunk_instead_of_collapsing_to_one_row(monkeypatch):
  """Regression test for two-stream -> 1-stream pressure handoff: when live VRAM
  drops mid-stream and aborts the 2-stream pipeline, the 1-stream handoff must
  remeasure the shrunken candidate chunk instead of reusing the initial large
  2-stream chunk footprint (avoiding collapse from e.g. 1543 -> 42 -> 1 row when
  ~21 rows fit the remaining budget)."""
  from tests.test_cuda_two_stream_overlap import _MockCudaOverlapDriver

  rt = NativeCudaRuntime(init_driver=False)
  drv = _MockCudaOverlapDriver(rt)
  created_pipes: list[TwoStreamChunkPipeline] = []

  def _make_pipe(**kw):
    p = TwoStreamChunkPipeline(rt, **kw)
    created_pipes.append(p)
    return p

  with _cuda_sim_session():
    monkeypatch.setattr(cuda_backend, "cuda_overlap_available", lambda: bool(par.config.cuda_overlap))
    monkeypatch.setattr(cuda_backend, "create_two_stream_pipeline", _make_pipe)

    @par.jit(backend="cuda")
    def _mm_2s_drop(a, b):
      return a @ b

    launched_rows: list[int] = []
    orig_run_chunk = mb._run_chunk_direct

    def _spy_run_chunk(jfn, args, backend_name):
      launched_rows.append(int(args[0].shape[0]))
      return orig_run_chunk(jfn, args, backend_name)

    monkeypatch.setattr(mb, "_run_chunk_direct", _spy_run_chunk)

    rng = np.random.default_rng(777)
    a = (rng.standard_normal((2000, 32)) * 0.25).astype(np.float32)
    b = (rng.standard_normal((32, 32)) * 0.25).astype(np.float32)
    ref = a @ b

    # Start with generous free VRAM for 2-stream chunks (~320 KiB budget), then drop sharply
    # to 10 KiB free (8 KiB budget) on the first post-chunk check and stay at 10 KiB free.
    queries = [0]

    def _dropping_vram():
      queries[0] += 1
      if queries[0] <= 2:
        return (400 * 1024, 4 * 1024 * 1024)
      return (10 * 1024, 4 * 1024 * 1024)

    with par.options(blas=False, vendor_libs=False, cuda_overlap=True), override_cuda_mem_info(_dropping_vram):
      got = mb.run_with_vram_budget(_mm_2s_drop, (a, b), "cuda", auto_mode=True)

    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)
    # Must have actually started in 2-stream mode and aborted to 1-stream on pressure drop
    assert len(created_pipes) == 1, f"expected 2-stream pipeline to run first, got {len(created_pipes)}"
    # After the 2-stream abort, 1-stream chunks must fit >1 row, NOT collapse to 1 row!
    assert len(launched_rows) >= 2
    post_abort_non_tail = launched_rows[1:-1]
    assert post_abort_non_tail, f"expected post-abort chunks, got {launched_rows}"
    assert min(post_abort_non_tail) > 1, (
      f"two-stream handoff collapsed chunks to 1 row instead of remeasuring: {launched_rows[:12]}"
    )
    plan = get_execution_engine().last_plan
    assert plan is not None
    assert plan.mode is ExecutionMode.CHUNKED_1STREAM
    assert PressureStep.DROP_TO_1STREAM in plan.pressure_history
    assert plan.chunk_size is not None and plan.chunk_size > 1
    assert plan.estimated_peak_bytes <= 8192
    drv.assert_zero_leaks()


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_compiled_cuda_float32_matmul_without_dense_gemm_reserves_zero_workspace():
  """Regression test: when a compiled CUDA float32 matmul emits no ``dense_gemm``
  descriptor (e.g. ``blas=False`` or SIMT-compiled chunk), ``ExecutionEngine.plan``
  must reserve 0 bytes of vendor workspace instead of adding a phantom 32 MiB
  cuBLASLt reservation from the advisory cost model."""
  with _cuda_sim_session():

    @par.jit(backend="cuda")
    def _mm_f32_3mib(a, b):
      return a @ b

    rng = np.random.default_rng(314)
    a = (rng.standard_normal((1024, 512)) * 0.1).astype(np.float32)
    b = (rng.standard_normal((512, 512)) * 0.1).astype(np.float32)
    ref = a @ b

    # blas=False on CUDA simulator (no dense_gemm attached for compiled SIMT float32 kernel):
    # must chunk into ~261-row chunks with 0 vendor ws under 3 MiB!
    with par.options(blas=False, vendor_libs=True, device_threshold=1):
      got = mb.run_with_vram_budget(_mm_f32_3mib, (a, b), "cuda", budget_override=3 * 1024 * 1024)

    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)
    plan = get_execution_engine().last_plan
    assert plan is not None
    assert plan.mode is ExecutionMode.CHUNKED_1STREAM
    assert plan.vendor_workspace_bytes == 0
    assert plan.estimated_peak_bytes <= 3 * 1024 * 1024


def test_warm_direct_cache_hit_refreshes_last_plan_after_chunked_call(monkeypatch):
  """Regression test: calling the same JIT function on 16 -> 16,384 -> 16 elements
  must refresh ``ExecutionEngine.last_plan`` to DIRECT (num_chunks=1) on the final
  warm cache hit without re-running ``estimate_peak_footprint``."""
  est_calls = [0]
  orig_est = mb.estimate_peak_footprint

  def _counting_est(*args, **kwargs):
    est_calls[0] += 1
    return orig_est(*args, **kwargs)

  monkeypatch.setattr(mb, "estimate_peak_footprint", _counting_est)

  @par.jit
  def _scale_warm(x):
    return x * np.float32(3.0)

  x_small = np.arange(16, dtype=np.float32)
  x_big = np.arange(16384, dtype=np.float32)

  # 64 KiB free -> ~52 KiB auto budget: 16 elems fits DIRECT; 16,384 elems (128 KiB) chunks!
  with override_cuda_mem_info(lambda: (65536, 1048576)):
    got1 = mb.run_with_vram_budget(_scale_warm, (x_small,), "c", auto_mode=True)
    np.testing.assert_allclose(got1, x_small * np.float32(3.0))
    plan1 = get_execution_engine().last_plan
    assert plan1 is not None and plan1.mode is ExecutionMode.DIRECT and plan1.num_chunks == 1

    got2 = mb.run_with_vram_budget(_scale_warm, (x_big,), "c", auto_mode=True)
    np.testing.assert_allclose(got2, x_big * np.float32(3.0))
    plan2 = get_execution_engine().last_plan
    assert plan2 is not None and plan2.mode is ExecutionMode.CHUNKED_1STREAM and plan2.num_chunks > 1

    est_before_warm = est_calls[0]
    got3 = mb.run_with_vram_budget(_scale_warm, (x_small,), "c", auto_mode=True)
    np.testing.assert_allclose(got3, x_small * np.float32(3.0))
    # Warm cache hit must NOT re-walk IR, yet must refresh last_plan back to DIRECT!
    assert est_calls[0] == est_before_warm
    plan3 = get_execution_engine().last_plan
    assert plan3 is not None
    assert plan3.mode is ExecutionMode.DIRECT
    assert plan3.num_chunks == 1
    assert plan3.chunk_size is None


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_public_cuda_jit_warm_direct_refreshes_last_plan_after_chunked_call(monkeypatch):
  """Regression test: calling the public ``@par.jit(backend="cuda")`` decorator
  with 16 -> 16,384 -> 16 float32 elements under simulated 64 KiB free VRAM and
  ``memory_budget="auto"`` must refresh ``get_execution_engine().last_plan`` back
  to DIRECT on the final warm MRU cache hit without re-estimating IR footprint."""
  est_calls = [0]
  orig_est = mb.estimate_peak_footprint

  def _counting_est(*args, **kwargs):
    est_calls[0] += 1
    return orig_est(*args, **kwargs)

  monkeypatch.setattr(mb, "estimate_peak_footprint", _counting_est)

  with _cuda_sim_session():

    @par.jit(backend="cuda")
    def _double_cuda(x):
      return x + x

    x_small = np.arange(16, dtype=np.float32)
    x_big = np.arange(16384, dtype=np.float32)

    with par.options(memory_budget="auto", device_threshold=1), override_cuda_mem_info(lambda: (65536, 1048576)):
      got1 = _double_cuda(x_small)
      np.testing.assert_allclose(got1, x_small * np.float32(2.0))
      plan1 = get_execution_engine().last_plan
      assert plan1 is not None and plan1.mode is ExecutionMode.DIRECT and plan1.num_chunks == 1

      got2 = _double_cuda(x_big)
      np.testing.assert_allclose(got2, x_big * np.float32(2.0))
      plan2 = get_execution_engine().last_plan
      assert plan2 is not None and plan2.mode is ExecutionMode.CHUNKED_1STREAM and plan2.num_chunks > 1

      est_before_warm = est_calls[0]
      got3 = _double_cuda(x_small)
      np.testing.assert_allclose(got3, x_small * np.float32(2.0))
      assert est_calls[0] == est_before_warm
      plan3 = get_execution_engine().last_plan
      assert plan3 is not None
      assert plan3.mode is ExecutionMode.DIRECT
      assert plan3.num_chunks == 1
      assert plan3.chunk_size is None


def test_clear_cache_removes_both_parakeet_and_legacy_pk_files(tmp_path, monkeypatch):
  """Regression test: ``parakeet.clear_cache()`` removes user-namespace artifacts
  and legacy flat ``parakeet_*``/``pk_*`` files while preserving ``core/`` unless
  ``include_core=True``."""
  from parakeet.backends import toolchain

  monkeypatch.setattr(toolchain, "cache_dir", lambda: tmp_path)
  f_new = tmp_path / "parakeet_mod_abc123.so"
  f_old = tmp_path / "pk_mod_def456.so"
  f_keep = tmp_path / "unrelated_user_file.txt"
  user_dir = tmp_path / "user"
  user_dir.mkdir()
  f_user = user_dir / "parakeet_mod_user1.so"
  core_dir = tmp_path / "core"
  core_dir.mkdir()
  f_core = core_dir / "parakeet_pool_core1.o"
  f_new.write_bytes(b"new")
  f_old.write_bytes(b"old")
  f_keep.write_bytes(b"keep")
  f_user.write_bytes(b"user")
  f_core.write_bytes(b"core")

  removed = par.clear_cache()
  assert removed == 3
  assert not f_new.exists()
  assert not f_old.exists()
  assert not f_user.exists()
  assert f_keep.exists()
  assert f_core.exists()

  removed_core = par.clear_cache(include_core=True)
  assert removed_core == 1
  assert not f_core.exists()
  assert f_keep.exists()
