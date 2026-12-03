"""Tests for per-backend late vendor-library matching and cost-model dispatch (#270)."""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import blas as parakeet_blas
from parakeet.backends import vendor_libs
from parakeet.backends.vendor_libs import (
  VendorCandidate,
  VendorDecision,
  VendorLibMatcher,
  VendorLibRegistry,
  VendorOpKind,
)
from parakeet.target import TargetProfile

HAS_CPU_BLAS = parakeet_blas.available()
REQUIRES_CPU_BLAS = pytest.mark.skipif(not HAS_CPU_BLAS, reason="CPU BLAS library not available")


# ---------------------------------------------------------------------------
# 1. Fusion-first invariant across every backend
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["cuda", "cpu", "metal"])
@pytest.mark.parametrize(
  "flags",
  [
    {"has_fused_prologue": True},
    {"has_fused_nonnative_epilogue": True},
    {"has_fused_prologue": True, "has_fused_nonnative_epilogue": True},
  ],
)
def test_fusion_first_invariant_blocks_vendor_interception(backend, flags, monkeypatch):
  """Fused prologues and non-native epilogues MUST stay on compiled kernels on every backend."""
  monkeypatch.setattr(vendor_libs, "cpu_blas_available", lambda: True)
  monkeypatch.setattr(vendor_libs, "mps_available", lambda: True)
  reg = VendorLibRegistry.default()

  cand = VendorCandidate(
    kind=VendorOpKind.GEMM,
    dtype="float32",
    m=2048,
    n=2048,
    k=2048,
    **flags,
  )
  dec = reg.decide(backend, cand)
  assert dec.use_vendor is False
  assert dec.library is None
  assert dec.op_name is None
  assert "fusion-first" in dec.reason


# ---------------------------------------------------------------------------
# 2. Compute-vs-launch-overhead cost models across CUDA, CPU, and Metal
# ---------------------------------------------------------------------------


def test_tiny_vs_large_gemm_cost_models(monkeypatch):
  """Launch-bound tiny GEMMs stay compiled; large compute-bound GEMMs route to vendor libraries."""
  monkeypatch.setattr(vendor_libs, "cpu_blas_available", lambda: True)
  monkeypatch.setattr(vendor_libs, "mps_available", lambda: True)
  reg = VendorLibRegistry.default()

  cuda_prof = TargetProfile(kind="cuda", name="H100", num_compute_units=132, tensor_cores=True)
  cpu_prof = TargetProfile(kind="cpu", name="host", num_compute_units=8)
  metal_prof = TargetProfile(kind="metal", name="Apple GPU", num_compute_units=16)

  tiny = VendorCandidate(kind=VendorOpKind.GEMM, dtype="float32", m=8, n=8, k=8)
  large = VendorCandidate(kind=VendorOpKind.GEMM, dtype="float32", m=1024, n=1024, k=1024)

  # CUDA
  d_cu_tiny = reg.decide("cuda", tiny, profile=cuda_prof)
  assert d_cu_tiny.use_vendor is False
  assert d_cu_tiny.compiled_est_us <= d_cu_tiny.vendor_est_us

  d_cu_large = reg.decide("cuda", large, profile=cuda_prof)
  assert d_cu_large.use_vendor is True
  assert d_cu_large.library == "cublasLt"
  assert d_cu_large.vendor_est_us < d_cu_large.compiled_est_us

  # CPU
  d_cpu_tiny = reg.decide("cpu", tiny, profile=cpu_prof)
  assert d_cpu_tiny.use_vendor is False
  assert d_cpu_tiny.compiled_est_us <= d_cpu_tiny.vendor_est_us

  d_cpu_large = reg.decide("cpu", large, profile=cpu_prof)
  assert d_cpu_large.use_vendor is True
  assert d_cpu_large.library in ("openblas", "accelerate", "mkl", "blas")
  assert d_cpu_large.vendor_est_us < d_cpu_large.compiled_est_us

  # Metal
  d_mtl_tiny = reg.decide("metal", tiny, profile=metal_prof)
  assert d_mtl_tiny.use_vendor is False

  medium = VendorCandidate(kind=VendorOpKind.GEMM, dtype="float32", m=128, n=128, k=128)
  d_mtl_med = reg.decide("metal", medium, profile=metal_prof)
  assert d_mtl_med.use_vendor is False

  d_mtl_large = reg.decide("metal", large, profile=metal_prof)
  assert d_mtl_large.use_vendor is True
  assert d_mtl_large.library == "mps"
  assert d_mtl_large.op_name == "MPSMatrixMultiplication"
  assert d_mtl_large.vendor_est_us < d_mtl_large.compiled_est_us


def test_metal_mps_availability_and_dtype_gates(monkeypatch):
  """Metal MPS rejects unsupported dtypes, fused epilogues, or hosts where MPS is unavailable."""
  reg = VendorLibRegistry.default()
  metal_prof = TargetProfile(kind="metal", name="Apple GPU", num_compute_units=16)

  monkeypatch.setattr(vendor_libs, "mps_available", lambda: True)
  # Supported float16 large batched GEMM
  bat_f16 = VendorCandidate(kind=VendorOpKind.BATCHED_GEMM, dtype="float16", m=1024, n=1024, k=1024, batch=4)
  d_ok = reg.decide("metal", bat_f16, profile=metal_prof)
  assert d_ok.use_vendor is True
  assert d_ok.library == "mps"
  assert d_ok.op_name == "MPSMatrixMultiplication_batched"

  # Reject float64 and bias epilogue (keep compiled simdgroup_matrix)
  assert (
    reg.decide("metal", VendorCandidate(VendorOpKind.GEMM, "float64", 1024, 1024, 1024), profile=metal_prof).use_vendor
    is False
  )
  assert (
    reg.decide(
      "metal", VendorCandidate(VendorOpKind.GEMM_BIAS, "float32", 1024, 1024, 1024, has_bias=True), profile=metal_prof
    ).use_vendor
    is False
  )

  # When MPS is unavailable, large GEMM stays on compiled simdgroup_matrix
  monkeypatch.setattr(vendor_libs, "mps_available", lambda: False)
  d_unavail = reg.decide("metal", bat_f16, profile=metal_prof)
  assert d_unavail.use_vendor is False
  assert "unavailable" in d_unavail.reason


def test_cpu_blas_ops_dtypes_and_parallel_guard(monkeypatch):
  """CPU BLAS supports GEMM/BATCHED_GEMM/GEMV/SYRK on f32/f64 and respects single-thread parallel guard."""
  monkeypatch.setattr(vendor_libs, "cpu_blas_available", lambda: True)
  monkeypatch.setattr(vendor_libs, "cpu_blas_supports_parallel_single_thread", lambda: True)
  reg = VendorLibRegistry.default()
  cpu_prof = TargetProfile(kind="cpu", name="host", num_compute_units=8)

  for dtype in ("float32", "float64"):
    assert reg.decide("cpu", VendorCandidate(VendorOpKind.GEMM, dtype, 256, 256, 256), profile=cpu_prof).use_vendor
    assert reg.decide(
      "cpu", VendorCandidate(VendorOpKind.BATCHED_GEMM, dtype, 128, 128, 128, batch=4), profile=cpu_prof
    ).use_vendor
    assert reg.decide("cpu", VendorCandidate(VendorOpKind.GEMV, dtype, 1024, 1, 1024), profile=cpu_prof).use_vendor
    assert reg.decide("cpu", VendorCandidate(VendorOpKind.SYRK, dtype, 256, 256, 256), profile=cpu_prof).use_vendor

  # Parallel region with single-thread BLAS guard
  par_cand = VendorCandidate(VendorOpKind.BATCHED_GEMM, "float32", 128, 128, 128, batch=4, in_parallel_region=True)
  d_par = reg.decide("cpu", par_cand, profile=cpu_prof)
  assert d_par.use_vendor is True
  assert d_par.op_name == "parakeet_gemm_acc_s"

  # Reject parallel region if BLAS lacks contention-free single-thread switching
  monkeypatch.setattr(vendor_libs, "cpu_blas_supports_parallel_single_thread", lambda: False)
  d_par_no = reg.decide("cpu", par_cand, profile=cpu_prof)
  assert d_par_no.use_vendor is False

  # Reject unsupported dtypes on CPU BLAS
  for bad_dtype in ("float16", "bfloat16", "int64"):
    assert (
      reg.decide("cpu", VendorCandidate(VendorOpKind.GEMM, bad_dtype, 512, 512, 512), profile=cpu_prof).use_vendor
      is False
    )


# ---------------------------------------------------------------------------
# 3. CUDA cuBLASLt epilogue and dtype acceptance / rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize(
  ("kind", "has_bias", "epilogue"),
  [
    (VendorOpKind.GEMM, False, "none"),
    (VendorOpKind.BATCHED_GEMM, False, "none"),
    (VendorOpKind.GEMM_BIAS, True, "none"),
    (VendorOpKind.GEMM, False, "relu"),
    (VendorOpKind.GEMM_BIAS_RELU, True, "relu"),
    (VendorOpKind.GEMM, False, "gelu"),
    (VendorOpKind.GEMM_BIAS_GELU, True, "gelu"),
  ],
)
def test_cuda_cublaslt_accepts_supported_epilogues(dtype, kind, has_bias, epilogue):
  reg = VendorLibRegistry.default()
  prof = TargetProfile(kind="cuda", name="A100", num_compute_units=108, tensor_cores=True)
  cand = VendorCandidate(
    kind=kind,
    dtype=dtype,
    m=1024,
    n=1024,
    k=1024,
    batch=4 if kind is VendorOpKind.BATCHED_GEMM else 1,
    has_bias=has_bias,
    epilogue=epilogue,
  )
  dec = reg.decide("cuda", cand, profile=prof)
  assert dec.use_vendor is True
  assert dec.library == "cublasLt"
  assert dec.op_name is not None


def test_cuda_cublaslt_rejects_unsupported_epilogues_and_dtypes():
  reg = VendorLibRegistry.default()
  prof = TargetProfile(kind="cuda", name="A100", num_compute_units=108, tensor_cores=True)

  # Unsupported epilogues: tanh, sin
  for bad_ep in ("tanh", "sin", "cos"):
    dec = reg.decide(
      "cuda",
      VendorCandidate(VendorOpKind.GEMM, "float32", 1024, 1024, 1024, epilogue=bad_ep),
      profile=prof,
    )
    assert dec.use_vendor is False

  # Unsupported integer dtype
  dec_i64 = reg.decide("cuda", VendorCandidate(VendorOpKind.GEMM, "int64", 1024, 1024, 1024), profile=prof)
  assert dec_i64.use_vendor is False

  # float64 allows pure GEMM/BATCHED_GEMM, but conservatively rejects bias/relu/gelu epilogues
  assert (
    reg.decide("cuda", VendorCandidate(VendorOpKind.GEMM, "float64", 1024, 1024, 1024), profile=prof).use_vendor is True
  )
  assert (
    reg.decide(
      "cuda", VendorCandidate(VendorOpKind.GEMM_BIAS, "float64", 1024, 1024, 1024, has_bias=True), profile=prof
    ).use_vendor
    is False
  )
  assert (
    reg.decide(
      "cuda",
      VendorCandidate(VendorOpKind.GEMM_BIAS_RELU, "float64", 1024, 1024, 1024, has_bias=True, epilogue="relu"),
      profile=prof,
    ).use_vendor
    is False
  )


# ---------------------------------------------------------------------------
# 4. Configuration flags (config.blas & config.vendor_libs) and extensibility
# ---------------------------------------------------------------------------


def test_config_blas_and_vendor_libs_flags_disable_dispatch(monkeypatch):
  monkeypatch.setattr(vendor_libs, "cpu_blas_available", lambda: True)
  monkeypatch.setattr(vendor_libs, "mps_available", lambda: True)
  reg = VendorLibRegistry.default()
  cand = VendorCandidate(VendorOpKind.GEMM, "float32", 1024, 1024, 1024)

  with par.options(blas=False, vendor_libs=True):
    for backend in ("cuda", "cpu", "metal"):
      dec = reg.decide(backend, cand)
      assert dec.use_vendor is False
      assert "config.blas=False" in dec.reason

  with par.options(blas=True, vendor_libs=False):
    for backend in ("cuda", "cpu", "metal"):
      dec = reg.decide(backend, cand)
      assert dec.use_vendor is False
      assert "config.vendor_libs=False" in dec.reason

  # Default both True re-enables dispatch
  with par.options(blas=True, vendor_libs=True):
    assert reg.decide("cuda", cand).use_vendor is True
    assert reg.decide("cpu", cand).use_vendor is True
    assert reg.decide("metal", cand).use_vendor is True


def test_registry_inspection_and_custom_matcher_extensibility():
  """Default registry exposes registered libraries and custom backends/matchers register cleanly."""
  default_libs = VendorLibRegistry.default().libraries()
  assert "cublasLt" in default_libs["cuda"]
  assert "mps" in default_libs["metal"]
  assert len(default_libs["cpu"]) >= 1

  class CustomTrainiumMatcher(VendorLibMatcher):
    backend = "trainium"
    library = "neuron_nki"
    priority = 50

    def supports(self, candidate: VendorCandidate, *, profile=None) -> bool:
      return candidate.kind in (VendorOpKind.GEMM, VendorOpKind.GEMM_BIAS_GELU) and candidate.dtype == "bfloat16"

    def evaluate(self, candidate: VendorCandidate, *, profile=None) -> VendorDecision:
      if not self.supports(candidate, profile=profile):
        return VendorDecision(False, self.library, None, "unsupported on trainium", float("inf"), 0.0)
      return VendorDecision(True, self.library, "nki_matmul_bf16", "trainium NKI tensor engine", 10.0, 45.0)

  reg = VendorLibRegistry()
  reg.register(CustomTrainiumMatcher())
  assert reg.libraries("trainium") == ("neuron_nki",)

  bf_cand = VendorCandidate(VendorOpKind.GEMM_BIAS_GELU, "bfloat16", 1024, 1024, 1024, has_bias=True, epilogue="gelu")
  dec = reg.decide("trainium", bf_cand)
  assert dec.use_vendor is True
  assert dec.library == "neuron_nki"
  assert dec.op_name == "nki_matmul_bf16"

  # Fusion-first invariant still holds even for custom matchers!
  fused_cand = VendorCandidate(VendorOpKind.GEMM, "bfloat16", 1024, 1024, 1024, has_fused_prologue=True)
  assert reg.decide("trainium", fused_cand).use_vendor is False

  # Unregister cleans up
  assert reg.unregister("trainium", "neuron_nki") == 1
  assert reg.decide("trainium", bf_cand).use_vendor is False


# ---------------------------------------------------------------------------
# 5. Simulated CUDA dense_layout native ReLU/GELU epilogue recognition
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires POSIX toolchain")
def test_cuda_dense_layout_epilogue_recognition_and_vendor_libs_flag(monkeypatch):
  """dense_layout recognizes bias, relu, and gelu epilogues, rejects tanh, and honors config.vendor_libs."""
  from parakeet.backends.cuda import CudaDevice

  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  CudaDevice._instance = None
  par.api._backends.pop("cuda", None)

  @par.jit(backend="cuda")
  def cu_bias(a, b, bias):
    return a @ b + bias

  @par.jit(backend="cuda")
  def cu_bias_relu(a, b, bias):
    return np.maximum(a @ b + bias, np.float32(0.0))

  @par.jit(backend="cuda")
  def cu_bias_gelu(a, b, bias):
    return par.nn.gelu(a @ b + bias)

  @par.jit(backend="cuda")
  def cu_tanh(a, b, bias):
    return np.tanh(a @ b + bias)

  rng = np.random.default_rng(2701)
  a = (rng.standard_normal((32, 48)) * 0.2).astype(np.float32)
  b = (rng.standard_normal((48, 32)) * 0.2).astype(np.float32)
  bias = (rng.standard_normal((32,)) * 0.1).astype(np.float32)

  try:
    with par.options(backend="cuda", device_threshold=1, blas=True, vendor_libs=True, verify=True):
      m_bias = cu_bias.specialize(a, b, bias).module.kernels[0].device.extra["tiled"]
      assert m_bias.get("dense_gemm") is not None
      assert m_bias.get("gemm_bias") is not None
      assert m_bias.get("gemm_epilogue") == "none"
      assert m_bias["vendor_decision"].library == "cublasLt"

      m_relu = cu_bias_relu.specialize(a, b, bias).module.kernels[0].device.extra["tiled"]
      assert m_relu.get("gemm_epilogue") == "relu"
      assert m_relu["vendor_decision"].use_vendor is True
      assert m_relu["vendor_decision"].op_name == "cublasLtMatmul_bias_relu"
      np.testing.assert_allclose(
        np.asarray(cu_bias_relu(a, b, bias)), np.maximum(a @ b + bias, 0.0), rtol=1e-4, atol=1e-4
      )

      m_gelu = cu_bias_gelu.specialize(a, b, bias).module.kernels[0].device.extra["tiled"]
      assert m_gelu.get("gemm_epilogue") == "gelu"
      assert m_gelu["vendor_decision"].use_vendor is True
      assert m_gelu["vendor_decision"].op_name == "cublasLtMatmul_bias_gelu"
      np.testing.assert_allclose(np.asarray(cu_bias_gelu(a, b, bias)), par.nn.gelu(a @ b + bias), rtol=1e-4, atol=1e-4)

      m_tanh = cu_tanh.specialize(a, b, bias).module.kernels[0].device.extra["tiled"]
      assert "dense_gemm" not in m_tanh
      assert "gemm_epilogue" not in m_tanh
      np.testing.assert_allclose(np.asarray(cu_tanh(a, b, bias)), np.tanh(a @ b + bias), rtol=1e-4, atol=1e-4)

    with par.options(backend="cuda", device_threshold=1, blas=True, vendor_libs=False, verify=True):
      m_off = cu_bias.specialize(a, b, bias).module.kernels[0].device.extra["tiled"]
      assert "dense_gemm" not in m_off
      np.testing.assert_allclose(np.asarray(cu_bias(a, b, bias)), a @ b + bias, rtol=1e-4, atol=1e-4)
  finally:
    CudaDevice._instance = None
    par.api._backends.pop("cuda", None)


# ---------------------------------------------------------------------------
# 6. End-to-end CPU compilation & numerical accuracy tests
# ---------------------------------------------------------------------------


@par.jit
def _cpu_matmul(a, b):
  return a @ b


@par.jit
def _cpu_einsum_mm(a, b):
  return np.einsum("ik,kj->ij", a, b)


@par.jit
def _cpu_mm_bias(a, b, bias):
  return a @ b + bias


@par.jit
def _cpu_mm_bias_relu(a, b, bias):
  return np.maximum(a @ b + bias, np.float32(0.0))


@par.jit
def _cpu_mm_tanh(a, b):
  return np.tanh(a @ b)


@par.jit
def _cpu_pairwise_sqdist(x, y):
  return np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)


@par.jit
def _cpu_sdpa(q, k, v):
  return par.nn.scaled_dot_product_attention(q, k, v)


@REQUIRES_CPU_BLAS
def test_end_to_end_cpu_vendor_dispatch_and_fusion_preservation():
  """Verify CPU accuracy, BLAS dispatch, vendor_libs=False toggle, and fusion preservation."""
  rng = np.random.default_rng(2702)
  a = (rng.standard_normal((48, 64)) * 0.25).astype(np.float32)
  b = (rng.standard_normal((64, 40)) * 0.25).astype(np.float32)
  bias = (rng.standard_normal((40,)) * 0.1).astype(np.float32)

  with par.options(backend="multicore", blas=True, vendor_libs=True, verify=True):
    # A @ B
    spec_mm = _cpu_matmul.specialize(a, b)
    assert "@gemm(" in str(spec_mm.ir)
    np.testing.assert_allclose(_cpu_matmul(a, b), a @ b, rtol=1e-4, atol=1e-4)

    # np.einsum("ik,kj->ij", A, B)
    spec_ein = _cpu_einsum_mm.specialize(a, b)
    assert "@gemm(" in str(spec_ein.ir)
    np.testing.assert_allclose(_cpu_einsum_mm(a, b), np.einsum("ik,kj->ij", a, b), rtol=1e-4, atol=1e-4)

    # A @ B + bias
    spec_bias = _cpu_mm_bias.specialize(a, b, bias)
    assert "@gemm(" in str(spec_bias.ir)
    np.testing.assert_allclose(_cpu_mm_bias(a, b, bias), a @ b + bias, rtol=1e-4, atol=1e-4)

    # np.maximum(A @ B + bias, 0)
    spec_relu = _cpu_mm_bias_relu.specialize(a, b, bias)
    assert "@gemm(" in str(spec_relu.ir)
    np.testing.assert_allclose(
      _cpu_mm_bias_relu(a, b, bias), np.maximum(a @ b + bias, np.float32(0.0)), rtol=1e-4, atol=1e-4
    )

    # Fused np.tanh(A @ B): single output allocation (no intermediate A @ B temporary)
    spec_tanh = _cpu_mm_tanh.specialize(a, b)
    tanh_allocs = [line.strip() for line in str(spec_tanh.ir).splitlines() if "alloc(" in line]
    assert len(tanh_allocs) == 1
    np.testing.assert_allclose(_cpu_mm_tanh(a, b), np.tanh(a @ b), rtol=1e-4, atol=1e-4)

    # Fused pairwise contraction: stays fused (no @gemm, single output allocation)
    x_pw = (rng.standard_normal((32, 16)) * 0.25).astype(np.float32)
    y_pw = (rng.standard_normal((24, 16)) * 0.25).astype(np.float32)
    spec_pw = _cpu_pairwise_sqdist.specialize(x_pw, y_pw)
    assert "@gemm(" not in str(spec_pw.ir)
    pw_allocs = [line.strip() for line in str(spec_pw.ir).splitlines() if "alloc(" in line]
    assert len(pw_allocs) == 1
    np.testing.assert_allclose(
      _cpu_pairwise_sqdist(x_pw, y_pw),
      np.sum((x_pw[:, None, :] - y_pw[None, :, :]) ** 2, axis=-1),
      rtol=1e-4,
      atol=1e-4,
    )

    # scaled_dot_product_attention: stays fused as flash_monoid (no unfused O(T^2) @gemm)
    q = (rng.standard_normal((2, 4, 32, 16)) * 0.25).astype(np.float32)
    k = (rng.standard_normal((2, 4, 32, 16)) * 0.25).astype(np.float32)
    v = (rng.standard_normal((2, 4, 32, 16)) * 0.25).astype(np.float32)
    rep = par.show_rewrite(_cpu_sdpa, q, k, v)
    assert "flash_monoid" in rep.monoidal_plans
    spec_sdpa = _cpu_sdpa.specialize(q, k, v)
    assert "@gemm(" not in str(spec_sdpa.ir)
    np.testing.assert_allclose(_cpu_sdpa(q, k, v), _cpu_sdpa.fn(q, k, v), rtol=1e-4, atol=1e-4)

  # Turning vendor_libs=False cleanly disables CPU BLAS while preserving exact results
  with par.options(backend="multicore", blas=True, vendor_libs=False, verify=True):
    spec_off = _cpu_matmul.specialize(a, b)
    assert "@gemm(" not in str(spec_off.ir)
    np.testing.assert_allclose(_cpu_matmul(a, b), a @ b, rtol=1e-4, atol=1e-4)
