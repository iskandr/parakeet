"""Per-backend late vendor-library pattern matching and cost-model dispatch.

Runs strictly AFTER algebraic optimization, automatic differentiation, and
fusion.  Every backend registers its native library capabilities and analytical
cost model here so Parakeet preserves fused compiled kernels first (FlashAttention,
cut cross-entropy, pairwise reductions, fused prologues and non-native
epilogues) and routes large unfused or native-epilogue contractions to vendor
libraries (cuBLASLt on CUDA, OpenBLAS/Accelerate/MKL on CPU, MPS on Metal)
only when the vendor path beats the compiled kernel.
"""

from __future__ import annotations

import ctypes
import functools
import math
import os
import sys
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
  from ..target import TargetProfile


class VendorOpKind(StrEnum):
  """Canonical post-bufferization contraction/epilogue patterns."""

  GEMM = "gemm"
  BATCHED_GEMM = "batched_gemm"
  GEMM_BIAS = "gemm_bias"
  GEMM_BIAS_RELU = "gemm_bias_relu"
  GEMM_BIAS_GELU = "gemm_bias_gelu"
  GEMV = "gemv"
  SYRK = "syrk"


_DTYPE_BYTES: dict[str, int] = {
  "float16": 2,
  "bfloat16": 2,
  "float32": 4,
  "float64": 8,
  "int8": 1,
  "uint8": 1,
  "int16": 2,
  "uint16": 2,
  "int32": 4,
  "uint32": 4,
  "int64": 8,
  "uint64": 8,
  "complex64": 8,
  "complex128": 16,
}

_BACKEND_ALIASES: dict[str, str] = {
  "auto": "cpu",
  "c": "cpu",
  "seq": "cpu",
  "serial": "cpu",
  "multicore": "cpu",
  "threads": "cpu",
  "pthreads": "cpu",
  "openmp": "cpu",
  "gcd": "cpu",
  "mps": "metal",
}


def normalize_vendor_backend(backend_name: str) -> str:
  """Map Parakeet backend names/aliases onto canonical vendor-registry keys."""
  key = backend_name.strip().lower()
  return _BACKEND_ALIASES.get(key, key)


@dataclass(frozen=True)
class VendorCandidate:
  """Matched post-bufferization contraction/epilogue candidate."""

  kind: VendorOpKind
  dtype: str
  m: int | None = None
  n: int | None = None
  k: int | None = None
  batch: int | None = 1
  has_bias: bool = False
  epilogue: str = "none"
  trans_a: bool = False
  trans_b: bool = False
  has_fused_prologue: bool = False
  has_fused_nonnative_epilogue: bool = False
  in_parallel_region: bool = False
  est_flops: int | None = None
  est_bytes: int | None = None

  def __post_init__(self) -> None:
    if not isinstance(self.kind, VendorOpKind):
      object.__setattr__(self, "kind", VendorOpKind(str(self.kind)))

  def effective_has_bias(self) -> bool:
    if self.has_bias:
      return True
    return self.kind in (VendorOpKind.GEMM_BIAS, VendorOpKind.GEMM_BIAS_RELU, VendorOpKind.GEMM_BIAS_GELU)

  def effective_epilogue(self) -> str:
    ep = self.epilogue.strip().lower()
    if ep == "none":
      if self.kind is VendorOpKind.GEMM_BIAS_RELU:
        return "relu"
      if self.kind is VendorOpKind.GEMM_BIAS_GELU:
        return "gelu"
    return ep

  def has_zero_dim(self) -> bool:
    for dim in (self.m, self.n, self.k, self.batch):
      if dim is not None and dim <= 0:
        return True
    return False

  def resolved_flops(self) -> int | None:
    if self.est_flops is not None:
      return max(0, int(self.est_flops))
    if self.m is None or self.k is None:
      return None
    b = 1 if self.batch is None else int(self.batch)
    if self.kind is VendorOpKind.GEMV:
      n = 1 if self.n is None else int(self.n)
      return max(0, 2 * b * int(self.m) * n * int(self.k))
    if self.kind is VendorOpKind.SYRK:
      n = int(self.m) if self.n is None else int(self.n)
      return max(0, b * int(self.m) * n * int(self.k))
    if self.n is None:
      return None
    return max(0, 2 * b * int(self.m) * int(self.n) * int(self.k))

  def resolved_bytes(self) -> int | None:
    if self.est_bytes is not None:
      return max(0, int(self.est_bytes))
    if self.m is None or self.k is None:
      return None
    b = 1 if self.batch is None else int(self.batch)
    n = 1 if (self.kind is VendorOpKind.GEMV and self.n is None) else self.n
    if n is None:
      return None
    elt_bytes = _DTYPE_BYTES.get(self.dtype, 4)
    total = b * (int(self.m) * int(self.k) + int(self.k) * int(n) + int(self.m) * int(n)) * elt_bytes
    if self.effective_has_bias():
      total += int(n) * elt_bytes
    return max(0, total)


@dataclass(frozen=True)
class VendorDecision:
  """Cost-model dispatch decision for a single :class:`VendorCandidate`."""

  use_vendor: bool
  library: str | None
  op_name: str | None
  reason: str
  vendor_est_us: float
  compiled_est_us: float


class VendorLibMatcher:
  """Base class / protocol for per-backend late vendor-library matchers."""

  backend: str = ""
  library: str = ""
  priority: int = 0

  def is_available(self, *, profile: TargetProfile | None = None) -> bool:
    return True

  def supports(self, candidate: VendorCandidate, *, profile: TargetProfile | None = None) -> bool:
    raise NotImplementedError

  def evaluate(self, candidate: VendorCandidate, *, profile: TargetProfile | None = None) -> VendorDecision:
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Runtime library availability helpers
# ---------------------------------------------------------------------------


def cpu_blas_library_name() -> str:
  """Return the active CPU BLAS provider name (``openblas``, ``accelerate``, ``mkl``, or ``blas``)."""
  from . import blas as _blas

  hit = _blas.find()
  if hit is None:
    return "accelerate" if sys.platform == "darwin" else "openblas"
  path = hit[3].lower()
  if "accelerate" in path:
    return "accelerate"
  if "mkl" in path:
    return "mkl"
  if "openblas" in path:
    return "openblas"
  return "blas"


def cpu_blas_available() -> bool:
  from . import blas as _blas

  return _blas.available()


def cpu_blas_supports_parallel_single_thread() -> bool:
  from . import blas as _blas

  return _blas.supports_parallel_single_thread()


@functools.lru_cache(maxsize=1)
def mps_available() -> bool:
  """Return True if Apple's MetalPerformanceShaders framework can be loaded."""
  if sys.platform != "darwin":
    return False
  try:
    ctypes.CDLL("/System/Library/Frameworks/MetalPerformanceShaders.framework/MetalPerformanceShaders")
    return True
  except OSError:
    return False


# ---------------------------------------------------------------------------
# Built-in backend matchers
# ---------------------------------------------------------------------------


class CublasLtMatcher(VendorLibMatcher):
  """CUDA cuBLASLt late matcher and compute-vs-launch-overhead cost model."""

  backend = "cuda"
  library = "cublasLt"
  priority = 100

  _SUPPORTED_KINDS = frozenset(
    {
      VendorOpKind.GEMM,
      VendorOpKind.BATCHED_GEMM,
      VendorOpKind.GEMM_BIAS,
      VendorOpKind.GEMM_BIAS_RELU,
      VendorOpKind.GEMM_BIAS_GELU,
    }
  )
  _SUPPORTED_DTYPES = frozenset({"float32", "float16", "bfloat16", "float64"})
  _SUPPORTED_EPILOGUES = frozenset({"none", "relu", "gelu"})

  def supports(self, candidate: VendorCandidate, *, profile: TargetProfile | None = None) -> bool:
    if candidate.has_fused_prologue or candidate.has_fused_nonnative_epilogue:
      return False
    if candidate.kind not in self._SUPPORTED_KINDS:
      return False
    if candidate.dtype not in self._SUPPORTED_DTYPES:
      return False
    ep = candidate.effective_epilogue()
    if ep not in self._SUPPORTED_EPILOGUES:
      return False
    if candidate.dtype == "float64" and (candidate.effective_has_bias() or ep != "none"):
      return False
    return True

  @staticmethod
  def _op_name(candidate: VendorCandidate) -> str:
    ep = candidate.effective_epilogue()
    has_bias = candidate.effective_has_bias()
    parts = ["cublasLtMatmul"]
    if candidate.kind is VendorOpKind.BATCHED_GEMM or (candidate.batch is not None and candidate.batch > 1):
      parts.append("batched")
    if has_bias:
      parts.append("bias")
    if ep != "none":
      parts.append(ep)
    return "_".join(parts)

  def evaluate(self, candidate: VendorCandidate, *, profile: TargetProfile | None = None) -> VendorDecision:
    ep = candidate.effective_epilogue()
    if candidate.dtype not in self._SUPPORTED_DTYPES:
      return VendorDecision(
        use_vendor=False,
        library=self.library,
        op_name=None,
        reason=f"cublasLt does not support dtype {candidate.dtype!r}",
        vendor_est_us=float("inf"),
        compiled_est_us=0.0,
      )
    if candidate.kind not in self._SUPPORTED_KINDS:
      return VendorDecision(
        use_vendor=False,
        library=self.library,
        op_name=None,
        reason=f"cublasLt does not handle op kind {candidate.kind.value!r}",
        vendor_est_us=float("inf"),
        compiled_est_us=0.0,
      )
    if ep not in self._SUPPORTED_EPILOGUES:
      return VendorDecision(
        use_vendor=False,
        library=self.library,
        op_name=None,
        reason=f"cublasLt does not support epilogue {ep!r}; keeping compiled fused kernel",
        vendor_est_us=float("inf"),
        compiled_est_us=0.0,
      )
    if candidate.dtype == "float64" and (candidate.effective_has_bias() or ep != "none"):
      return VendorDecision(
        use_vendor=False,
        library=self.library,
        op_name=None,
        reason="cublasLt float64 bias/activation epilogues are not conservatively enabled",
        vendor_est_us=float("inf"),
        compiled_est_us=0.0,
      )

    op_name = self._op_name(candidate)
    flops = candidate.resolved_flops()
    if flops is None:
      # Symbolic runtime dimensions: admit cuBLASLt and let runtime alignment/size guards gate it.
      return VendorDecision(
        use_vendor=True,
        library=self.library,
        op_name=op_name,
        reason="symbolic CUDA shape admitted for runtime cublasLt dispatch",
        vendor_est_us=12.0,
        compiled_est_us=18.0,
      )

    sm_count = int(profile.num_compute_units) if (profile is not None and profile.num_compute_units > 0) else 80
    tensor_cores = bool(profile.tensor_cores) if profile is not None else False
    scale = max(sm_count, 8) / 80.0

    # Effective sustained throughput in TFLOP/s (= MFLOP/us = 1e6 FLOP/us) on 80 SMs.
    if candidate.dtype in ("float16", "bfloat16"):
      vendor_tflops, compiled_tflops = 120.0 * scale, 65.0 * scale
    elif candidate.dtype == "float32":
      if tensor_cores:
        vendor_tflops, compiled_tflops = 60.0 * scale, 35.0 * scale
      else:
        vendor_tflops, compiled_tflops = 16.0 * scale, 9.5 * scale
    else:  # float64
      vendor_tflops, compiled_tflops = 7.5 * scale, 4.2 * scale

    # Account for SM occupancy / wave saturation on small output grids.
    m = candidate.m if candidate.m is not None else 256
    n = candidate.n if candidate.n is not None else 256
    k = candidate.k if candidate.k is not None else 256
    batch = candidate.batch if candidate.batch is not None else 1
    tiles = max(1, batch * math.ceil(m / 64) * math.ceil(n / 64))
    if tiles < sm_count and k >= 256:
      # Split-K lifts occupancy when K is large relative to the output tile count.
      tiles = min(sm_count, tiles * max(1, min(8, k // 128)))
    util = max(1.0 / max(sm_count, 1), min(1.0, tiles / max(sm_count, 1)))

    # Cached cublasLt plan dispatch overhead vs CUDA-Graph-friendly native kernel launch.
    vendor_overhead_us = 8.0 + (1.0 if batch > 1 else 0.0) + (0.5 if ep != "none" else 0.0)
    compiled_overhead_us = 3.5

    vendor_compute_us = flops / (vendor_tflops * util * 1e6)
    compiled_compute_us = flops / (compiled_tflops * util * 1e6)

    mem_bytes = candidate.resolved_bytes()
    bw_bytes_per_us = 1.2e6 * scale  # ~1.2 TB/s reference HBM bandwidth on 80 SMs
    mem_us = (mem_bytes / bw_bytes_per_us) if mem_bytes is not None else 0.0

    vendor_est_us = vendor_overhead_us + max(vendor_compute_us, mem_us * 0.85)
    compiled_est_us = compiled_overhead_us + max(compiled_compute_us, mem_us)

    if vendor_est_us < compiled_est_us:
      return VendorDecision(
        use_vendor=True,
        library=self.library,
        op_name=op_name,
        reason=(
          f"compute-bound CUDA {candidate.dtype} ({m}x{n}x{k}, batch={batch}): "
          f"cublasLt {vendor_est_us:.2f}us < compiled {compiled_est_us:.2f}us"
        ),
        vendor_est_us=vendor_est_us,
        compiled_est_us=compiled_est_us,
      )
    return VendorDecision(
      use_vendor=False,
      library=self.library,
      op_name=None,
      reason=(
        f"launch-bound CUDA {candidate.dtype} ({m}x{n}x{k}, batch={batch}): "
        f"compiled {compiled_est_us:.2f}us <= cublasLt {vendor_est_us:.2f}us"
      ),
      vendor_est_us=vendor_est_us,
      compiled_est_us=compiled_est_us,
    )


class CpuBlasMatcher(VendorLibMatcher):
  """CPU BLAS (OpenBLAS / Accelerate / MKL) late matcher and cost model."""

  backend = "cpu"
  priority = 100

  _SUPPORTED_KINDS = frozenset(
    {
      VendorOpKind.GEMM,
      VendorOpKind.BATCHED_GEMM,
      VendorOpKind.GEMV,
      VendorOpKind.SYRK,
    }
  )
  _SUPPORTED_DTYPES = frozenset({"float32", "float64"})

  def __init__(self, *, available: bool | None = None, library_name: str | None = None) -> None:
    self._available_override = available
    self._library_override = library_name

  @property
  def library(self) -> str:  # type: ignore[override]
    if self._library_override is not None:
      return self._library_override
    return cpu_blas_library_name()

  def is_available(self, *, profile: TargetProfile | None = None) -> bool:
    if self._available_override is not None:
      return self._available_override
    return cpu_blas_available()

  def supports(self, candidate: VendorCandidate, *, profile: TargetProfile | None = None) -> bool:
    if candidate.has_fused_prologue or candidate.has_fused_nonnative_epilogue:
      return False
    if candidate.kind not in self._SUPPORTED_KINDS:
      return False
    if candidate.dtype not in self._SUPPORTED_DTYPES:
      return False
    if candidate.effective_has_bias() or candidate.effective_epilogue() != "none":
      return False
    if candidate.in_parallel_region and candidate.kind not in (VendorOpKind.GEMM, VendorOpKind.BATCHED_GEMM):
      return False
    return True

  @staticmethod
  def _op_name(candidate: VendorCandidate) -> str:
    prefix = "d" if candidate.dtype == "float64" else "s"
    if candidate.in_parallel_region:
      return f"parakeet_gemm_acc_{prefix}"
    if candidate.kind is VendorOpKind.GEMV:
      return f"cblas_{prefix}gemv"
    if candidate.kind is VendorOpKind.SYRK:
      return f"cblas_{prefix}syrk"
    if candidate.kind is VendorOpKind.BATCHED_GEMM or (candidate.batch is not None and candidate.batch > 1):
      return f"cblas_{prefix}gemm_batched"
    return f"cblas_{prefix}gemm"

  def evaluate(self, candidate: VendorCandidate, *, profile: TargetProfile | None = None) -> VendorDecision:
    lib = self.library
    if not self.is_available(profile=profile):
      return VendorDecision(
        use_vendor=False,
        library=lib,
        op_name=None,
        reason="CPU BLAS library unavailable",
        vendor_est_us=float("inf"),
        compiled_est_us=0.0,
      )
    if candidate.dtype not in self._SUPPORTED_DTYPES:
      return VendorDecision(
        use_vendor=False,
        library=lib,
        op_name=None,
        reason=f"CPU BLAS does not support dtype {candidate.dtype!r}",
        vendor_est_us=float("inf"),
        compiled_est_us=0.0,
      )
    if candidate.kind not in self._SUPPORTED_KINDS:
      return VendorDecision(
        use_vendor=False,
        library=lib,
        op_name=None,
        reason=f"CPU BLAS does not support op kind {candidate.kind.value!r}",
        vendor_est_us=float("inf"),
        compiled_est_us=0.0,
      )
    if candidate.effective_has_bias() or candidate.effective_epilogue() != "none":
      return VendorDecision(
        use_vendor=False,
        library=lib,
        op_name=None,
        reason="CPU BLAS has no native fused bias/activation epilogue",
        vendor_est_us=float("inf"),
        compiled_est_us=0.0,
      )
    if candidate.in_parallel_region:
      if candidate.kind not in (VendorOpKind.GEMM, VendorOpKind.BATCHED_GEMM):
        return VendorDecision(
          use_vendor=False,
          library=lib,
          op_name=None,
          reason="CPU BLAS parallel-region dispatch is limited to GEMM/BATCHED_GEMM",
          vendor_est_us=float("inf"),
          compiled_est_us=0.0,
        )
      if self._available_override is None and not cpu_blas_supports_parallel_single_thread():
        return VendorDecision(
          use_vendor=False,
          library=lib,
          op_name=None,
          reason="CPU BLAS lacks contention-free single-thread parallel guard",
          vendor_est_us=float("inf"),
          compiled_est_us=0.0,
        )

    op_name = self._op_name(candidate)
    flops = candidate.resolved_flops()
    if flops is None:
      reason = (
        "symbolic CPU shape admitted for single-thread guarded BLAS dispatch"
        if candidate.in_parallel_region
        else "symbolic CPU shape admitted for BLAS dispatch"
      )
      return VendorDecision(
        use_vendor=True,
        library=lib,
        op_name=op_name,
        reason=reason,
        vendor_est_us=2.0,
        compiled_est_us=8.0,
      )

    cores = (
      int(profile.num_compute_units)
      if (profile is not None and profile.num_compute_units > 0)
      else (os.cpu_count() or 4)
    )
    batch = candidate.batch if candidate.batch is not None else 1
    single_thread = candidate.in_parallel_region or cores <= 1

    # Per-core throughput in GFLOP/s (= 1000 FLOP/us).
    if candidate.dtype == "float32":
      vendor_core_gflops, compiled_core_gflops = 48.0, 12.0
    else:
      vendor_core_gflops, compiled_core_gflops = 24.0, 6.0

    if candidate.kind is VendorOpKind.GEMV:
      # GEMV is memory-bandwidth bound; BLAS advantage over compiled C is smaller.
      vendor_core_gflops *= 0.30
      compiled_core_gflops *= 0.65

    # Multi-core scaling only activates once per-problem work justifies thread wakeups.
    eff_cores = 1 if (single_thread or flops < 200_000) else min(cores, 16)
    vendor_overhead_us = (0.8 if single_thread else 1.6) + 0.25 * min(max(batch - 1, 0), 16)
    compiled_overhead_us = 0.15

    vendor_est_us = vendor_overhead_us + flops / (vendor_core_gflops * eff_cores * 1000.0)
    compiled_est_us = compiled_overhead_us + flops / (compiled_core_gflops * eff_cores * 1000.0)

    if vendor_est_us < compiled_est_us:
      guard_note = " (single-thread BLAS guard)" if candidate.in_parallel_region else ""
      return VendorDecision(
        use_vendor=True,
        library=lib,
        op_name=op_name,
        reason=(
          f"CPU {lib}{guard_note} faster ({vendor_est_us:.2f}us < compiled {compiled_est_us:.2f}us, flops={flops})"
        ),
        vendor_est_us=vendor_est_us,
        compiled_est_us=compiled_est_us,
      )
    return VendorDecision(
      use_vendor=False,
      library=lib,
      op_name=None,
      reason=(
        f"small CPU contraction stays on compiled tiled C "
        f"({compiled_est_us:.2f}us <= {lib} {vendor_est_us:.2f}us, flops={flops})"
      ),
      vendor_est_us=vendor_est_us,
      compiled_est_us=compiled_est_us,
    )


class MpsMatcher(VendorLibMatcher):
  """Apple Metal Performance Shaders (``MPSMatrixMultiplication``) late matcher."""

  backend = "metal"
  library = "mps"
  priority = 100

  _SUPPORTED_KINDS = frozenset({VendorOpKind.GEMM, VendorOpKind.BATCHED_GEMM})
  _SUPPORTED_DTYPES = frozenset({"float32", "float16"})

  def __init__(self, *, available: bool | None = None) -> None:
    self._available_override = available

  def is_available(self, *, profile: TargetProfile | None = None) -> bool:
    if self._available_override is not None:
      return self._available_override
    return mps_available()

  def supports(self, candidate: VendorCandidate, *, profile: TargetProfile | None = None) -> bool:
    if candidate.has_fused_prologue or candidate.has_fused_nonnative_epilogue:
      return False
    if candidate.kind not in self._SUPPORTED_KINDS:
      return False
    if candidate.dtype not in self._SUPPORTED_DTYPES:
      return False
    if candidate.effective_has_bias() or candidate.effective_epilogue() != "none":
      return False
    return True

  def evaluate(self, candidate: VendorCandidate, *, profile: TargetProfile | None = None) -> VendorDecision:
    if not self.is_available(profile=profile):
      return VendorDecision(
        use_vendor=False,
        library=self.library,
        op_name=None,
        reason="MPSMatrixMultiplication unavailable on this host",
        vendor_est_us=float("inf"),
        compiled_est_us=0.0,
      )
    if candidate.dtype not in self._SUPPORTED_DTYPES:
      return VendorDecision(
        use_vendor=False,
        library=self.library,
        op_name=None,
        reason=f"MPSMatrixMultiplication does not support dtype {candidate.dtype!r}",
        vendor_est_us=float("inf"),
        compiled_est_us=0.0,
      )
    if candidate.kind not in self._SUPPORTED_KINDS:
      return VendorDecision(
        use_vendor=False,
        library=self.library,
        op_name=None,
        reason=f"MPSMatrixMultiplication does not support op kind {candidate.kind.value!r}",
        vendor_est_us=float("inf"),
        compiled_est_us=0.0,
      )
    if candidate.effective_has_bias() or candidate.effective_epilogue() != "none":
      return VendorDecision(
        use_vendor=False,
        library=self.library,
        op_name=None,
        reason="MPSMatrixMultiplication preserves compiled simdgroup_matrix for fused epilogues",
        vendor_est_us=float("inf"),
        compiled_est_us=0.0,
      )

    flops = candidate.resolved_flops()
    if flops is None:
      return VendorDecision(
        use_vendor=False,
        library=self.library,
        op_name=None,
        reason="symbolic Metal shape kept on compiled simdgroup_matrix kernel",
        vendor_est_us=40.0,
        compiled_est_us=25.0,
      )

    gpu_cores = int(profile.num_compute_units) if (profile is not None and profile.num_compute_units > 0) else 16
    scale = max(gpu_cores, 8) / 16.0
    if candidate.dtype == "float16":
      vendor_tflops, compiled_tflops = 7.5 * scale, 5.2 * scale
    else:
      vendor_tflops, compiled_tflops = 4.2 * scale, 3.2 * scale

    m = candidate.m if candidate.m is not None else 256
    n = candidate.n if candidate.n is not None else 256
    k = candidate.k if candidate.k is not None else 256
    batch = candidate.batch if candidate.batch is not None else 1
    tiles = max(1, batch * math.ceil(m / 64) * math.ceil(n / 64))
    util = max(1.0 / max(gpu_cores, 1), min(1.0, tiles / max(gpu_cores * 2, 1)))

    # MPS command-buffer/descriptor setup overhead vs compiled simdgroup_matrix kernel.
    vendor_overhead_us = 35.0 + (5.0 if batch > 1 else 0.0)
    compiled_overhead_us = 12.0

    vendor_est_us = vendor_overhead_us + flops / (vendor_tflops * util * 1e6)
    compiled_est_us = compiled_overhead_us + flops / (compiled_tflops * util * 1e6)

    op_name = (
      "MPSMatrixMultiplication_batched"
      if (candidate.kind is VendorOpKind.BATCHED_GEMM or batch > 1)
      else "MPSMatrixMultiplication"
    )
    if vendor_est_us < compiled_est_us:
      return VendorDecision(
        use_vendor=True,
        library=self.library,
        op_name=op_name,
        reason=(
          f"large unfused Metal {candidate.dtype} ({m}x{n}x{k}, batch={batch}) exceeds "
          f"simdgroup_matrix crossover ({vendor_est_us:.2f}us < {compiled_est_us:.2f}us)"
        ),
        vendor_est_us=vendor_est_us,
        compiled_est_us=compiled_est_us,
      )
    return VendorDecision(
      use_vendor=False,
      library=self.library,
      op_name=None,
      reason=(
        f"Metal {candidate.dtype} ({m}x{n}x{k}, batch={batch}) stays on compiled "
        f"simdgroup_matrix ({compiled_est_us:.2f}us <= MPS {vendor_est_us:.2f}us)"
      ),
      vendor_est_us=vendor_est_us,
      compiled_est_us=compiled_est_us,
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class VendorLibRegistry:
  """Extensible per-backend registry of late vendor-library matchers and cost models."""

  _default_instance: VendorLibRegistry | None = None

  def __init__(self) -> None:
    self._matchers: dict[str, list[VendorLibMatcher]] = {}

  @classmethod
  def default(cls) -> VendorLibRegistry:
    """Return the process-wide default registry populated with CUDA, CPU, and Metal matchers."""
    if cls._default_instance is None:
      reg = cls()
      reg.register(CublasLtMatcher())
      reg.register(CpuBlasMatcher())
      reg.register(MpsMatcher())
      cls._default_instance = reg
    return cls._default_instance

  def register(self, matcher: VendorLibMatcher, *, backend: str | None = None) -> None:
    """Register a backend-specific vendor library matcher."""
    key = normalize_vendor_backend(backend if backend is not None else matcher.backend)
    if not key:
      raise ValueError("matcher must define a non-empty backend name")
    bucket = self._matchers.setdefault(key, [])
    bucket.append(matcher)
    bucket.sort(key=lambda m: getattr(m, "priority", 0), reverse=True)

  def unregister(self, backend_name: str, library: str | None = None) -> int:
    """Remove registered matchers for ``backend_name`` (optionally filtered by ``library``)."""
    key = normalize_vendor_backend(backend_name)
    bucket = self._matchers.get(key)
    if not bucket:
      return 0
    if library is None:
      removed = len(bucket)
      del self._matchers[key]
      return removed
    before = len(bucket)
    kept = [m for m in bucket if m.library != library]
    if kept:
      self._matchers[key] = kept
    else:
      del self._matchers[key]
    return before - len(kept)

  def registered(self, backend_name: str | None = None) -> Any:
    """Inspect registered matchers (all backends or a single backend)."""
    if backend_name is None:
      return {k: tuple(v) for k, v in self._matchers.items()}
    key = normalize_vendor_backend(backend_name)
    return tuple(self._matchers.get(key, ()))

  def libraries(self, backend_name: str | None = None) -> Any:
    """Inspect registered library names (all backends or a single backend)."""
    if backend_name is None:
      return {k: tuple(m.library for m in v) for k, v in self._matchers.items()}
    key = normalize_vendor_backend(backend_name)
    return tuple(m.library for m in self._matchers.get(key, ()))

  def decide(
    self,
    backend_name: str,
    candidate: VendorCandidate,
    *,
    profile: TargetProfile | None = None,
    enabled: bool | None = None,
  ) -> VendorDecision:
    """Evaluate registered vendor libraries for ``backend_name`` and return a :class:`VendorDecision`."""
    from ..config import config

    if enabled is False:
      return VendorDecision(
        use_vendor=False,
        library=None,
        op_name=None,
        reason="vendor library dispatch disabled by caller",
        vendor_est_us=0.0,
        compiled_est_us=0.0,
      )
    if enabled is None and (not config.blas or not config.vendor_libs):
      flag = "config.blas=False" if not config.blas else "config.vendor_libs=False"
      return VendorDecision(
        use_vendor=False,
        library=None,
        op_name=None,
        reason=f"vendor library dispatch disabled by {flag}",
        vendor_est_us=0.0,
        compiled_est_us=0.0,
      )

    # Fusion-first invariant across every backend and every registered matcher.
    if candidate.has_fused_prologue:
      return VendorDecision(
        use_vendor=False,
        library=None,
        op_name=None,
        reason="fusion-first: fused prologue preserved on compiled kernel",
        vendor_est_us=float("inf"),
        compiled_est_us=0.0,
      )
    if candidate.has_fused_nonnative_epilogue:
      return VendorDecision(
        use_vendor=False,
        library=None,
        op_name=None,
        reason="fusion-first: fused non-native epilogue preserved on compiled kernel",
        vendor_est_us=float("inf"),
        compiled_est_us=0.0,
      )
    if candidate.has_zero_dim():
      return VendorDecision(
        use_vendor=False,
        library=None,
        op_name=None,
        reason="zero-sized dimension handled directly without vendor dispatch",
        vendor_est_us=0.0,
        compiled_est_us=0.0,
      )

    key = normalize_vendor_backend(backend_name)
    matchers = self._matchers.get(key)
    if not matchers:
      return VendorDecision(
        use_vendor=False,
        library=None,
        op_name=None,
        reason=f"no vendor library registered for backend {key!r}",
        vendor_est_us=float("inf"),
        compiled_est_us=0.0,
      )

    best_yes: VendorDecision | None = None
    last_no: VendorDecision | None = None
    for matcher in matchers:
      decision = matcher.evaluate(candidate, profile=profile)
      if decision.use_vendor:
        if best_yes is None or decision.vendor_est_us < best_yes.vendor_est_us:
          best_yes = decision
      else:
        last_no = decision

    if best_yes is not None:
      return best_yes
    assert last_no is not None
    return last_no

  def select(
    self,
    backend_name: str,
    candidate: VendorCandidate,
    *,
    profile: TargetProfile | None = None,
    enabled: bool | None = None,
  ) -> VendorDecision:
    """Alias for :meth:`decide`: select the best vendor library (or compiled kernel) for ``candidate``."""
    return self.decide(backend_name, candidate, profile=profile, enabled=enabled)


def get_vendor_registry() -> VendorLibRegistry:
  """Return the process-wide default :class:`VendorLibRegistry`."""
  return VendorLibRegistry.default()


__all__ = [
  "CpuBlasMatcher",
  "CublasLtMatcher",
  "MpsMatcher",
  "VendorCandidate",
  "VendorDecision",
  "VendorLibMatcher",
  "VendorLibRegistry",
  "VendorOpKind",
  "cpu_blas_available",
  "cpu_blas_library_name",
  "cpu_blas_supports_parallel_single_thread",
  "get_vendor_registry",
  "mps_available",
  "normalize_vendor_backend",
]
