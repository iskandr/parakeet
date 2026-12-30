"""Queried hardware locality and compute descriptors for CPU, CUDA, and Metal targets.

A :class:`TargetProfile` is frozen and hashable so it participates directly in
specialization keys.  Middle-end passes (e.g. :mod:`parakeet.transforms.tiling`)
and GPU kernel emitters (:mod:`parakeet.backends.kernel_lower_tiled`) query it to choose
cache/SRAM tile sizes, reduction interchange, reduction chunk counts, and
hardware matrix-unit lowering (Apple Metal ``simdgroup_matrix`` and NVIDIA CUDA
``nvcuda::wmma`` Tensor Cores).
"""

from __future__ import annotations

import ctypes
import functools
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from .syntax import ir


@dataclass(frozen=True)
class MatrixUnit:
  """Hardware matrix-multiply-accumulate unit on an accelerator."""

  kind: str  # "simdgroup_matrix" | "wmma" | "wgmma" | "tcgen05" | "mxu"
  m: int  # M dimension of one hardware matrix tile (e.g. 8 on Metal, 16 on CUDA wmma)
  n: int  # N dimension of one hardware matrix tile
  k: int  # K dimension of one hardware matrix tile
  input_dtypes: tuple[str, ...] = ("float32",)
  acc_dtypes: tuple[str, ...] = ("float32",)
  scope: str = "warp"  # "simdgroup" | "warp" | "warpgroup" | "cta" | "cta_group_2"
  uses_tmem: bool = False


_CUDA_OPTIN_SMEM_DEFAULTS: dict[tuple[int, int], int] = {
  (7, 0): 96 * 1024,
  (7, 2): 96 * 1024,
  (7, 5): 64 * 1024,
  (8, 0): 163 * 1024,
  (8, 6): 99 * 1024,
  (8, 7): 163 * 1024,
  (8, 9): 99 * 1024,
  (9, 0): 227 * 1024,
  (10, 0): 227 * 1024,
  (10, 3): 227 * 1024,
  (12, 0): 99 * 1024,
}

_CUDA_ARCH_PRESETS: dict[tuple[int, int], tuple[str, int, int]] = {
  # (compute_capability) -> (display_name, default_sm_count, default_l2_bytes)
  (7, 0): ("NVIDIA Volta (sm_70)", 80, 6 * 1024 * 1024),
  (7, 5): ("NVIDIA Turing (sm_75)", 40, 4 * 1024 * 1024),
  (8, 0): ("NVIDIA Ampere (sm_80)", 108, 40 * 1024 * 1024),
  (8, 6): ("NVIDIA Ampere (sm_86)", 84, 6 * 1024 * 1024),
  (8, 9): ("NVIDIA Ada (sm_89)", 58, 48 * 1024 * 1024),
  (9, 0): ("NVIDIA Hopper (sm_90)", 132, 50 * 1024 * 1024),
  (10, 0): ("NVIDIA Blackwell (sm_100)", 148, 126 * 1024 * 1024),
  (12, 0): ("NVIDIA Blackwell (sm_120)", 170, 96 * 1024 * 1024),
}


def min_ptx_version_for_arch(arch: str) -> str:
  """Return the minimum PTX ISA version required to assemble ``.target <arch>``."""
  m = re.match(r"^sm_(\d+)([af]?)$", arch.strip().lower())
  if m is None:
    return "7.0"
  sm = int(m.group(1))
  suffix = m.group(2)
  if sm == 110 or sm >= 130:
    return "9.0"
  if sm >= 121:
    return "8.8"
  if sm == 120:
    return "8.7"
  if sm >= 103:
    return "8.8"
  if sm >= 100:
    return "8.6"
  if sm >= 90:
    return "8.0" if suffix == "a" else "7.8"
  if sm >= 89:
    return "7.8"
  if sm >= 86:
    return "7.1"
  if sm >= 80:
    return "7.0"
  return "6.0"


def default_ptx_version_for_arch(arch: str) -> str:
  """Return the default PTX ISA version emitted for ``.target <arch>``."""
  m = re.match(r"^sm_(\d+)([af]?)$", arch.strip().lower())
  if m is None:
    return "7.8"
  sm = int(m.group(1))
  if sm == 100:
    return "8.7"
  if 90 <= sm < 100:
    return "8.4"
  if sm < 90:
    return "7.8"
  return min_ptx_version_for_arch(arch)


def cuda_arch_capabilities(cc: tuple[int, int], *, optin_smem: int = 0) -> dict[str, object]:
  """Return architectural capability fields for NVIDIA CUDA compute capability ``cc``.

  The returned dictionary maps directly onto :class:`TargetProfile` keyword
  arguments so both live CuPy device queries and offline profiles share one
  single source of truth across SM70, SM75, SM80, SM86, SM89, SM90, and SM100.
  """
  maj, minor = int(cc[0]), int(cc[1])
  cc_norm = (maj, minor)
  if maj <= 0:
    return {
      "matrix_unit": None,
      "matrix_units": (),
      "optin_shared_mem_bytes": int(optin_smem) if optin_smem > 0 else 48 * 1024,
      "smem_bank_count": 32,
      "smem_bank_width_bytes": 4,
      "register_file_bytes_per_sm": 0,
      "tmem_bytes": 0,
      "tmem_columns": 0,
      "tmem_min_alloc_cols": 0,
      "async_copy_kind": "sync",
      "barrier_kind": "bar_sync",
      "supports_tma_store": False,
      "supports_stmatrix": False,
      "max_cluster_size": 1,
      "has_dsmem": False,
      "supports_setmaxnreg": False,
      "scheduler_kind": "grid",
      "ptx_version": "",
      "ptx_target": "",
    }

  if optin_smem > 0:
    resolved_optin = int(optin_smem)
  elif cc_norm in _CUDA_OPTIN_SMEM_DEFAULTS:
    resolved_optin = _CUDA_OPTIN_SMEM_DEFAULTS[cc_norm]
  elif cc_norm >= (9, 0):
    resolved_optin = 227 * 1024
  elif cc_norm >= (8, 0):
    resolved_optin = 99 * 1024
  elif cc_norm >= (7, 0):
    resolved_optin = 64 * 1024
  else:
    resolved_optin = 48 * 1024

  # Primary backward-compatible matrix_unit (SM80+ warp-level MMA/WMMA lowering)
  primary_mu: MatrixUnit | None = (
    MatrixUnit("wmma", 16, 16, 8, ("float32",), ("float32",), scope="warp") if cc_norm >= (8, 0) else None
  )

  # Full catalog of native hardware matrix-unit atoms per generation
  wmma_tf32 = MatrixUnit("wmma", 16, 8, 8, ("float32",), ("float32",), scope="warp")
  wmma_half = MatrixUnit("wmma", 16, 8, 16, ("float16", "bfloat16"), ("float32",), scope="warp")
  wmma_fp64 = MatrixUnit("wmma", 8, 8, 4, ("float64",), ("float64",), scope="warp")

  has_tmem = (10, 0) <= cc_norm < (12, 0)
  is_consumer_blackwell = cc_norm >= (12, 0)
  if has_tmem:
    matrix_units: tuple[MatrixUnit, ...] = (
      MatrixUnit("tcgen05", 128, 128, 16, ("float16", "bfloat16"), ("float32",), scope="cta", uses_tmem=True),
      MatrixUnit("tcgen05", 256, 128, 16, ("float16", "bfloat16"), ("float32",), scope="cta_group_2", uses_tmem=True),
      MatrixUnit("tcgen05", 128, 128, 8, ("float32",), ("float32",), scope="cta", uses_tmem=True),
      wmma_tf32,
      wmma_half,
    )
  elif is_consumer_blackwell:
    # Consumer Blackwell (sm_120 / GeForce RTX 50-series) has warp-level WMMA/MMA,
    # TMA, and stmatrix, but no Hopper wgmma, no TMEM/tcgen05, no FP64 WMMA, and no clusters.
    matrix_units = (wmma_tf32, wmma_half)
  elif cc_norm >= (9, 0):
    matrix_units = (
      MatrixUnit("wgmma", 64, 64, 16, ("float16", "bfloat16"), ("float32", "float16"), scope="warpgroup"),
      MatrixUnit("wgmma", 64, 64, 8, ("float32",), ("float32",), scope="warpgroup"),
      wmma_tf32,
      wmma_half,
      wmma_fp64,
    )
  elif cc_norm == (8, 0):
    matrix_units = (wmma_tf32, wmma_half, wmma_fp64)
  elif cc_norm >= (8, 0):
    matrix_units = (wmma_tf32, wmma_half)
  elif cc_norm >= (7, 5):
    matrix_units = (MatrixUnit("wmma", 16, 8, 8, ("float16",), ("float32", "float16"), scope="warp"),)
  elif cc_norm >= (7, 0):
    matrix_units = (MatrixUnit("wmma", 16, 16, 16, ("float16",), ("float32", "float16"), scope="warp"),)
  else:
    matrix_units = ()

  if is_consumer_blackwell:
    async_copy_kind = "tma"
    barrier_kind = "mbarrier"
    supports_tma_store = True
    supports_stmatrix = True
    max_cluster_size = 1
    has_dsmem = False
    supports_setmaxnreg = False
    scheduler_kind = "persistent_atomic"
    ptx_target = f"sm_{maj}{minor}a"
    ptx_version = default_ptx_version_for_arch(ptx_target)
  elif cc_norm >= (10, 0):
    async_copy_kind = "tma"
    barrier_kind = "mbarrier"
    supports_tma_store = True
    supports_stmatrix = True
    max_cluster_size = 16
    has_dsmem = True
    supports_setmaxnreg = True
    scheduler_kind = "clc" if has_tmem else "persistent_atomic"
    ptx_target = f"sm_{maj}{minor}a"
    ptx_version = default_ptx_version_for_arch(ptx_target)
  elif cc_norm >= (9, 0):
    async_copy_kind = "tma"
    barrier_kind = "mbarrier"
    supports_tma_store = True
    supports_stmatrix = True
    max_cluster_size = 16
    has_dsmem = True
    supports_setmaxnreg = True
    scheduler_kind = "persistent_atomic"
    ptx_target = f"sm_{maj}{minor}a"
    ptx_version = default_ptx_version_for_arch(ptx_target)
  elif cc_norm >= (8, 0):
    async_copy_kind = "cp_async"
    barrier_kind = "cp_async_group"
    supports_tma_store = False
    supports_stmatrix = False
    max_cluster_size = 1
    has_dsmem = False
    supports_setmaxnreg = False
    scheduler_kind = "grid"
    ptx_version = "7.8"
    ptx_target = f"sm_{maj}{minor}"
  elif cc_norm >= (7, 0):
    async_copy_kind = "sync"
    barrier_kind = "bar_sync"
    supports_tma_store = False
    supports_stmatrix = False
    max_cluster_size = 1
    has_dsmem = False
    supports_setmaxnreg = False
    scheduler_kind = "grid"
    ptx_version = "7.8"
    ptx_target = f"sm_{maj}{minor}"
  else:
    async_copy_kind = "sync"
    barrier_kind = "bar_sync"
    supports_tma_store = False
    supports_stmatrix = False
    max_cluster_size = 1
    has_dsmem = False
    supports_setmaxnreg = False
    scheduler_kind = "grid"
    ptx_version = "7.0"
    ptx_target = f"sm_{maj}{minor}"

  return {
    "matrix_unit": primary_mu,
    "matrix_units": matrix_units,
    "optin_shared_mem_bytes": resolved_optin,
    "smem_bank_count": 32,
    "smem_bank_width_bytes": 4,
    "register_file_bytes_per_sm": 256 * 1024,
    "tmem_bytes": 256 * 1024 if has_tmem else 0,
    "tmem_columns": 512 if has_tmem else 0,
    "tmem_min_alloc_cols": 32 if has_tmem else 0,
    "async_copy_kind": async_copy_kind,
    "barrier_kind": barrier_kind,
    "supports_tma_store": supports_tma_store,
    "supports_stmatrix": supports_stmatrix,
    "max_cluster_size": max_cluster_size,
    "has_dsmem": has_dsmem,
    "supports_setmaxnreg": supports_setmaxnreg,
    "scheduler_kind": scheduler_kind,
    "ptx_version": ptx_version,
    "ptx_target": ptx_target,
  }


@dataclass(frozen=True)
class TargetProfile:
  """Queried hardware locality and compute profile for a compilation target."""

  kind: str = "cpu"  # "cpu" | "cuda" | "metal"
  name: str = "cpu"
  num_compute_units: int = 1  # CPU cores / CUDA SMs / GPU cores (0 if unknown)
  vector_width: int = 4  # float32 SIMD / warp / simdgroup lanes
  simd_regs: int = 16  # architectural SIMD register count on CPU
  l1_bytes: int = 32 * 1024  # per-core L1D (CPU) or L1/texture cache
  l2_bytes: int = 512 * 1024  # per-core L2 (CPU) or device L2 (GPU)
  tile_bytes: int = 256 * 1024  # cache tiling budget (from config.tile_bytes)
  shared_mem_bytes: int = 0  # CUDA __shared__ per block / Metal maxThreadgroupMemoryLength
  max_threads_per_block: int = 1  # max threads per CUDA block / Metal threadgroup
  unified_memory: bool = True  # True on CPU & Apple Silicon; False on discrete PCIe CUDA
  supports_float64: bool = True  # False on Apple Metal GPUs
  compute_capability: tuple[int, int] = (0, 0)  # CUDA (major, minor)
  matrix_unit: MatrixUnit | None = None
  prefer_interchange: bool = True  # CPU benefits from L1 column-strip interchange; GPUs coalesce across warps
  tensor_cores: bool = False  # enable TF32 WMMA on CUDA sm_80+ (Metal FP32 simdgroup_matrix is exact)
  matrix_units: tuple[MatrixUnit, ...] = ()  # all native hardware matrix-unit atoms for this target
  optin_shared_mem_bytes: int = 0  # CUDA opt-in dynamic shared memory per block (0 when not applicable)
  smem_bank_count: int = 32  # shared-memory / threadgroup-memory bank count
  smem_bank_width_bytes: int = 4  # bytes per shared-memory bank
  register_file_bytes_per_sm: int = 0  # per-SM register file capacity in bytes (0 if unknown / CPU)
  tmem_bytes: int = 0  # Blackwell SM100+ Tensor Memory (TMEM) bytes per SM
  tmem_columns: int = 0  # TMEM 32-bit column count per SM
  tmem_min_alloc_cols: int = 0  # minimum TMEM allocation granularity in columns
  async_copy_kind: str = "sync"  # "sync" | "cp_async" | "tma"
  barrier_kind: str = "bar_sync"  # "bar_sync" | "cp_async_group" | "mbarrier"
  supports_tma_store: bool = False  # TMA bulk shared->global store (SM90+)
  supports_stmatrix: bool = False  # stmatrix.sync.aligned shared-memory store (SM90+)
  max_cluster_size: int = 1  # maximum CTA cluster size (16 on SM90+/SM100+)
  has_dsmem: bool = False  # distributed shared memory across cluster CTAs (SM90+)
  supports_setmaxnreg: bool = False  # dynamic warpgroup register reallocation (SM90+)
  scheduler_kind: str = "grid"  # "grid" | "persistent_atomic" | "clc"
  scheduler_override: str | None = (
    None  # optional override: "direct_grid" | "static_persistent" | "dynamic_atomic_persistent" | "clc" | "clc_scaffold"
  )
  ptx_version: str = ""  # target PTX ISA version (e.g. "7.0", "7.8", "8.4", "8.7")
  ptx_target: str = ""  # target PTX architecture (e.g. "sm_70", "sm_75", "sm_80", "sm_89", "sm_90a", "sm_100a")

  @property
  def is_gpu(self) -> bool:
    return self.kind in ("cuda", "metal")

  def effective_shared_mem_bytes(self, optin: bool = True) -> int:
    """Return usable shared memory per block (including opt-in dynamic SMEM when ``optin=True``)."""
    if optin:
      return max(self.shared_mem_bytes, self.optin_shared_mem_bytes)
    if self.kind == "cuda":
      base = self.shared_mem_bytes if self.shared_mem_bytes > 0 else self.optin_shared_mem_bytes
      return min(base, 48 * 1024) if base > 0 else 0
    return self.shared_mem_bytes

  def supports_arch_accelerated(self) -> bool:
    """True when this target supports architecture-accelerated PTX/SASS (e.g. ``sm_90a``, ``sm_100a``)."""
    return self.kind == "cuda" and self.compute_capability >= (9, 0)

  def nvrtc_arch(self, accelerated: bool = False) -> str | None:
    """Return the NVRTC/NVCC architecture flag (``sm_90a``/``sm_100a`` when accelerated on SM90+)."""
    if self.kind != "cuda":
      return None
    maj, minor = self.compute_capability
    if maj <= 0:
      return None
    suffix = "a" if (accelerated and self.supports_arch_accelerated()) else ""
    return f"sm_{maj}{minor}{suffix}"

  @classmethod
  def for_cuda_arch(
    cls,
    cc: tuple[int, int],
    *,
    name: str = "",
    sm_count: int = 0,
    shared_mem_bytes: int = 0,
    l2_bytes: int = 0,
    tile_bytes: int = 256 * 1024,
    tensor_cores: bool = False,
  ) -> TargetProfile:
    """Construct a capability-parameterized CUDA :class:`TargetProfile` for compute capability ``cc``."""
    maj, minor = int(cc[0]), int(cc[1])
    cc_norm = (maj, minor)
    preset_name, preset_sm, preset_l2 = _CUDA_ARCH_PRESETS.get(
      cc_norm,
      (f"NVIDIA CUDA (sm_{maj}{minor})" if maj > 0 else "cuda", 0, 0),
    )
    caps = cuda_arch_capabilities(cc_norm)
    resolved_optin = int(caps["optin_shared_mem_bytes"])
    resolved_smem = int(shared_mem_bytes) if shared_mem_bytes > 0 else resolved_optin
    if resolved_smem > resolved_optin:
      caps["optin_shared_mem_bytes"] = resolved_smem
    return cls(
      kind="cuda",
      name=name or preset_name,
      num_compute_units=int(sm_count) if sm_count > 0 else preset_sm,
      vector_width=32,
      l1_bytes=resolved_smem,
      l2_bytes=int(l2_bytes) if l2_bytes > 0 else preset_l2,
      tile_bytes=tile_bytes,
      shared_mem_bytes=resolved_smem,
      max_threads_per_block=1024,
      unified_memory=False,
      supports_float64=True,
      compute_capability=cc_norm,
      prefer_interchange=False,
      tensor_cores=tensor_cores,
      **caps,
    )

  def interchange_tile(self, elt_bytes: int = 8) -> int:
    """L1-sized contiguous column strip width for CPU reduction interchange."""
    # Keep accumulator strip comfortably inside 1/16 of L1D (power-of-two aligned, [128, 512]).
    target = max(128, min(512, (self.l1_bytes // max(elt_bytes * 16, 1)) // 64 * 64))
    return target if target >= 128 else 256

  def shared_budget(self) -> int:
    """Per-block SRAM budget for high occupancy on GPU targets."""
    if self.shared_mem_bytes <= 0:
      return 24 * 1024
    if self.kind == "cuda":
      # Use up to 48 KiB static __shared__ (half of 96-100 KiB opt-in or full 48 KiB default)
      return min(self.shared_mem_bytes, 48 * 1024)
    # Metal: 32 KiB max threadgroup memory; keep <= 24 KiB for 2+ threadgroups/core occupancy
    return min(max(self.shared_mem_bytes * 3 // 4, 16 * 1024), 24 * 1024)

  def reduce_chunks(self, configured: int) -> int:
    """Choose GPU reduction chunk count from hardware compute unit count when default."""
    if not self.is_gpu or configured != 8192 or self.num_compute_units <= 0:
      return configured
    # ~16 threadblocks per SM/CU gives high occupancy without excessive partial-sum overhead
    return max(256, min(8192, self.num_compute_units * 32))

  def with_options(self, tile_bytes: int, tensor_cores: bool = False) -> TargetProfile:
    if self.tile_bytes == tile_bytes and self.tensor_cores == tensor_cores:
      return self
    return replace(self, tile_bytes=tile_bytes, tensor_cores=tensor_cores)

  @classmethod
  def for_device(
    cls,
    device_kind: str | None,
    tile_bytes: int,
    device=None,
    tensor_cores: bool = False,
  ) -> TargetProfile:
    if device is not None and getattr(device, "profile", None) is not None:
      return device.profile.with_options(tile_bytes=tile_bytes, tensor_cores=tensor_cores)
    if device_kind == "cuda":
      return cls(
        kind="cuda",
        name="cuda",
        num_compute_units=0,
        vector_width=32,
        shared_mem_bytes=48 * 1024,
        max_threads_per_block=1024,
        unified_memory=False,
        supports_float64=True,
        tile_bytes=tile_bytes,
        prefer_interchange=False,
        tensor_cores=tensor_cores,
      )
    if device_kind == "metal":
      return cls(
        kind="metal",
        name="metal",
        num_compute_units=0,
        vector_width=32,
        shared_mem_bytes=32 * 1024,
        max_threads_per_block=1024,
        unified_memory=True,
        supports_float64=False,
        tile_bytes=tile_bytes,
        prefer_interchange=False,
        tensor_cores=tensor_cores,
      )
    return query_cpu_profile(tile_bytes)


_DARWIN_LIBSYSTEM = None
_DARWIN_LIBSYSTEM_PROBED = False


def _darwin_sysctlbyname():
  global _DARWIN_LIBSYSTEM, _DARWIN_LIBSYSTEM_PROBED
  if not _DARWIN_LIBSYSTEM_PROBED:
    _DARWIN_LIBSYSTEM_PROBED = True
    if sys.platform == "darwin":
      try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        fn = lib.sysctlbyname
        fn.argtypes = [
          ctypes.c_char_p,
          ctypes.c_void_p,
          ctypes.POINTER(ctypes.c_size_t),
          ctypes.c_void_p,
          ctypes.c_size_t,
        ]
        fn.restype = ctypes.c_int
        _DARWIN_LIBSYSTEM = fn
      except (OSError, AttributeError):
        _DARWIN_LIBSYSTEM = None
  return _DARWIN_LIBSYSTEM


def _sysctl_int(keys: tuple[str, ...]) -> int:
  fn = _darwin_sysctlbyname()
  for key in keys:
    if fn is not None:
      try:
        kbytes = key.encode("ascii")
        val64 = ctypes.c_int64(0)
        sz = ctypes.c_size_t(ctypes.sizeof(val64))
        if fn(kbytes, ctypes.byref(val64), ctypes.byref(sz), None, 0) == 0:
          if sz.value == 8 and val64.value > 0:
            return int(val64.value)
          if sz.value == 4:
            val32 = ctypes.c_int32(0)
            sz32 = ctypes.c_size_t(4)
            if fn(kbytes, ctypes.byref(val32), ctypes.byref(sz32), None, 0) == 0 and val32.value > 0:
              return int(val32.value)
        continue
      except Exception:  # noqa: BLE001
        pass
    try:
      out = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=3).stdout.strip()
      if out.isdigit() and int(out) > 0:
        return int(out)
    except (OSError, ValueError, subprocess.SubprocessError):
      continue
  return 0


def _sysctl_str(key: str) -> str:
  fn = _darwin_sysctlbyname()
  if fn is not None:
    try:
      kbytes = key.encode("ascii")
      sz = ctypes.c_size_t(0)
      if fn(kbytes, None, ctypes.byref(sz), None, 0) == 0 and 0 < sz.value < 4096:
        buf = ctypes.create_string_buffer(sz.value)
        if fn(kbytes, buf, ctypes.byref(sz), None, 0) == 0:
          return buf.value.decode("utf-8", errors="replace").strip()
    except Exception:  # noqa: BLE001
      pass
  try:
    return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=3).stdout.strip()
  except (OSError, subprocess.SubprocessError):
    return ""


def _linux_cache_bytes(index: int) -> int:
  try:
    with open(f"/sys/devices/system/cpu/cpu0/cache/index{index}/size") as f:
      text = f.read().strip().upper()
    scale = {"K": 1024, "M": 1024 * 1024}.get(text[-1:], 1)
    return int(text.rstrip("KM")) * scale
  except (OSError, ValueError):
    return 0


def _detect_cpu_simd() -> tuple[int, int]:
  """Return ``(float32_vector_width, simd_register_count)`` for the host CPU."""
  arch = platform.machine().lower()
  if arch in ("arm64", "aarch64"):
    return 4, 32  # ARM64 NEON: 128-bit (4 x f32), 32 architectural vector registers
  if arch in ("x86_64", "amd64"):
    flags = ""
    if sys.platform == "darwin":
      if _sysctl_int(("hw.optional.avx512f",)) > 0:
        return 16, 32
      if _sysctl_int(("hw.optional.avx2_0",)) > 0:
        return 8, 16
    elif sys.platform.startswith("linux"):
      try:
        with open("/proc/cpuinfo") as f:
          for line in f:
            if line.startswith("flags"):
              flags = line
              break
      except OSError:
        pass
      if "avx512f" in flags:
        return 16, 32
      if "avx2" in flags:
        return 8, 16
    return 4, 16  # x86_64 baseline SSE2
  return 4, 16


@functools.lru_cache(maxsize=8)
def query_cpu_profile(tile_bytes: int = 256 * 1024) -> TargetProfile:
  """Query host CPU core count, L1D/L2 cache sizes, and SIMD width/register count."""
  cores = os.cpu_count() or 1
  vec_w, simd_regs = _detect_cpu_simd()
  l1 = 0
  l2 = 0
  name = platform.processor() or platform.machine() or "cpu"
  if sys.platform == "darwin":
    l1 = _sysctl_int(("hw.perflevel0.l1dcachesize", "hw.l1dcachesize"))
    l2 = _sysctl_int(("hw.perflevel0.l2cachesize", "hw.l2cachesize"))
    brand = _sysctl_str("machdep.cpu.brand_string")
    if brand:
      name = brand
  elif sys.platform.startswith("linux"):
    l1 = _linux_cache_bytes(0)
    l2 = _linux_cache_bytes(2)
  return TargetProfile(
    kind="cpu",
    name=name,
    num_compute_units=cores,
    vector_width=vec_w,
    simd_regs=simd_regs,
    l1_bytes=l1 if l1 > 0 else 32 * 1024,
    l2_bytes=l2 if l2 > 0 else max(tile_bytes * 2, 512 * 1024),
    tile_bytes=tile_bytes,
    shared_mem_bytes=0,
    max_threads_per_block=1,
    unified_memory=True,
    supports_float64=True,
    prefer_interchange=True,
  )


BK = 16
DEFAULT_SHARED_BUDGET = 24 * 1024
STATIC_CUDA_SHARED_LIMIT = 48 * 1024


@dataclass(frozen=True)
class PipelineBudget:
  """Analytic per-CTA SRAM and circular-buffer pipeline stage budget."""

  in_stages: int  # input circular-buffer stages S_in >= 1
  epi_stages: int  # epilogue staging buffers S_epi in {0, 1, 2}
  acc_stages: int  # accumulator pipeline stages S_acc (>= 2 when TMEM fits multiple slots)
  smem_bytes: int  # total per-CTA SMEM footprint (meta + S_in * in_stage + S_epi * epi_stage)
  use_dynamic_smem: bool  # True when smem_bytes > 48 KiB
  ctas_per_sm: int  # SMEM-feasible CTAs per SM
  barrier_kind: str  # "bar_sync" | "cp_async_group" | "mbarrier"


@dataclass(frozen=True)
class TmemTileChoice:
  """Evaluated tile candidate from :func:`choose_tmem_tile_tradeoff`."""

  bm: int
  bn: int
  bk: int
  acc_cols: int
  acc_stages: int
  pipeline: PipelineBudget
  score: float


def _resolve_async_pipeline_caps(profile: TargetProfile | None) -> tuple[str, str]:
  """Return ``(async_copy_kind, barrier_kind)`` for ``profile``, inferring SM80+
  defaults for hand-constructed CUDA profiles that omit explicit v2 fields."""
  if profile is None:
    return "sync", "bar_sync"
  async_kind = profile.async_copy_kind
  barrier_kind = profile.barrier_kind
  if (
    profile.kind == "cuda"
    and async_kind == "sync"
    and barrier_kind == "bar_sync"
    and not profile.ptx_target
    and profile.compute_capability >= (8, 0)
  ):
    caps = cuda_arch_capabilities(profile.compute_capability)
    async_kind = str(caps["async_copy_kind"])
    barrier_kind = str(caps["barrier_kind"])
  return async_kind, barrier_kind


def choose_pipeline_budget(
  profile: TargetProfile | None,
  in_stage_bytes: int,
  *,
  epi_stage_bytes: int = 0,
  meta_bytes: int = 0,
  acc_cols: int = 0,
  k_tiles_hint: int | None = None,
  epi_subtiles_hint: int = 0,
  target_ctas_per_sm: int = 1,
  max_in_stages: int | None = None,
  allow_dynamic_smem: bool = True,
) -> PipelineBudget:
  """Analytically size input, epilogue, and TMEM accumulator pipeline stages.

  Divides ``profile.effective_shared_mem_bytes(optin=allow_dynamic_smem)`` by
  ``target_ctas_per_sm`` (stepping down to 1 CTA/SM if needed to fit minimum
  2-stage pipelining), allocates ``S_epi`` asymmetrically from epilogue staging
  needs and load-vs-store trip ratio, allocates remaining SMEM to ``S_in`` up
  to the architecture stage cap (clamped by ``k_tiles_hint`` when tiny), and
  computes ``S_acc`` from ``profile.tmem_columns`` on Blackwell SM100+ targets.
  """
  async_kind, barrier_kind = _resolve_async_pipeline_caps(profile)
  if profile is None:
    total_smem = STATIC_CUDA_SHARED_LIMIT
  else:
    total_smem = int(profile.effective_shared_mem_bytes(optin=allow_dynamic_smem))
    if total_smem <= 0:
      total_smem = STATIC_CUDA_SHARED_LIMIT if profile.kind == "cuda" else DEFAULT_SHARED_BUDGET

  if async_kind == "sync" or barrier_kind == "bar_sync":
    arch_s_cap = 1
  elif async_kind == "tma" or barrier_kind == "mbarrier":
    arch_s_cap = 8
  elif async_kind == "cp_async" or barrier_kind == "cp_async_group":
    arch_s_cap = 4
  else:
    arch_s_cap = 1

  s_cap = arch_s_cap
  if max_in_stages is not None:
    s_cap = max(1, min(s_cap, int(max_in_stages)))
  if s_cap >= 2 and k_tiles_hint is not None and k_tiles_hint > 0:
    s_cap = min(s_cap, max(2, int(k_tiles_hint)))

  in_b = max(0, int(in_stage_bytes))
  epi_b = max(0, int(epi_stage_bytes))
  meta_b = max(0, int(meta_bytes))

  # Compute TMEM accumulator stages (1 on register-file GPUs; >=2 on SM100 TMEM when multiple slots fit)
  if profile is not None and profile.tmem_columns > 0 and acc_cols > 0:
    min_alloc = max(1, int(profile.tmem_min_alloc_cols))
    alloc_cols = ((int(acc_cols) + min_alloc - 1) // min_alloc) * min_alloc
    acc_stages = max(1, int(profile.tmem_columns) // alloc_cols)
  else:
    acc_stages = 1

  ctas = max(1, int(target_ctas_per_sm))
  min_in_req = 2 if (s_cap >= 2 and in_b > 0) else (1 if in_b > 0 else 0)
  min_epi_req = 1 if epi_b > 0 else 0
  min_needed = meta_b + min_in_req * in_b + min_epi_req * epi_b
  while ctas > 1 and min_needed > (total_smem // ctas):
    ctas -= 1
  smem_per_cta = total_smem // ctas

  avail = max(0, smem_per_cta - meta_b)

  # Asymmetric epilogue stage allocation S_epi in {0, 1, 2}
  if epi_b <= 0:
    epi_stages = 0
  else:
    if avail < in_b + epi_b:
      epi_stages = 0
    elif s_cap == 1 or epi_subtiles_hint == 1:
      epi_stages = 1
    else:
      # Evaluate S_epi=2 vs S_epi=1: prefer S_epi=2 when active and budget keeps mainloop well-fed
      s_in_with_2 = (
        ((avail - 2 * epi_b) // in_b) if (in_b > 0 and avail >= 2 * epi_b) else (s_cap if avail >= 2 * epi_b else 0)
      )
      s_in_with_1 = ((avail - epi_b) // in_b) if (in_b > 0 and avail >= epi_b) else s_cap
      eff_in_2 = min(s_cap, s_in_with_2)
      eff_in_1 = min(s_cap, s_in_with_1)
      k_heavily_dominated = (
        k_tiles_hint is not None
        and k_tiles_hint > 0
        and epi_subtiles_hint > 0
        and int(k_tiles_hint) >= 4 * int(epi_subtiles_hint)
      )
      if eff_in_2 >= 2 and not (k_heavily_dominated and eff_in_2 < min(s_cap, 3) and eff_in_1 > eff_in_2):
        epi_stages = 2
      else:
        epi_stages = 1

  rem_for_in = max(0, avail - epi_stages * epi_b)
  if in_b > 0:
    in_stages = max(1, min(s_cap, rem_for_in // in_b))
  else:
    in_stages = 1

  eff_barrier = barrier_kind if in_stages >= 2 else "bar_sync"
  smem_bytes = meta_b + in_stages * in_b + epi_stages * epi_b
  use_dynamic_smem = bool(allow_dynamic_smem and smem_bytes > STATIC_CUDA_SHARED_LIMIT)
  feasible_ctas = min(32, total_smem // smem_bytes) if smem_bytes > 0 else ctas

  return PipelineBudget(
    in_stages=in_stages,
    epi_stages=epi_stages,
    acc_stages=acc_stages,
    smem_bytes=smem_bytes,
    use_dynamic_smem=use_dynamic_smem,
    ctas_per_sm=feasible_ctas,
    barrier_kind=eff_barrier,
  )


def choose_tmem_tile_tradeoff(
  profile: TargetProfile | None,
  candidates: list | tuple,
  *,
  elem_bytes: int = 2,
  acc_elem_bytes: int = 4,
  k_tiles_hint: int | None = None,
  epi_stage_bytes: int = 0,
  meta_bytes: int = 0,
) -> TmemTileChoice | None:
  """Evaluate ``(large BN, S_acc=1)`` vs ``(medium BN, S_acc>=2)`` tile tradeoffs on TMEM targets.

  Each element of ``candidates`` may be a ``(bm, bn, bk)`` or ``(bm, bn, bk, acc_cols)``
  tuple, a dict with keys ``bm``, ``bn`` (and optional ``bk``, ``acc_cols``,
  ``in_stage_bytes``, ``epi_stage_bytes``), or an object with matching attributes.
  Returns the highest-scoring feasible :class:`TmemTileChoice`, or ``None`` if
  no candidate fits hardware TMEM/SMEM constraints.
  """
  tmem_cols = profile.tmem_columns if profile is not None else 0
  tmem_min = max(1, profile.tmem_min_alloc_cols) if (profile is not None and profile.tmem_min_alloc_cols > 0) else 32
  total_smem = (
    profile.effective_shared_mem_bytes(optin=True)
    if profile is not None and profile.effective_shared_mem_bytes(optin=True) > 0
    else STATIC_CUDA_SHARED_LIMIT
  )
  k_eff = float(k_tiles_hint) if (k_tiles_hint is not None and k_tiles_hint > 0) else 16.0
  col_mult = max(1, (int(acc_elem_bytes) + 3) // 4)

  best: TmemTileChoice | None = None
  for cand in candidates:
    if isinstance(cand, dict):
      bm = int(cand["bm"])
      bn = int(cand["bn"])
      bk = int(cand.get("bk", 64))
      acc_cols = int(cand.get("acc_cols", bn * col_mult))
      in_b = int(cand.get("in_stage_bytes", (bm * bk + bn * bk) * elem_bytes))
      epi_b = int(cand.get("epi_stage_bytes", epi_stage_bytes))
    elif isinstance(cand, (tuple, list)):
      if len(cand) < 2:
        continue
      bm = int(cand[0])
      bn = int(cand[1])
      bk = int(cand[2]) if len(cand) >= 3 else 64
      acc_cols = int(cand[3]) if len(cand) >= 4 else bn * col_mult
      in_b = (bm * bk + bn * bk) * elem_bytes
      epi_b = epi_stage_bytes
    else:
      bm = int(cand.bm)
      bn = int(cand.bn)
      bk = int(getattr(cand, "bk", 64))
      acc_cols = int(getattr(cand, "acc_cols", bn * col_mult))
      in_b = int(getattr(cand, "in_stage_bytes", (bm * bk + bn * bk) * elem_bytes))
      epi_b = int(getattr(cand, "epi_stage_bytes", epi_stage_bytes))

    if bm <= 0 or bn <= 0 or bk <= 0:
      continue
    if tmem_cols > 0:
      alloc_cols = ((acc_cols + tmem_min - 1) // tmem_min) * tmem_min
      if alloc_cols > tmem_cols:
        continue
    if meta_bytes + in_b + epi_b > total_smem:
      continue

    budget = choose_pipeline_budget(
      profile,
      in_b,
      epi_stage_bytes=epi_b,
      meta_bytes=meta_bytes,
      acc_cols=acc_cols,
      k_tiles_hint=k_tiles_hint,
      epi_subtiles_hint=2 if epi_b > 0 else 0,
      target_ctas_per_sm=1,
      allow_dynamic_smem=True,
    )
    # Arithmetic intensity / data reuse of the output tile
    reuse = (bm * bn) / float(bm + bn)
    # Mainloop latency hiding from multi-stage input circular buffer
    in_overlap = 1.0 - 0.35 / float(max(1, budget.in_stages))
    # Accumulator epilogue overlap on TMEM targets: S_acc >= 2 hides epilogue drain
    if tmem_cols > 0:
      if budget.acc_stages >= 2:
        acc_overlap = 1.0 + (0.02 if budget.acc_stages >= 3 else 0.0)
      else:
        acc_overlap = k_eff / (k_eff + 3.0)
    else:
      acc_overlap = 1.0
    score = reuse * in_overlap * acc_overlap
    choice = TmemTileChoice(
      bm=bm,
      bn=bn,
      bk=bk,
      acc_cols=acc_cols,
      acc_stages=budget.acc_stages,
      pipeline=budget,
      score=score,
    )
    if best is None or choice.score > best.score:
      best = choice
  return best


def choose_tile_config(
  plan: ir.SharedTilePlan,
  max_shared_bytes: int | None = None,
  profile: TargetProfile | None = None,
  score_bytes: int = 0,
) -> tuple[int, int, int, int, int] | None:
  """Analytically choose ``(BM, BN, BK, TM, TN)`` from ``plan``'s stage types,
  accumulator count, and target shared-memory budget."""
  budget = (
    max_shared_bytes
    if max_shared_bytes is not None
    else (profile.shared_budget() if profile is not None else DEFAULT_SHARED_BUDGET)
  )
  n_accs = sum(1 + len(f.carries) for f in plan.mixed_folds)
  candidates: list[tuple[int, int, int, int, int]] = []
  if n_accs <= 2:
    # Larger BK=32 on CUDA GPUs with >= 32 KiB per-block shared budget halves barrier overhead
    if profile is not None and profile.kind == "cuda" and budget >= 32 * 1024:
      candidates.append((64, 64, 32, 4, 4))
    candidates.append((64, 64, BK, 4, 4))
  if n_accs <= 8:
    candidates.append((32, 32, BK, 2, 2))
  candidates.append((16, 16, BK, 1, 1))

  for bm, bn, bk, tm, tn in candidates:
    needed = bm * bn * score_bytes
    for st, side in zip(plan.stages, plan.stage_sides):
      elt_bytes = max(st.buf.type.elt.bits // 8, 1)
      if side == "row":
        needed += bm * (bk + 1) * elt_bytes
      elif side == "col":
        needed += bn * (bk + 1) * elt_bytes
      else:
        needed += bk * elt_bytes
    if needed <= budget:
      return bm, bn, bk, tm, tn
  return None


__all__ = [
  "BK",
  "DEFAULT_SHARED_BUDGET",
  "MatrixUnit",
  "PipelineBudget",
  "STATIC_CUDA_SHARED_LIMIT",
  "TargetProfile",
  "TmemTileChoice",
  "choose_pipeline_budget",
  "choose_tile_config",
  "choose_tmem_tile_tradeoff",
  "cuda_arch_capabilities",
  "query_cpu_profile",
]
