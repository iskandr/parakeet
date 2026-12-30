"""Global configuration.

Change settings by assigning attributes of ``parakeet.config``, temporarily
with ``with parakeet.options(backend="c"): ...``, per function with
``@jit(backend=..., bounds_check=...)`` or through ``PARAKEET_*`` environment
variables (read once at import).
"""

from __future__ import annotations

import contextlib
import os
import sys
from dataclasses import dataclass, field, fields

BACKENDS = ("auto", "c", "multicore", "threads", "openmp", "gcd", "metal", "mps", "cuda", "python")


def _env_bool(name: str, default: bool) -> bool:
  v = os.environ.get(name)
  if v is None:
    return default
  return v.strip().lower() not in ("0", "false", "no", "off", "")


def _env_int(name: str, default: int) -> int:
  try:
    return int(os.environ[name])
  except (KeyError, ValueError):
    return default


_SIZE_SUFFIXES = (
  ("gib", 1024**3),
  ("gb", 1000**3),
  ("mib", 1024**2),
  ("mb", 1000**2),
  ("kib", 1024),
  ("kb", 1000),
  ("g", 1024**3),
  ("m", 1024**2),
  ("k", 1024),
  ("b", 1),
)


def parse_memory_budget(val: str | int | None) -> str | int:
  """Parse ``config.memory_budget`` into ``"auto"``, ``0`` (off), or positive bytes."""
  if val is None or val is False:
    return 0
  if isinstance(val, int) and not isinstance(val, bool):
    if val < 0:
      raise ValueError(f"memory_budget must be non-negative, got {val}")
    return int(val)
  s = str(val).strip().lower()
  if s in ("", "0", "off", "none", "false", "unbounded"):
    return 0
  if s == "auto":
    return "auto"
  for suffix, mult in _SIZE_SUFFIXES:
    if s.endswith(suffix):
      num = float(s[: -len(suffix)].strip())
      if num < 0:
        raise ValueError(f"memory_budget must be non-negative, got {val!r}")
      return int(num * mult)
  num_i = int(s)
  if num_i < 0:
    raise ValueError(f"memory_budget must be non-negative, got {val!r}")
  return num_i


def parse_cache_max_bytes(val: str | int | None) -> int:
  """Parse ``config.cache_max_bytes`` into ``0`` (eviction disabled) or positive bytes."""
  if val is None or val is False:
    return 0
  if isinstance(val, int) and not isinstance(val, bool):
    if val < 0:
      raise ValueError(f"cache_max_bytes must be non-negative, got {val}")
    return int(val)
  s = str(val).strip().lower()
  if s in ("", "0", "off", "none", "false", "unbounded"):
    return 0
  for suffix, mult in _SIZE_SUFFIXES:
    if s.endswith(suffix):
      num = float(s[: -len(suffix)].strip())
      if num < 0:
        raise ValueError(f"cache_max_bytes must be non-negative, got {val!r}")
      return int(num * mult)
  num_i = int(s)
  if num_i < 0:
    raise ValueError(f"cache_max_bytes must be non-negative, got {val!r}")
  return num_i


def default_tile_bytes() -> int:
  """Half of the per-core L2 cache, within sane limits (256 KiB if unknown)."""
  l2 = 0
  try:
    if sys.platform == "darwin":
      import ctypes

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
        for key in (b"hw.perflevel0.l2cachesize", b"hw.l2cachesize"):
          val = ctypes.c_int64(0)
          sz = ctypes.c_size_t(8)
          if fn(key, ctypes.byref(val), ctypes.byref(sz), None, 0) == 0 and val.value > 0:
            l2 = int(val.value)
            break
      except (OSError, AttributeError):
        l2 = 0
      if l2 <= 0:
        import subprocess

        for key in ("hw.perflevel0.l2cachesize", "hw.l2cachesize"):
          out = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5).stdout.strip()
          if out.isdigit() and int(out) > 0:
            l2 = int(out)
            break
    elif sys.platform.startswith("linux"):
      with open("/sys/devices/system/cpu/cpu0/cache/index2/size") as f:
        text = f.read().strip().upper()
      scale = {"K": 1024, "M": 1024 * 1024}.get(text[-1:], 1)
      l2 = int(text.rstrip("KM")) * scale
  except (OSError, ValueError, ImportError):
    l2 = 0
  if l2 <= 0:
    return 256 * 1024
  return min(max(l2 // 2, 64 * 1024), 1024 * 1024)


@dataclass
class Config:
  #: "auto" (best multi-core strategy), "c" (single-threaded), "multicore",
  #: "threads", "openmp", "gcd", "metal" (alias "mps"), "cuda", or "python"
  #: (run the original function uncompiled, for debugging).
  backend: str = field(default_factory=lambda: os.environ.get("PARAKEET_BACKEND", "auto"))
  #: Check array indices (IndexError instead of memory corruption).
  bounds_check: bool = field(default_factory=lambda: _env_bool("PARAKEET_BOUNDS_CHECK", True))
  #: Fuse array expressions into single loops.
  fusion: bool = field(default_factory=lambda: _env_bool("PARAKEET_FUSION", True))
  #: Tile the loops of matmul-shaped operations (a map over pairs of rows whose
  #: element is a reduction) so each tile of operands stays in cache.
  tiling: bool = field(default_factory=lambda: _env_bool("PARAKEET_TILING", True))
  #: Bytes of operand data one tile may span (default: half of a core's L2 cache).
  tile_bytes: int = field(default_factory=lambda: _env_int("PARAKEET_TILE_BYTES", 0) or default_tile_bytes())
  #: Automatic or explicit device memory budget for out-of-core chunked streaming.
  #: ``"auto"`` (default) pairs cached footprint estimation with a live CUDA
  #: ``cuMemGetInfo`` free-VRAM check, keeping CUDA Graphs and cached arenas hot
  #: when workloads fit and automatically streaming oversized operations in chunks.
  #: Pass ``"off"`` / ``0`` to disable, or an integer / size string (e.g. ``"4GiB"``).
  memory_budget: str | int = field(
    default_factory=lambda: parse_memory_budget(os.environ.get("PARAKEET_MEMORY_BUDGET", "auto"))
  )
  #: Legacy explicit device/working-set memory budget in bytes (0 = defer to
  #: ``memory_budget``). When positive, overrides ``memory_budget`` on any backend.
  vram_budget_bytes: int = field(default_factory=lambda: _env_int("PARAKEET_VRAM_BUDGET_BYTES", 0))
  #: Overlap H2D / Compute / D2H transfers using 2 non-blocking CUDA streams
  #: during out-of-core chunked streaming when supported by the native driver.
  cuda_overlap: bool = field(default_factory=lambda: _env_bool("PARAKEET_CUDA_OVERLAP", True))
  #: Names of middle-end passes to leave out (see ``parakeet.transforms.pipeline.names()``).
  skip_transforms: tuple = field(
    default_factory=lambda: tuple(
      s.strip() for s in os.environ.get("PARAKEET_SKIP_TRANSFORMS", "").split(",") if s.strip()
    )
  )
  #: Call the BLAS that NumPy uses for float matrix products (CPU backends).
  #: Off: every product is Parakeet's own generated, tiled loop nest.
  blas: bool = field(default_factory=lambda: _env_bool("PARAKEET_BLAS", True))
  #: Enable per-backend late vendor-library matching & cost-model dispatch
  #: (cuBLASLt on CUDA, OpenBLAS/Accelerate/MKL on CPU, MPS on Metal).
  vendor_libs: bool = field(default_factory=lambda: _env_bool("PARAKEET_VENDOR_LIBS", True))
  #: Worker threads for multi-core backends (default: all cores).
  num_threads: int = field(default_factory=lambda: _env_int("PARAKEET_NUM_THREADS", os.cpu_count() or 1))
  #: Minimum number of cheap loop iterations per chunk before threads are used.
  parallel_grain: int = field(default_factory=lambda: _env_int("PARAKEET_PARALLEL_GRAIN", 8192))
  #: Minimum loop size before a loop is sent to a GPU.
  device_threshold: int = field(default_factory=lambda: _env_int("PARAKEET_DEVICE_THRESHOLD", 32768))
  #: Number of partial results used for reductions on a GPU.
  device_reduce_chunks: int = 8192
  #: What to do when a loop cannot run on an explicitly requested GPU backend:
  #: "error" (default: fail fast at compile time), "warn" (run on CPU and warn
  #: once), or "silent" (run on CPU). Has no effect on CPU backends ("auto", etc.).
  device_fallback: str = field(default_factory=lambda: os.environ.get("PARAKEET_DEVICE_FALLBACK", "error"))
  #: C compiler executable (default: $PARAKEET_CC, $CC, then cc/gcc/clang).
  cc: str | None = field(default_factory=lambda: os.environ.get("PARAKEET_CC") or os.environ.get("CC"))
  #: Extra flags appended to the C compiler command line.
  cflags: tuple[str, ...] = ()
  #: Omit host-specific CPU ISA flags (-march=native / -mcpu=native) so compiled
  #: artifacts remain portable across heterogeneous CPUs sharing a cache.
  portable: bool = field(default_factory=lambda: _env_bool("PARAKEET_PORTABLE", False))
  #: Optimisation level passed to the C compiler.
  opt_level: int = 3
  #: Allow value-changing floating point optimisations (-ffast-math).
  fast_math: bool = False
  #: Use TF32 Tensor Cores (nvcuda::wmma) for float32 matmul on CUDA sm_80+ GPUs.
  #: (Apple Metal float32 simdgroup_matrix is full IEEE FP32 and enabled automatically.)
  tensor_cores: bool = field(default_factory=lambda: _env_bool("PARAKEET_TENSOR_CORES", False))
  #: CUDA kernel compiler: "nvrtc" (default, zero-header NVRTC + CUBIN cache),
  #: "ptx" (direct PTX 7.8 + NVRTC fallback), or "nvcc" (standalone nvcc -O3).
  cuda_compiler: str = field(
    default_factory=lambda: os.environ.get(
      "PARAKEET_CUDA_COMPILER", "ptx" if _env_bool("PARAKEET_CUDA_PTX", False) else "nvrtc"
    )
  )
  #: Specialize tiled/GPU schedules on finite shape buckets & power-of-2
  #: divisibility (on demand, guarded at call time without recompiling
  #: unrelated dimensions or large aligned shapes).
  shape_specialization: bool = field(default_factory=lambda: _env_bool("PARAKEET_SHAPE_SPECIALIZATION", True))
  #: Where compiled modules are cached (default: per-user cache directory).
  cache_dir: str | None = field(default_factory=lambda: os.environ.get("PARAKEET_CACHE_DIR"))
  #: Persist frontend @par.jit specializations across processes in user/specs/.
  disk_cache: bool = field(default_factory=lambda: _env_bool("PARAKEET_DISK_CACHE", True))
  #: Soft byte cap for the user/ disk cache namespace before LRU eviction runs
  #: (default: 512 MiB; set to 0 or "off" to disable eviction).
  cache_max_bytes: int = field(
    default_factory=lambda: parse_cache_max_bytes(os.environ.get("PARAKEET_CACHE_MAX_BYTES", str(512 * 1024 * 1024)))
  )
  #: Print the operator IR / typed loop IR / generated source of everything that gets compiled.
  print_operators: bool = field(default_factory=lambda: _env_bool("PARAKEET_PRINT_OPERATORS", False))
  print_ir: bool = field(default_factory=lambda: _env_bool("PARAKEET_PRINT_IR", False))
  print_code: bool = field(default_factory=lambda: _env_bool("PARAKEET_PRINT_CODE", False))
  #: Run the IR verifier before passes, after every pass, and after lowering.
  verify: bool = field(default_factory=lambda: _env_bool("PARAKEET_VERIFY", True))
  #: Run incremental-vs-fresh AnalysisContext verification after every rewriting pass.
  verify_analysis: bool = field(default_factory=lambda: _env_bool("PARAKEET_VERIFY_ANALYSIS", False))
  #: Run declarative pass contracts and lightweight abstract-interpretation checks
  #: before/after every SSA and middle-end pass (zero cost when disabled).
  verify_contracts: bool = field(default_factory=lambda: _env_bool("PARAKEET_VERIFY_CONTRACTS", False))

  def __getattr__(self, name: str):
    # only reached for names that are not settings: the option names of Parakeet 0.x
    if name in LEGACY_NAMES:
      return getattr(self, LEGACY_NAMES[name])
    raise AttributeError(f"parakeet.config has no setting {name!r}")

  def __setattr__(self, name: str, value) -> None:
    name = LEGACY_NAMES.get(name, name)
    if name not in _FIELD_NAMES:
      raise AttributeError(f"parakeet.config has no setting {name!r} (settings: {', '.join(sorted(_FIELD_NAMES))})")
    if name == "backend":
      value = normalize_backend(value)
    if name == "device_fallback" and value not in ("warn", "silent", "error"):
      raise ValueError("device_fallback must be 'warn', 'silent' or 'error'")
    if name == "cuda_compiler" and value not in ("ptx", "nvrtc", "nvcc"):
      raise ValueError("cuda_compiler must be 'ptx', 'nvrtc' or 'nvcc'")
    if name == "num_threads":
      value = max(1, int(value))
    if name == "skip_transforms":
      value = (value,) if isinstance(value, str) else tuple(value)
    if name == "tile_bytes":
      value = max(1024, int(value))
    if name == "memory_budget":
      value = parse_memory_budget(value)
    if name == "disk_cache":
      value = bool(value)
    if name == "cache_max_bytes":
      value = parse_cache_max_bytes(value)
    object.__setattr__(self, name, value)
    object.__setattr__(self, "_gen", self.__dict__.get("_gen", 0) + 1)

  def as_dict(self) -> dict:
    return {f.name: getattr(self, f.name) for f in fields(self)}


# option names used by Parakeet 0.x, still accepted
LEGACY_NAMES = {
  "opt_fusion": "fusion",
  "opt_verify": "verify",
  "print_indexified_function": "print_operators",
  "print_specialized_function": "print_ir",
  "print_loopy_function": "print_ir",
  "print_lowered_function": "print_ir",
  "print_generated_code": "print_code",
  "compiler_path": "cc",
}

_FIELD_NAMES = frozenset(f.name for f in fields(Config))


def normalize_backend(name: str) -> str:
  if not isinstance(name, str):
    raise TypeError(f"backend must be a string, got {type(name).__name__}")
  key = name.strip().lower()
  aliases = {"mps": "metal", "seq": "c", "serial": "c", "interp": "python", "pthreads": "threads"}
  if key == "gpu":
    key = "metal" if sys.platform == "darwin" else "cuda"
  key = aliases.get(key, key)
  if key not in BACKENDS:
    raise ValueError(f"unknown backend {name!r}; choose one of: {', '.join(BACKENDS)}")
  return key


config = Config()


@contextlib.contextmanager
def options(**settings):
  """Temporarily override configuration settings.

  >>> with parakeet.options(backend="c", bounds_check=False):
  ...     result = f(x)
  """
  saved = {k: getattr(config, k) for k in settings}
  try:
    for k, v in settings.items():
      setattr(config, k, v)
    yield config
  finally:
    for k, v in saved.items():
      setattr(config, k, v)
