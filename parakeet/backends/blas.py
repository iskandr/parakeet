"""Find a BLAS matrix product to call.

Parakeet's own matrix product is generated code (tiled, see
:mod:`parakeet.transforms.tiling`).  A hand-tuned BLAS is several times
faster, and one is nearly always already loaded: the one NumPy uses.  This
module looks for ``cblas_?gemm`` there, or in Apple's Accelerate, and hands
its address to compiled code; nothing is linked at build time.
"""

from __future__ import annotations

import ctypes
import functools
import glob
import os
import sys

# (symbol suffix, uses 64-bit integers)
_SPELLINGS = (
  ("scipy_cblas_{}gemm64_", True),
  ("cblas_{}gemm64_", True),
  ("scipy_cblas_{}gemm", False),
  ("cblas_{}gemm", False),
)

# Optional thread-count getter/setter pairs on the loaded BLAS library so
# outer parallel tile loops can run single-threaded cblas_?gemm per worker
# without OpenBLAS/MKL thread-pool contention.
_THREAD_SPELLINGS = (
  ("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"),
  ("scipy_openblas_get_num_threads", "scipy_openblas_set_num_threads"),
  ("openblas_get_num_threads64_", "openblas_set_num_threads64_"),
  ("openblas_get_num_threads", "openblas_set_num_threads"),
  ("MKL_Get_Max_Threads", "MKL_Set_Num_Threads"),
)


def _libraries() -> list[str]:
  import numpy

  root = os.path.dirname(numpy.__file__)
  found: list[str] = []
  for pattern in (".dylibs/*openblas*", "../numpy.libs/*openblas*", ".libs/*openblas*", "../numpy.libs/*blas*"):
    found += sorted(glob.glob(os.path.join(root, pattern)))
  if sys.platform == "darwin":
    found.append("/System/Library/Frameworks/Accelerate.framework/Accelerate")
  return found


@functools.lru_cache(maxsize=1)
def find() -> tuple[int, int, bool, str] | None:
  """``(address of sgemm, address of dgemm, 64-bit integers?, library)``, or None."""
  global _thread_ctrl_buf
  _thread_ctrl_buf = None
  if os.environ.get("PARAKEET_BLAS", "1").strip().lower() in ("0", "false", "no", "off"):
    return None
  if sys.platform == "win32" and os.environ.get("PARAKEET_BLAS", "") != "force":
    # A product with constant small shapes came back as zeros from NumPy's
    # OpenBLAS on Windows (and only there); until that is understood, Windows
    # uses Parakeet's own loops.  PARAKEET_BLAS=force turns the BLAS on anyway.
    return None
  for path in _libraries():
    try:
      lib = ctypes.CDLL(path)
    except OSError:
      continue
    for spelling, wide in _SPELLINGS:
      try:
        s = ctypes.cast(getattr(lib, spelling.format("s")), ctypes.c_void_p).value
        d = ctypes.cast(getattr(lib, spelling.format("d")), ctypes.c_void_p).value
      except AttributeError:
        continue
      if s and d:
        _keep.append(lib)
        _discover_thread_ctrl(lib)
        return s, d, wide, path
  return None


_keep: list = []
_thread_ctrl_buf: ctypes.Array | None = None


def _discover_thread_ctrl(lib: ctypes.CDLL) -> None:
  global _thread_ctrl_buf
  for get_name, set_name in _THREAD_SPELLINGS:
    try:
      g = ctypes.cast(getattr(lib, get_name), ctypes.c_void_p).value
      s = ctypes.cast(getattr(lib, set_name), ctypes.c_void_p).value
    except AttributeError:
      continue
    if g and s:
      # Shared process-wide control block: [get_fn, set_fn, spinlock, active_depth, saved_threads]
      _thread_ctrl_buf = (ctypes.c_int64 * 5)(g, s, 0, 0, 0)
      return


def available() -> bool:
  return find() is not None


def thread_ctrl() -> int:
  """Pointer to ``int64_t[5] = {get_fn, set_fn, lock, depth, saved_nt}``, or 0."""
  if find() is None or _thread_ctrl_buf is None:
    return 0
  return ctypes.addressof(_thread_ctrl_buf)


def supports_parallel_single_thread() -> bool:
  """Return True if calling ``cblas_?gemm`` concurrently from Parakeet worker
  threads is contention-free (either via explicit single-thread BLAS switching
  or Apple's Accelerate framework)."""
  hit = find()
  if hit is None:
    return False
  if _thread_ctrl_buf is not None:
    return True
  return sys.platform == "darwin" and "Accelerate" in hit[3]


def header() -> list[int]:
  """The three call-header slots describing the BLAS: flags, sgemm, dgemm."""
  hit = find()
  if hit is None:
    return [0, 0, 0]
  s, d, wide, _ = hit
  return [1 | (2 if wide else 0), s, d]
