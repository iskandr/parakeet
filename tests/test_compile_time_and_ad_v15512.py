"""Tests for v1.55.12 compile-time acceleration (#600, #601) and pure-integer break/continue AD (#680)."""

from __future__ import annotations

import os
import re
import sys
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import cuda
from parakeet.backends.device import KernelPlan
from parakeet.errors import UnsupportedError

_LINUX_OR_MAC = sys.platform.startswith(("linux", "darwin"))


# ---------------------------------------------------------------------------
# 1. #680: par.grad / value_and_grad / jvp through pure-integer for break/continue
# ---------------------------------------------------------------------------


def test_grad_pure_integer_for_break_and_continue():
  """#680: pure-integer for loops with break/continue (zero float carries) differentiate cleanly."""

  @par.jit
  def f_break(x):
    k = 0
    for i in range(len(x)):
      if i == 3:
        k = i
        break
    return np.sum(x[:k] * x[:k])

  @par.jit
  def f_continue(x):
    k = 0
    for i in range(len(x)):
      if i % 2 == 0:
        continue
      k += 1
    return np.sum(x[:k] * x[:k])

  @par.jit
  def f_nested_break_and_continue(x):
    k = 0
    for i in range(len(x)):
      if i == 0:
        continue
      if i == 4:
        break
      k += 1
    return np.sum(x[:k] * (x[:k] + 1.0))

  x = np.arange(6, dtype=np.float64)
  g_break = np.asarray(par.grad(f_break)(x))
  np.testing.assert_allclose(g_break, np.array([0.0, 2.0, 4.0, 0.0, 0.0, 0.0]))

  val, g_cont = par.value_and_grad(f_continue)(x)
  assert float(val) == pytest.approx(5.0)
  np.testing.assert_allclose(np.asarray(g_cont), np.array([0.0, 2.0, 4.0, 0.0, 0.0, 0.0]))

  # jvp through pure-integer break/continue loop
  dx = np.ones_like(x)
  y_jvp, dy_jvp = par.jvp(f_nested_break_and_continue, (x,), (dx,))
  # k counts i=1, 2, 3 -> k = 3; sum_{j<3} (x_j^2 + x_j) = 0 + 2 + 6 = 8; d/dx = 2*x + 1 -> sum = 1+3+5 = 9
  assert float(y_jvp) == pytest.approx(8.0)
  assert float(dy_jvp) == pytest.approx(9.0)


def test_grad_float_carry_for_break_differentiates():
  """Loops with floating-point carries and break differentiate via desugared ssa.While."""

  @par.jit
  def f_float_break(x):
    s = np.sum(x)
    for i in range(5):
      if i == 3:
        break
      s = s * 1.5
    return s

  x = np.ones(4, dtype=np.float64)
  g = par.grad(f_float_break)(x)
  np.testing.assert_allclose(g, np.full(4, 1.5**3, dtype=np.float64), rtol=1e-10)


# ---------------------------------------------------------------------------
# 2. #600 & CUDA template trimming, canonicalization, lazy WMMA / cuBLASLt defer
# ---------------------------------------------------------------------------


def test_trim_cuda_prelude_prunes_unused_sections_transitively():
  """Feature-gated CUDA prelude trims unreferenced helper sections while keeping transitive deps."""
  simple = cuda.PRELUDE + '\nextern "C" __global__ void parakeet_kernel(float* x) { x[0] = 1.0f; }\n'
  trimmed_simple = cuda._trim_cuda_prelude(simple)
  assert len(trimmed_simple) < len(simple) * 0.35
  assert "parakeet_mma_m16n8k8_tf32" not in trimmed_simple
  assert "parakeet_shfl_down" not in trimmed_simple
  assert "parakeet_fail(" in trimmed_simple

  # Transitive dependency: parakeet_cuda_floordiv -> parakeet_floordiv_int64 (HELPERS_INT, via ## macro)
  # without pulling in 10 KB HELPERS_BITOPS or MMA helpers.
  fdiv = (
    cuda.PRELUDE
    + '\nextern "C" __global__ void parakeet_kernel(int64_t* x) { x[0] = parakeet_cuda_floordiv(x[0], 3); }\n'
  )
  trimmed_fdiv = cuda._trim_cuda_prelude(fdiv)
  assert "parakeet_cuda_floordiv(" in trimmed_fdiv
  assert "PARAKEET_DEF_SIGNED(int64_t, int64" in trimmed_fdiv
  assert "parakeet_bf16_to_f32" not in trimmed_fdiv
  assert "parakeet_mma_m16n8k8_tf32" not in trimmed_fdiv

  # Token-pasted float helpers (PARAKEET_DEF_FLOAT -> HELPERS_FLOAT_DEF + HELPERS_F32 / HELPERS_F64)
  f32_max = (
    cuda.PRELUDE
    + '\nextern "C" __global__ void parakeet_kernel(float* x) { x[0] = parakeet_max_float32(x[0], 0.0f); }\n'
  )
  trimmed_f32 = cuda._trim_cuda_prelude(f32_max)
  assert "#define PARAKEET_DEF_FLOAT(" in trimmed_f32
  assert "PARAKEET_DEF_FLOAT(float, float32" in trimmed_f32
  assert "PARAKEET_DEF_FLOAT(double, float64" not in trimmed_f32

  # MMA dependency retains cp_async + mma helpers
  mma = cuda.PRELUDE + '\nextern "C" __global__ void parakeet_kernel(float* x) { parakeet_cp_async_wait(); }\n'
  trimmed_mma = cuda._trim_cuda_prelude(mma)
  assert "parakeet_cp_async_wait(" in trimmed_mma

  # Verify real C compiler syntax-check passes on trimmed preludes for all major helper families
  from parakeet.backends import toolchain

  tc = toolchain.get_toolchain()
  if tc.kind in ("clang", "gcc"):
    import subprocess
    import tempfile
    from pathlib import Path

    stub = (
      "#define PARAKEET_CUDA_SIMULATE 1\n#include <math.h>\n#include <string.h>\n"
      "#define __device__\n#define __forceinline__ inline\n"
      "static inline int atomicCAS(int* p, int c, int v) { return *p; }\n"
    )
    bodies = [
      "long long f(long long a, long long b) { return parakeet_cuda_floordiv(a, b) + parakeet_cuda_mod(a, b); }",
      "float f(float a, float b) { return parakeet_max_float32(parakeet_min_float32(a, b), parakeet_floordiv_float32(a, b)); }",
      "double f(double a, double b) { return parakeet_max_float64(parakeet_min_float64(a, b), parakeet_mod_float64(a, b)); }",
      "int64_t f(int64_t a, int64_t b) { return parakeet_min_int64(parakeet_max_int64(a, b), parakeet_ipow_int64(a, b)); }",
      "int32_t f(int64_t a, uint16_t h) { return parakeet_popcount_int64(a) + parakeet_ctz_int64(a) + (int32_t)parakeet_bf16_to_f32(h); }",
      "double f(uint64_t k) { return parakeet_rand_f64(k, 1) + (double)parakeet_rand_f32(k, 2); }",
      "float f(float x) { return parakeet_tanhf(x); }",
    ]
    with tempfile.TemporaryDirectory() as td:
      for idx, body in enumerate(bodies):
        p = Path(td) / f"trim_{idx}.c"
        p.write_text(stub + cuda._trim_cuda_prelude(cuda.PRELUDE + "\n" + body + "\n"))
        proc = subprocess.run([*tc.cc, "-fsyntax-only", "-std=gnu11", "-w", str(p)], capture_output=True, text=True)
        assert proc.returncode == 0, f"trimmed prelude syntax error for body {idx}: {proc.stderr}"


def test_canonicalize_cuda_kernel_handles_launch_bounds():
  """#600: PARAKEET_LAUNCH_BOUNDS kernels alpha-canonicalize identically across IR UIDs."""
  src1 = (
    cuda.PRELUDE
    + '\nextern "C" __global__ PARAKEET_LAUNCH_BOUNDS(128, 2) void parakeet_kernel(float* a_10_d, float* b_11_d) {\n'
    + "  float tmp_12 = a_10_d[threadIdx.x] + b_11_d[threadIdx.x];\n  a_10_d[threadIdx.x] = tmp_12;\n}\n"
  )
  src2 = (
    cuda.PRELUDE
    + '\nextern "C" __global__ PARAKEET_LAUNCH_BOUNDS(128, 2) void parakeet_kernel(float* a_990_d, float* b_991_d) {\n'
    + "  float tmp_992 = a_990_d[threadIdx.x] + b_991_d[threadIdx.x];\n  a_990_d[threadIdx.x] = tmp_992;\n}\n"
  )
  assert cuda._canonicalize_cuda_kernel(src1) == cuda._canonicalize_cuda_kernel(src2)


def test_deferred_cublas_and_lazy_variants_on_demand_compile():
  """compile_module(defer_cublas=True, defer_variants=True) skips unused GEMM/variant NVRTC builds."""
  calls: list[str] = []
  driver = object.__new__(cuda.CuPyDriver)
  driver.cp = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0), Device=nullcontext))
  driver._cache_lock = threading.Lock()
  driver._compiled_cache = {}
  driver._ptx_arch = "sm_80"
  driver._effective_compiler = lambda: "nvrtc"
  driver.ptx_compiled_count = driver.nvrtc_compiled_count = driver.nvcc_compiled_count = 0

  def fake_compile(code, *, approx_math=False):
    calls.append(code)
    entries = re.findall(r"void (parakeet_k\w+)\(int\* x\) \{ x\[0\] = (\d+);", code)
    return {name: (int(val), approx_math) for name, val in entries}

  driver._compile_nvrtc_binary = fake_compile
  driver._compile_nvcc_binary = lambda code: None
  driver._load_binary_module = lambda entries: SimpleNamespace(get_function=entries.__getitem__)

  def _src(val):
    return (
      cuda.PRELUDE
      + f'\nextern "C" __global__ PARAKEET_LAUNCH_BOUNDS(128, 2) void parakeet_kernel(int* x) {{ x[0] = {val}; }}'
    )

  lazy_calls = [0]

  def _lazy_v1():
    lazy_calls[0] += 1
    return _src(101)

  v0 = {"bm": 128, "bn": 128, "bk": 32, "threads": 256, "dynamic_smem_bytes": 0, "source": _src(100), "compiled": None}
  v1 = {
    "bm": 64,
    "bn": 64,
    "bk": 32,
    "threads": 128,
    "dynamic_smem_bytes": 0,
    "source": None,
    "source_fn": _lazy_v1,
    "compiled": None,
  }
  p_cublas = KernelPlan(
    None, _src(1), [], [], [], set(), extra={"tiled": {"gemm_storage": "float32", "variants": [v0, v1]}}
  )
  p_ew = KernelPlan(None, _src(2), [], [], [], set(), extra={})

  driver.compile_module([p_cublas, p_ew], defer_cublas=True, defer_variants=True)
  # Only p_ew compiled; cuBLASLt GEMM & all its variants skipped completely!
  assert p_ew.compiled == (2, False)
  assert p_cublas.compiled is None
  assert v0["compiled"] is None and v1["compiled"] is None
  assert lazy_calls[0] == 0
  assert driver.nvrtc_compiled_count == 1

  # On-demand compile ONLY winning variant 1 (materializing its lazy source once)
  fn1 = driver.compile_variant(p_cublas, 1)
  assert fn1 == (101, False)
  assert v1["compiled"] == (101, False)
  assert v0["compiled"] is None
  assert lazy_calls[0] == 1
  assert driver.nvrtc_compiled_count == 2


# ---------------------------------------------------------------------------
# 3. #601: CUDA lazy CPU fallback (-9) and CPU parallel canonical .o cache
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _LINUX_OR_MAC, reason="CUDA simulator requires POSIX")
def test_cuda_lazy_cpu_fallback_omits_dead_bodies_and_runs_small_inputs():
  """CUDA host modules omit dead CPU parakeet_body_* loops and lazily compile fallback -9 only if hit."""
  from parakeet.api import _backends, get_backend
  from parakeet.backends.cuda import CudaDevice

  @par.jit
  def affine_sq(x, y):
    return (x + y) * (x - y)

  prev_inst = CudaDevice._instance
  prev_backend = _backends.get("cuda")
  prev_backend_dev = prev_backend._device if prev_backend is not None else None
  prev_sim = os.environ.get("PARAKEET_CUDA_SIMULATE")
  try:
    os.environ["PARAKEET_CUDA_SIMULATE"] = "1"
    _ = get_backend("cuda").device()
    x_small = np.arange(16, dtype=np.float32)
    y_small = np.ones(16, dtype=np.float32) * 2.0
    # High device_threshold forces small arrays through the -9 lazy CPU fallback!
    with par.options(backend="cuda", device_threshold=100000):
      spec = affine_sq.specialize(x_small, y_small)
      # No eager CPU fallback body in host C source
      assert "static void parakeet_body_0(" not in spec.module.source
      assert "(-9, &c, 0," in spec.module.source
      out = np.asarray(affine_sq(x_small, y_small))
      np.testing.assert_allclose(out, (x_small + y_small) * (x_small - y_small))
      # Second call hits cached lazy fallback function directly
      out2 = np.asarray(affine_sq(x_small * 2.0, y_small))
      np.testing.assert_allclose(out2, (x_small * 2.0 + y_small) * (x_small * 2.0 - y_small))
  finally:
    if prev_sim is None:
      os.environ.pop("PARAKEET_CUDA_SIMULATE", None)
    else:
      os.environ["PARAKEET_CUDA_SIMULATE"] = prev_sim
    if prev_backend is not None:
      prev_backend._device = prev_backend_dev
    CudaDevice._instance = prev_inst


@pytest.mark.skipif(sys.platform == "win32", reason="split CPU builds use hidden ELF or Mach-O symbols")
def test_cpu_canonical_worker_obj_cache_reused_across_modules(tmp_path, monkeypatch):
  """Alpha-canonical CPU worker .o files are cached on disk and reused across distinct functions."""
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))

  @par.jit
  def pipe_a(x):
    a = np.cumsum(np.sin(x) + 1.0)
    b = np.cumsum(np.cos(a) * 2.0)
    c = np.cumsum(np.tanh(b * 0.1))
    return a, b, c

  @par.jit
  def pipe_b(y):
    u = np.cumsum(np.sin(y) + 1.0)
    v = np.cumsum(np.cos(u) * 2.0)
    w = np.cumsum(np.tanh(v * 0.1))
    return u, v, w

  x = np.linspace(0.0, 1.0, 4096, dtype=np.float64)
  user_dir = tmp_path / "user"
  with par.options(backend="multicore", num_threads=2, opt_level=3):
    ra = pipe_a(x)
    w_objs_after_a = sorted(p.name for p in user_dir.glob("parakeet_w_*.o"))
    assert len(w_objs_after_a) >= 3
    rb = pipe_b(x)
    w_objs_after_b = sorted(p.name for p in user_dir.glob("parakeet_w_*.o"))
  for a_arr, b_arr in zip(ra, rb, strict=True):
    np.testing.assert_allclose(np.asarray(a_arr), np.asarray(b_arr), rtol=1e-12)
  # pipe_b has different Python variable names and IR UIDs, yet reuses the exact same canonical worker .o files!
  assert w_objs_after_b == w_objs_after_a


def test_split_k_column_reduce_merge_parloop_correctness():
  """Split-K column reduction merges partition strips via a single-chunk -O3 ParLoop."""

  @par.jit
  def col_sum_and_seeded(x):
    return np.sum(x, axis=0), np.sum(x, axis=0, initial=np.float32(10.0))

  rng = np.random.default_rng(7)
  x = rng.standard_normal((2048, 32)).astype(np.float32)
  with par.options(backend="multicore", num_threads=4):
    s_unseeded, s_seeded = col_sum_and_seeded(x)
  np.testing.assert_allclose(np.asarray(s_unseeded), np.sum(x, axis=0), rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(np.asarray(s_seeded), np.sum(x, axis=0) + np.float32(10.0), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not _LINUX_OR_MAC, reason="CUDA simulator requires POSIX")
def test_cuda_host_loop_preserves_full_opt(monkeypatch):
  """#601: CUDA modules with real host CPU loops retain full host optimization (-O3)."""
  from parakeet.api import _backends, get_backend
  from parakeet.backends import toolchain
  from parakeet.backends.cuda import CudaDevice

  @par.jit
  def host_loop_kernel(x):
    n = len(x)
    out = np.empty(n, dtype=np.float64)
    acc = 0.0
    i = 0
    while i < n:
      acc = 0.9 * acc + x[i]
      out[i] = acc
      i += 1
    return out

  @par.jit
  def pure_gpu_kernel(x):
    return x * 2.0 + 1.0

  seen_opts: list[int | None] = []
  orig_compile = toolchain.compile_shared

  def spy_compile(*args, **kwargs):
    seen_opts.append(kwargs.get("opt_level"))
    return orig_compile(*args, **kwargs)

  monkeypatch.setattr(toolchain, "compile_shared", spy_compile)

  prev_inst = CudaDevice._instance
  prev_backend = _backends.get("cuda")
  prev_backend_dev = prev_backend._device if prev_backend is not None else None
  prev_sim = os.environ.get("PARAKEET_CUDA_SIMULATE")
  try:
    os.environ["PARAKEET_CUDA_SIMULATE"] = "1"
    _ = get_backend("cuda").device()
    x = np.linspace(0.0, 1.0, 64, dtype=np.float64)
    with par.options(backend="cuda", opt_level=3):
      seen_opts.clear()
      y = np.asarray(host_loop_kernel(x))
      # Host-loop CUDA module must NOT downgrade host C opt_level
      assert seen_opts and seen_opts[-1] is None
      seen_opts.clear()
      _ = pure_gpu_kernel.specialize(x)
      # Pure GPU module downgrades host C opt_level to 0 or 1
      assert seen_opts and seen_opts[-1] in (0, 1)
    ref = np.empty_like(x)
    acc = 0.0
    for i, xi in enumerate(x):
      acc = 0.9 * acc + xi
      ref[i] = acc
    np.testing.assert_allclose(y, ref, rtol=1e-12)
  finally:
    if prev_sim is None:
      os.environ.pop("PARAKEET_CUDA_SIMULATE", None)
    else:
      os.environ["PARAKEET_CUDA_SIMULATE"] = prev_sim
    if prev_backend is not None:
      prev_backend._device = prev_backend_dev
    CudaDevice._instance = prev_inst
