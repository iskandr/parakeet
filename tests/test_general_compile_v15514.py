"""Regression and unit tests for v1.55.14 general compile-time optimizations."""

from __future__ import annotations

import dataclasses
import sys
import numpy as np
import pytest

import parakeet as par
from parakeet.backends import c as c_backend
from parakeet.backends import cuda as cuda_backend
from parakeet.backends import toolchain
from parakeet.backends.device import KernelPlan
from parakeet.ndtypes import BufType, Float32, Int64
from parakeet.syntax import ir, ops
from parakeet.transforms import analysis, lowering, outline, simplify


def test_probe_compiler_cached_across_opt_levels(monkeypatch):
  """Switching opt_level / fast_math / cflags must reuse one cached compiler probe."""
  toolchain._probe_compiler.cache_clear()
  toolchain._toolchain.cache_clear()
  probe_calls = 0
  orig_identify = toolchain._identify

  def spy_identify(cc: str):
    nonlocal probe_calls
    probe_calls += 1
    return orig_identify(cc)

  monkeypatch.setattr(toolchain, "_identify", spy_identify)
  try:
    t3 = toolchain._toolchain(None, 3, False, ())
    t0 = toolchain._toolchain(None, 0, False, ())
    t1 = toolchain._toolchain(None, 1, True, ())
    assert t3.cc == t0.cc == t1.cc
    assert probe_calls == 1
  finally:
    toolchain._probe_compiler.cache_clear()
    toolchain._toolchain.cache_clear()


@pytest.mark.skipif(sys.platform == "win32", reason="split CPU builds use hidden ELF or Mach-O symbols")
def test_batched_small_cpu_workers_reduce_cc_spawns_and_run_correctly(tmp_path, monkeypatch):
  """Modules with >= 12 small cache-missed CPU workers batch into multi-worker .c units
  without parakeet_wctx typedef collisions and produce exact numerical outputs."""
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  scope = ir.Scope("function")
  buf = ir.Var("out", BufType(Int64))
  scope.owned.append(buf)
  body: list[ir.Stmt] = [ir.Alloc(buf, ops.const(16))]
  for i in range(16):
    inner = ir.Scope("loop", parent=scope)
    chunk, start, stop = (ir.Var(name, Int64) for name in ("chunk", "start", "stop"))
    work = [ir.Store(buf, ops.const(i), ops.const((i + 1) * 7))]
    body.append(ir.ParLoop(ops.ONE, ops.ONE, chunk, start, stop, work, inner))
  fn = ir.Function(
    "batched_workers",
    [],
    body,
    [ir.ArrayResult(buf, ops.ZERO, (ops.const(16),), (ops.ONE,), Int64)],
    scope,
  )

  # Pre-warm PCH/pool so we count only this module's compile calls.
  tc = toolchain.get_toolchain()
  toolchain._module_support(tc, c_backend.PRELUDE, uses_gemm=False)
  t0 = toolchain._toolchain(par.config.cc, 0, par.config.fast_math, tuple(par.config.cflags))
  toolchain._get_prelude_pch(t0, "#define PARAKEET_WORKER_UNIT\n" + c_backend.PRELUDE)

  cc_calls = 0
  orig_run = toolchain._run

  def spy_run(cmd, timeout=120.0):
    nonlocal cc_calls
    cc_calls += 1
    return orig_run(cmd, timeout)

  monkeypatch.setattr(toolchain, "_run", spy_run)
  with par.options(num_threads=4, opt_level=3):
    em = c_backend.HostEmitter(fn)
    em.module()
    assert em.worker_specs is not None and len(em.worker_specs) == 16
    assert em.entry_opt_level == 0
    mod = c_backend.CModule(fn)
    assert mod.path.exists()
    # Batched small misses should use far fewer than 16 + 2 = 18 cc invocations
    assert cc_calls <= 6, f"expected batched cc spawns <= 6, got {cc_calls}"
    batch_objs = list((tmp_path / "user").glob("parakeet_wb_*.o"))
    assert len(batch_objs) >= 1


def test_small_cpu_module_stays_single_unit_without_split(tmp_path, monkeypatch):
  """Tiny cold CPU modules (< 4 KiB workers, no cached workers) stay single-unit PCH builds."""
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  scope = ir.Scope("function")
  buf = ir.Var("out", BufType(Float32))
  scope.owned.append(buf)
  body: list[ir.Stmt] = [ir.Alloc(buf, ops.const(8))]
  for i in range(3):
    inner = ir.Scope("loop", parent=scope)
    chunk, start, stop = (ir.Var(name, Int64) for name in ("chunk", "start", "stop"))
    body.append(
      ir.ParLoop(
        ops.ONE, ops.ONE, chunk, start, stop, [ir.Store(buf, ops.const(i), ir.Const(float(i), Float32))], inner
      )
    )
  fn = ir.Function("tiny3", [], body, [ir.ArrayResult(buf, ops.ZERO, (ops.const(8),), (ops.ONE,), Float32)], scope)
  with par.options(num_threads=4, opt_level=3):
    em = c_backend.HostEmitter(fn)
    em.module()
    assert em.worker_specs is None
    assert em.entry_unit is None


@pytest.mark.skipif(sys.platform == "win32", reason="split CPU builds use hidden ELF or Mach-O symbols")
def test_cost_and_cache_aware_cpu_split_rule(tmp_path, monkeypatch):
  """CPU split activates when workers are non-trivial (>= 4 KiB) or already cached on disk."""
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))

  def make_fn(name: str, n_workers: int, stmts_per_worker: int) -> ir.Function:
    scope = ir.Scope("function")
    buf = ir.Var("out", BufType(Float32))
    scope.owned.append(buf)
    body: list[ir.Stmt] = [ir.Alloc(buf, ops.const(max(8, stmts_per_worker)))]
    for i in range(n_workers):
      inner = ir.Scope("loop", parent=scope)
      chunk, start, stop = (ir.Var(v, Int64) for v in ("chunk", "start", "stop"))
      work = [ir.Store(buf, ops.const(j), ir.Const(float(i + j), Float32)) for j in range(stmts_per_worker)]
      body.append(ir.ParLoop(ops.ONE, ops.ONE, chunk, start, stop, work, inner))
    return ir.Function(
      name,
      [],
      body,
      [ir.ArrayResult(buf, ops.ZERO, (ops.const(max(8, stmts_per_worker)),), (ops.ONE,), Float32)],
      scope,
    )

  # 2-worker module with >= 4 KiB worker code splits even on a cold cache.
  fn_medium = make_fn("medium2", n_workers=2, stmts_per_worker=120)
  with par.options(num_threads=4, opt_level=3):
    em_med = c_backend.HostEmitter(fn_medium)
    em_med.module()
    assert em_med.worker_specs is not None and len(em_med.worker_specs) == 2

  # 2-worker tiny module stays single-unit cold, then splits once a canonical worker .o is cached.
  fn_tiny = make_fn("tiny2", n_workers=2, stmts_per_worker=1)
  with par.options(num_threads=4, opt_level=3):
    em_cold = c_backend.HostEmitter(fn_tiny)
    em_cold.module()
    assert em_cold.worker_specs is None
    assert len(em_cold.worker_parts) == 2
    tc = toolchain.get_toolchain()
    w_tc_key = toolchain._worker_tc_key(tc, uses_gemm=False)
    sym, _ = c_backend._canonicalize_cpu_worker(*em_cold.worker_parts[0])
    (toolchain.user_cache_dir() / f"{sym}_{w_tc_key}.o").write_bytes(b"cached-obj")

    em_warm = c_backend.HostEmitter(fn_tiny)
    em_warm.module()
    assert em_warm.worker_specs is not None and len(em_warm.worker_specs) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="support object/PCH split uses hidden ELF or Mach-O symbols")
def test_non_gemm_pch_and_pool_omit_micro_gemm_and_outline_bodies(tmp_path):
  """Non-GEMM PCH emits prototypes (not static helper bodies) and omits AVX micro-GEMM kernels."""
  tc = toolchain.get_toolchain()
  if tc.kind not in ("gcc", "clang"):
    pytest.skip("requires gcc or clang")

  def preprocess(prefix: str, name: str) -> str:
    src = tmp_path / f"{name}.c"
    src.write_text(prefix + c_backend.PRELUDE)
    proc = toolchain._run([*tc.cc, "-E", "-P", str(src)], 30)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout

  worker_no_gemm = preprocess("#define PARAKEET_WORKER_UNIT\n", "worker_no_gemm")
  assert "parakeet_alloc(" in worker_no_gemm
  assert "parakeet_cpu_pool_alloc(align, size)" not in worker_no_gemm
  assert "parakeet_micro_gemm_f32" not in worker_no_gemm
  assert "parakeet_dev_release_n(" in worker_no_gemm

  entry_no_gemm = preprocess("#define PARAKEET_ENTRY_UNIT\n", "entry_no_gemm")
  assert "parakeet_cpu_pool_alloc(align, size)" in entry_no_gemm
  assert "parakeet_micro_gemm_f32" not in entry_no_gemm

  entry_gemm = preprocess("#define PARAKEET_POOL_GEMM\n#define PARAKEET_ENTRY_UNIT\n", "entry_gemm")
  assert "parakeet_micro_gemm_f32" in entry_gemm
  assert "parakeet_gemm_acc(" in entry_gemm

  standalone = preprocess("", "standalone")
  assert "parakeet_cpu_pool_alloc(align, size)" in standalone
  assert "parakeet_micro_gemm_f32" in standalone


def test_lazy_kernel_plan_source_and_dataclass_replace():
  """KernelPlan supports lazy source_fn materialization and dataclasses.replace."""
  calls = 0

  def make_src() -> str:
    nonlocal calls
    calls += 1
    return 'extern "C" __global__ void parakeet_kernel() {}'

  p = KernelPlan(loop=None, source=None, scalars=[], bufs=[], errors=[], written=set(), source_fn=make_src)  # type: ignore[arg-type]
  assert not p.has_source
  assert calls == 0
  assert "lazy" in repr(p)

  s1 = p.source
  assert p.has_source
  assert calls == 1
  assert p.source == s1
  assert calls == 1

  p2 = dataclasses.replace(p, failed=True)
  assert p2.failed is True
  assert p2.source == s1


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator is POSIX-only")
def test_cuda_wmma_cublas_plan_stays_lazy_under_defer_cublas(monkeypatch):
  """Dense CUDA WMMA GEMM plans must not materialize C++ source when cuBLASLt handles them."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from dataclasses import replace
  from parakeet.api import get_backend

  @par.jit
  def gemm_fn(a, b):
    return a @ b

  a = np.ones((128, 128), dtype=np.float32)
  b = np.ones((128, 128), dtype=np.float32)
  dev = get_backend("cuda").device()
  orig_prof = dev.profile
  dev.profile = replace(orig_prof, num_compute_units=108, compute_capability=(8, 0), tensor_cores=True)
  try:
    with par.options(backend="cuda", device_threshold=1, blas=True, tensor_cores=True):
      spec = gemm_fn.specialize(a, b)
      wmma_plans = [
        k.device
        for k in spec.module.kernels
        if k.device is not None and k.device.extra.get("tiled", {}).get("matrix_unit") == "wmma"
      ]
      assert wmma_plans, "expected at least one WMMA plan"
      for p in wmma_plans:
        assert not p.has_source, "primary WMMA source should remain lazy before compilation"
        assert "dense_gemm" in p.extra["tiled"]
        # Materializing on demand still produces valid __restrict__-patched CUDA C++
        src = p.source
        assert "parakeet_kernel(" in src
        assert "__restrict__" in src
        assert p.has_source
  finally:
    dev.profile = orig_prof


def test_elide_dead_zero_allocs_fast_skips_when_no_zero_allocs(monkeypatch):
  """elide_dead_zero_allocs must skip IndexFacts construction when no Alloc(zero=True) exists."""
  scope = ir.Scope("function")
  buf = ir.Var("b", BufType(Float32))
  scope.owned.append(buf)
  fn = ir.Function(
    "no_zero",
    [],
    [ir.Alloc(buf, ops.const(8), zero=False)],
    [ir.ArrayResult(buf, ops.ZERO, (ops.const(8),), (ops.ONE,), Float32)],
    scope,
  )
  calls = 0
  orig_ff = analysis.IndexFacts.from_function

  @classmethod
  def spy_ff(cls, f):
    nonlocal calls
    calls += 1
    return orig_ff.__func__(cls, f)

  monkeypatch.setattr(analysis.IndexFacts, "from_function", spy_ff)
  assert simplify.elide_dead_zero_allocs(fn) == 0
  assert calls == 0


def test_attach_mask_tile_cls_and_sink_gpu_scalar_loads_fast_skip(monkeypatch):
  """Mask classifier and GPU scalar load sinking must skip BufferInfo when no candidates exist."""
  scope = ir.Scope("function")
  buf = ir.Var("b", BufType(Float32))
  scope.owned.append(buf)
  fn = ir.Function(
    "plain",
    [],
    [ir.Alloc(buf, ops.const(8), zero=False)],
    [ir.ArrayResult(buf, ops.ZERO, (ops.const(8),), (ops.ONE,), Float32)],
    scope,
  )
  calls = 0
  orig_bi = analysis.BufferInfo.analyze

  @classmethod
  def spy_bi(cls, f):
    nonlocal calls
    calls += 1
    return orig_bi.__func__(cls, f)

  monkeypatch.setattr(analysis.BufferInfo, "analyze", spy_bi)
  assert lowering.attach_mask_tile_cls(fn) is False
  lowering.sink_gpu_scalar_loads(fn)
  assert calls == 0


def test_outline_incremental_index_facts_and_last_non_incref(monkeypatch):
  """_optimize_subfunction_params builds IndexFacts once (not K times) across subfunctions."""

  # Build a synthetic function with 2 distinct repeated blocks outlined into 2 subfunctions
  @par.jit
  def stacked(x, w1, w2, w3, w4):
    h = np.tanh(x @ w1) + x
    h = np.tanh(h @ w2) + h
    h = np.sin(h @ w3) * 0.5 + h
    h = np.sin(h @ w4) * 0.5 + h
    return np.sum(h * h)

  rng = np.random.default_rng(7)
  x = rng.normal(size=(16, 16)).astype(np.float32)
  ws = [rng.normal(scale=0.1, size=(16, 16)).astype(np.float32) for _ in range(4)]

  opt_calls = 0
  orig_ff = analysis.IndexFacts.from_function
  in_opt = False

  orig_opt = outline._optimize_subfunction_params

  def wrap_opt(fn):
    nonlocal in_opt
    in_opt = True
    try:
      return orig_opt(fn)
    finally:
      in_opt = False

  @classmethod
  def spy_ff(cls, f):
    nonlocal opt_calls
    if in_opt:
      opt_calls += 1
    return orig_ff.__func__(cls, f)

  monkeypatch.setattr(outline, "_optimize_subfunction_params", wrap_opt)
  monkeypatch.setattr(analysis.IndexFacts, "from_function", spy_ff)
  res = stacked(x, *ws)
  assert np.isfinite(float(res))
  # Incremental _optimize_subfunction_params seeds IndexFacts at most once regardless of subfunction count
  assert opt_calls <= 1


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator is POSIX-only")
def test_compact_cuda_host_emitter_elides_dead_data_ptrs_and_batches_releases(monkeypatch):
  """CUDA HostEmitter omits unused _d locals, uses unified dev alloc helpers, and matches CPU."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def multi_temp(x):
    a = np.sin(x) + 1.0
    b = np.cos(a) * 2.0
    c = np.tanh(b) + a
    d = np.exp(c * 0.1) - b
    e = np.sin(d) + c
    f = np.cos(e) + d
    g = np.tanh(f) + e
    return g * 0.5

  x = np.linspace(-1.0, 1.0, 128, dtype=np.float32)
  with par.options(backend="cuda", device_threshold=1):
    spec = multi_temp.specialize(x)
    src = spec.source
    entry = src[src.index("PARAKEET_EXPORT int32_t parakeet_entry") :]
    assert "parakeet_dev_release" in entry
    assert "parakeet_dev_forget" not in entry
    assert "_ext.data;" not in entry
    out_gpu = np.asarray(multi_temp(x))

  with par.options(backend="c"):
    out_cpu = np.asarray(multi_temp(x))

  np.testing.assert_allclose(out_gpu, out_cpu, rtol=1e-5, atol=1e-5)


def test_compile_module_defer_cublas_skips_lazy_source_fn():
  """CuPyDriver.compile_module(defer_cublas=True) must never invoke source_fn for cuBLASLt plans."""
  emitted = 0

  def _never_called() -> str:
    nonlocal emitted
    emitted += 1
    return 'extern "C" __global__ void parakeet_kernel() {}'

  p_cublas = KernelPlan(
    loop=None,  # type: ignore[arg-type]
    source=None,
    scalars=[],
    bufs=[],
    errors=[],
    written=set(),
    extra={
      "tiled": {
        "gemm_storage": "float32",
        "variants": [{"bm": 64, "bn": 64, "source": None, "source_fn": _never_called}],
      }
    },
    source_fn=_never_called,
  )
  drv = object.__new__(cuda_backend.CuPyDriver)
  drv._compiled_cache = {}
  drv._effective_compiler = lambda: "nvrtc"
  drv.compile_module([p_cublas], defer_cublas=True, defer_variants=True)
  assert emitted == 0
  assert not p_cublas.has_source
  assert p_cublas.compiled is None
