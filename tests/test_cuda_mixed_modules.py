"""Check CUDA module assembly and entry bindings without requiring a GPU."""

import re
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from parakeet.backends import cuda
from parakeet.backends.device import KernelPlan


def _source(value, *, bounds=False, prefix=""):
  attribute = "PARAKEET_LAUNCH_BOUNDS(256, 2) " if bounds else ""
  return (
    cuda.PRELUDE
    + "\n"
    + prefix
    + f'extern "C" __global__ {attribute}void parakeet_kernel(int* x) {{ x[0] = {value}; }}'
  )


def _plan(source, **extra):
  return KernelPlan(loop=None, source=source, scalars=[], bufs=[], errors=[], written=set(), extra=extra)


def _driver(mode="nvrtc"):
  # The fake compiler encodes a distinct sentinel for each entry, so a swapped
  # or missing binding is observable even when several plans share one module.
  calls = []
  driver = object.__new__(cuda.CuPyDriver)
  driver.cp = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0), Device=nullcontext))
  driver._cache_lock = threading.Lock()
  driver._compiled_cache = {}
  driver._ptx_arch = "sm_80"
  driver._effective_compiler = lambda: mode
  driver.ptx_compiled_count = driver.nvrtc_compiled_count = driver.nvcc_compiled_count = 0

  def compile_binary(code, *, approx_math=False):
    calls.append((code, approx_math))
    entries = re.findall(r"void (parakeet_k\w+)\(int\* x\) \{ x\[0\] = (\d+);", code)
    return {name: (int(value), approx_math) for name, value in entries}

  driver._compile_nvrtc_binary = compile_binary
  driver._compile_nvcc_binary = lambda code: None
  driver._load_binary_module = lambda entries: SimpleNamespace(get_function=entries.__getitem__)
  return driver, calls


@pytest.mark.parametrize("mode", ["nvrtc", "nvcc"])
def test_mixed_entries_keep_batches_and_cache_bindings(mode):
  driver, calls = _driver(mode)
  variant = {"source": _source(3)}
  bounded = _source(4, bounds=True)
  helper = _source(5, prefix="#define LOCAL_CONSTANT 5\n")
  plans = [
    _plan(_source(1), tiled={"variants": [variant]}),
    _plan(bounded, approx_math=True),
    _plan(_source(2)),
    _plan(helper),
    _plan(_source(1)),
    _plan(_source(1), approx_math=True),
    _plan(_source(6), approx_math=True),
  ]
  driver.compile_module(plans)
  assert [p.compiled for p in plans] == [
    (1, False),
    (4, True),
    (2, False),
    (5, False),
    (1, False),
    (1, True),
    (6, True),
  ]
  assert variant["compiled"] == (3, False)
  assert (helper, False) in calls
  assert any(fast and "PARAKEET_LAUNCH_BOUNDS(256, 2) void parakeet_k" in src for src, fast in calls)
  assert len(calls) == 3
  assert sorted((fast, src.count("void parakeet_k")) for src, fast in calls) == [
    (False, 1),
    (False, 3),
    (True, 3),
  ]
  assert driver.nvrtc_compiled_count == 7

  cached = [_plan(p.source, approx_math=p.extra.get("approx_math")) for p in plans]
  cached_variant = {"source": variant["source"]}
  cached[0].extra["tiled"] = {"variants": [cached_variant]}
  driver.compile_module(cached)
  assert [p.compiled for p in cached] == [p.compiled for p in plans]
  assert cached_variant["compiled"] is variant["compiled"]
  assert len(calls) == 3


@pytest.mark.parametrize("ptx_loaded", [False, True])
def test_mixed_modules_partition_after_ptx_selection(monkeypatch, ptx_loaded):
  driver, calls = _driver("ptx")
  first = _plan(_source(1))
  duplicate = _plan(first.source)
  plans = [first, _plan(_source(2, bounds=True)), _plan(_source(3)), _plan(_source(4)), duplicate]
  monkeypatch.setattr(cuda, "emit_ptx_entry_body", lambda p, **kw: "ptx" if p is first else None)
  driver._load_ptx_entries = lambda bodies, names: ["loaded"] if ptx_loaded else None
  driver.compile_module(plans)
  assert len(calls) == 1
  assert "PARAKEET_LAUNCH_BOUNDS(256, 2) void parakeet_k" in calls[0][0]
  assert first.compiled == ("loaded" if ptx_loaded else (1, False))
  assert duplicate.compiled is first.compiled
  assert [p.compiled for p in plans[1:4]] == [(2, False), (3, False), (4, False)]
  # Split-K is safe only for kernels compiled from CUDA source. Duplicates
  # and later cache hits must use the same launch convention as the original.
  later = _plan(first.source)
  driver.compile_module([later])
  single = _plan(first.source)
  assert driver.compile(single) is first.compiled
  for plan in (first, duplicate, later, single):
    assert bool(plan.extra.get("compiled_by_ptx")) == ptx_loaded
  assert driver.ptx_compiled_count == int(ptx_loaded)
  assert driver.nvrtc_compiled_count == 4 - int(ptx_loaded)


def test_only_standalone_entries_bind_variants_and_duplicates():
  driver, calls = _driver()
  variant = {"source": _source(2, bounds=True, prefix="#define LOCAL_VAR 2\n")}
  parent = _plan(_source(1, bounds=True, prefix="#define LOCAL_PARENT 1\n"), tiled={"variants": [variant]})
  duplicate = _plan(parent.source)
  driver.compile_module([parent, duplicate])
  assert len(calls) == 2
  assert parent.compiled is duplicate.compiled
  assert parent.compiled == (1, False)
  assert variant["compiled"] == (2, False)


def test_parallel_cache_hits_belong_to_one_module_preparation(monkeypatch, tmp_path):
  from parakeet import compilation

  monkeypatch.setattr(cuda.os, "cpu_count", lambda: 2)
  cache = cuda._CudaBinaryCache("test", "compiler", tmp_path)
  driver, _ = _driver()
  compile_binary = driver._compile_nvrtc_binary

  def lookup(source, **kwargs):
    key = cache.key_for(source)
    if cache.get(key) is None:
      cache.put(key, b"binary")
    return compile_binary(source, **kwargs)

  driver._compile_nvrtc_binary = lookup
  for kind in ("miss", "disk", "memory"):
    plans = [_plan(_source(i)) for i in range(8)]
    if kind == "disk":
      driver._compiled_cache.clear()
    with compilation.measure_compilation() as stats, compilation.cuda_preparation(None):
      driver.compile_module(plans)
    assert stats["cuda_preparations"] == 1
    assert stats["cuda_kernel_cache_hits"] == (8 if kind == "memory" else 0)
    assert stats["cuda_binary_cache_hits"] == (2 if kind == "disk" else 0)
    assert stats["cuda_binary_cache_misses"] == (2 if kind == "miss" else 0)
