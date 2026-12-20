"""First-call accounting, including work deferred until CUDA dispatch."""

from types import SimpleNamespace

import numpy as np
import pytest

import parakeet as par
from benchmarks.harness import time_callable
from parakeet import compilation
from parakeet.backends import cuda
from tools.render_release_benchmarks import Workload, compilation_table


def _spec(plan=None):
  module = SimpleNamespace(kernels=[SimpleNamespace(device=plan)])
  spec = SimpleNamespace(compile_phases_ms={}, module=module)
  compilation.record_specialization(spec, 0.0, 0.25)
  return spec


def _clock(monkeypatch, *times):
  monkeypatch.setattr(compilation, "perf_counter", iter(times).__next__)


def test_specializations_and_warm_reuse():
  @par.jit
  def square_plus_one(x):
    return x * x + 1

  x = np.arange(12, dtype=np.float64)
  with par.options(backend="c"):
    with par.measure_compilation() as total:
      first = time_callable(lambda: square_plus_one(x), repeats=2)
      original = square_plus_one.specialize(x)
      snapshot = dict(original.compile_phases_ms)
      with par.measure_compilation() as warm:
        np.testing.assert_array_equal(square_plus_one(x), x * x + 1)
      with par.measure_compilation() as next_dtype:
        square_plus_one(x.astype("f"))
  cold = first["first_call_compilation"]
  assert cold["specializations"] == next_dtype["specializations"] == 1
  assert total["specializations"] == 2
  assert cold["combined_compile_ms"] == cold["total_compile_ms"] == snapshot["total_compile_ms"]
  assert cold["deferred_cuda_ms"] == 0
  assert cold["combined_compile_ms"] <= first["first_call_s"] * 1000 + 0.06
  assert original.compile_phases_ms == snapshot
  assert not any(warm.values())


def test_nested_times_are_unioned_and_scopes_are_independent(monkeypatch):
  _clock(monkeypatch, 1, 2, 4, 5, 7, 8)
  with par.measure_compilation() as total:
    spec = _spec()
    with compilation.cuda_preparation(spec):
      with par.measure_compilation() as inner, compilation.cuda_preparation(spec):
        compilation.record_cache_event("kernel_hit")
    with compilation.cuda_preparation(spec):
      pass
  assert inner["combined_compile_ms"] == 2000
  assert inner["specializations"] == 0
  assert total["cuda_kernel_cache_hits"] == 1
  assert total["deferred_cuda_ms"] == 5000
  assert total["total_compile_ms"] == 250
  assert total["combined_compile_ms"] == 5250
  assert spec.compile_phases_ms == total


def test_device_preparation_during_backend_build_is_not_counted_twice(monkeypatch):
  _clock(monkeypatch, 2, 4)
  with par.measure_compilation() as stats:
    with compilation.cuda_preparation(None):
      pass
    compilation.record_specialization(SimpleNamespace(compile_phases_ms={}), 1, 3)
  assert stats["total_compile_ms"] == 2000
  assert stats["deferred_cuda_ms"] == 1000
  assert stats["combined_compile_ms"] == 3000


def test_eager_setup_compiles_before_pinning(monkeypatch):
  plan = SimpleNamespace(compiled=None, extra={"tiled": {"gemm_storage": True}})
  spec = _spec(plan)
  device = object.__new__(cuda.CudaDevice)
  device._native = object()
  device._state = SimpleNamespace(stack=[])
  device.driver = SimpleNamespace(compile_module=lambda plans: setattr(plans[0], "compiled", True))
  _clock(monkeypatch, 1, 1.125)

  class Pinning(Exception):
    pass

  def stop_at_pinning(*args):
    raise Pinning

  monkeypatch.setattr(cuda.DeviceBase, "begin_call", stop_at_pinning)
  with par.measure_compilation() as stats, pytest.raises(Pinning):
    device.begin_call(spec, [])
  assert plan.compiled
  assert stats["deferred_cuda_ms"] == 125
  assert spec.compile_phases_ms["combined_compile_ms"] == 375


@pytest.mark.parametrize("batch", [True, False])
def test_lazy_module_and_single_kernel_fallback(monkeypatch, batch):
  plan = SimpleNamespace(compiled=None, extra={})
  spec = _spec(plan)
  device = object.__new__(cuda.CudaDevice)
  device._state = SimpleNamespace(stack=[SimpleNamespace(spec=spec)])
  device.driver = SimpleNamespace(compile=lambda plan: "single")
  if batch:
    device.driver.compile_module = lambda plans: setattr(plans[0], "compiled", "module")
  _clock(monkeypatch, 1, 1.5)

  class ReadyToLaunch(Exception):
    pass

  def stop_before_launch(plan):
    raise ReadyToLaunch

  monkeypatch.setattr(cuda, "_build_fast_meta", stop_before_launch)
  for _ in range(2):
    with pytest.raises(ReadyToLaunch):
      device.run(plan, 0, 1, 1)
  assert plan.compiled == ("module" if batch else "single")
  assert spec.compile_phases_ms["cuda_preparations"] == 1
  assert spec.compile_phases_ms["deferred_cuda_ms"] == 500


def test_report_distinguishes_missing_data_from_reuse():
  workload = Workload("test")
  arm = workload.arms["A100"]["Parakeet"] = {"first_call_s": 3}
  assert compilation_table(workload) == []
  arm["first_call_compilation"] = _spec().compile_phases_ms
  assert "Parakeet | A100 | 250.000 | 0.000 | 250.000 | 0 | 0" in "\n".join(compilation_table(workload))


def test_specialized_benchmark_harnesses_record_first_call_only():
  from benchmarks import bio_head_to_head, diverse_suite, isovar_bench, scientific_suite

  def f():
    _spec()
    return 42

  for suite in (scientific_suite, bio_head_to_head):
    syncs = []
    cpu = suite._bench(f, repeats=2)
    gpu = suite._bench_gpu(f, repeats=2, warmup=2, sync=lambda: syncs.append(True))
    assert len(syncs) == 4
    assert cpu["first_call_compilation"]["specializations"] == gpu["first_call_compilation"]["specializations"] == 1
  for suite in (diverse_suite, isovar_bench):
    row = suite._time_fn(f, repeats=2)
    assert row["first_call_compilation"]["specializations"] == 1


def test_array_comparison_counts_deferred_work_at_sync(monkeypatch):
  from benchmarks import release_comparison

  values = np.arange(3)
  monkeypatch.setattr(release_comparison, "cases", lambda **kwargs: [("nn", (values,), values)])

  def sync(out):
    if out is not None:
      with compilation.cuda_preparation(None):
        compilation.record_cache_event("binary_hit")

  def adapters(*args, **kwargs):
    for name in ("parakeet-numpy", "numpy"):
      yield name, lambda: values, sync, np.asarray

  monkeypatch.setattr(release_comparison, "adapters", adapters)
  row, baseline = release_comparison.run("cpu", repeats=2)["rows"]
  assert row["first_call_compilation"]["cuda_binary_cache_hits"] == 1
  assert len(row["samples_ms"]) == len(baseline["samples_ms"]) == 2
  assert "first_call_compilation" not in baseline


def test_inherited_context_stops_recording_after_exit():
  from contextvars import copy_context

  with par.measure_compilation() as outer:
    with par.measure_compilation() as inner:
      inherited = copy_context()
      observer = compilation._observers.get()[-1]
      _spec()
    inherited.run(_spec)

    def prepare():
      with compilation.cuda_preparation(None):
        compilation.record_cache_event("kernel_hit")

    inherited.run(prepare)
    assert not observer.cache
  assert outer["cuda_kernel_cache_hits"] == 1
  assert inner["specializations"] == 1
  assert outer["specializations"] == 2
  assert not observer.host and not observer.cuda
