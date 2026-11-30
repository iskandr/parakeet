"""Regression tests enforcing CPU/GPU benchmark symmetry (Issue #156)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

from benchmarks import diverse_suite, nanogpt_bench
from tools import gen_benchmark_figures

ROOT = Path(__file__).resolve().parent.parent


def test_diverse_suite_shared_parakeet_variants():
  """CPU and GPU runners in diverse_suite share one PARAKEET_VARIANTS registry."""
  expected_workloads = {"bilateral", "sinkhorn", "lorenz", "logreg"}
  assert set(diverse_suite.PARAKEET_VARIANTS) == expected_workloads
  for wl, variants in diverse_suite.PARAKEET_VARIANTS.items():
    assert len(variants) >= 2, f"{wl} should register at least 2 Parakeet styles"
    labels = [lbl for lbl, _ in variants]
    assert len(labels) == len(set(labels)), f"Duplicate variant labels in {wl}"
    assert all(lbl.startswith("Parakeet (") for lbl in labels)

  # Both CPU functions and run_gpu_suite iterate over PARAKEET_VARIANTS.
  gpu_src = inspect.getsource(diverse_suite.run_gpu_suite)
  for wl in expected_workloads:
    assert f'PARAKEET_VARIANTS["{wl}"]' in gpu_src

  for fn, wl in [
    (diverse_suite.bench_bilateral, "bilateral"),
    (diverse_suite.bench_sinkhorn, "sinkhorn"),
    (diverse_suite.bench_lorenz, "lorenz"),
    (diverse_suite.bench_logreg, "logreg"),
  ]:
    assert f'PARAKEET_VARIANTS["{wl}"]' in inspect.getsource(fn)


def test_nanogpt_bench_runs_symmetric_tiers():
  """nanogpt_bench includes functional & nn.Module Parakeet + PyTorch + JAX on CPU and CUDA."""
  src = inspect.getsource(nanogpt_bench.run_benchmark)
  for token in (
    "parakeet_batched_fp32",
    "parakeet_nn_module_fp32",
    "torch_eager_fp32",
    "torch_compile_fp32",
    "jax_jit_fp32",
  ):
    assert token in src


def test_modal_suite_runs_nanogpt_on_both_gpu_and_cpu():
  """tools/modal_suite_bench.py runs nanogpt_bench in both GPU and CPU suite functions."""
  src = (ROOT / "tools" / "modal_suite_bench.py").read_text()
  assert '"--device",\n        "cuda"' in src or "'--device', 'cuda'" in src
  assert '"--device",\n      "cpu"' in src or "'--device', 'cpu'" in src
  assert '("nanogpt", "cpu_suite_nanogpt.json")' in src


def test_check_parakeet_variant_symmetry_helper():
  """Verify symmetry checker flags mismatches and passes symmetric arms."""
  gpu_arms = [("Parakeet (A)", [1.0], "#0d9488", True), ("JAX jit", [2.0], "#7c3aed", False)]
  cpu_arms = [("Parakeet (A)", [10.0], "#0d9488", True), ("Numba", [12.0], "#2563eb", False)]
  assert gen_benchmark_figures.check_parakeet_variant_symmetry(gpu_arms, cpu_arms) == (set(), set())

  asym_cpu = [("Parakeet (A)", [10.0], "#0d9488", True), ("Parakeet (B)", [11.0], "#0d9488", True)]
  assert gen_benchmark_figures.check_parakeet_variant_symmetry(gpu_arms, asym_cpu) == (set(), {"Parakeet (B)"})


def test_array_suite_json_parakeet_symmetry():
  """Recorded unified suite JSONs register identical Parakeet variant sets on A100 and 32-core CPU."""
  gpu_p = ROOT / "docs" / "assets" / "suite-a100.json"
  cpu_p = ROOT / "docs" / "assets" / "suite-cpu32.json"
  if not gpu_p.exists() or not cpu_p.exists():
    return
  gpu_d = json.loads(gpu_p.read_text())
  cpu_d = json.loads(cpu_p.read_text())
  gpu_arr = gpu_d.get("stages", {}).get("array") or {}
  cpu_arr = cpu_d.get("stages", {}).get("array") or {}
  for task in ("nn", "rbf", "causal", "split", "cce"):
    g_pk = {
      r["method"]
      for r in gpu_arr.get("rows", [])
      if r.get("task") == task and (r["method"].startswith("pk-") or r["method"].lower().startswith("parakeet"))
    }
    c_pk = {
      r["method"]
      for r in cpu_arr.get("rows", [])
      if r.get("task") == task and (r["method"].startswith("pk-") or r["method"].lower().startswith("parakeet"))
    }
    assert g_pk == c_pk, f"Array task {task}: only_gpu={g_pk - c_pk}, only_cpu={c_pk - g_pk}"

  # nanoGPT stage is present on both GPU and CPU with matched configs and external comparators.
  gpu_ng = (gpu_d.get("stages", {}).get("nanogpt") or {}).get("configs", {})
  cpu_ng = (cpu_d.get("stages", {}).get("nanogpt") or {}).get("configs", {})
  assert set(gpu_ng) == set(cpu_ng) and len(gpu_ng) >= 2
  for cfg_name in gpu_ng:
    assert "parakeet_batched_fp32" in gpu_ng[cfg_name]
    assert "parakeet_batched_fp32" in cpu_ng[cfg_name]
    assert "parakeet_nn_module_fp32" in cpu_ng[cfg_name]
    assert "torch_compile_fp32" in gpu_ng[cfg_name] and "torch_compile_fp32" in cpu_ng[cfg_name]
    assert "jax_jit_fp32" in gpu_ng[cfg_name] and "jax_jit_fp32" in cpu_ng[cfg_name]
