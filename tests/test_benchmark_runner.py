"""The unified benchmark bundle only contains measurements from this invocation."""

import json
import subprocess
from pathlib import Path

import pytest

from benchmarks import __main__ as runner


@pytest.mark.parametrize("failure", ["exit", "missing", "invalid", "empty", "accuracy"])
def test_failed_stage_cannot_reuse_old_results(tmp_path, monkeypatch, failure):
  (tmp_path / "trees_cpu.json").write_text('{"datasets":{"stale":{}}}')
  monkeypatch.setattr(runner, "system_provenance", lambda _: {})

  def child(cmd, **kwargs):
    output = Path(cmd[cmd.index("--json") + 1])
    if "benchmarks.pandas_suite" in cmd:
      output.write_text('{"workloads":{"fresh":{}}}')
    elif failure == "exit":
      output.write_text('{"datasets":{"partial":{}}}')
      raise subprocess.CalledProcessError(7, cmd)
    elif failure == "invalid":
      output.write_text("invalid json")
    elif failure == "empty":
      output.write_text('{"datasets":{}}')
    elif failure == "accuracy":
      output.write_text('{"datasets":{"fresh":{"jit":{"error":"AssertionError: mismatch"}}}}')

  monkeypatch.setattr(subprocess, "run", child)
  assert runner.main(["--benchmarks", "trees,pandas", "--out-dir", str(tmp_path)]) == 1
  data = json.loads((tmp_path / "suite_cpu.json").read_text())
  assert list(data["failures"]) == ["trees_cpu"]
  assert data["stages"]["pandas"] == {"workloads": {"fresh": {}}}
  if failure == "accuracy":
    assert data["failures"]["trees_cpu"]["rows"][0]["error"] == "AssertionError: mismatch"
  else:
    assert "trees" not in data["stages"]
    expected = {"failure": data["failures"]["trees_cpu"]}
    if failure == "exit":
      expected["partial"] = {"datasets": {"partial": {}}}
      assert expected["failure"]["returncode"] == 7
    assert json.loads((tmp_path / "trees_cpu.json").read_text()) == expected


def test_gpu_array_partial_provider_failure(tmp_path, monkeypatch):
  monkeypatch.setattr(runner, "system_provenance", lambda _: {})
  (tmp_path / "gpu_array_faiss.json").write_text('{"rows":[{"method":"stale"}]}')

  def child(cmd, **kwargs):
    provider = cmd[3]
    if provider == "faiss":
      raise subprocess.CalledProcessError(23, cmd)
    Path(cmd[4]).write_text(json.dumps({"rows": [{"method": provider}]}))

  monkeypatch.setattr(subprocess, "run", child)
  assert runner.main(["--device", "cuda", "--benchmarks", "array", "--out-dir", str(tmp_path)]) == 1
  bundle = json.loads((tmp_path / "suite_cuda.json").read_text())
  assert list(bundle["failures"]) == ["array_gpu_faiss"]
  assert bundle["failures"]["array_gpu_faiss"]["returncode"] == 23
  assert [r["method"] for r in bundle["stages"]["array"]["rows"]] == ["array", "torch", "jax", "keops"]


def test_jax_comparisons_match_reference():
  pytest.importorskip("jax")
  import numpy as np

  from benchmarks.release_comparison import _jax_comparisons, broadcast

  rng = np.random.default_rng(123)
  x, y, values = (rng.normal(size=s).astype("f") for s in [(129, 8), (73, 8), (73, 4)])
  q, k, v = rng.normal(size=(3, 2, 3, 11, 64)).astype("f")
  for task, args in [
    ("nn", (x, y)),
    ("rbf", (x, y, values)),
    ("causal", (q, k, v)),
    ("cce", (x, y.T, rng.integers(len(y), size=len(x)))),
    ("split", (rng.integers(256, size=len(x)), x[:, 0], x[:, 1] ** 2)),
  ]:
    for _, call, sync, host in _jax_comparisons(task, args, "cpu", False):
      output = call()
      sync(output)
      np.testing.assert_allclose(host(output), broadcast(np, task, args), atol=2e-5, rtol=2e-5)


def test_process_failure_preserves_fresh_diagnostic_rows(tmp_path, monkeypatch):
  monkeypatch.setattr(runner, "system_provenance", lambda _: {})
  partial = {"datasets": {"valid": {"median_ms": 2}, "bad": {"error": "wrong output"}}}

  def child(cmd, **kwargs):
    path = Path(cmd[cmd.index("--output") + 1]) if "--output" in cmd else Path(cmd[cmd.index("--json") + 1])
    path.write_text(json.dumps(partial))
    raise subprocess.CalledProcessError(1, cmd)

  monkeypatch.setattr(subprocess, "run", child)
  assert runner.main(["--benchmarks", "trees", "--out-dir", str(tmp_path)]) == 1
  bundle = json.loads((tmp_path / "suite_cpu.json").read_text())
  assert "trees" not in bundle["stages"]
  assert bundle["failures"]["trees_cpu"]["rows"][0]["error"] == "wrong output"
  assert json.loads((tmp_path / "trees_cpu.json").read_text())["partial"] == partial


@pytest.mark.parametrize("arm", ["Parakeet (native torch.Tensor)", "PyTorch eager", "torch.compile"])
def test_torch_interop_diagnostic_capture_covers_all_arms(tmp_path, monkeypatch, arm):
  torch = pytest.importorskip("torch")
  import numpy as np

  from benchmarks import torch_interop

  monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")
  monkeypatch.setenv("OMP_NUM_THREADS", "4")

  rng = np.random.default_rng(146)
  x = rng.standard_normal((16, 8), dtype=np.float32)
  weight = rng.standard_normal((12, 8), dtype=np.float32) / np.float32(4)
  bias = rng.standard_normal(12, dtype=np.float32)
  args = tuple(torch.from_numpy(a) for a in (x, weight, bias))
  linear, activation, mean = torch_interop._projection_stages(*args)
  expected = np.tanh(x.astype("d") @ weight.T + bias).mean(axis=-1)
  actual = mean.numpy().copy()
  actual[3] += 1e-3  # exceed both atol and rtol on row 3

  detail = torch_interop._capture_projection_failure(
    arm,
    "cpu",
    4,
    actual,
    expected,
    args,
    stages=(linear, activation),
    intermediates_source="same_call" if arm == "PyTorch eager" else "recomputed_stages",
  )
  assert detail is not None
  assert detail["arm"] == arm
  assert detail["device"] == "cpu"
  assert detail["requested_threads"] == 4
  assert detail["torch"] == str(torch.__version__)
  assert isinstance(detail["torch_config"], str) and len(detail["torch_config"]) > 0
  assert "cpu_capability" in detail
  assert "parakeet_blas" in detail
  assert detail["env"]["OPENBLAS_NUM_THREADS"] == "4"
  assert detail["env"]["OMP_NUM_THREADS"] == "4"
  assert detail["failed_rows"] == [3]
  assert detail["first_failed_row"] == 3
  assert detail["max_abs_error"] >= 9e-4
  assert detail["first_failed_abs_error"] >= 9e-4
  assert np.isfinite(detail["max_rel_error"])
  assert len(detail["mean"]) == 1 and len(detail["reference"]) == 1
  assert len(detail["linear"]) == 1 and len(detail["activation"]) == 1
  stage_errs = detail["stage_max_abs_error"]
  assert stage_errs["linear_vs_f64"] < 1e-4
  assert stage_errs["tanh_from_linear_vs_f64"] < 1e-4
  assert stage_errs["mean_from_activation_vs_f64"] >= 9e-4

  # Verify end-to-end failure JSON write on a non-eager arm in run()
  if arm == "Parakeet (native torch.Tensor)":
    out_json = tmp_path / "torch_interop_fail.json"
    orig_jit = torch_interop.par.jit

    def perturbed_jit(fn):
      if fn is torch_interop.projection:

        def bad_pk(tx, tw, tb):
          y = torch_interop.projection(tx, tw, tb).clone()
          y[7] += 1e-3
          return y

        return bad_pk
      return orig_jit(fn)

    monkeypatch.setattr(torch_interop.par, "jit", perturbed_jit)
    with pytest.raises(AssertionError, match="Parakeet \\(native torch.Tensor\\) projection on cpu"):
      torch_interop.run("cpu", 1, 1, failure_output=out_json)
    payload = json.loads(out_json.read_text())
    captured = payload["workloads"]["projection"]["arms"]["Parakeet (native torch.Tensor)"]
    assert 7 in captured["failed_rows"]
    assert captured["arm"] == "Parakeet (native torch.Tensor)"
    assert captured["env"]["OMP_NUM_THREADS"] == "4"
    assert isinstance(captured["torch_config"], str) and captured["torch_config"]
    assert "linear" in captured and "activation" in captured


def test_pairwise_fold_allocations_resolves_for_range_strip():
  import numpy as np

  from benchmarks.gpu_pairwise_fold import allocations
  from parakeet.ndtypes import BufType, Float32, Int64
  from parakeet.syntax import ir, ops

  root = ir.Scope("fn")
  loop_scope = ir.Scope("for", parent=root)
  n_dim = ir.Var("n", Int64)
  m_dim = ir.Var("m", Int64)
  x_param = ir.ArrayParam(ir.Var("x_buf", BufType(Float32)), ir.Var("x_off", Int64), (n_dim, m_dim), None)
  origin = ir.Var("workspace_origin", Int64)
  strip_buf = ir.Var("arr", BufType(Float32))
  strip_len = ops.prim("min", (ir.Const(10190, Int64), ops.prim("sub", (n_dim, origin), Int64)), Int64)
  strip_count = ops.prim("mul", (strip_len, m_dim), Int64)
  loop = ir.ForRange(
    var=origin,
    start=ir.Const(0, Int64),
    stop=n_dim,
    step=ir.Const(10190, Int64),
    body=[ir.Alloc(strip_buf, strip_count)],
    scope=loop_scope,
  )
  fn_ir = ir.Function(name="strip_test", params=[x_param], body=[loop], results=[], scope=root)

  class _DummyFn:
    def trace_passes(self, *arrays, _backend="cuda"):
      return fn_ir

  # N < strip: first iteration allocates full N * M float32 elements.
  small = allocations(_DummyFn(), (np.empty((1024, 1024), dtype=np.float32),))
  assert len(small) == 1
  assert small[0]["bytes"] == 1024 * 1024 * 4
  assert small[0]["dtype"] == "float32"

  # N > strip: first iteration allocates peak strip * M float32 elements.
  large = allocations(_DummyFn(), (np.empty((20000, 128), dtype=np.float32),))
  assert len(large) == 1
  assert large[0]["bytes"] == 10190 * 128 * 4


def test_cross_backend_audit_strips_gpu_workload_suffix():
  gpu = {
    "mode": "gpu",
    "stages": {
      "diverse": {
        "workloads": {
          "bilateral_suite_gpu": {
            "arms": {"Parakeet (par.parfor)": {"samples_ms": [1.0]}},
          }
        }
      }
    },
  }
  cpu = {
    "mode": "cpu",
    "stages": {
      "diverse": {
        "workloads": {
          "bilateral_suite": {
            "arms": {"Parakeet (par.parfor)": {"samples_ms": [5.0]}},
          }
        }
      }
    },
  }
  report = runner.cross_backend_audit({"A100": gpu, "32-core CPU": cpu})
  assert report["arm_failures"] == []
  assert report["cross_backend_gaps"] == []


def test_comparator_coverage_audit_detects_missing_and_compliant():
  gpu = {
    "mode": "gpu",
    "stages": {
      "scientific": {
        "workloads": {
          "black_scholes_2m": {
            "arms": {
              "Parakeet (NumPy)": {"samples_ms": [0.2]},
              "PyTorch (torch.compile)": {"samples_ms": [0.3]},
              "JAX (jit)": {"samples_ms": [0.3]},
            }
          },
          "mandelbrot_1024": {
            "arms": {
              "Parakeet (par.allpairs)": {"samples_ms": [0.2]},
              "JAX (jit)": {"samples_ms": [0.5]},
            }
          },
        }
      }
    },
  }
  cpu = {
    "mode": "cpu",
    "stages": {
      "pandas": {
        "workloads": {
          "groupby_500k": {
            "arms": {
              "Parakeet (parakeet.pandas)": {"samples_ms": [2.0]},
              "pandas (eager)": {"samples_ms": [10.0]},
              "Polars": {"samples_ms": [1.8]},
              "DuckDB": {"samples_ms": [2.2]},
            }
          }
        }
      }
    },
  }
  audit = runner.comparator_coverage_audit({"A100": gpu, "32-core CPU": cpu})
  assert audit["summary"]["A100"]["total_workloads"] == 2
  assert audit["summary"]["A100"]["compliant_workloads"] == 1
  assert audit["summary"]["32-core CPU"]["compliant_workloads"] == 1
  assert len(audit["missing_comparators"]) == 1
  miss = audit["missing_comparators"][0]
  assert miss["stage"] == "scientific" and miss["workload"] == "mandelbrot_1024"
  assert miss["missing_families"] == ["pytorch", "torch_compile"]


def test_time_callable_adaptive_min_window_and_scale_config():
  from benchmarks.harness import make_scale_config, system_provenance, time_callable

  calls = 0

  def fast():
    nonlocal calls
    calls += 1
    return 1

  stats = time_callable(fast, repeats=3, warmup=1, min_window_s=0.005, max_repeats=25)
  assert len(stats["samples_ms"]) >= 3
  assert len(stats["samples_ms"]) <= 25
  assert calls >= len(stats["samples_ms"]) + 1

  cfg = make_scale_config("suite", {"default": {"n": 100}, "suite": {"n": 1000}})
  assert cfg == {"n": 1000}
  with pytest.raises(ValueError, match="Unknown benchmark scale"):
    make_scale_config("bogus", {"default": {"n": 100}})

  prov = system_provenance("cpu")
  assert "cpu_model" in prov and prov["cpu_model"]


def test_time_callable_reads_env_min_window(monkeypatch):
  from benchmarks.harness import time_callable

  monkeypatch.setenv("PARAKEET_BENCH_MIN_WINDOW_S", "0.005")
  stats = time_callable(lambda: 1, repeats=2, warmup=1, max_repeats=20)
  assert len(stats["samples_ms"]) >= 2
  assert len(stats["samples_ms"]) <= 20


def test_runner_propagates_scale_and_paired_blas_mode(tmp_path, monkeypatch):
  monkeypatch.setattr(runner, "system_provenance", lambda _: {})
  seen: list[tuple[list[str], str | None, str | None, str | None]] = []

  def child(cmd, *, env=None, **kwargs):
    seen.append(
      (
        cmd,
        (env or {}).get("PARAKEET_BLAS"),
        (env or {}).get("PARAKEET_BENCH_MIN_WINDOW_S"),
        (env or {}).get("PARAKEET_BENCH_ONLY_PARAKEET"),
      )
    )
    out = Path(cmd[cmd.index("--json") + 1])
    if "benchmarks.tree_models" in cmd:
      out.write_text(
        json.dumps({"datasets": {"reg": {"Parakeet": {"median_ms": 10.0, "first_call_s": 0.5, "samples_ms": [10.0]}}}})
      )
    else:
      out.write_text(
        json.dumps(
          {
            "workloads": {
              "wl": {
                "arms": {
                  "Parakeet": {
                    "median_ms": 8.0 if (env or {}).get("PARAKEET_BLAS") == "1" else 9.0,
                    "first_call_s": 0.4,
                    "first_call_compilation": {"combined_compile_ms": 100.0},
                    "samples_ms": [8.0],
                  }
                }
              }
            }
          }
        )
      )

  monkeypatch.setattr(subprocess, "run", child)
  rc = runner.main(
    [
      "--benchmarks",
      "scientific,trees,pandas,index_networks",
      "--scale",
      "suite",
      "--min-window-s",
      "0.05",
      "--blas-mode",
      "both",
      "--out-dir",
      str(tmp_path),
    ]
  )
  assert rc == 0
  assert len(seen) == 8  # 4 suites x 2 BLAS modes
  for cmd, blas_val, win_val, parakeet_only in seen:
    assert "--scale" in cmd and cmd[cmd.index("--scale") + 1] == "suite"
    assert "--repeats" in cmd and cmd[cmd.index("--repeats") + 1] == "5"
    assert blas_val in ("0", "1")
    assert win_val == "0.05"
    if blas_val == "0":
      assert parakeet_only == "1"
    else:
      assert parakeet_only is None
  comp = json.loads((tmp_path / "blas_comparison_cpu.json").read_text())
  assert comp["matched_arms"] == 4
  assert set(comp["timings_s"]) == {"default", "compiled"}


def test_time_callable_caps_slow_arms(monkeypatch):
  from benchmarks import harness

  t = [0.0]

  def fake_perf_counter():
    return t[0]

  monkeypatch.setattr(harness.time, "perf_counter", fake_perf_counter)

  def slow_3s():
    t[0] += 3.0
    return 1

  res_3s = harness.time_callable(slow_3s, repeats=5, warmup=2, min_window_s=0.05)
  assert len(res_3s["samples_ms"]) == 2  # 1 cold + 2 timed, 0 extra warmup

  def slow_12s():
    t[0] += 12.0
    return 1

  res_12s = harness.time_callable(slow_12s, repeats=5, warmup=2, min_window_s=0.05)
  assert len(res_12s["samples_ms"]) == 1  # 1 cold + 1 timed, 0 extra warmup


def test_default_all_skips_cuda_compilers_and_parakeet_only_gpu_array(tmp_path, monkeypatch):
  assert "cuda_compilers" not in runner._expand_requested("all")
  assert runner._expand_requested("cuda_compilers") == ["cuda_compilers"]
  monkeypatch.setattr(runner, "system_provenance", lambda _: {})
  seen_providers: list[str] = []

  def child(cmd, **kwargs):
    seen_providers.append(cmd[3])
    Path(cmd[4]).write_text(json.dumps({"rows": [{"method": "parakeet-numpy", "task": "nn", "samples_ms": [5.0]}]}))

  monkeypatch.setattr(subprocess, "run", child)
  rc = runner.main(["--device", "cuda", "--benchmarks", "array", "--parakeet-only", "--out-dir", str(tmp_path)])
  assert rc == 0
  assert seen_providers == ["array"]


def test_compare_ab_payback_and_regression():
  from benchmarks.compare_ab import compare_bundles, format_markdown, payback_warm_calls

  assert payback_warm_calls(0.3755, 16.70) == 23
  assert payback_warm_calls(-0.1, 5.0) == 0
  assert payback_warm_calls(0.2, -1.0) is None

  base = {
    "stages": {
      "diverse": {
        "workloads": {
          "logreg": {
            "arms": {
              "Parakeet (fused)": {
                "median_ms": 20.0,
                "first_call_s": 0.5,
                "first_call_compilation": {"combined_compile_ms": 200.0},
              },
              "Parakeet (slow)": {
                "median_ms": 10.0,
                "first_call_s": 0.3,
                "first_call_compilation": {"combined_compile_ms": 100.0},
              },
            }
          }
        }
      }
    }
  }
  cand = {
    "stages": {
      "diverse": {
        "workloads": {
          "logreg": {
            "arms": {
              "Parakeet (fused)": {
                "median_ms": 10.0,
                "first_call_s": 0.6,
                "first_call_compilation": {"combined_compile_ms": 250.0},
              },
              "Parakeet (slow)": {
                "median_ms": 12.0,
                "first_call_s": 0.3,
                "first_call_compilation": {"combined_compile_ms": 100.0},
              },
            }
          }
        }
      }
    }
  }
  rep = compare_bundles(base, cand, regression_pct=5.0)
  assert rep["matched_arms"] == 2
  assert rep["warm_regression_count"] == 1
  by_arm = {r["arm"]: r for r in rep["rows"]}
  assert by_arm["Parakeet (fused)"]["payback_warm_calls"] == 10
  assert by_arm["Parakeet (slow)"]["warm_delta_pct"] == 20.0
  assert rep["suite_compile"]["delta_ms"] == 50.0
  md = format_markdown(rep)
  assert "Parakeet (fused)" in md and "Total suite compile" in md


def test_gcp_release_bench_dry_run_and_stamp():
  from tools import gcp_release_bench

  cmd = gcp_release_bench.build_create_command(
    gcloud="gcloud",
    name="parakeet-bench-cpu-test",
    tier="cpu",
    zone="us-central1-a",
    machine_type="n2-standard-64",
    provisioning="standard",
    disk_gib=100,
    max_run_duration="4h",
    subnet="custom-subnet",
    no_address=True,
  )
  assert "--threads-per-core" in cmd and "1" in cmd
  assert "--max-run-duration" in cmd and "4h" in cmd
  assert "--subnet" in cmd and "custom-subnet" in cmd
  assert "--no-address" in cmd

  script = gcp_release_bench.build_remote_script(
    tier="gpu",
    benchmarks="array,diverse",
    scale="suite",
    threads=8,
    blas_mode="both",
    release_extras=True,
    min_window_s=0.05,
    revision="a" * 40,
    release="v1.55.0",
    machine_type="a2-highgpu-1g",
    zone="us-east1-b",
    provisioning="flex-start",
    verify_pytest=True,
  )
  assert "test_lexical_bindings_ptx_match_host_cpp" in script
  assert "test_ufunc_at_converts_after_each_update" in script
  assert "test_packed_runtime_steps" in script
  assert "getDeviceCount()" in script
  assert "python3-dev" in script and "g++" in script
  assert "torch>=2.15" in script and "jax[cuda13]" in script and "cupy-cuda13x" in script and "cudf-cu13" in script
  assert "PARAKEET_BENCH_ONLY_PARAKEET=1" not in script
  assert script.count("benchmarks.gpu_showcase --baselines") == 2
  assert 'for mode_name in ["default", "compiled"]:' in script
  cpu_script = gcp_release_bench.build_remote_script(
    tier="cpu",
    benchmarks="array",
    scale="suite",
    threads=32,
    blas_mode="both",
    release_extras=True,
    min_window_s=0.05,
    revision="a" * 40,
    release="v1.55.0",
    machine_type="n2-standard-64",
    zone="us-east1-b",
    provisioning="standard",
  )
  assert "from benchmarks.suite import matmult" in cpu_script
  assert "PARAKEET_BENCH_ONLY_PARAKEET=1" not in cpu_script
  assert cpu_script.count('bench_run.main(["--repeat", "5", "--baselines"])') == 2
  assert 'for mode_name in ["default", "compiled"]:' in cpu_script

  shards_gpu = gcp_release_bench.partition_suites("all", 3, tier="gpu", release_extras=True)
  assert len(shards_gpu) == 3
  assert sum(len(s) for s in shards_gpu) == len(gcp_release_bench._expand_requested("all", tier="gpu"))
  assert not any("cigar_walk" in s for s in shards_gpu)
  assert all("cuda_compilers" not in s for s in shards_gpu)
  shards_cpu = gcp_release_bench.partition_suites("all", 3, tier="cpu", release_extras=True)
  assert len(shards_cpu) == 3
  assert sum("cigar_walk" in s for s in shards_cpu) == 1
  assert all("cuda_compilers" not in s for s in shards_cpu)

  b0 = gcp_release_bench.stamp_release_bundle(
    {"mode": "cpu", "scale": "suite", "provenance": {"device": "cpu"}, "stages": {"array": {"rows": []}}},
    release="v1.55.0",
    revision="a" * 40,
    machine_type="n2-standard-64",
    zone="us-central1-a",
    provisioning="standard",
    physical_cores=32,
  )
  b1 = gcp_release_bench.stamp_release_bundle(
    {"mode": "cpu", "scale": "suite", "provenance": {"device": "cpu"}, "stages": {"diverse": {"workloads": {}}}},
    release="v1.55.0",
    revision="a" * 40,
    machine_type="n2-standard-64",
    zone="us-central1-a",
    provisioning="standard",
    physical_cores=32,
  )
  assert b0["release"] == "v1.55.0"
  assert b0["provenance"]["physical_cores"] == 32
  assert b0["provenance"]["gcp"]["machine_type"] == "n2-standard-64"
  assert b0["runs"]["array"]["revision"] == "a" * 40
  merged = gcp_release_bench.merge_shard_bundles([b0, b1])
  assert set(merged["stages"]) == {"array", "diverse"}
  assert set(merged["runs"]) == {"array", "diverse"}

  # Hardware-agnostic GPU slug & pricing resolution across A100 / H100 / B200
  assert gcp_release_bench.gpu_bundle_slug("NVIDIA A100-SXM4-40GB", "a2-highgpu-1g") == "a100"
  assert gcp_release_bench.gpu_bundle_slug("NVIDIA H100 80GB HBM3", "a3-highgpu-1g") == "h100"
  assert gcp_release_bench.gpu_bundle_slug("NVIDIA B200", "a4-highgpu-8g") == "b200"
  assert gcp_release_bench.gpu_bundle_slug(None, "a3-highgpu-1g") == "h100"
  assert gcp_release_bench.resolve_vm_rate("gpu", "a3-highgpu-1g", "flex-start") == pytest.approx(5.73)
  assert gcp_release_bench.resolve_vm_rate("gpu", "a2-highgpu-1g", "flex-start") == pytest.approx(2.40)

  h100_script = gcp_release_bench.build_remote_script(
    tier="gpu",
    benchmarks="array",
    scale="suite",
    threads=8,
    blas_mode="both",
    release_extras=False,
    min_window_s=0.05,
    revision="b" * 40,
    release="v2.0.1",
    machine_type="a3-highgpu-1g",
    zone="us-central1-a",
    provisioning="flex-start",
    verify_pytest=True,
  )
  assert "tests/test_cuda_hardware_agnostic.py" in h100_script
  assert "gpu_bundle_slug" in h100_script
  assert "isovar" in gcp_release_bench.CPU_PACKAGES
  assert "orjson" in gcp_release_bench.CPU_PACKAGES
  assert gcp_release_bench.gpu_bundle_slug(None, "a3-ultragpu-8g") == "h200"


@pytest.mark.parametrize(
  ("tier", "machine_type", "hw_line", "expected_slug"),
  [
    ("gpu", "a2-highgpu-1g", "NVIDIA A100-SXM4-40GB, 580.0, 40960 MiB", "a100"),
    ("gpu", "a3-highgpu-1g", "NVIDIA H100 80GB HBM3, 580.0, 81559 MiB", "h100"),
    ("gpu", "a4-highgpu-8g", "NVIDIA B200, 580.0, 183359 MiB", "b200"),
    ("gpu", "a3-highgpu-1g", "", "h100"),
    ("cpu", "n2-standard-64", "Model name: Intel Xeon", "cpu32"),
  ],
)
def test_gcp_release_bench_stamping_command_executes_under_bash(tmp_path, tier, machine_type, hw_line, expected_slug):
  import os
  import shutil
  import sys

  bash = shutil.which("bash")
  if bash is None or sys.platform == "win32":
    pytest.skip("bash unavailable on Windows")

  from tools import gcp_release_bench

  rev = "c" * 40
  script = gcp_release_bench.build_remote_script(
    tier=tier,
    benchmarks="array",
    scale="suite",
    threads=32 if tier == "cpu" else 8,
    blas_mode="both",
    release_extras=False,
    min_window_s=0.05,
    revision=rev,
    release="v2.1.0",
    machine_type=machine_type,
    zone="us-central1-a",
    provisioning="flex-start" if tier == "gpu" else "standard",
  )
  marker = '"$PY" - "$WORK"'
  assert marker in script
  stamp_cmd = script[script.index(marker) :]

  work = tmp_path / "work"
  work.mkdir()
  if hw_line:
    (work / "hardware.txt").write_text(hw_line + "\n", encoding="utf-8")
  dev = "cuda" if tier == "gpu" else "cpu"
  for mode in ("default", "compiled"):
    mdir = work / f"out_{mode}"
    mdir.mkdir()
    fixture = {
      "mode": tier,
      "scale": "suite",
      "provenance": {"device": dev},
      "stages": {"array": {"rows": []}},
      "failures": {},
    }
    (mdir / f"suite_{dev}.json").write_text(json.dumps(fixture), encoding="utf-8")

  env = dict(os.environ, PY=sys.executable, WORK=str(work), PYTHONPATH=str(gcp_release_bench.REPO_ROOT))
  proc = subprocess.run([bash, "-euo", "pipefail", "-c", stamp_cmd], env=env, capture_output=True, text=True)
  assert proc.returncode == 0, f"bash stamping failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"

  for suffix in ("", "-compiled"):
    out_file = work / f"suite-{expected_slug}{suffix}.json"
    assert out_file.is_file(), f"missing {out_file.name}; dir={[p.name for p in work.iterdir()]}"
    stamped = json.loads(out_file.read_text(encoding="utf-8"))
    assert stamped["release"] == "v2.1.0"
    assert stamped["revision"] == rev
    assert stamped["provenance"]["gcp"]["machine_type"] == machine_type
    if tier == "cpu":
      assert stamped["provenance"]["physical_cores"] == 32
    elif hw_line:
      assert stamped["runs"]["array"]["gpu"] == hw_line.split(",")[0].strip()


def test_benchmark_fairness_and_jax_showcase_precision():
  pandas_src = Path("benchmarks/pandas_suite.py").read_text(encoding="utf-8")
  assert 'par.to_device(obj, backend="cuda")' in pandas_src
  assert "out_host = par.to_host(out)" in pandas_src
  showcase_src = Path("benchmarks/gpu_showcase.py").read_text(encoding="utf-8")
  assert "jax.lax.Precision.HIGHEST" in showcase_src


def test_common_sampling_window_and_quartiles(monkeypatch):
  from types import SimpleNamespace
  from benchmarks import bio_head_to_head, diverse_suite, harness

  monkeypatch.setenv("PARAKEET_BENCH_MIN_WINDOW_S", "0.0075")
  for wrapper in (harness.time_callable, bio_head_to_head._bench, bio_head_to_head._bench_gpu, diverse_suite._time_fn):
    for repeats, expected in ((1, [5, 1, 2]), (5, [5, 1, 2, 4, 3])):
      clock = iter([0, 0.005, 0.01, 0.011, 0.020, 0.022, 0.030, 0.034, 0.040, 0.043])
      monkeypatch.setattr(harness, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
      monkeypatch.setattr(harness, "time_first_call", lambda fn, sync=None: ("first", 0, {}))
      syncs = []
      options = {"sync": lambda: syncs.append(1)} if wrapper == bio_head_to_head._bench_gpu else {}
      result = wrapper(lambda: "later", repeats=repeats, **options)
      assert result["samples_ms"] == expected
      assert result["iqr_ms"] == 2
      if options:
        assert len(syncs) == 1 + len(expected)
      if wrapper == diverse_suite._time_fn:
        assert result["_out"] == "first"


def test_alignment_benchmark_schema_and_parity(monkeypatch, tmp_path, capsys):
  from benchmarks import cigar_walk
  from tools.render_release_benchmarks import collect, DEVICES

  monkeypatch.setenv("PARAKEET_BENCH_ONLY_PARAKEET", "1")
  path = tmp_path / "cigar.json"
  cigar_walk.main(
    ["--scale", "suite", "--reads", "300", "--loci", "4", "--threads", "2", "--repeats", "1", "--json", str(path)]
  )
  stage = json.loads(path.read_text())
  assert stage["scale"] == "suite" and cigar_walk.SCALES["suite"] == (100_000, 32)
  assert set(stage["workloads"]) == {"projection", "tags"}
  empty = {"array": {"rows": []}}
  groups = collect([{"stages": empty}, {"stages": {**empty, "cigar_walk": stage}}])
  for workload in groups["cigar_walk"].values():
    assert not workload.arms[DEVICES[0]]
    assert len(workload.arms[DEVICES[1]]) == 2
    assert all(arm["samples_ms"] for arm in workload.arms[DEVICES[1]].values())


def test_poisson_sweep_and_residual_sensitivity():
  import numpy as np
  import parakeet as par
  from benchmarks import wavefront_stencils as w

  rng = np.random.default_rng(323)
  with par.options(backend="multicore", num_threads=2):
    for shape in ((1, 1, 1), (3, 5, 2), (4, 5, 7)):
      x = rng.standard_normal(shape).astype("f")
      dx = rng.standard_normal(shape).astype("f")
      for fn in (w.sweep, w.sweep_loop):
        np.testing.assert_allclose(fn(x), w.reference(x), atol=1e-6)
      for fn in (w.sweep_jvp, w.sweep_loop_jvp):
        np.testing.assert_allclose(fn(x, dx), (w.reference(x), w.reference(dx)), atol=1e-6)


def test_document_frequency_counts_distinct_documents_and_absent_terms():
  import numpy as np
  from benchmarks.local_containers import grouped_queries, vectorized

  args = (np.array([1, 1, 2, 1]), np.array([3, 3, 7, 6]), np.array([0, 1, 2, 1]))
  expected = [0, 2, 1, 2]
  np.testing.assert_array_equal(grouped_queries(*args), expected)
  np.testing.assert_array_equal(vectorized(np, *args, 8, 3), expected)


@pytest.mark.parametrize(
  "duration, repeats, expected",
  [(0.004, 1, [3, 4, 5]), (3.0, 5, [2, 3]), (12.0, 5, [2])],
)
def test_launch_counts_match_actual_samples(monkeypatch, duration, repeats, expected):
  from types import SimpleNamespace

  from benchmarks import harness

  device = SimpleNamespace(launches=0)
  calls = []
  monkeypatch.setattr(harness, "time", SimpleNamespace(perf_counter=lambda: len(calls) * duration))

  def run():
    calls.append(1)
    device.launches += len(calls)
    return len(calls)

  def check(first):
    assert first == 1
    device.launches += 100  # validation work is excluded

  result = harness.time_callable(run, repeats=repeats, min_window_s=0.011, cuda_device=device, check=check)
  assert result["launches_per_sample"] == expected
  assert len(result["samples_ms"]) == len(expected)
  assert result["launches_per_call"] == sum(expected) / len(expected)


@pytest.mark.parametrize("missing", [1, 2, 3])
def test_cuda_sampling_does_not_hide_fallback(missing):
  from types import SimpleNamespace

  from benchmarks import harness

  device = SimpleNamespace(launches=0)
  calls = []

  def run():
    calls.append(1)
    if len(calls) != missing:
      device.launches += 10

  with pytest.raises(AssertionError, match="issued no kernel"):
    harness.time_callable(run, repeats=2, cuda_device=device)
