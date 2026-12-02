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
