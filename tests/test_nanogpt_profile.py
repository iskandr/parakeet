"""Device timeline accounting, independent of CUDA and PyTorch availability."""

import json
import sys

import numpy as np
import pytest

from benchmarks import nanogpt_profile as profile


def _event(category, start, duration, grid=8):
  return dict(cat=category, ph="X", ts=start, dur=duration, name="f", args={"grid": [grid], "block": [256]})


def test_trace_merges_overlapping_intervals_across_streams():
  result = profile.summarize_trace(
    [
      _event("kernel", 1500, 700),
      _event("gpu_memcpy", 2500, 100),
      _event("kernel", 1000, 1000),
      _event("kernel", 2600, 300, grid=4),
      _event("gpu_memset", 2100, 200),
      _event("cuda_runtime", 0, 4000),
    ]
  )
  assert result["kernel_count"] == 3
  assert result["kernel_ms"] == 1.5
  assert result["device_span_ms"] == 1.9
  assert result["device_busy_ms"] == 1.7
  assert result["device_gap_ms"] == 0.2
  assert result["copy_ms"] == 0.1
  assert [r["calls"] for r in result["kernels"]] == [2, 1]


def test_trace_rejects_missing_gpu_activity():
  with pytest.raises(ValueError, match="No CUDA kernels"):
    profile.summarize_trace([_event("gpu_memcpy", 0, 14)])


def test_matched_profile_uses_isolated_caches_and_compares_updates(tmp_path, monkeypatch):
  caches = set()

  def fake_worker(cmd, *, env, check):
    assert check and cmd[0] == sys.executable
    arm = cmd[cmd.index("--worker") + 1]
    caches.add(env["PARAKEET_CACHE_DIR"])
    assert env["PARAKEET_BLAS"] == ("0" if arm == "parakeet-no-blas" else "1")
    destination = tmp_path / "large-fp32"
    (destination / f"{arm}.json").write_text(json.dumps({"median_ms": 2, "trace": {"kernel_count": 1}}))
    np.savez(destination / f"{arm}.npz", weights=np.zeros((2, 3)))

  monkeypatch.setattr(profile.subprocess, "run", fake_worker)
  monkeypatch.setattr(profile, "git_sha", lambda: "revision")
  profile.main(["--out-dir", str(tmp_path)])
  results = json.loads((tmp_path / "large-fp32/comparison.json").read_text())
  assert len(caches) == 3
  assert results["revision"] == "revision"
  for key in ("parakeet", "parakeet-no-blas"):
    check = results["arms"][key]["first_step"]
    assert check["reference"] == "jax"
    assert not check["failed"]
