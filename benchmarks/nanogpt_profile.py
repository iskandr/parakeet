"""Profile a matched nanoGPT training step on one GPU.

Run with python -m benchmarks.nanogpt_profile --out-dir /tmp/profiles.
Each arm gets a new process and fresh caches. The extra traced step is
excluded from the benchmark median. Open the *.trace.json files in Perfetto.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from benchmarks.harness import git_sha
from benchmarks.nanogpt_bench import DEFAULT_CONFIGS, bench_jax, bench_parakeet, training_inputs
from benchmarks.training_parity import compare_step

PROVIDERS = ("jax", "parakeet", "parakeet-no-blas")


def _covered(intervals):
  total = 0.0
  end = float("-inf")
  for start, stop in sorted(intervals):
    total += max(0.0, stop - max(start, end))
    end = max(end, stop)
  return total


def summarize_trace(events):
  """Union all device activity across streams. Gaps exclude host time at either end."""
  kernels = []
  copies = []
  activity = []
  groups = {}
  for e in events:
    kind = e.get("cat")
    if kind not in ("kernel", "gpu_memcpy", "gpu_memset") or e.get("ph") != "X":
      continue
    span = (e["ts"], e["ts"] + e["dur"])
    activity.append(span)
    if kind == "kernel":
      kernels.append(span)
      args = e.get("args", {})
      key = (e["name"], tuple(args.get("grid", ())), tuple(args.get("block", ())))
      group = groups.setdefault(key, {"name": key[0], "grid": key[1], "block": key[2], "calls": 0, "sum_us": 0.0})
      group["calls"] += 1
      group["sum_us"] += e["dur"]
    elif kind == "gpu_memcpy":
      copies.append(span)
  if not kernels:
    raise ValueError("No CUDA kernels in the training trace")
  elapsed = max(t[1] for t in activity) - min(t[0] for t in activity)
  busy = _covered(activity)
  return {
    "device_span_ms": elapsed / 1000,
    "device_busy_ms": busy / 1000,
    "device_gap_ms": max(0.0, elapsed - busy) / 1000,
    "kernel_ms": _covered(kernels) / 1000,
    "copy_ms": _covered(copies) / 1000,
    "kernel_count": len(kernels),
    "copy_count": len(copies),
    "kernels": sorted(groups.values(), key=lambda r: -r["sum_us"]),
  }


def _worker(args, provider, directory):
  cfg = DEFAULT_CONFIGS[args.config]
  inputs = training_inputs(cfg)
  tf32 = args.precision == "tf32"
  trace = directory / f"{provider}.trace.json"
  if provider == "jax":
    import jax

    if jax.default_backend() != "gpu":
      raise RuntimeError("The reference requires JAX on CUDA")
    row = bench_jax(cfg, *inputs, tf32=tf32, steps=args.steps, trace_path=trace)
  else:
    row = bench_parakeet(cfg, *inputs, tensor_cores=tf32, steps=args.steps, trace_path=trace)
    if provider == "parakeet-no-blas" and row["vendor_calls_per_step"] != 0:
      raise AssertionError("Vendor calls observed with BLAS disabled")
  snapshot = row.pop("_step")
  np.savez(directory / f"{provider}.npz", **{k: np.stack(v) for k, v in snapshot.items()})
  row.pop("specialization_key", None)
  row["trace"] = summarize_trace(json.loads(trace.read_text())["traceEvents"])
  (directory / f"{provider}.json").write_text(json.dumps(row, indent=2) + "\n")


def _snapshot(path):
  with np.load(path) as arrays:
    return {k: tuple(v) for k, v in arrays.items()}


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", choices=DEFAULT_CONFIGS, default="large")
  parser.add_argument("--precision", choices=["fp32", "tf32"], default="fp32")
  parser.add_argument("--steps", type=int, default=21)
  parser.add_argument("--out-dir", type=Path, required=True)
  parser.add_argument("--worker", choices=PROVIDERS, help=argparse.SUPPRESS)
  args = parser.parse_args(argv)
  if args.steps < 1:
    parser.error("--steps must be positive")
  directory = args.out_dir / f"{args.config}-{args.precision}"
  if args.worker:
    _worker(args, args.worker, directory)
    return
  directory.mkdir(parents=True, exist_ok=False)
  rows = {}
  results = {
    "revision": git_sha(),
    "shape": DEFAULT_CONFIGS[args.config].name,
    "precision": args.precision,
    "arms": rows,
  }
  for provider in PROVIDERS:
    with tempfile.TemporaryDirectory() as cache:
      env = dict(os.environ, PARAKEET_CUDA_SIMULATE="0", XLA_PYTHON_CLIENT_PREALLOCATE="false")
      env["PARAKEET_BLAS"] = "0" if provider == "parakeet-no-blas" else "1"
      for key in ("PARAKEET_CACHE_DIR", "CUPY_CACHE_DIR", "CUDA_CACHE_PATH", "JAX_COMPILATION_CACHE_DIR"):
        env[key] = str(Path(cache) / key)
      cmd = [
        sys.executable,
        "-m",
        "benchmarks.nanogpt_profile",
        "--worker",
        provider,
        "--config",
        args.config,
        "--precision",
        args.precision,
        "--steps",
        str(args.steps),
        "--out-dir",
        str(args.out_dir),
      ]
      subprocess.run(cmd, env=env, check=True)
    rows[provider] = row = json.loads((directory / f"{provider}.json").read_text())
    print(f"{provider}  {row['median_ms']:.3f} ms  {row['trace']['kernel_count']} kernels", flush=True)
  ref = _snapshot(directory / "jax.npz")
  for provider in PROVIDERS[1:]:
    check = compare_step(ref, _snapshot(directory / f"{provider}.npz"), tf32=args.precision == "tf32")
    check["reference"] = "jax"
    rows[provider]["first_step"] = check
  (directory / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
  if any(rows[key]["first_step"]["failed"] for key in PROVIDERS[1:]):
    raise SystemExit("First-step parity failed, see comparison.json")


if __name__ == "__main__":
  main()
