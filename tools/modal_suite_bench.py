"""Unified Modal benchmark suite for NVIDIA A100-40GB GPU and 32-core CPU.

Mirrors ``tools/colab_full_bench.py`` on Modal so both hardware tiers execute in
parallel at the exact same ``--scale suite`` shapes (calibrated so the fastest
GPU comparator runs > 10 ms), merging results into ``suite-a100.json`` and
``suite-cpu32.json`` with full hardware/git/package provenance.

Usage::

    modal run tools/modal_suite_bench.py --out-dir /tmp/pk-unified-suite
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
from datetime import UTC, datetime

import modal

REPO = pathlib.Path(__file__).resolve().parents[1]
app = modal.App("parakeet-unified-suite")

IGNORE = [".git", ".venv", "__pycache__", "docs/assets/*.svg", "out", "site", "*.pyc"]

gpu_image = (
  modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu24.04", add_python="3.12")
  .apt_install("gcc", "g++", "git")
  .pip_install(
    "numpy>=2.2",
    "cupy-cuda12x",
    "torch",
    "faiss-gpu-cu12",
    "pykeops",
    "jax[cuda12]",
    "threadpoolctl",
  )
  .add_local_dir(REPO, remote_path="/opt/parakeet", ignore=IGNORE)
)

cpu_image = (
  modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
  .apt_install("gcc", "g++", "clang", "zlib1g-dev", "libgomp1")
  .pip_install(
    "numpy>=2.2",
    "numba",
    "scipy",
    "pandas",
    "pyarrow",
    "scikit-learn",
    "scikit-image",
    "faiss-cpu",
    "pykeops",
    "torch",
    "jax[cpu]",
    "lightgbm",
    "xgboost",
    "threadpoolctl",
  )
  .add_local_dir(REPO, remote_path="/opt/parakeet", ignore=IGNORE)
)


def _run(cmd, *, cwd, env, label):
  print(f"\n===== {label}: {' '.join(cmd)}", flush=True)
  p = subprocess.run(cmd, cwd=cwd, env=env, check=False)
  if p.returncode != 0:
    print(f"WARNING: {label} exited with code {p.returncode}", flush=True)


def _merge_release_providers(files: list[pathlib.Path]) -> dict | None:
  merged: dict | None = None
  for p in files:
    if not p.exists():
      continue
    d = json.loads(p.read_text())
    if merged is None:
      merged = dict(d)
      merged["rows"] = list(d.get("rows", []))
      merged["providers"] = [p.stem]
    else:
      merged["rows"].extend(d.get("rows", []))
      merged["providers"].append(p.stem)
      merged.setdefault("packages", {}).update(d.get("packages", {}))
  return merged


@app.function(image=gpu_image, gpu=["A100-80GB", "A100-40GB"], cpu=8, memory=32768, timeout=2400)
def run_gpu_suite(git_sha: str, stages: str = "array,diverse,nanogpt") -> str:
  wanted = {s.strip() for s in stages.split(",") if s.strip()}
  repo = pathlib.Path("/opt/parakeet")
  out = pathlib.Path("/tmp/pk_out_gpu")
  out.mkdir(parents=True, exist_ok=True)
  py = sys.executable
  env = dict(
    os.environ,
    PYTHONPATH=str(repo),
    XLA_PYTHON_CLIENT_PREALLOCATE="false",
    OPENBLAS_NUM_THREADS="1",
  )
  _run(["bash", "-c", "nvidia-smi; nvcc --version; python --version"], cwd=repo, env=env, label="system_gpu")

  if "array" in wanted:
    prov_files = []
    for prov in ("array", "torch", "jax", "faiss", "keops"):
      pf = out / f"gpu_suite_tf32_{prov}.json"
      prov_files.append(pf)
      _run(
        [
          py,
          "-m",
          "benchmarks.release_comparison",
          prov,
          str(pf),
          "--scale",
          "suite",
          "--tensor-cores",
          "--repeats",
          "11",
        ],
        cwd=repo,
        env=env,
        label=f"suite_tf32_{prov}",
      )
    merged_arr = _merge_release_providers(prov_files)
    if merged_arr is not None:
      (out / "gpu_suite_array.json").write_text(json.dumps(merged_arr, indent=2) + "\n")

  if "diverse" in wanted:
    _run(
      [
        py,
        "-m",
        "benchmarks.diverse_suite",
        "--gpu",
        "--scale",
        "suite",
        "--repeats",
        "7",
        "--json",
        str(out / "gpu_suite_diverse.json"),
      ],
      cwd=repo,
      env=env,
      label="gpu_suite_diverse",
    )

  if "nanogpt" in wanted:
    _run(
      [
        py,
        "-m",
        "benchmarks.nanogpt_bench",
        "--device",
        "cuda",
        "--no-mapped",
        "--no-host-adam",
        "--configs",
        "medium",
        "large",
        "--steps",
        "15",
        "--output",
        str(out / "gpu_suite_nanogpt.json"),
      ],
      cwd=repo,
      env=env,
      label="gpu_suite_nanogpt",
    )

  bundle: dict = {
    "mode": "gpu",
    "scale": "suite",
    "git_sha": git_sha,
    "timestamp_utc": datetime.now(UTC).isoformat(),
    "stages": {},
  }
  for k, name in [
    ("array", "gpu_suite_array.json"),
    ("diverse", "gpu_suite_diverse.json"),
    ("nanogpt", "gpu_suite_nanogpt.json"),
  ]:
    p = out / name
    if p.exists():
      bundle["stages"][k] = json.loads(p.read_text())
  return json.dumps(bundle, indent=2) + "\n"


@app.function(image=cpu_image, cpu=(32, 32), memory=65536, timeout=2400)
def run_cpu_suite(git_sha: str, threads: int = 32) -> str:
  repo = pathlib.Path("/opt/parakeet")
  out = pathlib.Path("/tmp/pk_out_cpu")
  out.mkdir(parents=True, exist_ok=True)
  py = sys.executable
  env = dict(
    os.environ,
    PYTHONPATH=str(repo),
    JAX_PLATFORMS="cpu",
    PARAKEET_NUM_THREADS=str(threads),
    OMP_NUM_THREADS=str(threads),
  )
  _run(
    ["bash", "-c", "lscpu | grep -E 'Model name|CPU\\(s\\):' || nproc; free -g | head -2"],
    cwd=repo,
    env=env,
    label="system_cpu",
  )

  def _stage_env(tag: str) -> dict[str, str]:
    cdir = f"/tmp/pk_cache_{tag}"
    shutil.rmtree(cdir, ignore_errors=True)
    return dict(env, PARAKEET_CACHE_DIR=cdir)

  _run(
    [
      py,
      "-m",
      "benchmarks.release_comparison",
      "cpu",
      str(out / "cpu_suite_array.json"),
      "--scale",
      "suite",
      "--threads",
      str(threads),
      "--all-tasks",
      "--repeats",
      "3",
    ],
    cwd=repo,
    env=_stage_env("array"),
    label="cpu_suite_array",
  )

  _run(
    [
      py,
      "-m",
      "benchmarks.diverse_suite",
      "--scale",
      "suite",
      "--repeats",
      "3",
      "--json",
      str(out / "cpu_suite_diverse.json"),
    ],
    cwd=repo,
    env=_stage_env("diverse"),
    label="cpu_suite_diverse",
  )

  _run(
    [
      py,
      "-m",
      "benchmarks.nanogpt_bench",
      "--device",
      "cpu",
      "--no-mapped",
      "--no-host-adam",
      "--configs",
      "small",
      "medium",
      "large",
      "--steps",
      "7",
      "--output",
      str(out / "cpu_suite_nanogpt.json"),
    ],
    cwd=repo,
    env=_stage_env("nanogpt"),
    label="cpu_suite_nanogpt",
  )

  bundle: dict = {
    "mode": "cpu",
    "scale": "suite",
    "threads": threads,
    "git_sha": git_sha,
    "timestamp_utc": datetime.now(UTC).isoformat(),
    "stages": {},
  }
  for k, name in [
    ("array", "cpu_suite_array.json"),
    ("diverse", "cpu_suite_diverse.json"),
    ("nanogpt", "cpu_suite_nanogpt.json"),
  ]:
    p = out / name
    if p.exists():
      bundle["stages"][k] = json.loads(p.read_text())
  return json.dumps(bundle, indent=2) + "\n"


@app.local_entrypoint()
def main(
  out_dir: str = "/tmp/pk-unified-suite",
  gpu_stages: str = "array,diverse,nanogpt",
  skip_gpu: bool = False,
  skip_cpu: bool = False,
):
  try:
    sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
  except Exception:  # noqa: BLE001
    sha = "unknown"
  gpu_call = None if skip_gpu else run_gpu_suite.spawn(sha, gpu_stages)
  cpu_call = None if skip_cpu else run_cpu_suite.spawn(sha, 32)
  dst = pathlib.Path(out_dir)
  dst.mkdir(parents=True, exist_ok=True)
  if gpu_call is not None:
    gpu_path = dst / "suite-a100.json"
    gpu_new = json.loads(gpu_call.get())
    if gpu_path.exists() and gpu_stages != "array,diverse,nanogpt":
      prev = json.loads(gpu_path.read_text())
      prev.setdefault("stages", {}).update(gpu_new.get("stages", {}))
      prev["timestamp_utc"] = gpu_new["timestamp_utc"]
      prev["git_sha"] = gpu_new["git_sha"]
      gpu_new = prev
    gpu_txt = json.dumps(gpu_new, indent=2) + "\n"
    gpu_path.write_text(gpu_txt)
    print(f"Wrote {gpu_path} ({len(gpu_txt)} bytes)")
  if cpu_call is not None:
    cpu_txt = cpu_call.get()
    (dst / "suite-cpu32.json").write_text(cpu_txt)
    print(f"Wrote {dst / 'suite-cpu32.json'} ({len(cpu_txt)} bytes)")
