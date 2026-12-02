"""Unified Modal benchmark runner for NVIDIA A100 GPU and 32-core CPU.

Delegates to ``python -m benchmarks`` so both hardware tiers execute the exact
same workloads and shapes in parallel and write provenance-tracked JSON bundles
(``suite-a100.json`` / ``suite-cpu32.json``).

Usage::

    modal run tools/modal_suite_bench.py --out-dir /tmp/parakeet-unified-suite
    modal run tools/modal_suite_bench.py --benchmarks bio,scientific --out-dir /tmp/parakeet-scibio
    modal run tools/modal_suite_bench.py --benchmarks cuda_compilers --device gpu
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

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
    "biotite",
    "numba",
    "torch",
    "faiss-gpu-cu12",
    "rdkit",
    "xarray",
    "pandas",
    "pyarrow",
    "pykeops",
    "jax[cuda12]",
    "scipy",
    "threadpoolctl",
  )
  .pip_install("xgboost")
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
    "xarray",
    "pykeops",
    "torch",
    "jax[cpu]",
    "lightgbm",
    "xgboost",
    "rapidfuzz",
    "edlib",
    "parasail",
    "biopython",
    "biotite",
    "rdkit",
    "threadpoolctl",
  )
  .add_local_dir(REPO, remote_path="/opt/parakeet", ignore=IGNORE)
)


@app.function(image=gpu_image, gpu=["A100-80GB", "A100-40GB"], cpu=8, memory=32768, timeout=2400)
def run_gpu_suite(benchmarks: str = "array,diverse,nanogpt", scale: str = "suite") -> str:
  repo = pathlib.Path("/opt/parakeet")
  out = pathlib.Path("/tmp/parakeet_out_gpu")
  out.mkdir(parents=True, exist_ok=True)
  env = dict(os.environ, PYTHONPATH=str(repo), PARAKEET_CUDA_SIMULATE="0")
  subprocess.run(["bash", "-c", "nvidia-smi; nvcc --version; python --version"], cwd=repo, env=env, check=False)
  subprocess.run(
    [
      sys.executable,
      "-m",
      "benchmarks",
      "--benchmarks",
      benchmarks,
      "--device",
      "cuda",
      "--scale",
      scale,
      "--clean-cache",
      "--out-dir",
      str(out),
    ],
    cwd=repo,
    env=env,
    check=True,
  )
  return (out / "suite_cuda.json").read_text(encoding="utf-8")


@app.function(image=cpu_image, cpu=(32, 32), memory=65536, timeout=2400)
def run_cpu_suite(benchmarks: str = "array,diverse,nanogpt", scale: str = "suite", threads: int = 32) -> str:
  repo = pathlib.Path("/opt/parakeet")
  out = pathlib.Path("/tmp/parakeet_out_cpu")
  out.mkdir(parents=True, exist_ok=True)
  env = dict(os.environ, PYTHONPATH=str(repo))
  subprocess.run(["bash", "-c", "lscpu | grep -E 'Model name|CPU\\(s\\):' || nproc; free -g | head -2"], check=False)
  subprocess.run(
    [
      sys.executable,
      "-m",
      "benchmarks",
      "--benchmarks",
      benchmarks,
      "--device",
      "cpu",
      "--scale",
      scale,
      "--threads",
      str(threads),
      "--clean-cache",
      "--out-dir",
      str(out),
    ],
    cwd=repo,
    env=env,
    check=True,
  )
  return (out / "suite_cpu.json").read_text(encoding="utf-8")


@app.local_entrypoint()
def main(
  benchmarks: str = "array,diverse,nanogpt",
  device: str = "both",
  scale: str = "suite",
  threads: int = 32,
  out_dir: str = "/tmp/parakeet-unified-suite",
):
  out = pathlib.Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)

  gpu_call = run_gpu_suite.spawn(benchmarks=benchmarks, scale=scale) if device in ("gpu", "cuda", "both") else None
  cpu_call = (
    run_cpu_suite.spawn(benchmarks=benchmarks, scale=scale, threads=threads) if device in ("cpu", "both") else None
  )

  if gpu_call is not None:
    gpu_json = gpu_call.get()
    gp = out / "suite-a100.json"
    gp.write_text(gpu_json, encoding="utf-8")
    print(f"Saved GPU bundle: {gp} ({len(gpu_json)} bytes)")

  if cpu_call is not None:
    cpu_json = cpu_call.get()
    cp = out / "suite-cpu32.json"
    cp.write_text(cpu_json, encoding="utf-8")
    print(f"Saved CPU bundle: {cp} ({len(cpu_json)} bytes)")
