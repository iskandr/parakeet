"""Unified Google Colab benchmark runner via ``runplz``.

Delegates to ``python -m benchmarks`` so Colab (GPU or TPU/CPU host) runs the
exact same selectable benchmark suites and shapes as ``tools/modal_suite_bench.py``.

Usage::

    # 1. Full unified NVIDIA A100 GPU suite
    PARAKEET_BENCH_MODE=gpu PARAKEET_COLAB_GPU=A100 \
      runplz --outputs-dir /tmp/parakeet-a100-suite colab tools/colab_full_bench.py

    # 2. Select specific GPU benchmarks (e.g. bio, scientific, or cuda_compilers)
    PARAKEET_BENCH_MODE=gpu PARAKEET_COLAB_GPU=A100 PARAKEET_BENCHMARKS=bio,scientific \
      runplz --outputs-dir /tmp/parakeet-gpu-scibio colab tools/colab_full_bench.py

    # 3. Full unified 24-core Colab AMD EPYC CPU suite
    PARAKEET_BENCH_MODE=cpu PARAKEET_COLAB_TPU=v5e1 \
      runplz --outputs-dir /tmp/parakeet-epyc-suite colab tools/colab_full_bench.py
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

from runplz import App, ColabConfig, Image

MODE = os.environ.get("PARAKEET_BENCH_MODE", "gpu")
TPU = os.environ.get("PARAKEET_COLAB_TPU") or None
GPU = None if (TPU or MODE == "cpu") else os.environ.get("PARAKEET_COLAB_GPU", "A100")
THREADS = int(os.environ.get("PARAKEET_CPU_THREADS", "24"))
BENCHMARKS = os.environ.get("PARAKEET_BENCHMARKS", "")
SCALE = os.environ.get("PARAKEET_BENCH_SCALE", "suite")

app = App("parakeet-full-bench", colab_config=ColabConfig(tpu=TPU))
image = Image.from_registry("python:3.12")


def _run(cmd: list[str], *, cwd: pathlib.Path, env: dict[str, str], label: str, allow_fail: bool = False) -> None:
  print(f"\n===== {label}: {' '.join(cmd)}", flush=True)
  proc = subprocess.run(cmd, cwd=cwd, env=env, check=False)
  if proc.returncode != 0:
    print(f"WARNING: {label} exited with code {proc.returncode}", flush=True)
    if not allow_fail:
      raise subprocess.CalledProcessError(proc.returncode, cmd)


@app.function(image=image, gpu=GPU, timeout=60 * 60)
def run_suite(mode: str = "gpu", threads: int = 24, benchmarks: str = "", scale: str = "suite"):
  repo = pathlib.Path(__file__).resolve().parents[1]
  out = pathlib.Path(os.environ.get("RUNPLZ_OUT", "/content/out"))
  out.mkdir(parents=True, exist_ok=True)
  py = sys.executable
  env = dict(os.environ, PYTHONPATH=str(repo))

  _run(
    [
      "bash",
      "-c",
      "nvidia-smi || true; lscpu | grep -E 'Model name|CPU\\(s\\):' || nproc; free -g | head -2; nvcc --version || true; python --version",
    ],
    cwd=repo,
    env=env,
    label="system",
    allow_fail=True,
  )
  _run([py, "-m", "pip", "install", "-q", "-e", "."], cwd=repo, env=env, label="install_parakeet")

  is_gpu = mode == "gpu"
  selected = benchmarks.strip() or (
    "array,diverse,nanogpt" if is_gpu else "array,diverse,nanogpt,trees,scientific,bio,pandas,isovar"
  )
  if is_gpu:
    _run(
      [
        py,
        "-m",
        "pip",
        "install",
        "-q",
        "faiss-gpu-cu12",
        "pykeops",
        "rdkit",
        "xarray",
        "pandas",
        "pyarrow",
        "biotite",
        "numba",
      ],
      cwd=repo,
      env=env,
      label="install_gpu_baselines",
      allow_fail=True,
    )
  else:
    _run(
      [
        py,
        "-m",
        "pip",
        "install",
        "-q",
        "faiss-cpu",
        "xarray",
        "pykeops",
        "numba",
        "lightgbm",
        "xgboost",
        "rapidfuzz",
        "edlib",
        "parasail",
        "biopython",
        "biotite",
        "rdkit",
      ],
      cwd=repo,
      env=env,
      label="install_cpu_baselines",
      allow_fail=True,
    )

  _run(
    [
      py,
      "-m",
      "benchmarks",
      "--benchmarks",
      selected,
      "--device",
      "cuda" if is_gpu else "cpu",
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
    label=f"unified_benchmarks_{mode}",
  )


@app.local_entrypoint()
def main():
  run_suite.remote(mode=MODE, threads=THREADS, benchmarks=BENCHMARKS, scale=SCALE)
