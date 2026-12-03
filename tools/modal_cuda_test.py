"""Run Parakeet's real NVIDIA GPU CUDA pytest suite on Modal hardware.

Local ``PARAKEET_CUDA_SIMULATE=1`` checks generated CUDA C++ indexing and math
on CPU, whereas this runner executes the exact CUDA pytest suite on a physical
NVIDIA GPU (real NVRTC/PTX compilation, Tensor Core ``mma.sync``,
``cp.async.cg``, ``cuFuncSetAttribute`` opt-in dynamic SMEM, and CUDA Graphs).

Usage::

    modal run tools/modal_cuda_test.py
    modal run tools/modal_cuda_test.py --tests tests/test_cuda_phase2.py
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import modal

REPO = pathlib.Path(__file__).resolve().parents[1]
app = modal.App("parakeet-cuda-pytest")
IGNORE = [".git", ".venv", "__pycache__", "docs/assets/*.svg", "out", "site", "*.pyc"]

DEFAULT_CUDA_TESTS = (
  "tests/test_cuda_phase0.py",
  "tests/test_cuda_phase1.py",
  "tests/test_cuda_phase2.py",
  "tests/test_gpu_residency_scans.py",
  "tests/test_monoidal_matrix_units.py",
  "tests/test_ptx_backend.py",
  "tests/test_wave5e_fp16_mma_and_cp_async.py",
  "tests/test_issue_262_ragged_gpu_workspace.py",
)

gpu_image = (
  modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu24.04", add_python="3.12")
  .apt_install("gcc", "g++", "git")
  .pip_install("numpy>=2.2", "cupy-cuda12x", "ml_dtypes", "pytest")
  .add_local_dir(REPO, remote_path="/opt/parakeet", ignore=IGNORE)
)


@app.function(image=gpu_image, gpu=["A100-80GB", "A100-40GB"], cpu=8, memory=32768, timeout=900)
def run_cuda_pytest(test_targets: list[str]) -> int:
  env = dict(os.environ, PYTHONPATH="/opt/parakeet", PARAKEET_CUDA_SIMULATE="0")
  subprocess.run(["nvidia-smi"], check=False)
  cmd = [sys.executable, "-m", "pytest", *test_targets, "-v"]
  print("Running:", " ".join(cmd), flush=True)
  proc = subprocess.run(cmd, cwd="/opt/parakeet", env=env, check=False)
  if proc.returncode != 0:
    raise RuntimeError(f"Real GPU CUDA pytest failed with exit code {proc.returncode}")
  return int(proc.returncode)


@app.local_entrypoint()
def main(tests: str = ""):
  targets = [t.strip() for t in tests.split(",") if t.strip()] if tests.strip() else list(DEFAULT_CUDA_TESTS)
  rc = run_cuda_pytest.remote(targets)
  print(f"Real GPU CUDA pytest exited with code {rc}")
