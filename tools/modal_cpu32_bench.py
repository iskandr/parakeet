"""Run the full 32-core CPU benchmark suite on Modal (array, bio, trees, scientific).

Usage::

    modal run tools/modal_cpu32_bench.py --out-dir /tmp/parakeet-bench-cpu32-modal
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

import modal

REPO = pathlib.Path(__file__).resolve().parents[1]
app = modal.App("parakeet-cpu32-bench")

cpu_image = (
  modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
  .apt_install("gcc", "g++", "clang", "zlib1g-dev", "libgomp1")
  .pip_install(
    "numpy>=2.2",
    "numba",
    "scipy",
    "scikit-learn",
    "faiss-cpu",
    "pykeops",
    "torch",
    "lightgbm",
    "xgboost",
    "edlib",
    "rapidfuzz",
    "parasail",
    "mappy",
    "biopython",
    "biotite",
    "rdkit",
    "threadpoolctl",
  )
  .add_local_dir(
    REPO,
    remote_path="/opt/parakeet",
    ignore=[".git", ".venv", "__pycache__", "docs/assets/*.svg", "out", "*.pyc"],
  )
)


@app.function(image=cpu_image, cpu=(32, 32), memory=32768, timeout=2400)
def run_cpu32(threads: int = 32, stages: str = "release_cpu,bio,trees,scientific") -> dict[str, str]:
  repo = pathlib.Path("/opt/parakeet")
  out = pathlib.Path("/tmp/parakeet_out")
  out.mkdir(parents=True, exist_ok=True)
  py = sys.executable
  only = {s.strip() for s in stages.split(",") if s.strip()}
  env = dict(
    os.environ,
    PYTHONPATH=str(repo),
    PARAKEET_NUM_THREADS=str(threads),
    OMP_NUM_THREADS=str(threads),
  )

  def _run(cmd, label):
    stage_cache = f"/tmp/parakeet_cache_{label}"
    shutil.rmtree(stage_cache, ignore_errors=True)
    stage_env = dict(env, PARAKEET_CACHE_DIR=stage_cache)
    print(f"\n===== {label}: {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, cwd=repo, env=stage_env, check=False)
    if p.returncode != 0:
      print(f"WARNING: {label} exited with code {p.returncode}", flush=True)

  _run(["bash", "-c", "lscpu | grep -E 'Model name|CPU\\(s\\):' || nproc; free -g | head -2"], "system")
  if "release_cpu" in only:
    _run(
      [
        py,
        "-m",
        "benchmarks.release_comparison",
        "cpu",
        str(out / "cpu_32t_release.json"),
        "--threads",
        str(threads),
        "--all-tasks",
      ],
      "release_cpu",
    )
  if "bio" in only:
    _run([py, "-m", "benchmarks.bio_head_to_head", "--json", str(out / "cpu_32t_bio.json")], "bio")
  if "trees" in only:
    _run([py, "-m", "benchmarks.tree_models", "--json", str(out / "cpu_32t_trees.json")], "trees")
  if "scientific" in only:
    _run(
      [
        py,
        "-m",
        "benchmarks.scientific_suite",
        "--threads",
        str(threads),
        "--json",
        str(out / "cpu_32t_scientific.json"),
      ],
      "scientific",
    )

  results: dict[str, str] = {}
  for p in sorted(out.glob("*.json")):
    results[p.name] = p.read_text()
    print(f"Captured {p.name} ({len(results[p.name])} bytes)", flush=True)
  return results


@app.local_entrypoint()
def main(
  out_dir: str = "/tmp/parakeet-bench-cpu32-modal", threads: int = 32, stages: str = "release_cpu,bio,trees,scientific"
):
  files = run_cpu32.remote(threads=threads, stages=stages)
  dst = pathlib.Path(out_dir)
  dst.mkdir(parents=True, exist_ok=True)
  for name, content in files.items():
    (dst / name).write_text(content)
    print(f"Wrote {dst / name} ({len(content)} bytes)")
