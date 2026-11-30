"""Unified Colab benchmark suite for NVIDIA A100 GPU and 24-core AMD EPYC CPU.

Every GPU problem is calibrated (``--scale suite``) so even the fastest GPU
comparator runs > 10 ms, and every shared GPU+CPU workload runs at the exact
same problem shape on both hardware tiers before merging into one
provenance-tracked JSON per tier (``colab-a100-suite.json`` /
``colab-epyc24-suite.json``).

Usage::

    # 1. Full unified NVIDIA A100 GPU suite (>10 ms calibrated sizes)
    PK_BENCH_MODE=gpu PK_COLAB_GPU=A100 runplz --outputs-dir /tmp/pk-a100-suite colab tools/colab_full_bench.py

    # 2. Full unified 24-core Colab AMD EPYC CPU suite (matched shapes + CPU suites)
    PK_BENCH_MODE=cpu PK_COLAB_TPU=v5e1 runplz --outputs-dir /tmp/pk-epyc-suite colab tools/colab_full_bench.py
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
from datetime import UTC, datetime

from runplz import App, ColabConfig, Image

MODE = os.environ.get("PK_BENCH_MODE", "gpu")
TPU = os.environ.get("PK_COLAB_TPU") or None
GPU = None if (TPU or MODE == "cpu") else os.environ.get("PK_COLAB_GPU", "A100")
THREADS = int(os.environ.get("PK_CPU_THREADS", "32"))
STAGES = os.environ.get("PK_BENCH_STAGES", "")

app = App("parakeet-full-bench", colab_config=ColabConfig(tpu=TPU))
image = Image.from_registry("python:3.12")


def _run(cmd, *, cwd, env, label, allow_fail=False):
  print(f"\n===== {label}: {' '.join(cmd)}", flush=True)
  p = subprocess.run(cmd, cwd=cwd, env=env, check=False)
  if p.returncode != 0:
    print(f"WARNING: {label} exited with code {p.returncode}", flush=True)
    if not allow_fail:
      raise subprocess.CalledProcessError(p.returncode, cmd)


def _git_sha(repo: pathlib.Path) -> str:
  try:
    return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True).strip()
  except Exception:  # noqa: BLE001
    return "unknown"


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


@app.function(image=image, gpu=GPU, timeout=60 * 60)
def run_suite(mode: str = "gpu", threads: int = 32, stages: str = ""):
  repo = pathlib.Path(__file__).resolve().parents[1]
  out = pathlib.Path(os.environ.get("RUNPLZ_OUT", "/content/out"))
  out.mkdir(parents=True, exist_ok=True)
  py = sys.executable
  env = dict(os.environ, PYTHONPATH=str(repo))
  default_stages = (
    {"suite_array", "suite_diverse", "suite_nanogpt"}
    if mode == "gpu"
    else {"suite_cpu", "suite_diverse", "trees", "scientific", "bio", "pandas"}
  )
  only = {s.strip() for s in stages.split(",") if s.strip()} if stages.strip() else default_stages

  def want(name: str) -> bool:
    return name in only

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

  if mode == "gpu":
    _run(
      [py, "-m", "pip", "install", "-q", "faiss-gpu-cu12", "pykeops"],
      cwd=repo,
      env=env,
      label="install_gpu_baselines",
      allow_fail=True,
    )

    if want("suite_array"):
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
          allow_fail=True,
        )
      merged_arr = _merge_release_providers(prov_files)
      if merged_arr is not None:
        (out / "gpu_suite_array.json").write_text(json.dumps(merged_arr, indent=2) + "\n")

    if want("suite_diverse"):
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
        allow_fail=True,
      )

    if want("suite_nanogpt"):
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
        allow_fail=True,
      )

    if want("release_fp32"):
      for prov in ("array", "torch", "jax", "faiss", "keops"):
        _run(
          [
            py,
            "-m",
            "benchmarks.release_comparison",
            prov,
            str(out / f"gpu_release_fp32_{prov}.json"),
            "--scale",
            "release",
          ],
          cwd=repo,
          env=env,
          label=f"release_fp32_{prov}",
          allow_fail=True,
        )

    if want("release_tf32"):
      for prov in ("array", "torch", "jax", "faiss", "keops"):
        _run(
          [
            py,
            "-m",
            "benchmarks.release_comparison",
            prov,
            str(out / f"gpu_release_tf32_{prov}.json"),
            "--scale",
            "release",
            "--tensor-cores",
          ],
          cwd=repo,
          env=env,
          label=f"release_tf32_{prov}",
          allow_fail=True,
        )

    if want("large"):
      for prov in ("array", "torch", "jax", "faiss", "keops"):
        _run(
          [
            py,
            "-m",
            "benchmarks.release_comparison",
            prov,
            str(out / f"gpu_large_tf32_{prov}.json"),
            "--scale",
            "large",
            "--tensor-cores",
          ],
          cwd=repo,
          env=env,
          label=f"large_tf32_{prov}",
          allow_fail=True,
        )

    if want("compilers"):
      _run(
        [
          py,
          "-m",
          "benchmarks.nanogpt_bench",
          "--device",
          "cuda",
          "--compare-cuda-compilers",
          "--steps",
          "20",
          "--output",
          str(out / "gpu_nanogpt_compilers.json"),
        ],
        cwd=repo,
        env=env,
        label="nanogpt_cuda_compilers",
        allow_fail=True,
      )
      for comp in ("nvrtc", "ptx", "nvcc"):
        _run(
          [
            py,
            "-m",
            "benchmarks.release_comparison",
            "array",
            str(out / f"gpu_release_tf32_{comp}.json"),
            "--scale",
            "release",
            "--tensor-cores",
            "--cuda-compiler",
            comp,
          ],
          cwd=repo,
          env=env,
          label=f"release_tf32_{comp}",
          allow_fail=True,
        )

    if want("nanogpt"):
      _run(
        [
          py,
          "-m",
          "benchmarks.nanogpt_bench",
          "--device",
          "cuda",
          "--no-mapped",
          "--steps",
          "20",
          "--output",
          str(out / "gpu_nanogpt.json"),
        ],
        cwd=repo,
        env=env,
        label="nanogpt_all",
        allow_fail=True,
      )

    if want("gallery"):
      _run(
        [
          py,
          "-m",
          "benchmarks.gallery_bench",
          "--output",
          str(out / "gpu_gallery.json"),
        ],
        cwd=repo,
        env=env,
        label="gallery_gpu",
        allow_fail=True,
      )

    if want("pairwise"):
      _run(
        [py, "-m", "benchmarks.gpu_pairwise_fold", "--output", str(out / "gpu_pairwise_fold.json")],
        cwd=repo,
        env=env,
        label="gpu_pairwise_fold",
        allow_fail=True,
      )

    if want("diverse"):
      _run(
        [
          py,
          "-m",
          "benchmarks.diverse_suite",
          "--gpu",
          "--repeats",
          "7",
          "--json",
          str(out / "gpu_a100_diverse.json"),
        ],
        cwd=repo,
        env=env,
        label="gpu_a100_diverse",
        allow_fail=True,
      )

  else:
    eff_threads = min(threads, os.cpu_count() or threads)
    print(f"CPU host detected {os.cpu_count()} cores; running with {eff_threads} threads", flush=True)
    _run(
      [
        py,
        "-m",
        "pip",
        "install",
        "-q",
        "numba",
        "faiss-cpu",
        "pykeops",
        "scipy",
        "pandas",
        "pyarrow",
        "scikit-learn",
        "scikit-image",
        "lightgbm",
        "xgboost",
        "edlib",
        "rapidfuzz",
        "parasail",
        "mappy",
        "biopython",
        "biotite",
        "rdkit",
      ],
      cwd=repo,
      env=env,
      label="install_cpu_baselines",
      allow_fail=True,
    )

    if want("suite_cpu"):
      cpu_env = dict(
        env,
        JAX_PLATFORMS="cpu",
        PARAKEET_NUM_THREADS=str(eff_threads),
        OMP_NUM_THREADS=str(eff_threads),
      )
      _run(
        [
          py,
          "-m",
          "benchmarks.release_comparison",
          "cpu",
          str(out / f"cpu_{eff_threads}t_suite_array.json"),
          "--scale",
          "suite",
          "--threads",
          str(eff_threads),
          "--all-tasks",
          "--repeats",
          "5",
        ],
        cwd=repo,
        env=cpu_env,
        label=f"cpu_{eff_threads}t_suite_array",
        allow_fail=True,
      )

    if want("suite_diverse"):
      div_cache = pathlib.Path("/tmp/parakeet-cache-diverse-suite")
      if div_cache.exists():
        import shutil

        shutil.rmtree(div_cache, ignore_errors=True)
      div_env = dict(
        env,
        JAX_PLATFORMS="cpu",
        PARAKEET_NUM_THREADS=str(eff_threads),
        OMP_NUM_THREADS=str(eff_threads),
        PARAKEET_CACHE_DIR=str(div_cache),
      )
      _run(
        [
          py,
          "-m",
          "benchmarks.diverse_suite",
          "--scale",
          "suite",
          "--repeats",
          "5",
          "--json",
          str(out / f"cpu_{eff_threads}t_suite_diverse.json"),
        ],
        cwd=repo,
        env=div_env,
        label=f"cpu_{eff_threads}t_suite_diverse",
        allow_fail=True,
      )

    if want("release_cpu"):
      _run(
        [
          py,
          "-m",
          "benchmarks.release_comparison",
          "cpu",
          str(out / f"cpu_{eff_threads}t_release.json"),
          "--threads",
          str(eff_threads),
          "--all-tasks",
        ],
        cwd=repo,
        env=env,
        label=f"cpu_{eff_threads}t_release",
        allow_fail=True,
      )

    if want("bio"):
      bio_cache = pathlib.Path("/tmp/parakeet-cache-bio")
      if bio_cache.exists():
        import shutil

        shutil.rmtree(bio_cache, ignore_errors=True)
      # Install official prebuilt Linux salmon binary for RNA-seq quantification head-to-head
      salmon_dir = pathlib.Path("/tmp/salmon")
      if not (salmon_dir / "bin" / "salmon").exists():
        _run(
          [
            "bash",
            "-c",
            "mkdir -p /tmp/salmon && curl -fsSL https://github.com/COMBINE-lab/salmon/releases/download/v1.10.0/salmon-1.10.0_linux_x86_64.tar.gz"
            " | tar -xz --strip-components=1 -C /tmp/salmon && /tmp/salmon/bin/salmon --version",
          ],
          cwd=repo,
          env=env,
          label="install_salmon",
          allow_fail=True,
        )
      bio_path = f"{salmon_dir / 'bin'}:{env.get('PATH', '')}"
      bio_env = dict(
        env,
        PATH=bio_path,
        PARAKEET_NUM_THREADS=str(eff_threads),
        OMP_NUM_THREADS=str(eff_threads),
        PARAKEET_CACHE_DIR=str(bio_cache),
      )
      _run(
        [
          py,
          "-m",
          "benchmarks.bio_head_to_head",
          "--threads",
          str(eff_threads),
          "--json",
          str(out / f"cpu_{eff_threads}t_bio.json"),
        ],
        cwd=repo,
        env=bio_env,
        label=f"cpu_{eff_threads}t_bio",
        allow_fail=True,
      )

    if want("trees"):
      tree_env = dict(env, PARAKEET_NUM_THREADS=str(eff_threads), OMP_NUM_THREADS=str(eff_threads))
      _run(
        [py, "-m", "benchmarks.tree_models", "--json", str(out / f"cpu_{eff_threads}t_trees.json")],
        cwd=repo,
        env=tree_env,
        label="tree_models",
        allow_fail=True,
      )

    if want("scientific"):
      sci_cache = pathlib.Path("/tmp/parakeet-cache-scientific")
      if sci_cache.exists():
        import shutil

        shutil.rmtree(sci_cache, ignore_errors=True)
      sci_env = dict(
        env,
        PARAKEET_NUM_THREADS=str(eff_threads),
        OMP_NUM_THREADS=str(eff_threads),
        PARAKEET_CACHE_DIR=str(sci_cache),
      )
      _run(
        [
          py,
          "-m",
          "benchmarks.scientific_suite",
          "--threads",
          str(eff_threads),
          "--json",
          str(out / f"cpu_{eff_threads}t_scientific.json"),
        ],
        cwd=repo,
        env=sci_env,
        label=f"cpu_{eff_threads}t_scientific",
        allow_fail=True,
      )

    if want("pandas"):
      pd_cache = pathlib.Path("/tmp/parakeet-cache-pandas")
      if pd_cache.exists():
        import shutil

        shutil.rmtree(pd_cache, ignore_errors=True)
      pd_env = dict(
        env,
        PARAKEET_NUM_THREADS=str(eff_threads),
        OMP_NUM_THREADS=str(eff_threads),
        PARAKEET_CACHE_DIR=str(pd_cache),
      )
      _run(
        [
          py,
          "-m",
          "benchmarks.pandas_suite",
          "--threads",
          str(eff_threads),
          "--json",
          str(out / f"cpu_{eff_threads}t_pandas.json"),
        ],
        cwd=repo,
        env=pd_env,
        label=f"cpu_{eff_threads}t_pandas",
        allow_fail=True,
      )

    if want("diverse"):
      div_cache = pathlib.Path("/tmp/parakeet-cache-diverse")
      if div_cache.exists():
        import shutil

        shutil.rmtree(div_cache, ignore_errors=True)
      div_env = dict(
        env,
        JAX_PLATFORMS="cpu",
        PARAKEET_NUM_THREADS=str(eff_threads),
        OMP_NUM_THREADS=str(eff_threads),
        PARAKEET_CACHE_DIR=str(div_cache),
      )
      _run(
        [
          py,
          "-m",
          "benchmarks.diverse_suite",
          "--repeats",
          "7",
          "--json",
          str(out / f"cpu_{eff_threads}t_diverse.json"),
        ],
        cwd=repo,
        env=div_env,
        label=f"cpu_{eff_threads}t_diverse",
        allow_fail=True,
      )

  # Write one unified provenance-tracked suite manifest merging completed stages
  suite_bundle: dict = {
    "mode": mode,
    "scale": "suite",
    "git_sha": _git_sha(repo),
    "timestamp_utc": datetime.now(UTC).isoformat(),
    "stages": {},
  }
  stage_map = (
    {
      "array": out / "gpu_suite_array.json",
      "diverse": out / "gpu_suite_diverse.json",
      "nanogpt": out / "gpu_suite_nanogpt.json",
    }
    if mode == "gpu"
    else {
      "array": out / f"cpu_{min(threads, os.cpu_count() or threads)}t_suite_array.json",
      "diverse": out / f"cpu_{min(threads, os.cpu_count() or threads)}t_suite_diverse.json",
      "trees": out / f"cpu_{min(threads, os.cpu_count() or threads)}t_trees.json",
      "scientific": out / f"cpu_{min(threads, os.cpu_count() or threads)}t_scientific.json",
      "bio": out / f"cpu_{min(threads, os.cpu_count() or threads)}t_bio.json",
      "pandas": out / f"cpu_{min(threads, os.cpu_count() or threads)}t_pandas.json",
    }
  )
  for k, p in stage_map.items():
    if p.exists():
      suite_bundle["stages"][k] = json.loads(p.read_text())
  if suite_bundle["stages"]:
    bundle_name = (
      "colab-a100-suite.json" if mode == "gpu" else f"colab-cpu{min(threads, os.cpu_count() or threads)}-suite.json"
    )
    (out / bundle_name).write_text(json.dumps(suite_bundle, indent=2) + "\n")

  print("\n===== Output files in", out, flush=True)
  for p in sorted(out.glob("*.json")):
    print(" ", p.name, p.stat().st_size, "bytes", flush=True)


@app.local_entrypoint()
def main():
  run_suite.remote(mode=MODE, threads=THREADS, stages=STAGES)
