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
    "polars",
    "duckdb",
    "pykeops",
    "jax[cuda12]",
    "scipy",
    "scikit-learn",
    "scikit-image",
    "catboost",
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
    "polars",
    "duckdb",
    "scikit-learn",
    "scikit-image",
    "faiss-cpu",
    "xarray",
    "pykeops",
    "torch",
    "jax[cpu]",
    "lightgbm",
    "xgboost",
    "catboost",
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


@app.function(image=gpu_image, gpu="A100-80GB", cpu=8, memory=32768, timeout=3600)
def run_gpu_suite(
  benchmarks: str = "array,diverse,nanogpt",
  scale: str = "suite",
  release_extras: bool = False,
) -> str:
  import json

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
  bundle = json.loads((out / "suite_cuda.json").read_text(encoding="utf-8"))
  if release_extras:
    pw_path = out / "pairwise_cuda.json"
    subprocess.run(
      [sys.executable, "-m", "benchmarks.gpu_pairwise_fold", "--output", str(pw_path)],
      cwd=repo,
      env=dict(env, PARAKEET_CACHE_DIR=str(out / "_cache_pairwise")),
      check=True,
    )
    bundle["stages"]["pairwise"] = json.loads(pw_path.read_text(encoding="utf-8"))
    sc_path = out / "showcase_cuda.json"
    subprocess.run(
      [sys.executable, "-m", "benchmarks.gpu_showcase", "--json", str(sc_path)],
      cwd=repo,
      env=dict(env, PARAKEET_CACHE_DIR=str(out / "_cache_showcase")),
      check=True,
    )
    bundle["stages"]["guide"] = {"showcase": json.loads(sc_path.read_text(encoding="utf-8"))["rows"]}
  return json.dumps(bundle, indent=2)


@app.function(image=cpu_image, cpu=(32, 32), memory=65536, timeout=3600)
def run_cpu_suite(
  benchmarks: str = "array,diverse,nanogpt",
  scale: str = "suite",
  threads: int = 32,
  release_extras: bool = False,
) -> str:
  import json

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
  bundle = json.loads((out / "suite_cpu.json").read_text(encoding="utf-8"))
  if release_extras:
    sr_path = out / "shape_reuse_cpu.json"
    subprocess.run(
      [
        sys.executable,
        "-m",
        "benchmarks.release_comparison",
        "cpu",
        str(sr_path),
        "--scale",
        "release",
        "--threads",
        str(threads),
        "--all-tasks",
      ],
      cwd=repo,
      env=dict(
        env,
        PARAKEET_CACHE_DIR=str(out / "_cache_shape_reuse"),
        PARAKEET_NUM_THREADS=str(threads),
        OMP_NUM_THREADS=str(threads),
      ),
      check=True,
    )
    bundle["stages"]["shape_reuse"] = json.loads(sr_path.read_text(encoding="utf-8"))
    guide_path = out / "guide_cpu.json"
    guide_py = out / "_run_guide_cpu.py"
    guide_py.write_text(
      "import json, pathlib, time, numpy as np, parakeet as par\n"
      "from benchmarks import gpu_showcase, run as bench_run\n"
      "def mm(x, y):\n"
      "  return x @ y\n"
      "micro = bench_run.main(['--repeat', '5'])\n"
      "show = gpu_showcase.main(['--repeat', '2'])\n"
      "rng = np.random.default_rng(0)\n"
      "a = rng.standard_normal((1024, 1024))\n"
      "b = rng.standard_normal((1024, 1024))\n"
      "def best(fn, n=5):\n"
      "  fn()\n"
      "  t = float('inf')\n"
      "  for _ in range(n):\n"
      "    t0 = time.perf_counter(); fn(); t = min(t, time.perf_counter() - t0)\n"
      "  return t * 1e3\n"
      "tiling = {'NumPy BLAS': best(lambda: a @ b)}\n"
      "for tiled, label in ((False, 'untiled'), (True, 'tiled')):\n"
      "  for bk in ('c', 'multicore'):\n"
      "    with par.options(tiling=tiled, blas=False):\n"
      "      jf = par.jit(mm, backend=bk)\n"
      "      tiling[f'{label} {bk}'] = best(lambda f=jf: f(a, b))\n"
      f"pathlib.Path({str(guide_path)!r}).write_text(json.dumps({{'microbenchmarks': micro, 'tiling': tiling, 'showcase': show}}, indent=2))\n",
      encoding="utf-8",
    )
    subprocess.run(
      [sys.executable, str(guide_py)],
      cwd=repo,
      env=dict(
        env,
        PARAKEET_CACHE_DIR=str(out / "_cache_guide_cpu"),
        PARAKEET_NUM_THREADS=str(threads),
        OMP_NUM_THREADS=str(threads),
      ),
      check=True,
    )
    bundle["stages"]["guide"] = json.loads(guide_path.read_text(encoding="utf-8"))
  return json.dumps(bundle, indent=2)


def _stamp_release_metadata(bundle_text: str, release: str, revision: str) -> str:
  import json

  raw = json.loads(bundle_text)
  prov = raw.get("provenance", {})
  gpu_name = None
  for sv in raw.get("stages", {}).values():
    if isinstance(sv, dict) and isinstance(sv.get("gpu"), str):
      gpu_name = sv["gpu"]
      break
  runs = {}
  for stage in sorted(raw.get("stages", {})):
    entry = {"revision": revision, "provenance": prov}
    if gpu_name:
      entry["gpu"] = gpu_name
    runs[stage] = entry
  ordered = {
    "release": release,
    "revision": revision,
    "mode": raw.get("mode"),
    "scale": raw.get("scale"),
    "provenance": prov,
    "stages": raw.get("stages", {}),
    "failures": raw.get("failures", {}),
    "runs": runs,
  }
  return json.dumps(ordered, indent=2) + "\n"


@app.local_entrypoint()
def main(
  benchmarks: str = "array,diverse,nanogpt",
  device: str = "both",
  scale: str = "suite",
  threads: int = 32,
  out_dir: str = "/tmp/parakeet-unified-suite",
  release_extras: bool = False,
):
  out = pathlib.Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)

  gpu_call = (
    run_gpu_suite.spawn(benchmarks=benchmarks, scale=scale, release_extras=release_extras)
    if device in ("gpu", "cuda", "both")
    else None
  )
  cpu_call = (
    run_cpu_suite.spawn(benchmarks=benchmarks, scale=scale, threads=threads, release_extras=release_extras)
    if device in ("cpu", "both")
    else None
  )

  release = ""
  revision = ""
  if release_extras:
    ns: dict[str, str] = {}
    exec((REPO / "parakeet" / "_version.py").read_text(encoding="utf-8"), ns)
    release = f"v{ns['__version__']}"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

  if gpu_call is not None:
    gpu_json = gpu_call.get()
    if release_extras:
      gpu_json = _stamp_release_metadata(gpu_json, release, revision)
    gp = out / "suite-a100.json"
    gp.write_text(gpu_json, encoding="utf-8")
    print(f"Saved GPU bundle: {gp} ({len(gpu_json)} bytes)")

  if cpu_call is not None:
    cpu_json = cpu_call.get()
    if release_extras:
      cpu_json = _stamp_release_metadata(cpu_json, release, revision)
    cp = out / "suite-cpu32.json"
    cp.write_text(cpu_json, encoding="utf-8")
    print(f"Saved CPU bundle: {cp} ({len(cpu_json)} bytes)")
