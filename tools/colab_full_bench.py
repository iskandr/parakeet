"""Unified Google Colab benchmark runner via ``runplz``.

Delegates to ``python -m benchmarks`` so Colab (GPU or TPU/CPU host) runs the
exact same selectable benchmark suites, shapes, and ``--release-extras`` stages
as ``tools/modal_suite_bench.py``.

Usage::

    # 1. Full unified NVIDIA A100 GPU release suite
    PARAKEET_BENCH_MODE=gpu PARAKEET_COLAB_GPU=A100 PARAKEET_BENCHMARKS=all \
      PARAKEET_RELEASE_EXTRAS=1 \
      runplz --outputs-dir /tmp/parakeet-a100-suite colab tools/colab_full_bench.py

    # 2. Select specific GPU benchmarks (e.g. bio, scientific, or cuda_compilers)
    PARAKEET_BENCH_MODE=gpu PARAKEET_COLAB_GPU=A100 PARAKEET_BENCHMARKS=bio,scientific \
      runplz --outputs-dir /tmp/parakeet-gpu-scibio colab tools/colab_full_bench.py

    # 3. Full unified Colab CPU release suite (v6e1 = 44-vCPU host -> 32 threads; v5e1 = 24-vCPU host)
    PARAKEET_BENCH_MODE=cpu PARAKEET_COLAB_TPU=v6e1 PARAKEET_BENCHMARKS=all \
      PARAKEET_RELEASE_EXTRAS=1 \
      runplz --outputs-dir /tmp/parakeet-cpu-suite colab tools/colab_full_bench.py

    # 4. Detached run on runplz >= 5.0.0 (monitor with status/tail, fetch with collect)
    PARAKEET_BENCH_MODE=cpu PARAKEET_BENCHMARKS=bio,diverse \
      runplz --detach --outputs-dir /tmp/parakeet-cpu-spot colab tools/colab_full_bench.py
    runplz status --outputs-dir /tmp/parakeet-cpu-spot
    runplz tail --outputs-dir /tmp/parakeet-cpu-spot -f
    runplz collect --outputs-dir /tmp/parakeet-cpu-spot
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

from runplz import App, ColabConfig, Image

try:
  from runplz import Retries

  _RETRY_KW: dict[str, object] = {"retries": Retries(2, delay=10)}
except ImportError:
  _RETRY_KW = {}

MODE = os.environ.get("PARAKEET_BENCH_MODE", "gpu")
TPU = os.environ.get("PARAKEET_COLAB_TPU") or None
GPU = None if (TPU or MODE == "cpu") else os.environ.get("PARAKEET_COLAB_GPU", "A100")
THREADS = int(os.environ.get("PARAKEET_CPU_THREADS", "0"))
BENCHMARKS = os.environ.get("PARAKEET_BENCHMARKS", "")
SCALE = os.environ.get("PARAKEET_BENCH_SCALE", "suite")
RELEASE_EXTRAS = os.environ.get("PARAKEET_RELEASE_EXTRAS", "").strip().lower() in ("1", "true", "yes")
RELEASE_VERSION = os.environ.get("PARAKEET_RELEASE_VERSION", "").strip()
RELEASE_REVISION = os.environ.get("PARAKEET_RELEASE_REVISION", "").strip()

app = App(
  "parakeet-full-bench",
  colab_config=ColabConfig(
    tpu=TPU,
    high_mem=(MODE == "gpu" and GPU == "A100"),
    fallback_to_standard_mem=True,
    exclude=("docs/assets/*.svg", "docs/assets/release/*.svg", "site", "out", ".pytest_cache", ".ruff_cache"),
  ),
)
image = Image.from_registry("python:3.12")


def _run(cmd: list[str], *, cwd: pathlib.Path, env: dict[str, str], label: str, allow_fail: bool = False) -> None:
  print(f"\n===== {label}: {' '.join(cmd)}", flush=True)
  proc = subprocess.run(cmd, cwd=cwd, env=env, check=False)
  if proc.returncode != 0:
    print(f"WARNING: {label} exited with code {proc.returncode}", flush=True)
    if not allow_fail:
      raise subprocess.CalledProcessError(proc.returncode, cmd)


def _pip_install(py: str, pkgs: list[str], *, cwd: pathlib.Path, env: dict[str, str], label: str) -> None:
  proc = subprocess.run([py, "-m", "pip", "install", "-q", *pkgs], cwd=cwd, env=env, check=False)
  if proc.returncode == 0:
    return
  print(f"WARNING: batch {label} failed (rc={proc.returncode}); installing packages individually", flush=True)
  for pkg in pkgs:
    _run([py, "-m", "pip", "install", "-q", pkg], cwd=cwd, env=env, label=f"{label}_{pkg}", allow_fail=True)


def _stamp_release_metadata(bundle: dict, release: str, revision: str) -> dict:
  prov = bundle.get("provenance", {})
  gpu_name = None
  for sv in bundle.get("stages", {}).values():
    if isinstance(sv, dict) and isinstance(sv.get("gpu"), str):
      gpu_name = sv["gpu"]
      break
  runs = {}
  for stage in sorted(bundle.get("stages", {})):
    entry = {"revision": revision, "provenance": prov}
    if gpu_name:
      entry["gpu"] = gpu_name
    runs[stage] = entry
  return {
    "release": release,
    "revision": revision,
    "mode": bundle.get("mode"),
    "scale": bundle.get("scale"),
    "provenance": prov,
    "stages": bundle.get("stages", {}),
    "failures": bundle.get("failures", {}),
    "runs": runs,
  }


@app.function(image=image, gpu=GPU, timeout=120 * 60, **_RETRY_KW)
def run_suite(
  mode: str = "gpu",
  threads: int = 0,
  benchmarks: str = "",
  scale: str = "suite",
  release_extras: bool = False,
  release_version: str = "",
  release_revision: str = "",
):
  repo = pathlib.Path(__file__).resolve().parents[1]
  out = pathlib.Path(os.environ.get("RUNPLZ_OUT", "/content/out"))
  out.mkdir(parents=True, exist_ok=True)
  py = sys.executable
  is_gpu = mode == "gpu"
  eff_threads = threads if threads > 0 else min(32, os.cpu_count() or 24)
  env = dict(os.environ, PYTHONPATH=str(repo))
  if is_gpu:
    env["PARAKEET_CUDA_SIMULATE"] = "0"
  else:
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PARAKEET_NUM_THREADS"] = str(eff_threads)
    env["OMP_NUM_THREADS"] = str(eff_threads)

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
  _run([py, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], cwd=repo, env=env, label="install_parakeet")

  selected = benchmarks.strip() or (
    "all"
    if release_extras
    else ("array,diverse,nanogpt" if is_gpu else "array,diverse,nanogpt,trees,scientific,bio,pandas,isovar")
  )
  if is_gpu:
    _pip_install(
      py,
      [
        "faiss-gpu-cu12",
        "pykeops",
        "rdkit",
        "xarray",
        "pandas",
        "pyarrow",
        "biotite",
        "numba",
        "xgboost",
        "threadpoolctl",
      ],
      cwd=repo,
      env=env,
      label="install_gpu_baselines",
    )
  else:
    _pip_install(
      py,
      [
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
        "threadpoolctl",
      ],
      cwd=repo,
      env=env,
      label="install_cpu_baselines",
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
      str(eff_threads),
      "--clean-cache",
      "--out-dir",
      str(out),
    ],
    cwd=repo,
    env=env,
    label=f"unified_benchmarks_{mode}",
  )

  if release_extras:
    raw_path = out / ("suite_cuda.json" if is_gpu else "suite_cpu.json")
    bundle = json.loads(raw_path.read_text(encoding="utf-8"))
    if is_gpu:
      pw_path = out / "pairwise_cuda.json"
      _run(
        [py, "-m", "benchmarks.gpu_pairwise_fold", "--output", str(pw_path)],
        cwd=repo,
        env=dict(env, PARAKEET_CACHE_DIR=str(out / "_cache_pairwise")),
        label="release_extra_pairwise_cuda",
      )
      bundle["stages"]["pairwise"] = json.loads(pw_path.read_text(encoding="utf-8"))
      sc_path = out / "showcase_cuda.json"
      _run(
        [py, "-m", "benchmarks.gpu_showcase", "--json", str(sc_path)],
        cwd=repo,
        env=dict(env, PARAKEET_CACHE_DIR=str(out / "_cache_showcase")),
        label="release_extra_showcase_cuda",
      )
      bundle["stages"]["guide"] = {"showcase": json.loads(sc_path.read_text(encoding="utf-8"))["rows"]}
    else:
      sr_path = out / "shape_reuse_cpu.json"
      _run(
        [
          py,
          "-m",
          "benchmarks.release_comparison",
          "cpu",
          str(sr_path),
          "--scale",
          "release",
          "--threads",
          str(eff_threads),
          "--all-tasks",
        ],
        cwd=repo,
        env=dict(env, PARAKEET_CACHE_DIR=str(out / "_cache_shape_reuse")),
        label="release_extra_shape_reuse_cpu",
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
      _run(
        [py, str(guide_py)],
        cwd=repo,
        env=dict(env, PARAKEET_CACHE_DIR=str(out / "_cache_guide_cpu")),
        label="release_extra_guide_cpu",
      )
      bundle["stages"]["guide"] = json.loads(guide_path.read_text(encoding="utf-8"))

    rel = release_version
    if not rel:
      ns: dict[str, str] = {}
      exec((repo / "parakeet" / "_version.py").read_text(encoding="utf-8"), ns)
      rel = f"v{ns['__version__']}"
    rev = release_revision or "unknown"
    stamped = _stamp_release_metadata(bundle, rel, rev)
    dest_name = "suite-a100.json" if is_gpu else "suite-cpu32.json"
    dest_path = out / dest_name
    dest_path.write_text(json.dumps(stamped, indent=2) + "\n", encoding="utf-8")
    print(f"Saved release bundle: {dest_path} ({dest_path.stat().st_size} bytes)", flush=True)


@app.local_entrypoint()
def main():
  repo = pathlib.Path(__file__).resolve().parents[1]
  rev = RELEASE_REVISION
  if not rev:
    try:
      rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    except Exception:
      rev = "unknown"
  run_suite.remote(
    mode=MODE,
    threads=THREADS,
    benchmarks=BENCHMARKS,
    scale=SCALE,
    release_extras=RELEASE_EXTRAS,
    release_version=RELEASE_VERSION,
    release_revision=rev,
  )
