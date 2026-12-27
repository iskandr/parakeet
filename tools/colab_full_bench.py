"""Unified Google Colab benchmark runner via ``runplz``.

Delegates to ``python -m benchmarks`` so Colab (A100 GPU or TPU CPU host) runs
the exact same selectable benchmark suites, shapes, paired BLAS modes
(default + Parakeet-only ``PARAKEET_BLAS=0``), and ``--release-extras`` stages
as ``tools/gcp_release_bench.py``.

Usage::

    # 1. Full unified NVIDIA A100 GPU release suite (default + PARAKEET_BLAS=0)
    PARAKEET_BENCH_MODE=gpu PARAKEET_COLAB_GPU=A100 PARAKEET_BENCHMARKS=all \\
      PARAKEET_BLAS_MODE=both PARAKEET_RELEASE_EXTRAS=1 \\
      runplz --outputs-dir /tmp/parakeet-a100-suite colab tools/colab_full_bench.py

    # 2. Full unified Colab CPU release suite (v6e1 = 44-vCPU host -> 32 threads)
    PARAKEET_BENCH_MODE=cpu PARAKEET_COLAB_TPU=v6e1 PARAKEET_CPU_THREADS=32 \\
      PARAKEET_BENCHMARKS=all PARAKEET_BLAS_MODE=both PARAKEET_RELEASE_EXTRAS=1 \\
      runplz --outputs-dir /tmp/parakeet-cpu-suite colab tools/colab_full_bench.py
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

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
BLAS_MODE = os.environ.get("PARAKEET_BLAS_MODE", "both")
MIN_WINDOW_S = float(os.environ.get("PARAKEET_BENCH_MIN_WINDOW_S", "0.05"))
RELEASE_EXTRAS = os.environ.get("PARAKEET_RELEASE_EXTRAS", "").strip().lower() in ("1", "true", "yes")
RELEASE_VERSION = os.environ.get("PARAKEET_RELEASE_VERSION", "").strip()
RELEASE_REVISION = os.environ.get("PARAKEET_RELEASE_REVISION", "").strip()
_HIGH_MEM_ENV = os.environ.get("PARAKEET_COLAB_HIGH_MEM", "").strip().lower()
HIGH_MEM = (
  _HIGH_MEM_ENV in ("1", "true", "yes")
  if _HIGH_MEM_ENV
  else ((MODE == "gpu" and GPU == "A100") or (MODE == "cpu" and not TPU))
)

app = App(
  "parakeet-full-bench",
  colab_config=ColabConfig(
    tpu=TPU,
    high_mem=HIGH_MEM,
    fallback_to_standard_mem=True,
    exclude=(
      ".git",
      ".venv",
      "docs/assets/*.svg",
      "docs/assets/release/*.svg",
      "docs/assets/suite-*.json",
      "site",
      "out",
      ".pytest_cache",
      ".ruff_cache",
    ),
  ),
)
image = Image.from_registry("python:3.12")

CPU_PACKAGES: tuple[str, ...] = (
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

GPU_CU13_PACKAGES: tuple[str, ...] = (
  "numpy>=2.2",
  "cupy-cuda13x",
  "numba",
  "scipy",
  "pandas",
  "pyarrow",
  "polars",
  "duckdb",
  "scikit-learn",
  "scikit-image",
  "faiss-gpu-cu12",
  "xarray",
  "pykeops",
  "torch>=2.15",
  "jax[cuda13]",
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

GPU_CU12_EXTRA_PACKAGES: tuple[str, ...] = (
  "faiss-gpu-cu12",
  "pykeops",
  "polars",
  "duckdb",
  "catboost",
  "xgboost",
  "lightgbm",
  "numba",
  "rdkit",
  "biotite",
  "xarray",
  "rapidfuzz",
  "edlib",
  "parasail",
  "biopython",
  "scikit-learn",
  "scikit-image",
  "threadpoolctl",
)


def _run(cmd: list[str], *, cwd: pathlib.Path, env: dict[str, str], label: str, allow_fail: bool = False) -> int:
  print(f"\n===== {label}: {' '.join(cmd)}", flush=True)
  proc = subprocess.run(cmd, cwd=cwd, env=env, check=False)
  if proc.returncode != 0:
    print(f"WARNING: {label} exited with code {proc.returncode}", flush=True)
    if not allow_fail:
      raise subprocess.CalledProcessError(proc.returncode, cmd)
  return proc.returncode


def _ensure_uv(env: dict[str, str]) -> str | None:
  found = shutil.which("uv", path=env.get("PATH"))
  if found:
    return found
  subprocess.run(["bash", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"], env=env, check=False)
  local_uv = pathlib.Path.home() / ".local" / "bin" / "uv"
  if local_uv.is_file():
    env["PATH"] = f"{local_uv.parent}:{env.get('PATH', '')}"
    return str(local_uv)
  return shutil.which("uv", path=env.get("PATH"))


def _driver_major() -> int:
  try:
    out = subprocess.check_output(
      ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip()
    return int(out.splitlines()[0].split(".")[0])
  except Exception:  # noqa: BLE001
    return 0


def _setup_python(is_gpu: bool, *, repo: pathlib.Path, out: pathlib.Path, env: dict[str, str]) -> str:
  """Prepare a Python environment with the complete benchmark comparator stack."""
  _run(
    [
      "bash",
      "-c",
      "apt-get update -qq && apt-get install -y -qq gcc g++ zlib1g-dev libgomp1 python3-dev || true",
    ],
    cwd=repo,
    env=env,
    label="apt_compilers",
    allow_fail=True,
  )
  uv = _ensure_uv(env)
  venv_dir = pathlib.Path("/tmp/parakeet-colab-venv")

  if not is_gpu:
    if uv:
      _run([uv, "venv", "--python", "3.12", str(venv_dir)], cwd=repo, env=env, label="create_cpu_venv")
      py = str(venv_dir / "bin" / "python")
      _run([uv, "pip", "install", "--python", py, *CPU_PACKAGES], cwd=repo, env=env, label="install_cpu_packages")
      _run(
        [
          py,
          "-c",
          "import torch, jax, numba, polars, duckdb, pyarrow, pykeops, faiss; "
          "print('PREFLIGHT:', 'torch', torch.__version__, 'jax', jax.__version__, "
          "'numba', numba.__version__, 'polars', polars.__version__)",
        ],
        cwd=repo,
        env=env,
        label="preflight_cpu",
      )
      return py
    py = sys.executable
    _run([py, "-m", "pip", "install", "-q", *CPU_PACKAGES], cwd=repo, env=env, label="pip_cpu_packages")
    return py

  drv = _driver_major()
  print(f"Detected NVIDIA driver major version: {drv}", flush=True)
  if uv and drv >= 580:
    _run([uv, "venv", "--python", "3.12", str(venv_dir)], cwd=repo, env=env, label="create_gpu_cu13_venv")
    py = str(venv_dir / "bin" / "python")
    _run(
      [uv, "pip", "install", "--python", py, *GPU_CU13_PACKAGES],
      cwd=repo,
      env=env,
      label="install_gpu_cu13_packages",
    )
    _run(
      [uv, "pip", "install", "--python", py, "--extra-index-url=https://pypi.nvidia.com", "cudf-cu13"],
      cwd=repo,
      env=env,
      label="install_cudf_cu13",
      allow_fail=True,
    )
    _run(
      [
        py,
        "-c",
        "import torch, jax, cupy, cudf, faiss, pykeops; "
        "print('PREFLIGHT:', 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), "
        "'jax', jax.__version__, [d.platform for d in jax.devices()], "
        "'cupy', cupy.__version__, 'cudf', cudf.__version__)",
      ],
      cwd=repo,
      env=env,
      label="preflight_gpu_cu13",
    )
    return py

  # Driver < 580 (CUDA 12.x): use Colab's preinstalled CUDA 12 torch/jax/cupy/cudf and add missing comparators.
  py = sys.executable
  installer = [uv, "pip", "install", "--python", py] if uv else [py, "-m", "pip", "install", "-q"]
  if (
    _run([*installer, *GPU_CU12_EXTRA_PACKAGES], cwd=repo, env=env, label="install_gpu_cu12_extras", allow_fail=True)
    != 0
  ):
    for pkg in GPU_CU12_EXTRA_PACKAGES:
      _run([*installer, pkg], cwd=repo, env=env, label=f"install_{pkg}", allow_fail=True)
  _run(
    [
      py,
      "-c",
      "import torch, jax, cupy, faiss, pykeops; "
      "cudf_v = None\n"
      "try:\n  import cudf; cudf_v = cudf.__version__\n"
      "except Exception as e:\n  cudf_v = f'unavailable ({e})'\n"
      "print('PREFLIGHT:', 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), "
      "'jax', jax.__version__, [d.platform for d in jax.devices()], "
      "'cupy', cupy.__version__, 'cudf', cudf_v)",
    ],
    cwd=repo,
    env=env,
    label="preflight_gpu_cu12",
  )
  return py


def _stamp_release_metadata(
  bundle: dict,
  *,
  release: str,
  revision: str,
  is_gpu: bool,
  threads: int,
  accelerator: str,
  gpu_name: str | None = None,
) -> dict:
  prov = dict(bundle.get("provenance") or {})
  prov["git_sha"] = revision[:12]
  prov["colab"] = {
    "accelerator": accelerator,
    "threads": threads,
    "cpu_count": os.cpu_count(),
  }
  detected_gpu = gpu_name
  if detected_gpu is None:
    for sv in (bundle.get("stages") or {}).values():
      if isinstance(sv, dict) and isinstance(sv.get("gpu"), str):
        detected_gpu = sv["gpu"]
        break
  runs = {}
  for stage in sorted(bundle.get("stages") or {}):
    entry: dict[str, object] = {"revision": revision, "provenance": prov}
    if detected_gpu:
      entry["gpu"] = detected_gpu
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


@app.function(image=image, gpu=GPU, timeout=180 * 60, **_RETRY_KW)
def run_suite(
  mode: str = "gpu",
  threads: int = 0,
  benchmarks: str = "",
  scale: str = "suite",
  blas_mode: str = "both",
  min_window_s: float = 0.05,
  release_extras: bool = False,
  release_version: str = "",
  release_revision: str = "",
):
  repo = pathlib.Path(__file__).resolve().parents[1]
  out = pathlib.Path(os.environ.get("RUNPLZ_OUT", "/content/out"))
  out.mkdir(parents=True, exist_ok=True)
  is_gpu = mode == "gpu"
  eff_threads = threads if threads > 0 else (8 if is_gpu else min(32, os.cpu_count() or 24))
  env = dict(os.environ, PYTHONPATH=str(repo), MPLBACKEND="Agg")
  if is_gpu:
    cuda_home = env.get("CUDA_HOME", "/usr/local/cuda")
    env["CUDA_HOME"] = cuda_home
    lib_path = f"{cuda_home}/lib64:{cuda_home}/lib64/stubs"
    env["LIBRARY_PATH"] = f"{lib_path}:{env['LIBRARY_PATH']}" if env.get("LIBRARY_PATH") else lib_path
    env["PARAKEET_CUDA_SIMULATE"] = "0"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["OPENBLAS_NUM_THREADS"] = "1"
  else:
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PARAKEET_NUM_THREADS"] = str(eff_threads)
    env["OMP_NUM_THREADS"] = str(eff_threads)

  hw_cmd = (
    "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | tee " + str(out / "hardware.txt")
    if is_gpu
    else "lscpu | grep -E 'Model name|CPU\\(s\\):|Core\\(s\\) per socket|Thread\\(s\\) per core' | tee "
    + str(out / "hardware.txt")
  )
  _run(["bash", "-c", hw_cmd], cwd=repo, env=env, label="hardware", allow_fail=True)

  gpu_name = None
  if is_gpu and (out / "hardware.txt").is_file():
    hw_lines = (out / "hardware.txt").read_text(encoding="utf-8").strip().splitlines()
    if hw_lines:
      gpu_name = hw_lines[0].split(",")[0].strip()

  py = _setup_python(is_gpu, repo=repo, out=out, env=env)
  selected = benchmarks.strip() or ("all" if release_extras else "array,diverse,nanogpt")
  device = "cuda" if is_gpu else "cpu"
  modes = (
    [("default", "1"), ("compiled", "0")]
    if blas_mode == "both"
    else [(blas_mode, "0" if blas_mode == "compiled" else "1")]
  )

  rel = release_version
  if not rel:
    ns: dict[str, str] = {}
    exec((repo / "parakeet" / "_version.py").read_text(encoding="utf-8"), ns)
    rel = f"v{ns['__version__']}"
  rev = release_revision or "unknown"
  accelerator = (GPU or "A100") if is_gpu else (f"TPU-{TPU}" if TPU else "CPU")

  timings: dict[str, float] = {}
  for mode_name, blas_val in modes:
    mode_dir = out / f"out_{mode_name}"
    mode_dir.mkdir(parents=True, exist_ok=True)
    mode_env = dict(env, PARAKEET_BLAS=blas_val)
    parakeet_only = blas_mode == "both" and mode_name == "compiled"
    if parakeet_only:
      mode_env["PARAKEET_BENCH_ONLY_PARAKEET"] = "1"

    t0 = time.perf_counter()
    _run(
      [
        py,
        "-m",
        "benchmarks",
        "--benchmarks",
        selected,
        "--device",
        device,
        "--scale",
        scale,
        "--threads",
        str(eff_threads),
        "--min-window-s",
        str(min_window_s),
        "--clean-cache",
        "--out-dir",
        str(mode_dir),
      ],
      cwd=repo,
      env=mode_env,
      label=f"unified_benchmarks_{mode}_{mode_name}",
      allow_fail=True,
    )

    raw_path = mode_dir / f"suite_{device}.json"
    if not raw_path.is_file():
      raise RuntimeError(f"Missing suite bundle {raw_path}")
    bundle = json.loads(raw_path.read_text(encoding="utf-8"))

    if release_extras:
      if is_gpu:
        pw_path = mode_dir / "pairwise_cuda.json"
        _run(
          [py, "-m", "benchmarks.gpu_pairwise_fold", "--output", str(pw_path)],
          cwd=repo,
          env=dict(mode_env, PARAKEET_CACHE_DIR=str(mode_dir / "_cache_pairwise")),
          label=f"release_extra_pairwise_cuda_{mode_name}",
        )
        bundle["stages"]["pairwise"] = json.loads(pw_path.read_text(encoding="utf-8"))
        sc_path = mode_dir / "showcase_cuda.json"
        sc_cmd = [py, "-m", "benchmarks.gpu_showcase", "--json", str(sc_path)]
        if not parakeet_only:
          sc_cmd.insert(3, "--baselines")
        _run(
          sc_cmd,
          cwd=repo,
          env=dict(mode_env, PARAKEET_CACHE_DIR=str(mode_dir / "_cache_showcase")),
          label=f"release_extra_showcase_cuda_{mode_name}",
        )
        bundle["stages"]["guide"] = {"showcase": json.loads(sc_path.read_text(encoding="utf-8"))["rows"]}
      else:
        sr_path = mode_dir / "shape_reuse_cpu.json"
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
          env=dict(mode_env, PARAKEET_CACHE_DIR=str(mode_dir / "_cache_shape_reuse")),
          label=f"release_extra_shape_reuse_cpu_{mode_name}",
        )
        bundle["stages"]["shape_reuse"] = json.loads(sr_path.read_text(encoding="utf-8"))
        guide_path = mode_dir / "guide_cpu.json"
        guide_py = mode_dir / "_run_guide_cpu.py"
        micro_args = ["'--repeat'", "'5'"] if parakeet_only else ["'--repeat'", "'5'", "'--baselines'"]
        show_args = ["'--repeat'", "'2'"] if parakeet_only else ["'--repeat'", "'2'", "'--baselines'"]
        guide_py.write_text(
          "import json, pathlib, time, numpy as np, parakeet as par\n"
          "from benchmarks import gpu_showcase, run as bench_run\n"
          "from benchmarks.suite import matmult\n"
          f"micro = bench_run.main([{', '.join(micro_args)}])\n"
          f"show = gpu_showcase.main([{', '.join(show_args)}])\n"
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
          "      jf = par.jit(matmult, backend=bk)\n"
          "      tiling[f'{label} {bk}'] = best(lambda f=jf: f(a, b))\n"
          f"pathlib.Path({str(guide_path)!r}).write_text(json.dumps({{'microbenchmarks': micro, 'tiling': tiling, 'showcase': show}}, indent=2))\n",
          encoding="utf-8",
        )
        _run(
          [py, str(guide_py)],
          cwd=repo,
          env=dict(mode_env, PARAKEET_CACHE_DIR=str(mode_dir / "_cache_guide_cpu")),
          label=f"release_extra_guide_cpu_{mode_name}",
        )
        bundle["stages"]["guide"] = json.loads(guide_path.read_text(encoding="utf-8"))

    timings[mode_name] = round(time.perf_counter() - t0, 3)
    stamped = _stamp_release_metadata(
      bundle,
      release=rel,
      revision=rev,
      is_gpu=is_gpu,
      threads=eff_threads,
      accelerator=accelerator,
      gpu_name=gpu_name,
    )
    base_name = "suite-a100" if is_gpu else "suite-cpu32"
    suffix = "" if mode_name == "default" else f"-{mode_name}"
    dest_path = out / f"{base_name}{suffix}.json"
    dest_path.write_text(json.dumps(stamped, indent=2) + "\n", encoding="utf-8")
    print(f"Saved release bundle: {dest_path} ({dest_path.stat().st_size} bytes)", flush=True)

  (out / f"{mode}_timings.json").write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")


@app.local_entrypoint()
def main():
  repo = pathlib.Path(__file__).resolve().parents[1]
  rev = RELEASE_REVISION
  if not rev:
    try:
      rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    except Exception:  # noqa: BLE001
      rev = "unknown"
  run_suite.remote(
    mode=MODE,
    threads=THREADS,
    benchmarks=BENCHMARKS,
    scale=SCALE,
    blas_mode=BLAS_MODE,
    min_window_s=MIN_WINDOW_S,
    release_extras=RELEASE_EXTRAS,
    release_version=RELEASE_VERSION,
    release_revision=rev,
  )
