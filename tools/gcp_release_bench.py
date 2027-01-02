"""Automated Google Cloud Compute Engine release benchmark runner.

Provisions matched 32-physical-core CPU (``n2-standard-64 --threads-per-core=1``)
and NVIDIA A100 GPU (``a2-highgpu-1g``) VMs at a specific Git commit, executes
both default and ``PARAKEET_BLAS=0`` suites sequentially on the same VM in fresh
output/cache directories (optionally sharded across ``--shards N`` parallel VMs),
stamps full release provenance, estimates USD via :mod:`tools.gcp_benchmark_cost`,
and deletes all temporary VMs and disks.

Usage::

    python -m tools.gcp_release_bench --tier both --benchmarks all --shards 3 --release-extras --out-dir /tmp/gcp-v1.55.0
    python -m tools.gcp_release_bench --tier cpu --dry-run
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import runpy
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks.__main__ import _expand_requested
from tools.gcp_benchmark_cost import estimate as estimate_gcp_cost

REPO_ROOT = Path(__file__).resolve().parents[1]

# Dated Compute Engine list rates (2026-12) for cost estimates.
# Override with --vm-usd-hour-* / --disk-usd-gib-hour when using another zone or pricing tier.
DEFAULT_RATES: dict[str, dict[str, float]] = {
  "cpu": {
    "vm_usd_hour_standard": 3.10784,  # n2-standard-64 (64 vCPU, 256 GiB) us-east1
    "vm_usd_hour_spot": 1.86420,
    "vm_usd_hour_flex-start": 1.86470,
    "disk_gib": 100.0,
    "disk_usd_gib_hour": 0.10 / 730.0,  # pd-balanced ~$0.10/GiB-month
  },
  "gpu": {
    "vm_usd_hour_standard": 3.67340,  # a2-highgpu-1g (1x A100 40GB, 12 vCPU, 85 GiB) us-east1
    "vm_usd_hour_spot": 1.10202,
    "vm_usd_hour_flex-start": 2.40000,
    "disk_gib": 200.0,
    "disk_usd_gib_hour": 0.10 / 730.0,
  },
}

# Machine-specific GPU list rates (2026-12) so any GCP GPU SKU resolves automatically.
GPU_MACHINE_RATES: dict[str, dict[str, float]] = {
  "a2-highgpu-1g": {
    "vm_usd_hour_standard": 3.67340,
    "vm_usd_hour_spot": 1.10202,
    "vm_usd_hour_flex-start": 2.40000,
  },
  "a3-highgpu-1g": {
    "vm_usd_hour_standard": 11.06000,  # 1x H100 80GB HBM3, 26 vCPU, 234 GiB
    "vm_usd_hour_spot": 3.31800,
    "vm_usd_hour_flex-start": 5.73000,
  },
  "a3-megagpu-8g": {
    "vm_usd_hour_standard": 98.32000,  # 8x H100 Mega 80GB
    "vm_usd_hour_spot": 29.49600,
    "vm_usd_hour_flex-start": 51.00000,
  },
  "a3-ultragpu-8g": {
    "vm_usd_hour_standard": 110.00000,  # 8x H200 141GB HBM3e
    "vm_usd_hour_spot": 33.00000,
    "vm_usd_hour_flex-start": 57.20000,
  },
  "a4-highgpu-8g": {
    "vm_usd_hour_standard": 122.00000,  # 8x B200 180GB
    "vm_usd_hour_spot": 36.60000,
    "vm_usd_hour_flex-start": 64.44000,
  },
}


def resolve_vm_rate(tier: str, machine_type: str, provisioning: str) -> float:
  """Resolve default USD/hr list rate for ``(tier, machine_type, provisioning)``."""
  key = f"vm_usd_hour_{provisioning}"
  if tier == "gpu" and machine_type in GPU_MACHINE_RATES and key in GPU_MACHINE_RATES[machine_type]:
    return GPU_MACHINE_RATES[machine_type][key]
  return DEFAULT_RATES[tier][key]


def gpu_bundle_slug(gpu_name: str | None = None, machine_type: str | None = None) -> str:
  """Derive a clean lowercase GPU bundle slug (e.g. ``a100``, ``h100``, ``b200``)
  from detected hardware name or GCP machine type so release bundles never
  hardcode one GPU family."""
  text = (gpu_name or "").lower()
  for token in ("b200", "b100", "h200", "h100", "a100", "l40s", "l4", "t4", "rtx5090", "rtx4090"):
    if token in text:
      return token
  mt = (machine_type or "").lower()
  if mt.startswith("a4-"):
    return "b200"
  if mt.startswith("a3-ultra"):
    return "h200"
  if mt.startswith("a3-"):
    return "h100"
  if mt.startswith("a2-"):
    return "a100"
  if mt.startswith("g2-"):
    return "l4"
  return "gpu"


# Approximate single-pass wall-clock weights (minutes) for balanced shard packing.
SUITE_WEIGHTS: dict[str, dict[str, float]] = {
  "cpu": {
    "array": 3.0,
    "diverse": 3.0,
    "nanogpt": 3.0,
    "bio": 2.5,
    "cigar_walk": 1.0,
    "scientific": 2.0,
    "pandas": 1.5,
    "trees": 1.0,
    "isovar": 0.5,
    "json_parsing": 1.0,
    "_extras": 3.0,
  },
  "gpu": {
    "array": 3.0,
    "diverse": 2.0,
    "nanogpt": 4.0,
    "bio": 2.0,
    "scientific": 1.5,
    "pandas": 1.5,
    "trees": 1.0,
    "isovar": 0.5,
    "json_parsing": 1.0,
    "_extras": 1.5,
  },
}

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
  "isovar",
  "orjson",
  "threadpoolctl",
)

GPU_PACKAGES: tuple[str, ...] = (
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
  "orjson",
  "threadpoolctl",
)


def _find_gcloud() -> str:
  found = shutil.which("gcloud")
  if found:
    return found
  candidate = Path.home() / "tools" / "google-cloud-sdk" / "bin" / "gcloud"
  try:
    if candidate.is_file():
      return str(candidate)
  except OSError:
    pass
  return "gcloud"


def _package_version() -> str:
  return str(runpy.run_path(str(REPO_ROOT / "parakeet" / "_version.py"))["__version__"])


def _git_head() -> str:
  return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()


def partition_suites(benchmarks: str, shards: int, *, tier: str, release_extras: bool = False) -> list[list[str]]:
  """Split selected benchmark suites into ``shards`` load-balanced buckets.

  Shard 0 is pre-weighted with ``release_extras`` when enabled so wall-clock
  runtime stays balanced across workers.
  """
  selected = _expand_requested(benchmarks, tier=tier)
  if tier == "cpu":
    selected = [s for s in selected if s != "cuda_compilers"]
  if shards <= 1 or len(selected) <= 1:
    return [selected]
  n_shards = min(shards, len(selected))
  weights = SUITE_WEIGHTS[tier]
  bins: list[list[str]] = [[] for _ in range(n_shards)]
  loads: list[float] = [weights.get("_extras", 2.0) if (i == 0 and release_extras) else 0.0 for i in range(n_shards)]
  for suite in sorted(selected, key=lambda s: (-weights.get(s, 0.75), s)):
    idx = min(range(n_shards), key=lambda i: (loads[i], len(bins[i]), i))
    bins[idx].append(suite)
    loads[idx] += weights.get(suite, 0.75)
  # Preserve original registry order inside each shard for readable logs.
  order = {s: i for i, s in enumerate(selected)}
  return [sorted(b, key=lambda s: order[s]) for b in bins if b]


def merge_shard_bundles(bundles: list[dict[str, Any]]) -> dict[str, Any]:
  """Merge multiple stamped shard bundles from the same release/revision/tier into one."""
  if not bundles:
    raise ValueError("Cannot merge empty shard bundle list")
  first = bundles[0]
  merged_stages: dict[str, Any] = {}
  merged_failures: dict[str, Any] = {}
  merged_runs: dict[str, Any] = {}
  for idx, b in enumerate(bundles):
    for field in ("release", "revision", "mode", "scale"):
      if b.get(field) != first.get(field):
        raise ValueError(f"Shard {idx} mismatch on {field}: {b.get(field)!r} != {first.get(field)!r}")
    for stage, data in (b.get("stages") or {}).items():
      if stage in merged_stages:
        raise ValueError(f"Duplicate stage {stage!r} across shards")
      merged_stages[stage] = data
    merged_failures.update(b.get("failures") or {})
    for stage, rec in (b.get("runs") or {}).items():
      merged_runs[stage] = rec
  return {
    "release": first["release"],
    "revision": first["revision"],
    "mode": first.get("mode"),
    "scale": first.get("scale"),
    "provenance": first.get("provenance", {}),
    "stages": merged_stages,
    "failures": merged_failures,
    "runs": dict(sorted(merged_runs.items())),
  }


def resolve_min_cpu_platform(tier: str, machine_type: str, zone: str, explicit: str | None = None) -> str | None:
  """Resolve the ``--min-cpu-platform`` value for a GCP benchmark worker.

  Pins ``n2-*`` CPU workers in ``us-east1-b`` to ``"Intel Ice Lake"`` by default so
  sharded and cross-release runs never mix Cascade Lake and Ice Lake hosts. Pass an
  empty string ``""`` explicitly to disable CPU platform pinning.
  """
  if explicit is not None:
    return explicit or None
  if tier == "cpu" and machine_type.startswith("n2-") and zone == "us-east1-b":
    return "Intel Ice Lake"
  return None


def build_create_command(
  *,
  gcloud: str,
  name: str,
  tier: str,
  zone: str,
  machine_type: str,
  provisioning: str,
  disk_gib: int,
  max_run_duration: str,
  project: str | None = None,
  subnet: str | None = None,
  no_address: bool = False,
  min_cpu_platform: str | None = None,
  image_family_gpu: str = "common-cu129-ubuntu-2404-nvidia-580",
  image_project_gpu: str = "deeplearning-platform-release",
) -> list[str]:
  """Build the ``gcloud compute instances create`` command for a CPU or A100 worker."""
  cmd = [
    gcloud,
    "compute",
    "instances",
    "create",
    name,
    "--zone",
    zone,
    "--machine-type",
    machine_type,
    "--boot-disk-type",
    "pd-balanced",
    "--boot-disk-size",
    f"{disk_gib}GB",
    "--max-run-duration",
    max_run_duration,
    "--instance-termination-action",
    "DELETE",
  ]
  if project:
    cmd.extend(["--project", project])
  if subnet:
    cmd.extend(["--subnet", subnet])
  if no_address:
    cmd.append("--no-address")
  if provisioning == "spot":
    cmd.extend(["--provisioning-model", "SPOT"])
  elif provisioning == "flex-start":
    cmd.extend(["--provisioning-model", "FLEX_START", "--reservation-affinity", "none"])
  if tier == "cpu":
    cmd.extend(
      [
        "--threads-per-core",
        "1",
        "--image-family",
        "ubuntu-2404-lts-amd64",
        "--image-project",
        "ubuntu-os-cloud",
      ]
    )
    if min_cpu_platform:
      cmd.extend(["--min-cpu-platform", min_cpu_platform])
  else:
    cmd.extend(
      [
        "--maintenance-policy",
        "TERMINATE",
        "--image-family",
        image_family_gpu,
        "--image-project",
        image_project_gpu,
        "--metadata",
        "install-nvidia-driver=True",
      ]
    )
  return cmd


def stamp_release_bundle(
  bundle: dict[str, Any],
  *,
  release: str,
  revision: str,
  machine_type: str,
  zone: str,
  provisioning: str,
  gpu_name: str | None = None,
  physical_cores: int | None = None,
) -> dict[str, Any]:
  """Stamp full release, revision, and GCP provenance metadata on a collected bundle."""
  prov = dict(bundle.get("provenance") or {})
  prov["git_sha"] = revision[:12]
  prov["gcp"] = {
    "machine_type": machine_type,
    "zone": zone,
    "provisioning_model": provisioning,
  }
  if physical_cores is not None:
    prov["physical_cores"] = physical_cores
  detected_gpu = gpu_name
  if detected_gpu is None:
    for sv in (bundle.get("stages") or {}).values():
      if isinstance(sv, dict) and isinstance(sv.get("gpu"), str):
        detected_gpu = sv["gpu"]
        break
  runs: dict[str, dict[str, Any]] = {}
  for stage in sorted(bundle.get("stages") or {}):
    entry: dict[str, Any] = {"revision": revision, "provenance": prov}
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


def build_remote_script(
  *,
  tier: str,
  benchmarks: str,
  scale: str,
  threads: int,
  blas_mode: str,
  release_extras: bool,
  min_window_s: float,
  revision: str,
  release: str,
  machine_type: str,
  zone: str,
  provisioning: str,
  verify_pytest: bool = False,
) -> str:
  """Generate the remote worker setup + benchmark execution shell script."""
  device = "cuda" if tier == "gpu" else "cpu"
  pkgs = " ".join(f"'{p}'" for p in (GPU_PACKAGES if tier == "gpu" else CPU_PACKAGES))
  modes = (
    [("default", "1"), ("compiled", "0")]
    if blas_mode == "both"
    else [(blas_mode, "0" if blas_mode == "compiled" else "1")]
  )
  extra_cudf = (
    'uv pip install --python "$VENV/bin/python" --extra-index-url=https://pypi.nvidia.com cudf-cu13 || true'
    if tier == "gpu"
    else "true"
  )
  verify_block = (
    """
uv pip install --python "$PY" pytest ml_dtypes
T0=$(date +%s.%N)
unset PARAKEET_CUDA_SIMULATE
"$PY" -c 'import cupy as cp, parakeet as par; assert cp.cuda.runtime.getDeviceCount() > 0 and par.available_backends().get("cuda") == "ok"'
"$PY" -m pytest -q -rs --tb=short tests/test_cuda_hardware_agnostic.py \
  tests/test_kernel_semantics_invariants.py::test_lexical_bindings_ptx_match_host_cpp \
  tests/test_packed_and_nd_ufunc_at.py::test_ufunc_at_converts_after_each_update \
  tests/test_packed_and_nd_ufunc_at.py::test_packed_runtime_steps
T1=$(date +%s.%N)
"$PY" -c "import json, pathlib; p = pathlib.Path('$WORK/timings.json'); d = json.loads(p.read_text()) if p.exists() else {}; d['verify_pytest'] = round(float('$T1') - float('$T0'), 3); p.write_text(json.dumps(d, indent=2))"
"""
    if (verify_pytest and tier == "gpu")
    else ""
  )
  preflight = (
    '"$PY" -c "import torch, jax, cupy, cudf, faiss, pykeops; '
    "print('PREFLIGHT:', 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), "
    "'jax', jax.__version__, [d.platform for d in jax.devices()], "
    "'cupy', cupy.__version__, 'cudf', cudf.__version__)\""
    if tier == "gpu"
    else '"$PY" -c "import torch, jax, numba, polars, duckdb, pyarrow, pykeops, faiss, isovar, orjson; '
    "print('PREFLIGHT:', 'torch', torch.__version__, 'jax', jax.__version__, "
    "'numba', numba.__version__, 'polars', polars.__version__, 'isovar', isovar.__version__)\""
  )
  verify_hw = (
    'nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | tee "$WORK/hardware.txt"\n'
    'export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"\n'
    'export LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"\n'
    "export PARAKEET_CUDA_SIMULATE=0"
    if tier == "gpu"
    else "lscpu | grep -E 'Model name|CPU\\(s\\):|Core\\(s\\) per socket|Thread\\(s\\) per core' | tee \"$WORK/hardware.txt\""
  )

  run_blocks: list[str] = []
  for mode_name, blas_val in modes:
    mode_dir = f'"$WORK/out_{mode_name}"'
    # Both modes are publication inputs. Each must pass the same external
    # comparator checks in an independent process with a clean cache.
    extras_block = ""
    if release_extras:
      if tier == "gpu":
        extras_block = f"""
  PARAKEET_BLAS={blas_val} PARAKEET_CACHE_DIR={mode_dir}/_cache_pairwise "$PY" -m benchmarks.gpu_pairwise_fold --output {mode_dir}/pairwise_cuda.json
  PARAKEET_BLAS={blas_val} PARAKEET_CACHE_DIR={mode_dir}/_cache_showcase "$PY" -m benchmarks.gpu_showcase --baselines --json {mode_dir}/showcase_cuda.json
"""
      else:
        extras_block = f"""
  PARAKEET_BLAS={blas_val} PARAKEET_NUM_THREADS={threads} OMP_NUM_THREADS={threads} PARAKEET_CACHE_DIR={mode_dir}/_cache_shape_reuse \\
    "$PY" -m benchmarks.release_comparison cpu {mode_dir}/shape_reuse_cpu.json --scale release --threads {threads} --all-tasks
  PARAKEET_BLAS={blas_val} PARAKEET_NUM_THREADS={threads} OMP_NUM_THREADS={threads} PARAKEET_CACHE_DIR={mode_dir}/_cache_guide \\
    "$PY" -c '
import json, pathlib, sys, time, numpy as np, parakeet as par
from benchmarks import gpu_showcase, run as bench_run
from benchmarks.suite import matmult
micro = bench_run.main(["--repeat", "5", "--baselines"])
show = gpu_showcase.main(["--repeat", "2", "--baselines"])
rng = np.random.default_rng(0)
a = rng.standard_normal((1024, 1024))
b = rng.standard_normal((1024, 1024))
def best(fn, n=5):
  fn()
  t = float("inf")
  for _ in range(n):
    t0 = time.perf_counter(); fn(); t = min(t, time.perf_counter() - t0)
  return t * 1e3
tiling = {{"NumPy BLAS": best(lambda: a @ b)}}
for tiled, label in ((False, "untiled"), (True, "tiled")):
  for bk in ("c", "multicore"):
    with par.options(tiling=tiled, blas=False):
      jf = par.jit(matmult, backend=bk)
      tiling[f"{{label}} {{bk}}"] = best(lambda f=jf: f(a, b))
pathlib.Path(sys.argv[1]).write_text(json.dumps({{"microbenchmarks": micro, "tiling": tiling, "showcase": show}}, indent=2))
' {mode_dir}/guide_cpu.json
"""
    run_blocks.append(
      f"""
mkdir -p {mode_dir}
T0=$(date +%s.%N)
PARAKEET_BLAS={blas_val} "$PY" -m benchmarks \\
  --benchmarks "{benchmarks}" \\
  --device {device} \\
  --scale {scale} \\
  --threads {threads} \\
  --min-window-s {min_window_s} \\
  --clean-cache \\
  --out-dir {mode_dir} || true
{extras_block}
T1=$(date +%s.%N)
"$PY" -c "import json, pathlib; p = pathlib.Path('$WORK/timings.json'); d = json.loads(p.read_text()) if p.exists() else {{}}; d['{mode_name}'] = round(float('$T1') - float('$T0'), 3); p.write_text(json.dumps(d, indent=2))"
"""
    )

  return f"""#!/usr/bin/env bash
set -euo pipefail
WORK="$HOME/parakeet-bench"
REPO="$WORK/repo"
VENV="$WORK/venv"
mkdir -p "$REPO"
tar -xzf "$WORK/parakeet-src.tar.gz" -C "$REPO"
cd "$REPO"

{verify_hw}

if ! getent hosts pypi.org >/dev/null 2>&1; then
  sudo rm -f /etc/resolv.conf
  printf 'nameserver 8.8.8.8\nnameserver 1.1.1.1\n' | sudo tee /etc/resolv.conf >/dev/null
fi

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

sudo systemctl stop unattended-upgrades apt-daily.timer apt-daily-upgrade.timer apt-daily.service apt-daily-upgrade.service 2>/dev/null || true
sudo systemctl mask unattended-upgrades apt-daily.timer apt-daily-upgrade.timer 2>/dev/null || true
if [ "{tier}" = "gpu" ]; then
  sudo apt-mark hold 'nvidia-*' 'libnvidia-*' 'cuda-*' >/dev/null 2>&1 || true
fi
_parakeet_on_exit() {{
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "=== REMOTE EXIT DIAGNOSTICS (rc=$rc) ==="
    df -h || true
    free -h || true
    if [ "{tier}" = "gpu" ]; then
      nvidia-smi || true
      sudo dmesg 2>/dev/null | grep -iE 'nvrm|xid|nvidia|oom|killed process' | tail -n 30 || true
    fi
  fi
}}
trap _parakeet_on_exit EXIT

sudo apt-get update -qq && sudo apt-get install -y -qq gcc g++ zlib1g-dev libgomp1 python3-dev

uv venv --python 3.12 "$VENV"
PY="$VENV/bin/python"
uv pip install --python "$PY" {pkgs}
{extra_cudf}
{preflight}

export PYTHONPATH="$REPO"
{verify_block}{"".join(run_blocks)}

"$PY" - "$WORK" "{machine_type}" <<'PARAKEET_STAMP_PY'
import json, pathlib, sys
from tools.gcp_release_bench import gpu_bundle_slug, stamp_release_bundle
work = pathlib.Path(sys.argv[1])
machine_type = sys.argv[2]
gpu_name = None
if "{tier}" == "gpu":
  hw_path = work / "hardware.txt"
  hw = hw_path.read_text().strip().splitlines() if hw_path.exists() else []
  gpu_name = hw[0].split(",")[0].strip() if hw else None
for mode_name in {json.dumps([m for m, _ in modes])}:
  mdir = work / f"out_{{mode_name}}"
  bpath = mdir / "suite_{device}.json"
  if not bpath.exists():
    continue
  bundle = json.loads(bpath.read_text())
  if "{tier}" == "gpu":
    pw = mdir / "pairwise_cuda.json"
    sc = mdir / "showcase_cuda.json"
    if pw.exists():
      bundle["stages"]["pairwise"] = json.loads(pw.read_text())
    if sc.exists():
      bundle["stages"]["guide"] = {{"showcase": json.loads(sc.read_text())["rows"]}}
  else:
    sr = mdir / "shape_reuse_cpu.json"
    gd = mdir / "guide_cpu.json"
    if sr.exists():
      bundle["stages"]["shape_reuse"] = json.loads(sr.read_text())
    if gd.exists():
      bundle["stages"]["guide"] = json.loads(gd.read_text())
  stamped = stamp_release_bundle(
    bundle,
    release="{release}",
    revision="{revision}",
    machine_type=machine_type,
    zone="{zone}",
    provisioning="{provisioning}",
    gpu_name=gpu_name,
    physical_cores={threads if tier == "cpu" else None!r},
  )
  out_name = f"suite-{{gpu_bundle_slug(gpu_name, machine_type)}}" if "{tier}" == "gpu" else "suite-cpu32"
  suffix = "" if mode_name == "default" else f"-{{mode_name}}"
  (work / f"{{out_name}}{{suffix}}.json").write_text(json.dumps(stamped, indent=2) + "\\n")
PARAKEET_STAMP_PY
"""


def _verify_cleanup(gcloud: str, prefix: str, project: str | None) -> None:
  base = [gcloud, "compute"]
  proj_args = ["--project", project] if project else []
  inst = subprocess.check_output(
    [*base, "instances", "list", *proj_args, f"--filter=name~^{prefix}", "--format=value(name,zone)"], text=True
  ).strip()
  disks = subprocess.check_output(
    [*base, "disks", "list", *proj_args, f"--filter=name~^{prefix}", "--format=value(name,zone)"], text=True
  ).strip()
  if inst or disks:
    raise RuntimeError(f"Leftover GCP resources detected! instances={inst!r} disks={disks!r}")


def run_tier(
  *,
  gcloud: str,
  tier: str,
  zone: str,
  machine_type: str,
  provisioning: str,
  disk_gib: int,
  max_run_duration: str,
  benchmarks: str,
  scale: str,
  threads: int,
  blas_mode: str,
  release_extras: bool,
  min_window_s: float,
  out_dir: Path,
  project: str | None,
  vm_usd_hour: float | None,
  disk_usd_gib_hour: float | None,
  dry_run: bool,
  keep_vm: bool,
  subnet: str | None = None,
  no_address: bool = False,
  tunnel_through_iap: bool = False,
  vm_name_override: str | None = None,
  min_cpu_platform: str | None = None,
  image_family_gpu: str = "common-cu129-ubuntu-2404-nvidia-580",
  image_project_gpu: str = "deeplearning-platform-release",
  verify_pytest: bool = False,
) -> dict[str, Any]:
  """Create one GCP worker, run benchmarks, download bundles, delete VM, and return cost summary."""
  stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
  vm_name = vm_name_override or f"parakeet-bench-{tier}-{stamp}"
  revision = _git_head()
  release = f"v{_package_version()}"
  rates = DEFAULT_RATES[tier]
  eff_vm_rate = vm_usd_hour if vm_usd_hour is not None else resolve_vm_rate(tier, machine_type, provisioning)
  eff_disk_rate = disk_usd_gib_hour if disk_usd_gib_hour is not None else rates["disk_usd_gib_hour"]
  use_iap = tunnel_through_iap or no_address
  candidate_zones = [z.strip() for z in zone.split(",") if z.strip()] or [zone]
  active_zone = candidate_zones[0]
  eff_cpu_platform = resolve_min_cpu_platform(tier, machine_type, active_zone, min_cpu_platform)

  def _make_create_cmd(z: str) -> list[str]:
    return build_create_command(
      gcloud=gcloud,
      name=vm_name,
      tier=tier,
      zone=z,
      machine_type=machine_type,
      provisioning=provisioning,
      disk_gib=disk_gib,
      max_run_duration=max_run_duration,
      project=project,
      subnet=subnet,
      no_address=no_address,
      min_cpu_platform=resolve_min_cpu_platform(tier, machine_type, z, min_cpu_platform),
      image_family_gpu=image_family_gpu,
      image_project_gpu=image_project_gpu,
    )

  create_cmd = _make_create_cmd(active_zone)
  remote_script = build_remote_script(
    tier=tier,
    benchmarks=benchmarks,
    scale=scale,
    threads=threads,
    blas_mode=blas_mode,
    release_extras=release_extras,
    min_window_s=min_window_s,
    revision=revision,
    release=release,
    machine_type=machine_type,
    zone=active_zone,
    provisioning=provisioning,
    verify_pytest=verify_pytest,
  )

  if dry_run:
    return {
      "tier": tier,
      "vm_name": vm_name,
      "benchmarks": benchmarks,
      "release_extras": release_extras,
      "revision": revision,
      "release": release,
      "create_command": create_cmd,
      "vm_usd_hour": eff_vm_rate,
      "disk_gib": disk_gib,
      "disk_usd_gib_hour": eff_disk_rate,
      "script_preview_lines": len(remote_script.splitlines()),
    }

  out_dir.mkdir(parents=True, exist_ok=True)
  proj_args = ["--project", project] if project else []
  iap_args = ["--tunnel-through-iap"] if use_iap else []
  tarball = out_dir / f".src-{vm_name}.tar.gz"
  script_path = out_dir / f".run-{vm_name}.sh"
  subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(tarball), "HEAD"], cwd=REPO_ROOT, check=True)
  script_path.write_text(remote_script, encoding="utf-8")

  t_vm_start = time.perf_counter()
  t_utc_start = datetime.now(UTC)
  created_utc = t_utc_start.strftime("%Y-%m-%dT%H:%M:%SZ")
  timings: dict[str, float] = {}
  created = False
  try:
    last_create_err: subprocess.CalledProcessError | None = None
    for z in candidate_zones:
      active_zone = z
      t_vm_start = time.perf_counter()
      t_utc_start = datetime.now(UTC)
      created_utc = t_utc_start.strftime("%Y-%m-%dT%H:%M:%SZ")
      try:
        subprocess.run(_make_create_cmd(z), check=True)
        created = True
        break
      except subprocess.CalledProcessError as exc:
        last_create_err = exc
        if len(candidate_zones) > 1:
          print(f"[gcp_release_bench] Zone {z} unavailable for {machine_type}; trying next zone...", flush=True)
    if not created:
      assert last_create_err is not None
      raise last_create_err
    zone = active_zone
    eff_cpu_platform = resolve_min_cpu_platform(tier, machine_type, zone, min_cpu_platform)
    if active_zone != candidate_zones[0]:
      script_path.write_text(
        build_remote_script(
          tier=tier,
          benchmarks=benchmarks,
          scale=scale,
          threads=threads,
          blas_mode=blas_mode,
          release_extras=release_extras,
          min_window_s=min_window_s,
          revision=revision,
          release=release,
          machine_type=machine_type,
          zone=zone,
          provisioning=provisioning,
          verify_pytest=verify_pytest,
        ),
        encoding="utf-8",
      )
    # Wait for SSH readiness
    for _ in range(36):
      probe = subprocess.run(
        [
          gcloud,
          "compute",
          "ssh",
          vm_name,
          "--zone",
          zone,
          *proj_args,
          *iap_args,
          "--command",
          "mkdir -p ~/parakeet-bench",
        ],
        capture_output=True,
        text=True,
      )
      if probe.returncode == 0:
        break
      time.sleep(10)
    else:
      raise RuntimeError(f"SSH did not become ready on {vm_name} in {zone}")

    subprocess.run(
      [
        gcloud,
        "compute",
        "scp",
        "--zone",
        zone,
        *proj_args,
        *iap_args,
        str(tarball),
        f"{vm_name}:~/parakeet-bench/parakeet-src.tar.gz",
      ],
      check=True,
    )
    subprocess.run(
      [
        gcloud,
        "compute",
        "scp",
        "--zone",
        zone,
        *proj_args,
        *iap_args,
        str(script_path),
        f"{vm_name}:~/parakeet-bench/run.sh",
      ],
      check=True,
    )
    ssh_keepalive = [
      "--ssh-flag=-oServerAliveInterval=30",
      "--ssh-flag=-oServerAliveCountMax=10",
      "--ssh-flag=-oTCPKeepAlive=yes",
    ]
    # Run detached on the VM so a transient IAP/Wi-Fi blip never kills a 20+ min benchmark.
    # Spawn via python3 Popen(close_fds=True, start_new_session=True) so ssh never blocks waiting
    # on an inherited descriptor from the remote background shell.
    launch_cmd = (
      "rm -f ~/parakeet-bench/run.rc ~/parakeet-bench/run.log && "
      "python3 -c 'import os, subprocess; "
      'p = os.path.expanduser("~/parakeet-bench"); '
      'cmd = "bash " + p + "/run.sh > " + p + "/run.log 2>&1; echo $? > " + p + "/run.rc"; '
      'subprocess.Popen(["bash", "-c", cmd], '
      "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
      "close_fds=True, start_new_session=True)'"
    )
    for launch_try in range(1, 5):
      lproc = subprocess.run(
        [
          gcloud,
          "compute",
          "ssh",
          vm_name,
          "--zone",
          zone,
          *proj_args,
          *iap_args,
          *ssh_keepalive,
          "--command",
          launch_cmd,
        ],
        check=False,
      )
      if lproc.returncode == 0:
        break
      if lproc.returncode == 255 and launch_try < 4:
        print(f"Transient SSH launch error (try {launch_try}/4); retrying...", file=sys.stderr, flush=True)
        time.sleep(5)
        continue
      raise subprocess.CalledProcessError(lproc.returncode, lproc.args)
    wait_cmd = (
      "n=0; while [ ! -f ~/parakeet-bench/run.rc ]; do "
      "sleep 5; n=$((n+1)); "
      "if [ $((n % 6)) -eq 0 ]; then tail -n 1 ~/parakeet-bench/run.log 2>/dev/null || true; fi; "
      "done; "
      "tail -n 80 ~/parakeet-bench/run.log; "
      "exit $(cat ~/parakeet-bench/run.rc)"
    )
    run_exc: subprocess.CalledProcessError | None = None
    for attempt in range(1, 21):
      proc = subprocess.run(
        [
          gcloud,
          "compute",
          "ssh",
          vm_name,
          "--zone",
          zone,
          *proj_args,
          *iap_args,
          *ssh_keepalive,
          "--command",
          wait_cmd,
        ],
        check=False,
      )
      if proc.returncode == 0:
        break
      if proc.returncode == 255 and attempt < 20:
        print(
          f"[gcp_release_bench] SSH tunnel disconnected on {vm_name} (attempt {attempt}/20); reconnecting...",
          flush=True,
        )
        time.sleep(10)
        continue
      run_exc = subprocess.CalledProcessError(proc.returncode, proc.args)
      break
    for fname in ("run.log", "timings.json", "hardware.txt"):
      subprocess.run(
        [
          gcloud,
          "compute",
          "scp",
          "--zone",
          zone,
          *proj_args,
          *iap_args,
          f"{vm_name}:~/parakeet-bench/{fname}",
          str(out_dir / f"{tier}_{fname}"),
        ],
        check=False,
      )
    if run_exc is not None:
      raise run_exc
    hw_path = out_dir / f"{tier}_hardware.txt"
    hw_text = hw_path.read_text(encoding="utf-8").strip() if hw_path.is_file() else ""
    detected_gpu = hw_text.splitlines()[0].split(",")[0].strip() if (tier == "gpu" and hw_text) else None
    base_name = f"suite-{gpu_bundle_slug(detected_gpu, machine_type)}" if tier == "gpu" else "suite-cpu32"
    for suffix in ("", "-compiled"):
      remote_file = f"{base_name}{suffix}.json"
      subprocess.run(
        [
          gcloud,
          "compute",
          "scp",
          "--zone",
          zone,
          *proj_args,
          *iap_args,
          f"{vm_name}:~/parakeet-bench/{remote_file}",
          str(out_dir / remote_file),
        ],
        check=False,
      )
    t_path = out_dir / f"{tier}_timings.json"
    if t_path.is_file():
      timings = json.loads(t_path.read_text(encoding="utf-8"))
  finally:
    if created and not keep_vm:
      subprocess.run(
        [gcloud, "compute", "instances", "delete", vm_name, "--zone", zone, *proj_args, "--quiet"],
        check=False,
      )
    t_utc_end = datetime.now(UTC)
    deleted_utc = t_utc_end.strftime("%Y-%m-%dT%H:%M:%SZ")
    vm_seconds = round(max(time.perf_counter() - t_vm_start, (t_utc_end - t_utc_start).total_seconds()), 2)
    tarball.unlink(missing_ok=True)
    script_path.unlink(missing_ok=True)
    if created and not keep_vm:
      _verify_cleanup(gcloud, vm_name, project)

  if not timings:
    timings = {"run": max(1.0, vm_seconds)}
  cost = estimate_gcp_cost(
    timings,
    vm_seconds=vm_seconds,
    vm_usd_hour=eff_vm_rate,
    disk_seconds=vm_seconds,
    disk_gib=float(disk_gib),
    disk_usd_gib_hour=eff_disk_rate,
  )
  cost.update(
    tier=tier,
    vm_name=vm_name,
    benchmarks=benchmarks,
    release_extras=release_extras,
    machine_type=machine_type,
    zone=zone,
    provisioning_model=provisioning,
    min_cpu_platform=eff_cpu_platform,
    created_utc=created_utc,
    deleted_utc=deleted_utc,
    revision=revision,
    release=release,
    pricing_type="estimated",
  )
  (out_dir / f"gcp_cost_{tier}.json").write_text(json.dumps(cost, indent=2) + "\n", encoding="utf-8")
  return cost


def run_tier_sharded(*, shards: int, out_dir: Path, **kwargs: Any) -> dict[str, Any]:
  """Run a tier across ``shards`` parallel GCP VMs, merge bundles, and aggregate USD costs."""
  tier = kwargs["tier"]
  buckets = partition_suites(kwargs["benchmarks"], shards, tier=tier, release_extras=bool(kwargs.get("release_extras")))
  if len(buckets) <= 1:
    return run_tier(out_dir=out_dir, **kwargs)

  stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
  prefix = f"parakeet-bench-{tier}-{stamp}"
  dry_run = bool(kwargs.get("dry_run"))

  def _run_one(idx: int, suites: list[str]) -> dict[str, Any]:
    shard_kwargs = dict(kwargs)
    shard_kwargs["benchmarks"] = ",".join(suites)
    shard_kwargs["release_extras"] = bool(kwargs.get("release_extras")) and idx == 0
    shard_kwargs["vm_name_override"] = f"{prefix}-s{idx}"
    return run_tier(out_dir=out_dir / f"{tier}_shard_{idx}", **shard_kwargs)

  if dry_run:
    shard_plans = [_run_one(i, b) for i, b in enumerate(buckets)]
    return {"tier": tier, "shards": shard_plans}

  out_dir.mkdir(parents=True, exist_ok=True)
  shard_costs: list[dict[str, Any]] = []
  with concurrent.futures.ThreadPoolExecutor(max_workers=len(buckets)) as pool:
    futs = [pool.submit(_run_one, i, b) for i, b in enumerate(buckets)]
    for fut in futs:
      shard_costs.append(fut.result())

  if not kwargs.get("keep_vm"):
    _verify_cleanup(kwargs["gcloud"], prefix, kwargs.get("project"))

  detected_gpu = None
  if tier == "gpu":
    hw0 = out_dir / f"{tier}_shard_0" / "gpu_hardware.txt"
    if hw0.is_file():
      hw_lines = hw0.read_text(encoding="utf-8").strip().splitlines()
      if hw_lines:
        detected_gpu = hw_lines[0].split(",")[0].strip()
  base_name = f"suite-{gpu_bundle_slug(detected_gpu, kwargs.get('machine_type'))}" if tier == "gpu" else "suite-cpu32"
  for suffix in ("", "-compiled"):
    fname = f"{base_name}{suffix}.json"
    shard_bundles = []
    for idx in range(len(buckets)):
      p = out_dir / f"{tier}_shard_{idx}" / fname
      if p.is_file():
        shard_bundles.append(json.loads(p.read_text(encoding="utf-8")))
    if shard_bundles:
      merged = merge_shard_bundles(shard_bundles)
      (out_dir / fname).write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")

  runs_agg: dict[str, dict[str, float]] = {}
  for sc in shard_costs:
    for rname, rinfo in (sc.get("runs") or {}).items():
      acc = runs_agg.setdefault(rname, {"seconds_sum": 0.0, "active_vm_usd": 0.0, "estimated_usd": 0.0})
      acc["seconds_sum"] = round(acc["seconds_sum"] + float(rinfo.get("seconds", 0.0)), 3)
      acc["active_vm_usd"] = round(acc["active_vm_usd"] + float(rinfo.get("active_vm_usd", 0.0)), 4)
      acc["estimated_usd"] = round(acc["estimated_usd"] + float(rinfo.get("estimated_usd", 0.0)), 4)

  summary = {
    "tier": tier,
    "shard_count": len(shard_costs),
    "machine_type": kwargs["machine_type"],
    "zone": kwargs["zone"],
    "provisioning_model": kwargs["provisioning"],
    "min_cpu_platform": resolve_min_cpu_platform(
      tier, kwargs["machine_type"], kwargs["zone"], kwargs.get("min_cpu_platform")
    ),
    "revision": shard_costs[0]["revision"],
    "release": shard_costs[0]["release"],
    "pricing_type": "estimated",
    "compute_usd": round(sum(float(s["compute_usd"]) for s in shard_costs), 4),
    "disk_usd": round(sum(float(s["disk_usd"]) for s in shard_costs), 4),
    "estimated_total_usd": round(sum(float(s["estimated_total_usd"]) for s in shard_costs), 4),
    "runs": runs_agg,
    "shards": shard_costs,
  }
  (out_dir / f"gcp_cost_{tier}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
  return summary


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--tier", choices=("cpu", "gpu", "both"), default="both")
  ap.add_argument("--benchmarks", default="all")
  ap.add_argument("--shards", type=int, default=1, help="Parallel VMs per tier (1..4) for faster wall-clock completion")
  ap.add_argument("--scale", choices=("default", "suite"), default="suite")
  ap.add_argument("--blas-mode", choices=("default", "compiled", "both"), default="both")
  ap.add_argument("--release-extras", action="store_true")
  ap.add_argument("--min-window-s", type=float, default=0.05)
  ap.add_argument("--threads", type=int, default=32)
  ap.add_argument("--project", default=os.environ.get("CLOUDSDK_CORE_PROJECT"))
  ap.add_argument("--subnet", default=None, help="Optional VPC subnet name (when project has no default network)")
  ap.add_argument("--no-address", action="store_true", help="Provision without external IP and tunnel SSH/SCP via IAP")
  ap.add_argument("--tunnel-through-iap", action="store_true", help="Use --tunnel-through-iap for SSH and SCP")
  ap.add_argument("--zone-cpu", default="us-east1-b")
  ap.add_argument("--zone-gpu", default="us-east1-b")
  ap.add_argument("--machine-cpu", default="n2-standard-64")
  ap.add_argument("--machine-gpu", default="a2-highgpu-1g")
  ap.add_argument(
    "--min-cpu-platform",
    default=None,
    help='Minimum GCP CPU platform for CPU tier (defaults to "Intel Ice Lake" on n2-* in us-east1-b; pass "" to disable)',
  )
  ap.add_argument("--image-family-gpu", default="common-cu129-ubuntu-2404-nvidia-580")
  ap.add_argument("--image-project-gpu", default="deeplearning-platform-release")
  ap.add_argument("--provisioning", choices=("standard", "spot", "flex-start"), default="standard")
  ap.add_argument("--max-run-duration", default="4h")
  ap.add_argument("--vm-usd-hour-cpu", type=float, default=None)
  ap.add_argument("--vm-usd-hour-gpu", type=float, default=None)
  ap.add_argument("--disk-usd-gib-hour", type=float, default=None)
  ap.add_argument("--out-dir", type=Path, default=Path("/tmp/parakeet-gcp-release"))
  ap.add_argument("--dry-run", action="store_true")
  ap.add_argument("--keep-vm", action="store_true", help="Do not delete VM on exit (debugging only)")
  ap.add_argument(
    "--verify-pytest",
    action="store_true",
    help="Run tests/test_cuda_hardware_agnostic.py on the provisioned GPU before benchmarking",
  )
  args = ap.parse_args(argv)

  gcloud = _find_gcloud()
  caffeinate_proc = None
  if not args.dry_run and sys.platform == "darwin" and shutil.which("caffeinate"):
    try:
      caffeinate_proc = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    except OSError:
      caffeinate_proc = None
  tiers = ("cpu", "gpu") if args.tier == "both" else (args.tier,)
  results = {}
  try:
    for tier in tiers:
      results[tier] = run_tier_sharded(
        shards=max(1, args.shards),
        gcloud=gcloud,
        tier=tier,
        zone=args.zone_cpu if tier == "cpu" else args.zone_gpu,
        machine_type=args.machine_cpu if tier == "cpu" else args.machine_gpu,
        provisioning=args.provisioning,
        disk_gib=int(DEFAULT_RATES[tier]["disk_gib"]),
        max_run_duration=args.max_run_duration,
        benchmarks=args.benchmarks,
        scale=args.scale,
        threads=args.threads if tier == "cpu" else 8,
        blas_mode=args.blas_mode,
        release_extras=args.release_extras,
        min_window_s=args.min_window_s,
        out_dir=args.out_dir,
        project=args.project,
        subnet=args.subnet,
        no_address=args.no_address,
        tunnel_through_iap=args.tunnel_through_iap,
        vm_usd_hour=args.vm_usd_hour_cpu if tier == "cpu" else args.vm_usd_hour_gpu,
        disk_usd_gib_hour=args.disk_usd_gib_hour,
        dry_run=args.dry_run,
        keep_vm=args.keep_vm,
        min_cpu_platform=args.min_cpu_platform if tier == "cpu" else None,
        image_family_gpu=args.image_family_gpu,
        image_project_gpu=args.image_project_gpu,
        verify_pytest=args.verify_pytest,
      )
  finally:
    if caffeinate_proc is not None and caffeinate_proc.poll() is None:
      caffeinate_proc.terminate()
  print(json.dumps(results, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
