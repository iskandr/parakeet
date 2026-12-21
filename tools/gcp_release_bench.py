"""Automated Google Cloud Compute Engine release benchmark runner.

Provisions matched 32-physical-core CPU (``n2-standard-64 --threads-per-core=1``)
and NVIDIA A100 GPU (``a2-highgpu-1g``) VMs at a specific Git commit, executes
both default and ``PARAKEET_BLAS=0`` suites sequentially on the same VM in fresh
output/cache directories, stamps full release provenance, estimates USD via
:mod:`tools.gcp_benchmark_cost`, and deletes all temporary VMs and disks.

Usage::

    python -m tools.gcp_release_bench --tier both --benchmarks all --release-extras --out-dir /tmp/gcp-v1.55.0
    python -m tools.gcp_release_bench --tier cpu --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tools.gcp_benchmark_cost import estimate as estimate_gcp_cost

REPO_ROOT = Path(__file__).resolve().parents[1]

# Dated Compute Engine us-east1 list rates (2026-12) for cost estimates.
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

GPU_PACKAGES: tuple[str, ...] = (
  "numpy>=2.2",
  "cupy-cuda12x",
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
  "torch",
  "jax[cuda12]",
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
    'uv pip install --python "$VENV/bin/python" --extra-index-url=https://pypi.nvidia.com cudf-cu12 || true'
    if tier == "gpu"
    else "true"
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
def mm(x, y):
  return x @ y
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
      jf = par.jit(mm, backend=bk)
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

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if ! command -v gcc >/dev/null 2>&1; then
  sudo apt-get update -qq && sudo apt-get install -y -qq gcc g++ zlib1g-dev libgomp1
fi

uv venv --python 3.12 "$VENV"
PY="$VENV/bin/python"
uv pip install --python "$PY" {pkgs}
{extra_cudf}

export PYTHONPATH="$REPO"
{"".join(run_blocks)}

"$PY" -c '
import json, pathlib, sys
from tools.gcp_release_bench import stamp_release_bundle
work = pathlib.Path(sys.argv[1])
gpu_name = None
if "{tier}" == "gpu":
  hw = (work / "hardware.txt").read_text().strip().splitlines()
  gpu_name = hw[0].split(",")[0].strip() if hw else "NVIDIA A100"
for mode_name in {[m for m, _ in modes]!r}:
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
    machine_type="{machine_type}",
    zone="{zone}",
    provisioning="{provisioning}",
    gpu_name=gpu_name,
    physical_cores={threads if tier == "cpu" else None!r},
  )
  out_name = "suite-a100" if "{tier}" == "gpu" else "suite-cpu32"
  suffix = "" if mode_name == "default" else f"-{{mode_name}}"
  (work / f"{{out_name}}{{suffix}}.json").write_text(json.dumps(stamped, indent=2) + "\\n")
' "$WORK"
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
  image_family_gpu: str = "common-cu129-ubuntu-2404-nvidia-580",
  image_project_gpu: str = "deeplearning-platform-release",
) -> dict[str, Any]:
  """Create one GCP worker, run benchmarks, download bundles, delete VM, and return cost summary."""
  stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
  vm_name = f"parakeet-bench-{tier}-{stamp}"
  revision = _git_head()
  release = f"v{_package_version()}"
  rates = DEFAULT_RATES[tier]
  eff_vm_rate = vm_usd_hour if vm_usd_hour is not None else rates[f"vm_usd_hour_{provisioning}"]
  eff_disk_rate = disk_usd_gib_hour if disk_usd_gib_hour is not None else rates["disk_usd_gib_hour"]

  create_cmd = build_create_command(
    gcloud=gcloud,
    name=vm_name,
    tier=tier,
    zone=zone,
    machine_type=machine_type,
    provisioning=provisioning,
    disk_gib=disk_gib,
    max_run_duration=max_run_duration,
    project=project,
    image_family_gpu=image_family_gpu,
    image_project_gpu=image_project_gpu,
  )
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
    zone=zone,
    provisioning=provisioning,
  )

  if dry_run:
    return {
      "tier": tier,
      "vm_name": vm_name,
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
  tarball = out_dir / f".src-{tier}.tar.gz"
  script_path = out_dir / f".run-{tier}.sh"
  subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(tarball), "HEAD"], cwd=REPO_ROOT, check=True)
  script_path.write_text(remote_script, encoding="utf-8")

  t_vm_start = time.perf_counter()
  timings: dict[str, float] = {}
  try:
    subprocess.run(create_cmd, check=True)
    # Wait for SSH readiness
    for _ in range(30):
      probe = subprocess.run(
        [gcloud, "compute", "ssh", vm_name, "--zone", zone, *proj_args, "--command", "mkdir -p ~/parakeet-bench"],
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
        str(tarball),
        f"{vm_name}:~/parakeet-bench/parakeet-src.tar.gz",
      ],
      check=True,
    )
    subprocess.run(
      [gcloud, "compute", "scp", "--zone", zone, *proj_args, str(script_path), f"{vm_name}:~/parakeet-bench/run.sh"],
      check=True,
    )
    subprocess.run(
      [gcloud, "compute", "ssh", vm_name, "--zone", zone, *proj_args, "--command", "bash ~/parakeet-bench/run.sh"],
      check=True,
    )
    for fname in ("timings.json", "hardware.txt"):
      subprocess.run(
        [
          gcloud,
          "compute",
          "scp",
          "--zone",
          zone,
          *proj_args,
          f"{vm_name}:~/parakeet-bench/{fname}",
          str(out_dir / f"{tier}_{fname}"),
        ],
        check=False,
      )
    base_name = "suite-a100" if tier == "gpu" else "suite-cpu32"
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
          f"{vm_name}:~/parakeet-bench/{remote_file}",
          str(out_dir / remote_file),
        ],
        check=False,
      )
    t_path = out_dir / f"{tier}_timings.json"
    if t_path.is_file():
      timings = json.loads(t_path.read_text(encoding="utf-8"))
  finally:
    if not keep_vm:
      subprocess.run(
        [gcloud, "compute", "instances", "delete", vm_name, "--zone", zone, *proj_args, "--quiet"],
        check=False,
      )
    vm_seconds = round(time.perf_counter() - t_vm_start, 2)
    tarball.unlink(missing_ok=True)
    script_path.unlink(missing_ok=True)
    if not keep_vm:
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
    machine_type=machine_type,
    zone=zone,
    provisioning_model=provisioning,
    revision=revision,
    release=release,
    pricing_type="estimated",
  )
  (out_dir / f"gcp_cost_{tier}.json").write_text(json.dumps(cost, indent=2) + "\n", encoding="utf-8")
  return cost


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--tier", choices=("cpu", "gpu", "both"), default="both")
  ap.add_argument("--benchmarks", default="all")
  ap.add_argument("--scale", choices=("default", "suite"), default="suite")
  ap.add_argument("--blas-mode", choices=("default", "compiled", "both"), default="both")
  ap.add_argument("--release-extras", action="store_true")
  ap.add_argument("--min-window-s", type=float, default=0.05)
  ap.add_argument("--threads", type=int, default=32)
  ap.add_argument("--project", default=os.environ.get("CLOUDSDK_CORE_PROJECT"))
  ap.add_argument("--zone-cpu", default="us-east1-b")
  ap.add_argument("--zone-gpu", default="us-east1-b")
  ap.add_argument("--machine-cpu", default="n2-standard-64")
  ap.add_argument("--machine-gpu", default="a2-highgpu-1g")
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
  args = ap.parse_args(argv)

  gcloud = _find_gcloud()
  tiers = ("cpu", "gpu") if args.tier == "both" else (args.tier,)
  results = {}
  for tier in tiers:
    results[tier] = run_tier(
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
      vm_usd_hour=args.vm_usd_hour_cpu if tier == "cpu" else args.vm_usd_hour_gpu,
      disk_usd_gib_hour=args.disk_usd_gib_hour,
      dry_run=args.dry_run,
      keep_vm=args.keep_vm,
      image_family_gpu=args.image_family_gpu,
      image_project_gpu=args.image_project_gpu,
    )
  print(json.dumps(results, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
