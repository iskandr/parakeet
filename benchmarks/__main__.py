"""Unified CLI for running Parakeet benchmark suites locally or from remote launchers.

Examples::

    python -m benchmarks --list
    python -m benchmarks --benchmarks array,diverse,nanogpt --device cuda --scale suite --out-dir /tmp/parakeet-suite
    python -m benchmarks --benchmarks bio,scientific --device cuda --out-dir /tmp/parakeet-gpu-scibio
    python -m benchmarks --benchmarks array,diverse,nanogpt,bio,scientific,trees,pandas,isovar --device cpu
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from benchmarks.harness import system_provenance, write_json
from benchmarks.registry import BENCHMARKS, BENCHMARKS_BY_ID, SUITES

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_step(cmd: list[str], *, env: dict[str, str], label: str) -> int:
  print(f"\n===== [{label}] {' '.join(cmd)}", flush=True)
  proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=False)
  if proc.returncode != 0:
    print(f"WARNING: [{label}] exited with code {proc.returncode}", flush=True)
  return int(proc.returncode)


def _merge_release_providers(files: list[Path]) -> dict | None:
  merged: dict | None = None
  for p in files:
    if not p.exists():
      continue
    d = json.loads(p.read_text(encoding="utf-8"))
    if merged is None:
      merged = dict(d)
      merged["rows"] = list(d.get("rows", []))
      merged["providers"] = [p.stem]
    else:
      merged["rows"].extend(d.get("rows", []))
      merged["providers"].append(p.stem)
      merged.setdefault("packages", {}).update(d.get("packages", {}))
  return merged


def _expand_requested(raw: str) -> list[str]:
  items = [s.strip() for s in raw.split(",") if s.strip()]
  if not items or "all" in items:
    return list(SUITES)
  expanded: list[str] = []
  for item in items:
    if item in SUITES:
      if item not in expanded:
        expanded.append(item)
    elif item in BENCHMARKS_BY_ID:
      suite = BENCHMARKS_BY_ID[item].suite
      if suite not in expanded:
        expanded.append(suite)
    else:
      valid = ", ".join((*SUITES, *BENCHMARKS_BY_ID))
      raise SystemExit(f"Unknown benchmark or suite {item!r}. Valid choices: {valid}")
  return expanded


def _print_listing() -> None:
  print("Parakeet Benchmark Registry")
  print("=" * 72)
  print(f"{'ID':<16} {'Suite':<15} {'GPU':<5} {'CPU':<5} Title")
  print("-" * 72)
  for b in BENCHMARKS:
    gpu = "yes" if b.supports_gpu else "no"
    cpu = "yes" if b.supports_cpu else "no"
    print(f"{b.id:<16} {b.suite:<15} {gpu:<5} {cpu:<5} {b.title}")
    if b.cpu_only_reason:
      print(f"{'':<16} {'':<15}       (CPU-only: {b.cpu_only_reason})")
  print("\nSuites:", ", ".join(SUITES))


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description="Unified Parakeet benchmark suite runner")
  ap.add_argument("--list", action="store_true", help="List all registered benchmarks and exit")
  ap.add_argument(
    "--benchmarks",
    default=os.environ.get("PARAKEET_BENCHMARKS", "array,diverse,nanogpt"),
    help="Comma-separated suites or workload IDs, or 'all' (default: array,diverse,nanogpt)",
  )
  ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
  ap.add_argument("--scale", choices=("default", "suite"), default="suite")
  ap.add_argument("--repeats", type=int, default=None, help="Override timed replicate count")
  ap.add_argument("--threads", type=int, default=int(os.environ.get("PARAKEET_CPU_THREADS", str(os.cpu_count() or 8))))
  ap.add_argument("--out-dir", default="/tmp/parakeet-benchmarks")
  ap.add_argument(
    "--clean-cache", action="store_true", help="Clear per-stage PARAKEET_CACHE_DIR for cold compile stats"
  )
  args = ap.parse_args(argv)

  if args.list:
    _print_listing()
    return 0

  selected = _expand_requested(args.benchmarks)
  out = Path(args.out_dir)
  out.mkdir(parents=True, exist_ok=True)
  py = sys.executable
  is_gpu = args.device == "cuda"
  rep = args.repeats if args.repeats is not None else (11 if is_gpu else 3)

  base_env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
  if is_gpu:
    base_env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    base_env["OPENBLAS_NUM_THREADS"] = "1"
  else:
    base_env["JAX_PLATFORMS"] = "cpu"
    base_env["PARAKEET_NUM_THREADS"] = str(args.threads)
    base_env["OMP_NUM_THREADS"] = str(args.threads)

  def _stage_env(tag: str) -> dict[str, str]:
    if not args.clean_cache:
      return base_env
    cdir = out / f"_cache_{tag}"
    shutil.rmtree(cdir, ignore_errors=True)
    return dict(base_env, PARAKEET_CACHE_DIR=str(cdir))

  stage_files: dict[str, Path] = {}

  if "array" in selected:
    if is_gpu:
      prov_files = []
      for prov in ("array", "torch", "jax", "faiss", "keops"):
        pf = out / f"gpu_array_{prov}.json"
        prov_files.append(pf)
        _run_step(
          [
            py,
            "-m",
            "benchmarks.release_comparison",
            prov,
            str(pf),
            "--scale",
            args.scale,
            "--tensor-cores",
            "--repeats",
            str(rep),
          ],
          env=_stage_env(f"array_{prov}"),
          label=f"array_gpu_{prov}",
        )
      merged = _merge_release_providers(prov_files)
      if merged is not None:
        arr_out = write_json(out / "array_gpu.json", merged)
        stage_files["array"] = arr_out
    else:
      arr_out = out / "array_cpu.json"
      _run_step(
        [
          py,
          "-m",
          "benchmarks.release_comparison",
          "cpu",
          str(arr_out),
          "--scale",
          args.scale,
          "--threads",
          str(args.threads),
          "--all-tasks",
          "--repeats",
          str(rep),
        ],
        env=_stage_env("array_cpu"),
        label="array_cpu",
      )
      if arr_out.exists():
        stage_files["array"] = arr_out

  if "diverse" in selected:
    div_out = out / f"diverse_{args.device}.json"
    cmd = [
      py,
      "-m",
      "benchmarks.diverse_suite",
      "--scale",
      args.scale,
      "--repeats",
      str(args.repeats if args.repeats is not None else (7 if is_gpu else 3)),
      "--json",
      str(div_out),
    ]
    if is_gpu:
      cmd.insert(3, "--gpu")
    _run_step(cmd, env=_stage_env("diverse"), label=f"diverse_{args.device}")
    if div_out.exists():
      stage_files["diverse"] = div_out

  if "nanogpt" in selected:
    ng_out = out / f"nanogpt_{args.device}.json"
    steps = "15" if is_gpu else "5"
    _run_step(
      [
        py,
        "-m",
        "benchmarks.nanogpt_bench",
        "--device",
        args.device,
        "--no-mapped",
        "--no-host-adam",
        "--configs",
        "small",
        "medium",
        "large",
        "--steps",
        steps,
        "--output",
        str(ng_out),
      ],
      env=_stage_env("nanogpt"),
      label=f"nanogpt_{args.device}",
    )
    if ng_out.exists():
      stage_files["nanogpt"] = ng_out

  if "cuda_compilers" in selected:
    if is_gpu:
      cc_out = out / "cuda_compilers.json"
      _run_step(
        [
          py,
          "-m",
          "benchmarks.nanogpt_bench",
          "--device",
          "cuda",
          "--compare-cuda-compilers",
          "--configs",
          "medium",
          "--steps",
          "15",
          "--output",
          str(cc_out),
        ],
        env=_stage_env("cuda_compilers"),
        label="cuda_compilers",
      )
      if cc_out.exists():
        stage_files["cuda_compilers"] = cc_out
    else:
      print("Skipping cuda_compilers on CPU (GPU-only benchmark).", flush=True)

  if "scientific" in selected:
    sci_out = out / f"scientific_{args.device}.json"
    _run_step(
      [
        py,
        "-m",
        "benchmarks.scientific_suite",
        "--device",
        args.device,
        "--threads",
        str(args.threads),
        "--repeats",
        str(args.repeats if args.repeats is not None else 11),
        "--json",
        str(sci_out),
      ],
      env=_stage_env("scientific"),
      label=f"scientific_{args.device}",
    )
    if sci_out.exists():
      stage_files["scientific"] = sci_out

  if "bio" in selected:
    bio_out = out / f"bio_{args.device}.json"
    _run_step(
      [
        py,
        "-m",
        "benchmarks.bio_head_to_head",
        *([] if is_gpu else ["--threads", str(args.threads)]),
        "--device",
        args.device,
        "--repeats",
        str(args.repeats if args.repeats is not None else 11),
        "--json",
        str(bio_out),
      ],
      env=_stage_env("bio"),
      label=f"bio_{args.device}",
    )
    if bio_out.exists():
      stage_files["bio"] = bio_out

  if "trees" in selected and not is_gpu:
    tr_out = out / "trees_cpu.json"
    _run_step(
      [py, "-m", "benchmarks.tree_models", "--threads", str(args.threads), "--repeats", "9", "--json", str(tr_out)],
      env=_stage_env("trees"),
      label="trees_cpu",
    )
    if tr_out.exists():
      stage_files["trees"] = tr_out

  if "pandas" in selected and not is_gpu:
    pd_out = out / "pandas_cpu.json"
    _run_step(
      [py, "-m", "benchmarks.pandas_suite", "--threads", str(args.threads), "--repeats", "11", "--json", str(pd_out)],
      env=_stage_env("pandas"),
      label="pandas_cpu",
    )
    if pd_out.exists():
      stage_files["pandas"] = pd_out

  if "isovar" in selected and not is_gpu:
    iso_out = out / "isovar_cpu.json"
    _run_step(
      [py, "-m", "benchmarks.isovar_bench", "--threads", str(args.threads), "--json", str(iso_out)],
      env=_stage_env("isovar"),
      label="isovar_cpu",
    )
    if iso_out.exists():
      stage_files["isovar"] = iso_out

  bundle = {
    "mode": "gpu" if is_gpu else "cpu",
    "scale": args.scale,
    "provenance": system_provenance(args.device),
    "stages": {k: json.loads(p.read_text(encoding="utf-8")) for k, p in stage_files.items()},
  }
  bundle_path = write_json(out / f"suite_{args.device}.json", bundle)
  print(f"\nWrote unified bundle: {bundle_path} (stages: {', '.join(stage_files)})", flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
