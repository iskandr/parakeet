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
import subprocess
import sys
import tempfile
from pathlib import Path

from benchmarks.harness import system_provenance, write_json
from benchmarks.registry import BENCHMARKS, BENCHMARKS_BY_ID, SUITES

REPO_ROOT = Path(__file__).resolve().parents[1]


def _merge_release_providers(providers: dict[str, dict]) -> dict:
  merged = dict(next(iter(providers.values())))
  merged["rows"] = [row for result in providers.values() for row in result["rows"]]
  merged["packages"] = {k: v for result in providers.values() for k, v in result.get("packages", {}).items()}
  merged["providers"] = list(providers)
  return merged


def _row_failures(value, path=()):
  """Keep per-arm errors in the raw output and surface unexpected failures in the run status."""
  if isinstance(value, list):
    for i, row in enumerate(value):
      yield from _row_failures(row, (*path, str(i)))
  elif isinstance(value, dict):
    reason = value.get("error")
    if reason is not None and not str(reason).startswith(("MemoryError:", "OutOfMemoryError:", "BackendUnavailable:")):
      yield {"path": list(path), "task": value.get("task"), "method": value.get("method"), "error": reason}
    if "loss_mismatch_vs_ref" in value:
      yield {"path": list(path), "error": f"initial loss mismatch: {value['loss_mismatch_vs_ref']}"}
    for key, child in value.items():
      yield from _row_failures(child, (*path, key))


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
  ap.add_argument(
    "--training-baseline",
    type=Path,
    help="Require matching updates, fewer launches and faster A100 steps than same-run tuned JAX, using the specified prior suite bundle",
  )
  ap.add_argument("--out-dir", default="/tmp/parakeet-benchmarks")
  ap.add_argument(
    "--clean-cache", action="store_true", help="Clear per-stage PARAKEET_CACHE_DIR for cold compile stats"
  )
  args = ap.parse_args(argv)

  if args.list:
    _print_listing()
    return 0

  selected = _expand_requested(args.benchmarks)
  if args.training_baseline:
    if args.device != "cuda" or "nanogpt" not in selected:
      ap.error("--training-baseline requires the CUDA nanoGPT suite")
    try:
      args.training_baseline = json.loads(args.training_baseline.read_text())["stages"]["nanogpt"]
      if not isinstance(args.training_baseline["configs"], dict):
        raise ValueError("expected training configurations")
    except (KeyError, OSError, TypeError, ValueError) as exc:
      ap.error(f"invalid training baseline: {exc}")
  out = Path(args.out_dir).resolve()
  out.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=out, prefix=".bench-") as tmp:
    return _run_suites(args, selected, Path(tmp), out)


def _run_suites(args, selected, out: Path, destination: Path) -> int:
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
    return dict(base_env, PARAKEET_CACHE_DIR=str(cdir))

  stages = {}
  failures = {}

  def run_step(cmd, output, *, label, section, env):
    print(f"\n===== [{label}] {' '.join(cmd)}", flush=True)
    try:
      subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)
      data = json.loads(output.read_text(encoding="utf-8"))
      expected = list if section == "rows" else dict
      if not isinstance(data, dict) or not isinstance(data.get(section), expected) or not data[section]:
        raise ValueError(f"expected a nonempty {section} in {output.name}")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
      failure = {"error": str(exc)}
      report = {"failure": failure}
      if isinstance(exc, subprocess.CalledProcessError):
        failure["returncode"] = exc.returncode
        # Some workers write valid rows before rejecting the run. Preserve them
        # as diagnostics without admitting them to the successful stages.
        try:
          partial = json.loads(output.read_text(encoding="utf-8"))
        except (OSError, ValueError):
          partial = None
        expected = list if section == "rows" else dict
        if isinstance(partial, dict) and isinstance(partial.get(section), expected):
          report["partial"] = partial
          failure["rows"] = list(_row_failures(partial))
      failures[label] = failure
      write_json(output, report).replace(destination / output.name)
      print(f"FAILED [{label}] {failure}", file=sys.stderr, flush=True)
      return None
    if errors := list(_row_failures(data)):
      failures[label] = {"rows": errors}
      print(f"FAILED [{label}] {len(errors)} benchmark row(s): {errors}", file=sys.stderr, flush=True)
    output.replace(destination / output.name)
    return data

  if "array" in selected:
    if is_gpu:
      providers = {}
      for prov in ("array", "torch", "jax", "faiss", "keops"):
        pf = out / f"gpu_array_{prov}.json"
        result = run_step(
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
          pf,
          section="rows",
          env=_stage_env(f"array_{prov}"),
          label=f"array_gpu_{prov}",
        )
        if result is not None:
          providers[pf.stem] = result
      if providers:
        stages["array"] = _merge_release_providers(providers)
      write_json(out / "array_gpu.json", stages.get("array", {"failures": dict(failures)})).replace(
        destination / "array_gpu.json"
      )
    else:
      arr_out = out / "array_cpu.json"
      result = run_step(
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
        arr_out,
        section="rows",
        env=_stage_env("array_cpu"),
        label="array_cpu",
      )
      if result is not None:
        stages["array"] = result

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
    result = run_step(cmd, div_out, section="workloads", env=_stage_env("diverse"), label=f"diverse_{args.device}")
    if result is not None:
      stages["diverse"] = result

  if "nanogpt" in selected:
    ng_out = out / f"nanogpt_{args.device}.json"
    steps = "15" if is_gpu else "5"
    result = run_step(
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
      ng_out,
      section="configs",
      env=_stage_env("nanogpt"),
      label=f"nanogpt_{args.device}",
    )
    if result is not None:
      if args.training_baseline is not None:
        from benchmarks.nanogpt_bench import training_failures

        problems = training_failures(result, args.training_baseline)
        result["training_failures"] = problems
        write_json(ng_out, result).replace(destination / ng_out.name)
        if problems:
          failures[f"nanogpt_{args.device}"] = {**failures.get(f"nanogpt_{args.device}", {}), "training": problems}
          for problem in problems:
            print(f"FAILED [training] {problem}", file=sys.stderr, flush=True)
      stages["nanogpt"] = result

  if "cuda_compilers" in selected:
    if is_gpu:
      cc_out = out / "cuda_compilers.json"
      result = run_step(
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
        cc_out,
        section="configs",
        env=_stage_env("cuda_compilers"),
        label="cuda_compilers",
      )
      if result is not None:
        stages["cuda_compilers"] = result
    else:
      print("Skipping cuda_compilers on CPU (GPU-only benchmark).", flush=True)

  if "scientific" in selected:
    sci_out = out / f"scientific_{args.device}.json"
    result = run_step(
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
      sci_out,
      section="workloads",
      env=_stage_env("scientific"),
      label=f"scientific_{args.device}",
    )
    if result is not None:
      stages["scientific"] = result

  if "bio" in selected:
    bio_out = out / f"bio_{args.device}.json"
    result = run_step(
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
      bio_out,
      section="workloads",
      env=_stage_env("bio"),
      label=f"bio_{args.device}",
    )
    if result is not None:
      stages["bio"] = result

  if "trees" in selected:
    tr_out = out / f"trees_{args.device}.json"
    result = run_step(
      [
        py,
        "-m",
        "benchmarks.tree_models",
        "--device",
        args.device,
        "--threads",
        str(args.threads),
        "--repeats",
        "9",
        "--json",
        str(tr_out),
      ],
      tr_out,
      section="datasets",
      env=_stage_env("trees"),
      label=f"trees_{args.device}",
    )
    if result is not None:
      stages["trees"] = result

  if "pandas" in selected:
    pd_out = out / f"pandas_{args.device}.json"
    result = run_step(
      [
        py,
        "-m",
        "benchmarks.pandas_suite",
        "--device",
        args.device,
        "--threads",
        str(args.threads),
        "--repeats",
        "11",
        "--json",
        str(pd_out),
      ],
      pd_out,
      section="workloads",
      env=_stage_env("pandas"),
      label=f"pandas_{args.device}",
    )
    if result is not None:
      stages["pandas"] = result

  if "isovar" in selected:
    iso_out = out / f"isovar_{args.device}.json"
    result = run_step(
      [
        py,
        "-m",
        "benchmarks.isovar_bench",
        "--device",
        args.device,
        "--threads",
        str(args.threads),
        "--json",
        str(iso_out),
      ],
      iso_out,
      section="workloads",
      env=_stage_env("isovar"),
      label=f"isovar_{args.device}",
    )
    if result is not None:
      stages["isovar"] = result

  for suite in (
    "index_networks",
    "segmented_normalization",
    "wavefront_stencils",
    "dictionary_columns",
    "packed_sequences",
    "torch_interop",
    "labeled_arrays",
    "columnar_inputs",
    "local_containers",
    "atomistic_inputs",
    "ragged_inputs",
  ):
    if suite not in selected:
      continue
    output = out / f"{suite}_{args.device}.json"
    result = run_step(
      [
        py,
        "-m",
        f"benchmarks.{suite}",
        "--device",
        args.device,
        "--threads",
        str(args.threads),
        "--repeats",
        str(rep),
        "--json",
        str(output),
      ],
      output,
      section="workloads",
      label=f"{suite}_{args.device}",
      env=_stage_env(suite),
    )
    if result is not None:
      stages[suite] = result

  bundle = {
    "mode": "gpu" if is_gpu else "cpu",
    "scale": args.scale,
    "provenance": system_provenance(args.device),
    "stages": stages,
    "failures": failures,
  }
  bundle_path = write_json(out / f"suite_{args.device}.json", bundle)
  bundle_path = bundle_path.replace(destination / bundle_path.name)
  print(f"\nWrote unified bundle: {bundle_path} (stages: {', '.join(stages)})", flush=True)
  return int(bool(failures))


if __name__ == "__main__":
  raise SystemExit(main())
