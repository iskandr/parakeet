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
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from benchmarks.harness import system_provenance, write_json
from benchmarks.registry import (
  BENCHMARKS,
  BENCHMARKS_BY_ID,
  DEFAULT_SUITES,
  SUITES,
  classify_comparator_families,
  not_applicable_for_workload,
  required_comparators_for_workload,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _merge_release_providers(providers: dict[str, dict]) -> dict:
  merged = dict(next(iter(providers.values())))
  merged["rows"] = [row for result in providers.values() for row in result["rows"]]
  merged["packages"] = {k: v for result in providers.values() for k, v in result.get("packages", {}).items()}
  merged["providers"] = list(providers)
  return merged


def _is_parakeet_arm(value: dict, path: tuple[str, ...]) -> bool:
  name = str(value.get("method") or (path[-1] if path else "")).lower()
  return name.startswith("parakeet")


def _row_failures(value, path=()):
  """Keep per-arm errors in the raw output and surface ALL unexpected failures.

  Only expected baseline OOMs (MemoryError / OutOfMemoryError on non-Parakeet
  reference arms such as naive NumPy or CuPy) are excluded. Every Parakeet
  failure — including BackendUnavailable and semantic-hull rejections — is
  always surfaced so cross-backend gaps are never silently hidden.
  """
  if isinstance(value, list):
    for i, row in enumerate(value):
      yield from _row_failures(row, (*path, str(i)))
  elif isinstance(value, dict):
    reason = value.get("error")
    if reason is not None:
      reason_str = str(reason)
      is_parakeet = _is_parakeet_arm(value, path)
      expected_baseline_oom = (not is_parakeet) and reason_str.startswith(("MemoryError:", "OutOfMemoryError:"))
      if not expected_baseline_oom:
        yield {
          "path": list(path),
          "task": value.get("task"),
          "method": value.get("method") or (path[-1] if path else None),
          "parakeet": is_parakeet,
          "error": reason_str,
        }
    if "loss_mismatch_vs_ref" in value:
      yield {"path": list(path), "error": f"initial loss mismatch: {value['loss_mismatch_vs_ref']}"}
    if isinstance(value.get("first_step"), dict) and value["first_step"].get("error"):
      yield {"path": list(path), "error": f"first-step check failed: {value['first_step']['error']}"}
    for key, child in value.items():
      yield from _row_failures(child, (*path, key))


def _is_tier_specific_arm(arm_label: str, missing_tier: str) -> bool:
  """Return True when ``arm_label`` is an intentionally single-tier diagnostic variant."""
  low = arm_label.lower()
  if missing_tier == "gpu":
    return any(tok in low for tok in (", 1t)", "(1t)", ", 32t)", ", multicore)", "(cpu)"))
  if missing_tier == "cpu":
    return any(tok in low for tok in ("_tf32", "(nvrtc)", "(ptx)", "(cuda)"))
  return False


def cross_backend_audit(bundles_by_device: dict[str, dict]) -> dict:
  """Compare benchmark bundles across devices (e.g. ``{"A100": ..., "32-core CPU": ...}``).

  Returns a structured report of:
    - ``arm_failures``: every non-OOM arm error on any backend (always including
      every Parakeet ``BackendUnavailable`` / error).
    - ``cross_backend_gaps``: every Parakeet workload/arm that succeeded on at
      least one backend while failing, raising ``BackendUnavailable``, or
      missing on another backend that runs that stage (excluding explicitly
      single-tier diagnostic arms such as CPU ``1T`` / ``multicore`` or GPU
      ``tf32`` / ``NVRTC`` / ``PTX`` variants).
  """
  devices = list(bundles_by_device)
  device_tiers = {d: _bundle_device_tier(d, b) for d, b in bundles_by_device.items()}
  arm_failures = []
  # Map (stage, workload_key, arm_label) -> {device: status_dict}
  parakeet_matrix: dict[tuple[str, str, str], dict[str, dict]] = {}
  # Track whether a workload has at least one passing Parakeet arm on each device
  workload_passed: dict[tuple[str, str], set[str]] = {}

  dimensions = {}
  for device, bundle in bundles_by_device.items():
    stages = bundle.get("stages", {})
    if not stages:
      arm_failures.append({"device": device, "path": ["stages"], "error": "no benchmark stages"})
    for stage, error in bundle.get("failures", {}).items():
      arm_failures.append({"device": device, "path": [stage], "error": str(error)})
    for stage_name, stage_data in stages.items():
      for fail in _row_failures(stage_data, (stage_name,)):
        arm_failures.append({"device": device, **fail})
      seen = set()
      parakeet_workloads = set()
      for wkey, label, row, shape in _measurements(stage_name, stage_data):
        seen.add(wkey)
        is_parakeet = label.lower().startswith("parakeet")
        if is_parakeet:
          parakeet_workloads.add(wkey)
        path = [stage_name, wkey, label]

        def failure(reason):
          arm_failures.append(
            {"device": device, "path": path, "method": label, "task": wkey, "parakeet": is_parakeet, "error": reason}
          )

        if stage_name != "shape_reuse":
          ref_device, ref_shape = dimensions.setdefault((stage_name, wkey), (device, shape))
          if shape != ref_shape:
            failure(f"shapes {shape} differ from {ref_device} {ref_shape}")
        key = (stage_name, wkey, label)
        if is_parakeet and stage_name != "shape_reuse":
          if device in parakeet_matrix.setdefault(key, {}):
            failure("duplicate measurement")
          parakeet_matrix[key][device] = row
        if row.get("error"):
          continue
        samples = row.get("samples_ms")
        if (
          not isinstance(samples, list)
          or not samples
          or not all(
            isinstance(t, (float, int)) and not isinstance(t, bool) and math.isfinite(t) and t >= 0 for t in samples
          )
        ):
          failure("missing or invalid samples_ms")
        elif is_parakeet:
          workload_passed.setdefault((stage_name, wkey), set()).add(device)

      # Empty containers disappear from per-arm iteration. Count them even
      # when both devices lost the same row or the suite is CPU-only.
      if isinstance(stage_data, dict):
        for schema in ("workloads", "configs", "datasets"):
          seen.update(str(k).removesuffix("_gpu") for k in stage_data.get(schema, {}))
      if stage_name != "guide" and not seen:
        arm_failures.append({"device": device, "path": [stage_name], "error": "no measurements"})
      for name in sorted(seen - parakeet_workloads):
        arm_failures.append({"device": device, "path": [stage_name, name], "error": "missing timed Parakeet arm"})

  cross_backend_gaps = []
  if len(devices) > 1:
    for (stage_name, wkey, arm_label), dev_rows in sorted(parakeet_matrix.items()):
      passed_on = [
        d for d in devices if d in dev_rows and dev_rows[d].get("samples_ms") and not dev_rows[d].get("error")
      ]
      if not passed_on:
        continue
      for d in devices:
        if d in passed_on:
          continue
        row = dev_rows.get(d)
        if row is None:
          if stage_name not in bundles_by_device[d].get("stages", {}):
            continue
          if d in workload_passed.get((stage_name, wkey), set()) and _is_tier_specific_arm(arm_label, device_tiers[d]):
            continue
          reason = "not run / missing on this backend"
        elif row.get("error"):
          reason = str(row["error"]).splitlines()[0]
        elif row.get("skipped") or row.get("unsupported"):
          reason = str(row.get("skipped") or row.get("unsupported"))
        else:
          reason = "no timed samples"
        cross_backend_gaps.append(
          {
            "stage": stage_name,
            "workload": wkey,
            "arm": arm_label,
            "succeeded_on": passed_on,
            "failed_or_missing_on": d,
            "reason": reason,
          }
        )

  return {"arm_failures": arm_failures, "cross_backend_gaps": cross_backend_gaps}


def _bundle_device_tier(device_label: str, bundle: dict) -> str:
  mode = str(bundle.get("mode", "")).lower()
  if mode in ("gpu", "cuda"):
    return "gpu"
  if mode == "cpu":
    return "cpu"
  low = device_label.lower()
  return "gpu" if any(tok in low for tok in ("gpu", "cuda", "a100", "h100", "l4")) else "cpu"


def _measurements(stage_name: str, data: dict):
  """Yield workload, arm, unmodified measurement and dimensions before display formatting."""
  if not isinstance(data, dict):
    return
  for row in data.get("rows", ()):
    if not isinstance(row, dict):
      continue
    if stage_name == "pairwise":
      dims = tuple(row.get(k) for k in ("queries", "references", "features"))
      yield str(dims), f"Parakeet {row.get('source')} {row.get('enabled')}", row, dims
    elif row.get("task") and row.get("method"):
      yield str(row["task"]), str(row["method"]), row, row.get("shapes")
  for schema in ("workloads", "datasets", "configs"):
    for name, item in data.get(schema, {}).items():
      if not isinstance(item, dict):
        continue
      arms = item.get("arms", {}) if schema == "workloads" else item
      if schema == "datasets":
        dims = tuple(data.get(k) for k in ("n_samples", "n_features", "n_bins", "max_depth"))
      elif schema == "configs":
        dims = data.get("steps")
      else:
        dims = item.get("shapes")
      for label, row in arms.items():
        row = row if isinstance(row, dict) else {}
        yield str(name).removesuffix("_gpu"), str(label), row, row.get("shapes", dims)


def _iter_stage_workloads(stage_name: str, stage_data: dict):
  by_task: dict[str, list[str]] = {}
  for key, label, _, _ in _measurements(stage_name, stage_data):
    if stage_name != "pairwise":
      by_task.setdefault(key, []).append(label)
  yield from sorted(by_task.items())


def comparator_coverage_audit(bundles_by_device: dict[str, dict]) -> dict:
  """Audit comparator family coverage against the registry contract for each device.

  Returns a dict with:
    - ``summary``: per-device counts of workloads, zero-comparator workloads,
      compliant workloads, and per-family coverage totals.
    - ``missing_comparators``: per-workload entries missing one or more required
      comparator families from :mod:`benchmarks.registry`.
  """
  summary: dict[str, dict] = {}
  missing_comparators: list[dict] = []

  for device, bundle in bundles_by_device.items():
    tier = _bundle_device_tier(device, bundle)
    dev_total = 0
    dev_compliant = 0
    dev_zero = 0
    family_counts: dict[str, int] = {}

    for stage_name, stage_data in sorted(bundle.get("stages", {}).items()):
      if stage_name in ("guide", "pairwise", "shape_reuse"):
        continue
      for wkey, arm_labels in _iter_stage_workloads(stage_name, stage_data):
        dev_total += 1
        present: set[str] = set()
        for lbl in arm_labels:
          present.update(classify_comparator_families(lbl))
        if not present:
          dev_zero += 1
        for fam in present:
          family_counts[fam] = family_counts.get(fam, 0) + 1
        required = required_comparators_for_workload(stage_name, wkey, tier)
        na_map = not_applicable_for_workload(stage_name, wkey, tier)
        missing = [fam for fam in required if fam not in present and fam not in na_map]
        if missing:
          missing_comparators.append(
            {
              "device": device,
              "tier": tier,
              "stage": stage_name,
              "workload": wkey,
              "missing_families": missing,
              "present_families": sorted(present),
              "not_applicable": na_map,
            }
          )
        else:
          dev_compliant += 1

    summary[device] = {
      "tier": tier,
      "total_workloads": dev_total,
      "compliant_workloads": dev_compliant,
      "zero_comparator_workloads": dev_zero,
      "family_counts": dict(sorted(family_counts.items())),
    }

  return {"summary": summary, "missing_comparators": missing_comparators}


def _print_audit(paths: list[Path], *, strict: bool = False) -> int:
  bundles: dict[str, dict] = {}
  for p in paths:
    data = json.loads(p.read_text(encoding="utf-8"))
    tier = str(data.get("mode") or p.stem)
    label = f"{tier} ({p.name})" if tier in bundles else tier
    bundles[label] = data
  parity = cross_backend_audit(bundles)
  comp = comparator_coverage_audit(bundles)
  print("Parakeet Benchmark Audit")
  print("=" * 72)
  print(f"Arm failures: {len(parity['arm_failures'])}")
  print(f"Cross-backend Parakeet parity gaps: {len(parity['cross_backend_gaps'])}")
  for failure in parity["arm_failures"]:
    print(f"  [{failure['device']}] {'.'.join(failure['path'])}: {failure['error']}")
  for gap in parity["cross_backend_gaps"]:
    print(f"  [{gap['failed_or_missing_on']}] {gap['stage']}.{gap['workload']}.{gap['arm']}: {gap['reason']}")
  print("\nComparator coverage summary:")
  for dev, stats in comp["summary"].items():
    print(
      f"  {dev}: {stats['compliant_workloads']}/{stats['total_workloads']} compliant, "
      f"{stats['zero_comparator_workloads']} with 0 comparators | families={stats['family_counts']}"
    )
  print(f"\nMissing required comparator entries: {len(comp['missing_comparators'])}")
  for item in comp["missing_comparators"]:
    print(
      f"  [{item['device']}] {item['stage']}.{item['workload']}: "
      f"missing={item['missing_families']} (present={item['present_families']})"
    )
  if strict and (parity["arm_failures"] or parity["cross_backend_gaps"] or comp["missing_comparators"]):
    return 1
  return 0


def _expand_requested(raw: str, *, tier: str | None = None) -> list[str]:
  items = [s.strip() for s in raw.split(",") if s.strip()]
  if not items or "all" in items:
    return [
      suite
      for suite in DEFAULT_SUITES
      if tier is None
      or any(b.suite == suite and (b.supports_gpu if tier == "gpu" else b.supports_cpu) for b in BENCHMARKS)
    ]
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
  print("=" * 96)
  print(f"{'ID':<16} {'Suite':<15} {'Category':<18} {'GPU':<5} {'CPU':<5} Title")
  print("-" * 96)
  for b in BENCHMARKS:
    gpu = "yes" if b.supports_gpu else "no"
    cpu = "yes" if b.supports_cpu else "no"
    print(f"{b.id:<16} {b.suite:<15} {b.category:<18} {gpu:<5} {cpu:<5} {b.title}")
    if b.cpu_only_reason:
      print(f"{'':<16} {'':<15} {'':<18}       (CPU-only: {b.cpu_only_reason})")
    if b.required_gpu_comparators or b.required_cpu_comparators:
      req_g = ", ".join(b.required_gpu_comparators) or "—"
      req_c = ", ".join(b.required_cpu_comparators) or "—"
      print(f"{'':<16} {'':<15} {'':<18}       GPU req: [{req_g}] | CPU req: [{req_c}]")
  print("\nSuites:", ", ".join(SUITES))


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description="Unified Parakeet benchmark suite runner")
  ap.add_argument("--list", action="store_true", help="List all registered benchmarks and exit")
  ap.add_argument(
    "--audit-bundles",
    nargs="+",
    type=Path,
    default=None,
    metavar="BUNDLE_JSON",
    help="Audit one or more benchmark JSON bundles for parity and comparator coverage and exit",
  )
  ap.add_argument(
    "--audit-strict",
    action="store_true",
    help="With --audit-bundles, exit nonzero on any arm failure, parity gap, or missing comparator",
  )
  ap.add_argument(
    "--benchmarks",
    default=os.environ.get("PARAKEET_BENCHMARKS", "array,diverse,nanogpt"),
    help="Comma-separated suites or workload IDs, or 'all' (default: array,diverse,nanogpt)",
  )
  ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
  ap.add_argument("--scale", choices=("default", "suite"), default="suite")
  ap.add_argument("--repeats", type=int, default=None, help="Override timed replicate count")
  ap.add_argument(
    "--min-window-s",
    type=float,
    default=0.0,
    help="Optional minimum cumulative timed window (seconds) per arm for adaptive sub-ms sampling",
  )
  ap.add_argument(
    "--blas-mode",
    choices=("default", "compiled", "both"),
    default="default",
    help="Run with default BLAS settings, pure compiled (PARAKEET_BLAS=0), or both sequentially on this host",
  )
  ap.add_argument(
    "--parakeet-only",
    action="store_true",
    help="Skip external comparators (automatically enabled on the compiled pass of --blas-mode both)",
  )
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

  if args.audit_bundles:
    return _print_audit(args.audit_bundles, strict=args.audit_strict)

  selected = _expand_requested(args.benchmarks, tier="gpu" if args.device == "cuda" else "cpu")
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
  if args.blas_mode == "both":
    from benchmarks.compare_ab import compare_bundles

    timings: dict[str, float] = {}
    bundles: dict[str, dict] = {}
    rc = 0
    for mode_name, blas_val in (("default", "1"), ("compiled", "0")):
      sub_out = out / mode_name
      sub_out.mkdir(parents=True, exist_ok=True)
      t0 = time.perf_counter()
      with tempfile.TemporaryDirectory(dir=sub_out, prefix=".bench-") as tmp:
        sub_rc = _run_suites(
          args,
          selected,
          Path(tmp),
          sub_out,
          blas_override=blas_val,
          parakeet_only=args.parakeet_only or (mode_name == "compiled"),
        )
      timings[mode_name] = round(time.perf_counter() - t0, 3)
      rc = rc or sub_rc
      bpath = sub_out / f"suite_{args.device}.json"
      if bpath.is_file():
        bundles[mode_name] = json.loads(bpath.read_text(encoding="utf-8"))
    if "default" in bundles and "compiled" in bundles:
      comp = compare_bundles(bundles["default"], bundles["compiled"], parakeet_only=True)
      comp["timings_s"] = timings
      write_json(out / f"blas_comparison_{args.device}.json", comp)
    return rc

  blas_override = "0" if args.blas_mode == "compiled" else None
  with tempfile.TemporaryDirectory(dir=out, prefix=".bench-") as tmp:
    return _run_suites(
      args,
      selected,
      Path(tmp),
      out,
      blas_override=blas_override,
      parakeet_only=args.parakeet_only,
    )


def _run_suites(
  args,
  selected,
  out: Path,
  destination: Path,
  *,
  blas_override: str | None = None,
  parakeet_only: bool = False,
) -> int:
  py = sys.executable
  is_gpu = args.device == "cuda"
  rep = args.repeats if args.repeats is not None else 5

  base_env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
  if blas_override is not None:
    base_env["PARAKEET_BLAS"] = blas_override
  if parakeet_only or os.environ.get("PARAKEET_BENCH_ONLY_PARAKEET", "").strip().lower() in ("1", "true", "yes"):
    base_env["PARAKEET_BENCH_ONLY_PARAKEET"] = "1"
    parakeet_only = True
  if getattr(args, "min_window_s", 0.0) > 0.0:
    base_env["PARAKEET_BENCH_MIN_WINDOW_S"] = str(args.min_window_s)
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
      gpu_providers = ("array",) if parakeet_only else ("array", "torch", "jax", "faiss", "keops")
      for prov in gpu_providers:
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
      str(rep),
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
    steps = str(rep)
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
      cc_cmd = [
        py,
        "-m",
        "benchmarks.nanogpt_bench",
        "--device",
        "cuda",
        "--compare-cuda-compilers",
        "--configs",
        "medium",
        "--steps",
        str(rep),
        "--output",
        str(cc_out),
      ]
      existing_ng = destination / "nanogpt_cuda.json"
      if existing_ng.is_file():
        cc_cmd.extend(["--reuse-comparators-from", str(existing_ng)])
      result = run_step(
        cc_cmd,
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
        "--scale",
        args.scale,
        "--threads",
        str(args.threads),
        "--repeats",
        str(rep),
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
        "--scale",
        args.scale,
        "--repeats",
        str(rep),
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
        "--scale",
        args.scale,
        "--threads",
        str(args.threads),
        "--repeats",
        str(rep),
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
        "--scale",
        args.scale,
        "--threads",
        str(args.threads),
        "--repeats",
        str(rep),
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
        "--repeats",
        str(rep),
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
    "json_parsing",
    "cigar_walk",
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
        "--scale",
        args.scale,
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
