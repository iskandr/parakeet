"""Compare two matched benchmark bundles (warm runtime, compile time, first-call payback).

Usage::

    python -m benchmarks.compare_ab baseline.json candidate.json
    python -m benchmarks.compare_ab default.json compiled.json --json diff.json --parakeet-only
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _iter_arms(bundle: dict[str, Any]):
  """Yield ``(stage, workload, arm_label, arm_dict)`` across all stage schemas."""
  for stage_name, stage_data in sorted(bundle.get("stages", {}).items()):
    if not isinstance(stage_data, dict):
      continue
    if "rows" in stage_data and isinstance(stage_data["rows"], list):
      for row in stage_data["rows"]:
        if isinstance(row, dict) and row.get("task") and row.get("method"):
          yield stage_name, str(row["task"]), str(row["method"]), row
    elif "workloads" in stage_data and isinstance(stage_data["workloads"], dict):
      for raw_wkey, w in sorted(stage_data["workloads"].items()):
        if not isinstance(w, dict) or not isinstance(w.get("arms"), dict):
          continue
        wkey = str(raw_wkey).removesuffix("_gpu")
        for arm_label, arm in sorted(w["arms"].items()):
          if isinstance(arm, dict):
            yield stage_name, wkey, str(arm_label), arm
    elif "datasets" in stage_data and isinstance(stage_data["datasets"], dict):
      for dkey, arms in sorted(stage_data["datasets"].items()):
        if isinstance(arms, dict):
          for arm_label, arm in sorted(arms.items()):
            if isinstance(arm, dict):
              yield stage_name, str(dkey), str(arm_label), arm
    elif "configs" in stage_data and isinstance(stage_data["configs"], dict):
      for ckey, arms in sorted(stage_data["configs"].items()):
        if isinstance(arms, dict):
          for arm_label, arm in sorted(arms.items()):
            if isinstance(arm, dict):
              yield stage_name, str(ckey), str(arm_label), arm


def _first_call_s(arm: dict[str, Any]) -> float | None:
  val = arm.get("first_call_s", arm.get("compile_s"))
  return float(val) if isinstance(val, (int, float)) and math.isfinite(val) else None


def _compile_ms(arm: dict[str, Any]) -> float | None:
  comp = arm.get("first_call_compilation")
  if isinstance(comp, dict):
    val = comp.get("combined_compile_ms", comp.get("total_compile_ms"))
    if isinstance(val, (int, float)) and math.isfinite(val):
      return float(val)
  return None


def _median_ms(arm: dict[str, Any]) -> float | None:
  if arm.get("error"):
    return None
  val = arm.get("median_ms")
  if isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
    return float(val)
  return None


def payback_warm_calls(extra_first_call_s: float | None, warm_saved_ms: float | None) -> int | None:
  """Estimate warm calls needed to recover extra first-call latency (ceil(extra_ms / saved_ms))."""
  if extra_first_call_s is None or warm_saved_ms is None:
    return None
  if extra_first_call_s <= 0.0:
    return 0
  if warm_saved_ms <= 0.0:
    return None
  return math.ceil((extra_first_call_s * 1e3) / warm_saved_ms)


def compare_bundles(
  baseline: dict[str, Any],
  candidate: dict[str, Any],
  *,
  parakeet_only: bool = False,
  regression_pct: float = 5.0,
) -> dict[str, Any]:
  """Compare two matched benchmark bundles per workload and arm."""
  base_map: dict[tuple[str, str, str], dict[str, Any]] = {}
  for stage, wl, arm, data in _iter_arms(baseline):
    if parakeet_only and not arm.lower().startswith("parakeet"):
      continue
    base_map[(stage, wl, arm)] = data

  cand_map: dict[tuple[str, str, str], dict[str, Any]] = {}
  for stage, wl, arm, data in _iter_arms(candidate):
    if parakeet_only and not arm.lower().startswith("parakeet"):
      continue
    cand_map[(stage, wl, arm)] = data

  rows: list[dict[str, Any]] = []
  regressions: list[dict[str, Any]] = []
  base_compile_total_ms = 0.0
  cand_compile_total_ms = 0.0
  compile_pairs = 0

  for key in sorted(set(base_map) & set(cand_map)):
    stage, wl, arm = key
    b_arm, c_arm = base_map[key], cand_map[key]
    b_med, c_med = _median_ms(b_arm), _median_ms(c_arm)
    b_fc, c_fc = _first_call_s(b_arm), _first_call_s(c_arm)
    b_cmp, c_cmp = _compile_ms(b_arm), _compile_ms(c_arm)

    warm_delta_ms = (c_med - b_med) if (b_med is not None and c_med is not None) else None
    warm_delta_pct = (100.0 * warm_delta_ms / b_med) if (warm_delta_ms is not None and b_med) else None
    speedup = (b_med / c_med) if (b_med is not None and c_med) else None

    fc_delta_s = (c_fc - b_fc) if (b_fc is not None and c_fc is not None) else None
    fc_delta_pct = (100.0 * fc_delta_s / b_fc) if (fc_delta_s is not None and b_fc) else None

    cmp_delta_ms = (c_cmp - b_cmp) if (b_cmp is not None and c_cmp is not None) else None
    cmp_delta_pct = (100.0 * cmp_delta_ms / b_cmp) if (cmp_delta_ms is not None and b_cmp) else None
    if b_cmp is not None and c_cmp is not None:
      base_compile_total_ms += b_cmp
      cand_compile_total_ms += c_cmp
      compile_pairs += 1

    warm_saved_ms = (-warm_delta_ms) if warm_delta_ms is not None else None
    payback = payback_warm_calls(fc_delta_s, warm_saved_ms)

    entry = {
      "stage": stage,
      "workload": wl,
      "arm": arm,
      "baseline_median_ms": b_med,
      "candidate_median_ms": c_med,
      "warm_delta_ms": round(warm_delta_ms, 4) if warm_delta_ms is not None else None,
      "warm_delta_pct": round(warm_delta_pct, 2) if warm_delta_pct is not None else None,
      "speedup": round(speedup, 3) if speedup is not None else None,
      "baseline_first_call_s": b_fc,
      "candidate_first_call_s": c_fc,
      "first_call_delta_s": round(fc_delta_s, 4) if fc_delta_s is not None else None,
      "first_call_delta_pct": round(fc_delta_pct, 2) if fc_delta_pct is not None else None,
      "baseline_compile_ms": b_cmp,
      "candidate_compile_ms": c_cmp,
      "compile_delta_ms": round(cmp_delta_ms, 3) if cmp_delta_ms is not None else None,
      "compile_delta_pct": round(cmp_delta_pct, 2) if cmp_delta_pct is not None else None,
      "payback_warm_calls": payback,
    }
    rows.append(entry)
    if warm_delta_pct is not None and warm_delta_pct > regression_pct:
      regressions.append(entry)

  suite_compile_delta_ms = cand_compile_total_ms - base_compile_total_ms
  suite_compile_delta_pct = (100.0 * suite_compile_delta_ms / base_compile_total_ms) if base_compile_total_ms else None
  return {
    "matched_arms": len(rows),
    "only_in_baseline": len(set(base_map) - set(cand_map)),
    "only_in_candidate": len(set(cand_map) - set(base_map)),
    "regression_threshold_pct": regression_pct,
    "warm_regression_count": len(regressions),
    "suite_compile": {
      "matched_pairs": compile_pairs,
      "baseline_total_ms": round(base_compile_total_ms, 3),
      "candidate_total_ms": round(cand_compile_total_ms, 3),
      "delta_ms": round(suite_compile_delta_ms, 3),
      "delta_pct": round(suite_compile_delta_pct, 2) if suite_compile_delta_pct is not None else None,
    },
    "warm_regressions": regressions,
    "rows": rows,
  }


def format_markdown(report: dict[str, Any]) -> str:
  """Render a concise markdown comparison table."""
  sc = report["suite_compile"]
  lines = [
    f"Matched arms: **{report['matched_arms']}** | Warm regressions (>{report['regression_threshold_pct']}%): **{report['warm_regression_count']}**",
    (
      f"Total suite compile ({sc['matched_pairs']} matched arms): "
      f"{sc['baseline_total_ms']:,.1f} ms -> {sc['candidate_total_ms']:,.1f} ms "
      f"({sc['delta_ms']:+,.1f} ms" + (f", {sc['delta_pct']:+.2f}%" if sc["delta_pct"] is not None else "") + ")"
    ),
    "",
    "| Stage | Workload | Arm | Base (ms) | Cand (ms) | Delta (%) | First call delta (s) | Payback calls |",
    "|---|---|---|---:|---:|---:|---:|---:|",
  ]
  for r in report["rows"]:
    bm = "—" if r["baseline_median_ms"] is None else f"{r['baseline_median_ms']:,.3f}"
    cm = "—" if r["candidate_median_ms"] is None else f"{r['candidate_median_ms']:,.3f}"
    dp = "—" if r["warm_delta_pct"] is None else f"{r['warm_delta_pct']:+.1f}%"
    fc = "—" if r["first_call_delta_s"] is None else f"{r['first_call_delta_s']:+.3f}"
    pb = "—" if r["payback_warm_calls"] is None else str(r["payback_warm_calls"])
    lines.append(f"| `{r['stage']}` | `{r['workload']}` | {r['arm']} | {bm} | {cm} | {dp} | {fc} | {pb} |")
  return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("baseline", type=Path, help="Baseline suite JSON bundle")
  ap.add_argument("candidate", type=Path, help="Candidate suite JSON bundle")
  ap.add_argument("--parakeet-only", action="store_true", help="Compare only Parakeet arms")
  ap.add_argument("--regression-pct", type=float, default=5.0, help="Flag warm regressions above this percentage")
  ap.add_argument("--json", type=Path, default=None, help="Write structured comparison JSON")
  args = ap.parse_args(argv)

  base = json.loads(args.baseline.read_text(encoding="utf-8"))
  cand = json.loads(args.candidate.read_text(encoding="utf-8"))
  report = compare_bundles(base, cand, parakeet_only=args.parakeet_only, regression_pct=args.regression_pct)
  if args.json is not None:
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  print(format_markdown(report))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
