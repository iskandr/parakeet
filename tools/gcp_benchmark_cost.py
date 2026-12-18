"""Estimate USD per sequential benchmark run on one GCP VM using supplied rates."""

from __future__ import annotations

import argparse
import json
import math


def estimate(
  runs: dict[str, float],
  *,
  vm_seconds: float,
  vm_usd_hour: float,
  disk_seconds: float,
  disk_gib: float,
  disk_usd_gib_hour: float,
  other_usd: float = 0,
) -> dict:
  """Allocate setup, idle time, storage and other charges equally across runs."""
  if not runs or any(not name or not math.isfinite(s) or s <= 0 for name, s in runs.items()):
    raise ValueError("Each run needs a name and a positive duration")
  inputs = (vm_seconds, vm_usd_hour, disk_seconds, disk_gib, disk_usd_gib_hour, other_usd)
  if not all(math.isfinite(n) and n >= 0 for n in inputs):
    raise ValueError("Durations, capacities and prices must be finite and nonnegative")
  elapsed = math.fsum(runs.values())
  if elapsed > vm_seconds and not math.isclose(elapsed, vm_seconds):
    raise ValueError("Sequential runs exceed VM uptime")

  # Compute Engine's one-minute minimum applies once per VM start.
  compute = max(vm_seconds, 60) * vm_usd_hour / 3600
  disk = disk_seconds * disk_gib * disk_usd_gib_hour / 3600
  total = compute + disk + other_usd
  share = (total - elapsed * vm_usd_hour / 3600) / len(runs)
  per_run = {}
  for name, seconds in runs.items():
    active = seconds * vm_usd_hour / 3600
    per_run[name] = {"seconds": seconds, "active_vm_usd": active, "estimated_usd": active + share}
  return {
    "vm_seconds": vm_seconds,
    "vm_usd_hour": vm_usd_hour,
    "disk_seconds": disk_seconds,
    "disk_gib": disk_gib,
    "disk_usd_gib_hour": disk_usd_gib_hour,
    "compute_usd": compute,
    "disk_usd": disk,
    "other_usd": other_usd,
    "estimated_total_usd": total,
    "runs": per_run,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--vm-seconds", type=float, required=True, help="VM uptime including setup and idle time")
  parser.add_argument("--vm-usd-hour", type=float, required=True, help="Hourly VM price including any GPU")
  parser.add_argument("--disk-seconds", type=float, required=True, help="Provisioned disk lifetime")
  parser.add_argument("--disk-gib", type=float, required=True)
  parser.add_argument("--disk-usd-gib-hour", type=float, required=True)
  parser.add_argument("--other-usd", type=float, default=0, help="Additional known charges for this VM")
  parser.add_argument("runs", nargs="+", metavar="NAME=SECONDS")
  args = vars(parser.parse_args())
  runs = {}
  try:
    for item in args.pop("runs"):
      name, sep, duration = item.partition("=")
      if not sep or name in runs:
        raise ValueError("Supply unique NAME=SECONDS pairs")
      runs[name] = float(duration)
    result = estimate(runs, **args)
  except ValueError as exc:
    parser.error(str(exc))
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()
