"""Shared timing, verification, and provenance helpers for Parakeet benchmarks."""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def git_sha(repo: Path | None = None) -> str:
  """Return the short HEAD commit SHA for provenance tracking."""
  root = repo or Path(__file__).resolve().parents[1]
  try:
    return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip()
  except Exception:  # noqa: BLE001
    return "unknown"


def median_iqr(samples_ms: list[float]) -> tuple[float, float]:
  """Return ``(median_ms, iqr_ms)`` from a non-empty list of latency samples."""
  s = sorted(float(x) for x in samples_ms)
  med = float(statistics.median(s))
  if len(s) >= 2:
    q = statistics.quantiles(s, n=4, method="inclusive")
    iqr = float(q[2] - q[0])
  else:
    iqr = 0.0
  return med, iqr


def time_first_call(fn: Callable[[], Any], sync: Callable[[Any], None] | None = None):
  """Time a synchronized call and report only compilation triggered by this call."""
  from parakeet import measure_compilation

  with measure_compilation() as compilation:
    t0 = time.perf_counter()
    out = fn()
    if sync is not None:
      sync(out)
    first_call_s = time.perf_counter() - t0
  return out, first_call_s, compilation


def _cpu_model_name() -> str:
  """Best-effort CPU model string for cross-machine provenance."""
  try:
    with open("/proc/cpuinfo", encoding="utf-8") as fh:
      for line in fh:
        if line.startswith("model name"):
          return line.split(":", 1)[1].strip()
  except OSError:
    pass
  if platform.system() == "Darwin":
    try:
      out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
      if out:
        return out
    except Exception:  # noqa: BLE001
      pass
  return platform.processor() or platform.machine()


def _detect_physical_cores() -> int | None:
  """Return physical core count when reliably detectable, else ``None``."""
  if platform.system() == "Darwin":
    try:
      val = int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True).strip())
      if val > 0:
        return val
    except Exception:  # noqa: BLE001
      return None
  try:
    pairs: set[tuple[str, str]] = set()
    phys_id = core_id = None
    with open("/proc/cpuinfo", encoding="utf-8") as fh:
      for line in fh:
        if line.startswith("physical id"):
          phys_id = line.split(":", 1)[1].strip()
        elif line.startswith("core id"):
          core_id = line.split(":", 1)[1].strip()
        elif not line.strip():
          if phys_id is not None and core_id is not None:
            pairs.add((phys_id, core_id))
          phys_id = core_id = None
    if phys_id is not None and core_id is not None:
      pairs.add((phys_id, core_id))
    if pairs:
      return len(pairs)
  except OSError:
    pass
  return None


def parakeet_only_mode() -> bool:
  """Return True when external comparators should be skipped (e.g. ``PARAKEET_BLAS=0`` pass)."""
  return os.environ.get("PARAKEET_BENCH_ONLY_PARAKEET", "").strip().lower() in ("1", "true", "yes")


def make_scale_config(scale: str, table: dict[str, dict[str, Any]]) -> dict[str, Any]:
  """Select a validated scale preset (typically ``default`` or ``suite``)."""
  if scale not in table:
    valid = ", ".join(sorted(table))
    raise ValueError(f"Unknown benchmark scale {scale!r}. Valid choices: {valid}")
  return dict(table[scale])


def time_callable(
  fn: Callable[[], Any],
  *,
  repeats: int = 5,
  warmup: int = 2,
  sync: Callable[[], None] | None = None,
  check: Callable[[Any], None] | None = None,
  min_window_s: float = 0.0,
  max_repeats: int = 100,
  cuda_device=None,
) -> dict[str, Any]:
  """Measure first-call (compile + run) time, verify accuracy, and record warmed replicates.

  Standardizes on 5 warmed calls for normal workloads. When the first call
  exceeds 2 s, extra untimed warmups are skipped; when the first warmed call
  exceeds 2 s (or 10 s), timed calls are capped at 2 (or 1) so slow straggler
  baselines do not stall the suite. When ``min_window_s > 0``, sub-millisecond
  workloads automatically collect additional samples up to ``max_repeats``.
  """

  # Measure device launches outside the timed interval. Compilation, output
  # validation and warmups can launch a different number of kernels.
  def launch_delta(before):
    count = cuda_device.launches - before
    if count <= 0:
      raise AssertionError("explicit CUDA call issued no kernel")
    return count

  launches = []
  if cuda_device is not None:
    before = cuda_device.launches
  out, first_call_s, compilation = time_first_call(fn, (lambda _: sync()) if sync is not None else None)
  if cuda_device is not None:
    launch_delta(before)
  if check is not None:
    check(out)
  if first_call_s <= 2.0:
    for _ in range(max(0, warmup - 1)):
      if cuda_device is not None:
        before = cuda_device.launches
      fn()
      if sync is not None:
        sync()
      if cuda_device is not None:
        launch_delta(before)
  samples_ms: list[float] = []
  elapsed_s = 0.0
  eff_window_s = float(min_window_s)
  if eff_window_s <= 0.0:
    env_win = os.environ.get("PARAKEET_BENCH_MIN_WINDOW_S", "").strip()
    if env_win:
      try:
        eff_window_s = max(0.0, float(env_win))
      except ValueError:
        eff_window_s = 0.0
  eff_repeats = max(1, int(repeats))
  limit = max(eff_repeats, max_repeats) if eff_window_s > 0.0 else eff_repeats
  while len(samples_ms) < eff_repeats or (eff_window_s > 0.0 and elapsed_s < eff_window_s and len(samples_ms) < limit):
    if cuda_device is not None:
      before = cuda_device.launches
    t1 = time.perf_counter()
    fn()
    if sync is not None:
      sync()
    dt = time.perf_counter() - t1
    if cuda_device is not None:
      launches.append(launch_delta(before))
    elapsed_s += dt
    samples_ms.append(round(dt * 1e3, 4))
    if len(samples_ms) == 1:
      if dt > 10.0:
        eff_repeats = 1
        eff_window_s = 0.0
      elif dt > 2.0:
        eff_repeats = min(eff_repeats, 2)
        eff_window_s = 0.0
  med, iqr = median_iqr(samples_ms)
  result = {
    "first_call_s": round(first_call_s, 4),
    "first_call_compilation": compilation,
    "median_ms": round(med, 4),
    "iqr_ms": round(iqr, 4),
    "samples_ms": samples_ms,
  }
  if cuda_device is not None:
    result.update(launches_per_sample=launches, launches_per_call=statistics.mean(launches))
  return result


def system_provenance(device: str = "cpu") -> dict[str, Any]:
  """Collect hardware, Python, git, and key package versions for JSON metadata."""
  import parakeet as par

  pkgs: dict[str, str] = {"parakeet": getattr(par, "__version__", "unknown")}
  for mod_name in (
    "numpy",
    "torch",
    "jax",
    "cupy",
    "numba",
    "scipy",
    "pandas",
    "pyarrow",
    "polars",
    "duckdb",
    "cudf",
    "triton",
    "xarray",
    "faiss",
    "pykeops",
    "sklearn",
    "xgboost",
    "lightgbm",
    "catboost",
    "biotite",
    "rdkit",
    "rapidfuzz",
    "edlib",
    "parasail",
  ):
    try:
      mod = __import__(mod_name)
      pkgs[mod_name] = str(getattr(mod, "__version__", "installed"))
    except Exception:  # noqa: BLE001
      pass
  info: dict[str, Any] = {
    "device": device,
    "git_sha": git_sha(),
    "timestamp_utc": datetime.now(UTC).isoformat(),
    "platform": platform.platform(),
    "machine": platform.machine(),
    "cpu_model": _cpu_model_name(),
    "python": platform.python_version(),
    "cpu_count": os.cpu_count() or 1,
    "packages": pkgs,
  }
  phys = _detect_physical_cores()
  if phys is not None:
    info["physical_cores"] = phys
  return info


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
  """Write formatted JSON output, creating parent directories if needed."""
  out = Path(path)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
  return out
