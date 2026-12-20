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
  if len(s) >= 4:
    q = statistics.quantiles(s, n=4)
    iqr = float(q[2] - q[0])
  else:
    iqr = float(s[-1] - s[0]) if len(s) > 1 else 0.0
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


def time_callable(
  fn: Callable[[], Any],
  *,
  repeats: int = 11,
  warmup: int = 2,
  sync: Callable[[], None] | None = None,
  check: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
  """Measure first-call (compile + run) time, verify accuracy, and record warmed replicates."""
  out, first_call_s, compilation = time_first_call(fn, (lambda _: sync()) if sync is not None else None)
  if check is not None:
    check(out)
  for _ in range(max(0, warmup - 1)):
    fn()
    if sync is not None:
      sync()
  samples_ms: list[float] = []
  for _ in range(repeats):
    t1 = time.perf_counter()
    fn()
    if sync is not None:
      sync()
    samples_ms.append(round((time.perf_counter() - t1) * 1e3, 4))
  med, iqr = median_iqr(samples_ms)
  return {
    "first_call_s": round(first_call_s, 4),
    "first_call_compilation": compilation,
    "median_ms": round(med, 4),
    "iqr_ms": round(iqr, 4),
    "samples_ms": samples_ms,
  }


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
    "faiss",
    "pykeops",
    "sklearn",
    "xgboost",
    "lightgbm",
  ):
    try:
      mod = __import__(mod_name)
      pkgs[mod_name] = str(getattr(mod, "__version__", "installed"))
    except Exception:  # noqa: BLE001
      pass
  return {
    "device": device,
    "git_sha": git_sha(),
    "timestamp_utc": datetime.now(UTC).isoformat(),
    "platform": platform.platform(),
    "machine": platform.machine(),
    "python": platform.python_version(),
    "cpu_count": os.cpu_count() or 1,
    "packages": pkgs,
  }


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
  """Write formatted JSON output, creating parent directories if needed."""
  out = Path(path)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
  return out
