"""Verify benchmark failure visibility and cross-backend parity auditing."""

from __future__ import annotations

from benchmarks.__main__ import _row_failures, cross_backend_audit
from tools.render_release_benchmarks import render_failure_summary, status


def test_row_failures_never_hides_parakeet_or_backend_unavailable():
  payload = {
    "rows": [
      # Expected baseline OOM is NOT flagged as a failure
      {"task": "nn", "method": "cupy", "error": "OutOfMemoryError: out of memory"},
      {"task": "nn", "method": "numpy", "error": "MemoryError: would allocate 309 GB"},
      # Parakeet OOM or BackendUnavailable MUST be surfaced
      {"task": "nn", "method": "parakeet-numpy", "error": "BackendUnavailable: float64 unsupported on Metal"},
      {"task": "rbf", "method": "parakeet-par", "error": "OutOfMemoryError: unexpected scratch blowup"},
      # Comparator non-OOM error MUST be surfaced
      {"task": "causal", "method": "jax-jit", "error": "RuntimeError: XLA crash"},
    ]
  }
  found = list(_row_failures(payload))
  methods = {item["method"] for item in found}
  assert methods == {"parakeet-numpy", "parakeet-par", "jax-jit"}
  assert any("BackendUnavailable" in item["error"] for item in found)


def test_cross_backend_audit_surfaces_cpu_vs_gpu_gaps_and_errors():
  gpu = {
    "stages": {
      "array": {
        "rows": [
          {"task": "nn", "method": "parakeet-numpy", "samples_ms": [1.0], "median_ms": 1.0},
          {"task": "cce", "method": "parakeet-par", "error": "BackendUnavailable: dynamic alloc in GPU loop"},
        ]
      },
      "wavefront": {
        "workloads": {
          "dp_2d": {
            "arms": {
              "Parakeet (score-only)": {"samples_ms": [2.0], "median_ms": 2.0},
            }
          }
        }
      },
    }
  }
  cpu = {
    "stages": {
      "array": {
        "rows": [
          {"task": "nn", "method": "parakeet-numpy", "samples_ms": [5.0], "median_ms": 5.0},
          {"task": "cce", "method": "parakeet-par", "samples_ms": [8.0], "median_ms": 8.0},
        ]
      },
      "wavefront": {
        "workloads": {
          "dp_2d": {
            "arms": {
              "Parakeet (score-only)": {"samples_ms": [4.0], "median_ms": 4.0},
              "Parakeet (traceback)": {"samples_ms": [6.0], "median_ms": 6.0},
            }
          }
        }
      },
    }
  }

  audit = cross_backend_audit({"A100": gpu, "32-core CPU": cpu})
  # Must surface the GPU BackendUnavailable error explicitly
  assert len(audit["arm_failures"]) == 1
  assert audit["arm_failures"][0]["device"] == "A100"
  assert "BackendUnavailable" in audit["arm_failures"][0]["error"]

  # Must surface BOTH cross-backend gaps: cce failed on A100 AND dp_2d traceback missing on A100
  gaps = {
    (g["stage"], g["workload"], g["arm"], g["failed_or_missing_on"]): g["reason"] for g in audit["cross_backend_gaps"]
  }
  assert ("array", "cce", "parakeet-par", "A100") in gaps
  assert "BackendUnavailable" in gaps[("array", "cce", "parakeet-par", "A100")]
  assert ("wavefront", "dp_2d", "Parakeet (traceback)", "A100") in gaps
  assert "not run" in gaps[("wavefront", "dp_2d", "Parakeet (traceback)", "A100")]

  # Rendered status must preserve error message (never collapse to generic "Unsupported")
  rendered_err = status({"error": "BackendUnavailable: dynamic alloc in GPU loop"})
  assert "BackendUnavailable" in rendered_err
  assert "dynamic alloc in GPU loop" in rendered_err
  assert status({}, other_ran=True, is_parakeet=True) == "Not run on this backend"

  md = render_failure_summary([gpu, cpu])
  assert "BackendUnavailable" in md
  assert "Parakeet (traceback)" in md


def test_cross_backend_audit_ignores_single_tier_stages_and_diagnostic_arms():
  gpu = {
    "mode": "gpu",
    "stages": {
      "nanogpt": {
        "configs": {
          "small": {
            "parakeet_batched_fp32": {"samples_ms": [2.0], "median_ms": 2.0},
            "parakeet_batched_tf32": {"samples_ms": [1.8], "median_ms": 1.8},
          }
        }
      },
      "bio": {
        "workloads": {
          "bam_pileup_2m": {
            "arms": {"Parakeet (scatter_add)": {"samples_ms": [0.5], "median_ms": 0.5}},
          }
        }
      },
    },
  }
  cpu = {
    "mode": "cpu",
    "stages": {
      "nanogpt": {
        "configs": {
          "small": {
            "parakeet_batched_fp32": {"samples_ms": [20.0], "median_ms": 20.0},
          }
        }
      },
      "bio": {
        "workloads": {
          "bam_pileup_2m": {
            "arms": {
              "Parakeet (scatter_add)": {"samples_ms": [3.0], "median_ms": 3.0},
              "Parakeet (naive loop, 1T)": {"samples_ms": [50.0], "median_ms": 50.0},
              "Parakeet (cell list, multicore)": {"samples_ms": [4.0], "median_ms": 4.0},
            },
          }
        }
      },
      "shape_reuse": {
        "rows": [{"task": "nn", "method": "parakeet-numpy", "samples_ms": [1.0], "median_ms": 1.0}],
      },
    },
  }

  audit = cross_backend_audit({"A100": gpu, "32-core CPU": cpu})
  assert audit["arm_failures"] == []
  assert audit["cross_backend_gaps"] == []

  # A real workload missing all Parakeet arms on GPU MUST still be surfaced even for 1T arms.
  cpu["stages"]["bio"]["workloads"]["only_cpu"] = {
    "arms": {"Parakeet (naive loop, 1T)": {"samples_ms": [10.0], "median_ms": 10.0}},
  }
  audit2 = cross_backend_audit({"A100": gpu, "32-core CPU": cpu})
  assert any(g["workload"] == "only_cpu" and g["failed_or_missing_on"] == "A100" for g in audit2["cross_backend_gaps"])


def test_single_tier_audit_requires_measurements_and_valid_comparator_samples():
  good = {"samples_ms": [0.1], "median_ms": 0.1}
  for arms, reason in [
    ({}, "missing timed"),
    ({"Numba": good}, "missing timed"),
    ({"Parakeet": good, "Numba": {"samples_ms": []}}, "samples_ms"),
    ({"Parakeet": good, "Numba": {"samples_ms": [float("inf")]}}, "samples_ms"),
  ]:
    stages = {"cigar_walk": {"workloads": {"projection": {"arms": arms}}}}
    (failure,) = cross_backend_audit({"cpu": {"stages": stages}})["arm_failures"]
    assert failure["path"][:2] == ["cigar_walk", "projection"]
    assert failure["device"] == "cpu" and reason in failure["error"]


def test_strict_audit_rejects_failed_or_empty_stages():
  for bundle in (
    {"stages": {}},
    {"stages": {"trees": {"datasets": {}}}},
    {"stages": {"guide": {}}, "failures": {"bio": "worker failed"}},
  ):
    assert cross_backend_audit({"cpu": bundle})["arm_failures"]
