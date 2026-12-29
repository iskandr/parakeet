"""Correctness and CPU/CUDA-simulator parity tests for benchmarks/json_parsing.py (#750)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

import parakeet as par
from benchmarks.json_parsing import (
  json_structural_index,
  make_ndjson_bytes,
  make_nested_json_bytes,
  parse_ndjson_columns,
  parse_nested_json_array,
  run,
  structural_index_numpy,
)

_SKIP_NON_POSIX = pytest.mark.skipif(os.name != "posix", reason="POSIX C++ toolchain required for CUDA simulator")


def test_json_structural_index_edge_cases_and_numpy_parity():
  """Verify odd/even backslash runs, escaped quotes, and embedded braces match NumPy."""
  raw = ('[{"a":"x\\\\\\"y{z}","b":"end\\\\","c":[1,2,{"d":"q:r,s"}]},{"a":"\\\\\\\\\\"ok","b":"\\\\","c":[]}]').encode(
    "utf-8"
  )
  buf = np.frombuffer(raw, dtype=np.uint8).copy()
  ref_spos, ref_depth = structural_index_numpy(buf)
  with par.options(backend="multicore", num_threads=2):
    got_spos, got_depth = json_structural_index(buf)
  np.testing.assert_array_equal(got_spos, ref_spos)
  np.testing.assert_array_equal(got_depth, ref_depth)
  # Closing ']' must bring nesting depth back to 0.
  assert int(got_depth[-1]) == 0


def test_ndjson_and_nested_json_exact_parity_with_stdlib_json():
  nd_raw = make_ndjson_bytes(128)
  nd_buf = np.frombuffer(nd_raw, dtype=np.uint8).copy()
  with par.options(backend="multicore", num_threads=2):
    ids, lats, oks, hashes = parse_ndjson_columns(nd_buf)
  ref_recs = [json.loads(ln) for ln in nd_raw.splitlines()]
  assert len(ids) == len(ref_recs) == 128
  np.testing.assert_array_equal(ids, np.array([r["id"] for r in ref_recs], dtype=np.int64))
  np.testing.assert_allclose(lats, np.array([r["latency"] for r in ref_recs], dtype=np.float64), rtol=1e-12, atol=1e-12)
  np.testing.assert_array_equal(oks, np.array([r["ok"] for r in ref_recs], dtype=np.bool_))
  # Distinct event strings produce distinct non-zero FNV-1a hashes.
  assert len(set(hashes.tolist())) >= 4

  nest_raw = make_nested_json_bytes(96)
  nest_buf = np.frombuffer(nest_raw, dtype=np.uint8).copy()
  with par.options(backend="multicore", num_threads=2):
    uids, scores = parse_nested_json_array(nest_buf)
  ref_nest = json.loads(nest_raw)
  np.testing.assert_array_equal(uids, np.array([o["user"]["id"] for o in ref_nest], dtype=np.int64))
  np.testing.assert_allclose(scores, np.array([o["metrics"]["score"] for o in ref_nest], dtype=np.float64), rtol=1e-12)


@_SKIP_NON_POSIX
def test_json_parsing_cuda_simulator_parity(monkeypatch):
  """Same Python source compiles and runs cleanly under the CUDA simulator."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  def _reset():
    par.api._backends.pop("cuda", None)
    CudaDevice._instance = None

  _reset()
  nd_raw = make_ndjson_bytes(32)
  nd_buf = np.frombuffer(nd_raw, dtype=np.uint8).copy()
  nest_raw = make_nested_json_bytes(32)
  nest_buf = np.frombuffer(nest_raw, dtype=np.uint8).copy()

  ref_spos, ref_depth = structural_index_numpy(nest_buf)
  ref_recs = [json.loads(ln) for ln in nd_raw.splitlines()]
  ref_nest = json.loads(nest_raw)

  try:
    with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
      spos, depth = json_structural_index(nest_buf)
      ids, lats, oks, _ = parse_ndjson_columns(nd_buf)
      uids, scores = parse_nested_json_array(nest_buf)
    np.testing.assert_array_equal(np.asarray(spos), ref_spos)
    np.testing.assert_array_equal(np.asarray(depth), ref_depth)
    np.testing.assert_array_equal(np.asarray(ids), np.array([r["id"] for r in ref_recs], dtype=np.int64))
    np.testing.assert_allclose(
      np.asarray(lats), np.array([r["latency"] for r in ref_recs], dtype=np.float64), rtol=1e-12
    )
    np.testing.assert_array_equal(np.asarray(oks), np.array([r["ok"] for r in ref_recs], dtype=np.bool_))
    np.testing.assert_array_equal(np.asarray(uids), np.array([o["user"]["id"] for o in ref_nest], dtype=np.int64))
    np.testing.assert_allclose(
      np.asarray(scores), np.array([o["metrics"]["score"] for o in ref_nest], dtype=np.float64), rtol=1e-12
    )
  finally:
    _reset()


def test_json_parsing_benchmark_runner_tiny_cpu(monkeypatch):
  monkeypatch.setenv("PARAKEET_BENCH_PARAKEET_ONLY", "1")
  res = run("cpu", threads=2, repeats=1, scale="tiny")
  wls = res["workloads"]
  assert set(wls) == {"structural_index", "ndjson_columns", "nested_json"}
  for wkey, wdata in wls.items():
    pks = [k for k in wdata["arms"] if k.startswith("Parakeet")]
    assert len(pks) == 1, f"{wkey} missing Parakeet arm"
    arm = wdata["arms"][pks[0]]
    assert "error" not in arm and arm["median_ms"] > 0 and arm["mb_per_s"] > 0
