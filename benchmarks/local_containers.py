"""Build a deduplicated posting index and query it in one compiled call."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import time_callable, write_json


@par.jit
def grouped_queries(keys, values, queries):
  postings = defaultdict(set)
  for i in range(len(keys)):
    postings[keys[i]].add(values[i])
  return par.map(lambda key: np.sum(postings.get(key, ())), queries)


def vectorized(xp, keys, values, queries, width, groups):
  pairs = xp.unique(keys * width + values)
  totals = xp.bincount(pairs // width, weights=pairs % width, minlength=groups)
  return totals[queries].astype(xp.int64)


def run(device, threads, repeats):
  rng = np.random.default_rng(147)
  groups, width = 1024, 32
  keys = rng.integers(0, groups - 8, size=32768, dtype=np.int64)
  values = rng.integers(0, width, size=keys.shape, dtype=np.int64)
  queries = rng.integers(0, groups, size=16384, dtype=np.int64)
  postings = defaultdict(set)
  for key, item in zip(keys, values, strict=True):
    postings[key].add(item)
  expected = np.array([sum(postings.get(k, ())) for k in queries], dtype=np.int64)
  cuda = device == "cuda"
  if cuda:
    import cupy as xp

    from parakeet.backends.cuda import CudaDevice

    sync = xp.cuda.runtime.deviceSynchronize
  else:
    xp, sync = np, None

  def pk():
    before = CudaDevice.get().launches if cuda else 0
    result = grouped_queries(keys, values, queries)
    if cuda and CudaDevice.get().launches <= before:
      raise AssertionError("compiled grouped lookup did not launch a CUDA kernel")
    return np.asarray(result)

  def ref():
    result = vectorized(xp, xp.asarray(keys), xp.asarray(values), xp.asarray(queries), width, groups)
    return xp.asnumpy(result) if cuda else result

  def timed(fn):
    return time_callable(fn, repeats=repeats, sync=sync, check=lambda v: np.testing.assert_array_equal(v, expected))

  with par.options(
    backend="cuda" if cuda else "multicore", device_threshold=1, device_fallback="error", num_threads=threads
  ):
    arms = {"Parakeet (typed postings)": timed(pk), ("CuPy" if cuda else "NumPy"): timed(ref)}
  return {
    "workloads": {
      "postings": {"label": "Posting index from host arrays (32,768 entries × 16,384 queries)", "arms": arms}
    }
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
  parser.add_argument("--threads", type=int, required=True)
  parser.add_argument("--repeats", type=int, required=True)
  parser.add_argument("--json", type=Path, required=True)
  args = parser.parse_args()
  write_json(args.json, run(args.device, args.threads, args.repeats))
