"""Build a deduplicated posting index and query it in one compiled call."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import make_scale_config, time_callable, write_json

SCALE_CONFIGS: dict[str, dict[str, int]] = {
  "default": {"groups": 1024, "width": 32, "entries": 32768, "queries": 16384},
  "suite": {"groups": 4096, "width": 32, "entries": 262144, "queries": 131072},
}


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


def run(device, threads, repeats, *, scale: str = "default"):
  cfg = make_scale_config(scale, SCALE_CONFIGS)
  rng = np.random.default_rng(147)
  groups, width = cfg["groups"], cfg["width"]
  keys = rng.integers(0, groups - 8, size=cfg["entries"], dtype=np.int64)
  values = rng.integers(0, width, size=keys.shape, dtype=np.int64)
  queries = rng.integers(0, groups, size=cfg["queries"], dtype=np.int64)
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

  def check(v):
    arr = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
    np.testing.assert_array_equal(arr, expected)

  def timed(fn, *, sync_fn=sync):
    return time_callable(fn, repeats=repeats, sync=sync_fn, check=check)

  with par.options(
    backend="cuda" if cuda else "multicore", device_threshold=1, device_fallback="error", num_threads=threads
  ):
    arms = {"Parakeet (typed postings)": timed(pk), ("CuPy" if cuda else "NumPy"): timed(ref)}

  try:
    import torch

    if not cuda:
      torch.set_num_threads(threads)
    t_sync = torch.cuda.synchronize if cuda else None

    def _tc_postings():
      t_k = torch.as_tensor(keys, device=device)
      t_v = torch.as_tensor(values, device=device)
      t_q = torch.as_tensor(queries, device=device)
      pairs = torch.unique(t_k * width + t_v)
      totals = torch.bincount(
        torch.div(pairs, width, rounding_mode="floor"),
        weights=(pairs % width).to(torch.float64),
        minlength=groups,
      )
      out = totals[t_q].to(torch.int64)
      return out.cpu().numpy() if cuda else out

    arms["PyTorch (unique + bincount)"] = timed(_tc_postings, sync_fn=t_sync)
  except ImportError:
    pass

  try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    jdev = jax.devices("gpu" if cuda else "cpu")[0]

    @jax.jit
    def _jx_postings(k_arr, v_arr, q_arr):
      pairs = jnp.sort(k_arr * width + v_arr)
      is_new = jnp.concatenate((jnp.ones(1, dtype=jnp.bool_), pairs[1:] != pairs[:-1]))
      vals = jnp.where(is_new, pairs % width, jnp.int64(0))
      totals = jax.ops.segment_sum(vals, pairs // width, num_segments=groups)
      return totals[q_arr]

    def _run_jx():
      jk, jv, jq = jax.device_put((keys, values, queries), jdev)
      out = jax.block_until_ready(_jx_postings(jk, jv, jq))
      return np.asarray(out)

    arms["JAX (jit sort + segment_sum)"] = timed(_run_jx, sync_fn=None)
  except ImportError:
    pass

  if not cuda:
    try:
      import numba

      numba.set_num_threads(threads)
      n_chunks = max(1, min(int(threads), 16))

      @numba.njit(parallel=True)
      def _nb_postings(k_arr, v_arr, q_arr, n_groups, n_width, chunks):
        n = len(k_arr)
        tables = np.zeros((chunks, n_groups, n_width), dtype=np.uint8)
        chunk_sz = (n + chunks - 1) // chunks
        for c in numba.prange(chunks):
          lo = c * chunk_sz
          hi = min(n, lo + chunk_sz)
          for i in range(lo, hi):
            tables[c, k_arr[i], v_arr[i]] = np.uint8(1)
        totals = np.zeros(n_groups, dtype=np.int64)
        for g in numba.prange(n_groups):
          acc = np.int64(0)
          for w in range(n_width):
            seen = np.uint8(0)
            for c in range(chunks):
              seen |= tables[c, g, w]
            if seen:
              acc += np.int64(w)
          totals[g] = acc
        out = np.empty(len(q_arr), dtype=np.int64)
        for i in numba.prange(len(q_arr)):
          out[i] = totals[q_arr[i]]
        return out

      arms["Numba (parallel)"] = timed(
        lambda: _nb_postings(keys, values, queries, groups, width, n_chunks), sync_fn=None
      )
    except ImportError:
      pass

  return {
    "workloads": {
      "postings": {
        "label": f"Posting index from host arrays ({cfg['entries']:,} entries × {cfg['queries']:,} queries)",
        "arms": arms,
      }
    }
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
  parser.add_argument("--scale", choices=tuple(SCALE_CONFIGS), default="default")
  parser.add_argument("--threads", type=int, required=True)
  parser.add_argument("--repeats", type=int, required=True)
  parser.add_argument("--json", type=Path, required=True)
  args = parser.parse_args()
  write_json(args.json, run(args.device, args.threads, args.repeats, scale=args.scale))
