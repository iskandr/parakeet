"""Two-level CSR pooling and its gradient with resident inputs on CPU and CUDA."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import time_callable, write_json


def pool(scores, groups, batches):
  return np.sum(par.nested_segmented_logsumexp(scores, groups, batches))


def inputs():
  rng = np.random.default_rng(583)
  batches = np.r_[0, np.cumsum(rng.integers(1, 9, size=4096))]
  groups = np.r_[0, np.cumsum(rng.integers(1, 13, size=batches[-1]))]
  scores = rng.normal(0, 5, size=(groups[-1], 8)).astype("f")
  return scores, groups, batches


def run(device, threads, repeats):
  import jax
  import jax.numpy as jnp

  scores, groups, batches = inputs()
  edges = groups[batches]
  lse = np.logaddexp.reduceat(scores.astype("d"), edges[:-1], axis=0)
  expected_grad = np.exp(scores - np.repeat(lse, np.diff(edges), axis=0))

  def check(result):
    np.testing.assert_allclose(np.asarray(result[0]), lse.sum(), rtol=2e-5)
    np.testing.assert_allclose(np.asarray(result[1]), expected_grad, rtol=2e-5, atol=1e-7)

  def jax_pool(x, g, b):
    # Sorted segment IDs let XLA use its segmented scatter reductions.
    count = b.shape[0] - 1
    ids = jnp.searchsorted(g[b[1:]], jnp.arange(x.shape[0]), side="right")
    maxima = jax.lax.stop_gradient(jax.ops.segment_max(x, ids, count, indices_are_sorted=True))
    masses = jax.ops.segment_sum(jnp.exp(x - maxima[ids]), ids, count, indices_are_sorted=True)
    return jnp.sum(maxima + jnp.log(masses))

  cuda = device == "cuda"
  host = scores, groups, batches
  sync = None
  if cuda:
    import cupy

    from parakeet.backends.cuda import CudaDevice

    sync = cupy.cuda.runtime.deviceSynchronize
  compiled = par.value_and_grad(pool)
  with par.options(
    backend="cuda" if cuda else "multicore", num_threads=threads, device_threshold=1, device_fallback="error"
  ):
    args = tuple(par.to_device(x, backend="cuda") for x in host) if cuda else host
    before = CudaDevice.get().launches if cuda else 0
    result = time_callable(lambda: compiled(*args), repeats=repeats, sync=sync, check=check)
    if cuda:
      count = CudaDevice.get().launches - before
      if count < repeats + 2:
        raise AssertionError("expected CUDA kernels on every pooling call")
      result["launches_per_call"] = count / (repeats + 2)

  target = jax.devices("gpu" if cuda else "cpu")[0]
  args = jax.block_until_ready(jax.device_put(host, target))
  optimized = jax.jit(jax.value_and_grad(jax_pool))
  jax_result = time_callable(lambda: jax.block_until_ready(optimized(*args)), repeats=repeats, check=check)
  return {
    "workloads": {
      "nested": {
        "label": "Nested CSR log pooling and gradient (4,096 groups × 8 features)",
        "arms": {"Parakeet": result, "JAX jit (sorted segment reductions)": jax_result},
      }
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
