"""A three-dimensional causal sweep with one- and two-plane dependencies."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import time_callable, write_json


@par.jit
def sweep(x):
  def update(p, coord):
    return 0.4 * x[coord] + 0.3 * p[0] + 0.2 * p[1] + 0.1 * p[2]

  return par.wavefront(update, x.shape, np.float32(0.25), offsets=((1, 0, 0), (0, 1, 0), (0, 0, 2)))


def reference(x):
  table = np.empty(x.shape, dtype=np.float64)
  for i, j, k in np.ndindex(x.shape):
    a = table[i - 1, j, k] if i > 0 else 0.25
    b = table[i, j - 1, k] if j > 0 else 0.25
    c = table[i, j, k - 2] if k > 1 else 0.25
    table[i, j, k] = 0.4 * x[i, j, k] + 0.3 * a + 0.2 * b + 0.1 * c
  return table[-1, -1, -1]


def run(device, threads, repeats):
  import jax
  import jax.numpy as jnp

  x = np.random.default_rng(116).normal(size=(48, 64, 80)).astype("f")
  expected = reference(x)

  def check(value):
    np.testing.assert_allclose(float(value), expected, rtol=1e-5, atol=1e-6)

  cuda = device == "cuda"
  sync = None
  if cuda:
    import cupy

    from parakeet.backends.cuda import CudaDevice

    sync = cupy.cuda.runtime.deviceSynchronize
  with par.options(
    backend="cuda" if cuda else "multicore", num_threads=threads, device_fallback="error", device_threshold=1
  ):
    inp = par.to_device(x, backend="cuda") if cuda else x
    count = CudaDevice.get().launches if cuda else 0
    pk = time_callable(lambda: sweep(inp), repeats=repeats, sync=sync, check=check)
    if cuda:
      launches = CudaDevice.get().launches - count
      if launches < repeats + 2:
        raise AssertionError("expected a CUDA launch on every wavefront call")
      pk["launches_per_call"] = launches / (repeats + 2)

  @jax.jit
  def alternative(grid):
    m, n, k = grid.shape
    j, z = jnp.indices((n, k))
    boundary = jnp.full((n, k), 0.25, grid.dtype)

    def plane(t, pair):
      prev2, prev = pair
      i = t - j - z
      a = jnp.where(i > 0, prev, 0.25)
      b = jnp.where(j > 0, jnp.roll(prev, 1, axis=0), 0.25)
      c = jnp.where(z > 1, jnp.roll(prev2, 2, axis=1), 0.25)
      return prev, 0.4 * grid[jnp.clip(i, 0, m - 1), j, z] + 0.3 * a + 0.2 * b + 0.1 * c

    _, last = jax.lax.fori_loop(0, m + n + k - 2, plane, (boundary, boundary))
    return last[-1, -1]

  arg = jax.block_until_ready(jax.device_put(x, jax.devices("gpu" if cuda else "cpu")[0]))
  alt = time_callable(lambda: jax.block_until_ready(alternative(arg)), repeats=repeats, check=check)
  return {
    "workloads": {
      "causal_3d": {
        "label": "3D causal stencil (48 × 64 × 80)",
        "arms": {"Parakeet": pk, "JAX jit (rolling hyperplanes)": alt},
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
