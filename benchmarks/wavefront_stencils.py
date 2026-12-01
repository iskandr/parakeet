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


@par.jit
def nested_sweep(x):
  table = np.empty_like(x)
  for i in range(x.shape[0]):
    for j in range(x.shape[1]):
      for k in range(x.shape[2]):
        a = table[i - 1, j, k] if i > 0 else 0.25
        b = table[i, j - 1, k] if j > 0 else 0.25
        c = table[i, j, k - 2] if k > 1 else 0.25
        table[i, j, k] = 0.4 * x[i, j, k] + 0.3 * a + 0.2 * b + 0.1 * c
  return table[-1, -1, -1]


@par.jit
def sweep_jvp(x, dx):
  return par.jvp(sweep, (x,), (dx,))


def reference(x, boundary=0.25):
  table = np.empty(x.shape, dtype=np.float64)
  for i, j, k in np.ndindex(x.shape):
    a = table[i - 1, j, k] if i > 0 else boundary
    b = table[i, j - 1, k] if j > 0 else boundary
    c = table[i, j, k - 2] if k > 1 else boundary
    table[i, j, k] = 0.4 * x[i, j, k] + 0.3 * a + 0.2 * b + 0.1 * c
  return table[-1, -1, -1]


def reference_gradient(shape):
  # Differentiate the scalar recurrence in reverse lexicographic order, using
  # a full float64 table independent of both compilers' rolling schedules.
  cotangent = np.zeros(shape, dtype=np.float64)
  cotangent[-1, -1, -1] = 1.0
  for i in reversed(range(shape[0])):
    for j in reversed(range(shape[1])):
      for k in reversed(range(shape[2])):
        g = cotangent[i, j, k]
        if i:
          cotangent[i - 1, j, k] += 0.3 * g
        if j:
          cotangent[i, j - 1, k] += 0.2 * g
        if k >= 2:
          cotangent[i, j, k - 2] += 0.1 * g
  return 0.4 * cotangent


def run(device, threads, repeats):
  import jax
  import jax.numpy as jnp

  x = np.random.default_rng(116).normal(size=(48, 64, 80)).astype("f")
  expected = reference(x)
  dx = np.random.default_rng(133).normal(size=x.shape).astype("f")
  expected_pair = (expected, reference(dx, boundary=0.0))

  def check_pair(value):
    np.testing.assert_allclose(np.asarray(value), expected_pair, rtol=1e-5, atol=1e-6)

  def check(value):
    np.testing.assert_allclose(float(value), expected, rtol=1e-5, atol=1e-6)

  expected_grad = reference_gradient(x.shape)

  def check_grad(value):
    np.testing.assert_allclose(np.asarray(value), expected_grad, rtol=1e-5, atol=1e-8)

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
    dinp = par.to_device(dx, backend="cuda") if cuda else dx

    def time_parakeet(fn, validate):
      launches = []

      def run_sample():
        before = CudaDevice.get().launches if cuda else 0
        result = fn()
        if cuda:
          launches.append(CudaDevice.get().launches - before)
          if launches[-1] <= 0:
            raise AssertionError("wavefront sample issued no CUDA kernel")
        return result

      stats = time_callable(run_sample, repeats=repeats, sync=sync, check=validate)
      if cuda:
        stats["launches_per_sample"] = launches[-repeats:]
        stats["launches_per_call"] = np.mean(launches[-repeats:]).item()
      return stats

    pk = time_parakeet(lambda: sweep(inp), check)
    pk_loops = time_parakeet(lambda: nested_sweep(inp), check)
    if "wf_ring" not in nested_sweep.specialize(inp).ir:
      raise AssertionError("nested stencil loops retained the full state table")
    gradient = par.grad(sweep.fn)
    pk_grad = time_parakeet(lambda: gradient(inp), check_grad)
    pk_jvp = time_parakeet(lambda: sweep_jvp(inp, dinp), check_pair)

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

  @jax.jit
  def directional(grid, direction):
    return jax.jvp(alternative, (grid,), (direction,))

  direction = jax.block_until_ready(jax.device_put(dx, arg.device))
  alt_jvp = time_callable(lambda: jax.block_until_ready(directional(arg, direction)), repeats=repeats, check=check_pair)
  transpose = jax.jit(jax.grad(alternative))
  alt_grad = time_callable(lambda: jax.block_until_ready(transpose(arg)), repeats=repeats, check=check_grad)
  return {
    "workloads": {
      "gradient_3d": {
        "label": "3D causal stencil input gradient (48 × 64 × 80)",
        "arms": {"Parakeet (checkpointed pullback)": pk_grad, "JAX jit (rolling hyperplane VJP)": alt_grad},
      },
      "jvp_3d": {
        "label": "3D causal stencil value and directional derivative (48 × 64 × 80)",
        "arms": {"Parakeet": pk_jvp, "JAX jit (rolling hyperplane JVP)": alt_jvp},
      },
      "causal_3d": {
        "label": "3D causal stencil (48 × 64 × 80)",
        "arms": {
          "Parakeet (explicit wavefront)": pk,
          "Parakeet (nested loops)": pk_loops,
          "JAX jit (rolling hyperplanes)": alt,
        },
      },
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
