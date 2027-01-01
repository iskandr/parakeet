"""One Gauss-Seidel correction for the 3D Poisson equation on a unit grid.

Start the correction at zero with zero ghost cells. The negative Laplacian
uses centered differences in x and y and fourth-order differences in z.
After multiplying by 12 the diagonal is 78. The already updated neighbors
have weights 12, 12, 16 and -1. Return the far corner and its sensitivity
to a perturbation of the residual."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import make_scale_config, time_callable, write_json

SCALE_CONFIGS: dict[str, dict[str, int]] = {
  "default": {"m": 48, "n": 64, "k": 80},
  "suite": {"m": 96, "n": 128, "k": 128},
}


@par.jit
def sweep(x):
  def update(p, coord):
    return (12.0 * (x[coord] + p[0] + p[1]) + 16.0 * p[2] - p[3]) / 78.0

  return par.wavefront(update, x.shape, np.float32(0.0), offsets=((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 2)))


@par.jit
def sweep_jvp(x, dx):
  return par.jvp(sweep, (x,), (dx,))


@par.jit
def sweep_loop(x):
  m, n, k = x.shape
  table = np.full((m + 1, n + 1, k + 2), np.float32(0.0))
  for i in range(1, m + 1):
    for j in range(1, n + 1):
      for z in range(2, k + 2):
        table[i, j, z] = (
          np.float32(12) * (x[i - 1, j - 1, z - 2] + table[i - 1, j, z] + table[i, j - 1, z])
          + np.float32(16) * table[i, j, z - 1]
          - table[i, j, z - 2]
        ) / np.float32(78)
  return table[m, n, k + 1]


@par.jit
def sweep_loop_jvp(x, dx):
  return par.jvp(sweep_loop, (x,), (dx,))


def reference(x, boundary=0.0):
  table = np.empty(x.shape, dtype=np.float64)
  for i, j, k in np.ndindex(x.shape):
    a = table[i - 1, j, k] if i > 0 else boundary
    b = table[i, j - 1, k] if j > 0 else boundary
    c = table[i, j, k - 1] if k > 0 else boundary
    d = table[i, j, k - 2] if k > 1 else boundary
    table[i, j, k] = (x[i, j, k] + a + b + (4 * c / 3 - d / 12)) / 6.5
  return table[-1, -1, -1]


def run(device, threads, repeats, *, scale: str = "default"):
  import jax
  import jax.numpy as jnp

  cfg = make_scale_config(scale, SCALE_CONFIGS)
  shape = (cfg["m"], cfg["n"], cfg["k"])
  x = np.random.default_rng(116).normal(size=shape).astype("f")
  dx = np.random.default_rng(133).normal(size=x.shape).astype("f")
  expected = reference(x)
  expected_pair = (expected, reference(dx))

  def _to_pair(value):
    if isinstance(value, tuple):
      return tuple(float(v.detach().cpu().item() if hasattr(v, "detach") else v) for v in value)
    return np.asarray(value)

  def check_pair(value):
    np.testing.assert_allclose(_to_pair(value), expected_pair, rtol=1e-4, atol=1e-5)

  def check(value):
    val = float(value.detach().cpu().item() if hasattr(value, "detach") else value)
    np.testing.assert_allclose(val, expected, rtol=1e-4, atol=1e-5)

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
    pk_loop = time_parakeet(lambda: sweep_loop(inp), check)
    parakeet_jvp = time_parakeet(lambda: sweep_jvp(inp, dinp), check_pair)
    parakeet_loop_jvp = time_parakeet(lambda: sweep_loop_jvp(inp, dinp), check_pair)

  @jax.jit
  def alternative(grid):
    m, n, k = grid.shape
    j, z = jnp.indices((n, k))
    boundary = jnp.full((n, k), 0.0, grid.dtype)

    def plane(t, pair):
      prev2, prev = pair
      i = t - j - z
      a = jnp.where(i > 0, prev, 0.0)
      b = jnp.where(j > 0, jnp.roll(prev, 1, axis=0), 0.0)
      c = jnp.where(z > 0, jnp.roll(prev, 1, axis=1), 0.0)
      d = jnp.where(z > 1, jnp.roll(prev2, 2, axis=1), 0.0)
      return prev, (12.0 * (grid[jnp.clip(i, 0, m - 1), j, z] + a + b) + 16.0 * c - d) / 78.0

    _, last = jax.lax.fori_loop(0, m + n + k - 2, plane, (boundary, boundary))
    return last[-1, -1]

  arg = jax.block_until_ready(jax.device_put(x, jax.devices("gpu" if cuda else "cpu")[0]))
  alt = time_callable(lambda: jax.block_until_ready(alternative(arg)), repeats=repeats, check=check)

  @jax.jit
  def directional(grid, direction):
    return jax.jvp(alternative, (grid,), (direction,))

  direction = jax.block_until_ready(jax.device_put(dx, arg.device))
  alt_jvp = time_callable(lambda: jax.block_until_ready(directional(arg, direction)), repeats=repeats, check=check_pair)

  causal_arms = {"Parakeet": pk, "Parakeet (nested loop)": pk_loop, "JAX jit (rolling hyperplanes)": alt}
  jvp_arms = {
    "Parakeet": parakeet_jvp,
    "Parakeet (nested loop)": parakeet_loop_jvp,
    "JAX jit (rolling hyperplane JVP)": alt_jvp,
  }

  try:
    import torch

    if not cuda:
      torch.set_num_threads(threads)
    t_sync = torch.cuda.synchronize if cuda else None
    tx = torch.as_tensor(x, device=device)
    tdx = torch.as_tensor(dx, device=device)
    m_s, n_s, k_s = shape
    jj = torch.arange(n_s, device=device)[:, None].expand(n_s, k_s)
    zz = torch.arange(k_s, device=device)[None, :].expand(n_s, k_s)

    def _torch_plane(prev2, prev, grid, t: int, bnd: float):
      i_idx = t - jj - zz
      a = torch.where(i_idx > 0, prev, bnd)
      b = torch.where(jj > 0, torch.roll(prev, 1, dims=0), bnd)
      c = torch.where(zz > 0, torch.roll(prev, 1, dims=1), bnd)
      d = torch.where(zz > 1, torch.roll(prev2, 2, dims=1), bnd)
      return prev, (12.0 * (grid[i_idx.clamp(0, m_s - 1), jj, zz] + a + b) + 16.0 * c - d) / 78.0

    def _torch_sweep(grid, step_fn, bnd: float = 0.0):
      boundary = torch.full((n_s, k_s), bnd, dtype=grid.dtype, device=grid.device)
      prev2, prev = boundary, boundary
      for t in range(m_s + n_s + k_s - 2):
        prev2, prev = step_fn(prev2, prev, grid, t, bnd)
      return prev[-1, -1]

    causal_arms["PyTorch (rolling hyperplanes)"] = time_callable(
      lambda: _torch_sweep(tx, _torch_plane, 0.0), repeats=repeats, sync=t_sync, check=check
    )
    jvp_arms["PyTorch (rolling hyperplane JVP)"] = time_callable(
      lambda: (_torch_sweep(tx, _torch_plane, 0.0), _torch_sweep(tdx, _torch_plane, 0.0)),
      repeats=repeats,
      sync=t_sync,
      check=check_pair,
    )
  except ImportError:
    pass

  if not cuda:
    try:
      import numba

      numba.set_num_threads(threads)

      @numba.njit(parallel=True)
      def _nb_sweep(grid, bnd):
        m, n, k = grid.shape
        table = np.empty((m, n, k), dtype=np.float32)
        b_f = np.float32(bnd)
        for s in range(m + n + k - 2):
          i_lo = max(0, s - (n - 1) - (k - 1))
          i_hi = min(m - 1, s)
          for i in numba.prange(i_lo, i_hi + 1):
            rem = s - i
            j_lo = max(0, rem - (k - 1))
            j_hi = min(n - 1, rem)
            for j in range(j_lo, j_hi + 1):
              z = rem - j
              a = table[i - 1, j, z] if i > 0 else b_f
              b = table[i, j - 1, z] if j > 0 else b_f
              c = table[i, j, z - 1] if z > 0 else b_f
              d = table[i, j, z - 2] if z > 1 else b_f
              table[i, j, z] = (np.float32(12) * (grid[i, j, z] + a + b) + np.float32(16) * c - d) / np.float32(78)
        return table[m - 1, n - 1, k - 1]

      causal_arms["Numba (parallel wavefront)"] = time_callable(lambda: _nb_sweep(x, 0.0), repeats=repeats, check=check)
      jvp_arms["Numba (parallel wavefront JVP)"] = time_callable(
        lambda: (_nb_sweep(x, 0.0), _nb_sweep(dx, 0.0)), repeats=repeats, check=check_pair
      )
    except ImportError:
      pass

  dim_lbl = f"{shape[0]} × {shape[1]} × {shape[2]}"
  return {
    "workloads": {
      "jvp_3d": {
        "label": f"Poisson sweep and sensitivity ({dim_lbl})",
        "arms": jvp_arms,
      },
      "causal_3d": {
        "label": f"3D Poisson Gauss-Seidel sweep ({dim_lbl})",
        "arms": causal_arms,
      },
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
