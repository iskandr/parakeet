"""Two-level CSR pooling and its gradient with resident inputs on CPU and CUDA."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import make_scale_config, time_callable, write_json

SCALE_CONFIGS: dict[str, dict[str, int]] = {
  "default": {"n_batches": 4096, "n_features": 8},
  "suite": {"n_batches": 32768, "n_features": 16},
}


def pool(scores, groups, batches):
  return np.sum(par.nested_segmented_logsumexp(scores, groups, batches))


def pool_numpy(scores, groups, batches):
  seg_ends = groups[batches[1:]]
  ids = np.searchsorted(seg_ends, np.arange(scores.shape[0]), side="right")
  n_seg = batches.shape[0] - 1
  maxima = np.full((n_seg, scores.shape[1]), -np.inf, dtype=scores.dtype)
  np.maximum.at(maxima, ids, scores)
  masses = np.zeros((n_seg, scores.shape[1]), dtype=scores.dtype)
  np.add.at(masses, ids, np.exp(scores - maxima[ids]))
  return np.sum(maxima + np.log(masses))


def inputs(scale: str = "default"):
  cfg = make_scale_config(scale, SCALE_CONFIGS)
  rng = np.random.default_rng(583)
  batches = np.r_[0, np.cumsum(rng.integers(1, 9, size=cfg["n_batches"]))]
  groups = np.r_[0, np.cumsum(rng.integers(1, 13, size=batches[-1]))]
  scores = rng.normal(0, 5, size=(groups[-1], cfg["n_features"])).astype("f")
  return scores, groups, batches


def run(device, threads, repeats, *, scale: str = "default"):
  import jax
  import jax.numpy as jnp

  cfg = make_scale_config(scale, SCALE_CONFIGS)
  scores, groups, batches = inputs(scale=scale)
  edges = groups[batches]
  lse = np.logaddexp.reduceat(scores.astype("d"), edges[:-1], axis=0)
  expected_grad = np.exp(scores - np.repeat(lse, np.diff(edges), axis=0))

  def check(result):
    v0 = result[0].detach().cpu().numpy() if hasattr(result[0], "detach") else np.asarray(result[0])
    v1 = result[1].detach().cpu().numpy() if hasattr(result[1], "detach") else np.asarray(result[1])
    np.testing.assert_allclose(v0, lse.sum(), rtol=2e-5)
    np.testing.assert_allclose(v1, expected_grad, rtol=2e-5, atol=1e-7)

  def jax_pool(x, g, b):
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
  compiled_np = par.value_and_grad(pool_numpy)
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
    before_n = CudaDevice.get().launches if cuda else 0
    result_np = time_callable(lambda: compiled_np(*args), repeats=repeats, sync=sync, check=check)
    if cuda:
      count_n = CudaDevice.get().launches - before_n
      if count_n < repeats + 2:
        raise AssertionError("expected CUDA kernels on every NumPy pooling call")
      result_np["launches_per_call"] = count_n / (repeats + 2)

  arms = {"Parakeet": result, "Parakeet (NumPy np.maximum.at + np.add.at)": result_np}
  target = jax.devices("gpu" if cuda else "cpu")[0]
  jargs = jax.block_until_ready(jax.device_put(host, target))
  optimized = jax.jit(jax.value_and_grad(jax_pool))
  arms["JAX jit (sorted segment reductions)"] = time_callable(
    lambda: jax.block_until_ready(optimized(*jargs)), repeats=repeats, check=check
  )

  try:
    import torch

    if not cuda:
      torch.set_num_threads(threads)
    t_sync = torch.cuda.synchronize if cuda else None
    tx = torch.as_tensor(scores, device=device)
    tg = torch.as_tensor(groups, device=device)
    tb = torch.as_tensor(batches, device=device)
    n_seg = batches.shape[0] - 1
    n_feat = scores.shape[1]

    def _torch_pool_vg():
      x_var = tx.detach().requires_grad_(True)
      seg_ends = tg[tb[1:]]
      ids = torch.searchsorted(seg_ends, torch.arange(x_var.shape[0], device=device), right=True)
      idx2 = ids.unsqueeze(1).expand(-1, n_feat)
      maxima = torch.full((n_seg, n_feat), -float("inf"), dtype=x_var.dtype, device=device)
      maxima.scatter_reduce_(0, idx2, x_var.detach(), reduce="amax", include_self=True)
      masses = torch.zeros((n_seg, n_feat), dtype=x_var.dtype, device=device)
      masses.scatter_add_(0, idx2, torch.exp(x_var - maxima[ids]))
      loss = (maxima + torch.log(masses)).sum()
      (grad_x,) = torch.autograd.grad(loss, x_var)
      return loss.detach(), grad_x

    arms["PyTorch (scatter_reduce + autograd)"] = time_callable(
      _torch_pool_vg, repeats=repeats, sync=t_sync, check=check
    )
  except ImportError:
    pass

  if not cuda:
    try:
      import numba

      numba.set_num_threads(threads)

      @numba.njit(parallel=True)
      def _nb_pool_vg(x, g, b):
        n_b = len(b) - 1
        n_f = x.shape[1]
        grad = np.empty_like(x)
        totals = np.zeros(n_b, dtype=np.float64)
        for bi in numba.prange(n_b):
          lo = g[b[bi]]
          hi = g[b[bi + 1]]
          t_sum = 0.0
          for f in range(n_f):
            mx = x[lo, f]
            for r in range(lo + 1, hi):
              v = x[r, f]
              if v > mx:
                mx = v
            se = np.float32(0.0)
            for r in range(lo, hi):
              e = np.float32(np.exp(x[r, f] - mx))
              grad[r, f] = e
              se += e
            inv_se = np.float32(1.0) / se
            for r in range(lo, hi):
              grad[r, f] *= inv_se
            t_sum += float(mx) + np.log(float(se))
          totals[bi] = t_sum
        return np.float32(np.sum(totals)), grad

      arms["Numba (parallel)"] = time_callable(
        lambda: _nb_pool_vg(scores, groups, batches), repeats=repeats, check=check
      )
    except ImportError:
      pass

  return {
    "workloads": {
      "nested": {
        "label": f"Nested CSR log pooling and gradient ({cfg['n_batches']:,} groups × {cfg['n_features']} features)",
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
