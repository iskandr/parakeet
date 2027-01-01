"""Matched CPU and CUDA measurements for global index-network ordering."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import make_scale_config, time_callable, write_json

SCALE_CONFIGS: dict[str, dict[str, int]] = {
  "default": {
    "chain_w": 1024,
    "path_d0": 512,
    "path_d1": 256,
    "path_d2": 384,
    "proj_rows": 4096,
    "proj_in": 256,
    "pm_0": 31,
    "pm_1": 127,
    "pm_2": 129,
  },
  "suite": {
    "chain_w": 4096,
    "path_d0": 2048,
    "path_d1": 1024,
    "path_d2": 1536,
    "proj_rows": 32768,
    "proj_in": 512,
    "pm_0": 256,
    "pm_1": 512,
    "pm_2": 512,
  },
}


@par.jit
def chain(m, n, x, y, v):
  return m @ n @ x @ y @ v


@par.jit
def reachable(a, b, ends):
  return np.any(a[:, :, None] & b[None, :, :] & ends[None, None, :], axis=(1, 2))


@par.jit
def bottleneck(a, b, terminal):
  return np.min(np.maximum(np.maximum(a[:, :, None], b[None, :, :]), terminal[None, None, :]), axis=(1, 2))


@par.jit
def projections(x, a, b, c):
  return x @ a, x @ b, x @ c


def cases(scale: str = "default"):
  cfg = make_scale_config(scale, SCALE_CONFIGS)
  rng = np.random.default_rng(173)
  cw = cfg["chain_w"]
  # Propagate a terminal reward through four consecutive Markov transitions.
  matrices = tuple(rng.random((cw, cw), dtype=np.float32) for _ in range(4))
  for matrix in matrices:
    matrix /= matrix.sum(axis=1, keepdims=True)
  v = rng.standard_normal(cw).astype("f")
  expected = v.astype("d")
  for a in reversed(matrices):
    expected = a.astype("d") @ expected
  yield chain, f"Four-step expected reward ({cw:,} states)", (*matrices, v), expected
  dims = cfg["path_d0"], cfg["path_d1"], cfg["path_d2"]
  a, b = (rng.random(s) < 0.005 for s in (dims[:2], dims[1:]))
  z = rng.random(dims[2]) < 0.04
  yield (
    reachable,
    f"Two-hop paths to active destinations ({dims[0]:,} × {dims[1]:,} × {dims[2]:,})",
    (a, b, z),
    np.any(a & np.any(b & z, axis=1), axis=1),
  )
  a, b, z = (rng.integers(1, 1025, size=s, dtype="i") for s in (dims[:2], dims[1:], dims[2]))
  yield (
    bottleneck,
    f"Routes with the lowest peak delay ({dims[0]:,} × {dims[1]:,} × {dims[2]:,})",
    (a, b, z),
    np.minimum.reduce(np.maximum(a, np.minimum.reduce(np.maximum(b, z), axis=1)), axis=1),
  )
  p_in = cfg["proj_in"]
  p_rows = cfg["proj_rows"]
  widths = (p_in, p_in // 2, p_in // 2)
  weights = tuple(rng.normal(0, 1 / np.sqrt(p_in), size=(p_in, n)).astype("f") for n in widths)
  x = rng.normal(size=(p_rows, p_in)).astype("f")
  yield (
    projections,
    f"Grouped-query Q/K/V ({p_rows:,} tokens, widths {widths[0]}/{widths[1]}/{widths[2]})",
    (x, *weights),
    tuple(x @ w for w in weights),
  )


@par.jit
def projected_moments(a, b):
  return (a * b).sum(axis=(0, 1)), (b * b).sum(axis=(0, 1))


def _check_all(out, expected, *, exact: bool = False):
  pairs = zip(out, expected, strict=True) if isinstance(expected, tuple) else [(out, expected)]
  for got, ref in pairs:
    arr = got.detach().cpu().numpy() if hasattr(got, "detach") else np.asarray(got)
    if exact:
      np.testing.assert_array_equal(arr, ref)
    else:
      np.testing.assert_allclose(arr, ref, rtol=2e-4, atol=2e-5)


def measure_projected_moments(device, threads, repeats, *, scale: str = "default"):
  import jax

  cfg = make_scale_config(scale, SCALE_CONFIGS)
  cuda = device == "cuda"
  shape = (cfg["pm_0"], cfg["pm_1"], cfg["pm_2"])
  rng = np.random.default_rng(104)
  host = tuple(rng.integers(-8, 9, shape).astype(np.float32) / 16 for _ in range(2))
  a, b = (x.astype(np.float64) for x in host)
  expected = ((a * b).sum(axis=(0, 1)), (b * b).sum(axis=(0, 1)))

  def check(out):
    _check_all(out, expected, exact=True)

  sync = None
  if cuda:
    import cupy

    from parakeet.backends.cuda import CudaDevice

    gpu = CudaDevice.get()
    sync = cupy.cuda.runtime.deviceSynchronize
  inputs = tuple(par.to_device(x, backend="cuda") for x in host) if cuda else host
  arms = {}
  for mode in ("ptx", "nvrtc") if cuda else ("cpu",):
    launches = []
    with par.options(
      backend="cuda" if cuda else "multicore",
      num_threads=threads,
      device_threshold=1,
      device_fallback="error",
      cuda_compiler=mode if cuda else "nvrtc",
    ):

      def compute():
        before = gpu.launches if cuda else 0
        out = projected_moments(*inputs)
        if cuda:
          launches.append(gpu.launches - before)
          if launches[-1] <= 0:
            raise AssertionError("projected moment kernel did not launch on CUDA")
        return out

      if cuda:
        previous = gpu.driver.ptx_compiled_count, gpu.driver.nvrtc_compiled_count
      stats = time_callable(compute, repeats=repeats, sync=sync, check=check)
      if mode == "ptx":
        spec = projected_moments.specialize(*inputs)
        assert any(k.loop.column_reduce for k in spec.module.kernels)
        direct = gpu.driver.ptx_compiled_count - previous[0]
        if direct <= 0 or gpu.driver.nvrtc_compiled_count != previous[1]:
          raise AssertionError("expected direct PTX for the complete projected reduction")
        stats["ptx_kernels"] = direct
      elif mode == "nvrtc":
        native = gpu.driver.nvrtc_compiled_count - previous[1]
        if native <= 0 or gpu.driver.ptx_compiled_count != previous[0]:
          raise AssertionError("expected fresh NVRTC compilation for the projected reduction")
        stats["nvrtc_kernels"] = native
      if cuda:
        stats["launches_per_sample"] = launches[-repeats:]
      label = "Parakeet" if mode in ("ptx", "cpu") else "Parakeet (" + mode.upper() + ")"
      arms[label] = stats
  target = jax.devices("gpu" if cuda else "cpu")[0]
  args = jax.device_put(host, target)
  alternative = jax.jit(projected_moments.fn)
  arms["JAX jit"] = time_callable(lambda: jax.block_until_ready(alternative(*args)), repeats=repeats, check=check)
  try:
    import torch

    if not cuda:
      torch.set_num_threads(threads)
    t_sync = torch.cuda.synchronize if cuda else None
    targs = tuple(torch.as_tensor(x, device=device) for x in host)

    def _tc_pm(x, y):
      return (x * y).sum(dim=(0, 1)), (y * y).sum(dim=(0, 1))

    arms["PyTorch (eager)"] = time_callable(lambda: _tc_pm(*targs), repeats=repeats, sync=t_sync, check=check)
    torch.compiler.reset()
    _tc_pm_c = torch.compile(_tc_pm)
    arms["PyTorch (torch.compile)"] = time_callable(lambda: _tc_pm_c(*targs), repeats=repeats, sync=t_sync, check=check)
  except ImportError:
    pass
  if not cuda:
    try:
      import numba

      numba.set_num_threads(threads)

      @numba.njit(parallel=True)
      def _nb_pm(xa, xb):
        d0, d1, d2 = xa.shape
        out_ab = np.zeros(d2, dtype=np.float32)
        out_bb = np.zeros(d2, dtype=np.float32)
        for k in numba.prange(d2):
          sab = np.float32(0.0)
          sbb = np.float32(0.0)
          for i in range(d0):
            for j in range(d1):
              bv = xb[i, j, k]
              sab += xa[i, j, k] * bv
              sbb += bv * bv
          out_ab[k] = sab
          out_bb[k] = sbb
        return out_ab, out_bb

      arms["Numba (parallel)"] = time_callable(lambda: _nb_pm(*host), repeats=repeats, check=check)
    except ImportError:
      pass
  return {"label": f"Least-squares cross-products per feature ({shape[0]} × {shape[1]} × {shape[2]})", "arms": arms}


def run(device, threads, repeats, *, scale: str = "default"):
  import jax
  import jax.numpy as jnp

  cuda = device == "cuda"
  sync = None
  if cuda:
    import cupy

    from parakeet.backends.cuda import CudaDevice

    sync = cupy.cuda.runtime.deviceSynchronize
  target = jax.devices("gpu" if cuda else "cpu")[0]
  torch = None
  t_sync = None
  try:
    import torch as _torch

    if not cuda:
      _torch.set_num_threads(threads)
      torch = _torch
    elif _torch.cuda.is_available():
      _torch.set_float32_matmul_precision("highest")
      _torch.backends.cuda.matmul.allow_tf32 = False
      torch = _torch
      t_sync = _torch.cuda.synchronize
  except ImportError:
    pass
  numba = None
  if not cuda:
    try:
      import numba as _numba

      _numba.set_num_threads(threads)
      numba = _numba
    except ImportError:
      pass

  workloads = {}
  for fn, title, host, expected in cases(scale=scale):
    inputs = tuple(par.to_device(a, backend="cuda") for a in host) if cuda else host
    arms = {}

    def check(out, exp=expected):
      _check_all(out, exp)

    for planned in (True, False):
      label = "Parakeet (planned)" if planned else "Parakeet (source order)"
      if fn is projections:
        label = "Parakeet (shared tile)" if planned else "Parakeet (separate projections)"
      try:
        with par.options(
          backend="cuda" if cuda else "multicore",
          num_threads=threads,
          device_fallback="error",
          device_threshold=1,
          skip_transforms=()
          if planned
          else ("index network planning", "contraction reassociation", "shared-factor tiling"),
        ):
          before = CudaDevice.get().launches if cuda else 0
          result = time_callable(lambda f=fn, inp=inputs: f(*inp), repeats=repeats, sync=sync, check=check)
          if cuda:
            count = CudaDevice.get().launches - before
            if count == 0:
              raise AssertionError("expected a CUDA kernel launch")
            result["launches_per_call"] = count / (repeats + 2)
          arms[label] = result
      except Exception as exc:
        arms[label] = {"error": f"{type(exc).__name__}: {exc}"}
    args = jax.device_put(host, target)
    jax.block_until_ready(args)
    if fn is chain:
      run_jax = jax.jit(lambda a, b, c, d, v: a @ (b @ (c @ (d @ v))))
    elif fn is projections:
      run_jax = jax.jit(
        lambda x, a, b, c: jnp.split(
          x @ jnp.concatenate((a, b, c), axis=1), (a.shape[1], a.shape[1] + b.shape[1]), axis=1
        )
      )
    elif fn is reachable:
      run_jax = jax.jit(lambda a, b, z: jnp.any(a & jnp.any(b & z, axis=1), axis=1))
    else:
      run_jax = jax.jit(lambda a, b, z: jnp.min(jnp.maximum(a, jnp.min(jnp.maximum(b, z), axis=1)), axis=1))
    with jax.default_matmul_precision("highest"):
      arms["JAX jit (factored)"] = time_callable(
        lambda rf=run_jax, a=args: jax.block_until_ready(rf(*a)), repeats=repeats, check=check
      )

    if torch is not None:
      targs = tuple(torch.as_tensor(a, device=device) for a in host)
      if fn is chain:

        def run_tc(a, b, c, d, v):
          return a @ (b @ (c @ (d @ v)))
      elif fn is projections:
        split_sizes = (host[1].shape[1], host[2].shape[1], host[3].shape[1])

        def run_tc(x, a, b, c, ss=split_sizes):
          return torch.split(x @ torch.cat((a, b, c), dim=1), ss, dim=1)
      elif fn is reachable:

        def run_tc(a, b, z):
          return torch.any(a & torch.any(b & z, dim=1), dim=1)
      else:

        def run_tc(a, b, z):
          return torch.amin(torch.maximum(a, torch.amin(torch.maximum(b, z), dim=1)), dim=1)

      arms["PyTorch (factored)"] = time_callable(
        lambda rf=run_tc, ta=targs: rf(*ta), repeats=repeats, sync=t_sync, check=check
      )
      torch.compiler.reset()
      tc_comp = torch.compile(run_tc)
      arms["PyTorch (torch.compile)"] = time_callable(
        lambda rf=tc_comp, ta=targs: rf(*ta), repeats=repeats, sync=t_sync, check=check
      )

    if numba is not None:
      if fn is chain:

        @numba.njit
        def _nb_chain(m0, m1, m2, m3, vec):
          return m0 @ (m1 @ (m2 @ (m3 @ vec)))

        arms["Numba (factored)"] = time_callable(lambda h=host: _nb_chain(*h), repeats=repeats, check=check)
      elif fn is projections:

        @numba.njit
        def _nb_proj(x, a, b, c):
          return x @ a, x @ b, x @ c

        arms["Numba (factored)"] = time_callable(lambda h=host: _nb_proj(*h), repeats=repeats, check=check)
      elif fn is reachable:

        @numba.njit(parallel=True)
        def _nb_reach(a, b, z):
          d0, d1 = a.shape
          d2 = z.shape[0]
          mid = np.zeros(d1, dtype=np.bool_)
          for j in numba.prange(d1):
            hit = False
            for k in range(d2):
              if b[j, k] and z[k]:
                hit = True
                break
            mid[j] = hit
          out = np.zeros(d0, dtype=np.bool_)
          for i in numba.prange(d0):
            hit = False
            for j in range(d1):
              if a[i, j] and mid[j]:
                hit = True
                break
            out[i] = hit
          return out

        arms["Numba (parallel)"] = time_callable(lambda h=host: _nb_reach(*h), repeats=repeats, check=check)
      else:

        @numba.njit(parallel=True)
        def _nb_bottle(a, b, z):
          d0, d1 = a.shape
          d2 = z.shape[0]
          mid = np.empty(d1, dtype=np.int32)
          for j in numba.prange(d1):
            best = np.int32(2147483647)
            for k in range(d2):
              v = b[j, k] if b[j, k] > z[k] else z[k]
              if v < best:
                best = v
            mid[j] = best
          out = np.empty(d0, dtype=np.int32)
          for i in numba.prange(d0):
            best = np.int32(2147483647)
            for j in range(d1):
              v = a[i, j] if a[i, j] > mid[j] else mid[j]
              if v < best:
                best = v
            out[i] = best
          return out

        arms["Numba (parallel)"] = time_callable(lambda h=host: _nb_bottle(*h), repeats=repeats, check=check)

    workloads[fn.fn.__name__] = {"label": title, "arms": arms}
  workloads["projected_moments"] = measure_projected_moments(device, threads, repeats, scale=scale)
  return {"workloads": workloads}


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--device", choices=("cuda", "cpu"), required=True)
  ap.add_argument("--scale", choices=tuple(SCALE_CONFIGS), default="default")
  ap.add_argument("--threads", type=int, required=True)
  ap.add_argument("--repeats", type=int, required=True)
  ap.add_argument("--json", type=Path, required=True)
  args = ap.parse_args()
  write_json(args.json, run(args.device, args.threads, args.repeats, scale=args.scale))
