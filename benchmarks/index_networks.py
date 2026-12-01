"""Matched CPU and CUDA measurements for global index-network ordering."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import time_callable, write_json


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


def cases():
  rng = np.random.default_rng(173)
  matrices = tuple(rng.normal(0, 1 / 32, size=(1024, 1024)).astype("f") for _ in range(4))
  v = rng.standard_normal(1024).astype("f")
  expected = v.astype("d")
  for a in reversed(matrices):
    expected = a.astype("d") @ expected
  yield chain, "Four matrix factors and one vector (width 1,024)", (*matrices, v), expected
  dims = 512, 256, 384
  a, b, z = (rng.random(s) < 0.005 for s in (dims[:2], dims[1:], dims[2]))
  yield reachable, "Boolean reachability (512 × 256 × 384)", (a, b, z), np.any(a & np.any(b & z, axis=1), axis=1)
  a, b, z = (rng.integers(-1024, 1024, size=s, dtype="i") for s in (dims[:2], dims[1:], dims[2]))
  yield (
    bottleneck,
    "Minimum bottleneck cost (512 × 256 × 384)",
    (a, b, z),
    np.minimum.reduce(np.maximum(a, np.minimum.reduce(np.maximum(b, z), axis=1)), axis=1),
  )
  weights = tuple(rng.normal(0, 1 / 16, size=(256, n)).astype("f") for n in (256, 193, 128))
  x = rng.normal(size=(4096, 256)).astype("f")
  yield (
    projections,
    "Shared input projections (4,096 rows, widths 256 / 193 / 128)",
    (x, *weights),
    tuple(x @ w for w in weights),
  )


@par.jit
def projected_moments(a, b):
  return (a * b).sum(axis=(0, 1)), (b * b).sum(axis=(0, 1))


def measure_projected_moments(device, threads, repeats):
  import jax

  cuda = device == "cuda"
  rng = np.random.default_rng(104)
  host = tuple(rng.integers(-8, 9, (31, 127, 129)).astype(np.float32) / 16 for _ in range(2))
  a, b = (x.astype(np.float64) for x in host)
  expected = ((a * b).sum(axis=(0, 1)), (b * b).sum(axis=(0, 1)))

  def check(out):
    for observed, reference in zip(out, expected, strict=True):
      np.testing.assert_array_equal(np.asarray(observed), reference)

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
      arms["Parakeet (" + mode.upper() + ")"] = stats
  target = jax.devices("gpu" if cuda else "cpu")[0]
  args = jax.device_put(host, target)
  alternative = jax.jit(projected_moments.fn)
  arms["JAX jit"] = time_callable(lambda: jax.block_until_ready(alternative(*args)), repeats=repeats, check=check)
  return {"label": "Two projected moments (31 × 127 × 129)", "arms": arms}


def measure_typed_recurrence(device, threads, repeats):
  import jax

  import parakeet.dsl as dsl

  matrix = dsl.TensorSpec((256, 64))
  weights = dsl.TensorSpec((64, 64))

  @dsl.program(matrix, weights)
  def recurrent(x, w):
    return dsl.for_loop(6, lambda i, state, projection: (state @ projection + 0.125).tanh(), x, w)

  rng = np.random.default_rng(34)
  x = rng.normal(size=matrix.shape).astype(np.float32)
  w = rng.normal(0, 0.125, size=weights.shape).astype(np.float32)
  ref = x.astype(np.float64)
  for _ in range(6):
    ref = np.tanh(ref @ w.astype(np.float64) + 0.125)

  def check(out):
    np.testing.assert_allclose(np.asarray(out), ref, rtol=1e-4, atol=2e-6)

  cuda = device == "cuda"
  sync = None
  if cuda:
    import cupy

    from parakeet.backends.cuda import CudaDevice

    gpu = CudaDevice.get()
    sync = cupy.cuda.runtime.deviceSynchronize
  inputs = tuple(par.to_device(a, backend="cuda") for a in (x, w)) if cuda else (x, w)
  counts = []

  def native():
    before = gpu.launches if cuda else 0
    out = recurrent(*inputs)
    if cuda:
      counts.append(gpu.launches - before)
      if counts[-1] <= 0:
        raise AssertionError("typed recurrence issued no CUDA launches")
    return out

  with par.options(
    backend="cuda" if cuda else "multicore", num_threads=threads, device_threshold=1, device_fallback="error"
  ):
    pk = time_callable(native, repeats=repeats, sync=sync, check=check)
  if cuda:
    pk["launches_per_sample"] = counts[-repeats:]
  target = jax.devices("gpu" if cuda else "cpu")[0]
  args = jax.device_put((x, w), target)
  alt = time_callable(lambda: recurrent(*args, backend="stablehlo").block_until_ready(), repeats=repeats, check=check)
  hlo = recurrent.stablehlo()
  if not all(op in hlo for op in ("stablehlo.while", "stablehlo.dot_general", "stablehlo.tanh")):
    raise AssertionError("exported recurrence is missing its loop, contraction or nonlinear operation")
  return {
    "label": "Typed recurrent projection (6 steps, 256 × 64)",
    "arms": {"Parakeet (native)": pk, "StableHLO (JAX PJRT)": alt},
  }


def run(device, threads, repeats):
  import jax
  import jax.numpy as jnp

  cuda = device == "cuda"
  sync = None
  if cuda:
    import cupy

    from parakeet.backends.cuda import CudaDevice

    sync = cupy.cuda.runtime.deviceSynchronize
  target = jax.devices("gpu" if cuda else "cpu")[0]
  workloads = {}
  for fn, title, host, expected in cases():
    inputs = tuple(par.to_device(a, backend="cuda") for a in host) if cuda else host
    arms = {}

    def check(out):
      pairs = zip(out, expected, strict=True) if isinstance(expected, tuple) else [(out, expected)]
      for got, ref in pairs:
        np.testing.assert_allclose(np.asarray(got), ref, rtol=2e-4, atol=2e-5)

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
          result = time_callable(lambda: fn(*inputs), repeats=repeats, sync=sync, check=check)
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
        lambda: jax.block_until_ready(run_jax(*args)), repeats=repeats, check=check
      )
    workloads[fn.fn.__name__] = {"label": title, "arms": arms}
  workloads["typed_recurrence"] = measure_typed_recurrence(device, threads, repeats)
  workloads["projected_moments"] = measure_projected_moments(device, threads, repeats)
  return {"workloads": workloads}


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--device", choices=("cuda", "cpu"), required=True)
  ap.add_argument("--threads", type=int, required=True)
  ap.add_argument("--repeats", type=int, required=True)
  ap.add_argument("--json", type=Path, required=True)
  args = ap.parse_args()
  write_json(args.json, run(args.device, args.threads, args.repeats))
