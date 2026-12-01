"""Labeled geospatial differences with named-axis broadcasting and a latitude reduction."""

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import time_callable, write_json


def tendency(temperature, adjustment):
  return (temperature * adjustment).diff("time").mean("lat", skipna=False)


def run(device, threads, repeats):
  import xarray as xr

  rng = np.random.default_rng(149)
  x = rng.standard_normal((48, 192, 256), dtype=np.float32)
  weights = rng.random((256, 192), dtype=np.float32)
  ref = np.diff(x.astype("d") * weights.T, axis=0).mean(axis=1)
  cuda = device == "cuda"
  if cuda:
    import cupy as xp

    from parakeet.backends.cuda import CudaDevice
  else:
    xp = np
  field = xr.DataArray(xp.asarray(x), dims=("time", "lat", "lon"), name="temperature")
  weights = xr.DataArray(xp.asarray(weights), dims=("lon", "lat"), name="sensitivity")

  def check(value):
    if value.dims != ("time", "lon") or value.dtype != np.float32 or not isinstance(value.data, xp.ndarray):
      raise AssertionError("expected the original device and named dimensions")
    arr = value.data.get() if cuda else value.data
    np.testing.assert_allclose(arr, ref, rtol=3e-5, atol=2e-7)

  compiled = par.jit(tendency)

  def pk():
    if not cuda:
      return compiled(field, weights)
    dev = CudaDevice.get()
    before = dev.launches, dev.uploads, dev.downloads
    got = compiled(field, weights)
    if dev.launches <= before[0] or (dev.uploads, dev.downloads) != before[1:]:
      raise AssertionError("labeled CUDA kernel lost residency")
    return got

  sync = xp.cuda.get_current_stream().synchronize if cuda else None
  with par.options(
    backend="cuda" if cuda else "multicore", device_threshold=1, num_threads=threads, device_fallback="error"
  ):
    arms = {
      name: time_callable(f, check=check, sync=sync, repeats=repeats)
      for name, f in (
        ("Parakeet (native xarray)", pk),
        ("xarray with CuPy" if cuda else "xarray with NumPy", lambda: tendency(field, weights)),
      )
    }
  return {"workloads": {"tendency": {"label": "Weighted temperature differences (48 × 192 × 256)", "arms": arms}}}


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
  parser.add_argument("--threads", type=int, required=True)
  parser.add_argument("--repeats", type=int, required=True)
  parser.add_argument("--json", type=Path, required=True)
  args = parser.parse_args()
  write_json(args.json, run(args.device, args.threads, args.repeats))
