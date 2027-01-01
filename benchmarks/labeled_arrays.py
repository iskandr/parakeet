"""Labeled geospatial differences with named-axis broadcasting and a latitude reduction."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import make_scale_config, time_callable, write_json

SCALE_CONFIGS: dict[str, dict[str, int]] = {
  "default": {"t1": 48, "lat1": 192, "lon1": 256, "t2": 96, "lat2": 128, "lon2": 96},
  "suite": {"t1": 192, "lat1": 512, "lon1": 512, "t2": 512, "lat2": 512, "lon2": 384},
}


def tendency(temperature, adjustment):
  return (temperature * adjustment).diff("time").mean("lat", skipna=False)


def climate_blocks(temperature):
  return temperature.sel(time=slice("2021-01-02", "2021-01-07")).coarsen(lat=4, lon=3).mean()


def climate_blocks_suite(temperature):
  return temperature.sel(time=slice("2021-01-02", "2021-02-02")).coarsen(lat=4, lon=3).mean()


@par.jit
def tendency_raw(temperature, adjustment):
  return np.mean(np.diff(temperature * adjustment.T[None, :, :], axis=0), axis=1)


@par.jit
def climate_blocks_raw(temperature, lo_t, hi_t):
  sub = temperature[lo_t:hi_t]
  nt = hi_t - lo_t
  ola = sub.shape[1] // 4
  olo = sub.shape[2] // 3

  def block_mean(ti, la, lo):
    acc = np.float32(0.0)
    cnt = np.int32(0)
    for dla in range(4):
      for dlo in range(3):
        v = sub[ti, la * 4 + dla, lo * 3 + dlo]
        if v == v:
          acc += v
          cnt += np.int32(1)
    return acc / np.float32(cnt) if cnt > np.int32(0) else np.float32(np.nan)

  return par.imap(block_mean, (nt, ola, olo))


def run(device, threads, repeats, *, scale: str = "default"):
  import xarray as xr

  cfg = make_scale_config(scale, SCALE_CONFIGS)
  rng = np.random.default_rng(149)
  t1, lat1, lon1 = cfg["t1"], cfg["lat1"], cfg["lon1"]
  x = rng.standard_normal((t1, lat1, lon1), dtype=np.float32)
  weights_np = rng.random((lon1, lat1), dtype=np.float32)
  ref = np.diff(x.astype("d") * weights_np.T, axis=0).mean(axis=1)
  cuda = device == "cuda"
  if cuda:
    import cupy as xp

    from parakeet.backends.cuda import CudaDevice
  else:
    xp = np
  field = xr.DataArray(xp.asarray(x), dims=("time", "lat", "lon"), name="temperature")
  weights = xr.DataArray(xp.asarray(weights_np), dims=("lon", "lat"), name="sensitivity")

  def check(value):
    if value.dims != ("time", "lon") or value.dtype != np.float32 or not isinstance(value.data, xp.ndarray):
      raise AssertionError("expected the original device and named dimensions")
    arr = value.data.get() if cuda else value.data
    np.testing.assert_allclose(arr, ref, rtol=3e-5, atol=2e-7)

  def check_arr(value):
    arr = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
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
  raw_x, raw_w = par.to_device((x, weights_np), backend="cuda") if cuda else (x, weights_np)

  def raw_tendency():
    if not cuda:
      return tendency_raw(raw_x, raw_w)
    dev = CudaDevice.get()
    before = dev.launches, dev.uploads, dev.downloads
    got = tendency_raw(raw_x, raw_w)
    if dev.launches <= before[0] or (dev.uploads, dev.downloads) != before[1:]:
      raise AssertionError("resident CUDA tendency kernel lost residency")
    return got

  with par.options(
    backend="cuda" if cuda else "multicore", device_threshold=1, num_threads=threads, device_fallback="error"
  ):
    arms = {
      "Parakeet (native xarray)": time_callable(pk, check=check, sync=sync, repeats=repeats),
      "Parakeet (resident arrays)": time_callable(
        raw_tendency, check=lambda v: check_arr(par.to_host(v)), sync=sync, repeats=repeats
      ),
      "xarray with CuPy" if cuda else "xarray with NumPy": time_callable(
        lambda: tendency(field, weights), check=check, sync=sync, repeats=repeats
      ),
    }

    t2, lat2, lon2 = cfg["t2"], cfg["lat2"], cfg["lon2"]
    x2 = rng.normal(size=(t2, lat2, lon2)).astype(np.float32)
    x2[::5, ::7, ::3] = np.nan
    dates = np.datetime64("2021-01-01T00", "h") + 3 * np.arange(len(x2))
    field2 = xr.DataArray(xp.asarray(x2), dims=("time", "lat", "lon"), coords={"time": dates}, name="temperature")
    end_excl = np.datetime64("2021-02-03") if scale == "suite" else np.datetime64("2021-01-08")
    blocks_fn = climate_blocks_suite if scale == "suite" else climate_blocks
    selected = (dates >= np.datetime64("2021-01-02")) & (dates < end_excl)
    sel_lo = int(np.flatnonzero(selected)[0])
    sel_hi = int(np.flatnonzero(selected)[-1]) + 1
    expected = np.nanmean(x2[selected].astype(np.float64).reshape(-1, lat2 // 4, 4, lon2 // 3, 3), axis=(2, 4))
    block_kernel = par.jit(blocks_fn)

    def blocks():
      before = CudaDevice.get().launches if cuda else 0
      result = block_kernel(field2)
      if cuda and CudaDevice.get().launches <= before:
        raise AssertionError("coarsening did not launch a CUDA kernel")
      return result

    def check_blocks(value):
      if value.dims != field2.dims or value.dtype != x2.dtype or not isinstance(value.data, xp.ndarray):
        raise AssertionError("coarsened result changed dimensions, dtype or device")
      np.testing.assert_array_equal(value.time.data, dates[selected])
      np.testing.assert_allclose(value.data.get() if cuda else value.data, expected, rtol=1e-5, atol=2e-7)

    def check_blocks_arr(value):
      arr = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
      np.testing.assert_allclose(arr, expected, rtol=1e-5, atol=2e-7)

    raw_x2 = par.to_device(x2, backend="cuda") if cuda else x2

    def blocks_raw():
      before = CudaDevice.get().launches if cuda else 0
      result = climate_blocks_raw(raw_x2, sel_lo, sel_hi)
      if cuda and CudaDevice.get().launches <= before:
        raise AssertionError("resident coarsening did not launch a CUDA kernel")
      return result

    block_arms = {
      "Parakeet (native xarray)": time_callable(blocks, check=check_blocks, sync=sync, repeats=repeats),
      "Parakeet (resident arrays)": time_callable(
        blocks_raw, check=lambda v: check_blocks_arr(par.to_host(v)), sync=sync, repeats=repeats
      ),
      "xarray with CuPy" if cuda else "xarray with NumPy": time_callable(
        lambda: blocks_fn(field2), check=check_blocks, sync=sync, repeats=repeats
      ),
    }

  try:
    import jax
    import jax.numpy as jnp

    jdev = jax.devices("gpu" if cuda else "cpu")[0]
    jx, jw = jax.device_put((x, weights_np), jdev)

    @jax.jit
    def _jx_tendency(temp, adj):
      return jnp.mean(jnp.diff(temp * adj.T[None, :, :], axis=0), axis=1)

    arms["JAX (jit)"] = time_callable(
      lambda: jax.block_until_ready(_jx_tendency(jx, jw)), repeats=repeats, check=check_arr
    )

    jx2 = jax.device_put(x2, jdev)

    @jax.jit
    def _jx_blocks(arr):
      sub = arr[sel_lo:sel_hi].reshape(-1, lat2 // 4, 4, lon2 // 3, 3)
      return jnp.nanmean(sub, axis=(2, 4))

    block_arms["JAX (jit)"] = time_callable(
      lambda: jax.block_until_ready(_jx_blocks(jx2)), repeats=repeats, check=check_blocks_arr
    )
  except ImportError:
    pass

  try:
    import torch

    if not cuda:
      torch.set_num_threads(threads)
    t_sync = torch.cuda.synchronize if cuda else None
    tx, tw = torch.as_tensor(x, device=device), torch.as_tensor(weights_np, device=device)

    def _tc_tendency(temp, adj):
      return torch.diff(temp * adj.T.unsqueeze(0), dim=0).mean(dim=1)

    arms["PyTorch (eager)"] = time_callable(lambda: _tc_tendency(tx, tw), repeats=repeats, sync=t_sync, check=check_arr)
    torch.compiler.reset()
    _tc_t_c = torch.compile(_tc_tendency)
    arms["PyTorch (torch.compile)"] = time_callable(
      lambda: _tc_t_c(tx, tw), repeats=repeats, sync=t_sync, check=check_arr
    )

    tx2 = torch.as_tensor(x2, device=device)

    def _tc_blocks(arr):
      sub = arr[sel_lo:sel_hi].reshape(-1, lat2 // 4, 4, lon2 // 3, 3)
      return torch.nanmean(sub, dim=(2, 4))

    block_arms["PyTorch (eager)"] = time_callable(
      lambda: _tc_blocks(tx2), repeats=repeats, sync=t_sync, check=check_blocks_arr
    )
    torch.compiler.reset()
    _tc_b_c = torch.compile(_tc_blocks)
    block_arms["PyTorch (torch.compile)"] = time_callable(
      lambda: _tc_b_c(tx2), repeats=repeats, sync=t_sync, check=check_blocks_arr
    )
  except ImportError:
    pass

  if not cuda:
    try:
      import numba

      numba.set_num_threads(threads)

      @numba.njit(parallel=True)
      def _nb_tendency(temp, adj):
        nt, nlat, nlon = temp.shape
        out = np.empty((nt - 1, nlon), dtype=np.float32)
        inv_lat = np.float32(1.0 / float(nlat))
        for ti in numba.prange(nt - 1):
          for lo in range(nlon):
            acc = np.float32(0.0)
            for la in range(nlat):
              w_v = adj[lo, la]
              acc += (temp[ti + 1, la, lo] - temp[ti, la, lo]) * w_v
            out[ti, lo] = acc * inv_lat
        return out

      arms["Numba (parallel)"] = time_callable(lambda: _nb_tendency(x, weights_np), repeats=repeats, check=check_arr)

      @numba.njit(parallel=True)
      def _nb_blocks(arr, lo_t, hi_t):
        nt = hi_t - lo_t
        ola = arr.shape[1] // 4
        olo = arr.shape[2] // 3
        out = np.empty((nt, ola, olo), dtype=np.float32)
        for ti in numba.prange(nt):
          t_src = lo_t + ti
          for la in range(ola):
            for lo in range(olo):
              acc = np.float32(0.0)
              cnt = 0
              for dla in range(4):
                for dlo in range(3):
                  v = arr[t_src, la * 4 + dla, lo * 3 + dlo]
                  if not np.isnan(v):
                    acc += v
                    cnt += 1
              out[ti, la, lo] = acc / np.float32(cnt) if cnt > 0 else np.float32(np.nan)
        return out

      block_arms["Numba (parallel)"] = time_callable(
        lambda: _nb_blocks(x2, sel_lo, sel_hi), repeats=repeats, check=check_blocks_arr
      )
    except ImportError:
      pass

  return {
    "workloads": {
      "tendency": {"label": f"Weighted temperature differences ({t1} × {lat1} × {lon1})", "arms": arms},
      "datetime_blocks": {
        "label": f"Datetime range and 4 × 3 spatial means ({t2} × {lat2} × {lon2})",
        "arms": block_arms,
      },
    }
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
  parser.add_argument("--scale", choices=tuple(SCALE_CONFIGS), default="default")
  parser.add_argument("--threads", type=int, required=True)
  parser.add_argument("--repeats", type=int, required=True)
  parser.add_argument("--json", type=Path, required=True)
  args = parser.parse_args()
  write_json(args.json, run(args.device, args.threads, args.repeats, scale=args.scale))
