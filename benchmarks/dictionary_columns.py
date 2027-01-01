"""Select orders in transit or awaiting pickup from nullable status columns."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import make_scale_config, time_callable, write_json

SCALE_CONFIGS: dict[str, dict[str, int]] = {
  "default": {"n_rows": 1_000_000},
  "suite": {"n_rows": 64_000_000},
}


@par.jit
def matches(column):
  return (column == "shipped") | (column == "pickup")


def run(device, threads, repeats, *, scale: str = "default"):
  import jax
  import jax.numpy as jnp
  import pandas as pd
  import pyarrow as pa
  import pyarrow.compute as pc

  cfg = make_scale_config(scale, SCALE_CONFIGS)
  n_rows = cfg["n_rows"]
  labels = ("placed", "shipped", "cancelled", "pickup")
  codes = np.random.default_rng(165).integers(-1, len(labels), size=n_rows, dtype=np.int8)
  valid = codes >= 0
  expected = np.isin(codes, [labels.index("shipped"), labels.index("pickup")])
  categorical = pd.Categorical.from_codes(codes, categories=labels)
  arrow = pa.DictionaryArray.from_arrays(pa.array(codes, mask=~valid), pa.array(labels))
  static = par.EncodedArray(codes, labels, valid, "u")

  def check(result):
    if hasattr(result, "detach"):
      arr = result.detach().cpu().numpy()
    elif hasattr(result, "to_numpy"):
      arr = np.asarray(result.to_numpy(zero_copy_only=False) if isinstance(result, pa.Array) else result.to_numpy())
    else:
      arr = np.asarray(result)
    np.testing.assert_array_equal(arr, expected)

  cuda = device == "cuda"
  sync = None
  if cuda:
    from cupy.cuda.runtime import deviceSynchronize

    from parakeet.backends.cuda import CudaDevice

    sync = deviceSynchronize
  with par.options(
    backend="cuda" if cuda else "multicore", num_threads=threads, device_threshold=1, device_fallback="error"
  ):
    resident = par.to_device(static, backend="cuda") if cuda else static

    def measure(column):
      def once():
        before = CudaDevice.get().launches if cuda else 0
        out = matches(column)
        if cuda and CudaDevice.get().launches <= before:
          raise AssertionError("dictionary comparison did not launch a CUDA kernel")
        return out

      return time_callable(once, repeats=repeats, sync=sync, check=check)

    native = {"Parakeet (pandas Categorical input)": measure(categorical), "Parakeet (Arrow input)": measure(arrow)}
    packed = {"Parakeet (static dictionary)": measure(resident)}
  if not cuda:
    native["pandas Categorical"] = time_callable(
      lambda: (categorical == "shipped") | (categorical == "pickup"), repeats=repeats, check=check
    )
    native["PyArrow (compute)"] = time_callable(
      lambda: pc.fill_null(pc.or_(pc.equal(arrow, "shipped"), pc.equal(arrow, "pickup")), False),
      repeats=repeats,
      check=check,
    )
    try:
      import polars as pl

      pl_cat = pl.from_arrow(arrow)
      native["Polars (Categorical)"] = time_callable(
        lambda: ((pl_cat == "shipped") | (pl_cat == "pickup")).fill_null(False), repeats=repeats, check=check
      )
    except ImportError:
      pass
  else:
    try:
      import cudf

      g_cat = cudf.Series(categorical)
      native["cuDF (GPU Categorical)"] = time_callable(
        lambda: ((g_cat == "shipped") | (g_cat == "pickup")).fillna(False), repeats=repeats, sync=sync, check=check
      )
    except ImportError:
      pass

  target = jax.devices("gpu" if cuda else "cpu")[0]
  args = jax.block_until_ready(jax.device_put((codes, valid), target))
  shipped, pickup = labels.index("shipped"), labels.index("pickup")
  compare = jax.jit(lambda x, mask: jnp.logical_and(mask, (x == shipped) | (x == pickup)))
  packed["JAX jit (static dictionary)"] = time_callable(
    lambda: jax.block_until_ready(compare(*args)), repeats=repeats, check=check
  )

  try:
    import torch

    if not cuda:
      torch.set_num_threads(threads)
    t_sync = torch.cuda.synchronize if cuda else None
    tc_codes = torch.as_tensor(codes, device=device)
    tc_valid = torch.as_tensor(valid, device=device)

    def _tc_cmp(x, mask):
      return mask & ((x == shipped) | (x == pickup))

    packed["PyTorch (static dictionary)"] = time_callable(
      lambda: _tc_cmp(tc_codes, tc_valid), repeats=repeats, sync=t_sync, check=check
    )
    torch.compiler.reset()
    _tc_cmp_c = torch.compile(_tc_cmp)
    packed["PyTorch (torch.compile)"] = time_callable(
      lambda: _tc_cmp_c(tc_codes, tc_valid), repeats=repeats, sync=t_sync, check=check
    )
  except ImportError:
    pass

  if not cuda:
    try:
      import numba

      numba.set_num_threads(threads)

      @numba.njit(parallel=True)
      def _nb_cmp(c_arr, v_arr):
        n = len(c_arr)
        out = np.empty(n, dtype=np.bool_)
        for i in numba.prange(n):
          out[i] = v_arr[i] and (c_arr[i] == shipped or c_arr[i] == pickup)
        return out

      packed["Numba (parallel)"] = time_callable(lambda: _nb_cmp(codes, valid), repeats=repeats, check=check)
    except ImportError:
      pass

  row_lbl = f"{n_rows // 1_000_000}M rows" if n_rows % 1_000_000 == 0 else f"{n_rows:,} rows"
  return {
    "workloads": {
      "native": {"label": f"Filter order status from host columns ({row_lbl})", "arms": native},
      "packed": {"label": f"Filter order status from resident codes ({row_lbl})", "arms": packed},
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
