"""Nullable dictionary label comparison from native inputs and resident integer codes."""

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import time_callable, write_json


@par.jit
def matches(column):
  return column == "silver"


def run(device, threads, repeats):
  import jax
  import jax.numpy as jnp
  import pandas as pd
  import pyarrow as pa

  labels = ("blue", "silver", "ochre", "red")
  codes = np.random.default_rng(165).integers(-1, len(labels), size=1_000_000, dtype=np.int8)
  valid = codes >= 0
  expected = codes == labels.index("silver")
  categorical = pd.Categorical.from_codes(codes, categories=labels)
  arrow = pa.DictionaryArray.from_arrays(pa.array(codes, mask=~valid), pa.array(labels))
  static = par.EncodedArray(codes, labels, valid, "u")

  def check(result):
    np.testing.assert_array_equal(np.asarray(result), expected)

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
    native["pandas Categorical"] = time_callable(lambda: categorical == "silver", repeats=repeats, check=check)
  target = jax.devices("gpu" if cuda else "cpu")[0]
  args = jax.block_until_ready(jax.device_put((codes, valid), target))
  compare = jax.jit(lambda x, mask: jnp.logical_and(mask, x == labels.index("silver")))
  packed["JAX jit (static dictionary)"] = time_callable(
    lambda: jax.block_until_ready(compare(*args)), repeats=repeats, check=check
  )
  return {
    "workloads": {
      "native": {"label": "Dictionary equality from native host columns (1M rows)", "arms": native},
      "packed": {"label": "Dictionary equality from resident integer codes (1M rows)", "arms": packed},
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
