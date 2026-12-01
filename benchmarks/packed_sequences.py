"""Random-access lookup over a byte-packed two-bit categorical stream."""

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import time_callable, write_json


@par.jit
def gather(view, indices):
  return par.imap(lambda i: view[indices[i]], len(indices))


def run(device, threads, repeats):
  import jax
  import jax.numpy as jnp

  rng = np.random.default_rng(165)
  words = rng.integers(0, 256, 2**20, dtype=np.uint8)
  offset = 3
  n = words.size * 4 - offset
  indices = rng.integers(0, n, size=2**20, dtype=np.int32)
  expected = np.unpackbits(words[:, None], axis=1).reshape(-1, 2)
  expected = (2 * expected[:, 0] + expected[:, 1])[indices + offset]
  packed = par.BitPackedArray(words, n, 2, order="msb", item_offset=offset)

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
    args = par.to_device((packed, indices), backend="cuda") if cuda else (packed, indices)

    def once():
      before = CudaDevice.get().launches if cuda else 0
      value = gather(*args)
      if cuda and CudaDevice.get().launches <= before:
        raise AssertionError("packed gather did not launch a CUDA kernel")
      return value

    pk = time_callable(once, repeats=repeats, sync=sync, check=check)

  @jax.jit
  def alternative(data, ids, start):
    position = ids + start
    return (data[position >> 2] >> ((3 - (position & 3)) * 2).astype(jnp.uint8)) & jnp.uint8(3)

  args = jax.block_until_ready(
    jax.device_put((words, indices, np.int32(offset)), jax.devices("gpu" if cuda else "cpu")[0])
  )
  alt = time_callable(lambda: jax.block_until_ready(alternative(*args)), repeats=repeats, check=check)
  return {
    "workloads": {
      "gather2": {
        "label": "2-bit gather (1,048,576 indices from 4M symbols)",
        "arms": {"Parakeet": pk, "JAX jit (packed gather)": alt},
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
