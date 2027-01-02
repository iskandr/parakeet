"""Extract 32-base windows from an unaligned two-bit reference sequence."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import make_scale_config, time_callable, write_json

SCALE_CONFIGS: dict[str, dict[str, int]] = {
  "default": {"n_words": 2**20, "n_indices": 2**20},
  "suite": {"n_words": 2**23, "n_indices": 2**24},
}


@par.jit
def gather(view, indices):
  return par.imap(lambda i: view[indices[i]], len(indices))


@par.jit
def gather_index(view, indices):
  return view[indices]


@par.jit
def gather_comp(view, indices):
  return [view[i] for i in indices]


def run(device, threads, repeats, *, scale: str = "default"):
  import jax
  import jax.numpy as jnp

  cfg = make_scale_config(scale, SCALE_CONFIGS)
  rng = np.random.default_rng(165)
  words = rng.integers(0, 256, cfg["n_words"], dtype=np.uint8)
  offset = 3
  n = words.size * 4 - offset
  window = 32
  starts = rng.integers(0, n - window + 1, size=cfg["n_indices"] // window, dtype=np.int32)
  # Flatten the windows in read order for all implementations.
  indices = (starts[:, None] + np.arange(window, dtype=np.int32)).reshape(-1)
  pos = indices.astype(np.int64) + offset
  expected = ((words[pos >> 2] >> ((3 - (pos & 3)) * 2).astype(np.uint8)) & np.uint8(3)).astype(np.uint8)
  packed = par.BitPackedArray(words, n, 2, order="msb", item_offset=offset)

  def check(result):
    arr = result.detach().cpu().numpy() if hasattr(result, "detach") else np.asarray(result)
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
    args = par.to_device((packed, indices), backend="cuda") if cuda else (packed, indices)

    def run_pk(fn):
      def once():
        before = CudaDevice.get().launches if cuda else 0
        value = fn(*args)
        if cuda and CudaDevice.get().launches <= before:
          raise AssertionError("packed gather did not launch a CUDA kernel")
        return value

      return time_callable(once, repeats=repeats, sync=sync, check=check)

    pk = run_pk(gather)
    pk_idx = run_pk(gather_index)
    pk_comp = run_pk(gather_comp)

  @jax.jit
  def alternative(data, ids, start):
    position = ids + start
    return (data[position >> 2] >> ((3 - (position & 3)) * 2).astype(jnp.uint8)) & jnp.uint8(3)

  jargs = jax.block_until_ready(
    jax.device_put((words, indices, np.int32(offset)), jax.devices("gpu" if cuda else "cpu")[0])
  )
  alt = time_callable(lambda: jax.block_until_ready(alternative(*jargs)), repeats=repeats, check=check)
  arms = {
    "Parakeet": pk,
    "Parakeet (plain indexing)": pk_idx,
    "Parakeet (comprehension)": pk_comp,
    "JAX jit (packed gather)": alt,
  }

  try:
    import torch

    if not cuda:
      torch.set_num_threads(threads)
    t_sync = torch.cuda.synchronize if cuda else None
    t_words = torch.as_tensor(words, device=device)
    t_ids = torch.as_tensor(indices, device=device)

    def _tc_gather(data, ids):
      position = ids.to(torch.int64) + offset
      shift = ((3 - (position & 3)) * 2).to(torch.uint8)
      return (data[position >> 2] >> shift) & 3

    arms["PyTorch (packed gather)"] = time_callable(
      lambda: _tc_gather(t_words, t_ids), repeats=repeats, sync=t_sync, check=check
    )
    torch.compiler.reset()
    _tc_gather_c = torch.compile(_tc_gather)
    arms["PyTorch (torch.compile)"] = time_callable(
      lambda: _tc_gather_c(t_words, t_ids), repeats=repeats, sync=t_sync, check=check
    )
  except ImportError:
    pass

  if not cuda:
    try:
      import numba

      numba.set_num_threads(threads)

      @numba.njit(parallel=True)
      def _nb_gather(data, ids, start):
        out = np.empty(len(ids), dtype=np.uint8)
        for i in numba.prange(len(ids)):
          p = np.int64(ids[i]) + np.int64(start)
          shift = np.uint8((3 - (p & 3)) * 2)
          out[i] = (data[p >> 2] >> shift) & np.uint8(3)
        return out

      arms["Numba (parallel)"] = time_callable(lambda: _nb_gather(words, indices, offset), repeats=repeats, check=check)
    except ImportError:
      pass

  return {
    "workloads": {
      "gather2": {
        "label": f"Extract {starts.size:,} 32-base windows from a two-bit reference",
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
