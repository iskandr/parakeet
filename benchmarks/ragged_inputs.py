"""Windowed reductions over irregular event histories and token rows."""

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import time_callable, write_json


@par.jit
def windowed(events, code, horizon):
  def reduce_row(i):
    lo, hi = events.offsets[i], events.offsets[i + 1]
    total = 0.0
    if hi > lo:
      threshold = events.timestamps[hi - 1] - horizon
      for j in range(lo, hi):
        if events.codes[j] == code and events.timestamps[j] >= threshold:
          total += events.values[j]
    return total

  return par.imap(reduce_row, len(events.offsets) - 1)


@par.jit
def token_sum(batch):
  return par.imap(lambda i: np.sum(batch.codes[i] != batch.special_tokens["pad"]), len(batch.codes))


def event_ref(xp, ts, ids, vals, ptr, rows, code, horizon):
  end = ts[xp.maximum(ptr[1:] - 1, 0)]
  selected = (ids == code) & (ts >= end[rows] - horizon)
  return xp.bincount(rows, weights=xp.where(selected, vals, 0.0), minlength=len(ptr) - 1)


def measure_grouped(device, repeats):
  import jax
  from jax import lax

  rng = np.random.default_rng(152)
  sizes = rng.integers(0, 65, size=32, dtype=np.int32)
  sizes[[0, 1, 15, 31]] = [0, 1, 512, 0]
  offsets = np.concatenate((np.zeros(1, dtype=np.int32), np.cumsum(sizes, dtype=np.int32)))
  values = rng.standard_normal((offsets[-1], 128), dtype=np.float32)
  weights = rng.standard_normal((len(sizes), 128, 64), dtype=np.float32)
  expected = np.concatenate(
    [
      values[a:b].astype(np.float64) @ w.astype(np.float64)
      for a, b, w in zip(offsets[:-1], offsets[1:], weights, strict=True)
    ]
  )
  cuda = device == "cuda"
  jdev = jax.devices("gpu" if cuda else "cpu")[0]
  jargs = [jax.device_put(a, jdev) for a in (values, weights, sizes)]
  jax_fn = jax.jit(lambda lhs, rhs, lengths: lax.ragged_dot(lhs, rhs, lengths, precision=lax.Precision.HIGHEST))
  batch = par.RaggedArray(values, offsets)
  sync = None
  if cuda:
    import cupy as cp

    from parakeet.backends.cuda import CudaDevice

    batch, weights = par.to_device((batch, weights), backend="cuda")
    sync = cp.cuda.runtime.deviceSynchronize

  launches = []

  def product():
    before = CudaDevice.get().launches if cuda else 0
    result = par.grouped_matmul(batch, weights)
    if cuda:
      launches.append(CudaDevice.get().launches - before)
      if launches[-1] <= 0:
        raise AssertionError("grouped product did not launch on CUDA")
    return result

  def check_array(actual):
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=2e-5, atol=3e-5)

  def check_packed(result):
    np.testing.assert_array_equal(np.asarray(result.offsets), offsets)
    check_array(result.values)

  pk = time_callable(product, repeats=repeats, sync=sync, check=check_packed)
  if cuda:
    pk["launches_per_call"] = launches
  return {
    "label": "Packed grouped products (32 groups, 128 × 64 weights)",
    "group_sizes": sizes.tolist(),
    "arms": {
      "Parakeet": pk,
      "JAX ragged_dot": time_callable(lambda: jax_fn(*jargs).block_until_ready(), repeats=repeats, check=check_array),
    },
  }


def run(device, threads, repeats):
  rng = np.random.default_rng(150)
  lengths = rng.integers(0, 65, 8192)
  ptr = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
  rows = np.repeat(np.arange(len(lengths)), lengths)
  ts = np.cumsum(rng.integers(0, 8, ptr[-1], dtype=np.int64))
  ids = rng.integers(0, 16, ptr[-1], dtype=np.int32)
  vals = rng.normal(size=ptr[-1])
  stream = par.EventStream.from_columns(ptr, ts, ids, vals)
  tokens = par.TokenBatch.from_packed(ids, ptr, special_tokens={"pad": 0})
  event_expected = np.array(
    [
      v[(c == 4) & (t >= t[-1] - 50)].sum() if len(t) else 0.0
      for a, b in zip(ptr[:-1], ptr[1:], strict=True)
      for t, c, v in [(ts[a:b], ids[a:b], vals[a:b])]
    ]
  )
  token_expected = np.array([np.count_nonzero(ids[a:b]) for a, b in zip(ptr[:-1], ptr[1:], strict=True)])
  cuda = device == "cuda"
  xp, sync = np, None
  if cuda:
    import cupy as xp

    from parakeet.backends.cuda import CudaDevice

    sync = xp.cuda.runtime.deviceSynchronize
  alt = "CuPy" if cuda else "NumPy"

  def measure(fn, expected, compiled=False):
    def run_once():
      before = CudaDevice.get().launches if cuda and compiled else 0
      result = fn()
      if cuda and compiled and CudaDevice.get().launches <= before:
        raise AssertionError("ragged reduction did not launch on CUDA")
      return result

    def check(result):
      observed = result.get() if cuda and isinstance(result, xp.ndarray) else np.asarray(result)
      np.testing.assert_allclose(observed, expected, rtol=1e-9, atol=1e-10)

    return time_callable(run_once, repeats=repeats, sync=sync, check=check)

  with par.options(
    backend="cuda" if cuda else "multicore", num_threads=threads, device_threshold=1, device_fallback="error"
  ):
    events, packed = par.to_device((stream, tokens), backend="cuda") if cuda else (stream, tokens)
    args = [xp.asarray(a) for a in (ts, ids, vals, ptr, rows)]
    return {
      "workloads": {
        "grouped_products": measure_grouped(device, repeats),
        "histories": {
          "label": "Windowed event sums (8,192 histories)",
          "arms": {
            "Parakeet": measure(lambda: windowed(events, 4, 50), event_expected, True),
            alt: measure(lambda: event_ref(xp, *args, 4, 50), event_expected),
          },
        },
        "tokens": {
          "label": "Non-padding token counts (8,192 rows)",
          "arms": {
            "Parakeet": measure(lambda: token_sum(packed), token_expected, True),
            alt: measure(
              lambda: xp.bincount(args[-1], weights=(args[1] != 0).astype(xp.float64), minlength=len(ptr) - 1),
              token_expected,
            ),
          },
        },
      }
    }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
  parser.add_argument("--threads", type=int, required=True)
  parser.add_argument("--repeats", type=int, required=True)
  parser.add_argument("--json", type=Path, required=True)
  args = parser.parse_args()
  write_json(args.json, run(args.device, args.threads, args.repeats))
