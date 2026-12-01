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
