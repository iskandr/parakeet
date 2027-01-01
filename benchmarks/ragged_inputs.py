"""Windowed reductions over irregular event histories and token rows."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import make_scale_config, time_callable, write_json

SCALE_CONFIGS: dict[str, dict[str, int]] = {
  "default": {"n_groups": 32, "k": 128, "n": 64, "n_rows": 8192},
  "suite": {"n_groups": 128, "k": 512, "n": 256, "n_rows": 524288},
}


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
def windowed_comp(events, code, horizon):
  return [
    np.sum(
      events.values[events.offsets[i] : events.offsets[i + 1]][
        (events.codes[events.offsets[i] : events.offsets[i + 1]] == code)
        & (
          events.timestamps[events.offsets[i] : events.offsets[i + 1]]
          >= events.timestamps[events.offsets[i + 1] - 1] - horizon
        )
      ]
    )
    if events.offsets[i + 1] > events.offsets[i]
    else 0.0
    for i in range(len(events.offsets) - 1)
  ]


@par.jit
def token_sum(batch):
  return par.imap(lambda i: np.sum(batch.codes[i] != batch.special_tokens["pad"]), len(batch.codes))


@par.jit
def token_sum_comp(batch):
  pad = batch.special_tokens["pad"]
  return [np.sum(row != pad) for row in batch.codes]


@par.jit
def grouped_products_loop(values, offsets, weights):
  out = np.empty((values.shape[0], weights.shape[2]), dtype=values.dtype)
  for g in range(weights.shape[0]):
    lo, hi = offsets[g], offsets[g + 1]
    if hi > lo:
      out[lo:hi] = values[lo:hi] @ weights[g]
  return out


def event_ref(xp, ts, ids, vals, ptr, rows, code, horizon):
  end = ts[xp.maximum(ptr[1:] - 1, 0)]
  selected = (ids == code) & (ts >= end[rows] - horizon)
  return xp.bincount(rows, weights=xp.where(selected, vals, 0.0), minlength=len(ptr) - 1)


def measure_grouped(device, threads, repeats, *, cfg=None):
  import jax
  from jax import lax

  cfg = cfg or SCALE_CONFIGS["default"]
  n_groups, k_dim, n_dim = cfg["n_groups"], cfg["k"], cfg["n"]
  rng = np.random.default_rng(152)
  sizes = rng.integers(0, 65, size=n_groups, dtype=np.int32)
  sizes[[0, 1, n_groups // 2 - 1, n_groups - 1]] = [0, 1, 512, 0]
  offsets = np.concatenate((np.zeros(1, dtype=np.int32), np.cumsum(sizes, dtype=np.int32)))
  values = rng.standard_normal((offsets[-1], k_dim), dtype=np.float32)
  weights = rng.standard_normal((len(sizes), k_dim, n_dim), dtype=np.float32)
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

    batch_dev, weights_dev = par.to_device((batch, weights), backend="cuda")
    sync = cp.cuda.runtime.deviceSynchronize
  else:
    batch_dev, weights_dev = batch, weights

  launches = []

  def product():
    before = CudaDevice.get().launches if cuda else 0
    result = par.grouped_matmul(batch_dev, weights_dev)
    if cuda:
      launches.append(CudaDevice.get().launches - before)
      if launches[-1] <= 0:
        raise AssertionError("grouped product did not launch on CUDA")
    return result

  atol = 1e-4 if k_dim > 256 else 3e-5
  rtol = 5e-5 if k_dim > 256 else 2e-5

  def check_array(actual):
    arr = actual.detach().cpu().numpy() if hasattr(actual, "detach") else np.asarray(actual)
    np.testing.assert_allclose(arr, expected, rtol=rtol, atol=atol)

  def check_packed(result):
    np.testing.assert_array_equal(np.asarray(result.offsets), offsets)
    check_array(result.values)

  pk = time_callable(product, repeats=repeats, sync=sync, check=check_packed)
  if cuda:
    pk["launches_per_call"] = launches

  def product_loop():
    before = CudaDevice.get().launches if cuda else 0
    result = grouped_products_loop(batch_dev.values, offsets, weights_dev)
    if cuda and CudaDevice.get().launches <= before:
      raise AssertionError("grouped product loop did not launch on CUDA")
    return result

  arms = {
    "Parakeet": pk,
    "Parakeet (per-group loop)": time_callable(product_loop, repeats=repeats, sync=sync, check=check_array),
    "JAX ragged_dot": time_callable(lambda: jax_fn(*jargs).block_until_ready(), repeats=repeats, check=check_array),
  }
  try:
    import torch

    if not cuda:
      torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("highest")
    t_sync = torch.cuda.synchronize if cuda else None
    t_v = torch.as_tensor(values, device=device)
    t_w = torch.as_tensor(weights, device=device)
    slices = [(int(a), int(b), g) for g, (a, b) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)) if b > a]

    def _tc_grouped():
      return torch.cat([t_v[a:b] @ t_w[g] for a, b, g in slices], dim=0)

    arms["PyTorch (grouped matmul)"] = time_callable(_tc_grouped, repeats=repeats, sync=t_sync, check=check_array)
  except ImportError:
    pass

  if not cuda:
    try:
      import numba

      numba.set_num_threads(threads)
      group_ids = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)

      @numba.njit(parallel=True)
      def _nb_grouped(vals, wts, gids):
        m_rows, k_in = vals.shape
        n_out = wts.shape[2]
        out = np.empty((m_rows, n_out), dtype=np.float32)
        for r in numba.prange(m_rows):
          g = gids[r]
          for j in range(n_out):
            acc = np.float32(0.0)
            for k in range(k_in):
              acc += vals[r, k] * wts[g, k, j]
            out[r, j] = acc
        return out

      arms["Numba (parallel)"] = time_callable(
        lambda: _nb_grouped(values, weights, group_ids), repeats=repeats, check=check_array
      )
    except ImportError:
      pass

  return {
    "label": f"Packed grouped products ({n_groups} groups, {k_dim} × {n_dim} weights)",
    "group_sizes": sizes.tolist(),
    "arms": arms,
  }


def run(device, threads, repeats, *, scale: str = "default"):
  cfg = make_scale_config(scale, SCALE_CONFIGS)
  n_rows = cfg["n_rows"]
  rng = np.random.default_rng(150)
  lengths = rng.integers(0, 65, n_rows)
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

  def measure(fn, expected, compiled=False, *, sync_fn=sync):
    def run_once():
      before = CudaDevice.get().launches if cuda and compiled else 0
      result = fn()
      if cuda and compiled and CudaDevice.get().launches <= before:
        raise AssertionError("ragged reduction did not launch on CUDA")
      return result

    def check(result):
      if hasattr(result, "detach"):
        observed = result.detach().cpu().numpy()
      elif cuda and isinstance(result, xp.ndarray):
        observed = result.get()
      else:
        observed = np.asarray(result)
      np.testing.assert_allclose(observed, expected, rtol=1e-9, atol=1e-10)

    return time_callable(run_once, repeats=repeats, sync=sync_fn, check=check)

  with par.options(
    backend="cuda" if cuda else "multicore", num_threads=threads, device_threshold=1, device_fallback="error"
  ):
    events, packed = par.to_device((stream, tokens), backend="cuda") if cuda else (stream, tokens)
    args = [xp.asarray(a) for a in (ts, ids, vals, ptr, rows)]
    grouped_wl = measure_grouped(device, threads, repeats, cfg=cfg)
    hist_arms = {
      "Parakeet": measure(lambda: windowed(events, 4, 50), event_expected, True),
      "Parakeet (comprehension)": measure(lambda: windowed_comp(events, 4, 50), event_expected, True),
      alt: measure(lambda: event_ref(xp, *args, 4, 50), event_expected),
    }
    tok_arms = {
      "Parakeet": measure(lambda: token_sum(packed), token_expected, True),
      "Parakeet (comprehension)": measure(lambda: token_sum_comp(packed), token_expected, True),
      alt: measure(
        lambda: xp.bincount(args[-1], weights=(args[1] != 0).astype(xp.float64), minlength=len(ptr) - 1),
        token_expected,
      ),
    }

  try:
    import torch

    if not cuda:
      torch.set_num_threads(threads)
    t_sync = torch.cuda.synchronize if cuda else None
    t_ts = torch.as_tensor(ts, dtype=torch.int64, device=device)
    t_ids = torch.as_tensor(ids, dtype=torch.int32, device=device)
    t_vals = torch.as_tensor(vals, dtype=torch.float64, device=device)
    t_ptr = torch.as_tensor(ptr, dtype=torch.int64, device=device)
    t_rows = torch.as_tensor(rows, dtype=torch.int64, device=device)

    def _tc_events(tsa, idsa, valsa, ptra, rowsa):
      end = tsa[torch.clamp(ptra[1:] - 1, min=0)]
      selected = (idsa == 4) & (tsa >= end[rowsa] - 50)
      return torch.bincount(rowsa, weights=torch.where(selected, valsa, 0.0), minlength=n_rows)

    hist_arms["PyTorch (eager)"] = measure(
      lambda: _tc_events(t_ts, t_ids, t_vals, t_ptr, t_rows), event_expected, sync_fn=t_sync
    )
    torch.compiler.reset()
    _tc_events_c = torch.compile(_tc_events)
    hist_arms["PyTorch (torch.compile)"] = measure(
      lambda: _tc_events_c(t_ts, t_ids, t_vals, t_ptr, t_rows), event_expected, sync_fn=t_sync
    )

    def _tc_tokens(idsa, rowsa):
      return torch.bincount(rowsa, weights=(idsa != 0).to(torch.float64), minlength=n_rows)

    tok_arms["PyTorch (eager)"] = measure(lambda: _tc_tokens(t_ids, t_rows), token_expected, sync_fn=t_sync)
    torch.compiler.reset()
    _tc_tokens_c = torch.compile(_tc_tokens)
    tok_arms["PyTorch (torch.compile)"] = measure(lambda: _tc_tokens_c(t_ids, t_rows), token_expected, sync_fn=t_sync)
  except ImportError:
    pass

  try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    jdev = jax.devices("gpu" if cuda else "cpu")[0]
    j_ts, j_ids, j_vals, j_ptr, j_rows = jax.device_put((ts, ids, vals, ptr, rows), jdev)

    @jax.jit
    def _jx_events(tsa, idsa, valsa, ptra, rowsa):
      end = tsa[jnp.maximum(ptra[1:] - 1, 0)]
      selected = (idsa == 4) & (tsa >= end[rowsa] - 50)
      return jax.ops.segment_sum(jnp.where(selected, valsa, 0.0), rowsa, num_segments=n_rows)

    hist_arms["JAX (jit)"] = measure(
      lambda: jax.block_until_ready(_jx_events(j_ts, j_ids, j_vals, j_ptr, j_rows)), event_expected, sync_fn=None
    )

    @jax.jit
    def _jx_tokens(idsa, rowsa):
      return jax.ops.segment_sum((idsa != 0).astype(jnp.int64), rowsa, num_segments=n_rows)

    tok_arms["JAX (jit)"] = measure(
      lambda: jax.block_until_ready(_jx_tokens(j_ids, j_rows)), token_expected, sync_fn=None
    )
  except ImportError:
    pass

  if not cuda:
    try:
      import numba

      numba.set_num_threads(threads)

      @numba.njit(parallel=True)
      def _nb_events(tsa, idsa, valsa, ptra):
        n = len(ptra) - 1
        out = np.zeros(n, dtype=np.float64)
        for i in numba.prange(n):
          lo = ptra[i]
          hi = ptra[i + 1]
          if hi > lo:
            threshold = tsa[hi - 1] - 50
            acc = 0.0
            for j in range(lo, hi):
              if idsa[j] == 4 and tsa[j] >= threshold:
                acc += valsa[j]
            out[i] = acc
        return out

      hist_arms["Numba (parallel)"] = measure(lambda: _nb_events(ts, ids, vals, ptr), event_expected, sync_fn=None)

      @numba.njit(parallel=True)
      def _nb_tokens(idsa, ptra):
        n = len(ptra) - 1
        out = np.empty(n, dtype=np.int64)
        for i in numba.prange(n):
          cnt = np.int64(0)
          for j in range(ptra[i], ptra[i + 1]):
            if idsa[j] != 0:
              cnt += 1
          out[i] = cnt
        return out

      tok_arms["Numba (parallel)"] = measure(lambda: _nb_tokens(ids, ptr), token_expected, sync_fn=None)
    except ImportError:
      pass

  return {
    "workloads": {
      "grouped_products": grouped_wl,
      "histories": {"label": f"Windowed event sums ({n_rows:,} histories)", "arms": hist_arms},
      "tokens": {"label": f"Non-padding token counts ({n_rows:,} rows)", "arms": tok_arms},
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
