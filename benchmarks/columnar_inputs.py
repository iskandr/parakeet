"""Compressed sparse products and CIGAR-derived coverage from columnar inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import make_scale_config, time_callable, write_json
from parakeet.alignment import coverage, pileup_codes

SCALE_CONFIGS: dict[str, dict[str, int]] = {
  "default": {"n": 8192, "m": 4096, "width": 24, "features": 16, "cov_rows": 8192, "cov_size": 32768},
  "suite": {"n": 131072, "m": 65536, "width": 48, "features": 64, "cov_rows": 262144, "cov_size": 524288},
}


@par.jit
def normalized_product(matrix, rhs):
  return par.normalize_rows(matrix) @ rhs


@par.jit
def normalized_product_comp(indptr, indices, data, rhs):
  def row_dot(i):
    lo, hi = indptr[i], indptr[i + 1]
    w = data[lo:hi]
    total = np.sum(w)
    inv = np.float32(1.0) if total == np.float32(0.0) else np.float32(1.0) / total
    return (w * inv) @ rhs[indices[lo:hi]]

  return [row_dot(i) for i in range(len(indptr) - 1)]


@par.jit
def coverage_numpy(batch, size):
  pos, chrom, mapq, flags = batch.pos, batch.chrom_id, batch.mapq, batch.flag
  ptr, words = batch.cigar.offsets, batch.cigar.values
  rows = np.repeat(np.arange(pos.size), np.diff(ptr))
  ops = words & np.uint32(15)
  widths = (words >> np.uint32(4)).astype(np.int64)
  matches = (ops == 0) | (ops == 7) | (ops == 8)
  consumes = matches | (ops == 2) | (ops == 3)
  offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(np.where(consumes, widths, 0))))
  starts = pos[rows] + offsets[:-1] - offsets[ptr[rows]]
  valid = matches & (chrom[rows] == 0) & (mapq[rows] >= 20) & ((flags[rows] & 4) == 0)
  lo = np.clip(starts[valid], 0, size)
  hi = np.clip((starts + widths)[valid], 0, size)
  diff = np.zeros(size + 1, dtype=np.int64)
  np.add.at(diff, lo, 1)
  np.add.at(diff, hi, -1)
  return np.cumsum(diff)[:-1]


def sparse_reference(matrix, rhs, xp):
  totals = xp.asarray(matrix.sum(axis=1)).reshape(-1)
  inverse = 1 / xp.where(totals == 0, 1, totals)
  return matrix.multiply(inverse[:, None]).tocsr() @ rhs


def vector_coverage(xp, batch, size):
  pos, chrom, mapq, flags, ptr, words = batch
  rows = xp.repeat(xp.arange(pos.size), xp.diff(ptr))
  ops, widths = words & 15, (words >> 4).astype(xp.int64)
  matches = (ops == 0) | (ops == 7) | (ops == 8)
  consumes = matches | (ops == 2) | (ops == 3)
  offsets = xp.concatenate((xp.zeros(1, dtype=xp.int64), xp.cumsum(xp.where(consumes, widths, 0))))
  starts = pos[rows] + offsets[:-1] - offsets[ptr[rows]]
  valid = matches & (chrom[rows] == 0) & (mapq[rows] >= 20) & ((flags[rows] & 4) == 0)
  lo = xp.clip(starts[valid], 0, size)
  hi = xp.clip((starts + widths)[valid], 0, size)
  return xp.cumsum(xp.bincount(lo, minlength=size + 1) - xp.bincount(hi, minlength=size + 1))[:-1]


def alignment_input(rng, rows, size):
  import pyarrow as pa

  # Two aligned blocks separated by a variable deletion. CIGAR and row tails
  # vary independently of flags, reference IDs and mapping quality.
  left, right, gap = rng.integers(1, 9, (3, rows), dtype=np.uint32)
  pos = rng.integers(0, size, rows, dtype=np.int64)
  flags = rng.choice(np.array([0, 4, 16], dtype=np.uint16), rows)
  chrom = rng.integers(0, 2, rows, dtype=np.int32)
  mapq = rng.integers(0, 61, rows, dtype=np.uint8)
  lengths = (left + right).astype(np.int64)
  cigar = np.column_stack((left << 4, (gap << 4) | 2, right << 4)).reshape(-1)

  def lists(lengths, data):
    offsets = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
    return pa.LargeListArray.from_arrays(offsets, data)

  seqbytes = (lengths + 1) // 2
  batch = pa.record_batch(
    dict(
      pos=pos,
      chrom_id=chrom,
      flag=flags,
      mapq=mapq,
      lengths=lengths,
      rnext=np.full(rows, -1, dtype=np.int32),
      pnext=np.full(rows, -1, dtype=np.int64),
      tlen=np.zeros(rows, dtype=np.int64),
      cigar=lists(np.full(rows, 3), cigar),
      seq=lists(seqbytes, rng.integers(0, 256, seqbytes.sum(), dtype=np.uint8)),
      qual=lists(lengths, np.full(lengths.sum(), 30, dtype=np.uint8)),
    )
  )
  active = (chrom == 0) & (mapq >= 20) & ((flags & 4) == 0)
  oracle = np.zeros(size, dtype=np.int64)
  for p, a, d, b in zip(pos[active], left[active], gap[active], right[active], strict=True):
    oracle[p : p + a] += 1
    oracle[p + a + d : p + a + d + b] += 1
  return batch, oracle


def run(device, threads, repeats, *, scale: str = "default"):
  import scipy.sparse as sparse

  cfg = make_scale_config(scale, SCALE_CONFIGS)
  rng = np.random.default_rng(166)
  n, m, width, features = cfg["n"], cfg["m"], cfg["width"], cfg["features"]
  mat = sparse.csr_matrix(
    (
      rng.random(n * width, dtype=np.float32),
      rng.integers(0, m, n * width, dtype=np.int32),
      np.arange(n + 1, dtype=np.int32) * width,
    ),
    shape=(n, m),
  )
  rhs = rng.random((m, features), dtype=np.float32)
  expected = sparse_reference(mat.astype(np.float64), rhs.astype(np.float64), np)
  cov_rows, size = cfg["cov_rows"], cfg["cov_size"]
  arrow_table, expected_cov = alignment_input(rng, cov_rows, size)
  header = ("reference0", "reference1")
  batch = par.from_packed_columns(arrow_table, header)
  cuda = device == "cuda"
  if cuda:
    import cupy as xp
    import cupyx.scipy.sparse as device_sparse

    from parakeet.backends.cuda import CudaDevice

    sync = xp.cuda.runtime.deviceSynchronize
  else:
    xp, device_sparse, sync = np, sparse, None
  ref_matrix = device_sparse.csr_matrix(mat)
  ref_rhs = xp.asarray(rhs)
  host_cols = (batch.pos, batch.chrom_id, batch.mapq, batch.flag, batch.cigar.offsets, batch.cigar.values)
  columns = tuple(xp.asarray(v) for v in host_cols)

  def timed(fn, ref, pk=False, *, sync_fn=sync):
    def run_once():
      before = CudaDevice.get().launches if cuda and pk else 0
      result = fn()
      if cuda and pk and CudaDevice.get().launches <= before:
        raise AssertionError("compiled columnar workload did not launch a CUDA kernel")
      return result

    def check(value):
      if hasattr(value, "detach"):
        array = value.detach().cpu().numpy()
      elif cuda and isinstance(value, xp.ndarray):
        array = value.get()
      else:
        array = np.asarray(value)
      if ref.dtype.kind in "iu":
        np.testing.assert_array_equal(array, ref)
      else:
        np.testing.assert_allclose(array, ref, rtol=3e-5, atol=2e-6)

    return time_callable(run_once, repeats=repeats, sync=sync_fn, check=check)

  calc_cov = par.jit(coverage)
  with par.options(
    backend="cuda" if cuda else "multicore", device_threshold=1, device_fallback="error", num_threads=threads
  ):

    def resident(x):
      return par.to_device(x, backend="cuda") if cuda else x

    parakeet_matrix, parakeet_rhs = resident((par.from_scipy(mat), rhs))
    pk_indptr, pk_indices, pk_data = resident((mat.indptr, mat.indices, mat.data))
    parakeet_batch = resident(batch)
    # Check a separate control-flow path for base calls on the physical device.
    # A covered read contributes exactly one code at the queried position.
    query = int(np.argmax(expected_cov))
    call = par.jit(pileup_codes)
    before = CudaDevice.get().launches if cuda else 0
    observed = np.asarray(call(parakeet_batch, 0, query, 20))
    if cuda and CudaDevice.get().launches <= before:
      raise AssertionError("pileup did not execute on CUDA")
    expected_calls = np.full(len(batch), -1)
    for i in range(len(batch)):
      if batch.flag[i] & 4 or batch.chrom_id[i] != 0 or batch.mapq[i] < 20:
        continue
      left, gap, right = (int(word >> 4) for word in batch.cigar[i])
      offset = query - batch.pos[i]
      if left + gap <= offset < left + gap + right:
        offset -= gap
      elif not 0 <= offset < left:
        continue
      word = int(batch.seq[i][offset // 2])
      expected_calls[i] = (word >> (4 if offset % 2 == 0 else 0)) & 15
    np.testing.assert_array_equal(observed, expected_calls)
    product = {
      "Parakeet (resident CSR)": timed(lambda: normalized_product(parakeet_matrix, parakeet_rhs), expected, True),
      "Parakeet (CSR comprehension)": timed(
        lambda: normalized_product_comp(pk_indptr, pk_indices, pk_data, parakeet_rhs), expected, True
      ),
      ("CuPy sparse" if cuda else "SciPy sparse"): timed(lambda: sparse_reference(ref_matrix, ref_rhs, xp), expected),
    }
    cov = {
      "Parakeet (resident columns)": timed(lambda: calc_cov(parakeet_batch, 0, 0, size, 20), expected_cov, True),
      "Parakeet (NumPy arrays)": timed(lambda: coverage_numpy(parakeet_batch, size), expected_cov, True),
      ("CuPy" if cuda else "NumPy"): timed(lambda: vector_coverage(xp, columns, size), expected_cov),
      "Parakeet (Arrow batch to result)": timed(
        lambda: calc_cov(resident(par.from_packed_columns(arrow_table, header)), 0, 0, size, 20), expected_cov, True
      ),
    }

  try:
    import torch

    if not cuda:
      torch.set_num_threads(threads)
    t_sync = torch.cuda.synchronize if cuda else None
    t_mat = torch.sparse_csr_tensor(
      torch.as_tensor(mat.indptr, dtype=torch.int32, device=device),
      torch.as_tensor(mat.indices, dtype=torch.int32, device=device),
      torch.as_tensor(mat.data, dtype=torch.float32, device=device),
      size=(n, m),
      device=device,
    )
    t_rhs = torch.as_tensor(rhs, device=device)
    t_ones = torch.ones((m, 1), dtype=torch.float32, device=device)

    def _tc_sparse():
      totals = torch.sparse.mm(t_mat, t_ones).squeeze(1)
      inv = torch.where(totals == 0, torch.ones_like(totals), 1.0 / totals)
      return torch.sparse.mm(t_mat, t_rhs) * inv.unsqueeze(1)

    product["PyTorch (sparse CSR)"] = timed(_tc_sparse, expected, sync_fn=t_sync)

    t_pos = torch.as_tensor(np.array(host_cols[0], copy=True), dtype=torch.int64, device=device)
    t_chrom = torch.as_tensor(np.array(host_cols[1], copy=True), dtype=torch.int32, device=device)
    t_mapq = torch.as_tensor(np.array(host_cols[2], copy=True), dtype=torch.uint8, device=device)
    t_flags = torch.as_tensor(host_cols[3].astype(np.int32), dtype=torch.int32, device=device)
    t_ptr = torch.as_tensor(np.array(host_cols[4], copy=True), dtype=torch.int64, device=device)
    t_words = torch.as_tensor(host_cols[5].astype(np.int64), dtype=torch.int64, device=device)
    t_row_range = torch.arange(t_pos.numel(), dtype=torch.int64, device=device)
    t_zero1 = torch.zeros(1, dtype=torch.int64, device=device)

    def _tc_cov():
      rows = torch.repeat_interleave(t_row_range, t_ptr[1:] - t_ptr[:-1])
      ops = t_words & 15
      widths = t_words >> 4
      matches = (ops == 0) | (ops == 7) | (ops == 8)
      consumes = matches | (ops == 2) | (ops == 3)
      offsets = torch.cat((t_zero1, torch.cumsum(torch.where(consumes, widths, 0), dim=0)))
      starts = t_pos[rows] + offsets[:-1] - offsets[t_ptr[rows]]
      valid = matches & (t_chrom[rows] == 0) & (t_mapq[rows] >= 20) & ((t_flags[rows] & 4) == 0)
      lo = torch.clamp(starts[valid], 0, size)
      hi = torch.clamp((starts + widths)[valid], 0, size)
      return torch.cumsum(torch.bincount(lo, minlength=size + 1) - torch.bincount(hi, minlength=size + 1), dim=0)[:-1]

    cov["PyTorch (eager)"] = timed(_tc_cov, expected_cov, sync_fn=t_sync)
  except ImportError:
    pass

  try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    jdev = jax.devices("gpu" if cuda else "cpu")[0]
    row_ids = np.repeat(np.arange(n, dtype=np.int32), np.diff(mat.indptr))
    j_vals, j_cols, j_rids, j_rhs = jax.device_put((mat.data, mat.indices, row_ids, rhs), jdev)

    @jax.jit
    def _jx_sparse(vals, cols, rids, b):
      totals = jax.ops.segment_sum(vals, rids, num_segments=n)
      inv = jnp.where(totals == 0, jnp.float32(1.0), jnp.float32(1.0) / totals)
      return jax.ops.segment_sum((vals * inv[rids])[:, None] * b[cols], rids, num_segments=n)

    product["JAX (jit segment_sum)"] = timed(
      lambda: jax.block_until_ready(_jx_sparse(j_vals, j_cols, j_rids, j_rhs)), expected, sync_fn=None
    )

    total_words = int(host_cols[5].size)
    j_cov_args = jax.device_put(
      (
        host_cols[0],
        host_cols[1],
        host_cols[2],
        host_cols[3].astype(np.int32),
        host_cols[4],
        host_cols[5].astype(np.int64),
      ),
      jdev,
    )

    @jax.jit
    def _jx_cov(pos, chrom, mapq, flags, ptr, words):
      rows = jnp.repeat(jnp.arange(pos.size, dtype=jnp.int64), jnp.diff(ptr), total_repeat_length=total_words)
      ops = words & 15
      widths = words >> 4
      matches = (ops == 0) | (ops == 7) | (ops == 8)
      consumes = matches | (ops == 2) | (ops == 3)
      offsets = jnp.concatenate((jnp.zeros(1, dtype=jnp.int64), jnp.cumsum(jnp.where(consumes, widths, 0))))
      starts = pos[rows] + offsets[:-1] - offsets[ptr[rows]]
      valid = matches & (chrom[rows] == 0) & (mapq[rows] >= 20) & ((flags[rows] & 4) == 0)
      lo = jnp.clip(starts, 0, size)
      hi = jnp.clip(starts + widths, 0, size)
      w = valid.astype(jnp.int64)
      diff = jnp.bincount(lo, weights=w, length=size + 1) - jnp.bincount(hi, weights=w, length=size + 1)
      return jnp.cumsum(diff)[:-1].astype(jnp.int64)

    cov["JAX (jit)"] = timed(lambda: jax.block_until_ready(_jx_cov(*j_cov_args)), expected_cov, sync_fn=None)
  except ImportError:
    pass

  if not cuda:
    try:
      import numba

      numba.set_num_threads(threads)

      @numba.njit(parallel=True)
      def _nb_sparse(indptr, indices, data, b):
        nrows = len(indptr) - 1
        nfeat = b.shape[1]
        out = np.zeros((nrows, nfeat), dtype=np.float32)
        for i in numba.prange(nrows):
          lo = indptr[i]
          hi = indptr[i + 1]
          total = np.float32(0.0)
          for p in range(lo, hi):
            total += data[p]
          inv = np.float32(1.0) if total == np.float32(0.0) else np.float32(1.0) / total
          for p in range(lo, hi):
            w = data[p] * inv
            col = indices[p]
            for f in range(nfeat):
              out[i, f] += w * b[col, f]
        return out

      product["Numba (parallel)"] = timed(
        lambda: _nb_sparse(mat.indptr, mat.indices, mat.data, rhs), expected, sync_fn=None
      )

      n_chunks = max(1, min(int(threads), 32))

      @numba.njit(parallel=True)
      def _nb_cov(pos, chrom, mapq, flags, ptr, words, out_size, chunks):
        nrows = len(pos)
        diffs = np.zeros((chunks, out_size + 1), dtype=np.int64)
        chunk_sz = (nrows + chunks - 1) // chunks
        for c in numba.prange(chunks):
          r_lo = c * chunk_sz
          r_hi = min(nrows, r_lo + chunk_sz)
          for r in range(r_lo, r_hi):
            if chrom[r] != 0 or mapq[r] < 20 or (flags[r] & 4) != 0:
              continue
            cur = pos[r]
            for p in range(ptr[r], ptr[r + 1]):
              word = words[p]
              op = word & 15
              width_op = np.int64(word >> 4)
              if op == 0 or op == 7 or op == 8:
                lo = cur if cur >= 0 else 0
                if lo > out_size:
                  lo = out_size
                hi = cur + width_op
                if hi < 0:
                  hi = 0
                elif hi > out_size:
                  hi = out_size
                diffs[c, lo] += 1
                diffs[c, hi] -= 1
                cur += width_op
              elif op == 2 or op == 3:
                cur += width_op
        total_diff = np.empty(out_size, dtype=np.int64)
        for x in numba.prange(out_size):
          s = np.int64(0)
          for c in range(chunks):
            s += diffs[c, x]
          total_diff[x] = s
        out = np.empty(out_size, dtype=np.int64)
        running = np.int64(0)
        for x in range(out_size):
          running += total_diff[x]
          out[x] = running
        return out

      cov["Numba (parallel)"] = timed(lambda: _nb_cov(*host_cols, size, n_chunks), expected_cov, sync_fn=None)
    except ImportError:
      pass

  return {
    "workloads": {
      "sparse": {"label": f"Row-normalized sparse product ({n:,} rows × {features} features)", "arms": product},
      "coverage": {"label": f"Aligned-base coverage ({cov_rows:,} records × {size:,} positions)", "arms": cov},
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
