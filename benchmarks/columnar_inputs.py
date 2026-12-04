"""Compressed sparse products and CIGAR-derived coverage from columnar inputs."""

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import time_callable, write_json
from parakeet.alignment import coverage, pileup_codes


@par.jit
def normalized_product(matrix, rhs):
  return par.normalize_rows(matrix) @ rhs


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


def run(device, threads, repeats):
  import scipy.sparse as sparse

  rng = np.random.default_rng(166)
  n, m, width, features = 8192, 4096, 24, 16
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
  size = 32768
  arrow_table, expected_cov = alignment_input(rng, 8192, size)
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
  columns = tuple(
    xp.asarray(v) for v in (batch.pos, batch.chrom_id, batch.mapq, batch.flag, batch.cigar.offsets, batch.cigar.values)
  )

  def timed(fn, ref, pk=False):
    def run_once():
      before = CudaDevice.get().launches if cuda and pk else 0
      result = fn()
      if cuda and pk and CudaDevice.get().launches <= before:
        raise AssertionError("compiled columnar workload did not launch a CUDA kernel")
      return result

    def check(value):
      array = value.get() if cuda and isinstance(value, xp.ndarray) else np.asarray(value)
      if ref.dtype.kind in "iu":
        np.testing.assert_array_equal(array, ref)
      else:
        np.testing.assert_allclose(array, ref, rtol=3e-5, atol=2e-6)

    return time_callable(run_once, repeats=repeats, sync=sync, check=check)

  calc_cov = par.jit(coverage)
  with par.options(
    backend="cuda" if cuda else "multicore", device_threshold=1, device_fallback="error", num_threads=threads
  ):

    def resident(x):
      return par.to_device(x, backend="cuda") if cuda else x

    parakeet_matrix, parakeet_rhs = resident((par.from_scipy(mat), rhs))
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
      ("CuPy sparse" if cuda else "SciPy sparse"): timed(lambda: sparse_reference(ref_matrix, ref_rhs, xp), expected),
    }
    cov = {
      "Parakeet (resident columns)": timed(lambda: calc_cov(parakeet_batch, 0, 0, size, 20), expected_cov, True),
      ("CuPy" if cuda else "NumPy"): timed(lambda: vector_coverage(xp, columns, size), expected_cov),
      "Parakeet (Arrow batch to result)": timed(
        lambda: calc_cov(resident(par.from_packed_columns(arrow_table, header)), 0, 0, size, 20), expected_cov, True
      ),
    }
  return {
    "workloads": {
      "sparse": {"label": "Row-normalized sparse product (8,192 rows × 16 features)", "arms": product},
      "coverage": {"label": "Aligned-base coverage (8,192 records × 32,768 positions)", "arms": cov},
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
