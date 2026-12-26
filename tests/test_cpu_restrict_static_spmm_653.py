"""Regression tests for v1.55.8: CPU PARAKEET_RESTRICT provenance, NUMA-affine static
OpenMP/pthread chunk scheduling, general CPU row-outer SIMD reduce-map interchange,
1-pass slice-based CSR normalize_rows, inner-store outer strip-mining, power-of-2
bit-packed reads, and deterministic GCP CPU platform pinning."""

from __future__ import annotations

import ctypes
import sys

import numpy as np
import pytest

import parakeet as par
from benchmarks.columnar_inputs import normalized_product
from benchmarks.packed_sequences import gather as packed_gather
from benchmarks.scientific_suite import jacobi_numpy
from benchmarks.segmented_normalization import pool as seg_pool
from parakeet.backends import runtime_c, toolchain
from parakeet.sparse import CompressedMatrix, normalize_rows
from tools.gcp_release_bench import build_create_command, resolve_min_cpu_platform


# ---------------------------------------------------------------------------
# 1. CPU PARAKEET_RESTRICT provenance & aliasing soundness
# ---------------------------------------------------------------------------


@par.jit
def _add_two(a, b):
  return a + b


@par.jit
def _inplace_shift_add(src, dst):
  n = len(src)

  def _row(i):
    dst[i] = src[i] + src[i - 1 if i > 0 else 0]

  par.parfor(_row, n)
  return dst


def test_cpu_restrict_provenance_and_aliasing_soundness():
  rng = np.random.default_rng(653)
  u = rng.random((64, 64), dtype=np.float32)

  with par.options(backend="multicore", num_threads=2):
    # Jacobi ping-pong: both arr_7 and arr_12 are distinct fresh Allocs swapped in a loop.
    s_jac = jacobi_numpy.specialize(u, 8).source
    b1_start = s_jac.index("static void parakeet_body_1(")
    b1_end = s_jac.index("PARAKEET_EXPORT int32_t parakeet_entry")
    b1 = s_jac[b1_start:b1_end]
    assert b1.count("PARAKEET_RESTRICT") == 2

    # Fresh output + external read-only inputs: C99 §6.7.3.1 permits restrict even when a is b.
    x = rng.random(256, dtype=np.float32)
    s_add = _add_two.specialize(x, x).source
    b0_add = s_add[s_add.index("static void parakeet_body_0(") : s_add.index("PARAKEET_EXPORT int32_t parakeet_entry")]
    assert b0_add.count("PARAKEET_RESTRICT") == 3
    np.testing.assert_allclose(np.asarray(_add_two(x, x)), x + x, rtol=0, atol=0)

    # Potentially aliased external write buffer: must NOT emit PARAKEET_RESTRICT on src/dst.
    dst = np.empty_like(x)
    s_in = _inplace_shift_add.specialize(x, dst).source
    b0_in = s_in[s_in.index("static void parakeet_body_0(") : s_in.index("PARAKEET_EXPORT int32_t parakeet_entry")]
    assert "PARAKEET_RESTRICT" not in b0_in
    got = np.asarray(_inplace_shift_add(x, dst))
    want = x + np.concatenate((x[:1], x[:-1]))
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Static vs dynamic OpenMP & persistent pthread pool scheduling
# ---------------------------------------------------------------------------


def test_openmp_runtime_source_uses_static_when_nchunks_le_nt():
  assert "if (nchunks <= (int64_t)team)" in runtime_c.RUNTIME
  assert "for (cc = tid; cc < nchunks; cc += nt_actual)" in runtime_c.RUNTIME
  assert "schedule(dynamic, 1)" in runtime_c.RUNTIME


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pthreads runtime test")
def test_pthread_pool_static_affinity_and_dynamic_fallback():
  src = (
    "#define PARAKEET_PAR 3\n"
    + runtime_c.RUNTIME
    + r"""
typedef struct {
  int64_t* counts;
  uintptr_t* tids;
} affinity_ctx;

static void record_chunk(void* ctx_, int64_t chunk) {
  affinity_ctx* a = (affinity_ctx*)ctx_;
  __sync_add_and_fetch(&a->counts[chunk], 1);
  a->tids[chunk] = (uintptr_t)pthread_self();
}

PARAKEET_EXPORT int32_t run_pool_test(int64_t nchunks, int64_t nthreads, int64_t* counts, uintptr_t* tids) {
  affinity_ctx ctx;
  ctx.counts = counts;
  ctx.tids = tids;
  parakeet_rt_parallel_for(record_chunk, &ctx, nchunks, nthreads);
  return 0;
}
"""
  )
  lib_path = toolchain.compile_shared(src, tag="test_pthread_static_653", extra_flags=["-pthread"])
  lib = ctypes.CDLL(str(lib_path))
  fn = lib.run_pool_test
  fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
  fn.restype = ctypes.c_int32

  # Static mode (nchunks <= nthreads): every chunk runs once on the exact same thread across calls.
  prev_tids = None
  for _ in range(5):
    counts = np.zeros(4, dtype=np.int64)
    tids = np.zeros(4, dtype=np.uintp)
    fn(4, 4, counts.ctypes.data, tids.ctypes.data)
    np.testing.assert_array_equal(counts, np.ones(4, dtype=np.int64))
    if prev_tids is None:
      prev_tids = tids.copy()
    else:
      np.testing.assert_array_equal(tids, prev_tids)

  # Shrinking nchunks (2 < 4) then growing (6 > 4 dynamic) then static (4 == 4) again.
  for nc, nt in ((2, 4), (16, 4), (1, 4), (4, 4), (3, 4), (32, 4)):
    counts = np.zeros(nc, dtype=np.int64)
    tids = np.zeros(nc, dtype=np.uintp)
    fn(nc, nt, counts.ctypes.data, tids.ctypes.data)
    np.testing.assert_array_equal(counts, np.ones(nc, dtype=np.int64))


# ---------------------------------------------------------------------------
# 3. General CPU row-outer SIMD reduce-map interchange & 1-pass normalize_rows
# ---------------------------------------------------------------------------


@par.jit
def _csr_custom_combiner(vals, indices, indptr, rhs, n):
  """User-defined non-associative, multi-field combiner over CSR rows."""
  k = rhs.shape[1]

  def _elem(ij):
    i, j = ij
    lo = indptr[i]
    hi = indptr[i + 1]
    acc = np.float64(0.25)
    wsum = np.float64(0.0)
    for p in range(lo, hi):
      v = vals[p]
      col = indices[p]
      x = rhs[col, j]
      # Deliberately non-associative update preserving exact p-order
      acc = 0.75 * acc + v * x
      wsum = wsum + v
    return acc / (1.0 + wsum)

  return par.imap(_elem, (n, k))


def _ref_norm_mm(mat: CompressedMatrix, rhs: np.ndarray) -> np.ndarray:
  n, _ = mat.shape
  out = np.zeros((n, rhs.shape[1]), dtype=np.float64)
  for r in range(n):
    lo, hi = int(mat.indptr[r]), int(mat.indptr[r + 1])
    s = float(np.sum(mat.data[lo:hi].astype(np.float64)))
    scale = 1.0 if s == 0.0 else 1.0 / s
    for k in range(lo, hi):
      out[r] += (float(mat.data[k]) * scale) * rhs[int(mat.indices[k])].astype(np.float64)
  return out


@pytest.mark.parametrize("k_dim", [0, 1, 7, 32, 128, 200])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_row_outer_spmm_and_normalize_rows_all_shapes(k_dim, dtype):
  rng = np.random.default_rng(100 + k_dim)
  n, m = 48, 32
  counts = rng.integers(0, 12, size=n, dtype=np.int32)
  counts[0] = 0  # empty row
  counts[3] = 4  # zero-sum row below
  indptr = np.concatenate((np.zeros(1, dtype=np.int32), np.cumsum(counts, dtype=np.int32)))
  nnz = int(indptr[-1])
  data = rng.random(nnz).astype(dtype)
  data[indptr[3] : indptr[4]] = 0.0
  indices = rng.integers(0, m, size=nnz, dtype=np.int32)
  mat = CompressedMatrix(data, indices, indptr, (n, m), "csr")
  rhs = rng.random((m, k_dim)).astype(dtype)

  with par.options(backend="multicore", num_threads=2):
    got = np.asarray(normalized_product(mat, rhs))
    ref = _ref_norm_mm(mat, rhs)
    assert got.shape == (n, k_dim)
    assert got.dtype == dtype
    rtol = 3e-5 if dtype == np.float32 else 1e-12
    atol = 2e-6 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol)

    if k_dim == 32 and dtype == np.float32:
      src = normalized_product.specialize(mat, rhs).source
      w = src[src.index("static void parakeet_body_0(") : src.index("PARAKEET_EXPORT int32_t parakeet_entry")]
      # Fused normalize_rows (_row), guarded parallel tail copy (_tail), and row-outer SpMM.
      assert w.count("static void parakeet_body_") <= 3
      assert "ro_acc0_" in w
      assert "#pragma omp simd reduction(+" in w or not toolchain.supports_simd_pragmas()


def test_row_outer_spmm_tiny_rows_large_k_and_custom_nonassoc_combiner():
  rng = np.random.default_rng(654)
  # Tiny N=2, large K=300 exercises multi-tile (n_jtiles > 1) parallelism.
  indptr = np.array([0, 5, 11], dtype=np.int32)
  indices = rng.integers(0, 16, size=11, dtype=np.int32)
  vals = rng.random(11).astype(np.float64)
  rhs = rng.random((16, 300)).astype(np.float64)
  mat = CompressedMatrix(vals, indices, indptr, (2, 16), "csr")

  with par.options(backend="multicore", num_threads=2):
    np.testing.assert_allclose(np.asarray(normalized_product(mat, rhs)), _ref_norm_mm(mat, rhs), rtol=1e-12, atol=1e-12)

    # User-defined non-associative, multi-carry combiner preserves exact p-order.
    got_c = np.asarray(_csr_custom_combiner(vals, indices, indptr, rhs, 2))
    ref_c = np.empty((2, 300), dtype=np.float64)
    for i in range(2):
      for j in range(300):
        acc = 0.25
        wsum = 0.0
        for p in range(indptr[i], indptr[i + 1]):
          acc = 0.75 * acc + vals[p] * rhs[indices[p], j]
          wsum += vals[p]
        ref_c[i, j] = acc / (1.0 + wsum)
    np.testing.assert_allclose(got_c, ref_c, rtol=1e-13, atol=1e-13)


def test_normalize_rows_edge_cases():
  @par.jit
  def _norm(mat, target):
    return normalize_rows(mat, target=target).data

  # Empty matrix (0 rows), trailing padding, non-unit target, and out-of-range indptr check.
  empty = CompressedMatrix(
    np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int32), np.zeros(1, dtype=np.int32), (0, 4), "csr"
  )
  assert len(np.asarray(_norm(empty, 2.0))) == 0

  padded = CompressedMatrix(
    np.array([1.0, 3.0, 9.0], dtype=np.float64),
    np.array([0, 1, 2], dtype=np.int32),
    np.array([0, 2], dtype=np.int32),
    (1, 3),
    "csr",
  )
  np.testing.assert_allclose(np.asarray(_norm(padded, 4.0)), [1.0, 3.0, 9.0], rtol=1e-13, atol=1e-13)

  bad = CompressedMatrix(
    np.array([1.0, 2.0], dtype=np.float32),
    np.array([0, 1], dtype=np.int32),
    np.array([0, 5, 2], dtype=np.int32),
    (2, 2),
    "csr",
  )
  with pytest.raises(IndexError):
    _norm(bad, 1.0)


# ---------------------------------------------------------------------------
# 4. Outer-loop vector strip-mining with inner disjoint stores
# ---------------------------------------------------------------------------


@par.jit
def _inner_nonunit_store(a):
  # Inner store writes to non-unit-stride index (2 * j) -> must stay exact without mis-stripping.
  n, k = a.shape
  out = np.zeros((n, 2 * k), dtype=np.float32)

  def _row(i):
    for j in range(k):
      s = np.float32(0.0)
      for t in range(4):
        s += a[i, j] * np.float32(t + 1)
        out[i, 2 * j] = s

  par.parfor(_row, n)
  return out


@par.jit
def _inner_unit_store(a):
  # 1-D outer loop with inner unit-stride disjoint stores over (T, K) input ->
  # exercises HostEmitter _vs0_x0 outer vector strip-mining directly.
  steps, k = a.shape
  out = np.zeros(k, dtype=np.float32)
  for j in range(k):
    s = np.float32(0.0)
    for t in range(steps):
      s += a[t, j]
      out[j] = s
  return out


def test_outer_strip_inner_disjoint_store_and_negative_guard():
  rng = np.random.default_rng(583)
  batches = np.r_[0, np.cumsum(rng.integers(1, 6, size=32))]
  groups = np.r_[0, np.cumsum(rng.integers(1, 9, size=batches[-1]))]
  scores = rng.normal(0, 4, size=(groups[-1], 16)).astype(np.float32)
  edges = groups[batches]
  lse = np.logaddexp.reduceat(scores.astype(np.float64), edges[:-1], axis=0)
  exp_grad = np.exp(scores - np.repeat(lse, np.diff(edges), axis=0))

  vg = par.value_and_grad(seg_pool)

  @par.jit
  def _run(s, g, b):
    return vg(s, g, b)

  with par.options(backend="multicore", num_threads=2):
    val, grad = _run(scores, groups, batches)
    np.testing.assert_allclose(np.asarray(val), lse.sum(), rtol=2e-5)
    np.testing.assert_allclose(np.asarray(grad), exp_grad, rtol=2e-5, atol=1e-7)
    src = _run.specialize(scores, groups, batches).source
    assert "rl_tile" in src or "rl_maximum" in src or "_vs0_x0" in src

    a2 = rng.random((5, 20)).astype(np.float32)
    got_u = np.asarray(_inner_unit_store(a2))
    np.testing.assert_allclose(got_u, a2.sum(axis=0), rtol=1e-5, atol=1e-6)
    src_u = _inner_unit_store.specialize(a2).source
    assert "_vs0_x0" in src_u

    a = rng.random((4, 20)).astype(np.float32)

    got_nu = np.asarray(_inner_nonunit_store(a))
    want_nu = np.zeros((4, 40), dtype=np.float32)
    want_nu[:, 0::2] = a * np.float32(10.0)
    np.testing.assert_allclose(got_nu, want_nu, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. BitPackedArray shift/mask codegen & GCP CPU platform pinning
# ---------------------------------------------------------------------------


def test_bitpacked_gather_uses_shift_and_mask_without_floordiv():
  rng = np.random.default_rng(165)
  words = rng.integers(0, 256, 256, dtype=np.uint8)
  offset = 3
  n = words.size * 4 - offset
  ids = rng.integers(0, n, size=512, dtype=np.int32)
  packed = par.BitPackedArray(words, n, 2, order="msb", item_offset=offset)
  pos = ids.astype(np.int64) + offset
  expected = ((words[pos >> 2] >> ((3 - (pos & 3)) * 2).astype(np.uint8)) & np.uint8(3)).astype(np.uint8)

  with par.options(backend="multicore", num_threads=2):
    np.testing.assert_array_equal(np.asarray(packed_gather(packed, ids)), expected)
    src = packed_gather.specialize(packed, ids).source
    w = src[src.index("static void parakeet_body_0(") : src.index("PARAKEET_EXPORT int32_t parakeet_entry")]
    assert "parakeet_floordiv_" not in w
    assert "parakeet_mod_" not in w
    assert ">> 2" in w
    assert w.count("PARAKEET_RESTRICT") == 3


def test_gcp_release_bench_min_cpu_platform_pinning():
  assert resolve_min_cpu_platform("cpu", "n2-standard-64", "us-east1-b", None) == "Intel Ice Lake"
  assert resolve_min_cpu_platform("cpu", "n2-standard-64", "us-east1-b", "") is None
  assert resolve_min_cpu_platform("cpu", "n2-standard-64", "us-east1-b", "Intel Cascade Lake") == "Intel Cascade Lake"
  assert resolve_min_cpu_platform("gpu", "a2-highgpu-1g", "us-central1-f", None) is None

  cmd_pinned = build_create_command(
    gcloud="gcloud",
    name="parakeet-bench-cpu-test",
    tier="cpu",
    zone="us-east1-b",
    machine_type="n2-standard-64",
    provisioning="standard",
    disk_gib=80,
    max_run_duration="4h",
    min_cpu_platform="Intel Ice Lake",
  )
  idx = cmd_pinned.index("--min-cpu-platform")
  assert cmd_pinned[idx + 1] == "Intel Ice Lake"

  cmd_unpinned = build_create_command(
    gcloud="gcloud",
    name="parakeet-bench-cpu-test",
    tier="cpu",
    zone="us-east1-b",
    machine_type="n2-standard-64",
    provisioning="standard",
    disk_gib=80,
    max_run_duration="4h",
    min_cpu_platform=None,
  )
  assert "--min-cpu-platform" not in cmd_unpinned
