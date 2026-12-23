"""Tests for #51: np.searchsorted, parallel np.sort/argsort/unique, SortedIndex, FrozenHashTable."""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as pk
from parakeet import FrozenHashTable, SortedIndex


# ---------------------------------------------------------------------------
# 1. Fusible np.searchsorted
# ---------------------------------------------------------------------------


def test_searchsorted_int_float_nan_empty_and_fused():
  @pk.jit
  def ss_left(a, v):
    return np.searchsorted(a, v, side="left")

  @pk.jit
  def ss_right(a, v):
    return np.searchsorted(a, v, side="right")

  # Duplicates & out-of-range
  a = np.array([1, 2, 2, 2, 5, 9], dtype=np.int64)
  v = np.array([-3, 1, 2, 3, 5, 9, 100], dtype=np.int64)
  np.testing.assert_array_equal(ss_left(a, v), np.searchsorted(a, v, side="left"))
  np.testing.assert_array_equal(ss_right(a, v), np.searchsorted(a, v, side="right"))
  assert int(ss_left(a, 2)) == int(np.searchsorted(a, 2, side="left"))
  assert int(ss_right(a, 2)) == int(np.searchsorted(a, 2, side="right"))

  # Empty array
  empty = np.empty(0, dtype=np.int64)
  np.testing.assert_array_equal(ss_left(empty, v), np.zeros(len(v), dtype=np.int64))

  # Floats with -inf, -0.0, +0.0, +inf, NaN
  af = np.array([-np.inf, -1.0, 0.0, 2.5, np.inf, np.nan], dtype=np.float64)
  vf = np.array([-np.inf, -2.0, -0.0, 0.0, 2.5, 3.0, np.inf, np.nan], dtype=np.float64)
  np.testing.assert_array_equal(ss_left(af, vf), np.searchsorted(af, vf, side="left"))
  np.testing.assert_array_equal(ss_right(af, vf), np.searchsorted(af, vf, side="right"))

  # Fused inside comprehension (interval overlap count)
  starts = np.array([10, 20, 30, 50, 80], dtype=np.int64)
  ends = np.array([15, 28, 45, 60, 90], dtype=np.int64)
  q_s = np.array([12, 25, 48], dtype=np.int64)
  q_e = np.array([35, 55, 85], dtype=np.int64)

  @pk.jit
  def count_overlaps(ex_s, ex_e, qs, qe):
    # Number of sorted non-overlapping exons overlapping [qs[i], qe[i])
    return np.searchsorted(ex_s, qe, side="left") - np.searchsorted(ex_e, qs, side="right")

  np.testing.assert_array_equal(
    count_overlaps(starts, ends, q_s, q_e),
    np.searchsorted(starts, q_e, side="left") - np.searchsorted(ends, q_s, side="right"),
  )


# ---------------------------------------------------------------------------
# 2. Stable parallel np.sort / np.argsort / np.unique across all dtypes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
  "dtype",
  [
    np.bool_,
    np.int8,
    np.uint8,
    np.int16,
    np.uint16,
    np.int32,
    np.uint32,
    np.int64,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
  ],
)
def test_sort_argsort_all_dtypes_and_edge_cases(dtype):
  rng = np.random.default_rng(51)

  @pk.jit
  def do_sort(x):
    return np.sort(x), np.argsort(x)

  # Empty & length-1
  e0 = np.empty(0, dtype=dtype)
  s0, o0 = do_sort(e0)
  assert len(s0) == 0 and len(o0) == 0
  e1 = np.array([1], dtype=dtype)
  s1, o1 = do_sort(e1)
  np.testing.assert_array_equal(s1, e1)
  np.testing.assert_array_equal(o1, np.array([0], dtype=np.int64))

  # Small (insertion sort path) and medium (radix sort path)
  for n in (25, 500):
    if dtype is np.bool_:
      x = rng.integers(0, 2, size=n).astype(np.bool_)
    elif np.issubdtype(dtype, np.integer):
      info = np.iinfo(dtype)
      lo = max(info.min, -1000)
      hi = min(info.max, 1000)
      x = rng.integers(lo, hi, size=n, dtype=dtype)
      x[0] = info.min
      x[1] = info.max
    else:
      x = rng.standard_normal(n).astype(dtype)
      x[0] = np.nan
      x[1] = -np.inf
      x[2] = np.inf
      x[3] = dtype(-0.0)
      x[4] = dtype(0.0)
      x[5] = np.nan
    s, o = do_sort(x)
    ref_o = np.argsort(x, kind="stable")
    ref_s = x[ref_o]
    if np.issubdtype(dtype, np.floating):
      np.testing.assert_array_equal(np.isnan(s), np.isnan(ref_s))
      fin = ~np.isnan(ref_s)
      np.testing.assert_array_equal(s[fin], ref_s[fin])
    else:
      np.testing.assert_array_equal(s, ref_s)
    # Exact stability on duplicate keys
    np.testing.assert_array_equal(o, ref_o)


def test_sort_parallel_large_2d_and_unique():
  rng = np.random.default_rng(99)
  # Large parallel radix sort (n = 80_000 triggers multi-chunk parallel radix)
  big = rng.integers(-50000, 50000, size=80_000, dtype=np.int64)

  @pk.jit
  def sort_and_args(x):
    return np.sort(x), np.argsort(x)

  s_ser, o_ser = sort_and_args(big, _backend="c")
  s_par, o_par = sort_and_args(big, _backend="multicore")
  ref_o = np.argsort(big, kind="stable")
  np.testing.assert_array_equal(o_ser, ref_o)
  np.testing.assert_array_equal(o_par, ref_o)
  np.testing.assert_array_equal(s_par, big[ref_o])

  # 2D sort along axis=0 and axis=-1
  mat = rng.standard_normal((12, 17)).astype(np.float32)

  @pk.jit
  def sort_axes(m):
    return np.sort(m, axis=0), np.sort(m, axis=-1), np.argsort(m, axis=1)

  s0, s1, o1 = sort_axes(mat)
  np.testing.assert_array_equal(s0, np.sort(mat, axis=0))
  np.testing.assert_array_equal(s1, np.sort(mat, axis=-1))
  np.testing.assert_array_equal(o1, np.argsort(mat, axis=1, kind="stable"))

  # np.unique with return_index and return_counts (k-mer counting pattern!)
  kmers = np.array([42, 7, 42, 99, 7, 42, 13, 99], dtype=np.uint64)

  @pk.jit
  def count_kmers(xs):
    return np.unique(xs, return_index=True, return_counts=True)

  u, idx, cnt = count_kmers(kmers)
  ref_u, ref_idx, ref_cnt = np.unique(kmers, return_index=True, return_counts=True)
  np.testing.assert_array_equal(u, ref_u)
  np.testing.assert_array_equal(idx, ref_idx)
  np.testing.assert_array_equal(cnt, ref_cnt)


# ---------------------------------------------------------------------------
# 3. SortedIndex & FrozenHashTable (CPU + GPU)
# ---------------------------------------------------------------------------


def test_sorted_index_and_frozen_hashtable():
  keys = np.array([100, 10, 50, 10, 75, 50, 50], dtype=np.int64)
  vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype=np.float32)
  si = SortedIndex.from_unsorted(keys, vals)

  @pk.jit
  def query_si(idx, queries):
    n = len(queries)
    out = np.empty(n, dtype=np.float32)
    hits = np.empty(n, dtype=np.bool_)
    for i in range(n):
      q = queries[i]
      hits[i] = q in idx
      out[i] = idx.get(q, np.float32(-1.0))
    r_lo, r_hi = idx.range(50, 76)
    return out, hits, r_lo, r_hi, len(idx)

  qs = np.array([5, 10, 50, 60, 75, 100, 200], dtype=np.int64)
  out, hits, r_lo, r_hi, sz = query_si(si, qs)
  np.testing.assert_array_equal(hits, np.array([False, True, True, False, True, True, False]))
  np.testing.assert_allclose(out, np.array([-1.0, 2.0, 3.0, -1.0, 5.0, 1.0, -1.0], dtype=np.float32))
  assert (int(r_lo), int(r_hi)) == si.range(50, 76)
  assert sz == len(keys)

  # FrozenHashTable with int64 and uint64 keys + collisions + empty table
  u_keys = np.array([17, 1024, 9999991, -42, 0, 123456789], dtype=np.int64)
  u_vals = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5], dtype=np.float32)
  ht = FrozenHashTable.from_items(u_keys, u_vals)

  @pk.jit
  def query_ht(table, queries):
    n = len(queries)
    out = np.empty(n, dtype=np.float32)
    hits = np.empty(n, dtype=np.bool_)
    for i in range(n):
      q = queries[i]
      hits[i] = q in table
      out[i] = table.get(q, np.float32(-9.0))
    return out, hits

  q_ht = np.array([17, 18, -42, 0, 9999991, 555], dtype=np.int64)
  ht_out, ht_hits = query_ht(ht, q_ht)
  np.testing.assert_array_equal(ht_hits, np.array([True, False, True, True, True, False]))
  np.testing.assert_allclose(ht_out, np.array([1.5, -9.0, 4.5, 5.5, 3.5, -9.0], dtype=np.float32))

  # Empty FrozenHashTable & uint64 FrozenHashTable
  ht_empty = FrozenHashTable.from_items(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32))
  eo, eh = query_ht(ht_empty, q_ht)
  assert not np.any(eh)
  np.testing.assert_allclose(eo, np.full(len(q_ht), -9.0, dtype=np.float32))

  ht_u64 = FrozenHashTable.from_items(
    np.array([1, 1 << 62, (1 << 63) + 5], dtype=np.uint64),
    np.array([10.0, 20.0, 30.0], dtype=np.float32),
  )
  uo, uh = query_ht(ht_u64, np.array([1, 2, (1 << 63) + 5], dtype=np.uint64))
  np.testing.assert_array_equal(uh, np.array([True, False, True]))
  np.testing.assert_allclose(uo, np.array([10.0, -9.0, 30.0], dtype=np.float32))


@pytest.mark.parametrize("backend", ["cuda", "metal"])
def test_searchsorted_and_indices_on_gpu(backend):
  if backend == "cuda" and not os.environ.get("PARAKEET_CUDA_SIMULATE"):
    if pk.available_backends().get("cuda") != "ok":
      pytest.skip("CUDA not available")
  if backend == "metal" and pk.available_backends().get("metal") != "ok":
    pytest.skip("Metal not available")

  rng = np.random.default_rng(17)
  n_tab = 512
  keys = np.unique(rng.integers(0, 100_000, size=n_tab * 2, dtype=np.int64))[:n_tab]
  vals = rng.standard_normal(len(keys)).astype(np.float32)
  si = SortedIndex.from_unsorted(keys, vals)
  ht = FrozenHashTable.from_items(keys, vals)
  queries = rng.integers(0, 100_000, size=2048, dtype=np.int64)
  queries[:16] = keys[:16]

  @pk.jit(backend=backend)
  def gpu_lookup(s_idx, h_tab, qs):
    ss = np.searchsorted(s_idx.keys, qs, side="left")
    v_si = pk.map(lambda q: s_idx.get(q, np.float32(0.0)), qs)
    v_ht = pk.map(lambda q: h_tab.get(q, np.float32(0.0)), qs)
    return ss, v_si, v_ht

  si_d = pk.to_device(si, backend=backend)
  ht_d = pk.to_device(ht, backend=backend)
  qs_d = pk.to_device(queries, backend=backend)
  with pk.options(device_fallback="error", device_threshold=1):
    ss_h, v_si_h, v_ht_h = pk.to_host(gpu_lookup(si_d, ht_d, qs_d))

  np.testing.assert_array_equal(ss_h, np.searchsorted(si.keys, queries, side="left"))
  ref_vals = np.array([ht.get(int(q), np.float32(0.0)) for q in queries], dtype=np.float32)
  np.testing.assert_allclose(v_si_h, ref_vals, rtol=1e-6)
  np.testing.assert_allclose(v_ht_h, ref_vals, rtol=1e-6)


def test_sort_argsort_unique_float16_and_bfloat16():
  @pk.jit
  def sort_ops(x):
    s = np.sort(x)
    o = np.argsort(x)
    u, idx, inv, cnt = np.unique(x, return_index=True, return_inverse=True, return_counts=True)
    return s, o, u, idx, inv, cnt

  raw = np.array([3.5, -1.0, np.nan, -0.0, 0.0, -np.inf, np.inf, -1.0, 2.0, np.nan], dtype=np.float16)
  s, o, u, idx, inv, cnt = sort_ops(raw)
  ref_o = np.argsort(raw, kind="stable")
  ref_s = raw[ref_o]
  np.testing.assert_array_equal(o, ref_o)
  np.testing.assert_array_equal(np.isnan(s), np.isnan(ref_s))
  np.testing.assert_array_equal(s[~np.isnan(s)], ref_s[~np.isnan(ref_s)])
  ref_u, ref_idx, ref_inv, ref_cnt = np.unique(raw, return_index=True, return_inverse=True, return_counts=True)
  np.testing.assert_array_equal(np.isnan(u), np.isnan(ref_u))
  np.testing.assert_array_equal(u[~np.isnan(u)], ref_u[~np.isnan(ref_u)])
  np.testing.assert_array_equal(idx, ref_idx)
  np.testing.assert_array_equal(inv, ref_inv)
  np.testing.assert_array_equal(cnt, ref_cnt)

  ml_dtypes = pytest.importorskip("ml_dtypes")
  for n in (12, 200):
    rng = np.random.default_rng(222 + n)
    arr = rng.standard_normal(n).astype(ml_dtypes.bfloat16)
    arr[0] = ml_dtypes.bfloat16(np.nan)
    arr[1] = ml_dtypes.bfloat16(-np.inf)
    arr[2] = ml_dtypes.bfloat16(np.inf)
    arr[3] = ml_dtypes.bfloat16(-0.0)
    arr[4] = ml_dtypes.bfloat16(0.0)
    arr[5] = ml_dtypes.bfloat16(-1.5)
    arr[6] = ml_dtypes.bfloat16(-1.5)
    arr[7] = ml_dtypes.bfloat16(np.nan)
    s_bf, o_bf, u_bf, idx_bf, inv_bf, cnt_bf = sort_ops(arr)
    f32 = arr.astype(np.float32)
    ref_o_bf = np.argsort(f32, kind="stable")
    ref_s_bf = f32[ref_o_bf]
    np.testing.assert_array_equal(o_bf, ref_o_bf)
    s_f32 = s_bf.astype(np.float32)
    np.testing.assert_array_equal(np.isnan(s_f32), np.isnan(ref_s_bf))
    np.testing.assert_array_equal(s_f32[~np.isnan(s_f32)], ref_s_bf[~np.isnan(ref_s_bf)])
    ref_u_bf, ref_idx_bf, ref_inv_bf, ref_cnt_bf = np.unique(
      f32, return_index=True, return_inverse=True, return_counts=True
    )
    u_f32 = u_bf.astype(np.float32)
    np.testing.assert_array_equal(np.isnan(u_f32), np.isnan(ref_u_bf))
    np.testing.assert_array_equal(u_f32[~np.isnan(u_f32)], ref_u_bf[~np.isnan(ref_u_bf)])
    np.testing.assert_array_equal(idx_bf, ref_idx_bf)
    np.testing.assert_array_equal(inv_bf, ref_inv_bf)
    np.testing.assert_array_equal(cnt_bf, ref_cnt_bf)


def test_parallel_radix_argsort_active_passes_and_pool_reuse():
  @pk.jit
  def sort_indices(x):
    return np.argsort(x, kind="mergesort")

  rng = np.random.default_rng(913)
  with pk.options(backend="multicore", num_threads=2):
    # Exercise 0, 1, 2, 3, and 8 active byte passes across both single-chunk and multi-chunk sizes.
    for n in (65, 2049, 20000):
      eq = np.full(n, 777, dtype=np.int64)
      np.testing.assert_array_equal(sort_indices(eq), np.arange(n, dtype=np.int64))
      for nbits in (6, 12, 17, 62):
        arr = rng.integers(0, 1 << nbits, size=n, dtype=np.uint64)
        expected = np.argsort(arr, kind="stable")
        for _ in range(2):  # repeat to exercise slab pool reuse
          np.testing.assert_array_equal(sort_indices(arr), expected)

    # Non-unit and negative strides + float32 ties, -0.0, inf, NaN.
    raw = rng.standard_normal(18000).astype(np.float32)
    raw[:8] = np.array([np.nan, -0.0, 0.0, np.inf, -np.inf, np.nan, -0.0, 0.0], dtype=np.float32)
    for view in (raw, raw[::-1], raw[::3], raw[17000:50:-2]):
      np.testing.assert_array_equal(sort_indices(view), np.argsort(view, kind="stable"))


def test_cuda_argsort_device_resident():
  if not os.environ.get("PARAKEET_CUDA_SIMULATE") and pk.available_backends().get("cuda") != "ok":
    pytest.skip("CUDA not available")

  @pk.jit(backend="cuda")
  def gpu_sort_indices(x):
    return np.argsort(x, kind="mergesort")

  @pk.jit(backend="cuda")
  def gpu_rank_and_sort(x):
    y = x * np.float32(2.0) - np.float32(1.0)
    order = np.argsort(y, kind="mergesort")
    return y[order], order

  rng = np.random.default_rng(2026)
  with pk.options(backend="cuda", device_threshold=1, device_fallback="error"):
    for n in (0, 1, 17, 257, 2049, 20000):
      arr = rng.standard_normal(n).astype(np.float32)
      if n >= 6:
        arr[0], arr[1], arr[2], arr[3], arr[4], arr[5] = np.nan, -0.0, 0.0, np.inf, -np.inf, np.nan
      d_arr = pk.to_device(arr, backend="cuda")
      got = pk.to_host(gpu_sort_indices(d_arr))
      np.testing.assert_array_equal(got, np.argsort(arr, kind="stable"))
      if n > 0:
        eq = np.full(n, 3.25, dtype=np.float32)
        np.testing.assert_array_equal(pk.to_host(gpu_sort_indices(pk.to_device(eq, backend="cuda"))), np.arange(n))

    # End-to-end GPU-resident map -> argsort -> gather with DeviceArray input & output.
    vals = rng.standard_normal(20000).astype(np.float32)
    d_vals = pk.to_device(vals, backend="cuda")
    s_out, o_out = gpu_rank_and_sort(d_vals)
    y_ref = vals * np.float32(2.0) - np.float32(1.0)
    o_ref = np.argsort(y_ref, kind="stable")
    np.testing.assert_array_equal(pk.to_host(o_out), o_ref)
    np.testing.assert_array_equal(pk.to_host(s_out), y_ref[o_ref])

    # Negative-stride view on CUDA argsort.
    rev_in = rng.integers(-1000, 1000, size=5000, dtype=np.int64)[::-2]
    np.testing.assert_array_equal(pk.to_host(gpu_sort_indices(rev_in)), np.argsort(rev_in, kind="stable"))


def test_cuda_radix8_kernels_simulated():
  """Compile and execute the actual 8-bit SMEM-coalesced _RADIX_ARGSORT_CUDA C++ kernels
  under multi-threaded 256-thread block simulation (SIM_SHIM_TILED) across all 13 dtypes,
  special IEEE floats, exact tie stability, tile boundaries, multi-level scans, and strides."""
  import ctypes

  from parakeet.backends import cuda as cuda_mod
  from parakeet.backends import toolchain

  harness = r"""
#ifdef _WIN32
#define PARAKEET_SIM_EXPORT __declspec(dllexport)
#else
#define PARAKEET_SIM_EXPORT __attribute__((visibility("default")))
#endif

static void run_grid_256(unsigned int nblocks, void (*fn)(void*), void* ctx) {
  gridDim = {nblocks, 1u, 1u};
  blockDim = {256u, 1u, 1u};
  parakeet_sim_barrier.init(256);
  for (int w = 0; w < 8; ++w) parakeet_sim_warp_barriers[w].init(32);
  std::vector<std::thread> ts;
  ts.reserve(256);
  for (unsigned int t = 0u; t < 256u; ++t) {
    ts.emplace_back([t, nblocks, fn, ctx]() {
      threadIdx = {t, 0u, 0u};
      for (unsigned int b = 0u; b < nblocks; ++b) {
        parakeet_sim_barrier.wait();
        if (t == 0u) blockIdx = {b, 0u, 0u};
        parakeet_sim_barrier.wait();
        fn(ctx);
        parakeet_sim_barrier.wait();
      }
    });
  }
  for (auto& th : ts) th.join();
}

static void sim_scan_u32(std::vector<unsigned int>& data) {
  unsigned int len = (unsigned int)data.size();
  unsigned int g1 = (len + 1023u) / 1024u;
  if (g1 <= 1u) {
    struct Ctx { unsigned int* d; unsigned int n; unsigned int* s; } c{data.data(), len, nullptr};
    run_grid_256(1u, [](void* p) {
      auto* c = (Ctx*)p;
      parakeet_cu_scan_blk(c->d, c->n, c->s);
    }, &c);
    return;
  }
  std::vector<unsigned int> s1(g1, 0u);
  {
    struct Ctx { unsigned int* d; unsigned int n; unsigned int* s; } c{data.data(), len, s1.data()};
    run_grid_256(g1, [](void* p) {
      auto* c = (Ctx*)p;
      parakeet_cu_scan_blk(c->d, c->n, c->s);
    }, &c);
  }
  sim_scan_u32(s1);
  {
    struct Ctx { unsigned int* d; unsigned int n; const unsigned int* s; } c{data.data(), len, s1.data()};
    run_grid_256(g1, [](void* p) {
      auto* c = (Ctx*)p;
      parakeet_cu_scan_add(c->d, c->n, c->s);
    }, &c);
  }
}

extern "C" PARAKEET_SIM_EXPORT int sim_run_radix8_argsort(
    const unsigned char* data,
    long long data_off,
    long long data_stride,
    int dtype,
    unsigned int n,
    long long* final_out,
    int* out_active_passes) {
  if (n == 0u) { *out_active_passes = 0; return 0; }
  if (n == 1u) { final_out[0] = 0LL; *out_active_passes = 0; return 0; }
  int item = (dtype <= 2) ? 1 : ((dtype <= 4 || dtype == 11 || dtype == 12) ? 2 : ((dtype <= 6 || dtype == 9) ? 4 : 8));
  unsigned int nblocks = (n + 2047u) / 2048u;
  std::vector<unsigned long long> ka(n, 0ULL);
  unsigned long long diff = 0ULL;
  {
    struct Ctx {
      const unsigned char* data; long long off; long long stride; int dtype; unsigned int n;
      unsigned long long* ka; unsigned long long* diff;
    } c{data, data_off, data_stride, dtype, n, ka.data(), &diff};
    run_grid_256(nblocks, [](void* p) {
      auto* c = (Ctx*)p;
      parakeet_cu_radix_init(c->data, c->off, c->stride, c->dtype, c->n, c->ka, c->diff);
    }, &c);
  }
  int active[8];
  int n_active = 0;
  for (int b = 0; b < item; ++b) {
    if ((diff >> (b * 8)) & 0xFFULL) active[n_active++] = b;
  }
  *out_active_passes = n_active;
  if (n_active == 0) {
    struct Ctx { long long* out; unsigned int n; } c{final_out, n};
    run_grid_256(nblocks, [](void* p) {
      auto* c = (Ctx*)p;
      parakeet_cu_radix_iota(c->out, c->n);
    }, &c);
    return 0;
  }
  std::vector<unsigned int> hist(256u * nblocks, 0u);
  std::vector<unsigned long long> kb(n_active >= 2 ? n : 1u, 0ULL);
  std::vector<unsigned int> ia(n_active >= 2 ? n : 1u, 0u);
  std::vector<unsigned int> ib(n_active >= 3 ? n : 1u, 0u);
  unsigned long long* ksrc = ka.data();
  unsigned long long* kdst = kb.data();
  unsigned int* isrc = ib.data();
  unsigned int* idst = ia.data();
  for (int ap = 0; ap < n_active; ++ap) {
    unsigned int shift = (unsigned int)(active[ap] * 8);
    int is_first = (ap == 0) ? 1 : 0;
    int is_last = (ap == n_active - 1) ? 1 : 0;
    {
      struct Ctx {
        const unsigned long long* k; unsigned int n; unsigned int sh; unsigned int nb; unsigned int* h;
      } c{ksrc, n, shift, nblocks, hist.data()};
      run_grid_256(nblocks, [](void* p) {
        auto* c = (Ctx*)p;
        parakeet_cu_radix_hist8(c->k, c->n, c->sh, c->nb, c->h);
      }, &c);
    }
    sim_scan_u32(hist);
    {
      struct Ctx {
        const unsigned long long* ks; unsigned long long* kd;
        const unsigned int* is; unsigned int* id;
        long long* fout; const unsigned int* h;
        unsigned int n; unsigned int sh; unsigned int nb; int fi; int la;
      } c{ksrc, kdst, isrc, idst, final_out, hist.data(), n, shift, nblocks, is_first, is_last};
      run_grid_256(nblocks, [](void* p) {
        auto* c = (Ctx*)p;
        parakeet_cu_radix_scatter8(c->ks, c->kd, c->is, c->id, c->fout, c->h, c->n, c->sh, c->nb, c->fi, c->la);
      }, &c);
    }
    std::swap(ksrc, kdst);
    std::swap(isrc, idst);
  }
  return 0;
}
"""
  cpp_src = cuda_mod.SIM_SHIM_TILED + "\n" + cuda_mod._RADIX_ARGSORT_CUDA + "\n" + harness
  try:
    sim_drv = cuda_mod.SimulatorDriver()
  except pk.BackendUnavailable as exc:
    pytest.skip(str(exc))
  so_file = sim_drv._build(cpp_src, threaded=True)
  lib = toolchain.load(so_file)
  fn = lib.sim_run_radix8_argsort
  fn.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int32,
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_int32),
  ]
  fn.restype = ctypes.c_int32

  def run_sim(
    arr: np.ndarray, dtype_code: int, off: int = 0, stride: int = 1, n: int | None = None
  ) -> tuple[np.ndarray, int]:
    cnt = len(arr) if n is None else n
    out = np.full(cnt, -999, dtype=np.int64)
    passes = ctypes.c_int32(-1)
    rc = fn(arr.ctypes.data, off, stride, dtype_code, cnt, out.ctypes.data, ctypes.byref(passes))
    assert rc == 0
    return out, int(passes.value)

  rng = np.random.default_rng(1555)
  dtype_cases = [
    (np.bool_, 0),
    (np.int8, 1),
    (np.uint8, 2),
    (np.int16, 3),
    (np.uint16, 4),
    (np.int32, 5),
    (np.uint32, 6),
    (np.int64, 7),
    (np.uint64, 8),
    (np.float32, 9),
    (np.float64, 10),
    (np.float16, 11),
  ]
  # 1. All 12 NumPy dtypes on multi-tile + tail inputs (n=2055), plus tile-boundary sizes on 1/2/4/8-byte dtypes.
  boundary_dtypes = {np.uint8, np.float16, np.float32, np.float64}
  for dt, code in dtype_cases:
    sizes = (1, 17, 257, 2047, 2048, 2049) if dt in boundary_dtypes else (2055,)
    for n in sizes:
      if dt is np.bool_:
        arr = rng.integers(0, 2, size=n).astype(dt)
      elif np.issubdtype(dt, np.integer):
        info = np.iinfo(dt)
        arr = rng.integers(info.min, info.max, size=n, dtype=dt, endpoint=True)
        if n >= 4:
          arr[0], arr[1], arr[2], arr[3] = info.max, info.min, arr[n // 2], arr[n // 2]
      else:
        arr = rng.standard_normal(n).astype(dt)
        if n >= 8:
          arr[:8] = np.array([np.nan, -0.0, 0.0, np.inf, -np.inf, np.nan, -0.0, 0.0], dtype=dt)
      got, _ = run_sim(arr, code)
      np.testing.assert_array_equal(got, np.argsort(arr, kind="stable"))

  # 2. bfloat16 (dtype code 12) if ml_dtypes is available.
  try:
    import ml_dtypes

    bf = rng.standard_normal(2055).astype(ml_dtypes.bfloat16)
    bf[:8] = np.array([np.nan, -0.0, 0.0, np.inf, -np.inf, np.nan, -1.5, -1.5], dtype=np.float32).astype(
      ml_dtypes.bfloat16
    )
    got_bf, _ = run_sim(bf, 12)
    np.testing.assert_array_equal(got_bf, np.argsort(bf.astype(np.float32), kind="stable"))
  except ImportError:
    pass

  # 3. Exercise 0, 1, 2, 3, and 6 active byte passes + multi-level scan (n=8500 -> nblocks=5, hist_len=1280 > 1024).
  eq = np.full(4097, 42, dtype=np.int64)
  got_eq, p_eq = run_sim(eq, 7)
  assert p_eq == 0
  np.testing.assert_array_equal(got_eq, np.arange(4097, dtype=np.int64))

  for nbits, exp_passes in ((6, 1), (14, 2), (22, 3), (42, 6)):
    arr_u = rng.integers(0, 1 << nbits, size=8500, dtype=np.uint64)
    got_u, p_u = run_sim(arr_u, 8)
    assert p_u == exp_passes
    np.testing.assert_array_equal(got_u, np.argsort(arr_u, kind="stable"))

  # 4. Negative & non-unit stride (exercises data_off and data_stride < 0).
  raw = rng.standard_normal(5000).astype(np.float64)
  raw[10] = np.nan
  raw[20] = -0.0
  raw[30] = 0.0
  view = raw[4999:10:-2]
  got_s, _ = run_sim(raw, 10, off=4999, stride=-2, n=len(view))
  np.testing.assert_array_equal(got_s, np.argsort(view, kind="stable"))


def test_pandas_ffill_bfill_interpolate_parallel_scan():
  import parakeet.arrow as pa_pk
  import parakeet.pandas as ppd

  @pk.jit
  def run_fills(s_masked, s_float):
    return (
      s_masked.ffill(),
      s_masked.bfill(),
      s_float.ffill(),
      s_float.bfill(),
      s_masked.interpolate(),
      s_float.interpolate(),
    )

  rng = np.random.default_rng(1555)
  for backend in ("multicore", "cuda"):
    if (
      backend == "cuda" and not os.environ.get("PARAKEET_CUDA_SIMULATE") and pk.available_backends().get("cuda") != "ok"
    ):
      continue
    with pk.options(backend=backend, device_threshold=1, device_fallback="error"):
      for n in (0, 1, 16, 4097):
        x = rng.standard_normal(n).astype(np.float64)
        v = rng.random(n) > 0.3
        if n >= 3:
          v[0] = False
          v[-1] = False
        xf = np.where(v, x, np.nan)
        sm = ppd.Series(pa_pk.MaskedArray(x, v), name="m")
        sf = ppd.Series(xf, name="f")
        if backend == "cuda":
          sm = pk.to_device(sm, backend="cuda")
          sf = pk.to_device(sf, backend="cuda")
        fm, bm, ff, bf, im, ifl = pk.to_host(run_fills(sm, sf)) if backend == "cuda" else run_fills(sm, sf)

        # Reference sequential ffill / bfill / interpolate
        ref_fm = np.zeros(n, dtype=np.float64)
        ref_fm_v = np.zeros(n, dtype=np.bool_)
        has, last = False, 0.0
        for i in range(n):
          if v[i]:
            last, has = float(x[i]), True
          ref_fm[i], ref_fm_v[i] = last, has

        ref_bm = np.zeros(n, dtype=np.float64)
        ref_bm_v = np.zeros(n, dtype=np.bool_)
        has, nxt = False, 0.0
        for i in range(n - 1, -1, -1):
          if v[i]:
            nxt, has = float(x[i]), True
          ref_bm[i], ref_bm_v[i] = nxt, has

        np.testing.assert_array_equal(fm.values.valid, ref_fm_v)
        np.testing.assert_allclose(fm.values.data, ref_fm, rtol=0, atol=0)
        np.testing.assert_array_equal(bm.values.valid, ref_bm_v)
        np.testing.assert_allclose(bm.values.data, ref_bm, rtol=0, atol=0)

        ref_ff = np.where(ref_fm_v, ref_fm, np.nan)
        ref_bf = np.where(ref_bm_v, ref_bm, np.nan)
        np.testing.assert_allclose(ff.values, ref_ff, equal_nan=True)
        np.testing.assert_allclose(bf.values, ref_bf, equal_nan=True)
        np.testing.assert_allclose(im.values, ifl.values, equal_nan=True)
        if n > 0 and np.any(v):
          valid_pos = np.nonzero(v)[0]
          ref_interp = np.interp(np.arange(n, dtype=np.float64), valid_pos.astype(np.float64), x[valid_pos])
          ref_interp[: valid_pos[0]] = np.nan
          np.testing.assert_allclose(im.values, ref_interp, rtol=1e-12, equal_nan=True)
