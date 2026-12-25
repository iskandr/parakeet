"""Tests for Vec-append pre-sizing, dense bitmask/direct-map GroupMap, memoize_gather, and PTX clz/ctz."""

from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.ptx import emit_ptx_kernel, verify_ptx

_SKIP_WIN32_SIM = pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX C++")


def test_vec_presize_fresh_and_existing_list_append():
  @par.jit
  def build_fresh(x):
    out = []
    for i in range(len(x)):
      out.append(x[i] * np.int64(3) + np.int64(1))
    return np.asarray(out)

  @par.jit
  def build_with_prefix_and_offset(x, start):
    out = []
    out.append(np.int64(-7))
    out.append(np.int64(-5))
    for i in range(start, len(x)):
      out.append(x[i] + np.int64(10))
    return np.asarray(out)

  @par.jit
  def build_conditional_and_double(x):
    out = []
    for i in range(len(x)):
      if x[i] % np.int64(2) == 0:
        out.append(x[i])
      out.append(x[i] + np.int64(100))
    return np.asarray(out)

  x = np.arange(512, dtype=np.int64)
  sp = build_fresh.specialize(x)
  # Fresh vec append loop must lift to a parallel map without realloc doubling.
  assert "parallel[map]" in sp.ir or "map " in sp.ir
  np.testing.assert_array_equal(build_fresh(x), x * 3 + 1)
  np.testing.assert_array_equal(build_fresh(np.empty(0, dtype=np.int64)), np.empty(0, dtype=np.int64))

  got_off = build_with_prefix_and_offset(x, np.int64(10))
  expected_off = np.concatenate((np.array([-7, -5], dtype=np.int64), x[10:] + 10))
  np.testing.assert_array_equal(got_off, expected_off)
  # 0-trip when start >= len(x)
  np.testing.assert_array_equal(build_with_prefix_and_offset(x, np.int64(600)), np.array([-7, -5], dtype=np.int64))

  got_cd = build_conditional_and_double(x[:20])
  ref_cd = []
  for v in x[:20]:
    if v % 2 == 0:
      ref_cd.append(v)
    ref_cd.append(v + 100)
  np.testing.assert_array_equal(got_cd, np.array(ref_cd, dtype=np.int64))


def test_defaultdict_set_bitmask_signed_unsigned_and_boundaries():
  @par.jit
  def query_sums(ks, vs, qs):
    d = defaultdict(set)
    for i in range(len(ks)):
      d[ks[i]].add(vs[i])
    return par.map(lambda q: np.sum(d.get(q, ())), qs)

  @par.jit
  def items_order(ks, vs):
    d = defaultdict(set)
    for i in range(len(ks)):
      d[ks[i]].add(vs[i])
    out_k = np.empty(len(d), dtype=ks.dtype)
    out_s = np.empty(len(d), dtype=np.int64)
    pos = 0
    for k, b in d.items():
      out_k[pos] = k
      out_s[pos] = np.sum(b)
      pos = pos + 1
    return out_k, out_s

  rng = np.random.default_rng(42)

  # 1. Signed negative keys & values within 64-bit bitmask domain (v_diff == 63 boundary).
  ks_neg = rng.integers(-500, 500, size=2048, dtype=np.int64)
  vs_neg = rng.integers(-32, 32, size=2048, dtype=np.int64)
  qs_neg = rng.integers(-600, 600, size=4096, dtype=np.int64)
  ref = defaultdict(set)
  for k, v in zip(ks_neg, vs_neg):
    ref[int(k)].add(int(v))
  expected = np.array([sum(ref.get(int(q), ())) for q in qs_neg], dtype=np.int64)
  np.testing.assert_array_equal(query_sums(ks_neg, vs_neg, qs_neg), expected)

  # Insertion order preserved via lazy _bitmask_perm
  ord_k, ord_s = items_order(ks_neg, vs_neg)
  np.testing.assert_array_equal(ord_k, np.array(list(ref.keys()), dtype=np.int64))
  np.testing.assert_array_equal(ord_s, np.array([sum(ref[int(k)]) for k in ref.keys()], dtype=np.int64))

  # 2. v_diff == 64 triggers composite radix-sort fallback cleanly (still with direct_map!).
  ks_fb = rng.integers(0, 128, size=1024, dtype=np.int64)
  vs_fb = rng.integers(0, 65, size=1024, dtype=np.int64)  # span = 65 -> v_diff == 64
  vs_fb[0] = 0
  vs_fb[1] = 64
  qs_fb = rng.integers(-5, 135, size=1024, dtype=np.int64)
  ref_fb = defaultdict(set)
  for k, v in zip(ks_fb, vs_fb):
    ref_fb[int(k)].add(int(v))
  np.testing.assert_array_equal(
    query_sums(ks_fb, vs_fb, qs_fb), np.array([sum(ref_fb.get(int(q), ())) for q in qs_fb], dtype=np.int64)
  )

  # 3. Large key span (> 262144) triggers hash-table fallback cleanly.
  ks_sp = np.array([10, 10_000_000, 10, -5_000_000, 10_000_000], dtype=np.int64)
  vs_sp = np.array([3, 7, 3, 2, 9], dtype=np.int64)
  qs_sp = np.array([10, 99, 10_000_000, -5_000_000, 10, 10, 10, 10, 10, 10], dtype=np.int64)
  np.testing.assert_array_equal(query_sums(ks_sp, vs_sp, qs_sp), np.array([3, 0, 16, 2, 3, 3, 3, 3, 3, 3]))

  # 4. Unsigned uint64 keys/values in bitmask fast path + insertion order.
  ks_u = np.array([50, 10, 50, 30, 10], dtype=np.uint64)
  vs_u = np.array([100, 105, 102, 100, 105], dtype=np.uint64)
  uk, us = items_order(ks_u, vs_u)
  np.testing.assert_array_equal(uk, np.array([50, 10, 30], dtype=np.uint64))
  np.testing.assert_array_equal(us, np.array([202, 105, 100], dtype=np.int64))


def test_defaultdict_list_int_float_direct_map_and_misses():
  @par.jit
  def list_int_float_queries(ks, vs, fvs, qs):
    dl = defaultdict(list)
    di = defaultdict(int)
    df = defaultdict(float)
    for i in range(len(ks)):
      dl[ks[i]].append(vs[i])
      di[ks[i]] += vs[i]
      df[ks[i]] += fvs[i]
    out_l = par.map(lambda q: np.sum(dl.get(q, ())), qs)
    out_i = par.map(lambda q: di.get(q, np.int64(0)), qs)
    out_f = par.map(lambda q: df.get(q, np.float64(0.0)), qs)
    return out_l, out_i, out_f

  rng = np.random.default_rng(7)
  ks = rng.integers(-100, 100, size=1024, dtype=np.int64)
  vs = rng.integers(-50, 50, size=1024, dtype=np.int64)
  fvs = rng.standard_normal(1024).astype(np.float64)
  qs = rng.integers(-120, 120, size=2048, dtype=np.int64)

  rl = defaultdict(list)
  ri = defaultdict(int)
  rf = defaultdict(float)
  for k, v, fv in zip(ks, vs, fvs):
    rl[int(k)].append(int(v))
    ri[int(k)] += int(v)
    rf[int(k)] += float(fv)

  ol, oi, of = list_int_float_queries(ks, vs, fvs, qs)
  np.testing.assert_array_equal(ol, np.array([sum(rl.get(int(q), ())) for q in qs], dtype=np.int64))
  np.testing.assert_array_equal(oi, np.array([ri.get(int(q), 0) for q in qs], dtype=np.int64))
  np.testing.assert_allclose(of, np.array([rf.get(int(q), 0.0) for q in qs], dtype=np.float64), rtol=1e-12, atol=1e-12)


def test_memoize_gather_general_user_combiner_and_2d_table():
  # 1. Arbitrary user-defined combiner on defaultdict(set) (must not hard-wire fixed operators).
  @par.jit
  def custom_postings(ks, vs, qs):
    d = defaultdict(set)
    for i in range(len(ks)):
      d[ks[i]].add(vs[i])
    return par.map(
      lambda q: par.reduce(
        lambda a, b: (a + b * b + np.int64(3)) ^ (b << np.int64(2)),
        d.get(q, ()),
        init=np.int64(5),
      ),
      qs,
    )

  # 2. 2-D table row reduction indexed by repeated queries.
  @par.jit
  def table_row_query(table, idx):
    return par.map(lambda r: np.sum(np.exp(table[r])), idx)

  rng = np.random.default_rng(123)
  ks = rng.integers(0, 64, size=1024, dtype=np.int64)
  vs = rng.integers(0, 32, size=1024, dtype=np.int64)
  qs = rng.integers(-4, 72, size=1024, dtype=np.int64)  # Q = 1024 > 2 * 64 -> triggers memoize_gather

  sp = custom_postings.specialize(ks, vs, qs)
  assert "mg_cache" in sp.ir

  ref_d = defaultdict(set)
  for k, v in zip(ks, vs):
    ref_d[int(k)].add(int(v))
  expected = []
  for q in qs:
    acc = np.int64(5)
    for b in sorted(ref_d.get(int(q), ())):
      bv = int(b)
      acc = np.int64((int(acc) + bv * bv + 3) ^ (bv << 2))
    expected.append(acc)
  expected_arr = np.array(expected, dtype=np.int64)

  np.testing.assert_array_equal(custom_postings(ks, vs, qs), expected_arr)
  # Pure-compiled blas=False parity
  with par.options(blas=False):
    np.testing.assert_array_equal(custom_postings(ks, vs, qs), expected_arr)
  # Small query count (Q <= 2 * U) takes un-memoized path cleanly
  np.testing.assert_array_equal(custom_postings(ks, vs, qs[:10]), expected_arr[:10])
  # All-missing queries & empty map
  np.testing.assert_array_equal(
    custom_postings(ks, vs, np.full(256, 999, dtype=np.int64)), np.full(256, 5, dtype=np.int64)
  )
  np.testing.assert_array_equal(
    custom_postings(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), qs[:16]),
    np.full(16, 5, dtype=np.int64),
  )

  # 2-D table memoization check
  table = rng.standard_normal((32, 64)).astype(np.float64)
  idx = rng.integers(0, 32, size=512, dtype=np.int64)
  sp_t = table_row_query.specialize(table, idx)
  assert "mg_cache" in sp_t.ir
  np.testing.assert_allclose(table_row_query(table, idx), np.sum(np.exp(table[idx]), axis=1), rtol=1e-12)


def test_memoize_gather_soundness_guards_empty_and_intdiv():
  # Fold with empty=ValueError (np.min) must NOT spuriously evaluate unused missing slot -1.
  @par.jit
  def min_queries(ks, vs, qs):
    d = defaultdict(set)
    for i in range(len(ks)):
      d[ks[i]].add(vs[i])
    return par.map(lambda q: np.min(d.get(q, ())), qs)

  # Integer division by bucket length must NOT SIGFPE on unused missing slot -1.
  @par.jit
  def mean_int_queries(ks, vs, qs):
    d = defaultdict(set)
    for i in range(len(ks)):
      d[ks[i]].add(vs[i])
    return par.map(lambda q: np.sum(d.get(q, ())) // len(d.get(q, ())), qs)

  ks = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
  vs = np.array([10, 4, 20, 8, 30, 6], dtype=np.int64)
  qs_present = np.tile(np.array([0, 1, 2], dtype=np.int64), 20)

  np.testing.assert_array_equal(min_queries(ks, vs, qs_present), np.tile([4, 8, 6], 20))
  np.testing.assert_array_equal(mean_int_queries(ks, vs, qs_present), np.tile([7, 14, 18], 20))
  with pytest.raises(ValueError):
    min_queries(ks, vs, np.array([0, 99], dtype=np.int64))


@_SKIP_WIN32_SIM
def test_cuda_simulate_postings_and_ptx_clz_ctz(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  CudaDevice._instance = None
  try:

    @par.jit
    def grouped_sum(ks, vs, qs):
      d = defaultdict(set)
      for i in range(len(ks)):
        d[ks[i]].add(vs[i])
      return par.map(lambda q: np.sum(d.get(q, ())), qs)

    @par.jit
    def grouped_custom(ks, vs, qs):
      d = defaultdict(set)
      for i in range(len(ks)):
        d[ks[i]].add(vs[i])
      return par.map(
        lambda q: par.reduce(lambda a, b: a + b * b, d.get(q, ()), init=np.int64(1)),
        qs,
      )

    @par.jit
    def bitops_u(x):
      return par.ctz(x) + par.clz(x)

    rng = np.random.default_rng(99)
    ks = rng.integers(0, 64, size=512, dtype=np.int64)
    vs = rng.integers(0, 32, size=512, dtype=np.int64)
    qs = rng.integers(-2, 70, size=512, dtype=np.int64)
    ref = defaultdict(set)
    for k, v in zip(ks, vs):
      ref[int(k)].add(int(v))
    exp_sum = np.array([sum(ref.get(int(q), ())) for q in qs], dtype=np.int64)
    exp_cust = np.array([1 + sum(b * b for b in ref.get(int(q), ())) for q in qs], dtype=np.int64)

    with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
      np.testing.assert_array_equal(np.asarray(grouped_sum(ks, vs, qs)), exp_sum)
      np.testing.assert_array_equal(np.asarray(grouped_custom(ks, vs, qs)), exp_cust)

      # Direct PTX emission + verification for u32 and u64 clz/ctz (including zero!).
      for dtype, brev_op, clz_op in ((np.uint32, "brev.b32", "clz.b32"), (np.uint64, "brev.b64", "clz.b64")):
        arr = np.array([0, 1, 2, 8, 255, 1 << 20], dtype=dtype)
        sp_b = bitops_u.specialize(arr)
        plans = [k.device for k in sp_b.module.kernels if k.device is not None]
        assert plans
        ptx = emit_ptx_kernel(plans[0])
        assert ptx is not None
        verify_ptx(ptx)
        assert brev_op in ptx and clz_op in ptx
  finally:
    CudaDevice._instance = None
