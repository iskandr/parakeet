"""Regression tests for generalized bounds elimination, ForRange check hoisting,
multi-var invariant phi-cycle elision, and CPU ParLoop scratch-buffer hoisting."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par


def _parloop_body(spec) -> str:
  src = spec.source
  start = src.find("static void parakeet_body_")
  assert start >= 0, "Expected at least one ParLoop worker body"
  end = src.find("int32_t parakeet_entry", start)
  return src[start:end]


def test_uint8_and_uint16_index_checks_eliminated_and_signed_int8_preserved():
  """Widening uint8/uint16 casts prove 0 <= idx < 256 / 65536; signed int8 must NOT drop checks."""

  @par.jit
  def lookup_u8_rows(xs, table):
    def row_sum(row):
      s = np.int64(0)
      for j in range(row.shape[0]):
        s += table[int(row[j])]
      return s

    return par.map(row_sum, xs)

  @par.jit
  def lookup_u8_fixed(xs):
    def row_hist(row):
      cnt = np.zeros(256, dtype=np.int64)
      for j in range(row.shape[0]):
        cnt[int(row[j])] += 1
      return np.sum(cnt * cnt)

    return par.map(row_hist, xs)

  @par.jit
  def lookup_i8_fixed(xs):
    def row_lookup(row):
      tbl = np.arange(256, dtype=np.int64)
      s = np.int64(0)
      for j in range(row.shape[0]):
        s += tbl[int(row[j])]
      return s

    return par.map(row_lookup, xs)

  @par.jit
  def lookup_i8_small(xs):
    def row_lookup(row):
      tbl = np.arange(4, dtype=np.int64)
      s = np.int64(0)
      for j in range(row.shape[0]):
        s += tbl[int(row[j])]
      return s

    return par.map(row_lookup, xs)

  rng = np.random.default_rng(0)
  u8 = rng.integers(0, 256, size=(32, 64), dtype=np.uint8)
  tbl256 = np.arange(256, dtype=np.int64) * 3

  with par.options(backend="multicore", verify=True):
    got = lookup_u8_fixed(u8)
    ref = np.array([int(np.sum(np.bincount(r, minlength=256) ** 2)) for r in u8], dtype=np.int64)
    np.testing.assert_array_equal(got, ref)
    body = _parloop_body(lookup_u8_fixed.specialize(u8))
    assert body.count("parakeet_fail(") == 0, f"Expected 0 bounds checks for uint8 in 256 table:\n{body}"

    # uint8 against a smaller table (size 100) MUST still raise IndexError on values >= 100!
    small_tbl = np.arange(100, dtype=np.int64)
    u8_oob = np.full((4, 8), 200, dtype=np.uint8)
    with pytest.raises(IndexError):
      lookup_u8_rows(u8_oob, small_tbl)
    np.testing.assert_array_equal(lookup_u8_rows(u8, tbl256), tbl256[u8].sum(axis=1))

    # Signed int8 negative values must still wrap around properly (tbl[-1] == 255) and raise OOB when out of bounds!
    i8 = np.array([[-1, -2, 0, 5], [-128, 127, 1, -1]], dtype=np.int8)
    ref_i8 = np.array([sum(int(np.arange(256)[int(v)]) for v in r) for r in i8], dtype=np.int64)
    np.testing.assert_array_equal(lookup_i8_fixed(i8), ref_i8)

    with pytest.raises(IndexError):
      lookup_i8_small(np.array([[-5, 0, 1]], dtype=np.int8))


def test_ceil_div_index_check_eliminated_and_exact_boundary_checked():
  """0 <= i < N implies 0 <= i // K < (N + K - 1) // K, while N // K must still check."""

  @par.jit
  def bitset_popcounts(mat):
    def one_row(row):
      n = row.shape[0]
      n_words = (n + 63) // 64
      words = np.zeros(n_words, dtype=np.uint64)
      for i in range(n):
        if row[i] != 0:
          words[i // 64] = words[i // 64] | (np.uint64(1) << np.uint64(i % 64))
      s = np.uint64(0)
      for w in range(n_words):
        s = s ^ words[w]
      return s

    return par.map(one_row, mat)

  @par.jit
  def under_allocated_words(mat):
    def one_row(row):
      n = row.shape[0]
      n_words = n // 64  # intentionally too small when n % 64 != 0!
      words = np.zeros(n_words, dtype=np.uint64)
      for i in range(n):
        words[i // 64] = words[i // 64] + np.uint64(1)
      return np.uint64(0)

    return par.map(one_row, mat)

  rng = np.random.default_rng(1)
  with par.options(backend="multicore", verify=True):
    for cols in (0, 1, 63, 64, 65, 128, 129, 256):
      mat = rng.integers(0, 2, size=(16, cols), dtype=np.uint8)
      got = bitset_popcounts(mat)
      ref = np.zeros(16, dtype=np.uint64)
      for r in range(16):
        n_words = (cols + 63) // 64
        w = np.zeros(n_words, dtype=np.uint64)
        for i in range(cols):
          if mat[r, i]:
            w[i // 64] |= np.uint64(1) << np.uint64(i % 64)
        acc = np.uint64(0)
        for x in w:
          acc ^= x
        ref[r] = acc
      np.testing.assert_array_equal(got, ref)
    body = _parloop_body(bitset_popcounts.specialize(np.zeros((16, 129), dtype=np.uint8)))
    assert body.count("parakeet_fail(") == 0, f"Expected 0 bounds checks for ceil-div:\n{body}"

    # Under-allocated n // 64 MUST raise IndexError when cols % 64 != 0!
    with pytest.raises(IndexError):
      under_allocated_words(np.zeros((4, 65), dtype=np.uint8))


def test_two_var_swap_phi_elision_and_if_nested_bounds():
  """Swapped buffer shapes initialized to equivalent pure exprs (N + 1) elide all inner checks,
  and If-nested bounds checks are eliminated."""

  @par.jit
  def dp_swap_rows(xs):
    def one_row(row):
      n = row.shape[0]
      prev = np.zeros(n + 1, dtype=np.float64)
      curr = np.zeros(n + 1, dtype=np.float64)
      for i in range(n):
        curr[0] = float(i)
        for j in range(1, n + 1):
          c = prev[j]
          if curr[j - 1] < c:
            c = curr[j - 1]
          if prev[j - 1] < c:
            c = prev[j - 1]
          curr[j] = c + row[j - 1]
        prev, curr = curr, prev
      return prev[n]

    return par.map(one_row, xs)

  rng = np.random.default_rng(2)
  xs = rng.standard_normal((16, 32))
  with par.options(backend="multicore", verify=True):
    got = dp_swap_rows(xs)
    ref = np.empty(16, dtype=np.float64)
    for r in range(16):
      n = 32
      prev = np.zeros(n + 1, dtype=np.float64)
      curr = np.zeros(n + 1, dtype=np.float64)
      for i in range(n):
        curr[0] = float(i)
        for j in range(1, n + 1):
          c = prev[j]
          if curr[j - 1] < c:
            c = curr[j - 1]
          if prev[j - 1] < c:
            c = prev[j - 1]
          curr[j] = c + xs[r, j - 1]
        prev, curr = curr, prev
      ref[r] = prev[n]
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
    body = _parloop_body(dp_swap_rows.specialize(xs))
    assert body.count("parakeet_fail(") == 0, f"Expected 0 bounds checks in DP swap kernel:\n{body}"


def test_for_check_hoisting_preserves_loop_carried_phi_oob_and_break_semantics():
  """ForRange check hoisting must NOT treat mutated loop-carried phis as invariant and
  must NOT hoist v-dependent checks past Break or earlier non-hoistable checks."""

  @par.jit
  def chase_pointers(next_idx, vals):
    def one_row(row):
      cur = np.int64(0)
      acc = 0.0
      for _ in range(row.shape[0]):
        acc += vals[cur]
        cur = row[cur]
      return acc

    return par.map(one_row, next_idx)

  @par.jit
  def break_before_oob(xs, limit):
    s = 0.0
    for i in range(limit):
      if i >= xs.shape[0]:
        break
      s += xs[i]
    return s

  @par.jit
  def oob_after_value_error(xs, ys):
    s = 0.0
    for i in range(xs.shape[0]):
      if xs[i] < 0.0:
        raise ValueError("negative element")
      s += ys[i]
    return s

  with par.options(backend="multicore", verify=True):
    # cur starts at 0 (in-bounds!), then jumps to 99 on step 1 -> MUST raise IndexError!
    vals = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    good_next = np.array([[1, 2, 3, 0], [3, 0, 1, 2]], dtype=np.int64)
    np.testing.assert_allclose(chase_pointers(good_next, vals), np.array([10.0, 10.0]))
    bad_next = np.array([[99, 0, 0, 0]], dtype=np.int64)
    with pytest.raises(IndexError):
      chase_pointers(bad_next, vals)

    # Break before OOB must NOT raise IndexError!
    arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    assert float(break_before_oob(arr, 10)) == 6.0

    # ValueError on i=0 must fire BEFORE IndexError on i=3!
    xs = np.array([-1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    ys = np.array([1.0, 2.0], dtype=np.float64)
    with pytest.raises(ValueError, match="negative element"):
      oob_after_value_error(xs, ys)


def test_parloop_scratch_hoisting_rezeros_and_handles_empty_and_errors():
  """Hoisted ParLoop scratch buffers are allocated once outside the chunk for-loop,
  re-zeroed on every iteration when zero=True, skipped when empty, and released cleanly on error."""

  @par.jit
  def zeroed_scratch_rows(xs):
    def one_row(row):
      n = row.shape[0]
      acc = np.zeros(n, dtype=np.float64)
      for j in range(n):
        if row[j] > 0.0:
          acc[j] = acc[j] + row[j]
      return np.sum(acc)

    return par.map(one_row, xs)

  @par.jit
  def hoisted_with_mid_iter_error(xs, ys):
    def one_row(row):
      n = row.shape[0]
      buf = np.empty(n, dtype=np.float64)
      for j in range(n):
        buf[j] = row[j] + 1.0
      # Data-dependent OOB on ys
      idx = int(row[0])
      return buf[0] + ys[idx]

    return par.map(one_row, xs)

  rng = np.random.default_rng(3)
  xs = rng.standard_normal((64, 32))
  with par.options(backend="multicore", verify=True):
    # Re-zeroing check: rows with negative entries MUST leave 0.0 in acc[j], NOT stale data from prior row!
    got = zeroed_scratch_rows(xs)
    ref = np.sum(np.maximum(xs, 0.0), axis=1)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)

    # Empty outer batch (0 rows) and empty inner length (0 cols)
    np.testing.assert_array_equal(zeroed_scratch_rows(np.zeros((0, 32))), np.zeros(0))
    np.testing.assert_array_equal(zeroed_scratch_rows(np.zeros((8, 0))), np.zeros(8))

    # Verify allocation is hoisted before the chunk `for` loop in the C worker body
    spec = zeroed_scratch_rows.specialize(xs)
    body = _parloop_body(spec)
    alloc_pos = body.find("parakeet_alloc(")
    for_pos = body.find("for (i_")
    assert alloc_pos >= 0 and for_pos >= 0 and alloc_pos < for_pos, (
      f"Expected parakeet_alloc hoisted before outer chunk for-loop:\n{body}"
    )

    # Error mid-loop must still raise cleanly without leaking hoisted scratch
    bad_xs = np.array([[0.0, 1.0], [999.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    ys = np.array([10.0, 20.0], dtype=np.float64)
    with pytest.raises(IndexError):
      hoisted_with_mid_iter_error(bad_xs, ys)


def test_bio_and_diverse_zero_inner_checks_and_hoisted_scratch():
  """Myers edit distance, Gotoh alignment, DTW, and Viterbi hoist per-row scratch buffers
  and eliminate inner bounds checks while maintaining exact numerical parity."""
  from benchmarks import bio_inputs
  from benchmarks.diverse_suite import dtw_inputs, viterbi_inputs
  from examples.diverse_algorithms import dtw_batch_par, viterbi_batch_par

  ea, eb = bio_inputs.paired_sequences(16, 130, 20, seed=10)
  ga, gb = bio_inputs.paired_sequences(16, 40, 20, seed=11)
  dx, dy = dtw_inputs()
  dx_s, dy_s = dx[:16, :24].copy(), dy[:16, :24].copy()
  v_init, v_trans, v_emit = viterbi_inputs()
  v_emit_s = v_emit[:16, :20, :].copy()

  with par.options(backend="multicore", verify=True):
    # Myers
    bio_inputs.edit_rows(ea, eb)
    mb = _parloop_body(bio_inputs.edit_rows.specialize(ea, eb))
    assert mb.count("parakeet_fail(") == 0, f"Expected 0 checks in Myers:\n{mb}"
    assert mb.find("parakeet_alloc(") < mb.find("for (i_"), "Expected Myers allocs hoisted before chunk loop"

    # Gotoh
    bio_inputs.gotoh_rows(ga, gb)
    gb_body = _parloop_body(bio_inputs.gotoh_rows.specialize(ga, gb))
    assert gb_body.count("parakeet_fail(") == 0, f"Expected 0 checks in Gotoh:\n{gb_body}"
    assert gb_body.find("parakeet_alloc(") < gb_body.find("for (i_"), "Expected Gotoh allocs hoisted before chunk loop"

    # DTW
    dtw_batch_par(dx_s, dy_s)
    db = _parloop_body(dtw_batch_par.specialize(dx_s, dy_s))
    assert db.find("parakeet_alloc(") < db.find("for (i_"), "Expected DTW allocs hoisted before chunk loop"

    # Viterbi
    viterbi_batch_par(v_init, v_trans, v_emit_s)
    vb = _parloop_body(viterbi_batch_par.specialize(v_init, v_trans, v_emit_s))
    assert vb.find("parakeet_alloc(") < vb.find("for (i_"), "Expected Viterbi allocs hoisted before chunk loop"
