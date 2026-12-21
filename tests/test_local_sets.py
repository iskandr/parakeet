from collections import defaultdict

import numpy as np
import pytest

import parakeet as par


@par.jit
def keys(data):
  s = set()
  s.update(data)
  return sorted(s), len(s)


@par.jit
def pairs(data):
  s = set()
  for i in data:
    s.add((i % 7, i))
  return sorted(s), np.array(sorted(s, reverse=True))


@par.jit
def toggled(data):
  s = set()
  for i in data:
    if i in s:
      s.discard(i)
    else:
      s.add(i)
  total = 0
  for i in s:
    total += i
  return sorted(s), len(s), total


@pytest.mark.parametrize("vals", [[], [1, 3, 1, 2, -1, 3], list(range(120)) * 2 + list(range(-30, 60))])
def test_sorted_live_and_tuple_keys(vals):
  a = np.asarray(vals, dtype=np.int64)
  for fn in (keys, toggled):
    assert fn(a) == fn.fn(a)
  actual, rev = pairs(a)
  exp, exprev = pairs.fn(a)
  assert actual == exp
  if exp:
    np.testing.assert_array_equal(rev, exprev)


@par.jit
def groups(keys, values, queries):
  d = defaultdict(list)
  for i in range(len(values)):
    d[keys[i]].append(values[i])
  sums = np.zeros(len(queries), dtype=np.int64)
  for i in range(len(queries)):
    if queries[i] in d:
      sums[i] = np.sum(d[queries[i]])
  return list(d.keys()), sums


@par.jit
def postings(k, v):
  d = defaultdict(set)
  for i in range(len(v)):
    d[(k[i], k[i] % 2)].add(v[i])
  total = 0
  for key, vs in d.items():
    total += key[0] * len(vs)
  return total


def test_write_then_read_and_order():
  k = np.array([3, 5, 3, -1, 3, -1])
  v = np.array([1, 6, 1, 2, 8, 2])
  q = np.array([3, 42, -1, 5])
  actual = groups(k, v, q)
  exp = groups.fn(k, v, q)
  np.testing.assert_array_equal(actual[0], exp[0])
  np.testing.assert_array_equal(actual[1], exp[1])
  assert postings(k, v) == postings.fn(k, v)


def test_scalar_defaultdict_and_frozen_guards():
  @par.jit
  def totals(k):
    group = defaultdict(float)
    for x in k:
      group[x] += 0.25
    return group.get(4, 0.0), group.get(3, 0.0)

  k = np.array([4, 4, 8])
  assert totals(k) == totals.fn(k)

  @par.jit
  def interleaved(k):
    d = defaultdict(list)
    for x in k:
      d[x].append(x)
      if x in d:
        return x
    return 0

  with pytest.raises(par.UnsupportedError, match="same loop"):
    interleaved(k)

  @par.jit
  def invalid(k):
    d = defaultdict(set)
    d[1].add(k)
    n = len(d)
    d[2].add(k)
    return n

  with pytest.raises(par.UnsupportedError, match="first read at line"):
    invalid(3)


@par.jit
def window_index(data, lens):
  s = set()
  by = defaultdict(list)
  for i in range(len(lens)):
    key = data[i : i + lens[i]]
    s.add(key)
    by[key].append(i)
  acc = 0
  for key in s:
    acc += len(by[key]) ** 2
  return sorted(s), acc


def test_bytes_use_lexicographic_order_and_collision_equality():
  rng = np.random.default_rng(12)
  a = rng.integers(0, 4, 500, dtype="u1")
  lengths = rng.integers(0, 8, len(a))
  d = defaultdict(list)
  for i, k in enumerate(lengths):
    d[bytes(a[i : i + k])].append(i)
  words, n = window_index(a, lengths)
  assert words == sorted(d) and n == sum(len(v) ** 2 for v in d.values())


@par.jit
def bulk_probe(k, v, q):
  d = defaultdict(set)
  for i in range(len(k)):
    d[k[i]].add(v[i])
  return par.map(lambda x: np.sum(d.get(x, ())), q)


def test_frozen_parallel_queries(monkeypatch):
  import sys

  if sys.platform == "win32":
    pytest.skip("CUDA simulation requires POSIX")
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  k = np.array([0, 0, 0, 2])
  v = np.array([1, 1, 2, -3])
  q = np.array([1, 0, 2])
  with par.options(backend="cuda", device_threshold=1):
    np.testing.assert_array_equal(bulk_probe(k, v, q), [0, 3, -3])


def test_invalid_mutations_and_raw_return():
  @par.jit
  def escaped(x):
    s = set()
    s.add(x)
    return s

  with pytest.raises(par.UnsupportedError, match="mutable set"):
    escaped(3)

  @par.jit
  def mutate_iter(x):
    s = set(x)
    for value in s:
      s.add(value + 1)
    return len(s)

  with pytest.raises(par.UnsupportedError, match="while iterating"):
    mutate_iter(np.arange(5))

  @par.jit
  def heterogeneous(x):
    s = set()
    s.add(x)
    s.add((x, x))
    return len(s)

  with pytest.raises(par.TypeInferenceError, match="uniform"):
    heterogeneous(2)
  with pytest.raises(par.UnsupportedError, match="integer"):
    keys(np.array([1.5, 2.0]))


@par.jit
def candidate_pairs(labels, owners):
  postings = defaultdict(set)
  for i in range(len(owners)):
    postings[labels[i]].add(owners[i])
  pairs = set()
  for i in range(len(owners)):
    left = owners[i]
    for right in postings[labels[i]]:
      if left < right:
        pairs.add((left, right))
  return sorted(pairs)


def test_candidate_pairs_compare_complete_output():
  labels = [b"alpha", b"beta", b"alpha", b"beta", b"beta", b"", b"alpha", b""]
  owners = np.array([2, 1, 9, 3, 1, 4, 5, 6], dtype=np.int64)
  assert candidate_pairs(labels, owners) == candidate_pairs.fn(labels, owners)


def test_iterator_and_bucket_method_aliases():
  @par.jit
  def mutate(x):
    s = set(x)
    for i, value in enumerate(s):
      s.discard(value)
    return len(s)

  with pytest.raises(par.UnsupportedError, match="while iterating"):
    mutate(np.arange(5))

  @par.jit
  def alias(x):
    d = defaultdict(list)
    write = d[x].append
    write(x)
    return len(d)

  with pytest.raises(par.UnsupportedError, match="aliased"):
    alias(1)


def test_frozen_bucket_rejects_writes_through_views():
  @par.jit
  def mutate(x):
    d = defaultdict(list)
    d[x].append(x)
    alias = d[x][:]
    alias[0] = 0
    return alias[0]

  with pytest.raises(par.UnsupportedError, match="aliased"):
    mutate(4)


def test_hash_collisions_compare_all_bytes():
  from parakeet.frontend.byte_keys import _locate

  slots = np.array([1, 2, 0, 0])
  hashes = np.array([4, 4], dtype=np.uint64)
  offsets = np.array([0, 2, 4])
  arena = np.array([1, 2, 1, 3], dtype=np.uint8)
  locate = par.jit(_locate)
  for key, expected in [(arena[:2], 0), (arena[2:], 1), (np.array([1, 4], dtype=np.uint8), 2)]:
    assert locate(slots, hashes, offsets, arena, key, np.uint64(4)) == expected


def test_defaultdict_set_composite_and_overflow_preserves_insertion_order():
  @par.jit
  def collect_order_and_sums(ks, vs):
    d = defaultdict(set)
    for i in range(len(ks)):
      d[ks[i]].add(vs[i])
    out_k = np.empty(len(d), dtype=ks.dtype)
    out_s = np.empty(len(d), dtype=np.int64)
    pos = 0
    for k, bucket in d.items():
      out_k[pos] = k
      out_s[pos] = np.sum(bucket)
      pos = pos + 1
    return out_k, out_s

  @par.jit
  def collect_keys_only(ks, vs):
    d = defaultdict(set)
    for i in range(len(ks)):
      d[ks[i]].add(vs[i])
    out_k = np.empty(len(d), dtype=ks.dtype)
    pos = 0
    for k in d.keys():
      out_k[pos] = k
      pos = pos + 1
    return out_k

  @par.jit
  def lookup_without_permutation(ks, vs, qs):
    d = defaultdict(set)
    for i in range(len(ks)):
      d[ks[i]].add(vs[i])
    return len(d), par.map(lambda q: np.sum(d.get(q, ())), qs)

  # Key 10 is inserted first with val=5, then key 20 with val=1, then key 10 again with smaller val=2.
  # Insertion order must remain [10, 20, 5] despite (10, 2) sorting before (10, 5).
  k_ord = np.array([10, 20, 10, 20, 5, 10], dtype=np.int64)
  v_ord = np.array([5, 1, 2, 1, 9, 5], dtype=np.int64)
  got_k, got_s = collect_order_and_sums(k_ord, v_ord)
  np.testing.assert_array_equal(got_k, np.array([10, 20, 5], dtype=np.int64))
  np.testing.assert_array_equal(got_s, np.array([7, 1, 9], dtype=np.int64))
  np.testing.assert_array_equal(collect_keys_only(k_ord, v_ord), np.array([10, 20, 5], dtype=np.int64))

  # Lookup-only path does not require computing insertion-order permutation.
  n_keys, q_sums = lookup_without_permutation(k_ord, v_ord, np.array([20, 99, 10, 5], dtype=np.int64))
  assert int(n_keys) == 3
  np.testing.assert_array_equal(q_sums, np.array([1, 0, 7, 9], dtype=np.int64))

  # Empty 0-trip loop.
  e_k = np.empty(0, dtype=np.int64)
  e_v = np.empty(0, dtype=np.int64)
  ek, es = collect_order_and_sums(e_k, e_v)
  assert len(ek) == 0 and len(es) == 0
  n_empty, q_empty = lookup_without_permutation(e_k, e_v, np.array([1, 2], dtype=np.int64))
  assert int(n_empty) == 0
  np.testing.assert_array_equal(q_empty, np.array([0, 0], dtype=np.int64))

  # Composite overflow fallback (k_bits + v_bits > 64) and v_bits == 64 guard.
  k_ov = np.array([10, (1 << 50) + 10, 10, 5], dtype=np.int64)
  v_ov = np.array([(1 << 40) + 3, 2, 1, (1 << 40) + 5], dtype=np.int64)
  ov_k, ov_s = collect_order_and_sums(k_ov, v_ov)
  np.testing.assert_array_equal(ov_k, np.array([10, (1 << 50) + 10, 5], dtype=np.int64))
  np.testing.assert_array_equal(ov_s, np.array([(1 << 40) + 4, 2, (1 << 40) + 5], dtype=np.int64))

  k_u64 = np.array([3, 1, 3, 2], dtype=np.uint64)
  v_u64 = np.array([np.uint64(0), np.uint64((1 << 64) - 1), np.uint64(5), np.uint64(0)], dtype=np.uint64)
  np.testing.assert_array_equal(collect_keys_only(k_u64, v_u64), np.array([3, 1, 2], dtype=np.uint64))

  # Constant values (v_bits == 0) and signed narrow integer types.
  k_i8 = np.array([-128, 127, -128, 0, -1], dtype=np.int8)
  v_i16 = np.array([-5, 10, 7, 3, -2], dtype=np.int16)
  i8_k, i8_s = collect_order_and_sums(k_i8, v_i16)
  np.testing.assert_array_equal(i8_k, np.array([-128, 127, 0, -1], dtype=np.int8))
  np.testing.assert_array_equal(i8_s, np.array([2, 10, 3, -2], dtype=np.int64))


def test_series_rank_vectorized_all_methods():
  import parakeet.pandas as ppd

  def ref_rank(raw, valid, method, ascending):
    n = len(raw)
    out = np.full(n, np.nan, dtype=np.float64)
    idxs = [i for i in range(n) if (valid is None or valid[i]) and not (raw.dtype.kind == "f" and np.isnan(raw[i]))]
    idxs.sort(key=lambda i: -raw[i] if not ascending else raw[i])
    if method == "first":
      for pos, i in enumerate(idxs):
        out[i] = float(pos + 1)
      return out
    i = 0
    while i < len(idxs):
      j = i + 1
      while j < len(idxs) and raw[idxs[j]] == raw[idxs[i]]:
        j += 1
      r = 0.5 * (i + j + 1) if method == "average" else (float(i + 1) if method == "min" else float(j))
      for k in range(i, j):
        out[idxs[k]] = r
      i = j
    return out

  @par.jit
  def run_rank(s, method, ascending):
    return s.rank(method=method, ascending=ascending).values

  arr = np.array([3.0, np.nan, 1.0, 2.0, 2.0, 2.0, np.nan, 1.0, -5.0], dtype=np.float64)
  iarr = np.array([10, 5, 10, 5, 20, -1], dtype=np.int64)
  mval = np.array([1.0, 2.0, 2.0, 5.0, 1.0], dtype=np.float64)
  mmsk = np.array([True, False, True, True, True], dtype=np.bool_)

  for method in ("average", "min", "max", "first"):
    for ascending in (True, False):
      np.testing.assert_allclose(
        np.asarray(run_rank(ppd.Series(arr), method, ascending)),
        ref_rank(arr, None, method, ascending),
        rtol=0,
        atol=0,
        equal_nan=True,
      )
      np.testing.assert_allclose(
        np.asarray(run_rank(ppd.Series(iarr), method, ascending)),
        ref_rank(iarr, None, method, ascending),
        rtol=0,
        atol=0,
      )
      mgot = run_rank(ppd.Series(par.MaskedArray(mval, mmsk)), method, ascending)
      np.testing.assert_allclose(
        np.asarray(mgot.data), ref_rank(mval, mmsk, method, ascending), rtol=0, atol=0, equal_nan=True
      )
      assert len(np.asarray(run_rank(ppd.Series(np.empty(0, dtype=np.float64)), method, ascending))) == 0
