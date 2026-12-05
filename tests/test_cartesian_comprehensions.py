import numpy as np
import pytest

import parakeet as pk
from parakeet.errors import UnsupportedError


@pk.jit
def product(xs, ys):
  return [10 * x + y for x in xs for y in ys]


@pk.jit
def total(xs, ys):
  return sum(x * y for x in xs for y in ys)


def test_rectangular_order_empty_and_reduction():
  for xs, ys in [(np.arange(3), np.arange(5)), (np.arange(0), np.arange(4)), (np.arange(2), np.arange(0))]:
    np.testing.assert_array_equal(product(xs, ys), [10 * x + y for x in xs for y in ys])
    assert total(xs, ys) == sum(x * y for x in xs for y in ys)
  assert "alloc(" not in total.specialize(np.arange(3), np.arange(5), _backend="c").ir


def test_rectangular_ranges_and_dependent_rejection():
  @pk.jit
  def three(n, m):
    return [100 * i + 10 * j + k for i in range(n) for j in range(m) for k in range(2)]

  np.testing.assert_array_equal(
    three(2, 3), [100 * i + 10 * j + k for i in range(2) for j in range(3) for k in range(2)]
  )

  @pk.jit
  def triangular(xs):
    return [y for x in xs for y in range(x)]

  np.testing.assert_array_equal(triangular(np.arange(4)), [0, 0, 1, 0, 1, 2])
  np.testing.assert_array_equal(triangular(np.arange(0)), np.empty(0, dtype=np.int64))

  @pk.jit
  def three_dependent(n):
    return [k for i in range(n) for j in range(i) for k in range(j)]

  with pytest.raises(UnsupportedError, match="independent"):
    three_dependent(3)


def test_ragged_flatmap_filtered_set_and_dict_comprehensions():
  dna2 = pk.Alphabet("ACGT")

  def encode_kmer(r, start, k):
    code = np.uint64(0)
    for t in range(k):
      code = (code << np.uint64(2)) | np.uint64(dna2[r[start + t]])
    return code

  @pk.jit
  def filter_reads(reads, quals, min_q):
    return [r for r, q in zip(reads, quals) if np.mean(q.astype(np.float64)) >= min_q]

  @pk.jit
  def trim_reads(reads):
    return [r[1:-1] for r in reads]

  @pk.jit
  def extract_kmers(reads, quals, min_q, k):
    return [
      encode_kmer(r, j, k)
      for r, q in zip(reads, quals)
      if np.mean(q.astype(np.float64)) >= min_q
      for j in range(len(r) - k + 1)
    ]

  @pk.jit
  def unique_kmers(reads, k):
    return {encode_kmer(r, j, k) for r in reads for j in range(len(r) - k + 1)}

  @pk.jit
  def contact_pairs(coords, cutoff2):
    n = len(coords)
    return [
      (i, j)
      for i in range(n)
      for j in range(i + 1, n)
      if (coords[i, 0] - coords[j, 0]) ** 2 + (coords[i, 1] - coords[j, 1]) ** 2 + (coords[i, 2] - coords[j, 2]) ** 2
      < cutoff2
    ]

  @pk.jit
  def build_lookup(keys, vals, queries):
    d = {k: v for k, v in zip(keys, vals) if v > 0.0}
    found = np.array([q in d for q in queries])
    got = np.array([d.get(q, -1.0) for q in queries])
    return d, found, got

  seqs = [b"ACGTACGT", b"TTTT", b"GCTAGCTAAC"]
  quals_raw = [
    np.full(len(seqs[0]), 30, dtype=np.uint8),
    np.full(len(seqs[1]), 15, dtype=np.uint8),
    np.full(len(seqs[2]), 35, dtype=np.uint8),
  ]
  reads = pk.RaggedArray.from_sequences([np.frombuffer(s, dtype=np.uint8) for s in seqs])
  quals = pk.RaggedArray.from_sequences(quals_raw)

  kept = filter_reads(reads, quals, 25.0)
  assert [bytes(kept[i]) for i in range(len(kept))] == [b"ACGTACGT", b"GCTAGCTAAC"]

  trimmed = trim_reads(reads)
  assert [bytes(trimmed[i]) for i in range(len(trimmed))] == [b"CGTACG", b"TT", b"CTAGCTAA"]

  kmers = extract_kmers(reads, quals, 25.0, 4)
  assert len(kmers) == (len(seqs[0]) - 3) + (len(seqs[2]) - 3)

  ukmers = unique_kmers(reads, 4)
  assert len(ukmers) == 11  # 5+1+7=13 total 4-mers, ACGT repeats in seq 0 and GCTA repeats in seq 2

  pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.5, 0.5, 0.0]])
  src, dst = contact_pairs(pts, 4.0)
  np.testing.assert_array_equal(src, [0, 0, 1])
  np.testing.assert_array_equal(dst, [1, 3, 3])
  empty_s, empty_d = contact_pairs(np.empty((0, 3)), 4.0)
  assert len(empty_s) == 0 and len(empty_d) == 0

  ks = np.array([10, 20, 10, 30], dtype=np.int64)
  vs = np.array([1.5, -2.0, 9.5, 4.0], dtype=np.float64)
  qs = np.array([10, 20, 30, 99], dtype=np.int64)
  d, found, got = build_lookup(ks, vs, qs)
  np.testing.assert_array_equal(found, [True, False, True, False])
  np.testing.assert_allclose(got, [9.5, -1.0, 4.0, -1.0])
  assert d[10] == 9.5 and d[30] == 4.0
  d_empty, f_empty, g_empty = build_lookup(np.empty(0, dtype=np.int64), np.empty(0), qs)
  assert len(d_empty) == 0 and not np.any(f_empty) and np.all(g_empty == -1.0)


def test_cartesian_map_rejects_mutation_and_observable_inner_setup():
  def write(a, v):
    a[0] = v
    return v

  @pk.jit
  def writes(xs, out):
    return [write(out, x + y) for x in xs for y in xs]

  @pk.jit
  def unsafe(xs, lengths):
    return [x * j for x in xs for j in range(lengths[0])]

  out = np.array([123])
  with pytest.raises(UnsupportedError, match="pure"):
    writes(np.arange(3), out)
  assert out[0] == 123
  with pytest.raises(UnsupportedError, match="hoist"):
    unsafe(np.arange(0), np.arange(0))


def test_cartesian_tuple_dict_and_static_container_fallbacks():
  @pk.jit
  def pairs(n, m):
    return [(i, j) for i in range(n) for j in range(m)]

  @pk.jit
  def dict_2d(n, m):
    d = {i * 10 + j: float(i + j) for i in range(n) for j in range(m)}
    return d[21], d.get(99, -1.0)

  @pk.jit
  def dict_over_static_tuple(arr):
    d = {i: arr[i] for i in (0, 1, 2)}
    return d[0] + d[2]

  @pk.jit
  def set_over_static_runtime_scalars(a, b):
    return {x for x in (a, b, a)}

  @pk.jit
  def dict_over_static_set(x):
    d = {k: x + 1.0 for k in {"a", "b"}}
    return d["a"] + d["b"]

  @pk.jit
  def lookup_getitem(keys, vals, q):
    d = {k: v for k, v in zip(keys, vals)}
    return d[q]

  @pk.jit
  def no_double_eval(xs, counter):
    def get_xs():
      counter[0] = counter[0] + 1
      return xs

    s = {x for x in get_xs()}
    d = {x: x * 2 for x in get_xs()}
    return len(s), d[xs[0]]

  ii, jj = pairs(2, 3)
  np.testing.assert_array_equal(ii, [0, 0, 0, 1, 1, 1])
  np.testing.assert_array_equal(jj, [0, 1, 2, 0, 1, 2])

  v_hit, v_miss = dict_2d(3, 3)
  assert v_hit == 3.0 and v_miss == -1.0

  assert dict_over_static_tuple(np.array([10.0, 20.0, 30.0])) == 40.0
  np.testing.assert_array_equal(set_over_static_runtime_scalars(5, 2), [2, 5])
  assert dict_over_static_set(3.0) == 8.0

  ks = np.array([1, 5, 9], dtype=np.int64)
  vs = np.array([10.0, 50.0, 90.0], dtype=np.float64)
  assert lookup_getitem(ks, vs, 5) == 50.0
  with pytest.raises(KeyError):
    lookup_getitem(ks, vs, 7)
  with pytest.raises(KeyError):
    lookup_getitem(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), 1)

  ctr = np.array([0], dtype=np.int64)
  n_uniq, doubled = no_double_eval(np.array([3, 1, 3], dtype=np.int64), ctr)
  assert n_uniq == 2 and doubled == 6 and ctr[0] == 2


def test_expand_comprehension_rejects_ad_and_impure_inner_iter():
  @pk.jit
  def ragged_sum(vals, offs):
    r = pk.RaggedArray(vals, offs)
    trimmed = [row[1:] for row in r]
    return np.sum(trimmed.values)

  @pk.jit
  def filtered_2d_sum(x):
    n = len(x)
    vals = [x[i] * x[j] for i in range(n) for j in range(i + 1, n)]
    return np.sum(vals)

  # Value-level SSA AD differentiates ragged comprehensions natively; legacy tape AD rejects them.
  g_rag = pk.grad(ragged_sum, wrt=0)(np.array([1.0, 2.0, 3.0, 4.0]), np.array([0, 2, 4]))
  np.testing.assert_allclose(g_rag, [0.0, 1.0, 0.0, 1.0])

  with pk.options(ad_engine="legacy"):
    with pytest.raises(UnsupportedError, match="differentiating"):
      pk.grad(ragged_sum, wrt=0)(np.array([1.0, 2.0, 3.0, 4.0]), np.array([0, 2, 4]))

  with pytest.raises(UnsupportedError, match="differentiating"):
    pk.grad(filtered_2d_sum)(np.array([1.0, 2.0, 3.0]))

  def impure_inner(out, i):
    out[0] = i
    return range(i + 1)

  @pk.jit
  def bad_inner(n, out):
    return [i + j for i in range(n) for j in impure_inner(out, i)]

  with pytest.raises(UnsupportedError, match="pure"):
    bad_inner(3, np.array([0]))
