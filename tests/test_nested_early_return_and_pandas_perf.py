"""Regression tests for nested early-return elaboration soundness and pandas O(N) fast paths (#271)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
import parakeet.pandas as ppd

# ---------------------------------------------------------------------------
# 1. Nested early-return soundness in frontend/elab.py
# ---------------------------------------------------------------------------


@par.jit
def _nested_if_return_2(a, b):
  if a > 0:
    if b > 0:
      return 1
  return 2


@par.jit
def _nested_if_return_3(a, b, c):
  if a > 0:
    if b > 0:
      if c > 0:
        return 10
      return 20
    if c > 0:
      return 30
  return 40


@par.jit
def _nested_if_return_else_and_merge(a, b):
  y = 0
  if a > 0:
    y = 10
    if b > 0:
      return y
    y = 20
  else:
    if b > 0:
      return 99
    y = 30
  return y + 1


@par.jit
def _nested_loop_inside_if_return(a, b, n):
  if a > 0:
    for i in range(n):
      if i == b:
        return 100 + i
  return 200


@par.jit
def _nested_if_return_inside_loop(a, b, n):
  for i in range(n):
    if a > 0:
      if i == b:
        return 300 + i
  return 400


def _helper_nested_return(a, b):
  if a > 0:
    if b > 0:
      return 7
  return 11


@par.jit
def _caller_nested_return(a, b):
  return _helper_nested_return(a, b) + 100


@par.jit
def _nested_array_return(x, a, b):
  if a > 0:
    if b > 0:
      return x * np.float64(2.0)
  return x + np.float64(1.0)


@par.jit
def _nested_if_break_continue(a, b, n):
  total = 0
  for i in range(n):
    if a > 0:
      if i == b:
        break
    else:
      if i == b:
        continue
    total = total + i
  return total


def test_nested_early_return_soundness():
  """Paths returning inside nested conditionals must never fall through and overwrite ret."""
  with par.options(verify=True):
    assert _nested_if_return_2(1, 1) == 1
    assert _nested_if_return_2(1, 0) == 2
    assert _nested_if_return_2(0, 1) == 2
    assert _nested_if_return_2(0, 0) == 2

    for a in (0, 1):
      for b in (0, 1):
        for c in (0, 1):
          exp = 10 if (a and b and c) else (20 if (a and b) else (30 if (a and c) else 40))
          assert _nested_if_return_3(a, b, c) == exp

    assert _nested_if_return_else_and_merge(1, 1) == 10
    assert _nested_if_return_else_and_merge(1, 0) == 21
    assert _nested_if_return_else_and_merge(0, 1) == 99
    assert _nested_if_return_else_and_merge(0, 0) == 31

    assert _nested_loop_inside_if_return(1, 3, 6) == 103
    assert _nested_loop_inside_if_return(1, 9, 6) == 200
    assert _nested_loop_inside_if_return(0, 3, 6) == 200

    assert _nested_if_return_inside_loop(1, 2, 5) == 302
    assert _nested_if_return_inside_loop(1, 7, 5) == 400
    assert _nested_if_return_inside_loop(0, 2, 5) == 400

    assert _caller_nested_return(1, 1) == 107
    assert _caller_nested_return(1, 0) == 111
    assert _caller_nested_return(0, 1) == 111

    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    np.testing.assert_allclose(_nested_array_return(x, 1, 1), x * 2.0)
    np.testing.assert_allclose(_nested_array_return(x, 1, 0), x + 1.0)
    np.testing.assert_allclose(_nested_array_return(x, 0, 1), x + 1.0)

    assert _nested_if_break_continue(1, 3, 6) == 0 + 1 + 2
    assert _nested_if_break_continue(0, 3, 6) == 0 + 1 + 2 + 4 + 5


def test_match_nested_returns_and_guards():
  @par.jit
  def select(tag, enabled, early):
    match tag:
      case 1:
        if early:
          return 11
      case 2 if enabled:
        if early:
          return 22
      case other if enabled:
        if early:
          return other + 30
    return 99

  for tag in (1, 2, 3):
    for enabled in (True, False):
      expected = 11 if tag == 1 else (22 if tag == 2 else 33) if enabled else 99
      assert select(tag, enabled, True) == expected
      assert select(tag, enabled, False) == 99


def test_inlined_gather_after_early_return():
  def length(x, idx, skip):
    if skip:
      return 0
    selected = x[idx]
    return len(selected)

  @par.jit
  def caller(x, idx, skip, done):
    n = length(x, idx, skip)
    if done:
      return n
    return n + 1

  x = np.arange(4)
  good, bad = np.array([1, -1]), np.array([1, 5])
  for done in (True, False):
    assert caller(x, bad, True, done) == (0 if done else 1)
    assert caller(x, good, False, done) == (2 if done else 3)
    with pytest.raises(IndexError):
      caller(x, bad, False, done)


def test_gather_in_loop_continuation():
  @par.jit
  def count(x, idx, n):
    total = 0
    for i in range(n):
      if i == 0:
        continue
      selected = x[idx]
      total += len(selected)
    if total == 1:
      return -1
    return total

  x = np.arange(4)
  bad = np.array([1, 5])
  assert count(x, bad, 0) == 0
  assert count(x, bad, 1) == 0
  assert count(x, np.array([1, 2]), 3) == 4
  with pytest.raises(IndexError):
    count(x, bad, 2)


def test_gather_in_match_and_implicit_return():
  @par.jit
  def select(x, idx, tag):
    match tag:
      case 1:
        return len(x[idx])
      case _:
        return 42

  @par.jit
  def check(x, idx, skip):
    if skip:
      return
    selected = x[idx]

  x = np.arange(4)
  bad = np.array([1, 5])
  assert select(x, bad, 0) == 42
  assert select(x, np.array([1, 2]), 1) == 2
  assert check(x, bad, True) is None
  with pytest.raises(IndexError):
    select(x, bad, 1)
  with pytest.raises(IndexError):
    check(x, bad, False)


# ---------------------------------------------------------------------------
# 2. Multi-key groupby & drop_duplicates O(N) composite factorization
# ---------------------------------------------------------------------------


@par.jit
def _j_mk_groupby(df):
  return df.groupby(["k1", "k2"]).agg({"val": ["sum", "mean", "std", "count"]})


@par.jit
def _j_mk3_groupby(df):
  return df.groupby(["k1", "k2", "k3"]).agg({"val": ["sum", "count"]})


@par.jit
def _j_drop_dups(df):
  return df.drop_duplicates(subset=["k1", "k2"])


def test_multikey_groupby_dense_sparse_nulls_and_3keys():
  pd = pytest.importorskip("pandas")
  rng = np.random.default_rng(27101)

  # 1. Dense keys with gaps (not all 64*8 pairs present) + negative keys
  n = 10_000
  k1 = rng.integers(-50, 14, size=n, dtype=np.int64)
  k2 = rng.integers(0, 8, size=n, dtype=np.int64)
  # Knock out one pair to force sparse-within-dense LUT path (n_groups < code_bound)
  k2 = np.where((k1 == -10) & (k2 == 3), np.int64(4), k2)
  val = rng.normal(100.0, 15.0, size=n)
  df = ppd.DataFrame.from_dict({"k1": k1, "k2": k2, "val": val})
  pdf = pd.DataFrame({"k1": k1, "k2": k2, "val": val})

  with par.options(verify=True):
    got = _j_mk_groupby(df)
  ref = pdf.groupby(["k1", "k2"])["val"].agg(["sum", "mean", "std", "count"]).reset_index()
  np.testing.assert_array_equal(got["k1"].values, ref["k1"].to_numpy())
  np.testing.assert_array_equal(got["k2"].values, ref["k2"].to_numpy())
  np.testing.assert_allclose(got["val_sum"].values, ref["sum"].to_numpy(), rtol=1e-9)
  np.testing.assert_allclose(got["val_mean"].values, ref["mean"].to_numpy(), rtol=1e-9)
  np.testing.assert_allclose(got["val_std"].values, ref["std"].to_numpy(), rtol=1e-7, equal_nan=True)
  np.testing.assert_array_equal(got["val_count"].values, ref["count"].to_numpy())

  # 2. High-cardinality (> 65536 product) fallback path (parallel scatter, zero serial loop)
  k1_hi = rng.integers(0, 300, size=2000, dtype=np.int64)
  k2_hi = rng.integers(0, 300, size=2000, dtype=np.int64)
  v_hi = rng.normal(size=2000)
  with par.options(verify=True):
    got_hi = _j_mk_groupby(ppd.DataFrame.from_dict({"k1": k1_hi, "k2": k2_hi, "val": v_hi}))
  ref_hi = (
    pd.DataFrame({"k1": k1_hi, "k2": k2_hi, "val": v_hi})
    .groupby(["k1", "k2"])["val"]
    .agg(["sum", "mean", "std", "count"])
    .reset_index()
  )
  np.testing.assert_array_equal(got_hi["k1"].values, ref_hi["k1"].to_numpy())
  np.testing.assert_array_equal(got_hi["k2"].values, ref_hi["k2"].to_numpy())
  np.testing.assert_allclose(got_hi["val_sum"].values, ref_hi["sum"].to_numpy(), rtol=1e-9)
  np.testing.assert_array_equal(got_hi["val_count"].values, ref_hi["count"].to_numpy())

  # 3. 3-key groupby + drop_duplicates with MaskedArray nulls (keep_null_group=True vs False)
  k1_m = par.MaskedArray(np.array([1, 1, 2, 2, 1, 2], dtype=np.int64), np.array([True, False, True, True, True, False]))
  k2_m = par.MaskedArray(
    np.array([10, 10, 20, 20, 10, 10], dtype=np.int64), np.array([True, True, True, False, True, True])
  )
  v_m = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
  with par.options(verify=True):
    g_m = _j_mk_groupby(ppd.DataFrame.from_dict({"k1": k1_m, "k2": k2_m, "val": v_m}))
    d_m = _j_drop_dups(ppd.DataFrame.from_dict({"k1": k1_m, "k2": k2_m, "val": v_m}))
  np.testing.assert_array_equal(g_m["k1"].values, np.array([1, 2]))
  np.testing.assert_array_equal(g_m["k2"].values, np.array([10, 20]))
  np.testing.assert_allclose(g_m["val_sum"].values, np.array([6.0, 3.0]))
  np.testing.assert_array_equal(d_m["val"].values, np.array([1.0, 2.0, 3.0, 4.0]))

  # 4. 3-key groupby
  k3 = rng.integers(0, 5, size=1000, dtype=np.int64)
  df3 = ppd.DataFrame.from_dict({"k1": k1[:1000], "k2": k2[:1000], "k3": k3, "val": val[:1000]})
  pdf3 = pd.DataFrame({"k1": k1[:1000], "k2": k2[:1000], "k3": k3, "val": val[:1000]})
  with par.options(verify=True):
    got3 = _j_mk3_groupby(df3)
  ref3 = pdf3.groupby(["k1", "k2", "k3"])["val"].agg(["sum", "count"]).reset_index()
  np.testing.assert_array_equal(got3["k1"].values, ref3["k1"].to_numpy())
  np.testing.assert_array_equal(got3["k2"].values, ref3["k2"].to_numpy())
  np.testing.assert_array_equal(got3["k3"].values, ref3["k3"].to_numpy())
  np.testing.assert_allclose(got3["val_sum"].values, ref3["sum"].to_numpy(), rtol=1e-9)

  # 5. Empty DataFrame
  empty_df = ppd.DataFrame.from_dict(
    {"k1": np.empty(0, np.int64), "k2": np.empty(0, np.int64), "val": np.empty(0, np.float64)}
  )
  with par.options(verify=True):
    got_e = _j_mk_groupby(empty_df)
  assert len(got_e) == 0


# ---------------------------------------------------------------------------
# 3. DataFrame.merge O(1) integer LUT + fallback & nlargest/nsmallest Top-K
# ---------------------------------------------------------------------------


@par.jit
def _j_merge_left(a, b):
  return a.merge(b, on="k", how="left")


@par.jit
def _j_merge_inner(a, b):
  return a.merge(b, on="k", how="inner")


@par.jit
def _j_df_nlargest(df, n):
  return df.nlargest(n, "score")


@par.jit
def _j_df_nsmallest(df, n):
  return df.nsmallest(n, "score")


@par.jit
def _j_ser_nlargest(s, n):
  return s.nlargest(n)


@par.jit
def _j_ser_nsmallest(s, n):
  return s.nsmallest(n)


def test_merge_lut_signed_unsigned_duplicates_and_nulls():
  # Signed negative keys + out-of-range left keys + interior gap + duplicate right keys (first-match)
  lk = np.array([-20, -10, -5, 0, 5, 100], dtype=np.int64)
  rk = np.array([5, -10, 5, 0], dtype=np.int64)
  rv = np.array([50.0, 10.0, 999.0, 0.0], dtype=np.float64)
  a = ppd.DataFrame.from_dict({"k": lk, "lv": np.arange(6, dtype=np.int64)})
  b = ppd.DataFrame.from_dict({"k": rk, "rv": rv})
  with par.options(verify=True):
    ml = _j_merge_left(a, b)
    mi = _j_merge_inner(a, b)
  np.testing.assert_array_equal(ml["rv"].values.valid, np.array([False, True, False, True, True, False]))
  np.testing.assert_allclose(ml["rv"].values.data[ml["rv"].values.valid], np.array([10.0, 0.0, 50.0]))
  np.testing.assert_array_equal(mi["lv"].values, np.array([1, 3, 4]))
  np.testing.assert_allclose(mi["rv"].values, np.array([10.0, 0.0, 50.0]))

  # Unsigned uint64 >= 2**63
  base = np.uint64(1 << 63) + np.uint64(1000)
  lu = np.array([base - np.uint64(1), base, base + np.uint64(5), base + np.uint64(50)], dtype=np.uint64)
  ru = np.array([base + np.uint64(5), base], dtype=np.uint64)
  au = ppd.DataFrame.from_dict({"k": lu, "lv": np.arange(4, dtype=np.int64)})
  bu = ppd.DataFrame.from_dict({"k": ru, "rv": np.array([55.0, 11.0])})
  with par.options(verify=True):
    mu = _j_merge_left(au, bu)
  np.testing.assert_array_equal(mu["rv"].values.valid, np.array([False, True, True, False]))
  np.testing.assert_allclose(mu["rv"].values.data[mu["rv"].values.valid], np.array([11.0, 55.0]))

  # MaskedArray nulls must never match
  lm = par.MaskedArray(np.array([1, 1, 2], dtype=np.int64), np.array([True, False, True]))
  rm = par.MaskedArray(np.array([1, 2], dtype=np.int64), np.array([True, False]))
  am = ppd.DataFrame.from_dict({"k": lm, "lv": np.arange(3, dtype=np.int64)})
  bm = ppd.DataFrame.from_dict({"k": rm, "rv": np.array([100.0, 200.0])})
  with par.options(verify=True):
    mm = _j_merge_left(am, bm)
  np.testing.assert_array_equal(mm["rv"].values.valid, np.array([True, False, False]))
  np.testing.assert_allclose(mm["rv"].values.data[0], 100.0)


@pytest.mark.parametrize(
  "keys",
  [
    [-(1 << 63), -(1 << 63) + 1, -(1 << 63)],
    [(1 << 63) - 1, (1 << 63) - 2, (1 << 63) - 1],
    [-(1 << 63), (1 << 63) - 1, -(1 << 63)],
    [0, 65535, 0],
    [0, 65536, 0],
    [],
  ],
)
def test_merge_preserves_first_match_across_integer_spans(keys):
  left_keys = np.array([*keys, 42], dtype=np.int64)
  right_keys = np.array(keys, dtype=np.int64)
  left = ppd.DataFrame.from_dict({"k": left_keys})
  right = ppd.DataFrame.from_dict({"k": right_keys, "rv": np.arange(len(keys), dtype=np.int64)})
  for result in (left.merge(right, on="k", how="left"), _j_merge_left(left, right)):
    rows = result["rv"].values
    np.testing.assert_array_equal(rows.valid, [True] * len(keys) + [False])
    np.testing.assert_array_equal(rows.data[rows.valid], [keys.index(k) for k in keys])


def test_merge_masked_sparse_and_all_invalid():
  left = ppd.DataFrame.from_dict({"k": np.array([1, 100001, 0], dtype=np.int64)})
  for valid in ([False, True, True, True], [False] * 4):
    keys = par.MaskedArray(np.array([1, 1, 100001, 1], dtype=np.int64), np.array(valid))
    right = ppd.DataFrame.from_dict({"k": keys, "rv": np.arange(4, dtype=np.int64)})
    rows = _j_merge_left(left, right)["rv"].values
    np.testing.assert_array_equal(rows.valid, [valid[1], valid[2], False])
    np.testing.assert_array_equal(rows.data[rows.valid], [1, 2] if valid[1] else [])


def test_topk_nlargest_nsmallest_ties_nans_and_adversarial():
  rng = np.random.default_rng(27102)
  n = 20_000
  scores = rng.normal(0.0, 10.0, size=n)
  # Inject ties, +/-inf, NaNs, and -0.0/+0.0
  scores[100] = 999.0
  scores[5000] = 999.0
  scores[15000] = 999.0
  scores[200] = np.nan
  scores[7000] = np.nan
  scores[300] = np.inf
  scores[400] = -np.inf
  ids = np.arange(n, dtype=np.int64)
  labels = par.RaggedArray.from_sequences([np.frombuffer(f"r{i % 32:02d}".encode(), np.uint8) for i in range(n)])
  df = ppd.DataFrame.from_dict({"id": ids, "score": scores, "label": labels})
  ser = ppd.Series(scores, "score")

  ref_desc = np.argsort(-scores, kind="mergesort")[:50]
  ref_asc = np.argsort(scores, kind="mergesort")[:50]
  with par.options(verify=True):
    top50 = _j_df_nlargest(df, 50)
    bot50 = _j_df_nsmallest(df, 50)
    stop50 = _j_ser_nlargest(ser, 50)
    sbot50 = _j_ser_nsmallest(ser, 50)
  np.testing.assert_array_equal(top50["id"].values, ref_desc)
  np.testing.assert_array_equal(bot50["id"].values, ref_asc)
  np.testing.assert_allclose(stop50.values, scores[ref_desc], equal_nan=True)
  np.testing.assert_allclose(sbot50.values, scores[ref_asc], equal_nan=True)

  # Adversarial all-equal array (ties must preserve exact 0..49 order)
  eq_scores = np.full(10_000, 7.0, dtype=np.float64)
  eq_df = ppd.DataFrame.from_dict({"id": np.arange(10_000, dtype=np.int64), "score": eq_scores})
  with par.options(verify=True):
    eq_top = _j_df_nlargest(eq_df, 50)
    eq_bot = _j_df_nsmallest(eq_df, 50)
  np.testing.assert_array_equal(eq_top["id"].values, np.arange(50, dtype=np.int64))
  np.testing.assert_array_equal(eq_bot["id"].values, np.arange(50, dtype=np.int64))

  # Adversarial >99.9% NaNs (< k valid elements -> fallback places NaNs last)
  nan_scores = np.full(10_000, np.nan, dtype=np.float64)
  nan_scores[42] = 3.0
  nan_scores[999] = 10.0
  nan_df = ppd.DataFrame.from_dict({"id": np.arange(10_000, dtype=np.int64), "score": nan_scores})
  with par.options(verify=True):
    nan_top = _j_df_nlargest(nan_df, 10)
  assert nan_top["id"].values[0] == 999
  assert nan_top["id"].values[1] == 42
  assert np.all(np.isnan(nan_top["score"].values[2:]))


# ---------------------------------------------------------------------------
# 4. align_rows O(N) unique-index fast path & duplicate fallback + CUDA parity
# ---------------------------------------------------------------------------


@par.jit
def _j_align_sub(left, right):
  res = left - right
  return res.index.levels[0], res.values.fillna(np.nan)


def test_align_rows_unique_and_duplicate_indices():
  pd = pytest.importorskip("pandas")
  rng = np.random.default_rng(27103)

  # Unique shuffled indices
  keys = np.arange(2048, dtype=np.int64)
  l_pd = pd.Series(rng.normal(size=len(keys)), index=rng.permutation(keys * 2), name="x")
  r_pd = pd.Series(rng.normal(size=len(keys)), index=rng.permutation(keys + 512), name="x")
  ref = l_pd - r_pd
  with par.options(verify=True):
    idx_got, vals_got = _j_align_sub(l_pd, r_pd)
  np.testing.assert_array_equal(idx_got, ref.index.to_numpy())
  np.testing.assert_allclose(vals_got, ref.to_numpy(), equal_nan=True)

  # Duplicate indices (must fall back to exact Cartesian outer alignment)
  ld = pd.Series([1.0, 2.0, 3.0], index=pd.Index([2, 1, 2]), name="x")
  rd = pd.Series([10.0, 20.0, 30.0], index=pd.Index([2, 2, 3]), name="x")
  ref_d = ld - rd
  with par.options(verify=True):
    idx_d, vals_d = _j_align_sub(ld, rd)
  np.testing.assert_array_equal(idx_d, ref_d.index.to_numpy())
  np.testing.assert_allclose(vals_d, ref_d.to_numpy(), equal_nan=True)


def test_multikey_groupby_and_align_cuda_simulator_parity(monkeypatch):
  if sys.platform == "win32":
    pytest.skip("CUDA simulator requires POSIX")
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(27104)
  n = 4096
  k1 = rng.integers(0, 32, size=n, dtype=np.int64)
  k2 = rng.integers(0, 8, size=n, dtype=np.int64)
  val = rng.normal(50.0, 5.0, size=n)
  df = ppd.DataFrame.from_dict({"k1": k1, "k2": k2, "val": val})

  left = ppd.Series(val, "x", ppd.RowLabels((rng.permutation(n),), (None,)))
  right = ppd.Series(val, "x", ppd.RowLabels((rng.permutation(n) + 128,), (None,)))
  with par.options(backend="multicore", verify=True):
    ref = _j_mk_groupby(df)
    ref_idx, ref_diff = _j_align_sub(left, right)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    got = _j_mk_groupby(df)
    idx, diff = _j_align_sub(left, right)
  np.testing.assert_array_equal(idx, ref_idx)
  np.testing.assert_allclose(diff, ref_diff, equal_nan=True)
  np.testing.assert_array_equal(got["k1"].values, ref["k1"].values)
  np.testing.assert_array_equal(got["k2"].values, ref["k2"].values)
  np.testing.assert_allclose(got["val_sum"].values, ref["val_sum"].values, rtol=1e-9)
  np.testing.assert_allclose(got["val_std"].values, ref["val_std"].values, rtol=1e-7, equal_nan=True)


@pytest.mark.parametrize("largest", [False, True])
def test_sampled_topk_extremes_and_missing_cutoff(largest):
  # Every other row is sampled. If the sample is all NaNs, a stable full
  # sort must still find the tied winners in the unsampled half.
  size = 8192
  rows = np.arange(size, dtype=np.int64)
  scores = np.full(size, np.nan)
  scores[1::2] = (rows[1::2] % 139).astype(np.float64)
  scores[101:107:2] = np.inf if largest else -np.inf
  fn = _j_df_nlargest if largest else _j_df_nsmallest
  for values in (scores, np.roll(scores, 1), rows.astype(np.uint64) + np.uint64(2**64 - size)):
    df = ppd.DataFrame.from_dict({"id": rows, "score": values})
    order = sorted((i for i in range(size) if not np.isnan(values[i])), key=values.__getitem__, reverse=largest)
    got = fn(df, 32)
    np.testing.assert_array_equal(got["id"].values, order[:32])
