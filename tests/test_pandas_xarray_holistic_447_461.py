"""Regression tests for holistic pandas & xarray fixes (#447-#461) and outline scope ownership."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.arrow import Table
from parakeet.pandas import DataFrame, Series, concat, cut, from_pandas, merge_asof, to_pandas
from parakeet.frontend.table_index import RangeAxis, RowLabels
from parakeet.xarray import DataArray


# ---------------------------------------------------------------------------
# #447, #450: Collision-free composite factorization & RangeAxis drop_duplicates
# ---------------------------------------------------------------------------


def test_composite_9col_drop_duplicates_and_groupby_no_overflow_447_450():
  """9-column composite keys with 257 distinct tuples must not overflow int64 (#447, #450)."""
  tail = np.r_[np.arange(256, dtype=np.int64), np.int64(0)]
  cols = {"head": np.r_[np.zeros(256, dtype=np.int64), np.int64(1)]}
  for name in "abcdefgh":
    cols[name] = tail.copy()

  df_labeled = DataFrame(Table(cols), RowLabels((np.arange(257, dtype=np.int64) + 10,), (None,)))
  df_range = DataFrame(Table(cols), RangeAxis(257))

  @par.jit(backend="c")
  def n_distinct(d):
    return len(d.drop_duplicates())

  @par.jit(backend="c")
  def n_groups(d):
    return len(d.groupby(["head", "a", "b", "c", "d", "e", "f", "g", "h"]).size())

  assert n_distinct(df_labeled) == 257
  assert n_groups(df_labeled) == 257
  assert n_distinct(df_range) == 257
  assert n_groups(df_range) == 257

  # Empty RangeAxis frame must also compile and return 0 (#450).
  df_empty = DataFrame(Table({"x": np.empty(0, dtype=np.int64)}), RangeAxis(0))
  assert n_distinct(df_empty) == 0


# ---------------------------------------------------------------------------
# #448: Label-aligned column assignment & boolean filtering
# ---------------------------------------------------------------------------


def test_column_assignment_and_boolean_filter_align_by_label_448():
  """df['v'] = s and df[mask] align reordered Series by index label (#448)."""

  @par.jit(backend="c")
  def put(df, s):
    df["v"] = s
    return df

  @par.jit(backend="c")
  def keep(df, mask):
    return df[mask]

  df = DataFrame(Table({"v": np.array([10, 20, 30], dtype=np.int64)}), RowLabels((np.array([10, 20, 30]),), (None,)))
  s = Series(np.array([100, 200, 300], dtype=np.int64), "s", RowLabels((np.array([30, 20, 10]),), (None,)))
  mask = Series(np.array([False, True, True], dtype=np.bool_), "m", RowLabels((np.array([30, 20, 10]),), (None,)))

  out_put = put(df, s)
  np.testing.assert_array_equal(out_put["v"].values.data, [300, 200, 100])
  np.testing.assert_array_equal(out_put["v"].values.valid, [True, True, True])

  out_keep = keep(df, mask)
  np.testing.assert_array_equal(out_keep["v"].values, [10, 20])
  np.testing.assert_array_equal(out_keep.index.levels[0], [10, 20])


# ---------------------------------------------------------------------------
# #449: concat column union & row-label preservation
# ---------------------------------------------------------------------------


def test_concat_unions_columns_and_preserves_labels_449():
  """concat retains union of columns (filling missing with NaN) and concatenates labels (#449)."""

  @par.jit(backend="c")
  def append(left, right):
    return concat((left, right))

  left = DataFrame(Table({"x": np.array([1], dtype=np.int64)}), RowLabels((np.array([10]),), (None,)))
  right = DataFrame(
    Table({"x": np.array([2], dtype=np.int64), "y": np.array([3], dtype=np.int64)}),
    RowLabels((np.array([20]),), (None,)),
  )
  res = append(left, right)
  assert res.columns == ("x", "y")
  np.testing.assert_array_equal(res.index.levels[0], [10, 20])
  np.testing.assert_array_equal(res["x"].values, [1, 2])
  assert np.isnan(res["y"].values[0]) and res["y"].values[1] == 3.0


# ---------------------------------------------------------------------------
# #451: Nearest merge_asof exact tie picks last right duplicate
# ---------------------------------------------------------------------------


def test_merge_asof_nearest_exact_tie_picks_last_451():
  """direction='nearest' picks the last right-hand duplicate on exact matches (#451)."""

  @par.jit(backend="c")
  def join(a, b):
    return merge_asof(a, b, on="t", direction="nearest")

  a = DataFrame(Table({"t": np.array([1, 2, 3], dtype=np.int64)}))
  b = DataFrame(Table({"t": np.array([1, 2, 2, 4], dtype=np.int64), "v": np.array([10, 20, 21, 40], dtype=np.int64)}))
  res = join(a, b)
  np.testing.assert_array_equal(res["v"].values.data, [10, 21, 21])
  np.testing.assert_array_equal(res["v"].values.valid, [True, True, True])


# ---------------------------------------------------------------------------
# #452: Colliding pandas column labels rejected on import
# ---------------------------------------------------------------------------


def test_from_pandas_rejects_colliding_column_labels_452():
  """Distinct labels 1 and '1' must raise ValueError instead of silently overwriting (#452)."""
  pd = pytest.importorskip("pandas")
  frame = pd.DataFrame([[10, 100], [20, 200]], columns=[1, "1"])
  with pytest.raises(ValueError, match="collide"):
    from_pandas(frame)


# ---------------------------------------------------------------------------
# #453, #454, #455, #456, #457: unique, nlargest, tail, bool diff, cut
# ---------------------------------------------------------------------------


def test_series_unique_preserves_first_appearance_order_453():
  """Series.unique preserves order of first appearance (#453)."""

  @par.jit(backend="c")
  def uniq(s):
    return s.unique()

  s = Series(np.array([3, 1, 3, 2], dtype=np.int64))
  np.testing.assert_array_equal(uniq(s), [3, 1, 2])


def test_series_nlargest_keep_first_on_ties_454():
  """Series.nlargest preserves keep='first' tie order on integers (#454)."""

  @par.jit(backend="c")
  def top2(s):
    return s.nlargest(2)

  s = Series(np.array([5, 5, 5], dtype=np.int64), "v", RowLabels((np.array([41, 42, 43]),), (None,)))
  res = top2(s)
  np.testing.assert_array_equal(res.index.levels[0], [41, 42])
  np.testing.assert_array_equal(res.values, [5, 5])


def test_negative_tail_drops_leading_rows_455():
  """tail(-k) drops the first k rows for Series and DataFrame (#455)."""

  @par.jit(backend="c")
  def drop_first(x):
    return x.tail(-1)

  idx = RowLabels((np.array([10, 20, 30]),), (None,))
  s = Series(np.array([10, 20, 30], dtype=np.int64), "v", idx)
  df = DataFrame(Table({"v": np.array([10, 20, 30], dtype=np.int64)}), idx)

  rs = drop_first(s)
  rdf = drop_first(df)
  np.testing.assert_array_equal(rs.index.levels[0], [20, 30])
  np.testing.assert_array_equal(rs.values, [20, 30])
  np.testing.assert_array_equal(rdf.index.levels[0], [20, 30])
  np.testing.assert_array_equal(rdf["v"].values, [20, 30])


def test_boolean_series_diff_logical_change_456():
  """Boolean Series.diff returns logical change (XOR) with leading null (#456)."""

  @par.jit(backend="c")
  def change(s):
    return s.diff()

  s = Series(np.array([True, True, False, True], dtype=np.bool_))
  res = change(s)
  np.testing.assert_array_equal(res.values.valid, [False, True, True, True])
  np.testing.assert_array_equal(res.values.data[1:], [False, True, True])


def test_cut_preserves_index_and_accepts_labels_false_457():
  """cut preserves Series.index and accepts labels=False (#457)."""

  @par.jit(backend="c")
  def run_cut(s):
    return cut(s, 2), cut(s, 2, labels=False)

  idx = RowLabels((np.array([9, 8, 7]),), (None,))
  s = Series(np.array([1.0, 2.0, 3.0]), "x", idx)
  c1, c2 = run_cut(s)
  for c in (c1, c2):
    np.testing.assert_array_equal(c.index.levels[0], [9, 8, 7])
    np.testing.assert_array_equal(c.values.data, [0, 0, 1])
    np.testing.assert_array_equal(c.values.valid, [True, True, True])


def test_pandas_roundtrip_parity_suite():
  """End-to-end pandas parity across #447-#457 when pandas is installed."""
  pd = pytest.importorskip("pandas")

  def put(df, s):
    df["v"] = s
    return df

  def keep(df, mask):
    return df[mask]

  df = pd.DataFrame({"v": [10, 20, 30]}, index=[10, 20, 30])
  s = pd.Series([100, 200, 300], index=[30, 20, 10])
  assert to_pandas(par.jit(put)(df.copy(), s))["v"].to_dict() == put(df.copy(), s)["v"].to_dict()
  assert to_pandas(par.jit(keep)(df.copy(), s > 150))["v"].to_dict() == keep(df.copy(), s > 150)["v"].to_dict()


# ---------------------------------------------------------------------------
# #458-#461: xarray nearest int64, float16 mean, scalar metadata, where dtype
# ---------------------------------------------------------------------------


def test_xarray_nearest_int64_min_458():
  """Nearest lookup between INT64_MIN and 5 chooses 5 without signed overflow (#458)."""

  @par.jit(backend="c")
  def closest(a):
    r = a.sel(t=1, method="nearest")
    return r.data, r.coords["t"][1]

  da = DataArray(
    np.array([10.0, 20.0]),
    ("t",),
    {"t": (("t",), np.array([-(2**63), 5], dtype=np.int64), {}, None)},
    None,
    {},
  )
  val, coord = closest(da)
  assert float(val) == 20.0 and int(coord) == 5


def test_xarray_float16_mean_65536_459():
  """float16 mean over 65,536 elements widens accumulation and preserves float16 (#459)."""

  @par.jit(backend="c")
  def avg(a):
    return a.mean("t").data

  da = DataArray(np.full(65536, 0.25, dtype=np.float16), ("t",), {}, None, {})
  res = avg(da)
  assert res.dtype == np.float16 and float(res) == 0.25


def test_xarray_conflicting_scalar_metadata_460():
  """Non-index scalar metadata is dropped when unequal and preserved when equal (#460)."""

  @par.jit(backend="c")
  def add_res(a, b):
    r = a + b
    return r.data, r.coords["station"][4]

  a = DataArray(
    np.array([1, 2]),
    ("t",),
    {"t": (("t",), np.array([0, 1]), {}, None), "station": ((), np.array(1), {}, None)},
    None,
    {},
  )
  b_diff = DataArray(
    np.array([1, 2]),
    ("t",),
    {"t": (("t",), np.array([0, 1]), {}, None), "station": ((), np.array(2), {}, None)},
    None,
    {},
  )
  b_same = DataArray(
    np.array([1, 2]),
    ("t",),
    {"t": (("t",), np.array([0, 1]), {}, None), "station": ((), np.array(1), {}, None)},
    None,
    {},
  )
  v_diff, keep_diff = add_res(a, b_diff)
  v_same, keep_same = add_res(a, b_same)
  np.testing.assert_array_equal(v_diff, [2, 4])
  assert not bool(keep_diff)
  np.testing.assert_array_equal(v_same, [2, 4])
  assert bool(keep_same)


def test_xarray_where_int8_returns_float32_461():
  """DataArray.where(cond) widens int8 to float32 rather than float64 (#461)."""

  @par.jit(backend="c")
  def select(a, c):
    return a.where(c).data

  a = DataArray(np.array([2, 3], dtype=np.int8), ("t",), {}, None, {})
  c = DataArray(np.array([True, False]), ("t",), {}, None, {})
  res = select(a, c)
  assert res.dtype == np.float32
  assert res[0] == 2.0 and np.isnan(res[1])
