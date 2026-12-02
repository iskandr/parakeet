import numpy as np
import pytest

import parakeet as par
from parakeet.pandas import to_pandas


@par.jit
def select_rows(frame, threshold):
  return frame.query("0 < x < @threshold & y > 1 | not active").x.values


@par.jit
def new_column(frame, x):
  return frame.eval("z = x * y + @x").z.values


def test_static_expressions_match_pandas_and_resolve_caller_variables():
  pd = pytest.importorskip("pandas")
  frame = pd.DataFrame({"x": [1, -2, 4, 3], "y": [8, 1, 3, 2], "active": [True, True, True, False]})
  threshold = 3
  expected = frame.query("0 < x < @threshold & y > 1 | not active")
  np.testing.assert_array_equal(select_rows(frame, threshold), expected.x)
  np.testing.assert_array_equal(new_column(frame, 10), frame.eval("x * y + 10"))
  assert "z" not in frame


def test_pivot_boundary_exports_both_axes():
  pytest.importorskip("pandas")
  from parakeet.pandas import PivotTable

  pivot = PivotTable(np.array([3, 7]), np.array([11, 19]), np.array([[1, 2], [3, 5]]))
  frame = to_pandas(pivot)
  assert frame.loc[7, 19] == 5
  np.testing.assert_array_equal(frame.index, pivot.index)
  np.testing.assert_array_equal(frame.columns, pivot.columns)


def test_static_dummies_preserve_order_nulls_and_unused_categories():
  pd = pytest.importorskip("pandas")
  import parakeet.pandas as ppd

  @par.jit
  def encode(d):
    return ppd.get_dummies(d, columns=("region",), categories=("b", "a", "unused"), dtype=np.int16)

  data = pd.DataFrame(
    {"x": np.arange(4), "region": pd.Categorical(["a", None, "b", "a"], categories=["b", "a", "unused"])}
  )
  expected = pd.get_dummies(data, columns=["region"], dtype=np.int16)
  pd.testing.assert_frame_equal(to_pandas(encode(data)), expected)


def test_unsupported_table_expression_is_rejected_during_elaboration():
  from parakeet.pandas import DataFrame
  from parakeet.errors import UnsupportedError, TypeInferenceError

  @par.jit
  def unknown(frame):
    return frame.query("missing > 0")

  @par.jit
  def method_call(frame):
    return frame.eval("x.sort_values()")

  frame = DataFrame.from_dict({"x": np.arange(4)})
  with pytest.raises(TypeInferenceError, match="unknown column"):
    unknown(frame)
  with pytest.raises(UnsupportedError, match="unsupported column expression syntax"):
    method_call(frame)


def test_query_requires_boolean_rows_and_treats_missing_as_false():
  pd = pytest.importorskip("pandas")
  from parakeet.errors import UnsupportedError

  @par.jit
  def query(frame):
    return frame.query("keep").x.values

  frame = pd.DataFrame({"x": [1, 2, 3], "keep": pd.array([True, None, False], dtype="boolean")})
  np.testing.assert_array_equal(query(frame), [1])
  with pytest.raises(UnsupportedError, match="boolean row mask"):
    query(frame.assign(keep=[1, 0, 1]))


def test_static_pivot_categories_and_missing_category_fill():
  pd = pytest.importorskip("pandas")
  import parakeet.pandas as ppd

  frame = pd.DataFrame(
    {
      "sample": [1, 3, 1, 2, 1],
      "region": pd.Categorical(["a", None, "b", "b", "a"], categories=["a", "b", "unused"]),
      "value": [2.0, 4.0, 8.0, 1.0, 6.0],
    }
  )

  @par.jit
  def pivot(d):
    return ppd.pivot_table(d, "value", "sample", "region", categories=("b", "a", "unused"))

  @par.jit
  def fill(d):
    return d.region.fillna("unused")

  @par.jit
  def unknown(d):
    return d.region.fillna("missing")

  got = ppd.to_pandas(pivot(frame))
  want = frame.pivot_table(index="sample", columns="region", values="value", observed=False, dropna=False)
  np.testing.assert_allclose(got, want[["b", "a", "unused"]], equal_nan=True)
  pd.testing.assert_series_equal(ppd.to_pandas(fill(frame)), frame.region.fillna("unused"))
  with pytest.raises(TypeError, match="new category"):
    unknown(frame)


@pytest.mark.parametrize(
  "labels1,labels2",
  [
    ([7, 1, 1, 3], [2, 1, 1]),
    (["b", "a", "a"], ["c", "a"]),
    ([7, 1, 1], [7, 1, 1]),
    ([], [2, 1]),
  ],
)
def test_outer_aligned_column_arithmetic(labels1, labels2):
  pd = pytest.importorskip("pandas")

  @par.jit
  def add(frame, column):
    return frame.x + column

  left = pd.Series(np.arange(len(labels1), dtype=float), index=pd.Index(labels1, name="id"), name="x")
  right = pd.Series(np.arange(len(labels2), dtype=float) + 4, index=pd.Index(labels2, name="id"), name="x")
  if not labels1:
    left.index = left.index.astype(right.index.dtype)
  pd.testing.assert_series_equal(to_pandas(add(left.to_frame(), right)), left + right)


def test_multiindex_alignment_preserves_levels_and_cartesian_duplicates():
  pd = pytest.importorskip("pandas")

  @par.jit
  def gain(left, right):
    return (left - right) * 2

  rows = pd.MultiIndex.from_tuples([("z", 2), ("a", 7), ("a", 7)], names=["group", "i"])
  cols = pd.MultiIndex.from_tuples([("a", 7), ("b", 5), ("a", 7)], names=["group", "i"])
  a, b = pd.Series([2.0, 3.0, 8.0], index=rows), pd.Series([5.0, 1.0, 2.0], index=cols)
  pd.testing.assert_series_equal(to_pandas(gain(a, b)), (a - b) * 2)


def test_extend_dictionary_before_filling_missing_codes():
  pd = pytest.importorskip("pandas")
  import parakeet.pandas as ppd

  source = pd.Series(pd.Categorical(["a", None], categories=["a"], ordered=True), name="x")
  imported = ppd.from_pandas(source)
  extended = ppd.Series(imported.values.with_category("unknown"), "x")

  @par.jit
  def fill(s):
    return s.fillna("unknown")

  pd.testing.assert_series_equal(to_pandas(fill(extended)), source.cat.add_categories(["unknown"]).fillna("unknown"))
  assert imported.values.codes is extended.values.codes
  assert list(source.cat.categories) == ["a"]


def test_default_ranges_align_singletons_and_unequal_lengths():
  pd = pytest.importorskip("pandas")

  @par.jit
  def difference(left, right):
    return (left - right) * 2

  for nl, nr in ((4, 1), (1, 4), (0, 3), (3, 0), (3, 3)):
    left = pd.Series(np.arange(nl, dtype=np.int64), name="x")
    right = pd.Series(np.arange(nr, dtype=np.int64) + 4, name="x")
    pd.testing.assert_series_equal(to_pandas(difference(left, right)), (left - right) * 2)


def test_filter_default_index_then_align_and_preserve_fast_path():
  pd = pytest.importorskip("pandas")

  @par.jit
  def within(frame):
    return (frame.x + frame.y).values

  @par.jit
  def filtered(frame):
    return frame.x[frame.x > 0] - frame.y

  @par.jit
  def query_arithmetic(frame):
    subset = frame.query("x > 0")
    return subset.eval("x * (y + 1)").values

  df = pd.DataFrame({"x": [0, 2, 4], "y": [3, 6, 1]})
  np.testing.assert_array_equal(query_arithmetic(df), df.query("x > 0").eval("x * (y + 1)"))
  np.testing.assert_array_equal(within(df), df.x + df.y)
  pd.testing.assert_series_equal(to_pandas(filtered(df)), df.x[df.x > 0] - df.y)


def test_power_alignment_preserves_identity_at_unmatched_labels():
  pd = pytest.importorskip("pandas")

  @par.jit
  def power(left, right):
    return left**right

  a = pd.Series([1.0, 4.0, 3.0], index=["a", "b", "c"])
  b = pd.Series([0.0, 2.0, 4.0], index=["d", "b", "e"])
  pd.testing.assert_series_equal(to_pandas(power(a, b)), a**b)


def test_explicit_writeback_updates_named_columns_and_rejects_a_different_axis():
  pd = pytest.importorskip("pandas")
  import parakeet.pandas as ppd

  @par.jit
  def adjust(frame):
    frame["total"] = frame.x * 3
    frame["x"] = frame.x + 1
    return frame

  target = pd.DataFrame({"x": [4, 1]}, index=pd.Index([7, 7], name="row"))
  original = target.copy()
  result = adjust(target)
  pd.testing.assert_frame_equal(target, original)
  other = target.set_axis([1, 2])
  with pytest.raises(ValueError, match="identical row indexes"):
    ppd.update_inplace(other, result)
  pd.testing.assert_frame_equal(other, original.set_axis([1, 2]))
  assert ppd.update_inplace(target, result) is target
  pd.testing.assert_frame_equal(target, original.assign(x=original.x + 1, total=original.x * 3))


_GLOBAL_REGIONS = ("east", "west")


def _assert_frame_matches(got_pk, want_pd):
  import pandas as pd

  got_pd = to_pandas(got_pk)
  assert got_pd.index.name == want_pd.index.name
  assert list(got_pd.index) == list(want_pd.index)
  assert list(got_pd.columns) == list(want_pd.columns)
  for col in want_pd.columns:
    g, w = got_pd[col], want_pd[col]
    np.testing.assert_array_equal(g.isna().to_numpy(), w.isna().to_numpy())
    if isinstance(w.dtype, pd.CategoricalDtype):
      pd.testing.assert_series_equal(g, w)
    elif w.dtype.kind in "biuf" or getattr(getattr(w, "dtype", None), "numpy_dtype", None) is not None:
      np.testing.assert_allclose(
        g.to_numpy(dtype=float, na_value=np.nan),
        w.to_numpy(dtype=float, na_value=np.nan),
        equal_nan=True,
      )
    else:
      got_vals = [v.decode("utf-8") if isinstance(v, bytes) else (None if pd.isna(v) else v) for v in g]
      want_vals = [None if pd.isna(v) else v for v in w]
      assert got_vals == want_vals


def test_query_membership_literals_and_math_match_pandas():
  pd = pytest.importorskip("pandas")

  @par.jit
  def filter_regions_and_delta(frame):
    return frame.query("region in ['east', 'west'] and abs(delta) > 0.5")

  @par.jit
  def exclude_regions(frame):
    return frame.query("region not in ('east', 'west')")

  @par.jit
  def filter_set_and_empty(frame):
    return frame.query("code in {10, -20}"), frame.query("code in []"), frame.query("code not in []")

  df = pd.DataFrame(
    {
      "region": ["east", "north", "west", "south", "east", "west"],
      "delta": [-0.8, 1.2, 0.25, -2.0, 0.6, -1.5],
      "code": [10, 20, -20, 30, 10, 40],
    },
    index=pd.Index(["r0", "r1", "r2", "r3", "r4", "r5"], name="row"),
  )
  _assert_frame_matches(
    filter_regions_and_delta(df),
    df.query("region in ['east', 'west'] and abs(delta) > 0.5"),
  )
  _assert_frame_matches(
    exclude_regions(df),
    df.query("region not in ('east', 'west')"),
  )
  in_set, empty_in, empty_not_in = filter_set_and_empty(df)
  _assert_frame_matches(in_set, df.query("code in [10, -20]"))
  _assert_frame_matches(empty_in, df.query("code in []"))
  _assert_frame_matches(empty_not_in, df.query("code not in []"))


def test_query_membership_with_nulls_and_categoricals_matches_pandas():
  pd = pytest.importorskip("pandas")

  @par.jit
  def q_in_str(frame):
    return frame.query("region in ['east', 'west'] and abs(delta) > 0.5")

  @par.jit
  def q_not_in_str(frame):
    return frame.query("region not in ['east', 'west']")

  @par.jit
  def q_in_int(frame):
    return frame.query("code in [1, 2]")

  @par.jit
  def q_not_in_int(frame):
    return frame.query("code not in [1, 2]")

  df_str = pd.DataFrame(
    {
      "region": ["east", None, "west", "north", "east"],
      "delta": pd.array([-0.8, 2.0, None, 1.5, 0.9], dtype="Float64"),
      "code": pd.array([1, None, 2, 3, 1], dtype="Int64"),
    }
  )
  _assert_frame_matches(
    q_in_str(df_str),
    df_str.query("region in ['east', 'west'] and abs(delta) > 0.5", engine="python"),
  )
  _assert_frame_matches(
    q_not_in_str(df_str),
    df_str.query("region not in ['east', 'west']", engine="python"),
  )
  _assert_frame_matches(
    q_in_int(df_str),
    df_str.query("code in [1, 2]", engine="python"),
  )
  _assert_frame_matches(
    q_not_in_int(df_str),
    df_str.query("code not in [1, 2]", engine="python"),
  )

  df_cat = pd.DataFrame(
    {
      "region": pd.Categorical(["east", None, "west", "north", "east"], categories=["east", "west", "north"]),
      "delta": [-0.8, 2.0, 0.1, 1.5, 0.9],
    }
  )
  _assert_frame_matches(
    q_in_str(df_cat),
    df_cat.query("region in ['east', 'west'] and abs(delta) > 0.5"),
  )
  _assert_frame_matches(
    q_not_in_str(df_cat),
    df_cat.query("region not in ['east', 'west']"),
  )


def test_query_membership_local_sequences_and_sets():
  pd = pytest.importorskip("pandas")

  @par.jit
  def by_arg(frame, allowed):
    return frame.query("region in @allowed"), frame.query("region not in @allowed")

  @par.jit
  def by_local_list(frame):
    local_regions = ["east", "west"]
    local_codes = [10, 30]
    return frame.query("region in @local_regions and code in @local_codes")

  @par.jit
  def by_global(frame):
    return frame.query("region in @_GLOBAL_REGIONS")

  @par.jit
  def by_code_arg(frame, allowed):
    return frame.query("code in @allowed"), frame.query("code not in @allowed")

  df = pd.DataFrame(
    {
      "region": ["east", None, "west", "north", "east"],
      "code": pd.array([10, 20, 30, None, 40], dtype="Int64"),
    }
  )
  for allowed in (("east", "west"), {"east", "west"}, ["east", "west"], []):
    got_in, got_not_in = by_arg(df, allowed)
    want_in = df.query("region in @allowed", engine="python")
    want_not_in = df.query("region not in @allowed", engine="python")
    _assert_frame_matches(got_in, want_in)
    _assert_frame_matches(got_not_in, want_not_in)

  for allowed in ((10, 30), {10, 30}, [10, 30], []):
    got_in, got_not_in = by_code_arg(df, allowed)
    want_in = df.query("code in @allowed", engine="python")
    want_not_in = df.query("code not in @allowed", engine="python")
    _assert_frame_matches(got_in, want_in)
    _assert_frame_matches(got_not_in, want_not_in)

  local_regions = ["east", "west"]
  local_codes = [10, 30]
  _assert_frame_matches(
    by_local_list(df),
    df.query("region in @local_regions and code in @local_codes", engine="python"),
  )
  _assert_frame_matches(
    by_global(df),
    df.query("region in @_GLOBAL_REGIONS", engine="python"),
  )


def test_eval_math_functions_dense_and_masked_match_pandas():
  pd = pytest.importorskip("pandas")
  from parakeet.arrow import MaskedArray

  @par.jit
  def dense_math(frame):
    hypot = frame.eval("sqrt(x * x + y * y)")
    ex = frame.eval("exp(x)")
    lg = frame.eval("log(abs(x) + 1.0)")
    mn = frame.eval("minimum(x, y)")
    mx = frame.eval("maximum(x, 0.0)")
    wh = frame.eval("z = where(x > 0, sqrt(x), y)")
    return hypot, ex, lg, mn, mx, wh

  df = pd.DataFrame({"x": [-2.0, 0.0, 4.0, 9.0], "y": [3.0, -1.0, 3.0, 12.0]}, index=["a", "b", "c", "d"])
  hypot, ex, lg, mn, mx, wh = dense_math(df)
  pd.testing.assert_series_equal(to_pandas(hypot), df.eval("sqrt(x * x + y * y)"), check_names=False)
  pd.testing.assert_series_equal(to_pandas(ex), df.eval("exp(x)"), check_names=False)
  pd.testing.assert_series_equal(to_pandas(lg), df.eval("log(abs(x) + 1.0)"), check_names=False)
  np.testing.assert_allclose(mn.values, np.minimum(df.x.to_numpy(), df.y.to_numpy()))
  np.testing.assert_allclose(mx.values, np.maximum(df.x.to_numpy(), 0.0))
  expected_wh = df.assign(z=np.where(df.x > 0, np.sqrt(np.maximum(df.x, 0.0)), df.y))
  pd.testing.assert_frame_equal(to_pandas(wh), expected_wh)

  # Nullable Float64 / MaskedArray null propagation (including unchosen null branch in where)
  @par.jit
  def masked_math(frame):
    hypot = frame.eval("sqrt(x * x + y * y)")
    ex = frame.eval("exp(x)")
    lg = frame.eval("log(abs(x) + 1.0)")
    mn = frame.eval("minimum(x, y)")
    mx = frame.eval("maximum(x, y)")
    wh = frame.eval("where(cond, x, y)")
    return hypot, ex, lg, mn, mx, wh

  df_na = pd.DataFrame(
    {
      "x": pd.array([-3.0, None, 4.0, 0.0], dtype="Float64"),
      "y": pd.array([4.0, 2.0, None, 5.0], dtype="Float64"),
      "cond": pd.array([True, False, True, None], dtype="boolean"),
    }
  )
  hypot_m, ex_m, lg_m, mn_m, mx_m, wh_m = masked_math(df_na)
  for s, expected_valid, want in (
    (hypot_m, [True, False, False, True], df_na.eval("sqrt(x * x + y * y)", engine="python")),
    (ex_m, [True, False, True, True], df_na.eval("exp(x)", engine="python")),
    (lg_m, [True, False, True, True], df_na.eval("log(abs(x) + 1.0)", engine="python")),
    (mn_m, [True, False, False, True], pd.Series(pd.array([-3.0, None, None, 0.0], dtype="Float64"))),
    (mx_m, [True, False, False, True], pd.Series(pd.array([4.0, None, None, 5.0], dtype="Float64"))),
    # Row 0: cond=True -> x=-3.0; Row 1: cond=False -> y=2.0 (unchosen x=NA must not poison!);
    # Row 2: cond=True -> x=4.0 (unchosen y=NA must not poison!); Row 3: cond=NA -> False -> y=5.0.
    (wh_m, [True, True, True, True], pd.Series(pd.array([-3.0, 2.0, 4.0, 5.0], dtype="Float64"))),
  ):
    assert isinstance(s.values, MaskedArray)
    np.testing.assert_array_equal(s.values.valid, expected_valid)
    np.testing.assert_allclose(
      to_pandas(s).to_numpy(dtype=float, na_value=np.nan),
      want.to_numpy(dtype=float, na_value=np.nan),
      equal_nan=True,
    )


def test_eval_column_named_like_math_helper_and_rejects_unknown_calls():
  from parakeet.errors import UnsupportedError
  from parakeet.pandas import DataFrame

  @par.jit
  def shadow_log(frame):
    return frame.eval("log(log)").values

  @par.jit
  def unknown_fn(frame):
    return frame.eval("sin(x)")

  @par.jit
  def dynamic_local_fn(frame, fn):
    return frame.eval("@fn(x)")

  @par.jit
  def wrong_arity(frame):
    return frame.eval("abs(x, x)")

  @par.jit
  def keyword_arg(frame):
    return frame.eval("abs(x=x)")

  @par.jit
  def nested_list_in(frame):
    return frame.query("x in [[1, 2]]")

  @par.jit
  def scalar_in(frame):
    return frame.query("x in 5")

  frame = DataFrame.from_dict({"x": np.array([1.0, 2.0, 3.0]), "log": np.array([1.0, np.e, np.e**2])})
  np.testing.assert_allclose(shadow_log(frame), [0.0, 1.0, 2.0])
  with pytest.raises(UnsupportedError, match="unsupported column expression syntax"):
    unknown_fn(frame)
  with pytest.raises(UnsupportedError, match="unsupported column expression syntax"):
    dynamic_local_fn(frame, np.sin)
  with pytest.raises(UnsupportedError, match="expects 1 argument"):
    wrong_arity(frame)
  with pytest.raises(UnsupportedError, match="keyword arguments"):
    keyword_arg(frame)
  with pytest.raises(UnsupportedError, match="unsupported column expression syntax"):
    nested_list_in(frame)
  with pytest.raises(UnsupportedError, match="membership test requires"):
    scalar_in(frame)


def test_nullable_integer_series_roundtrip_preserves_int64_precision():
  pd = pytest.importorskip("pandas")
  import parakeet.pandas as ppd

  big = pd.Series([9007199254740993, pd.NA], dtype="Int64", name="big")
  rt = to_pandas(ppd.from_pandas(big))
  pd.testing.assert_series_equal(rt, big)
  assert int(rt.iloc[0]) == 9007199254740993
  assert pd.isna(rt.iloc[1])

  labeled = pd.Series([9007199254740993, pd.NA], index=["a", "b"], dtype="Int64", name="big")
  pd.testing.assert_series_equal(to_pandas(ppd.from_pandas(labeled)), labeled)

  @par.jit
  def inc(s):
    return s + 1

  inc_rt = to_pandas(inc(big))
  pd.testing.assert_series_equal(inc_rt, big + 1)
  assert int(inc_rt.iloc[0]) == 9007199254740994
  assert pd.isna(inc_rt.iloc[1])

  u64 = pd.Series([18446744073709551615, pd.NA], dtype="UInt64")
  pd.testing.assert_series_equal(to_pandas(ppd.from_pandas(u64)), u64)

  b_ser = pd.Series([True, pd.NA], dtype="boolean")
  pd.testing.assert_series_equal(to_pandas(ppd.from_pandas(b_ser)), b_ser)
