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
