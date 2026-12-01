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
