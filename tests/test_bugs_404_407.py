"""Regression tests for pandas, xarray, and nested RaggedArray bugs (#404-#407)."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet import pandas as ppd
from parakeet import xarray as pxr
from parakeet.arrow import Table
from parakeet.ragged import RaggedArray
from parakeet.frontend.table_index import RowLabels


def test_parakeet_series_idxmin_idxmax_return_index_labels_404():
  @par.jit(backend="c")
  def labels(df):
    return (df["v"].idxmax(), df["v"].idxmin())

  df = ppd.DataFrame(
    Table({"v": np.array([4, 7, 1], dtype=np.int64)}),
    index=RowLabels((np.array([20, 40, 80], dtype=np.int64),), (None,)),
  )
  got = labels(df)
  assert tuple(int(v) for v in got) == (40, 80)

  # Default RangeIndex returns 0-based positions.
  df_default = ppd.DataFrame(Table({"v": np.array([4, 7, 1], dtype=np.int64)}))
  got_def = labels(df_default)
  assert tuple(int(v) for v in got_def) == (1, 2)

  # MultiIndex returns the tuple of labels.
  df_mi = ppd.DataFrame(
    Table({"v": np.array([4.0, np.nan, 1.0], dtype=np.float64)}),
    index=RowLabels(
      (np.array([10, 20, 30], dtype=np.int64), np.array([1, 2, 3], dtype=np.int64)),
      (None, None),
    ),
  )
  got_mi = labels(df_mi)
  assert (tuple(int(v) for v in got_mi[0]), tuple(int(v) for v in got_mi[1])) == ((10, 1), (30, 3))


def test_pandas_idxmin_idxmax_interop_404():
  pd = pytest.importorskip("pandas")

  @par.jit(backend="c")
  def pandas_labels(x):
    return (x["v"].idxmax(), x["v"].idxmin())

  df = pd.DataFrame({"v": [4, 7, 1]}, index=[20, 40, 80])
  ref = (df["v"].idxmax(), df["v"].idxmin())
  got = pandas_labels(df)
  assert tuple(int(v) for v in got) == tuple(int(v) for v in ref) == (40, 80)


def test_parakeet_series_float_reductions_and_cumops_skipna_405():
  @par.jit(backend="c")
  def f_min(x):
    return x["v"].min()

  @par.jit(backend="c")
  def f_max(x):
    return x["v"].max()

  @par.jit(backend="c")
  def f_any(x):
    return x["v"].any()

  @par.jit(backend="c")
  def f_all(x):
    return x["v"].all()

  @par.jit(backend="c")
  def f_cumsum(x):
    return x["v"].cumsum().values

  @par.jit(backend="c")
  def f_cumprod(x):
    return x["v"].cumprod().values

  @par.jit(backend="c")
  def f_cummax(x):
    return x["v"].cummax().values

  @par.jit(backend="c")
  def f_cummin(x):
    return x["v"].cummin().values

  df_allna = ppd.DataFrame(Table({"v": np.array([np.nan, np.nan], dtype=np.float64)}))
  assert np.isnan(f_min(df_allna))
  assert np.isnan(f_max(df_allna))
  assert bool(f_any(df_allna)) is False
  assert bool(f_all(df_allna)) is True

  df_zero_na = ppd.DataFrame(Table({"v": np.array([0.0, np.nan], dtype=np.float64)}))
  assert bool(f_any(df_zero_na)) is False
  assert bool(f_all(df_zero_na)) is False

  df_one_na = ppd.DataFrame(Table({"v": np.array([1.0, np.nan], dtype=np.float64)}))
  assert bool(f_any(df_one_na)) is True
  assert bool(f_all(df_one_na)) is True

  df_scan = ppd.DataFrame(Table({"v": np.array([1.0, np.nan, 3.0, 2.0], dtype=np.float64)}))
  np.testing.assert_allclose(f_cumsum(df_scan), np.array([1.0, np.nan, 4.0, 6.0]), equal_nan=True)
  np.testing.assert_allclose(f_cumprod(df_scan), np.array([1.0, np.nan, 3.0, 6.0]), equal_nan=True)
  np.testing.assert_allclose(f_cummax(df_scan), np.array([1.0, np.nan, 3.0, 3.0]), equal_nan=True)
  np.testing.assert_allclose(f_cummin(df_scan), np.array([1.0, np.nan, 1.0, 1.0]), equal_nan=True)


def test_pandas_float_reductions_and_cumops_interop_405():
  pd = pytest.importorskip("pandas")

  @par.jit(backend="c")
  def f_min(x):
    return x["v"].min()

  @par.jit(backend="c")
  def f_any(x):
    return x["v"].any()

  @par.jit(backend="c")
  def f_cumsum(x):
    return x["v"].cumsum().values

  assert np.isnan(f_min(pd.DataFrame({"v": [np.nan, np.nan]})))
  assert bool(f_any(pd.DataFrame({"v": [0.0, np.nan]}))) is False
  df_scan = pd.DataFrame({"v": [1.0, np.nan, 3.0]})
  np.testing.assert_allclose(f_cumsum(df_scan), df_scan["v"].cumsum().to_numpy(), equal_nan=True)


def test_parakeet_xarray_same_coord_with_nan_406():
  @par.jit(backend="c")
  def add_self(x):
    out = x + x
    return (out.data, out.coords["t"][1])

  da = pxr.DataArray(
    np.array([1.0, 2.0], dtype=np.float64),
    ("t",),
    {"t": (("t",), np.array([np.nan, 2.0], dtype=np.float64), {}, None)},
    None,
    {},
  )
  got_data, got_coord = add_self(da)
  np.testing.assert_allclose(got_data, np.array([2.0, 4.0]))
  np.testing.assert_allclose(got_coord, np.array([np.nan, 2.0]), equal_nan=True)

  @par.jit(backend="c")
  def eq_nan(a, b):
    return np.array_equal(a, b, equal_nan=True)

  @par.jit(backend="c")
  def eq_default(a, b):
    return np.array_equal(a, b)

  arr = np.array([np.nan, 2.0])
  assert bool(eq_nan(arr, arr)) is True
  assert bool(eq_default(arr, arr)) is False


def test_xarray_same_coord_with_nan_interop_406():
  xr = pytest.importorskip("xarray")

  @par.jit(backend="c")
  def add_self(x):
    return x + x

  da = xr.DataArray([1.0, 2.0], dims="t", coords={"t": [np.nan, 2.0]})
  ref = da + da
  got = add_self(da)
  np.testing.assert_allclose(got.values, ref.values)
  np.testing.assert_allclose(got.coords["t"].values, ref.coords["t"].values, equal_nan=True)


def test_nested_ragged_boolean_and_index_selection_407():
  inner = RaggedArray.from_sequences([[1, 2], [3], [4]], dtype=np.int64)
  outer = RaggedArray(inner, np.array([0, 2, 2, 3], dtype=np.int64))

  mask = np.array([True, False, False])
  sel = outer[mask]
  assert len(sel) == 1
  assert isinstance(sel[0], RaggedArray)
  assert [list(r) for r in sel[0]] == [[1, 2], [3]]

  sel_both = outer[np.array([True, True, True])]
  assert len(sel_both) == 3
  assert [list(r) for r in sel_both[0]] == [[1, 2], [3]]
  assert len(sel_both[1]) == 0
  assert [list(r) for r in sel_both[2]] == [[4]]

  sel_int = outer[[2, 0]]
  assert [list(r) for r in sel_int[0]] == [[4]]
  assert [list(r) for r in sel_int[1]] == [[1, 2], [3]]

  sel_empty = outer[np.array([False, False, False])]
  assert len(sel_empty) == 0
  assert isinstance(sel_empty.values, RaggedArray)
  assert len(sel_empty.values) == 0


def test_nested_ragged_awkward_interop_407():
  ak = pytest.importorskip("awkward")
  from parakeet.sequence_inputs import from_awkward

  a = ak.Array([[[1, 2], [3]], [], [[4]]])
  mask = np.array([True, False, False])
  imported = from_awkward(a)
  got = imported[mask][0]
  assert [list(r) for r in got] == a[mask][0].to_list()
