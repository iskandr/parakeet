import numpy as np
import pytest

import parakeet as par

xr = pytest.importorskip("xarray")


def test_named_broadcast_and_reduce():
  @par.jit
  def calculation(a, b):
    return (a + b).mean("lat").transpose("time", "lon")

  a = xr.DataArray(
    np.arange(6, dtype="f").reshape(2, 3),
    dims=("lat", "lon"),
    coords={"lat": [1, 2], "lon": [4, 5, 6]},
    name="rain",
    attrs={"units": "mm"},
  )
  b = xr.DataArray(
    np.arange(8, dtype="f").reshape(4, 2),
    dims=("time", "lat"),
    coords={"time": [0, 1, 2, 3], "lat": [1, 2]},
    name="rain",
  )
  a.data[0, 0] = np.nan
  xr.testing.assert_identical(calculation(a, b), calculation.fn(a, b))
  with pytest.raises(ValueError, match="align"):
    calculation(a, b.assign_coords(lat=[2, 1]))


def test_slices_and_dataset():
  @par.jit
  def sample(ds):
    return ds["temp"].diff("t").isel(t=slice(1, None))

  @par.jit
  def point(a):
    return a.isel(t=1)

  d = xr.Dataset({"temp": ("t", np.array([3.0, 4.0, 2.0, 7.0]))}, coords={"t": [10, 20, 30, 40]})
  xr.testing.assert_identical(sample(d), sample.fn(d))
  xr.testing.assert_identical(point(d.temp), point.fn(d.temp))


def test_numeric_selection_and_shift():
  @par.jit
  def smooth(a):
    return a.sel(t=slice(4, 7)).shift(t=-1).std("x")

  @par.jit
  def nearest(a, v):
    return a.sel(t=v, method="nearest")

  a = xr.DataArray(np.arange(12, dtype="f").reshape(4, 3), dims=("t", "x"), coords={"t": [1, 4, 6, 9]})
  xr.testing.assert_allclose(smooth(a), smooth.fn(a))
  xr.testing.assert_identical(nearest(a, 5), nearest.fn(a, 5))


def test_windows():
  @par.jit
  def pooled(x):
    return x.rolling(t=4, center=True, min_periods=2).std(), x.coarsen(t=2, boundary="trim").mean()

  a = xr.DataArray(np.arange(15, dtype="f").reshape(5, 3), dims=("t", "x"), coords={"t": [1, 3, 6, 8, 9]})
  a.data[1, 2] = np.nan
  for got, ref in zip(pooled(a), pooled.fn(a), strict=True):
    xr.testing.assert_allclose(got, ref)


def test_labeled_gradient_and_unary():
  @par.jit
  def norm(a):
    return np.sin(a).sum(skipna=False).data[()]

  x = xr.DataArray(np.arange(6.0).reshape(3, 2), dims=("t", "x"), coords={"t": [1.0, 2.0, 3.0]}, name="v")
  grad = par.grad(norm.fn)(x)
  xr.testing.assert_identical(grad, np.cos(x))


@pytest.mark.parametrize("descending", [False, True])
def test_datetime_selection_across_units_and_order(descending):
  @par.jit
  def nearest(x, t):
    return x.sel(time=t, method="nearest")

  @par.jit
  def exact(x, t):
    return x.sel(time=t)

  @par.jit
  def period(x):
    return x.sel(time="2021-02")

  times = np.array(["2021-01-30", "2021-02-01", "2021-02-03", "2021-03-01"], dtype="datetime64[s]")
  x = xr.DataArray(np.arange(4.0), dims="time", coords={"time": times})
  if descending:
    x = x.isel(time=slice(None, None, -1))
  for stamp in ["2021-02-02T00:00:00.000", "2021-02-01T23:59:59.999"]:
    label = np.datetime64(stamp)
    xr.testing.assert_identical(nearest(x, label), nearest.fn(x, label))
  xr.testing.assert_identical(exact(x, np.datetime64("2021-02-01")), x.sel(time=np.datetime64("2021-02-01")))
  xr.testing.assert_identical(period(x), period.fn(x))


def test_named_positions_and_scan():
  @par.jit
  def f(x):
    return x.argmin("time"), x.argmax("time"), x.cumsum("time")

  x = xr.DataArray([[np.nan, np.inf], [np.inf, -1.0], [np.inf, np.nan]], dims=("time", "x"), coords={"time": [3, 4, 8]})
  for a, b in zip(f(x), f.fn(x), strict=True):
    xr.testing.assert_identical(a, b)
  with pytest.raises(ValueError, match="NaN"):
    f(x * float("nan"))


def test_joint_coarsening_with_nan_and_datetimes():
  @par.jit
  def f(x):
    w = x.coarsen(t=2, x=2, boundary="trim")
    return w.mean(), w.std(), w.sum()

  a = np.arange(25, dtype="f").reshape(5, 5)
  a[1, :2] = np.nan
  times = np.datetime64("2025-01-01", "ns") + np.arange(5) * 7
  x = xr.DataArray(a, dims=("t", "x"), coords={"t": times, "x": np.arange(5.0)})
  for got, ref in zip(f(x), f.fn(x), strict=True):
    xr.testing.assert_allclose(got, ref)


def test_dataset_selection_and_gradient_retain_coordinates():
  @par.jit
  def select(ds):
    return ds.sel(t=slice("2022-01-01", "2022-01-02")).mean("t")

  def energy(ds):
    return np.sum(ds["u"].data * ds["u"].data) + np.sum(ds["v"].data)

  ds = xr.Dataset(
    {"u": (("t", "x"), np.arange(6.0).reshape(3, 2)), "v": ("x", [4.0, -1.0])},
    coords={"t": np.arange("2022-01-01", "2022-01-04", dtype="datetime64[D]"), "x": [2, 4]},
    attrs={"units": "m"},
  )
  xr.testing.assert_identical(select(ds), select.fn(ds))
  got = par.grad(energy)(ds)
  expected = ds.copy()
  expected["u"] = 2 * ds.u
  expected["v"] = xr.ones_like(ds.v)
  xr.testing.assert_identical(got, expected)


def test_time_index_rejections_and_negative_epoch():
  @par.jit
  def closest(x, q):
    return x.sel(t=q, method="nearest")

  x = xr.DataArray([1.0, 5.0], dims="t", coords={"t": np.array([-4, -2], dtype="datetime64[s]")})
  for q in [np.datetime64(-3000, "ms"), np.datetime64(-3001, "ms")]:
    xr.testing.assert_identical(closest(x, q), closest.fn(x, q))
  with pytest.raises(ValueError, match="NaT"):
    closest(x.assign_coords(t=np.array(["NaT", "1960-01-01"], dtype="datetime64[s]")), np.datetime64("1960-01-01"))
  with pytest.raises(ValueError, match="monotonic"):
    closest(x.assign_coords(t=[2, 2]), 3)
