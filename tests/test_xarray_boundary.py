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
