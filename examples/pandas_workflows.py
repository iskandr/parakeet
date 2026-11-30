"""Real-world pandas workflows compiled with Parakeet (zero external pandas install required).

Demonstrates the general protocols that allow idiomatic pandas code to compile
natively onto Parakeet's core Index* primitives:

1. Attribute column access (``df.price``), functional column assignment
   (``df["rev"] = ...``), callable ``df.assign(k=lambda d: ...)``, and ``df.pipe``
2. NumPy ufuncs directly on ``Series`` (``np.log(df.price)``, ``np.where(...)``)
   via the general ``__array__`` protocol
3. String-key ``groupby`` (single & multi-key), ``agg([len, min, max])``,
   ``merge``, ``value_counts``, and dense ``pivot_table`` via lexicographic
   ``RaggedArray[uint8]`` factorization
4. Time-series calendar extraction (``.dt.year/.month/.day/.dayofweek/.hour``),
   ``ewm().mean()`` (parallel scan), ``rolling().mean()``, and ``interpolate()``
5. Column-wise and row-wise ``df.apply(axis=0|1)``, ``df.describe()``,
   ``df.corr()``, ``cut(x, bins=5)``, and ``concat``

Every function below also accepts real ``pandas.DataFrame`` / ``pandas.Series``
inputs directly when ``pandas`` is installed.
"""

from __future__ import annotations

import numpy as np

import parakeet as par
import parakeet.pandas as ppd


@par.jit
def sales_analytics_pipeline(orders, rates):
  """Attribute access, column assignment, string-key merge/groupby, and pivot_table."""
  orders["rev"] = orders.price * orders.qty
  orders = orders.assign(log_rev=lambda d: np.log(d.rev)).pipe(lambda d: d[d.price >= 15.0])
  joined = ppd.merge(orders, rates, on="country", how="inner")
  joined["usd_rev"] = joined.rev * joined.fx_rate
  by_country = joined.groupby("country").usd_rev.agg([len, min, max])
  piv = ppd.pivot_table(joined, values="usd_rev", index="country", columns="dept", aggfunc="sum")
  hi_rev = np.where(joined.usd_rev > 100.0, joined.usd_rev, 0.0)
  return by_country.table, piv, hi_rev


@par.jit
def timeseries_and_calendar_pipeline(ts_df):
  """Naive epoch-nanosecond .dt calendar extraction, interpolation, rolling & parallel EWM."""
  clean_val = ts_df.val.interpolate()
  ema = clean_val.ewm(span=5).mean()
  roll = clean_val.rolling(3).mean()
  months = ts_df.ts.dt.month
  dows = ts_df.ts.dt.dayofweek
  hours = ts_df.ts.dt.hour
  return clean_val.values, ema.values, roll.values, months.values, dows.values, hours.values


@par.jit
def cleaning_and_summary_pipeline(df):
  """Column/row apply, describe, correlation matrix, cut, and concat."""
  col_ranges = df[["price", "qty"]].apply(lambda c: c.max() - c.min(), axis=0)
  row_totals = df.apply(lambda r: r["price"] * r["qty"], axis=1)
  desc = df[["price", "qty"]].describe()
  corr = df[["price", "qty"]].corr()
  bins = ppd.cut(df.price, bins=4)
  doubled = ppd.concat([df, df])
  return col_ranges.values, row_totals.values, desc.table, corr.table, bins.values, len(doubled)


def main() -> None:
  countries = par.RaggedArray.from_sequences(
    [np.frombuffer(s, np.uint8) for s in (b"US", b"FR", b"US", b"ES", b"FR", b"US", b"IT", b"ES")]
  )
  orders = ppd.DataFrame(
    {
      "country": countries,
      "dept": np.array([0, 1, 1, 0, 0, 1, 0, 1], dtype=np.int64),
      "price": np.array([25.0, 40.0, 10.0, 60.0, 35.0, 80.0, 50.0, 20.0]),
      "qty": np.array([2, 3, 1, 2, 4, 2, 1, 5], dtype=np.int64),
    }
  )
  rates = ppd.DataFrame(
    {
      "country": par.RaggedArray.from_sequences([np.frombuffer(s, np.uint8) for s in (b"US", b"FR", b"ES")]),
      "fx_rate": np.array([1.0, 1.08, 1.08]),
    }
  )

  by_country, piv, hi_rev = sales_analytics_pipeline(orders, rates)
  assert [bytes(s) for s in by_country.columns["country"]] == [b"ES", b"FR", b"US"]
  assert piv.values.shape == (3, 2)
  assert float(np.sum(hi_rev)) > 0.0

  # 6 daily timestamps starting 2024-02-27 (crosses 2024-02-29 leap day!)
  day_ns = np.int64(86_400_000_000_000)
  start_ns = np.int64(1_708_992_000_000_000_000)  # 2024-02-27T00:00:00Z
  ts_df = ppd.DataFrame(
    {
      "ts": start_ns + np.arange(6, dtype=np.int64) * day_ns + np.int64(9 * 3_600_000_000_000),
      "val": np.array([10.0, np.nan, np.nan, 40.0, 50.0, 60.0]),
    }
  )
  clean_v, ema_v, roll_v, months, dows, hours = timeseries_and_calendar_pipeline(ts_df)
  np.testing.assert_allclose(clean_v, [10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
  np.testing.assert_array_equal(months, [2, 2, 2, 3, 3, 3])
  np.testing.assert_array_equal(hours, [9, 9, 9, 9, 9, 9])
  assert len(ema_v) == 6 and len(roll_v) == 6 and len(dows) == 6

  col_ranges, row_totals, desc_t, corr_t, bins_v, n2 = cleaning_and_summary_pipeline(orders)
  np.testing.assert_allclose(col_ranges, [70.0, 4.0])
  np.testing.assert_allclose(row_totals, orders["price"].values * orders["qty"].values)
  assert len(desc_t.columns["price"]) == 8 and np.isclose(corr_t.columns["price"][0], 1.0)
  assert int(np.sum(bins_v.valid)) == 8 and n2 == 16
  print("pandas_workflows OK:", len(by_country), "countries,", n2, "concatenated rows")


if __name__ == "__main__":
  main()
