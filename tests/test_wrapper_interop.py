"""Live ecosystem interop & upstream API-parity tests (pyarrow, pandas, scipy).

Each test skips cleanly when the corresponding optional library is not
installed, so the core zero-dependency CI matrix stays green while the
``interop`` CI job verifies live round-trips and signature/semantics parity.
"""

from __future__ import annotations

import gc

import numpy as np
import pytest

import parakeet as par
import parakeet.arrow as pa_pk
import parakeet.pandas as ppd
import parakeet.scipy as psp


def test_pyarrow_live_roundtrip_and_zero_leaks():
  pa = pytest.importorskip("pyarrow")
  gc.collect()
  before_reg = len(pa_pk._EXPORT_REGISTRY)
  before_structs = len(pa_pk._CAPSULE_STRUCTS)

  # Sliced nullable float array
  pa_arr = pa.array([1.0, None, 3.0, 4.0, None, 6.0], type=pa.float64()).slice(1, 4)
  parakeet_ma = par.from_arrow(pa_arr)
  assert isinstance(parakeet_ma, pa_pk.MaskedArray)
  np.testing.assert_array_equal(parakeet_ma.valid, [False, True, True, False])
  np.testing.assert_allclose(parakeet_ma.dropna(), [3.0, 4.0])
  assert pa.array(parakeet_ma).to_pylist() == [None, 3.0, 4.0, None]

  # Empty Binary / Utf8 / List
  for empty_pa in (
    pa.array([], type=pa.binary()),
    pa.array([], type=pa.large_utf8()),
    pa.array([], type=pa.list_(pa.float32())),
  ):
    got = par.from_arrow(empty_pa)
    assert isinstance(got, par.RaggedArray) and len(got) == 0

  # Nullable top-level Struct fails loudly
  pa_struct = pa.array([{"a": 1}, None], type=pa.struct([("a", pa.int64())]))
  with pytest.raises(NotImplementedError):
    par.from_arrow(pa_struct)

  # PyArrow Table directly into @par.jit and back to PyArrow
  pa_tbl = pa.table(
    {
      "dept": pa.array([0, 1, 0, 1, 2], type=pa.int64()),
      "salary": pa.array([100.0, 200.0, None, 300.0, 150.0], type=pa.float64()),
      "active": pa.array([True, True, True, True, False], type=pa.bool_()),
    }
  )

  @par.jit
  def active_total(tbl):
    kept = tbl[tbl["active"]]
    return kept["salary"].sum(), kept["salary"].count()

  s, c = active_total(pa_tbl)
  assert np.isclose(s, 600.0) and c == 3
  assert pa.table(par.from_arrow(pa_tbl)).to_pydict() == pa_tbl.to_pydict()

  # Empty 0-batch PyArrow Table
  empty_tbl = pa.table({"a": pa.array([], type=pa.int64()), "s": pa.array([], type=pa.string())})
  got_empty = par.from_arrow(empty_tbl)
  assert len(got_empty) == 0 and got_empty["a"].dtype == np.int64

  del pa_arr, parakeet_ma, pa_struct, pa_tbl, empty_tbl, got_empty
  gc.collect()
  assert len(pa_pk._EXPORT_REGISTRY) == before_reg
  assert len(pa_pk._CAPSULE_STRUCTS) == before_structs


def test_scipy_live_parity_and_lazy_registration():
  scipy_special = pytest.importorskip("scipy.special")
  scipy_linalg = pytest.importorskip("scipy.linalg")
  scipy_signal = pytest.importorskip("scipy.signal")

  @par.jit
  def compiled_scipy(x, M, sig_x):
    return (
      scipy_special.erf(x),
      scipy_special.erfc(x),
      scipy_special.gammaln(x + 1.5),
      scipy_special.expit(x),
      scipy_special.ndtr(x),
      scipy_special.xlogy(x, x + 2.0),
      scipy_special.logsumexp(x),
      scipy_linalg.cholesky(M),
      scipy_linalg.cholesky(M, lower=True),
      scipy_signal.lfilter(np.array([0.25]), np.array([1.0, -0.75]), sig_x),
    )

  xf = np.array([0.0, 0.5, 1.25], dtype=np.float32)
  M = np.array([[4.0, 2.0], [2.0, 5.0]], dtype=np.float64)
  sig = np.array([1, 2, 3, 4], dtype=np.int64)
  erf_v, erfc_v, gln_v, expit_v, ndtr_v, xlogy_v, lse_v, U, L, filt = compiled_scipy(xf, M, sig)

  assert erf_v.dtype == np.float32
  assert erfc_v.dtype == np.float32
  assert gln_v.dtype == np.float32
  np.testing.assert_allclose(erf_v, scipy_special.erf(xf), rtol=1e-5)
  np.testing.assert_allclose(erfc_v, scipy_special.erfc(xf), rtol=1e-5)
  np.testing.assert_allclose(gln_v, scipy_special.gammaln(xf + 1.5), rtol=1e-5)
  np.testing.assert_allclose(expit_v, scipy_special.expit(xf), rtol=1e-5)
  np.testing.assert_allclose(ndtr_v, scipy_special.ndtr(xf), rtol=1e-5)
  np.testing.assert_allclose(xlogy_v, scipy_special.xlogy(xf, xf + 2.0), rtol=1e-5)
  np.testing.assert_allclose(lse_v, scipy_special.logsumexp(xf), rtol=1e-5)
  np.testing.assert_allclose(U, scipy_linalg.cholesky(M, lower=False))
  np.testing.assert_allclose(L, scipy_linalg.cholesky(M, lower=True))
  np.testing.assert_allclose(filt, scipy_signal.lfilter([0.25], [1.0, -0.75], sig))

  # Parity on xlogy(0, nan) and logsumexp([-inf, -inf])
  assert np.isnan(psp.special.xlogy(0.0, np.nan))
  assert psp.special.logsumexp(np.array([-np.inf, -np.inf])) == scipy_special.logsumexp([-np.inf, -np.inf])


def test_pandas_live_direct_jit_and_parity():
  pd = pytest.importorskip("pandas")

  pdf = pd.DataFrame(
    {
      "dept": pd.Series([10, 20, 10, 20, 30, 10], dtype="Int64"),
      "name": ["alice", "bob", "carol", "dave", "eve", "frank"],
      "salary": [100.0, 200.0, np.nan, 300.0, 150.0, 50.0],
      "active": [True, True, True, True, False, True],
    }
  )
  bonuses = pd.DataFrame({"dept": [10, 20], "bonus": [15.0, 40.0]})

  @par.jit
  def report(df, right):
    kept = df[df["active"]]
    merged = kept.merge(right, on="dept", how="left")
    gb = merged.groupby("dept")
    agg_df = gb.agg(
      {
        "sum_sal": ("salary", "sum"),
        "avg_sal": ("salary", "mean"),
        "std_sal": ("salary", "std"),
        "n": ("salary", "count"),
      }
    )
    return merged.sort_values("salary", ascending=False), agg_df

  sorted_df, agg_df = report(pdf, bonuses)
  ref_kept = pdf[pdf["active"]]
  ref_grp = ref_kept.groupby("dept")["salary"].agg(["sum", "mean", "std", "count"]).reset_index()

  np.testing.assert_array_equal(agg_df["dept"].values, ref_grp["dept"].to_numpy())
  np.testing.assert_allclose(agg_df["sum_sal"].values, ref_grp["sum"].to_numpy())
  np.testing.assert_allclose(agg_df["avg_sal"].values, ref_grp["mean"].to_numpy())
  np.testing.assert_allclose(agg_df["std_sal"].values, ref_grp["std"].to_numpy())
  np.testing.assert_array_equal(agg_df["n"].values, ref_grp["count"].to_numpy())
  assert [bytes(s) for s in sorted_df["name"].values] == [b"dave", b"bob", b"alice", b"frank", b"carol"]

  # Direct pd.Series into @par.jit verified against pandas itself
  ps = pd.Series([10.0, 20.0, 30.0, 40.0, 15.0], name="px")

  @par.jit
  def ts_ops(s):
    return s.rolling(3).mean(), s.ewm(alpha=0.5).mean(), s.diff(1), s.pct_change(1), s.var(), s.std()

  rm, ema, diff1, pct1, v, sd = ts_ops(ps)
  np.testing.assert_allclose(rm.values, ps.rolling(3).mean().to_numpy(), equal_nan=True)
  np.testing.assert_allclose(ema.values, ps.ewm(alpha=0.5, adjust=False).mean().to_numpy())
  np.testing.assert_allclose(diff1.values, ps.diff(1).to_numpy(), equal_nan=True)
  np.testing.assert_allclose(pct1.values, ps.pct_change(1).to_numpy(), equal_nan=True)
  assert np.isclose(v, ps.var())
  assert np.isclose(sd, ps.std())

  # Round-trip back to pandas (pandas 3+ imports LargeBinary via from_arrow as bytes; pandas 2.x decodes UTF-8)
  back = ppd.to_pandas(sorted_df)
  assert isinstance(back, pd.DataFrame)
  names_out = [v.decode("utf-8") if isinstance(v, bytes) else v for v in back["name"]]
  assert names_out == ["dave", "bob", "alice", "frank", "carol"]

  # ArrowDtype ints and pd.NA string columns on pandas 2.x / 3+ (no silent float64 cast or NAType crash)
  import warnings

  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    pa_int_s = ppd.from_pandas(pd.Series([1, pd.NA, 3], dtype="int64[pyarrow]"))
    str_na_s = ppd.from_pandas(pd.Series(["a", pd.NA, "b"], dtype="string"))
    str_pa_s = ppd.from_pandas(pd.Series(["x", pd.NA, "z"], dtype="string[pyarrow]"))
  assert not any(issubclass(w.category, FutureWarning) for w in caught)
  assert isinstance(pa_int_s.values, pa_pk.MaskedArray)
  assert pa_int_s.values.data.dtype == np.int64
  np.testing.assert_array_equal(pa_int_s.values.valid, [True, False, True])
  assert isinstance(str_na_s.values, pa_pk.MaskedArray) and isinstance(str_na_s.values.data, par.RaggedArray)
  assert isinstance(str_pa_s.values, pa_pk.MaskedArray) and isinstance(str_pa_s.values.data, par.RaggedArray)
  np.testing.assert_array_equal(str_na_s.values.valid, [True, False, True])
  np.testing.assert_array_equal(str_pa_s.values.valid, [True, False, True])

  # Cross-check v1.12 expanded pandas ops directly against real pandas
  rng = np.random.default_rng(19)
  arr = rng.normal(10.0, 3.0, size=64)
  ps_ewm = pd.Series(arr, name="x")

  @par.jit
  def ewm_exp_check(s):
    return (
      s.ewm(span=9).mean().values,
      s.ewm(span=9).var(bias=False).values,
      s.ewm(span=9).std(bias=False).values,
      s.expanding().mean().values,
      s.expanding().max().values,
    )

  em, ev, es, xm, xmx = ewm_exp_check(ps_ewm)
  np.testing.assert_allclose(em, ps_ewm.ewm(span=9, adjust=False).mean().to_numpy(), rtol=1e-10)
  np.testing.assert_allclose(ev, ps_ewm.ewm(span=9, adjust=False).var(bias=False).to_numpy(), equal_nan=True, rtol=1e-9)
  np.testing.assert_allclose(es, ps_ewm.ewm(span=9, adjust=False).std(bias=False).to_numpy(), equal_nan=True, rtol=1e-9)
  np.testing.assert_allclose(xm, ps_ewm.expanding().mean().to_numpy(), rtol=1e-11)
  np.testing.assert_allclose(xmx, ps_ewm.expanding().max().to_numpy(), rtol=1e-11)

  # merge_asof, cut, rank, and multi-key groupby vs. real pandas
  pl = pd.DataFrame({"ts": np.array([1, 5, 10, 15, 25], dtype=np.int64), "qty": np.array([1, 2, 3, 4, 5])})
  pr = pd.DataFrame({"ts": np.array([3, 10, 20], dtype=np.int64), "px": np.array([30.0, 100.0, 200.0])})

  @par.jit
  def asof_cut_rank_mk(l_df, r_df, ties_s, mk_df, bins):
    ab = ppd.merge_asof(l_df, r_df, on="ts", direction="backward")
    af = ppd.merge_asof(l_df, r_df, on="ts", direction="forward")
    an = ppd.merge_asof(l_df, r_df, on="ts", direction="nearest")
    rnk = ties_s.rank()
    ct = ppd.cut(ties_s, bins)
    mk = mk_df.groupby(["dept", "region"]).agg({"salary": ["sum", "mean", "count"]})
    return ab.table, af.table, an.table, rnk.values, ct.values, mk.table

  ties_pd = pd.Series([3.0, 1.0, 2.0, 2.0, 5.0, 2.0], name="t")
  mk_pd = pd.DataFrame(
    {
      "dept": np.array([2, 0, 2, 1, 0, 2], dtype=np.int64),
      "region": np.array([10, 20, 10, 10, 10, 20], dtype=np.int64),
      "salary": np.array([100.0, 40.0, 120.0, 60.0, 80.0, 140.0]),
    }
  )
  bins = np.array([0.0, 2.0, 4.0])
  ab_t, af_t, an_t, rnk_v, ct_v, mk_t = asof_cut_rank_mk(pl, pr, ties_pd, mk_pd, bins)
  for direction, tbl in (("backward", ab_t), ("forward", af_t), ("nearest", an_t)):
    ref = pd.merge_asof(pl, pr, on="ts", direction=direction)["px"].to_numpy()
    got = np.where(tbl.columns["px"].valid, tbl.columns["px"].data, np.nan)
    np.testing.assert_allclose(got, ref, equal_nan=True)
  np.testing.assert_allclose(rnk_v, ties_pd.rank().to_numpy())
  got_ct = np.where(ct_v.valid, ct_v.data.astype(np.float64), np.nan)
  np.testing.assert_allclose(got_ct, pd.cut(ties_pd, bins, labels=False).to_numpy(), equal_nan=True)
  ref_mk = mk_pd.groupby(["dept", "region"])["salary"].agg(["sum", "mean", "count"]).reset_index()
  np.testing.assert_array_equal(mk_t.columns["dept"], ref_mk["dept"].to_numpy())
  np.testing.assert_array_equal(mk_t.columns["region"], ref_mk["region"].to_numpy())
  np.testing.assert_allclose(mk_t.columns["salary_sum"], ref_mk["sum"].to_numpy())
  np.testing.assert_allclose(mk_t.columns["salary_mean"], ref_mk["mean"].to_numpy())
  np.testing.assert_array_equal(mk_t.columns["salary_count"], ref_mk["count"].to_numpy())


def test_pandas_wild_tutorials_live_parity():
  """Verify wild pandas tutorial idioms (pd.*, .dt, string groupby/merge, assign, apply) directly against real pandas."""
  pd = pytest.importorskip("pandas")

  rng = np.random.default_rng(7)
  n = 40
  df = pd.DataFrame(
    {
      "country": [["US", "FR", "IT", "ES"][i % 4] for i in range(n)],
      "dept": rng.integers(0, 3, size=n, dtype=np.int64),
      "price": rng.uniform(10.0, 200.0, size=n),
      "qty": rng.integers(1, 8, size=n, dtype=np.int64),
    }
  )
  df_nan = pd.DataFrame({"x": [1.0, np.nan, np.nan, 7.0, 9.0, np.nan, 13.0]})
  df_dt = pd.DataFrame(
    {
      "ts": pd.to_datetime(
        ["1969-12-31 23:59:59", "1970-01-01 00:00:00", "2000-02-29 12:34:56", "2024-07-04 18:45:10"]
      ),
      "v": [1.0, 2.0, 3.0, 4.0],
    }
  )
  rates = pd.DataFrame({"country": ["FR", "US", "ES"], "rate": [1.1, 1.0, 1.2]})

  @par.jit
  def wild_pipeline(d, r, d_nan, d_dt):
    d["rev"] = d.price * d.qty
    gb_c = d.groupby("country").price.agg([len, min, max])
    gb_mean = d.groupby("country", as_index=False)["price"].mean()
    m = pd.merge(d, r, on="country", how="inner")
    cat = pd.concat([r, r])
    piv = pd.pivot_table(d, values="price", index="country", columns="dept", aggfunc="sum")
    binned = pd.cut(d.price, bins=5)
    log_p = np.log(d.price)
    hi = np.where(d.price > 100.0, d.rev, 0.0)
    interp = d_nan.x.interpolate()
    corr_v = d.price.corr(d.qty)
    dt_out = (
      d_dt.ts.dt.year.values,
      d_dt.ts.dt.month.values,
      d_dt.ts.dt.day.values,
      d_dt.ts.dt.dayofweek.values,
      d_dt.ts.dt.dayofyear.values,
      d_dt.ts.dt.quarter.values,
      d_dt.ts.dt.hour.values,
      d_dt.ts.dt.minute.values,
      d_dt.ts.dt.second.values,
    )
    return gb_c.table, gb_mean.table, m.table, cat.table, piv, binned.values, log_p, hi, interp.values, corr_v, dt_out

  gb_c_t, gb_m_t, m_t, cat_t, piv, binned_v, log_p, hi, interp_v, corr_v, dt_out = wild_pipeline(
    df, rates, df_nan, df_dt
  )

  ref_gb = df.groupby("country")["price"].agg([len, "min", "max"]).reset_index()
  assert [bytes(s).decode() for s in gb_c_t.columns["country"]] == list(ref_gb["country"])
  np.testing.assert_array_equal(gb_c_t.columns["len"], ref_gb["len"].to_numpy())
  np.testing.assert_allclose(gb_c_t.columns["min"], ref_gb["min"].to_numpy())
  np.testing.assert_allclose(gb_c_t.columns["max"], ref_gb["max"].to_numpy())

  ref_m = df.groupby("country", as_index=False)["price"].mean()
  np.testing.assert_allclose(gb_m_t.columns["price"], ref_m["price"].to_numpy())
  assert len(m_t) == len(pd.merge(df, rates, on="country", how="inner"))
  assert len(cat_t) == 6

  ref_piv = pd.pivot_table(df, values="price", index="country", columns="dept", aggfunc="sum", fill_value=0.0)
  np.testing.assert_allclose(piv.values, ref_piv.to_numpy())
  np.testing.assert_array_equal(binned_v.data, pd.cut(df["price"], bins=5, labels=False).to_numpy())
  np.testing.assert_allclose(log_p, np.log(df["price"].to_numpy()))
  np.testing.assert_allclose(hi, np.where(df["price"] > 100.0, df["price"] * df["qty"], 0.0))
  np.testing.assert_allclose(interp_v, df_nan["x"].interpolate().to_numpy())
  assert np.isclose(corr_v, df["price"].corr(df["qty"]))

  yr, mo, dy, dow, doy, qtr, hr, mn, sc = dt_out
  np.testing.assert_array_equal(yr, df_dt["ts"].dt.year.to_numpy())
  np.testing.assert_array_equal(mo, df_dt["ts"].dt.month.to_numpy())
  np.testing.assert_array_equal(dy, df_dt["ts"].dt.day.to_numpy())
  np.testing.assert_array_equal(dow, df_dt["ts"].dt.dayofweek.to_numpy())
  np.testing.assert_array_equal(doy, df_dt["ts"].dt.dayofyear.to_numpy())
  np.testing.assert_array_equal(qtr, df_dt["ts"].dt.quarter.to_numpy())
  np.testing.assert_array_equal(hr, df_dt["ts"].dt.hour.to_numpy())
  np.testing.assert_array_equal(mn, df_dt["ts"].dt.minute.to_numpy())
  np.testing.assert_array_equal(sc, df_dt["ts"].dt.second.to_numpy())

  # Missing attribute on DataFrame gives clean TypeInferenceError
  @par.jit
  def bad_df_attr(d):
    return d.no_such_column

  with pytest.raises(par.TypeInferenceError, match="DataFrame has no column or attribute"):
    bad_df_attr(df)


def test_real_pandas_issues_135_to_140():
  """Exact end-to-end parity against live pandas + pyarrow for issues #135-#140."""
  pd = pytest.importorskip("pandas")

  @par.jit
  def repro_all(d_apply, d_var, d_len, s_rep, s_rep_nullable, s_dt, s_cut):
    r135 = d_apply.apply(lambda row: row["n"] + 1, axis=1).values
    r136 = d_var.groupby("k").v.var().values
    r137_len = d_len.groupby("k").v.agg(len).values
    r137_cnt = d_len.groupby("k").v.agg("count").values
    r138 = s_rep.replace(np.nan, 7.0).values
    r138_m = s_rep_nullable.replace(np.nan, 7.0).values
    r139_ns = s_dt.dt.nanosecond.values
    r139_us = s_dt.dt.microsecond.values
    r140 = pd.cut(s_cut, 3).values
    return r135, r136, r137_len, r137_cnt, r138, r138_m, r139_ns, r139_us, r140

  d_apply = pd.DataFrame({"n": pd.array([10, None, 30], dtype="Int64")})
  d_var = pd.DataFrame({"k": [0, 0, 0], "v": [1e9, 1e9 + 1.0, 1e9 + 2.0]})
  d_len = pd.DataFrame({"k": [1, 1, 2], "v": [4.0, np.nan, np.nan]})
  s_rep = pd.Series([1.0, np.nan])
  s_rep_nullable = pd.Series(pd.array([1.0, pd.NA], dtype="Float64"))
  s_dt = pd.Series(pd.to_datetime(["1970-01-01T00:00:00.123456789", "1969-12-31T23:59:59.999999999"]))
  s_cut = pd.Series([10.0, 10.0])

  r135, r136, r137_len, r137_cnt, r138, r138_m, r139_ns, r139_us, r140 = repro_all(
    d_apply, d_var, d_len, s_rep, s_rep_nullable, s_dt, s_cut
  )

  # #135
  np.testing.assert_array_equal(r135.valid, [True, False, True])
  np.testing.assert_array_equal(r135.data[[0, 2]], [11, 31])
  # #136
  np.testing.assert_allclose(r136, d_var.groupby("k").v.var().to_numpy(), rtol=1e-12, atol=1e-12)
  # #137
  np.testing.assert_array_equal(r137_len, d_len.groupby("k").v.agg(len).to_numpy())
  np.testing.assert_array_equal(r137_cnt, d_len.groupby("k").v.agg("count").to_numpy())
  # #138 (covers both unmasked NaN and Arrow/nullable validity bitmap)
  from parakeet.arrow import MaskedArray

  if isinstance(r138, MaskedArray):
    np.testing.assert_array_equal(r138.valid, [True, True])
    np.testing.assert_allclose(r138.data, s_rep.replace(np.nan, 7.0).to_numpy())
  else:
    np.testing.assert_allclose(r138, s_rep.replace(np.nan, 7.0).to_numpy())
  np.testing.assert_array_equal(r138_m.valid, [True, True])
  np.testing.assert_allclose(r138_m.data, [1.0, 7.0])
  # #139
  np.testing.assert_array_equal(r139_ns, s_dt.dt.nanosecond.to_numpy())
  np.testing.assert_array_equal(r139_us, s_dt.dt.microsecond.to_numpy())
  # #140
  np.testing.assert_array_equal(r140.data, pd.cut(s_cut, 3, labels=False).to_numpy())


def test_explicit_wrapper_contracts():
  import parakeet.numpy as pnp

  for module in (pnp, psp, pa_pk, ppd):
    assert module.api_info()["target_api"]
    assert module.SUPPORTED_OPERATIONS and module.UNSUPPORTED_OPERATIONS
    assert set(module.supported()) == set(module.SUPPORTED_OPERATIONS)


def test_public_nullable_extension_boundary():
  class Nullable:
    dtype = type("NullableInt", (), {"numpy_dtype": np.dtype("int16")})()

    def __init__(self, data, valid):
      self.data = data
      self.valid = valid

    def isna(self):
      return ~self.valid

    def to_numpy(self, *, dtype, copy=False, na_value=None):
      if na_value is None:
        return np.asarray(self.data, dtype=dtype)
      return np.where(self.valid, self.data, na_value).astype(dtype)

  class Column:
    def __init__(self, ext):
      self.array = ext

  data = np.array([4, 8, 16], dtype="int16")
  valid = np.array([True, False, True])
  imported = ppd._import_pandas_column(Column(Nullable(data, valid)))
  np.testing.assert_equal(imported.valid, valid)
  np.testing.assert_equal(imported.data[valid], data[valid])
  assert imported.data.dtype == data.dtype
  dense = ppd._import_pandas_column(Column(Nullable(data, np.ones(3, dtype=bool))))
  assert np.shares_memory(dense, data)


def test_new_python_method_and_wrapper_composition():
  from dataclasses import dataclass

  @dataclass
  class Sample:
    samples: np.ndarray

    def centered(self):
      return self.samples - self.samples.mean()

    def energy(self):
      return np.sum(self.centered() ** 2)

  @par.jit
  def apply_method(sample):
    return sample.energy()

  def energy(frame):
    values = frame["samples"].values
    return np.sum((values - values.mean()) ** 2)

  @par.jit
  def apply_pipe(frame):
    return frame.pipe(energy)

  x = np.array([1.0, 3.0, 8.0])
  np.testing.assert_allclose(apply_method(Sample(x)), Sample(x).energy())
  pd = pytest.importorskip("pandas")
  df = pd.DataFrame({"samples": x})
  np.testing.assert_allclose(apply_pipe(df), df.pipe(energy))
