"""Fast correctness tests for all idiomatic benchmark flavors in scientific_suite and pandas_suite."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
import parakeet.arrow as pa_pk
import parakeet.pandas as ppd
from benchmarks.pandas_suite import (
  clean_rank_pandas,
  cut_groupby_pandas,
  ewm_expanding_pandas,
  gc_content_alphabet,
  gc_content_loop,
  gc_content_set,
  groupby_agg_numpy,
  groupby_agg_pandas,
  groupby_agg_pandas_dynamic,
  groupby_series_agg_pandas,
  join_sort_topk_pandas,
  merge_asof_pandas,
  multikey_groupby_pandas,
  portfolio_eval_python,
  portfolio_eval_record,
  string_ops_pandas,
  timeseries_features_pandas,
)
from benchmarks.scientific_suite import (
  black_scholes_comp,
  black_scholes_loop,
  black_scholes_numpy,
  black_scholes_par,
  ema_scan,
  ema_scipy,
  jacobi_comp,
  jacobi_loop,
  jacobi_numpy,
  jacobi_par,
  kmeans_step_comp,
  kmeans_step_loop,
  kmeans_step_numpy,
  mandelbrot_comp,
  mandelbrot_loop,
  mandelbrot_par,
  nbody_comp,
  nbody_loop,
  nbody_numpy,
  nbody_par,
)


def test_scientific_suite_all_idiomatic_flavors_match():
  rng = np.random.default_rng(0)

  # 1. Black-Scholes (4 flavors: numpy, comp, par, loop) vs. independent NumPy reference
  p = rng.uniform(50.0, 150.0, size=64)
  k = rng.uniform(50.0, 150.0, size=64)
  t = rng.uniform(0.1, 3.0, size=64)
  v = rng.uniform(0.1, 0.5, size=64)
  from benchmarks.scientific_suite import _cnd

  vst = v * np.sqrt(t)
  d1 = (np.log(p / k) + (0.05 + 0.5 * v * v) * t) / vst
  ref = p * _cnd(d1) - k * np.exp(-0.05 * t) * _cnd(d1 - vst)
  for fn in (black_scholes_numpy, black_scholes_comp, black_scholes_par, black_scholes_loop):
    np.testing.assert_allclose(fn(p, k, t, 0.05, v), ref, rtol=1e-10, atol=1e-12)

  # 2. Mandelbrot (3 flavors: par, comp, loop) vs. independent NumPy reference
  xs = np.linspace(-2.0, 1.0, 16)
  ys = np.linspace(-1.2, 1.2, 16)
  c = xs[None, :] + 1j * ys[:, None]
  z = np.zeros_like(c)
  ref_m = np.zeros(c.shape, dtype=np.int64)
  for _ in range(30):
    active = (z.real * z.real + z.imag * z.imag) <= 4.0
    ref_m += active
    z = np.where(active, z * z + c, z)
  for fn in (mandelbrot_par, mandelbrot_comp, mandelbrot_loop):
    np.testing.assert_array_equal(fn(xs, ys, 30), ref_m)

  # 3. Direct N-body (4 flavors: numpy, par, comp, loop) vs. independent NumPy reference
  pos = rng.standard_normal((32, 3)).astype(np.float32)
  mass = rng.uniform(0.5, 2.0, size=32).astype(np.float32)
  eps2 = np.float32(1e-2)
  d = pos[None, :, :] - pos[:, None, :]
  r2 = np.sum(d * d, axis=2) + eps2
  ref_n = np.sum(d * (mass[None, :] / (r2 * np.sqrt(r2)))[:, :, None], axis=1)
  for fn in (nbody_numpy, nbody_par, nbody_comp, nbody_loop):
    np.testing.assert_allclose(fn(pos, mass, eps2), ref_n, rtol=1e-4, atol=1e-4)

  # 4. 2D Jacobi stencil (4 flavors: numpy, par, comp, loop) vs. independent NumPy reference
  grid = rng.standard_normal((16, 16)).astype(np.float32)
  u, nxt = grid.copy(), grid.copy()
  for _ in range(4):
    nxt[1:-1, 1:-1] = np.float32(0.25) * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])
    u, nxt = nxt, u
  ref_j = u
  for fn in (jacobi_numpy, jacobi_par, jacobi_comp, jacobi_loop):
    np.testing.assert_allclose(fn(grid, 4), ref_j, rtol=1e-5, atol=1e-5)

  # 5. EMA scan (loop vs. parakeet.scipy.signal.lfilter) vs. pure-Python reference
  x = rng.standard_normal(128).astype(np.float32)
  alpha = np.float32(0.1)
  ref_ema = np.empty_like(x)
  s = np.float32(0.0)
  for i in range(len(x)):
    s = (np.float32(1.0) - alpha) * s + alpha * x[i]
    ref_ema[i] = s
  np.testing.assert_allclose(ema_scan(x, alpha), ref_ema, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(ema_scipy(x, alpha), ref_ema, rtol=1e-4, atol=1e-4)

  # 6. K-means Lloyd step (3 flavors: numpy, comp, loop) vs. independent NumPy reference
  pts = rng.standard_normal((128, 8)).astype(np.float32)
  cents = rng.standard_normal((6, 8)).astype(np.float32)
  d2 = np.sum((pts[:, None, :] - cents[None, :, :]) ** 2, axis=2)
  lbl = np.argmin(d2, axis=1)
  cnt = np.bincount(lbl, minlength=6).astype(np.float32)
  sums = np.zeros_like(cents)
  np.add.at(sums, lbl, pts)
  ref_k = sums / np.maximum(cnt[:, None], np.float32(1.0))
  for fn in (kmeans_step_numpy, kmeans_step_comp, kmeans_step_loop):
    np.testing.assert_allclose(fn(pts, cents), ref_k, rtol=1e-4, atol=1e-4)


def test_pandas_suite_all_kernels_correct():
  rng = np.random.default_rng(7)

  # 1. GroupBy 4-agg (dense and dynamic keys) vs. independent NumPy reference
  dept = rng.integers(0, 64, size=500, dtype=np.int64)
  sal = rng.uniform(10.0, 100.0, size=500)
  act = rng.random(500) > 0.2
  df = ppd.DataFrame.from_dict({"dept": dept, "salary": sal, "active": act})
  got_df = groupby_agg_pandas(df)
  got_dyn = groupby_agg_pandas_dynamic(df)
  s1, avg, sd, cnt = groupby_agg_numpy(dept, sal, act)
  np.testing.assert_allclose(got_df["total"].values, s1)
  np.testing.assert_allclose(got_df["avg"].values, avg, equal_nan=True)
  np.testing.assert_allclose(got_df["sd"].values, sd, equal_nan=True)
  np.testing.assert_array_equal(got_df["n"].values, cnt)
  present = got_dyn["dept"].values
  np.testing.assert_allclose(got_dyn["total"].values, s1[present])
  np.testing.assert_allclose(got_dyn["avg"].values, avg[present], equal_nan=True)
  np.testing.assert_allclose(got_dyn["sd"].values, sd[present], equal_nan=True)
  np.testing.assert_array_equal(got_dyn["n"].values, cnt[present])

  # 2. Left Join + Sort + Top-K with string RaggedArray vs. independent NumPy reference
  ord_dept = rng.integers(0, 16, size=100, dtype=np.int64)
  ord_sal = rng.uniform(10.0, 200.0, size=100)
  dim_bonus = rng.uniform(1.0, 50.0, size=16)
  ord_df = ppd.DataFrame.from_dict({"dept": ord_dept, "salary": ord_sal})
  dim_df = ppd.DataFrame.from_dict(
    {
      "dept": np.arange(16, dtype=np.int64),
      "bonus": dim_bonus,
      "label": par.RaggedArray.from_sequences([np.frombuffer(f"d{i:02d}".encode(), np.uint8) for i in range(16)]),
    }
  )
  top = join_sort_topk_pandas(ord_df, dim_df)
  ref_totals = ord_sal + dim_bonus[ord_dept]
  ref_idx = np.argsort(-ref_totals, kind="mergesort")[:50]
  np.testing.assert_allclose(top["total"].values, ref_totals[ref_idx], rtol=1e-12)
  np.testing.assert_array_equal(top["dept"].values, ord_dept[ref_idx])
  assert np.all(top["bonus"].values.valid)
  np.testing.assert_allclose(top["bonus"].values.data, dim_bonus[ord_dept[ref_idx]], rtol=1e-12)
  assert np.all(top["label"].values.valid)
  rag = top["label"].values.data
  decoded = [bytes(rag[i]).decode("utf-8") for i in range(len(rag))]
  assert decoded == [f"d{int(d):02d}" for d in ord_dept[ref_idx]]

  # 3. Time-series pipeline vs. independent NumPy reference (with explicit isin hits)
  arr = 100.0 + np.cumsum(rng.standard_normal(64))
  arr[0], arr[10], arr[20] = 100.0, 105.0, 110.0
  px = ppd.Series(arr, name="px")
  rm, ema, ret, flag = timeseries_features_pandas(px)
  ref_rm = np.array([np.nan if i < 19 else np.mean(arr[i - 19 : i + 1]) for i in range(64)])
  ref_ema = np.empty(64)
  ref_ema[0] = arr[0]
  for i in range(1, 64):
    ref_ema[i] = 0.9 * ref_ema[i - 1] + 0.1 * arr[i]
  ref_ret = np.empty(64)
  ref_ret[0] = np.nan
  ref_ret[1:] = (arr[1:] - arr[:-1]) / arr[:-1]
  ref_flag = np.isin(arr, [100.0, 105.0, 110.0])
  assert int(np.sum(ref_flag)) >= 3
  np.testing.assert_allclose(rm.values, ref_rm, equal_nan=True, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(ema.values, ref_ema, rtol=1e-7, atol=1e-12)
  np.testing.assert_allclose(ret.values, ref_ret, equal_nan=True, rtol=1e-12, atol=1e-12)
  np.testing.assert_array_equal(flag.values, ref_flag)

  # 4. GC-content (set comprehension, Alphabet LUT, loop)
  seq = np.frombuffer(b"ACGTGCGTAAACCCGGGTTT", dtype=np.uint8)
  ref_gc = float(np.mean((seq == ord("G")) | (seq == ord("C"))))
  for fn in (gc_content_set, gc_content_alphabet, gc_content_loop):
    assert np.isclose(fn(seq), ref_gc)

  # 5. SeriesGroupBy, Multi-Key GroupBy, merge_asof, ewm_expanding, string_ops, clean_rank, cut_groupby, Portfolio
  sg = groupby_series_agg_pandas(df)
  np.testing.assert_allclose(sg["sum"].values, s1, rtol=1e-10)
  np.testing.assert_allclose(sg["mean"].values, avg, equal_nan=True, rtol=1e-10)
  np.testing.assert_array_equal(sg["count"].values, cnt)

  mk_df = ppd.DataFrame(
    {
      "dept": rng.integers(0, 4, size=60, dtype=np.int64),
      "region": rng.integers(0, 3, size=60, dtype=np.int64),
      "salary": rng.uniform(10.0, 100.0, size=60),
    }
  )
  mk_out = multikey_groupby_pandas(mk_df)
  assert len(mk_out) <= 12 and np.isclose(np.sum(mk_out["salary_sum"].values), np.sum(mk_df["salary"].values))

  tr = ppd.DataFrame({"ts": np.array([2, 6, 12], dtype=np.int64), "trade_px": np.array([10.5, 20.5, 30.5])})
  qt = ppd.DataFrame({"ts": np.array([5, 10], dtype=np.int64), "quote_px": np.array([20.0, 30.0])})
  asof_out = merge_asof_pandas(tr, qt)
  np.testing.assert_array_equal(asof_out["slippage"].values.valid, [False, True, True])
  np.testing.assert_allclose(asof_out["slippage"].values.data[1:], [0.5, 0.5])

  em, es, xm, xmx = ewm_expanding_pandas(px)
  assert np.isnan(es.values[0]) and np.all(es.values[1:] >= 0.0)
  np.testing.assert_allclose(xm.values, np.cumsum(arr) / np.arange(1, len(arr) + 1))
  np.testing.assert_allclose(xmx.values, np.maximum.accumulate(arr))

  s_rag = ppd.Series(
    par.RaggedArray.from_sequences([np.frombuffer(x.encode(), dtype=np.uint8) for x in ("dept_04", "ops_01")]),
    "code",
  )
  sl, ssw, sct, sup = string_ops_pandas(s_rag)
  np.testing.assert_array_equal(sl.values, [7, 6])
  np.testing.assert_array_equal(ssw.values, [True, False])
  np.testing.assert_array_equal(sct.values, [True, False])
  assert [bytes(sup.values[i]).decode() for i in range(2)] == ["DEPT_04", "OPS_01"]

  cln_s = ppd.Series(
    pa_pk.MaskedArray(np.array([9.0, 0.5, 0.0, -5.0]), np.array([False, True, False, True], dtype=np.bool_)),
    "sig",
  )
  cl_c, cl_b, cl_r = clean_rank_pandas(cln_s)
  np.testing.assert_allclose(cl_c.values, [0.0, 0.5, 0.5, -3.0])
  np.testing.assert_array_equal(cl_b.values, [True, True, True, False])
  np.testing.assert_allclose(cl_r.values, [2.0, 3.5, 3.5, 1.0])

  cut_df = ppd.DataFrame({"score": np.array([5.0, 15.0, 25.0, 95.0]), "salary": np.array([10.0, 20.0, 30.0, 40.0])})
  cut_out = cut_groupby_pandas(cut_df, np.linspace(0.0, 100.0, 11))
  np.testing.assert_array_equal(cut_out["n"].values, [1, 1, 1, 0, 0, 0, 0, 0, 0, 1])

  sh = rng.uniform(-100.0, 100.0, size=64)
  ep = rng.uniform(10.0, 200.0, size=64)
  lp = ep * rng.uniform(0.9, 1.1, size=64)
  np.testing.assert_allclose(
    portfolio_eval_record(sh, ep, lp, 0.001, 1.1), portfolio_eval_python(sh, ep, lp, 0.001, 1.1)
  )


def test_pandas_suite_direct_real_pandas_objects():
  pd = pytest.importorskip("pandas")
  rng = np.random.default_rng(11)

  # 1. GroupBy 4-agg on real pandas.DataFrame (both dense and dynamic keys)
  dept = rng.integers(0, 64, size=300, dtype=np.int64)
  sal = rng.uniform(10.0, 100.0, size=300)
  act = rng.random(300) > 0.2
  pdf = pd.DataFrame({"dept": dept, "salary": sal, "active": act})
  got_gb = groupby_agg_pandas(pdf)
  got_dyn = groupby_agg_pandas_dynamic(pdf)
  ref_gb = pdf[pdf["active"]].groupby("dept")["salary"].agg(["sum", "mean", "std", "count"])
  present = ref_gb.index.to_numpy()
  np.testing.assert_allclose(got_gb["total"].values[present], ref_gb["sum"].to_numpy(), rtol=1e-9)
  np.testing.assert_allclose(got_gb["avg"].values[present], ref_gb["mean"].to_numpy(), rtol=1e-9)
  np.testing.assert_allclose(got_gb["sd"].values[present], ref_gb["std"].to_numpy(), equal_nan=True, rtol=1e-7)
  np.testing.assert_array_equal(got_gb["n"].values[present], ref_gb["count"].to_numpy())
  np.testing.assert_array_equal(got_dyn["dept"].values, present)
  np.testing.assert_allclose(got_dyn["total"].values, ref_gb["sum"].to_numpy(), rtol=1e-9)
  np.testing.assert_allclose(got_dyn["avg"].values, ref_gb["mean"].to_numpy(), rtol=1e-9)
  np.testing.assert_allclose(got_dyn["sd"].values, ref_gb["std"].to_numpy(), equal_nan=True, rtol=1e-7)
  np.testing.assert_array_equal(got_dyn["n"].values, ref_gb["count"].to_numpy())

  # 2. Left join + top-K with string column on real pandas.DataFrame
  pdf_ord = pd.DataFrame(
    {"dept": rng.integers(0, 16, size=100, dtype=np.int64), "salary": rng.uniform(10.0, 200.0, size=100)}
  )
  pdf_dim = pd.DataFrame(
    {
      "dept": np.arange(16, dtype=np.int64),
      "bonus": rng.uniform(1.0, 50.0, size=16),
      "label": [f"dept_{i:02d}" for i in range(16)],
    }
  )
  top = join_sort_topk_pandas(pdf_ord, pdf_dim)
  m = pdf_ord.merge(pdf_dim, on="dept", how="left")
  m["total"] = m["salary"] + m["bonus"].fillna(0.0)
  ref_top = m.nlargest(50, "total")
  np.testing.assert_allclose(top["total"].values, ref_top["total"].to_numpy(), rtol=1e-9)
  np.testing.assert_array_equal(top["dept"].values, ref_top["dept"].to_numpy())
  assert np.all(top["bonus"].values.valid)
  np.testing.assert_allclose(top["bonus"].values.data, ref_top["bonus"].to_numpy(), rtol=1e-9)
  assert np.all(top["label"].values.valid)
  rag = top["label"].values.data
  assert [bytes(rag[i]).decode("utf-8") for i in range(len(rag))] == ref_top["label"].tolist()

  # 3. Time-series pipeline on real pandas.Series (with explicit isin hits)
  arr = 100.0 + np.cumsum(rng.standard_normal(64))
  arr[0], arr[10], arr[20] = 100.0, 105.0, 110.0
  ps = pd.Series(arr, name="px")
  rm, ema, ret, flag = timeseries_features_pandas(ps)
  assert int(np.sum(flag.values)) >= 3
  np.testing.assert_allclose(rm.values, ps.rolling(20).mean().to_numpy(), equal_nan=True, rtol=1e-9, atol=1e-12)
  np.testing.assert_allclose(ema.values, ps.ewm(alpha=0.1, adjust=False).mean().to_numpy(), rtol=1e-7, atol=1e-12)
  np.testing.assert_allclose(ret.values, ps.pct_change(1).to_numpy(), equal_nan=True, rtol=1e-9, atol=1e-12)
  np.testing.assert_array_equal(flag.values, ps.isin([100.0, 105.0, 110.0]).to_numpy())


def test_scientific_suite_tiny_runner_and_comparator_parity():
  from benchmarks import scientific_suite

  report = scientific_suite.run_all(threads=2, repeats=1, scale="tiny")
  assert report["scale"] == "tiny"
  assert set(report["workloads"]) == {
    "black_scholes_2m",
    "mandelbrot_1024",
    "nbody_4096",
    "jacobi_2d_1024",
    "ema_scan_10m",
    "kmeans_200k",
  }
  for wkey, w in report["workloads"].items():
    for arm_name, arm in w["arms"].items():
      assert "error" not in arm, f"{wkey} / {arm_name} failed: {arm.get('error')}"
      assert arm.get("samples_ms"), f"{wkey} / {arm_name} missing samples"
    assert any(a.startswith("Parakeet") for a in w["arms"]), f"{wkey} missing Parakeet arm"


def test_pandas_suite_tiny_runner_zero_errors():
  from benchmarks import pandas_suite

  report = pandas_suite.run_all(threads=2, repeats=1, device="cpu", scale="tiny")
  assert len(report["workloads"]) >= 11
  for wkey, w in report["workloads"].items():
    for arm_name, arm in w["arms"].items():
      assert "error" not in arm, f"{wkey} / {arm_name} failed: {arm.get('error')}"
      assert arm.get("samples_ms"), f"{wkey} / {arm_name} missing samples"
