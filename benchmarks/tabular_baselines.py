"""Cross-framework tabular and array-idiom baselines for ``benchmarks/pandas_suite.py``.

Adds Polars, DuckDB, PyArrow compute, Numba, PyTorch (eager & ``torch.compile``),
JAX (``jit``), and GPU cuDF comparators alongside eager pandas while checking
every comparator numerically against the same reference outputs.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from benchmarks.harness import parakeet_only_mode, time_callable


def _try_arm(arms: dict[str, dict], name: str, fn, *, repeats: int, sync=None, check=None):
  if parakeet_only_mode():
    return
  try:
    arms[name] = time_callable(fn, repeats=repeats, sync=sync, check=check)
  except Exception as exc:  # noqa: BLE001
    arms[name] = {"error": f"{type(exc).__name__}: {exc}"}


def _import_optional(mod: str):
  try:
    return __import__(mod)
  except ImportError:
    return None


def _setup_polars(threads: int):
  os.environ.setdefault("POLARS_MAX_THREADS", str(threads))
  return _import_optional("polars")


def _setup_duckdb(threads: int):
  duckdb = _import_optional("duckdb")
  if duckdb is None:
    return None
  con = duckdb.connect(":memory:")
  con.execute(f"PRAGMA threads={int(threads)}")
  return con


def _setup_torch(device: str, threads: int):
  torch = _import_optional("torch")
  if torch is None:
    return None, None
  if device == "cuda":
    if not torch.cuda.is_available():
      return None, None
    return torch, torch.cuda.synchronize
  torch.set_num_threads(threads)
  return torch, None


def _setup_jax(device: str):
  try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    plat = "gpu" if device == "cuda" else "cpu"
    devs = [d for d in jax.devices() if d.platform == plat]
    if not devs:
      return None, None, None
    return jax, jnp, devs[0]
  except Exception:  # noqa: BLE001
    return None, None, None


def _setup_cudf(device: str):
  if device != "cuda":
    return None, None
  cudf = _import_optional("cudf")
  if cudf is None:
    return None, None
  import cupy as cp

  return cudf, cp.cuda.Stream.null.synchronize


def add_groupby_baselines(
  arms: dict[str, dict],
  dept: np.ndarray,
  salary: np.ndarray,
  active: np.ndarray,
  ref_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
  *,
  device: str,
  threads: int,
  repeats: int,
) -> None:
  ref_sum, ref_avg, ref_sd, ref_cnt = ref_tuple

  def _chk_cols(s_arr, m_arr, sd_arr, c_arr):
    np.testing.assert_allclose(s_arr, ref_sum, rtol=1e-9)
    np.testing.assert_allclose(m_arr, ref_avg, rtol=1e-9)
    np.testing.assert_allclose(sd_arr, ref_sd, rtol=1e-7, equal_nan=True)
    np.testing.assert_array_equal(c_arr, ref_cnt)

  if device == "cpu":
    pl = _setup_polars(threads)
    if pl is not None:
      pl_df = pl.DataFrame({"dept": dept, "salary": salary, "active": active})

      def _pl_gb():
        return (
          pl_df.filter(pl.col("active"))
          .group_by("dept")
          .agg(
            pl.col("salary").sum().alias("sum"),
            pl.col("salary").mean().alias("mean"),
            pl.col("salary").std(ddof=1).alias("std"),
            pl.col("salary").count().alias("count"),
          )
          .sort("dept")
        )

      _try_arm(
        arms,
        "Polars",
        _pl_gb,
        repeats=repeats,
        check=lambda df: _chk_cols(
          df["sum"].to_numpy(), df["mean"].to_numpy(), df["std"].to_numpy(), df["count"].to_numpy()
        ),
      )

    con = _setup_duckdb(threads)
    if con is not None:
      import pyarrow as pa

      tbl = pa.table({"dept": dept, "salary": salary, "active": active})
      con.register("gb_tbl", tbl)

      def _duck_gb():
        return con.execute(
          "SELECT dept, SUM(salary) AS s, AVG(salary) AS m, STDDEV_SAMP(salary) AS sd, COUNT(salary) AS n "
          "FROM gb_tbl WHERE active GROUP BY dept ORDER BY dept"
        ).fetchnumpy()

      _try_arm(
        arms,
        "DuckDB",
        _duck_gb,
        repeats=repeats,
        check=lambda res: _chk_cols(res["s"], res["m"], res["sd"], res["n"]),
      )
      con.close()

    numba = _import_optional("numba")
    if numba is not None:
      numba.set_num_threads(threads)

      @numba.njit(parallel=True)
      def _nb_gb(d_arr, s_arr, act_arr, nchunks):
        n = len(d_arr)
        ls1 = np.zeros((nchunks, 64), dtype=np.float64)
        ls2 = np.zeros((nchunks, 64), dtype=np.float64)
        lcnt = np.zeros((nchunks, 64), dtype=np.int64)
        chunk = (n + nchunks - 1) // nchunks
        for c in numba.prange(nchunks):
          lo = c * chunk
          hi = min(n, lo + chunk)
          for i in range(lo, hi):
            if act_arr[i]:
              g = d_arr[i]
              v = s_arr[i]
              ls1[c, g] += v
              ls2[c, g] += v * v
              lcnt[c, g] += 1
        s1 = np.zeros(64, dtype=np.float64)
        s2 = np.zeros(64, dtype=np.float64)
        cnt = np.zeros(64, dtype=np.int64)
        for g in range(64):
          for c in range(nchunks):
            s1[g] += ls1[c, g]
            s2[g] += ls2[c, g]
            cnt[g] += lcnt[c, g]
        avg = np.empty(64, dtype=np.float64)
        sd = np.empty(64, dtype=np.float64)
        for g in range(64):
          cf = float(cnt[g])
          avg[g] = s1[g] / cf if cnt[g] > 0 else np.nan
          if cnt[g] > 1:
            var = (s2[g] - s1[g] * avg[g]) / (cf - 1.0)
            sd[g] = np.sqrt(var if var > 0.0 else 0.0)
          else:
            sd[g] = np.nan
        return s1, avg, sd, cnt

      _try_arm(
        arms,
        "Numba (parallel)",
        lambda: _nb_gb(dept, salary, active, max(2, min(threads, 32))),
        repeats=repeats,
        check=lambda out: _chk_cols(*out),
      )
  else:
    cudf, sync = _setup_cudf(device)
    if cudf is not None:
      gdf = cudf.DataFrame({"dept": dept, "salary": salary, "active": active})

      def _cudf_gb():
        return gdf[gdf["active"]].groupby("dept")["salary"].agg(["sum", "mean", "std", "count"]).sort_index()

      _try_arm(
        arms,
        "cuDF (GPU)",
        _cudf_gb,
        repeats=repeats,
        sync=sync,
        check=lambda df: _chk_cols(
          df["sum"].to_numpy(), df["mean"].to_numpy(), df["std"].to_numpy(), df["count"].to_numpy()
        ),
      )


def add_multikey_groupby_baselines(
  arms: dict[str, dict],
  dept: np.ndarray,
  region: np.ndarray,
  salary: np.ndarray,
  ref_df: Any,
  *,
  device: str,
  threads: int,
  repeats: int,
) -> None:
  def _chk(d_a, r_a, s_a, m_a, c_a):
    np.testing.assert_array_equal(d_a, ref_df["dept"].values)
    np.testing.assert_array_equal(r_a, ref_df["region"].values)
    np.testing.assert_allclose(s_a, ref_df["salary_sum"].values, rtol=1e-9)
    np.testing.assert_allclose(m_a, ref_df["salary_mean"].values, rtol=1e-9)
    np.testing.assert_array_equal(c_a, ref_df["salary_count"].values)

  if device == "cpu":
    pl = _setup_polars(threads)
    if pl is not None:
      pl_df = pl.DataFrame({"dept": dept, "region": region, "salary": salary})

      def _pl_mk():
        return (
          pl_df.group_by(["dept", "region"])
          .agg(
            pl.col("salary").sum().alias("sum"),
            pl.col("salary").mean().alias("mean"),
            pl.col("salary").count().alias("count"),
          )
          .sort(["dept", "region"])
        )

      _try_arm(
        arms,
        "Polars",
        _pl_mk,
        repeats=repeats,
        check=lambda df: _chk(
          df["dept"].to_numpy(),
          df["region"].to_numpy(),
          df["sum"].to_numpy(),
          df["mean"].to_numpy(),
          df["count"].to_numpy(),
        ),
      )

    con = _setup_duckdb(threads)
    if con is not None:
      import pyarrow as pa

      con.register("mk_tbl", pa.table({"dept": dept, "region": region, "salary": salary}))

      def _duck_mk():
        return con.execute(
          "SELECT dept, region, SUM(salary) AS s, AVG(salary) AS m, COUNT(salary) AS n "
          "FROM mk_tbl GROUP BY dept, region ORDER BY dept, region"
        ).fetchnumpy()

      _try_arm(
        arms,
        "DuckDB",
        _duck_mk,
        repeats=repeats,
        check=lambda res: _chk(res["dept"], res["region"], res["s"], res["m"], res["n"]),
      )
      con.close()
  else:
    cudf, sync = _setup_cudf(device)
    if cudf is not None:
      gdf = cudf.DataFrame({"dept": dept, "region": region, "salary": salary})

      def _cudf_mk():
        return (
          gdf.groupby(["dept", "region"])["salary"]
          .agg(["sum", "mean", "count"])
          .reset_index()
          .sort_values(["dept", "region"])
        )

      _try_arm(
        arms,
        "cuDF (GPU)",
        _cudf_mk,
        repeats=repeats,
        sync=sync,
        check=lambda df: _chk(
          df["dept"].to_numpy(),
          df["region"].to_numpy(),
          df["sum"].to_numpy(),
          df["mean"].to_numpy(),
          df["count"].to_numpy(),
        ),
      )


def add_join_topk_baselines(
  arms: dict[str, dict],
  ord_dept: np.ndarray,
  ord_sal: np.ndarray,
  dim_dept: np.ndarray,
  dim_bonus: np.ndarray,
  dim_labels_py: list[str],
  ref_df: Any,
  decode_labels_fn,
  *,
  device: str,
  threads: int,
  repeats: int,
) -> None:
  ref_tot = ref_df["total"].values
  ref_dept = ref_df["dept"].values
  ref_bonus = ref_df["bonus"].values.data
  ref_lbl = decode_labels_fn(ref_df["label"])

  def _chk(tot_a, dep_a, bon_a, lbl_list):
    np.testing.assert_allclose(tot_a, ref_tot, rtol=1e-9)
    np.testing.assert_array_equal(dep_a, ref_dept)
    np.testing.assert_allclose(bon_a, ref_bonus, rtol=1e-9)
    assert lbl_list == ref_lbl

  if device == "cpu":
    pl = _setup_polars(threads)
    if pl is not None:
      pl_ord = pl.DataFrame({"dept": ord_dept, "salary": ord_sal})
      pl_dim = pl.DataFrame({"dept": dim_dept, "bonus": dim_bonus, "label": dim_labels_py})

      def _pl_join():
        return (
          pl_ord.join(pl_dim, on="dept", how="left")
          .with_columns((pl.col("salary") + pl.col("bonus").fill_null(0.0)).alias("total"))
          .top_k(50, by="total")
        )

      _try_arm(
        arms,
        "Polars",
        _pl_join,
        repeats=repeats,
        check=lambda df: _chk(
          df["total"].to_numpy(), df["dept"].to_numpy(), df["bonus"].to_numpy(), df["label"].to_list()
        ),
      )

    con = _setup_duckdb(threads)
    if con is not None:
      import pyarrow as pa

      con.register("ord_tbl", pa.table({"dept": ord_dept, "salary": ord_sal}))
      con.register("dim_tbl", pa.table({"dept": dim_dept, "bonus": dim_bonus, "label": dim_labels_py}))

      def _duck_join():
        return con.execute(
          "SELECT o.dept, d.bonus, d.label, (o.salary + COALESCE(d.bonus, 0.0)) AS total "
          "FROM ord_tbl o LEFT JOIN dim_tbl d ON o.dept = d.dept "
          "ORDER BY total DESC LIMIT 50"
        ).fetchnumpy()

      _try_arm(
        arms,
        "DuckDB",
        _duck_join,
        repeats=repeats,
        check=lambda res: _chk(res["total"], res["dept"], res["bonus"], res["label"].tolist()),
      )
      con.close()
  else:
    cudf, sync = _setup_cudf(device)
    if cudf is not None:
      g_ord = cudf.DataFrame({"dept": ord_dept, "salary": ord_sal})
      g_dim = cudf.DataFrame({"dept": dim_dept, "bonus": dim_bonus, "label": dim_labels_py})

      def _cudf_join():
        m = g_ord.merge(g_dim, on="dept", how="left")
        m["total"] = m["salary"] + m["bonus"].fillna(0.0)
        return m.nlargest(50, "total")

      _try_arm(
        arms,
        "cuDF (GPU)",
        _cudf_join,
        repeats=repeats,
        sync=sync,
        check=lambda df: _chk(
          df["total"].to_numpy(), df["dept"].to_numpy(), df["bonus"].to_numpy(), df["label"].to_pandas().tolist()
        ),
      )


def add_merge_asof_baselines(
  arms: dict[str, dict],
  t_ts: np.ndarray,
  t_px: np.ndarray,
  q_ts: np.ndarray,
  q_px: np.ndarray,
  ref_slippage: Any,
  *,
  device: str,
  threads: int,
  repeats: int,
) -> None:
  expected = np.where(ref_slippage.valid, ref_slippage.data, np.nan)

  def _chk(arr):
    np.testing.assert_allclose(np.asarray(arr, dtype=np.float64), expected, equal_nan=True, rtol=1e-12)

  if device == "cpu":
    pl = _setup_polars(threads)
    if pl is not None:
      pl_t = pl.DataFrame({"ts": t_ts, "trade_px": t_px}).set_sorted("ts")
      pl_q = pl.DataFrame({"ts": q_ts, "quote_px": q_px}).set_sorted("ts")

      def _pl_asof():
        return pl_t.join_asof(pl_q, on="ts", strategy="backward").with_columns(
          (pl.col("trade_px") - pl.col("quote_px")).alias("slippage")
        )

      _try_arm(
        arms,
        "Polars",
        _pl_asof,
        repeats=repeats,
        check=lambda df: _chk(df["slippage"].fill_null(float("nan")).to_numpy()),
      )

    con = _setup_duckdb(threads)
    if con is not None:
      import pyarrow as pa

      con.register("tr_tbl", pa.table({"idx": np.arange(len(t_ts), dtype=np.int64), "ts": t_ts, "trade_px": t_px}))
      con.register("qt_tbl", pa.table({"ts": q_ts, "quote_px": q_px}))

      def _duck_asof():
        return con.execute(
          "SELECT (t.trade_px - q.quote_px) AS slippage "
          "FROM tr_tbl t ASOF LEFT JOIN qt_tbl q ON t.ts >= q.ts "
          "ORDER BY t.idx"
        ).fetchnumpy()

      _try_arm(
        arms,
        "DuckDB",
        _duck_asof,
        repeats=repeats,
        check=lambda res: _chk(np.ma.filled(res["slippage"], np.nan)),
      )
      con.close()
  else:
    cudf, sync = _setup_cudf(device)
    if cudf is not None and hasattr(cudf, "merge_asof"):
      g_t = cudf.DataFrame({"ts": t_ts, "trade_px": t_px})
      g_q = cudf.DataFrame({"ts": q_ts, "quote_px": q_px})

      def _cudf_asof():
        j = cudf.merge_asof(g_t, g_q, on="ts", direction="backward")
        j["slippage"] = j["trade_px"] - j["quote_px"]
        return j

      _try_arm(
        arms,
        "cuDF (GPU)",
        _cudf_asof,
        repeats=repeats,
        sync=sync,
        check=lambda df: _chk(df["slippage"].fillna(np.nan).to_numpy()),
      )


def add_timeseries_baselines(
  arms: dict[str, dict],
  px: np.ndarray,
  ref_out: tuple[Any, Any, Any, Any],
  *,
  device: str,
  threads: int,
  repeats: int,
) -> None:
  r0, r1, r2, r3 = (x.values for x in ref_out)

  def _chk(a0, a1, a2, a3):
    np.testing.assert_allclose(a0, r0, equal_nan=True, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(a1, r1, rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(a2, r2, equal_nan=True, rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(a3, r3)

  if device == "cpu":
    pl = _setup_polars(threads)
    if pl is not None:
      pl_s = pl.Series("px", px)

      def _pl_ts():
        rm = pl_s.rolling_mean(window_size=20)
        em = pl_s.ewm_mean(alpha=0.1, adjust=False)
        rt = pl_s.pct_change(1)
        fl = pl_s.is_in([100.0, 105.0, 110.0])
        return rm, em, rt, fl

      _try_arm(
        arms,
        "Polars",
        _pl_ts,
        repeats=repeats,
        check=lambda out: _chk(
          out[0].fill_null(float("nan")).to_numpy(),
          out[1].to_numpy(),
          out[2].fill_null(float("nan")).to_numpy(),
          out[3].to_numpy(),
        ),
      )
  else:
    cudf, sync = _setup_cudf(device)
    if cudf is not None:
      gs = cudf.Series(px, name="px")

      def _cudf_ts():
        return (
          gs.rolling(20).mean(),
          gs.ewm(alpha=0.1, adjust=False).mean(),
          gs.pct_change(1),
          gs.isin([100.0, 105.0, 110.0]),
        )

      _try_arm(
        arms,
        "cuDF (GPU)",
        _cudf_ts,
        repeats=repeats,
        sync=sync,
        check=lambda out: _chk(
          out[0].fillna(np.nan).to_numpy(),
          out[1].to_numpy(),
          out[2].fillna(np.nan).to_numpy(),
          out[3].to_numpy(),
        ),
      )


def add_ewm_expanding_baselines(
  arms: dict[str, dict],
  px: np.ndarray,
  ref_out: tuple[Any, Any, Any, Any],
  *,
  device: str,
  threads: int,
  repeats: int,
) -> None:
  refs = tuple(x.values for x in ref_out)

  def _chk(outs):
    for got, ref in zip(outs, refs, strict=True):
      np.testing.assert_allclose(got, ref, equal_nan=True, rtol=1e-7, atol=1e-10)

  if device == "cpu":
    pl = _setup_polars(threads)
    if pl is not None:
      pl_df = pl.DataFrame({"px": px})
      n = len(px)

      def _pl_ee():
        return pl_df.select(
          pl.col("px").ewm_mean(span=19, adjust=False).alias("em"),
          pl.col("px").ewm_std(span=19, adjust=False, bias=False).alias("es"),
          (pl.col("px").cum_sum() / pl.arange(1, n + 1, eager=False)).alias("xm"),
          pl.col("px").cum_max().alias("xmx"),
        )

      _try_arm(
        arms,
        "Polars",
        _pl_ee,
        repeats=repeats,
        check=lambda df: _chk(
          (
            df["em"].to_numpy(),
            df["es"].fill_null(float("nan")).to_numpy(),
            df["xm"].to_numpy(),
            df["xmx"].to_numpy(),
          )
        ),
      )

    numba = _import_optional("numba")
    if numba is not None:

      @numba.njit
      def _nb_ee(arr):
        n = len(arr)
        alpha = 2.0 / 20.0
        one_m = 1.0 - alpha
        em = np.empty(n, dtype=np.float64)
        es = np.empty(n, dtype=np.float64)
        xm = np.empty(n, dtype=np.float64)
        xmx = np.empty(n, dtype=np.float64)
        mean_v = arr[0]
        var_v = 0.0
        sum_w2 = 1.0
        csum = arr[0]
        cmax = arr[0]
        em[0] = mean_v
        es[0] = np.nan
        xm[0] = csum
        xmx[0] = cmax
        for i in range(1, n):
          v = arr[i]
          sum_w2 = (one_m * one_m) * sum_w2 + alpha * alpha
          diff = v - mean_v
          mean_v = mean_v + alpha * diff
          var_v = one_m * (var_v + alpha * diff * diff)
          em[i] = mean_v
          denom = 1.0 - sum_w2
          es[i] = np.sqrt(var_v / denom) if denom > 0.0 else np.nan
          csum += v
          xm[i] = csum / float(i + 1)
          if v > cmax:
            cmax = v
          xmx[i] = cmax
        return em, es, xm, xmx

      _try_arm(arms, "Numba (1T)", lambda: _nb_ee(px), repeats=repeats, check=_chk)
  else:
    cudf, sync = _setup_cudf(device)
    if cudf is not None:
      import cupy as cp

      gs = cudf.Series(px, name="px")
      g_denom = cudf.Series(cp.arange(1, len(px) + 1, dtype=cp.float64))
      alpha = 2.0 / 20.0
      one_m = 1.0 - alpha
      idx_cp = cp.arange(len(px), dtype=cp.float64)
      r_p = cp.power(one_m * one_m, idx_cp)
      s2_cp = r_p + (alpha * alpha) * (1.0 - r_p) / (1.0 - one_m * one_m)
      ewm_var_denom = cudf.Series(cp.where(idx_cp == 0, cp.nan, 1.0 - s2_cp))
      x0 = float(px[0])

      def _cudf_ee():
        dx = gs - x0
        m1 = dx.ewm(span=19, adjust=False).mean()
        m2 = (dx * dx).ewm(span=19, adjust=False).mean()
        em = m1 + x0
        es = ((m2 - m1 * m1).clip(lower=0.0) / ewm_var_denom) ** 0.5
        return em, es, gs.cumsum() / g_denom, gs.cummax()

      _try_arm(
        arms,
        "cuDF (GPU)",
        _cudf_ee,
        repeats=repeats,
        sync=sync,
        check=lambda out: _chk(tuple(x.fillna(np.nan).to_numpy() for x in out)),
      )


def add_string_ops_baselines(
  arms: dict[str, dict],
  py_strs: list[str],
  ref_out: tuple[Any, Any, Any, Any],
  *,
  device: str,
  threads: int,
  repeats: int,
) -> None:
  r0, r1, r2 = ref_out[0].values, ref_out[1].values, ref_out[2].values
  ref_up = ref_out[3].values
  expected_up = [bytes(ref_up[i]).decode("utf-8") for i in range(min(50, len(ref_up)))]

  def _chk(l_a, sw_a, ct_a, up_head):
    np.testing.assert_array_equal(l_a, r0)
    np.testing.assert_array_equal(sw_a, r1)
    np.testing.assert_array_equal(ct_a, r2)
    assert up_head == expected_up

  if device == "cpu":
    pl = _setup_polars(threads)
    if pl is not None:
      pl_s = pl.Series("code", py_strs)

      def _pl_str():
        return (
          pl_s.str.len_bytes(),
          pl_s.str.starts_with("dept_"),
          pl_s.str.contains("04", literal=True),
          pl_s.str.to_uppercase(),
        )

      _try_arm(
        arms,
        "Polars",
        _pl_str,
        repeats=repeats,
        check=lambda out: _chk(
          out[0].to_numpy(), out[1].to_numpy(), out[2].to_numpy(), out[3].head(len(expected_up)).to_list()
        ),
      )

    pa = _import_optional("pyarrow")
    if pa is not None:
      import pyarrow.compute as pc

      pa_arr = pa.array(py_strs, type=pa.string())

      def _pa_str():
        return (
          pc.utf8_length(pa_arr),
          pc.starts_with(pa_arr, "dept_"),
          pc.match_substring(pa_arr, "04"),
          pc.utf8_upper(pa_arr),
        )

      _try_arm(
        arms,
        "PyArrow (compute)",
        _pa_str,
        repeats=repeats,
        check=lambda out: _chk(
          out[0].to_numpy(zero_copy_only=False),
          out[1].to_numpy(zero_copy_only=False),
          out[2].to_numpy(zero_copy_only=False),
          out[3].slice(0, len(expected_up)).to_pylist(),
        ),
      )

    con = _setup_duckdb(threads)
    if con is not None and pa is not None:
      con.register("str_tbl", pa.table({"code": pa.array(py_strs, type=pa.string())}))

      def _duck_str():
        return con.execute(
          "SELECT length(code) AS l, starts_with(code, 'dept_') AS sw, "
          "contains(code, '04') AS ct, upper(code) AS up FROM str_tbl"
        ).fetchnumpy()

      _try_arm(
        arms,
        "DuckDB",
        _duck_str,
        repeats=repeats,
        check=lambda res: _chk(
          res["l"],
          res["sw"],
          res["ct"],
          res["up"][: len(expected_up)].tolist(),
        ),
      )
      con.close()
  else:
    cudf, sync = _setup_cudf(device)
    if cudf is not None:
      gs = cudf.Series(py_strs, name="code")

      def _cudf_str():
        return gs.str.len(), gs.str.startswith("dept_"), gs.str.contains("04", regex=False), gs.str.upper()

      _try_arm(
        arms,
        "cuDF (GPU)",
        _cudf_str,
        repeats=repeats,
        sync=sync,
        check=lambda out: _chk(
          out[0].to_numpy(),
          out[1].to_numpy(),
          out[2].to_numpy(),
          out[3].iloc[: len(expected_up)].to_pandas().tolist(),
        ),
      )


def add_clean_rank_baselines(
  arms: dict[str, dict],
  cln_raw: np.ndarray,
  cln_valid: np.ndarray,
  ref_out: tuple[Any, Any, Any],
  *,
  device: str,
  threads: int,
  repeats: int,
) -> None:
  r0, r1, r2 = (x.values for x in ref_out)

  def _chk(c_a, b_a, rk_a):
    np.testing.assert_allclose(c_a, r0, rtol=1e-12)
    np.testing.assert_array_equal(b_a, r1)
    np.testing.assert_allclose(rk_a, r2, rtol=1e-12)

  if device == "cpu":
    pl = _setup_polars(threads)
    if pl is not None:
      import pyarrow as pa

      pa_masked = pa.array(cln_raw, mask=~cln_valid)
      pl_s = pl.from_arrow(pa_masked).alias("sig")

      def _pl_cln():
        clipped = pl_s.forward_fill().fill_null(0.0).clip(-3.0, 3.0)
        return clipped, clipped.is_between(-1.0, 1.0), clipped.rank(method="average")

      _try_arm(
        arms,
        "Polars",
        _pl_cln,
        repeats=repeats,
        check=lambda out: _chk(out[0].to_numpy(), out[1].to_numpy(), out[2].to_numpy()),
      )

    con = _setup_duckdb(threads)
    if con is not None:
      import pyarrow as pa

      con.register(
        "cln_tbl",
        pa.table({"idx": np.arange(len(cln_raw), dtype=np.int64), "sig": pa.array(cln_raw, mask=~cln_valid)}),
      )

      def _duck_cln():
        return con.execute(
          "WITH filled AS ("
          "  SELECT idx, LEAST(GREATEST(COALESCE(LAST_VALUE(sig IGNORE NULLS) OVER (ORDER BY idx), 0.0), -3.0), 3.0) AS c "
          "  FROM cln_tbl"
          "), ranked AS ("
          "  SELECT idx, c, (c BETWEEN -1.0 AND 1.0) AS b, "
          "         ROW_NUMBER() OVER (ORDER BY c) AS rn "
          "  FROM filled"
          ") "
          "SELECT c, b, AVG(rn) OVER (PARTITION BY c) AS rk FROM ranked ORDER BY idx"
        ).fetchnumpy()

      _try_arm(
        arms,
        "DuckDB",
        _duck_cln,
        repeats=repeats,
        check=lambda res: _chk(res["c"], res["b"], res["rk"]),
      )
      con.close()
  else:
    cudf, sync = _setup_cudf(device)
    if cudf is not None:
      gs = cudf.Series(np.where(cln_valid, cln_raw, np.nan), name="sig", nan_as_null=True)

      def _cudf_cln():
        clipped = gs.ffill().fillna(0.0).clip(lower=-3.0, upper=3.0)
        return clipped, clipped.between(-1.0, 1.0), clipped.rank()

      _try_arm(
        arms,
        "cuDF (GPU)",
        _cudf_cln,
        repeats=repeats,
        sync=sync,
        check=lambda out: _chk(out[0].to_numpy(), out[1].to_numpy(), out[2].to_numpy()),
      )


def add_cut_groupby_baselines(
  arms: dict[str, dict],
  score: np.ndarray,
  salary: np.ndarray,
  edges: np.ndarray,
  ref_df: Any,
  *,
  device: str,
  threads: int,
  repeats: int,
) -> None:
  ref_avg = ref_df["avg_sal"].values
  ref_cnt = ref_df["n"].values

  def _chk(avg_a, cnt_a):
    np.testing.assert_allclose(avg_a, ref_avg, rtol=1e-9)
    np.testing.assert_array_equal(cnt_a, ref_cnt)

  if device == "cpu":
    pl = _setup_polars(threads)
    if pl is not None:
      pl_df = pl.DataFrame({"score": score, "salary": salary})
      breaks = edges[1:-1].tolist()
      lbls = [str(i) for i in range(len(edges) - 1)]

      def _pl_cut():
        return (
          pl_df.with_columns(pl.col("score").cut(breaks, labels=lbls).cast(pl.String).cast(pl.Int32).alias("bin"))
          .group_by("bin")
          .agg(pl.col("salary").mean().alias("mean"), pl.col("salary").count().alias("count"))
          .sort("bin")
        )

      _try_arm(
        arms,
        "Polars",
        _pl_cut,
        repeats=repeats,
        check=lambda df: _chk(df["mean"].to_numpy(), df["count"].to_numpy()),
      )

    con = _setup_duckdb(threads)
    if con is not None:
      import pyarrow as pa

      con.register("cut_tbl", pa.table({"score": score, "salary": salary}))
      width = float(edges[1] - edges[0])
      lo = float(edges[0])
      hi = float(edges[-1])
      nb = len(edges) - 1

      def _duck_cut():
        return con.execute(
          f"SELECT LEAST(GREATEST(CAST(CEIL((score - {lo}) / {width}) - 1 AS INTEGER), 0), {nb - 1}) AS bin, "
          "AVG(salary) AS m, COUNT(salary) AS n "
          f"FROM cut_tbl WHERE score > {lo} AND score <= {hi} GROUP BY bin ORDER BY bin"
        ).fetchnumpy()

      _try_arm(arms, "DuckDB", _duck_cut, repeats=repeats, check=lambda res: _chk(res["m"], res["n"]))
      con.close()
  else:
    cudf, sync = _setup_cudf(device)
    if cudf is not None:
      import cupy as cp

      gdf = cudf.DataFrame({"score": score, "salary": salary})
      g_inner = cp.asarray(edges[1:-1], dtype=cp.float64)
      g_lo, g_hi = float(edges[0]), float(edges[-1])

      def _cudf_cut():
        sc = gdf["score"].values
        bins = cp.searchsorted(g_inner, sc, side="left")
        mask = (sc > g_lo) & (sc <= g_hi)
        sub = cudf.DataFrame({"bin": bins[mask], "salary": gdf["salary"].values[mask]})
        return sub.groupby("bin")["salary"].agg(["mean", "count"]).sort_index()

      _try_arm(
        arms,
        "cuDF (GPU)",
        _cudf_cut,
        repeats=repeats,
        sync=sync,
        check=lambda df: _chk(df["mean"].to_numpy(), df["count"].to_numpy()),
      )


def add_portfolio_baselines(
  arms: dict[str, dict],
  shares: np.ndarray,
  entry_px: np.ndarray,
  live_px: np.ndarray,
  fee_rate: float,
  scale_v: float,
  ref_out: tuple[float, float],
  *,
  device: str,
  threads: int,
  repeats: int,
) -> None:
  def _chk(out):
    np.testing.assert_allclose(out[0], ref_out[0], rtol=1e-9)
    np.testing.assert_allclose(out[1], ref_out[1], rtol=1e-9)

  if device == "cpu":
    numba = _import_optional("numba")
    if numba is not None:
      numba.set_num_threads(threads)

      @numba.njit(parallel=True)
      def _nb_port(sh, ep, lp, fr, sc):
        pnl = 0.0
        notional = 0.0
        for i in numba.prange(len(sh)):
          s = sh[i]
          l_v = lp[i]
          nt = s * l_v
          pnl += s * (l_v - ep[i]) - abs(nt) * fr
          notional += (s * sc) * l_v
        return pnl, notional

      _try_arm(
        arms,
        "Numba (parallel)",
        lambda: _nb_port(shares, entry_px, live_px, fee_rate, scale_v),
        repeats=repeats,
        check=_chk,
      )

  torch, torch_sync = _setup_torch(device, threads)
  if torch is not None:
    tsh, tep, tlp = (torch.as_tensor(a, device=device) for a in (shares, entry_px, live_px))

    def _tc_port(s, e, l_v):
      notional = s * l_v
      pnl0 = s * (l_v - e) - torch.abs(notional) * fee_rate
      notional1 = (s * scale_v) * l_v
      return pnl0.sum(), notional1.sum()

    _try_arm(
      arms,
      "PyTorch (eager)",
      lambda: _tc_port(tsh, tep, tlp),
      repeats=repeats,
      sync=torch_sync,
      check=lambda out: _chk((float(out[0].item()), float(out[1].item()))),
    )
    torch.compiler.reset()
    _tc_port_c = torch.compile(_tc_port)
    _try_arm(
      arms,
      "PyTorch (torch.compile)",
      lambda: _tc_port_c(tsh, tep, tlp),
      repeats=repeats,
      sync=torch_sync,
      check=lambda out: _chk((float(out[0].item()), float(out[1].item()))),
    )

  jax, jnp, jax_dev = _setup_jax(device)
  if jax is not None:
    jsh, jep, jlp = (jax.device_put(a, jax_dev) for a in (shares, entry_px, live_px))

    @jax.jit
    def _jx_port(s, e, l_v):
      notional = s * l_v
      pnl0 = s * (l_v - e) - jnp.abs(notional) * fee_rate
      notional1 = (s * scale_v) * l_v
      return jnp.sum(pnl0), jnp.sum(notional1)

    _try_arm(
      arms,
      "JAX (jit)",
      lambda: tuple(a.block_until_ready() for a in _jx_port(jsh, jep, jlp)),
      repeats=repeats,
      check=lambda out: _chk((float(out[0]), float(out[1]))),
    )


def add_gc_content_baselines(
  arms: dict[str, dict],
  seq: np.ndarray,
  ref_gc: float,
  *,
  device: str,
  threads: int,
  repeats: int,
) -> None:
  def _chk(val):
    np.testing.assert_allclose(float(val), ref_gc, rtol=1e-9)

  if device == "cpu":
    numba = _import_optional("numba")
    if numba is not None:
      numba.set_num_threads(threads)

      @numba.njit(parallel=True)
      def _nb_gc(s):
        gc = 0
        for i in numba.prange(len(s)):
          c = s[i]
          if c == 71 or c == 67:
            gc += 1
        return float(gc) / float(len(s))

      _try_arm(arms, "Numba (parallel)", lambda: _nb_gc(seq), repeats=repeats, check=_chk)

  torch, torch_sync = _setup_torch(device, threads)
  if torch is not None:
    tseq = torch.as_tensor(seq, device=device)

    def _tc_gc(s):
      return ((s == 71) | (s == 67)).to(torch.float64).mean()

    _try_arm(
      arms,
      "PyTorch (eager)",
      lambda: _tc_gc(tseq),
      repeats=repeats,
      sync=torch_sync,
      check=lambda out: _chk(out.item()),
    )
    torch.compiler.reset()
    _tc_gc_c = torch.compile(_tc_gc)
    _try_arm(
      arms,
      "PyTorch (torch.compile)",
      lambda: _tc_gc_c(tseq),
      repeats=repeats,
      sync=torch_sync,
      check=lambda out: _chk(out.item()),
    )

  jax, jnp, jax_dev = _setup_jax(device)
  if jax is not None:
    jseq = jax.device_put(seq, jax_dev)

    @jax.jit
    def _jx_gc(s):
      return jnp.mean(((s == 71) | (s == 67)).astype(jnp.float64))

    _try_arm(
      arms,
      "JAX (jit)",
      lambda: _jx_gc(jseq).block_until_ready(),
      repeats=repeats,
      check=lambda out: _chk(np.asarray(out)),
    )


def add_alignment_query_indicator_baselines(
  workloads: dict[str, dict],
  *,
  left_vals: np.ndarray,
  left_idx: np.ndarray,
  right_vals: np.ndarray,
  right_idx: np.ndarray,
  expected_aligned_idx: np.ndarray,
  expected_aligned_vals: np.ndarray,
  short_vals: np.ndarray,
  long_vals: np.ndarray,
  expected_range: np.ndarray,
  salary: np.ndarray,
  dept: np.ndarray,
  active: np.ndarray,
  minimum: float,
  expected_query: np.ndarray,
  region_codes: np.ndarray,
  expected_indicators: tuple[np.ndarray, np.ndarray, np.ndarray],
  device: str,
  threads: int,
  repeats: int,
) -> None:
  if device == "cpu":
    pl = _setup_polars(threads)
    if pl is not None:
      pl_l = pl.DataFrame({"k": left_idx, "l": left_vals})
      pl_r = pl.DataFrame({"k": right_idx, "r": right_vals})

      def _pl_align():
        j = pl_l.join(pl_r, on="k", how="full", coalesce=True).sort("k")
        return j["k"], (j["l"] - j["r"]).fill_null(float("nan"))

      _try_arm(
        workloads["index_alignment"]["arms"],
        "Polars",
        _pl_align,
        repeats=repeats,
        check=lambda out: (
          np.testing.assert_array_equal(out[0].to_numpy(), expected_aligned_idx),
          np.testing.assert_allclose(out[1].to_numpy(), expected_aligned_vals, equal_nan=True),
        ),
      )

      pl_s = pl.Series("l", short_vals)
      pl_lg = pl.Series("r", long_vals)

      def _pl_range():
        padded = pl_s.extend_constant(None, len(pl_lg) - len(pl_s))
        return (padded - pl_lg).fill_null(float("nan"))

      _try_arm(
        workloads["range_alignment"]["arms"],
        "Polars",
        _pl_range,
        repeats=repeats,
        check=lambda out: np.testing.assert_allclose(out.to_numpy(), expected_range, equal_nan=True),
      )

      pl_qdf = pl.DataFrame({"salary": salary, "dept": dept, "active": active})

      def _pl_query():
        return pl_qdf.filter((pl.col("salary") >= minimum) & pl.col("active")).select(
          (pl.col("salary") * (pl.col("dept") + 1)).alias("v")
        )["v"]

      _try_arm(
        workloads["query_eval"]["arms"],
        "Polars",
        _pl_query,
        repeats=repeats,
        check=lambda out: np.testing.assert_allclose(out.to_numpy(), expected_query),
      )

      cats = ["east", "west", "central"]
      pl_cat = pl.DataFrame({"region": pl.Series([cats[i] for i in region_codes], dtype=pl.Categorical)})

      def _pl_ind():
        return pl_cat.select(
          (pl.col("region") == "east").alias("e"),
          (pl.col("region") == "west").alias("w"),
          (pl.col("region") == "central").alias("c"),
        )

      _try_arm(
        workloads["indicator_columns"]["arms"],
        "Polars",
        _pl_ind,
        repeats=repeats,
        check=lambda df: np.testing.assert_array_equal(
          (df["e"].to_numpy(), df["w"].to_numpy(), df["c"].to_numpy()), expected_indicators
        ),
      )

    con = _setup_duckdb(threads)
    if con is not None:
      import pyarrow as pa

      con.register("q_tbl", pa.table({"salary": salary, "dept": dept, "active": active}))
      _try_arm(
        workloads["query_eval"]["arms"],
        "DuckDB",
        lambda: con.execute(
          f"SELECT salary * (dept + 1) AS v FROM q_tbl WHERE salary >= {minimum} AND active"
        ).fetchnumpy()["v"],
        repeats=repeats,
        check=lambda out: np.testing.assert_allclose(out, expected_query),
      )

      cats_arr = pa.DictionaryArray.from_arrays(
        pa.array(region_codes, type=pa.int8()), pa.array(["east", "west", "central"])
      )
      con.register("ind_tbl", pa.table({"region": cats_arr}))
      _try_arm(
        workloads["indicator_columns"]["arms"],
        "DuckDB",
        lambda: con.execute(
          "SELECT (region = 'east') AS e, (region = 'west') AS w, (region = 'central') AS c FROM ind_tbl"
        ).fetchnumpy(),
        repeats=repeats,
        check=lambda res: np.testing.assert_array_equal((res["e"], res["w"], res["c"]), expected_indicators),
      )
      con.close()
  else:
    cudf, sync = _setup_cudf(device)
    if cudf is not None:
      gl = cudf.Series(left_vals, index=left_idx, name="reading")
      gr = cudf.Series(right_vals, index=right_idx, name="reading")
      _try_arm(
        workloads["index_alignment"]["arms"],
        "cuDF (GPU)",
        lambda: gl - gr,
        repeats=repeats,
        sync=sync,
        check=lambda out: (
          np.testing.assert_array_equal(out.index.to_numpy(), expected_aligned_idx),
          np.testing.assert_allclose(out.fillna(np.nan).to_numpy(), expected_aligned_vals, equal_nan=True),
        ),
      )
      gs = cudf.Series(short_vals, name="x")
      glg = cudf.Series(long_vals, name="x")
      _try_arm(
        workloads["range_alignment"]["arms"],
        "cuDF (GPU)",
        lambda: gs - glg,
        repeats=repeats,
        sync=sync,
        check=lambda out: np.testing.assert_allclose(out.fillna(np.nan).to_numpy(), expected_range, equal_nan=True),
      )
      g_qdf = cudf.DataFrame({"salary": salary, "dept": dept, "active": active})

      def _cudf_query():
        sub = g_qdf[(g_qdf["salary"] >= float(minimum)) & g_qdf["active"]]
        return sub["salary"] * (sub["dept"] + 1)

      _try_arm(
        workloads["query_eval"]["arms"],
        "cuDF (GPU)",
        _cudf_query,
        repeats=repeats,
        sync=sync,
        check=lambda out: np.testing.assert_allclose(out.to_numpy(), expected_query),
      )
      import pandas as pd

      g_ind = cudf.DataFrame(
        {"region": pd.Categorical.from_codes(region_codes, categories=["east", "west", "central"])}
      )

      def _cudf_ind():
        d = cudf.get_dummies(g_ind)
        return d["region_east"], d["region_west"], d["region_central"]

      _try_arm(
        workloads["indicator_columns"]["arms"],
        "cuDF (GPU)",
        _cudf_ind,
        repeats=repeats,
        sync=sync,
        check=lambda out: np.testing.assert_array_equal(tuple(x.to_numpy() for x in out), expected_indicators),
      )
