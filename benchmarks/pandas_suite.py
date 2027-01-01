"""Tabular / pandas, @par.record object, and Pythonic-idiom benchmark suite for Parakeet.

Compares idiomatic Parakeet ``@par.jit`` pipelines (taking real ``pandas.DataFrame``
and ``pandas.Series`` objects directly via ``parakeet.pandas`` / ``parakeet.arrow``,
as well as user-defined ``@par.record`` classes) against eager ``pandas`` and
``NumPy`` across eleven realistic workloads:

1. Filter + GroupBy 4-Agg (500,000 rows, 64 groups: fused single-pass ``IndexScatter``)
2. Multi-Key GroupBy (500,000 rows, 64 x 8 = 512 groups)
3. Keyed Left Join + Sort + Top-50 (200,000 rows, 1,024 dim rows, with string payload)
4. Time-Series ``merge_asof`` backward join (200,000 trades x 200,000 quotes)
5. Time-Series Rolling(20) + EWM + Returns + isin (500,000 rows)
6. EWM(span=19) Mean & Std + Expanding Mean & Max (500,000 rows)
7. String ``.str`` Pipeline: len, startswith, contains, upper (200,000 strings)
8. Cleaning & Ranking: ffill + clip + between + rank (200,000 rows, 10% nulls)
9. Binning + GroupBy: ``cut`` + GroupBy mean & count (500,000 rows, 10 bins)
10. Object-Oriented ``@par.record`` Portfolio Valuation (500,000 positions)
11. Idiomatic Pythonic GC-content (``ch in {"G", "C"}`` vs. ``par.Alphabet``)

Run::

    python -m benchmarks.pandas_suite --threads 10 --json out.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import platform

import numpy as np

import parakeet as par
import parakeet.arrow as pa_pk
import parakeet.pandas as ppd
from benchmarks import tabular_baselines as tbase
from benchmarks.harness import make_scale_config

SCALE_CONFIGS: dict[str, dict[str, int]] = {
  "tiny": {
    "n_gb": 16_000,
    "n_ord": 2_000,
    "n_asof": 2_000,
    "n_ts": 4_000,
    "n_str": 2_000,
    "n_cln": 2_000,
    "n_dna": 50_000,
    "n_align": 512,
    "n_short": 1_000,
    "n_long": 1_500,
    "n_port": 16_000,
    "n_ind": 16_000,
  },
  "default": {
    "n_gb": 500_000,
    "n_ord": 200_000,
    "n_asof": 200_000,
    "n_ts": 500_000,
    "n_str": 200_000,
    "n_cln": 200_000,
    "n_dna": 10_000_000,
    "n_align": 4_096,
    "n_short": 64_000,
    "n_long": 96_000,
    "n_port": 500_000,
    "n_ind": 500_000,
  },
  "suite": {
    "n_gb": 5_000_000,
    "n_ord": 2_000_000,
    "n_asof": 2_000_000,
    "n_ts": 5_000_000,
    "n_str": 1_000_000,
    "n_cln": 2_000_000,
    "n_dna": 200_000_000,
    "n_align": 65_536,
    "n_short": 4_000_000,
    "n_long": 6_000_000,
    "n_port": 20_000_000,
    "n_ind": 20_000_000,
  },
}

# ---------------------------------------------------------------------------
# 1. Filter + GroupBy multi-agg (fused single-pass IndexScatter)
# ---------------------------------------------------------------------------


@par.jit
def groupby_agg_pandas(df):
  kept = df[df["active"]]
  gb = kept.groupby("dept", 64)
  return gb.agg(
    {
      "total": ("salary", "sum"),
      "avg": ("salary", "mean"),
      "sd": ("salary", "std"),
      "n": ("salary", "count"),
    }
  )


@par.jit
def groupby_agg_pandas_dynamic(df):
  kept = df[df["active"]]
  gb = kept.groupby("dept")
  return gb.agg(
    {
      "total": ("salary", "sum"),
      "avg": ("salary", "mean"),
      "sd": ("salary", "std"),
      "n": ("salary", "count"),
    }
  )


@par.jit
def groupby_series_agg_pandas(df):
  kept = df[df["active"]]
  return kept.groupby("dept", 64)["salary"].agg(["sum", "mean", "std", "count"])


@par.jit
def groupby_agg_numpy(dept, salary, active):
  k = dept[active]
  s = salary[active]
  ones = np.ones(len(k), dtype=np.int64)
  s1 = par.scatter_reduce(64, k, s, op="add")
  s2 = par.scatter_reduce(64, k, s * s, op="add")
  cnt = par.scatter_reduce(64, k, ones, op="add")
  c_f = cnt.astype(np.float64)
  avg = s1 / c_f
  var = np.where(c_f > 1.0, np.maximum(s2 - s1 * avg, 0.0) / (c_f - 1.0), np.nan)
  return s1, avg, np.sqrt(var), cnt


# ---------------------------------------------------------------------------
# 2. Multi-Key GroupBy (dept x region -> sum, mean, count)
# ---------------------------------------------------------------------------


@par.jit
def multikey_groupby_pandas(df):
  return df.groupby(["dept", "region"]).agg({"salary": ["sum", "mean", "count"]})


# ---------------------------------------------------------------------------
# 3. Keyed Left Join + Sort + Top-K (including RaggedArray string payload)
# ---------------------------------------------------------------------------


@par.jit
def join_sort_topk_pandas(orders, depts):
  merged = orders.merge(depts, on="dept", how="left")
  enriched = merged.assign(total=merged["salary"] + merged["bonus"].fillna(0.0))
  return enriched.nlargest(50, "total")


# ---------------------------------------------------------------------------
# 4. Time-Series merge_asof (backward quote lookup for sorted trades)
# ---------------------------------------------------------------------------


@par.jit
def merge_asof_pandas(trades, quotes):
  joined = ppd.merge_asof(trades, quotes, on="ts", direction="backward")
  slippage = joined["trade_px"] - joined["quote_px"]
  return joined.assign(slippage=slippage)


# ---------------------------------------------------------------------------
# 5. Time-series feature pipeline (rolling + EWM parallel scan + pct_change + isin)
# ---------------------------------------------------------------------------


@par.jit
def timeseries_features_pandas(s):
  r_mean = s.rolling(20).mean()
  ema = s.ewm(alpha=0.1).mean()
  ret = s.pct_change(1)
  flag = s.isin({100.0, 105.0, 110.0})
  return r_mean, ema, ret, flag


# ---------------------------------------------------------------------------
# 6. EWM(span=19) mean/std + Expanding mean/max
# ---------------------------------------------------------------------------


@par.jit
def ewm_expanding_pandas(s):
  ewm = s.ewm(span=19)
  exp = s.expanding()
  return ewm.mean(), ewm.std(), exp.mean(), exp.max()


# ---------------------------------------------------------------------------
# 7. Vectorized String .str pipeline
# ---------------------------------------------------------------------------


@par.jit
def string_ops_pandas(s):
  lengths = s.str.len()
  is_dept = s.str.startswith("dept_")
  has_04 = s.str.contains("04")
  upper = s.str.upper()
  return lengths, is_dept, has_04, upper


# ---------------------------------------------------------------------------
# 8. Cleaning, Masking & Ranking (ffill + clip + between + rank)
# ---------------------------------------------------------------------------


@par.jit
def clean_rank_pandas(s):
  filled = s.ffill().fillna(0.0)
  clipped = filled.clip(lower=-3.0, upper=3.0)
  in_band = clipped.between(-1.0, 1.0)
  ranks = clipped.rank()
  return clipped, in_band, ranks


# ---------------------------------------------------------------------------
# 9. Binning (cut) + GroupBy aggregation
# ---------------------------------------------------------------------------


@par.jit
def cut_groupby_pandas(df, bins):
  b = ppd.cut(df["score"], bins)
  tagged = df.assign(bin=b)
  gb = tagged.groupby("bin", 10)
  return gb.agg({"avg_sal": ("salary", "mean"), "n": ("salary", "count")})


# ---------------------------------------------------------------------------
# 10. Object-Oriented @par.record Portfolio Valuation
# ---------------------------------------------------------------------------


@par.record
class Portfolio:
  """Regular Python class compiled directly by Parakeet via ``@par.record``."""

  def __init__(self, shares, entry_px, live_px, fee_rate):
    self.shares = shares
    self.entry_px = entry_px
    self.live_px = live_px
    self.fee_rate = fee_rate

  @property
  def notional(self):
    return self.shares * self.live_px

  def net_pnl(self):
    gross = self.shares * (self.live_px - self.entry_px)
    fees = np.abs(self.notional) * self.fee_rate
    return gross - fees

  def rebalance(self, scale):
    self.shares = self.shares * scale
    return self


@par.jit
def portfolio_eval_record(shares, entry_px, live_px, fee_rate, scale):
  p = Portfolio(shares, entry_px, live_px, fee_rate)
  pnl0 = p.net_pnl()
  p = p.rebalance(scale)
  return float(np.sum(pnl0)), float(np.sum(p.notional))


@dataclasses.dataclass
class PortfolioDataclass:
  """Standard library ``@dataclass`` compiled natively by Parakeet."""

  shares: np.ndarray
  entry_px: np.ndarray
  live_px: np.ndarray
  fee_rate: float

  @property
  def notional(self):
    return self.shares * self.live_px

  def net_pnl(self):
    gross = self.shares * (self.live_px - self.entry_px)
    fees = np.abs(self.notional) * self.fee_rate
    return gross - fees

  def rebalance(self, scale):
    return PortfolioDataclass(self.shares * scale, self.entry_px, self.live_px, self.fee_rate)


@par.jit
def portfolio_eval_dataclass(shares, entry_px, live_px, fee_rate, scale):
  p = PortfolioDataclass(shares, entry_px, live_px, fee_rate)
  pnl0 = p.net_pnl()
  p = p.rebalance(scale)
  return float(np.sum(pnl0)), float(np.sum(p.notional))


def portfolio_eval_python(shares, entry_px, live_px, fee_rate, scale):
  p = Portfolio(shares, entry_px, live_px, fee_rate)
  pnl0 = p.net_pnl()
  p = p.rebalance(scale)
  return float(np.sum(pnl0)), float(np.sum(p.notional))


# ---------------------------------------------------------------------------
# 11. Idiomatic Pythonic GC-content (set literal vs. Alphabet vs. NumPy)
# ---------------------------------------------------------------------------

_GC_ALPHA = par.Alphabet.mask("GC")


@par.jit
def gc_content_set(seq):
  return np.mean(np.array([ch in {"G", "C"} for ch in seq]).astype(np.float64))


@par.jit
def gc_content_alphabet(seq):
  return np.mean(_GC_ALPHA[seq].astype(np.float64))


@par.jit
def gc_content_loop(seq):
  gc = 0
  n = len(seq)
  for i in range(n):
    ch = seq[i]
    if ch == ord("G") or ch == ord("C"):
      gc += 1
  return gc / n


@par.jit
def query_and_evaluate(frame, minimum):
  filtered = frame.query("salary >= @minimum and active")
  return filtered.eval("salary * (dept + 1)").values


@par.jit
def indicator_frame(frame):
  encoded = ppd.get_dummies(frame, columns=("region",), categories=("east", "west", "central"))
  return encoded.region_east.values, encoded.region_west.values, encoded.region_central.values


@par.jit
def aligned_difference(left, right):
  result = left - right
  return result.index.levels[0], result.values.fillna(np.nan)


@par.jit
def range_difference(left, right):
  return (left - right).values.fillna(np.nan)


def run_all(threads: int | None = None, repeats: int = 11, *, device="cpu", scale: str = "default") -> dict:
  from benchmarks.harness import time_callable

  cfg = make_scale_config(scale, SCALE_CONFIGS)
  cuda = device == "cuda"
  backend = "cuda" if cuda else "multicore"
  if cuda:
    import cupy as cp

    from parakeet.backends.cuda import CudaDevice

    gpu = CudaDevice.get()

  def _stage(obj):
    return par.to_device(obj, backend="cuda") if cuda else obj

  def _bench(fn, repeats, *, check=None):
    # Eager pandas, Python, and NumPy comparators belong to the CPU measurements.
    return None if cuda else time_callable(fn, repeats=repeats, check=check)

  def _pk_bench(fn, repeats, *, check=None, ref_fn=None):
    if not cuda:
      return time_callable(fn, repeats=repeats, check=check)
    with par.options(backend="multicore"):
      reference = (ref_fn or fn)()
      if check is not None:
        check(reference)
    launches = []

    def run():
      before = gpu.launches
      out = fn()
      launches.append(gpu.launches - before)
      if launches[-1] == 0:
        raise RuntimeError("explicit CUDA variant issued no CUDA kernel")
      return out

    def verify(out):
      out_host = par.to_host(out)
      for value, expected in zip(par.tree_leaves(out_host), par.tree_leaves(reference), strict=True):
        if isinstance(expected, (str, bytes)) or expected is None:
          assert value == expected
        elif np.asarray(expected).dtype.kind in "fc":
          np.testing.assert_allclose(np.asarray(value), np.asarray(expected), rtol=1e-7, atol=1e-10)
        else:
          np.testing.assert_array_equal(np.asarray(value), np.asarray(expected))
      if check is not None:
        check(out_host)

    try:
      stats = time_callable(run, repeats=repeats, sync=cp.cuda.Stream.null.synchronize, check=verify)
      stats["launches_per_sample"] = launches[-repeats:]
      return stats
    except Exception as exc:
      import traceback

      return {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}

  threads = threads or os.cpu_count() or 4
  rng = np.random.default_rng(42)
  workloads: dict[str, dict] = {}
  try:
    import pandas as pd

    has_pandas = True
  except ImportError:
    pd = None
    has_pandas = False

  try:
    import pyarrow as _pa  # noqa: F401

    has_pyarrow = True
  except ImportError:
    has_pyarrow = False

  # 1. Filter + GroupBy multi-agg (64 groups)
  n_gb = cfg["n_gb"]
  dept = rng.integers(0, 64, size=n_gb, dtype=np.int64)
  region = rng.integers(0, 8, size=n_gb, dtype=np.int64)
  salary = rng.uniform(40_000.0, 200_000.0, size=n_gb)
  active = rng.random(n_gb) > 0.25
  parakeet_df = ppd.DataFrame.from_dict({"dept": dept, "salary": salary, "active": active})
  dept_d, salary_d, active_d = _stage((dept, salary, active))
  parakeet_df_d = _stage(parakeet_df)

  with par.options(backend=backend, num_threads=threads, device_threshold=1, device_fallback="error"):
    ref_gb_box: list[tuple] = []

    def _chk_pk_gb(df):
      np.testing.assert_allclose(df["total"].values, ref_gb_box[0][0], rtol=1e-9)
      np.testing.assert_allclose(df["avg"].values, ref_gb_box[0][1], rtol=1e-9)
      np.testing.assert_allclose(df["sd"].values, ref_gb_box[0][2], rtol=1e-7)
      np.testing.assert_array_equal(df["n"].values, ref_gb_box[0][3])

    def _chk_pk_sgb(df):
      np.testing.assert_allclose(df["sum"].values, ref_gb_box[0][0], rtol=1e-9)
      np.testing.assert_allclose(df["mean"].values, ref_gb_box[0][1], rtol=1e-9)
      np.testing.assert_allclose(df["std"].values, ref_gb_box[0][2], rtol=1e-7)
      np.testing.assert_array_equal(df["count"].values, ref_gb_box[0][3])

    gb_arms = {
      "Parakeet (array scatter)": _pk_bench(
        lambda: groupby_agg_numpy(dept_d, salary_d, active_d),
        repeats,
        check=lambda out: ref_gb_box.append(out),
        ref_fn=lambda: groupby_agg_numpy(dept, salary, active),
      ),
      "Parakeet (pandas, dense keys)": _pk_bench(
        lambda: groupby_agg_pandas(parakeet_df_d),
        repeats,
        check=_chk_pk_gb,
        ref_fn=lambda: groupby_agg_pandas(parakeet_df),
      ),
      "Parakeet (SeriesGroupBy .agg)": _pk_bench(
        lambda: groupby_series_agg_pandas(parakeet_df_d),
        repeats,
        check=_chk_pk_sgb,
        ref_fn=lambda: groupby_series_agg_pandas(parakeet_df),
      ),
      "Parakeet (pandas, dynamic keys)": _pk_bench(
        lambda: groupby_agg_pandas_dynamic(parakeet_df_d),
        repeats,
        check=_chk_pk_gb,
        ref_fn=lambda: groupby_agg_pandas_dynamic(parakeet_df),
      ),
    }
    if has_pandas:
      pdf_gb = pd.DataFrame({"dept": dept, "salary": salary, "active": active})
      gb_arms["Parakeet (direct pd.DataFrame)"] = _pk_bench(
        lambda: groupby_agg_pandas_dynamic(pdf_gb),
        repeats,
        check=_chk_pk_gb,
      )

      def _eager_pd_gb():
        kept = pdf_gb[pdf_gb["active"]]
        return kept.groupby("dept")["salary"].agg(["sum", "mean", "std", "count"])

      def _chk_pd_gb(df):
        np.testing.assert_allclose(df["sum"].to_numpy(), ref_gb_box[0][0], rtol=1e-9)
        np.testing.assert_allclose(df["mean"].to_numpy(), ref_gb_box[0][1], rtol=1e-9)
        np.testing.assert_allclose(df["std"].to_numpy(), ref_gb_box[0][2], rtol=1e-7)
        np.testing.assert_array_equal(df["count"].to_numpy(), ref_gb_box[0][3])

      gb_arms["pandas (eager)"] = _bench(_eager_pd_gb, repeats, check=_chk_pd_gb)
  tbase.add_groupby_baselines(
    gb_arms, dept, salary, active, ref_gb_box[0], device=device, threads=threads, repeats=repeats
  )
  workloads["groupby_500k"] = {"label": f"Filter + GroupBy 4-Agg ({n_gb:,} rows, 64 groups)", "arms": gb_arms}

  # 2. Multi-Key GroupBy (500,000 rows, 64 x 8 = 512 groups)
  parakeet_mk = ppd.DataFrame.from_dict({"dept": dept, "region": region, "salary": salary})
  parakeet_mk_d = _stage(parakeet_mk)
  with par.options(backend=backend, num_threads=threads, device_threshold=1, device_fallback="error"):
    ref_mk_box: list = []

    def _chk_mk_ref(df):
      ref_mk_box.append(df)
      assert len(df) == 512

    def _chk_mk_pk(df):
      np.testing.assert_array_equal(df["dept"].values, ref_mk_box[0]["dept"].values)
      np.testing.assert_array_equal(df["region"].values, ref_mk_box[0]["region"].values)
      np.testing.assert_allclose(df["salary_sum"].values, ref_mk_box[0]["salary_sum"].values, rtol=1e-9)
      np.testing.assert_allclose(df["salary_mean"].values, ref_mk_box[0]["salary_mean"].values, rtol=1e-9)
      np.testing.assert_array_equal(df["salary_count"].values, ref_mk_box[0]["salary_count"].values)

    mk_arms = {
      "Parakeet (parakeet.pandas)": _pk_bench(
        lambda: multikey_groupby_pandas(parakeet_mk_d),
        repeats,
        check=_chk_mk_ref,
        ref_fn=lambda: multikey_groupby_pandas(parakeet_mk),
      ),
    }
    if has_pandas:
      pdf_mk = pd.DataFrame({"dept": dept, "region": region, "salary": salary})
      mk_arms["Parakeet (direct pd.DataFrame)"] = _pk_bench(
        lambda: multikey_groupby_pandas(pdf_mk),
        repeats,
        check=_chk_mk_pk,
      )

      def _eager_pd_mk():
        return pdf_mk.groupby(["dept", "region"])["salary"].agg(["sum", "mean", "count"]).reset_index()

      def _chk_mk_pd(df):
        np.testing.assert_array_equal(df["dept"].to_numpy(), ref_mk_box[0]["dept"].values)
        np.testing.assert_array_equal(df["region"].to_numpy(), ref_mk_box[0]["region"].values)
        np.testing.assert_allclose(df["sum"].to_numpy(), ref_mk_box[0]["salary_sum"].values, rtol=1e-9)
        np.testing.assert_allclose(df["mean"].to_numpy(), ref_mk_box[0]["salary_mean"].values, rtol=1e-9)
        np.testing.assert_array_equal(df["count"].to_numpy(), ref_mk_box[0]["salary_count"].values)

      mk_arms["pandas (eager)"] = _bench(_eager_pd_mk, repeats, check=_chk_mk_pd)
  tbase.add_multikey_groupby_baselines(
    mk_arms, dept, region, salary, ref_mk_box[0], device=device, threads=threads, repeats=repeats
  )
  workloads["multikey_groupby_500k"] = {"label": f"Multi-Key GroupBy ({n_gb:,} rows, 512 groups)", "arms": mk_arms}

  # 3. Keyed Left Join + Sort + Top-K (1,024 dim rows)
  n_ord = cfg["n_ord"]
  ord_dept = rng.integers(0, 1024, size=n_ord, dtype=np.int64)
  ord_sal = rng.uniform(10.0, 1000.0, size=n_ord)
  dim_dept = np.arange(1024, dtype=np.int64)
  dim_bonus = rng.uniform(5.0, 200.0, size=1024)
  dim_labels = par.RaggedArray.from_sequences([np.frombuffer(f"dept_{i:04d}".encode(), np.uint8) for i in range(1024)])
  parakeet_ord = ppd.DataFrame.from_dict({"dept": ord_dept, "salary": ord_sal})
  parakeet_dim = ppd.DataFrame.from_dict({"dept": dim_dept, "bonus": dim_bonus, "label": dim_labels})
  parakeet_ord_d = _stage(parakeet_ord)
  parakeet_dim_d = _stage(parakeet_dim)

  def _decode_labels(col) -> list[str]:
    v = col.values
    if hasattr(v, "valid"):
      assert np.all(v.valid)
      v = v.data
    return [bytes(v[i]).decode("utf-8") for i in range(len(v))]

  with par.options(backend=backend, num_threads=threads, device_threshold=1, device_fallback="error"):
    ref_top_box: list = []

    def _chk_join_ref(df):
      ref_top_box.append(df)
      expected = [f"dept_{int(d):04d}" for d in df["dept"].values]
      assert _decode_labels(df["label"]) == expected

    def _chk_join_pk(df):
      np.testing.assert_allclose(df["total"].values, ref_top_box[0]["total"].values, rtol=1e-9)
      np.testing.assert_array_equal(df["dept"].values, ref_top_box[0]["dept"].values)
      assert np.all(df["bonus"].values.valid)
      np.testing.assert_allclose(df["bonus"].values.data, ref_top_box[0]["bonus"].values.data, rtol=1e-9)
      assert _decode_labels(df["label"]) == _decode_labels(ref_top_box[0]["label"])

    join_arms = {
      "Parakeet (parakeet.pandas)": _pk_bench(
        lambda: join_sort_topk_pandas(parakeet_ord_d, parakeet_dim_d),
        repeats,
        check=_chk_join_ref,
        ref_fn=lambda: join_sort_topk_pandas(parakeet_ord, parakeet_dim),
      ),
    }
    if has_pandas:
      pdf_ord = pd.DataFrame({"dept": ord_dept, "salary": ord_sal})
      pdf_dim = pd.DataFrame({"dept": dim_dept, "bonus": dim_bonus, "label": [f"dept_{i:04d}" for i in range(1024)]})
      join_arms["Parakeet (direct pd.DataFrame)"] = _pk_bench(
        lambda: join_sort_topk_pandas(pdf_ord, pdf_dim),
        repeats,
        check=_chk_join_pk,
      )

      def _eager_pd_join():
        m = pdf_ord.merge(pdf_dim, on="dept", how="left")
        m["total"] = m["salary"] + m["bonus"].fillna(0.0)
        return m.nlargest(50, "total")

      def _chk_join_pd(df):
        np.testing.assert_allclose(df["total"].to_numpy(), ref_top_box[0]["total"].values, rtol=1e-9)
        np.testing.assert_array_equal(df["dept"].to_numpy(), ref_top_box[0]["dept"].values)
        np.testing.assert_allclose(df["bonus"].to_numpy(), ref_top_box[0]["bonus"].values.data, rtol=1e-9)
        assert df["label"].tolist() == _decode_labels(ref_top_box[0]["label"])

      join_arms["pandas (eager)"] = _bench(_eager_pd_join, repeats, check=_chk_join_pd)
  dim_labels_py = [f"dept_{i:04d}" for i in range(1024)]
  tbase.add_join_topk_baselines(
    join_arms,
    ord_dept,
    ord_sal,
    dim_dept,
    dim_bonus,
    dim_labels_py,
    ref_top_box[0],
    _decode_labels,
    device=device,
    threads=threads,
    repeats=repeats,
  )
  workloads["join_topk_200k"] = {"label": f"Left Join + Sort + Top-50 ({n_ord:,} rows, string col)", "arms": join_arms}

  # 4. Time-Series merge_asof
  n_asof = cfg["n_asof"]
  q_ts = np.cumsum(rng.integers(1, 20, size=n_asof, dtype=np.int64))
  t_ts = np.cumsum(rng.integers(1, 20, size=n_asof, dtype=np.int64))
  q_px = 100.0 + np.cumsum(rng.standard_normal(n_asof) * 0.05)
  t_px = 100.0 + np.cumsum(rng.standard_normal(n_asof) * 0.05)
  parakeet_trades = ppd.DataFrame.from_dict({"ts": t_ts, "trade_px": t_px})
  parakeet_quotes = ppd.DataFrame.from_dict({"ts": q_ts, "quote_px": q_px})
  parakeet_trades_d = _stage(parakeet_trades)
  parakeet_quotes_d = _stage(parakeet_quotes)

  with par.options(backend=backend, num_threads=threads, device_threshold=1, device_fallback="error"):
    ref_asof_box: list = []

    def _chk_asof_ref(df):
      ref_asof_box.append(df)

    def _chk_asof_pk(df):
      np.testing.assert_array_equal(df["slippage"].values.valid, ref_asof_box[0]["slippage"].values.valid)
      ok = df["slippage"].values.valid
      np.testing.assert_allclose(df["slippage"].values.data[ok], ref_asof_box[0]["slippage"].values.data[ok])

    asof_arms = {
      "Parakeet (parakeet.pandas)": _pk_bench(
        lambda: merge_asof_pandas(parakeet_trades_d, parakeet_quotes_d),
        repeats,
        check=_chk_asof_ref,
        ref_fn=lambda: merge_asof_pandas(parakeet_trades, parakeet_quotes),
      ),
    }
    if has_pandas:
      pdf_trades = pd.DataFrame({"ts": t_ts, "trade_px": t_px})
      pdf_quotes = pd.DataFrame({"ts": q_ts, "quote_px": q_px})
      asof_arms["Parakeet (direct pd.DataFrame)"] = _pk_bench(
        lambda: merge_asof_pandas(pdf_trades, pdf_quotes),
        repeats,
        check=_chk_asof_pk,
      )

      def _eager_pd_asof():
        j = pd.merge_asof(pdf_trades, pdf_quotes, on="ts", direction="backward")
        j["slippage"] = j["trade_px"] - j["quote_px"]
        return j

      def _chk_asof_pd(df):
        ref_v = ref_asof_box[0]["slippage"].values
        expected = np.where(ref_v.valid, ref_v.data, np.nan)
        np.testing.assert_allclose(df["slippage"].to_numpy(), expected, equal_nan=True, rtol=1e-12)

      asof_arms["pandas (eager)"] = _bench(_eager_pd_asof, repeats, check=_chk_asof_pd)
  tbase.add_merge_asof_baselines(
    asof_arms,
    t_ts,
    t_px,
    q_ts,
    q_px,
    ref_asof_box[0]["slippage"].values,
    device=device,
    threads=threads,
    repeats=repeats,
  )
  workloads["merge_asof_200k"] = {"label": f"merge_asof Backward Join ({n_asof:,} × {n_asof:,})", "arms": asof_arms}

  # 5. Time-series pipeline
  n_ts = cfg["n_ts"]
  px = 100.0 + np.cumsum(rng.standard_normal(n_ts) * 0.25)
  px[0::1000] = 100.0
  px[1::1000] = 105.0
  px[2::1000] = 110.0
  parakeet_s = ppd.Series(px, name="px")
  parakeet_s_d = _stage(parakeet_s)

  with par.options(backend=backend, num_threads=threads, device_threshold=1, device_fallback="error"):
    ref_ts_box: list = []

    def _chk_ts_ref(out):
      ref_ts_box.append(out)
      assert int(np.sum(out[3].values)) >= max(3, 3 * (n_ts // 1000))

    def _chk_ts_pk(out):
      np.testing.assert_allclose(out[0].values, ref_ts_box[0][0].values, equal_nan=True, rtol=1e-9, atol=1e-12)
      np.testing.assert_allclose(out[1].values, ref_ts_box[0][1].values, rtol=1e-7, atol=1e-12)
      np.testing.assert_allclose(out[2].values, ref_ts_box[0][2].values, equal_nan=True, rtol=1e-9, atol=1e-12)
      np.testing.assert_array_equal(out[3].values, ref_ts_box[0][3].values)

    ts_arms = {
      "Parakeet (parakeet.pandas)": _pk_bench(
        lambda: timeseries_features_pandas(parakeet_s_d),
        repeats,
        check=_chk_ts_ref,
        ref_fn=lambda: timeseries_features_pandas(parakeet_s),
      ),
    }
    if has_pandas:
      ps = pd.Series(px, name="px")
      ts_arms["Parakeet (direct pd.Series)"] = _pk_bench(
        lambda: timeseries_features_pandas(ps),
        repeats,
        check=_chk_ts_pk,
      )

      def _eager_pd_ts():
        return (
          ps.rolling(20).mean(),
          ps.ewm(alpha=0.1, adjust=False).mean(),
          ps.pct_change(1),
          ps.isin([100.0, 105.0, 110.0]),
        )

      def _chk_ts_pd(out):
        np.testing.assert_allclose(out[0].to_numpy(), ref_ts_box[0][0].values, equal_nan=True, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(out[1].to_numpy(), ref_ts_box[0][1].values, rtol=1e-7, atol=1e-12)
        np.testing.assert_allclose(out[2].to_numpy(), ref_ts_box[0][2].values, equal_nan=True, rtol=1e-9, atol=1e-12)
        np.testing.assert_array_equal(out[3].to_numpy(), ref_ts_box[0][3].values)

      ts_arms["pandas (eager)"] = _bench(_eager_pd_ts, repeats, check=_chk_ts_pd)
  tbase.add_timeseries_baselines(ts_arms, px, ref_ts_box[0], device=device, threads=threads, repeats=repeats)
  workloads["timeseries_500k"] = {"label": f"Time-Series Rolling + EWM + Returns ({n_ts:,} rows)", "arms": ts_arms}

  # 6. EWM(span=19) mean/std + Expanding mean/max (500,000 rows)
  with par.options(backend=backend, num_threads=threads, device_threshold=1, device_fallback="error"):
    ref_ee_box: list = []

    def _chk_ee_ref(out):
      ref_ee_box.append(out)

    def _chk_ee_pk(out):
      for got, ref in zip(out, ref_ee_box[0]):
        np.testing.assert_allclose(got.values, ref.values, equal_nan=True, rtol=1e-7, atol=1e-10)

    ee_arms = {
      "Parakeet (parakeet.pandas)": _pk_bench(
        lambda: ewm_expanding_pandas(parakeet_s_d),
        repeats,
        check=_chk_ee_ref,
        ref_fn=lambda: ewm_expanding_pandas(parakeet_s),
      ),
    }
    if has_pandas:
      ee_arms["Parakeet (direct pd.Series)"] = _pk_bench(
        lambda: ewm_expanding_pandas(ps),
        repeats,
        check=_chk_ee_pk,
      )

      def _eager_pd_ee():
        ewm = ps.ewm(span=19, adjust=False)
        exp = ps.expanding()
        return ewm.mean(), ewm.std(bias=False), exp.mean(), exp.max()

      def _chk_ee_pd(out):
        for got, ref in zip(out, ref_ee_box[0]):
          np.testing.assert_allclose(got.to_numpy(), ref.values, equal_nan=True, rtol=1e-7, atol=1e-10)

      ee_arms["pandas (eager)"] = _bench(_eager_pd_ee, repeats, check=_chk_ee_pd)
  tbase.add_ewm_expanding_baselines(ee_arms, px, ref_ee_box[0], device=device, threads=threads, repeats=repeats)
  workloads["ewm_expanding_500k"] = {"label": f"EWM(span=19) Mean/Std + Expanding ({n_ts:,} rows)", "arms": ee_arms}

  # 7. Vectorized String .str Pipeline
  n_str = cfg["n_str"]
  vocab = [
    f"{pfx}_{i:04d}_code" for pfx in ("dept", "sales", "ops", "eng") for i in range(256)
  ]  # 1,024 distinct strings
  str_idx = rng.integers(0, len(vocab), size=n_str)
  vocab_bytes = [s.encode("utf-8") for s in vocab]
  flat_len = np.array([len(vocab_bytes[i]) for i in str_idx], dtype=np.int64)
  str_offs = np.empty(n_str + 1, dtype=np.int64)
  str_offs[0] = 0
  np.cumsum(flat_len, out=str_offs[1:])
  str_buf = np.frombuffer(b"".join(vocab_bytes[i] for i in str_idx), dtype=np.uint8).copy()
  parakeet_str = ppd.Series(par.RaggedArray(str_buf, str_offs), name="code")
  parakeet_str_d = _stage(parakeet_str)

  with par.options(backend=backend, num_threads=threads, device_threshold=1, device_fallback="error"):
    ref_str_box: list = []

    def _chk_str_ref(out):
      ref_str_box.append(out)
      np.testing.assert_array_equal(out[0].values, flat_len)

    def _chk_str_pk(out):
      np.testing.assert_array_equal(out[0].values, ref_str_box[0][0].values)
      np.testing.assert_array_equal(out[1].values, ref_str_box[0][1].values)
      np.testing.assert_array_equal(out[2].values, ref_str_box[0][2].values)
      np.testing.assert_array_equal(out[3].values.values, ref_str_box[0][3].values.values)

    str_arms = {
      "Parakeet (parakeet.pandas)": _pk_bench(
        lambda: string_ops_pandas(parakeet_str_d),
        repeats,
        check=_chk_str_ref,
        ref_fn=lambda: string_ops_pandas(parakeet_str),
      ),
    }
    if has_pandas:
      py_strs = [vocab[i] for i in str_idx]
      ps_obj = pd.Series(py_strs, name="code")

      def _chk_str_pd(out):
        np.testing.assert_array_equal(out[0].to_numpy(), ref_str_box[0][0].values)
        np.testing.assert_array_equal(out[1].to_numpy(), ref_str_box[0][1].values)
        np.testing.assert_array_equal(out[2].to_numpy(), ref_str_box[0][2].values)
        ref_up = ref_str_box[0][3].values
        expected_up = [bytes(ref_up[i]).decode("utf-8") for i in range(50)]
        assert out[3].iloc[:50].tolist() == expected_up

      def _eager_pd_str(ser):
        return ser.str.len(), ser.str.startswith("dept_"), ser.str.contains("04", regex=False), ser.str.upper()

      str_arms["pandas (eager, object str)"] = _bench(lambda: _eager_pd_str(ps_obj), repeats, check=_chk_str_pd)
      if has_pyarrow:
        ps_arrow = pd.Series(py_strs, name="code", dtype="string[pyarrow]")
        str_arms["Parakeet (direct pd.Series Arrow)"] = _pk_bench(
          lambda: string_ops_pandas(ps_arrow),
          repeats,
          check=_chk_str_pk,
        )
        str_arms["pandas (eager, pyarrow str)"] = _bench(lambda: _eager_pd_str(ps_arrow), repeats, check=_chk_str_pd)
  py_strs_all = [vocab[i] for i in str_idx]
  tbase.add_string_ops_baselines(str_arms, py_strs_all, ref_str_box[0], device=device, threads=threads, repeats=repeats)
  workloads["string_ops_200k"] = {"label": f"String .str Pipeline ({n_str:,} rows, 4 ops)", "arms": str_arms}

  # 8. Cleaning, Masking & Ranking (10% nulls)
  n_cln = cfg["n_cln"]
  cln_raw = rng.normal(0.0, 2.0, size=n_cln)
  cln_valid = rng.random(n_cln) > 0.10
  cln_valid[0] = False  # exercise leading null -> fillna(0.0)
  parakeet_cln = ppd.Series(pa_pk.MaskedArray(cln_raw, cln_valid), name="sig")
  parakeet_cln_d = _stage(parakeet_cln)

  with par.options(backend=backend, num_threads=threads, device_threshold=1, device_fallback="error"):
    ref_cln_box: list = []

    def _chk_cln_ref(out):
      ref_cln_box.append(out)

    def _chk_cln_pk(out):
      np.testing.assert_allclose(out[0].values, ref_cln_box[0][0].values, rtol=1e-12)
      np.testing.assert_array_equal(out[1].values, ref_cln_box[0][1].values)
      np.testing.assert_allclose(out[2].values, ref_cln_box[0][2].values, rtol=1e-12)

    cln_arms = {
      "Parakeet (parakeet.pandas)": _pk_bench(
        lambda: clean_rank_pandas(parakeet_cln_d),
        repeats,
        check=_chk_cln_ref,
        ref_fn=lambda: clean_rank_pandas(parakeet_cln),
      ),
    }
    if has_pandas:
      cln_nan = np.where(cln_valid, cln_raw, np.nan)
      ps_cln = pd.Series(cln_nan, name="sig")
      ps_cln_masked = pd.Series(pd.array(cln_raw, dtype="Float64"), name="sig")
      ps_cln_masked[~cln_valid] = pd.NA
      cln_arms["Parakeet (direct pd.Series Float64)"] = _pk_bench(
        lambda: clean_rank_pandas(ps_cln_masked),
        repeats,
        check=_chk_cln_pk,
      )

      def _eager_pd_cln():
        filled = ps_cln.ffill().fillna(0.0)
        clipped = filled.clip(lower=-3.0, upper=3.0)
        return clipped, clipped.between(-1.0, 1.0), clipped.rank()

      def _chk_cln_pd(out):
        np.testing.assert_allclose(out[0].to_numpy(), ref_cln_box[0][0].values, rtol=1e-12)
        np.testing.assert_array_equal(out[1].to_numpy(), ref_cln_box[0][1].values)
        np.testing.assert_allclose(out[2].to_numpy(), ref_cln_box[0][2].values, rtol=1e-12)

      cln_arms["pandas (eager)"] = _bench(_eager_pd_cln, repeats, check=_chk_cln_pd)
  tbase.add_clean_rank_baselines(
    cln_arms, cln_raw, cln_valid, ref_cln_box[0], device=device, threads=threads, repeats=repeats
  )
  workloads["clean_rank_200k"] = {
    "label": f"Clean + Clip + Between + Rank ({n_cln:,} rows, 10% nulls)",
    "arms": cln_arms,
  }

  # 9. Binning (cut) + GroupBy (500,000 rows, 10 bins)
  score = rng.uniform(0.0, 100.0, size=n_gb)
  edges = np.linspace(0.0, 100.0, 11)
  parakeet_cut_df = ppd.DataFrame.from_dict({"score": score, "salary": salary})
  parakeet_cut_df_d = _stage(parakeet_cut_df)
  edges_d = _stage(edges)

  with par.options(backend=backend, num_threads=threads, device_threshold=1, device_fallback="error"):
    ref_cut_box: list = []

    def _chk_cut_ref(df):
      ref_cut_box.append(df)

    def _chk_cut_pk(df):
      np.testing.assert_allclose(df["avg_sal"].values, ref_cut_box[0]["avg_sal"].values, rtol=1e-9)
      np.testing.assert_array_equal(df["n"].values, ref_cut_box[0]["n"].values)

    cut_arms = {
      "Parakeet (parakeet.pandas)": _pk_bench(
        lambda: cut_groupby_pandas(parakeet_cut_df_d, edges_d),
        repeats,
        check=_chk_cut_ref,
        ref_fn=lambda: cut_groupby_pandas(parakeet_cut_df, edges),
      ),
    }
    if has_pandas:
      pdf_cut = pd.DataFrame({"score": score, "salary": salary})
      cut_arms["Parakeet (direct pd.DataFrame)"] = _pk_bench(
        lambda: cut_groupby_pandas(pdf_cut, edges),
        repeats,
        check=_chk_cut_pk,
      )

      def _eager_pd_cut():
        b = pd.cut(pdf_cut["score"], edges, labels=False)
        return pdf_cut.groupby(b)["salary"].agg(["mean", "count"])

      def _chk_cut_pd(df):
        np.testing.assert_allclose(df["mean"].to_numpy(), ref_cut_box[0]["avg_sal"].values, rtol=1e-9)
        np.testing.assert_array_equal(df["count"].to_numpy(), ref_cut_box[0]["n"].values)

      cut_arms["pandas (eager)"] = _bench(_eager_pd_cut, repeats, check=_chk_cut_pd)
  tbase.add_cut_groupby_baselines(
    cut_arms, score, salary, edges, ref_cut_box[0], device=device, threads=threads, repeats=repeats
  )
  workloads["cut_groupby_500k"] = {"label": f"cut Binning + GroupBy ({n_gb:,} rows, 10 bins)", "arms": cut_arms}

  # 10. Object-Oriented @par.record Portfolio Valuation
  n_port = cfg["n_port"]
  shares = rng.uniform(-500.0, 500.0, size=n_port)
  entry_px = rng.uniform(10.0, 400.0, size=n_port)
  live_px = entry_px * rng.uniform(0.92, 1.08, size=n_port)
  shares_d, entry_px_d, live_px_d = _stage((shares, entry_px, live_px))
  ref_port = portfolio_eval_python(shares, entry_px, live_px, 0.0005, 1.05)

  def _chk_port(out):
    np.testing.assert_allclose(out[0], ref_port[0], rtol=1e-9)
    np.testing.assert_allclose(out[1], ref_port[1], rtol=1e-9)

  with par.options(backend=backend, num_threads=threads, device_threshold=1, device_fallback="error"):
    port_arms = {
      "Parakeet (@par.record class)": _pk_bench(
        lambda: portfolio_eval_record(shares_d, entry_px_d, live_px_d, 0.0005, 1.05),
        repeats,
        check=_chk_port,
        ref_fn=lambda: portfolio_eval_record(shares, entry_px, live_px, 0.0005, 1.05),
      ),
      "Parakeet (Python @dataclass)": _pk_bench(
        lambda: portfolio_eval_dataclass(shares_d, entry_px_d, live_px_d, 0.0005, 1.05),
        repeats,
        check=_chk_port,
        ref_fn=lambda: portfolio_eval_dataclass(shares, entry_px, live_px, 0.0005, 1.05),
      ),
      "Python class + NumPy (eager)": _bench(
        lambda: portfolio_eval_python(shares, entry_px, live_px, 0.0005, 1.05),
        repeats,
        check=_chk_port,
      ),
    }
  tbase.add_portfolio_baselines(
    port_arms, shares, entry_px, live_px, 0.0005, 1.05, ref_port, device=device, threads=threads, repeats=repeats
  )
  workloads["record_portfolio_500k"] = {
    "label": f"@par.record Portfolio Class ({n_port:,} positions)",
    "arms": port_arms,
  }

  # 11. Idiomatic Pythonic GC-content
  n_dna = cfg["n_dna"]
  bases = np.frombuffer(b"ACGT", dtype=np.uint8)
  seq = bases[rng.integers(0, 4, size=n_dna)]
  seq_d = _stage(seq)
  ref_gc = float(np.mean((seq == ord("G")) | (seq == ord("C"))))
  _chk_gc = lambda v: np.testing.assert_allclose(v, ref_gc, rtol=1e-9)  # noqa: E731

  with par.options(backend=backend, num_threads=threads, device_threshold=1, device_fallback="error"):
    gc_arms = {
      "Parakeet (set comprehension)": _pk_bench(
        lambda: gc_content_set(seq_d), repeats, check=_chk_gc, ref_fn=lambda: gc_content_set(seq)
      ),
      "Parakeet (Alphabet LUT)": _pk_bench(
        lambda: gc_content_alphabet(seq_d), repeats, check=_chk_gc, ref_fn=lambda: gc_content_alphabet(seq)
      ),
      "Parakeet (loop)": _pk_bench(
        lambda: gc_content_loop(seq_d), repeats, check=_chk_gc, ref_fn=lambda: gc_content_loop(seq)
      ),
      "NumPy (broadcast)": _bench(lambda: float(np.mean((seq == ord("G")) | (seq == ord("C")))), repeats),
    }
  tbase.add_gc_content_baselines(gc_arms, seq, ref_gc, device=device, threads=threads, repeats=repeats)
  workloads["gc_content_10m"] = {"label": f"Idiomatic GC-Content ({n_dna:,} DNA bases)", "arms": gc_arms}

  if has_pandas:
    frame = pd.DataFrame({"salary": salary, "dept": dept, "active": active})
    minimum = 120_000.0

    def native_query():
      return (
        frame.query("salary >= @minimum and active", local_dict={"minimum": minimum})
        .eval("salary * (dept + 1)")
        .to_numpy()
      )

    expected = native_query()
    n_ind = cfg["n_ind"]
    region_ind = (region % 3).astype(np.int8) if n_ind == n_gb else rng.integers(0, 3, size=n_ind, dtype=np.int8)
    frame_labels = pd.DataFrame(
      {"region": pd.Categorical.from_codes(region_ind, categories=["east", "west", "central"])}
    )

    def native_dummies():
      columns = pd.get_dummies(frame_labels)
      return tuple(columns["region_" + k].to_numpy() for k in ("east", "west", "central"))

    indicators = native_dummies()
    with par.options(backend=backend, num_threads=threads, device_threshold=1, device_fallback="error"):
      keys = np.arange(cfg["n_align"], dtype=np.int64)
      left_idx = rng.permutation(keys * 2)
      right_idx = rng.permutation(keys + (cfg["n_align"] // 4))
      left_vals = rng.normal(size=len(keys))
      right_vals = rng.normal(size=len(keys))
      left = pd.Series(left_vals, index=left_idx, name="reading")
      right = pd.Series(right_vals, index=right_idx, name="reading")
      aligned = left - right

      def check_aligned(actual):
        np.testing.assert_array_equal(actual[0], aligned.index)
        np.testing.assert_allclose(actual[1], aligned.values, equal_nan=True)

      left_ppd = ppd.from_pandas(left)
      right_ppd = ppd.from_pandas(right)
      left_ppd_d = _stage(left_ppd)
      right_ppd_d = _stage(right_ppd)
      workloads["index_alignment"] = {
        "label": f"Outer alignment of shuffled Series ({cfg['n_align']:,} rows per side)",
        "arms": {
          "Parakeet (parakeet.pandas)": _pk_bench(
            lambda: aligned_difference(left_ppd_d, right_ppd_d),
            repeats,
            check=check_aligned,
            ref_fn=lambda: aligned_difference(left_ppd, right_ppd),
          ),
          "Parakeet (native pandas inputs)": _pk_bench(
            lambda: aligned_difference(left, right), repeats, check=check_aligned
          ),
          "pandas (eager)": _bench(lambda: left - right, repeats),
        },
      }
      short_vals = rng.standard_normal(cfg["n_short"])
      long_vals = rng.standard_normal(cfg["n_long"])
      short = pd.Series(short_vals, name="x")
      long = pd.Series(long_vals, name="x")
      expected_range = (short - long).to_numpy()

      def check_ranges(actual):
        np.testing.assert_allclose(actual, expected_range, equal_nan=True)

      short_ppd = ppd.from_pandas(short)
      long_ppd = ppd.from_pandas(long)
      short_ppd_d = _stage(short_ppd)
      long_ppd_d = _stage(long_ppd)
      workloads["range_alignment"] = {
        "label": f"Outer alignment of default ranges ({cfg['n_short']:,} and {cfg['n_long']:,} rows)",
        "arms": {
          "Parakeet (parakeet.pandas)": _pk_bench(
            lambda: range_difference(short_ppd_d, long_ppd_d),
            repeats,
            check=check_ranges,
            ref_fn=lambda: range_difference(short_ppd, long_ppd),
          ),
          "Parakeet (native pandas inputs)": _pk_bench(
            lambda: range_difference(short, long), repeats, check=check_ranges
          ),
          "pandas (eager)": _bench(lambda: short - long, repeats),
        },
      }
      frame_ppd = ppd.from_pandas(frame)
      frame_ppd_d = _stage(frame_ppd)
      workloads["query_eval"] = {
        "label": f"Static query and column arithmetic ({n_gb:,} rows)",
        "arms": {
          "Parakeet (parakeet.pandas)": _pk_bench(
            lambda: query_and_evaluate(frame_ppd_d, minimum),
            repeats,
            check=lambda out: np.testing.assert_allclose(out, expected),
            ref_fn=lambda: query_and_evaluate(frame_ppd, minimum),
          ),
          "Parakeet (native pandas input)": _pk_bench(
            lambda: query_and_evaluate(frame, minimum),
            repeats,
            check=lambda out: np.testing.assert_allclose(out, expected),
          ),
          "pandas (eager)": _bench(native_query, repeats),
        },
      }
      frame_labels_ppd = ppd.from_pandas(frame_labels)
      frame_labels_ppd_d = _stage(frame_labels_ppd)
      workloads["indicator_columns"] = {
        "label": f"Dictionary-encoded indicator columns ({n_ind:,} rows)",
        "arms": {
          "Parakeet (parakeet.pandas)": _pk_bench(
            lambda: indicator_frame(frame_labels_ppd_d),
            repeats,
            check=lambda out: np.testing.assert_array_equal(out, indicators),
            ref_fn=lambda: indicator_frame(frame_labels_ppd),
          ),
          "Parakeet (native categorical input)": _pk_bench(
            lambda: indicator_frame(frame_labels),
            repeats,
            check=lambda out: np.testing.assert_array_equal(out, indicators),
          ),
          "pandas (eager)": _bench(native_dummies, repeats),
        },
      }
    tbase.add_alignment_query_indicator_baselines(
      workloads,
      left_vals=left_vals,
      left_idx=left_idx,
      right_vals=right_vals,
      right_idx=right_idx,
      expected_aligned_idx=aligned.index.to_numpy(),
      expected_aligned_vals=aligned.to_numpy(),
      short_vals=short_vals,
      long_vals=long_vals,
      expected_range=expected_range,
      salary=salary,
      dept=dept,
      active=active,
      minimum=minimum,
      expected_query=expected,
      region_codes=region_ind,
      expected_indicators=indicators,
      device=device,
      threads=threads,
      repeats=repeats,
    )
  for workload in workloads.values():
    workload["arms"] = {name: arm for name, arm in workload["arms"].items() if arm is not None}
  return {
    "device": device,
    "machine": cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    if cuda
    else f"{platform.machine()} / {platform.system()} ({os.cpu_count()} cores)",
    "threads": threads,
    "python": platform.python_version(),
    "numpy": np.__version__,
    "pandas": pd.__version__ if has_pandas else None,
    "parakeet": par.__version__,
    "repeats": repeats,
    "workloads": workloads,
  }


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
  ap.add_argument("--repeats", type=int, default=11)
  ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
  ap.add_argument("--scale", choices=tuple(SCALE_CONFIGS), default="default")
  ap.add_argument("--json", default=None)
  args = ap.parse_args()

  report = run_all(threads=args.threads, repeats=args.repeats, device=args.device, scale=args.scale)
  print(
    f"\nMachine: {report['machine']} | threads={report['threads']} | "
    f"Parakeet {report['parakeet']} | pandas={report['pandas']}\n"
  )
  for _key, w in report["workloads"].items():
    print(f"=== {w['label']} ===")
    for name, st in sorted(w["arms"].items(), key=lambda kv: kv[1].get("median_ms", float("inf"))):
      if "error" in st:
        print(f"  FAILED {name}: {st['error']}")
        continue
      print(
        f"  {name:35s}: median={st['median_ms']:8.3f} ms   IQR={st['iqr_ms']:6.3f} ms   first_call={st['first_call_s']:.3f}s"
      )
  if args.json:
    p = pathlib.Path(args.json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote JSON -> {p}")

  return int(any("error" in arm for work in report["workloads"].values() for arm in work["arms"].values()))


if __name__ == "__main__":
  raise SystemExit(main())
