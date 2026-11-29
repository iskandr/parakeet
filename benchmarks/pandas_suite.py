"""Tabular / pandas and Pythonic-idiom benchmark suite for Parakeet.

Compares idiomatic Parakeet ``@par.jit`` pipelines (taking real ``pandas.DataFrame``
and ``pandas.Series`` objects directly via ``parakeet.pandas`` / ``parakeet.arrow``)
against eager ``pandas`` and ``NumPy`` across four realistic workloads:

1. Filter + GroupBy multi-agg (500,000 rows, 64 groups: fused single-pass ``IndexScatter``)
2. Keyed Left Join + Sort + Top-K (200,000 rows, 1,024 dim rows, with string payload)
3. Time-series feature pipeline: rolling mean + EWM + pct_change + isin (500,000 rows)
4. Idiomatic Pythonic GC-content & sequence filter (``ch in {"G", "C"}`` vs. ``par.Alphabet``)

Run::

    python -m benchmarks.pandas_suite --threads 10 --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import time

import numpy as np

import parakeet as par
import parakeet.pandas as ppd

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
# 2. Keyed Left Join + Sort + Top-K (including RaggedArray string payload)
# ---------------------------------------------------------------------------


@par.jit
def join_sort_topk_pandas(orders, depts):
  merged = orders.merge(depts, on="dept", how="left")
  enriched = merged.assign(total=merged["salary"] + merged["bonus"].fillna(0.0))
  return enriched.nlargest(50, "total")


# ---------------------------------------------------------------------------
# 3. Time-series feature pipeline (rolling + EWM parallel scan + pct_change + isin)
# ---------------------------------------------------------------------------


@par.jit
def timeseries_features_pandas(s):
  r_mean = s.rolling(20).mean()
  ema = s.ewm(alpha=0.1).mean()
  ret = s.pct_change(1)
  flag = s.isin({100.0, 105.0, 110.0})
  return r_mean, ema, ret, flag


# ---------------------------------------------------------------------------
# 4. Idiomatic Pythonic GC-content (set literal vs. Alphabet vs. NumPy)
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


def _bench(fn, repeats: int = 11, warmup: int = 2, *, check=None) -> dict:
  t0 = time.perf_counter()
  first_out = fn()
  first_call_s = time.perf_counter() - t0
  if check is not None:
    check(first_out)
  for _ in range(max(0, warmup - 1)):
    fn()
  samples = []
  for _ in range(repeats):
    t0 = time.perf_counter()
    fn()
    samples.append((time.perf_counter() - t0) * 1e3)
  arr = np.asarray(samples, dtype=np.float64)
  q25, med, q75 = np.percentile(arr, [25, 50, 75])
  return {
    "first_call_s": round(float(first_call_s), 4),
    "median_ms": round(float(med), 4),
    "iqr_ms": round(float(q75 - q25), 4),
    "samples_ms": [round(float(x), 4) for x in samples],
  }


def run_all(threads: int | None = None, repeats: int = 11) -> dict:
  threads = threads or os.cpu_count() or 4
  rng = np.random.default_rng(42)
  workloads: dict[str, dict] = {}
  try:
    import pandas as pd

    has_pandas = True
  except ImportError:
    pd = None
    has_pandas = False

  # 1. Filter + GroupBy multi-agg (500,000 rows, 64 groups)
  n_gb = 500_000
  dept = rng.integers(0, 64, size=n_gb, dtype=np.int64)
  salary = rng.uniform(40_000.0, 200_000.0, size=n_gb)
  active = rng.random(n_gb) > 0.25
  pk_df = ppd.DataFrame.from_dict({"dept": dept, "salary": salary, "active": active})

  with par.options(backend="threads", num_threads=threads):
    ref_gb_box: list[tuple] = []

    def _chk_pk_gb(df):
      np.testing.assert_allclose(df["total"].values, ref_gb_box[0][0], rtol=1e-9)
      np.testing.assert_allclose(df["avg"].values, ref_gb_box[0][1], rtol=1e-9)
      np.testing.assert_allclose(df["sd"].values, ref_gb_box[0][2], rtol=1e-7)
      np.testing.assert_array_equal(df["n"].values, ref_gb_box[0][3])

    gb_arms = {
      "Parakeet (NumPy + scatter)": _bench(
        lambda: groupby_agg_numpy(dept, salary, active),
        repeats,
        check=lambda out: ref_gb_box.append(out),
      ),
      "Parakeet (pandas, dense keys)": _bench(
        lambda: groupby_agg_pandas(pk_df),
        repeats,
        check=_chk_pk_gb,
      ),
      "Parakeet (pandas, dynamic keys)": _bench(
        lambda: groupby_agg_pandas_dynamic(pk_df),
        repeats,
        check=_chk_pk_gb,
      ),
    }
    if has_pandas:
      pdf_gb = pd.DataFrame({"dept": dept, "salary": salary, "active": active})
      gb_arms["Parakeet (direct pd.DataFrame)"] = _bench(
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
  workloads["groupby_500k"] = {"label": "Filter + GroupBy 4-Agg (500k rows, 64 groups)", "arms": gb_arms}

  # 2. Keyed Left Join + Sort + Top-K (200,000 rows, 1,024 dim rows)
  n_ord = 200_000
  ord_dept = rng.integers(0, 1024, size=n_ord, dtype=np.int64)
  ord_sal = rng.uniform(10.0, 1000.0, size=n_ord)
  dim_dept = np.arange(1024, dtype=np.int64)
  dim_bonus = rng.uniform(5.0, 200.0, size=1024)
  dim_labels = par.RaggedArray.from_sequences([np.frombuffer(f"dept_{i:04d}".encode(), np.uint8) for i in range(1024)])
  pk_ord = ppd.DataFrame.from_dict({"dept": ord_dept, "salary": ord_sal})
  pk_dim = ppd.DataFrame.from_dict({"dept": dim_dept, "bonus": dim_bonus, "label": dim_labels})

  def _decode_labels(col) -> list[str]:
    v = col.values
    if hasattr(v, "valid"):
      assert np.all(v.valid)
      v = v.data
    return [bytes(v[i]).decode("utf-8") for i in range(len(v))]

  with par.options(backend="threads", num_threads=threads):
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
      "Parakeet (parakeet.pandas)": _bench(
        lambda: join_sort_topk_pandas(pk_ord, pk_dim),
        repeats,
        check=_chk_join_ref,
      ),
    }
    if has_pandas:
      pdf_ord = pd.DataFrame({"dept": ord_dept, "salary": ord_sal})
      pdf_dim = pd.DataFrame({"dept": dim_dept, "bonus": dim_bonus, "label": [f"dept_{i:04d}" for i in range(1024)]})
      join_arms["Parakeet (direct pd.DataFrame)"] = _bench(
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
  workloads["join_topk_200k"] = {"label": "Left Join + Sort + Top-50 (200k rows, string col)", "arms": join_arms}

  # 3. Time-series pipeline (500,000 rows)
  n_ts = 500_000
  px = 100.0 + np.cumsum(rng.standard_normal(n_ts) * 0.25)
  # Plant exact values so isin({100.0, 105.0, 110.0}) exercises both True and False paths
  px[0::1000] = 100.0
  px[1::1000] = 105.0
  px[2::1000] = 110.0
  pk_s = ppd.Series(px, name="px")

  with par.options(backend="threads", num_threads=threads):
    ref_ts_box: list = []

    def _chk_ts_ref(out):
      ref_ts_box.append(out)
      assert int(np.sum(out[3].values)) >= 1500

    def _chk_ts_pk(out):
      np.testing.assert_allclose(out[0].values, ref_ts_box[0][0].values, equal_nan=True, rtol=1e-9, atol=1e-12)
      np.testing.assert_allclose(out[1].values, ref_ts_box[0][1].values, rtol=1e-7, atol=1e-12)
      np.testing.assert_allclose(out[2].values, ref_ts_box[0][2].values, equal_nan=True, rtol=1e-9, atol=1e-12)
      np.testing.assert_array_equal(out[3].values, ref_ts_box[0][3].values)

    ts_arms = {
      "Parakeet (parakeet.pandas)": _bench(
        lambda: timeseries_features_pandas(pk_s),
        repeats,
        check=_chk_ts_ref,
      ),
    }
    if has_pandas:
      ps = pd.Series(px, name="px")
      ts_arms["Parakeet (direct pd.Series)"] = _bench(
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
  workloads["timeseries_500k"] = {"label": "Time-Series Rolling + EWM + Returns (500k rows)", "arms": ts_arms}

  # 4. Idiomatic Pythonic GC-content (10,000,000 bases)
  n_dna = 10_000_000
  bases = np.frombuffer(b"ACGT", dtype=np.uint8)
  seq = bases[rng.integers(0, 4, size=n_dna)]
  ref_gc = float(np.mean((seq == ord("G")) | (seq == ord("C"))))
  _chk_gc = lambda v: np.testing.assert_allclose(v, ref_gc, rtol=1e-9)  # noqa: E731

  with par.options(backend="threads", num_threads=threads):
    gc_arms = {
      "Parakeet (set comprehension)": _bench(lambda: gc_content_set(seq), repeats, check=_chk_gc),
      "Parakeet (Alphabet LUT)": _bench(lambda: gc_content_alphabet(seq), repeats, check=_chk_gc),
      "Parakeet (loop, 1T)": _bench(lambda: gc_content_loop(seq), repeats, check=_chk_gc),
      "NumPy (broadcast)": _bench(lambda: float(np.mean((seq == ord("G")) | (seq == ord("C")))), repeats),
    }
  workloads["gc_content_10m"] = {"label": "Idiomatic GC-Content (10M DNA bases)", "arms": gc_arms}

  return {
    "machine": f"{platform.machine()} / {platform.system()} ({os.cpu_count()} cores)",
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
  ap.add_argument("--json", default=None)
  args = ap.parse_args()

  report = run_all(threads=args.threads, repeats=args.repeats)
  print(
    f"\nMachine: {report['machine']} | threads={report['threads']} | "
    f"Parakeet {report['parakeet']} | pandas={report['pandas']}\n"
  )
  for _key, w in report["workloads"].items():
    print(f"=== {w['label']} ===")
    for name, st in sorted(w["arms"].items(), key=lambda kv: kv[1]["median_ms"]):
      print(
        f"  {name:32s}: median={st['median_ms']:8.3f} ms   IQR={st['iqr_ms']:6.3f} ms   first_call={st['first_call_s']:.3f}s"
      )
  if args.json:
    p = pathlib.Path(args.json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote JSON -> {p}")


if __name__ == "__main__":
  main()
