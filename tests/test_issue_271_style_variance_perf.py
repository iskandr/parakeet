"""Regression tests for Issue #271 style-variance performance cliffs.

Covers structural IR / schedule parity (CPU & simulated CUDA) and exact
numerical parity across backends for:

1. ``array.causal``: ``causal_attention_par`` unwraps single-use ``bt`` transpose
   and hits the same CPU BLAS-tiled ``flash_monoid`` path as ``helpers``/``numpy``.
2. ``scientific.nbody_4096``: ``nbody_numpy`` & ``nbody_comp`` fuse the pairwise
   ``r2`` producer into the small-axis force reduction (zero O(N^2) / workspace
   temporaries on CPU, warp-parallel 3-fold reduction on CUDA).
3. ``diverse.logreg_suite_gpu``: backward scalar DCE removes dead Python loop-var
   phi cycles before ``loop_lift`` (lifting the ``j`` feature update into one
   parallel ``IndexMap``) and GPU split-reduction expands small-chunk slice-sum
   loops from ``M`` to ``M * S`` parallel threads with bounded scratch memory.
4. ``diverse.sinkhorn_suite_gpu``: symbolic world simplification proves online-LSE
   equivalence for ``sinkhorn_online_par`` and loop unswitching exposes it to
   warp-parallel GPU reduction while preserving O(N + M) memory.
5. ``pandas.groupby_500k``: O(N) bounded-range dense integer factorization avoids
   O(N log N) sorting for dynamic integer keys, ``GroupBy.agg`` / ``SeriesGroupBy.agg``
   deduplicate ``sum``/``count`` scatters, and ``from_pandas`` uses a zero-copy
   NumPy fast path for plain numeric/bool DataFrames.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

import parakeet as par
import parakeet.pandas as ppd
from parakeet.arrow import MaskedArray
from parakeet.backends import blas as _blas
from parakeet.transforms import tiling


def _kernel_sources(art) -> list[str]:
  return [k if isinstance(k, str) else getattr(k, "source", str(k)) for k in (art.kernels or ())]


# ---------------------------------------------------------------------------
# 1. array.causal — causal_attention_par CPU BLAS-tiled parity
# ---------------------------------------------------------------------------


def test_causal_attention_par_matches_helpers_cpu_blas_and_no_bt():
  from examples.algebraic_gallery import (
    causal_attention_helpers,
    causal_attention_numpy,
    causal_attention_par,
  )

  rng = np.random.default_rng(2711)
  q = rng.standard_normal((2, 4, 64, 32)).astype(np.float32) * np.float32(0.2)
  k = rng.standard_normal((2, 4, 64, 32)).astype(np.float32) * np.float32(0.2)
  v = rng.standard_normal((2, 4, 64, 32)).astype(np.float32) * np.float32(0.2)
  ref = causal_attention_numpy(q, k, v, _backend="python")

  for backend in ("c", "multicore"):
    with par.options(backend=backend, verify=True, blas=True):
      for fn in (causal_attention_helpers, causal_attention_numpy, causal_attention_par):
        out = fn(q, k, v)
        np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)

  with par.options(backend="multicore", verify=True, blas=True):
    art_par = par.specialize(causal_attention_par, (q, k, v), backend="multicore")
    art_hlp = par.specialize(causal_attention_helpers, (q, k, v), backend="multicore")
    assert "bt_" not in str(art_par.ir), "causal_attention_par should unwrap transposed V buffer"
    if _blas.available():
      assert "parakeet_gemm(" in art_hlp.source
      assert "parakeet_gemm(" in art_par.source

  # Also verify correctness when BLAS is disabled (scalar flash_monoid fallback still unwraps bt)
  with par.options(backend="multicore", verify=True, blas=False):
    art_noblas = par.specialize(causal_attention_par, (q, k, v), backend="multicore")
    assert "bt_" not in str(art_noblas.ir)
    np.testing.assert_allclose(causal_attention_par(q, k, v), ref, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. scientific.nbody_4096 — small-axis producer-consumer reduction fusion
# ---------------------------------------------------------------------------


def test_nbody_numpy_and_comp_eliminate_temporaries_and_match_par_schedule(monkeypatch):
  from benchmarks.scientific_suite import nbody_comp, nbody_numpy, nbody_par

  rng = np.random.default_rng(2712)
  pos = rng.standard_normal((64, 3)).astype(np.float32)
  mass = rng.uniform(0.1, 2.0, size=64).astype(np.float32)
  eps2 = np.float32(1e-4)
  ref = nbody_numpy(pos, mass, eps2, _backend="python")

  for backend in ("c", "multicore"):
    with par.options(backend=backend, verify=True):
      for fn in (nbody_par, nbody_comp, nbody_numpy):
        np.testing.assert_allclose(fn(pos, mass, eps2), ref, rtol=1e-4, atol=1e-4)

  # CPU structural parity: single output allocation only (no O(N^2) or per-row workspace alloc)
  with par.options(backend="multicore", verify=True):
    for fn in (nbody_par, nbody_comp, nbody_numpy):
      art = par.specialize(fn, (pos, mass, eps2), backend="multicore")
      alloc_lines = [line.strip() for line in str(art.ir).splitlines() if "alloc(" in line]
      assert len(alloc_lines) == 1, f"{fn.__name__} allocated extra intermediates: {alloc_lines}"

  # CUDA structural parity: no workspace_tile strip-mining, uses warp-parallel parakeet_shfl_down
  if sys.platform != "win32":
    monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
    pos_big = rng.standard_normal((512, 3)).astype(np.float32)
    mass_big = rng.uniform(0.1, 2.0, size=512).astype(np.float32)
    with par.options(verify=True):
      for fn in (nbody_par, nbody_comp, nbody_numpy):
        art = par.specialize(fn, (pos_big, mass_big, eps2), backend="cuda")
        assert "workspace_tile" not in str(art.ir), f"{fn.__name__} fell back to workspace_tile on CUDA"
        srcs = _kernel_sources(art)
        assert any("parakeet_wid" in s and "parakeet_shfl_down" in s for s in srcs), (
          f"{fn.__name__} missed warp-parallel CUDA kernel"
        )


def test_nbody_dim_guards_across_dimensions():
  from benchmarks.scientific_suite import nbody_comp, nbody_numpy

  rng = np.random.default_rng(2713)
  eps2 = np.float32(1e-4)
  with par.options(backend="multicore", verify=True):
    for d in (2, 3, 4, 12):
      pos = rng.standard_normal((32, d)).astype(np.float32)
      mass = rng.uniform(0.1, 2.0, size=32).astype(np.float32)
      ref = nbody_numpy(pos, mass, eps2, _backend="python")
      np.testing.assert_allclose(nbody_numpy(pos, mass, eps2), ref, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(nbody_comp(pos, mass, eps2), ref, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. diverse.logreg_suite_gpu — DCE loop lifting + GPU split-reduction
# ---------------------------------------------------------------------------


def test_logreg_fused_par_lifts_feature_update_and_gpu_splits_chunks(monkeypatch):
  from examples.diverse_algorithms import logreg_train_fused_par, logreg_train_manual

  rng = np.random.default_rng(2714)
  X = rng.standard_normal((1024, 32)).astype(np.float64)
  y = (rng.random(1024) > 0.5).astype(np.float64)

  for backend in ("c", "multicore"):
    with par.options(backend=backend, verify=True):
      w_ref, b_ref = logreg_train_manual(X, y, 0.5, 1e-3, 10)
      w_fp, b_fp = logreg_train_fused_par(X, y, 0.5, 1e-3, 10)
      np.testing.assert_allclose(w_fp, w_ref, rtol=1e-10, atol=1e-11)
      np.testing.assert_allclose(b_fp, b_ref, rtol=1e-10, atol=1e-11)

  # Execute the GPU split-reduction IR on CPU to verify exact numerical semantics
  orig = tiling._try_gpu_split_slice_accum_map
  triggered = [0]

  def _force_split(s, owner, target, facts):
    res = orig(s, owner, SimpleNamespace(is_gpu=True), facts)
    if res is not None:
      triggered[0] += 1
    return res

  monkeypatch.setattr(tiling, "_try_gpu_split_slice_accum_map", _force_split)

  @par.jit
  def _fresh_fused(X_in, y_in, lr, lam, n_steps):
    return logreg_train_fused_par(X_in, y_in, lr, lam, n_steps)

  with par.options(backend="multicore", verify=True):
    w_ref, b_ref = logreg_train_manual(X, y, 0.5, 1e-3, 10)
    w_sp, b_sp = _fresh_fused(X, y, 0.5, 1e-3, 10)
    assert triggered[0] > 0
    np.testing.assert_allclose(w_sp, w_ref, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(b_sp, b_ref, rtol=1e-10, atol=1e-11)
  monkeypatch.setattr(tiling, "_try_gpu_split_slice_accum_map", orig)

  # Simulated CUDA structural checks: no per-feature host loop launching reductions,
  # and chunk loop is split across gsp_s sub-chunks bounded to <= 16 MB scratch.
  if sys.platform != "win32":
    monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
    with par.options(verify=True):
      art = par.specialize(logreg_train_fused_par, (X, y, 0.5, 1e-3, 50), backend="cuda")
      ir_str = str(art.ir)
      assert "gsp_s_" in ir_str, "expected GPU sub-chunk split factor on 64-chunk slice-sum loop"
      assert "16777216" in ir_str, "expected bounded 16 MB scratch budget"
      assert any("parakeet_shfl_bcast(" in src[src.rfind('extern "C"') :] for src in _kernel_sources(art))
      # Feature update `for j in range(d)` must be lifted to a parallel[map] over X_n1, not a host loop of reduces
      assert ir_str.count("parallel[reduce]") == 1, "only gb reduction should remain as parallel[reduce]"


# ---------------------------------------------------------------------------
# 4. diverse.sinkhorn_suite_gpu — online-LSE lifting + warp-parallel CUDA
# ---------------------------------------------------------------------------


def test_sinkhorn_online_par_lifts_to_warp_parallel_cuda_and_stays_o_n_mem(monkeypatch):
  from examples.diverse_algorithms import sinkhorn_online_par, sinkhorn_precomp_numpy

  rng = np.random.default_rng(2715)
  x = rng.standard_normal((64, 3)).astype(np.float32)
  y = rng.standard_normal((64, 3)).astype(np.float32)
  ref_f, ref_g = sinkhorn_precomp_numpy(x, y, 0.1, 10, _backend="python")

  for backend in ("c", "multicore"):
    with par.options(backend=backend, verify=True):
      f, g = sinkhorn_online_par(x, y, 0.1, 10)
      np.testing.assert_allclose(f, ref_f, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(g, ref_g, rtol=1e-4, atol=1e-4)

  if sys.platform != "win32":
    monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
    x_big = rng.standard_normal((1024, 3)).astype(np.float32)
    y_big = rng.standard_normal((1024, 3)).astype(np.float32)
    with par.options(verify=True):
      art = par.specialize(sinkhorn_online_par, (x_big, y_big, 0.1, 20), backend="cuda")
      srcs = _kernel_sources(art)
      warp_kernels = [s for s in srcs if "parakeet_wid" in s and "parakeet_shfl_down" in s]
      assert len(warp_kernels) >= 2, "both _update_f and _update_g should emit warp-parallel online-LSE kernels"
      # Verify O(N + M) memory contract: no N * M allocation
      ir_str = str(art.ir)
      assert "(x_n0_3 * y_n0_8)" not in ir_str and "(y_n0_8 * x_n0_3)" not in ir_str


# ---------------------------------------------------------------------------
# 5. pandas.groupby_500k — dense int factorization, scatter memoization, fast ingest
# ---------------------------------------------------------------------------


def test_pandas_groupby_dense_factorize_and_scatter_dedup(monkeypatch):
  from benchmarks.pandas_suite import (
    groupby_agg_numpy,
    groupby_agg_pandas,
    groupby_agg_pandas_dynamic,
    groupby_series_agg_pandas,
    multikey_groupby_pandas,
  )

  rng = np.random.default_rng(2716)
  n = 10_000
  dept = rng.integers(0, 64, size=n, dtype=np.int64)
  region = rng.integers(0, 8, size=n, dtype=np.int64)
  salary = rng.uniform(40_000.0, 200_000.0, size=n)
  active = rng.random(n) > 0.25
  parakeet_df = ppd.DataFrame.from_dict({"dept": dept, "salary": salary, "active": active})
  parakeet_mk = ppd.DataFrame.from_dict({"dept": dept, "region": region, "salary": salary})

  for backend in ("c", "multicore"):
    with par.options(backend=backend, verify=True):
      ref = groupby_agg_numpy(dept, salary, active)
      for fn, cols in (
        (groupby_agg_pandas, ("total", "avg", "sd", "n")),
        (groupby_series_agg_pandas, ("sum", "mean", "std", "count")),
        (groupby_agg_pandas_dynamic, ("total", "avg", "sd", "n")),
      ):
        out = fn(parakeet_df)
        np.testing.assert_allclose(out[cols[0]].values, ref[0], rtol=1e-9)
        np.testing.assert_allclose(out[cols[1]].values, ref[1], rtol=1e-9)
        np.testing.assert_allclose(out[cols[2]].values, ref[2], rtol=1e-7)
        np.testing.assert_array_equal(out[cols[3]].values, ref[3])
      mk_out = multikey_groupby_pandas(parakeet_mk)
      assert len(mk_out) == 512

  # Edge cases for _factorize_int_array: negative keys, gaps, huge sparse keys (>65536), empty, MaskedArray
  @par.jit
  def _dyn_sum(df):
    return df.groupby("k").agg({"s": ("v", "sum"), "c": ("v", "count")})

  edge_cases = [
    (np.array([-50, 10, -50, 100, 10], dtype=np.int64), np.array([1.0, 2.0, 3.0, 4.0, 5.0])),
    (np.array([0, 10**12, -(10**12), 0], dtype=np.int64), np.array([1.5, 2.5, 3.5, 4.5])),
    (np.array([], dtype=np.int64), np.array([], dtype=np.float64)),
  ]
  with par.options(backend="multicore", verify=True):
    for ks, vs in edge_cases:
      df_e = ppd.DataFrame.from_dict({"k": ks, "v": vs})
      out = _dyn_sum(df_e)
      uk = np.unique(ks)
      np.testing.assert_array_equal(out["k"].values, uk)
      for idx, u in enumerate(uk):
        mask = ks == u
        np.testing.assert_allclose(out["s"].values[idx], vs[mask].sum(), rtol=1e-12)
        assert out["c"].values[idx] == int(mask.sum())

    # MaskedArray integer keys with nulls
    mk = MaskedArray(np.array([5, 999, 2, 5, 2], dtype=np.int64), np.array([True, False, True, True, True]))
    mv = np.array([10.0, 999.0, 20.0, 30.0, 40.0])
    out_m = _dyn_sum(ppd.DataFrame.from_dict({"k": mk, "v": mv}))
    np.testing.assert_array_equal(out_m["k"].values, np.array([2, 5], dtype=np.int64))
    np.testing.assert_allclose(out_m["s"].values, np.array([60.0, 40.0]), rtol=1e-12)
    np.testing.assert_array_equal(out_m["c"].values, np.array([2, 2], dtype=np.int64))

  # Structural CUDA check: memoized agg reduces 7 atomic scatters down to 3
  if sys.platform != "win32":
    monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
    with par.options(verify=True):
      for fn in (groupby_agg_pandas, groupby_series_agg_pandas):
        art = par.specialize(fn, (parakeet_df,), backend="cuda")
        atomic_scatters = sum(1 for line in str(art.ir).splitlines() if "/*atomic*/" in line)
        assert atomic_scatters <= 3, f"{fn.__name__} emitted {atomic_scatters} atomic scatters (expected <= 3)"


def test_from_pandas_zero_copy_fast_path_skips_arrow_stream():
  """Plain numeric/bool DataFrames should convert zero-copy via np.asarray without invoking __arrow_c_stream__."""
  dept = np.arange(16, dtype=np.int64)
  sal = np.linspace(1.0, 16.0, 16, dtype=np.float64)
  act = np.ones(16, dtype=np.bool_)

  class _MockPlainPandasDF:
    def __init__(self):
      self._cols = {"dept": dept, "sal": sal, "act": act}
      self.columns = list(self._cols.keys())
      self.dtypes = [v.dtype for v in self._cols.values()]

    def __getitem__(self, k):
      return self._cols[k]

    def __arrow_c_stream__(self, requested_schema=None):
      raise AssertionError("from_pandas should take zero-copy NumPy fast path instead of __arrow_c_stream__")

  df = ppd.from_pandas(_MockPlainPandasDF())
  assert isinstance(df, ppd.DataFrame)
  assert np.shares_memory(df["dept"].values, dept)
  assert np.shares_memory(df["sal"].values, sal)
  assert np.shares_memory(df["act"].values, act)


def test_groupby_var_std_mean_preserve_float64_accumulator_no_int64_overflow():
  """Regression test for Codex P1: var/std/mean on large int64 values must accumulate sums in float64."""

  @par.jit
  def _agg_var_std(df):
    return df.groupby("k").agg({"vout": ("v", "var"), "sout": ("v", "std"), "mout": ("v", "mean")})

  @par.jit
  def _agg_with_sum(df):
    return df.groupby("k").agg({"tot": ("v", "sum"), "mout": ("v", "mean"), "vout": ("v", "var"), "sout": ("v", "std")})

  @par.jit
  def _series_agg(df):
    return df.groupby("k")["v"].agg(["sum", "mean", "var", "std"])

  k = np.array([0, 0], dtype=np.int64)
  v = np.array([1 << 62, 1 << 62], dtype=np.int64)
  df = ppd.DataFrame.from_dict({"k": k, "v": v})

  for backend in ("c", "multicore"):
    with par.options(backend=backend, verify=True):
      out1 = _agg_var_std(df)
      np.testing.assert_allclose(out1["vout"].values, np.array([0.0]), atol=0.0)
      np.testing.assert_allclose(out1["sout"].values, np.array([0.0]), atol=0.0)
      np.testing.assert_allclose(out1["mout"].values, np.array([float(1 << 62)]), rtol=1e-12)

      out2 = _agg_with_sum(df)
      np.testing.assert_allclose(out2["vout"].values, np.array([0.0]), atol=0.0)
      np.testing.assert_allclose(out2["sout"].values, np.array([0.0]), atol=0.0)
      np.testing.assert_allclose(out2["mout"].values, np.array([float(1 << 62)]), rtol=1e-12)

      out3 = _series_agg(df)
      np.testing.assert_allclose(out3["var"].values, np.array([0.0]), atol=0.0)
      np.testing.assert_allclose(out3["std"].values, np.array([0.0]), atol=0.0)
      np.testing.assert_allclose(out3["mean"].values, np.array([float(1 << 62)]), rtol=1e-12)


def test_groupby_uint64_large_keys_and_masked_uint64_keys():
  """Regression test for Codex P1: uint64 keys >= 2**63 must check range in unsigned arithmetic before int64 cast."""

  @par.jit
  def _dyn_sum(df):
    return df.groupby("k").agg({"s": ("v", "sum"), "c": ("v", "count")})

  # Wide span with 2**63 (would wrap negative if cast to int64 before range check)
  k_wide = np.array([0, 1 << 63], dtype=np.uint64)
  v_wide = np.array([3.0, 4.0], dtype=np.float64)

  # High-value dense uint64 span [2**63, 2**63 + 5]
  base = np.uint64(1 << 63)
  k_dense_hi = np.array([base + np.uint64(5), base, base + np.uint64(5)], dtype=np.uint64)
  v_dense_hi = np.array([1.0, 2.0, 3.0], dtype=np.float64)

  # Masked wide uint64 keys
  mk_wide = MaskedArray(np.array([0, 999, 1 << 63], dtype=np.uint64), np.array([True, False, True]))
  mv_wide = np.array([3.0, 999.0, 4.0], dtype=np.float64)

  # Masked high-value dense uint64 keys (invalid lane holds 0 < kmin to test unsigned underflow safety)
  mk_dense_hi = MaskedArray(
    np.array([base + np.uint64(5), np.uint64(0), base, base + np.uint64(5)], dtype=np.uint64),
    np.array([True, False, True, True]),
  )
  mv_dense_hi = np.array([1.0, 999.0, 2.0, 3.0], dtype=np.float64)

  for backend in ("c", "multicore"):
    with par.options(backend=backend, verify=True):
      out_w = _dyn_sum(ppd.DataFrame.from_dict({"k": k_wide, "v": v_wide}))
      np.testing.assert_array_equal(out_w["k"].values, np.array([0, 1 << 63], dtype=np.uint64))
      np.testing.assert_allclose(out_w["s"].values, np.array([3.0, 4.0]), rtol=1e-12)
      np.testing.assert_array_equal(out_w["c"].values, np.array([1, 1], dtype=np.int64))

      out_dh = _dyn_sum(ppd.DataFrame.from_dict({"k": k_dense_hi, "v": v_dense_hi}))
      np.testing.assert_array_equal(out_dh["k"].values, np.array([base, base + np.uint64(5)], dtype=np.uint64))
      np.testing.assert_allclose(out_dh["s"].values, np.array([2.0, 4.0]), rtol=1e-12)
      np.testing.assert_array_equal(out_dh["c"].values, np.array([1, 2], dtype=np.int64))

      out_mw = _dyn_sum(ppd.DataFrame.from_dict({"k": mk_wide, "v": mv_wide}))
      np.testing.assert_array_equal(out_mw["k"].values, np.array([0, 1 << 63], dtype=np.uint64))
      np.testing.assert_allclose(out_mw["s"].values, np.array([3.0, 4.0]), rtol=1e-12)
      np.testing.assert_array_equal(out_mw["c"].values, np.array([1, 1], dtype=np.int64))

      out_mdh = _dyn_sum(ppd.DataFrame.from_dict({"k": mk_dense_hi, "v": mv_dense_hi}))
      np.testing.assert_array_equal(out_mdh["k"].values, np.array([base, base + np.uint64(5)], dtype=np.uint64))
      np.testing.assert_allclose(out_mdh["s"].values, np.array([2.0, 4.0]), rtol=1e-12)
      np.testing.assert_array_equal(out_mdh["c"].values, np.array([1, 2], dtype=np.int64))


def test_cpu_blas_flash_monoid_outer_parallel_law5_and_edge_cases():
  """Verify CPU BLAS flash_monoid uses a single outer single_thread_blas ParLoop with
  direct beta-accumulated gemm_acc, Law 5 tile pruning, and exact edge-case semantics."""
  from parakeet.backends import blas
  from parakeet.syntax import ir

  if not (blas.available() and blas.supports_parallel_single_thread()):
    pytest.skip("CPU BLAS with parallel single-thread support unavailable")

  @par.jit
  def _causal_neginf(q, k, v):
    t = q.shape[-2]
    idx = np.arange(t)
    mask = idx[:, None] >= idx[None, :]
    scale = np.float32(1.0 / np.sqrt(np.float32(q.shape[-1])))
    s = np.where(mask, (q @ k.swapaxes(-1, -2)) * scale, np.float32(-np.inf))
    e = np.exp(s - np.max(s, axis=-1, keepdims=True))
    return (e / np.sum(e, axis=-1, keepdims=True)) @ v

  @par.jit
  def _causal_finite_fill(q, k, v):
    t = q.shape[-2]
    idx = np.arange(t)
    mask = idx[:, None] >= idx[None, :]
    scale = np.float32(1.0 / np.sqrt(np.float32(q.shape[-1])))
    s = np.where(mask, (q @ k.swapaxes(-1, -2)) * scale, np.float32(-1e9))
    e = np.exp(s - np.max(s, axis=-1, keepdims=True))
    return (e / np.sum(e, axis=-1, keepdims=True)) @ v

  @par.jit
  def _sliding_neginf(q, k, v, win):
    t = q.shape[-2]
    idx = np.arange(t)
    mask = (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) <= win)
    scale = np.float32(1.0 / np.sqrt(np.float32(q.shape[-1])))
    s = np.where(mask, (q @ k.swapaxes(-1, -2)) * scale, np.float32(-np.inf))
    e = np.exp(s - np.max(s, axis=-1, keepdims=True))
    return (e / np.sum(e, axis=-1, keepdims=True)) @ v

  @par.jit
  def _strict_upper_neginf(q, k, v):
    t = q.shape[-2]
    idx = np.arange(t)
    mask = idx[:, None] > idx[None, :]  # row 0 is completely masked with -inf
    s = np.where(mask, (q @ k.swapaxes(-1, -2)) * np.float32(0.125), np.float32(-np.inf))
    e = np.exp(s - np.max(s, axis=-1, keepdims=True))
    return (e / np.sum(e, axis=-1, keepdims=True)) @ v

  @par.jit
  def _unmasked_2d_f64(q, k, v):
    s = (q @ k.T) * np.float64(0.25)
    e = np.exp(s - np.max(s, axis=-1, keepdims=True))
    return (e / np.sum(e, axis=-1, keepdims=True)) @ v

  rng = np.random.default_rng(77)

  # 1. Structural IR check: one outer single_thread_blas compute ParLoop with gemm_acc (plus V finiteness check)
  q0 = rng.standard_normal((2, 3, 257, 32)).astype(np.float32) * np.float32(0.2)
  k0 = rng.standard_normal((2, 3, 257, 32)).astype(np.float32) * np.float32(0.2)
  v0 = rng.standard_normal((2, 3, 257, 32)).astype(np.float32) * np.float32(0.2)
  with par.options(backend="multicore", blas=True, verify=True):
    spec = _causal_finite_fill.specialize(q0, k0, v0)
  par_loops = [st for st in ir.walk_stmts(spec.function.body) if isinstance(st, ir.ParLoop)]
  st_loops = [lp for lp in par_loops if lp.single_thread_blas]
  assert len(st_loops) == 1, f"expected 1 outer single_thread_blas ParLoop, got {len(st_loops)}"
  rt_names = [
    e.name
    for st in ir.walk_stmts(st_loops[0].body)
    for ex in ir.stmt_exprs(st)
    for e in ir.walk_expr(ex)
    if isinstance(e, ir.RtCall)
  ]
  assert rt_names.count("gemm_acc") == 2
  assert "parakeet_blas_single_thread_enter" in spec.source
  assert "parakeet_blas_single_thread_exit" in spec.source
  assert "parakeet_mat_all_finite" in spec.source

  # 2. Odd/tail shapes + non-zero offset views + finite vs -inf fill accuracy
  for shape in ((1, 1, 7, 16), (2, 3, 129, 32), (2, 2, 260, 48)):
    q = rng.standard_normal(shape).astype(np.float32) * np.float32(0.2)
    k = rng.standard_normal(shape).astype(np.float32) * np.float32(0.2)
    v = rng.standard_normal(shape).astype(np.float32) * np.float32(0.2)
    t = shape[-2]
    idx = np.arange(t)
    sc = (q.astype("d") @ k.astype("d").swapaxes(-1, -2)) / np.sqrt(shape[-1])
    sc_m = np.where(idx[:, None] >= idx[None, :], sc, -np.inf)
    p = np.exp(sc_m - sc_m.max(axis=-1, keepdims=True))
    ref = (p / p.sum(axis=-1, keepdims=True)) @ v.astype("d")
    with par.options(backend="multicore", blas=True, verify=True):
      np.testing.assert_allclose(_causal_neginf(q, k, v), ref, atol=2e-5, rtol=2e-5)
      np.testing.assert_allclose(_causal_finite_fill(q, k, v), ref, atol=2e-5, rtol=2e-5)

  # 3. Non-zero view offsets
  q_view = q0[:, :, 5:, :]
  k_view = k0[:, :, 5:, :]
  v_view = v0[:, :, 5:, :]
  tv = q_view.shape[-2]
  idx_v = np.arange(tv)
  sc_v = (q_view.astype("d") @ k_view.astype("d").swapaxes(-1, -2)) / np.sqrt(32)
  sc_vm = np.where(idx_v[:, None] >= idx_v[None, :], sc_v, -np.inf)
  p_v = np.exp(sc_vm - sc_vm.max(axis=-1, keepdims=True))
  ref_v = (p_v / p_v.sum(axis=-1, keepdims=True)) @ v_view.astype("d")
  with par.options(backend="multicore", blas=True, verify=True):
    np.testing.assert_allclose(_causal_neginf(q_view, k_view, v_view), ref_v, atol=2e-5, rtol=2e-5)

  # 4. Sliding window skipping j0 == 0 tiles with -inf fill
  q_sw = rng.standard_normal((1, 2, 300, 16)).astype(np.float32) * np.float32(0.2)
  k_sw = rng.standard_normal((1, 2, 300, 16)).astype(np.float32) * np.float32(0.2)
  v_sw = rng.standard_normal((1, 2, 300, 16)).astype(np.float32) * np.float32(0.2)
  idx_sw = np.arange(300)
  win_mask = (idx_sw[:, None] >= idx_sw[None, :]) & ((idx_sw[:, None] - idx_sw[None, :]) <= 32)
  sc_sw = np.where(win_mask, (q_sw.astype("d") @ k_sw.astype("d").swapaxes(-1, -2)) / 4.0, -np.inf)
  p_sw = np.exp(sc_sw - sc_sw.max(axis=-1, keepdims=True))
  ref_sw = (p_sw / p_sw.sum(axis=-1, keepdims=True)) @ v_sw.astype("d")
  with par.options(backend="multicore", blas=True, verify=True):
    np.testing.assert_allclose(_sliding_neginf(q_sw, k_sw, v_sw, 32), ref_sw, atol=2e-5, rtol=2e-5)

  # 5. Finite fill (-1e9) must NOT prematurely skip when unmasked scores are < -1e9
  #    Use T=300 (> BN=256) so j0=256 exercises the tile-false skip guard, and exact powers
  #    of two (-2^16, 2^16) so q @ k.T = -2^35 is bit-exact across BLAS SIMD/FMA summation orders.
  q_neg = np.full((1, 1, 300, 8), -65536.0, dtype=np.float32)
  k_neg = np.full((1, 1, 300, 8), 65536.0, dtype=np.float32)
  v_neg = rng.standard_normal((1, 1, 300, 8)).astype(np.float32)
  with par.options(backend="multicore", blas=True, verify=True):
    got_neg = _causal_finite_fill(q_neg, k_neg, v_neg)
  with par.options(backend="multicore", blas=False):
    ref_neg = _causal_finite_fill(q_neg, k_neg, v_neg)
  np.testing.assert_allclose(got_neg, ref_neg, atol=1e-5, rtol=1e-5)

  # 6. Completely masked row with -inf produces NaN (matching standard softmax)
  q_u = rng.standard_normal((1, 1, 130, 8)).astype(np.float32)
  k_u = rng.standard_normal((1, 1, 130, 8)).astype(np.float32)
  v_u = rng.standard_normal((1, 1, 130, 8)).astype(np.float32)
  with par.options(backend="multicore", blas=True, verify=True):
    got_u = _strict_upper_neginf(q_u, k_u, v_u)
  assert np.all(np.isnan(got_u[0, 0, 0]))
  assert np.all(np.isfinite(got_u[0, 0, 1:]))

  # 7. Unbatched 2D float64 non-square (M != N)
  q64 = rng.standard_normal((135, 24))
  k64 = rng.standard_normal((270, 24))
  v64 = rng.standard_normal((270, 19))
  sc64 = (q64 @ k64.T) * 0.25
  p64 = np.exp(sc64 - sc64.max(axis=-1, keepdims=True))
  ref64 = (p64 / p64.sum(axis=-1, keepdims=True)) @ v64
  with par.options(backend="multicore", blas=True, verify=True):
    np.testing.assert_allclose(_unmasked_2d_f64(q64, k64, v64), ref64, atol=1e-12, rtol=1e-12)

  # 8. VJP / grad path exercising optional m/l/lse output buffers
  def _causal_loss(q, k, v):
    t = q.shape[-2]
    idx = np.arange(t)
    mask = idx[:, None] >= idx[None, :]
    scale = np.float32(1.0 / np.sqrt(np.float32(q.shape[-1])))
    s = np.where(mask, (q @ k.swapaxes(-1, -2)) * scale, np.float32(-1e9))
    e = np.exp(s - np.max(s, axis=-1, keepdims=True))
    out = (e / np.sum(e, axis=-1, keepdims=True)) @ v
    return np.sum(out * out)

  grad_fn = par.grad(_causal_loss, wrt=(0, 1, 2))
  qg = rng.standard_normal((1, 2, 130, 16)).astype(np.float32) * np.float32(0.2)
  kg = rng.standard_normal((1, 2, 130, 16)).astype(np.float32) * np.float32(0.2)
  vg = rng.standard_normal((1, 2, 130, 16)).astype(np.float32) * np.float32(0.2)
  with par.options(backend="multicore", blas=True, verify=True):
    gq_b, gk_b, gv_b = grad_fn(qg, kg, vg)
  with par.options(backend="multicore", blas=False):
    gq_r, gk_r, gv_r = grad_fn(qg, kg, vg)
  np.testing.assert_allclose(gq_b, gq_r, atol=5e-5, rtol=5e-5)
  np.testing.assert_allclose(gk_b, gk_r, atol=5e-5, rtol=5e-5)
  np.testing.assert_allclose(gv_b, gv_r, atol=5e-5, rtol=5e-5)

  # 9. Codex P1 regression: non-finite V beyond the first key tile (0 * NaN / 0 * inf = NaN)
  #    must propagate identically to NumPy under default IEEE-754 semantics for both -inf and finite fill.
  q_nf = np.zeros((1, 2, 513, 8), dtype=np.float32)
  k_nf = np.zeros((1, 2, 513, 8), dtype=np.float32)
  idx_nf = np.arange(513)
  causal_nf = idx_nf[:, None] >= idx_nf[None, :]
  for bad_val in (np.nan, np.inf, -np.inf):
    v_nf = np.ones_like(q_nf)
    v_nf[0, 0, 400, 0] = bad_val  # head 0 has non-finite V in tile j0=256..511; head 1 stays all-finite
    for fill_val, fn in ((-np.inf, _causal_neginf), (-1e9, _causal_finite_fill)):
      with np.errstate(invalid="ignore", over="ignore"):
        sc_nf = np.where(causal_nf, np.zeros((1, 2, 513, 513), dtype=np.float32), np.float32(fill_val))
        e_nf = np.exp(sc_nf - np.max(sc_nf, axis=-1, keepdims=True))
        ref_nf = (e_nf / np.sum(e_nf, axis=-1, keepdims=True)) @ v_nf
      with par.options(backend="multicore", blas=True, verify=True):
        got_nf = fn(q_nf, k_nf, v_nf)
      np.testing.assert_allclose(got_nf, ref_nf, atol=1e-5, rtol=1e-5, equal_nan=True)

  # 10. Issue #279 regression: convex average of large finite float32 values (2e38) must not
  #     overflow intermediate unnormalized P @ V sums across N = 2, 128, and 513.
  @par.jit
  def _attn_2d_f32(q, k, v):
    s = (q @ k.T) * np.float32(0.125)
    e = np.exp(s - np.max(s, axis=-1, keepdims=True))
    return (e / np.sum(e, axis=-1, keepdims=True)) @ v

  for n_len in (2, 128, 513):
    q_big = np.zeros((n_len, 8), dtype=np.float32)
    k_big = q_big.copy()
    v_big = np.full_like(q_big, np.float32(2e38))
    ref_big = _attn_2d_f32.fn(q_big, k_big, v_big)
    with par.options(backend="multicore", blas=True, fast_math=False, verify=True):
      got_big = _attn_2d_f32(q_big, k_big, v_big)
    if n_len == 2:
      np.testing.assert_array_equal(got_big, ref_big)
    else:
      assert np.all(np.isfinite(got_big))
      np.testing.assert_allclose(got_big, ref_big, rtol=1e-5, atol=0.0)


def test_attention_examples_respect_rectangular_masks_and_empty_keys():
  from examples import algebraic_gallery as gallery

  q = np.ones((1, 1, 3, 1), dtype=np.float32)
  k = np.array([-2e9, 0], dtype=np.float32).reshape(1, 1, 2, 1)
  v = np.array([2, 7], dtype=np.float32).reshape(1, 1, 2, 1)
  for fn in (
    gallery.causal_attention_numpy,
    gallery.causal_attention_comp,
    gallery.causal_attention_helpers,
    gallery.causal_attention_loop,
    gallery.causal_attention_par,
  ):
    for backend in ("python", "multicore"):
      np.testing.assert_allclose(fn(q, k, v, _backend=backend).ravel(), [2, 7, 7])
      np.testing.assert_array_equal(fn(q, k[:, :, :0], v[:, :, :0], _backend=backend), np.zeros_like(q))
