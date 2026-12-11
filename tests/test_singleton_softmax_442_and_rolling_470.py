"""Regression tests for #442 (quadratic singleton softmax) and #470 (O(N*W) rolling)."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.arrow import MaskedArray
from parakeet.pandas import Series
from parakeet.syntax import ir as pir


def _walk_ir_stmts(stmts):
  for st in stmts:
    yield st
    for attr in ("body", "then_body", "else_body", "step_body", "emit_body"):
      sub = getattr(st, attr, None)
      if sub:
        yield from _walk_ir_stmts(sub)


def _has_nested_reduce_in_map(fn_ir) -> bool:
  """Return True if any IndexMap contains an IndexReduce in its body."""
  for st in _walk_ir_stmts(fn_ir.body):
    if isinstance(st, pir.IndexMap):
      for inner in _walk_ir_stmts(st.body):
        if isinstance(inner, pir.IndexReduce):
          return True
  return False


# ---------------------------------------------------------------------------
# #442: Hoist loop-invariant reductions out of 1-D (and unit-squeezed) Maps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_singleton_row_softmax_is_linear_and_accurate(backend):
  """(1, N) softmax must hoist row max/sum out of the N-wide Map (no O(N^2) loop)."""

  @par.jit(backend=backend)
  def sm(x):
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)

  rng = np.random.default_rng(42)
  x = rng.standard_normal((1, 512)).astype(np.float32)
  got = sm(x)
  m = np.max(x, axis=-1, keepdims=True)
  e = np.exp(x - m)
  expected = e / np.sum(e, axis=-1, keepdims=True)
  np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)

  # Lowered IR must have hoisted both reductions out of the 1-D squeezed Map.
  spec = sm.specialize(x)
  assert not _has_nested_reduce_in_map(spec.function), "Reduction was not hoisted out of 1-D Map (#442)"


def test_singleton_row_torch_softmax_and_log_softmax_no_nested_reduce():
  """torch.nn.functional.{softmax,log_softmax} on (1, N) must not produce O(N^2) loops."""
  torch = pytest.importorskip("torch")
  F = torch.nn.functional

  @par.jit(backend="c")
  def run_sm(x):
    return F.softmax(x, dim=-1)

  @par.jit(backend="c")
  def run_lsm(x):
    return F.log_softmax(x, dim=-1)

  rng = np.random.default_rng(7)
  x = rng.standard_normal((1, 256)).astype(np.float32)
  xt = torch.from_numpy(x)

  got_sm = run_sm(xt)
  got_lsm = run_lsm(xt)
  np.testing.assert_allclose(got_sm.numpy(), F.softmax(xt, dim=-1).numpy(), rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(got_lsm.numpy(), F.log_softmax(xt, dim=-1).numpy(), rtol=1e-5, atol=1e-5)

  for compiled in (run_sm, run_lsm):
    spec = compiled.specialize(xt)
    assert not _has_nested_reduce_in_map(spec.function), f"Nested reduction left in {compiled}"


def test_custom_user_reduce_hoisted_from_1d_map():
  """Hoisting out of 1-D Map must work for arbitrary user-defined par.reduce combiners."""

  @par.jit(backend="c")
  def norm_custom(x):
    # General associative-commutative custom combiner (log-domain / bilinear monoid)
    total = par.reduce(lambda a, b: a + b + 0.01 * a * b, x, init=0.0)
    return par.imap(lambda i: x[i] / (1.0 + total), len(x))

  x = np.linspace(0.01, 0.05, 64, dtype=np.float64)
  got = norm_custom(x)
  acc = 0.0
  for v in x:
    acc = acc + float(v) + 0.01 * acc * float(v)
  expected = x / (1.0 + acc)
  np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-12)

  spec = norm_custom.specialize(x)
  assert not _has_nested_reduce_in_map(spec.function), "Custom par.reduce was not hoisted out of 1-D Map"


# ---------------------------------------------------------------------------
# #470: O(N) van Herk-Gil-Werman Rolling reductions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["c", "multicore"])
@pytest.mark.parametrize("agg", ["sum", "mean", "min", "max", "var", "std"])
@pytest.mark.parametrize("w", [1, 2, 3, 7, 64])
def test_rolling_all_aggs_match_reference_exact(backend, agg, w):
  """Rolling sum/mean/min/max/var/std match exact reference (and pandas when installed)."""
  rng = np.random.default_rng(123)
  arr = rng.standard_normal(200)

  @par.jit(backend=backend)
  def run(s):
    r = s.rolling(w)
    if agg == "sum":
      return r.sum()
    if agg == "mean":
      return r.mean()
    if agg == "min":
      return r.min()
    if agg == "max":
      return r.max()
    if agg == "var":
      return r.var()
    return r.std()

  got = run(Series(arr)).values
  expected = np.full(len(arr), np.nan, dtype=np.float64)
  for i in range(w - 1, len(arr)):
    sl = arr[i + 1 - w : i + 1]
    if agg == "sum":
      expected[i] = float(np.sum(sl))
    elif agg == "mean":
      expected[i] = float(np.mean(sl))
    elif agg == "min":
      expected[i] = float(np.min(sl))
    elif agg == "max":
      expected[i] = float(np.max(sl))
    elif agg == "var":
      expected[i] = np.nan if w <= 1 else float(np.var(sl, ddof=1))
    else:
      expected[i] = np.nan if w <= 1 else float(np.std(sl, ddof=1))
  np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10, equal_nan=True)

  try:
    import pandas as pd
  except ImportError:
    return
  ps_expected = getattr(pd.Series(arr).rolling(w), agg)().to_numpy()
  np.testing.assert_allclose(got, ps_expected, rtol=1e-10, atol=1e-10, equal_nan=True)


def test_rolling_large_window_no_nested_reduce():
  """Rolling sum/mean/min/max/var/std lower to O(N) scans, not O(N*W) nested reductions."""

  @par.jit(backend="c")
  def roll_sum_large(s):
    return s.rolling(2048).sum()

  rng = np.random.default_rng(0)
  arr = rng.standard_normal(4096)
  got = roll_sum_large(Series(arr)).values
  # Spot-check boundary and interior windows against exact slice sums.
  assert np.isnan(got[0]) and np.isnan(got[2046])
  for idx in (2047, 2048, 3000, 4095):
    np.testing.assert_allclose(got[idx], float(np.sum(arr[idx - 2047 : idx + 1])), rtol=1e-11, atol=1e-10)

  spec = roll_sum_large.specialize(Series(arr))
  assert not _has_nested_reduce_in_map(spec.function), "Rolling sum lowered with nested O(N*W) reduction (#470)"


def test_rolling_no_catastrophic_cancellation_and_nonfinite_pandas_parity():
  """Rolling avoids prefix-sum cancellation, matches pandas ±inf->NaN (#485), and preserves
  missing singleton observations for ddof=0 var/std (#486) across narrow and wide windows."""

  @par.jit(backend="c")
  def roll_ops_wide(s):
    return s.rolling(40).sum(), s.rolling(40).var(), s.rolling(40).min(), s.rolling(40).max()

  # Huge leading value followed by small values: prefix subtraction would cancel to 0.0.
  big = np.concatenate(([1e16], np.ones(60, dtype=np.float64)))
  s_w, v_w, _, _ = roll_ops_wide(Series(big))
  np.testing.assert_allclose(s_w.values[40:], np.full(21, 40.0), rtol=0, atol=1e-11)
  np.testing.assert_allclose(v_w.values[40:], np.zeros(21), rtol=0, atol=1e-11)

  # Non-finite values (#485): pandas rolling treats ±inf identically to NaN across all aggs.
  nf = np.array([1.0, np.inf, 3.0, 4.0, np.nan, 6.0, -np.inf, 7.0, 8.0], dtype=np.float64)

  @par.jit(backend="c")
  def roll_nf(s):
    return (
      s.rolling(2).sum(),
      s.rolling(2).mean(),
      s.rolling(2).min(),
      s.rolling(2).max(),
      s.rolling(1).var(ddof=0),
      s.rolling(1).std(ddof=0),
    )

  r_sum, r_mean, r_min, r_max, r_var1, r_std1 = roll_nf(Series(nf))
  # Expected: windows with +inf/-inf/NaN -> NaN; finite windows exact; singleton var(ddof=0) -> NaN on inf/NaN (#486)
  exp_sum = np.array([np.nan, np.nan, np.nan, 7.0, np.nan, np.nan, np.nan, np.nan, 15.0])
  exp_max = np.array([np.nan, np.nan, np.nan, 4.0, np.nan, np.nan, np.nan, np.nan, 8.0])
  exp_var1 = np.array([0.0, np.nan, 0.0, 0.0, np.nan, 0.0, np.nan, 0.0, 0.0])
  np.testing.assert_allclose(r_sum.values, exp_sum, equal_nan=True)
  np.testing.assert_allclose(r_mean.values, exp_sum / 2.0, equal_nan=True)
  np.testing.assert_allclose(r_max.values, exp_max, equal_nan=True)
  np.testing.assert_allclose(r_var1.values, exp_var1, equal_nan=True)
  np.testing.assert_allclose(r_std1.values, exp_var1, equal_nan=True)

  # Also test VHGW Chan variance directly with singleton/missing values (#486)
  from parakeet.pandas import _rolling_vhgw_var

  @par.jit(backend="c")
  def vhgw_var1(a):
    x = np.where(np.isfinite(a), a, np.nan)
    return _rolling_vhgw_var(x, 1, 0)

  np.testing.assert_allclose(vhgw_var1(nf), exp_var1, equal_nan=True)

  try:
    import pandas as pd
  except ImportError:
    return
  ps = pd.Series(nf)
  np.testing.assert_allclose(r_sum.values, ps.rolling(2).sum().to_numpy(), equal_nan=True)
  np.testing.assert_allclose(r_mean.values, ps.rolling(2).mean().to_numpy(), equal_nan=True)
  np.testing.assert_allclose(r_min.values, ps.rolling(2).min().to_numpy(), equal_nan=True)
  np.testing.assert_allclose(r_max.values, ps.rolling(2).max().to_numpy(), equal_nan=True)
  np.testing.assert_allclose(r_var1.values, ps.rolling(1).var(ddof=0).to_numpy(), equal_nan=True)
  np.testing.assert_allclose(r_std1.values, ps.rolling(1).std(ddof=0).to_numpy(), equal_nan=True)


def test_rolling_narrow_window_uses_direct_loop_487():
  """Narrow rolling windows (w <= 32) avoid VHGW scan buffer overhead (#487)."""
  from parakeet.syntax import ir

  @par.jit(backend="c")
  def roll_narrow(s):
    return s.rolling(8).sum()

  arr = np.arange(128, dtype=np.float64)
  got = roll_narrow(Series(arr)).values
  exp = np.array([np.nan if i < 7 else float(np.sum(arr[i - 7 : i + 1])) for i in range(128)])
  np.testing.assert_allclose(got, exp, equal_nan=True)
  spec = roll_narrow.specialize(Series(arr))
  has_scan = any(isinstance(st, ir.IndexScan) for st in ir.walk_stmts(spec.function.body))
  assert not has_scan, "Narrow rolling(8) should use single-pass L1 loop without IndexScan overhead (#487)"


def test_rolling_masked_and_edge_cases():
  """Rolling preserves MaskedArray validity (ignoring NaN in invalid slots) and handles w=0/w>n/empty."""

  @par.jit(backend="c")
  def roll_masked(s):
    return s.rolling(2).sum(), s.rolling(2).mean()

  data = np.array([np.nan, 10.0, 20.0, np.nan, 30.0, 40.0], dtype=np.float64)
  valid = np.array([False, True, True, False, True, True], dtype=np.bool_)
  rs, rm = roll_masked(Series(MaskedArray(data, valid)))
  np.testing.assert_array_equal(rs.values.valid, [False, False, True, False, False, True])
  np.testing.assert_allclose(rs.values.data[rs.values.valid], [30.0, 70.0])
  np.testing.assert_allclose(rm.values.data[rm.values.valid], [15.0, 35.0])

  @par.jit(backend="c")
  def roll_w_gt_n(s):
    return s.rolling(10).sum()

  res_gt = roll_w_gt_n(Series(np.array([1.0, 2.0, 3.0]))).values
  assert np.all(np.isnan(res_gt))

  @par.jit(backend="c")
  def roll_w0(s):
    return s.rolling(0).sum(), s.rolling(0).mean()

  r0_s, r0_m = roll_w0(Series(np.array([1.0, 2.0, 3.0])))
  np.testing.assert_array_equal(r0_s.values, [0.0, 0.0, 0.0])
  assert np.all(np.isnan(r0_m.values))

  with pytest.raises(ValueError, match="0 or greater"):
    Series(np.array([1.0, 2.0])).rolling(-1).sum()


def test_split_invariant_1d_map_preserves_cuda_residency(tmp_path):
  """Hoisting an invariant reduction out of a 1-D IndexMap must keep the reduction
  inside a 1-element device-resident IndexMap (0 uploads, 0 downloads on CUDA)."""
  import os
  import subprocess
  import sys

  if os.name != "posix":
    pytest.skip("CUDA simulator requires POSIX")
  code = """
import numpy as np
import parakeet as par
from parakeet.backends.cuda import CudaDevice

@par.jit
def softmax_1row(x):
  m = np.max(x, axis=-1, keepdims=True)
  e = np.exp(x - m)
  return e / np.sum(e, axis=-1, keepdims=True)

arr = np.linspace(-2.0, 2.0, 128, dtype=np.float32).reshape(1, 128)
with par.options(backend="c"):
  ref = softmax_1row(arr)

with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
  dev = CudaDevice.get()
  x_dev = par.to_device(arr, backend="cuda")
  softmax_1row(x_dev)
  before = (dev.launches, dev.uploads, dev.downloads)
  got_dev = softmax_1row(x_dev)
  after = (dev.launches, dev.uploads, dev.downloads)
  assert after[0] > before[0], f"Expected launches > 0, got {before} -> {after}"
  assert after[1] == before[1], f"Unexpected H2D uploads: {after[1] - before[1]}"
  assert after[2] == before[2], f"Unexpected D2H downloads: {after[2] - before[2]}"
  np.testing.assert_allclose(got_dev.sync_host(), ref, rtol=1e-5, atol=1e-6)
print("CUDA_RESIDENCY_OK")
"""
  script = tmp_path / "check_cuda_residency.py"
  script.write_text(code)
  env = dict(os.environ)
  env["PARAKEET_CUDA_SIMULATE"] = "1"
  res = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=180, check=False)
  assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
  assert "CUDA_RESIDENCY_OK" in res.stdout
