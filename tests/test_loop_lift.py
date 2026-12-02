"""Unit tests for the unified bottom-up loop-lifting pass (``parakeet/transforms/loop_lift.py``).

Covers:
1. Indexed associative scatter lifting (``ForRange`` -> ``IndexScatter``), including
   single-target, multi-target sibling histograms, guarded ``if mask[i]:`` scatters,
   and avoiding scatter for injective DOALL updates (``out[i] += v[i]``).
2. Scalar / multi-accumulator / argmin-argmax reduction lifting (``ForRange`` -> ``IndexReduce``),
   including seeded ``range(1, M)`` collapse into ``0..M`` ``pairwise_fold`` tiling
   and soundness checks against mismatched seeds.
3. DOALL independent loop lifting (``ForRange`` -> ``IndexMap(parallel=True)``),
   including 1-D, 2-D row slices, non-zero starts, and end-to-end lifting of
   ``nearest_loop``, ``smooth_loop``, ``rbf_regression_loop``, and ``gbdt_split_loop``.
4. Negative dependence tests (RAW/WAR recurrences, non-associative updates, ``break``,
   aliasing slices, non-injective overwrites) that must stay sequential and exact.
"""

from __future__ import annotations

import numpy as np

import parakeet as par
from examples.algebraic_gallery import (
  gbdt_split_loop,
  gbdt_split_numpy,
  nearest_loop,
  nearest_numpy,
  rbf_regression_loop,
  rbf_regression_numpy,
  smooth_loop,
  smooth_numpy,
)
from parakeet.syntax import ir


def _trace_operator_counts(jit_fn, *args, backend: str = "auto") -> dict[str, dict[str, int]]:
  """Elaborate and trace middle-end operator counts without mutating the compilation cache."""
  stages: dict[str, dict[str, int]] = {}

  def _count(fn: ir.Function) -> dict[str, int]:
    counts: dict[str, int] = {}
    for s in ir.walk_stmts(fn.body):
      cls = type(s).__name__
      if cls in ("ForRange", "IndexMap", "IndexReduce", "IndexScatter", "IndexTile", "ParLoop"):
        pf = getattr(s, "parallel", None)
        key = f"{cls}(par={pf})" if pf is not None else cls
        counts[key] = counts.get(key, 0) + 1
    return counts

  jit_fn.trace_passes(*args, _backend=backend, _trace=lambda name, f: stages.__setitem__(name, _count(f)))
  return stages


# ---------------------------------------------------------------------------
# 1. Scatter lifting (ForRange -> IndexScatter)
# ---------------------------------------------------------------------------


def test_scatter_loop_lifting_single_multi_and_guarded():
  @par.jit
  def hist_add(idx, vals, n):
    out = np.zeros(n, dtype=np.float64)
    for i in range(idx.shape[0]):
      out[idx[i]] += vals[i]
    return out

  @par.jit
  def hist_dual(idx, g, h, n):
    gh = np.zeros(n, dtype=np.float64)
    hh = np.zeros(n, dtype=np.float64)
    for i in range(idx.shape[0]):
      b = idx[i]
      gh[b] += g[i]
      hh[b] += h[i]
    return gh, hh

  @par.jit
  def hist_guarded(idx, vals, mask, n):
    out = np.zeros(n, dtype=np.float64)
    for i in range(idx.shape[0]):
      if mask[i]:
        out[idx[i]] += vals[i]
    return out

  @par.jit
  def hist_mul(idx, vals, n):
    out = np.ones(n, dtype=np.float64)
    for i in range(idx.shape[0]):
      out[idx[i]] *= vals[i]
    return out

  idx = np.array([1, 3, 1, 0, 3, 2, 1], dtype=np.int64)
  vals = np.array([1.5, 2.0, 3.5, 4.0, 5.0, 6.0, -0.5], dtype=np.float64)
  hvals = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5], dtype=np.float64)
  n = 4

  with par.options(verify=True):
    np.testing.assert_allclose(hist_add(idx, vals, n), np.bincount(idx, weights=vals, minlength=n), rtol=1e-12)
    gh, hh = hist_dual(idx, vals, hvals, n)
    np.testing.assert_allclose(gh, np.bincount(idx, weights=vals, minlength=n), rtol=1e-12)
    np.testing.assert_allclose(hh, np.bincount(idx, weights=hvals, minlength=n), rtol=1e-12)

    # Guarded scatter must skip OOB index when mask is False
    idx_oob = np.array([1, 99, 3, -50, 1, 0], dtype=np.int64)
    vals_oob = np.array([2.0, 100.0, 3.0, 200.0, 4.0, 5.0], dtype=np.float64)
    mask = np.array([True, False, True, False, True, True])
    np.testing.assert_allclose(hist_guarded(idx_oob, vals_oob, mask, n), np.array([5.0, 6.0, 0.0, 3.0]), rtol=1e-12)

    # Multiplicative scatter
    vals_pos = np.array([2.0, 3.0, 4.0, 5.0, 2.0, 7.0, 0.5], dtype=np.float64)
    expected_mul = np.ones(n, dtype=np.float64)
    for ii, vv in zip(idx, vals_pos):
      expected_mul[ii] *= vv
    np.testing.assert_allclose(hist_mul(idx, vals_pos, n), expected_mul, rtol=1e-12)

  # Confirm IR lifted directly to IndexScatter
  assert par.show_rewrite(hist_add, idx, vals, n).after_scatters == 1
  assert par.show_rewrite(hist_dual, idx, vals, hvals, n).after_scatters == 1
  assert par.show_rewrite(hist_guarded, idx_oob, vals_oob, mask, n).after_scatters == 1
  assert par.show_rewrite(hist_mul, idx, vals_pos, n).after_scatters == 1


def test_injective_augassign_lifts_to_doall_not_scatter():
  @par.jit
  def scale_add(x, y):
    out = np.ones(x.shape[0], dtype=np.float64)
    for i in range(x.shape[0]):
      out[i] += x[i] * y[i]
    return out

  x = np.arange(16, dtype=np.float64)
  y = np.linspace(0.5, 2.0, 16)
  with par.options(verify=True):
    np.testing.assert_allclose(scale_add(x, y), 1.0 + x * y, rtol=1e-12)

  rep = par.show_rewrite(scale_add, x, y)
  assert rep.after_scatters == 0
  assert rep.after_maps >= 1


# ---------------------------------------------------------------------------
# 2. Reduction lifting (ForRange -> IndexReduce)
# ---------------------------------------------------------------------------


def test_scalar_and_multi_reduction_lifting():
  @par.jit
  def sum_and_max(x):
    s = 0.0
    m = -1e30
    for i in range(x.shape[0]):
      v = x[i] * x[i] - 1.0
      s += v
      if v > m:
        m = v
    return s, m

  @par.jit
  def offset_sum_and_prod(x):
    s = 5.0
    p = 2.0
    for i in range(x.shape[0]):
      s += x[i]
      p *= x[i]
    return s, p

  x = np.array([1.5, -2.0, 0.5, 3.0, -1.0], dtype=np.float64)
  with par.options(verify=True):
    s, m = sum_and_max(x)
    v_ref = x * x - 1.0
    np.testing.assert_allclose(s, np.sum(v_ref), rtol=1e-12)
    np.testing.assert_allclose(m, np.max(v_ref), rtol=1e-12)

    s2, p2 = offset_sum_and_prod(x)
    np.testing.assert_allclose(s2, 5.0 + np.sum(x), rtol=1e-12)
    np.testing.assert_allclose(p2, 2.0 * np.prod(x), rtol=1e-12)

    # Empty input must preserve initial non-identity seeds
    empty = np.zeros(0, dtype=np.float64)
    s0, p0 = offset_sum_and_prod(empty)
    assert s0 == 5.0 and p0 == 2.0

  stages = _trace_operator_counts(par.jit(sum_and_max.fn), x)
  assert stages["loop lift"].get("ForRange", 0) == 0
  assert stages["loop lift"].get("IndexReduce(par=False)", 0) + stages["loop lift"].get("IndexReduce(par=True)", 0) >= 1


def test_argmin_argmax_and_seeded_collapse_soundness():
  @par.jit
  def argmax_loop(x):
    best_v = -1e30
    best_i = 0
    for i in range(x.shape[0]):
      v = x[i] * 2.0 - 1.0
      if v > best_v:
        best_v = v
        best_i = i
    return best_i, best_v

  # Deliberately mismatched seed (uses j=1 + 10.0, NOT j=0) must NOT mis-collapse!
  @par.jit
  def bad_seed_nearest(q, r):
    out = np.empty(q.shape[0], dtype=np.int64)
    for i in range(q.shape[0]):
      best = 10.0 + np.sum((q[i] - r[1]) ** 2)
      best_j = 0
      for j in range(1, r.shape[0]):
        d = np.sum((q[i] - r[j]) ** 2)
        if d < best:
          best = d
          best_j = j
      out[i] = best_j
    return out

  rng = np.random.default_rng(7)
  x = rng.standard_normal(32).astype(np.float64)
  with par.options(verify=True):
    bi, bv = argmax_loop(x)
    assert bi == int(np.argmax(x))
    np.testing.assert_allclose(bv, float(np.max(x) * 2.0 - 1.0), rtol=1e-12)

    q = rng.standard_normal((8, 4)).astype(np.float32)
    r = rng.standard_normal((6, 4)).astype(np.float32)
    # Reference semantics for bad_seed_nearest
    ref = np.empty(8, dtype=np.int64)
    for i in range(8):
      best = 10.0 + float(np.sum((q[i] - r[1]) ** 2))
      best_j = 0
      for j in range(1, 6):
        d = float(np.sum((q[i] - r[j]) ** 2))
        if d < best:
          best = d
          best_j = j
      ref[i] = best_j
    np.testing.assert_array_equal(bad_seed_nearest(q, r), ref)


# ---------------------------------------------------------------------------
# 3. DOALL lifting & gallery end-to-end verification
# ---------------------------------------------------------------------------


def test_doall_1d_2d_and_nonzero_start():
  @par.jit
  def stencil_1d(x):
    n = x.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(1, n - 1):
      out[i] = 0.25 * x[i - 1] + 0.5 * x[i] + 0.25 * x[i + 1]
    return out

  @par.jit
  def outer_2d(a, b):
    out = np.empty((a.shape[0], b.shape[0]), dtype=np.float64)
    for i in range(a.shape[0]):
      for j in range(b.shape[0]):
        out[i, j] = a[i] * b[j] + 1.0
    return out

  x = np.linspace(0.0, 10.0, 64)
  expected_1d = np.zeros_like(x)
  expected_1d[1:-1] = 0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:]

  a = np.arange(12, dtype=np.float64)
  b = np.arange(8, dtype=np.float64) + 0.5

  with par.options(verify=True):
    np.testing.assert_allclose(stencil_1d(x), expected_1d, rtol=1e-12)
    np.testing.assert_allclose(outer_2d(a, b), a[:, None] * b[None, :] + 1.0, rtol=1e-12)

  st1 = _trace_operator_counts(par.jit(stencil_1d.fn), x)
  assert st1["loop lift"].get("IndexMap(par=True)", 0) == 1
  assert st1["loop lift"].get("ForRange", 0) == 0

  st2 = _trace_operator_counts(par.jit(outer_2d.fn), a, b)
  assert st2["loop lift"].get("IndexMap(par=True)", 0) == 1
  assert st2["loop lift"].get("ForRange", 0) == 0


def test_gallery_loops_lift_and_tile():
  rng = np.random.default_rng(42)
  q = rng.standard_normal((128, 32)).astype(np.float32)
  r = rng.standard_normal((256, 32)).astype(np.float32)
  y = rng.standard_normal((256, 4)).astype(np.float32)
  obs = rng.standard_normal(256).astype(np.float32)
  bins = rng.integers(0, 16, size=256).astype(np.int64)
  g = rng.standard_normal(256).astype(np.float32)
  h = np.abs(rng.standard_normal(256).astype(np.float32)) + 0.1

  with par.options(verify=True):
    np.testing.assert_array_equal(nearest_loop(q, r), nearest_numpy(q, r))
    np.testing.assert_allclose(smooth_loop(q, r, obs), smooth_numpy(q, r, obs), atol=1e-4)
    np.testing.assert_allclose(
      rbf_regression_loop(q, r, y, np.float32(0.5)), rbf_regression_numpy(q, r, y, np.float32(0.5)), atol=1e-4
    )
    gl = gbdt_split_loop(bins, g, h, 16, np.float32(1.0))
    gn = gbdt_split_numpy(bins, g, h, 16, np.float32(1.0))
    np.testing.assert_allclose(gl[0], gn[0], atol=1e-4)
    assert gl[1] == gn[1]

  # nearest_loop must lift completely AND trigger pairwise fold tiling!
  st_nn = _trace_operator_counts(par.jit(nearest_loop.fn), q, r)
  assert st_nn["loop lift"].get("ForRange", 0) == 0
  assert st_nn["loop lift"].get("IndexMap(par=True)", 0) == 1
  assert st_nn["pairwise fold tiling"].get("IndexTile(par=True)", 0) == 1

  # smooth_loop must lift completely to IndexMap(par=True) + IndexReduce!
  st_sm = _trace_operator_counts(par.jit(smooth_loop.fn), q, r, obs)
  assert st_sm["loop lift"].get("ForRange", 0) == 0
  assert st_sm["loop lift"].get("IndexMap(par=True)", 0) == 1

  # rbf_regression_loop outer loop must lift to IndexMap(par=True)
  st_rbf = _trace_operator_counts(par.jit(rbf_regression_loop.fn), q, r, y, np.float32(0.5))
  assert st_rbf["loop lift"].get("IndexMap(par=True)", 0) == 1


# ---------------------------------------------------------------------------
# 4. Negative dependence / soundness tests (must NOT mis-lift!)
# ---------------------------------------------------------------------------


def test_negative_dependences_stay_sequential_and_exact():
  # True RAW loop-carried recurrence
  @par.jit
  def prefix_raw(x):
    out = np.empty(x.shape[0], dtype=np.float64)
    out[0] = x[0]
    for i in range(1, x.shape[0]):
      out[i] = out[i - 1] * 0.9 + x[i]
    return out

  # Anti-dependence (WAR) on mutated input array
  @par.jit
  def shift_inplace(a):
    for i in range(a.shape[0] - 1):
      a[i] = a[i + 1] + 1.0
    return a

  # Non-injective overwrite (last write wins: order-dependent!)
  @par.jit
  def last_write_wins(idx, vals, n):
    out = np.zeros(n, dtype=np.float64)
    for i in range(idx.shape[0]):
      out[idx[i]] = vals[i]
    return out

  # Early exit with break
  @par.jit
  def find_first_gt(x, thresh):
    out = np.zeros(x.shape[0], dtype=np.float64)
    for i in range(x.shape[0]):
      if x[i] > thresh:
        break
      out[i] = x[i]
    return out

  # Potential parameter aliasing (a and b could overlap!)
  @par.jit
  def copy_shifted(dst, src):
    for i in range(dst.shape[0]):
      dst[i] = src[i] + 1.0
    return dst

  x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
  with par.options(verify=True):
    ref_raw = np.empty_like(x)
    ref_raw[0] = x[0]
    for i in range(1, len(x)):
      ref_raw[i] = ref_raw[i - 1] * 0.9 + x[i]
    np.testing.assert_allclose(prefix_raw(x), ref_raw, rtol=1e-12)

    a = x.copy()
    np.testing.assert_allclose(shift_inplace(a), np.array([3.0, 4.0, 5.0, 6.0, 7.0, 6.0]), rtol=1e-12)

    idx = np.array([1, 0, 1, 2, 1], dtype=np.int64)
    vals = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
    np.testing.assert_allclose(last_write_wins(idx, vals, 3), np.array([20.0, 50.0, 40.0]), rtol=1e-12)

    np.testing.assert_allclose(find_first_gt(x, 3.5), np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0]), rtol=1e-12)

    # Overlapping views of the SAME underlying array: must NOT parallelize across i!
    buf = np.zeros(8, dtype=np.float64)
    copy_shifted(buf[1:], buf[:-1])
    np.testing.assert_allclose(buf, np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]), rtol=1e-12)

  # Confirm none of these unsafe loops got lifted to IndexMap/IndexScatter!
  for fn, args in (
    (prefix_raw, (x,)),
    (shift_inplace, (x.copy(),)),
    (last_write_wins, (idx, vals, 3)),
    (find_first_gt, (x, 3.5)),
    (copy_shifted, (buf[1:], buf[:-1])),
  ):
    st = _trace_operator_counts(par.jit(fn.fn), *args)
    assert st["loop lift"].get("IndexMap(par=True)", 0) == 0, f"{fn.fn.__name__} was unsafely lifted to DOALL!"
    assert st["loop lift"].get("IndexScatter(par=True)", 0) == 0, f"{fn.fn.__name__} was unsafely lifted to Scatter!"

  separate = _trace_operator_counts(par.jit(copy_shifted.fn), np.zeros(7), np.zeros(7))
  assert separate["loop lift"].get("IndexMap(par=True)", 0) == 1


def test_lifted_loops_run_on_strict_cuda_simulator(tmp_path):
  import os
  import subprocess
  import sys

  import pytest

  if sys.platform == "win32":
    pytest.skip("CUDA simulator requires a POSIX C++ toolchain")

  script = tmp_path / "sim_loop_lift.py"
  script.write_text(
    """
import numpy as np
import parakeet as par
from examples.algebraic_gallery import (
  gbdt_split_loop,
  gbdt_split_numpy,
  nearest_loop,
  nearest_numpy,
  smooth_loop,
  smooth_numpy,
)

rng = np.random.default_rng(11)
q = rng.standard_normal((32, 8)).astype(np.float32)
r = rng.standard_normal((48, 8)).astype(np.float32)
obs = rng.standard_normal(48).astype(np.float32)
bins = rng.integers(0, 8, size=64).astype(np.int64)
g = rng.standard_normal(64).astype(np.float32)
h = np.abs(rng.standard_normal(64).astype(np.float32)) + 0.1

with par.options(device_threshold=1, device_fallback="error", verify=True):
  np.testing.assert_array_equal(nearest_loop(q, r, _backend="cuda"), nearest_numpy(q, r))
  np.testing.assert_allclose(smooth_loop(q, r, obs, _backend="cuda"), smooth_numpy(q, r, obs), atol=1e-4)
  gl = gbdt_split_loop(bins, g, h, 8, np.float32(1.0), _backend="cuda")
  gn = gbdt_split_numpy(bins, g, h, 8, np.float32(1.0))
  np.testing.assert_allclose(gl[0], gn[0], atol=1e-4)
  assert gl[1] == gn[1]
print("loop-lift-cuda-ok")
""",
    encoding="utf-8",
  )
  env = {**os.environ, "PARAKEET_CUDA_SIMULATE": "1"}
  proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, check=False)
  assert proc.returncode == 0 and "loop-lift-cuda-ok" in proc.stdout, proc.stdout + proc.stderr


def test_guarded_associative_updates_and_coupled_rejection():
  @par.jit
  def independent(x, seed):
    total = seed
    product = 1
    for i in range(len(x)):
      if x[i] > 0:
        total = total + x[i]
        if x[i] < 4:
          product = product * x[i]
      elif x[i] < -1:
        total = total + 2 * x[i]
    return total, product

  @par.jit
  def coupled(x):
    total = 1
    for i in range(len(x)):
      if total < x[i]:
        total = total + x[i]
    return total

  vals = np.array([1, 2, -1, 0, 5, -3, 3], dtype=np.int64)
  for x in (vals, vals[:0]):
    assert independent(x, 7) == independent.fn(x, 7)
    assert coupled(x) == coupled.fn(x)
  traces = {}

  def record(name, f):
    if name == "loop lift":
      traces[f.name] = any(isinstance(s, ir.IndexReduce) for s in ir.walk_stmts(f.body))

  independent.trace_passes(vals, 7, _trace=record)
  coupled.trace_passes(vals, _trace=record)
  assert traces == {"independent": True, "coupled": False}


# ---------------------------------------------------------------------------
# 5. Canonical 2D causal DP loop lifting (nested ForRange -> IndexWavefront)
# ---------------------------------------------------------------------------


def test_2d_causal_dp_loop_lifting_and_soundness_guards(monkeypatch):
  import os

  if os.name == "posix":
    monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def dp_2d(x):
    m, n = x.shape
    dp = np.zeros((m, n), dtype=np.float64)
    for i in range(1, m):
      for j in range(1, n):
        v = x[i, j] + 0.3 * dp[i - 1, j] + 0.2 * dp[i, j - 1] + 0.1 * dp[i - 1, j - 1]
        if v > 0.0:
          v = np.tanh(v)
        dp[i, j] = v
    return dp[m - 1, n - 1]

  @par.jit
  def dp_2d_padded(x):
    m, n = x.shape
    dp = np.zeros((m + 1, n + 1), dtype=np.float64)
    for i in range(1, m + 1):
      for j in range(1, n + 1):
        dp[i, j] = x[i - 1, j - 1] + 0.25 * dp[i - 1, j] + 0.2 * dp[i, j - 1] + 0.15 * dp[i - 1, j - 1]
    return dp[m, n]

  @par.jit
  def dp_escaping(x):
    m, n = x.shape
    dp = np.zeros((m, n), dtype=np.float64)
    for i in range(1, m):
      for j in range(1, n):
        dp[i, j] = x[i, j] + 0.3 * dp[i - 1, j] + 0.2 * dp[i, j - 1]
    return dp

  @par.jit
  def dp_nonzero_border(x):
    m, n = x.shape
    dp = np.zeros((m, n), dtype=np.float64)
    for j in range(n):
      dp[0, j] = 1.0
    for i in range(1, m):
      for j in range(1, n):
        dp[i, j] = x[i, j] + 0.3 * dp[i - 1, j] + 0.2 * dp[i, j - 1]
    return dp[m - 1, n - 1]

  @par.jit
  def dp_interior_read(x):
    m, n = x.shape
    dp = np.zeros((m, n), dtype=np.float64)
    for i in range(1, m):
      for j in range(1, n):
        dp[i, j] = x[i, j] + 0.3 * dp[i - 1, j] + 0.2 * dp[i, j - 1]
    return dp[m - 2, n - 1]

  rng = np.random.default_rng(11605)
  x = rng.normal(size=(8, 9))
  x_tiny = rng.normal(size=(1, 5))

  lifted = {}

  def check_wf(name, f):
    if name == "loop lift":
      lifted[f.name] = any(isinstance(s, ir.IndexWavefront) for s in ir.walk_stmts(f.body))

  for fn in (dp_2d, dp_2d_padded, dp_escaping, dp_nonzero_border, dp_interior_read):
    fn.trace_passes(x, _trace=check_wf)

  assert lifted == {
    "dp_2d": True,
    "dp_2d_padded": True,
    "dp_escaping": False,
    "dp_nonzero_border": False,
    "dp_interior_read": False,
  }

  backends = ("c", "multicore", "cuda") if os.name == "posix" else ("c", "multicore")
  for backend in backends:
    opts = {"backend": backend, "device_threshold": 1, "verify": True}
    if backend == "cuda":
      opts["device_fallback"] = "error"
    with par.options(**opts):
      np.testing.assert_allclose(dp_2d(x), dp_2d.fn(x), rtol=1e-12, atol=1e-12)
      np.testing.assert_allclose(dp_2d(x_tiny), dp_2d.fn(x_tiny), rtol=1e-12, atol=1e-12)
      np.testing.assert_allclose(dp_2d_padded(x), dp_2d_padded.fn(x), rtol=1e-12, atol=1e-12)

  with par.options(verify=True):
    np.testing.assert_allclose(dp_escaping(x), dp_escaping.fn(x), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dp_nonzero_border(x), dp_nonzero_border.fn(x), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dp_interior_read(x), dp_interior_read.fn(x), rtol=1e-12, atol=1e-12)
