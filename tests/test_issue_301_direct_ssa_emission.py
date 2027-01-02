"""Direct Level-0 5-Op Value SSA Emission & SSA-Native Loop Lifting tests (#301 / #253).

Verifies that pure data-parallel functions (maps, reductions, scans, wavefronts,
filters, expands, scatters, views, structured control flow, canonical loops, and
autodiff via ``par.grad`` / ``par.jvp`` / ``par.vjp``) emit verified 5-op
:class:`~parakeet.ssa.ir.Function` directly from the frontend with:

- ``spec.function._ssa_direct_emitted is True``
- ``spec.function._ssa_direct_bailout_reason is None``
- Legacy ``parakeet.ssa.lift`` completely retired
"""

from __future__ import annotations

import importlib.util
from typing import NamedTuple

import numpy as np

import parakeet as par
from parakeet import ssa


class _WeightedPair(NamedTuple):
  weight: np.float64
  weighted_sum: np.float64


class _MaxWithIndex(NamedTuple):
  val: np.float64
  idx: np.int64


class _AffineStep(NamedTuple):
  a: np.float64
  b: np.float64


def _assert_direct(jfn, *args, expected=None, rtol=1e-6, atol=1e-7, **kwargs):
  """Compile and execute ``jfn`` directly via ``DirectSSAEmitter``, asserting zero legacy statements."""
  assert not hasattr(ssa, "lift_ir_to_ssa")
  assert importlib.util.find_spec("parakeet.ssa.lift") is None
  with par.options(verify=True):
    spec = jfn.specialize(*args, **kwargs)
    fn = spec.function
    assert getattr(fn, "_ssa_direct_emitted", False) is True, (
      f"{fn.name} fell back instead of direct SSA emission: reason={getattr(fn, '_ssa_direct_bailout_reason', None)!r}"
    )
    assert getattr(fn, "_ssa_direct_bailout_reason", None) is None
    stats = getattr(fn, "_ssa_lift_stats", None)
    assert isinstance(stats, dict) and stats.get("direct_emitted") is True
    assert stats.get("legacy_stmts") == {}
    got = jfn(*args, **kwargs)
  if expected is not None:
    if isinstance(expected, tuple):
      assert isinstance(got, tuple) and len(got) == len(expected)
      for g, e in zip(got, expected, strict=True):
        np.testing.assert_allclose(g, e, rtol=rtol, atol=atol)
    else:
      np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)
  return spec, got


# ---------------------------------------------------------------------------
# 1. Map: ufuncs, broadcasting, transpose, slice views, par.map
# ---------------------------------------------------------------------------


def test_direct_ssa_map_ufuncs_broadcast_views_and_par_map():
  @par.jit
  def map_ufunc_broadcast(x, bias):
    return np.tanh(x * 2.0 + bias)

  @par.jit
  def map_transpose_and_slices(a):
    t = a.T
    rev = t[::-1, 1::2]
    return rev * rev + 1.0

  @par.jit
  def map_par_map(rows):
    return par.map(lambda r: np.sum(r * r) + np.max(r), rows)

  rng = np.random.default_rng(3011)
  x = rng.normal(size=(8, 6))
  bias = rng.normal(size=(6,))

  spec1, _ = _assert_direct(map_ufunc_broadcast, x, bias, expected=np.tanh(x * 2.0 + bias))
  assert spec1.function._ssa_lift_stats["lifted_ops"]["Map"] >= 1

  spec2, _ = _assert_direct(map_transpose_and_slices, x, expected=(x.T[::-1, 1::2] ** 2) + 1.0)
  assert spec2.function._ssa_lift_stats["lifted_ops"]["Map"] >= 1

  expected_rows = np.array([np.sum(r * r) + np.max(r) for r in x])
  spec3, _ = _assert_direct(map_par_map, x, expected=expected_rows)
  assert spec3.function._ssa_lift_stats["lifted_ops"]["Map"] >= 1


# ---------------------------------------------------------------------------
# 2. Reduce: built-ins, argmin, custom user par.reduce / par.fold, multi-field
# ---------------------------------------------------------------------------


def test_direct_ssa_reduce_builtins_and_custom_multifield():
  @par.jit
  def reduce_builtins(x):
    return np.sum(x), np.max(x), np.argmin(x)

  @par.jit
  def reduce_custom_scalar(x):
    # Custom log-sum-exp style associative combiner (not in any fixed op table)
    return par.reduce(lambda a, b: np.maximum(a, b) + np.log1p(np.exp(-np.abs(a - b))), x)

  @par.jit
  def reduce_custom_multifield(vals, weights):
    def combine(p: _WeightedPair, q: _WeightedPair) -> _WeightedPair:
      return _WeightedPair(p.weight + q.weight, p.weighted_sum + q.weighted_sum)

    res = par.fold(
      lambda i: _WeightedPair(weights[i], weights[i] * vals[i]),
      combine,
      np.arange(len(vals)),
      init=_WeightedPair(0.0, 0.0),
    )
    return res.weighted_sum / res.weight

  rng = np.random.default_rng(3012)
  x = rng.normal(size=(32,))
  w = np.abs(rng.normal(size=(32,))) + 0.1

  spec1, got1 = _assert_direct(reduce_builtins, x)
  assert spec1.function._ssa_lift_stats["lifted_ops"]["Reduce"] >= 3
  np.testing.assert_allclose(got1[0], np.sum(x))
  np.testing.assert_allclose(got1[1], np.max(x))
  assert int(got1[2]) == int(np.argmin(x))

  lse_ref = float(np.log(np.sum(np.exp(x))))
  spec2, _ = _assert_direct(reduce_custom_scalar, x, expected=lse_ref, rtol=1e-10)
  assert spec2.function._ssa_lift_stats["lifted_ops"]["Reduce"] >= 1

  wmean_ref = float(np.sum(w * x) / np.sum(w))
  spec3, _ = _assert_direct(reduce_custom_multifield, x, w, expected=wmean_ref, rtol=1e-10)
  assert spec3.function._ssa_lift_stats["lifted_ops"]["Reduce"] >= 1


# ---------------------------------------------------------------------------
# 3. Recur: np.cumsum, custom multi-field par.scan, 2D & 3D par.wavefront
# ---------------------------------------------------------------------------


def test_direct_ssa_recur_cumsum_custom_scan_and_nd_wavefront():
  @par.jit
  def recur_cumsum(x):
    return np.cumsum(x)

  @par.jit
  def recur_custom_affine_scan(a, b):
    # Linear recurrence y_t = a_t * y_{t-1} + b_t via associative affine composition
    def compose(p: _AffineStep, q: _AffineStep) -> _AffineStep:
      return _AffineStep(q.a * p.a, q.a * p.b + q.b)

    steps = par.map(lambda ai, bi: _AffineStep(ai, bi), a, b)
    scanned = par.scan(compose, steps)
    return scanned.b

  @par.jit
  def recur_wavefront_2d(grid):
    m, n = grid.shape
    return par.wavefront(
      lambda top, left, diag, i, j: grid[i, j] + 0.4 * top + 0.3 * left + 0.1 * diag,
      (m, n),
      0.0,
      0.0,
      init_corner=0.0,
    )

  @par.jit
  def recur_wavefront_3d(vol):
    d0, d1, d2 = vol.shape
    return par.wavefront(
      lambda prev, coords: vol[coords[0], coords[1], coords[2]] + 0.25 * prev[0] + 0.25 * prev[1] + 0.25 * prev[2],
      (d0, d1, d2),
      0.0,
      offsets=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    )

  rng = np.random.default_rng(3013)
  x = rng.normal(size=(24,))
  a = rng.uniform(0.5, 0.95, size=(20,))
  b = rng.normal(size=(20,))

  spec1, _ = _assert_direct(recur_cumsum, x, expected=np.cumsum(x))
  assert spec1.function._ssa_lift_stats["lifted_ops"]["Recur"] >= 1

  ref_y = np.empty_like(b)
  acc = 0.0
  for idx in range(len(b)):
    acc = a[idx] * acc + b[idx]
    ref_y[idx] = acc
  spec2, _ = _assert_direct(recur_custom_affine_scan, a, b, expected=ref_y, rtol=1e-10)
  assert spec2.function._ssa_lift_stats["lifted_ops"]["Recur"] >= 1

  g2 = rng.normal(size=(6, 7))
  ref2 = np.zeros_like(g2)
  for i in range(6):
    for j in range(7):
      top = ref2[i - 1, j] if i > 0 else 0.0
      left = ref2[i, j - 1] if j > 0 else 0.0
      diag = ref2[i - 1, j - 1] if (i > 0 and j > 0) else 0.0
      ref2[i, j] = g2[i, j] + 0.4 * top + 0.3 * left + 0.1 * diag
  spec3, _ = _assert_direct(recur_wavefront_2d, g2, expected=ref2[-1, -1], rtol=1e-10)
  assert spec3.function._ssa_lift_stats["lifted_ops"]["Recur"] >= 1

  g3 = rng.normal(size=(4, 5, 4))
  ref3 = np.zeros_like(g3)
  for i in range(4):
    for j in range(5):
      for k in range(4):
        ref3[i, j, k] = (
          g3[i, j, k]
          + (0.25 * ref3[i - 1, j, k] if i > 0 else 0.0)
          + (0.25 * ref3[i, j - 1, k] if j > 0 else 0.0)
          + (0.25 * ref3[i, j, k - 1] if k > 0 else 0.0)
        )
  spec4, _ = _assert_direct(recur_wavefront_3d, g3, expected=ref3[-1, -1, -1], rtol=1e-10)
  assert spec4.function._ssa_lift_stats["lifted_ops"]["Recur"] >= 1


# ---------------------------------------------------------------------------
# 4. Expand: boolean indexing x[x > 0], par.filter, par.flatmap
# ---------------------------------------------------------------------------


def test_direct_ssa_expand_boolean_index_filter_and_flatmap():
  @par.jit
  def expand_bool_mask(x):
    return x[x > 0.0]

  @par.jit
  def expand_par_filter(x):
    return par.filter(lambda v: v * v > 0.25, x)

  @par.jit
  def expand_par_flatmap(counts):
    return par.flatmap(lambda n: n, lambda n, k: k, counts).values

  rng = np.random.default_rng(3014)
  x = rng.normal(size=(30,))
  counts = np.array([2, 0, 3, 1, 4], dtype=np.int64)

  spec1, _ = _assert_direct(expand_bool_mask, x, expected=x[x > 0.0])
  assert spec1.function._ssa_lift_stats["lifted_ops"]["Expand"] >= 1

  spec2, _ = _assert_direct(expand_par_filter, x, expected=x[x * x > 0.25])
  assert spec2.function._ssa_lift_stats["lifted_ops"]["Expand"] >= 1

  expected_fm = np.concatenate([np.arange(n) for n in counts])
  spec3, _ = _assert_direct(expand_par_flatmap, counts, expected=expected_fm)
  assert spec3.function._ssa_lift_stats["lifted_ops"]["Expand"] >= 1


# ---------------------------------------------------------------------------
# 5. Scatter: scalar + multi-field custom user combiner
# ---------------------------------------------------------------------------


def test_direct_ssa_scatter_scalar_and_multifield_custom_combiner():
  @par.jit
  def scatter_scalar_add(idx, vals, n_bins):
    return par.scatter_reduce(n_bins, idx, vals, lambda a, b: a + b, init=0.0)

  @par.jit
  def scatter_custom_multifield(bins, vals, n_bins):
    def pick_max(a: _MaxWithIndex, b: _MaxWithIndex) -> _MaxWithIndex:
      if b.val > a.val:
        return b
      return a

    n = len(vals)
    items = par.map(lambda i: _MaxWithIndex(vals[i], i), np.arange(n))
    res = par.scatter_reduce(n_bins, bins, items, pick_max, init=_MaxWithIndex(-1e30, -1))
    return res.val, res.idx

  rng = np.random.default_rng(3015)
  bins = rng.integers(0, 8, size=40, dtype=np.int64)
  vals = rng.normal(size=40)

  ref_sum = np.zeros(8, dtype=np.float64)
  np.add.at(ref_sum, bins, vals)
  spec1, _ = _assert_direct(scatter_scalar_add, bins, vals, 8, expected=ref_sum, rtol=1e-10)
  assert spec1.function._ssa_lift_stats["lifted_ops"]["Scatter"] >= 1

  ref_max = np.full(8, -1e30, dtype=np.float64)
  ref_idx = np.full(8, -1, dtype=np.int64)
  for i in range(len(vals)):
    b = int(bins[i])
    if vals[i] > ref_max[b]:
      ref_max[b] = vals[i]
      ref_idx[b] = i
  spec2, got2 = _assert_direct(scatter_custom_multifield, bins, vals, 8)
  assert spec2.function._ssa_lift_stats["lifted_ops"]["Scatter"] >= 1
  np.testing.assert_allclose(got2[0], ref_max, rtol=1e-10)
  np.testing.assert_array_equal(got2[1], ref_idx)


# ---------------------------------------------------------------------------
# 6. Structured If / ForRange / While + SSA-native lift_ssa_loops
# ---------------------------------------------------------------------------


def test_direct_ssa_structured_if_and_loop_lifting():
  @par.jit
  def if_merge_with_view(x, flag):
    if flag:
      y = x * 2.0
    else:
      y = x[::-1]
    return y + 1.0

  @par.jit
  def loop_doall_2d(a):
    m, n = a.shape
    out = np.empty((m, n), dtype=np.float64)
    for i in range(m):
      for j in range(n):
        out[i, j] = a[i, j] * 3.0 - 1.0
    return out

  @par.jit
  def loop_reduce_multi(x):
    total = 0.0
    sq = 0.0
    for i in range(len(x)):
      total += x[i]
      sq += x[i] * x[i]
    return total, sq

  @par.jit
  def loop_reduce_argmin(x):
    best_val = x[0]
    best_idx = 0
    for i in range(1, len(x)):
      if (np.isnan(x[i]) or x[i] < best_val) and not np.isnan(best_val):
        best_val = x[i]
        best_idx = i
    return best_val, best_idx

  @par.jit
  def loop_prefix_recur(x):
    n = len(x)
    out = np.empty(n, dtype=np.float64)
    acc = 0.0
    for i in range(n):
      acc = 0.8 * acc + x[i]
      out[i] = acc
    return out

  @par.jit
  def loop_2d_causal_stencil(x):
    m, n = x.shape
    dp = np.zeros((m, n), dtype=np.float64)
    for i in range(1, m):
      for j in range(1, n):
        dp[i, j] = x[i, j] + 0.3 * dp[i - 1, j] + 0.2 * dp[i, j - 1]
    return dp[m - 1, n - 1]

  @par.jit
  def loop_guarded_scatter(bins, vals, n_bins):
    out = np.zeros(n_bins, dtype=np.float64)
    for i in range(len(vals)):
      if vals[i] > 0.0:
        out[bins[i]] += vals[i]
    return out

  rng = np.random.default_rng(3016)
  x = rng.normal(size=(16,))
  a = rng.normal(size=(6, 7))
  bins = rng.integers(0, 6, size=32, dtype=np.int64)
  vals = rng.normal(size=32)

  _assert_direct(if_merge_with_view, x, True, expected=x * 2.0 + 1.0)
  _assert_direct(if_merge_with_view, x, False, expected=x[::-1] + 1.0)

  spec_map, _ = _assert_direct(loop_doall_2d, a, expected=a * 3.0 - 1.0)
  assert spec_map.function._ssa_lift_stats["lifted_ops"]["Map"] >= 1

  spec_red1, got_red1 = _assert_direct(loop_reduce_multi, x)
  assert spec_red1.function._ssa_lift_stats["lifted_ops"]["Reduce"] >= 1
  np.testing.assert_allclose(got_red1[0], np.sum(x), rtol=1e-10)
  np.testing.assert_allclose(got_red1[1], np.sum(x * x), rtol=1e-10)

  spec_red2, got_red2 = _assert_direct(loop_reduce_argmin, x)
  assert spec_red2.function._ssa_lift_stats["lifted_ops"]["Reduce"] >= 1
  np.testing.assert_allclose(got_red2[0], np.min(x), rtol=1e-10)
  assert int(got_red2[1]) == int(np.argmin(x))

  ref_pref = np.empty_like(x)
  acc = 0.0
  for i in range(len(x)):
    acc = 0.8 * acc + x[i]
    ref_pref[i] = acc
  spec_rec, _ = _assert_direct(loop_prefix_recur, x, expected=ref_pref, rtol=1e-10)
  assert spec_rec.function._ssa_lift_stats["lifted_ops"]["Recur"] >= 1

  ref_dp = np.zeros_like(a)
  for i in range(1, a.shape[0]):
    for j in range(1, a.shape[1]):
      ref_dp[i, j] = a[i, j] + 0.3 * ref_dp[i - 1, j] + 0.2 * ref_dp[i, j - 1]
  spec_wf, _ = _assert_direct(loop_2d_causal_stencil, a, expected=ref_dp[-1, -1], rtol=1e-10)
  assert spec_wf.function._ssa_lift_stats["lifted_ops"]["Recur"] >= 1

  ref_sc = np.zeros(6, dtype=np.float64)
  for i in range(len(vals)):
    if vals[i] > 0.0:
      ref_sc[bins[i]] += vals[i]
  spec_sc, _ = _assert_direct(loop_guarded_scatter, bins, vals, 6, expected=ref_sc, rtol=1e-10)
  assert spec_sc.function._ssa_lift_stats["lifted_ops"]["Scatter"] >= 1


# ---------------------------------------------------------------------------
# 7. Autodiff via frontend_ad.py (grad / jvp / vjp / checkpoint) bypassing lift_ir_to_ssa
# ---------------------------------------------------------------------------


def test_direct_ssa_autodiff_grad_jvp_vjp_bypass_lift():
  def loss_map_reduce(x, w):
    return np.sum(np.tanh(x * w) ** 2)

  def loss_cumsum(x):
    return np.sum(np.cumsum(x) ** 2)

  def loss_scatter(vals, bins):
    s = par.scatter_reduce(6, bins, vals, lambda a, b: a + b, init=0.0)
    return np.sum(s * s)

  def loss_checkpoint(x):
    h = par.checkpoint(lambda z: np.sin(z) * np.cos(z) + z * z)(x)
    return np.sum(h * h)

  @par.jit
  def jit_with_embedded_grad(x, w):
    return par.grad(loss_map_reduce)(x, w)

  @par.jit
  def jit_with_embedded_jvp(x, v):
    return par.jvp(loss_cumsum, (x,), (v,))

  @par.jit
  def jit_with_embedded_vjp_scatter(vals, bins):
    return par.grad(loss_scatter)(vals, bins)

  @par.jit
  def jit_with_embedded_checkpoint_grad(x):
    return par.grad(loss_checkpoint)(x)

  rng = np.random.default_rng(3017)
  x = rng.normal(size=(12,))
  w = rng.normal(size=(12,))
  v = rng.normal(size=(12,))
  bins = rng.integers(0, 6, size=12, dtype=np.int64)

  # Finite-difference helper
  eps = 1e-6

  def _fd(fn, arr, *rest):
    g = np.zeros_like(arr)
    for i in range(arr.size):
      p = arr.copy()
      m = arr.copy()
      p.flat[i] += eps
      m.flat[i] -= eps
      g.flat[i] = (fn(p, *rest) - fn(m, *rest)) / (2.0 * eps)
    return g

  _assert_direct(jit_with_embedded_grad, x, w, expected=_fd(loss_map_reduce, x, w), rtol=1e-5, atol=1e-6)

  # JVP directional derivative check
  jvp_ref = (loss_cumsum(x + eps * v) - loss_cumsum(x - eps * v)) / (2.0 * eps)
  _, (p_val, t_val) = _assert_direct(jit_with_embedded_jvp, x, v)
  np.testing.assert_allclose(p_val, loss_cumsum(x), rtol=1e-10)
  np.testing.assert_allclose(t_val, jvp_ref, rtol=1e-5, atol=1e-6)

  _assert_direct(
    jit_with_embedded_vjp_scatter,
    x,
    bins,
    expected=_fd(
      lambda vv, bb: float(np.sum(np.bincount(bb, weights=vv, minlength=6) ** 2)),
      x,
      bins,
    ),
    rtol=1e-5,
    atol=1e-6,
  )

  _assert_direct(
    jit_with_embedded_checkpoint_grad,
    x,
    expected=_fd(lambda z: float(np.sum((np.sin(z) * np.cos(z) + z * z) ** 2)), x),
    rtol=1e-5,
    atol=1e-6,
  )

  # Top-level par.grad / par.jvp must also run directly through DirectSSAEmitter!
  with par.options(verify=True):
    g_cs = par.grad(loss_cumsum)(x)
    np.testing.assert_allclose(g_cs, _fd(loss_cumsum, x), rtol=1e-5, atol=1e-6)
    p2, t2 = par.jvp(loss_map_reduce, (x, w), (v, np.zeros_like(w)))
    np.testing.assert_allclose(p2, loss_map_reduce(x, w), rtol=1e-10)
    np.testing.assert_allclose(t2, np.dot(_fd(loss_map_reduce, x, w), v), rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 8. Localized LegacyStmt telemetry on irreducible imperative constructs
# ---------------------------------------------------------------------------


def test_direct_ssa_graceful_fallback_telemetry():
  @par.jit
  def early_break_loop(x):
    total = 0.0
    for i in range(len(x)):
      if x[i] < 0.0:
        break
      total += x[i]
    return total

  @par.jit
  def shrinking_view_while(x):
    total = 0.0
    while len(x) > 0:
      total += x[0]
      x = x[2:]
    return total

  arr1 = np.array([1.0, 2.0, 3.0, -1.0, 5.0])
  spec1 = early_break_loop.specialize(arr1)
  assert getattr(spec1.function, "_ssa_direct_emitted", None) is True
  assert getattr(spec1.function, "_ssa_direct_bailout_reason", None) is None
  stats1 = getattr(spec1.function, "_ssa_lift_stats", {})
  assert stats1.get("legacy_stmts", {}).get("ForRange", 0) >= 1
  np.testing.assert_allclose(early_break_loop(arr1), 6.0)

  arr2 = np.arange(9.0)
  spec2 = shrinking_view_while.specialize(arr2)
  assert getattr(spec2.function, "_ssa_direct_emitted", None) is True
  assert getattr(spec2.function, "_ssa_direct_bailout_reason", None) is None
  stats2 = getattr(spec2.function, "_ssa_lift_stats", {})
  assert stats2.get("legacy_stmts", {}).get("While", 0) >= 1
  np.testing.assert_allclose(shrinking_view_while(arr2), 20.0)


def test_direct_ssa_simultaneous_loop_carry_swaps():
  """Simultaneous LoopCarry updates (ping-pong tensor swaps, 3-way rotations,
  and scalar swaps in ForRange and While) must never clobber live sources."""

  @par.jit
  def ping_pong_for(grid, steps):
    u = grid.copy()
    nxt = grid.copy()
    for _ in range(steps):
      nxt[1:-1] = 0.5 * (u[:-2] + u[2:])
      u, nxt = nxt, u
    return u

  @par.jit
  def ping_pong_while(grid, steps):
    u = grid.copy()
    nxt = grid.copy()
    k = 0
    while k < steps:
      nxt[1:-1] = 0.5 * (u[:-2] + u[2:])
      u, nxt = nxt, u
      k += 1
    return u

  @par.jit
  def rotate_three_buffers(x, steps):
    a = x.copy()
    b = x * 2.0
    c = x * 3.0
    for _ in range(steps):
      c[:] = a + b
      a, b, c = b, c, a
    return a, b, c

  @par.jit
  def scalar_swap_fib(n):
    a = 0
    b = 1
    for _ in range(n):
      a, b = b, a + b
    return a, b

  g = np.zeros(16, dtype=np.float64)
  g[0] = 1.0
  g[-1] = 2.0
  ref_u = g.copy()
  ref_nxt = g.copy()
  for _ in range(7):
    ref_nxt[1:-1] = 0.5 * (ref_u[:-2] + ref_u[2:])
    ref_u, ref_nxt = ref_nxt, ref_u

  _assert_direct(ping_pong_for, g, 7, expected=ref_u, rtol=1e-12)
  _assert_direct(ping_pong_while, g, 7, expected=ref_u, rtol=1e-12)

  x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
  ra, rb, rc = x.copy(), x * 2.0, x * 3.0
  for _ in range(5):
    rc = ra + rb
    ra, rb, rc = rb, rc, ra
  _, (ga, gb, gc) = _assert_direct(rotate_three_buffers, x, 5)
  np.testing.assert_allclose(ga, ra, rtol=1e-12)
  np.testing.assert_allclose(gb, rb, rtol=1e-12)
  np.testing.assert_allclose(gc, rc, rtol=1e-12)

  _, (fa, fb) = _assert_direct(scalar_swap_fib, 12)
  assert (int(fa), int(fb)) == (144, 233)


def test_lifted_primitive_scalar_reduction_normalizes_for_simd_pragma():
  """SSA loop lifting normalizes proven primitive binary combiners to combine=[] so
  lowering.hint() attaches ForRange.reduction for SIMD reduction pragmas."""
  from parakeet.syntax import ir

  @par.jit
  def multi_acc_dot(x, y):
    n = len(x)
    sx = np.float32(0.0)
    sy = np.float32(0.0)
    for i in range(n):
      d = x[i] - y[i]
      sx += d * d
      sy += x[i] * y[i]
    return sx, sy

  rng = np.random.default_rng(7)
  x = rng.standard_normal(128).astype(np.float32)
  y = rng.standard_normal(128).astype(np.float32)
  art = par.specialize(multi_acc_dot, (x, y), backend="c")
  reds = [s.reduction for s in ir.walk_stmts(art.function.body) if isinstance(s, ir.ForRange) and s.reduction]
  assert len(reds) == 1 and reds[0][0] == "add" and len(reds[0][1]) == 2
  got_x, got_y = multi_acc_dot(x, y, _backend="c")
  np.testing.assert_allclose(got_x, np.sum((x - y) ** 2), rtol=1e-5)
  np.testing.assert_allclose(got_y, np.sum(x * y), rtol=1e-5)


def test_direct_ssa_emitter_pins_recorded_nodes_and_rolls_back_trials():
  """Regression test: DirectSSAEmitter pins id()-keyed IR nodes and rolls back
  recorded metadata on Elaborator.trial() exit so discarded trial AD records
  can never collide with reused Python object addresses (e.g. ir.Check in jacfwd)."""
  from parakeet.frontend.ssa_emit import DirectSSAEmitter
  from parakeet.ndtypes import Bool
  from parakeet.syntax import ir

  emitter = DirectSSAEmitter()
  snap = emitter.snapshot()
  dummy_stmt = ir.Check(ir.Const(True, Bool), ir.ErrorInfo(ValueError, "err"))
  emitter.record_ad_inline(dummy_stmt, 1, None, [], [])  # type: ignore[arg-type]
  assert id(dummy_stmt) in emitter.inline_ad
  assert emitter.inline_ad[id(dummy_stmt)].start_stmt is dummy_stmt
  emitter.restore(snap)
  assert id(dummy_stmt) not in emitter.inline_ad

  def f(x):
    return np.stack([np.sin(x[0] * x[1]), np.exp(x[1] - x[2]), x[0] + x[2] * x[2]])

  x = np.array([0.7, -0.4, 1.2])
  jf = par.jacfwd(f)(x)
  jr = par.jacrev(f)(x)
  np.testing.assert_allclose(jf, jr, rtol=1e-10, atol=1e-10)


def test_direct_ssa_alloc_map_preserves_full_concat_shape_cpu_and_cuda(tmp_path):
  """Regression test: DirectSSAEmitter must not fuse an Alloc with a smaller partial
  prefix IndexMap (e.g. np.concatenate of a dynamically filtered array + trailing sentinel),
  which previously shrunk the buffer allocation and dropped the last bucket on GPU."""
  import sys
  from collections import defaultdict

  from tests.test_backends import run_script

  @par.jit
  def filter_plus_sentinel(x):
    pos = x[x > 0]
    return np.concatenate((pos, np.array([999], dtype=np.int64)))

  arr = np.array([-1, 3, -2, 7, 5], dtype=np.int64)
  for backend in ("c", "multicore"):
    with par.options(backend=backend, verify=True):
      got = filter_plus_sentinel(arr)
    np.testing.assert_array_equal(got, np.array([3, 7, 5, 999], dtype=np.int64))

  @par.jit
  def grouped_queries(keys, values, queries):
    postings = defaultdict(set)
    for i in range(len(keys)):
      postings[keys[i]].add(values[i])
    return par.map(lambda key: np.sum(postings.get(key, ())), queries)

  rng = np.random.default_rng(147)
  keys = rng.integers(0, 64, size=512, dtype=np.int64)
  values = rng.integers(0, 16, size=keys.shape, dtype=np.int64)
  queries = rng.integers(0, 72, size=256, dtype=np.int64)
  ref_postings: dict[int, set[int]] = defaultdict(set)
  for k, v in zip(keys, values, strict=True):
    ref_postings[int(k)].add(int(v))
  expected = np.array([sum(ref_postings.get(int(q), ())) for q in queries], dtype=np.int64)

  for backend in ("c", "multicore"):
    with par.options(backend=backend, verify=True):
      np.testing.assert_array_equal(grouped_queries(keys, values, queries), expected)

  if sys.platform == "win32":
    return
  script = """
from collections import defaultdict
import numpy as np, parakeet as par
from benchmarks.local_containers import grouped_queries as document_frequency

@par.jit
def grouped_queries(keys, values, queries):
  postings = defaultdict(set)
  for i in range(len(keys)):
    postings[keys[i]].add(values[i])
  return par.map(lambda key: np.sum(postings.get(key, ())), queries)

rng = np.random.default_rng(147)
keys = rng.integers(0, 128, size=1024, dtype=np.int64)
values = rng.integers(0, 16, size=keys.shape, dtype=np.int64)
queries = rng.integers(0, 136, size=512, dtype=np.int64)
postings = defaultdict(set)
for k, v in zip(keys, values, strict=True):
  postings[int(k)].add(int(v))
expected = np.array([sum(postings.get(int(q), ())) for q in queries], dtype=np.int64)
with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
  got = np.asarray(par.to_host(grouped_queries(keys, values, queries)))
  frequencies = np.asarray(par.to_host(document_frequency(keys, values, queries)))
np.testing.assert_array_equal(got, expected)
np.testing.assert_array_equal(frequencies, [len(postings.get(int(q), ())) for q in queries])
"""
  proc = run_script(tmp_path, script, PARAKEET_CUDA_SIMULATE="1")
  assert proc.returncode == 0, proc.stdout + proc.stderr
