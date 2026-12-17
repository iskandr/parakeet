"""Regression tests for loop-invariant phi elision, slice-length/broadcast canonicalization,
inner stencil if-conversion and bounds elimination, and general outer-loop vector strip-mining."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from benchmarks.scientific_suite import jacobi_comp, jacobi_numpy, jacobi_par
from examples.diverse_algorithms import bilateral_filter_comp, bilateral_filter_par


# ---------------------------------------------------------------------------
# 1. Loop-invariant phi elision (including negative aliasing/stride tests)
# ---------------------------------------------------------------------------


@par.jit
def _pingpong_same_layout(a, steps):
  u = a.copy()
  nxt = a.copy()
  n = u.shape[0]
  for _ in range(steps):
    for i in range(1, n - 1):
      nxt[i] = 0.5 * (u[i - 1] + u[i + 1])
    u, nxt = nxt, u
  return u


@par.jit
def _pingpong_diff_offset(a, steps):
  # u and nxt are views with DIFFERENT offsets into the same base array —
  # their offset phis are NOT invariant and must NOT be elided.
  u = a[:-1]
  nxt = a[1:]
  acc = 0.0
  for _ in range(steps):
    acc += u[0]
    u, nxt = nxt, u
  return acc


@par.jit
def _scalar_cycle3_invariant_phi(a, steps):
  s0 = a.shape[0]
  s1 = a.shape[0]
  s2 = a.shape[0]
  acc = 0
  for _ in range(steps):
    acc += s0
    s0, s1, s2 = s1, s2, s0
  return acc


def test_loop_invariant_phi_elision_and_soundness():
  rng = np.random.default_rng(0)
  a = rng.random(32, dtype=np.float64)
  got = _pingpong_same_layout(a, 5)
  u = a.copy()
  nxt = a.copy()
  for _ in range(5):
    nxt[1:-1] = 0.5 * (u[:-2] + u[2:])
    u, nxt = nxt, u
  np.testing.assert_allclose(got, u, rtol=1e-13, atol=1e-13)

  # Different offsets must NOT collapse the phi cycle.
  v = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
  assert _pingpong_diff_offset(v, 4) == pytest.approx(10.0 + 20.0 + 10.0 + 20.0)
  assert _pingpong_diff_offset(v, 5) == pytest.approx(10.0 + 20.0 + 10.0 + 20.0 + 10.0)

  # 3-way invariant scalar phi cycle
  assert _scalar_cycle3_invariant_phi(a, 5) == 32 * 5


# ---------------------------------------------------------------------------
# 2. Slice-length canonicalization & broadcast multiplier stripping
# ---------------------------------------------------------------------------


@par.jit
def _broadcast_unit_axis(a, b):
  # a has shape (1, W), b has shape (H, W) — bmul on axis 0 MUST be preserved!
  return a + b


@par.jit
def _jacobi_step_ref(u):
  return 0.25 * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])


@pytest.mark.parametrize("shape", [(2, 2), (3, 3), (3, 7), (16, 20), (64, 64)])
def test_jacobi_variants_exact_and_fused(shape):
  rng = np.random.default_rng(1)
  grid = rng.random(shape, dtype=np.float64)
  ref = grid.copy()
  nxt = grid.copy()
  for _ in range(6):
    if shape[0] >= 3 and shape[1] >= 3:
      nxt[1:-1, 1:-1] = 0.25 * (ref[:-2, 1:-1] + ref[2:, 1:-1] + ref[1:-1, :-2] + ref[1:-1, 2:])
    ref, nxt = nxt, ref

  np.testing.assert_allclose(jacobi_numpy(grid, 6), ref, rtol=0, atol=0)
  np.testing.assert_allclose(jacobi_par(grid, 6), ref, rtol=0, atol=0)
  np.testing.assert_allclose(jacobi_comp(grid, 6), ref, rtol=0, atol=0)


def test_jacobi_codegen_eliminates_inner_fails_and_temp_alloc():
  grid = np.random.default_rng(2).random((64, 64), dtype=np.float64)
  for name, fn, max_fails, max_allocs in [
    ("jacobi_numpy", jacobi_numpy, 0, 2),
    ("jacobi_par", jacobi_par, 1, 2),
    ("jacobi_comp", jacobi_comp, 0, 2),
  ]:
    src = fn.specialize(grid, 10).source
    idx = src.find("static void parakeet_body_")
    if idx == -1:
      idx = src.find("int parakeet_entry(")
    body = src[idx:]
    assert body.count("parakeet_fail(") <= max_fails, f"{name} kept unexpected parakeet_fail"
    assert body.count("parakeet_alloc(") <= max_allocs, f"{name} kept extra per-step parakeet_alloc"


def test_unit_axis_broadcast_not_misstripped():
  a = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float64)
  b = np.arange(20, dtype=np.float64).reshape(5, 4)
  np.testing.assert_allclose(_broadcast_unit_axis(a, b), a + b)


# ---------------------------------------------------------------------------
# 3. If-conversion soundness & inner bounds elimination
# ---------------------------------------------------------------------------


@par.jit
def _safe_div_branch(a):
  n = len(a)
  out = np.empty(n, dtype=np.int64)

  def _row(i):
    x = a[i]
    if x != 0:
      y = 100 // x
    else:
      y = 0
    out[i] = y

  par.parfor(_row, n)
  return out


@par.jit
def _one_sided_live_branch(a):
  n = len(a)
  out = np.empty(n, dtype=np.int64)

  def _row(i):
    z = 7
    if a[i] > 0:
      z = a[i] * 2
    out[i] = z

  par.parfor(_row, n)
  return out


def test_if_conversion_soundness_trapping_and_one_sided():
  a = np.array([0, 2, 0, 5, -4, 0, 10], dtype=np.int64)
  expected_div = np.array([0 if x == 0 else 100 // x for x in a], dtype=np.int64)
  np.testing.assert_array_equal(_safe_div_branch(a), expected_div)

  expected_one = np.array([x * 2 if x > 0 else 7 for x in a], dtype=np.int64)
  np.testing.assert_array_equal(_one_sided_live_branch(a), expected_one)


# ---------------------------------------------------------------------------
# 4. General outer-loop vector strip-mining (arbitrary non-associative payloads,
#    float32/float64, borders/tails, aliasing guard, varying-bound skip)
# ---------------------------------------------------------------------------


@par.jit
def _custom_nonlinear_stencil_f64(img, radius):
  """User-defined non-associative, non-commutative 2D stencil recurrence."""
  h = img.shape[0]
  w = img.shape[1]
  out = np.empty((h, w), dtype=np.float64)

  def _row(y):
    for x in range(w):
      acc = 0.25
      for dy in range(-radius, radius + 1):
        yy = y + dy
        if yy < 0:
          yy = 0
        elif yy >= h:
          yy = h - 1
        for dx in range(-radius, radius + 1):
          xx = x + dx
          if xx < 0:
            xx = 0
          elif xx >= w:
            xx = w - 1
          v = img[yy, xx]
          # Deliberately non-associative & non-commutative recurrence
          acc = 0.7 * acc + np.sin(v + 0.1 * float(dy - dx)) - 0.05 * acc * acc
      out[y, x] = acc

  par.parfor(_row, h)
  return out


@par.jit
def _aliased_inplace_stencil(src, dst, radius):
  h = src.shape[0]
  w = src.shape[1]

  def _row(y):
    for x in range(w):
      acc = np.float32(0.0)
      for dx in range(-radius, radius + 1):
        xx = x + dx
        if xx < 0:
          xx = 0
        elif xx >= w:
          xx = w - 1
        acc += src[y, xx]
      dst[y, x] = acc

  par.parfor(_row, h)
  return dst


@par.jit
def _triangular_varying_bounds(a):
  n = len(a)
  out = np.empty(n, dtype=np.float64)

  def _row(i):
    acc = 0.0
    for k in range(i + 1):
      acc += a[k]
    out[i] = acc

  par.parfor(_row, n)
  return out


@pytest.mark.parametrize(
  "shape,radius", [((1, 1), 2), ((5, 5), 3), ((17, 15), 3), ((17, 16), 3), ((17, 17), 3), ((20, 33), 4)]
)
def test_bilateral_outer_strip_exact_on_borders_and_tails(shape, radius):
  rng = np.random.default_rng(3)
  img = rng.random(shape, dtype=np.float32)
  r_par = bilateral_filter_par(img, radius, 2.0, 0.1)
  r_comp = bilateral_filter_comp(img, radius, 2.0, 0.1)

  h, w = shape
  ref = np.empty_like(img)
  inv_sr = np.float32(-0.5 / (0.1 * 0.1))
  inv_ss = np.float32(-0.5 / (2.0 * 2.0))
  for y in range(h):
    for x in range(w):
      c = img[y, x]
      ws = np.float32(0.0)
      vs = np.float32(0.0)
      for dy in range(-radius, radius + 1):
        yy = min(max(y + dy, 0), h - 1)
        for dx in range(-radius, radius + 1):
          xx = min(max(x + dx, 0), w - 1)
          val = img[yy, xx]
          diff = val - c
          wt = np.exp(np.float32(dy * dy + dx * dx) * inv_ss + diff * diff * inv_sr)
          ws += wt
          vs += wt * val
      ref[y, x] = vs / ws

  np.testing.assert_allclose(r_par, ref, rtol=1e-5, atol=2e-6)
  np.testing.assert_allclose(r_comp, ref, rtol=1e-5, atol=2e-6)


def test_bilateral_codegen_zero_worker_fails_and_strip_mined():
  img = np.random.default_rng(4).random((64, 64), dtype=np.float32)
  for name, fn in [("bilateral_par", bilateral_filter_par), ("bilateral_comp", bilateral_filter_comp)]:
    src = fn.specialize(img, 6, 3.0, 0.1).source
    i0 = src.find("static void parakeet_body_0")
    i1 = src.find("PARAKEET_EXPORT int32_t parakeet_entry")
    assert i0 != -1 and i1 != -1
    worker = src[i0:i1]
    assert "parakeet_fail(" not in worker, f"{name} worker still has bounds checks"
    assert "_vs0_x0" in worker, f"{name} worker was not outer-loop strip-mined"
    assert "INT64_C(15)))" in worker, f"{name} worker missing interior unclamped fast path"


def test_custom_nonassociative_f64_stencil_strip_mined_exact():
  rng = np.random.default_rng(5)
  img = rng.random((13, 21), dtype=np.float64)
  got = _custom_nonlinear_stencil_f64(img, 2)
  src = _custom_nonlinear_stencil_f64.specialize(img, 2).source
  assert "_vs0_x0" in src

  h, w = img.shape
  ref = np.empty_like(img)
  for y in range(h):
    for x in range(w):
      acc = 0.25
      for dy in range(-2, 3):
        yy = min(max(y + dy, 0), h - 1)
        for dx in range(-2, 3):
          xx = min(max(x + dx, 0), w - 1)
          v = img[yy, xx]
          acc = 0.7 * acc + np.sin(v + 0.1 * float(dy - dx)) - 0.05 * acc * acc
      ref[y, x] = acc
  np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


def test_outer_strip_runtime_alias_guard_and_varying_bounds():
  rng = np.random.default_rng(6)
  # Separate buffers: takes strip-mined fast path
  src = rng.random((8, 40), dtype=np.float32)
  dst = np.empty_like(src)
  got = _aliased_inplace_stencil(src, dst, 2)
  ref = np.empty_like(src)
  for y in range(8):
    for x in range(40):
      ref[y, x] = sum(src[y, min(max(x + dx, 0), 39)] for dx in range(-2, 3))
  np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

  # Same buffer passed as both src and dst: alias guard must prevent strip-mining corruption
  # (runs sequentially per row in scalar order).
  buf_pk = src.copy()
  buf_ref = src.copy()
  _aliased_inplace_stencil(buf_pk, buf_pk, 2)
  for y in range(8):
    for x in range(40):
      buf_ref[y, x] = sum(buf_ref[y, min(max(x + dx, 0), 39)] for dx in range(-2, 3))
  np.testing.assert_allclose(buf_pk, buf_ref, rtol=1e-5, atol=1e-5)

  # Varying inner loop bounds must skip strip-mining and compute exact prefix sums.
  v = rng.random(40, dtype=np.float64)
  np.testing.assert_allclose(_triangular_varying_bounds(v), np.cumsum(v), rtol=1e-13, atol=1e-13)


def test_shrinking_slice_in_while_and_if_convert_simultaneous_swap():
  """Regression tests for loop-mutated slice lengths in while loops and simultaneous swaps
  inside if-converted scalar branches."""

  @par.jit
  def _shrink_sum(x):
    total = 0.0
    while len(x) > 0:
      total += x[0]
      x = x[2:]
    return total

  @par.jit
  def _swap_in_map(a, b, mask):
    n = a.shape[0]
    out = np.empty(n, dtype=np.float64)

    def _row(i):
      x = a[i]
      y = b[i]
      if mask[i] > 0.0:
        x, y = y, x
      else:
        x = x + 1.0
        y = y - 1.0
      out[i] = x * 10.0 + y

    par.parfor(_row, n)
    return out

  arr = np.arange(9.0)
  np.testing.assert_allclose(_shrink_sum(arr), 20.0, rtol=1e-12, atol=1e-12)

  a = np.array([1.0, 2.0, 3.0, 4.0])
  b = np.array([10.0, 20.0, 30.0, 40.0])
  mask = np.array([1.0, 0.0, 1.0, 0.0])
  want = np.array([10.0 * 10.0 + 1.0, 3.0 * 10.0 + 19.0, 30.0 * 10.0 + 3.0, 5.0 * 10.0 + 39.0])
  np.testing.assert_allclose(_swap_in_map(a, b, mask), want, rtol=1e-12, atol=1e-12)
