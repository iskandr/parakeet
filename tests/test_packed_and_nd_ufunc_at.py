"""Tests for general BitPackedArray indexing and N-D / arbitrary-ufunc np.<ufunc>.at."""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as par


def _cuda_usable() -> bool:
  return os.environ.get("PARAKEET_CUDA_SIMULATE") == "1" or par.available_backends().get("cuda") == "ok"


def _backends() -> tuple[str, ...]:
  return ("c", "multicore", "cuda") if _cuda_usable() else ("c", "multicore")


def test_bitpacked_array_and_slice_indexing_python_and_jit():
  rng = np.random.default_rng(903)
  for width in (1, 2, 4):
    for order in ("lsb", "msb"):
      n_words = 16
      words = rng.integers(0, 256, size=n_words, dtype=np.uint8)
      per_word = 8 // width
      offset = 3 if width < 4 else 1
      n_items = n_words * per_word - offset - 2
      view = par.BitPackedArray(words, n_items, width, order=order, item_offset=offset)
      ref = view.unpack()

      idx_1d = np.array([0, 3, -1, n_items // 2, -n_items, n_items - 1], dtype=np.int32)
      idx_2d = np.array([[0, 1, -1], [2, -2, n_items - 1]], dtype=np.int64)
      mask = rng.random(n_items) < 0.35

      # Plain Python path
      np.testing.assert_array_equal(view[idx_1d], ref[idx_1d])
      np.testing.assert_array_equal(view[idx_2d], ref[idx_2d])
      np.testing.assert_array_equal(view[mask], ref[mask])
      np.testing.assert_array_equal(view[2:11].unpack(), ref[2:11])
      np.testing.assert_array_equal(view[1:15:3], ref[1:15:3])
      np.testing.assert_array_equal(view[::-2], ref[::-2])

      # Compiled JIT path
      @par.jit
      def gather_1d(v, ids):
        return v[ids]

      @par.jit
      def gather_2d(v, ids):
        return v[ids]

      @par.jit
      def gather_mask(v, m):
        return v[m]

      @par.jit
      def gather_slice(v):
        return v[1:15:3], v[::-2], v[2:11].unpack()

      with par.options(backend="multicore", num_threads=2):
        np.testing.assert_array_equal(gather_1d(view, idx_1d), ref[idx_1d])
        np.testing.assert_array_equal(gather_2d(view, idx_2d), ref[idx_2d])
        np.testing.assert_array_equal(gather_mask(view, mask), ref[mask])
        s1, s2, s3 = gather_slice(view)
        np.testing.assert_array_equal(s1, ref[1:15:3])
        np.testing.assert_array_equal(s2, ref[::-2])
        np.testing.assert_array_equal(s3, ref[2:11])

      if _cuda_usable():
        with par.options(backend="cuda"):
          np.testing.assert_array_equal(np.asarray(gather_1d(view, idx_1d)), ref[idx_1d])
          np.testing.assert_array_equal(np.asarray(gather_2d(view, idx_2d)), ref[idx_2d])


def test_bitpacked_array_indexing_oob_and_parallel_lift():
  words = np.arange(32, dtype=np.uint8)
  view = par.BitPackedArray(words, 100, 2, order="msb", item_offset=3)

  @par.jit
  def gather(v, ids):
    return v[ids]

  spec = gather.specialize(view, np.arange(16, dtype=np.int32), _backend="multicore")
  assert "parallel[" in str(spec.ir)

  with pytest.raises(IndexError):
    gather(view, np.array([0, 100], dtype=np.int32))
  with pytest.raises(IndexError):
    gather(view, np.array([-101], dtype=np.int32))


def test_ufunc_at_nd_destination_and_ad():
  rng = np.random.default_rng(42)
  n_nodes, n_edges, feat = 24, 96, 8
  src = rng.integers(0, n_nodes, size=n_edges, dtype=np.int64)
  dst = rng.integers(0, n_nodes, size=n_edges, dtype=np.int64)
  x = rng.standard_normal((n_nodes, feat)).astype(np.float32)
  w = rng.standard_normal((feat, feat)).astype(np.float32)

  @par.jit
  def msg_pass(s, d, h, weight):
    mapped = h @ weight
    out = np.zeros_like(mapped)
    np.add.at(out, d, mapped[s])
    return out

  expected = np.zeros((n_nodes, feat), dtype=np.float32)
  np.add.at(expected, dst, (x @ w)[src])

  for backend in _backends():
    with par.options(backend=backend, num_threads=2):
      np.testing.assert_allclose(np.asarray(msg_pass(src, dst, x, w)), expected, rtol=1e-5, atol=1e-5)

  # N-D tuple indexing + full-slice indexing + broadcasting
  rows = rng.integers(-6, 6, size=40, dtype=np.int64)
  cols = rng.integers(-5, 5, size=40, dtype=np.int64)
  vals = rng.standard_normal(40).astype(np.float64)

  @par.jit
  def scatter_2d_tuple(r, c, v):
    grid = np.zeros((6, 5), dtype=np.float64)
    np.add.at(grid, (r, c), v)
    return grid

  ref_grid = np.zeros((6, 5), dtype=np.float64)
  np.add.at(ref_grid, (rows, cols), vals)
  for backend in _backends():
    with par.options(backend=backend, num_threads=2):
      np.testing.assert_allclose(np.asarray(scatter_2d_tuple(rows, cols, vals)), ref_grid, rtol=1e-12, atol=1e-12)

  @par.jit
  def scatter_slice_col(c, v):
    grid = np.zeros((4, 5), dtype=np.float64)
    np.add.at(grid, (slice(None), c), v)
    return grid

  col_vals = rng.standard_normal((4, 40)).astype(np.float64)
  ref_col = np.zeros((4, 5), dtype=np.float64)
  np.add.at(ref_col, (slice(None), cols), col_vals)
  np.testing.assert_allclose(scatter_slice_col(cols, col_vals), ref_col, rtol=1e-12, atol=1e-12)

  # Autodiff (value_and_grad + jvp) through 2-D np.add.at (atomistic angular energy pattern)
  pos = rng.uniform(0.5, 4.5, size=(12, 3))
  e_src = np.array([0, 1, 2, 3, 4, 5, 0, 2, 4, 6, 8, 10], dtype=np.int64)
  e_dst = np.array([1, 2, 3, 4, 5, 0, 3, 5, 7, 9, 11, 1], dtype=np.int64)
  shifts = np.zeros((len(e_src), 3), dtype=np.float64)
  side = 6.0

  def angular_plain(p, s, d, sh):
    disp = p[d] - p[s] + sh * side
    r2 = np.sum(disp * disp, axis=1)
    mom = np.zeros_like(p)
    np.add.at(mom, s, disp * (np.exp(-r2) / np.sqrt(r2))[:, None])
    return 0.5 * np.sum(mom * mom)

  # Analytical reference
  disp = pos[e_dst] - pos[e_src] + shifts * side
  r2 = np.sum(disp * disp, axis=1)
  rad = np.exp(-r2) / np.sqrt(r2)
  mom_ref = np.zeros_like(pos)
  np.add.at(mom_ref, e_src, disp * rad[:, None])
  e_ref = 0.5 * np.sum(mom_ref * mom_ref)
  adj = mom_ref[e_src]
  deriv = rad[:, None] * (adj - disp * ((2.0 + 1.0 / r2) * np.sum(disp * adj, axis=1))[:, None])
  g_ref = np.zeros_like(pos)
  np.add.at(g_ref, e_src, -deriv)
  np.add.at(g_ref, e_dst, deriv)

  vg = par.value_and_grad(angular_plain)
  for backend in _backends():
    with par.options(backend=backend, num_threads=2):
      val, grad = vg(pos, e_src, e_dst, shifts)
      np.testing.assert_allclose(float(val), e_ref, rtol=1e-10, atol=1e-10)
      np.testing.assert_allclose(np.asarray(grad), g_ref, rtol=1e-10, atol=1e-10)


def test_ufunc_at_general_combiners_and_views():
  idx = np.array([0, 2, 0, 1, 2, 0], dtype=np.int64)
  vals = np.array([1.5, -0.5, 2.0, 0.25, 1.0, -1.0], dtype=np.float64)
  ivals = np.array([0b1010, 0b0110, 0b0011, 0b1100, 0b1111, 0b0101], dtype=np.int64)

  @par.jit
  def general_ops(i, vf, vi):
    a_lse = np.full(3, -np.inf, dtype=np.float64)
    np.logaddexp.at(a_lse, i, vf)

    a_sub = np.full(3, 10.0, dtype=np.float64)
    np.subtract.at(a_sub, i, vf)

    a_xor = np.zeros(3, dtype=np.int64)
    np.bitwise_xor.at(a_xor, i, vi)

    a_or = np.zeros(3, dtype=np.int64)
    np.bitwise_or.at(a_or, i, vi)

    # View slice target with non-zero offset
    big = np.zeros(8, dtype=np.float64)
    sub = big[2:5]
    np.add.at(sub, i, vf)
    return a_lse, a_sub, a_xor, a_or, big

  ref_lse = np.full(3, -np.inf, dtype=np.float64)
  np.logaddexp.at(ref_lse, idx, vals)
  ref_sub = np.full(3, 10.0, dtype=np.float64)
  np.subtract.at(ref_sub, idx, vals)
  ref_xor = np.zeros(3, dtype=np.int64)
  np.bitwise_xor.at(ref_xor, idx, ivals)
  ref_or = np.zeros(3, dtype=np.int64)
  np.bitwise_or.at(ref_or, idx, ivals)
  ref_big = np.zeros(8, dtype=np.float64)
  np.add.at(ref_big[2:5], idx, vals)

  for backend in _backends():
    with par.options(backend=backend, num_threads=2):
      lse, sub, xor_o, or_o, big = general_ops(idx, vals, ivals)
      np.testing.assert_allclose(np.asarray(lse), ref_lse, rtol=1e-12, atol=1e-12)
      np.testing.assert_allclose(np.asarray(sub), ref_sub, rtol=1e-12, atol=1e-12)
      np.testing.assert_array_equal(np.asarray(xor_o), ref_xor)
      np.testing.assert_array_equal(np.asarray(or_o), ref_or)
      np.testing.assert_allclose(np.asarray(big), ref_big, rtol=1e-12, atol=1e-12)


def test_numpy_repeat_array_repeats_1d_nd_and_ad():
  x1 = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
  reps = np.array([2, 0, 3, 1], dtype=np.int64)
  x2 = np.arange(12, dtype=np.float64).reshape(4, 3)
  reps_ax1 = np.array([1, 2, 0], dtype=np.int64)

  @par.jit
  def rep_all(a1, a2, r, r1):
    return (
      np.repeat(a1, r),
      np.repeat(a2, r, axis=0),
      np.repeat(a2, r1, axis=1),
      np.repeat(a1, np.array([2], dtype=np.int64)),
    )

  ref0 = np.repeat(x1, reps)
  ref1 = np.repeat(x2, reps, axis=0)
  ref2 = np.repeat(x2, reps_ax1, axis=1)
  ref3 = np.repeat(x1, np.array([2], dtype=np.int64))

  for backend in _backends():
    with par.options(backend=backend, num_threads=2, device_threshold=1, device_fallback="error"):
      o0, o1, o2, o3 = rep_all(x1, x2, reps, reps_ax1)
      np.testing.assert_array_equal(np.asarray(o0), ref0)
      np.testing.assert_array_equal(np.asarray(o1), ref1)
      np.testing.assert_array_equal(np.asarray(o2), ref2)
      np.testing.assert_array_equal(np.asarray(o3), ref3)

  def rep_loss(a1, r):
    out = np.repeat(a1, r)
    return np.sum(out * out)

  grad_actual = par.grad(rep_loss)(x1, reps)
  np.testing.assert_allclose(grad_actual, 2.0 * x1 * reps, rtol=1e-12, atol=1e-12)

  with pytest.raises(ValueError):
    rep_all(x1, x2, np.array([1, -1, 2, 0], dtype=np.int64), reps_ax1)
  with pytest.raises(ValueError):
    rep_all(x1, x2, np.array([1, 2], dtype=np.int64), reps_ax1)


def test_nested_sequential_reduce_vjp_propagates_later_reduce_cotangent():
  """Regression test: sequential nested ssa.Reduce ops inside ssa.Map must accumulate
  cotangents flowing from later reduces back into earlier materialized reduces."""
  x = np.array([1.0, 3.0, 2.0, 0.5, 4.0, -1.0], dtype=np.float64)
  offs = np.array([0, 3, 6], dtype=np.int64)

  # Case 1: non-yielded max `m` read by later sum `exp(col - m)` AND post-op `m + log(...)`
  def seg_lse_comp(vals, ptr):
    def one(i):
      col = vals[ptr[i] : ptr[i + 1]]
      m = np.max(col)
      return m + np.log(np.sum(np.exp(col - m)))

    return np.sum([one(i) for i in range(len(ptr) - 1)])

  # Case 2: non-cancelling nonlinear coupling `m * sum(exp(col - m))`
  def seg_coupled_comp(vals, ptr):
    def one(i):
      col = vals[ptr[i] : ptr[i + 1]]
      m = np.max(col)
      return m * np.sum(np.exp(col - m))

    return np.sum([one(i) for i in range(len(ptr) - 1)])

  # Case 3: direct yield of earlier reduce alongside later reduce reading it
  def seg_direct_yield(vals, ptr):
    def one(i):
      col = vals[ptr[i] : ptr[i + 1]]
      m = np.max(col)
      s = np.sum(np.exp(col - m))
      return m, s

    ms, ss = [one(i) for i in range(len(ptr) - 1)]
    return np.sum(ms + np.log(ss))

  def fd_grad(fn, arr):
    eps = 1e-6
    g = np.zeros_like(arr)
    for k in range(len(arr)):
      p = arr.copy()
      m = arr.copy()
      p[k] += eps
      m[k] -= eps
      g[k] = (fn(p, offs) - fn(m, offs)) / (2.0 * eps)
    return g

  def ref_lse(v, ptr):
    tot = 0.0
    for i in range(len(ptr) - 1):
      c = v[ptr[i] : ptr[i + 1]]
      mx = np.max(c)
      tot += mx + np.log(np.sum(np.exp(c - mx)))
    return tot

  def ref_coupled(v, ptr):
    tot = 0.0
    for i in range(len(ptr) - 1):
      c = v[ptr[i] : ptr[i + 1]]
      mx = np.max(c)
      tot += mx * np.sum(np.exp(c - mx))
    return tot

  for fn, ref_fn in (
    (seg_lse_comp, ref_lse),
    (seg_coupled_comp, ref_coupled),
    (seg_direct_yield, ref_lse),
  ):
    expected = fd_grad(ref_fn, x)
    for backend in ("c", "multicore"):
      with par.options(backend=backend, num_threads=2):
        actual = par.grad(fn)(x, offs)
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_repeated_reduction_yields_accumulate_all_gradients(backend):
  def loss(vals, ptr, left, right):
    def one(i):
      m = np.sum(vals[ptr[i] : ptr[i + 1]])
      return m, m

    a, b = [one(i) for i in range(len(ptr) - 1)]
    return np.sum(left * a + right * b)

  def dependent(vals, ptr, left, right):
    def one(i):
      c = vals[ptr[i] : ptr[i + 1]]
      m = np.max(c)
      s = np.sum(c * m)
      return m, m, s

    a, b, d = [one(i) for i in range(len(ptr) - 1)]
    return np.sum(left * a + right * b + d)

  x = np.array([1.0, 3.0, 2.0, 0.5, 4.0, -1.0])
  ptr = np.array([0, 3, 6])
  with par.options(backend=backend, disk_cache=False, num_threads=2):
    for fn in (loss, dependent):
      vg = par.value_and_grad(fn)
      for a, b in ((1.0, 2.0), (2.0, 1.0), (0.0, 3.0), (1.0, 1.0)):
        value, grad = vg(x, ptr, a, b)
        expected = np.full_like(x, a + b)
        if fn is dependent:
          expected[:3] = 3
          expected[3:] = 4
          expected[[1, 4]] += np.array([6.0, 3.5]) + a + b

        def reference(y):
          total = 0.0
          for c in np.split(y, 2):
            m = np.max(c) if fn is dependent else np.sum(c)
            total += (a + b) * m + (np.sum(c * m) if fn is dependent else 0.0)
          return total

        numerical = np.array([(reference(x + v) - reference(x - v)) / 2e-5 for v in np.eye(x.size) * 1e-5])
        np.testing.assert_allclose(value, reference(x))
        np.testing.assert_allclose(grad, expected)
        np.testing.assert_allclose(grad, numerical, atol=1e-8)


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_sliced_repeat_counts(backend):
  @par.jit
  def flat(x, counts, k):
    return np.repeat(x, counts[:k])

  @par.jit
  def named(x, counts, k):
    return np.repeat(x, counts[:k], axis=1)

  def loss(x, counts, k):
    return np.sum(np.repeat(x, counts[:k], axis=1))

  x = np.arange(6.0).reshape(2, 3)
  counts = np.array([2, 1, 0, 1, 2, 0])
  with par.options(backend=backend):
    for k in (1, 6):
      np.testing.assert_array_equal(flat(x, counts, k), np.repeat(x, counts[:k]))
    for k in (1, 3):
      np.testing.assert_array_equal(named(x, counts, k), np.repeat(x, counts[:k], axis=1))
      np.testing.assert_allclose(par.grad(loss)(x, counts, k), np.broadcast_to(counts[:k], x.shape))
    for k in (0, 1):
      assert named(x[:, :0], counts, k).shape == (2, 0)
    with pytest.raises(ValueError):
      flat(x, counts, 2)
    with pytest.raises(ValueError):
      named(x, -counts, 1)
    assert flat(x, counts[2:], 1).size == 0


@pytest.mark.parametrize("order", ["msb", "lsb"])
def test_packed_runtime_steps(order):
  v = par.BitPackedArray(np.arange(8, dtype=np.uint8), 20, 2, item_offset=2, order=order)
  ref = v.unpack()
  assert np.shares_memory(v[1:6].words, v.words)
  with pytest.raises(TypeError):
    v[1.5:6]
  with pytest.raises(TypeError):
    v.window(1.5, 6)

  @par.jit
  def dynamic(x, step):
    return x[::step], x[:-1:step], x[18:2:step]

  for backend in _backends():
    with par.options(backend=backend):
      for step in (-2, -1, 1, 3):
        for arr, expected in zip(dynamic(v, step), (ref[::step], ref[:-1:step], ref[18:2:step]), strict=True):
          np.testing.assert_array_equal(np.asarray(arr), expected)
      with pytest.raises(ValueError):
        dynamic(v, 0)


def test_ufunc_at_converts_after_each_update():
  def arithmetic(a, i, b):
    m, s = a.copy(), a.copy()
    np.multiply.at(m, i, b)
    np.subtract.at(s, i, b)
    return m, s

  def logical(a, i, b):
    x, y = a.copy(), a.copy()
    np.logical_or.at(x, i, b)
    np.bitwise_or.at(y, i, b)
    return x, y

  arr = np.array([10, 20, 30])
  indices = np.array([0, 0, 2])
  values = np.array([1.5, 0.5, 2.25])
  for backend in _backends():
    with par.options(backend=backend, disk_cache=False, num_threads=2, device_threshold=1, device_fallback="error"):
      for fn, x, b in [
        (arithmetic, arr, values),
        (arithmetic, arr, 1.5),
        (arithmetic, arr, values[:1]),
        (logical, arr, indices),
        (logical, arr < 20, indices > 0),
      ]:
        expected = fn(x, indices, b)
        got = par.jit(fn)(x, indices, b)
        for result, ref in zip(got, expected, strict=True):
          np.testing.assert_array_equal(np.asarray(result), ref, strict=True)
