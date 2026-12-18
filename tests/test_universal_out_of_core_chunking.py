"""Comprehensive tests for Universal Out-of-Core Operator Tiling & Chunking (Step 2).

Covers:
1. ``mean`` & ``par.grad(mean(...))`` weighted chunk merging (``(sum, count)`` monoid
   accumulated in float64) across uneven chunks with short final tails.
2. Cross-axis ``K``-reduction chunking (``A[:, k0:k1] @ B[k0:k1, :]``) and 2D nested
   output chunking (huge ``(M, N)`` matmul, pairwise distance, and 2D elementwise map).
3. ``IndexScatter`` out-of-core chunking: fresh identity-initialized targets
   (``add``, ``mul``, ``min``, ``max``), passed-target copy-chain (non-zero init applied
   once without mutating caller), and in-place scatter.
4. ``IndexFilter`` (1D/2D masked selection, ``par.filter``, empty chunks) &
   ``IndexExpand`` (``np.repeat``, ``par.flatmap`` values and ``RaggedArray``, empty chunks).
5. ``tools/modal_oom_stress.py`` ``--auto-budget`` mode (``memory_budget="auto"`` with zero
   explicit ``vram_budget_bytes``).
6. Strict negative soundness tests ensuring nonlinear uses of ``N``, global coordinates,
   Bessel-corrected ``N - 1``, ``exp(mean(x))``, ``max(x) / len(x)``, raw ``np.nonzero``
   indices, non-identity fresh scatter inits, and non-independent 2D ops cleanly raise
   ``MemoryError`` rather than silently miscompiling.
"""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.transforms import memory_budget as mb

# ---------------------------------------------------------------------------
# Top-level JIT workloads (Parakeet reads clean Python source from module)
# ---------------------------------------------------------------------------


@par.jit
def _j_mean_1d(x):
  return np.mean(x)


@par.jit
def _j_mean_axis0(x):
  return np.mean(x, axis=0)


@par.jit
def _j_mean_all_2d(x):
  return np.mean(x)


@par.jit
def _j_mean_sq_plus1(x):
  return np.mean(x * x + np.float32(1.0))


@par.jit
def _j_sum_times_inv_n(x):
  return np.sum(x) * (np.float32(1.0) / np.float32(len(x)))


@par.jit
def _j_sum_and_mean_tuple(x):
  return np.sum(x), np.mean(x)


def _mlp_mean_sq_loss(x, w1, w2):
  return np.mean((np.maximum(x @ w1, np.float32(0.0)) @ w2) ** 2)


_grad_mlp_mean_sq = par.grad(_mlp_mean_sq_loss, argnum=(1, 2))
_vg_mlp_mean_sq = par.value_and_grad(_mlp_mean_sq_loss, argnum=(1, 2))


@par.jit
def _j_grad_mlp_mean_sq(x, w1, w2):
  return _grad_mlp_mean_sq(x, w1, w2)


@par.jit
def _j_vg_mlp_mean_sq(x, w1, w2):
  return _vg_mlp_mean_sq(x, w1, w2)


@par.jit
def _j_matmul(a, b):
  return a @ b


@par.jit
def _j_pairwise_sqdist(q, r):
  return np.sum((q[:, None, :] - r[None, :, :]) ** 2, axis=-1)


@par.jit
def _j_elemwise_2d(x, y):
  return x * np.float32(2.5) + y


@par.jit
def _j_softmax_matmul(a, b):
  z = a @ b
  m = np.max(z, axis=-1, keepdims=True)
  e = np.exp(z - m)
  return e / np.sum(e, axis=-1, keepdims=True)


@par.jit
def _j_scatter_add_zero(idx, vals):
  h = np.zeros(32, dtype=np.float32)
  np.add.at(h, idx, vals)
  return h


@par.jit
def _j_scatter_add_transformed(idx, vals):
  h = np.zeros(32, dtype=np.float32)
  np.add.at(h, idx, vals * np.float32(2.0) + np.float32(1.0))
  return h


@par.jit
def _j_scatter_add_api(idx, vals):
  return par.scatter_add(32, idx, vals)


@par.jit
def _j_scatter_max_api(idx, vals):
  return par.scatter_reduce(32, idx, vals, op="max")


@par.jit
def _j_scatter_min_api(idx, vals):
  return par.scatter_reduce(32, idx, vals, op="min")


@par.jit
def _j_scatter_mul_api(idx, vals):
  return par.scatter_reduce(32, idx, vals, op="mul")


@par.jit
def _j_scatter_copy_chain(h, idx, vals):
  out = h.copy()
  np.add.at(out, idx, vals)
  return out


@par.jit
def _j_scatter_inplace(h, idx, vals):
  np.add.at(h, idx, vals)
  return h


@par.jit
def _j_filter_gt(x):
  return x[x > np.float32(0.5)]


@par.jit
def _j_filter_2d_mask(x, mask):
  return x[mask]


@par.jit
def _j_par_filter(x):
  return par.filter(lambda v: v > np.float32(0.5), x)


@par.jit
def _j_repeat_1d(x):
  return np.repeat(x, 3)


@par.jit
def _j_repeat_2d(x):
  return np.repeat(x, 3, axis=0)


@par.jit
def _j_flatmap_values(x, counts):
  r = par.flatmap(lambda v, c: c, lambda v, c, k: v + np.float32(k), x, counts)
  return r.values


@par.jit
def _j_flatmap_ragged(x, counts):
  return par.flatmap(lambda v, c: c, lambda v, c, k: v + np.float32(k), x, counts)


# Negative soundness workloads (MUST raise MemoryError under tight budget)


@par.jit
def _j_bad_add_len(x):
  return x + np.float32(len(x))


@par.jit
def _j_bad_sin_len(x):
  return np.sum(x) + np.sin(np.float32(len(x)))


@par.jit
def _j_bad_exp_mean(x):
  return np.exp(np.mean(x))


@par.jit
def _j_bad_mean_sq(x):
  m = np.mean(x)
  return m * m


@par.jit
def _j_bad_mean_plus_arange(x):
  return np.mean(x) + np.arange(len(x), dtype=np.float32)


@par.jit
def _j_bad_bessel_n_minus_1(x):
  return np.sum(x) / np.float32(len(x) - 1)


@par.jit
def _j_bad_max_div_len(x):
  return np.max(x) / np.float32(len(x))


@par.jit
def _j_bad_nonzero(x):
  return np.nonzero(x > np.float32(0.0))


@par.jit
def _j_bad_scatter_nonid_add(idx, vals):
  h = np.full(32, np.float32(5.0), dtype=np.float32)
  np.add.at(h, idx, vals)
  return h


@par.jit
def _j_bad_scatter_nonid_mul(idx, vals):
  h = np.full(32, np.float32(2.0), dtype=np.float32)
  np.multiply.at(h, idx, vals)
  return h


@par.jit
def _j_bad_scatter_global_coord(idx):
  h = np.zeros(32, dtype=np.float32)
  np.add.at(h, idx, np.arange(len(idx), dtype=np.float32))
  return h


# Audit regression workloads (Findings 1-10)


@par.jit
def _j_bad_map_x_plus_x0(x):
  return x + x[0]


@par.jit
def _j_bad_reduce_sum_x_minus_x0(x):
  return np.sum(x - x[0])


@par.jit
def _j_bad_scan_cumsum_x_minus_x0(x):
  return np.cumsum(x - x[0])


@par.jit
def _j_bad_filter_x_gt_x0(x):
  return x[x > x[0]]


@par.jit
def _j_bad_scatter_vals_plus_vals0(h, idx, vals):
  np.add.at(h, idx, vals + vals[0])
  return h


@par.jit
def _j_bad_flatmap_plus_x0(x, counts):
  return par.flatmap(lambda v, c: c, lambda v, c, k: v + x[0] + np.float32(k), x, counts).values


@par.jit
def _j_bad_repeat_plus_x0(x):
  return np.repeat(x, 2) + x[0]


@par.jit
def _j_bad_matmul_plus_a00(a, b):
  return (a @ b) + a[0, 0]


@par.jit
def _j_bad_map2d_plus_x00(x2d):
  return x2d + x2d[0, 0]


@par.jit
def _j_dup_sum_and_2x(x):
  s = np.sum(x)
  return s, s * np.float32(2.0)


@par.jit
def _j_dup_mean_and_2x(x):
  m = np.mean(x)
  return m, m * np.float32(2.0)


@par.jit
def _j_dup_sum_axis0_pair(x):
  s = np.sum(x, axis=0)
  return s, s


@par.jit
def _j_int64_sum_scale_f64(x):
  return np.sum(x) * np.float64(0.25)


@par.jit
def _j_int64_sum_axis0_scale_f64(x):
  return np.sum(x, axis=0) * np.float64(0.25)


@par.jit
def _j_bad_lossy_int32_sum(x):
  return np.int32(np.sum(x))


@par.jit
def _j_bad_case_b_nonlinear_epilogue(x):
  out = np.empty(x.shape[1], dtype=np.float32)
  for j in range(x.shape[1]):
    s = np.sum(x[:, j])
    c = s + np.float32(1.0)
    out[j] = s / c
  return out


@par.jit
def _j_bad_scatter_inplace_read_h0(h, idx, vals):
  s = h[0]
  np.add.at(h, idx, vals + s)
  return h


@par.jit
def _j_bad_scatter_inplace_fill_before(h, idx, vals):
  h[:] = np.float32(5.0)
  np.add.at(h, idx, vals)
  return h


@par.jit
def _j_bad_scatter_inplace_scale_before(h, idx, vals):
  h[:] = h * np.float32(2.0)
  np.add.at(h, idx, vals)
  return h


@par.jit
def _j_bad_shift_axis1_stride1(x):
  flat = x.reshape(-1)
  m = x.shape[0]
  n = x.shape[1]
  out = np.empty((m - 1, n), dtype=np.float32)
  for i in range(m - 1):
    for j in range(n):
      out[i, j] = flat[i * n + j + 1]
  return out


@par.jit
def _j_bad_repeat_tainted_coord(x):
  n = x.shape[0]
  m = n * 2
  out = np.empty(m, dtype=np.float32)
  for i in range(m):
    out[i] = x[i // 2] + np.float32(i)
  return out


@par.jit
def _j_flatmap_kwarg_k(x, k=1):
  return par.flatmap(lambda v: k, lambda v, j: v + np.float32(j), x).values


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _spy_chunks(monkeypatch):
  """Spy on ``mb._run_chunk_direct`` returning a list of chunk argument shape tuples."""
  seen: list[tuple] = []
  orig = mb._run_chunk_direct

  def _wrapped(jfn, chunk_args, backend_name):
    seen.append(tuple(a.shape if isinstance(a, np.ndarray) else a for a in chunk_args))
    return orig(jfn, chunk_args, backend_name)

  monkeypatch.setattr(mb, "_run_chunk_direct", _wrapped)
  return seen


def _numpy_mlp_mean_sq_grad_ref(x: np.ndarray, w1: np.ndarray, w2: np.ndarray):
  """Independent float64 NumPy reference for value & grad of mean((relu(x @ w1) @ w2) ** 2)."""
  x64 = x.astype(np.float64)
  w1_64 = w1.astype(np.float64)
  w2_64 = w2.astype(np.float64)
  z = x64 @ w1_64
  h = np.maximum(z, 0.0)
  y = h @ w2_64
  n_elem = float(y.size)
  loss = float(np.sum(y * y) / n_elem)
  dy = (2.0 / n_elem) * y
  dw2 = h.T @ dy
  dh = dy @ w2_64.T
  dz = dh * (z >= 0.0)
  dw1 = x64.T @ dz
  return np.float32(loss), dw1.astype(np.float32), dw2.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Weighted-mean (`mean` and `par.grad(mean)`) tests
# ---------------------------------------------------------------------------


def test_mean_variants_uneven_chunks_and_short_tail(monkeypatch):
  """Verify np.mean(x), np.mean(x, axis=0), np.mean(x) 2D, np.mean(x*x+1), reciprocal form,
  and mixed (sum, mean) tuple with uneven chunks and a heavy short final tail."""
  rng = np.random.default_rng(202601)
  x1 = rng.normal(size=(4003,)).astype(np.float32)
  x1[-137:] *= np.float32(15.0)  # heavy short tail: unweighted mean fails loudly!

  x1_f64 = x1.astype(np.float64)
  x2 = rng.normal(size=(1003, 32)).astype(np.float32)
  x2[-41:] *= np.float32(12.0)

  seen = _spy_chunks(monkeypatch)
  with par.options(vram_budget_bytes=4096):
    got_m1 = _j_mean_1d(x1)
    assert len(seen) >= 4
    chunk_lens = [s[0][0] for s in seen]
    assert sum(chunk_lens) == 4003 and chunk_lens[-1] != chunk_lens[0]

    seen.clear()
    got_m1_64 = _j_mean_1d(x1_f64)
    assert len(seen) >= 4

    seen.clear()
    got_msq = _j_mean_sq_plus1(x1)
    assert len(seen) >= 4

    seen.clear()
    got_inv = _j_sum_times_inv_n(x1)
    assert len(seen) >= 4

    seen.clear()
    got_s, got_m = _j_sum_and_mean_tuple(x1)
    assert len(seen) >= 4

  assert np.asarray(got_m1).dtype == np.float32
  assert np.asarray(got_m1_64).dtype == np.float64
  np.testing.assert_allclose(float(got_m1), float(np.mean(x1_f64)), rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(float(got_m1_64), float(np.mean(x1_f64)), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(float(got_msq), float(np.mean(x1_f64 * x1_f64 + 1.0)), rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(float(got_inv), float(np.mean(x1_f64)), rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(float(got_s), float(np.sum(x1_f64)), rtol=1e-4, atol=1e-3)
  np.testing.assert_allclose(float(got_m), float(np.mean(x1_f64)), rtol=1e-5, atol=1e-5)

  with par.options(vram_budget_bytes=32 * 1024):
    seen.clear()
    got_m0 = _j_mean_axis0(x2)
    assert len(seen) >= 4
    lens0 = [s[0][0] for s in seen]
    assert sum(lens0) == 1003 and lens0[-1] != lens0[0]

    seen.clear()
    got_mall = _j_mean_all_2d(x2)
    assert len(seen) >= 4

  assert got_m0.dtype == np.float32
  np.testing.assert_allclose(got_m0, np.mean(x2.astype(np.float64), axis=0).astype(np.float32), rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(float(got_mall), float(np.mean(x2.astype(np.float64))), rtol=1e-5, atol=1e-5)


def test_grad_and_value_and_grad_mlp_mean_sq_uneven_tail(monkeypatch):
  """Verify par.grad and par.value_and_grad of mean((relu(x @ w1) @ w2) ** 2) wrt (w1, w2)
  across uneven chunks with a heavy short final tail against independent float64 NumPy."""
  rng = np.random.default_rng(202602)
  n, d_in, d_hid, d_out = 1003, 32, 16, 8
  x = rng.normal(size=(n, d_in)).astype(np.float32)
  x[-53:] *= np.float32(8.0)  # heavy uneven tail
  w1 = (rng.normal(size=(d_in, d_hid)) * 0.2).astype(np.float32)
  w2 = (rng.normal(size=(d_hid, d_out)) * 0.2).astype(np.float32)

  ref_loss, ref_dw1, ref_dw2 = _numpy_mlp_mean_sq_grad_ref(x, w1, w2)
  seen = _spy_chunks(monkeypatch)

  with par.options(vram_budget_bytes=48 * 1024):
    got_dw1, got_dw2 = _j_grad_mlp_mean_sq(x, w1, w2)
    grad_lens = [s[0][0] for s in seen]
    assert len(grad_lens) >= 3 and sum(grad_lens) == n and grad_lens[-1] != grad_lens[0]

    seen.clear()
    got_loss, (vg_dw1, vg_dw2) = _j_vg_mlp_mean_sq(x, w1, w2)
    vg_lens = [s[0][0] for s in seen]
    assert len(vg_lens) >= 3 and sum(vg_lens) == n and vg_lens[-1] != vg_lens[0]

  assert got_dw1.dtype == np.float32 and got_dw2.dtype == np.float32
  np.testing.assert_allclose(got_dw1, ref_dw1, rtol=1e-3, atol=1e-4)
  np.testing.assert_allclose(got_dw2, ref_dw2, rtol=1e-3, atol=1e-4)
  np.testing.assert_allclose(float(got_loss), float(ref_loss), rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(vg_dw1, ref_dw1, rtol=1e-3, atol=1e-4)
  np.testing.assert_allclose(vg_dw2, ref_dw2, rtol=1e-3, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. Cross-axis K-reduction & 2D nested output chunking
# ---------------------------------------------------------------------------


def test_cross_axis_k_reduction_matmul_uneven_tail(monkeypatch):
  """Stream A(M, K) @ B(K, N) along huge K via per-argument slice_axes=[1, 0]."""
  rng = np.random.default_rng(202603)
  m, k, n = 8, 4003, 12
  a = rng.normal(size=(m, k)).astype(np.float32)
  b = rng.normal(size=(k, n)).astype(np.float32)
  a[:, -100:] *= np.float32(5.0)
  ref = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)

  # A is 128 KiB, B is 192 KiB -> 1D along M still holds full B (192 KiB) > 32 KiB budget!
  # Cross-axis K-reduction [1, 0] slices both A[:, k0:k1] and B[k0:k1, :] cleanly within 32 KiB.
  seen = _spy_chunks(monkeypatch)
  with par.options(vram_budget_bytes=32 * 1024):
    got = _j_matmul(a, b)

  assert len(seen) >= 4
  k_lens = [s[0][1] for s in seen]
  assert all(s[0][0] == m and s[1][1] == n and s[0][1] == s[1][0] for s in seen)
  assert sum(k_lens) == k and k_lens[-1] != k_lens[0]
  np.testing.assert_allclose(got, ref, rtol=1e-3, atol=1e-2)


def test_2d_nested_output_chunking_matmul_pairwise_and_elemwise(monkeypatch):
  """Verify 2D nested output tiling (i0:i1, j0:j1) when 1D chunking fails on both axes."""
  rng = np.random.default_rng(202604)

  # 1. Huge (M, N) matmul where both A (257x32=32 KiB) and B (32x259=33 KiB) exceed 20 KiB budget
  a = rng.normal(size=(257, 32)).astype(np.float32)
  b = rng.normal(size=(32, 259)).astype(np.float32)
  ref_mm = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)

  seen = _spy_chunks(monkeypatch)
  with par.options(vram_budget_bytes=20 * 1024):
    got_mm = _j_matmul(a, b)
  assert len(seen) >= 4
  m_chunks = {s[0][0] for s in seen}
  n_chunks = {s[1][1] for s in seen}
  assert any(c < 257 for c in m_chunks) and any(c < 259 for c in n_chunks)
  np.testing.assert_allclose(got_mm, ref_mm, rtol=1e-4, atol=1e-4)

  # 2. Pairwise (M, N) squared distance where Q (257x16=16 KiB) and R (259x16=16 KiB) exceed 12 KiB
  q = rng.normal(size=(257, 16)).astype(np.float32)
  r = rng.normal(size=(259, 16)).astype(np.float32)
  ref_pw = np.sum((q[:, None, :].astype(np.float64) - r[None, :, :].astype(np.float64)) ** 2, axis=-1).astype(
    np.float32
  )

  seen.clear()
  with par.options(vram_budget_bytes=12 * 1024):
    got_pw = _j_pairwise_sqdist(q, r)
  assert len(seen) >= 4
  assert any(s[0][0] < 257 for s in seen) and any(s[1][0] < 259 for s in seen)
  np.testing.assert_allclose(got_pw, ref_pw, rtol=1e-4, atol=1e-4)

  # 3. 2D elementwise map where a single row (1 x 1027 x 4 bytes x 3 buffers = 12.3 KiB) exceeds 8 KiB
  x_2d = rng.normal(size=(13, 1027)).astype(np.float32)
  y_2d = rng.normal(size=(13, 1027)).astype(np.float32)
  ref_ew = x_2d * np.float32(2.5) + y_2d

  seen.clear()
  with par.options(vram_budget_bytes=8 * 1024):
    got_ew = _j_elemwise_2d(x_2d, y_2d)
  assert len(seen) >= 2
  assert any(s[0][1] < 1027 for s in seen)
  np.testing.assert_allclose(got_ew, ref_ew, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. IndexScatter out-of-core chunking
# ---------------------------------------------------------------------------


def test_scatter_fresh_identity_and_passed_target_uneven_chunks(monkeypatch):
  """Verify IndexScatter streaming for fresh zero/identity targets (add, max, min, mul),
  upstream-mapped values, passed-target copy-chain (non-zero init applied once), and in-place."""
  rng = np.random.default_rng(202605)
  n = 4003
  idx = rng.integers(0, 32, size=(n,), dtype=np.int64)
  vals = rng.normal(0.0, 1.0, size=(n,)).astype(np.float32)
  vals[-100:] *= np.float32(5.0)
  mul_vals = rng.uniform(0.99, 1.01, size=(n,)).astype(np.float32)

  ref_add = np.zeros(32, dtype=np.float64)
  np.add.at(ref_add, idx, vals.astype(np.float64))
  ref_add_tr = np.zeros(32, dtype=np.float64)
  np.add.at(ref_add_tr, idx, vals.astype(np.float64) * 2.0 + 1.0)
  ref_max = np.full(32, -np.inf, dtype=np.float32)
  np.maximum.at(ref_max, idx, vals)
  ref_min = np.full(32, np.inf, dtype=np.float32)
  np.minimum.at(ref_min, idx, vals)
  ref_mul = np.ones(32, dtype=np.float64)
  np.multiply.at(ref_mul, idx, mul_vals.astype(np.float64))

  h_init = np.linspace(1.0, 32.0, 32, dtype=np.float32)
  ref_passed = h_init.astype(np.float64) + ref_add

  seen = _spy_chunks(monkeypatch)
  budget = 8 * 1024  # 8 KiB on 48 KiB (idx + vals) -> >= 6 uneven chunks

  with par.options(vram_budget_bytes=budget):
    got_add = _j_scatter_add_zero(idx, vals)
    lens = [s[0][0] for s in seen]
    assert len(lens) >= 4 and sum(lens) == n and lens[-1] != lens[0]

    seen.clear()
    got_add_api = _j_scatter_add_api(idx, vals)
    assert len(seen) >= 4

    seen.clear()
    got_add_tr = _j_scatter_add_transformed(idx, vals)
    assert len(seen) >= 4

    seen.clear()
    got_max = _j_scatter_max_api(idx, vals)
    assert len(seen) >= 4

    seen.clear()
    got_min = _j_scatter_min_api(idx, vals)
    assert len(seen) >= 4

    seen.clear()
    got_mul = _j_scatter_mul_api(idx, mul_vals)
    assert len(seen) >= 4

    seen.clear()
    h_copy_before = h_init.copy()
    got_copy = _j_scatter_copy_chain(h_init, idx, vals)
    assert len(seen) >= 4
    # Caller's h_init must remain untouched!
    np.testing.assert_array_equal(h_init, h_copy_before)

    seen.clear()
    h_mut = h_init.copy()
    got_inp = _j_scatter_inplace(h_mut, idx, vals)
    assert len(seen) >= 4

  np.testing.assert_allclose(got_add, ref_add.astype(np.float32), rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_add_api, ref_add.astype(np.float32), rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_add_tr, ref_add_tr.astype(np.float32), rtol=1e-4, atol=1e-3)
  np.testing.assert_array_equal(got_max, ref_max)
  np.testing.assert_array_equal(got_min, ref_min)
  np.testing.assert_allclose(got_mul, ref_mul.astype(np.float32), rtol=1e-3, atol=1e-3)
  np.testing.assert_allclose(got_copy, ref_passed.astype(np.float32), rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_inp, ref_passed.astype(np.float32), rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(h_mut, ref_passed.astype(np.float32), rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 4. IndexFilter & IndexExpand out-of-core chunking
# ---------------------------------------------------------------------------


def test_filter_1d_2d_and_empty_chunks(monkeypatch):
  """Verify IndexFilter streaming on 1D/2D masked arrays, par.filter, and empty chunks."""
  rng = np.random.default_rng(202606)
  n = 4003
  x1 = rng.normal(size=(n,)).astype(np.float32)
  # Force middle chunk(s) to have zero matches!
  x1[1000:2500] = np.float32(-1.0)
  x_all_neg = np.full((n,), np.float32(-2.0), dtype=np.float32)

  x2 = rng.normal(size=(1003, 16)).astype(np.float32)
  mask2 = rng.random(size=(1003,)) > 0.65
  mask2[300:600] = False
  mask_empty = np.zeros((1003,), dtype=np.bool_)

  seen = _spy_chunks(monkeypatch)
  with par.options(vram_budget_bytes=8 * 1024):
    got_f1 = _j_filter_gt(x1)
    lens = [s[0][0] for s in seen]
    assert len(lens) >= 4 and sum(lens) == n and lens[-1] != lens[0]

    seen.clear()
    got_pf = _j_par_filter(x1)
    assert len(seen) >= 4

    seen.clear()
    got_empty1 = _j_filter_gt(x_all_neg)
    assert len(seen) >= 4

  np.testing.assert_array_equal(got_f1, x1[x1 > np.float32(0.5)])
  np.testing.assert_array_equal(got_pf, x1[x1 > np.float32(0.5)])
  assert got_empty1.shape == (0,) and got_empty1.dtype == np.float32

  with par.options(vram_budget_bytes=16 * 1024):
    seen.clear()
    got_f2 = _j_filter_2d_mask(x2, mask2)
    assert len(seen) >= 4

    seen.clear()
    got_empty2 = _j_filter_2d_mask(x2, mask_empty)
    assert len(seen) >= 4

  np.testing.assert_array_equal(got_f2, x2[mask2])
  assert got_empty2.shape == (0, 16) and got_empty2.dtype == np.float32


def test_expand_repeat_and_flatmap_uneven_and_empty_chunks(monkeypatch):
  """Verify np.repeat (1D/2D) and par.flatmap (values + RaggedArray) including empty chunks."""
  rng = np.random.default_rng(202607)
  n = 4003
  x1 = rng.normal(size=(n,)).astype(np.float32)
  x2 = rng.normal(size=(1003, 8)).astype(np.float32)
  counts = rng.integers(0, 4, size=(n,), dtype=np.int64)
  counts[1000:2200] = 0  # empty middle chunks!
  counts_zero = np.zeros((n,), dtype=np.int64)

  ref_fm_vals = _j_flatmap_values(x1, counts)
  ref_fm_rag = _j_flatmap_ragged(x1, counts)

  seen = _spy_chunks(monkeypatch)
  with par.options(vram_budget_bytes=12 * 1024):
    got_r1 = _j_repeat_1d(x1)
    lens = [s[0][0] for s in seen]
    assert len(lens) >= 4 and sum(lens) == n and lens[-1] != lens[0]

    seen.clear()
    got_r2 = _j_repeat_2d(x2)
    assert len(seen) >= 4

    seen.clear()
    got_fm_vals = _j_flatmap_values(x1, counts)
    fm_lens = [s[0][0] for s in seen]
    assert len(fm_lens) >= 4 and sum(fm_lens) == n and fm_lens[-1] != fm_lens[0]

    seen.clear()
    got_fm_rag = _j_flatmap_ragged(x1, counts)
    assert len(seen) >= 4

    seen.clear()
    got_fm_zero = _j_flatmap_values(x1, counts_zero)
    assert len(seen) >= 4

  np.testing.assert_array_equal(got_r1, np.repeat(x1, 3))
  np.testing.assert_array_equal(got_r2, np.repeat(x2, 3, axis=0))
  np.testing.assert_array_equal(got_fm_vals, ref_fm_vals)
  np.testing.assert_array_equal(got_fm_rag.values, ref_fm_rag.values)
  np.testing.assert_array_equal(got_fm_rag.offsets, ref_fm_rag.offsets)
  assert got_fm_zero.shape == (0,) and got_fm_zero.dtype == np.float32


# ---------------------------------------------------------------------------
# 5. Stress harness --auto-budget mode validation
# ---------------------------------------------------------------------------


def test_modal_oom_stress_suite_auto_budget_mode():
  """Verify tools/modal_oom_stress.py runs cleanly in auto_budget=True mode (zero explicit vram_budget_bytes)."""
  from tools.modal_oom_stress import run_oom_stress_suite

  records = run_oom_stress_suite(scale="small", backend="c", run_cold_1nn=False, auto_budget=True)
  assert len(records) >= 12
  assert all(r.status == ("EXPECTED_REFUSAL" if r.name == "case6_negative_soundness" else "PASS") for r in records)
  names = {r.name for r in records}
  assert "case7b_mean_axis0" in names
  assert "case7c_mlp_mean_vjp_grad" in names
  assert "case9_scatter_add_hist" in names
  assert "case10_filter_gt_thresh" in names


# ---------------------------------------------------------------------------
# 6. Negative soundness tests (MUST raise MemoryError, never silently miscompile!)
# ---------------------------------------------------------------------------


def test_negative_soundness_rejects_unsafe_extent_coord_and_scatter_patterns():
  """Functions using full extent N nonlinearly, global coordinates, raw filter indices,
  non-identity fresh scatter inits, or non-independent 2D softmax MUST raise MemoryError."""
  rng = np.random.default_rng(202608)
  x = rng.normal(size=(4003,)).astype(np.float32)
  idx = rng.integers(0, 32, size=(4003,), dtype=np.int64)
  vals = rng.normal(size=(4003,)).astype(np.float32)
  a = rng.normal(size=(257, 32)).astype(np.float32)
  b = rng.normal(size=(32, 259)).astype(np.float32)

  with par.options(vram_budget_bytes=4096):
    for fn, args in [
      (_j_bad_add_len, (x,)),
      (_j_bad_sin_len, (x,)),
      (_j_bad_exp_mean, (x,)),
      (_j_bad_mean_sq, (x,)),
      (_j_bad_mean_plus_arange, (x,)),
      (_j_bad_bessel_n_minus_1, (x,)),
      (_j_bad_max_div_len, (x,)),
      (_j_bad_nonzero, (x,)),
    ]:
      with pytest.raises(MemoryError):
        fn(*args)

  with par.options(vram_budget_bytes=8 * 1024):
    for fn, args in [
      (_j_bad_scatter_nonid_add, (idx, vals)),
      (_j_bad_scatter_nonid_mul, (idx, vals)),
      (_j_bad_scatter_global_coord, (idx,)),
    ]:
      with pytest.raises(MemoryError):
        fn(*args)

  # Softmax(A @ B, axis=-1) cannot 2D-tile along axis 1; 1 row exceeds 20 KiB because B is 33 KiB
  with par.options(vram_budget_bytes=20 * 1024):
    with pytest.raises(MemoryError):
      _j_softmax_matmul(a, b)


# ---------------------------------------------------------------------------
# 7. Adversarial audit soundness regression tests (Findings 1-10)
# ---------------------------------------------------------------------------


def test_audit_f1_rejects_top_level_aligned_loads_across_all_7_analyzers():
  """Finding 1: top-level Assign loading from a sliced (aligned) buffer must raise MemoryError
  in all 7 analyzers (map, reduce, scan, filter, scatter, expand, repeat, and 2D map)."""
  rng = np.random.default_rng(202611)
  x = rng.normal(size=(4003,)).astype(np.float32)
  x[0] = np.float32(10.0)
  counts = rng.integers(1, 3, size=(4003,), dtype=np.int64)
  idx = rng.integers(0, 32, size=(4003,), dtype=np.int64)
  vals = rng.normal(size=(4003,)).astype(np.float32)
  vals[0] = np.float32(7.0)
  h = np.zeros(32, dtype=np.float32)
  a = rng.normal(size=(257, 32)).astype(np.float32)
  b = rng.normal(size=(32, 259)).astype(np.float32)
  x2d = rng.normal(size=(13, 1027)).astype(np.float32)

  with par.options(vram_budget_bytes=4096):
    for fn, args in [
      (_j_bad_map_x_plus_x0, (x,)),
      (_j_bad_reduce_sum_x_minus_x0, (x,)),
      (_j_bad_scan_cumsum_x_minus_x0, (x,)),
      (_j_bad_filter_x_gt_x0, (x,)),
      (_j_bad_repeat_plus_x0, (x,)),
    ]:
      with pytest.raises(MemoryError):
        fn(*args)

  with par.options(vram_budget_bytes=8 * 1024):
    with pytest.raises(MemoryError):
      _j_bad_scatter_vals_plus_vals0(h.copy(), idx, vals)
    with pytest.raises(MemoryError):
      _j_bad_flatmap_plus_x0(x, counts)
    with pytest.raises(MemoryError):
      _j_bad_map2d_plus_x00(x2d)

  with par.options(vram_budget_bytes=20 * 1024):
    with pytest.raises(MemoryError):
      _j_bad_matmul_plus_a00(a, b)


def test_audit_f2_duplicate_reduce_group_slots(monkeypatch):
  """Finding 2: returning multiple outputs derived from the same reduction (or duplicating a
  reduced array) must merge every output leaf across chunks rather than overwriting group_slots."""
  rng = np.random.default_rng(202612)
  x1 = rng.normal(size=(4003,)).astype(np.float32)
  x1[-137:] *= np.float32(15.0)
  x2 = rng.normal(size=(1003, 32)).astype(np.float32)
  x2[-41:] *= np.float32(12.0)

  seen = _spy_chunks(monkeypatch)
  with par.options(vram_budget_bytes=4096):
    got_s, got_s2 = _j_dup_sum_and_2x(x1)
    assert len(seen) >= 4

    seen.clear()
    got_m, got_m2 = _j_dup_mean_and_2x(x1)
    assert len(seen) >= 4

  ref_s = float(np.sum(x1.astype(np.float64)))
  ref_m = float(np.mean(x1.astype(np.float64)))
  np.testing.assert_allclose(float(got_s), ref_s, rtol=1e-4, atol=1e-3)
  np.testing.assert_allclose(float(got_s2), ref_s * 2.0, rtol=1e-4, atol=1e-3)
  np.testing.assert_allclose(float(got_m), ref_m, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(float(got_m2), ref_m * 2.0, rtol=1e-5, atol=1e-5)

  with par.options(vram_budget_bytes=32 * 1024):
    seen.clear()
    got_a, got_b = _j_dup_sum_axis0_pair(x2)
    assert len(seen) >= 4

  ref_ax0 = np.sum(x2.astype(np.float64), axis=0).astype(np.float32)
  np.testing.assert_allclose(got_a, ref_ax0, rtol=1e-4, atol=1e-3)
  np.testing.assert_allclose(got_b, ref_ax0, rtol=1e-4, atol=1e-3)


def test_audit_f3_scaled_reduce_dtype_promotion_and_lossy_cast_rejection(monkeypatch):
  """Finding 3: linearly scaled int64 sums must merge in float64 (preserving fractional parts &
  float64 dtype), while lossy float->int casts of reductions must raise MemoryError."""
  x1 = np.ones(2048, dtype=np.int64)
  x2 = np.ones((2048, 8), dtype=np.int64)
  x_lossy = np.full(101, np.float32(0.3), dtype=np.float32)

  seen = _spy_chunks(monkeypatch)
  # 3000 B yields non-multiple-of-4 chunk lengths so chunk * 0.25 has fractional .5/.25/.75 parts
  with par.options(vram_budget_bytes=3000):
    got1 = _j_int64_sum_scale_f64(x1)
    assert len(seen) >= 4
  assert np.asarray(got1).dtype == np.float64
  assert float(got1) == 512.0

  with par.options(vram_budget_bytes=20 * 1024):
    seen.clear()
    got2 = _j_int64_sum_axis0_scale_f64(x2)
    assert len(seen) >= 4
  assert got2.dtype == np.float64
  np.testing.assert_array_equal(got2, np.full(8, 512.0, dtype=np.float64))

  # 101 float32s = 404 B > 200 B budget: int32(sum(chunk)) is lossy and must raise MemoryError
  with par.options(vram_budget_bytes=200):
    with pytest.raises(MemoryError):
      _j_bad_lossy_int32_sum(x_lossy)


def test_audit_f4_rejects_case_b_nonlinear_epilogue():
  """Finding 4: IndexMap wrapping IndexReduce with a nonlinear epilogue (s / (s + 1)) must raise MemoryError."""
  rng = np.random.default_rng(202614)
  x = np.abs(rng.normal(size=(1024, 16))).astype(np.float32) + np.float32(0.1)
  with par.options(vram_budget_bytes=16 * 1024):
    with pytest.raises(MemoryError):
      _j_bad_case_b_nonlinear_epilogue(x)


def test_audit_f5_rejects_inplace_scatter_read_or_mutated_before_scatter():
  """Finding 5: inplace scatter targets read or mutated outside IndexScatter must raise MemoryError."""
  rng = np.random.default_rng(202615)
  n = 4003
  idx = rng.integers(0, 32, size=(n,), dtype=np.int64)
  vals = rng.normal(size=(n,)).astype(np.float32)
  h = np.linspace(1.0, 32.0, 32, dtype=np.float32)

  with par.options(vram_budget_bytes=8 * 1024):
    for fn in (
      _j_bad_scatter_inplace_read_h0,
      _j_bad_scatter_inplace_fill_before,
      _j_bad_scatter_inplace_scale_before,
    ):
      with pytest.raises(MemoryError):
        fn(h.copy(), idx, vals)


def test_audit_f6_rejects_stride1_axis_shift_on_2d_array():
  """Finding 6: shifted indexing `flat[i * n + j + 1]` on stride-1 axis 1 of (4, 2048) must raise MemoryError."""
  x = np.arange(4 * 2048, dtype=np.float32).reshape(4, 2048)
  # Input is 32 KiB, output is 24 KiB; 12 KiB budget forces axis-1 streaming attempt
  with par.options(vram_budget_bytes=12 * 1024):
    with pytest.raises(MemoryError):
      _j_bad_shift_axis1_stride1(x)


def test_audit_f7_rejects_n_tainted_shape_coord_in_repeat_loop():
  """Finding 7: loop over N-tainted shape `m = n * 2` using `i` as a value must raise MemoryError."""
  x = np.arange(4003, dtype=np.float32)
  with par.options(vram_budget_bytes=8 * 1024):
    with pytest.raises(MemoryError):
      _j_bad_repeat_tainted_coord(x)


def test_audit_f8_expand_override_binds_kwargs_before_streaming(monkeypatch):
  """Finding 8: flatmap called with keyword argument `k=3` binds kwargs before expand_override."""
  rng = np.random.default_rng(202618)
  x = rng.normal(size=(2003,)).astype(np.float32)
  ref = _j_flatmap_kwarg_k(x, k=3)

  seen = _spy_chunks(monkeypatch)
  with par.options(vram_budget_bytes=8 * 1024):
    got = _j_flatmap_kwarg_k(x, k=3)
  assert len(seen) >= 4
  np.testing.assert_array_equal(got, ref)


def test_audit_f9_2d_auto_mode_mid_row_budget_shrink_respects_live_budget(monkeypatch):
  """Finding 9: when live VRAM budget drops mid-row from 3072 B to 1024 B during 2D auto streaming,
  every subsequent tile must fit within 1024 B and produce the exact matmul result."""
  rng = np.random.default_rng(202619)
  a = rng.normal(size=(128, 8)).astype(np.float32)
  b = rng.normal(size=(8, 128)).astype(np.float32)
  ref = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)

  # Compile once to inspect per-tile footprints via estimate_peak_footprint
  spec, _, _ = _j_matmul._prepare((a, b), {}, "c")
  max_dev = mb._spec_max_device_chunks(spec)

  tile_peaks: list[int] = []
  tile_shapes: list[tuple] = []
  orig_run = mb._run_chunk_direct

  def _recording_run(jfn, chunk_args, backend_name):
    rep = mb.estimate_peak_footprint(spec.function, list(chunk_args), max_device_chunks=max_dev)
    tile_peaks.append(rep.peak_bytes)
    tile_shapes.append(tuple(arr.shape for arr in chunk_args))
    return orig_run(jfn, chunk_args, backend_name)

  monkeypatch.setattr(mb, "_run_chunk_direct", _recording_run)
  monkeypatch.setattr(
    mb,
    "_live_cuda_budget",
    lambda safety_ratio=0.80: (3072, 3840, 1024 * 1024) if len(tile_peaks) == 0 else (1024, 1280, 1024 * 1024),
  )

  got = mb.run_with_vram_budget(_j_matmul, (a, b), "c", auto_mode=True)
  assert len(tile_peaks) >= 4
  assert tile_peaks[0] <= 3072
  assert tile_shapes[1][0][0] < tile_shapes[0][0][0]
  assert all(peak <= 1024 for peak in tile_peaks[1:]), (
    f"tile exceeded 1024 B after drop: {list(zip(tile_shapes, tile_peaks))}"
  )
  np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_audit_f10_defense_in_depth_filter_select_and_degree_control_flow():
  """Finding 10: verify strict filter select wrap pattern, ForRange fixed-point + 0-iter merge,
  If missing-branch merge, and inner IndexReduce init/combine n_uids checks."""
  from parakeet.ndtypes import Bool, BufType, Float32, Int64
  from parakeet.syntax import ir

  # 10A: _analyze_streamable_filter accepts exact select(lt(p, 0), add(p, N), p) and rejects malformed select
  sc = ir.Scope(kind="function")
  x_buf = ir.Var("x", BufType(Float32))
  x_off = ir.Var("x_off", Int64)
  n_var = ir.Var("n", Int64)
  x_param = ir.ArrayParam(buf=x_buf, offset=x_off, shape=(n_var,), strides=None)
  idx_buf = ir.Var("fidx", BufType(Int64))
  cnt_var = ir.Var("cnt", Int64)
  i_f = ir.Var("i_f", Int64)
  out_buf = ir.Var("out", BufType(Float32))
  i_m = ir.Var("i_m", Int64)
  p_raw = ir.Var("p_raw", Int64)
  p_sel = ir.Var("p_sel", Int64)

  def _make_filter_fn(sel_expr: ir.Expr) -> ir.Function:
    return ir.Function(
      name="test_filt_select",
      params=[x_param],
      body=[
        ir.IndexFilter(
          n=n_var,
          index=i_f,
          body=[],
          keep=ir.Prim("gt", (ir.Load(x_buf, ir.Prim("add", (x_off, i_f), Int64)), ir.Const(0.0, Float32)), Bool),
          out=idx_buf,
          count=cnt_var,
          scope=sc,
        ),
        ir.Alloc(var=out_buf, count=cnt_var, zero=False, stack=False),
        ir.IndexMap(
          shape=(cnt_var,),
          index=(i_m,),
          body=[
            ir.Assign(p_raw, ir.Load(idx_buf, i_m)),
            ir.Assign(p_sel, sel_expr),
            ir.Store(out_buf, i_m, ir.Load(x_buf, ir.Prim("add", (x_off, p_sel), Int64))),
          ],
          scope=sc,
        ),
      ],
      results=[
        ir.ArrayResult(
          buf=out_buf, offset=ir.Const(0, Int64), shape=(cnt_var,), strides=(ir.Const(1, Int64),), elt=Float32
        )
      ],
      scope=sc,
    )

  valid_sel = ir.Prim(
    "select",
    (ir.Prim("lt", (p_raw, ir.Const(0, Int64)), Bool), ir.Prim("add", (p_raw, n_var), Int64), p_raw),
    Int64,
  )
  bad_cond_sel = ir.Prim(
    "select",
    (ir.Prim("gt", (p_raw, ir.Const(0, Int64)), Bool), ir.Prim("add", (p_raw, n_var), Int64), p_raw),
    Int64,
  )
  bad_then_sel = ir.Prim(
    "select",
    (ir.Prim("lt", (p_raw, ir.Const(0, Int64)), Bool), ir.Const(0, Int64), p_raw),
    Int64,
  )
  assert mb._analyze_streamable_filter(_make_filter_fn(valid_sel), [0], axis=0) is not None
  assert mb._analyze_streamable_filter(_make_filter_fn(bad_cond_sel), [0], axis=0) is None
  assert mb._analyze_streamable_filter(_make_filter_fn(bad_then_sel), [0], axis=0) is None

  # 10B-1: _check_axis_map_degrees ForRange 0-iteration merge rejects acc=1.0 overwritten by 1/N
  n_uid = n_var.uid
  n_f = ir.Cast(n_var, Float32)
  inv_n = ir.Prim("div", (ir.Const(1.0, Float32), n_f), Float32)
  k_var = ir.Var("k", Int64)
  acc_v = ir.Var("acc", Float32)
  dst_v = ir.Var("dst", BufType(Float32))
  i0 = ir.Var("i0", Int64)
  map_for_0iter = ir.IndexMap(
    shape=(n_var,),
    index=(i0,),
    body=[
      ir.Assign(acc_v, ir.Const(1.0, Float32)),
      ir.ForRange(
        var=k_var,
        start=ir.Const(0, Int64),
        stop=ir.Const(4, Int64),
        step=ir.Const(1, Int64),
        body=[ir.Assign(acc_v, inv_n)],
        scope=sc,
      ),
      ir.Store(dst_v, i0, acc_v),
    ],
    scope=sc,
  )
  assert not mb._check_axis_map_degrees(map_for_0iter, {}, {n_uid}, {}, {}, map_ax=0)

  # 10B-2: _check_axis_map_degrees If rejects variable defined only in then-branch (undefined pre-branch)
  only_then = ir.Var("only_then", Float32)
  map_if_missing = ir.IndexMap(
    shape=(n_var,),
    index=(i0,),
    body=[
      ir.If(
        cond=ir.Prim("gt", (ir.Const(1, Int64), ir.Const(0, Int64)), Bool),
        then=[ir.Assign(only_then, inv_n)],
        orelse=[],
      ),
      ir.Store(dst_v, i0, only_then),
    ],
    scope=sc,
  )
  assert not mb._check_axis_map_degrees(map_if_missing, {}, {n_uid}, {}, {}, map_ax=0)

  # 10B-3: _check_axis_map_degrees ForRange rejects loop that doesn't reach fixed point in 2 iterations
  a_v = ir.Var("a_pipe", Float32)
  b_v = ir.Var("b_pipe", Float32)
  map_for_nonfp = ir.IndexMap(
    shape=(n_var,),
    index=(i0,),
    body=[
      ir.Assign(a_v, ir.Const(0.0, Float32)),
      ir.Assign(b_v, ir.Const(0.0, Float32)),
      ir.ForRange(
        var=k_var,
        start=ir.Const(0, Int64),
        stop=ir.Const(4, Int64),
        step=ir.Const(1, Int64),
        body=[
          ir.Assign(b_v, a_v),
          ir.Assign(a_v, inv_n),
        ],
        scope=sc,
      ),
      ir.Store(dst_v, i0, b_v),
    ],
    scope=sc,
  )
  assert not mb._check_axis_map_degrees(map_for_nonfp, {}, {n_uid}, {}, {}, map_ax=0)

  # 10B-4: _verify_batch_loop_body ForRange 0-iter merge rejects acc=1.0 overwritten by 1/N
  batch_i = ir.Var("bi", Int64)
  batch_acc = ir.Var("b_acc", Float32)
  batch_k = ir.Var("bk", Int64)
  batch_dst = ir.Var("bdst", BufType(Float32))
  batch_loop_0iter = ir.ForRange(
    var=batch_i,
    start=ir.Const(0, Int64),
    stop=n_var,
    step=ir.Const(1, Int64),
    body=[
      ir.Assign(batch_acc, ir.Const(1.0, Float32)),
      ir.ForRange(
        var=batch_k,
        start=ir.Const(0, Int64),
        stop=ir.Const(4, Int64),
        step=ir.Const(1, Int64),
        body=[ir.Assign(batch_acc, inv_n)],
        scope=sc,
      ),
      ir.Store(batch_dst, ir.Const(0, Int64), batch_acc, atomic="add"),
    ],
    scope=sc,
  )
  assert (
    mb._verify_batch_loop_body(
      batch_loop_0iter,
      {},
      {n_uid},
      {},
      {batch_dst.uid: Float32},
      set(),
      set(),
      set(),
      set(),
      track_n_degree=True,
      var_deg={},
      buf_deg={},
    )
    is None
  )

  # 10C: _check_axis_map_degrees inner IndexReduce rejects f.init and f.combine using n_uids
  red_res = ir.Var("r_init_n", Float32)
  fa = ir.Var("fa", Float32)
  fb = ir.Var("fb", Float32)
  rk = ir.Var("rk", Int64)
  map_inner_red_init_n = ir.IndexMap(
    shape=(n_var,),
    index=(i0,),
    body=[
      ir.IndexReduce(
        shape=(ir.Const(4, Int64),),
        index=(rk,),
        body=[],
        folds=[
          ir.Fold(
            result=red_res,
            value=ir.Const(1.0, Float32),
            a=fa,
            b=fb,
            combine=[],
            combined=ir.Prim("add", (fa, fb), Float32),
            init=n_f,
            op="add",
          )
        ],
        scope=sc,
        home=sc,
      ),
      ir.Store(dst_v, i0, red_res),
    ],
    scope=sc,
  )
  assert not mb._check_axis_map_degrees(map_inner_red_init_n, {}, {n_uid}, {}, {}, map_ax=0)

  red_res2 = ir.Var("r_comb_n", Float32)
  ctmp = ir.Var("ctmp", Float32)
  map_inner_red_comb_n = ir.IndexMap(
    shape=(n_var,),
    index=(i0,),
    body=[
      ir.IndexReduce(
        shape=(ir.Const(4, Int64),),
        index=(rk,),
        body=[],
        folds=[
          ir.Fold(
            result=red_res2,
            value=ir.Const(1.0, Float32),
            a=fa,
            b=fb,
            combine=[ir.Assign(ctmp, ir.Prim("add", (fa, n_f), Float32))],
            combined=ir.Prim("add", (ctmp, fb), Float32),
            init=ir.Const(0.0, Float32),
            op="add",
          )
        ],
        scope=sc,
        home=sc,
      ),
      ir.Store(dst_v, i0, red_res2),
    ],
    scope=sc,
  )
  assert not mb._check_axis_map_degrees(map_inner_red_comb_n, {}, {n_uid}, {}, {}, map_ax=0)


def test_codex_rejects_non_identity_result_views_across_streamable_ops():
  """Codex PR #289 P1 regressions: reversed/sliced result views must never be
  fed into chunk chaining or per-chunk concatenation across scatter/expand/filter/scan/repeat."""

  @par.jit
  def copy_scatter_reversed(h, idx, vals):
    out = h.copy()
    np.add.at(out, idx, vals)
    return out[::-1]

  @par.jit
  def inplace_scatter_sliced(h, idx, vals):
    np.add.at(h, idx, vals)
    return h[:2]

  @par.jit
  def inplace_scatter_reversed(h, idx, vals):
    np.add.at(h, idx, vals)
    return h[::-1]

  @par.jit
  def flatmap_reversed_values(x, counts):
    return par.flatmap(
      lambda _v, c: c,
      lambda v, _c, j: v + np.float32(j),
      x,
      counts,
    ).values[::-1]

  @par.jit
  def flatmap_reversed_offsets(x, counts):
    return par.flatmap(
      lambda _v, c: c,
      lambda v, _c, j: v + np.float32(j),
      x,
      counts,
    ).offsets[::-1]

  @par.jit
  def filter_reversed(x):
    return x[x > np.float32(0.0)][::-1]

  @par.jit
  def scan_reversed(x):
    return np.cumsum(x)[::-1]

  @par.jit
  def repeat_reversed(x):
    return np.repeat(x, 2)[::-1]

  n = 4003
  h = np.arange(32, dtype=np.float32)
  idx = np.arange(n, dtype=np.int64) % 32
  vals = np.ones(n, dtype=np.float32)
  x = np.arange(n, dtype=np.float32)
  counts = np.ones(n, dtype=np.int64)

  with par.options(vram_budget_bytes=8 * 1024):
    with pytest.raises(MemoryError):
      copy_scatter_reversed(h, idx, vals)
    with pytest.raises(MemoryError):
      inplace_scatter_sliced(h.copy(), idx, vals)
    with pytest.raises(MemoryError):
      inplace_scatter_reversed(h.copy(), idx, vals)
    with pytest.raises(MemoryError):
      flatmap_reversed_values(x, counts)
    with pytest.raises(MemoryError):
      flatmap_reversed_offsets(x, counts)
    with pytest.raises(MemoryError):
      filter_reversed(x)
    with pytest.raises(MemoryError):
      scan_reversed(x)
    with pytest.raises(MemoryError):
      repeat_reversed(x)


def test_reaudit_fixes_buf_out_map_taint_propagation_and_narrow_int_casts():
  """Regression tests for all 5 P1/P2 findings from the PR #289 re-audit."""
  from parakeet.ndtypes import BufType, Float32, Float64, Int64, UInt8, UInt64
  from parakeet.syntax import ir
  from parakeet.transforms import memory_budget as mb

  # 1. Reading reduced buf_out_map at top-level (`c = col_sum[0]; return x.sum() * c`)
  @par.jit
  def reduce_uses_prev_reduce_buf(x):
    col_sum = np.sum(x, axis=0)
    c = col_sum[0]
    return np.sum(x) * c

  x2d = np.ones((1024, 16), dtype=np.float32)
  with par.options(vram_budget_bytes=8 * 1024):
    with pytest.raises(MemoryError):
      reduce_uses_prev_reduce_buf(x2d)

  # 2. Taint written inside `if` inside an IndexMap (`y = 0; if flag > 0: y = i`)
  @par.jit
  def map_if_taint(x, flag):
    n = x.shape[0]
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
      y = 0
      if flag > 0:
        y = i
      out[i] = x[i] + np.float32(y)
    return out

  x1d = np.arange(4096, dtype=np.float32)
  with par.options(vram_budget_bytes=8 * 1024):
    with pytest.raises(MemoryError):
      map_if_taint(x1d, 1)

  # 3. _check_axis_map_degrees must evaluate IndexReduce.pre before IndexReduce.where
  sc = ir.Scope("fn")
  n_var = ir.Var("n", Int64)
  i0 = ir.Var("i0", Int64)
  rk = ir.Var("rk", Int64)
  scaled_buf = ir.Var("scaled", BufType(Float32))
  dst_buf = ir.Var("dst", BufType(Float32))
  cond_v = ir.Var("cond", ir.Bool)
  res_v = ir.Var("res", Float32)
  fa, fb = ir.Var("fa", Float32), ir.Var("fb", Float32)
  map_pre_where = ir.IndexMap(
    shape=(n_var,),
    index=(i0,),
    body=[
      ir.IndexReduce(
        shape=(ir.Const(4, Int64),),
        index=(rk,),
        pre=[ir.Assign(cond_v, ir.Prim("gt", (ir.Load(scaled_buf, i0), ir.Const(0.5, Float32)), ir.Bool))],
        where=cond_v,
        body=[],
        folds=[
          ir.Fold(
            result=res_v,
            value=ir.Const(1.0, Float32),
            a=fa,
            b=fb,
            combine=[],
            combined=ir.Prim("add", (fa, fb), Float32),
            init=ir.Const(0.0, Float32),
            op="add",
          )
        ],
        scope=sc,
        home=sc,
      ),
      ir.Store(dst_buf, i0, res_v),
    ],
    scope=sc,
  )
  assert not mb._check_axis_map_degrees(map_pre_where, {}, {n_var.uid}, {}, {scaled_buf.uid: mb._DEG_NEG1}, map_ax=0)

  # 4. Narrow wrapping integer casts (`uint8 -> uint64`) must NOT be treated as lossless add casts
  assert not mb._is_lossless_add_cast(UInt8, UInt64)
  assert not mb._is_lossless_add_cast(UInt8, Float32)
  assert mb._is_lossless_add_cast(Float32, Float64)

  # 5. _is_exact_axis_index rejects scalar shift on unit-stride axis 0 and folded constant stride shift
  info_unit0 = mb._AlignedBufInfo(axis=0, rank=2, axis_stride_factors=(), base_offset_uid=None)
  i_ax = ir.Var("i_ax", Int64)
  j_ax = ir.Var("j_ax", Int64)
  k_shift = ir.Var("k_shift", Int64)
  s1 = ir.Var("s1", Int64)
  idx_shifted = ir.Prim("add", (ir.Prim("add", (i_ax, k_shift), Int64), ir.Prim("mul", (j_ax, s1), Int64)), Int64)
  assert not mb._is_exact_axis_index(idx_shifted, info_unit0, i_ax.uid, {n_var.uid}, {}, outer_idx_uids={j_ax.uid})
  info_const_stride = mb._AlignedBufInfo(axis=0, rank=2, axis_stride_factors=(("i", 4),), base_offset_uid=None)
  idx_const_shift = ir.Prim("add", (ir.Prim("mul", (i_ax, ir.Const(4, Int64)), Int64), ir.Const(8, Int64)), Int64)
  assert not mb._is_exact_axis_index(idx_const_shift, info_const_stride, i_ax.uid, {n_var.uid}, {})
