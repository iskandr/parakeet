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
  assert all(r.status == "PASS" for r in records)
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
