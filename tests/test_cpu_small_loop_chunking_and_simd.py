"""Tests for CPU small-loop chunking, boolean SIMD reductions, compiled GEMV,
broadcast materialization of expensive expressions, and N-D scatter unflattening."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import blas, runtime_c, toolchain


def test_num_chunks_work_proportional_scaling(tmp_path):
  """Verify parakeet_num_chunks scales smoothly across small, medium, uniform, and skewed loops."""
  src = (
    runtime_c.PRELUDE.replace("@@HELPERS@@", "")
    + r"""
PARAKEET_EXPORT int64_t test_chunks(int64_t nthreads, int64_t grain, int64_t total, int reduce, int64_t cost) {
  parakeet_call rt;
  memset(&rt, 0, sizeof(rt));
  rt.nthreads = nthreads;
  rt.grain = grain;
  return parakeet_num_chunks(&rt, total, reduce, cost, 0);
}
"""
  )
  lib_path = toolchain.compile_shared(src, tag="test_num_chunks_652")
  lib = ctypes.CDLL(str(lib_path))
  fn = lib.test_chunks
  fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int64]
  fn.restype = ctypes.c_int64

  # Small nested loops (total * inner <= grain * 4) serialize cleanly
  assert fn(32, 8192, 10000, 0, -3) == 1
  assert fn(32, 8192, 3000, 0, -6) == 1
  assert fn(32, 8192, 3, 1, -3) == 1

  # Medium nested loops scale smoothly <= nthreads (staying within 1 NUMA socket)
  c_bottleneck_0 = fn(32, 8192, 512, 0, -767)
  c_bottleneck_1 = fn(32, 8192, 1024, 0, -511)
  assert 2 <= c_bottleneck_0 <= 12
  assert 2 <= c_bottleneck_1 <= 16

  # Medium transcendentals (e.g. 18000 x 27 exp/sqrt) scale within 1 socket instead of serializing
  c_moments = fn(32, 8192, 18000, 0, -27)
  assert 4 <= c_moments <= 16

  # Saturated medium nested loops (2048 x 2048 = 4.2M, tw=64) take 1 chunk per core;
  # large or heavy-per-iteration loops (tw >= nthreads * 4) keep 4x dynamic balancing
  assert fn(32, 8192, 1000, 0, -100000) == 125
  assert fn(32, 8192, 2048, 0, -2048) == 32
  assert fn(32, 8192, 4096, 0, -2048) == 128
  assert fn(32, 8192, 65536, 0, -512) == 128

  # Unknown heavy loops (cost == 0) preserve full parallelism bounded by total
  assert fn(32, 8192, 16, 0, 0) == 16
  assert fn(32, 8192, 64, 0, 0) == 64
  assert fn(32, 8192, 1000, 0, 0) == 125

  # Explicit small grain (< 1024) preserves fine-grained multi-chunk test behavior
  assert fn(4, 1, 64, 0, -2) == 16
  assert fn(4, 1, 64, 0, 1) == 4

  # Flat maps (cost > 0) keep exact grain scaling so 200k-500k loops saturate 32 cores
  assert fn(32, 8192, 4096, 0, 1) == 1
  assert fn(32, 8192, 54000, 0, 1) == 6
  assert fn(32, 8192, 500000, 0, 1) == 32
  assert fn(32, 8192, 32768, 0, 4) >= 16


def test_nested_bool_reduction_emits_uint8_simd():
  """Nested boolean any/all reductions emit uint8_t bitwise accumulators for full-width SIMD."""

  @par.jit
  def reachable(a, b, ends):
    return np.any(a[:, :, None] & b[None, :, :] & ends[None, None, :], axis=(1, 2))

  @par.jit
  def all_match(a, b):
    return np.all(a & b, axis=1)

  rng = np.random.default_rng(77)
  a = rng.random((64, 48)) < 0.05
  b = rng.random((48, 72)) < 0.05
  z = rng.random(72) < 0.2

  with par.options(backend="multicore", num_threads=4):
    spec_r = reachable.specialize(a, b, z)
    assert "uint8_t " in spec_r.source
    assert "|= (uint8_t)(" in spec_r.source
    body0 = spec_r.source[spec_r.source.index("parakeet_body_0(") : spec_r.source.index("parakeet_entry(")]
    assert " && " not in body0
    assert " || " not in body0
    np.testing.assert_array_equal(np.asarray(reachable(a, b, z)), np.any(a & np.any(b & z, axis=1), axis=1))

    # Edge cases: all-False, all-True, empty inner dim
    np.testing.assert_array_equal(
      np.asarray(reachable(np.zeros((8, 6), dtype=bool), np.zeros((6, 9), dtype=bool), np.zeros(9, dtype=bool))),
      np.zeros(8, dtype=bool),
    )
    np.testing.assert_array_equal(
      np.asarray(reachable(np.ones((8, 6), dtype=bool), np.ones((6, 9), dtype=bool), np.ones(9, dtype=bool))),
      np.ones(8, dtype=bool),
    )

    m1 = rng.random((32, 64)) < 0.98
    m2 = rng.random((32, 64)) < 0.98
    spec_a = all_match.specialize(m1, m2)
    assert "&= (uint8_t)(" in spec_a.source
    np.testing.assert_array_equal(np.asarray(all_match(m1, m2)), np.all(m1 & m2, axis=1))
    np.testing.assert_array_equal(
      np.asarray(all_match(np.ones((4, 0), dtype=bool), np.ones((4, 0), dtype=bool))),
      np.ones(4, dtype=bool),
    )


def test_broadcast_materializes_expensive_delayed_expression():
  """Expensive delayed expressions expanded via broadcast are computed once, not per broadcast lane."""

  @par.jit
  def weighted_scatter(disp, r2, src, n_nodes):
    msg = disp * (np.exp(-r2) / np.sqrt(r2))[:, None]
    flat = (3 * src[:, None] + np.arange(3)).reshape(-1)
    return par.scatter_add(3 * n_nodes, flat, msg.reshape(-1)).reshape((n_nodes, 3))

  rng = np.random.default_rng(19)
  n_nodes, n_edges = 64, 400
  disp = rng.normal(size=(n_edges, 3))
  r2 = np.sum(disp * disp, axis=1) + 0.5
  src = rng.integers(0, n_nodes, size=n_edges, dtype=np.int64)

  with par.options(backend="multicore", num_threads=4):
    spec = weighted_scatter.specialize(disp, r2, src, n_nodes)
    # Materialized before broadcast -> exp() evaluated once in a 1D loop, not in the scatter body
    assert "bcast_" in spec.source
    # Unflattened 2D scatter -> combine_chunk passes -nchunks instead of cost 0
    entry = spec.source[spec.source.index("parakeet_entry(") :]
    assert ", 0, INT64_C(0), 0);" not in entry

    out = np.asarray(weighted_scatter(disp, r2, src, n_nodes))
    ref = np.zeros((n_nodes, 3), dtype=np.float64)
    np.add.at(ref, src, disp * (np.exp(-r2) / np.sqrt(r2))[:, None])
    np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12)

    # Reverse-mode AD over the materialized broadcast + unflattened 2D scatter
    def loss(d):
      m = weighted_scatter(d, np.sum(d * d, axis=1) + 0.5, src, n_nodes)
      return 0.5 * np.sum(m * m)

    vg = par.value_and_grad(loss)
    val, g = vg(disp)
    eps = 1e-6
    for idx_i, idx_j in ((0, 0), (17, 2), (399, 1)):
      dp = disp.copy()
      dm = disp.copy()
      dp[idx_i, idx_j] += eps
      dm[idx_i, idx_j] -= eps
      fd = (loss(dp) - loss(dm)) / (2 * eps)
      np.testing.assert_allclose(np.asarray(g)[idx_i, idx_j], fd, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(float(val), float(loss(disp)), rtol=1e-12)


def test_scatter_unflattens_reshaped_nd_inputs_and_edge_cases():
  """Flattened 2D scatter_add recovers 2D IndexScatter (zero inner floordiv) and guards empty shapes."""

  @par.jit
  def msg_pass(h, src, dst):
    n, c = h.shape
    offsets = (dst[:, None] * c + np.arange(c)).reshape(-1)
    return par.scatter_add(n * c, offsets, h[src].reshape(-1)).reshape((n, c))

  rng = np.random.default_rng(23)
  h = rng.normal(size=(128, 16)).astype(np.float32)
  src = rng.integers(0, 128, size=512, dtype=np.int64)
  dst = rng.integers(0, 128, size=512, dtype=np.int64)

  with par.options(backend="multicore", num_threads=4):
    spec = msg_pass.specialize(h, src, dst)
    entry = spec.source[spec.source.index("parakeet_entry(") :]
    # Standalone gather check on src is guarded by (c == 0) instead of running unconditionally
    assert "if ((h_n1_" in entry or "== INT64_C(0)))" in entry
    out = np.asarray(msg_pass(h, src, dst))
    ref = np.zeros_like(h)
    np.add.at(ref, dst, h[src])
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)

    # Empty edges and empty channels edge cases
    empty_idx = np.empty(0, dtype=np.int64)
    np.testing.assert_array_equal(np.asarray(msg_pass(h, empty_idx, empty_idx)), np.zeros_like(h))
    h0 = np.empty((16, 0), dtype=np.float32)
    np.testing.assert_array_equal(
      np.asarray(msg_pass(h0, np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int64))),
      np.zeros((16, 0), dtype=np.float32),
    )
    # Out-of-bounds src must still raise IndexError even when channels == 0
    with pytest.raises(IndexError):
      msg_pass(h0, np.array([99], dtype=np.int64), np.array([0], dtype=np.int64))


def test_irregular_and_expensive_scalar_work_estimation():
  """Irregular/unknown-bound nested loops keep dynamic cost=0, while uniform loops weight exp/sqrt."""

  @par.jit
  def csr_spmv(offs, cols, vals, x):
    n = len(offs) - 1
    out = np.empty(n, dtype=np.float64)

    def _row(i):
      s = 0.0
      for e in range(offs[i], offs[i + 1]):
        s += vals[e] * x[cols[e]]
      out[i] = s

    par.parfor(_row, n)
    return out

  @par.jit
  def chunked_parfor(X):
    n, d = X.shape
    n_chunks = 64
    chunk = (n + n_chunks - 1) // n_chunks
    out = np.zeros(n_chunks, dtype=np.float64)

    def _c(c):
      lo = c * chunk
      hi = lo + chunk
      if hi > n:
        hi = n
      s = 0.0
      for i in range(lo, hi):
        for j in range(d):
          s += X[i, j]
      out[c] = s

    par.parfor(_c, n_chunks)
    return out

  @par.jit
  def radial_weight(disp):
    r2 = np.sum(disp * disp, axis=1)
    return np.exp(-r2) / np.sqrt(r2)

  @par.jit
  def hist_per_feature(X_bin, vals, n_bins):
    n_rows, n_feat = X_bin.shape
    out = np.zeros((n_feat, n_bins), dtype=np.float32)

    def _feat(f):
      for i in range(n_rows):
        b = X_bin[i, f]
        out[f, b] = out[f, b] + vals[i]

    par.parfor(_feat, n_feat)
    return out

  rng = np.random.default_rng(41)
  offs = np.array([0, 2, 5, 6, 10], dtype=np.int64)
  cols = rng.integers(0, 4, size=10, dtype=np.int64)
  vals = rng.normal(size=10)
  x = rng.normal(size=4)
  X = rng.normal(size=(256, 8))
  disp = rng.normal(size=(512, 3)) + 2.0
  X_bin = rng.integers(0, 16, size=(200, 32), dtype=np.int32)
  h_vals = rng.normal(size=200).astype(np.float32)

  with par.options(backend="multicore", num_threads=4):
    sp_csr = csr_spmv.specialize(offs, cols, vals, x)
    assert ", 0, INT64_C(0), 0);" in sp_csr.source

    sp_chk = chunked_parfor.specialize(X)
    assert "parakeet_num_chunks(rt, INT64_C(64), 0, INT64_C(0), 0);" in sp_chk.source

    sp_rad = radial_weight.specialize(disp)
    # Scalar exp/sqrt weight (24) is added to inner axis dim (3) without penalizing plain divisions
    assert "INT64_C(24) +" in sp_rad.source

    sp_hist = hist_per_feature.specialize(X_bin, h_vals, 16)
    # Checked non-SIMD histogram update multiplies inner trip count so mid-size features stay parallel
    entry_hist = sp_hist.source[sp_hist.source.index("parakeet_entry(") :]
    assert "* INT64_C(" in entry_hist

    np.testing.assert_allclose(np.asarray(chunked_parfor(X)).sum(), X.sum(), rtol=1e-12)
    r2_ref = np.sum(disp * disp, axis=1)
    np.testing.assert_allclose(np.asarray(radial_weight(disp)), np.exp(-r2_ref) / np.sqrt(r2_ref), rtol=1e-12)
    got_h = np.asarray(hist_per_feature(X_bin, h_vals, 16))
    ref_h = np.zeros((32, 16), dtype=np.float32)
    for f in range(32):
      np.add.at(ref_h[f], X_bin[:, f], h_vals)
    np.testing.assert_allclose(got_h, ref_h, rtol=1e-5, atol=1e-5)


def test_tiny_gemm_inline_avoids_blas_thread_churn(monkeypatch):
  """Tiny GEMMs (flops <= 16384) execute inline without toggling BLAS thread pools."""
  if blas.find() is None:
    pytest.skip("CPU BLAS unavailable")

  calls: list[int] = []
  cur = [16]

  @ctypes.CFUNCTYPE(ctypes.c_int)
  def mock_get():
    return cur[0]

  @ctypes.CFUNCTYPE(None, ctypes.c_int)
  def mock_set(nt):
    calls.append(int(nt))
    cur[0] = int(nt)

  ctrl = (ctypes.c_int64 * 5)(
    ctypes.cast(mock_get, ctypes.c_void_p).value,
    ctypes.cast(mock_set, ctypes.c_void_p).value,
    0,
    0,
    0,
  )
  monkeypatch.setattr(blas, "thread_ctrl", lambda: ctypes.addressof(ctrl))

  @par.jit
  def tiny_mm(a, b):
    return a @ b

  rng = np.random.default_rng(31)
  with par.options(backend="multicore", num_threads=4, blas=True, verify=True):
    for dt, tol in ((np.float32, 1e-4), (np.float64, 1e-11)):
      for m, k, n in ((3, 3, 3), (1000, 3, 3), (16, 16, 16)):
        a = rng.normal(size=(m, k)).astype(dt)
        b = rng.normal(size=(k, n)).astype(dt)
        np.testing.assert_allclose(np.asarray(tiny_mm(a, b)), a @ b, rtol=tol, atol=tol)

  assert calls == []
  assert cur[0] == 16
  assert ctrl[2] == ctrl[3] == 0
