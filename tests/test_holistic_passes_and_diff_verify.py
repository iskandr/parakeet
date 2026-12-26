"""Tests and differential verification for the four holistic compiler passes:

1. C-emitter ``select`` SIMD-math hoisting + UB-free ``parakeet_simd_expf`` / branchless ``parakeet_simd_logf``.
2. Unified N-D CPU row-outer loop interchange (``IndexReduce`` and sequential ``ForRange`` / ``IndexMap``).
3. Parallel CPU ``zero=1`` allocation (including nested re-entrancy) + stronger ``elide_dead_zero_allocs``.
4. O(1) scalar GPU element reads (hook -11) + general identity ``ssa.Scatter -> ssa.Map`` & ``CustomAD`` dim unification.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.device import DeviceArray
from parakeet.ndtypes import BufType, Float32, Int64
from parakeet.ssa import ir as ssa
from parakeet.ssa.simplify import ssa_algebraic_simplify
from parakeet.ssa.verify import verify_ssa
from parakeet.syntax import ir, ops
from parakeet.transforms.simplify import elide_dead_zero_allocs
from parakeet.transforms.verify import verify

# ---------------------------------------------------------------------------
# Pass 1: C-emitter select SIMD-math hoisting + NaN-safe / branchless SIMD math
# ---------------------------------------------------------------------------


@par.jit
def _simd_select_exp(x, m):
  n = x.shape[0]
  out = np.empty(n, dtype=np.float32)
  for i in range(n):
    xi = x[i]
    mi = m[i]
    out[i] = np.float32(0.0) if xi == np.float32(-np.inf) else (np.float32(1.0) if xi == mi else np.exp(xi - mi))
  return out


@par.jit
def _simd_select_log(x):
  n = x.shape[0]
  out = np.empty(n, dtype=np.float32)
  for i in range(n):
    xi = x[i]
    out[i] = np.log(xi) if xi > np.float32(0.0) else np.float32(-1.0)
  return out


@par.jit
def _simd_select_tanh(x):
  n = x.shape[0]
  out = np.empty(n, dtype=np.float32)
  for i in range(n):
    xi = x[i]
    out[i] = np.tanh(xi) if xi > np.float32(-5.0) else np.float32(-1.0)
  return out


@par.jit
def _simd_select_guarded_load(x, idx):
  # Load inside ternary branch guarded by bounds check must NEVER be speculatively hoisted!
  n = x.shape[0]
  m = idx.shape[0]
  out = np.empty(m, dtype=np.float32)
  for i in range(m):
    k = idx[i]
    out[i] = np.exp(x[k]) if (k >= 0 and k < n) else np.float32(0.0)
  return out


def test_simd_select_math_hoisting_and_ieee_edge_cases():
  """Hoisted SIMD exp/log/tanh preserve IEEE edge cases (NaN, +-inf, -0.0, subnormals) and vectorize under GCC."""
  x = np.array(
    [
      np.nan,
      -np.inf,
      np.inf,
      0.0,
      -0.0,
      1e-42,
      1e-39,
      -1e-39,
      -200.0,
      -5.0,
      -1.25,
      0.5,
      1.0,
      3.5,
      100.0,
      2.0,
    ]
    * 4,
    dtype=np.float32,
  )
  m = np.array(
    [
      0.0,
      -np.inf,
      np.inf,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      -10.0,
      0.0,
      0.0,
      0.5,
      2.0,
      1.0,
      10.0,
      2.0,
    ]
    * 4,
    dtype=np.float32,
  )
  with par.options(backend="multicore", num_threads=2):
    got_e = np.asarray(_simd_select_exp(x, m))
    got_lg = np.asarray(_simd_select_log(x))
    got_th = np.asarray(_simd_select_tanh(x))
    src_e = _simd_select_exp.specialize(x, m).source
    src_lg = _simd_select_log.specialize(x).source
    src_th = _simd_select_tanh.specialize(x).source

  for name, src in (("exp", src_e), ("log", src_lg), ("tanh", src_th)):
    assert "_sm_" in src, f"Expected pure float32 {name} inside select to be hoisted as _sm_* temporary"

  with np.errstate(all="ignore"):
    ref_e = np.where(x == np.float32(-np.inf), np.float32(0.0), np.where(x == m, np.float32(1.0), np.exp(x - m)))
    ref_lg = np.where(x > np.float32(0.0), np.log(x), np.float32(-1.0))
    ref_th = np.where(x > np.float32(-5.0), np.tanh(x), np.float32(-1.0))

  np.testing.assert_allclose(got_e, ref_e, rtol=1e-5, atol=1e-6, equal_nan=True)
  np.testing.assert_allclose(got_lg, ref_lg, rtol=1e-5, atol=1e-6, equal_nan=True)
  np.testing.assert_allclose(got_th, ref_th, rtol=1e-5, atol=1e-6, equal_nan=True)

  # Confirm GCC-15 auto-vectorizes each hoisted loop when available locally
  gcc15 = shutil.which("gcc-15")
  if gcc15 is not None:
    with tempfile.TemporaryDirectory() as td:
      for name, src in (("exp", src_e), ("log", src_lg), ("tanh", src_th)):
        cpath = Path(td) / f"hoist_{name}.c"
        opath = Path(td) / f"hoist_{name}.o"
        cpath.write_text(src)
        proc = subprocess.run(
          [gcc15, "-O3", "-fno-trapping-math", "-fopt-info-vec-optimized", "-c", str(cpath), "-o", str(opath)],
          capture_output=True,
          text=True,
          check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "loop vectorized" in proc.stderr, f"GCC-15 did not vectorize hoisted {name} loop:\n{proc.stderr}"


def test_simd_select_math_never_hoists_guarded_oob_load():
  """Math calls whose arguments contain Load inside a select/if branch must NEVER be speculatively hoisted."""
  x = np.linspace(-1.0, 2.0, 16, dtype=np.float32)
  # Includes wildly out-of-bounds indices that would segfault if speculatively loaded
  idx = np.array([-1000000, -1, 0, 5, 15, 16, 1000000, 3] * 8, dtype=np.int64)
  with par.options(backend="multicore", num_threads=2):
    got = np.asarray(_simd_select_guarded_load(x, idx))
  valid = (idx >= 0) & (idx < x.shape[0])
  want = np.where(valid, np.exp(x[np.clip(idx, 0, x.shape[0] - 1)]), np.float32(0.0))
  np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# Pass 2: Unified N-D CPU row-outer loop interchange (reduce + sequential loops)
# ---------------------------------------------------------------------------


@par.jit
def _batched_3d_nonassoc_fold(indptr, indices, data, rhs):
  # 3-D IndexMap((B, N, K)) with inner non-associative fold over sparse row range.
  b_dim = rhs.shape[0]
  n_dim = indptr.shape[0] - 1
  k_dim = rhs.shape[2]

  def _cell(bij):
    b, i, j = bij
    lo = indptr[i]
    hi = indptr[i + 1]
    acc = np.float64(0.25)
    for p in range(lo, hi):
      acc = np.float64(0.75) * acc + data[p] * rhs[b, indices[p], j]
    return acc

  return par.imap(_cell, (b_dim, n_dim, k_dim))


@par.jit
def _batched_4d_spmm_fold(indptr, indices, data, rhs):
  # 4-D IndexMap((B, H, N, K)) with inner sum reduction over sparse row range.
  b_dim, h_dim, _m_dim, k_dim = rhs.shape
  n_dim = indptr.shape[0] - 1

  def _cell(bhij):
    b, h, i, j = bhij
    lo = indptr[i]
    hi = indptr[i + 1]
    acc = np.float32(0.0)
    for p in range(lo, hi):
      acc = acc + data[p] * rhs[b, h, indices[p], j]
    return acc

  return par.imap(_cell, (b_dim, h_dim, n_dim, k_dim))


@par.jit
def _batched_3d_ragged_softmax(x, offsets):
  # 3-D IndexMap((B, Nseg, K)) with 3 sequential passes (max + exp-sum + normalize) over ragged segments.
  b_dim = x.shape[0]
  nseg = offsets.shape[0] - 1
  k_dim = x.shape[2]
  out = np.empty_like(x)

  def _cell(bsj):
    b, s, j = bsj
    lo = offsets[s]
    hi = offsets[s + 1]
    mx = np.float32(-np.inf)
    for p in range(lo, hi):
      v = x[b, p, j]
      if v > mx:
        mx = v
    denom = np.float32(0.0)
    for p in range(lo, hi):
      v = x[b, p, j]
      denom = denom + (np.float32(0.0) if v == np.float32(-np.inf) else np.exp(v - mx))
    for p in range(lo, hi):
      v = x[b, p, j]
      w = np.float32(0.0) if (v == np.float32(-np.inf) or denom == np.float32(0.0)) else np.exp(v - mx) / denom
      out[b, p, j] = w
    return mx

  mx_out = par.imap(_cell, (b_dim, nseg, k_dim))
  return out, mx_out


@par.jit
def _mutable_j_inv_scalar_guard(x, offsets):
  # Contains a mutable j-invariant counter inside the loop -> interchange must safely preserve exact count.
  nseg = offsets.shape[0] - 1
  k_dim = x.shape[1]

  def _cell(sj):
    s, j = sj
    lo = offsets[s]
    hi = offsets[s + 1]
    cnt = np.int64(0)
    acc = np.float32(0.0)
    for p in range(lo, hi):
      cnt = cnt + np.int64(1)
      acc = acc + x[p, j] * np.float32(cnt)
    return acc

  return par.imap(_cell, (nseg, k_dim))


@pytest.mark.parametrize("b_dim,k_dim", [(0, 16), (2, 0), (3, 1), (3, 150)])
def test_nd_row_outer_reduce_map_3d_and_4d_with_nonassoc_fold(b_dim, k_dim):
  """Rank-3 and rank-4 row-outer reduce interchange preserves exact non-associative fold order and zero dims."""
  rng = np.random.default_rng(701 + b_dim * 17 + k_dim)
  n, m = 12, 10
  counts = rng.integers(0, 6, size=n, dtype=np.int64)
  counts[0] = 0  # empty row
  indptr = np.r_[0, np.cumsum(counts)]
  nnz = int(indptr[-1])
  indices = rng.integers(0, m, size=nnz, dtype=np.int64)
  data64 = rng.normal(size=nnz).astype(np.float64)
  rhs64 = rng.normal(size=(b_dim, m, k_dim)).astype(np.float64)

  with par.options(backend="multicore", num_threads=2):
    got3 = np.asarray(_batched_3d_nonassoc_fold(indptr, indices, data64, rhs64))
    src3 = _batched_3d_nonassoc_fold.specialize(indptr, indices, data64, rhs64).source

  if k_dim != 1:
    assert "ro_q" in src3, "Expected 3-D row-outer coordinate decode in generated C"
  ref3 = np.full((b_dim, n, k_dim), 0.25, dtype=np.float64)
  for b in range(b_dim):
    for i in range(n):
      acc = np.full(k_dim, 0.25, dtype=np.float64)
      for p in range(int(indptr[i]), int(indptr[i + 1])):
        acc = 0.75 * acc + data64[p] * rhs64[b, indices[p], :]
      ref3[b, i, :] = acc
  np.testing.assert_allclose(got3, ref3, rtol=1e-13, atol=1e-13)

  if b_dim > 0 and k_dim > 0:
    h_dim = 2
    data32 = data64.astype(np.float32)
    rhs4 = rng.normal(size=(b_dim, h_dim, m, k_dim)).astype(np.float32)
    with par.options(backend="multicore", num_threads=2):
      got4 = np.asarray(_batched_4d_spmm_fold(indptr, indices, data32, rhs4))
      src4 = _batched_4d_spmm_fold.specialize(indptr, indices, data32, rhs4).source
    if k_dim != 1:
      assert "ro_q" in src4, "Expected 4-D row-outer coordinate decode in generated C"
    ref4 = np.zeros((b_dim, h_dim, n, k_dim), dtype=np.float32)
    for b in range(b_dim):
      for h in range(h_dim):
        for i in range(n):
          lo, hi = int(indptr[i]), int(indptr[i + 1])
          if hi > lo:
            ref4[b, h, i, :] = (data32[lo:hi, None] * rhs4[b, h, indices[lo:hi], :]).sum(axis=0)
    np.testing.assert_allclose(got4, ref4, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("b_dim,k_dim", [(0, 16), (2, 0), (3, 96)])
def test_nd_row_outer_loop_map_3d_and_mutable_inv_guard(b_dim, k_dim):
  """Rank-3 sequential loop-map interchange matches reference across empty segments and multi-tile K > 64."""
  rng = np.random.default_rng(702 + b_dim * 31 + k_dim)
  lens = np.array([0, 1, 5, 0, 7, 3], dtype=np.int64)
  offsets = np.r_[0, np.cumsum(lens)]
  total = int(offsets[-1])
  x = rng.normal(0.0, 2.5, size=(b_dim, total, k_dim)).astype(np.float32)
  if b_dim > 0 and k_dim > 0:
    x[0, 1, 0] = -np.inf  # all -inf segment entry

  with par.options(backend="multicore", num_threads=2):
    got, _mx = _batched_3d_ragged_softmax(x, offsets)
    got = np.asarray(got)
    src = _batched_3d_ragged_softmax.specialize(x, offsets).source
  assert "rl_tile" in src and "ro_q" in src

  ref = np.empty_like(x)
  for b in range(b_dim):
    for s in range(len(lens)):
      lo, hi = int(offsets[s]), int(offsets[s + 1])
      if hi == lo:
        continue
      seg = x[b, lo:hi, :].astype(np.float64)
      mx = np.max(seg, axis=0, keepdims=True)
      with np.errstate(invalid="ignore"):
        ex = np.where(seg == -np.inf, 0.0, np.exp(seg - mx))
      denom = np.sum(ex, axis=0, keepdims=True)
      with np.errstate(divide="ignore", invalid="ignore"):
        ref[b, lo:hi, :] = np.where(denom == 0.0, 0.0, ex / denom).astype(np.float32)
  np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)

  # Mutable j-invariant scalar counter guard
  x2 = rng.normal(size=(total, 20)).astype(np.float32)
  with par.options(backend="multicore", num_threads=2):
    got_g = np.asarray(_mutable_j_inv_scalar_guard(x2, offsets))
  ref_g = np.zeros((len(lens), 20), dtype=np.float32)
  for s in range(len(lens)):
    lo, hi = int(offsets[s]), int(offsets[s + 1])
    for step, p in enumerate(range(lo, hi), start=1):
      ref_g[s, :] += x2[p, :] * np.float32(step)
  np.testing.assert_allclose(got_g, ref_g, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# Pass 3: Parallel CPU zero=1 allocation + stronger elide_dead_zero_allocs
# ---------------------------------------------------------------------------


@par.jit
def _large_zero_alloc_scatter(idx, vals, n):
  # Forces a > 2 MiB zero=1 allocation on CPU (partial scatter keeps zero=True!).
  out = np.zeros(n, dtype=np.float32)
  for i in range(idx.shape[0]):
    out[idx[i]] += vals[i]
  return out


@par.jit
def _nested_parfor_large_zero_alloc(n_chunks, buf_len):
  # Allocates > 2 MiB zero=1 buffers INSIDE parallel workers to test re-entrant safety (no deadlock!).
  sums = np.zeros(n_chunks, dtype=np.float32)

  def _worker(c):
    buf = np.zeros(buf_len, dtype=np.float32)
    buf[c] = np.float32(c + 1)
    buf[buf_len - 1 - c] = np.float32(2.0)
    total = np.float32(0.0)
    for k in range(buf_len):
      total += buf[k]
    sums[c] = total

  par.parfor(_worker, n_chunks)
  return sums


def test_parallel_cpu_zero_alloc_large_and_nested_reentrant():
  """Large (> 2 MiB) zero=1 allocations parallelize cleanly, zero recycled pool buffers, and never deadlock when nested."""
  n = 1024 * 1024  # 4 MiB float32
  idx = np.array([0, 17, n // 2, n - 1], dtype=np.int64)
  vals = np.array([1.5, -2.5, 3.25, 4.75], dtype=np.float32)

  with par.options(backend="multicore", num_threads=4):
    # Run repeatedly to exercise recycled CPU pool buffers filled with non-zero bytes
    for _ in range(3):
      got = np.asarray(_large_zero_alloc_scatter(idx, vals, n))
      got_copy = got.copy()
      got.fill(np.float32(99.0))
      nonzero = np.nonzero(got_copy)[0]
      np.testing.assert_array_equal(nonzero, idx)
      np.testing.assert_allclose(got_copy[idx], vals)

    # Re-entrancy: > 2 MiB zero-alloc inside par.parfor workers must not deadlock
    buf_len = 600_000  # 2.4 MiB float32 per worker
    sums = np.asarray(_nested_parfor_large_zero_alloc(4, buf_len))
    np.testing.assert_allclose(sums, np.array([3.0, 4.0, 5.0, 6.0], dtype=np.float32))


def test_elide_dead_zero_allocs_nested_rect_alias_and_negative_guards():
  """elide_dead_zero_allocs handles nested rectangular maps + read-only aliases, and keeps zero=True for ragged/guarded/reading maps."""
  # 1. Nested rectangular 2-D IndexMap + buffer alias -> elides zero=True
  sc = ir.Scope("fn")
  n = ir.Var("n", Int64)
  m = ir.Var("m", Int64)
  src = ir.Var("src", BufType(Float32))
  dst = ir.Var("dst", BufType(Float32))
  alias = ir.Var("alias", BufType(Float32))
  i, j = ir.Var("i", Int64), ir.Var("j", Int64)
  inner_sc = ir.Scope("inner", sc)
  outer_sc = ir.Scope("outer", sc)
  flat = ops.iadd(ops.imul(i, m), j)
  inner_mp = ir.IndexMap((m,), (j,), [ir.Store(alias, flat, ir.Load(src, flat)), ir.ReleaseScope(inner_sc)], inner_sc)
  outer_mp = ir.IndexMap((n,), (i,), [inner_mp, ir.ReleaseScope(outer_sc)], outer_sc)
  alloc = ir.Alloc(dst, ops.imul(n, m), zero=True)
  fn = ir.Function(
    name="nested_rect_alias",
    params=[ir.ArrayParam(src, ir.Var("off", Int64), (n, m), None, writes=False)],
    results=[ir.ArrayResult(dst, ops.ZERO, (n, m), (m, ops.ONE), Float32)],
    body=[alloc, ir.Assign(alias, dst), outer_mp, ir.ReleaseScope(sc)],
    scope=sc,
  )
  verify(fn, "before")
  assert elide_dead_zero_allocs(fn) == 1
  assert alloc.zero is False
  verify(fn, "after")

  # 2. Negative guard: ragged nested IndexMap (inner shape depends on outer index i) MUST keep zero=True!
  sc2 = ir.Scope("fn2")
  n2 = ir.Var("n2", Int64)
  src2 = ir.Var("src2", BufType(Float32))
  dst2 = ir.Var("dst2", BufType(Float32))
  i2, j2 = ir.Var("i2", Int64), ir.Var("j2", Int64)
  in2_sc = ir.Scope("in2", sc2)
  out2_sc = ir.Scope("out2", sc2)
  rag_shape = ops.iadd(i2, ops.ONE)
  flat2 = ops.iadd(ops.imul(i2, rag_shape), j2)
  in2 = ir.IndexMap((rag_shape,), (j2,), [ir.Store(dst2, flat2, ir.Load(src2, j2)), ir.ReleaseScope(in2_sc)], in2_sc)
  out2 = ir.IndexMap((n2,), (i2,), [in2, ir.ReleaseScope(out2_sc)], out2_sc)
  alloc2 = ir.Alloc(dst2, ops.imul(n2, n2), zero=True)
  fn2 = ir.Function(
    name="ragged_nested",
    params=[ir.ArrayParam(src2, ir.Var("off2", Int64), (n2,), None, writes=False)],
    results=[ir.ArrayResult(dst2, ops.ZERO, (n2, n2), (n2, ops.ONE), Float32)],
    body=[alloc2, out2, ir.ReleaseScope(sc2)],
    scope=sc2,
  )
  verify(fn2, "before")
  assert elide_dead_zero_allocs(fn2) == 0
  assert alloc2.zero is True

  # 3. Negative guard: alias read before store MUST keep zero=True!
  sc3 = ir.Scope("fn3")
  n3 = ir.Var("n3", Int64)
  dst3 = ir.Var("dst3", BufType(Float32))
  alias3 = ir.Var("alias3", BufType(Float32))
  i3 = ir.Var("i3", Int64)
  m3_sc = ir.Scope("m3", sc3)
  m3 = ir.IndexMap(
    (n3,),
    (i3,),
    [
      ir.Store(alias3, i3, ops.prim("add", (ir.Load(dst3, i3), ops.const(1.0, Float32)), Float32)),
      ir.ReleaseScope(m3_sc),
    ],
    m3_sc,
  )
  alloc3 = ir.Alloc(dst3, n3, zero=True)
  fn3 = ir.Function(
    name="alias_read",
    params=[n3],
    results=[ir.ArrayResult(dst3, ops.ZERO, (n3,), (ops.ONE,), Float32)],
    body=[alloc3, ir.Assign(alias3, dst3), m3, ir.ReleaseScope(sc3)],
    scope=sc3,
  )
  verify(fn3, "before")
  assert elide_dead_zero_allocs(fn3) == 0
  assert alloc3.zero is True


# ---------------------------------------------------------------------------
# Pass 4: 8-byte scalar GPU read (hook -11) + general identity Scatter -> Map
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX C++")
def test_gpu_scalar_read_elem_o1_bytes_dirty_preservation_and_guards(monkeypatch):
  """Top-level scalar reads on GPU-resident buffers transfer only 4/8 bytes, keep dirty=True, and guard short-circuit loads."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def gpu_scan_and_scalar_read(x):
    # np.cumsum runs on GPU and cannot be rematerialized at y[n - 1], so y is genuinely dirty on GPU
    # when the host reads y[0] and y[-1] before launching the dependent GPU scaling kernel.
    y = np.cumsum(x)
    s = y[0] + y[y.shape[0] - 1]
    z = y * s
    return y, z

  @par.jit
  def gpu_short_circuit_empty_guard(x):
    n = x.shape[0]
    ok = (n == 0) or (x[0] >= np.float32(-1e9))
    return ok

  @par.jit
  def gpu_host_loop_bulk_read(x):
    y = np.cumsum(x)
    acc = np.float32(0.0)
    for i in range(y.shape[0]):
      acc += y[i]
    return acc

  x0 = np.ones(1024, dtype=np.float32)  # 4096 bytes
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    dx = par.to_device(x0, backend="cuda")
    # Warm up compilation first
    y_w, z_w = gpu_scan_and_scalar_read(dx)
    spec = gpu_scan_and_scalar_read.specializations[0]
    assert "parakeet_dev_read_elem(" in spec.module.source

    dev = dx._device
    dev.download_bytes = 0
    dev.downloads = 0
    y, z = gpu_scan_and_scalar_read(dx)
    assert isinstance(y, DeviceArray) and isinstance(z, DeviceArray)
    # Only two 4-byte float32 scalar elements downloaded during the call (8 bytes, NOT 4096 bytes!)
    assert dev.download_bytes == 8, f"Expected 8-byte scalar D2H read, got {dev.download_bytes} bytes"

    # Full materialization must still see ALL 1024 GPU-computed elements (dirty was NOT cleared!)
    ref_y = np.cumsum(x0)
    ref_z = ref_y * (ref_y[0] + ref_y[-1])
    np.testing.assert_allclose(np.asarray(y), ref_y, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(z), ref_z, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(y_w), ref_y, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(z_w), ref_z, rtol=1e-5, atol=1e-5)

    # Short-circuit load on 0-length GPU buffer must NOT eagerly evaluate x[0]
    d_empty = par.to_device(np.zeros(0, dtype=np.float32), backend="cuda")
    assert bool(gpu_short_circuit_empty_guard(d_empty)) is True

    # Host loop reading array elements still works cleanly (bulk sync outside loop)
    got_sum = float(gpu_host_loop_bulk_read(dx))
    np.testing.assert_allclose(got_sum, float(np.cumsum(x0).sum()), rtol=1e-4)


def test_general_identity_scatter_to_map_all_combiners_and_guards():
  """Identity ssa.Scatter rewrites to ssa.Map for add, mul, assign, and arbitrary user Folds, while preserving non-identity/masked scatters."""
  n = ir.Var("n", Int64)
  src_val = ssa.Val("src", ssa.TensorType(Float32, (n,)))

  def _make_fn(name, op, init_zero=True, fill_val=None, fold=None, dest_expr=None, where=None):
    i = ir.Var("i", Int64)
    init_v = ssa.Val("init", ssa.TensorType(Float32, (n,)))
    out_v = ssa.Val("out", ssa.TensorType(Float32, (n,)))
    lit = ssa.LiteralTensor(init_v, fill_value=fill_val, zero=init_zero)
    val_e = ssa.TensorGet(src_val, (i,))
    dest = (i,) if dest_expr is None else (dest_expr(i),)
    sc = ssa.Scatter(
      shape=(n,),
      indices=(i,),
      updates=(ssa.ScatterUpdate(val_e, op, fold=fold),),
      dests=dest,
      init_tensor=init_v,
      result=out_v,
      where=where(i) if where is not None else None,
      ordered=(op == "assign"),
    )
    fn = ssa.Function(
      name=name,
      params=[n, src_val],
      results=[out_v],
      body=[lit, sc],
    )
    verify_ssa(fn, f"{name} before")
    return fn

  # 1. Zero-init add -> Map yielding src[i], dead LiteralTensor eliminated
  fn_add0 = _make_fn("id_add0", "add", init_zero=True)
  ssa_algebraic_simplify(fn_add0)
  verify_ssa(fn_add0, "id_add0 after")
  assert len(fn_add0.body) == 1 and isinstance(fn_add0.body[0], ssa.Map)

  # 2. One-init mul -> Map yielding src[i], dead LiteralTensor eliminated
  fn_mul1 = _make_fn("id_mul1", "mul", init_zero=False, fill_val=ops.const(1.0, Float32))
  ssa_algebraic_simplify(fn_mul1)
  verify_ssa(fn_mul1, "id_mul1 after")
  assert len(fn_mul1.body) == 1 and isinstance(fn_mul1.body[0], ssa.Map)

  # 3. Non-identity add (init=5.0) -> Map yielding init[i] + src[i] (no Scatter!)
  fn_add5 = _make_fn("id_add5", "add", init_zero=False, fill_val=ops.const(5.0, Float32))
  ssa_algebraic_simplify(fn_add5)
  verify_ssa(fn_add5, "id_add5 after")
  assert any(isinstance(st, ssa.Map) for st in fn_add5.body)
  assert not any(isinstance(st, ssa.Scatter) for st in fn_add5.body)

  # 4. assign -> Map yielding src[i], dead LiteralTensor eliminated
  fn_asg = _make_fn("id_assign", "assign", init_zero=True)
  ssa_algebraic_simplify(fn_asg)
  verify_ssa(fn_asg, "id_assign after")
  assert len(fn_asg.body) == 1 and isinstance(fn_asg.body[0], ssa.Map)

  # 5. Arbitrary user-defined non-associative Fold (2 * a + b) -> Map inlining fold!
  fa = ir.Var("fa", Float32)
  fb = ir.Var("fb", Float32)
  fr = ir.Var("fr", Float32)
  ft = ir.Var("ft", Float32)
  custom_fold = ir.Fold(
    result=fr,
    value=fb,
    a=fa,
    b=fb,
    combine=[ir.Assign(ft, ops.prim("mul", (ops.const(2.0, Float32), fa), Float32))],
    combined=ops.prim("add", (ft, fb), Float32),
  )
  fn_fold = _make_fn("id_custom_fold", "fold", init_zero=False, fill_val=ops.const(3.0, Float32), fold=custom_fold)
  ssa_algebraic_simplify(fn_fold)
  verify_ssa(fn_fold, "id_custom_fold after")
  assert any(isinstance(st, ssa.Map) for st in fn_fold.body)
  assert not any(isinstance(st, ssa.Scatter) for st in fn_fold.body)

  # 6. Negative guards: non-identity destination and masked where stay ssa.Scatter
  fn_rev = _make_fn("non_id_dest", "add", init_zero=True, dest_expr=lambda iv: ops.isub(ops.isub(n, ops.ONE), iv))
  ssa_algebraic_simplify(fn_rev)
  verify_ssa(fn_rev, "non_id_dest after")
  assert any(isinstance(st, ssa.Scatter) for st in fn_rev.body)

  fn_mask = _make_fn("masked_id", "add", init_zero=True, where=lambda iv: ops.cmp("gt", iv, ops.ZERO))
  ssa_algebraic_simplify(fn_mask)
  verify_ssa(fn_mask, "masked_id after")
  assert any(isinstance(st, ssa.Scatter) for st in fn_mask.body)


# ---------------------------------------------------------------------------
# Offline pass-by-pass / cross-backend differential oracle
# ---------------------------------------------------------------------------


def test_differential_oracle_c_vs_multicore_vs_cuda_sim(monkeypatch):
  """Compare minimal-opt serial C vs full-opt multicore vs CUDA simulator on adversarial inputs."""
  rng = np.random.default_rng(2026)

  # 1. SIMD select transcendentals with IEEE edge values
  x_edge = np.array([np.nan, -np.inf, np.inf, 0.0, -0.0, 1e-41, -7.0, 0.25, 2.5, 95.0], dtype=np.float32)
  m_edge = np.array([0.0, -np.inf, np.inf, 0.0, 0.0, 0.0, 0.0, 0.25, 1.0, 10.0], dtype=np.float32)
  with par.options(backend="c", fusion=False):
    c_e = np.asarray(_simd_select_exp(x_edge, m_edge))
    c_lg = np.asarray(_simd_select_log(x_edge))
    c_th = np.asarray(_simd_select_tanh(x_edge))
  with par.options(backend="multicore", num_threads=2):
    mc_e = np.asarray(_simd_select_exp(x_edge, m_edge))
    mc_lg = np.asarray(_simd_select_log(x_edge))
    mc_th = np.asarray(_simd_select_tanh(x_edge))
  np.testing.assert_allclose(mc_e, c_e, rtol=1e-5, atol=1e-6, equal_nan=True)
  np.testing.assert_allclose(mc_lg, c_lg, rtol=1e-5, atol=1e-6, equal_nan=True)
  np.testing.assert_allclose(mc_th, c_th, rtol=1e-5, atol=1e-6, equal_nan=True)

  # 2. 3-D ragged softmax across backends (including CUDA simulator on POSIX)
  lens = np.array([0, 2, 4, 1, 3], dtype=np.int64)
  offsets = np.r_[0, np.cumsum(lens)]
  x3 = rng.normal(0.0, 3.0, size=(2, int(offsets[-1]), 24)).astype(np.float32)
  with par.options(backend="c", fusion=False):
    c_sm = np.asarray(_batched_3d_ragged_softmax(x3, offsets)[0])
  with par.options(backend="multicore", num_threads=2):
    mc_sm = np.asarray(_batched_3d_ragged_softmax(x3, offsets)[0])
  np.testing.assert_allclose(mc_sm, c_sm, rtol=1e-5, atol=1e-6)

  if sys.platform != "win32":
    monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
    with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
      gpu_sm = np.asarray(_batched_3d_ragged_softmax(x3, offsets)[0])
    np.testing.assert_allclose(gpu_sm, c_sm, rtol=1e-5, atol=1e-6)
