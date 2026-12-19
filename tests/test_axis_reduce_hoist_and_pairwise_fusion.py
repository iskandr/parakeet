"""Regression tests for:

1. Per-axis invariant ``IndexReduce`` hoisting when multiple reductions inside a single
   ``IndexMap`` depend on distinct strict subsets of the map's axes (e.g.
   ``row_sum[:, None] + col_sum[None, :]``, double-centering, Tanimoto/Dice/Cosine).
2. Accurate ``IndexTile`` work estimation in ``lowering.work`` and bounded CPU cache
   column-tile widths so low-K contractions and pairwise kernels parallelize cleanly.
3. Single-consumer pairwise ``IndexMap`` -> associative ``par.fold`` fusion inside
   ``tile_pairwise_folds``, eliminating ``O(N * M)`` intermediate allocations even
   when the score buffer is read multiple times at the same ``(i, j)`` coordinate.
4. Native hardware ``popcount`` lowering in ``par.tanimoto_topk``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import NamedTuple

import numpy as np
import pytest

import parakeet as par
from parakeet.syntax import ir


def test_parallel_map_keeps_multiaxis_reduction_cost():
  from benchmarks.index_networks import bottleneck

  rng = np.random.default_rng(862)
  skip = ("index network planning", "contraction reassociation", "shared-factor tiling")
  with par.options(backend="multicore", num_threads=2, verify=True, skip_transforms=skip):
    for m, n, k in ((512, 256, 384), (33, 7, 9)):
      a, b, t = [rng.integers(-100, 100, shape, dtype=np.int32) for shape in ((m, n), (n, k), k)]
      expected = np.minimum.reduce(np.maximum(a, np.minimum.reduce(np.maximum(b, t), axis=1)), axis=1)
      np.testing.assert_array_equal(bottleneck(a, b, t), expected)
      fn = bottleneck.specialize(a, b, t).function
      loop = next(s for s in fn.body if isinstance(s, ir.ParLoop))
      defs = {s.var.uid: s.value for s in fn.body if isinstance(s, ir.Assign)}
      work = defs[loop.work.uid] if isinstance(loop.work, ir.Var) else loop.work
      # A fixed estimate of 8 × 8 serializes the large input at the default grain.
      dependencies = {v.uid for v in ir.walk_expr(work) if isinstance(v, ir.Var)}
      assert {fn.params[0].shape[1].uid, fn.params[1].shape[1].uid} <= dependencies


def test_nested_partition_work_uses_outer_sizes_for_uneven_and_empty_rows():
  from benchmarks.bio_inputs import gotoh_rows
  from examples.bio_algorithms import gotoh_score_naive

  rng = np.random.default_rng(613)
  with par.options(backend="multicore", num_threads=2, verify=True):
    for lengths in [(), (0,) * 4, (4,) * 4, (0, 8, 5, 128, 129, 200), (1,) * 32 + (4096,), (128,) * 200]:
      rows = [rng.integers(0, 4, n, dtype=np.uint8) for n in lengths]
      a = par.RaggedArray.from_sequences(rows, dtype=np.uint8)
      b = par.RaggedArray.from_sequences(rows[::-1], dtype=np.uint8)
      expected = [gotoh_score_naive(x, y, 2, -1, -4, -1) for x, y in zip(rows, rows[::-1])]
      np.testing.assert_array_equal(gotoh_rows(a, b), expected)
      if not lengths:
        continue
      fn = gotoh_rows.specialize(a, b).function
      loop = next(s for s in fn.body if isinstance(s, ir.ParLoop))
      defs = {s.var.uid: s.value for s in fn.body if isinstance(s, ir.Assign)}
      work = defs[loop.work.uid] if isinstance(loop.work, ir.Var) else loop.work
      # Only the two flat sizes and row count should be needed before dispatch.
      assert not any(isinstance(v, ir.Load) for v in ir.walk_expr(work))
      dependencies = {v.uid for v in ir.walk_expr(work) if isinstance(v, ir.Var)}
      assert {fn.params[0].shape[0].uid, fn.params[2].shape[0].uid, loop.total.uid} == dependencies


def test_partition_work_requires_adjacent_offsets_and_an_outer_bound():
  from parakeet.ndtypes import BufType
  from parakeet.syntax.ops import ONE, ZERO, I, iadd, imul, imin, isub
  from parakeet.transforms.lowering import _partition_span

  axis, limit = ir.Var("row", I), ir.Var("size", I)
  offsets = ir.Var("offsets", BufType(I))
  other = ir.Var("other", BufType(I))

  def estimate(left, right, buf=offsets, inner=None, count=ONE):
    start = imin(ir.Load(offsets, left), limit)
    stop = imin(ir.Load(buf, right), limit)
    loop = ir.ForRange(ir.Var("j", I), ZERO, isub(stop, start), ONE, [], ir.Scope("loop"))
    return _partition_span(loop, {}, inner or {axis.uid}, axis, count)

  end = iadd(axis, ONE)
  assert estimate(axis, end, count=ZERO) is limit
  assert estimate(axis, iadd(end, ONE)) is None
  assert estimate(axis, end, other) is None
  assert estimate(axis, end, inner={limit.uid, axis.uid}) is None
  stride = imul(axis, 2)
  assert estimate(stride, iadd(stride, ONE)) is None


class _BestHit(NamedTuple):
  score: np.float32
  index: np.int64


def _better_hit(a: _BestHit, b: _BestHit) -> _BestHit:
  right_wins = (np.isnan(b.score) | (b.score > a.score)) & ~np.isnan(a.score)
  return _BestHit(
    np.where(right_wins, b.score, a.score),
    np.where(right_wins, b.index, a.index),
  )


@par.jit
def _two_axis_sum_broadcast(a, b):
  ra = np.sum(a, axis=1)
  rb = np.sum(b, axis=1)
  return ra[:, None] + rb[None, :]


@par.jit
def _double_center_matrix(x):
  row_m = np.mean(x, axis=1)
  col_m = np.mean(x, axis=0)
  grand_m = np.mean(x)
  return x - row_m[:, None] - col_m[None, :] + grand_m


@par.jit
def _two_axis_max_min_broadcast(a, b):
  ma = np.max(a, axis=1)
  mb = np.min(b, axis=1)
  return ma[:, None] + mb[None, :]


@par.jit
def _custom_axis_reduce_broadcast(a, b):
  # Arbitrary user-defined associative combiner (logaddexp-style).
  def lse_combine(acc, x):
    hi = np.maximum(acc, x)
    lo = np.minimum(acc, x)
    return hi + np.log1p(np.exp(lo - hi))

  ra = par.reduce(lse_combine, a, axis=1, init=np.float32(-1e30))
  rb = par.reduce(lse_combine, b, axis=1, init=np.float32(-1e30))
  return ra[:, None] - rb[None, :]


@par.jit
def _low_k_pairwise_sqdist(q, r):
  return par.allpairs(lambda qi, rj: np.sum((qi - rj) * (qi - rj)), q, r)


@par.jit
def _tanimoto_nearest_hit_multi_read(queries, library):
  pop_q = np.sum(par.popcount(queries), axis=1)
  pop_l = np.sum(par.popcount(library), axis=1)
  inter = par.allpairs(lambda q_row, l_row: np.sum(par.popcount(q_row & l_row)), queries, library)
  denom = pop_q[:, None] + pop_l[None, :] - inter
  sim = np.where(denom > 0, inter.astype(np.float32) / np.maximum(denom, 1).astype(np.float32), np.float32(0.0))
  return par.fold(_BestHit, _better_hit, sim, axis=1, indexed=True, emit=lambda hit: hit.index)


@par.jit
def _cosine_nearest_hit_allpairs(q, r):
  nq = np.sqrt(np.sum(q * q, axis=1))
  nr = np.sqrt(np.sum(r * r, axis=1))
  dots = par.allpairs(lambda qi, rj: np.sum(qi * rj), q, r)
  denom = np.maximum(nq[:, None] * nr[None, :], np.float32(1e-12))
  sim = dots / denom
  return par.fold(_BestHit, _better_hit, sim, axis=1, indexed=True, emit=lambda hit: hit.index)


@par.jit
def _non_assoc_pairwise_fold(q, r):
  dots = par.allpairs(lambda qi, rj: np.sum(qi * rj), q, r)
  return par.reduce(lambda acc, x: np.float32(0.5) * acc - x, dots, axis=1, init=np.float32(0.0))


@par.jit
def _escaped_pairwise_and_fold(q, r):
  dots = par.allpairs(lambda qi, rj: np.sum(qi * rj), q, r)
  best = par.fold(_BestHit, _better_hit, dots, axis=1, indexed=True, emit=lambda hit: hit.index)
  return dots, best


@par.jit
def _tanimoto_topk_hw_popcount(q, r):
  return par.tanimoto_topk(q, r, 3)


def _max_loop_depth(stmts: list) -> int:
  best = 0
  for s in stmts:
    sub = max((_max_loop_depth(b) for b in ir.sub_blocks(s)), default=0)
    if isinstance(s, (ir.ForRange, ir.While)):
      sub += 1
    best = max(best, sub)
  return best


def _has_nm_alloc(fn_ir: ir.Function) -> bool:
  """True if ``fn_ir`` allocates a dynamic ``N * M`` matrix (``mul(dim_a, dim_b)``)."""
  for s in ir.walk_stmts(fn_ir.body):
    if isinstance(s, ir.Alloc) and isinstance(s.count, ir.Prim) and s.count.op == "mul":
      if all(isinstance(arg, ir.Var) for arg in s.count.args):
        return True
  return False


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_multi_reduce_axis_invariant_hoisting_parity_and_complexity(backend):
  rng = np.random.default_rng(11)
  a = rng.standard_normal((19, 17)).astype(np.float32)
  b = rng.standard_normal((23, 17)).astype(np.float32)
  got = _two_axis_sum_broadcast(a, b, _backend=backend)
  ref = a.sum(axis=1)[:, None] + b.sum(axis=1)[None, :]
  np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

  # Lowered IR must have hoisted both reductions out of the 2D broadcast loop (max loop depth == 2, not 3).
  tr = _two_axis_sum_broadcast.trace_passes(a, b, _backend=backend)
  assert _max_loop_depth(tr.body) <= 2

  # Double-centering combines row mean (1D), col mean (1D), and grand mean (0D).
  # Both 1D axis reductions hoist into inv_red_ buffers (and sibling-fuse into a dual-axis pass).
  x = rng.standard_normal((13, 15)).astype(np.float32)
  got_dc = _double_center_matrix(x, _backend=backend)
  ref_dc = x - x.mean(axis=1, keepdims=True) - x.mean(axis=0, keepdims=True) + x.mean()
  np.testing.assert_allclose(got_dc, ref_dc, rtol=1e-5, atol=1e-5)
  dc_ir = _double_center_matrix.specialize(x, _backend=backend).ir
  assert "inv_red_" in dc_ir

  # Arbitrary user-defined associative combiner hoists identically.
  got_custom = _custom_axis_reduce_broadcast(a, b, _backend=backend)
  ref_a = np.log(np.sum(np.exp(a - a.max(axis=1, keepdims=True)), axis=1)) + a.max(axis=1)
  ref_b = np.log(np.sum(np.exp(b - b.max(axis=1, keepdims=True)), axis=1)) + b.max(axis=1)
  np.testing.assert_allclose(got_custom, ref_a[:, None] - ref_b[None, :], rtol=1e-5, atol=1e-5)
  assert _max_loop_depth(_custom_axis_reduce_broadcast.trace_passes(a, b, _backend=backend).body) <= 2


def test_multi_reduce_axis_hoisting_empty_and_raising_semantics():
  # Non-raising empty dims work cleanly without crashing.
  a0 = np.empty((0, 7), dtype=np.float32)
  b5 = np.ones((5, 7), dtype=np.float32)
  assert _two_axis_sum_broadcast(a0, b5, _backend="c").shape == (0, 5)
  assert _two_axis_sum_broadcast(b5, a0, _backend="c").shape == (5, 0)

  # Raising reductions (max/min over K=0) must match NumPy error semantics:
  # non-empty reduction axis with empty outer axis succeeds; empty reduction axis raises ValueError.
  a_empty_n = np.empty((0, 4), dtype=np.float32)
  b_nonempty_k = np.ones((5, 4), dtype=np.float32)
  assert _two_axis_max_min_broadcast(a_empty_n, b_nonempty_k, _backend="c").shape == (0, 5)
  assert _two_axis_max_min_broadcast(b_nonempty_k, a_empty_n, _backend="c").shape == (5, 0)

  a_bad = np.empty((3, 0), dtype=np.float32)
  with pytest.raises(ValueError):
    _two_axis_max_min_broadcast(a_bad, b_nonempty_k, _backend="c")
  with pytest.raises(ValueError):
    _two_axis_max_min_broadcast(np.empty((0, 0), dtype=np.float32), b_nonempty_k, _backend="c")


def test_tiled_work_estimate_and_col_tile_cap():
  rng = np.random.default_rng(19)
  q = rng.standard_normal((65, 3)).astype(np.float32)
  r = rng.standard_normal((520, 3)).astype(np.float32)
  ref = np.sum((q[:, None, :] - r[None, :, :]) ** 2, axis=-1)
  for bk in ("c", "multicore"):
    got = _low_k_pairwise_sqdist(q, r, _backend=bk)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

  # Check multicore lowered IR: col_tile is capped <= 256 and ParLoop.work reflects tile extents (not 8*8*K=192).
  tr = _low_k_pairwise_sqdist.trace_passes(q, r, _backend="multicore")
  par_loops = [s for s in ir.walk_stmts(tr.body) if isinstance(s, ir.ParLoop) and s.work is not None]
  assert par_loops, "expected a tiled ParLoop with work estimate"
  spec_ir = _low_k_pairwise_sqdist.specialize(q, r, _backend="multicore").ir
  assert "min(" in spec_ir and "256" in spec_ir
  # The tile work expression must use actual tile extents, not the 8 * 8 * K fallback.
  assert "8 * max((8 *" not in spec_ir


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_pairwise_producer_fold_fusion_zero_nm_alloc(backend):
  rng = np.random.default_rng(23)
  q_fp = rng.integers(0, 2**63, size=(37, 16), dtype=np.uint64)
  l_fp = rng.integers(0, 2**63, size=(163, 16), dtype=np.uint64)
  q_fp[0] = 0
  l_fp[5] = l_fp[131] = q_fp[1]  # exact tie across tile boundary

  lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)

  def pop64(arr):
    return lut[arr.view(np.uint8)].reshape(*arr.shape, 8).sum(axis=-1)

  pq = pop64(q_fp).sum(axis=1)[:, None]
  pl = pop64(l_fp).sum(axis=1)[None, :]
  inter = pop64(q_fp[:, None, :] & l_fp[None, :, :]).sum(axis=-1)
  denom = pq + pl - inter
  sim = np.where(denom > 0, inter.astype(np.float32) / np.maximum(denom, 1).astype(np.float32), np.float32(0.0))
  ref_idx = np.argmax(sim, axis=1)

  got_idx = _tanimoto_nearest_hit_multi_read(q_fp, l_fp, _backend=backend)
  np.testing.assert_array_equal(got_idx, ref_idx)
  tr_tan = _tanimoto_nearest_hit_multi_read.trace_passes(q_fp, l_fp, _backend=backend)
  assert not _has_nm_alloc(tr_tan), "expected zero O(N*M) allocation for fused pairwise Tanimoto fold"

  # Cosine nearest hit (dense dot product + multi-axis norm hoisting + BestHit fold).
  qf = rng.standard_normal((29, 12)).astype(np.float32)
  rf = rng.standard_normal((145, 12)).astype(np.float32)
  dots = qf @ rf.T
  cos_ref = np.argmax(
    dots / np.maximum(np.linalg.norm(qf, axis=1)[:, None] * np.linalg.norm(rf, axis=1)[None, :], 1e-12), axis=1
  )
  got_cos = _cosine_nearest_hit_allpairs(qf, rf, _backend=backend)
  np.testing.assert_array_equal(got_cos, cos_ref)
  tr_cos = _cosine_nearest_hit_allpairs.trace_passes(qf, rf, _backend=backend)
  assert not _has_nm_alloc(tr_cos), "expected zero O(N*M) allocation for fused cosine pairwise fold"


def test_pairwise_producer_fold_guards_and_empty_errors():
  rng = np.random.default_rng(31)
  qf = rng.standard_normal((11, 6)).astype(np.float32)
  rf = rng.standard_normal((25, 6)).astype(np.float32)

  # Non-associative fold must NOT reorder or drop sequential semantics.
  dots = qf @ rf.T
  ref_na = np.zeros(11, dtype=np.float32)
  for j in range(25):
    ref_na = np.float32(0.5) * ref_na - dots[:, j]
  for bk in ("c", "multicore"):
    got_na = _non_assoc_pairwise_fold(qf, rf, _backend=bk)
    np.testing.assert_allclose(got_na, ref_na, rtol=1e-5, atol=1e-5)

  # Escaped pairwise matrix must remain intact alongside the fold output.
  got_mat, got_best = _escaped_pairwise_and_fold(qf, rf, _backend="multicore")
  np.testing.assert_allclose(got_mat, dots, rtol=1e-5, atol=1e-5)
  np.testing.assert_array_equal(got_best, np.argmax(dots, axis=1))

  # Empty / mismatched-width semantics preserved on Tanimoto pairwise fold.
  q0 = np.empty((0, 8), dtype=np.uint64)
  l5 = np.ones((5, 8), dtype=np.uint64)
  l0 = np.empty((0, 8), dtype=np.uint64)
  l_bad = np.ones((5, 4), dtype=np.uint64)
  assert _tanimoto_nearest_hit_multi_read(q0, l5, _backend="c").shape == (0,)
  with pytest.raises(ValueError):
    _tanimoto_nearest_hit_multi_read(l5, l0, _backend="c")
  with pytest.raises(ValueError):
    _tanimoto_nearest_hit_multi_read(l5, l_bad, _backend="c")


def test_tanimoto_topk_uses_native_popcount():
  rng = np.random.default_rng(41)
  q_fp = rng.integers(0, 2**63, size=(12, 8), dtype=np.uint64)
  r_fp = rng.integers(0, 2**63, size=(19, 8), dtype=np.uint64)
  q_fp[0] = 0
  r_fp[3] = q_fp[1]

  vals, idxs = _tanimoto_topk_hw_popcount(q_fp, r_fp, _backend="multicore")
  assert vals.shape == (12, 3) and idxs.shape == (12, 3)
  assert idxs[1, 0] == 3 and np.isclose(vals[1, 0], 1.0)
  assert np.all(vals[0] == 0.0)

  spec = _tanimoto_topk_hw_popcount.specialize(q_fp, r_fp, _backend="c")
  assert "parakeet_popcount_uint64" in spec.source
  assert "6148914691236517205" not in spec.source


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test runs on POSIX")
def test_cuda_simulated_pairwise_producer_fold_fusion():
  code = """
import numpy as np
from parakeet.syntax import ir
from tests.test_axis_reduce_hoist_and_pairwise_fusion import _tanimoto_nearest_hit_multi_read, _has_nm_alloc
rng = np.random.default_rng(7)
q = rng.integers(0, 2**63, size=(20, 8), dtype=np.uint64)
r = rng.integers(0, 2**63, size=(140, 8), dtype=np.uint64)
q[0] = 0
r[7] = r[133] = q[1]
ref = _tanimoto_nearest_hit_multi_read(q, r, _backend="c")
got = np.asarray(_tanimoto_nearest_hit_multi_read(q, r, _backend="cuda"))
np.testing.assert_array_equal(got, ref)
tr = _tanimoto_nearest_hit_multi_read.trace_passes(q, r, _backend="cuda")
assert not _has_nm_alloc(tr), "expected zero O(N*M) allocation on CUDA"
"""
  env = {**os.environ, "PARAKEET_CUDA_SIMULATE": "1", "PARAKEET_VERIFY": "1"}
  subprocess.run([sys.executable, "-c", code], env=env, check=True)
