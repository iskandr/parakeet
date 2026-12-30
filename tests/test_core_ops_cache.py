"""Tests for unified 2-namespace disk cache (`core/` vs `user/`), Tier-1 `@core_op` caching,
O(1) caller IR, fuse-vs-outline policy gating, `clear_cache(include_core=...)`, and `prewarm_core()`."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import cuda as cuda_backend
from parakeet.backends import toolchain
from parakeet.core_ops import (
  clear_core_op_memory_cache,
  core_group_index,
  core_mat_all_finite,
  core_online_lse,
  core_op,
  core_radix_argsort,
  core_segmented_sum,
  get_core_op_cache,
  get_core_op_registry,
  get_core_op_stats,
  reset_core_op_stats,
)


@par.jit
def _argsort_caller_a(x):
  order = core_radix_argsort(x)
  return x[order]


@par.jit
def _argsort_caller_b(y):
  order = core_radix_argsort(y)
  return order + np.int64(1)


@par.jit
def _group_caller_a(keys):
  return core_group_index(keys)


@par.jit
def _group_caller_b(keys):
  u, inv, cnt = core_group_index(keys)
  return u, inv, cnt * np.int64(2)


@par.jit
def _finite_caller_a(mat):
  return core_mat_all_finite(mat)


@par.jit
def _finite_caller_b(mat):
  ok = core_mat_all_finite(mat)
  return not ok


@par.jit
def _inline_lse_caller(x):
  return core_online_lse(x * np.float32(2.0) + np.float32(0.5))


@par.jit
def _adaptive_seg_plain_a(values, offsets):
  return core_segmented_sum(values, offsets)


@par.jit
def _adaptive_seg_plain_b(values, offsets):
  res = core_segmented_sum(values, offsets)
  return res


@par.jit
def _adaptive_seg_fused_producer(values, offsets):
  return core_segmented_sum(values * np.float32(3.0) - np.float32(1.0), offsets)


@par.jit
def _adaptive_seg_fused_consumer(values, offsets):
  return np.exp(core_segmented_sum(values, offsets)) + np.float32(1.0)


@par.jit
def _adaptive_seg_named_consumer(values, offsets):
  s = core_segmented_sum(values, offsets)
  return np.sum(s * s)


@core_op(policy="adaptive", op_id="test_ceiling_zero_seg", max_inline_ops=0)
def _seg_sum_zero_ceiling(values, offsets):
  return par.segmented_reduce(par.add, par.RaggedArray(values, offsets), init=0)


@par.jit
def _adaptive_ceiling_exceeded_caller(values, offsets):
  return _seg_sum_zero_ceiling(values * np.float32(2.0), offsets) + np.float32(1.0)


def _custom_max_combiner(a, b):
  return np.maximum(a, b)


@par.jit
def _general_payload_seg_caller(values, offsets):
  return core_segmented_sum(values, offsets, op=_custom_max_combiner, init=np.float32(-1e9))


def test_outlined_core_ops_compile_once_across_callers_shapes_and_layouts(tmp_path, monkeypatch):
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  clear_core_op_memory_cache()
  reset_core_op_stats()

  with par.options(backend="multicore", num_threads=2):
    # 1. core_radix_argsort across two distinct callers, different shapes, contiguous & strided
    x1 = np.array([3.0, -1.0, 2.0, -1.0, 0.5], dtype=np.float32)
    x2 = np.array([9.0, 1.0, 5.0, 1.0, 4.0, 2.0, -3.0, 8.0, 0.0], dtype=np.float32)[::-2]

    out_a = _argsort_caller_a(x1)
    stats_after_a = get_core_op_stats()
    assert stats_after_a["core_op_compile_count"] == 1
    assert stats_after_a["core_op_cache_misses"] == 1

    out_b = _argsort_caller_b(x2)
    stats_after_b = get_core_op_stats()
    assert stats_after_b["core_op_compile_count"] == 1
    assert stats_after_b["core_op_cache_hits"] >= 1

    np.testing.assert_allclose(out_a, np.sort(x1))
    np.testing.assert_array_equal(out_b, np.argsort(x2, kind="stable") + 1)

    # Caller IR must stay O(1) and invoke the outlined core op rather than inlining @argsort
    ir_a = _argsort_caller_a.specialize(x1).ir
    ir_b = _argsort_caller_b.specialize(x2).ir
    assert "@core_op_invoke" in ir_a and "@argsort" not in ir_a
    assert "@core_op_invoke" in ir_b and "@argsort" not in ir_b
    assert len(ir_a.splitlines()) < 60
    assert len(ir_b.splitlines()) < 60

    # 2. core_group_index across two distinct callers & shapes
    reset_core_op_stats()
    k1 = np.array([5, 1, 5, 2, 1, 5], dtype=np.int64)
    k2 = np.array([10, -2, 10, 0, -2, 7, 7, 3, -2, 10], dtype=np.int64)[::2]

    u1, inv1, cnt1 = _group_caller_a(k1)
    assert get_core_op_stats()["core_op_compile_count"] == 1
    u2, inv2, cnt2_x2 = _group_caller_b(k2)
    stats_g = get_core_op_stats()
    assert stats_g["core_op_compile_count"] == 1
    assert stats_g["core_op_cache_hits"] >= 1

    ru1, rinv1, rcnt1 = np.unique(k1, return_inverse=True, return_counts=True)
    np.testing.assert_array_equal(u1, ru1)
    np.testing.assert_array_equal(inv1, rinv1)
    np.testing.assert_array_equal(cnt1, rcnt1)
    ru2, rinv2, rcnt2 = np.unique(k2, return_inverse=True, return_counts=True)
    np.testing.assert_array_equal(u2, ru2)
    np.testing.assert_array_equal(inv2, rinv2)
    np.testing.assert_array_equal(cnt2_x2, rcnt2 * 2)

    ir_ga = _group_caller_a.specialize(k1).ir
    assert "@core_op_invoke" in ir_ga and "@argsort" not in ir_ga
    assert len(ir_ga.splitlines()) < 60

    # 3. core_mat_all_finite across two distinct callers & shapes
    reset_core_op_stats()
    m1 = np.arange(12, dtype=np.float64).reshape(3, 4)
    m2 = np.arange(35, dtype=np.float64).reshape(5, 7)[::2, ::2].copy()
    m2[1, 1] = np.inf

    assert bool(_finite_caller_a(m1)) is True
    assert get_core_op_stats()["core_op_compile_count"] == 1
    assert bool(_finite_caller_b(m2)) is True
    stats_f = get_core_op_stats()
    assert stats_f["core_op_compile_count"] == 1
    assert stats_f["core_op_cache_hits"] >= 1

    ir_fa = _finite_caller_a.specialize(m1).ir
    assert "@core_op_invoke" in ir_fa
    assert len(ir_fa.splitlines()) < 45

  # Verify 2-namespace layout on disk
  core_ops_dir = tmp_path / "core" / "core_ops"
  user_dir = tmp_path / "user"
  tc = toolchain.get_toolchain()
  assert len(list(core_ops_dir.glob(f"core_op_radix_argsort_*{tc.ext}"))) == 1
  assert len(list(core_ops_dir.glob(f"core_op_group_index_*{tc.ext}"))) == 1
  assert len(list(core_ops_dir.glob(f"core_op_mat_all_finite_*{tc.ext}"))) == 1
  assert len(list(core_ops_dir.glob("core_op_*.meta.json"))) >= 3
  assert len(list(user_dir.glob(f"parakeet_mod_*{tc.ext}"))) >= 6


def test_core_op_disk_cache_hit_after_memory_clear(tmp_path, monkeypatch):
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  clear_core_op_memory_cache()
  reset_core_op_stats()

  x = np.array([4.0, 2.0, 5.0, 1.0], dtype=np.float64)
  with par.options(backend="multicore", num_threads=2):

    @par.jit
    def first_caller(a):
      return core_radix_argsort(a)

    np.testing.assert_array_equal(first_caller(x), np.argsort(x, kind="stable"))
    assert get_core_op_stats()["core_op_compile_count"] == 1

    # Simulate a fresh process: drop in-memory core_op handles, keep core/core_ops/ on disk.
    clear_core_op_memory_cache()
    reset_core_op_stats()

    @par.jit
    def second_process_caller(b):
      return core_radix_argsort(b)

    y = np.array([10.0, -5.0, 3.0, 3.0, 1.0, 0.0], dtype=np.float64)
    np.testing.assert_array_equal(second_process_caller(y), np.argsort(y, kind="stable"))
    stats = get_core_op_stats()
    assert stats["core_op_compile_count"] == 0
    assert stats["core_op_cache_hits"] >= 1
    assert stats["core_op_cache_misses"] == 0


def test_core_op_error_after_disk_reload(tmp_path, monkeypatch):
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))

  @core_op
  def read_at(x, index):
    return x[index]

  with par.options(backend="multicore", num_threads=2):
    clear_core_op_memory_cache()
    with pytest.raises(IndexError, match="index 3 is out of bounds for axis 0 with size 3") as first:
      read_at(np.ones(3), 3)

    clear_core_op_memory_cache()
    reset_core_op_stats()
    with pytest.raises(IndexError, match="index 5 is out of bounds for axis 0 with size 2") as cached:
      read_at(np.ones(2), 5)

    assert get_core_op_stats()["core_op_compile_count"] == 0
    assert get_core_op_stats()["core_op_cache_hits"] == 1
    assert cached.value.__notes__ == first.value.__notes__
    assert read_at(np.arange(6, dtype=np.float64), 5) == 5.0


def test_inline_and_adaptive_policy_gating(tmp_path, monkeypatch):
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  clear_core_op_memory_cache()
  reset_core_op_stats()

  with par.options(backend="multicore", num_threads=2):
    # 1. policy="inline" (core_online_lse): fuses directly into caller IR/AlgebraicGraph
    z = np.array([[1.0, 2.0, 3.0], [-4.0, 0.0, 4.0]], dtype=np.float32)
    got_lse = _inline_lse_caller(z)
    zz = z * np.float32(2.0) + np.float32(0.5)
    ref_lse = np.max(zz, axis=-1) + np.log(np.sum(np.exp(zz - np.max(zz, axis=-1, keepdims=True)), axis=-1))
    np.testing.assert_allclose(got_lse, ref_lse, rtol=1e-5, atol=1e-6)

    sp_lse = _inline_lse_caller.specialize(z)
    assert "@core_op_invoke" not in sp_lse.ir
    lse_stats = get_core_op_stats()
    assert lse_stats["core_op_compile_count"] == 0
    assert lse_stats["core_op_inline_count"] >= 1
    assert sp_lse.algebra.graph is not None

    # 2. policy="adaptive" (core_segmented_sum):
    #    - plain callers (no fusible producer/consumer) outline & share 1 cached binary
    reset_core_op_stats()
    v1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    off1 = np.array([0, 2, 2, 5], dtype=np.int64)
    v2 = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    off2 = np.array([0, 1, 4], dtype=np.int64)

    np.testing.assert_allclose(_adaptive_seg_plain_a(v1, off1), np.array([3.0, 0.0, 12.0], dtype=np.float32))
    assert get_core_op_stats()["core_op_compile_count"] == 1
    np.testing.assert_allclose(_adaptive_seg_plain_b(v2, off2), np.array([10.0, 90.0], dtype=np.float32))
    stats_plain = get_core_op_stats()
    assert stats_plain["core_op_compile_count"] == 1
    assert stats_plain["core_op_cache_hits"] >= 1
    assert "@core_op_invoke" in _adaptive_seg_plain_a.specialize(v1, off1).ir
    assert "@core_op_invoke" in _adaptive_seg_plain_b.specialize(v2, off2).ir

    #    - callers with fusible producer OR consumer inline directly (0 new core_op compiles)
    reset_core_op_stats()
    got_prod = _adaptive_seg_fused_producer(v1, off1)
    ref_prod = np.array(
      [(1.0 * 3 - 1) + (2.0 * 3 - 1), 0.0, (3.0 * 3 - 1) + (4.0 * 3 - 1) + (5.0 * 3 - 1)], dtype=np.float32
    )
    np.testing.assert_allclose(got_prod, ref_prod, rtol=1e-5)
    assert "@core_op_invoke" not in _adaptive_seg_fused_producer.specialize(v1, off1).ir

    got_cons = _adaptive_seg_fused_consumer(v1, off1)
    np.testing.assert_allclose(got_cons, np.exp(np.array([3.0, 0.0, 12.0], dtype=np.float32)) + 1.0, rtol=1e-5)
    assert "@core_op_invoke" not in _adaptive_seg_fused_consumer.specialize(v1, off1).ir

    got_named = _adaptive_seg_named_consumer(v1, off1)
    np.testing.assert_allclose(got_named, np.float32(3.0**2 + 0.0**2 + 12.0**2), rtol=1e-5)
    assert "@core_op_invoke" not in _adaptive_seg_named_consumer.specialize(v1, off1).ir

    fused_stats = get_core_op_stats()
    assert fused_stats["core_op_compile_count"] == 0
    assert fused_stats["core_op_inline_count"] >= 3

    #    - adaptive op whose coarse-op body exceeds max_inline_ops outlines even with producer & consumer
    reset_core_op_stats()
    got_ceil = _adaptive_ceiling_exceeded_caller(v1, off1)
    np.testing.assert_allclose(got_ceil, np.array([7.0, 1.0, 25.0], dtype=np.float32), rtol=1e-5)
    assert "@core_op_invoke" in _adaptive_ceiling_exceeded_caller.specialize(v1, off1).ir
    assert get_core_op_stats()["core_op_compile_count"] == 1

    #    - general user-defined combiner payload (Rule #1: no hardcoded operator allowlist)
    got_max = _general_payload_seg_caller(v1, off1)
    np.testing.assert_allclose(got_max, np.array([2.0, -1e9, 5.0], dtype=np.float32), rtol=1e-5)


def test_clear_cache_preserves_core_and_include_core_rebuilds_cleanly(tmp_path, monkeypatch):
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  clear_core_op_memory_cache()
  reset_core_op_stats()

  x = np.array([5.0, 1.0, 3.0, 2.0], dtype=np.float32)
  with par.options(backend="multicore", num_threads=2):

    @par.jit
    def caller_before_clear(a):
      return core_radix_argsort(a)

    np.testing.assert_array_equal(caller_before_clear(x), np.argsort(x, kind="stable"))
    assert get_core_op_stats()["core_op_compile_count"] == 1

    core_dir = tmp_path / "core"
    core_ops_dir = core_dir / "core_ops"
    user_dir = tmp_path / "user"

    # Also test CUDA binary cache namespace separation
    user_cu = cuda_backend._CudaBinaryCache("sm_80", "nvrtc_12_4")
    core_cu = cuda_backend._CudaBinaryCache("sm_80", "nvrtc_12_4", cache_root=toolchain.core_cache_dir)
    user_cu.put("sm_80_user_kernel", b"USER_CUBIN")
    core_cu.put("sm_80_core_radix", b"CORE_CUBIN")
    assert (user_dir / "cuda_cubin" / "sm_80_user_kernel.cubin").is_file()
    assert (core_dir / "cuda_cubin" / "sm_80_core_radix.cubin").is_file()

    core_op_files_before = sorted(p.name for p in core_ops_dir.iterdir() if p.is_file())
    assert core_op_files_before

    # Default par.clear_cache() clears user/ while preserving core/
    removed_user = par.clear_cache()
    assert removed_user >= 1
    assert not (user_dir / "cuda_cubin" / "sm_80_user_kernel.cubin").exists()
    assert (core_dir / "cuda_cubin" / "sm_80_core_radix.cubin").is_file()
    assert sorted(p.name for p in core_ops_dir.iterdir() if p.is_file()) == core_op_files_before

    # Even after dropping memory cache, preserved core/core_ops/ satisfies a new caller with 0 compiles
    clear_core_op_memory_cache()
    reset_core_op_stats()

    @par.jit
    def caller_after_user_clear(a):
      return core_radix_argsort(a)

    np.testing.assert_array_equal(caller_after_user_clear(x), np.argsort(x, kind="stable"))
    assert get_core_op_stats()["core_op_compile_count"] == 0
    assert get_core_op_stats()["core_op_cache_hits"] >= 1

    # par.clear_cache(include_core=True) clears core/ too and rebuilds cleanly on next call
    removed_all = par.clear_cache(include_core=True)
    assert removed_all >= 2
    assert not (core_dir / "cuda_cubin" / "sm_80_core_radix.cubin").exists()
    if sys.platform != "win32":
      assert list(core_ops_dir.iterdir()) == []

    reset_core_op_stats()

    @par.jit
    def caller_after_core_clear(a):
      return core_radix_argsort(a)

    np.testing.assert_array_equal(caller_after_core_clear(x), np.argsort(x, kind="stable"))
    assert get_core_op_stats()["core_op_compile_count"] == 1
    assert list(core_ops_dir.glob("core_op_radix_argsort_*"))


def test_prewarm_core_populates_core_namespace_and_warms_callers(tmp_path, monkeypatch):
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  clear_core_op_memory_cache()
  reset_core_op_stats()

  summary = par.prewarm_core(targets=("cpu",), dtypes=(np.float32, np.int64))
  assert summary["targets"] == ["cpu"]
  assert summary["artifacts"] > 0

  core_dir = tmp_path / "core"
  core_ops_dir = core_dir / "core_ops"
  tc = toolchain.get_toolchain()
  if sys.platform != "win32" and tc.kind in ("gcc", "clang"):
    assert list(core_dir.glob("parakeet_pool_*.o"))
    assert list(core_dir.glob("parakeet_gemm_*.o"))
    assert list(core_dir.glob("parakeet_linalg_*.o"))
    assert list(core_dir.glob("parakeet_prelude_*"))
  assert list(core_ops_dir.glob(f"core_op_radix_argsort_f32_*{tc.ext}"))
  assert list(core_ops_dir.glob(f"core_op_mat_all_finite_f32_*{tc.ext}"))
  assert list(core_ops_dir.glob(f"core_op_group_index_i64_*{tc.ext}"))
  assert list(core_ops_dir.glob(f"core_op_segmented_sum_f32_*{tc.ext}"))

  # Even in a fresh in-memory cache (simulating a new process), callers hit prewarmed core/ binaries!
  clear_core_op_memory_cache()
  reset_core_op_stats()
  with par.options(backend="multicore", num_threads=2):

    @par.jit
    def warm_caller(x, keys, mat, off):
      order = core_radix_argsort(x)
      u, inv, cnt = core_group_index(keys)
      ok = core_mat_all_finite(mat)
      segs = core_segmented_sum(x, off)
      return order, u, inv, cnt, ok, segs

    x = np.array([3.0, 1.0, 2.0, 1.0], dtype=np.float32)
    keys = np.array([9, 4, 9, 2], dtype=np.int64)
    mat = np.ones((2, 3), dtype=np.float32)
    off = np.array([0, 2, 4], dtype=np.int64)
    order, u, inv, cnt, ok, segs = warm_caller(x, keys, mat, off)
    np.testing.assert_array_equal(order, np.argsort(x, kind="stable"))
    np.testing.assert_array_equal(u, np.array([2, 4, 9], dtype=np.int64))
    np.testing.assert_array_equal(inv, np.array([2, 1, 2, 0], dtype=np.int64))
    np.testing.assert_array_equal(cnt, np.array([1, 1, 2], dtype=np.int64))
    assert ok is True
    np.testing.assert_allclose(segs, np.array([4.0, 3.0], dtype=np.float32))

    stats = get_core_op_stats()
    assert stats["core_op_compile_count"] == 0
    assert stats["core_op_cache_hits"] >= 3


def test_core_op_registry_and_validation():
  reg = get_core_op_registry()
  names = reg.list_ops()
  for expected in ("radix_argsort", "mat_all_finite", "group_index", "online_lse", "segmented_sum"):
    assert expected in names
    assert reg.get(expected) is not None
  assert get_core_op_cache() is not None

  with pytest.raises(ValueError, match="policy"):

    @core_op(policy="invalid_policy")
    def _bad_policy(x):
      return x
