"""Tests for unified 2-namespace disk cache (`core/` vs `user/`), Tier-1 `@core_op` caching,
O(1) caller IR, fuse-vs-outline policy gating, `clear_cache(include_core=...)`, and `prewarm_core()`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import cuda as cuda_backend
from parakeet.backends import toolchain
from parakeet.core_ops import (
  PrewarmSpec,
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
  user_mods = list(user_dir.glob(f"parakeet_mod_*{tc.ext}")) + list((user_dir / "specs").rglob(f"*{tc.ext}"))
  assert len(user_mods) >= 6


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


_GLOBAL_SCALE = 2.0
_GLOBAL_ARRAY = np.array([1.0, 2.0, 3.0], dtype=np.float64)
_GLOBAL_AXIS = 0


@core_op(op_id="test_scale_with_global")
def _scale_with_global(x):
  return x * _GLOBAL_SCALE


@par.jit(backend="c")
def _wrapped_scale_with_global(x):
  return _scale_with_global(x)


@core_op(op_id="test_add_with_global_array")
def _add_with_global_array(x):
  return x + _GLOBAL_ARRAY


@par.jit(backend="c")
def _wrapped_add_with_global_array(x):
  return _add_with_global_array(x)


@core_op(op_id="test_static_axis_global")
def _static_axis_global(x):
  return np.sum(x, axis=_GLOBAL_AXIS)


@par.jit(backend="c")
def _wrapped_static_axis_global(x):
  return _static_axis_global(x)


def _subprocess_env(cache_dir: Path, extra_pythonpath: Path | None = None) -> dict[str, str]:
  repo_root = str(Path(par.__file__).resolve().parents[1])
  pp_parts = [repo_root]
  if extra_pythonpath is not None:
    pp_parts.append(str(extra_pythonpath))
  existing_pp = os.environ.get("PYTHONPATH")
  if existing_pp:
    pp_parts.append(existing_pp)
  env = dict(os.environ)
  env["PARAKEET_CACHE_DIR"] = str(cache_dir)
  env["PYTHONPATH"] = os.pathsep.join(pp_parts)
  return env


def test_outlined_core_op_with_module_global_scalar_and_changed_binding(tmp_path, monkeypatch):
  """Regression for #788: outlined @core_op with module globals works cold, disk-loaded, and after rebinding."""
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  monkeypatch.setattr(sys.modules[__name__], "_GLOBAL_SCALE", 2.0)
  monkeypatch.setattr(sys.modules[__name__], "_GLOBAL_ARRAY", np.array([1.0, 2.0, 3.0], dtype=np.float64))
  monkeypatch.setattr(sys.modules[__name__], "_GLOBAL_AXIS", 0)
  clear_core_op_memory_cache()
  reset_core_op_stats()

  x = np.ones(3, dtype=np.float64)

  # Cold direct call + JIT call share one outlined binary.
  np.testing.assert_allclose(_scale_with_global(x), np.array([2.0, 2.0, 2.0]))
  np.testing.assert_allclose(_wrapped_scale_with_global(x), np.array([2.0, 2.0, 2.0]))
  stats_cold = get_core_op_stats()
  assert stats_cold["core_op_compile_count"] == 1
  assert stats_cold["core_op_cache_hits"] == 1
  assert stats_cold["core_op_outline_count"] == 1

  # Disk-loaded direct and new JIT caller after memory eviction hit the cached binary.
  clear_core_op_memory_cache()
  reset_core_op_stats()
  np.testing.assert_allclose(_scale_with_global(x), np.array([2.0, 2.0, 2.0]))

  @par.jit(backend="c")
  def _fresh_wrapped(a):
    return _scale_with_global(a)

  np.testing.assert_allclose(_fresh_wrapped(x), np.array([2.0, 2.0, 2.0]))
  stats_disk = get_core_op_stats()
  assert stats_disk["core_op_compile_count"] == 0
  assert stats_disk["core_op_cache_hits"] >= 2

  # Changed binding of same type re-reads live global on both direct and JIT paths (0 recompiles).
  monkeypatch.setattr(sys.modules[__name__], "_GLOBAL_SCALE", 5.0)
  clear_core_op_memory_cache()
  reset_core_op_stats()
  np.testing.assert_allclose(_scale_with_global(x), np.array([5.0, 5.0, 5.0]))
  np.testing.assert_allclose(_wrapped_scale_with_global(x), np.array([5.0, 5.0, 5.0]))
  assert get_core_op_stats()["core_op_compile_count"] == 0

  # Changed binding with a different scalar type (float -> int) cleanly specializes.
  monkeypatch.setattr(sys.modules[__name__], "_GLOBAL_SCALE", 7)
  np.testing.assert_allclose(_scale_with_global(x), np.array([7.0, 7.0, 7.0]))
  np.testing.assert_allclose(_wrapped_scale_with_global(x), np.array([7.0, 7.0, 7.0]))

  # Module global array works cold, disk-loaded, and after rebinding.
  clear_core_op_memory_cache()
  np.testing.assert_allclose(_add_with_global_array(x), np.array([2.0, 3.0, 4.0]))
  np.testing.assert_allclose(_wrapped_add_with_global_array(x), np.array([2.0, 3.0, 4.0]))
  clear_core_op_memory_cache()
  monkeypatch.setattr(sys.modules[__name__], "_GLOBAL_ARRAY", np.array([10.0, 20.0, 30.0], dtype=np.float64))
  np.testing.assert_allclose(_add_with_global_array(x), np.array([11.0, 21.0, 31.0]))
  np.testing.assert_allclose(_wrapped_add_with_global_array(x), np.array([11.0, 21.0, 31.0]))

  # Static global controlling reduction axis falls back cleanly and tracks rebinding.
  mat = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
  np.testing.assert_allclose(_static_axis_global(mat), np.array([4.0, 6.0]))
  np.testing.assert_allclose(_wrapped_static_axis_global(mat), np.array([4.0, 6.0]))
  monkeypatch.setattr(sys.modules[__name__], "_GLOBAL_AXIS", 1)
  np.testing.assert_allclose(_static_axis_global(mat), np.array([3.0, 7.0]))
  np.testing.assert_allclose(_wrapped_static_axis_global(mat), np.array([3.0, 7.0]))

  # Closure-capturing @core_op routes cleanly through direct JIT / elaborator without crashing.
  factor = 3.5

  @core_op(op_id="test_closure_scale")
  def _closure_scale(a):
    return a * factor

  @par.jit(backend="c")
  def _wrapped_closure(a):
    return _closure_scale(a)

  try:
    np.testing.assert_allclose(_closure_scale(x), np.array([3.5, 3.5, 3.5]))
    np.testing.assert_allclose(_wrapped_closure(x), np.array([3.5, 3.5, 3.5]))
  finally:
    get_core_op_registry().unregister("test_closure_scale")

  # Cross-process disk reload with changed global binding.
  cache_sub = tmp_path / "sub_cache_788"
  script = tmp_path / "sub_788.py"
  script.write_text(
    "import json, os, numpy as np, parakeet as par\n"
    "from parakeet.core_ops import core_op, get_core_op_stats\n"
    "SCALE = float(os.environ['TEST_SCALE'])\n"
    "@core_op\n"
    "def scale(x):\n"
    "  return x * SCALE\n"
    "@par.jit(backend='c')\n"
    "def wrapped(x):\n"
    "  return scale(x)\n"
    "a = np.ones(3)\n"
    "print(json.dumps({'direct': scale(a).tolist(), 'jit': wrapped(a).tolist(), 'stats': get_core_op_stats()}))\n",
    encoding="utf-8",
  )
  env1 = _subprocess_env(cache_sub)
  env1["TEST_SCALE"] = "2.0"
  r1 = subprocess.run([sys.executable, str(script)], env=env1, check=True, capture_output=True, text=True)
  d1 = json.loads(r1.stdout.strip().splitlines()[-1])
  assert d1["direct"] == [2.0, 2.0, 2.0]
  assert d1["jit"] == [2.0, 2.0, 2.0]
  assert d1["stats"]["core_op_compile_count"] == 1

  env2 = _subprocess_env(cache_sub)
  env2["TEST_SCALE"] = "6.5"
  r2 = subprocess.run([sys.executable, str(script)], env=env2, check=True, capture_output=True, text=True)
  d2 = json.loads(r2.stdout.strip().splitlines()[-1])
  assert d2["direct"] == [6.5, 6.5, 6.5]
  assert d2["jit"] == [6.5, 6.5, 6.5]
  assert d2["stats"]["core_op_compile_count"] == 0
  assert d2["stats"]["core_op_cache_hits"] >= 2


def test_core_op_error_metadata_persists_across_eviction_and_subprocess(tmp_path, monkeypatch):
  """Regression for #789: disk-loaded @core_op preserves exception class, formatted message, and notes."""
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  clear_core_op_memory_cache()
  reset_core_op_stats()

  @core_op(op_id="test_head_bounds_789")
  def _head(x):
    return x[3]

  @core_op(op_id="test_multi_err_789")
  def _checked(x, idx):
    if x.shape[0] == 0:
      raise ValueError("empty input")
    return x[idx]

  try:
    with pytest.raises(IndexError) as cold_exc:
      _head(np.ones(3))
    assert get_core_op_stats()["core_op_compile_count"] == 1

    clear_core_op_memory_cache()
    reset_core_op_stats()
    with pytest.raises(IndexError) as warm_exc:
      _head(np.ones(3))
    warm_stats = get_core_op_stats()
    assert warm_stats["core_op_compile_count"] == 0
    assert warm_stats["core_op_cache_hits"] == 1
    assert type(warm_exc.value) is type(cold_exc.value)
    assert str(warm_exc.value) == str(cold_exc.value)
    assert "index 3 is out of bounds for axis 0 with size 3" in str(warm_exc.value)
    assert getattr(warm_exc.value, "__notes__", []) == getattr(cold_exc.value, "__notes__", [])

    # Multi-error table parity across memory eviction.
    with pytest.raises(ValueError, match="empty input"):
      _checked(np.empty(0, dtype=np.float64), 0)
    clear_core_op_memory_cache()
    with pytest.raises(ValueError, match="empty input"):
      _checked(np.empty(0, dtype=np.float64), 0)
    with pytest.raises(IndexError, match="out of bounds"):
      _checked(np.ones(2, dtype=np.float64), 5)
  finally:
    get_core_op_registry().unregister("test_head_bounds_789")
    get_core_op_registry().unregister("test_multi_err_789")

  # Fresh subprocess parity check (cold process + second fresh process hitting disk cache).
  cache_sub = tmp_path / "sub_cache_789"
  script = tmp_path / "sub_789.py"
  script.write_text(
    "import json, numpy as np\n"
    "from parakeet.core_ops import core_op, clear_core_op_memory_cache, get_core_op_stats\n"
    "@core_op\n"
    "def head(x):\n"
    "  return x[3]\n"
    "out = []\n"
    "for _ in range(2):\n"
    "  try:\n"
    "    head(np.ones(3))\n"
    "  except Exception as e:\n"
    "    out.append({'type': type(e).__name__, 'msg': str(e), 'notes': getattr(e, '__notes__', [])})\n"
    "  clear_core_op_memory_cache()\n"
    "print(json.dumps({'errors': out, 'stats': get_core_op_stats()}))\n",
    encoding="utf-8",
  )
  env = _subprocess_env(cache_sub)
  p1 = subprocess.run([sys.executable, str(script)], env=env, check=True, capture_output=True, text=True)
  d1 = json.loads(p1.stdout.strip().splitlines()[-1])
  assert d1["errors"][0] == d1["errors"][1]
  assert d1["errors"][0]["type"] == "IndexError"
  assert "index 3 is out of bounds for axis 0 with size 3" in d1["errors"][0]["msg"]
  assert d1["stats"]["core_op_compile_count"] == 1
  assert d1["stats"]["core_op_cache_hits"] == 1

  p2 = subprocess.run([sys.executable, str(script)], env=env, check=True, capture_output=True, text=True)
  d2 = json.loads(p2.stdout.strip().splitlines()[-1])
  assert d2["errors"][0] == d1["errors"][0]
  assert d2["errors"][1] == d1["errors"][0]
  assert d2["stats"]["core_op_compile_count"] == 0
  assert d2["stats"]["core_op_cache_hits"] == 2

  # Regression for #890: moving an unchanged @core_op (and helper) to another file/line hits the disk cache
  # AND rebinds exception source notes to the active file and line, matching a cold compile exactly.
  shared_cache = tmp_path / "shared_890"
  fresh_cache = tmp_path / "fresh_890"
  loc_a = tmp_path / "loc_a.py"
  loc_b = tmp_path / "loc_b.py"
  loc_c = tmp_path / "loc_c.py"
  body_890 = (
    "import json, numpy as np\n"
    "from parakeet.core_ops import core_op, get_core_op_stats\n"
    "def helper(x, i):\n"
    "  return x[i]\n"
    "@core_op\n"
    "def at(x, i):\n"
    "  return helper(x, i)\n"
    "try:\n"
    "  at(np.ones(3), 4)\n"
    "except IndexError as e:\n"
    "  print(json.dumps({'msg': str(e), 'notes': list(getattr(e, '__notes__', [])), 'stats': get_core_op_stats()}))\n"
  )
  loc_a.write_text(body_890, encoding="utf-8")
  loc_b.write_text("\n\n\n\n\n" + body_890, encoding="utf-8")
  # Intra-function blank line changes relative offset inside helper -> must recompile with new line number
  loc_c.write_text(body_890.replace("  return x[i]\n", "\n  return x[i]\n"), encoding="utf-8")

  ra = subprocess.run(
    [sys.executable, str(loc_a)], env=_subprocess_env(shared_cache), check=True, capture_output=True, text=True
  )
  rb_warm = subprocess.run(
    [sys.executable, str(loc_b)], env=_subprocess_env(shared_cache), check=True, capture_output=True, text=True
  )
  rb_cold = subprocess.run(
    [sys.executable, str(loc_b)], env=_subprocess_env(fresh_cache), check=True, capture_output=True, text=True
  )
  rc = subprocess.run(
    [sys.executable, str(loc_c)], env=_subprocess_env(shared_cache), check=True, capture_output=True, text=True
  )

  da = json.loads(ra.stdout.strip().splitlines()[-1])
  db_warm = json.loads(rb_warm.stdout.strip().splitlines()[-1])
  db_cold = json.loads(rb_cold.stdout.strip().splitlines()[-1])
  dc = json.loads(rc.stdout.strip().splitlines()[-1])

  assert da["stats"]["core_op_compile_count"] == 1
  assert any("loc_a.py" in n and ":4" in n for n in da["notes"])
  assert db_warm["stats"]["core_op_compile_count"] == 0
  assert db_warm["stats"]["core_op_cache_hits"] == 1
  assert db_warm["msg"] == db_cold["msg"]
  assert db_warm["notes"] == db_cold["notes"]
  assert any("loc_b.py" in n and ":9" in n for n in db_warm["notes"])
  assert not any("loc_a.py" in n for n in db_warm["notes"])
  # Intra-function line shift invalidates key and reports line 5 in loc_c.py
  assert dc["stats"]["core_op_compile_count"] == 1
  assert any("loc_c.py" in n and ":5" in n for n in dc["notes"])


def test_core_op_disk_cache_tracks_transitive_helpers_across_processes(tmp_path):
  """Regression for #806: disk cache fingerprints transitive helpers and declines untrackable deps."""
  cache_dir = tmp_path / "cache_806"
  script = tmp_path / "example_806.py"
  src_v1 = (
    "import json, numpy as np\n"
    "from parakeet.core_ops import core_op, get_core_op_stats\n"
    "def helper(x):\n"
    "  return x + 1\n"
    "@core_op\n"
    "def foo(x):\n"
    "  return helper(x)\n"
    "x = np.array([2.])\n"
    "print(json.dumps({'py': foo.fn(x).tolist(), 'jit': foo(x).tolist(), 'stats': get_core_op_stats()}))\n"
  )
  script.write_text(src_v1, encoding="utf-8")
  env = _subprocess_env(cache_dir)

  # 1. Cold compile with helper returning x + 1.
  r1 = subprocess.run([sys.executable, str(script)], env=env, check=True, capture_output=True, text=True)
  d1 = json.loads(r1.stdout.strip().splitlines()[-1])
  assert d1["py"] == [3.0] and d1["jit"] == [3.0]
  assert d1["stats"]["core_op_compile_count"] == 1
  assert d1["stats"]["core_op_cache_misses"] == 1

  # 2. Fresh process, unchanged helper -> disk cache hit.
  r2 = subprocess.run([sys.executable, str(script)], env=env, check=True, capture_output=True, text=True)
  d2 = json.loads(r2.stdout.strip().splitlines()[-1])
  assert d2["py"] == [3.0] and d2["jit"] == [3.0]
  assert d2["stats"]["core_op_compile_count"] == 0
  assert d2["stats"]["core_op_cache_hits"] == 1

  # 3. Edit ONLY helper to return x + 5 -> fresh process must recompile and match Python.
  script.write_text(src_v1.replace("return x + 1", "return x + 5"), encoding="utf-8")
  r3 = subprocess.run([sys.executable, str(script)], env=env, check=True, capture_output=True, text=True)
  d3 = json.loads(r3.stdout.strip().splitlines()[-1])
  assert d3["py"] == [7.0] and d3["jit"] == [7.0]
  assert d3["stats"]["core_op_compile_count"] == 1
  assert d3["stats"]["core_op_cache_hits"] == 0

  # 4. Multi-hop transitive helper in an imported module.
  mod_dir = tmp_path / "mods_806"
  mod_dir.mkdir()
  helper_mod = mod_dir / "helper_mod_806.py"
  helper_mod.write_text(
    "def leaf(x):\n  return x + 10\ndef mid(x):\n  return leaf(x)\n",
    encoding="utf-8",
  )
  mod_script = tmp_path / "caller_mod_806.py"
  mod_script.write_text(
    "import json, numpy as np\n"
    "import helper_mod_806\n"
    "from parakeet.core_ops import core_op, get_core_op_stats\n"
    "@core_op\n"
    "def foo_mod(x):\n"
    "  return helper_mod_806.mid(x)\n"
    "x = np.array([2.])\n"
    "print(json.dumps({'py': foo_mod.fn(x).tolist(), 'jit': foo_mod(x).tolist(), 'stats': get_core_op_stats()}))\n",
    encoding="utf-8",
  )
  mod_env = _subprocess_env(cache_dir, extra_pythonpath=mod_dir)
  m1 = json.loads(
    subprocess.run([sys.executable, str(mod_script)], env=mod_env, check=True, capture_output=True, text=True)
    .stdout.strip()
    .splitlines()[-1]
  )
  assert m1["py"] == [12.0] and m1["jit"] == [12.0]
  assert m1["stats"]["core_op_compile_count"] == 1

  m2 = json.loads(
    subprocess.run([sys.executable, str(mod_script)], env=mod_env, check=True, capture_output=True, text=True)
    .stdout.strip()
    .splitlines()[-1]
  )
  assert m2["py"] == [12.0] and m2["jit"] == [12.0]
  assert m2["stats"]["core_op_compile_count"] == 0
  assert m2["stats"]["core_op_cache_hits"] == 1

  helper_mod.write_text(
    "def leaf(x):\n  return x + 100\ndef mid(x):\n  return leaf(x)\n",
    encoding="utf-8",
  )
  m3 = json.loads(
    subprocess.run([sys.executable, str(mod_script)], env=mod_env, check=True, capture_output=True, text=True)
    .stdout.strip()
    .splitlines()[-1]
  )
  assert m3["py"] == [102.0] and m3["jit"] == [102.0]
  assert m3["stats"]["core_op_compile_count"] == 1
  assert m3["stats"]["core_op_cache_hits"] == 0

  # 5. Untrackable dependency (mutable dict / opaque object) cleanly declines persistent disk reuse.
  untrack_cache = tmp_path / "cache_806_untrack"
  untrack_script = tmp_path / "untrack_806.py"
  untrack_script.write_text(
    "import json, os, numpy as np\n"
    "from parakeet.core_ops import core_op, get_core_op_stats\n"
    "class _Opaque:\n"
    "  def __init__(self, k):\n"
    "    self.k = k\n"
    "CFG = _Opaque(int(os.environ['TEST_K']))\n"
    "def _pick(x):\n"
    "  return x + CFG.k\n"
    "@core_op\n"
    "def foo_opaque(x):\n"
    "  return _pick(x)\n"
    "x = np.array([2.])\n"
    "print(json.dumps({'py': foo_opaque.fn(x).tolist(), 'jit': foo_opaque(x).tolist(), 'stats': get_core_op_stats()}))\n",
    encoding="utf-8",
  )
  u_env1 = _subprocess_env(untrack_cache)
  u_env1["TEST_K"] = "1"
  u1 = json.loads(
    subprocess.run([sys.executable, str(untrack_script)], env=u_env1, check=True, capture_output=True, text=True)
    .stdout.strip()
    .splitlines()[-1]
  )
  assert u1["py"] == [3.0] and u1["jit"] == [3.0]
  core_ops_dir = untrack_cache / "core" / "core_ops"
  assert not list(core_ops_dir.glob("core_op_foo_opaque_*.meta.json"))

  u_env2 = _subprocess_env(untrack_cache)
  u_env2["TEST_K"] = "5"
  u2 = json.loads(
    subprocess.run([sys.executable, str(untrack_script)], env=u_env2, check=True, capture_output=True, text=True)
    .stdout.strip()
    .splitlines()[-1]
  )
  assert u2["py"] == [7.0] and u2["jit"] == [7.0]
  assert u2["stats"]["core_op_cache_hits"] == 0


def test_prewarm_core_honors_user_prewarm_specs_and_shared_recipes(tmp_path, monkeypatch):
  """Regression for #807: prewarm_core honors @core_op(prewarm_specs=...) via one shared recipe path."""
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  clear_core_op_memory_cache()
  reset_core_op_stats()

  @core_op(op_id="test_custom_prewarm_807", prewarm_specs=(("float32", 1),))
  def _custom_unary(x):
    return x * x + x

  @core_op(
    op_id="test_custom_multi_807",
    prewarm_specs=(PrewarmSpec((("float32", 1), ("scalar", "float32")), targets=("cpu",)),),
  )
  def _custom_scale_add(x, alpha):
    return x * alpha + alpha

  @core_op(
    op_id="test_custom_callable_807",
    prewarm_specs=lambda dtypes, target: ((np.empty(0, dtype=np.float32),),) if target == "cpu" else (),
  )
  def _custom_sample(x):
    return x + np.float32(1.0)

  reg = get_core_op_registry()
  try:
    summary = par.prewarm_core(targets=("cpu",), dtypes=(np.float32,))
    warmed = summary["core_ops"]
    assert "test_custom_prewarm_807:float32:cpu" in warmed
    assert "test_custom_multi_807:float32:cpu" in warmed
    assert "test_custom_callable_807:float32:cpu" in warmed
    for builtin_name in ("radix_argsort", "mat_all_finite", "group_index", "segmented_sum"):
      assert f"{builtin_name}:float32:cpu" in warmed

    # Declared signatures hit immediately on first call (0 compiles, 0 misses).
    reset_core_op_stats()
    np.testing.assert_allclose(_custom_unary(np.ones(5, dtype=np.float32)), np.full(5, 2.0, dtype=np.float32))
    np.testing.assert_allclose(
      _custom_scale_add(np.ones(4, dtype=np.float32), np.float32(3.0)), np.full(4, 6.0, dtype=np.float32)
    )
    np.testing.assert_allclose(_custom_sample(np.ones(3, dtype=np.float32)), np.full(3, 2.0, dtype=np.float32))
    hit_stats = get_core_op_stats()
    assert hit_stats["core_op_compile_count"] == 0
    assert hit_stats["core_op_cache_misses"] == 0
    assert hit_stats["core_op_cache_hits"] == 3

    # Declared signature also hits from disk after memory eviction.
    clear_core_op_memory_cache()
    reset_core_op_stats()
    np.testing.assert_allclose(_custom_unary(np.ones(5, dtype=np.float32)), np.full(5, 2.0, dtype=np.float32))
    assert get_core_op_stats()["core_op_compile_count"] == 0
    assert get_core_op_stats()["core_op_cache_hits"] == 1

    # Undeclared dtype and undeclared rank remain lazy (compiled on demand).
    reset_core_op_stats()
    np.testing.assert_allclose(_custom_unary(np.ones(5, dtype=np.float64)), np.full(5, 2.0, dtype=np.float64))
    assert get_core_op_stats()["core_op_compile_count"] == 1
    assert get_core_op_stats()["core_op_cache_misses"] == 1

    reset_core_op_stats()
    np.testing.assert_allclose(_custom_unary(np.ones((2, 3), dtype=np.float32)), np.full((2, 3), 2.0, dtype=np.float32))
    assert get_core_op_stats()["core_op_compile_count"] == 1
    assert get_core_op_stats()["core_op_cache_misses"] == 1

    # Shared recipe path across non-CPU target (CUDA simulator) respects PrewarmSpec.targets filtering.
    if sys.platform != "win32":
      monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
      cuda_summary = par.prewarm_core(targets=("cuda",), dtypes=(np.float32,))
      cuda_warmed = cuda_summary["core_ops"]
      assert "test_custom_prewarm_807:float32:cuda" in cuda_warmed
      assert "radix_argsort:float32:cuda" in cuda_warmed
      assert "mat_all_finite:float32:cuda" in cuda_warmed
      # Restricted to cpu only -> not warmed on cuda.
      assert "test_custom_multi_807:float32:cuda" not in cuda_warmed
      assert "test_custom_callable_807:float32:cuda" not in cuda_warmed
      assert "group_index:float32:cuda" not in cuda_warmed
      assert "segmented_sum:float32:cuda" not in cuda_warmed
  finally:
    reg.unregister("test_custom_prewarm_807")
    reg.unregister("test_custom_multi_807")
    reg.unregister("test_custom_callable_807")

  # Eager validation rejects invalid prewarm_specs rather than silently ignoring them.
  with pytest.raises(ValueError, match="inline"):

    @core_op(policy="inline", prewarm_specs=(("float32", 1),))
    def _bad_inline_prewarm(x):
      return x

  with pytest.raises(ValueError, match="dtype"):

    @core_op(prewarm_specs=(("not_a_dtype", 1),))
    def _bad_dtype_prewarm(x):
      return x

  with pytest.raises(ValueError, match="rank"):

    @core_op(prewarm_specs=(("float32", -1),))
    def _bad_rank_prewarm(x):
      return x

  with pytest.raises(ValueError, match="target"):

    @core_op(prewarm_specs=(PrewarmSpec((("float32", 1),), targets=("bogus",)),))
    def _bad_target_prewarm(x):
      return x

  with pytest.raises(TypeError):

    @core_op(prewarm_specs="float32")
    def _bad_type_prewarm(x):
      return x

  with pytest.raises(TypeError):

    @core_op(prewarm_specs=((("float32", 1), ("float32", 1)),))
    def _bad_arity_prewarm(x):
      return x


@pytest.mark.parametrize("n", [1, 3])
def test_outlined_core_op_failure_preserves_error_across_jit_and_cache(n, tmp_path, monkeypatch):
  """Regression for #830: outlined @core_op called from @par.jit preserves exact exception class, args, and notes."""
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  clear_core_op_memory_cache()
  reset_core_op_stats()

  @core_op(op_id="test_boundary_read_830")
  def read(x, i):
    return x[i]

  @par.jit(backend="c")
  def call(x, i):
    return read(x, i)

  try:
    x = np.arange(n, dtype=float)
    for i in (n, n + 4):
      with pytest.raises(IndexError) as expected:
        read(x, i)
      clear_core_op_memory_cache()
      with pytest.raises(IndexError) as got:
        call(x, i)
      assert type(got.value) is type(expected.value)
      assert got.value.args == expected.value.args
      exp_notes = getattr(expected.value, "__notes__", [])
      got_notes = getattr(got.value, "__notes__", [])
      assert exp_notes and any(exp_notes[0] == note for note in got_notes)
      assert any("called from compiled code" in note and "in call" in note for note in got_notes)
      # Subsequent valid call succeeds cleanly with zero stale error state
      assert call(x, n - 1) == x[-1]
  finally:
    get_core_op_registry().unregister("test_boundary_read_830")


def test_outlined_core_op_multi_error_relocation_disk_hit_and_recovery(tmp_path, monkeypatch):
  """Regression for #830: multiple @core_op error types, two ops in one caller, MemoryError, ABI check, & subprocess."""
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  clear_core_op_memory_cache()
  reset_core_op_stats()

  @core_op(op_id="test_idx_op_830")
  def idx_op(x, i):
    return x[i]

  @core_op(op_id="test_div_op_830")
  def div_op(x, d):
    if d < 0:
      raise ValueError("negative divisor")
    if d == 0:
      raise ZeroDivisionError("division by zero")
    q = 10 // d
    return x[0] + float(q)

  @core_op(op_id="test_alloc_op_830")
  def alloc_op(n):
    return np.empty(n, dtype=np.float64)

  @par.jit(backend="c")
  def multi_caller(x, i, j, d):
    a = idx_op(x, i)
    b = div_op(x, d)
    c = idx_op(x, j)
    return a + b + c

  @par.jit(backend="c")
  def alloc_caller(n):
    return alloc_op(n)

  try:
    x2 = np.array([10.0, 20.0], dtype=np.float64)
    x5 = np.arange(5, dtype=np.float64)

    # 1. Direct vs cold/warm JIT caller parity across IndexError, ValueError, ZeroDivisionError
    for arr, i_bad in ((x2, 4), (x5, 9)):
      with pytest.raises(IndexError) as exp_idx:
        idx_op(arr, i_bad)
      with pytest.raises(IndexError) as got_idx1:
        multi_caller(arr, i_bad, 0, 2)
      assert got_idx1.value.args == exp_idx.value.args
      with pytest.raises(IndexError) as got_idx2:
        multi_caller(arr, 0, i_bad, 2)
      assert got_idx2.value.args == exp_idx.value.args
      # Distinct call sites produce distinct caller context notes while sharing the child error source note
      assert getattr(got_idx1.value, "__notes__", []) != getattr(got_idx2.value, "__notes__", [])

    with pytest.raises(ValueError) as exp_val:
      div_op(x2, -3)
    with pytest.raises(ValueError) as got_val:
      multi_caller(x2, 0, 1, -3)
    assert got_val.value.args == exp_val.value.args

    with pytest.raises(ZeroDivisionError) as exp_zdiv:
      div_op(x2, 0)
    with pytest.raises(ZeroDivisionError) as got_zdiv:
      multi_caller(x2, 0, 1, 0)
    assert got_zdiv.value.args == exp_zdiv.value.args

    # Clean recovery after all failures
    assert multi_caller(x2, 0, 1, 2) == pytest.approx(10.0 + (10.0 + 5.0) + 20.0)

    # 2. Fresh JIT caller after memory eviction hits disk cache and preserves exact errors
    clear_core_op_memory_cache()
    reset_core_op_stats()

    @par.jit(backend="c")
    def fresh_disk_caller(x, i, d):
      return idx_op(x, i) + div_op(x, d)

    with pytest.raises(IndexError, match="index 8 is out of bounds for axis 0 with size 2"):
      fresh_disk_caller(x2, 8, 2)
    with pytest.raises(ValueError, match="negative divisor"):
      fresh_disk_caller(x2, 0, -1)
    with pytest.raises(ZeroDivisionError):
      fresh_disk_caller(x2, 0, 0)
    assert fresh_disk_caller(x2, 1, 5) == pytest.approx(20.0 + (10.0 + 2.0))
    disk_stats = get_core_op_stats()
    assert disk_stats["core_op_compile_count"] == 0
    assert disk_stats["core_op_cache_hits"] >= 2

    # 3. Allocation failure (MemoryError) propagates across outlined boundary and recovers
    with pytest.raises(MemoryError):
      alloc_caller(10**16)
    assert alloc_caller(3).shape == (3,)

    # 4. Outlined calling convention ABI version is enforced on disk artifacts
    core_ops_dir = tmp_path / "core" / "core_ops"
    metas = list(core_ops_dir.glob("core_op_test_idx_op_830_*.meta.json"))
    assert metas
    meta_data = json.loads(metas[0].read_text(encoding="utf-8"))
    assert meta_data["abi_ver"] == par.core_ops.CORE_OP_ABI_VER
    meta_data["abi_ver"] = "core_op_abi_v2"
    metas[0].write_text(json.dumps(meta_data), encoding="utf-8")
    clear_core_op_memory_cache()
    reset_core_op_stats()
    with pytest.raises(IndexError, match="index 6 is out of bounds for axis 0 with size 2"):
      idx_op(x2, 6)
    assert get_core_op_stats()["core_op_compile_count"] == 1
  finally:
    for op_id in ("test_idx_op_830", "test_div_op_830", "test_alloc_op_830"):
      get_core_op_registry().unregister(op_id)

  # 5. Subprocess disk-cache parity for outlined JIT wrapper (cold process + fresh disk-hit process)
  cache_sub = tmp_path / "sub_cache_830"
  script = tmp_path / "sub_830.py"
  script.write_text(
    "import json, numpy as np, parakeet as par\n"
    "from parakeet.core_ops import core_op, clear_core_op_memory_cache, get_core_op_stats\n"
    "@core_op\n"
    "def read(x, i):\n"
    "  return x[i]\n"
    "@par.jit(backend='c')\n"
    "def wrapped(x, i):\n"
    "  return read(x, i)\n"
    "cases = []\n"
    "for n, idx in ((1, 4), (3, 7)):\n"
    "  x = np.arange(n, dtype=float)\n"
    "  clear_core_op_memory_cache()\n"
    "  try:\n"
    "    read(x, idx)\n"
    "  except Exception as e:\n"
    "    d_err = {'type': type(e).__name__, 'args': list(e.args), 'notes': list(getattr(e, '__notes__', []))}\n"
    "  clear_core_op_memory_cache()\n"
    "  try:\n"
    "    wrapped(x, idx)\n"
    "  except Exception as e:\n"
    "    w_err = {'type': type(e).__name__, 'args': list(e.args), 'notes': list(getattr(e, '__notes__', []))}\n"
    "  ok = float(wrapped(x, n - 1))\n"
    "  cases.append({'direct': d_err, 'wrapped': w_err, 'ok': ok})\n"
    "print(json.dumps({'cases': cases, 'stats': get_core_op_stats()}))\n",
    encoding="utf-8",
  )
  env = _subprocess_env(cache_sub)
  p1 = subprocess.run([sys.executable, str(script)], env=env, check=True, capture_output=True, text=True)
  d1 = json.loads(p1.stdout.strip().splitlines()[-1])
  assert d1["stats"]["core_op_compile_count"] == 1
  for case, expected_ok in zip(d1["cases"], (0.0, 2.0), strict=True):
    assert case["wrapped"]["type"] == case["direct"]["type"] == "IndexError"
    assert case["wrapped"]["args"] == case["direct"]["args"]
    assert case["direct"]["notes"][0] in case["wrapped"]["notes"]
    assert any("called from compiled code" in note and "in wrapped" in note for note in case["wrapped"]["notes"])
    assert case["ok"] == expected_ok

  p2 = subprocess.run([sys.executable, str(script)], env=env, check=True, capture_output=True, text=True)
  d2 = json.loads(p2.stdout.strip().splitlines()[-1])
  assert d2["stats"]["core_op_compile_count"] == 0
  assert d2["stats"]["core_op_cache_hits"] >= 2
  assert d2["cases"] == d1["cases"]


def test_outlined_core_op_cuda_sim_error_boundary(tmp_path, monkeypatch):
  """Regression for #830/#846: GPU @core_op errors propagate without unraisablehook leaks and recover cleanly."""
  if sys.platform == "win32":
    pytest.skip("CUDA simulator test targets POSIX")
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  clear_core_op_memory_cache()
  lost: list[Any] = []
  monkeypatch.setattr("sys.unraisablehook", lambda event: lost.append(event.exc_type))

  @core_op(op_id="test_gpu_gather_830")
  def gpu_gather(x, idx):
    return x[idx]

  @par.jit(backend="cuda")
  def call_gpu_gather(x, idx):
    return gpu_gather(x, idx)

  try:
    x = np.arange(3, dtype=np.float32)
    with pytest.raises(IndexError, match="index 9 is out of bounds for axis 0 with size 3"):
      call_gpu_gather(x, np.array([0, 9], dtype=np.int64))
    assert lost == []
    got_ok = call_gpu_gather(x, np.array([2, 0], dtype=np.int64))
    np.testing.assert_array_equal(got_ok, np.array([2.0, 0.0], dtype=np.float32))
  finally:
    get_core_op_registry().unregister("test_gpu_gather_830")
