"""Tests for Issue #726: capability-parameterized GPU TargetProfile and modern PTX/NVRTC arch targeting."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from contextlib import nullcontext
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import cuda as cuda_mod
from parakeet.backends import metal as metal_mod
from parakeet.backends.cuda import CuPyDriver, _CudaBinaryCache
from parakeet.backends.device import KernelPlan
from parakeet.backends.ptx import (
  PtxCheckError,
  _arch_supports_bf16_cvt,
  _arch_supports_tanh_approx,
  bundle_ptx_module,
  default_ptx_version_for_arch,
  emit_ptx_kernel,
  ptx_check,
  verify_ptx,
)
from parakeet.target import MatrixUnit, TargetProfile, cuda_arch_capabilities, query_cpu_profile

_SKIP_WIN32_SIM = pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX C++")
_SKIP_NON_POSIX = pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires POSIX")


# ---------------------------------------------------------------------------
# MatrixUnit & TargetProfile core invariants
# ---------------------------------------------------------------------------


def test_matrix_unit_backward_compat_and_new_fields():
  # Existing positional construction keeps working unchanged
  legacy = MatrixUnit("wmma", 16, 16, 8, ("float32",), ("float32",))
  assert legacy.scope == "warp"
  assert legacy.uses_tmem is False

  sg = MatrixUnit("simdgroup_matrix", 8, 8, 8, ("float32",), ("float32",), scope="simdgroup")
  wgmma = MatrixUnit("wgmma", 64, 64, 16, ("float16", "bfloat16"), ("float32",), scope="warpgroup")
  tc1 = MatrixUnit("tcgen05", 128, 128, 16, ("float16", "bfloat16"), ("float32",), scope="cta", uses_tmem=True)
  tc2 = MatrixUnit("tcgen05", 256, 128, 16, ("float16", "bfloat16"), ("float32",), scope="cta_group_2", uses_tmem=True)

  # Frozen & hashable
  assert len({legacy, sg, wgmma, tc1, tc2}) == 5
  with pytest.raises(FrozenInstanceError):
    tc1.uses_tmem = False  # type: ignore[misc]


def test_cpu_profile_defaults_and_helpers():
  cpu = query_cpu_profile()
  assert cpu.kind == "cpu"
  assert cpu.is_gpu is False
  assert cpu.matrix_unit is None
  assert cpu.matrix_units == ()
  assert cpu.optin_shared_mem_bytes == 0
  assert cpu.effective_shared_mem_bytes(optin=True) == 0
  assert cpu.effective_shared_mem_bytes(optin=False) == 0
  assert cpu.smem_bank_count == 32
  assert cpu.smem_bank_width_bytes == 4
  assert cpu.register_file_bytes_per_sm == 0
  assert cpu.tmem_bytes == 0
  assert cpu.tmem_columns == 0
  assert cpu.tmem_min_alloc_cols == 0
  assert cpu.async_copy_kind == "sync"
  assert cpu.barrier_kind == "bar_sync"
  assert cpu.supports_tma_store is False
  assert cpu.supports_stmatrix is False
  assert cpu.max_cluster_size == 1
  assert cpu.has_dsmem is False
  assert cpu.supports_setmaxnreg is False
  assert cpu.scheduler_kind == "grid"
  assert cpu.ptx_version == ""
  assert cpu.ptx_target == ""
  assert cpu.supports_arch_accelerated() is False
  assert cpu.nvrtc_arch(accelerated=False) is None
  assert cpu.nvrtc_arch(accelerated=True) is None


# ---------------------------------------------------------------------------
# CUDA architecture capability presets (SM70 .. SM100)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
  (
    "cc",
    "optin_kib",
    "async_kind",
    "barrier",
    "tma_store",
    "stmatrix",
    "cluster",
    "dsmem",
    "setmaxnreg",
    "sched",
    "ptx_ver",
    "ptx_tgt",
  ),
  [
    ((7, 0), 96, "sync", "bar_sync", False, False, 1, False, False, "grid", "7.8", "sm_70"),
    ((7, 5), 64, "sync", "bar_sync", False, False, 1, False, False, "grid", "7.8", "sm_75"),
    ((8, 0), 163, "cp_async", "cp_async_group", False, False, 1, False, False, "grid", "7.8", "sm_80"),
    ((8, 6), 99, "cp_async", "cp_async_group", False, False, 1, False, False, "grid", "7.8", "sm_86"),
    ((8, 9), 99, "cp_async", "cp_async_group", False, False, 1, False, False, "grid", "7.8", "sm_89"),
    ((9, 0), 227, "tma", "mbarrier", True, True, 16, True, True, "persistent_atomic", "8.4", "sm_90a"),
    ((10, 0), 227, "tma", "mbarrier", True, True, 16, True, True, "clc", "8.7", "sm_100a"),
  ],
)
def test_cuda_arch_presets_sm70_through_sm100(
  cc, optin_kib, async_kind, barrier, tma_store, stmatrix, cluster, dsmem, setmaxnreg, sched, ptx_ver, ptx_tgt
):
  prof = TargetProfile.for_cuda_arch(cc)
  assert prof.kind == "cuda"
  assert prof.is_gpu is True
  assert prof.compute_capability == cc
  assert prof.num_compute_units > 0
  assert prof.l2_bytes > 0
  assert prof.optin_shared_mem_bytes == optin_kib * 1024
  assert prof.effective_shared_mem_bytes(optin=True) == optin_kib * 1024
  assert prof.effective_shared_mem_bytes(optin=False) == 48 * 1024
  assert prof.shared_budget() == 48 * 1024
  assert prof.smem_bank_count == 32
  assert prof.smem_bank_width_bytes == 4
  assert prof.register_file_bytes_per_sm == 256 * 1024
  assert prof.async_copy_kind == async_kind
  assert prof.barrier_kind == barrier
  assert prof.supports_tma_store is tma_store
  assert prof.supports_stmatrix is stmatrix
  assert prof.max_cluster_size == cluster
  assert prof.has_dsmem is dsmem
  assert prof.supports_setmaxnreg is setmaxnreg
  assert prof.scheduler_kind == sched
  assert prof.ptx_version == ptx_ver
  assert prof.ptx_target == ptx_tgt

  maj, minor = cc
  assert prof.nvrtc_arch(accelerated=False) == f"sm_{maj}{minor}"
  if cc >= (9, 0):
    assert prof.supports_arch_accelerated() is True
    assert prof.nvrtc_arch(accelerated=True) == f"sm_{maj}{minor}a"
  else:
    assert prof.supports_arch_accelerated() is False
    assert prof.nvrtc_arch(accelerated=True) == f"sm_{maj}{minor}"

  if cc < (8, 0):
    assert prof.matrix_unit is None
    assert len(prof.matrix_units) == 1
    assert prof.matrix_units[0].kind == "wmma"
    assert "float16" in prof.matrix_units[0].input_dtypes
  else:
    assert prof.matrix_unit is not None
    assert prof.matrix_unit.kind == "wmma"
    assert prof.matrix_unit.scope == "warp"

  if cc == (9, 0):
    assert prof.tmem_bytes == 0
    assert prof.tmem_columns == 0
    assert prof.tmem_min_alloc_cols == 0
    wgmma_units = [u for u in prof.matrix_units if u.kind == "wgmma"]
    assert len(wgmma_units) >= 2
    assert all(u.scope == "warpgroup" and not u.uses_tmem for u in wgmma_units)
  elif cc == (10, 0):
    assert prof.tmem_bytes == 256 * 1024
    assert prof.tmem_columns == 512
    assert prof.tmem_min_alloc_cols == 32
    tc_units = [u for u in prof.matrix_units if u.kind == "tcgen05"]
    assert len(tc_units) >= 3
    assert all(u.uses_tmem for u in tc_units)
    assert {u.scope for u in tc_units} >= {"cta", "cta_group_2"}
  else:
    assert prof.tmem_bytes == 0
    assert prof.tmem_columns == 0
    assert prof.tmem_min_alloc_cols == 0


def test_cuda_arch_capabilities_overrides_and_unknown_cc():
  caps = cuda_arch_capabilities((8, 0), optin_smem=128 * 1024)
  assert caps["optin_shared_mem_bytes"] == 128 * 1024

  custom = TargetProfile.for_cuda_arch(
    (9, 0),
    name="H200 SXM",
    sm_count=132,
    shared_mem_bytes=48 * 1024,
    l2_bytes=50 * 1024 * 1024,
    tile_bytes=512 * 1024,
    tensor_cores=True,
  )
  assert custom.name == "H200 SXM"
  assert custom.num_compute_units == 132
  assert custom.shared_mem_bytes == 48 * 1024
  assert custom.optin_shared_mem_bytes == 227 * 1024
  assert custom.effective_shared_mem_bytes(optin=False) == 48 * 1024
  assert custom.effective_shared_mem_bytes(optin=True) == 227 * 1024
  assert custom.tile_bytes == 512 * 1024
  assert custom.tensor_cores is True

  unk = TargetProfile.for_cuda_arch((0, 0))
  assert unk.ptx_target == ""
  assert unk.ptx_version == ""
  assert unk.nvrtc_arch() is None
  assert unk.supports_arch_accelerated() is False


def test_target_profile_hashability_equality_and_with_options():
  p80_a = TargetProfile.for_cuda_arch((8, 0))
  p80_b = TargetProfile.for_cuda_arch((8, 0))
  p90 = TargetProfile.for_cuda_arch((9, 0))
  p100 = TargetProfile.for_cuda_arch((10, 0))

  assert p80_a == p80_b
  assert hash(p80_a) == hash(p80_b)
  assert p80_a != p90
  assert p90 != p100

  # Usable directly as specialization cache keys
  spec_cache = {p80_a: "ampere", p90: "hopper", p100: "blackwell"}
  assert spec_cache[p80_b] == "ampere"
  assert len(spec_cache) == 3

  # Frozen immutability
  with pytest.raises(FrozenInstanceError):
    p100.tmem_bytes = 0  # type: ignore[misc]

  # with_options returns self when unchanged and preserves all capabilities when changed
  assert p100.with_options(p100.tile_bytes, p100.tensor_cores) is p100
  p100_tc = p100.with_options(tile_bytes=512 * 1024, tensor_cores=True)
  assert p100_tc is not p100
  assert p100_tc.tile_bytes == 512 * 1024
  assert p100_tc.tensor_cores is True
  assert p100_tc.tmem_bytes == 256 * 1024
  assert p100_tc.tmem_columns == 512
  assert p100_tc.scheduler_kind == "clc"
  assert p100_tc.ptx_target == "sm_100a"
  assert p100_tc.ptx_version == "8.7"
  assert p100_tc.matrix_units == p100.matrix_units
  assert hash(p100_tc) != hash(p100)


# ---------------------------------------------------------------------------
# Metal capability descriptor
# ---------------------------------------------------------------------------


def test_metal_query_profile_capabilities_mocked():
  class _FakeMTLSize:
    width = 1024

  class _FakeMetalDev:
    def __init__(self, has_sg: bool):
      self._has_sg = has_sg

    def maxThreadgroupMemoryLength(self):
      return 32 * 1024

    def maxThreadsPerThreadgroup(self):
      return _FakeMTLSize()

    def hasUnifiedMemory(self):
      return True

    def supportsFamily_(self, fam):
      return self._has_sg and fam == 1007

  fake_metal_mod = SimpleNamespace(MTLGPUFamilyApple7=1007, MTLGPUFamilyMetal3=5001)

  for has_sg in (True, False):
    dev = object.__new__(metal_mod.MetalDevice)
    dev.Metal = fake_metal_mod
    dev.dev = _FakeMetalDev(has_sg)
    dev.device_name = "Apple M4 Max (mock)"
    prof = dev._query_profile()

    assert prof.kind == "metal"
    assert prof.is_gpu is True
    assert prof.shared_mem_bytes == 32 * 1024
    assert prof.optin_shared_mem_bytes == 0
    assert prof.effective_shared_mem_bytes(optin=True) == 32 * 1024
    assert prof.effective_shared_mem_bytes(optin=False) == 32 * 1024
    assert prof.smem_bank_count == 32
    assert prof.smem_bank_width_bytes == 4
    assert prof.tmem_bytes == 0
    assert prof.async_copy_kind == "sync"
    assert prof.barrier_kind == "bar_sync"
    assert prof.supports_tma_store is False
    assert prof.supports_stmatrix is False
    assert prof.max_cluster_size == 1
    assert prof.has_dsmem is False
    assert prof.supports_setmaxnreg is False
    assert prof.scheduler_kind == "grid"
    assert prof.ptx_version == ""
    assert prof.ptx_target == ""
    assert prof.supports_arch_accelerated() is False
    assert prof.nvrtc_arch() is None
    assert hash(prof) is not None

    if has_sg:
      assert prof.matrix_unit is not None
      assert prof.matrix_unit.kind == "simdgroup_matrix"
      assert prof.matrix_unit.scope == "simdgroup"
      assert len(prof.matrix_units) == 2
      assert all(u.scope == "simdgroup" and not u.uses_tmem for u in prof.matrix_units)
    else:
      assert prof.matrix_unit is None
      assert prof.matrix_units == ()


# ---------------------------------------------------------------------------
# CuPyDriver profile query, PTX version/target fallback, NVRTC/NVCC arch targeting
# ---------------------------------------------------------------------------


def _make_fake_cupy(cc: tuple[int, int], *, name: bytes, sm_count: int, optin_smem: int, max_regs_sm: int = 65536):
  maj, minor = cc

  class _FakeDev:
    def __init__(self, idx):
      self.compute_capability = f"{maj}{minor}"
      self.attributes = {
        "MultiProcessorCount": sm_count,
        "WarpSize": 32,
        "MaxSharedMemoryPerBlock": 48 * 1024,
        "MaxSharedMemoryPerBlockOptin": optin_smem,
        "MaxRegistersPerMultiprocessor": max_regs_sm,
        "L2CacheSize": 50 * 1024 * 1024,
        "MaxThreadsPerBlock": 1024,
        "Integrated": 0,
        "ComputeCapabilityMajor": maj,
        "ComputeCapabilityMinor": minor,
      }

  class _FakeRuntime:
    @staticmethod
    def getDeviceProperties(idx):
      return {"name": name, "major": maj, "minor": minor}

  return SimpleNamespace(cuda=SimpleNamespace(Device=_FakeDev, runtime=_FakeRuntime))


def test_cupy_query_profile_populates_capabilities():
  for cc, name, sm_count, optin_smem, exp_sched, exp_ptx_tgt, exp_ptx_ver, exp_tmem in (
    ((8, 0), b"NVIDIA A100-SXM4-80GB", 108, 163 * 1024, "grid", "sm_80", "7.8", 0),
    ((9, 0), b"NVIDIA H100 80GB HBM3", 132, 227 * 1024, "persistent_atomic", "sm_90a", "8.4", 0),
    ((10, 0), b"NVIDIA B200", 148, 227 * 1024, "clc", "sm_100a", "8.7", 256 * 1024),
  ):
    fake_cp = _make_fake_cupy(cc, name=name, sm_count=sm_count, optin_smem=optin_smem)
    prof = CuPyDriver._query_profile(fake_cp, 1)
    assert prof.compute_capability == cc
    assert prof.name == name.decode()
    assert prof.num_compute_units == sm_count
    assert prof.shared_mem_bytes == optin_smem
    assert prof.optin_shared_mem_bytes == optin_smem
    assert prof.register_file_bytes_per_sm == 65536 * 4
    assert prof.scheduler_kind == exp_sched
    assert prof.ptx_target == exp_ptx_tgt
    assert prof.ptx_version == exp_ptx_ver
    assert prof.tmem_bytes == exp_tmem


def test_cupy_driver_ptx_loading_and_older_driver_fallback():
  noop_body = ".visible .entry parakeet_noop()\n{\n  ret;\n}"

  # 1. Native SM100 driver accepts .version 8.7 + .target sm_100a on first try
  drv_b200 = object.__new__(CuPyDriver)
  drv_b200.profile = TargetProfile.for_cuda_arch((10, 0))
  drv_b200._ptx_arch = drv_b200.profile.ptx_target
  drv_b200._ptx_version = drv_b200.profile.ptx_version
  seen_ptx: list[str] = []

  def _accept_all(binary: bytes):
    seen_ptx.append(binary.rstrip(b"\x00").decode("utf-8"))
    return SimpleNamespace(get_function=lambda name: f"fn:{name}")

  drv_b200._load_binary_module = _accept_all
  fns = drv_b200._load_ptx_entries([noop_body], ["parakeet_noop"])
  assert fns == ["fn:parakeet_noop"]
  assert len(seen_ptx) == 1
  assert ".version 8.7\n.target sm_100a\n" in seen_ptx[0]

  # 2. Older driver on Hopper/Blackwell that only accepts <= PTX 7.8 / sm_80 falls back cleanly
  drv_old = object.__new__(CuPyDriver)
  drv_old.profile = TargetProfile.for_cuda_arch((10, 0))
  drv_old._ptx_arch = drv_old.profile.ptx_target
  drv_old._ptx_version = drv_old.profile.ptx_version
  attempts: list[tuple[str, str]] = []

  def _accept_only_ptx78_sm80(binary: bytes):
    txt = binary.rstrip(b"\x00").decode("utf-8")
    ver = [ln.split()[1] for ln in txt.splitlines() if ln.startswith(".version ")][0]
    tgt = [ln.split()[1] for ln in txt.splitlines() if ln.startswith(".target ")][0]
    attempts.append((tgt, ver))
    if (tgt, ver) != ("sm_80", "7.8"):
      raise RuntimeError(f"CUDA_ERROR_UNSUPPORTED_PTX_VERSION for {tgt}/{ver}")
    return SimpleNamespace(get_function=lambda name: f"fallback:{name}")

  drv_old._load_binary_module = _accept_only_ptx78_sm80
  fns_fb = drv_old._load_ptx_entries([noop_body], ["parakeet_noop"])
  assert fns_fb == ["fallback:parakeet_noop"]
  assert attempts[0] == ("sm_100a", "8.7")
  assert ("sm_100", "8.7") in attempts
  assert ("sm_90", "8.4") in attempts
  assert attempts[-1] == ("sm_80", "7.8")
  # Driver remembers the accepted target for subsequent loads
  assert drv_old._ptx_arch == "sm_80"
  assert drv_old._ptx_version == "7.8"


def test_nvrtc_arch_accelerated_flag_cache_isolation_and_fallback(tmp_path):
  recorded_opts: list[list[str]] = []

  class _FakeNVRTC:
    def createProgram(self, code, name, headers, include_names):
      return code

    def compileProgram(self, prog, opts):
      recorded_opts.append(list(opts))

    def getCUBIN(self, prog):
      arch = next((o.split("=", 1)[1] for o in recorded_opts[-1] if o.startswith("--gpu-architecture=")), "none")
      return f"CUBIN:{arch}".encode()

    def getPTX(self, prog):
      arch = next((o.split("=", 1)[1] for o in recorded_opts[-1] if o.startswith("--gpu-architecture=")), "none")
      return f"PTX:{arch}".encode()

    def destroyProgram(self, prog):
      pass

  for cc, portable, accel in (((9, 0), "sm_90", "sm_90a"), ((10, 0), "sm_100", "sm_100a")):
    recorded_opts.clear()
    drv = object.__new__(CuPyDriver)
    drv.profile = TargetProfile.for_cuda_arch(cc)
    drv.cp = SimpleNamespace(cuda=SimpleNamespace(nvrtc=_FakeNVRTC()))
    drv._binary_cache = _CudaBinaryCache(portable, "nvrtc_12_8", cache_root=tmp_path / portable)

    src = 'extern "C" __global__ void parakeet_kernel(float* x) { x[0] = 1.0f; }'
    bin_port = drv._compile_nvrtc_binary(src, arch_accelerated=False)
    bin_acc = drv._compile_nvrtc_binary(src, arch_accelerated=True)

    # Portable and accelerated binaries compile to distinct targets and never collide in cache
    assert bin_port == f"CUBIN:{portable}".encode()
    assert bin_acc == f"CUBIN:{accel}".encode()
    assert len(recorded_opts) == 2
    assert f"--gpu-architecture={portable}" in recorded_opts[0]
    assert f"--gpu-architecture={accel}" in recorded_opts[1]

    # Re-compiling hits each separate cache entry without calling NVRTC again
    assert drv._compile_nvrtc_binary(src, arch_accelerated=False) == bin_port
    assert drv._compile_nvrtc_binary(src, arch_accelerated=True) == bin_acc
    assert len(recorded_opts) == 2
    assert drv._binary_cache.hits == 2

  # Older NVRTC that rejects sm_100a / sm_100 / sm_90 falls back gracefully to compute_80 PTX
  fb_opts: list[list[str]] = []

  class _OlderNVRTC:
    def createProgram(self, code, name, headers, include_names):
      return code

    def compileProgram(self, prog, opts):
      fb_opts.append(list(opts))
      arch = next((o.split("=", 1)[1] for o in opts if o.startswith("--gpu-architecture=")), "")
      if arch != "compute_80":
        raise RuntimeError(f"NVRTC_ERROR_INVALID_OPTION: unsupported arch {arch}")

    def getCUBIN(self, prog):
      raise AssertionError("should have fallen back to PTX")

    def getPTX(self, prog):
      return b".version 7.8\n.target sm_80\n"

    def destroyProgram(self, prog):
      pass

  drv_fb = object.__new__(CuPyDriver)
  drv_fb.profile = TargetProfile.for_cuda_arch((10, 0))
  drv_fb.cp = SimpleNamespace(cuda=SimpleNamespace(nvrtc=_OlderNVRTC()))
  drv_fb._binary_cache = _CudaBinaryCache("sm_100", "nvrtc_11_8", cache_root=tmp_path / "older_nvrtc")
  out = drv_fb._compile_nvrtc_binary('extern "C" __global__ void parakeet_kernel() {}', arch_accelerated=True)
  assert out == b".version 7.8\n.target sm_80\n"
  tried_arches = [o[0].split("=", 1)[1] for o in fb_opts]
  assert tried_arches[0] == "sm_100a"
  assert "compute_100a" in tried_arches
  assert "compute_90" in tried_arches
  assert "sm_90" not in tried_arches
  assert "sm_80" not in tried_arches
  assert tried_arches[-1] == "compute_80"


def test_nvcc_arch_accelerated_flag_and_cache_isolation(tmp_path, monkeypatch):
  invocations: list[list[str]] = []

  def _fake_run(cmd, capture_output=True, text=True, timeout=180, check=False):
    invocations.append(list(cmd))
    arch = next(a.split("=", 1)[1] for a in cmd if a.startswith("-arch="))
    out_path = cmd[cmd.index("-o") + 1]
    with open(out_path, "wb") as f:
      f.write(f"NVCC_CUBIN:{arch}".encode())
    return subprocess.CompletedProcess(cmd, 0, "", "")

  monkeypatch.setattr(subprocess, "run", _fake_run)

  drv = object.__new__(CuPyDriver)
  drv.profile = TargetProfile.for_cuda_arch((9, 0))
  drv._nvcc_path = "/usr/local/cuda/bin/nvcc"
  drv._nvcc_cache = _CudaBinaryCache("sm_90", "nvcc_12_8", cache_root=tmp_path)

  src = 'extern "C" __global__ void parakeet_kernel(float* x) { x[0] = 2.0f; }'
  b_port = drv._compile_nvcc_binary(src, arch_accelerated=False)
  b_acc = drv._compile_nvcc_binary(src, arch_accelerated=True)
  assert b_port == b"NVCC_CUBIN:sm_90"
  assert b_acc == b"NVCC_CUBIN:sm_90a"
  assert len(invocations) == 2
  assert "-arch=sm_90" in invocations[0]
  assert "-arch=sm_90a" in invocations[1]

  # Both cache entries hit cleanly without colliding
  assert drv._compile_nvcc_binary(src, arch_accelerated=False) == b_port
  assert drv._compile_nvcc_binary(src, arch_accelerated=True) == b_acc
  assert len(invocations) == 2


def test_compile_module_separates_arch_accelerated_chunks():
  calls: list[tuple[str, bool, bool]] = []
  drv = object.__new__(CuPyDriver)
  drv.profile = TargetProfile.for_cuda_arch((9, 0))
  drv.cp = SimpleNamespace(
    cuda=SimpleNamespace(
      runtime=SimpleNamespace(getDevice=lambda: 0),
      Device=nullcontext,
    )
  )
  drv._cache_lock = threading.Lock()
  drv._compiled_cache = {}
  drv._ptx_arch = "sm_90a"
  drv._ptx_version = "8.4"
  drv._effective_compiler = lambda: "nvrtc"
  drv.ptx_compiled_count = drv.nvrtc_compiled_count = drv.nvcc_compiled_count = 0

  def _fake_nvrtc(code, *, approx_math=False, arch_accelerated=False):
    calls.append((code, approx_math, arch_accelerated))
    return (code, arch_accelerated)

  drv._compile_nvrtc_binary = _fake_nvrtc
  drv._load_binary_module = lambda pair: SimpleNamespace(get_function=lambda name: (name, pair[1]))

  src_a = cuda_mod.PRELUDE + '\nextern "C" __global__ void parakeet_kernel(float* x) { x[0] = 1.0f; }'
  src_b = cuda_mod.PRELUDE + '\nextern "C" __global__ void parakeet_kernel(float* x) { x[0] = 2.0f; }'
  p_port = KernelPlan(loop=None, source=src_a, scalars=[], bufs=[], errors=[], written=set(), extra={})
  p_acc = KernelPlan(
    loop=None, source=src_b, scalars=[], bufs=[], errors=[], written=set(), extra={"arch_accelerated": True}
  )

  drv.compile_module([p_port, p_acc])
  assert p_port.compiled == ("parakeet_kernel", False)
  assert p_acc.compiled == ("parakeet_kernel", True)
  assert len(calls) == 2
  assert {aa for _, _, aa in calls} == {False, True}


# ---------------------------------------------------------------------------
# Direct PTX targeting & verification for sm_80, sm_90a, sm_100a
# ---------------------------------------------------------------------------


def test_ptx_arch_helpers_bundle_and_verifier():
  assert default_ptx_version_for_arch("sm_70") == "7.8"
  assert default_ptx_version_for_arch("sm_75") == "7.8"
  assert default_ptx_version_for_arch("sm_80") == "7.8"
  assert default_ptx_version_for_arch("sm_86") == "7.8"
  assert default_ptx_version_for_arch("sm_89") == "7.8"
  assert default_ptx_version_for_arch("sm_90") == "8.4"
  assert default_ptx_version_for_arch("sm_90a") == "8.4"
  assert default_ptx_version_for_arch("sm_100") == "8.7"
  assert default_ptx_version_for_arch("sm_100a") == "8.7"

  for arch in ("sm_80", "sm_89", "sm_90", "sm_90a", "sm_100", "sm_100a"):
    assert _arch_supports_bf16_cvt(arch) is True
    assert _arch_supports_tanh_approx(arch) is True
  assert _arch_supports_bf16_cvt("sm_75") is False
  assert _arch_supports_tanh_approx("sm_75") is True
  assert _arch_supports_tanh_approx("sm_70") is False

  body = """\
.visible .entry parakeet_modern(
  .param .u64 p_in,
  .param .u64 p_out
)
{
  .reg .b16 %h0;
  .reg .b64 %rd0, %rd1;
  .reg .f32 %f0, %f1;
  ld.param.u64 %rd0, [p_in];
  ld.param.u64 %rd1, [p_out];
  ld.global.f32 %f0, [%rd0];
  tanh.approx.f32 %f1, %f0;
  cvt.rn.bf16.f32 %h0, %f1;
  st.global.u16 [%rd1], %h0;
  ret;
}"""

  for arch, exp_ver in (("sm_80", "7.8"), ("sm_90a", "8.4"), ("sm_100a", "8.7")):
    ptx = bundle_ptx_module([body], arch=arch)
    assert ptx.startswith(f".version {exp_ver}\n.target {arch}\n.address_size 64\n")
    verify_ptx(ptx)

  # Explicit version override
  ptx_override = bundle_ptx_module([body], arch="sm_90a", version="8.5")
  assert ptx_override.startswith(".version 8.5\n.target sm_90a\n.address_size 64\n")
  verify_ptx(ptx_override)

  # Version/target mismatches rejected by ptx_check / verify_ptx
  bad_90a = bundle_ptx_module([body], arch="sm_90a", version="7.8")
  assert any("requires .version 8.0" in e for e in ptx_check(bad_90a))
  with pytest.raises(PtxCheckError):
    verify_ptx(bad_90a)

  bad_100a = bundle_ptx_module([body], arch="sm_100a", version="8.4")
  assert any("requires .version 8.6" in e for e in ptx_check(bad_100a))
  with pytest.raises(PtxCheckError):
    verify_ptx(bad_100a)

  # Target-specific PTX version boundaries (with and without 'a' suffix) shared across
  # TargetProfile.for_cuda_arch, default_ptx_version_for_arch, bundle_ptx_module, and ptx_check.
  minimal_entry = ".visible .entry parakeet_min()\n{\n  ret;\n}"
  boundary_cases = [
    ((9, 0), "sm_90", "7.8", "7.7", "8.4"),
    ((9, 0), "sm_90a", "8.0", "7.8", "8.4"),
    ((10, 0), "sm_100", "8.6", "8.5", "8.7"),
    ((10, 0), "sm_100a", "8.6", "8.5", "8.7"),
    ((10, 3), "sm_103", "8.8", "8.7", "8.8"),
    ((10, 3), "sm_103a", "8.8", "8.6", "8.8"),
    ((11, 0), "sm_110", "9.0", "8.8", "9.0"),
    ((11, 0), "sm_110a", "9.0", "8.8", "9.0"),
    ((12, 0), "sm_120", "8.7", "8.6", "8.7"),
    ((12, 0), "sm_120a", "8.7", "8.6", "8.7"),
    ((12, 1), "sm_121", "8.8", "8.7", "8.8"),
    ((12, 1), "sm_121a", "8.8", "8.7", "8.8"),
  ]
  for cc, arch, min_v, bad_v, def_v in boundary_cases:
    assert default_ptx_version_for_arch(arch) == def_v
    if arch.endswith("a"):
      prof = TargetProfile.for_cuda_arch(cc)
      assert prof.ptx_target == arch
      assert prof.ptx_version == def_v
    bundled = bundle_ptx_module([minimal_entry], arch=arch)
    assert bundled.startswith(f".version {def_v}\n.target {arch}\n.address_size 64\n")
    verify_ptx(bundled)
    verify_ptx(bundle_ptx_module([minimal_entry], arch=arch, version=min_v))
    errs = ptx_check(bundle_ptx_module([minimal_entry], arch=arch, version=bad_v))
    assert any(f"requires .version {min_v}" in e for e in errs), (arch, bad_v, errs)


# ---------------------------------------------------------------------------
# End-to-end PARAKEET_CUDA_SIMULATE=1 execution + PTX verification
# ---------------------------------------------------------------------------


@_SKIP_WIN32_SIM
@_SKIP_NON_POSIX
def test_cuda_simulate_end_to_end_profile_and_modern_ptx(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.api import _backends

  cuda_mod.CudaDevice._instance = None
  _backends.pop("cuda", None)
  try:
    prof = par.target_profile("cuda")
    assert prof.kind == "cuda"
    assert prof.compute_capability == (8, 0)
    assert prof.optin_shared_mem_bytes == 163 * 1024
    assert prof.effective_shared_mem_bytes(optin=True) == 163 * 1024
    assert prof.effective_shared_mem_bytes(optin=False) == 48 * 1024
    assert prof.async_copy_kind == "cp_async"
    assert prof.barrier_kind == "cp_async_group"
    assert prof.ptx_version == "7.8"
    assert prof.ptx_target == "sm_80"
    assert prof.nvrtc_arch(accelerated=False) == "sm_80"
    assert prof.matrix_unit is not None and prof.matrix_unit.kind == "wmma"
    assert len(prof.matrix_units) >= 2

    @par.jit(backend="cuda")
    def fused_silu_sum(x, y):
      z = x * (np.float32(1.0) / (np.float32(1.0) + np.exp(-x))) + y
      return z, np.sum(z)

    rng = np.random.default_rng(726)
    x = rng.standard_normal(2048).astype(np.float32)
    y = rng.standard_normal(2048).astype(np.float32)

    with par.options(device_threshold=1, device_fallback="error"):
      z_got, s_got = fused_silu_sum(x, y)
      z_ref = x * (np.float32(1.0) / (np.float32(1.0) + np.exp(-x))) + y
      np.testing.assert_allclose(z_got, z_ref, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(s_got, np.sum(z_ref), rtol=1e-4, atol=1e-4)

      spec = fused_silu_sum.specialize(x, y)
      plans = [k.device for k in spec.module.kernels if k.device is not None]
      assert plans
      for arch, exp_ver in (("sm_80", "7.8"), ("sm_90a", "8.4"), ("sm_100a", "8.7")):
        emitted = [emit_ptx_kernel(p, arch=arch) for p in plans]
        assert any(t is not None for t in emitted)
        for ptx in emitted:
          if ptx is not None:
            assert ptx.startswith(f".version {exp_ver}\n.target {arch}\n.address_size 64\n")
            verify_ptx(ptx)
  finally:
    cuda_mod.CudaDevice._instance = None
    _backends.pop("cuda", None)


def test_consumer_blackwell_sm120_profile_capabilities():
  p120 = TargetProfile.for_cuda_arch((12, 0))
  assert p120.compute_capability == (12, 0)
  assert p120.optin_shared_mem_bytes == 99 * 1024
  assert p120.tmem_bytes == 0
  assert p120.tmem_columns == 0
  assert p120.tmem_min_alloc_cols == 0
  assert p120.max_cluster_size == 1
  assert p120.has_dsmem is False
  assert p120.supports_setmaxnreg is False
  assert p120.async_copy_kind == "tma"
  assert p120.barrier_kind == "mbarrier"
  assert p120.supports_tma_store is True
  assert p120.supports_stmatrix is True
  assert p120.scheduler_kind == "persistent_atomic"
  assert p120.ptx_version == "8.7"
  assert p120.ptx_target == "sm_120a"
  kinds = {u.kind for u in p120.matrix_units}
  assert kinds == {"wmma"}
  assert all("float64" not in u.input_dtypes for u in p120.matrix_units)


def test_nvcc_cross_major_fallback_uses_ptx_only(tmp_path, monkeypatch):
  invocations: list[list[str]] = []

  def _fake_run(cmd, capture_output=True, text=True, timeout=180, check=False):
    invocations.append(list(cmd))
    arch = next(a.split("=", 1)[1] for a in cmd if a.startswith("-arch="))
    if arch != "compute_80":
      return subprocess.CompletedProcess(cmd, 1, "", f"nvcc fatal: unsupported gpu-architecture {arch}")
    out_path = cmd[cmd.index("-o") + 1]
    with open(out_path, "wb") as f:
      f.write(b".version 7.8\n.target sm_80\n")
    return subprocess.CompletedProcess(cmd, 0, "", "")

  monkeypatch.setattr(subprocess, "run", _fake_run)
  drv = object.__new__(CuPyDriver)
  drv.profile = TargetProfile.for_cuda_arch((10, 0))
  drv._nvcc_path = "/usr/local/cuda/bin/nvcc"
  drv._nvcc_cache = _CudaBinaryCache("sm_100", "nvcc_11_8", cache_root=tmp_path)

  out = drv._compile_nvcc_binary('extern "C" __global__ void parakeet_kernel() {}', arch_accelerated=True)
  assert out == b".version 7.8\n.target sm_80\n\x00"
  # Same-major attempts use --cubin, cross-major fallbacks must use --ptx compute_XX
  modes_arches = [(c[1], next(a.split("=", 1)[1] for a in c if a.startswith("-arch="))) for c in invocations]
  assert modes_arches == [
    ("--cubin", "sm_100a"),
    ("--cubin", "sm_100"),
    ("--ptx", "compute_90"),
    ("--ptx", "compute_80"),
  ]


def test_ptx_fallback_intermediate_versions_and_non_arch_error_preservation():
  fb100 = CuPyDriver._ptx_fallback_targets("sm_100a", "8.7")
  assert ("sm_100a", "8.6") in fb100
  assert fb100.index(("sm_100a", "8.6")) < fb100.index(("sm_100", "8.7"))
  assert ("sm_100", "8.6") in fb100
  assert ("sm_90", "8.0") in fb100
  assert ("sm_80", "7.5") in fb100
  assert ("sm_80", "7.0") in fb100

  fb90 = CuPyDriver._ptx_fallback_targets("sm_90a", "8.4")
  assert ("sm_90a", "8.0") in fb90
  assert fb90.index(("sm_90a", "8.0")) < fb90.index(("sm_90", "8.4"))

  # Consumer Blackwell sm_120 requires PTX >= 8.7; Blackwell Ultra sm_103 requires PTX >= 8.8
  fb120 = CuPyDriver._ptx_fallback_targets("sm_120a", "8.7")
  assert ("sm_120", "8.6") not in fb120
  assert ("sm_120", "8.7") in fb120

  fb103 = CuPyDriver._ptx_fallback_targets("sm_103a", "8.8")
  assert ("sm_103", "8.6") not in fb103
  assert TargetProfile.for_cuda_arch((10, 3)).ptx_version == "8.8"
  assert default_ptx_version_for_arch("sm_103a") == "8.8"

  # Non-arch load error should NOT permanently downgrade _ptx_arch/_ptx_version
  drv = object.__new__(CuPyDriver)
  drv._cache_lock = threading.Lock()
  drv._ptx_arch = "sm_100a"
  drv._ptx_version = "8.7"
  drv._load_binary_module = lambda _b: (_ for _ in ()).throw(RuntimeError("CUDA_ERROR_OUT_OF_MEMORY"))
  noop_body = ".visible .entry parakeet_noop()\n{\n  ret;\n}"
  assert drv._load_ptx_entries([noop_body], ["parakeet_noop"]) is None
  assert drv._ptx_arch == "sm_100a"
  assert drv._ptx_version == "8.7"


def test_gpu_static_audits_pass_and_catch_defects():
  from parakeet.backends.gpu_static_audit import (
    _check_cuda_arch_guard_window,
    _check_predicated_asm_outputs,
    audit_gpu_backends,
  )

  assert audit_gpu_backends() == []

  # Negative probes: verify the static checks catch the exact Hopper/Blackwell bug classes
  bad_clc_asm = 'asm volatile("@%0 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b128 %1, %2;" : "=r"(ok), "=r"(cx) : "r"(a));'
  assert _check_predicated_asm_outputs(bad_clc_asm, "probe.py")

  good_clc_asm = 'asm volatile("mov.u32 %1, 0; @%0 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b128 %1, %2;" : "=r"(ok), "=r"(cx) : "r"(a));'
  assert _check_predicated_asm_outputs(good_clc_asm, "probe.py") == []

  bad_wgmma = '#if __CUDA_ARCH__ >= 900\nasm volatile("wgmma.mma_async.sync.aligned ...");\n#endif\n'
  assert _check_cuda_arch_guard_window(bad_wgmma, r"\bwgmma\.mma_async\b", 1000, "wgmma.mma_async", "probe.py")

  good_wgmma = (
    '#if __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000\nasm volatile("wgmma.mma_async.sync.aligned ...");\n#endif\n'
  )
  assert _check_cuda_arch_guard_window(good_wgmma, r"\bwgmma\.mma_async\b", 1000, "wgmma.mma_async", "probe.py") == []

  bad_tcgen05 = '#if __CUDA_ARCH__ >= 1000\nasm volatile("tcgen05.mma.cta_group::1 ...");\n#endif\n'
  assert _check_cuda_arch_guard_window(bad_tcgen05, r"\btcgen05\.", 1200, "tcgen05", "probe.py")

  good_tcgen05 = (
    '#if __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200\nasm volatile("tcgen05.mma.cta_group::1 ...");\n#endif\n'
  )
  assert _check_cuda_arch_guard_window(good_tcgen05, r"\btcgen05\.", 1200, "tcgen05", "probe.py") == []
