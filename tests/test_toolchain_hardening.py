"""Tests for toolchain hardening and reusable C bridge loading (#873-#877)."""

from __future__ import annotations

import ctypes
import errno
import platform
import sys
from pathlib import Path

import pytest

import parakeet as par
from parakeet.backends import cuda_rt, host_plan_exec, runtime_c, toolchain
from parakeet.errors import BackendUnavailable, CCompilerError

_EXPORT_PREAMBLE = """
#ifdef _WIN32
#define TEST_EXPORT __declspec(dllexport)
#else
#define TEST_EXPORT __attribute__((visibility("default")))
#endif
"""


def _reset_toolchain_caches() -> None:
  for fn in (
    toolchain._probe_compiler,
    toolchain._toolchain,
    toolchain._resolve_native_cpu_isa,
    toolchain._os_cpu_isa_fingerprint,
  ):
    if hasattr(fn, "cache_clear"):
      fn.cache_clear()
  with toolchain._lock:
    toolchain._noexec_dirs.clear()
    toolchain._c_bridges.clear()


# ---------------------------------------------------------------------------
# #873: Darwin explicit -arch <platform.machine()>
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS native toolchain check")
def test_darwin_clang_includes_explicit_arch_flag():
  tc = toolchain.get_toolchain()
  if tc.kind != "clang":
    pytest.skip("active macOS compiler is not clang")
  machine = platform.machine().lower()
  assert machine in ("arm64", "x86_64")
  idx = tc.flags.index("-arch")
  assert tc.flags[idx + 1] == machine


def test_darwin_arch_flags_and_rosetta_native_probe_simulated(tmp_path, monkeypatch):
  """Simulated macOS clang emits ('-arch', machine), drops -march=native if rejected
  under Rosetta 2, and produces distinct cache digests for arm64 vs x86_64 (#873)."""
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  monkeypatch.setattr(sys, "platform", "darwin")
  monkeypatch.setattr(toolchain.shutil, "which", lambda name: "/usr/bin/clang" if name == "clang" else None)
  monkeypatch.setattr(toolchain, "_identify", lambda path: ("clang", "Apple clang version 16.0.0"))
  monkeypatch.setattr(toolchain, "_resolve_native_cpu_isa", lambda cc, kind, flags: f"isa:{':'.join(flags)}")

  def fake_accepts(cc, kind, flags):
    # Simulate Apple Silicon clang: rejects -arch x86_64 -march=native (Rosetta 2)
    if "-arch" in flags and "x86_64" in flags and "-march=native" in flags:
      return False
    return True

  monkeypatch.setattr(toolchain, "_accepts", fake_accepts)
  try:
    _reset_toolchain_caches()
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    tc_arm = toolchain._toolchain("clang", 3, False, ())
    assert "-arch" in tc_arm.flags
    assert tc_arm.flags[tc_arm.flags.index("-arch") + 1] == "arm64"
    assert "-mcpu=native" in tc_arm.flags
    fp_arm = toolchain.toolchain_fingerprint(tc_arm)

    _reset_toolchain_caches()
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    tc_x86 = toolchain._toolchain("clang", 3, False, ())
    assert "-arch" in tc_x86.flags
    assert tc_x86.flags[tc_x86.flags.index("-arch") + 1] == "x86_64"
    assert "-march=native" not in tc_x86.flags  # Rosetta 2 fallback omits rejected -march=native
    fp_x86 = toolchain.toolchain_fingerprint(tc_x86)

    assert fp_arm != fp_x86

    # Explicit user -arch in cflags is not duplicated.
    tc_custom = toolchain._toolchain("clang", 3, False, ("-arch", "arm64"))
    assert tc_custom.flags.count("-arch") == 1
  finally:
    _reset_toolchain_caches()


# ---------------------------------------------------------------------------
# #874: noexec cache detection, fallback retry, and BackendUnavailable
# ---------------------------------------------------------------------------


def test_load_recovers_from_noexec_mount_via_fallback_dir(tmp_path, monkeypatch):
  noexec_root = tmp_path / "noexec_mount"
  exec_root = tmp_path / "exec_mount"
  noexec_root.mkdir()
  exec_root.mkdir()

  monkeypatch.setattr(par.config, "cache_dir", str(noexec_root))
  monkeypatch.setattr(toolchain, "_candidate_cache_dirs", lambda: [noexec_root, exec_root])
  monkeypatch.setattr(toolchain, "_is_mount_noexec", lambda p: False)
  _reset_toolchain_caches()
  try:
    src = _EXPORT_PREAMBLE + "\nTEST_EXPORT int parakeet_noexec_ok(void) { return 73; }\n"
    so_path = toolchain.compile_shared(src, tag="noexec_test")
    assert noexec_root in so_path.parents

    orig_cdll = ctypes.CDLL
    noexec_resolved = noexec_root.resolve()
    attempted: list[Path] = []

    def fake_cdll(path_str, *args, **kwargs):
      p = Path(path_str).resolve()
      attempted.append(p)
      if p == noexec_resolved or noexec_resolved in p.parents:
        raise OSError(errno.EPERM, "failed to map segment from shared object: Operation not permitted")
      return orig_cdll(path_str, *args, **kwargs)

    monkeypatch.setattr(toolchain.ctypes, "CDLL", fake_cdll)
    lib = toolchain.load(so_path)
    lib.parakeet_noexec_ok.restype = ctypes.c_int
    assert lib.parakeet_noexec_ok() == 73
    assert len(attempted) == 2
    assert exec_root.resolve() in attempted[1].parents
    # Subsequent cache_dir() automatically skips the known-noexec root.
    assert toolchain.cache_dir().resolve() == exec_root.resolve()
  finally:
    _reset_toolchain_caches()


def test_load_raises_backend_unavailable_when_all_mounts_noexec(tmp_path, monkeypatch):
  mount_a = tmp_path / "noexec_a"
  mount_b = tmp_path / "noexec_b"
  mount_a.mkdir()
  mount_b.mkdir()

  monkeypatch.setattr(par.config, "cache_dir", str(mount_a))
  monkeypatch.setattr(toolchain, "_candidate_cache_dirs", lambda: [mount_a, mount_b])
  monkeypatch.setattr(toolchain, "_is_mount_noexec", lambda p: False)
  _reset_toolchain_caches()
  try:
    src = _EXPORT_PREAMBLE + "\nTEST_EXPORT int parakeet_noexec_fail(void) { return 1; }\n"
    so_path = toolchain.compile_shared(src, tag="noexec_all_fail")

    def always_noexec(path_str, *args, **kwargs):
      raise PermissionError(errno.EPERM, "failed to map segment from shared object: Operation not permitted")

    monkeypatch.setattr(toolchain.ctypes, "CDLL", always_noexec)
    with pytest.raises(BackendUnavailable) as excinfo:
      toolchain.load(so_path)
    msg = str(excinfo.value)
    assert "PARAKEET_CACHE_DIR" in msg
    assert "backend='python'" in msg
  finally:
    _reset_toolchain_caches()


def test_load_preserves_c_compiler_error_for_non_noexec_dlopen_errors(tmp_path, monkeypatch):
  fake_so = tmp_path / "missing_dep.so"
  fake_so.write_bytes(b"not-a-library")

  def missing_dep(path_str, *args, **kwargs):
    raise OSError("libnonexistent.so.99: cannot open shared object file: No such file or directory")

  monkeypatch.setattr(toolchain.ctypes, "CDLL", missing_dep)
  with pytest.raises(CCompilerError, match="could not load compiled module"):
    toolchain.load(fake_so)


def test_cache_dir_proactively_skips_st_noexec_mount(tmp_path, monkeypatch):
  noexec_root = tmp_path / "st_noexec"
  exec_root = tmp_path / "st_exec"
  noexec_root.mkdir()
  exec_root.mkdir()

  monkeypatch.setattr(toolchain, "_candidate_cache_dirs", lambda: [noexec_root, exec_root])
  monkeypatch.setattr(toolchain, "_is_mount_noexec", lambda p: p.resolve() == noexec_root.resolve())
  _reset_toolchain_caches()
  try:
    assert toolchain.cache_dir().resolve() == exec_root.resolve()
  finally:
    _reset_toolchain_caches()


# ---------------------------------------------------------------------------
# #875: compile_shared(..., cache_key=...)
# ---------------------------------------------------------------------------


def test_compile_shared_cache_key_isolates_identical_sources(tmp_path, monkeypatch):
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  src = _EXPORT_PREAMBLE + "\nTEST_EXPORT int parakeet_ck_fn(void) { return 11; }\n"
  p1 = toolchain.compile_shared(src, tag="ck", cache_key="hdr=1.0")
  p2 = toolchain.compile_shared(src, tag="ck", cache_key="hdr=2.0")
  p1_again = toolchain.compile_shared(src, tag="ck", cache_key="hdr=1.0")
  assert p1 != p2
  assert p1 == p1_again
  assert p1.is_file() and p2.is_file()
  assert toolchain.load(p1).parakeet_ck_fn() == 11
  assert toolchain.load(p2).parakeet_ck_fn() == 11


# ---------------------------------------------------------------------------
# #876: CPU ISA, platform, machine, libc in toolchain_fingerprint & portable mode
# ---------------------------------------------------------------------------


def test_toolchain_fingerprint_and_cache_paths_distinguish_cpu_isa_arch_and_libc(tmp_path, monkeypatch):
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  real_tc = toolchain.get_toolchain()
  native_tc = toolchain.Toolchain(
    cc=real_tc.cc,
    kind=real_tc.kind,
    version=real_tc.version,
    flags=tuple(f for f in real_tc.flags if f not in ("-march=native", "-mcpu=native")) + ("-march=native",),
  )

  # 1. Different resolved native CPU ISAs (e.g. AVX2 vs AVX-512 on shared NFS HPC cache)
  monkeypatch.setattr(toolchain, "_resolve_native_cpu_isa", lambda cc, kind, flags: "isa:avx2_node")
  fp_avx2 = toolchain.toolchain_fingerprint(native_tc)
  wkey_avx2 = toolchain._worker_tc_key(native_tc)
  hpe_avx2 = host_plan_exec._executor_cache_key(native_tc)

  monkeypatch.setattr(toolchain, "_resolve_native_cpu_isa", lambda cc, kind, flags: "isa:avx512_node")
  fp_avx512 = toolchain.toolchain_fingerprint(native_tc)
  wkey_avx512 = toolchain._worker_tc_key(native_tc)
  hpe_avx512 = host_plan_exec._executor_cache_key(native_tc)

  assert fp_avx2 != fp_avx512
  assert wkey_avx2 != wkey_avx512
  assert hpe_avx2 != hpe_avx512

  # PCH and support objects also isolate across distinct resolved ISAs.
  if real_tc.kind in ("gcc", "clang") and any(f in ("-march=native", "-mcpu=native") for f in real_tc.flags):
    monkeypatch.setattr(toolchain, "_resolve_native_cpu_isa", lambda cc, kind, flags: "isa:pch_node_a")
    pch_a = toolchain._get_prelude_pch(real_tc, "typedef int parakeet_pch_test_t;\n")
    monkeypatch.setattr(toolchain, "_resolve_native_cpu_isa", lambda cc, kind, flags: "isa:pch_node_b")
    pch_b = toolchain._get_prelude_pch(real_tc, "typedef int parakeet_pch_test_t;\n")
    assert pch_a is not None and pch_b is not None
    assert pch_a != pch_b
    _ = runtime_c.PRELUDE

  # compile_shared must produce distinct cached paths when resolved ISA differs
  # (even with identical source, tc.cc, tc.version, and literal "-march=native").
  src = _EXPORT_PREAMBLE + "\nTEST_EXPORT int parakeet_isa_fn(void) { return 5; }\n"
  if any(f in ("-march=native", "-mcpu=native") for f in real_tc.flags):
    monkeypatch.setattr(toolchain, "_resolve_native_cpu_isa", lambda cc, kind, flags: "isa:node_a")
    p_a = toolchain.compile_shared(src, tag="isa_iso")
    monkeypatch.setattr(toolchain, "_resolve_native_cpu_isa", lambda cc, kind, flags: "isa:node_b")
    p_b = toolchain.compile_shared(src, tag="isa_iso")
    assert p_a != p_b
    assert p_a.is_file() and p_b.is_file()

  # 2. Different sys.platform, platform.machine(), and libc versions
  monkeypatch.setattr(toolchain, "_resolve_native_cpu_isa", lambda cc, kind, flags: "isa:same")
  monkeypatch.setattr(sys, "platform", "linux")
  monkeypatch.setattr(platform, "machine", lambda: "x86_64")
  monkeypatch.setattr(toolchain, "_host_libc_ver", lambda: ("glibc", "2.35"))
  fp_linux_235 = toolchain.toolchain_fingerprint(native_tc)

  monkeypatch.setattr(toolchain, "_host_libc_ver", lambda: ("glibc", "2.39"))
  fp_linux_239 = toolchain.toolchain_fingerprint(native_tc)

  monkeypatch.setattr(toolchain, "_host_libc_ver", lambda: ("musl", ""))
  fp_linux_musl = toolchain.toolchain_fingerprint(native_tc)

  monkeypatch.setattr(platform, "machine", lambda: "aarch64")
  fp_linux_arm = toolchain.toolchain_fingerprint(native_tc)

  monkeypatch.setattr(sys, "platform", "darwin")
  monkeypatch.setattr(toolchain, "_host_libc_ver", lambda: ("", ""))
  fp_darwin_arm = toolchain.toolchain_fingerprint(native_tc)

  assert len({fp_linux_235, fp_linux_239, fp_linux_musl, fp_linux_arm, fp_darwin_arm}) == 5


def test_portable_config_omits_native_arch_flag_and_shares_fingerprint_across_isas(monkeypatch):
  tc_default = toolchain.get_toolchain()
  with par.options(portable=True):
    tc_portable = toolchain.get_toolchain()
    assert "-march=native" not in tc_portable.flags
    assert "-mcpu=native" not in tc_portable.flags

    # Portable builds do not depend on local native CPU ISA probe.
    monkeypatch.setattr(toolchain, "_resolve_native_cpu_isa", lambda cc, kind, flags: "isa:node_a")
    fp_a = toolchain.toolchain_fingerprint(tc_portable)
    monkeypatch.setattr(toolchain, "_resolve_native_cpu_isa", lambda cc, kind, flags: "isa:node_b")
    fp_b = toolchain.toolchain_fingerprint(tc_portable)
    assert fp_a == fp_b

  if any(f in ("-march=native", "-mcpu=native") for f in tc_default.flags):
    assert tc_default.flags != tc_portable.flags


def test_real_native_cpu_isa_probe_is_deterministic():
  tc = toolchain.get_toolchain()
  if tc.kind not in ("gcc", "clang"):
    pytest.skip("native ISA macro probe applies to gcc/clang")
  probe_flags = toolchain._extract_native_probe_flags(tc.flags)
  if not probe_flags:
    pytest.skip("no native arch flag active on this host")
  toolchain._resolve_native_cpu_isa.cache_clear()
  isa1 = toolchain._resolve_native_cpu_isa(tc.cc, tc.kind, probe_flags)
  toolchain._resolve_native_cpu_isa.cache_clear()
  isa2 = toolchain._resolve_native_cpu_isa(tc.cc, tc.kind, probe_flags)
  assert isa1 == isa2
  assert isa1.startswith("isa:") and len(isa1) == len("isa:") + 16


# ---------------------------------------------------------------------------
# #877: toolchain.load_c_bridge and cuda_rt._load_cublas_lt migration
# ---------------------------------------------------------------------------


def test_load_c_bridge_compile_cache_invalidation_and_error_translation(tmp_path, monkeypatch):
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  _reset_toolchain_caches()
  try:
    inc_dir = tmp_path / "include"
    inc_dir.mkdir()
    hdr = inc_dir / "bridge_val.h"
    hdr.write_text("#define BRIDGE_MAGIC 101\n", encoding="utf-8")

    c_file = tmp_path / "mini_bridge.c"
    c_file.write_text(
      _EXPORT_PREAMBLE
      + '#include "bridge_val.h"\n'
      + "TEST_EXPORT int mini_bridge_value(int x) { return x + BRIDGE_MAGIC; }\n",
      encoding="utf-8",
    )

    load_calls = 0
    orig_load = toolchain.load

    def spy_load(path: Path):
      nonlocal load_calls
      load_calls += 1
      return orig_load(path)

    monkeypatch.setattr(toolchain, "load", spy_load)

    # First call compiles into core/ and loads the shared library.
    lib1 = toolchain.load_c_bridge(
      c_file,
      tag="mini_bridge",
      include_dirs=(inc_dir,),
      required_headers=("bridge_val.h",),
      cache_key="v1",
    )
    lib1.mini_bridge_value.argtypes = [ctypes.c_int]
    lib1.mini_bridge_value.restype = ctypes.c_int
    assert lib1.mini_bridge_value(5) == 106
    assert load_calls == 1
    core_artifacts = list((tmp_path / "core").glob("parakeet_mini_bridge_*"))
    assert len(core_artifacts) == 1

    # Second identical call hits in-memory CDLL cache without calling dlopen again.
    lib2 = toolchain.load_c_bridge(
      c_file,
      tag="mini_bridge",
      include_dirs=(inc_dir,),
      required_headers=("bridge_val.h",),
      cache_key="v1",
    )
    assert lib2 is lib1
    assert load_calls == 1

    # Default par.clear_cache() preserves core/ C bridges.
    par.clear_cache()
    assert core_artifacts[0].exists()

    # Header update + new cache_key recompiles and loads the updated value.
    hdr.write_text("#define BRIDGE_MAGIC 202\n", encoding="utf-8")
    lib3 = toolchain.load_c_bridge(
      c_file,
      tag="mini_bridge",
      include_dirs=(inc_dir,),
      required_headers=("bridge_val.h",),
      cache_key="v2",
    )
    lib3.mini_bridge_value.argtypes = [ctypes.c_int]
    lib3.mini_bridge_value.restype = ctypes.c_int
    assert lib3 is not lib1
    assert lib3.mini_bridge_value(5) == 207
    assert load_calls == 2

    # Missing required header raises BackendUnavailable.
    with pytest.raises(BackendUnavailable, match="missing_hdr.h"):
      toolchain.load_c_bridge(c_file, tag="mini_bridge", include_dirs=(inc_dir,), required_headers=("missing_hdr.h",))

    # Missing C source raises BackendUnavailable.
    with pytest.raises(BackendUnavailable, match="not found"):
      toolchain.load_c_bridge(tmp_path / "does_not_exist.c", tag="missing_src")

    # Broken C bridge source translates CCompilerError -> BackendUnavailable.
    broken_c = tmp_path / "broken_bridge.c"
    broken_c.write_text("int broken(void) { this_will_not_compile; }\n", encoding="utf-8")
    with pytest.raises(BackendUnavailable, match="could not compile C bridge"):
      toolchain.load_c_bridge(broken_c, tag="broken_bridge")

    # Missing C compiler translates cleanly to BackendUnavailable.
    monkeypatch.setattr(toolchain, "get_toolchain", lambda: (_ for _ in ()).throw(BackendUnavailable("no cc")))
    with pytest.raises(BackendUnavailable, match="no cc"):
      toolchain.load_c_bridge(c_file, tag="mini_bridge", include_dirs=(inc_dir,), cache_key="v3")
  finally:
    _reset_toolchain_caches()


def test_load_c_bridge_adds_ldl_on_linux_when_use_dlopen(tmp_path, monkeypatch):
  c_file = tmp_path / "dl_bridge.c"
  c_file.write_text("int f(void) { return 0; }\n", encoding="utf-8")
  fake_so = tmp_path / "fake.so"
  fake_so.write_bytes(b"ok")
  captured: dict[str, object] = {}

  monkeypatch.setattr(sys, "platform", "linux")
  monkeypatch.setattr(
    toolchain,
    "get_toolchain",
    lambda: toolchain.Toolchain(cc=("gcc",), kind="gcc", version="gcc 13", flags=("-O3",)),
  )

  def fake_compile(source, *, extra_flags=(), tag="mod", namespace="user", cache_key="", **kw):
    captured["extra_flags"] = extra_flags
    captured["namespace"] = namespace
    captured["cache_key"] = cache_key
    captured["tag"] = tag
    return fake_so

  sentinel = object()
  monkeypatch.setattr(toolchain, "compile_shared", fake_compile)
  monkeypatch.setattr(toolchain, "load", lambda path: sentinel)
  _reset_toolchain_caches()
  try:
    res = toolchain.load_c_bridge(
      c_file,
      tag="dl_bridge",
      include_dirs=(tmp_path / "inc",),
      extra_flags=("-DFOO=1",),
      cache_key="k1",
      use_dlopen=True,
    )
    assert res is sentinel
    assert captured["namespace"] == "core"
    assert captured["cache_key"] == "k1"
    assert captured["extra_flags"] == (f"-I{tmp_path / 'inc'}", "-DFOO=1", "-ldl")
  finally:
    _reset_toolchain_caches()


def test_cublas_lt_loader_uses_load_c_bridge_and_header_cache_key(tmp_path, monkeypatch):
  cuda_rt._load_cublas_lt.cache_clear()
  monkeypatch.setattr(sys, "platform", "linux")
  toolkit = tmp_path / "cuda"
  inc = toolkit / "include"
  lib = toolkit / "lib64"
  inc.mkdir(parents=True)
  lib.mkdir(parents=True)
  monkeypatch.setenv("CUDA_HOME", str(toolkit))

  # Missing headers/lib -> BackendUnavailable
  with pytest.raises(BackendUnavailable):
    cuda_rt._load_cublas_lt()

  # Present headers/lib -> delegates to toolchain.load_c_bridge with non-empty cache_key
  (inc / "cublasLt.h").write_text("/* fake header */\n", encoding="utf-8")
  (lib / "libcublasLt.so").write_bytes(b"fake-so")
  captured: dict[str, object] = {}
  sentinel = object()

  def fake_load_c_bridge(c_path, **kwargs):
    captured["c_path"] = Path(c_path)
    captured.update(kwargs)
    return sentinel

  monkeypatch.setattr(toolchain, "load_c_bridge", fake_load_c_bridge)
  cuda_rt._load_cublas_lt.cache_clear()
  try:
    res = cuda_rt._load_cublas_lt()
    assert res is sentinel
    assert captured["c_path"].name == "cublas_lt.c"
    assert captured["tag"] == "cublas_lt"
    assert captured["include_dirs"] == (inc,)
    assert captured["required_headers"] == ("cublasLt.h",)
    assert isinstance(captured["cache_key"], str) and captured["cache_key"].startswith("cublasLt=")
    assert "-lcublasLt" in captured["extra_flags"]
  finally:
    cuda_rt._load_cublas_lt.cache_clear()


def test_portable_mode_isolates_jit_specializations_and_prewarm_o0_pch(tmp_path, monkeypatch):
  """Regression test for #885: switching portable=False <-> True must select distinct
  JIT specializations and prewarm the -O0 PCH with portable flags (no native arch flag)."""
  from unittest.mock import patch

  import numpy as np

  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))

  @par.jit(backend="c")
  def plus_one_885(x):
    return x + 1.0

  x = np.arange(64.0)
  with par.options(portable=False):
    tc_nat = toolchain.get_toolchain()
    spec_nat_1 = plus_one_885.specialize(x)
    spec_nat_2 = plus_one_885.specialize(x)
    assert spec_nat_1 is spec_nat_2

  with par.options(portable=True):
    tc_port = toolchain.get_toolchain()
    spec_port_1 = plus_one_885.specialize(x)
    spec_port_2 = plus_one_885.specialize(x)
    assert spec_port_1 is spec_port_2

    if tc_nat.flags != tc_port.flags:
      assert spec_nat_1 is not spec_port_1
      assert spec_nat_1.module.path != spec_port_1.module.path

    with patch.object(toolchain, "_get_prelude_pch", wraps=toolchain._get_prelude_pch) as patched:
      par.prewarm_core(targets=("cpu",), dtypes=())
      o0_calls = [c.args[0].flags for c in patched.call_args_list if "-O0" in c.args[0].flags]
      for flags in o0_calls:
        assert "-march=native" not in flags and "-mcpu=native" not in flags

  # Switching back to portable=False reuses the original native specialization cleanly.
  with par.options(portable=False):
    spec_nat_3 = plus_one_885.specialize(x)
    assert spec_nat_3 is spec_nat_1


def test_darwin_openmp_reuses_loaded_runtime(monkeypatch, tmp_path):
  from types import SimpleNamespace

  lib = tmp_path / "wheel" / "lib" / "libomp.dylib"
  header = lib.parent.parent / "include" / "omp.h"
  header.parent.mkdir(parents=True)
  header.touch()
  monkeypatch.setattr(sys, "platform", "darwin")
  images = ["", "/tmp/libother.dylib", str(lib), str(lib)]
  monkeypatch.setattr(toolchain, "_darwin_images", lambda: images)
  compiler = SimpleNamespace(kind="clang")
  (flags,) = toolchain._openmp_flags(compiler)
  assert str(lib) in flags and f"-I{header.parent}" in flags
  assert "-lomp" not in flags
  images.append(str(tmp_path / "libiomp5.dylib"))
  with pytest.raises(BackendUnavailable, match="multiple OpenMP runtimes"):
    toolchain._openmp_flags(compiler)
  images.clear()
  assert ("-fopenmp",) in toolchain._openmp_flags(compiler)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS OpenMP loader")
def test_darwin_backend_discovery_after_torch(tmp_path):
  import importlib.util
  import os
  import subprocess

  if importlib.util.find_spec("torch") is None:
    pytest.skip("requires torch")
  # Discovery tries every backend. In a fresh process Torch can load its
  # bundled OpenMP library before Parakeet probes a Homebrew installation.
  script = """
import torch
import parakeet as par
from parakeet.backends import toolchain

assert torch.get_num_threads() > 0
before = toolchain._darwin_loaded_openmp()
backends = par.available_backends()
assert backends["c"] == "ok"
if before is not None:
    assert toolchain._darwin_loaded_openmp() == before
    if (before.parent.parent / "include/omp.h").is_file() and toolchain.get_toolchain().kind == "clang":
        assert backends["openmp"] == "ok", backends
assert torch.arange(8).sum().item() == 28
"""
  subprocess.run(
    [sys.executable, "-c", script],
    env={**os.environ, "PARAKEET_CACHE_DIR": str(tmp_path), "OMP_NUM_THREADS": "2"},
    check=True,
    timeout=120,
  )
