"""Tests for #870: frontend ``@par.jit`` specialization disk cache, embedded
``parakeet_spec_meta`` binaries, ``BackendArtifactCodec`` / ``DeviceBinaryStore``,
sound invalidation, lazy introspection, and multi-process bounded LRU eviction."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import spec_cache, toolchain


def _run_py(
  code: str, *, env_extra: dict[str, str] | None = None, cwd: Path | None = None
) -> subprocess.CompletedProcess:
  env = dict(os.environ)
  # Strip contract/analysis verification flags that intentionally disable spec disk caching in CI.
  env.pop("PARAKEET_VERIFY_CONTRACTS", None)
  env.pop("PARAKEET_VERIFY_ANALYSIS", None)
  if env_extra:
    env.update(env_extra)
  return subprocess.run(
    [sys.executable, "-c", textwrap.dedent(code)],
    capture_output=True,
    text=True,
    env=env,
    cwd=str(cwd) if cwd is not None else None,
    timeout=180,
    check=False,
  )


def test_prk1_envelope_roundtrip_and_corrupt_crc():
  payload = ("spec_v1", "foo", (1, 2, ("a", "float32", True, None)))
  blob = spec_cache.encode_envelope(payload)
  assert blob[:4] == b"PRK1"
  ver, flags, decoded = spec_cache.decode_envelope(blob)
  assert ver == spec_cache.SPEC_CACHE_SCHEMA_VER
  assert flags == 0
  assert decoded == payload

  # Flip a byte in the payload -> CRC32 must catch corruption immediately
  bad_crc = bytearray(blob)
  bad_crc[-1] ^= 0xFF
  with pytest.raises(spec_cache.CorruptCacheEntryError, match="CRC32"):
    spec_cache.decode_envelope(bytes(bad_crc))

  # Bad magic
  with pytest.raises(spec_cache.CorruptCacheEntryError, match="magic"):
    spec_cache.decode_envelope(b"XXXX" + blob[4:])

  # Schema mismatch
  with pytest.raises(spec_cache.CorruptCacheEntryError, match="schema"):
    spec_cache.decode_envelope(spec_cache.encode_envelope(payload, schema_ver=99))


def test_order_guard_and_overlapping_dtype_serialization_roundtrip():
  from parakeet.transforms.index_network import Network, OrderGuard

  net = Network(factors=(frozenset({0, 1}), frozenset({1, 2})), output=frozenset({0, 2}), ordered=False, widths=(1, 1))
  og = OrderGuard(net, (0, (1, 2)), ((0, 1), 2), (0, (1, 2)))
  ser_og = spec_cache.serialize_order_guards([og])
  assert ser_og is not None
  rt_og = spec_cache.deserialize_order_guards(ser_og)
  assert len(rt_og) == 1
  assert rt_og[0].network == net
  assert rt_og[0].dimensions == og.dimensions
  assert rt_og[0].chosen == og.chosen

  for dt in (
    np.dtype({"names": ["val", "r"], "formats": ["f8", "u8"], "offsets": [0, 0], "itemsize": 9}),
    np.dtype({"names": ["val", "r"], "formats": ["f8", "u8"], "offsets": [1, 1], "itemsize": 9}),
    np.dtype({"names": ["vec", "x", "y"], "formats": [("f8", (2,)), "u8", "u8"], "offsets": [0, 0, 8], "itemsize": 17}),
    np.dtype({"names": ["b", "a"], "formats": ["f4", "i8"], "offsets": [8, 0], "itemsize": 16}),
  ):
    ser_dt = spec_cache._serialize_dtype(dt)
    rt_dt = spec_cache._deserialize_dtype(ser_dt)
    assert rt_dt == dt and rt_dt.itemsize == dt.itemsize and rt_dt.fields == dt.fields


def test_c_module_embedded_meta_disk_hit_and_lazy_introspection(tmp_path):
  cache_dir = tmp_path / "cache"
  mod_file = tmp_path / "workload_c.py"
  mod_file.write_text(
    textwrap.dedent(
      """
      import numpy as np
      import parakeet as par

      @par.jit
      def scaled_sum(x):
        return np.sum(x * np.float64(2.5) + np.float64(1.0))
      """
    )
  )
  driver = f"""
  import json, sys
  sys.path.insert(0, {str(tmp_path)!r})
  import numpy as np, parakeet as par
  from workload_c import scaled_sum

  x = np.arange(16, dtype=np.float64)
  with par.options(backend="c"):
    with par.measure_compilation() as stats:
      val = scaled_sum(x)
    spec = scaled_sum.specialize(x)
    had_ir_before = spec._function is not None
    ir_text = spec.ir
    ops_text = spec.operators
    src_text = spec.source
    alg = spec.algebra
    asig = spec.algebraic_signature
    fp = spec.footprint
    had_ir_after = spec._function is not None
  print(json.dumps({{
    "val": float(val),
    "hits": stats["spec_disk_cache_hits"],
    "misses": stats["spec_disk_cache_misses"],
    "load_ms": stats["spec_disk_cache_load_ms"],
    "had_ir_before": had_ir_before,
    "had_ir_after": had_ir_after,
    "ir_ok": "scaled_sum" in ir_text and len(ir_text) > 10,
    "ops_ok": len(ops_text) > 10,
    "src_ok": "parakeet_entry" in src_text,
    "alg_ok": alg is not None and asig is not None and fp is not None,
  }}))
  """
  import json

  env = {"PARAKEET_CACHE_DIR": str(cache_dir), "PARAKEET_DISK_CACHE": "1"}
  r1 = _run_py(driver, env_extra=env)
  assert r1.returncode == 0, r1.stderr
  d1 = json.loads(r1.stdout.strip().splitlines()[-1])
  expected = float(np.sum(np.arange(16, dtype=np.float64) * 2.5 + 1.0))
  assert d1["val"] == pytest.approx(expected)
  assert d1["hits"] == 0 and d1["misses"] == 1
  assert d1["had_ir_before"] is True

  # Verify embedded parakeet_spec_meta exists inside the single compiled shared library + .idx
  tc = toolchain.get_toolchain()
  idx_files = list((cache_dir / "user" / "specs").rglob("*.idx"))
  bin_files = list((cache_dir / "user" / "specs").rglob(f"*{tc.ext}"))
  assert len(idx_files) == 1
  assert len(bin_files) == 1

  idx_info = par.inspect_cache_entry(idx_files[0])
  assert idx_info["crc32_valid"] is True
  assert idx_info["entry_kind"] == "idx_v1"
  assert len(idx_info["candidates"]) == 1

  lib_info = par.inspect_cache_entry(bin_files[0])
  assert lib_info["crc32_valid"] is True
  assert lib_info["file_kind"] == "shared_library"
  assert lib_info["entry_kind"] == "spec_v1"
  assert lib_info["function_name"] == "scaled_sum"
  assert lib_info["artifact_kind"] == "c_module"

  # Fresh process: must hit disk cache with lazy IR (_function is None before introspection)
  r2 = _run_py(driver, env_extra=env)
  assert r2.returncode == 0, r2.stderr
  d2 = json.loads(r2.stdout.strip().splitlines()[-1])
  assert d2["val"] == pytest.approx(expected)
  assert d2["hits"] == 1 and d2["misses"] == 0
  assert d2["load_ms"] >= 0.0
  assert d2["had_ir_before"] is False
  assert d2["had_ir_after"] is True
  assert d2["ir_ok"] and d2["ops_ok"] and d2["src_ok"] and d2["alg_ok"]

  # Explicit PARAKEET_DISK_CACHE=0 opt-out must record 0 hits
  r3 = _run_py(driver, env_extra={"PARAKEET_CACHE_DIR": str(cache_dir), "PARAKEET_DISK_CACHE": "0"})
  assert r3.returncode == 0, r3.stderr
  d3 = json.loads(r3.stdout.strip().splitlines()[-1])
  assert d3["hits"] == 0 and d3["misses"] == 0


def test_host_plan_module_zero_gcc_spec_disk_hit(tmp_path):
  cache_dir = tmp_path / "cache"
  mod_file = tmp_path / "hp_mod.py"
  mod_file.write_text(
    textwrap.dedent(
      """
      import parakeet as par

      @par.jit
      def affine_scalar(a, b, c):
        return a * b + c
      """
    )
  )
  driver = f"""
  import json, sys
  sys.path.insert(0, {str(tmp_path)!r})
  import parakeet as par
  from parakeet.backends.host_plan_exec import HostPlanModule
  from hp_mod import affine_scalar

  with par.options(backend="c"):
    with par.measure_compilation() as stats:
      val = affine_scalar(6, 7, 3)
    spec = affine_scalar.specialize(6, 7, 3)
    is_hp = isinstance(spec.module, HostPlanModule)
    src = spec.source
  print(json.dumps({{
    "val": int(val),
    "hits": stats["spec_disk_cache_hits"],
    "misses": stats["spec_disk_cache_misses"],
    "is_hp": is_hp,
    "has_disasm": "HostPlan" in src,
  }}))
  """
  import json

  env = {"PARAKEET_CACHE_DIR": str(cache_dir), "PARAKEET_DISK_CACHE": "1"}
  r1 = _run_py(driver, env_extra=env)
  assert r1.returncode == 0, r1.stderr
  d1 = json.loads(r1.stdout.strip().splitlines()[-1])
  assert d1["val"] == 45 and d1["is_hp"] is True and d1["hits"] == 0 and d1["misses"] == 1

  spec_files = list((cache_dir / "user" / "specs").rglob("*.spec"))
  assert len(spec_files) == 1
  info = par.inspect_cache_entry(spec_files[0])
  assert info["entry_kind"] == "spec_v1"
  assert info["artifact_kind"] == "host_plan"

  r2 = _run_py(driver, env_extra=env)
  assert r2.returncode == 0, r2.stderr
  d2 = json.loads(r2.stdout.strip().splitlines()[-1])
  assert d2["val"] == 45 and d2["is_hp"] is True and d2["hits"] == 1 and d2["misses"] == 0 and d2["has_disasm"]


def test_transitive_helper_closure_global_and_dataclass_invalidation(tmp_path):
  cache_dir = tmp_path / "cache"
  helper = tmp_path / "dep_helper.py"
  schema = tmp_path / "dep_schema.py"
  main_mod = tmp_path / "dep_main.py"

  helper.write_text("FACTOR = 2.0\ndef scale(x):\n  return x * FACTOR + 1.0\n")
  schema.write_text(
    textwrap.dedent(
      """
      from dataclasses import dataclass
      import numpy as np

      @dataclass
      class Vec2:
        x: np.ndarray
        y: np.ndarray

        def combine(self):
          return self.x + self.y
      """
    )
  )
  main_mod.write_text(
    textwrap.dedent(
      """
      import numpy as np
      import parakeet as par
      from dep_helper import scale

      OFFSET = 10.0

      @par.jit
      def run_helper(a):
        return np.sum(scale(a)) + OFFSET

      @par.jit
      def run_vec(v):
        return np.sum(v.combine())

      @par.jit
      def run_ra(ra):
        return np.sum(ra.x + ra.y)

      def make_closure(bias):
        @par.jit
        def f(a):
          return np.sum(a) + bias
        return f
      """
    )
  )

  driver = f"""
  import json, sys
  sys.path.insert(0, {str(tmp_path)!r})
  import numpy as np, parakeet as par
  from dep_schema import Vec2
  from dep_main import run_helper, run_vec, run_ra, make_closure

  a = np.array([1.0, 2.0, 3.0], dtype=np.float64)
  v = Vec2(a, a * 2.0)
  ra = par.RecordArray(Vec2, {{"x": a, "y": a * 2.0}})
  cf = make_closure(5.0)
  with par.options(backend="c"):
    with par.measure_compilation() as s1:
      out_h = float(run_helper(a))
    with par.measure_compilation() as s2:
      out_v = float(run_vec(v))
    with par.measure_compilation() as s3:
      out_ra = float(run_ra(ra))
    with par.measure_compilation() as s4:
      out_c = float(cf(a))
  print(json.dumps({{
    "out_h": out_h, "out_v": out_v, "out_ra": out_ra, "out_c": out_c,
    "hits": [s1["spec_disk_cache_hits"], s2["spec_disk_cache_hits"], s3["spec_disk_cache_hits"], s4["spec_disk_cache_hits"]],
  }}))
  """
  import json

  env = {"PARAKEET_CACHE_DIR": str(cache_dir), "PARAKEET_DISK_CACHE": "1"}
  r1 = _run_py(driver, env_extra=env)
  assert r1.returncode == 0, r1.stderr
  d1 = json.loads(r1.stdout.strip().splitlines()[-1])
  assert d1["out_h"] == pytest.approx(25.0)  # sum([3, 5, 7]) + 10
  assert d1["out_v"] == pytest.approx(18.0)
  assert d1["out_ra"] == pytest.approx(18.0)
  assert d1["out_c"] == pytest.approx(11.0)
  assert d1["hits"] == [0, 0, 0, 0]

  # Second process with identical code -> all 4 hit disk cache
  r2 = _run_py(driver, env_extra=env)
  assert r2.returncode == 0, r2.stderr
  d2 = json.loads(r2.stdout.strip().splitlines()[-1])
  assert d2["hits"] == [1, 1, 1, 1]

  # Edit transitive helper function & dataclass method/schema -> must invalidate & recompute!
  helper.write_text("FACTOR = 3.0\ndef scale(x):\n  return x * FACTOR + 2.0\n")
  schema.write_text(
    textwrap.dedent(
      """
      from dataclasses import dataclass
      import numpy as np

      @dataclass
      class Vec2:
        x: np.ndarray
        y: np.ndarray
        z: float = 0.0

        def combine(self):
          return self.x * 2.0 + self.y
      """
    )
  )
  r3 = _run_py(driver, env_extra=env)
  assert r3.returncode == 0, r3.stderr
  d3 = json.loads(r3.stdout.strip().splitlines()[-1])
  assert d3["out_h"] == pytest.approx(34.0)  # sum([5, 8, 11]) + 10
  assert d3["out_v"] == pytest.approx(24.0)
  assert d3["out_ra"] == pytest.approx(18.0)
  assert d3["out_c"] == pytest.approx(11.0)
  assert d3["hits"][0] == 0  # helper changed -> miss
  assert d3["hits"][1] == 0  # Vec2.combine changed -> miss
  assert d3["hits"][2] == 0  # RecordArray(Vec2) schema changed -> miss
  assert d3["hits"][3] == 1  # untouched closure still hits!


def test_untrackable_dependencies_decline_disk_cache(tmp_path, monkeypatch):
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path / "cache"))
  monkeypatch.setattr(par.config, "disk_cache", True)

  # 1. Dynamically exec'd function (<dyn_exec_test> co_filename with linecache source)
  import linecache

  src = "import numpy as np\ndef dyn_fn(x):\n  return np.sum(x + 1.0)\n"
  fname = "<dyn_exec_test>"
  linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
  ns: dict = {}
  exec(compile(src, fname, "exec"), ns)
  j_dyn = par.jit(ns["dyn_fn"])
  x = np.arange(8, dtype=np.float64)
  try:
    with par.options(backend="c"):
      with par.measure_compilation() as s_dyn:
        assert float(j_dyn(x)) == pytest.approx(float(np.sum(x + 1.0)))
      assert s_dyn["spec_disk_cache_hits"] == 0
      assert s_dyn["spec_disk_cache_misses"] == 0
  finally:
    linecache.cache.pop(fname, None)

  # 2. Function referencing mutable global dict/list
  mutable_cfg = {"scale": 2.0}

  @par.jit
  def uses_mutable_dict(arr):
    return np.sum(arr) * mutable_cfg["scale"]

  with par.options(backend="c"):
    with par.measure_compilation() as s_mut:
      assert float(uses_mutable_dict(x)) == pytest.approx(float(np.sum(x)) * 2.0)
    assert s_mut["spec_disk_cache_hits"] == 0
    assert s_mut["spec_disk_cache_misses"] == 0

  assert list((tmp_path / "cache" / "user" / "specs").rglob("*.idx")) == []


def test_cached_exception_class_message_and_source_notes_parity(tmp_path):
  cache_dir = tmp_path / "cache"
  mod_file = tmp_path / "err_mod.py"
  mod_file.write_text(
    textwrap.dedent(
      """
      import parakeet as par

      @par.jit
      def checked_index(a, i):
        return a[i]
      """
    )
  )
  driver = f"""
  import json, sys
  sys.path.insert(0, {str(tmp_path)!r})
  import numpy as np, parakeet as par
  from err_mod import checked_index

  a = np.arange(4, dtype=np.float64)
  with par.options(backend="c", bounds_check=True):
    with par.measure_compilation() as stats:
      try:
        checked_index(a, 10)
        raise AssertionError("expected IndexError")
      except IndexError as exc:
        info = {{
          "cls": type(exc).__name__,
          "msg": str(exc),
          "notes": list(getattr(exc, "__notes__", ())),
        }}
    info["hits"] = stats["spec_disk_cache_hits"]
  print(json.dumps(info))
  """
  import json

  env = {"PARAKEET_CACHE_DIR": str(cache_dir), "PARAKEET_DISK_CACHE": "1"}
  r1 = _run_py(driver, env_extra=env)
  assert r1.returncode == 0, r1.stderr
  d1 = json.loads(r1.stdout.strip().splitlines()[-1])

  r2 = _run_py(driver, env_extra=env)
  assert r2.returncode == 0, r2.stderr
  d2 = json.loads(r2.stdout.strip().splitlines()[-1])
  assert d2["hits"] == 1
  assert d2["cls"] == d1["cls"] == "IndexError"
  assert d2["msg"] == d1["msg"]
  assert d2["notes"] == d1["notes"]
  assert any("err_mod.py:" in note for note in d2["notes"])

  # Shift line numbers down by 5 lines -> must invalidate cached source notes!
  mod_file.write_text("\n" * 5 + mod_file.read_text())
  r3 = _run_py(driver, env_extra=env)
  assert r3.returncode == 0, r3.stderr
  d3 = json.loads(r3.stdout.strip().splitlines()[-1])
  assert d3["hits"] == 0
  assert d3["notes"] != d1["notes"]


def test_corrupted_idx_and_spec_fall_back_cleanly(tmp_path):
  cache_dir = tmp_path / "cache"
  mod_file = tmp_path / "corrupt_mod.py"
  mod_file.write_text(
    textwrap.dedent(
      """
      import parakeet as par

      @par.jit
      def add3(a, b, c):
        return a + b + c
      """
    )
  )
  driver = f"""
  import json, sys
  sys.path.insert(0, {str(tmp_path)!r})
  import parakeet as par
  from corrupt_mod import add3

  with par.options(backend="c"):
    with par.measure_compilation() as stats:
      val = int(add3(1, 2, 3))
  print(json.dumps({{"val": val, "hits": stats["spec_disk_cache_hits"]}}))
  """
  import json

  env = {"PARAKEET_CACHE_DIR": str(cache_dir), "PARAKEET_DISK_CACHE": "1"}
  r1 = _run_py(driver, env_extra=env)
  assert r1.returncode == 0, r1.stderr

  # Corrupt every .spec file -> fresh process must recover seamlessly and produce right answer
  for p in (cache_dir / "user" / "specs").rglob("*.spec"):
    data = bytearray(p.read_bytes())
    data[-1] ^= 0x5A
    p.write_bytes(bytes(data))
  r2 = _run_py(driver, env_extra=env)
  assert r2.returncode == 0, r2.stderr
  d2 = json.loads(r2.stdout.strip().splitlines()[-1])
  assert d2["val"] == 6 and d2["hits"] == 0

  # Corrupt every .idx file -> fresh process must recover seamlessly and repopulate .idx
  for p in (cache_dir / "user" / "specs").rglob("*.idx"):
    p.write_bytes(b"GARBAGE_CORRUPT_IDX")
  r3 = _run_py(driver, env_extra=env)
  assert r3.returncode == 0, r3.stderr
  d3 = json.loads(r3.stdout.strip().splitlines()[-1])
  assert d3["val"] == 6 and d3["hits"] == 0


def test_bounded_lru_eviction_grace_period_core_preservation_and_lock(tmp_path):
  core_dir = tmp_path / "core"
  user_dir = tmp_path / "user"
  core_dir.mkdir()
  user_dir.mkdir()

  core_file = core_dir / "important_core.bin"
  core_file.write_bytes(b"C" * 5000)

  # Create 5 aged user files (1000 bytes each = 5000 bytes total) + 1 fresh file (within grace period)
  old_t = time.time() - 1000.0
  aged_files = []
  for i in range(5):
    p = user_dir / "specs" / "old_ver" / f"f{i}.bin"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"X" * 1000)
    os.utime(p, (old_t + i * 10, old_t + i * 10))
    aged_files.append(p)

  fresh_file = user_dir / "fresh.bin"
  fresh_file.write_bytes(b"F" * 1000)

  # Orphaned build dir older than 1h -> should be cleaned; fresh build dir -> kept
  old_orphan = user_dir / "parakeet_build_old_orphan"
  old_orphan.mkdir()
  (old_orphan / "a.c").write_text("int a;")
  os.utime(old_orphan, (time.time() - 4000.0, time.time() - 4000.0))

  new_build = user_dir / "parakeet_build_active"
  new_build.mkdir()
  (new_build / "b.c").write_text("int b;")

  # Holding .evict.lock must make concurrent sweep skip immediately (non-blocking)
  with spec_cache._FileLock(user_dir / ".evict.lock") as held:
    assert held is True
    skipped = spec_cache.evict_user_cache(max_bytes=2500, min_age_s=300.0, user_dir=user_dir)
    assert skipped["acquired"] == 0
    assert skipped["evicted_files"] == 0

  # Now run eviction with cap=3500 (low-water=2800): 6000 bytes -> evicts oldest aged files down to <=2800
  res = spec_cache.evict_user_cache(max_bytes=3500, min_age_s=300.0, user_dir=user_dir)
  assert res["acquired"] == 1
  assert res["orphans_removed"] == 1
  assert not old_orphan.exists()
  assert new_build.exists()
  assert fresh_file.is_file()  # protected by 5-minute grace period
  assert core_file.is_file()  # core/ is NEVER touched by user/ eviction
  assert res["evicted_files"] >= 4
  assert res["remaining_bytes"] <= 2800
  assert not aged_files[0].exists()


@pytest.mark.skipif(os.name == "nt", reason="CUDA simulator is POSIX-only")
def test_cuda_simulator_spec_disk_cache_hit(tmp_path):
  cache_dir = tmp_path / "cache"
  mod_file = tmp_path / "cuda_sim_mod.py"
  mod_file.write_text(
    textwrap.dedent(
      """
      import numpy as np
      import parakeet as par

      @par.jit(backend="cuda")
      def vec_saxpy(a, x, y):
        return a * x + y
      """
    )
  )
  driver = f"""
  import json, sys
  sys.path.insert(0, {str(tmp_path)!r})
  import numpy as np, parakeet as par
  from cuda_sim_mod import vec_saxpy

  x = np.arange(64, dtype=np.float32)
  y = np.ones(64, dtype=np.float32) * np.float32(3.0)
  with par.options(memory_budget="off"):
    with par.measure_compilation() as stats:
      out = vec_saxpy(np.float32(2.0), x, y)
    spec = vec_saxpy.specialize(np.float32(2.0), x, y)
    had_ir_before = spec._function is not None
  print(json.dumps({{
    "sum": float(np.sum(out)),
    "hits": stats["spec_disk_cache_hits"],
    "misses": stats["spec_disk_cache_misses"],
    "had_ir_before": had_ir_before,
  }}))
  """
  import json

  env = {
    "PARAKEET_CACHE_DIR": str(cache_dir),
    "PARAKEET_DISK_CACHE": "1",
    "PARAKEET_CUDA_SIMULATE": "1",
    "PARAKEET_DEVICE_THRESHOLD": "1",
  }
  r1 = _run_py(driver, env_extra=env)
  assert r1.returncode == 0, r1.stderr
  d1 = json.loads(r1.stdout.strip().splitlines()[-1])
  expected = float(np.sum(2.0 * np.arange(64, dtype=np.float32) + 3.0))
  assert d1["sum"] == pytest.approx(expected, rel=1e-5)
  assert d1["hits"] == 0 and d1["misses"] == 1

  # DeviceBinaryStore must hold persisted kernel source under user/device_bins/cudasim/
  assert list((cache_dir / "user" / "device_bins" / "cudasim").rglob("*.src"))

  r2 = _run_py(driver, env_extra=env)
  assert r2.returncode == 0, r2.stderr
  d2 = json.loads(r2.stdout.strip().splitlines()[-1])
  assert d2["sum"] == pytest.approx(expected, rel=1e-5)
  assert d2["hits"] == 1 and d2["misses"] == 0
  assert d2["had_ir_before"] is False


def test_multiprocess_concurrent_compile_and_eviction_stress(tmp_path):
  cache_dir = tmp_path / "cache"
  mod_file = tmp_path / "stress_mod.py"
  mod_file.write_text(
    textwrap.dedent(
      """
      import numpy as np
      import parakeet as par

      @par.jit
      def f_c(x):
        return np.sum(x * np.float64(1.5) + np.float64(0.25))

      @par.jit
      def f_hp(a, b):
        return a * 3 + b
      """
    )
  )
  worker_code = f"""
  import sys
  sys.path.insert(0, {str(tmp_path)!r})
  import numpy as np, parakeet as par
  from stress_mod import f_c, f_hp

  x = np.arange(32, dtype=np.float64)
  with par.options(backend="c"):
    v1 = float(f_c(x))
    v2 = int(f_hp(10, 7))
  assert abs(v1 - float(np.sum(x * 1.5 + 0.25))) < 1e-9, v1
  assert v2 == 37, v2
  print("OK")
  """
  env = {
    "PARAKEET_CACHE_DIR": str(cache_dir),
    "PARAKEET_DISK_CACHE": "1",
    # Tiny cap to trigger concurrent non-blocking eviction attempts alongside publishes
    "PARAKEET_CACHE_MAX_BYTES": "65536",
  }

  def _spawn(_idx: int):
    return _run_py(worker_code, env_extra=env)

  with ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(_spawn, range(4)))
  for r in results:
    assert r.returncode == 0, f"stdout={r.stdout}\nstderr={r.stderr}"
    assert "OK" in r.stdout


def test_multiprocess_concurrent_idx_publish_no_lost_entries_and_cap(tmp_path):
  """Regression #911: concurrent cross-process publishers for the same index key must never lose
  distinct specialization entries in either ordinary (`idx_v1`) or masked (`midx_v1`) formats,
  while deduplicating duplicate entry IDs and enforcing `_MAX_IDX_CANDIDATES`."""
  # 1. Duplicate ID replacement & cap truncation for BOTH ordinary and masked formats
  with par.options(cache_dir=str(tmp_path / "cache_local")):
    for is_masked in (False, True):
      key = f"{'masked' if is_masked else 'ordinary'}_key_0123456789abcdef"
      pub = spec_cache.publish_masked_idx_candidate if is_masked else spec_cache.publish_idx_candidate
      rd = spec_cache.read_masked_idx_candidates if is_masked else spec_cache.read_idx_candidates
      id_pos = 8 if is_masked else 6

      def _make_cand(eid: str, *, tag: str = "v1") -> tuple:
        base = ((), f"fk_{eid}_{tag}", (), (), False, False, eid, "host_plan")
        return ("mask", "proj") + base if is_masked else base

      pub(key, _make_cand("dup_a", tag="v1"))
      pub(key, _make_cand("dup_b", tag="v1"))
      pub(key, _make_cand("dup_a", tag="v2"))
      got = rd(key)
      assert [c[id_pos] for c in got] == ["dup_a", "dup_b"]
      fk_pos = 3 if is_masked else 1
      assert got[0][fk_pos] == "fk_dup_a_v2"

      # Cap truncation at _MAX_IDX_CANDIDATES
      cap = spec_cache._MAX_IDX_CANDIDATES
      total = cap + 8
      for idx_i in range(total):
        pub(key, _make_cand(f"cap_{idx_i:03d}"))
      got_cap = rd(key)
      assert len(got_cap) == cap
      assert [c[id_pos] for c in got_cap] == [f"cap_{idx_i:03d}" for idx_i in range(total - 1, total - 1 - cap, -1)]

  # 2. True multiprocess synchronized-start publish race for BOTH ordinary and masked formats
  for mode in ("ordinary", "masked"):
    cache_dir = tmp_path / f"mp_{mode}"
    barrier_dir = tmp_path / f"barrier_{mode}"
    barrier_dir.mkdir(parents=True, exist_ok=True)
    idx_key = f"race_{mode}_deadbeefcafebabe"
    worker_ids = ["entry_A", "entry_B", "entry_C", "entry_D"]

    def _spawn_writer(wid: str):
      code = f"""
      import time
      from pathlib import Path
      from parakeet.backends import spec_cache as sc

      bdir = Path({str(barrier_dir)!r})
      (bdir / f"ready_{wid}").write_text("1")
      deadline = time.monotonic() + 30.0
      while len(list(bdir.glob("ready_*"))) < {len(worker_ids)}:
        assert time.monotonic() < deadline, "barrier timeout"
        time.sleep(0.002)

      base = ((), "fk_" + {wid!r}, (), (), False, False, {wid!r}, "host_plan")
      if {mode!r} == "ordinary":
        sc.publish_idx_candidate({idx_key!r}, base)
      else:
        sc.publish_masked_idx_candidate({idx_key!r}, ("mask", "proj") + base)
      print("DONE", {wid!r})
      """
      return _run_py(code, env_extra={"PARAKEET_CACHE_DIR": str(cache_dir), "PARAKEET_DISK_CACHE": "1"})

    with ThreadPoolExecutor(max_workers=len(worker_ids)) as pool:
      procs = list(pool.map(_spawn_writer, worker_ids))
    for p in procs:
      assert p.returncode == 0, f"stdout={p.stdout}\nstderr={p.stderr}"

    with par.options(cache_dir=str(cache_dir)):
      entries = (
        spec_cache.read_idx_candidates(idx_key)
        if mode == "ordinary"
        else spec_cache.read_masked_idx_candidates(idx_key)
      )
    id_pos = 6 if mode == "ordinary" else 8
    found_ids = {c[id_pos] for c in entries}
    assert found_ids == set(worker_ids), (
      f"{mode}: lost concurrent entries: found={found_ids}, expected={set(worker_ids)}"
    )


@pytest.mark.skipif(os.name == "nt", reason="CUDA simulator is POSIX-only")
def test_cuda_direct_ptx_preserved_across_disk_cache_roundtrip(tmp_path, monkeypatch):
  """Encoding a CUDA CModule with ptx_arch persists direct-PTX entry bodies in DeviceBinaryStore
  so disk-cached CUDA plans emit direct PTX without falling back to NVRTC."""
  from parakeet.backends.cuda import CudaDevice
  from parakeet.backends.ptx import emit_ptx_entry_body

  monkeypatch.setenv("PARAKEET_CACHE_DIR", str(tmp_path / "cache"))
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  CudaDevice._instance = None
  par.api._backends.pop("cuda", None)

  @par.jit
  def matmul_f32(a, b):
    return a @ b

  a = np.ones((64, 64), dtype=np.float32)
  b = np.ones((64, 64), dtype=np.float32)
  try:
    with par.options(
      backend="cuda",
      device_threshold=1,
      device_fallback="error",
      verify=False,
      tensor_cores=False,
      blas=False,
      disk_cache=False,
    ):
      out = matmul_f32(a, b)
      np.testing.assert_allclose(out, a @ b, rtol=1e-4, atol=1e-4)
      spec = matmul_f32.specialize(a, b)

    store = spec_cache.DeviceBinaryStore("cuda", root_fn=lambda: tmp_path / "cache" / "user")
    payload = spec_cache.encode_c_module_payload(spec.module, "cuda", store, ptx_arch="sm_80")
    assert payload is not None
    assert list((tmp_path / "cache" / "user" / "device_bins" / "cuda").rglob("*.ptx"))

    decoded = spec_cache.decode_c_module_payload(payload, spec.module.path, spec.module.lib, store)
    dev_plans = [k.device for k in decoded.kernels if k.device is not None]
    assert dev_plans
    ptx_bodies = [emit_ptx_entry_body(p, entry_name="parakeet_ptx_0", arch="sm_80") for p in dev_plans]
    assert any(isinstance(body, str) and ".visible .entry parakeet_ptx_0(" in body for body in ptx_bodies)
    # Arch mismatch safely falls back to None rather than serving wrong-SM PTX
    assert all(emit_ptx_entry_body(p, entry_name="parakeet_ptx_0", arch="sm_70") is None for p in dev_plans)
  finally:
    CudaDevice._instance = None
    par.api._backends.pop("cuda", None)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("case", ["replace", "busy", "expired"])
def test_index_eviction_rechecks_snapshot(tmp_path, monkeypatch, masked, case):
  import contextlib

  pub = spec_cache.publish_masked_idx_candidate if masked else spec_cache.publish_idx_candidate
  read = spec_cache.read_masked_idx_candidates if masked else spec_cache.read_idx_candidates

  def publish(entry):
    base = ((), entry, (), (), False, False, entry, "host_plan")
    pub("abcd", ("mask", "proj") + base if masked else base)

  with par.options(cache_dir=str(tmp_path)):
    publish("old")
    path = spec_cache.idx_path_for("abcd")
    os.utime(path, (1, 1))
    size = path.stat().st_size
    original_stat = Path.stat

    def replace_once(p, *args, **kwargs):
      st = original_stat(p, *args, **kwargs)
      if p == path:
        monkeypatch.setattr(Path, "stat", original_stat)
        publish("latest")
      return st

    if case == "replace":
      monkeypatch.setattr(Path, "stat", replace_once)
    lock = (
      spec_cache._index_lock(path, toolchain.user_cache_dir(), timeout_s=0)
      if case == "busy"
      else contextlib.nullcontext(True)
    )
    with lock as acquired:
      assert acquired
      stats = spec_cache.evict_user_cache(max_bytes=1, min_age_s=60)
    assert stats["evicted_files"] == int(case == "expired")
    assert stats["evicted_bytes"] == (size if case == "expired" else 0)
    ids = [c[8 if masked else 6] for c in read("abcd")]
    assert ids == {"busy": ["old"], "expired": [], "replace": ["latest", "old"]}[case]


def test_index_lock_metadata_is_bounded(tmp_path):
  with par.options(cache_dir=str(tmp_path)):
    for i in range(3 * spec_cache._INDEX_LOCK_STRIPES):
      spec_cache.publish_idx_candidate(f"{i:08x}", ((), "key", (), (), False, False, str(i), "host_plan"))
    result = spec_cache.evict_user_cache(max_bytes=1, min_age_s=0)
    assert result["evicted_files"] == 3 * spec_cache._INDEX_LOCK_STRIPES
    assert 0 < len(list(tmp_path.rglob("*.lock"))) <= spec_cache._INDEX_LOCK_STRIPES + 1


def test_index_lock_permanent_error_and_contention(monkeypatch, tmp_path):
  import errno

  if os.name == "nt":
    import msvcrt as mod

    lock_fn = "locking"
  else:
    import fcntl as mod

    lock_fn = "flock"
  clock = [0.0]
  calls = []

  def fail(*args):
    calls.append(clock[0])
    raise OSError(error, "lock failed")

  monkeypatch.setattr(mod, lock_fn, fail)
  monkeypatch.setattr(spec_cache.time, "monotonic", lambda: clock[0])

  def advance(delay):
    clock[0] += delay

  monkeypatch.setattr(spec_cache.time, "sleep", advance)
  error = errno.EINVAL
  with spec_cache._FileLock(tmp_path / "test.lock", timeout_s=0.01) as held:
    assert not held
  assert calls == [0.0]
  error = errno.EAGAIN
  with spec_cache._FileLock(tmp_path / "test.lock", timeout_s=0.01) as held:
    assert not held
  assert len(calls) > 2 and clock[0] == pytest.approx(0.01)
