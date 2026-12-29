"""Unit tests for ``tools/ci_cache.py`` hardware cache key and pruning logic."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_ci_cache():
  path = Path(__file__).resolve().parents[1] / "tools" / "ci_cache.py"
  spec = importlib.util.spec_from_file_location("ci_cache", path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def test_compute_cache_key_deterministic_and_nonempty():
  ci_cache = _load_ci_cache()
  k1, d1 = ci_cache.compute_cache_key()
  k2, d2 = ci_cache.compute_cache_key()
  assert k1 == k2
  assert len(k1) == 16
  assert int(k1, 16) >= 0
  assert d1 == d2
  assert d1["cc_kind"] in ("gcc", "clang", "msvc")
  assert d1["cc_version"]


def test_prune_cache_dir_keeps_binaries_and_drops_pch_and_temp(tmp_path):
  ci_cache = _load_ci_cache()
  core_dir = tmp_path / "core"
  core_ops_dir = core_dir / "core_ops"
  core_cubin_dir = core_dir / "cuda_cubin"
  user_dir = tmp_path / "user"
  user_cubin_dir = user_dir / "cuda_cubin"
  for d in (core_dir, core_ops_dir, core_cubin_dir, user_dir, user_cubin_dir):
    d.mkdir(parents=True, exist_ok=True)

  keep_files = [
    user_dir / "parakeet_mod_abc123.so",
    user_dir / "parakeet_w_001122_tc.o",
    user_dir / "parakeet_cudasim_998877.dylib",
    user_dir / "parakeet_mod_win.dll",
    user_cubin_dir / "sm_80_user123.cubin",
    core_dir / "parakeet_pool_def456.o",
    core_dir / "parakeet_rt_threads_777.so",
    core_cubin_dir / "sm_80_radix.cubin",
    core_ops_dir / "core_op_radix_argsort_f32_1d_cpu_1234.so",
    core_ops_dir / "core_op_radix_argsort_f32_1d_cpu_1234.meta.json",
  ]
  drop_files = [
    core_dir / "parakeet_prelude_1234.h",
    core_dir / "parakeet_prelude_1234.h.pch",
    core_dir / "parakeet_prelude_1234.h.gch",
    user_dir / "parakeet_mod_win.exp",
    user_dir / "parakeet_mod_win.lib",
    user_dir / "parakeet_mod_win.pdb",
    user_dir / "failed_deadbeef.c",
    user_dir / "failed_deadbeef.cpp",
    tmp_path / ".write-test-1234",
    user_dir / "empty_artifact.so",
    core_ops_dir / ".partial.tmp",
  ]
  for p in keep_files:
    p.write_bytes(b"binary-content")
  for p in drop_files:
    p.write_bytes(b"" if p.name == "empty_artifact.so" else b"temp-content")
  scratch_root = tmp_path / "parakeet_build_leftover"
  scratch_root.mkdir()
  (scratch_root / "entry.c").write_text("int x;")
  scratch_core = core_dir / "parakeet_pch_leftover"
  scratch_core.mkdir()
  (scratch_core / "hdr.h").write_text("//")
  scratch_user = user_dir / "parakeet_build_temp"
  scratch_user.mkdir()
  (scratch_user / "entry.c").write_text("int y;")

  pruned, kept, kept_bytes = ci_cache.prune_cache_dir(tmp_path)
  assert kept == len(keep_files)
  assert kept_bytes == sum(len(b"binary-content") for _ in keep_files)
  assert pruned == len(drop_files) + 3
  for p in keep_files:
    assert p.is_file()
  for p in drop_files:
    assert not p.exists()
  assert not scratch_root.exists()
  assert not scratch_core.exists()
  assert not scratch_user.exists()
  assert core_dir.is_dir() and core_ops_dir.is_dir() and core_cubin_dir.is_dir()
  assert user_dir.is_dir() and user_cubin_dir.is_dir()


def test_cli_key_github_output_and_prune(tmp_path, monkeypatch):
  ci_cache = _load_ci_cache()
  gh_out = tmp_path / "github_output.txt"
  gh_env = tmp_path / "github_env.txt"
  cache = tmp_path / "cache"
  monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
  monkeypatch.setenv("GITHUB_ENV", str(gh_env))
  assert ci_cache.main(["key", "--github-output", "--cache-dir", str(cache)]) == 0
  lines = gh_out.read_text(encoding="utf-8").strip().splitlines()
  assert len(lines) == 1 and lines[0].startswith("key=") and len(lines[0]) == 20
  env_lines = gh_env.read_text(encoding="utf-8").strip().splitlines()
  assert env_lines == [f"PARAKEET_CACHE_DIR={cache}"]

  cache.mkdir()
  (cache / "parakeet_mod_1.so").write_bytes(b"ok")
  (cache / "parakeet_prelude_1.h.pch").write_bytes(b"pch")
  assert ci_cache.main(["prune", str(cache)]) == 0
  assert (cache / "parakeet_mod_1.so").is_file()
  assert not (cache / "parakeet_prelude_1.h.pch").exists()
