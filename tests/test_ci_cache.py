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
  keep_files = [
    tmp_path / "parakeet_mod_abc123.so",
    tmp_path / "parakeet_pool_def456.o",
    tmp_path / "parakeet_w_001122_tc.o",
    tmp_path / "parakeet_cudasim_998877.dylib",
    tmp_path / "parakeet_mod_win.dll",
  ]
  drop_files = [
    tmp_path / "parakeet_prelude_1234.h",
    tmp_path / "parakeet_prelude_1234.h.pch",
    tmp_path / "parakeet_prelude_1234.h.gch",
    tmp_path / "parakeet_mod_win.exp",
    tmp_path / "parakeet_mod_win.lib",
    tmp_path / "parakeet_mod_win.pdb",
    tmp_path / "failed_deadbeef.c",
    tmp_path / "failed_deadbeef.cpp",
    tmp_path / ".write-test-1234",
    tmp_path / "empty_artifact.so",
  ]
  for p in keep_files:
    p.write_bytes(b"binary-content")
  for p in drop_files:
    p.write_bytes(b"" if p.name == "empty_artifact.so" else b"temp-content")
  scratch = tmp_path / "parakeet_build_leftover"
  scratch.mkdir()
  (scratch / "entry.c").write_text("int x;")

  pruned, kept, kept_bytes = ci_cache.prune_cache_dir(tmp_path)
  assert kept == len(keep_files)
  assert kept_bytes == sum(len(b"binary-content") for _ in keep_files)
  assert pruned == len(drop_files) + 1
  for p in keep_files:
    assert p.is_file()
  for p in drop_files:
    assert not p.exists()
  assert not scratch.exists()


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
