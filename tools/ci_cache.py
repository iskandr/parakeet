"""Hardware-fingerprinted CI cache key and pruning helpers for ``PARAKEET_CACHE_DIR``.

Used by ``.github/workflows/ci.yml`` so pull-request jobs can safely reuse
content-addressed compiled ``.so``/``.dylib``/``.dll``/``.o`` binaries built on
cold ``master`` runs without risking cross-CPU ``-march=native`` ``SIGILL`` or
stale precompiled-header timestamp mismatches.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from parakeet.backends import toolchain

_PRUNE_SUFFIXES = (".pch", ".gch", ".exp", ".lib", ".pdb", ".c", ".cpp", ".h", ".tmp", ".lock")
_PRUNE_PREFIXES = ("failed_",)
_PRESERVED_ROOT_SUBDIRS = frozenset({"core", "user"})
_PRESERVED_NESTED_SUBDIRS: dict[str, frozenset[str]] = {
  "core": frozenset({"cuda_cubin", "core_ops"}),
  "user": frozenset({"cuda_cubin", "specs", "device_bins", "workers"}),
}
_RECURSIVE_PRESERVED_SUBDIRS = frozenset({"specs", "device_bins", "workers"})


def _run_text(cmd: list[str], timeout: float = 15.0) -> str:
  try:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
  except (OSError, subprocess.TimeoutExpired):
    return ""
  if proc.returncode != 0:
    return ""
  return proc.stdout.strip()


def _cpu_isa_signature(tc: toolchain.Toolchain) -> str:
  """Return a deterministic CPU/ISA fingerprint matching ``-march=native`` codegen."""
  parts: list[str] = []
  if tc.kind == "gcc":
    native = "-mcpu=native" if platform.machine().lower() in ("arm64", "aarch64") else "-march=native"
    out = _run_text([*tc.cc, native, "-Q", "--help=target"])
    if out:
      keep = [
        line.strip()
        for line in out.splitlines()
        if any(tok in line for tok in ("-march=", "-mtune=", "-mcpu=", "[enabled]"))
      ]
      if keep:
        parts.append("gcc-target:" + "\n".join(keep))

  if not parts and sys.platform.startswith("linux"):
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
      model = ""
      flags = ""
      for line in cpuinfo.read_text(errors="replace").splitlines():
        if not model and line.startswith("model name"):
          model = line.split(":", 1)[1].strip()
        elif not flags and line.startswith("flags"):
          flags = " ".join(sorted(line.split(":", 1)[1].split()))
        if model and flags:
          break
      parts.append(f"linux:{model}|{flags}")

  if sys.platform == "darwin":
    brand = _run_text(["sysctl", "-n", "machdep.cpu.brand_string"])
    feats = _run_text(["sysctl", "-n", "machdep.cpu.features"])
    parts.append(f"darwin:{brand}|{feats}")

  if os.name == "nt":
    parts.append(f"win:{os.environ.get('PROCESSOR_IDENTIFIER', '')}|{platform.processor()}")

  return "\n".join(p for p in parts if p)


def _cxx_signature() -> str:
  """Return C++ compiler version string for cached ``parakeet_cudasim_*`` libraries."""
  for name in ("g++", "clang++", "c++"):
    path = shutil.which(name)
    if path:
      out = _run_text([path, "--version"])
      first = out.splitlines()[0] if out else ""
      return f"{path}:{first}"
  return ""


def compute_cache_key() -> tuple[str, dict[str, str]]:
  """Compute a 16-hex hardware + compiler fingerprint for ``PARAKEET_CACHE_DIR``."""
  tc = toolchain.get_toolchain()
  details = {
    "platform": sys.platform,
    "machine": platform.machine().lower(),
    "image_os": os.environ.get("ImageOS", ""),
    "cc_kind": tc.kind,
    "cc_version": tc.version,
    "cc_cmd": " ".join(tc.cc),
    "cc_flags": " ".join(tc.flags),
    "cxx": _cxx_signature(),
    "isa": _cpu_isa_signature(tc),
  }
  payload = "\0".join(f"{k}={v}" for k, v in sorted(details.items()))
  digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
  return digest, details


def prune_cache_dir(cache_dir: Path) -> tuple[int, int, int]:
  """Remove non-portable or temporary files before uploading a golden CI cache.

  Preserves the unified 2-namespace directory layout (``core/``, ``user/``,
  ``core/cuda_cubin/``, ``core/core_ops/``, ``user/cuda_cubin/``) while
  recursively pruning non-portable precompiled headers (``.pch``/``.gch`` +
  ``parakeet_prelude_*.h``), debug/link side files, failed dumps, and temporary
  build directories (``parakeet_build_*``, ``parakeet_pch_*``, etc.).
  Returns ``(pruned_entries, kept_files, kept_bytes)``.
  """
  if not cache_dir.is_dir():
    return 0, 0, 0

  pruned = 0
  kept = 0
  kept_bytes = 0

  def _prune_dir(target: Path, allowed_subdirs: frozenset[str] | None) -> None:
    nonlocal pruned, kept, kept_bytes
    for entry in list(target.iterdir()):
      if entry.is_dir():
        if allowed_subdirs is None:
          if entry.name.startswith(("parakeet_build_", "parakeet_pch_", "parakeet_nvcc_")):
            shutil.rmtree(entry, ignore_errors=True)
            pruned += 1
          else:
            _prune_dir(entry, None)
        elif entry.name in allowed_subdirs:
          if target == cache_dir:
            nested: frozenset[str] | None = _PRESERVED_NESTED_SUBDIRS.get(entry.name, frozenset())
          elif entry.name in _RECURSIVE_PRESERVED_SUBDIRS:
            nested = None
          else:
            nested = frozenset()
          _prune_dir(entry, nested)
        else:
          shutil.rmtree(entry, ignore_errors=True)
          pruned += 1
        continue
      try:
        size = entry.stat().st_size
      except OSError:
        continue
      name = entry.name
      should_prune = (
        size == 0
        or name.startswith(_PRUNE_PREFIXES)
        or name.endswith(_PRUNE_SUFFIXES)
        or name.startswith(".write-test-")
      )
      if should_prune:
        try:
          entry.unlink()
          pruned += 1
        except OSError:
          pass
      else:
        kept += 1
        kept_bytes += size

  _prune_dir(cache_dir, _PRESERVED_ROOT_SUBDIRS)
  return pruned, kept, kept_bytes


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  sub = parser.add_subparsers(dest="cmd", required=True)

  p_key = sub.add_parser("key", help="Compute hardware + toolchain cache key.")
  p_key.add_argument(
    "--github-output",
    action="store_true",
    help="Write key=<digest> to $GITHUB_OUTPUT if set.",
  )
  p_key.add_argument(
    "--cache-dir",
    type=Path,
    default=None,
    help="If set with $GITHUB_ENV, export PARAKEET_CACHE_DIR=<cache-dir> in UTF-8.",
  )

  p_prune = sub.add_parser("prune", help="Prune non-portable/temp files before saving cache.")
  p_prune.add_argument(
    "cache_dir",
    nargs="?",
    type=Path,
    default=None,
    help="Cache directory to prune (defaults to $PARAKEET_CACHE_DIR or toolchain.cache_dir()).",
  )

  args = parser.parse_args(argv)

  if args.cmd == "key":
    digest, details = compute_cache_key()
    print(f"cache_key={digest}")
    for k in ("platform", "machine", "image_os", "cc_kind", "cc_version", "cc_flags", "cxx"):
      print(f"  {k}: {details[k]}")
    isa_preview = details["isa"].splitlines()[:3]
    print(f"  isa: {' | '.join(isa_preview)} ({len(details['isa'].splitlines())} lines)")
    if args.github_output:
      gh_out = os.environ.get("GITHUB_OUTPUT")
      if gh_out:
        with open(gh_out, "a", encoding="utf-8") as fh:
          fh.write(f"key={digest}\n")
    if args.cache_dir is not None:
      gh_env = os.environ.get("GITHUB_ENV")
      if gh_env:
        with open(gh_env, "a", encoding="utf-8") as fh:
          fh.write(f"PARAKEET_CACHE_DIR={args.cache_dir}\n")
    return 0

  target = args.cache_dir if args.cache_dir is not None else toolchain.cache_dir()
  pruned, kept, kept_bytes = prune_cache_dir(target)
  mb = kept_bytes / (1024 * 1024)
  print(f"pruned={pruned} kept={kept} size={mb:.1f} MiB ({target})")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
