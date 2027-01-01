"""Find a C compiler, build shared libraries, and cache them on disk."""

from __future__ import annotations

import ctypes
import errno
import functools
import hashlib
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..config import config
from ..errors import BackendUnavailable, CCompilerError
from . import runtime_c

_lock = threading.RLock()
_noexec_dirs: set[Path] = set()
_c_bridges: dict[Path, ctypes.CDLL] = {}


def _path_key(path: Path) -> Path:
  try:
    return path.resolve()
  except OSError:
    return path


def _is_mount_noexec(path: Path) -> bool:
  """Return True if `path` sits on a POSIX mount with `ST_NOEXEC` set."""
  st_noexec = getattr(os, "ST_NOEXEC", 0)
  if not st_noexec or not hasattr(os, "statvfs"):
    return False
  try:
    return bool(os.statvfs(path).f_flag & st_noexec)
  except OSError:
    return False


def _is_dir_marked_noexec(path: Path) -> bool:
  key = _path_key(path)
  with _lock:
    if not _noexec_dirs:
      return False
    return key in _noexec_dirs or any(parent in _noexec_dirs for parent in key.parents)


def _try_writable_dir(base: Path) -> bool:
  try:
    base.mkdir(parents=True, exist_ok=True)
    probe = base / f".write-test-{os.getpid()}-{threading.get_ident()}"
    probe.write_bytes(b"")
    probe.unlink()
    return True
  except OSError:
    return False


def _candidate_cache_dirs() -> list[Path]:
  """Ordered, deduplicated candidate cache root directories."""
  uid = os.getuid() if hasattr(os, "getuid") else "user"
  raw: list[Path] = []
  if config.cache_dir:
    raw.append(Path(config.cache_dir).expanduser())
  if sys.platform == "darwin":
    raw.append(Path.home() / "Library" / "Caches" / "parakeet")
  elif os.name == "nt":
    raw.append(Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "parakeet" / "Cache")
  else:
    raw.append(Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "parakeet")
  xdg_runtime = os.environ.get("XDG_RUNTIME_DIR")
  if xdg_runtime:
    raw.append(Path(xdg_runtime).expanduser() / "parakeet")
  raw.append(Path(tempfile.gettempdir()) / f"parakeet-cache-{uid}")
  if sys.platform.startswith("linux") and Path("/dev/shm").is_dir():
    raw.append(Path("/dev/shm") / f"parakeet-cache-{uid}")
  deduped: list[Path] = []
  seen: set[Path] = set()
  for p in raw:
    key = _path_key(p)
    if key not in seen:
      seen.add(key)
      deduped.append(p)
  return deduped


def cache_dir() -> Path:
  first_writable: Path | None = None
  marked_noexec: list[Path] = []
  for base in _candidate_cache_dirs():
    if _is_dir_marked_noexec(base):
      marked_noexec.append(base)
      continue
    if not _try_writable_dir(base):
      continue
    if first_writable is None:
      first_writable = base
    if _is_mount_noexec(base):
      continue
    return base
  if first_writable is not None:
    return first_writable
  for base in marked_noexec:
    if _try_writable_dir(base):
      return base
  fallback = Path(tempfile.gettempdir()) / f"parakeet-cache-{os.getuid() if hasattr(os, 'getuid') else 'user'}"
  fallback.mkdir(parents=True, exist_ok=True)
  return fallback


def core_cache_dir() -> Path:
  """Persistent core/runtime cache namespace (`PARAKEET_CACHE_DIR/core/`).

  Stores compiler-owned support artifacts that survive `clear_cache` by
  default: unified precompiled headers, `-O3` runtime support objects
  (`pool.o`, `gemm.o`, `linalg.o`), threading/CUDA runtime libraries,
  core GPU binaries, and Tier-1 outlined `@core_op` binaries.
  """
  d = cache_dir() / "core"
  d.mkdir(parents=True, exist_ok=True)
  return d


def user_cache_dir() -> Path:
  """User specialization cache namespace (`PARAKEET_CACHE_DIR/user/`).

  Stores compiled user `@par.jit` modules, alpha-canonical CPU worker `.o`
  objects, user CUDA CUBINs, CUDA simulator binaries, and failed-compile dumps.
  """
  d = cache_dir() / "user"
  d.mkdir(parents=True, exist_ok=True)
  return d


def _unlink_tree_files(directory: Path) -> int:
  """Delete every regular file inside `directory` recursively, returning the count removed."""
  removed = 0
  if not directory.is_dir():
    return 0
  for entry in list(directory.iterdir()):
    try:
      if entry.is_file() or entry.is_symlink():
        entry.unlink()
        removed += 1
      elif entry.is_dir():
        removed += _unlink_tree_files(entry)
        shutil.rmtree(entry, ignore_errors=True)
    except OSError:
      pass
  return removed


def _clear_namespace_dir(
  ns_dir: Path,
  *,
  file_patterns: tuple[str, ...],
  subdirs: tuple[str, ...],
  temp_dir_prefixes: tuple[str, ...] = (
    "parakeet_build_",
    "parakeet_pch_",
    "parakeet_pool_",
    "parakeet_gemm_",
    "parakeet_linalg_",
    "parakeet_nvcc_",
  ),
) -> int:
  if not ns_dir.is_dir():
    return 0
  removed = 0
  seen: set[Path] = set()
  for pattern in file_patterns:
    for f in ns_dir.glob(pattern):
      if f in seen:
        continue
      seen.add(f)
      try:
        if f.is_file() or f.is_symlink():
          f.unlink()
          removed += 1
      except OSError:
        pass
  for sub in subdirs:
    removed += _unlink_tree_files(ns_dir / sub)
  for entry in list(ns_dir.iterdir()):
    if entry.is_dir() and any(entry.name.startswith(pref) for pref in temp_dir_prefixes):
      shutil.rmtree(entry, ignore_errors=True)
  return removed


def clear_cache(*, include_core: bool = False) -> int:
  """Delete cached user compiled modules and binaries; returns the number of files removed.

  By default (`include_core=False`) this clears `PARAKEET_CACHE_DIR/user/`
  (and any legacy flat `parakeet_*` / `pk_*` / `failed_*` files directly
  under `PARAKEET_CACHE_DIR`) while preserving `PARAKEET_CACHE_DIR/core/`.
  Pass `include_core=True` to also clear `PARAKEET_CACHE_DIR/core/`
  (precompiled headers, runtime libraries, core GPU binaries, and Tier-1
  `@core_op` binaries) and reset in-memory core cache handles.
  """
  n = 0
  cdir = cache_dir()
  # 1. Clear user/ namespace (modules, workers, frontend specs, device bins, simulator libs, CUBINs, failure dumps).
  n += _clear_namespace_dir(
    cdir / "user",
    file_patterns=("parakeet_*", "pk_*", "failed_*"),
    subdirs=("cuda_cubin", "exec_fallback", "specs", "device_bins", "workers"),
  )
  # 2. Clean any legacy flat files directly in root cache_dir() while preserving subdirs (core/, user/).
  seen_root: set[Path] = set()
  for pattern in ("parakeet_*", "pk_*", "failed_*"):
    for f in cdir.glob(pattern):
      if f in seen_root:
        continue
      seen_root.add(f)
      try:
        if f.is_file() or f.is_symlink():
          f.unlink()
          n += 1
      except OSError:
        pass
  # 3. Optionally clear core/ namespace and reset in-memory core caches so rebuilds work cleanly.
  if include_core:
    hpe_mod = sys.modules.get("parakeet.backends.host_plan_exec")
    if hpe_mod is not None:
      reset_fn = getattr(hpe_mod, "_reset_host_plan_executor_cache", None)
      if callable(reset_fn):
        reset_fn(unload=True)
    n += _clear_namespace_dir(
      cdir / "core",
      file_patterns=("parakeet_*", "pk_*", "failed_*", "core_op_*", "libparakeet_exec_*"),
      subdirs=("cuda_cubin", "core_ops", "exec_fallback"),
    )
    with _lock:
      _runtimes.clear()
      _c_bridges.clear()
      _noexec_dirs.clear()
    api_mod = sys.modules.get("parakeet.api")
    if api_mod is not None:
      for b in list(getattr(api_mod, "_backends", {}).values()):
        b._runtime = None
    cuda_rt_mod = sys.modules.get("parakeet.backends.cuda_rt")
    if cuda_rt_mod is not None:
      loader = getattr(cuda_rt_mod, "_load_cublas_lt", None)
      if loader is not None and hasattr(loader, "cache_clear"):
        loader.cache_clear()
    core_reg = sys.modules.get("parakeet.core_ops.registry")
    if core_reg is not None:
      clear_fn = getattr(core_reg, "clear_core_op_memory_cache", None)
      if callable(clear_fn):
        clear_fn()
  return n


@dataclass(frozen=True)
class Toolchain:
  cc: tuple[str, ...]
  kind: str  # "gcc" | "clang" | "msvc"
  version: str
  flags: tuple[str, ...]

  @property
  def ext(self) -> str:
    return {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")


def _run(cmd: list[str], timeout: float = 120.0) -> subprocess.CompletedProcess:
  return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def _identify(cc: str) -> tuple[str, str] | None:
  try:
    out = _run([cc, "--version"], 20)
  except (OSError, subprocess.TimeoutExpired):
    return None
  text = (out.stdout + out.stderr).strip()
  if out.returncode != 0 and "Microsoft" not in text:
    try:
      out = _run([cc], 20)
      text = (out.stdout + out.stderr).strip()
    except (OSError, subprocess.TimeoutExpired):
      return None
  first = text.splitlines()[0] if text else ""
  low = text.lower()
  if "microsoft" in low:
    return "msvc", first
  if "clang" in low:
    return "clang", first
  if "gcc" in low or "free software foundation" in low:
    return "gcc", first
  return None


def _candidates(cc_setting: str | None = None) -> list[str]:
  setting = config.cc if cc_setting is None else cc_setting
  if setting:
    return [setting]
  names = ["cc", "gcc", "clang"]
  if os.name == "nt":
    names = ["gcc", "clang", "cl"]
  return names


def _accepts(cc: tuple[str, ...], kind: str, flags: list[str]) -> bool:
  with tempfile.TemporaryDirectory(prefix="parakeet_probe_") as d:
    src = Path(d) / "t.c"
    src.write_text("int parakeet_t(void) { return 0; }\n")
    out = Path(d) / ("t.obj" if kind == "msvc" else "t.o")
    if kind == "msvc":
      cmd = [*cc, "/nologo", "/c", str(src), f"/Fo{out}", *flags]
    else:
      cmd = [*cc, "-c", str(src), "-o", str(out), "-Werror", *flags]
    try:
      return _run(cmd, 60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
      return False


def _darwin_arch_flags(kind: str, machine: str | None = None) -> tuple[str, ...]:
  """Return explicit `("-arch", <machine>)` for macOS Clang builds.

  Prevents Rosetta 2 / universal2 `dlopen` architecture mismatches when
  `/usr/bin/clang` defaults to a different slice than the running Python.
  """
  if sys.platform != "darwin" or kind != "clang":
    return ()
  arch = (platform.machine() if machine is None else machine).lower()
  if arch in ("arm64", "x86_64"):
    return ("-arch", arch)
  return ()


_ORIG_IDENTIFY = _identify
_ORIG_ACCEPTS = _accepts
_ORIG_WHICH = shutil.which
_ORIG_SUBPROCESS_RUN = subprocess.run


def _probe_hw_token() -> str:
  """Fast zero-subprocess host CPU/OS token for invalidating cached compiler probes."""
  if sys.platform == "darwin":
    from ..target import _sysctl_int, _sysctl_str

    brand = _sysctl_str("machdep.cpu.brand_string")
    fam = _sysctl_int(("hw.cpufamily",))
    subfam = _sysctl_int(("hw.cpusubfamily",))
    return f"darwin|{brand}|{fam}|{subfam}|{platform.release()}"
  if sys.platform.startswith("linux"):
    return f"linux|{_os_cpu_isa_fingerprint()}|{platform.release()}"
  return f"{sys.platform}|{os.environ.get('PROCESSOR_IDENTIFIER', '')}|{platform.processor()}|{platform.release()}"


def _cc_stat_token(path: str) -> str | None:
  try:
    real = os.path.realpath(path)
    st = os.stat(real)
    return f"{real}|{st.st_size}|{st.st_mtime_ns}"
  except OSError:
    return None


def _probe_disk_get(kind_tag: str, key_str: str):
  try:
    from .spec_cache import decode_envelope

    digest = hashlib.sha256(f"{kind_tag}\0{key_str}".encode()).hexdigest()[:20]
    p = core_cache_dir() / f"parakeet_probe_{kind_tag}_{digest}.prk1"
    if not p.is_file():
      return None
    _, _, payload = decode_envelope(p.read_bytes())
    return payload
  except Exception:  # noqa: BLE001
    return None


def _probe_disk_put(kind_tag: str, key_str: str, payload) -> None:
  try:
    from .spec_cache import _atomic_publish_immutable, encode_envelope

    digest = hashlib.sha256(f"{kind_tag}\0{key_str}".encode()).hexdigest()[:20]
    p = core_cache_dir() / f"parakeet_probe_{kind_tag}_{digest}.prk1"
    _atomic_publish_immutable(p, encode_envelope(payload))
  except Exception:  # noqa: BLE001
    pass


@functools.lru_cache(maxsize=8)
def _probe_compiler(cc_setting: str | None) -> tuple[tuple[str, ...], str, str, str | None, bool, tuple[str, ...]]:
  """Discover and probe compiler binary capabilities once per compiler setting.

  Avoids re-spawning `--version` and flag-probe subprocesses whenever
  `opt_level`, `fast_math`, `portable`, or `cflags` vary within the
  same process, and persists verified probe results under `core/` keyed by
  compiler binary stat metadata and host CPU/OS identity so fresh processes
  skip repeated probe spawns.
  """
  tried = []
  machine = platform.machine().lower()
  live_probe_cacheable = _identify is _ORIG_IDENTIFY and _accepts is _ORIG_ACCEPTS and shutil.which is _ORIG_WHICH
  for name in _candidates(cc_setting):
    path = shutil.which(name) or (name if os.path.exists(name) else None)
    if path is None:
      tried.append(f"{name}: not found")
      continue
    probe_key: str | None = None
    if live_probe_cacheable:
      cc_tok = _cc_stat_token(path)
      if cc_tok is not None:
        probe_key = f"v1|{cc_tok}|{sys.platform}|{machine}|{':'.join(_host_libc_ver())}|{_probe_hw_token()}"
        cached = _probe_disk_get("cc", probe_key)
        if isinstance(cached, tuple) and len(cached) == 6:
          return cached
    ident = _identify(path)
    if ident is None:
      tried.append(f"{name}: could not identify compiler")
      continue
    kind, version = ident
    cc = (path,)
    if kind == "msvc":
      res = (cc, kind, version, None, False, ())
      if probe_key is not None:
        _probe_disk_put("cc", probe_key, res)
      return res
    base_flags = ["-O0", "-std=gnu11", "-fwrapv", "-fno-strict-aliasing", "-fno-math-errno", "-fno-trapping-math", "-w"]
    if os.name != "nt":
      base_flags.append("-fPIC")
    else:
      base_flags += ["-static-libgcc", "-static"]
    base_flags.append("-ffp-contract=off")
    arch_flags = _darwin_arch_flags(kind, machine)
    if arch_flags and _accepts(cc, kind, [*base_flags, *arch_flags]):
      pass
    elif _accepts(cc, kind, base_flags):
      arch_flags = ()
    else:
      tried.append(f"{name}: failed to compile a trivial program")
      continue
    native = "-mcpu=native" if machine in ("arm64", "aarch64") else "-march=native"
    native_flag = native if _accepts(cc, kind, [*arch_flags, native]) else None
    has_simd = _accepts(cc, kind, [*arch_flags, "-fopenmp-simd"])
    res = (cc, kind, version, native_flag, has_simd, arch_flags)
    if probe_key is not None:
      _probe_disk_put("cc", probe_key, res)
    return res
  hint = {
    "darwin": "install the Xcode command line tools with `xcode-select --install`",
    "win32": "install MinGW-w64 gcc or LLVM clang and make sure it is on PATH "
    "(or set PARAKEET_CC to the compiler executable)",
  }.get(sys.platform, "install gcc or clang with your package manager (e.g. `apt install gcc`)")
  raise BackendUnavailable(
    "Parakeet needs a C compiler to generate native code, but none was usable ("
    + "; ".join(tried)
    + f"). To fix this, {hint}. You can point Parakeet at a specific compiler with "
    "parakeet.config.cc or the PARAKEET_CC environment variable, or use backend='python' "
    "to run without compiling."
  )


@functools.lru_cache(maxsize=16)
def _toolchain(
  cc_setting: str | None,
  opt_level: int,
  fast_math: bool,
  cflags: tuple[str, ...],
  portable: bool = False,
) -> Toolchain:
  cc, kind, version, native_flag, has_simd, arch_flags = _probe_compiler(cc_setting)
  if kind == "msvc":
    flags = [f"/O{min(max(opt_level, 0), 2)}", "/LD", "/nologo", "/fp:precise" if not fast_math else "/fp:fast"]
  else:
    flags = [
      f"-O{opt_level}",
      "-std=gnu11",
      "-fwrapv",
      "-fno-strict-aliasing",
      "-fno-math-errno",
      "-fno-trapping-math",
      "-w",
    ]
    if os.name != "nt":
      flags.append("-fPIC")
    else:
      # MinGW: do not depend on compiler runtime DLLs that Python cannot find
      flags += ["-static-libgcc", "-static"]
    flags.append("-ffast-math" if fast_math else "-ffp-contract=off")
    if arch_flags and "-arch" not in cflags:
      flags.extend(arch_flags)
    if native_flag is not None and not portable:
      flags.append(native_flag)
    if has_simd:
      flags.append("-fopenmp-simd")  # honour "#pragma omp simd" (needs no OpenMP runtime)
  return Toolchain(cc, kind, version, tuple(flags) + tuple(cflags))


def get_toolchain() -> Toolchain:
  return _toolchain(config.cc, config.opt_level, config.fast_math, tuple(config.cflags), config.portable)


def _host_libc_ver() -> tuple[str, str]:
  if not sys.platform.startswith("linux"):
    return ("", "")
  lib, ver = platform.libc_ver()
  if lib:
    return (lib, ver)
  # Alpine / musl systems may report ("", "") from platform.libc_ver().
  try:
    for root in (Path("/lib"), Path("/usr/lib")):
      if root.is_dir() and any(root.glob("ld-musl-*.so*")):
        return ("musl", "")
  except OSError:
    pass
  return ("", "")


def _has_native_arch_flag(flags: tuple[str, ...]) -> bool:
  return any(f in ("-march=native", "-mcpu=native", "-mtune=native") for f in flags)


def _extract_native_probe_flags(flags: tuple[str, ...]) -> tuple[str, ...]:
  out: list[str] = []
  i = 0
  while i < len(flags):
    f = flags[i]
    if f == "-arch" and i + 1 < len(flags):
      out.extend((f, flags[i + 1]))
      i += 2
      continue
    if f.startswith(("-march=", "-mcpu=", "-mtune=")):
      out.append(f)
    i += 1
  return tuple(out)


@functools.lru_cache(maxsize=4)
def _os_cpu_isa_fingerprint() -> str:
  """Fallback CPU ISA summary when compiler `-dM -E` probing is unavailable."""
  try:
    if sys.platform.startswith("linux") and Path("/proc/cpuinfo").is_file():
      tokens: set[str] = set()
      ident: list[str] = []
      for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
        if ":" not in line:
          continue
        key, val = (p.strip() for p in line.split(":", 1))
        low = key.lower()
        if low in ("flags", "features"):
          tokens.update(val.split())
        elif low in ("cpu family", "model", "cpu implementer", "cpu architecture", "cpu variant", "cpu part"):
          ident.append(f"{low}={val}")
      summary = "\n".join([*sorted(set(ident)), " ".join(sorted(tokens))])
      if summary.strip():
        return hashlib.sha256(summary.encode("utf-8")).hexdigest()[:16]
    elif sys.platform == "darwin":
      proc = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string", "hw.cpufamily", "hw.cpusubfamily"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
      )
      if proc.returncode == 0 and proc.stdout.strip():
        return hashlib.sha256(proc.stdout.strip().encode("utf-8")).hexdigest()[:16]
  except (OSError, subprocess.TimeoutExpired):
    pass
  return hashlib.sha256((platform.processor() or platform.machine()).encode("utf-8")).hexdigest()[:16]


@functools.lru_cache(maxsize=16)
def _resolve_native_cpu_isa(cc: tuple[str, ...], kind: str, target_flags: tuple[str, ...]) -> str:
  """Resolve `-march=native` / `-mcpu=native` into a deterministic ISA hash.

  Uses the compiler's own predefined target/ISA macros (`-dM -E -x c -`),
  which captures exact enabled vector/architecture extensions (AVX2 vs AVX-512,
  ARMv8.x/SVE/dotprod, etc.) identically across homogeneous cluster nodes while
  isolating heterogeneous nodes sharing an NFS cache from `SIGILL`.
  """
  if kind in ("gcc", "clang"):
    isa_key: str | None = None
    if subprocess.run is _ORIG_SUBPROCESS_RUN and cc:
      cc_tok = _cc_stat_token(cc[0])
      if cc_tok is not None:
        isa_key = (
          f"v1|{cc_tok}|{kind}|{' '.join(target_flags)}|{sys.platform}|{platform.machine().lower()}|{_probe_hw_token()}"
        )
        cached = _probe_disk_get("isa", isa_key)
        if isinstance(cached, str) and cached.startswith("isa:"):
          return cached
    try:
      proc = subprocess.run(
        [*cc, *target_flags, "-dM", "-E", "-x", "c", "-"],
        input="",
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
      )
      if proc.returncode == 0 and proc.stdout:
        macros = sorted(
          line
          for line in proc.stdout.splitlines()
          if line.startswith("#define ")
          and not line.startswith(("#define __DATE__", "#define __TIME__", "#define __TIMESTAMP__", "#define __FILE__"))
        )
        if macros:
          digest = hashlib.sha256("\n".join(macros).encode("utf-8")).hexdigest()[:16]
          out = f"isa:{digest}"
          if isa_key is not None:
            _probe_disk_put("isa", isa_key, out)
          return out
    except (OSError, subprocess.TimeoutExpired):
      pass
  return f"os:{_os_cpu_isa_fingerprint()}"


def _host_target_identity(tc: Toolchain) -> tuple[str, ...]:
  """Return host OS, machine arch, ABI width, libc, and (if native) resolved CPU ISA."""
  libc = ":".join(_host_libc_ver())
  base = (sys.platform, platform.machine().lower(), f"{struct.calcsize('P') * 8}bit", libc)
  if _has_native_arch_flag(tc.flags):
    isa = _resolve_native_cpu_isa(tc.cc, tc.kind, _extract_native_probe_flags(tc.flags))
    return (*base, isa)
  return base


def toolchain_fingerprint(tc: Toolchain | None = None) -> str:
  """Return a stable hex fingerprint of the active host compiler, flags, ABI, and CPU ISA."""
  t = get_toolchain() if tc is None else tc
  parts = [t.kind, t.version, *t.cc, *t.flags, *_host_target_identity(t)]
  return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:16]


def supports_simd_pragmas() -> bool:
  return "-fopenmp-simd" in get_toolchain().flags


def _publish_file(tmp_path: Path, dst: Path) -> None:
  """Atomically publish `tmp_path` to `dst` without clobbering an existing immutable inode."""
  dst.parent.mkdir(parents=True, exist_ok=True)
  try:
    os.link(tmp_path, dst)
  except FileExistsError:
    # Another process already published this content-addressed artifact; keep its
    # immutable inode intact (important on macOS arm64 dyld/AMFI).
    pass
  except OSError:
    if not dst.exists():
      try:
        os.replace(tmp_path, dst)
      except OSError:
        if not dst.exists():
          raise


def _get_prelude_pch(tc: Toolchain, prelude_text: str) -> Path | None:
  """Build or reuse a content-addressed precompiled header for `prelude_text`.

  Returns the `.h.pch` (clang) or `.h.gch` (gcc) path on success, or `None`
  on unsupported toolchains (e.g. MSVC) or any PCH compilation failure so callers
  fall back cleanly to emitting `prelude_text` inline.
  """
  if tc.kind not in ("clang", "gcc"):
    return None
  digest = hashlib.sha256("\0".join([prelude_text, toolchain_fingerprint(tc)]).encode()).hexdigest()[:24]
  cdir = core_cache_dir()
  hdr = cdir / f"parakeet_prelude_{digest}.h"
  pch = cdir / (f"parakeet_prelude_{digest}.h.pch" if tc.kind == "clang" else f"parakeet_prelude_{digest}.h.gch")
  try:
    if pch.exists() and pch.stat().st_size > 0 and hdr.exists():
      return pch
  except OSError:
    pass
  with _lock:
    try:
      if pch.exists() and pch.stat().st_size > 0 and hdr.exists():
        return pch
    except OSError:
      pass
    try:
      with tempfile.TemporaryDirectory(prefix="parakeet_pch_", dir=cdir) as d:
        tmp_hdr = Path(d) / hdr.name
        tmp_hdr.write_text(prelude_text)
        _publish_file(tmp_hdr, hdr)
        tmp_pch = Path(d) / pch.name
        cmd = [*tc.cc, *tc.flags, "-x", "c-header", str(hdr), "-o", str(tmp_pch)]
        proc = _run(cmd, 60)
        if proc.returncode != 0 or not tmp_pch.exists() or tmp_pch.stat().st_size == 0:
          return None
        _publish_file(tmp_pch, pch)
    except (OSError, subprocess.TimeoutExpired):
      return None
    try:
      if pch.exists() and pch.stat().st_size > 0:
        return pch
    except OSError:
      return None
  return None


def _module_support(
  tc: Toolchain, prelude: str, *, uses_gemm: bool = False, uses_linalg: bool = False
) -> tuple[Path | None, tuple[str, ...]]:
  """Compile base runtime support once (and incremental dense/micro GEMM or linalg
  support only when needed), linking private storage into each module alongside a
  single unified precompiled header shared across all modules."""
  if os.name == "nt" or tc.kind not in ("gcc", "clang") or prelude != runtime_c.PRELUDE:
    return _get_prelude_pch(tc, prelude), ()

  # Always compile support objects at full host optimization (get_toolchain()) so
  # hot runtime helpers (allocator, parallel argsort, GEMM/GEMV, linalg) run at
  # -O3 -march=native even when entry orchestration or loop-free wrappers use -O0.
  support_tc = get_toolchain() if config.opt_level > 0 else tc
  declarations = "#define PARAKEET_WORKER_UNIT\n" + prelude
  pool_src = "#define PARAKEET_ENTRY_UNIT\n" + prelude
  cdir = core_cache_dir()
  tc_sig = [toolchain_fingerprint(support_tc)]
  pool_digest = hashlib.sha256("\0".join([pool_src, *tc_sig]).encode()).hexdigest()[:24]
  pool_obj = cdir / f"parakeet_pool_{pool_digest}.o"

  gemm_obj: Path | None = None
  gemm_src = ""
  if uses_gemm:
    gemm_src = "#define PARAKEET_WORKER_UNIT\n#define PARAKEET_GEMM_UNIT\n" + prelude
    gemm_digest = hashlib.sha256("\0".join([gemm_src, *tc_sig]).encode()).hexdigest()[:24]
    gemm_obj = cdir / f"parakeet_gemm_{gemm_digest}.o"

  linalg_obj: Path | None = None
  linalg_src = ""
  if uses_linalg:
    linalg_src = "#define PARAKEET_WORKER_UNIT\n#define PARAKEET_LINALG_UNIT\n" + prelude
    linalg_digest = hashlib.sha256("\0".join([linalg_src, *tc_sig]).encode()).hexdigest()[:24]
    linalg_obj = cdir / f"parakeet_linalg_{linalg_digest}.o"

  def build_obj(stem: str, obj: Path, text: str) -> bool:
    with tempfile.TemporaryDirectory(prefix=f"{stem}_", dir=obj.parent) as d:
      src = Path(d) / "pool.c"
      tmp = Path(d) / obj.name
      src.write_text(text)
      proc = _run([*support_tc.cc, *support_tc.flags, "-c", str(src), "-o", str(tmp)], 60)
      if proc.returncode != 0 or not tmp.is_file():
        return False
      _publish_file(tmp, obj)
      return True

  try:
    tasks: list[tuple[str, Path, str]] = []
    if not (pool_obj.is_file() and pool_obj.stat().st_size):
      tasks.append(("parakeet_pool", pool_obj, pool_src))
    if gemm_obj is not None and not (gemm_obj.is_file() and gemm_obj.stat().st_size):
      tasks.append(("parakeet_gemm", gemm_obj, gemm_src))
    if linalg_obj is not None and not (linalg_obj.is_file() and linalg_obj.stat().st_size):
      tasks.append(("parakeet_linalg", linalg_obj, linalg_src))

    if not tasks:
      pch = _get_prelude_pch(tc, declarations)
    else:
      from concurrent.futures import ThreadPoolExecutor

      # Overlap cold support object builds with the one-time PCH build.
      with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futs = [pool.submit(build_obj, stem, obj, text) for stem, obj, text in tasks]
        pch = _get_prelude_pch(tc, declarations)
        if not all(f.result() for f in futs):
          return None, ()
    if pch is None:
      return None, ()
    obj_list = [str(pool_obj)]
    if gemm_obj is not None:
      obj_list.append(str(gemm_obj))
    if linalg_obj is not None:
      obj_list.append(str(linalg_obj))
    return pch, tuple(obj_list)
  except (OSError, RuntimeError, subprocess.TimeoutExpired):
    return None, ()


def _pch_flags(tc: Toolchain, pch: Path) -> tuple[str, ...]:
  if tc.kind == "clang":
    return ("-include-pch", str(pch))
  if tc.kind == "gcc":
    return ("-include", str(pch.with_suffix("")))
  return ()


def _link_cmd(
  tc: Toolchain, src: Path, out: Path, extra: tuple[str, ...], pre_flags: tuple[str, ...] = ()
) -> list[str]:
  if tc.kind == "msvc":
    return [*tc.cc, *tc.flags, *extra, str(src), f"/Fe{out}", f"/Fo{out.with_suffix('.obj')}"]
  cmd = [*tc.cc, *tc.flags, *pre_flags, "-shared", str(src), "-o", str(out), *extra]
  if sys.platform.startswith("linux"):
    cmd.append("-lm")
  return cmd


def _compile_units(tc: Toolchain, units: tuple[str, str], out: Path, support: Path | None = None) -> bool:
  """Build two units concurrently. Only the generic support unit is cacheable."""
  from concurrent.futures import ThreadPoolExecutor

  def compile_object(name: str, source: str) -> Path | None:
    src = out.parent / f"{name}.c"
    obj = src.with_suffix(".o")
    src.write_text(source)
    proc = _run([*tc.cc, *tc.flags, "-c", str(src), "-o", str(obj)], 600)
    return obj if proc.returncode == 0 else None

  try:
    if support is not None and support.is_file() and support.stat().st_size:
      src = out.parent / "entry.c"
      src.write_text(units[0])
      return _run(_link_cmd(tc, src, out, (str(support),)), 600).returncode == 0 and out.exists()
    with ThreadPoolExecutor(max_workers=1) as pool:
      pending = pool.submit(compile_object, "workers", units[1])
      entry = compile_object("entry", units[0])
      workers = pending.result()
    if entry is None or workers is None:
      return False
    if _run(_link_cmd(tc, entry, out, (str(workers),)), 600).returncode != 0 or not out.exists():
      return False
    if support is not None:
      _publish_file(workers, support)
    return True
  except (OSError, RuntimeError, subprocess.TimeoutExpired):
    # A process or helper thread may be unavailable under resource limits.
    return False


def _worker_tc_key(tc: Toolchain, uses_gemm: bool = False) -> str:
  # All workers compile against the single unified PARAKEET_WORKER_UNIT PCH, so
  # canonical worker .o artifacts are shared across GEMM and non-GEMM modules.
  _ = uses_gemm
  return toolchain_fingerprint(tc)[:12]


def has_cached_worker(syms: list[str], *, uses_gemm: bool = False) -> bool:
  """Return True if at least one canonical CPU worker `.o` in `syms` is already on disk."""
  if not syms or os.name == "nt":
    return False
  try:
    tc = get_toolchain()
  except BackendUnavailable:
    return False
  if tc.kind not in ("gcc", "clang"):
    return False
  cdir = user_cache_dir()
  w_tc_key = _worker_tc_key(tc, uses_gemm)
  for sym in syms:
    p = cdir / f"{sym}_{w_tc_key}.o"
    try:
      if p.is_file() and p.stat().st_size > 0:
        return True
    except OSError:
      pass
  return False


def _compile_split_workers(
  tc: Toolchain,
  entry_src: str,
  worker_specs: list[tuple[str, str]],
  out: Path,
  *,
  entry_opt_level: int | None,
  prelude: str,
  uses_gemm: bool,
  uses_linalg: bool = False,
) -> bool:
  """Compile `entry_src` (at `entry_opt_level` when cold) and all cache-missed
  alpha-canonical CPU workers (at full `tc` optimization) in parallel using shared
  precompiled headers, caching heavy workers individually and batching small misses
  into multi-worker translation units to minimize compiler process spawns."""
  from concurrent.futures import ThreadPoolExecutor

  worker_pch, support = _module_support(tc, prelude, uses_gemm=uses_gemm, uses_linalg=uses_linalg)
  if worker_pch is None or not support:
    return False
  entry_tc = (
    tc
    if entry_opt_level is None
    else _toolchain(config.cc, entry_opt_level, config.fast_math, tuple(config.cflags), config.portable)
  )
  declarations = "#define PARAKEET_WORKER_UNIT\n" + prelude
  entry_pch = worker_pch if entry_tc == tc else _get_prelude_pch(entry_tc, declarations)
  if entry_pch is None:
    return False

  cdir = user_cache_dir()
  w_tc_key = _worker_tc_key(tc, uses_gemm)
  worker_pre = _pch_flags(tc, worker_pch)
  entry_pre = _pch_flags(entry_tc, entry_pch)

  unique_workers: list[tuple[str, str, Path]] = []
  seen_syms: set[str] = set()
  for sym, wsrc in worker_specs:
    if sym in seen_syms:
      continue
    seen_syms.add(sym)
    unique_workers.append((sym, wsrc, cdir / f"{sym}_{w_tc_key}.o"))

  def compile_entry() -> Path | None:
    src = out.parent / "entry.c"
    obj = out.parent / "entry.o"
    src.write_text(entry_src)
    proc = _run([*entry_tc.cc, *entry_tc.flags, *entry_pre, "-c", str(src), "-o", str(obj)], 600)
    return obj if proc.returncode == 0 and obj.is_file() else None

  def compile_worker(item: tuple[str, str, Path]) -> Path | None:
    sym, wsrc, dst = item
    try:
      if dst.is_file() and dst.stat().st_size > 0:
        return dst
    except OSError:
      pass
    src = out.parent / f"{sym}.c"
    tmp = out.parent / f"{sym}.o"
    src.write_text(wsrc)
    proc = _run([*tc.cc, *tc.flags, *worker_pre, "-c", str(src), "-o", str(tmp)], 600)
    if proc.returncode != 0 or not tmp.is_file():
      return None
    _publish_file(tmp, dst)
    return dst if dst.is_file() else tmp

  def compile_worker_batch(batch: list[tuple[str, str, Path]], dst: Path) -> Path | None:
    try:
      if dst.is_file() and dst.stat().st_size > 0:
        return dst
    except OSError:
      pass
    combined = "\n".join(wsrc.replace("parakeet_wctx", f"{sym}_ctx") for sym, wsrc, _ in batch)
    src = out.parent / f"{dst.stem}.c"
    tmp = out.parent / dst.name
    src.write_text(combined)
    proc = _run([*tc.cc, *tc.flags, *worker_pre, "-c", str(src), "-o", str(tmp)], 600)
    if proc.returncode != 0 or not tmp.is_file():
      return None
    _publish_file(tmp, dst)
    return dst if dst.is_file() else tmp

  try:
    resolved: dict[str, Path] = {}
    misses: list[tuple[str, str, Path]] = []
    for w in unique_workers:
      if w[2].is_file() and w[2].stat().st_size > 0:
        resolved[w[0]] = w[2]
      else:
        misses.append(w)

    max_w = max(2, min(8, os.cpu_count() or 2))
    heavy_threshold = 6_000
    heavy_misses = sorted([w for w in misses if len(w[1]) >= heavy_threshold], key=lambda w: -len(w[1]))
    small_misses = sorted([w for w in misses if len(w[1]) < heavy_threshold], key=lambda w: w[0])

    # Keep heavy workers individually compiled/cached (LPT order). Small misses
    # up to one parallel wave stay individually cached (maximizing cross-module
    # parakeet_w_*.o reuse); >= 12 small misses batch into multi-worker units so
    # large models finish in a single parallel wave instead of dozens of cc spawns.
    single_jobs: list[tuple[str, str, Path]] = list(heavy_misses)
    batch_jobs: list[tuple[list[tuple[str, str, Path]], Path]] = []
    if len(small_misses) >= 12:
      n_batches = min(max(1, max_w - 1), max(1, (len(small_misses) + 7) // 8))
      chunk_sz = (len(small_misses) + n_batches - 1) // n_batches
      for off in range(0, len(small_misses), chunk_sz):
        batch = small_misses[off : off + chunk_sz]
        if len(batch) == 1:
          single_jobs.append(batch[0])
          continue
        bkey = hashlib.sha256(",".join(sym for sym, _, _ in batch).encode()).hexdigest()[:16]
        bdst = cdir / f"parakeet_wb_{bkey}_{w_tc_key}.o"
        if bdst.is_file() and bdst.stat().st_size > 0:
          for sym, _, _ in batch:
            resolved[sym] = bdst
        else:
          batch_jobs.append((batch, bdst))
    else:
      single_jobs.extend(small_misses)

    n_jobs = 1 + len(single_jobs) + len(batch_jobs)
    if n_jobs == 1:
      entry_obj = compile_entry()
      ok_workers = True
    else:
      with ThreadPoolExecutor(max_workers=min(n_jobs, max_w)) as pool:
        entry_fut = pool.submit(compile_entry)
        single_futs = [(w[0], pool.submit(compile_worker, w)) for w in single_jobs]
        batch_futs = [([w[0] for w in b], pool.submit(compile_worker_batch, b, d)) for b, d in batch_jobs]
        entry_obj = entry_fut.result()
        ok_workers = True
        for sym, f in single_futs:
          res = f.result()
          if res is None:
            ok_workers = False
          else:
            resolved[sym] = res
        for syms, f in batch_futs:
          res = f.result()
          if res is None:
            ok_workers = False
          else:
            for sym in syms:
              resolved[sym] = res
    if entry_obj is None or not ok_workers:
      return False
    link_objs = list(dict.fromkeys(str(resolved[w[0]]) for w in unique_workers))
    link_inputs = link_objs + list(support)
    cmd = _link_cmd(tc, entry_obj, out, tuple(link_inputs))
    return _run(cmd, 600).returncode == 0 and out.exists()
  except (OSError, RuntimeError, subprocess.TimeoutExpired):
    return False


def compile_shared(
  source: str,
  extra_flags: tuple[str, ...] = (),
  tag: str = "mod",
  opt_level: int | None = None,
  prelude: str | None = None,
  units: tuple[str, str] | None = None,
  uses_gemm: bool = False,
  uses_linalg: bool = False,
  entry_unit: str | None = None,
  worker_specs: list[tuple[str, str]] | None = None,
  entry_opt_level: int | None = None,
  namespace: str = "user",
  output_path: Path | None = None,
  cache_key: str = "",
) -> Path:
  """Compile `source` into a shared library; returns the (cached) path.

  `namespace` selects `"user"` (`PARAKEET_CACHE_DIR/user/`) or `"core"`
  (`PARAKEET_CACHE_DIR/core/`). When `output_path` is supplied, the
  compiled shared library is published directly to that path (e.g. inside
  `core/core_ops/`). Pass `cache_key` to fold external-header or library
  versions into the cache digest.
  """
  if namespace not in ("user", "core"):
    raise ValueError(f"invalid cache namespace {namespace!r}; expected 'user' or 'core'")
  tc = (
    get_toolchain()
    if opt_level is None
    else _toolchain(config.cc, opt_level, config.fast_math, tuple(config.cflags), config.portable)
  )
  support_obj = None
  if tc.kind not in ("gcc", "clang") or os.name == "nt" or extra_flags or namespace == "core":
    units = None
    entry_unit = None
    worker_specs = None
  elif output_path is not None:
    units = None
  digest = hashlib.sha256(
    "\0".join(
      [
        source,
        *(units or ()),
        str(entry_opt_level),
        "1" if (entry_unit is not None and worker_specs) else "0",
        toolchain_fingerprint(tc),
        " ".join(extra_flags),
        cache_key,
      ]
    ).encode()
  ).hexdigest()[:24]
  if output_path is not None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ns_dir = core_cache_dir() if namespace == "core" else user_cache_dir()
    try:
      out.resolve().relative_to(ns_dir.resolve())
      cdir = ns_dir
    except ValueError:
      cdir = out.parent
  else:
    cdir = core_cache_dir() if namespace == "core" else user_cache_dir()
    out = cdir / f"parakeet_{tag}_{digest}{tc.ext}"
  if out.exists() and out.stat().st_size > 0:
    return out
  with _lock:
    if out.exists() and out.stat().st_size > 0:
      return out
    if entry_unit is not None and worker_specs and prelude == runtime_c.PRELUDE:
      with tempfile.TemporaryDirectory(prefix="parakeet_build_", dir=cdir) as d:
        tmp_out = Path(d) / out.name
        if _compile_split_workers(
          tc,
          entry_unit,
          worker_specs,
          tmp_out,
          entry_opt_level=entry_opt_level,
          prelude=prelude,
          uses_gemm=uses_gemm,
          uses_linalg=uses_linalg,
        ):
          _publish_file(tmp_out, out)
          return out
    if units is not None:
      with tempfile.TemporaryDirectory(prefix="parakeet_build_", dir=cdir) as d:
        tmp_out = Path(d) / out.name
        if _compile_units(tc, units, tmp_out, support_obj):
          _publish_file(tmp_out, out)
          return out
      # Retry as one standalone source on toolchains without split-build support.
    pch: Path | None = None
    support = ()
    if prelude is not None and not extra_flags and prelude in source:
      pch, support = _module_support(tc, prelude, uses_gemm=uses_gemm, uses_linalg=uses_linalg)
    with tempfile.TemporaryDirectory(prefix="parakeet_build_", dir=cdir) as d:
      src = Path(d) / f"parakeet_{tag}_{digest}.c"
      tmp_out = Path(d) / out.name
      if pch is not None:
        src.write_text(source.replace(prelude, "", 1))  # type: ignore[arg-type]
        cmd = _link_cmd(tc, src, tmp_out, support, pre_flags=_pch_flags(tc, pch))
      else:
        src.write_text(source)
        cmd = _link_cmd(tc, src, tmp_out, extra_flags)
      try:
        proc = _run(cmd, 600)
      except subprocess.TimeoutExpired:
        raise CCompilerError(f"C compiler timed out: {' '.join(cmd)}") from None
      except OSError as e:
        raise CCompilerError(f"could not run the C compiler ({e}): {' '.join(cmd)}") from None
      if (proc.returncode != 0 or not tmp_out.exists()) and pch is not None:
        # Clean fallback: retry once with full standalone inline prelude.
        src.write_text(source)
        cmd = _link_cmd(tc, src, tmp_out, extra_flags)
        try:
          proc = _run(cmd, 600)
        except subprocess.TimeoutExpired:
          raise CCompilerError(f"C compiler timed out: {' '.join(cmd)}") from None
        except OSError as e:
          raise CCompilerError(f"could not run the C compiler ({e}): {' '.join(cmd)}") from None
      if proc.returncode != 0 or not tmp_out.exists():
        kept = user_cache_dir() / f"failed_{digest}.c"
        try:
          kept.write_text(source)
        except OSError:
          kept = src
        stderr = (proc.stderr or proc.stdout or "").strip()
        tail = "\n".join(stderr.splitlines()[:40])
        raise CCompilerError(
          "the C compiler rejected code generated by Parakeet. This is a bug in Parakeet - "
          "please report it together with the file below.\n"
          f"  command: {' '.join(cmd)}\n  source kept at: {kept}\n{tail}",
          str(kept),
          stderr,
        )
      _publish_file(tmp_out, out)
  return out


def _is_noexec_error(exc: OSError) -> bool:
  """Return True if a `ctypes.CDLL` failure indicates a `noexec` / permission-blocked mount."""
  if isinstance(exc, PermissionError):
    return True
  if getattr(exc, "errno", None) in (errno.EPERM, errno.EACCES):
    return True
  msg = str(exc).lower()
  return any(
    needle in msg
    for needle in (
      "failed to map segment",
      "operation not permitted",
      "permission denied",
      "not allowed to map",
      "noexec",
    )
  )


def _copy_for_exec(src: Path, target_root: Path) -> Path:
  """Copy `src` into an executable fallback cache directory with an immutable content-addressed path."""
  ns = "core" if src.parent.name in ("core", "core_ops") else "user"
  exec_dir = target_root / ns / "exec_fallback"
  exec_dir.mkdir(parents=True, exist_ok=True)
  data = src.read_bytes()
  file_hash = hashlib.sha256(data).hexdigest()[:12]
  dst = exec_dir / f"{src.stem}_{file_hash}{src.suffix}"
  if dst.is_file() and dst.stat().st_size == len(data):
    return dst
  with tempfile.TemporaryDirectory(prefix="parakeet_exec_", dir=exec_dir) as d:
    tmp = Path(d) / dst.name
    tmp.write_bytes(data)
    try:
      os.chmod(tmp, 0o755)
    except OSError:
      pass
    _publish_file(tmp, dst)
  return dst


def load(path: Path) -> ctypes.CDLL:
  try:
    return ctypes.CDLL(str(path))
  except OSError as e:
    if not _is_noexec_error(e):
      raise CCompilerError(f"could not load compiled module {path}: {e}") from None
    with _lock:
      _noexec_dirs.add(_path_key(path.parent))
      if path.parent.name in ("user", "core", "core_ops", "exec_fallback"):
        _noexec_dirs.add(_path_key(path.parent.parent))
    last_err: OSError = e
    for cand in _candidate_cache_dirs():
      if _is_dir_marked_noexec(cand):
        continue
      if not _try_writable_dir(cand) or _is_mount_noexec(cand):
        continue
      try:
        alt_path = _copy_for_exec(path, cand)
      except OSError:
        continue
      try:
        return ctypes.CDLL(str(alt_path))
      except OSError as alt_e:
        if _is_noexec_error(alt_e):
          last_err = alt_e
          with _lock:
            _noexec_dirs.add(_path_key(cand))
          try:
            alt_path.unlink(missing_ok=True)
          except OSError:
            pass
          continue
        raise CCompilerError(f"could not load compiled module {alt_path}: {alt_e}") from None
    raise BackendUnavailable(
      f"could not load compiled module {path} because the cache mount appears to be noexec ({last_err}). "
      "Set PARAKEET_CACHE_DIR to an exec-mounted directory or use backend='python'."
    ) from None


def load_c_bridge(
  c_path: Path | str,
  *,
  tag: str,
  include_dirs: Sequence[Path | str] = (),
  required_headers: Sequence[str] = (),
  extra_flags: tuple[str, ...] = (),
  cache_key: str = "",
  use_dlopen: bool = False,
  namespace: str = "core",
) -> ctypes.CDLL:
  """Compile (cached) and load an optional packaged C bridge shared library.

  Compiles `c_path` into `PARAKEET_CACHE_DIR/<namespace>/` (default
  `"core"`), appends `-I` (or `/I` on MSVC) for `include_dirs` and
  `-ldl` on Linux when `use_dlopen=True`, caches loaded `CDLL` handles
  by resolved artifact path, and translates missing source/headers, missing
  compiler, compile failures, and `noexec` / load errors into
  `BackendUnavailable`.
  """
  src_path = Path(c_path)
  if not src_path.is_file():
    raise BackendUnavailable(f"C bridge source not found for {tag!r}: {src_path}")
  inc_paths = tuple(Path(d) for d in include_dirs)
  for header in required_headers:
    if not any((d / header).is_file() for d in inc_paths):
      searched = ", ".join(str(d) for d in inc_paths) or "<none>"
      raise BackendUnavailable(f"required C header {header!r} for {tag!r} not found in include dirs ({searched})")
  tc = get_toolchain()
  inc_prefix = "/I" if tc.kind == "msvc" else "-I"
  flags_list = [f"{inc_prefix}{d}" for d in inc_paths]
  flags_list.extend(extra_flags)
  if use_dlopen and sys.platform.startswith("linux") and "-ldl" not in flags_list:
    flags_list.append("-ldl")
  flags = tuple(flags_list)
  try:
    source = src_path.read_text(encoding="utf-8")
    artifact = compile_shared(
      source,
      extra_flags=flags,
      tag=tag,
      namespace=namespace,
      cache_key=cache_key,
    )
  except BackendUnavailable:
    raise
  except (CCompilerError, OSError) as e:
    raise BackendUnavailable(f"could not compile C bridge {tag!r}: {e}") from e
  key = _path_key(artifact)
  with _lock:
    cached = _c_bridges.get(key)
    if cached is not None and artifact.exists():
      return cached
    try:
      lib = load(artifact)
    except BackendUnavailable:
      raise
    except (CCompilerError, OSError) as e:
      raise BackendUnavailable(f"could not load C bridge {tag!r}: {e}") from e
    _c_bridges[key] = lib
    return lib


# ---------------------------------------------------------------------------
# threading runtimes
# ---------------------------------------------------------------------------

PARFOR_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)


def _darwin_images() -> list[str]:
  """Return the images loaded in this process, including locally scoped libraries."""
  import ctypes.util

  if hasattr(ctypes.util, "dllist"):
    return ctypes.util.dllist()
  # Python < 3.14 has no ctypes.util.dllist. Use the same dyld enumeration.
  dyld = ctypes.CDLL(None)
  count = dyld._dyld_image_count
  count.restype = ctypes.c_uint32
  get_name = dyld._dyld_get_image_name
  get_name.argtypes = [ctypes.c_uint32]
  get_name.restype = ctypes.c_char_p
  return [os.fsdecode(name) for i in range(count()) if (name := get_name(i))]


def _darwin_loaded_openmp() -> Path | None:
  runtimes = {
    _path_key(Path(name))
    for name in _darwin_images()
    if os.path.basename(name).startswith(("libomp.", "libiomp5.")) and name.endswith(".dylib")
  }
  if len(runtimes) > 1:
    raise BackendUnavailable("multiple OpenMP runtimes are already loaded in this process")
  return next(iter(runtimes), None)


def _openmp_flags(tc: Toolchain) -> list[tuple[str, ...]]:
  if tc.kind == "msvc":
    return [("/openmp",)]
  options: list[tuple[str, ...]] = [("-fopenmp",)]
  if sys.platform == "darwin":
    prefixes = [os.environ.get("CONDA_PREFIX"), "/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"]
    # A wheel may have loaded a private LLVM OpenMP runtime. Even the
    # self-test can abort the process if a second runtime is initialized.
    loaded = _darwin_loaded_openmp() if tc.kind == "clang" else None
    if loaded is not None:
      prefixes.insert(0, str(loaded.parent.parent))
      include = next((Path(p) / "include" for p in prefixes if p and (Path(p) / "include/omp.h").is_file()), None)
      headers = (f"-I{include}",) if include is not None else ()
      # Do not retry with a different library if this link fails.
      return [("-Xclang", "-fopenmp", *headers, str(loaded), "-Xlinker", "-rpath", "-Xlinker", str(loaded.parent))]
    for p in prefixes:
      if p and os.path.exists(os.path.join(p, "include", "omp.h")):
        lib = os.path.join(p, "lib")
        options.append(
          ("-Xclang", "-fopenmp", f"-I{os.path.join(p, 'include')}", f"-L{lib}", "-lomp", f"-Wl,-rpath,{lib}")
        )
  return options


@dataclass
class ThreadRuntime:
  name: str
  lib: ctypes.CDLL | None
  parfor: int  # address of parakeet_rt_parallel_for (0: run chunks serially)


_runtimes: dict[str, ThreadRuntime | str] = {}


def _build_runtime(mode: str) -> ThreadRuntime:
  if mode == "serial":
    return ThreadRuntime("serial", None, 0)
  tc = get_toolchain()
  define = ("/DPARAKEET_PAR=%d" if tc.kind == "msvc" else "-DPARAKEET_PAR=%d") % runtime_c.PAR_MODES[mode]
  variants: list[tuple[str, ...]]
  if mode == "openmp":
    variants = _openmp_flags(tc)
  elif mode == "gcd":
    if sys.platform != "darwin":
      raise BackendUnavailable("the 'gcd' (Grand Central Dispatch) backend is only available on macOS")
    variants = [()]
  elif mode == "threads":
    if os.name == "nt":
      raise BackendUnavailable(
        "the 'threads' backend uses POSIX threads and is not available on Windows; use backend='openmp'"
      )
    variants = [("-pthread",)]
  else:
    raise ValueError(mode)
  last: Exception | None = None
  for extra in variants:
    try:
      path = compile_shared(runtime_c.RUNTIME, (define, *extra), tag=f"rt_{mode}", namespace="core")
      lib = load(path)
      lib.parakeet_rt_probe.restype = ctypes.c_int32
      if lib.parakeet_rt_probe() != 0:
        raise CCompilerError(f"the {mode} threading runtime failed its self-test")
      addr = ctypes.cast(lib.parakeet_rt_parallel_for, ctypes.c_void_p).value or 0
      return ThreadRuntime(mode, lib, addr)
    except CCompilerError as e:
      last = e
  hint = ""
  if mode == "openmp":
    hint = (
      " OpenMP support was not found: on macOS run `brew install libomp`; on Linux install gcc "
      "(libgomp) or clang with libomp; or use backend='multicore' to let Parakeet pick another "
      "threading strategy."
    )
  raise BackendUnavailable(f"the '{mode}' threading backend is not available on this machine.{hint}") from last


def thread_runtime(mode: str) -> ThreadRuntime:
  """Return the runtime for a threading strategy, building it on first use."""
  with _lock:
    hit = _runtimes.get(mode)
    if isinstance(hit, ThreadRuntime):
      return hit
    if isinstance(hit, str):
      raise BackendUnavailable(hit)
    try:
      rt = _build_runtime(mode)
    except BackendUnavailable as e:
      _runtimes[mode] = str(e)
      raise
    _runtimes[mode] = rt
    return rt


def best_thread_runtime() -> ThreadRuntime:
  """The preferred multi-core strategy on this machine.

  A persistent thread pool is preferred because it needs no extra runtime
  library; OpenMP is used where threads are unavailable (Windows)."""
  order = ["openmp", "serial"] if os.name == "nt" else ["threads", "gcd", "openmp", "serial"]
  for mode in order:
    try:
      return thread_runtime(mode)
    except BackendUnavailable:
      continue
  return thread_runtime("serial")


def available_thread_runtimes() -> list[str]:
  out = []
  for mode in ("threads", "gcd", "openmp"):
    try:
      thread_runtime(mode)
      out.append(mode)
    except BackendUnavailable:
      pass
  return out
