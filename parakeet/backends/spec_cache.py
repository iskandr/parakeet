"""Frontend `@par.jit` specialization disk cache, `BackendArtifactCodec`,
`DeviceBinaryStore`, and multi-process safe bounded LRU eviction (#870).

Architecture
------------
* **Strict 2-namespace separation:** Compiler-owned artifacts live under
  `PARAKEET_CACHE_DIR/core/` and are never evicted by user LRU sweeps.
  User `@par.jit` frontend specializations live under
  `PARAKEET_CACHE_DIR/user/specs/v<ver>-<compiler_fp>/` alongside
  `user/device_bins/<backend_tag>/`.
* **Compact binary envelope (zero external dependencies):**
  `[4B "PRK1"][2B schema_ver][2B flags][4B crc32][marshal.dumps(tree, 4)]`.
  For compiled wrapper shared libraries (`.so` / `.dylib` / `.dll`), the
  envelope is embedded directly inside the compiled binary as exported read-only
  C symbols (`parakeet_spec_meta[]`, `parakeet_spec_meta_len`, and
  `parakeet_get_spec_meta`) — one file, one inode, one `dlopen`, and one
  atomic `os.link` publish.
* **Two-phase keying:** Level-1 `idx/<ab>/<type_key_hash>.idx` holds the small
  candidate list `(static_mask, full_key_hash, guards, entry_id, artifact_kind)`
  so `table.static` promotions, `dim_guards`, `order_guards`, and
  `implicits` resolve without re-elaboration.
* **Multi-process safe bounded LRU eviction:** Soft byte cap
  (`config.cache_max_bytes`, default 512 MiB) evicts oldest-`mtime` entries
  under `user/` down to 80% under a non-blocking single-sweeper file lock
  (`user/.evict.lock`) with a 5-minute safety grace period and orphaned temp
  directory cleanup.
"""

from __future__ import annotations

import builtins
import ctypes
import dataclasses
import dis
import functools
import hashlib
import importlib.metadata
import inspect
import json
import marshal
import math
import os
import re
import secrets
import shutil
import struct
import sys
import threading
import time
import types as pytypes
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .._version import __version__
from ..config import config
from ..errors import SourceLocation
from ..ndtypes import BufType, ScalarType
from ..shape_lattice import DimInfo
from ..syntax import ir
from ..syntax.records import (
  ComplexArrayRecord,
  ComplexScalarRecord,
  ComplexTypeVal,
  Record,
  RecordArrayRecord,
  StructuredRecord,
  StructuredRowRecord,
)
from ..transforms.index_network import Network, OrderGuard
from ..transforms.live_fields import LiveFieldsInfo
from . import toolchain

SPEC_CACHE_MAGIC = b"PRK1"
SPEC_CACHE_SCHEMA_VER = 1
_HEADER_STRUCT = struct.Struct("<4sHHI")
_HEADER_SIZE = _HEADER_STRUCT.size

_DEFAULT_MIN_AGE_S = 300.0  # 5-minute safety grace period for concurrent writers/readers
_ORPHAN_TEMP_AGE_S = 3600.0  # 1-hour age threshold for orphaned build temp dirs
_TOUCH_INTERVAL_S = 3600.0  # throttle os.utime hit touches to once per hour
_EVICT_THROTTLE_S = 30.0  # minimum interval between opportunistic eviction sweeps per process
_MAX_IDX_CANDIDATES = 32

_TEMP_DIR_PREFIXES = (
  "parakeet_build_",
  "parakeet_pch_",
  "parakeet_pool_",
  "parakeet_gemm_",
  "parakeet_linalg_",
  "parakeet_nvcc_",
  "parakeet_probe_",
)

_UNTRACKABLE_BUILTINS = frozenset({"eval", "exec", "globals", "locals", "vars", "__import__"})
_KNOWN_STDLIB_MODULES = frozenset(
  {"builtins", "functools", "itertools", "math", "numpy", "operator", "typing", "collections", "dataclasses"}
)

_compiler_fp_lock = threading.Lock()
_compiler_fp_cache: str | None = None
_evict_time_lock = threading.Lock()
_last_evict_attempt: float = 0.0


class CorruptCacheEntryError(ValueError):
  """Raised when a binary cache envelope fails magic, version, CRC32, or decode checks."""


# ---------------------------------------------------------------------------
# Compact PRK1 binary envelope (12B header + stdlib marshal v4)
# ---------------------------------------------------------------------------


def encode_envelope(payload: Any, *, schema_ver: int = SPEC_CACHE_SCHEMA_VER, flags: int = 0) -> bytes:
  """Encode a pure tuple/primitive tree into a CRC32-checked `PRK1` binary envelope."""
  body = marshal.dumps(payload, 4)
  crc = zlib.crc32(body) & 0xFFFFFFFF
  return _HEADER_STRUCT.pack(SPEC_CACHE_MAGIC, int(schema_ver), int(flags), crc) + body


def decode_envelope(blob: bytes, *, expected_schema: int | None = SPEC_CACHE_SCHEMA_VER) -> tuple[int, int, Any]:
  """Validate and decode a `PRK1` binary envelope -> `(schema_ver, flags, payload)`."""
  if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) < _HEADER_SIZE:
    raise CorruptCacheEntryError("cache envelope too short")
  magic, schema_ver, flags, expected_crc = _HEADER_STRUCT.unpack_from(blob, 0)
  if magic != SPEC_CACHE_MAGIC:
    raise CorruptCacheEntryError(f"invalid cache envelope magic {magic!r}")
  if expected_schema is not None and schema_ver != expected_schema:
    raise CorruptCacheEntryError(f"schema version mismatch: {schema_ver} != {expected_schema}")
  body = bytes(blob[_HEADER_SIZE:])
  actual_crc = zlib.crc32(body) & 0xFFFFFFFF
  if actual_crc != expected_crc:
    raise CorruptCacheEntryError(f"CRC32 mismatch: {actual_crc:#010x} != {expected_crc:#010x}")
  try:
    payload = marshal.loads(body)
  except Exception as exc:  # noqa: BLE001
    raise CorruptCacheEntryError(f"marshal decode failed: {exc}") from exc
  return schema_ver, flags, payload


# ---------------------------------------------------------------------------
# Embedded C metadata symbol formatting & extraction
# ---------------------------------------------------------------------------


def format_embedded_meta_c(meta_bytes: bytes) -> str:
  """Format `meta_bytes` as exported read-only C symbols embedded in a compiled library."""
  n = len(meta_bytes)
  if n == 0:
    return ""
  chunks: list[str] = []
  for off in range(0, n, 24):
    row = meta_bytes[off : off + 24]
    chunks.append("  " + ", ".join(f"0x{b:02x}" for b in row))
  body = ",\n".join(chunks)
  return (
    "\n/* Embedded Parakeet specialization metadata (PRK1 envelope) */\n"
    f"PARAKEET_EXPORT const uint8_t parakeet_spec_meta[{n}] = {{\n{body}\n}};\n"
    f"PARAKEET_EXPORT const uint64_t parakeet_spec_meta_len = {n}ULL;\n"
    "PARAKEET_EXPORT const uint8_t* parakeet_get_spec_meta(uint64_t* out_len) {\n"
    "  if (out_len) *out_len = parakeet_spec_meta_len;\n"
    "  return parakeet_spec_meta;\n"
    "}\n"
  )


def read_embedded_meta(lib: ctypes.CDLL) -> bytes | None:
  """Extract the embedded `PRK1` envelope bytes from a loaded compiled library."""
  getter = getattr(lib, "parakeet_get_spec_meta", None)
  if getter is not None:
    try:
      getter.restype = ctypes.c_void_p
      getter.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
      length = ctypes.c_uint64(0)
      ptr = getter(ctypes.byref(length))
      n = int(length.value)
      if not ptr or n <= 0 or n > 64 * 1024 * 1024:
        return None
      return ctypes.string_at(ptr, n)
    except Exception:  # noqa: BLE001
      return None
  try:
    length_sym = ctypes.c_uint64.in_dll(lib, "parakeet_spec_meta_len")
    n = int(length_sym.value)
    if n <= 0 or n > 64 * 1024 * 1024:
      return None
    buf = (ctypes.c_uint8 * n).in_dll(lib, "parakeet_spec_meta")
    return bytes(buf)
  except Exception:  # noqa: BLE001
    return None


# ---------------------------------------------------------------------------
# Compiler fingerprint & versioned layout
# ---------------------------------------------------------------------------


def _is_editable_install(pkg_root: Path, dist: importlib.metadata.Distribution | None) -> bool:
  repo_root = pkg_root.parent
  if (repo_root / ".git").exists():
    return True
  if dist is None:
    return True
  try:
    direct_url = dist.read_text("direct_url.json")
    if direct_url:
      info = json.loads(direct_url)
      if isinstance(info, dict) and info.get("dir_info", {}).get("editable"):
        return True
  except Exception:  # noqa: BLE001
    pass
  return False


def _compute_compiler_fp() -> str:
  """Compute a compact compiler fingerprint once per process.

  * Installed non-editable wheel: hashes `(__version__, schema_ver, py_minor, RECORD)` (~0.1 ms).
  * Editable / git checkout: fast `stat()` digest over `parakeet/**/*.{py,c,h}` (~1-2 ms).
  """
  pkg_root = Path(__file__).resolve().parents[1]
  h = hashlib.sha256()
  py_ver = f"{sys.version_info[0]}.{sys.version_info[1]}"
  h.update(f"{__version__}\0schema={SPEC_CACHE_SCHEMA_VER}\0py={py_ver}\0".encode())

  dist: importlib.metadata.Distribution | None = None
  try:
    dist = importlib.metadata.distribution("parakeet")
  except importlib.metadata.PackageNotFoundError:
    dist = None

  if dist is not None and not _is_editable_install(pkg_root, dist):
    try:
      rec_text = dist.read_text("RECORD")
      if rec_text:
        h.update(b"wheel_record\0")
        h.update(rec_text.encode("utf-8"))
        return h.hexdigest()[:12]
    except Exception:  # noqa: BLE001
      pass

  # Editable / git checkout: fast os.scandir stat digest over package sources.
  h.update(b"editable_stat\0")
  entries: list[tuple[str, int, int]] = []
  root_str = str(pkg_root)
  stack = [root_str]
  while stack:
    cur = stack.pop()
    try:
      with os.scandir(cur) as it:
        for ent in it:
          name = ent.name
          if ent.is_dir(follow_symlinks=False):
            if name != "__pycache__" and not name.startswith("."):
              stack.append(ent.path)
          elif name.endswith((".py", ".c", ".h")):
            try:
              st = ent.stat(follow_symlinks=False)
              rel = os.path.relpath(ent.path, root_str).replace("\\", "/")
              entries.append((rel, int(st.st_size), int(st.st_mtime_ns)))
            except OSError:
              pass
    except OSError:
      pass
  entries.sort()
  for rel, sz, mtime_ns in entries:
    h.update(f"{rel}:{sz}:{mtime_ns}\n".encode())
  return h.hexdigest()[:12]


def compiler_fp() -> str:
  """Return the process-cached compiler invalidation fingerprint."""
  global _compiler_fp_cache
  val = _compiler_fp_cache
  if val is not None:
    return val
  with _compiler_fp_lock:
    if _compiler_fp_cache is None:
      _compiler_fp_cache = _compute_compiler_fp()
    return _compiler_fp_cache


def _reset_compiler_fp_cache() -> None:
  global _compiler_fp_cache
  with _compiler_fp_lock:
    _compiler_fp_cache = None


def specs_version_tag() -> str:
  return f"v{__version__}-{compiler_fp()}"


def specs_root_dir() -> Path:
  d = toolchain.user_cache_dir() / "specs" / specs_version_tag()
  d.mkdir(parents=True, exist_ok=True)
  return d


def _atomic_write_replace(dst: Path, data: bytes) -> None:
  dst.parent.mkdir(parents=True, exist_ok=True)
  tmp = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.tmp"
  try:
    tmp.write_bytes(data)
    os.replace(tmp, dst)
  except OSError:
    try:
      tmp.unlink(missing_ok=True)
    except OSError:
      pass


def _atomic_publish_immutable(dst: Path, data: bytes) -> None:
  """Atomically publish an immutable content-addressed file via `os.link`."""
  dst.parent.mkdir(parents=True, exist_ok=True)
  try:
    if dst.is_file() and dst.stat().st_size > 0:
      return
  except OSError:
    pass
  tmp = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.tmp"
  try:
    tmp.write_bytes(data)
    toolchain._publish_file(tmp, dst)
  finally:
    try:
      tmp.unlink(missing_ok=True)
    except OSError:
      pass


def _touch_if_stale(path: Path, *, interval_s: float = _TOUCH_INTERVAL_S) -> None:
  """Update `mtime` at most once per `interval_s` seconds (default: 1 hour)."""
  try:
    st = path.stat()
    now = time.time()
    if now - st.st_mtime >= interval_s:
      os.utime(path, (now, now))
  except OSError:
    pass


# ---------------------------------------------------------------------------
# DeviceBinaryStore (backend-agnostic GPU / accelerator artifact store)
# ---------------------------------------------------------------------------


def _sanitize_tag(tag: str) -> str:
  cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag).strip("_")
  return cleaned or "default"


class DeviceBinaryStore:
  """Content-addressed on-disk store under `user/device_bins/<backend>/<ab>/`.

  Used by CUDA (CUBINs / PTX / kernel sources), Metal (`MTLBinaryArchive` /
  MSL sources), and future accelerator backends with zero cache-core changes.
  """

  def __init__(self, backend_tag: str, *, root_fn: Callable[[], Path] | None = None) -> None:
    self.backend_tag = _sanitize_tag(backend_tag)
    self._root_fn = root_fn

  def base_dir(self) -> Path:
    base = self._root_fn() if self._root_fn is not None else toolchain.user_cache_dir()
    d = base / "device_bins" / self.backend_tag
    d.mkdir(parents=True, exist_ok=True)
    return d

  def path_for(self, digest: str, *, ext: str = ".bin") -> Path:
    shard = digest[:2] if len(digest) >= 2 else "00"
    return self.base_dir() / shard / f"{digest}{ext}"

  def put(self, digest: str, data: bytes, *, ext: str = ".bin") -> Path:
    dst = self.path_for(digest, ext=ext)
    if data:
      _atomic_publish_immutable(dst, data)
    return dst

  def put_text(self, text: str, *, ext: str = ".src") -> str:
    raw = text.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:24]
    self.put(digest, raw, ext=ext)
    return digest

  def get(self, digest: str, *, ext: str = ".bin") -> bytes | None:
    path = self.path_for(digest, ext=ext)
    try:
      data = path.read_bytes()
      if data:
        _touch_if_stale(path)
        return data
    except OSError:
      pass
    return None

  def get_text(self, digest: str, *, ext: str = ".src") -> str | None:
    raw = self.get(digest, ext=ext)
    if raw is None:
      return None
    try:
      return raw.decode("utf-8")
    except UnicodeDecodeError:
      return None


# ---------------------------------------------------------------------------
# Fast bytecode + transitive dependency fingerprinting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CodeAnalysis:
  digest: str
  trackable: bool
  global_names: frozenset[str]
  bare_globals: frozenset[str]
  attr_chains: tuple[tuple[str, tuple[tuple[str, ...], ...]], ...]


def _hash_scalar_val(h: hashlib._Hash, val: Any) -> None:
  if val is None:
    h.update(b"N\0")
  elif val is Ellipsis:
    h.update(b"E\0")
  elif isinstance(val, (bool, np.bool_)):
    h.update(b"B1\0" if bool(val) else b"B0\0")
  elif isinstance(val, (int, np.integer)):
    h.update(f"I{type(val).__qualname__}:{int(val)}\0".encode())
  elif isinstance(val, (float, np.floating)):
    fv = float(val)
    h.update(f"F{type(val).__qualname__}:".encode())
    if math.isnan(fv):
      h.update(b"nan\0")
    else:
      h.update(struct.pack("!d", fv))
      h.update(b"\0")
  elif isinstance(val, (complex, np.complexfloating)):
    h.update(f"C{type(val).__qualname__}:".encode())
    _hash_scalar_val(h, float(val.real))
    _hash_scalar_val(h, float(val.imag))
  elif isinstance(val, str):
    h.update(b"S")
    h.update(val.encode("utf-8"))
    h.update(b"\0")
  elif isinstance(val, bytes):
    h.update(b"Y")
    h.update(val)
    h.update(b"\0")
  else:
    h.update(f"U{type(val).__qualname__}\0".encode())


def _hash_code_const(h: hashlib._Hash, const: Any) -> bool:
  if const is None or const is Ellipsis or isinstance(const, (bool, int, float, complex, str, bytes)):
    _hash_scalar_val(h, const)
    return True
  if isinstance(const, tuple):
    h.update(b"T(")
    ok = True
    for item in const:
      ok = _hash_code_const(h, item) and ok
    h.update(b")")
    return ok
  if isinstance(const, frozenset):
    h.update(b"Z(")
    ok = True
    parts: list[bytes] = []
    for item in const:
      sub = hashlib.sha256()
      ok = _hash_code_const(sub, item) and ok
      parts.append(sub.digest())
    for d in sorted(parts):
      h.update(d)
    h.update(b")")
    return ok
  if isinstance(const, pytypes.CodeType):
    sub = _analyze_code(const)
    h.update(b"subcode:")
    h.update(sub.digest.encode("ascii"))
    h.update(b"\0")
    return sub.trackable
  h.update(f"const_other:{type(const).__qualname__}\0".encode())
  return False


@functools.lru_cache(maxsize=2048)
def _analyze_code(code: pytypes.CodeType) -> _CodeAnalysis:
  """Fast bytecode analysis cached once per immutable Python `CodeType`."""
  h = hashlib.sha256()
  trackable = True

  fname = code.co_filename or ""
  if not fname or (fname.startswith("<") and not fname.startswith("<parakeet.")):
    # Dynamically exec'd / eval'd / REPL code cannot be soundly cached across processes.
    trackable = False

  h.update(b"code\0")
  h.update(fname.encode("utf-8", errors="surrogateescape"))
  h.update(b"\0")
  h.update(f"{code.co_firstlineno}\0".encode())
  h.update(code.co_code)
  h.update(b"\0")
  if hasattr(code, "co_linetable"):
    h.update(code.co_linetable)
    h.update(b"\0")
  meta = (
    code.co_argcount,
    code.co_posonlyargcount,
    code.co_kwonlyargcount,
    code.co_flags,
    code.co_varnames,
    code.co_names,
    code.co_freevars,
    code.co_cellvars,
  )
  h.update(repr(meta).encode("utf-8"))
  h.update(b"\0")

  global_names: set[str] = set()
  bare_globals: set[str] = set()
  chains_map: dict[str, set[tuple[str, ...]]] = {}

  for const in code.co_consts:
    if isinstance(const, pytypes.CodeType):
      sub = _analyze_code(const)
      h.update(b"sub:")
      h.update(sub.digest.encode("ascii"))
      h.update(b"\0")
      trackable = trackable and sub.trackable
      global_names.update(sub.global_names)
      bare_globals.update(sub.bare_globals)
      for gname, chs in sub.attr_chains:
        chains_map.setdefault(gname, set()).update(chs)
    else:
      trackable = _hash_code_const(h, const) and trackable

  instrs = list(dis.get_instructions(code))
  n_instr = len(instrs)
  idx = 0
  while idx < n_instr:
    ins = instrs[idx]
    op = ins.opname
    if op in ("IMPORT_NAME", "IMPORT_FROM"):
      trackable = False
      idx += 1
      continue
    if op in ("LOAD_GLOBAL", "LOAD_NAME") and isinstance(ins.argval, str):
      gname = ins.argval
      global_names.add(gname)
      if gname in _UNTRACKABLE_BUILTINS or gname == "getattr":
        # Dynamic attribute or namespace access: inspect getattr conservatively
        if gname == "getattr":
          trackable = False
      j = idx + 1
      chain: list[str] = []
      while j < n_instr and instrs[j].opname in ("LOAD_ATTR", "LOAD_METHOD"):
        if isinstance(instrs[j].argval, str):
          chain.append(instrs[j].argval)
        j += 1
      if chain:
        chains_map.setdefault(gname, set()).add(tuple(chain))
        idx = j
        continue
      bare_globals.add(gname)
    idx += 1

  sorted_chains = tuple((gname, tuple(sorted(chs))) for gname, chs in sorted(chains_map.items()))
  return _CodeAnalysis(
    digest=h.hexdigest()[:24],
    trackable=trackable,
    global_names=frozenset(global_names),
    bare_globals=frozenset(bare_globals),
    attr_chains=sorted_chains,
  )


def _is_known_module(mod_name: str | None) -> bool:
  if not mod_name:
    return False
  return mod_name in _KNOWN_STDLIB_MODULES or mod_name.startswith(("numpy.", "parakeet."))


@dataclass(frozen=True)
class JitDepFingerprint:
  """Transitive bytecode + dependency digest for a `@par.jit` specialization."""

  sha: str
  trackable: bool
  globals_map: dict[int, tuple[str, str | None]]
  visited_fn_ids: frozenset[int]
  live_classes: dict[tuple[str, str], type]


def _collect_key_classes(key: tuple, out_classes: list[type]) -> None:
  tag = key[0]
  if tag == "rec":
    rec = key[1]
    if isinstance(rec, (Record, RecordArrayRecord)):
      out_classes.append(rec.cls)
    _collect_key_classes(key[2], out_classes)
  elif tag in ("t", "sl", "bm", "partial"):
    for item in key[1:]:
      _collect_key_classes(item, out_classes)
  elif tag == "fn" and isinstance(key[3], tuple):
    for _, k in key[3]:
      _collect_key_classes(k, out_classes)
    if len(key) > 4:
      for k in key[4]:
        _collect_key_classes(k, out_classes)
      for _, k in key[5]:
        _collect_key_classes(k, out_classes)


def fingerprint_jit_callable(
  fn: pytypes.FunctionType,
  arg_keys: tuple,
  cell_keys: tuple,
) -> JitDepFingerprint:
  """Fast transitive bytecode + closure + global + record-schema fingerprinter.

  Reuses per-`CodeType` cached bytecode analysis (~20-50 us) and conservatively
  returns `trackable=False` whenever any transitive dependency is dynamically
  `exec`'d, mutable (`dict`/`list`/`set`), an opaque custom object, or an
  untrackable C callable.
  """
  from .. import lib, prims
  from ..frontend import signature as sig

  active: set[int] = set()
  memo: dict[tuple[int, bool], tuple[str, bool]] = {}
  globals_map: dict[int, tuple[str, str | None]] = {}
  visited_fn_ids: set[int] = set()
  live_classes: dict[tuple[str, str], type] = {}

  globals_map[id(fn.__globals__)] = ("self", None)

  def _reg_globals(f: pytypes.FunctionType) -> None:
    gid = id(f.__globals__)
    if gid in globals_map:
      return
    mod_name = f.__module__
    mod = sys.modules.get(mod_name) if isinstance(mod_name, str) else None
    if mod is not None and getattr(mod, "__dict__", None) is f.__globals__:
      globals_map[gid] = ("module", mod_name)

  def _reg_class(cls: type) -> None:
    mod = getattr(cls, "__module__", "") or ""
    qn = getattr(cls, "__qualname__", cls.__name__)
    live_classes[(mod, qn)] = cls

  def _fp_type(cls: type) -> tuple[str, bool]:
    _reg_class(cls)
    if cls in (dict, tuple, list, set, frozenset, pytypes.SimpleNamespace, int, float, bool, str, bytes, object):
      h = hashlib.sha256(f"builtin_type:{cls.__module__}:{cls.__qualname__}\0".encode())
      return h.hexdigest(), True
    if _is_known_module(getattr(cls, "__module__", None)):
      h = hashlib.sha256()
      h.update(f"known_type:{cls.__module__}:{cls.__qualname__}\0".encode())
      df = getattr(cls, "__dataclass_fields__", None)
      if isinstance(df, dict):
        h.update(repr(tuple(df.keys())).encode("utf-8"))
      return h.hexdigest(), True

    oid = id(cls)
    if oid in active:
      return hashlib.sha256(f"cycle_cls:{cls.__module__}:{cls.__qualname__}\0".encode()).hexdigest(), True
    cached = memo.get((oid, True))
    if cached is not None:
      return cached
    active.add(oid)
    try:
      h = hashlib.sha256()
      ok = True
      h.update(f"user_cls:{cls.__module__}:{cls.__qualname__}\0".encode())
      # Walk MRO (excluding object) so inherited fields/methods invalidate properly.
      for base in cls.__mro__:
        if base is object:
          continue
        if _is_known_module(getattr(base, "__module__", None)):
          h.update(f"base_known:{base.__module__}:{base.__qualname__}\0".encode())
          continue
        h.update(f"base:{base.__module__}:{base.__qualname__}\0".encode())
        if dataclasses.is_dataclass(base):
          h.update(b"dc_fields:")
          for f in dataclasses.fields(base):
            h.update(f"{f.name}:{f.type!r}:".encode())
            if f.default is not dataclasses.MISSING:
              d_sha, d_ok = _fp_val(f.default, as_global=False)
              h.update(d_sha.encode("ascii"))
              ok = ok and d_ok
            if f.default_factory is not dataclasses.MISSING:
              df_sha, df_ok = _fp_val(f.default_factory, as_global=False)
              h.update(df_sha.encode("ascii"))
              ok = ok and df_ok
            h.update(b"\0")
        ann = base.__dict__.get("__annotations__")
        if isinstance(ann, dict):
          h.update(b"ann:")
          for ak in sorted(ann.keys()):
            h.update(f"{ak}:{ann[ak]!r}\0".encode())
        slots = base.__dict__.get("__slots__")
        if slots is not None:
          h.update(f"slots:{slots!r}\0".encode())
        for attr_name in sorted(base.__dict__.keys()):
          if attr_name in (
            "__dict__",
            "__weakref__",
            "__doc__",
            "__module__",
            "__firstlineno__",
            "__static_attributes__",
            "__annotations__",
            "__annotate__",
            "__annotate_func__",
            "__dataclass_fields__",
            "__dataclass_params__",
            "__match_args__",
            "__slots__",
            "__orig_bases__",
            "__parameters__",
            "__parakeet_record__",
            "__parakeet_result__",
          ):
            continue
          raw_attr = base.__dict__[attr_name]
          if isinstance(raw_attr, (staticmethod, classmethod)):
            raw_attr = raw_attr.__func__
          elif isinstance(raw_attr, property):
            raw_attr = raw_attr.fget
          if raw_attr is None:
            continue
          if isinstance(raw_attr, pytypes.FunctionType):
            # Ignore dataclass-synthesized dunder methods whose co_filename is "<string>"
            if dataclasses.is_dataclass(base) and attr_name in (
              "__init__",
              "__repr__",
              "__eq__",
              "__hash__",
              "__lt__",
              "__le__",
              "__gt__",
              "__ge__",
              "__setattr__",
              "__delattr__",
              "__replace__",
            ):
              continue
            m_sha, m_ok = _fp_function(raw_attr, skip_closure_leaves=False)
            h.update(f"m:{attr_name}:".encode())
            h.update(m_sha.encode("ascii"))
            ok = ok and m_ok
          elif isinstance(raw_attr, (bool, int, float, str, bytes, type(None), tuple, frozenset, np.generic, np.dtype)):
            v_sha, v_ok = _fp_val(raw_attr, as_global=False)
            h.update(f"a:{attr_name}:".encode())
            h.update(v_sha.encode("ascii"))
            ok = ok and v_ok
          elif isinstance(raw_attr, type):
            if raw_attr is not cls:
              t_sha, t_ok = _fp_type(raw_attr)
              h.update(f"t:{attr_name}:".encode())
              h.update(t_sha.encode("ascii"))
              ok = ok and t_ok
          elif not attr_name.startswith("__"):
            # Mutable / opaque class attribute (e.g. list/dict/custom instance)
            v_sha, v_ok = _fp_val(raw_attr, as_global=False)
            h.update(f"o:{attr_name}:".encode())
            h.update(v_sha.encode("ascii"))
            ok = ok and v_ok
      res = (h.hexdigest(), ok)
      memo[(oid, True)] = res
      return res
    finally:
      active.discard(oid)

  def _fp_function(f: pytypes.FunctionType, *, skip_closure_leaves: bool) -> tuple[str, bool]:
    visited_fn_ids.add(id(f))
    if f in sig.STAGED or lib.lookup(f) is not None or getattr(f, "__parakeet_lib_fn__", False):
      return hashlib.sha256(f"staged_fn:{f.__module__}:{f.__qualname__}\0".encode()).hexdigest(), True

    oid = id(f)
    mkey = (oid, skip_closure_leaves)
    if oid in active:
      return hashlib.sha256(f"cycle_fn:{f.__module__}:{f.__qualname__}\0".encode()).hexdigest(), True
    cached = memo.get(mkey)
    if cached is not None:
      return cached

    active.add(oid)
    try:
      _reg_globals(f)
      ca = _analyze_code(f.__code__)
      h = hashlib.sha256()
      trackable = ca.trackable
      h.update(b"pyfn\0")
      h.update(str(f.__qualname__).encode("utf-8"))
      h.update(b"\0")
      h.update(ca.digest.encode("ascii"))
      h.update(b"\0")

      if f.__defaults__:
        h.update(b"defs\0")
        for dv in f.__defaults__:
          d_sha, d_ok = _fp_val(dv, as_global=False)
          h.update(d_sha.encode("ascii"))
          trackable = trackable and d_ok
      if f.__kwdefaults__:
        h.update(b"kwdefs\0")
        for k in sorted(f.__kwdefaults__.keys()):
          h.update(k.encode("utf-8"))
          h.update(b"=")
          d_sha, d_ok = _fp_val(f.__kwdefaults__[k], as_global=False)
          h.update(d_sha.encode("ascii"))
          trackable = trackable and d_ok

      if f.__code__.co_freevars:
        h.update(b"closure\0")
        cells = f.__closure__ or ()
        for cname, cell in zip(f.__code__.co_freevars, cells):
          h.update(cname.encode("utf-8"))
          h.update(b":")
          try:
            cval = cell.cell_contents
          except ValueError:
            h.update(b"unbound\0")
            continue
          if skip_closure_leaves and isinstance(cval, (bool, int, float, np.generic, np.ndarray)):
            # Top-level closure scalar/array leaves are already typed in cell_keys (and
            # any static promotion is guarded in full_key_hash), so changing a runtime
            # captured scalar/array value without changing code still hits or re-keys cleanly.
            leaves_tmp: list = []
            try:
              ck = sig.classify(cval, leaves_tmp)
            except Exception:  # noqa: BLE001
              trackable = False
              continue
            h.update(f"cell_leaf:{sig.describe(ck)}\0".encode())
            continue
          c_sha, c_ok = _fp_val(cval, as_global=False)
          h.update(c_sha.encode("ascii"))
          trackable = trackable and c_ok

      g = f.__globals__
      is_parakeet_lib = bool(g.get("__parakeet_lib__"))
      bdict = builtins.__dict__
      chains_dict = dict(ca.attr_chains)
      h.update(b"globals\0")
      for gname in sorted(ca.global_names):
        h.update(gname.encode("utf-8"))
        h.update(b":")
        if gname in g:
          obj = g[gname]
          if gname in _UNTRACKABLE_BUILTINS and obj is bdict.get(gname):
            h.update(b"dynamic_builtin\0")
            trackable = False
            continue
          if isinstance(obj, pytypes.ModuleType):
            if gname in ca.bare_globals:
              m_sha, m_ok = _fp_val(obj, as_global=True)
              h.update(m_sha.encode("ascii"))
              trackable = trackable and m_ok
            chains = chains_dict.get(gname, ())
            if not chains and gname not in ca.bare_globals and not _is_known_module(obj.__name__):
              h.update(b"untracked_mod\0")
              trackable = False
            for chain in chains:
              h.update(b"attr:")
              h.update(".".join(chain).encode("utf-8"))
              h.update(b"=")
              cur: Any = obj
              missing = False
              for attr in chain:
                try:
                  cur = getattr(cur, attr)
                except AttributeError:
                  missing = True
                  break
                if not isinstance(cur, (pytypes.ModuleType, type)):
                  break
              if missing:
                h.update(b"missing\0")
              else:
                a_sha, a_ok = _fp_val(cur, as_global=False)
                h.update(a_sha.encode("ascii"))
                trackable = trackable and a_ok
          else:
            v_sha, v_ok = _fp_val(obj, as_global=not is_parakeet_lib)
            h.update(v_sha.encode("ascii"))
            trackable = trackable and v_ok
            if isinstance(obj, type) and gname in chains_dict:
              for chain in chains_dict[gname]:
                h.update(b"clsattr:")
                h.update(".".join(chain).encode("utf-8"))
                h.update(b"=")
                cur = obj
                missing = False
                for attr in chain:
                  try:
                    cur = inspect.getattr_static(cur, attr) if isinstance(cur, type) else getattr(cur, attr)
                  except AttributeError:
                    missing = True
                    break
                  if isinstance(cur, (staticmethod, classmethod)):
                    cur = cur.__func__
                  if not isinstance(cur, (pytypes.ModuleType, type)):
                    break
                if missing:
                  h.update(b"missing\0")
                else:
                  a_sha, a_ok = _fp_val(cur, as_global=False)
                  h.update(a_sha.encode("ascii"))
                  trackable = trackable and a_ok
        elif gname in bdict:
          if gname in _UNTRACKABLE_BUILTINS:
            h.update(b"dynamic_builtin\0")
            trackable = False
          else:
            h.update(b"builtin\0")
        else:
          h.update(b"unbound_global\0")

      res = (h.hexdigest(), trackable)
      memo[mkey] = res
      return res
    finally:
      active.discard(oid)

  def _fp_val(obj: Any, *, as_global: bool) -> tuple[str, bool]:
    h = hashlib.sha256()
    if obj is None or obj is Ellipsis or isinstance(obj, (str, bytes)):
      _hash_scalar_val(h, obj)
      return h.hexdigest(), True
    if isinstance(obj, (bool, int, float, np.generic)):
      if as_global:
        leaves_tmp: list = []
        try:
          k = sig.classify(obj, leaves_tmp)
        except Exception:  # noqa: BLE001
          return h.hexdigest(), False
        # Global scalar type is tracked here; runtime value passes via Implicit leaf
        # and static-promoted globals are checked by Implicit._match().
        h.update(f"gscalar:{sig.describe(k)}\0".encode())
        return h.hexdigest(), True
      _hash_scalar_val(h, obj)
      return h.hexdigest(), True
    if isinstance(obj, complex):
      _hash_scalar_val(h, obj)
      return h.hexdigest(), True
    if isinstance(obj, np.ndarray):
      if as_global:
        if not obj.flags.writeable and obj.ndim == 1 and 1 <= obj.shape[0] <= 65536:
          h.update(f"ro_garr:{obj.dtype.str}:{obj.shape!r}:".encode())
          h.update(np.ascontiguousarray(obj).tobytes())
          return h.hexdigest(), True
        # Mutable global ndarray: runtime pointer/shape passes via Implicit, but
        # writeable global ndarrays are safe as runtime leaves ONLY when not mutated
        # into different layouts (which Implicit checks).
        leaves_tmp = []
        try:
          k = sig.classify(obj, leaves_tmp)
        except Exception:  # noqa: BLE001
          return h.hexdigest(), False
        h.update(f"garr:{sig.describe(k)}\0".encode())
        return h.hexdigest(), True
      if not obj.flags.writeable:
        h.update(f"ro_arr:{obj.dtype.str}:{obj.shape!r}:".encode())
        h.update(np.ascontiguousarray(obj).tobytes())
        return h.hexdigest(), True
      return h.hexdigest(), False
    if getattr(obj, "__parakeet_core_op__", False):
      h.update(f"core_op:{obj.op_id}:{obj.policy}:{obj.max_inline_ops}\0".encode())
      sub_sha, sub_ok = _fp_function(obj.fn, skip_closure_leaves=False)
      h.update(sub_sha.encode("ascii"))
      return h.hexdigest(), sub_ok
    if hasattr(obj, "__parakeet_fn__") and isinstance(obj.__parakeet_fn__, pytypes.FunctionType):
      h.update(b"parakeet_fn\0")
      sub_sha, sub_ok = _fp_function(obj.__parakeet_fn__, skip_closure_leaves=False)
      h.update(sub_sha.encode("ascii"))
      return h.hexdigest(), sub_ok
    if isinstance(obj, pytypes.FunctionType):
      return _fp_function(obj, skip_closure_leaves=False)
    if isinstance(obj, functools.partial):
      h.update(b"partial\0")
      sub_sha, ok = _fp_val(obj.func, as_global=False)
      h.update(sub_sha.encode("ascii"))
      for a in obj.args:
        a_sha, a_ok = _fp_val(a, as_global=False)
        h.update(a_sha.encode("ascii"))
        ok = ok and a_ok
      for k in sorted((obj.keywords or {}).keys()):
        h.update(k.encode("utf-8"))
        h.update(b"=")
        v_sha, v_ok = _fp_val(obj.keywords[k], as_global=False)
        h.update(v_sha.encode("ascii"))
        ok = ok and v_ok
      return h.hexdigest(), ok
    if isinstance(obj, pytypes.MethodType):
      h.update(b"method\0")
      f_sha, f_ok = _fp_val(obj.__func__, as_global=False)
      s_sha, s_ok = _fp_val(obj.__self__, as_global=False)
      h.update(f_sha.encode("ascii"))
      h.update(s_sha.encode("ascii"))
      return h.hexdigest(), f_ok and s_ok
    if (
      isinstance(obj, (prims.UFunc, np.ufunc, pytypes.BuiltinFunctionType, pytypes.BuiltinMethodType))
      or getattr(obj, "__parakeet_lib_fn__", False)
      or lib.lookup(obj) is not None
    ):
      ident = (
        type(obj).__module__,
        type(obj).__qualname__,
        getattr(obj, "name", None) or getattr(obj, "__name__", None) or repr(obj),
      )
      h.update(f"builtin_op:{ident!r}\0".encode())
      return h.hexdigest(), True
    if isinstance(obj, ScalarType):
      h.update(f"scalar_type:{obj.name}:{int(obj.weak)}\0".encode())
      return h.hexdigest(), True
    if isinstance(obj, np.dtype):
      h.update(f"np_dtype:{obj.str}\0".encode())
      return h.hexdigest(), True
    if isinstance(obj, type):
      return _fp_type(obj)
    if isinstance(obj, tuple):
      h.update(b"tuple(")
      ok = True
      for item in obj:
        i_sha, i_ok = _fp_val(item, as_global=False)
        h.update(i_sha.encode("ascii"))
        ok = ok and i_ok
      h.update(b")")
      return h.hexdigest(), ok
    if isinstance(obj, frozenset):
      h.update(b"frozenset(")
      ok = True
      parts: list[str] = []
      for item in obj:
        i_sha, i_ok = _fp_val(item, as_global=False)
        parts.append(i_sha)
        ok = ok and i_ok
      for p in sorted(parts):
        h.update(p.encode("ascii"))
      h.update(b")")
      return h.hexdigest(), ok
    if isinstance(obj, pytypes.ModuleType):
      if _is_known_module(obj.__name__):
        h.update(f"known_mod:{obj.__name__}\0".encode())
        return h.hexdigest(), True
      h.update(f"user_mod:{obj.__name__}\0".encode())
      return h.hexdigest(), False
    # Mutable containers (list/dict/set), custom object instances, or opaque C callables:
    # conservatively decline persistent disk caching.
    h.update(f"opaque:{type(obj).__module__}:{type(obj).__qualname__}\0".encode())
    return h.hexdigest(), False

  root_sha, ok = _fp_function(fn, skip_closure_leaves=True)
  h_total = hashlib.sha256()
  h_total.update(root_sha.encode("ascii"))

  # Also fingerprint every user class referenced in arg_keys / cell_keys (dataclasses,
  # RecordArray schemas, @par.record classes, methods) so schema/method edits invalidate!
  key_classes: list[type] = []
  for k in arg_keys:
    _collect_key_classes(k, key_classes)
  for _, k in cell_keys:
    _collect_key_classes(k, key_classes)
  seen_cls_ids: set[int] = set()
  for cls in key_classes:
    cid = id(cls)
    if cid in seen_cls_ids:
      continue
    seen_cls_ids.add(cid)
    c_sha, c_ok = _fp_type(cls)
    h_total.update(b"argcls:")
    h_total.update(c_sha.encode("ascii"))
    ok = ok and c_ok

  return JitDepFingerprint(
    sha=h_total.hexdigest()[:24],
    trackable=ok,
    globals_map=globals_map,
    visited_fn_ids=frozenset(visited_fn_ids),
    live_classes=live_classes,
  )


# ---------------------------------------------------------------------------
# Canonicalization & serialization of type keys, guards, specs, and errors
# ---------------------------------------------------------------------------


def _serialize_dtype(dt: np.dtype | None) -> Any:
  if dt is None:
    return None
  if dt.names is not None and dt.fields is not None:
    fields_ser = tuple((str(name), _serialize_dtype(dt.fields[name][0]), int(dt.fields[name][1])) for name in dt.names)
    return ("sd", fields_ser, int(dt.itemsize), bool(dt.isalignedstruct))
  if dt.subdtype is not None:
    base_dt, shape = dt.subdtype
    return ("sub", _serialize_dtype(base_dt), tuple(int(x) for x in shape))
  return ("s", dt.str)


def _deserialize_dtype(raw: Any) -> np.dtype | None:
  if raw is None:
    return None
  kind = raw[0]
  if kind == "s":
    return np.dtype(raw[1])
  if kind == "sub":
    return np.dtype((_deserialize_dtype(raw[1]), tuple(int(x) for x in raw[2])))
  if kind == "sd":
    fields_raw, itemsize, aligned = raw[1], int(raw[2]), bool(raw[3])
    return np.dtype(
      {
        "names": [str(n) for n, _, _ in fields_raw],
        "formats": [_deserialize_dtype(fdt) for _, fdt, _ in fields_raw],
        "offsets": [int(off) for _, _, off in fields_raw],
        "itemsize": itemsize,
      },
      align=aligned,
    )
  if kind == "d":
    # Legacy descr encoding fallback
    def _unfreeze(x: Any) -> Any:
      if isinstance(x, tuple):
        return tuple(_unfreeze(i) for i in x)
      return x

    return np.dtype([_unfreeze(item) for item in raw[1]], align=bool(raw[2]))
  raise CorruptCacheEntryError(f"unknown serialized dtype kind {kind!r}")


def _serialize_scalar_type(t: ScalarType) -> tuple[str, bool]:
  return (t.name, bool(t.weak))


def _deserialize_scalar_type(raw: tuple[str, bool]) -> ScalarType:
  return ScalarType(str(raw[0]), bool(raw[1]))


def _serialize_layout(layout: Any) -> Any:
  if isinstance(layout, str):
    return layout
  if isinstance(layout, tuple):
    return tuple(int(x) if isinstance(x, int) else _serialize_layout(x) for x in layout)
  raise TypeError(f"unserializable layout {layout!r}")


def _serialize_sig_key(key: tuple, fn_fp_cache: dict[int, tuple[str, bool]] | None = None) -> tuple | None:
  """Convert a `signature.classify` key to a deterministic marshal-safe tuple,
  or `None` if the key contains an untrackable identity/reference."""
  from .. import lib, prims
  from ..frontend import signature as sig

  tag = key[0]
  if tag == "s":
    t = key[1]
    if isinstance(t, ScalarType):
      return ("s", t.name, bool(t.weak))
    return None
  if tag == "c":
    t, val = key[1], key[2]
    if isinstance(val, np.generic):
      val = val.item()
    if isinstance(val, float) and math.isnan(val):
      return ("c_nan", t.name, bool(t.weak))
    if isinstance(val, (bool, int, float, str, bytes, type(None))):
      return ("c", t.name, bool(t.weak), type(val).__name__, val)
    return None
  if tag == "a":
    t, rank, layout, ones = key[1], int(key[2]), _serialize_layout(key[3]), tuple(bool(b) for b in key[4])
    fixed = tuple(None if d is None else int(d) for d in key[5]) if len(key) > 5 else None
    return ("a", t.name, rank, layout, ones, fixed)
  if tag == "n":
    return ("n",)
  if tag == "e":
    return ("e",)
  if tag == "r":
    return ("r",)
  if tag == "str":
    return ("str", str(key[1]))
  if tag == "literal_int":
    return ("literal_int", int(key[1]))
  if tag == "set":
    return ("set", tuple(sorted((str(tk), v) for tk, v in key[1])))
  if tag == "t":
    items = []
    for sub in key[1:]:
      s = _serialize_sig_key(sub, fn_fp_cache)
      if s is None:
        return None
      items.append(s)
    return ("t", *items)
  if tag == "sl":
    items = []
    for sub in key[1:]:
      s = _serialize_sig_key(sub, fn_fp_cache)
      if s is None:
        return None
      items.append(s)
    return ("sl", *items)
  if tag == "bm":
    s1 = _serialize_sig_key(key[1], fn_fp_cache)
    s2 = _serialize_sig_key(key[2], fn_fp_cache)
    return None if (s1 is None or s2 is None) else ("bm", s1, s2)
  if tag == "partial":
    s1 = _serialize_sig_key(key[1], fn_fp_cache)
    s2 = _serialize_sig_key(key[2], fn_fp_cache)
    s3 = _serialize_sig_key(key[3], fn_fp_cache)
    return None if (s1 is None or s2 is None or s3 is None) else ("partial", s1, s2, s3)
  if tag == "ty":
    tv = key[1]
    if isinstance(tv, ScalarType):
      return ("ty_s", tv.name, bool(tv.weak))
    if isinstance(tv, ComplexTypeVal):
      return ("ty_c", tv.elt.name, bool(tv.weak))
    if tv in (bool, int, float):
      return ("ty_py", tv.__name__)
    return None
  if tag == "rec":
    rec = key[1]
    sub = _serialize_sig_key(key[2], fn_fp_cache)
    if sub is None:
      return None
    srec = _serialize_record_descriptor(rec)
    if srec is None:
      return None
    return ("rec", srec, sub)
  if tag == "fn":
    code = key[1]
    ca = _analyze_code(code)
    if not ca.trackable:
      return None
    if isinstance(key[3], tuple):
      c_items = []
      for cname, ck in key[3]:
        sck = _serialize_sig_key(ck, fn_fp_cache)
        if sck is None:
          return None
        c_items.append((str(cname), sck))
      d_items = ()
      kw_items = ()
      if len(key) > 4:
        d_list = []
        for dk in key[4]:
          sdk = _serialize_sig_key(dk, fn_fp_cache)
          if sdk is None:
            return None
          d_list.append(sdk)
        d_items = tuple(d_list)
        kw_list = []
        for kwn, kwk in key[5]:
          skwk = _serialize_sig_key(kwk, fn_fp_cache)
          if skwk is None:
            return None
          kw_list.append((str(kwn), skwk))
        kw_items = tuple(kw_list)
      return ("fn_cl", ca.digest, tuple(c_items), d_items, kw_items)
    # Non-closure function passed as argument: fingerprint its transitive deps too!
    ref = key[3]
    fn_obj = ref.obj if isinstance(ref, sig.Ref) else None
    if isinstance(fn_obj, pytypes.FunctionType):
      fp = fingerprint_jit_callable(fn_obj, (), ())
      if not fp.trackable:
        return None
      return ("fn_ref", ca.digest, fp.sha)
    return None
  if tag == "unbound":
    return ("unbound",)
  if tag == "o":
    ref = key[1]
    obj = ref.obj if isinstance(ref, sig.Ref) else ref
    if (
      isinstance(obj, (prims.UFunc, np.ufunc, pytypes.BuiltinFunctionType, pytypes.BuiltinMethodType))
      or getattr(obj, "__parakeet_lib_fn__", False)
      or lib.lookup(obj) is not None
    ):
      return (
        "o_builtin",
        type(obj).__module__,
        type(obj).__qualname__,
        str(getattr(obj, "name", None) or getattr(obj, "__name__", None) or repr(obj)),
      )
    if isinstance(obj, pytypes.ModuleType) and _is_known_module(obj.__name__):
      return ("o_mod", obj.__name__)
    if isinstance(obj, type) and _is_known_module(getattr(obj, "__module__", None)):
      return ("o_type", obj.__module__, obj.__qualname__)
    return None
  return None


def _deserialize_sig_key(raw: tuple, live_classes: dict[tuple[str, str], type]) -> tuple:
  """Deserialize a persisted runtime-leaf `type_key` (used for `Implicit.type_key`)."""
  tag = raw[0]
  if tag == "s":
    return ("s", ScalarType(str(raw[1]), bool(raw[2])))
  if tag == "c":
    return ("c", ScalarType(str(raw[1]), bool(raw[2])), raw[4])
  if tag == "c_nan":
    return ("c", ScalarType(str(raw[1]), bool(raw[2])), float("nan"))
  if tag == "a":
    elt = ScalarType(str(raw[1]), False)
    rank = int(raw[2])
    layout = raw[3]
    ones = tuple(bool(b) for b in raw[4])
    fixed = raw[5]
    if fixed is not None:
      return ("a", elt, rank, layout, ones, tuple(None if d is None else int(d) for d in fixed))
    return ("a", elt, rank, layout, ones)
  if tag == "n":
    return ("n",)
  if tag == "e":
    return ("e",)
  if tag == "r":
    return ("r",)
  if tag == "str":
    return ("str", str(raw[1]))
  if tag == "literal_int":
    return ("literal_int", int(raw[1]))
  if tag == "set":
    return ("set", frozenset(raw[1]))
  if tag == "t":
    return ("t", *(_deserialize_sig_key(sub, live_classes) for sub in raw[1:]))
  if tag == "sl":
    return ("sl", *(_deserialize_sig_key(sub, live_classes) for sub in raw[1:]))
  if tag == "rec":
    rec = _deserialize_record_descriptor(raw[1], live_classes)
    return ("rec", rec, _deserialize_sig_key(raw[2], live_classes))
  raise CorruptCacheEntryError(f"cannot deserialize sig_key tag {tag!r}")


def _serialize_record_descriptor(rec: Any) -> tuple | None:
  if type(rec) is Record:
    cls = rec.cls
    if cls is dict:
      return ("Rec", "builtins", "dict", tuple(str(n) for n in rec.names))
    if cls is pytypes.SimpleNamespace:
      return ("Rec", "types", "SimpleNamespace", tuple(str(n) for n in rec.names))
    mod = getattr(cls, "__module__", "") or ""
    qn = getattr(cls, "__qualname__", cls.__name__)
    return ("Rec", mod, qn, tuple(str(n) for n in rec.names))
  if type(rec) is RecordArrayRecord:
    cls = rec.cls
    mod = getattr(cls, "__module__", "") or ""
    qn = getattr(cls, "__qualname__", cls.__name__)
    return ("RecArr", mod, qn, tuple(str(n) for n in rec.names), int(rec.rank), _serialize_dtype(rec.dtype))
  if type(rec) is StructuredRecord:
    return ("Struct", _serialize_dtype(rec.dtype), tuple(str(n) for n in rec.names), int(rec.rank))
  if type(rec) is StructuredRowRecord:
    return ("StructRow", _serialize_dtype(rec.dtype), tuple(str(n) for n in rec.names))
  if type(rec) is ComplexArrayRecord:
    return ("CplxArr", _serialize_dtype(rec.dtype), int(rec.rank))
  if type(rec) is ComplexScalarRecord:
    return ("CplxSc", _serialize_dtype(rec.dtype), bool(rec.python_complex))
  return None


def _resolve_class(mod_name: str, qualname: str, live_classes: dict[tuple[str, str], type]) -> type:
  if mod_name == "builtins" and qualname == "dict":
    return dict
  if mod_name == "types" and qualname == "SimpleNamespace":
    return pytypes.SimpleNamespace
  hit = live_classes.get((mod_name, qualname))
  if hit is not None:
    return hit
  if "<locals>" in qualname:
    raise CorruptCacheEntryError(f"local class {mod_name}.{qualname} not present in live call context")
  mod = sys.modules.get(mod_name)
  if mod is None:
    raise CorruptCacheEntryError(f"module {mod_name!r} not loaded for class {qualname!r}")
  obj: Any = mod
  for part in qualname.split("."):
    obj = getattr(obj, part)
  if not isinstance(obj, type):
    raise CorruptCacheEntryError(f"{mod_name}.{qualname} resolved to non-type {type(obj).__name__}")
  return obj


def _deserialize_record_descriptor(raw: tuple, live_classes: dict[tuple[str, str], type]) -> Any:
  tag = raw[0]
  if tag == "Rec":
    cls = _resolve_class(str(raw[1]), str(raw[2]), live_classes)
    return Record(cls, tuple(str(n) for n in raw[3]))
  if tag == "RecArr":
    cls = _resolve_class(str(raw[1]), str(raw[2]), live_classes)
    return RecordArrayRecord(cls, tuple(str(n) for n in raw[3]), int(raw[4]), _deserialize_dtype(raw[5]))
  if tag == "Struct":
    dt = _deserialize_dtype(raw[1])
    assert dt is not None
    return StructuredRecord(dt, tuple(str(n) for n in raw[2]), int(raw[3]))
  if tag == "StructRow":
    dt = _deserialize_dtype(raw[1])
    assert dt is not None
    return StructuredRowRecord(dt, tuple(str(n) for n in raw[2]))
  if tag == "CplxArr":
    dt = _deserialize_dtype(raw[1])
    assert dt is not None
    return ComplexArrayRecord(dt, int(raw[2]))
  if tag == "CplxSc":
    dt = _deserialize_dtype(raw[1])
    assert dt is not None
    return ComplexScalarRecord(dt, bool(raw[2]))
  raise CorruptCacheEntryError(f"unknown record descriptor tag {tag!r}")


def serialize_result_spec(spec: tuple, live_classes: dict[tuple[str, str], type]) -> tuple | None:
  """Serialize `Elaborated.result_spec` to a compact marshal-safe tuple tree."""
  tag = spec[0]
  if tag == "s":
    return ("s", spec[1].name, bool(spec[1].weak))
  if tag == "a":
    ro = bool(len(spec) > 3 and spec[3])
    return ("a", spec[1].name, int(spec[2]), ro)
  if tag == "n":
    return ("n",)
  if tag == "r":
    return ("r",)
  if tag == "static":
    val = spec[1]
    if val is None or val is Ellipsis or isinstance(val, (bool, int, float, str, bytes)):
      if isinstance(val, float) and math.isnan(val):
        return ("static_nan",)
      if val is Ellipsis:
        return ("static_ell",)
      return ("static", val)
    return None
  if tag == "t":
    items = []
    for sub in spec[1:]:
      s = serialize_result_spec(sub, live_classes)
      if s is None:
        return None
      items.append(s)
    return ("t", *items)
  if tag == "rec":
    rec = spec[1]
    # Ensure class will be resolvable on disk reload (either module-level or in live_classes)
    if isinstance(rec, (Record, RecordArrayRecord)):
      cls = rec.cls
      mod = getattr(cls, "__module__", "") or ""
      qn = getattr(cls, "__qualname__", cls.__name__)
      if cls not in (dict, pytypes.SimpleNamespace) and "<locals>" in qn and (mod, qn) not in live_classes:
        return None
    srec = _serialize_record_descriptor(rec)
    sub = serialize_result_spec(spec[2], live_classes)
    if srec is None or sub is None:
      return None
    return ("rec", srec, sub)
  if tag == "byte_rows":
    sub = serialize_result_spec(spec[1], live_classes)
    return None if sub is None else ("byte_rows", sub)
  if tag == "sorted_rows":
    sub = serialize_result_spec(spec[2], live_classes)
    return None if sub is None else ("sorted_rows", bool(spec[1]), sub)
  if tag == "local_dict":
    sub = serialize_result_spec(spec[1], live_classes)
    return None if sub is None else ("local_dict", sub)
  return None


def deserialize_result_spec(raw: tuple, live_classes: dict[tuple[str, str], type]) -> tuple:
  tag = raw[0]
  if tag == "s":
    return ("s", ScalarType(str(raw[1]), bool(raw[2])))
  if tag == "a":
    elt = ScalarType(str(raw[1]), False)
    rank = int(raw[2])
    return ("a", elt, rank, True) if raw[3] else ("a", elt, rank)
  if tag == "n":
    return ("n",)
  if tag == "r":
    return ("r",)
  if tag == "static":
    return ("static", raw[1])
  if tag == "static_nan":
    return ("static", float("nan"))
  if tag == "static_ell":
    return ("static", Ellipsis)
  if tag == "t":
    return ("t", *(deserialize_result_spec(sub, live_classes) for sub in raw[1:]))
  if tag == "rec":
    rec = _deserialize_record_descriptor(raw[1], live_classes)
    return ("rec", rec, deserialize_result_spec(raw[2], live_classes))
  if tag == "byte_rows":
    return ("byte_rows", deserialize_result_spec(raw[1], live_classes))
  if tag == "sorted_rows":
    return ("sorted_rows", bool(raw[1]), deserialize_result_spec(raw[2], live_classes))
  if tag == "local_dict":
    return ("local_dict", deserialize_result_spec(raw[1], live_classes))
  raise CorruptCacheEntryError(f"unknown result_spec tag {tag!r}")


def serialize_loc(loc: SourceLocation | None) -> tuple | None:
  if loc is None:
    return None
  return (
    str(loc.filename),
    int(loc.lineno),
    int(loc.col),
    None if loc.end_col is None else int(loc.end_col),
    str(loc.function),
  )


def deserialize_loc(raw: tuple | None) -> SourceLocation | None:
  if raw is None:
    return None
  return SourceLocation(
    filename=str(raw[0]),
    lineno=int(raw[1]),
    col=int(raw[2]),
    end_col=None if raw[3] is None else int(raw[3]),
    function=str(raw[4]),
  )


def serialize_errors(errors: Sequence[ir.ErrorInfo]) -> tuple:
  out = []
  for err in errors:
    out.append(
      (
        str(err.exc),
        str(err.fmt),
        serialize_loc(err.loc),
        tuple(serialize_loc(cl) for cl in err.context_locs),
      )
    )
  return tuple(out)


def deserialize_errors(raw: tuple) -> list[ir.ErrorInfo]:
  out: list[ir.ErrorInfo] = []
  for item in raw:
    ctx = tuple(cl for raw_cl in item[3] if (cl := deserialize_loc(raw_cl)) is not None)
    out.append(ir.ErrorInfo(exc=str(item[0]), fmt=str(item[1]), loc=deserialize_loc(item[2]), context_locs=ctx))
  return out


def serialize_static_mask(static: frozenset) -> tuple:
  items: list[tuple] = []
  for entry in static:
    if isinstance(entry, int):
      items.append((0, int(entry)))
    elif isinstance(entry, tuple) and len(entry) == 2:
      items.append((1, int(entry[0]), int(entry[1])))
    else:
      raise TypeError(f"unexpected static leaf entry {entry!r}")
  items.sort()
  return tuple(items)


def deserialize_static_mask(raw: tuple) -> frozenset:
  out: set[Any] = set()
  for entry in raw:
    if entry[0] == 0:
      out.add(int(entry[1]))
    elif entry[0] == 1:
      out.add((int(entry[1]), int(entry[2])))
    else:
      raise CorruptCacheEntryError(f"bad static mask entry {entry!r}")
  return frozenset(out)


def serialize_dim_guards(dim_guards: Sequence[tuple]) -> tuple:
  return tuple(
    (int(li), int(ax), int(info.lo), None if info.hi is None else int(info.hi), int(info.align))
    for li, ax, info in dim_guards
  )


def deserialize_dim_guards(raw: tuple) -> tuple[tuple[int, int, DimInfo], ...]:
  return tuple(
    (int(li), int(ax), DimInfo(int(lo), None if hi is None else int(hi), int(al))) for li, ax, lo, hi, al in raw
  )


def _freeze_tree(tree: Any) -> Any:
  if tree is None or isinstance(tree, int):
    return tree
  if isinstance(tree, tuple):
    return tuple(_freeze_tree(x) for x in tree)
  raise TypeError(f"unexpected contraction tree node {tree!r}")


def serialize_order_guards(guards: Sequence[OrderGuard]) -> tuple | None:
  out = []
  for g in guards:
    net = g.network
    factors = tuple(tuple(sorted(int(x) for x in f)) for f in net.factors)
    output = tuple(sorted(int(x) for x in net.output))
    widths = tuple(int(w) for w in net.widths)
    dims = tuple(("i", int(d)) if isinstance(d, int) else ("t", int(d[0]), int(d[1])) for d in g.dimensions)
    try:
      orig = _freeze_tree(g.original)
      chosen = _freeze_tree(g.chosen)
    except TypeError:
      return None
    out.append(((factors, output, bool(net.ordered), widths), dims, orig, chosen))
  return tuple(out)


def deserialize_order_guards(raw: tuple) -> tuple[OrderGuard, ...]:
  out: list[OrderGuard] = []
  for net_raw, dims_raw, orig, chosen in raw:
    factors_raw, output_raw, ordered, widths_raw = net_raw
    net = Network(
      factors=tuple(frozenset(int(x) for x in f) for f in factors_raw),
      output=frozenset(int(x) for x in output_raw),
      ordered=bool(ordered),
      widths=tuple(int(w) for w in widths_raw),
    )
    dims = tuple(int(d[1]) if d[0] == "i" else (int(d[1]), int(d[2])) for d in dims_raw)
    out.append(OrderGuard(net, dims, orig, chosen))
  return tuple(out)


def serialize_live_fields(lf: LiveFieldsInfo) -> tuple:
  return (
    int(lf.param_count),
    tuple(sorted(lf.all_buf_params)),
    tuple(sorted(lf.read_params)),
    tuple(sorted(lf.written_params)),
    tuple(sorted(lf.shape_only_params)),
    tuple(sorted(lf.live_params)),
    tuple(sorted(lf.dead_params)),
    tuple(sorted(lf.read_buf_params)),
    tuple(sorted(lf.written_buf_params)),
    tuple(sorted(lf.live_buf_params)),
    tuple(sorted(lf.dead_buf_params)),
    tuple(tuple(sorted(s)) for s in lf.result_param_aliases),
  )


def deserialize_live_fields(raw: tuple) -> LiveFieldsInfo:
  return LiveFieldsInfo(
    param_count=int(raw[0]),
    all_buf_params=frozenset(int(x) for x in raw[1]),
    read_params=frozenset(int(x) for x in raw[2]),
    written_params=frozenset(int(x) for x in raw[3]),
    shape_only_params=frozenset(int(x) for x in raw[4]),
    live_params=frozenset(int(x) for x in raw[5]),
    dead_params=frozenset(int(x) for x in raw[6]),
    read_buf_params=frozenset(int(x) for x in raw[7]),
    written_buf_params=frozenset(int(x) for x in raw[8]),
    live_buf_params=frozenset(int(x) for x in raw[9]),
    dead_buf_params=frozenset(int(x) for x in raw[10]),
    result_param_aliases=tuple(frozenset(int(x) for x in s) for s in raw[11]),
  )


def serialize_implicits(
  implicits: Sequence[Any],
  dep_fp: JitDepFingerprint,
  root_fn: pytypes.FunctionType,
) -> tuple | None:
  """Serialize `Elaborated.implicits` soundly, returning `None` if any implicit is untrackable."""
  from ..frontend import signature as sig

  self_gid = id(root_fn.__globals__)
  out: list[tuple] = []
  for imp in implicits:
    key = imp.key
    n_leaves = sig.count_leaves(imp.type_key)
    static_ser = serialize_static_mask(imp.static)
    if isinstance(key, tuple) and len(key) == 3 and key[0] == "global":
      _, g_id, name = key
      owner = dep_fp.globals_map.get(g_id)
      if owner is None:
        if g_id == self_gid:
          owner = ("self", None)
        else:
          getter = imp.getter
          if (
            isinstance(getter, pytypes.FunctionType)
            and getter.__defaults__
            and isinstance(getter.__defaults__[0], dict)
          ):
            g = getter.__defaults__[0]
            mod_name = g.get("__name__")
            if isinstance(mod_name, str) and getattr(sys.modules.get(mod_name), "__dict__", None) is g:
              owner = ("module", mod_name)
      if owner is None:
        return None
      if n_leaves == 0 and not imp.static:
        out.append(("global_id", owner[0], owner[1], str(name)))
      else:
        stk = _serialize_sig_key(imp.type_key)
        if stk is None:
          return None
        out.append(("global_val", owner[0], owner[1], str(name), stk, static_ser))
    elif isinstance(key, tuple) and len(key) == 2 and key[0] == "char_lut":
      dt_name, fill, pairs = key[1]
      stk = _serialize_sig_key(imp.type_key)
      if stk is None:
        return None
      out.append(
        (
          "char_lut",
          str(dt_name),
          fill,
          tuple((int(b), v) for b, v in pairs),
          stk,
          static_ser,
        )
      )
    elif isinstance(key, tuple) and len(key) >= 2 and key[0] in ("default", "kwdefault", "const"):
      # Zero-leaf function/constant defaults/consts belonging to visited functions are already
      # fingerprinted by dep_fp and need no runtime leaf.
      if n_leaves == 0 and not imp.static and key[1] in dep_fp.visited_fn_ids:
        continue
      return None
    else:
      return None
  return tuple(out)


def deserialize_implicits(
  raw: tuple,
  root_fn: pytypes.FunctionType,
  live_classes: dict[tuple[str, str], type],
) -> list[Any]:
  """Reconstruct live `Implicit` guards from serialized descriptors."""
  from ..frontend import signature as sig
  from ..frontend.elab import Implicit

  out: list[Implicit] = []
  for item in raw:
    kind = item[0]
    if kind in ("global_id", "global_val"):
      owner_kind, owner_mod, name = str(item[1]), item[2], str(item[3])
      if owner_kind == "self":
        g = root_fn.__globals__
      elif owner_kind == "module" and isinstance(owner_mod, str):
        mod = sys.modules.get(owner_mod)
        if mod is None:
          raise CorruptCacheEntryError(f"implicit module {owner_mod!r} not loaded")
        g = mod.__dict__
      else:
        raise CorruptCacheEntryError(f"invalid implicit owner {owner_kind!r}")

      def _getter(g=g, name=name):
        return g[name]

      key = ("global", id(g), name)
      if kind == "global_id":
        if name not in g:
          raise CorruptCacheEntryError(f"implicit global {name!r} missing")
        obj = g[name]
        lv: list = []
        k = sig.classify(obj, lv)
        if lv:
          raise CorruptCacheEntryError(f"identity implicit {name!r} unexpectedly gained runtime leaves")
        out.append(Implicit(key, _getter, k, frozenset()))
      else:
        tk = _deserialize_sig_key(item[4], live_classes)
        st = deserialize_static_mask(item[5])
        out.append(Implicit(key, _getter, tk, st))
    elif kind == "char_lut":
      dt_name, fill, pairs, stk, st_raw = str(item[1]), item[2], item[3], item[4], item[5]
      dt = np.dtype(dt_name)
      lut = np.full(256, fill, dtype=dt)
      for byte_val, val in pairs:
        lut[int(byte_val)] = val
      lut.flags.writeable = False
      cache_key = (dt_name, fill, tuple(pairs))
      tk = _deserialize_sig_key(stk, live_classes)
      st = deserialize_static_mask(st_raw)
      out.append(Implicit(("char_lut", cache_key), (lambda a=lut: a), tk, st))
    else:
      raise CorruptCacheEntryError(f"unknown serialized implicit kind {kind!r}")
  return out


# ---------------------------------------------------------------------------
# Variant & full-key canonical hashing
# ---------------------------------------------------------------------------


def canonicalize_variant(variant: tuple) -> tuple | None:
  """Convert `jit._prepare`'s `variant` tuple to a deterministic marshal-safe tuple."""

  # variant = (backend_cache_key, options_key, names, toolchain_key, fallback_key, ...[, torch_cuda])
  def _canon(x: Any) -> Any:
    if x is None or isinstance(x, (bool, int, float, str, bytes)):
      return x
    if isinstance(x, tuple):
      res = []
      for item in x:
        c = _canon(item)
        if c is None and item is not None:
          return None
        res.append(c)
      return tuple(res)
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
      fields_out = []
      for f in dataclasses.fields(x):
        val = getattr(x, f.name)
        c = _canon(val)
        if c is None and val is not None:
          return None
        fields_out.append((f.name, c))
      return (type(x).__name__, tuple(fields_out))
    return None

  return _canon(variant)


def compute_masked_idx_hash(
  base_dep_fp: JitDepFingerprint,
  backend_tag: str,
  variant_base: tuple,
  cell_keys: tuple,
) -> str | None:
  """Compute schema-agnostic Level-1 masked `.idx` hash for dead-field specialization lookup."""
  cv = canonicalize_variant(variant_base)
  if cv is None:
    return None
  c_cells = []
  for cname, k in cell_keys:
    ck = _serialize_sig_key(k)
    if ck is None:
      return None
    c_cells.append((str(cname), ck))
  payload = ("masked_idx_v1", base_dep_fp.sha, backend_tag, cv, tuple(c_cells))
  raw = marshal.dumps(payload, 4)
  return hashlib.sha256(raw).hexdigest()[:24]


def compute_type_key_hash(
  dep_fp: JitDepFingerprint,
  backend_tag: str,
  variant: tuple,
  arg_keys: tuple,
  cell_keys: tuple,
) -> tuple[str, tuple] | None:
  """Compute deterministic Level-1 `type_key_hash` and canonicalized key payload."""
  cv = canonicalize_variant(variant)
  if cv is None:
    return None
  c_args = []
  for k in arg_keys:
    ck = _serialize_sig_key(k)
    if ck is None:
      return None
    c_args.append(ck)
  c_cells = []
  for cname, k in cell_keys:
    ck = _serialize_sig_key(k)
    if ck is None:
      return None
    c_cells.append((str(cname), ck))
  payload = (dep_fp.sha, backend_tag, cv, tuple(c_args), tuple(c_cells))
  raw = marshal.dumps(payload, 4)
  return hashlib.sha256(raw).hexdigest()[:24], payload


def compute_full_key_hash(
  type_key_hash: str,
  rewritten_arg_keys: tuple,
  rewritten_cell_keys: tuple,
) -> str | None:
  """Compute deterministic Level-2 `full_key_hash` after applying `static_mask`."""
  c_args = []
  for k in rewritten_arg_keys:
    ck = _serialize_sig_key(k)
    if ck is None:
      return None
    c_args.append(ck)
  c_cells = []
  for cname, k in rewritten_cell_keys:
    ck = _serialize_sig_key(k)
    if ck is None:
      return None
    c_cells.append((str(cname), ck))
  raw = marshal.dumps((type_key_hash, tuple(c_args), tuple(c_cells)), 4)
  return hashlib.sha256(raw).hexdigest()[:24]


def compute_entry_id(
  full_key_hash: str,
  dim_guards_ser: tuple,
  order_guards_ser: tuple,
  alias_sensitive: bool,
  has_disjoint_params: bool,
  implicits_ser: tuple = (),
) -> str:
  raw = marshal.dumps(
    (
      full_key_hash,
      dim_guards_ser,
      order_guards_ser,
      bool(alias_sensitive),
      bool(has_disjoint_params),
      implicits_ser,
    ),
    4,
  )
  return hashlib.sha256(raw).hexdigest()[:24]


# ---------------------------------------------------------------------------
# Lightweight cached placeholders for runtime execution without ir.Function
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CachedArrayParam:
  writes: bool
  disjoint: bool = False
  shape: tuple = ()


_CACHED_LOOP_PLAN_ATTRS: tuple[str, ...] = (
  "shared_tile",
  "monoidal_tile",
  "warp_reduce",
  "column_reduce",
  "block_resident",
  "chained_scan",
  "block_reduce",
  "block_filter",
  "block_scatter",
)


@dataclass(frozen=True, slots=True)
class _CachedPlanMarker:
  """Non-None placeholder preserving scalar metadata of a GPU ParLoop plan attribute."""

  name: str
  attrs: tuple[tuple[str, Any], ...] = ()

  def __getattr__(self, key: str) -> Any:
    for k, v in self.attrs:
      if k == key:
        return v
    raise AttributeError(f"{type(self).__name__!r} object has no attribute {key!r}")


def _extract_plan_scalar_attrs(plan_obj: Any) -> tuple[tuple[str, Any], ...]:
  out: list[tuple[str, Any]] = []
  if dataclasses.is_dataclass(plan_obj):
    names = [f.name for f in dataclasses.fields(plan_obj)]
  elif hasattr(plan_obj, "__dict__"):
    names = [k for k in plan_obj.__dict__ if not k.startswith("_")]
  else:
    names = []
  for k in names:
    try:
      v = getattr(plan_obj, k)
    except AttributeError:
      continue
    if v is None or isinstance(v, (bool, int, str)):
      out.append((str(k), v))
    elif isinstance(v, float) and not math.isnan(v):
      out.append((str(k), v))
  return tuple(out)


@dataclass(frozen=True, slots=True)
class CachedLoop:
  kind: str
  heavy: bool = False
  work: Any = None
  shared_tile: Any = None
  monoidal_tile: Any = None
  warp_reduce: Any = None
  column_reduce: Any = None
  block_resident: Any = None
  chained_scan: Any = None
  block_reduce: Any = None
  block_filter: Any = None
  block_scatter: Any = None


@dataclass(frozen=True, slots=True)
class CachedVar:
  name: str
  type: Any
  uid: int


class CachedDeviceRef:
  """Lightweight `module.device` shim exposing `kernel_sources()` on disk-loaded GPU specs."""

  __slots__ = ("_kernels",)

  def __init__(self, kernels: Sequence[Any]) -> None:
    self._kernels = tuple(kernels)

  def kernel_sources(self) -> list[str]:
    seen: set[int] = set()
    out: list[str] = []
    for k in self._kernels:
      p = getattr(k, "device", None)
      if p is not None and id(p) not in seen:
        seen.add(id(p))
        out.append(p.source)
    return out


# ---------------------------------------------------------------------------
# BackendArtifactCodec helpers (CPU CModule, HostPlanModule, CUDA, Metal)
# ---------------------------------------------------------------------------


def serialize_params_plan(plan: Sequence[tuple]) -> tuple:
  out = []
  for entry in plan:
    if entry[0] == "a":
      _, elt, rank, stride_axes, param = entry
      out.append(
        (
          "a",
          elt.name,
          int(rank),
          None if stride_axes is None else tuple(int(x) for x in stride_axes),
          bool(getattr(param, "writes", False)),
          bool(getattr(param, "disjoint", False)),
        )
      )
    else:
      _, elt = entry
      out.append(("s", elt.name, bool(elt.weak)))
  return tuple(out)


def deserialize_params_plan(raw: tuple) -> list[tuple]:
  out: list[tuple] = []
  for entry in raw:
    if entry[0] == "a":
      elt = ScalarType(str(entry[1]), False)
      rank = int(entry[2])
      stride_axes = None if entry[3] is None else tuple(int(x) for x in entry[3])
      param = CachedArrayParam(writes=bool(entry[4]), disjoint=bool(entry[5]))
      out.append(("a", elt, rank, stride_axes, param))
    else:
      out.append(("s", ScalarType(str(entry[1]), bool(entry[2]))))
  return out


def serialize_results_plan(plan: Sequence[tuple]) -> tuple:
  out = []
  for entry in plan:
    if entry[0] == "a":
      _, elt, rank, o_pos = entry
      out.append(("a", elt.name, int(rank), int(o_pos)))
    else:
      _, elt, pos = entry
      out.append(("s", elt.name, bool(elt.weak), int(pos)))
  return tuple(out)


def deserialize_results_plan(raw: tuple) -> list[tuple]:
  out: list[tuple] = []
  for entry in raw:
    if entry[0] == "a":
      out.append(("a", ScalarType(str(entry[1]), False), int(entry[2]), int(entry[3])))
    else:
      out.append(("s", ScalarType(str(entry[1]), bool(entry[2])), int(entry[3])))
  return out


def _serialize_extra_value(val: Any, store: DeviceBinaryStore, *, key_name: str = "") -> tuple[bool, Any]:
  if val is None or isinstance(val, (bool, int, float, str, bytes)):
    if key_name == "source" and isinstance(val, str) and len(val) > 256:
      sha = store.put_text(val, ext=".src")
      return True, ("__src_ref__", sha)
    if isinstance(val, float) and math.isnan(val):
      return True, ("__nan__",)
    return True, val
  if isinstance(val, tuple):
    items = []
    for x in val:
      ok, sx = _serialize_extra_value(x, store)
      if not ok:
        return False, None
      items.append(sx)
    return True, ("__tuple__", tuple(items))
  if isinstance(val, list):
    items = []
    for x in val:
      ok, sx = _serialize_extra_value(x, store)
      if not ok:
        return False, None
      items.append(sx)
    return True, ("__list__", tuple(items))
  if isinstance(val, dict):
    pairs = []
    for k, v in val.items():
      if not isinstance(k, (str, int)):
        return False, None
      if k in ("_fast", "kernel_fn", "compiled"):
        continue
      if k == "source_fn" and callable(v):
        try:
          src_text = v()
        except Exception:  # noqa: BLE001
          return False, None
        if isinstance(src_text, str):
          sha = store.put_text(src_text, ext=".src")
          pairs.append(("source", ("__src_ref__", sha)))
        continue
      ok, sv = _serialize_extra_value(v, store, key_name=str(k))
      if not ok:
        return False, None
      pairs.append((k, sv))
    return True, ("__dict__", tuple(pairs))
  return False, None


def _deserialize_extra_value(raw: Any, store: DeviceBinaryStore) -> Any:
  if isinstance(raw, tuple) and raw:
    tag = raw[0]
    if tag == "__nan__":
      return float("nan")
    if tag == "__src_ref__":
      src = store.get_text(str(raw[1]), ext=".src")
      if src is None:
        raise CorruptCacheEntryError(f"missing device kernel source {raw[1]!r} in DeviceBinaryStore")
      return src
    if tag == "__tuple__":
      return tuple(_deserialize_extra_value(x, store) for x in raw[1])
    if tag == "__list__":
      return [_deserialize_extra_value(x, store) for x in raw[1]]
    if tag == "__dict__":
      return {k: _deserialize_extra_value(v, store) for k, v in raw[1]}
  return raw


def encode_c_module_payload(
  emitter_or_mod: Any,
  device_kind: str | None,
  store: DeviceBinaryStore | None,
  *,
  ptx_arch: str | None = None,
) -> tuple | None:
  """Encode a `CModule` (or pre-link `HostEmitter`) ABI + GPU kernel descriptors."""
  kernels_ser: list[tuple] = []
  kernels = getattr(emitter_or_mod, "kernels", ())
  if kernels:
    if store is None or device_kind is None:
      # CPU modules never carry device kernels; only GPU modules do.
      pass
    for k in kernels:
      p = k.device
      if p is None:
        kernels_ser.append((int(k.index), None))
        continue
      if store is None:
        return None
      # Keep deferred lazy GPU plans (e.g. defer_cublas WMMA fallback kernels) strictly lazy:
      # never force-materialize source codegen just to populate the spec disk cache.
      if not getattr(p, "has_source", True):
        return None
      # Persist kernel source in DeviceBinaryStore so embedded metadata stays tiny.
      src_text = p.source
      src_sha = store.put_text(src_text, ext=".src")
      fields_ser = tuple(
        (str(fname), str(fkind), None if ft is None else (ft.name, bool(ft.weak))) for fname, fkind, ft in k.fields
      )
      scalars_ser = tuple((str(v.name), v.type.name, bool(v.type.weak)) for v in p.scalars)
      bufs_ser = tuple((str(v.name), v.type.elt.name, bool(v.uid in p.written)) for v in p.bufs)
      errors_ser = serialize_errors(p.errors)
      extra_to_ser = p.extra
      if device_kind == "cuda" and ptx_arch and not p.extra.get("defer_cublas"):
        from ..syntax import ir as _ir

        if isinstance(p.loop, _ir.ParLoop):
          from .ptx import emit_ptx_entry_body

          ex_copy = dict(p.extra)
          if isinstance(ex_copy.get("tiled"), dict):
            ex_copy["tiled"] = dict(ex_copy["tiled"])
          ptx_body = emit_ptx_entry_body(
            dataclasses.replace(p, extra=ex_copy), entry_name="parakeet_kernel", arch=str(ptx_arch)
          )
          if isinstance(ptx_body, str):
            ptx_sha = store.put_text(ptx_body, ext=".ptx")
            extra_to_ser = dict(p.extra)
            extra_to_ser["_cached_ptx_sha"] = ptx_sha
            extra_to_ser["_cached_ptx_arch"] = str(ptx_arch)
            tm_copy = ex_copy.get("tiled")
            if isinstance(tm_copy, dict) and "ptx_dynamic_smem_bytes" in tm_copy:
              extra_to_ser["_cached_ptx_dyn_smem"] = int(tm_copy["ptx_dynamic_smem_bytes"])
      ok_ex, extra_ser = _serialize_extra_value(extra_to_ser, store)
      if not ok_ex:
        return None
      loop_kind = str(getattr(p.loop, "kind", "map"))
      loop_plans_list: list[tuple[str, tuple[tuple[str, Any], ...]]] = []
      for attr in _CACHED_LOOP_PLAN_ATTRS:
        plan_obj = getattr(p.loop, attr, None)
        if plan_obj is not None:
          loop_plans_list.append((attr, _extract_plan_scalar_attrs(plan_obj)))
      loop_plans = tuple(loop_plans_list)
      kernels_ser.append(
        (
          int(k.index),
          (loop_kind, src_sha, fields_ser, scalars_ser, bufs_ser, errors_ser, extra_ser, loop_plans),
        )
      )

  has_finish = bool(getattr(emitter_or_mod, "has_finish", getattr(emitter_or_mod, "finish", None) is not None))
  n_dev_slots = int(
    getattr(emitter_or_mod, "n_dev_slots", 0)
    or getattr(emitter_or_mod, "_total_dev_slots", 0)
    or len(getattr(emitter_or_mod, "dev_only_bufs", ()))
  )
  return (
    "c_module" if device_kind is None else f"{device_kind}_module",
    serialize_params_plan(emitter_or_mod.params_plan),
    serialize_results_plan(emitter_or_mod.results_plan),
    int(emitter_or_mod.n_ia),
    int(emitter_or_mod.n_fa),
    int(max(emitter_or_mod.n_io, 1)),
    int(max(emitter_or_mod.n_fo, 1)),
    has_finish,
    serialize_errors(emitter_or_mod.errors),
    bool(emitter_or_mod.graph_safe),
    bool(emitter_or_mod.has_argsort),
    tuple(int(x) for x in emitter_or_mod.ctrl_ia_slots),
    tuple(int(x) for x in emitter_or_mod.ctrl_fa_slots),
    n_dev_slots,
    tuple(sorted(int(x) for x in emitter_or_mod.host_param_indices)),
    tuple(kernels_ser),
  )


class CachedCModule:
  """Lightweight `CModule`-compatible wrapper reconstructed from a disk-cached library
  without importing the C code generator (`parakeet.backends.c`)."""

  __slots__ = (
    "_source",
    "_lazy_source_fn",
    "_lazy_fallback_loader",
    "path",
    "lib",
    "entry",
    "finish",
    "decref",
    "errors",
    "params_plan",
    "results_plan",
    "n_ia",
    "n_fa",
    "n_io",
    "n_fo",
    "kernels",
    "device",
    "graph_safe",
    "has_argsort",
    "ctrl_ia_slots",
    "ctrl_fa_slots",
    "n_dev_slots",
    "host_param_indices",
    "_lazy_fallbacks",
    "_lazy_stack_bufs",
    "_lazy_fallback_lock",
    "_lazy_fallback_libs",
    "_lazy_fallback_fns",
    "_lazy_fallback_ptrs",
    "embedded_meta_written",
  )

  def __init__(
    self,
    path: Path,
    lib: ctypes.CDLL,
    *,
    params_plan: list[tuple],
    results_plan: list[tuple],
    n_ia: int,
    n_fa: int,
    n_io: int,
    n_fo: int,
    has_finish: bool,
    errors: list,
    kernels: list,
    device=None,
    graph_safe: bool = False,
    has_argsort: bool = False,
    ctrl_ia_slots: tuple[int, ...] = (),
    ctrl_fa_slots: tuple[int, ...] = (),
    n_dev_slots: int = 0,
    host_param_indices: frozenset[int] = frozenset(),
    lazy_source_fn=None,
    lazy_fallback_loader=None,
  ) -> None:
    self._source: str | None = None
    self._lazy_source_fn = lazy_source_fn
    self._lazy_fallback_loader = lazy_fallback_loader
    self.path = path
    self.lib = lib
    self.entry = lib.parakeet_entry
    self.entry.restype = ctypes.c_int32
    self.entry.argtypes = [ctypes.c_void_p] * 5
    if has_finish:
      self.finish = lib.parakeet_finish
      self.finish.restype = ctypes.c_int32
      self.finish.argtypes = [ctypes.c_void_p] * 3
    else:
      self.finish = None
    self.decref = lib.parakeet_decref
    self.decref.restype = None
    self.decref.argtypes = [ctypes.c_void_p]
    self.errors = errors
    self.params_plan = params_plan
    self.results_plan = results_plan
    self.n_ia, self.n_fa = n_ia, n_fa
    self.n_io, self.n_fo = max(n_io, 1), max(n_fo, 1)
    self.kernels = kernels
    self.device = device
    self.graph_safe = graph_safe
    self.has_argsort = has_argsort
    self.ctrl_ia_slots = ctrl_ia_slots
    self.ctrl_fa_slots = ctrl_fa_slots
    self.n_dev_slots = n_dev_slots
    self.host_param_indices = host_param_indices
    self._lazy_fallbacks: dict = {}
    self._lazy_stack_bufs: dict = {}
    self._lazy_fallback_lock = threading.Lock()
    self._lazy_fallback_libs: list[ctypes.CDLL] = []
    self._lazy_fallback_fns: dict[int, object] = {}
    self._lazy_fallback_ptrs: dict[int, int] = {}
    self.embedded_meta_written = True

  @property
  def source(self) -> str:
    if self._source is None:
      fn = self._lazy_source_fn
      if fn is not None:
        self._source = fn()
        self._lazy_source_fn = None
      else:
        self._source = ""
    return self._source

  @source.setter
  def source(self, value: str) -> None:
    self._source = value
    self._lazy_source_fn = None

  def get_lazy_fallback(self, shared_idx: int):
    fn = self._lazy_fallback_fns.get(shared_idx)
    if fn is not None:
      return fn
    with self._lazy_fallback_lock:
      fn = self._lazy_fallback_fns.get(shared_idx)
      if fn is not None:
        return fn
      recipe = self._lazy_fallbacks.get(shared_idx)
      if recipe is None and self._lazy_fallback_loader is not None:
        loaded = self._lazy_fallback_loader()
        if loaded is not None:
          self._lazy_fallbacks, self._lazy_stack_bufs = loaded
          self._lazy_fallback_loader = None
          recipe = self._lazy_fallbacks.get(shared_idx)
      if recipe is None:
        return None
      from .c import _compile_lazy_cpu_fallback_worker

      lib, fn, fn_addr = _compile_lazy_cpu_fallback_worker(shared_idx, recipe, self.errors, self._lazy_stack_bufs)
      self._lazy_fallback_libs.append(lib)
      self._lazy_fallback_fns[shared_idx] = fn
      self._lazy_fallback_ptrs[shared_idx] = fn_addr
      return fn


def decode_c_module_payload(
  payload: tuple,
  bin_path: Path,
  lib: ctypes.CDLL,
  store: DeviceBinaryStore | None,
  *,
  lazy_source_fn: Callable[[], str] | None = None,
  lazy_fallback_loader: Callable[[int], Any] | None = None,
):
  """Reconstruct a ready-to-execute C module from an already-loaded library and payload."""
  (
    kind,
    params_raw,
    results_raw,
    n_ia,
    n_fa,
    n_io,
    n_fo,
    has_finish,
    errors_raw,
    graph_safe,
    has_argsort,
    ctrl_ia_slots,
    ctrl_fa_slots,
    n_dev_slots,
    host_param_indices,
    kernels_raw,
  ) = payload

  kernels: list[Any] = []
  has_device_kernels = False
  if kernels_raw:
    from .c import KernelInfo
    from .device import KernelPlan, ctype_of

    for k_idx, k_data in kernels_raw:
      if k_data is None:
        kernels.append(KernelInfo(index=int(k_idx), loop=CachedLoop("map"), free=[], fields=[], device=None))
        continue
      if store is None:
        raise CorruptCacheEntryError("GPU kernel metadata requires DeviceBinaryStore")
      has_device_kernels = True
      if len(k_data) >= 8:
        loop_kind, src_sha, fields_raw, scalars_raw, bufs_raw, k_errs_raw, extra_raw, loop_plans_raw = k_data[:8]
      else:
        loop_kind, src_sha, fields_raw, scalars_raw, bufs_raw, k_errs_raw, extra_raw = k_data
        loop_plans_raw = ()
      fields = [
        (str(fn), str(fk), None if ft is None else ScalarType(str(ft[0]), bool(ft[1]))) for fn, fk, ft in fields_raw
      ]
      scalars = [CachedVar(str(vn), ScalarType(str(tn), bool(wk)), i + 1) for i, (vn, tn, wk) in enumerate(scalars_raw)]
      uid_base = len(scalars) + 10
      bufs = [
        CachedVar(str(vn), BufType(ScalarType(str(en), False)), uid_base + i) for i, (vn, en, _) in enumerate(bufs_raw)
      ]
      written = {v.uid for v, (_, _, is_w) in zip(bufs, bufs_raw, strict=True) if is_w}
      extra = _deserialize_extra_value(extra_raw, store)
      if isinstance(extra, dict) and "_cached_ptx_sha" in extra:
        ptx_sha = str(extra["_cached_ptx_sha"])
        ptx_path = store.path_for(ptx_sha, ext=".ptx")
        if not ptx_path.is_file():
          raise CorruptCacheEntryError(f"evicted cached PTX {ptx_sha!r}")
        ptx_txt = store.get_text(ptx_sha, ext=".ptx")
        if ptx_txt is None:
          raise CorruptCacheEntryError(f"missing cached PTX {ptx_sha!r}")
        extra["_cached_ptx_body"] = ptx_txt

      # Verify the kernel source exists in DeviceBinaryStore right now so corrupt/evicted
      # device_bins fail cleanly to cache miss instead of failing mid-execution.
      src_path = store.path_for(str(src_sha), ext=".src")
      if not src_path.is_file():
        raise CorruptCacheEntryError(f"evicted device kernel source {src_sha!r}")

      def _load_src(s=store, sha=str(src_sha)) -> str:
        txt = s.get_text(sha, ext=".src")
        if txt is None:
          raise CorruptCacheEntryError(f"missing device kernel source {sha!r}")
        return txt

      host_fields: list[tuple[str, Any]] = []
      for fname, fkind, ft in fields:
        if fkind == "ptr":
          host_fields.append((fname, ctypes.c_void_p))
        elif fkind == "buf":
          host_fields.append((fname, ctypes.c_void_p))
          host_fields.append((fname + "_d", ctypes.c_void_p))
        elif ft is None:
          host_fields.append((fname, ctypes.c_int64))
        else:
          host_fields.append((fname, ctype_of(ft)))
      arg_fields = [("total", ctypes.c_int64), ("csize", ctypes.c_int64)]
      arg_fields += [(v.name, ctype_of(v.type)) for v in scalars]

      loop_kw: dict[str, Any] = {}
      for entry in loop_plans_raw:
        if isinstance(entry, tuple) and len(entry) == 2:
          aname, aattrs = str(entry[0]), tuple((str(k), v) for k, v in entry[1])
        else:
          aname, aattrs = str(entry), ()
        if aname in _CACHED_LOOP_PLAN_ATTRS:
          loop_kw[aname] = _CachedPlanMarker(aname, aattrs)
      loop_stub = CachedLoop(str(loop_kind), **loop_kw)
      plan = KernelPlan(
        loop=loop_stub,  # type: ignore[arg-type]
        source=None,  # type: ignore[arg-type]
        scalars=scalars,  # type: ignore[arg-type]
        bufs=bufs,  # type: ignore[arg-type]
        errors=deserialize_errors(k_errs_raw),
        written=written,
        host_struct=type("HostCtx", (ctypes.Structure,), {"_fields_": host_fields}),
        arg_struct=type("KernelArgs", (ctypes.Structure,), {"_fields_": arg_fields}),
        extra=extra if isinstance(extra, dict) else {},
        source_fn=_load_src,
      )
      kernels.append(KernelInfo(index=int(k_idx), loop=loop_stub, free=[], fields=fields, device=plan))  # type: ignore[arg-type]

  dev_ref = CachedDeviceRef(kernels) if (has_device_kernels or kind != "c_module") else None
  return CachedCModule(
    bin_path,
    lib,
    params_plan=deserialize_params_plan(params_raw),
    results_plan=deserialize_results_plan(results_raw),
    n_ia=int(n_ia),
    n_fa=int(n_fa),
    n_io=int(n_io),
    n_fo=int(n_fo),
    has_finish=bool(has_finish),
    errors=deserialize_errors(errors_raw),
    kernels=kernels,
    device=dev_ref,
    graph_safe=bool(graph_safe),
    has_argsort=bool(has_argsort),
    ctrl_ia_slots=tuple(int(x) for x in ctrl_ia_slots),
    ctrl_fa_slots=tuple(int(x) for x in ctrl_fa_slots),
    n_dev_slots=int(n_dev_slots),
    host_param_indices=frozenset(int(x) for x in host_param_indices),
    lazy_source_fn=lazy_source_fn,
    lazy_fallback_loader=lazy_fallback_loader,
  )


# ---- HostPlanModule serialization (zero-gcc .spec artifacts) ----------------


def _serialize_host_plan(plan: Any) -> tuple:
  ops_ser = tuple(
    (
      int(op.opcode),
      int(op.subop),
      int(op.dst),
      int(op.a),
      int(op.b),
      int(op.c),
      int(op.aux),
      int(op.imm_i64),
      float(op.imm_f64),
      int(op.arg_offset),
      int(op.n_args),
    )
    for op in plan.ops
  )
  param_slots = tuple(
    (str(pn), int(kd), int(sl), None if elt is None else (elt.name, bool(elt.weak)))
    for pn, kd, sl, elt in plan.param_slots
  )
  result_slots = tuple(
    (int(kd), int(sl), None if elt is None else (elt.name, bool(elt.weak))) for kd, sl, elt in plan.result_slots
  )
  result_descs = tuple(
    None
    if d is None
    else (
      int(d.buf_slot),
      int(d.offset_slot),
      tuple(int(s) for s in d.shape_slots),
      tuple(int(s) for s in d.stride_slots),
      d.elt.name,
    )
    for d in plan.result_descs
  )
  subplans = tuple(_serialize_host_plan(sp) for sp in plan.subplans)
  return (
    str(plan.name),
    ops_ser,
    tuple(int(x) for x in plan.arg_pool),
    tuple(int(x) for x in plan.arg_kinds),
    int(plan.n_i_slots),
    int(plan.n_f_slots),
    int(plan.n_b_slots),
    param_slots,
    result_slots,
    serialize_errors(plan.errors),
    subplans,
    result_descs,
  )


def _deserialize_host_plan(raw: tuple) -> Any:
  from .host_plan_exec import ArrayResultDesc, HostPlan, ParakeetExecOp

  (
    name,
    ops_raw,
    arg_pool,
    arg_kinds,
    n_i,
    n_f,
    n_b,
    param_slots_raw,
    result_slots_raw,
    errors_raw,
    subplans_raw,
    result_descs_raw,
  ) = raw
  ops = [
    ParakeetExecOp(
      opcode=o[0],
      subop=o[1],
      dst=o[2],
      a=o[3],
      b=o[4],
      c=o[5],
      aux=o[6],
      imm_i64=o[7],
      imm_f64=o[8],
      arg_offset=o[9],
      n_args=o[10],
      ptr=0,
    )
    for o in ops_raw
  ]
  param_slots = [
    (str(pn), int(kd), int(sl), None if elt is None else ScalarType(str(elt[0]), bool(elt[1])))
    for pn, kd, sl, elt in param_slots_raw
  ]
  result_slots = [
    (int(kd), int(sl), None if elt is None else ScalarType(str(elt[0]), bool(elt[1])))
    for kd, sl, elt in result_slots_raw
  ]
  result_descs = [
    None
    if d is None
    else ArrayResultDesc(
      buf_slot=int(d[0]),
      offset_slot=int(d[1]),
      shape_slots=tuple(int(s) for s in d[2]),
      stride_slots=tuple(int(s) for s in d[3]),
      elt=ScalarType(str(d[4]), False),
    )
    for d in result_descs_raw
  ]
  subplans = [_deserialize_host_plan(sp) for sp in subplans_raw]
  return HostPlan(
    name=str(name),
    ops=ops,
    arg_pool=list(arg_pool),
    arg_kinds=list(arg_kinds),
    n_i_slots=int(n_i),
    n_f_slots=int(n_f),
    n_b_slots=int(n_b),
    param_slots=param_slots,
    result_slots=result_slots,
    errors=deserialize_errors(errors_raw),
    subplans=subplans,
    kernel_specs=[],
    result_descs=result_descs,
    var_slots={},
  )


def encode_host_plan_module_payload(mod: Any) -> tuple:
  abi_pairs = mod._abi_pairs
  return (
    "host_plan",
    _serialize_host_plan(mod.plan),
    serialize_params_plan(mod.params_plan),
    serialize_results_plan(mod.results_plan),
    int(mod.n_ia),
    int(mod.n_fa),
    int(mod.n_io),
    int(mod.n_fo),
    tuple(tuple((int(a), int(b)) for a, b in pairs) for pairs in abi_pairs),
  )


def decode_host_plan_module_payload(payload: tuple) -> Any:
  from .host_plan_exec import HostPlanModule

  _, plan_raw, params_raw, results_raw, n_ia, n_fa, n_io, n_fo, abi_raw = payload
  plan = _deserialize_host_plan(plan_raw)
  in_i, in_f, in_b, out_i, out_f, out_b = [list(p) for p in abi_raw]
  return HostPlanModule(
    None,
    plan,
    params_plan=deserialize_params_plan(params_raw),
    results_plan=deserialize_results_plan(results_raw),
    n_ia=int(n_ia),
    n_fa=int(n_fa),
    n_io=int(n_io),
    n_fo=int(n_fo),
    in_i_pairs=in_i,
    in_f_pairs=in_f,
    in_b_pairs=in_b,
    out_i_pairs=out_i,
    out_f_pairs=out_f,
    out_b_pairs=out_b,
  )


# ---------------------------------------------------------------------------
# Full specialization metadata envelope & Level-1 .idx management
# ---------------------------------------------------------------------------


def build_spec_meta_envelope(
  *,
  fn_name: str,
  type_key_hash: str,
  full_key_hash: str,
  entry_id: str,
  artifact_kind: str,
  static_mask: tuple,
  result_spec_ser: tuple,
  implicits_ser: tuple,
  dim_guards_ser: tuple,
  order_guards_ser: tuple,
  live_fields_ser: tuple,
  alias_sensitive: bool,
  has_disjoint_params: bool,
  disjoint_param_indices: tuple[int, ...],
  writes_unknown: bool,
  torch_cuda: bool,
  fast_math: bool,
  module_payload: tuple,
) -> bytes:
  tree = (
    "spec_v1",
    str(fn_name),
    str(type_key_hash),
    str(full_key_hash),
    str(entry_id),
    str(artifact_kind),
    static_mask,
    result_spec_ser,
    implicits_ser,
    dim_guards_ser,
    order_guards_ser,
    live_fields_ser,
    bool(alias_sensitive),
    bool(has_disjoint_params),
    tuple(int(i) for i in disjoint_param_indices),
    bool(writes_unknown),
    bool(torch_cuda),
    bool(fast_math),
    module_payload,
  )
  return encode_envelope(tree)


def idx_path_for(type_key_hash: str) -> Path:
  shard = type_key_hash[:2] if len(type_key_hash) >= 2 else "00"
  return specs_root_dir() / "idx" / shard / f"{type_key_hash}.idx"


def bin_path_for(entry_id: str, *, artifact_kind: str, ext: str) -> Path:
  shard = entry_id[:2] if len(entry_id) >= 2 else "00"
  suffix = ".spec" if artifact_kind == "host_plan" else ext
  return specs_root_dir() / "bin" / shard / f"{entry_id}{suffix}"


@dataclass(frozen=True, slots=True)
class _IdxSchema:
  tag: str
  entry_id_index: int
  min_len: int


_ORDINARY_IDX_SCHEMA = _IdxSchema(tag="idx_v1", entry_id_index=6, min_len=7)
_MASKED_IDX_SCHEMA = _IdxSchema(tag="midx_v1", entry_id_index=8, min_len=10)
_IDX_LOCK_TIMEOUT_S = 5.0


def _read_idx_with_schema(key_hash: str, schema: _IdxSchema) -> list[tuple]:
  path = idx_path_for(key_hash)
  try:
    blob = path.read_bytes()
  except OSError:
    return []
  try:
    _, _, payload = decode_envelope(blob)
  except CorruptCacheEntryError:
    return []
  if not (isinstance(payload, tuple) and len(payload) == 2 and payload[0] == schema.tag):
    return []
  _touch_if_stale(path)
  return list(payload[1])


def _publish_idx_with_schema(
  key_hash: str,
  candidate: tuple,
  schema: _IdxSchema,
  reader: Any,
) -> None:
  """Serialize read-merge-replace updates to one `.idx` file across processes.

  Uses a per-index lockfile next to `<key_hash>.idx` so concurrent writers for
  the same index never clobber distinct specialization entries, while readers
  remain lock-free via atomic rename and unrelated compilations never block
  each other. Best-effort on I/O errors.
  """
  path = idx_path_for(key_hash)
  lock_path = path.with_name(path.name + ".lock")
  entry_id = candidate[schema.entry_id_index]
  try:
    with _BlockingFileLock(lock_path, timeout_s=_IDX_LOCK_TIMEOUT_S) as acquired:
      if not acquired:
        return
      existing = reader(key_hash)
      merged = [candidate] + [c for c in existing if len(c) >= schema.min_len and c[schema.entry_id_index] != entry_id]
      if len(merged) > _MAX_IDX_CANDIDATES:
        merged = merged[:_MAX_IDX_CANDIDATES]
      blob = encode_envelope((schema.tag, tuple(merged)))
      _atomic_write_replace(path, blob)
  except OSError:
    return


def read_idx_candidates(type_key_hash: str) -> list[tuple]:
  return _read_idx_with_schema(type_key_hash, _ORDINARY_IDX_SCHEMA)


def publish_idx_candidate(type_key_hash: str, candidate: tuple) -> None:
  """Update `idx/<ab>/<type_key_hash>.idx` via locked atomic read-merge-replace."""
  _publish_idx_with_schema(type_key_hash, candidate, _ORDINARY_IDX_SCHEMA, read_idx_candidates)


def read_masked_idx_candidates(masked_idx_hash: str) -> list[tuple]:
  """Read masked dead-field specialization `.idx` candidates for `masked_idx_hash`."""
  return _read_idx_with_schema(masked_idx_hash, _MASKED_IDX_SCHEMA)


def publish_masked_idx_candidate(masked_idx_hash: str, candidate: tuple) -> None:
  """Atomically publish a masked dead-field specialization candidate under `masked_idx_hash`."""
  _publish_idx_with_schema(masked_idx_hash, candidate, _MASKED_IDX_SCHEMA, read_masked_idx_candidates)


def publish_host_plan_spec(entry_id: str, envelope_bytes: bytes) -> Path:
  dst = bin_path_for(entry_id, artifact_kind="host_plan", ext=".spec")
  _atomic_publish_immutable(dst, envelope_bytes)
  return dst


# ---------------------------------------------------------------------------
# Multi-process safe bounded LRU eviction (512 MiB soft cap -> 80% low-water)
# ---------------------------------------------------------------------------


class _BlockingFileLock:
  """Cross-platform per-file exclusive lock with bounded retry wait."""

  def __init__(self, path: Path, *, timeout_s: float = _IDX_LOCK_TIMEOUT_S) -> None:
    self.path = path
    self.timeout_s = max(0.0, float(timeout_s))
    self._fd: int | None = None
    self.acquired = False

  def __enter__(self) -> bool:
    try:
      self.path.parent.mkdir(parents=True, exist_ok=True)
      fd = os.open(str(self.path), os.O_CREAT | os.O_RDWR, 0o600)
      self._fd = fd
      deadline = time.monotonic() + self.timeout_s
      sleep_s = 0.001
      while True:
        if os.name == "nt":
          import msvcrt

          try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            self.acquired = True
            return True
          except OSError:
            pass
        else:
          import fcntl

          try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.acquired = True
            return True
          except OSError:
            pass
        if time.monotonic() >= deadline:
          return False
        time.sleep(sleep_s)
        sleep_s = min(sleep_s * 1.5, 0.025)
    except OSError:
      self.acquired = False
      return False

  def __exit__(self, exc_type, exc, tb) -> None:
    fd = self._fd
    self._fd = None
    if fd is None:
      return
    try:
      if self.acquired:
        if os.name == "nt":
          import msvcrt

          try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
          except OSError:
            pass
        else:
          import fcntl

          try:
            fcntl.flock(fd, fcntl.LOCK_UN)
          except OSError:
            pass
    finally:
      try:
        os.close(fd)
      except OSError:
        pass


class _NonBlockingFileLock:
  """Non-blocking cross-platform single-sweeper file lock (zero waiting on contention)."""

  def __init__(self, path: Path) -> None:
    self.path = path
    self._fd: int | None = None
    self.acquired = False

  def __enter__(self) -> bool:
    try:
      self.path.parent.mkdir(parents=True, exist_ok=True)
      fd = os.open(str(self.path), os.O_CREAT | os.O_RDWR, 0o600)
      self._fd = fd
      if os.name == "nt":
        import msvcrt

        try:
          os.lseek(fd, 0, os.SEEK_SET)
          msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
          self.acquired = True
        except OSError:
          self.acquired = False
      else:
        import fcntl

        try:
          fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
          self.acquired = True
        except OSError:
          self.acquired = False
    except OSError:
      self.acquired = False
    return self.acquired

  def __exit__(self, exc_type, exc, tb) -> None:
    fd = self._fd
    self._fd = None
    if fd is None:
      return
    try:
      if self.acquired:
        if os.name == "nt":
          import msvcrt

          try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
          except OSError:
            pass
        else:
          import fcntl

          try:
            fcntl.flock(fd, fcntl.LOCK_UN)
          except OSError:
            pass
    finally:
      try:
        os.close(fd)
      except OSError:
        pass


def _cleanup_orphaned_temps(user_dir: Path, now: float, *, orphan_age_s: float = _ORPHAN_TEMP_AGE_S) -> int:
  removed = 0
  try:
    entries = list(user_dir.iterdir())
  except OSError:
    return 0
  for ent in entries:
    name = ent.name
    try:
      if ent.is_dir() and any(name.startswith(pref) for pref in _TEMP_DIR_PREFIXES):
        st = ent.stat()
        if now - st.st_mtime >= orphan_age_s:
          shutil.rmtree(ent, ignore_errors=True)
          removed += 1
      elif ent.is_file() and name.endswith(".tmp"):
        st = ent.stat()
        if now - st.st_mtime >= orphan_age_s:
          ent.unlink(missing_ok=True)
          removed += 1
    except OSError:
      pass
  return removed


def evict_user_cache(
  *,
  max_bytes: int | None = None,
  min_age_s: float = _DEFAULT_MIN_AGE_S,
  orphan_age_s: float = _ORPHAN_TEMP_AGE_S,
  user_dir: Path | None = None,
) -> dict[str, int]:
  """Run one non-blocking bounded LRU eviction sweep over `PARAKEET_CACHE_DIR/user/`.

  Never touches `core/`. Returns `{"acquired": 0|1, "evicted_files": n,
  "evicted_bytes": b, "orphans_removed": k, "remaining_bytes": r}`.
  """
  cap = config.cache_max_bytes if max_bytes is None else int(max_bytes)
  udir = toolchain.user_cache_dir() if user_dir is None else Path(user_dir)
  if cap <= 0 or not udir.is_dir():
    return {"acquired": 0, "evicted_files": 0, "evicted_bytes": 0, "orphans_removed": 0, "remaining_bytes": 0}

  lock_path = udir / ".evict.lock"
  with _NonBlockingFileLock(lock_path) as acquired:
    if not acquired:
      return {"acquired": 0, "evicted_files": 0, "evicted_bytes": 0, "orphans_removed": 0, "remaining_bytes": 0}

    now = time.time()
    orphans = _cleanup_orphaned_temps(udir, now, orphan_age_s=orphan_age_s)

    cur_spec_tag = specs_version_tag()
    specs_parent = udir / "specs"
    files: list[tuple[int, float, int, Path]] = []
    total_bytes = 0

    for root, dirs, filenames in os.walk(udir):
      root_p = Path(root)
      # Skip active temporary build dirs (handled by _cleanup_orphaned_temps)
      dirs[:] = [d for d in dirs if not any(d.startswith(pref) for pref in _TEMP_DIR_PREFIXES)]
      is_superseded = False
      if root_p != specs_parent and specs_parent in root_p.parents:
        try:
          rel_parts = root_p.relative_to(specs_parent).parts
          if rel_parts and rel_parts[0] != cur_spec_tag:
            is_superseded = True
        except ValueError:
          pass
      for fn in filenames:
        if fn.endswith(".lock"):
          continue
        fp = root_p / fn
        try:
          st = fp.stat()
        except OSError:
          continue
        if fn.endswith(".tmp"):
          if now - st.st_mtime >= orphan_age_s:
            try:
              fp.unlink(missing_ok=True)
              orphans += 1
            except OSError:
              pass
          continue
        sz = int(st.st_size)
        total_bytes += sz
        # Priority 0 = superseded compiler version specs (evicted first), 1 = active entries
        prio = 0 if is_superseded else 1
        files.append((prio, float(st.st_mtime), sz, fp))

    evicted_files = 0
    evicted_bytes = 0
    low_water = int(cap * 0.80)
    if total_bytes > cap:
      files.sort(key=lambda item: (item[0], item[1]))
      for _prio, mtime, sz, fp in files:
        if total_bytes <= low_water:
          break
        if now - mtime < min_age_s:
          continue
        try:
          fp.unlink()
          evicted_files += 1
          evicted_bytes += sz
          total_bytes -= sz
        except (PermissionError, FileNotFoundError, OSError):
          # Windows PermissionError on loaded DLLs or concurrent unlink race: skip cleanly
          continue

      # Best-effort cleanup of empty shard directories under user/specs and user/device_bins
      for sub_name in ("specs", "device_bins"):
        sub = udir / sub_name
        if not sub.is_dir():
          continue
        for root, _dirs, _fns in os.walk(sub, topdown=False):
          rp = Path(root)
          if rp == sub:
            continue
          try:
            rp.rmdir()
          except OSError:
            pass

    return {
      "acquired": 1,
      "evicted_files": evicted_files,
      "evicted_bytes": evicted_bytes,
      "orphans_removed": orphans,
      "remaining_bytes": max(0, total_bytes),
    }


def maybe_evict_user_cache() -> None:
  """Throttled opportunistic eviction hook called on cache publish."""
  global _last_evict_attempt
  if config.cache_max_bytes <= 0:
    return
  now = time.monotonic()
  with _evict_time_lock:
    if now - _last_evict_attempt < _EVICT_THROTTLE_S:
      return
    _last_evict_attempt = now
  try:
    evict_user_cache()
  except Exception:  # noqa: BLE001
    pass


# ---------------------------------------------------------------------------
# User-facing debugging helper: par.inspect_cache_entry(path)
# ---------------------------------------------------------------------------


def inspect_cache_entry(path: str | os.PathLike[str]) -> dict[str, Any]:
  """Inspect a Parakeet binary cache entry (`.idx`, `.spec`, or compiled
  `.so`/`.dylib`/`.dll` with embedded `parakeet_spec_meta`).

  Returns a JSON-friendly dictionary summarizing the `PRK1` binary envelope
  header, CRC32 verification status, and decoded metadata payload.
  """
  p = Path(path).expanduser()
  if not p.is_file():
    raise FileNotFoundError(f"cache entry not found: {p}")

  ext = p.suffix.lower()
  if ext in (".so", ".dylib", ".dll"):
    lib = toolchain.load(p)
    blob = read_embedded_meta(lib)
    if blob is None:
      raise CorruptCacheEntryError(f"{p} does not contain embedded parakeet_spec_meta symbols")
    file_kind = "shared_library"
  else:
    blob = p.read_bytes()
    file_kind = ext.lstrip(".") or "binary"

  schema_ver, flags, payload = decode_envelope(blob, expected_schema=None)
  info: dict[str, Any] = {
    "path": str(p),
    "file_kind": file_kind,
    "magic": SPEC_CACHE_MAGIC.decode("ascii"),
    "schema_version": schema_ver,
    "flags": flags,
    "envelope_bytes": len(blob),
    "crc32_valid": True,
  }
  if isinstance(payload, tuple) and payload:
    tag = payload[0]
    info["entry_kind"] = str(tag)
    if tag == "idx_v1" and len(payload) == 2:
      cands = []
      for c in payload[1]:
        cands.append(
          {
            "static_mask": c[0],
            "full_key_hash": c[1],
            "n_dim_guards": len(c[2]),
            "n_order_guards": len(c[3]),
            "alias_sensitive": bool(c[4]),
            "has_disjoint_params": bool(c[5]),
            "entry_id": c[6],
            "artifact_kind": c[7],
          }
        )
      info["candidates"] = cands
    elif tag == "spec_v1" and len(payload) >= 19:
      mod_payload = payload[18]
      info.update(
        {
          "function_name": payload[1],
          "type_key_hash": payload[2],
          "full_key_hash": payload[3],
          "entry_id": payload[4],
          "artifact_kind": payload[5],
          "static_mask": payload[6],
          "n_implicits": len(payload[8]),
          "n_dim_guards": len(payload[9]),
          "n_order_guards": len(payload[10]),
          "alias_sensitive": bool(payload[12]),
          "has_disjoint_params": bool(payload[13]),
          "writes_unknown": bool(payload[15]),
          "torch_cuda": bool(payload[16]),
          "fast_math": bool(payload[17]),
          "module_kind": mod_payload[0] if isinstance(mod_payload, tuple) and mod_payload else None,
        }
      )
    else:
      info["payload"] = payload
  else:
    info["entry_kind"] = "raw"
    info["payload"] = payload
  return info
