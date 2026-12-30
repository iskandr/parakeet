"""Tier-1 shape- and caller-agnostic ``@core_op`` registry, policy gate, and disk cache.

Every ``@core_op`` is authored once in high-level Parakeet data-parallel Python
and declares an explicit lowering policy:

- ``policy="outlined"``: compiled standalone as a strided-descriptor binary
  persisted under ``PARAKEET_CACHE_DIR/core/core_ops/`` and keyed strictly by
  ``(parakeet_abi_ver, op_id, dtypes, target_profile_key, toolchain_fingerprint,
  content_sha)`` — never by caller function or input shape.
- ``policy="inline"``: always inlined directly into the caller's IR and
  :class:`~parakeet.AlgebraicGraph` so producers and consumers fuse without
  intermediate DRAM round-trips.
- ``policy="adaptive"``: outlines by default; inlines only when the caller has
  a provably fusible producer or consumer on the same domain AND the body's
  coarse-operator count is at most ``max_inline_ops``.
"""

from __future__ import annotations

import ast
import builtins
import ctypes
import dis
import functools
import hashlib
import inspect
import json
import math
import os
import re
import struct
import sys
import threading
import types as pytypes
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..backends import blas, runtime_c, toolchain
from ..backends.device import DeviceArray, decode_runtime_error
from ..compilation import (
  get_core_op_stats,
  record_core_op_event,
  reset_core_op_stats,
)
from ..config import config, normalize_backend
from ..errors import SourceLocation, UnsupportedError
from ..ndtypes import Bool, BufType, Float64, Int64, ScalarType, StaticInt, from_dtype
from ..syntax import ir, ops
from ..syntax.ir import Alloc, Assign, Const, Expr, Load, Null, RtCall, Store, Var
from ..syntax.ops import ONE, ZERO, I, cast, cmp
from ..syntax.values import ArrayVal, PyFunc, Root
from ..target import TargetProfile

CORE_OP_ABI_VER = "core_op_abi_v3"
_VALID_POLICIES = frozenset({"outlined", "inline", "adaptive"})
_PREWARM_TARGET_ALIASES = {
  "cpu": "cpu",
  "c": "cpu",
  "multicore": "cpu",
  "threads": "cpu",
  "openmp": "cpu",
  "gcd": "cpu",
  "cuda": "cuda",
  "metal": "metal",
}
_VALID_PREWARM_TARGETS = frozenset({"cpu", "cuda", "metal"})
_UNTRACKABLE_BUILTINS = frozenset({"eval", "exec", "globals", "locals", "vars", "__import__"})
_KNOWN_STDLIB_MODULES = frozenset({"builtins", "functools", "itertools", "math", "numpy", "operator", "typing"})
_COARSE_OP_TYPES = (
  ir.IndexMap,
  ir.IndexTile,
  ir.IndexReduce,
  ir.IndexScan,
  ir.IndexFilter,
  ir.IndexExpand,
  ir.IndexScatter,
  ir.IndexWavefront,
  ir.ForRange,
  ir.While,
)
_CORE_OP_ENTRY_CFUNC = ctypes.CFUNCTYPE(
  ctypes.c_int32,
  ctypes.c_void_p,
  ctypes.c_void_p,
  ctypes.c_void_p,
  ctypes.c_void_p,
  ctypes.c_void_p,
)
_PRELUDE_SHA = hashlib.sha256(runtime_c.PRELUDE.encode("utf-8")).hexdigest()[:16]

try:
  _byte_bounds = np.lib.array_utils.byte_bounds
except AttributeError:  # NumPy < 2
  _byte_bounds = np.byte_bounds  # type: ignore[attr-defined]


def _sanitize_token(text: str) -> str:
  cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_")
  return cleaned or "op"


def _normalize_prewarm_target(raw_target: Any) -> str:
  if not isinstance(raw_target, str):
    raise ValueError(f"unsupported prewarm_core target {raw_target!r}; expected 'cpu', 'cuda', or 'metal'")
  tgt = _PREWARM_TARGET_ALIASES.get(raw_target.strip().lower())
  if tgt is None:
    raise ValueError(f"unsupported prewarm_core target {raw_target!r}; expected 'cpu', 'cuda', or 'metal'")
  return tgt


_PARAKEET_PKG_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class _SourceAnchor:
  """Source location span of one fingerprinted Python function in deterministic traversal order (#890)."""

  qualname: str
  name: str
  filename: str
  firstlineno: int
  endlineno: int


@dataclass(frozen=True)
class _DepFingerprint:
  """Transitive dependency digest and cacheability assessment for a callable."""

  sha: str
  trackable: bool
  globals_map: dict[int, tuple[str, str | None]]
  visited_fn_ids: frozenset[int]
  source_anchors: tuple[_SourceAnchor, ...] = ()


def _is_known_module_name(mod_name: str | None) -> bool:
  if not mod_name:
    return False
  return mod_name in _KNOWN_STDLIB_MODULES or mod_name.startswith(("numpy.", "parakeet."))


def _hash_scalar_value(h: hashlib._Hash, val: Any) -> None:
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
    _hash_scalar_value(h, float(val.real))
    _hash_scalar_value(h, float(val.imag))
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
  """Hash a single entry from ``code.co_consts`` without memory addresses."""
  if const is None or const is Ellipsis or isinstance(const, (bool, int, float, complex, str, bytes)):
    _hash_scalar_value(h, const)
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
    for digest in sorted(parts):
      h.update(digest)
    h.update(b")")
    return ok
  if isinstance(const, pytypes.CodeType):
    return _hash_code_object(h, const)
  h.update(f"const_other:{type(const).__qualname__}\0".encode())
  return False


def _hash_code_object(h: hashlib._Hash, code: pytypes.CodeType) -> bool:
  """Deterministically hash a code object (ignoring filenames, line numbers, and addresses)."""
  h.update(b"code\0")
  h.update(code.co_code)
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
  ok = True
  for const in code.co_consts:
    ok = _hash_code_const(h, const) and ok
  return ok


def _collect_code_globals(code: pytypes.CodeType) -> set[str]:
  """Collect all global names loaded by ``code`` and any nested code objects."""
  names: set[str] = set()
  stack: list[pytypes.CodeType] = [code]
  while stack:
    cur = stack.pop()
    for instr in dis.get_instructions(cur):
      if instr.opname in ("LOAD_GLOBAL", "LOAD_NAME") and isinstance(instr.argval, str):
        names.add(instr.argval)
    for const in cur.co_consts:
      if isinstance(const, pytypes.CodeType):
        stack.append(const)
  return names


def _extract_ast_global_refs(
  fn_node: ast.AST, global_names: set[str]
) -> tuple[set[str], dict[str, set[tuple[str, ...]]], bool]:
  """Extract bare global uses and attribute chains rooted at globals from ``fn_node``."""
  bare_uses: set[str] = set()
  attr_chains: dict[str, set[tuple[str, ...]]] = {}
  ast_trackable = True

  def _visit(node: ast.AST) -> None:
    nonlocal ast_trackable
    if isinstance(node, (ast.Import, ast.ImportFrom)):
      ast_trackable = False
      return
    if isinstance(node, ast.Call):
      if isinstance(node.func, ast.Name) and node.func.id == "getattr" and "getattr" in global_names:
        if len(node.args) < 2 or not (isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
          ast_trackable = False
    if isinstance(node, ast.Attribute):
      chain: list[str] = []
      cur: ast.AST = node
      while isinstance(cur, ast.Attribute):
        chain.append(cur.attr)
        cur = cur.value
      if isinstance(cur, ast.Name) and cur.id in global_names:
        chain.reverse()
        attr_chains.setdefault(cur.id, set()).add(tuple(chain))
        return
      _visit(cur)
      return
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
      if node.id in global_names:
        bare_uses.add(node.id)
      return
    for child in ast.iter_child_nodes(node):
      _visit(child)

  _visit(fn_node)
  return bare_uses, attr_chains, ast_trackable


def _hash_sig_key(h: hashlib._Hash, key: tuple) -> bool:
  """Deterministically hash a ``signature.classify`` key for global scalar/array types."""
  tag = key[0]
  if tag == "s":
    t: ScalarType = key[1]
    h.update(f"ks:{t.name}:{int(t.weak)}\0".encode())
    return True
  if tag == "a":
    t = key[1]
    rank = int(key[2])
    layout = key[3]
    ones = key[4]
    h.update(f"ka:{t.name}:{rank}:{layout!r}:{ones!r}".encode())
    if len(key) > 5:
      h.update(f":{key[5]!r}".encode())
    h.update(b"\0")
    return True
  if tag == "c":
    t = key[1]
    h.update(f"kc:{t.name}:{int(t.weak)}:".encode())
    _hash_scalar_value(h, key[2])
    return True
  if tag == "n":
    h.update(b"kn\0")
    return True
  if tag == "e":
    h.update(b"ke\0")
    return True
  if tag == "str":
    h.update(b"kstr:")
    h.update(str(key[1]).encode("utf-8"))
    h.update(b"\0")
    return True
  if tag == "t":
    h.update(b"kt(")
    ok = True
    for item in key[1:]:
      ok = _hash_sig_key(h, item) and ok
    h.update(b")")
    return ok
  return False


def _fingerprint_callable_deps(root: Any) -> _DepFingerprint:
  """Recursively fingerprint a callable and its transitive global/closure dependencies.

  Returns ``_DepFingerprint(sha, trackable, globals_map)``. When ``trackable`` is
  ``False``, callers must decline persistent disk caching so stale code cannot be
  reused across processes.
  """
  from .. import lib, prims
  from ..frontend import signature as sig
  from ..frontend.source import get_source

  active: set[int] = set()
  memo: dict[tuple[int, bool], tuple[str, bool]] = {}
  globals_map: dict[int, tuple[str, str | None]] = {}
  visited_fn_ids: set[int] = set()
  source_anchors: list[_SourceAnchor] = []

  raw_root = root.fn if getattr(root, "__parakeet_core_op__", False) else getattr(root, "__parakeet_fn__", root)
  if isinstance(raw_root, pytypes.FunctionType):
    globals_map[id(raw_root.__globals__)] = ("self", None)

  def _register_fn_globals(fn: pytypes.FunctionType) -> None:
    gid = id(fn.__globals__)
    if gid in globals_map:
      return
    mod_name = fn.__module__
    mod = sys.modules.get(mod_name) if isinstance(mod_name, str) else None
    if mod is not None and getattr(mod, "__dict__", None) is fn.__globals__:
      globals_map[gid] = ("module", mod_name)

  def _fp_function(fn: pytypes.FunctionType) -> tuple[str, bool]:
    visited_fn_ids.add(id(fn))
    if fn in sig.STAGED or lib.lookup(fn) is not None or getattr(fn, "__parakeet_lib_fn__", False):
      h = hashlib.sha256()
      h.update(f"staged_fn:{fn.__module__}:{fn.__qualname__}\0".encode())
      return h.hexdigest(), True

    oid = id(fn)
    if oid in active:
      h = hashlib.sha256()
      h.update(f"cycle_fn:{fn.__module__}:{fn.__qualname__}\0".encode())
      return h.hexdigest(), True
    cached = memo.get((oid, False))
    if cached is not None:
      return cached

    active.add(oid)
    try:
      _register_fn_globals(fn)
      h = hashlib.sha256()
      trackable = True
      h.update(b"pyfn\0")
      h.update(str(fn.__qualname__).encode("utf-8"))
      h.update(b"\0")

      trackable = _hash_code_object(h, fn.__code__) and trackable

      fn_node: ast.AST | None = None
      try:
        fn_src = get_source(fn)
        fn_node = fn_src.node
        base_ln = int(getattr(fn_node, "lineno", fn.__code__.co_firstlineno))
        end_ln = int(getattr(fn_node, "end_lineno", base_ln) or base_ln)
        source_anchors.append(
          _SourceAnchor(
            qualname=str(fn.__qualname__),
            name=str(fn_src.name),
            filename=str(fn_src.filename),
            firstlineno=base_ln,
            endlineno=end_ln,
          )
        )
        h.update(b"ast\0")
        h.update(ast.dump(fn_node, include_attributes=False).encode("utf-8"))
        # Hash relative intra-function line/column spans so moving a function across files/lines
        # still hits disk cache (and rebinds accurately via _SourceAnchor), while intra-function
        # formatting/line-offset edits invalidate stale line numbers (#890).
        rel_spans = [
          (
            (n.lineno - base_ln) if hasattr(n, "lineno") else None,
            getattr(n, "col_offset", None),
            (n.end_lineno - base_ln) if hasattr(n, "end_lineno") and n.end_lineno is not None else None,
            getattr(n, "end_col_offset", None),
          )
          for n in ast.walk(fn_node)
        ]
        h.update(b"\0rel_spans\0")
        h.update(repr(rel_spans).encode("utf-8"))
        h.update(b"\0")
      except (UnsupportedError, OSError, TypeError, SyntaxError):
        # Cannot reliably inspect source/AST -> decline persistent disk reuse.
        h.update(b"no_source\0")
        trackable = False

      if fn.__defaults__:
        h.update(b"defs\0")
        for default_val in fn.__defaults__:
          sub_sha, sub_ok = _fp_value(default_val, as_global=False)
          h.update(sub_sha.encode("ascii"))
          trackable = trackable and sub_ok
      if fn.__kwdefaults__:
        h.update(b"kwdefs\0")
        for k in sorted(fn.__kwdefaults__.keys()):
          h.update(k.encode("utf-8"))
          h.update(b"=")
          sub_sha, sub_ok = _fp_value(fn.__kwdefaults__[k], as_global=False)
          h.update(sub_sha.encode("ascii"))
          trackable = trackable and sub_ok

      if fn.__code__.co_freevars:
        h.update(b"closure\0")
        cells = fn.__closure__ or ()
        for cname, cell in zip(fn.__code__.co_freevars, cells):
          h.update(cname.encode("utf-8"))
          h.update(b":")
          try:
            cval = cell.cell_contents
          except ValueError:
            h.update(b"unbound\0")
            continue
          sub_sha, sub_ok = _fp_value(cval, as_global=False)
          h.update(sub_sha.encode("ascii"))
          trackable = trackable and sub_ok

      global_names = _collect_code_globals(fn.__code__)
      if fn_node is not None:
        bare_uses, attr_chains, ast_ok = _extract_ast_global_refs(fn_node, global_names)
        trackable = trackable and ast_ok
      else:
        bare_uses = set(global_names)
        attr_chains = {}

      g = fn.__globals__
      is_parakeet_lib = bool(g.get("__parakeet_lib__"))
      bdict = builtins.__dict__
      h.update(b"globals\0")
      for gname in sorted(global_names):
        h.update(gname.encode("utf-8"))
        h.update(b":")
        if gname in g:
          obj = g[gname]
          if gname in _UNTRACKABLE_BUILTINS and obj is bdict.get(gname):
            h.update(b"dynamic_builtin\0")
            trackable = False
            continue
          if isinstance(obj, pytypes.ModuleType):
            if gname in bare_uses:
              sub_sha, sub_ok = _fp_value(obj, as_global=True)
              h.update(sub_sha.encode("ascii"))
              trackable = trackable and sub_ok
            chains = sorted(attr_chains.get(gname, ()))
            if not chains and gname not in bare_uses and not _is_known_module_name(obj.__name__):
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
                sub_sha, sub_ok = _fp_value(cur, as_global=False)
                h.update(sub_sha.encode("ascii"))
                trackable = trackable and sub_ok
          else:
            sub_sha, sub_ok = _fp_value(obj, as_global=not is_parakeet_lib)
            h.update(sub_sha.encode("ascii"))
            trackable = trackable and sub_ok
            if isinstance(obj, type) and gname in attr_chains:
              for chain in sorted(attr_chains[gname]):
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
                  sub_sha, sub_ok = _fp_value(cur, as_global=False)
                  h.update(sub_sha.encode("ascii"))
                  trackable = trackable and sub_ok
        elif gname in bdict:
          if gname in _UNTRACKABLE_BUILTINS:
            h.update(b"dynamic_builtin\0")
            trackable = False
          else:
            h.update(b"builtin\0")
        else:
          h.update(b"unbound_global\0")

      res = (h.hexdigest(), trackable)
      memo[(oid, False)] = res
      return res
    finally:
      active.discard(oid)

  def _fp_value(obj: Any, *, as_global: bool) -> tuple[str, bool]:
    h = hashlib.sha256()
    if obj is None or obj is Ellipsis or isinstance(obj, (str, bytes)):
      _hash_scalar_value(h, obj)
      return h.hexdigest(), True
    if isinstance(obj, (bool, int, float, np.generic)):
      if as_global:
        leaves: list = []
        try:
          k = sig.classify(obj, leaves)
        except Exception:  # noqa: BLE001
          return h.hexdigest(), False
        ok = _hash_sig_key(h, k)
        return h.hexdigest(), ok
      _hash_scalar_value(h, obj)
      return h.hexdigest(), True
    if isinstance(obj, complex):
      _hash_scalar_value(h, obj)
      return h.hexdigest(), True
    if isinstance(obj, np.ndarray):
      if as_global:
        leaves = []
        try:
          k = sig.classify(obj, leaves)
        except Exception:  # noqa: BLE001
          return h.hexdigest(), False
        ok = _hash_sig_key(h, k)
        if not obj.flags.writeable and obj.ndim == 1 and 1 <= obj.shape[0] <= 65536:
          h.update(f"ro_len:{obj.shape[0]}\0".encode())
        return h.hexdigest(), ok
      # Constant / default ndarray: cannot guarantee immutability if writeable.
      if not obj.flags.writeable:
        h.update(f"ro_arr:{obj.dtype.str}:{obj.shape!r}:".encode())
        h.update(np.ascontiguousarray(obj).tobytes())
        return h.hexdigest(), True
      return h.hexdigest(), False
    if getattr(obj, "__parakeet_core_op__", False):
      h.update(f"core_op:{obj.op_id}:{obj.policy}:{obj.max_inline_ops}\0".encode())
      sub_sha, sub_ok = _fp_function(obj.fn)
      h.update(sub_sha.encode("ascii"))
      return h.hexdigest(), sub_ok
    if hasattr(obj, "__parakeet_fn__") and isinstance(obj.__parakeet_fn__, pytypes.FunctionType):
      h.update(b"parakeet_fn\0")
      sub_sha, sub_ok = _fp_function(obj.__parakeet_fn__)
      h.update(sub_sha.encode("ascii"))
      return h.hexdigest(), sub_ok
    if isinstance(obj, pytypes.FunctionType):
      return _fp_function(obj)
    if isinstance(obj, functools.partial):
      h.update(b"partial\0")
      sub_sha, ok = _fp_value(obj.func, as_global=False)
      h.update(sub_sha.encode("ascii"))
      for a in obj.args:
        a_sha, a_ok = _fp_value(a, as_global=False)
        h.update(a_sha.encode("ascii"))
        ok = ok and a_ok
      for k in sorted((obj.keywords or {}).keys()):
        h.update(k.encode("utf-8"))
        h.update(b"=")
        v_sha, v_ok = _fp_value(obj.keywords[k], as_global=False)
        h.update(v_sha.encode("ascii"))
        ok = ok and v_ok
      return h.hexdigest(), ok
    if isinstance(obj, pytypes.MethodType):
      h.update(b"method\0")
      f_sha, f_ok = _fp_value(obj.__func__, as_global=False)
      s_sha, s_ok = _fp_value(obj.__self__, as_global=False)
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
      if _is_known_module_name(obj.__module__):
        h.update(f"known_type:{obj.__module__}:{obj.__qualname__}\0".encode())
        fields = getattr(obj, "__dataclass_fields__", None)
        if isinstance(fields, dict):
          h.update(repr(tuple(fields.keys())).encode("utf-8"))
        return h.hexdigest(), True
      oid = id(obj)
      if oid in active:
        h.update(f"cycle_cls:{obj.__module__}:{obj.__qualname__}\0".encode())
        return h.hexdigest(), True
      cached = memo.get((oid, False))
      if cached is not None:
        return cached
      active.add(oid)
      try:
        h.update(f"user_cls:{obj.__qualname__}\0".encode())
        ok = True
        try:
          src = inspect.getsource(obj)
          h.update(src.encode("utf-8"))
        except (OSError, TypeError):
          ok = False
        for attr_name in sorted(obj.__dict__.keys()):
          if attr_name in (
            "__dict__",
            "__weakref__",
            "__doc__",
            "__module__",
            "__firstlineno__",
            "__static_attributes__",
          ):
            continue
          raw_attr = obj.__dict__[attr_name]
          if isinstance(raw_attr, (staticmethod, classmethod)):
            raw_attr = raw_attr.__func__
          elif isinstance(raw_attr, property):
            raw_attr = raw_attr.fget
          if isinstance(raw_attr, pytypes.FunctionType):
            m_sha, m_ok = _fp_function(raw_attr)
            h.update(attr_name.encode("utf-8"))
            h.update(m_sha.encode("ascii"))
            ok = ok and m_ok
        res = (h.hexdigest(), ok)
        memo[(oid, False)] = res
        return res
      finally:
        active.discard(oid)
    if isinstance(obj, tuple):
      h.update(b"tuple(")
      ok = True
      for item in obj:
        i_sha, i_ok = _fp_value(item, as_global=False)
        h.update(i_sha.encode("ascii"))
        ok = ok and i_ok
      h.update(b")")
      return h.hexdigest(), ok
    if isinstance(obj, frozenset):
      h.update(b"frozenset(")
      ok = True
      parts: list[str] = []
      for item in obj:
        i_sha, i_ok = _fp_value(item, as_global=False)
        parts.append(i_sha)
        ok = ok and i_ok
      for p in sorted(parts):
        h.update(p.encode("ascii"))
      h.update(b")")
      return h.hexdigest(), ok
    if isinstance(obj, pytypes.ModuleType):
      if _is_known_module_name(obj.__name__):
        h.update(f"known_mod:{obj.__name__}\0".encode())
        return h.hexdigest(), True
      h.update(f"user_mod:{obj.__name__}\0".encode())
      return h.hexdigest(), False
    # Mutable containers, custom object instances, or opaque callables cannot be reliably fingerprinted.
    h.update(f"opaque:{type(obj).__module__}:{type(obj).__qualname__}\0".encode())
    return h.hexdigest(), False

  root_sha, root_ok = _fp_value(root, as_global=False)
  return _DepFingerprint(
    sha=root_sha[:24],
    trackable=root_ok,
    globals_map=globals_map,
    visited_fn_ids=frozenset(visited_fn_ids),
    source_anchors=tuple(source_anchors),
  )


def _callable_source_sha(fn: Callable) -> str:
  """Compute a deterministic transitive content SHA for a Python callable or Parakeet primitive."""
  return _fingerprint_callable_deps(fn).sha[:20]


def _short_dtype_tag(dtypes: tuple[tuple, ...]) -> str:
  parts: list[str] = []
  short = {
    "bool": "b",
    "int8": "i8",
    "int16": "i16",
    "int32": "i32",
    "int64": "i64",
    "uint8": "u8",
    "uint16": "u16",
    "uint32": "u32",
    "uint64": "u64",
    "float16": "f16",
    "bfloat16": "bf16",
    "float32": "f32",
    "float64": "f64",
  }
  for item in dtypes:
    kind = item[0]
    if kind == "a":
      parts.append(f"{short.get(item[1], item[1])}_{item[2]}d")
    elif kind == "s":
      parts.append(short.get(item[1], item[1]))
    elif kind == "none":
      parts.append("none")
    elif kind == "fn":
      parts.append(f"fn_{item[1][:6]}")
    elif kind == "str":
      parts.append(_sanitize_token(item[1])[:8])
    else:
      parts.append(_sanitize_token(str(kind))[:8])
  return "_".join(parts) or "void"


def _target_profile_key(target: TargetProfile, device=None) -> tuple[str, str]:
  """Return ``(canonical_target_profile_key, short_target_tag)``."""
  kind = target.kind
  if kind == "cpu":
    key = f"cpu|vw={target.vector_width}|l1={target.l1_bytes}|l2={target.l2_bytes}|tb={target.tile_bytes}"
    return key, "cpu"
  if kind == "cuda":
    sim = bool(getattr(device, "simulated", False)) or (
      os.environ.get("PARAKEET_CUDA_SIMULATE", "").strip().lower() not in ("", "0", "false", "no")
    )
    if sim:
      cxx = getattr(getattr(device, "driver", None), "cxx", "cxx")
      return f"cuda_sim|cxx={cxx}", "cuda_sim"
    arch = target.nvrtc_arch(accelerated=False) if hasattr(target, "nvrtc_arch") else ""
    cc = getattr(target, "compute_capability", (0, 0))
    key = f"cuda|cc={cc[0]}_{cc[1]}|arch={arch}|cc_mode={config.cuda_compiler}|tc={int(config.tensor_cores)}"
    return key, f"cuda_sm{cc[0]}{cc[1]}"
  if kind == "metal":
    safe = _sanitize_token(target.name)[:24]
    return f"metal|{target.name}", f"metal_{safe}"
  return f"{kind}|{target.name}", _sanitize_token(kind)


@dataclass(frozen=True)
class CoreOpKey:
  """Strictly shape- and caller-agnostic cache key for a Tier-1 outlined ``@core_op``."""

  abi_ver: str
  op_id: str
  dtypes: tuple[tuple, ...]
  target_profile_key: str
  toolchain_fingerprint: str
  content_sha: str
  target_tag: str = "cpu"

  @property
  def digest(self) -> str:
    payload = "\0".join(
      [
        self.abi_ver,
        self.op_id,
        repr(self.dtypes),
        self.target_profile_key,
        self.toolchain_fingerprint,
        self.content_sha,
      ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

  @property
  def filename_stem(self) -> str:
    op_tok = _sanitize_token(self.op_id)
    dt_tok = _short_dtype_tag(self.dtypes)
    tgt_tok = _sanitize_token(self.target_tag)
    return f"core_op_{op_tok}_{dt_tok}_{tgt_tok}_{self.digest[:16]}"


def _serialize_result_spec(spec: tuple) -> list:
  tag = spec[0]
  if tag == "s":
    t: ScalarType = spec[1]
    return ["s", t.name, bool(t.weak)]
  if tag == "a":
    t = spec[1]
    rank = int(spec[2])
    ro = bool(len(spec) > 3 and spec[3])
    return ["a", t.name, rank, ro]
  if tag == "t":
    return ["t", *(_serialize_result_spec(item) for item in spec[1:])]
  if tag == "n":
    return ["n"]
  if tag == "static":
    val = spec[1]
    if val is None or isinstance(val, (bool, int, float, str)):
      return ["static", val]
    raise TypeError(f"non-JSON static result_spec value: {val!r}")
  raise TypeError(f"unsupported core_op result_spec tag {tag!r}")


def _deserialize_result_spec(data: list) -> tuple:
  tag = data[0]
  if tag == "s":
    return ("s", ScalarType(data[1], bool(data[2])))
  if tag == "a":
    elt = ScalarType(data[1], False)
    rank = int(data[2])
    ro = bool(data[3])
    return ("a", elt, rank, True) if ro else ("a", elt, rank)
  if tag == "t":
    return ("t", *(_deserialize_result_spec(item) for item in data[1:]))
  if tag == "n":
    return ("n",)
  if tag == "static":
    return ("static", data[1])
  raise ValueError(f"unknown serialized result_spec tag {tag!r}")


def _serialize_params_plan(plan: list[tuple]) -> list[list]:
  out: list[list] = []
  for entry in plan:
    if entry[0] == "a":
      _, elt, rank, stride_axes = entry[:4]
      out.append(["a", elt.name, int(rank), None if stride_axes is None else list(stride_axes)])
    else:
      _, elt = entry[:2]
      out.append(["s", elt.name, bool(elt.weak)])
  return out


def _deserialize_params_plan(data: list[list]) -> list[tuple]:
  out: list[tuple] = []
  for entry in data:
    if entry[0] == "a":
      out.append(("a", ScalarType(entry[1], False), int(entry[2]), None if entry[3] is None else tuple(entry[3])))
    else:
      out.append(("s", ScalarType(entry[1], bool(entry[2]))))
  return out


def _serialize_results_plan(plan: list[tuple]) -> list[list]:
  out: list[list] = []
  for entry in plan:
    if entry[0] == "a":
      _, elt, rank, o_pos = entry
      out.append(["a", elt.name, int(rank), int(o_pos)])
    else:
      _, elt, pos = entry
      out.append(["s", elt.name, bool(elt.weak), int(pos)])
  return out


def _deserialize_results_plan(data: list[list]) -> list[tuple]:
  out: list[tuple] = []
  for entry in data:
    if entry[0] == "a":
      out.append(("a", ScalarType(entry[1], False), int(entry[2]), int(entry[3])))
    else:
      out.append(("s", ScalarType(entry[1], bool(entry[2])), int(entry[3])))
  return out


def _match_source_anchor(loc: SourceLocation, anchors: Sequence[_SourceAnchor]) -> int | None:
  """Return the narrowest matching anchor index for ``loc``, or ``None``."""
  best_idx: int | None = None
  best_rank: tuple[int, int] | None = None
  for idx, a in enumerate(anchors):
    if a.filename == loc.filename and a.firstlineno <= loc.lineno <= a.endlineno:
      # Prefer exact function name match, then tightest span (handles nested functions cleanly).
      rank = (0 if a.name == loc.function else 1, a.endlineno - a.firstlineno)
      if best_rank is None or rank < best_rank:
        best_rank = rank
        best_idx = idx
  return best_idx


def _serialize_loc(loc: SourceLocation | None, source_anchors: Sequence[_SourceAnchor] = ()) -> dict[str, Any] | None:
  if loc is None:
    return None
  anchor_idx = _match_source_anchor(loc, source_anchors)
  if anchor_idx is not None:
    a = source_anchors[anchor_idx]
    return {
      "kind": "anchor",
      "anchor": anchor_idx,
      "anchor_qualname": a.qualname,
      "rel_lineno": int(loc.lineno) - a.firstlineno,
      "col": int(loc.col),
      "end_col": None if loc.end_col is None else int(loc.end_col),
      "function": str(loc.function),
    }
  try:
    resolved = Path(loc.filename).resolve()
    if resolved.is_relative_to(_PARAKEET_PKG_ROOT):
      return {
        "kind": "pkg",
        "pkg_rel": str(resolved.relative_to(_PARAKEET_PKG_ROOT)),
        "lineno": int(loc.lineno),
        "col": int(loc.col),
        "end_col": None if loc.end_col is None else int(loc.end_col),
        "function": str(loc.function),
      }
  except (OSError, ValueError):
    pass
  return {
    "kind": "unmapped",
    "filename": str(loc.filename),
    "lineno": int(loc.lineno),
    "col": int(loc.col),
    "end_col": None if loc.end_col is None else int(loc.end_col),
    "function": str(loc.function),
  }


def _deserialize_loc(
  raw_loc: dict[str, Any] | None, active_anchors: Sequence[_SourceAnchor] = ()
) -> tuple[SourceLocation | None, bool]:
  if raw_loc is None:
    return None, True
  kind = raw_loc.get("kind")
  if kind == "anchor":
    idx = int(raw_loc["anchor"])
    if idx < 0 or idx >= len(active_anchors):
      return None, False
    a = active_anchors[idx]
    if a.qualname != raw_loc.get("anchor_qualname"):
      return None, False
    new_lineno = a.firstlineno + int(raw_loc["rel_lineno"])
    if new_lineno < a.firstlineno or new_lineno > a.endlineno:
      return None, False
    return (
      SourceLocation(
        filename=a.filename,
        lineno=new_lineno,
        col=int(raw_loc.get("col", 0)),
        end_col=None if raw_loc.get("end_col") is None else int(raw_loc["end_col"]),
        function=str(raw_loc.get("function", a.name)),
      ),
      True,
    )
  if kind == "pkg":
    pkg_rel = raw_loc.get("pkg_rel")
    if not isinstance(pkg_rel, str):
      return None, False
    return (
      SourceLocation(
        filename=str(_PARAKEET_PKG_ROOT / pkg_rel),
        lineno=int(raw_loc["lineno"]),
        col=int(raw_loc.get("col", 0)),
        end_col=None if raw_loc.get("end_col") is None else int(raw_loc["end_col"]),
        function=str(raw_loc.get("function", "?")),
      ),
      True,
    )
  # Unmapped or legacy absolute locations cannot be safely remapped across relocated sources (#890).
  return None, False


def _serialize_errors(
  errors: Sequence[ir.ErrorInfo], source_anchors: Sequence[_SourceAnchor] = ()
) -> list[dict[str, Any]]:
  out: list[dict[str, Any]] = []
  for err in errors:
    entry: dict[str, Any] = {
      "exc": str(err.exc),
      "fmt": str(err.fmt),
      "loc": _serialize_loc(err.loc, source_anchors),
    }
    if err.context_locs:
      entry["context_locs"] = [
        loc_d for loc in err.context_locs if (loc_d := _serialize_loc(loc, source_anchors)) is not None
      ]
    out.append(entry)
  return out


def _deserialize_errors(
  data: list[dict[str, Any]], active_anchors: Sequence[_SourceAnchor] = ()
) -> tuple[ir.ErrorInfo, ...] | None:
  out: list[ir.ErrorInfo] = []
  for item in data:
    loc, ok = _deserialize_loc(item.get("loc"), active_anchors)
    if not ok:
      return None
    raw_ctx = item.get("context_locs") or ()
    ctx_list: list[SourceLocation] = []
    for raw_cl in raw_ctx:
      cl, cl_ok = _deserialize_loc(raw_cl, active_anchors)
      if not cl_ok:
        return None
      if cl is not None:
        ctx_list.append(cl)
    out.append(ir.ErrorInfo(exc=str(item["exc"]), fmt=str(item["fmt"]), loc=loc, context_locs=tuple(ctx_list)))
  return tuple(out)


def _relocate_error_info(err: ir.ErrorInfo, caller_loc: SourceLocation | None) -> ir.ErrorInfo:
  """Relocate a child ``ErrorInfo`` into an enclosing caller while preserving its
  original exception class, format string, source span, and enclosing call context."""
  if err.loc is None:
    return ir.ErrorInfo(exc=err.exc, fmt=err.fmt, loc=caller_loc, context_locs=err.context_locs)
  ctx = (*err.context_locs, caller_loc) if caller_loc is not None else err.context_locs
  return ir.ErrorInfo(exc=err.exc, fmt=err.fmt, loc=err.loc, context_locs=ctx)


@dataclass(frozen=True)
class CoreOpImplicitSpec:
  """Persisted descriptor for a global implicit referenced by an outlined ``@core_op``."""

  owner_kind: str  # "self" | "module"
  owner_module: str | None
  name: str
  type_key: tuple
  has_runtime_leaf: bool


def _count_runtime_leaves(key: tuple) -> int:
  tag = key[0]
  if tag in ("s", "a"):
    return 1
  if tag == "r":
    return 3
  if tag == "rec":
    return _count_runtime_leaves(key[2])
  if tag in ("t", "sl", "bm", "partial"):
    return sum(_count_runtime_leaves(k) for k in key[1:])
  if tag == "fn" and isinstance(key[3], tuple):
    total = sum(_count_runtime_leaves(k) for _, k in key[3])
    if len(key) > 4:
      total += sum(_count_runtime_leaves(k) for k in key[4])
      total += sum(_count_runtime_leaves(k) for _, k in key[5])
    return total
  return 0


def _has_static_key(key: tuple) -> bool:
  tag = key[0]
  if tag == "c":
    return True
  if tag == "s":
    return isinstance(key[1], StaticInt)
  if tag == "a":
    return len(key) > 5
  if tag == "rec":
    return _has_static_key(key[2])
  if tag in ("t", "sl", "bm", "partial"):
    return any(_has_static_key(k) for k in key[1:])
  if tag == "fn" and isinstance(key[3], tuple):
    if any(_has_static_key(k) for _, k in key[3]):
      return True
    if len(key) > 4:
      if any(_has_static_key(k) for k in key[4]):
        return True
      if any(_has_static_key(k) for _, k in key[5]):
        return True
  return False


def _serialize_implicit_type_key(key: tuple) -> list:
  tag = key[0]
  if tag == "identity":
    return ["identity"]
  if tag == "s":
    t: ScalarType = key[1]
    return ["s", t.name, bool(t.weak)]
  if tag == "a":
    t = key[1]
    rank = int(key[2])
    layout = key[3]
    if isinstance(layout, str):
      ser_layout: Any = layout
    else:
      lkind, larg = layout
      ser_layout = [lkind, list(larg) if isinstance(larg, tuple) else int(larg)]
    ones = [bool(b) for b in key[4]]
    return ["a", t.name, rank, ser_layout, ones]
  raise TypeError(f"unsupported core_op implicit type_key {key!r}")


def _deserialize_implicit_type_key(data: list) -> tuple:
  tag = data[0]
  if tag == "identity":
    return ("identity",)
  if tag == "s":
    return ("s", ScalarType(data[1], bool(data[2])))
  if tag == "a":
    elt = ScalarType(data[1], False)
    rank = int(data[2])
    raw_layout = data[3]
    if isinstance(raw_layout, str):
      layout: Any = raw_layout
    else:
      lkind, larg = raw_layout
      layout = (lkind, tuple(int(x) for x in larg) if isinstance(larg, list) else int(larg))
    ones = tuple(bool(b) for b in data[4])
    return ("a", elt, rank, layout, ones)
  raise ValueError(f"unknown serialized implicit type_key tag {tag!r}")


def _serialize_implicit_specs(specs: Sequence[CoreOpImplicitSpec]) -> list[dict[str, Any]]:
  return [
    {
      "owner_kind": s.owner_kind,
      "owner_module": s.owner_module,
      "name": s.name,
      "type_key": _serialize_implicit_type_key(s.type_key),
      "has_runtime_leaf": bool(s.has_runtime_leaf),
    }
    for s in specs
  ]


def _deserialize_implicit_specs(data: list[dict[str, Any]]) -> tuple[CoreOpImplicitSpec, ...]:
  out: list[CoreOpImplicitSpec] = []
  for item in data:
    owner_kind = str(item["owner_kind"])
    if owner_kind not in ("self", "module"):
      raise ValueError(f"unknown implicit owner_kind {owner_kind!r}")
    out.append(
      CoreOpImplicitSpec(
        owner_kind=owner_kind,
        owner_module=None if item.get("owner_module") is None else str(item["owner_module"]),
        name=str(item["name"]),
        type_key=_deserialize_implicit_type_key(item["type_key"]),
        has_runtime_leaf=bool(item["has_runtime_leaf"]),
      )
    )
  return tuple(out)


def _resolve_implicit_globals(op: CoreOp, imp_spec: CoreOpImplicitSpec) -> dict[str, Any] | None:
  if imp_spec.owner_kind == "self":
    return op.fn.__globals__
  if imp_spec.owner_kind == "module" and imp_spec.owner_module:
    mod = sys.modules.get(imp_spec.owner_module)
    if mod is not None:
      return getattr(mod, "__dict__", None)
  return None


def _extract_implicit_specs(
  op: CoreOp,
  implicits: Sequence[Any],
  globals_map: dict[int, tuple[str, str | None]],
  visited_fn_ids: frozenset[int],
) -> tuple[tuple[CoreOpImplicitSpec, ...], bool, bool]:
  """Inspect ``elaborated.implicits`` and return ``(specs, can_outline, can_persist)``."""
  specs: list[CoreOpImplicitSpec] = []
  can_persist = True
  self_gid = id(op.fn.__globals__)

  for imp in implicits:
    if imp.static or _has_static_key(imp.type_key):
      return (), False, False
    n_leaves = _count_runtime_leaves(imp.type_key)
    key = imp.key
    if isinstance(key, tuple) and len(key) == 3 and key[0] == "global":
      _, g_id, name = key
      owner = globals_map.get(g_id)
      if owner is None:
        if g_id == self_gid:
          owner = ("self", None)
        else:
          can_persist = False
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
      if n_leaves == 0:
        if owner is not None:
          specs.append(CoreOpImplicitSpec(owner[0], owner[1], str(name), ("identity",), has_runtime_leaf=False))
        else:
          can_persist = False
      elif n_leaves == 1 and owner is not None and imp.type_key[0] in ("s", "a"):
        try:
          _serialize_implicit_type_key(imp.type_key)
        except TypeError:
          return (), False, False
        specs.append(CoreOpImplicitSpec(owner[0], owner[1], str(name), imp.type_key, has_runtime_leaf=True))
      else:
        return (), False, False
    else:
      if n_leaves > 0:
        return (), False, False
      if isinstance(key, tuple) and len(key) >= 2 and key[0] in ("default", "kwdefault"):
        if key[1] not in visited_fn_ids:
          can_persist = False
      elif isinstance(key, tuple) and len(key) == 2 and key[0] == "const":
        if not (imp.type_key and imp.type_key[0] == "fn" and key[1] in visited_fn_ids):
          can_persist = False
      else:
        can_persist = False

  return tuple(specs), True, can_persist


@dataclass(frozen=True)
class _ArrayArgSpec:
  dtype: ScalarType | None  # None means wildcard ("*") expanded over prewarm_core dtypes
  rank: int


@dataclass(frozen=True)
class _ScalarArgSpec:
  dtype: ScalarType | None  # None means wildcard ("*") expanded over prewarm_core dtypes


@dataclass(frozen=True)
class PrewarmSpec:
  """Declarative prewarm signature for a ``@core_op``.

  Parameters
  ----------
  args : tuple
      Positional argument descriptors. Each entry may be:

      - ``(dtype, rank)`` for a strided array argument, where ``dtype`` is a
        dtype name / NumPy dtype / :class:`~parakeet.ndtypes.ScalarType` or
        ``"*"`` / ``None`` to expand across the ``dtypes`` passed to
        :func:`~parakeet.prewarm_core`.
      - ``("scalar", dtype)``, a ``ScalarType`` / NumPy dtype / Python scalar
        type or sample scalar for a scalar argument.
      - An ``np.ndarray`` sample (using its dtype and rank).
      - A static value (``None``, ``str``, or non-closure callable).
  kwargs : tuple of (str, Any), optional
      Keyword argument descriptors in ``((name, spec), ...)`` form.
  targets : tuple of str, optional
      Subset of target families (``"cpu"``, ``"cuda"``, ``"metal"``) eligible
      for this prewarm spec. ``None`` prewarms on all requested targets.
  """

  args: tuple[Any, ...]
  kwargs: tuple[tuple[str, Any], ...] = ()
  targets: tuple[str, ...] | None = None


@dataclass(frozen=True)
class _PrewarmRecipe:
  param_names: tuple[str, ...]
  dtypes_key: tuple[tuple, ...]
  compile_arg_keys: tuple[tuple, ...]
  static_content_extra: str
  label: str
  persist_disk: bool = True


def _parse_dtype_or_wildcard(raw: Any) -> tuple[bool, ScalarType | None]:
  if raw is None or raw == "*":
    return True, None
  if isinstance(raw, ScalarType):
    return True, raw.strong
  if raw is bool:
    return True, Bool
  if raw is int:
    return True, Int64
  if raw is float:
    return True, Float64
  if isinstance(raw, np.dtype) or (isinstance(raw, type) and issubclass(raw, np.generic)):
    try:
      return True, from_dtype(np.dtype(raw)).strong
    except TypeError:
      return False, None
  if isinstance(raw, str):
    try:
      return True, from_dtype(np.dtype(raw)).strong
    except TypeError:
      return False, None
  return False, None


def _parse_prewarm_arg(raw: Any) -> Any:
  if isinstance(raw, (_ArrayArgSpec, _ScalarArgSpec)):
    return raw
  if isinstance(raw, (np.ndarray, DeviceArray)):
    return _ArrayArgSpec(from_dtype(raw.dtype).strong, int(raw.ndim))
  if isinstance(raw, (tuple, list)) and len(raw) == 2:
    first, second = raw
    if first == "scalar":
      ok, dt = _parse_dtype_or_wildcard(second)
      if not ok:
        raise ValueError(f"unsupported scalar dtype {second!r} in prewarm_specs")
      return _ScalarArgSpec(dt)
    if isinstance(second, int) and not isinstance(second, bool):
      if second < 0:
        raise ValueError(f"array rank in prewarm_specs must be non-negative, got {second}")
      ok, dt = _parse_dtype_or_wildcard(first)
      if not ok:
        raise ValueError(f"unsupported dtype {first!r} in prewarm_specs")
      return _ArrayArgSpec(dt, int(second))
  if isinstance(raw, ScalarType):
    return _ScalarArgSpec(raw.strong)
  if raw is bool:
    return _ScalarArgSpec(Bool)
  if raw is int:
    return _ScalarArgSpec(Int64)
  if raw is float:
    return _ScalarArgSpec(Float64)
  if isinstance(raw, np.dtype) or (isinstance(raw, type) and issubclass(raw, np.generic)):
    return _ScalarArgSpec(from_dtype(np.dtype(raw)).strong)
  if isinstance(raw, (bool, np.bool_)):
    return _ScalarArgSpec(Bool)
  if isinstance(raw, (int, np.integer)):
    elt = from_dtype(raw.dtype).strong if isinstance(raw, np.integer) else Int64
    return _ScalarArgSpec(elt)
  if isinstance(raw, (float, np.floating)):
    elt = from_dtype(raw.dtype).strong if isinstance(raw, np.floating) else Float64
    return _ScalarArgSpec(elt)
  if raw is None or isinstance(raw, str):
    return raw
  if callable(raw) and not (isinstance(raw, pytypes.FunctionType) and raw.__closure__):
    return raw
  raise TypeError(f"unsupported prewarm_specs argument descriptor: {raw!r}")


def _normalize_prewarm_spec_entry(sig_obj: inspect.Signature, entry: Any) -> PrewarmSpec:
  raw_targets: Sequence[str] | None = None
  raw_kwargs: dict[str, Any] = {}

  if isinstance(entry, PrewarmSpec):
    raw_args: Sequence[Any] = entry.args
    raw_kwargs = dict(entry.kwargs)
    raw_targets = entry.targets
  elif isinstance(entry, dict):
    bad_keys = set(entry.keys()) - {"args", "kwargs", "targets"}
    if bad_keys:
      raise ValueError(f"unsupported keys in prewarm_specs dict: {sorted(bad_keys)}")
    args_val = entry.get("args", ())
    if not isinstance(args_val, (tuple, list)):
      raise TypeError("prewarm_specs dict 'args' must be a tuple or list")
    raw_args = args_val
    kw_val = entry.get("kwargs", {})
    if not isinstance(kw_val, dict):
      raise TypeError("prewarm_specs dict 'kwargs' must be a dict")
    raw_kwargs = kw_val
    raw_targets = entry.get("targets")
  elif isinstance(entry, (tuple, list)):
    # Single-array shorthand: ("float32", 1), (np.float32, 2), ("*", 1), etc.
    if len(entry) == 2 and isinstance(entry[1], int) and not isinstance(entry[1], bool):
      first, second = entry
      if second < 0:
        raise ValueError(f"array rank in prewarm_specs must be non-negative, got {second}")
      ok, dt = _parse_dtype_or_wildcard(first)
      if ok:
        raw_args = (_ArrayArgSpec(dt, int(second)),)
      elif isinstance(first, str):
        raise ValueError(f"unsupported dtype {first!r} in prewarm_specs")
      else:
        raw_args = entry
    elif len(entry) == 2 and entry[0] == "scalar":
      raw_args = (_parse_prewarm_arg(entry),)
    else:
      raw_args = entry
  elif isinstance(entry, (np.ndarray, DeviceArray)):
    raw_args = (entry,)
  else:
    raise TypeError(f"unsupported prewarm_specs entry: {entry!r}")

  norm_targets: tuple[str, ...] | None = None
  if raw_targets is not None:
    if isinstance(raw_targets, str) or not isinstance(raw_targets, Sequence):
      raise TypeError("prewarm_specs targets must be a sequence of target names")
    seen_t: list[str] = []
    for t in raw_targets:
      nt = _normalize_prewarm_target(t)
      if nt not in seen_t:
        seen_t.append(nt)
    norm_targets = tuple(seen_t)

  parsed_args = tuple(_parse_prewarm_arg(a) for a in raw_args)
  parsed_kwargs = tuple((str(k), _parse_prewarm_arg(v)) for k, v in raw_kwargs.items())
  # Validate eagerly that the spec binds cleanly to the decorated function's signature.
  sig_obj.bind(*parsed_args, **dict(parsed_kwargs))
  return PrewarmSpec(args=parsed_args, kwargs=parsed_kwargs, targets=norm_targets)


def _normalize_prewarm_specs(
  sig_obj: inspect.Signature,
  policy: str,
  prewarm_specs: Any,
) -> tuple[tuple[PrewarmSpec, ...], Callable | None]:
  if prewarm_specs is None:
    return (), None
  if callable(prewarm_specs):
    if policy == "inline":
      raise ValueError("@core_op with policy='inline' cannot declare prewarm_specs")
    return (), prewarm_specs
  if isinstance(prewarm_specs, (str, bytes)) or not isinstance(prewarm_specs, Sequence):
    raise TypeError(f"prewarm_specs must be a sequence of specs or a callable, got {type(prewarm_specs).__name__}")
  if policy == "inline" and len(prewarm_specs) > 0:
    raise ValueError("@core_op with policy='inline' cannot declare prewarm_specs")
  specs = tuple(_normalize_prewarm_spec_entry(sig_obj, item) for item in prewarm_specs)
  return specs, None


def _signed_i64_addr(addr: int) -> np.int64:
  return np.int64(ctypes.c_int64(addr).value)


class CompiledCoreOp:
  """A loaded, shape-polymorphic compiled Tier-1 ``@core_op`` binary."""

  def __init__(
    self,
    *,
    cache_key: CoreOpKey,
    lib_path: Path,
    lib: ctypes.CDLL,
    n_ia: int,
    n_fa: int,
    n_io: int,
    n_fo: int,
    params_plan: list[tuple],
    results_plan: list[tuple],
    result_spec: tuple,
    backend_kind: str,
    errors: Sequence[ir.ErrorInfo] = (),
    implicit_specs: Sequence[CoreOpImplicitSpec] = (),
    spec=None,
    backend=None,
    source_anchors: Sequence[_SourceAnchor] = (),
    serialized_errors: list[dict[str, Any]] | None = None,
  ) -> None:
    self.cache_key = cache_key
    self.lib_path = lib_path
    self.lib = lib
    self.entry = lib.parakeet_entry
    self.entry.restype = ctypes.c_int32
    self.entry.argtypes = [ctypes.c_void_p] * 5
    self.decref = lib.parakeet_decref
    self.decref.restype = None
    self.decref.argtypes = [ctypes.c_void_p]
    self.n_ia = n_ia
    self.n_fa = n_fa
    self.n_io = max(n_io, 1)
    self.n_fo = max(n_fo, 1)
    self.params_plan = params_plan
    self.results_plan = results_plan
    self.result_spec = result_spec
    self.backend_kind = backend_kind
    self.errors: tuple[ir.ErrorInfo, ...] = tuple(errors)
    self.implicit_specs: tuple[CoreOpImplicitSpec, ...] = tuple(implicit_specs)
    self.spec = spec
    self.backend = backend
    self.source_anchors: tuple[_SourceAnchor, ...] = tuple(source_anchors)
    self._serialized_errors: list[dict[str, Any]] = (
      list(serialized_errors) if serialized_errors is not None else _serialize_errors(self.errors, self.source_anchors)
    )
    self._gpu_invoke_py = None
    self._trampoline = None

    if backend_kind in ("cuda", "metal") and spec is not None and backend is not None:
      self._gpu_invoke_py, self._trampoline = self._make_gpu_invokers(
        backend, spec, self.entry, len(self.errors), f"core_op_{self.cache_key.op_id}"
      )
      self.dispatch_addr = ctypes.cast(self._trampoline, ctypes.c_void_p).value or 0
    else:
      self.dispatch_addr = ctypes.cast(self.entry, ctypes.c_void_p).value or 0
    self._dispatch_addr_i64 = _signed_i64_addr(self.dispatch_addr)

  @staticmethod
  def _make_gpu_invokers(backend, spec, entry_fn, static_err_count: int, err_name: str):
    def _run_py(ia_ptr, fa_ptr, io_ptr, fo_ptr, eo_ptr) -> int:
      dev = backend.device()
      if dev is None:
        return int(entry_fn(ia_ptr, fa_ptr, io_ptr, fo_ptr, eo_ptr))
      # If outer native CUDA call is active on a real GPU, flush dirty host state first.
      if getattr(dev, "_native", None) is not None and getattr(dev._state, "native_token", None) is not None:
        dev.flush(mid_call=True)
      token = dev.begin_call(spec, [], pinned=None)
      rc = 0
      try:
        cb_addr = getattr(dev, "_py_callback_addr", dev.callback_address)
        ia_arr = ctypes.cast(ia_ptr, ctypes.POINTER(ctypes.c_int64))
        ia_arr[3] = cb_addr
        ia_arr[10] = 0
        rc = int(entry_fn(ia_ptr, fa_ptr, io_ptr, fo_ptr, eo_ptr))
        # Bring all core_op host-backed outputs into sync without retiring outer DEV_ONLY slots.
        dev.flush(mid_call=True)
      finally:
        pending = dev.end_call(token)
        if pending is not None:
          raise pending
      if rc != 0 and eo_ptr:
        live_errors = getattr(spec.module, "errors", ())
        if len(live_errors) > static_err_count:
          eo_arr = ctypes.cast(eo_ptr, ctypes.POINTER(ctypes.c_int64))
          ceid = int(eo_arr[0])
          if static_err_count <= ceid < len(live_errors):
            raise decode_runtime_error(err_name, live_errors, [int(eo_arr[k]) for k in range(5)])
      return rc

    def _trampoline(ia_ptr, fa_ptr, io_ptr, fo_ptr, eo_ptr) -> int:
      try:
        return int(_run_py(ia_ptr, fa_ptr, io_ptr, fo_ptr, eo_ptr))
      except BaseException as exc:  # noqa: BLE001 - never let Python exceptions escape ctypes
        dev = backend.device()
        stack = getattr(getattr(dev, "_state", None), "stack", None) if dev is not None else None
        if stack:
          outer = stack[-1]
          if outer.pending is None:
            outer.pending = exc
        return 1

    return _run_py, _CORE_OP_ENTRY_CFUNC(_trampoline)

  def get_dispatch_addr_i64(self) -> np.int64:
    """Stable getter used by ``Elaborator.implicit_value`` to supply the live function pointer."""
    return self._dispatch_addr_i64

  def resolve_runtime_implicits(self, op: CoreOp) -> list[Any] | None:
    """Validate and resolve live runtime values for persisted global implicits.

    Returns ``None`` if any required global is missing or its current type key
    no longer matches this compiled binary.
    """
    if not self.implicit_specs:
      return []
    from ..frontend import signature as sig

    out: list[Any] = []
    for imp_spec in self.implicit_specs:
      g = _resolve_implicit_globals(op, imp_spec)
      if g is None or imp_spec.name not in g:
        return None
      if not imp_spec.has_runtime_leaf:
        continue
      obj = g[imp_spec.name]
      leaves: list[Any] = []
      try:
        live_key = sig.classify(obj, leaves)
      except Exception:  # noqa: BLE001
        return None
      if live_key != imp_spec.type_key or len(leaves) != 1:
        return None
      out.append(leaves[0])
    return out

  def validate_implicits(self, op: CoreOp) -> bool:
    return self.resolve_runtime_implicits(op) is not None

  def run_direct(self, runtime_leaves: list[Any], backend) -> Any:
    """Execute this compiled core op directly from Python against ``runtime_leaves``."""
    from ..api import _decode_array_leaf, _next_rng_key, _scalar

    ia = (ctypes.c_int64 * self.n_ia)()
    fa = (ctypes.c_double * max(self.n_fa, 1))()
    hdr = backend.header()
    for idx, val in enumerate(hdr):
      ia[idx] = val
    ia[5] = _next_rng_key()
    ia[10] = 0

    keep_arrays: list[np.ndarray] = []
    i_pos = runtime_c.HEADER_SLOTS
    f_pos = 0
    for entry, lv in zip(self.params_plan, runtime_leaves, strict=True):
      if entry[0] == "a":
        elt: ScalarType = entry[1]
        rank: int = entry[2]
        stride_axes = entry[3]
        arr = lv.numpy() if isinstance(lv, DeviceArray) else np.asarray(lv, dtype=elt.dtype)
        if not arr.flags.aligned or not arr.dtype.isnative:
          arr = np.ascontiguousarray(arr)
        keep_arrays.append(arr)
        itemsize = elt.itemsize
        lo, hi = _byte_bounds(arr)
        ptr = arr.ctypes.data
        ia[i_pos] = lo
        ia[i_pos + 1] = hi - lo
        ia[i_pos + 2] = (ptr - lo) // itemsize if arr.size > 0 else 0
        i_pos += 3
        for ax in range(rank):
          ia[i_pos] = arr.shape[ax]
          i_pos += 1
        if stride_axes is not None:
          for ax in stride_axes:
            ia[i_pos] = arr.strides[ax] // itemsize
            i_pos += 1
      else:
        elt = entry[1]
        if elt.kind == "f":
          fa[f_pos] = float(lv)
          f_pos += 1
        elif elt.kind == "b":
          ia[i_pos] = 1 if bool(lv) else 0
          i_pos += 1
        else:
          ia[i_pos] = int(lv)
          i_pos += 1

    io = (ctypes.c_int64 * self.n_io)()
    fo = (ctypes.c_double * self.n_fo)()
    eo = (ctypes.c_int64 * 5)()

    if self.backend_kind in ("cuda", "metal") and self.spec is not None and self._gpu_invoke_py is not None:
      rc = int(
        self._gpu_invoke_py(
          ctypes.addressof(ia), ctypes.addressof(fa), ctypes.addressof(io), ctypes.addressof(fo), ctypes.addressof(eo)
        )
      )
    else:
      rc = int(self.entry(ia, fa, io, fo, eo))
    if rc != 0:
      live_errors = (
        self.errors if self.errors else (getattr(self.spec.module, "errors", ()) if self.spec is not None else ())
      )
      raise decode_runtime_error(f"core_op_{self.cache_key.op_id}", live_errors, eo)

    res_iter = iter(self.results_plan)

    def _decode(spec_node):
      tag = spec_node[0]
      if tag == "s":
        _, t, pos = next(res_iter)
        if t.weak:
          if t.kind == "b":
            return bool(io[pos])
          if t.kind == "f":
            return float(fo[pos])
          return int(io[pos])
        return _scalar(t, fo[pos] if t.kind == "f" else io[pos])
      if tag == "a":
        _, elt, rank, o_pos = next(res_iter)
        force_ro = bool(len(spec_node) > 3 and spec_node[3])
        isz = elt.itemsize
        shape = tuple(int(io[o_pos + 4 + j]) for j in range(rank))
        strides = tuple(int(io[o_pos + 4 + rank + j]) * isz for j in range(rank))
        return _decode_array_leaf(
          elt.dtype,
          elt.dtype.str,
          isz,
          shape,
          strides,
          io[o_pos],
          io[o_pos + 1],
          io[o_pos + 2],
          io[o_pos + 3],
          keep_arrays,
          None,
          None,
          self.decref,
          force_ro,
        )
      if tag == "t":
        return tuple(_decode(item) for item in spec_node[1:])
      if tag == "n":
        return None
      if tag == "static":
        return spec_node[1]
      raise RuntimeError(f"unsupported core_op result_spec tag {tag!r}")

    return _decode(self.result_spec)


class CoreOpCache:
  """Two-level (in-memory + ``PARAKEET_CACHE_DIR/core/core_ops/``) Tier-1 cache."""

  def __init__(self) -> None:
    self._lock = threading.RLock()
    self._mem: dict[tuple[str, CoreOpKey], CompiledCoreOp] = {}

  @staticmethod
  def cache_dir() -> Path:
    d = toolchain.core_cache_dir() / "core_ops"
    d.mkdir(parents=True, exist_ok=True)
    return d

  def clear_memory(self) -> None:
    with self._lock:
      self._mem.clear()

  def _rebind_compiled_errors(
    self, compiled: CompiledCoreOp, active_anchors: Sequence[_SourceAnchor]
  ) -> CompiledCoreOp | None:
    active_t = tuple(active_anchors)
    if compiled.source_anchors == active_t:
      return compiled
    rebound = _deserialize_errors(compiled._serialized_errors, active_t)
    if rebound is None:
      return None
    return CompiledCoreOp(
      cache_key=compiled.cache_key,
      lib_path=compiled.lib_path,
      lib=compiled.lib,
      n_ia=compiled.n_ia,
      n_fa=compiled.n_fa,
      n_io=compiled.n_io,
      n_fo=compiled.n_fo,
      params_plan=compiled.params_plan,
      results_plan=compiled.results_plan,
      result_spec=compiled.result_spec,
      backend_kind=compiled.backend_kind,
      errors=rebound,
      implicit_specs=compiled.implicit_specs,
      spec=compiled.spec,
      backend=compiled.backend,
      source_anchors=active_t,
      serialized_errors=compiled._serialized_errors,
    )

  def _try_load_disk(
    self,
    core_dir: Path,
    key: CoreOpKey,
    tc: toolchain.Toolchain,
    op: CoreOp,
    active_anchors: Sequence[_SourceAnchor] = (),
  ) -> CompiledCoreOp | None:
    meta_path = core_dir / f"{key.filename_stem}.meta.json"
    lib_path = core_dir / f"{key.filename_stem}{tc.ext}"
    if not (meta_path.is_file() and lib_path.is_file() and lib_path.stat().st_size > 0):
      return None
    try:
      meta = json.loads(meta_path.read_text(encoding="utf-8"))
      if (
        meta.get("abi_ver") != key.abi_ver
        or meta.get("digest") != key.digest
        or meta.get("toolchain_fingerprint") != key.toolchain_fingerprint
        or meta.get("content_sha") != key.content_sha
        or "errors" not in meta
        or "implicit_specs" not in meta
      ):
        return None
      # GPU core ops with device kernels require live KernelPlan objects from CModule.
      if meta.get("has_gpu_kernels", False):
        return None
      errors = _deserialize_errors(meta["errors"], active_anchors)
      if errors is None:
        return None
      implicit_specs = _deserialize_implicit_specs(meta["implicit_specs"])
      lib = toolchain.load(lib_path)
      compiled = CompiledCoreOp(
        cache_key=key,
        lib_path=lib_path,
        lib=lib,
        n_ia=int(meta["n_ia"]),
        n_fa=int(meta["n_fa"]),
        n_io=int(meta["n_io"]),
        n_fo=int(meta["n_fo"]),
        params_plan=_deserialize_params_plan(meta["params_plan"]),
        results_plan=_deserialize_results_plan(meta["results_plan"]),
        result_spec=_deserialize_result_spec(meta["result_spec"]),
        backend_kind=str(meta["backend_kind"]),
        errors=errors,
        implicit_specs=implicit_specs,
        source_anchors=active_anchors,
        serialized_errors=meta["errors"],
      )
      if not compiled.validate_implicits(op):
        return None
      return compiled
    except Exception:  # noqa: BLE001 - corrupt or incompatible cache entry triggers clean rebuild
      return None

  def _write_meta(self, meta_path: Path, compiled: CompiledCoreOp, *, has_gpu_kernels: bool) -> None:
    payload = {
      "abi_ver": compiled.cache_key.abi_ver,
      "op_id": compiled.cache_key.op_id,
      "digest": compiled.cache_key.digest,
      "toolchain_fingerprint": compiled.cache_key.toolchain_fingerprint,
      "content_sha": compiled.cache_key.content_sha,
      "target_profile_key": compiled.cache_key.target_profile_key,
      "backend_kind": compiled.backend_kind,
      "lib_filename": compiled.lib_path.name,
      "n_ia": compiled.n_ia,
      "n_fa": compiled.n_fa,
      "n_io": compiled.n_io,
      "n_fo": compiled.n_fo,
      "params_plan": _serialize_params_plan(compiled.params_plan),
      "results_plan": _serialize_results_plan(compiled.results_plan),
      "result_spec": _serialize_result_spec(compiled.result_spec),
      "errors": compiled._serialized_errors,
      "implicit_specs": _serialize_implicit_specs(compiled.implicit_specs),
      "has_gpu_kernels": bool(has_gpu_kernels),
    }
    tmp = meta_path.with_name(f".{meta_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
      tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
      os.replace(tmp, meta_path)
    except OSError:
      try:
        tmp.unlink(missing_ok=True)
      except OSError:
        pass

  def get_or_compile(
    self,
    op: CoreOp,
    *,
    param_names: tuple[str, ...],
    dtypes_key: tuple[tuple, ...],
    compile_arg_keys: tuple[tuple, ...],
    static_content_extra: str,
    backend_kind: str,
    target_profile: TargetProfile,
    backend=None,
    count_event: bool = True,
    persist_disk: bool = True,
  ) -> CompiledCoreOp | None:
    """Resolve ``op`` from memory or ``core/core_ops/`` disk cache, compiling once on miss.

    Returns ``None`` when ``op`` closes over non-global / static / compound
    implicits that should instead be handled by the ordinary elaborator or JIT path.
    """
    from ..api import MAX_RESTARTS, Specialization, get_backend
    from ..backends.c import CModule
    from ..frontend.arrays import Restart
    from ..frontend.elab import Elaborator, ElabState, Options
    from ..transforms import pipeline

    if op.fn.__closure__:
      return None

    if backend is None:
      backend_name = "multicore" if backend_kind == "cpu" else backend_kind
      backend = get_backend(backend_name)
    dev = backend.device()
    target_key, target_tag = _target_profile_key(target_profile, dev)
    tc = toolchain.get_toolchain()
    tc_fp = toolchain.toolchain_fingerprint(tc)

    dep = _fingerprint_callable_deps(op.fn)
    allow_disk = bool(persist_disk and dep.trackable)
    content_sha = hashlib.sha256(
      "\0".join([CORE_OP_ABI_VER, op.op_id, dep.sha, static_content_extra, _PRELUDE_SHA]).encode("utf-8")
    ).hexdigest()[:24]

    key = CoreOpKey(
      abi_ver=CORE_OP_ABI_VER,
      op_id=op.op_id,
      dtypes=dtypes_key,
      target_profile_key=target_key,
      toolchain_fingerprint=tc_fp,
      content_sha=content_sha,
      target_tag=target_tag,
    )
    core_dir = self.cache_dir()
    mem_key = (str(core_dir), key)

    with self._lock:
      if allow_disk:
        hit = self._mem.get(mem_key)
        if hit is not None and hit.lib_path.is_file() and hit.validate_implicits(op):
          rebound_hit = self._rebind_compiled_errors(hit, dep.source_anchors)
          if rebound_hit is not None:
            if count_event:
              record_core_op_event("hit")
            return rebound_hit

        disk_hit = self._try_load_disk(core_dir, key, tc, op, dep.source_anchors)
        if disk_hit is not None:
          self._mem[mem_key] = disk_hit
          if count_event:
            record_core_op_event("hit")
          return disk_hit

      # Standalone, shape-polymorphic, strided-descriptor compilation (zero caller/shape leakage).
      # Preserve the enclosing Elaborator's Var._counter so compiling a cold @core_op mid-elaboration
      # never collides with or perturbs the caller's variable UIDs.
      saved_var_counter = ir.Var._counter
      try:
        use_parallel = True if backend_kind == "cpu" else backend.parallel
        options = Options(
          bounds_check=True,
          fusion=True,
          tiling=True,
          verify=bool(config.verify),
          parallel=use_parallel,
          blas=(backend_kind == "cpu" and bool(config.blas) and blas.available()),
          target=target_profile,
          tile_bytes=config.tile_bytes,
          shape_specialization=False,
          disjoint_inputs=False,
        )
        state = ElabState()
        keys_pair = (compile_arg_keys, ())
        while True:
          try:
            elaborated = Elaborator(op.fn, (param_names, *keys_pair), state, options, leaf_shapes={}).run()
            break
          except Restart:
            state.restarts += 1
            if state.restarts > MAX_RESTARTS:
              raise RuntimeError(f"@core_op '{op.op_id}' elaboration did not converge") from None

        explicit_leaf_count = sum(_count_runtime_leaves(k) for k in compile_arg_keys)
        implicit_specs, can_outline, can_persist_implicits = _extract_implicit_specs(
          op, elaborated.implicits, dep.globals_map, dep.visited_fn_ids
        )
        runtime_implicit_count = sum(1 for s in implicit_specs if s.has_runtime_leaf)
        if not can_outline or (explicit_leaf_count + runtime_implicit_count != len(elaborated.function.params)):
          return None

        if count_event:
          record_core_op_event("miss")
          record_core_op_event("compile")

        pipeline.run(elaborated.function, options)

        should_persist = bool(allow_disk and can_persist_implicits)
        planner = None if dev is None else dev.planner(target_profile)
        if should_persist:
          lib_path: Path | None = core_dir / f"{key.filename_stem}{tc.ext}"
          module = CModule(elaborated.function, planner, namespace="core", output_path=lib_path)
        else:
          module = CModule(elaborated.function, planner, namespace="user", output_path=None)
        if planner is not None:
          planner.report_fallbacks(elaborated.function.name)
      finally:
        ir.Var._counter = saved_var_counter

      spec = Specialization(f"core_op_{op.op_id}", keys_pair, elaborated, module, backend, None)
      compiled = CompiledCoreOp(
        cache_key=key,
        lib_path=module.path,
        lib=module.lib,
        n_ia=module.n_ia,
        n_fa=module.n_fa,
        n_io=module.n_io,
        n_fo=module.n_fo,
        params_plan=[(e[0], e[1], e[2], e[3]) if e[0] == "a" else (e[0], e[1]) for e in module.params_plan],
        results_plan=list(module.results_plan),
        result_spec=elaborated.result_spec,
        backend_kind=backend_kind,
        errors=tuple(module.errors),
        implicit_specs=implicit_specs,
        spec=spec,
        backend=backend,
        source_anchors=dep.source_anchors,
      )
      if should_persist:
        has_gpu_kernels = bool(dev is not None and any(k.device is not None for k in module.kernels))
        try:
          self._write_meta(core_dir / f"{key.filename_stem}.meta.json", compiled, has_gpu_kernels=has_gpu_kernels)
        except TypeError:
          pass
        self._mem[mem_key] = compiled
      return compiled


class CoreOpRegistry:
  """Global registry of all declared ``@core_op`` definitions."""

  def __init__(self) -> None:
    self._lock = threading.RLock()
    self._ops: dict[str, CoreOp] = {}

  def register(self, op: CoreOp) -> CoreOp:
    with self._lock:
      self._ops[op.op_id] = op
    return op

  def unregister(self, op_id: str) -> CoreOp | None:
    with self._lock:
      return self._ops.pop(op_id, None)

  def get(self, op_id: str) -> CoreOp | None:
    with self._lock:
      return self._ops.get(op_id)

  def list_ops(self) -> list[str]:
    with self._lock:
      return sorted(self._ops.keys())

  def all_ops(self) -> list[CoreOp]:
    with self._lock:
      return [self._ops[k] for k in sorted(self._ops.keys())]


_REGISTRY = CoreOpRegistry()
_CACHE = CoreOpCache()


def get_core_op_registry() -> CoreOpRegistry:
  return _REGISTRY


def get_core_op_cache() -> CoreOpCache:
  return _CACHE


def clear_core_op_memory_cache() -> None:
  """Clear in-memory compiled ``@core_op`` handles (invoked by ``clear_cache(include_core=True)``)."""
  _CACHE.clear_memory()


def _block_fusible_def_bufs(block: list[ir.Stmt]) -> set[int]:
  """Return buffer UIDs defined/written by fusible data-parallel operators in ``block``."""
  bufs: set[int] = set()
  for st in block:
    if isinstance(st, (ir.IndexMap, ir.IndexTile, ir.IndexReduce, ir.IndexScan, ir.IndexWavefront)):
      for sub in ir.walk_stmts([st]):
        if isinstance(sub, ir.Store):
          bufs.add(sub.buf.uid)
    elif isinstance(st, ir.IndexFilter):
      bufs.add(st.out.uid)
    elif isinstance(st, ir.IndexExpand):
      bufs.add(st.offsets.uid)
      for b, _ in st.values:
        bufs.add(b.uid)
    elif isinstance(st, ir.IndexScatter):
      for u in st.updates:
        bufs.add(u.buf.uid)
  return bufs


def _ast_has_fusible_consumer(el, call_node: ast.AST | None) -> bool:
  """Return True if ``call_node`` feeds a fusible expression or array consumer in the caller AST."""
  if call_node is None:
    return False
  stack = getattr(el, "node_stack", ())
  enclosing_stmt: ast.stmt | None = None
  for n in reversed(stack):
    if isinstance(n, ast.stmt):
      enclosing_stmt = n
      break
  if enclosing_stmt is None:
    return False

  # Case 1: call_node is nested inside a larger expression (e.g. np.exp(core_op(...)) + 1.0).
  if isinstance(enclosing_stmt, ast.Return):
    if enclosing_stmt.value is not call_node:
      return True
    return False
  if isinstance(enclosing_stmt, ast.Expr):
    return enclosing_stmt.value is not call_node

  assigned_name: str | None = None
  if isinstance(enclosing_stmt, ast.Assign):
    if enclosing_stmt.value is not call_node:
      return True
    if len(enclosing_stmt.targets) == 1 and isinstance(enclosing_stmt.targets[0], ast.Name):
      assigned_name = enclosing_stmt.targets[0].id
    else:
      return False
  elif isinstance(enclosing_stmt, ast.AnnAssign):
    if enclosing_stmt.value is not call_node:
      return True
    if isinstance(enclosing_stmt.target, ast.Name):
      assigned_name = enclosing_stmt.target.id
    else:
      return False
  else:
    # Inside AugAssign / If test / For iter / etc. -> consumed directly.
    return True

  if assigned_name is None:
    return False

  # Case 2: bound to a local name `v = core_op(...)` — inspect subsequent statements in the same suite.
  frame = getattr(el, "frame", None)
  fn_node = getattr(frame, "node", None) if frame is not None else None
  if fn_node is None:
    return False

  def _find_suite(stmts: list[ast.stmt]) -> list[ast.stmt] | None:
    for idx, st in enumerate(stmts):
      if st is enclosing_stmt:
        return stmts[idx + 1 :]
      for field_name in ("body", "orelse", "finalbody"):
        sub = getattr(st, field_name, None)
        if isinstance(sub, list):
          found = _find_suite(sub)
          if found is not None:
            return found
    return None

  body = getattr(fn_node, "body", None)
  if not isinstance(body, list):
    return False
  following = _find_suite(body)
  if not following:
    return False

  def _uses_name_in_consumer(stmt: ast.stmt, name: str) -> bool:
    if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Name) and stmt.value.id == name:
      return False
    for sub in ast.walk(stmt):
      if isinstance(sub, (ast.BinOp, ast.UnaryOp, ast.Call, ast.Compare, ast.Subscript)):
        for leaf in ast.walk(sub):
          if isinstance(leaf, ast.Name) and leaf.id == name:
            return True
    return False

  for st in following:
    if _uses_name_in_consumer(st, assigned_name):
      return True
  return False


class CoreOp:
  """A high-level Parakeet core operator with explicit fuse-vs-outline lowering policy."""

  __parakeet_core_op__ = True

  def __init__(
    self,
    fn: Callable,
    *,
    policy: str = "outlined",
    op_id: str | None = None,
    max_inline_ops: int = 4,
    prewarm_specs: Sequence[Any] | Callable | None = None,
  ) -> None:
    if policy not in _VALID_POLICIES:
      raise ValueError(f"@core_op policy must be one of {sorted(_VALID_POLICIES)}, got {policy!r}")
    if not isinstance(fn, pytypes.FunctionType):
      raise TypeError(f"@core_op expects a Python function, got {type(fn).__name__}")
    self.fn = fn
    self.policy = policy
    self.op_id = op_id or fn.__name__
    self.max_inline_ops = int(max_inline_ops)
    self.__name__ = fn.__name__
    self.__qualname__ = fn.__qualname__
    self.__doc__ = fn.__doc__
    self.__module__ = fn.__module__
    self._sig = inspect.signature(fn)
    self._prewarm_specs, self._prewarm_specs_fn = _normalize_prewarm_specs(self._sig, policy, prewarm_specs)
    self.prewarm_specs = prewarm_specs
    self._coarse_op_cache: dict[tuple, int] = {}
    self._last_policy_decision: str | None = None

  @property
  def source_sha(self) -> str:
    """Live transitive dependency content SHA for ``self.fn``."""
    return _callable_source_sha(self.fn)

  def _bind_arguments(self, args: list | tuple, kwargs: dict) -> tuple[tuple[str, ...], list[Any]]:
    bound = self._sig.bind(*args, **kwargs)
    bound.apply_defaults()
    names = tuple(bound.arguments.keys())
    values = [bound.arguments[n] for n in names]
    return names, values

  def _call_via_jit(self, *args, _backend: str | None = None, **kwargs):
    from ..api import jit

    wrapper = getattr(self, "_py_jit_wrapper", None)
    if wrapper is None:
      wrapper = self._py_jit_wrapper = jit(self.fn)
    return wrapper(*args, _backend=_backend, **kwargs)

  def iter_prewarm_recipes(self, *, target: str, dtypes: Sequence[ScalarType]) -> list[_PrewarmRecipe]:
    """Expand declared ``prewarm_specs`` into concrete compile recipes for ``target``."""
    from ..frontend import signature as sig

    canon_tgt = _normalize_prewarm_target(target)
    if self.policy == "inline":
      return []

    if self._prewarm_specs_fn is not None:
      raw_entries = self._prewarm_specs_fn(tuple(dtypes), canon_tgt)
      if raw_entries is None:
        return []
      if isinstance(raw_entries, (str, bytes)) or not isinstance(raw_entries, Sequence):
        raise TypeError("callable prewarm_specs must return a sequence of spec entries")
      specs = tuple(_normalize_prewarm_spec_entry(self._sig, item) for item in raw_entries)
    else:
      specs = self._prewarm_specs

    if not specs:
      return []

    raw_recipes: list[tuple[tuple[str, ...], tuple[tuple, ...], tuple[tuple, ...], str, str, bool]] = []
    seen_keys: set[tuple[tuple[str, ...], tuple[tuple, ...], str]] = set()

    for spec in specs:
      if spec.targets is not None and canon_tgt not in spec.targets:
        continue
      has_wildcard = any(
        isinstance(v, (_ArrayArgSpec, _ScalarArgSpec)) and v.dtype is None
        for v in (*spec.args, *(kv[1] for kv in spec.kwargs))
      )
      expand_dtypes: list[ScalarType | None] = list(dtypes) if has_wildcard else [None]
      for sub_dt in expand_dtypes:

        def _subst(val: Any, _dt: ScalarType | None = sub_dt) -> Any:
          if isinstance(val, _ArrayArgSpec):
            return _ArrayArgSpec(_dt if val.dtype is None else val.dtype, val.rank)
          if isinstance(val, _ScalarArgSpec):
            return _ScalarArgSpec(_dt if val.dtype is None else val.dtype)
          return val

        args_inst = tuple(_subst(a) for a in spec.args)
        kwargs_inst = {k: _subst(v) for k, v in spec.kwargs}
        param_names, bound_values = self._bind_arguments(args_inst, kwargs_inst)

        dtypes_list: list[tuple] = []
        compile_keys: list[tuple] = []
        static_parts: list[str] = []
        args_trackable = True
        first_dt_name: str | None = sub_dt.name if sub_dt is not None else None

        for v in bound_values:
          if isinstance(v, _ArrayArgSpec):
            assert v.dtype is not None
            elt = v.dtype.strong
            if first_dt_name is None:
              first_dt_name = elt.name
            dtypes_list.append(("a", elt.name, v.rank))
            compile_keys.append(("a", elt, v.rank, ("S",), (False,) * v.rank))
          elif isinstance(v, _ScalarArgSpec):
            assert v.dtype is not None
            elt = v.dtype.strong
            if first_dt_name is None:
              first_dt_name = elt.name
            dtypes_list.append(("s", elt.name))
            compile_keys.append(("s", elt))
          elif v is None:
            dtypes_list.append(("none",))
            compile_keys.append(("n",))
            static_parts.append("none")
          elif isinstance(v, str):
            dtypes_list.append(("str", v))
            compile_keys.append(("str", v))
            static_parts.append(f"str:{v}")
          elif callable(v) and not (isinstance(v, pytypes.FunctionType) and v.__closure__):
            dep = _fingerprint_callable_deps(v)
            sha = dep.sha[:20]
            args_trackable = args_trackable and dep.trackable
            dtypes_list.append(("fn", sha))
            compile_keys.append(sig.classify(v, []))
            static_parts.append(f"fn:{sha}")
          else:
            raise TypeError(f"unsupported bound argument {v!r} in prewarm_specs for @core_op '{self.op_id}'")

        dtypes_key = tuple(dtypes_list)
        static_extra = "|".join(static_parts)
        dedup_key = (param_names, dtypes_key, static_extra)
        if dedup_key in seen_keys:
          continue
        seen_keys.add(dedup_key)
        primary_label = first_dt_name or _short_dtype_tag(dtypes_key)
        raw_recipes.append((param_names, dtypes_key, tuple(compile_keys), static_extra, primary_label, args_trackable))

    label_counts: dict[str, int] = {}
    for _, _, _, _, primary_label, _ in raw_recipes:
      label_counts[primary_label] = label_counts.get(primary_label, 0) + 1

    out: list[_PrewarmRecipe] = []
    for param_names, dtypes_key, compile_keys_t, static_extra, primary_label, args_trackable in raw_recipes:
      label = primary_label if label_counts[primary_label] == 1 else _short_dtype_tag(dtypes_key)
      out.append(
        _PrewarmRecipe(
          param_names=param_names,
          dtypes_key=dtypes_key,
          compile_arg_keys=compile_keys_t,
          static_content_extra=static_extra,
          label=label,
          persist_disk=args_trackable,
        )
      )
    return out

  def _classify_staged_args(
    self, el, values: list[Any]
  ) -> tuple[tuple[tuple, ...], tuple[tuple, ...], list[Any], str, bool] | None:
    """Normalize staged caller args into standalone strided compile keys.

    Returns ``(dtypes_key, compile_arg_keys, runtime_args, static_extra, args_trackable)``
    or ``None`` when arguments contain caller-coupled closures/containers that must
    be elaborated inline.
    """
    from ..frontend import signature as sig

    dtypes_list: list[tuple] = []
    compile_keys: list[tuple] = []
    runtime_args: list[Any] = []
    static_parts: list[str] = []
    args_trackable = True

    for v in values:
      if isinstance(v, ArrayVal):
        elt = v.elt.strong
        rank = v.rank
        dtypes_list.append(("a", elt.name, rank))
        compile_keys.append(("a", elt, rank, ("S",), (False,) * rank))
        runtime_args.append(("a", v))
      elif isinstance(v, Expr):
        elt = v.type.strong
        dtypes_list.append(("s", elt.name))
        compile_keys.append(("s", elt))
        runtime_args.append(("s", v))
      elif v is None:
        dtypes_list.append(("none",))
        compile_keys.append(("n",))
        static_parts.append("none")
      elif isinstance(v, str):
        dtypes_list.append(("str", v))
        compile_keys.append(("str", v))
        static_parts.append(f"str:{v}")
      elif isinstance(v, PyFunc):
        if v.cells:
          # Captures runtime closure variables from caller -> must inline.
          return None
        dep = _fingerprint_callable_deps(v.fn)
        sha = dep.sha[:20]
        args_trackable = args_trackable and dep.trackable
        dtypes_list.append(("fn", sha))
        compile_keys.append(sig.classify(v.fn, []))
        static_parts.append(f"fn:{sha}")
      elif callable(v):
        if isinstance(v, pytypes.FunctionType) and v.__closure__:
          return None
        dep = _fingerprint_callable_deps(v)
        sha = dep.sha[:20]
        args_trackable = args_trackable and dep.trackable
        dtypes_list.append(("fn", sha))
        compile_keys.append(sig.classify(v, []))
        static_parts.append(f"fn:{sha}")
      else:
        return None
    return tuple(dtypes_list), tuple(compile_keys), runtime_args, "|".join(static_parts), args_trackable

  def _estimate_coarse_ops(
    self,
    param_names: tuple[str, ...],
    dtypes_key: tuple[tuple, ...],
    compile_arg_keys: tuple[tuple, ...],
    target_profile: TargetProfile,
  ) -> int:
    cached = self._coarse_op_cache.get(dtypes_key)
    if cached is not None:
      return cached
    from ..api import MAX_RESTARTS
    from ..frontend.arrays import Restart
    from ..frontend.elab import Elaborator, ElabState, Options

    options = Options(
      bounds_check=True,
      fusion=True,
      tiling=True,
      verify=False,
      parallel=True,
      blas=False,
      target=target_profile,
      tile_bytes=config.tile_bytes,
      shape_specialization=False,
      disjoint_inputs=False,
    )
    state = ElabState()
    saved_var_counter = ir.Var._counter
    try:
      while True:
        try:
          elab = Elaborator(self.fn, (param_names, compile_arg_keys, ()), state, options, leaf_shapes={}).run()
          break
        except Restart:
          state.restarts += 1
          if state.restarts > MAX_RESTARTS:
            return self.max_inline_ops + 1
    finally:
      ir.Var._counter = saved_var_counter
    count = sum(1 for st in ir.walk_stmts(elab.function.body) if isinstance(st, _COARSE_OP_TYPES))
    self._coarse_op_cache[dtypes_key] = count
    return count

  def _should_inline_adaptive(
    self,
    el,
    param_names: tuple[str, ...],
    values: list[Any],
    dtypes_key: tuple[tuple, ...],
    compile_arg_keys: tuple[tuple, ...],
    node: ast.AST | None,
  ) -> bool:
    if self.max_inline_ops <= 0:
      return False

    # Check whether caller has a fusible producer or consumer on the same domain.
    fusible_bufs = _block_fusible_def_bufs(el.block)
    has_producer = any(isinstance(v, ArrayVal) and (v.buf is None or v.buf.uid in fusible_bufs) for v in values)
    has_consumer = _ast_has_fusible_consumer(el, node)
    if not (has_producer or has_consumer):
      return False

    body_ops = self._estimate_coarse_ops(param_names, dtypes_key, compile_arg_keys, el.options.target)
    return body_ops <= self.max_inline_ops

  def _inline_in_elaborator(self, el, args: list, kwargs: dict, node: ast.AST | None):
    self._last_policy_decision = "inline"
    record_core_op_event("inline")
    cells = el._lift_cells(self.fn) if self.fn.__closure__ else {}
    return el.call_user(PyFunc(self.fn, cells), list(args), dict(kwargs), node)

  def _emit_outlined_call(
    self,
    el,
    compiled: CompiledCoreOp,
    runtime_args: list[tuple[str, Any]],
    call_site_tag: int,
    orig_args: list,
    orig_kwargs: dict,
    node: ast.AST | None,
  ):
    """Emit O(1) descriptor-packing + ``parakeet_core_op_invoke`` + output-unpacking IR."""
    from ..frontend import signature as sig

    # Pre-validate all persisted global implicits before mutating caller IR.
    resolved_implicits: list[tuple[CoreOpImplicitSpec, dict[str, Any], Any]] = []
    for imp_spec in compiled.implicit_specs:
      g = _resolve_implicit_globals(self, imp_spec)
      if g is None or imp_spec.name not in g:
        return self._inline_in_elaborator(el, orig_args, orig_kwargs, node)
      obj = g[imp_spec.name]
      if imp_spec.has_runtime_leaf:
        try:
          live_key = sig.classify(obj, [])
        except Exception:  # noqa: BLE001
          return self._inline_in_elaborator(el, orig_args, orig_kwargs, node)
        if live_key != imp_spec.type_key:
          return self._inline_in_elaborator(el, orig_args, orig_kwargs, node)
      resolved_implicits.append((imp_spec, g, obj))

    runtime_implicit_total = sum(1 for imp_spec, _, _ in resolved_implicits if imp_spec.has_runtime_leaf)
    if len(runtime_args) + runtime_implicit_total != len(compiled.params_plan):
      return self._inline_in_elaborator(el, orig_args, orig_kwargs, node)

    self._last_policy_decision = "outlined"
    record_core_op_event("outline")

    # 1. Materialize any delayed input arrays and resolve runtime implicit globals & dispatch pointer.
    concrete_args: list[tuple[str, Any]] = []
    for kind, val in runtime_args:
      if kind == "a":
        arr = el.as_concrete(val)
        el.consume(arr)
        concrete_args.append(("a", arr))
      else:
        concrete_args.append(("s", val))

    for imp_spec, g, obj in resolved_implicits:
      imp_val = el.implicit_value(("global", id(g), imp_spec.name), lambda g=g, name=imp_spec.name: g[name], obj)
      if imp_spec.has_runtime_leaf:
        if isinstance(imp_val, ArrayVal):
          arr = el.as_concrete(imp_val)
          el.consume(arr)
          concrete_args.append(("a", arr))
        else:
          concrete_args.append(("s", imp_val))

    fn_addr_var = el.implicit_value(
      ("core_op_fn", compiled.cache_key.digest),
      compiled.get_dispatch_addr_i64,
      compiled.get_dispatch_addr_i64(),
    )

    # 2. Allocate compact descriptor buffers for the 5-pointer parakeet_entry ABI.
    ia_buf = Var(f"core_ia_{call_site_tag}", BufType(Int64))
    el.emit(Alloc(ia_buf, Const(compiled.n_ia, I), True))
    el.scope.owned.append(ia_buf)

    if compiled.n_fa > 0:
      fa_buf: Var | Null = Var(f"core_fa_{call_site_tag}", BufType(Float64))
      el.emit(Alloc(fa_buf, Const(compiled.n_fa, I), True))
      el.scope.owned.append(fa_buf)
    else:
      fa_buf = Null(BufType(Float64))

    io_buf = Var(f"core_io_{call_site_tag}", BufType(Int64))
    el.emit(Alloc(io_buf, Const(compiled.n_io, I), True))
    el.scope.owned.append(io_buf)

    if compiled.n_fo > 0:
      fo_buf: Var | Null = Var(f"core_fo_{call_site_tag}", BufType(Float64))
      el.emit(Alloc(fo_buf, Const(compiled.n_fo, I), True))
      el.scope.owned.append(fo_buf)
    else:
      fo_buf = Null(BufType(Float64))

    eo_buf = Var(f"core_eo_{call_site_tag}", BufType(Int64))
    el.emit(Alloc(eo_buf, Const(5, I), True))
    el.scope.owned.append(eo_buf)

    # 3. Pack input descriptors into ia_buf / fa_buf (header slots 0..11 filled in C from rt).
    i_pos = runtime_c.HEADER_SLOTS
    f_pos = 0
    for entry, (kind, val) in zip(compiled.params_plan, concrete_args, strict=True):
      if kind == "a":
        arr = val
        _, _elt, rank, stride_axes = entry
        pack_rc = Var("core_pack_ok", I)
        el.emit(
          Assign(
            pack_rc,
            RtCall("core_op_pack_buf", (ia_buf, Const(i_pos, I), arr.buf), I, pure=False),
          )
        )
        el.emit(Store(ia_buf, Const(i_pos + 2, I), cast(arr.offset, Int64)))
        i_pos += 3
        for ax in range(rank):
          el.emit(Store(ia_buf, Const(i_pos, I), cast(arr.shape[ax], Int64)))
          i_pos += 1
        if stride_axes is not None:
          for ax in stride_axes:
            el.emit(Store(ia_buf, Const(i_pos, I), cast(arr.strides[ax], Int64)))
            i_pos += 1
      else:
        elt: ScalarType = entry[1]
        sc = cast(val, elt)
        if elt.kind == "f":
          assert isinstance(fa_buf, Var)
          el.emit(Store(fa_buf, Const(f_pos, I), cast(sc, Float64)))
          f_pos += 1
        elif elt.kind == "b":
          el.emit(Store(ia_buf, Const(i_pos, I), ops.select(sc, ONE, ZERO)))
          i_pos += 1
        else:
          el.emit(Store(ia_buf, Const(i_pos, I), cast(sc, Int64)))
          i_pos += 1

    # 4. Invoke the precompiled Tier-1 core op binary directly via parakeet_core_op_invoke,
    #    forwarding child error descriptors (ID + 4 dynamic args) across the call boundary.
    rc = Var("core_rc", I)
    el.emit(
      Assign(
        rc,
        RtCall(
          "core_op_invoke",
          (cast(fn_addr_var, Int64), ia_buf, fa_buf, io_buf, fo_buf, eo_buf),
          I,
          pure=False,
        ),
      )
    )
    caller_loc = el.loc()
    relocated_errors = tuple(_relocate_error_info(err, caller_loc) for err in compiled.errors)
    fallback_err = ir.ErrorInfo(
      "RuntimeError",
      f"core_op '{self.op_id}' failed at runtime (code={{0}})",
      caller_loc,
      children=relocated_errors,
    )
    el.emit(
      ir.Check(
        cmp("eq", rc, ZERO),
        fallback_err,
        (
          Load(eo_buf, Const(0, I)),
          Load(eo_buf, Const(1, I)),
          Load(eo_buf, Const(2, I)),
          Load(eo_buf, Const(3, I)),
          Load(eo_buf, Const(4, I)),
        ),
      )
    )

    # 5. Unpack output descriptors back into caller ArrayVal / scalar Expr values.
    res_iter = iter(compiled.results_plan)

    def _unpack(spec_node):
      tag = spec_node[0]
      if tag == "s":
        _, elt, pos = next(res_iter)
        if elt.kind == "f":
          assert isinstance(fo_buf, Var)
          raw = el.tmp(Load(fo_buf, Const(pos, I)), "core_res_f")
          return cast(raw, elt)
        raw = el.tmp(Load(io_buf, Const(pos, I)), "core_res_i")
        if elt.kind == "b":
          return el.tmp(cast(cmp("ne", raw, ZERO), elt), "core_res_b")
        return cast(raw, elt)
      if tag == "a":
        _, elt, rank, o_pos = next(res_iter)
        out_buf = Var(f"core_{_sanitize_token(self.op_id)}_out", BufType(elt))
        el.emit(
          Assign(
            out_buf,
            RtCall(
              "core_op_take_buf",
              (io_buf, Const(o_pos, I), Const(rank, I), Const(elt.itemsize, I)),
              BufType(elt),
              pure=False,
            ),
          )
        )
        el.scope.owned.append(out_buf)
        out_off = el.tmp(Load(io_buf, Const(o_pos + 3, I)), "core_out_off")
        el.nonneg.add(out_off.uid)
        out_shape = []
        for j in range(rank):
          dj = el.tmp(Load(io_buf, Const(o_pos + 4 + j, I)), f"core_out_n{j}")
          el.nonneg.add(dj.uid)
          out_shape.append(dj)
        out_strides = tuple(el.tmp(Load(io_buf, Const(o_pos + 4 + rank + j, I)), f"core_out_s{j}") for j in range(rank))
        root = Root(el.scope, f"core_{self.op_id}")
        arr = ArrayVal(
          elt,
          tuple(out_shape),
          buf=out_buf,
          offset=out_off,
          strides=out_strides,
          roots=frozenset({root}),
          contig=False,
        )
        arr.readonly = bool(len(spec_node) > 3 and spec_node[3])
        return arr
      if tag == "t":
        return tuple(_unpack(item) for item in spec_node[1:])
      if tag == "n":
        return None
      if tag == "static":
        return el.lift(spec_node[1])
      raise RuntimeError(f"unsupported core_op result_spec tag {tag!r}")

    return _unpack(compiled.result_spec)

  def _elaborate_call(self, el, args: list, kwargs: dict, node: ast.AST | None):
    """Hook invoked by ``Elaborator.call`` when a ``@par.jit`` caller calls this ``@core_op``."""
    if self.policy == "inline" or self.fn.__closure__:
      return self._inline_in_elaborator(el, args, kwargs, node)

    # Inside active AD tracing, inline so autodiff sees the exact primal graph.
    if getattr(el, "_ssa_ad_ctx", None) is not None:
      return self._inline_in_elaborator(el, args, kwargs, node)

    param_names, values = self._bind_arguments(args, kwargs)
    classified = self._classify_staged_args(el, values)
    if classified is None:
      return self._inline_in_elaborator(el, args, kwargs, node)
    dtypes_key, compile_arg_keys, runtime_args, static_extra, args_trackable = classified

    if self.policy == "adaptive" and self._should_inline_adaptive(
      el, param_names, values, dtypes_key, compile_arg_keys, node
    ):
      return self._inline_in_elaborator(el, args, kwargs, node)

    # Avoid double-counting cache stats if the enclosing Elaborator restarts on the same call site.
    seen_sites = getattr(el.state, "_core_op_seen_sites", None)
    if seen_sites is None:
      seen_sites = el.state._core_op_seen_sites = set()
    site_key = (id(node), self.op_id, dtypes_key)
    count_event = site_key not in seen_sites
    seen_sites.add(site_key)

    target_profile = el.options.target
    backend_kind = target_profile.kind
    compiled = _CACHE.get_or_compile(
      self,
      param_names=param_names,
      dtypes_key=dtypes_key,
      compile_arg_keys=compile_arg_keys,
      static_content_extra=static_extra,
      backend_kind=backend_kind,
      target_profile=target_profile,
      count_event=count_event,
      persist_disk=args_trackable,
    )
    if compiled is None:
      return self._inline_in_elaborator(el, args, kwargs, node)
    return self._emit_outlined_call(el, compiled, runtime_args, len(seen_sites), args, kwargs, node)

  def __call__(self, *args, _backend: str | None = None, **kwargs):
    """Invoke this ``@core_op`` directly from Python."""
    from ..api import get_backend
    from ..frontend import signature as sig

    bname = normalize_backend(_backend or config.backend)
    if bname == "python":
      return self.fn(*args, **kwargs)
    if self.policy == "inline" or self.fn.__closure__:
      return self._call_via_jit(*args, _backend=_backend, **kwargs)

    param_names, values = self._bind_arguments(args, kwargs)
    dtypes_list: list[tuple] = []
    compile_keys: list[tuple] = []
    runtime_leaves: list[Any] = []
    static_parts: list[str] = []
    can_outline = True
    args_trackable = True

    for v in values:
      if isinstance(v, (np.ndarray, DeviceArray)):
        elt = from_dtype(v.dtype)
        rank = v.ndim
        dtypes_list.append(("a", elt.name, rank))
        compile_keys.append(("a", elt, rank, ("S",), (False,) * rank))
        runtime_leaves.append(v)
      elif isinstance(v, (bool, np.bool_)):
        dtypes_list.append(("s", "bool"))
        compile_keys.append(("s", Bool))
        runtime_leaves.append(bool(v))
      elif isinstance(v, (int, np.integer)):
        elt = from_dtype(v.dtype) if isinstance(v, np.integer) else Int64
        dtypes_list.append(("s", elt.name))
        compile_keys.append(("s", elt))
        runtime_leaves.append(int(v))
      elif isinstance(v, (float, np.floating)):
        elt = from_dtype(v.dtype) if isinstance(v, np.floating) else Float64
        dtypes_list.append(("s", elt.name))
        compile_keys.append(("s", elt))
        runtime_leaves.append(float(v))
      elif v is None:
        dtypes_list.append(("none",))
        compile_keys.append(("n",))
        static_parts.append("none")
      elif isinstance(v, str):
        dtypes_list.append(("str", v))
        compile_keys.append(("str", v))
        static_parts.append(f"str:{v}")
      elif callable(v) and not (isinstance(v, pytypes.FunctionType) and v.__closure__):
        dep = _fingerprint_callable_deps(v)
        sha = dep.sha[:20]
        args_trackable = args_trackable and dep.trackable
        dtypes_list.append(("fn", sha))
        compile_keys.append(sig.classify(v, []))
        static_parts.append(f"fn:{sha}")
      else:
        can_outline = False
        break

    if not can_outline:
      return self._call_via_jit(*args, _backend=_backend, **kwargs)

    backend = get_backend(bname)
    dev = backend.device()
    backend_kind = backend.device_kind or "cpu"
    prof = TargetProfile.for_device(
      backend.device_kind,
      config.tile_bytes,
      device=dev,
      tensor_cores=config.tensor_cores or config.fast_math,
    )
    compiled = _CACHE.get_or_compile(
      self,
      param_names=param_names,
      dtypes_key=tuple(dtypes_list),
      compile_arg_keys=tuple(compile_keys),
      static_content_extra="|".join(static_parts),
      backend_kind=backend_kind,
      target_profile=prof,
      backend=backend,
      count_event=True,
      persist_disk=args_trackable,
    )
    if compiled is None:
      return self._call_via_jit(*args, _backend=_backend, **kwargs)
    implicit_leaves = compiled.resolve_runtime_implicits(self)
    if implicit_leaves is None or (len(runtime_leaves) + len(implicit_leaves) != len(compiled.params_plan)):
      return self._call_via_jit(*args, _backend=_backend, **kwargs)
    return compiled.run_direct(runtime_leaves + implicit_leaves, backend)


def core_op(
  fn: Callable | None = None,
  *,
  policy: str = "outlined",
  op_id: str | None = None,
  max_inline_ops: int = 4,
  prewarm_specs: Sequence[Any] | Callable | None = None,
) -> CoreOp | Callable[[Callable], CoreOp]:
  """Decorate a high-level Parakeet core operator with an explicit lowering policy.

  Parameters
  ----------
  policy : ``"outlined" | "inline" | "adaptive"``
      Controls whether calls inside ``@par.jit`` dispatch to a Tier-1 cached
      standalone strided binary under ``PARAKEET_CACHE_DIR/core/core_ops/``
      (``"outlined"``), inline directly into the caller's ``AlgebraicGraph``
      (``"inline"``), or outline by default and inline only when the caller has
      a fusible producer/consumer and body coarse-op count <= ``max_inline_ops``
      (``"adaptive"``).
  op_id : str, optional
      Stable registry and cache identifier (defaults to ``fn.__name__``).
  max_inline_ops : int, default 4
      Maximum number of coarse operators permitted when inlining under
      ``policy="adaptive"``.
  prewarm_specs : sequence or callable, optional
      Declarative signatures to compile during :func:`~parakeet.prewarm_core`.
      Entries may be ``(dtype, rank)`` single-array shorthands (such as
      ``(("float32", 1),)``), multi-argument tuples, sample arrays/scalars,
      :class:`PrewarmSpec` instances (with optional ``targets`` filtering and
      ``"*"`` wildcard dtypes), or a callable ``(dtypes, target) -> specs``.
  """

  def _wrap(target: Callable) -> CoreOp:
    op = CoreOp(
      target,
      policy=policy,
      op_id=op_id,
      max_inline_ops=max_inline_ops,
      prewarm_specs=prewarm_specs,
    )
    return _REGISTRY.register(op)

  if fn is not None:
    return _wrap(fn)
  return _wrap


__all__ = [
  "CORE_OP_ABI_VER",
  "CompiledCoreOp",
  "CoreOp",
  "CoreOpCache",
  "CoreOpImplicitSpec",
  "CoreOpKey",
  "CoreOpRegistry",
  "PrewarmSpec",
  "clear_core_op_memory_cache",
  "core_op",
  "get_core_op_cache",
  "get_core_op_registry",
  "get_core_op_stats",
  "record_core_op_event",
  "reset_core_op_stats",
]
