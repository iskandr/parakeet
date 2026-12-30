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
import ctypes
import hashlib
import inspect
import json
import os
import re
import threading
import types as pytypes
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..backends import blas, runtime_c, toolchain
from ..backends.device import DeviceArray
from ..compilation import (
  get_core_op_stats,
  record_core_op_event,
  reset_core_op_stats,
)
from ..config import config, normalize_backend
from ..errors import SourceLocation
from ..ndtypes import Bool, BufType, Float64, Int64, ScalarType, from_dtype
from ..syntax import ir, ops
from ..syntax.ir import Alloc, Assign, Const, Expr, Load, Null, RtCall, Store, Var
from ..syntax.ops import ONE, ZERO, I, cast, cmp
from ..syntax.values import ArrayVal, PyFunc, Root
from ..target import TargetProfile

CORE_OP_ABI_VER = "core_op_abi_v1"
_VALID_POLICIES = frozenset({"outlined", "inline", "adaptive"})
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


def _callable_source_sha(fn: Callable) -> str:
  """Compute a deterministic content SHA for a Python callable or Parakeet primitive."""
  h = hashlib.sha256()
  h.update(type(fn).__qualname__.encode("utf-8"))
  h.update(b"\0")
  name = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None) or repr(fn)
  h.update(str(name).encode("utf-8"))
  h.update(b"\0")
  raw = getattr(fn, "__parakeet_fn__", fn)
  if isinstance(raw, pytypes.FunctionType):
    try:
      src = inspect.getsource(raw)
      h.update(src.encode("utf-8"))
    except (OSError, TypeError):
      code = raw.__code__
      h.update(code.co_code)
      h.update(repr(code.co_consts).encode("utf-8"))
      h.update(repr(code.co_names).encode("utf-8"))
      h.update(repr(code.co_varnames).encode("utf-8"))
  else:
    h.update(repr(raw).encode("utf-8"))
  return h.hexdigest()[:20]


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
    errors: list[ir.ErrorInfo],
    backend_kind: str,
    spec=None,
    backend=None,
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
    self.errors = errors
    self.backend_kind = backend_kind
    self.spec = spec
    self.backend = backend
    self._trampoline = None

    if backend_kind in ("cuda", "metal") and spec is not None and backend is not None:
      self._trampoline = self._make_gpu_trampoline(backend, spec, self.entry)
      self.dispatch_addr = ctypes.cast(self._trampoline, ctypes.c_void_p).value or 0
    else:
      self.dispatch_addr = ctypes.cast(self.entry, ctypes.c_void_p).value or 0
    self._dispatch_addr_i64 = _signed_i64_addr(self.dispatch_addr)

  @staticmethod
  def _make_gpu_trampoline(backend, spec, entry_fn):
    def _trampoline(ia_ptr, fa_ptr, io_ptr, fo_ptr, eo_ptr) -> int:
      dev = backend.device()
      if dev is None:
        return int(entry_fn(ia_ptr, fa_ptr, io_ptr, fo_ptr, eo_ptr))
      # If outer native CUDA call is active on a real GPU, flush dirty host state first.
      if getattr(dev, "_native", None) is not None and getattr(dev._state, "native_token", None) is not None:
        dev.flush(mid_call=True)
      token = dev.begin_call(spec, [], pinned=None)
      try:
        cb_addr = getattr(dev, "_py_callback_addr", dev.callback_address)
        ia_arr = ctypes.cast(ia_ptr, ctypes.POINTER(ctypes.c_int64))
        ia_arr[3] = cb_addr
        ia_arr[10] = 0
        rc = int(entry_fn(ia_ptr, fa_ptr, io_ptr, fo_ptr, eo_ptr))
        # Bring all core_op host-backed outputs into sync without retiring outer DEV_ONLY slots.
        dev.flush(mid_call=True)
        return rc
      finally:
        pending = dev.end_call(token)
        if pending is not None:
          raise pending

    return _CORE_OP_ENTRY_CFUNC(_trampoline)

  def get_dispatch_addr_i64(self) -> np.int64:
    """Stable getter used by ``Elaborator.implicit_value`` to supply the live function pointer."""
    return self._dispatch_addr_i64

  def run_direct(self, runtime_leaves: list[Any], backend) -> Any:
    """Execute this compiled core op directly from Python against ``runtime_leaves``."""
    from ..api import _decode_array_leaf, _decode_runtime_error, _next_rng_key, _scalar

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

    if self.backend_kind in ("cuda", "metal") and self.spec is not None:
      rc = int(
        self._trampoline(
          ctypes.addressof(ia), ctypes.addressof(fa), ctypes.addressof(io), ctypes.addressof(fo), ctypes.addressof(eo)
        )
      )
    else:
      rc = int(self.entry(ia, fa, io, fo, eo))
    if rc != 0:
      raise _decode_runtime_error(f"core_op_{self.cache_key.op_id}", self.errors, eo)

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

  def _try_load_disk(self, core_dir: Path, key: CoreOpKey, tc: toolchain.Toolchain) -> CompiledCoreOp | None:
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
      ):
        return None
      # GPU core ops with device kernels require live KernelPlan objects from CModule.
      if meta.get("has_gpu_kernels", False):
        return None
      # The binary reports indices into this table. Older entries without it must recompile.
      errors = [
        ir.ErrorInfo(info["exc"], info["fmt"], SourceLocation(**info["loc"]) if info["loc"] is not None else None)
        for info in meta["errors"]
      ]
      lib = toolchain.load(lib_path)
      return CompiledCoreOp(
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
        errors=errors,
        backend_kind=str(meta["backend_kind"]),
      )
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
      "errors": [asdict(info) for info in compiled.errors],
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
  ) -> CompiledCoreOp:
    """Resolve ``op`` from memory or ``core/core_ops/`` disk cache, compiling once on miss."""
    from ..api import MAX_RESTARTS, Specialization, get_backend
    from ..backends.c import CModule
    from ..frontend.arrays import Restart
    from ..frontend.elab import Elaborator, ElabState, Options
    from ..transforms import pipeline

    if backend is None:
      backend_name = "multicore" if backend_kind == "cpu" else backend_kind
      backend = get_backend(backend_name)
    dev = backend.device()
    target_key, target_tag = _target_profile_key(target_profile, dev)
    tc = toolchain.get_toolchain()
    tc_fp = toolchain.toolchain_fingerprint(tc)
    content_sha = hashlib.sha256(
      "\0".join([CORE_OP_ABI_VER, op.op_id, op.source_sha, static_content_extra, _PRELUDE_SHA]).encode("utf-8")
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
      hit = self._mem.get(mem_key)
      if hit is not None and hit.lib_path.is_file():
        if count_event:
          record_core_op_event("hit")
        return hit

      disk_hit = self._try_load_disk(core_dir, key, tc)
      if disk_hit is not None:
        self._mem[mem_key] = disk_hit
        if count_event:
          record_core_op_event("hit")
        return disk_hit

      if count_event:
        record_core_op_event("miss")
        record_core_op_event("compile")

      # Standalone, shape-polymorphic, strided-descriptor compilation (zero caller/shape leakage).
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

      pipeline.run(elaborated.function, options)

      lib_path = core_dir / f"{key.filename_stem}{tc.ext}"
      planner = None if dev is None else dev.planner(target_profile)
      module = CModule(elaborated.function, planner, namespace="core", output_path=lib_path)
      if planner is not None:
        planner.report_fallbacks(elaborated.function.name)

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
        errors=module.errors,
        backend_kind=backend_kind,
        spec=spec,
        backend=backend,
      )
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
    prewarm_specs: tuple[tuple[str, int], ...] | None = None,
  ) -> None:
    if policy not in _VALID_POLICIES:
      raise ValueError(f"@core_op policy must be one of {sorted(_VALID_POLICIES)}, got {policy!r}")
    if not isinstance(fn, pytypes.FunctionType):
      raise TypeError(f"@core_op expects a Python function, got {type(fn).__name__}")
    self.fn = fn
    self.policy = policy
    self.op_id = op_id or fn.__name__
    self.max_inline_ops = int(max_inline_ops)
    self.prewarm_specs = prewarm_specs
    self.__name__ = fn.__name__
    self.__qualname__ = fn.__qualname__
    self.__doc__ = fn.__doc__
    self.__module__ = fn.__module__
    self._sig = inspect.signature(fn)
    self.source_sha = _callable_source_sha(fn)
    self._coarse_op_cache: dict[tuple, int] = {}
    self._last_policy_decision: str | None = None

  def _bind_arguments(self, args: list | tuple, kwargs: dict) -> tuple[tuple[str, ...], list[Any]]:
    bound = self._sig.bind(*args, **kwargs)
    bound.apply_defaults()
    names = tuple(bound.arguments.keys())
    values = [bound.arguments[n] for n in names]
    return names, values

  def _classify_staged_args(
    self, el, values: list[Any]
  ) -> tuple[tuple[tuple, ...], tuple[tuple, ...], list[Any], str] | None:
    """Normalize staged caller args into standalone strided compile keys.

    Returns ``(dtypes_key, compile_arg_keys, runtime_args, static_extra)`` or
    ``None`` when arguments contain caller-coupled closures/containers that must
    be elaborated inline.
    """
    from ..frontend import signature as sig

    dtypes_list: list[tuple] = []
    compile_keys: list[tuple] = []
    runtime_args: list[Any] = []
    static_parts: list[str] = []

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
        sha = _callable_source_sha(v.fn)
        dtypes_list.append(("fn", sha))
        compile_keys.append(sig.classify(v.fn, []))
        static_parts.append(f"fn:{sha}")
      elif callable(v):
        if isinstance(v, pytypes.FunctionType) and v.__closure__:
          return None
        sha = _callable_source_sha(v)
        dtypes_list.append(("fn", sha))
        compile_keys.append(sig.classify(v, []))
        static_parts.append(f"fn:{sha}")
      else:
        return None
    return tuple(dtypes_list), tuple(compile_keys), runtime_args, "|".join(static_parts)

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
    while True:
      try:
        elab = Elaborator(self.fn, (param_names, compile_arg_keys, ()), state, options, leaf_shapes={}).run()
        break
      except Restart:
        state.restarts += 1
        if state.restarts > MAX_RESTARTS:
          return self.max_inline_ops + 1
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
    return el.call_user(PyFunc(self.fn, {}), list(args), dict(kwargs), node)

  def _emit_outlined_call(
    self,
    el,
    compiled: CompiledCoreOp,
    runtime_args: list[tuple[str, Any]],
    call_site_tag: int,
  ):
    """Emit O(1) descriptor-packing + ``parakeet_core_op_invoke`` + output-unpacking IR."""
    self._last_policy_decision = "outlined"
    record_core_op_event("outline")

    # 1. Materialize any delayed input arrays and resolve runtime dispatch pointer via implicit_value.
    concrete_args: list[tuple[str, Any]] = []
    for kind, val in runtime_args:
      if kind == "a":
        arr = el.as_concrete(val)
        el.consume(arr)
        concrete_args.append(("a", arr))
      else:
        concrete_args.append(("s", val))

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

    # 4. Invoke the precompiled Tier-1 core op binary directly via parakeet_core_op_invoke.
    rc = Var("core_rc", I)
    el.emit(
      Assign(
        rc,
        RtCall(
          "core_op_invoke",
          (cast(fn_addr_var, Int64), ia_buf, fa_buf, io_buf, fo_buf),
          I,
          pure=False,
        ),
      )
    )
    el.check(cmp("eq", rc, ZERO), "RuntimeError", f"core_op '{self.op_id}' failed at runtime")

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
    if self.policy == "inline":
      return self._inline_in_elaborator(el, args, kwargs, node)

    # Inside active AD tracing, inline so autodiff sees the exact primal graph.
    if getattr(el, "_ssa_ad_ctx", None) is not None:
      return self._inline_in_elaborator(el, args, kwargs, node)

    param_names, values = self._bind_arguments(args, kwargs)
    classified = self._classify_staged_args(el, values)
    if classified is None:
      return self._inline_in_elaborator(el, args, kwargs, node)
    dtypes_key, compile_arg_keys, runtime_args, static_extra = classified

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
    )
    return self._emit_outlined_call(el, compiled, runtime_args, len(seen_sites))

  def __call__(self, *args, _backend: str | None = None, **kwargs):
    """Invoke this ``@core_op`` directly from Python."""
    from ..api import get_backend, jit
    from ..frontend import signature as sig

    bname = normalize_backend(_backend or config.backend)
    if bname == "python":
      return self.fn(*args, **kwargs)
    if self.policy == "inline":
      wrapper = getattr(self, "_py_jit_wrapper", None)
      if wrapper is None:
        wrapper = self._py_jit_wrapper = jit(self.fn)
      return wrapper(*args, _backend=_backend, **kwargs)

    param_names, values = self._bind_arguments(args, kwargs)
    dtypes_list: list[tuple] = []
    compile_keys: list[tuple] = []
    runtime_leaves: list[Any] = []
    static_parts: list[str] = []
    can_outline = True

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
        sha = _callable_source_sha(v)
        dtypes_list.append(("fn", sha))
        compile_keys.append(sig.classify(v, []))
        static_parts.append(f"fn:{sha}")
      else:
        can_outline = False
        break

    if not can_outline:
      wrapper = getattr(self, "_py_jit_wrapper", None)
      if wrapper is None:
        wrapper = self._py_jit_wrapper = jit(self.fn)
      return wrapper(*args, _backend=_backend, **kwargs)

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
    )
    return compiled.run_direct(runtime_leaves, backend)


def core_op(
  fn: Callable | None = None,
  *,
  policy: str = "outlined",
  op_id: str | None = None,
  max_inline_ops: int = 4,
  prewarm_specs: tuple[tuple[str, int], ...] | None = None,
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
  "CoreOpKey",
  "CoreOpRegistry",
  "clear_core_op_memory_cache",
  "core_op",
  "get_core_op_cache",
  "get_core_op_registry",
  "get_core_op_stats",
  "record_core_op_event",
  "reset_core_op_stats",
]
