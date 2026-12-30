"""Machinery shared by the GPU backends (Metal and CUDA).

A *planner* decides, while a module is being generated, which parallel loops
can run on the device and produces kernel source for them.  A *device* runs
those kernels when the compiled host code calls back into Python.
"""

from __future__ import annotations

import builtins
import ctypes
import itertools
import math
import struct
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np

from ..errors import SourceLocation
from ..ndtypes import BufType, ScalarType
from ..syntax import ir
from .cfamily import Unsupported, defined_vars, used_vars


class DeviceHook(IntEnum):
  """Canonical negative callback IDs for the C runtime <-> device dispatcher protocol.

  Centralizing all hook numbers here prevents silent ID collisions between
  ``device.py``, ``cuda.py``, ``cuda_rt.py``, and ``runtime_c.py``.
  """

  FLUSH = -1
  FORGET = -2
  SYNC_READ = -3
  SYNC_WRITE = -4
  REKEY_HOST = -5
  HANDOFF_TEMP = -6
  SUBMIT_GRAPH = -7
  RADIX_ARGSORT = -8
  LAZY_FALLBACK = -9
  SELECT_VARIANT = -10
  READ_ELEM = -11


SYNTHETIC_BASE = 0xD000000000000000
_LAZY_DEV_ADDR_BASE = 0x5000000000000000
_lazy_dev_addr_lock = threading.Lock()
_lazy_dev_addr_cur = _LAZY_DEV_ADDR_BASE


def _alloc_lazy_dev_addr(nbytes: int) -> int:
  global _lazy_dev_addr_cur
  step = ((nbytes + 63) & ~63) if nbytes > 0 else 64
  with _lazy_dev_addr_lock:
    addr = _lazy_dev_addr_cur
    _lazy_dev_addr_cur = addr + step
    return addr


DEVICE_FN = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)

_CTYPES = {
    "bool": ctypes.c_bool, "int8": ctypes.c_int8, "int16": ctypes.c_int16, "int32": ctypes.c_int32,
    "int64": ctypes.c_int64, "uint8": ctypes.c_uint8, "uint16": ctypes.c_uint16,
    "uint32": ctypes.c_uint32, "uint64": ctypes.c_uint64, "float32": ctypes.c_float,
    "float64": ctypes.c_double, "float16": ctypes.c_uint16, "bfloat16": ctypes.c_uint16,
}  # fmt: skip


def ctype_of(t: ScalarType):
  return _CTYPES[t.name]


def untouched_regions(pks: list, where: list[tuple[int, int]], n_regions: int) -> list[int]:
  """Per region: 2 if the host never wrote any buffer in it, 4 if it only
  zeroed them, else 0.  The buffers' flags are cleared: from here on their
  contents are whatever the device makes of them."""
  kinds = [6] * n_regions
  for pk, (r, _) in zip(pks, where):
    kinds[r] &= pk.flags
  for pk in pks:
    pk.flags &= ~14
  return [4 if k & 4 else (2 if k & 2 else 0) for k in kinds]


def merge_regions(spans: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
  """Group host byte ranges ``(address, nbytes)`` that overlap.

  Arguments of one kernel may alias (``a`` and ``a[0]``, two views of one
  array, ...).  Each connected group of overlapping ranges must live in a
  single device buffer, otherwise a store through one name is invisible
  through the other and copies back to the host would clobber each other.

  Returns ``(regions, where)``: the merged ``(address, nbytes)`` regions and,
  for every input span, ``(region index, byte offset inside the region)``.
  Empty spans each get a region of their own.
  """
  regions: list[tuple[int, int]] = []
  where: list[tuple[int, int]] = [(0, 0)] * len(spans)
  order = sorted((i for i, (_, n) in enumerate(spans) if n > 0), key=lambda i: spans[i])
  synthetic = {}
  lo = hi = -1
  for i in order:
    addr, n = spans[i]
    if addr >= SYNTHETIC_BASE:
      # Device-only allocation keys are identities. Neighboring keys do not
      # describe contiguous bytes even when their numeric ranges intersect.
      if addr not in synthetic:
        synthetic[addr] = len(regions)
        regions.append((addr, n))
      r = synthetic[addr]
      if regions[r][1] != n:
        raise ValueError("inconsistent size for one device-only allocation")
      where[i] = (r, 0)
      continue
    if regions and addr < hi:
      hi = max(hi, addr + n)
      regions[-1] = (lo, hi - lo)
    else:
      lo, hi = addr, addr + n
      regions.append((lo, n))
    where[i] = (len(regions) - 1, addr - lo)
  for i, (_, n) in enumerate(spans):
    if n <= 0:
      regions.append((0, 0))
      where[i] = (len(regions) - 1, 0)
  return regions, where


def make_runtime_error(info: ir.ErrorInfo, args: list[int]) -> BaseException:
  """Build the Python exception for a failure reported by generated code."""
  cls = getattr(builtins, info.exc, RuntimeError)
  if not (isinstance(cls, type) and issubclass(cls, BaseException)):
    cls = RuntimeError
  try:
    msg = info.fmt.format(*args)
  except (IndexError, KeyError, ValueError):
    msg = info.fmt
  exc = cls(msg)
  if info.loc is not None:
    exc.add_note(f"raised by compiled code at {info.loc.short()}")
    line = info.loc.line()
    if line:
      exc.add_note("    " + line.strip())
  for cloc in info.context_locs:
    exc.add_note(f"called from compiled code at {cloc.short()}")
    cline = cloc.line()
    if cline:
      exc.add_note("    " + cline.strip())
  return exc


def decode_runtime_error(name: str, errors: Sequence[ir.ErrorInfo], eo) -> BaseException:
  """Decode an ``eo[5]`` runtime failure payload into a Python exception."""
  eid = int(eo[0])
  if eid < 0:
    count, itemsize = int(eo[1]), int(eo[2])
    return MemoryError(f"{name}: could not allocate an array of {count} elements of {itemsize} bytes")
  if 0 <= eid < len(errors):
    return make_runtime_error(errors[eid], [int(eo[i]) for i in range(1, 5)])
  return RuntimeError(f"{name} execution failed (code={eid})")


class _LazySource:
  """Descriptor backing ``KernelPlan.source`` so kernel C++ strings can be emitted lazily."""

  def __get__(self, obj, objtype=None):
    if obj is None:
      return ""
    src = getattr(obj, "_source", None)
    if src is None:
      fn = getattr(obj, "_source_fn", None)
      if fn is not None:
        obj._source_fn = None
        src = obj._source = fn()
    return "" if src is None else src

  def __set__(self, obj, value) -> None:
    obj._source = value
    if value is not None:
      obj._source_fn = None


@dataclass(eq=False)
class KernelPlan:
  """Backend-independent compiled kernel plan with optional lazy source emission."""

  loop: ir.ParLoop
  source: str = _LazySource()  # type: ignore[assignment]
  scalars: list[ir.Var] = field(default_factory=list)
  bufs: list[ir.Var] = field(default_factory=list)
  errors: list[ir.ErrorInfo] = field(default_factory=list)
  written: set[int] = field(default_factory=set)
  compiled: Any = None
  host_struct: Any = None
  arg_struct: Any = None
  failed: bool = False
  extra: dict = field(default_factory=dict)
  source_fn: Callable[[], str] | None = field(default=None, repr=False)

  def __post_init__(self) -> None:
    if self.source_fn is not None and self._source is None:
      self._source_fn = self.source_fn
    elif not hasattr(self, "_source_fn"):
      self._source_fn = None
    self.source_fn = None

  @property
  def has_source(self) -> bool:
    return getattr(self, "_source", None) is not None

  def __repr__(self) -> str:
    src = getattr(self, "_source", None)
    src_info = f"{len(src)} chars" if src is not None else "lazy"
    return f"KernelPlan(source={src_info}, scalars={len(self.scalars)}, bufs={len(self.bufs)})"


class _PkCall(ctypes.Structure):
  _fields_ = [("err_code", ctypes.c_int32), ("err_id", ctypes.c_int32), ("err_args", ctypes.c_int64 * 4)]


class DevicePlanner:
  """Per-module helper: selects loops for the device and writes their kernels."""

  name = "device"

  def __init__(self, device: DeviceBase, profile=None):
    self.device = device
    self.profile = profile if profile is not None else getattr(device, "profile", None)
    self.plans: dict[int, KernelPlan | None] = {}
    self.fallbacks: list[tuple[SourceLocation | None, str]] = []
    self.fresh_bufs: frozenset[int] = frozenset()
    self.parloop_distinct: dict[int, frozenset[tuple[int, int]]] = {}
    self.tracked_aliased_bufs: frozenset[int] = frozenset()

  def generate(self, loop: ir.ParLoop, free: list[ir.Var]) -> KernelPlan:  # pragma: no cover
    raise NotImplementedError

  @property
  def supports_device_argsort(self) -> bool:
    return False

  @staticmethod
  def free_vars(loop: ir.ParLoop) -> list[ir.Var]:
    defined = defined_vars(loop.body, into_parloops=True)
    for v in (loop.chunk, loop.start, loop.stop):
      defined[v.uid] = v
    used = used_vars(loop.body)
    if loop.shared_tile is not None:
      for e in (*loop.shared_tile.shape, *loop.shared_tile.reduce.shape):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var):
            used[x.uid] = x
    if loop.column_reduce is not None:
      for e in (loop.column_reduce.columns, *loop.column_reduce.reduce.shape):
        if isinstance(e, ir.Var):
          used[e.uid] = e
    if loop.warp_reduce is not None:
      for e in (*loop.warp_reduce.shape, loop.warp_reduce.k_dim):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var):
            used[x.uid] = x
    if loop.block_resident is not None:
      br = loop.block_resident
      br_def = defined_vars(br.body, into_parloops=True)
      br_def[br.lane_var.uid] = br.lane_var
      for bv, cnt, _z in br.allocs:
        br_def[bv.uid] = bv
        for x in ir.walk_expr(cnt):
          if isinstance(x, ir.Var) and x.uid not in br_def:
            used[x.uid] = x
      for _elt, cnt in br.wavefront_extra_bufs:
        for x in ir.walk_expr(cnt):
          if isinstance(x, ir.Var) and x.uid not in br_def:
            used[x.uid] = x
      for x in ir.walk_expr(br.n_lanes):
        if isinstance(x, ir.Var) and x.uid not in br_def:
          used[x.uid] = x
      for v_uid, v in used_vars(br.body).items():
        if v_uid not in br_def:
          used[v_uid] = v
    if loop.chained_scan is not None:
      cs = loop.chained_scan
      cs_bound: set[int] = {
        cs.index.uid,
        cs.fold.a.uid,
        cs.fold.b.uid,
        cs.fold.result.uid,
        *(v.uid for cy in cs.fold.carries for v in (cy.a, cy.b, cy.result)),
      }
      cs_def = defined_vars(cs.body, into_parloops=True)
      cs_def.update(defined_vars(cs.fold.combine, into_parloops=True))
      cs_def.update(defined_vars(cs.emit, into_parloops=True))
      for u in cs_bound:
        cs_def[u] = cs.index
      cs_exprs: list[ir.Expr] = [
        cs.n,
        cs.fold.value,
        cs.fold.combined,
        *(() if cs.fold.init is None else (cs.fold.init,)),
        *(e for cy in cs.fold.carries for e in (cy.value, cy.combined, *(() if cy.init is None else (cy.init,)))),
      ]
      for e in cs_exprs:
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var) and x.uid not in cs_def:
            used[x.uid] = x
      for blk in (cs.body, cs.fold.combine, cs.emit):
        for v_uid, v in used_vars(blk).items():
          if v_uid not in cs_def:
            used[v_uid] = v
      for b in (cs.status_buf, *cs.agg_bufs, *cs.prefix_bufs):
        used[b.uid] = b
    if loop.block_reduce is not None:
      bred = loop.block_reduce
      bred_bound: set[int] = {v.uid for v in bred.index}
      for f in bred.folds:
        bred_bound.update((f.a.uid, f.b.uid, f.result.uid))
        for cy in f.carries:
          bred_bound.update((cy.a.uid, cy.b.uid, cy.result.uid))
      bred_def = defined_vars(bred.pre, into_parloops=True)
      bred_def.update(defined_vars(bred.body, into_parloops=True))
      for f in bred.folds:
        bred_def.update(defined_vars(f.combine, into_parloops=True))
      for u in bred_bound:
        bred_def[u] = bred.index[0]
      bred_exprs: list[ir.Expr] = [bred.total, bred.nblocks, *bred.shape]
      if bred.where is not None:
        bred_exprs.append(bred.where)
      for f in bred.folds:
        bred_exprs.extend((f.value, f.combined))
        if f.init is not None:
          bred_exprs.append(f.init)
        for cy in f.carries:
          bred_exprs.extend((cy.value, cy.combined))
          if cy.init is not None:
            bred_exprs.append(cy.init)
      for e in bred_exprs:
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var) and x.uid not in bred_def:
            used[x.uid] = x
      for blk in (bred.pre, bred.body, *(f.combine for f in bred.folds)):
        for v_uid, v in used_vars(blk).items():
          if v_uid not in bred_def:
            used[v_uid] = v
      for b in bred.partials:
        used[b.uid] = b
      for pbs in bred.p_partials:
        for pb in pbs:
          used[pb.uid] = pb
      if bred.has_partials is not None:
        used[bred.has_partials.uid] = bred.has_partials
    if loop.block_filter is not None:
      bflt = loop.block_filter
      bflt_def = defined_vars(bflt.body, into_parloops=True)
      bflt_def[bflt.index.uid] = bflt.index
      for e in (bflt.n, bflt.keep):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var) and x.uid not in bflt_def:
            used[x.uid] = x
      for v_uid, v in used_vars(bflt.body).items():
        if v_uid not in bflt_def:
          used[v_uid] = v
      used[bflt.starts.uid] = bflt.starts
      if bflt.out is not None:
        used[bflt.out.uid] = bflt.out
    if loop.block_scatter is not None:
      bsc = loop.block_scatter
      bsc_def = defined_vars(bsc.body, into_parloops=True)
      for v in bsc.index:
        bsc_def[v.uid] = v
      for u in bsc.updates:
        if u.fold is not None:
          bsc_def[u.fold.a.uid] = u.fold.a
          bsc_def[u.fold.b.uid] = u.fold.b
          bsc_def[u.fold.result.uid] = u.fold.result
          bsc_def.update(defined_vars(u.fold.combine, into_parloops=True))
      bsc_exprs: list[ir.Expr] = [*bsc.shape, bsc.total, bsc.nblocks, bsc.dest_size, bsc.target, *bsc.identities]
      if bsc.where is not None:
        bsc_exprs.append(bsc.where)
      for u in bsc.updates:
        bsc_exprs.append(u.value)
        if u.target is not None:
          bsc_exprs.append(u.target)
        used[u.buf.uid] = u.buf
        if u.fold is not None:
          bsc_exprs.extend((u.fold.value, u.fold.combined))
          if u.fold.init is not None:
            bsc_exprs.append(u.fold.init)
      for e in bsc_exprs:
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var) and x.uid not in bsc_def:
            used[x.uid] = x
      for blk in (bsc.body, *(u.fold.combine for u in bsc.updates if u.fold is not None)):
        for v_uid, v in used_vars(blk).items():
          if v_uid not in bsc_def:
            used[v_uid] = v
    if loop.monoidal_tile is not None:
      mp = loop.monoidal_tile
      mp_bound: set[int] = {v.uid for v in mp.batch_index}
      if mp.mask_index_vars is not None:
        mp_bound.update(v.uid for v in mp.mask_index_vars)
      if mp.tile_origin_vars is not None:
        mp_bound.update(v.uid for v in mp.tile_origin_vars)
      exprs: list[ir.Expr] = [*mp.batch_shape, mp.m_dim, mp.n_dim, mp.k_dim]
      if mp.d_dim is not None:
        exprs.append(mp.d_dim)
      for e_opt in (mp.score_scale, mp.mask_cond, mp.mask_index, mp.mask_fill, mp.tile_false_guard, mp.tile_true_guard):
        if e_opt is not None:
          exprs.append(e_opt)
      exprs.extend(mp.aux_exprs.values())
      for e in exprs:
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var) and x.uid not in mp_bound:
            used[x.uid] = x
      if mp.mask_buf is not None:
        used[mp.mask_buf.uid] = mp.mask_buf
      for b in mp.out_bufs.values():
        used[b.uid] = b
      for st in mp.stages.values():
        st_def = defined_vars(st.body, into_parloops=True)
        for v in st.index:
          st_def[v.uid] = v
        for v_uid, v in used_vars(st.body).items():
          if v_uid not in st_def and v_uid not in mp_bound:
            used[v_uid] = v
        for x in ir.walk_expr(st.value):
          if isinstance(x, ir.Var) and x.uid not in st_def and x.uid not in mp_bound:
            used[x.uid] = x
    return [v for uid, v in sorted(used.items()) if uid not in defined]

  def plan(self, loop: ir.ParLoop) -> KernelPlan | None:
    key = id(loop)
    if key not in self.plans:
      try:
        self.plans[key] = self.generate(loop, self.free_vars(loop))
      except Unsupported as e:
        self.plans[key] = None
        self.fallbacks.append((loop.loc, str(e)))
    return self.plans[key]

  def eligible(self, loop: ir.ParLoop) -> bool:
    return self.plan(loop) is not None

  def add_kernel(self, info, host_emitter) -> bool:
    """Called by the host emitter for each parallel loop it outlines."""
    plan = self.plan(info.loop)
    if plan is None:
      return False
    # mirror of the C context struct the host passes to the callback
    fields: list = []
    for name, kind, t in info.fields:
      if kind == "ptr":
        fields.append((name, ctypes.c_void_p))
      elif kind == "buf":
        fields.append((name, ctypes.c_void_p))
        fields.append((name + "_d", ctypes.c_void_p))
      elif t is None:
        fields.append((name, ctypes.c_int64))
      else:
        fields.append((name, ctype_of(t)))
    plan.host_struct = type("HostCtx", (ctypes.Structure,), {"_fields_": fields})
    arg_fields = [("total", ctypes.c_int64), ("csize", ctypes.c_int64)]
    arg_fields += [(v.name, ctype_of(v.type)) for v in plan.scalars]
    plan.arg_struct = type("KernelArgs", (ctypes.Structure,), {"_fields_": arg_fields})
    info.device = plan
    return True

  def kernel_sources(self) -> list[str]:
    seen: set[int] = set()
    out: list[str] = []
    for p in self.plans.values():
      if p is not None and id(p) not in seen:
        seen.add(id(p))
        out.append(p.source)
    return out

  def report_fallbacks(self, function_name: str) -> None:
    """Tell the user (once, at compile time) which loops stay on the CPU."""
    from ..api import warn_fallback

    seen = set()
    for loc, reason in self.fallbacks:
      where = f" at {loc.short()}" if loc is not None else ""
      msg = f"{function_name}: a parallel loop{where} will run on the CPU instead of {self.name} because {reason}"
      if msg not in seen:
        seen.add(msg)
        warn_fallback(msg)


class NativeDeviceBuffer:
  """An owned device allocation that can be passed directly to native kernels."""

  __slots__ = ()

  @property
  def ptr(self) -> int:
    raise NotImplementedError

  def materialize(self, device, nbytes):
    """Expose the allocation as the Python driver's buffer type."""
    raise NotImplementedError


class DeviceArray:
  """An array resident on a GPU device (Metal or CUDA) across ``@jit`` calls.

  Created with :func:`parakeet.to_device` or returned automatically by a
  ``@jit`` function called with ``DeviceArray`` inputs.  Passing a
  ``DeviceArray`` into subsequent ``@jit`` calls on the same device avoids
  redundant host-to-device uploads, and GPU-computed outputs are promoted
  directly to ``DeviceArray`` without device-to-host downloads — keeping
  weights, gradients, and optimizer state resident on the GPU throughout a
  training loop.

  Call :meth:`numpy` or :func:`parakeet.to_host` (or ``np.asarray(da)``) to
  bring the contents back to host memory.
  """

  __parakeet_device_array__ = True
  __slots__ = (
    "_addr",
    "_c_contig",
    "_dev_buf",
    "_device",
    "_dirty",
    "_dtype",
    "_host_buf",
    "_nbytes",
    "_shape",
    "_strides",
    "_writeable",
  )

  def __init__(
    self,
    host: np.ndarray,
    device: DeviceBase,
    dev_buf: Any = None,
    *,
    dirty: bool = False,
    _addr: int | None = None,
    _nbytes: int | None = None,
    _c_contig: bool = False,
  ) -> None:
    if not _c_contig and not host.flags.c_contiguous:
      host = np.ascontiguousarray(host)
      _addr = None
      _nbytes = None
    self._host_buf = host
    self._shape = host.shape
    self._dtype = host.dtype
    self._strides = host.strides
    self._c_contig = True if _c_contig else bool(host.flags.c_contiguous)
    self._writeable = bool(host.flags.writeable)
    self._addr = host.ctypes.data if _addr is None else _addr
    self._nbytes = host.nbytes if _nbytes is None else _nbytes
    self._device = device
    self._dev_buf = dev_buf
    self._dirty = dirty

  @classmethod
  def _from_device_only(
    cls,
    device: DeviceBase,
    dev_buf: Any,
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    dtype: np.dtype,
    nbytes: int,
    *,
    dirty: bool = True,
  ) -> DeviceArray:
    obj = object.__new__(cls)
    obj._host_buf = None
    obj._shape = shape
    obj._dtype = dtype
    obj._strides = strides
    c_contig = True
    exp = dtype.itemsize
    for d, s in zip(reversed(shape), reversed(strides)):
      if d > 1 and s != exp:
        c_contig = False
        break
      exp *= d
    obj._c_contig = c_contig
    obj._writeable = True
    obj._addr = _alloc_lazy_dev_addr(nbytes)
    obj._nbytes = nbytes
    obj._device = device
    obj._dev_buf = dev_buf
    obj._dirty = dirty
    return obj

  @property
  def _host(self) -> np.ndarray:
    host = self._host_buf
    if host is None:
      host = np.empty(self._shape, dtype=self._dtype)
      self._host_buf = host
      if self._addr >= _LAZY_DEV_ADDR_BASE:
        self._addr = host.ctypes.data
    return host

  @_host.setter
  def _host(self, value: np.ndarray | None) -> None:
    self._host_buf = value
    if value is not None:
      self._shape = value.shape
      self._dtype = value.dtype
      self._strides = value.strides
      self._c_contig = bool(value.flags.c_contiguous)
      self._writeable = bool(value.flags.writeable)

  @property
  def shape(self) -> tuple[int, ...]:
    return self._shape

  @property
  def dtype(self) -> np.dtype:
    return self._dtype

  @property
  def ndim(self) -> int:
    return len(self._shape)

  @property
  def size(self) -> int:
    return math.prod(self._shape)

  @property
  def nbytes(self) -> int:
    return self._nbytes

  @property
  def strides(self) -> tuple[int, ...]:
    return self._strides

  @property
  def device(self) -> str:
    return self._device.name

  @property
  def on_device(self) -> bool:
    return self._dev_buf is not None

  @property
  def _host_addr(self) -> int:
    return self._addr

  def sync_host(self) -> np.ndarray:
    """Bring the host backing array up to date if the device copy is newer."""
    host = self._host_buf
    if host is None:
      host = np.empty(self._shape, dtype=self._dtype)
      self._host_buf = host
      if self._dirty and self._dev_buf is not None and self._nbytes > 0:
        self._device.download(self.ensure_device(), host.ctypes.data, self._nbytes)
        self._device.downloads += 1
        if hasattr(self._device, "download_bytes"):
          self._device.download_bytes += self._nbytes
        self._dirty = False
      self._addr = host.ctypes.data
      return host
    if self._dirty and self._dev_buf is not None and self._nbytes > 0:
      self._device.download(self.ensure_device(), host.ctypes.data, self._nbytes)
      self._device.downloads += 1
      if hasattr(self._device, "download_bytes"):
        self._device.download_bytes += self._nbytes
      self._dirty = False
    return host

  def ensure_device(self) -> Any:
    """Ensure a device buffer exists for this array, uploading once if needed."""
    if self._dev_buf is None:
      nbytes = self._nbytes
      self._dev_buf = self._device.upload(self._host_addr, nbytes, external=True, untouched=0)
      if nbytes > 0:
        self._device.uploads += 1
        if hasattr(self._device, "upload_bytes"):
          self._device.upload_bytes += nbytes
      self._dirty = False
    elif isinstance(self._dev_buf, NativeDeviceBuffer):
      self._dev_buf = self._dev_buf.materialize(self._device, self._nbytes)
    return self._dev_buf

  def numpy(self) -> np.ndarray:
    """Synchronize to host and return a NumPy ``ndarray`` copy."""
    return self.sync_host().copy()

  def copy(self) -> DeviceArray:
    """Return an independent copy resident on the same device."""
    arr = self.sync_host().copy()
    da = DeviceArray(arr, self._device)
    if self._dev_buf is not None:
      da.ensure_device()
    return da

  def _dlpack_view(self):
    if self.device != "cuda":
      raise BufferError("DLPack export requires a CUDA DeviceArray")
    cp = getattr(getattr(self._device, "driver", None), "cp", None)
    if cp is None:
      import cupy as cp

    return cp.ndarray(self.shape, dtype=self.dtype, memptr=self.ensure_device().data, strides=self.strides)

  def __dlpack_device__(self):
    if self.device != "cuda":
      raise BufferError("DLPack export requires a CUDA DeviceArray")
    buf = self._dev_buf
    if buf is not None:
      dev_id = getattr(buf, "_device_id", None)
      if dev_id is not None:
        return (2, dev_id)
      dev = getattr(buf, "device", None)
      if dev is not None:
        return (2, int(dev.id))
    cp = getattr(getattr(self._device, "driver", None), "cp", None)
    if cp is not None:
      return (2, int(cp.cuda.runtime.getDevice()))
    import cupy as cp_mod

    return (2, int(cp_mod.cuda.runtime.getDevice()))

  def __dlpack__(self, stream=None, **kwargs):
    buf = self._dev_buf
    to_dl = getattr(buf, "to_dlpack", None)
    if to_dl is not None and not kwargs.get("copy") and not kwargs.get("max_version") and self.device == "cuda":
      same_stream = stream in (None, 1, 2, -1)
      if not same_stream:
        torch_mod = sys.modules.get("parakeet.torch")
        if torch_mod is not None:
          st = torch_mod._STREAM_STATE
          same_stream = getattr(st, "depth", 0) > 0 and getattr(st, "ptr", 0) == stream
      if same_stream:
        cap = to_dl(self._shape, self._strides, self._dtype, self._c_contig)
        if cap is not None:
          return cap
    return self._dlpack_view().__dlpack__(stream=stream, **kwargs)

  def __array__(self, dtype=None, copy=None):
    arr = self.sync_host()
    if dtype is not None:
      return arr.astype(dtype, copy=True)
    return arr.copy() if copy else arr

  def __repr__(self) -> str:
    state = "resident" if self._dev_buf is not None else "host-staged"
    return f"DeviceArray(shape={self.shape}, dtype={self.dtype}, device={self.device!r}, {state})"


class _CallState(threading.local):
  def __init__(self) -> None:
    self.stack: list = []
    self.cache: dict[int, _Resident] = {}
    self.pinned: dict[tuple[int, int], DeviceArray] = {}
    self.writable_pinned: set[tuple[int, int]] = set()
    self.pending_checks: list[tuple[int, KernelPlan]] = []


class _Resident:
  """Host memory that currently also lives on the device."""

  __slots__ = ("addr", "nbytes", "dev", "dirty")

  def __init__(self, addr: int, nbytes: int, dev) -> None:
    self.addr, self.nbytes, self.dev = addr, nbytes, dev
    self.dirty = False  # the device copy is newer than the host's


_SPEC_UID_COUNTER = itertools.count(1)


def spec_uid(spec) -> int:
  """Return a process-unique monotonic ID for ``spec`` that never collides after GC address reuse."""
  uid = getattr(spec, "_call_uid", None)
  if uid is None:
    uid = next(_SPEC_UID_COUNTER)
    try:
      spec._call_uid = uid
    except Exception:  # noqa: BLE001
      return id(spec)
  return uid


class BoundPins(list):
  """Persistent device-array bindings shared by repeated calls to one specialization."""

  def __init__(self, pinned, spec, arrays):
    super().__init__(pinned)
    self.arrays = tuple(da for da, _ in pinned)
    self.base_key = (spec_uid(spec), len(pinned), tuple((a.shape, a.strides) for a in arrays))
    self.graph_key = (hash(self.base_key) & 0xFFFFFFFFFFFFFFFF) or 1
    self.descriptor = None

  def key_for(self, ctrl_scalars=()) -> int:
    if not ctrl_scalars:
      return self.graph_key
    return (hash((self.base_key, ctrl_scalars)) & 0xFFFFFFFFFFFFFFFF) or 1

  def native_addresses(self):
    previous = self.descriptor
    if previous is not None and all(da._dev_buf is owner for da, owner in zip(self.arrays, previous[0], strict=True)):
      return previous[1]
    fields = []
    owners = []
    for da in self.arrays:
      owner = da._dev_buf
      if isinstance(owner, NativeDeviceBuffer):
        ptr = owner.ptr
      else:
        owner = da.ensure_device()
        ptr = int(owner.data.ptr)
      owners.append(owner)
      fields.extend((da._addr, ptr, da._nbytes))
    packed = (ctypes.c_uint64 * len(fields))(*fields)
    self.descriptor = tuple(owners), packed
    return packed


class _Token:
  __slots__ = ("spec", "pending")

  def __init__(self, spec) -> None:
    self.spec = spec
    self.pending: BaseException | None = None


class DeviceBase:
  """Receives ``run this loop`` callbacks from compiled host code."""

  name = "device"

  def __init__(self) -> None:
    self._state = _CallState()
    #: number of loops that actually ran on the device (diagnostics)
    self.launches = 0
    #: number of host->device copies performed (diagnostics)
    self.uploads = 0
    #: number of device->host copies performed (diagnostics)
    self.downloads = 0
    #: total host->device bytes transferred (diagnostics)
    self.upload_bytes = 0
    #: total device->host bytes transferred (diagnostics)
    self.download_bytes = 0
    self._callback = DEVICE_FN(self._launch)  # keep alive: C holds its address
    self.callback_address = ctypes.cast(self._callback, ctypes.c_void_p).value or 0

  # -- call bracketing (see api.Specialization.run)
  def begin_call(
    self,
    spec,
    arrays,
    pinned: list[tuple[DeviceArray, bool]] | None = None,
    ctrl_scalars: tuple = (),
  ):
    token = _Token(spec)
    self._state.stack.append(token)
    if pinned:
      for da, writes in pinned:
        key = (da._host_addr, da._nbytes)
        self._state.pinned[key] = da
        if writes:
          self._state.writable_pinned.add(key)
    return token

  def end_call(self, token) -> BaseException | None:
    stack = self._state.stack
    if stack and stack[-1] is token:
      stack.pop()
    if not stack:
      try:
        self.flush(mid_call=False)  # non-promoted GPU outputs belong to the caller now
      except BaseException as e:  # noqa: BLE001
        self._state.cache.clear()
        token.pending = token.pending or e
      finally:
        self._state.pinned.clear()
        self._state.writable_pinned.clear()
    return token.pending

  def run(self, plan: KernelPlan, ctx_addr: int, total: int, nchunks: int) -> None:  # pragma: no cover
    raise NotImplementedError

  # -- arrays that stay on the device between the loops of one call (and across
  # calls when wrapped in DeviceArray).  Host code asks for a flush before it
  # touches array memory itself (PARAKEET_DEV_SYNC), so between two flushes the device
  # copy of anything a kernel wrote is the only current one.

  def upload(self, addr: int, nbytes: int, external: bool, untouched: int = 0):  # pragma: no cover
    """A device buffer for host memory.  ``untouched`` says the host never
    wrote there (2) or only zeroed it (4): nothing has to be copied."""
    raise NotImplementedError

  def download(self, dev, addr: int, nbytes: int) -> None:  # pragma: no cover
    raise NotImplementedError

  def acquire(self, regions, written: set[int], external: list[bool], untouched: list[int] | None = None) -> list:
    """Device buffers for host memory ``regions``, uploaded only if they are not there already."""
    cache = self._state.cache
    pinned = self._state.pinned
    out = []
    untouched = untouched or [0] * len(regions)
    for r, (addr, nbytes) in enumerate(regions):
      if nbytes <= 0:
        out.append(self.upload(addr, 0, external[r]))
        continue
      da = pinned.get((addr, nbytes))
      if da is not None:
        dev_buf = da.ensure_device()
        if r in written:
          da._dirty = True
        out.append(dev_buf)
        continue
      hit = cache.get(addr)
      if hit is None or hit.nbytes != nbytes:
        end = addr + nbytes
        for other in [
          e
          for e in cache.values()
          if e.addr < SYNTHETIC_BASE and addr < SYNTHETIC_BASE and e.addr < end and addr < e.addr + e.nbytes
        ]:
          self._retire(other, True)
        # Fresh parakeet_alloc buffers (untouched != 0) cannot overlap live pinned host arrays
        if untouched[r] == 0:
          for pda in list(pinned.values()):
            paddr = pda._addr
            if paddr < end and addr < paddr + pda._nbytes:
              pda.sync_host()
              if r in written:
                pda._dev_buf = None
        dev_buf = self.upload(addr, nbytes, external[r], untouched[r])
        if untouched[r] == 0:
          self.uploads += 1
          self.upload_bytes += nbytes
        hit = cache[addr] = _Resident(addr, nbytes, dev_buf)
        if untouched[r] == 4:
          # Host skipped memset (PARAKEET_LAZY_ZERO): device holds the only zeroed copy
          hit.dirty = True
      hit.dirty = hit.dirty or r in written
      out.append(hit.dev)
    return out

  def promote(self, arr: np.ndarray) -> DeviceArray:
    """Promote a freshly computed output ``arr`` into a persistent :class:`DeviceArray`
    without downloading it if its buffer is already resident in the call cache."""
    return self._promote_fast(arr, arr.ctypes.data)

  def _promote_fast(self, arr: np.ndarray, addr: int) -> DeviceArray:
    nbytes = arr.nbytes
    entry = self._state.cache.get(addr)
    if entry is not None and entry.nbytes >= nbytes and arr.flags.c_contiguous:
      self._state.cache.pop(addr, None)
      dev_buf = entry.dev
      if entry.nbytes > nbytes and hasattr(dev_buf, "ndim"):
        dev_buf = dev_buf[:nbytes]
      return DeviceArray(arr, self, dev_buf, dirty=entry.dirty, _addr=addr, _nbytes=nbytes, _c_contig=True)
    return DeviceArray(arr, self, None, dirty=False, _addr=addr, _nbytes=nbytes)

  def _promote_dev_only(
    self, synth_addr: int, shape: tuple[int, ...], strides: tuple[int, ...], dtype: np.dtype, nbytes: int
  ) -> DeviceArray:
    """Promote a zero-host-alloc ``PARAKEET_DEV_ONLY`` output to a lazy ``DeviceArray``."""
    entry = self._state.cache.pop(synth_addr, None)
    if entry is not None and entry.nbytes >= nbytes:
      dev_buf = entry.dev
      if entry.nbytes > nbytes and hasattr(dev_buf, "ndim"):
        dev_buf = dev_buf[:nbytes]
      return DeviceArray._from_device_only(self, dev_buf, shape, strides, dtype, nbytes, dirty=entry.dirty)
    arr = np.zeros(shape, dtype=dtype)
    return self.promote(arr)

  def _retire(self, entry: _Resident, download: bool) -> None:
    self._state.cache.pop(entry.addr, None)
    if download and entry.dirty and entry.addr < SYNTHETIC_BASE:
      self.download(entry.dev, entry.addr, entry.nbytes)
      self.downloads += 1
      self.download_bytes += entry.nbytes

  def flush(self, mid_call: bool = True) -> None:
    """Bring the host up to date and forget non-persistent buffers on the device."""
    for entry in list(self._state.cache.values()):
      if not mid_call or entry.addr < SYNTHETIC_BASE:
        self._retire(entry, True)
    if mid_call:
      for da in self._state.pinned.values():
        if da._dirty and da._dev_buf is not None:
          da.sync_host()
        if (da._host_addr, da._nbytes) in self._state.writable_pinned:
          # Host code may mutate this writable input before the next GPU kernel
          da._dev_buf = None

  def sync_buf(self, addr: int, nbytes: int, write: bool = False) -> None:
    """Bring only device buffers overlapping ``[addr, addr + nbytes)`` into host sync.

    When ``write`` is False (host read), dirty overlapping buffers are downloaded
    and kept clean on the device so later GPU reads need no re-upload.  When
    ``write`` is True (host write), overlapping device entries are also evicted
    so subsequent GPU kernels upload the host-modified data.  All non-overlapping
    live tensors remain resident on the GPU untouched.
    """
    if nbytes <= 0:
      return
    end = addr + nbytes
    cache = self._state.cache
    for entry in list(cache.values()):
      if entry.addr < end and addr < entry.addr + entry.nbytes:
        if entry.dirty:
          self.download(entry.dev, entry.addr, entry.nbytes)
          self.downloads += 1
          self.download_bytes += entry.nbytes
          entry.dirty = False
        if write:
          cache.pop(entry.addr, None)
    for da in self._state.pinned.values():
      paddr = da._addr
      if paddr < end and addr < paddr + da._nbytes:
        if da._dirty and da._dev_buf is not None:
          da.sync_host()
        if write:
          da._dev_buf = None

  def forget(self, addr: int) -> None:
    """The host is about to free the memory at ``addr``."""
    entry = self._state.cache.get(addr)
    if entry is not None:
      self._retire(entry, False)

  def rekey_host(self, old_synth: int, new_host: int, nbytes: int) -> None:
    """Materialize a ``PARAKEET_DEV_ONLY`` synthetic cache entry under real host memory ``new_host``."""
    cache = self._state.cache
    entry = cache.pop(old_synth, None)
    if entry is not None:
      entry.addr = new_host
      if entry.dirty and entry.nbytes > 0:
        cp_bytes = min(entry.nbytes, nbytes)
        self.download(entry.dev, new_host, cp_bytes)
        self.downloads += 1
        self.download_bytes += cp_bytes
        entry.dirty = False
      cache[new_host] = entry

  def download_slice(self, dev, dev_off: int, dst_addr: int, nbytes: int) -> bool:
    """Copy ``[dev_off, dev_off + nbytes)`` bytes from ``dev`` into host address ``dst_addr``.

    Backends override this to support O(1) scalar element reads without downloading an entire
    resident tensor.  Returning ``False`` triggers the standard ``PARAKEET_DEV_SYNC_READ`` fallback.
    """
    return False

  def read_elem(self, ctx_addr: int) -> bool:
    """Handle kernel -11: read a single scalar element without full-buffer D2H or clearing ``dirty``."""
    if not ctx_addr:
      return False
    buf_data, byte_off, dst_addr, nbytes = struct.unpack_from("<QqQq", (ctypes.c_char * 32).from_address(ctx_addr))
    if buf_data == 0 or dst_addr == 0 or byte_off < 0 or nbytes <= 0:
      return False
    req_addr = buf_data + byte_off
    req_end = req_addr + nbytes
    for entry in self._state.cache.values():
      if entry.addr <= req_addr and req_end <= entry.addr + entry.nbytes:
        if entry.dirty or entry.addr >= SYNTHETIC_BASE:
          if self.download_slice(entry.dev, req_addr - entry.addr, dst_addr, nbytes):
            self.downloads += 1
            self.download_bytes += nbytes
            return True
          return False
        ctypes.memmove(dst_addr, req_addr, nbytes)
        return True
    for da in self._state.pinned.values():
      paddr = da._addr
      if paddr <= req_addr and req_end <= paddr + da._nbytes:
        if da._dev_buf is not None and (da._dirty or da._host_buf is None or paddr >= SYNTHETIC_BASE):
          if self.download_slice(da._dev_buf, req_addr - paddr, dst_addr, nbytes):
            self.downloads += 1
            self.download_bytes += nbytes
            return True
          return False
        if paddr < SYNTHETIC_BASE:
          ctypes.memmove(dst_addr, req_addr, nbytes)
          return True
        return False
    if buf_data < SYNTHETIC_BASE:
      ctypes.memmove(dst_addr, req_addr, nbytes)
      return True
    return False

  def _launch(self, kernel: int, ctx_addr: int, total: int, nchunks: int) -> int:
    """Returns 0 if the loop ran (or failed for good); 1 to run it on the CPU.
    Kernel -1 flushes all buffers, -2 forgets ``ctx_addr``, -3 syncs a single
    buffer for host read, -4 syncs+invalidates a single buffer for host write,
    -5 rekeys a ``PARAKEET_DEV_ONLY`` synthetic address to real host memory,
    and -11 reads a single scalar element without full-buffer D2H."""
    stack = self._state.stack
    if kernel < 0:
      try:
        if kernel == DeviceHook.FLUSH:
          self.flush()
        elif kernel == DeviceHook.FORGET:
          self.forget(ctx_addr or 0)
        elif kernel == DeviceHook.SYNC_READ:
          self.sync_buf(ctx_addr or 0, total, write=False)
        elif kernel == DeviceHook.SYNC_WRITE:
          self.sync_buf(ctx_addr or 0, total, write=True)
        elif kernel == DeviceHook.REKEY_HOST:
          self.rekey_host(ctx_addr or 0, total, nchunks)
        elif kernel == DeviceHook.RADIX_ARGSORT:
          return 1
        elif kernel == DeviceHook.LAZY_FALLBACK:
          if not stack:
            return 1
          fn = stack[-1].spec.module.get_lazy_fallback(int(total))
          if fn is None:
            return 1
          return int(fn(ctx_addr or 0, int(nchunks)))
        elif kernel == DeviceHook.READ_ELEM:
          return 0 if self.read_elem(ctx_addr or 0) else 1
      except BaseException as e:  # noqa: BLE001 - must not propagate through C frames
        self._state.cache.clear()
        if stack:
          stack[-1].pending = stack[-1].pending or e
        return 1
      return 0
    if not stack:
      return 1
    token = stack[-1]
    if token.pending is not None:
      try:
        rt = ctypes.c_void_p.from_address(ctx_addr).value
        call = _PkCall.from_address(rt)
        call.err_id = -2
        call.err_code = 1
      except Exception:  # noqa: BLE001
        pass
      return 0
    try:
      plan = token.spec.module.kernels[kernel].device
      if plan is None or plan.failed:
        return 1
      self.run(plan, ctx_addr, total, nchunks)
      self.launches += 1
      return 0
    except BaseException as e:  # noqa: BLE001 - must not propagate through C frames
      token.pending = e
      try:
        rt = ctypes.c_void_p.from_address(ctx_addr).value
        call = _PkCall.from_address(rt)
        call.err_id = -2
        call.err_code = 1
      except Exception:  # noqa: BLE001
        pass
      return 0


_ = BufType
