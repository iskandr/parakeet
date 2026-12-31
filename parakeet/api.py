"""User-facing entry points: the `@jit` decorator and specialization cache."""

from __future__ import annotations

import builtins
import ctypes
import functools
import inspect
import keyword
import linecache
import math
import os
import struct
import sys
import threading
import time
import types as pytypes
import warnings
from typing import Any

import numpy as np

from .backends import blas
from .backends.device import BoundPins, DeviceArray, NativeDeviceBuffer
from .compilation import record_specialization
from .config import config, normalize_backend
from .errors import BackendUnavailable, CompileError, FallbackWarning, InternalError, ParakeetError
from .frontend import signature as sig
from .frontend.arrays import Restart
from .frontend.elab import Elaborated, Elaborator, ElabState, Options
from .frontend.input_mask import (
  KEEP_MASK,
  DictMask,
  InputMask,
  RecordMask,
  TupleMask,
  deserialize_input_mask,
  serialize_input_mask,
)
from .frontend.signature import _DeferredCopy
from .ndtypes import ScalarType, StaticInt
from .shape_lattice import coalesce_dim_guards
from .syntax.ir import ArrayParam, fmt_function
from .syntax.records import RecordArrayRecord, invalidate_record_cache, record_type
from .target import TargetProfile
from .transforms.live_fields import LiveFieldsInfo, analyze_live_fields

MAX_RESTARTS = 500
_U64 = 2**64
_I63 = 2**63
_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1
_UNBOUND = object()


def _run_with_fixups(spec, leaves, fixups):
  """Run `spec._run(leaves)` and always flush writeback `fixups` even on exception (#886)."""
  try:
    return spec._run(leaves)
  finally:
    if fixups:
      for original, converted in fixups:
        if original.flags.writeable:
          np.copyto(original, converted, casting="unsafe")


_PYTHON_FALLBACK = object()
_TORCH_STREAM_FNS: tuple | None = None
_CUDA_AUTO_FNS: tuple | None = None

_IMMUTABLE_EXACT_TYPES = frozenset(
  (
    int,
    float,
    bool,
    str,
    type(None),
    type(Ellipsis),
    complex,
    StaticInt,
    frozenset,
    pytypes.ModuleType,
    pytypes.BuiltinFunctionType,
    np.ufunc,
    np.dtype,
    type,
  )
)


def _is_immutable_implicit(obj, depth: int = 0) -> bool:
  """True iff `obj`'s `sig.classify` result and runtime leaves are
  guaranteed invariant for as long as `getter() is obj`."""
  t = type(obj)
  if t in _IMMUTABLE_EXACT_TYPES:
    return True
  if t is pytypes.FunctionType:
    return obj.__closure__ is None
  if isinstance(obj, np.generic):
    return True
  if getattr(t, "__parakeet_lib_fn__", False) or getattr(t, "__parakeet_core_op__", False):
    return True
  if isinstance(obj, jit):
    return obj.__parakeet_fn__.__closure__ is None
  if t.__name__ == "Gradient" and t.__module__ == "parakeet.lib.adverbs" and depth < 4:
    return _is_immutable_implicit(obj.fn, depth + 1) and _is_immutable_implicit(obj.argnum, depth + 1)
  if t is tuple and depth < 4:
    return all(_is_immutable_implicit(x, depth + 1) for x in obj)
  return False


try:
  _byte_bounds = np.lib.array_utils.byte_bounds
except AttributeError:  # NumPy < 2
  _byte_bounds = np.byte_bounds  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# random seeds
# ---------------------------------------------------------------------------

_rng_lock = threading.Lock()
_rng_seed = int.from_bytes(os.urandom(8), "little")
_rng_calls = 0


def seed(value: int | None = None) -> None:
  """Seed the random number generator used by `np.random` in compiled code.

  Compiled code has its own counter-based generator (it must be usable from
  many threads and on GPUs), so streams differ from NumPy's, but are
  reproducible for a given seed and sequence of calls."""
  global _rng_seed, _rng_calls
  with _rng_lock:
    _rng_seed = int.from_bytes(os.urandom(8), "little") if value is None else int(value) % _U64
    _rng_calls = 0


def _next_rng_key() -> int:
  global _rng_calls
  with _rng_lock:
    _rng_calls += 1
    z = (_rng_seed + _rng_calls * 0x9E3779B97F4A7C15) % _U64
  z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) % _U64
  z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) % _U64
  z ^= z >> 31
  return z - _U64 if z >= _I63 else z


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------


class _Memory:
  """Exposes native memory to NumPy and keeps its owner alive."""

  __slots__ = ("__array_interface__", "keep", "_decref", "_ref", "__weakref__")

  def __init__(self, interface: dict, keep: Any, decref: Any = None, ref: int = 0):
    self.__array_interface__ = interface
    self.keep = keep
    self._decref = decref
    self._ref = ref

  def __del__(self) -> None:
    d = self._decref
    if d is not None:
      try:
        d(self._ref)
      except Exception:  # noqa: BLE001 - interpreter shutdown
        pass


_PY_EXC = {
  name: getattr(builtins, name)
  for name in (
    "ValueError TypeError IndexError ZeroDivisionError AssertionError RuntimeError MemoryError "
    "ArithmeticError OverflowError KeyError NotImplementedError FloatingPointError"
  ).split()
}


def _raw_bytes_view(arr: np.ndarray) -> np.ndarray:
  """Return a `uint8` view of shape `(*arr.shape, arr.itemsize)` covering `arr`'s exact bytes."""
  iface = {
    "data": (arr.ctypes.data, not arr.flags.writeable),
    "shape": (*arr.shape, arr.itemsize),
    "strides": (*arr.strides, 1),
    "typestr": "|u1",
    "version": 3,
  }
  return np.asarray(_Memory(iface, arr))


def _view_identity_key(arr: np.ndarray) -> tuple:
  return (arr.ctypes.data, arr.shape, arr.strides, arr.dtype, bool(arr.flags.writeable))


def _arrays_may_overlap(a: np.ndarray, b: np.ndarray) -> bool:
  """Exact (with conservative fallback) overlap test for arbitrary strided/negative/N-D NumPy views."""
  if a.size == 0 or b.size == 0:
    return False
  try:
    return bool(np.shares_memory(a, b))
  except np.exceptions.TooHardError:
    return bool(np.may_share_memory(a, b))


def _deferred_copies_may_overlap(a: _DeferredCopy, b: _DeferredCopy) -> bool:
  """True iff two deferred AoS field copies refer to overlapping memory bytes."""
  if a is b:
    return True
  return _arrays_may_overlap(a.original, b.original)


def _deferred_copies_alias_1d_span(a: _DeferredCopy, b: _DeferredCopy) -> bool:
  """True iff `a` and `b` are overlapping 1-D equal-positive-stride views of the same AoS field."""
  oa, ob = a.original, b.original
  if oa.ndim != 1 or ob.ndim != 1 or oa.size == 0 or ob.size == 0:
    return False
  if a.dtype != b.dtype or oa.dtype != ob.dtype:
    return False
  sa, sb = oa.strides[0], ob.strides[0]
  if sa < a.dtype.itemsize or sa != sb:
    return False
  pa, pb = oa.ctypes.data, ob.ctypes.data
  if abs(pb - pa) % sa != 0:
    return False
  ea = pa + oa.shape[0] * sa
  eb = pb + ob.shape[0] * sb
  return pa < eb and pb < ea


def _materialize_shared_byte_span(origs: list[np.ndarray]) -> tuple[dict[tuple, np.ndarray], int] | None:
  """Materialize a connected component of overlapping views (possibly differing in dtype,
  offset, alignment, rank, or signed strides) into ONE aligned backing byte span so
  every byte-level overlap is preserved identically across all typed views.

  Returns `(view_key_to_array, span_id)` when representable in the compiled ABI,
  or `None` when no aligned typed-pointer layout can preserve exact byte aliasing.
  """
  distinct_map: dict[tuple, np.ndarray] = {}
  for o in origs:
    if o.size == 0:
      continue
    vk = _view_identity_key(o)
    if vk not in distinct_map:
      distinct_map[vk] = o
  if not distinct_map:
    return None
  distinct = list(distinct_map.items())
  all_native = all(o.dtype.isnative for _, o in distinct)
  widths = [o.dtype.itemsize for _, o in distinct]
  target_dts = [o.dtype.newbyteorder("=") for _, o in distinct]
  align_lcm = math.lcm(*widths)
  max_w = max(widths)
  total_nbytes = sum(o.nbytes for _, o in distinct)

  # Path 1: Identity byte mapping (handles 0-D, 0-stride, single-element, and already
  # element-divisible strided views with unaligned base pointers).
  if all_native and all(s % w == 0 for (_, o), w in zip(distinct, widths) for n, s in zip(o.shape, o.strides) if n > 1):
    bounds = [_byte_bounds(o) for _, o in distinct]
    min_byte = min(lo for lo, _ in bounds)
    max_byte = max(hi for _, hi in bounds)
    span = max_byte - min_byte
    if span <= max(4096, 8 * total_nbytes):
      for pad in range(align_lcm):
        if all((o.ctypes.data - min_byte + pad) % w == 0 for (_, o), w in zip(distinct, widths)):
          total_bytes = pad + span
          raw_u64 = np.zeros((total_bytes + 7) // 8, dtype=np.uint64)
          buf_u8 = raw_u64.view(np.uint8)[:total_bytes]
          vkey_to_view: dict[tuple, np.ndarray] = {}
          created: list[tuple[np.ndarray, np.ndarray]] = []
          for (vk, o), w, dt in zip(distinct, widths, target_dts):
            new_strides = tuple(w if n == 1 else s for n, s in zip(o.shape, o.strides))
            u_k = np.ndarray(
              shape=o.shape,
              dtype=dt,
              buffer=buf_u8,
              offset=o.ctypes.data - min_byte + pad,
              strides=new_strides,
            )
            _raw_bytes_view(u_k)[...] = _raw_bytes_view(o)
            vkey_to_view[vk] = u_k
            created.append((o, u_k))
          for o, u_k in created:
            if not o.flags.writeable:
              u_k.setflags(write=False)
          return vkey_to_view, id(raw_u64)

  # Path 2: Periodic record-slot repacking (handles non-aligned record itemsizes like
  # itemsize=9/11/17, mixed dtypes, partial intra-record overlaps, subarray fields,
  # negative/N-D/mixed strides, and same-dtype non-native spans).
  active_strides = sorted({abs(s) for _, o in distinct for n, s in zip(o.shape, o.strides) if n > 1 and s != 0})
  if not active_strides:
    # Single-element / 0-stride non-native same-dtype fallback.
    if not all_native and all(
      o.dtype == distinct[0][1].dtype and o.ctypes.data == distinct[0][1].ctypes.data for _, o in distinct
    ):
      w = widths[0]
      dt = target_dts[0]
      raw_u64 = np.zeros((w + 7) // 8, dtype=np.uint64)
      buf_u8 = raw_u64.view(np.uint8)[:w]
      vkey_to_view = {}
      created = []
      for vk, o in distinct:
        new_strides = tuple(w if n == 1 else 0 for n in o.shape)
        u_k = np.ndarray(shape=o.shape, dtype=dt, buffer=buf_u8, offset=0, strides=new_strides)
        u_k[...] = o
        vkey_to_view[vk] = u_k
        created.append((o, u_k))
      for o, u_k in created:
        if not o.flags.writeable:
          u_k.setflags(write=False)
      return vkey_to_view, id(raw_u64)
    return None

  cand_set: set[int] = set()
  g_all = math.gcd(*active_strides)
  if g_all >= max_w:
    cand_set.add(g_all)
  for thresh in active_strides:
    g_t = math.gcd(*(s for s in active_strides if s >= thresh))
    if g_t >= max_w:
      cand_set.add(g_t)
  p0 = distinct[0][1].ctypes.data
  diffs = [abs(o.ctypes.data - p0) for _, o in distinct[1:] if o.ctypes.data != p0]
  if diffs:
    g_d = math.gcd(*active_strides, *diffs)
    if g_d >= max_w:
      cand_set.add(g_d)

  for period in sorted(cand_set):
    view_meta: list[tuple[int, int, int, int, int]] = []
    ok_p = True
    for (_, o), w in zip(distinct, widths):
      intra_lo = 0
      intra_hi = 0
      rec_lo_rel = 0
      rec_hi_rel = 0
      for n, s in zip(o.shape, o.strides):
        if n <= 1 or s == 0:
          continue
        if s % period == 0:
          delta = (n - 1) * (s // period)
          if delta < 0:
            rec_lo_rel += delta
          else:
            rec_hi_rel += delta
        else:
          if s % w != 0:
            ok_p = False
            break
          delta = (n - 1) * s
          if delta < 0:
            intra_lo += delta
          else:
            intra_hi += delta
      if not ok_p:
        break
      span_len = (intra_hi + w) - intra_lo
      if span_len > period:
        ok_p = False
        break
      view_meta.append((intra_lo, intra_hi, span_len, rec_lo_rel, rec_hi_rel))
    if not ok_p:
      continue
    if not all_native:
      if any(o.dtype != distinct[0][1].dtype for _, o in distinct):
        continue
      if any(m[0] != 0 or m[1] != 0 for m in view_meta):
        continue

    ref = distinct[0][1].ctypes.data
    shifts = list(dict.fromkeys((o.ctypes.data + m[0] - ref) % period for (_, o), m in zip(distinct, view_meta)))
    for shift in shifts:
      origin = ref + shift
      placed: list[tuple[int, int, int, int, int, int]] = []
      fits = True
      for (_, o), m in zip(distinct, view_meta):
        intra_lo, _intra_hi, span_len, rec_lo_rel, rec_hi_rel = m
        base_rec, r_lo = divmod(o.ctypes.data + intra_lo - origin, period)
        if r_lo + span_len > period:
          fits = False
          break
        r_k = r_lo - intra_lo
        placed.append((base_rec, r_lo, r_k, span_len, rec_lo_rel, rec_hi_rel))
      if not fits:
        continue
      if not all_native and any(pl[2] != placed[0][2] for pl in placed):
        continue

      pad_found: int | None = None
      for pad in range(align_lcm):
        if all((pad + pl[2]) % w == 0 for pl, w in zip(placed, widths)):
          pad_found = pad
          break
      if pad_found is None:
        continue

      min_rec = min(pl[0] + pl[4] for pl in placed)
      max_rec = max(pl[0] + pl[5] for pl in placed)
      n_records = max_rec - min_rec + 1
      used_p = max(pl[1] + pl[3] for pl in placed)
      p_prime = ((pad_found + used_p + align_lcm - 1) // align_lcm) * align_lcm
      total_bytes = n_records * p_prime
      if total_bytes > max(1 << 20, 16 * total_nbytes):
        continue

      raw_u64 = np.zeros((total_bytes + 7) // 8, dtype=np.uint64)
      buf_u8 = raw_u64.view(np.uint8)[:total_bytes]
      vkey_to_view = {}
      created = []
      for (vk, o), w, dt, pl in zip(distinct, widths, target_dts, placed):
        base_rec, _r_lo, r_k, _span_len, _rlo, _rhi = pl
        byte_off = (base_rec - min_rec) * p_prime + pad_found + r_k
        new_strides = tuple(
          w if n == 1 else (0 if s == 0 else ((s // period) * p_prime if s % period == 0 else s))
          for n, s in zip(o.shape, o.strides)
        )
        u_k = np.ndarray(shape=o.shape, dtype=dt, buffer=buf_u8, offset=byte_off, strides=new_strides)
        if all_native:
          _raw_bytes_view(u_k)[...] = _raw_bytes_view(o)
        else:
          u_k[...] = o
        vkey_to_view[vk] = u_k
        created.append((o, u_k))
      for o, u_k in created:
        if not o.flags.writeable:
          u_k.setflags(write=False)
      return vkey_to_view, id(raw_u64)

  return None


def _rewrite_leaf_layouts(key, leaves: list, replaced: set[int], pos: list[int]):
  """Update `("a", elt, ndim, layout, ...)` keys for leaves replaced by strided shared views."""
  tag = key[0]
  if tag == "s" or tag == "c":
    pos[0] += 1
    return key
  if tag == "a":
    i = pos[0]
    pos[0] += 1
    if i in replaced:
      v = leaves[i]
      return (key[0], key[1], key[2], sig.classify_layout(v), *key[4:])
    return key
  if tag == "r":
    pos[0] += 3
    return key
  if tag == "rec":
    return (tag, key[1], _rewrite_leaf_layouts(key[2], leaves, replaced, pos))
  if tag in ("t", "sl", "bm", "partial"):
    return (tag, *[_rewrite_leaf_layouts(k, leaves, replaced, pos) for k in key[1:]])
  if tag == "fn" and isinstance(key[3], tuple):
    c2 = tuple((n, _rewrite_leaf_layouts(k, leaves, replaced, pos)) for n, k in key[3])
    if len(key) > 4:
      d2 = tuple(_rewrite_leaf_layouts(k, leaves, replaced, pos) for k in key[4])
      kw2 = tuple((n, _rewrite_leaf_layouts(k, leaves, replaced, pos)) for n, k in key[5])
      return (tag, key[1], key[2], c2, d2, kw2)
    return (tag, key[1], key[2], c2)
  return key


def _resolve_overlapping_leaves(
  arg_keys: tuple, cell_keys: tuple, leaves: list, fixups: list
) -> tuple[tuple, tuple, dict[int, tuple[np.ndarray, int]]]:
  """Build connected components of overlapping byte ranges across ALL array leaves before
  choosing copy strategies. Materialize representable overlapping components into a single
  aligned shared backing span BEFORE specialization lookup so layouts, strides, and live
  byte-level aliasing stay exact.

  Returns `(arg_keys2, cell_keys2, leaf_backing)` where `leaf_backing[id(view)]` maps
  each materialized shared view to `(original_array, span_id)`.
  """
  leaf_backing: dict[int, tuple[np.ndarray, int]] = {}
  eager_fixups = [(orig, conv) for orig, conv in fixups if not isinstance(conv, _DeferredCopy)]

  # Each entry: (leaf_idx, orig_ndarray, kind) where kind in ("dc", "live", "eager", "device").
  entries: list[tuple[int, np.ndarray, str]] = []
  for idx, lv in enumerate(leaves):
    if isinstance(lv, _DeferredCopy):
      if lv.size > 0:
        entries.append((idx, lv.original, "dc"))
    elif isinstance(lv, DeviceArray):
      if lv._host is not None and lv._host.size > 0:
        entries.append((idx, lv._host, "device"))
    elif isinstance(lv, np.ndarray) and lv.size > 0:
      matched_orig = None
      for orig, conv in eager_fixups:
        if lv is conv or _arrays_may_overlap(lv, conv):
          matched_orig = orig
          break
      if matched_orig is not None:
        entries.append((idx, matched_orig, "eager"))
      else:
        entries.append((idx, lv, "live"))

  if len(entries) < 2:
    return arg_keys, cell_keys, leaf_backing

  n_e = len(entries)
  parent = list(range(n_e))

  def _find(i: int) -> int:
    while parent[i] != i:
      parent[i] = parent[parent[i]]
      i = parent[i]
    return i

  for i in range(n_e):
    for j in range(i + 1, n_e):
      if _arrays_may_overlap(entries[i][1], entries[j][1]):
        parent[_find(i)] = _find(j)

  groups: dict[int, list[tuple[int, np.ndarray, str]]] = {}
  for i in range(n_e):
    groups.setdefault(_find(i), []).append(entries[i])

  replaced_indices: set[int] = set()
  dc_to_view: dict[int, np.ndarray] = {}
  extra_fixups: list[tuple[np.ndarray, np.ndarray]] = []

  for grp in groups.values():
    if not any(kind in ("dc", "eager") for _, _, kind in grp):
      continue
    if any(kind in ("device", "eager") for _, _, kind in grp):
      # Cannot pack a GPU DeviceArray or split eager copy into a host shared byte span;
      # _finalize_fixups will select a safe fallback if any overlapping pair has a writer.
      continue

    distinct_vkeys = list(dict.fromkeys(_view_identity_key(orig) for _, orig, _ in grp))
    if len(distinct_vkeys) < 2:
      # All leaves in this component are identical views sharing one deduplicated _DeferredCopy.
      continue

    # Equal-positive-stride 1-D same-dtype _DeferredCopy components stay lazy until
    # _finalize_fixups so LiveFields dead-field elision still skips unused fields.
    if all(kind == "dc" for _, _, kind in grp):
      distinct_dcs = list({id(leaves[idx]): leaves[idx] for idx, _, _ in grp}.values())
      if len(distinct_dcs) >= 2 and all(_deferred_copies_alias_1d_span(distinct_dcs[0], d) for d in distinct_dcs[1:]):
        continue

    shared = _materialize_shared_byte_span([orig for _, orig, _ in grp])
    if shared is None:
      # Unrepresentable in the compiled ABI; leave untouched so _finalize_fixups
      # checks LiveFields and selects a semantics-preserving fallback if written.
      continue

    vkey_to_view, span_id = shared
    for idx, orig, kind in grp:
      u_k = vkey_to_view[_view_identity_key(orig)]
      prev = leaves[idx]
      leaves[idx] = u_k
      replaced_indices.add(idx)
      leaf_backing[id(u_k)] = (orig, span_id)
      if kind == "dc" and isinstance(prev, _DeferredCopy):
        prev._materialized = u_k
        dc_to_view[id(prev)] = u_k
      elif kind == "live":
        # A plain live ndarray moved into the shared span must also write back if mutated.
        extra_fixups.append((orig, u_k))

  if not replaced_indices:
    return arg_keys, cell_keys, leaf_backing

  for fi, (orig, conv) in enumerate(fixups):
    if isinstance(conv, _DeferredCopy) and id(conv) in dc_to_view:
      fixups[fi] = (orig, dc_to_view[id(conv)])
  if extra_fixups:
    fixups.extend(extra_fixups)

  pos = [0]
  arg_keys2 = tuple(_rewrite_leaf_layouts(k, leaves, replaced_indices, pos) for k in arg_keys)
  cell_keys2 = tuple((n, _rewrite_leaf_layouts(k, leaves, replaced_indices, pos)) for n, k in cell_keys)
  return arg_keys2, cell_keys2, leaf_backing


def _materialize_shared_1d_span(dcs: list[_DeferredCopy]) -> int:
  """Materialize overlapping 1-D AoS field views into one shared contiguous buffer so
  in-kernel mutations through one view are immediately visible through every aliasing view."""
  stride = dcs[0].original.strides[0]
  dt = dcs[0].dtype
  anchor = min(dcs, key=lambda d: d.original.ctypes.data).original
  min_ptr = anchor.ctypes.data
  max_end = max(d.original.ctypes.data + d.original.shape[0] * stride for d in dcs)
  span_len = (max_end - min_ptr) // stride
  span_view = np.lib.stride_tricks.as_strided(anchor, shape=(span_len,), strides=(stride,))
  if span_view.dtype == dt and span_view.flags.aligned:
    span_buf = np.ascontiguousarray(span_view)
  else:
    span_buf = np.require(span_view, dtype=dt, requirements=["A", "C"])
  for dc in dcs:
    off = (dc.original.ctypes.data - min_ptr) // stride
    view = span_buf[off : off + dc.original.shape[0]]
    if not dc.original.flags.writeable:
      view = view.view()
      view.setflags(write=False)
    dc._materialized = view
  return id(span_buf)


def _disjoint_arrays(values):
  """Prove pairwise disjoint byte extents in both host and native device memory."""
  host_ranges = []
  device_ranges = []
  deferred: list[_DeferredCopy] = []
  host_ndarrays: list[np.ndarray] = []
  for value in values:
    if isinstance(value, _DeferredCopy):
      if not value.size:
        continue
      for prev in deferred:
        if _deferred_copies_may_overlap(prev, value):
          return False
      for arr in host_ndarrays:
        if _arrays_may_overlap(value.original, arr):
          return False
      deferred.append(value)
    elif isinstance(value, DeviceArray):
      if not value.nbytes:
        continue
      if value._host is not None and value._host.size:
        for prev_dc in deferred:
          if _arrays_may_overlap(prev_dc.original, value._host):
            return False
        host_ndarrays.append(value._host)
      host_ranges.append((value._addr, value._addr + value.nbytes))
      buf = value._dev_buf
      if buf is not None:
        if isinstance(buf, NativeDeviceBuffer):
          ptr = buf.ptr
        elif isinstance(buf, np.ndarray):
          ptr = buf.ctypes.data
        else:
          ptr = getattr(getattr(buf, "data", None), "ptr", None)
        if ptr is None:
          return False
        device_ranges.append((ptr, ptr + value.nbytes))
    elif isinstance(value, np.ndarray) and value.size:
      for prev_dc in deferred:
        if _arrays_may_overlap(prev_dc.original, value):
          return False
      host_ndarrays.append(value)
      if value.flags.c_contiguous:
        start = value.ctypes.data
        host_ranges.append((start, start + value.nbytes))
      else:
        host_ranges.append(_byte_bounds(value))
  for ranges in (host_ranges, device_ranges):
    ranges.sort()
    if any(end > start for (_, end), (start, _) in zip(ranges, ranges[1:])):
      return False
  return True


class Specialization:
  """One compiled version of a function for specific argument types."""

  def __init__(self, name: str, keys, elaborated: Elaborated, module, backend: Backend, type_key, *, raw_keys=None):
    self.name = name
    self.keys = keys
    self._raw_keys = keys if raw_keys is None else raw_keys
    self.type_key = type_key
    self._elaborated: Elaborated | None = elaborated
    self.module = module
    self.backend = backend
    self.result_spec = elaborated.result_spec
    self.implicits = elaborated.implicits
    self.input_mask: InputMask | None = elaborated.input_mask
    self._function = elaborated.function
    self._lazy_compile_ctx: tuple | None = None
    self._writes_unknown: bool = bool(elaborated.writes_unknown)
    self._order_guards: tuple = tuple(elaborated.function.order_guards)
    self._has_disjoint_params: bool = bool(elaborated.function.disjoint_params)
    self._disjoint_param_indices: tuple[int, ...] = tuple(
      i for i, p in enumerate(elaborated.function.params) if isinstance(p, ArrayParam) and p.disjoint
    )
    self.dim_guards = coalesce_dim_guards(elaborated.function.dim_guards)
    if elaborated.writes_unknown:
      for p in self._function.params:
        if isinstance(p, ArrayParam):
          p.writes = True
    self.plan = module.params_plan
    self.live_fields: LiveFieldsInfo = analyze_live_fields(self._function)
    self._has_writes = any(entry[-1].writes for entry in self.plan if entry[0] != "s")
    self._io_type = ctypes.c_int64 * module.n_io
    self._fo_type = ctypes.c_double * module.n_fo
    self._eo_type = ctypes.c_int64 * 5
    self._fast_args_fn = None
    self._fast_decode_fn = None
    self._fast_decode_compiled = False
    self.alias_sensitive = False
    self.torch_cuda = False
    self._algebra_source = None
    self._algebra_cache = None
    self._algebraic_signature = None
    self._fast_math = bool(config.fast_math)
    self._footprint_cache = None

  @classmethod
  def _from_disk(
    cls,
    *,
    name: str,
    keys,
    type_key,
    module,
    backend: Backend,
    result_spec,
    implicits: list,
    dim_guards: tuple,
    order_guards: tuple,
    live_fields: LiveFieldsInfo,
    alias_sensitive: bool,
    has_disjoint_params: bool,
    disjoint_param_indices: tuple[int, ...],
    writes_unknown: bool,
    torch_cuda: bool,
    fast_math: bool,
    lazy_compile_ctx: tuple,
    algebra_source: tuple,
    input_mask: InputMask | None = None,
    raw_keys=None,
  ) -> Specialization:
    """Construct a ready-to-execute `Specialization` from disk without running frontend IR passes."""
    spec = object.__new__(cls)
    spec.name = name
    spec.keys = keys
    spec._raw_keys = keys if raw_keys is None else raw_keys
    spec.type_key = type_key
    spec._elaborated = None
    spec._function = None
    spec._lazy_compile_ctx = lazy_compile_ctx
    spec.module = module
    spec.backend = backend
    spec.result_spec = result_spec
    spec.implicits = implicits
    spec.input_mask = input_mask
    spec.dim_guards = dim_guards
    spec._order_guards = order_guards
    spec._has_disjoint_params = has_disjoint_params
    spec._disjoint_param_indices = disjoint_param_indices
    spec._writes_unknown = writes_unknown
    spec.plan = module.params_plan
    spec.live_fields = live_fields
    spec._has_writes = any(entry[-1].writes for entry in spec.plan if entry[0] != "s")
    spec._io_type = ctypes.c_int64 * module.n_io
    spec._fo_type = ctypes.c_double * module.n_fo
    spec._eo_type = ctypes.c_int64 * 5
    spec._fast_args_fn = None
    spec._fast_decode_fn = None
    spec._fast_decode_compiled = False
    spec.alias_sensitive = alias_sensitive
    spec.torch_cuda = torch_cuda
    spec._algebra_source = algebra_source
    spec._algebra_cache = None
    spec._algebraic_signature = None
    spec._fast_math = fast_math
    spec._footprint_cache = None
    return spec

  def _materialize_ir(self) -> None:
    """Lazily re-elaborate and run the middle-end pipeline when introspection is requested."""
    if self._function is not None and self._elaborated is not None:
      return
    with _compile_lock:
      if self._function is not None and self._elaborated is not None:
        return
      ctx = self._lazy_compile_ctx
      if ctx is None:
        raise InternalError(f"specialization {self.name!r} has no IR or lazy compilation context")
      fn, names, options, leaf_shapes, static = ctx[:5]
      elab_keys = ctx[5] if len(ctx) > 5 else self._raw_keys
      aim = self.input_mask is not None
      from dataclasses import replace as _dc_replace

      from .transforms import pipeline

      opts = _dc_replace(options, disjoint_inputs=self._has_disjoint_params)
      state = ElabState(static_leaves=set(static))
      while True:
        try:
          elab = Elaborator(fn, (names, *elab_keys), state, opts, leaf_shapes=leaf_shapes, allow_input_mask=aim).run()
          break
        except Restart:
          state.restarts += 1
          if state.restarts > MAX_RESTARTS:
            raise InternalError(
              f"type inference for {fn.__name__} did not converge after {MAX_RESTARTS} attempts"
            ) from None

      def _fmt_operators(f=fn, arg_k=(names, *elab_keys), st=state, op=opts, ls=leaf_shapes, mask_ok=aim):
        st_copy = ElabState(
          eager=set(st.eager),
          strict=set(st.strict),
          synthetic_origins=set(st.synthetic_origins),
          keep=list(st.keep),
          hints=dict(st.hints),
          static_leaves=set(st.static_leaves),
          static_implicit=set(st.static_implicit),
          tokens=dict(st.tokens),
        )
        while True:
          try:
            return fmt_function(
              Elaborator(f, arg_k, st_copy, op, leaf_shapes=ls, allow_input_mask=mask_ok).run().function
            )
          except Restart:
            st_copy.restarts += 1
            if st_copy.restarts > MAX_RESTARTS:
              raise InternalError(
                f"type inference for {f.__name__} did not converge after {MAX_RESTARTS} attempts"
              ) from None

      elab._operators_thunk = _fmt_operators
      pipeline.run(elab.function, opts, None)
      if elab.writes_unknown:
        for p in elab.function.params:
          if isinstance(p, ArrayParam):
            p.writes = True
      self._elaborated = elab
      self._function = elab.function

  @property
  def elaborated(self) -> Elaborated:
    if self._elaborated is None:
      self._materialize_ir()
    return self._elaborated  # type: ignore[return-value]

  @elaborated.setter
  def elaborated(self, value: Elaborated) -> None:
    self._elaborated = value

  @property
  def function(self):
    if self._function is None:
      self._materialize_ir()
    return self._function

  @function.setter
  def function(self, value) -> None:
    self._function = value

  # ---- introspection ---------------------------------------------------------

  @property
  def ir(self) -> str:
    """The typed loop IR of this specialization (after every pass), as text."""
    return fmt_function(self.function)

  @property
  def operators(self) -> str:
    """The function as the frontend produced it: array operators (map, reduce)
    over index spaces, before the passes of `parakeet.transforms.pipeline`."""
    ops_text = self.elaborated.operators
    if ops_text is None:
      thunk = self.elaborated._operators_thunk
      ops_text = thunk() if thunk is not None else fmt_function(self.function)
      self.elaborated.operators = ops_text
      self.elaborated._operators_thunk = None
    return ops_text

  @property
  def algebra(self):
    """Inferred algebraic properties and `AlgebraicGraph` for this specialization.

    Inferred lazily for the specialized argument types, ranks, and layouts
    (matching `parakeet.inspect_algebraic_properties`) and cached on this
    `Specialization`.
    """
    if self._algebra_cache is None:
      from .transforms.algebraic_properties import _inspect_lock, summarize_function_ir

      if self._algebra_source is not None:
        fn, names, options, leaf_shapes = self._algebra_source
        elab_keys = self._raw_keys
        with _inspect_lock:
          state = ElabState()
          while True:
            try:
              elab = Elaborator(
                fn, (names, *elab_keys), state, options, leaf_shapes=leaf_shapes, allow_input_mask=False
              ).run()
              break
            except Restart:
              state.restarts += 1
              if state.restarts > MAX_RESTARTS:
                raise
        op_fn = elab.function
        result_spec = elab.result_spec
        alg_arg_keys = elab_keys[0]
      else:
        names = tuple(f"arg{i}" for i in range(len(self.keys[0])))
        op_fn = self.function
        result_spec = self.result_spec
        alg_arg_keys = self.keys[0]
      self._algebra_cache = summarize_function_ir(op_fn, names, alg_arg_keys, result_spec)
    return self._algebra_cache

  @property
  def algebraic_signature(self):
    """Post-specialization algebraic type signature for this compiled `Specialization`.

    Lazily inferred on first access (zero compile-time overhead during compilation) and cached.
    Reports qualified exactness, caveats, monoid classification, identity/absorbing elements,
    sign/monotonicity/homomorphisms for scalar functions, and per-operator algebraic profiles
    for array kernels.
    """
    if self._algebraic_signature is None:
      from .transforms.algebraic_properties import analyze_function_algebraic_signature

      arg_types = tuple(sig.describe(k) for k in self.keys[0])
      self._algebraic_signature = analyze_function_algebraic_signature(
        self.function,
        arg_types=arg_types,
        result_spec=self.result_spec,
        fast_math=self._fast_math,
        op_folds=getattr(self.function, "_op_folds", None),
        display_name=self.name,
      )
    return self._algebraic_signature

  @property
  def footprint(self):
    """Estimated peak live memory footprint (inputs + intermediates) for this specialization.

    Computed lazily via `parakeet.transforms.memory_budget.estimate_peak_footprint`
    using the specialization's sampled dimensions and cached on this
    `Specialization`.
    """
    if self._footprint_cache is None:
      from .transforms.memory_budget import estimate_peak_footprint

      self._footprint_cache = estimate_peak_footprint(self.function)
    return self._footprint_cache

  @property
  def source(self) -> str:
    """The generated C source."""
    return self.module.source

  @property
  def kernels(self) -> list[str]:
    """Source of every device kernel (empty for CPU backends)."""
    dev = self.module.device
    return [] if dev is None else dev.kernel_sources()

  @property
  def signature(self) -> str:
    args = ", ".join(sig.describe(k) for k in self.keys[0])
    return f"{self.name}({args})"

  def __repr__(self) -> str:
    return f"<Specialization {self.signature} [{self.backend.name}]>"

  # ---- calling ---------------------------------------------------------------

  def run(self, leaves: list):
    if self._has_disjoint_params and not _disjoint_arrays([leaves[i] for i in self._disjoint_param_indices]):
      raise ValueError("specialization requires disjoint input buffers")
    return self._run(leaves)

  def _arguments(self, leaves, scalar_slots=None):
    dev = self.backend._device
    host_params = getattr(self.module, "host_param_indices", frozenset())
    ia: list[int] = self.backend.header()
    fa: list[float] = []
    arrays: list[Any] = []
    input_das: list[DeviceArray | None] = []
    pinned: list[tuple[DeviceArray, bool]] = []
    keep_on_device = False
    for index, (entry, v) in enumerate(zip(self.plan, leaves, strict=True)):
      if entry[0] == "s":
        kind = entry[1].kind
        if scalar_slots is not None:
          scalar_slots[index] = (kind, len(fa) if kind == "f" else len(ia))
        if kind == "f":
          fa.append(float(v))
        elif kind == "b":
          ia.append(1 if v else 0)
        else:
          iv = int(v)
          ia.append(iv - _U64 if iv >= _I63 else iv)
      else:
        _, elt, rank, stride_axes, param = entry
        da: DeviceArray | None = None
        if isinstance(v, DeviceArray):
          if dev is not None and v._device is dev:
            da = v
            keep_on_device = True
            pinned.append((da, param.writes))
            arr = da.sync_host() if index in host_params else da
          else:
            arr = v.sync_host()
        else:
          arr = v
        if param.writes:
          writeable = da._writeable if da is not None else arr.flags.writeable
          if not writeable:
            raise ValueError("assignment destination is read-only")
        arrays.append(arr)
        input_das.append(da)
        ptr = da._addr if da is not None else arr.ctypes.data
        if stride_axes is not None:
          if da is not None and (da._host_buf is None or getattr(da, "__parakeet_cuda_buffer__", False)):
            low, high = ptr, ptr + da._nbytes
          else:
            low, high = _byte_bounds(da._host if da is not None else arr)
          itemsize = elt.itemsize
          ia += [low, high - low, (ptr - low) // itemsize, *arr.shape]
          ia += [arr.strides[ax] // itemsize for ax in stride_axes]
        else:
          ia += [ptr, arr.nbytes, 0, *arr.shape]
    return (
      (ctypes.c_int64 * len(ia))(*ia),
      (ctypes.c_double * (len(fa) or 1))(*fa),
      arrays,
      input_das,
      pinned,
      keep_on_device,
    )

  def _compile_fast_arguments(self):
    """Compile a flat straight-line `_arguments(leaves)` marshaler for `self.plan`."""
    ia_off = len(self.backend.header())
    fa_off = 0
    ns: dict[str, Any] = {
      "_DeviceArray": DeviceArray,
      "_dev": self.backend._device,
      "_header": self.backend.header,
      "_byte_bounds": _byte_bounds,
      "_I63": _I63,
      "_U64": _U64,
      "_ValueError": ValueError,
      "_type": type,
      "_isinstance": isinstance,
      "_int": int,
      "_float": float,
    }
    lines: list[str] = [
      "def _fast_args(leaves):",
      "  hdr = _header()",
      "  ia = _ia_type()",
      "  fa = _fa_type()",
    ]
    for hi in range(ia_off):
      lines.append(f"  ia[{hi}] = hdr[{hi}]")
    lines.append("  pinned = []")
    lines.append("  keep_on_device = False")
    n_leaves = len(self.plan)
    if n_leaves == 1:
      lines.append("  (lv0,) = leaves")
    elif n_leaves > 1:
      lines.append(f"  ({', '.join(f'lv{k}' for k in range(n_leaves))},) = leaves")
    arr_names: list[str] = []
    da_names: list[str] = []
    host_params = getattr(self.module, "host_param_indices", frozenset())
    for k, entry in enumerate(self.plan):
      lv = f"lv{k}"
      if entry[0] == "s":
        kind = entry[1].kind
        if kind == "f":
          lines.append(f"  fa[{fa_off}] = _float({lv})")
          fa_off += 1
        elif kind == "b":
          lines.append(f"  ia[{ia_off}] = 1 if {lv} else 0")
          ia_off += 1
        else:
          lines.append(f"  _iv = _int({lv})")
          lines.append(f"  ia[{ia_off}] = _iv - _U64 if _iv >= _I63 else _iv")
          ia_off += 1
      else:
        _, elt, rank, stride_axes, param = entry
        an = f"a{k}"
        dn = f"d{k}"
        arr_names.append(an)
        da_names.append(dn)
        writes_lit = "True" if param.writes else "False"
        need_host = k in host_params
        lines.append(f"  if _type({lv}) is _DeviceArray or _isinstance({lv}, _DeviceArray):")
        lines.append(f"    if _dev is not None and {lv}._device is _dev:")
        lines.append(f"      {dn} = {lv}")
        lines.append("      keep_on_device = True")
        lines.append(f"      pinned.append(({lv}, {writes_lit}))")
        if need_host:
          lines.append(f"      {an} = {lv}.sync_host()")
        else:
          lines.append(f"      {an} = {lv}")
        lines.append(f"      _ptr = {lv}._addr")
        lines.append(f"      _nb = {lv}._nbytes")
        lines.append("    else:")
        lines.append(f"      {dn} = None")
        lines.append(f"      {an} = {lv}.sync_host()")
        lines.append(f"      _ptr = {an}.ctypes.data")
        lines.append(f"      _nb = {an}.nbytes")
        lines.append("  else:")
        lines.append(f"    {dn} = None")
        lines.append(f"    {an} = {lv}")
        lines.append(f"    _ptr = {an}.ctypes.data")
        lines.append(f"    _nb = {an}.nbytes")
        if param.writes:
          lines.append(f"  if not ({dn}._writeable if {dn} is not None else {an}.flags.writeable):")
          lines.append("    raise _ValueError('assignment destination is read-only')")
        if stride_axes is None:
          lines.append(f"  ia[{ia_off}] = _ptr")
          lines.append(f"  ia[{ia_off + 1}] = _nb")
          lines.append(f"  ia[{ia_off + 2}] = 0")
          if rank > 0:
            lines.append(f"  _sh = {an}.shape")
            for ax in range(rank):
              lines.append(f"  ia[{ia_off + 3 + ax}] = _sh[{ax}]")
          ia_off += 3 + rank
        else:
          itemsize = elt.itemsize
          lines.append(
            f"  if {dn} is not None and ({dn}._host_buf is None or getattr({dn}, '__parakeet_cuda_buffer__', False)):"
          )
          lines.append(f"    _lo = _ptr; _hi = _ptr + {dn}._nbytes")
          lines.append("  else:")
          lines.append(f"    _lo, _hi = _byte_bounds({dn}._host if {dn} is not None else {an})")
          lines.append(f"  ia[{ia_off}] = _lo")
          lines.append(f"  ia[{ia_off + 1}] = _hi - _lo")
          lines.append(f"  ia[{ia_off + 2}] = (_ptr - _lo) // {itemsize}")
          if rank > 0:
            lines.append(f"  _sh = {an}.shape")
            for ax in range(rank):
              lines.append(f"  ia[{ia_off + 3 + ax}] = _sh[{ax}]")
          lines.append(f"  _st = {an}.strides")
          for si, ax in enumerate(stride_axes):
            lines.append(f"  ia[{ia_off + 3 + rank + si}] = _st[{ax}] // {itemsize}")
          ia_off += 3 + rank + len(stride_axes)
    lines.append(f"  return ia, fa, [{', '.join(arr_names)}], [{', '.join(da_names)}], pinned, keep_on_device")
    ns["_ia_type"] = ctypes.c_int64 * ia_off
    ns["_fa_type"] = ctypes.c_double * (fa_off or 1)
    exec("\n".join(lines), ns)  # noqa: S102
    return ns["_fast_args"]

  def _run(self, leaves):
    fn = self._fast_args_fn
    if fn is None:
      fn = self._compile_fast_arguments()
      self._fast_args_fn = fn
    return self._invoke(*fn(leaves))

  def _invoke(self, *prepared):
    if self.torch_cuda:
      global _TORCH_STREAM_FNS
      fns = _TORCH_STREAM_FNS
      if fns is None:
        from .torch import torch_stream, torch_stream_active

        fns = _TORCH_STREAM_FNS = (torch_stream, torch_stream_active)
      if not fns[1]():
        with fns[0]():
          return self._launch(*prepared)
    return self._launch(*prepared)

  def _launch(self, ia_c, fa_c, arrays, input_das, pinned, keep_on_device):
    mod = self.module
    backend = self.backend
    dev = backend._device
    ia_c[5] = _next_rng_key()
    if pinned:
      # Inputs already live on the GPU: mark device state live so any CPU
      # fallback syncs dirty external buffers before host reads/writes, and keep
      # small GPU-eligible loops resident instead of bouncing over PCIe.
      # Bit 1 (2) signals that PARAKEET_DEV_ONLY outputs can be promoted directly
      # to lazy DeviceArrays without allocating host buffers.
      ia_c[4] = 1
      dev_out_ok = 2 if (dev is not None and backend.device_kind == "cuda") else 0
      ia_c[10] = 1 | dev_out_ok
    io = self._io_type()
    fo = self._fo_type()
    eo = self._eo_type()
    ia_slots = mod.ctrl_ia_slots
    fa_slots = mod.ctrl_fa_slots
    if ia_slots or fa_slots:
      ctrl_scalars = (
        *(ia_c[i] for i in ia_slots),
        *(struct.pack("<d", fa_c[i]) for i in fa_slots),
      )
    else:
      ctrl_scalars = ()
    token = backend.begin_call(self, arrays, pinned, ctrl_scalars)
    decoded = None
    fast_dec = self._fast_decode_fn
    if not self._fast_decode_compiled:
      fast_dec = self._compile_fast_decode()
      self._fast_decode_fn = fast_dec
      self._fast_decode_compiled = True
    finish_fn = mod.finish
    finished = False
    status = -1
    try:
      status = mod.entry(ia_c, fa_c, io, fo, eo)
      if status == 0 and keep_on_device and dev is not None and token is not None and token.pending is None:
        # Promote GPU-resident outputs to DeviceArray BEFORE end_call flushes the device cache.
        # When parakeet_finish exists, overlap array decoding behind GPU execution and run
        # finish_fn right before reading deferred scalar results.
        if fast_dec is not None:
          if finish_fn is not None:

            def _run_finish():
              nonlocal finished
              finished = True
              finish_fn(ia_c, io, fo)

            decoded = fast_dec(io, fo, arrays, dev, input_das, _run_finish)
          else:
            decoded = fast_dec(io, fo, arrays, dev, input_das, None)
        else:
          if finish_fn is not None:
            finished = True
            finish_fn(ia_c, io, fo)
          decoded = self._decode(
            self.result_spec, iter(mod.results_plan), io, fo, arrays, promote_dev=dev, input_das=input_das
          )
    finally:
      if status == 0 and finish_fn is not None and not finished:
        finished = True
        finish_fn(ia_c, io, fo)
      pending = backend.end_call(token)
    if pending is not None:
      raise pending
    if status:
      raise self._error(eo)
    if decoded is not None:
      return decoded
    if fast_dec is not None:
      return fast_dec(io, fo, arrays, None, None, None)
    results = iter(mod.results_plan)
    return self._decode(self.result_spec, results, io, fo, arrays)

  def _error(self, eo) -> BaseException:
    from .backends.device import decode_runtime_error

    return decode_runtime_error(self.name, self.module.errors, eo)

  def _compile_fast_decode(self):
    """Compile a flat straight-line output decoder for `self.result_spec`."""
    import types as pytypes

    from .syntax.records import Record

    results_iter = iter(self.module.results_plan)
    ns: dict[str, Any] = {
      "_decode_arr": _decode_array_leaf,
      "_scalar": _scalar,
      "_decref": self.module.decref,
      "_obj_new": object.__new__,
      "_obj_setattr": object.__setattr__,
      "_tup_new": tuple.__new__,
      "_SN": pytypes.SimpleNamespace,
    }
    pre_lines: list[str] = []
    post_lines: list[str] = []
    counter = [0]

    def fresh(prefix: str) -> str:
      counter[0] += 1
      return f"{prefix}{counter[0]}"

    def emit(spec) -> tuple[str, bool] | None:
      tag = spec[0]
      if tag == "s":
        _, t, pos = next(results_iter)
        v = fresh("s")
        if t.weak:
          if t.kind == "b":
            post_lines.append(f"  {v} = bool(io[{pos}])")
          elif t.kind == "f":
            post_lines.append(f"  {v} = float(fo[{pos}])")
          else:
            post_lines.append(f"  {v} = int(io[{pos}])")
        else:
          tn = fresh("_t")
          ns[tn] = t
          arr_s = "fo" if t.kind == "f" else "io"
          post_lines.append(f"  {v} = _scalar({tn}, {arr_s}[{pos}])")
        return v, True
      if tag == "a":
        _, elt, rank, pos = next(results_iter)
        force_ro = bool(len(spec) > 3 and spec[3])
        v = fresh("a")
        dtn = fresh("_dt")
        ns[dtn] = elt.dtype
        isz = elt.itemsize
        tstr = elt.dtype.str
        if rank == 0:
          sh_s = "()"
          st_s = "()"
        elif rank == 1:
          sh_s = f"(io[{pos + 4}],)"
          st_s = f"(io[{pos + 5}] * {isz},)"
        else:
          sh_s = f"({', '.join(f'io[{pos + 4 + i}]' for i in range(rank))})"
          st_s = f"({', '.join(f'io[{pos + 4 + rank + i}] * {isz}' for i in range(rank))})"
        ro_arg = ", True" if force_ro else ""
        pre_lines.append(
          f"  {v} = _decode_arr({dtn}, {tstr!r}, {isz}, {sh_s}, {st_s}, io[{pos}], io[{pos + 1}], io[{pos + 2}], io[{pos + 3}], arrays, promote_dev, input_das, _decref{ro_arg})"
        )
        return v, False
      if tag == "n":
        return "None", False
      if tag == "static":
        vn = fresh("_st")
        ns[vn] = spec[1]
        return vn, False
      if tag == "t":
        items: list[str] = []
        uses_sc = False
        for sub in spec[1:]:
          res = emit(sub)
          if res is None:
            return None
          item, sc = res
          items.append(item)
          uses_sc = uses_sc or sc
        v = fresh("t")
        tgt = post_lines if uses_sc else pre_lines
        if len(items) == 1:
          tgt.append(f"  {v} = ({items[0]},)")
        else:
          tgt.append(f"  {v} = ({', '.join(items)})")
        return v, uses_sc
      if tag == "rec":
        rec = spec[1]
        if type(rec) is RecordArrayRecord:
          sub = spec[2]
          if sub[0] != "t" or len(sub) - 1 != len(rec.names):
            return None
          vals = []
          uses_sc = False
          for s in sub[1:]:
            res = emit(s)
            if res is None:
              return None
            val, sc = res
            vals.append(val)
            uses_sc = uses_sc or sc
          from .record_array import RecordArray

          ns["_RecordArray"] = RecordArray
          cn = fresh("_c")
          ns[cn] = rec.cls
          dn = fresh("_rdt")
          ns[dn] = rec.dtype
          v = fresh("ra")
          tgt = post_lines if uses_sc else pre_lines
          pairs = ", ".join(f"{name!r}: {val}" for name, val in zip(rec.names, vals, strict=True))
          sh_expr = f"tuple(int(_d) for _d in {vals[0]}.shape[:{rec.rank}])" if vals else "()"
          tgt.append(f"  {v} = _RecordArray({cn}, {{{pairs}}}, shape={sh_expr}, dtype={dn}, _validate=False)")
          return v, uses_sc
        if type(rec) is not Record:
          return None
        sub = spec[2]
        if sub[0] != "t" or len(sub) - 1 != len(rec.names):
          return None
        vals: list[str] = []
        uses_sc = False
        for s in sub[1:]:
          res = emit(s)
          if res is None:
            return None
          val, sc = res
          vals.append(val)
          uses_sc = uses_sc or sc
        v = fresh("r")
        tgt = post_lines if uses_sc else pre_lines
        cls = rec.cls
        unwrap = getattr(cls, "__parakeet_result__", None)
        if cls is dict:
          pairs = ", ".join(f"{name!r}: {val}" for name, val in zip(rec.names, vals, strict=True))
          tgt.append(f"  {v} = {{{pairs}}}")
        elif cls is pytypes.SimpleNamespace:
          if all(name.isidentifier() and not keyword.iskeyword(name) for name in rec.names):
            pairs = ", ".join(f"{name}={val}" for name, val in zip(rec.names, vals, strict=True))
            tgt.append(f"  {v} = _SN({pairs})")
          else:
            pairs = ", ".join(f"{name!r}: {val}" for name, val in zip(rec.names, vals, strict=True))
            tgt.append(f"  {v} = _SN(**{{{pairs}}})")
        elif issubclass(cls, tuple):
          cn = fresh("_c")
          ns[cn] = cls
          tup_s = f"({vals[0]},)" if len(vals) == 1 else f"({', '.join(vals)})"
          tgt.append(f"  {v} = _tup_new({cn}, {tup_s})")
        else:
          cn = fresh("_c")
          ns[cn] = cls
          tgt.append(f"  {v} = _obj_new({cn})")
          for name, val in zip(rec.names, vals, strict=True):
            tgt.append(f"  _obj_setattr({v}, {name!r}, {val})")
        if unwrap is not None:
          un = fresh("_u")
          ns[un] = unwrap
          tgt.append(f"  {v} = {un}({v})")
        return v, uses_sc
      return None

    root_res = emit(self.result_spec)
    if root_res is None:
      return None
    root, _ = root_res
    lines: list[str] = ["def _fast_decode(io, fo, arrays, promote_dev, input_das, _finish=None):"]
    lines.extend(pre_lines)
    if post_lines:
      lines.append("  if _finish is not None:")
      lines.append("    _finish()")
      lines.extend(post_lines)
    else:
      lines.append("  if _finish is not None:")
      lines.append("    _finish()")
    lines.append(f"  return {root}")
    exec("\n".join(lines), ns)  # noqa: S102
    return ns["_fast_decode"]

  def _decode(self, spec, results, io, fo, arrays, promote_dev=None, input_das=None):
    tag = spec[0]
    if tag == "s":
      _, t, pos = next(results)
      return _scalar(t, fo[pos] if t.kind == "f" else io[pos])
    if tag == "a":
      _, elt, rank, pos = next(results)
      kind, ref, data, offset = io[pos], io[pos + 1], io[pos + 2], io[pos + 3]
      shape = tuple(io[pos + 4 : pos + 4 + rank])
      itemsize = elt.itemsize
      strides = tuple(s * itemsize for s in io[pos + 4 + rank : pos + 4 + 2 * rank])
      return _decode_array_leaf(
        elt.dtype,
        elt.dtype.str,
        itemsize,
        shape,
        strides,
        kind,
        ref,
        data,
        offset,
        arrays,
        promote_dev,
        input_das,
        self.module.decref,
        bool(len(spec) > 3 and spec[3]),
      )
    if tag == "byte_rows":
      ids, arena, offsets = (
        np.asarray(a) for a in self._decode(spec[1], results, io, fo, arrays, promote_dev, input_das)
      )
      return [arena[offsets[i] : offsets[i + 1]].tobytes() for i in ids]
    if tag == "sorted_rows":
      cols = self._decode(spec[2], results, io, fo, arrays, promote_dev, input_das)
      cols = tuple(np.asarray(c) for c in cols)
      return list(zip(*cols, strict=True)) if spec[1] else list(cols[0])
    if tag == "local_dict":
      ks, vs = self._decode(spec[1], results, io, fo, arrays, promote_dev, input_das)
      ks_seq = ks if isinstance(ks, list) else np.asarray(ks).tolist()
      vs_seq = np.asarray(vs).tolist()
      return dict(zip(ks_seq, vs_seq, strict=True))
    if tag == "rec":
      record = spec[1].build(self._decode(spec[2], results, io, fo, arrays, promote_dev, input_das))
      unwrap = getattr(type(record), "__parakeet_result__", None)
      return record if unwrap is None else unwrap(record)
    if tag == "t":
      return tuple(self._decode(s, results, io, fo, arrays, promote_dev, input_das) for s in spec[1:])
    if tag == "n":
      return None
    if tag == "static":
      return spec[1]
    if tag == "r":
      parts = [io[next(results)[2]] for _ in range(3)]
      return range(*parts)
    raise InternalError(f"unknown result spec {spec!r}")


def _decode_array_leaf(
  dtype,
  typestr,
  itemsize,
  shape,
  strides,
  kind,
  ref,
  data,
  offset,
  arrays,
  promote_dev,
  input_das,
  decref,
  force_readonly=False,
):
  if kind == 2:
    # Zero-host-alloc PARAKEET_DEV_ONLY GPU output: free the 32-byte header immediately
    # and promote the native GPU buffer directly to a lazy DeviceArray.
    decref(ref)
    uaddr = (data & 0xFFFFFFFFFFFFFFFF) + offset * itemsize
    nbytes = itemsize
    for d in shape:
      nbytes *= d
    if promote_dev is not None:
      return promote_dev._promote_dev_only(uaddr, shape, strides, dtype, nbytes)
    return np.empty(shape, dtype=dtype)
  addr = data + offset * itemsize
  readonly = force_readonly
  if kind == 1:
    in_da = input_das[ref] if input_das is not None else None
    if in_da is not None:
      if not force_readonly and in_da._addr == addr and in_da._shape == shape and in_da._strides == strides:
        return in_da if promote_dev is not None else in_da.sync_host()
      if promote_dev is not None and hasattr(in_da, "view_meta"):
        return in_da.view_meta(addr, shape, strides, dtype)
      keep = in_da.sync_host()
    else:
      keep = arrays[ref]
      if not force_readonly and keep.ctypes.data == addr and keep.shape == shape and keep.strides == strides:
        return keep
    readonly = force_readonly or (not keep.flags.writeable)
    mem = _Memory(
      {"data": (addr, readonly), "shape": shape, "strides": strides, "typestr": typestr, "version": 3},
      keep,
    )
  else:
    mem = _Memory(
      {"data": (addr, readonly), "shape": shape, "strides": strides, "typestr": typestr, "version": 3},
      None,
      decref,
      ref,
    )
  arr = np.asarray(mem)
  if arr.dtype != dtype:
    arr = arr.view(dtype)
  if promote_dev is not None:
    if kind == 1 and input_das is not None and hasattr(input_das[ref], "view"):
      return input_das[ref].view(arr)
    pfast = getattr(promote_dev, "_promote_fast", None)
    return pfast(arr, addr) if pfast is not None else promote_dev.promote(arr)
  return arr


def _scalar(t: ScalarType, raw):
  if t.weak:
    if t.kind == "b":
      return bool(raw)
    return float(raw) if t.kind == "f" else int(raw)
  if t.kind == "u" and raw < 0:
    raw += _U64
  if t.kind == "b":
    return np.bool_(raw != 0)
  return t.dtype.type(raw)


# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------


class Backend:
  """How compiled code is executed: a threading runtime plus maybe a device."""

  def __init__(self, name: str, parallel: bool, threads: str | None, device_kind: str | None = None):
    self.name = name
    self.parallel = parallel
    self.thread_mode = threads
    self.device_kind = device_kind
    self._runtime = None
    self._device = None

  def runtime(self):
    if self._runtime is None:
      from .backends import toolchain

      if not self.parallel:
        self._runtime = toolchain.thread_runtime("serial")
      elif self.thread_mode is None:
        self._runtime = toolchain.best_thread_runtime()
      else:
        self._runtime = toolchain.thread_runtime(self.thread_mode)
    return self._runtime

  def device(self):
    if self.device_kind is None:
      return None
    if self.device_kind == "cuda" and self._device is not None:
      import os

      sim = os.environ.get("PARAKEET_CUDA_SIMULATE", "").strip().lower() not in ("", "0", "false", "no")
      if getattr(self._device, "_from_env_sim", False) and getattr(self._device, "simulated", False) != sim:
        self._device = None
    if self._device is None:
      try:
        if self.device_kind == "metal":
          from .backends import metal

          self._device = metal.MetalDevice.get()
        else:
          from .backends import cuda

          self._device = cuda.CudaDevice.get()
      except ImportError as e:
        raise BackendUnavailable(f"the {self.device_kind} backend could not be loaded: {e}") from e
    return self._device

  def cache_key(self) -> tuple:
    cuda_mma_mode = None
    cuda_mk_mode = None
    if self.device_kind == "cuda":
      from .backends.gpu_megakernel import cuda_megakernel_mode
      from .backends.kernel_lower_tiled import cuda_modern_mma_mode

      cuda_mma_mode = cuda_modern_mma_mode()
      cuda_mk_mode = cuda_megakernel_mode()
    return (
      self.parallel,
      self.device_kind,
      config.cuda_compiler if self.device_kind == "cuda" else None,
      bool(config.blas and config.vendor_libs) if self.device_kind == "cuda" else None,
      cuda_mma_mode,
      cuda_mk_mode,
    )

  def header(self) -> list[int]:
    rt = self.runtime()
    nthreads = config.num_threads if self.parallel else 1
    dev = self._device
    prof = getattr(dev, "profile", None) if dev is not None else None
    rchunks = prof.reduce_chunks(config.device_reduce_chunks) if prof is not None else config.device_reduce_chunks
    return [
            nthreads, max(1, config.parallel_grain), rt.parfor,
            0 if dev is None else dev.callback_address, config.device_threshold, 0,
            rchunks, *blas.header(), 0, blas.thread_ctrl(),
        ]  # fmt: skip

  def artifact_cache_tag(self) -> str:
    """Stable target/toolchain tag for disk-cached specializations and device binaries."""
    from .backends import toolchain

    tc_fp = toolchain.toolchain_fingerprint()
    if self.device_kind is None:
      return f"cpu_{tc_fp}"
    dev = self.device()
    if self.device_kind == "cuda":
      if getattr(dev, "simulated", False):
        cxx = getattr(getattr(dev, "driver", None), "cxx", "cxx")
        return f"cudasim_{os.path.basename(str(cxx))}_{tc_fp}"
      prof = getattr(dev, "profile", None)
      arch = prof.nvrtc_arch(accelerated=False) if (prof is not None and hasattr(prof, "nvrtc_arch")) else "sm_70"
      return f"cuda_{arch}_{config.cuda_compiler}_{tc_fp}"
    if self.device_kind == "metal":
      dname = getattr(dev, "device_name", "metal")
      return f"metal_{dname}_{tc_fp}"
    return f"{self.device_kind}_{tc_fp}"

  def device_binary_store(self):
    """Return the `DeviceBinaryStore` for GPU backends."""
    if self.device_kind is None:
      return None
    from .backends.spec_cache import DeviceBinaryStore

    if self.device_kind == "cuda":
      dev = self.device()
      tag = "cudasim" if getattr(dev, "simulated", False) else "cuda"
      return DeviceBinaryStore(tag)
    return DeviceBinaryStore(self.device_kind)

  def encode_module(self, module_or_emitter, store=None) -> tuple | None:
    """BackendArtifactCodec encoder for CPU (CModule/HostPlanModule), CUDA, and Metal."""
    from .backends.host_plan_exec import HostPlanModule
    from .backends.spec_cache import encode_c_module_payload, encode_host_plan_module_payload

    if isinstance(module_or_emitter, HostPlanModule):
      return encode_host_plan_module_payload(module_or_emitter)
    ptx_arch = None
    if self.device_kind == "cuda":
      dev = self.device()
      if getattr(dev, "simulated", False):
        ptx_arch = "sm_80"
      else:
        ptx_arch = getattr(getattr(dev, "driver", None), "_ptx_arch", None)
    return encode_c_module_payload(module_or_emitter, self.device_kind, store, ptx_arch=ptx_arch)

  def decode_module(self, payload: tuple, store, fn_meta: dict[str, Any]):
    """BackendArtifactCodec decoder reconstructing a ready-to-run module from disk."""
    from .backends.spec_cache import decode_c_module_payload, decode_host_plan_module_payload

    kind = payload[0]
    if kind == "host_plan":
      return decode_host_plan_module_payload(payload)
    return decode_c_module_payload(
      payload,
      fn_meta["bin_path"],
      fn_meta["lib"],
      store,
      lazy_source_fn=fn_meta.get("lazy_source_fn"),
      lazy_fallback_loader=fn_meta.get("lazy_fallback_loader"),
    )

  def build(self, function, profile: TargetProfile | None = None, *, output_path=None, meta_builder=None):
    dev = self.device()
    if dev is None:
      from .backends import host_plan_exec

      plan = host_plan_exec.compile_host_plan(function)
      if plan is not None and not plan.has_kernels:
        mod = host_plan_exec.build_host_plan_module(function, plan)
        if mod is not None:
          return mod

    from .backends.c import CModule

    planner = None if dev is None else dev.planner(profile)
    module = CModule(function, planner, output_path=output_path, meta_builder=meta_builder)
    if planner is not None:
      planner.report_fallbacks(function.name)
    return module

  def begin_call(self, spec: Specialization, arrays, pinned=None, ctrl_scalars=()):
    dev = self._device
    if dev is None:
      return None
    return dev.begin_call(spec, arrays, pinned, ctrl_scalars)

  def end_call(self, token):
    if token is None:
      return None
    return self._device.end_call(token)


_backends: dict[str, Backend] = {}
_backend_lock = threading.RLock()


def _backend_for_leaves(selected, leaves):
  if any(isinstance(v, DeviceArray) and getattr(v, "__parakeet_cuda_buffer__", False) for v in leaves):
    if normalize_backend(selected) not in ("auto", "cuda"):
      raise ValueError("CUDA tensor inputs require a CUDA execution backend")
    selected = "cuda"
  return get_backend(selected)


def get_backend(name: str | None = None) -> Backend:
  name = normalize_backend(name or config.backend)
  b = _backends.get(name)
  if b is not None:
    if name == "cuda":
      b.device()
    return b
  with _backend_lock:
    if name == "c":
      b = Backend("c", False, None)
    elif name in ("auto", "multicore"):
      b = Backend(name, True, None)
    elif name in ("threads", "openmp", "gcd"):
      b = Backend(name, True, name)
    elif name in ("metal", "cuda"):
      b = Backend(name, True, None, name)
    else:
      raise ValueError(f"backend {name!r} does not compile code")
    b.runtime()  # fail fast, with an explanation, if it cannot work here
    b.device()
    _backends[name] = b
  return b


def available_backends() -> dict[str, str]:
  """Which backends work on this machine, with a reason for those that do not."""
  out: dict[str, str] = {"python": "ok"}
  for name in ("c", "threads", "gcd", "openmp", "metal", "cuda"):
    try:
      get_backend(name)
      out[name] = "ok"
    except ParakeetError as e:
      out[name] = "unavailable: " + str(e).splitlines()[0]
  return out


def target_profile(backend: str | None = None) -> TargetProfile:
  """Return the queried `TargetProfile` for `backend`
  (defaults to `parakeet.config.backend`)."""
  bname = normalize_backend(backend or config.backend)
  if bname == "python":
    return TargetProfile.for_device(None, config.tile_bytes)
  b = get_backend(bname)
  return TargetProfile.for_device(
    b.device_kind,
    config.tile_bytes,
    device=b.device(),
    tensor_cores=config.tensor_cores or config.fast_math,
  )


def to_device(value, backend: str | None = None):
  """Move a NumPy array (or nested tuple of arrays, such as model parameters and
  optimizer state) onto a GPU backend as persistent `DeviceArray`s.

  When `backend` is `None`, uses `parakeet.config.backend` (or `"gpu"`
  if the current backend is a CPU backend).
  """
  bname = normalize_backend(backend or (config.backend if config.backend in ("metal", "mps", "cuda") else "gpu"))
  b = get_backend(bname)
  dev = b.device()
  if dev is None:
    raise ValueError(f"to_device() requires a GPU backend ('metal' or 'cuda'), got {bname!r}")

  def _move(x):
    if record := record_type(x):
      return record.build(map(_move, record.values(x)))
    if isinstance(x, tuple):
      return tuple(_move(e) for e in x)
    if isinstance(x, DeviceArray):
      if x._device is dev:
        x.ensure_device()
        return x
      x = x.numpy()
    if isinstance(x, np.ndarray):
      arr = x if x.flags.c_contiguous else np.ascontiguousarray(x)
      da = DeviceArray(arr, dev)
      da.ensure_device()
      return da
    return x

  return _move(value)


def to_host(value):
  """Bring a `DeviceArray` (or nested tuple of them) back to host NumPy arrays."""
  if record := record_type(value):
    return record.build(map(to_host, record.values(value)))
  if isinstance(value, tuple):
    return tuple(to_host(e) for e in value)
  if isinstance(value, DeviceArray):
    return value.numpy()
  return value


# ---------------------------------------------------------------------------
# specialization tables
# ---------------------------------------------------------------------------


class _Table:
  __slots__ = ("specs", "static", "masks", "lock")

  def __init__(self) -> None:
    self.specs: dict[tuple, list[Specialization]] = {}
    self.static: dict[tuple, frozenset[int]] = {}
    self.masks: dict[tuple, list[InputMask]] = {}
    self.lock = threading.RLock()


def _collect_value_classes(values, out: dict[tuple[str, str], type], depth: int = 4) -> None:
  """Collect `(module, qualname) -> cls` for record classes present in runtime `values`."""
  if depth <= 0:
    return
  for v in values:
    rec = record_type(v)
    if rec is not None:
      cls = rec.cls
      if cls is not dict:
        mod = getattr(cls, "__module__", "") or ""
        qn = getattr(cls, "__qualname__", cls.__name__)
        out[(mod, qn)] = cls
      if depth > 1:
        _collect_value_classes(rec.values(v), out, depth - 1)
    elif isinstance(v, tuple) and depth > 1:
      _collect_value_classes(v, out, depth - 1)


def _mask_class_keys(mask: InputMask) -> tuple:
  """Return synthetic record keys for every `RecordMask` class in `mask` so
  disk-cache fingerprinting invalidates when a masked record class changes."""
  from .syntax.records import Record

  seen: set[type] = set()
  out: list[tuple] = []

  def _walk(node):
    if isinstance(node, RecordMask):
      if node.cls not in seen:
        seen.add(node.cls)
        out.append(("rec", Record(node.cls, ()), ("t",)))
      for _, sub in node.fields:
        _walk(sub)
    elif isinstance(node, DictMask):
      for _, sub in node.fields:
        _walk(sub)
    elif isinstance(node, TupleMask):
      for sub in node.items:
        _walk(sub)

  for a in mask.args:
    _walk(a)
  return tuple(out)


_tables: dict[pytypes.CodeType, _Table] = {}
_compile_lock = threading.RLock()


def _rewrite_keys(arg_keys, cell_keys, leaves, static: frozenset[int]):
  if not static:
    return arg_keys, cell_keys
  pos = [0]
  args2 = tuple(sig.with_static_leaves(k, leaves, static, pos) for k in arg_keys)
  cells2 = tuple((n, sig.with_static_leaves(k, leaves, static, pos)) for n, k in cell_keys)
  return args2, cells2


def _passed_leaves(key, leaves: list, pos: list[int], out: list) -> None:
  """Append the leaves that are actual runtime parameters (not constants)."""
  tag = key[0]
  if tag == "s" or tag == "a":
    out.append(leaves[pos[0]])
    pos[0] += 1
  elif tag == "c":
    pos[0] += 1
  elif tag == "r":
    out.extend(leaves[pos[0] : pos[0] + 3])
    pos[0] += 3
  elif tag == "rec":
    _passed_leaves(key[2], leaves, pos, out)
  elif tag in ("t", "sl", "bm", "partial"):
    for k in key[1:]:
      _passed_leaves(k, leaves, pos, out)
  elif tag == "fn" and isinstance(key[3], tuple):
    for _, k in key[3]:
      _passed_leaves(k, leaves, pos, out)
    if len(key) > 4:
      for k in key[4]:
        _passed_leaves(k, leaves, pos, out)
      for _, k in key[5]:
        _passed_leaves(k, leaves, pos, out)


class jit:  # noqa: N801 - decorator, lower-case by convention
  """Compile a numerical Python function to native code on first call.

  Use it bare (`@jit`) or with options (`@jit(backend="metal")`).  The
  function is specialised for each distinct combination of argument types;
  every later call with the same types runs the cached native code.

  Options (all default to the corresponding `parakeet.config` setting):

  `backend`
      `"auto"`, `"c"`, `"multicore"`, `"threads"`, `"openmp"`,
      `"gcd"`, `"metal"`/`"mps"`, `"cuda"` or `"python"`.
  `bounds_check`
      Raise `IndexError` for out-of-range indices instead of crashing.
  `fusion`
      Fuse array expressions into single loops.
  `tiling`
      Tile matmul-shaped loops for cache locality.
  `shape_specialization`
      Enable or disable demand-driven shape-bucket and divisibility guards for
      this function (`False` avoids shape-dependent specializations on dynamic
      buffers).
  """

  __parakeet_decorator__ = True

  def __new__(cls, fn=None, **options):
    if fn is None:
      return functools.partial(cls, **options)
    if not isinstance(fn, pytypes.FunctionType) and any(
      base.__name__ == "Module" and base.__module__ == "torch.nn.modules.module" for base in type(fn).__mro__
    ):
      from .frontend.torch_modules import compile_module

      return compile_module(fn, **options)
    if (not isinstance(fn, pytypes.FunctionType) or fn in sig.STAGED) and not hasattr(fn, "__parakeet_fn__"):
      # a NumPy function, builtin, dtype or Parakeet library function
      return StagedFunction(fn, **options)
    return super().__new__(cls)

  def __init__(
    self,
    fn=None,
    *,
    backend: str | None = None,
    bounds_check: bool | None = None,
    fusion: bool | None = None,
    tiling: bool | None = None,
    shape_specialization: bool | None = None,
    jvp=None,
    vjp=None,
  ):
    if hasattr(fn, "__parakeet_fn__"):
      fn = fn.__parakeet_fn__
    if not isinstance(fn, pytypes.FunctionType):
      raise TypeError(
        f"@jit expects a Python function, got {type(fn).__name__}"
        + (" (use it on the underlying function of a method or partial)" if callable(fn) else "")
      )
    self.fn = fn
    self.__parakeet_fn__ = fn
    self.backend = None if backend is None else normalize_backend(backend)
    self.bounds_check = bounds_check
    self.fusion = fusion
    self.tiling = tiling
    self.shape_specialization = shape_specialization
    if jvp is not None:
      from .lib.adverbs import register_custom_jvp

      register_custom_jvp(fn, jvp, flat_args=True)
    if vjp is not None:
      from .lib.adverbs import register_custom_vjp

      register_custom_vjp(fn, vjp)
    functools.update_wrapper(self, fn)
    self._signature: inspect.Signature | None = None
    self._simple: tuple | None = None
    self._variant_cache: tuple | None = None
    self._closure_cells = fn.__closure__
    self._closure_cache: tuple | None = None
    self._mru: tuple | None = None
    self._mru_ring: list[tuple] = []
    code = fn.__code__
    self._code = code
    simple = not (code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)) and not code.co_kwonlyargcount
    self._names = code.co_varnames[: code.co_argcount] if simple else None
    varargs_simple = (
      bool(code.co_flags & inspect.CO_VARARGS)
      and not (code.co_flags & inspect.CO_VARKEYWORDS)
      and not code.co_kwonlyargcount
    )
    self._varargs_n = code.co_argcount if varargs_simple else -1
    self._varargs_names = code.co_varnames[: code.co_argcount + 1] if varargs_simple else None

  def __repr__(self) -> str:
    return f"<parakeet.jit {self.fn.__module__}.{self.fn.__qualname__}>"

  def __get__(self, obj, objtype=None):
    if obj is None:
      return self
    raise TypeError(
      f"{self.fn.__qualname__} is a @jit function used as a method; compiled functions cannot "
      "take 'self' - make it a module-level function or a @staticmethod"
    )

  # ---- argument binding ---------------------------------------------------------

  def _bind(self, args: tuple, kwargs: dict) -> tuple[tuple[str, ...], list]:
    names = self._names
    if names is not None and not kwargs:
      n_names = len(names)
      n_args = len(args)
      if n_args == n_names:
        return names, list(args)
      defs = self.fn.__defaults__
      if defs is not None:
        n_req = n_names - len(defs)
        if n_req <= n_args < n_names:
          return names, [*args, *defs[n_args - n_req :]]
    vnames = self._varargs_names
    if vnames is not None and not kwargs and len(args) >= self._varargs_n:
      n = self._varargs_n
      return (vnames, [args]) if n == 0 else (vnames, [*args[:n], args[n:]])
    if self._signature is None:
      self._signature = inspect.signature(self.fn)
    try:
      bound = self._signature.bind(*args, **kwargs)
    except TypeError as e:
      raise TypeError(f"{self.fn.__name__}() {e}") from None
    bound.apply_defaults()
    return tuple(bound.arguments), list(bound.arguments.values())

  def _options(self) -> Options:
    return Options(
      bounds_check=config.bounds_check if self.bounds_check is None else self.bounds_check,
      parallel=True,
      fusion=config.fusion if self.fusion is None else self.fusion,
      tiling=config.tiling if self.tiling is None else self.tiling,
      tile_bytes=config.tile_bytes,
      blas=bool(config.blas and config.vendor_libs),
      skip=tuple(sorted(config.skip_transforms)),
      shape_specialization=(
        config.shape_specialization if self.shape_specialization is None else self.shape_specialization
      ),
      fast_math=config.fast_math,
      verify=config.verify_analysis,
      verify_contracts=config.verify_contracts,
    )

  def _build_options(self, backend: Backend) -> Options:
    options = self._options()
    options.parallel = backend.parallel
    options.blas = options.blas and backend.device_kind is None and blas.available()
    options.target = TargetProfile.for_device(
      backend.device_kind,
      options.tile_bytes,
      device=backend.device(),
      tensor_cores=config.tensor_cores or config.fast_math,
    )
    return options

  # ---- calling -------------------------------------------------------------------

  def _check_mru(self, mru: tuple, args: tuple, backend_name: str | None) -> tuple | None:
    cfg_gen, eff_backend_name, table, check_fn, _auto_slot = mru
    if config.__dict__.get("_gen", 0) != cfg_gen:
      return None
    if (backend_name or self.backend or config.backend) != eff_backend_name:
      return None
    if _tables.get(self._code) is not table:
      return None
    return check_fn(args)

  def _install_mru(
    self,
    cfg_gen: int,
    eff_backend_name: str,
    table: _Table,
    spec: Specialization,
    args: tuple,
    leaves: list,
    passed: list,
    static: frozenset[int],
  ) -> None:
    default_check_val = _UNBOUND
    if self._names is not None:
      n_names = len(self._names)
      n_args = len(args)
      if n_args == n_names:
        pass
      else:
        defs = self.fn.__defaults__
        if defs is None:
          return
        n_req = n_names - len(defs)
        if not (n_req <= n_args < n_names):
          return
        used_defs = defs[n_args - n_req :]
        if not all(_is_immutable_implicit(d) for d in used_defs):
          return
        default_check_val = defs
    elif self._varargs_n != 0:
      return
    cells = self._closure_cells
    if cells is None:
      closure_checks = ()
    else:
      cc = self._closure_cache
      if cc is None:
        return
      closure_checks = tuple(zip(cells, cc[0], strict=True))
    implicit_checks_list = []
    for imp in spec.implicits:
      fast = imp._fast
      if fast is None:
        return
      implicit_checks_list.append((imp.getter, fast[0]))

    from .frontend.signature import StaticInt
    from .syntax.records import Record, _class_slot_names, record_type

    rel_scalars: frozenset[int] | None = frozenset()
    if eff_backend_name in ("cuda", "gpu"):
      from .transforms.memory_budget import _alloc_relevant_scalar_indices

      rel_scalars = _alloc_relevant_scalar_indices(spec)

    # Compile a flat straight-line PyTree flattener + guard validator closure.
    ns: dict[str, Any] = {
      "_spec": spec,
      "_type": type,
      "_len": len,
      "_list": list,
      "_tuple": tuple,
      "_int": int,
      "_getattr": getattr,
      "_UNBOUND": _UNBOUND,
      "_INT64_MIN": _INT64_MIN,
      "_INT64_MAX": _INT64_MAX,
      "_StaticInt": StaticInt,
      "_disjoint_arrays": _disjoint_arrays,
    }
    body: list[str] = [
      f"  if _len(args) != {len(args)}:",
      "    return None",
      "  _same = True",
    ]
    if default_check_val is not _UNBOUND:
      ns["_fn_obj"] = self.fn
      ns["_exp_defs"] = default_check_val
      body.append("  if _fn_obj.__defaults__ is not _exp_defs: return None")
    if len(args) == 1:
      body.append("  (a0,) = args")
    elif len(args) > 1:
      body.append(f"  ({', '.join(f'a{i}' for i in range(len(args)))},) = args")

    counter = [0]
    leaf_idx = [0]
    passed_idx = [0]
    all_leaf_vars: list[str] = []
    passed_leaf_vars: list[str] = []
    needs_keyerror_guard = [False]
    needs_cuda_dev_id = [False]
    dim_guards_by_leaf: dict[int, list[tuple[int, Any]]] = {}
    for li, ax, req in spec.dim_guards:
      dim_guards_by_leaf.setdefault(li, []).append((ax, req))

    def fresh(prefix: str) -> str:
      counter[0] += 1
      return f"{prefix}{counter[0]}"

    def emit_node(expr: str, val, _leaves, mask_node=None) -> bool:
      if mask_node is not None and mask_node is not KEEP_MASK:
        if isinstance(mask_node, TupleMask):
          k = len(mask_node.items)
          if type(val) is not tuple or len(val) != k:
            return False
          body.append(f"  if _type({expr}) is not tuple or _len({expr}) != {k}: return None")
          if k > 0:
            subs = [fresh("v") for _ in range(k)]
            if k == 1:
              body.append(f"  ({subs[0]},) = {expr}")
            else:
              body.append(f"  ({', '.join(subs)},) = {expr}")
            for sv, item, sub_m in zip(subs, val, mask_node.items, strict=True):
              if not emit_node(sv, item, _leaves, sub_m):
                return False
          return True
        if isinstance(mask_node, DictMask):
          if type(val) is not dict:
            return False
          body.append(f"  if _type({expr}) is not dict: return None")
          for pk in mask_node.present_keys:
            body.append(f"  if {pk!r} not in {expr}: return None")
          for ak in mask_node.absent_keys:
            body.append(f"  if {ak!r} in {expr}: return None")
          for fk, sub_m in mask_node.fields:
            if fk not in val:
              return False
            body.append(f"  if {fk!r} not in {expr}: return None")
            sv = fresh("v")
            body.append(f"  {sv} = {expr}[{fk!r}]")
            if not emit_node(sv, val[fk], _leaves, sub_m):
              return False
          return True
        if isinstance(mask_node, RecordMask):
          if type(val) is not mask_node.cls:
            return False
          cn = fresh("_cls")
          ns[cn] = mask_node.cls
          body.append(f"  if _type({expr}) is not {cn}: return None")
          if not mask_node.is_static_schema:
            for pa in mask_node.present_attrs:
              body.append(f"  if _getattr({expr}, {pa!r}, _UNBOUND) is _UNBOUND: return None")
            for aa in mask_node.absent_attrs:
              body.append(f"  if _getattr({expr}, {aa!r}, _UNBOUND) is not _UNBOUND: return None")
          for fname, sub_m in mask_node.fields:
            sv = fresh("v")
            if mask_node.is_static_schema:
              body.append(f"  {sv} = {expr}.{fname}")
            else:
              body.append(f"  {sv} = _getattr({expr}, {fname!r}, _UNBOUND)")
              body.append(f"  if {sv} is _UNBOUND: return None")
            if not emit_node(sv, getattr(val, fname), _leaves, sub_m):
              return False
          return True
        return False

      t = type(val)
      if (t.__name__ == "Tensor" and t.__module__ == "torch") or (
        t.__name__ == "Parameter" and t.__module__ == "torch.nn.parameter"
      ):
        li = leaf_idx[0]
        if li >= len(_leaves):
          return False
        leaf_val = _leaves[li]
        is_cuda_torch = getattr(leaf_val, "__parakeet_torch_cuda__", False)
        is_cpu_torch = type(leaf_val) is np.ndarray
        if not (is_cuda_torch or is_cpu_torch):
          return False
        if not val.is_contiguous():
          return False
        dt = leaf_val.dtype
        if sig._lookup_dtype_elt(dt) is None:
          return False
        if is_cpu_torch and (not leaf_val.flags.aligned or not leaf_val.flags.c_contiguous):
          return False
        shape = leaf_val.shape
        byte_strides = leaf_val.strides if is_cuda_torch else None
        from . import torch as _ptorch

        _ptorch._ensure_torch()
        leaf_idx[0] += 1
        pi = passed_idx[0]
        passed_idx[0] += 1
        ndim = len(shape)
        unit_dims = None if (1 not in shape) else tuple(d == 1 for d in shape)
        static_dims = tuple((ax, shape[ax]) for ax in range(ndim) if (li, ax) in static)
        dguards = tuple(dim_guards_by_leaf.get(li, ()))
        tdt = val.dtype
        is_bf16 = tdt == _ptorch._TORCH_BFLOAT16

        tn = fresh("_t")
        tdtn = fresh("_tdt")
        shn = fresh("_sh")
        lv_name = fresh("_tlv")
        ns[tn] = t
        ns[tdtn] = tdt
        ns[shn] = shape
        ns["_torch_strided"] = _ptorch._TORCH_STRIDED
        ns["_torch_is_grad"] = _ptorch._TORCH_IS_GRAD_ENABLED
        body.append(f"  if _type({expr}) is not {tn}: return None")
        body.append(
          f"  if {expr}.layout != _torch_strided or {expr}.is_quantized or {expr}.is_conj() or {expr}.is_neg(): return None"
        )
        body.append(f"  _rq = {expr}.requires_grad")
        body.append("  if _rq and _torch_is_grad(): return None")
        body.append(f"  if {expr}.dtype != {tdtn}: return None")
        body.append(f"  if not {expr}.is_contiguous(): return None")
        body.append(f"  _dev = {expr}.device")
        if is_cuda_torch:
          cuda_dev = leaf_val._device
          if getattr(cuda_dev, "simulated", False):
            return False
          if not needs_cuda_dev_id[0]:
            needs_cuda_dev_id[0] = True
            ns["_cuda_dev"] = cuda_dev
            cp = getattr(getattr(cuda_dev, "driver", None), "cp", None)
            if cp is None:
              import cupy as cp
            ns["_cu_get_dev"] = cp.cuda.runtime.getDevice
            ns["_borrow_ptr"] = _ptorch.TorchCudaBuffer.borrow_ptr
            body.append("  _cur_cu_dev = _cu_get_dev()")
          body.append("  if _dev.type != 'cuda' or _dev.index != _cur_cu_dev: return None")
          dtn = fresh("_dt")
          bstn = fresh("_bst")
          ns[dtn] = dt
          ns[bstn] = byte_strides
          isz = dt.itemsize
          body.append(f"  _cur_sh = {expr}.shape")
          body.append(f"  if _cur_sh == {shn}:")
          body.append(f"    _sh_t = {shn}; _bst_t = {bstn}")
          body.append("  else:")
          body.append("    _same = False")
          body.append(f"    if _len(_cur_sh) != {ndim}: return None")
          if unit_dims is None:
            body.append("    if 1 in _cur_sh: return None")
          else:
            udn = fresh("_ud")
            ns[udn] = unit_dims
            body.append(f"    if _tuple(_d == 1 for _d in _cur_sh) != {udn}: return None")
          for ax, dim_val in static_dims:
            body.append(f"    if _cur_sh[{ax}] != {dim_val}: return None")
          for ax, req in dguards:
            rn = fresh("_dg")
            ns[rn] = req
            body.append(f"    if not {rn}.matches(_int(_cur_sh[{ax}])): return None")
          body.append("    _sh_t = _tuple(_cur_sh)")
          body.append(f"    _bst_t = _tuple(_s * {isz} for _s in {expr}.stride())")
          body.append(f"  _tv = {expr}.detach() if _rq else {expr}")
          body.append(
            f"  {lv_name} = _borrow_ptr(_int(_tv.data_ptr()), _sh_t, _bst_t, {dtn}, _cuda_dev, owner=_tv, device_id=_cur_cu_dev, check_device=False)"
          )
        else:
          body.append("  if _dev.type != 'cpu': return None")
          body.append(f"  _tv = {expr}.detach() if _rq else {expr}")
          if is_bf16:
            dtn = fresh("_dt")
            ns[dtn] = dt
            ns["_torch_u16"] = _ptorch._TORCH_UINT16
            body.append(f"  {lv_name} = _tv.view(_torch_u16).numpy().view({dtn})")
          else:
            body.append(f"  {lv_name} = _tv.numpy()")
          body.append(f"  _fl = {lv_name}.flags")
          body.append("  if not _fl.aligned or not _fl.c_contiguous: return None")
          body.append(f"  _cur_sh = {lv_name}.shape")
          body.append(f"  if _cur_sh != {shn}:")
          body.append("    _same = False")
          body.append(f"    if _len(_cur_sh) != {ndim}: return None")
          if unit_dims is None:
            body.append("    if 1 in _cur_sh: return None")
          else:
            udn = fresh("_ud")
            ns[udn] = unit_dims
            body.append(f"    if _tuple(_d == 1 for _d in _cur_sh) != {udn}: return None")
          for ax, dim_val in static_dims:
            body.append(f"    if _cur_sh[{ax}] != {dim_val}: return None")
          for ax, req in dguards:
            rn = fresh("_dg")
            ns[rn] = req
            body.append(f"    if not {rn}.matches(_int(_cur_sh[{ax}])): return None")
        all_leaf_vars.append(lv_name)
        passed_leaf_vars.append(lv_name)
        _ = pi
        return True
      if t is np.ndarray or getattr(t, "__parakeet_device_array__", False):
        li = leaf_idx[0]
        leaf_idx[0] += 1
        pi = passed_idx[0]
        passed_idx[0] += 1
        is_da = t is not np.ndarray
        if is_da:
          dt = val._dtype
          if dt not in sig._DTYPE_TO_ELT:
            return False
          if val._c_contig:
            layout_kind = 0
          elif val._host.flags.f_contiguous:
            layout_kind = 1
          else:
            return False
          shape = val._shape
        else:
          dt = val.dtype
          if dt not in sig._DTYPE_TO_ELT:
            return False
          flags = val.flags
          if not flags.aligned:
            return False
          if flags.c_contiguous:
            layout_kind = 0
          elif flags.f_contiguous:
            layout_kind = 1
          else:
            return False
          shape = val.shape
        ndim = len(shape)
        unit_dims = None if (1 not in shape) else tuple(d == 1 for d in shape)
        static_dims = tuple((ax, shape[ax]) for ax in range(ndim) if (li, ax) in static)
        dguards = tuple(dim_guards_by_leaf.get(li, ()))

        tn = fresh("_t")
        dtn = fresh("_dt")
        shn = fresh("_sh")
        ns[tn] = t
        ns[dtn] = dt
        ns[shn] = shape
        body.append(f"  if _type({expr}) is not {tn}: return None")
        if is_da:
          dev_n = fresh("_dv")
          ns[dev_n] = val._device
          exp_on_dev = bool(val.on_device)
          if exp_on_dev:
            body.append(f"  if {expr}._device is not {dev_n} or not {expr}.on_device: _same = False")
          else:
            body.append(f"  if {expr}._device is not {dev_n} or {expr}.on_device: _same = False")
          body.append(f"  if {expr}._dtype != {dtn}: return None")
          if layout_kind == 0:
            body.append(f"  if not {expr}._c_contig: return None")
          else:
            body.append(f"  _fl = {expr}._host.flags")
            body.append("  if _fl.c_contiguous or not _fl.f_contiguous: return None")
          body.append(f"  _cur_sh = {expr}._shape")
        else:
          body.append(f"  if {expr}.dtype != {dtn}: return None")
          if layout_kind == 0:
            body.append(f"  _fl = {expr}.flags")
            body.append("  if not _fl.aligned or not _fl.c_contiguous: return None")
          else:
            body.append(f"  _fl = {expr}.flags")
            body.append("  if not _fl.aligned or _fl.c_contiguous or not _fl.f_contiguous: return None")
            isz = dt.itemsize
            body.append(f"  for _st in {expr}.strides:")
            body.append(f"    if _st % {isz}: return None")
          body.append(f"  _cur_sh = {expr}.shape")
        body.append(f"  if _cur_sh != {shn}:")
        body.append("    _same = False")
        body.append(f"    if _len(_cur_sh) != {ndim}: return None")
        if unit_dims is None:
          body.append("    if 1 in _cur_sh: return None")
        else:
          udn = fresh("_ud")
          ns[udn] = unit_dims
          body.append(f"    if _tuple(_d == 1 for _d in _cur_sh) != {udn}: return None")
        for ax, dim_val in static_dims:
          body.append(f"    if _cur_sh[{ax}] != {dim_val}: return None")
        for ax, req in dguards:
          rn = fresh("_dg")
          ns[rn] = req
          body.append(f"    if not {rn}.matches(_int(_cur_sh[{ax}])): return None")
        all_leaf_vars.append(expr)
        passed_leaf_vars.append(expr)
        _ = pi
        return True

      if t in (int, float, bool) or isinstance(val, np.generic):
        if isinstance(val, np.generic) and val.dtype not in sig._DTYPE_TO_ELT:
          return False
        li = leaf_idx[0]
        leaf_idx[0] += 1
        is_static = li in static
        tn = fresh("_t")
        ns[tn] = t
        body.append(f"  if _type({expr}) is not {tn}: return None")
        if t is int:
          body.append(f"  if not (_INT64_MIN <= {expr} <= _INT64_MAX): return None")
        if is_static:
          svn = fresh("_sv")
          ns[svn] = val
          body.append(f"  if {expr} != {svn}: return None")
        else:
          pi = passed_idx[0]
          passed_idx[0] += 1
          is_int_or_bool = t in (int, bool) or isinstance(val, (np.integer, np.bool_))
          if (rel_scalars is None and is_int_or_bool) or (rel_scalars is not None and pi in rel_scalars):
            arn = fresh("_ar")
            ns[arn] = val
            body.append(f"  if {expr} != {arn}: _same = False")
          passed_leaf_vars.append(expr)
        all_leaf_vars.append(expr)
        return True

      if val is None:
        body.append(f"  if {expr} is not None: return None")
        return True

      if t is str:
        sn = fresh("_str")
        ns[sn] = val
        body.append(f"  if _type({expr}) is not str or {expr} != {sn}: return None")
        return True

      if t is StaticInt:
        body.append(f"  if _type({expr}) is not _StaticInt or {expr} != {int(val)}: return None")
        return True

      if t is tuple:
        k = len(val)
        body.append(f"  if _type({expr}) is not tuple or _len({expr}) != {k}: return None")
        if k > 0:
          subs = [fresh("v") for _ in range(k)]
          if k == 1:
            body.append(f"  ({subs[0]},) = {expr}")
          else:
            body.append(f"  ({', '.join(subs)},) = {expr}")
          for sv, item in zip(subs, val, strict=True):
            if not emit_node(sv, item, _leaves):
              return False
        return True

      rec = record_type(val)
      if rec is not None and type(rec) is RecordArrayRecord:
        from .record_array import RecordArray

        ns["_RecordArray"] = RecordArray
        cn = fresh("_cls")
        ns[cn] = rec.cls
        nn = fresh("_rn")
        ns[nn] = rec.names
        dn = fresh("_rdt")
        ns[dn] = rec.dtype
        body.append(
          f"  if _type({expr}) is not _RecordArray or {expr}._cls is not {cn} "
          f"or {expr}._names != {nn} or _len({expr}._shape) != {rec.rank} or {expr}._dtype != {dn}: return None"
        )
        fv = fresh("_rf")
        body.append(f"  {fv} = {expr}._fields")
        for name in rec.names:
          sv = fresh("v")
          body.append(f"  {sv} = {fv}[{name!r}]")
          if not emit_node(sv, val._fields[name], _leaves):
            return False
        return True
      if rec is not None and type(rec) is Record:
        cls = rec.cls
        names = rec.names
        k = len(names)
        if cls is dict:
          dkn = fresh("_dk")
          ns[dkn] = list(names)
          body.append(f"  if _type({expr}) is not dict or _len({expr}) != {k} or _list({expr}) != {dkn}: return None")
          for name in names:
            sv = fresh("v")
            body.append(f"  {sv} = {expr}[{name!r}]")
            if not emit_node(sv, val[name], _leaves):
              return False
          return True
        cn = fresh("_cls")
        ns[cn] = cls
        body.append(f"  if _type({expr}) is not {cn}: return None")
        if issubclass(cls, tuple):
          if k > 0:
            subs = [fresh("v") for _ in range(k)]
            if k == 1:
              body.append(f"  ({subs[0]},) = {expr}")
            else:
              body.append(f"  ({', '.join(subs)},) = {expr}")
            for sv, item in zip(subs, val, strict=True):
              if not emit_node(sv, item, _leaves):
                return False
          return True
        # Dataclass or plain record (including par.nn.Module and SimpleNamespace)
        from dataclasses import is_dataclass

        is_static_rec = is_dataclass(cls) and (
          not cls.__module__.startswith("parakeet.")
          or (cls.__module__ == "parakeet.ragged" and cls.__name__ == "RaggedArray")
          or (cls.__module__ == "parakeet.index" and cls.__name__ in ("SortedIndex", "FrozenHashTable"))
          or (cls.__module__ == "parakeet.spatial" and cls.__name__ == "BlockMask")
          or getattr(cls, "__parakeet_record__", False)
        )
        if is_static_rec:
          for name in names:
            sv = fresh("v")
            body.append(f"  {sv} = {expr}.{name}")
            if not emit_node(sv, getattr(val, name), _leaves):
              return False
          return True
        # Plain non-slotted record (e.g. par.nn.Module, SimpleNamespace, user class)
        if _class_slot_names(cls):
          return False
        dv = fresh("_d")
        body.append(f"  {dv} = {expr}.__dict__")
        body.append(f"  if _len({dv}) != {k}: return None")
        needs_keyerror_guard[0] = True
        for name in names:
          sv = fresh("v")
          body.append(f"  {sv} = {dv}[{name!r}]")
          if not emit_node(sv, val.__dict__[name], _leaves):
            return False
        return True

      return False

    input_mask = spec.input_mask
    for i, arg in enumerate(args):
      m_i = input_mask.args[i] if (input_mask is not None and i < len(input_mask.args)) else None
      if not emit_node(f"a{i}", arg, leaves, m_i):
        return

    n_arg_leaves = leaf_idx[0]
    n_arg_passed = passed_idx[0]
    if any(li >= n_arg_leaves for li, _, _ in spec.dim_guards):
      return
    if n_arg_leaves > len(leaves) or n_arg_passed > len(passed):
      return

    if closure_checks:
      ns["_closure_checks"] = closure_checks
      body.append("  for _cell, _exp in _closure_checks:")
      body.append("    try:")
      body.append("      _cv = _cell.cell_contents")
      body.append("    except ValueError:")
      body.append("      _cv = _UNBOUND")
      body.append("    if _cv is not _exp: return None")

    if implicit_checks_list:
      ns["_implicit_checks"] = tuple(implicit_checks_list)
      body.append("  try:")
      body.append("    for _getter, _exp in _implicit_checks:")
      body.append("      if _getter() is not _exp: return None")
      body.append("  except Exception:")
      body.append("    return None")

    tail_passed = tuple(passed[n_arg_passed:])
    all_leaves_tail = tuple(leaves[n_arg_leaves:])
    check_alias = spec.alias_sensitive
    order_guards = spec._order_guards
    if check_alias or order_guards:
      ns["_all_tail"] = all_leaves_tail
      all_expr = f"[{', '.join(all_leaf_vars)}]"
      if all_leaves_tail:
        body.append(f"  _all_lv = {all_expr} + _list(_all_tail)")
      else:
        body.append(f"  _all_lv = {all_expr}")
      if check_alias:
        disjoint_req = spec._has_disjoint_params
        body.append(f"  if {disjoint_req!r} != _disjoint_arrays(_all_lv): return None")
      if order_guards:
        ns["_order_guards"] = order_guards
        body.append("  for _og in _order_guards:")
        body.append("    if not _og.matches(_all_lv): return None")

    passed_expr = f"[{', '.join(passed_leaf_vars)}]"
    if tail_passed:
      ns["_tail_passed"] = tail_passed
      body.append(f"  _out_passed = {passed_expr}")
      body.append("  _out_passed.extend(_tail_passed)")
      body.append("  return (_spec, _out_passed, _same)")
    else:
      body.append(f"  return (_spec, {passed_expr}, _same)")

    if needs_keyerror_guard[0]:
      fn_lines = [
        "def _mru_check(args):",
        "  try:",
        *("  " + ln for ln in body),
        "  except KeyError:",
        "    return None",
      ]
    else:
      fn_lines = ["def _mru_check(args):", *body]
    exec("\n".join(fn_lines), ns)  # noqa: S102
    # auto_slot: [cached_key, cached_peak] populated lazily on first steady-state auto_cuda hit
    entry = (cfg_gen, eff_backend_name, table, ns["_mru_check"], [None, None])
    prev = self._mru
    if prev is not None:
      if prev[0] == cfg_gen and prev[2] is table:
        ring = [e for e in self._mru_ring if e[0] == cfg_gen and e[2] is table]
        ring.insert(0, prev)
        if len(ring) > 7:
          del ring[7:]
        self._mru_ring = ring
      else:
        self._mru_ring = []
    self._mru = entry

  def __call__(self, *args, **kwargs):
    backend_kw = kwargs.pop("_backend", None) if kwargs else None
    if not kwargs:
      backend_name = backend_kw or self.backend or config.backend
      mb = config.memory_budget
      explicit_budget = (
        int(config.vram_budget_bytes) if config.vram_budget_bytes > 0 else (mb if isinstance(mb, int) and mb > 0 else 0)
      )
      auto_cuda = (
        explicit_budget == 0
        and mb == "auto"
        and (backend_name == "cuda" or (backend_name == "gpu" and sys.platform != "darwin"))
      )
      mem_info = None
      if explicit_budget == 0:
        mru = self._mru
        hit = None
        if mru is not None:
          hit = self._check_mru(mru, args, backend_name)
          if hit is None and self._mru_ring:
            ring = self._mru_ring
            for idx, entry in enumerate(ring):
              hit = self._check_mru(entry, args, backend_name)
              if hit is not None:
                ring.pop(idx)
                ring.insert(0, mru)
                self._mru = entry
                mru = entry
                break
        if hit is not None:
          if not auto_cuda:
            return hit[0]._run(hit[1])
          global _CUDA_AUTO_FNS
          auto_fns = _CUDA_AUTO_FNS
          if auto_fns is None:
            from .backends.cuda import query_cuda_mem_info_fast
            from .transforms.memory_budget import (
              _record_cached_direct_plan,
              auto_footprint_cache_key,
              is_streaming_active,
            )

            auto_fns = _CUDA_AUTO_FNS = (
              query_cuda_mem_info_fast,
              _record_cached_direct_plan,
              auto_footprint_cache_key,
              is_streaming_active,
            )
          query_cuda_mem_info_fast, _record_cached_direct_plan, auto_footprint_cache_key, is_streaming_active = auto_fns

          if is_streaming_active():
            return hit[0]._run(hit[1])
          same_shapes = hit[2]
          auto_slot = mru[4]
          cache_key = None
          cached_peak = None
          if same_shapes and auto_slot[1] is not None:
            cache_key = auto_slot[0]
            cached_peak = auto_slot[1]
          else:
            peak_cache = getattr(hit[0], "_auto_peak_cache", None)
            if peak_cache is not None:
              cache_key = auto_footprint_cache_key(tuple(hit[1]), spec=hit[0])
              if cache_key is not None:
                cached_peak = peak_cache.get(cache_key)
                if same_shapes and cached_peak is not None:
                  auto_slot[0] = cache_key
                  auto_slot[1] = cached_peak
          mem_info = query_cuda_mem_info_fast(cached_peak)
          if mem_info is None:
            return hit[0]._run(hit[1])
          budget = max(1, int(mem_info[0] * 0.80))
          if cached_peak is not None and cached_peak <= budget:
            _record_cached_direct_plan(
              hit[0], cache_key, backend_name, cached_peak, budget, int(mem_info[0]), int(mem_info[1])
            )
            return hit[0]._run(hit[1])
      if any(type(a).__name__ == "ArrowStreamSource" and type(a).__module__ == "parakeet.arrow" for a in args):
        from .runtime.engine import StreamQueryOptions, get_execution_engine

        return get_execution_engine()._run_stream_query_bound(self, args, {}, StreamQueryOptions(backend=backend_name))
      if backend_name == "python" or normalize_backend(backend_name) == "python":
        return self.fn(*args)
      if explicit_budget > 0:
        from .transforms.memory_budget import run_with_vram_budget

        return run_with_vram_budget(self, args, backend_name, budget_override=explicit_budget)
      if auto_cuda:
        from .transforms.memory_budget import is_streaming_active, run_with_vram_budget

        if not is_streaming_active():
          return run_with_vram_budget(self, args, backend_name, auto_mode=True, mem_info=mem_info)
      spec, leaves, fixups = self._prepare(args, {}, backend_name, allow_fallback=True)
      if fixups is _PYTHON_FALLBACK:
        return self.fn(*args)
      return _run_with_fixups(spec, leaves, fixups)
    backend_name = backend_kw or self.backend or config.backend
    if any(type(a).__name__ == "ArrowStreamSource" and type(a).__module__ == "parakeet.arrow" for a in args) or any(
      type(v).__name__ == "ArrowStreamSource" and type(v).__module__ == "parakeet.arrow" for v in kwargs.values()
    ):
      from .runtime.engine import StreamQueryOptions, get_execution_engine

      return get_execution_engine()._run_stream_query_bound(
        self, args, kwargs, StreamQueryOptions(backend=backend_name)
      )
    if backend_name == "python" or normalize_backend(backend_name) == "python":
      return self.fn(*args, **kwargs)
    mb = config.memory_budget
    explicit_budget = (
      int(config.vram_budget_bytes) if config.vram_budget_bytes > 0 else (mb if isinstance(mb, int) and mb > 0 else 0)
    )
    if explicit_budget > 0:
      from .transforms.memory_budget import run_with_vram_budget

      return run_with_vram_budget(self, args, backend_name, kwargs=kwargs, budget_override=explicit_budget)
    if (
      explicit_budget == 0
      and mb == "auto"
      and (backend_name == "cuda" or (backend_name == "gpu" and sys.platform != "darwin"))
    ):
      from .transforms.memory_budget import is_streaming_active, run_with_vram_budget

      if not is_streaming_active():
        return run_with_vram_budget(self, args, backend_name, kwargs=kwargs, auto_mode=True)
    spec, leaves, fixups = self._prepare(args, kwargs, backend_name, allow_fallback=True)
    if fixups is _PYTHON_FALLBACK:
      return self.fn(*args, **kwargs)
    return _run_with_fixups(spec, leaves, fixups)

  def _classify_closure_cells(self, leaves: list, fixups: list) -> tuple:
    cells = self._closure_cells
    if cells is None:
      return ()
    cc = self._closure_cache
    if cc is not None:
      c_objs, c_keys, c_leaves = cc
      ok = True
      for cell, expected in zip(cells, c_objs):
        try:
          val = cell.cell_contents
        except ValueError:
          val = _UNBOUND
        if val is not expected:
          ok = False
          break
      if ok:
        if c_leaves:
          leaves.extend(c_leaves)
        return c_keys
    fn_leaf_start = len(leaves)
    fn_fixup_start = len(fixups)
    fn_key = sig.classify(self.fn, leaves, fixups)
    cell_keys = fn_key[3] if isinstance(fn_key[3], tuple) else ()
    if len(fixups) == fn_fixup_start and isinstance(fn_key[3], tuple):
      cur_objs = []
      all_imm = True
      for cell in cells:
        try:
          val = cell.cell_contents
        except ValueError:
          val = _UNBOUND
        else:
          if not _is_immutable_implicit(val):
            all_imm = False
            break
        cur_objs.append(val)
      if all_imm:
        self._closure_cache = (tuple(cur_objs), cell_keys, tuple(leaves[fn_leaf_start:]))
    return cell_keys

  def _variant_for(self, cfg_gen: int, backend: Backend, names: tuple, torch_cuda: bool):
    vkey = (cfg_gen, backend, names, torch_cuda)
    vcached = self._variant_cache
    if vcached is not None and vcached[0] == vkey:
      return vcached[1], vcached[2], None
    options = self._build_options(backend)
    toolchain_key = (config.cc, config.opt_level, config.fast_math, tuple(config.cflags), bool(config.portable))
    fallback_key = config.device_fallback if backend.device_kind is not None else None
    variant_base = (backend.cache_key(), options.key(), names, toolchain_key, fallback_key)
    variant_full = (*variant_base, torch_cuda)
    self._variant_cache = (vkey, variant_base, variant_full)
    return variant_base, variant_full, options

  def _lookup_masked(
    self,
    table: _Table,
    values: list,
    names: tuple,
    cell_keys: tuple,
    cell_leaves: list,
    cell_fixups: list,
    eff_backend_name: str,
    cfg_gen: int,
  ):
    """Fast masked specialization lookup projecting only accessed record/dict fields."""
    mask_bucket = (cfg_gen, eff_backend_name, names, cell_keys)
    masks = table.masks.get(mask_bucket)
    if not masks:
      return None
    for mask in masks:
      proj_vals = mask.extract_values(values)
      if proj_vals is None:
        continue
      proj_leaves: list = []
      proj_fixups: list = []
      try:
        with sig.adapt_scope(), sig.defer_copy_scope():
          proj_arg_keys = tuple([sig.classify(pv, proj_leaves, proj_fixups) for pv in proj_vals])
      except sig.Unsupported:
        continue
      if cell_leaves:
        proj_leaves.extend(cell_leaves)
      if cell_fixups:
        proj_fixups.extend(cell_fixups)
      leaf_backing: dict[int, tuple[np.ndarray, int]] = {}
      proj_cell_keys = cell_keys
      if proj_fixups:
        proj_arg_keys, proj_cell_keys, leaf_backing = _resolve_overlapping_leaves(
          proj_arg_keys, cell_keys, proj_leaves, proj_fixups
        )
      backend = _backend_for_leaves(eff_backend_name, proj_leaves)
      torch_cuda = any(getattr(v, "__parakeet_torch_cuda__", False) for v in proj_leaves if isinstance(v, DeviceArray))
      _, variant_full, _ = self._variant_for(cfg_gen, backend, names, torch_cuda)
      proj_type_key = (mask, variant_full, proj_arg_keys, proj_cell_keys)
      proj_static = table.static.get(proj_type_key, frozenset())
      proj_full_key = (mask, variant_full, *_rewrite_keys(proj_arg_keys, proj_cell_keys, proj_leaves, proj_static))
      candidates = table.specs.get(proj_full_key)
      if not candidates:
        continue
      for spec in candidates:
        passed = self._match(spec, proj_leaves, proj_fixups)
        if passed is not None:
          return spec, proj_leaves, passed, proj_fixups, leaf_backing, proj_static
    return None

  def _lookup_masked_classified(
    self,
    table: _Table,
    arg_keys: tuple,
    cell_keys: tuple,
    leaves: list,
    fixups: list,
    leaf_backing: dict,
    variant_base: tuple,
    names: tuple,
    eff_backend_name: str,
    cfg_gen: int,
  ):
    """Masked specialization lookup against already-classified `(arg_keys, leaves)`.

    Handles inputs whose raw Python types were adapted by `sig.classify` (such as
    `pandas.DataFrame`, `pandas.Series`, `list[str]`, PyArrow arrays, or Biotite
    structures), where pre-classification `extract_values` cannot match the adapted
    `Record` class directly.
    """
    mask_bucket = (cfg_gen, eff_backend_name, names, cell_keys)
    masks = table.masks.get(mask_bucket)
    if not masks:
      return None
    n_raw_arg_leaves = sum(sig.count_leaves(k) for k in arg_keys)
    cell_leaves = leaves[n_raw_arg_leaves:]
    for mask in masks:
      matched = mask.match_and_project_key(arg_keys)
      if matched is None:
        continue
      raw_proj_arg_keys, keep_arg_leaves = matched
      proj_leaves = [leaves[i] for i in keep_arg_leaves] + cell_leaves
      proj_torch_cuda = any(
        getattr(v, "__parakeet_torch_cuda__", False) for v in proj_leaves if isinstance(v, DeviceArray)
      )
      proj_variant = (*variant_base, proj_torch_cuda)
      proj_type_key = (mask, proj_variant, raw_proj_arg_keys, cell_keys)
      proj_static = table.static.get(proj_type_key, frozenset())
      proj_full_key = (mask, proj_variant, *_rewrite_keys(raw_proj_arg_keys, cell_keys, proj_leaves, proj_static))
      candidates = table.specs.get(proj_full_key)
      if not candidates:
        proj_backend = _backend_for_leaves(eff_backend_name, proj_leaves)
        _, alt_variant, _ = self._variant_for(cfg_gen, proj_backend, names, proj_torch_cuda)
        if alt_variant != proj_variant:
          proj_type_key = (mask, alt_variant, raw_proj_arg_keys, cell_keys)
          proj_static = table.static.get(proj_type_key, frozenset())
          proj_full_key = (mask, alt_variant, *_rewrite_keys(raw_proj_arg_keys, cell_keys, proj_leaves, proj_static))
          candidates = table.specs.get(proj_full_key)
      if not candidates:
        continue
      if fixups:
        live_ids = {id(lv) for lv in proj_leaves}
        base_proj_fixups = [(orig, conv) for orig, conv in fixups if id(conv) in live_ids]
      else:
        base_proj_fixups = []
      for spec in candidates:
        proj_fixups = list(base_proj_fixups)
        passed = self._match(spec, proj_leaves, proj_fixups)
        if passed is not None:
          return spec, proj_leaves, passed, proj_fixups, leaf_backing, proj_static
    return None

  def _prepare(
    self,
    args: tuple,
    kwargs: dict,
    backend_name: str | None = None,
    *,
    bound_varying=None,
    allow_fallback: bool = False,
  ):
    if not kwargs and bound_varying is None:
      mru = self._mru
      if mru is not None:
        hit = self._check_mru(mru, args, backend_name)
        if hit is not None:
          return hit[0], hit[1], ()
        if self._mru_ring:
          ring = self._mru_ring
          for idx, entry in enumerate(ring):
            hit = self._check_mru(entry, args, backend_name)
            if hit is not None:
              ring.pop(idx)
              ring.insert(0, mru)
              self._mru = entry
              return hit[0], hit[1], ()
    names, values = self._bind(args, kwargs)
    code = self._code
    table = _tables.get(code)
    eff_backend_name = backend_name or self.backend or config.backend
    cfg_gen = config.__dict__.get("_gen", 0)

    # Fast masked path: when a dead-field / unordered-dict InputMask is already known,
    # project and classify ONLY live fields (skipping unused metadata/tags entirely!).
    cell_leaves_cached: list = []
    cell_fixups_cached: list = []
    cell_keys_cached: tuple | None = None
    if bound_varying is None and table is not None and table.masks:
      try:
        with sig.adapt_scope(), sig.defer_copy_scope():
          cell_keys_cached = self._classify_closure_cells(cell_leaves_cached, cell_fixups_cached)
      except sig.Unsupported:
        cell_keys_cached = None
      if cell_keys_cached is not None:
        mhit = self._lookup_masked(
          table, values, names, cell_keys_cached, cell_leaves_cached, cell_fixups_cached, eff_backend_name, cfg_gen
        )
        if mhit is not None:
          spec, proj_leaves, passed, proj_fixups, proj_backing, proj_static = mhit
          had_fixups = bool(proj_fixups)
          passed, writeback = self._finalize_fixups(
            spec, passed, proj_fixups, proj_backing, allow_fallback=allow_fallback
          )
          if not kwargs and not had_fixups and writeback is not _PYTHON_FALLBACK:
            self._install_mru(cfg_gen, eff_backend_name, table, spec, args, proj_leaves, passed, proj_static)
          return spec, passed, writeback

    leaves: list = []
    fixups: list = []
    try:
      with sig.adapt_scope(), sig.defer_copy_scope():
        arg_keys = tuple([sig.classify(v, leaves, fixups) for v in values])
        if cell_keys_cached is not None:
          cell_keys = cell_keys_cached
          if cell_leaves_cached:
            leaves.extend(cell_leaves_cached)
          if cell_fixups_cached:
            fixups.extend(cell_fixups_cached)
        else:
          cell_keys = self._classify_closure_cells(leaves, fixups)
    except sig.Unsupported as e:
      raise TypeError(f"{self.fn.__name__}(): {e}") from None
    leaf_backing: dict[int, tuple[np.ndarray, int]] = {}
    if fixups:
      arg_keys, cell_keys, leaf_backing = _resolve_overlapping_leaves(arg_keys, cell_keys, leaves, fixups)
    if table is None:
      table = _tables.setdefault(code, _Table())
    backend = _backend_for_leaves(eff_backend_name, leaves)
    torch_cuda = any(getattr(v, "__parakeet_torch_cuda__", False) for v in leaves if isinstance(v, DeviceArray))
    variant_base, variant_full, options = self._variant_for(cfg_gen, backend, names, torch_cuda)
    initial_static = frozenset()
    if bound_varying is not None:
      # The bound ABI owns its layouts for its entire lifetime. Reuse the
      # existing exact-dimension keys so all Index operators see these facts.
      variant = (*variant_base, "bound", tuple(sorted(bound_varying)), torch_cuda)
      initial_static = frozenset(
        (i, axis)
        for i, leaf in enumerate(leaves)
        if isinstance(leaf, (np.ndarray, DeviceArray))
        for axis in range(len(leaf.shape))
      )
      # A fixed integer argument (axis, group size, etc.) is as stable as the
      # shape of a bound buffer. Key its value using the existing scalar ABI.
      offset = 0
      fixed_integers = set()
      for name, key, value in zip(names, arg_keys, values, strict=True):
        if name not in bound_varying and key[0] == "s" and isinstance(value, (int, np.integer, np.bool_)):
          fixed_integers.add(offset)
        offset += sig.count_leaves(key)
      initial_static = initial_static.union(fixed_integers)
    else:
      variant = variant_full
    type_key = (variant, arg_keys, cell_keys)
    static = table.static.get(type_key, initial_static)
    full_key = (variant, *_rewrite_keys(arg_keys, cell_keys, leaves, static))
    candidates = table.specs.get(full_key)
    if candidates:
      for spec in candidates:
        passed = self._match(spec, leaves, fixups)
        if passed is not None:
          had_fixups = bool(fixups)
          passed, writeback = self._finalize_fixups(
            spec, passed, fixups, leaf_backing, allow_fallback=allow_fallback or (bound_varying is not None)
          )
          if not kwargs and bound_varying is None and not had_fixups and writeback is not _PYTHON_FALLBACK:
            self._install_mru(cfg_gen, eff_backend_name, table, spec, args, leaves, passed, static)
          return spec, passed, writeback
    if bound_varying is None and table.masks:
      mhit = self._lookup_masked_classified(
        table, arg_keys, cell_keys, leaves, fixups, leaf_backing, variant_base, names, eff_backend_name, cfg_gen
      )
      if mhit is not None:
        spec, proj_leaves, passed, proj_fixups, proj_backing, proj_static = mhit
        had_fixups = bool(proj_fixups)
        passed, writeback = self._finalize_fixups(
          spec, passed, proj_fixups, proj_backing, allow_fallback=allow_fallback
        )
        if not kwargs and not had_fixups and writeback is not _PYTHON_FALLBACK:
          self._install_mru(cfg_gen, eff_backend_name, table, spec, args, proj_leaves, passed, proj_static)
        return spec, passed, writeback
    with _compile_lock:
      # another thread may have compiled this specialization while we waited
      if bound_varying is None and table.masks:
        mhit = self._lookup_masked_classified(
          table, arg_keys, cell_keys, leaves, fixups, leaf_backing, variant_base, names, eff_backend_name, cfg_gen
        )
        if mhit is not None:
          spec, proj_leaves, passed, proj_fixups, proj_backing, proj_static = mhit
          had_fixups = bool(proj_fixups)
          passed, writeback = self._finalize_fixups(
            spec, passed, proj_fixups, proj_backing, allow_fallback=allow_fallback
          )
          if not kwargs and not had_fixups and writeback is not _PYTHON_FALLBACK:
            self._install_mru(cfg_gen, eff_backend_name, table, spec, args, proj_leaves, passed, proj_static)
          return spec, passed, writeback
      static = table.static.get(type_key, initial_static)
      full_key = (variant, *_rewrite_keys(arg_keys, cell_keys, leaves, static))
      for spec in table.specs.get(full_key, ()):
        passed = self._match(spec, leaves, fixups)
        if passed is not None:
          had_fixups = bool(fixups)
          passed, writeback = self._finalize_fixups(
            spec, passed, fixups, leaf_backing, allow_fallback=allow_fallback or (bound_varying is not None)
          )
          if not kwargs and bound_varying is None and not had_fixups and writeback is not _PYTHON_FALLBACK:
            self._install_mru(cfg_gen, eff_backend_name, table, spec, args, leaves, passed, static)
          return spec, passed, writeback
      if options is None:
        options = self._build_options(backend)
      spec, leaves, fixups, leaf_backing, static = self._compile(
        table,
        type_key,
        names,
        arg_keys,
        cell_keys,
        leaves,
        backend,
        options,
        static,
        values=values,
        variant_base=variant_base,
        eff_backend_name=eff_backend_name,
        cfg_gen=cfg_gen,
        fixups=fixups,
        leaf_backing=leaf_backing,
        allow_input_mask=(bound_varying is None),
      )
    passed = self._match(spec, leaves, fixups)
    if passed is None:
      raise InternalError(f"freshly compiled specialization of {self.fn.__name__} does not match its arguments")
    had_fixups = bool(fixups)
    passed, writeback = self._finalize_fixups(
      spec, passed, fixups, leaf_backing, allow_fallback=allow_fallback or (bound_varying is not None)
    )
    if not kwargs and bound_varying is None and not had_fixups and writeback is not _PYTHON_FALLBACK:
      self._install_mru(cfg_gen, eff_backend_name, table, spec, args, leaves, passed, static)
    return spec, passed, writeback

  @staticmethod
  def _finalize_fixups(
    spec: Specialization,
    passed: list,
    fixups: list,
    leaf_backing: dict[int, tuple[np.ndarray, int]] | None = None,
    *,
    allow_fallback: bool = False,
  ) -> tuple[list, Any]:
    """Selectively materialize only live `_DeferredCopy` AoS fields, verify byte-level
    aliasing across every live written component (selecting `_PYTHON_FALLBACK` if an
    unrepresentable overlapping component has a writer), and emit deduplicated post-call
    writeback `fixups` strictly for mutated fields."""
    if not fixups:
      return passed, []
    backing_map: dict[int, tuple[np.ndarray, int]] = dict(leaf_backing) if leaf_backing else {}
    live = spec.live_fields
    live_bufs = live.all_buf_params if spec._writes_unknown else live.live_buf_params
    written_bufs = live.all_buf_params if spec._writes_unknown else live.written_buf_params

    live_dcs: list[tuple[int, _DeferredCopy]] = [
      (k, lv) for k, lv in enumerate(passed) if isinstance(lv, _DeferredCopy) and k in live_bufs
    ]
    dc_span_id: dict[int, int] = {}
    # Alias-safe shared span materialization for overlapping 1-D views of the same AoS field
    # whenever at least one of the overlapping views is written by `spec`.
    if len(live_dcs) >= 2 and written_bufs:
      n_ld = len(live_dcs)
      parent = list(range(n_ld))

      def _find(i: int) -> int:
        while parent[i] != i:
          parent[i] = parent[parent[i]]
          i = parent[i]
        return i

      for i in range(n_ld):
        for j in range(i + 1, n_ld):
          dci, dcj = live_dcs[i][1], live_dcs[j][1]
          if dci is not dcj and _deferred_copies_alias_1d_span(dci, dcj):
            parent[_find(i)] = _find(j)

      groups: dict[int, list[tuple[int, _DeferredCopy]]] = {}
      for i in range(n_ld):
        groups.setdefault(_find(i), []).append(live_dcs[i])
      for grp in groups.values():
        distinct_dcs = list({id(dc): dc for _, dc in grp}.values())
        if len(distinct_dcs) >= 2 and any(k in written_bufs for k, _ in grp):
          span_id = _materialize_shared_1d_span(distinct_dcs)
          for dc in distinct_dcs:
            dc_span_id[id(dc)] = span_id

    # Verify byte-level aliasing soundness across ALL live array parameters involving a writer
    # BEFORE materializing independent copies or invoking the compiled kernel.
    if allow_fallback and written_bufs:
      eager_fixups = [
        (orig, conv) for orig, conv in fixups if not isinstance(conv, _DeferredCopy) and id(conv) not in backing_map
      ]
      param_origin: dict[int, tuple[np.ndarray, tuple]] = {}
      for k in live_bufs:
        if k >= len(passed):
          continue
        lv = passed[k]
        if isinstance(lv, _DeferredCopy):
          if lv.size > 0:
            sid = dc_span_id.get(id(lv))
            btag = ("SPAN", sid) if sid is not None else ("DC", id(lv))
            param_origin[k] = (lv.original, btag)
        elif id(lv) in backing_map:
          orig_arr, sid = backing_map[id(lv)]
          if orig_arr.size > 0:
            param_origin[k] = (orig_arr, ("SPAN", sid))
        elif isinstance(lv, np.ndarray) and lv.size > 0:
          matched = None
          for orig_arr, conv in eager_fixups:
            if lv is conv or _arrays_may_overlap(lv, conv):
              matched = (orig_arr, ("EAGER", id(conv)))
              break
          param_origin[k] = matched if matched is not None else (lv, ("LIVE",))
        elif isinstance(lv, DeviceArray) and lv._host is not None and lv._host.size > 0:
          param_origin[k] = (lv._host, ("LIVE",))

      for k1 in written_bufs:
        info1 = param_origin.get(k1)
        if info1 is None:
          continue
        orig1, tag1 = info1
        for k2, (orig2, tag2) in param_origin.items():
          if k1 == k2 or tag1 == tag2:
            continue
          if _arrays_may_overlap(orig1, orig2):
            return passed, _PYTHON_FALLBACK

    writeback: list[tuple[np.ndarray, np.ndarray]] = []
    seen_wb: set[tuple] = set()
    converted_to_idx: dict[int, list[int]] = {}

    def _wb_key(orig: np.ndarray, conv: np.ndarray, span_id: int | None) -> tuple:
      dt_key = orig.dtype.itemsize if orig.dtype.isnative else orig.dtype
      return (span_id, orig.ctypes.data, orig.shape, orig.strides, dt_key)

    for k, lv in enumerate(passed):
      if isinstance(lv, _DeferredCopy):
        if k not in live_bufs:
          # Skip copying/deinterleaving dead AoS fields completely!
          passed[k] = lv.original
        else:
          arr = lv.materialize()
          passed[k] = arr
          sid = dc_span_id.get(id(lv))
          if k in written_bufs and lv.original.flags.writeable:
            wkey = _wb_key(lv.original, arr, sid if sid is not None else id(lv))
            if wkey not in seen_wb:
              seen_wb.add(wkey)
              writeback.append((lv.original, arr))
      else:
        converted_to_idx.setdefault(id(lv), []).append(k)

    for orig, conv in fixups:
      if isinstance(conv, _DeferredCopy):
        continue
      idxs = converted_to_idx.get(id(conv))
      if idxs is None:
        if spec._has_writes and orig.flags.writeable:
          wkey = _wb_key(orig, conv, id(conv))
          if wkey not in seen_wb:
            seen_wb.add(wkey)
            writeback.append((orig, conv))
      elif any(k in written_bufs for k in idxs) and orig.flags.writeable:
        binfo = backing_map.get(id(conv))
        sid = binfo[1] if binfo is not None else id(conv)
        wkey = _wb_key(orig, conv, sid)
        if wkey not in seen_wb:
          seen_wb.add(wkey)
          writeback.append((orig, conv))
    return passed, writeback

  @staticmethod
  def _match(spec: Specialization, leaves: list, fixups: list) -> list | None:
    """Runtime parameter list for `spec`, or None if a shape guard or a guard
    on a global/closure variable no longer holds."""
    if spec.alias_sensitive and spec._has_disjoint_params != _disjoint_arrays(leaves):
      return None
    if any(not guard.matches(leaves) for guard in spec._order_guards):
      return None
    if spec.dim_guards:
      for leaf_idx, axis, req in spec.dim_guards:
        lv = leaves[leaf_idx]
        sh = lv._host.shape if isinstance(lv, DeviceArray) else lv.shape
        if not req.matches(int(sh[axis])):
          return None
    passed: list = []
    pos = [0]
    for k in spec.keys[0]:
      _passed_leaves(k, leaves, pos, passed)
    for _, k in spec.keys[1]:
      _passed_leaves(k, leaves, pos, passed)
    for imp in spec.implicits:
      try:
        obj = imp.getter()
      except Exception:  # noqa: BLE001 - a vanished global is just a failed guard
        return None
      fast = imp._fast
      if fast is not None and obj is fast[0]:
        if fast[1]:
          passed.extend(fast[1])
        continue
      try:
        lv: list = []
        fixup_n = len(fixups)
        k = sig.classify(obj, lv, fixups)
      except Exception:  # noqa: BLE001
        return None
      if imp.static:
        k = sig.with_static_leaves(k, lv, imp.static)
      if k != imp.type_key:
        return None
      out_start = len(passed)
      _passed_leaves(k, lv, [0], passed)
      if len(fixups) == fixup_n and _is_immutable_implicit(obj):
        imp._fast = (obj, tuple(passed[out_start:]))
    return passed

  def _elaborate(self, names, arg_keys, cell_keys, leaves, options, state, *, allow_input_mask: bool = True):
    n_raw_arg_leaves = sum(sig.count_leaves(k) for k in arg_keys)
    leaf_shapes = {
      i: (lv._host.shape if isinstance(lv, DeviceArray) else lv.shape)
      for i, lv in enumerate(leaves)
      if isinstance(lv, (np.ndarray, DeviceArray, _DeferredCopy))
    }
    while True:
      static = frozenset(state.static_leaves)
      keys = _rewrite_keys(arg_keys, cell_keys, leaves, static)
      try:
        elaborated = Elaborator(
          self.fn, (names, *keys), state, options, leaf_shapes=leaf_shapes, allow_input_mask=allow_input_mask
        ).run()
        eff_leaves = (
          [leaves[i] for i in elaborated.keep_arg_leaves] + leaves[n_raw_arg_leaves:]
          if elaborated.keep_arg_leaves is not None
          else leaves
        )
        alias_sensitive = sum(isinstance(v, (np.ndarray, DeviceArray, _DeferredCopy)) for v in eff_leaves) > 1 and (
          elaborated.writes_unknown or any(isinstance(p, ArrayParam) and p.writes for p in elaborated.function.params)
        )
        if alias_sensitive and not options.disjoint_inputs and _disjoint_arrays(eff_leaves):
          options.disjoint_inputs = True
          state = ElabState(static_leaves=set(static))
          continue

        def _fmt_operators(
          fn=self.fn,
          arg_k=(names, *keys),
          st=state,
          opts=options,
          ls=leaf_shapes,
          aim=allow_input_mask,
        ):
          st_copy = ElabState(
            eager=set(st.eager),
            strict=set(st.strict),
            synthetic_origins=set(st.synthetic_origins),
            keep=list(st.keep),
            hints=dict(st.hints),
            static_leaves=set(st.static_leaves),
            static_implicit=set(st.static_implicit),
            tokens=dict(st.tokens),
          )
          while True:
            try:
              return fmt_function(
                Elaborator(fn, arg_k, st_copy, opts, leaf_shapes=ls, allow_input_mask=aim).run().function
              )
            except Restart:
              st_copy.restarts += 1
              if st_copy.restarts > MAX_RESTARTS:
                raise InternalError(
                  f"type inference for {fn.__name__} did not converge after {MAX_RESTARTS} attempts"
                ) from None

        elaborated._operators_thunk = _fmt_operators
        return elaborated, keys, static, alias_sensitive
      except Restart:
        state.restarts += 1
        if state.restarts > MAX_RESTARTS:
          raise InternalError(
            f"type inference for {self.fn.__name__} did not converge after {MAX_RESTARTS} attempts"
          ) from None
      except CompileError as e:
        e.add_note(f"while compiling {self.fn.__qualname__}({', '.join(sig.describe(k) for k in arg_keys)})")
        raise

  def _try_load_spec_from_disk(
    self,
    table: _Table,
    type_key,
    names,
    arg_keys,
    cell_keys,
    leaves,
    backend: Backend,
    options: Options,
    dep_fp,
    type_key_hash: str,
    t_start: float,
  ) -> Specialization | None:
    """Attempt a two-phase frontend disk cache load for `(type_key_hash, leaves)`."""
    from .backends import spec_cache, toolchain

    candidates = spec_cache.read_idx_candidates(type_key_hash)
    if not candidates:
      return None

    tc = toolchain.get_toolchain()
    store = backend.device_binary_store()
    leaf_shapes = {
      i: (lv._host.shape if isinstance(lv, DeviceArray) else lv.shape)
      for i, lv in enumerate(leaves)
      if isinstance(lv, (np.ndarray, DeviceArray, _DeferredCopy))
    }

    for cand in candidates:
      try:
        (
          static_mask,
          full_key_hash,
          dim_guards_ser,
          order_guards_ser,
          alias_sens,
          has_disj,
          entry_id,
          art_kind,
        ) = cand
        cand_static = spec_cache.deserialize_static_mask(static_mask)
        rewritten_args, rewritten_cells = _rewrite_keys(arg_keys, cell_keys, leaves, cand_static)
        cur_full_hash = spec_cache.compute_full_key_hash(type_key_hash, rewritten_args, rewritten_cells)
        if cur_full_hash != full_key_hash:
          continue

        if bool(alias_sens) and bool(has_disj) != _disjoint_arrays(leaves):
          continue
        dim_guards = spec_cache.deserialize_dim_guards(dim_guards_ser)
        if dim_guards:
          dim_ok = True
          for leaf_idx, axis, req in dim_guards:
            lv = leaves[leaf_idx]
            sh = lv._host.shape if isinstance(lv, DeviceArray) else lv.shape
            if not req.matches(int(sh[axis])):
              dim_ok = False
              break
          if not dim_ok:
            continue
        order_guards = spec_cache.deserialize_order_guards(order_guards_ser)
        if order_guards and any(not g.matches(leaves) for g in order_guards):
          continue

        bin_path = spec_cache.bin_path_for(str(entry_id), artifact_kind=str(art_kind), ext=tc.ext)
        if not bin_path.is_file():
          continue
        lib = None
        if art_kind == "host_plan":
          blob = bin_path.read_bytes()
        else:
          lib = toolchain.load(bin_path)
          blob = spec_cache.read_embedded_meta(lib)
          if blob is None:
            continue
        _, _, payload = spec_cache.decode_envelope(blob)
        if not (isinstance(payload, tuple) and len(payload) >= 19 and payload[0] == "spec_v1"):
          continue
        (
          _tag,
          fn_name,
          _tk_h,
          _fk_h,
          _eid,
          _ak,
          _sm,
          res_spec_ser,
          imps_ser,
          dg_ser,
          og_ser,
          lf_ser,
          alias_s,
          has_d,
          disj_idxs,
          writes_unk,
          t_cuda,
          f_math,
          mod_payload,
        ) = payload

        result_spec = spec_cache.deserialize_result_spec(res_spec_ser, dep_fp.live_classes)
        implicits = spec_cache.deserialize_implicits(imps_ser, self.fn, dep_fp.live_classes)
        live_fields = spec_cache.deserialize_live_fields(lf_ser)
        dim_guards_m = spec_cache.deserialize_dim_guards(dg_ser)
        order_guards_m = spec_cache.deserialize_order_guards(og_ser)

        spec_holder: list[Specialization] = []

        def _lazy_source() -> str:
          from .backends.c import HostEmitter

          sp = spec_holder[0]
          dev = backend.device()
          planner = None if dev is None else dev.planner(options.target)
          return HostEmitter(sp.function, planner).module()

        def _lazy_fallback():
          from .backends.c import HostEmitter

          sp = spec_holder[0]
          dev = backend.device()
          planner = None if dev is None else dev.planner(options.target)
          em = HostEmitter(sp.function, planner)
          em.module()
          return em.lazy_fallbacks, em.stack_bufs

        module = backend.decode_module(
          mod_payload,
          store,
          {
            "bin_path": bin_path,
            "lib": lib,
            "lazy_source_fn": _lazy_source,
            "lazy_fallback_loader": _lazy_fallback,
          },
        )
        keys = (rewritten_args, rewritten_cells)
        spec = Specialization._from_disk(
          name=str(fn_name),
          keys=keys,
          type_key=type_key,
          module=module,
          backend=backend,
          result_spec=result_spec,
          implicits=implicits,
          dim_guards=dim_guards_m,
          order_guards=order_guards_m,
          live_fields=live_fields,
          alias_sensitive=bool(alias_s),
          has_disjoint_params=bool(has_d),
          disjoint_param_indices=tuple(int(i) for i in disj_idxs),
          writes_unknown=bool(writes_unk),
          torch_cuda=bool(t_cuda),
          fast_math=bool(f_math),
          lazy_compile_ctx=(self.fn, names, options, leaf_shapes, cand_static),
          algebra_source=(self.fn, names, options, leaf_shapes),
        )
        spec_holder.append(spec)
        if self._match(spec, leaves, []) is None:
          continue

        spec_cache._touch_if_stale(bin_path)
        t_end = time.perf_counter()
        spec.compile_phases_ms = {
          "elaborate_ms": 0.0,
          "middle_end_ms": 0.0,
          "lower_ms": 0.0,
          "build_ms": 0.0,
          "disk_load_ms": round((t_end - t_start) * 1e3, 3),
          "ir_stmts_before": 0,
          "ir_stmts_after": 0,
        }
        record_specialization(spec, t_start, t_end, disk_hit=True)
        with table.lock:
          table.static[type_key] = cand_static
          full_key = (type_key[0], *keys)
          table.specs.setdefault(full_key, []).insert(0, spec)
        return spec
      except Exception:  # noqa: BLE001 - treat corrupt/raced/incompatible disk entries as misses
        continue
    return None

  def _try_load_masked_spec_from_disk(
    self,
    table: _Table,
    values: list,
    names: tuple,
    raw_arg_keys: tuple,
    cell_keys: tuple,
    raw_leaves: list,
    backend: Backend,
    options: Options,
    base_dep_fp,
    masked_idx_hash: str,
    variant_base: tuple,
    eff_backend_name: str,
    cfg_gen: int,
    t_start: float,
    *,
    raw_fixups: list | None = None,
    raw_backing: dict | None = None,
  ):
    """Attempt a cross-process disk cache load using masked dead-field `.idx` candidates."""
    from .backends import spec_cache, toolchain

    candidates = spec_cache.read_masked_idx_candidates(masked_idx_hash)
    if not candidates:
      return None

    tc = toolchain.get_toolchain()
    store = backend.device_binary_store()
    live_classes = dict(base_dep_fp.live_classes)
    _collect_value_classes(values, live_classes)

    def _collect_key_classes(k: tuple) -> None:
      tag = k[0]
      if tag == "t":
        for sub in k[1:]:
          _collect_key_classes(sub)
      elif tag == "rec":
        rec = k[1]
        cls = getattr(rec, "cls", None)
        if cls is not None:
          live_classes[(getattr(cls, "__module__", "") or "", getattr(cls, "__qualname__", cls.__name__))] = cls
        _collect_key_classes(k[2])

    for rk in raw_arg_keys:
      _collect_key_classes(rk)
    n_raw_arg_leaves = sum(sig.count_leaves(k) for k in raw_arg_keys)
    cell_leaves = raw_leaves[n_raw_arg_leaves:]
    raw_leaf_shapes = {
      i: (lv._host.shape if isinstance(lv, DeviceArray) else lv.shape)
      for i, lv in enumerate(raw_leaves)
      if isinstance(lv, (np.ndarray, DeviceArray, _DeferredCopy))
    }

    for cand in candidates:
      try:
        (
          mask_ser,
          proj_tk_hash,
          static_mask,
          full_key_hash,
          dim_guards_ser,
          order_guards_ser,
          alias_sens,
          has_disj,
          entry_id,
          art_kind,
        ) = cand
        cand_mask = deserialize_input_mask(mask_ser, live_classes)
        proj_vals = cand_mask.extract_values(values)
        if proj_vals is not None:
          proj_leaves: list = []
          proj_fixups: list = []
          with sig.adapt_scope(), sig.defer_copy_scope():
            raw_proj_arg_keys = tuple([sig.classify(pv, proj_leaves, proj_fixups) for pv in proj_vals])
          if cell_leaves:
            proj_leaves.extend(cell_leaves)
          proj_backing: dict[int, tuple[np.ndarray, int]] = {}
          proj_cell_keys = cell_keys
          if proj_fixups:
            raw_proj_arg_keys, proj_cell_keys, proj_backing = _resolve_overlapping_leaves(
              raw_proj_arg_keys, cell_keys, proj_leaves, proj_fixups
            )
        else:
          matched = cand_mask.match_and_project_key(raw_arg_keys)
          if matched is None:
            continue
          raw_proj_arg_keys, keep_arg_leaves = matched
          proj_leaves = [raw_leaves[i] for i in keep_arg_leaves] + cell_leaves
          if raw_fixups:
            live_ids = {id(lv) for lv in proj_leaves}
            proj_fixups = [(orig, conv) for orig, conv in raw_fixups if id(conv) in live_ids]
          else:
            proj_fixups = []
          proj_backing = dict(raw_backing) if raw_backing else {}
          proj_cell_keys = cell_keys
        proj_torch_cuda = any(
          getattr(v, "__parakeet_torch_cuda__", False) for v in proj_leaves if isinstance(v, DeviceArray)
        )
        proj_variant = (*variant_base, proj_torch_cuda)
        proj_dep_fp = spec_cache.fingerprint_jit_callable(
          self.fn, (*raw_proj_arg_keys, *_mask_class_keys(cand_mask)), proj_cell_keys
        )
        if not proj_dep_fp.trackable:
          continue
        tk_info = spec_cache.compute_type_key_hash(
          proj_dep_fp, backend.artifact_cache_tag(), proj_variant, raw_proj_arg_keys, proj_cell_keys
        )
        if tk_info is None or tk_info[0] != proj_tk_hash:
          continue
        cand_static = spec_cache.deserialize_static_mask(static_mask)
        rewritten_args, rewritten_cells = _rewrite_keys(raw_proj_arg_keys, proj_cell_keys, proj_leaves, cand_static)
        cur_full_hash = spec_cache.compute_full_key_hash(proj_tk_hash, rewritten_args, rewritten_cells)
        if cur_full_hash != full_key_hash:
          continue
        if bool(alias_sens) and bool(has_disj) != _disjoint_arrays(proj_leaves):
          continue
        dim_guards = spec_cache.deserialize_dim_guards(dim_guards_ser)
        if dim_guards:
          dim_ok = True
          for leaf_idx, axis, req in dim_guards:
            lv = proj_leaves[leaf_idx]
            sh = lv._host.shape if isinstance(lv, DeviceArray) else lv.shape
            if not req.matches(int(sh[axis])):
              dim_ok = False
              break
          if not dim_ok:
            continue
        order_guards = spec_cache.deserialize_order_guards(order_guards_ser)
        if order_guards and any(not g.matches(proj_leaves) for g in order_guards):
          continue

        bin_path = spec_cache.bin_path_for(str(entry_id), artifact_kind=str(art_kind), ext=tc.ext)
        if not bin_path.is_file():
          continue
        lib = None
        if art_kind == "host_plan":
          blob = bin_path.read_bytes()
        else:
          lib = toolchain.load(bin_path)
          blob = spec_cache.read_embedded_meta(lib)
          if blob is None:
            continue
        _, _, payload = spec_cache.decode_envelope(blob)
        if not (isinstance(payload, tuple) and len(payload) >= 19 and payload[0] == "spec_v1"):
          continue
        (
          _tag,
          fn_name,
          _tk_h,
          _fk_h,
          _eid,
          _ak,
          _sm,
          res_spec_ser,
          imps_ser,
          dg_ser,
          og_ser,
          lf_ser,
          alias_s,
          has_d,
          disj_idxs,
          writes_unk,
          t_cuda,
          f_math,
          mod_payload,
        ) = payload

        all_live_classes = {**live_classes, **proj_dep_fp.live_classes}
        result_spec = spec_cache.deserialize_result_spec(res_spec_ser, all_live_classes)
        implicits = spec_cache.deserialize_implicits(imps_ser, self.fn, all_live_classes)
        live_fields = spec_cache.deserialize_live_fields(lf_ser)
        dim_guards_m = spec_cache.deserialize_dim_guards(dg_ser)
        order_guards_m = spec_cache.deserialize_order_guards(og_ser)

        spec_holder: list[Specialization] = []

        def _lazy_source() -> str:
          from .backends.c import HostEmitter

          sp = spec_holder[0]
          dev = backend.device()
          planner = None if dev is None else dev.planner(options.target)
          return HostEmitter(sp.function, planner).module()

        def _lazy_fallback():
          from .backends.c import HostEmitter

          sp = spec_holder[0]
          dev = backend.device()
          planner = None if dev is None else dev.planner(options.target)
          em = HostEmitter(sp.function, planner)
          em.module()
          return em.lazy_fallbacks, em.stack_bufs

        module = backend.decode_module(
          mod_payload,
          store,
          {
            "bin_path": bin_path,
            "lib": lib,
            "lazy_source_fn": _lazy_source,
            "lazy_fallback_loader": _lazy_fallback,
          },
        )
        proj_keys = (rewritten_args, rewritten_cells)
        proj_type_key = (cand_mask, proj_variant, raw_proj_arg_keys, proj_cell_keys)
        spec = Specialization._from_disk(
          name=str(fn_name),
          keys=proj_keys,
          type_key=proj_type_key,
          module=module,
          backend=backend,
          result_spec=result_spec,
          implicits=implicits,
          dim_guards=dim_guards_m,
          order_guards=order_guards_m,
          live_fields=live_fields,
          alias_sensitive=bool(alias_s),
          has_disjoint_params=bool(has_d),
          disjoint_param_indices=tuple(int(i) for i in disj_idxs),
          writes_unknown=bool(writes_unk),
          torch_cuda=bool(t_cuda),
          fast_math=bool(f_math),
          lazy_compile_ctx=(self.fn, names, options, raw_leaf_shapes, frozenset(), (raw_arg_keys, cell_keys)),
          algebra_source=(self.fn, names, options, raw_leaf_shapes),
          input_mask=cand_mask,
          raw_keys=(raw_arg_keys, cell_keys),
        )
        spec_holder.append(spec)
        if self._match(spec, proj_leaves, []) is None:
          continue

        spec_cache._touch_if_stale(bin_path)
        t_end = time.perf_counter()
        spec.compile_phases_ms = {
          "elaborate_ms": 0.0,
          "middle_end_ms": 0.0,
          "lower_ms": 0.0,
          "build_ms": 0.0,
          "disk_load_ms": round((t_end - t_start) * 1e3, 3),
          "ir_stmts_before": 0,
          "ir_stmts_after": 0,
        }
        record_specialization(spec, t_start, t_end, disk_hit=True)
        mask_bucket = (cfg_gen, eff_backend_name, names, proj_cell_keys)
        with table.lock:
          mlist = table.masks.setdefault(mask_bucket, [])
          if cand_mask not in mlist:
            mlist.append(cand_mask)
          table.static[proj_type_key] = cand_static
          proj_full_key = (cand_mask, proj_variant, *proj_keys)
          table.specs.setdefault(proj_full_key, []).insert(0, spec)
        return spec, proj_leaves, proj_fixups, proj_backing, cand_static
      except Exception:  # noqa: BLE001 - treat corrupt/raced/incompatible disk entries as misses
        continue
    return None

  def _compile(
    self,
    table,
    type_key,
    names,
    arg_keys,
    cell_keys,
    leaves,
    backend,
    options,
    static,
    *,
    values=None,
    variant_base=None,
    eff_backend_name: str = "auto",
    cfg_gen: int = 0,
    fixups=None,
    leaf_backing=None,
    allow_input_mask: bool = True,
  ):
    t_start = time.perf_counter()
    fixups = [] if fixups is None else fixups
    leaf_backing = {} if leaf_backing is None else leaf_backing
    use_disk = bool(config.disk_cache) and not (
      config.print_operators
      or config.print_ir
      or config.print_code
      or config.verify_analysis
      or config.verify_contracts
    )
    dep_fp = None
    base_dep_fp = None
    type_key_hash: str | None = None
    masked_idx_hash: str | None = None
    disk_miss = False

    if use_disk:
      from .backends import spec_cache

      if allow_input_mask and values is not None and variant_base is not None:
        base_dep_fp = spec_cache.fingerprint_jit_callable(self.fn, (), cell_keys)
        if base_dep_fp.trackable:
          masked_idx_hash = spec_cache.compute_masked_idx_hash(
            base_dep_fp, backend.artifact_cache_tag(), variant_base, cell_keys
          )
          if masked_idx_hash is not None:
            mloaded = self._try_load_masked_spec_from_disk(
              table,
              values,
              names,
              arg_keys,
              cell_keys,
              leaves,
              backend,
              options,
              base_dep_fp,
              masked_idx_hash,
              variant_base,
              eff_backend_name,
              cfg_gen,
              t_start,
              raw_fixups=fixups,
              raw_backing=leaf_backing,
            )
            if mloaded is not None:
              return mloaded

      dep_fp = spec_cache.fingerprint_jit_callable(self.fn, arg_keys, cell_keys)
      if dep_fp.trackable:
        tk_info = spec_cache.compute_type_key_hash(
          dep_fp, backend.artifact_cache_tag(), type_key[0], arg_keys, cell_keys
        )
        if tk_info is not None:
          type_key_hash = tk_info[0]
          loaded = self._try_load_spec_from_disk(
            table, type_key, names, arg_keys, cell_keys, leaves, backend, options, dep_fp, type_key_hash, t_start
          )
          if loaded is not None:
            return loaded, leaves, fixups, leaf_backing, table.static.get(type_key, static)
          disk_miss = True

    state = ElabState(static_leaves=set(static))
    elaborated, keys, static, alias_sensitive = self._elaborate(
      names, arg_keys, cell_keys, leaves, options, state, allow_input_mask=allow_input_mask
    )
    t_elab = time.perf_counter()

    input_mask = elaborated.input_mask
    n_raw_arg_leaves = sum(sig.count_leaves(k) for k in arg_keys)
    eff_leaves = leaves
    eff_fixups = fixups
    eff_backing = leaf_backing
    eff_keys = keys
    eff_static = static
    eff_type_key = type_key
    eff_variant = type_key[0]
    raw_proj_arg_keys = arg_keys
    if input_mask is not None and variant_base is not None:
      raw_proj_arg_keys, keep_arg_leaves = input_mask.project_key_and_leaf_order(arg_keys)
      eff_leaves = [leaves[i] for i in keep_arg_leaves] + leaves[n_raw_arg_leaves:]
      eff_static = elaborated.projected_static if elaborated.projected_static is not None else frozenset()
      eff_keys = (elaborated.projected_arg_keys, keys[1])
      eff_torch_cuda = any(
        getattr(v, "__parakeet_torch_cuda__", False) for v in eff_leaves if isinstance(v, DeviceArray)
      )
      eff_variant = (*variant_base, eff_torch_cuda)
      eff_type_key = (input_mask, eff_variant, raw_proj_arg_keys, cell_keys)
      if fixups and values is not None:
        proj_vals = input_mask.extract_values(values)
        if proj_vals is not None:
          p_lv: list = []
          p_fx: list = []
          with sig.adapt_scope(), sig.defer_copy_scope():
            p_ak = tuple([sig.classify(pv, p_lv, p_fx) for pv in proj_vals])
          p_lv.extend(leaves[n_raw_arg_leaves:])
          p_bk: dict[int, tuple[np.ndarray, int]] = {}
          if p_fx:
            p_ak, _, p_bk = _resolve_overlapping_leaves(p_ak, cell_keys, p_lv, p_fx)
          eff_leaves, eff_fixups, eff_backing = p_lv, p_fx, p_bk
        else:
          eff_ids = {id(lv) for lv in eff_leaves}
          eff_fixups = [(orig, conv) for orig, conv in fixups if id(conv) in eff_ids]
      else:
        eff_fixups = []
        eff_backing = {}

    from .transforms import pipeline

    if config.print_operators or config.print_ir:
      elaborated.operators = fmt_function(elaborated.function)  # before the passes: the operator level
      elaborated._operators_thunk = None
      print(elaborated.operators)
    trace = (lambda name, fn: print(f"--- after {name} ---\n{fmt_function(fn)}")) if config.print_ir else None
    pipeline.run(elaborated.function, options, trace)
    timings = getattr(elaborated.function, "_compile_timings", None) or {}
    t_pipe = time.perf_counter()

    # Prepare synchronous immutable frontend disk cache metadata before backend.build()
    # so compiled shared libraries embed parakeet_spec_meta directly in one build/link.
    publish_ctx: dict[str, Any] | None = None
    build_output_path = None
    build_meta_builder = None
    pub_dep_fp = dep_fp
    pub_tk_hash = type_key_hash
    pub_mask_ser = None
    if use_disk and input_mask is not None and masked_idx_hash is not None:
      from .backends import spec_cache

      proj_dep_fp = spec_cache.fingerprint_jit_callable(
        self.fn, (*raw_proj_arg_keys, *_mask_class_keys(input_mask)), cell_keys
      )
      if proj_dep_fp.trackable:
        tk_info = spec_cache.compute_type_key_hash(
          proj_dep_fp, backend.artifact_cache_tag(), eff_variant, raw_proj_arg_keys, cell_keys
        )
        if tk_info is not None:
          pub_dep_fp = proj_dep_fp
          pub_tk_hash = tk_info[0]
          pub_mask_ser = serialize_input_mask(input_mask, proj_dep_fp.live_classes)
    if use_disk and pub_dep_fp is not None and pub_dep_fp.trackable and pub_tk_hash is not None:
      from .backends import spec_cache, toolchain

      fn_ir = elaborated.function
      if elaborated.writes_unknown:
        for p in fn_ir.params:
          if isinstance(p, ArrayParam):
            p.writes = True
      res_spec_ser = spec_cache.serialize_result_spec(elaborated.result_spec, pub_dep_fp.live_classes)
      imps_ser = spec_cache.serialize_implicits(elaborated.implicits, pub_dep_fp, self.fn)
      og_ser = spec_cache.serialize_order_guards(fn_ir.order_guards)
      full_key_hash = spec_cache.compute_full_key_hash(pub_tk_hash, eff_keys[0], eff_keys[1])
      if res_spec_ser is not None and imps_ser is not None and og_ser is not None and full_key_hash is not None:
        static_mask = spec_cache.serialize_static_mask(eff_static)
        dim_guards = coalesce_dim_guards(fn_ir.dim_guards)
        dim_guards_ser = spec_cache.serialize_dim_guards(dim_guards)
        live_fields_ser = spec_cache.serialize_live_fields(analyze_live_fields(fn_ir))
        has_disjoint = bool(fn_ir.disjoint_params)
        disj_indices = tuple(i for i, p in enumerate(fn_ir.params) if isinstance(p, ArrayParam) and p.disjoint)
        entry_id = spec_cache.compute_entry_id(
          full_key_hash, dim_guards_ser, og_ser, alias_sensitive, has_disjoint, imps_ser
        )
        c_art_kind = "c_module" if backend.device_kind is None else f"{backend.device_kind}_module"
        tc = toolchain.get_toolchain()
        store = backend.device_binary_store()
        build_output_path = spec_cache.bin_path_for(entry_id, artifact_kind=c_art_kind, ext=tc.ext)
        publish_ctx = {
          "type_key_hash": pub_tk_hash,
          "full_key_hash": full_key_hash,
          "entry_id": entry_id,
          "c_art_kind": c_art_kind,
          "static_mask": static_mask,
          "res_spec_ser": res_spec_ser,
          "imps_ser": imps_ser,
          "dim_guards_ser": dim_guards_ser,
          "og_ser": og_ser,
          "live_fields_ser": live_fields_ser,
          "has_disjoint": has_disjoint,
          "disj_indices": disj_indices,
          "writes_unknown": bool(elaborated.writes_unknown),
          "torch_cuda": bool(eff_variant[-1]),
          "fast_math": bool(config.fast_math),
          "store": store,
          "masked_idx_hash": masked_idx_hash if pub_mask_ser is not None else None,
          "mask_ser": pub_mask_ser,
        }

        def _make_embedded_meta(emitter, _ctx=publish_ctx):
          mod_payload = backend.encode_module(emitter, _ctx["store"])
          if mod_payload is None:
            return None
          return spec_cache.build_spec_meta_envelope(
            fn_name=self.fn.__name__,
            type_key_hash=_ctx["type_key_hash"],
            full_key_hash=_ctx["full_key_hash"],
            entry_id=_ctx["entry_id"],
            artifact_kind=_ctx["c_art_kind"],
            static_mask=_ctx["static_mask"],
            result_spec_ser=_ctx["res_spec_ser"],
            implicits_ser=_ctx["imps_ser"],
            dim_guards_ser=_ctx["dim_guards_ser"],
            order_guards_ser=_ctx["og_ser"],
            live_fields_ser=_ctx["live_fields_ser"],
            alias_sensitive=alias_sensitive,
            has_disjoint_params=_ctx["has_disjoint"],
            disjoint_param_indices=_ctx["disj_indices"],
            writes_unknown=_ctx["writes_unknown"],
            torch_cuda=_ctx["torch_cuda"],
            fast_math=_ctx["fast_math"],
            module_payload=mod_payload,
          )

        build_meta_builder = _make_embedded_meta

    module = backend.build(
      elaborated.function,
      options.target,
      output_path=build_output_path,
      meta_builder=build_meta_builder,
    )
    t_build = time.perf_counter()

    if publish_ctx is not None:
      try:
        from .backends import spec_cache
        from .backends.host_plan_exec import HostPlanModule

        published_kind: str | None = None
        if isinstance(module, HostPlanModule):
          mod_payload = backend.encode_module(module, None)
          if mod_payload is not None:
            env = spec_cache.build_spec_meta_envelope(
              fn_name=self.fn.__name__,
              type_key_hash=publish_ctx["type_key_hash"],
              full_key_hash=publish_ctx["full_key_hash"],
              entry_id=publish_ctx["entry_id"],
              artifact_kind="host_plan",
              static_mask=publish_ctx["static_mask"],
              result_spec_ser=publish_ctx["res_spec_ser"],
              implicits_ser=publish_ctx["imps_ser"],
              dim_guards_ser=publish_ctx["dim_guards_ser"],
              order_guards_ser=publish_ctx["og_ser"],
              live_fields_ser=publish_ctx["live_fields_ser"],
              alias_sensitive=alias_sensitive,
              has_disjoint_params=publish_ctx["has_disjoint"],
              disjoint_param_indices=publish_ctx["disj_indices"],
              writes_unknown=publish_ctx["writes_unknown"],
              torch_cuda=publish_ctx["torch_cuda"],
              fast_math=publish_ctx["fast_math"],
              module_payload=mod_payload,
            )
            spec_cache.publish_host_plan_spec(publish_ctx["entry_id"], env)
            published_kind = "host_plan"
        elif getattr(module, "embedded_meta_written", False):
          published_kind = publish_ctx["c_art_kind"]

        if published_kind is not None:
          if publish_ctx["masked_idx_hash"] is not None and publish_ctx["mask_ser"] is not None:
            mcand = (
              publish_ctx["mask_ser"],
              publish_ctx["type_key_hash"],
              publish_ctx["static_mask"],
              publish_ctx["full_key_hash"],
              publish_ctx["dim_guards_ser"],
              publish_ctx["og_ser"],
              bool(alias_sensitive),
              publish_ctx["has_disjoint"],
              publish_ctx["entry_id"],
              published_kind,
            )
            spec_cache.publish_masked_idx_candidate(publish_ctx["masked_idx_hash"], mcand)
          else:
            cand = (
              publish_ctx["static_mask"],
              publish_ctx["full_key_hash"],
              publish_ctx["dim_guards_ser"],
              publish_ctx["og_ser"],
              bool(alias_sensitive),
              publish_ctx["has_disjoint"],
              publish_ctx["entry_id"],
              published_kind,
            )
            spec_cache.publish_idx_candidate(publish_ctx["type_key_hash"], cand)
          spec_cache.maybe_evict_user_cache()
      except Exception:  # noqa: BLE001 - cache publish must never break user execution
        pass

    raw_leaf_shapes = {
      i: (lv._host.shape if isinstance(lv, DeviceArray) else lv.shape)
      for i, lv in enumerate(leaves)
      if isinstance(lv, (np.ndarray, DeviceArray, _DeferredCopy))
    }
    spec = Specialization(self.fn.__name__, eff_keys, elaborated, module, backend, eff_type_key, raw_keys=keys)
    spec.alias_sensitive = alias_sensitive
    spec.torch_cuda = eff_variant[-1]
    spec._algebra_source = (self.fn, names, options, raw_leaf_shapes)
    spec.compile_phases_ms = {
      "elaborate_ms": round((t_elab - t_start) * 1e3, 3),
      "middle_end_ms": timings.get("middle_end_ms", 0.0),
      "lower_ms": timings.get("lower_ms", 0.0),
      "build_ms": round((t_build - t_pipe) * 1e3, 3),
      "ir_stmts_before": int(timings.get("ir_stmts_before", 0)),
      "ir_stmts_after": int(timings.get("ir_stmts_after", 0)),
    }
    record_specialization(spec, t_start, t_build, disk_miss=disk_miss)
    with table.lock:
      if input_mask is not None:
        mask_bucket = (cfg_gen, eff_backend_name, names, cell_keys)
        mlist = table.masks.setdefault(mask_bucket, [])
        if input_mask not in mlist:
          mlist.append(input_mask)
        table.static[eff_type_key] = eff_static
        eff_full_key = (input_mask, eff_variant, *eff_keys)
        table.specs.setdefault(eff_full_key, []).insert(0, spec)
      else:
        table.static[type_key] = static
        full_key = (type_key[0], *keys)
        table.specs.setdefault(full_key, []).insert(0, spec)
    return spec, eff_leaves, eff_fixups, eff_backing, eff_static

  # ---- introspection ---------------------------------------------------------------

  def trace_passes(self, *args, _backend: str | None = None, _trace=None, **kwargs):
    """Elaborate and run the middle-end optimization passes for `args` without
    building or executing a kernel and without consulting or mutating the
    specialization cache.

    `_trace(stage_name, ir_fn)` is invoked with `"before passes"` prior to
    the pipeline and after every pass in `parakeet.transforms.pipeline.PASSES`.
    """
    names, values = self._bind(args, kwargs)
    leaves: list = []
    fixups: list = []
    try:
      with sig.adapt_scope():
        arg_keys = tuple([sig.classify(v, leaves, fixups) for v in values])
        fn_key = sig.classify(self.fn, leaves, fixups)
    except sig.Unsupported as e:
      raise TypeError(f"{self.fn.__name__}(): {e}") from None
    cell_keys = fn_key[3] if isinstance(fn_key[3], tuple) else ()
    backend = _backend_for_leaves(_backend or self.backend or config.backend, leaves)
    options = self._options()
    options.parallel = backend.parallel
    options.blas = options.blas and backend.device_kind is None and blas.available()
    options.target = TargetProfile.for_device(
      backend.device_kind,
      options.tile_bytes,
      device=backend.device(),
      tensor_cores=config.tensor_cores or config.fast_math,
    )
    elaborated, _, _, _ = self._elaborate(names, arg_keys, cell_keys, leaves, options, ElabState())
    from .transforms import pipeline

    if _trace is not None:
      _trace("before passes", elaborated.function)
    pipeline.run(elaborated.function, options, _trace)
    return elaborated.function

  def bind(self, *args, varying=(), **kwargs):
    """Bind one compiled call to its current array buffers and captures.

    The returned callable accepts positional replacements for the named runtime
    scalars in `varying`. Array contents stay live, including in-place writes.
    The binding snapshots the container structure and backend options, and compiles
    using the fixed array dimensions and fixed integer arguments.
    """
    backend_name = kwargs.pop("_backend", None)
    names, _ = self._bind(args, kwargs)
    if isinstance(varying, str):
      varying = (varying,)
    varying = tuple(varying)
    if len(set(varying)) != len(varying) or any(name not in names for name in varying):
      raise ValueError("varying must name distinct parameters")
    spec, leaves, fixups = self._prepare(args, kwargs, backend_name, bound_varying=varying)
    if fixups is _PYTHON_FALLBACK or fixups:
      raise ValueError("binding requires directly representable input buffers")
    slots = {}
    keys = {}
    offset = 0
    for name, key in zip(names, spec.keys[0], strict=True):
      if name in varying:
        if key[0] != "s":
          raise TypeError(f"bound parameter {name!r} must be a runtime scalar")
        keys[name] = (key, offset)
      offset += sig.count_leaves(key)
    if any(isinstance(v, DeviceArray) and v._device is not spec.backend._device for v in leaves):
      raise ValueError("bound device arrays must reside on the selected backend")
    # Private ndarray views retain the original storage and keep their own shape
    # and strides. DeviceArray owners retain both host and device allocations.
    fixed = [v.view() if isinstance(v, np.ndarray) else v for v in leaves]
    ints, floats, arrays, das, pinned, keep = spec._arguments(fixed, slots)
    pinned = BoundPins(pinned, spec, arrays)
    dynamic = [(name, keys[name][0], *slots[keys[name][1]]) for name in varying]
    writable = [
      v._host if isinstance(v, DeviceArray) else v
      for entry, v in zip(spec.plan, leaves, strict=True)
      if entry[0] != "s" and entry[-1].writes
    ]
    layouts = [(v, v.shape, v.strides, v.dtype) for v in leaves if isinstance(v, DeviceArray)]

    def bound(*values):
      if len(values) != len(dynamic):
        raise TypeError(f"bound call expects {len(dynamic)} scalar arguments")
      if any(not a.flags.writeable for a in writable):
        raise ValueError("assignment destination is read-only")
      if any(v.shape != shape or v.strides != stride or v.dtype != dt for v, shape, stride, dt in layouts):
        raise ValueError("a bound device array changed its layout")
      # Each invocation owns its scalar buffers so concurrent calls cannot
      # overwrite a running call's arguments or random number key.
      ia = type(ints).from_buffer_copy(ints)
      fa = type(floats).from_buffer_copy(floats)
      for value, (name, key, kind, pos) in zip(values, dynamic, strict=True):
        flat = []
        if sig.classify(value, flat) != key:
          raise TypeError(f"bound parameter {name!r} changed scalar type")
        if kind == "f":
          fa[pos] = float(flat[0])
        else:
          ia[pos] = int(flat[0])
      return spec._invoke(ia, fa, arrays, das, pinned, keep)

    return bound

  def specialize(self, *args, **kwargs) -> Specialization:
    """Compile (without running) for the given example arguments."""
    backend_name = kwargs.pop("_backend", None)
    spec, _, _ = self._prepare(args, kwargs, backend_name)
    return spec

  @property
  def specializations(self) -> list[Specialization]:
    """Return all cached `Specialization` entries compiled for this function so far."""
    table = _tables.get(self.fn.__code__)
    if table is None:
      return []
    return [s for specs in table.specs.values() for s in specs]

  def inspect(self, *args, **kwargs) -> None:
    """Print the typed IR generated for the given example arguments."""
    print(self.specialize(*args, **kwargs).ir)


class StagedFunction:
  """`jit` applied to something that is not a Python function but that
  Parakeet knows how to compile: `jit(np.sum)`, `jit(len)`, `jit(np.float32)`."""

  def __init__(self, target, **options):
    from . import lib
    from .prims import UFunc

    supported = isinstance(target, UFunc) or lib.lookup(target) is not None
    if not supported:
      try:
        supported = sig.type_value(target) is not None
      except sig.Unsupported:
        supported = False
    if not supported:
      if callable(target):
        raise TypeError(f"@jit: {lib.unsupported_message(target)}")
      raise TypeError(f"@jit expects a function, got {type(target).__name__}")
    self.target = target
    self.options = options
    self.__name__ = getattr(target, "__name__", "function")
    self.__doc__ = getattr(target, "__doc__", None)

  def __repr__(self) -> str:
    return f"<parakeet.jit {self.__name__}>"

  def __call__(self, *args, **kwargs):
    backend = kwargs.pop("_backend", None)
    return call_staged(self.target, args, kwargs, backend, self.options)


def run(fn, *args, **kwargs):
  """Compile `fn` (if needed) and call it: `parakeet.run(f, x, y)`."""
  return jit(fn)(*args, **kwargs)


def _as_jit(fn) -> jit:
  return fn if isinstance(fn, jit) else jit(fn)


def run_python_fn(fn, args, kwargs=None, backend=None):
  """Compile a plain Python function and call it with a list of arguments."""
  return _as_jit(fn)(*args, _backend=backend, **(kwargs or {}))


def specialize(fn, args, kwargs=None, backend=None) -> Specialization:
  """Compile `fn` for the types of the given arguments, without running it."""
  return _as_jit(fn).specialize(*args, _backend=backend, **(kwargs or {}))


def typed_repr(fn, args, kwargs=None) -> str:
  """The typed code Parakeet generates for `fn` applied to `args`, as text."""
  return specialize(fn, args, kwargs).ir


def algebraic_signature(fn, *args, fast_math: bool | None = None, **kwargs):
  """Infer the post-specialization `AlgebraicSignature` for `fn`.

  Accepts either an already-compiled `Specialization` (returning its cached
  `Specialization.algebraic_signature`) or any Python callable, lambda,
  `@par.jit` wrapper, or ufunc together with example arguments.
  """
  from .transforms.algebraic_properties import (
    _elaborate_no_jit,
    _unwrap_callable,
    analyze_function_algebraic_signature,
  )

  if isinstance(fn, Specialization):
    if fast_math is None or bool(fast_math) == fn._fast_math:
      return fn.algebraic_signature
    arg_types = tuple(sig.describe(k) for k in fn.keys[0])
    return analyze_function_algebraic_signature(
      fn.function,
      arg_types=arg_types,
      result_spec=fn.result_spec,
      fast_math=bool(fast_math),
      op_folds=getattr(fn.function, "_op_folds", None),
      display_name=fn.name,
    )

  py_fn = _unwrap_callable(fn, len(args))
  elaborated, _names, arg_keys = _elaborate_no_jit(py_fn, args, kwargs)
  arg_types = tuple(sig.describe(k) for k in arg_keys)
  display_name = getattr(fn, "__name__", elaborated.function.name)
  fm = config.fast_math if fast_math is None else bool(fast_math)
  return analyze_function_algebraic_signature(
    elaborated.function,
    arg_types=arg_types,
    result_spec=elaborated.result_spec,
    fast_math=fm,
    display_name=display_name,
  )


def _openmp_available() -> bool:
  return available_backends().get("openmp") == "ok"


# ---------------------------------------------------------------------------
# calling library functions directly from Python
# ---------------------------------------------------------------------------

_wrappers: dict[tuple, jit] = {}


def staged_wrapper(libfn, args: tuple, kwargs: dict, options: dict | None = None) -> jit:
  """Return the cached `jit` wrapper used to stage `libfn` for this call shape."""
  kwnames = tuple(sorted(kwargs))
  try:
    key = (libfn, len(args), kwnames, tuple(sorted((options or {}).items())))
    hash(key)
  except TypeError:
    key = (id(libfn), len(args), kwnames, tuple(sorted((options or {}).items())))
  wrapper = _wrappers.get(key)
  if wrapper is None:
    params = [f"a{i}" for i in range(len(args))]
    call = params + [f"{k}={k}" for k in kwnames]
    name = "".join(c if c.isalnum() else "_" for c in getattr(libfn, "__name__", "function"))
    src = f"def {name}({', '.join(params + list(kwnames))}):\n    return __fn__({', '.join(call)})\n"
    filename = f"<parakeet.{name}/{len(args)}{'/' + ','.join(kwnames) if kwnames else ''}>"
    linecache.cache[filename] = (len(src), None, src.splitlines(True), filename)
    ns: dict[str, Any] = {"__fn__": libfn}
    exec(compile(src, filename, "exec"), ns)  # noqa: S102 - fixed template, not user input
    wrapper = _wrappers[key] = jit(ns[name], **(options or {}))
  return wrapper


def call_staged(libfn, args: tuple, kwargs: dict, backend: str | None = None, options: dict | None = None):
  """Run a Parakeet library function (`parakeet.map` ...) from Python by
  compiling a small wrapper for this call shape."""
  wrapper = staged_wrapper(libfn, args, kwargs, options)
  if backend is not None:
    kwargs = {**kwargs, "_backend": backend}
  return wrapper(*args, **kwargs)


def record(cls):
  """Optional class decorator marking a Python class as a compile-time Parakeet value record.

  Ordinary user-defined Python classes already work automatically inside `@par.jit`
  without `@par.record`, `@dataclass`, `__slots__`, or type annotations (even
  fieldless classes with only methods or class attributes). `@par.record` remains
  available as an explicit opt-in marker for documentation or for classes inside
  framework namespaces.
  """
  cls.__parakeet_record__ = True
  invalidate_record_cache(cls)
  return cls


def warn_fallback(message: str) -> None:
  if config.device_fallback == "error":
    raise BackendUnavailable(message)
  if config.device_fallback == "warn":
    warnings.warn(message, FallbackWarning, stacklevel=3)


def __getattr__(name: str):
  if name == "openmp_available":  # probing needs a compiler run, so do it lazily
    return _openmp_available()
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
