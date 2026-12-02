"""Unified memory-hierarchy footprint estimation & out-of-core chunked streaming (#214).

Estimates peak live buffer bytes over operator/lowered IR (both input tensors
and materialized intermediates) and uses proven algebraic properties from
:mod:`parakeet.transforms.algebraic_properties` and
:mod:`parakeet.transforms.algebraic_graph` to automatically strip-mine large
maps, associative reductions, and associative prefix scans into chunks that
stay within ``parakeet.config.vram_budget_bytes``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..config import config
from ..ndtypes import BufType
from ..syntax import ir

_stream_state = threading.local()


@dataclass(frozen=True)
class BufferFootprint:
  name: str
  nbytes: int
  kind: str  # "input" | "intermediate"
  first_stmt: int
  last_stmt: int


@dataclass(frozen=True)
class FootprintReport:
  peak_bytes: int
  input_bytes: int
  peak_temp_bytes: int
  buffers: tuple[BufferFootprint, ...]

  def top_buffers(self, k: int = 5) -> tuple[BufferFootprint, ...]:
    return tuple(sorted(self.buffers, key=lambda b: -b.nbytes)[:k])

  def format(self) -> str:
    mb = 1024 * 1024
    lines = [
      f"FootprintReport(peak={self.peak_bytes / mb:.2f} MiB, "
      f"inputs={self.input_bytes / mb:.2f} MiB, peak_temps={self.peak_temp_bytes / mb:.2f} MiB)"
    ]
    for b in self.top_buffers(6):
      lines.append(f"  {b.kind:12s} {b.name}: {b.nbytes / mb:.2f} MiB ({b.nbytes:,} bytes)")
    return "\n".join(lines)


def _eval_int_expr(e: ir.Expr, env: dict[int, int]) -> int | None:
  """Evaluate a scalar integer expression from known runtime/sample dimension values."""
  if isinstance(e, ir.Const):
    return int(e.value)
  if isinstance(e, ir.Var):
    return env.get(e.uid)
  if isinstance(e, ir.Cast):
    return _eval_int_expr(e.arg, env)
  if isinstance(e, ir.Prim):
    vals = [_eval_int_expr(a, env) for a in e.args]
    if any(v is None for v in vals):
      return None
    if e.op == "add":
      return vals[0] + vals[1]  # type: ignore[operator]
    if e.op == "sub":
      return vals[0] - vals[1]  # type: ignore[operator]
    if e.op == "mul":
      return vals[0] * vals[1]  # type: ignore[operator]
    if e.op == "floordiv" and vals[1]:
      return vals[0] // vals[1]  # type: ignore[operator]
    if e.op == "max":
      return max(vals[0], vals[1])  # type: ignore[type-var]
    if e.op == "min":
      return min(vals[0], vals[1])  # type: ignore[type-var]
    if e.op == "neg":
      return -vals[0]  # type: ignore[operator]
  return None


def estimate_peak_footprint(fn: ir.Function, leaves: list | None = None) -> FootprintReport:
  """Estimate peak live buffer bytes (inputs + intermediates) for ``fn``.

  Uses exact runtime shapes when ``leaves`` are provided, falling back to
  ``fn.dim_samples`` for offline inspection.
  """
  env: dict[int, int] = dict(fn.dim_samples)
  input_bufs: list[BufferFootprint] = []
  n_stmts = max(len(fn.body), 1)

  # Bind parameter shapes & compute input bytes
  for idx, p in enumerate(fn.params):
    if isinstance(p, ir.ArrayParam):
      elt_bytes = p.buf.type.elt.itemsize
      if leaves is not None and idx < len(leaves):
        lv = leaves[idx]
        shape = getattr(lv, "shape", ())
        for v, dim in zip(p.shape, shape):
          env[v.uid] = int(dim)
        nbytes = int(np.prod(shape, dtype=np.int64)) * elt_bytes if shape else elt_bytes
      else:
        dims = [env.get(v.uid) for v in p.shape]
        if all(d is not None for d in dims):
          nbytes = int(np.prod(dims, dtype=np.int64)) * elt_bytes if dims else elt_bytes
        else:
          nbytes = 0
      input_bufs.append(BufferFootprint(p.buf.name, max(nbytes, 0), "input", 0, n_stmts))
    elif isinstance(p, ir.Var) and leaves is not None and idx < len(leaves):
      lv = leaves[idx]
      if isinstance(lv, (int, np.integer, bool, np.bool_)):
        env[p.uid] = int(lv)

  # Propagate scalar integer Assigns and collect top-level Alloc sizes + lifetimes
  alloc_bytes: dict[int, tuple[str, int, int]] = {}  # uid -> (name, nbytes, alloc_stmt_idx)
  last_use: dict[int, int] = {}

  for st_idx, s in enumerate(fn.body):
    if isinstance(s, ir.Assign) and not isinstance(s.var.type, BufType):
      v = _eval_int_expr(s.value, env)
      if v is not None:
        env[s.var.uid] = v
    elif isinstance(s, ir.Alloc) and not s.stack:
      cnt = _eval_int_expr(s.count, env)
      nbytes = max(int(cnt), 0) * s.var.type.elt.itemsize if cnt is not None else 0
      alloc_bytes[s.var.uid] = (s.var.name, nbytes, st_idx)
      last_use[s.var.uid] = st_idx

    # Record buffer reads/writes/releases to bound live intervals
    for sub in ir.walk_stmts([s]):
      if isinstance(sub, ir.Release):
        if sub.var.uid in alloc_bytes:
          last_use[sub.var.uid] = st_idx
      elif isinstance(sub, ir.Store):
        if sub.buf.uid in alloc_bytes:
          last_use[sub.buf.uid] = st_idx
      for e in ir.stmt_exprs(sub):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var) and x.uid in alloc_bytes:
            last_use[x.uid] = st_idx

  # Escaping results stay live until function exit
  for r in fn.results:
    if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var) and r.buf.uid in alloc_bytes:
      last_use[r.buf.uid] = n_stmts
    elif isinstance(r, ir.Var) and r.uid in alloc_bytes:
      last_use[r.uid] = n_stmts

  temp_bufs = [
    BufferFootprint(name, nbytes, "intermediate", start, last_use.get(uid, start))
    for uid, (name, nbytes, start) in alloc_bytes.items()
  ]

  # Sweep-line exact peak live bytes across statement timeline
  input_total = sum(b.nbytes for b in input_bufs)
  events: list[tuple[int, int]] = []
  for b in temp_bufs:
    if b.nbytes > 0:
      events.append((b.first_stmt, b.nbytes))
      events.append((b.last_stmt + 1, -b.nbytes))
  events.sort(key=lambda item: (item[0], item[1]))
  cur_temp = 0
  peak_temp = 0
  for _, delta in events:
    cur_temp += delta
    if cur_temp > peak_temp:
      peak_temp = cur_temp

  return FootprintReport(
    peak_bytes=input_total + peak_temp,
    input_bytes=input_total,
    peak_temp_bytes=peak_temp,
    buffers=tuple([*input_bufs, *temp_bufs]),
  )


def estimate_memory_footprint(fn, *args, backend: str | None = None) -> FootprintReport:
  """Compile ``fn`` (without executing) for ``args`` and report its estimated peak live memory footprint."""
  from ..api import jit

  jfn = fn if isinstance(fn, jit) else jit(fn)
  spec, leaves, _ = jfn._prepare(args, {}, backend or jfn.backend or config.backend)
  return estimate_peak_footprint(spec.function, leaves)


_ASSOC_NUMPY_COMBINERS = {
  "add": np.add,
  "mul": np.multiply,
  "max": np.maximum,
  "min": np.minimum,
  "logaddexp": np.logaddexp,
  "logaddexp2": np.logaddexp2,
  "bitand": np.bitwise_and,
  "bitor": np.bitwise_or,
  "bitxor": np.bitwise_xor,
  "and": np.logical_and,
  "or": np.logical_or,
}

_SUMMARY_CACHE: dict[tuple, Any] = {}


def _expr_uses_tainted_value(e: ir.Expr, tainted: set[int]) -> bool:
  """True if ``e`` uses any uid in ``tainted`` as a data value (ignoring ``Load.index``)."""
  stack = [e]
  while stack:
    cur = stack.pop()
    if isinstance(cur, ir.Var):
      if cur.uid in tainted:
        return True
    elif isinstance(cur, ir.Load):
      # The address computation in cur.index is structural indexing, not a data value.
      continue
    elif isinstance(cur, (ir.Prim, ir.RtCall)):
      stack.extend(cur.args)
    elif isinstance(cur, ir.Cast):
      stack.append(cur.arg)
  return False


def _uses_leading_extent_or_coord_as_value(fn: ir.Function, slice_mask: list[bool]) -> bool:
  """True if the sliced leading extent ``N`` or axis-0 coordinate flows into any data value or branch.

  Prevents chunked streaming from silently altering functions like ``x + x.shape[0]``,
  ``x.mean()``, or ``x + np.arange(len(x))`` that depend on full ``N`` or global row index.
  """
  tainted: set[int] = set()
  n0_uids: set[int] = set()
  for idx, p in enumerate(fn.params):
    if idx < len(slice_mask) and slice_mask[idx] and isinstance(p, ir.ArrayParam) and p.shape:
      tainted.add(p.shape[0].uid)
      n0_uids.add(p.shape[0].uid)
  if not tainted:
    return False

  def _scan_block(stmts: list[ir.Stmt], cur_tainted: set[int]) -> bool:
    for s in stmts:
      if isinstance(s, ir.Assign):
        if _expr_uses_tainted_value(s.value, cur_tainted):
          cur_tainted.add(s.var.uid)
          if isinstance(s.value, ir.Var) and s.value.uid in n0_uids:
            n0_uids.add(s.var.uid)
      elif isinstance(s, ir.Store):
        if _expr_uses_tainted_value(s.value, cur_tainted):
          return True
      elif isinstance(s, ir.If):
        if _expr_uses_tainted_value(s.cond, cur_tainted):
          return True
        if _scan_block(s.then, set(cur_tainted)) or _scan_block(s.orelse, set(cur_tainted)):
          return True
      elif isinstance(s, ir.IndexMap):
        inner_tainted = set(cur_tainted)
        if s.shape and isinstance(s.shape[0], ir.Var) and s.shape[0].uid in n0_uids:
          inner_tainted.add(s.index[0].uid)
        if _scan_block(s.body, inner_tainted):
          return True
      elif isinstance(s, ir.IndexReduce):
        inner_tainted = set(cur_tainted)
        for d, v in zip(s.shape, s.index):
          if isinstance(d, ir.Var) and d.uid in n0_uids:
            inner_tainted.add(v.uid)
        if _scan_block(s.pre, inner_tainted):
          return True
        if s.where is not None and _expr_uses_tainted_value(s.where, inner_tainted):
          return True
        if _scan_block(s.body, inner_tainted):
          return True
        for f in s.folds:
          for e in (f.value, f.init, f.combined):
            if e is not None and _expr_uses_tainted_value(e, inner_tainted):
              return True
          if _scan_block(f.combine, inner_tainted):
            return True
          for c in f.carries:
            for e in (c.value, c.init, c.combined):
              if e is not None and _expr_uses_tainted_value(e, inner_tainted):
                return True
      elif isinstance(s, ir.IndexScan):
        inner_tainted = set(cur_tainted)
        if isinstance(s.n, ir.Var) and s.n.uid in n0_uids:
          inner_tainted.add(s.index.uid)
        if _scan_block(s.body, inner_tainted):
          return True
        f = s.fold
        for e in (f.value, f.init, f.combined):
          if e is not None and _expr_uses_tainted_value(e, inner_tainted):
            return True
        if _scan_block(f.combine, inner_tainted) or _scan_block(s.emit, inner_tainted):
          return True
      elif isinstance(s, ir.IndexScatter):
        if _scan_block(s.body, set(cur_tainted)):
          return True
        if s.where is not None and _expr_uses_tainted_value(s.where, cur_tainted):
          return True
        for u in s.updates:
          if _expr_uses_tainted_value(u.value, cur_tainted):
            return True
      elif isinstance(s, ir.IndexFilter):
        if _scan_block(s.body, set(cur_tainted)) or _expr_uses_tainted_value(s.keep, cur_tainted):
          return True
      elif isinstance(s, ir.IndexExpand):
        if _scan_block(s.count_body, set(cur_tainted)) or _expr_uses_tainted_value(s.count, cur_tainted):
          return True
        if _scan_block(s.emit_body, set(cur_tainted)):
          return True
        for _, val in s.values:
          if _expr_uses_tainted_value(val, cur_tainted):
            return True
      elif isinstance(s, (ir.ForRange, ir.While)):
        if _scan_block(s.body, set(cur_tainted)):
          return True
    return False

  if _scan_block(fn.body, tainted):
    return True
  for r in fn.results:
    if isinstance(r, ir.Expr) and _expr_uses_tainted_value(r, tainted):
      return True
  return False


def _is_axis0_row_independent(fn: ir.Function, slice_mask: list[bool]) -> bool:
  """Sound static check: output row ``i`` depends exclusively on sliced inputs' row ``i``.

  Inductively tracks the set of buffers whose axis 0 is aligned with the leading
  dimension ``N``: every ``Load`` from an aligned buffer must index axis 0 solely
  with the enclosing top-level ``IndexMap``'s ``index[0]``, and every ``Store``
  into a derived buffer must likewise write at axis 0 == ``index[0]``.
  """
  from ..syntax.clone import subst_expr
  from .algebraic_graph import _extract_nd_axis_coords

  # Collect initial aligned buffer uids & ranks from sliced ArrayParams
  aligned_rank: dict[int, int] = {}
  n0_uids: set[int] = set()
  for idx, p in enumerate(fn.params):
    if idx < len(slice_mask) and slice_mask[idx] and isinstance(p, ir.ArrayParam) and len(p.shape) >= 1:
      aligned_rank[p.buf.uid] = len(p.shape)
      n0_uids.add(p.shape[0].uid)
  if not aligned_rank:
    return False

  # Only pure straight-line sequences of Alloc / Assign / Check / Incref / IndexMap are proven row-independent
  for s in fn.body:
    if isinstance(s, (ir.Assign, ir.Alloc, ir.Check, ir.Comment, ir.Release, ir.ReleaseScope, ir.Incref)):
      if isinstance(s, ir.Assign) and isinstance(s.value, ir.Var):
        if isinstance(s.var.type, BufType) and s.value.uid in aligned_rank:
          aligned_rank[s.var.uid] = aligned_rank[s.value.uid]
        elif s.value.uid in n0_uids:
          n0_uids.add(s.var.uid)
      continue
    if not isinstance(s, ir.IndexMap) or s.ordered or len(s.shape) < 1:
      return False
    # Map's axis 0 must match the sliced leading extent N
    if not (isinstance(s.shape[0], ir.Var) and s.shape[0].uid in n0_uids):
      # If this map doesn't touch any aligned buffer at all (e.g. preprocessing fixed weights W), it's fine
      touches = any(
        isinstance(x, ir.Var) and x.uid in aligned_rank
        for sub in ir.walk_stmts(s.body)
        for e in ir.stmt_exprs(sub)
        for x in ir.walk_expr(e)
      )
      if touches:
        return False
      continue

    i0_uid = s.index[0].uid
    all_coords: set[int] = {v.uid for v in s.index}
    local_defs: dict[int, ir.Expr] = {}
    for sub in ir.walk_stmts(s.body):
      if isinstance(sub, (ir.IndexMap, ir.IndexReduce, ir.IndexScatter)):
        all_coords.update(v.uid for v in sub.index)
      elif isinstance(sub, ir.IndexScan):
        all_coords.add(sub.index.uid)
      elif isinstance(sub, ir.ForRange):
        all_coords.add(sub.var.uid)
      elif isinstance(sub, ir.Assign) and not isinstance(sub.var.type, BufType):
        local_defs[sub.var.uid] = sub.value

    def _resolve_index(e: ir.Expr) -> ir.Expr:
      cur = e
      for _ in range(4):
        nxt = subst_expr(cur, local_defs)
        if nxt is cur:
          break
        cur = nxt
      return cur

    # Every Load from an aligned buffer must address its axis 0 exclusively via i0_uid
    for sub in ir.walk_stmts(s.body):
      for e in ir.stmt_exprs(sub):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned_rank:
            ax_map = _extract_nd_axis_coords(_resolve_index(x.index), all_coords, aligned_rank[x.buf.uid])
            if ax_map.get(0) != {i0_uid}:
              return False
      if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
        rank = len(s.shape)
        ax_map = _extract_nd_axis_coords(_resolve_index(sub.index), all_coords, rank)
        if ax_map.get(0) != {i0_uid}:
          return False
        aligned_rank[sub.buf.uid] = rank

  # Every ArrayResult must be an aligned buffer with leading dim in n0_uids
  if not fn.results:
    return False
  for r in fn.results:
    if not isinstance(r, ir.ArrayResult):
      return False
    if not (isinstance(r.buf, ir.Var) and r.buf.uid in aligned_rank):
      return False
    if not (r.shape and isinstance(r.shape[0], ir.Var) and r.shape[0].uid in n0_uids):
      return False
  return True


def _cached_algebraic_summary(fn, args: tuple, slice_mask: list[bool]):
  from .algebraic_properties import _elaborate_no_jit, inspect_algebraic_properties

  sig_key = (
    fn.__code__,
    tuple(slice_mask),
    tuple(
      (
        type(a).__name__,
        getattr(a, "ndim", None),
        str(getattr(a, "dtype", None)),
        a.shape[1:] if isinstance(a, np.ndarray) and m else getattr(a, "shape", None),
      )
      for a, m in zip(args, slice_mask, strict=True)
    ),
  )
  cached = _SUMMARY_CACHE.get(sig_key)
  if cached is not None:
    return cached
  # Shrink only sliced axis 0 so inner contraction/reshape dimensions stay exact
  tiny_args = []
  for a, do_slice in zip(args, slice_mask, strict=True):
    if isinstance(a, np.ndarray) and do_slice and a.ndim >= 1:
      tiny_shape = (min(int(a.shape[0]), 4), *a.shape[1:])
      tiny_args.append(np.zeros(tiny_shape, dtype=a.dtype))
    elif isinstance(a, np.ndarray):
      tiny_args.append(np.zeros(a.shape, dtype=a.dtype))
    else:
      tiny_args.append(a)
  try:
    summary = inspect_algebraic_properties(fn, *tiny_args)
    el, _, _ = _elaborate_no_jit(fn, tuple(tiny_args), {})
    result = (summary, el.function)
  except Exception:  # noqa: BLE001 - fall back to non-streamable diagnostic on opaque inputs
    result = (None, None)
  _SUMMARY_CACHE[sig_key] = result
  return result


def _fmt_bytes(n: int) -> str:
  if n >= 1024**3:
    return f"{n / 1024**3:.2f} GiB"
  if n >= 1024**2:
    return f"{n / 1024**2:.2f} MiB"
  if n >= 1024:
    return f"{n / 1024:.1f} KiB"
  return f"{n} B"


def _budget_error(fn_name: str, report: FootprintReport, budget: int, reason: str) -> MemoryError:
  top = ", ".join(f"{b.name} ({b.kind}, {_fmt_bytes(b.nbytes)})" for b in report.top_buffers(4) if b.nbytes > 0)
  return MemoryError(
    f"{fn_name}() estimated peak live memory {_fmt_bytes(report.peak_bytes)} exceeds "
    f"vram_budget_bytes={_fmt_bytes(budget)} ({reason}). "
    f"Largest live buffers: {top or 'none'}."
  )


def _identify_stream_args(args: tuple) -> tuple[int, list[bool]] | None:
  """Identify a shared leading axis-0 extent ``N > 1`` across the largest input arrays."""
  arr_entries = [(i, a) for i, a in enumerate(args) if isinstance(a, np.ndarray) and a.ndim >= 1 and a.shape[0] > 1]
  if not arr_entries:
    return None
  # Largest array determines the primary leading batch/row dimension N
  _, largest = max(arr_entries, key=lambda item: item[1].nbytes)
  n0 = int(largest.shape[0])
  slice_mask = [isinstance(a, np.ndarray) and a.ndim >= 1 and int(a.shape[0]) == n0 for a in args]
  return n0, slice_mask


def _slice_args(args: tuple, slice_mask: list[bool], start: int, stop: int) -> tuple:
  return tuple(a[start:stop] if do_slice else a for a, do_slice in zip(args, slice_mask, strict=True))


def _choose_chunk_rows(
  spec_fn: ir.Function,
  args: tuple,
  slice_mask: list[bool],
  n0: int,
  budget: int,
  full_peak: int,
) -> int | None:
  """Select the largest axis-0 chunk size whose estimated peak live bytes stay within ``budget``."""
  if full_peak <= 0:
    return n0
  est = max(1, int(n0 * (budget / full_peak) * 0.85))
  chunk = min(n0 - 1, est)
  while chunk >= 1:
    sample_args = _slice_args(args, slice_mask, 0, chunk)
    sample_leaves = list(sample_args)
    rep = estimate_peak_footprint(spec_fn, sample_leaves)
    if rep.peak_bytes <= budget:
      return chunk
    if chunk == 1:
      return None
    chunk = max(1, chunk // 2)
  return None


def _run_chunk_direct(jfn, chunk_args: tuple, backend_name: str):
  prev = getattr(_stream_state, "active", False)
  _stream_state.active = True
  try:
    spec, leaves, fixups = jfn._prepare(chunk_args, {}, backend_name)
    res = spec._run(leaves)
    for original, converted in fixups:
      if original.flags.writeable:
        np.copyto(original, converted, casting="unsafe")
    return res
  finally:
    _stream_state.active = prev


def run_with_vram_budget(jfn, args: tuple, backend_name: str):
  """Execute ``jfn(*args)`` honoring ``config.vram_budget_bytes``.

  - Fits within budget: executes directly with zero chunking overhead.
  - Exceeds budget & algebraically streamable (pointwise axis-0 map, associative
    axis-0/total reduction, or associative axis-0 prefix scan): automatically
    streams chunks along axis 0 keeping peak working set within budget.
  - Exceeds budget & unstreamable: raises a clear diagnostic :class:`MemoryError`.
  """
  if getattr(_stream_state, "active", False):
    return _run_chunk_direct(jfn, args, backend_name)

  budget = int(config.vram_budget_bytes)
  spec, leaves, fixups = jfn._prepare(args, {}, backend_name)
  report = estimate_peak_footprint(spec.function, leaves)
  if report.peak_bytes <= budget:
    res = spec._run(leaves)
    for original, converted in fixups:
      if original.flags.writeable:
        np.copyto(original, converted, casting="unsafe")
    return res

  # Only pure ndarray/scalar positional calls are auto-streamed
  if not all(isinstance(a, (np.ndarray, int, float, bool, np.generic)) for a in args):
    raise _budget_error(jfn.fn.__name__, report, budget, "non-array container arguments cannot be chunk-streamed")

  stream_info = _identify_stream_args(args)
  if stream_info is None:
    raise _budget_error(jfn.fn.__name__, report, budget, "no streamable leading axis found")
  n0, slice_mask = stream_info

  summary, elab_fn = _cached_algebraic_summary(jfn.fn, args, slice_mask)
  if summary is None or elab_fn is None:
    raise _budget_error(jfn.fn.__name__, report, budget, "algebraic streamability could not be proven")

  if _uses_leading_extent_or_coord_as_value(elab_fn, slice_mask):
    raise _budget_error(
      jfn.fn.__name__,
      report,
      budget,
      "computation depends on the full leading extent or global row index and cannot be chunk-streamed",
    )

  from .algebraic_graph import RecurrenceExpr, ReduceExpr
  from .algebraic_properties import PrimarySummary

  # Determine streamable algebraic mode
  mode: str | None = None
  combine_op: str | None = None

  # Mode 1: Pointwise / row-independent along axis 0 (single array or flat tuple of aligned arrays)
  if (isinstance(summary.output, PrimarySummary) and 0 in summary.output.pointwise_axes) or _is_axis0_row_independent(
    elab_fn, slice_mask
  ):
    mode = "map"
  elif summary.graph is not None and len(summary.graph.outputs) == 1:
    out_id = summary.graph.outputs[0]
    out_node = summary.graph.nodes.get(out_id)
    # Mode 2: Single associative reduction over axis 0 (or full reduction)
    if isinstance(out_node, ReduceExpr):
      op_name = (
        out_node.op
        if out_node.op in _ASSOC_NUMPY_COMBINERS
        else (out_node.law.canonical_op if out_node.law is not None else None)
      )
      if op_name in _ASSOC_NUMPY_COMBINERS and (
        (out_node.law is not None and out_node.law.associative) or out_node.op in _ASSOC_NUMPY_COMBINERS
      ):
        # Verify axis 0 is eliminated on every sliced input (and no un-sliced reduction dependency breaks linearity)
        elim_by_src = dict(out_node.eliminated_source_axes)
        if not elim_by_src or all(0 in axes for axes in elim_by_src.values()):
          mode = "reduce"
          combine_op = op_name
    # Mode 3: Single associative 1D prefix scan along axis 0
    elif isinstance(out_node, RecurrenceExpr) and out_node.offsets == ((-1,),) and len(out_node.causal_axes) == 1:
      op_name = (
        out_node.op
        if out_node.op in _ASSOC_NUMPY_COMBINERS
        else (out_node.law.canonical_op if out_node.law is not None else None)
      )
      if op_name in _ASSOC_NUMPY_COMBINERS and (
        (out_node.law is not None and out_node.law.associative) or out_node.op in _ASSOC_NUMPY_COMBINERS
      ):
        # Ensure causal axis is axis 0 (no kept axes before it, or rank == 1)
        if len(out_node.kept_axes) == 0:
          mode = "scan"
          combine_op = op_name

  if mode is None:
    raise _budget_error(
      jfn.fn.__name__,
      report,
      budget,
      "operation is neither pointwise along axis 0 nor a proven associative axis-0 reduction/scan",
    )

  chunk_rows = _choose_chunk_rows(spec.function, args, slice_mask, n0, budget, report.peak_bytes)
  if chunk_rows is None:
    raise _budget_error(
      jfn.fn.__name__,
      report,
      budget,
      "even a 1-row chunk exceeds vram_budget_bytes (fixed weights or intermediates too large)",
    )

  if mode == "map":
    out_arr = None
    out_tuple: list[np.ndarray] | None = None
    for start in range(0, n0, chunk_rows):
      stop = min(start + chunk_rows, n0)
      part = _run_chunk_direct(jfn, _slice_args(args, slice_mask, start, stop), backend_name)
      if isinstance(part, tuple):
        leaves_part = [np.asarray(p) for p in part]
        if out_tuple is None:
          out_tuple = [np.empty((n0, *lp.shape[1:]), dtype=lp.dtype) for lp in leaves_part]
        for dst, lp in zip(out_tuple, leaves_part, strict=True):
          dst[start:stop] = lp
      else:
        part_np = np.asarray(part)
        if out_arr is None:
          out_arr = np.empty((n0, *part_np.shape[1:]), dtype=part_np.dtype)
        out_arr[start:stop] = part_np
    return tuple(out_tuple) if out_tuple is not None else out_arr

  if mode == "reduce":
    combiner = _ASSOC_NUMPY_COMBINERS[combine_op]  # type: ignore[index]
    acc = None
    for start in range(0, n0, chunk_rows):
      stop = min(start + chunk_rows, n0)
      part = _run_chunk_direct(jfn, _slice_args(args, slice_mask, start, stop), backend_name)
      acc = part if acc is None else combiner(acc, part)
    return acc

  # mode == "scan"
  combiner = _ASSOC_NUMPY_COMBINERS[combine_op]  # type: ignore[index]
  out_arr = None
  carry = None
  for start in range(0, n0, chunk_rows):
    stop = min(start + chunk_rows, n0)
    part = np.asarray(_run_chunk_direct(jfn, _slice_args(args, slice_mask, start, stop), backend_name))
    if carry is not None:
      part = combiner(carry, part)
    if out_arr is None:
      out_arr = np.empty((n0, *part.shape[1:]), dtype=part.dtype)
    out_arr[start:stop] = part
    carry = part[-1]
  return out_arr
