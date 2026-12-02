"""Unified memory-hierarchy footprint estimation & out-of-core chunked streaming (#214).

Estimates peak live buffer bytes over operator/lowered IR (both input tensors
and materialized intermediates) and uses proven algebraic properties from
:mod:`parakeet.transforms.algebraic_properties` and
:mod:`parakeet.transforms.algebraic_graph` to automatically strip-mine large
maps, associative reductions, and associative prefix scans into chunks that
stay within ``parakeet.config.vram_budget_bytes``.
"""

from __future__ import annotations

import math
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


def _analyze_body_footprint(
  body: list[ir.Stmt],
  results: list,
  env: dict[int, int],
  subfunctions: list[ir.Function],
  prefix: str = "",
) -> tuple[int, list[BufferFootprint], list[int], list[int | None]]:
  """Analyze peak temp bytes, buffer footprints, and escaping output sizes/values for a function or subfunction body."""
  n_stmts = max(len(body), 1)
  alloc_bytes: dict[int, tuple[str, int, int]] = {}  # uid -> (name, nbytes, alloc_stmt_idx)
  last_use: dict[int, int] = {}
  extra_events: list[tuple[int, int]] = []
  sub_local_bufs: list[BufferFootprint] = []

  for st_idx, s in enumerate(body):
    if isinstance(s, ir.Assign) and not isinstance(s.var.type, BufType):
      v = _eval_int_expr(s.value, env)
      if v is not None:
        env[s.var.uid] = v
    elif isinstance(s, ir.Alloc) and not s.stack:
      cnt = _eval_int_expr(s.count, env)
      nbytes = max(int(cnt), 0) * s.var.type.elt.itemsize if cnt is not None else 0
      alloc_bytes[s.var.uid] = (f"{prefix}{s.var.name}", nbytes, st_idx)
      last_use[s.var.uid] = st_idx
    elif isinstance(s, ir.CallSub) and 0 <= s.sub_idx < len(subfunctions):
      sub = subfunctions[s.sub_idx]
      sub_env: dict[int, int] = dict(sub.dim_samples)
      for a, sp in zip(s.args, sub.params):
        if isinstance(sp, ir.Var) and not isinstance(sp.type, BufType):
          val = _eval_int_expr(a, env)
          if val is not None:
            sub_env[sp.uid] = val
      sub_peak, sub_bufs, out_sizes, out_vals = _analyze_body_footprint(
        sub.body, sub.results, sub_env, subfunctions, prefix=f"{prefix}sub{s.sub_idx}."
      )
      escaping_bytes = 0
      for out_v, r_size, r_val in zip(s.outs, out_sizes, out_vals):
        if isinstance(out_v.type, BufType) and r_size > 0:
          alloc_bytes[out_v.uid] = (f"{prefix}{out_v.name}", r_size, st_idx)
          last_use[out_v.uid] = st_idx
          escaping_bytes += r_size
        elif not isinstance(out_v.type, BufType) and r_val is not None:
          env[out_v.uid] = r_val
      extra_transient = max(sub_peak - escaping_bytes, 0)
      if extra_transient > 0:
        extra_events.append((st_idx, extra_transient))
        extra_events.append((st_idx + 1, -extra_transient))
      sub_out_names = {f"{prefix}sub{s.sub_idx}.{r.name}" for r in sub.results if isinstance(r, ir.Var)}
      for sb in sub_bufs:
        if sb.name not in sub_out_names and sb.nbytes > 0:
          sub_local_bufs.append(BufferFootprint(sb.name, sb.nbytes, "intermediate", st_idx, st_idx))

    # Record buffer reads/writes/releases to bound live intervals
    for sub_s in ir.walk_stmts([s]):
      if isinstance(sub_s, ir.Release):
        if sub_s.var.uid in alloc_bytes:
          last_use[sub_s.var.uid] = st_idx
      elif isinstance(sub_s, ir.Store):
        if sub_s.buf.uid in alloc_bytes:
          last_use[sub_s.buf.uid] = st_idx
      for e in ir.stmt_exprs(sub_s):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var) and x.uid in alloc_bytes:
            last_use[x.uid] = st_idx

  # Escaping results stay live until function/subfunction exit
  out_sizes_res: list[int] = []
  out_vals_res: list[int | None] = []
  for r in results:
    if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
      if r.buf.uid in alloc_bytes:
        last_use[r.buf.uid] = n_stmts
        out_sizes_res.append(alloc_bytes[r.buf.uid][1])
      else:
        out_sizes_res.append(0)
      out_vals_res.append(None)
    elif isinstance(r, ir.Var):
      if r.uid in alloc_bytes:
        last_use[r.uid] = n_stmts
        out_sizes_res.append(alloc_bytes[r.uid][1])
        out_vals_res.append(None)
      else:
        out_sizes_res.append(0)
        out_vals_res.append(_eval_int_expr(r, env) if not isinstance(r.type, BufType) else None)
    else:
      out_sizes_res.append(0)
      out_vals_res.append(_eval_int_expr(r, env) if isinstance(r, ir.Expr) else None)

  temp_bufs = [
    BufferFootprint(name, nbytes, "intermediate", start, last_use.get(uid, start))
    for uid, (name, nbytes, start) in alloc_bytes.items()
  ]

  # Sweep-line exact peak live bytes across statement timeline
  events: list[tuple[int, int]] = list(extra_events)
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

  return peak_temp, [*temp_bufs, *sub_local_bufs], out_sizes_res, out_vals_res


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

  peak_temp, temp_bufs, _, _ = _analyze_body_footprint(fn.body, fn.results, env, fn.subfunctions)
  input_total = sum(b.nbytes for b in input_bufs)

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


def _strip_int_cast(e: ir.Expr) -> ir.Expr:
  while isinstance(e, ir.Cast) and getattr(e.type, "kind", "") in ("i", "u"):
    e = e.arg
  return e


def _expr_key(e: ir.Expr) -> tuple:
  e = _strip_int_cast(e)
  if isinstance(e, ir.Const):
    v = e.value
    if isinstance(v, bool):
      return ("b", v)
    if isinstance(v, (int, np.integer)):
      return ("i", int(v))
    if isinstance(v, (float, np.floating)):
      fv = float(v)
      return ("f", "nan") if math.isnan(fv) else ("f", fv)
    return ("c", repr(v))
  if isinstance(e, ir.Var):
    return ("v", e.uid)
  if isinstance(e, ir.Prim):
    args = tuple(_expr_key(a) for a in e.args)
    if e.op in ("add", "mul", "min", "max", "and", "or", "bitand", "bitor", "bitxor", "eq", "ne"):
      args = tuple(sorted(args))
    return ("p", e.op, args)
  if isinstance(e, ir.Cast):
    return ("cast", str(e.type), _expr_key(e.arg))
  return ("other", id(e))


def _mul_factors(e: ir.Expr) -> tuple[tuple, ...]:
  """Flatten nested multiplications into a sorted multiset of canonical factor keys (dropping *1)."""
  e = _strip_int_cast(e)
  if isinstance(e, ir.Prim) and e.op == "mul":
    return tuple(sorted(_mul_factors(e.args[0]) + _mul_factors(e.args[1])))
  if isinstance(e, ir.Const) and isinstance(e.value, (int, np.integer)) and not isinstance(e.value, bool):
    if int(e.value) == 1:
      return ()
  return (_expr_key(e),)


def _flatten_add_terms(e: ir.Expr, depth: int = 0) -> list[ir.Expr]:
  """Flatten additive terms, distributing top-level products over sums for Horner ND indices."""
  e = _strip_int_cast(e)
  if depth > 12:
    return [e]
  if isinstance(e, ir.Prim) and e.op == "add":
    return _flatten_add_terms(e.args[0], depth + 1) + _flatten_add_terms(e.args[1], depth + 1)
  if isinstance(e, ir.Prim) and e.op == "mul":
    lhs = _strip_int_cast(e.args[0])
    rhs = _strip_int_cast(e.args[1])
    if isinstance(lhs, ir.Prim) and lhs.op == "add":
      return _flatten_add_terms(ir.Prim("mul", (lhs.args[0], rhs), e.type), depth + 1) + _flatten_add_terms(
        ir.Prim("mul", (lhs.args[1], rhs), e.type), depth + 1
      )
    if isinstance(rhs, ir.Prim) and rhs.op == "add":
      return _flatten_add_terms(ir.Prim("mul", (lhs, rhs.args[0]), e.type), depth + 1) + _flatten_add_terms(
        ir.Prim("mul", (lhs, rhs.args[1]), e.type), depth + 1
      )
  return [e]


def _multiset_contains(haystack: tuple[tuple, ...], needle: tuple[tuple, ...]) -> bool:
  if not needle:
    return False
  rem = list(haystack)
  for item in needle:
    try:
      rem.remove(item)
    except ValueError:
      return False
  return True


def _expr_mentions_any(e: ir.Expr, uids: set[int]) -> bool:
  return any(isinstance(x, ir.Var) and x.uid in uids for x in ir.walk_expr(e))


def _expr_has_load(e: ir.Expr) -> bool:
  return any(isinstance(x, ir.Load) for x in ir.walk_expr(e))


def _shape_row_stride_factors(shape: tuple[ir.Expr, ...], scalar_defs: dict[int, ir.Expr]) -> tuple[tuple, ...]:
  """Canonical multiplicative factors of the C-contiguous axis-0 row stride ``prod(shape[1:])``."""
  if len(shape) <= 1:
    return ()
  factors: list[tuple] = []
  for d in shape[1:]:
    factors.extend(_mul_factors(_resolve_scalar_expr(d, scalar_defs)))
  return tuple(sorted(factors))


def _collect_single_def_scalars(stmts: list[ir.Stmt]) -> dict[int, ir.Expr]:
  counts: dict[int, int] = {}
  defs: dict[int, ir.Expr] = {}
  for s in ir.walk_stmts(stmts):
    if isinstance(s, ir.Assign) and not isinstance(s.var.type, BufType):
      uid = s.var.uid
      counts[uid] = counts.get(uid, 0) + 1
      defs[uid] = s.value
  return {uid: expr for uid, expr in defs.items() if counts[uid] == 1}


def _resolve_scalar_expr(e: ir.Expr, scalar_defs: dict[int, ir.Expr]) -> ir.Expr:
  from ..syntax.clone import subst_expr

  cur = e
  for _ in range(12):
    nxt = subst_expr(cur, scalar_defs)
    if nxt is cur:
      break
    cur = nxt
  return cur


@dataclass(frozen=True)
class _AlignedBufInfo:
  rank: int
  base_offset_uid: int | None  # ArrayParam.offset.uid, or None for 0-based Alloc
  row_stride_factors: tuple[tuple, ...]  # canonical mul factors of axis-0 stride


def _is_exact_axis0_index(
  index_expr: ir.Expr,
  info: _AlignedBufInfo,
  i0_uid: int,
  n0_uids: set[int],
  scalar_defs: dict[int, ir.Expr],
) -> bool:
  """Strictly verify ``index_expr`` addresses exact axis-0 row ``i0_uid`` (no reversal/shift/stride/wrap)."""
  resolved = _resolve_scalar_expr(index_expr, scalar_defs)
  terms = _flatten_add_terms(resolved)

  # Strip zero constants
  nonzero_terms: list[ir.Expr] = []
  for t in terms:
    st = _strip_int_cast(t)
    if isinstance(st, ir.Const) and isinstance(st.value, (int, np.integer)) and not isinstance(st.value, bool):
      if int(st.value) == 0:
        continue
    nonzero_terms.append(t)

  # Require exact ArrayParam base offset if present
  if info.base_offset_uid is not None:
    off_idx = -1
    for k, t in enumerate(nonzero_terms):
      st = _strip_int_cast(t)
      if isinstance(st, ir.Var) and st.uid == info.base_offset_uid:
        off_idx = k
        break
    if off_idx < 0:
      return False
    nonzero_terms.pop(off_idx)

  # Exactly one additive term may mention i0_uid, and it must equal i0 * row_stride
  i0_set = {i0_uid}
  i0_terms = [t for t in nonzero_terms if _expr_mentions_any(t, i0_set)]
  if len(i0_terms) != 1:
    return False
  expected_factors = tuple(sorted((("v", i0_uid), *info.row_stride_factors)))
  if _mul_factors(i0_terms[0]) != expected_factors:
    return False

  # Remaining intra-row terms must be independent of i0, N, Loads, and must not shift by row_stride
  inner_terms = [t for t in nonzero_terms if not _expr_mentions_any(t, i0_set)]
  if info.rank == 1:
    return len(inner_terms) == 0

  for t in inner_terms:
    if _expr_mentions_any(t, n0_uids) or _expr_has_load(t):
      return False
    if info.row_stride_factors and _multiset_contains(_mul_factors(t), info.row_stride_factors):
      return False
  return True


def _is_exact_identity(expr: ir.Expr | None, op_name: str) -> bool:
  """True iff ``expr`` is None (unseeded) or a constant equal to the exact algebraic identity of ``op_name``."""
  if expr is None:
    return True
  if not isinstance(expr, ir.Const):
    return False
  v = expr.value
  if op_name == "add":
    return not isinstance(v, bool) and v == 0
  if op_name == "mul":
    return not isinstance(v, bool) and v == 1
  if op_name in ("logaddexp", "logaddexp2"):
    return isinstance(v, (float, np.floating)) and math.isinf(float(v)) and float(v) < 0
  if op_name == "max":
    if isinstance(v, bool):
      return v is False
    if isinstance(v, (float, np.floating)):
      return math.isinf(float(v)) and float(v) < 0
    if isinstance(v, (int, np.integer)):
      t = expr.type
      if getattr(t, "kind", "") == "u":
        return int(v) == 0
      if getattr(t, "kind", "") == "i":
        return int(v) == -(1 << (t.itemsize * 8 - 1))
    return False
  if op_name == "min":
    if isinstance(v, bool):
      return v is True
    if isinstance(v, (float, np.floating)):
      return math.isinf(float(v)) and float(v) > 0
    if isinstance(v, (int, np.integer)):
      t = expr.type
      if getattr(t, "kind", "") == "u":
        return int(v) == (1 << (t.itemsize * 8)) - 1
      if getattr(t, "kind", "") == "i":
        return int(v) == (1 << (t.itemsize * 8 - 1)) - 1
    return False
  if op_name == "bitand":
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool) and int(v) == -1
  if op_name in ("bitor", "bitxor"):
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool) and int(v) == 0
  if op_name == "and":
    return isinstance(v, (bool, np.bool_)) and bool(v) is True
  if op_name == "or":
    return isinstance(v, (bool, np.bool_)) and bool(v) is False
  return False


def _init_axis0_context(
  fn: ir.Function, slice_mask: list[bool]
) -> tuple[dict[int, _AlignedBufInfo], set[int], dict[int, ir.Expr]]:
  scalar_defs = _collect_single_def_scalars(fn.body)
  aligned: dict[int, _AlignedBufInfo] = {}
  n0_uids: set[int] = set()
  for idx, p in enumerate(fn.params):
    if idx < len(slice_mask) and slice_mask[idx] and isinstance(p, ir.ArrayParam) and len(p.shape) >= 1:
      if p.strides is None:
        stride_factors = _shape_row_stride_factors(p.shape, scalar_defs)
      elif p.stride_axes is not None and len(p.stride_axes) == len(p.strides):
        by_ax = dict(zip(p.stride_axes, p.strides))
        s0 = by_ax.get(0)
        stride_factors = () if s0 is None else _mul_factors(_resolve_scalar_expr(s0, scalar_defs))
      elif len(p.strides) >= 1:
        stride_factors = _mul_factors(_resolve_scalar_expr(p.strides[0], scalar_defs))
      else:
        continue
      aligned[p.buf.uid] = _AlignedBufInfo(
        rank=len(p.shape),
        base_offset_uid=p.offset.uid,
        row_stride_factors=stride_factors,
      )
      n0_uids.add(p.shape[0].uid)
  return aligned, n0_uids, scalar_defs


def _stmt_touches_aligned(s: ir.Stmt, aligned: dict[int, _AlignedBufInfo]) -> bool:
  for sub in ir.walk_stmts([s]):
    if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var) and sub.buf.uid in aligned:
      return True
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Var) and x.uid in aligned:
          return True
  return False


def _check_axis0_map_stmt(
  s: ir.IndexMap,
  aligned: dict[int, _AlignedBufInfo],
  n0_uids: set[int],
  scalar_defs: dict[int, ir.Expr],
) -> bool:
  """Verify a single ``IndexMap`` is strictly row-independent along axis 0, registering any written aligned bufs."""
  if s.ordered or len(s.shape) < 1:
    return False
  if not (isinstance(s.shape[0], ir.Var) and s.shape[0].uid in n0_uids):
    return not _stmt_touches_aligned(s, aligned)

  i0_uid = s.index[0].uid
  local_defs = dict(scalar_defs)
  local_defs.update(_collect_single_def_scalars(s.body))
  out_info = _AlignedBufInfo(
    rank=len(s.shape),
    base_offset_uid=None,
    row_stride_factors=_shape_row_stride_factors(s.shape, local_defs),
  )

  for sub in ir.walk_stmts(s.body):
    if isinstance(sub, (ir.IndexScatter, ir.IndexFilter, ir.IndexExpand, ir.IndexScan, ir.CallSub)):
      return False
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
          if not _is_exact_axis0_index(x.index, aligned[x.buf.uid], i0_uid, n0_uids, local_defs):
            return False
    if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
      if not _is_exact_axis0_index(sub.index, out_info, i0_uid, n0_uids, local_defs):
        return False
      aligned[sub.buf.uid] = out_info
  return True


def _is_axis0_row_independent(fn: ir.Function, slice_mask: list[bool]) -> bool:
  """Sound static check: output row ``i`` depends exclusively on sliced inputs' row ``i``.

  Inductively tracks the set of buffers whose axis 0 is aligned with the leading
  dimension ``N``: every ``Load`` from an aligned buffer must index axis 0 via the
  exact identity ``index[0] * row_stride + inner``, and every ``Store`` into a
  derived buffer must likewise write at exact row ``index[0]``.
  """
  aligned, n0_uids, scalar_defs = _init_axis0_context(fn, slice_mask)
  if not aligned:
    return False

  for s in fn.body:
    if isinstance(s, (ir.Assign, ir.Alloc, ir.Check, ir.Comment, ir.Release, ir.ReleaseScope, ir.Incref)):
      if isinstance(s, ir.Assign) and isinstance(s.value, ir.Var):
        if isinstance(s.var.type, BufType) and s.value.uid in aligned:
          aligned[s.var.uid] = aligned[s.value.uid]
        elif s.value.uid in n0_uids:
          n0_uids.add(s.var.uid)
      continue
    if not isinstance(s, ir.IndexMap):
      return False
    if not _check_axis0_map_stmt(s, aligned, n0_uids, scalar_defs):
      return False

  if not fn.results:
    return False
  for r in fn.results:
    if not isinstance(r, ir.ArrayResult):
      return False
    if not (isinstance(r.buf, ir.Var) and r.buf.uid in aligned):
      return False
    if not (r.shape and isinstance(r.shape[0], ir.Var) and r.shape[0].uid in n0_uids):
      return False
  return True


def _verify_reduce_stmt(
  red: ir.IndexReduce,
  aligned: dict[int, _AlignedBufInfo],
  n0_uids: set[int],
  scalar_defs: dict[int, ir.Expr],
  combine_op: str,
) -> ir.Var | None:
  """Verify ``red`` is a sound unmasked, identity-seeded axis-0 reduction with exact row loads."""
  if red.where is not None or red.pre or len(red.folds) != 1 or len(red.shape) < 1:
    return None
  fold = red.folds[0]
  if fold.carries or not _is_exact_identity(fold.init, combine_op):
    return None
  if not (isinstance(red.shape[0], ir.Var) and red.shape[0].uid in n0_uids):
    return None
  i0_uid = red.index[0].uid
  local_defs = dict(scalar_defs)
  local_defs.update(_collect_single_def_scalars(red.body))
  for sub in ir.walk_stmts(red.body):
    if isinstance(sub, (ir.IndexReduce, ir.IndexScan, ir.IndexScatter, ir.IndexFilter, ir.IndexExpand, ir.CallSub)):
      return None
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
          if not _is_exact_axis0_index(x.index, aligned[x.buf.uid], i0_uid, n0_uids, local_defs):
            return None
  for e in (fold.value,):
    for x in ir.walk_expr(e):
      if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
        if not _is_exact_axis0_index(x.index, aligned[x.buf.uid], i0_uid, n0_uids, local_defs):
          return None
  return fold.result


def _is_streamable_axis0_reduce(fn: ir.Function, slice_mask: list[bool], combine_op: str) -> bool:
  """Verify ``fn`` is strictly row-independent upstream of a single associative axis-0 reduction."""
  aligned, n0_uids, scalar_defs = _init_axis0_context(fn, slice_mask)
  if not aligned or len(fn.results) != 1:
    return False

  red_result_uid: int | None = None
  red_out_buf_uid: int | None = None

  for s in fn.body:
    if isinstance(s, (ir.Assign, ir.Alloc, ir.Check, ir.Comment, ir.Release, ir.ReleaseScope, ir.Incref)):
      if isinstance(s, ir.Assign):
        if red_result_uid is not None and _expr_mentions_any(s.value, {red_result_uid}):
          # Allow pure alias assignment; reject post-reduction arithmetic
          if isinstance(s.value, ir.Var) and s.value.uid == red_result_uid:
            red_result_uid = s.var.uid
          else:
            return False
        elif isinstance(s.value, ir.Var):
          if isinstance(s.var.type, BufType) and s.value.uid in aligned:
            aligned[s.var.uid] = aligned[s.value.uid]
          elif s.value.uid in n0_uids:
            n0_uids.add(s.var.uid)
      continue

    if red_result_uid is not None or red_out_buf_uid is not None:
      # No further compute loops permitted after the single reduction
      return False

    if isinstance(s, ir.IndexReduce):
      res = _verify_reduce_stmt(s, aligned, n0_uids, scalar_defs, combine_op)
      if res is None:
        return False
      red_result_uid = res.uid
      continue

    if isinstance(s, ir.IndexMap):
      # Either an upstream row-independent map over N, or the final kept-axis map containing an axis-0 IndexReduce
      if not s.ordered and len(s.shape) >= 1 and isinstance(s.shape[0], ir.Var) and s.shape[0].uid in n0_uids:
        if not _check_axis0_map_stmt(s, aligned, n0_uids, scalar_defs):
          return False
        continue
      if not _stmt_touches_aligned(s, aligned):
        continue
      # Must be a kept-axis map whose body runs exactly one axis-0 IndexReduce and stores its result verbatim
      if s.ordered:
        return False
      if any(isinstance(d, ir.Var) and d.uid in n0_uids for d in s.shape):
        return False
      local_defs = dict(scalar_defs)
      local_defs.update(_collect_single_def_scalars(s.body))
      inner_reds: list[ir.IndexReduce] = []
      inner_stores: list[ir.Store] = []
      for sub in s.body:
        if isinstance(sub, (ir.Assign, ir.Comment, ir.Release, ir.ReleaseScope)):
          # Scalar prep inside outer map must not load from aligned buffers directly
          for e in ir.stmt_exprs(sub):
            for x in ir.walk_expr(e):
              if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
                return False
        elif isinstance(sub, ir.IndexReduce):
          inner_reds.append(sub)
        elif isinstance(sub, ir.Store):
          inner_stores.append(sub)
        else:
          return False
      if len(inner_reds) != 1 or len(inner_stores) != 1:
        return False
      res = _verify_reduce_stmt(inner_reds[0], aligned, n0_uids, local_defs, combine_op)
      if res is None:
        return False
      st = inner_stores[0]
      if not (isinstance(st.value, ir.Var) and st.value.uid == res.uid):
        return False
      if not isinstance(st.buf, ir.Var):
        return False
      red_out_buf_uid = st.buf.uid
      continue

    return False

  r = fn.results[0]
  if red_result_uid is not None:
    return isinstance(r, ir.Var) and r.uid == red_result_uid
  if red_out_buf_uid is not None:
    return isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var) and r.buf.uid == red_out_buf_uid
  return False


def _is_streamable_axis0_scan(fn: ir.Function, slice_mask: list[bool], combine_op: str) -> bool:
  """Verify ``fn`` is strictly row-independent upstream of a single associative axis-0 prefix scan."""
  aligned, n0_uids, scalar_defs = _init_axis0_context(fn, slice_mask)
  if not aligned or len(fn.results) != 1:
    return False

  scan_out_buf_uid: int | None = None

  for s in fn.body:
    if isinstance(s, (ir.Assign, ir.Alloc, ir.Check, ir.Comment, ir.Release, ir.ReleaseScope, ir.Incref)):
      if isinstance(s, ir.Assign) and isinstance(s.value, ir.Var):
        if isinstance(s.var.type, BufType) and s.value.uid in aligned:
          aligned[s.var.uid] = aligned[s.value.uid]
        elif s.value.uid in n0_uids:
          n0_uids.add(s.var.uid)
      continue

    if scan_out_buf_uid is not None:
      return False

    if isinstance(s, ir.IndexMap):
      if not _check_axis0_map_stmt(s, aligned, n0_uids, scalar_defs):
        return False
      continue

    if isinstance(s, ir.IndexScan):
      if not (isinstance(s.n, ir.Var) and s.n.uid in n0_uids):
        return False
      fold = s.fold
      if fold.carries or not _is_exact_identity(fold.init, combine_op):
        return False
      i0_uid = s.index.uid
      local_defs = dict(scalar_defs)
      local_defs.update(_collect_single_def_scalars(s.body))
      for sub in ir.walk_stmts(s.body):
        if isinstance(sub, (ir.IndexReduce, ir.IndexScan, ir.IndexScatter, ir.IndexFilter, ir.IndexExpand, ir.CallSub)):
          return False
        for e in ir.stmt_exprs(sub):
          for x in ir.walk_expr(e):
            if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
              if not _is_exact_axis0_index(x.index, aligned[x.buf.uid], i0_uid, n0_uids, local_defs):
                return False
      for x in ir.walk_expr(fold.value):
        if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
          if not _is_exact_axis0_index(x.index, aligned[x.buf.uid], i0_uid, n0_uids, local_defs):
            return False
      # Emit must directly store fold.result at exact index i0 into a single output buffer
      stores = [st for st in s.emit if isinstance(st, ir.Store)]
      other_emit = [st for st in s.emit if not isinstance(st, (ir.Store, ir.Comment, ir.Release, ir.ReleaseScope))]
      if len(stores) != 1 or other_emit:
        return False
      st = stores[0]
      if not (isinstance(st.buf, ir.Var) and isinstance(st.value, ir.Var) and st.value.uid == fold.result.uid):
        return False
      out_info = _AlignedBufInfo(rank=1, base_offset_uid=None, row_stride_factors=())
      if not _is_exact_axis0_index(st.index, out_info, i0_uid, n0_uids, local_defs):
        return False
      scan_out_buf_uid = st.buf.uid
      continue

    return False

  r = fn.results[0]
  return (
    scan_out_buf_uid is not None
    and isinstance(r, ir.ArrayResult)
    and isinstance(r.buf, ir.Var)
    and r.buf.uid == scan_out_buf_uid
    and bool(r.shape)
    and isinstance(r.shape[0], ir.Var)
    and r.shape[0].uid in n0_uids
  )


def _scalar_cache_key(a: Any) -> tuple:
  val = a.item() if isinstance(a, np.generic) else a
  if isinstance(val, bool):
    return (type(a).__name__, str(getattr(a, "dtype", None)), "bool", val)
  if isinstance(val, int):
    return (type(a).__name__, str(getattr(a, "dtype", None)), "int", val)
  if isinstance(val, float):
    if math.isnan(val):
      return (type(a).__name__, str(getattr(a, "dtype", None)), "nan")
    return (type(a).__name__, str(getattr(a, "dtype", None)), "float", val, math.copysign(1.0, val))
  return (type(a).__name__, str(getattr(a, "dtype", None)), "other", val)


def _cached_algebraic_summary(fn, args: tuple, slice_mask: list[bool]):
  from .algebraic_properties import _elaborate_no_jit, inspect_algebraic_properties

  has_closure = bool(getattr(fn, "__closure__", None))
  sig_key = None
  if not has_closure:
    sig_key = (
      fn.__code__,
      tuple(slice_mask),
      tuple(
        (
          "ndarray",
          a.ndim,
          str(a.dtype),
          a.shape[1:] if m else a.shape,
        )
        if isinstance(a, np.ndarray)
        else _scalar_cache_key(a)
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
  if sig_key is not None:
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

  has_pointwise_axis0 = isinstance(summary.output, PrimarySummary) and any(
    r.axis == 0 for r in summary.output.pointwise_axes
  )

  # Mode 1: Pointwise / row-independent along axis 0 (single array or flat tuple of aligned arrays)
  if _is_axis0_row_independent(elab_fn, slice_mask) and (
    not isinstance(summary.output, PrimarySummary) or has_pointwise_axis0
  ):
    mode = "map"
  elif summary.graph is not None and len(summary.graph.outputs) == 1:
    out_id = summary.graph.outputs[0]
    out_node = summary.graph.nodes.get(out_id)
    # Mode 2: Single associative reduction over axis 0 (or full reduction)
    if isinstance(out_node, ReduceExpr) and not out_node.has_where and not out_node.uses_coords:
      op_name = (
        out_node.op
        if out_node.op in _ASSOC_NUMPY_COMBINERS
        else (out_node.law.canonical_op if out_node.law is not None else None)
      )
      if op_name in _ASSOC_NUMPY_COMBINERS and (
        (out_node.law is not None and out_node.law.associative) or out_node.op in _ASSOC_NUMPY_COMBINERS
      ):
        elim_by_src = dict(out_node.eliminated_source_axes)
        if (not elim_by_src or all(0 in axes for axes in elim_by_src.values())) and _is_streamable_axis0_reduce(
          elab_fn, slice_mask, op_name
        ):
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
        if len(out_node.kept_axes) == 0 and _is_streamable_axis0_scan(elab_fn, slice_mask, op_name):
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
