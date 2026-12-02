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
from collections.abc import Callable
from dataclasses import dataclass, is_dataclass
from dataclasses import fields as dc_fields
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


_SUMMARY_CACHE: dict[tuple, Any] = {}
_COMBINER_COMPILE_CACHE: dict[object, tuple[Callable, bool, int] | None] = {}

_NP_UNARY_OPS: dict[str, Callable] = {
  "neg": np.negative,
  "pos": np.positive,
  "abs": np.abs,
  "exp": np.exp,
  "exp2": np.exp2,
  "log": np.log,
  "log2": np.log2,
  "log1p": np.log1p,
  "expm1": np.expm1,
  "sqrt": np.sqrt,
  "sin": np.sin,
  "cos": np.cos,
  "tan": np.tan,
  "tanh": np.tanh,
  "floor": np.floor,
  "ceil": np.ceil,
  "not": np.logical_not,
  "bitnot": np.bitwise_not,
  "isnan": np.isnan,
  "isinf": np.isinf,
  "isfinite": np.isfinite,
}

_NP_BINARY_OPS: dict[str, Callable] = {
  "add": np.add,
  "sub": np.subtract,
  "mul": np.multiply,
  "div": np.divide,
  "floordiv": np.floor_divide,
  "mod": np.remainder,
  "pow": np.power,
  "max": np.maximum,
  "min": np.minimum,
  "logaddexp": np.logaddexp,
  "logaddexp2": np.logaddexp2,
  "bitand": np.bitwise_and,
  "bitor": np.bitwise_or,
  "bitxor": np.bitwise_xor,
  "and": np.logical_and,
  "or": np.logical_or,
  "xor": np.logical_xor,
  "eq": np.equal,
  "ne": np.not_equal,
  "lt": np.less,
  "le": np.less_equal,
  "gt": np.greater,
  "ge": np.greater_equal,
}


def _np_dtype_for(tp) -> np.dtype:
  return np.dtype(tp.strong.name)


def _eval_ir_expr_numpy(e: ir.Expr, env: dict[int, Any]) -> Any:
  if isinstance(e, ir.Var):
    return env[e.uid]
  if isinstance(e, ir.Const):
    dt = _np_dtype_for(e.type)
    return dt.type(e.value)
  if isinstance(e, ir.Cast):
    v = _eval_ir_expr_numpy(e.arg, env)
    dt = _np_dtype_for(e.type)
    return v.astype(dt) if isinstance(v, np.ndarray) else dt.type(v)
  if isinstance(e, ir.Prim):
    op = e.op
    if op == "select":
      cond = _eval_ir_expr_numpy(e.args[0], env)
      tv = _eval_ir_expr_numpy(e.args[1], env)
      fv = _eval_ir_expr_numpy(e.args[2], env)
      res = np.where(cond, tv, fv)
      return (
        res.item() if (res.ndim == 0 and not isinstance(tv, np.ndarray) and not isinstance(fv, np.ndarray)) else res
      )
    if len(e.args) == 1 and op in _NP_UNARY_OPS:
      return _NP_UNARY_OPS[op](_eval_ir_expr_numpy(e.args[0], env))
    if len(e.args) == 2 and op in _NP_BINARY_OPS:
      return _NP_BINARY_OPS[op](_eval_ir_expr_numpy(e.args[0], env), _eval_ir_expr_numpy(e.args[1], env))
  raise ValueError(f"unsupported IR expr in NumPy combiner: {e!r}")


def _eval_ir_block_numpy(block: list[ir.Stmt], env: dict[int, Any], out_exprs: list[ir.Expr]) -> list[Any]:
  def _run(stmts: list[ir.Stmt], state: dict[int, Any]) -> dict[int, Any]:
    cur = dict(state)
    for st in stmts:
      if isinstance(st, ir.Assign):
        cur[st.var.uid] = _eval_ir_expr_numpy(st.value, cur)
      elif isinstance(st, ir.If):
        cond = _eval_ir_expr_numpy(st.cond, cur)
        t_st = _run(st.then, cur)
        e_st = _run(st.orelse, cur)
        merged = dict(cur)
        for uid in t_st.keys() | e_st.keys():
          if uid in t_st and uid in e_st:
            tv, ev = t_st[uid], e_st[uid]
            if tv is ev:
              merged[uid] = tv
            else:
              res = np.where(cond, tv, ev)
              merged[uid] = (
                res.item()
                if (res.ndim == 0 and not isinstance(tv, np.ndarray) and not isinstance(ev, np.ndarray))
                else res
              )
          elif uid in t_st:
            merged[uid] = t_st[uid]
          else:
            merged[uid] = e_st[uid]
        cur = merged
      elif isinstance(st, (ir.Comment, ir.ReleaseScope)):
        continue
      else:
        raise ValueError(f"unsupported IR stmt in NumPy combiner: {type(st).__name__}")
    return cur

  with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
    final_state = _run(block, env)
    return [_eval_ir_expr_numpy(ex, final_state) for ex in out_exprs]


def _const_matches_identity(expr: ir.Expr | None, ident_val: Any, op_hint: str | None) -> bool:
  """True iff ``expr`` is None (unseeded) or a constant equal to the proven identity."""
  if expr is None:
    return True
  if not isinstance(expr, ir.Const):
    return False
  v = expr.value
  if ident_val is not None:
    if isinstance(v, (float, np.floating)) and isinstance(ident_val, (float, np.floating)):
      if math.isnan(float(v)) or math.isnan(float(ident_val)):
        return False
      return float(v) == float(ident_val)
    if isinstance(v, (bool, np.bool_)) or isinstance(ident_val, (bool, np.bool_)):
      return bool(v) is bool(ident_val) and type(v) is type(ident_val)
    if isinstance(v, (int, np.integer)) and isinstance(ident_val, (int, np.integer)):
      if int(v) == int(ident_val):
        return True
      # Handle unsigned -1 mask (e.g. bitand identity)
      t = expr.type.strong
      if t.kind == "u" and int(ident_val) == -1:
        return int(v) == (1 << (t.itemsize * 8)) - 1
    return False
  # Integer min/max bounds when symbolic prover leaves identity None
  if op_hint in ("min", "max") and isinstance(v, (int, np.integer)) and not isinstance(v, bool):
    t = expr.type.strong
    if t.kind in ("i", "u"):
      info = np.iinfo(t.name)
      return int(v) == int(info.max if op_hint == "min" else info.min)
  return False


def _compile_fold_combiner(fold: ir.Fold) -> tuple[Callable, bool, int] | None:
  """Prove associativity of ``fold`` via ``analyze_combiner_ir`` and compile a vectorized
  NumPy chunk-merge callable ``merge(left, right) -> merged``.

  Returns ``(merge_fn, is_exact_identity, arity)`` or ``None`` if not proven associative
  or not compilable.
  """
  from .algebraic_properties import analyze_combiner_ir

  left_vars = [fold.a, *(c.a for c in fold.carries)]
  right_vars = [fold.b, *(c.b for c in fold.carries)]
  out_exprs = [fold.combined, *(c.combined for c in fold.carries)]
  inits = [fold.init, *(c.init for c in fold.carries)]
  arity = len(left_vars)

  laws = analyze_combiner_ir(fold.combine, left_vars, right_vars, out_exprs)
  if not laws or not all(law.associative for law in laws):
    return None

  # Map each leaf path to its proven identity and canonical op
  path_to_id: dict[str, tuple[Any, str | None]] = {}
  for law in laws:
    for idx_p, lp in enumerate(law.leaf_paths):
      id_v = law.identity[idx_p] if (law.identity is not None and idx_p < len(law.identity)) else None
      path_to_id[lp] = (id_v, law.canonical_op)

  exact_id = True
  for lv, init_e in zip(left_vars, inits, strict=True):
    id_v, op_h = path_to_id.get(lv.name, (None, fold.op))
    if not _const_matches_identity(init_e, id_v, op_h):
      exact_id = False
      break

  # Validate that all IR ops in the combiner are supported by the NumPy evaluator
  try:
    test_env: dict[int, Any] = {}
    for v in (*left_vars, *right_vars):
      dt = _np_dtype_for(v.type)
      test_env[v.uid] = dt.type(True) if dt == np.bool_ else dt.type(1)
    _eval_ir_block_numpy(fold.combine, test_env, out_exprs)
  except Exception:  # noqa: BLE001
    return None

  # Fast path for single primitive binary op (zero interpreter overhead)
  if arity == 1 and not fold.combine and len(laws) == 1 and laws[0].canonical_op in _NP_BINARY_OPS:
    ufunc = _NP_BINARY_OPS[laws[0].canonical_op]
    out_dt = _np_dtype_for(left_vars[0].type)

    def _merge_prim(lhs, rhs):
      res = ufunc(lhs, rhs)
      if isinstance(res, np.ndarray):
        return res.astype(out_dt, copy=False)
      return out_dt.type(res)

    return _merge_prim, exact_id, 1

  comb_block = fold.combine
  out_dts = tuple(_np_dtype_for(v.type) for v in left_vars)

  if arity == 1:
    la_uid, rb_uid = left_vars[0].uid, right_vars[0].uid

    def _merge_single(lhs, rhs):
      res = _eval_ir_block_numpy(comb_block, {la_uid: lhs, rb_uid: rhs}, out_exprs)[0]
      return res.astype(out_dts[0], copy=False) if isinstance(res, np.ndarray) else out_dts[0].type(res)

    return _merge_single, exact_id, 1

  l_uids = tuple(v.uid for v in left_vars)
  r_uids = tuple(v.uid for v in right_vars)

  def _merge_coupled(lhs_tup, rhs_tup):
    env = {u: v for u, v in zip(l_uids, lhs_tup, strict=True)}
    env.update({u: v for u, v in zip(r_uids, rhs_tup, strict=True)})
    outs = _eval_ir_block_numpy(comb_block, env, out_exprs)
    return tuple(
      r.astype(dt, copy=False) if isinstance(r, np.ndarray) else dt.type(r) for r, dt in zip(outs, out_dts, strict=True)
    )

  return _merge_coupled, exact_id, arity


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


def _uses_axis_extent_or_coord_as_value(fn: ir.Function, slice_mask: list[bool], axis: int = 0) -> bool:
  """True if the sliced axis extent ``N`` or axis coordinate flows into any data value or branch.

  Prevents chunked streaming from silently altering functions like ``x + x.shape[axis]``,
  ``x.mean(axis=axis)``, or ``x + np.arange(x.shape[axis])`` that depend on full ``N`` or global index.
  """
  tainted: set[int] = set()
  n_uids: set[int] = set()
  for idx, p in enumerate(fn.params):
    if idx < len(slice_mask) and slice_mask[idx] and isinstance(p, ir.ArrayParam) and len(p.shape) > axis:
      tainted.add(p.shape[axis].uid)
      n_uids.add(p.shape[axis].uid)
  if not tainted:
    return False

  def _is_nonempty_axis_guard(cond: ir.Expr, cur_n_uids: set[int]) -> bool:
    """Allow compiler-generated ``N > 0`` emptiness guards (e.g. from ``loop_lift``)."""
    return (
      isinstance(cond, ir.Prim)
      and cond.op == "gt"
      and len(cond.args) == 2
      and isinstance(cond.args[0], ir.Var)
      and cond.args[0].uid in cur_n_uids
      and isinstance(cond.args[1], ir.Const)
      and int(cond.args[1].value) == 0
    )

  def _scan_block(stmts: list[ir.Stmt], cur_tainted: set[int]) -> bool:
    for s in stmts:
      if isinstance(s, ir.Assign):
        if _expr_uses_tainted_value(s.value, cur_tainted):
          cur_tainted.add(s.var.uid)
          if isinstance(s.value, ir.Var) and s.value.uid in n_uids:
            n_uids.add(s.var.uid)
      elif isinstance(s, ir.Store):
        if _expr_uses_tainted_value(s.value, cur_tainted):
          return True
      elif isinstance(s, ir.If):
        if not _is_nonempty_axis_guard(s.cond, n_uids) and _expr_uses_tainted_value(s.cond, cur_tainted):
          return True
        if _scan_block(s.then, set(cur_tainted)) or _scan_block(s.orelse, set(cur_tainted)):
          return True
      elif isinstance(s, ir.IndexMap):
        inner_tainted = set(cur_tainted)
        if len(s.shape) > axis and isinstance(s.shape[axis], ir.Var) and s.shape[axis].uid in n_uids:
          inner_tainted.add(s.index[axis].uid)
        if _scan_block(s.body, inner_tainted):
          return True
      elif isinstance(s, ir.IndexReduce):
        inner_tainted = set(cur_tainted)
        for d, v in zip(s.shape, s.index):
          if isinstance(d, ir.Var) and d.uid in n_uids:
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
        if isinstance(s.n, ir.Var) and s.n.uid in n_uids:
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


def _shape_axis_stride_factors(
  shape: tuple[ir.Expr, ...], axis: int, scalar_defs: dict[int, ir.Expr]
) -> tuple[tuple, ...]:
  """Canonical multiplicative factors of the C-contiguous stride along ``axis``: ``prod(shape[axis+1:])``."""
  if axis + 1 >= len(shape):
    return ()
  factors: list[tuple] = []
  for d in shape[axis + 1 :]:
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
  axis: int
  base_offset_uid: int | None  # ArrayParam.offset.uid, or None for 0-based Alloc
  axis_stride_factors: tuple[tuple, ...]  # canonical mul factors of stride along `axis`
  outer_stride_factors: tuple[tuple[tuple, ...], ...] = ()  # strides for axes 0..axis-1


def _is_exact_axis_index(
  index_expr: ir.Expr,
  info: _AlignedBufInfo,
  iax_uid: int,
  nax_uids: set[int],
  scalar_defs: dict[int, ir.Expr],
  *,
  outer_idx_uids: set[int] = frozenset(),
) -> bool:
  """Strictly verify ``index_expr`` addresses exact coordinate ``iax_uid`` along ``info.axis``
  (no reversal/shift/stride/wrap)."""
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

  # Exactly one additive term may mention iax_uid, and it must equal iax * axis_stride
  iax_set = {iax_uid}
  iax_terms = [t for t in nonzero_terms if _expr_mentions_any(t, iax_set)]
  if len(iax_terms) != 1:
    return False
  expected_factors = tuple(sorted((("v", iax_uid), *info.axis_stride_factors)))
  if _mul_factors(iax_terms[0]) != expected_factors:
    return False

  # Remaining terms must be independent of iax and Loads.
  # For axis == 0: no term may mention nax_uids or shift by axis_stride.
  # For axis > 0: outer-axis terms `i_r * outer_stride[r]` (r < axis) naturally carry factor `nax`
  # in their row-major stride; reject any other use of `nax_uids` or shifts by `axis_stride`.
  other_terms = [t for t in nonzero_terms if not _expr_mentions_any(t, iax_set)]
  if info.rank == 1:
    return len(other_terms) == 0

  for t in other_terms:
    if _expr_has_load(t):
      return False
    tfac = _mul_factors(t)
    if info.axis == 0:
      if _expr_mentions_any(t, nax_uids):
        return False
      if info.axis_stride_factors and _multiset_contains(tfac, info.axis_stride_factors):
        return False
    else:
      # Check if `t` is an exact outer-axis stride term `outer_idx * outer_stride_factors[r]`
      is_outer_stride = False
      if info.outer_stride_factors and _expr_mentions_any(t, outer_idx_uids):
        for osf in info.outer_stride_factors:
          if osf and _multiset_contains(tfac, osf):
            # Remaining factor after removing outer_stride_factors must be a single outer index var
            rem = list(tfac)
            for item in osf:
              rem.remove(item)
            if len(rem) == 1 and rem[0][0] == "v" and rem[0][1] in outer_idx_uids:
              is_outer_stride = True
              break
      if is_outer_stride:
        continue
      if _expr_mentions_any(t, nax_uids):
        return False
      if info.axis_stride_factors and _multiset_contains(tfac, info.axis_stride_factors):
        return False
  return True


def _init_axis_context(
  fn: ir.Function, slice_mask: list[bool], axis: int = 0
) -> tuple[dict[int, _AlignedBufInfo], set[int], dict[int, ir.Expr]]:
  scalar_defs = _collect_single_def_scalars(fn.body)
  aligned: dict[int, _AlignedBufInfo] = {}
  nax_uids: set[int] = set()
  for idx, p in enumerate(fn.params):
    if idx < len(slice_mask) and slice_mask[idx] and isinstance(p, ir.ArrayParam) and len(p.shape) > axis:
      if p.strides is None:
        stride_factors = _shape_axis_stride_factors(p.shape, axis, scalar_defs)
        outer_strides = tuple(_shape_axis_stride_factors(p.shape, r, scalar_defs) for r in range(axis))
      elif p.stride_axes is not None and len(p.stride_axes) == len(p.strides):
        by_ax = dict(zip(p.stride_axes, p.strides))
        sax = by_ax.get(axis)
        stride_factors = () if sax is None else _mul_factors(_resolve_scalar_expr(sax, scalar_defs))
        outer_strides = tuple(
          () if by_ax.get(r) is None else _mul_factors(_resolve_scalar_expr(by_ax[r], scalar_defs)) for r in range(axis)
        )
      elif len(p.strides) > axis:
        stride_factors = _mul_factors(_resolve_scalar_expr(p.strides[axis], scalar_defs))
        outer_strides = tuple(_mul_factors(_resolve_scalar_expr(p.strides[r], scalar_defs)) for r in range(axis))
      else:
        continue
      aligned[p.buf.uid] = _AlignedBufInfo(
        rank=len(p.shape),
        axis=axis,
        base_offset_uid=p.offset.uid,
        axis_stride_factors=stride_factors,
        outer_stride_factors=outer_strides,
      )
      nax_uids.add(p.shape[axis].uid)
  return aligned, nax_uids, scalar_defs


def _stmt_touches_aligned(s: ir.Stmt, aligned: dict[int, _AlignedBufInfo]) -> bool:
  for sub in ir.walk_stmts([s]):
    if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var) and sub.buf.uid in aligned:
      return True
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Var) and x.uid in aligned:
          return True
  return False


def _check_axis_map_stmt(
  s: ir.IndexMap,
  aligned: dict[int, _AlignedBufInfo],
  nax_uids: set[int],
  scalar_defs: dict[int, ir.Expr],
  axis: int = 0,
) -> bool:
  """Verify ``s`` is strictly independent along ``axis``, registering any written aligned bufs."""
  if s.ordered or len(s.shape) <= axis:
    return not _stmt_touches_aligned(s, aligned)
  if not (isinstance(s.shape[axis], ir.Var) and s.shape[axis].uid in nax_uids):
    return not _stmt_touches_aligned(s, aligned)

  iax_uid = s.index[axis].uid
  outer_uids = {s.index[r].uid for r in range(axis)}
  local_defs = dict(scalar_defs)
  local_defs.update(_collect_single_def_scalars(s.body))
  out_info = _AlignedBufInfo(
    rank=len(s.shape),
    axis=axis,
    base_offset_uid=None,
    axis_stride_factors=_shape_axis_stride_factors(s.shape, axis, local_defs),
    outer_stride_factors=tuple(_shape_axis_stride_factors(s.shape, r, local_defs) for r in range(axis)),
  )

  for sub in ir.walk_stmts(s.body):
    if isinstance(sub, (ir.IndexScatter, ir.IndexFilter, ir.IndexExpand, ir.IndexScan, ir.CallSub)):
      return False
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
          if not _is_exact_axis_index(
            x.index, aligned[x.buf.uid], iax_uid, nax_uids, local_defs, outer_idx_uids=outer_uids
          ):
            return False
    if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
      if not _is_exact_axis_index(sub.index, out_info, iax_uid, nax_uids, local_defs, outer_idx_uids=outer_uids):
        return False
      aligned[sub.buf.uid] = out_info
  return True


def _is_axis0_row_independent(fn: ir.Function, slice_mask: list[bool]) -> bool:
  """Sound static check: output row ``i`` depends exclusively on sliced inputs' row ``i``."""
  aligned, n0_uids, scalar_defs = _init_axis_context(fn, slice_mask, axis=0)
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
    if not _check_axis_map_stmt(s, aligned, n0_uids, scalar_defs, axis=0):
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


@dataclass(frozen=True)
class _ReduceGroupPlan:
  result_indices: tuple[int, ...]
  merge_fn: Callable


@dataclass(frozen=True)
class _ReduceStreamPlan:
  groups: tuple[_ReduceGroupPlan, ...]
  n_results: int


@dataclass(frozen=True)
class _ScanStreamPlan:
  merge_fn: Callable
  arity: int
  result_indices: tuple[int, ...]


def _verify_reduce_stmt_general(
  red: ir.IndexReduce,
  aligned: dict[int, _AlignedBufInfo],
  nax_uids: set[int],
  scalar_defs: dict[int, ir.Expr],
  *,
  outer_idx_uids: set[int] = frozenset(),
) -> list[tuple[list[ir.Var], Callable]] | None:
  """Verify ``red`` is a sound unmasked, exact-identity associative reduction along ``nax_uids``.

  Returns ``[(result_vars_for_fold, merge_fn), ...]`` or ``None``.
  """
  if red.where is not None or red.pre or not red.folds or not red.shape:
    return None
  # Find the reduction axis matching nax_uids
  ax_pos = next((k for k, d in enumerate(red.shape) if isinstance(d, ir.Var) and d.uid in nax_uids), None)
  if ax_pos is None:
    return None
  iax_uid = red.index[ax_pos].uid
  all_outer = outer_idx_uids | {v.uid for k, v in enumerate(red.index) if k < ax_pos}
  local_defs = dict(scalar_defs)
  local_defs.update(_collect_single_def_scalars(red.body))

  for sub in ir.walk_stmts(red.body):
    if isinstance(sub, (ir.IndexReduce, ir.IndexScan, ir.IndexScatter, ir.IndexFilter, ir.IndexExpand, ir.CallSub)):
      return None
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
          if not _is_exact_axis_index(
            x.index, aligned[x.buf.uid], iax_uid, nax_uids, local_defs, outer_idx_uids=all_outer
          ):
            return None

  out_groups: list[tuple[list[ir.Var], Callable]] = []
  for fold in red.folds:
    for e in (fold.value, *(c.value for c in fold.carries)):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
          if not _is_exact_axis_index(
            x.index, aligned[x.buf.uid], iax_uid, nax_uids, local_defs, outer_idx_uids=all_outer
          ):
            return None
    compiled = _compile_fold_combiner(fold)
    if compiled is None:
      return None
    merge_fn, is_exact_id, _ = compiled
    if not is_exact_id:
      return None
    res_vars = [fold.result, *(c.result for c in fold.carries)]
    out_groups.append((res_vars, merge_fn))
  return out_groups


def _analyze_streamable_reduce(fn: ir.Function, slice_mask: list[bool], axis: int = 0) -> _ReduceStreamPlan | None:
  """Verify ``fn`` is strictly independent along ``axis`` upstream of 1+ associative
  reductions (scalar or coupled ``Fold``+``Carry``, single or multi-output tuple,
  axis 0 or non-0 axis like vocab ``V``)."""
  aligned, nax_uids, scalar_defs = _init_axis_context(fn, slice_mask, axis=axis)
  if not aligned or not fn.results:
    return None

  # Track registered reduction outputs: var_or_buf_uid -> (group_id, field_idx)
  groups_meta: list[tuple[Callable, int]] = []  # (merge_fn, arity)
  scalar_out_map: dict[int, tuple[int, int]] = {}
  buf_out_map: dict[int, tuple[int, int]] = {}
  # Track pre-reduction identity assigns (e.g. `n = 0.0; mean = 0.0; m2 = 0.0` before `if N > 0: IndexReduce`)
  has_reduction = False

  def _register_groups(groups: list[tuple[list[ir.Var], Callable]], *, store_map: dict[int, int] | None = None) -> None:
    nonlocal has_reduction
    has_reduction = True
    for rvars, mfn in groups:
      gid = len(groups_meta)
      groups_meta.append((mfn, len(rvars)))
      for fi, rv in enumerate(rvars):
        if store_map is not None and rv.uid in store_map:
          buf_out_map[store_map[rv.uid]] = (gid, fi)
        else:
          scalar_out_map[rv.uid] = (gid, fi)

  for s in fn.body:
    if isinstance(s, (ir.Assign, ir.Alloc, ir.Check, ir.Comment, ir.Release, ir.ReleaseScope, ir.Incref)):
      if isinstance(s, ir.Assign):
        if scalar_out_map and _expr_mentions_any(s.value, set(scalar_out_map)):
          # Allow pure alias/cast propagation; reject post-reduction arithmetic
          v_src = s.value.arg if isinstance(s.value, ir.Cast) else s.value
          if isinstance(v_src, ir.Var) and v_src.uid in scalar_out_map:
            scalar_out_map[s.var.uid] = scalar_out_map[v_src.uid]
          else:
            return None
        elif isinstance(s.value, ir.Var):
          if isinstance(s.var.type, BufType) and s.value.uid in aligned:
            aligned[s.var.uid] = aligned[s.value.uid]
          elif s.value.uid in nax_uids:
            nax_uids.add(s.var.uid)
        elif (
          isinstance(s.value, ir.Prim)
          and s.value.op == "max"
          and len(s.value.args) == 2
          and (
            (
              isinstance(s.value.args[0], ir.Var)
              and s.value.args[0].uid in nax_uids
              and isinstance(s.value.args[1], ir.Const)
              and int(s.value.args[1].value) == 0
            )
            or (
              isinstance(s.value.args[1], ir.Var)
              and s.value.args[1].uid in nax_uids
              and isinstance(s.value.args[0], ir.Const)
              and int(s.value.args[0].value) == 0
            )
          )
        ):
          nax_uids.add(s.var.uid)
      continue

    # Unwrap `if N > 0: [IndexReduce, Assign(outer, res)...]` emitted by loop_lift for coupled folds (e.g. Welford)
    if (
      isinstance(s, ir.If)
      and not s.orelse
      and isinstance(s.cond, ir.Prim)
      and s.cond.op == "gt"
      and len(s.cond.args) == 2
      and isinstance(s.cond.args[0], ir.Var)
      and s.cond.args[0].uid in nax_uids
      and isinstance(s.cond.args[1], ir.Const)
      and int(s.cond.args[1].value) == 0
    ):
      reds_in_if = [st for st in s.then if isinstance(st, ir.IndexReduce)]
      assigns_in_if = [st for st in s.then if isinstance(st, ir.Assign)]
      if len(reds_in_if) == 1 and len(reds_in_if) + len(assigns_in_if) == len(s.then):
        grps = _verify_reduce_stmt_general(reds_in_if[0], aligned, nax_uids, scalar_defs)
        if grps is None:
          return None
        _register_groups(grps)
        for ast in assigns_in_if:
          v_src = ast.value.arg if isinstance(ast.value, ir.Cast) else ast.value
          if isinstance(v_src, ir.Var) and v_src.uid in scalar_out_map:
            scalar_out_map[ast.var.uid] = scalar_out_map[v_src.uid]
          else:
            return None
        continue
      return None

    if isinstance(s, ir.IndexReduce):
      # Reduction must not read any previously produced reduction result
      if scalar_out_map and any(
        isinstance(x, ir.Var) and x.uid in scalar_out_map
        for sub in ir.walk_stmts([s])
        for e in ir.stmt_exprs(sub)
        for x in ir.walk_expr(e)
      ):
        return None
      grps = _verify_reduce_stmt_general(s, aligned, nax_uids, scalar_defs)
      if grps is None:
        return None
      _register_groups(grps)
      continue

    if isinstance(s, ir.IndexMap):
      # Case A: Upstream axis-independent map (only permitted BEFORE any reduction)
      if (
        not has_reduction
        and not s.ordered
        and len(s.shape) > axis
        and isinstance(s.shape[axis], ir.Var)
        and s.shape[axis].uid in nax_uids
      ):
        if not _check_axis_map_stmt(s, aligned, nax_uids, scalar_defs, axis=axis):
          return None
        continue
      if not _stmt_touches_aligned(s, aligned):
        # Independent map not touching aligned inputs or reduction outputs
        if buf_out_map and any(
          isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in buf_out_map
          for sub in ir.walk_stmts(s.body)
          for e in ir.stmt_exprs(sub)
          for x in ir.walk_expr(e)
        ):
          return None
        continue
      # Case B: Kept-axis IndexMap wrapping 1+ associative IndexReduce(s) along `axis`
      if s.ordered or any(isinstance(d, ir.Var) and d.uid in nax_uids for d in s.shape):
        return None
      local_defs = dict(scalar_defs)
      local_defs.update(_collect_single_def_scalars(s.body))
      inner_reds: list[ir.IndexReduce] = []
      inner_stores: list[ir.Store] = []
      for sub in s.body:
        if isinstance(sub, (ir.Assign, ir.Comment, ir.Release, ir.ReleaseScope)):
          for e in ir.stmt_exprs(sub):
            for x in ir.walk_expr(e):
              if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
                return None
        elif isinstance(sub, ir.IndexReduce):
          inner_reds.append(sub)
        elif isinstance(sub, ir.Store):
          inner_stores.append(sub)
        else:
          return None
      if not inner_reds or not inner_stores:
        return None
      outer_uids = {v.uid for v in s.index}
      # Map each reduction result var directly stored into an output buffer
      all_grps: list[tuple[list[ir.Var], Callable]] = []
      for ired in inner_reds:
        grps = _verify_reduce_stmt_general(ired, aligned, nax_uids, local_defs, outer_idx_uids=outer_uids)
        if grps is None:
          return None
        all_grps.extend(grps)
      res_to_buf: dict[int, int] = {}
      for st in inner_stores:
        v_src = st.value.arg if isinstance(st.value, ir.Cast) else st.value
        if not (isinstance(v_src, ir.Var) and isinstance(st.buf, ir.Var)):
          return None
        res_to_buf[v_src.uid] = st.buf.uid
      if not all(rv.uid in res_to_buf for rvars, _ in all_grps for rv in rvars):
        return None
      _register_groups(all_grps, store_map=res_to_buf)
      continue

    return None

  if not has_reduction:
    return None

  # Map fn.results to registered groups and verify every used coupled group has all fields present
  group_slots: dict[int, dict[int, int]] = {}
  for res_idx, r in enumerate(fn.results):
    hit: tuple[int, int] | None = None
    if isinstance(r, ir.Var):
      hit = scalar_out_map.get(r.uid)
    elif isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
      hit = buf_out_map.get(r.buf.uid)
    if hit is None:
      return None
    gid, fi = hit
    group_slots.setdefault(gid, {})[fi] = res_idx

  plan_groups: list[_ReduceGroupPlan] = []
  for gid, slot_map in group_slots.items():
    mfn, arity = groups_meta[gid]
    if len(slot_map) != arity or any(fi not in slot_map for fi in range(arity)):
      return None
    plan_groups.append(_ReduceGroupPlan(tuple(slot_map[fi] for fi in range(arity)), mfn))

  return _ReduceStreamPlan(tuple(plan_groups), len(fn.results))


def _verify_scan_stmt_general(
  sc: ir.IndexScan,
  aligned: dict[int, _AlignedBufInfo],
  nax_uids: set[int],
  scalar_defs: dict[int, ir.Expr],
  *,
  out_rank: int,
  out_axis: int,
  out_shape: tuple[ir.Expr, ...],
  outer_idx_uids: set[int] = frozenset(),
) -> tuple[list[int], Callable] | None:
  """Verify ``sc`` is an associative prefix scan along ``nax_uids`` (1D or batched ND, scalar or coupled)."""
  if not (isinstance(sc.n, ir.Var) and sc.n.uid in nax_uids):
    return None
  fold = sc.fold
  compiled = _compile_fold_combiner(fold)
  if compiled is None:
    return None
  merge_fn, is_exact_id, arity = compiled
  if not is_exact_id:
    return None

  iax_uid = sc.index.uid
  local_defs = dict(scalar_defs)
  local_defs.update(_collect_single_def_scalars(sc.body))
  for sub in ir.walk_stmts(sc.body):
    if isinstance(sub, (ir.IndexReduce, ir.IndexScan, ir.IndexScatter, ir.IndexFilter, ir.IndexExpand, ir.CallSub)):
      return None
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
          if not _is_exact_axis_index(
            x.index, aligned[x.buf.uid], iax_uid, nax_uids, local_defs, outer_idx_uids=outer_idx_uids
          ):
            return None
  for e in (fold.value, *(c.value for c in fold.carries)):
    for x in ir.walk_expr(e):
      if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
        if not _is_exact_axis_index(
          x.index, aligned[x.buf.uid], iax_uid, nax_uids, local_defs, outer_idx_uids=outer_idx_uids
        ):
          return None

  # Emit must directly store each fold/carry result at exact row-major index into distinct output buffers
  stores = [st for st in sc.emit if isinstance(st, ir.Store)]
  other_emit = [st for st in sc.emit if not isinstance(st, (ir.Store, ir.Comment, ir.Release, ir.ReleaseScope))]
  if len(stores) != arity or other_emit:
    return None

  expected_res = [fold.result, *(c.result for c in fold.carries)]
  res_uid_to_field = {rv.uid: fi for fi, rv in enumerate(expected_res)}
  out_info = _AlignedBufInfo(
    rank=out_rank,
    axis=out_axis,
    base_offset_uid=None,
    axis_stride_factors=_shape_axis_stride_factors(out_shape, out_axis, local_defs),
    outer_stride_factors=tuple(_shape_axis_stride_factors(out_shape, r, local_defs) for r in range(out_axis)),
  )
  out_bufs: list[int | None] = [None] * arity
  for st in stores:
    if not (isinstance(st.buf, ir.Var) and isinstance(st.value, ir.Var) and st.value.uid in res_uid_to_field):
      return None
    if not _is_exact_axis_index(st.index, out_info, iax_uid, nax_uids, local_defs, outer_idx_uids=outer_idx_uids):
      return None
    fi = res_uid_to_field[st.value.uid]
    if out_bufs[fi] is not None:
      return None
    out_bufs[fi] = st.buf.uid

  if any(b is None for b in out_bufs):
    return None
  return [b for b in out_bufs if b is not None], merge_fn


def _analyze_streamable_scan(fn: ir.Function, slice_mask: list[bool], axis: int = 0) -> _ScanStreamPlan | None:
  """Verify ``fn`` is strictly independent along ``axis`` upstream of a single associative
  1D or batched 2D/ND prefix scan (scalar or coupled ``Fold``+``Carry``)."""
  aligned, nax_uids, scalar_defs = _init_axis_context(fn, slice_mask, axis=axis)
  if not aligned or not fn.results:
    return None

  scan_out_bufs: list[int] | None = None
  scan_merge_fn: Callable | None = None

  for s in fn.body:
    if isinstance(s, (ir.Assign, ir.Alloc, ir.Check, ir.Comment, ir.Release, ir.ReleaseScope, ir.Incref)):
      if isinstance(s, ir.Assign) and isinstance(s.value, ir.Var):
        if isinstance(s.var.type, BufType) and s.value.uid in aligned:
          aligned[s.var.uid] = aligned[s.value.uid]
        elif s.value.uid in nax_uids:
          nax_uids.add(s.var.uid)
      continue

    if scan_out_bufs is not None:
      return None

    if isinstance(s, ir.IndexScan):
      if axis != 0:
        return None
      hit = _verify_scan_stmt_general(s, aligned, nax_uids, scalar_defs, out_rank=1, out_axis=0, out_shape=(s.n,))
      if hit is None:
        return None
      scan_out_bufs, scan_merge_fn = hit
      continue

    if isinstance(s, ir.IndexMap):
      # Check if this IndexMap wraps a batched IndexScan along `axis` (e.g. `cumsum(X, axis=0)` on `(T, D)`)
      inner_scans = [sub for sub in s.body if isinstance(sub, ir.IndexScan)]
      if inner_scans:
        if s.ordered or len(inner_scans) != 1 or any(isinstance(d, ir.Var) and d.uid in nax_uids for d in s.shape):
          return None
        other_sub = [
          sub
          for sub in s.body
          if not isinstance(sub, (ir.IndexScan, ir.Assign, ir.Comment, ir.Release, ir.ReleaseScope))
        ]
        if other_sub:
          return None
        sc = inner_scans[0]
        local_defs = dict(scalar_defs)
        local_defs.update(_collect_single_def_scalars(s.body))
        # Reconstruct full output shape by inserting `sc.n` at `axis` into kept-axis shape `s.shape`
        if axis > len(s.shape):
          return None
        full_out_shape = (*s.shape[:axis], sc.n, *s.shape[axis:])
        hit = _verify_scan_stmt_general(
          sc,
          aligned,
          nax_uids,
          local_defs,
          out_rank=len(full_out_shape),
          out_axis=axis,
          out_shape=full_out_shape,
          outer_idx_uids={v.uid for v in s.index[:axis]},
        )
        if hit is None:
          return None
        scan_out_bufs, scan_merge_fn = hit
        continue
      # Upstream pure map (reject upstream reductions before scans!)
      if any(isinstance(sub, ir.IndexReduce) for sub in ir.walk_stmts(s.body)):
        return None
      if not _check_axis_map_stmt(s, aligned, nax_uids, scalar_defs, axis=axis):
        return None
      continue

    return None

  if scan_out_bufs is None or scan_merge_fn is None or len(fn.results) != len(scan_out_bufs):
    return None

  buf_to_field = {buid: fi for fi, buid in enumerate(scan_out_bufs)}
  slot_map: dict[int, int] = {}
  for res_idx, r in enumerate(fn.results):
    if not (
      isinstance(r, ir.ArrayResult)
      and isinstance(r.buf, ir.Var)
      and r.buf.uid in buf_to_field
      and len(r.shape) > axis
      and isinstance(r.shape[axis], ir.Var)
      and r.shape[axis].uid in nax_uids
    ):
      return None
    slot_map[buf_to_field[r.buf.uid]] = res_idx

  if len(slot_map) != len(scan_out_bufs):
    return None
  return _ScanStreamPlan(
    merge_fn=scan_merge_fn,
    arity=len(scan_out_bufs),
    result_indices=tuple(slot_map[fi] for fi in range(len(scan_out_bufs))),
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


def _cached_algebraic_summary(fn, args: tuple, slice_mask: list[bool], axis: int = 0):
  from .algebraic_properties import _elaborate_no_jit, inspect_algebraic_properties
  from .loop_lift import lift_loops

  has_closure = bool(getattr(fn, "__closure__", None))
  sig_key = None
  if not has_closure:
    sig_key = (
      fn.__code__,
      axis,
      tuple(slice_mask),
      tuple(
        (
          "ndarray",
          a.ndim,
          str(a.dtype),
          (*a.shape[:axis], *a.shape[axis + 1 :]) if m else a.shape,
        )
        if isinstance(a, np.ndarray)
        else _scalar_cache_key(a)
        for a, m in zip(args, slice_mask, strict=True)
      ),
    )
    cached = _SUMMARY_CACHE.get(sig_key)
    if cached is not None:
      return cached
  # Shrink only sliced `axis` so other contraction/reshape dimensions stay exact
  tiny_args = []
  for a, do_slice in zip(args, slice_mask, strict=True):
    if isinstance(a, np.ndarray) and do_slice and a.ndim > axis:
      tiny_shape = (*a.shape[:axis], min(int(a.shape[axis]), 4), *a.shape[axis + 1 :])
      tiny_args.append(np.zeros(tiny_shape, dtype=a.dtype))
    elif isinstance(a, np.ndarray):
      tiny_args.append(np.zeros(a.shape, dtype=a.dtype))
    else:
      tiny_args.append(a)
  try:
    summary = inspect_algebraic_properties(fn, *tiny_args)
    el, _, _ = _elaborate_no_jit(fn, tuple(tiny_args), {})
    if any(isinstance(s, ir.ForRange) for s in ir.walk_stmts(el.function.body)):
      lift_loops(el.function)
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


def _identify_stream_candidates(args: tuple) -> list[tuple[int, int, list[bool]]]:
  """Return candidate ``(axis, extent, slice_mask)`` tuples across the largest input array.

  Always puts ``axis == 0`` first (when ``shape[0] > 1``), followed by non-0 axes
  ordered by descending extent (e.g. vocab axis ``V`` in ``(B, V)``).
  """
  arr_entries = [(i, a) for i, a in enumerate(args) if isinstance(a, np.ndarray) and a.ndim >= 1]
  if not arr_entries:
    return []
  _, largest = max(arr_entries, key=lambda item: item[1].nbytes)
  candidates: list[tuple[int, int, list[bool]]] = []
  axes_order: list[int] = []
  if largest.shape[0] > 1:
    axes_order.append(0)
  non0 = [ax for ax in range(1, largest.ndim) if largest.shape[ax] > 1]
  non0.sort(key=lambda ax: -largest.shape[ax])
  axes_order.extend(non0)
  for ax in axes_order:
    n_ax = int(largest.shape[ax])
    mask = [isinstance(a, np.ndarray) and a.ndim > ax and int(a.shape[ax]) == n_ax for a in args]
    candidates.append((ax, n_ax, mask))
  return candidates


def _slice_args_axis(args: tuple, slice_mask: list[bool], axis: int, start: int, stop: int) -> tuple:
  sl = (slice(None),) * axis + (slice(start, stop),)
  return tuple(a[sl] if do_slice else a for a, do_slice in zip(args, slice_mask, strict=True))


def _choose_chunk_size(
  spec_fn: ir.Function,
  args: tuple,
  slice_mask: list[bool],
  axis: int,
  extent: int,
  budget: int,
  full_peak: int,
) -> int | None:
  """Select the largest chunk size along ``axis`` whose estimated peak live bytes stay within ``budget``."""
  if full_peak <= 0:
    return extent
  est = max(1, int(extent * (budget / full_peak) * 0.85))
  chunk = min(extent - 1, est)
  while chunk >= 1:
    sample_args = _slice_args_axis(args, slice_mask, axis, 0, chunk)
    sample_leaves = list(sample_args)
    rep = estimate_peak_footprint(spec_fn, sample_leaves)
    if rep.peak_bytes <= budget:
      return chunk
    if chunk == 1:
      return None
    chunk = max(1, chunk // 2)
  return None


def _flatten_runtime_result(val: Any) -> list[Any]:
  if isinstance(val, tuple):
    return list(val)
  if is_dataclass(val) and not isinstance(val, type):
    return [getattr(val, f.name) for f in dc_fields(val)]
  return [val]


def _unflatten_runtime_result(template: Any, leaves: list[Any]) -> Any:
  if isinstance(template, tuple):
    return tuple(leaves)
  if is_dataclass(template) and not isinstance(template, type):
    return type(template)(*leaves)
  return leaves[0]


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
    single/multi-output reduction along axis 0 or non-0 reduction axis, or associative
    1D/ND prefix scan): automatically streams chunks keeping peak working set within budget.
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

  candidates = _identify_stream_candidates(args)
  if not candidates:
    raise _budget_error(jfn.fn.__name__, report, budget, "no streamable axis found")

  from .algebraic_properties import PrimarySummary

  chosen: tuple[str, int, int, list[bool], int, Any] | None = None
  first_reason: str | None = None

  for axis, extent, slice_mask in candidates:
    summary, elab_fn = _cached_algebraic_summary(jfn.fn, args, slice_mask, axis=axis)
    if summary is None or elab_fn is None:
      if first_reason is None:
        first_reason = "algebraic streamability could not be proven"
      continue

    if _uses_axis_extent_or_coord_as_value(elab_fn, slice_mask, axis=axis):
      if first_reason is None:
        first_reason = "computation depends on the full leading extent or global row index and cannot be chunk-streamed"
      continue

    mode: str | None = None
    plan: Any = None

    # Mode 1: Pointwise / row-independent map along axis 0
    if axis == 0:
      has_pointwise_axis0 = isinstance(summary.output, PrimarySummary) and any(
        r.axis == 0 for r in summary.output.pointwise_axes
      )
      if _is_axis0_row_independent(elab_fn, slice_mask) and (
        not isinstance(summary.output, PrimarySummary) or has_pointwise_axis0
      ):
        mode = "map"

    # Mode 2: Single- or multi-output associative reduction along `axis` (axis 0 OR non-0 axis like vocab V)
    if mode is None:
      red_plan = _analyze_streamable_reduce(elab_fn, slice_mask, axis=axis)
      if red_plan is not None:
        mode = "reduce"
        plan = red_plan

    # Mode 3: 1D or batched ND associative prefix scan along `axis`
    if mode is None:
      scan_plan = _analyze_streamable_scan(elab_fn, slice_mask, axis=axis)
      if scan_plan is not None:
        mode = "scan"
        plan = scan_plan

    if mode is None:
      if first_reason is None:
        first_reason = "operation is neither pointwise along axis 0 nor a proven associative reduction/scan"
      continue

    chunk_sz = _choose_chunk_size(spec.function, args, slice_mask, axis, extent, budget, report.peak_bytes)
    if chunk_sz is None:
      if first_reason is None:
        first_reason = "even a 1-row chunk exceeds vram_budget_bytes (fixed weights or intermediates too large)"
      continue

    chosen = (mode, axis, extent, slice_mask, chunk_sz, plan)
    break

  if chosen is None:
    raise _budget_error(
      jfn.fn.__name__,
      report,
      budget,
      first_reason or "operation is neither pointwise along axis 0 nor a proven associative reduction/scan",
    )

  mode, axis, extent, slice_mask, chunk_sz, plan = chosen

  if mode == "map":
    out_arr = None
    out_tuple: list[np.ndarray] | None = None
    for start in range(0, extent, chunk_sz):
      stop = min(start + chunk_sz, extent)
      part = _run_chunk_direct(jfn, _slice_args_axis(args, slice_mask, axis, start, stop), backend_name)
      if isinstance(part, tuple):
        leaves_part = [np.asarray(p) for p in part]
        if out_tuple is None:
          out_tuple = [np.empty((extent, *lp.shape[1:]), dtype=lp.dtype) for lp in leaves_part]
        for dst, lp in zip(out_tuple, leaves_part, strict=True):
          dst[start:stop] = lp
      else:
        part_np = np.asarray(part)
        if out_arr is None:
          out_arr = np.empty((extent, *part_np.shape[1:]), dtype=part_np.dtype)
        out_arr[start:stop] = part_np
    return tuple(out_tuple) if out_tuple is not None else out_arr

  if mode == "reduce":
    assert isinstance(plan, _ReduceStreamPlan)
    acc_leaves: list[Any] | None = None
    template = None
    for start in range(0, extent, chunk_sz):
      stop = min(start + chunk_sz, extent)
      part = _run_chunk_direct(jfn, _slice_args_axis(args, slice_mask, axis, start, stop), backend_name)
      p_leaves = _flatten_runtime_result(part)
      if acc_leaves is None:
        template = part
        acc_leaves = list(p_leaves)
      else:
        for grp in plan.groups:
          if len(grp.result_indices) == 1:
            ri = grp.result_indices[0]
            acc_leaves[ri] = grp.merge_fn(acc_leaves[ri], p_leaves[ri])
          else:
            lhs_t = tuple(acc_leaves[ri] for ri in grp.result_indices)
            rhs_t = tuple(p_leaves[ri] for ri in grp.result_indices)
            merged = grp.merge_fn(lhs_t, rhs_t)
            for ri, mv in zip(grp.result_indices, merged, strict=True):
              acc_leaves[ri] = mv
    assert acc_leaves is not None
    return _unflatten_runtime_result(template, acc_leaves)

  # mode == "scan"
  assert isinstance(plan, _ScanStreamPlan)
  out_leaves: list[np.ndarray] | None = None
  carry: Any = None
  template = None
  for start in range(0, extent, chunk_sz):
    stop = min(start + chunk_sz, extent)
    part = _run_chunk_direct(jfn, _slice_args_axis(args, slice_mask, axis, start, stop), backend_name)
    p_leaves = [np.asarray(x) for x in _flatten_runtime_result(part)]
    if out_leaves is None:
      template = part
      out_leaves = [np.empty((*lp.shape[:axis], extent, *lp.shape[axis + 1 :]), dtype=lp.dtype) for lp in p_leaves]
    ordered_parts = [p_leaves[ri] for ri in plan.result_indices]
    if carry is not None:
      if plan.arity == 1:
        ordered_parts = [plan.merge_fn(carry, ordered_parts[0])]
      else:
        ordered_parts = list(plan.merge_fn(carry, tuple(ordered_parts)))
    sl_write = (slice(None),) * axis + (slice(start, stop),)
    sl_last = (slice(None),) * axis + (slice(-1, None),)
    for ri, op_arr in zip(plan.result_indices, ordered_parts, strict=True):
      out_leaves[ri][sl_write] = op_arr
    carry = ordered_parts[0][sl_last] if plan.arity == 1 else tuple(op_arr[sl_last] for op_arr in ordered_parts)
  assert out_leaves is not None
  return _unflatten_runtime_result(template, out_leaves)
