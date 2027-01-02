"""Modular SubFunction elaboration for repeated user calls and homogeneous tree_map groups.

Instead of unrolling L identical copies of repeated model layers (such as
`for block in params["blocks"]: x = transformer_block(x, block, mask)`) or N
identical `par.tree_map` leaf updates (such as AdamW over homogeneous
`(rank, dtype, layout)` parameter groups), this module elaborates each unique
signature ONCE into a reusable `Function` stored in
`subfunctions` and emits `CallSub` at every site.
"""

from __future__ import annotations

import ast
import types
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ..ndtypes import BufType, ScalarType
from ..syntax import clone, ir, ops
from ..syntax.ops import ZERO, I
from ..syntax.records import ComplexArray, StructuredView, record_type
from ..syntax.values import ArrayVal, Closure, ListVal, PyFunc, Root, TypeVal
from ..transforms.algebraic_properties import has_impure_rtcall
from ..transforms.outline import _build_outline_summary


class _ModularBailout(Exception):
  """Internal signal to abort modular subfunction capture and fall back to normal inlining."""


_INLINE_SENTINEL = object()
_NOT_MODULAR = object()


@dataclass(frozen=True, slots=True)
class SubABI:
  """Structured array-view metadata for a flat-Var `CallSub` target.

  `sub_fn.params` and `sub_fn.results` stay plain flat `Var`
  objects so C/CUDA/Metal codegen, verifier, and outlining all work uniformly, while
  `DirectSSAEmitter` and SSA bufferization read
  exact `(offset, shape, strides, contig)` metadata from `SubABI`.
  """

  # param_idx (of BufType Var in sub_fn.params) -> (offset, shape, strides, contig)
  buf_params: dict[int, tuple[ir.Expr, tuple[ir.Expr, ...], tuple[ir.Expr, ...], bool]]
  # result_idx (of BufType Var in sub_fn.results) -> (offset, shape, strides, elt, contig)
  buf_results: dict[int, tuple[ir.Expr, tuple[ir.Expr, ...], tuple[ir.Expr, ...], ScalarType, bool]]


@dataclass(frozen=True, slots=True)
class _BufOutRef:
  out_idx: int
  shape: tuple[ir.Expr, ...]
  elt: ScalarType
  not_one_axes: tuple[bool, ...] = ()


@dataclass(frozen=True, slots=True)
class _ScalarOutRef:
  out_idx: int


@dataclass(frozen=True, slots=True)
class _ParamViewRef:
  param_buf_idx: int
  offset: ir.Expr
  shape: tuple[ir.Expr, ...]
  strides: tuple[ir.Expr, ...]
  elt: ScalarType
  contig: bool


@dataclass(frozen=True, slots=True)
class _StaticRef:
  value: Any


@dataclass(frozen=True, slots=True)
class _TupleTpl:
  items: tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class _RecordTpl:
  rec: Any
  items: tuple[Any, ...]


@dataclass
class _ModularSubEntry:
  sub_idx: int
  sub_fn: ir.Function
  param_names: tuple[str, ...]
  result_tpl: Any
  extra_captures: tuple[Any, ...]
  # Track per-call buf args to soundly maintain disjoint_var_params & dim_samples
  buf_param_indices: tuple[int, ...]
  seen_disjoint: set[int] = field(default_factory=set)


_FRAME_CALL_COUNTS_CACHE: dict[int, tuple[ast.AST, Counter[tuple]]] = {}


def _frame_call_key(call_node: ast.AST | None) -> tuple | None:
  if not isinstance(call_node, ast.Call):
    return None
  func = call_node.func
  if isinstance(func, ast.Name):
    cname = func.id
  elif isinstance(func, ast.Attribute):
    cname = f".{func.attr}"
  else:
    return None
  pos_static: list[tuple[int, Any]] = []
  for idx, arg in enumerate(call_node.args):
    if isinstance(arg, ast.Constant) and not isinstance(arg.value, float):
      pos_static.append((idx, (type(arg.value), arg.value)))
    elif (
      isinstance(arg, ast.UnaryOp)
      and isinstance(arg.op, ast.USub)
      and isinstance(arg.operand, ast.Constant)
      and isinstance(arg.operand.value, int)
      and not isinstance(arg.operand.value, bool)
    ):
      pos_static.append((idx, (int, -arg.operand.value)))
  kw_static: list[tuple[str, Any]] = []
  for kw in call_node.keywords:
    if kw.arg is None:
      continue
    if isinstance(kw.value, ast.Constant) and not isinstance(kw.value.value, float):
      kw_static.append((kw.arg, (type(kw.value.value), kw.value.value)))
    elif (
      isinstance(kw.value, ast.UnaryOp)
      and isinstance(kw.value.op, ast.USub)
      and isinstance(kw.value.operand, ast.Constant)
      and isinstance(kw.value.operand.value, int)
      and not isinstance(kw.value.operand.value, bool)
    ):
      kw_static.append((kw.arg, (int, -kw.value.operand.value)))
  kw_static.sort()
  return (cname, len(call_node.args), tuple(pos_static), tuple(kw_static))


def _block_always_terminates(stmts: list[ast.stmt]) -> bool:
  if not stmts:
    return False
  last = stmts[-1]
  if isinstance(last, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
    return True
  if isinstance(last, ast.If):
    return _block_always_terminates(last.body) and _block_always_terminates(last.orelse)
  return False


def _max_path_block_counts(stmts: list[ast.stmt]) -> Counter[tuple]:
  out: Counter[tuple] = Counter()
  for i, s in enumerate(stmts):
    if isinstance(s, ast.If):
      out += _max_path_call_counts(s.test)
      then_c = _max_path_block_counts(s.body)
      else_c = _max_path_block_counts(s.orelse)
      then_term = _block_always_terminates(s.body)
      else_term = _block_always_terminates(s.orelse)
      if then_term and else_term:
        out += then_c | else_c
        return out
      if then_term:
        # Remaining statements only run when the `if` branch is NOT taken.
        rest_c = _max_path_block_counts(stmts[i + 1 :])
        out += then_c | (else_c + rest_c)
        return out
      if else_term:
        rest_c = _max_path_block_counts(stmts[i + 1 :])
        out += (then_c + rest_c) | else_c
        return out
      out += then_c | else_c
      continue
    out += _max_path_call_counts(s)
    if isinstance(s, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
      return out
  return out


def _max_path_call_counts(node: ast.AST, *, is_root: bool = False) -> Counter[tuple]:
  """Count maximum calls to each call key along any single dynamic execution path in `node`.

  Sequential statements add counts; mutually exclusive `if`/`else` branches (including
  early-return `if` guards followed by fall-through statements) take the elementwise
  maximum so a helper called once per path counts as 1; nested function/lambda/class
  definitions are skipped because they belong to separate frames.
  """
  if not is_root and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
    return Counter()
  if is_root and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
    return _max_path_block_counts(node.body)
  if isinstance(node, ast.If):
    return _max_path_block_counts([node])
  if isinstance(node, ast.IfExp):
    return _max_path_call_counts(node.test) + (_max_path_call_counts(node.body) | _max_path_call_counts(node.orelse))
  if isinstance(node, (ast.For, ast.AsyncFor)):
    # Unrolled static loops with >= 2 iterations already set `_modular_call_hint = len(items)`
    # in `elab.py:_unrolled_for` (and runtime loops have `loop_depth > 0`), so count the body
    # once here to avoid falsely outlining a 1-iteration loop (e.g. a 1-layer model).
    return _max_path_call_counts(node.iter) + _max_path_block_counts(node.body) + _max_path_block_counts(node.orelse)
  if isinstance(node, ast.While):
    out = _max_path_call_counts(node.test)
    body_c = _max_path_block_counts(node.body)
    for k, v in body_c.items():
      out[k] += v * 2
    out += _max_path_block_counts(node.orelse)
    return out
  out = Counter()
  if isinstance(node, ast.Call):
    ck = _frame_call_key(node)
    if ck is not None:
      out[ck] += 1
  for child in ast.iter_child_nodes(node):
    out += _max_path_call_counts(child)
  return out


def _frame_has_repeated_call(frame_node: ast.AST, call_node: ast.AST | None) -> bool:
  ckey = _frame_call_key(call_node)
  if ckey is None:
    return False
  fid = id(frame_node)
  hit = _FRAME_CALL_COUNTS_CACHE.get(fid)
  if hit is not None and hit[0] is frame_node:
    counts = hit[1]
  else:
    counts = _max_path_call_counts(frame_node, is_root=True)
    _FRAME_CALL_COUNTS_CACHE[fid] = (frame_node, counts)
  return counts.get(ckey, 0) >= 2


def _is_const_zero(e: ir.Expr) -> bool:
  return isinstance(e, ir.Const) and e.value == 0


def _row_major_strides(shape: tuple[ir.Expr, ...]) -> tuple[ir.Expr, ...]:
  if not shape:
    return ()
  out: list[ir.Expr] = [ops.ONE] * len(shape)
  acc: ir.Expr = ops.ONE
  for k in range(len(shape) - 1, -1, -1):
    out[k] = acc
    if k > 0:
      acc = ops.imul(acc, shape[k])
  return tuple(out)


def _is_hashable_static(v: Any) -> bool:
  if v is None or isinstance(v, (bool, int, float, str, bytes, type, types.ModuleType, TypeVal, ScalarType)):
    return True
  if isinstance(v, PyFunc):
    return True
  return False


def _static_key(v: Any) -> tuple:
  if isinstance(v, bool):
    return ("bool", v)
  if isinstance(v, PyFunc):
    return ("pyfunc_val", id(v.fn))
  if isinstance(v, types.ModuleType):
    return ("module", id(v))
  return (type(v), v)


def _value_sig(v: Any, not_one_uids: set[int] | frozenset[int] = frozenset()) -> tuple | None:
  """Return a hashable structural+type signature for `v`, or `None` if unsupported."""
  if isinstance(v, ArrayVal):
    dim_tags = tuple(
      ("c", d.value) if isinstance(d, ir.Const) else ("n1" if isinstance(d, ir.Var) and d.uid in not_one_uids else None)
      for d in v.shape
    )
    # Unify contiguous arrays (whether offset is Const(0) or a runtime ArrayParam offset Var)
    # under one signature so Layer 0 (NumPy input) and Layers 1..L-1 (CallSub output) share 1 subfunction!
    if v.buf is None or v.contig:
      return ("arr_c", v.elt, v.rank, dim_tags)
    const_off = v.offset.value if isinstance(v.offset, ir.Const) else None
    const_strs = tuple(st.value if isinstance(st, ir.Const) else None for st in v.strides)
    return ("arr_s", v.elt, v.rank, dim_tags, const_off, const_strs)
  if isinstance(v, ir.Expr):
    if isinstance(v, ir.Const) and v.type.kind != "f":
      return ("const_ir", v.type, v.value)
    return ("sc", v.type)
  if isinstance(v, (StructuredView, ComplexArray)):
    return None
  if isinstance(v, tuple) and not hasattr(v, "_fields"):
    parts = []
    for item in v:
      ps = _value_sig(item, not_one_uids)
      if ps is None:
        return None
      parts.append(ps)
    return ("tuple", tuple(parts))
  if (rec := record_type(v)) is not None:
    parts = []
    for item in rec.values(v):
      ps = _value_sig(item, not_one_uids)
      if ps is None:
        return None
      parts.append(ps)
    return ("rec", rec, tuple(parts))
  if _is_hashable_static(v):
    return ("static", _static_key(v))
  return None


def _unrolled_item_sig(v: Any, not_one_uids: set[int] | frozenset[int]) -> tuple:
  """Coarse structural signature for an unrolled-loop item to detect homogeneous layer loops.

  Distinct compile-time dispatch keys (strings, callables, types, booleans, distinct
  array shapes/dtypes) stay distinct so heterogeneous dispatch loops such as
  `for col, op in aggs.items():` do not trigger modular outlining on single-use
  specializations (which would eagerly materialize delayed column views and sever fusion).
  Scalar integer loop indices (`range(L)`, `enumerate(blocks)`) are wildcarded because
  they commonly index into homogeneous layer tuples.
  """
  if isinstance(v, int) and not isinstance(v, bool):
    return ("int_idx",)
  if isinstance(v, ir.Const) and v.type.kind in ("i", "u"):
    return ("int_idx",)
  if isinstance(v, tuple) and not hasattr(v, "_fields"):
    return ("tuple", tuple(_unrolled_item_sig(x, not_one_uids) for x in v))
  if isinstance(v, list):
    return ("list", tuple(_unrolled_item_sig(x, not_one_uids) for x in v))
  if isinstance(v, ListVal):
    return ("listval", tuple(_unrolled_item_sig(x, not_one_uids) for x in v.items))
  if (rec := record_type(v)) is not None and not isinstance(v, (StructuredView, ComplexArray)):
    return ("rec", rec, tuple(_unrolled_item_sig(x, not_one_uids) for x in rec.values(v)))
  vs = _value_sig(v, not_one_uids)
  return vs if vs is not None else ("other", id(v))


def unrolled_item_repeat_counts(items: tuple, not_one_uids: set[int] | frozenset[int] = frozenset()) -> list[int]:
  """Return per-item homogeneity counts across an unrolled `for` loop's static `items`."""
  sigs = [_unrolled_item_sig(item, not_one_uids) for item in items]
  counts = Counter(sigs)
  return [counts[s] for s in sigs]


def _has_any_array(v: Any) -> bool:
  if isinstance(v, ArrayVal):
    return True
  if isinstance(v, tuple) and not hasattr(v, "_fields"):
    return any(_has_any_array(x) for x in v)
  if (rec := record_type(v)) is not None and not isinstance(v, (StructuredView, ComplexArray)):
    return any(_has_any_array(x) for x in rec.values(v))
  return False


def _callable_key(fnval: Any, fnode: ast.AST, cells: dict | None, lexical: Any) -> tuple | None:
  if isinstance(fnval, PyFunc):
    cell_items = []
    for k, v in sorted((cells or {}).items()):
      if isinstance(v, ArrayVal) and v.buf is not None:
        cell_items.append((k, "arr_uid", v.buf.uid, v.elt, v.rank))
      elif isinstance(v, ir.Var):
        cell_items.append((k, "var_uid", v.uid, v.type))
      elif isinstance(v, ir.Const):
        cell_items.append((k, "const", v.type, v.value))
      elif _is_hashable_static(v):
        cell_items.append((k, "static", _static_key(v)))
      else:
        return None
    return ("pyfunc", id(fnval.fn.__code__), id(fnval.fn.__globals__), tuple(cell_items))
  if isinstance(fnval, Closure):
    # Collect free variable names referenced inside fnode and key on their exact current bindings
    free_names: set[str] = set()
    for n in ast.walk(fnode):
      if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
        free_names.add(n.id)
    bound_items = []
    cur = lexical
    seen_names: set[str] = set()
    while cur is not None:
      for nm in sorted(free_names - seen_names):
        if nm in cur.env:
          seen_names.add(nm)
          val = cur.env[nm]
          if isinstance(val, ir.Var):
            bound_items.append((nm, "var_uid", val.uid, val.type))
          elif isinstance(val, ir.Const):
            bound_items.append((nm, "const", val.type, val.value))
          elif isinstance(val, ArrayVal) and val.buf is not None:
            bound_items.append((nm, "arr_uid", val.buf.uid, val.elt, val.rank))
          elif _is_hashable_static(val):
            bound_items.append((nm, "static", _static_key(val)))
          else:
            return None
      cur = cur.lexical
    return ("closure", id(fnode), id(lexical), tuple(bound_items))
  return None


def _extract_call_args(el, v: Any, call_args: list[ir.Expr]) -> None:
  """Materialize delayed arrays and append flat runtime `CallSub` arguments matching `_value_sig`."""
  if isinstance(v, ArrayVal):
    if v.buf is None:
      v = el.as_concrete(v)
    assert v.buf is not None
    call_args.append(v.buf)
    if v.contig:
      call_args.append(el.tmp(v.offset, "moff") if not isinstance(v.offset, (ir.Var, ir.Const)) else v.offset)
    elif not isinstance(v.offset, ir.Const):
      call_args.append(el.tmp(v.offset, "moff"))
    for d in v.shape:
      if not isinstance(d, ir.Const):
        call_args.append(el.tmp(d, "mdim"))
    if not v.contig:
      for st in v.strides:
        if not isinstance(st, ir.Const):
          call_args.append(el.tmp(st, "mstr"))
    return
  if isinstance(v, ir.Expr):
    if isinstance(v, ir.Const) and v.type.kind != "f":
      return
    call_args.append(el.tmp(v, "msc") if not isinstance(v, (ir.Var, ir.Const)) else v)
    return
  if isinstance(v, tuple) and not hasattr(v, "_fields"):
    for item in v:
      _extract_call_args(el, item, call_args)
    return
  if (rec := record_type(v)) is not None and not isinstance(v, (StructuredView, ComplexArray)):
    for item in rec.values(v):
      _extract_call_args(el, item, call_args)
    return


def _build_sub_params_and_env(
  el,
  v: Any,
  hint: str,
  sub_params: list[ir.Var],
  buf_params_abi: dict[int, tuple[ir.Expr, tuple[ir.Expr, ...], tuple[ir.Expr, ...], bool]],
  dim_samples_out: dict[int, int],
  dim_facts_out: dict[int, tuple],
  caller_dim_samples: dict[int, int],
  caller_dim_facts: dict[int, tuple],
  caller_not_one: set[int],
) -> Any:
  """Build fresh flat `ir.Var` subfunction parameters and a matching symbolic value tree."""
  if isinstance(v, ArrayVal):
    is_contig_arr = True if v.buf is None else v.contig
    p_idx = len(sub_params)
    p_buf = ir.Var(f"{hint}_b", BufType(v.elt))
    sub_params.append(p_buf)

    if is_contig_arr:
      p_off: ir.Expr = ir.Var(f"{hint}_off", I)
      sub_params.append(p_off)
      el.nonneg.add(p_off.uid)
    elif isinstance(v.offset, ir.Const):
      p_off = v.offset
    else:
      p_off = ir.Var(f"{hint}_off", I)
      sub_params.append(p_off)
      el.nonneg.add(p_off.uid)

    p_shape_list: list[ir.Expr] = []
    for ax, d in enumerate(v.shape):
      if isinstance(d, ir.Const):
        p_shape_list.append(d)
      else:
        dv = ir.Var(f"{hint}_d{ax}", I)
        sub_params.append(dv)
        el.nonneg.add(dv.uid)
        if isinstance(d, ir.Var):
          if d.uid in caller_not_one:
            el.not_one.add(dv.uid)
          if d.uid in caller_dim_samples:
            dim_samples_out[dv.uid] = caller_dim_samples[d.uid]
          if d.uid in caller_dim_facts:
            dim_facts_out[dv.uid] = caller_dim_facts[d.uid]
        p_shape_list.append(dv)
    p_shape = tuple(p_shape_list)

    if is_contig_arr:
      p_strides = _row_major_strides(p_shape)
    else:
      p_str_list: list[ir.Expr] = []
      for ax, st in enumerate(v.strides):
        if isinstance(st, ir.Const):
          p_str_list.append(st)
        else:
          sv = ir.Var(f"{hint}_s{ax}", I)
          sub_params.append(sv)
          p_str_list.append(sv)
      p_strides = tuple(p_str_list)

    buf_params_abi[p_idx] = (p_off, p_shape, p_strides, False)
    arr = ArrayVal(
      v.elt,
      p_shape,
      buf=p_buf,
      offset=p_off,
      strides=p_strides,
      contig=is_contig_arr,
      roots=frozenset({Root(None, hint)}),
    )
    el.ssa_emitter.record_array(arr)
    return arr

  if isinstance(v, ir.Expr):
    if isinstance(v, ir.Const) and v.type.kind != "f":
      return v
    # Preserve exact ScalarType (including WeakFloat/WeakInt) so float32 + weak float stays float32!
    pv = ir.Var(hint, v.type)
    sub_params.append(pv)
    if isinstance(v, ir.Var):
      if v.uid in caller_not_one:
        el.not_one.add(pv.uid)
      if v.uid in caller_dim_samples:
        dim_samples_out[pv.uid] = caller_dim_samples[v.uid]
      if v.uid in caller_dim_facts:
        dim_facts_out[pv.uid] = caller_dim_facts[v.uid]
    return pv

  if isinstance(v, tuple) and not hasattr(v, "_fields"):
    return tuple(
      _build_sub_params_and_env(
        el,
        item,
        f"{hint}_{k}",
        sub_params,
        buf_params_abi,
        dim_samples_out,
        dim_facts_out,
        caller_dim_samples,
        caller_dim_facts,
        caller_not_one,
      )
      for k, item in enumerate(v)
    )

  if (rec := record_type(v)) is not None and not isinstance(v, (StructuredView, ComplexArray)):
    items = tuple(
      _build_sub_params_and_env(
        el,
        item,
        f"{hint}_{k}",
        sub_params,
        buf_params_abi,
        dim_samples_out,
        dim_facts_out,
        caller_dim_samples,
        caller_dim_facts,
        caller_not_one,
      )
      for k, item in enumerate(rec.values(v))
    )
    return rec.build(items)

  return v


def _collect_free_ir_vars(
  sub_block: list[ir.Stmt],
  sub_results: list[ir.Var],
  sub_params: list[ir.Var],
) -> tuple[list[ir.Var], list[ir.Var]]:
  """Return `(free_scalars, free_bufs)` referenced in `sub_block`/`sub_results` outside `sub_params`."""
  defined: set[int] = {p.uid for p in sub_params}
  for st in ir.walk_stmts(sub_block):
    for v in ir.stmt_defs(st):
      defined.add(v.uid)
  free_s: list[ir.Var] = []
  free_b: list[ir.Var] = []
  seen: set[int] = set()

  def _visit_expr(e: ir.Expr) -> None:
    for node in ir.walk_expr(e):
      if isinstance(node, ir.Var) and node.uid not in defined and node.uid not in seen:
        seen.add(node.uid)
        if isinstance(node.type, BufType):
          free_b.append(node)
        else:
          free_s.append(node)

  for st in ir.walk_stmts(sub_block):
    for e in ir.stmt_exprs(st):
      _visit_expr(e)
    if isinstance(st, ir.Store) and st.buf.uid not in defined and st.buf.uid not in seen:
      seen.add(st.buf.uid)
      free_b.append(st.buf)
    elif isinstance(st, ir.IndexScatter):
      for u in st.updates:
        if u.buf.uid not in defined and u.buf.uid not in seen:
          seen.add(u.buf.uid)
          free_b.append(u.buf)
  for r in sub_results:
    _visit_expr(r)
  return free_s, free_b


def _check_sub_soundness_and_cost(
  sub_block: list[ir.Stmt],
  sub_param_uids: set[int],
  *,
  n_arr_outputs: int,
  tree_map_group: int,
  dim_samples: dict[int, int] | None = None,
) -> bool:
  """Verify purity/isolation invariants and non-trivial IR cost for modularizing `sub_block`."""
  local_allocs: set[int] = set()
  heavy_maps = 0
  heavy_non_maps = 0
  buf_aliases: dict[int, int] = {}

  def _root_uid(u: int) -> int:
    seen: set[int] = set()
    cur = u
    while cur in buf_aliases and cur not in seen:
      seen.add(cur)
      cur = buf_aliases[cur]
    return cur

  for st in ir.walk_stmts(sub_block):
    if isinstance(st, (ir.Break, ir.Continue, ir.CallSub, ir.Incref)):
      return False
    if isinstance(st, ir.Alloc):
      local_allocs.add(st.var.uid)
    elif isinstance(st, ir.IndexFilter):
      local_allocs.add(st.out.uid)
      heavy_non_maps += 1
    elif isinstance(st, ir.IndexExpand):
      local_allocs.add(st.offsets.uid)
      for b, _ in st.values:
        local_allocs.add(b.uid)
      heavy_non_maps += 1
    elif isinstance(st, ir.IndexReduce):
      # Tiny fixed-width vector reductions (e.g. 3D cross/dot/norm with extent <= 4) unroll
      # into inline scalar arithmetic inside an IndexMap during normalize; treat them as maps
      # rather than heavy reductions so geometry helpers fuse cleanly without outlining.
      is_tiny_vec_reduce = bool(st.shape)
      prod_red = 1
      for rd in st.shape:
        if isinstance(rd, ir.Const) and isinstance(rd.value, int):
          prod_red *= rd.value
        elif isinstance(rd, ir.Var) and dim_samples and rd.uid in dim_samples:
          prod_red *= dim_samples[rd.uid]
        else:
          is_tiny_vec_reduce = False
          break
      if is_tiny_vec_reduce and prod_red <= 4:
        heavy_maps += 1
      else:
        heavy_non_maps += 1
    elif isinstance(st, ir.IndexScan):
      heavy_non_maps += 1
    elif isinstance(st, ir.IndexWavefront):
      heavy_non_maps += 1
    elif isinstance(st, ir.IndexScatter):
      heavy_non_maps += 1
      for u in st.updates:
        if _root_uid(u.buf.uid) not in local_allocs:
          return False
    elif isinstance(st, ir.IndexMap):
      heavy_maps += 1
    elif isinstance(st, (ir.ForRange, ir.While)):
      heavy_non_maps += 1
    elif isinstance(st, ir.Assign):
      if isinstance(st.var.type, BufType) and isinstance(st.value, ir.Var):
        buf_aliases[st.var.uid] = st.value.uid
      if isinstance(st.value, ir.RtCall):
        if st.value.name == "gemm":
          heavy_non_maps += 1
        elif not st.value.pure or st.value.name in ("__pk_stop_grad", "__pk_stop_grad_buf"):
          # Preserve stop_gradient barriers and impure runtime calls inline
          return False
    elif isinstance(st, ir.Store):
      if _root_uid(st.buf.uid) not in local_allocs:
        return False
    elif isinstance(st, ir.Release):
      if st.var.uid not in local_allocs:
        return False

  # Check complexity threshold:
  # - Always modularize repeated bodies containing reductions, scans, scatters, filters,
  #   expands, matmuls, or explicit loops (e.g. Transformer / MLP / LayerNorm / attention blocks).
  # - For pure-elementwise-only bodies (0 non-map ops), only modularize multi-op / multi-output
  #   homogeneous par.tree_map groups (e.g. fused AdamW returning (p, m, v)); never outline small
  #   ordinary elementwise helpers (like Black-Scholes _cnd, dihedral cross/dot, or single-map
  #   Adam updates), because outlining them erects a fusion barrier that blocks vertical fusion,
  #   CPU ParLoop coalescing (coal_off), and CUDA disjoint-union horizontal map batching.
  if heavy_non_maps >= 1:
    return True
  if tree_map_group >= 3 and (heavy_maps >= 2 or n_arr_outputs >= 2):
    return True
  return False


def _reconstruct_result(
  tpl: Any, param_subst: dict[int, ir.Expr], call_args: list[ir.Expr], call_outs: list[ir.Var], el
) -> Any:
  if isinstance(tpl, _StaticRef):
    return tpl.value
  if isinstance(tpl, _ScalarOutRef):
    return call_outs[tpl.out_idx]
  if isinstance(tpl, _BufOutRef):
    obuf = call_outs[tpl.out_idx]
    oshp = tuple(clone.subst_expr(d, param_subst) for d in tpl.shape)
    for d, is_n1 in zip(oshp, tpl.not_one_axes):
      if isinstance(d, ir.Var):
        el.nonneg.add(d.uid)
        if is_n1:
          el.not_one.add(d.uid)
    arr = ArrayVal(
      tpl.elt,
      oshp,
      buf=obuf,
      offset=ZERO,
      strides=_row_major_strides(oshp),
      contig=True,
      roots=frozenset({Root(el.scope, obuf.name)}),
    )
    el.ssa_emitter.record_array(arr)
    el.record_store(arr)
    return arr
  if isinstance(tpl, _ParamViewRef):
    pbuf = call_args[tpl.param_buf_idx]
    assert isinstance(pbuf, ir.Var)
    off = clone.subst_expr(tpl.offset, param_subst)
    oshp = tuple(clone.subst_expr(d, param_subst) for d in tpl.shape)
    ostr = tuple(clone.subst_expr(st, param_subst) for st in tpl.strides)
    arr = ArrayVal(
      tpl.elt,
      oshp,
      buf=pbuf,
      offset=off,
      strides=ostr,
      contig=tpl.contig,
      roots=frozenset({Root(None, pbuf.name)}),
    )
    el.ssa_emitter.record_array(arr)
    return arr
  if isinstance(tpl, _TupleTpl):
    return tuple(_reconstruct_result(x, param_subst, call_args, call_outs, el) for x in tpl.items)
  if isinstance(tpl, _RecordTpl):
    return tpl.rec.build(tuple(_reconstruct_result(x, param_subst, call_args, call_outs, el) for x in tpl.items))
  return tpl


def _emit_cached_call(el, entry: _ModularSubEntry, env: dict[str, Any]) -> Any:
  call_args: list[ir.Expr] = []
  for pname in entry.param_names:
    _extract_call_args(el, env[pname], call_args)
  for cap_val in entry.extra_captures:
    _extract_call_args(el, cap_val, call_args)

  sub_fn = entry.sub_fn
  # Update dim_samples and dim_facts intersections across call sites so sub_fn only keeps facts
  # that hold at EVERY call site (unioning guard lists when DimInfo agrees).
  for p, a in zip(sub_fn.params, call_args):
    if p.uid in sub_fn.dim_samples:
      caller_s = el.dim_samples.get(a.uid) if isinstance(a, ir.Var) else (a.value if isinstance(a, ir.Const) else None)
      if caller_s != sub_fn.dim_samples[p.uid]:
        sub_fn.dim_samples.pop(p.uid, None)
    if p.uid in sub_fn.dim_facts:
      cur_f = sub_fn.dim_facts[p.uid]
      caller_f = el.dim_facts.get(a.uid) if isinstance(a, ir.Var) else None
      if caller_f is None:
        sub_fn.dim_facts.pop(p.uid, None)
      elif caller_f != cur_f:
        cur_info = cur_f[0] if len(cur_f) == 2 else cur_f[2]
        cur_guards = set(cur_f[1]) if len(cur_f) == 2 else {cur_f}
        cal_info = caller_f[0] if len(caller_f) == 2 else caller_f[2]
        cal_guards = set(caller_f[1]) if len(caller_f) == 2 else {caller_f}
        if cur_info == cal_info:
          merged = tuple(sorted(cur_guards | cal_guards, key=lambda g: (g[0], g[1])))
          sub_fn.dim_facts[p.uid] = (cur_info, merged)
        else:
          sub_fn.dim_facts.pop(p.uid, None)

  # Update disjoint_var_params across call sites: a buf param is disjoint iff at EVERY site
  # its caller buffer differs from all other buf args at that site.
  if entry.buf_param_indices and entry.seen_disjoint:
    buf_uids = [call_args[i].uid if isinstance(call_args[i], ir.Var) else -1 for i in entry.buf_param_indices]
    uid_counts = Counter(buf_uids)
    for idx_in_list, p_i in enumerate(entry.buf_param_indices):
      p_uid = sub_fn.params[p_i].uid
      if p_uid in entry.seen_disjoint and uid_counts[buf_uids[idx_in_list]] > 1:
        entry.seen_disjoint.discard(p_uid)
    sub_fn.disjoint_var_params = set(entry.seen_disjoint)

  call_outs: list[ir.Var] = []
  for k, r in enumerate(sub_fn.results):
    ov = ir.Var(f"mo{k}", r.type)
    call_outs.append(ov)
    if isinstance(ov.type, BufType):
      el.scope.owned.append(ov)

  el.emit(ir.CallSub(entry.sub_idx, tuple(call_args), tuple(call_outs)))

  param_subst: dict[int, ir.Expr] = {p.uid: a for p, a in zip(sub_fn.params, call_args)}
  for r, ov in zip(sub_fn.results, call_outs):
    if not isinstance(r.type, BufType):
      param_subst[r.uid] = ov
  return _reconstruct_result(entry.result_tpl, param_subst, call_args, call_outs, el)


def try_call_modular(
  el,
  fnval: Any,
  fnode: ast.AST,
  name: str,
  env: dict[str, Any],
  sub_src: Any,
  lexical: Any,
  cells: dict | None,
  gl: dict,
  node: ast.AST | None,
  call_loc: Any,
  local_names: frozenset[str],
  parent_path: tuple,
  sig: tuple,
) -> tuple[bool, Any]:
  """Attempt to elaborate or reuse `fnval` as a modular `Function`.

  Returns `(True, result)` on modular hit/build, or `(False, None)` to fall back
  transparently to normal inline elaboration.
  """
  if "modular subfunctions" in el.options.skip:
    return False, None
  if el._in_modular_sub or el.loop_depth != 0 or el.par_depth != 0:
    return False, None
  if el.journal is not None or el.if_stack or el.jam is not None:
    return False, None
  if getattr(el, "_in_custom_ad", None):
    return False, None
  if el._deferred_restart is not None:
    return False, None

  ssa_ctx = getattr(el, "_ssa_ad_ctx", None)
  if ssa_ctx is not None:
    if el.scope.kind != "ssa_ad_primal":
      return False, None
    target_subs = ssa_ctx.subfunctions
    cache = ssa_ctx.modular_subs
  else:
    if el.scope is not el.fn_scope:
      return False, None
    target_subs = el.subfunctions
    cache = el._modular_subs

  # Only modularize repeated call sites (static unroll loop, homogeneous tree_map group,
  # or syntactic repeated calls in the enclosing frame).
  tree_map_group = getattr(el, "_modular_tree_map_group", 0)
  repeated = (
    getattr(el, "_modular_call_hint", 0) >= 2
    or tree_map_group >= 2
    or (bool(el.frames) and _frame_has_repeated_call(el.frames[-1].node, node))
  )
  if not repeated:
    return False, None

  ckey = _callable_key(fnval, fnode, cells, lexical)
  if ckey is None:
    return False, None

  param_names = tuple(env.keys())
  caller_not_one = set(el.not_one)
  arg_sigs = []
  has_arr = False
  for pname in param_names:
    val = env[pname]
    vs = _value_sig(val, caller_not_one)
    if vs is None:
      return False, None
    arg_sigs.append(vs)
    if not has_arr and _has_any_array(val):
      has_arr = True

  cache_key = (ckey, param_names, tuple(arg_sigs))
  cached = cache.get(cache_key)
  if cached is _INLINE_SENTINEL:
    return False, None
  if isinstance(cached, _ModularSubEntry):
    return True, _emit_cached_call(el, cached, env)

  # Cache miss: elaborate subfunction ONCE into an isolated block & scope.
  # Snapshot elaborator state so any soundness/complexity bailout rolls back cleanly.
  sub_block: list[ir.Stmt] = []
  sub_scope = ir.Scope("function")
  sub_params: list[ir.Var] = []
  buf_params_abi: dict[int, tuple[ir.Expr, tuple[ir.Expr, ...], tuple[ir.Expr, ...], bool]] = {}
  sub_dim_samples: dict[int, int] = {}
  sub_dim_facts: dict[int, tuple] = {}

  saved_facts = el.save_facts()
  saved_pure_defs = dict(el.pure_defs)
  saved_upper = dict(el.upper)
  saved_nz_upper = dict(el._nonzero_upper)
  saved_perm_upper = dict(el._perm_upper)
  saved_stores_len = len(el.stores)
  saved_implicits_len = len(el.implicits)
  saved_params_len = len(el.params)
  saved_arr_params_len = len(el.array_params)
  saved_implicit_cache = dict(el.implicit_cache)
  saved_writes_unknown = el.writes_unknown
  saved_pending_checks = list(el._pending_gather_checks)
  saved_ssa_snap = el.ssa_emitter.snapshot()
  saved_sub_len = len(target_subs)
  saved_in_mod = el._in_modular_sub
  saved_hint = el._modular_call_hint
  saved_tm_group = el._modular_tree_map_group
  saved_cap_hook = el._modular_capture_hook

  def _rollback() -> None:
    el.restore_facts(saved_facts)
    el.pure_defs.clear()
    el.pure_defs.update(saved_pure_defs)
    el.upper.clear()
    el.upper.update(saved_upper)
    el._nonzero_upper.clear()
    el._nonzero_upper.update(saved_nz_upper)
    el._perm_upper.clear()
    el._perm_upper.update(saved_perm_upper)
    del el.stores[saved_stores_len:]
    del el.implicits[saved_implicits_len:]
    del el.params[saved_params_len:]
    del el.array_params[saved_arr_params_len:]
    el.implicit_cache.clear()
    el.implicit_cache.update(saved_implicit_cache)
    el.writes_unknown = saved_writes_unknown
    el._pending_gather_checks = saved_pending_checks
    el.ssa_emitter.restore(saved_ssa_snap)
    del target_subs[saved_sub_len:]

  try:
    el._in_modular_sub = True
    el._modular_call_hint = 0
    el._modular_tree_map_group = 0

    # Isolate symbolic facts so subfunction never bakes in call-site-specific equalities
    el.facts.clear()
    el.nonneg.clear()
    el.not_one.clear()
    el.bcast_leaves.clear()
    el.bcast_by_leaves.clear()
    el.pure_defs.clear()
    el.upper.clear()
    el._nonzero_upper.clear()
    el._perm_upper.clear()

    sub_env: dict[str, Any] = {}
    for pname in param_names:
      sub_env[pname] = _build_sub_params_and_env(
        el,
        env[pname],
        pname,
        sub_params,
        buf_params_abi,
        sub_dim_samples,
        sub_dim_facts,
        el.dim_samples,
        el.dim_facts,
        caller_not_one,
      )

    # Pre-bind runtime captured closure / cell values as explicit subfunction parameters BEFORE
    # elaborating sub_block so DirectSSAEmitter load_meta/store_meta/alloc_meta stay 100% intact
    # with zero post-elaboration cloning!
    extra_captures: list[Any] = []
    sub_cells = cells
    saved_lex_overrides: list[tuple[dict, str, Any]] = []
    if isinstance(fnval, PyFunc) and cells:
      sub_cells = dict(cells)
      for cname in sorted(cells):
        cval = cells[cname]
        if isinstance(cval, (ArrayVal, ir.Expr)) and not (isinstance(cval, ir.Const) and cval.type.kind != "f"):
          sub_cells[cname] = _build_sub_params_and_env(
            el,
            cval,
            f"cap_{cname}",
            sub_params,
            buf_params_abi,
            sub_dim_samples,
            sub_dim_facts,
            el.dim_samples,
            el.dim_facts,
            caller_not_one,
          )
          extra_captures.append(cval)
    elif isinstance(fnval, Closure) and lexical is not None:
      free_names: set[str] = set()
      for n in ast.walk(fnode):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
          free_names.add(n.id)
      cur = lexical
      seen_names: set[str] = set()
      while cur is not None:
        for nm in sorted(free_names - seen_names):
          if nm in cur.env:
            seen_names.add(nm)
            cval = cur.env[nm]
            if isinstance(cval, (ArrayVal, ir.Expr)) and not (isinstance(cval, ir.Const) and cval.type.kind != "f"):
              saved_lex_overrides.append((cur.env, nm, cval))
              cur.env[nm] = _build_sub_params_and_env(
                el,
                cval,
                f"cap_{nm}",
                sub_params,
                buf_params_abi,
                sub_dim_samples,
                sub_dim_facts,
                el.dim_samples,
                el.dim_facts,
                caller_not_one,
              )
              extra_captures.append(cval)
        cur = cur.lexical

    # Hook implicit_value() so any global/default scalar or array read inside sub_block
    # (such as module constant N_HEAD or default eps) is automatically bound as an explicit
    # subfunction parameter without post-elaboration cloning or free outer vars!
    captured_implicits: dict[tuple, Any] = {}

    def _capture_implicit(imp_key: tuple, imp_val: Any) -> Any:
      hit_c = captured_implicits.get(imp_key)
      if hit_c is not None:
        return hit_c
      if _value_sig(imp_val, caller_not_one) is None:
        return imp_val
      if isinstance(imp_val, ir.Const) and imp_val.type.kind != "f":
        return imp_val
      if _is_hashable_static(imp_val):
        return imp_val
      hint_name = f"imp_{imp_key[-1]}" if imp_key and isinstance(imp_key[-1], str) else f"imp_{len(extra_captures)}"
      bound_v = _build_sub_params_and_env(
        el,
        imp_val,
        hint_name,
        sub_params,
        buf_params_abi,
        sub_dim_samples,
        sub_dim_facts,
        el.dim_samples,
        el.dim_facts,
        caller_not_one,
      )
      extra_captures.append(imp_val)
      captured_implicits[imp_key] = bound_v
      return bound_v

    el._modular_capture_hook = _capture_implicit

    from .elab import _MISSING, Frame

    path = parent_path + ((id(node) if node is not None else 0, id(fnode), sig),)
    # Early returns and checks inside a subfunction must not flush deferred
    # gathers that belong to the caller and refer to its private bindings.
    caller_checks = el._pending_gather_checks
    el._pending_gather_checks = []
    try:
      with el.in_block(sub_block, sub_scope):
        frame = Frame(
          sub_src,
          fnode,
          sub_env,
          lexical,
          sub_cells,
          gl,
          path,
          sub_scope,
          sub_block,
          0,
          call_loc,
          local_names,
          return_self=None,
        )
        el.frames.append(frame)
        depth = len(el.node_stack)
        try:
          if isinstance(fnode, ast.Lambda):
            raw_out = el.eval(fnode.body)
          else:
            terminated = el.exec_block(fnode.body)
            ret = frame.ret
            if ret.target is not _MISSING:
              raw_out = (
                el._refine_merged_target(ret.target, el._subblock_defined_uids(frame.entry_block[frame.entry_pos :]))
                if terminated
                else ret.target
              )
            elif ret.done:
              raw_out = ret.value
            else:
              raw_out = None
        finally:
          del el.node_stack[depth:]
          el.frames.pop()
          if el.block is not frame.entry_block:
            el.block = frame.entry_block

        if el._deferred_restart is not None:
          # Propagate deferred restart directly (do not swallow Restart!)
          raise _ModularBailout("deferred_restart")

        if el.writes_unknown and not saved_writes_unknown:
          raise _ModularBailout("writes_unknown")

        # Materialize and pack outputs inside sub_block before closing sub_scope!
        param_buf_uid_to_idx = {sub_params[pi].uid: pi for pi in buf_params_abi}
        sub_defined_uids: set[int] = set()
        for st in ir.walk_stmts(sub_block):
          for dv in ir.stmt_defs(st):
            sub_defined_uids.add(dv.uid)

        scalar_results: list[ir.Var] = []
        scalar_res_by_uid: dict[int, int] = {}
        buf_results_list: list[ir.Var] = []
        buf_res_by_uid: dict[int, int] = {}
        buf_res_meta: list[tuple[ir.Expr, tuple[ir.Expr, ...], tuple[ir.Expr, ...], ScalarType, bool]] = []
        exported_dim_uids: set[int] = set()

        def _export_scalar_var(v: ir.Var) -> int:
          if v.uid in scalar_res_by_uid:
            return scalar_res_by_uid[v.uid]
          idx_s = len(scalar_results)
          scalar_results.append(v)
          scalar_res_by_uid[v.uid] = idx_s
          return idx_s

        def _ensure_dims_exported(shape: tuple[ir.Expr, ...]) -> None:
          for d in shape:
            for n in ir.walk_expr(d):
              if isinstance(n, ir.Var) and n.uid in sub_defined_uids and n.uid not in exported_dim_uids:
                exported_dim_uids.add(n.uid)
                _export_scalar_var(n)

        def _pack_out(val: Any) -> Any:
          if isinstance(val, ArrayVal):
            if val.buf is not None and val.buf.uid in param_buf_uid_to_idx:
              _ensure_dims_exported((val.offset, *val.shape, *val.strides))
              return _ParamViewRef(
                param_buf_uid_to_idx[val.buf.uid], val.offset, val.shape, val.strides, val.elt, val.contig
              )
            if val.buf is None or not val.contig or not _is_const_zero(val.offset):
              val = el.materialize(val, "sub_out")
            assert val.buf is not None
            # Refresh sub_defined_uids with newly materialized statements
            sub_defined_uids.add(val.buf.uid)
            for st in ir.walk_stmts(sub_block[-4:]):
              for dv in ir.stmt_defs(st):
                sub_defined_uids.add(dv.uid)
            _ensure_dims_exported(val.shape)
            if val.buf.uid in buf_res_by_uid:
              b_idx = buf_res_by_uid[val.buf.uid]
            else:
              b_idx = len(buf_results_list)
              buf_results_list.append(val.buf)
              buf_res_by_uid[val.buf.uid] = b_idx
              buf_res_meta.append((ZERO, val.shape, val.strides, val.elt, True))
            n1_axes = tuple(
              (isinstance(d, ir.Var) and d.uid in el.not_one) or (isinstance(d, ir.Const) and d.value != 1)
              for d in val.shape
            )
            return ("_buf_placeholder", b_idx, val.shape, val.elt, n1_axes)
          if isinstance(val, ir.Expr):
            if isinstance(val, ir.Const) and val.type.kind != "f":
              return _StaticRef(val)
            if isinstance(val, ir.Var):
              rv = val
            else:
              rv = ir.Var("sr", val.type.strong)
              sub_block.append(ir.Assign(rv, val))
              sub_defined_uids.add(rv.uid)
            return _ScalarOutRef(_export_scalar_var(rv))
          if isinstance(val, (StructuredView, ComplexArray)):
            raise _ModularBailout("unsupported_out_view")
          if isinstance(val, tuple) and not hasattr(val, "_fields"):
            return _TupleTpl(tuple(_pack_out(x) for x in val))
          if (rec := record_type(val)) is not None:
            return _RecordTpl(rec, tuple(_pack_out(x) for x in rec.values(val)))
          if _is_hashable_static(val):
            return _StaticRef(val)
          raise _ModularBailout(f"unsupported_out:{type(val).__name__}")

        raw_tpl = _pack_out(raw_out)
    finally:
      el._pending_gather_checks = caller_checks
      for lex_env, nm, orig_val in reversed(saved_lex_overrides):
        lex_env[nm] = orig_val

    # Order final results: scalar results first (so dynamic shape outputs precede tensor outputs), then buffers.
    n_sc_res = len(scalar_results)
    sub_results: list[ir.Var] = [*scalar_results, *buf_results_list]
    buf_results_abi: dict[int, tuple[ir.Expr, tuple[ir.Expr, ...], tuple[ir.Expr, ...], ScalarType, bool]] = {
      n_sc_res + bi: meta for bi, meta in enumerate(buf_res_meta)
    }

    def _finalize_tpl(t: Any) -> Any:
      if isinstance(t, tuple) and len(t) == 5 and t[0] == "_buf_placeholder":
        return _BufOutRef(n_sc_res + t[1], t[2], t[3], t[4])
      if isinstance(t, _TupleTpl):
        return _TupleTpl(tuple(_finalize_tpl(x) for x in t.items))
      if isinstance(t, _RecordTpl):
        return _RecordTpl(t.rec, tuple(_finalize_tpl(x) for x in t.items))
      return t

    result_tpl = _finalize_tpl(raw_tpl)

    if not has_arr and not buf_results_list:
      raise _ModularBailout("pure_scalar")

    # Keep alternative consumers in the caller while gather checks
    # depend on its iteration domain. Both branches can then fuse before
    # outlining. A one-sided validation guard has no alternative consumer.
    if any(isinstance(st, ir.If) and st.then and st.orelse for st in sub_block) and any(
      (not check.satisfied or check.guard_dims) and id(el.block) not in check.satisfied_blocks
      for check in caller_checks
    ):
      raise _ModularBailout("conditional_gather")

    sub_param_uids = {p.uid for p in sub_params}
    if not _check_sub_soundness_and_cost(
      sub_block,
      sub_param_uids,
      n_arr_outputs=len(buf_results_list),
      tree_map_group=tree_map_group,
      dim_samples=sub_dim_samples,
    ):
      raise _ModularBailout("soundness_or_cost")

    # Verify subfunction is completely closed over sub_params (no unexpected outer free vars!)
    free_s, free_b = _collect_free_ir_vars(sub_block, sub_results, sub_params)
    if free_s or free_b:
      raise _ModularBailout("unexpected_free_outer_var")

    # Remove returned BufType results from sub_scope.owned (ownership transfers to caller!)
    returned_buf_uids = {r.uid for r in sub_results if isinstance(r.type, BufType)}
    sub_scope.owned = [v for v in sub_scope.owned if v.uid not in returned_buf_uids]

    # Build ir.Function and double-check purity via has_impure_rtcall
    sub_idx = len(target_subs)
    buf_param_indices = tuple(i for i, p in enumerate(sub_params) if isinstance(p.type, BufType))
    disjoint_init = {sub_params[i].uid for i in buf_param_indices}
    sub_fn = ir.Function(
      name=f"mod_{name}_{sub_idx}",
      params=sub_params,
      body=sub_block,
      results=sub_results,
      scope=sub_scope,
      loc=call_loc,
      dim_facts=sub_dim_facts,
      dim_samples=sub_dim_samples,
      disjoint_var_params=disjoint_init,
    )
    if has_impure_rtcall(sub_fn):
      raise _ModularBailout("impure_rtcall")

    sub_fn._is_subfunction = True  # type: ignore[attr-defined]
    sub_fn._sub_abi = SubABI(buf_params=buf_params_abi, buf_results=buf_results_abi)  # type: ignore[attr-defined]
    sub_fn._outline_summary = _build_outline_summary(sub_fn)  # type: ignore[attr-defined]

    # Restore caller facts/upper/pure_defs before emitting the CallSub in caller!
    el.restore_facts(saved_facts)
    el.pure_defs.clear()
    el.pure_defs.update(saved_pure_defs)
    el.upper.clear()
    el.upper.update(saved_upper)
    el._nonzero_upper.clear()
    el._nonzero_upper.update(saved_nz_upper)
    el._perm_upper.clear()
    el._perm_upper.update(saved_perm_upper)

    target_subs.append(sub_fn)
    entry = _ModularSubEntry(
      sub_idx=sub_idx,
      sub_fn=sub_fn,
      param_names=param_names,
      result_tpl=result_tpl,
      extra_captures=tuple(extra_captures),
      buf_param_indices=buf_param_indices,
      seen_disjoint=set(disjoint_init),
    )
    cache[cache_key] = entry
    el._in_modular_sub = saved_in_mod
    el._modular_call_hint = saved_hint
    el._modular_tree_map_group = saved_tm_group
    el._modular_capture_hook = saved_cap_hook
    return True, _emit_cached_call(el, entry, env)

  except _ModularBailout:
    _rollback()
    if el._deferred_restart is None:
      cache[cache_key] = _INLINE_SENTINEL
    return False, None
  except BaseException:
    _rollback()
    raise
  finally:
    el._in_modular_sub = saved_in_mod
    el._modular_call_hint = saved_hint
    el._modular_tree_map_group = saved_tm_group
    el._modular_capture_hook = saved_cap_hook


__all__ = ["SubABI", "try_call_modular", "unrolled_item_repeat_counts"]
