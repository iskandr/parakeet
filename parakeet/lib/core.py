"""Registry of library functions plus the core building blocks they share.

A *staged implementation* is a Python function `impl(el, *args, **kwargs)`
that receives compile-time values and uses the elaborator `el` to build IR.
Implementations are registered against the Python objects they stand for
(`np.zeros`, `len`, ...) so user code keeps calling the ordinary names.
"""

from __future__ import annotations

import contextlib
import difflib
import inspect
import sys
import types as pytypes
from collections.abc import Callable
from typing import Any

import numpy as np

from .. import prims
from ..errors import StaticValueError, TypeInferenceError, UnsupportedError
from ..frontend import signature as _signature
from ..ndtypes import Bool, Float64, Int64, ScalarType, join
from ..syntax import ops
from ..syntax.ir import (
  Alloc,
  Assign,
  CallSub,
  Const,
  Expr,
  ForRange,
  IndexMap,
  IndexScatter,
  RtCall,
  Store,
  Var,
  walk_expr,
  walk_stmts,
)
from ..syntax.ir import Check as _Check
from ..syntax.ir import Comment as _Comment
from ..syntax.ops import ONE, ZERO, I, cast, cmp
from ..syntax.values import CHEAP_COST, INF_COST, ArrayVal, PyFunc, RangeVal, TypeVal, describe

FUNCTIONS: dict[Any, Callable] = _signature.STAGED
METHODS: dict[str, Callable] = {}
PROPERTIES: dict[str, Callable] = {}
NAMES: dict[Any, str] = {}
_signatures: dict[Callable, inspect.Signature] = {}
_COMPAT_KWARGS: dict[Callable, tuple[dict[str, str], dict[str, tuple[Any, ...]]]] = {}


def register(
  *targets,
  name: str | None = None,
  aliases: dict[str, str] | None = None,
  compat_defaults: dict[str, tuple[Any, ...]] | None = None,
):
  """Register a staged implementation for one or more Python callables.

  Optional lightweight cross-version compatibility helpers:

  * `aliases`: maps renamed upstream keyword arguments to the handler's
    canonical parameter name (e.g. `{"shape": "newshape"}` or
    `{"correction": "ddof"}`). Passing both old and new names raises a
    `TypeInferenceError`.
  * `compat_defaults`: maps newly added optional upstream keyword arguments
    to their accepted no-op default values (e.g. `{"device": (None, "cpu")}`).
    Passing a non-default unsupported value raises `UnsupportedError`.
  """

  def deco(impl):
    if aliases or compat_defaults:
      prev_a, prev_d = _COMPAT_KWARGS.get(impl, ({}, {}))
      _COMPAT_KWARGS[impl] = ({**prev_a, **(aliases or {})}, {**prev_d, **(compat_defaults or {})})
    for t in targets:
      if t is None:
        continue
      FUNCTIONS[t] = impl
      NAMES[t] = name or getattr(t, "__name__", impl.__name__)
    return impl

  return deco


def method(
  *names,
  aliases: dict[str, str] | None = None,
  compat_defaults: dict[str, tuple[Any, ...]] | None = None,
):
  def deco(impl):
    if aliases or compat_defaults:
      prev_a, prev_d = _COMPAT_KWARGS.get(impl, ({}, {}))
      _COMPAT_KWARGS[impl] = ({**prev_a, **(aliases or {})}, {**prev_d, **(compat_defaults or {})})
    for n in names:
      METHODS[n] = impl
    return impl

  return deco


def prop(*names):
  def deco(impl):
    for n in names:
      PROPERTIES[n] = impl
    return impl

  return deco


def source(*targets, name: str | None = None):
  """Register a plain-Python implementation that is compiled like user code."""

  def deco(fn):
    holder = PyFunc(fn, {})

    def impl(el, *args, **kwargs):
      return el.call_user(holder, list(args), kwargs, None)

    impl.__name__ = fn.__name__
    impl.__signature__ = inspect.signature(fn)  # type: ignore[attr-defined]
    impl.__parakeet_source__ = fn  # type: ignore[attr-defined]
    for t in targets:
      if t is None:
        continue
      FUNCTIONS[t] = impl
      NAMES[t] = name or getattr(t, "__name__", fn.__name__)
    fn.__parakeet_impl__ = impl
    return fn

  return deco


_scipy_hooked = False
_pandas_hooked = False
_torch_hooked = False
_einops_hooked = False
_opt_einsum_hooked = False


def lookup(obj) -> Callable | None:
  global _scipy_hooked, _pandas_hooked, _torch_hooked, _einops_hooked, _opt_einsum_hooked
  try:
    impl = FUNCTIONS.get(obj)
  except TypeError:  # unhashable
    return None
  if impl is not None:
    return impl
  if not _scipy_hooked and "scipy" in sys.modules:
    _scipy_hooked = True
    from .. import scipy as _psp

    _psp._register_optional_scipy()
    impl = FUNCTIONS.get(obj)
    if impl is not None:
      return impl
  if not _pandas_hooked and "pandas" in sys.modules:
    _pandas_hooked = True
    from .. import pandas as _ppd

    _ppd._register_optional_pandas()
    impl = FUNCTIONS.get(obj)
    if impl is not None:
      return impl
  if not _torch_hooked and "torch" in sys.modules and (getattr(obj, "__module__", "") or "").startswith("torch"):
    from .. import torch as bridge

    bridge._register_optional_torch()
    _torch_hooked = True
    impl = FUNCTIONS.get(obj)
    if impl is not None:
      return impl
  if not _einops_hooked and "einops" in sys.modules:
    from . import einops_lib as _einops

    _einops._register_optional_einops()
    _einops_hooked = True
    impl = FUNCTIONS.get(obj)
    if impl is not None:
      return impl
  if not _opt_einsum_hooked and "opt_einsum" in sys.modules:
    from . import einops_lib as _einops

    _einops._register_optional_opt_einsum()
    _opt_einsum_hooked = True
    impl = FUNCTIONS.get(obj)
    if impl is not None:
      return impl
  if isinstance(obj, np.ufunc):
    uf = prims.BY_NUMPY.get(obj)
    if uf is not None:
      return lambda el, *args, **kwargs: call_ufunc(el, uf, *args, **kwargs)
  if type(obj).__name__ == "ContractExpression" and type(obj).__module__.startswith("opt_einsum"):
    from . import einops_lib as _einops

    return _einops._call_external_contract_expression(obj)
  return None


def lookup_method(obj, name: str) -> Callable | None:
  return METHODS.get(name)


def lookup_property(name: str) -> Callable | None:
  return PROPERTIES.get(name)


def _matches_compat_default(val, allowed: tuple[Any, ...]) -> bool:
  raw = val.value if isinstance(val, Const) else val
  for a in allowed:
    if a is None:
      if raw is None:
        return True
    elif type(a) is bool:
      if type(raw) is bool and raw is a:
        return True
    elif type(raw) is not bool and isinstance(raw, (int, float, str, bytes)) and raw == a:
      return True
  return False


def invoke(el, impl: Callable, args: list, kwargs: dict, name: str):
  """Call a staged implementation, turning argument mismatches into
  compile errors that name the user-visible function."""
  tracker = getattr(el, "_input_tracker", None)
  if tracker is not None and name not in ("getattr", "hasattr", "isinstance", "callable", "len"):
    for a in args:
      tracker.mark_opaque(a)
    for v in kwargs.values():
      tracker.mark_opaque(v)
  compat = _COMPAT_KWARGS.get(impl)
  if compat is not None and kwargs:
    aliases, compat_defaults = compat
    norm_kw: dict[str, Any] = {}
    for k, v in kwargs.items():
      if k in aliases:
        canon = aliases[k]
        if canon in kwargs or canon in norm_kw:
          raise el.error(TypeInferenceError, f"{name}() got both '{k}' and '{canon}' keyword arguments")
        norm_kw[canon] = v
      elif k in compat_defaults:
        if not _matches_compat_default(v, compat_defaults[k]):
          raise el.error(
            UnsupportedError,
            f"{name}() does not support {k}={describe(v)}; supported values: {compat_defaults[k]!r}",
          )
      else:
        norm_kw[k] = v
    kwargs = norm_kw
  sig = _signatures.get(impl)
  if sig is None:
    try:
      sig = inspect.signature(impl)
    except (TypeError, ValueError):
      sig = None  # type: ignore[assignment]
    _signatures[impl] = sig  # type: ignore[assignment]
  if sig is not None:
    is_source = hasattr(impl, "__parakeet_source__")
    try:
      bound = sig.bind(*args, **kwargs) if is_source else sig.bind(el, *args, **kwargs)
    except TypeError as e:
      raise el.error(TypeInferenceError, f"{name}(): {e}") from None
    if not is_source:
      # default values are plain Python objects: turn numbers into
      # compile-time constants so implementations only ever see values
      given = bound.arguments
      extra = {}
      for pname, p in sig.parameters.items():
        if pname not in given and p.default is not p.empty and type(p.default) in (bool, int, float):
          if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
            extra[pname] = el.lift(p.default)
      if extra:
        args, kwargs = list(bound.args[1:]), {**bound.kwargs, **extra}
  el.lib_calls.append((name, len(el.frames)))
  try:
    return impl(el, *args, **kwargs)
  finally:
    el.lib_calls.pop()


def unsupported_message(fn) -> str:
  mod = getattr(fn, "__module__", None) or ""
  name = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None) or repr(fn)
  full = f"{mod}.{name}" if mod and mod != "builtins" else name
  if isinstance(fn, pytypes.ModuleType):
    return f"module '{fn.__name__}' is not callable"
  known = sorted({n for n in NAMES.values()})
  close = difflib.get_close_matches(name.split(".")[-1], known, n=3, cutoff=0.7)
  msg = f"{full} is not supported in compiled code"
  if close:
    msg += f" (supported functions with similar names: {', '.join(close)})"
  return msg


def suggest_attribute(name: str) -> str | None:
  close = difflib.get_close_matches(name, sorted(set(METHODS) | set(PROPERTIES)), n=3, cutoff=0.7)
  return f"did you mean: {', '.join(close)}?" if close else None


# ---------------------------------------------------------------------------
# conversions
# ---------------------------------------------------------------------------


def convert(el, type: ScalarType, x=None):
  """`float(x)`, `np.float32(x)`, `int(x)`... for scalars and arrays."""
  if x is None:
    return Const(0, type)
  if type.weak and type.kind == "b":
    return cast(el.truth(x), type)
  if isinstance(x, tuple):
    x = el.as_array(x)
  if isinstance(x, RangeVal):
    x = el.range_array(x)
  if isinstance(x, ArrayVal):
    if type.weak:  # float(arr) / int(arr): only for single-element arrays
      return to_python_scalar(el, type, el.as_scalar(x, f"argument of {type.python_type().__name__}()"))
    return el.cast_array(x, type)
  if isinstance(x, Expr):
    if type.weak:
      return to_python_scalar(el, type, x)
    return cast(x, type)
  raise el.error(TypeInferenceError, f"cannot convert {describe(x)} to {type.name}")


def to_python_scalar(el, type: ScalarType, x: Expr) -> Expr:
  if type.kind == "i" and x.type.kind == "f":
    # int() truncates and rejects non-finite values
    x = el.tmp(x)
    el.check(ops.prim("isfinite", (x,), Bool), "ValueError", "cannot convert float NaN or infinity to integer")
  return cast(x, type)


def call_ufunc(el, uf: prims.UFunc, *args, dtype=None, out=None, where=None):
  if out is not None or where is not None:
    raise el.error(UnsupportedError, f"the 'out' and 'where' arguments of {uf.name} are not supported")
  target = el.as_dtype(dtype) if dtype is not None else None
  return el.apply_ufunc(uf, list(args), python=False, dtype=target)


# ---------------------------------------------------------------------------
# array literals
# ---------------------------------------------------------------------------


def array_literal(el, items: list, dtype: ScalarType | None = None) -> ArrayVal:
  """`[a, b, c]` / `np.array((a, b, c))`: stack scalars or arrays."""
  if not items:
    return el.alloc_array(dtype or Float64, (ZERO,))
  items = [el.as_array(x) if isinstance(x, (tuple, RangeVal)) else x for x in items]
  if all(isinstance(x, Expr) for x in items):
    elt = dtype
    if elt is None:
      t = items[0].type
      for x in items[1:]:
        t = join(t, x.type)
      elt = t.strong
    vals = [el.tmp(cast(x, elt)) for x in items]
    n = len(vals)
    if n <= 8:

      def fn(idx):
        out = vals[-1]
        for k in range(n - 2, -1, -1):
          out = ops.select(cmp("eq", idx[0], k), vals[k], out)
        return out

      arr = el.delayed(elt, (Const(n, I),), fn, cost=n)
    else:
      arr = el.alloc_array(elt, (Const(n, I),), label="lit")
      with packing(el, arr) as parts:
        for k, v in enumerate(vals):
          el.emit(Store(arr.buf, Const(k, I), v))
          parts.append((element_view(arr, k), v))
    return arr
  arrays = []
  for x in items:
    if isinstance(x, Expr):
      x = el.scalar_to_array(x)
    if not isinstance(x, ArrayVal):
      coerced = el._try_dunder_array(x)
      if coerced is not None:
        x = el.as_array(coerced)
    if not isinstance(x, ArrayVal):
      raise el.error(TypeInferenceError, f"cannot build an array from {describe(x)}")
    arrays.append(x)
  rank = arrays[0].rank
  if any(a.rank != rank for a in arrays):
    raise el.error(
      TypeInferenceError,
      "cannot build an array from elements of different ranks: " + ", ".join(describe(a) for a in arrays),
    )
  return stack_arrays(el, arrays, 0, dtype)


def stack_arrays(el, arrays: list[ArrayVal], axis: int = 0, dtype: ScalarType | None = None) -> ArrayVal:
  """New array with `arrays` stacked along a new `axis`."""
  elt = dtype
  if elt is None:
    elt = arrays[0].elt
    for a in arrays[1:]:
      elt = join(elt, a.elt)
  inner = arrays[0].shape
  for a in arrays[1:]:
    for d0, d in zip(inner, a.shape):
      if not el.dim_equal(d0, d):
        el.check(cmp("eq", d0, d), "ValueError", "all input arrays must have the same shape")
  rank = arrays[0].rank + 1
  axis = norm_axis(el, axis, rank)
  shape = inner[:axis] + (Const(len(arrays), I),) + inner[axis:]
  # Small multi-D stacks (e.g. 3-vector np.cross / RGB / quaternions) stay delayed so
  # downstream indexing (`s[..., 0]`, `np.sum(..., axis=-1)`) fuses with zero allocations.
  if rank >= 2 and 1 <= len(arrays) <= 8 and el.node_stack:
    arrs: list[ArrayVal] = []
    for a in arrays:
      if a.buf is None and a.cost >= INF_COST:
        a = el.as_concrete(a)
      el.consume(a)
      arrs.append(a)
    roots = frozenset()
    for a in arrs:
      roots = el.union_roots(roots, el.get_roots(a))
    stack_ax = axis

    def _stack_elem(idx):
      k_idx = idx[stack_ax]
      inner_idx = idx[:stack_ax] + idx[stack_ax + 1 :]
      if isinstance(k_idx, Const) and not isinstance(k_idx.value, bool):
        kk = int(k_idx.value)
        if 0 <= kk < len(arrs):
          return cast(el.elem(arrs[kk], inner_idx), elt)
      res = cast(el.elem(arrs[-1], inner_idx), elt)
      for k in range(len(arrs) - 2, -1, -1):
        res = ops.select(cmp("eq", k_idx, Const(k, I)), cast(el.elem(arrs[k], inner_idx), elt), res)
      return res

    return el.delayed(elt, shape, _stack_elem, roots=roots, cost=max(a.cost for a in arrs) + len(arrs))
  out = el.alloc_array(elt, shape, label="stack")
  with packing(el, out) as parts:
    for k, a in enumerate(arrays):
      if rank == 1:
        val = el.tmp(cast(el.elem(a, ()), elt), "sv")
        el.emit(Store(out.buf, Const(k, I), val))
        parts.append((element_view(out, k), a))
      else:
        view = el.axis_view(out, axis, Const(k, I))
        el.store_array(view, a)
        parts.append((view, a))
    if rank == 1:
      el.record_store(out)
  return out


@contextlib.contextmanager
def packing(el, out: ArrayVal):
  """Context helper for assembling `out` from parts."""
  parts: list = []
  yield parts


def element_view(arr: ArrayVal, k: int) -> ArrayVal:
  """Element `k` of a 1-d array as a 0-d view."""
  return ArrayVal(arr.elt, (), buf=arr.buf, offset=ops.iadd(arr.offset, Const(k, I)), strides=(), roots=arr.roots)


def norm_axis(el, axis, rank: int, what: str = "axis") -> int:
  a = el.static_int(axis, what) if not isinstance(axis, int) else axis
  if not -rank <= a < rank:
    raise el.error(StaticValueError, f"{what} {a} is out of bounds for array of dimension {rank}")
  return a % rank


# ---------------------------------------------------------------------------
# map
# ---------------------------------------------------------------------------


def block_weight(block: list) -> int:
  """Rough cost of a scratch block: small only if it is straight-line scalars."""
  n = 0
  for s in walk_stmts(block):
    if not isinstance(s, (Assign, _Check, _Comment)):
      return INF_COST
    n += 1
  return n


def _defined_vars(block: list) -> set[int]:
  from ..syntax.ir import stmt_defs

  out: set[int] = set()
  for s in walk_stmts(block):
    out.update(v.uid for v in stmt_defs(s))
  return out


def outer_expr(el, e: Expr, inner: set[int]) -> Expr | None:
  """Rewrite `e` so it no longer mentions variables defined in `inner`."""
  from ..transforms.lowering import outer_expr as _outer_expr

  return _outer_expr(el.pure_defs, e, inner)


def build_map(
  el,
  shape,
  fn: Callable[[tuple], Any],
  what: str = "map",
  *,
  wrap_record_array: bool = False,
) -> ArrayVal:
  """Array whose element (or sub-array) at `idx` is `fn(idx)`.

  `fn` is elaborated once in a scratch block to learn the result type; if
  it yields scalars the result stays delayed so it fuses with its consumer.
  """
  return plain_map(el, shape, fn, what, wrap_record_array=wrap_record_array)


def _flatten_map_tree(el, node, inner_vars: set[int], what: str) -> tuple[tuple, list[tuple]]:
  """Recursively flatten a nested tuple/record return value of `map` into `(tree, leaf_specs)`."""
  from ..syntax.records import record_type as _record_type

  rec = _record_type(node)
  if rec is not None:
    children = []
    specs: list[tuple] = []
    for slot in rec.values(node):
      ch_tree, ch_specs = _flatten_map_tree(el, slot, inner_vars, what)
      children.append(ch_tree)
      specs.extend(ch_specs)
    return ("rec", rec, tuple(children)), specs
  if isinstance(node, tuple):
    children = []
    specs = []
    for slot in node:
      ch_tree, ch_specs = _flatten_map_tree(el, slot, inner_vars, what)
      children.append(ch_tree)
      specs.extend(ch_specs)
    return ("tuple", tuple(children)), specs
  if isinstance(node, RangeVal):
    node = el.range_array(node)
  if isinstance(node, Expr):
    return ("leaf",), [("s", node.type.strong)]
  if isinstance(node, ArrayVal):
    slot_inner = tuple(outer_expr(el, d, inner_vars) for d in node.shape)
    return ("leaf",), [("a", node.elt, slot_inner)]
  raise el.error(
    TypeInferenceError,
    f"tuple elements returned by {what} must be scalars or arrays, got {describe(node)}",
  )


def _extract_map_leaves(el, node, tree: tuple) -> tuple:
  """Extract flat leaf values from a nested tuple/record matching `tree`."""
  out: list = []

  def walk(val, spec: tuple) -> None:
    kind = spec[0]
    if kind == "leaf":
      if isinstance(val, RangeVal):
        val = el.range_array(val)
      out.append(val)
      return
    if kind == "rec":
      _, rec, children = spec
      for item, ch in zip(rec.values(val), children, strict=True):
        walk(item, ch)
      return
    _, children = spec
    for item, ch in zip(val, children, strict=True):
      walk(item, ch)

  walk(node, tree)
  return tuple(out)


def _rebuild_map_tree(tree: tuple, flat_outs: tuple, *, wrap_record_array_rank: int = 0):
  """Rebuild a nested tuple/record structure around flat output arrays."""
  from ..syntax.records import Record, RecordArrayRecord, RecordArrayView

  cursor = 0

  def build(spec: tuple):
    nonlocal cursor
    kind = spec[0]
    if kind == "leaf":
      val = flat_outs[cursor]
      cursor += 1
      return val
    if kind == "rec":
      _, rec, children = spec
      built = [build(ch) for ch in children]
      if wrap_record_array_rank > 0 and type(rec) is Record and rec.cls is not dict:
        return RecordArrayView(rec.cls, rec.names, tuple(built), wrap_record_array_rank)
      if isinstance(rec, RecordArrayRecord):
        if wrap_record_array_rank > 0:
          return RecordArrayView(rec.cls, rec.names, tuple(built), wrap_record_array_rank, dtype=rec.dtype)
        # Rebuilding scalar elements (e.g. inside scan emit projection) uses Record, not RecordArrayView
        if built and all(not isinstance(b, (ArrayVal, RecordArrayView)) for b in built):
          return Record(rec.cls, rec.names).build(built)
      return rec.build(built)
    _, children = spec
    return tuple(build(ch) for ch in children)

  return build(tree)


def _block_has_external_side_effects(blk: list) -> bool:
  """True iff `blk` writes to a buffer not locally allocated inside `blk` or invokes
  an impure `RtCall` / `CallSub`.

  A `par.map` / `par.imap` body with external side effects must materialize eagerly
  rather than returning a lazy `el.delayed` view; otherwise discarding the return value
  silently drops writes under `fusion=True` (#708), consuming it twice duplicates writes,
  and reading the mutated buffer before consuming the result reorders memory effects.
  """
  local_allocs = {st.var.uid for st in walk_stmts(blk) if isinstance(st, Alloc)}
  for st in walk_stmts(blk):
    if isinstance(st, Store) and st.buf.uid not in local_allocs:
      return True
    if isinstance(st, IndexScatter) and any(u.buf.uid not in local_allocs for u in st.updates):
      return True
    if isinstance(st, CallSub):
      return True
    if isinstance(st, Assign) and any(isinstance(x, RtCall) and not x.pure for x in walk_expr(st.value)):
      return True
  return False


def plain_map(
  el,
  shape,
  fn: Callable[[tuple], Any],
  what: str = "map",
  *,
  wrap_record_array: bool = False,
) -> ArrayVal:
  shape = tuple(el.tmp(d, "n") for d in shape)
  probe = tuple(Var("i", I) for _ in shape)
  for v, d in zip(probe, shape):
    el.nonneg.add(v.uid)
    el.upper[v.uid] = d
  # the result may be evaluated later, after variables have been rebound or
  # the calling function has returned: pin the lexical context
  context = el.capture()
  user_fn = fn

  def fn(idx):
    with el.restored(context):
      return user_fn(idx)

  el.loop_depth += 1
  try:
    with el.trial() as blk:
      from ..syntax.records import record_type as _record_type

      r = fn(probe)
      r_rec = _record_type(r)
      if isinstance(r, tuple) or r_rec is not None:
        inner_vars = _defined_vars(blk) | {v.uid for v in probe}
        out_tree, tuple_specs = _flatten_map_tree(el, r, inner_vars, what)
        if not tuple_specs:
          raise el.error(UnsupportedError, f"the function passed to {what} returned an empty tuple")
        is_tuple = True
      else:
        is_tuple = False
        if isinstance(r, RangeVal):
          r = el.range_array(r)
        if not isinstance(r, (Expr, ArrayVal)):
          raise el.error(
            TypeInferenceError,
            f"the function passed to {what} must return a scalar or an array, got {describe(r)}",
          )
        weight = block_weight(blk)
        if isinstance(r, ArrayVal):
          inner_vars = _defined_vars(blk) | {v.uid for v in probe}
          inner_shape = [outer_expr(el, d, inner_vars) for d in r.shape]
          r_cost, r_elt, r_rank = r.cost, r.elt, r.rank
          r_concrete = r.buf is not None
        else:
          r_type = r.type.strong
  finally:
    el.loop_depth -= 1

  if is_tuple:
    ssa_ad_on = getattr(el, "_ssa_ad_ctx", None) is not None
    blk_has_callsub = ssa_ad_on and any(isinstance(st, CallSub) for st in walk_stmts(blk))
    mapped_vals = _tuple_map(
      el,
      shape,
      lambda idx: _extract_map_leaves(el, fn(idx), out_tree),
      tuple_specs,
      what,
      use_for_nest=blk_has_callsub,
    )
    return _rebuild_map_tree(out_tree, mapped_vals, wrap_record_array_rank=len(shape) if wrap_record_array else 0)

  if isinstance(r, Expr):
    ssa_ad_on = getattr(el, "_ssa_ad_ctx", None) is not None
    blk_has_nested_ops = ssa_ad_on and any(isinstance(st, (Alloc, IndexMap, CallSub)) for st in walk_stmts(blk))
    if blk_has_nested_ops:
      # Materialize into an array via a structured ForRange nest so SSA AD lifts
      # nested allocations / convolutions / reductions inside the mapped body cleanly.
      out = el.alloc_array(r_type, shape, label="map_out")

      def _emit_scalar_for_nest(ax_i: int, cur_idx: tuple):
        if ax_i == len(shape):
          val = cast(el.as_scalar(fn(cur_idx), f"result of {what}"), r_type)
          st = Store(out.buf, el.index_expr(out, cur_idx), val)
          el.ssa_emitter.record_store(st, out, tuple(cur_idx))
          el.emit(st)
          return
        v = Var("mi", I)
        el.nonneg.add(v.uid)
        el.upper[v.uid] = shape[ax_i]
        sc = el.new_scope("loop")
        fb: list = []
        with el.in_block(fb, sc, loop=True):
          _emit_scalar_for_nest(ax_i + 1, cur_idx + (v,))
        el.emit(ForRange(v, ZERO, shape[ax_i], ONE, fb, sc))

      _emit_scalar_for_nest(0, ())
      el.record_store(out)
      return out

    _origin_blame = el.blame() if ssa_ad_on else None

    def at(idx):
      sctx = getattr(el, "_ssa_ad_ctx", None) if _origin_blame is not None else None
      if sctx is not None:
        prev_b = sctx.blame_override
        sctx.blame_override = _origin_blame
        try:
          v = fn(tuple(idx))
        finally:
          sctx.blame_override = prev_b
      else:
        v = fn(tuple(idx))
      return cast(el.as_scalar(v, f"result of {what}"), r_type)

    arr = el.delayed(r_type, shape, at, roots=None, cost=min(weight + 1, INF_COST))
    if _block_has_external_side_effects(blk):
      return el.as_concrete(arr)
    return arr

  lead = len(shape)
  if all(d is not None for d in inner_shape):
    inner_shape = tuple(el.tmp(d, "n") for d in inner_shape)
    full = shape + inner_shape
    ssa_ad_on = getattr(el, "_ssa_ad_ctx", None) is not None
    blk_has_callsub = ssa_ad_on and any(isinstance(st, CallSub) for st in walk_stmts(blk))
    if not _block_has_external_side_effects(blk) and (
      weight + r_cost <= CHEAP_COST or (ssa_ad_on and not r_concrete and not blk_has_callsub)
    ):
      # pure and cheap (or pure delayed under SSA AD): stay fully delayed -> flat single IndexMap
      def at(idx):
        sub = fn(tuple(idx[:lead]))
        return el.elem(sub, idx[lead:])

      return el.delayed(r_elt, full, at, roots=None, cost=weight + r_cost + (1 if r_concrete else 0))
    out = el.alloc_array(r_elt, full, label="out")

    def body(idx):
      sub = el.as_array(fn(tuple(idx)))
      for d, expect in zip(sub.shape, inner_shape):
        if not el.dim_equal(d, expect):
          el.check(
                        cmp("eq", d, expect), "ValueError",
                        f"the function passed to {what} returned arrays of different shapes ({{0}} vs {{1}})",
                        d, expect,
                    )  # fmt: skip
      el.store_array(sub_view(el, out, idx), sub)

    if blk_has_callsub:
      # Emit structured ForRange nest so SSA AD differentiates nested CustomAD/Checkpoint via SetSlice!
      def _emit_for_nest(ax_i: int, cur_idx: tuple):
        if ax_i == len(shape):
          body(cur_idx)
          return
        v = Var("mi", I)
        el.nonneg.add(v.uid)
        el.upper[v.uid] = shape[ax_i]
        sc = el.new_scope("loop")
        fb: list = []
        with el.in_block(fb, sc, loop=True):
          _emit_for_nest(ax_i + 1, cur_idx + (v,))
        el.emit(ForRange(v, ZERO, shape[ax_i], ONE, fb, sc))

      _emit_for_nest(0, ())
    else:
      el.loop_nest(shape, body)
    return out

  # the shape of each result depends on the element: evaluate the first one to learn it
  total = el.tmp(ops.iprod(shape), "total")
  target = el.make_target(("a", r_elt, lead + r_rank), None, "out", el.scope)
  outer_blk = el.block
  some: list = []
  none: list = []
  with el.in_block(some):
    first = el.as_concrete(el.as_array(fn(el.unravel(ZERO, shape))))
    inner_shape = first.shape
    out = el.alloc_array(r_elt, shape + inner_shape, label="out")
    el.store_array(sub_view(el, out, el.unravel(ZERO, shape)), first)

    def body(idx):
      sub = el.as_array(fn(tuple(idx)))
      for d, expect in zip(sub.shape, inner_shape):
        el.check(
                    cmp("eq", d, expect), "ValueError",
                    f"the function passed to {what} returned arrays of different shapes ({{0}} vs {{1}})",
                    d, expect,
                )  # fmt: skip
      el.store_array(sub_view(el, out, idx), sub)

    rest = el.tmp(ops.isub(total, 1), "rest")
    el.index_map(
      (rest,), lambda flat: body(el.unravel(ops.iadd(flat[0], 1), shape)), ordered=not el.can_parallel(shape)
    )
    el.assign_target(target, out)
  with el.in_block(none):
    empty = el.alloc_array(r_elt, shape + (ZERO,) * r_rank, label="out")
    el.assign_target(target, empty)
  from ..syntax.ir import If

  outer_blk.append(If(cmp("gt", total, 0), some, none))
  return target


def _tuple_map(el, shape, fn, specs, what, *, use_for_nest: bool = False):
  """Stack tuple outputs, using the first lane once to discover dependent dimensions."""

  def allocate(first=None):
    arrays = []
    for slot, spec in enumerate(specs):
      trailing = spec[2] if spec[0] == "a" else ()
      if any(dim is None for dim in trailing):
        trailing = tuple(
          dim if dim is not None else (ZERO if first is None else el.as_array(first[slot]).shape[axis])
          for axis, dim in enumerate(trailing)
        )
      arrays.append(el.alloc_array(spec[1], shape + tuple(trailing), label=f"out{slot}"))
    return tuple(arrays)

  def store(outs, idx, values):
    for out, spec, value in zip(outs, specs, values):
      if spec[0] == "s":
        pos = el.tmp(el.index_expr(out, idx), "pos")
        st = Store(out.buf, pos, cast(el.as_scalar(value, f"result of {what}"), spec[1]))
        el.ssa_emitter.record_store(st, out, tuple(idx))
        el.emit(st)
      else:
        sub = el.as_array(value)
        for actual, expected in zip(sub.shape, out.shape[len(shape) :]):
          if not el.dim_equal(actual, expected):
            el.check(
              cmp("eq", actual, expected),
              "ValueError",
              f"the function passed to {what} returned arrays of different shapes ({{0}} vs {{1}})",
              actual,
              expected,
            )
        el.store_array(sub_view(el, out, idx), sub)

  if all(spec[0] == "s" or all(dim is not None for dim in spec[2]) for spec in specs):
    outs = allocate()
    if use_for_nest:

      def _emit_for_nest(ax_i: int, cur_idx: tuple):
        if ax_i == len(shape):
          store(outs, cur_idx, fn(cur_idx))
          return
        v = Var("mi", I)
        el.nonneg.add(v.uid)
        el.upper[v.uid] = shape[ax_i]
        sc = el.new_scope("loop")
        fb: list = []
        with el.in_block(fb, sc, loop=True):
          _emit_for_nest(ax_i + 1, cur_idx + (v,))
        el.emit(ForRange(v, ZERO, shape[ax_i], ONE, fb, sc))

      _emit_for_nest(0, ())
    else:
      el.loop_nest(shape, lambda idx: store(outs, idx, fn(tuple(idx))))
    return outs

  from ..syntax.ir import If

  targets = tuple(
    el.make_target(("a", spec[1], len(shape) + (len(spec[2]) if spec[0] == "a" else 0)), None, "out", el.scope)
    for spec in specs
  )
  total = el.tmp(ops.iprod(shape), "total")
  some, none = [], []
  with el.in_block(some):
    idx0 = el.unravel(ZERO, shape)
    first = fn(idx0)
    outs = allocate(first)
    store(outs, idx0, first)

    def rest(flat):
      idx = el.unravel(ops.iadd(flat[0], 1), shape)
      store(outs, idx, fn(idx))

    rest_n = el.tmp(ops.isub(total, 1), "rest")
    if use_for_nest:
      fv = Var("mf", I)
      el.nonneg.add(fv.uid)
      el.upper[fv.uid] = rest_n
      fsc = el.new_scope("loop")
      fblk: list = []
      with el.in_block(fblk, fsc, loop=True):
        rest((fv,))
      el.emit(ForRange(fv, ZERO, rest_n, ONE, fblk, fsc))
    else:
      el.index_map((rest_n,), rest, ordered=not el.can_parallel(shape))
    for target, out in zip(targets, outs):
      el.assign_target(target, out)
  with el.in_block(none):
    for target, empty in zip(targets, allocate()):
      el.assign_target(target, empty)
  el.emit(If(cmp("gt", total, 0), some, none))
  return targets


def sub_view(el, arr: ArrayVal, idx) -> ArrayVal:
  """`arr[idx]` for a full leading index (a view of the trailing dims)."""
  lead = len(idx)
  mapping = [(None, i, ZERO) for i in idx] + [(k, ZERO, ops.ONE) for k in range(arr.rank - lead)]
  return el.remap(arr, arr.shape[lead:], mapping, consumed=True)


# ---------------------------------------------------------------------------
# reduce / scan
# ---------------------------------------------------------------------------


def _is_lossless_widening(src, dst) -> bool:
  """True when casting `src -> dst` preserves every value without narrowing or
  truthiness collapse (e.g. `int64 -> bool` is NOT value-preserving)."""
  if src.strong is dst.strong:
    return True
  if dst.kind == "b":
    return False
  if src.kind == "b":
    return True
  if src.kind == dst.kind:
    return dst.bits >= src.bits
  if src.kind == "u" and dst.kind == "i":
    return dst.bits > src.bits
  if src.kind in ("i", "u") and dst.kind == "f":
    return (dst.bits == 32 and src.bits <= 16) or (dst.bits == 64 and src.bits <= 32)
  return False


def _strip(e: Expr) -> Expr:
  while isinstance(e, ops.Cast) and _is_lossless_widening(e.arg.type, e.type):
    e = e.arg
  return e


_KNOWN_ASSOC_UFUNCS = frozenset(
  {
    "add",
    "mul",
    "min",
    "max",
    "logical_and",
    "logical_or",
    "bitand",
    "bitor",
    "bitxor",
    "logaddexp",
    "logaddexp2",
  }
)


def _fast_associative_combiner(
  uf: prims.UFunc,
  acc_type: ScalarType,
  x_type: ScalarType,
  python: bool = False,
) -> tuple[ScalarType, bool, str] | None:
  """Resolve accumulator type and canonical associative op for a known ufunc
  without running speculative `el.trial()` probing."""
  if uf.name not in _KNOWN_ASSOC_UFUNCS:
    return None
  for _ in range(6):
    try:
      _, r_type = prims.resolve(uf, (acc_type, x_type), python)
    except TypeError:
      return None
    new = join(acc_type, r_type)
    if new is acc_type:
      break
    acc_type = new
  else:
    return None
  name = uf.name
  if name == "add":
    return acc_type, True, ("or" if r_type.kind == "b" else "add")
  if name == "mul":
    return acc_type, True, ("and" if r_type.kind == "b" else "mul")
  if name == "min":
    return acc_type, True, ("and" if r_type.kind == "b" else "min")
  if name == "max":
    return acc_type, True, ("or" if r_type.kind == "b" else "max")
  if name == "bitand":
    return acc_type, True, ("and" if r_type.kind == "b" else "bitand")
  if name == "bitor":
    return acc_type, True, ("or" if r_type.kind == "b" else "bitor")
  if name == "bitxor":
    return (acc_type, True, "bitxor") if r_type.kind != "b" else None
  if name in ("logical_and", "logical_or"):
    if acc_type.kind == "b" and x_type.kind == "b":
      return acc_type, True, ("and" if name == "logical_and" else "or")
    return None
  if name in ("logaddexp", "logaddexp2"):
    if acc_type.strong is x_type.strong and r_type.strong is acc_type.strong:
      return acc_type, True, "structured"
    return None
  return None


def _is_structured_container(v) -> bool:
  from ..syntax.records import record_type as _record_type

  return isinstance(v, tuple) or _record_type(v) is not None


def _zero_const(t: ScalarType) -> Const:
  if t.kind == "b":
    return Const(False, t)
  if t.kind == "f":
    return Const(0.0, t)
  return Const(0, t)


def _same_tree_shape(a: tuple, b: tuple) -> bool:
  if a[0] != b[0]:
    return False
  if a[0] == "leaf":
    return True
  if a[0] == "rec":
    return (
      a[1] == b[1] and len(a[2]) == len(b[2]) and all(_same_tree_shape(x, y) for x, y in zip(a[2], b[2], strict=True))
    )
  return len(a[1]) == len(b[1]) and all(_same_tree_shape(x, y) for x, y in zip(a[1], b[1], strict=True))


def _try_flatten_scalar_tree(
  el, node, what: str, expected_tree: tuple | None = None
) -> tuple[tuple, list[Expr]] | None:
  """Recursively flatten a nested tuple/record of scalar leaves into `(tree, flat_exprs)`.

  When `expected_tree` is provided, `dict` records with matching key sets are
  aligned by key name (regardless of insertion order) to match `expected_tree`.
  Returns `None` if any leaf is a non-0d array or non-scalar value.
  """
  from ..syntax.records import record_type as _record_type

  rec = _record_type(node)
  if rec is not None:
    if (
      rec.cls is dict
      and expected_tree is not None
      and expected_tree[0] == "rec"
      and expected_tree[1].cls is dict
      and set(rec.names) == set(expected_tree[1].names)
    ):
      rec = expected_tree[1]
      slots = tuple(node[name] for name in rec.names)
    else:
      slots = rec.values(node)
    exp_children = (
      expected_tree[2]
      if (expected_tree is not None and expected_tree[0] == "rec" and expected_tree[1] == rec)
      else (None,) * len(slots)
    )
    children = []
    flat: list[Expr] = []
    for slot, ec in zip(slots, exp_children, strict=True):
      res = _try_flatten_scalar_tree(el, slot, what, ec)
      if res is None:
        return None
      ch_tree, ch_flat = res
      children.append(ch_tree)
      flat.extend(ch_flat)
    return ("rec", rec, tuple(children)), flat
  if isinstance(node, tuple):
    exp_children = (
      expected_tree[1]
      if (expected_tree is not None and expected_tree[0] == "tuple" and len(expected_tree[1]) == len(node))
      else (None,) * len(node)
    )
    children = []
    flat = []
    for slot, ec in zip(node, exp_children, strict=True):
      res = _try_flatten_scalar_tree(el, slot, what, ec)
      if res is None:
        return None
      ch_tree, ch_flat = res
      children.append(ch_tree)
      flat.extend(ch_flat)
    return ("tuple", tuple(children)), flat
  if isinstance(node, ArrayVal) and node.rank == 0:
    return ("leaf",), [el.as_scalar(node, what)]
  if isinstance(node, Expr):
    return ("leaf",), [node]
  return None


def _flatten_scalar_tree(el, node, what: str, expected_tree: tuple | None = None) -> tuple[tuple, list[Expr]]:
  res = _try_flatten_scalar_tree(el, node, what, expected_tree)
  if res is None:
    raise el.error(
      TypeInferenceError,
      f"the function passed to {what} must return a tuple or record of scalars matching the accumulator, got {describe(node)}",
    )
  return res


def _infer_structured_acc_types(
  el,
  init_tree: tuple,
  init_flat: list[Expr],
  x_type: ScalarType,
  combine: Callable[[Any, Any], Any],
  what: str,
) -> tuple[list[ScalarType], bool, str | None]:
  """Infer stabilized strong scalar accumulator types and optional single-field associativity."""
  acc_types: list[ScalarType] = [v.type for v in init_flat]
  associative = False
  assoc_op: str | None = None
  el.loop_depth += 1
  try:
    for _ in range(6):
      acc_vars = [Var(f"acc{k}", t) for k, t in enumerate(acc_types)]
      x_var = Var("x", x_type)
      acc_obj = _rebuild_map_tree(init_tree, tuple(acc_vars))
      with el.trial() as blk:
        r = combine(acc_obj, x_var)
        r_tree, r_flat = _flatten_scalar_tree(el, r, what, init_tree)
        if not _same_tree_shape(r_tree, init_tree):
          raise el.error(
            TypeInferenceError,
            f"the function passed to {what} must preserve the accumulator structure",
          )
        r_types = [rv.type for rv in r_flat]
        # Only a single-leaf accumulator with matching input dtype can have an
        # associative (S, S) -> S combiner over scalar inputs.
        if len(acc_types) == 1 and acc_types[0].strong is x_type.strong and r_types[0].strong is acc_types[0].strong:
          a0, r0 = acc_vars[0], r_flat[0]
          core_e = _strip(r0)
          if (
            not blk
            and isinstance(core_e, ops.Prim)
            and core_e.op in ops.ASSOCIATIVE
            and len(core_e.args) == 2
            and {id(_strip(core_e.args[0])), id(_strip(core_e.args[1]))} == {id(a0), id(x_var)}
          ):
            associative = True
            assoc_op = core_e.op
          else:
            from ..transforms.algebraic_properties import analyze_combiner_ir

            laws = analyze_combiner_ir(blk, [a0], [x_var], [r0])
            if len(laws) == 1 and laws[0].associative:
              associative = True
              assoc_op = laws[0].canonical_op if laws[0].canonical_op in ops.ASSOCIATIVE else "structured"
            else:
              associative = False
              assoc_op = None
        else:
          associative = False
          assoc_op = None
      new_types = [join(at, rt) for at, rt in zip(acc_types, r_types, strict=True)]
      if all(nt is at for nt, at in zip(new_types, acc_types, strict=True)):
        break
      acc_types = new_types
    else:
      raise el.error(TypeInferenceError, f"the result type of the function passed to {what} does not stabilise")
  finally:
    el.loop_depth -= 1
  return [t.strong for t in acc_types], associative, assoc_op


def _reduce_structured_values(
  el,
  shape: tuple[Expr, ...],
  elem: Callable[[tuple], Any],
  combine: Callable[[Any, Any], Any],
  init,
  x_type: ScalarType,
  what: str = "reduce",
  assume_associative: bool | None = None,
):
  """Fold `combine(state, scalar) -> state` over scalars `elem(idx)` with a structured `init`."""
  parsed = _try_flatten_scalar_tree(el, init, what)
  if parsed is None:
    # Structured init contains non-0d arrays: run a sequential fold over unraveled indices.
    total = el.tmp(ops.iprod(shape), "total")
    return reduce_arrays(el, total, lambda flat: elem(el.unravel(flat, shape)), combine, init=init, what=what)

  init_tree, init_flat = parsed
  if not init_flat:
    raise el.error(TypeInferenceError, f"{what}() init tuple or record must not be empty")

  acc_types, associative, assoc_op = _infer_structured_acc_types(el, init_tree, init_flat, x_type, combine, what)
  if assume_associative is False:
    associative = False
    assoc_op = None

  from ..syntax.ir import Carry, Fold, IndexReduce

  index = tuple(Var("i", I) for _ in shape)
  for v, d in zip(index, shape):
    el.nonneg.add(v.uid)
    el.upper[v.uid] = d
  threads = bool(associative and assoc_op is not None and el.can_parallel(shape))
  body: list = []
  scope = el.new_scope("loop")
  with el.in_block(body, scope, loop=True, par=threads, full_axes=tuple(zip(index, shape))):
    value = el.tmp(el.as_scalar(elem(index), "element"), "x")

  a_vars = [Var(f"acc{k}", t) for k, t in enumerate(acc_types)]
  b0 = Var("x", value.type)
  b_dummies = [Var(f"x{k}", acc_types[k]) for k in range(1, len(acc_types))]
  combine_block: list = []
  with el.in_block(combine_block, loop=True):
    acc_obj = _rebuild_map_tree(init_tree, tuple(a_vars))
    res_raw = combine(acc_obj, b0)
    res_tree, res_flat = _flatten_scalar_tree(el, res_raw, what, init_tree)
    if not _same_tree_shape(res_tree, init_tree):
      raise el.error(TypeInferenceError, f"the function passed to {what} must preserve the accumulator structure")
    combined_vals = [cast(rv, t) for rv, t in zip(res_flat, acc_types, strict=True)]

  res_vars = [Var(f"red{k}", t) for k, t in enumerate(acc_types)]
  carries = [
    Carry(
      res_vars[k],
      _zero_const(acc_types[k]),
      a_vars[k],
      b_dummies[k - 1],
      combined_vals[k],
      cast(init_flat[k], acc_types[k]),
    )
    for k in range(1, len(acc_types))
  ]
  fold = Fold(
    res_vars[0],
    value,
    a_vars[0],
    b0,
    combine_block,
    combined_vals[0],
    cast(init_flat[0], acc_types[0]),
    assoc_op if associative else None,
    None,
    carries=carries,
  )
  el.emit(IndexReduce(shape, index, body, [fold], scope, el.scope, threads, el.loc()))
  return _rebuild_map_tree(init_tree, tuple(res_vars))


def reduce_values(
  el,
  shape,
  elem: Callable[[tuple], Any],
  combine: Callable[[Any, Any], Any],
  init=None,
  what: str = "reduce",
  assume_associative: bool | None = None,
  known_ufunc: prims.UFunc | None = None,
  known_op: str | None = None,
  known_python: bool = False,
  elem_type: ScalarType | None = None,
):
  """Fold `combine` over the scalars `elem(idx)` for all `idx` in `shape`.

  Runs as a chunked parallel reduction when `combine` is a recognised
  associative primitive (or `assume_associative` says so).
  """
  shape = tuple(el.tmp(d, "n") for d in shape)
  probe: tuple[Var, ...] | None = None

  def _get_probe() -> tuple[Var, ...]:
    nonlocal probe
    if probe is None:
      probe = tuple(Var("i", I) for _ in shape)
      for v, d in zip(probe, shape):
        el.nonneg.add(v.uid)
        el.upper[v.uid] = d
    return probe

  if known_ufunc is None:
    if isinstance(combine, prims.UFunc):
      known_ufunc = combine
    elif isinstance(combine, np.ufunc):
      known_ufunc = prims.BY_NUMPY.get(combine)

  # ---- types: iterate acc = combine(acc, x) to a fixed point
  if elem_type is not None:
    x_type = elem_type
  else:
    el.loop_depth += 1
    try:
      with el.trial():
        x0 = elem(_get_probe())
        if not isinstance(x0, Expr):
          raise el.error(TypeInferenceError, f"{what} expects scalar elements here, got {describe(x0)}")
        x_type = x0.type
    finally:
      el.loop_depth -= 1

  if init is not None and _is_structured_container(init):
    return _reduce_structured_values(
      el, shape, elem, combine, init, x_type, what=what, assume_associative=assume_associative
    )

  acc_type = init.type if init is not None else x_type
  fast = None
  if known_op is not None and known_op in ops.ASSOCIATIVE and (init is None or acc_type is x_type):
    fast = (acc_type, True, known_op)
  elif known_ufunc is not None:
    fast = _fast_associative_combiner(known_ufunc, acc_type, x_type, python=known_python)

  if fast is not None:
    acc_type, associative, assoc_op = fast
  else:
    associative = False
    assoc_op = None
    el.loop_depth += 1
    try:
      for _ in range(6):
        a, x = Var("acc", acc_type), Var("x", x_type)
        with el.trial() as blk:
          r = combine(a, x)
          if not isinstance(r, Expr):
            raise el.error(
              TypeInferenceError,
              f"the function passed to {what} must return a scalar when given scalars, got {describe(r)}",
            )
          r_type = r.type
          core = _strip(r)
          if (
            not blk
            and isinstance(core, ops.Prim)
            and core.op in ops.ASSOCIATIVE
            and len(core.args) == 2
            and {id(_strip(core.args[0])), id(_strip(core.args[1]))} == {id(a), id(x)}
          ):
            associative = True
            assoc_op = core.op
          elif acc_type.strong is x_type.strong and r_type.strong is acc_type.strong:
            from ..transforms.algebraic_properties import analyze_combiner_ir

            laws = analyze_combiner_ir(blk, [a], [x], [r])
            if len(laws) == 1 and laws[0].associative:
              associative = True
              assoc_op = laws[0].canonical_op if laws[0].canonical_op in ops.ASSOCIATIVE else "structured"
            else:
              associative = False
              assoc_op = None
          else:
            associative = False
            assoc_op = None
        new = join(acc_type, r_type)
        if new is acc_type:
          break
        acc_type = new
      else:
        raise el.error(TypeInferenceError, f"the result type of the function passed to {what} does not stabilise")
    finally:
      el.loop_depth -= 1
  if assume_associative is not None:
    associative = assume_associative
  # the fold itself is an operator statement; what loops it becomes is up to the passes
  from ..syntax.ir import ErrorInfo, Fold, IndexReduce

  index = tuple(Var("i", I) for _ in shape)
  for v, d in zip(index, shape):
    el.nonneg.add(v.uid)
    el.upper[v.uid] = d
  threads = bool(associative and assoc_op is not None and el.can_parallel(shape))
  body: list = []
  scope = el.new_scope("loop")
  with el.in_block(body, scope, loop=True, par=threads, full_axes=tuple(zip(index, shape))):
    value = el.tmp(el.as_scalar(elem(index), "element"), "x")
  a, b = Var("acc", acc_type), Var("x", value.type)
  combine_block: list = []
  with el.in_block(combine_block, loop=True):
    combined = cast(el.as_scalar(combine(a, b), "reduction result"), acc_type)
  result = Var("red", acc_type)
  empty = (
    None if init is not None else ErrorInfo("ValueError", f"zero-size array to {what}, which has no identity", el.loc())
  )
  fold = Fold(
    result, value, a, b, combine_block, combined, None if init is None else cast(init, acc_type),
    assoc_op if associative else None, empty,
  )  # fmt: skip
  el.emit(IndexReduce(shape, index, body, [fold], scope, el.scope, threads, el.loc()))
  return result


def reduce_arrays(el, n: Expr, elem: Callable[[Expr], Any], combine, init=None, what: str = "reduce"):
  """Sequential fold whose accumulator is an array (e.g. reducing over rows)."""
  n = el.tmp(n, "n")
  if init is None:
    el.check(cmp("gt", n, 0), "ValueError", f"zero-size array to {what}, which has no identity")
    first = elem(ZERO)
    start: Expr = ops.ONE
  else:
    first, start = init, ZERO
  # result type: fixed point of combine over value types
  vt = el.vtype(first)
  el.loop_depth += 1
  try:
    for _ in range(6):
      with el.trial():
        probe_acc = el.make_target(vt, first, "acc", el.scope, unknown_roots=True)
        r = combine(probe_acc, elem(Var("i", I)))
        new = el.join_vtypes(vt, el.vtype(r))
      if new is None:
        raise el.error(
          TypeInferenceError,
          f"the function passed to {what} returns {describe(r)}, which cannot be combined with "
          f"an accumulator of type {el.describe_vtype(vt)}",
        )
      if new == vt:
        break
      vt = new
  finally:
    el.loop_depth -= 1
  target = el.make_target(vt, first, "acc", el.scope, unknown_roots=True)
  el.assign_target(target, first)

  def body(i):
    r = combine(target, elem(i))
    el.assign_target(target, el.snapshot(r))

  el.for_range(start, n, body)
  return target


def _scan_structured_values(el, n: Expr, elem, combine, init, x_type: ScalarType, what: str = "scan"):
  """Running fold over a 1-d sequence of scalars with a structured tuple/record `init`."""
  parsed = _try_flatten_scalar_tree(el, init, what)
  if parsed is None:
    raise el.error(UnsupportedError, f"{what}() with an array-valued 'init' is not supported")
  init_tree, init_flat = parsed
  if not init_flat:
    raise el.error(TypeInferenceError, f"{what}() init tuple or record must not be empty")

  acc_types, associative, assoc_op = _infer_structured_acc_types(el, init_tree, init_flat, x_type, combine, what)

  from ..syntax.ir import Carry, Fold, IndexScan

  threads = bool(associative and assoc_op is not None and el.can_parallel((n,)))
  out_arrays = [el.alloc_array(t, (n,), label="scan") for t in acc_types]

  index = Var("i", I)
  el.nonneg.add(index.uid)
  el.upper[index.uid] = n
  body: list = []
  scope = el.new_scope("loop")
  with el.in_block(body, scope, loop=True, par=threads):
    value = el.tmp(el.as_scalar(elem(index), "element"), "sx")

  a_vars = [Var(f"sacc{k}", t) for k, t in enumerate(acc_types)]
  b0 = Var("sx", value.type)
  b_dummies = [Var(f"sx{k}", acc_types[k]) for k in range(1, len(acc_types))]
  combine_block: list = []
  with el.in_block(combine_block, loop=True):
    res_raw = combine(_rebuild_map_tree(init_tree, tuple(a_vars)), b0)
    res_tree, res_flat = _flatten_scalar_tree(el, res_raw, what, init_tree)
    if not _same_tree_shape(res_tree, init_tree):
      raise el.error(TypeInferenceError, f"the function passed to {what} must preserve the accumulator structure")
    combined_vals = [cast(rv, t) for rv, t in zip(res_flat, acc_types, strict=True)]

  res_vars = [Var(f"srun{k}", t) for k, t in enumerate(acc_types)]
  emit_block = [Store(arr.buf, index, rv) for arr, rv in zip(out_arrays, res_vars, strict=True)]
  carries = [
    Carry(
      res_vars[k],
      _zero_const(acc_types[k]),
      a_vars[k],
      b_dummies[k - 1],
      combined_vals[k],
      cast(init_flat[k], acc_types[k]),
    )
    for k in range(1, len(acc_types))
  ]
  fold = Fold(
    res_vars[0],
    value,
    a_vars[0],
    b0,
    combine_block,
    combined_vals[0],
    cast(init_flat[0], acc_types[0]),
    op=assoc_op if associative else None,
    carries=carries,
  )
  el.emit(IndexScan(n, index, body, fold, emit_block, scope, threads, el.loc()))
  for arr in out_arrays:
    el.record_store(arr)
  return _rebuild_map_tree(init_tree, tuple(out_arrays))


def scan_values(el, n: Expr, elem, combine, init=None, what: str = "scan"):
  """Running fold over a 1-d sequence of scalars; returns all partial results."""
  n = el.tmp(n, "n")
  probe = Var("i", I)
  el.nonneg.add(probe.uid)
  el.upper[probe.uid] = n
  el.loop_depth += 1
  try:
    with el.trial():
      x0 = elem(probe)
      if not isinstance(x0, Expr):
        raise el.error(UnsupportedError, f"{what} over sub-arrays is not supported; scan a 1-d array")
      x_type = x0.type
  finally:
    el.loop_depth -= 1

  if init is not None and _is_structured_container(init):
    return _scan_structured_values(el, n, elem, combine, init, x_type, what=what)

  el.loop_depth += 1
  try:
    acc_type = init.type if init is not None else x_type
    for _ in range(6):
      with el.trial():
        r = combine(Var("acc", acc_type), Var("x", x_type))
        if not isinstance(r, Expr):
          raise el.error(TypeInferenceError, f"the function passed to {what} must return a scalar")
        r_type = r.type
      new = join(acc_type, r_type)
      if new is acc_type:
        break
      acc_type = new
  finally:
    el.loop_depth -= 1
  out = el.alloc_array(acc_type.strong, (n,), label="scan")
  # the scan itself is an operator statement; what loops it becomes is up to the passes
  from ..syntax.ir import Fold, IndexScan

  assoc_op = _associative_op(el, combine, acc_type, x_type)
  threads = assoc_op is not None and el.can_parallel((n,))
  index = Var("i", I)
  el.nonneg.add(index.uid)
  el.upper[index.uid] = n
  body: list = []
  scope = el.new_scope("loop")
  with el.in_block(body, scope, loop=True, par=threads, full_axes=((index, n),)):
    value = el.tmp(el.as_scalar(elem(index), "element"), "x")
  a, b = Var("acc", acc_type), Var("x", value.type)
  combine_block: list = []
  with el.in_block(combine_block, loop=True):
    combined = cast(el.as_scalar(combine(a, b), "scan result"), acc_type)
  result = Var("run", acc_type)
  fold = Fold(result, value, a, b, combine_block, combined, None if init is None else cast(init, acc_type), op=assoc_op)
  el.emit(
    IndexScan(n, index, body, fold, [Store(out.buf, index, cast(result, acc_type.strong))], scope, threads, el.loc())
  )
  return out


def _associative_op(el, combine, acc_type, x_type) -> str | None:
  """Return the associative primitive name (or `"structured"`) if `combine` may be regrouped, else None."""
  a, x = Var("acc", acc_type), Var("x", x_type)
  el.loop_depth += 1
  try:
    with el.trial() as blk:
      r = combine(a, x)
      core = _strip(r) if isinstance(r, Expr) else None
      if (
        not blk
        and isinstance(core, ops.Prim)
        and core.op in ops.ASSOCIATIVE
        and len(core.args) == 2
        and {id(_strip(core.args[0])), id(_strip(core.args[1]))} == {id(a), id(x)}
      ):
        return core.op
      if isinstance(r, Expr) and acc_type.strong is x_type.strong and r.type.strong is acc_type.strong:
        from ..transforms.algebraic_properties import analyze_combiner_ir

        laws = analyze_combiner_ir(blk, [a], [x], [r])
        if len(laws) == 1 and laws[0].associative:
          return laws[0].canonical_op if laws[0].canonical_op in ops.ASSOCIATIVE else "structured"
      return None
  finally:
    el.loop_depth -= 1


def _is_associative(el, combine, acc_type, x_type) -> bool:
  return _associative_op(el, combine, acc_type, x_type) is not None


def along_axis(
  el, arr: ArrayVal, axis: int, fn: Callable[[ArrayVal], Any], what: str = "reduction", *, stream=False
) -> Any:
  """Apply `fn` to every 1-d slice of `arr` along `axis` (delayed)."""
  if arr.rank == 1:
    return fn(arr)
  if not stream and arr.buf is None and arr.cost > CHEAP_COST:
    arr = el.as_concrete(arr)
  el.consume(arr)
  lead = arr.shape[:axis] + arr.shape[axis + 1 :]

  def at(idx):
    mapping = []
    k2 = 0
    for k in range(arr.rank):
      if k == axis:
        mapping.append((0, ZERO, ops.ONE))
      else:
        mapping.append((None, idx[k2], ZERO))
        k2 += 1
    return fn(el.remap(arr, (arr.shape[axis],), mapping, consumed=True))

  return build_map(el, lead, at, what)


def is_scalar(v) -> bool:
  return isinstance(v, Expr)


def static_type(el, v) -> TypeVal | None:
  return v if isinstance(v, TypeVal) else None


__all__ = [n for n in dir() if not n.startswith("__")]
_ = (Int64, walk_expr)
