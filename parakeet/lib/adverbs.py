"""Parakeet's higher-order array operators: map, reduce, scan, allpairs, ...

Inside compiled code these are fused with their function arguments.  Called
directly from Python they compile a small wrapper on the fly, so
``parakeet.map(f, x)`` works without decorating anything.
"""

from __future__ import annotations

import builtins
import functools

import numpy as np

from .. import prims
from ..errors import CompileError, StaticValueError, TypeInferenceError, UnsupportedError
from ..ndtypes import Int64
from ..syntax import ops
from ..syntax.ir import Const, Expr, Var
from ..syntax.ops import ZERO, I, cast, cmp
from ..syntax.records import ComplexArray, Record, RecordArrayRecord, RecordArrayView, StructuredView
from ..syntax.records import record_type as _record_type
from ..syntax.values import CHEAP_COST, ArrayVal, RangeVal, describe
from ..tree import tree_map as _py_tree_map
from ..tree import tree_map_arrays as _py_tree_map_arrays
from ..tree import tree_map_floating as _py_tree_map_floating
from . import core
from .core import FUNCTIONS, NAMES, along_axis, build_map, norm_axis, reduce_arrays, reduce_values, scan_values


def _is_ir_array(val) -> bool:
  return isinstance(val, (ArrayVal, ComplexArray, StructuredView))


def _is_ir_floating_array(val) -> bool:
  if isinstance(val, ComplexArray):
    return True
  return isinstance(val, ArrayVal) and val.elt.kind == "f"


def _tree_map_leaf_group_key(nodes: tuple) -> tuple | None:
  parts = []
  has_arr = False
  for n in nodes:
    if isinstance(n, ArrayVal):
      has_arr = True
      is_contig = True if n.buf is None else (n.contig and isinstance(n.offset, Const) and n.offset.value == 0)
      parts.append(("arr", n.elt, n.rank, is_contig))
    elif isinstance(n, Expr):
      parts.append(("sc", n.type.strong))
    elif n is None or isinstance(n, (bool, int, float, str)):
      parts.append(("st", type(n), n))
    else:
      return None
  return tuple(parts) if has_arr else None


def _elab_tree_map(el, fn, *trees, arrays_only: bool = False, floating_only: bool = False):
  if not trees:
    raise el.error(TypeInferenceError, "tree_map() expects at least one tree argument")

  # Pass 1: validate structure and count homogeneous (rank, dtype, layout) leaf groups so
  # repeated leaf updates (e.g. AdamW over parameter trees) reuse one SubFunction per group.
  group_counts: dict[tuple, int] = {}

  def _count(nodes):
    first = nodes[0]
    if _is_ir_array(first):
      if floating_only and not _is_ir_floating_array(first):
        return
      gk = _tree_map_leaf_group_key(nodes)
      if gk is not None:
        group_counts[gk] = group_counts.get(gk, 0) + 1
      return
    if isinstance(first, tuple) and not hasattr(first, "_fields"):
      if any(not isinstance(n, tuple) or len(n) != len(first) for n in nodes):
        raise el.error(TypeInferenceError, "tree_map() arguments must have matching tuple structure")
      for parts in zip(*nodes, strict=True):
        _count(parts)
      return
    if (rec := _record_type(first)) is not None:
      if any(_record_type(n) != rec for n in nodes):
        raise el.error(TypeInferenceError, f"tree_map() arguments must have matching {rec.cls.__name__} structure")
      cols = [rec.values(n) for n in nodes]
      for parts in zip(*cols, strict=True):
        _count(parts)
      return
    if arrays_only or floating_only:
      return
    gk = _tree_map_leaf_group_key(nodes)
    if gk is not None:
      group_counts[gk] = group_counts.get(gk, 0) + 1

  _count(trees)

  def _call_leaf(nodes):
    gk = _tree_map_leaf_group_key(nodes)
    gcount = group_counts.get(gk, 0) if gk is not None else 0
    prev_tm = getattr(el, "_modular_tree_map_group", 0)
    if gcount >= 2:
      el._modular_tree_map_group = max(prev_tm, gcount)
    try:
      return el.call(fn, list(nodes), {})
    finally:
      el._modular_tree_map_group = prev_tm

  def _walk(nodes):
    first = nodes[0]
    if _is_ir_array(first):
      if floating_only and not _is_ir_floating_array(first):
        return first
      return _call_leaf(nodes)
    if isinstance(first, tuple) and not hasattr(first, "_fields"):
      return tuple(_walk(parts) for parts in zip(*nodes, strict=True))
    if (rec := _record_type(first)) is not None:
      cols = [rec.values(n) for n in nodes]
      return rec.build(tuple(_walk(parts) for parts in zip(*cols, strict=True)))
    if arrays_only or floating_only:
      return first
    return _call_leaf(nodes)

  return _walk(trees)


FUNCTIONS[_py_tree_map] = lambda el, fn, *trees: _elab_tree_map(el, fn, *trees, arrays_only=False)
NAMES[_py_tree_map] = "tree_map"
FUNCTIONS[_py_tree_map_arrays] = lambda el, fn, *trees: _elab_tree_map(el, fn, *trees, arrays_only=True)
NAMES[_py_tree_map_arrays] = "tree_map_arrays"
FUNCTIONS[_py_tree_map_floating] = lambda el, fn, *trees: _elab_tree_map(el, fn, *trees, floating_only=True)
NAMES[_py_tree_map_floating] = "tree_map_floating"


class LibFunction:
  """A library function usable inside compiled code *and* callable from Python."""

  __parakeet_lib_fn__ = True

  def __init__(self, name: str, impl, doc: str | None = None):
    self.__name__ = name
    self.__qualname__ = name
    self.__doc__ = doc or impl.__doc__
    self.__module__ = "parakeet"
    self.impl = impl
    FUNCTIONS[self] = impl
    NAMES[self] = name

  def __repr__(self) -> str:
    return f"<parakeet function {self.__name__}>"

  def __call__(self, *args, **kwargs):
    from ..api import call_staged

    return call_staged(self, args, kwargs)


def libfunction(name: str | None = None):
  def deco(impl):
    return LibFunction(name or impl.__name__, impl)

  return deco


def _arrayish(el, v):
  """Arrays stay arrays; tuples/ranges become arrays; scalars pass through."""
  if isinstance(v, (tuple, RangeVal)):
    return el.as_array(v)
  return v


def _prepare(el, a: ArrayVal) -> ArrayVal:
  """Make ``a`` safe to slice once per iteration of a data-parallel loop."""
  if a.buf is None and a.cost > CHEAP_COST:
    a = el.as_concrete(a)
  el.consume(a)
  return a


def _axis_arg(el, axis, what: str = "axis"):
  if axis is None:
    return None
  if isinstance(axis, tuple):
    return tuple(el.static_int(a, what) for a in axis)
  return el.static_int(axis, what)


@libfunction("map")
def map(el, f, *args, axis=0):  # noqa: A001
  """Apply ``f`` to every element along ``axis`` of the argument arrays.

  With ``axis=None`` the function is applied to every scalar element (with
  broadcasting).  Non-array arguments are passed to every call unchanged."""
  from ..ragged import RaggedArray

  if not args:
    raise el.error(TypeInferenceError, "map() needs at least one array argument")
  vals = [_arrayish(el, a) for a in args]
  has_record_array = any(isinstance(a, RecordArrayView) for a in vals)
  arrays = [
    a
    for a in vals
    if (isinstance(a, ArrayVal) and a.rank > 0) or isinstance(a, (RaggedArray, RecordArrayView, StructuredView))
  ]
  if not arrays:
    return el.call(f, [el.as_scalar(v) if isinstance(v, ArrayVal) else v for v in vals])
  ax = _axis_arg(el, axis)
  if ax is None:
    if any(isinstance(a, RaggedArray) for a in arrays):
      raise el.error(UnsupportedError, "map(..., axis=None) is not supported for RaggedArray; use axis=0")
    shape = el.broadcast_shapes([a.shape for a in arrays], "arguments of map")
    adapted = []
    for v in vals:
      if isinstance(v, (RecordArrayView, StructuredView)):
        if v.rank == 0:
          adapted.append(("scalar_rec", v))
        else:
          adapted.append(("rec_arr", v))
      elif isinstance(v, ArrayVal):
        if v.rank == 0:
          adapted.append(("val", el.as_scalar(v)))
        else:
          v = _prepare(el, v)
          adapted.append(("arr", el.broadcast_to(v, shape, consumed=True)))
      else:
        adapted.append(("val", v))

    def at(idx):
      call_args = []
      for kind, a in adapted:
        if kind == "arr":
          call_args.append(el.tmp(el.elem(a, idx), "x"))
        elif kind == "rec_arr":
          if isinstance(a, RecordArrayView):
            call_args.append(el._record_array_index(a, idx))
          else:
            call_args.append(el._struct_index(a, idx))
        elif kind == "scalar_rec":
          call_args.append(a)
        else:
          call_args.append(a)
      return el.call(f, call_args)

    return build_map(el, shape, at, "map", wrap_record_array=has_record_array)
  if isinstance(ax, tuple):
    raise el.error(StaticValueError, "map() takes a single axis (or None)")
  n = None
  prepared = []
  for v in vals:
    if isinstance(v, RaggedArray):
      if ax != 0:
        raise el.error(UnsupportedError, "map() over a RaggedArray only supports axis=0")
      dim = el._ragged_leading_len(v)
      if n is None:
        n = dim
      elif not el.dim_equal(n, dim):
        el.check(cmp("eq", n, dim), "ValueError", "arguments of map have different lengths ({0} and {1})", n, dim)
      prepared.append((v, "ragged"))
    elif isinstance(v, RecordArrayView) and v.rank > 0:
      k = norm_axis(el, ax, v.rank)
      dim = v.shape[k]
      if n is None:
        n = dim
      elif not el.dim_equal(n, dim):
        el.check(cmp("eq", n, dim), "ValueError", "arguments of map have different lengths ({0} and {1})", n, dim)
      prepared.append((v, ("record_array", k)))
    elif isinstance(v, StructuredView) and v.rank > 0:
      k = norm_axis(el, ax, v.rank)
      dim = v.shape[k]
      if n is None:
        n = dim
      elif not el.dim_equal(n, dim):
        el.check(cmp("eq", n, dim), "ValueError", "arguments of map have different lengths ({0} and {1})", n, dim)
      prepared.append((v, ("structured", k)))
    elif isinstance(v, ArrayVal) and v.rank > 0:
      k = norm_axis(el, ax, v.rank)
      v = _prepare(el, v)
      dim = v.shape[k]
      if n is None:
        n = dim
      elif not el.dim_equal(n, dim):
        el.check(cmp("eq", n, dim), "ValueError", "arguments of map have different lengths ({0} and {1})", n, dim)
      prepared.append((v, k))
    elif isinstance(v, ArrayVal):
      prepared.append((el.as_scalar(v), None))
    else:
      prepared.append((v, None))

  def at(idx):
    call_args = []
    for v, k in prepared:
      if k is None:
        call_args.append(v)
      elif k == "ragged":
        call_args.append(el._ragged_getitem(v, idx[0]))
      elif isinstance(k, tuple) and k[0] == "record_array":
        call_args.append(el._record_array_axis_view(v, k[1], idx[0]))
      elif isinstance(k, tuple) and k[0] == "structured":
        s_idx = (
          idx[0] if (v.rank == 1 and k[1] == 0) else tuple(idx[0] if d == k[1] else slice(None) for d in range(v.rank))
        )
        call_args.append(el._struct_index(v, s_idx))
      else:
        call_args.append(el.axis_view(v, k, idx[0], consumed=True))
    return el.call(f, call_args)

  return build_map(el, (n,), at, "map", wrap_record_array=has_record_array)


each = map
"""Alias for :func:`map`: apply a function in parallel along an axis (or element-wise)."""
_MAP = map  # the adverbs below take a keyword argument called ``map``


@libfunction("allpairs")
def allpairs(el, f, x, y, axis=0):
  """``result[i, j] = f(x[i], y[j])`` for all pairs of elements along ``axis``."""
  return outer_map.impl(el, f, x, y, axis=axis)


@libfunction("outer_map")
def outer_map(el, f, *args, axis=0, axes=None):
  """Apply ``f`` to every combination of elements of the argument arrays."""
  if axes is not None:
    axis = axes
  ax = _axis_arg(el, axis)
  vals = [el.as_array(_arrayish(el, a)) for a in args]
  if not vals:
    raise el.error(TypeInferenceError, "outer_map() needs at least one array argument")
  if not isinstance(ax, tuple):
    ax = (ax,) * len(vals)
  if len(ax) != len(vals):
    raise el.error(StaticValueError, f"outer_map() got {len(vals)} arrays but {len(ax)} axes")
  prepared = []
  shape = []
  for v, a in zip(vals, ax):
    if v.rank == 0:
      raise el.error(TypeInferenceError, "outer_map() arguments must be at least 1-dimensional")
    if a is None:
      v = _prepare(el, el.flat_view(v))
      k = 0
    else:
      k = norm_axis(el, a, v.rank)
      v = _prepare(el, v)
    prepared.append((v, k))
    shape.append(v.shape[k])

  def at(idx):
    return el.call(f, [el.axis_view(v, k, i, consumed=True) for (v, k), i in zip(prepared, idx)])

  return build_map(el, tuple(shape), at, "allpairs")


def _as_combiner_ufunc(f):
  """Map polymorphic DSL combiners and NumPy ufuncs to their binary UFunc."""
  if f is _DSL_MIN:
    return prims.minimum
  if f is _DSL_MAX:
    return prims.maximum
  if isinstance(f, np.ufunc):
    return prims.BY_NUMPY.get(f, f)
  return f


def _is_scalar_elementwise_combiner(el, combine, x: ArrayVal, axis: int, init) -> bool:
  """Return True iff ``combine`` acts purely element-wise on scalars along ``axis``.

  Allows ``par.reduce(custom_fn, arr, axis=k)`` (e.g. custom ``lse``) to lower to
  a fusible ``IndexMap(IndexReduce(..., combine=...))`` while keeping non-scalar
  or cross-element array combiners (e.g. ``a @ b``, ``np.dot``, ``a + b[::-1]``)
  on the ``reduce_arrays`` fallback.
  """
  from ..errors import CompileError
  from ..ndtypes import BufType
  from ..syntax import ir
  from ..transforms.analysis import IndexFacts
  from ..transforms.lowering import row_major_index

  # 1. Verify combine(scalar, scalar) produces a pure scalar Expr
  acc_type = init.type if init is not None else x.elt
  el.loop_depth += 1
  try:
    with el.trial() as sblk:
      sr = combine(Var("acc", acc_type), Var("x", x.elt))
      if not isinstance(sr, Expr):
        return False
      for st in ir.walk_stmts(sblk):
        if not isinstance(st, (ir.Assign, ir.If, ir.Check, ir.Comment)):
          return False
  except CompileError:
    return False
  finally:
    el.loop_depth -= 1

  # 2. Verify combine on slice-shaped arrays either fails (scalar-only control flow)
  #    or is purely elementwise (same shape, no cross-element loads or reductions).
  slice_shape = x.shape[:axis] + x.shape[axis + 1 :]
  strides: list[Expr] = [ops.ONE] * len(slice_shape)
  for i in range(len(slice_shape) - 2, -1, -1):
    strides[i] = ops.imul(strides[i + 1], slice_shape[i + 1])
  buf_a = Var("probe_a", BufType(acc_type.strong))
  buf_b = Var("probe_b", BufType(x.elt.strong))
  probe_a = (
    Var("acc", acc_type)
    if init is not None
    else ArrayVal(acc_type.strong, slice_shape, buf=buf_a, offset=ZERO, strides=tuple(strides))
  )
  probe_b = ArrayVal(x.elt.strong, slice_shape, buf=buf_b, offset=ZERO, strides=tuple(strides))
  probe_bufs = {buf_a.uid, buf_b.uid}

  el.loop_depth += 1
  try:
    with el.trial() as ablk:
      ar = combine(probe_a, probe_b)
      if not isinstance(ar, ArrayVal) or ar.rank != len(slice_shape):
        return False
      if not all(el.dim_equal(d0, d1) for d0, d1 in zip(ar.shape, slice_shape, strict=True)):
        return False
      for st in ir.walk_stmts(ablk):
        if isinstance(
          st,
          (
            ir.IndexReduce,
            ir.IndexScan,
            ir.IndexFilter,
            ir.IndexScatter,
            ir.IndexExpand,
            ir.IndexWavefront,
            ir.ForRange,
            ir.While,
            ir.CallSub,
          ),
        ):
          return False
      # Verify every Load from probe_a / probe_b accesses the exact same coordinate idx
      pidx = tuple(Var("pi", I) for _ in slice_shape)
      for pv, dim in zip(pidx, slice_shape, strict=True):
        el.nonneg.add(pv.uid)
        el.upper[pv.uid] = dim
      expected_flat = row_major_index(pidx, slice_shape)
      facts = IndexFacts()
      for st in ablk:
        facts.record_stmt(st)
      if ar.buf is None:
        elem_blk: list = []
        with el.in_block(elem_blk, loop=True):
          ev = el.elem(ar, pidx)
        for st in elem_blk:
          facts.record_stmt(st)
        check_exprs = [ev, *(e for st in ir.walk_stmts(elem_blk) for e in ir.stmt_exprs(st))]
        for ex in check_exprs:
          for node in ir.walk_expr(ex):
            if isinstance(node, ir.Load) and isinstance(node.buf, Var) and node.buf.uid in probe_bufs:
              if not facts.same_expr(node.index, expected_flat):
                return False
      else:
        maps = [st for st in ablk if isinstance(st, ir.IndexMap)]
        if len(maps) != 1 or len(maps[0].index) != len(slice_shape):
          return False
        m0 = maps[0]
        m_expected = row_major_index(m0.index, slice_shape)
        for st in m0.body:
          facts.record_stmt(st)
        for st in ir.walk_stmts(m0.body):
          for ex in ir.stmt_exprs(st):
            for node in ir.walk_expr(ex):
              if isinstance(node, ir.Load) and isinstance(node.buf, Var) and node.buf.uid in probe_bufs:
                if not facts.same_expr(node.index, m_expected):
                  return False
      return True
  except CompileError:
    # Scalar probe succeeded and array probe rejected (e.g. scalar `if a < b`),
    # so this combiner is scalar-only -> safe to lower per-lane.
    return True
  finally:
    el.loop_depth -= 1


def _is_scalar_structured_combiner(el, combine, x: ArrayVal, axis: int, init) -> bool:
  """True when a structured scalar-seeded ``combine(state, elem)`` operates on scalar lane elements."""
  from ..errors import CompileError
  from ..ndtypes import BufType

  parsed = core._try_flatten_scalar_tree(el, init, "reduce")
  if parsed is None:
    return False
  init_tree, init_flat = parsed
  if not init_flat:
    return False
  acc_vars = [Var(f"acc{i}", v.type) for i, v in enumerate(init_flat)]
  probe_acc = core._rebuild_map_tree(init_tree, tuple(acc_vars))
  el.loop_depth += 1
  try:
    with el.trial():
      r = combine(probe_acc, Var("x", x.elt))
      r_parsed = core._try_flatten_scalar_tree(el, r, "reduce")
      if r_parsed is None or not core._same_tree_shape(r_parsed[0], init_tree):
        return False
  except CompileError:
    return False
  finally:
    el.loop_depth -= 1

  # If combining with a full slice also produces a scalar tree (e.g. reducing rows via sum(row)),
  # keep slice-level reduce_arrays semantics instead of lane-wise scalar reduction.
  slice_shape = x.shape[:axis] + x.shape[axis + 1 :]
  strides: list[Expr] = [ops.ONE] * len(slice_shape)
  for i in range(len(slice_shape) - 2, -1, -1):
    strides[i] = ops.imul(strides[i + 1], slice_shape[i + 1])
  probe_slice = ArrayVal(
    x.elt.strong,
    slice_shape,
    buf=Var("probe_b", BufType(x.elt.strong)),
    offset=ZERO,
    strides=tuple(strides),
  )
  el.loop_depth += 1
  try:
    with el.trial():
      ar = combine(probe_acc, probe_slice)
      ar_parsed = core._try_flatten_scalar_tree(el, ar, "reduce")
      if ar_parsed is not None and core._same_tree_shape(ar_parsed[0], init_tree):
        return False
  except CompileError:
    return True
  finally:
    el.loop_depth -= 1
  return True


def _reduce(el, f, x, init, axis, what: str):
  f = _as_combiner_ufunc(f)
  x = _arrayish(el, x)
  if not isinstance(x, ArrayVal):
    raise el.error(TypeInferenceError, f"{what}() expects an array, got {describe(x)}")
  if isinstance(init, ArrayVal) and init.rank == 0:
    init = el.as_scalar(init)

  def combine(a, b):
    return el.call(f, [a, b])

  known_uf = f if isinstance(f, prims.UFunc) else None
  ax = _axis_arg(el, axis)
  if isinstance(ax, tuple):
    if isinstance(init, ArrayVal):
      raise el.error(StaticValueError, f"{what}() with tuple axis requires a scalar init")
    axes = tuple(norm_axis(el, a, x.rank) for a in ax)
    if len(set(axes)) != len(axes):
      raise el.error(ValueError, f"duplicate value in '{what}' axis")
    if not axes:
      return x
    if len(axes) == x.rank:
      x = _prepare(el, x)
      return reduce_values(
        el,
        x.shape,
        lambda idx: el.tmp(el.elem(x, idx), "x"),
        combine,
        init,
        what,
        known_ufunc=known_uf,
        elem_type=x.elt if x.buf is not None else None,
      )
    keep = tuple(i for i in range(x.rank) if i not in axes)
    out_shape = tuple(x.shape[i] for i in keep)
    red_shape = tuple(x.shape[i] for i in axes)
    x = _prepare(el, x)

    def at_out(oidx):
      def at_red(ridx):
        full = [None] * x.rank
        for p, v in zip(keep, oidx, strict=True):
          full[p] = v
        for p, v in zip(axes, ridx, strict=True):
          full[p] = v
        return el.tmp(el.elem(x, tuple(full)), "x")

      return reduce_values(
        el,
        red_shape,
        at_red,
        combine,
        init,
        what,
        known_ufunc=known_uf,
        elem_type=x.elt if x.buf is not None else None,
      )

    return build_map(el, out_shape, at_out, what)
  if ax is None and not isinstance(init, ArrayVal):
    if x.rank == 0:
      v = el.as_scalar(x)
      return v if init is None else combine(init, v)
    x = _prepare(el, x)
    return reduce_values(
      el,
      x.shape,
      lambda idx: el.tmp(el.elem(x, idx), "x"),
      combine,
      init,
      what,
      known_ufunc=known_uf,
      elem_type=x.elt if x.buf is not None else None,
    )
  k = norm_axis(el, 0 if ax is None else ax, x.rank)
  if x.rank == 1 and not isinstance(init, ArrayVal):
    x = _prepare(el, x)
    return reduce_values(
      el,
      x.shape,
      lambda idx: el.tmp(el.elem(x, idx), "x"),
      combine,
      init,
      what,
      known_ufunc=known_uf,
      elem_type=x.elt if x.buf is not None else None,
    )
  if (
    (init is None or isinstance(init, Expr))
    and (isinstance(f, prims.UFunc) or _is_scalar_elementwise_combiner(el, combine, x, k, init))
  ) or (
    init is not None and core._is_structured_container(init) and _is_scalar_structured_combiner(el, combine, x, k, init)
  ):
    # element-wise combiner: reduce each 1-d lane independently (and in parallel)
    return along_axis(
      el,
      x,
      k,
      lambda lane: reduce_values(
        el,
        lane.shape,
        lambda idx: el.tmp(el.elem(lane, idx), "x"),
        combine,
        init,
        what,
        known_ufunc=known_uf,
        elem_type=lane.elt if lane.buf is not None else None,
      ),
      what,
      stream=True,
    )
  x = _prepare(el, x)
  return reduce_arrays(el, x.shape[k], lambda i: el.axis_view(x, k, i, consumed=True), combine, init, what)


def _zipped(el, xs: tuple, init, fn, axis, what: str):
  """The sequence an adverb folds over: one array, or ``fn`` mapped over
  several (never built: the map fuses into the fold).  A trailing scalar
  after a single array is the old positional ``init``.

  Returns ``(seq, init, fold_axis)``: when ``fn`` is mapped along an axis,
  :func:`map` stacks its per-slice results onto leading axis ``0``, so the
  subsequent fold must consume axis ``0`` rather than the original ``axis``."""
  xs = list(xs)
  if init is None and len(xs) == 2 and fn is None and isinstance(xs[1], Expr):
    init = xs.pop()
  if not xs:
    raise el.error(TypeInferenceError, f"{what}() needs at least one array argument")
  if fn is None:
    if len(xs) > 1:
      raise el.error(
        TypeInferenceError,
        f"{what}() over {len(xs)} arrays needs map=: a function that turns one element of each into the value to fold",
      )
    return xs[0], init, axis
  map_axis = 0 if axis is None and what != "reduce" else axis
  mapped = _MAP.impl(el, fn, *xs, axis=map_axis)
  fold_axis = None if map_axis is None else 0
  return mapped, init, fold_axis


MAX_FOLD_CARRIES = 64


def _select_tree(vals: list[Expr], idx: Expr, lo: int, hi: int) -> Expr:
  if hi - lo == 1:
    return vals[lo]
  mid = (lo + hi) // 2
  return ops.select(
    cmp("lt", idx, Const(mid, I)),
    _select_tree(vals, idx, lo, mid),
    _select_tree(vals, idx, mid, hi),
  )


def _packed_const_array(el, elt, cshape: tuple[int, ...], scalars: list[Expr]) -> ArrayVal:
  """Build a zero-Alloc delayed fixed-size ArrayVal backed by ``scalars``.

  Constant-index reads fold straight to the underlying register scalar; dynamic
  reads lower to a pure balanced ``select`` tree (no heap allocation).
  """
  shape = tuple(Const(d, I) for d in cshape)
  strides: list[int] = [1] * len(cshape)
  for k in range(len(cshape) - 2, -1, -1):
    strides[k] = strides[k + 1] * cshape[k + 1]

  def fn(idx):
    if all(isinstance(i, Const) for i in idx):
      flat = sum(int(i.value) * s for i, s in zip(idx, strides))
      if 0 <= flat < len(scalars):
        return scalars[flat]
    flat_e: Expr = ZERO
    for i, s in zip(idx, strides):
      term = i if s == 1 else ops.imul(i, Const(s, I))
      flat_e = term if flat_e is ZERO else ops.iadd(flat_e, term)
    return _select_tree(scalars, flat_e, 0, len(scalars))

  return el.delayed(elt, shape, fn, cost=0)


def _flatten_fold_state(el, v, what: str = "fold", expected_tree=None):
  """Flatten a tuple/NamedTuple of scalars and small fixed-size arrays into
  ``(schema_tree, flat_scalars)``.  When ``expected_tree`` is supplied (e.g.
  from ``init``), dynamic slices whose runtime shape equals the expected
  compile-time shape are runtime-checked and unpacked cleanly."""
  from ..syntax.records import record_type

  def walk(node, exp, out: list[Expr]):
    if isinstance(node, Expr):
      out.append(node)
      return ("scalar", node.type.strong)
    if isinstance(node, ArrayVal):
      if node.rank == 0:
        s = el.as_scalar(node)
        out.append(s)
        return ("scalar", s.type.strong)
      if all(isinstance(d, Const) for d in node.shape):
        cshape = tuple(int(d.value) for d in node.shape)
      elif exp is not None and exp[0] == "array" and len(exp[2]) == node.rank:
        cshape = exp[2]
        for d, cd in zip(node.shape, cshape):
          el.check(
            cmp("eq", d, Const(cd, I)),
            "ValueError",
            f"{what} array state dimension mismatch (expected {cd}, got {{0}})",
            d,
          )
      else:
        raise el.error(TypeInferenceError, f"{what} array state fields must have compile-time constant shapes")
      size = 1
      for d in cshape:
        size *= d
      if size <= 0 or len(out) + size > MAX_FOLD_CARRIES:
        raise el.error(
          TypeInferenceError,
          f"{what} state has too many scalar fields (max {MAX_FOLD_CARRIES})",
        )
      coords: list[tuple[int, ...]] = [()]
      for d in cshape:
        coords = [(*c, i) for c in coords for i in range(d)]
      for c in coords:
        out.append(el.tmp(el.elem(node, tuple(Const(i, I) for i in c)), "fv"))
      return ("array", node.elt.strong, cshape)
    if isinstance(node, tuple):
      rec = record_type(node)
      exp_children = (
        exp[3] if (exp is not None and exp[0] == "tuple" and len(exp[3]) == len(node)) else (None,) * len(node)
      )
      children = tuple(walk(item, ec, out) for item, ec in zip(node, exp_children))
      return ("tuple", rec, type(node), children)
    if (rec := record_type(node)) is not None:
      if (
        rec.cls is dict
        and exp is not None
        and exp[0] == "tuple"
        and exp[1] is not None
        and exp[1].cls is dict
        and set(rec.names) == set(exp[1].names)
      ):
        rec = exp[1]
        vals = tuple(node[name] for name in rec.names)
      else:
        vals = rec.values(node)
      exp_children = (
        exp[3]
        if (exp is not None and exp[0] == "tuple" and exp[1] == rec and len(exp[3]) == len(vals))
        else (None,) * len(vals)
      )
      children = tuple(walk(item, ec, out) for item, ec in zip(vals, exp_children))
      return ("tuple", rec, rec.cls, children)
    raise el.error(TypeInferenceError, f"{what} needs a nonempty tuple or record of scalar or fixed-size array fields")

  if not ((isinstance(v, tuple) and v) or record_type(v) is not None):
    raise el.error(TypeInferenceError, f"{what} needs a nonempty tuple or record of scalar fields")
  flat: list[Expr] = []
  tree = walk(v, expected_tree, flat)
  if not flat:
    raise el.error(TypeInferenceError, f"{what} needs a nonempty tuple of scalar fields")
  if len(flat) > MAX_FOLD_CARRIES:
    raise el.error(TypeInferenceError, f"{what} state exceeds maximum of {MAX_FOLD_CARRIES} scalar fields")
  return tree, flat


def _unflatten_fold_state(el, tree, flat: list[Expr]):
  cursor = [0]

  def build(node):
    kind = node[0]
    if kind == "scalar":
      v = flat[cursor[0]]
      cursor[0] += 1
      return v
    if kind == "array":
      _, elt, cshape = node
      size = 1
      for d in cshape:
        size *= d
      chunk = flat[cursor[0] : cursor[0] + size]
      cursor[0] += size
      return _packed_const_array(el, elt, cshape, chunk)
    _, rec, _cls, children = node
    items = [build(ch) for ch in children]
    return rec.build(items) if rec else tuple(items)

  return build(tree)


def _same_fold_schema(a, b) -> bool:
  if a[0] != b[0]:
    return False
  kind = a[0]
  if kind == "scalar":
    return a[1] is b[1]
  if kind == "array":
    return a[1] is b[1] and a[2] == b[2]
  return (
    a[1] == b[1]
    and a[2] is b[2]
    and len(a[3]) == len(b[3])
    and all(_same_fold_schema(x, y) for x, y in zip(a[3], b[3]))
  )


def _flatten_emit_output(el, v):
  """Flatten an ``emit`` return value (scalar, fixed-size array, or tuple/NamedTuple thereof)
  into ``(out_tree, leaves)`` where each leaf is ``(elt, cshape, scalars_list)``."""
  from ..syntax.records import record_type

  leaves: list[tuple] = []

  def walk(node):
    if isinstance(node, Expr):
      idx = len(leaves)
      leaves.append((node.type.strong, (), [node]))
      return ("leaf", idx)
    if isinstance(node, ArrayVal):
      if node.rank == 0:
        s = el.as_scalar(node)
        idx = len(leaves)
        leaves.append((s.type.strong, (), [s]))
        return ("leaf", idx)
      if not all(isinstance(d, Const) for d in node.shape):
        raise el.error(TypeInferenceError, "fold projection arrays must have compile-time constant shapes")
      cshape = tuple(int(d.value) for d in node.shape)
      coords: list[tuple[int, ...]] = [()]
      for d in cshape:
        coords = [(*c, i) for c in coords for i in range(d)]
      vals = [el.elem(node, tuple(Const(i, I) for i in c)) for c in coords]
      idx = len(leaves)
      leaves.append((node.elt.strong, cshape, vals))
      return ("leaf", idx)
    if isinstance(node, tuple) and node:
      rec = record_type(node)
      return ("tuple", rec, tuple(walk(item) for item in node))
    if (rec := record_type(node)) is not None:
      return ("tuple", rec, tuple(walk(item) for item in rec.values(node)))
    raise el.error(
      TypeInferenceError, f"fold projection must return scalars or fixed-size arrays, got {describe(node)}"
    )

  tree = walk(v)
  return tree, leaves


def _rebuild_emit_output(tree, arrays: list[ArrayVal]):
  if tree[0] == "leaf":
    return arrays[tree[1]]
  _, rec, children = tree
  items = [_rebuild_emit_output(ch, arrays) for ch in children]
  return rec.build(items) if rec else tuple(items)


def _inspect_fold_state(el, v, what: str = "fold", expected_tree=None):
  """Inspect a tuple/record fold state without unpacking fixed-size array elements.

  Returns ``(schema_tree, leaves, total_scalar_fields)`` where each leaf is an
  ``Expr`` (for scalar / 0-d array fields) or an ``ArrayVal`` (for N-d fixed-size
  array fields).
  """
  from ..syntax.records import record_type

  leaves: list = []
  total = 0

  def walk(node, exp):
    nonlocal total
    if isinstance(node, Expr):
      leaves.append(node)
      total += 1
      return ("scalar", node.type.strong)
    if isinstance(node, ArrayVal):
      if node.rank == 0:
        s = el.as_scalar(node)
        leaves.append(s)
        total += 1
        return ("scalar", s.type.strong)
      if all(isinstance(d, Const) for d in node.shape):
        cshape = tuple(int(d.value) for d in node.shape)
      elif exp is not None and exp[0] == "array" and len(exp[2]) == node.rank:
        cshape = exp[2]
        for d, cd in zip(node.shape, cshape):
          el.check(
            cmp("eq", d, Const(cd, I)),
            "ValueError",
            f"{what} array state dimension mismatch (expected {cd}, got {{0}})",
            d,
          )
      else:
        raise el.error(TypeInferenceError, f"{what} array state fields must have compile-time constant shapes")
      size = 1
      for d in cshape:
        size *= d
      if size <= 0:
        raise el.error(TypeInferenceError, f"{what} array state fields must be non-empty")
      leaves.append(node)
      total += size
      return ("array", node.elt.strong, cshape)
    if isinstance(node, tuple):
      rec = record_type(node)
      exp_children = (
        exp[3] if (exp is not None and exp[0] == "tuple" and len(exp[3]) == len(node)) else (None,) * len(node)
      )
      children = tuple(walk(item, ec) for item, ec in zip(node, exp_children))
      return ("tuple", rec, type(node), children)
    if (rec := record_type(node)) is not None:
      if (
        rec.cls is dict
        and exp is not None
        and exp[0] == "tuple"
        and exp[1] is not None
        and exp[1].cls is dict
        and set(rec.names) == set(exp[1].names)
      ):
        rec = exp[1]
        vals = tuple(node[name] for name in rec.names)
      else:
        vals = rec.values(node)
      exp_children = (
        exp[3]
        if (exp is not None and exp[0] == "tuple" and exp[1] == rec and len(exp[3]) == len(vals))
        else (None,) * len(vals)
      )
      children = tuple(walk(item, ec) for item, ec in zip(vals, exp_children))
      return ("tuple", rec, rec.cls, children)
    raise el.error(TypeInferenceError, f"{what} needs a nonempty tuple or record of scalar or fixed-size array fields")

  if not ((isinstance(v, tuple) and v) or record_type(v) is not None):
    raise el.error(TypeInferenceError, f"{what} needs a nonempty tuple or record of scalar fields")
  tree = walk(v, expected_tree)
  if total == 0:
    raise el.error(TypeInferenceError, f"{what} needs a nonempty tuple of scalar fields")
  return tree, leaves, total


def _rebuild_fold_leaves(tree, leaves: list):
  """Reconstruct a fold state tuple/record from leaf values (scalars and array buffers)."""
  cursor = 0

  def build(node):
    nonlocal cursor
    kind = node[0]
    if kind in ("scalar", "array"):
      v = leaves[cursor]
      cursor += 1
      return v
    _, rec, _cls, children = node
    items = [build(ch) for ch in children]
    return rec.build(items) if rec else tuple(items)

  return build(tree)


def _flatten_emit_leaves(el, v):
  """Flatten an ``emit`` return value into ``(out_tree, leaves)`` without unrolling arrays.

  Each leaf is ``(elt, cshape, value)`` where ``value`` is a scalar ``Expr`` when
  ``cshape == ()`` or an ``ArrayVal`` otherwise.
  """
  from ..syntax.records import record_type

  leaves: list[tuple] = []

  def walk(node):
    if isinstance(node, Expr):
      idx = len(leaves)
      leaves.append((node.type.strong, (), node))
      return ("leaf", idx)
    if isinstance(node, ArrayVal):
      if node.rank == 0:
        s = el.as_scalar(node)
        idx = len(leaves)
        leaves.append((s.type.strong, (), s))
        return ("leaf", idx)
      if not all(isinstance(d, Const) for d in node.shape):
        raise el.error(TypeInferenceError, "fold projection arrays must have compile-time constant shapes")
      cshape = tuple(int(d.value) for d in node.shape)
      idx = len(leaves)
      leaves.append((node.elt.strong, cshape, node))
      return ("leaf", idx)
    if isinstance(node, tuple) and node:
      rec = record_type(node)
      return ("tuple", rec, tuple(walk(item) for item in node))
    if (rec := record_type(node)) is not None:
      return ("tuple", rec, tuple(walk(item) for item in rec.values(node)))
    raise el.error(
      TypeInferenceError, f"fold projection must return scalars or fixed-size arrays, got {describe(node)}"
    )

  tree = walk(v)
  return tree, leaves


def _fold_impl(el, lift_cb, merge_cb, x, init=None, *, axis=None, indexed=False, emit_cb=None, _proven_op=None):
  """Internal implementation of :func:`fold` accepting host IR-builder callbacks."""
  from ..syntax import ir
  from ..transforms.algebraic_properties import analyze_combiner_ir, infer_fold_sign_fields

  x = el.as_array(_arrayish(el, x))
  if x.rank == 0:
    raise el.error(TypeInferenceError, "fold needs an array with at least one dimension")
  indexed = indexed if isinstance(indexed, bool) else el.static_bool(indexed, "indexed")
  k = None if axis is None else norm_axis(el, axis, x.rank)
  if k is not None and x.rank > 1 and emit_cb is None:
    raise el.error(TypeInferenceError, "fold along an axis needs emit= to project each state to an output")

  init_tree = None
  init_flat: list[Expr] | None = None
  if init is not None:
    init_tree, _init_leaves, init_fields = _inspect_fold_state(el, init, "fold")
    wide_state = init_fields > MAX_FOLD_CARRIES
    if not wide_state:
      init_tree, init_flat = _flatten_fold_state(el, init, "fold")
  else:
    el.loop_depth += 1
    try:
      with el.trial():
        if k is None or x.rank == 1:
          probe_el = el.axis_view(x, 0, ZERO, consumed=True)
        else:
          lead_probe = tuple(ir.Var("p", I) for _ in (x.shape[:k] + x.shape[k + 1 :]))
          lane_probe = el.remap(
            x,
            (x.shape[k],),
            [(None, i, ZERO) for i in lead_probe[:k]]
            + [(0, ZERO, ops.ONE)]
            + [(None, i, ZERO) for i in lead_probe[k:]],
            consumed=True,
          )
          probe_el = el.axis_view(lane_probe, 0, ZERO, consumed=True)
        probe_raw = lift_cb(probe_el, ZERO) if indexed else lift_cb(probe_el)
        _, _, probe_fields = _inspect_fold_state(el, probe_raw, "fold")
        wide_state = probe_fields > MAX_FOLD_CARRIES
    finally:
      el.loop_depth -= 1

  def build_wide_lane_state(arr):
    """Addressable buffer-backed lane fold for states exceeding ``MAX_FOLD_CARRIES``."""

    def _check_pure_region(start_idx: int) -> None:
      emitted = el.block[start_idx:]
      local_allocs = {s.var.uid for s in ir.walk_stmts(emitted) if isinstance(s, ir.Alloc)}
      for s in ir.walk_stmts(emitted):
        if isinstance(s, ir.IndexScatter) or (isinstance(s, ir.Store) and s.buf.uid not in local_allocs):
          raise el.error(UnsupportedError, "fold lift and merge must be pure computations")
        if any(isinstance(e, ir.RtCall) and not e.pure for expr in ir.stmt_exprs(s) for e in ir.walk_expr(expr)):
          raise el.error(UnsupportedError, "fold lift and merge must be pure computations")

    n = arr.shape[0]
    if init is None:
      el.check(cmp("gt", n, ZERO), "ValueError", "cannot fold an empty lane without an initial state")
    mark0 = len(el.block)
    first_el = el.axis_view(arr, 0, ZERO, consumed=True)
    first_raw = lift_cb(first_el, ZERO) if indexed else lift_cb(first_el)
    _check_pure_region(mark0)
    val_tree, first_leaves, _ = _inspect_fold_state(el, first_raw, "fold", expected_tree=init_tree)
    schema_tree = init_tree if init_tree is not None else val_tree
    if not _same_fold_schema(val_tree, schema_tree):
      raise el.error(TypeInferenceError, "fold lift and merge must preserve the state structure and dtypes")

    leaf_specs: list[tuple] = []

    def _collect_specs(node):
      kind = node[0]
      if kind == "scalar":
        leaf_specs.append(("scalar", node[1]))
      elif kind == "array":
        leaf_specs.append(("array", node[1], node[2]))
      else:
        for ch in node[3]:
          _collect_specs(ch)

    _collect_specs(schema_tree)

    acc_slots: list = []
    tmp_slots: list = []
    for spec, fl in zip(leaf_specs, first_leaves, strict=True):
      if spec[0] == "scalar":
        elt = spec[1]
        v = ir.Var("facc", elt)
        el.mutables.add(v.uid)
        el.emit(ir.Assign(v, cast(fl, elt)))
        acc_slots.append(v)
        tmp_slots.append(None)
      else:
        _, elt, cshape = spec
        dshape = tuple(Const(d, I) for d in cshape)
        acc_arr = el.alloc_array(elt, dshape, label="facc")
        tmp_arr = el.alloc_array(elt, dshape, label="ftmp")
        el.store_array(acc_arr, fl)
        acc_slots.append(acc_arr)
        tmp_slots.append(tmp_arr)

    def step_body(i):
      mark_lift = len(el.block)
      elem = el.axis_view(arr, 0, i, consumed=True)
      rhs_raw = lift_cb(elem, i) if indexed else lift_cb(elem)
      _check_pure_region(mark_lift)
      rhs_tree, _rhs_leaves, _ = _inspect_fold_state(el, rhs_raw, "fold", expected_tree=schema_tree)
      if not _same_fold_schema(rhs_tree, schema_tree):
        raise el.error(TypeInferenceError, "fold lift and merge must preserve the state structure and dtypes")
      mark_merge = len(el.block)
      lhs_obj = _rebuild_fold_leaves(schema_tree, acc_slots)
      merged_raw = merge_cb(lhs_obj, rhs_raw)
      _check_pure_region(mark_merge)
      merged_tree, merged_leaves, _ = _inspect_fold_state(el, merged_raw, "fold", expected_tree=schema_tree)
      if not _same_fold_schema(merged_tree, schema_tree):
        raise el.error(TypeInferenceError, "fold lift and merge must preserve the state structure and dtypes")

      next_scalars: list[tuple[ir.Var, Expr]] = []
      next_arrays: list[tuple[ArrayVal, ArrayVal]] = []
      for spec, acc_s, tmp_s, ml in zip(leaf_specs, acc_slots, tmp_slots, merged_leaves, strict=True):
        if spec[0] == "scalar":
          next_scalars.append((acc_s, el.tmp(cast(ml, spec[1]), "ftmp")))
        else:
          el.store_array(tmp_s, ml)
          next_arrays.append((acc_s, tmp_s))
      for acc_v, nv in next_scalars:
        el.emit(ir.Assign(acc_v, nv))
      for acc_arr, tmp_arr in next_arrays:
        el.store_array(acc_arr, tmp_arr)

    el.for_range(ops.ONE, n, step_body, name="fi")
    results = _rebuild_fold_leaves(schema_tree, acc_slots)
    if init is None:
      return results
    seeded_raw = merge_cb(init, results)
    seeded_tree, seeded_leaves, _ = _inspect_fold_state(el, seeded_raw, "fold", expected_tree=schema_tree)
    if not _same_fold_schema(seeded_tree, schema_tree):
      raise el.error(TypeInferenceError, "fold lift and merge must preserve the state structure and dtypes")
    return _rebuild_fold_leaves(schema_tree, seeded_leaves)

  def build_lane_state(arr):
    if wide_state:
      return build_wide_lane_state(arr)
    n = arr.shape[0]
    idx = ir.Var("i", I)
    el.nonneg.add(idx.uid)
    el.upper[idx.uid] = n
    home = el.scope
    scope = el.new_scope("loop")
    parallel = el.can_parallel((n,))
    body, combine = [], []
    with el.in_block(body, scope, loop=True, par=parallel):
      element = el.axis_view(arr, 0, idx, consumed=True)
      val_raw = lift_cb(element, idx) if indexed else lift_cb(element)
      val_tree, values = _flatten_fold_state(el, val_raw, "fold", expected_tree=init_tree)

    schema_tree = init_tree if init_tree is not None else val_tree
    schema_flat = init_flat if init_flat is not None else values
    if not _same_fold_schema(val_tree, schema_tree):
      raise el.error(TypeInferenceError, "fold lift and merge must preserve the state structure and dtypes")

    left_flat = [ir.Var("left", v.type.strong) for v in schema_flat]
    right_flat = [ir.Var("right", v.type.strong) for v in schema_flat]
    with el.in_block(combine, loop=True):
      left_obj = _unflatten_fold_state(el, schema_tree, left_flat)
      right_obj = _unflatten_fold_state(el, schema_tree, right_flat)
      merged_raw = merge_cb(left_obj, right_obj)
      merged_tree, merged = _flatten_fold_state(el, merged_raw, "fold", expected_tree=schema_tree)
    if not _same_fold_schema(merged_tree, schema_tree):
      raise el.error(TypeInferenceError, "fold lift and merge must preserve the state structure and dtypes")
    body_local_allocs = {s.var.uid for s in ir.walk_stmts(body) if isinstance(s, ir.Alloc)}
    if (
      any(isinstance(s, (ir.Alloc, ir.Store, ir.IndexScatter)) for s in ir.walk_stmts(combine))
      or any(
        isinstance(s, ir.IndexScatter) or (isinstance(s, ir.Store) and s.buf.uid not in body_local_allocs)
        for s in ir.walk_stmts(body)
      )
      or any(
        isinstance(e, ir.RtCall) and not e.pure
        for s in ir.walk_stmts([*body, *combine])
        for expr in ir.stmt_exprs(s)
        for e in ir.walk_expr(expr)
      )
    ):
      raise el.error(UnsupportedError, "fold lift and merge must be pure scalar computations")

    res_flat = [ir.Var("field", v.type.strong) for v in schema_flat]
    carries = [ir.Carry(*parts) for parts in list(zip(res_flat, values, left_flat, right_flat, merged))[1:]]
    empty = ir.ErrorInfo("ValueError", "cannot fold an empty lane without an initial state", el.loc())
    if _proven_op is not None:
      is_assoc = True
      fold_op: str | None = _proven_op
    else:
      try:
        pos_f, nn_f = infer_fold_sign_fields(values, body, outer_stmts=el.block)
        laws = analyze_combiner_ir(combine, left_flat, right_flat, merged, positive_fields=pos_f, nonneg_fields=nn_f)
        is_assoc = bool(laws) and all(law.associative for law in laws)
      except Exception:  # noqa: BLE001
        is_assoc = False
      fold_op = "structured" if is_assoc else None
    can_par = bool(is_assoc and parallel)
    reduction = ir.Fold(
      res_flat[0],
      values[0],
      left_flat[0],
      right_flat[0],
      combine,
      merged[0],
      op=fold_op,
      empty=empty,
      carries=carries,
    )
    el.emit(ir.IndexReduce((n,), (idx,), body, [reduction], scope, home, can_par, el.loc()))
    results = _unflatten_fold_state(el, schema_tree, res_flat)
    if init is None:
      return results
    seeded_raw = merge_cb(_unflatten_fold_state(el, schema_tree, init_flat), results)
    seeded_tree, seeded_flat = _flatten_fold_state(el, seeded_raw, "fold", expected_tree=schema_tree)
    if not _same_fold_schema(seeded_tree, schema_tree):
      raise el.error(TypeInferenceError, "fold lift and merge must preserve the state structure and dtypes")
    return _unflatten_fold_state(el, schema_tree, seeded_flat)

  def project_raw(summary):
    if emit_cb is None:
      return summary
    return emit_cb(summary)

  if k is None or x.rank == 1:
    # Single-lane fold
    def single_lane():
      st = build_lane_state(_prepare(el, x))
      return project_raw(st) if emit_cb is not None else st

    if init is None:
      return single_lane()
    nonempty, empty = [], []
    with el.in_block(nonempty):
      a = single_lane()
    with el.in_block(empty):
      b = project_raw(init) if emit_cb is not None else init
    result = el.merge_values("fold", a, nonempty, b, empty)
    el.emit(ir.If(cmp("gt", x.shape[0], ZERO), nonempty, empty))
    return result

  # Multi-lane fold along axis k: stream delayed `x` directly (like along_axis(stream=True))
  # so pairwise score producers land inside the lane IndexReduce with zero O(N*M) allocation!
  lead = x.shape[:k] + x.shape[k + 1 :]
  with el.trial():
    probe_idx = tuple(ir.Var("p", I) for _ in lead)
    lane_view = el.remap(
      x,
      (x.shape[k],),
      [(None, i, ZERO) for i in probe_idx[:k]] + [(0, ZERO, ops.ONE)] + [(None, i, ZERO) for i in probe_idx[k:]],
      consumed=True,
    )
    probe_st = build_lane_state(lane_view)
    probe_out = project_raw(probe_st)
    is_scalar_emit = isinstance(probe_out, Expr) or (isinstance(probe_out, ArrayVal) and probe_out.rank == 0)
    if not is_scalar_emit:
      out_tree, probe_leaves = (
        _flatten_emit_leaves(el, probe_out) if wide_state else _flatten_emit_output(el, probe_out)
      )

  if is_scalar_emit:

    def scalar_lane(arr):
      return el.as_scalar(project_raw(build_lane_state(arr)), "fold projection")

    if init is None:
      el.check(cmp("gt", x.shape[k], ZERO), "ValueError", "cannot fold an empty lane without an initial state")
      return along_axis(el, x, k, scalar_lane, "fold", stream=True)
    nonempty, empty = [], []
    with el.in_block(nonempty):
      a = along_axis(el, x, k, scalar_lane, "fold", stream=True)
    with el.in_block(empty):
      b = build_map(el, lead, lambda _: el.as_scalar(project_raw(init), "fold projection"), "fold")
    result = el.merge_values("fold", a, nonempty, b, empty)
    el.emit(ir.If(cmp("gt", x.shape[k], ZERO), nonempty, empty))
    return result

  # Multi-output or fixed-size-array emit: allocate all output arrays once and fill in ONE IndexMap
  # so pairwise_fold.py can tile all outputs simultaneously on CPU & GPU!
  out_arrays: list[ArrayVal] = []
  for elt, cshape, _ in probe_leaves:
    full_shape = lead + tuple(Const(d, I) for d in cshape)
    out_arrays.append(el.alloc_array(elt, full_shape, label="fold"))

  def emit_stores(idx, proj_val):
    if wide_state:
      _, leaves = _flatten_emit_leaves(el, proj_val)
      for arr, (elt, cshape, val) in zip(out_arrays, leaves):
        if not cshape:
          st = ir.Store(arr.buf, el.index_expr(arr, idx), cast(val, elt))
          el.ssa_emitter.record_store(st, arr, tuple(idx))
          el.emit(st)
        else:
          el.store_array(core.sub_view(el, arr, idx), val)
      return
    _, leaves = _flatten_emit_output(el, proj_val)
    lead_flat: Expr = ZERO
    for coord, dim in zip(idx, lead):
      lead_flat = coord if lead_flat is ZERO else ops.iadd(ops.imul(lead_flat, dim), coord)
    for arr, (elt, _cshape, scalars) in zip(out_arrays, leaves):
      n_elem = len(scalars)
      base = lead_flat if n_elem == 1 else el.tmp(ops.imul(lead_flat, Const(n_elem, I)), "fbase")
      for off, sv in enumerate(scalars):
        pos = base if off == 0 else ops.iadd(base, Const(off, I))
        st = ir.Store(arr.buf, pos, cast(sv, elt))
        if n_elem == 1:
          el.ssa_emitter.record_store(st, arr, tuple(idx))
        el.emit(st)

  def run_nonempty():
    el.consume(x)

    def body(idx):
      lane_view = el.remap(
        x,
        (x.shape[k],),
        [(None, i, ZERO) for i in idx[:k]] + [(0, ZERO, ops.ONE)] + [(None, i, ZERO) for i in idx[k:]],
        consumed=True,
      )
      emit_stores(idx, project_raw(build_lane_state(lane_view)))

    el.index_map(lead, body, ordered=False)

  if init is None:
    el.check(cmp("gt", x.shape[k], ZERO), "ValueError", "cannot fold an empty lane without an initial state")
    run_nonempty()
  else:
    nonempty, empty = [], []
    with el.in_block(nonempty):
      run_nonempty()
    with el.in_block(empty):
      el.index_map(lead, lambda idx: emit_stores(idx, project_raw(init)), ordered=False)
    el.emit(ir.If(cmp("gt", x.shape[k], ZERO), nonempty, empty))

  for arr in out_arrays:
    el.record_store(arr)
  return _rebuild_emit_output(out_tree, out_arrays)


@libfunction("fold")
def fold(el, lift, merge, x, init=None, *, axis=None, indexed=False, emit=None):
  """Lift elements to scalar/fixed-vector tuple states and merge adjacent states in input order.

  With no axis, lift each leading slice and return one state. With an axis,
  fold the lanes along that axis and project each state with `emit` (which may
  return a scalar, a fixed-size array, or a tuple/NamedTuple of them).
  An indexed lift receives (value, index) with the index local to its lane.
  A supplied seed is applied once on the left; an unseeded empty fold raises.
  """
  indexed_b = indexed if isinstance(indexed, bool) else el.static_bool(indexed, "indexed")

  def merge_cb(a, b):
    return el.call(merge, [a, b])

  lift_cb = (lambda elem, idx: el.call(lift, [elem, idx])) if indexed_b else (lambda elem: el.call(lift, [elem]))
  emit_cb = None if emit is None else (lambda s: el.call(emit, [s]))
  return _fold_impl(el, lift_cb, merge_cb, x, init=init, axis=axis, indexed=indexed_b, emit_cb=emit_cb)


@libfunction("reduce")
def reduce(el, f, *xs, init=None, axis=None, map=None):  # noqa: A001, A002
  """Fold ``f`` over the elements of an array or structured tuple/record of arrays.

  With ``map=g`` and several arrays, the fold is over ``g(x1[i], ..., xn[i])``:
  ``reduce(add, x, y, map=multiply)`` is a dot product, and no array of
  products is ever built. Passing a tuple or record of equal-shape arrays
  ``reduce(comb, (a, b))`` folds multi-field states directly and lowers
  associative combiners proven by IR analysis to parallel reductions."""
  x, init, fold_axis = _zipped(el, xs, init, map, axis, "reduce")
  if not isinstance(x, ArrayVal):
    structured = _reduce_structured(el, f, x, init, fold_axis, "reduce")
    if structured is not None:
      return structured
  return _reduce(el, f, x, init, fold_axis, "reduce")


@core.register(functools.reduce)
def _functools_reduce(el, f, x, initial=None):  # noqa: D401
  if not isinstance(x, ArrayVal):
    structured = _reduce_structured(el, f, x, initial, 0, "reduce")
    if structured is not None:
      return structured
  x = _arrayish(el, x)
  if isinstance(x, ArrayVal):
    return _reduce(el, f, x, initial, 0, "reduce")
  raise el.error(TypeInferenceError, f"reduce() expects an array or tuple, got {describe(x)}")


def _flatten_structured_reduce_input(el, x):
  """Flatten a tuple or record of equal-shape arrays (rank >= 1) into ``(schema_tree, arrays, shape)``.

  Returns ``None`` if ``x`` is not a structured container of arrays.
  """
  from ..syntax.records import record_type

  if isinstance(x, ArrayVal):
    return None
  if not ((isinstance(x, tuple) and x) or record_type(x) is not None):
    return None
  arrays: list[ArrayVal] = []

  def walk(node):
    if isinstance(node, ArrayVal) and node.rank >= 1:
      idx = len(arrays)
      arrays.append(_prepare(el, node))
      return ("leaf", idx, node.elt.strong)
    if isinstance(node, tuple) and node:
      rec = record_type(node)
      return ("tuple", rec, type(node), tuple(walk(item) for item in node))
    if (rec := record_type(node)) is not None:
      return ("tuple", rec, rec.cls, tuple(walk(item) for item in rec.values(node)))
    return None

  def _ok(t) -> bool:
    if t is None:
      return False
    if t[0] == "leaf":
      return True
    return all(_ok(ch) for ch in t[3])

  tree = walk(x)
  if not arrays or not _ok(tree):
    return None
  rank = arrays[0].rank
  if any(arr.rank != rank for arr in arrays[1:]):
    raise el.error(TypeInferenceError, "structured reduce fields must all have the same rank")
  shape = tuple(el.tmp(d, "n") for d in arrays[0].shape)
  for arr in arrays[1:]:
    for d0, d1 in zip(shape, arr.shape, strict=True):
      if not el.dim_equal(d0, d1):
        el.check(
          cmp("eq", d0, d1),
          "ValueError",
          "structured reduce fields have different shapes ({0} and {1})",
          d0,
          d1,
        )
  return tree, arrays, shape


def _reduce_structured(el, f, x, init, axis, what: str):
  """Structured reduction over a tuple or record of equal-shape arrays.

  Supports homogeneous state combiners ``(a, b) -> state`` via :class:`~parakeet.syntax.ir.IndexReduce`
  with full algebraic-property analysis (:func:`analyze_combiner_ir`), as well as
  heterogeneous ``init`` states (e.g. scalar or differing-arity accumulator) via a
  structured sequential fold, across ``axis=None``, single ``axis=k``, or tuple ``axis``.
  """
  from ..ndtypes import join
  from ..syntax import ir
  from ..transforms.algebraic_properties import analyze_combiner_ir, infer_fold_sign_fields

  parsed = _flatten_structured_reduce_input(el, x)
  if parsed is None:
    return None
  in_tree, in_arrays, shape = parsed
  rank = len(shape)
  if isinstance(init, ArrayVal) and init.rank == 0:
    init = el.as_scalar(init)

  f = _as_combiner_ufunc(f)
  ax = _axis_arg(el, axis)
  if ax is None:
    red_axes = tuple(range(rank))
  elif isinstance(ax, tuple):
    red_axes = tuple(norm_axis(el, a, rank) for a in ax)
    if len(set(red_axes)) != len(red_axes):
      raise el.error(StaticValueError, f"duplicate value in '{what}' axis")
    if not red_axes:
      return x
  else:
    red_axes = (norm_axis(el, ax, rank),)

  keep_axes = tuple(d for d in range(rank) if d not in red_axes)
  red_shape = tuple(shape[d] for d in red_axes)
  lead_shape = tuple(shape[d] for d in keep_axes)

  def full_coords(oidx: tuple[Expr, ...], ridx: tuple[Expr, ...]) -> tuple[Expr, ...]:
    if not keep_axes:
      return ridx
    full: list[Expr | None] = [None] * rank
    for p, v in zip(keep_axes, oidx, strict=True):
      full[p] = v
    for p, v in zip(red_axes, ridx, strict=True):
      full[p] = v
    return tuple(full)  # type: ignore[arg-type]

  # Determine whether init (if supplied) matches the input field structure or defines a distinct accumulator state.
  homogeneous = True
  init_tree = None
  init_flat: list[Expr] | None = None
  if init is not None:
    if isinstance(init, Expr):
      homogeneous = False
      init_tree = ("scalar", init.type.strong)
      init_flat = [init]
    else:
      try:
        init_tree, init_flat = _flatten_fold_state(el, init, what, expected_tree=in_tree)
      except CompileError:
        init_tree, init_flat = _flatten_fold_state(el, init, what)
      homogeneous = len(init_flat) == len(in_arrays) and _same_structured_scan_tree(init_tree, in_tree)

  if homogeneous:
    # Fixpoint accumulator element types across combine(left, right)
    acc_types = [arr.elt.strong for arr in in_arrays]
    if init_flat is not None:
      acc_types = [join(t, iv.type).strong for t, iv in zip(acc_types, init_flat, strict=True)]
    for _ in range(6):
      probe_l = [Var("rl", t) for t in acc_types]
      probe_r = [Var("rr", t) for t in acc_types]
      el.loop_depth += 1
      try:
        with el.trial():
          merged_p = el.call(
            f,
            [
              _rebuild_structured_scan_tree(in_tree, probe_l),
              _rebuild_structured_scan_tree(in_tree, probe_r),
            ],
          )
          m_tree, m_flat = _flatten_fold_state(el, merged_p, what, expected_tree=in_tree)
          if len(m_flat) != len(acc_types) or not _same_structured_scan_tree(m_tree, in_tree):
            raise el.error(TypeInferenceError, f"{what}() combiner must preserve the state structure")
          next_types = [join(t, mv.type).strong for t, mv in zip(acc_types, m_flat, strict=True)]
      finally:
        el.loop_depth -= 1
      if next_types == acc_types:
        break
      acc_types = next_types

    def build_lane(oidx: tuple[Expr, ...], home_scope, allow_par: bool):
      r_coords = tuple(Var("i", I) for _ in red_shape)
      for v, d in zip(r_coords, red_shape, strict=True):
        el.nonneg.add(v.uid)
        el.upper[v.uid] = d
      scope = el.new_scope("loop")
      body: list = []
      with el.in_block(body, scope, loop=True):
        fc = full_coords(oidx, r_coords)
        elem_vals = [el.tmp(el.elem(arr, fc), "rx") for arr in in_arrays]
      left_vars = [Var("racc", t) for t in acc_types]
      right_vars = [Var("rx", t) for t in acc_types]
      combine_block: list = []
      with el.in_block(combine_block, loop=True):
        left_obj = _rebuild_structured_scan_tree(in_tree, left_vars)
        right_obj = _rebuild_structured_scan_tree(in_tree, right_vars)
        merged_raw = el.call(f, [left_obj, right_obj])
        m_tree, merged_flat = _flatten_fold_state(el, merged_raw, what, expected_tree=in_tree)
        if len(merged_flat) != len(acc_types) or not _same_structured_scan_tree(m_tree, in_tree):
          raise el.error(TypeInferenceError, f"{what}() combiner must preserve the state structure")
        merged_cast = [cast(v, t) for v, t in zip(merged_flat, acc_types, strict=True)]

      pos_f, nn_f = infer_fold_sign_fields(elem_vals, body, init_flat or (), outer_stmts=el.block)
      laws = analyze_combiner_ir(
        combine_block, left_vars, right_vars, merged_cast, positive_fields=pos_f, nonneg_fields=nn_f
      )
      assoc = bool(laws) and all(law.associative for law in laws)
      assoc_op = "structured" if assoc else None
      threads = bool(assoc and allow_par and el.can_parallel(red_shape))

      res_vars = [Var("red", t) for t in acc_types]
      init_cast = None if init_flat is None else [cast(iv, t) for iv, t in zip(init_flat, acc_types, strict=True)]
      carries = [
        ir.Carry(
          res_vars[k],
          cast(elem_vals[k], acc_types[k]),
          left_vars[k],
          right_vars[k],
          merged_cast[k],
          None if init_cast is None else init_cast[k],
        )
        for k in range(1, len(acc_types))
      ]
      empty = (
        None
        if init_cast is not None
        else ir.ErrorInfo("ValueError", f"cannot {what} an empty array without an initial value", el.loc())
      )
      fold = ir.Fold(
        res_vars[0],
        cast(elem_vals[0], acc_types[0]),
        left_vars[0],
        right_vars[0],
        combine_block,
        merged_cast[0],
        None if init_cast is None else init_cast[0],
        op=assoc_op,
        empty=empty,
        carries=carries,
      )
      el.emit(ir.IndexReduce(red_shape, r_coords, body, [fold], scope, home_scope, threads, el.loc()))
      return _rebuild_structured_scan_tree(in_tree, res_vars), res_vars

    total_red = el.tmp(ops.iprod(red_shape), "total")
    if not keep_axes:
      if init_flat is None:
        res_obj, _ = build_lane((), el.scope, True)
        return res_obj
      nonempty, empty_blk = [], []
      with el.in_block(nonempty):
        a_obj, _ = build_lane((), el.scope, True)
      with el.in_block(empty_blk):
        init_cast = [cast(iv, t) for iv, t in zip(init_flat, acc_types, strict=True)]
        b_obj = _rebuild_structured_scan_tree(in_tree, init_cast)
      result = el.merge_values(what, a_obj, nonempty, b_obj, empty_blk)
      el.emit(ir.If(cmp("gt", total_red, ZERO), nonempty, empty_blk))
      return result

    # Multi-lane structured reduction along axis/axes: return structured tree of lead_shape arrays
    out_arrays = [el.alloc_array(t, lead_shape, label="red") for t in acc_types]

    def store_vals(oidx, vals):
      for arr, v in zip(out_arrays, vals, strict=True):
        el.emit(ir.Store(arr.buf, el.index_expr(arr, oidx), cast(v, arr.elt)))

    def run_nonempty():
      def lane(oidx):
        _, vals = build_lane(oidx, el.scope, False)
        store_vals(oidx, vals)

      el.index_map(lead_shape, lane, ordered=False)

    if init_flat is None:
      el.check(
        ops.lor(cmp("eq", ops.iprod(lead_shape), ZERO), cmp("gt", total_red, ZERO)),
        "ValueError",
        f"cannot {what} an empty array without an initial value",
      )
      run_nonempty()
    else:
      nonempty, empty_blk = [], []
      with el.in_block(nonempty):
        run_nonempty()
      with el.in_block(empty_blk):
        init_cast = [cast(iv, t) for iv, t in zip(init_flat, acc_types, strict=True)]
        el.index_map(lead_shape, lambda oidx: store_vals(oidx, init_cast), ordered=False)
      el.emit(ir.If(cmp("gt", total_red, ZERO), nonempty, empty_blk))
    for arr in out_arrays:
      el.record_store(arr)
    return _rebuild_structured_scan_tree(in_tree, out_arrays, array_rank=len(lead_shape))

  # Heterogeneous init: accumulator structure differs from element tuple/record (sequential left-fold).
  assert init_tree is not None and init_flat is not None
  acc_types = [iv.type.strong for iv in init_flat]
  in_types = [arr.elt.strong for arr in in_arrays]
  for _ in range(6):
    probe_acc = [Var("ha", t) for t in acc_types]
    probe_item = [Var("hx", t) for t in in_types]
    el.loop_depth += 1
    try:
      with el.trial():
        acc_obj = probe_acc[0] if init_tree[0] == "scalar" else _unflatten_fold_state(el, init_tree, probe_acc)
        item_obj = _rebuild_structured_scan_tree(in_tree, probe_item)
        res_p = el.call(f, [acc_obj, item_obj])
        if init_tree[0] == "scalar":
          next_types = [join(acc_types[0], el.as_scalar(res_p, what).type).strong]
        else:
          r_tree, r_flat = _flatten_fold_state(el, res_p, what, expected_tree=init_tree)
          if not _same_fold_schema(r_tree, init_tree):
            raise el.error(TypeInferenceError, f"{what}() combiner must preserve the accumulator structure")
          next_types = [join(t, rv.type).strong for t, rv in zip(acc_types, r_flat, strict=True)]
    finally:
      el.loop_depth -= 1
    if next_types == acc_types:
      break
    acc_types = next_types

  total_red = el.tmp(ops.iprod(red_shape), "total")

  def run_hetero_lane(oidx: tuple[Expr, ...]) -> list[Expr]:
    acc_vars = [Var(f"hacc{m}", t) for m, t in enumerate(acc_types)]
    for av, iv, t in zip(acc_vars, init_flat, acc_types, strict=True):
      el.mutables.add(av.uid)
      el.emit(ir.Assign(av, cast(iv, t)))
    k_var = Var("i", I)
    el.nonneg.add(k_var.uid)
    el.upper[k_var.uid] = total_red
    loop_scope = el.new_scope("loop")
    loop_body: list = []
    with el.in_block(loop_body, loop_scope, loop=True):
      ridx = (k_var,) if len(red_shape) == 1 else el.unravel(k_var, red_shape)
      fc = full_coords(oidx, ridx)
      elem_vals = [el.tmp(el.elem(arr, fc), "rx") for arr in in_arrays]
      acc_obj = acc_vars[0] if init_tree[0] == "scalar" else _unflatten_fold_state(el, init_tree, acc_vars)
      item_obj = _rebuild_structured_scan_tree(in_tree, elem_vals)
      nxt = el.call(f, [acc_obj, item_obj])
      if init_tree[0] == "scalar":
        nxt_flat = [el.as_scalar(nxt, what)]
      else:
        _, nxt_flat = _flatten_fold_state(el, nxt, what, expected_tree=init_tree)
      tmp_nxt = [el.tmp(cast(v, t), "hnxt") for v, t in zip(nxt_flat, acc_types, strict=True)]
      for av, nv in zip(acc_vars, tmp_nxt, strict=True):
        el.emit(ir.Assign(av, nv))
      el.emit(ir.ReleaseScope(loop_scope))
    el.emit(ir.ForRange(k_var, ZERO, total_red, ops.ONE, loop_body, loop_scope))
    return acc_vars

  if not keep_axes:
    res_vars = run_hetero_lane(())
    return res_vars[0] if init_tree[0] == "scalar" else _unflatten_fold_state(el, init_tree, res_vars)

  out_arrays = [el.alloc_array(t, lead_shape, label="red") for t in acc_types]

  def hetero_lane(oidx):
    vals = run_hetero_lane(oidx)
    for arr, v in zip(out_arrays, vals, strict=True):
      el.emit(ir.Store(arr.buf, el.index_expr(arr, oidx), cast(v, arr.elt)))

  el.index_map(lead_shape, hetero_lane, ordered=False)
  for arr in out_arrays:
    el.record_store(arr)
  if init_tree[0] == "scalar":
    return out_arrays[0]
  return _unflatten_fold_state(el, init_tree, out_arrays)


def _flatten_structured_scan_input(el, x):
  """Flatten a tuple or record of equal-length 1-d arrays into ``(schema_tree, arrays, length)``.

  Returns ``None`` if ``x`` is not a structured container of 1-d arrays.
  """
  from ..syntax.records import record_type

  if isinstance(x, ArrayVal):
    return None
  if not ((isinstance(x, tuple) and x) or record_type(x) is not None):
    return None
  arrays: list[ArrayVal] = []

  def walk(node):
    if isinstance(node, ArrayVal) and node.rank == 1:
      idx = len(arrays)
      arrays.append(_prepare(el, node))
      return ("leaf", idx, node.elt.strong)
    if isinstance(node, tuple) and node:
      rec = record_type(node)
      return ("tuple", rec, type(node), tuple(walk(item) for item in node))
    if (rec := record_type(node)) is not None:
      return ("tuple", rec, rec.cls, tuple(walk(item) for item in rec.values(node)))
    return None

  def _ok(t) -> bool:
    if t is None:
      return False
    if t[0] == "leaf":
      return True
    return all(_ok(ch) for ch in t[3])

  tree = walk(x)
  if not arrays or not _ok(tree):
    return None
  n = el.tmp(arrays[0].shape[0], "n")
  for arr in arrays[1:]:
    if not el.dim_equal(n, arr.shape[0]):
      el.check(
        cmp("eq", n, arr.shape[0]),
        "ValueError",
        "structured scan fields have different lengths ({0} and {1})",
        n,
        arr.shape[0],
      )
  return tree, arrays, n


def _rebuild_structured_scan_tree(tree, items: list, *, array_rank: int = 0):
  if tree[0] == "leaf":
    return items[tree[1]]
  _, rec, _cls, children = tree
  built = [_rebuild_structured_scan_tree(ch, items, array_rank=array_rank) for ch in children]
  if rec is None:
    return tuple(built)
  if isinstance(rec, RecordArrayRecord):
    if array_rank > 0:
      return RecordArrayRecord(rec.cls, rec.names, array_rank, rec.dtype).build(built)
    return Record(rec.cls, rec.names).build(built)
  return rec.build(built)


def _same_structured_scan_tree(state_tree, in_tree) -> bool:
  """Recursively validate a flattened fold-state tree against a structured scan input tree."""
  if in_tree[0] == "leaf":
    return state_tree[0] == "scalar"
  if state_tree[0] != "tuple" or in_tree[0] != "tuple" or len(state_tree[3]) != len(in_tree[3]):
    return False
  s_rec, i_rec = state_tree[1], in_tree[1]
  if i_rec is not None and i_rec.cls is dict:
    if s_rec != i_rec:
      return False
  elif s_rec is not None and s_rec.cls is dict:
    return False
  elif s_rec is not None and i_rec is not None:
    if isinstance(i_rec, RecordArrayRecord):
      if (s_rec.cls, s_rec.names) != (i_rec.cls, i_rec.names):
        return False
    elif s_rec != i_rec:
      return False
  return all(_same_structured_scan_tree(sc, ic) for sc, ic in zip(state_tree[3], in_tree[3], strict=True))


def _scan_structured(el, f, x, init, emit=None):
  """Structured 1-d scan over a tuple or record of equal-length 1-d arrays.

  Proves combiner associativity with :func:`analyze_combiner_ir`; when every
  coupled state group is associative, lowers as a parallel 2-pass chunked
  :class:`~parakeet.syntax.ir.IndexScan` with ``carries``.
  """
  from ..syntax import ir
  from ..transforms.algebraic_properties import analyze_combiner_ir, infer_fold_sign_fields

  parsed = _flatten_structured_scan_input(el, x)
  if parsed is None:
    return None
  in_tree, in_arrays, n = parsed

  init_flat: list[Expr] | None = None
  if init is not None:
    init_tree, init_flat = _flatten_fold_state(el, init, "scan", expected_tree=in_tree)
    if len(init_flat) != len(in_arrays) or not _same_structured_scan_tree(init_tree, in_tree):
      raise el.error(TypeInferenceError, "scan() init structure must match the scanned state")

  # Infer element & combiner types
  index = Var("i", I)
  el.nonneg.add(index.uid)
  el.upper[index.uid] = n
  scope = el.new_scope("loop")
  body: list = []
  with el.in_block(body, scope, loop=True):
    elem_vals = [el.tmp(el.elem(arr, (index,)), "sx") for arr in in_arrays]
  acc_types = [v.type.strong for v in elem_vals]
  if init_flat is not None:
    from ..ndtypes import join

    acc_types = [join(t, iv.type).strong for t, iv in zip(acc_types, init_flat, strict=True)]

  left_vars = [Var("sacc", t) for t in acc_types]
  right_vars = [Var("sx", t) for t in acc_types]
  combine_block: list = []
  with el.in_block(combine_block, loop=True):
    left_obj = _rebuild_structured_scan_tree(in_tree, left_vars)
    right_obj = _rebuild_structured_scan_tree(in_tree, right_vars)
    merged_raw = el.call(f, [left_obj, right_obj])
    m_tree, merged_flat = _flatten_fold_state(el, merged_raw, "scan", expected_tree=in_tree)
    if len(merged_flat) != len(acc_types) or not _same_structured_scan_tree(m_tree, in_tree):
      raise el.error(TypeInferenceError, "scan() combiner must preserve the state structure")
    merged_cast = [cast(v, t) for v, t in zip(merged_flat, acc_types, strict=True)]

  pos_f, nn_f = infer_fold_sign_fields(elem_vals, body, init_flat or (), outer_stmts=el.block)
  laws = analyze_combiner_ir(
    combine_block, left_vars, right_vars, merged_cast, positive_fields=pos_f, nonneg_fields=nn_f
  )
  assoc = bool(laws) and all(law.associative for law in laws)
  assoc_op = "structured" if assoc else None
  threads = bool(assoc and el.can_parallel((n,)))

  res_vars = [Var("srun", t) for t in acc_types]
  out_arrays = [el.alloc_array(t, (n,), label="scan") for t in acc_types]
  emit_block = [
    ir.Store(arr.buf, index, cast(rv, t)) for arr, rv, t in zip(out_arrays, res_vars, acc_types, strict=True)
  ]

  carries = [
    ir.Carry(
      res_vars[k],
      cast(elem_vals[k], acc_types[k]),
      left_vars[k],
      right_vars[k],
      merged_cast[k],
      None if init_flat is None else cast(init_flat[k], acc_types[k]),
    )
    for k in range(1, len(acc_types))
  ]
  fold = ir.Fold(
    res_vars[0],
    cast(elem_vals[0], acc_types[0]),
    left_vars[0],
    right_vars[0],
    combine_block,
    merged_cast[0],
    None if init_flat is None else cast(init_flat[0], acc_types[0]),
    op=assoc_op,
    carries=carries,
  )
  el.emit(ir.IndexScan(n, index, body, fold, emit_block, scope, threads, el.loc()))
  for arr in out_arrays:
    el.record_store(arr)
  result = _rebuild_structured_scan_tree(in_tree, out_arrays, array_rank=1)
  if emit is not None:
    return el.call(emit, [result])
  return result


def _project_structured_scan_output(el, out, emit):
  """Apply ``emit`` pointwise to each state in a structured-array scan output."""
  from ..syntax.records import record_type

  arrays: list[ArrayVal] = []

  def walk(node):
    rec = record_type(node)
    if rec is not None:
      return ("rec", rec, tuple(walk(item) for item in rec.values(node)))
    if isinstance(node, tuple):
      return ("tuple", tuple(walk(item) for item in node))
    arrays.append(node)
    return ("leaf",)

  tree = walk(out)
  shape = arrays[0].shape
  return build_map(
    el,
    shape,
    lambda idx: el.call(emit, [core._rebuild_map_tree(tree, tuple(el.elem(a, idx) for a in arrays))]),
    "scan",
  )


def _scan_entry(el, f, *xs, init=None, axis=0, map=None, emit=None):  # noqa: A002
  """Running fold: ``result[i] = f(result[i - 1], x[i])``.

  ``map=g`` folds over ``g(x1[i], ..., xn[i])`` for several arrays, and
  ``emit=h`` gives ``h`` of each running value instead of the value itself.
  Supports scalar, tuple, and dataclass/record states (including ``MaskedArray``)."""
  x, init, fold_axis = _zipped(el, xs, init, map, axis, "scan")
  ax = _axis_arg(el, fold_axis)
  if not isinstance(x, ArrayVal) and (ax is None or ax == 0):
    structured = _scan_structured(el, f, x, init, emit=emit)
    if structured is not None:
      return structured
  out = _scan(el, f, x, init, fold_axis)
  if emit is None:
    return out
  if core._is_structured_container(out):
    return _project_structured_scan_output(el, out, emit)
  return _MAP.impl(el, emit, out, axis=None)


scan = LibFunction("scan", _scan_entry)
"""Running prefix fold ``scan(f, *args, init=None, axis=0, map=None, emit=None)`` compiling associative combiners to parallel 3-stage prefix scans."""


def _scan(el, f, x, init, axis):
  x = el.as_array(_arrayish(el, x))
  ax = _axis_arg(el, axis)
  if isinstance(init, ArrayVal) and init.rank == 0:
    init = el.as_scalar(init)
  if init is not None and not isinstance(init, Expr) and not core._is_structured_container(init):
    raise el.error(UnsupportedError, "scan() with an array-valued 'init' is not supported")

  def combine(a, b):
    return el.call(f, [a, b])

  if ax is None or x.rank == 1:
    if x.rank != 1:
      x = el.flat_view(x)
    x = _prepare(el, x)
    return scan_values(el, x.shape[0], lambda i: el.tmp(el.elem(x, (i,)), "x"), combine, init)
  return scan_axis(el, x, norm_axis(el, ax, x.rank), combine, init)


def _scan_axis_structured(el, x: ArrayVal, k: int, combine, init):
  """Structured running fold along axis ``k`` of a multi-dimensional array."""
  from ..syntax.ir import Carry, Fold, IndexScan, Store, Var

  parsed = core._try_flatten_scalar_tree(el, init, "scan")
  if parsed is None:
    raise el.error(UnsupportedError, "scan() with an array-valued 'init' is not supported")
  init_tree, init_flat = parsed
  if not init_flat:
    raise el.error(TypeInferenceError, "scan() init tuple or record must not be empty")

  acc_types, associative, assoc_op = core._infer_structured_acc_types(el, init_tree, init_flat, x.elt, combine, "scan")
  out_arrays = [el.alloc_array(t, x.shape, label="scan") for t in acc_types]
  lead = x.shape[:k] + x.shape[k + 1 :]
  n = x.shape[k]

  def lane(idx):
    full = lambda i: tuple(idx[:k]) + (i,) + tuple(idx[k:])  # noqa: E731
    index = Var("i", I)
    el.nonneg.add(index.uid)
    el.upper[index.uid] = n
    body: list = []
    scope = el.new_scope("loop")
    with el.in_block(body, scope, loop=True):
      value = el.tmp(el.as_scalar(el.elem(x, full(index)), "element"), "sx")
    a_vars = [Var(f"sacc{m}", t) for m, t in enumerate(acc_types)]
    b0 = Var("sx", value.type)
    b_dummies = [Var(f"sx{m}", acc_types[m]) for m in range(1, len(acc_types))]
    combine_block: list = []
    with el.in_block(combine_block, loop=True):
      res_raw = combine(core._rebuild_map_tree(init_tree, tuple(a_vars)), b0)
      res_tree, res_flat = core._flatten_scalar_tree(el, res_raw, "scan")
      if not core._same_tree_shape(res_tree, init_tree):
        raise el.error(TypeInferenceError, "the function passed to scan must preserve the accumulator structure")
      combined_vals = [cast(rv, t) for rv, t in zip(res_flat, acc_types, strict=True)]
    res_vars = [Var(f"srun{m}", t) for m, t in enumerate(acc_types)]
    carries = [
      Carry(
        res_vars[m],
        core._zero_const(acc_types[m]),
        a_vars[m],
        b_dummies[m - 1],
        combined_vals[m],
        cast(init_flat[m], acc_types[m]),
      )
      for m in range(1, len(acc_types))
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
    emit_stmts = []
    full_idx = full(index)
    for arr, rv in zip(out_arrays, res_vars, strict=True):
      st = Store(arr.buf, el.index_expr(arr, full_idx), rv)
      el.ssa_emitter.record_store(st, arr, full_idx)
      emit_stmts.append(st)
    el.emit(IndexScan(n, index, body, fold, emit_stmts, scope, False, el.loc()))

  el.loop_nest(lead, lane)
  for arr in out_arrays:
    el.record_store(arr)
  return core._rebuild_map_tree(init_tree, tuple(out_arrays))


def scan_axis(el, x: ArrayVal, k: int, combine, init=None):
  """Running fold along axis ``k`` of a multi-dimensional array: a map of
  :class:`~parakeet.syntax.ir.IndexScan` statements."""
  from ..ndtypes import join
  from ..syntax.ir import Fold, IndexScan, Store, Var

  x = _prepare(el, x)
  if init is not None and core._is_structured_container(init):
    return _scan_axis_structured(el, x, k, combine, init)
  # accumulator type
  acc_type = init.type if init is not None else x.elt
  el.loop_depth += 1
  try:
    for _ in range(6):
      with el.trial():
        r = combine(Var("acc", acc_type), Var("x", x.elt))
        if not isinstance(r, Expr):
          raise el.error(TypeInferenceError, "the function passed to scan must return a scalar")
        r_type = r.type
      new = join(acc_type, r_type)
      if new is acc_type:
        break
      acc_type = new
  finally:
    el.loop_depth -= 1
  out = el.alloc_array(acc_type.strong, x.shape, label="scan")
  assoc_op = core._associative_op(el, combine, acc_type, x.elt)
  lead = x.shape[:k] + x.shape[k + 1 :]
  n = x.shape[k]

  def lane(idx):
    full = lambda i: tuple(idx[:k]) + (i,) + tuple(idx[k:])  # noqa: E731
    index = Var("i", I)
    el.nonneg.add(index.uid)
    el.upper[index.uid] = n
    body: list = []
    scope = el.new_scope("loop")
    with el.in_block(body, scope, loop=True):
      value = el.tmp(el.as_scalar(el.elem(x, full(index)), "element"), "x")
    a, b = Var("acc", acc_type), Var("x", value.type)
    combine_block: list = []
    with el.in_block(combine_block, loop=True):
      combined = ops.cast(el.as_scalar(combine(a, b), "scan result"), acc_type)
    result = Var("run", acc_type)
    fold = Fold(
      result, value, a, b, combine_block, combined, None if init is None else ops.cast(init, acc_type), op=assoc_op
    )
    full_idx = full(index)
    st = Store(out.buf, el.index_expr(out, full_idx), ops.cast(result, acc_type.strong))
    el.ssa_emitter.record_store(st, out, full_idx)
    emit = [st]
    el.emit(IndexScan(n, index, body, fold, emit, scope, False, el.loc()))

  el.loop_nest(lead, lane)
  return out


def _accepts_unpacked_index(f, ndim: int) -> bool:
  """True when ``f`` should receive ``(i, j, ...)`` as ``ndim`` separate arguments
  rather than a single index tuple ``ij``."""
  import inspect

  from ..syntax.values import Closure, Partial, PyFunc

  if ndim < 2:
    return False
  if isinstance(f, prims.UFunc):
    return f.nin == ndim
  if isinstance(f, LibFunction) and f.name in ("min", "max"):
    return ndim == 2
  if isinstance(f, Partial):
    return _accepts_unpacked_index(f.fn, ndim + len(f.args))
  if isinstance(f, Closure):
    a = f.node.args
    if a.vararg is not None:
      return False
    n_pos = len(a.posonlyargs) + len(a.args)
    n_req = n_pos - len(a.defaults)
    return n_req <= ndim <= n_pos and not (n_req <= 1 <= n_pos)
  fn_obj = f.fn if isinstance(f, PyFunc) else (f if callable(f) else None)
  if fn_obj is not None:
    try:
      sig = inspect.signature(fn_obj)
    except (TypeError, ValueError):
      return False
    n_pos = n_req = 0
    for p in sig.parameters.values():
      if p.kind == inspect.Parameter.VAR_POSITIONAL:
        return False
      if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
        n_pos += 1
        if p.default is inspect.Parameter.empty:
          n_req += 1
    return n_req <= ndim <= n_pos and not (n_req <= 1 <= n_pos)
  return False


def _index_args(f, idx, scalar_index: bool) -> list:
  if scalar_index:
    return [idx[0]]
  if _accepts_unpacked_index(f, len(idx)):
    return list(idx)
  return [tuple(idx)]


@libfunction("imap")
def imap(el, f, shape):
  """Array of the given ``shape`` with ``result[i, j, ...] = f(i, j, ...)``.

  When ``shape`` is a tuple of length ``r >= 2``, ``f`` may take either ``r``
  index arguments (``lambda i, j: ...``) or a single index tuple (``lambda ij: ...``)."""
  scalar_index = isinstance(shape, Expr) or (isinstance(shape, ArrayVal) and shape.rank == 0)
  dims = el.check_dims(el.shape_tuple(shape, "the shape passed to imap"))
  return build_map(el, dims, lambda idx: el.call(f, _index_args(f, idx, scalar_index)), "imap")


@libfunction("ireduce")
def ireduce(el, f, shape, init=None, combine=None):
  """Reduce ``f(i, ...)`` over every index of ``shape`` with ``combine``
  (defaults to addition).

  When ``shape`` is a tuple of length ``r >= 2``, ``f`` may take either ``r``
  index arguments (``lambda i, j: ...``) or a single index tuple."""
  scalar_index = isinstance(shape, Expr) or (isinstance(shape, ArrayVal) and shape.rank == 0)
  dims = el.check_dims(el.shape_tuple(shape, "the shape passed to ireduce"))
  comb = _as_combiner_ufunc(combine) if combine is not None else prims.UFUNCS["add"]
  return reduce_values(
    el,
    dims,
    lambda idx: el.as_scalar(el.call(f, _index_args(f, idx, scalar_index)), "ireduce element"),
    lambda a, b: el.call(comb, [a, b]),
    init,
    "ireduce",
    known_ufunc=comb if isinstance(comb, prims.UFunc) else None,
  )


@libfunction("parfor")
def parfor(el, f, bounds):
  """Call ``f(i, ...)`` for every index below ``bounds``, in parallel, for its
  side effects (typically writes to a preallocated output array)."""
  scalar_index = isinstance(bounds, Expr) or (isinstance(bounds, ArrayVal) and bounds.rank == 0)
  dims = el.check_dims(el.shape_tuple(bounds, "the bounds passed to parfor"))

  def body(idx):
    el.call(f, _index_args(f, idx, scalar_index))

  el.loop_nest(dims, body)
  return None


@libfunction("filter")
def filter(el, pred, *xs, map=None):  # noqa: A001, A002
  """Elements of ``x`` (along its first axis) for which ``pred`` is true.

  Given several arrays, ``pred`` sees one element of each and ``map=g``
  says what to keep: ``g(x1[i], ..., xn[i])`` where the predicate holds."""
  if not xs:
    raise el.error(TypeInferenceError, "filter() needs at least one array argument")
  if len(xs) > 1 and map is None:
    raise el.error(
      TypeInferenceError, f"filter() over {len(xs)} arrays needs map=: what to keep of each selected element"
    )
  xs_prep = []
  for x in xs:
    if isinstance(x, RecordArrayView):
      xs_prep.append(x)
    else:
      ax = el.as_array(_arrayish(el, x))
      xs_prep.append(el.as_concrete(ax) if ax.buf is None and ax.cost > CHEAP_COST else ax)
  mask = _MAP.impl(el, pred, *xs_prep, axis=0)
  if not isinstance(mask, ArrayVal) or mask.rank != 1:
    raise el.error(TypeInferenceError, "the predicate passed to filter must return a scalar")
  mask = el.cast_array(mask, _bool())
  idx = el.nonzero1d(mask)
  if map is None:
    if isinstance(xs_prep[0], RecordArrayView):
      return el._record_array_index(xs_prep[0], idx)
    return el.getitem(xs_prep[0], idx)
  gathered = [el._record_array_index(x, idx) if isinstance(x, RecordArrayView) else el.getitem(x, idx) for x in xs_prep]
  return _MAP.impl(el, map, *gathered, axis=0)


@libfunction("filter_reduce")
def filter_reduce(el, f, pred, *xs, map=None, init=None, axis=None):  # noqa: A002
  """Reduce with ``f`` over the elements of ``xs`` where ``pred`` holds.

  Equivalent to ``reduce(f, filter(pred, *xs, map=map), init=init, axis=axis)``
  and fused by the middle end into a single guarded reduction loop with no
  intermediate index array when ``init`` is given."""
  if not xs:
    raise el.error(TypeInferenceError, "filter_reduce() needs at least one array argument")
  selected = filter.impl(el, pred, *xs, map=map)
  return reduce.impl(el, f, selected, init=init, axis=axis)


def _scatter_add_impl(
  el,
  n,
  idx,
  values,
  *,
  where=None,
  ignore_oob: bool = False,
  out_elt=None,
):
  """Shared implementation for ``scatter_add``, keyed generator scatters, and
  inverted filtered comprehensions."""
  from .numpy_lib import _arr, _emit_scatter_add

  size = cast(el.as_scalar(n, "n"), I)
  el.check(cmp("ge", size, ZERO), "ValueError", "scatter_add() length must not be negative")
  idx_arr = _arr(el, idx)
  if idx_arr.rank != 1:
    raise el.error(TypeInferenceError, "scatter_add() expects 1-d idx array")
  if idx_arr.elt.kind not in "iu":
    raise el.error(TypeInferenceError, f"scatter_add() idx must be integer, got {idx_arr.elt}")
  val_arr = _arr(el, values) if values is not None else None
  if val_arr is not None:
    if val_arr.rank != 1:
      raise el.error(TypeInferenceError, "scatter_add() expects 1-d idx and values arrays")
    if not (
      (
        isinstance(idx_arr.shape[0], Var)
        and isinstance(val_arr.shape[0], Var)
        and idx_arr.shape[0].uid == val_arr.shape[0].uid
      )
      or (
        isinstance(idx_arr.shape[0], Const)
        and isinstance(val_arr.shape[0], Const)
        and idx_arr.shape[0].value == val_arr.shape[0].value
      )
    ):
      el.check(
        cmp("eq", idx_arr.shape[0], val_arr.shape[0]), "ValueError", "scatter_add() idx and values lengths differ"
      )
  where_arr = _arr(el, where) if where is not None else None
  if where_arr is not None:
    if where_arr.rank != 1:
      raise el.error(TypeInferenceError, "scatter_add() where mask must be 1-d")
    if not (
      (
        isinstance(idx_arr.shape[0], Var)
        and isinstance(where_arr.shape[0], Var)
        and idx_arr.shape[0].uid == where_arr.shape[0].uid
      )
      or (
        isinstance(idx_arr.shape[0], Const)
        and isinstance(where_arr.shape[0], Const)
        and idx_arr.shape[0].value == where_arr.shape[0].value
      )
    ):
      el.check(
        cmp("eq", idx_arr.shape[0], where_arr.shape[0]), "ValueError", "scatter_add() idx and where lengths differ"
      )

  elt = out_elt if out_elt is not None else (val_arr.elt.strong if val_arr is not None else Int64)
  return _emit_scatter_add(
    el, size, idx_arr, val_arr, elt, check_bounds=not ignore_oob, where=where_arr, ignore_oob=ignore_oob
  )


class _ScatterAddFunction(LibFunction):
  def __call__(self, *args, **kwargs):
    # Support 2-arg Python generator/iterable form outside @par.jit:
    # par.scatter_add(n, ((idx[i], vals[i]) for i in range(N) if ...))
    if len(args) == 2 and "values" not in kwargs and not isinstance(args[1], np.ndarray):
      n = int(args[0])
      if n < 0:
        raise ValueError("scatter_add() length must not be negative")
      pairs = list(args[1])
      if not pairs:
        return np.zeros(n, dtype=np.float64)
      ks = np.asarray([p[0] for p in pairs], dtype=np.int64)
      vs = np.asarray([p[1] for p in pairs])
      return super().__call__(n, ks, vs)
    return super().__call__(*args, **kwargs)


def _scatter_add_entry(el, n, idx, values, where=None):
  """Generalized ``ReduceByIndex`` scatter-add: return a 1-d array of length
  ``n`` where ``out[idx[i]] += values[i]`` for every ``i`` (optionally guarded
  by ``where``).

  Also accepts a keyed generator expression inside ``@par.jit`` or Python::

      par.scatter_add(n, ((idx[i], vals[i]) for i in range(len(idx)) if mask[i]))

  Preserves ``values.dtype`` (supporting ``float32`` on Metal/CUDA as well as
  ``float64``/``int64``), lowers to parallel privatized buffers via
  :class:`~parakeet.syntax.ir.IndexScatter`, and differentiates via gather."""
  return _scatter_add_impl(el, n, idx, values, where=where)


scatter_add = _ScatterAddFunction("scatter_add", _scatter_add_entry)
"""Accumulate ``values[i]`` into bin ``idx[i]`` of a zero-initialized array of length ``n`` (optionally guarded by ``where``)."""


_SCATTER_OP_ALIASES = {
  "add": "add",
  "sum": "add",
  "mul": "mul",
  "prod": "mul",
  "min": "min",
  "max": "max",
  "and": "bitand",
  "bitand": "bitand",
  "or": "bitor",
  "bitor": "bitor",
  "xor": "bitxor",
  "bitxor": "bitxor",
  "assign": "assign",
}

_SCATTER_NATIVE_OPS = frozenset(("add", "mul", "min", "max", "bitand", "bitor", "bitxor"))


def _const_from_inferred_identity(raw, elt) -> Const | None:
  """Convert an identity value returned by ``analyze_combiner_ir`` into a typed ``Const``."""
  if raw is None:
    return None
  if isinstance(raw, Const):
    return cast(raw, elt) if isinstance(cast(raw, elt), Const) else Const(raw.value, elt)
  if isinstance(raw, bool):
    return Const(raw if elt.kind == "b" else int(raw), elt)
  if isinstance(raw, (int, float)):
    if elt.kind == "b":
      return Const(bool(raw), elt)
    if elt.kind in "iu":
      if isinstance(raw, float) and (raw != int(raw) or not np.isfinite(raw)):
        return None
      return Const(int(raw), elt)
    return Const(float(raw), elt)
  try:
    fval = float(raw)
    if elt.kind == "f":
      return Const(fval, elt)
    if elt.kind in "iu" and np.isfinite(fval) and fval == int(fval):
      return Const(int(fval), elt)
  except (TypeError, ValueError):
    return None
  return None


def _is_structured_scatter_values(v) -> bool:
  """True when ``values`` is a tuple or named record of 1-d arrays (not a tuple of scalar literals)."""
  from ..syntax.records import record_type

  if record_type(v) is not None:
    return True
  if isinstance(v, tuple) and len(v) > 0:
    return all(isinstance(x, (ArrayVal, np.ndarray, list)) or _is_structured_scatter_values(x) for x in v)
  return False


def _flatten_scatter_values(el, v):
  """Flatten a tuple or named record of 1-d arrays into ``(tree, flat_arrays)``."""
  from ..syntax.records import record_type
  from .numpy_lib import _arr

  arrs: list[ArrayVal] = []

  def walk(node):
    rec = record_type(node)
    if rec is not None:
      return ("tuple", rec, tuple(walk(item) for item in rec.values(node)))
    if isinstance(node, tuple):
      if not node:
        raise el.error(TypeInferenceError, "scatter_reduce() structured values cannot contain an empty tuple")
      return ("tuple", None, tuple(walk(item) for item in node))
    arr = _arr(el, node)
    if arr.rank != 1:
      raise el.error(TypeInferenceError, "scatter_reduce() expects 1-d arrays in structured values")
    idx_k = len(arrs)
    arrs.append(arr)
    return ("leaf", idx_k)

  tree = walk(v)
  return tree, arrs


def _align_scatter_scalars(el, template_tree, v, what: str) -> tuple[tuple, list[Expr]]:
  """Validate ``v`` against ``template_tree`` and extract scalar ``Expr`` leaves in canonical order.

  Returns ``(canonical_tree, flat_exprs)``. For ``dict`` records, fields are matched by
  key name (regardless of insertion order) and ordered to match ``template_tree``;
  mismatched key sets or mismatched record classes raise :class:`TypeInferenceError`.
  Non-dict positional records (e.g. ``NamedTuple``, dataclass, ``@par.record``) also
  accept a plain positional ``tuple`` of matching arity (e.g. ``init=(-inf, -1)``).
  """
  from ..syntax.records import record_type

  vals: list[Expr] = []

  def walk(tmpl, node):
    if tmpl[0] == "leaf":
      if record_type(node) is not None or isinstance(node, tuple):
        raise el.error(TypeInferenceError, f"{what} structure must match structured values")
      idx_k = len(vals)
      vals.append(el.as_scalar(node, what))
      return ("leaf", idx_k)
    _, rec, children = tmpl
    node_rec = record_type(node)
    if rec is None:
      if node_rec is not None:
        if node_rec.cls is dict:
          raise el.error(TypeInferenceError, f"{what} structure must match structured values")
        node_vals = node_rec.values(node)
        if len(node_vals) != len(children):
          raise el.error(TypeInferenceError, f"{what} structure must match structured values")
        return ("tuple", node_rec, tuple(walk(ch, item) for ch, item in zip(children, node_vals, strict=True)))
      if not isinstance(node, tuple) or len(node) != len(children):
        raise el.error(TypeInferenceError, f"{what} structure must match structured values")
      return ("tuple", None, tuple(walk(ch, item) for ch, item in zip(children, node, strict=True)))
    if rec.cls is dict:
      if node_rec is None or node_rec.cls is not dict or set(node_rec.names) != set(rec.names):
        got_desc = tuple(node_rec.names) if (node_rec is not None and node_rec.cls is dict) else type(node).__name__
        raise el.error(
          TypeInferenceError,
          f"{what} dict keys {got_desc!r} do not match structured values keys {tuple(rec.names)!r}",
        )
      return ("tuple", rec, tuple(walk(ch, node[name]) for ch, name in zip(children, rec.names, strict=True)))
    # Non-dict record (NamedTuple, dataclass, @par.record, RecordArray, etc.): accept same record or plain positional tuple
    if node_rec is not None:
      mismatch = (
        (node_rec.cls, node_rec.names) != (rec.cls, rec.names)
        if isinstance(rec, RecordArrayRecord)
        else (node_rec != rec)
      )
      if mismatch:
        raise el.error(
          TypeInferenceError,
          f"{what} record structure ({node_rec.cls.__name__}) must match structured values ({rec.cls.__name__})",
        )
      return ("tuple", rec, tuple(walk(ch, item) for ch, item in zip(children, node_rec.values(node), strict=True)))
    if isinstance(node, tuple) and len(node) == len(children):
      return ("tuple", None, tuple(walk(ch, item) for ch, item in zip(children, node, strict=True)))
    raise el.error(TypeInferenceError, f"{what} structure must match structured values")

  tree = walk(template_tree, v)
  return tree, vals


def _unflatten_scatter_tree(tree, items: list):
  if tree[0] == "leaf":
    return items[tree[1]]
  _, rec, children = tree
  built = [_unflatten_scatter_tree(ch, items) for ch in children]
  return rec.build(built) if rec is not None else tuple(built)


def _scatter_reduce_multi_entry(el, size, idx_arr, values, op, where_arr, init):
  """Multi-field coupled scatter-reduce for tuple / NamedTuple / dataclass / @par.record ``values``."""
  from ..ndtypes import join
  from ..syntax import ir
  from ..transforms.algebraic_properties import analyze_combiner_ir
  from .numpy_lib import _scatter_reduce_multi

  val_tree, val_arrays = _flatten_scatter_values(el, values)
  for va in val_arrays:
    el.check(cmp("eq", idx_arr.shape[0], va.shape[0]), "ValueError", "scatter_reduce() idx and values lengths differ")

  init_exprs: list[Expr | None]
  if init is None:
    init_exprs = [None] * len(val_arrays)
  else:
    _, flat_inits = _align_scatter_scalars(el, val_tree, init, "scatter_reduce() init")
    init_exprs = list(flat_inits)

  # Allow string ops / native ufuncs to apply field-wise across structured values
  f = _as_combiner_ufunc(op)
  if isinstance(op, str) or (isinstance(f, prims.UFunc) and f.name in _SCATTER_NATIVE_OPS):
    outs = [
      _scatter_reduce_entry(el, size, idx_arr, va, op=op, where=where_arr, init=ie)
      for va, ie in zip(val_arrays, init_exprs, strict=True)
    ]
    return _unflatten_scatter_tree(val_tree, outs)

  acc_types = [
    va.elt.strong if ie is None else join(va.elt, ie.type).strong for va, ie in zip(val_arrays, init_exprs, strict=True)
  ]

  # Stabilize per-field accumulator types via fixed-point trial evaluation
  el.loop_depth += 1
  try:
    for _ in range(6):
      ta_flat = [Var(f"acc_{k}", t) for k, t in enumerate(acc_types)]
      tb_flat = [Var(f"val_{k}", va.elt.strong) for k, va in enumerate(val_arrays)]
      ta = _unflatten_scatter_tree(val_tree, ta_flat)
      tb = _unflatten_scatter_tree(val_tree, tb_flat)
      with el.trial():
        tr = el.call(f, [ta, tb])
        _, ret_flat = _align_scatter_scalars(el, val_tree, tr, "scatter_reduce() combiner result")
        r_types = [r.type.strong for r in ret_flat]
      new_types = [join(at, rt).strong for at, rt in zip(acc_types, r_types, strict=True)]
      if all(nt is ot for nt, ot in zip(new_types, acc_types, strict=True)):
        break
      acc_types = new_types
    else:
      raise el.error(TypeInferenceError, "scatter_reduce() combiner result types do not stabilise")
  finally:
    el.loop_depth -= 1

  a_vars = [Var(f"acc_{k}", t) for k, t in enumerate(acc_types)]
  b_vars = [Var(f"val_{k}", t) for k, t in enumerate(acc_types)]
  combine_block: list = []
  with el.in_block(combine_block, loop=True):
    res = el.call(f, [_unflatten_scatter_tree(val_tree, a_vars), _unflatten_scatter_tree(val_tree, b_vars)])
    out_tree, out_flat = _align_scatter_scalars(el, val_tree, res, "scatter_reduce() combiner result")
    combined_exprs = [cast(e, t) for e, t in zip(out_flat, acc_types, strict=True)]

  laws = analyze_combiner_ir(combine_block, a_vars, b_vars, combined_exprs)
  assoc = bool(laws) and all(law.associative for law in laws)
  comm = bool(laws) and all(law.commutative for law in laws)

  path_to_id: dict[str, object] = {}
  for law in laws:
    if law.associative and law.identity is not None:
      for idx_p, lp in enumerate(law.leaf_paths):
        if idx_p < len(law.identity):
          path_to_id[lp] = law.identity[idx_p]

  proven_ids = [
    _const_from_inferred_identity(path_to_id.get(av.name), t) if (assoc and comm) else None
    for av, t in zip(a_vars, acc_types, strict=True)
  ]
  any_proven_ids = [
    _const_from_inferred_identity(path_to_id.get(av.name), t) for av, t in zip(a_vars, acc_types, strict=True)
  ]

  buf_inits: list[Expr] = []
  for ie, pid, t in zip(init_exprs, any_proven_ids, acc_types, strict=True):
    if ie is not None:
      buf_inits.append(cast(ie, t))
    elif pid is not None:
      buf_inits.append(pid)
    else:
      raise el.error(
        StaticValueError,
        "scatter_reduce() could not infer an identity for this combiner; please pass an explicit init= value",
      )

  carries = [
    ir.Carry(
      result=Var(f"sc_c{k}", acc_types[k]),
      value=Const(0, acc_types[k]),
      a=a_vars[k],
      b=b_vars[k],
      combined=combined_exprs[k],
      init=proven_ids[k],
    )
    for k in range(1, len(acc_types))
  ]
  fold = ir.Fold(
    result=Var("sc_res", acc_types[0]),
    value=Const(0, acc_types[0]),
    a=a_vars[0],
    b=b_vars[0],
    combine=combine_block,
    combined=combined_exprs[0],
    init=proven_ids[0],
    op="structured" if assoc else None,
    carries=carries,
  )

  outs = _scatter_reduce_multi(
    el,
    size,
    idx_arr,
    val_arrays,
    acc_types,
    buf_inits,
    fold,
    where=where_arr,
    associative=assoc,
    commutative=comm,
  )
  # Preserve the user's record/tuple wrapper (preferring val_tree when combiner returned a plain tuple for a record)
  return_tree = out_tree if (out_tree[0] == "tuple" and out_tree[1] is not None) else val_tree
  return _unflatten_scatter_tree(return_tree, outs)


def _scatter_reduce_entry(el, n, idx, values, op="add", where=None, init=None):
  """Generalized ``ReduceByIndex`` scatter-reduce: return a 1-d array (or matching
  tuple/record of 1-d arrays) of length ``n`` initialized to ``init`` (or the
  combiner's inferred identity) where ``out[idx[i]] = op(out[idx[i]], values[i])``
  for every ``i`` (optionally guarded by ``where``).

  ``values`` may be a single 1-d array or a tuple / named record
  (``NamedTuple`` / ``@dataclass`` / ``@par.record``) of same-length 1-d arrays
  whose fields are updated atomically together per bin.

  ``op`` accepts either a shorthand name (``"add"``/``"sum"``, ``"mul"``/``"prod"``,
  ``"min"``, ``"max"``, ``"bitand"``, ``"bitor"``, ``"bitxor"``, ``"assign"``)
  or **any user-defined binary callable** ``(acc, val) -> new_acc`` (NumPy ufuncs,
  lambdas, Python functions, or ``@par.jit`` functions). Associativity,
  commutativity, canonical primitive ops, and identities are inferred from the
  combiner IR via :func:`~parakeet.transforms.algebraic_properties.analyze_combiner_ir`
  to select native hardware atomics, lock-free ``atomicCAS`` loops,
  thread-privatized multicore merge, or deterministic sequential execution."""
  from ..ndtypes import join
  from ..syntax import ir
  from ..transforms.algebraic_properties import analyze_combiner_ir
  from .numpy_lib import _arr
  from .numpy_lib import _scatter_reduce as _emit_scatter_reduce

  if _is_structured_scatter_values(values):
    size = cast(el.as_scalar(n, "n"), I)
    el.check(cmp("ge", size, ZERO), "ValueError", "scatter_reduce() length must not be negative")
    idx_arr = _arr(el, idx)
    if idx_arr.rank != 1:
      raise el.error(TypeInferenceError, "scatter_reduce() expects 1-d idx array")
    if idx_arr.elt.kind not in "iu":
      raise el.error(TypeInferenceError, f"scatter_reduce() idx must be integer, got {idx_arr.elt}")
    where_arr = _arr(el, where) if where is not None else None
    if where_arr is not None:
      if where_arr.rank != 1:
        raise el.error(TypeInferenceError, "scatter_reduce() where mask must be 1-d")
      el.check(
        cmp("eq", idx_arr.shape[0], where_arr.shape[0]), "ValueError", "scatter_reduce() idx and where lengths differ"
      )
    return _scatter_reduce_multi_entry(el, size, idx_arr, values, op, where_arr, init)

  if isinstance(op, str):
    key = _SCATTER_OP_ALIASES.get(op)
    if key is None:
      raise el.error(
        StaticValueError,
        f"scatter_reduce() unknown string op {op!r}; pass a known op name or any binary callable (acc, val) -> new_acc",
      )
    if key == "add" and init is None:
      return _scatter_add_impl(el, n, idx, values, where=where)
    size = cast(el.as_scalar(n, "n"), I)
    el.check(cmp("ge", size, ZERO), "ValueError", "scatter_reduce() length must not be negative")
    idx_arr = _arr(el, idx)
    if idx_arr.rank != 1:
      raise el.error(TypeInferenceError, "scatter_reduce() expects 1-d idx array")
    if idx_arr.elt.kind not in "iu":
      raise el.error(TypeInferenceError, f"scatter_reduce() idx must be integer, got {idx_arr.elt}")
    val_arr = _arr(el, values)
    if val_arr.rank != 1:
      raise el.error(TypeInferenceError, "scatter_reduce() expects 1-d idx and values arrays")
    el.check(
      cmp("eq", idx_arr.shape[0], val_arr.shape[0]), "ValueError", "scatter_reduce() idx and values lengths differ"
    )
    where_arr = _arr(el, where) if where is not None else None
    if where_arr is not None:
      if where_arr.rank != 1:
        raise el.error(TypeInferenceError, "scatter_reduce() where mask must be 1-d")
      el.check(
        cmp("eq", idx_arr.shape[0], where_arr.shape[0]), "ValueError", "scatter_reduce() idx and where lengths differ"
      )
    init_expr = None if init is None else el.as_scalar(init, "init")
    out_elt = val_arr.elt.strong if init_expr is None else join(val_arr.elt, init_expr.type).strong
    return _emit_scatter_reduce(
      el,
      size,
      idx_arr,
      val_arr,
      out_elt,
      op=key,
      where=where_arr,
      init=init_expr,
      associative=(key != "assign"),
      commutative=(key != "assign"),
    )

  # General callable path (NumPy ufuncs, Parakeet primitives, Python lambdas/functions, @par.jit fns)
  f = _as_combiner_ufunc(op)
  if isinstance(f, prims.UFunc) and f.name in _SCATTER_NATIVE_OPS:
    if f.name == "add" and init is None:
      return _scatter_add_impl(el, n, idx, values, where=where)
    size = cast(el.as_scalar(n, "n"), I)
    el.check(cmp("ge", size, ZERO), "ValueError", "scatter_reduce() length must not be negative")
    idx_arr = _arr(el, idx)
    if idx_arr.rank != 1:
      raise el.error(TypeInferenceError, "scatter_reduce() expects 1-d idx array")
    if idx_arr.elt.kind not in "iu":
      raise el.error(TypeInferenceError, f"scatter_reduce() idx must be integer, got {idx_arr.elt}")
    val_arr = _arr(el, values)
    if val_arr.rank != 1:
      raise el.error(TypeInferenceError, "scatter_reduce() expects 1-d idx and values arrays")
    el.check(
      cmp("eq", idx_arr.shape[0], val_arr.shape[0]), "ValueError", "scatter_reduce() idx and values lengths differ"
    )
    where_arr = _arr(el, where) if where is not None else None
    if where_arr is not None:
      if where_arr.rank != 1:
        raise el.error(TypeInferenceError, "scatter_reduce() where mask must be 1-d")
      el.check(
        cmp("eq", idx_arr.shape[0], where_arr.shape[0]), "ValueError", "scatter_reduce() idx and where lengths differ"
      )
    init_expr = None if init is None else el.as_scalar(init, "init")
    out_elt = val_arr.elt.strong if init_expr is None else join(val_arr.elt, init_expr.type).strong
    return _emit_scatter_reduce(el, size, idx_arr, val_arr, out_elt, op=f.name, where=where_arr, init=init_expr)

  size = cast(el.as_scalar(n, "n"), I)
  el.check(cmp("ge", size, ZERO), "ValueError", "scatter_reduce() length must not be negative")
  idx_arr = _arr(el, idx)
  if idx_arr.rank != 1:
    raise el.error(TypeInferenceError, "scatter_reduce() expects 1-d idx array")
  if idx_arr.elt.kind not in "iu":
    raise el.error(TypeInferenceError, f"scatter_reduce() idx must be integer, got {idx_arr.elt}")
  val_arr = _arr(el, values)
  if val_arr.rank != 1:
    raise el.error(TypeInferenceError, "scatter_reduce() expects 1-d idx and values arrays")
  el.check(
    cmp("eq", idx_arr.shape[0], val_arr.shape[0]), "ValueError", "scatter_reduce() idx and values lengths differ"
  )
  where_arr = _arr(el, where) if where is not None else None
  if where_arr is not None:
    if where_arr.rank != 1:
      raise el.error(TypeInferenceError, "scatter_reduce() where mask must be 1-d")
    el.check(
      cmp("eq", idx_arr.shape[0], where_arr.shape[0]), "ValueError", "scatter_reduce() idx and where lengths differ"
    )

  init_expr = None if init is None else el.as_scalar(init, "init")
  acc_type = val_arr.elt.strong if init_expr is None else join(val_arr.elt, init_expr.type).strong

  # Stabilize accumulator type via fixed-point trial evaluation
  el.loop_depth += 1
  try:
    for _ in range(6):
      ta, tb = Var("acc", acc_type), Var("val", val_arr.elt.strong)
      with el.trial():
        tr = el.call(f, [ta, tb])
        if not isinstance(tr, Expr):
          raise el.error(
            TypeInferenceError,
            f"scatter_reduce() combiner must return a scalar when given scalars, got {describe(tr)}",
          )
        r_type = tr.type.strong
      new_t = join(acc_type, r_type).strong
      if new_t is acc_type:
        break
      acc_type = new_t
    else:
      raise el.error(TypeInferenceError, "scatter_reduce() combiner result type does not stabilise")
  finally:
    el.loop_depth -= 1

  a, b = Var("acc", acc_type), Var("val", acc_type)
  combine_block: list = []
  with el.in_block(combine_block, loop=True):
    combined = cast(el.as_scalar(el.call(f, [a, b]), "scatter combiner result"), acc_type)

  laws = analyze_combiner_ir(combine_block, [a], [b], [combined])
  law = laws[0] if len(laws) == 1 else None
  assoc = bool(law is not None and law.associative)
  comm = bool(law is not None and law.commutative)
  canon_op = law.canonical_op if (law is not None and assoc and comm) else None
  pure_combine = all(isinstance(st, (ir.Assign, ir.If, ir.Comment)) for st in ir.walk_stmts(combine_block))

  # Hardware-dispatch optimization: when the user's callable is algebraically identical to a native op
  if canon_op in _SCATTER_NATIVE_OPS and pure_combine:
    if canon_op not in ("add", "mul", "min", "max") or acc_type.kind != "b":
      return _emit_scatter_reduce(
        el,
        size,
        idx_arr,
        val_arr,
        acc_type,
        op=canon_op,
        where=where_arr,
        init=init_expr,
        associative=True,
        commutative=True,
      )

  proven_id_raw = (
    law.identity[0] if (law is not None and assoc and comm and law.identity and len(law.identity) == 1) else None
  )
  proven_id = _const_from_inferred_identity(proven_id_raw, acc_type)

  if init_expr is not None:
    buf_init = cast(init_expr, acc_type)
  elif proven_id is not None:
    buf_init = proven_id
  else:
    raise el.error(
      StaticValueError,
      "scatter_reduce() could not infer an identity for this combiner; please pass an explicit init= value",
    )

  fold = ir.Fold(
    result=Var("sc_res", acc_type),
    value=Const(0, acc_type),
    a=a,
    b=b,
    combine=combine_block,
    combined=combined,
    init=proven_id,
    op="structured" if assoc else None,
  )
  return _emit_scatter_reduce(
    el,
    size,
    idx_arr,
    val_arr,
    acc_type,
    op="fold",
    where=where_arr,
    init=buf_init,
    fold=fold,
    associative=assoc,
    commutative=comm,
  )


class _ScatterReduceFunction(LibFunction):
  def __call__(self, *args, **kwargs):
    # Support 2-arg Python generator/iterable form outside @par.jit (for scatter / iscatter aliases):
    # par.scatter(n, ((idx[i], vals[i]) for i in range(N) if ...))
    if len(args) == 2 and "values" not in kwargs and not isinstance(args[1], np.ndarray):
      n = int(args[0])
      if n < 0:
        raise ValueError("scatter_reduce() length must not be negative")
      pairs = list(args[1])
      if not pairs:
        return np.zeros(n, dtype=np.float64)
      ks = np.asarray([p[0] for p in pairs], dtype=np.int64)
      vs = np.asarray([p[1] for p in pairs])
      return super().__call__(n, ks, vs, **kwargs)
    return super().__call__(*args, **kwargs)


scatter_reduce = _ScatterReduceFunction("scatter_reduce", _scatter_reduce_entry)
"""Generalized scatter-reduce ``out[idx[i]] = op(out[idx[i]], values[i])`` supporting shorthand ops and arbitrary user-defined callables."""


class FixedList:
  """Python fallback for ``par.fixed_list(capacity, dtype)`` when executed outside ``@par.jit``."""

  __slots__ = ("_data", "_cap", "_dtype")

  def __init__(self, capacity: int, dtype=np.float32):
    if capacity < 1:
      raise ValueError("fixed_list() capacity must be >= 1")
    self._cap = int(capacity)
    self._dtype = np.dtype(dtype)
    self._data: list = []

  def append(self, value) -> None:
    if len(self._data) >= self._cap:
      raise IndexError(f"fixed_list capacity {self._cap} exceeded")
    self._data.append(self._dtype.type(value))

  def pop(self):
    if not self._data:
      raise IndexError("pop from empty fixed_list")
    return self._data.pop()

  def clear(self) -> None:
    self._data.clear()

  def __len__(self) -> int:
    return len(self._data)

  def __getitem__(self, i: int):
    return self._data[i]

  def __setitem__(self, i: int, value) -> None:
    self._data[i] = self._dtype.type(value)

  def __iter__(self):
    return iter(self._data)

  def __array__(self, dtype=None):
    return np.asarray(self._data, dtype=dtype or self._dtype)


class _FixedListFunction(LibFunction):
  def __call__(self, capacity: int, dtype=np.float32):
    return FixedList(capacity, dtype)


def _fixed_list_entry(el, capacity, dtype=np.float32):
  """Create a fixed-capacity thread-local list/stack backed by a stack-allocated
  buffer (zero heap ``malloc`` — native on CPU, CUDA, and Metal).

  Supports ``.append(v)``, ``.pop()``, ``.clear()``, ``len(fl)``, ``fl[i]``,
  ``fl[i] = v``, and ``for x in fl:`` inside ``@par.jit``, ``par.parfor``, and
  ``par.map`` kernels."""
  from ..ndtypes import BufType
  from ..syntax.ir import Alloc, Assign
  from ..syntax.values import FixedListVal

  cap = capacity if isinstance(capacity, int) else el.static_int(capacity, "fixed_list capacity")
  if cap < 1:
    raise el.error(StaticValueError, "fixed_list() capacity must be >= 1")
  elt = el.as_dtype(dtype, "dtype").strong
  buf = Var("fl_buf", BufType(elt))
  length = Var("fl_len", I)
  el.mutables.add(length.uid)
  el.nonneg.add(length.uid)
  el.emit(Alloc(buf, Const(cap, I), zero=False, stack=True))
  el.emit(Assign(length, ZERO))
  return FixedListVal(buf, length, cap, elt)


fixed_list = _FixedListFunction("fixed_list", _fixed_list_entry)
"""Create a fixed-capacity stack-allocated scratch list (zero ``malloc``) usable inside CPU, CUDA, and Metal parallel loops."""


def _bool():
  from ..ndtypes import Bool

  return Bool


# ---------------------------------------------------------------------------
# grad: the adverb that turns a function into its derivative
# ---------------------------------------------------------------------------


@libfunction("gradient")
def _gradient(el, f, *args, argnum=0, **kwargs):
  from ..ssa import frontend_ad

  return frontend_ad.differentiate(el, f, argnum, list(args), kwargs, False, "grad")


@libfunction("value_and_gradient")
def _value_and_gradient(el, f, *args, argnum=0, **kwargs):
  from ..ssa import frontend_ad

  return frontend_ad.differentiate(el, f, argnum, list(args), kwargs, True, "value_and_grad")


class Gradient:
  """What :func:`grad` returns: call it like the function it differentiates."""

  def __init__(self, fn, argnum, impl: LibFunction):
    if not callable(fn):
      raise TypeError(f"{impl.__name__.replace('ient', '')} expects a function, got {type(fn).__name__}")
    nums = argnum if isinstance(argnum, tuple) else (argnum,)
    if not nums or not all(
      (isinstance(k, int) and not isinstance(k, bool) and k >= 0) or (isinstance(k, str) and bool(k)) for k in nums
    ):
      raise TypeError("argnum / wrt must be a non-negative integer, parameter name, or a tuple of them")
    self.fn = fn
    self.argnum = argnum
    self.impl = impl
    self.__name__ = getattr(fn, "__name__", "function")
    self.__doc__ = getattr(fn, "__doc__", None)

  def __repr__(self) -> str:
    return f"<parakeet {self.impl.__name__} of {self.__name__}>"

  def __call__(self, *args, **kwargs):
    from ..api import call_staged

    return call_staged(self.impl, (self.fn, *args), {**kwargs, "argnum": self.argnum})

  def __parakeet_value__(self, el):
    from ..syntax.values import Partial

    return Partial(self.impl, (el.lift(self.fn),), {"argnum": el.lift(self.argnum)})


def grad(f, argnum=0, *, wrt=None):
  """The gradient of the scalar-valued function ``f`` with respect to ``argnum`` / ``wrt``.

  ``argnum`` (or its keyword alias ``wrt``) may be a positional index (``0``),
  a parameter name (``"w"``), or a tuple of indices/names (``(0, 1)``,
  ``("w", "b")``). Works inside compiled code and from plain Python, including
  when calling the gradient function with keyword arguments."""
  spec = argnum if wrt is None else wrt
  return Gradient(f, spec, _gradient)


def value_and_grad(f, argnum=0, *, wrt=None):
  """Like :func:`grad`, but the new function returns ``(f(*args), gradient)``."""
  spec = argnum if wrt is None else wrt
  return Gradient(f, spec, _value_and_gradient)


@core.register(grad)
def _grad_staged(el, f, argnum=0, *, wrt=None):
  from ..syntax.values import Partial

  spec = argnum if wrt is None else wrt
  return Partial(_gradient, (f,), {"argnum": spec})


@core.register(value_and_grad)
def _value_and_grad_staged(el, f, argnum=0, *, wrt=None):
  from ..syntax.values import Partial

  spec = argnum if wrt is None else wrt
  return Partial(_value_and_gradient, (f,), {"argnum": spec})


def _make_minmax(name: str, ufunc, np_reduce, np_binary):
  """Build polymorphic ``dsl.min`` / ``dsl.max`` supporting both binary ``f(a, b)``
  (including ``combine=dsl.min`` / ``reduce(dsl.min, x)``) and array reduction
  ``f(x, axis=..., keepdims=...)``."""

  def impl(el, x, y=None, *, axis=None, keepdims=False):
    if y is not None:
      return core.call_ufunc(el, ufunc, x, y)
    return core.FUNCTIONS[np_reduce](el, x, axis=axis, keepdims=keepdims)

  class _MinMaxOp(LibFunction):
    def __call__(self, x, y=None, *, axis=None, keepdims=False):
      if y is not None:
        return np_binary(x, y)
      return np_reduce(x, axis=axis, keepdims=keepdims)

  return _MinMaxOp(
    name, impl, doc=f"Elementwise binary ``{name}(a, b)`` or array reduction ``{name}(x, axis=..., keepdims=...)``."
  )


import numpy as _np_adverbs  # noqa: E402

_DSL_MIN = _make_minmax("min", prims.minimum, _np_adverbs.min, _np_adverbs.minimum)
_DSL_MAX = _make_minmax("max", prims.maximum, _np_adverbs.max, _np_adverbs.maximum)


def _popcount_u64(el, x: Expr) -> Expr:
  """Exact 64-bit hardware popcount (lowers to __builtin_popcountll / __popcll / Metal popcount / PTX popc.b64)."""
  from ..ndtypes import Int32, UInt64

  return cast(ops.prim("popcount", (cast(x, UInt64),), Int32), UInt64)


def _topk_sentinel(elt, largest: bool) -> Const:
  import numpy as np

  if elt.kind == "f":
    return Const(float("-inf") if largest else float("inf"), elt)
  if elt.kind == "b":
    return Const(False if largest else True, elt)
  info = np.iinfo(elt.strong.name)
  return Const(int(info.min if largest else info.max), elt)


@libfunction("topk_fold")
def topk_fold(el, k, scores, *, axis=-1, largest=True):
  """Exact ordered tie-breaking top-``k`` reduction using the associative top-``k`` monoid.

  Returns ``(values, indices)`` sorted by ``(val, index)`` with first-index tie
  breaking matching ``np.argsort(..., kind="stable")`` (ascending for
  ``largest=False``, descending for ``largest=True``; NaNs always sort last).
  When ``k`` exceeds the lane length, unfilled slots have ``index == -1``.
  On 2D pairwise score expressions, tiles automatically with zero ``O(N * M)``
  intermediate allocation on CPU, CUDA, and Metal.
  """
  from ..syntax import ir

  k_int = el.static_int(k, "k")
  if k_int < 0 or k_int > MAX_FOLD_CARRIES // 2:
    raise el.error(
      StaticValueError,
      f"topk_fold() requires 0 <= k <= {MAX_FOLD_CARRIES // 2}, got {k_int}",
    )
  largest_b = largest if isinstance(largest, bool) else el.static_bool(largest, "largest")
  arr = el.as_array(_arrayish(el, scores))
  if arr.rank == 0:
    raise el.error(TypeInferenceError, "topk_fold() needs an array with at least one dimension")
  ax = norm_axis(el, axis, arr.rank)
  elt = arr.elt.strong

  if getattr(el, "_ssa_ad_ctx", None) is not None and elt.kind == "f" and k_int > 0:
    from ..ssa import frontend_ad as _fad

    arr_c = el.as_concrete(arr) if arr.buf is None and arr.cost > CHEAP_COST else arr
    idxs = _fad.trace_non_diff_call(
      el,
      "topk_indices",
      [arr_c],
      lambda ba: el.as_concrete(topk_fold.impl(el, k_int, ba, axis=ax, largest=largest_b)[1]),
    )
    sent_v = _topk_sentinel(elt, largest_b)
    el.consume(arr_c)
    el.consume(idxs)

    def _gather_at(coord):
      raw_k = cast(el.tmp(el.elem(idxs, coord), "tk"), I)
      valid = cmp("ge", raw_k, ZERO)
      safe_k = ops.select(valid, raw_k, ZERO)
      src_c = tuple(coord[:ax]) + (safe_k,) + tuple(coord[ax + 1 :])
      return ops.select(valid, el.elem(arr_c, src_c), sent_v)

    vals = el.materialize(el.delayed(elt, idxs.shape, _gather_at, cost=2), "topk_v")
    return (vals, idxs)

  if k_int == 0:
    out_shape = arr.shape[:ax] + (ZERO,) + arr.shape[ax + 1 :]
    return el.alloc_array(elt, out_shape, label="topk_v"), el.alloc_array(I, out_shape, label="topk_i")

  sent_v = _topk_sentinel(elt, largest_b)
  neg1 = Const(-1, I)

  def better(va: Expr, ia: Expr, vb: Expr, ib: Expr) -> Expr:
    a_val = cmp("ge", ia, ZERO)
    b_val = cmp("ge", ib, ZERO)
    if elt.kind == "f":
      a_nan = cmp("ne", va, va)
      b_nan = cmp("ne", vb, vb)
      v_win = cmp("gt" if largest_b else "lt", va, vb)
      tie = ops.land(cmp("eq", va, vb), cmp("lt", ia, ib))
      nan_tie = ops.land(a_nan, ops.land(b_nan, cmp("lt", ia, ib)))
      both = ops.lor(ops.land(ops.lnot(a_nan), ops.lor(b_nan, ops.lor(v_win, tie))), nan_tie)
    else:
      v_win = cmp("gt" if largest_b else "lt", va, vb)
      tie = ops.land(cmp("eq", va, vb), cmp("lt", ia, ib))
      both = ops.lor(v_win, tie)
    return ops.land(a_val, ops.lor(ops.lnot(b_val), both))

  def lift(val, idx):
    v0 = cast(el.as_scalar(val, "topk element"), elt)
    vs = [v0] + [sent_v] * (k_int - 1)
    ix = [cast(idx, I)] + [neg1] * (k_int - 1)
    return (_packed_const_array(el, elt, (k_int,), vs), _packed_const_array(el, I, (k_int,), ix))

  def merge(left, right):
    lv_arr, li_arr = left
    rv_arr, ri_arr = right
    lv = [el.elem(lv_arr, (Const(t, I),)) for t in range(k_int)]
    li = [el.elem(li_arr, (Const(t, I),)) for t in range(k_int)]
    rv = [el.elem(rv_arr, (Const(t, I),)) for t in range(k_int)]
    ri = [el.elem(ri_arr, (Const(t, I),)) for t in range(k_int)]
    out_v: list[Expr] = []
    out_i: list[Expr] = []
    pa: Expr = ZERO
    for t in range(k_int):
      if t == 0:
        av, ai, bv, bi = lv[0], li[0], rv[0], ri[0]
      else:
        pb = el.tmp(ops.isub(Const(t, I), pa), "pb")
        av = el.tmp(_select_tree(lv[: t + 1], pa, 0, t + 1), "av")
        ai = el.tmp(_select_tree(li[: t + 1], pa, 0, t + 1), "ai")
        bv = el.tmp(_select_tree(rv[: t + 1], pb, 0, t + 1), "bv")
        bi = el.tmp(_select_tree(ri[: t + 1], pb, 0, t + 1), "bi")
      take_a = el.tmp(better(av, ai, bv, bi), "ta")
      out_v.append(el.tmp(ops.select(take_a, av, bv), "mv"))
      out_i.append(el.tmp(ops.select(take_a, ai, bi), "mi"))
      if t + 1 < k_int:
        pa = el.tmp(ops.select(take_a, ops.iadd(pa, ops.ONE), pa), "pa")
    return (_packed_const_array(el, elt, (k_int,), out_v), _packed_const_array(el, I, (k_int,), out_i))

  init_state = (
    _packed_const_array(el, elt, (k_int,), [sent_v] * k_int),
    _packed_const_array(el, I, (k_int,), [neg1] * k_int),
  )

  # Build top-k directly via _fold_impl (host IR builders, works for 1D and ND, triggers pairwise_fold on 2D!)
  if arr.rank == 1:
    res = _fold_impl(el, lift, merge, arr, init=init_state, axis=0, indexed=True, _proven_op="topk")
    # Materialize delayed 1D outputs cleanly
    out_v = el.alloc_array(elt, (Const(k_int, I),), label="topk_v")
    out_i = el.alloc_array(I, (Const(k_int, I),), label="topk_i")
    for t in range(k_int):
      el.emit(ir.Store(out_v.buf, Const(t, I), el.elem(res[0], (Const(t, I),))))
      el.emit(ir.Store(out_i.buf, Const(t, I), el.elem(res[1], (Const(t, I),))))
    el.record_store(out_v)
    el.record_store(out_i)
    return (out_v, out_i)

  vals, idxs = _fold_impl(
    el,
    lift,
    merge,
    arr,
    init=init_state,
    axis=ax,
    indexed=True,
    emit_cb=lambda st: st,
    _proven_op="topk",
  )
  # Move the trailing k-axis back to `ax` if ax != arr.rank - 1
  if ax != arr.rank - 1:
    perm = tuple(range(ax)) + (arr.rank - 1,) + tuple(range(ax, arr.rank - 1))
    vals = el.transpose(vals, perm)
    idxs = el.transpose(idxs, perm)
  return (vals, idxs)


@libfunction("topk")
def topk(el, scores, k, *, axis=-1, largest=True):
  """Alias for :func:`topk_fold` with ``(scores, k)`` argument order."""
  return topk_fold.impl(el, k, scores, axis=axis, largest=largest)


@libfunction("tanimoto_topk")
def tanimoto_topk(el, queries, refs, k):
  """Exact top-``k`` Tanimoto similarity search over packed ``uint64`` bit-fingerprints.

  ``queries`` has shape ``(N, W)`` and ``refs`` has shape ``(M, W)`` (e.g., ``W = 32``
  for 2048-bit Morgan fingerprints). Precomputes per-fingerprint popcounts in
  ``O((N + M) * W)`` and streams pairwise ``popcount(q & r) / (pop_q + pop_r - inter)``
  directly into the associative top-``k`` monoid with zero ``O(N * M)`` allocation.
  Returns ``(similarities: float32[N, k], indices: int64[N, k])``.
  """
  from ..ndtypes import Float32, ScalarType, UInt64
  from ..syntax import ir

  q = _prepare(el, el.as_array(_arrayish(el, queries)))
  r = _prepare(el, el.as_array(_arrayish(el, refs)))
  if q.rank != 2 or r.rank != 2:
    raise el.error(TypeInferenceError, "tanimoto_topk() expects 2D fingerprint arrays (N, W) and (M, W)")
  if q.elt.kind not in "iu" or r.elt.kind not in "iu":
    raise el.error(TypeInferenceError, "tanimoto_topk() expects integer/uint64 bit-packed fingerprints")
  nq, wq = q.shape
  nr, wr = r.shape
  if not el.dim_equal(wq, wr):
    el.check(cmp("eq", wq, wr), "ValueError", "fingerprint word widths do not match ({0} vs {1})", wq, wr)

  def _as_u64_bits(e):
    """Zero-extend sub-64-bit signed words through their same-width unsigned type before widening to UInt64."""
    if e.type.kind == "i" and e.type.bits < 64:
      return cast(cast(e, ScalarType(f"uint{e.type.bits}")), UInt64)
    return cast(e, UInt64)

  def _row_popcounts(mat, nrows):
    out = el.alloc_array(UInt64, (nrows,), label="pop")

    def row_body(idx):
      i = idx[0]
      w = ir.Var("w", I)
      body: list = []
      sc = el.new_scope("loop")
      with el.in_block(body, sc, loop=True):
        cnt = _popcount_u64(el, _as_u64_bits(el.elem(mat, (i, w))))
      res = ir.Var("pop_sum", UInt64)
      a, b = ir.Var("pa", UInt64), ir.Var("pb", UInt64)
      f = ir.Fold(res, cnt, a, b, [], ops.prim("add", (a, b), UInt64), init=Const(0, UInt64), op="add")
      el.emit(ir.IndexReduce((wq,), (w,), body, [f], sc, el.scope, False, el.loc()))
      el.emit(ir.Store(out.buf, i, res))

    el.index_map((nrows,), row_body, ordered=False)
    el.record_store(out)
    return out

  pop_q = _row_popcounts(q, nq)
  pop_r = _row_popcounts(r, nr)

  # Build delayed pairwise Tanimoto matrix so _fold_impl materializes it as a sibling
  # inside `nonempty` -> fusion.py + pairwise_fold.py eliminate the O(N*M) allocation!
  def pair_elem(idx):
    i, j = idx
    w = ir.Var("w", I)
    body: list = []
    sc = el.new_scope("loop")
    with el.in_block(body, sc, loop=True):
      qv = _as_u64_bits(el.elem(q, (i, w)))
      rv = _as_u64_bits(el.elem(r, (j, w)))
      inter_w = _popcount_u64(el, ops.prim("bitand", (qv, rv), UInt64))
    inter = ir.Var("inter", UInt64)
    a, b = ir.Var("ia", UInt64), ir.Var("ib", UInt64)
    f = ir.Fold(inter, inter_w, a, b, [], ops.prim("add", (a, b), UInt64), init=Const(0, UInt64), op="add")
    el.emit(ir.IndexReduce((wq,), (w,), body, [f], sc, el.scope, False, el.loc()))
    pq = el.elem(pop_q, (i,))
    pr = el.elem(pop_r, (j,))
    union = el.tmp(ops.prim("sub", (ops.prim("add", (pq, pr), UInt64), inter), UInt64), "union")
    return ops.select(
      cmp("gt", union, Const(0, UInt64)),
      ops.prim("div", (cast(inter, Float32), cast(union, Float32)), Float32),
      Const(0.0, Float32),
    )

  scores = el.delayed(
    Float32,
    (nq, nr),
    pair_elem,
    roots=el.union_roots(
      el.union_roots(el.get_roots(q), el.get_roots(r)), el.union_roots(el.get_roots(pop_q), el.get_roots(pop_r))
    ),
    cost=CHEAP_COST + 1,
  )
  return topk_fold.impl(el, k, scores, axis=1, largest=True)


@libfunction("ipa_attention")
def ipa_attention(el, q, k, v, coords_q, coords_k, gamma, *, scale=None, bias=None):
  """3D distance-biased Invariant Point Attention (AlphaFold2/3 IPA / SE(3) attention).

  Computes ``softmax((Q @ K^T) * scale - gamma * ||coords_q[i] - coords_k[j]||^2 [+ bias]) @ V``
  in a single Law 1 SRAM-tiled monoidal pass with zero ``O(N^2)`` allocation, and
  differentiates via Law 2 ``D_i``-recomputed backward w.r.t. ``(q, k, v, coords_q, coords_k, bias)``.
  """
  from .spatial_lib import emit_ipa_attention

  q_a = el.as_array(_arrayish(el, q))
  k_a = el.as_array(_arrayish(el, k))
  v_a = el.as_array(_arrayish(el, v))
  xq_a = el.as_array(_arrayish(el, coords_q))
  xk_a = el.as_array(_arrayish(el, coords_k))
  b_a = None if bias is None else el.as_array(_arrayish(el, bias))
  g_e = el.as_scalar(gamma, "gamma")
  sc_e = None if scale is None else el.as_scalar(scale, "scale")
  return emit_ipa_attention(el, q_a, k_a, v_a, xq_a, xk_a, g_e, scale=sc_e, bias=b_a)


@libfunction("stop_gradient")
def stop_gradient(el, x):
  """Zero-copy gradient barrier: returns ``x`` with zero derivative under ``grad``."""
  from ..ssa.frontend_ad import stop_gradient_val

  return stop_gradient_val(el, x)


@libfunction("custom_vjp_call")
def _custom_vjp_staged(el, fn, fwd, bwd, *args, **kwargs):
  from ..ssa.frontend_ad import custom_vjp_call

  return custom_vjp_call(el, fn, fwd, bwd, list(args), kwargs)


class CustomVJP:
  """Function with a user-defined reverse-mode VJP rule (``@par.custom_vjp``).

  Register forward and backward rules via ``.defvjp(fwd, bwd)``, where:
  * ``fwd(*args) -> (output, residuals)``
  * ``bwd(residuals, g_output) -> cotangent_or_tuple``
  """

  def __init__(self, fn):
    if not callable(fn):
      raise TypeError(f"custom_vjp expects a callable, got {type(fn).__name__}")
    self.fn = fn
    self.fwd = None
    self.bwd = None
    self.__name__ = getattr(fn, "__name__", "custom_vjp_fn")
    self.__doc__ = getattr(fn, "__doc__", None)

  def defvjp(self, fwd, bwd):
    if not callable(fwd) or not callable(bwd):
      raise TypeError("defvjp(fwd, bwd) expects two callables")
    self.fwd = fwd
    self.bwd = bwd
    return self

  def __repr__(self) -> str:
    return f"<parakeet custom_vjp {self.__name__}>"

  def __call__(self, *args, **kwargs):
    return self.fn(*args, **kwargs)

  def __parakeet_value__(self, el):
    from ..syntax.values import Partial

    return Partial(_custom_vjp_staged, (el.lift(self.fn), el.lift(self.fwd), el.lift(self.bwd)), {})


def custom_vjp(fn):
  """Decorate ``fn`` so it can register a custom reverse-mode VJP with ``.defvjp(fwd, bwd)``."""
  return CustomVJP(fn)


@libfunction("checkpoint_call")
def _checkpoint_staged(el, fn, *args, **kwargs):
  from ..ssa.frontend_ad import checkpoint_call

  return checkpoint_call(el, fn, list(args), kwargs)


class Checkpointed:
  """Rematerialized function wrapper returned by :func:`checkpoint`."""

  def __init__(self, fn):
    if not callable(fn):
      raise TypeError(f"checkpoint expects a callable, got {type(fn).__name__}")
    self.fn = fn
    self.__name__ = getattr(fn, "__name__", "checkpointed")
    self.__doc__ = getattr(fn, "__doc__", None)

  def __repr__(self) -> str:
    return f"<parakeet checkpoint {self.__name__}>"

  def __call__(self, *args, **kwargs):
    return self.fn(*args, **kwargs)

  def __parakeet_value__(self, el):
    from ..syntax.values import Partial

    return Partial(_checkpoint_staged, (el.lift(self.fn),), {})


def checkpoint(fn):
  """Drop forward intermediates of ``fn`` and recompute them during ``grad``."""
  return Checkpointed(fn)


@core.register(checkpoint)
def _checkpoint_inline(el, fn):
  from ..syntax.values import Partial

  return Partial(_checkpoint_staged, (fn,), {})


# ---------------------------------------------------------------------------
# Forward-mode JVP, @custom_jvp, linearize, general VJP, HVP, Jacobians
# ---------------------------------------------------------------------------


@libfunction("jvp_apply")
def _jvp_staged(el, fn, primals, tangents):
  from ..ssa import frontend_ad

  return frontend_ad.jvp_call(el, fn, primals, tangents, "jvp")


def jvp(fn, primals, tangents):
  """Forward-mode Jacobian-vector product: returns ``(fn(*primals), d_fn)``.

  ``primals`` and ``tangents`` are tuples of arguments matching ``fn`` (or single
  values for unary functions). Works from plain Python and inside ``@par.jit``
  or other AD transforms with zero tape and ``O(1)`` extra memory.
  """
  from ..api import call_staged

  p = primals if isinstance(primals, tuple) else tuple(primals) if isinstance(primals, list) else (primals,)
  t = tangents if isinstance(tangents, tuple) else tuple(tangents) if isinstance(tangents, list) else (tangents,)
  return call_staged(_jvp_staged, (fn, p, t), {})


@core.register(jvp)
def _jvp_inline(el, fn, primals, tangents):
  from ..ssa import frontend_ad

  return frontend_ad.jvp_call(el, fn, primals, tangents, "jvp")


@libfunction("custom_jvp_call")
def _custom_jvp_staged(el, fn, jvp_rule, *args, **kwargs):
  from ..ssa.frontend_ad import custom_jvp_call

  return custom_jvp_call(el, fn, jvp_rule, list(args), kwargs)


class CustomJVP:
  """Function with a user-defined forward-mode JVP rule (``@par.custom_jvp``).

  Register a tangent rule via ``.defjvp(jvp_rule)``, where:
  * ``jvp_rule(primals, tangents) -> (primal_out, tangent_out)``
  """

  def __init__(self, fn):
    if not callable(fn):
      raise TypeError(f"custom_jvp expects a callable, got {type(fn).__name__}")
    self.fn = fn
    self.jvp_rule = None
    self.__name__ = getattr(fn, "__name__", "custom_jvp_fn")
    self.__doc__ = getattr(fn, "__doc__", None)

  def defjvp(self, jvp_rule):
    if not callable(jvp_rule):
      raise TypeError("defjvp(jvp_rule) expects a callable")
    self.jvp_rule = jvp_rule
    return self

  def __repr__(self) -> str:
    return f"<parakeet custom_jvp {self.__name__}>"

  def __call__(self, *args, **kwargs):
    return self.fn(*args, **kwargs)

  def __parakeet_value__(self, el):
    from ..syntax.values import Partial

    return Partial(_custom_jvp_staged, (el.lift(self.fn), el.lift(self.jvp_rule)), {})


# Registries for clean Pythonic custom AD rules:
#   CUSTOM_JVP_RULES[raw_fn] = (jvp_rule, flat_args)
#   CUSTOM_VJP_RULES[raw_fn] = (fwd_or_vjp, bwd_or_None)
CUSTOM_JVP_RULES: dict = {}
CUSTOM_VJP_RULES: dict = {}


def _unwrap_ad_target(target):
  return getattr(target, "__parakeet_fn__", target)


def register_custom_jvp(target, jvp_rule, *, flat_args: bool = True):
  """Register a custom forward-mode JVP rule for ``target``."""
  if not callable(jvp_rule):
    raise TypeError(f"jvp rule must be callable, got {type(jvp_rule).__name__}")
  CUSTOM_JVP_RULES[_unwrap_ad_target(target)] = (jvp_rule, flat_args)
  return target


def register_custom_vjp(target, vjp_rule):
  """Register a custom reverse-mode VJP rule for ``target``.

  ``vjp_rule`` may be either:
  * a single callable ``vjp_rule(*args) -> (output, pullback)`` where
    ``pullback(g_output)`` returns the input cotangent(s), or
  * a 2-tuple ``(fwd, bwd)`` where ``fwd(*args) -> (output, residuals)`` and
    ``bwd(residuals, g_output)`` returns the input cotangent(s).
  """
  if isinstance(vjp_rule, tuple):
    if len(vjp_rule) != 2 or not callable(vjp_rule[0]) or not callable(vjp_rule[1]):
      raise TypeError("vjp=(fwd, bwd) expects a 2-tuple of callables")
    CUSTOM_VJP_RULES[_unwrap_ad_target(target)] = (vjp_rule[0], vjp_rule[1])
  elif callable(vjp_rule):
    CUSTOM_VJP_RULES[_unwrap_ad_target(target)] = (vjp_rule, None)
  else:
    raise TypeError(f"vjp rule must be callable or a (fwd, bwd) tuple, got {type(vjp_rule).__name__}")
  return target


def jvp_for(target):
  """Decorator registering a forward-mode JVP rule ``(*primals, *tangents) -> (y, dy)`` for ``target``."""

  def deco(rule):
    register_custom_jvp(target, rule, flat_args=True)
    return rule

  return deco


def vjp_for(target):
  """Decorator registering a reverse-mode VJP rule ``(*args) -> (y, pullback)`` for ``target``."""

  def deco(rule):
    register_custom_vjp(target, rule)
    return rule

  return deco


def custom_jvp(fn):
  """Decorate ``fn`` so it can register a custom forward-mode JVP with ``.defjvp(rule)``."""
  return CustomJVP(fn)


@libfunction("vjp_apply")
def _vjp_apply_staged(el, fn, primals, cotangent):
  from ..ssa import frontend_ad

  return frontend_ad.vjp_apply(el, fn, primals, cotangent, "vjp")


def vjp(fn, *primals):
  """General non-scalar reverse-mode AD: returns ``(primal_out, vjp_fn)``.

  ``vjp_fn(cotangent)`` returns a tuple of input cotangents matching ``primals``
  for arbitrary scalar, array, tuple, record, or ``RaggedArray`` outputs.
  """
  from ..api import call_staged
  from ..api import jit as _jit

  primal_out = _jit(fn)(*primals)

  def pull(cotangent):
    _, grads = call_staged(_vjp_apply_staged, (fn, primals, cotangent), {})
    return grads

  return primal_out, pull


def linearize(fn, *primals):
  """Linearize ``fn`` at ``primals``: returns ``(primal_out, lin_fn)`` where
  ``lin_fn(*tangents)`` computes the directional derivative ``JVP(fn, primals, tangents)``."""
  from ..api import call_staged
  from ..api import jit as _jit

  primal_out = _jit(fn)(*primals)

  def lin_fn(*tangents):
    _, dout = call_staged(_jvp_staged, (fn, primals, tangents), {})
    return dout

  return primal_out, lin_fn


@libfunction("linear_transpose_apply")
def _linear_transpose_staged(el, linear_fn, example_inputs, cotangent):
  from ..transforms.transpose import linear_transpose_apply

  return linear_transpose_apply(el, linear_fn, example_inputs, cotangent, "linear_transpose")


def linear_transpose(linear_fn, *example_inputs):
  """Return ``transpose_fn(cotangent)`` computing ``L^T(cotangent)`` for a linear function ``L``."""
  from ..api import call_staged

  def transpose_fn(cotangent):
    return call_staged(_linear_transpose_staged, (linear_fn, example_inputs, cotangent), {})

  return transpose_fn


@libfunction("hvp_apply")
def _hvp_staged(el, fn, primals, tangents, argnum=None):
  from ..ssa import frontend_ad

  return frontend_ad.hvp_call(el, fn, primals, tangents, argnum=argnum, what="hvp")


def hvp(fn, primals, tangents, argnum=None):
  """Exact Hessian-vector product ``H(fn)(primals) @ tangents`` via forward-over-reverse AD.

  Runs in ~2x reverse-mode cost with zero ``O(N^2)`` Hessian allocation.
  """
  from ..api import call_staged

  p = tuple(primals) if isinstance(primals, list) else primals
  t = tuple(tangents) if isinstance(tangents, list) else tangents
  return call_staged(_hvp_staged, (fn, p, t), {"argnum": argnum})


@core.register(hvp)
def _hvp_inline(el, fn, primals, tangents, argnum=None):
  from ..ssa import frontend_ad

  return frontend_ad.hvp_call(el, fn, primals, tangents, argnum=argnum, what="hvp")


@libfunction("jacfwd_apply")
def _jacfwd_staged(el, fn, *args, argnum=0, **kwargs):
  from ..ssa.frontend_ad import jacfwd_call

  return jacfwd_call(el, fn, argnum, list(args), kwargs, "jacfwd")


@libfunction("jacrev_apply")
def _jacrev_staged(el, fn, *args, argnum=0, **kwargs):
  from ..ssa.frontend_ad import jacrev_call

  return jacrev_call(el, fn, argnum, list(args), kwargs, "jacrev")


@libfunction("hessian_apply")
def _hessian_staged(el, fn, *args, argnum=0, **kwargs):
  from ..ssa.frontend_ad import hessian_call

  return hessian_call(el, fn, argnum, list(args), kwargs, "hessian")


def jacfwd(fn, argnum=0):
  """Forward-mode Jacobian of ``fn`` with respect to argument ``argnum``."""
  return Gradient(fn, argnum, _jacfwd_staged)


def jacrev(fn, argnum=0):
  """Reverse-mode Jacobian of ``fn`` with respect to argument ``argnum``."""
  return Gradient(fn, argnum, _jacrev_staged)


def hessian(fn, argnum=0):
  """Exact Hessian of scalar-valued ``fn`` via forward-over-reverse AD."""
  return Gradient(fn, argnum, _hessian_staged)


@core.register(jacfwd)
def _jacfwd_inline(el, fn, argnum=0):
  from ..syntax.values import Partial

  return Partial(_jacfwd_staged, (fn,), {"argnum": argnum})


@core.register(jacrev)
def _jacrev_inline(el, fn, argnum=0):
  from ..syntax.values import Partial

  return Partial(_jacrev_staged, (fn,), {"argnum": argnum})


@core.register(hessian)
def _hessian_inline(el, fn, argnum=0):
  from ..syntax.values import Partial

  return Partial(_hessian_staged, (fn,), {"argnum": argnum})


@core.register(builtins.map)
def _builtin_map(el, f, *args):
  return map.impl(el, f, *args, axis=0)


@core.register(builtins.filter)
def _builtin_filter(el, pred, x):
  return filter.impl(el, pred, x)


__all__ = [
    "LibFunction", "map", "each", "allpairs", "outer_map", "reduce", "scan", "imap", "ireduce",
    "parfor", "filter", "filter_reduce", "scatter_add", "scatter_reduce", "scan_axis", "grad", "value_and_grad", "Gradient",
    "topk_fold", "topk", "tanimoto_topk", "ipa_attention", "stop_gradient", "custom_vjp", "CustomVJP",
    "checkpoint", "Checkpointed", "jvp", "custom_jvp", "CustomJVP", "jvp_for", "vjp_for",
    "register_custom_jvp", "register_custom_vjp", "CUSTOM_JVP_RULES", "CUSTOM_VJP_RULES",
    "vjp", "linearize", "linear_transpose",
    "hvp", "jacfwd", "jacrev", "hessian",
]  # fmt: skip
_ = (Const, I)
