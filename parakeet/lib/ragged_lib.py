"""Segmented operators and packed variable-length FlashAttention over :class:`~parakeet.RaggedArray`."""

from __future__ import annotations

import math

import numpy as np

from .. import prims
from ..errors import StaticValueError, TypeInferenceError
from ..ndtypes import Float32, Float64, Int64, join
from ..ragged import RaggedArray
from ..syntax import ops
from ..syntax.ir import Assign, Const, Expr, ForRange, If, Load, Store, Var
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, imax, imin, isub
from ..syntax.records import record_type
from ..syntax.values import ArrayVal, describe
from .adverbs import imap, libfunction

_OP_ALIASES = {
  "add": "add",
  "sum": "add",
  "mul": "mul",
  "prod": "mul",
  "min": "min",
  "max": "max",
  "mean": "mean",
}


def _leading_dim(el, v) -> Expr:
  if isinstance(v, RaggedArray):
    return isub(v.offsets.shape[0], ONE)
  if isinstance(v, ArrayVal):
    return v.shape[0]
  if rec := record_type(v):
    vals = rec.values(v)
    return _leading_dim(el, vals[0]) if vals else ZERO
  raise el.error(TypeInferenceError, f"expected array or RaggedArray, got {describe(v)}")


def check_ragged_offsets(el, offsets: ArrayVal, total_len: Expr | None = None) -> ArrayVal:
  """Validate CSR offsets invariants once when ``bounds_check`` is enabled."""
  if not isinstance(offsets, ArrayVal) or offsets.rank != 1 or offsets.elt.kind not in "iu":
    raise el.error(TypeInferenceError, f"RaggedArray offsets must be a 1D integer array, got {describe(offsets)}")
  offsets = el.as_concrete(offsets)
  n_off = offsets.shape[0]
  if el.options.bounds_check:
    el.check(cmp("ge", n_off, ONE), "ValueError", "RaggedArray offsets must have length >= 1, got {0}", n_off)
    n_seg = el.tmp(isub(n_off, ONE), "nseg")

    # Validate offsets[0] == 0, monotonicity, and offsets[-1] <= total_len inside one
    # parallel IndexMap so GPU-resident offsets never trigger host D2H syncs.
    def _check_all(idx):
      b = idx[0]
      s = el.tmp(cast(el.elem(offsets, (b,)), I), "off_s")
      first_blk: list = []
      with el.in_block(first_blk):
        el.check(cmp("eq", s, ZERO), "ValueError", "RaggedArray offsets[0] must be 0, got {0}", s)
      el.emit(If(cmp("eq", b, ZERO), first_blk, []))
      mono_blk: list = []
      with el.in_block(mono_blk):
        e = el.tmp(cast(el.elem(offsets, (iadd(b, ONE),)), I), "off_e")
        el.check(cmp("le", s, e), "ValueError", "RaggedArray offsets must be non-decreasing ({0} > {1})", s, e)
      el.emit(If(cmp("lt", b, n_seg), mono_blk, []))
      if total_len is not None:
        last_blk: list = []
        with el.in_block(last_blk):
          el.check(
            cmp("le", s, total_len),
            "ValueError",
            "RaggedArray offsets[-1] ({0}) exceeds len(values) ({1})",
            s,
            total_len,
          )
        el.emit(If(cmp("eq", b, n_seg), last_blk, []))

    el.index_map((n_off,), _check_all, ordered=False)
  return offsets


def _require_ragged(el, r, what: str) -> RaggedArray:
  if not isinstance(r, RaggedArray):
    raise el.error(TypeInferenceError, f"{what}() expects a RaggedArray, got {describe(r)}")
  return r


def _resolve_op(el, op, what: str) -> tuple[str | None, object]:
  if isinstance(op, str):
    key = _OP_ALIASES.get(op)
    if key is None:
      raise el.error(StaticValueError, f"{what}(): unknown op {op!r}")
    return key, prims.UFUNCS["add" if key == "mean" else key]
  if isinstance(op, prims.UFunc) and op.name in ("add", "mul", "min", "max"):
    return op.name, op
  return None, op


# ---------------------------------------------------------------------------
# segment_ids
# ---------------------------------------------------------------------------


@libfunction("segment_ids")
def segment_ids(el, offsets, total_len=None):
  """Return a 1D int64 array mapping each flat element index ``k`` to its segment ``b``."""
  if isinstance(offsets, RaggedArray):
    if total_len is None:
      total_len = _leading_dim(el, offsets.values)
    offsets = offsets.offsets
  offsets = el.as_array(offsets, "offsets")
  if total_len is not None:
    total_len = el.as_index(total_len, "total_len")
  offsets = check_ragged_offsets(el, offsets, total_len)
  n_seg = el.tmp(isub(offsets.shape[0], ONE), "nseg")
  if total_len is None:
    total_len = el.tmp(cast(el.elem(offsets, (n_seg,)), I), "total")
  out = el.alloc_array(Int64, (total_len,), zero=False, label="seg_ids")
  el.store_array(out, Const(-1, Int64))

  def fill_seg(idx):
    b = idx[0]
    s = el.tmp(cast(el.elem(offsets, (b,)), I), "s")
    e = el.tmp(cast(el.elem(offsets, (iadd(b, ONE),)), I), "e")
    k = Var("k", I)
    el.nonneg.add(k.uid)
    loop_scope = el.new_scope("loop")
    body: list = []
    with el.in_block(body, loop_scope, loop=True):
      el.emit(Store(out.buf, k, cast(b, Int64)))
    el.emit(ForRange(k, s, e, ONE, body, loop_scope))

  el.index_map((n_seg,), fill_seg, ordered=False)
  return out


def _grouped_rows(values, offsets, weights):
  from_rows = values.shape[0]
  width = weights.shape[2]

  def element(pos):
    row, col = pos
    group = np.searchsorted(offsets, row, side="right") - 1
    return np.dot(values[row], weights[group, :, col])

  return imap(element, (from_rows, width))


def _grouped_rows_bias1d(values, offsets, weights, bias):
  from_rows = values.shape[0]
  width = weights.shape[2]

  def element(pos):
    row, col = pos
    group = np.searchsorted(offsets, row, side="right") - 1
    return np.dot(values[row], weights[group, :, col]) + bias[col]

  return imap(element, (from_rows, width))


def _grouped_rows_bias2d(values, offsets, weights, bias):
  from_rows = values.shape[0]
  width = weights.shape[2]

  def element(pos):
    row, col = pos
    group = np.searchsorted(offsets, row, side="right") - 1
    return np.dot(values[row], weights[group, :, col]) + bias[group, col]

  return imap(element, (from_rows, width))


def _add_grouped_bias(values, offsets, bias):
  from_rows = values.shape[0]
  width = values.shape[1]

  def element(pos):
    row, col = pos
    group = np.searchsorted(offsets, row, side="right") - 1
    return values[row, col] + bias[group, col]

  return imap(element, (from_rows, width))


def _fill_grouped_cpu(out, values, offsets, weights):
  n_groups = offsets.shape[0] - 1
  for g in range(n_groups):
    lo = offsets[g]
    hi = offsets[g + 1]
    if hi > lo:
      out[lo:hi] = values[lo:hi] @ weights[g]
  return out


def _fill_grouped_cpu_bias1d(out, values, offsets, weights, bias):
  n_groups = offsets.shape[0] - 1
  for g in range(n_groups):
    lo = offsets[g]
    hi = offsets[g + 1]
    if hi > lo:
      out[lo:hi] = values[lo:hi] @ weights[g] + bias
  return out


def _fill_grouped_cpu_bias2d(out, values, offsets, weights, bias):
  n_groups = offsets.shape[0] - 1
  for g in range(n_groups):
    lo = offsets[g]
    hi = offsets[g + 1]
    if hi > lo:
      out[lo:hi] = values[lo:hi] @ weights[g] + bias[g]
  return out


def _grouped_rows_cpu_gemm(
  el, values: ArrayVal, offsets: ArrayVal, weights: ArrayVal, bias: ArrayVal | None
) -> ArrayVal:
  """Per-group tiled/BLAS GEMM lowering for 3D ``grouped_matmul`` / ``ragged_matmul`` on CPU."""
  mm_elt = join(values.elt, weights.elt).strong
  out_elt = mm_elt if bias is None else join(mm_elt, bias.elt).strong
  out = el.alloc_array(out_elt, (values.shape[0], weights.shape[2]), zero=False, label="gmm")
  if bias is None:
    return el.call(_fill_grouped_cpu, [out, values, offsets, weights])
  if bias.rank == 1:
    return el.call(_fill_grouped_cpu_bias1d, [out, values, offsets, weights, bias])
  return el.call(_fill_grouped_cpu_bias2d, [out, values, offsets, weights, bias])


def _grouped_matmul_impl(el, batch, weights, bias, name: str):
  from .numpy_lib import matmul

  r = _require_ragged(el, batch, name)
  values = el.as_array(r.values, f"{name} values")
  weights = el.as_array(weights, f"{name} weights")
  if values.rank != 2 or weights.rank not in (2, 3):
    raise el.error(TypeInferenceError, f"{name} needs rank-two values and rank-two or rank-three weights")
  offsets = check_ragged_offsets(el, r.offsets, values.shape[0])
  n_groups = isub(offsets.shape[0], ONE)
  out_cols = weights.shape[1] if weights.rank == 2 else weights.shape[2]
  if bias is not None:
    bias = el.as_array(bias, f"{name} bias")
    if bias.rank not in (1, 2):
      raise el.error(TypeInferenceError, f"{name} bias must be rank-one or rank-two")
    if bias.rank == 1:
      el.check(cmp("eq", bias.shape[0], out_cols), "ValueError", f"{name} bias width differs")
    else:
      el.check(cmp("eq", bias.shape[0], n_groups), "ValueError", f"{name} bias group counts differ")
      el.check(cmp("eq", bias.shape[1], out_cols), "ValueError", f"{name} bias width differs")
  if weights.rank == 2:
    el.check(cmp("eq", weights.shape[0], values.shape[1]), "ValueError", f"{name} inner dimensions differ")
    result = matmul(el, values, weights)
    if bias is not None:
      if bias.rank == 1:
        result = el.apply_ufunc(prims.add, [result, bias])
      else:
        result = el.call(_add_grouped_bias, [result, offsets, bias])
  else:
    el.check(cmp("eq", weights.shape[0], n_groups), "ValueError", f"{name} group counts differ")
    el.check(cmp("eq", weights.shape[1], values.shape[1]), "ValueError", f"{name} inner dimensions differ")
    target = getattr(el.options, "target", None)
    is_gpu = target is not None and target.is_gpu
    in_ad = getattr(el, "_ssa_ad_ctx", None) is not None
    if not is_gpu and not in_ad and el.par_depth == 0:
      result = _grouped_rows_cpu_gemm(el, values, offsets, weights, bias)
    elif bias is None:
      result = el.call(_grouped_rows, [values, offsets, weights])
    elif bias.rank == 1:
      result = el.call(_grouped_rows_bias1d, [values, offsets, weights, bias])
    else:
      result = el.call(_grouped_rows_bias2d, [values, offsets, weights, bias])
  return RaggedArray(result, offsets)


@libfunction("grouped_matmul")
def grouped_matmul(el, batch, weights, bias=None):
  """Multiply packed variable-height matrices by one shared or one per-group matrix.

  Input rows have shape ``(total_rows, D)``. Weights have shape ``(D, K)`` or
  ``(groups, D, K)``. Optional ``bias`` has shape ``(K,)`` or ``(groups, K)``.
  Empty groups are valid and keep their positions in offsets.
  """
  return _grouped_matmul_impl(el, batch, weights, bias, name="grouped_matmul")


@libfunction("ragged_matmul")
def ragged_matmul(el, rag, weight, bias=None):
  """Ragged grouped GEMM over a :class:`~parakeet.RaggedArray` with zero padding waste.

  When ``weight`` is 2D ``(D, K)``, runs a single dense GEMM ``rag.values @ weight``
  (plus optional 1D ``(K,)`` or per-group 2D ``(G, K)`` bias). When ``weight`` is
  3D ``(G, D, K)``, computes each segment ``g``'s ``rag[g] @ weight[g]`` (plus
  optional ``bias``) in a packed kernel returning ``RaggedArray(out, rag.offsets)``.
  """
  return _grouped_matmul_impl(el, rag, weight, bias, name="ragged_matmul")


# ---------------------------------------------------------------------------
# segmented_map
# ---------------------------------------------------------------------------


@libfunction("segmented_map")
def segmented_map(el, fn, ragged, *more):
  """Apply ``fn`` to every element of ``ragged`` (preserving CSR ``offsets`` zero-copy)."""
  r0 = _require_ragged(el, ragged, "segmented_map")
  offsets = check_ragged_offsets(el, r0.offsets, _leading_dim(el, r0.values))
  extra_vals = []
  for other in more:
    if isinstance(other, RaggedArray):
      o_off = check_ragged_offsets(el, other.offsets, _leading_dim(el, other.values))
      if el.options.bounds_check:
        el.check(
          cmp("eq", offsets.shape[0], o_off.shape[0]),
          "ValueError",
          "segmented_map() RaggedArray arguments have different segment counts ({0} vs {1})",
          isub(offsets.shape[0], ONE),
          isub(o_off.shape[0], ONE),
        )

        def _check_eq_off(idx, _o=o_off):
          i = idx[0]
          a = cast(el.elem(offsets, (i,)), I)
          b = cast(el.elem(_o, (i,)), I)
          el.check(cmp("eq", a, b), "ValueError", "segmented_map() RaggedArray offsets differ ({0} vs {1})", a, b)

        el.index_map((offsets.shape[0],), _check_eq_off, ordered=False)
      extra_vals.append(other.values)
    else:
      extra_vals.append(other)

  from .adverbs import map as _pk_map

  mapped = _pk_map.impl(el, fn, r0.values, *extra_vals, axis=0)
  return RaggedArray(mapped, offsets)


# ---------------------------------------------------------------------------
# segmented_reduce
# ---------------------------------------------------------------------------


def _neutral_init(op_name: str, elt):
  if op_name in ("add", "mean"):
    return Const(0.0 if elt.kind == "f" else 0, elt)
  if op_name == "mul":
    return Const(1.0 if elt.kind == "f" else 1, elt)
  if op_name == "max":
    if elt.kind == "f":
      return Const(-math.inf, elt)
    if elt.kind == "u":
      return Const(0, elt)
    return Const(-(1 << (elt.bits - 1)), elt)
  if op_name == "min":
    if elt.kind == "f":
      return Const(math.inf, elt)
    if elt.kind == "u":
      return Const((1 << elt.bits) - 1, elt)
    return Const((1 << (elt.bits - 1)) - 1, elt)
  return None


@libfunction("segmented_reduce")
def segmented_reduce(el, op, ragged, init=None):
  """Reduce each segment of ``ragged`` along its variable-length axis, returning one result per segment."""
  r = _require_ragged(el, ragged, "segmented_reduce")
  vals = r.values
  if not isinstance(vals, ArrayVal) or vals.rank < 1:
    raise el.error(TypeInferenceError, f"segmented_reduce() expects array values, got {describe(vals)}")
  vals = el.as_concrete(vals)
  offsets = check_ragged_offsets(el, r.offsets, vals.shape[0])
  n_seg = el.tmp(isub(offsets.shape[0], ONE), "nseg")
  op_name, op_fn = _resolve_op(el, op, "segmented_reduce")
  trailing = vals.shape[1:]
  out_elt = vals.elt
  if op_name == "mean" and out_elt.kind != "f":
    out_elt = Float64
  if init is not None:
    init_e = el.as_scalar(init, "init")
    from ..ndtypes import join

    out_elt = join(out_elt, init_e.type).strong
  else:
    init_e = None

  if getattr(el, "_ssa_ad_ctx", None) is not None and op_name in ("add", "mean", "max", "min") and out_elt.kind == "f":
    from ..ssa import frontend_ad as _fad

    def _sr_primal(b_vals, b_off):
      b_rag = RaggedArray(b_vals, b_off)
      fwd_o = segmented_reduce.impl(el, op, b_rag, init=init_e)
      return fwd_o, (b_vals, b_off, fwd_o)

    def _sr_vjp(el_, res, g):
      r_vals, r_off, r_out = res
      return (_segmented_reduce_bwd(el_, r_vals, op_name, r_off, r_out, g), None)

    return _fad.trace_builtin_custom_ad(el, f"segmented_reduce_{op_name}", [vals, offsets], _sr_primal, vjp_fn=_sr_vjp)

  out_shape = (n_seg, *trailing)
  out = el.alloc_array(out_elt, out_shape, label="seg_red")

  def run_seg(idx):
    b = idx[0]
    t_idx = idx[1:]
    s = el.tmp(cast(el.elem(offsets, (b,)), I), "s")
    e = el.tmp(cast(el.elem(offsets, (iadd(b, ONE),)), I), "e")
    acc = Var("acc", out_elt)
    el.mutables.add(acc.uid)
    has_init = init_e is not None
    if has_init:
      el.emit(Assign(acc, cast(init_e, out_elt)))
      start_k = s
    else:
      el.check(cmp("lt", s, e), "ValueError", "segmented_reduce() on empty segment without init")
      first_v = cast(el.elem(vals, (s, *t_idx)), out_elt)
      el.emit(Assign(acc, first_v))
      start_k = iadd(s, ONE)
    k = Var("k", I)
    el.nonneg.add(k.uid)
    lscope = el.new_scope("loop")
    lbody: list = []
    with el.in_block(lbody, lscope, loop=True):
      xk = cast(el.elem(vals, (k, *t_idx)), out_elt)
      if op_name in ("add", "mean", "mul", "min", "max"):
        prim_op = "add" if op_name == "mean" else op_name
        nxt = ops.prim(prim_op, (acc, xk), out_elt)
      else:
        nxt = cast(el.as_scalar(el.call(op_fn, [acc, xk]), "segmented_reduce step"), out_elt)
      el.emit(Assign(acc, nxt))
    el.emit(ForRange(k, start_k, e, ONE, lbody, lscope))
    res = acc
    if op_name == "mean":
      cnt = el.tmp(isub(e, s), "cnt")
      denom = ops.select(cmp("gt", cnt, ZERO), cast(cnt, out_elt), Const(1.0, out_elt))
      res = ops.prim("div", (acc, denom), out_elt)
    out_pos = el.index_expr(out, idx)
    el.emit(Store(out.buf, out_pos, res))

  el.index_map(out_shape, run_seg, ordered=False)
  return out


def _segmented_reduce_bwd(
  el, vals: ArrayVal, op_name: str, offsets: ArrayVal, fwd_out: ArrayVal, g: ArrayVal
) -> ArrayVal:
  g = el.as_concrete(g)
  n_seg = el.tmp(isub(offsets.shape[0], ONE), "nseg")
  trailing = vals.shape[1:]
  dvals = el.alloc_array(vals.elt, vals.shape, zero=True, label="d_seg_vals")

  def bwd_seg(idx):
    b = idx[0]
    t_idx = idx[1:]
    s = el.tmp(cast(el.elem(offsets, (b,)), I), "s")
    e = el.tmp(cast(el.elem(offsets, (iadd(b, ONE),)), I), "e")
    gb = el.tmp(cast(el.elem(g, idx), vals.elt), "gb")
    if op_name == "mean":
      cnt = el.tmp(isub(e, s), "cnt")
      denom = ops.select(cmp("gt", cnt, ZERO), cast(cnt, vals.elt), Const(1.0, vals.elt))
      gb = el.tmp(ops.prim("div", (gb, denom), vals.elt), "gb_mean")
    if op_name in ("add", "mean"):
      k = Var("k", I)
      el.nonneg.add(k.uid)
      lscope = el.new_scope("loop")
      lbody: list = []
      with el.in_block(lbody, lscope, loop=True):
        pos = el.index_expr(dvals, (k, *t_idx))
        el.emit(Store(dvals.buf, pos, gb))
      el.emit(ForRange(k, s, e, ONE, lbody, lscope))
    else:
      # max / min: split gradient equally among winning elements (matches NumPy/Parakeet reduce VJP)
      win = el.tmp(cast(el.elem(fwd_out, idx), vals.elt), "win")
      ties = Var("ties", I)
      el.mutables.add(ties.uid)
      el.emit(Assign(ties, ZERO))
      k1 = Var("k1", I)
      el.nonneg.add(k1.uid)
      sc1 = el.new_scope("loop")
      b1: list = []
      with el.in_block(b1, sc1, loop=True):
        xk = el.elem(vals, (k1, *t_idx))
        is_w = cmp("eq", xk, win)
        el.emit(Assign(ties, iadd(ties, ops.select(is_w, ONE, ZERO))))
      el.emit(ForRange(k1, s, e, ONE, b1, sc1))
      share = el.tmp(
        ops.prim("div", (gb, ops.select(cmp("gt", ties, ZERO), cast(ties, vals.elt), Const(1.0, vals.elt))), vals.elt),
        "share",
      )
      k2 = Var("k2", I)
      el.nonneg.add(k2.uid)
      sc2 = el.new_scope("loop")
      b2: list = []
      with el.in_block(b2, sc2, loop=True):
        xk = el.elem(vals, (k2, *t_idx))
        pos = el.index_expr(dvals, (k2, *t_idx))
        el.emit(Store(dvals.buf, pos, ops.select(cmp("eq", xk, win), share, Const(0.0, vals.elt))))
      el.emit(ForRange(k2, s, e, ONE, b2, sc2))

  el.index_map((n_seg, *trailing), bwd_seg, ordered=False)
  return dvals


# ---------------------------------------------------------------------------
# segmented_scan
# ---------------------------------------------------------------------------


@libfunction("segmented_scan")
def segmented_scan(el, op, ragged, *, exclusive=False, init=None):
  """Prefix scan reset at every segment boundary, returning a :class:`RaggedArray`."""
  r = _require_ragged(el, ragged, "segmented_scan")
  vals = r.values
  if not isinstance(vals, ArrayVal) or vals.rank < 1:
    raise el.error(TypeInferenceError, f"segmented_scan() expects array values, got {describe(vals)}")
  vals = el.as_concrete(vals)
  offsets = check_ragged_offsets(el, r.offsets, vals.shape[0])
  excl = el.static_bool(exclusive, "exclusive")
  n_seg = el.tmp(isub(offsets.shape[0], ONE), "nseg")
  op_name, op_fn = _resolve_op(el, op, "segmented_scan")
  if op_name == "mean":
    raise el.error(StaticValueError, "segmented_scan() does not support 'mean'")
  out_elt = vals.elt
  if init is not None:
    init_e = el.as_scalar(init, "init")
    from ..ndtypes import join

    out_elt = join(out_elt, init_e.type).strong
  elif excl:
    init_e = _neutral_init(op_name or "", out_elt)
    if init_e is None:
      raise el.error(StaticValueError, "exclusive segmented_scan() with a custom op requires init=")
  else:
    init_e = None

  trailing = vals.shape[1:]
  out = el.alloc_array(out_elt, vals.shape, zero=True, label="seg_scan")

  def run_seg(idx):
    b = idx[0]
    t_idx = idx[1:]
    s = el.tmp(cast(el.elem(offsets, (b,)), I), "s")
    e = el.tmp(cast(el.elem(offsets, (iadd(b, ONE),)), I), "e")
    acc = Var("acc", out_elt)
    el.mutables.add(acc.uid)
    k = Var("k", I)
    el.nonneg.add(k.uid)
    lscope = el.new_scope("loop")
    lbody: list = []

    def step(a, x):
      if op_name in ("add", "mul", "min", "max"):
        return ops.prim(op_name, (a, x), out_elt)
      return cast(el.as_scalar(el.call(op_fn, [a, x]), "segmented_scan step"), out_elt)

    if excl:
      el.emit(Assign(acc, cast(init_e, out_elt)))
      with el.in_block(lbody, lscope, loop=True):
        xk = cast(el.elem(vals, (k, *t_idx)), out_elt)
        pos = el.index_expr(out, (k, *t_idx))
        el.emit(Store(out.buf, pos, acc))
        el.emit(Assign(acc, step(acc, xk)))
      el.emit(ForRange(k, s, e, ONE, lbody, lscope))
    else:
      non_empty = cmp("lt", s, e)
      then_blk: list = []
      with el.in_block(then_blk):
        first = cast(el.elem(vals, (s, *t_idx)), out_elt)
        if init_e is not None:
          first = step(cast(init_e, out_elt), first)
        el.emit(Assign(acc, first))
        el.emit(Store(out.buf, el.index_expr(out, (s, *t_idx)), acc))
        with el.in_block(lbody, lscope, loop=True):
          xk = cast(el.elem(vals, (k, *t_idx)), out_elt)
          el.emit(Assign(acc, step(acc, xk)))
          el.emit(Store(out.buf, el.index_expr(out, (k, *t_idx)), acc))
        el.emit(ForRange(k, iadd(s, ONE), e, ONE, lbody, lscope))
      el.emit(If(non_empty, then_blk, []))

  el.index_map((n_seg, *trailing), run_seg, ordered=False)
  return RaggedArray(out, offsets)


# ---------------------------------------------------------------------------
# segmented_softmax
# ---------------------------------------------------------------------------


def _segment_bounds(el, offsets, row, inner=None):
  start = el.tmp(cast(el.elem(offsets, (row,)), I), "start")
  stop = el.tmp(cast(el.elem(offsets, (iadd(row, ONE),)), I), "stop")
  if inner is not None:
    start = el.tmp(cast(el.elem(inner, (start,)), I), "inner_start")
    stop = el.tmp(cast(el.elem(inner, (stop,)), I), "inner_stop")
  return start, stop


def _normalize_segments(el, vals, offsets, mode, *, with_weights=False, inner=None):
  """Online max and scaled mass for each segment and trailing coordinate."""
  if not isinstance(vals, ArrayVal) or vals.rank < 1:
    raise el.error(TypeInferenceError, "segmented normalization expects array values of rank >= 1")
  if vals.elt.kind != "f" or vals.elt.low_precision:
    vals = el.cast_array(vals, Float32)
  if getattr(el, "_ssa_ad_ctx", None) is not None:
    from ..ssa import frontend_ad as _fad

    vals_c = el.as_concrete(vals)
    inps = [vals_c, offsets] if inner is None else [vals_c, offsets, inner]

    def _ns_primal(*b_inps):
      b_vals, b_off = b_inps[0], b_inps[1]
      b_inn = b_inps[2] if len(b_inps) > 2 else None
      d_o, w_o, lp_o = _normalize_segments(el, b_vals, b_off, mode, with_weights=True, inner=b_inn)
      if mode == "lse":
        return (d_o, w_o), (b_vals, b_off, b_inn, w_o)
      if mode == "log_softmax":
        return (lp_o, w_o), (b_vals, b_off, b_inn, w_o)
      return w_o, (b_vals, b_off, b_inn, w_o)

    def _is_zero_ct(g_arr) -> bool:
      if g_arr is None:
        return True
      unif = getattr(g_arr.fn, "_uniform_scalar", None) if g_arr.buf is None and g_arr.fn is not None else None
      return isinstance(unif, Const) and float(unif.value) == 0.0

    def _ns_vjp(el_, res, g):
      r_vals, r_off, r_inn, r_w = res
      if mode in ("lse", "log_softmax"):
        g_main, g_w = g
        dx1 = _segmented_log_bwd(el_, r_vals, r_off, r_inn, r_w, mode, g_main) if not _is_zero_ct(g_main) else None
        dx2 = _segmented_softmax_bwd(el_, r_vals, r_off, r_w, g_w, inner=r_inn) if not _is_zero_ct(g_w) else None
        if dx1 is not None and dx2 is not None:
          from .numpy_lib import UF

          dx = el_.as_concrete(el_.apply_ufunc(UF["add"], [dx1, dx2]))
        elif dx1 is not None or dx2 is not None:
          dx = dx1 if dx1 is not None else dx2
        else:
          dx = el_.alloc_array(r_vals.elt, r_vals.shape, zero=True, label="d_seg_zero")
      else:
        dx = _segmented_softmax_bwd(el_, r_vals, r_off, r_w, g, inner=r_inn)
      return (dx, None) if inner is None else (dx, None, None)

    out_val = _fad.trace_builtin_custom_ad(el, f"segmented_{mode}", inps, _ns_primal, vjp_fn=_ns_vjp)
    if mode == "lse":
      return (out_val[0], out_val[1], None) if with_weights else (out_val[0], None, None)
    if mode == "log_softmax":
      return None, None, out_val[0]
    return None, out_val, None
  n_seg = el.tmp(isub(offsets.shape[0], ONE), "nseg")
  elt = vals.elt
  trailing = vals.shape[1:]
  dense = el.alloc_array(elt, (n_seg, *trailing), label="seg_lse") if mode == "lse" else None
  logp = el.alloc_array(elt, vals.shape, zero=False, label="seg_logp") if mode == "log_softmax" else None
  weights = el.alloc_array(elt, vals.shape, zero=False, label="seg_p") if with_weights or mode == "softmax" else None
  zero, one = Const(0.0, elt), Const(1.0, elt)
  neg_inf = Const(-math.inf, elt)
  if weights is not None or logp is not None:
    empty_blk: list = []
    with el.in_block(empty_blk):

      def zero_all(idx):
        if weights is not None:
          el.emit(Store(weights.buf, el.index_expr(weights, idx), zero))
        if logp is not None:
          el.emit(Store(logp.buf, el.index_expr(logp, idx), zero))

      el.index_map(vals.shape, zero_all, ordered=False)
    el.emit(If(cmp("eq", n_seg, ZERO), empty_blk, []))

  def mass(x, maximum):
    # Equal infinities form tied maxima. Negative infinity is a masked entry.
    # Evaluate exp(x - maximum) unconditionally so branchless SIMD vectorizes on both GCC and Clang.
    raw_e = el.tmp(ops.prim("exp", (ops.prim("sub", (x, maximum), elt),), elt), "raw_e")
    return ops.select(
      cmp("eq", x, neg_inf),
      zero,
      ops.select(cmp("eq", x, maximum), one, raw_e),
    )

  last_seg_idx = el.tmp(isub(n_seg, ONE), "last_seg")

  def run(idx):
    start, stop = _segment_bounds(el, offsets, idx[0], inner)
    tail = idx[1:]
    maximum, total = Var("maximum", elt), Var("mass", elt)
    el.mutables.update((maximum.uid, total.uid))
    el.emit(Assign(maximum, neg_inf))

    def find_max(k):
      x = el.tmp(el.elem(vals, (k, *tail)), "score")
      el.emit(Assign(maximum, ops.prim("max", (maximum, x), elt)))

    el.for_range(start, stop, find_max)
    el.emit(Assign(total, zero))

    def accumulate(k):
      at = (k, *tail)
      x = el.tmp(el.elem(vals, at), "score")
      e = el.tmp(mass(x, maximum), "mass_e")
      if weights is not None:
        el.emit(Store(weights.buf, el.index_expr(weights, at), e))
      el.emit(Assign(total, ops.prim("add", (total, e), elt)))

    el.for_range(start, stop, accumulate)
    log_mass = el.tmp(ops.prim("log", (total,), elt), "log_mass") if dense is not None or logp is not None else None
    if dense is not None:
      el.emit(Store(dense.buf, el.index_expr(dense, idx), ops.prim("add", (maximum, log_mass), elt)))
    if weights is not None or logp is not None:
      inv_total = (
        el.tmp(ops.select(cmp("eq", total, zero), zero, ops.prim("div", (one, total), elt)), "inv_mass")
        if weights is not None
        else None
      )

      def normalize(k):
        at = (k, *tail)
        if weights is not None:
          assert inv_total is not None
          w_cur = el.elem(weights, at)
          el.emit(Store(weights.buf, el.index_expr(weights, at), ops.prim("mul", (w_cur, inv_total), elt)))
        if logp is not None:
          x = el.tmp(el.elem(vals, at), "score")
          shift = ops.select(cmp("eq", x, maximum), zero, ops.prim("sub", (x, maximum), elt))
          val = ops.select(cmp("eq", total, zero), neg_inf, ops.prim("sub", (shift, log_mass), elt))
          el.emit(Store(logp.buf, el.index_expr(logp, at), val))

      el.for_range(start, stop, normalize)
      tail_blk: list = []
      with el.in_block(tail_blk):

        def zero_tail(k):
          at = (k, *tail)
          if weights is not None:
            el.emit(Store(weights.buf, el.index_expr(weights, at), zero))
          if logp is not None:
            el.emit(Store(logp.buf, el.index_expr(logp, at), zero))

        el.for_range(stop, vals.shape[0], zero_tail)
      el.emit(If(cmp("eq", idx[0], last_seg_idx), tail_blk, []))

  el.index_map((n_seg, *trailing), run, ordered=False)
  return dense, weights, logp


@libfunction("segmented_softmax")
def segmented_softmax(el, ragged):
  """Numerically stable per-segment softmax over a RaggedArray."""
  r = _require_ragged(el, ragged, "segmented_softmax")
  offsets = check_ragged_offsets(el, r.offsets, _leading_dim(el, r.values))
  _, p, _ = _normalize_segments(el, r.values, offsets, "softmax")
  return RaggedArray(p, offsets)


@libfunction("segmented_logsumexp")
def segmented_logsumexp(el, ragged, beta=1.0, *, return_weights=False):
  """Compute log(sum(exp(beta * values))) / beta per CSR segment."""
  r = _require_ragged(el, ragged, "segmented_logsumexp")
  offsets = check_ragged_offsets(el, r.offsets, _leading_dim(el, r.values))
  flag = return_weights if isinstance(return_weights, bool) else el.static_bool(return_weights, "return_weights")
  beta = Const(float(beta), Float32) if isinstance(beta, (int, float)) else el.as_scalar(beta, "beta")
  el.check(cmp("ne", beta, Const(0, beta.type)), "ValueError", "segmented_logsumexp requires nonzero beta")
  scaled = r.values if isinstance(beta, Const) and beta.value == 1 else el.apply_ufunc(prims.multiply, [r.values, beta])
  lse, p, _ = _normalize_segments(el, scaled, offsets, "lse", with_weights=flag)
  result = lse if isinstance(beta, Const) and beta.value == 1 else el.apply_ufunc(prims.divide, [lse, beta])
  return (result, RaggedArray(p, offsets)) if flag else result


@libfunction("segmented_log_softmax")
def segmented_log_softmax(el, ragged):
  """Compute per-segment log probabilities directly in log space."""
  r = _require_ragged(el, ragged, "segmented_log_softmax")
  offsets = check_ragged_offsets(el, r.offsets, _leading_dim(el, r.values))
  _, _, logp = _normalize_segments(el, r.values, offsets, "log_softmax")
  return RaggedArray(logp, offsets)


@libfunction("nested_segmented_logsumexp")
def nested_segmented_logsumexp(el, values, inner_offsets, outer_offsets):
  """Pool two CSR levels by composing their endpoints in the reduction kernel."""
  vals = el.as_array(values, "values")
  inner = check_ragged_offsets(el, inner_offsets, vals.shape[0])
  outer = check_ragged_offsets(el, outer_offsets, isub(inner.shape[0], ONE))
  return _normalize_segments(el, vals, outer, "lse", inner=inner)[0]


def _segmented_log_bwd(el, vals: ArrayVal, offsets: ArrayVal, inner, p: ArrayVal, mode: str, g: ArrayVal) -> ArrayVal:
  if mode == "lse":
    unif = getattr(g.fn, "_uniform_scalar", None) if g.buf is None and g.fn is not None else None
    if unif is not None:
      if isinstance(unif, Const) and float(unif.value) == 1.0:
        return p
      return el.as_concrete(el.apply_ufunc(prims.multiply, [p, cast(unif, vals.elt)]))
  g = el.as_concrete(g)
  elt = vals.elt
  n_seg = el.tmp(isub(offsets.shape[0], ONE), "nseg")
  last_seg_idx = el.tmp(isub(n_seg, ONE), "last_seg")
  zero = Const(0.0, elt)
  out = el.alloc_array(elt, vals.shape, zero=False, label="d_seg_log")
  empty_blk: list = []
  with el.in_block(empty_blk):

    def zero_all(idx):
      el.emit(Store(out.buf, el.index_expr(out, idx), zero))

    el.index_map(vals.shape, zero_all, ordered=False)
  el.emit(If(cmp("eq", n_seg, ZERO), empty_blk, []))

  def backward(idx):
    start, stop = _segment_bounds(el, offsets, idx[0], inner)
    if mode == "log_softmax":
      total = Var("sum_g", elt)
      el.mutables.add(total.uid)
      el.emit(Assign(total, zero))

      def add(k):
        at = (k, *idx[1:])
        masked = cmp("eq", el.elem(vals, at), Const(-math.inf, elt))
        v = ops.select(masked, zero, cast(el.elem(g, at), elt))
        el.emit(Assign(total, ops.prim("add", (total, v), elt)))

      el.for_range(start, stop, add)

    def scatter(k):
      at = (k, *idx[1:])
      weight = el.elem(p, at)
      if mode == "log_softmax":
        diff = ops.prim("sub", (cast(el.elem(g, at), elt), ops.prim("mul", (weight, total), elt)), elt)
        grad = ops.select(cmp("eq", el.elem(vals, at), Const(-math.inf, elt)), zero, diff)
      else:
        grad = ops.prim("mul", (weight, cast(el.elem(g, idx), elt)), elt)
      el.emit(Store(out.buf, el.index_expr(out, at), grad))

    el.for_range(start, stop, scatter)
    tail_blk: list = []
    with el.in_block(tail_blk):

      def zero_tail(k):
        el.emit(Store(out.buf, el.index_expr(out, (k, *idx[1:])), zero))

      el.for_range(stop, vals.shape[0], zero_tail)
    el.emit(If(cmp("eq", idx[0], last_seg_idx), tail_blk, []))

  el.index_map((n_seg, *vals.shape[1:]), backward, ordered=False)
  return out


def _segmented_softmax_bwd(
  el, vals: ArrayVal, offsets: ArrayVal, p_arr: ArrayVal, g: ArrayVal, *, inner=None
) -> ArrayVal:
  g = el.as_concrete(g)
  n_seg = el.tmp(isub(offsets.shape[0], ONE), "nseg")
  elt = vals.elt
  trailing = vals.shape[1:]
  dvals = el.alloc_array(elt, vals.shape, zero=True, label="d_seg_sm")

  def bwd_seg(idx):
    b = idx[0]
    t_idx = idx[1:]
    s, e = _segment_bounds(el, offsets, b, inner)
    dot = Var("dot", elt)
    el.mutables.add(dot.uid)
    el.emit(Assign(dot, Const(0.0, elt)))
    k1 = Var("k1", I)
    el.nonneg.add(k1.uid)
    sc1 = el.new_scope("loop")
    b1: list = []
    with el.in_block(b1, sc1, loop=True):
      pk = el.elem(p_arr, (k1, *t_idx))
      gk = cast(el.elem(g, (k1, *t_idx)), elt)
      el.emit(Assign(dot, ops.prim("add", (dot, ops.prim("mul", (pk, gk), elt)), elt)))
    el.emit(ForRange(k1, s, e, ONE, b1, sc1))
    k2 = Var("k2", I)
    el.nonneg.add(k2.uid)
    sc2 = el.new_scope("loop")
    b2: list = []
    with el.in_block(b2, sc2, loop=True):
      pk = el.elem(p_arr, (k2, *t_idx))
      gk = cast(el.elem(g, (k2, *t_idx)), elt)
      dx = ops.prim("mul", (pk, ops.prim("sub", (gk, dot), elt)), elt)
      el.emit(Store(dvals.buf, el.index_expr(dvals, (k2, *t_idx)), dx))
    el.emit(ForRange(k2, s, e, ONE, b2, sc2))

  el.index_map((n_seg, *trailing), bwd_seg, ordered=False)
  return dvals


# ---------------------------------------------------------------------------
# Varlen FlashAttention (Law 1 online monoid + Law 2 D_i-recomputed backward)
# ---------------------------------------------------------------------------


def _unpack_qkv_3d(el, x, what: str) -> tuple[ArrayVal, bool]:
  if not isinstance(x, ArrayVal) or x.rank not in (2, 3):
    raise el.error(TypeInferenceError, f"{what} must be 2D (total, D) or 3D (total, H, D), got {describe(x)}")
  if x.elt.kind != "f":
    raise el.error(TypeInferenceError, f"{what} must be floating-point, got {describe(x)}")
  if x.rank == 2:
    x = el.reshape(x, (x.shape[0], ONE, x.shape[1]), checked=False)
    return el.as_concrete(x), True
  return el.as_concrete(x), False


@libfunction("varlen_flash_attention")
def varlen_flash_attention(el, q, k, v, cu_seqlens=None, *, cu_seqlens_kv=None, scale=None, causal=False, window=None):
  """Packed variable-length FlashAttention with zero padding waste and ``O(total * H * D)`` memory.

  Accepts either packed tensors ``(q, k, v, cu_seqlens)`` of shape ``(total, H, D)``
  (or ``(total, D)``) or :class:`~parakeet.RaggedArray` arguments ``(q, k, v)``.
  Supports optional ``causal=True``, sliding ``window=W``, and reverse-mode
  differentiation via Law 2 ``D_i``-recomputed backward (saving only ``LSE``).
  """
  return_ragged = isinstance(q, RaggedArray)
  if isinstance(q, RaggedArray):
    if cu_seqlens is None:
      cu_seqlens = q.offsets
    q_arr = q.values
  else:
    q_arr = q
  if isinstance(k, RaggedArray):
    if cu_seqlens_kv is None:
      cu_seqlens_kv = k.offsets
    k_arr = k.values
  else:
    k_arr = k
  if isinstance(v, RaggedArray):
    if cu_seqlens_kv is None:
      cu_seqlens_kv = v.offsets
    v_arr = v.values
  else:
    v_arr = v

  if cu_seqlens is None:
    raise el.error(TypeInferenceError, "varlen_flash_attention() requires cu_seqlens or RaggedArray inputs")
  if cu_seqlens_kv is None:
    cu_seqlens_kv = cu_seqlens

  q3, was_2d = _unpack_qkv_3d(el, q_arr, "q")
  k3, k_2d = _unpack_qkv_3d(el, k_arr, "k")
  v3, v_2d = _unpack_qkv_3d(el, v_arr, "v")
  if not (was_2d == k_2d == v_2d):
    raise el.error(TypeInferenceError, "q, k, v must have the same rank (all 2D or all 3D)")

  elt = q3.elt
  if k3.elt is not elt:
    k3 = el.as_concrete(el.cast_array(k3, elt))
  if v3.elt is not elt:
    v3 = el.as_concrete(el.cast_array(v3, elt))

  total_q, H, K_dim = q3.shape
  total_kv, H_kv, K_dim_k = k3.shape
  total_v, H_v, D_dim = v3.shape
  if el.options.bounds_check:
    el.check(cmp("eq", H, H_kv), "ValueError", "varlen_flash_attention: head count mismatch ({0} vs {1})", H, H_kv)
    el.check(cmp("eq", H, H_v), "ValueError", "varlen_flash_attention: head count mismatch ({0} vs {1})", H, H_v)
    el.check(
      cmp("eq", K_dim, K_dim_k), "ValueError", "varlen_flash_attention: K dim mismatch ({0} vs {1})", K_dim, K_dim_k
    )
    el.check(
      cmp("eq", total_kv, total_v),
      "ValueError",
      "varlen_flash_attention: k/v length mismatch ({0} vs {1})",
      total_kv,
      total_v,
    )

  off_q = check_ragged_offsets(el, el.as_array(cu_seqlens, "cu_seqlens"), total_q)
  off_kv = (
    off_q
    if cu_seqlens_kv is cu_seqlens
    else check_ragged_offsets(el, el.as_array(cu_seqlens_kv, "cu_seqlens_kv"), total_kv)
  )
  if el.options.bounds_check and off_kv is not off_q:
    el.check(
      cmp("eq", off_q.shape[0], off_kv.shape[0]),
      "ValueError",
      "varlen_flash_attention: cu_seqlens and cu_seqlens_kv have different batch sizes",
    )

  is_causal = el.static_bool(causal, "causal")
  win = None if window is None else el.as_index(window, "window")
  if scale is None:
    sc = el.tmp(ops.prim("div", (Const(1.0, elt), ops.prim("sqrt", (cast(K_dim, elt),), elt)), elt), "scale")
  else:
    sc = el.tmp(cast(el.as_scalar(scale, "scale"), elt), "scale")

  if getattr(el, "_ssa_ad_ctx", None) is not None:
    from ..ssa import frontend_ad as _fad

    same_off = off_kv is off_q
    inps = [q3, k3, v3, off_q, sc] if same_off else [q3, k3, v3, off_q, off_kv, sc]
    if win is not None:
      inps.append(win)

    def _vfa_primal(*b_inps):
      b_q3, b_k3, b_v3, b_oq = b_inps[0], b_inps[1], b_inps[2], b_inps[3]
      pos = 4
      if same_off:
        b_okv = b_oq
      else:
        b_okv = b_inps[pos]
        pos += 1
      b_sc = b_inps[pos]
      pos += 1
      b_win = b_inps[pos] if win is not None else None
      fwd_o, fwd_lse, b_qseg = _varlen_flash_attention_fwd(
        el, b_q3, b_k3, b_v3, b_oq, b_okv, b_sc, is_causal, b_win, save_lse=True
      )
      res_items = (b_q3, b_k3, b_v3, b_oq, b_okv, b_qseg, fwd_o, fwd_lse, b_sc) + (() if b_win is None else (b_win,))
      return fwd_o, res_items

    def _vfa_vjp(el_, res, g):
      r_q3, r_k3, r_v3, r_oq, r_okv, r_qseg, r_out, r_lse, r_sc = res[:9]
      r_win = res[9] if len(res) > 9 else None
      dq, dk, dv = _varlen_flash_attention_bwd(
        el_, r_q3, r_k3, r_v3, r_oq, r_okv, r_qseg, r_out, r_lse, r_sc, is_causal, r_win, g, same_off=same_off
      )
      pad = (None,) * (len(inps) - 3)
      return (dq, dk, dv, *pad)

    out = _fad.trace_builtin_custom_ad(el, "varlen_flash_attention", inps, _vfa_primal, vjp_fn=_vfa_vjp)
    res_arr = el.reshape(out, (total_q, D_dim), checked=False) if was_2d else out
    return RaggedArray(res_arr, off_q) if return_ragged else res_arr

  out, _lse, _q_seg = _varlen_flash_attention_fwd(el, q3, k3, v3, off_q, off_kv, sc, is_causal, win, save_lse=False)
  res_arr = el.reshape(out, (total_q, D_dim), checked=False) if was_2d else out
  return RaggedArray(res_arr, off_q) if return_ragged else res_arr


def _varlen_flash_attention_fwd(el, q3, k3, v3, off_q, off_kv, sc, is_causal: bool, win, *, save_lse: bool):
  elt = q3.elt
  total_q, H, K_dim = q3.shape
  _, _, D_dim = v3.shape
  q_seg = segment_ids.impl(el, off_q, total_q)
  out = el.alloc_array(elt, (total_q, H, D_dim), zero=True, label="vfa_out")
  lse = el.alloc_array(elt, (total_q, H), zero=True, label="vfa_lse") if save_lse else None
  neg_inf_c = Const(-math.inf, elt)
  zero_c = Const(0.0, elt)

  def fwd_token(idx):
    qi, h = idx
    b = el.tmp(cast(el.elem(q_seg, (qi,)), I), "b")
    valid_blk: list = []
    with el.in_block(valid_blk):
      qs = el.tmp(cast(el.elem(off_q, (b,)), I), "qs")
      ks = el.tmp(cast(el.elem(off_kv, (b,)), I), "ks")
      ke = el.tmp(cast(el.elem(off_kv, (iadd(b, ONE),)), I), "ke")
      qloc = el.tmp(isub(qi, qs), "qloc")
      lo = ks
      hi = ke
      if is_causal:
        hi = el.tmp(imin(hi, iadd(iadd(ks, qloc), ONE)), "hi")
      if win is not None:
        lo = el.tmp(imax(lo, isub(iadd(ks, qloc), win)), "lo")
        if not is_causal:
          hi = el.tmp(imin(hi, iadd(iadd(iadd(ks, qloc), win), ONE)), "hi")

      m = Var("m", elt)
      l_acc = Var("l", elt)
      el.mutables.update((m.uid, l_acc.uid))
      el.emit(Assign(m, neg_inf_c))
      el.emit(Assign(l_acc, zero_c))

      kj = Var("kj", I)
      el.nonneg.add(kj.uid)
      kscope = el.new_scope("loop")
      kbody: list = []
      with el.in_block(kbody, kscope, loop=True):
        dot = Var("dot", elt)
        el.mutables.add(dot.uid)
        el.emit(Assign(dot, zero_c))
        c = Var("c", I)
        el.nonneg.add(c.uid)
        cscope = el.new_scope("loop")
        cbody: list = []
        with el.in_block(cbody, cscope, loop=True):
          qv = el.elem(q3, (qi, h, c))
          kv = el.elem(k3, (kj, h, c))
          el.emit(Assign(dot, ops.prim("add", (dot, ops.prim("mul", (qv, kv), elt)), elt)))
        el.emit(ForRange(c, ZERO, K_dim, ONE, cbody, cscope))
        score = el.tmp(ops.prim("mul", (dot, sc), elt), "score")
        m_new = el.tmp(ops.prim("max", (m, score), elt), "mn")
        alpha = el.tmp(
          ops.select(cmp("gt", m, neg_inf_c), ops.prim("exp", (ops.prim("sub", (m, m_new), elt),), elt), zero_c),
          "alpha",
        )
        beta = el.tmp(
          ops.select(
            cmp("gt", score, neg_inf_c), ops.prim("exp", (ops.prim("sub", (score, m_new), elt),), elt), zero_c
          ),
          "beta",
        )
        el.emit(Assign(l_acc, ops.prim("add", (ops.prim("mul", (l_acc, alpha), elt), beta), elt)))
        el.emit(Assign(m, m_new))
        d = Var("d", I)
        el.nonneg.add(d.uid)
        dscope = el.new_scope("loop")
        dbody: list = []
        with el.in_block(dbody, dscope, loop=True):
          opos = el.index_expr(out, (qi, h, d))
          cur = Load(out.buf, opos)
          vv = el.elem(v3, (kj, h, d))
          upd = ops.prim("add", (ops.prim("mul", (cur, alpha), elt), ops.prim("mul", (beta, vv), elt)), elt)
          el.emit(Store(out.buf, opos, upd))
        el.emit(ForRange(d, ZERO, D_dim, ONE, dbody, dscope))
      el.emit(ForRange(kj, lo, hi, ONE, kbody, kscope))

      has_any = cmp("gt", l_acc, zero_c)
      inv_l = el.tmp(ops.select(has_any, ops.prim("div", (Const(1.0, elt), l_acc), elt), zero_c), "inv_l")
      d2 = Var("d2", I)
      el.nonneg.add(d2.uid)
      d2scope = el.new_scope("loop")
      d2body: list = []
      with el.in_block(d2body, d2scope, loop=True):
        opos = el.index_expr(out, (qi, h, d2))
        el.emit(Store(out.buf, opos, ops.prim("mul", (Load(out.buf, opos), inv_l), elt)))
      el.emit(ForRange(d2, ZERO, D_dim, ONE, d2body, d2scope))
      if lse is not None:
        lse_val = ops.select(has_any, ops.prim("add", (m, ops.prim("log", (l_acc,), elt)), elt), neg_inf_c)
        el.emit(Store(lse.buf, el.index_expr(lse, (qi, h)), lse_val))
    el.emit(If(cmp("ge", b, ZERO), valid_blk, []))

  el.index_map((total_q, H), fwd_token, ordered=False)
  return out, lse, q_seg


def _varlen_flash_attention_bwd(
  el,
  q3,
  k3,
  v3,
  off_q,
  off_kv,
  q_seg,
  fwd_out,
  lse,
  sc,
  is_causal: bool,
  win,
  g: ArrayVal,
  *,
  need_q: bool = True,
  need_k: bool = True,
  need_v: bool = True,
  same_off: bool = False,
):
  """Law 2 ``D_i``-recomputed varlen FlashAttention backward: zero ``T^2`` memory, zero atomics."""
  from ..transforms.ad_builders import emit_flash_dkv_pair, emit_flash_dq_pair, emit_row_dot

  g = el.as_concrete(el.cast_array(g, q3.elt))
  elt = q3.elt
  total_q, H, K_dim = q3.shape
  total_kv, _, D_dim = v3.shape

  d_vec = emit_row_dot(el, g, fwd_out)
  dq = None
  if need_q:
    dq = el.alloc_array(elt, q3.shape, zero=True, label="vfa_dQ")

    def compute_dq(idx):
      qi, h = idx
      b = el.tmp(cast(el.elem(q_seg, (qi,)), I), "b")
      vb_q: list = []
      with el.in_block(vb_q):
        qs = el.tmp(cast(el.elem(off_q, (b,)), I), "qs")
        ks = el.tmp(cast(el.elem(off_kv, (b,)), I), "ks")
        ke = el.tmp(cast(el.elem(off_kv, (iadd(b, ONE),)), I), "ke")
        qloc = el.tmp(isub(qi, qs), "qloc")
        lo, hi = ks, ke
        if is_causal:
          hi = el.tmp(imin(hi, iadd(iadd(ks, qloc), ONE)), "hi")
        if win is not None:
          lo = el.tmp(imax(lo, isub(iadd(ks, qloc), win)), "lo")
          if not is_causal:
            hi = el.tmp(imin(hi, iadd(iadd(iadd(ks, qloc), win), ONE)), "hi")
        lse_i = el.tmp(el.elem(lse, (qi, h)), "lse_i")
        d_i = el.tmp(el.elem(d_vec, (qi, h)), "d_i")

        kj = Var("kj", I)
        el.nonneg.add(kj.uid)
        ksc = el.new_scope("loop")
        kb: list = []
        with el.in_block(kb, ksc, loop=True):
          emit_flash_dq_pair(el, q3, k3, v3, g, dq, (qi, h), (kj, h), lse_i, d_i, sc, K_dim, D_dim, elt)
        el.emit(ForRange(kj, lo, hi, ONE, kb, ksc))
      el.emit(If(cmp("ge", b, ZERO), vb_q, []))

    el.index_map((total_q, H), compute_dq, ordered=False)

  dk = None
  dv = None
  if need_k or need_v:
    kv_seg = q_seg if (same_off or off_kv is off_q) else segment_ids.impl(el, off_kv, total_kv)
    dk = el.alloc_array(elt, k3.shape, zero=True, label="vfa_dK") if need_k else None
    dv = el.alloc_array(elt, v3.shape, zero=True, label="vfa_dV") if need_v else None

    def compute_dkv(idx):
      kj, h = idx
      b = el.tmp(cast(el.elem(kv_seg, (kj,)), I), "b")
      vb_kv: list = []
      with el.in_block(vb_kv):
        qs = el.tmp(cast(el.elem(off_q, (b,)), I), "qs")
        qe = el.tmp(cast(el.elem(off_q, (iadd(b, ONE),)), I), "qe")
        ks = el.tmp(cast(el.elem(off_kv, (b,)), I), "ks")
        kloc = el.tmp(isub(kj, ks), "kloc")
        qlo, qhi = qs, qe
        if is_causal:
          qlo = el.tmp(imax(qlo, iadd(qs, kloc)), "qlo")
        if win is not None:
          if not is_causal:
            qlo = el.tmp(imax(qlo, isub(iadd(qs, kloc), win)), "qlo")
          qhi = el.tmp(imin(qhi, iadd(iadd(iadd(qs, kloc), win), ONE)), "qhi")

        qi = Var("qi", I)
        el.nonneg.add(qi.uid)
        qsc = el.new_scope("loop")
        qb: list = []
        with el.in_block(qb, qsc, loop=True):
          emit_flash_dkv_pair(el, q3, k3, v3, g, lse, d_vec, dk, dv, (qi, h), (kj, h), sc, K_dim, D_dim, elt)
        el.emit(ForRange(qi, qlo, qhi, ONE, qb, qsc))
      el.emit(If(cmp("ge", b, ZERO), vb_kv, []))

    el.index_map((total_kv, H), compute_dkv, ordered=False)
  return dq, dk, dv


# ---------------------------------------------------------------------------
# Adaptive 3-tier ragged dispatch & CudaTree irregular tree primitives (#82)
# ---------------------------------------------------------------------------


@libfunction("partition_by_size")
def partition_by_size(el, offsets, block_thresh=1024, warp_thresh=64):
  """Classify CSR segments into ``(heavy_ids, medium_ids, light_ids)`` by length.

  - ``heavy_ids``: segments with ``len >= block_thresh`` (data/block-parallel tier)
  - ``medium_ids``: segments with ``warp_thresh <= len < block_thresh`` (warp/node-parallel tier)
  - ``light_ids``: segments with ``0 < len < warp_thresh`` (thread-per-segment / DFS tier)
  """
  if isinstance(offsets, RaggedArray):
    offsets = offsets.offsets
  offsets = check_ragged_offsets(el, el.as_array(offsets, "offsets"))
  b_th = el.tmp(el.as_index(block_thresh, "block_thresh"), "bth")
  w_th = el.tmp(el.as_index(warp_thresh, "warp_thresh"), "wth")
  n_seg = el.tmp(isub(offsets.shape[0], ONE), "nseg")
  el.nonneg.add(n_seg.uid)

  def _seg_len(idx):
    b = idx[0]
    return isub(cast(el.elem(offsets, (iadd(b, ONE),)), I), cast(el.elem(offsets, (b,)), I))

  lens = el.as_concrete(el.delayed(I, (n_seg,), _seg_len, cost=2))
  ids = el.delayed(Int64, (n_seg,), lambda idx: cast(idx[0], Int64), cost=0)

  heavy_mask = el.delayed(
    ops.Bool, (n_seg,), lambda idx: cmp("ge", el.elem(lens, idx), b_th), roots=el.get_roots(lens), cost=1
  )
  med_mask = el.delayed(
    ops.Bool,
    (n_seg,),
    lambda idx: ops.land(cmp("ge", el.elem(lens, idx), w_th), cmp("lt", el.elem(lens, idx), b_th)),
    roots=el.get_roots(lens),
    cost=2,
  )
  light_mask = el.delayed(
    ops.Bool,
    (n_seg,),
    lambda idx: ops.land(cmp("gt", el.elem(lens, idx), ZERO), cmp("lt", el.elem(lens, idx), w_th)),
    roots=el.get_roots(lens),
    cost=2,
  )

  heavy = el.as_concrete(el.getitem(ids, heavy_mask))
  medium = el.as_concrete(el.getitem(ids, med_mask))
  light = el.as_concrete(el.getitem(ids, light_mask))
  return (heavy, medium, light)


@libfunction("segmented_parfor")
def segmented_parfor(el, body, offsets, block_thresh=1024, warp_thresh=64):
  """Run ``body(seg_id, start, stop)`` across CSR segments using 3-tier adaptive dispatch.

  Separates heavy, medium, and light segments into distinct parallel launches so
  skewed power-law workloads (e.g. one 100k-element segment alongside thousands
  of 20-element segments) execute without GPU warp/SIMD-group starvation.
  """
  if isinstance(offsets, RaggedArray):
    offsets = offsets.offsets
  offsets = check_ragged_offsets(el, el.as_array(offsets, "offsets"))
  heavy, medium, light = partition_by_size.impl(el, offsets, block_thresh, warp_thresh)

  for tier in (heavy, medium, light):
    n_t = tier.shape[0]

    def _run_tier(idx, _tier=tier):
      seg = el.tmp(cast(el.elem(_tier, (idx[0],)), I), "seg")
      s = el.tmp(cast(el.elem(offsets, (seg,)), I), "s")
      e = el.tmp(cast(el.elem(offsets, (iadd(seg, ONE),)), I), "e")
      el.call(body, [cast(seg, Int64), cast(s, Int64), cast(e, Int64)], {})

    el.index_map((n_t,), _run_tier, ordered=False)
  return None


@libfunction("segmented_histogram2d")
def segmented_histogram2d(el, node_ids, bins, grads, hess, n_nodes, n_bins):
  """Fused single-pass 2D ``(grad, hess, count)`` histograms over ``(node_id, bin_id)``.

  Returns ``(g_hist, h_hist, c_hist)``, each of shape ``(n_nodes, n_bins)``.
  Entries with ``node_id < 0`` or ``bin_id < 0`` are ignored cleanly.
  """
  from ..syntax.ir import IndexScatter, ScatterUpdate

  nids = el.as_array(node_ids, "node_ids")
  b = el.as_array(bins, "bins")
  g = el.as_array(grads, "grads")
  h = el.as_array(hess, "hess")
  for arr, nm in ((nids, "node_ids"), (b, "bins"), (g, "grads"), (h, "hess")):
    if arr.rank != 1:
      raise el.error(TypeInferenceError, f"segmented_histogram2d() expects 1-d {nm}, got {describe(arr)}")
  nn = el.tmp(el.as_index(n_nodes, "n_nodes"), "nnodes")
  nb = el.tmp(el.as_index(n_bins, "n_bins"), "nbins")
  el.nonneg.add(nn.uid)
  el.nonneg.add(nb.uid)
  total_slots = el.tmp(ops.imul(nn, nb), "nslots")
  el.nonneg.add(total_slots.uid)

  g_elt = g.elt if g.elt.is_float else Float64
  h_elt = h.elt if h.elt.is_float else Float64
  g_flat = el.alloc_array(g_elt, (total_slots,), zero=True, label="sh_g")
  h_flat = el.alloc_array(h_elt, (total_slots,), zero=True, label="sh_h")
  c_flat = el.alloc_array(Int64, (total_slots,), zero=True, label="sh_c")

  n = nids.shape[0]
  if el.options.bounds_check:
    for other, nm in ((b, "bins"), (g, "grads"), (h, "hess")):
      if not el.dim_equal(n, other.shape[0]):
        el.check(
          cmp("eq", n, other.shape[0]),
          "ValueError",
          f"segmented_histogram2d(): {nm} length ({{1}}) != node_ids length ({{0}})",
          n,
          other.shape[0],
        )

  iv = Var("hi", I)
  el.nonneg.add(iv.uid)
  el.upper[iv.uid] = n
  sc = el.new_scope("loop")
  blk: list = []
  with el.in_block(blk, sc, loop=True, par=el.can_parallel((n,))):
    nid = el.tmp(cast(el.elem(nids, (iv,)), I), "nid")
    bid = el.tmp(cast(el.elem(b, (iv,)), I), "bid")
    ok = el.tmp(
      ops.land(
        ops.land(cmp("ge", nid, ZERO), cmp("lt", nid, nn)),
        ops.land(cmp("ge", bid, ZERO), cmp("lt", bid, nb)),
      ),
      "ok",
    )
    key = el.tmp(ops.select(ok, iadd(ops.imul(nid, nb), bid), ZERO), "hkey")
    gv = el.tmp(cast(el.elem(g, (iv,)), g_elt), "gv")
    hv = el.tmp(cast(el.elem(h, (iv,)), h_elt), "hv")
    updates = [
      ScatterUpdate(g_flat.buf, gv, "add"),
      ScatterUpdate(h_flat.buf, hv, "add"),
      ScatterUpdate(c_flat.buf, Const(1, Int64), "add"),
    ]
  el.emit(IndexScatter((n,), (iv,), blk, total_slots, key, updates, sc, parallel=el.can_parallel((n,)), where=ok))
  for out in (g_flat, h_flat, c_flat):
    el.record_store(out)
  return (
    el.reshape(g_flat, (nn, nb), checked=False),
    el.reshape(h_flat, (nn, nb), checked=False),
    el.reshape(c_flat, (nn, nb), checked=False),
  )


@libfunction("ragged_partition")
def ragged_partition(el, sample_ids, offsets, goes_left):
  """Partition each CSR segment ``[offsets[b], offsets[b+1])`` of ``sample_ids`` into left/right slices.

  ``goes_left`` is a 1-d boolean array aligned with ``sample_ids`` (``goes_left[k]``
  is True if element ``sample_ids[k]`` routes to the left child).
  Returns ``(out_ids, left_counts, right_counts)`` where for each segment ``b``
  with ``[s, e)``, ``out_ids[s : s + left_counts[b]]`` holds the left elements
  and ``out_ids[s + left_counts[b] : e]`` holds the right elements (stable order).
  """
  sids = el.as_concrete(el.as_array(sample_ids, "sample_ids"))
  gl = el.as_concrete(el.as_array(goes_left, "goes_left"))
  if sids.rank != 1:
    raise el.error(TypeInferenceError, f"ragged_partition() expects 1-d sample_ids, got {describe(sids)}")
  if gl.rank != 1:
    raise el.error(TypeInferenceError, f"ragged_partition() expects 1-d goes_left, got {describe(gl)}")
  if isinstance(offsets, RaggedArray):
    offsets = offsets.offsets
  offsets = check_ragged_offsets(el, el.as_array(offsets, "offsets"), sids.shape[0])
  n_seg = el.tmp(isub(offsets.shape[0], ONE), "nseg")
  el.nonneg.add(n_seg.uid)

  out_ids = el.alloc_array(sids.elt, sids.shape, zero=False, label="part_ids")
  left_counts = el.alloc_array(Int64, (n_seg,), zero=False, label="lcnt")
  right_counts = el.alloc_array(Int64, (n_seg,), zero=False, label="rcnt")

  def _part_seg(idx):
    b = idx[0]
    s = el.tmp(cast(el.elem(offsets, (b,)), I), "s")
    e = el.tmp(cast(el.elem(offsets, (iadd(b, ONE),)), I), "e")
    n_l = Var("nl", I)
    el.mutables.add(n_l.uid)
    el.nonneg.add(n_l.uid)
    el.emit(Assign(n_l, ZERO))

    # Pass 1: scatter left items stably
    k1 = Var("k1", I)
    el.nonneg.add(k1.uid)
    sc1 = el.new_scope("loop")
    b1: list = []
    with el.in_block(b1, sc1, loop=True):
      is_l = cast(el.elem(gl, (k1,)), ops.Bool)
      el.emit(
        If(
          is_l,
          [
            Store(out_ids.buf, iadd(s, n_l), el.elem(sids, (k1,))),
            Assign(n_l, iadd(n_l, ONE)),
          ],
          [],
        )
      )
    el.emit(ForRange(k1, s, e, ONE, b1, sc1))

    # Pass 2: scatter right items stably
    n_r = Var("nr", I)
    el.mutables.add(n_r.uid)
    el.nonneg.add(n_r.uid)
    el.emit(Assign(n_r, ZERO))
    mid = el.tmp(iadd(s, n_l), "mid")
    k2 = Var("k2", I)
    el.nonneg.add(k2.uid)
    sc2 = el.new_scope("loop")
    b2: list = []
    with el.in_block(b2, sc2, loop=True):
      is_l = cast(el.elem(gl, (k2,)), ops.Bool)
      el.emit(
        If(
          ops.lnot(is_l),
          [
            Store(out_ids.buf, iadd(mid, n_r), el.elem(sids, (k2,))),
            Assign(n_r, iadd(n_r, ONE)),
          ],
          [],
        )
      )
    el.emit(ForRange(k2, s, e, ONE, b2, sc2))

    el.emit(Store(left_counts.buf, b, cast(n_l, Int64)))
    el.emit(Store(right_counts.buf, b, cast(n_r, Int64)))

  el.index_map((n_seg,), _part_seg, ordered=False)
  el.record_store(out_ids)
  el.record_store(left_counts)
  el.record_store(right_counts)
  return (out_ids, left_counts, right_counts)
