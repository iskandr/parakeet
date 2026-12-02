"""Recover matrix address descriptors from the staged Index operator's access functions."""

from ..syntax import ir
from ..syntax.ops import I
from ..transforms.analysis import IndexFacts


def matrix_layout(indices, address, assignments, scalars):
  """Describe base, row stride and column stride as constants or ABI scalar fields."""
  defs = {s.var.uid: s.value for s in assignments if isinstance(s, ir.Assign)}
  terms = IndexFacts(defs).affine(address)
  # Normalization may remove narrowing integer casts. Only use index-width arithmetic.
  if any(x.type != I or isinstance(x, ir.Cast) for e in [address, *defs.values()] for x in ir.walk_expr(e)):
    return None
  lanes = [("v", var.uid) for var in indices]
  context = {("v", v.uid): v.name for v in scalars if v.type == I}
  parts = [("c", 0)] * (1 + len(indices))
  for factors, coeff in terms.terms:
    lane = [x for x in factors if x in lanes]
    other = [x for x in factors if x not in lanes]
    if len(lane) > 1 or len(other) > 3:
      return None
    slot = 1 + lanes.index(lane[0]) if lane else 0
    if parts[slot] != ("c", 0):
      return None
    if not other:
      parts[slot] = ("c", coeff)
    elif len(other) == 1 and coeff == 1 and other[0] in context:
      parts[slot] = ("v", context[other[0]])
    elif coeff > 0 and all(f in context for f in other):
      parts[slot] = ("product", (coeff, tuple(context[f] for f in other)))
    else:
      return None
  return tuple(parts)


def _unwrap(expr: ir.Expr, defs: dict[int, ir.Expr], depth: int = 8) -> ir.Expr:
  while depth > 0 and isinstance(expr, ir.Var) and expr.uid in defs:
    expr = defs[expr.uid]
    depth -= 1
  return expr


def _match_gemm_epilogue(expr: ir.Expr, fold_result: ir.Var, dtype, defs: dict[int, ir.Expr]):
  """Match either a direct GEMM store or ``gemm + bias[n]``.

  Returns ``(matched, bias_load)`` where ``bias_load`` is ``None`` for a pure
  GEMM and an :class:`ir.Load` of element type ``dtype`` for a fused bias add.
  """
  from ..ndtypes import Float32

  def is_fold_term(e: ir.Expr) -> bool:
    e = _unwrap(e, defs)
    if dtype.low_precision:
      return isinstance(e, ir.Cast) and e.type == dtype and _unwrap(e.arg, defs) is fold_result
    return e is fold_result or (isinstance(e, ir.Cast) and e.type == Float32 and _unwrap(e.arg, defs) is fold_result)

  def match_bias_load(e: ir.Expr, *, widened: bool) -> ir.Load | None:
    e = _unwrap(e, defs)
    if widened and dtype.low_precision:
      if not (isinstance(e, ir.Cast) and e.type == Float32):
        return None
      e = _unwrap(e.arg, defs)
    return e if isinstance(e, ir.Load) and e.buf.type.elt == dtype else None

  v = _unwrap(expr, defs)
  if is_fold_term(v):
    return True, None
  # Case 1: cast-then-add (e.g. half(acc) + bias) or fp32 acc + bias.
  if isinstance(v, ir.Prim) and v.op == "add" and len(v.args) == 2 and v.type == dtype:
    for lhs, rhs in ((v.args[0], v.args[1]), (v.args[1], v.args[0])):
      if is_fold_term(lhs) and (load := match_bias_load(rhs, widened=False)) is not None:
        return True, load
  # Case 2: fp32-accumulated bias cast to half (half(acc + float32(bias))).
  if dtype.low_precision and isinstance(v, ir.Cast) and v.type == dtype:
    inner = _unwrap(v.arg, defs)
    if isinstance(inner, ir.Prim) and inner.op == "add" and len(inner.args) == 2 and inner.type == Float32:
      for lhs, rhs in ((inner.args[0], inner.args[1]), (inner.args[1], inner.args[0])):
        if _unwrap(lhs, defs) is fold_result and (load := match_bias_load(rhs, widened=True)) is not None:
          return True, load
  return False, None


def attach_low_precision_gemm(kernel, *, tensor_cores: bool = False, blas: bool = True):
  """Describe a direct half-storage (or bias-epilogue) contraction with a float32 accumulator."""
  if not blas:
    return
  from ..ndtypes import Float32
  from ..transforms.contraction_layout import match_matrix_unit_plan

  plan = kernel.loop.shared_tile
  meta = kernel.extra["tiled"]
  if "dense_gemm" in meta or plan.row_fold is not None or plan.pre_checks or kernel.errors or len(plan.index) > 8:
    return
  matched = match_matrix_unit_plan(plan)
  if not matched:
    return
  row, col, fold, initial = matched
  if initial != 0 or len(plan.reduce.shape) != 1:
    return
  assignments = [s for s in (*plan.before, *plan.after) if not isinstance(s, ir.Comment)]
  if not assignments or not isinstance(assignments[-1], ir.Store):
    return
  output = assignments.pop()
  dtype = output.buf.type.elt
  if (not dtype.low_precision and dtype != Float32) or output.atomic:
    return
  if any(not isinstance(s, ir.Assign) for s in assignments):
    return
  defs = {s.var.uid: s.value for s in assignments}
  ok, bias_load = _match_gemm_epilogue(output.value, fold.result, dtype, defs)
  if not ok or (dtype == Float32 and bias_load is None):
    return
  # Reject any extra memory loads in the epilogue.
  exprs = [*(s.value for s in assignments), output.value]
  loads = [x for e in exprs for x in ir.walk_expr(e) if isinstance(x, ir.Load)]
  if bias_load is None:
    if loads:
      return
  elif len(loads) != 1 or loads[0] is not bias_load or bias_load.buf.uid == output.buf.uid:
    return
  index_assigns = [s for s in assignments if s.var.type == I]
  bias_desc = None
  if bias_load is not None:
    bias_layout = matrix_layout(plan.index, bias_load.index, index_assigns, kernel.scalars)
    if bias_layout is None:
      return
    # Bias must be a 1D vector broadcast along output columns N (zero stride on all other axes).
    if any(part != ("c", 0) for part in bias_layout[1:-1]):
      return
    col_stride = bias_layout[-1]
    if col_stride == ("c", 0) or (col_stride[0] == "c" and col_stride[1] != 1):
      return
    bias_desc = (kernel.bufs.index(bias_load.buf), (bias_layout[0], col_stride))
  k = plan.reduce.shape[0]
  if not isinstance(k, ir.Const) and (not isinstance(k, ir.Var) or k not in kernel.scalars):
    return
  operands, layouts = [], []
  for position, stage in enumerate((plan.stages[row], plan.stages[col])):
    value = stage.value
    if dtype.low_precision:
      if not (isinstance(value, ir.Cast) and value.type == Float32 and isinstance(value.arg, ir.Load)):
        return
      load = value.arg
    else:
      if not isinstance(value, ir.Load):
        return
      load = value
    if load.buf.type.elt != dtype or any(not isinstance(s, ir.Assign) or s.var.type != I for s in stage.body):
      return
    axes = stage.index if position == 0 else stage.index[::-1]
    layouts.append(matrix_layout((*plan.index[:-2], *axes), load.index, stage.body, kernel.scalars))
    operands.append(load.buf)
  layouts.append(matrix_layout(plan.index, output.index, index_assigns, kernel.scalars))
  if any(layout is None for layout in layouts):
    return
  meta["dense_gemm"] = ([kernel.bufs.index(v) for v in (*operands, output.buf)], layouts)
  meta["gemm_storage"] = ("float32" if tensor_cores else "float32_exact") if dtype == Float32 else dtype.name
  meta["gemm_k"] = ("c", int(k.value)) if isinstance(k, ir.Const) else ("v", k.name)
  if bias_desc is not None:
    meta["gemm_bias"] = bias_desc
