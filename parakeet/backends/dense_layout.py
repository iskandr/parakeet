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


def attach_low_precision_gemm(kernel):
  """Describe a direct half-storage contraction with a float32 accumulator."""
  from ..ndtypes import Float32
  from ..transforms.contraction_layout import match_matrix_unit_plan

  plan = kernel.loop.shared_tile
  if plan.row_fold is not None or plan.pre_checks or kernel.errors or len(plan.index) > 8:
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
  v = output.value
  if (
    not dtype.low_precision
    or output.atomic
    or not isinstance(v, ir.Cast)
    or v.type != dtype
    or v.arg is not fold.result
  ):
    return
  if any(not isinstance(s, ir.Assign) or s.var.type != I for s in assignments):
    return
  k = plan.reduce.shape[0]
  if not isinstance(k, ir.Const) and (not isinstance(k, ir.Var) or k not in kernel.scalars):
    return
  operands, layouts = [], []
  for position, stage in enumerate((plan.stages[row], plan.stages[col])):
    value = stage.value
    if not (isinstance(value, ir.Cast) and value.type == Float32 and isinstance(value.arg, ir.Load)):
      return
    load = value.arg
    if load.buf.type.elt != dtype or any(not isinstance(s, ir.Assign) or s.var.type != I for s in stage.body):
      return
    axes = stage.index if position == 0 else stage.index[::-1]
    layouts.append(matrix_layout((*plan.index[:-2], *axes), load.index, stage.body, kernel.scalars))
    operands.append(load.buf)
  layouts.append(matrix_layout(plan.index, output.index, assignments, kernel.scalars))
  if any(layout is None for layout in layouts):
    return
  meta = kernel.extra["tiled"]
  meta["dense_gemm"] = ([kernel.bufs.index(v) for v in (*operands, output.buf)], layouts)
  meta["gemm_storage"] = dtype.name
  meta["gemm_k"] = ("c", int(k.value)) if isinstance(k, ir.Const) else ("v", k.name)
