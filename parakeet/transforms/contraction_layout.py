"""Properties of a staged IndexTile contraction shared by the scheduler and emitters."""

from ..ndtypes import Float32
from ..syntax import ir


def match_matrix_unit_plan(plan: ir.SharedTilePlan) -> tuple[int, int, ir.Fold, float] | None:
  """Return ``(row_stage_idx, col_stage_idx, fold, init_float)`` when ``plan``
  is a float32 sum-of-products contraction eligible for hardware matrix-unit
  tiling (Metal ``simdgroup_matrix`` or CUDA ``nvcuda::wmma``)."""
  if plan.has_mixed_loads or len(plan.stages) != 2 or len(plan.mixed_folds) != 1:
    return None
  if set(plan.stage_sides) != {"row", "col"}:
    return None
  row_idx = plan.stage_sides.index("row")
  col_idx = plan.stage_sides.index("col")
  if plan.stages[row_idx].buf.type.elt != Float32 or plan.stages[col_idx].buf.type.elt != Float32:
    return None
  f = plan.mixed_folds[0]
  if f.op != "add" or f.combine or f.carries or f.a.type != Float32:
    return None
  if not isinstance(f.init, ir.Const):
    return None
  # Resolve straight-line Assigns inside mixed_body and confirm f.value == row_sv * col_sv
  defs: dict[int, ir.Expr] = {}
  for s in plan.mixed_body:
    if isinstance(s, ir.Comment):
      continue
    if not isinstance(s, ir.Assign):
      return None
    defs[s.var.uid] = s.value

  def unwrap(e: ir.Expr, depth: int = 8) -> ir.Expr:
    while depth > 0:
      if isinstance(e, ir.Cast) and e.type == Float32:
        e = e.arg
      elif isinstance(e, ir.Var) and e.uid in defs:
        e = defs[e.uid]
      else:
        break
      depth -= 1
    return e

  val = unwrap(f.value)
  if not isinstance(val, ir.Prim) or val.op != "mul" or len(val.args) != 2:
    return None
  a = unwrap(val.args[0])
  b = unwrap(val.args[1])
  if not (isinstance(a, ir.Var) and isinstance(b, ir.Var)):
    return None
  want = {plan.stage_vars[row_idx].uid, plan.stage_vars[col_idx].uid}
  if {a.uid, b.uid} != want:
    return None
  return row_idx, col_idx, f, float(f.init.value)
