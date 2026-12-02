"""Properties of a staged IndexTile contraction shared by the scheduler and emitters."""

from ..ndtypes import BFloat16, Float16, Float32, ScalarType
from ..syntax import ir


def match_low_precision_stage(stage: ir.TileStage) -> tuple[ScalarType, ir.Expr, set[int]] | None:
  """Return ``(low_dtype, inner_expr, skip_assign_uids)`` when ``stage`` computes a
  ``float16`` or ``bfloat16`` value widened to ``float32``.

  Matches both direct loads (``float32(a[idx])``) and fused low-precision
  prologues (e.g. ``float32(max(a[idx], 0.0:float16))``), returning the
  unwidened low-precision expression and any dead widening ``Assign`` UIDs in
  ``stage.body`` that can be omitted when storing natively as 16-bit in SMEM.
  """
  if stage.buf.type.elt != Float32:
    return None
  val = stage.value
  if isinstance(val, ir.Cast) and val.type == Float32 and val.arg.type in (Float16, BFloat16):
    return val.arg.type, val.arg, set()
  # Unwrap straight-line Assigns in stage.body (reject if control flow is present).
  if any(not isinstance(s, (ir.Assign, ir.Comment)) for s in stage.body):
    return None
  defs = {s.var.uid: s.value for s in stage.body if isinstance(s, ir.Assign)}
  use_counts: dict[int, int] = {}
  for s in stage.body:
    if isinstance(s, ir.Assign):
      for x in ir.walk_expr(s.value):
        if isinstance(x, ir.Var):
          use_counts[x.uid] = use_counts.get(x.uid, 0) + 1
  skip: set[int] = set()
  cur = val
  for _ in range(8):
    if isinstance(cur, ir.Cast) and cur.type == Float32 and cur.arg.type in (Float16, BFloat16):
      return cur.arg.type, cur.arg, skip
    if isinstance(cur, ir.Var) and cur.uid in defs:
      nxt = defs[cur.uid]
      if use_counts.get(cur.uid, 0) == 0:
        skip.add(cur.uid)
      cur = nxt
    else:
      break
  return None


def match_matrix_unit_precision(plan: ir.SharedTilePlan, row_idx: int, col_idx: int) -> str:
  """Return ``'float16'``, ``'bfloat16'``, or ``'float32'`` for a matched matrix-unit plan.

  When both row and col stages produce values of the same low-precision type
  (``float16`` or ``bfloat16``) widened to ``float32``, the contraction can
  execute natively on Ampere+ ``mma.sync.aligned.m16n8k16`` with exact IEEE
  ``f16``/``bf16`` multiply and ``f32`` accumulate.
  """
  row_lp = match_low_precision_stage(plan.stages[row_idx])
  col_lp = match_low_precision_stage(plan.stages[col_idx])
  if row_lp is not None and col_lp is not None and row_lp[0] == col_lp[0]:
    return row_lp[0].name
  return "float32"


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
