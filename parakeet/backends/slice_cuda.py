"""Cooperative CUDA execution for the subranges of a split slice accumulation."""

from __future__ import annotations

from ..syntax import ir
from ..transforms.algebraic_properties import analyze_combiner_ir
from .cfamily import defined_vars, used_vars


def _shuffle_combiner(loop, seed):
  """Recover a binary accumulation with a proven neutral seed for empty lanes."""
  if not loop.simd or not loop.reduction or not isinstance(seed, ir.Assign) or not isinstance(seed.value, ir.Const):
    return None
  acc = seed.var
  # Other carried fields require their own shuffles. Preserve the general
  # schedule until we can prove and lower the whole state together.
  carried = loop.reduction[1]
  fields = tuple(carried) if isinstance(carried, (list, tuple)) else (carried,)
  if fields != (acc,) or acc.type.bits not in (32, 64):
    return None
  stmts = [s for s in loop.body if not isinstance(s, (ir.Comment, ir.ReleaseScope))]
  if not stmts or not all(isinstance(s, ir.Assign) for s in stmts):
    return None
  last = stmts[-1]
  if last.var is not acc or not isinstance(last.value, ir.Prim) or len(last.value.args) != 2:
    return None
  if acc.uid in defined_vars(stmts[:-1]) or acc.uid in used_vars(stmts[:-1]):
    return None
  a, b = last.value.args
  if a is not acc or b.type != acc.type or any(x is acc for x in ir.walk_expr(b)):
    return None
  rhs = ir.Var("peer", acc.type)
  combine = ir.Prim(last.value.op, (acc, rhs), acc.type)
  laws = analyze_combiner_ir([], [acc], [rhs], [combine])
  if len(laws) != 1 or not (laws[0].associative and laws[0].commutative and laws[0].identity == (seed.value.value,)):
    return None
  return acc, rhs, combine


def _unit_range(loop):
  return (
    isinstance(loop.step, ir.Const)
    and loop.step.value == 1
    and isinstance(loop.start, ir.Const)
    and loop.start.value == 0
  )


def emit_warp_slices(em, body, lines):
  """Use one warp for each subrange when all feature loops are independent.

  The tiling pass constructs the initialization and update loops with a
  private slice per subrange. Each lane owns the same columns throughout.
  Scalar checks and the serial row loop remain uniform across the warp.
  """
  top = [s for s in body if isinstance(s, ir.ForRange)]
  if len(top) < 2 or any(not _unit_range(s) for s in top[:-1]):
    return False
  rows = top[-1]
  if not isinstance(rows.step, ir.Const) or rows.step.value != 1:
    return False
  columns = set()
  reductions = {}
  for s in top[:-1]:
    stores = [st for st in s.body if isinstance(st, ir.Store)]
    if len(stores) != 1 or any(not isinstance(st, (ir.Store, ir.Assign, ir.ReleaseScope, ir.Comment)) for st in s.body):
      return False
    columns.add(stores[0].buf.uid)
  for i, s in enumerate(rows.body):
    if not isinstance(s, ir.ForRange):
      if any(isinstance(st, (ir.Store, ir.ForRange, ir.While)) for st in ir.walk_stmts([s])):
        return False
      continue
    if not _unit_range(s) or any(
      not isinstance(st, (ir.Assign, ir.Store, ir.ReleaseScope, ir.Comment)) for st in s.body
    ):
      return False
    # Only the accumulator may carry a lane-local value into uniform code.
    local = set(defined_vars(s.body)) | {s.var.uid}
    outside = rows.body[:i] + rows.body[i + 1 :]
    escapes = local.intersection(used_vars(outside))
    stores = [st for st in s.body if isinstance(st, ir.Store)]
    if stores:
      if escapes or s.reduction:
        return False
      if len(stores) != 1 or stores[0].buf.uid not in columns:
        return False
    else:
      combine = _shuffle_combiner(s, rows.body[i - 1] if i else None)
      if combine is None or escapes - {combine[0].uid}:
        return False
      reductions[s] = combine
  if not reductions:
    return False

  def striped(s, indent):
    pad = "  " * indent
    j = s.var.name
    lines.append(f"{pad}#pragma unroll 4")
    lines.append(f"{pad}for ({j} = parakeet_lane; {j} < {em.expr(s.stop)}; {j} += 32) {{")
    em.block(s.body, lines, indent + 1)
    lines.append(f"{pad}}}")
    if s in reductions:
      acc, rhs, combine = reductions[s]
      lines.append(f"{pad}#pragma unroll")
      lines.append(f"{pad}for (int delta = 16; delta > 0; delta >>= 1) {{")
      lines.append(f"{pad}  const {em.ctype(rhs.type)} {rhs.name} = parakeet_shfl_down({acc.name}, delta);")
      lines.append(f"{pad}  {acc.name} = {em.expr(combine)};")
      lines.append(f"{pad}}}")
      lines.append(f"{pad}{acc.name} = parakeet_shfl_bcast({acc.name}, 0);")

  lines.append("    const int parakeet_lane = threadIdx.x & 31;")
  for s in body:
    if s is rows:
      iv = s.var.name
      lines.append(f"    for ({iv} = {em.expr(s.start)}; {iv} < {em.expr(s.stop)}; ++{iv}) {{")
      for st in s.body:
        if isinstance(st, ir.ForRange):
          striped(st, 3)
        else:
          em.stmt(st, lines, 3)
      lines.append("    }")
    elif isinstance(s, ir.ForRange):
      striped(s, 2)
    elif isinstance(s, ir.Store):
      lines.append("    if (parakeet_lane == 0) {")
      em.stmt(s, lines, 3)
      lines.append("    }")
    else:
      em.stmt(s, lines, 2)
  return True
