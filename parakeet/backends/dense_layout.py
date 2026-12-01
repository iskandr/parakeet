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
