"""Recover matrix address descriptors from the staged Index operator's access functions."""

from __future__ import annotations

import math

from ..ndtypes import ScalarType
from ..syntax import ir
from ..transforms.analysis import IndexFacts


def _is_index_int(t) -> bool:
  return isinstance(t, ScalarType) and t.kind == "i" and t.bits == 64


def _strip_index_casts(expr: ir.Expr) -> ir.Expr:
  """Strip no-op casts between index-width 64-bit signed integer types (``int64`` <-> ``int64?``)."""
  if isinstance(expr, ir.Cast):
    if _is_index_int(expr.type) and _is_index_int(expr.arg.type):
      return _strip_index_casts(expr.arg)
    return expr
  if isinstance(expr, ir.Prim):
    args = tuple(_strip_index_casts(a) for a in expr.args)
    if args != expr.args:
      return ir.Prim(expr.op, args, expr.type)
  return expr


def _expand_mod_expr(expr: ir.Expr) -> ir.Expr:
  """Rewrite ``mod(x, d)`` to ``x - floordiv(x, d) * d`` so divmod reshape indices cancel."""
  expr = _strip_index_casts(expr)
  if isinstance(expr, ir.Prim):
    args = tuple(_expand_mod_expr(a) for a in expr.args)
    if expr.op == "mod" and len(args) == 2:
      x, d = args
      q = ir.Prim("floordiv", (x, d), expr.type)
      return ir.Prim("sub", (x, ir.Prim("mul", (q, d), expr.type)), expr.type)
    if args != expr.args:
      return ir.Prim(expr.op, args, expr.type)
  return expr


def matrix_layout(indices, address, assignments, scalars):
  """Describe base, row stride and column stride as constants or ABI scalar fields."""
  defs = {s.var.uid: _expand_mod_expr(s.value) for s in assignments if isinstance(s, ir.Assign)}
  norm_addr = _expand_mod_expr(address)
  # Normalization may remove narrowing integer casts. Only use index-width arithmetic.
  if any(
    not _is_index_int(x.type) or isinstance(x, ir.Cast) for e in [norm_addr, *defs.values()] for x in ir.walk_expr(e)
  ):
    return None
  terms = IndexFacts(defs).affine(norm_addr)
  lanes = [("v", var.uid) for var in indices]
  context = {("v", v.uid): v.name for v in scalars if _is_index_int(v.type)}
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


def _is_const_close(expr: ir.Expr, target: float, defs: dict[int, ir.Expr], *, tol: float = 1e-3) -> bool:
  e = _unwrap(expr, defs)
  if isinstance(e, ir.Cast):
    e = _unwrap(e.arg, defs)
  return isinstance(e, ir.Const) and isinstance(e.value, (int, float)) and abs(float(e.value) - target) <= tol


def _same_expr(a: ir.Expr, b: ir.Expr, defs: dict[int, ir.Expr], depth: int = 12) -> bool:
  if depth <= 0:
    return False
  a = _unwrap(a, defs)
  b = _unwrap(b, defs)
  if a is b:
    return True
  if type(a) is not type(b):
    return False
  if isinstance(a, ir.Var):
    return a.uid == b.uid
  if isinstance(a, ir.Const):
    return a.type == b.type and a.value == b.value
  if isinstance(a, ir.Cast):
    return a.type == b.type and _same_expr(a.arg, b.arg, defs, depth - 1)
  if isinstance(a, ir.Load):
    return a.buf.uid == b.buf.uid and _same_expr(a.index, b.index, defs, depth - 1)
  if isinstance(a, ir.Prim):
    return (
      a.op == b.op
      and a.type == b.type
      and len(a.args) == len(b.args)
      and all(_same_expr(x, y, defs, depth - 1) for x, y in zip(a.args, b.args, strict=True))
    )
  return False


def _flatten_mul(expr: ir.Expr, defs: dict[int, ir.Expr], depth: int = 8) -> list[ir.Expr]:
  e = _unwrap(expr, defs)
  if depth > 0 and isinstance(e, ir.Prim) and e.op == "mul" and len(e.args) == 2:
    return _flatten_mul(e.args[0], defs, depth - 1) + _flatten_mul(e.args[1], defs, depth - 1)
  return [e]


def _strip_relu(expr: ir.Expr, defs: dict[int, ir.Expr]) -> ir.Expr | None:
  """If ``expr`` computes ``relu(x)``, return ``x``; otherwise ``None``."""
  v = _unwrap(expr, defs)
  if isinstance(v, ir.Prim) and v.op == "max" and len(v.args) == 2:
    if _is_const_close(v.args[1], 0.0, defs, tol=0.0):
      return v.args[0]
    if _is_const_close(v.args[0], 0.0, defs, tol=0.0):
      return v.args[1]
  if isinstance(v, ir.Prim) and v.op == "select" and len(v.args) == 3:
    cond = _unwrap(v.args[0], defs)
    if isinstance(cond, ir.Prim) and len(cond.args) == 2:
      if cond.op in ("gt", "ge") and _is_const_close(cond.args[1], 0.0, defs, tol=0.0):
        if _same_expr(v.args[1], cond.args[0], defs) and _is_const_close(v.args[2], 0.0, defs, tol=0.0):
          return v.args[1]
      elif cond.op in ("lt", "le") and _is_const_close(cond.args[1], 0.0, defs, tol=0.0):
        if _same_expr(v.args[2], cond.args[0], defs) and _is_const_close(v.args[1], 0.0, defs, tol=0.0):
          return v.args[2]
  return None


def _is_scaled_cube(expr: ir.Expr, x: ir.Expr, defs: dict[int, ir.Expr]) -> bool:
  """Check whether ``expr`` matches ``0.044715 * x * x * x`` (or ``0.044715 * pow(x, 3)``)."""
  factors = _flatten_mul(expr, defs)
  const_hit = False
  x_power = 0
  for f in factors:
    if not const_hit and _is_const_close(f, 0.044715, defs, tol=1e-3):
      const_hit = True
    elif _same_expr(f, x, defs):
      x_power += 1
    elif (
      isinstance(f, ir.Prim)
      and f.op == "pow"
      and len(f.args) == 2
      and _same_expr(f.args[0], x, defs)
      and _is_const_close(f.args[1], 3.0, defs, tol=0.0)
    ):
      x_power += 3
    else:
      return False
  return const_hit and x_power == 3


def _strip_gelu(expr: ir.Expr, defs: dict[int, ir.Expr]) -> ir.Expr | None:
  """If ``expr`` computes tanh-approx or exact erf GELU(x), return ``x``; otherwise ``None``."""
  factors = _flatten_mul(expr, defs)
  if len(factors) < 3:
    return None
  half_idx = next((i for i, f in enumerate(factors) if _is_const_close(f, 0.5, defs, tol=1e-5)), None)
  if half_idx is None:
    return None
  rest = [f for i, f in enumerate(factors) if i != half_idx]
  if len(rest) != 2:
    return None

  sqrt_2_over_pi = math.sqrt(2.0 / math.pi)  # 0.7978845608...
  inv_sqrt_2 = 1.0 / math.sqrt(2.0)  # 0.7071067811...
  sqrt_2 = math.sqrt(2.0)  # 1.4142135623...

  for x_cand, one_plus_act in ((rest[0], rest[1]), (rest[1], rest[0])):
    opa = _unwrap(one_plus_act, defs)
    if not (isinstance(opa, ir.Prim) and opa.op == "add" and len(opa.args) == 2):
      continue
    act_expr: ir.Expr | None = None
    if _is_const_close(opa.args[0], 1.0, defs, tol=1e-5):
      act_expr = _unwrap(opa.args[1], defs)
    elif _is_const_close(opa.args[1], 1.0, defs, tol=1e-5):
      act_expr = _unwrap(opa.args[0], defs)
    if act_expr is None or not isinstance(act_expr, ir.Prim) or len(act_expr.args) != 1:
      continue

    # Case 1: Tanh-approximated GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    if act_expr.op == "tanh":
      inner = _unwrap(act_expr.args[0], defs)
      if isinstance(inner, ir.Prim) and inner.op == "mul" and len(inner.args) == 2:
        poly: ir.Expr | None = None
        if _is_const_close(inner.args[0], sqrt_2_over_pi, defs, tol=1e-3):
          poly = _unwrap(inner.args[1], defs)
        elif _is_const_close(inner.args[1], sqrt_2_over_pi, defs, tol=1e-3):
          poly = _unwrap(inner.args[0], defs)
        if poly is not None and isinstance(poly, ir.Prim) and poly.op == "add" and len(poly.args) == 2:
          for lin, cub in ((poly.args[0], poly.args[1]), (poly.args[1], poly.args[0])):
            if _same_expr(lin, x_cand, defs) and _is_scaled_cube(cub, x_cand, defs):
              return x_cand

    # Case 2: Exact erf GELU: 0.5 * x * (1 + erf(x * (1/sqrt(2)))) or erf(x / sqrt(2))
    if act_expr.op == "erf":
      arg = _unwrap(act_expr.args[0], defs)
      if isinstance(arg, ir.Prim) and len(arg.args) == 2:
        if arg.op == "mul":
          for lhs, rhs in ((arg.args[0], arg.args[1]), (arg.args[1], arg.args[0])):
            if _same_expr(lhs, x_cand, defs) and _is_const_close(rhs, inv_sqrt_2, defs, tol=1e-3):
              return x_cand
        elif arg.op == "div":
          if _same_expr(arg.args[0], x_cand, defs) and _is_const_close(arg.args[1], sqrt_2, defs, tol=1e-3):
            return x_cand
  return None


def _match_linear_term(expr: ir.Expr, fold_result: ir.Var, dtype, defs: dict[int, ir.Expr]):
  """Match either ``fold_result`` or ``fold_result + bias[n]`` (with optional low-precision casts)."""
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
  # Case 3: widened fp32 expression inside fp32 activation before narrowing cast.
  if dtype.low_precision and v.type == Float32:
    if v is fold_result:
      return True, None
    if isinstance(v, ir.Prim) and v.op == "add" and len(v.args) == 2:
      for lhs, rhs in ((v.args[0], v.args[1]), (v.args[1], v.args[0])):
        if _unwrap(lhs, defs) is fold_result and (load := match_bias_load(rhs, widened=True)) is not None:
          return True, load
  return False, None


def match_gemm_epilogue(expr: ir.Expr, fold_result: ir.Var, dtype, defs: dict[int, ir.Expr]):
  """Match direct GEMM, ``gemm + bias[n]``, and native ``relu``/``gelu`` epilogues.

  Returns ``(matched, bias_load, epilogue)`` where ``epilogue`` is one of
  ``"none"``, ``"relu"``, or ``"gelu"``.
  """
  ok, bias_load = _match_linear_term(expr, fold_result, dtype, defs)
  if ok:
    return True, bias_load, "none"

  v = _unwrap(expr, defs)
  candidates = [v]
  # Also inspect inside a narrowing cast from fp32 activation -> low-precision output.
  if dtype.low_precision and isinstance(v, ir.Cast) and v.type == dtype:
    candidates.append(_unwrap(v.arg, defs))

  for cand in candidates:
    inner = _strip_relu(cand, defs)
    if inner is not None:
      ok_r, bias_r = _match_linear_term(inner, fold_result, dtype, defs)
      if ok_r:
        return True, bias_r, "relu"
    inner = _strip_gelu(cand, defs)
    if inner is not None:
      ok_g, bias_g = _match_linear_term(inner, fold_result, dtype, defs)
      if ok_g:
        return True, bias_g, "gelu"

  return False, None, "none"


def _match_gemm_epilogue(expr: ir.Expr, fold_result: ir.Var, dtype, defs: dict[int, ir.Expr]):
  """Backwards-compatible wrapper returning ``(matched, bias_load)`` for pure/bias GEMMs."""
  ok, bias_load, epilogue = match_gemm_epilogue(expr, fold_result, dtype, defs)
  if not ok or epilogue != "none":
    return False, None
  return True, bias_load


def _const_int(expr: ir.Expr) -> int | None:
  return int(expr.value) if isinstance(expr, ir.Const) and isinstance(expr.value, int) else None


def _const_batch(dims: tuple[ir.Expr, ...]) -> int | None:
  if not dims:
    return 1
  prod = 1
  for d in dims:
    v = _const_int(d)
    if v is None:
      return None
    prod *= v
  return prod


def _flatten_add_terms(expr: ir.Expr, dtype, defs: dict[int, ir.Expr], depth: int = 8) -> list[ir.Expr]:
  e = _unwrap(expr, defs)
  if depth > 0 and isinstance(e, ir.Prim) and e.op == "add" and len(e.args) == 2 and e.type == dtype:
    return _flatten_add_terms(e.args[0], dtype, defs, depth - 1) + _flatten_add_terms(e.args[1], dtype, defs, depth - 1)
  return [e]


def _match_additive_loads(expr: ir.Expr, fold_result: ir.Var, dtype, defs: dict[int, ir.Expr]):
  """Match ``fold_result + load_0 + ... + load_k`` (up to 2 loads: bias and/or residual)."""
  from ..ndtypes import Float32

  def is_fold_term(e: ir.Expr) -> bool:
    e = _unwrap(e, defs)
    if dtype.low_precision:
      return isinstance(e, ir.Cast) and e.type == dtype and _unwrap(e.arg, defs) is fold_result
    return e is fold_result or (isinstance(e, ir.Cast) and e.type == Float32 and _unwrap(e.arg, defs) is fold_result)

  def match_load(e: ir.Expr, *, widened: bool) -> ir.Load | None:
    e = _unwrap(e, defs)
    if widened and dtype.low_precision:
      if not (isinstance(e, ir.Cast) and e.type == Float32):
        return None
      e = _unwrap(e.arg, defs)
    return e if isinstance(e, ir.Load) and e.buf.type.elt == dtype else None

  def parse_terms(terms: list[ir.Expr], *, widened: bool) -> tuple[bool, list[ir.Load]]:
    fold_hits = 0
    loads: list[ir.Load] = []
    for t in terms:
      if widened and dtype.low_precision:
        if _unwrap(t, defs) is fold_result:
          fold_hits += 1
          continue
      elif is_fold_term(t):
        fold_hits += 1
        continue
      ld = match_load(t, widened=widened)
      if ld is None:
        return False, []
      loads.append(ld)
    if fold_hits != 1 or len(loads) > 2:
      return False, []
    return True, loads

  v = _unwrap(expr, defs)
  if is_fold_term(v):
    return True, []
  # Case 1: cast-then-add (e.g. half(acc) + bias + res) or fp32 acc + bias + res.
  if isinstance(v, ir.Prim) and v.op == "add" and len(v.args) == 2 and v.type == dtype:
    ok, loads = parse_terms(_flatten_add_terms(v, dtype, defs), widened=False)
    if ok:
      return True, loads
  # Case 2: fp32-accumulated sum cast to half (half(acc + float32(bias) + float32(res))).
  if dtype.low_precision and isinstance(v, ir.Cast) and v.type == dtype:
    inner = _unwrap(v.arg, defs)
    if isinstance(inner, ir.Prim) and inner.op == "add" and len(inner.args) == 2 and inner.type == Float32:
      ok, loads = parse_terms(_flatten_add_terms(inner, Float32, defs), widened=True)
      if ok:
        return True, loads
  # Case 3: widened fp32 expression inside fp32 activation before narrowing cast.
  if dtype.low_precision and v.type == Float32:
    if v is fold_result:
      return True, []
    if isinstance(v, ir.Prim) and v.op == "add" and len(v.args) == 2:
      ok, loads = parse_terms(_flatten_add_terms(v, Float32, defs), widened=True)
      if ok:
        return True, loads
  return False, []


def _extract_stage_load(stage: ir.TileStage, dtype) -> tuple[ir.Load, list[ir.Assign]] | None:
  """Unwrap a stage's element load (even when bound in ``stage.body``) and return its index assigns."""
  from ..ndtypes import Float32

  local_defs: dict[int, ir.Expr] = {}
  assigns: list[ir.Assign] = []
  for s in stage.body:
    if isinstance(s, ir.Comment):
      continue
    if not isinstance(s, ir.Assign):
      return None
    local_defs[s.var.uid] = s.value
    assigns.append(s)

  val: ir.Expr = stage.value
  for _ in range(8):
    if dtype.low_precision and isinstance(val, ir.Cast) and val.type == Float32:
      val = val.arg
    elif isinstance(val, ir.Var) and val.uid in local_defs:
      val = local_defs[val.uid]
    else:
      break
  if not isinstance(val, ir.Load) or val.buf.type.elt != dtype:
    return None

  # Ensure stage.body contains no extra loads beyond the matched load.
  for s in assigns:
    if s.value is val:
      continue
    if any(isinstance(x, ir.Load) for x in ir.walk_expr(s.value)):
      return None

  needed: set[int] = set()

  def _visit(e: ir.Expr) -> None:
    for x in ir.walk_expr(e):
      if isinstance(x, ir.Var) and x.uid in local_defs and x.uid not in needed:
        needed.add(x.uid)
        _visit(local_defs[x.uid])

  _visit(val.index)
  idx_assigns = [s for s in assigns if s.var.uid in needed]
  if any(not _is_index_int(s.var.type) for s in idx_assigns):
    return None
  return val, idx_assigns


def _sub_axis_offset(expr: ir.Expr, axis_var: ir.Var, offset_expr: ir.Expr) -> ir.Expr:
  """Replace ``sub(axis_var, offset_expr)`` (modulo no-op index casts) with ``axis_var``."""
  e = _strip_index_casts(expr)
  if isinstance(e, ir.Prim):
    if e.op == "sub" and len(e.args) == 2:
      lhs, rhs = _strip_index_casts(e.args[0]), _strip_index_casts(e.args[1])
      if isinstance(lhs, ir.Var) and lhs.uid == axis_var.uid and _same_expr(rhs, _strip_index_casts(offset_expr), {}):
        return axis_var
    args = tuple(_sub_axis_offset(a, axis_var, offset_expr) for a in e.args)
    if args != e.args:
      return ir.Prim(e.op, args, e.type)
  return e


def _split_width(bound: ir.Expr, prev: ir.Expr | None) -> ir.Expr | None:
  """Extract branch width ``w`` where ``bound == prev + w`` (or ``bound`` when ``prev is None``)."""
  b = _strip_index_casts(bound)
  if prev is None:
    return b
  p = _strip_index_casts(prev)
  if isinstance(b, ir.Prim) and b.op == "add" and len(b.args) == 2:
    a0, a1 = _strip_index_casts(b.args[0]), _strip_index_casts(b.args[1])
    if _same_expr(a0, p, {}):
      return a1
    if _same_expr(a1, p, {}):
      return a0
  return None


def _unwrap_load_expr(expr: ir.Expr, dtype) -> ir.Load | None:
  from ..ndtypes import Float32

  v = expr
  if dtype.low_precision and isinstance(v, ir.Cast) and v.type == Float32:
    v = v.arg
  return v if isinstance(v, ir.Load) and v.buf.type.elt == dtype else None


def _parse_select_chain(
  expr: ir.Expr, axis_var: ir.Var, dtype, *, max_branches: int = 4
) -> list[tuple[ir.Expr | None, ir.Expr | None, ir.Load]] | None:
  """Parse ``select(axis < b0, load0, select(axis < b1, load1, load2))`` into
  ``[(bound_or_None, width_or_None, normalized_load), ...]``."""
  branches: list[tuple[ir.Expr | None, ir.Expr | None, ir.Load]] = []
  cur = expr
  prev_bound: ir.Expr | None = None
  while isinstance(cur, ir.Prim) and cur.op == "select" and len(cur.args) == 3:
    if len(branches) + 1 >= max_branches:
      return None
    cond, t_expr, f_expr = cur.args
    if not (isinstance(cond, ir.Prim) and cond.op == "lt" and len(cond.args) == 2):
      return None
    c_lhs = _strip_index_casts(cond.args[0])
    if not (isinstance(c_lhs, ir.Var) and c_lhs.uid == axis_var.uid):
      return None
    bound = _strip_index_casts(cond.args[1])
    width = _split_width(bound, prev_bound)
    if width is None:
      return None
    ld = _unwrap_load_expr(t_expr, dtype)
    if ld is None:
      return None
    norm_idx = _sub_axis_offset(ld.index, axis_var, prev_bound) if prev_bound is not None else ld.index
    branches.append((bound, width, ir.Load(ld.buf, norm_idx)))
    prev_bound = bound
    cur = f_expr
  if not branches:
    return None
  ld = _unwrap_load_expr(cur, dtype)
  if ld is None:
    return None
  norm_idx = _sub_axis_offset(ld.index, axis_var, prev_bound) if prev_bound is not None else ld.index
  branches.append((None, None, ir.Load(ld.buf, norm_idx)))
  return branches


def _parse_if_store_chain(
  stmt: ir.Stmt, axis_var: ir.Var, fold_result: ir.Var, dtype, *, max_branches: int = 4
) -> list[tuple[ir.Expr | None, ir.Store]] | None:
  """Parse ``If(axis < b0, [Store0], [If(axis < b1, [Store1], [Store2])])`` into
  ``[(bound_or_None, normalized_store), ...]``."""
  branches: list[tuple[ir.Expr | None, ir.Store]] = []
  cur: ir.Stmt = stmt
  prev_bound: ir.Expr | None = None
  while isinstance(cur, ir.If):
    if len(branches) + 1 >= max_branches:
      return None
    cond = cur.cond
    if not (isinstance(cond, ir.Prim) and cond.op == "lt" and len(cond.args) == 2):
      return None
    c_lhs = _strip_index_casts(cond.args[0])
    if not (isinstance(c_lhs, ir.Var) and c_lhs.uid == axis_var.uid):
      return None
    bound = _strip_index_casts(cond.args[1])
    then_s = [s for s in cur.then if not isinstance(s, ir.Comment)]
    else_s = [s for s in cur.orelse if not isinstance(s, ir.Comment)]
    if len(then_s) != 1 or not isinstance(then_s[0], ir.Store) or len(else_s) != 1:
      return None
    st = then_s[0]
    ok, loads = _match_additive_loads(st.value, fold_result, dtype, {})
    if not ok or loads or st.atomic or st.buf.type.elt != dtype:
      return None
    norm_idx = _sub_axis_offset(st.index, axis_var, prev_bound) if prev_bound is not None else st.index
    branches.append((bound, ir.Store(st.buf, norm_idx, st.value)))
    prev_bound = bound
    cur = else_s[0]
  if not branches or not isinstance(cur, ir.Store):
    return None
  ok, loads = _match_additive_loads(cur.value, fold_result, dtype, {})
  if not ok or loads or cur.atomic or cur.buf.type.elt != dtype:
    return None
  norm_idx = _sub_axis_offset(cur.index, axis_var, prev_bound) if prev_bound is not None else cur.index
  branches.append((None, ir.Store(cur.buf, norm_idx, cur.value)))
  return branches


def _dim_spec(expr: ir.Expr | None, scalars) -> tuple[str, int | str] | None:
  if expr is None:
    return ("rem", 0)
  e = _strip_index_casts(expr)
  if isinstance(e, ir.Const) and isinstance(e.value, int) and not isinstance(e.value, bool):
    return ("c", int(e.value))
  if isinstance(e, ir.Var) and e in scalars:
    return ("v", e.name)
  return None


def _try_attach_multi_gemm(kernel, plan, meta, row, col, fold, dtype, *, tensor_cores: bool, blas: bool, profile):
  """Match split-N sibling GEMMs (e.g. QKV projections / dW_qkv) and split-K summed GEMMs
  (e.g. dX_qkv) emitted by ``shared_factors.py`` and attach a ``multi_gemm`` cuBLASLt descriptor."""
  from ..ndtypes import Float32
  from .vendor_libs import VendorCandidate, VendorLibRegistry, VendorOpKind

  k_expr = plan.reduce.shape[0]
  if not isinstance(k_expr, ir.Const) and (not isinstance(k_expr, ir.Var) or k_expr not in kernel.scalars):
    return False
  st_row = plan.stages[row]
  st_col = plan.stages[col]
  if any(not isinstance(s, ir.Comment) for s in st_row.body) or any(not isinstance(s, ir.Comment) for s in st_col.body):
    return False
  after_s = [s for s in (*plan.before, *plan.after) if not isinstance(s, ir.Comment)]
  if len(after_s) != 1:
    return False
  storage = ("float32" if tensor_cores else "float32_exact") if dtype == Float32 else dtype.name
  k_spec = ("c", int(k_expr.value)) if isinstance(k_expr, ir.Const) else ("v", k_expr.name)

  # Case 1: Split-N sibling GEMM (shared A, select-chained B, If-chained Stores C_0..C_{k-1}).
  if isinstance(after_s[0], ir.If):
    a_ext = _extract_stage_load(st_row, dtype)
    if a_ext is None:
      return False
    a_load, a_assigns = a_ext
    a_layout = matrix_layout((*plan.index[:-2], *st_row.index), a_load.index, a_assigns, kernel.scalars)
    if a_layout is None:
      return False
    b_branches = _parse_select_chain(st_col.value, st_col.index[0], dtype)
    c_branches = _parse_if_store_chain(after_s[0], plan.index[-1], fold.result, dtype)
    if b_branches is None or c_branches is None or len(b_branches) != len(c_branches):
      return False
    subs = []
    for (b_bnd, b_w, b_ld), (c_bnd, c_st) in zip(b_branches, c_branches, strict=True):
      if (b_bnd is None) != (c_bnd is None):
        return False
      if b_bnd is not None and c_bnd is not None and not _same_expr(b_bnd, c_bnd, {}):
        return False
      w_spec = _dim_spec(b_w, kernel.scalars)
      if w_spec is None:
        return False
      b_layout = matrix_layout((*plan.index[:-2], *st_col.index[::-1]), b_ld.index, [], kernel.scalars)
      c_layout = matrix_layout(plan.index, c_st.index, [], kernel.scalars)
      if b_layout is None or c_layout is None:
        return False
      subs.append(
        ([kernel.bufs.index(v) for v in (a_load.buf, b_ld.buf, c_st.buf)], [a_layout, b_layout, c_layout], w_spec)
      )
    candidate = VendorCandidate(
      kind=VendorOpKind.BATCHED_GEMM if len(plan.shape) > 2 else VendorOpKind.GEMM,
      dtype=dtype.name,
      m=_const_int(plan.shape[-2]) if len(plan.shape) >= 2 else None,
      n=_const_int(plan.shape[-1]) if len(plan.shape) >= 1 else None,
      k=_const_int(k_expr),
      batch=_const_batch(plan.shape[:-2]),
    )
    decision = VendorLibRegistry.default().decide("cuda", candidate, profile=profile, enabled=blas)
    if not decision.use_vendor:
      return False
    meta["multi_gemm"] = ("split_n", subs)
    meta["gemm_storage"] = storage
    meta["gemm_k"] = k_spec
    meta["gemm_epilogue"] = "none"
    meta["vendor_decision"] = decision
    return True

  # Case 2: Split-K summed GEMM (select-chained A_0..A_{k-1} and B_0..B_{k-1}, single Store C).
  if isinstance(after_s[0], ir.Store):
    out_st = after_s[0]
    ok, loads = _match_additive_loads(out_st.value, fold.result, dtype, {})
    if not ok or loads or out_st.atomic or out_st.buf.type.elt != dtype:
      return False
    c_layout = matrix_layout(plan.index, out_st.index, [], kernel.scalars)
    if c_layout is None:
      return False
    a_branches = _parse_select_chain(st_row.value, st_row.index[1], dtype)
    b_branches = _parse_select_chain(st_col.value, st_col.index[1], dtype)
    if a_branches is None or b_branches is None or len(a_branches) != len(b_branches):
      return False
    subs = []
    for (a_bnd, a_w, a_ld), (b_bnd, _b_w, b_ld) in zip(a_branches, b_branches, strict=True):
      if (a_bnd is None) != (b_bnd is None):
        return False
      if a_bnd is not None and b_bnd is not None and not _same_expr(a_bnd, b_bnd, {}):
        return False
      w_spec = _dim_spec(a_w, kernel.scalars)
      if w_spec is None:
        return False
      a_layout = matrix_layout((*plan.index[:-2], *st_row.index), a_ld.index, [], kernel.scalars)
      b_layout = matrix_layout((*plan.index[:-2], *st_col.index[::-1]), b_ld.index, [], kernel.scalars)
      if a_layout is None or b_layout is None:
        return False
      subs.append(
        ([kernel.bufs.index(v) for v in (a_ld.buf, b_ld.buf, out_st.buf)], [a_layout, b_layout, c_layout], w_spec)
      )
    candidate = VendorCandidate(
      kind=VendorOpKind.BATCHED_GEMM if len(plan.shape) > 2 else VendorOpKind.GEMM,
      dtype=dtype.name,
      m=_const_int(plan.shape[-2]) if len(plan.shape) >= 2 else None,
      n=_const_int(plan.shape[-1]) if len(plan.shape) >= 1 else None,
      k=_const_int(k_expr),
      batch=_const_batch(plan.shape[:-2]),
    )
    decision = VendorLibRegistry.default().decide("cuda", candidate, profile=profile, enabled=blas)
    if not decision.use_vendor:
      return False
    meta["multi_gemm"] = ("split_k", subs)
    meta["gemm_storage"] = storage
    meta["gemm_k"] = k_spec
    meta["gemm_epilogue"] = "none"
    meta["vendor_decision"] = decision
    return True

  return False


def attach_low_precision_gemm(kernel, *, tensor_cores: bool = False, blas: bool = True, profile=None):
  """Describe a direct dense GEMM (FP32 exact/TF32, FP16, BF16, plus optional bias/residual/activation)."""
  from ..config import config

  if not blas or not config.vendor_libs:
    return
  from ..ndtypes import Float32
  from ..transforms.contraction_layout import match_matrix_unit_plan
  from .vendor_libs import VendorCandidate, VendorLibRegistry, VendorOpKind

  plan = kernel.loop.shared_tile
  meta = kernel.extra["tiled"]
  if (
    "dense_gemm" in meta
    or "multi_gemm" in meta
    or plan.row_fold is not None
    or plan.pre_checks
    or kernel.errors
    or len(plan.index) > 8
  ):
    return
  matched = match_matrix_unit_plan(plan)
  if not matched:
    return
  row, col, fold, initial = matched
  if initial != 0 or len(plan.reduce.shape) != 1:
    return
  assignments = [s for s in (*plan.before, *plan.after) if not isinstance(s, ir.Comment)]
  if not assignments:
    return
  if isinstance(assignments[-1], ir.If):
    out_dtype = plan.stages[row].buf.type.elt
    if out_dtype.low_precision or out_dtype == Float32:
      _try_attach_multi_gemm(
        kernel,
        plan,
        meta,
        row,
        col,
        fold,
        out_dtype,
        tensor_cores=tensor_cores,
        blas=bool(blas and config.vendor_libs),
        profile=profile,
      )
    return
  if not isinstance(assignments[-1], ir.Store):
    return
  output = assignments.pop()
  dtype = output.buf.type.elt
  if (not dtype.low_precision and dtype != Float32) or output.atomic:
    return
  if any(not isinstance(s, ir.Assign) for s in assignments):
    return
  defs = {s.var.uid: s.value for s in assignments}
  epilogue = "none"
  ok_add, add_loads = _match_additive_loads(output.value, fold.result, dtype, defs)
  if not ok_add:
    ok_ep, bias_ep, epilogue = match_gemm_epilogue(output.value, fold.result, dtype, defs)
    if not ok_ep:
      return
    add_loads = [bias_ep] if bias_ep is not None else []
  # Reject any extra memory loads in the epilogue not accounted for in add_loads.
  exprs = [*(s.value for s in assignments), output.value]
  all_loads = [x for e in exprs for x in ir.walk_expr(e) if isinstance(x, ir.Load)]
  if not add_loads:
    if all_loads:
      return
  else:
    if not all_loads or any(not any(_same_expr(ld, mld, defs) for mld in add_loads) for ld in all_loads):
      return
  index_assigns = [s for s in assignments if _is_index_int(s.var.type)]
  out_layout = matrix_layout(plan.index, output.index, index_assigns, kernel.scalars)
  if out_layout is None:
    return
  bias_desc = None
  res_desc = None
  for ld in add_loads:
    ld_layout = matrix_layout(plan.index, ld.index, index_assigns, kernel.scalars)
    if ld_layout is None:
      return
    is_bias = (
      ld.buf.uid != output.buf.uid
      and all(part == ("c", 0) for part in ld_layout[1:-1])
      and ld_layout[-1] != ("c", 0)
      and not (ld_layout[-1][0] == "c" and ld_layout[-1][1] != 1)
    )
    is_res = ld_layout[1:] == out_layout[1:]
    if is_bias and bias_desc is None:
      bias_desc = (kernel.bufs.index(ld.buf), (ld_layout[0], ld_layout[-1]))
    elif is_res and res_desc is None and epilogue == "none":
      res_desc = (kernel.bufs.index(ld.buf), ld_layout[0])
    else:
      return
  k = plan.reduce.shape[0]
  if not isinstance(k, ir.Const) and (not isinstance(k, ir.Var) or k not in kernel.scalars):
    return
  operands, layouts = [], []
  for position, stage in enumerate((plan.stages[row], plan.stages[col])):
    extracted = _extract_stage_load(stage, dtype)
    if extracted is None:
      if not assignments and bias_desc is None and res_desc is None and epilogue == "none":
        _try_attach_multi_gemm(
          kernel,
          plan,
          meta,
          row,
          col,
          fold,
          dtype,
          tensor_cores=tensor_cores,
          blas=bool(blas and config.vendor_libs),
          profile=profile,
        )
      return
    load, st_idx_assigns = extracted
    axes = stage.index if position == 0 else stage.index[::-1]
    layouts.append(matrix_layout((*plan.index[:-2], *axes), load.index, st_idx_assigns, kernel.scalars))
    operands.append(load.buf)
  layouts.append(out_layout)
  if any(layout is None for layout in layouts):
    return

  if epilogue == "relu" and bias_desc is not None:
    kind = VendorOpKind.GEMM_BIAS_RELU
  elif epilogue == "gelu" and bias_desc is not None:
    kind = VendorOpKind.GEMM_BIAS_GELU
  elif bias_desc is not None:
    kind = VendorOpKind.GEMM_BIAS
  elif len(plan.shape) > 2:
    kind = VendorOpKind.BATCHED_GEMM
  else:
    kind = VendorOpKind.GEMM

  candidate = VendorCandidate(
    kind=kind,
    dtype=dtype.name,
    m=_const_int(plan.shape[-2]) if len(plan.shape) >= 2 else None,
    n=_const_int(plan.shape[-1]) if len(plan.shape) >= 1 else None,
    k=_const_int(k),
    batch=_const_batch(plan.shape[:-2]),
    has_bias=bias_desc is not None,
    epilogue=epilogue,
  )
  decision = VendorLibRegistry.default().decide(
    "cuda",
    candidate,
    profile=profile,
    enabled=bool(blas and config.vendor_libs),
  )
  if not decision.use_vendor:
    return

  meta["gemm_epilogue"] = epilogue
  meta["vendor_decision"] = decision
  # Only attach runtime dense_gemm descriptor for epilogues currently wired in cuda_rt.py
  # ("none", with optional bias and/or residual add); relu/gelu execute on the fused compiled
  # GPU kernel until the native CUDA runtime ABI forwards activation epilogue codes.
  if epilogue == "none":
    meta["dense_gemm"] = ([kernel.bufs.index(v) for v in (*operands, output.buf)], layouts)
    meta["gemm_storage"] = ("float32" if tensor_cores else "float32_exact") if dtype == Float32 else dtype.name
    meta["gemm_k"] = ("c", int(k.value)) if isinstance(k, ir.Const) else ("v", k.name)
    if bias_desc is not None:
      meta["gemm_bias"] = bias_desc
    if res_desc is not None:
      meta["gemm_res"] = res_desc


attach_dense_gemm = attach_low_precision_gemm
