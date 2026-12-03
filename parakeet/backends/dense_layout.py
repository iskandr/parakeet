"""Recover matrix address descriptors from the staged Index operator's access functions."""

from __future__ import annotations

import math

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


def attach_low_precision_gemm(kernel, *, tensor_cores: bool = False, blas: bool = True, profile=None):
  """Describe a direct half-storage (or native bias/relu/gelu epilogue) contraction."""
  from ..config import config

  if not blas or not config.vendor_libs:
    return
  from ..ndtypes import Float32
  from ..transforms.contraction_layout import match_matrix_unit_plan
  from .vendor_libs import VendorCandidate, VendorLibRegistry, VendorOpKind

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
  ok, bias_load, epilogue = match_gemm_epilogue(output.value, fold.result, dtype, defs)
  if not ok or (dtype == Float32 and bias_load is None and epilogue == "none"):
    return
  # Reject any extra memory loads in the epilogue.
  exprs = [*(s.value for s in assignments), output.value]
  loads = [x for e in exprs for x in ir.walk_expr(e) if isinstance(x, ir.Load)]
  if bias_load is None:
    if loads:
      return
  elif not loads or bias_load.buf.uid == output.buf.uid or any(not _same_expr(ld, bias_load, defs) for ld in loads):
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
  # ("none", with or without bias); relu/gelu execute on the fused compiled GPU kernel until
  # the native CUDA runtime ABI forwards activation epilogue codes.
  if epilogue == "none":
    meta["dense_gemm"] = ([kernel.bufs.index(v) for v in (*operands, output.buf)], layouts)
    meta["gemm_storage"] = ("float32" if tensor_cores else "float32_exact") if dtype == Float32 else dtype.name
    meta["gemm_k"] = ("c", int(k.value)) if isinstance(k, ir.Const) else ("v", k.name)
    if bias_desc is not None:
      meta["gemm_bias"] = bias_desc
