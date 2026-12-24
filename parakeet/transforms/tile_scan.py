"""Law 4: Generalized Chunkwise Parallel Scan & State-Space Duality (``TileScan``).

Transforms sequential recurrences — across **both** ``ir.IndexScan`` (emitted by
``par.scan`` / ``np.cumsum`` / ``loop_lift``) and ``ir.ForRange`` loops — into
parallel chunkwise forms with ``O(T / C)`` sequential depth and Tensor-Core
friendly dense batched GEMMs, driven by algebraic certification from
:mod:`parakeet.transforms.algebraic_properties`:

1. **Associative Scalar & Structured Scans** (``IndexScan`` and ``ForRange``):
   Any combiner proven associative by :func:`analyze_combiner_ir` — including
   ``add``, ``mul``, ``min``, ``max``, ``logaddexp``, bitwise ops, custom
   associative polynomials, Welford, masked records, and affine/tropical tuples.
   Rewrites into a 3-stage parallel chunkwise scan:
   - Stage 1 (parallel ``IndexMap`` over ``(*batch, nc)``): block-local fold.
   - Stage 2 (inter-chunk parallel ``IndexScan`` or batched scan over ``nc``).
   - Stage 3 (parallel ``IndexMap`` over ``(*batch, nc)``): block fixup & emit.

2. **Semiring Affine Recurrences** (``IndexScan`` and ``ForRange``):
   ``s_t = (a_t ⊗ s_{t-1}) ⊕ b_t`` for any semiring ``(⊕, ⊗)`` whose transition
   composition ``(a2 ⊗ a1, (a2 ⊗ b1) ⊕ b2)`` is certified associative by
   :func:`analyze_combiner_ir`:
   - Standard affine ``a * s + b`` (EMA / IIR / Kalman / Mamba-1 / RG-LRU)
   - Tropical max-plus ``max(a + s, b)`` (Viterbi / max-plus prefix scan)
   - Tropical min-plus ``min(a + s, b)`` (shortest-path / min-plus prefix scan)

3. **Coupled k-State Linear/Affine Recurrences** (``k = 2..4``):
   ``s_t = M_t @ s_{t-1} + b_t`` (complex SSM ``(re, im)``, 2nd-order IIR,
   small-state Kalman filters), certified via :func:`analyze_combiner_ir` and
   :func:`_prove_matrix_combiner_law`.

4. **Vector-Gated / Elementwise-Gated Linear & Semiring Recurrences**:
   ``s_t[d] = (a_t[d] ⊗ s_{t-1}[d]) ⊕ b_t[d]`` or associative ``s_t[d] = f(s_{t-1}[d], x_t[d])``
   (diagonal SSM / GLA), supporting ``Float16``/``BFloat16`` with ``Float32``
   chunk-state accumulation.

5. **General Matrix-State Linear Recurrences** (``S_t = A_t @ S_{t-1} + B_t``):
   Small/tiled matrix-state and matrix-vector recurrences certified by
   :func:`_prove_matrix_combiner_law`.

6. **Bilinear Matrix-State Recurrences (Mamba-2 SSD / Vector-Gated GLA)**:
   ``S_t = a_t * S_{t-1} + k_t v_t^T; out_t = q_t @ S_t`` with both scalar decay
   ``a(t)`` and per-channel vector decay ``a(t, d)``, across ``Float32``,
   ``Float64``, ``Float16``, and ``BFloat16`` (accumulating chunk states and
   batched GEMMs in ``Float32`` for 16-bit floats).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..ndtypes import BFloat16, BufType, Float16, Float32, Float64, ScalarType
from ..syntax import ir, ops
from ..syntax.clone import Cloner, subst_expr
from ..syntax.ir import (
  Alloc,
  Assign,
  Carry,
  Cast,
  Check,
  Const,
  Expr,
  Fold,
  ForRange,
  If,
  Incref,
  IndexMap,
  IndexReduce,
  IndexScan,
  Load,
  Prim,
  Release,
  ReleaseScope,
  Scope,
  Stmt,
  Store,
  Var,
)
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, idiv, imin, imod, imul, iprod, isub
from .algebraic_properties import _MatTerm, _prove_matrix_combiner_law, analyze_combiner_ir
from .analysis import BufferInfo, IndexFacts, buffer_accesses, is_pure_expr
from .lowering import row_major_index
from .monoid_tile import _expr_uses_uids, _resolve_local

AFFINE_CHUNK = 64
SSD_CHUNK = 64
MAT_SCAN_CHUNK = 32
MAX_MAT_SCAN_DIM = 64
MAX_COUPLED_STATES = 4

_SEMIRING_CACHE: dict[tuple[str, str, str], bool] = {}
_MATRIX_AFFINE_CACHE: dict[tuple[int, str], bool] = {}


# ---------------------------------------------------------------------------
# Algebraic certification & expression helpers
# ---------------------------------------------------------------------------


def _is_unit_for_range(s: Stmt) -> bool:
  """Return ``True`` for a canonical ``for t in range(0, T, 1)`` loop."""
  return (
    isinstance(s, ForRange)
    and isinstance(s.start, Const)
    and int(s.start.value) == 0
    and isinstance(s.step, Const)
    and int(s.step.value) == 1
  )


def _is_nonneg_const_unit_for_range(s: Stmt) -> bool:
  """Return ``True`` for ``for t in range(start, T, 1)`` with constant ``start >= 0``."""
  return (
    isinstance(s, ForRange)
    and isinstance(s.start, Const)
    and int(s.start.value) >= 0
    and isinstance(s.step, Const)
    and int(s.step.value) == 1
  )


def _strip_cast(e: Expr) -> Expr:
  while isinstance(e, Cast):
    e = e.arg
  return e


def _acc_type(elt: ScalarType) -> ScalarType:
  """Accumulate 16-bit floats (``Float16`` / ``BFloat16``) in ``Float32``."""
  return Float32 if elt.low_precision else elt.strong


def _zero_const(elt: ScalarType) -> Const:
  if elt.is_bool:
    return Const(False, elt)
  return Const(0.0 if elt.is_float else 0, elt)


def _one_const(elt: ScalarType) -> Const:
  if elt.is_bool:
    return Const(True, elt)
  return Const(1.0 if elt.is_float else 1, elt)


def _certify_semiring_affine(add_op: str, mul_op: str, elt: ScalarType) -> bool:
  """Prove associativity of ``(a2 ⊗ a1, (a2 ⊗ b1) ⊕ b2)`` via :func:`analyze_combiner_ir`."""
  key = (add_op, mul_op, elt.name)
  cached = _SEMIRING_CACHE.get(key)
  if cached is not None:
    return cached
  la, lb = Var("la", elt), Var("lb", elt)
  ra, rb = Var("ra", elt), Var("rb", elt)
  out_a = ops.prim(mul_op, (ra, la), elt)
  out_b = ops.prim(add_op, (ops.prim(mul_op, (ra, lb), elt), rb), elt)
  laws = analyze_combiner_ir([], [la, lb], [ra, rb], [out_a, out_b])
  ok = bool(laws) and all(law.associative for law in laws)
  _SEMIRING_CACHE[key] = ok
  return ok


def _certify_matrix_affine(k: int, elt: ScalarType) -> bool:
  """Prove associativity of k-state / matrix-state affine composition ``(M2 @ M1, M2 @ b1 + b2)``."""
  key = (k, elt.name)
  cached = _MATRIX_AFFINE_CACHE.get(key)
  if cached is not None:
    return cached
  ok = False
  if k == 2 and (elt.is_float or elt.is_int):
    # Direct symbolic proof via analyze_combiner_ir on the 6-scalar 2x2 affine monoid
    l_m = [[Var(f"lm{i}{j}", elt) for j in range(2)] for i in range(2)]
    l_b = [Var(f"lb{i}", elt) for i in range(2)]
    r_m = [[Var(f"rm{i}{j}", elt) for j in range(2)] for i in range(2)]
    r_b = [Var(f"rb{i}", elt) for i in range(2)]
    left_v = [l_m[0][0], l_m[0][1], l_m[1][0], l_m[1][1], l_b[0], l_b[1]]
    right_v = [r_m[0][0], r_m[0][1], r_m[1][0], r_m[1][1], r_b[0], r_b[1]]
    out_v: list[Expr] = []
    for i in range(2):
      for j in range(2):
        t0 = ops.prim("mul", (r_m[i][0], l_m[0][j]), elt)
        t1 = ops.prim("mul", (r_m[i][1], l_m[1][j]), elt)
        out_v.append(ops.prim("add", (t0, t1), elt))
    for i in range(2):
      t0 = ops.prim("mul", (r_m[i][0], l_b[0]), elt)
      t1 = ops.prim("mul", (r_m[i][1], l_b[1]), elt)
      out_v.append(ops.prim("add", (ops.prim("add", (t0, t1), elt), r_b[i]), elt))
    laws = analyze_combiner_ir([], left_v, right_v, out_v)
    ok = bool(laws) and all(law.associative for law in laws)
  if not ok and (elt.is_float or elt.is_int):
    t_mm = _MatTerm("matmul", ("rA", "lA"), (), (0, 1))
    t_mv = _MatTerm("matvec", ("rA", "lB"), (), (0,))
    t_add = _MatTerm("add", (t_mv, "rB"), (), (0,))
    mlaws = _prove_matrix_combiner_law(["lA", "lB"], ["rA", "rB"], ["oA", "oB"], [t_mm, t_add], [elt.name, elt.name])
    ok = bool(mlaws) and all(law.associative for law in mlaws)
  _MATRIX_AFFINE_CACHE[key] = ok
  return ok


def _expr_key(e: Expr) -> object:
  if isinstance(e, Const):
    return ("c", e.value, e.type.name)
  if isinstance(e, Var):
    return ("v", e.uid)
  if isinstance(e, Load):
    return ("l", e.buf.uid if isinstance(e.buf, Var) else id(e.buf), _expr_key(e.index))
  if isinstance(e, Cast):
    return ("cast", e.type.name, _expr_key(e.arg))
  if isinstance(e, Prim):
    return ("p", e.op, e.type.name, tuple(_expr_key(a) for a in e.args))
  if isinstance(e, ir.RtCall):
    return ("rt", e.name, e.type.name, tuple(_expr_key(a) for a in e.args))
  return ("o", id(e))


def _replace_subexpr(e: Expr, target_key: object, repl: Expr) -> Expr:
  if _expr_key(e) == target_key:
    return repl
  if isinstance(e, Prim):
    args = tuple(_replace_subexpr(a, target_key, repl) for a in e.args)
    return e if all(x is y for x, y in zip(args, e.args)) else Prim(e.op, args, e.type)
  if isinstance(e, Cast):
    arg = _replace_subexpr(e.arg, target_key, repl)
    return e if arg is e.arg else Cast(arg, e.type)
  if isinstance(e, Load):
    idx = _replace_subexpr(e.index, target_key, repl)
    return e if idx is e.index else Load(e.buf, idx)
  if isinstance(e, ir.RtCall):
    args = tuple(_replace_subexpr(a, target_key, repl) for a in e.args)
    return e if all(x is y for x, y in zip(args, e.args)) else ir.RtCall(e.name, args, e.type, e.pure)
  return e


def _normalize_minmax_select(e: Expr) -> Expr:
  """Normalize non-float ``select(x >= y, x, y)`` -> ``max(x, y)`` and ``select(x <= y, x, y)`` -> ``min(x, y)``.

  On floating-point types ``select(x >= y, x, y)`` is not equivalent to NaN-propagating
  ``Prim("max", (x, y))`` (for example ``select(NaN >= y, NaN, y) == y``, whereas
  ``max(NaN, y) == NaN``), so floating-point selects are never rewritten here.
  """
  if isinstance(e, Prim) and e.op == "select" and len(e.args) == 3 and not e.type.is_float:
    cond, tv, fv = e.args
    if isinstance(cond, Prim) and len(cond.args) == 2:
      a, b = cond.args
      if not a.type.is_float and not b.type.is_float:
        if cond.op in ("gt", "ge"):
          if ir.same(a, tv) and ir.same(b, fv):
            return ops.prim("max", (tv, fv), e.type)
          if ir.same(a, fv) and ir.same(b, tv):
            return ops.prim("min", (tv, fv), e.type)
        elif cond.op in ("lt", "le"):
          if ir.same(a, tv) and ir.same(b, fv):
            return ops.prim("min", (tv, fv), e.type)
          if ir.same(a, fv) and ir.same(b, tv):
            return ops.prim("max", (tv, fv), e.type)
  return e


def _extract_semiring_affine(expr: Expr, state_uid: int, elt: ScalarType) -> tuple[str, str, Expr, Expr] | None:
  """Match ``s' = (a ⊗ s) ⊕ b`` for certified semirings ``(⊕, ⊗)``.

  Supports:
  - Standard affine ``(add, mul)``: ``a * s + b``, ``b + a * s``, ``a * s - b``,
    ``b - a * s``, ``s - b``, ``a * s``, etc.
  - Tropical max-plus ``(max, add)``: ``max(a + s, b)``, ``max(s - c, b)``, etc.
  - Tropical min-plus ``(min, add)``: ``min(a + s, b)``, ``min(s - c, b)``, etc.

  Returns ``(add_op, mul_op, a_expr, b_expr)`` where neither ``a_expr`` nor
  ``b_expr`` depends on ``state_uid``, or ``None``.
  """
  expr = _normalize_minmax_select(expr)
  if not isinstance(expr, Prim):
    return None

  def _is_state(e: Expr) -> bool:
    return isinstance(e, Var) and e.uid == state_uid

  def _has_state(e: Expr) -> bool:
    return _expr_uses_uids(e, {state_uid})

  # 1. Standard arithmetic affine (add, mul)
  if elt.is_float or elt.is_int:
    one_c = _one_const(elt)
    zero_c = _zero_const(elt)
    neg_one_c = Const(-1.0 if elt.is_float else -1, elt) if elt.is_signed else None

    def _extract_mul(e: Expr) -> Expr | None:
      if _is_state(e):
        return one_c
      if isinstance(e, Prim) and e.op == "neg" and len(e.args) == 1 and elt.is_signed:
        inner = _extract_mul(e.args[0])
        if inner is not None:
          return ops.prim("neg", (inner,), elt)
      if isinstance(e, Prim) and e.op == "mul" and len(e.args) == 2:
        x, y = e.args
        if _is_state(x) and not _has_state(y):
          return y
        if _is_state(y) and not _has_state(x):
          return x
      return None

    if expr.op == "add" and len(expr.args) == 2:
      x, y = expr.args
      ax = _extract_mul(x)
      if ax is not None and not _has_state(y):
        if _certify_semiring_affine("add", "mul", elt):
          return ("add", "mul", ax, y)
      ay = _extract_mul(y)
      if ay is not None and not _has_state(x):
        if _certify_semiring_affine("add", "mul", elt):
          return ("add", "mul", ay, x)
    elif expr.op == "sub" and len(expr.args) == 2 and elt.is_signed:
      x, y = expr.args
      ax = _extract_mul(x)
      if ax is not None and not _has_state(y):
        if _certify_semiring_affine("add", "mul", elt):
          return ("add", "mul", ax, ops.prim("neg", (y,), elt))
      ay = _extract_mul(y)
      if ay is not None and not _has_state(x):
        if _certify_semiring_affine("add", "mul", elt):
          neg_ay = ops.prim("neg", (ay,), elt) if not ir.same(ay, one_c) else neg_one_c
          assert neg_ay is not None
          return ("add", "mul", neg_ay, x)
    elif expr.op == "mul" and len(expr.args) == 2:
      a = _extract_mul(expr)
      if a is not None and _certify_semiring_affine("add", "mul", elt):
        return ("add", "mul", a, zero_c)

  # 2. Tropical affine: max(a + s, b) or min(a + s, b)
  # Restricted to floating-point dtypes because fixed-width wrapping integer
  # addition does not preserve order across overflow (INT_MAX + 1 -> INT_MIN),
  # so '+' does not distribute over max/min on modular integers.
  if expr.op in ("max", "min") and len(expr.args) == 2 and elt.is_float:
    trop_add = expr.op
    zero_c = _zero_const(elt)

    def _extract_shift(e: Expr) -> Expr | None:
      if _is_state(e):
        return zero_c
      if isinstance(e, Prim) and e.op == "add" and len(e.args) == 2:
        x, y = e.args
        if _is_state(x) and not _has_state(y):
          return y
        if _is_state(y) and not _has_state(x):
          return x
      if isinstance(e, Prim) and e.op == "sub" and len(e.args) == 2 and elt.is_signed:
        x, y = e.args
        if _is_state(x) and not _has_state(y):
          return ops.prim("neg", (y,), elt)
      return None

    x, y = expr.args
    ax = _extract_shift(x)
    if ax is not None and not _has_state(y):
      if _certify_semiring_affine(trop_add, "add", elt):
        return (trop_add, "add", ax, y)
    ay = _extract_shift(y)
    if ay is not None and not _has_state(x):
      if _certify_semiring_affine(trop_add, "add", elt):
        return (trop_add, "add", ay, x)

  return None


def _extract_assoc_combiner(
  update_expr: Expr, state_var: Var, local_assigns: list[Assign]
) -> tuple[Expr, list[Stmt], Var, Var, Expr, str | None] | None:
  """Try to express ``update_expr`` as ``F(state_var, x_expr)`` with ``F`` proven associative.

  Returns ``(x_expr, combine_block, l_var, r_var, comb_out, canonical_op)`` or ``None``.
  """
  elt = state_var.type.strong
  state_uid = state_var.uid

  # Track which local vars depend on state_var
  val_map: dict[int, Expr] = {}
  dep_on_state: set[int] = {state_uid}
  for a in local_assigns:
    val_map[a.var.uid] = a.value
    if _expr_uses_uids(a.value, dep_on_state):
      dep_on_state.add(a.var.uid)

  if not _expr_uses_uids(update_expr, dep_on_state):
    return None

  # Collect maximal non-state, non-const expressions referenced by the state-dependent slice
  inputs: dict[object, Expr] = {}

  def collect_inputs(e: Expr) -> None:
    if isinstance(e, Const):
      return
    if isinstance(e, Var):
      if e.uid == state_uid:
        return
      if e.uid in dep_on_state and e.uid in val_map:
        collect_inputs(val_map[e.uid])
        return
      # Non-state variable (local or outer)
      if e.type.strong is elt:
        inputs.setdefault(_expr_key(e), e)
      else:
        inputs[("bad_type", id(e))] = e
      return
    if not _expr_uses_uids(e, dep_on_state):
      # Unwrap pure single-variable constant-scaled wrappers (e.g. `x * 0.5` inside logaddexp)
      # so repeated uses of the same input variable deduplicate cleanly.
      if isinstance(e, (Prim, Cast)) and not any(isinstance(sub, Load) for sub in ir.walk_expr(e)):
        sub_vars = {v.uid for v in ir.walk_expr(e) if isinstance(v, Var)}
        if len(sub_vars) <= 1:
          if isinstance(e, Prim):
            for a in e.args:
              collect_inputs(a)
          else:
            collect_inputs(e.arg)
          return
      if e.type.strong is elt:
        inputs.setdefault(_expr_key(e), e)
      else:
        inputs[("bad_type", id(e))] = e
      return
    if isinstance(e, Prim):
      for a in e.args:
        collect_inputs(a)
    elif isinstance(e, Cast):
      collect_inputs(e.arg)
    else:
      inputs[("unsupported", id(e))] = e

  collect_inputs(update_expr)
  if len(inputs) != 1:
    return None
  (in_key, x_raw) = next(iter(inputs.items()))
  if isinstance(in_key, tuple) and in_key and in_key[0] in ("bad_type", "unsupported"):
    return None
  x_expr = _resolve_local(x_raw, val_map)
  if x_expr.type.strong is not elt or not is_pure_expr(x_expr) or _expr_uses_uids(x_expr, {state_uid}):
    return None

  # Build combiner IR (l_var, r_var) -> comb_out by slicing state-dependent local assigns
  l_var = Var("ts_l", elt)
  r_var = Var("ts_r", elt)
  cl_map: dict[int, Expr] = {state_uid: l_var}
  if isinstance(x_raw, Var):
    cl_map[x_raw.uid] = r_var

  # Live slice of state-dependent local assigns needed by update_expr
  needed: set[int] = {v.uid for v in ir.walk_expr(update_expr) if isinstance(v, Var)}
  slice_assigns: list[Assign] = []
  for a in reversed(local_assigns):
    if a.var.uid in needed and a.var.uid in dep_on_state:
      slice_assigns.append(a)
      for v in ir.walk_expr(a.value):
        if isinstance(v, Var):
          needed.add(v.uid)
  slice_assigns.reverse()

  cl = Cloner(cl_map)
  comb_block: list[Stmt] = []
  for a in slice_assigns:
    nv = cl.var(a.var)
    val = cl.expr(a.value)
    if not isinstance(x_raw, Var):
      val = _replace_subexpr(val, in_key, r_var)
    comb_block.append(Assign(nv, val))
  comb_out = cl.expr(update_expr)
  if not isinstance(x_raw, Var):
    comb_out = _replace_subexpr(comb_out, in_key, r_var)
  if comb_out.type.strong is not elt:
    return None

  # Ensure comb_block / comb_out reference no outer loop-local vars or loads
  comb_allowed = {l_var.uid, r_var.uid} | {a.var.uid for a in comb_block if isinstance(a, Assign)}
  for st in comb_block:
    assert isinstance(st, Assign)
    for e in ir.walk_expr(st.value):
      if isinstance(e, Load) or (isinstance(e, Var) and e.uid not in comb_allowed):
        return None
  for e in ir.walk_expr(comb_out):
    if isinstance(e, Load) or (isinstance(e, Var) and e.uid not in comb_allowed):
      return None

  laws = analyze_combiner_ir(comb_block, [l_var], [r_var], [comb_out])
  if len(laws) != 1 or not laws[0].associative:
    return None
  return (x_expr, comb_block, l_var, r_var, comb_out, laws[0].canonical_op)


def _simp_add(a: Expr, b: Expr, elt: ScalarType) -> Expr:
  if ops.is_const(a, 0):
    return b
  if ops.is_const(b, 0):
    return a
  return ops.prim("add", (a, b), elt)


def _simp_sub(a: Expr, b: Expr, elt: ScalarType) -> Expr:
  if ops.is_const(b, 0):
    return a
  if ops.is_const(a, 0):
    return ops.prim("neg", (b,), elt)
  return ops.prim("sub", (a, b), elt)


def _simp_mul(a: Expr, b: Expr, elt: ScalarType) -> Expr:
  if ops.is_const(a, 0) or ops.is_const(b, 0):
    return _zero_const(elt)
  if ops.is_const(a, 1):
    return b
  if ops.is_const(b, 1):
    return a
  return ops.prim("mul", (a, b), elt)


def _extract_linear_form(expr: Expr, state_uids: set[int], elt: ScalarType) -> tuple[dict[int, Expr], Expr] | None:
  """Extract ``expr == sum_{u in state_uids} coeff[u] * Var(u) + bias`` where coeffs/bias are state-free."""
  zero_c = _zero_const(elt)
  one_c = _one_const(elt)

  if not _expr_uses_uids(expr, state_uids):
    if expr.type.strong is not elt:
      expr = cast(expr, elt)
    return ({}, expr)
  if isinstance(expr, Var) and expr.uid in state_uids:
    return ({expr.uid: one_c}, zero_c)
  if isinstance(expr, Cast) and expr.type.strong is elt:
    inner = _extract_linear_form(expr.arg, state_uids, expr.arg.type.strong)
    if inner is None:
      return None
    coeffs, bias = inner
    return ({u: cast(c, elt) for u, c in coeffs.items()}, cast(bias, elt))
  if not isinstance(expr, Prim):
    return None
  if expr.op == "neg" and len(expr.args) == 1 and elt.is_signed:
    inner = _extract_linear_form(expr.args[0], state_uids, elt)
    if inner is None:
      return None
    c, b = inner
    return (
      {u: ops.prim("neg", (v,), elt) for u, v in c.items()},
      zero_c if ops.is_const(b, 0) else ops.prim("neg", (b,), elt),
    )
  if expr.op in ("add", "sub") and len(expr.args) == 2:
    if expr.op == "sub" and not elt.is_signed:
      return None
    lhs = _extract_linear_form(expr.args[0], state_uids, elt)
    rhs = _extract_linear_form(expr.args[1], state_uids, elt)
    if lhs is None or rhs is None:
      return None
    lc, lb = lhs
    rc, rb = rhs
    out_c = dict(lc)
    for u, v in rc.items():
      if expr.op == "add":
        out_c[u] = _simp_add(out_c[u], v, elt) if u in out_c else v
      else:
        out_c[u] = _simp_sub(out_c[u], v, elt) if u in out_c else ops.prim("neg", (v,), elt)
    out_b = _simp_add(lb, rb, elt) if expr.op == "add" else _simp_sub(lb, rb, elt)
    return (out_c, out_b)
  if expr.op == "mul" and len(expr.args) == 2:
    x, y = expr.args
    xs = _expr_uses_uids(x, state_uids)
    ys = _expr_uses_uids(y, state_uids)
    if xs and ys:
      return None
    scale, lin = (y, x) if xs else (x, y)
    inner = _extract_linear_form(lin, state_uids, elt)
    if inner is None:
      return None
    c, b = inner
    return ({u: _simp_mul(scale, v, elt) for u, v in c.items()}, _simp_mul(scale, b, elt))
  if expr.op == "div" and len(expr.args) == 2 and elt.is_float:
    x, y = expr.args
    if _expr_uses_uids(y, state_uids):
      return None
    inner = _extract_linear_form(x, state_uids, elt)
    if inner is None:
      return None
    c, b = inner
    return (
      {u: ops.prim("div", (v, y), elt) for u, v in c.items()},
      zero_c if ops.is_const(b, 0) else ops.prim("div", (b, y), elt),
    )
  return None


def _hoist_upper_checks(checks: list[Check], t_var: Var, t_stop: Expr, t_start: Expr = ZERO) -> list[Stmt] | None:
  """Hoist ``check(t < bound)`` out of ``for t in range(start, T, 1)`` as ``if T > start: check(T - 1 < bound)``.

  Returns ``None`` if any check cannot safely be hoisted, or a list of hoisted statements
  (empty when ``checks`` is empty).
  """
  if not checks:
    return []
  hoisted: list[Stmt] = []
  for chk in checks:
    c = chk.cond
    if (
      isinstance(c, Prim)
      and c.op == "lt"
      and len(c.args) == 2
      and isinstance(c.args[0], Var)
      and c.args[0].uid == t_var.uid
      and not _expr_uses_uids(c.args[1], {t_var.uid})
    ):
      last_t = isub(t_stop, ONE)
      cl = Cloner({t_var.uid: last_t})
      hoisted.append(Check(cmp("lt", last_t, c.args[1]), chk.err, tuple(cl.expr(a) for a in chk.args)))
    elif not _expr_uses_uids(c, {t_var.uid}):
      hoisted.append(chk)
    else:
      return None
  return [If(cmp("gt", t_stop, t_start), hoisted, [])]


def _inline_combiner_step(
  acc_vars: list[Var],
  rhs_exprs: list[Expr],
  left_vars: list[Var],
  right_vars: list[Var],
  comb_block: list[Stmt],
  out_exprs: list[Expr],
) -> list[Stmt]:
  """Emit statements updating ``acc_vars = combine(acc_vars, rhs_exprs)`` safely via temps."""
  subst: dict[int, Expr] = {}
  for lv, av in zip(left_vars, acc_vars, strict=True):
    subst[lv.uid] = av
  for rv, rx in zip(right_vars, rhs_exprs, strict=True):
    subst[rv.uid] = cast(rx, rv.type)
  cl = Cloner(subst)
  stmts: list[Stmt] = cl.block(comb_block)
  if len(acc_vars) == 1:
    stmts.append(Assign(acc_vars[0], cast(cl.expr(out_exprs[0]), acc_vars[0].type)))
  else:
    tmps = [Var(f"ts_nxt{i}", av.type) for i, av in enumerate(acc_vars)]
    for tmp, oe in zip(tmps, out_exprs, strict=True):
      stmts.append(Assign(tmp, cast(cl.expr(oe), tmp.type)))
    for av, tmp in zip(acc_vars, tmps, strict=True):
      stmts.append(Assign(av, tmp))
  return stmts


def _validate_for_range_stores(
  body: list[Stmt],
  loop: ForRange,
  state_uids: set[int],
  val_map: dict[int, Expr],
  buffers: BufferInfo,
  facts: IndexFacts,
) -> bool:
  """Verify all stores in a scalar ``ForRange`` are disjoint along ``loop.var`` and non-aliasing."""
  raw_stores = [s for s in body if isinstance(s, Store)]
  if not raw_stores:
    return True
  reads, writes = buffer_accesses(body)
  if buffers.may_alias(reads, writes) or not writes <= buffers.local_allocs:
    return False
  # Any variable depending on state cannot appear in store indices
  dep = set(state_uids)
  for s in body:
    if isinstance(s, Assign) and _expr_uses_uids(s.value, dep):
      dep.add(s.var.uid)
  indices: dict[int, Expr] = {}
  for st in raw_stores:
    idx = _resolve_local(st.index, val_map)
    stride = facts.stride_of(idx, loop.var)
    if st.atomic is not None or not isinstance(stride, Const) or stride.value == 0:
      return False
    if _expr_uses_uids(idx, dep) or any(isinstance(e, Load) for e in ir.walk_expr(idx)):
      return False
    prev = indices.setdefault(st.buf.uid, idx)
    if not facts.same_expr(prev, idx):
      return False
  return True


def _validate_index_scan_safe(s: IndexScan, buffers: BufferInfo, facts: IndexFacts) -> list[Expr] | None:
  """Verify ``IndexScan`` body and emit are pure / disjoint enough for chunkwise parallelization.

  Returns a list of extra runtime guard conditions (e.g. symbolic stride ``!= 0``), or ``None`` if unsafe.
  """
  if s.scope.owned:
    return None
  # Body must be pure scalar / loads (no stores, allocs, nested loops/ops, or impure calls)
  for st in ir.walk_stmts(s.body):
    if isinstance(st, (Assign, ir.Comment, ReleaseScope)):
      if isinstance(st, Assign) and not is_pure_expr(st.value):
        return None
    elif isinstance(st, If):
      if not is_pure_expr(st.cond):
        return None
    else:
      return None
  # Emit must only do disjoint non-atomic stores to local_allocs not read in body/emit
  emit_stores = [st for st in s.emit if isinstance(st, Store)]
  for st in ir.walk_stmts(s.emit):
    if isinstance(st, (Assign, Store, ir.Comment, ReleaseScope)):
      if isinstance(st, Assign) and not is_pure_expr(st.value):
        return None
      if isinstance(st, Store) and (st.atomic is not None or not is_pure_expr(st.value)):
        return None
    elif isinstance(st, If):
      if not is_pure_expr(st.cond):
        return None
    else:
      return None
  if not emit_stores:
    return None
  reads, writes = buffer_accesses(s.body + s.emit)
  if buffers.may_alias(reads, writes) or not writes <= buffers.local_allocs:
    return None
  val_map = {st.var.uid: st.value for st in s.body + s.emit if isinstance(st, Assign)}
  res_uids = {s.fold.result.uid} | {cy.result.uid for cy in s.fold.carries}
  dep = set(res_uids)
  for st in s.emit:
    if isinstance(st, Assign) and _expr_uses_uids(st.value, dep):
      dep.add(st.var.uid)
  indices: dict[int, Expr] = {}
  extra_guards: list[Expr] = []
  scan_local_defs = {s.index.uid} | set(val_map) | res_uids
  for st in emit_stores:
    idx = _resolve_local(st.index, val_map)
    stride = facts.stride_of(idx, s.index)
    if stride is None:
      return None
    if isinstance(stride, Const):
      if stride.value == 0:
        return None
    else:
      if _expr_uses_uids(stride, scan_local_defs) or any(
        isinstance(e, (Load, ir.RtCall)) for e in ir.walk_expr(stride)
      ):
        return None
      extra_guards.append(cmp("ne", stride, ZERO))
    if _expr_uses_uids(idx, dep) or any(isinstance(e, Load) for e in ir.walk_expr(idx)):
      return None
    prev = indices.setdefault(st.buf.uid, idx)
    if not facts.same_expr(prev, idx):
      return None
  return extra_guards


# ---------------------------------------------------------------------------
# Case 1: Generalized ir.IndexScan Chunkwise Tiling
# ---------------------------------------------------------------------------


def _guard_with_extras(base: Expr, extra_guards: list[Expr]) -> Expr:
  g = base
  for eg in extra_guards:
    g = ops.land(g, eg)
  return g


def _tile_assoc_index_scan(
  s: IndexScan,
  owner: Scope,
  op_name: str,
  batch_shape: tuple[Expr, ...] = (),
  batch_index: tuple[Var, ...] = (),
  orig_stmt: Stmt | None = None,
  extra_guards: list[Expr] | None = None,
) -> list[Stmt]:
  """Rewrite an associative ``IndexScan`` into a 3-stage parallel chunkwise scan.

  Stage 1: Parallel ``IndexMap`` over ``(*batch, nc)`` computing chunk summaries.
  Stage 2: Inter-chunk parallel ``IndexScan`` (or batched ``IndexMap``) over ``nc``.
  Stage 3: Parallel ``IndexMap`` over ``(*batch, nc)`` performing block fixup & emit.
  """
  f = s.fold
  n_expr = s.n
  chunk_c = Const(AFFINE_CHUNK, I)
  seeded = f.init is not None

  all_left = [f.a, *(cy.a for cy in f.carries)]
  all_right = [f.b, *(cy.b for cy in f.carries)]
  all_out = [f.combined, *(cy.combined for cy in f.carries)]
  all_val = [f.value, *(cy.value for cy in f.carries)]
  all_res = [f.result, *(cy.result for cy in f.carries)]
  all_init = [f.init, *(cy.init for cy in f.carries)]
  acc_types = [v.type for v in all_left]
  strong_types = [t.strong for t in acc_types]
  k = len(all_left)

  nc = Var("ts_nc", I)
  nc_assign = Assign(nc, idiv(iadd(n_expr, Const(AFFINE_CHUNK - 1, I)), chunk_c))
  chunk_shape = (*batch_shape, nc)
  chunk_count = iprod(chunk_shape)

  ch_sum = [Var(f"ts_chS{i}", BufType(st)) for i, st in enumerate(strong_types)]
  ch_inc = [Var(f"ts_inc{i}", BufType(st)) for i, st in enumerate(strong_types)]
  owner.owned.extend(ch_sum)
  owner.owned.extend(ch_inc)

  # Stage 1: Parallel block-local fold over (*batch, nc)
  s1_b = tuple(Var("ts1b", I) for _ in batch_shape)
  s1_c = Var("ts1c", I)
  s1_t = Var("ts1t", I)
  s1_start = Var("ts1s", I)
  s1_stop = Var("ts1e", I)
  s1_acc = [Var(f"ts1a{i}", t) for i, t in enumerate(acc_types)]
  b_subst1 = {bv.uid: nb for bv, nb in zip(batch_index, s1_b)}

  # Initialize at t = s1_start (always in-bounds because n > C => start < stop)
  cl1_0 = Cloner({**b_subst1, s.index.uid: s1_start})
  s1_init_stmts: list[Stmt] = cl1_0.block(s.body)
  for i in range(k):
    s1_init_stmts.append(Assign(s1_acc[i], cast(cl1_0.expr(all_val[i]), acc_types[i])))

  # Fold t in [s1_start + 1, s1_stop)
  cl1_loop = Cloner({**b_subst1, s.index.uid: s1_t})
  s1_step_stmts: list[Stmt] = cl1_loop.block(s.body)
  s1_rhs = [cl1_loop.expr(all_val[i]) for i in range(k)]
  s1_step_stmts.extend(_inline_combiner_step(s1_acc, s1_rhs, all_left, all_right, f.combine, all_out))

  s1_pos = row_major_index((*s1_b, s1_c), chunk_shape)
  s1_scope = Scope("loop")
  s1_body: list[Stmt] = [
    Assign(s1_start, imul(s1_c, chunk_c)),
    Assign(s1_stop, imin(iadd(s1_start, chunk_c), n_expr)),
    *s1_init_stmts,
    ForRange(s1_t, iadd(s1_start, ONE), s1_stop, ONE, s1_step_stmts, Scope("loop")),
    *(Store(ch_sum[i], s1_pos, cast(s1_acc[i], strong_types[i])) for i in range(k)),
    ReleaseScope(s1_scope),
  ]
  stage1 = IndexMap(shape=chunk_shape, index=(*s1_b, s1_c), body=s1_body, scope=s1_scope, parallel=True, loc=s.loc)

  # Stage 2: Inter-chunk prefix scan computing inclusive prefix ch_inc[c] = (init ⊕) S_0 ⊕ ... ⊕ S_c
  if not batch_shape:
    s2_c = Var("ts2c", I)
    s2_vals = [Var(f"ts2v{i}", acc_types[i]) for i in range(k)]
    s2_body: list[Stmt] = [Assign(s2_vals[i], cast(Load(ch_sum[i], s2_c), acc_types[i])) for i in range(k)]
    s2_left = [Var(f"ts2l{i}", acc_types[i]) for i in range(k)]
    s2_right = [Var(f"ts2r{i}", acc_types[i]) for i in range(k)]
    s2_res = [Var(f"ts2res{i}", acc_types[i]) for i in range(k)]
    cl2_comb = Cloner(
      {
        **{lv.uid: nl for lv, nl in zip(all_left, s2_left)},
        **{rv.uid: nr for rv, nr in zip(all_right, s2_right)},
      }
    )
    s2_comb_block = cl2_comb.block(f.combine)
    s2_comb_outs = [cast(cl2_comb.expr(oe), acc_types[i]) for i, oe in enumerate(all_out)]
    s2_carries = [
      Carry(
        s2_res[i],
        s2_vals[i],
        s2_left[i],
        s2_right[i],
        s2_comb_outs[i],
        None if not seeded else cast(all_init[i], acc_types[i]),  # type: ignore[arg-type]
      )
      for i in range(1, k)
    ]
    s2_fold = Fold(
      result=s2_res[0],
      value=s2_vals[0],
      a=s2_left[0],
      b=s2_right[0],
      combine=s2_comb_block,
      combined=s2_comb_outs[0],
      init=None if not seeded else cast(all_init[0], acc_types[0]),  # type: ignore[arg-type]
      op=op_name,
      carries=s2_carries,
    )
    s2_emit = [Store(ch_inc[i], s2_c, cast(s2_res[i], strong_types[i])) for i in range(k)]
    stage2: list[Stmt] = [IndexScan(nc, s2_c, s2_body, s2_fold, s2_emit, Scope("loop"), parallel=True, loc=s.loc)]
  else:
    s2_b = tuple(Var("ts2b", I) for _ in batch_shape)
    s2_c = Var("ts2c", I)
    s2_run = [Var(f"ts2run{i}", acc_types[i]) for i in range(k)]
    b_subst2 = {bv.uid: nb for bv, nb in zip(batch_index, s2_b)}
    cl2_b = Cloner(b_subst2)
    s2_pos = row_major_index((*s2_b, s2_c), chunk_shape)
    s2_pos0 = row_major_index((*s2_b, ZERO), chunk_shape)
    s2_loads = [cast(Load(ch_sum[i], s2_pos), acc_types[i]) for i in range(k)]
    s2_step: list[Stmt] = [
      *_inline_combiner_step(s2_run, s2_loads, all_left, all_right, f.combine, all_out),
      *(Store(ch_inc[i], s2_pos, cast(s2_run[i], strong_types[i])) for i in range(k)),
    ]
    s2_scope = Scope("loop")
    if seeded:
      s2_map_body: list[Stmt] = [
        *(Assign(s2_run[i], cast(cl2_b.expr(all_init[i]), acc_types[i])) for i in range(k)),  # type: ignore[arg-type]
        ForRange(s2_c, ZERO, nc, ONE, s2_step, Scope("loop")),
        ReleaseScope(s2_scope),
      ]
    else:
      s2_map_body = [
        *(Assign(s2_run[i], cast(Load(ch_sum[i], s2_pos0), acc_types[i])) for i in range(k)),
        *(Store(ch_inc[i], s2_pos0, cast(s2_run[i], strong_types[i])) for i in range(k)),
        ForRange(s2_c, ONE, nc, ONE, s2_step, Scope("loop")),
        ReleaseScope(s2_scope),
      ]
    stage2 = [IndexMap(shape=batch_shape, index=s2_b, body=s2_map_body, scope=s2_scope, parallel=True, loc=s.loc)]

  # Stage 3: Parallel block fixup & emit over (*batch, nc)
  s3_b = tuple(Var("ts3b", I) for _ in batch_shape)
  s3_c = Var("ts3c", I)
  s3_t = Var("ts3t", I)
  s3_start = Var("ts3s", I)
  s3_stop = Var("ts3e", I)
  s3_acc = [Var(f"ts3a{i}", t) for i, t in enumerate(acc_types)]
  b_subst3 = {bv.uid: nb for bv, nb in zip(batch_index, s3_b)}
  cl3_b = Cloner(b_subst3)
  prev_pos = row_major_index((*s3_b, isub(s3_c, ONE)), chunk_shape)

  def _emit_step(cl_step: Cloner, loop_stmts: list[Stmt], do_combine: bool) -> None:
    if do_combine:
      rhs = [cl_step.expr(all_val[i]) for i in range(k)]
      loop_stmts.extend(_inline_combiner_step(s3_acc, rhs, all_left, all_right, f.combine, all_out))
    for i in range(k):
      loop_stmts.append(Assign(cl_step.var(all_res[i]), s3_acc[i]))
    loop_stmts.extend(cl_step.block(s.emit))

  s3_scope = Scope("loop")
  s3_body: list[Stmt] = [
    Assign(s3_start, imul(s3_c, chunk_c)),
    Assign(s3_stop, imin(iadd(s3_start, chunk_c), n_expr)),
  ]

  if seeded:
    s3_body.append(
      If(
        cmp("eq", s3_c, ZERO),
        [Assign(s3_acc[i], cast(cl3_b.expr(all_init[i]), acc_types[i])) for i in range(k)],  # type: ignore[arg-type]
        [Assign(s3_acc[i], cast(Load(ch_inc[i], prev_pos), acc_types[i])) for i in range(k)],
      )
    )
    cl3_loop = Cloner({**b_subst3, s.index.uid: s3_t})
    s3_loop_stmts: list[Stmt] = cl3_loop.block(s.body)
    _emit_step(cl3_loop, s3_loop_stmts, do_combine=True)
    s3_body.append(ForRange(s3_t, s3_start, s3_stop, ONE, s3_loop_stmts, Scope("loop")))
  else:
    # Element t = s3_start: direct value if c == 0, else combine(ch_inc[c - 1], val(start))
    cl3_0 = Cloner({**b_subst3, s.index.uid: s3_start})
    s3_body.extend(cl3_0.block(s.body))
    rx0 = [cl3_0.expr(all_val[i]) for i in range(k)]
    then_0: list[Stmt] = [Assign(s3_acc[i], cast(rx0[i], acc_types[i])) for i in range(k)]
    else_0: list[Stmt] = [Assign(s3_acc[i], cast(Load(ch_inc[i], prev_pos), acc_types[i])) for i in range(k)]
    else_0.extend(_inline_combiner_step(s3_acc, rx0, all_left, all_right, f.combine, all_out))
    s3_body.append(If(cmp("eq", s3_c, ZERO), then_0, else_0))
    _emit_step(cl3_0, s3_body, do_combine=False)
    # Remaining elements t in [s3_start + 1, s3_stop)
    cl3_loop = Cloner({**b_subst3, s.index.uid: s3_t})
    s3_loop_stmts = cl3_loop.block(s.body)
    _emit_step(cl3_loop, s3_loop_stmts, do_combine=True)
    s3_body.append(ForRange(s3_t, iadd(s3_start, ONE), s3_stop, ONE, s3_loop_stmts, Scope("loop")))

  s3_body.append(ReleaseScope(s3_scope))
  stage3 = IndexMap(shape=chunk_shape, index=(*s3_b, s3_c), body=s3_body, scope=s3_scope, parallel=True, loc=s.loc)

  tiled_branch: list[Stmt] = [
    nc_assign,
    *(Alloc(b, chunk_count, zero=False) for b in ch_sum),
    *(Alloc(b, chunk_count, zero=False) for b in ch_inc),
    stage1,
    *stage2,
    stage3,
    *(Release(b) for b in ch_sum),
    *(Release(b) for b in ch_inc),
  ]
  fallback = orig_stmt if orig_stmt is not None else s
  guard = _guard_with_extras(cmp("gt", n_expr, chunk_c), extra_guards or [])
  return [If(guard, tiled_branch, [fallback])]


def _tile_semiring_affine_index_scan(
  s: IndexScan,
  add_op: str,
  mul_op: str,
  a_expr: Expr,
  b_expr: Expr,
  owner: Scope,
  batch_shape: tuple[Expr, ...] = (),
  batch_index: tuple[Var, ...] = (),
  orig_stmt: Stmt | None = None,
  extra_guards: list[Expr] | None = None,
) -> list[Stmt]:
  """Rewrite a semiring-affine ``IndexScan`` (e.g. ``a*s + x`` or ``max(a + s, x)``) into a 3-stage parallel scan."""
  f = s.fold
  elt = f.a.type.strong
  acc_elt = _acc_type(elt)
  n_expr = s.n
  chunk_c = Const(AFFINE_CHUNK, I)
  seeded = f.init is not None

  # For unseeded scan (init is None): emit t=0 directly with s_0 = val(0),
  # then tile the remaining t in [1, n) with init = s_0!
  # For seeded scan (init is not None): tile t in [0, n) with offset=0 and init=f.init.
  t_offset = ZERO if seeded else ONE
  eff_n = n_expr if seeded else isub(n_expr, ONE)

  nc = Var("ts_nc", I)
  nc_assign = Assign(nc, idiv(iadd(eff_n, Const(AFFINE_CHUNK - 1, I)), chunk_c))
  chunk_shape = (*batch_shape, nc)
  chunk_count = iprod(chunk_shape)

  ch_a = Var("ts_chA", BufType(acc_elt))
  ch_b = Var("ts_chB", BufType(acc_elt))
  ch_inc_a = Var("ts_incA", BufType(acc_elt))
  ch_inc_b = Var("ts_incB", BufType(acc_elt))
  owner.owned.extend([ch_a, ch_b, ch_inc_a, ch_inc_b])

  # Unseeded seed buffer (or scalar var if unbatched) for t=0
  pre_stmts: list[Stmt] = []
  seed_buf: Var | None = None
  seed_scalar: Var | None = None
  if not seeded:
    if not batch_shape:
      seed_scalar = Var("ts_s0", acc_elt)
      cl0 = Cloner({s.index.uid: ZERO})
      pre_stmts.extend(cl0.block(s.body))
      v0 = cl0.expr(f.value)
      pre_stmts.append(Assign(seed_scalar, cast(v0, acc_elt)))
      pre_stmts.append(Assign(cl0.var(f.result), cast(v0, f.result.type)))
      pre_stmts.extend(cl0.block(s.emit))
    else:
      seed_buf = Var("ts_s0b", BufType(acc_elt))
      owner.owned.append(seed_buf)
      pre_stmts.append(Alloc(seed_buf, iprod(batch_shape), zero=False))
      sb = tuple(Var("ts0b", I) for _ in batch_shape)
      cl0 = Cloner({**{bv.uid: nb for bv, nb in zip(batch_index, sb)}, s.index.uid: ZERO})
      s0_scope = Scope("loop")
      s0_body: list[Stmt] = cl0.block(s.body)
      v0 = cl0.expr(f.value)
      s0_body.append(Store(seed_buf, row_major_index(sb, batch_shape), cast(v0, acc_elt)))
      s0_body.append(Assign(cl0.var(f.result), cast(v0, f.result.type)))
      s0_body.extend(cl0.block(s.emit))
      s0_body.append(ReleaseScope(s0_scope))
      pre_stmts.append(IndexMap(batch_shape, sb, s0_body, s0_scope, parallel=True, loc=s.loc))

  # Stage 1: Parallel IndexMap over (*batch, nc) computing composite (A_c, B_c)
  s1_b = tuple(Var("ts1b", I) for _ in batch_shape)
  s1_c = Var("ts1c", I)
  s1_t = Var("ts1t", I)
  s1_start = Var("ts1s", I)
  s1_stop = Var("ts1e", I)
  s1_aa = Var("ts1aa", acc_elt)
  s1_bb = Var("ts1bb", acc_elt)
  b_subst1 = {bv.uid: nb for bv, nb in zip(batch_index, s1_b)}
  cl1_0 = Cloner({**b_subst1, s.index.uid: s1_start})
  cl1_t = Cloner({**b_subst1, s.index.uid: s1_t})
  av1 = Var("ts1_av", acc_elt)
  bv1 = Var("ts1_bv", acc_elt)
  s1_loop_body: list[Stmt] = [
    Assign(av1, cast(cl1_t.expr(a_expr), acc_elt)),
    Assign(bv1, cast(cl1_t.expr(b_expr), acc_elt)),
    Assign(s1_aa, ops.prim(mul_op, (av1, s1_aa), acc_elt)),
    Assign(s1_bb, ops.prim(add_op, (ops.prim(mul_op, (av1, s1_bb), acc_elt), bv1), acc_elt)),
  ]
  s1_pos = row_major_index((*s1_b, s1_c), chunk_shape)
  s1_scope = Scope("loop")
  s1_body: list[Stmt] = [
    Assign(s1_start, iadd(t_offset, imul(s1_c, chunk_c))),
    Assign(s1_stop, imin(iadd(s1_start, chunk_c), n_expr)),
    Assign(s1_aa, cast(cl1_0.expr(a_expr), acc_elt)),
    Assign(s1_bb, cast(cl1_0.expr(b_expr), acc_elt)),
    ForRange(s1_t, iadd(s1_start, ONE), s1_stop, ONE, s1_loop_body, Scope("loop")),
    Store(ch_a, s1_pos, s1_aa),
    Store(ch_b, s1_pos, s1_bb),
    ReleaseScope(s1_scope),
  ]
  stage1 = IndexMap(shape=chunk_shape, index=(*s1_b, s1_c), body=s1_body, scope=s1_scope, parallel=True, loc=s.loc)

  # Stage 2: Inter-chunk parallel IndexScan (or batched IndexMap) over the certified transition monoid
  if not batch_shape:
    s2_c = Var("ts2c", I)
    s2_va, s2_vb = Var("ts2va", acc_elt), Var("ts2vb", acc_elt)
    s2_la, s2_ra = Var("ts2la", acc_elt), Var("ts2ra", acc_elt)
    s2_lb, s2_rb = Var("ts2lb", acc_elt), Var("ts2rb", acc_elt)
    s2_resa, s2_resb = Var("ts2resa", acc_elt), Var("ts2resb", acc_elt)
    s2_fold = Fold(
      result=s2_resa,
      value=s2_va,
      a=s2_la,
      b=s2_ra,
      combine=[],
      combined=ops.prim(mul_op, (s2_ra, s2_la), acc_elt),
      init=None,
      op="structured",
      carries=[
        Carry(
          result=s2_resb,
          value=s2_vb,
          a=s2_lb,
          b=s2_rb,
          combined=ops.prim(add_op, (ops.prim(mul_op, (s2_ra, s2_lb), acc_elt), s2_rb), acc_elt),
          init=None,
        )
      ],
    )
    stage2: list[Stmt] = [
      IndexScan(
        nc,
        s2_c,
        [Assign(s2_va, Load(ch_a, s2_c)), Assign(s2_vb, Load(ch_b, s2_c))],
        s2_fold,
        [Store(ch_inc_a, s2_c, s2_resa), Store(ch_inc_b, s2_c, s2_resb)],
        Scope("loop"),
        parallel=True,
        loc=s.loc,
      )
    ]
  else:
    s2_b = tuple(Var("ts2b", I) for _ in batch_shape)
    s2_c = Var("ts2c", I)
    s2_ra_v, s2_rb_v = Var("ts2ra", acc_elt), Var("ts2rb", acc_elt)
    s2_ca, s2_cb = Var("ts2ca", acc_elt), Var("ts2cb", acc_elt)
    s2_pos = row_major_index((*s2_b, s2_c), chunk_shape)
    s2_pos0 = row_major_index((*s2_b, ZERO), chunk_shape)
    s2_step = [
      Assign(s2_ca, Load(ch_a, s2_pos)),
      Assign(s2_cb, Load(ch_b, s2_pos)),
      Assign(s2_ra_v, ops.prim(mul_op, (s2_ca, s2_ra_v), acc_elt)),
      Assign(s2_rb_v, ops.prim(add_op, (ops.prim(mul_op, (s2_ca, s2_rb_v), acc_elt), s2_cb), acc_elt)),
      Store(ch_inc_a, s2_pos, s2_ra_v),
      Store(ch_inc_b, s2_pos, s2_rb_v),
    ]
    s2_scope = Scope("loop")
    stage2 = [
      IndexMap(
        shape=batch_shape,
        index=s2_b,
        body=[
          Assign(s2_ra_v, Load(ch_a, s2_pos0)),
          Assign(s2_rb_v, Load(ch_b, s2_pos0)),
          Store(ch_inc_a, s2_pos0, s2_ra_v),
          Store(ch_inc_b, s2_pos0, s2_rb_v),
          ForRange(s2_c, ONE, nc, ONE, s2_step, Scope("loop")),
          ReleaseScope(s2_scope),
        ],
        scope=s2_scope,
        parallel=True,
        loc=s.loc,
      )
    ]

  # Stage 3: Parallel block fixup & emit over (*batch, nc)
  s3_b = tuple(Var("ts3b", I) for _ in batch_shape)
  s3_c = Var("ts3c", I)
  s3_t = Var("ts3t", I)
  s3_start = Var("ts3s", I)
  s3_stop = Var("ts3e", I)
  s3_st = Var("ts3st", acc_elt)
  b_subst3 = {bv.uid: nb for bv, nb in zip(batch_index, s3_b)}
  cl3_b = Cloner(b_subst3)
  if seeded:
    init_e = cast(cl3_b.expr(f.init), acc_elt)  # type: ignore[arg-type]
  elif seed_scalar is not None:
    init_e = seed_scalar
  else:
    assert seed_buf is not None
    init_e = Load(seed_buf, row_major_index(s3_b, batch_shape))

  prev_pos = row_major_index((*s3_b, isub(s3_c, ONE)), chunk_shape)
  s3_init_state = If(
    cmp("eq", s3_c, ZERO),
    [Assign(s3_st, init_e)],
    [
      Assign(
        s3_st,
        ops.prim(
          add_op, (ops.prim(mul_op, (Load(ch_inc_a, prev_pos), init_e), acc_elt), Load(ch_inc_b, prev_pos)), acc_elt
        ),
      )
    ],
  )
  cl3_loop = Cloner({**b_subst3, s.index.uid: s3_t})
  s3_loop_body: list[Stmt] = cl3_loop.block(s.body)
  a3 = cast(cl3_loop.expr(a_expr), acc_elt)
  b3 = cast(cl3_loop.expr(b_expr), acc_elt)
  s3_loop_body.append(Assign(s3_st, ops.prim(add_op, (ops.prim(mul_op, (a3, s3_st), acc_elt), b3), acc_elt)))
  s3_loop_body.append(Assign(cl3_loop.var(f.result), cast(s3_st, f.result.type)))
  s3_loop_body.extend(cl3_loop.block(s.emit))

  s3_scope = Scope("loop")
  s3_body: list[Stmt] = [
    Assign(s3_start, iadd(t_offset, imul(s3_c, chunk_c))),
    Assign(s3_stop, imin(iadd(s3_start, chunk_c), n_expr)),
    s3_init_state,
    ForRange(s3_t, s3_start, s3_stop, ONE, s3_loop_body, Scope("loop")),
    ReleaseScope(s3_scope),
  ]
  stage3 = IndexMap(shape=chunk_shape, index=(*s3_b, s3_c), body=s3_body, scope=s3_scope, parallel=True, loc=s.loc)

  tiled_branch: list[Stmt] = [
    *pre_stmts,
    nc_assign,
    Alloc(ch_a, chunk_count, zero=False),
    Alloc(ch_b, chunk_count, zero=False),
    Alloc(ch_inc_a, chunk_count, zero=False),
    Alloc(ch_inc_b, chunk_count, zero=False),
    stage1,
    *stage2,
    stage3,
    Release(ch_a),
    Release(ch_b),
    Release(ch_inc_a),
    Release(ch_inc_b),
  ]
  if seed_buf is not None:
    tiled_branch.append(Release(seed_buf))
  fallback = orig_stmt if orig_stmt is not None else s
  guard = _guard_with_extras(cmp("gt", n_expr, chunk_c), extra_guards or [])
  return [If(guard, tiled_branch, [fallback])]


def _semiring_mul_identity(mul_op: str, elt: ScalarType) -> Expr | None:
  if mul_op == "mul":
    return Const(1.0 if elt.kind == "f" else 1, elt)
  if mul_op == "add":
    return Const(0.0 if elt.kind == "f" else 0, elt)
  if mul_op == "and" and elt.kind == "b":
    return Const(True, elt)
  return None


def _lift_gpu_semiring_affine_scan(
  s: IndexScan,
  add_op: str,
  mul_op: str,
  a_expr: Expr,
  b_expr: Expr,
  extra_guards: list[Expr] | None,
  orig_stmt: Stmt | None,
) -> list[Stmt] | None:
  """Lift a seeded 1-D semiring-affine ``IndexScan`` (``s_t = (a_t * s_{t-1}) + b_t``)
  directly into a single 1-D associative 2-field ``IndexScan`` so GPU lowering executes
  it in one single-pass decoupled look-back kernel with coalesced memory accesses."""
  f = s.fold
  if f.init is None or f.carries or s.scope.owned:
    return None
  if not all(isinstance(st, (Assign, ir.Comment)) for st in (*s.body, *f.combine)):
    return None
  elt = f.a.type.strong
  acc_elt = _acc_type(elt)
  mul_id = _semiring_mul_identity(mul_op, acc_elt)
  if mul_id is None:
    return None
  body_defs = {v.uid for st in ir.walk_stmts(s.body) for v in ir.stmt_defs(st)}
  if body_defs:
    emit_used = {
      x.uid for st in ir.walk_stmts(s.emit) for e in ir.stmt_exprs(st) for x in ir.walk_expr(e) if isinstance(x, Var)
    }
    if body_defs & emit_used:
      return None

  t_var = Var("cs_t", I)
  cl_ab = Cloner({s.index.uid: t_var})
  a_val = cast(cl_ab.expr(a_expr), acc_elt)
  b_val = cast(cl_ab.expr(b_expr), acc_elt)

  la, ra = Var("cs_la", acc_elt), Var("cs_ra", acc_elt)
  lb, rb = Var("cs_lb", acc_elt), Var("cs_rb", acc_elt)
  resa, resb = Var("cs_resa", acc_elt), Var("cs_resb", acc_elt)
  fold = Fold(
    result=resa,
    value=a_val,
    a=la,
    b=ra,
    combine=[],
    combined=ops.prim(mul_op, (ra, la), acc_elt),
    init=mul_id,
    op="structured",
    carries=[
      Carry(
        result=resb,
        value=b_val,
        a=lb,
        b=rb,
        combined=ops.prim(add_op, (ops.prim(mul_op, (ra, lb), acc_elt), rb), acc_elt),
        init=cast(f.init, acc_elt),
      )
    ],
  )
  cl_emit = Cloner({s.index.uid: t_var, f.result.uid: cast(resb, f.result.type)})
  new_emit = cl_emit.block(s.emit)
  lifted = IndexScan(
    n=s.n,
    index=t_var,
    body=[],
    fold=fold,
    emit=new_emit,
    scope=Scope("loop"),
    parallel=True,
    loc=s.loc,
  )
  if extra_guards:
    fallback = orig_stmt if orig_stmt is not None else s
    guard = _guard_with_extras(cmp("gt", s.n, ZERO), extra_guards)
    return [If(guard, [lifted], [fallback])]
  return [lifted]


def _try_tile_index_scan(
  s: IndexScan,
  owner: Scope,
  buffers: BufferInfo,
  facts: IndexFacts,
  *,
  is_gpu: bool,
  batch_shape: tuple[Expr, ...] = (),
  batch_index: tuple[Var, ...] = (),
  orig_stmt: Stmt | None = None,
) -> list[Stmt] | None:
  """Analyze an ``ir.IndexScan`` via ``algebraic_properties`` and tile it into a 3-stage parallel scan."""
  extra_guards = _validate_index_scan_safe(s, buffers, facts)
  if extra_guards is None:
    return None
  if batch_index:
    b_uids = {v.uid for v in batch_index}
    if any(_expr_uses_uids(g, b_uids) for g in extra_guards):
      return None

  f = s.fold
  all_left = [f.a, *(cy.a for cy in f.carries)]
  all_right = [f.b, *(cy.b for cy in f.carries)]
  all_out = [f.combined, *(cy.combined for cy in f.carries)]

  # Check if combiner references s.index or variables defined in s.body (time-varying combiner)
  body_defs = {s.index.uid} | {v.uid for st in ir.walk_stmts(s.body) for v in ir.stmt_defs(st)}
  comb_uses_body = any(_expr_uses_uids(e, body_defs) for e in all_out) or any(
    _expr_uses_uids(e, body_defs) for st in ir.walk_stmts(f.combine) for e in ir.stmt_exprs(st)
  )

  # 1. Direct associative combiner proof via analyze_combiner_ir
  same_types = all(
    lv.type.strong is rv.type.strong and oe.type.strong is lv.type.strong
    for lv, rv, oe in zip(all_left, all_right, all_out, strict=True)
  )
  if same_types and not comb_uses_body:
    laws = analyze_combiner_ir(f.combine, all_left, all_right, all_out)
    if bool(laws) and all(law.associative for law in laws):
      # Standalone 1D associative IndexScan:
      # On GPU, lower_scan lowers any certified 1-D associative IndexScan (including
      # custom user combiners with f.op is None and coupled multi-field carries) into
      # a single-pass decoupled look-back kernel without 3-stage chunking.
      if not batch_shape and is_gpu:
        if not s.parallel:
          s.parallel = True
          return [s]
        return None
      if not batch_shape and s.parallel and f.op is not None:
        if f.op in ops.ASSOCIATIVE and not f.carries and not f.combine:
          return None
      op_name = f.op
      if op_name is None:
        can = laws[0].canonical_op if len(laws) == 1 else None
        op_name = can if can in ops.ASSOCIATIVE else "structured"
      return _tile_assoc_index_scan(
        s,
        owner,
        op_name,
        batch_shape=batch_shape,
        batch_index=batch_index,
        orig_stmt=orig_stmt,
        extra_guards=extra_guards,
      )

  # 2. Non-associative recurrence lifted to semiring affine transition monoid
  #    (e.g. par.scan(lambda acc, x: 0.9 * acc + x, x, init=s0) or tropical max(acc + a, x)).
  if not f.carries:
    body_map = {st.var.uid: st.value for st in s.body if isinstance(st, Assign)}
    comb_map = {st.var.uid: st.value for st in f.combine if isinstance(st, Assign)}
    val_resolved = _resolve_local(f.value, body_map)
    full_map = {**body_map, **comb_map, f.b.uid: val_resolved}
    step_resolved = _resolve_local(f.combined, full_map)
    elt = f.a.type.strong
    semi = _extract_semiring_affine(step_resolved, f.a.uid, elt)
    if semi is not None:
      add_op, mul_op, a_expr, b_expr = semi
      # Preserve unseeded trivial subtraction (a == 1) as sequential when init is None
      if f.init is None and add_op == "add" and mul_op == "mul" and ops.is_const(a_expr, 1):
        return None
      if is_pure_expr(a_expr) and is_pure_expr(b_expr):
        if is_gpu and not batch_shape and f.init is not None and not s.scope.owned:
          lifted = _lift_gpu_semiring_affine_scan(s, add_op, mul_op, a_expr, b_expr, extra_guards, orig_stmt)
          if lifted is not None:
            return lifted
        return _tile_semiring_affine_index_scan(
          s,
          add_op,
          mul_op,
          a_expr,
          b_expr,
          owner,
          batch_shape=batch_shape,
          batch_index=batch_index,
          orig_stmt=orig_stmt,
          extra_guards=extra_guards,
        )

  # 3. Seeded multi-state (k = 2..4) linear/affine IndexScan (e.g. complex SSM / 2nd-order IIR via par.scan)
  if (
    f.carries
    and f.init is not None
    and 2 <= len(all_left) <= MAX_COUPLED_STATES
    and all(isinstance(st, (Assign, ir.Comment)) for st in (*s.body, *f.combine))
  ):
    elt = all_left[0].type.strong
    if (elt.is_float or elt.is_int) and all(lv.type.strong is elt for lv in all_left):
      body_map = {st.var.uid: st.value for st in s.body if isinstance(st, Assign)}
      comb_map = {st.var.uid: st.value for st in f.combine if isinstance(st, Assign)}
      local_def_uids = set(body_map) | set(comb_map)
      all_val = [f.value, *(cy.value for cy in f.carries)]
      full_map = {
        **body_map,
        **comb_map,
        **{rv.uid: _resolve_local(v, body_map) for rv, v in zip(all_right, all_val, strict=True)},
      }
      state_uids = {lv.uid for lv in all_left}
      mat_rows: list[list[Expr]] = []
      bias_vec: list[Expr] = []
      ok_lin = True
      for oe in all_out:
        res_e = _resolve_local(oe, full_map)
        lf = _extract_linear_form(res_e, state_uids, elt)
        if lf is None:
          ok_lin = False
          break
        c_dict, b_e = lf
        row = [c_dict.get(lv.uid, _zero_const(elt)) for lv in all_left]
        if not (all(is_pure_expr(x) for x in row) and is_pure_expr(b_e)):
          ok_lin = False
          break
        if any(isinstance(n, Var) and n.uid in local_def_uids for expr in (*row, b_e) for n in ir.walk_expr(expr)):
          ok_lin = False
          break
        mat_rows.append(row)
        bias_vec.append(b_e)
      if ok_lin and _certify_matrix_affine(len(all_left), elt):
        return _tile_coupled_kstate_index_scan(
          s,
          mat_rows,
          bias_vec,
          owner,
          batch_shape=batch_shape,
          batch_index=batch_index,
          orig_stmt=orig_stmt,
          extra_guards=extra_guards,
        )

  return None


def _tile_coupled_kstate_index_scan(
  s: IndexScan,
  mat_rows: list[list[Expr]],
  bias_vec: list[Expr],
  owner: Scope,
  batch_shape: tuple[Expr, ...] = (),
  batch_index: tuple[Var, ...] = (),
  orig_stmt: Stmt | None = None,
  extra_guards: list[Expr] | None = None,
) -> list[Stmt]:
  """Rewrite a seeded coupled k-state linear/affine ``IndexScan`` into a 3-stage parallel scan."""
  f = s.fold
  all_left = [f.a, *(cy.a for cy in f.carries)]
  all_res = [f.result, *(cy.result for cy in f.carries)]
  all_init = [f.init, *(cy.init for cy in f.carries)]
  k = len(all_left)
  elt = all_left[0].type.strong
  acc_elt = _acc_type(elt)
  n_expr = s.n
  chunk_c = Const(AFFINE_CHUNK, I)
  zero_c = _zero_const(acc_elt)
  one_c = _one_const(acc_elt)

  nc = Var("ts_nc", I)
  nc_assign = Assign(nc, idiv(iadd(n_expr, Const(AFFINE_CHUNK - 1, I)), chunk_c))
  chunk_shape = (*batch_shape, nc)
  chunk_count = iprod(chunk_shape)

  ch_m = [[Var(f"ts_chM_{i}_{j}", BufType(acc_elt)) for j in range(k)] for i in range(k)]
  ch_b = [Var(f"ts_chB_{i}", BufType(acc_elt)) for i in range(k)]
  ch_in = [Var(f"ts_in_{i}", BufType(acc_elt)) for i in range(k)]
  all_bufs = [b for row in ch_m for b in row] + ch_b + ch_in
  owner.owned.extend(all_bufs)

  # Stage 1: Parallel IndexMap over (*batch, nc) computing (M_c, b_c)
  s1_b = tuple(Var("ts1b", I) for _ in batch_shape)
  s1_c = Var("ts1c", I)
  s1_t = Var("ts1t", I)
  s1_start = Var("ts1s", I)
  s1_stop = Var("ts1e", I)
  b_subst1 = {bv.uid: nb for bv, nb in zip(batch_index, s1_b)}
  cl1 = Cloner({**b_subst1, s.index.uid: s1_t})

  m_acc = [[Var(f"ts1ma_{i}_{j}", acc_elt) for j in range(k)] for i in range(k)]
  b_acc = [Var(f"ts1ba_{i}", acc_elt) for i in range(k)]
  m_cur = [[Var(f"ts1mc_{i}_{j}", acc_elt) for j in range(k)] for i in range(k)]
  b_cur = [Var(f"ts1bc_{i}", acc_elt) for i in range(k)]
  m_nxt = [[Var(f"ts1mn_{i}_{j}", acc_elt) for j in range(k)] for i in range(k)]
  b_nxt = [Var(f"ts1bn_{i}", acc_elt) for i in range(k)]

  s1_loop: list[Stmt] = []
  for i in range(k):
    for j in range(k):
      s1_loop.append(Assign(m_cur[i][j], cast(cl1.expr(mat_rows[i][j]), acc_elt)))
    s1_loop.append(Assign(b_cur[i], cast(cl1.expr(bias_vec[i]), acc_elt)))
  for i in range(k):
    for j in range(k):
      acc_e: Expr = zero_c
      for r in range(k):
        acc_e = _simp_add(acc_e, _simp_mul(m_cur[i][r], m_acc[r][j], acc_elt), acc_elt)
      s1_loop.append(Assign(m_nxt[i][j], acc_e))
    b_e: Expr = b_cur[i]
    for r in range(k):
      b_e = _simp_add(_simp_mul(m_cur[i][r], b_acc[r], acc_elt), b_e, acc_elt)
    s1_loop.append(Assign(b_nxt[i], b_e))
  for i in range(k):
    for j in range(k):
      s1_loop.append(Assign(m_acc[i][j], m_nxt[i][j]))
    s1_loop.append(Assign(b_acc[i], b_nxt[i]))

  s1_pos = row_major_index((*s1_b, s1_c), chunk_shape)
  s1_scope = Scope("loop")
  s1_body: list[Stmt] = [
    Assign(s1_start, imul(s1_c, chunk_c)),
    Assign(s1_stop, imin(iadd(s1_start, chunk_c), n_expr)),
    *(Assign(m_acc[i][j], one_c if i == j else zero_c) for i in range(k) for j in range(k)),
    *(Assign(b_acc[i], zero_c) for i in range(k)),
    ForRange(s1_t, s1_start, s1_stop, ONE, s1_loop, Scope("loop")),
    *(Store(ch_m[i][j], s1_pos, m_acc[i][j]) for i in range(k) for j in range(k)),
    *(Store(ch_b[i], s1_pos, b_acc[i]) for i in range(k)),
    ReleaseScope(s1_scope),
  ]
  stage1 = IndexMap(shape=chunk_shape, index=(*s1_b, s1_c), body=s1_body, scope=s1_scope, parallel=True, loc=s.loc)

  # Stage 2: Inter-chunk prefix scan over nc
  s2_b = tuple(Var("ts2b", I) for _ in batch_shape)
  s2_c = Var("ts2c", I)
  s2_run = [Var(f"ts2r_{i}", acc_elt) for i in range(k)]
  s2_nxt = [Var(f"ts2n_{i}", acc_elt) for i in range(k)]
  s2_pos = row_major_index((*s2_b, s2_c), chunk_shape)
  cl2 = Cloner({bv.uid: nb for bv, nb in zip(batch_index, s2_b)})
  s2_loop_body: list[Stmt] = [*(Store(ch_in[i], s2_pos, s2_run[i]) for i in range(k))]
  for i in range(k):
    e: Expr = Load(ch_b[i], s2_pos)
    for j in range(k):
      e = _simp_add(ops.prim("mul", (Load(ch_m[i][j], s2_pos), s2_run[j]), acc_elt), e, acc_elt)
    s2_loop_body.append(Assign(s2_nxt[i], e))
  for i in range(k):
    s2_loop_body.append(Assign(s2_run[i], s2_nxt[i]))
  s2_inits = [Assign(s2_run[i], cast(cl2.expr(all_init[i]), acc_elt)) for i in range(k)]  # type: ignore[arg-type]
  if not batch_shape:
    stage2: list[Stmt] = [*s2_inits, ForRange(s2_c, ZERO, nc, ONE, s2_loop_body, Scope("loop"))]
  else:
    s2_scope = Scope("loop")
    stage2 = [
      IndexMap(
        shape=batch_shape,
        index=s2_b,
        body=[*s2_inits, ForRange(s2_c, ZERO, nc, ONE, s2_loop_body, Scope("loop")), ReleaseScope(s2_scope)],
        scope=s2_scope,
        parallel=True,
        loc=s.loc,
      )
    ]

  # Stage 3: Parallel block fixup & emit
  s3_b = tuple(Var("ts3b", I) for _ in batch_shape)
  s3_c = Var("ts3c", I)
  s3_t = Var("ts3t", I)
  s3_start = Var("ts3s", I)
  s3_stop = Var("ts3e", I)
  s3_st = [Var(f"ts3s_{i}", acc_elt) for i in range(k)]
  s3_nxt = [Var(f"ts3n_{i}", acc_elt) for i in range(k)]
  b_subst3 = {bv.uid: nb for bv, nb in zip(batch_index, s3_b)}
  s3_pos = row_major_index((*s3_b, s3_c), chunk_shape)
  cl3 = Cloner({**b_subst3, s.index.uid: s3_t})
  s3_loop: list[Stmt] = cl3.block(s.body)
  for i in range(k):
    e = cast(cl3.expr(bias_vec[i]), acc_elt)
    for j in range(k):
      e = _simp_add(_simp_mul(cast(cl3.expr(mat_rows[i][j]), acc_elt), s3_st[j], acc_elt), e, acc_elt)
    s3_loop.append(Assign(s3_nxt[i], e))
  for i in range(k):
    s3_loop.append(Assign(s3_st[i], s3_nxt[i]))
    s3_loop.append(Assign(cl3.var(all_res[i]), cast(s3_st[i], all_res[i].type)))
  s3_loop.extend(cl3.block(s.emit))
  s3_scope = Scope("loop")
  stage3 = IndexMap(
    shape=chunk_shape,
    index=(*s3_b, s3_c),
    body=[
      Assign(s3_start, imul(s3_c, chunk_c)),
      Assign(s3_stop, imin(iadd(s3_start, chunk_c), n_expr)),
      *(Assign(s3_st[i], Load(ch_in[i], s3_pos)) for i in range(k)),
      ForRange(s3_t, s3_start, s3_stop, ONE, s3_loop, Scope("loop")),
      ReleaseScope(s3_scope),
    ],
    scope=s3_scope,
    parallel=True,
    loc=s.loc,
  )

  tiled_branch: list[Stmt] = [
    nc_assign,
    *(Alloc(b, chunk_count, zero=False) for b in all_bufs),
    stage1,
    *stage2,
    stage3,
    *(Release(b) for b in all_bufs),
  ]
  fallback = orig_stmt if orig_stmt is not None else s
  guard = _guard_with_extras(cmp("gt", n_expr, chunk_c), extra_guards or [])
  return [If(guard, tiled_branch, [fallback])]


# ---------------------------------------------------------------------------
# Case 2: Scalar Associative & Semiring Affine ForRange Recurrences
# ---------------------------------------------------------------------------


@dataclass
class _AssocScalarMatch:
  """Parsed associative scalar recurrence ``s = F(s, x(t))`` certified by ``analyze_combiner_ir``."""

  state_var: Var
  elt: ScalarType
  x_expr: Expr
  comb_block: list[Stmt]
  l_var: Var
  r_var: Var
  comb_out: Expr
  canonical_op: str | None
  non_check_body: list[Stmt]
  has_stores: bool
  checks: list[Check]


def _match_assoc_scalar_for_range(
  loop: ForRange, outer_vars: dict[int, Var], buffers: BufferInfo, facts: IndexFacts
) -> _AssocScalarMatch | None:
  """Match a single-state associative scalar ``ForRange`` certified by :func:`analyze_combiner_ir`."""
  if not _is_unit_for_range(loop):
    return None
  body = [s for s in loop.body if not isinstance(s, (ir.Comment, ReleaseScope))]
  if not body or any(not isinstance(s, (Assign, Store, Check)) for s in body):
    return None

  carried = [s for s in body if isinstance(s, Assign) and s.var.uid in outer_vars]
  if len(carried) != 1:
    return None
  update_stmt = carried[0]
  state_var = update_stmt.var
  if not isinstance(state_var.type, ScalarType):
    return None
  elt = state_var.type.strong

  local_assigns = [s for s in body if isinstance(s, Assign) and s is not update_stmt]
  if len({a.var.uid for a in local_assigns}) != len(local_assigns):
    return None
  val_map = {a.var.uid: a.value for a in local_assigns}
  if not all(is_pure_expr(a.value) for a in local_assigns) or not is_pure_expr(update_stmt.value):
    return None

  extracted = _extract_assoc_combiner(update_stmt.value, state_var, local_assigns)
  if extracted is None:
    return None
  x_expr, comb_block, l_var, r_var, comb_out, canonical_op = extracted

  if not _validate_for_range_stores(body, loop, {state_var.uid}, val_map, buffers, facts):
    return None
  checks = [s for s in body if isinstance(s, Check)]
  loop_defs = {*val_map, state_var.uid}
  if any(_expr_uses_uids(e, loop_defs) for chk in checks for e in ir.stmt_exprs(chk)):
    return None
  if _hoist_upper_checks(checks, loop.var, loop.stop) is None:
    return None

  non_check_body = [s for s in body if not isinstance(s, Check)]
  has_stores = any(isinstance(s, Store) for s in non_check_body)
  return _AssocScalarMatch(
    state_var=state_var,
    elt=elt,
    x_expr=x_expr,
    comb_block=comb_block,
    l_var=l_var,
    r_var=r_var,
    comb_out=comb_out,
    canonical_op=canonical_op,
    non_check_body=non_check_body,
    has_stores=has_stores,
    checks=checks,
  )


def _rewrite_assoc_scalar_loop(
  loop: ForRange,
  m: _AssocScalarMatch,
  owner: Scope,
  batch_shape: tuple[Expr, ...] = (),
  batch_index: tuple[Var, ...] = (),
  init_expr: Expr | None = None,
) -> list[Stmt]:
  """Rewrite an associative scalar ``ForRange`` into a 3-stage parallel chunkwise scan."""
  elt = m.elt
  t_stop = loop.stop
  t_var = loop.var
  chunk_c = Const(AFFINE_CHUNK, I)

  hoisted_checks = _hoist_upper_checks(m.checks, t_var, t_stop)
  assert hoisted_checks is not None
  nc = Var("ts_nc", I)
  nc_assign = Assign(nc, idiv(iadd(t_stop, Const(AFFINE_CHUNK - 1, I)), chunk_c))
  chunk_shape = (*batch_shape, nc)
  chunk_count = iprod(chunk_shape)

  ch_s = Var("ts_chS", BufType(elt))
  owner.owned.append(ch_s)
  ch_in: Var | None = None
  if m.has_stores:
    ch_in = Var("ts_in", BufType(elt))
    owner.owned.append(ch_in)

  # Stage 1: Parallel block-local fold over (*batch, nc)
  s1_b = tuple(Var("ts1b", I) for _ in batch_shape)
  s1_c = Var("ts1c", I)
  s1_t = Var("ts1t", I)
  s1_start = Var("ts1s", I)
  s1_stop = Var("ts1e", I)
  s1_acc = Var("ts1acc", elt)
  b_subst1 = {bv.uid: nb for bv, nb in zip(batch_index, s1_b)}
  cl1_0 = Cloner({**b_subst1, t_var.uid: s1_start})
  cl1_t = Cloner({**b_subst1, t_var.uid: s1_t})
  s1_step = _inline_combiner_step([s1_acc], [cl1_t.expr(m.x_expr)], [m.l_var], [m.r_var], m.comb_block, [m.comb_out])
  s1_pos = row_major_index((*s1_b, s1_c), chunk_shape)
  s1_scope = Scope("loop")
  stage1 = IndexMap(
    shape=chunk_shape,
    index=(*s1_b, s1_c),
    body=[
      Assign(s1_start, imul(s1_c, chunk_c)),
      Assign(s1_stop, imin(iadd(s1_start, chunk_c), t_stop)),
      Assign(s1_acc, cast(cl1_0.expr(m.x_expr), elt)),
      ForRange(s1_t, iadd(s1_start, ONE), s1_stop, ONE, s1_step, Scope("loop")),
      Store(ch_s, s1_pos, s1_acc),
      ReleaseScope(s1_scope),
    ],
    scope=s1_scope,
    parallel=True,
    loc=None,
  )

  # Stage 2: Inter-chunk prefix scan
  if not batch_shape:
    s2_c = Var("ts2c", I)
    s2_run = Var("ts2run", elt)
    s2_body: list[Stmt] = []
    if ch_in is not None:
      s2_body.append(Store(ch_in, s2_c, s2_run))
    s2_body.extend(
      _inline_combiner_step([s2_run], [Load(ch_s, s2_c)], [m.l_var], [m.r_var], m.comb_block, [m.comb_out])
    )
    stage2: list[Stmt] = [
      Assign(s2_run, cast(m.state_var if init_expr is None else init_expr, elt)),
      ForRange(s2_c, ZERO, nc, ONE, s2_body, Scope("loop")),
      Assign(m.state_var, cast(s2_run, m.state_var.type)),
    ]
  else:
    s2_b = tuple(Var("ts2b", I) for _ in batch_shape)
    s2_c = Var("ts2c", I)
    s2_run = Var("ts2run", elt)
    s2_pos = row_major_index((*s2_b, s2_c), chunk_shape)
    cl2 = Cloner({bv.uid: nb for bv, nb in zip(batch_index, s2_b)})
    s2_body = []
    if ch_in is not None:
      s2_body.append(Store(ch_in, s2_pos, s2_run))
    s2_body.extend(
      _inline_combiner_step([s2_run], [Load(ch_s, s2_pos)], [m.l_var], [m.r_var], m.comb_block, [m.comb_out])
    )
    s2_scope = Scope("loop")
    stage2 = [
      IndexMap(
        shape=batch_shape,
        index=s2_b,
        body=[
          Assign(s2_run, cast(cl2.expr(init_expr) if init_expr is not None else _zero_const(elt), elt)),
          ForRange(s2_c, ZERO, nc, ONE, s2_body, Scope("loop")),
          ReleaseScope(s2_scope),
        ],
        scope=s2_scope,
        parallel=True,
        loc=None,
      )
    ]

  # Stage 3: Parallel block fixup (only needed if loop has stores)
  stage3_stmts: list[Stmt] = []
  if ch_in is not None:
    s3_b = tuple(Var("ts3b", I) for _ in batch_shape)
    s3_c = Var("ts3c", I)
    s3_t = Var("ts3t", I)
    s3_start = Var("ts3s", I)
    s3_stop = Var("ts3e", I)
    s3_st = Var("ts3st", m.state_var.type)
    s3_pos = row_major_index((*s3_b, s3_c), chunk_shape)
    cl3 = Cloner(
      {
        **{bv.uid: nb for bv, nb in zip(batch_index, s3_b)},
        t_var.uid: s3_t,
        m.state_var.uid: s3_st,
      }
    )
    s3_loop_body = cl3.block(m.non_check_body)
    s3_scope = Scope("loop")
    stage3_stmts.append(
      IndexMap(
        shape=chunk_shape,
        index=(*s3_b, s3_c),
        body=[
          Assign(s3_start, imul(s3_c, chunk_c)),
          Assign(s3_stop, imin(iadd(s3_start, chunk_c), t_stop)),
          Assign(s3_st, cast(Load(ch_in, s3_pos), m.state_var.type)),
          ForRange(s3_t, s3_start, s3_stop, ONE, s3_loop_body, Scope("loop")),
          ReleaseScope(s3_scope),
        ],
        scope=s3_scope,
        parallel=True,
        loc=None,
      )
    )

  tiled_branch: list[Stmt] = [
    *hoisted_checks,
    nc_assign,
    Alloc(ch_s, chunk_count, zero=False),
    *([Alloc(ch_in, chunk_count, zero=False)] if ch_in is not None else []),
    stage1,
    *stage2,
    *stage3_stmts,
    Release(ch_s),
    *([Release(ch_in)] if ch_in is not None else []),
  ]
  if not batch_shape:
    return [If(cmp("gt", t_stop, chunk_c), tiled_branch, [loop])]
  return tiled_branch


@dataclass
class _SemiringAffineMatch:
  """Parsed semiring affine recurrence ``s = (a(t) ⊗ s) ⊕ b(t)`` with its disjoint output stores."""

  state_var: Var
  elt: ScalarType
  add_op: str
  mul_op: str
  a_expr: Expr
  b_expr: Expr
  non_check_body: list[Stmt]
  has_stores: bool
  checks: list[Check]


def _match_semiring_affine_for_range(
  loop: ForRange, outer_vars: dict[int, Var], buffers: BufferInfo, facts: IndexFacts
) -> _SemiringAffineMatch | None:
  """Match a single-state semiring affine ``ForRange`` (standard affine or tropical max-plus/min-plus)."""
  if not _is_nonneg_const_unit_for_range(loop):
    return None
  body = [s for s in loop.body if not isinstance(s, (ir.Comment, ReleaseScope))]
  if not body or any(not isinstance(s, (Assign, Store, Check)) for s in body):
    return None

  carried = [s for s in body if isinstance(s, Assign) and s.var.uid in outer_vars]
  if len(carried) != 1:
    return None
  update_stmt = carried[0]
  state_var = update_stmt.var
  if not isinstance(state_var.type, ScalarType):
    return None
  elt = state_var.type.strong
  if not (elt.is_float or elt.is_int):
    return None

  local_assigns = [s for s in body if isinstance(s, Assign) and s is not update_stmt]
  if len({a.var.uid for a in local_assigns}) != len(local_assigns):
    return None
  val_map = {a.var.uid: a.value for a in local_assigns}
  resolved_next = _resolve_local(update_stmt.value, val_map)
  semi = _extract_semiring_affine(resolved_next, state_var.uid, elt)
  if semi is None:
    return None
  add_op, mul_op, a_expr, b_expr = semi
  if not (is_pure_expr(a_expr) and is_pure_expr(b_expr)):
    return None

  if not _validate_for_range_stores(body, loop, {state_var.uid}, val_map, buffers, facts):
    return None
  checks = [s for s in body if isinstance(s, Check)]
  loop_defs = {*val_map, state_var.uid}
  if any(_expr_uses_uids(e, loop_defs) for chk in checks for e in ir.stmt_exprs(chk)):
    return None
  if _hoist_upper_checks(checks, loop.var, loop.stop, loop.start) is None:
    return None

  non_check_body = [s for s in body if not isinstance(s, Check)]
  has_stores = any(isinstance(s, Store) for s in non_check_body)
  return _SemiringAffineMatch(
    state_var=state_var,
    elt=elt,
    add_op=add_op,
    mul_op=mul_op,
    a_expr=a_expr,
    b_expr=b_expr,
    non_check_body=non_check_body,
    has_stores=has_stores,
    checks=checks,
  )


def _try_gpu_chained_affine_for_range(
  loop: ForRange,
  m: _SemiringAffineMatch,
) -> list[Stmt] | None:
  """Lift a 1-D semiring-affine ``ForRange`` (with dead post-loop scalar state) into a
  single-pass 2-field associative ``IndexScan`` so CUDA lowering uses ``ChainedScanPlan``."""
  if not m.has_stores:
    return None
  acc_elt = _acc_type(m.elt)
  mul_id = _semiring_mul_identity(m.mul_op, acc_elt)
  if mul_id is None:
    return None
  hoisted_checks = _hoist_upper_checks(m.checks, loop.var, loop.stop, loop.start)
  if hoisted_checks is None:
    return None

  # Collect pure local assigns and identify SSA vars holding the post-update state value.
  # In SSA form, `s_next = a * s + b; out[t] = f(s_next); s_tmp = s_next; s = s_tmp` places
  # the store after `s_next` is computed and before the carried copy-back `s = s_tmp`.
  val_map: dict[int, Expr] = {}
  update_stmt: Assign | None = None
  stores: list[Store] = []
  for st in m.non_check_body:
    if isinstance(st, Assign):
      if st.var.uid == m.state_var.uid:
        update_stmt = st
      else:
        if not is_pure_expr(st.value):
          return None
        val_map[st.var.uid] = st.value
    elif isinstance(st, Store):
      stores.append(st)
  if update_stmt is None or not stores:
    return None

  resolved_next = _resolve_local(update_stmt.value, val_map)
  post_state_uids: set[int] = set()
  for uid, val in val_map.items():
    if ir.same(_resolve_local(val, val_map), resolved_next):
      post_state_uids.add(uid)

  def _resolve_with_post_state(e: Expr, state_repl: Expr, seen_post: bool) -> Expr:
    """Inline local assigns while replacing post-update state vars with ``state_repl``."""
    if isinstance(e, Var):
      if e.uid in post_state_uids or (seen_post and e.uid == m.state_var.uid):
        return cast(state_repl, e.type) if e.type != state_repl.type else state_repl
      if e.uid in val_map:
        return _resolve_with_post_state(val_map[e.uid], state_repl, seen_post)
      return e
    if isinstance(e, Prim):
      return Prim(e.op, tuple(_resolve_with_post_state(a, state_repl, seen_post) for a in e.args), e.type)
    if isinstance(e, Cast):
      return Cast(_resolve_with_post_state(e.arg, state_repl, seen_post), e.type)
    if isinstance(e, Load):
      return Load(e.buf, _resolve_with_post_state(e.index, state_repl, seen_post))
    if isinstance(e, ir.RtCall):
      return ir.RtCall(
        e.name, tuple(_resolve_with_post_state(a, state_repl, seen_post) for a in e.args), e.type, e.pure
      )
    return e

  start_i = int(loop.start.value) if isinstance(loop.start, Const) else 0
  t_var = Var("cs_t", I)
  t_orig: Expr = t_var if start_i == 0 else iadd(loop.start, t_var)
  len_e: Expr = loop.stop if start_i == 0 else isub(loop.stop, loop.start)

  cl_ab = Cloner({loop.var.uid: t_orig})
  a_val = cast(cl_ab.expr(m.a_expr), acc_elt)
  b_val = cast(cl_ab.expr(m.b_expr), acc_elt)

  la, ra = Var("cs_la", acc_elt), Var("cs_ra", acc_elt)
  lb, rb = Var("cs_lb", acc_elt), Var("cs_rb", acc_elt)
  resa, resb = Var("cs_resa", acc_elt), Var("cs_resb", acc_elt)
  fold = Fold(
    result=resa,
    value=a_val,
    a=la,
    b=ra,
    combine=[],
    combined=ops.prim(m.mul_op, (ra, la), acc_elt),
    init=mul_id,
    op="structured",
    carries=[
      Carry(
        result=resb,
        value=b_val,
        a=lb,
        b=rb,
        combined=ops.prim(m.add_op, (ops.prim(m.mul_op, (ra, lb), acc_elt), rb), acc_elt),
        init=cast(m.state_var, acc_elt),
      )
    ],
  )

  # Build emit stores; reject any store that depends on the pre-update state value.
  state_repl = cast(resb, m.state_var.type)
  seen_upd = False
  new_emit: list[Stmt] = []
  for st in m.non_check_body:
    if st is update_stmt:
      seen_upd = True
      continue
    if isinstance(st, Store):
      res_idx = _resolve_with_post_state(st.index, state_repl, seen_upd)
      res_val = _resolve_with_post_state(st.value, state_repl, seen_upd)
      if _expr_uses_uids(res_idx, {m.state_var.uid}) or _expr_uses_uids(res_val, {m.state_var.uid}):
        return None
      new_emit.append(
        Store(st.buf, subst_expr(res_idx, {loop.var.uid: t_orig}), subst_expr(res_val, {loop.var.uid: t_orig}))
      )

  lifted = IndexScan(
    n=len_e,
    index=t_var,
    body=[],
    fold=fold,
    emit=new_emit,
    scope=Scope("loop"),
    parallel=True,
    loc=None,
  )
  return [If(cmp("gt", loop.stop, loop.start), [*hoisted_checks, lifted], [])]


def _rewrite_semiring_affine_loop(
  loop: ForRange,
  m: _SemiringAffineMatch,
  owner: Scope,
  batch_shape: tuple[Expr, ...] = (),
  batch_index: tuple[Var, ...] = (),
  init_expr: Expr | None = None,
) -> list[Stmt]:
  """Rewrite a semiring affine recurrence into a 3-stage parallel chunkwise scan (``TileScan``)."""
  elt = m.elt
  acc_elt = _acc_type(elt)
  add_op, mul_op = m.add_op, m.mul_op
  t_start = loop.start
  start_zero = isinstance(t_start, Const) and int(t_start.value) == 0
  t_stop = loop.stop
  t_len = t_stop if start_zero else isub(t_stop, t_start)
  t_var = loop.var
  chunk_c = Const(AFFINE_CHUNK, I)

  hoisted_checks = _hoist_upper_checks(m.checks, t_var, t_stop, t_start)
  assert hoisted_checks is not None
  nc = Var("ts_nc", I)
  nc_assign = Assign(nc, idiv(iadd(t_len, Const(AFFINE_CHUNK - 1, I)), chunk_c))

  chunk_shape = (*batch_shape, nc)
  chunk_count = iprod(chunk_shape)
  ch_a = Var("ts_chA", BufType(acc_elt))
  ch_b = Var("ts_chB", BufType(acc_elt))
  owner.owned.extend([ch_a, ch_b])
  ch_in: Var | None = None
  if m.has_stores:
    ch_in = Var("ts_in", BufType(acc_elt))
    owner.owned.append(ch_in)

  # Stage 1: Parallel IndexMap over (*batch, nc) computing composite (A_c, B_c)
  # Start from t = s1_start so no semiring identity (e.g. -inf for max-plus) is needed!
  s1_b = tuple(Var("ts1b", I) for _ in batch_shape)
  s1_c = Var("ts1c", I)
  s1_t = Var("ts1t", I)
  s1_start = Var("ts1s", I)
  s1_stop = Var("ts1e", I)
  s1_aa = Var("ts1aa", acc_elt)
  s1_bb = Var("ts1bb", acc_elt)
  b_subst1 = {bv.uid: nb for bv, nb in zip(batch_index, s1_b)}
  cl1_0 = Cloner({**b_subst1, t_var.uid: s1_start})
  cl1_t = Cloner({**b_subst1, t_var.uid: s1_t})
  av1 = Var("ts1_av", acc_elt)
  bv1 = Var("ts1_bv", acc_elt)
  s1_loop_body: list[Stmt] = [
    Assign(av1, cast(cl1_t.expr(m.a_expr), acc_elt)),
    Assign(bv1, cast(cl1_t.expr(m.b_expr), acc_elt)),
    Assign(s1_aa, ops.prim(mul_op, (av1, s1_aa), acc_elt)),
    Assign(s1_bb, ops.prim(add_op, (ops.prim(mul_op, (av1, s1_bb), acc_elt), bv1), acc_elt)),
  ]
  s1_pos = row_major_index((*s1_b, s1_c), chunk_shape)
  s1_scope = Scope("loop")
  s1_body: list[Stmt] = [
    Assign(s1_start, imul(s1_c, chunk_c) if start_zero else iadd(t_start, imul(s1_c, chunk_c))),
    Assign(s1_stop, imin(iadd(s1_start, chunk_c), t_stop)),
    Assign(s1_aa, cast(cl1_0.expr(m.a_expr), acc_elt)),
    Assign(s1_bb, cast(cl1_0.expr(m.b_expr), acc_elt)),
    ForRange(s1_t, iadd(s1_start, ONE), s1_stop, ONE, s1_loop_body, Scope("loop")),
    Store(ch_a, s1_pos, s1_aa),
    Store(ch_b, s1_pos, s1_bb),
    ReleaseScope(s1_scope),
  ]
  stage1 = IndexMap(shape=chunk_shape, index=(*s1_b, s1_c), body=s1_body, scope=s1_scope, parallel=True, loc=None)

  # Stage 2: Inter-chunk prefix scan (C x shorter!)
  if not batch_shape:
    s2_c = Var("ts2c", I)
    s2_run = Var("ts2run", acc_elt)
    s2_body: list[Stmt] = []
    if ch_in is not None:
      s2_body.append(Store(ch_in, s2_c, s2_run))
    s2_body.append(
      Assign(
        s2_run,
        ops.prim(add_op, (ops.prim(mul_op, (Load(ch_a, s2_c), s2_run), acc_elt), Load(ch_b, s2_c)), acc_elt),
      )
    )
    stage2: list[Stmt] = [
      Assign(s2_run, cast(m.state_var if init_expr is None else init_expr, acc_elt)),
      ForRange(s2_c, ZERO, nc, ONE, s2_body, Scope("loop")),
      Assign(m.state_var, cast(s2_run, m.state_var.type)),
    ]
  else:
    s2_b = tuple(Var("ts2b", I) for _ in batch_shape)
    s2_c = Var("ts2c", I)
    s2_run = Var("ts2run", acc_elt)
    s2_pos = row_major_index((*s2_b, s2_c), chunk_shape)
    cl2 = Cloner({bv.uid: nb for bv, nb in zip(batch_index, s2_b)})
    s2_init = cast(cl2.expr(init_expr), acc_elt) if init_expr is not None else _zero_const(acc_elt)
    s2_body = []
    if ch_in is not None:
      s2_body.append(Store(ch_in, s2_pos, s2_run))
    s2_body.append(
      Assign(
        s2_run,
        ops.prim(add_op, (ops.prim(mul_op, (Load(ch_a, s2_pos), s2_run), acc_elt), Load(ch_b, s2_pos)), acc_elt),
      )
    )
    s2_scope = Scope("loop")
    stage2 = [
      IndexMap(
        shape=batch_shape,
        index=s2_b,
        body=[
          Assign(s2_run, s2_init),
          ForRange(s2_c, ZERO, nc, ONE, s2_body, Scope("loop")),
          ReleaseScope(s2_scope),
        ],
        scope=s2_scope,
        parallel=True,
        loc=None,
      )
    ]

  # Stage 3: Parallel IndexMap over (*batch, nc) finalizing all outputs
  stage3_stmts: list[Stmt] = []
  if ch_in is not None:
    s3_b = tuple(Var("ts3b", I) for _ in batch_shape)
    s3_c = Var("ts3c", I)
    s3_t = Var("ts3t", I)
    s3_start = Var("ts3s", I)
    s3_stop = Var("ts3e", I)
    s3_st = Var("ts3st", m.state_var.type)
    s3_pos = row_major_index((*s3_b, s3_c), chunk_shape)
    cl3 = Cloner(
      {
        **{bv.uid: nb for bv, nb in zip(batch_index, s3_b)},
        t_var.uid: s3_t,
        m.state_var.uid: s3_st,
      }
    )
    s3_loop_body = cl3.block(m.non_check_body)
    s3_scope = Scope("loop")
    stage3_stmts.append(
      IndexMap(
        shape=chunk_shape,
        index=(*s3_b, s3_c),
        body=[
          Assign(s3_start, imul(s3_c, chunk_c) if start_zero else iadd(t_start, imul(s3_c, chunk_c))),
          Assign(s3_stop, imin(iadd(s3_start, chunk_c), t_stop)),
          Assign(s3_st, cast(Load(ch_in, s3_pos), m.state_var.type)),
          ForRange(s3_t, s3_start, s3_stop, ONE, s3_loop_body, Scope("loop")),
          ReleaseScope(s3_scope),
        ],
        scope=s3_scope,
        parallel=True,
        loc=None,
      )
    )

  tiled_branch: list[Stmt] = [
    *hoisted_checks,
    nc_assign,
    Alloc(ch_a, chunk_count, zero=False),
    Alloc(ch_b, chunk_count, zero=False),
    *([Alloc(ch_in, chunk_count, zero=False)] if ch_in is not None else []),
    stage1,
    *stage2,
    *stage3_stmts,
    Release(ch_a),
    Release(ch_b),
    *([Release(ch_in)] if ch_in is not None else []),
  ]

  if not batch_shape:
    return [If(cmp("gt", t_len, chunk_c), tiled_branch, [loop])]
  return tiled_branch


# ---------------------------------------------------------------------------
# Case 3: Coupled k-State Linear/Affine Recurrences (Complex SSM / 2nd-Order IIR / Kalman)
# ---------------------------------------------------------------------------


@dataclass
class _CoupledKStateMatch:
  """Parsed coupled k-state affine recurrence ``s_t = M(t) @ s_{t-1} + b(t)``."""

  state_vars: list[Var]
  elt: ScalarType
  mat_rows: list[list[Expr]]  # k x k transition matrix expressions
  bias_vec: list[Expr]  # k bias expressions
  non_check_body: list[Stmt]
  has_stores: bool
  checks: list[Check]


def _match_coupled_kstate_for_range(
  loop: ForRange, outer_vars: dict[int, Var], buffers: BufferInfo, facts: IndexFacts
) -> _CoupledKStateMatch | None:
  """Match a coupled k-state (``2 <= k <= 4``) scalar linear/affine ``ForRange``."""
  if not _is_unit_for_range(loop):
    return None
  body = [s for s in loop.body if not isinstance(s, (ir.Comment, ReleaseScope))]
  if not body or any(not isinstance(s, (Assign, Store, Check)) for s in body):
    return None

  carried_stmts = [s for s in body if isinstance(s, Assign) and s.var.uid in outer_vars]
  seen_uids: list[int] = []
  state_vars: list[Var] = []
  for cs in carried_stmts:
    if cs.var.uid not in seen_uids:
      seen_uids.append(cs.var.uid)
      state_vars.append(cs.var)
  k = len(state_vars)
  if k < 2 or k > MAX_COUPLED_STATES:
    return None
  if not all(isinstance(v.type, ScalarType) for v in state_vars):
    return None
  elt = state_vars[0].type.strong
  if not (elt.is_float or elt.is_int) or any(v.type.strong is not elt for v in state_vars):
    return None

  # Sequentially evaluate assignments in body in terms of loop-entry state_vars
  state_uid_set = set(seen_uids)
  env: dict[int, Expr] = {v.uid: v for v in state_vars}
  local_val_map: dict[int, Expr] = {}
  for s in body:
    if isinstance(s, Assign):
      if not is_pure_expr(s.value):
        return None
      resolved = subst_expr(s.value, env)
      env[s.var.uid] = resolved
      if s.var.uid not in state_uid_set:
        local_val_map[s.var.uid] = s.value

  mat_rows: list[list[Expr]] = []
  bias_vec: list[Expr] = []
  for sv in state_vars:
    lf = _extract_linear_form(env[sv.uid], state_uid_set, elt)
    if lf is None:
      return None
    coeffs, bias = lf
    row = [coeffs.get(u, _zero_const(elt)) for u in seen_uids]
    if not (all(is_pure_expr(c) for c in row) and is_pure_expr(bias)):
      return None
    mat_rows.append(row)
    bias_vec.append(bias)

  if not _certify_matrix_affine(k, elt):
    return None
  if not _validate_for_range_stores(body, loop, state_uid_set, local_val_map, buffers, facts):
    return None

  checks = [s for s in body if isinstance(s, Check)]
  loop_defs = {*local_val_map, *state_uid_set}
  if any(_expr_uses_uids(e, loop_defs) for chk in checks for e in ir.stmt_exprs(chk)):
    return None
  if _hoist_upper_checks(checks, loop.var, loop.stop) is None:
    return None

  non_check_body = [s for s in body if not isinstance(s, Check)]
  has_stores = any(isinstance(s, Store) for s in non_check_body)
  return _CoupledKStateMatch(
    state_vars=state_vars,
    elt=elt,
    mat_rows=mat_rows,
    bias_vec=bias_vec,
    non_check_body=non_check_body,
    has_stores=has_stores,
    checks=checks,
  )


def _rewrite_coupled_kstate_loop(
  loop: ForRange,
  m: _CoupledKStateMatch,
  owner: Scope,
  batch_shape: tuple[Expr, ...] = (),
  batch_index: tuple[Var, ...] = (),
  init_exprs: list[Expr] | None = None,
) -> list[Stmt]:
  """Rewrite a coupled k-state linear/affine ``ForRange`` into a 3-stage parallel chunkwise scan."""
  k = len(m.state_vars)
  elt = m.elt
  acc_elt = _acc_type(elt)
  zero_c = _zero_const(acc_elt)
  one_c = _one_const(acc_elt)
  t_stop = loop.stop
  t_var = loop.var
  chunk_c = Const(AFFINE_CHUNK, I)

  hoisted_checks = _hoist_upper_checks(m.checks, t_var, t_stop)
  assert hoisted_checks is not None
  nc = Var("ts_nc", I)
  nc_assign = Assign(nc, idiv(iadd(t_stop, Const(AFFINE_CHUNK - 1, I)), chunk_c))
  chunk_shape = (*batch_shape, nc)
  chunk_count = iprod(chunk_shape)

  ch_m = [[Var(f"ts_chM_{i}_{j}", BufType(acc_elt)) for j in range(k)] for i in range(k)]
  ch_b = [Var(f"ts_chB_{i}", BufType(acc_elt)) for i in range(k)]
  ch_in = [Var(f"ts_in_{i}", BufType(acc_elt)) for i in range(k)] if m.has_stores else []
  all_bufs = [b for row in ch_m for b in row] + ch_b + ch_in
  owner.owned.extend(all_bufs)

  # Stage 1: Parallel IndexMap over (*batch, nc) computing composite (M_c, b_c)
  s1_b = tuple(Var("ts1b", I) for _ in batch_shape)
  s1_c = Var("ts1c", I)
  s1_t = Var("ts1t", I)
  s1_start = Var("ts1s", I)
  s1_stop = Var("ts1e", I)
  cl1 = Cloner({**{bv.uid: nb for bv, nb in zip(batch_index, s1_b)}, t_var.uid: s1_t})

  m_acc = [[Var(f"ts1ma_{i}_{j}", acc_elt) for j in range(k)] for i in range(k)]
  b_acc = [Var(f"ts1ba_{i}", acc_elt) for i in range(k)]
  m_cur = [[Var(f"ts1mc_{i}_{j}", acc_elt) for j in range(k)] for i in range(k)]
  b_cur = [Var(f"ts1bc_{i}", acc_elt) for i in range(k)]
  m_nxt = [[Var(f"ts1mn_{i}_{j}", acc_elt) for j in range(k)] for i in range(k)]
  b_nxt = [Var(f"ts1bn_{i}", acc_elt) for i in range(k)]

  s1_loop: list[Stmt] = []
  for i in range(k):
    for j in range(k):
      s1_loop.append(Assign(m_cur[i][j], cast(cl1.expr(m.mat_rows[i][j]), acc_elt)))
    s1_loop.append(Assign(b_cur[i], cast(cl1.expr(m.bias_vec[i]), acc_elt)))
  for i in range(k):
    for j in range(k):
      acc_e: Expr = zero_c
      for r in range(k):
        acc_e = _simp_add(acc_e, _simp_mul(m_cur[i][r], m_acc[r][j], acc_elt), acc_elt)
      s1_loop.append(Assign(m_nxt[i][j], acc_e))
    b_e: Expr = b_cur[i]
    for r in range(k):
      b_e = _simp_add(_simp_mul(m_cur[i][r], b_acc[r], acc_elt), b_e, acc_elt)
    s1_loop.append(Assign(b_nxt[i], b_e))
  for i in range(k):
    for j in range(k):
      s1_loop.append(Assign(m_acc[i][j], m_nxt[i][j]))
    s1_loop.append(Assign(b_acc[i], b_nxt[i]))

  s1_pos = row_major_index((*s1_b, s1_c), chunk_shape)
  s1_scope = Scope("loop")
  stage1 = IndexMap(
    shape=chunk_shape,
    index=(*s1_b, s1_c),
    body=[
      Assign(s1_start, imul(s1_c, chunk_c)),
      Assign(s1_stop, imin(iadd(s1_start, chunk_c), t_stop)),
      *(Assign(m_acc[i][j], one_c if i == j else zero_c) for i in range(k) for j in range(k)),
      *(Assign(b_acc[i], zero_c) for i in range(k)),
      ForRange(s1_t, s1_start, s1_stop, ONE, s1_loop, Scope("loop")),
      *(Store(ch_m[i][j], s1_pos, m_acc[i][j]) for i in range(k) for j in range(k)),
      *(Store(ch_b[i], s1_pos, b_acc[i]) for i in range(k)),
      ReleaseScope(s1_scope),
    ],
    scope=s1_scope,
    parallel=True,
    loc=None,
  )

  # Stage 2: Inter-chunk prefix scan over nc
  if not batch_shape:
    s2_c = Var("ts2c", I)
    s2_run = [Var(f"ts2r_{i}", acc_elt) for i in range(k)]
    s2_nxt = [Var(f"ts2n_{i}", acc_elt) for i in range(k)]
    s2_loop: list[Stmt] = []
    if ch_in:
      s2_loop.extend(Store(ch_in[i], s2_c, s2_run[i]) for i in range(k))
    for i in range(k):
      e: Expr = Load(ch_b[i], s2_c)
      for j in range(k):
        e = _simp_add(ops.prim("mul", (Load(ch_m[i][j], s2_c), s2_run[j]), acc_elt), e, acc_elt)
      s2_loop.append(Assign(s2_nxt[i], e))
    for i in range(k):
      s2_loop.append(Assign(s2_run[i], s2_nxt[i]))
    inits = m.state_vars if init_exprs is None else init_exprs
    stage2: list[Stmt] = [
      *(Assign(s2_run[i], cast(inits[i], acc_elt)) for i in range(k)),
      ForRange(s2_c, ZERO, nc, ONE, s2_loop, Scope("loop")),
      *(Assign(m.state_vars[i], cast(s2_run[i], m.state_vars[i].type)) for i in range(k)),
    ]
  else:
    s2_b = tuple(Var("ts2b", I) for _ in batch_shape)
    s2_c = Var("ts2c", I)
    s2_run = [Var(f"ts2r_{i}", acc_elt) for i in range(k)]
    s2_nxt = [Var(f"ts2n_{i}", acc_elt) for i in range(k)]
    s2_pos = row_major_index((*s2_b, s2_c), chunk_shape)
    cl2 = Cloner({bv.uid: nb for bv, nb in zip(batch_index, s2_b)})
    s2_loop = []
    if ch_in:
      s2_loop.extend(Store(ch_in[i], s2_pos, s2_run[i]) for i in range(k))
    for i in range(k):
      e = Load(ch_b[i], s2_pos)
      for j in range(k):
        e = _simp_add(ops.prim("mul", (Load(ch_m[i][j], s2_pos), s2_run[j]), acc_elt), e, acc_elt)
      s2_loop.append(Assign(s2_nxt[i], e))
    for i in range(k):
      s2_loop.append(Assign(s2_run[i], s2_nxt[i]))
    s2_inits = [
      Assign(s2_run[i], cast(cl2.expr(init_exprs[i]), acc_elt) if init_exprs is not None else zero_c) for i in range(k)
    ]
    s2_scope = Scope("loop")
    stage2 = [
      IndexMap(
        shape=batch_shape,
        index=s2_b,
        body=[*s2_inits, ForRange(s2_c, ZERO, nc, ONE, s2_loop, Scope("loop")), ReleaseScope(s2_scope)],
        scope=s2_scope,
        parallel=True,
        loc=None,
      )
    ]

  # Stage 3: Parallel block fixup (replaying original non_check_body from ch_in)
  stage3_stmts: list[Stmt] = []
  if ch_in:
    s3_b = tuple(Var("ts3b", I) for _ in batch_shape)
    s3_c = Var("ts3c", I)
    s3_t = Var("ts3t", I)
    s3_start = Var("ts3s", I)
    s3_stop = Var("ts3e", I)
    s3_st = [Var(f"ts3st_{i}", m.state_vars[i].type) for i in range(k)]
    s3_pos = row_major_index((*s3_b, s3_c), chunk_shape)
    cl3 = Cloner(
      {
        **{bv.uid: nb for bv, nb in zip(batch_index, s3_b)},
        t_var.uid: s3_t,
        **{sv.uid: stv for sv, stv in zip(m.state_vars, s3_st, strict=True)},
      }
    )
    s3_loop_body = cl3.block(m.non_check_body)
    s3_scope = Scope("loop")
    stage3_stmts.append(
      IndexMap(
        shape=chunk_shape,
        index=(*s3_b, s3_c),
        body=[
          Assign(s3_start, imul(s3_c, chunk_c)),
          Assign(s3_stop, imin(iadd(s3_start, chunk_c), t_stop)),
          *(Assign(s3_st[i], cast(Load(ch_in[i], s3_pos), m.state_vars[i].type)) for i in range(k)),
          ForRange(s3_t, s3_start, s3_stop, ONE, s3_loop_body, Scope("loop")),
          ReleaseScope(s3_scope),
        ],
        scope=s3_scope,
        parallel=True,
        loc=None,
      )
    )

  tiled_branch: list[Stmt] = [
    *hoisted_checks,
    nc_assign,
    *(Alloc(b, chunk_count, zero=False) for b in all_bufs),
    stage1,
    *stage2,
    *stage3_stmts,
    *(Release(b) for b in all_bufs),
  ]
  if not batch_shape:
    return [If(cmp("gt", t_stop, chunk_c), tiled_branch, [loop])]
  return tiled_branch


# ---------------------------------------------------------------------------
# Shared loop-carried buffer analysis helper (for SSD / Vector-Gated / Matrix-State)
# ---------------------------------------------------------------------------


def _dense_access_conditions(
  index: Expr, axes: tuple[Var, ...], strides: tuple[Expr, ...], out_conds: list[Expr]
) -> bool:
  """Prove affine dependence on ``axes``, then append origin & basis-vector stride guards."""
  ids = {axis.uid for axis in axes}

  def affine(e: Expr) -> bool:
    if not _expr_uses_uids(e, ids) or isinstance(e, Var):
      return True
    if not isinstance(e, Prim) or e.op not in ("add", "sub", "mul"):
      return False
    if e.op == "mul" and all(_expr_uses_uids(x, ids) for x in e.args):
      return False
    return all(affine(x) for x in e.args)

  if not affine(index):
    return False
  origin: dict[int, Expr] = dict.fromkeys(ids, ZERO)
  out_conds.append(cmp("eq", Cloner(origin).expr(index), ZERO))
  for axis, stride in zip(axes, strides, strict=True):
    point = Cloner({**origin, axis.uid: ONE}).expr(index)
    out_conds.append(cmp("eq", point, stride))
  return True


def _resolve_loop_inv_dim(d: Expr, outer_assigns: dict[int, Expr]) -> Expr | None:
  """Resolve loop-invariant dimension, stripping broadcast ``select(S_n == 1, k_n, S_n)``."""
  dr = _resolve_local(d, outer_assigns)
  if isinstance(dr, Prim) and dr.op == "select" and len(dr.args) == 3:
    _, t_e, f_e = dr.args
    if not _expr_uses_uids(t_e, set(outer_assigns)):
      return t_e
    if not _expr_uses_uids(f_e, set(outer_assigns)):
      return f_e
  if not _expr_uses_uids(dr, set(outer_assigns)):
    return dr
  return None


def _collect_loop_guard_conditions(
  body: list[Stmt],
  t_var: Var,
  t_dim: Expr,
  outer_vars: dict[int, Var],
  outer_assigns: dict[int, Expr],
) -> list[Expr] | None:
  """Collect scalar metadata preservation and hoisted check conditions for a buffer-state loop."""
  conditions: list[Expr] = []
  for st in body:
    if isinstance(st, Assign) and st.var.uid in outer_vars and not isinstance(st.var.type, BufType):
      conditions.append(cmp("eq", st.var, _resolve_local(st.value, outer_assigns)))
    if isinstance(st, Check):
      cond = _resolve_local(st.cond, outer_assigns)
      if _expr_uses_uids(cond, {t_var.uid}):
        if not (
          isinstance(cond, Prim)
          and cond.op == "lt"
          and cond.args[0] is t_var
          and not _expr_uses_uids(cond.args[1], {t_var.uid})
        ):
          return None
        cond = cmp("le", t_dim, cond.args[1])
      conditions.append(cond)
  return conditions


def _finalize_guard(base_guard: Expr, conditions: list[Expr], forbidden_uids: set[int]) -> Expr | None:
  guard = base_guard
  for cond in conditions:
    if _expr_uses_uids(cond, forbidden_uids) or any(isinstance(e, (Load, ir.RtCall)) for e in ir.walk_expr(cond)):
      return None
    guard = ops.land(guard, cond)
  return guard


def _find_state_buf_rebind(
  body: list[Stmt], maps: list[tuple[int, IndexMap]], outer_vars: dict[int, Var]
) -> tuple[Var, Var, Var | None, dict[int, Alloc], list[Assign]] | None:
  """Locate loop-carried ``(state_buf_var, next_buf_var, keep_var, loop_allocs, rebinds)``."""
  rebinds = [s for s in body if isinstance(s, Assign) and s.var.uid in outer_vars and isinstance(s.var.type, BufType)]
  if not rebinds:
    return None
  loop_allocs = {s.var.uid: s for s in body if isinstance(s, Alloc)}
  state_buf_var: Var | None = None
  next_buf_var: Var | None = None
  keep_var: Var | None = None
  for rb in rebinds:
    if isinstance(rb.value, Var) and rb.value.uid in loop_allocs:
      used_in_load = any(
        isinstance(x, Load) and x.buf.uid == rb.var.uid
        for _, m in maps
        for sub in ir.walk_stmts(m.body)
        for ex in ir.stmt_exprs(sub)
        for x in ir.walk_expr(ex)
      )
      if used_in_load:
        state_buf_var = rb.var
        next_buf_var = rb.value
      else:
        keep_var = rb.var
  if state_buf_var is None or next_buf_var is None:
    return None
  if any(rb.value is not next_buf_var or rb.var not in (state_buf_var, keep_var) for rb in rebinds):
    return None
  return (state_buf_var, next_buf_var, keep_var, loop_allocs, rebinds)


# ---------------------------------------------------------------------------
# Case 4: Bilinear Matrix-State Recurrence (Mamba-2 SSD / Vector-Gated GLA)
# ---------------------------------------------------------------------------


@dataclass
class _SSDMatch:
  """Parsed bilinear matrix-state recurrence (Mamba-2 SSD / vector-gated GLA) and its fast-path guard."""

  t_var: Var
  t_dim: Expr
  d_dim: Expr
  v_dim: Expr
  elt: ScalarType
  state_buf_var: Var
  a_expr: Expr  # scalar decay a(t) or vector decay a(t, d)
  is_vec_decay: bool  # True when a_expr depends on d_var (GLA / diagonal decay)
  k_expr: Expr  # element k(t, d) using (t_var, d_var)
  v_expr: Expr  # element v(t, v) using (t_var, v_var)
  q_expr: Expr  # element q(t, d) using (t_var, d_var)
  d_var: Var
  v_var: Var
  out_buf: Var
  out_row_offset: Expr  # row base offset in out_buf for step t
  guard: Expr
  keep_var: Var | None


def _match_ssd_for_range(
  loop: ForRange,
  facts: IndexFacts,
  outer_vars: dict[int, Var],
  buffers: BufferInfo,
) -> _SSDMatch | None:
  """Match Mamba-2 SSD / vector-gated GLA bilinear matrix-state recurrence::

  S = a[t] * S + k[t, :, None] * v[t, None, :]          # scalar decay
  S = a[t, :, None] * S + k[t, :, None] * v[t, None, :] # vector-gated decay
  out[t] = q[t] @ S

  Supports ``Float32``, ``Float64``, ``Float16``, and ``BFloat16`` (accumulating
  chunk states and GEMMs in ``Float32`` for 16-bit floats).
  """
  if not _is_unit_for_range(loop):
    return None
  t_var = loop.var
  t_dim = loop.stop
  body = loop.body

  maps = [(i, s) for i, s in enumerate(body) if isinstance(s, IndexMap)]
  if len(maps) < 2:
    return None

  outer_assigns = {s.var.uid: s.value for s in body if isinstance(s, Assign) and s.var.uid not in outer_vars}
  rebind_info = _find_state_buf_rebind(body, maps, outer_vars)
  if rebind_info is None:
    return None
  state_buf_var, next_buf_var, keep_var, loop_allocs, _rebinds = rebind_info

  elt = state_buf_var.type.elt
  if elt not in (Float32, Float64, Float16, BFloat16):
    return None
  if not _certify_semiring_affine("add", "mul", _acc_type(elt)):
    return None

  # Find the 2D IndexMap that writes next_buf_var
  upd_idx: int | None = None
  upd_map: IndexMap | None = None
  for idx_m, m in maps:
    if len(m.shape) == 2 and any(isinstance(st, Store) and st.buf.uid == next_buf_var.uid for st in m.body):
      upd_idx = idx_m
      upd_map = m
      break
  if upd_map is None or upd_idx is None:
    return None

  stores_u = [st for st in upd_map.body if isinstance(st, Store)]
  if len(stores_u) != 1:
    return None
  st_u = stores_u[0]
  d_var, v_var = upd_map.index
  d_dim, v_dim = upd_map.shape

  lf = facts.fork()
  for s in body[:upd_idx]:
    lf.record_stmt(s)

  # Parse st_u.value == a(t[, d]) * S[d, v] + k(t, d) * v(t, v) (unwrapping casts for fp16/bf16)
  u_locals = {**outer_assigns, **{s.var.uid: s.value for s in upd_map.body if isinstance(s, Assign)}}
  rhs_u = _strip_cast(_resolve_local(st_u.value, u_locals))
  if not (isinstance(rhs_u, Prim) and rhs_u.op == "add" and len(rhs_u.args) == 2):
    return None

  def _is_s_load(e: Expr) -> bool:
    u = _strip_cast(e)
    return isinstance(u, Load) and u.buf.uid == state_buf_var.uid

  def _parse_decay_s(e: Expr) -> tuple[Expr, bool] | None:
    e = _strip_cast(e)
    if _is_s_load(e):
      return (Const(1.0, elt), False)
    if isinstance(e, Prim) and e.op == "mul" and len(e.args) == 2:
      for dec_e, st_e in ((e.args[0], e.args[1]), (e.args[1], e.args[0])):
        if _is_s_load(st_e) and not _expr_uses_uids(dec_e, {v_var.uid}):
          is_vec = _expr_uses_uids(dec_e, {d_var.uid})
          return (_strip_cast(dec_e), is_vec)
    return None

  def _parse_outer_kv(e: Expr) -> tuple[Expr, Expr] | None:
    e = _strip_cast(e)
    if not (isinstance(e, Prim) and e.op == "mul" and len(e.args) == 2):
      return None
    x, y = _strip_cast(e.args[0]), _strip_cast(e.args[1])
    xd = _expr_uses_uids(x, {d_var.uid})
    xv = _expr_uses_uids(x, {v_var.uid})
    yd = _expr_uses_uids(y, {d_var.uid})
    yv = _expr_uses_uids(y, {v_var.uid})
    if xd and not xv and yv and not yd:
      return x, y
    if xv and not xd and yd and not yv:
      return y, x
    return None

  a_info: tuple[Expr, bool] | None = None
  kv_pair: tuple[Expr, Expr] | None = None
  da = _parse_decay_s(rhs_u.args[0])
  if da is not None:
    a_info = da
    kv_pair = _parse_outer_kv(rhs_u.args[1])
  else:
    da = _parse_decay_s(rhs_u.args[1])
    if da is not None:
      a_info = da
      kv_pair = _parse_outer_kv(rhs_u.args[0])
  if a_info is None or kv_pair is None:
    return None
  a_expr, is_vec_decay = a_info
  k_expr, v_expr = kv_pair

  # 2. Match readout: optional transpose, optional 1D q-cast map, contraction `tmp[v] = sum_d q(t, d) * S_next[d, v]`, optional copy
  trans_buf: Var | None = None
  trans_map: IndexMap | None = None
  q_cast_buf: Var | None = None
  q_cast_map: IndexMap | None = None
  q_cast_expr: Expr | None = None
  q_cast_var: Var | None = None
  read_map: IndexMap | None = None
  copy_map: IndexMap | None = None
  for idx_m, m in maps:
    if idx_m <= upd_idx:
      continue
    if len(m.shape) == 2 and trans_buf is None:
      m_stores = [st for st in m.body if isinstance(st, Store)]
      if (
        len(m_stores) == 1
        and isinstance(_strip_cast(m_stores[0].value), Load)
        and _strip_cast(m_stores[0].value).buf.uid == next_buf_var.uid  # type: ignore[union-attr]
      ):
        trans_map = m
        trans_buf = m_stores[0].buf
        continue
    if len(m.shape) == 1 and read_map is None:
      if any(isinstance(st, IndexReduce) for st in m.body):
        read_map = m
        continue
      if q_cast_buf is None:
        m_stores = [st for st in m.body if isinstance(st, Store)]
        if (
          len(m_stores) == 1
          and m_stores[0].buf.uid in loop_allocs
          and isinstance(m_stores[0].index, Var)
          and m_stores[0].index.uid == m.index[0].uid
        ):
          m_locals = {**outer_assigns, **{s.var.uid: s.value for s in m.body if isinstance(s, Assign)}}
          q_cast_map = m
          q_cast_buf = m_stores[0].buf
          q_cast_var = m.index[0]
          q_cast_expr = _strip_cast(_resolve_local(m_stores[0].value, m_locals))
          continue
    if len(m.shape) == 1 and read_map is not None and copy_map is None:
      copy_map = m
      continue
  if read_map is None:
    return None

  reds = [st for st in read_map.body if isinstance(st, IndexReduce)]
  r_stores = [st for st in read_map.body if isinstance(st, Store)]
  if len(reds) != 1 or len(r_stores) != 1:
    return None
  red = reds[0]
  if len(red.shape) != 1 or len(red.folds) != 1 or red.folds[0].op != "add":
    return None
  r_locals = {
    **outer_assigns,
    **{s.var.uid: s.value for s in read_map.body if isinstance(s, Assign)},
    **{s.var.uid: s.value for s in red.body if isinstance(s, Assign)},
  }
  rfv = _strip_cast(_resolve_local(red.folds[0].value, r_locals))
  if not (isinstance(rfv, Prim) and rfv.op == "mul" and len(rfv.args) == 2):
    return None
  s_read_uids = {next_buf_var.uid}
  if trans_buf is not None:
    s_read_uids.add(trans_buf.uid)
  rk_var = red.index[0]
  arg0_u, arg1_u = _strip_cast(rfv.args[0]), _strip_cast(rfv.args[1])
  if isinstance(arg0_u, Load) and arg0_u.buf.uid in s_read_uids:
    state_term = arg0_u
    q_raw = arg1_u
  elif isinstance(arg1_u, Load) and arg1_u.buf.uid in s_read_uids:
    state_term = arg1_u
    q_raw = arg0_u
  else:
    return None
  if (
    q_cast_buf is not None
    and q_cast_var is not None
    and q_cast_expr is not None
    and isinstance(q_raw, Load)
    and q_raw.buf.uid == q_cast_buf.uid
    and isinstance(q_raw.index, Var)
    and q_raw.index.uid == rk_var.uid
  ):
    q_raw = Cloner({q_cast_var.uid: rk_var}).expr(q_cast_expr)
  if not (_expr_uses_uids(q_raw, {rk_var.uid}) and not _expr_uses_uids(q_raw, {read_map.index[0].uid})):
    return None
  q_expr = Cloner({rk_var.uid: d_var}).expr(q_raw)

  # Find output buffer and row offset (resolving copy_map locals & casts for fp16/bf16!)
  read_out_buf = r_stores[0].buf
  c_load: Load | None = None
  if copy_map is not None:
    c_stores = [st for st in copy_map.body if isinstance(st, Store)]
    if len(c_stores) != 1:
      return None
    c_st = c_stores[0]
    c_locals = {**outer_assigns, **{s.var.uid: s.value for s in copy_map.body if isinstance(s, Assign)}}
    c_val = _strip_cast(_resolve_local(c_st.value, c_locals))
    if not (isinstance(c_val, Load) and c_val.buf.uid == read_out_buf.uid):
      return None
    c_load = c_val
    out_buf = c_st.buf
    out_idx = _resolve_local(c_st.index, c_locals)
    c_v = copy_map.index[0]
    if isinstance(out_idx, Prim) and out_idx.op == "add" and len(out_idx.args) == 2:
      if isinstance(out_idx.args[1], Var) and out_idx.args[1].uid == c_v.uid:
        out_row_offset = out_idx.args[0]
      elif isinstance(out_idx.args[0], Var) and out_idx.args[0].uid == c_v.uid:
        out_row_offset = out_idx.args[1]
      else:
        return None
    else:
      return None
  else:
    out_buf = read_out_buf
    r_v = read_map.index[0]
    out_idx = _resolve_local(r_stores[0].index, r_locals)
    if isinstance(out_idx, Prim) and out_idx.op == "add" and len(out_idx.args) == 2:
      if isinstance(out_idx.args[1], Var) and out_idx.args[1].uid == r_v.uid:
        out_row_offset = out_idx.args[0]
      elif isinstance(out_idx.args[0], Var) and out_idx.args[0].uid == r_v.uid:
        out_row_offset = out_idx.args[1]
      else:
        return None
    else:
      return None

  d_inv = _resolve_loop_inv_dim(d_dim, outer_assigns)
  v_inv = _resolve_loop_inv_dim(v_dim, outer_assigns)
  if d_inv is None or v_inv is None:
    return None

  local_uids = set(outer_assigns) | set(loop_allocs)
  for ex in (a_expr, k_expr, v_expr, q_expr, out_row_offset):
    if _expr_uses_uids(ex, local_uids):
      return None
    if not is_pure_expr(ex):
      return None
    for x in ir.walk_expr(ex):
      if isinstance(x, Load) and x.buf.uid in (out_buf.uid, state_buf_var.uid):
        return None

  recognized_maps = {m for m in (upd_map, trans_map, q_cast_map, read_map, copy_map) if m is not None}
  if {m for _, m in maps} != recognized_maps or out_buf.uid not in buffers.local_allocs:
    return None
  if any(not isinstance(s, (Assign, Alloc, Check, IndexMap, Incref, Release, ReleaseScope, ir.Comment)) for s in body):
    return None
  for m in recognized_maps:
    if m.ordered or any(
      not isinstance(st, (Assign, Store, ReleaseScope, ir.Comment)) and st is not red for st in m.body
    ):
      return None
  fold = red.folds[0]
  r_store_val = _strip_cast(_resolve_local(r_stores[0].value, r_locals))
  if (
    red.where is not None
    or red.pre
    or fold.carries
    or fold.combine
    or not isinstance(fold.init, Const)
    or fold.init.value != 0
    or any(not isinstance(st, (Assign, ReleaseScope, ir.Comment)) for st in red.body)
    or not ir.same(r_store_val, fold.result)
  ):
    return None
  for st in ir.walk_stmts(body):
    if isinstance(st, Assign) and not is_pure_expr(st.value):
      return None
    if isinstance(st, Store) and st.atomic is not None:
      return None

  conditions = _collect_loop_guard_conditions(body, t_var, t_dim, outer_vars, outer_assigns)
  if conditions is None:
    return None

  state_reads = [e for e in ir.walk_expr(rhs_u) if isinstance(e, Load) and e.buf.uid == state_buf_var.uid]
  if len(state_reads) != 1 or not _dense_access_conditions(
    state_reads[0].index, upd_map.index, (v_inv, ONE), conditions
  ):
    return None
  if not _dense_access_conditions(_resolve_local(st_u.index, u_locals), upd_map.index, (v_inv, ONE), conditions):
    return None
  rv = read_map.index[0]
  strides = (d_inv, ONE) if trans_buf is not None and state_term.buf is trans_buf else (ONE, v_inv)
  if not _dense_access_conditions(state_term.index, (rv, rk_var), strides, conditions):
    return None
  if trans_map is not None:
    tr = next(st for st in trans_map.body if isinstance(st, Store))
    tr_load = _strip_cast(tr.value)
    assert isinstance(tr_load, Load)
    if not (
      _dense_access_conditions(_resolve_local(tr.index, outer_assigns), trans_map.index, (d_inv, ONE), conditions)
      and _dense_access_conditions(
        _resolve_local(tr_load.index, outer_assigns), trans_map.index, (ONE, v_inv), conditions
      )
    ):
      return None
  if copy_map is not None:
    assert c_load is not None
    c_v = copy_map.index[0]
    if not (
      _dense_access_conditions(_resolve_local(r_stores[0].index, r_locals), (rv,), (ONE,), conditions)
      and _dense_access_conditions(_resolve_local(c_load.index, outer_assigns), (c_v,), (ONE,), conditions)
    ):
      return None
  if not _dense_access_conditions(out_row_offset, (t_var,), (v_inv,), conditions):
    return None

  dimensions = [(d_dim, d_inv), (v_dim, v_inv), (red.shape[0], d_inv), (read_map.shape[0], v_inv)]
  if copy_map is not None:
    dimensions.append((copy_map.shape[0], v_inv))
  if trans_map is not None:
    dimensions.extend(zip(trans_map.shape, (v_inv, d_inv)))
  for actual, expected in dimensions:
    conditions.append(cmp("eq", _resolve_local(actual, outer_assigns), expected))

  guard = _finalize_guard(cmp("ge", t_dim, Const(SSD_CHUNK, I)), conditions, local_uids | {t_var.uid})
  if guard is None:
    return None

  return _SSDMatch(
    t_var=t_var,
    t_dim=t_dim,
    d_dim=d_inv,
    v_dim=v_inv,
    elt=elt,
    state_buf_var=state_buf_var,
    a_expr=a_expr,
    is_vec_decay=is_vec_decay,
    k_expr=k_expr,
    v_expr=v_expr,
    q_expr=q_expr,
    d_var=d_var,
    v_var=v_var,
    out_buf=out_buf,
    out_row_offset=out_row_offset,
    guard=guard,
    keep_var=keep_var,
  )


def _batched_gemm_map(
  out_buf: Var,
  elt: ScalarType,
  nc: Expr,
  m_dim: Expr,
  n_dim: Expr,
  k_dim: Expr,
  lhs_buf: Var,
  lhs_trans: bool,
  rhs_buf: Var,
  rhs_trans: bool,
  mul_buf: Var | None = None,
  loc=None,
) -> IndexMap:
  """Emit a contiguous 3D batched GEMM ``IndexMap`` over ``(nc, M, N)`` contracted over ``K``."""
  c_v, i_v, j_v, k_v = Var("sc", I), Var("si", I), Var("sj", I), Var("sk", I)
  if not lhs_trans:
    l_idx = row_major_index((c_v, i_v, k_v), (nc, m_dim, k_dim))
  else:
    l_idx = row_major_index((c_v, k_v, i_v), (nc, k_dim, m_dim))
  if not rhs_trans:
    r_idx = row_major_index((c_v, k_v, j_v), (nc, k_dim, n_dim))
  else:
    r_idx = row_major_index((c_v, j_v, k_v), (nc, n_dim, k_dim))
  prod = Var("sp", elt)
  r_body: list[Stmt] = [Assign(prod, ops.prim("mul", (Load(lhs_buf, l_idx), Load(rhs_buf, r_idx)), elt))]
  a_v, b_v, res = Var("sa", elt), Var("sb", elt), Var("sred", elt)
  fold = Fold(
    result=res,
    value=prod,
    a=a_v,
    b=b_v,
    combine=[],
    combined=ops.prim("add", (a_v, b_v), elt),
    init=Const(0.0, elt),
    op="add",
  )
  scope = Scope("loop")
  red = IndexReduce(
    shape=(k_dim,),
    index=(k_v,),
    body=r_body,
    folds=[fold],
    scope=Scope("loop"),
    home=scope,
    parallel=False,
    loc=loc,
  )
  out_pos = row_major_index((c_v, i_v, j_v), (nc, m_dim, n_dim))
  val: Expr = res
  if mul_buf is not None:
    val = ops.prim("mul", (val, Load(mul_buf, out_pos)), elt)
  return IndexMap(
    shape=(nc, m_dim, n_dim),
    index=(c_v, i_v, j_v),
    body=[red, Store(out_buf, out_pos, val), ReleaseScope(scope)],
    scope=scope,
    parallel=True,
    loc=loc,
  )


def _rewrite_ssd_loop(loop: ForRange, m: _SSDMatch, owner: Scope) -> list[Stmt]:
  """Rewrite Mamba-2 SSD / vector-gated GLA into 4-step Chunkwise State-Space Duality.

  Accumulates chunk states, decay products, and batched GEMMs in ``Float32`` when
  ``m.elt`` is ``Float16`` or ``BFloat16``, casting back to storage precision on
  output and final state writeback.
  """
  elt = m.elt
  acc_elt = _acc_type(elt)
  out_elt = m.out_buf.type.elt
  t_dim, d_dim, v_dim = m.t_dim, m.d_dim, m.v_dim
  chunk_c = Const(SSD_CHUNK, I)
  zero_c = Const(0.0, acc_elt)
  one_c = Const(1.0, acc_elt)

  nc = Var("ssd_nc", I)
  nc_assign = Assign(nc, idiv(iadd(t_dim, Const(SSD_CHUNK - 1, I)), chunk_c))
  nc_c = imul(nc, chunk_c)
  dv_size = imul(d_dim, v_dim)

  if not m.is_vec_decay:
    # --- Scalar-decay Mamba-2 SSD (preserves exact Float32/Float64 IR, extends to Float16/BFloat16) ---
    cum_a = Var("ssd_cuma", BufType(acc_elt))  # (nc, C)
    tail_a = Var("ssd_taila", BufType(acc_elt))  # (nc, C)
    ch_dec = Var("ssd_dec", BufType(acc_elt))  # (nc,)
    l_mat = Var("ssd_L", BufType(acc_elt))  # (nc, C, C)
    q_c = Var("ssd_Qc", BufType(acc_elt))  # (nc, C, D)
    k_c = Var("ssd_Kc", BufType(acc_elt))  # (nc, C, D)
    k_tail = Var("ssd_Kt", BufType(acc_elt))  # (nc, C, D)
    v_c = Var("ssd_Vc", BufType(acc_elt))  # (nc, C, V)
    m_mat = Var("ssd_M", BufType(acc_elt))  # (nc, C, C)
    y_intra = Var("ssd_Yi", BufType(acc_elt))  # (nc, C, V)
    b_ch = Var("ssd_B", BufType(acc_elt))  # (nc, D, V)
    s_in = Var("ssd_Sin", BufType(acc_elt))  # (nc + 1, D, V)
    y_off = Var("ssd_Yo", BufType(acc_elt))  # (nc, C, V)
    all_tmps = [cum_a, tail_a, ch_dec, l_mat, q_c, k_c, k_tail, v_c, m_mat, y_intra, b_ch, s_in, y_off]
    owner.owned.extend(all_tmps)

    allocs = [
      Alloc(cum_a, nc_c, zero=False),
      Alloc(tail_a, nc_c, zero=False),
      Alloc(ch_dec, nc, zero=False),
      Alloc(l_mat, imul(nc_c, chunk_c), zero=False),
      Alloc(q_c, imul(nc_c, d_dim), zero=False),
      Alloc(k_c, imul(nc_c, d_dim), zero=False),
      Alloc(k_tail, imul(nc_c, d_dim), zero=False),
      Alloc(v_c, imul(nc_c, v_dim), zero=False),
      Alloc(m_mat, imul(nc_c, chunk_c), zero=False),
      Alloc(y_intra, imul(nc_c, v_dim), zero=False),
      Alloc(b_ch, imul(nc, dv_size), zero=False),
      Alloc(s_in, imul(iadd(nc, ONE), dv_size), zero=False),
      Alloc(y_off, imul(nc_c, v_dim), zero=False),
    ]

    # Step 0a: Parallel chunk decay tables (division-free!)
    c0, i0, j0 = Var("sd0c", I), Var("sd0i", I), Var("sd0j", I)
    p_run = Var("sd0p", acc_elt)
    t_cur = Var("sd0t", I)
    a_val = Var("sd0a", acc_elt)
    cl_a = Cloner({m.t_var.uid: t_cur})
    fwd_body: list[Stmt] = [
      Assign(t_cur, iadd(imul(c0, chunk_c), i0)),
      If(cmp("lt", t_cur, t_dim), [Assign(a_val, cast(cl_a.expr(m.a_expr), acc_elt))], [Assign(a_val, one_c)]),
      Assign(p_run, ops.prim("mul", (p_run, a_val), acc_elt)),
      Store(cum_a, row_major_index((c0, i0), (nc, chunk_c)), p_run),
    ]
    t_bwd = Var("sd0tb", I)
    a_bwd = Var("sd0ab", acc_elt)
    jb = Var("sd0jb", I)
    cl_ab = Cloner({m.t_var.uid: t_bwd})
    bwd_body: list[Stmt] = [
      Assign(jb, isub(Const(SSD_CHUNK - 1, I), i0)),
      Store(tail_a, row_major_index((c0, jb), (nc, chunk_c)), p_run),
      Assign(t_bwd, iadd(imul(c0, chunk_c), jb)),
      If(cmp("lt", t_bwd, t_dim), [Assign(a_bwd, cast(cl_ab.expr(m.a_expr), acc_elt))], [Assign(a_bwd, one_c)]),
      Assign(p_run, ops.prim("mul", (p_run, a_bwd), acc_elt)),
    ]
    t_l = Var("sd0tl", I)
    a_l = Var("sd0al", acc_elt)
    jl = Var("sd0jl", I)
    cl_al = Cloner({m.t_var.uid: t_l})
    l_inner: list[Stmt] = [
      Assign(jl, isub(i0, j0)),
      Store(l_mat, row_major_index((c0, i0, jl), (nc, chunk_c, chunk_c)), p_run),
      Assign(t_l, iadd(imul(c0, chunk_c), jl)),
      If(cmp("lt", t_l, t_dim), [Assign(a_l, cast(cl_al.expr(m.a_expr), acc_elt))], [Assign(a_l, one_c)]),
      Assign(p_run, ops.prim("mul", (p_run, a_l), acc_elt)),
    ]
    l_zero_j = Var("sd0jz", I)
    l_outer: list[Stmt] = [
      Assign(p_run, one_c),
      ForRange(j0, ZERO, iadd(i0, ONE), ONE, l_inner, Scope("loop")),
      ForRange(
        l_zero_j,
        iadd(i0, ONE),
        chunk_c,
        ONE,
        [Store(l_mat, row_major_index((c0, i0, l_zero_j), (nc, chunk_c, chunk_c)), zero_c)],
        Scope("loop"),
      ),
    ]
    s0_scope = Scope("loop")
    step0_decay = IndexMap(
      shape=(nc,),
      index=(c0,),
      body=[
        Assign(p_run, one_c),
        ForRange(i0, ZERO, chunk_c, ONE, fwd_body, Scope("loop")),
        Store(ch_dec, c0, p_run),
        Assign(p_run, one_c),
        ForRange(i0, ZERO, chunk_c, ONE, bwd_body, Scope("loop")),
        ForRange(i0, ZERO, chunk_c, ONE, l_outer, Scope("loop")),
        ReleaseScope(s0_scope),
      ],
      scope=s0_scope,
      parallel=True,
      loc=None,
    )

    # Step 0b: Pack Q_c, K_c, K_tail and V_c
    pc, pi, pd = Var("pdc", I), Var("pdi", I), Var("pdd", I)
    pt = Var("pdt", I)
    kv_tmp = Var("pkv", acc_elt)
    cl_qk = Cloner({m.t_var.uid: pt, m.d_var.uid: pd})
    pos_d = row_major_index((pc, pi, pd), (nc, chunk_c, d_dim))
    pack_qk_scope = Scope("loop")
    pack_qk = IndexMap(
      shape=(nc, chunk_c, d_dim),
      index=(pc, pi, pd),
      body=[
        Assign(pt, iadd(imul(pc, chunk_c), pi)),
        If(
          cmp("lt", pt, t_dim),
          [
            Store(q_c, pos_d, cast(cl_qk.expr(m.q_expr), acc_elt)),
            Assign(kv_tmp, cast(cl_qk.expr(m.k_expr), acc_elt)),
            Store(k_c, pos_d, kv_tmp),
            Store(
              k_tail, pos_d, ops.prim("mul", (Load(tail_a, row_major_index((pc, pi), (nc, chunk_c))), kv_tmp), acc_elt)
            ),
          ],
          [
            Store(q_c, pos_d, zero_c),
            Store(k_c, pos_d, zero_c),
            Store(k_tail, pos_d, zero_c),
          ],
        ),
        ReleaseScope(pack_qk_scope),
      ],
      scope=pack_qk_scope,
      parallel=True,
      loc=None,
    )

    vc_c, vc_i, vc_v = Var("pvc", I), Var("pvi", I), Var("pvv", I)
    vt = Var("pvt", I)
    cl_v = Cloner({m.t_var.uid: vt, m.v_var.uid: vc_v})
    pos_v = row_major_index((vc_c, vc_i, vc_v), (nc, chunk_c, v_dim))
    pack_v_scope = Scope("loop")
    pack_v = IndexMap(
      shape=(nc, chunk_c, v_dim),
      index=(vc_c, vc_i, vc_v),
      body=[
        Assign(vt, iadd(imul(vc_c, chunk_c), vc_i)),
        If(
          cmp("lt", vt, t_dim),
          [Store(v_c, pos_v, cast(cl_v.expr(m.v_expr), acc_elt))],
          [Store(v_c, pos_v, zero_c)],
        ),
        ReleaseScope(pack_v_scope),
      ],
      scope=pack_v_scope,
      parallel=True,
      loc=None,
    )

    # Step 1 & 2: Batched GEMMs
    gemm_m = _batched_gemm_map(m_mat, acc_elt, nc, chunk_c, chunk_c, d_dim, q_c, False, k_c, True, mul_buf=l_mat)
    gemm_yi = _batched_gemm_map(y_intra, acc_elt, nc, chunk_c, v_dim, chunk_c, m_mat, False, v_c, False)
    gemm_b = _batched_gemm_map(b_ch, acc_elt, nc, d_dim, v_dim, chunk_c, k_tail, True, v_c, False)

    # Step 3: Inter-chunk state recurrence
    id0, iv0 = Var("si0d", I), Var("si0v", I)
    s_init_scope = Scope("loop")
    dv_pos0 = row_major_index((id0, iv0), (d_dim, v_dim))
    init_s_in = IndexMap(
      shape=(d_dim, v_dim),
      index=(id0, iv0),
      body=[Store(s_in, dv_pos0, cast(Load(m.state_buf_var, dv_pos0), acc_elt)), ReleaseScope(s_init_scope)],
      scope=s_init_scope,
      parallel=True,
      loc=None,
    )
    sc_c, sc_d, sc_v = Var("ssc_c", I), Var("ssc_d", I), Var("ssc_v", I)
    sc_dec = Var("ssc_dec", acc_elt)
    sc_scope = Scope("loop")
    cur_off = iadd(imul(sc_c, dv_size), row_major_index((sc_d, sc_v), (d_dim, v_dim)))
    nxt_off = iadd(imul(iadd(sc_c, ONE), dv_size), row_major_index((sc_d, sc_v), (d_dim, v_dim)))
    inter_scan = ForRange(
      sc_c,
      ZERO,
      nc,
      ONE,
      [
        Assign(sc_dec, Load(ch_dec, sc_c)),
        IndexMap(
          shape=(d_dim, v_dim),
          index=(sc_d, sc_v),
          body=[
            Store(
              s_in,
              nxt_off,
              ops.prim("add", (ops.prim("mul", (sc_dec, Load(s_in, cur_off)), acc_elt), Load(b_ch, cur_off)), acc_elt),
            ),
            ReleaseScope(sc_scope),
          ],
          scope=sc_scope,
          parallel=True,
          loc=None,
        ),
      ],
      Scope("loop"),
    )

    # Step 4: Off-diagonal readout & combine
    gemm_yo = _batched_gemm_map(y_off, acc_elt, nc, chunk_c, v_dim, d_dim, q_c, False, s_in, False)
    ot, ov = Var("sot", I), Var("sov", I)
    oc_v, oi_v = Var("soc", I), Var("soi", I)
    cl_out = Cloner({m.t_var.uid: ot})
    out_pos = iadd(cl_out.expr(m.out_row_offset), ov)
    y_pos = row_major_index((oc_v, oi_v, ov), (nc, chunk_c, v_dim))
    ca_pos = row_major_index((oc_v, oi_v), (nc, chunk_c))
    comb_scope = Scope("loop")
    comb_val = ops.prim(
      "add",
      (Load(y_intra, y_pos), ops.prim("mul", (Load(cum_a, ca_pos), Load(y_off, y_pos)), acc_elt)),
      acc_elt,
    )
    combine_out = IndexMap(
      shape=(t_dim, v_dim),
      index=(ot, ov),
      body=[
        Assign(oc_v, idiv(ot, chunk_c)),
        Assign(oi_v, imod(ot, chunk_c)),
        Store(m.out_buf, out_pos, cast(comb_val, out_elt)),
        ReleaseScope(comb_scope),
      ],
      scope=comb_scope,
      parallel=True,
      loc=None,
    )
    core_steps: list[Stmt] = [
      step0_decay,
      pack_qk,
      pack_v,
      gemm_m,
      gemm_yi,
      gemm_b,
      init_s_in,
      inter_scan,
      gemm_yo,
      combine_out,
    ]
  else:
    # --- Vector-Gated Decay SSD / GLA: S = diag(a[t]) S + k[t] v[t]^T, out[t] = q[t] @ S ---
    a_c = Var("ssd_Ac", BufType(acc_elt))  # (nc, C, D)
    cum_a = Var("ssd_cuma", BufType(acc_elt))  # (nc, C, D)
    tail_a = Var("ssd_taila", BufType(acc_elt))  # (nc, C, D)
    ch_dec = Var("ssd_dec", BufType(acc_elt))  # (nc, D)
    q_c = Var("ssd_Qc", BufType(acc_elt))  # (nc, C, D)
    q_cum = Var("ssd_Qcum", BufType(acc_elt))  # (nc, C, D)
    k_c = Var("ssd_Kc", BufType(acc_elt))  # (nc, C, D)
    k_tail = Var("ssd_Kt", BufType(acc_elt))  # (nc, C, D)
    v_c = Var("ssd_Vc", BufType(acc_elt))  # (nc, C, V)
    m_mat = Var("ssd_M", BufType(acc_elt))  # (nc, C, C)
    y_intra = Var("ssd_Yi", BufType(acc_elt))  # (nc, C, V)
    b_ch = Var("ssd_B", BufType(acc_elt))  # (nc, D, V)
    s_in = Var("ssd_Sin", BufType(acc_elt))  # (nc + 1, D, V)
    y_off = Var("ssd_Yo", BufType(acc_elt))  # (nc, C, V)
    all_tmps = [a_c, cum_a, tail_a, ch_dec, q_c, q_cum, k_c, k_tail, v_c, m_mat, y_intra, b_ch, s_in, y_off]
    owner.owned.extend(all_tmps)

    nc_c_d = imul(nc_c, d_dim)
    allocs = [
      Alloc(a_c, nc_c_d, zero=False),
      Alloc(cum_a, nc_c_d, zero=False),
      Alloc(tail_a, nc_c_d, zero=False),
      Alloc(ch_dec, imul(nc, d_dim), zero=False),
      Alloc(q_c, nc_c_d, zero=False),
      Alloc(q_cum, nc_c_d, zero=False),
      Alloc(k_c, nc_c_d, zero=False),
      Alloc(k_tail, nc_c_d, zero=False),
      Alloc(v_c, imul(nc_c, v_dim), zero=False),
      Alloc(m_mat, imul(nc_c, chunk_c), zero=False),
      Alloc(y_intra, imul(nc_c, v_dim), zero=False),
      Alloc(b_ch, imul(nc, dv_size), zero=False),
      Alloc(s_in, imul(iadd(nc, ONE), dv_size), zero=False),
      Alloc(y_off, imul(nc_c, v_dim), zero=False),
    ]

    # Step 0a: Parallel per-(c, d) cumulative decay tables (division-free!)
    c0, d0, i0 = Var("sd0c", I), Var("sd0d", I), Var("sd0i", I)
    p_run = Var("sd0p", acc_elt)
    t_cur = Var("sd0t", I)
    a_val = Var("sd0a", acc_elt)
    cl_a = Cloner({m.t_var.uid: t_cur, m.d_var.uid: d0})
    fwd_pos = row_major_index((c0, i0, d0), (nc, chunk_c, d_dim))
    fwd_body = [
      Assign(t_cur, iadd(imul(c0, chunk_c), i0)),
      If(cmp("lt", t_cur, t_dim), [Assign(a_val, cast(cl_a.expr(m.a_expr), acc_elt))], [Assign(a_val, one_c)]),
      Store(a_c, fwd_pos, a_val),
      Assign(p_run, ops.prim("mul", (p_run, a_val), acc_elt)),
      Store(cum_a, fwd_pos, p_run),
    ]
    jb = Var("sd0jb", I)
    bwd_pos = row_major_index((c0, jb, d0), (nc, chunk_c, d_dim))
    bwd_body = [
      Assign(jb, isub(Const(SSD_CHUNK - 1, I), i0)),
      Store(tail_a, bwd_pos, p_run),
      Assign(p_run, ops.prim("mul", (p_run, Load(a_c, bwd_pos)), acc_elt)),
    ]
    s0_scope = Scope("loop")
    step0_decay = IndexMap(
      shape=(nc, d_dim),
      index=(c0, d0),
      body=[
        Assign(p_run, one_c),
        ForRange(i0, ZERO, chunk_c, ONE, fwd_body, Scope("loop")),
        Store(ch_dec, row_major_index((c0, d0), (nc, d_dim)), p_run),
        Assign(p_run, one_c),
        ForRange(i0, ZERO, chunk_c, ONE, bwd_body, Scope("loop")),
        ReleaseScope(s0_scope),
      ],
      scope=s0_scope,
      parallel=True,
      loc=None,
    )

    # Step 0b: Pack Q_c, Q_cum = Q_c * cum_a, K_c, K_tail = K_c * tail_a, and V_c
    pc, pi, pd = Var("pdc", I), Var("pdi", I), Var("pdd", I)
    pt = Var("pdt", I)
    qv_tmp, kv_tmp = Var("pqv", acc_elt), Var("pkv", acc_elt)
    cl_qk = Cloner({m.t_var.uid: pt, m.d_var.uid: pd})
    pos_d = row_major_index((pc, pi, pd), (nc, chunk_c, d_dim))
    pack_qk_scope = Scope("loop")
    pack_qk = IndexMap(
      shape=(nc, chunk_c, d_dim),
      index=(pc, pi, pd),
      body=[
        Assign(pt, iadd(imul(pc, chunk_c), pi)),
        If(
          cmp("lt", pt, t_dim),
          [
            Assign(qv_tmp, cast(cl_qk.expr(m.q_expr), acc_elt)),
            Store(q_c, pos_d, qv_tmp),
            Store(q_cum, pos_d, ops.prim("mul", (qv_tmp, Load(cum_a, pos_d)), acc_elt)),
            Assign(kv_tmp, cast(cl_qk.expr(m.k_expr), acc_elt)),
            Store(k_c, pos_d, kv_tmp),
            Store(k_tail, pos_d, ops.prim("mul", (Load(tail_a, pos_d), kv_tmp), acc_elt)),
          ],
          [
            Store(q_c, pos_d, zero_c),
            Store(q_cum, pos_d, zero_c),
            Store(k_c, pos_d, zero_c),
            Store(k_tail, pos_d, zero_c),
          ],
        ),
        ReleaseScope(pack_qk_scope),
      ],
      scope=pack_qk_scope,
      parallel=True,
      loc=None,
    )

    vc_c, vc_i, vc_v = Var("pvc", I), Var("pvi", I), Var("pvv", I)
    vt = Var("pvt", I)
    cl_v = Cloner({m.t_var.uid: vt, m.v_var.uid: vc_v})
    pos_v = row_major_index((vc_c, vc_i, vc_v), (nc, chunk_c, v_dim))
    pack_v_scope = Scope("loop")
    pack_v = IndexMap(
      shape=(nc, chunk_c, v_dim),
      index=(vc_c, vc_i, vc_v),
      body=[
        Assign(vt, iadd(imul(vc_c, chunk_c), vc_i)),
        If(
          cmp("lt", vt, t_dim),
          [Store(v_c, pos_v, cast(cl_v.expr(m.v_expr), acc_elt))],
          [Store(v_c, pos_v, zero_c)],
        ),
        ReleaseScope(pack_v_scope),
      ],
      scope=pack_v_scope,
      parallel=True,
      loc=None,
    )

    # Step 1a: Build division-free intra-chunk gated attention matrix M[c, i, j]
    #          M[c, i, j] = sum_d Q_c[c, i, d] * (prod_{s=j+1..i} a_c[c, s, d]) * K_c[c, j, d]
    mc, mi = Var("smc", I), Var("smi", I)
    mj_z, md_v, mstep, mj_v = Var("smjz", I), Var("smd", I), Var("smst", I), Var("smj", I)
    mq_val, mp_run = Var("smq", acc_elt), Var("smp", acc_elt)
    m_pos_z = row_major_index((mc, mi, mj_z), (nc, chunk_c, chunk_c))
    m_pos_j = row_major_index((mc, mi, mj_v), (nc, chunk_c, chunk_c))
    qk_pos_i = row_major_index((mc, mi, md_v), (nc, chunk_c, d_dim))
    qk_pos_j = row_major_index((mc, mj_v, md_v), (nc, chunk_c, d_dim))
    m_inner_j = [
      Assign(mj_v, isub(mi, mstep)),
      Store(
        m_mat,
        m_pos_j,
        ops.prim(
          "add",
          (
            Load(m_mat, m_pos_j),
            ops.prim("mul", (ops.prim("mul", (mq_val, mp_run), acc_elt), Load(k_c, qk_pos_j)), acc_elt),
          ),
          acc_elt,
        ),
      ),
      Assign(mp_run, ops.prim("mul", (mp_run, Load(a_c, qk_pos_j)), acc_elt)),
    ]
    m_outer_d = [
      Assign(mq_val, Load(q_c, qk_pos_i)),
      Assign(mp_run, one_c),
      ForRange(mstep, ZERO, iadd(mi, ONE), ONE, m_inner_j, Scope("loop")),
    ]
    m_scope = Scope("loop")
    build_m = IndexMap(
      shape=(nc, chunk_c),
      index=(mc, mi),
      body=[
        ForRange(mj_z, ZERO, chunk_c, ONE, [Store(m_mat, m_pos_z, zero_c)], Scope("loop")),
        ForRange(md_v, ZERO, d_dim, ONE, m_outer_d, Scope("loop")),
        ReleaseScope(m_scope),
      ],
      scope=m_scope,
      parallel=True,
      loc=None,
    )

    # Step 1b & 2: Batched GEMMs
    gemm_yi = _batched_gemm_map(y_intra, acc_elt, nc, chunk_c, v_dim, chunk_c, m_mat, False, v_c, False)
    gemm_b = _batched_gemm_map(b_ch, acc_elt, nc, d_dim, v_dim, chunk_c, k_tail, True, v_c, False)

    # Step 3: Inter-chunk state recurrence S_in[c+1, d, v] = ch_dec[c, d] * S_in[c, d, v] + B_chunk[c, d, v]
    id0, iv0 = Var("si0d", I), Var("si0v", I)
    s_init_scope = Scope("loop")
    dv_pos0 = row_major_index((id0, iv0), (d_dim, v_dim))
    init_s_in = IndexMap(
      shape=(d_dim, v_dim),
      index=(id0, iv0),
      body=[Store(s_in, dv_pos0, cast(Load(m.state_buf_var, dv_pos0), acc_elt)), ReleaseScope(s_init_scope)],
      scope=s_init_scope,
      parallel=True,
      loc=None,
    )
    sc_c, sc_d, sc_v = Var("ssc_c", I), Var("ssc_d", I), Var("ssc_v", I)
    sc_scope = Scope("loop")
    cur_off = iadd(imul(sc_c, dv_size), row_major_index((sc_d, sc_v), (d_dim, v_dim)))
    nxt_off = iadd(imul(iadd(sc_c, ONE), dv_size), row_major_index((sc_d, sc_v), (d_dim, v_dim)))
    dec_pos = row_major_index((sc_c, sc_d), (nc, d_dim))
    inter_scan = ForRange(
      sc_c,
      ZERO,
      nc,
      ONE,
      [
        IndexMap(
          shape=(d_dim, v_dim),
          index=(sc_d, sc_v),
          body=[
            Store(
              s_in,
              nxt_off,
              ops.prim(
                "add",
                (ops.prim("mul", (Load(ch_dec, dec_pos), Load(s_in, cur_off)), acc_elt), Load(b_ch, cur_off)),
                acc_elt,
              ),
            ),
            ReleaseScope(sc_scope),
          ],
          scope=sc_scope,
          parallel=True,
          loc=None,
        )
      ],
      Scope("loop"),
    )

    # Step 4: Off-diagonal readout Y_off = Q_cum @ S_in, combine out[t, v] = Y_intra + Y_off
    gemm_yo = _batched_gemm_map(y_off, acc_elt, nc, chunk_c, v_dim, d_dim, q_cum, False, s_in, False)
    ot, ov = Var("sot", I), Var("sov", I)
    oc_v, oi_v = Var("soc", I), Var("soi", I)
    cl_out = Cloner({m.t_var.uid: ot})
    out_pos = iadd(cl_out.expr(m.out_row_offset), ov)
    y_pos = row_major_index((oc_v, oi_v, ov), (nc, chunk_c, v_dim))
    comb_scope = Scope("loop")
    combine_out = IndexMap(
      shape=(t_dim, v_dim),
      index=(ot, ov),
      body=[
        Assign(oc_v, idiv(ot, chunk_c)),
        Assign(oi_v, imod(ot, chunk_c)),
        Store(m.out_buf, out_pos, cast(ops.prim("add", (Load(y_intra, y_pos), Load(y_off, y_pos)), acc_elt), out_elt)),
        ReleaseScope(comb_scope),
      ],
      scope=comb_scope,
      parallel=True,
      loc=None,
    )
    core_steps = [
      step0_decay,
      pack_qk,
      pack_v,
      build_m,
      gemm_yi,
      gemm_b,
      init_s_in,
      inter_scan,
      gemm_yo,
      combine_out,
    ]

  # Copy final state S_in[nc] into fresh state buffer (cast back to storage precision elt!)
  s_fin_buf = Var("ssd_Sfin", BufType(elt))
  owner.owned.append(s_fin_buf)
  fd, fv = Var("sfd", I), Var("sfv", I)
  s_fin_scope = Scope("loop")
  fin_src = iadd(imul(nc, dv_size), row_major_index((fd, fv), (d_dim, v_dim)))
  fin_dst = row_major_index((fd, fv), (d_dim, v_dim))
  copy_final_s: list[Stmt] = [
    Alloc(s_fin_buf, dv_size, zero=False),
    IndexMap(
      shape=(d_dim, v_dim),
      index=(fd, fv),
      body=[Store(s_fin_buf, fin_dst, cast(Load(s_in, fin_src), elt)), ReleaseScope(s_fin_scope)],
      scope=s_fin_scope,
      parallel=True,
      loc=None,
    ),
  ]
  if m.keep_var is not None:
    copy_final_s.extend(
      [Assign(m.state_buf_var, s_fin_buf), Incref(s_fin_buf), Release(m.keep_var), Assign(m.keep_var, s_fin_buf)]
    )
  elif any(v.uid == m.state_buf_var.uid for v in owner.owned):
    copy_final_s.extend(
      [Release(m.state_buf_var), Assign(m.state_buf_var, s_fin_buf), Assign(s_fin_buf, ir.Null(s_fin_buf.type))]
    )
  else:
    copy_final_s.append(Assign(m.state_buf_var, s_fin_buf))

  releases = [Release(b) for b in all_tmps]
  ssd_branch: list[Stmt] = [
    nc_assign,
    *allocs,
    *core_steps,
    *copy_final_s,
    *releases,
  ]
  return [If(m.guard, ssd_branch, [loop])]


# ---------------------------------------------------------------------------
# Case 5: Vector-Gated / Elementwise-Gated Linear & Semiring Recurrences (GLA / Diagonal SSM)
# ---------------------------------------------------------------------------


@dataclass
class _VectorGatedMatch:
  """Parsed elementwise vector/tensor recurrence ``s = f(s, t, d)`` with optional trajectory store."""

  t_var: Var
  t_dim: Expr
  d_vars: tuple[Var, ...]
  d_dims: tuple[Expr, ...]
  elt: ScalarType
  state_buf_var: Var
  kind: str  # "semiring_affine" | "assoc"
  add_op: str | None
  mul_op: str | None
  a_expr: Expr | None
  b_expr: Expr | None  # also x_expr for kind == "assoc"
  comb_block: list[Stmt]
  l_var: Var | None
  r_var: Var | None
  comb_out: Expr | None
  out_buf: Var | None
  out_row_offset: Expr | None  # base offset for step t (out_pos = out_row_offset + flat(d))
  out_exclusive: bool
  guard: Expr
  keep_var: Var | None


def _match_vector_gated_for_range(
  loop: ForRange,
  facts: IndexFacts,
  outer_vars: dict[int, Var],
  buffers: BufferInfo,
) -> _VectorGatedMatch | None:
  """Match elementwise vector-gated linear/semiring/associative recurrence::

  for t in range(T):
      s = a[t] * s + b[t]   # or max(a[t] + s, b[t]), or s + b[t], etc.
      out[t] = s            # optional
  """
  if not _is_unit_for_range(loop):
    return None
  t_var = loop.var
  t_dim = loop.stop
  body = loop.body

  maps = [(i, s) for i, s in enumerate(body) if isinstance(s, IndexMap)]
  if not maps or len(maps) > 2:
    return None
  if any(
    isinstance(s, (Assign, Alloc, Check, IndexMap, Incref, Release, ReleaseScope, ir.Comment)) is False for s in body
  ):
    return None

  outer_assigns = {s.var.uid: s.value for s in body if isinstance(s, Assign) and s.var.uid not in outer_vars}
  rebind_info = _find_state_buf_rebind(body, maps, outer_vars)
  if rebind_info is None:
    return None
  state_buf_var, next_buf_var, keep_var, loop_allocs, _rebinds = rebind_info
  elt = state_buf_var.type.elt
  if not isinstance(elt, ScalarType):
    return None

  # Locate upd_map (writes next_buf_var, no IndexReduce inside)
  upd_map: IndexMap | None = None
  copy_map: IndexMap | None = None
  for _, m in maps:
    if m.ordered or any(not isinstance(st, (Assign, Store, ReleaseScope, ir.Comment)) for st in m.body):
      return None
    if any(isinstance(st, Store) and st.buf.uid == next_buf_var.uid for st in m.body):
      upd_map = m
    else:
      copy_map = m
  if upd_map is None or not upd_map.shape:
    return None

  d_vars = upd_map.index
  d_dims_raw = upd_map.shape
  d_dims_list: list[Expr] = []
  for dd in d_dims_raw:
    inv = _resolve_loop_inv_dim(dd, outer_assigns)
    if inv is None:
      return None
    d_dims_list.append(inv)
  d_dims = tuple(d_dims_list)

  u_stores = [st for st in upd_map.body if isinstance(st, Store)]
  next_stores = [st for st in u_stores if st.buf.uid == next_buf_var.uid]
  other_stores = [st for st in u_stores if st.buf.uid != next_buf_var.uid]
  if len(next_stores) != 1 or len(other_stores) > 1 or (other_stores and copy_map is not None):
    return None
  st_u = next_stores[0]
  if st_u.atomic is not None:
    return None

  u_locals = {**outer_assigns, **{s.var.uid: s.value for s in upd_map.body if isinstance(s, Assign)}}
  rhs_raw = _resolve_local(st_u.value, u_locals)
  rhs_u = _strip_cast(rhs_raw)
  state_loads = [e for e in ir.walk_expr(rhs_u) if isinstance(e, Load) and e.buf.uid == state_buf_var.uid]
  if not state_loads:
    return None
  # All loads of state_buf_var must read the exact same index
  s_idx0 = state_loads[0].index
  if any(not ir.same(sl.index, s_idx0) for sl in state_loads[1:]):
    return None

  # Substitute the state Load with a placeholder scalar Var and run our algebraic analyzers!
  s_placeholder = Var("vg_s", elt)
  rhs_sub = _replace_subexpr(rhs_u, _expr_key(state_loads[0]), s_placeholder)
  rhs_sub = _replace_subexpr(rhs_sub, _expr_key(Cast(state_loads[0], rhs_sub.type)), cast(s_placeholder, rhs_sub.type))
  if any(isinstance(e, Load) and e.buf.uid == state_buf_var.uid for e in ir.walk_expr(rhs_sub)):
    return None

  kind: str
  add_op: str | None = None
  mul_op: str | None = None
  a_expr: Expr | None = None
  b_expr: Expr | None = None
  comb_block: list[Stmt] = []
  l_var: Var | None = None
  r_var: Var | None = None
  comb_out: Expr | None = None

  # Try associative monoid first, then semiring affine
  assoc = _extract_assoc_combiner(rhs_sub, s_placeholder, [])
  if assoc is not None:
    x_e, cb, lv, rv, co, _ = assoc
    kind = "assoc"
    b_expr = x_e
    comb_block = cb
    l_var, r_var, comb_out = lv, rv, co
  else:
    semi = _extract_semiring_affine(rhs_sub, s_placeholder.uid, elt)
    if semi is None:
      return None
    kind = "semiring_affine"
    add_op, mul_op, a_expr, b_expr = semi

  # Match optional trajectory output store (either fused into upd_map or in copy_map)
  out_buf: Var | None = None
  out_row_offset: Expr | None = None
  out_exclusive = False
  conditions = _collect_loop_guard_conditions(body, t_var, t_dim, outer_vars, outer_assigns)
  if conditions is None:
    return None

  # Expected row-major strides for d_dims
  rm_strides: list[Expr] = [ONE] * len(d_dims)
  for idx_r in range(len(d_dims) - 2, -1, -1):
    rm_strides[idx_r] = imul(rm_strides[idx_r + 1], d_dims[idx_r + 1])
  rm_strides_t = tuple(rm_strides)
  total_d = iprod(d_dims)

  if other_stores:
    ost = other_stores[0]
    if ost.atomic is not None or ost.buf.uid not in buffers.local_allocs:
      return None
    out_buf = ost.buf
    ov_res = _strip_cast(_resolve_local(ost.value, u_locals))
    if ir.same(ov_res, rhs_u):
      out_exclusive = False
    elif ir.same(ov_res, state_loads[0]):
      out_exclusive = True
    else:
      return None
    out_idx = _resolve_local(ost.index, u_locals)
    zero_d: dict[int, Expr] = {dv.uid: ZERO for dv in d_vars}
    out_row_offset = Cloner(zero_d).expr(out_idx)
    if not _dense_access_conditions(out_idx, (t_var, *d_vars), (total_d, *rm_strides_t), conditions):
      return None
  elif copy_map is not None:
    if len(copy_map.shape) != len(d_dims):
      return None
    c_stores = [st for st in copy_map.body if isinstance(st, Store)]
    if len(c_stores) != 1 or c_stores[0].atomic is not None:
      return None
    c_st = c_stores[0]
    if c_st.buf.uid not in buffers.local_allocs:
      return None
    c_locals = {**outer_assigns, **{s.var.uid: s.value for s in copy_map.body if isinstance(s, Assign)}}
    c_val = _strip_cast(_resolve_local(c_st.value, c_locals))
    if not isinstance(c_val, Load) or c_val.buf.uid not in (next_buf_var.uid, state_buf_var.uid):
      return None
    out_buf = c_st.buf
    out_exclusive = c_val.buf.uid == state_buf_var.uid
    if not _dense_access_conditions(_resolve_local(c_val.index, c_locals), copy_map.index, rm_strides_t, conditions):
      return None
    out_idx = _resolve_local(c_st.index, c_locals)
    zero_c: dict[int, Expr] = {cv.uid: ZERO for cv in copy_map.index}
    out_row_offset = Cloner(zero_c).expr(out_idx)
    if not _dense_access_conditions(out_idx, (t_var, *copy_map.index), (total_d, *rm_strides_t), conditions):
      return None
    for actual, expected in zip(copy_map.shape, d_dims, strict=True):
      conditions.append(cmp("eq", _resolve_local(actual, outer_assigns), expected))

  # Verify dense state access
  if not _dense_access_conditions(s_idx0, d_vars, rm_strides_t, conditions):
    return None
  if not _dense_access_conditions(_resolve_local(st_u.index, u_locals), d_vars, rm_strides_t, conditions):
    return None
  for actual, expected in zip(d_dims_raw, d_dims, strict=True):
    conditions.append(cmp("eq", _resolve_local(actual, outer_assigns), expected))

  # Purity & independence checks
  local_uids = set(outer_assigns) | set(loop_allocs)
  check_exprs = [e for e in (a_expr, b_expr, out_row_offset) if e is not None]
  for ex in check_exprs:
    if _expr_uses_uids(ex, local_uids) or not is_pure_expr(ex):
      return None
    for x in ir.walk_expr(ex):
      if isinstance(x, Load) and x.buf.uid in ({state_buf_var.uid} | ({out_buf.uid} if out_buf is not None else set())):
        return None
  for st in ir.walk_stmts(body):
    if isinstance(st, Assign) and not is_pure_expr(st.value):
      return None
    if isinstance(st, Store) and st.atomic is not None:
      return None

  guard = _finalize_guard(cmp("gt", t_dim, Const(AFFINE_CHUNK, I)), conditions, local_uids | {t_var.uid})
  if guard is None:
    return None

  return _VectorGatedMatch(
    t_var=t_var,
    t_dim=t_dim,
    d_vars=d_vars,
    d_dims=d_dims,
    elt=elt,
    state_buf_var=state_buf_var,
    kind=kind,
    add_op=add_op,
    mul_op=mul_op,
    a_expr=a_expr,
    b_expr=b_expr,
    comb_block=comb_block,
    l_var=l_var,
    r_var=r_var,
    comb_out=comb_out,
    out_buf=out_buf,
    out_row_offset=out_row_offset,
    out_exclusive=out_exclusive,
    guard=guard,
    keep_var=keep_var,
  )


def _rewrite_vector_gated_loop(loop: ForRange, m: _VectorGatedMatch, owner: Scope) -> list[Stmt]:
  """Rewrite a vector-gated linear/semiring/associative recurrence into a 3-stage parallel scan."""
  elt = m.elt
  acc_elt = _acc_type(elt) if m.kind == "semiring_affine" else elt.strong
  t_dim = m.t_dim
  d_dims = m.d_dims
  chunk_c = Const(AFFINE_CHUNK, I)

  nc = Var("ts_nc", I)
  nc_assign = Assign(nc, idiv(iadd(t_dim, Const(AFFINE_CHUNK - 1, I)), chunk_c))
  chunk_shape = (nc, *d_dims)
  chunk_count = iprod(chunk_shape)
  d_count = iprod(d_dims)

  is_affine = m.kind == "semiring_affine"
  ch_a = Var("ts_vchA", BufType(acc_elt)) if is_affine else None
  ch_b = Var("ts_vchB" if is_affine else "ts_vchS", BufType(acc_elt))
  ch_in = Var("ts_vin", BufType(acc_elt)) if m.out_buf is not None else None
  s_fin_buf = Var("ts_vSfin", BufType(elt))
  tmps = [b for b in (ch_a, ch_b, ch_in) if b is not None]
  owner.owned.extend([*tmps, s_fin_buf])

  # Stage 1: Parallel IndexMap over (nc, *d_dims)
  s1_c = Var("vg1c", I)
  s1_d = tuple(Var(f"vg1d{i}", I) for i in range(len(d_dims)))
  s1_t = Var("vg1t", I)
  s1_start, s1_stop = Var("vg1s", I), Var("vg1e", I)
  d_subst1 = {dv.uid: nd for dv, nd in zip(m.d_vars, s1_d, strict=True)}
  cl1_0 = Cloner({**d_subst1, m.t_var.uid: s1_start})
  cl1_t = Cloner({**d_subst1, m.t_var.uid: s1_t})
  s1_pos = row_major_index((s1_c, *s1_d), chunk_shape)
  s1_scope = Scope("loop")

  if is_affine:
    assert ch_a is not None and m.a_expr is not None and m.b_expr is not None
    assert m.add_op is not None and m.mul_op is not None
    s1_aa, s1_bb = Var("vg1aa", acc_elt), Var("vg1bb", acc_elt)
    av1, bv1 = Var("vg1av", acc_elt), Var("vg1bv", acc_elt)
    s1_loop = [
      Assign(av1, cast(cl1_t.expr(m.a_expr), acc_elt)),
      Assign(bv1, cast(cl1_t.expr(m.b_expr), acc_elt)),
      Assign(s1_aa, ops.prim(m.mul_op, (av1, s1_aa), acc_elt)),
      Assign(s1_bb, ops.prim(m.add_op, (ops.prim(m.mul_op, (av1, s1_bb), acc_elt), bv1), acc_elt)),
    ]
    s1_body: list[Stmt] = [
      Assign(s1_start, imul(s1_c, chunk_c)),
      Assign(s1_stop, imin(iadd(s1_start, chunk_c), t_dim)),
      Assign(s1_aa, cast(cl1_0.expr(m.a_expr), acc_elt)),
      Assign(s1_bb, cast(cl1_0.expr(m.b_expr), acc_elt)),
      ForRange(s1_t, iadd(s1_start, ONE), s1_stop, ONE, s1_loop, Scope("loop")),
      Store(ch_a, s1_pos, s1_aa),
      Store(ch_b, s1_pos, s1_bb),
      ReleaseScope(s1_scope),
    ]
  else:
    assert m.b_expr is not None and m.l_var is not None and m.r_var is not None and m.comb_out is not None
    s1_acc = Var("vg1acc", acc_elt)
    s1_loop = _inline_combiner_step([s1_acc], [cl1_t.expr(m.b_expr)], [m.l_var], [m.r_var], m.comb_block, [m.comb_out])
    s1_body = [
      Assign(s1_start, imul(s1_c, chunk_c)),
      Assign(s1_stop, imin(iadd(s1_start, chunk_c), t_dim)),
      Assign(s1_acc, cast(cl1_0.expr(m.b_expr), acc_elt)),
      ForRange(s1_t, iadd(s1_start, ONE), s1_stop, ONE, s1_loop, Scope("loop")),
      Store(ch_b, s1_pos, s1_acc),
      ReleaseScope(s1_scope),
    ]
  stage1 = IndexMap(shape=chunk_shape, index=(s1_c, *s1_d), body=s1_body, scope=s1_scope, parallel=True, loc=None)

  # Stage 2: Parallel IndexMap over (*d_dims) scanning across nc chunks & writing final state
  s2_d = tuple(Var(f"vg2d{i}", I) for i in range(len(d_dims)))
  s2_c = Var("vg2c", I)
  s2_run = Var("vg2run", acc_elt)
  s2_dpos = row_major_index(s2_d, d_dims)
  s2_pos = row_major_index((s2_c, *s2_d), chunk_shape)
  s2_loop: list[Stmt] = []
  if ch_in is not None:
    s2_loop.append(Store(ch_in, s2_pos, s2_run))
  if is_affine:
    assert ch_a is not None and m.add_op is not None and m.mul_op is not None
    s2_loop.append(
      Assign(
        s2_run,
        ops.prim(m.add_op, (ops.prim(m.mul_op, (Load(ch_a, s2_pos), s2_run), acc_elt), Load(ch_b, s2_pos)), acc_elt),
      )
    )
  else:
    assert m.l_var is not None and m.r_var is not None and m.comb_out is not None
    s2_loop.extend(
      _inline_combiner_step([s2_run], [Load(ch_b, s2_pos)], [m.l_var], [m.r_var], m.comb_block, [m.comb_out])
    )
  s2_scope = Scope("loop")
  stage2 = IndexMap(
    shape=d_dims,
    index=s2_d,
    body=[
      Assign(s2_run, cast(Load(m.state_buf_var, s2_dpos), acc_elt)),
      ForRange(s2_c, ZERO, nc, ONE, s2_loop, Scope("loop")),
      Store(s_fin_buf, s2_dpos, cast(s2_run, elt)),
      ReleaseScope(s2_scope),
    ],
    scope=s2_scope,
    parallel=True,
    loc=None,
  )

  # Stage 3: Parallel IndexMap over (nc, *d_dims) writing out_buf (if present)
  stage3_stmts: list[Stmt] = []
  if m.out_buf is not None and ch_in is not None and m.out_row_offset is not None:
    out_elt = m.out_buf.type.elt
    s3_c = Var("vg3c", I)
    s3_d = tuple(Var(f"vg3d{i}", I) for i in range(len(d_dims)))
    s3_t = Var("vg3t", I)
    s3_start, s3_stop = Var("vg3s", I), Var("vg3e", I)
    s3_st = Var("vg3st", acc_elt)
    s3_pos = row_major_index((s3_c, *s3_d), chunk_shape)
    s3_dpos = row_major_index(s3_d, d_dims)
    cl3 = Cloner({**{dv.uid: nd for dv, nd in zip(m.d_vars, s3_d, strict=True)}, m.t_var.uid: s3_t})
    out_pos = iadd(cl3.expr(m.out_row_offset), s3_dpos)
    s3_loop: list[Stmt] = []
    if m.out_exclusive:
      s3_loop.append(Store(m.out_buf, out_pos, cast(s3_st, out_elt)))
    if is_affine:
      assert m.a_expr is not None and m.b_expr is not None and m.add_op is not None and m.mul_op is not None
      a3 = cast(cl3.expr(m.a_expr), acc_elt)
      b3 = cast(cl3.expr(m.b_expr), acc_elt)
      s3_loop.append(Assign(s3_st, ops.prim(m.add_op, (ops.prim(m.mul_op, (a3, s3_st), acc_elt), b3), acc_elt)))
    else:
      assert m.b_expr is not None and m.l_var is not None and m.r_var is not None and m.comb_out is not None
      s3_loop.extend(
        _inline_combiner_step([s3_st], [cl3.expr(m.b_expr)], [m.l_var], [m.r_var], m.comb_block, [m.comb_out])
      )
    if not m.out_exclusive:
      s3_loop.append(Store(m.out_buf, out_pos, cast(s3_st, out_elt)))
    s3_scope = Scope("loop")
    stage3_stmts.append(
      IndexMap(
        shape=chunk_shape,
        index=(s3_c, *s3_d),
        body=[
          Assign(s3_start, imul(s3_c, chunk_c)),
          Assign(s3_stop, imin(iadd(s3_start, chunk_c), t_dim)),
          Assign(s3_st, Load(ch_in, s3_pos)),
          ForRange(s3_t, s3_start, s3_stop, ONE, s3_loop, Scope("loop")),
          ReleaseScope(s3_scope),
        ],
        scope=s3_scope,
        parallel=True,
        loc=None,
      )
    )

  if m.keep_var is not None:
    rebind_fin: list[Stmt] = [
      Assign(m.state_buf_var, s_fin_buf),
      Incref(s_fin_buf),
      Release(m.keep_var),
      Assign(m.keep_var, s_fin_buf),
    ]
  elif any(v.uid == m.state_buf_var.uid for v in owner.owned):
    rebind_fin = [
      Release(m.state_buf_var),
      Assign(m.state_buf_var, s_fin_buf),
      Assign(s_fin_buf, ir.Null(s_fin_buf.type)),
    ]
  else:
    rebind_fin = [Assign(m.state_buf_var, s_fin_buf)]

  tiled_branch: list[Stmt] = [
    nc_assign,
    Alloc(s_fin_buf, d_count, zero=False),
    *(Alloc(b, chunk_count, zero=False) for b in tmps),
    stage1,
    stage2,
    *stage3_stmts,
    *rebind_fin,
    *(Release(b) for b in tmps),
  ]
  return [If(m.guard, tiled_branch, [loop])]


# ---------------------------------------------------------------------------
# Case 6: General Matrix-State Linear Recurrence (S_t = A_t @ S_{t-1} + B_t)
# ---------------------------------------------------------------------------


@dataclass
class _MatrixLinearMatch:
  """Parsed small/tiled matrix-state linear recurrence ``S_t = A_t @ S_{t-1} + B_t``."""

  t_var: Var
  t_dim: Expr
  m_dim: Expr
  n_dim: Expr  # ONE for 1D vector state s_t = A_t @ s_{t-1} + b_t
  is_1d_state: bool
  elt: ScalarType
  state_buf_var: Var
  a_expr: Expr  # A(t, i, k) using (t_var, i_var, k_var)
  b_expr: Expr | None  # B(t, i, j) using (t_var, i_var, j_var) or None
  i_var: Var
  j_var: Var
  k_var: Var
  out_buf: Var | None
  out_row_offset: Expr | None
  guard: Expr
  keep_var: Var | None


def _match_matrix_linear_for_range(
  loop: ForRange,
  facts: IndexFacts,
  outer_vars: dict[int, Var],
  buffers: BufferInfo,
) -> _MatrixLinearMatch | None:
  """Match ``S_t = A[t] @ S_{t-1} + B[t]`` (2D ``(M, N)`` or 1D ``(M,)`` state) certified by ``_prove_matrix_combiner_law``."""
  if not _is_unit_for_range(loop):
    return None
  t_var = loop.var
  t_dim = loop.stop
  body = loop.body

  maps = [(i, s) for i, s in enumerate(body) if isinstance(s, IndexMap)]
  if not maps or len(maps) > 4:
    return None
  if any(not isinstance(s, (Assign, Alloc, Check, IndexMap, Incref, Release, ReleaseScope, ir.Comment)) for s in body):
    return None

  outer_assigns = {s.var.uid: s.value for s in body if isinstance(s, Assign) and s.var.uid not in outer_vars}
  rebind_info = _find_state_buf_rebind(body, maps, outer_vars)
  if rebind_info is None:
    return None
  state_buf_var, next_buf_var, keep_var, loop_allocs, _rebinds = rebind_info
  elt = state_buf_var.type.elt
  if elt not in (Float32, Float64, Float16, BFloat16):
    return None

  # Classify maps: optional transpose of state_buf_var, matmul map (writes next_buf_var or mm_buf),
  # optional add-bias map (writes next_buf_var), optional copy map (writes out_buf).
  trans_map: IndexMap | None = None
  trans_buf: Var | None = None
  mm_map: IndexMap | None = None
  add_map: IndexMap | None = None
  copy_map: IndexMap | None = None

  for _, m in maps:
    if m.ordered:
      return None
    has_red = any(isinstance(st, IndexReduce) for st in m.body)
    m_stores = [st for st in m.body if isinstance(st, Store)]
    if has_red and mm_map is None and len(m.shape) in (1, 2):
      mm_map = m
    elif (
      len(m.shape) == 2
      and not has_red
      and trans_map is None
      and mm_map is None
      and len(m_stores) == 1
      and isinstance(_strip_cast(m_stores[0].value), Load)
      and _strip_cast(m_stores[0].value).buf.uid == state_buf_var.uid  # type: ignore[union-attr]
    ):
      trans_map = m
      trans_buf = m_stores[0].buf
    elif not has_red and mm_map is not None and any(st.buf.uid == next_buf_var.uid for st in m_stores):
      add_map = m
    elif not has_red and mm_map is not None and copy_map is None:
      copy_map = m
    else:
      return None

  if mm_map is None:
    return None
  is_1d_state = len(mm_map.shape) == 1
  if is_1d_state and trans_map is not None:
    return None

  reds = [st for st in mm_map.body if isinstance(st, IndexReduce)]
  mm_stores = [st for st in mm_map.body if isinstance(st, Store)]
  if len(reds) != 1 or len(mm_stores) != 1:
    return None
  red = reds[0]
  if len(red.shape) != 1 or len(red.folds) != 1 or red.folds[0].op != "add":
    return None
  fold = red.folds[0]
  if (
    red.where is not None
    or red.pre
    or fold.carries
    or fold.combine
    or not isinstance(fold.init, Const)
    or fold.init.value != 0
    or any(not isinstance(st, (Assign, ReleaseScope, ir.Comment)) for st in red.body)
  ):
    return None

  mm_locals = {
    **outer_assigns,
    **{s.var.uid: s.value for s in mm_map.body if isinstance(s, Assign)},
    **{s.var.uid: s.value for s in red.body if isinstance(s, Assign)},
  }
  rfv = _strip_cast(_resolve_local(fold.value, mm_locals))
  if not (isinstance(rfv, Prim) and rfv.op == "mul" and len(rfv.args) == 2):
    return None
  s_read_uids = {state_buf_var.uid}
  if trans_buf is not None:
    s_read_uids.add(trans_buf.uid)
  i_var = mm_map.index[0]
  j_var = Var("mj_dummy", I) if is_1d_state else mm_map.index[1]
  k_var = red.index[0]
  arg0_u, arg1_u = _strip_cast(rfv.args[0]), _strip_cast(rfv.args[1])
  if isinstance(arg0_u, Load) and arg0_u.buf.uid in s_read_uids:
    state_term = arg0_u
    a_expr = arg1_u
  elif isinstance(arg1_u, Load) and arg1_u.buf.uid in s_read_uids:
    state_term = arg1_u
    a_expr = arg0_u
  else:
    return None
  # A_expr must depend on i_var and k_var (not j_var)
  if not is_1d_state and _expr_uses_uids(a_expr, {j_var.uid}):
    return None

  # Match optional + B(t, i, j) (either fused into mm_map store or in add_map)
  mm_store = mm_stores[0]
  mm_val = _strip_cast(_resolve_local(mm_store.value, mm_locals))
  b_expr: Expr | None = None
  if add_map is None:
    if mm_store.buf.uid != next_buf_var.uid:
      return None
    if ir.same(mm_val, fold.result):
      b_expr = None
    elif isinstance(mm_val, Prim) and mm_val.op == "add" and len(mm_val.args) == 2:
      x0, x1 = _strip_cast(mm_val.args[0]), _strip_cast(mm_val.args[1])
      if ir.same(x0, fold.result):
        b_expr = x1
      elif ir.same(x1, fold.result):
        b_expr = x0
      else:
        return None
    else:
      return None
  else:
    if not ir.same(mm_val, fold.result) or len(add_map.shape) != len(mm_map.shape):
      return None
    a_stores = [st for st in add_map.body if isinstance(st, Store)]
    if len(a_stores) != 1 or a_stores[0].buf.uid != next_buf_var.uid:
      return None
    a_locals = {**outer_assigns, **{s.var.uid: s.value for s in add_map.body if isinstance(s, Assign)}}
    av = _strip_cast(_resolve_local(a_stores[0].value, a_locals))
    if not (isinstance(av, Prim) and av.op == "add" and len(av.args) == 2):
      return None
    x0, x1 = _strip_cast(av.args[0]), _strip_cast(av.args[1])
    if isinstance(x0, Load) and x0.buf.uid == mm_store.buf.uid:
      b_raw = x1
    elif isinstance(x1, Load) and x1.buf.uid == mm_store.buf.uid:
      b_raw = x0
    else:
      return None
    sub_ij = {add_map.index[0].uid: i_var}
    if not is_1d_state:
      sub_ij[add_map.index[1].uid] = j_var
    b_expr = Cloner(sub_ij).expr(b_raw)

  # Certify matrix-ring associativity via _prove_matrix_combiner_law!
  if not _certify_matrix_affine(0, _acc_type(elt)):
    return None

  m_inv = _resolve_loop_inv_dim(mm_map.shape[0], outer_assigns)
  n_inv = ONE if is_1d_state else _resolve_loop_inv_dim(mm_map.shape[1], outer_assigns)
  if m_inv is None or n_inv is None:
    return None

  conditions = _collect_loop_guard_conditions(body, t_var, t_dim, outer_vars, outer_assigns)
  if conditions is None:
    return None

  # Require square transition matrix A: (M, M)
  conditions.append(cmp("eq", _resolve_local(red.shape[0], outer_assigns), m_inv))
  conditions.append(cmp("eq", _resolve_local(mm_map.shape[0], outer_assigns), m_inv))
  if not is_1d_state:
    conditions.append(cmp("eq", _resolve_local(mm_map.shape[1], outer_assigns), n_inv))

  # Verify dense accesses on S, bt, next_buf_var
  if is_1d_state:
    if not _dense_access_conditions(state_term.index, (k_var,), (ONE,), conditions):
      return None
    if not _dense_access_conditions(_resolve_local(mm_store.index, mm_locals), (i_var,), (ONE,), conditions):
      return None
  else:
    s_strides = (m_inv, ONE) if trans_buf is not None and state_term.buf is trans_buf else (ONE, n_inv)
    if not _dense_access_conditions(state_term.index, (j_var, k_var), s_strides, conditions):
      return None
    if not _dense_access_conditions(
      _resolve_local(mm_store.index, mm_locals), (i_var, j_var), (n_inv, ONE), conditions
    ):
      return None
    if trans_map is not None:
      tr = next(st for st in trans_map.body if isinstance(st, Store))
      tr_load = _strip_cast(tr.value)
      assert isinstance(tr_load, Load)
      if not (
        _dense_access_conditions(_resolve_local(tr.index, outer_assigns), trans_map.index, (m_inv, ONE), conditions)
        and _dense_access_conditions(
          _resolve_local(tr_load.index, outer_assigns), trans_map.index, (ONE, n_inv), conditions
        )
      ):
        return None
      for actual, expected in zip(trans_map.shape, (n_inv, m_inv), strict=True):
        conditions.append(cmp("eq", _resolve_local(actual, outer_assigns), expected))

  # Optional copy_map writing out_buf[t]
  out_buf: Var | None = None
  out_row_offset: Expr | None = None
  if copy_map is not None:
    if len(copy_map.shape) != len(mm_map.shape):
      return None
    c_stores = [st for st in copy_map.body if isinstance(st, Store)]
    if len(c_stores) != 1 or c_stores[0].atomic is not None or c_stores[0].buf.uid not in buffers.local_allocs:
      return None
    c_st = c_stores[0]
    c_locals = {**outer_assigns, **{s.var.uid: s.value for s in copy_map.body if isinstance(s, Assign)}}
    c_val = _strip_cast(_resolve_local(c_st.value, c_locals))
    if not (isinstance(c_val, Load) and c_val.buf.uid == next_buf_var.uid):
      return None
    out_buf = c_st.buf
    c_strides = (ONE,) if is_1d_state else (n_inv, ONE)
    if not _dense_access_conditions(_resolve_local(c_val.index, c_locals), copy_map.index, c_strides, conditions):
      return None
    out_idx = _resolve_local(c_st.index, c_locals)
    zero_c: dict[int, Expr] = {cv.uid: ZERO for cv in copy_map.index}
    out_row_offset = Cloner(zero_c).expr(out_idx)
    if not _dense_access_conditions(out_idx, (t_var, *copy_map.index), (imul(m_inv, n_inv), *c_strides), conditions):
      return None
    for actual, expected in zip(copy_map.shape, (m_inv,) if is_1d_state else (m_inv, n_inv), strict=True):
      conditions.append(cmp("eq", _resolve_local(actual, outer_assigns), expected))

  local_uids = set(outer_assigns) | set(loop_allocs)
  for ex in [e for e in (a_expr, b_expr, out_row_offset) if e is not None]:
    if _expr_uses_uids(ex, local_uids) or not is_pure_expr(ex):
      return None
    for x in ir.walk_expr(ex):
      if isinstance(x, Load) and x.buf.uid in ({state_buf_var.uid} | ({out_buf.uid} if out_buf is not None else set())):
        return None
  for st in ir.walk_stmts(body):
    if isinstance(st, Assign) and not is_pure_expr(st.value):
      return None
    if isinstance(st, Store) and st.atomic is not None:
      return None

  base_guard = ops.land(
    cmp("gt", t_dim, Const(MAT_SCAN_CHUNK, I)),
    ops.land(cmp("gt", m_inv, ZERO), cmp("le", m_inv, Const(MAX_MAT_SCAN_DIM, I))),
  )
  guard = _finalize_guard(base_guard, conditions, local_uids | {t_var.uid})
  if guard is None:
    return None

  return _MatrixLinearMatch(
    t_var=t_var,
    t_dim=t_dim,
    m_dim=m_inv,
    n_dim=n_inv,
    is_1d_state=is_1d_state,
    elt=elt,
    state_buf_var=state_buf_var,
    a_expr=a_expr,
    b_expr=b_expr,
    i_var=i_var,
    j_var=j_var,
    k_var=k_var,
    out_buf=out_buf,
    out_row_offset=out_row_offset,
    guard=guard,
    keep_var=keep_var,
  )


def _rewrite_matrix_linear_loop(loop: ForRange, m: _MatrixLinearMatch, owner: Scope) -> list[Stmt]:
  """Rewrite ``S_t = A_t @ S_{t-1} + B_t`` into a 3-stage parallel chunkwise matrix scan."""
  elt = m.elt
  acc_elt = _acc_type(elt)
  zero_c = Const(0.0, acc_elt)
  one_c = Const(1.0, acc_elt)
  t_dim, m_dim, n_dim = m.t_dim, m.m_dim, m.n_dim
  chunk_c = Const(MAT_SCAN_CHUNK, I)

  nc = Var("ts_mnc", I)
  nc_assign = Assign(nc, idiv(iadd(t_dim, Const(MAT_SCAN_CHUNK - 1, I)), chunk_c))
  mm_size = imul(m_dim, m_dim)
  mn_size = imul(m_dim, n_dim)

  ch_p = Var("ts_mchP", BufType(acc_elt))  # (nc, M, M)
  ws_p = Var("ts_mwsP", BufType(acc_elt))  # (nc, M, M) double-buffer scratch (0 allocs in par loop!)
  ch_q = Var("ts_mchQ", BufType(acc_elt))  # (nc, M, N)
  ws_q = Var("ts_mwsQ", BufType(acc_elt))  # (nc, M, N)
  ch_sin = Var("ts_mSin", BufType(acc_elt))  # (nc + 1, M, N)
  s_fin_buf = Var("ts_mSfin", BufType(elt))
  tmps = [ch_p, ws_p, ch_q, ws_q, ch_sin]
  owner.owned.extend([*tmps, s_fin_buf])

  # Stage 1: Parallel IndexMap over (nc,) computing (P_c, Q_c) via double-buffered chunk workspace
  s1_c = Var("ms1c", I)
  s1_t = Var("ms1t", I)
  s1_start, s1_stop = Var("ms1s", I), Var("ms1e", I)
  s1_i, s1_j, s1_k = Var("ms1i", I), Var("ms1j", I), Var("ms1k", I)
  s1_acc = Var("ms1a", acc_elt)
  cl1 = Cloner({m.t_var.uid: s1_t, m.i_var.uid: s1_i, m.j_var.uid: s1_j, m.k_var.uid: s1_k})

  p_pos_ij = row_major_index((s1_c, s1_i, s1_j), (nc, m_dim, m_dim))
  p_pos_kj = row_major_index((s1_c, s1_k, s1_j), (nc, m_dim, m_dim))
  q_pos_ij = row_major_index((s1_c, s1_i, s1_j), (nc, m_dim, n_dim))
  q_pos_kj = row_major_index((s1_c, s1_k, s1_j), (nc, m_dim, n_dim))

  init_p = ForRange(
    s1_i,
    ZERO,
    m_dim,
    ONE,
    [
      ForRange(
        s1_j,
        ZERO,
        m_dim,
        ONE,
        [Store(ch_p, p_pos_ij, ops.prim("select", (cmp("eq", s1_i, s1_j), one_c, zero_c), acc_elt))],
        Scope("loop"),
      )
    ],
    Scope("loop"),
  )
  init_q = ForRange(
    s1_i,
    ZERO,
    m_dim,
    ONE,
    [ForRange(s1_j, ZERO, n_dim, ONE, [Store(ch_q, q_pos_ij, zero_c)], Scope("loop"))],
    Scope("loop"),
  )

  # Step: ws_P[c, i, j] = sum_k A(t, i, k) * ch_P[c, k, j]
  upd_p = ForRange(
    s1_i,
    ZERO,
    m_dim,
    ONE,
    [
      ForRange(
        s1_j,
        ZERO,
        m_dim,
        ONE,
        [
          Assign(s1_acc, zero_c),
          ForRange(
            s1_k,
            ZERO,
            m_dim,
            ONE,
            [
              Assign(
                s1_acc,
                ops.prim(
                  "add",
                  (s1_acc, ops.prim("mul", (cast(cl1.expr(m.a_expr), acc_elt), Load(ch_p, p_pos_kj)), acc_elt)),
                  acc_elt,
                ),
              )
            ],
            Scope("loop"),
          ),
          Store(ws_p, p_pos_ij, s1_acc),
        ],
        Scope("loop"),
      )
    ],
    Scope("loop"),
  )
  copy_p = ForRange(
    s1_i,
    ZERO,
    m_dim,
    ONE,
    [ForRange(s1_j, ZERO, m_dim, ONE, [Store(ch_p, p_pos_ij, Load(ws_p, p_pos_ij))], Scope("loop"))],
    Scope("loop"),
  )
  # Step: ws_Q[c, i, j] = sum_k A(t, i, k) * ch_Q[c, k, j] + B(t, i, j)
  q_init_val = zero_c if m.b_expr is None else cast(cl1.expr(m.b_expr), acc_elt)
  upd_q = ForRange(
    s1_i,
    ZERO,
    m_dim,
    ONE,
    [
      ForRange(
        s1_j,
        ZERO,
        n_dim,
        ONE,
        [
          Assign(s1_acc, q_init_val),
          ForRange(
            s1_k,
            ZERO,
            m_dim,
            ONE,
            [
              Assign(
                s1_acc,
                ops.prim(
                  "add",
                  (s1_acc, ops.prim("mul", (cast(cl1.expr(m.a_expr), acc_elt), Load(ch_q, q_pos_kj)), acc_elt)),
                  acc_elt,
                ),
              )
            ],
            Scope("loop"),
          ),
          Store(ws_q, q_pos_ij, s1_acc),
        ],
        Scope("loop"),
      )
    ],
    Scope("loop"),
  )
  copy_q = ForRange(
    s1_i,
    ZERO,
    m_dim,
    ONE,
    [ForRange(s1_j, ZERO, n_dim, ONE, [Store(ch_q, q_pos_ij, Load(ws_q, q_pos_ij))], Scope("loop"))],
    Scope("loop"),
  )
  s1_scope = Scope("loop")
  stage1 = IndexMap(
    shape=(nc,),
    index=(s1_c,),
    body=[
      Assign(s1_start, imul(s1_c, chunk_c)),
      Assign(s1_stop, imin(iadd(s1_start, chunk_c), t_dim)),
      init_p,
      init_q,
      ForRange(s1_t, s1_start, s1_stop, ONE, [upd_p, upd_q, copy_p, copy_q], Scope("loop")),
      ReleaseScope(s1_scope),
    ],
    scope=s1_scope,
    parallel=True,
    loc=None,
  )

  # Stage 2: Inter-chunk scan ch_Sin[0] = S_0; ch_Sin[c+1] = ch_P[c] @ ch_Sin[c] + ch_Q[c]
  i0, j0 = Var("ms0i", I), Var("ms0j", I)
  mn_pos0 = row_major_index((i0, j0), (m_dim, n_dim))
  s0_scope = Scope("loop")
  init_sin = IndexMap(
    shape=(m_dim, n_dim),
    index=(i0, j0),
    body=[Store(ch_sin, mn_pos0, cast(Load(m.state_buf_var, mn_pos0), acc_elt)), ReleaseScope(s0_scope)],
    scope=s0_scope,
    parallel=True,
    loc=None,
  )

  s2_c = Var("ms2c", I)
  s2_i, s2_j, s2_k = Var("ms2i", I), Var("ms2j", I), Var("ms2k", I)
  s2_prod = Var("ms2p", acc_elt)
  s2_a, s2_b, s2_res = Var("ms2a", acc_elt), Var("ms2b", acc_elt), Var("ms2r", acc_elt)
  s2_fold = Fold(
    result=s2_res,
    value=s2_prod,
    a=s2_a,
    b=s2_b,
    combine=[],
    combined=ops.prim("add", (s2_a, s2_b), acc_elt),
    init=zero_c,
    op="add",
  )
  s2_map_scope = Scope("loop")
  p_ik = row_major_index((s2_c, s2_i, s2_k), (nc, m_dim, m_dim))
  sin_kj = iadd(imul(s2_c, mn_size), row_major_index((s2_k, s2_j), (m_dim, n_dim)))
  q_ij = row_major_index((s2_c, s2_i, s2_j), (nc, m_dim, n_dim))
  sin_nxt = iadd(imul(iadd(s2_c, ONE), mn_size), row_major_index((s2_i, s2_j), (m_dim, n_dim)))
  s2_red = IndexReduce(
    shape=(m_dim,),
    index=(s2_k,),
    body=[Assign(s2_prod, ops.prim("mul", (Load(ch_p, p_ik), Load(ch_sin, sin_kj)), acc_elt))],
    folds=[s2_fold],
    scope=Scope("loop"),
    home=s2_map_scope,
    parallel=False,
    loc=None,
  )
  stage2 = ForRange(
    s2_c,
    ZERO,
    nc,
    ONE,
    [
      IndexMap(
        shape=(m_dim, n_dim),
        index=(s2_i, s2_j),
        body=[
          s2_red,
          Store(ch_sin, sin_nxt, ops.prim("add", (s2_res, Load(ch_q, q_ij)), acc_elt)),
          ReleaseScope(s2_map_scope),
        ],
        scope=s2_map_scope,
        parallel=True,
        loc=None,
      )
    ],
    Scope("loop"),
  )

  # Stage 3: Parallel block fixup over (nc,) reusing (ch_q, ws_q) as chunk-local state buffers
  stage3_stmts: list[Stmt] = []
  if m.out_buf is not None and m.out_row_offset is not None:
    out_elt = m.out_buf.type.elt
    s3_c = Var("ms3c", I)
    s3_t = Var("ms3t", I)
    s3_start, s3_stop = Var("ms3s", I), Var("ms3e", I)
    s3_i, s3_j, s3_k = Var("ms3i", I), Var("ms3j", I), Var("ms3k", I)
    s3_acc = Var("ms3a", acc_elt)
    cl3 = Cloner({m.t_var.uid: s3_t, m.i_var.uid: s3_i, m.j_var.uid: s3_j, m.k_var.uid: s3_k})
    s3_q_ij = row_major_index((s3_c, s3_i, s3_j), (nc, m_dim, n_dim))
    s3_q_kj = row_major_index((s3_c, s3_k, s3_j), (nc, m_dim, n_dim))
    s3_sin_ij = iadd(imul(s3_c, mn_size), row_major_index((s3_i, s3_j), (m_dim, n_dim)))
    s3_out_pos = iadd(cl3.expr(m.out_row_offset), row_major_index((s3_i, s3_j), (m_dim, n_dim)))
    s3_init_val = zero_c if m.b_expr is None else cast(cl3.expr(m.b_expr), acc_elt)
    load_s3_state = ForRange(
      s3_i,
      ZERO,
      m_dim,
      ONE,
      [ForRange(s3_j, ZERO, n_dim, ONE, [Store(ch_q, s3_q_ij, Load(ch_sin, s3_sin_ij))], Scope("loop"))],
      Scope("loop"),
    )
    step_s3 = ForRange(
      s3_i,
      ZERO,
      m_dim,
      ONE,
      [
        ForRange(
          s3_j,
          ZERO,
          n_dim,
          ONE,
          [
            Assign(s3_acc, s3_init_val),
            ForRange(
              s3_k,
              ZERO,
              m_dim,
              ONE,
              [
                Assign(
                  s3_acc,
                  ops.prim(
                    "add",
                    (s3_acc, ops.prim("mul", (cast(cl3.expr(m.a_expr), acc_elt), Load(ch_q, s3_q_kj)), acc_elt)),
                    acc_elt,
                  ),
                )
              ],
              Scope("loop"),
            ),
            Store(ws_q, s3_q_ij, s3_acc),
            Store(m.out_buf, s3_out_pos, cast(s3_acc, out_elt)),
          ],
          Scope("loop"),
        )
      ],
      Scope("loop"),
    )
    copy_s3 = ForRange(
      s3_i,
      ZERO,
      m_dim,
      ONE,
      [ForRange(s3_j, ZERO, n_dim, ONE, [Store(ch_q, s3_q_ij, Load(ws_q, s3_q_ij))], Scope("loop"))],
      Scope("loop"),
    )
    s3_scope = Scope("loop")
    stage3_stmts.append(
      IndexMap(
        shape=(nc,),
        index=(s3_c,),
        body=[
          Assign(s3_start, imul(s3_c, chunk_c)),
          Assign(s3_stop, imin(iadd(s3_start, chunk_c), t_dim)),
          load_s3_state,
          ForRange(s3_t, s3_start, s3_stop, ONE, [step_s3, copy_s3], Scope("loop")),
          ReleaseScope(s3_scope),
        ],
        scope=s3_scope,
        parallel=True,
        loc=None,
      )
    )

  # Copy final state ch_Sin[nc] -> s_fin_buf
  fi, fj = Var("mfi", I), Var("mfj", I)
  fin_src = iadd(imul(nc, mn_size), row_major_index((fi, fj), (m_dim, n_dim)))
  fin_dst = row_major_index((fi, fj), (m_dim, n_dim))
  fin_scope = Scope("loop")
  copy_fin: list[Stmt] = [
    Alloc(s_fin_buf, mn_size, zero=False),
    IndexMap(
      shape=(m_dim, n_dim),
      index=(fi, fj),
      body=[Store(s_fin_buf, fin_dst, cast(Load(ch_sin, fin_src), elt)), ReleaseScope(fin_scope)],
      scope=fin_scope,
      parallel=True,
      loc=None,
    ),
  ]
  if m.keep_var is not None:
    copy_fin.extend(
      [Assign(m.state_buf_var, s_fin_buf), Incref(s_fin_buf), Release(m.keep_var), Assign(m.keep_var, s_fin_buf)]
    )
  elif any(v.uid == m.state_buf_var.uid for v in owner.owned):
    copy_fin.extend(
      [Release(m.state_buf_var), Assign(m.state_buf_var, s_fin_buf), Assign(s_fin_buf, ir.Null(s_fin_buf.type))]
    )
  else:
    copy_fin.append(Assign(m.state_buf_var, s_fin_buf))

  tiled_branch: list[Stmt] = [
    nc_assign,
    Alloc(ch_p, imul(nc, mm_size), zero=False),
    Alloc(ws_p, imul(nc, mm_size), zero=False),
    Alloc(ch_q, imul(nc, mn_size), zero=False),
    Alloc(ws_q, imul(nc, mn_size), zero=False),
    Alloc(ch_sin, imul(iadd(nc, ONE), mn_size), zero=False),
    stage1,
    init_sin,
    stage2,
    *stage3_stmts,
    *copy_fin,
    *(Release(b) for b in tmps),
  ]
  return [If(m.guard, tiled_branch, [loop])]


# ---------------------------------------------------------------------------
# Block driver (lifts both standalone & batched IndexScan and ForRange!)
# ---------------------------------------------------------------------------


def _try_batched_scan_map(
  s: IndexMap, owner: Scope, buffers: BufferInfo, facts: IndexFacts, *, is_gpu: bool
) -> list[Stmt] | None:
  """Lift batched ``IndexMap(*batch): IndexScan(n)`` or ``IndexMap(*batch): init...; ForRange(t)``."""
  if s.ordered or not s.shape or s.scope.owned:
    return None
  clean = [t for t in s.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  if not clean:
    return None
  b_uids = {v.uid for v in s.index}

  # Pattern 1: IndexMap(*batch): IndexScan(n, ...) (e.g. par.scan(f, X, axis=0/1))
  if len(clean) == 1 and isinstance(clean[0], IndexScan):
    sc = clean[0]
    if _expr_uses_uids(sc.n, b_uids):
      return None
    return _try_tile_index_scan(
      sc, owner, buffers, facts, is_gpu=is_gpu, batch_shape=s.shape, batch_index=s.index, orig_stmt=s
    )

  # Pattern 2: IndexMap(*batch): s_0 = init_0; ...; ForRange(t, 0, T, 1): ...
  if not isinstance(clean[-1], ForRange):
    return None
  init_stmts = clean[:-1]
  loop = clean[-1]
  if not init_stmts or any(not isinstance(st, Assign) for st in init_stmts):
    return None
  if _expr_uses_uids(loop.stop, b_uids):
    return None

  init_assigns: list[Assign] = init_stmts  # type: ignore[assignment]
  init_map = {st.var.uid: st.var for st in init_assigns}
  init_vals = {st.var.uid: st.value for st in init_assigns}

  if len(init_assigns) == 1:
    init_st = init_assigns[0]
    am = _match_assoc_scalar_for_range(loop, init_map, buffers, facts)
    if am is not None and am.state_var.uid == init_st.var.uid:
      tiled = _rewrite_assoc_scalar_loop(
        loop, am, owner, batch_shape=s.shape, batch_index=s.index, init_expr=init_st.value
      )
      return [If(cmp("gt", loop.stop, Const(AFFINE_CHUNK, I)), tiled, [s])]
    sm = _match_semiring_affine_for_range(loop, init_map, buffers, facts)
    if sm is not None and sm.state_var.uid == init_st.var.uid:
      tiled = _rewrite_semiring_affine_loop(
        loop, sm, owner, batch_shape=s.shape, batch_index=s.index, init_expr=init_st.value
      )
      return [If(cmp("gt", loop.stop, Const(AFFINE_CHUNK, I)), tiled, [s])]
  elif 2 <= len(init_assigns) <= MAX_COUPLED_STATES:
    km = _match_coupled_kstate_for_range(loop, init_map, buffers, facts)
    if km is not None and {v.uid for v in km.state_vars} == set(init_map):
      ordered_inits = [init_vals[v.uid] for v in km.state_vars]
      tiled = _rewrite_coupled_kstate_loop(
        loop, km, owner, batch_shape=s.shape, batch_index=s.index, init_exprs=ordered_inits
      )
      return [If(cmp("gt", loop.stop, Const(AFFINE_CHUNK, I)), tiled, [s])]
  return None


def _tile_scan_block(
  stmts: list[Stmt],
  facts: IndexFacts,
  outer_vars: dict[int, Var],
  owner: Scope,
  buffers: BufferInfo,
  *,
  is_gpu: bool,
  is_cuda: bool = False,
  changed_flag: list[bool] | None = None,
  live_after: frozenset[int] = frozenset(),
) -> list[Stmt]:
  """Walk ``stmts``, lifting associative, semiring-affine, k-state, vector-gated, matrix-state & SSD scans."""
  # Precompute suffix-used variable UIDs so GPU affine scans know when final scalar state is dead.
  suffix_used: list[frozenset[int]] = [live_after] * (len(stmts) + 1)
  acc_u: set[int] = set(live_after)
  for idx in range(len(stmts) - 1, -1, -1):
    suffix_used[idx + 1] = frozenset(acc_u)
    for sub in ir.walk_stmts([stmts[idx]]):
      for e in ir.stmt_exprs(sub):
        for x in ir.walk_expr(e):
          if isinstance(x, Var):
            acc_u.add(x.uid)
  out: list[Stmt] = []
  local_outer = dict(outer_vars)
  for idx, s in enumerate(stmts):
    after_uids = suffix_used[idx + 1]
    facts.record_stmt(s)
    if isinstance(s, Assign):
      local_outer[s.var.uid] = s.var
      out.append(s)
    elif isinstance(s, Alloc):
      local_outer[s.var.uid] = s.var
      out.append(s)
    elif isinstance(s, If):
      sub_ch = [False]
      new_then = _tile_scan_block(
        s.then,
        facts.fork(),
        local_outer,
        owner,
        buffers,
        is_gpu=is_gpu,
        is_cuda=is_cuda,
        changed_flag=sub_ch,
        live_after=after_uids,
      )
      new_else = _tile_scan_block(
        s.orelse,
        facts.fork(),
        local_outer,
        owner,
        buffers,
        is_gpu=is_gpu,
        is_cuda=is_cuda,
        changed_flag=sub_ch,
        live_after=after_uids,
      )
      if sub_ch[0]:
        if changed_flag is not None:
          changed_flag[0] = True
        out.append(If(s.cond, new_then, new_else))
      else:
        out.append(s)
    elif isinstance(s, IndexScan):
      lifted_scan = _try_tile_index_scan(s, owner, buffers, facts, is_gpu=is_gpu)
      if lifted_scan is not None:
        if changed_flag is not None:
          changed_flag[0] = True
        out.extend(lifted_scan)
      else:
        out.append(s)
    elif isinstance(s, IndexMap):
      lifted = _try_batched_scan_map(s, owner, buffers, facts, is_gpu=is_gpu)
      if lifted is not None:
        if changed_flag is not None:
          changed_flag[0] = True
        out.extend(lifted)
      else:
        out.append(s)
    elif isinstance(s, ForRange):
      # 1. Associative scalar monoid scan (sum, prod, max, min, logaddexp, bitwise, custom)
      as_m = _match_assoc_scalar_for_range(s, local_outer, buffers, facts)
      if as_m is not None:
        if changed_flag is not None:
          changed_flag[0] = True
        out.extend(_rewrite_assoc_scalar_loop(s, as_m, owner))
        continue
      # 2. Semiring affine prefix scan (standard affine a*s + b, tropical max/min(a + s, b))
      sa_m = _match_semiring_affine_for_range(s, local_outer, buffers, facts)
      if sa_m is not None:
        if changed_flag is not None:
          changed_flag[0] = True
        if is_cuda and sa_m.state_var.uid not in after_uids:
          gpu_lifted = _try_gpu_chained_affine_for_range(s, sa_m)
          if gpu_lifted is not None:
            out.extend(gpu_lifted)
            continue
        out.extend(_rewrite_semiring_affine_loop(s, sa_m, owner))
        continue
      # 3. Coupled k-state linear/affine recurrence (complex SSM, 2nd-order IIR, Kalman)
      ks_m = _match_coupled_kstate_for_range(s, local_outer, buffers, facts)
      if ks_m is not None:
        if changed_flag is not None:
          changed_flag[0] = True
        out.extend(_rewrite_coupled_kstate_loop(s, ks_m, owner))
        continue
      # 4. Bilinear matrix-state recurrence (Mamba-2 SSD / vector-gated GLA, fp32/fp64/fp16/bf16)
      ssd_m = _match_ssd_for_range(s, facts, local_outer, buffers)
      if ssd_m is not None:
        if changed_flag is not None:
          changed_flag[0] = True
        out.extend(_rewrite_ssd_loop(s, ssd_m, owner))
        continue
      # 5. Vector-gated / elementwise-gated linear & semiring recurrence (GLA / diagonal SSM)
      vg_m = _match_vector_gated_for_range(s, facts, local_outer, buffers)
      if vg_m is not None:
        if changed_flag is not None:
          changed_flag[0] = True
        out.extend(_rewrite_vector_gated_loop(s, vg_m, owner))
        continue
      # 6. General matrix-state linear recurrence (S_t = A_t @ S_{t-1} + B_t)
      ml_m = _match_matrix_linear_for_range(s, facts, local_outer, buffers)
      if ml_m is not None:
        if changed_flag is not None:
          changed_flag[0] = True
        out.extend(_rewrite_matrix_linear_loop(s, ml_m, owner))
        continue
      # Otherwise recurse into loop body (adding loop.var to local_outer!)
      inner_outer = dict(local_outer)
      inner_outer[s.var.uid] = s.var
      sub_ch = [False]
      loop_live = after_uids | {
        v.uid
        for st2 in ir.walk_stmts(s.body)
        for e2 in ir.stmt_exprs(st2)
        for v in ir.walk_expr(e2)
        if isinstance(v, Var)
      }
      new_body = _tile_scan_block(
        s.body,
        facts.fork(),
        inner_outer,
        owner,
        buffers,
        is_gpu=is_gpu,
        is_cuda=is_cuda,
        changed_flag=sub_ch,
        live_after=loop_live,
      )
      if sub_ch[0]:
        if changed_flag is not None:
          changed_flag[0] = True
        out.append(ForRange(s.var, s.start, s.stop, s.step, new_body, s.scope, s.simd, s.reduction))
      else:
        out.append(s)
    else:
      out.append(s)
  return out


def _param_vars(fn: ir.Function) -> dict[int, Var]:
  """Collect every function-parameter scalar, buffer, offset, shape, and stride ``Var`` by UID."""
  out: dict[int, Var] = {}
  for p in fn.params:
    if isinstance(p, Var):
      out[p.uid] = p
    elif isinstance(p, ir.ArrayParam):
      out[p.buf.uid] = p.buf
      if isinstance(p.offset, Var):
        out[p.offset.uid] = p.offset
      for d in p.shape:
        if isinstance(d, Var):
          out[d.uid] = d
      if p.strides is not None:
        for st in p.strides:
          if isinstance(st, Var):
            out[st.uid] = st
  return out


def _result_var_uids(fn: ir.Function) -> frozenset[int]:
  """Collect every variable UID referenced by ``fn.results``."""
  uids: set[int] = set()
  for r in fn.results:
    if isinstance(r, ir.ArrayResult):
      uids.add(r.buf.uid)
      for e in (r.offset, *r.shape, *(r.strides or ())):
        for x in ir.walk_expr(e):
          if isinstance(x, Var):
            uids.add(x.uid)
    else:
      for x in ir.walk_expr(r):
        if isinstance(x, Var):
          uids.add(x.uid)
  return frozenset(uids)


def tile_scans(fn: ir.Function, options, ctx=None) -> None:
  """Law 4 pass: generalized chunkwise parallel scan & Mamba-2 SSD / GLA state-space duality."""
  if not options.tiling:
    return
  target = getattr(options, "target", None)
  is_gpu = bool(getattr(target, "is_gpu", False))
  is_cuda = getattr(target, "kind", None) == "cuda"
  facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
  outer_vars = _param_vars(fn)
  for v in fn.scope.owned:
    outer_vars[v.uid] = v
  buffers = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
  changed_flag = [False]
  fn.body = _tile_scan_block(
    fn.body,
    facts,
    outer_vars,
    fn.scope,
    buffers,
    is_gpu=is_gpu,
    is_cuda=is_cuda,
    changed_flag=changed_flag,
    live_after=_result_var_uids(fn),
  )
  if changed_flag[0] and ctx is not None:
    ctx.notify_block_changed()


__all__ = ["AFFINE_CHUNK", "MAT_SCAN_CHUNK", "SSD_CHUNK", "tile_scans"]
