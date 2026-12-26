"""Generalized GPU reduction and atomic scatter emitters for arbitrary ``Fold``+``Carry`` monoids.

Provides:
- Generalized CUDA C++ column-reduction and warp-row-pipeline kernel emitters
  (supporting bitwise ops, ``min``/``max``, ``argmin``/``argmax`` with exact
  index-ordered tie-breaking, arbitrary register-tuple ``Fold``+``Carry``
  monoids such as ``online_lse`` and Welford, and flattened multi-axis inner
  reductions such as GroupNorm / 2-D LayerNorm).
- Metal simdgroup row-pipeline kernel emitter (``simd_shuffle_down`` /
  ``simd_broadcast``) for Apple Silicon GPUs.
- Generalized CUDA C++ atomic store emitter supporting ``add``, ``min``,
  ``max``, ``mul``, ``and``/``bitand``, ``or``/``bitor``, ``xor``/``bitxor``
  (native hardware atomics for 32/64-bit integers and ``atomicCAS`` loops for
  float32/float64 ``min``/``max``/``mul`` and integer ``mul``), plus a helper
  for custom scalar associative monoid ``atomicCAS`` updates.
"""

from __future__ import annotations

from dataclasses import replace

from ..ndtypes import CUDA_ATOMIC_ADD_TYPES, BufType, Int64, ScalarType
from ..syntax import ir
from ..syntax.clone import Cloner
from ..transforms.lowering import identity as fold_identity
from ..transforms.tiling import FoldMonoidInfo, analyze_fold_monoid
from .cfamily import CFamilyEmitter, defined_vars
from .device import KernelPlan, Unsupported

CUDA_ATOMIC_INT_TYPES = frozenset(("int32", "uint32", "int64", "uint64"))
CUDA_ATOMIC_CAS_TYPES = frozenset(("float32", "float64", "int32", "uint32", "int64", "uint64"))

_ATOMIC_OP_ALIAS = {
  "add": "add",
  "min": "min",
  "max": "max",
  "mul": "mul",
  "and": "bitand",
  "bitand": "bitand",
  "or": "bitor",
  "bitor": "bitor",
  "xor": "bitxor",
  "bitxor": "bitxor",
}

CUDA_ATOMIC_OPS = frozenset(_ATOMIC_OP_ALIAS)


def canonical_atomic_op(op: str | None) -> str | None:
  if op is None:
    return None
  return _ATOMIC_OP_ALIAS.get(op)


def emit_cuda_atomic_store(
  em: CFamilyEmitter,
  s: ir.Store,
  ct: str,
  value: str,
  out: list[str],
  pad: str,
) -> bool:
  """Emit a CUDA atomic store for ``s.atomic`` (primitive or arbitrary ``Fold``); returns True if emitted."""
  if s.atomic == "fold" and s.atomic_fold is not None:
    return emit_cuda_atomic_cas_monoid(em, s.buf, s.index, s.value, s.atomic_fold, out, pad)
  op = canonical_atomic_op(s.atomic)
  elt = s.buf.type.elt
  ename = elt.name
  if op is None:
    return False
  ptr = f"&{em.data(s.buf)}[{em.expr(s.index)}]"

  if op == "add" and ename in CUDA_ATOMIC_ADD_TYPES:
    if ename in ("int64", "uint64"):
      out.append(f"{pad}atomicAdd((unsigned long long*)({ptr}), (unsigned long long)({value}));")
    else:
      out.append(f"{pad}atomicAdd({ptr}, {value});")
    return True

  if op in ("min", "max") and ename in CUDA_ATOMIC_INT_TYPES:
    fn = "atomicMin" if op == "min" else "atomicMax"
    if ename == "int64":
      out.append(f"{pad}{fn}((long long*)({ptr}), (long long)({value}));")
    elif ename == "uint64":
      out.append(f"{pad}{fn}((unsigned long long*)({ptr}), (unsigned long long)({value}));")
    else:
      out.append(f"{pad}{fn}({ptr}, {value});")
    return True

  if op in ("bitand", "bitor", "bitxor") and ename in CUDA_ATOMIC_INT_TYPES:
    fn = {"bitand": "atomicAnd", "bitor": "atomicOr", "bitxor": "atomicXor"}[op]
    if ename in ("int64", "uint64"):
      out.append(f"{pad}{fn}((unsigned long long*)({ptr}), (unsigned long long)({value}));")
    else:
      out.append(f"{pad}{fn}({ptr}, {value});")
    return True

  if op in ("min", "max", "mul") and ename in CUDA_ATOMIC_CAS_TYPES:
    bits_ty = "unsigned int" if elt.itemsize == 4 else "unsigned long long"
    v_old = ir.Var("parakeet_aold", elt)
    v_rhs = ir.Var("parakeet_arhs", elt)
    comb_e = em.expr(ir.Prim(op, (v_old, v_rhs), elt))
    out.append(f"{pad}{{")
    out.append(f"{pad}  {bits_ty}* parakeet_aptr = ({bits_ty}*)({ptr});")
    out.append(f"{pad}  const {ct} {v_rhs.name} = ({ct})({value});")
    out.append(f"{pad}  {bits_ty} parakeet_old_b = *parakeet_aptr, parakeet_ass_b;")
    out.append(f"{pad}  do {{")
    out.append(f"{pad}    parakeet_ass_b = parakeet_old_b;")
    out.append(f"{pad}    union {{ {ct} v; {bits_ty} b; }} parakeet_u_in, parakeet_u_out;")
    out.append(f"{pad}    parakeet_u_in.b = parakeet_ass_b;")
    out.append(f"{pad}    const {ct} {v_old.name} = parakeet_u_in.v;")
    out.append(f"{pad}    parakeet_u_out.v = ({ct})({comb_e});")
    out.append(f"{pad}    if (parakeet_u_out.b == parakeet_ass_b) break;")
    out.append(f"{pad}    parakeet_old_b = atomicCAS(parakeet_aptr, parakeet_ass_b, parakeet_u_out.b);")
    out.append(f"{pad}  }} while (parakeet_old_b != parakeet_ass_b);")
    out.append(f"{pad}}}")
    return True

  return False


def emit_host_atomic_store(
  em: CFamilyEmitter,
  s: ir.Store,
  ct: str,
  value: str,
  out: list[str],
  pad: str,
) -> bool:
  """Emit a portable CPU host-fallback atomic store for ``s.atomic`` (for CModule host fallback)."""
  elt = s.buf.type.elt
  ename = elt.name
  ptr = f"&{em.data(s.buf)}[{em.expr(s.index)}]"
  if s.atomic == "fold" and s.atomic_fold is not None:
    info = analyze_fold_monoid(s.atomic_fold)
    if not info.associative or s.atomic_fold.carries or ename not in CUDA_ATOMIC_CAS_TYPES:
      return False
    is_32 = elt.itemsize == 4
    bits_ty = "uint32_t" if is_32 else "uint64_t"
    nbytes = 4 if is_32 else 8
    v_old = ir.Var("parakeet_hmold", elt)
    v_rhs = ir.Var("parakeet_hmrhs", elt)
    out.append(f"{pad}{{")
    out.append(f"{pad}  {bits_ty}* parakeet_ap = ({bits_ty}*)({ptr});")
    out.append(f"{pad}  const {ct} {v_rhs.name} = ({ct})({value});")
    out.append(f"{pad}  {bits_ty} parakeet_old_b, parakeet_new_b;")
    out.append("#if defined(_MSC_VER) && !defined(__clang__)")
    out.append(f"{pad}  do {{")
    out.append(f"{pad}    parakeet_old_b = *(volatile {bits_ty}*)parakeet_ap;")
    out.append("#else")
    out.append(f"{pad}  parakeet_old_b = __atomic_load_n(parakeet_ap, __ATOMIC_RELAXED);")
    out.append(f"{pad}  do {{")
    out.append("#endif")
    out.append(f"{pad}    {ct} {v_old.name};")
    out.append(f"{pad}    memcpy(&{v_old.name}, &parakeet_old_b, {nbytes});")
    _emit_c_fold_combine(em, s.atomic_fold, info, [v_old], [v_rhs], out, pad + "    ")
    out.append(f"{pad}    memcpy(&parakeet_new_b, &{v_old.name}, {nbytes});")
    out.append(f"{pad}    if (parakeet_new_b == parakeet_old_b) break;")
    out.append("#if defined(_MSC_VER) && !defined(__clang__)")
    if is_32:
      out.append(
        f"{pad}  }} while (_InterlockedCompareExchange((volatile long*)parakeet_ap, (long)parakeet_new_b, (long)parakeet_old_b) != (long)parakeet_old_b);"
      )
    else:
      out.append(
        f"{pad}  }} while (_InterlockedCompareExchange64((volatile __int64*)parakeet_ap, (__int64)parakeet_new_b, (__int64)parakeet_old_b) != (__int64)parakeet_old_b);"
      )
    out.append("#else")
    out.append(
      f"{pad}  }} while (!__atomic_compare_exchange_n(parakeet_ap, &parakeet_old_b, parakeet_new_b, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED));"
    )
    out.append("#endif")
    out.append(f"{pad}}}")
    return True
  op = canonical_atomic_op(s.atomic)
  if op is None:
    return False
  if op == "add" and ename in CUDA_ATOMIC_ADD_TYPES:
    out.append(f"{pad}parakeet_atomic_add_{ename}({ptr}, {value});")
    return True
  valid = (op in ("min", "max", "mul") and ename in CUDA_ATOMIC_CAS_TYPES) or (
    op in ("bitand", "bitor", "bitxor") and ename in CUDA_ATOMIC_INT_TYPES
  )
  if not valid:
    return False
  is_32 = elt.itemsize == 4
  bits_ty = "uint32_t" if is_32 else "uint64_t"
  nbytes = 4 if is_32 else 8
  v_old = ir.Var("parakeet_haold", elt)
  v_rhs = ir.Var("parakeet_harhs", elt)
  comb_e = em.expr(ir.Prim(op, (v_old, v_rhs), elt))
  out.append(f"{pad}{{")
  out.append(f"{pad}  {bits_ty}* parakeet_ap = ({bits_ty}*)({ptr});")
  out.append(f"{pad}  const {ct} {v_rhs.name} = ({ct})({value});")
  out.append(f"{pad}  {bits_ty} parakeet_old_b, parakeet_new_b;")
  out.append("#if defined(_MSC_VER) && !defined(__clang__)")
  out.append(f"{pad}  do {{")
  out.append(f"{pad}    parakeet_old_b = *(volatile {bits_ty}*)parakeet_ap;")
  out.append("#else")
  out.append(f"{pad}  parakeet_old_b = __atomic_load_n(parakeet_ap, __ATOMIC_RELAXED);")
  out.append(f"{pad}  do {{")
  out.append("#endif")
  out.append(f"{pad}    {ct} {v_old.name};")
  out.append(f"{pad}    memcpy(&{v_old.name}, &parakeet_old_b, {nbytes});")
  out.append(f"{pad}    {ct} parakeet_anew = ({ct})({comb_e});")
  out.append(f"{pad}    memcpy(&parakeet_new_b, &parakeet_anew, {nbytes});")
  out.append(f"{pad}    if (parakeet_new_b == parakeet_old_b) break;")
  out.append("#if defined(_MSC_VER) && !defined(__clang__)")
  if is_32:
    out.append(
      f"{pad}  }} while (_InterlockedCompareExchange((volatile long*)parakeet_ap, (long)parakeet_new_b, (long)parakeet_old_b) != (long)parakeet_old_b);"
    )
  else:
    out.append(
      f"{pad}  }} while (_InterlockedCompareExchange64((volatile __int64*)parakeet_ap, (__int64)parakeet_new_b, (__int64)parakeet_old_b) != (__int64)parakeet_old_b);"
    )
  out.append("#else")
  out.append(
    f"{pad}  }} while (!__atomic_compare_exchange_n(parakeet_ap, &parakeet_old_b, parakeet_new_b, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED));"
  )
  out.append("#endif")
  out.append(f"{pad}}}")
  return True


def emit_cuda_atomic_cas_monoid(
  em: CFamilyEmitter,
  buf: ir.Var,
  index: ir.Expr,
  val_expr: ir.Expr,
  fold: ir.Fold,
  out: list[str],
  pad: str,
) -> bool:
  """Emit a CUDA ``atomicCAS`` update loop for a single-register associative ``Fold``."""
  info = analyze_fold_monoid(fold)
  elt = buf.type.elt
  if not info.associative or fold.carries or elt.name not in CUDA_ATOMIC_CAS_TYPES:
    return False
  ct = em.ctype(elt)
  bits_ty = "unsigned int" if elt.itemsize == 4 else "unsigned long long"
  ptr = f"&{em.data(buf)}[{em.expr(index)}]"
  v_old = ir.Var("parakeet_mold", elt)
  v_rhs = ir.Var("parakeet_mrhs", elt)
  out.append(f"{pad}{{")
  out.append(f"{pad}  {bits_ty}* parakeet_aptr = ({bits_ty}*)({ptr});")
  out.append(f"{pad}  const {ct} {v_rhs.name} = ({ct})({em.expr(val_expr)});")
  out.append(f"{pad}  {bits_ty} parakeet_old_b = *parakeet_aptr, parakeet_ass_b;")
  out.append(f"{pad}  do {{")
  out.append(f"{pad}    parakeet_ass_b = parakeet_old_b;")
  out.append(f"{pad}    union {{ {ct} v; {bits_ty} b; }} parakeet_u_in, parakeet_u_out;")
  out.append(f"{pad}    parakeet_u_in.b = parakeet_ass_b;")
  out.append(f"{pad}    {ct} {v_old.name} = parakeet_u_in.v;")
  _emit_c_fold_combine(em, fold, info, [v_old], [v_rhs], out, pad + "    ")
  out.append(f"{pad}    parakeet_u_out.v = {v_old.name};")
  out.append(f"{pad}    if (parakeet_u_out.b == parakeet_ass_b) break;")
  out.append(f"{pad}    parakeet_old_b = atomicCAS(parakeet_aptr, parakeet_ass_b, parakeet_u_out.b);")
  out.append(f"{pad}  }} while (parakeet_old_b != parakeet_ass_b);")
  out.append(f"{pad}}}")
  return True


# ---------------------------------------------------------------------------
# Shared C++/Metal monoid emission helpers
# ---------------------------------------------------------------------------


def _c_zero_literal(em: CFamilyEmitter, t: ScalarType) -> str:
  if t.name == "bool":
    return "false"
  return f"({em.ctype(t)})0"


def _c_identity_literal(em: CFamilyEmitter, op: str, t: ScalarType) -> str:
  c = fold_identity(op, t)
  assert c is not None
  return em.expr(c)


def _is_trivial_init(f: ir.Fold, info: FoldMonoidInfo) -> bool:
  if not info.has_safe_identity or f.init is None or not isinstance(f.init, ir.Const):
    return False
  id_c = fold_identity(info.primitive_op, f.a.type)
  return id_c is not None and f.init.value == id_c.value


def _emit_c_decl_locals_simple(
  em: CFamilyEmitter,
  stmts: list[ir.Stmt],
  declared: set[int],
  lines: list[str],
  pad: str,
) -> None:
  for uid, v in sorted(defined_vars(stmts, into_parloops=True).items()):
    if uid in declared:
      continue
    if isinstance(v.type, BufType):
      raise Unsupported("local buffer inside GPU reduction kernel")
    ct = em.ctype(v.type)
    lines.append(f"{pad}{ct} {v.name} = {_c_zero_literal(em, v.type)};")


def _emit_c_fold_combine(
  em: CFamilyEmitter,
  f: ir.Fold,
  info: FoldMonoidInfo,
  acc_vars: list[ir.Var],
  rhs_vars: list[ir.Var],
  lines: list[str],
  pad: str,
  *,
  index_tiebreak: bool = False,
  unit_rhs: bool = False,
) -> None:
  """Emit C++/Metal code updating ``acc_vars`` with ``combine(acc_vars, rhs_vars)``."""
  if info.primitive_op is not None and not f.combine and not f.carries:
    av, rv = acc_vars[0], rhs_vars[0]
    comb = em.expr(ir.Prim(info.primitive_op, (av, rv), f.a.type))
    lines.append(f"{pad}{av.name} = {comb};")
    return

  if index_tiebreak and info.is_witnessed_arg and len(acc_vars) == 2:
    av, ai = acc_vars[0], acc_vars[1]
    bv, bi = rhs_vars[0], rhs_vars[1]
    cmp_sym = "<" if (info.witnessed_arg_op or f.op) == "argmin" else ">"
    if f.a.type.kind == "f":
      cond = (
        f"((isnan({bv.name}) && (!isnan({av.name}) || {bi.name} < {ai.name})) || "
        f"(!isnan({av.name}) && !isnan({bv.name}) && "
        f"({bv.name} {cmp_sym} {av.name} || ({bv.name} == {av.name} && {bi.name} < {ai.name}))))"
      )
    else:
      cond = f"({bv.name} {cmp_sym} {av.name} || ({bv.name} == {av.name} && {bi.name} < {ai.name}))"
    lines.append(f"{pad}if ({cond}) {{ {av.name} = {bv.name}; {ai.name} = {bi.name}; }}")
    return

  # Exact branchless 1-exp lowering for any fold symbolically proven to be online_lse:
  # halves transcendental SFU ops from 2 exp() calls per step to 1 with zero warp divergence
  # and bit-identical IEEE-754 handling of finite, -inf, +inf, and NaN values.
  if (
    len(acc_vars) == 2
    and len(rhs_vars) == 2
    and len(f.carries) == 1
    and f.a.type.name in ("float32", "float64")
    and f.carries[0].a.type.name == f.a.type.name
    and f.op in ("online_lse", "structured", None)
  ):
    from ..ssa.autodiff import _fold_mentions_inf, _is_online_lse_fold

    if _is_online_lse_fold(f):
      t = f.a.type.strong
      ct = em.ctype(t)
      am_v, al_v = acc_vars[0], acc_vars[1]
      bm_v, bl_v = rhs_vars[0], rhs_vars[1]
      guarded = _fold_mentions_inf(f, f.carries[0])
      mnew_v = ir.Var("parakeet_lse_m", t)
      diff_v = ir.Var("parakeet_lse_d", t)
      max_e = em.expr(ir.Prim("max", (am_v, bm_v), t))
      exp_e = em.expr(ir.Prim("exp", (diff_v,), t))
      zero_e = em.expr(ir.Const(0.0, t))
      one_e = em.expr(ir.Const(1.0, t))
      neginf_e = em.expr(ir.Const(float("-inf"), t))
      lines.append(f"{pad}{{")
      ip = pad + "  "
      lines.append(f"{ip}const {ct} {mnew_v.name} = {max_e};")
      lines.append(f"{ip}const bool parakeet_lse_gt = ({bm_v.name} > {am_v.name});")
      lines.append(f"{ip}const {ct} parakeet_lse_lo = parakeet_lse_gt ? {am_v.name} : {bm_v.name};")
      raw_diff = f"((parakeet_lse_lo - {mnew_v.name}) + ({mnew_v.name} - {mnew_v.name}))"
      if guarded:
        lines.append(f"{ip}const bool parakeet_lse_ext = ({mnew_v.name} == {neginf_e});")
        lines.append(f"{ip}const {ct} {diff_v.name} = parakeet_lse_ext ? {neginf_e} : {raw_diff};")
      else:
        lines.append(f"{ip}const {ct} {diff_v.name} = {raw_diff};")
      lines.append(f"{ip}const {ct} parakeet_lse_e = {exp_e};")
      if unit_rhs:
        comb_e = f"(parakeet_lse_gt ? ({al_v.name} * parakeet_lse_e + {one_e}) : ({al_v.name} + parakeet_lse_e))"
        z_e = f"({al_v.name} * {zero_e})"
      else:
        comb_e = f"(parakeet_lse_gt ? ({al_v.name} * parakeet_lse_e + {bl_v.name}) : ({al_v.name} + {bl_v.name} * parakeet_lse_e))"
        z_e = f"({al_v.name} * {zero_e} + {bl_v.name} * {zero_e})"
      if guarded:
        lines.append(f"{ip}{al_v.name} = parakeet_lse_ext ? {z_e} : {comb_e};")
      else:
        lines.append(f"{ip}{al_v.name} = {comb_e};")
      lines.append(f"{ip}{am_v.name} = {mnew_v.name};")
      lines.append(f"{pad}}}")
      return

  subst: dict[int, ir.Expr] = {f.a.uid: acc_vars[0], f.b.uid: rhs_vars[0]}
  for ci, cy in enumerate(f.carries):
    subst[cy.a.uid] = acc_vars[1 + ci]
    subst[cy.b.uid] = rhs_vars[1 + ci]
  cl = Cloner(subst)
  c_block = cl.block(f.combine)
  out_exprs = [cl.expr(f.combined), *(cl.expr(cy.combined) for cy in f.carries)]
  lines.append(f"{pad}{{")
  inner_pad = pad + "  "
  param_uids = {v.uid for v in (*acc_vars, *rhs_vars)}
  _emit_c_decl_locals_simple(em, c_block, param_uids, lines, inner_pad)
  em.block(c_block, lines, len(inner_pad) // 2)
  if len(acc_vars) > 1:
    tmp_names: list[str] = []
    for si, (av, oe) in enumerate(zip(acc_vars, out_exprs, strict=True)):
      ct = em.ctype(av.type)
      tn = f"parakeet_nxt_{si}"
      ce = oe if oe.type == av.type else ir.Cast(oe, av.type)
      lines.append(f"{inner_pad}const {ct} {tn} = {em.expr(ce)};")
      tmp_names.append(tn)
    for av, tn in zip(acc_vars, tmp_names, strict=True):
      lines.append(f"{inner_pad}{av.name} = {tn};")
  else:
    av = acc_vars[0]
    oe = out_exprs[0]
    ce = oe if oe.type == av.type else ir.Cast(oe, av.type)
    lines.append(f"{inner_pad}{av.name} = {em.expr(ce)};")
  lines.append(f"{pad}}}")


def _emit_c_unravel_coords(
  em: CFamilyEmitter,
  flat_name: str,
  indices: tuple[ir.Var, ...],
  shape: tuple[ir.Expr, ...],
  lines: list[str],
  pad: str,
) -> None:
  """Unravel ``flat_name`` into row-major coordinates ``indices`` over ``shape``."""
  if len(indices) == 1:
    lines.append(f"{pad}const long long {indices[0].name} = {flat_name};")
    return
  dims = [em.expr(d) for d in shape]
  lines.append(f"{pad}long long parakeet_coord = {flat_name};")
  for axis in reversed(range(1, len(indices))):
    stride = f"(({dims[axis]}) > 0 ? ({dims[axis]}) : 1LL)"
    lines.append(f"{pad}const long long {indices[axis].name} = parakeet_coord % {stride};")
    lines.append(f"{pad}parakeet_coord /= {stride};")
  lines.append(f"{pad}const long long {indices[0].name} = parakeet_coord;")


# ---------------------------------------------------------------------------
# Generalized CUDA C++ ColumnReduce kernel
# ---------------------------------------------------------------------------


def generate_column_reduce_cuda_kernel_general(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  column_reduce_geometry,
  emit_decl_locals,
) -> KernelPlan:
  """Generalized CUDA column-reduce kernel supporting primitive associative ops,
  bitwise ops, ``min``/``max``, ``argmin``/``argmax``, and arbitrary ``Fold``+``Carry``
  monoids."""
  plan = loop.column_reduce
  assert plan is not None
  red = plan.reduce
  folds = red.folds
  infos = [analyze_fold_monoid(f, red_indices=red.index, red_shape=red.shape, red_body=red.body) for f in folds]
  has_unseeded = any(not info.has_safe_identity for info in infos)

  cols, threads = column_reduce_geometry(plan)
  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  for v in free:
    em.ctype(v.type.elt if isinstance(v.type, BufType) else v.type)
  for f in folds:
    em.ctype(f.a.type)
    for cy in f.carries:
      em.ctype(cy.a.type)

  params = ["long long parakeet_total", "long long parakeet_csize", *(f"{em.ctype(v.type)} {v.name}" for v in scalars)]
  params += ["int* parakeet_flag", "long long* parakeet_info", *(f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs)]
  col = plan.column_index
  lines = [
    prelude,
    'extern "C" __global__ void parakeet_kernel(' + ",\n    ".join(params) + ") {",
    "  const int tid = threadIdx.x;",
    f"  const long long {col.name} = ((long long)blockIdx.x / {plan.partitions}) * {cols} + tid % {cols};",
    f"  const bool live = {col.name} < {em.expr(plan.columns)};",
  ]

  # Block-uniform empty-reduction check BEFORE any __syncthreads()
  empty_errs = [f.empty for f in folds if f.empty is not None]
  if empty_errs:
    eid = em.error_id(empty_errs[0])
    dims_chk = [em.expr(size) for size in red.shape]
    count_chk = " * ".join(f"(long long)({size})" for size in dims_chk)
    lines.append(f"  if (({count_chk}) <= 0LL) {{")
    lines.append(f"    if (tid == 0 && live) parakeet_fail(parakeet_flag, parakeet_info, {eid}, 0LL, 0LL, 0LL, 0LL);")
    lines.append("    return;")
    lines.append("  }")

  declared = {col.uid}
  emit_decl_locals(em, plan.before, declared, lines, "  ")
  declared |= set(defined_vars(plan.before))

  # State accumulators and shared memory arrays: acc_vars[fi] = [main, *carries]
  acc_vars: list[list[ir.Var]] = []
  sh_names: list[list[str]] = []
  for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
    st_types = [f.a.type, *(cy.a.type for cy in f.carries)]
    f_accs: list[ir.Var] = []
    f_sh: list[str] = []
    for si, st_t in enumerate(st_types):
      ct = em.ctype(st_t)
      av = ir.Var(f"acc_{fi}_{si}", st_t)
      sh = f"partial_{fi}_{si}"
      if info.has_safe_identity:
        init_lit = _c_identity_literal(em, info.primitive_op, st_t)  # type: ignore[arg-type]
      else:
        init_lit = _c_zero_literal(em, st_t)
      lines.append(f"  {ct} {av.name} = {init_lit};")
      lines.append(f"  __shared__ {ct} {sh}[{threads}];")
      f_accs.append(av)
      f_sh.append(sh)
    acc_vars.append(f_accs)
    sh_names.append(f_sh)

  has_checks = any(isinstance(t, ir.Check) for t in (*plan.before, *red.body))
  if has_unseeded:
    lines.append("  int parakeet_has = 0;")
    lines.append(f"  __shared__ int parakeet_sh_has[{threads}];")
  if has_checks:
    lines.extend(
      (
        "  bool parakeet_col_failed = false;",
        "  __shared__ int parakeet_blk_fail;",
        "  if (tid == 0) parakeet_blk_fail = 0;",
        "  __syncthreads();",
      )
    )

  lines.append("  if (live) {")
  prev_goto = getattr(em, "_check_goto", None)
  prev_flag = getattr(em, "_check_fail_flag", None)
  if has_checks:
    em._check_goto = "parakeet_col_fail"
    em._check_fail_flag = "parakeet_col_failed"
  try:
    em.block(plan.before, lines, 2)
    if plan.partitions > 1:
      dims = [em.expr(size) for size in red.shape]
      count = " * ".join(f"({size})" for size in dims)
      group = threads // cols
      lines.append(
        f"    for (long long flat = (blockIdx.x % {plan.partitions}) * {group} + tid / {cols}; "
        f"flat < {count}; flat += {group * plan.partitions}) {{"
      )
      _emit_c_unravel_coords(em, "flat", red.index, red.shape, lines, "      ")
      indent = 3
    else:
      for axis, (index, size) in enumerate(zip(red.index, red.shape, strict=True)):
        inner = axis == len(red.index) - 1
        begin = f"tid / {cols}" if inner else "0"
        step = threads // cols if inner else 1
        pad_l = "  " * (2 + axis)
        lines.append(
          f"{pad_l}for (long long {index.name} = {begin}; {index.name} < {em.expr(size)}; {index.name} += {step}) {{"
        )
      indent = 2 + len(red.index)
    pad = "  " * indent
    emit_decl_locals(em, red.body, declared | {v.uid for v in red.index}, lines, pad)
    em.block(red.body, lines, indent)

    for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
      st_exprs = [f.value, *(cy.value for cy in f.carries)]
      f_accs = acc_vars[fi]
      rhs_vars: list[ir.Var] = []
      for si, (av, se) in enumerate(zip(f_accs, st_exprs, strict=True)):
        ct = em.ctype(av.type)
        rv = ir.Var(f"parakeet_cv_{fi}_{si}", av.type)
        lines.append(f"{pad}const {ct} {rv.name} = ({ct})({em.expr(se)});")
        rhs_vars.append(rv)
      if not has_unseeded or info.has_safe_identity:
        _emit_c_fold_combine(em, f, info, f_accs, rhs_vars, lines, pad)
      else:
        lines.append(f"{pad}if (!parakeet_has) {{")
        for av, rv in zip(f_accs, rhs_vars, strict=True):
          lines.append(f"{pad}  {av.name} = {rv.name};")
        lines.append(f"{pad}}} else {{")
        _emit_c_fold_combine(em, f, info, f_accs, rhs_vars, lines, pad + "  ")
        lines.append(f"{pad}}}")
    if has_unseeded:
      lines.append(f"{pad}parakeet_has = 1;")

    for depth in reversed(range(1, indent)):
      lines.append("  " * depth + "}")
  finally:
    if has_checks:
      em._check_goto = prev_goto
      em._check_fail_flag = prev_flag
  if has_checks:
    lines.append("parakeet_col_fail:;")
    lines.append("  if (parakeet_col_failed) parakeet_blk_fail = 1;")

  for fi, f_accs in enumerate(acc_vars):
    for si, av in enumerate(f_accs):
      lines.append(f"  {sh_names[fi][si]}[tid] = {av.name};")
  if has_unseeded:
    lines.append("  parakeet_sh_has[tid] = parakeet_has;")

  lines.extend(
    (
      "  __syncthreads();",
      "  #pragma unroll",
      f"  for (int delta = {threads // 2}; delta >= {cols}; delta /= 2) {{",
      "    if (tid < delta) {",
    )
  )
  if has_unseeded:
    lines.append("      const int parakeet_ohas = parakeet_sh_has[tid + delta];")
    lines.append("      if (parakeet_ohas) {")
    for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
      f_accs = acc_vars[fi]
      o_vars: list[ir.Var] = []
      for si, av in enumerate(f_accs):
        ct = em.ctype(av.type)
        ov = ir.Var(f"parakeet_co_{fi}_{si}", av.type)
        lines.append(f"        const {ct} {ov.name} = {sh_names[fi][si]}[tid + delta];")
        o_vars.append(ov)
      if info.has_safe_identity:
        _emit_c_fold_combine(em, f, info, f_accs, o_vars, lines, "        ")
      else:
        lines.append("        if (!parakeet_has) {")
        for av, ov in zip(f_accs, o_vars, strict=True):
          lines.append(f"          {av.name} = {ov.name};")
        lines.append("        } else {")
        _emit_c_fold_combine(em, f, info, f_accs, o_vars, lines, "          ", index_tiebreak=True)
        lines.append("        }")
      for si, av in enumerate(f_accs):
        lines.append(f"        {sh_names[fi][si]}[tid] = {av.name};")
    lines.append("        parakeet_has = 1;")
    lines.append("        parakeet_sh_has[tid] = 1;")
    lines.append("      }")
  else:
    for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
      f_accs = acc_vars[fi]
      o_vars = []
      for si, av in enumerate(f_accs):
        ct = em.ctype(av.type)
        ov = ir.Var(f"parakeet_co_{fi}_{si}", av.type)
        lines.append(f"      const {ct} {ov.name} = {sh_names[fi][si]}[tid + delta];")
        o_vars.append(ov)
      _emit_c_fold_combine(em, f, info, f_accs, o_vars, lines, "      ")
      for si, av in enumerate(f_accs):
        lines.append(f"      {sh_names[fi][si]}[tid] = {av.name};")
  epilogue_cond = f"tid < {cols} && live && !parakeet_blk_fail" if has_checks else f"tid < {cols} && live"
  lines.extend(("    }", "    __syncthreads();", "  }", f"  if ({epilogue_cond}) {{"))

  for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
    f_accs = acc_vars[fi]
    if f.init is not None and not _is_trivial_init(f, info):
      init_vars: list[ir.Var] = []
      iv0 = ir.Var(f"parakeet_ci_{fi}_0", f.a.type)
      lines.append(f"    {em.ctype(f.a.type)} {iv0.name} = ({em.ctype(f.a.type)})({em.expr(f.init)});")
      init_vars.append(iv0)
      for ci, cy in enumerate(f.carries):
        ivc = ir.Var(f"parakeet_ci_{fi}_{1 + ci}", cy.a.type)
        ci_lit = em.expr(cy.init) if cy.init is not None else _c_zero_literal(em, cy.a.type)
        lines.append(f"    {em.ctype(cy.a.type)} {ivc.name} = ({em.ctype(cy.a.type)})({ci_lit});")
        init_vars.append(ivc)
      if has_unseeded:
        lines.append("    if (parakeet_has) {")
        _emit_c_fold_combine(em, f, info, init_vars, f_accs, lines, "      ")
        lines.append("    }")
      else:
        _emit_c_fold_combine(em, f, info, init_vars, f_accs, lines, "    ")
      for av, iv in zip(f_accs, init_vars, strict=True):
        lines.append(f"    {av.name} = {iv.name};")
    lines.append(f"    const {em.ctype(f.result.type)} {f.result.name} = ({em.ctype(f.result.type)}){f_accs[0].name};")
    declared.add(f.result.uid)
    for ci, cy in enumerate(f.carries):
      ct = em.ctype(cy.result.type)
      lines.append(f"    const {ct} {cy.result.name} = ({ct}){f_accs[1 + ci].name};")
      declared.add(cy.result.uid)

  emit_decl_locals(em, plan.after, declared, lines, "    ")
  epilogue = (
    [replace(t, atomic="add") if isinstance(t, ir.Store) else t for t in plan.after]
    if plan.partitions > 1
    else plan.after
  )
  em.block(epilogue, lines, 2)
  lines.extend(("  }", "}"))
  dim = ("c", int(plan.columns.value)) if isinstance(plan.columns, ir.Const) else ("v", plan.columns.name)
  meta = {
    "bm": 1,
    "bn": cols,
    "bk": threads // cols,
    "tm": 1,
    "tn": 1,
    "threads": threads,
    "shape": [("c", plan.partitions), dim],
    "column_reduce": True,
  }
  written = {s.buf.uid for s in (*red.body, *plan.after) if isinstance(s, ir.Store)}
  return KernelPlan(loop, "\n".join(lines), scalars, bufs, em.errors, written, extra={"tiled": meta})


# ---------------------------------------------------------------------------
# Generalized CUDA C++ WarpRowReduce kernel
# ---------------------------------------------------------------------------


def generate_warp_reduce_cuda_kernel_general(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  emit_decl_locals,
) -> KernelPlan | None:
  """Generate a CUDA 1-warp-per-row coalesced row-pipeline kernel supporting
  arbitrary associative ``Fold``+``Carry`` monoids and flattened multi-axis
  inner reductions."""
  plan = loop.warp_reduce
  if plan is None or not plan.stages:
    return None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]

  for v in free:
    em.ctype(v.type.elt if isinstance(v.type, BufType) else v.type)
  for e in (*plan.shape, plan.k_dim):
    for x in ir.walk_expr(e):
      if isinstance(x.type, ScalarType):
        em.ctype(x.type)
  for st in plan.stages:
    for f in st.reduce.folds:
      em.ctype(f.a.type)
      for cy in f.carries:
        em.ctype(cy.a.type)

  lines: list[str] = [prelude]
  params = ["long long parakeet_total", "long long parakeet_csize"]
  params += [f"{em.ctype(v.type)} {v.name}" for v in scalars]
  params += ["int* parakeet_flag", "long long* parakeet_info"]
  params += [f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs]
  lines.append('extern "C" __global__ void parakeet_kernel(' + ",\n    ".join(params) + ") {")
  lines.append("  const long long parakeet_blk = (long long)blockIdx.x;")
  lines.append("  const long long parakeet_tid = (long long)threadIdx.x;")
  lines.append("  const long long parakeet_wid = parakeet_tid >> 5;")
  lines.append("  const int parakeet_lane = (int)(parakeet_tid & 31LL);")

  n_div_8 = False
  k_nonempty = False
  k_unroll_iters = 0
  if plan.dim_hints is not None:
    nh, kh = plan.dim_hints
    n_div_8 = nh.divisible_by(8)
    k_nonempty = kh.lo >= 1
    if kh.exact is not None and 32 <= kh.exact <= 256 and kh.exact % 32 == 0:
      k_unroll_iters = kh.exact // 32

  lines.append(f"  const long long parakeet_N = (long long)({em.expr(plan.shape[-1])});")
  lines.append("  const long long parakeet_nb_n = (parakeet_N + 7LL) / 8LL;")
  lines.append("  const long long parakeet_blk_n = parakeet_blk % parakeet_nb_n;")
  lines.append(f"  const long long {plan.index[-1].name} = parakeet_blk_n * 8LL + parakeet_wid;")
  if not n_div_8:
    lines.append(f"  if ({plan.index[-1].name} >= parakeet_N) return;")

  if len(plan.shape) >= 2:
    lines.append("  long long parakeet_rem = parakeet_blk / parakeet_nb_n;")
    for ax in range(len(plan.shape) - 2, 0, -1):
      d_e = em.expr(plan.shape[ax])
      iv = plan.index[ax]
      lines.append(f"  const long long {iv.name} = parakeet_rem % (long long)({d_e});")
      lines.append(f"  parakeet_rem = parakeet_rem / (long long)({d_e});")
    lines.append(f"  const long long {plan.index[0].name} = parakeet_rem;")

  declared_uids: set[int] = {v.uid for v in plan.index}
  written: set[int] = set()

  # CRITICAL (v1.41.1): emit stage-0 prelude BEFORE evaluating parakeet_K and empty-reduction check!
  if plan.stages and plan.stages[0].before:
    emit_decl_locals(em, plan.stages[0].before, declared_uids, lines, "  ")
    em.block(plan.stages[0].before, lines, 1)
    declared_uids |= set(defined_vars(plan.stages[0].before))

  lines.append(f"  const long long parakeet_K = (long long)({em.expr(plan.k_dim)});")

  empty_errs = [f.empty for st in plan.stages for f in st.reduce.folds if f.empty is not None]
  if empty_errs and not k_nonempty:
    eid = em.error_id(empty_errs[0])
    lines.append("  if (parakeet_K <= 0LL) {")
    lines.append(f"    if (parakeet_lane == 0) parakeet_fail(parakeet_flag, parakeet_info, {eid}, 0LL, 0LL, 0LL, 0LL);")
    lines.append("    return;")
    lines.append("  }")

  for si, stage in enumerate(plan.stages):
    red = stage.reduce
    folds = red.folds
    infos = [analyze_fold_monoid(f, red_indices=red.index, red_shape=red.shape, red_body=red.body) for f in folds]
    is_ordered = any(not info.commutative and not info.is_witnessed_arg for info in infos)
    has_unseeded = is_ordered or any(not info.has_safe_identity for info in infos)
    multi_axis = len(red.index) > 1

    if si > 0 and stage.before:
      emit_decl_locals(em, stage.before, declared_uids, lines, "  ")
      em.block(stage.before, lines, 1)
      declared_uids |= set(defined_vars(stage.before))

    acc_vars: list[list[ir.Var]] = []
    for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
      st_types = [f.a.type, *(cy.a.type for cy in f.carries)]
      f_accs: list[ir.Var] = []
      for ci, st_t in enumerate(st_types):
        ct = em.ctype(st_t)
        av = ir.Var(f"parakeet_acc_{si}_{fi}_{ci}", st_t)
        if info.has_safe_identity:
          init_lit = _c_identity_literal(em, info.primitive_op, st_t)  # type: ignore[arg-type]
        else:
          init_lit = _c_zero_literal(em, st_t)
        lines.append(f"  {ct} {av.name} = {init_lit};")
        f_accs.append(av)
      acc_vars.append(f_accs)

    has_name = f"parakeet_has_{si}"
    if has_unseeded:
      lines.append(f"  int {has_name} = 0;")

    # Inner reduction loop (coalesced stride-32 for commutative/argmin/argmax, contiguous chunks for ordered).
    # For the standard coalesced unseeded 1-D path, peel element `lane` so the hot loop runs
    # without an `if (!has_0)` branch on every element.
    peel_first = not is_ordered and not multi_axis and k_unroll_iters == 0 and has_unseeded
    unit_rhs_flags = [
      len(f.carries) == 1
      and isinstance(f.carries[0].value, ir.Const)
      and not isinstance(f.carries[0].value.value, bool)
      and float(f.carries[0].value.value) == 1.0
      for f in folds
    ]
    if peel_first:
      k_var = red.index[0]
      lines.append("  if ((long long)parakeet_lane < parakeet_K) {")
      lines.append(f"    const long long {k_var.name} = (long long)parakeet_lane;")
      emit_decl_locals(em, red.body, declared_uids | {v.uid for v in red.index}, lines, "    ")
      em.block(red.body, lines, 2)
      for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
        f_accs = acc_vars[fi]
        st_exprs = [f.value, *(cy.value for cy in f.carries)]
        rhs_vars: list[ir.Var] = []
        for ci, (av, se) in enumerate(zip(f_accs, st_exprs, strict=True)):
          ct = em.ctype(av.type)
          rv = ir.Var(f"parakeet_val0_{si}_{fi}_{ci}", av.type)
          lines.append(f"    const {ct} {rv.name} = ({ct})({em.expr(se)});")
          rhs_vars.append(rv)
        if info.has_safe_identity:
          _emit_c_fold_combine(em, f, info, f_accs, rhs_vars, lines, "    ", unit_rhs=unit_rhs_flags[fi])
        else:
          for av, rv in zip(f_accs, rhs_vars, strict=True):
            lines.append(f"    {av.name} = {rv.name};")
      lines.append(f"    {has_name} = 1;")
      lines.append("  }")
      has_inner_loop = any(isinstance(st, ir.ForRange) for st in ir.walk_stmts(red.body))
      if not has_inner_loop:
        lines.append("  #pragma unroll 4")
      lines.append(
        f"  for (long long {k_var.name} = (long long)parakeet_lane + 32LL; {k_var.name} < parakeet_K; {k_var.name} += 32LL) {{"
      )
      emit_decl_locals(em, red.body, declared_uids | {v.uid for v in red.index}, lines, "    ")
      em.block(red.body, lines, 2)
      for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
        f_accs = acc_vars[fi]
        st_exprs = [f.value, *(cy.value for cy in f.carries)]
        rhs_vars = []
        for ci, (av, se) in enumerate(zip(f_accs, st_exprs, strict=True)):
          ct = em.ctype(av.type)
          rv = ir.Var(f"parakeet_val_{si}_{fi}_{ci}", av.type)
          lines.append(f"    const {ct} {rv.name} = ({ct})({em.expr(se)});")
          rhs_vars.append(rv)
        _emit_c_fold_combine(em, f, info, f_accs, rhs_vars, lines, "    ", unit_rhs=unit_rhs_flags[fi])
      lines.append("  }")
    else:
      if is_ordered:
        lines.append(f"  const long long parakeet_ch_{si} = (parakeet_K + 31LL) / 32LL;")
        lines.append(f"  const long long parakeet_ks_{si} = (long long)parakeet_lane * parakeet_ch_{si};")
        lines.append(
          f"  const long long parakeet_ke_{si} = (parakeet_ks_{si} + parakeet_ch_{si}) < parakeet_K ? (parakeet_ks_{si} + parakeet_ch_{si}) : parakeet_K;"
        )
        if multi_axis:
          lines.append(
            f"  for (long long parakeet_flat = parakeet_ks_{si}; parakeet_flat < parakeet_ke_{si}; ++parakeet_flat) {{"
          )
          _emit_c_unravel_coords(em, "parakeet_flat", red.index, red.shape, lines, "    ")
        else:
          k_var = red.index[0]
          lines.append(
            f"  for (long long {k_var.name} = parakeet_ks_{si}; {k_var.name} < parakeet_ke_{si}; ++{k_var.name}) {{"
          )
      elif not multi_axis and k_unroll_iters > 0:
        k_var = red.index[0]
        if not any(isinstance(st, ir.ForRange) for st in ir.walk_stmts(red.body)):
          lines.append("  #pragma unroll")
        lines.append(f"  for (int parakeet_ki = 0; parakeet_ki < {k_unroll_iters}; ++parakeet_ki) {{")
        lines.append(f"    const long long {k_var.name} = (long long)parakeet_ki * 32LL + (long long)parakeet_lane;")
      elif multi_axis:
        lines.append(
          "  for (long long parakeet_flat = (long long)parakeet_lane; parakeet_flat < parakeet_K; parakeet_flat += 32LL) {"
        )
        _emit_c_unravel_coords(em, "parakeet_flat", red.index, red.shape, lines, "    ")
      else:
        k_var = red.index[0]
        lines.append(
          f"  for (long long {k_var.name} = (long long)parakeet_lane; {k_var.name} < parakeet_K; {k_var.name} += 32LL) {{"
        )

      emit_decl_locals(em, red.body, declared_uids | {v.uid for v in red.index}, lines, "    ")
      em.block(red.body, lines, 2)
      for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
        f_accs = acc_vars[fi]
        st_exprs = [f.value, *(cy.value for cy in f.carries)]
        rhs_vars = []
        for ci, (av, se) in enumerate(zip(f_accs, st_exprs, strict=True)):
          ct = em.ctype(av.type)
          rv = ir.Var(f"parakeet_val_{si}_{fi}_{ci}", av.type)
          lines.append(f"    const {ct} {rv.name} = ({ct})({em.expr(se)});")
          rhs_vars.append(rv)
        if not has_unseeded or info.has_safe_identity:
          _emit_c_fold_combine(em, f, info, f_accs, rhs_vars, lines, "    ", unit_rhs=unit_rhs_flags[fi])
        else:
          lines.append(f"    if (!{has_name}) {{")
          for av, rv in zip(f_accs, rhs_vars, strict=True):
            lines.append(f"      {av.name} = {rv.name};")
          lines.append("    } else {")
          _emit_c_fold_combine(em, f, info, f_accs, rhs_vars, lines, "      ", unit_rhs=unit_rhs_flags[fi])
          lines.append("    }")
      if has_unseeded:
        lines.append(f"    {has_name} = 1;")
      lines.append("  }")

    # 5-step warp shuffle reduction (all shfl_down execute warp-uniformly outside branches!)
    lines.append("  #pragma unroll")
    if is_ordered:
      lines.append("  for (int parakeet_off = 1; parakeet_off < 32; parakeet_off <<= 1) {")
    else:
      lines.append("  for (int parakeet_off = 16; parakeet_off > 0; parakeet_off >>= 1) {")
    if has_unseeded:
      lines.append(f"    const int parakeet_ohas_raw = parakeet_shfl_down({has_name}, parakeet_off);")
      lines.append("    const int parakeet_ohas = (parakeet_lane + parakeet_off < 32) ? parakeet_ohas_raw : 0;")
    shfl_vars: list[list[ir.Var]] = []
    for fi, f_accs in enumerate(acc_vars):
      f_ov: list[ir.Var] = []
      for ci, av in enumerate(f_accs):
        ct = em.ctype(av.type)
        ov = ir.Var(f"parakeet_o_{si}_{fi}_{ci}", av.type)
        if av.type.name == "bool":
          lines.append(f"    const {ct} {ov.name} = (parakeet_shfl_down((int)({av.name}), parakeet_off) != 0);")
        else:
          lines.append(f"    const {ct} {ov.name} = parakeet_shfl_down({av.name}, parakeet_off);")
        f_ov.append(ov)
      shfl_vars.append(f_ov)
    if has_unseeded:
      lines.append("    if (parakeet_ohas) {")
      for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
        f_accs = acc_vars[fi]
        f_ov = shfl_vars[fi]
        if info.has_safe_identity:
          _emit_c_fold_combine(em, f, info, f_accs, f_ov, lines, "      ")
        else:
          lines.append(f"      if (!{has_name}) {{")
          for av, ov in zip(f_accs, f_ov, strict=True):
            lines.append(f"        {av.name} = {ov.name};")
          lines.append("      } else {")
          _emit_c_fold_combine(em, f, info, f_accs, f_ov, lines, "        ", index_tiebreak=not is_ordered)
          lines.append("      }")
      lines.append(f"      {has_name} = 1;")
      lines.append("    }")
    else:
      for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
        _emit_c_fold_combine(em, f, info, acc_vars[fi], shfl_vars[fi], lines, "    ")
    lines.append("  }")

    # Declare broadcast vars at warp scope
    bcast_uids = {bv.uid for bv in stage.broadcast_vars}
    for bv in stage.broadcast_vars:
      if bv.uid not in declared_uids:
        ct = em.ctype(bv.type)
        lines.append(f"  {ct} {bv.name} = {_c_zero_literal(em, bv.type)};")
        declared_uids.add(bv.uid)

    # Lane 0 applies any non-identity init and runs stage.after
    lines.append("  if (parakeet_lane == 0) {")
    fold_res_uids: set[int] = set()
    for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
      f_accs = acc_vars[fi]
      if f.init is not None and not _is_trivial_init(f, info):
        init_vars: list[ir.Var] = []
        iv0 = ir.Var(f"parakeet_init_{si}_{fi}_0", f.a.type)
        lines.append(f"    {em.ctype(f.a.type)} {iv0.name} = ({em.ctype(f.a.type)})({em.expr(f.init)});")
        init_vars.append(iv0)
        for ci, cy in enumerate(f.carries):
          ivc = ir.Var(f"parakeet_init_{si}_{fi}_{1 + ci}", cy.a.type)
          ci_lit = em.expr(cy.init) if cy.init is not None else _c_zero_literal(em, cy.a.type)
          lines.append(f"    {em.ctype(cy.a.type)} {ivc.name} = ({em.ctype(cy.a.type)})({ci_lit});")
          init_vars.append(ivc)
        if has_unseeded:
          lines.append(f"    if ({has_name}) {{")
          _emit_c_fold_combine(em, f, info, init_vars, f_accs, lines, "      ")
          lines.append("    }")
        else:
          _emit_c_fold_combine(em, f, info, init_vars, f_accs, lines, "    ")
        for av, iv in zip(f_accs, init_vars, strict=True):
          lines.append(f"    {av.name} = {iv.name};")

      res_vars = [f.result, *(cy.result for cy in f.carries)]
      for rv, av in zip(res_vars, f_accs, strict=True):
        ct = em.ctype(rv.type)
        if rv.uid in bcast_uids:
          lines.append(f"    {rv.name} = ({ct}){av.name};")
        else:
          lines.append(f"    const {ct} {rv.name} = ({ct}){av.name};")
        fold_res_uids.add(rv.uid)

    emit_decl_locals(em, stage.after, declared_uids | fold_res_uids, lines, "    ")
    em.block(stage.after, lines, 2)
    lines.append("  }")
    for bv in stage.broadcast_vars:
      if bv.type.name == "bool":
        lines.append(f"  {bv.name} = (parakeet_shfl_bcast((int)({bv.name}), 0) != 0);")
      else:
        lines.append(f"  {bv.name} = parakeet_shfl_bcast({bv.name}, 0);")
    written |= {s.buf.uid for s in ir.walk_stmts(stage.after) if isinstance(s, ir.Store)}

  # Optional trailing coalesced row epilogue over parakeet_K (1-D or multi-axis)
  if plan.epilogue is not None:
    ep = plan.epilogue
    ep_body = [t for t in ep.body if not (isinstance(t, ir.ReleaseScope) and t.scope is ep.scope)]
    if len(ep.index) > 1:
      lines.append(
        "  for (long long parakeet_flat = (long long)parakeet_lane; parakeet_flat < parakeet_K; parakeet_flat += 32LL) {"
      )
      _emit_c_unravel_coords(em, "parakeet_flat", ep.index, ep.shape, lines, "    ")
    elif k_unroll_iters > 0:
      ep_k = ep.index[0]
      lines.append("  #pragma unroll")
      lines.append(f"  for (int parakeet_ki = 0; parakeet_ki < {k_unroll_iters}; ++parakeet_ki) {{")
      lines.append(f"    const long long {ep_k.name} = (long long)parakeet_ki * 32LL + (long long)parakeet_lane;")
    else:
      ep_k = ep.index[0]
      lines.append(
        f"  for (long long {ep_k.name} = (long long)parakeet_lane; {ep_k.name} < parakeet_K; {ep_k.name} += 32LL) {{"
      )
    emit_decl_locals(em, ep_body, declared_uids | {v.uid for v in ep.index}, lines, "    ")
    em.block(ep_body, lines, 2)
    lines.append("  }")
    written |= {s.buf.uid for s in ir.walk_stmts(ep_body) if isinstance(s, ir.Store)}

  lines.append("}")

  raw_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in plan.shape]
  shape_meta = [("c", 1), raw_meta[0]] if len(raw_meta) == 1 else raw_meta
  tiled_info: dict = {
    "bm": 1,
    "bn": 8,
    "bk": 32,
    "tm": 1,
    "tn": 1,
    "threads": 256,
    "warp_reduce": True,
    "shape": shape_meta,
  }
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": tiled_info},
  )


# ---------------------------------------------------------------------------
# Metal simdgroup row-pipeline emitter (simd_shuffle_down / simd_broadcast)
# ---------------------------------------------------------------------------


def generate_warp_reduce_metal_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  *,
  max_buffers: int = 28,
) -> KernelPlan | None:
  """Generate a Metal Shading Language 1-simdgroup-per-row (32-lane) coalesced
  row-pipeline kernel using ``simd_shuffle_down`` and ``simd_broadcast``."""
  plan = loop.warp_reduce
  if plan is None or not plan.stages:
    return None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  if len(bufs) > max_buffers:
    return None

  for v in free:
    t = v.type.elt if isinstance(v.type, BufType) else v.type
    if t.name == "float64":
      return None
    em.ctype(t)
  for st in plan.stages:
    for f in st.reduce.folds:
      for t in (f.a.type, *(cy.a.type for cy in f.carries)):
        if t.name == "float64":
          return None
        em.ctype(t)

  scalars = sorted(scalars, key=lambda v: -v.type.itemsize)
  lines: list[str] = [prelude, "struct parakeet_args {", "  long total;", "  long csize;"]
  for v in scalars:
    lines.append(f"  {em.ctype(v.type)} {v.name};")
  lines.append("};")
  params = [
    "constant parakeet_args& parakeet_a [[buffer(0)]]",
    "device atomic_int* parakeet_flag [[buffer(1)]]",
    "device long* parakeet_info [[buffer(2)]]",
  ]
  for k, v in enumerate(bufs):
    params.append(f"device {em.ctype(v.type.elt)}* {v.name}_d [[buffer({k + 3})]]")
  params.extend(
    (
      "uint3 parakeet_tgp [[threadgroup_position_in_grid]]",
      "uint parakeet_lane [[thread_index_in_simdgroup]]",
      "uint parakeet_wid [[simdgroup_index_in_threadgroup]]",
    )
  )
  lines.append("kernel void parakeet_kernel(" + ",\n    ".join(params) + ") {")
  for v in scalars:
    lines.append(f"  const {em.ctype(v.type)} {v.name} = parakeet_a.{v.name};")
  lines.append("  const long parakeet_blk = (long)parakeet_tgp.x;")
  lines.append(f"  const long parakeet_N = (long)({em.expr(plan.shape[-1])});")
  lines.append("  const long parakeet_nb_n = (parakeet_N + 7L) / 8L;")
  lines.append("  const long parakeet_blk_n = parakeet_blk % parakeet_nb_n;")
  lines.append(f"  const long {plan.index[-1].name} = parakeet_blk_n * 8L + (long)parakeet_wid;")
  lines.append(f"  if ({plan.index[-1].name} >= parakeet_N) return;")

  if len(plan.shape) >= 2:
    lines.append("  long parakeet_rem = parakeet_blk / parakeet_nb_n;")
    for ax in range(len(plan.shape) - 2, 0, -1):
      d_e = em.expr(plan.shape[ax])
      iv = plan.index[ax]
      lines.append(f"  const long {iv.name} = parakeet_rem % (long)({d_e});")
      lines.append(f"  parakeet_rem = parakeet_rem / (long)({d_e});")
    lines.append(f"  const long {plan.index[0].name} = parakeet_rem;")

  declared_uids: set[int] = {v.uid for v in plan.index}
  written: set[int] = set()

  if plan.stages and plan.stages[0].before:
    _emit_c_decl_locals_simple(em, plan.stages[0].before, declared_uids, lines, "  ")
    em.block(plan.stages[0].before, lines, 1)
    declared_uids |= set(defined_vars(plan.stages[0].before))

  lines.append(f"  const long parakeet_K = (long)({em.expr(plan.k_dim)});")
  empty_errs = [f.empty for st in plan.stages for f in st.reduce.folds if f.empty is not None]
  if empty_errs:
    eid = em.error_id(empty_errs[0])
    lines.append("  if (parakeet_K <= 0L) {")
    lines.append(f"    if (parakeet_lane == 0u) parakeet_fail(parakeet_flag, parakeet_info, {eid}, 0L, 0L, 0L, 0L);")
    lines.append("    return;")
    lines.append("  }")

  for si, stage in enumerate(plan.stages):
    red = stage.reduce
    folds = red.folds
    infos = [analyze_fold_monoid(f, red_indices=red.index, red_shape=red.shape, red_body=red.body) for f in folds]
    is_ordered = any(not info.commutative and not info.is_witnessed_arg for info in infos)
    has_unseeded = is_ordered or any(not info.has_safe_identity for info in infos)
    multi_axis = len(red.index) > 1

    if si > 0 and stage.before:
      _emit_c_decl_locals_simple(em, stage.before, declared_uids, lines, "  ")
      em.block(stage.before, lines, 1)
      declared_uids |= set(defined_vars(stage.before))

    acc_vars: list[list[ir.Var]] = []
    for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
      st_types = [f.a.type, *(cy.a.type for cy in f.carries)]
      f_accs: list[ir.Var] = []
      for ci, st_t in enumerate(st_types):
        ct = em.ctype(st_t)
        av = ir.Var(f"parakeet_acc_{si}_{fi}_{ci}", st_t)
        init_lit = (
          _c_identity_literal(em, info.primitive_op, st_t)  # type: ignore[arg-type]
          if info.has_safe_identity
          else _c_zero_literal(em, st_t)
        )
        lines.append(f"  {ct} {av.name} = {init_lit};")
        f_accs.append(av)
      acc_vars.append(f_accs)

    has_name = f"parakeet_has_{si}"
    if has_unseeded:
      lines.append(f"  int {has_name} = 0;")

    if is_ordered:
      lines.append(f"  const long parakeet_ch_{si} = (parakeet_K + 31L) / 32L;")
      lines.append(f"  const long parakeet_ks_{si} = (long)parakeet_lane * parakeet_ch_{si};")
      lines.append(
        f"  const long parakeet_ke_{si} = (parakeet_ks_{si} + parakeet_ch_{si}) < parakeet_K ? (parakeet_ks_{si} + parakeet_ch_{si}) : parakeet_K;"
      )
      if multi_axis:
        lines.append(
          f"  for (long parakeet_flat = parakeet_ks_{si}; parakeet_flat < parakeet_ke_{si}; ++parakeet_flat) {{"
        )
        _emit_c_unravel_coords(em, "parakeet_flat", red.index, red.shape, lines, "    ")
      else:
        lines.append(
          f"  for (long {red.index[0].name} = parakeet_ks_{si}; {red.index[0].name} < parakeet_ke_{si}; ++{red.index[0].name}) {{"
        )
    elif multi_axis:
      lines.append(
        "  for (long parakeet_flat = (long)parakeet_lane; parakeet_flat < parakeet_K; parakeet_flat += 32L) {"
      )
      _emit_c_unravel_coords(em, "parakeet_flat", red.index, red.shape, lines, "    ")
    else:
      k_var = red.index[0]
      lines.append(
        f"  for (long {k_var.name} = (long)parakeet_lane; {k_var.name} < parakeet_K; {k_var.name} += 32L) {{"
      )

    _emit_c_decl_locals_simple(em, red.body, declared_uids | {v.uid for v in red.index}, lines, "    ")
    em.block(red.body, lines, 2)
    for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
      f_accs = acc_vars[fi]
      st_exprs = [f.value, *(cy.value for cy in f.carries)]
      rhs_vars: list[ir.Var] = []
      for ci, (av, se) in enumerate(zip(f_accs, st_exprs, strict=True)):
        ct = em.ctype(av.type)
        rv = ir.Var(f"parakeet_val_{si}_{fi}_{ci}", av.type)
        lines.append(f"    const {ct} {rv.name} = ({ct})({em.expr(se)});")
        rhs_vars.append(rv)
      if not has_unseeded or info.has_safe_identity:
        _emit_c_fold_combine(em, f, info, f_accs, rhs_vars, lines, "    ")
      else:
        lines.append(f"    if (!{has_name}) {{")
        for av, rv in zip(f_accs, rhs_vars, strict=True):
          lines.append(f"      {av.name} = {rv.name};")
        lines.append("    } else {")
        _emit_c_fold_combine(em, f, info, f_accs, rhs_vars, lines, "      ")
        lines.append("    }")
    if has_unseeded:
      lines.append(f"    {has_name} = 1;")
    lines.append("  }")

    if is_ordered:
      lines.append("  for (ushort parakeet_off = 1; parakeet_off < 32; parakeet_off <<= 1) {")
    else:
      lines.append("  for (ushort parakeet_off = 16; parakeet_off > 0; parakeet_off >>= 1) {")
    if has_unseeded:
      lines.append(f"    const int parakeet_ohas_raw = simd_shuffle_down({has_name}, parakeet_off);")
      lines.append("    const int parakeet_ohas = (parakeet_lane + parakeet_off < 32u) ? parakeet_ohas_raw : 0;")
    shfl_vars: list[list[ir.Var]] = []
    for fi, f_accs in enumerate(acc_vars):
      f_ov: list[ir.Var] = []
      for ci, av in enumerate(f_accs):
        ct = em.ctype(av.type)
        ov = ir.Var(f"parakeet_o_{si}_{fi}_{ci}", av.type)
        if av.type.name == "bool":
          lines.append(f"    const {ct} {ov.name} = (simd_shuffle_down((int)({av.name}), parakeet_off) != 0);")
        else:
          lines.append(f"    const {ct} {ov.name} = simd_shuffle_down({av.name}, parakeet_off);")
        f_ov.append(ov)
      shfl_vars.append(f_ov)
    if has_unseeded:
      lines.append("    if (parakeet_ohas) {")
      for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
        f_accs = acc_vars[fi]
        f_ov = shfl_vars[fi]
        if info.has_safe_identity:
          _emit_c_fold_combine(em, f, info, f_accs, f_ov, lines, "      ")
        else:
          lines.append(f"      if (!{has_name}) {{")
          for av, ov in zip(f_accs, f_ov, strict=True):
            lines.append(f"        {av.name} = {ov.name};")
          lines.append("      } else {")
          _emit_c_fold_combine(em, f, info, f_accs, f_ov, lines, "        ", index_tiebreak=not is_ordered)
          lines.append("      }")
      lines.append(f"      {has_name} = 1;")
      lines.append("    }")
    else:
      for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
        _emit_c_fold_combine(em, f, info, acc_vars[fi], shfl_vars[fi], lines, "    ")
    lines.append("  }")

    bcast_uids = {bv.uid for bv in stage.broadcast_vars}
    for bv in stage.broadcast_vars:
      if bv.uid not in declared_uids:
        ct = em.ctype(bv.type)
        lines.append(f"  {ct} {bv.name} = {_c_zero_literal(em, bv.type)};")
        declared_uids.add(bv.uid)

    lines.append("  if (parakeet_lane == 0u) {")
    fold_res_uids: set[int] = set()
    for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
      f_accs = acc_vars[fi]
      if f.init is not None and not _is_trivial_init(f, info):
        init_vars: list[ir.Var] = []
        iv0 = ir.Var(f"parakeet_init_{si}_{fi}_0", f.a.type)
        lines.append(f"    {em.ctype(f.a.type)} {iv0.name} = ({em.ctype(f.a.type)})({em.expr(f.init)});")
        init_vars.append(iv0)
        for ci, cy in enumerate(f.carries):
          ivc = ir.Var(f"parakeet_init_{si}_{fi}_{1 + ci}", cy.a.type)
          ci_lit = em.expr(cy.init) if cy.init is not None else _c_zero_literal(em, cy.a.type)
          lines.append(f"    {em.ctype(cy.a.type)} {ivc.name} = ({em.ctype(cy.a.type)})({ci_lit});")
          init_vars.append(ivc)
        if has_unseeded:
          lines.append(f"    if ({has_name}) {{")
          _emit_c_fold_combine(em, f, info, init_vars, f_accs, lines, "      ")
          lines.append("    }")
        else:
          _emit_c_fold_combine(em, f, info, init_vars, f_accs, lines, "    ")
        for av, iv in zip(f_accs, init_vars, strict=True):
          lines.append(f"    {av.name} = {iv.name};")
      res_vars = [f.result, *(cy.result for cy in f.carries)]
      for rv, av in zip(res_vars, f_accs, strict=True):
        ct = em.ctype(rv.type)
        if rv.uid in bcast_uids:
          lines.append(f"    {rv.name} = ({ct}){av.name};")
        else:
          lines.append(f"    const {ct} {rv.name} = ({ct}){av.name};")
        fold_res_uids.add(rv.uid)
    _emit_c_decl_locals_simple(em, stage.after, declared_uids | fold_res_uids, lines, "    ")
    em.block(stage.after, lines, 2)
    lines.append("  }")
    for bv in stage.broadcast_vars:
      if bv.type.name == "bool":
        lines.append(f"  {bv.name} = (simd_broadcast((int)({bv.name}), 0u) != 0);")
      else:
        lines.append(f"  {bv.name} = simd_broadcast({bv.name}, 0u);")
    written |= {s.buf.uid for s in ir.walk_stmts(stage.after) if isinstance(s, ir.Store)}

  if plan.epilogue is not None:
    ep = plan.epilogue
    ep_body = [t for t in ep.body if not (isinstance(t, ir.ReleaseScope) and t.scope is ep.scope)]
    if len(ep.index) > 1:
      lines.append(
        "  for (long parakeet_flat = (long)parakeet_lane; parakeet_flat < parakeet_K; parakeet_flat += 32L) {"
      )
      _emit_c_unravel_coords(em, "parakeet_flat", ep.index, ep.shape, lines, "    ")
    else:
      ep_k = ep.index[0]
      lines.append(f"  for (long {ep_k.name} = (long)parakeet_lane; {ep_k.name} < parakeet_K; {ep_k.name} += 32L) {{")
    _emit_c_decl_locals_simple(em, ep_body, declared_uids | {v.uid for v in ep.index}, lines, "    ")
    em.block(ep_body, lines, 2)
    lines.append("  }")
    written |= {s.buf.uid for s in ir.walk_stmts(ep_body) if isinstance(s, ir.Store)}

  lines.append("}")
  raw_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in plan.shape]
  shape_meta = [("c", 1), raw_meta[0]] if len(raw_meta) == 1 else raw_meta
  tiled_info: dict = {
    "bm": 1,
    "bn": 8,
    "bk": 32,
    "tm": 1,
    "tn": 1,
    "threads": 256,
    "warp_reduce": True,
    "shape": shape_meta,
  }
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": tiled_info},
  )


def _extract_linear_col_index(
  idx: ir.Expr, col_uid: int, row_defined: set[int]
) -> tuple[ir.Expr, ir.Expr, ir.Expr | None] | None:
  """Match ``base + dest_row * stride + col_var`` (commutatively).

  Returns ``(dest_row, stride, base_off_or_None)`` when ``dest_row``, ``stride``,
  and ``base_off`` do not reference ``col_uid``.
  """

  def _uses(e: ir.Expr, uid: int) -> bool:
    return any(isinstance(x, ir.Var) and x.uid == uid for x in ir.walk_expr(e))

  # Flatten additive terms
  terms: list[ir.Expr] = []

  def _collect(e: ir.Expr) -> None:
    if isinstance(e, ir.Prim) and e.op == "add":
      _collect(e.args[0])
      _collect(e.args[1])
    else:
      terms.append(e)

  _collect(idx)
  col_idx = -1
  for i, t in enumerate(terms):
    if isinstance(t, ir.Var) and t.uid == col_uid:
      if col_idx >= 0:
        return None
      col_idx = i
  if col_idx < 0:
    return None
  rest = [t for i, t in enumerate(terms) if i != col_idx]
  if any(_uses(t, col_uid) for t in rest):
    return None

  # Find a mul(dest_row, stride) term where one side is a loop-invariant Var/Const stride
  # and the other side depends on row_defined (or is the dynamic row index).
  mul_idx = -1
  dest_row: ir.Expr | None = None
  stride: ir.Expr | None = None
  for i, t in enumerate(rest):
    if isinstance(t, ir.Prim) and t.op == "mul":
      a, b = t.args
      a_inv = isinstance(a, ir.Const) or (isinstance(a, ir.Var) and a.uid not in row_defined)
      b_inv = isinstance(b, ir.Const) or (isinstance(b, ir.Var) and b.uid not in row_defined)
      if b_inv and not a_inv:
        mul_idx, dest_row, stride = i, a, b
        break
      if a_inv and not b_inv:
        mul_idx, dest_row, stride = i, b, a
        break
  if mul_idx < 0 or dest_row is None or stride is None:
    return None
  base_terms = [t for i, t in enumerate(rest) if i != mul_idx]
  base_off: ir.Expr | None = None
  for bt in base_terms:
    base_off = bt if base_off is None else ir.Prim("add", (base_off, bt), bt.type)
  return dest_row, stride, base_off


def _infer_row_bound(dest_row: ir.Expr, row_stmts: list[ir.Stmt], free_scalar_uids: set[int]) -> ir.Expr | None:
  """Infer a loop-invariant upper bound ``V`` such that ``0 <= dest_row < V``."""
  if not isinstance(dest_row, ir.Var):
    return None
  dr_uid = dest_row.uid

  def _is_inv(e: ir.Expr) -> bool:
    return isinstance(e, ir.Const) or (isinstance(e, ir.Var) and e.uid in free_scalar_uids)

  def _check_lt(cond: ir.Expr) -> ir.Expr | None:
    if isinstance(cond, ir.Prim) and cond.op == "and":
      return _check_lt(cond.args[0]) or _check_lt(cond.args[1])
    if (
      isinstance(cond, ir.Prim)
      and cond.op == "lt"
      and isinstance(cond.args[0], ir.Var)
      and cond.args[0].uid == dr_uid
      and _is_inv(cond.args[1])
    ):
      return cond.args[1]
    return None

  assigns: dict[int, ir.Expr] = {}
  for s in row_stmts:
    if isinstance(s, ir.Check):
      v = _check_lt(s.cond)
      if v is not None:
        return v
    elif isinstance(s, ir.Assign):
      assigns[s.var.uid] = s.value

  rhs = assigns.get(dr_uid)
  if isinstance(rhs, ir.Prim):
    if rhs.op == "mod" and _is_inv(rhs.args[1]):
      return rhs.args[1]
    # sub(x, mul(floordiv(x, V), V))
    if rhs.op == "sub" and isinstance(rhs.args[1], ir.Prim) and rhs.args[1].op == "mul":
      ma, mb = rhs.args[1].args
      for cand_q, cand_v in ((ma, mb), (mb, ma)):
        if _is_inv(cand_v) and isinstance(cand_q, ir.Var):
          qrhs = assigns.get(cand_q.uid)
          if (
            isinstance(qrhs, ir.Prim)
            and qrhs.op == "floordiv"
            and repr(qrhs.args[0]) == repr(rhs.args[0])
            and repr(qrhs.args[1]) == repr(cand_v)
          ):
            return cand_v
  return None


def generate_row_scatter_cuda_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  *,
  disjoint_ro: bool = False,
  written_set: set[int] | None = None,
  sm_count: int = 0,
) -> KernelPlan | None:
  """Generate an SMEM-privatized column-tiled CUDA kernel for row-indexed 2D atomic scatters.

  Matches any ``ParLoop`` whose body performs a single associative+commutative
  atomic update ``out[dest_row(r) * C_stride + c + off] <op>= val(r, c)`` where
  ``c`` is the contiguous inner column index ``0..C-1`` and ``dest_row(r)`` is
  independent of ``c``.  Works for built-in ops AND arbitrary user-defined
  associative+commutative ``Fold`` combiners (inferred via ``analyze_fold_monoid``).

  When ``V <= 256`` (static SMEM ``256 * 32 * sizeof(elt)`` = 32 KiB for f32),
  threads accumulate into bank-conflict-free shared memory and flush once per
  row stripe (16 global atomics instead of ``R``).  Larger ``V`` uses the same
  100% coalesced row-by-column schedule directly in global memory.
  """
  from .cuda import match_grid_stride_map

  gs = match_grid_stride_map(loop)
  if gs is None:
    return None
  gs_kind, gs_iv, gs_row, gs_w, gs_inner = gs
  stmts = [s for s in gs_inner if not isinstance(s, (ir.Comment, ir.ReleaseScope))]
  if not stmts:
    return None
  if any(not isinstance(s, (ir.Assign, ir.Check, ir.Store)) for s in stmts):
    return None
  stores = [s for s in stmts if isinstance(s, ir.Store)]
  if len(stores) != 1 or stores[-1] is not stmts[-1]:
    return None
  st_store = stores[0]
  if not st_store.atomic:
    return None
  elt = st_store.buf.type.elt
  if elt.name != "float32":
    return None

  # Determine associativity, commutativity, and identity from general IR analysis (never a closed allowlist)
  ident_expr: ir.Expr | None = None
  if st_store.atomic == "fold" and st_store.atomic_fold is not None:
    minfo = analyze_fold_monoid(st_store.atomic_fold)
    if (
      minfo is None
      or not minfo.associative
      or not minfo.commutative
      or not minfo.has_safe_identity
      or st_store.atomic_fold.init is None
    ):
      return None
    ident_expr = st_store.atomic_fold.init
  else:
    op = canonical_atomic_op(st_store.atomic)
    if op is None:
      return None
    try:
      ident_expr = fold_identity(op, elt)
    except Exception:  # noqa: BLE001
      return None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  free_scalar_uids = {v.uid for v in scalars}

  def _is_inv_scalar(e: ir.Expr) -> bool:
    return isinstance(e, ir.Const) or (isinstance(e, ir.Var) and e.uid in free_scalar_uids)

  # Identify (row_var, col_var, C_expr) and rewrite flat-index projections
  row_var: ir.Var
  col_var: ir.Var
  c_expr: ir.Expr
  body_stmts: list[ir.Stmt]

  if gs_kind == "chunk":
    if gs_row is None or gs_w is None or not _is_inv_scalar(gs_w):
      return None
    row_var, col_var, c_expr = gs_row, gs_iv, gs_w
    # Rewrite redundant `flat = row * C + col; q = flat // C` -> `q = row` so row-only
    # loads/checks (e.g. token bounds checks) hoist out of the column lane!
    flat_aliases: set[int] = set()
    body_stmts = []
    for s in stmts[:-1]:
      if isinstance(s, ir.Assign):
        v = s.value
        if (
          isinstance(v, ir.Prim)
          and v.op == "add"
          and (
            (
              isinstance(v.args[1], ir.Var)
              and v.args[1].uid == col_var.uid
              and isinstance(v.args[0], ir.Prim)
              and v.args[0].op == "mul"
              and {repr(v.args[0].args[0]), repr(v.args[0].args[1])} == {repr(row_var), repr(c_expr)}
            )
            or (
              isinstance(v.args[0], ir.Var)
              and v.args[0].uid == col_var.uid
              and isinstance(v.args[1], ir.Prim)
              and v.args[1].op == "mul"
              and {repr(v.args[1].args[0]), repr(v.args[1].args[1])} == {repr(row_var), repr(c_expr)}
            )
          )
        ):
          flat_aliases.add(s.var.uid)
          body_stmts.append(s)
          continue
        if (
          isinstance(v, ir.Prim)
          and v.op == "floordiv"
          and isinstance(v.args[0], ir.Var)
          and v.args[0].uid in flat_aliases
          and repr(v.args[1]) == repr(c_expr)
        ):
          body_stmts.append(ir.Assign(s.var, row_var))
          continue
      body_stmts.append(s)
  elif gs_kind == "flat":
    # Match `flat_a = flat_i` (optional), `q = floordiv(flat, C)`, `c = sub(flat, mul(q, C))` (or `mod(flat, C)`)
    flat_uids = {gs_iv.uid}
    found_row: ir.Var | None = None
    found_col: ir.Var | None = None
    found_c: ir.Expr | None = None
    skip_assign_uids: set[int] = set()
    rebuilt: list[ir.Stmt] = []
    for s in stmts[:-1]:
      if isinstance(s, ir.Assign):
        v = s.value
        if isinstance(v, ir.Var) and v.uid in flat_uids:
          flat_uids.add(s.var.uid)
          skip_assign_uids.add(s.var.uid)
          continue
        if (
          found_row is None
          and isinstance(v, ir.Prim)
          and v.op == "floordiv"
          and isinstance(v.args[0], ir.Var)
          and v.args[0].uid in flat_uids
          and _is_inv_scalar(v.args[1])
        ):
          found_row = s.var
          found_c = v.args[1]
          skip_assign_uids.add(s.var.uid)
          continue
        if found_row is not None and found_col is None and found_c is not None:
          if (
            isinstance(v, ir.Prim)
            and v.op == "mod"
            and isinstance(v.args[0], ir.Var)
            and v.args[0].uid in flat_uids
            and repr(v.args[1]) == repr(found_c)
          ):
            found_col = s.var
            skip_assign_uids.add(s.var.uid)
            continue
          if (
            isinstance(v, ir.Prim)
            and v.op == "sub"
            and isinstance(v.args[0], ir.Var)
            and v.args[0].uid in flat_uids
            and isinstance(v.args[1], ir.Prim)
            and v.args[1].op == "mul"
            and {repr(v.args[1].args[0]), repr(v.args[1].args[1])} == {repr(found_row), repr(found_c)}
          ):
            found_col = s.var
            skip_assign_uids.add(s.var.uid)
            continue
      rebuilt.append(s)
    if found_row is None or found_col is None or found_c is None:
      return None
    row_var, col_var, c_expr = found_row, found_col, found_c
    # Re-materialize any skipped flat aliases in terms of `row_var * C + col_var` if still referenced
    used_in_rest = {
      x.uid
      for st_r in (*rebuilt, st_store)
      for e_r in ir.stmt_exprs(st_r)
      for x in ir.walk_expr(e_r)
      if isinstance(x, ir.Var)
    }
    flat_expr = ir.Prim("add", (ir.Prim("mul", (row_var, c_expr), row_var.type), col_var), row_var.type)
    prefix_flats: list[ir.Stmt] = []
    if gs_iv.uid in used_in_rest:
      prefix_flats.append(ir.Assign(gs_iv, flat_expr))
    for s in stmts[:-1]:
      if isinstance(s, ir.Assign) and s.var.uid in flat_uids and s.var.uid != gs_iv.uid and s.var.uid in used_in_rest:
        prefix_flats.append(ir.Assign(s.var, flat_expr))
    body_stmts = [*prefix_flats, *rebuilt]
  else:
    return None

  # Partition body_stmts into row_stmts (independent of col_var) and col_stmts
  col_dep: set[int] = {col_var.uid}
  row_stmts: list[ir.Stmt] = []
  col_stmts: list[ir.Stmt] = []
  for s in body_stmts:
    uses_col = any(isinstance(x, ir.Var) and x.uid in col_dep for e in ir.stmt_exprs(s) for x in ir.walk_expr(e))
    if uses_col:
      col_stmts.append(s)
      if isinstance(s, ir.Assign):
        col_dep.add(s.var.uid)
    else:
      row_stmts.append(s)

  # Ensure no Check sits inside col_stmts (only row_stmts checks are hoisted safely before __syncthreads)
  if any(isinstance(s, ir.Check) for s in col_stmts):
    return None

  # Reject self-read of the scatter target buffer (SMEM privatization defers writes until CTA flush)
  if any(
    isinstance(e_node, ir.Load) and e_node.buf.uid == st_store.buf.uid
    for s in (*body_stmts, st_store)
    for e_root in ir.stmt_exprs(s)
    for e_node in ir.walk_expr(e_root)
  ):
    return None

  row_defined = {row_var.uid} | {s.var.uid for s in row_stmts if isinstance(s, ir.Assign)}
  lin = _extract_linear_col_index(st_store.index, col_var.uid, row_defined)
  if lin is None:
    return None
  dest_row_expr, c_stride_expr, base_off_expr = lin
  if any(isinstance(x, ir.Var) and x.uid in col_dep for x in ir.walk_expr(dest_row_expr)):
    return None
  # Both c_stride_expr and base_off_expr are evaluated outside the row loop during SMEM flush;
  # they must depend ONLY on loop-invariant free scalars (never row_defined or col_dep).
  if any(isinstance(x, ir.Var) and x.uid not in free_scalar_uids for x in ir.walk_expr(c_stride_expr)):
    return None
  if base_off_expr is not None and any(
    isinstance(x, ir.Var) and x.uid not in free_scalar_uids for x in ir.walk_expr(base_off_expr)
  ):
    return None
  v_expr = _infer_row_bound(dest_row_expr, row_stmts, free_scalar_uids)
  if v_expr is None:
    return None

  # Emit SMEM-privatized row-scatter CUDA kernel
  ct = em.ctype(elt)
  ident_c = em.expr(ident_expr)
  max_smem_v = 256
  row_stripes = 64 if sm_count >= 64 else 16
  rows_per_cta = 8
  threads = 32 * rows_per_cta  # 256

  wset = written_set if written_set is not None else {st_store.buf.uid}
  params = ["long long parakeet_total", "long long parakeet_csize"]
  params += [f"{em.ctype(v.type)} {v.name}" for v in scalars]
  params += ["int* parakeet_flag", "long long* parakeet_info"]
  if disjoint_ro:
    params += [
      f"{em.ctype(v.type.elt)}* __restrict__ {v.name}_d"
      if v.uid in wset
      else f"const {em.ctype(v.type.elt)}* __restrict__ {v.name}_d"
      for v in bufs
    ]
  else:
    params += [f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs]

  sh_var = ir.Var("parakeet_sh", BufType(elt))
  sh_idx_v = ir.Var("parakeet_sh_idx", Int64)
  v_var = ir.Var("parakeet_v", Int64)
  acc_var = ir.Var("parakeet_acc", elt)
  sh_arr = em.data(sh_var)

  lines = [
    prelude,
    'extern "C" __global__ void parakeet_kernel(' + ",\n    ".join(params) + ") {",
    f"  const long long parakeet_C = (long long)({em.expr(c_expr)});",
    f"  const long long parakeet_V = (long long)({em.expr(v_expr)});",
    "  if (parakeet_total <= 0 || parakeet_C <= 0) return;",
    "  const long long parakeet_R = (parakeet_total + parakeet_C - 1) / parakeet_C;",
    "  const long long parakeet_nb_c = (parakeet_C + 31) / 32;",
    "  const long long parakeet_blk = (long long)blockIdx.x;",
    "  const long long parakeet_blk_c = parakeet_blk % parakeet_nb_c;",
    "  const long long parakeet_blk_r = parakeet_blk / parakeet_nb_c;",
    "  const int parakeet_tid = (int)threadIdx.x;",
    "  const int parakeet_tx = parakeet_tid & 31;",
    "  const int parakeet_ty = parakeet_tid >> 5;",
    f"  const {em.ctype(col_var.type)} {col_var.name} = ({em.ctype(col_var.type)})(parakeet_blk_c * 32 + parakeet_tx);",
    f"  const int parakeet_in_c = ((long long){col_var.name} < parakeet_C);",
    f"  __shared__ {ct} {sh_arr}[{max_smem_v} * 32];",
    "  __shared__ int parakeet_err;",
    f"  const int parakeet_use_smem = (parakeet_V > 0 && parakeet_V <= {max_smem_v});",
    "  if (parakeet_tid == 0) parakeet_err = 0;",
    "  if (parakeet_use_smem) {",
    "    const int parakeet_sh_n = (int)(parakeet_V * 32);",
    f"    for (int parakeet_si = parakeet_tid; parakeet_si < parakeet_sh_n; parakeet_si += {threads}) {{",
    f"      {sh_arr}[parakeet_si] = ({ct})({ident_c});",
    "    }",
    "  }",
    "  __syncthreads();",
  ]

  declared_uids = {row_var.uid, col_var.uid}
  _emit_c_decl_locals_simple(em, [*row_stmts, *col_stmts], declared_uids, lines, "  ")

  lines.append(
    f"  for (long long parakeet_r = parakeet_blk_r * {rows_per_cta} + parakeet_ty; parakeet_r < parakeet_R; parakeet_r += {row_stripes * rows_per_cta}) {{"
  )
  lines.append(f"    const {em.ctype(row_var.type)} {row_var.name} = ({em.ctype(row_var.type)})parakeet_r;")
  for s in row_stmts:
    if isinstance(s, ir.Check):
      eid = em.error_id(s.err)
      c_args = [f"(long long)({em.expr(a)})" for a in s.args[:4]]
      c_args += ["0LL"] * (4 - len(c_args))
      lines.append(
        f"    if (!({em.expr(s.cond)})) {{ parakeet_fail(parakeet_flag, parakeet_info, {eid}, {', '.join(c_args)}); parakeet_err = 1; break; }}"
      )
    else:
      em.stmt(s, lines, 2)

  lines.append(f"    const long long parakeet_dr = (long long)({em.expr(dest_row_expr)});")
  lines.append(f"    if (parakeet_in_c && parakeet_r * parakeet_C + (long long){col_var.name} < parakeet_total) {{")
  for s in col_stmts:
    em.stmt(s, lines, 3)

  val_c = em.expr(st_store.value)
  lines.append("      if (parakeet_use_smem && parakeet_dr >= 0 && parakeet_dr < parakeet_V) {")
  lines.append(f"        const long long {sh_idx_v.name} = parakeet_dr * 32 + parakeet_tx;")
  sh_store = replace(st_store, buf=sh_var, index=sh_idx_v)
  if not emit_cuda_atomic_store(em, sh_store, ct, val_c, lines, "        "):
    return None
  lines.append("      } else {")
  if not emit_cuda_atomic_store(em, st_store, ct, val_c, lines, "        "):
    return None
  lines.append("      }")
  lines.append("    }")
  lines.append("  }")

  # Flush SMEM into global output (at most `row_stripes` = 16 global atomics per output element)
  lines.append("  if (parakeet_use_smem) {")
  lines.append("    __syncthreads();")
  lines.append("    if (parakeet_in_c && !parakeet_err) {")
  lines.append(
    f"      for (long long {v_var.name} = parakeet_ty; {v_var.name} < parakeet_V; {v_var.name} += {rows_per_cta}) {{"
  )
  lines.append(f"        const {ct} {acc_var.name} = {sh_arr}[{v_var.name} * 32 + parakeet_tx];")
  lines.append(f"        if ({acc_var.name} != ({ct})({ident_c})) {{")
  g_idx: ir.Expr = ir.Prim("add", (ir.Prim("mul", (v_var, c_stride_expr), Int64), col_var), Int64)
  if base_off_expr is not None:
    g_idx = ir.Prim("add", (base_off_expr, g_idx), Int64)
  g_store = replace(st_store, index=g_idx, value=acc_var)
  if not emit_cuda_atomic_store(em, g_store, ct, acc_var.name, lines, "          "):
    return None
  lines.append("        }")
  lines.append("      }")
  lines.append("    }")
  lines.append("  }")
  lines.append("}")

  c_meta = ("c", int(c_expr.value)) if isinstance(c_expr, ir.Const) else ("v", c_expr.name)
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in wset},
    extra={
      "tiled": {
        "bm": 1,
        "bn": 32,
        "bk": 1,
        "tm": 1,
        "tn": 1,
        "threads": threads,
        "shape": [("c", row_stripes), c_meta],
      }
    },
  )


# ---------------------------------------------------------------------------
# Single-Pass Decoupled Look-Back (Chained) Scan CUDA Kernel
# ---------------------------------------------------------------------------


def generate_chained_scan_cuda_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
) -> KernelPlan | None:
  """Emit a single-pass CTA-chained decoupled look-back CUDA scan kernel for an
  arbitrary ``analyze_combiner_ir``-certified associative ``IndexScan`` (scalar
  or coupled multi-field ``Fold``+``Carry``, commutative or non-commutative,
  seeded or unseeded)."""
  plan = loop.chained_scan
  if plan is None:
    return None
  f = plan.fold
  info = analyze_fold_monoid(f)
  field_types: list[ScalarType] = [f.a.type.strong, *(cy.a.type.strong for cy in f.carries)]
  nfields = len(field_types)
  threads = plan.threads
  tile_items = plan.tile_items
  if threads <= 0 or threads > 256 or (threads & 31) != 0 or tile_items % threads != 0:
    return None
  ipt = tile_items // threads
  num_warps = threads // 32
  if num_warps < 1 or num_warps > 8:
    return None
  seeded = f.init is not None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  params = ["long long parakeet_total", "long long parakeet_csize"]
  params += [f"{em.ctype(v.type)} {v.name}" for v in scalars]
  params += ["int* parakeet_flag", "long long* parakeet_info"]
  params += [f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs]

  cts = [em.ctype(t) for t in field_types]
  zeros = [_c_zero_literal(em, t) for t in field_types]
  status_d = f"{plan.status_buf.name}_d"
  agg_ds = [f"{b.name}_d" for b in plan.agg_bufs]
  pfx_ds = [f"{b.name}_d" for b in plan.prefix_bufs]
  n_expr = em.expr(plan.n)

  # Synthetic Var handles used with _emit_c_fold_combine so arbitrary user combine IR lowers identically.
  acc_vars = [ir.Var(f"parakeet_cs_acc_{k}", t) for k, t in enumerate(field_types)]
  rhs_vars = [ir.Var(f"parakeet_cs_rhs_{k}", t) for k, t in enumerate(field_types)]

  def emit_combine(
    lhs_names: list[str], rhs_names: list[str], dst_names: list[str], lines: list[str], pad: str
  ) -> None:
    for av, ln in zip(acc_vars, lhs_names, strict=True):
      lines.append(f"{pad}{av.name} = {ln};")
    for rv, rn in zip(rhs_vars, rhs_names, strict=True):
      lines.append(f"{pad}{rv.name} = {rn};")
    _emit_c_fold_combine(em, f, info, acc_vars, rhs_vars, lines, pad)
    for dn, av in zip(dst_names, acc_vars, strict=True):
      lines.append(f"{pad}{dn} = {av.name};")

  lines: list[str] = [
    prelude,
    f'extern "C" __global__ PARAKEET_LAUNCH_BOUNDS({threads}, 2) void parakeet_kernel({", ".join(params)}) {{',
    "  (void)parakeet_total; (void)parakeet_csize; (void)parakeet_flag; (void)parakeet_info;",
    "  __shared__ int parakeet_sh_tile_id;",
    f"  __shared__ int parakeet_sh_warp_valid[{num_warps}];",
    "  __shared__ int parakeet_sh_has_blk_excl;",
  ]
  for k, ct in enumerate(cts):
    lines.append(f"  __shared__ {ct} parakeet_sh_buf_{k}[{tile_items}];")
    lines.append(f"  __shared__ {ct} parakeet_sh_warp_{k}[{num_warps}];")
    lines.append(f"  __shared__ {ct} parakeet_sh_blk_excl_{k};")

  lines.extend(
    (
      "  const int parakeet_tid = (int)threadIdx.x;",
      "  const int parakeet_lane = parakeet_tid & 31;",
      "  const int parakeet_warp = parakeet_tid >> 5;",
      f"  const long long parakeet_n = (long long)({n_expr});",
      f"  if (parakeet_tid == 0) parakeet_sh_tile_id = atomicAdd(&{status_d}[0], 1);",
      "  __syncthreads();",
      "  const int parakeet_tile_id = parakeet_sh_tile_id;",
      f"  const long long parakeet_tile_base = (long long)parakeet_tile_id * {tile_items}LL;",
      "  if (parakeet_tile_base >= parakeet_n) return;",
    )
  )
  # Declare combine scratch vars once per thread
  for av, rv, ct, z in zip(acc_vars, rhs_vars, cts, zeros, strict=True):
    lines.append(f"  {ct} {av.name} = {z}; {ct} {rv.name} = {z};")

  # Step 1: Coalesced load of input elements into shared memory
  gidx_var = ir.Var("parakeet_gidx", plan.index.type)
  cl_load = Cloner({plan.index.uid: gidx_var})
  load_body = [t for t in cl_load.block(plan.body) if not isinstance(t, ir.ReleaseScope)]
  val_exprs = [cl_load.expr(f.value), *(cl_load.expr(cy.value) for cy in f.carries)]
  declared_outer = {v.uid for v in (*scalars, *bufs, gidx_var)}

  lines.append(f"  for (int parakeet_ki = 0; parakeet_ki < {ipt}; ++parakeet_ki) {{")
  lines.append(f"    const int parakeet_off = parakeet_ki * {threads} + parakeet_tid;")
  lines.append(f"    const long long {gidx_var.name} = parakeet_tile_base + (long long)parakeet_off;")
  lines.append(f"    if ({gidx_var.name} < parakeet_n) {{")
  _emit_c_decl_locals_simple(em, load_body, declared_outer, lines, "      ")
  em.block(load_body, lines, 3)
  for k, (ve, ct) in enumerate(zip(val_exprs, cts, strict=True)):
    lines.append(f"      parakeet_sh_buf_{k}[parakeet_off] = ({ct})({em.expr(ve)});")
  lines.append("    }")
  lines.append("  }")
  lines.append("  __syncthreads();")

  # Step 2: Thread-local sequential scan over IPT contiguous elements in registers
  for k, ct in enumerate(cts):
    lines.append(f"  {ct} parakeet_r_{k}[{ipt}];")
  lines.extend(
    (
      f"  const int parakeet_t_base = parakeet_tid * {ipt};",
      "  long long parakeet_rem = parakeet_n - (parakeet_tile_base + (long long)parakeet_t_base);",
      f"  const int parakeet_t_cnt = (parakeet_rem <= 0LL) ? 0 : (parakeet_rem >= {ipt}LL ? {ipt} : (int)parakeet_rem);",
      "  if (parakeet_t_cnt > 0) {",
    )
  )
  for k in range(nfields):
    lines.append(f"    parakeet_r_{k}[0] = parakeet_sh_buf_{k}[parakeet_t_base];")
  lines.append("    for (int parakeet_m = 1; parakeet_m < parakeet_t_cnt; ++parakeet_m) {")
  emit_combine(
    [f"parakeet_r_{k}[parakeet_m - 1]" for k in range(nfields)],
    [f"parakeet_sh_buf_{k}[parakeet_t_base + parakeet_m]" for k in range(nfields)],
    [f"parakeet_r_{k}[parakeet_m]" for k in range(nfields)],
    lines,
    "      ",
  )
  lines.append("    }")
  lines.append("  }")

  # Step 3: Intra-warp inclusive scan via parakeet_shfl_up (preserves non-commutative order)
  for k, (ct, z) in enumerate(zip(cts, zeros, strict=True)):
    lines.append(f"  {ct} parakeet_w_acc_{k} = (parakeet_t_cnt > 0) ? parakeet_r_{k}[parakeet_t_cnt - 1] : {z};")
  lines.append("  int parakeet_w_valid = (parakeet_t_cnt > 0) ? 1 : 0;")
  lines.append("  for (int parakeet_delta = 1; parakeet_delta < 32; parakeet_delta <<= 1) {")
  for k, ct in enumerate(cts):
    lines.append(f"    {ct} parakeet_up_{k} = parakeet_shfl_up(parakeet_w_acc_{k}, parakeet_delta);")
  lines.append("    int parakeet_up_v = parakeet_shfl_up(parakeet_w_valid, parakeet_delta);")
  lines.append("    if (parakeet_lane >= parakeet_delta && parakeet_up_v) {")
  lines.append("      if (parakeet_w_valid) {")
  emit_combine(
    [f"parakeet_up_{k}" for k in range(nfields)],
    [f"parakeet_w_acc_{k}" for k in range(nfields)],
    [f"parakeet_w_acc_{k}" for k in range(nfields)],
    lines,
    "        ",
  )
  lines.append("      } else {")
  for k in range(nfields):
    lines.append(f"        parakeet_w_acc_{k} = parakeet_up_{k};")
  lines.append("        parakeet_w_valid = 1;")
  lines.append("      }")
  lines.append("    }")
  lines.append("  }")
  for k, ct in enumerate(cts):
    lines.append(f"  {ct} parakeet_tw_excl_{k} = parakeet_shfl_up(parakeet_w_acc_{k}, 1);")
  lines.append("  int parakeet_tw_has_excl_raw = parakeet_shfl_up(parakeet_w_valid, 1);")
  lines.append("  int parakeet_tw_has_excl = (parakeet_lane > 0) ? parakeet_tw_has_excl_raw : 0;")
  lines.append("  if (parakeet_lane == 31) {")
  for k in range(nfields):
    lines.append(f"    parakeet_sh_warp_{k}[parakeet_warp] = parakeet_w_acc_{k};")
  lines.append("    parakeet_sh_warp_valid[parakeet_warp] = parakeet_w_valid;")
  lines.append("  }")
  lines.append("  __syncthreads();")

  # Step 4: Warp 0 scans warp aggregates + decoupled look-back across CTAs
  lines.append("  if (parakeet_warp == 0) {")
  for k, (ct, z) in enumerate(zip(cts, zeros, strict=True)):
    lines.append(
      f"    {ct} parakeet_b_acc_{k} = (parakeet_lane < {num_warps}) ? parakeet_sh_warp_{k}[parakeet_lane] : {z};"
    )
  lines.append(f"    int parakeet_b_valid = (parakeet_lane < {num_warps}) ? parakeet_sh_warp_valid[parakeet_lane] : 0;")
  if num_warps > 1:
    lines.append(f"    for (int parakeet_delta = 1; parakeet_delta < {num_warps}; parakeet_delta <<= 1) {{")
    for k, ct in enumerate(cts):
      lines.append(f"      {ct} parakeet_bup_{k} = parakeet_shfl_up(parakeet_b_acc_{k}, parakeet_delta);")
    lines.append("      int parakeet_bup_v = parakeet_shfl_up(parakeet_b_valid, parakeet_delta);")
    lines.append("      if (parakeet_lane >= parakeet_delta && parakeet_bup_v) {")
    lines.append("        if (parakeet_b_valid) {")
    emit_combine(
      [f"parakeet_bup_{k}" for k in range(nfields)],
      [f"parakeet_b_acc_{k}" for k in range(nfields)],
      [f"parakeet_b_acc_{k}" for k in range(nfields)],
      lines,
      "          ",
    )
    lines.append("        } else {")
    for k in range(nfields):
      lines.append(f"          parakeet_b_acc_{k} = parakeet_bup_{k};")
    lines.append("          parakeet_b_valid = 1;")
    lines.append("        }")
    lines.append("      }")
    lines.append("    }")
  for k, ct in enumerate(cts):
    lines.append(f"    {ct} parakeet_bw_excl_{k} = parakeet_shfl_up(parakeet_b_acc_{k}, 1);")
  lines.append("    int parakeet_bw_has_excl_raw = parakeet_shfl_up(parakeet_b_valid, 1);")
  lines.append("    int parakeet_bw_has_excl = (parakeet_lane > 0) ? parakeet_bw_has_excl_raw : 0;")
  lines.append(f"    if (parakeet_lane < {num_warps}) {{")
  for k in range(nfields):
    lines.append(f"      parakeet_sh_warp_{k}[parakeet_lane] = parakeet_bw_excl_{k};")
  lines.append("      parakeet_sh_warp_valid[parakeet_lane] = parakeet_bw_has_excl;")
  lines.append("    }")
  for k, ct in enumerate(cts):
    lines.append(f"    {ct} parakeet_blk_agg_{k} = parakeet_shfl_bcast(parakeet_b_acc_{k}, {num_warps - 1});")
  lines.append("    if (parakeet_lane == 0) {")
  lines.append("      if (parakeet_tile_id == 0) {")
  if seeded:
    init_exprs = [f.init, *(cy.init for cy in f.carries)]
    for k, (ie, ct) in enumerate(zip(init_exprs, cts, strict=True)):
      lines.append(f"        const {ct} parakeet_init_{k} = ({ct})({em.expr(ie)});")
    emit_combine(
      [f"parakeet_init_{k}" for k in range(nfields)],
      [f"parakeet_blk_agg_{k}" for k in range(nfields)],
      [f"{pfx_ds[k]}[0]" for k in range(nfields)],
      lines,
      "        ",
    )
    lines.append(f"        parakeet_atomic_store_release(&{status_d}[1], 2);")
    for k in range(nfields):
      lines.append(f"        parakeet_sh_blk_excl_{k} = parakeet_init_{k};")
    lines.append("        parakeet_sh_has_blk_excl = 1;")
  else:
    for k in range(nfields):
      lines.append(f"        {pfx_ds[k]}[0] = parakeet_blk_agg_{k};")
    lines.append(f"        parakeet_atomic_store_release(&{status_d}[1], 2);")
    lines.append("        parakeet_sh_has_blk_excl = 0;")
  lines.append("      } else {")
  for k in range(nfields):
    lines.append(f"        {agg_ds[k]}[parakeet_tile_id] = parakeet_blk_agg_{k};")
  lines.append(f"        parakeet_atomic_store_release(&{status_d}[1 + parakeet_tile_id], 1);")
  for k, (ct, z) in enumerate(zip(cts, zeros, strict=True)):
    lines.append(f"        {ct} parakeet_lb_run_{k} = {z};")
    lines.append(f"        {ct} parakeet_lb_excl_{k} = {z};")
  lines.extend(
    (
      "        int parakeet_lb_has_run = 0;",
      "        int parakeet_lb_p = parakeet_tile_id - 1;",
      "        for (;;) {",
      f"          int parakeet_lb_fl = parakeet_atomic_load_acquire(&{status_d}[1 + parakeet_lb_p]);",
      "          while (parakeet_lb_fl == 0) {",
      f"            parakeet_lb_fl = parakeet_atomic_load_acquire(&{status_d}[1 + parakeet_lb_p]);",
      "          }",
      "          if (parakeet_lb_fl == 2) {",
    )
  )
  for k, ct in enumerate(cts):
    lines.append(f"            {ct} parakeet_pv_{k} = parakeet_load_coherent(&{pfx_ds[k]}[parakeet_lb_p]);")
  lines.append("            if (parakeet_lb_has_run) {")
  emit_combine(
    [f"parakeet_pv_{k}" for k in range(nfields)],
    [f"parakeet_lb_run_{k}" for k in range(nfields)],
    [f"parakeet_lb_excl_{k}" for k in range(nfields)],
    lines,
    "              ",
  )
  lines.append("            } else {")
  for k in range(nfields):
    lines.append(f"              parakeet_lb_excl_{k} = parakeet_pv_{k};")
  lines.append("            }")
  lines.append("            break;")
  lines.append("          } else {")
  for k, ct in enumerate(cts):
    lines.append(f"            {ct} parakeet_av_{k} = parakeet_load_coherent(&{agg_ds[k]}[parakeet_lb_p]);")
  lines.append("            if (parakeet_lb_has_run) {")
  emit_combine(
    [f"parakeet_av_{k}" for k in range(nfields)],
    [f"parakeet_lb_run_{k}" for k in range(nfields)],
    [f"parakeet_lb_run_{k}" for k in range(nfields)],
    lines,
    "              ",
  )
  lines.append("            } else {")
  for k in range(nfields):
    lines.append(f"              parakeet_lb_run_{k} = parakeet_av_{k};")
  lines.append("              parakeet_lb_has_run = 1;")
  lines.append("            }")
  lines.append("            parakeet_lb_p -= 1;")
  lines.append("          }")
  lines.append("        }")
  emit_combine(
    [f"parakeet_lb_excl_{k}" for k in range(nfields)],
    [f"parakeet_blk_agg_{k}" for k in range(nfields)],
    [f"{pfx_ds[k]}[parakeet_tile_id]" for k in range(nfields)],
    lines,
    "        ",
  )
  lines.append(f"        parakeet_atomic_store_release(&{status_d}[1 + parakeet_tile_id], 2);")
  for k in range(nfields):
    lines.append(f"        parakeet_sh_blk_excl_{k} = parakeet_lb_excl_{k};")
  lines.append("        parakeet_sh_has_blk_excl = 1;")
  lines.append("      }")
  lines.append("    }")
  lines.append("  }")
  lines.append("  __syncthreads();")

  # Step 5: Compose thread exclusive prefix, apply to IPT items, transpose via SMEM, coalesced emit
  for k, (ct, z) in enumerate(zip(cts, zeros, strict=True)):
    lines.append(f"  {ct} parakeet_pfx_{k} = {z};")
  lines.append("  int parakeet_has_pfx = 0;")
  lines.append("  if (parakeet_sh_has_blk_excl) {")
  for k in range(nfields):
    lines.append(f"    parakeet_pfx_{k} = parakeet_sh_blk_excl_{k};")
  lines.append("    parakeet_has_pfx = 1;")
  lines.append("  }")
  lines.append("  if (parakeet_sh_warp_valid[parakeet_warp]) {")
  lines.append("    if (parakeet_has_pfx) {")
  emit_combine(
    [f"parakeet_pfx_{k}" for k in range(nfields)],
    [f"parakeet_sh_warp_{k}[parakeet_warp]" for k in range(nfields)],
    [f"parakeet_pfx_{k}" for k in range(nfields)],
    lines,
    "      ",
  )
  lines.append("    } else {")
  for k in range(nfields):
    lines.append(f"      parakeet_pfx_{k} = parakeet_sh_warp_{k}[parakeet_warp];")
  lines.append("      parakeet_has_pfx = 1;")
  lines.append("    }")
  lines.append("  }")
  lines.append("  if (parakeet_tw_has_excl) {")
  lines.append("    if (parakeet_has_pfx) {")
  emit_combine(
    [f"parakeet_pfx_{k}" for k in range(nfields)],
    [f"parakeet_tw_excl_{k}" for k in range(nfields)],
    [f"parakeet_pfx_{k}" for k in range(nfields)],
    lines,
    "      ",
  )
  lines.append("    } else {")
  for k in range(nfields):
    lines.append(f"      parakeet_pfx_{k} = parakeet_tw_excl_{k};")
  lines.append("      parakeet_has_pfx = 1;")
  lines.append("    }")
  lines.append("  }")
  lines.append("  for (int parakeet_m = 0; parakeet_m < parakeet_t_cnt; ++parakeet_m) {")
  lines.append("    if (parakeet_has_pfx) {")
  emit_combine(
    [f"parakeet_pfx_{k}" for k in range(nfields)],
    [f"parakeet_r_{k}[parakeet_m]" for k in range(nfields)],
    [f"parakeet_sh_buf_{k}[parakeet_t_base + parakeet_m]" for k in range(nfields)],
    lines,
    "      ",
  )
  lines.append("    } else {")
  for k in range(nfields):
    lines.append(f"      parakeet_sh_buf_{k}[parakeet_t_base + parakeet_m] = parakeet_r_{k}[parakeet_m];")
  lines.append("    }")
  lines.append("  }")
  lines.append("  __syncthreads();")

  # Coalesced emit
  egidx_var = ir.Var("parakeet_egidx", plan.index.type)
  res_vars = [
    ir.Var(f"parakeet_eres_{k}", t) for k, t in enumerate([f.result.type, *(cy.result.type for cy in f.carries)])
  ]
  emit_subst: dict[int, ir.Expr] = {plan.index.uid: egidx_var, f.result.uid: res_vars[0]}
  for ci, cy in enumerate(f.carries):
    emit_subst[cy.result.uid] = res_vars[1 + ci]
  cl_emit = Cloner(emit_subst)
  emit_stmts = [t for t in cl_emit.block(plan.emit) if not isinstance(t, ir.ReleaseScope)]
  declared_emit = {v.uid for v in (*scalars, *bufs, egidx_var, *res_vars)}

  lines.append(f"  for (int parakeet_ki = 0; parakeet_ki < {ipt}; ++parakeet_ki) {{")
  lines.append(f"    const int parakeet_off = parakeet_ki * {threads} + parakeet_tid;")
  lines.append(f"    const long long {egidx_var.name} = parakeet_tile_base + (long long)parakeet_off;")
  lines.append(f"    if ({egidx_var.name} < parakeet_n) {{")
  for k, rv in enumerate(res_vars):
    ct = em.ctype(rv.type)
    lines.append(f"      const {ct} {rv.name} = ({ct})parakeet_sh_buf_{k}[parakeet_off];")
  _emit_c_decl_locals_simple(em, emit_stmts, declared_emit, lines, "      ")
  em.block(emit_stmts, lines, 3)
  lines.append("    }")
  lines.append("  }")
  lines.append("}")

  dim = ("c", int(plan.n.value)) if isinstance(plan.n, ir.Const) else ("v", plan.n.name)
  meta = {
    "bm": 1,
    "bn": tile_items,
    "bk": 1,
    "tm": 1,
    "tn": 1,
    "threads": threads,
    "shape": [("c", 1), dim],
  }
  written = {plan.status_buf.uid, *(b.uid for b in plan.agg_bufs), *(b.uid for b in plan.prefix_bufs)}
  written |= {s.buf.uid for s in ir.walk_stmts(plan.body) if isinstance(s, ir.Store)}
  written |= {s.buf.uid for s in ir.walk_stmts(plan.emit) if isinstance(s, ir.Store)}
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": meta},
  )


# ---------------------------------------------------------------------------
# Coalesced grid-stride 1-D GPU block reduction (general associative Fold+Carry)
# ---------------------------------------------------------------------------


def generate_block_reduce_cuda_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
) -> KernelPlan | None:
  """Emit a coalesced grid-stride multi-block CUDA reduction kernel for any
  ``analyze_combiner_ir``-certified associative ``IndexReduce`` (scalar or
  multi-fold / multi-field ``Fold``+``Carry``, filtered ``where``, and
  deadlock-free ``ir.Check``)."""
  plan = loop.block_reduce
  if plan is None:
    return None
  threads = plan.threads
  if threads <= 0 or threads > 256 or (threads & 31) != 0:
    return None
  num_warps = threads // 32
  folds = plan.folds
  if not folds or not isinstance(plan.nblocks, (ir.Const, ir.Var)):
    return None
  infos = [analyze_fold_monoid(f, red_indices=plan.index, red_shape=plan.shape, red_body=plan.body) for f in folds]
  if not all(info.associative for info in infos):
    return None
  all_grid_stride = all(info.commutative or info.is_witnessed_arg for info in infos)
  use_identity = (
    plan.where is None
    and plan.has_partials is None
    and all(
      info.has_safe_identity and info.primitive_op is not None and not f.combine and not f.carries
      for f, info in zip(folds, infos, strict=True)
    )
  )
  for f in folds:
    for t in (f.a.type, f.a.type.strong, *(t2 for cy in f.carries for t2 in (cy.a.type, cy.a.type.strong))):
      if isinstance(t, BufType) or t.itemsize > 8:
        return None
    if any(isinstance(st, ir.Check) for st in ir.walk_stmts(f.combine)):
      return None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  params = ["long long parakeet_total", "long long parakeet_csize"]
  params += [f"{em.ctype(v.type)} {v.name}" for v in scalars]
  params += ["int* parakeet_flag", "long long* parakeet_info"]
  params += [f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs]

  has_checks = any(isinstance(st, ir.Check) for st in ir.walk_stmts([*plan.pre, *plan.body]))

  lines: list[str] = [
    prelude,
    f'extern "C" __global__ PARAKEET_LAUNCH_BOUNDS({threads}, 2) void parakeet_kernel('
    + ",\n    ".join(params)
    + ") {",
    "  const int parakeet_tid = (int)threadIdx.x;",
    "  const int parakeet_warp = parakeet_tid >> 5;",
    "  const int parakeet_lane = parakeet_tid & 31;",
    f"  const long long parakeet_n = (long long)({em.expr(plan.total)});",
  ]
  if not use_identity:
    lines.append(f"  __shared__ int parakeet_sh_has[{num_warps}];")
  if has_checks:
    lines.extend(
      (
        "  __shared__ int parakeet_blk_fail;",
        "  int parakeet_br_failed = 0;",
        "  if (parakeet_tid == 0) parakeet_blk_fail = 0;",
        "  __syncthreads();",
      )
    )

  acc_vars: list[list[ir.Var]] = []
  sh_names: list[list[str]] = []
  zeros: list[list[str]] = []
  for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
    f_types = [f.a.type, *(cy.a.type for cy in f.carries)]
    f_accs: list[ir.Var] = []
    f_sh: list[str] = []
    f_z: list[str] = []
    for si, t in enumerate(f_types):
      ct = em.ctype(t)
      z = (
        _c_identity_literal(em, info.primitive_op, t)
        if (use_identity and si == 0 and info.primitive_op)
        else _c_zero_literal(em, t)
      )
      av = ir.Var(f"parakeet_br_acc_{fi}_{si}", t)
      sh = f"parakeet_sh_br_{fi}_{si}"
      lines.append(f"  __shared__ {ct} {sh}[{num_warps}];")
      lines.append(f"  {ct} {av.name} = {z};")
      f_accs.append(av)
      f_sh.append(sh)
      f_z.append(z)
    acc_vars.append(f_accs)
    sh_names.append(f_sh)
    zeros.append(f_z)

  if not use_identity:
    lines.append("  int parakeet_has = 0;")
  if all_grid_stride:
    lines.append(f"  const long long parakeet_gstride = (long long)gridDim.x * {threads}LL;")
    lines.append(
      f"  for (long long parakeet_flat = (long long)blockIdx.x * {threads}LL + (long long)parakeet_tid; "
      "parakeet_flat < parakeet_n; parakeet_flat += parakeet_gstride) {"
    )
  else:
    lines.extend(
      (
        "  const long long parakeet_nb = (long long)gridDim.x;",
        "  const long long parakeet_bq = parakeet_n / parakeet_nb;",
        "  const long long parakeet_br = parakeet_n % parakeet_nb;",
        "  const long long parakeet_bid = (long long)blockIdx.x;",
        "  const long long parakeet_bst = parakeet_bid * parakeet_bq + (parakeet_bid < parakeet_br ? parakeet_bid : parakeet_br);",
        "  const long long parakeet_blen = parakeet_bq + (parakeet_bid < parakeet_br ? 1LL : 0LL);",
        f"  const long long parakeet_tq = parakeet_blen / {threads}LL;",
        f"  const long long parakeet_tr = parakeet_blen % {threads}LL;",
        "  const long long parakeet_tl = (long long)parakeet_tid;",
        "  const long long parakeet_tst = parakeet_bst + parakeet_tl * parakeet_tq + (parakeet_tl < parakeet_tr ? parakeet_tl : parakeet_tr);",
        "  const long long parakeet_tsp = parakeet_tst + parakeet_tq + (parakeet_tl < parakeet_tr ? 1LL : 0LL);",
        "  for (long long parakeet_flat = parakeet_tst; parakeet_flat < parakeet_tsp; ++parakeet_flat) {",
      )
    )

  declared = {v.uid for v in (*scalars, *bufs)}
  for f_accs in acc_vars:
    declared.update(av.uid for av in f_accs)

  prev_goto = getattr(em, "_check_goto", None)
  prev_flag = getattr(em, "_check_fail_flag", None)
  if has_checks:
    em._check_goto = "parakeet_br_fail"
    em._check_fail_flag = "parakeet_br_failed"
  try:
    if len(plan.index) == 1:
      lines.append(f"    const long long {plan.index[0].name} = parakeet_flat;")
    else:
      _emit_c_unravel_coords(em, "parakeet_flat", plan.index, plan.shape, lines, "    ")
    idx_uids = {v.uid for v in plan.index}
    pre_stmts = [t for t in plan.pre if not isinstance(t, ir.ReleaseScope)]
    body_stmts = [t for t in plan.body if not isinstance(t, ir.ReleaseScope)]
    if pre_stmts:
      _emit_c_decl_locals_simple(em, pre_stmts, declared | idx_uids, lines, "    ")
      em.block(pre_stmts, lines, 2)
    pre_defs = defined_vars(pre_stmts, into_parloops=True)
    body_pad = "      " if plan.where is not None else "    "
    body_indent = 3 if plan.where is not None else 2
    if plan.where is not None:
      lines.append(f"    if ({em.expr(plan.where)}) {{")
    _emit_c_decl_locals_simple(em, body_stmts, declared | idx_uids | set(pre_defs), lines, body_pad)
    em.block(body_stmts, lines, body_indent)

    rhs_all: list[list[ir.Var]] = []
    for fi, f in enumerate(folds):
      st_exprs = [f.value, *(cy.value for cy in f.carries)]
      r_list: list[ir.Var] = []
      for si, (av, se) in enumerate(zip(acc_vars[fi], st_exprs, strict=True)):
        ct = em.ctype(av.type)
        rv = ir.Var(f"parakeet_br_v_{fi}_{si}", av.type)
        cast_se = se if se.type == av.type else ir.Cast(se, av.type)
        lines.append(f"{body_pad}const {ct} {rv.name} = {em.expr(cast_se)};")
        r_list.append(rv)
      rhs_all.append(r_list)

    if use_identity:
      for f, info, f_accs, r_list in zip(folds, infos, acc_vars, rhs_all, strict=True):
        _emit_c_fold_combine(em, f, info, f_accs, r_list, lines, body_pad)
    else:
      lines.append(f"{body_pad}if (!parakeet_has) {{")
      for f_accs, r_list in zip(acc_vars, rhs_all, strict=True):
        for av, rv in zip(f_accs, r_list, strict=True):
          lines.append(f"{body_pad}  {av.name} = {rv.name};")
      lines.append(f"{body_pad}  parakeet_has = 1;")
      lines.append(f"{body_pad}}} else {{")
      for f, info, f_accs, r_list in zip(folds, infos, acc_vars, rhs_all, strict=True):
        _emit_c_fold_combine(
          em, f, info, f_accs, r_list, lines, body_pad + "  ", index_tiebreak=all_grid_stride and info.is_witnessed_arg
        )
      lines.append(f"{body_pad}}}")
    if plan.where is not None:
      lines.append("    }")
    lines.append("  }")
  finally:
    if has_checks:
      em._check_goto = prev_goto
      em._check_fail_flag = prev_flag

  if has_checks:
    lines.append("parakeet_br_fail:;")
    lines.append("  if (parakeet_br_failed) atomicExch(&parakeet_blk_fail, 1);")

  def emit_shfl_reduce(offsets: tuple[int, ...], limit: int, pad_s: str, tag: str) -> None:
    for off in offsets:
      pair_mask = (off << 1) - 1
      lines.append(f"{pad_s}{{")
      if not use_identity:
        lines.append(f"{pad_s}  const int parakeet_oh = parakeet_shfl_down(parakeet_has, {off});")
      other_all: list[list[ir.Var]] = []
      for fi, f_accs in enumerate(acc_vars):
        o_list: list[ir.Var] = []
        for si, av in enumerate(f_accs):
          ct = em.ctype(av.type)
          ov = ir.Var(f"parakeet_br_{tag}_{off}_{fi}_{si}", av.type)
          lines.append(f"{pad_s}  const {ct} {ov.name} = parakeet_shfl_down({av.name}, {off});")
          o_list.append(ov)
        other_all.append(o_list)
      if use_identity:
        lines.append(f"{pad_s}  if ((parakeet_lane & {pair_mask}) == 0 && parakeet_lane + {off} < {limit}) {{")
        for f, info, f_accs, o_list in zip(folds, infos, acc_vars, other_all, strict=True):
          _emit_c_fold_combine(em, f, info, f_accs, o_list, lines, pad_s + "    ")
        lines.append(f"{pad_s}  }}")
      else:
        lines.append(
          f"{pad_s}  if ((parakeet_lane & {pair_mask}) == 0 && parakeet_lane + {off} < {limit} && parakeet_oh) {{"
        )
        lines.append(f"{pad_s}    if (!parakeet_has) {{")
        for f_accs, o_list in zip(acc_vars, other_all, strict=True):
          for av, ov in zip(f_accs, o_list, strict=True):
            lines.append(f"{pad_s}      {av.name} = {ov.name};")
        lines.append(f"{pad_s}      parakeet_has = 1;")
        lines.append(f"{pad_s}    }} else {{")
        for f, info, f_accs, o_list in zip(folds, infos, acc_vars, other_all, strict=True):
          _emit_c_fold_combine(
            em,
            f,
            info,
            f_accs,
            o_list,
            lines,
            pad_s + "      ",
            index_tiebreak=all_grid_stride and info.is_witnessed_arg,
          )
        lines.append(f"{pad_s}    }}")
        lines.append(f"{pad_s}  }}")
      lines.append(f"{pad_s}}}")

  emit_shfl_reduce((1, 2, 4, 8, 16), 32, "  ", "w")
  lines.append("  if (parakeet_lane == 0) {")
  if not use_identity:
    lines.append("    parakeet_sh_has[parakeet_warp] = parakeet_has;")
  for f_accs, f_sh in zip(acc_vars, sh_names, strict=True):
    for av, sh in zip(f_accs, f_sh, strict=True):
      lines.append(f"    {sh}[parakeet_warp] = {av.name};")
  lines.append("  }")
  lines.append("  __syncthreads();")

  lines.append("  if (parakeet_warp == 0) {")
  if not use_identity:
    lines.append(f"    parakeet_has = (parakeet_lane < {num_warps}) ? parakeet_sh_has[parakeet_lane] : 0;")
  for f_accs, f_sh, f_z in zip(acc_vars, sh_names, zeros, strict=True):
    for av, sh, z in zip(f_accs, f_sh, f_z, strict=True):
      lines.append(f"    {av.name} = (parakeet_lane < {num_warps}) ? {sh}[parakeet_lane] : {z};")
  w_offs = tuple(o for o in (1, 2, 4) if o < num_warps)
  if w_offs:
    emit_shfl_reduce(w_offs, num_warps, "    ", "b")
  lines.append("    if (parakeet_lane == 0) {")
  if has_checks:
    lines.append("      if (!parakeet_blk_fail) {")
    sp = "        "
  else:
    sp = "      "
  if plan.has_partials is not None:
    lines.append(f"{sp}{plan.has_partials.name}_d[blockIdx.x] = (parakeet_has != 0);")
  for pbuf, pbufs, f_accs in zip(plan.partials, plan.p_partials, acc_vars, strict=True):
    out0 = f_accs[0] if f_accs[0].type == pbuf.type.elt else ir.Cast(f_accs[0], pbuf.type.elt)
    lines.append(f"{sp}{pbuf.name}_d[blockIdx.x] = {em.expr(out0)};")
    for ci, pb in enumerate(pbufs):
      outc = f_accs[1 + ci] if f_accs[1 + ci].type == pb.type.elt else ir.Cast(f_accs[1 + ci], pb.type.elt)
      lines.append(f"{sp}{pb.name}_d[blockIdx.x] = {em.expr(outc)};")
  if has_checks:
    lines.append("      }")
  lines.append("    }")
  lines.append("  }")
  lines.append("}")

  dim = ("c", int(plan.nblocks.value)) if isinstance(plan.nblocks, ir.Const) else ("v", plan.nblocks.name)
  meta = {
    "bm": 1,
    "bn": 1,
    "bk": 1,
    "tm": 1,
    "tn": 1,
    "threads": threads,
    "shape": [("c", 1), dim],
  }
  written = {b.uid for b in plan.partials}
  for pbs in plan.p_partials:
    written.update(pb.uid for pb in pbs)
  if plan.has_partials is not None:
    written.add(plan.has_partials.uid)
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": meta},
  )


# ---------------------------------------------------------------------------
# Coalesced multi-block warp-ballot GPU stream compaction (IndexFilter)
# ---------------------------------------------------------------------------


def generate_block_filter_cuda_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
) -> KernelPlan | None:
  """Emit a coalesced multi-block warp-ballot CUDA count or write kernel for ``IndexFilter``."""
  plan = loop.block_filter
  if plan is None or not isinstance(plan.n, (ir.Const, ir.Var)):
    return None
  threads = plan.threads
  tile_items = plan.tile_items
  if threads <= 0 or threads > 256 or (threads & 31) != 0 or tile_items % threads != 0:
    return None
  ipt = tile_items // threads
  num_warps = threads // 32
  if num_warps < 1 or num_warps > 8:
    return None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  params = ["long long parakeet_total", "long long parakeet_csize"]
  params += [f"{em.ctype(v.type)} {v.name}" for v in scalars]
  params += ["int* parakeet_flag", "long long* parakeet_info"]
  params += [f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs]

  body_stmts = [t for t in plan.body if not isinstance(t, ir.ReleaseScope)]
  has_checks = any(isinstance(st, ir.Check) for st in ir.walk_stmts(body_stmts))
  declared = {v.uid for v in (*scalars, *bufs, plan.index)}

  lines: list[str] = [
    prelude,
    f'extern "C" __global__ PARAKEET_LAUNCH_BOUNDS({threads}, 2) void parakeet_kernel('
    + ",\n    ".join(params)
    + ") {",
    "  const int parakeet_tid = (int)threadIdx.x;",
    "  const int parakeet_warp = parakeet_tid >> 5;",
    "  const unsigned int parakeet_lane = (unsigned int)(parakeet_tid & 31);",
    f"  const long long parakeet_n = (long long)({em.expr(plan.n)});",
    f"  const long long parakeet_tile_base = (long long)blockIdx.x * {tile_items}LL;",
  ]
  if has_checks:
    lines.extend(
      (
        "  __shared__ int parakeet_blk_fail;",
        "  int parakeet_bf_failed = 0;",
        "  if (parakeet_tid == 0) parakeet_blk_fail = 0;",
        "  __syncthreads();",
      )
    )

  prev_goto = getattr(em, "_check_goto", None)
  prev_flag = getattr(em, "_check_fail_flag", None)

  if plan.mode == "count":
    lines.append(f"  __shared__ unsigned int parakeet_sh_cnt[{num_warps}];")
    lines.append("  unsigned int parakeet_cnt = 0u;")
    lines.append(f"  for (int parakeet_j = 0; parakeet_j < {ipt}; ++parakeet_j) {{")
    lines.append(
      f"    const long long {plan.index.name} = parakeet_tile_base + (long long)parakeet_j * {threads}LL + (long long)parakeet_tid;"
    )
    lines.append(f"    if ({plan.index.name} < parakeet_n) {{")
    if has_checks:
      em._check_goto = "parakeet_bf_fail"
      em._check_fail_flag = "parakeet_bf_failed"
    try:
      _emit_c_decl_locals_simple(em, body_stmts, declared, lines, "      ")
      em.block(body_stmts, lines, 3)
      lines.append(f"      if ({em.expr(plan.keep)}) parakeet_cnt += 1u;")
    finally:
      if has_checks:
        em._check_goto = prev_goto
        em._check_fail_flag = prev_flag
    lines.append("    }")
    lines.append("  }")
    if has_checks:
      lines.append("parakeet_bf_fail:;")
      lines.append("  if (parakeet_bf_failed) atomicExch(&parakeet_blk_fail, 1);")
    lines.append("  #pragma unroll")
    lines.append("  for (int parakeet_off = 16; parakeet_off > 0; parakeet_off >>= 1) {")
    lines.append("    parakeet_cnt += parakeet_shfl_down(parakeet_cnt, parakeet_off);")
    lines.append("  }")
    lines.append("  if (parakeet_lane == 0u) parakeet_sh_cnt[parakeet_warp] = parakeet_cnt;")
    lines.append("  __syncthreads();")
    lines.append("  if (parakeet_warp == 0) {")
    lines.append(f"    unsigned int parakeet_w = (parakeet_lane < {num_warps}u) ? parakeet_sh_cnt[parakeet_lane] : 0u;")
    for off in (4, 2, 1):
      if off < num_warps:
        lines.append(f"    parakeet_w += parakeet_shfl_down(parakeet_w, {off});")
    if has_checks:
      lines.append(
        f"    if (parakeet_lane == 0u && !parakeet_blk_fail) {plan.starts.name}_d[blockIdx.x] = (long long)parakeet_w;"
      )
    else:
      lines.append(f"    if (parakeet_lane == 0u) {plan.starts.name}_d[blockIdx.x] = (long long)parakeet_w;")
    lines.append("  }")
    lines.append("}")
    written = {plan.starts.uid}
  elif plan.mode == "write" and plan.out is not None:
    out_ct = em.ctype(plan.out.type.elt)
    lines.extend(
      (
        "  __shared__ long long parakeet_blk_off;",
        f"  __shared__ unsigned int parakeet_sh_wcnt[{num_warps}];",
        "  __shared__ unsigned int parakeet_step_tot;",
        f"  if (parakeet_tid == 0) parakeet_blk_off = {plan.starts.name}_d[blockIdx.x];",
        "  __syncthreads();",
      )
    )
    lines.append(f"  for (int parakeet_j = 0; parakeet_j < {ipt}; ++parakeet_j) {{")
    lines.append(
      f"    const long long {plan.index.name} = parakeet_tile_base + (long long)parakeet_j * {threads}LL + (long long)parakeet_tid;"
    )
    lines.append("    bool parakeet_keep = false;")
    guard = (
      f"{plan.index.name} < parakeet_n && !parakeet_bf_failed" if has_checks else f"{plan.index.name} < parakeet_n"
    )
    lines.append(f"    if ({guard}) {{")
    if has_checks:
      em._check_goto = "parakeet_bf_step_fail"
      em._check_fail_flag = "parakeet_bf_failed"
    try:
      _emit_c_decl_locals_simple(em, body_stmts, declared, lines, "      ")
      em.block(body_stmts, lines, 3)
      lines.append(f"      parakeet_keep = (bool)({em.expr(plan.keep)});")
    finally:
      if has_checks:
        em._check_goto = prev_goto
        em._check_fail_flag = prev_flag
    lines.append("    }")
    if has_checks:
      lines.append("parakeet_bf_step_fail:;")
      lines.append("    if (parakeet_bf_failed) { atomicExch(&parakeet_blk_fail, 1); parakeet_keep = false; }")
    lines.extend(
      (
        "    const unsigned int parakeet_mask = parakeet_ballot_sync(parakeet_keep ? 1 : 0);",
        "    const unsigned int parakeet_lo_mask = (parakeet_lane == 0u) ? 0u : ((1u << parakeet_lane) - 1u);",
        "    const unsigned int parakeet_loff = parakeet_popc32(parakeet_mask & parakeet_lo_mask);",
        "    if (parakeet_lane == 0u) parakeet_sh_wcnt[parakeet_warp] = parakeet_popc32(parakeet_mask);",
        "    __syncthreads();",
        "    if (parakeet_warp == 0) {",
        f"      unsigned int parakeet_wo = (parakeet_lane < {num_warps}u) ? parakeet_sh_wcnt[parakeet_lane] : 0u;",
        "      unsigned int parakeet_wx = parakeet_wo;",
      )
    )
    for off in (1, 2, 4):
      if off < num_warps:
        lines.append(f"      unsigned int parakeet_wy_{off} = parakeet_shfl_up(parakeet_wx, {off});")
        lines.append(f"      if (parakeet_lane >= {off}u) parakeet_wx += parakeet_wy_{off};")
    lines.extend(
      (
        f"      if (parakeet_lane == {num_warps - 1}u) parakeet_step_tot = parakeet_wx;",
        f"      if (parakeet_lane < {num_warps}u) parakeet_sh_wcnt[parakeet_lane] = parakeet_wx - parakeet_wo;",
        "    }",
        "    __syncthreads();",
        f"    if (parakeet_keep{(' && !parakeet_blk_fail' if has_checks else '')}) {{",
        f"      {plan.out.name}_d[parakeet_blk_off + (long long)(parakeet_sh_wcnt[parakeet_warp] + parakeet_loff)] = ({out_ct}){plan.index.name};",
        "    }",
        "    __syncthreads();",
        "    if (parakeet_tid == 0) parakeet_blk_off += (long long)parakeet_step_tot;",
        "    __syncthreads();",
        "  }",
        "}",
      )
    )
    written = {plan.out.uid}
  else:
    return None

  dim = ("c", int(plan.n.value)) if isinstance(plan.n, ir.Const) else ("v", plan.n.name)
  meta = {
    "bm": 1,
    "bn": tile_items,
    "bk": 1,
    "tm": 1,
    "tn": 1,
    "threads": threads,
    "shape": [("c", 1), dim],
  }
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": meta},
  )


# ---------------------------------------------------------------------------
# Coalesced multi-block SMEM-privatized GPU scatter (IndexScatter)
# ---------------------------------------------------------------------------


def generate_block_scatter_cuda_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
) -> KernelPlan | None:
  """Generate a coalesced multi-block CUDA scatter kernel with SMEM privatization.

  Supports arbitrary single- or multi-target associative+commutative scatters
  (including built-in atomic ops and arbitrary user-defined scalar ``Fold``
  combiners via ``atomicCAS``), ``where`` predicates, N-D iteration spaces,
  and deadlock-free ``ir.Check`` handling.  When ``dest_size <= max_bins`` and
  ``total >= dest_size * 4``, each CTA privatizes the histogram in shared memory
  and flushes only non-identity bins to global memory; otherwise the same kernel
  falls back directly to grid-stride global atomics with zero duplicate compilation.
  """
  plan = loop.block_scatter
  if plan is None or not plan.updates:
    return None
  threads = plan.threads
  smem_words = max(1, (plan.smem_bytes + 7) // 8)
  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  body_stmts = [t for t in plan.body if not isinstance(t, ir.ReleaseScope)]
  has_checks = any(isinstance(t, ir.Check) for t in ir.walk_stmts(body_stmts))

  params = ["long long parakeet_total", "long long parakeet_csize"]
  params += [f"{em.ctype(v.type)} {v.name}" for v in scalars]
  params += ["int* parakeet_flag", "long long* parakeet_info"]
  params += [f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs]

  lines = [
    prelude,
    'extern "C" __global__ void parakeet_kernel(' + ",\n    ".join(params) + ") {",
    "  const int parakeet_tid = (int)threadIdx.x;",
    f"  const long long parakeet_n = (long long)({em.expr(plan.total)});",
    f"  const long long parakeet_dsize = (long long)({em.expr(plan.dest_size)});",
    "  if (parakeet_n <= 0) return;",
    f"  const int parakeet_use_smem = (parakeet_dsize > 0 && parakeet_dsize <= {plan.max_bins}LL && parakeet_n >= parakeet_dsize * 4LL);",
    f"  __shared__ unsigned long long parakeet_sh_raw[{smem_words}];",
  ]
  if has_checks:
    lines.append("  __shared__ int parakeet_blk_fail;")
    lines.append("  if (parakeet_tid == 0) parakeet_blk_fail = 0;")

  # Deduplicate SMEM histograms when multiple updates accumulate into the same
  # destination buffer (e.g. fused multi-target edge source/target scatters).
  unique_slots: list[tuple[ir.ScatterUpdate, ir.Expr]] = []
  slot_of_upd: list[int] = []
  buf_to_slot: dict[int, int] = {}
  for u, ident in zip(plan.updates, plan.identities, strict=True):
    si = buf_to_slot.get(u.buf.uid)
    if si is None:
      si = len(unique_slots)
      buf_to_slot[u.buf.uid] = si
      unique_slots.append((u, ident))
    slot_of_upd.append(si)

  sh_vars: list[ir.Var] = []
  id_vars: list[ir.Var] = []
  lines.append("  long long parakeet_sh_off = 0;")
  for k, (u, ident) in enumerate(unique_slots):
    elt = u.buf.type.elt
    ct = em.ctype(elt)
    sh_v = ir.Var(f"parakeet_bsh_{k}", BufType(elt))
    id_v = ir.Var(f"parakeet_bsid_{k}", elt)
    sh_vars.append(sh_v)
    id_vars.append(id_v)
    lines.append(f"  {ct}* {em.data(sh_v)} = ({ct}*)((unsigned char*)parakeet_sh_raw + parakeet_sh_off);")
    lines.append(f"  parakeet_sh_off = (parakeet_sh_off + parakeet_dsize * (long long)sizeof({ct}) + 7LL) & ~7LL;")
    lines.append(f"  const {ct} {id_v.name} = ({ct})({em.expr(ident)});")

  lines.append("  if (parakeet_use_smem) {")
  lines.append(
    f"    for (long long parakeet_si = parakeet_tid; parakeet_si < parakeet_dsize; parakeet_si += {threads}) {{"
  )
  for sh_v, id_v in zip(sh_vars, id_vars, strict=True):
    lines.append(f"      {em.data(sh_v)}[parakeet_si] = {id_v.name};")
  lines.append("    }")
  lines.append("  }")
  lines.append("  __syncthreads();")

  declared: set[int] = {v.uid for v in (*scalars, *bufs, *plan.index)}
  _emit_c_decl_locals_simple(em, body_stmts, declared, lines, "  ")
  if has_checks:
    lines.append("  int parakeet_bs_failed = 0;")
  lines.append(f"  const long long parakeet_gstride = (long long)gridDim.x * (long long){threads};")
  lines.append(
    f"  for (long long parakeet_flat = (long long)blockIdx.x * (long long){threads} + (long long)parakeet_tid; "
    f"parakeet_flat < parakeet_n; parakeet_flat += parakeet_gstride) {{"
  )
  if len(plan.index) == 1:
    iv0 = plan.index[0]
    lines.append(f"    const {em.ctype(iv0.type)} {iv0.name} = ({em.ctype(iv0.type)})parakeet_flat;")
  else:
    lines.append("    long long parakeet_rem = parakeet_flat;")
    for ax in range(len(plan.index) - 1, 0, -1):
      iv = plan.index[ax]
      dim_c = em.expr(plan.shape[ax])
      lines.append(f"    const long long parakeet_d_{ax} = (long long)({dim_c});")
      lines.append(f"    const long long parakeet_q_{ax} = parakeet_cuda_floordiv(parakeet_rem, parakeet_d_{ax});")
      lines.append(
        f"    const {em.ctype(iv.type)} {iv.name} = ({em.ctype(iv.type)})(parakeet_rem - parakeet_q_{ax} * parakeet_d_{ax});"
      )
      lines.append(f"    parakeet_rem = parakeet_q_{ax};")
    iv0 = plan.index[0]
    lines.append(f"    const {em.ctype(iv0.type)} {iv0.name} = ({em.ctype(iv0.type)})parakeet_rem;")

  prev_goto = em._check_goto
  prev_flag = em._check_fail_flag
  if has_checks:
    em._check_goto = "parakeet_bs_fail"
    em._check_fail_flag = "parakeet_bs_failed"
    lines.append("    {")
  try:
    em.block(body_stmts, lines, 2)
    pos_v = ir.Var("parakeet_bs_pos", Int64)
    val_vars = [ir.Var(f"parakeet_bs_v_{k}", u.buf.type.elt) for k, u in enumerate(plan.updates)]
    if plan.where is not None:
      lines.append(f"    if ({em.expr(plan.where)}) {{")
      pad = "      "
    else:
      pad = "    "
    need_shared_pos = any(u.target is None for u in plan.updates)
    if need_shared_pos:
      lines.append(f"{pad}const long long {pos_v.name} = (long long)({em.expr(plan.target)});")
    upd_pos_vars: list[ir.Var] = []
    for k, u in enumerate(plan.updates):
      if u.target is None:
        upd_pos_vars.append(pos_v)
      else:
        upv = ir.Var(f"parakeet_bs_pos_{k}", Int64)
        lines.append(f"{pad}const long long {upv.name} = (long long)({em.expr(u.target)});")
        upd_pos_vars.append(upv)
    for u, vv in zip(plan.updates, val_vars, strict=True):
      ct = em.ctype(u.buf.type.elt)
      lines.append(f"{pad}const {ct} {vv.name} = ({ct})({em.expr(u.value)});")
    lines.append(f"{pad}if (parakeet_use_smem) {{")
    for k, (u, upv, vv) in enumerate(zip(plan.updates, upd_pos_vars, val_vars, strict=True)):
      ct = em.ctype(u.buf.type.elt)
      st_sh = ir.Store(sh_vars[slot_of_upd[k]], upv, vv, atomic=u.op, atomic_fold=u.fold)
      if not emit_cuda_atomic_store(em, st_sh, ct, vv.name, lines, pad + "  "):
        return None
    lines.append(f"{pad}}} else {{")
    for u, upv, vv in zip(plan.updates, upd_pos_vars, val_vars, strict=True):
      ct = em.ctype(u.buf.type.elt)
      st_gl = ir.Store(u.buf, upv, vv, atomic=u.op, atomic_fold=u.fold)
      if not emit_cuda_atomic_store(em, st_gl, ct, vv.name, lines, pad + "  "):
        return None
    lines.append(f"{pad}}}")
    if plan.where is not None:
      lines.append("    }")
  finally:
    if has_checks:
      em._check_goto = prev_goto
      em._check_fail_flag = prev_flag
  if has_checks:
    lines.append("    }")
    lines.append("parakeet_bs_fail:;")
    lines.append("    if (parakeet_bs_failed) { atomicExch(&parakeet_blk_fail, 1); break; }")
  lines.append("  }")

  # Flush SMEM histograms to global destination buffers (non-identity bins only)
  lines.append("  if (parakeet_use_smem) {")
  lines.append("    __syncthreads();")
  fpad = "    "
  if has_checks:
    lines.append("    if (!parakeet_blk_fail) {")
    fpad = "      "
  bi_v = ir.Var("parakeet_bi", Int64)
  lines.append(
    f"{fpad}for (long long {bi_v.name} = parakeet_tid; {bi_v.name} < parakeet_dsize; {bi_v.name} += {threads}) {{"
  )
  for k, ((u, _ident), sh_v, id_v) in enumerate(zip(unique_slots, sh_vars, id_vars, strict=True)):
    elt = u.buf.type.elt
    ct = em.ctype(elt)
    bv_v = ir.Var(f"parakeet_bv_{k}", elt)
    lines.append(f"{fpad}  const {ct} {bv_v.name} = {em.data(sh_v)}[{bi_v.name}];")
    if u.op == "fold" and elt.is_float:
      bits_ty = "unsigned int" if elt.itemsize == 4 else "unsigned long long"
      lines.append(f"{fpad}  union {{ {ct} v; {bits_ty} b; }} parakeet_fu_v_{k}, parakeet_fu_i_{k};")
      lines.append(f"{fpad}  parakeet_fu_v_{k}.v = {bv_v.name}; parakeet_fu_i_{k}.v = {id_v.name};")
      lines.append(f"{fpad}  if (parakeet_fu_v_{k}.b != parakeet_fu_i_{k}.b) {{")
    else:
      lines.append(f"{fpad}  if ({bv_v.name} != {id_v.name}) {{")
    st_fl = ir.Store(u.buf, bi_v, bv_v, atomic=u.op, atomic_fold=u.fold)
    if not emit_cuda_atomic_store(em, st_fl, ct, bv_v.name, lines, fpad + "    "):
      return None
    lines.append(f"{fpad}  }}")
  lines.append(f"{fpad}}}")
  if has_checks:
    lines.append("    }")
  lines.append("  }")
  lines.append("}")

  dim = ("c", int(plan.nblocks.value)) if isinstance(plan.nblocks, ir.Const) else ("v", plan.nblocks.name)
  meta = {
    "bm": 1,
    "bn": 1,
    "bk": 1,
    "tm": 1,
    "tn": 1,
    "threads": threads,
    "shape": [("c", 1), dim],
  }
  written = {u.buf.uid for u in plan.updates}
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": meta, "block_scatter": True},
  )


__all__ = [
  "CUDA_ATOMIC_CAS_TYPES",
  "CUDA_ATOMIC_INT_TYPES",
  "CUDA_ATOMIC_OPS",
  "canonical_atomic_op",
  "emit_cuda_atomic_cas_monoid",
  "emit_cuda_atomic_store",
  "generate_block_filter_cuda_kernel",
  "generate_block_reduce_cuda_kernel",
  "generate_block_scatter_cuda_kernel",
  "generate_chained_scan_cuda_kernel",
  "generate_column_reduce_cuda_kernel_general",
  "generate_row_scatter_cuda_kernel",
  "generate_warp_reduce_cuda_kernel_general",
  "generate_warp_reduce_metal_kernel",
]
