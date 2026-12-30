"""Thin stateless CUDA C++ & C++17 Simulator emitter over verified :mod:`kernel_ir` (#761).

Consumes verified :class:`~parakeet.backends.kernel_ir.KernelFn` trees and prints
exact CUDA C++ source that compiles cleanly under both NVRTC/NVCC (``sm_70`` through
``sm_121a``) and ``PARAKEET_CUDA_SIMULATE=1`` host C++17 compilation.  Also hosts
the shared C-family statement printer dialect hooks reused by
:mod:`parakeet.backends.kernel_emit_metal` and portable atomic/monoid helpers.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..ndtypes import CUDA_ATOMIC_ADD_TYPES, BufType, Float32, ScalarType
from ..syntax import ir
from ..syntax.clone import Cloner
from ..transforms.lowering import identity as fold_identity
from ..transforms.tiling import FoldMonoidInfo, analyze_fold_monoid
from .cfamily import _CMP, CFamilyEmitter, Unsupported, defined_vars
from .device import KernelPlan
from .kernel_ir import (
  AntiDiagonalWavefront,
  AssignStmt,
  AtomicStoreStmt,
  BlockScope,
  BufferArg,
  BuiltinThreadIds,
  CheckGuardBlock,
  CoopIndexMap,
  CpAsyncCommit,
  CpAsyncCopy,
  CpAsyncWait,
  DecoupledLookbackStep,
  EpochBarrier,
  EpochBarrierArg,
  ErrorFlagArg,
  FailCheckStmt,
  FloatBitNeIf,
  FoldCombineStmt,
  ForLoop,
  GridStrideLoop,
  IfBranch,
  IRStmtBlock,
  IssueScope,
  KernelFn,
  KernelParam,
  KernelStmt,
  LocalArrayDecl,
  LocalDeclsForIR,
  MegakernelStage,
  MegakernelTaskTape,
  PackedNullUnpack,
  PageCounterArg,
  PageCounterBarrier,
  ReturnGuard,
  ScalarArg,
  ScalarDecl,
  ScopeGuard,
  SharedArrayDecl,
  SmemPtrCast,
  SmemSliceDecl,
  SyncThreads,
  TensorMapArg,
  UnravelCoordsStmt,
  WarpBallotStep,
  WarpInclusiveScan,
  WarpReduce,
  WarpShuffleBroadcast,
  WarpShuffleReduce,
  WhileLoop,
  WorkQueueArg,
)
from .kernel_semantics import (
  analyze_for_loop,
  analyze_scope_guard,
  resolve_epoch_barrier_sync,
  resolve_page_counter_sync,
)
from .kernel_verify import verify_kernel_ir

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


def c_zero_literal(em: CFamilyEmitter, t: ScalarType) -> str:
  """Return a typed C zero literal for scalar type ``t``."""
  if t.name == "bool":
    return "false"
  return f"({em.ctype(t)})0"


def c_identity_literal(em: CFamilyEmitter, op: str, t: ScalarType) -> str:
  """Return the identity literal for primitive associative op ``op`` on type ``t``."""
  c = fold_identity(op, t)
  assert c is not None
  return em.expr(c)


def emit_c_decl_locals_simple(
  em: CFamilyEmitter,
  stmts: Sequence[ir.Stmt],
  declared: set[int] | frozenset[int],
  lines: list[str],
  pad: str,
) -> None:
  """Declare scalar locals defined in ``stmts`` not already present in ``declared``."""
  for uid, v in sorted(defined_vars(list(stmts), into_parloops=True).items()):
    if uid in declared:
      continue
    if isinstance(v.type, BufType):
      raise Unsupported("local buffer inside GPU kernel")
    ct = em.ctype(v.type)
    lines.append(f"{pad}{ct} {v.name} = {c_zero_literal(em, v.type)};")


def emit_c_unravel_coords(
  em: CFamilyEmitter,
  flat_name: str,
  indices: tuple[ir.Var, ...],
  shape: tuple[ir.Expr, ...],
  lines: list[str],
  pad: str,
  *,
  idx_t: str = "long long",
  lit_sfx: str = "LL",
  use_floordiv: bool = False,
) -> None:
  """Unravel ``flat_name`` into row-major coordinates ``indices`` over ``shape``."""
  if len(indices) == 1:
    iv0 = indices[0]
    if use_floordiv:
      ct = em.ctype(iv0.type)
      lines.append(f"{pad}const {ct} {iv0.name} = ({ct}){flat_name};")
    else:
      lines.append(f"{pad}const {idx_t} {iv0.name} = {flat_name};")
    return
  if use_floordiv:
    lines.append(f"{pad}{idx_t} parakeet_rem = {flat_name};")
    for ax in range(len(indices) - 1, 0, -1):
      iv = indices[ax]
      dim_c = em.expr(shape[ax])
      lines.append(f"{pad}const {idx_t} parakeet_d_{ax} = ({idx_t})({dim_c});")
      lines.append(f"{pad}const {idx_t} parakeet_q_{ax} = parakeet_cuda_floordiv(parakeet_rem, parakeet_d_{ax});")
      ct = em.ctype(iv.type)
      lines.append(f"{pad}const {ct} {iv.name} = ({ct})(parakeet_rem - parakeet_q_{ax} * parakeet_d_{ax});")
      lines.append(f"{pad}parakeet_rem = parakeet_q_{ax};")
    iv0 = indices[0]
    ct0 = em.ctype(iv0.type)
    lines.append(f"{pad}const {ct0} {iv0.name} = ({ct0})parakeet_rem;")
    return
  dims = [em.expr(d) for d in shape]
  lines.append(f"{pad}{idx_t} parakeet_coord = {flat_name};")
  for axis in reversed(range(1, len(indices))):
    stride = f"(({dims[axis]}) > 0 ? ({dims[axis]}) : 1{lit_sfx})"
    lines.append(f"{pad}const {idx_t} {indices[axis].name} = parakeet_coord % {stride};")
    lines.append(f"{pad}parakeet_coord /= {stride};")
  lines.append(f"{pad}const {idx_t} {indices[0].name} = parakeet_coord;")


def emit_c_fold_combine(
  em: CFamilyEmitter,
  f: ir.Fold,
  info: FoldMonoidInfo,
  acc_vars: Sequence[ir.Var],
  rhs_vars: Sequence[ir.Var],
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

  # Exact branchless 1-exp lowering for any fold symbolically proven to be online_lse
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
  emit_c_decl_locals_simple(em, c_block, param_uids, lines, inner_pad)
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


# ---------------------------------------------------------------------------
# Portable CUDA & Host Atomic Helpers (Hardware Atomics + General Fold CAS)
# ---------------------------------------------------------------------------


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
  emit_c_fold_combine(em, fold, info, [v_old], [v_rhs], out, pad + "    ")
  out.append(f"{pad}    parakeet_u_out.v = {v_old.name};")
  out.append(f"{pad}    if (parakeet_u_out.b == parakeet_ass_b) break;")
  out.append(f"{pad}    parakeet_old_b = atomicCAS(parakeet_aptr, parakeet_ass_b, parakeet_u_out.b);")
  out.append(f"{pad}  }} while (parakeet_old_b != parakeet_ass_b);")
  out.append(f"{pad}}}")
  return True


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
  is_fold = s.atomic == "fold" and s.atomic_fold is not None
  if is_fold:
    info = analyze_fold_monoid(s.atomic_fold)
    if not info.associative or s.atomic_fold.carries or ename not in CUDA_ATOMIC_CAS_TYPES:
      return False
  else:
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
  v_old = ir.Var("parakeet_hmold" if is_fold else "parakeet_haold", elt)
  v_rhs = ir.Var("parakeet_hmrhs" if is_fold else "parakeet_harhs", elt)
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
  if is_fold:
    emit_c_fold_combine(em, s.atomic_fold, info, [v_old], [v_rhs], out, pad + "    ")
    out.append(f"{pad}    memcpy(&parakeet_new_b, &{v_old.name}, {nbytes});")
  else:
    comb_e = em.expr(ir.Prim(op, (v_old, v_rhs), elt))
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


# ---------------------------------------------------------------------------
# Anti-Diagonal Wavefront Expression Printer
# ---------------------------------------------------------------------------


class _WavefrontExprPrinter:
  """Rewrites classified ``Load``s from ``prev``/``curr`` to 3-ring anti-diagonal SMEM buffers."""

  def __init__(
    self,
    em: CFamilyEmitter,
    wf: AntiDiagonalWavefront,
    prev_d: str,
    d1_r: str,
    d2_r: str,
    left_cur_expr: str,
    left_prev_expr: str,
  ) -> None:
    self.em = em
    self.wf = wf
    self.prev_d = prev_d
    self.d1_r = d1_r
    self.d2_r = d2_r
    self.left_cur_expr = left_cur_expr
    self.left_prev_expr = left_prev_expr

  def expr(self, e: ir.Expr) -> str:
    kind = self.wf.load_kinds.get(id(e))
    if kind is not None:
      assert isinstance(e, ir.Load)
      j = self.wf.j_var.name
      if kind == "prev_j":
        return f"((parakeet_wf_ii == 0LL) ? {self.prev_d}[{j}] : {self.d1_r}[{j}])"
      if kind == "curr_jm1":
        return f"((parakeet_wf_jj == 0LL) ? ({self.left_cur_expr}) : {self.d1_r}[{j} - 1LL])"
      if kind == "prev_jm1":
        return (
          f"((parakeet_wf_ii == 0LL) ? {self.prev_d}[{j} - 1LL] : "
          f"((parakeet_wf_jj == 0LL) ? ({self.left_prev_expr}) : {self.d2_r}[{j} - 1LL]))"
        )
    if isinstance(e, ir.Const):
      return self.em.const(e)
    if isinstance(e, ir.Var):
      return self.em.var(e)
    if isinstance(e, ir.Load):
      return f"{self.em.data(e.buf)}[{self.expr(e.index)}]"
    if isinstance(e, ir.Cast):
      src, dst = e.arg.type, e.type
      x = self.expr(e.arg)
      if src.name == dst.name:
        return x
      x = self.em.unpack(x, src)
      if dst.low_precision:
        return self.em.pack(x, dst, src)
      ct = self.em.ctype(dst)
      if dst.kind == "b":
        return f"({x} != 0)"
      if src.kind == "f" and dst.kind in "iu":
        return self.em.float_to_int(x, src, dst)
      return f"(({ct}){x})"
    if isinstance(e, ir.Prim):
      if not any(id(x) in self.wf.load_kinds for x in ir.walk_expr(e)):
        return self.em.expr(e)
      op, t = e.op, e.type
      args = [self.em.unpack(self.expr(a), a.type) for a in e.args]
      if t.low_precision:
        t = Float32
      ct = self.em.ctype(t)
      if op in _CMP:
        res = f"({args[0]} {_CMP[op]} {args[1]})"
      elif op == "and":
        res = f"({args[0]} && {args[1]})"
      elif op == "or":
        res = f"({args[0]} || {args[1]})"
      elif op == "not":
        res = f"(!{args[0]})"
      elif op == "select":
        res = f"({args[0]} ? {args[1]} : {args[2]})"
      elif t.kind == "f":
        res = self.em.float_prim(op, args, t)
      else:
        res = self.em.int_prim(op, args, t, ct)
      return self.em.pack(res, e.type)
    return self.em.expr(e)

  def emit_block(self, stmts: Sequence[ir.Stmt], out: list[str], indent: int, cur_r: str, curr_d: str) -> None:
    pad = "  " * indent
    for s in stmts:
      if isinstance(s, ir.Assign):
        out.append(f"{pad}{s.var.name} = {self.expr(s.value)};")
      elif isinstance(s, ir.Store) and id(s) == self.wf.store_stmt_id:
        ct = self.em.ctype(self.wf.curr_buf.type.elt)
        j = self.wf.j_var.name
        val = self.expr(s.value)
        out.append(f"{pad}{{")
        out.append(f"{pad}  const {ct} parakeet_wf_v = ({ct})({val});")
        out.append(f"{pad}  {cur_r}[{j}] = parakeet_wf_v;")
        out.append(f"{pad}  if (parakeet_wf_ii == parakeet_wf_M - 1LL) {{")
        out.append(f"{pad}    {self.prev_d}[{j}] = parakeet_wf_v;")
        out.append(f"{pad}    {curr_d}[{j}] = parakeet_wf_v;")
        out.append(f"{pad}  }}")
        out.append(f"{pad}}}")
      elif isinstance(s, ir.If):
        out.append(f"{pad}if ({self.expr(s.cond)}) {{")
        self.emit_block(s.then, out, indent + 1, cur_r, curr_d)
        if s.orelse:
          out.append(f"{pad}}} else {{")
          self.emit_block(s.orelse, out, indent + 1, cur_r, curr_d)
        out.append(f"{pad}}}")
      elif isinstance(s, ir.Check):
        eid = self.em.error_id(s.err)
        args = [self.expr(a) for a in s.args[:4]]
        args += ["0"] * (4 - len(args))
        args = [f"(long long)({a})" for a in args]
        out.append(
          f"{pad}if (!({self.expr(s.cond)})) "
          f"{{ parakeet_fail(parakeet_flag, parakeet_info, {eid}, {', '.join(args)}); return; }}"
        )
      elif isinstance(s, (ir.Comment, ir.ReleaseScope)):
        continue
      else:
        self.em.stmt(s, out, indent)


# ---------------------------------------------------------------------------
# Shared C-Family KernelIR Statement Printer (CUDA + Metal Dialects)
# ---------------------------------------------------------------------------


def _format_expr(em: CFamilyEmitter, e: int | str | ir.Expr) -> str:
  if isinstance(e, str):
    return e
  if isinstance(e, int):
    return str(e)
  return em.expr(e)


def _emit_named_combine(
  em: CFamilyEmitter,
  f: ir.Fold,
  info: FoldMonoidInfo,
  acc_vars: Sequence[ir.Var],
  rhs_vars: Sequence[ir.Var],
  lhs_names: Sequence[str],
  rhs_names: Sequence[str],
  dst_names: Sequence[str],
  lines: list[str],
  pad: str,
) -> None:
  for av, ln in zip(acc_vars, lhs_names, strict=True):
    lines.append(f"{pad}{av.name} = {ln};")
  for rv, rn in zip(rhs_vars, rhs_names, strict=True):
    lines.append(f"{pad}{rv.name} = {rn};")
  emit_c_fold_combine(em, f, info, acc_vars, rhs_vars, lines, pad)
  for dn, av in zip(dst_names, acc_vars, strict=True):
    lines.append(f"{pad}{dn} = {av.name};")


def emit_cfamily_stmt(
  st: KernelStmt,
  em: CFamilyEmitter,
  lines: list[str],
  indent: int,
  epoch_params: dict[str, EpochBarrierArg],
  *,
  page_params: dict[str, PageCounterArg] | None = None,
  dialect: str = "cuda",
) -> None:
  """Print one :class:`KernelStmt` in ``"cuda"`` or ``"metal"`` C-family syntax."""
  pad = "  " * indent
  is_metal = dialect == "metal"
  idx_t = "long" if is_metal else "long long"
  lit_sfx = "L" if is_metal else "LL"
  shfl_down = "simd_shuffle_down" if is_metal else "parakeet_shfl_down"
  shfl_bcast = "simd_broadcast" if is_metal else "parakeet_shfl_bcast"
  lane_zero_lit = "0u" if is_metal else "0"

  if isinstance(st, IRStmtBlock):
    em.block(list(st.stmts), lines, indent)
    return

  if isinstance(st, LocalDeclsForIR):
    emit_c_decl_locals_simple(em, st.stmts, st.declared_uids, lines, pad)
    return

  if isinstance(st, BuiltinThreadIds):
    if is_metal:
      if st.need_blk:
        lines.append(f"{pad}const long {st.blk_name} = (long)parakeet_tgp.x;")
      if st.need_tid:
        lines.append(f"{pad}const int {st.tid_name} = (int)parakeet_lid;")
      # parakeet_wid and parakeet_lane are Metal kernel parameters
    else:
      if st.need_blk:
        lines.append(f"{pad}const long long {st.blk_name} = (long long)blockIdx.x;")
      if st.need_tid:
        lines.append(f"{pad}const int {st.tid_name} = (int)threadIdx.x;")
      if st.need_wid:
        src = st.tid_name if st.need_tid else "((int)threadIdx.x)"
        lines.append(f"{pad}const int {st.wid_name} = {src} >> 5;")
      if st.need_lane:
        src = st.tid_name if st.need_tid else "((int)threadIdx.x)"
        if st.lane_unsigned:
          lines.append(f"{pad}const unsigned int {st.lane_name} = (unsigned int)({src} & 31);")
        else:
          lines.append(f"{pad}const int {st.lane_name} = {src} & 31;")
    return

  if isinstance(st, ScalarDecl):
    vtype = st.scalar_type if st.scalar_type is not None else (st.var.type if isinstance(st.var, ir.Var) else None)
    assert vtype is not None, "ScalarDecl requires ir.Var or explicit scalar_type"
    vname = st.var.name if isinstance(st.var, ir.Var) else st.var
    ct = em.ctype(vtype)
    const_q = "const " if st.const else ""
    if st.raw_c_init is not None:
      init_s = st.raw_c_init
    elif st.init_expr is not None:
      init_s = em.expr(st.init_expr)
    else:
      init_s = c_zero_literal(em, vtype)
    lines.append(f"{pad}{const_q}{ct} {vname} = {init_s};")
    return

  if isinstance(st, AssignStmt):
    rhs_s = _format_expr(em, st.rhs)
    if st.decl_type is not None:
      if isinstance(st.decl_type, ScalarType):
        ct = em.ctype(st.decl_type)
      elif st.decl_type == "idx_t":
        ct = idx_t
      else:
        ct = st.decl_type
      const_q = "const " if st.const else ""
      lines.append(f"{pad}{const_q}{ct} {st.lhs} = {rhs_s};")
    else:
      lines.append(f"{pad}{st.lhs} = {rhs_s};")
    return

  if isinstance(st, SharedArrayDecl):
    ct = em.ctype(st.elt_type)
    space = "threadgroup" if is_metal else "__shared__"
    align_q = f"__align__({st.align_bytes}) " if (st.align_bytes > 0 and not is_metal) else ""
    if st.count is None:
      lines.append(f"{pad}{space} {align_q}{ct} {st.name};")
    else:
      lines.append(f"{pad}{space} {align_q}{ct} {st.name}[{st.count}];")
    return

  if isinstance(st, LocalArrayDecl):
    ct = em.ctype(st.elt_type)
    lines.append(f"{pad}{ct} {st.name}[{st.count}];")
    return

  if isinstance(st, SmemPtrCast):
    ct = em.ctype(st.buf.type.elt)
    mask = max(1, st.align_bytes) - 1
    lines.append(f"{pad}{ct}* {em.data(st.buf)} = ({ct}*)((unsigned char*){st.raw_buf_name} + {st.offset_var});")
    lines.append(
      f"{pad}{st.offset_var} = ({st.offset_var} + {st.count_var} * ({idx_t})sizeof({ct}) + {mask}{lit_sfx}) & ~{mask}{lit_sfx};"
    )
    return

  if isinstance(st, SmemSliceDecl):
    ct = em.ctype(st.buf.type.elt)
    align_mask = max(1, st.align_bytes) - 1
    lines.append(f"{pad}{ct}* {st.buf.name}_d = ({ct}*)(parakeet_smem_ptr + parakeet_smem_off);")
    lines.append(f"{pad}{{")
    lines.append(f"{pad}  const long long parakeet_cnt = (long long)({em.expr(st.count_expr)});")
    if st.zero_init:
      zlit = c_zero_literal(em, st.buf.type.elt)
      lines.append(
        f"{pad}  for (long long parakeet_zi = (long long)parakeet_tid; parakeet_zi < parakeet_cnt; "
        f"parakeet_zi += (long long)blockDim.x) {{ {st.buf.name}_d[parakeet_zi] = {zlit}; }}"
      )
    lines.append(f"{pad}  const size_t parakeet_nb = (size_t)(parakeet_cnt > 0LL ? parakeet_cnt : 0LL) * sizeof({ct});")
    lines.append(f"{pad}  parakeet_smem_off += (parakeet_nb + {align_mask}u) & ~((size_t){align_mask}u);")
    lines.append(f"{pad}}}")
    return

  if isinstance(st, UnravelCoordsStmt):
    emit_c_unravel_coords(
      em,
      st.flat_var,
      st.index_vars,
      st.shape,
      lines,
      pad,
      idx_t=idx_t,
      lit_sfx=lit_sfx,
      use_floordiv=st.use_floordiv,
    )
    return

  if isinstance(st, AtomicStoreStmt):
    ct = em.ctype(st.store.buf.type.elt)
    val_s = _format_expr(em, st.value_expr) if st.value_expr is not None else em.expr(st.store.value)
    if not emit_cuda_atomic_store(em, st.store, ct, val_s, lines, pad):
      raise Unsupported(f"unsupported atomic store op `{st.store.atomic}` on {st.store.buf.type.elt.name}")
    return

  if isinstance(st, FoldCombineStmt):
    emit_c_fold_combine(
      em,
      st.fold,
      st.info,  # type: ignore[arg-type]
      st.acc_vars,
      st.rhs_vars,
      lines,
      pad,
      index_tiebreak=st.index_tiebreak,
      unit_rhs=st.unit_rhs,
    )
    return

  if isinstance(st, FailCheckStmt):
    eid = em.error_id(st.err)
    c_args = [f"({idx_t})({em.expr(a)})" for a in st.args[:4]]
    c_args += [f"0{lit_sfx}"] * (4 - len(c_args))
    fail_call = f"parakeet_fail(parakeet_flag, parakeet_info, {eid}, {', '.join(c_args)});"
    if st.cond_expr is not None:
      extra_s = f" {st.extra_on_fail}" if st.extra_on_fail else ""
      ret_s = " return;" if st.do_return else ""
      lines.append(f"{pad}if (!({_format_expr(em, st.cond_expr)})) {{ {fail_call}{extra_s}{ret_s} }}")
    else:
      if st.guard_expr:
        lines.append(f"{pad}if ({st.guard_expr}) {fail_call}")
      else:
        lines.append(f"{pad}{fail_call}")
      if st.do_return:
        lines.append(f"{pad}return;")
    return

  if isinstance(st, CheckGuardBlock):
    prev_goto = getattr(em, "_check_goto", None)
    prev_flag = getattr(em, "_check_fail_flag", None)
    em._check_goto = st.fail_label
    em._check_fail_flag = st.fail_flag_var
    if st.wrap_block:
      lines.append(f"{pad}{{")
    try:
      for sub in st.body:
        emit_cfamily_stmt(sub, em, lines, indent + (1 if st.wrap_block else 0), epoch_params, dialect=dialect)
    finally:
      em._check_goto = prev_goto
      em._check_fail_flag = prev_flag
    if st.wrap_block:
      lines.append(f"{pad}}}")
    lines.append(f"{st.fail_label}:;")
    upd = f"atomicExch(&{st.blk_fail_smem}, 1);" if st.atomic_blk_fail else f"{st.blk_fail_smem} = 1;"
    if st.break_on_fail or st.post_stmts:
      lines.append(f"{pad}if ({st.fail_flag_var}) {{")
      lines.append(f"{pad}  {upd}")
      for ps in st.post_stmts:
        emit_cfamily_stmt(ps, em, lines, indent + 1, epoch_params, dialect=dialect)
      if st.break_on_fail:
        lines.append(f"{pad}  break;")
      lines.append(f"{pad}}}")
    else:
      lines.append(f"{pad}if ({st.fail_flag_var}) {upd}")
    return

  if isinstance(st, FloatBitNeIf):
    elt = st.val_var.type
    ct = em.ctype(elt)
    bits_ty = "unsigned int" if elt.itemsize == 4 else "unsigned long long"
    lines.append(f"{pad}union {{ {ct} v; {bits_ty} b; }} parakeet_fu_v_{st.tag}, parakeet_fu_i_{st.tag};")
    lines.append(f"{pad}parakeet_fu_v_{st.tag}.v = {st.val_var.name}; parakeet_fu_i_{st.tag}.v = {st.id_var.name};")
    lines.append(f"{pad}if (parakeet_fu_v_{st.tag}.b != parakeet_fu_i_{st.tag}.b) {{")
    for sub in st.body:
      emit_cfamily_stmt(sub, em, lines, indent + 1, epoch_params, dialect=dialect)
    lines.append(f"{pad}}}")
    return

  if isinstance(st, SyncThreads):
    if is_metal:
      lines.append(f"{pad}threadgroup_barrier(mem_flags::mem_threadgroup);")
    elif st.scope == IssueScope.CTA_PAIR_2SM:
      lines.append(f"{pad}parakeet_cluster_sync();")
    else:
      lines.append(f"{pad}__syncthreads();")
    return

  if isinstance(st, ReturnGuard):
    lines.append(f"{pad}if ({_format_expr(em, st.cond_expr)}) return;")
    return

  if isinstance(st, ScopeGuard):
    sg_plan = analyze_scope_guard(st)
    if sg_plan.mode == "explicit_pred":
      assert sg_plan.pred_expr is not None
      cond = _format_expr(em, sg_plan.pred_expr)
    elif sg_plan.mode == "lane_id":
      cond = f"parakeet_lane == {sg_plan.lane_id}{'u' if is_metal else ''}"
    elif sg_plan.mode == "elected_leader":
      cond = "parakeet_elect_one_sync()"
    else:
      cond = f"parakeet_tid == {sg_plan.lane_id}"
    lines.append(f"{pad}if ({cond}) {{")
    for sub in st.body:
      emit_cfamily_stmt(sub, em, lines, indent + 1, epoch_params, page_params=page_params, dialect=dialect)
    lines.append(f"{pad}}}")
    return

  if isinstance(st, BlockScope):
    lines.append(f"{pad}{{")
    for sub in st.body:
      emit_cfamily_stmt(sub, em, lines, indent + 1, epoch_params, page_params=page_params, dialect=dialect)
    lines.append(f"{pad}}}")
    return

  if isinstance(st, IfBranch):
    lines.append(f"{pad}if ({_format_expr(em, st.cond)}) {{")
    for sub in st.then_body:
      emit_cfamily_stmt(sub, em, lines, indent + 1, epoch_params, page_params=page_params, dialect=dialect)
    if st.else_body:
      lines.append(f"{pad}}} else {{")
      for sub in st.else_body:
        emit_cfamily_stmt(sub, em, lines, indent + 1, epoch_params, page_params=page_params, dialect=dialect)
    lines.append(f"{pad}}}")
    return

  if isinstance(st, WhileLoop):
    lines.append(f"{pad}for (;;) {{")
    for sub in st.body:
      emit_cfamily_stmt(sub, em, lines, indent + 1, epoch_params, page_params=page_params, dialect=dialect)
    lines.append(f"{pad}}}")
    return

  if isinstance(st, ForLoop):
    loop_plan = analyze_for_loop(st)
    vname = loop_plan.var_name
    start_s = _format_expr(em, st.start)
    stop_s = _format_expr(em, st.stop)
    step_s = _format_expr(em, st.step)
    cmp_asc = "<=" if loop_plan.inclusive else "<"
    cmp_desc = ">=" if loop_plan.inclusive else ">"
    if loop_plan.step_kind == "const_pos":
      cond = f"{vname} {cmp_asc} {stop_s}"
      inc = f"++{vname}" if loop_plan.step_const == 1 else f"{vname} += {step_s}"
    elif loop_plan.step_kind == "const_neg":
      cond = f"{vname} {cmp_desc} {stop_s}"
      inc = f"--{vname}" if loop_plan.step_const == -1 else f"{vname} += {step_s}"
    elif loop_plan.step_kind == "const_zero":
      cond = "false"
      inc = f"{vname} += {step_s}"
    elif loop_plan.step_kind == "known_pos_dynamic":
      cond = f"{vname} {cmp_asc} {stop_s}"
      inc = f"{vname} += {step_s}"
    elif loop_plan.step_kind in ("compound_div", "compound_shr"):
      cond = f"{vname} {cmp_desc} {stop_s}"
      inc = f"{vname} {st.step}"
    elif loop_plan.step_kind == "compound_shl":
      cond = f"{vname} {cmp_asc} {stop_s}"
      inc = f"{vname} {st.step}"
    elif loop_plan.step_kind == "invalid_compound":
      cond = "false"
      inc = f"{vname} {st.step}"
    else:
      cond = (
        f"(({step_s}) > 0 ? ({vname} {cmp_asc} ({stop_s})) : ((({step_s}) < 0) && ({vname} {cmp_desc} ({stop_s}))))"
      )
      inc = f"{vname} += {step_s}"
    if not is_metal:
      if st.unroll is True:
        lines.append(f"{pad}#pragma unroll")
      elif isinstance(st.unroll, int) and st.unroll > 0:
        lines.append(f"{pad}#pragma unroll {st.unroll}")
    decl_prefix = ""
    if st.declare_var:
      vt = st.var_type or (st.var.type if isinstance(st.var, ir.Var) else None)
      decl_prefix = f"{em.ctype(vt)} " if vt is not None else f"{idx_t} "
    lines.append(f"{pad}for ({decl_prefix}{vname} = {start_s}; {cond}; {inc}) {{")
    for lv in st.local_decls:
      lines.append(f"{pad}  {em.ctype(lv.type)} {lv.name} = {c_zero_literal(em, lv.type)};")
    for sub in st.body:
      emit_cfamily_stmt(sub, em, lines, indent + 1, epoch_params, page_params=page_params, dialect=dialect)
    lines.append(f"{pad}}}")
    return

  if isinstance(st, GridStrideLoop):
    tot_s = _format_expr(em, st.total_expr)
    if st.warp_level:
      shift = st.subgroup_size.bit_length() - 1
      lines.append(
        f"{pad}const long long parakeet_tid0 = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> {shift};"
      )
      lines.append(f"{pad}const long long parakeet_gstride = ((long long)gridDim.x * blockDim.x) >> {shift};")
    else:
      lines.append(f"{pad}const long long parakeet_tid0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;")
      lines.append(f"{pad}const long long parakeet_gstride = (long long)gridDim.x * blockDim.x;")
    if st.kind == "flat":
      lines.append(
        f"{pad}for (long long {st.iv.name} = parakeet_tid0; {st.iv.name} < {tot_s}; {st.iv.name} += parakeet_gstride) {{"
      )
    else:
      assert st.row_var is not None and st.width_expr is not None
      w_c = em.expr(st.width_expr)
      lines.append(
        f"{pad}for (long long parakeet_flat = parakeet_tid0; parakeet_flat < {tot_s}; parakeet_flat += parakeet_gstride) {{"
      )
      lines.append(f"{pad}  const long long {st.row_var.name} = parakeet_cuda_floordiv(parakeet_flat, {w_c});")
      lines.append(f"{pad}  const long long {st.iv.name} = parakeet_flat - {st.row_var.name} * ({w_c});")
    for sub in st.body:
      emit_cfamily_stmt(sub, em, lines, indent + 1, epoch_params, dialect=dialect)
    lines.append(f"{pad}}}")
    return

  if isinstance(st, WarpReduce):
    half = st.subgroup_size // 2
    if not is_metal:
      lines.append(f"{pad}#pragma unroll")
    off_t = "ushort" if is_metal else "int"
    lines.append(f"{pad}for ({off_t} delta = {half}; delta > 0; delta >>= 1) {{")
    for av, pv in zip(st.acc_vars, st.peer_vars, strict=True):
      lines.append(f"{pad}  const {em.ctype(pv.type)} {pv.name} = {shfl_down}({av.name}, delta);")
    if st.combiner_stmts:
      em.block(list(st.combiner_stmts), lines, indent + 1)
    for av, ce in zip(st.acc_vars, st.combiner_exprs, strict=True):
      lines.append(f"{pad}  {av.name} = {em.expr(ce)};")
    lines.append(f"{pad}}}")
    if st.broadcast_lane0:
      for av in st.acc_vars:
        lines.append(f"{pad}{av.name} = {shfl_bcast}({av.name}, {lane_zero_lit});")
    return

  if isinstance(st, WarpShuffleReduce):
    if st.pair_masked:
      for off in st.offsets:
        pair_mask = (off << 1) - 1
        lines.append(f"{pad}{{")
        if st.has_var is not None:
          lines.append(f"{pad}  const int parakeet_oh = {shfl_down}({st.has_var}, {off});")
        other_all: list[list[ir.Var]] = []
        for fi, f_accs in enumerate(st.acc_vars):
          o_list: list[ir.Var] = []
          for si, av in enumerate(f_accs):
            ct = em.ctype(av.type)
            ov = ir.Var(f"parakeet_br_{st.tag}_{off}_{fi}_{si}", av.type)
            if av.type.name == "bool":
              lines.append(f"{pad}  const {ct} {ov.name} = ({shfl_down}((int)({av.name}), {off}) != 0);")
            else:
              lines.append(f"{pad}  const {ct} {ov.name} = {shfl_down}({av.name}, {off});")
            o_list.append(ov)
          other_all.append(o_list)
        if st.has_var is None:
          lines.append(f"{pad}  if ((parakeet_lane & {pair_mask}) == 0 && parakeet_lane + {off} < {st.limit}) {{")
          for f, info, f_accs, o_list in zip(st.folds, st.infos, st.acc_vars, other_all, strict=True):
            emit_c_fold_combine(em, f, info, f_accs, o_list, lines, pad + "    ")  # type: ignore[arg-type]
          lines.append(f"{pad}  }}")
        else:
          lines.append(
            f"{pad}  if ((parakeet_lane & {pair_mask}) == 0 && parakeet_lane + {off} < {st.limit} && parakeet_oh) {{"
          )
          lines.append(f"{pad}    if (!{st.has_var}) {{")
          for f_accs, o_list in zip(st.acc_vars, other_all, strict=True):
            for av, ov in zip(f_accs, o_list, strict=True):
              lines.append(f"{pad}      {av.name} = {ov.name};")
          lines.append(f"{pad}      {st.has_var} = 1;")
          lines.append(f"{pad}    }} else {{")
          for f, info, f_accs, o_list in zip(st.folds, st.infos, st.acc_vars, other_all, strict=True):
            emit_c_fold_combine(
              em,
              f,
              info,  # type: ignore[arg-type]
              f_accs,
              o_list,
              lines,
              pad + "      ",
              index_tiebreak=st.index_tiebreak and info.is_witnessed_arg,  # type: ignore[union-attr]
            )
          lines.append(f"{pad}    }}")
          lines.append(f"{pad}  }}")
        lines.append(f"{pad}}}")
      return

    # Standard 5-step warp butterfly / ordered shuffle reduction (CUDA & Metal)
    off_t = "ushort" if is_metal else "int"
    lim_lit = f"{st.subgroup_size}u" if is_metal else str(st.subgroup_size)
    if not is_metal:
      lines.append(f"{pad}#pragma unroll")
    if st.ordered:
      lines.append(f"{pad}for ({off_t} parakeet_off = 1; parakeet_off < {st.subgroup_size}; parakeet_off <<= 1) {{")
    else:
      lines.append(
        f"{pad}for ({off_t} parakeet_off = {st.subgroup_size // 2}; parakeet_off > 0; parakeet_off >>= 1) {{"
      )
    if st.has_var is not None:
      lines.append(f"{pad}  const int parakeet_ohas_raw = {shfl_down}({st.has_var}, parakeet_off);")
      lines.append(
        f"{pad}  const int parakeet_ohas = (parakeet_lane + parakeet_off < {lim_lit}) ? parakeet_ohas_raw : 0;"
      )
    shfl_vars: list[list[ir.Var]] = []
    for fi, f_accs in enumerate(st.acc_vars):
      f_ov: list[ir.Var] = []
      for ci, av in enumerate(f_accs):
        ct = em.ctype(av.type)
        ov = ir.Var(f"parakeet_o_{st.stage_idx}_{fi}_{ci}", av.type)
        if av.type.name == "bool":
          lines.append(f"{pad}  const {ct} {ov.name} = ({shfl_down}((int)({av.name}), parakeet_off) != 0);")
        else:
          lines.append(f"{pad}  const {ct} {ov.name} = {shfl_down}({av.name}, parakeet_off);")
        f_ov.append(ov)
      shfl_vars.append(f_ov)
    if st.has_var is not None:
      lines.append(f"{pad}  if (parakeet_ohas) {{")
      for fi, (f, info) in enumerate(zip(st.folds, st.infos, strict=True)):
        f_accs = st.acc_vars[fi]
        f_ov = shfl_vars[fi]
        if info.has_safe_identity:  # type: ignore[union-attr]
          emit_c_fold_combine(em, f, info, f_accs, f_ov, lines, pad + "    ")  # type: ignore[arg-type]
        else:
          lines.append(f"{pad}    if (!{st.has_var}) {{")
          for av, ov in zip(f_accs, f_ov, strict=True):
            lines.append(f"{pad}      {av.name} = {ov.name};")
          lines.append(f"{pad}    }} else {{")
          emit_c_fold_combine(
            em,
            f,
            info,  # type: ignore[arg-type]
            f_accs,
            f_ov,
            lines,
            pad + "      ",
            index_tiebreak=not st.ordered,
          )
          lines.append(f"{pad}    }}")
      lines.append(f"{pad}    {st.has_var} = 1;")
      lines.append(f"{pad}  }}")
    else:
      for fi, (f, info) in enumerate(zip(st.folds, st.infos, strict=True)):
        emit_c_fold_combine(em, f, info, st.acc_vars[fi], shfl_vars[fi], lines, pad + "  ")  # type: ignore[arg-type]
    lines.append(f"{pad}}}")
    return

  if isinstance(st, WarpShuffleBroadcast):
    lane_lit = f"{st.src_lane}u" if is_metal else str(st.src_lane)
    for bv in st.vars:
      if bv.type.name == "bool":
        lines.append(f"{pad}{bv.name} = ({shfl_bcast}((int)({bv.name}), {lane_lit}) != 0);")
      else:
        lines.append(f"{pad}{bv.name} = {shfl_bcast}({bv.name}, {lane_lit});")
    return

  if isinstance(st, WarpInclusiveScan):
    nfields = len(st.field_types)
    cts = [em.ctype(t) for t in st.field_types]
    if st.width > 1:
      lines.append(f"{pad}for (int parakeet_delta = 1; parakeet_delta < {st.width}; parakeet_delta <<= 1) {{")
      up_names = [f"parakeet_{st.tag}up_{k}" for k in range(nfields)]
      for k, ct in enumerate(cts):
        lines.append(f"{pad}  {ct} {up_names[k]} = parakeet_shfl_up({st.acc_names[k]}, parakeet_delta);")
      lines.append(f"{pad}  int parakeet_{st.tag}up_v = parakeet_shfl_up({st.valid_var}, parakeet_delta);")
      lines.append(f"{pad}  if (parakeet_lane >= parakeet_delta && parakeet_{st.tag}up_v) {{")
      lines.append(f"{pad}    if ({st.valid_var}) {{")
      _emit_named_combine(
        em,
        st.fold,
        st.info,  # type: ignore[arg-type]
        st.scratch_acc,
        st.scratch_rhs,
        up_names,
        st.acc_names,
        st.acc_names,
        lines,
        pad + "      ",
      )
      lines.append(f"{pad}    }} else {{")
      for k in range(nfields):
        lines.append(f"{pad}      {st.acc_names[k]} = {up_names[k]};")
      lines.append(f"{pad}      {st.valid_var} = 1;")
      lines.append(f"{pad}    }}")
      lines.append(f"{pad}  }}")
      lines.append(f"{pad}}}")
    for k, ct in enumerate(cts):
      lines.append(f"{pad}{ct} {st.out_excl_prefix}_{k} = parakeet_shfl_up({st.acc_names[k]}, 1);")
    lines.append(f"{pad}int {st.out_has_excl}_raw = parakeet_shfl_up({st.valid_var}, 1);")
    lines.append(f"{pad}int {st.out_has_excl} = (parakeet_lane > 0) ? {st.out_has_excl}_raw : 0;")
    return

  if isinstance(st, DecoupledLookbackStep):
    nfields = len(st.field_types)
    cts = [em.ctype(t) for t in st.field_types]
    zeros = [c_zero_literal(em, t) for t in st.field_types]
    lines.append(f"{pad}if (parakeet_tile_id == 0) {{")
    if st.seeded:
      for k, (ie, ct) in enumerate(zip(st.init_exprs, cts, strict=True)):
        lines.append(f"{pad}  const {ct} parakeet_init_{k} = ({ct})({em.expr(ie)});")
      _emit_named_combine(
        em,
        st.fold,
        st.info,  # type: ignore[arg-type]
        st.scratch_acc,
        st.scratch_rhs,
        [f"parakeet_init_{k}" for k in range(nfields)],
        st.blk_agg_names,
        [f"{st.pfx_bufs[k]}[0]" for k in range(nfields)],
        lines,
        pad + "  ",
      )
      lines.append(f"{pad}  parakeet_atomic_store_release(&{st.status_buf}[1], 2);")
      for k in range(nfields):
        lines.append(f"{pad}  {st.sh_excl_names[k]} = parakeet_init_{k};")
      lines.append(f"{pad}  {st.sh_has_excl_name} = 1;")
    else:
      for k in range(nfields):
        lines.append(f"{pad}  {st.pfx_bufs[k]}[0] = {st.blk_agg_names[k]};")
      lines.append(f"{pad}  parakeet_atomic_store_release(&{st.status_buf}[1], 2);")
      lines.append(f"{pad}  {st.sh_has_excl_name} = 0;")
    lines.append(f"{pad}}} else {{")
    for k in range(nfields):
      lines.append(f"{pad}  {st.agg_bufs[k]}[parakeet_tile_id] = {st.blk_agg_names[k]};")
    lines.append(f"{pad}  parakeet_atomic_store_release(&{st.status_buf}[1 + parakeet_tile_id], 1);")
    for k, (ct, z) in enumerate(zip(cts, zeros, strict=True)):
      lines.append(f"{pad}  {ct} parakeet_lb_run_{k} = {z};")
      lines.append(f"{pad}  {ct} parakeet_lb_excl_{k} = {z};")
    lines.extend(
      (
        f"{pad}  int parakeet_lb_has_run = 0;",
        f"{pad}  int parakeet_lb_p = parakeet_tile_id - 1;",
        f"{pad}  for (;;) {{",
        f"{pad}    int parakeet_lb_fl = parakeet_atomic_load_acquire(&{st.status_buf}[1 + parakeet_lb_p]);",
        f"{pad}    while (parakeet_lb_fl == 0) {{",
        f"{pad}      parakeet_lb_fl = parakeet_atomic_load_acquire(&{st.status_buf}[1 + parakeet_lb_p]);",
        f"{pad}    }}",
        f"{pad}    if (parakeet_lb_fl == 2) {{",
      )
    )
    for k, ct in enumerate(cts):
      lines.append(f"{pad}      {ct} parakeet_pv_{k} = parakeet_load_coherent(&{st.pfx_bufs[k]}[parakeet_lb_p]);")
    lines.append(f"{pad}      if (parakeet_lb_has_run) {{")
    _emit_named_combine(
      em,
      st.fold,
      st.info,  # type: ignore[arg-type]
      st.scratch_acc,
      st.scratch_rhs,
      [f"parakeet_pv_{k}" for k in range(nfields)],
      [f"parakeet_lb_run_{k}" for k in range(nfields)],
      [f"parakeet_lb_excl_{k}" for k in range(nfields)],
      lines,
      pad + "        ",
    )
    lines.append(f"{pad}      }} else {{")
    for k in range(nfields):
      lines.append(f"{pad}        parakeet_lb_excl_{k} = parakeet_pv_{k};")
    lines.append(f"{pad}      }}")
    lines.append(f"{pad}      break;")
    lines.append(f"{pad}    }} else {{")
    for k, ct in enumerate(cts):
      lines.append(f"{pad}      {ct} parakeet_av_{k} = parakeet_load_coherent(&{st.agg_bufs[k]}[parakeet_lb_p]);")
    lines.append(f"{pad}      if (parakeet_lb_has_run) {{")
    _emit_named_combine(
      em,
      st.fold,
      st.info,  # type: ignore[arg-type]
      st.scratch_acc,
      st.scratch_rhs,
      [f"parakeet_av_{k}" for k in range(nfields)],
      [f"parakeet_lb_run_{k}" for k in range(nfields)],
      [f"parakeet_lb_run_{k}" for k in range(nfields)],
      lines,
      pad + "        ",
    )
    lines.append(f"{pad}      }} else {{")
    for k in range(nfields):
      lines.append(f"{pad}        parakeet_lb_run_{k} = parakeet_av_{k};")
    lines.append(f"{pad}        parakeet_lb_has_run = 1;")
    lines.append(f"{pad}      }}")
    lines.append(f"{pad}      parakeet_lb_p -= 1;")
    lines.append(f"{pad}    }}")
    lines.append(f"{pad}  }}")
    _emit_named_combine(
      em,
      st.fold,
      st.info,  # type: ignore[arg-type]
      st.scratch_acc,
      st.scratch_rhs,
      [f"parakeet_lb_excl_{k}" for k in range(nfields)],
      st.blk_agg_names,
      [f"{st.pfx_bufs[k]}[parakeet_tile_id]" for k in range(nfields)],
      lines,
      pad + "  ",
    )
    lines.append(f"{pad}  parakeet_atomic_store_release(&{st.status_buf}[1 + parakeet_tile_id], 2);")
    for k in range(nfields):
      lines.append(f"{pad}  {st.sh_excl_names[k]} = parakeet_lb_excl_{k};")
    lines.append(f"{pad}  {st.sh_has_excl_name} = 1;")
    lines.append(f"{pad}}}")
    return

  if isinstance(st, WarpBallotStep):
    lines.extend(
      (
        f"{pad}const unsigned int parakeet_mask = parakeet_ballot_sync({st.keep_var} ? 1 : 0);",
        f"{pad}const unsigned int parakeet_lo_mask = (parakeet_lane == 0u) ? 0u : ((1u << parakeet_lane) - 1u);",
        f"{pad}const unsigned int {st.out_loff_var} = parakeet_popc32(parakeet_mask & parakeet_lo_mask);",
        f"{pad}if (parakeet_lane == 0u) {st.sh_wcnt_name}[parakeet_warp] = parakeet_popc32(parakeet_mask);",
        f"{pad}__syncthreads();",
        f"{pad}if (parakeet_warp == 0) {{",
        f"{pad}  unsigned int parakeet_wo = (parakeet_lane < {st.num_warps}u) ? {st.sh_wcnt_name}[parakeet_lane] : 0u;",
        f"{pad}  unsigned int parakeet_wx = parakeet_wo;",
      )
    )
    for off in (1, 2, 4, 8, 16):
      if off < st.num_warps:
        lines.append(f"{pad}  unsigned int parakeet_wy_{off} = parakeet_shfl_up(parakeet_wx, {off});")
        lines.append(f"{pad}  if (parakeet_lane >= {off}u) parakeet_wx += parakeet_wy_{off};")
    lines.extend(
      (
        f"{pad}  if (parakeet_lane == {st.num_warps - 1}u) {st.step_tot_name} = parakeet_wx;",
        f"{pad}  if (parakeet_lane < {st.num_warps}u) {st.sh_wcnt_name}[parakeet_lane] = parakeet_wx - parakeet_wo;",
        f"{pad}}}",
        f"{pad}__syncthreads();",
      )
    )
    return

  if isinstance(st, CoopIndexMap):
    lines.append(f"{pad}__syncthreads();")
    lines.append(f"{pad}{{")
    ip = pad + "  "
    if len(st.shape) == 1:
      tot_e = em.expr(st.shape[0])
      iv = st.index_vars[0]
      lines.append(f"{ip}const long long parakeet_mtot = (long long)({tot_e});")
      lines.append(
        f"{ip}for (long long {iv.name} = (long long)parakeet_tid; {iv.name} < parakeet_mtot; "
        f"{iv.name} += (long long)blockDim.x) {{"
      )
      m_body = [t for t in st.body if not isinstance(t, ir.ReleaseScope)]
      emit_c_decl_locals_simple(em, m_body, st.declared_uids | {iv.uid}, lines, ip + "  ")
      em.block(m_body, lines, indent + 2)
      lines.append(f"{ip}}}")
    else:
      dims_str = " * ".join(f"(long long)({em.expr(d)})" for d in st.shape)
      lines.append(f"{ip}const long long parakeet_mtot = {dims_str};")
      lines.append(
        f"{ip}for (long long parakeet_mf = (long long)parakeet_tid; parakeet_mf < parakeet_mtot; "
        f"parakeet_mf += (long long)blockDim.x) {{"
      )
      emit_c_unravel_coords(em, "parakeet_mf", st.index_vars, st.shape, lines, ip + "  ")
      m_body = [t for t in st.body if not isinstance(t, ir.ReleaseScope)]
      emit_c_decl_locals_simple(em, m_body, st.declared_uids | {v.uid for v in st.index_vars}, lines, ip + "  ")
      em.block(m_body, lines, indent + 2)
      lines.append(f"{ip}}}")
    lines.append(f"{pad}}}")
    lines.append(f"{pad}__syncthreads();")
    return

  if isinstance(st, AntiDiagonalWavefront):
    wid = st.wavefront_id
    ct = em.ctype(st.curr_buf.type.elt)
    prev_d = f"{st.prev_buf.name}_d"
    curr_d = f"{st.curr_buf.name}_d"
    r0 = f"parakeet_wf_r0_{wid}"
    r1 = f"parakeet_wf_r1_{wid}"
    r2 = f"parakeet_wf_r2_{wid}"
    cur_r = f"parakeet_wf_cur_{wid}"
    d1_r = f"parakeet_wf_d1_{wid}"
    d2_r = f"parakeet_wf_d2_{wid}"
    lines.append(f"{pad}__syncthreads();")
    lines.append(f"{pad}{{")
    ip = pad + "  "
    lines.append(f"{ip}const long long parakeet_wf_i0 = (long long)({em.expr(st.i_start)});")
    lines.append(f"{ip}const long long parakeet_wf_i1 = (long long)({em.expr(st.i_stop)});")
    lines.append(f"{ip}const long long parakeet_wf_j0 = (long long)({em.expr(st.j_start)});")
    lines.append(f"{ip}const long long parakeet_wf_j1 = (long long)({em.expr(st.j_stop)});")
    lines.append(f"{ip}const long long parakeet_wf_M = parakeet_wf_i1 - parakeet_wf_i0;")
    lines.append(f"{ip}const long long parakeet_wf_N = parakeet_wf_j1 - parakeet_wf_j0;")
    row_cnt_e = em.expr(st.row_count_expr)
    lines.append(
      f"{ip}const size_t parakeet_wf_rowb = ((size_t)((long long)({row_cnt_e}) > 0LL ? (long long)({row_cnt_e}) : 0LL) * sizeof({ct}) + 7u) & ~((size_t)7u);"
    )
    lines.append(f"{ip}{ct}* {r0} = ({ct}*)(parakeet_smem_ptr + parakeet_smem_off);")
    lines.append(f"{ip}{ct}* {r1} = ({ct}*)(parakeet_smem_ptr + parakeet_smem_off + parakeet_wf_rowb);")
    lines.append(f"{ip}{ct}* {r2} = ({ct}*)(parakeet_smem_ptr + parakeet_smem_off + 2u * parakeet_wf_rowb);")
    lines.append(f"{ip}if (parakeet_wf_M > 0LL && parakeet_wf_N > 0LL) {{")
    if st.left_val is not None:
      left_cur_str = em.expr(st.left_val)
      cl_prev = Cloner({st.i_var.uid: ir.Prim("sub", (st.i_var, ir.Const(1, st.i_var.type)), st.i_var.type)})
      left_prev_str = em.expr(cl_prev.expr(st.left_val))
    else:
      left_cur_str = f"{curr_d}[0]"
      left_prev_str = f"{prev_d}[0]"
    wfe = _WavefrontExprPrinter(em, st, prev_d, d1_r, d2_r, left_cur_str, left_prev_str)
    lines.append(
      f"{ip}  for (long long parakeet_wf_d = 0LL; parakeet_wf_d < parakeet_wf_M + parakeet_wf_N - 1LL; ++parakeet_wf_d) {{"
    )
    lines.append(
      f"{ip}    const long long parakeet_wf_jlo = (parakeet_wf_d - (parakeet_wf_M - 1LL) > 0LL) ? (parakeet_wf_d - (parakeet_wf_M - 1LL)) : 0LL;"
    )
    lines.append(
      f"{ip}    const long long parakeet_wf_jhi = (parakeet_wf_d < parakeet_wf_N - 1LL) ? parakeet_wf_d : (parakeet_wf_N - 1LL);"
    )
    lines.append(f"{ip}    const int parakeet_wf_slot = (int)(parakeet_wf_d % 3LL);")
    lines.append(f"{ip}    {ct}* {cur_r} = (parakeet_wf_slot == 0) ? {r0} : ((parakeet_wf_slot == 1) ? {r1} : {r2});")
    lines.append(f"{ip}    {ct}* {d1_r} = (parakeet_wf_slot == 0) ? {r2} : ((parakeet_wf_slot == 1) ? {r0} : {r1});")
    lines.append(f"{ip}    {ct}* {d2_r} = (parakeet_wf_slot == 0) ? {r1} : ((parakeet_wf_slot == 1) ? {r2} : {r0});")
    lines.append(
      f"{ip}    for (long long parakeet_wf_jj = parakeet_wf_jlo + (long long)parakeet_tid; "
      f"parakeet_wf_jj <= parakeet_wf_jhi; parakeet_wf_jj += (long long)blockDim.x) {{"
    )
    lines.append(f"{ip}      const long long parakeet_wf_ii = parakeet_wf_d - parakeet_wf_jj;")
    lines.append(f"{ip}      {st.i_var.name} = parakeet_wf_i0 + parakeet_wf_ii;")
    lines.append(f"{ip}      {st.j_var.name} = parakeet_wf_j0 + parakeet_wf_jj;")
    em.block(list(st.prefix_stmts), lines, indent + 4)
    wfe.emit_block(st.jbody, lines, indent + 4, cur_r, curr_d)
    lines.append(f"{ip}    }}")
    lines.append(f"{ip}    __syncthreads();")
    lines.append(f"{ip}  }}")
    if st.left_val is not None:
      lines.append(f"{ip}  if (parakeet_tid == 0) {{")
      lines.append(f"{ip}    {st.i_var.name} = parakeet_wf_i1 - 1LL;")
      lines.append(f"{ip}    const {ct} parakeet_wf_lv = ({ct})({left_cur_str});")
      lines.append(f"{ip}    {prev_d}[0] = parakeet_wf_lv; {curr_d}[0] = parakeet_wf_lv;")
      lines.append(f"{ip}  }}")
      lines.append(f"{ip}  __syncthreads();")
    lines.append(f"{ip}}}")
    lines.append(f"{pad}}}")
    return

  if isinstance(st, PackedNullUnpack):
    idx_s = _format_expr(em, st.index_expr)
    off_s = _format_expr(em, st.bit_offset_expr)
    lines.append(
      f"{pad}const bool {st.out_valid_var} = ((({st.bitmap_buf}_d[(({idx_s}) + ({off_s})) >> 3] >> "
      f"((({idx_s}) + ({off_s})) & 7)) & 1u) != 0u);"
    )
    return

  if isinstance(st, CpAsyncCopy):
    if st.pred_expr is not None:
      lines.append(f"{pad}if ({st.pred_expr}) {{")
      lines.append(f"{pad}  parakeet_cp_async_cg({st.dst_smem}, {st.src_global}, {st.nbytes});")
      lines.append(f"{pad}}}")
    else:
      lines.append(f"{pad}parakeet_cp_async_cg({st.dst_smem}, {st.src_global}, {st.nbytes});")
    return

  if isinstance(st, CpAsyncCommit):
    lines.append(f"{pad}parakeet_cp_async_commit();")
    return

  if isinstance(st, CpAsyncWait):
    if st.wait_group == 0:
      lines.append(f"{pad}parakeet_cp_async_wait();")
    elif st.wait_group == 1:
      lines.append(f"{pad}parakeet_cp_async_wait_1();")
    else:
      lines.append(f"{pad}parakeet_cp_async_wait_n<{st.wait_group}>();")
    return

  if isinstance(st, EpochBarrier):
    ep = epoch_params[st.barrier_param]
    sync_plan = resolve_epoch_barrier_sync(st, ep)
    lines.append(
      f"{pad}{sync_plan.cuda_helper}({ep.arrive_ctr_name}, {ep.epoch_gen_name}, {st.n_ctas_expr}, &{st.local_epoch_var});"
    )
    return

  if isinstance(st, MegakernelStage):
    lines.append(f"{pad}/* MegakernelStage {st.stage_id}: {st.name} */")
    lines.append(f"{pad}{{")
    for sub in st.body:
      emit_cfamily_stmt(sub, em, lines, indent + 1, epoch_params, page_params=page_params, dialect=dialect)
    lines.append(f"{pad}}}")
    if st.barrier_after is not None:
      emit_cfamily_stmt(st.barrier_after, em, lines, indent, epoch_params, page_params=page_params, dialect=dialect)
    return

  if isinstance(st, PageCounterBarrier):
    page_arg = page_params.get(st.counter_param) if page_params is not None else None
    sync_plan = resolve_page_counter_sync(st, page_arg)
    if st.op == "signal":
      lines.append(f"{pad}__syncthreads();")
      lines.append(f"{pad}if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {{")
      lines.append(
        f"{pad}  {sync_plan.cuda_helper}(&{st.counter_param}[{st.page_id}], (unsigned int)({st.expected_val}));"
      )
      lines.append(f"{pad}}}")
    else:
      lines.append(f"{pad}if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {{")
      lines.append(
        f"{pad}  {sync_plan.cuda_helper}(&{st.counter_param}[{st.page_id}], (unsigned int)({st.expected_val}));"
      )
      lines.append(f"{pad}}}")
      lines.append(f"{pad}__syncthreads();")
    return

  if isinstance(st, MegakernelTaskTape):
    for hint in st.l2_pins:
      lines.append(
        f"{pad}parakeet_l2_prefetch_hint((const void*){hint.buf_name}_d, (long long)({int(hint.bytes_hint)}LL));"
      )
    for sc in st.scratch:
      if sc.space == "smem" and sc.byte_size > 0:
        lines.append(f"{pad}__align__(16) __shared__ unsigned char parakeet_scratch_{sc.name}[{int(sc.byte_size)}];")
        lines.append(f"{pad}(void)parakeet_scratch_{sc.name};")
    for task in st.tasks:
      lines.append(f"{pad}/* Task {task.task_id} */")
      for wt in task.wait_deps:
        emit_cfamily_stmt(wt, em, lines, indent, epoch_params, page_params=page_params, dialect=dialect)
      lines.append(f"{pad}{{")
      for sub in task.body:
        emit_cfamily_stmt(sub, em, lines, indent + 1, epoch_params, page_params=page_params, dialect=dialect)
      lines.append(f"{pad}}}")
      for sig in task.signal_deps:
        emit_cfamily_stmt(sig, em, lines, indent, epoch_params, page_params=page_params, dialect=dialect)
    return

  raise Unsupported(f"KernelStmt `{type(st).__name__}` not yet supported in {dialect} emitter")


def _emit_param_decls(em: CFamilyEmitter, params: Sequence[KernelParam]) -> list[str]:
  decls: list[str] = []
  for p in params:
    if isinstance(p, ScalarArg):
      ct = "long long" if p.is_runtime_extent else em.ctype(p.scalar_type)
      decls.append(f"{ct} {p.name}")
    elif isinstance(p, BufferArg):
      ct = em.ctype(p.elt_type)
      const_q = "const " if (p.const and not p.written) else ""
      restr_q = "__restrict__ " if p.restrict else ""
      decls.append(f"{const_q}{ct}* {restr_q}{p.emitted_name}")
    elif isinstance(p, TensorMapArg):
      decls.append(f"const __grid_constant__ parakeet_tmap_t {p.name}")
    elif isinstance(p, WorkQueueArg):
      decls.append(f"unsigned int* {p.name}")
    elif isinstance(p, EpochBarrierArg):
      decls.append(f"unsigned int* {p.arrive_ctr_name}")
      decls.append(f"unsigned int* {p.epoch_gen_name}")
    elif isinstance(p, PageCounterArg):
      decls.append(f"unsigned int* {p.name}")
    elif isinstance(p, ErrorFlagArg):
      decls.append(f"int* {p.flag_name}")
      decls.append(f"long long* {p.info_name}")
    else:
      raise Unsupported(f"unsupported KernelParam in CUDA emitter: {type(p).__name__}")
  return decls


def emit_cuda_kernel(
  fn: KernelFn,
  em: CFamilyEmitter,
  prelude: str,
  *,
  verify: bool = True,
) -> str:
  """Verify ``fn`` via :func:`verify_kernel_ir` and print CUDA C++ / C++17 simulator source."""
  if verify:
    verify_kernel_ir(fn)

  lc = fn.launch_contract
  param_decls = _emit_param_decls(em, fn.params)
  epoch_params = {p.name: p for p in fn.params if isinstance(p, EpochBarrierArg)}
  page_params = {p.name: p for p in fn.params if isinstance(p, PageCounterArg)}

  if fn.use_launch_bounds:
    if lc.min_blocks_per_sm > 0:
      lb = f"PARAKEET_LAUNCH_BOUNDS({lc.threads_per_block}, {lc.min_blocks_per_sm}) "
    else:
      lb = f"__launch_bounds__({lc.threads_per_block}) "
  else:
    lb = ""

  needs_mk_helpers = any(isinstance(p, (EpochBarrierArg, PageCounterArg)) for p in fn.params)
  eff_prelude = prelude
  if needs_mk_helpers and "parakeet_grid_epoch_barrier_dual" not in prelude:
    from .gpu_megakernel import emit_megakernel_sync_helpers

    eff_prelude = prelude + "\n" + emit_megakernel_sync_helpers()

  lines: list[str] = [
    eff_prelude,
    f'extern "C" __global__ {lb}void {fn.name}({", ".join(param_decls)}) {{',
  ]

  unused_std: list[str] = []
  for p in fn.params:
    if isinstance(p, ScalarArg) and p.name in ("parakeet_total", "parakeet_csize"):
      unused_std.append(f"(void){p.name};")
    elif isinstance(p, ErrorFlagArg):
      unused_std.append(f"(void){p.flag_name}; (void){p.info_name};")
  if unused_std:
    lines.append("  " + " ".join(unused_std))

  if fn.uses_dynamic_smem:
    lines.append("  PARAKEET_EXTERN_SMEM(parakeet_smem_raw);")
    lines.append("  unsigned char* parakeet_smem_ptr = (unsigned char*)parakeet_smem_raw;")
    lines.append("  size_t parakeet_smem_off = 0u;")

  for buf_var, count in fn.stack_bufs:
    lines.append(f"  {em.ctype(buf_var.type.elt)} {buf_var.name}_d[{count}];")

  for decl in fn.local_decls:
    emit_cfamily_stmt(decl, em, lines, 1, epoch_params, page_params=page_params, dialect="cuda")

  for st in fn.body:
    emit_cfamily_stmt(st, em, lines, 1, epoch_params, page_params=page_params, dialect="cuda")

  lines.append("}")
  return "\n".join(lines)


def emit_cuda_kernel_plan(
  loop: ir.ParLoop,
  fn: KernelFn,
  em: CFamilyEmitter,
  prelude: str,
  *,
  scalars: list[ir.Var],
  bufs: list[ir.Var],
  written: set[int],
  extra: dict | None = None,
  verify: bool = True,
) -> KernelPlan:
  """Verify and emit ``fn`` (plus any ``fallback_variant``) into a :class:`KernelPlan`."""
  source = emit_cuda_kernel(fn, em, prelude, verify=verify)
  plan_extra = dict(extra) if extra else {}
  plan_extra["kernel_fn"] = fn
  if fn.fallback_variant is not None:
    fb_src = emit_cuda_kernel(fn.fallback_variant, em, prelude, verify=verify)
    tiled = plan_extra.setdefault("tiled", {})
    if isinstance(tiled, dict):
      tiled["non_cluster_fallback"] = {"source": fb_src}
  return KernelPlan(
    loop=loop,
    source=source,
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written=written,
    extra=plan_extra,
  )


__all__ = [
  "CUDA_ATOMIC_CAS_TYPES",
  "CUDA_ATOMIC_INT_TYPES",
  "CUDA_ATOMIC_OPS",
  "c_identity_literal",
  "c_zero_literal",
  "canonical_atomic_op",
  "emit_c_decl_locals_simple",
  "emit_c_fold_combine",
  "emit_c_unravel_coords",
  "emit_cfamily_stmt",
  "emit_cuda_atomic_cas_monoid",
  "emit_cuda_atomic_store",
  "emit_cuda_kernel",
  "emit_cuda_kernel_plan",
  "emit_host_atomic_store",
]
