"""Direct PTX 7.8–9.0 emitter reading directly from verified `kernel_ir` (#763).

Consumes statically verified `KernelFn` trees
and emits legal, `ptx_check`- and `ptxas`-verified PTX modules without NVRTC
C++ parsing overhead across all three roadmap stages:

* **Stage 3A (General + Collectives + Packed Nulls):** `GridStrideLoop`,
  `WarpReduce`, `WarpInclusiveScan`, `WarpBallotStep`, `DecoupledLookbackStep`,
  `CoopIndexMap`, `AtomicStoreStmt`, `FoldCombineStmt`, and `PackedNullUnpack`
  (1-bit Arrow validity bitmasks directly in PTX registers).
* **Stage 3B (`mma.sync` Tensor Cores & Multi-Stage `cp.async`):** `CpAsyncCopy`,
  `CpAsyncCommit`, `CpAsyncWait`, `MmaSync` (`fp16`/`bf16` `m16n8k16` and
  `tf32` `m16n8k8` with RTNE `cvt.rna.tf32.f32`), `RingPipeline`, and `TileContract`.
* **Stage 3C (Hopper `sm_90a` / Blackwell `sm_100a` & Persistent Megakernels):**
  `MbarrierInit` / `MbarrierExpectTx` / `MbarrierArrive` / `MbarrierWait`,
  `TmaPrefetch` / `TmaLoad` / `TmaStore` / `TmaReduce`, `WgmmaAsync`
  (`sm_90a`, PTX 8.4+), `TmemAlloc` / `Tcgen05Mma` / `TmemLoad` / `TmemStore` /
  `TmemDealloc` (`sm_100a`, PTX 8.7+), `ClcTryCancel` (`sm_100a`),
  `WarpSpecialize` + `setmaxnreg`, dual-bank `EpochBarrier`, `MegakernelStage`,
  `PageCounterBarrier`, `MegakernelTaskTape`, `ResidentScratch`, and `L2PinHint`.
"""

from __future__ import annotations

from contextlib import contextmanager

from ..ndtypes import BufType, Int64
from ..syntax import ir
from ..target import default_ptx_version_for_arch
from .device import KernelPlan
from .kernel_ir import (
  AssignStmt,
  BlockScope,
  BufferArg,
  BuiltinThreadIds,
  ClcQueryCancel,
  ClcTryCancel,
  ClusterPeerOp,
  CpAsyncCommit,
  CpAsyncCopy,
  CpAsyncWait,
  EpochBarrier,
  EpochBarrierArg,
  ErrorFlagArg,
  ForLoop,
  GridStrideLoop,
  IfBranch,
  IRStmtBlock,
  IssueScope,
  KernelFn,
  KernelStmt,
  LocalDeclsForIR,
  MbarrierArrive,
  MbarrierWait,
  MegakernelStage,
  MegakernelTaskTape,
  PackedNullUnpack,
  PageCounterArg,
  PageCounterBarrier,
  ReturnGuard,
  RingPipeline,
  ScalarArg,
  ScalarDecl,
  ScopeGuard,
  SharedArrayDecl,
  SyncThreads,
  TensorMapArg,
  TileContract,
  TmaLoad,
  TmaPrefetch,
  TmaReduce,
  TmaStore,
  TmemAlloc,
  TmemDealloc,
  TmemLoad,
  TmemStore,
  WarpBallotStep,
  WarpReduce,
  WarpSpecialize,
  WorkQueueArg,
)
from .kernel_semantics import (
  CAttr,
  CBinary,
  CBoolLit,
  CCast,
  CExpr,
  CExprError,
  CIdent,
  CIntLit,
  CTernary,
  CType,
  CUnary,
  analyze_counter_expr,
  analyze_for_loop,
  analyze_scope_guard,
  common_c_type,
  eval_const_cexpr,
  eval_const_int,
  extract_cta_clamp_bound,
  parse_c_expr,
  resolve_epoch_barrier_sync,
  resolve_page_counter_sync,
)
from .kernel_verify import verify_kernel_ir
from .ptx import (
  PtxEmitter,
  PtxEntry,
  PtxUnsupported,
  _parse_sm_number,
  bundle_ptx_module,
  format_ptx_entry,
  ptx_tidy,
  verify_ptx,
)

_SCALAR_PTX_PARAM_TYPE = {
  "bool": ".u8",
  "int8": ".s8",
  "uint8": ".u8",
  "int16": ".s16",
  "uint16": ".u16",
  "int32": ".s32",
  "uint32": ".u32",
  "int64": ".s64",
  "uint64": ".u64",
  "float16": ".u16",
  "bfloat16": ".u16",
  "float32": ".f32",
  "float64": ".f64",
}

_CUDA_SPECIAL_U32_REGS: dict[tuple[str, str], str] = {
  ("threadIdx", "x"): "%tid.x",
  ("threadIdx", "y"): "%tid.y",
  ("threadIdx", "z"): "%tid.z",
  ("blockIdx", "x"): "%ctaid.x",
  ("blockIdx", "y"): "%ctaid.y",
  ("blockIdx", "z"): "%ctaid.z",
  ("blockDim", "x"): "%ntid.x",
  ("blockDim", "y"): "%ntid.y",
  ("blockDim", "z"): "%ntid.z",
  ("gridDim", "x"): "%nctaid.x",
  ("gridDim", "y"): "%nctaid.y",
  ("gridDim", "z"): "%nctaid.z",
}

_SCALAR_TO_C_TYPE: dict[str, CType | str] = {
  "bool": "bool",
  "int8": "int32",
  "uint8": "int32",
  "int16": "int32",
  "uint16": "int32",
  "int32": "int32",
  "uint32": "uint32",
  "int64": "int64",
  "uint64": "uint64",
}

_DECL_STR_TO_C_TYPE: dict[str, CType | str] = {
  "bool": "bool",
  "int": "int32",
  "int32_t": "int32",
  "unsigned": "uint32",
  "unsigned int": "uint32",
  "uint32_t": "uint32",
  "long": "int64",
  "long long": "int64",
  "idx_t": "int64",
  "int64_t": "int64",
  "unsigned long": "uint64",
  "unsigned long long": "uint64",
  "uint64_t": "uint64",
  "size_t": "uint64",
}


def _parse_c_expr_ptx(s: str) -> CExpr:
  try:
    return parse_c_expr(s)
  except CExprError as exc:
    raise PtxUnsupported(f"unsupported expression `{s}` in direct PTX: {exc}") from exc


class _KernelPtxLowering:
  """Stateful lowering context converting one verified `KernelFn` to `PtxEntry`."""

  def __init__(self, fn: KernelFn, *, arch: str, entry_name: str | None = None) -> None:
    self.fn = fn
    self.arch = arch
    self.sm = _parse_sm_number(arch)
    self.entry_name = entry_name or fn.name
    ro_uids = frozenset(
      p.var.uid for p in fn.params if isinstance(p, BufferArg) and p.var is not None and not p.written
    )
    self.em = PtxEmitter(arch=arch, ro_bufs=ro_uids)
    self.params: list[tuple[str, str]] = []
    self.decls: list[str] = []
    self.named_regs: dict[str, tuple[str, str]] = {}  # symbolic name -> (reg, ptx_type)
    self.named_c_types: dict[str, str] = {}  # symbolic name -> "bool"|"int32"|"uint32"|"int64"|"uint64"
    self.smem_syms: dict[str, str] = {}  # logical shared buffer/mbar name -> PTX .shared symbol
    self.tmap_params: dict[str, str] = {}  # tmap param name -> .param symbol
    self.epoch_params: dict[str, tuple[str, str, bool]] = {}  # name -> (arrive_reg, gen_reg, dual_bank)
    self.epoch_args: dict[str, EpochBarrierArg] = {}
    self.page_params: dict[str, str] = {}  # name -> page_ctr_ptr_reg
    self.page_args: dict[str, PageCounterArg] = {}
    self.tmem_addr_regs: dict[str, str] = {}  # alloc_name -> u32 TMEM base address reg
    self.tmem_addr_smem: dict[str, str] = {}  # alloc_name -> .shared .u32 symbol

  def _bind_named(self, name: str, reg: str, ptx_ty: str, c_ty: str | None = None) -> str:
    self.named_regs[name] = (reg, ptx_ty)
    if c_ty is not None:
      self.named_c_types[name] = c_ty
    elif ptx_ty == ".pred":
      self.named_c_types[name] = "bool"
    elif ptx_ty in (".u32",):
      self.named_c_types[name] = "uint32"
    elif ptx_ty in (".s32", ".b32"):
      self.named_c_types[name] = "int32"
    elif ptx_ty in (".u64",):
      self.named_c_types[name] = "uint64"
    elif ptx_ty in (".s64", ".b64"):
      self.named_c_types[name] = "int64"
    return reg

  def _ensure_smem_symbol(self, name: str, byte_size: int = 4096, align: int = 16) -> str:
    sym = self.smem_syms.get(name)
    if sym is not None:
      return sym
    safe = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in name)
    sym = f"parakeet_sh_{safe}"
    self.smem_syms[name] = sym
    self.decls.append(f".shared .align {max(8, int(align))} .b8 {sym}[{max(8, int(byte_size))}];")
    return sym

  def _ensure_mbar_symbol(self, name: str, stages: int = 1) -> str:
    sym = self.smem_syms.get(name)
    if sym is not None:
      return sym
    safe = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in name)
    sym = f"parakeet_mbar_{safe}"
    self.smem_syms[name] = sym
    self.decls.append(f".shared .align 8 .u64 {sym}[{max(1, int(stages))}];")
    return sym

  def _smem_u32_addr(self, sym: str) -> str:
    r64 = self.em.new_b64()
    r32 = self.em.new_b32()
    self.em.emit(f"mov.u64 {r64}, {sym};", defs=(r64,))
    self.em.emit(f"cvt.u32.u64 {r32}, {r64};", defs=(r32,), uses=(r64,))
    return r32

  def _try_const_int(self, expr: int | str | ir.Expr) -> int | None:
    return eval_const_int(expr)

  def _coerce_cexpr_reg(self, r: str, src: CType, dst: CType) -> str:
    if src == dst:
      return r
    src_64 = src in ("int64", "uint64")
    dst_64 = dst in ("int64", "uint64")
    if src_64 == dst_64:
      return r
    if not src_64 and dst_64:
      r64 = self.em.new_b64()
      cvt = "cvt.s64.s32" if src == "int32" else "cvt.u64.u32"
      self.em.emit(f"{cvt} {r64}, {r};", defs=(r64,), uses=(r,))
      return r64
    r32 = self.em.new_b32()
    self.em.emit(f"cvt.u32.u64 {r32}, {r};", defs=(r32,), uses=(r,))
    return r32

  def _infer_cexpr_type(self, node: CExpr, raw_expr: object) -> CType:
    if isinstance(node, CBoolLit):
      return "int32"
    if isinstance(node, CIntLit):
      try:
        tc = eval_const_cexpr(node)
      except CExprError as exc:
        raise PtxUnsupported(f"invalid literal in `{raw_expr}`: {exc}") from exc
      assert tc is not None
      return tc.ctype
    if isinstance(node, CIdent):
      if node.name in ("parakeet_tid0", "parakeet_gstride"):
        return "int64"
      if node.name not in self.named_regs:
        raise PtxUnsupported(f"unresolved identifier `{node.name}` in direct PTX expression `{raw_expr}`")
      ct = self.named_c_types.get(node.name)
      if ct == "bool":
        return "int32"
      if ct in ("int32", "uint32", "int64", "uint64"):
        return ct  # type: ignore[return-value]
      _, ptx_ty = self.named_regs[node.name]
      return "int64" if ptx_ty in (".b64", ".s64", ".u64") else "int32"
    if isinstance(node, CAttr):
      if (node.obj, node.attr) not in _CUDA_SPECIAL_U32_REGS:
        raise PtxUnsupported(f"unsupported attribute `{node.obj}.{node.attr}` in direct PTX expression `{raw_expr}`")
      return "uint32"
    if isinstance(node, CCast):
      return "int32" if node.target_type == "bool" else node.target_type
    if isinstance(node, CUnary):
      if node.op == "!":
        return "int32"
      return self._infer_cexpr_type(node.operand, raw_expr)
    if isinstance(node, CTernary):
      return common_c_type(
        self._infer_cexpr_type(node.then_expr, raw_expr),
        self._infer_cexpr_type(node.else_expr, raw_expr),
      )
    if isinstance(node, CBinary):
      if node.op in ("&&", "||", "==", "!=", "<", "<=", ">", ">="):
        return "int32"
      if node.op in ("<<", ">>"):
        return self._infer_cexpr_type(node.left, raw_expr)
      return common_c_type(
        self._infer_cexpr_type(node.left, raw_expr),
        self._infer_cexpr_type(node.right, raw_expr),
      )
    raise PtxUnsupported(f"unsupported C expression node `{type(node).__name__}` in `{raw_expr}`")

  def _eval_cexpr(self, node: CExpr, raw_expr: object) -> tuple[str, CType]:
    try:
      tc = eval_const_cexpr(node)
    except CExprError as exc:
      raise PtxUnsupported(f"invalid constant expression `{raw_expr}` in direct PTX: {exc}") from exc
    if tc is not None:
      if tc.ctype in ("int32", "uint32"):
        r = self.em.new_b32()
        self.em.emit(f"mov.u32 {r}, {tc.value & 0xFFFFFFFF};", defs=(r,))
        return r, tc.ctype
      r64 = self.em.new_b64()
      if tc.ctype == "int64":
        self.em.emit(f"mov.s64 {r64}, {tc.value};", defs=(r64,))
      else:
        self.em.emit(f"mov.u64 {r64}, {tc.value & 0xFFFFFFFFFFFFFFFF};", defs=(r64,))
      return r64, tc.ctype

    if isinstance(node, CIdent):
      if node.name == "parakeet_tid0":
        return self._emit_tid0_i64(), "int64"
      if node.name == "parakeet_gstride":
        return self._emit_gstride_i64(), "int64"
      entry = self.named_regs.get(node.name)
      if entry is None:
        raise PtxUnsupported(f"unresolved identifier `{node.name}` in direct PTX expression `{raw_expr}`")
      r, ptx_ty = entry
      c_ty = self.named_c_types.get(node.name)
      if ptx_ty == ".pred":
        r32 = self.em.new_b32()
        self.em.emit(f"selp.u32 {r32}, 1, 0, {r};", defs=(r32,), uses=(r,))
        return r32, "int32"
      if ptx_ty in (".b32", ".u32", ".s32"):
        return r, ("uint32" if c_ty == "uint32" else "int32")
      if ptx_ty in (".b64", ".u64", ".s64"):
        return r, ("uint64" if c_ty == "uint64" else "int64")
      raise PtxUnsupported(f"unsupported register type `{ptx_ty}` for `{node.name}` in direct PTX expression")

    if isinstance(node, CAttr):
      sreg = _CUDA_SPECIAL_U32_REGS.get((node.obj, node.attr))
      if sreg is None:
        raise PtxUnsupported(f"unsupported attribute `{node.obj}.{node.attr}` in direct PTX expression `{raw_expr}`")
      r = self.em.new_b32()
      self.em.emit(f"mov.u32 {r}, {sreg};", defs=(r,))
      return r, "uint32"

    if isinstance(node, CCast):
      if node.target_type == "bool":
        p = self._eval_pred_cexpr(node.operand, raw_expr)
        r32 = self.em.new_b32()
        self.em.emit(f"selp.u32 {r32}, 1, 0, {p};", defs=(r32,), uses=(p,))
        return r32, "int32"
      r_in, src_ty = self._eval_cexpr(node.operand, raw_expr)
      return self._coerce_cexpr_reg(r_in, src_ty, node.target_type), node.target_type

    if isinstance(node, CUnary):
      if node.op == "+":
        return self._eval_cexpr(node.operand, raw_expr)
      if node.op == "!":
        p = self._eval_pred_cexpr(node.operand, raw_expr)
        ro = self.em.new_b32()
        self.em.emit(f"selp.u32 {ro}, 0, 1, {p};", defs=(ro,), uses=(p,))
        return ro, "int32"
      ra, ty = self._eval_cexpr(node.operand, raw_expr)
      is_64 = ty in ("int64", "uint64")
      if node.op == "-":
        if is_64:
          rz = self.em.new_b64()
          ro = self.em.new_b64()
          self.em.emit(f"mov.s64 {rz}, 0;", defs=(rz,))
          self.em.emit(f"sub.s64 {ro}, {rz}, {ra};", defs=(ro,), uses=(rz, ra))
        else:
          rz = self.em.new_b32()
          ro = self.em.new_b32()
          self.em.emit(f"mov.u32 {rz}, 0;", defs=(rz,))
          self.em.emit(f"sub.u32 {ro}, {rz}, {ra};", defs=(ro,), uses=(rz, ra))
        return ro, ty
      if node.op == "~":
        if is_64:
          ro = self.em.new_b64()
          self.em.emit(f"xor.b64 {ro}, {ra}, -1;", defs=(ro,), uses=(ra,))
        else:
          ro = self.em.new_b32()
          self.em.emit(f"xor.b32 {ro}, {ra}, 0xffffffff;", defs=(ro,), uses=(ra,))
        return ro, ty
      raise PtxUnsupported(f"unsupported unary op `{node.op}` in direct PTX expression `{raw_expr}`")

    if isinstance(node, CTernary):
      res_ty = self._infer_cexpr_type(node, raw_expr)
      is_64 = res_ty in ("int64", "uint64")
      r_out = self.em.new_b64() if is_64 else self.em.new_b32()
      p_cond = self._eval_pred_cexpr(node.cond, raw_expr)
      lbl_else = self.em.new_label("L_tern_else")
      lbl_end = self.em.new_label("L_tern_end")
      self.em.emit(f"@!{p_cond} bra {lbl_else};", uses=(p_cond,), side_effect=True)
      rt_raw, lt = self._eval_cexpr(node.then_expr, raw_expr)
      rt = self._coerce_cexpr_reg(rt_raw, lt, res_ty)
      self.em.emit(f"mov.{('b64' if is_64 else 'b32')} {r_out}, {rt};", defs=(r_out,), uses=(rt,))
      self.em.emit(f"bra {lbl_end};", side_effect=True)
      self.em.emit_label(lbl_else)
      re_raw, et = self._eval_cexpr(node.else_expr, raw_expr)
      re_v = self._coerce_cexpr_reg(re_raw, et, res_ty)
      self.em.emit(f"mov.{('b64' if is_64 else 'b32')} {r_out}, {re_v};", defs=(r_out,), uses=(re_v,))
      self.em.emit_label(lbl_end)
      return r_out, res_ty

    if isinstance(node, CBinary):
      if node.op in ("&&", "||", "==", "!=", "<", "<=", ">", ">="):
        p = self._eval_pred_cexpr(node, raw_expr)
        ro = self.em.new_b32()
        self.em.emit(f"selp.u32 {ro}, 1, 0, {p};", defs=(ro,), uses=(p,))
        return ro, "int32"

      if node.op in ("<<", ">>"):
        ra, lt = self._eval_cexpr(node.left, raw_expr)
        rb_raw, rt = self._eval_cexpr(node.right, raw_expr)
        rb32 = self._coerce_cexpr_reg(rb_raw, rt, "uint32")
        if lt in ("int64", "uint64"):
          ro = self.em.new_b64()
          op_s = "shl.b64" if node.op == "<<" else ("shr.u64" if lt == "uint64" else "shr.s64")
        else:
          ro = self.em.new_b32()
          op_s = "shl.b32" if node.op == "<<" else ("shr.u32" if lt == "uint32" else "shr.s32")
        self.em.emit(f"{op_s} {ro}, {ra}, {rb32};", defs=(ro,), uses=(ra, rb32))
        return ro, lt

      ra_raw, lt = self._eval_cexpr(node.left, raw_expr)
      rb_raw, rt = self._eval_cexpr(node.right, raw_expr)
      ct = common_c_type(lt, rt)
      ra = self._coerce_cexpr_reg(ra_raw, lt, ct)
      rb = self._coerce_cexpr_reg(rb_raw, rt, ct)
      is_64 = ct in ("int64", "uint64")
      ro = self.em.new_b64() if is_64 else self.em.new_b32()
      if is_64:
        op_map = {
          "+": "add.s64",
          "-": "sub.s64",
          "*": "mul.lo.s64",
          "/": "div.u64" if ct == "uint64" else "div.s64",
          "%": "rem.u64" if ct == "uint64" else "rem.s64",
          "&": "and.b64",
          "|": "or.b64",
          "^": "xor.b64",
        }
      else:
        op_map = {
          "+": "add.u32",
          "-": "sub.u32",
          "*": "mul.lo.u32",
          "/": "div.u32" if ct == "uint32" else "div.s32",
          "%": "rem.u32" if ct == "uint32" else "rem.s32",
          "&": "and.b32",
          "|": "or.b32",
          "^": "xor.b32",
        }
      op_s = op_map.get(node.op)
      if op_s is None:
        raise PtxUnsupported(f"unsupported binary op `{node.op}` in direct PTX expression `{raw_expr}`")
      self.em.emit(f"{op_s} {ro}, {ra}, {rb};", defs=(ro,), uses=(ra, rb))
      return ro, ct

    raise PtxUnsupported(f"unsupported expression `{raw_expr}` in direct PTX")

  def _eval_pred_cexpr(self, node: CExpr, raw_expr: object) -> str:
    try:
      tc = eval_const_cexpr(node)
    except CExprError as exc:
      raise PtxUnsupported(f"invalid constant predicate `{raw_expr}` in direct PTX: {exc}") from exc
    if tc is not None:
      r = self.em.new_b32()
      p = self.em.new_pred()
      self.em.emit(f"mov.u32 {r}, {1 if tc.value != 0 else 0};", defs=(r,))
      self.em.emit(f"setp.ne.u32 {p}, {r}, 0;", defs=(p,), uses=(r,))
      return p

    if isinstance(node, CIdent):
      entry = self.named_regs.get(node.name)
      if entry is None:
        raise PtxUnsupported(f"unresolved identifier `{node.name}` in direct PTX predicate `{raw_expr}`")
      r, ptx_ty = entry
      if ptx_ty == ".pred":
        return r
      p = self.em.new_pred()
      if ptx_ty in (".b64", ".s64", ".u64"):
        self.em.emit(f"setp.ne.s64 {p}, {r}, 0;", defs=(p,), uses=(r,))
      elif ptx_ty in (".b32", ".u32", ".s32"):
        self.em.emit(f"setp.ne.u32 {p}, {r}, 0;", defs=(p,), uses=(r,))
      else:
        raise PtxUnsupported(f"unsupported predicate register type `{ptx_ty}` for `{node.name}` in direct PTX")
      return p

    if isinstance(node, CUnary) and node.op == "!":
      inner = self._eval_pred_cexpr(node.operand, raw_expr)
      p = self.em.new_pred()
      self.em.emit(f"not.pred {p}, {inner};", defs=(p,), uses=(inner,))
      return p

    if isinstance(node, CBinary) and node.op in ("&&", "||"):
      p_res = self.em.new_pred()
      p_lhs = self._eval_pred_cexpr(node.left, raw_expr)
      lbl_done = self.em.new_label("L_sc_done")
      self.em.emit(f"mov.pred {p_res}, {p_lhs};", defs=(p_res,), uses=(p_lhs,))
      if node.op == "&&":
        self.em.emit(f"@!{p_lhs} bra {lbl_done};", uses=(p_lhs,), side_effect=True)
      else:
        self.em.emit(f"@{p_lhs} bra {lbl_done};", uses=(p_lhs,), side_effect=True)
      p_rhs = self._eval_pred_cexpr(node.right, raw_expr)
      self.em.emit(f"mov.pred {p_res}, {p_rhs};", defs=(p_res,), uses=(p_rhs,))
      self.em.emit_label(lbl_done)
      return p_res

    if isinstance(node, CBinary) and node.op in ("==", "!=", "<", "<=", ">", ">="):
      cmp_tok = {"==": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge"}[node.op]
      ra_raw, lt = self._eval_cexpr(node.left, raw_expr)
      rb_raw, rt = self._eval_cexpr(node.right, raw_expr)
      ct = common_c_type(lt, rt)
      ra = self._coerce_cexpr_reg(ra_raw, lt, ct)
      rb = self._coerce_cexpr_reg(rb_raw, rt, ct)
      ptx_cmp_ty = {"int32": "s32", "uint32": "u32", "int64": "s64", "uint64": "u64"}[ct]
      p = self.em.new_pred()
      self.em.emit(f"setp.{cmp_tok}.{ptx_cmp_ty} {p}, {ra}, {rb};", defs=(p,), uses=(ra, rb))
      return p

    r_val, ty = self._eval_cexpr(node, raw_expr)
    p = self.em.new_pred()
    ptx_ty = {"int32": "s32", "uint32": "u32", "int64": "s64", "uint64": "u64"}[ty]
    self.em.emit(f"setp.ne.{ptx_ty} {p}, {r_val}, 0;", defs=(p,), uses=(r_val,))
    return p

  def _eval_u32_expr(self, expr: int | str | ir.Expr) -> str:
    if isinstance(expr, bool):
      r = self.em.new_b32()
      self.em.emit(f"mov.u32 {r}, {1 if expr else 0};", defs=(r,))
      return r
    if isinstance(expr, int):
      r = self.em.new_b32()
      self.em.emit(f"mov.u32 {r}, {expr & 0xFFFFFFFF};", defs=(r,))
      return r
    if isinstance(expr, ir.Expr):
      r = self.em.expr(expr)
      rty = self.em.reg_types.get(r)
      if rty == ".b64":
        r32 = self.em.new_b32()
        self.em.emit(f"cvt.u32.u64 {r32}, {r};", defs=(r32,), uses=(r,))
        return r32
      if rty == ".pred":
        r32 = self.em.new_b32()
        self.em.emit(f"selp.u32 {r32}, 1, 0, {r};", defs=(r32,), uses=(r,))
        return r32
      return r
    s = str(expr).strip()
    if s in self.named_regs:
      r, ty = self.named_regs[s]
      if ty in (".b32", ".u32", ".s32"):
        return r
      if ty in (".b64", ".u64", ".s64"):
        r32 = self.em.new_b32()
        self.em.emit(f"cvt.u32.u64 {r32}, {r};", defs=(r32,), uses=(r,))
        return r32
      if ty == ".pred":
        r32 = self.em.new_b32()
        self.em.emit(f"selp.u32 {r32}, 1, 0, {r};", defs=(r32,), uses=(r,))
        return r32
      raise PtxUnsupported(f"unsupported register type `{ty}` for `{s}` in direct PTX u32 expression")
    node = _parse_c_expr_ptx(s)
    r_val, ty = self._eval_cexpr(node, expr)
    return self._coerce_cexpr_reg(r_val, ty, "uint32")

  def _eval_i64_expr(self, expr: int | str | ir.Expr) -> str:
    if isinstance(expr, bool):
      r = self.em.new_b64()
      self.em.emit(f"mov.s64 {r}, {1 if expr else 0};", defs=(r,))
      return r
    if isinstance(expr, int):
      r = self.em.new_b64()
      self.em.emit(f"mov.s64 {r}, {expr};", defs=(r,))
      return r
    if isinstance(expr, ir.Expr):
      r = self.em.expr(expr)
      if self.em.reg_types.get(r) == ".b32":
        r64 = self.em.new_b64()
        is_u = expr.type.kind == "u"
        self.em.emit(f"cvt.{'u64.u32' if is_u else 's64.s32'} {r64}, {r};", defs=(r64,), uses=(r,))
        return r64
      return r
    s = str(expr).strip()
    if s in self.named_regs:
      r, ty = self.named_regs[s]
      if ty in (".b32", ".u32", ".s32"):
        c_ty = self.named_c_types.get(s, "int32")
        return self._coerce_cexpr_reg(r, "uint32" if c_ty == "uint32" else "int32", "int64")
      return r
    if s == "parakeet_tid0":
      return self._emit_tid0_i64()
    if s == "parakeet_gstride":
      return self._emit_gstride_i64()
    node = _parse_c_expr_ptx(s)
    r_val, ty = self._eval_cexpr(node, expr)
    return self._coerce_cexpr_reg(r_val, ty, "int64")

  def _eval_pred_expr(self, expr: int | str | ir.Expr) -> str:
    if isinstance(expr, ir.Expr):
      r = self.em.expr(expr)
      ty = self.em.reg_types.get(r, ".b32")
      if ty == ".pred":
        return r
      p = self.em.new_pred()
      if ty == ".b64":
        self.em.emit(f"setp.ne.s64 {p}, {r}, 0;", defs=(p,), uses=(r,))
      elif ty == ".b32":
        self.em.emit(f"setp.ne.u32 {p}, {r}, 0;", defs=(p,), uses=(r,))
      else:
        raise PtxUnsupported(f"unsupported IR predicate type `{ty}` in direct PTX")
      return p
    if isinstance(expr, (bool, int)):
      r = self.em.new_b32()
      p = self.em.new_pred()
      self.em.emit(f"mov.u32 {r}, {1 if expr else 0};", defs=(r,))
      self.em.emit(f"setp.ne.u32 {p}, {r}, 0;", defs=(p,), uses=(r,))
      return p
    s = str(expr).strip()
    if s in self.named_regs:
      r, ty = self.named_regs[s]
      if ty == ".pred":
        return r
      p = self.em.new_pred()
      if ty in (".b64", ".s64", ".u64"):
        self.em.emit(f"setp.ne.s64 {p}, {r}, 0;", defs=(p,), uses=(r,))
      elif ty in (".b32", ".u32", ".s32"):
        self.em.emit(f"setp.ne.u32 {p}, {r}, 0;", defs=(p,), uses=(r,))
      else:
        raise PtxUnsupported(f"unsupported predicate type `{ty}` for `{s}` in direct PTX")
      return p
    node = _parse_c_expr_ptx(s)
    return self._eval_pred_cexpr(node, expr)

  def _emit_inc_mod_u32(self, r_stage: str, stages: int) -> None:
    if stages <= 1:
      return
    r_next = self.em.new_b32()
    p_wrap = self.em.new_pred()
    r_zero = self.em.new_b32()
    self.em.emit(f"add.u32 {r_next}, {r_stage}, 1;", defs=(r_next,), uses=(r_stage,))
    self.em.emit(f"setp.eq.u32 {p_wrap}, {r_next}, {stages};", defs=(p_wrap,), uses=(r_next,))
    self.em.emit(f"mov.u32 {r_zero}, 0;", defs=(r_zero,))
    self.em.emit(
      f"selp.u32 {r_stage}, {r_zero}, {r_next}, {p_wrap};",
      defs=(r_stage,),
      uses=(r_zero, r_next, p_wrap),
    )

  def _emit_tid0_i64(self) -> str:
    if "parakeet_tid0" in self.named_regs:
      return self.named_regs["parakeet_tid0"][0]
    cta = self.em.new_b32()
    ntid = self.em.new_b32()
    tid = self.em.new_b32()
    g = self.em.new_b64()
    t64 = self.em.new_b64()
    self.em.emit(f"mov.u32 {cta}, %ctaid.x;", defs=(cta,))
    self.em.emit(f"mov.u32 {ntid}, %ntid.x;", defs=(ntid,))
    self.em.emit(f"mov.u32 {tid}, %tid.x;", defs=(tid,))
    self.em.emit(f"mul.wide.u32 {g}, {cta}, {ntid};", defs=(g,), uses=(cta, ntid))
    self.em.emit(f"cvt.u64.u32 {t64}, {tid};", defs=(t64,), uses=(tid,))
    self.em.emit(f"add.u64 {g}, {g}, {t64};", defs=(g,), uses=(g, t64))
    return self._bind_named("parakeet_tid0", g, ".b64")

  def _emit_gstride_i64(self) -> str:
    if "parakeet_gstride" in self.named_regs:
      return self.named_regs["parakeet_gstride"][0]
    ncta = self.em.new_b32()
    ntid = self.em.new_b32()
    gs = self.em.new_b64()
    if "parakeet_n_ctas" in self.named_regs:
      ncta = self.named_regs["parakeet_n_ctas"][0]
    else:
      self.em.emit(f"mov.u32 {ncta}, %nctaid.x;", defs=(ncta,))
    self.em.emit(f"mov.u32 {ntid}, %ntid.x;", defs=(ntid,))
    self.em.emit(f"mul.wide.u32 {gs}, {ncta}, {ntid};", defs=(gs,), uses=(ncta, ntid))
    return self._bind_named("parakeet_gstride", gs, ".b64")

  def _bind_params(self) -> None:
    for p in self.fn.params:
      if isinstance(p, ScalarArg):
        pty = ".s64" if p.is_runtime_extent else _SCALAR_PTX_PARAM_TYPE.get(p.scalar_type.name)
        if pty is None:
          raise PtxUnsupported(f"unsupported scalar param type {p.scalar_type}")
        pname = f"p_{p.name}"
        self.params.append((pty, pname))
        reg = self.em.new_b64() if p.is_runtime_extent else self.em.new_reg(p.scalar_type)
        if p.scalar_type.name == "bool":
          tmp = self.em.new_b32()
          self.em.emit(f"ld.param.u8 {tmp}, [{pname}];", defs=(tmp,))
          self.em.emit(f"setp.ne.u32 {reg}, {tmp}, 0;", defs=(reg,), uses=(tmp,))
        elif p.scalar_type.name in ("int8", "uint8", "int16", "uint16"):
          self.em.emit(f"ld.param{pty} {reg}, [{pname}];", defs=(reg,))
        elif p.scalar_type.name in ("float16", "bfloat16"):
          h = self.em.new_b16()
          self.em.emit(f"ld.param.u16 {h}, [{pname}];", defs=(h,))
          if p.scalar_type.name == "float16":
            self.em.emit(f"cvt.f32.f16 {reg}, {h};", defs=(reg,), uses=(h,))
          else:
            r32 = self.em.new_b32()
            self.em.emit(f"cvt.u32.u16 {r32}, {h};", defs=(r32,), uses=(h,))
            self.em.emit(f"shl.b32 {r32}, {r32}, 16;", defs=(r32,), uses=(r32,))
            self.em.emit(f"mov.b32 {reg}, {r32};", defs=(reg,), uses=(r32,))
        else:
          self.em.emit(f"ld.param{pty} {reg}, [{pname}];", defs=(reg,))
        if p.var is not None:
          self.em.var_regs[p.var.uid] = reg
        c_ty = "int64" if p.is_runtime_extent else _SCALAR_TO_C_TYPE.get(p.scalar_type.name)
        self._bind_named(p.name, reg, self.em.reg_types.get(reg, ".b64"), c_ty=c_ty)
      elif isinstance(p, BufferArg):
        pname = f"p_{p.emitted_name}"
        self.params.append((".u64", pname))
        reg = self.em.new_b64()
        self.em.emit(f"ld.param.u64 {reg}, [{pname}];", defs=(reg,))
        if p.var is not None:
          self.em.buf_regs[p.var.uid] = reg
        self._bind_named(p.name, reg, ".b64")
        self._bind_named(p.emitted_name, reg, ".b64")
      elif isinstance(p, ErrorFlagArg):
        self.params.append((".u64", f"p_{p.flag_name}"))
        self.params.append((".u64", f"p_{p.info_name}"))
        freg = self.em.new_b64()
        ireg = self.em.new_b64()
        self.em.emit(f"ld.param.u64 {freg}, [p_{p.flag_name}];", defs=(freg,))
        self.em.emit(f"ld.param.u64 {ireg}, [p_{p.info_name}];", defs=(ireg,))
        self.em.flag_reg = freg
        self.em.info_reg = ireg
      elif isinstance(p, TensorMapArg):
        # Pass TMA descriptor as 64-bit global/const pointer to 128-byte CUtensorMap
        pname = f"p_{p.name}"
        self.params.append((".u64", pname))
        reg = self.em.new_b64()
        self.em.emit(f"ld.param.u64 {reg}, [{pname}];", defs=(reg,))
        self.tmap_params[p.name] = reg
        self._bind_named(p.name, reg, ".b64")
      elif isinstance(p, WorkQueueArg):
        pname = f"p_{p.name}"
        self.params.append((".u64", pname))
        reg = self.em.new_b64()
        self.em.emit(f"ld.param.u64 {reg}, [{pname}];", defs=(reg,))
        self._bind_named(p.name, reg, ".b64")
      elif isinstance(p, EpochBarrierArg):
        pa = f"p_{p.arrive_ctr_name}"
        pg = f"p_{p.epoch_gen_name}"
        self.params.append((".u64", pa))
        self.params.append((".u64", pg))
        ra = self.em.new_b64()
        rg = self.em.new_b64()
        self.em.emit(f"ld.param.u64 {ra}, [{pa}];", defs=(ra,))
        self.em.emit(f"ld.param.u64 {rg}, [{pg}];", defs=(rg,))
        self.epoch_params[p.name] = (ra, rg, p.dual_bank)
        self.epoch_args[p.name] = p
      elif isinstance(p, PageCounterArg):
        pname = f"p_{p.name}"
        self.params.append((".u64", pname))
        reg = self.em.new_b64()
        self.em.emit(f"ld.param.u64 {reg}, [{pname}];", defs=(reg,))
        self.page_params[p.name] = reg
        self.page_args[p.name] = p
      else:
        raise PtxUnsupported(f"unsupported KernelParam in direct PTX: {type(p).__name__}")

    # Declare SharedStages and MbarrierChannels (initializing mbarriers in prologue)
    for ss in self.fn.shared_stages:
      if ss.dynamic:
        self.smem_syms[ss.name] = "parakeet_dyn_smem"
      else:
        self._ensure_smem_symbol(ss.name, byte_size=max(16, ss.static_bytes or 4096), align=ss.align_bytes)
    if self.fn.mbarrier_channels:
      if self.sm < 80:
        raise PtxUnsupported("mbarrier channels require sm_80+")
      r_tid = self.em.new_b32()
      p_t0 = self.em.new_pred()
      lbl_mb_done = self.em.new_label("L_mbar_init_done")
      self.em.emit(f"mov.u32 {r_tid}, %tid.x;", defs=(r_tid,))
      self.em.emit(f"setp.eq.u32 {p_t0}, {r_tid}, 0;", defs=(p_t0,), uses=(r_tid,))
      self.em.emit(f"@!{p_t0} bra {lbl_mb_done};", uses=(p_t0,), side_effect=True)
      for mc in self.fn.mbarrier_channels:
        sym = self._ensure_mbar_symbol(mc.name, stages=mc.stages)
        r_mb = self._smem_u32_addr(sym)
        r_cnt = self._eval_u32_expr(max(1, int(mc.arrive_count)))
        self.em.emit_mbarrier_init(r_mb, r_cnt)
      self.em.emit_label(lbl_mb_done)
      self.em.emit("bar.sync 0;", side_effect=True)
    for bvar, count in self.fn.stack_bufs:
      sym = f"parakeet_loc_{bvar.name}"
      nbytes = max(8, int(count) * max(1, bvar.type.elt.itemsize))
      self.decls.append(f".local .align 16 .b8 {sym}[{nbytes}];")
      r = self.em.new_b64()
      self.em.emit(f"mov.u64 {r}, {sym};", defs=(r,))
      self.em.buf_regs[bvar.uid] = r

  @contextmanager
  def _lexical_scope(self):
    """Restore bindings on exit. Writes to outer registers survive the scope."""
    names, types, variables = self.named_regs, self.named_c_types, self.em.var_regs
    self.named_regs = names.copy()
    self.named_c_types = types.copy()
    self.em.var_regs = variables.copy()
    try:
      yield
    finally:
      self.named_regs, self.named_c_types, self.em.var_regs = names, types, variables

  def _emit_scoped(self, body) -> None:
    with self._lexical_scope():
      for sub in body:
        self._emit_stmt(sub)

  def _assignment_value(self, st: AssignStmt):
    rhs = st.rhs
    decl_c_ty: str | None = None
    if st.decl_type is not None:
      if isinstance(st.decl_type, str):
        decl_c_ty = _DECL_STR_TO_C_TYPE.get(st.decl_type.strip())
      else:
        decl_c_ty = _SCALAR_TO_C_TYPE.get(st.decl_type.name)
    if isinstance(rhs, str):
      rs = rhs.strip()
      if rs == "(long long)blockIdx.x * blockDim.x + threadIdx.x" or rs == (
        "(long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x"
      ):
        reg = self._emit_tid0_i64()
        return reg, ".b64", "int64"
      if rs == "(long long)parakeet_n_ctas * (long long)blockDim.x":
        reg = self._emit_gstride_i64()
        return reg, ".b64", "int64"
      clamp_k = extract_cta_clamp_bound(rs)
      if clamp_k is not None:
        r_gd = self.em.new_b32()
        r_cap = self.em.new_b32()
        r_out = self.em.new_b32()
        self.em.emit(f"mov.u32 {r_gd}, %nctaid.x;", defs=(r_gd,))
        self.em.emit(f"mov.u32 {r_cap}, {clamp_k & 0xFFFFFFFF};", defs=(r_cap,))
        self.em.emit(f"min.u32 {r_out}, {r_gd}, {r_cap};", defs=(r_out,), uses=(r_gd, r_cap))
        return r_out, ".b32", "uint32"
      if rs.startswith("min(") and rs.endswith(", parakeet_total)"):
        inner = rs[4 : -len(", parakeet_total)")].strip()
        if inner.endswith(" + parakeet_csize"):
          base_n = inner[: -len(" + parakeet_csize")].strip()
          ra = self._eval_i64_expr(base_n)
          rb = self._eval_i64_expr("parakeet_csize")
          rt = self._eval_i64_expr("parakeet_total")
          rs_add = self.em.new_b64()
          ro = self.em.new_b64()
          self.em.emit(f"add.s64 {rs_add}, {ra}, {rb};", defs=(rs_add,), uses=(ra, rb))
          self.em.emit(f"min.s64 {ro}, {rs_add}, {rt};", defs=(ro,), uses=(rs_add, rt))
          return ro, ".b64", "int64"
      if rs in self.named_regs:
        reg, ptx_ty = self.named_regs[rs]
        source_type = self.named_c_types.get(rs)
        if decl_c_ty and decl_c_ty != source_type:
          integers = ("int32", "uint32", "int64", "uint64")
          if source_type not in integers or decl_c_ty not in integers:
            raise PtxUnsupported(f"conversion from {source_type} to {decl_c_ty} in declaration")
          reg = self._coerce_cexpr_reg(reg, source_type, decl_c_ty)
          ptx_ty = self.em.reg_types[reg]
        return reg, ptx_ty, decl_c_ty or source_type
      node = _parse_c_expr_ptx(rs)
      if decl_c_ty == "bool":
        p = self._eval_pred_cexpr(node, rs)
        return p, ".pred", "bool"
      r_val, val_ty = self._eval_cexpr(node, rs)
      out_ty: CType = decl_c_ty if decl_c_ty in ("int32", "uint32", "int64", "uint64") else val_ty  # type: ignore[assignment]
      r_out = self._coerce_cexpr_reg(r_val, val_ty, out_ty)
      ptx_ty = ".b64" if out_ty in ("int64", "uint64") else ".b32"
      return r_out, ptx_ty, out_ty
    val_r = self.em.expr(rhs)
    return val_r, self.em.reg_types.get(val_r, ".b64"), decl_c_ty

  def _emit_assignment(self, st: AssignStmt) -> None:
    src, src_ty, c_ty = self._assignment_value(st)
    int_types = ("int32", "uint32", "int64", "uint64")
    if st.decl_type is None:
      # Assignment changes the value in the declared register, including on
      # just one edge of a conditional. Never redirect the name at compile time.
      if st.lhs not in self.named_regs:
        raise PtxUnsupported(f"assignment to unbound variable {st.lhs!r}")
      dst, dst_ty = self.named_regs[st.lhs]
      dst_c_ty = self.named_c_types.get(st.lhs)
      if c_ty in int_types and dst_c_ty in int_types:
        src = self._coerce_cexpr_reg(src, c_ty, dst_c_ty)
        src_ty = self.em.reg_types[src]
      if src_ty != dst_ty:
        raise PtxUnsupported(f"assignment conversion {src_ty} to {dst_ty} for {st.lhs!r}")
    else:
      # A declaration initialized from another variable owns its value.
      if st.const and not any(reg == src for reg, _ in self.named_regs.values()):
        self._bind_named(st.lhs, src, src_ty, c_ty=c_ty)
        return
      factory = {
        ".b32": self.em.new_b32,
        ".b64": self.em.new_b64,
        ".pred": self.em.new_pred,
        ".f32": self.em.new_f32,
        ".f64": self.em.new_f64,
        ".b16": self.em.new_b16,
      }.get(src_ty)
      if factory is None:
        raise PtxUnsupported(f"unsupported register type {src_ty} for {st.lhs!r}")
      dst_ty = src_ty
      dst = factory()
      self._bind_named(st.lhs, dst, dst_ty, c_ty=c_ty)
    if dst != src:
      self.em.emit(f"mov{dst_ty} {dst}, {src};", defs=(dst,), uses=(src,))

  def _emit_for_loop(self, st: ForLoop) -> None:
    name = st.var.name if isinstance(st.var, ir.Var) else st.var
    if not st.declare_var and name in self.named_regs:
      # The overflow-safe latch can exit before updating the final induction
      # variable. Use the C++ path if that value is observable after the loop.
      raise PtxUnsupported(f"externally bound loop variable {name!r}")
    loop_plan = analyze_for_loop(st)
    if loop_plan.step_kind in ("compound_div", "compound_shr", "compound_shl", "invalid_compound"):
      raise PtxUnsupported(f"compound ForLoop step `{st.step}` unsupported in direct PTX")
    if loop_plan.step_kind == "const_zero":
      raise PtxUnsupported(f"zero-step ForLoop `{st.var}` is illegal in direct PTX")

    r_start = self._eval_i64_expr(st.start)
    r_stop = self._eval_i64_expr(st.stop)
    r_step = self._eval_i64_expr(st.step)
    r_iv = self.em.new_b64()
    self.em.emit(f"mov.s64 {r_iv}, {r_start};", defs=(r_iv,), uses=(r_start,))
    iv_is_32 = isinstance(st.var, ir.Var) and st.var.type.bits == 32
    r_iv32: str | None = None
    if isinstance(st.var, ir.Var):
      if iv_is_32:
        r_iv32 = self.em.new_b32()
        self.em.var_regs[st.var.uid] = r_iv32
        self._bind_named(st.var.name, r_iv32, ".b32", c_ty=_SCALAR_TO_C_TYPE.get(st.var.type.name, "int32"))
      else:
        self.em.var_regs[st.var.uid] = r_iv
        self._bind_named(st.var.name, r_iv, ".b64", c_ty=_SCALAR_TO_C_TYPE.get(st.var.type.name, "int64"))
    else:
      self._bind_named(st.var, r_iv, ".b64", c_ty="int64")
    for lv in st.local_decls:
      lreg = self.em.new_reg(lv.type)
      self.em.var_regs[lv.uid] = lreg
      self.em.emit_zero_reg(lreg, lv.type)

    lbl_hdr = self.em.new_label("L_for_hdr")
    lbl_end = self.em.new_label("L_for_end")
    latch_cmp = "lt" if loop_plan.inclusive else "le"

    if loop_plan.step_kind in ("const_pos", "known_pos_dynamic"):
      self.em.emit_label(lbl_hdr)
      p_done = self.em.new_pred()
      hdr_cmp = "gt" if loop_plan.inclusive else "ge"
      self.em.emit(f"setp.{hdr_cmp}.s64 {p_done}, {r_iv}, {r_stop};", defs=(p_done,), uses=(r_iv, r_stop))
      self.em.emit(f"@{p_done} bra {lbl_end};", uses=(p_done,), side_effect=True)
      if r_iv32 is not None:
        self.em.emit(f"cvt.u32.u64 {r_iv32}, {r_iv};", defs=(r_iv32,), uses=(r_iv,))
      for sub in st.body:
        self._emit_stmt(sub)
      r_rem = self.em.new_b64()
      p_last = self.em.new_pred()
      self.em.emit(f"sub.s64 {r_rem}, {r_stop}, {r_iv};", defs=(r_rem,), uses=(r_stop, r_iv))
      self.em.emit(f"setp.{latch_cmp}.u64 {p_last}, {r_rem}, {r_step};", defs=(p_last,), uses=(r_rem, r_step))
      self.em.emit(f"@{p_last} bra {lbl_end};", uses=(p_last,), side_effect=True)
      self.em.emit(f"add.s64 {r_iv}, {r_iv}, {r_step};", defs=(r_iv,), uses=(r_iv, r_step))
      self.em.emit(f"bra {lbl_hdr};", side_effect=True)
      self.em.emit_label(lbl_end)
      return

    if loop_plan.step_kind == "const_neg":
      r_zero = self.em.new_b64()
      r_neg_step = self.em.new_b64()
      self.em.emit(f"mov.s64 {r_zero}, 0;", defs=(r_zero,))
      self.em.emit(f"sub.s64 {r_neg_step}, {r_zero}, {r_step};", defs=(r_neg_step,), uses=(r_zero, r_step))
      self.em.emit_label(lbl_hdr)
      p_done = self.em.new_pred()
      hdr_cmp = "lt" if loop_plan.inclusive else "le"
      self.em.emit(f"setp.{hdr_cmp}.s64 {p_done}, {r_iv}, {r_stop};", defs=(p_done,), uses=(r_iv, r_stop))
      self.em.emit(f"@{p_done} bra {lbl_end};", uses=(p_done,), side_effect=True)
      if r_iv32 is not None:
        self.em.emit(f"cvt.u32.u64 {r_iv32}, {r_iv};", defs=(r_iv32,), uses=(r_iv,))
      for sub in st.body:
        self._emit_stmt(sub)
      r_rem = self.em.new_b64()
      p_last = self.em.new_pred()
      self.em.emit(f"sub.s64 {r_rem}, {r_iv}, {r_stop};", defs=(r_rem,), uses=(r_iv, r_stop))
      self.em.emit(f"setp.{latch_cmp}.u64 {p_last}, {r_rem}, {r_neg_step};", defs=(p_last,), uses=(r_rem, r_neg_step))
      self.em.emit(f"@{p_last} bra {lbl_end};", uses=(p_last,), side_effect=True)
      self.em.emit(f"add.s64 {r_iv}, {r_iv}, {r_step};", defs=(r_iv,), uses=(r_iv, r_step))
      self.em.emit(f"bra {lbl_hdr};", side_effect=True)
      self.em.emit_label(lbl_end)
      return

    # Dynamic runtime step: guard step == 0 before entry and dispatch direction by sign.
    r_zero = self.em.new_b64()
    r_neg_step = self.em.new_b64()
    p_pos = self.em.new_pred()
    p_neg = self.em.new_pred()
    p_nz = self.em.new_pred()
    self.em.emit(f"mov.s64 {r_zero}, 0;", defs=(r_zero,))
    self.em.emit(f"setp.gt.s64 {p_pos}, {r_step}, {r_zero};", defs=(p_pos,), uses=(r_step, r_zero))
    self.em.emit(f"setp.lt.s64 {p_neg}, {r_step}, {r_zero};", defs=(p_neg,), uses=(r_step, r_zero))
    self.em.emit(f"or.pred {p_nz}, {p_pos}, {p_neg};", defs=(p_nz,), uses=(p_pos, p_neg))
    self.em.emit(f"@!{p_nz} bra {lbl_end};", uses=(p_nz,), side_effect=True)
    self.em.emit(f"sub.s64 {r_neg_step}, {r_zero}, {r_step};", defs=(r_neg_step,), uses=(r_zero, r_step))

    self.em.emit_label(lbl_hdr)
    p_asc_ok = self.em.new_pred()
    p_desc_ok = self.em.new_pred()
    p_run_asc = self.em.new_pred()
    p_run_desc = self.em.new_pred()
    p_run = self.em.new_pred()
    asc_cmp = "le" if loop_plan.inclusive else "lt"
    desc_cmp = "ge" if loop_plan.inclusive else "gt"
    self.em.emit(f"setp.{asc_cmp}.s64 {p_asc_ok}, {r_iv}, {r_stop};", defs=(p_asc_ok,), uses=(r_iv, r_stop))
    self.em.emit(f"setp.{desc_cmp}.s64 {p_desc_ok}, {r_iv}, {r_stop};", defs=(p_desc_ok,), uses=(r_iv, r_stop))
    self.em.emit(f"and.pred {p_run_asc}, {p_pos}, {p_asc_ok};", defs=(p_run_asc,), uses=(p_pos, p_asc_ok))
    self.em.emit(f"and.pred {p_run_desc}, {p_neg}, {p_desc_ok};", defs=(p_run_desc,), uses=(p_neg, p_desc_ok))
    self.em.emit(f"or.pred {p_run}, {p_run_asc}, {p_run_desc};", defs=(p_run,), uses=(p_run_asc, p_run_desc))
    self.em.emit(f"@!{p_run} bra {lbl_end};", uses=(p_run,), side_effect=True)
    if r_iv32 is not None:
      self.em.emit(f"cvt.u32.u64 {r_iv32}, {r_iv};", defs=(r_iv32,), uses=(r_iv,))
    for sub in st.body:
      self._emit_stmt(sub)
    lbl_latch_desc = self.em.new_label("L_for_latch_desc")
    lbl_inc = self.em.new_label("L_for_inc")
    self.em.emit(f"@!{p_pos} bra {lbl_latch_desc};", uses=(p_pos,), side_effect=True)
    r_rem_pos = self.em.new_b64()
    p_last_pos = self.em.new_pred()
    self.em.emit(f"sub.s64 {r_rem_pos}, {r_stop}, {r_iv};", defs=(r_rem_pos,), uses=(r_stop, r_iv))
    self.em.emit(
      f"setp.{latch_cmp}.u64 {p_last_pos}, {r_rem_pos}, {r_step};", defs=(p_last_pos,), uses=(r_rem_pos, r_step)
    )
    self.em.emit(f"@{p_last_pos} bra {lbl_end};", uses=(p_last_pos,), side_effect=True)
    self.em.emit(f"bra {lbl_inc};", side_effect=True)
    self.em.emit_label(lbl_latch_desc)
    r_rem_neg = self.em.new_b64()
    p_last_neg = self.em.new_pred()
    self.em.emit(f"sub.s64 {r_rem_neg}, {r_iv}, {r_stop};", defs=(r_rem_neg,), uses=(r_iv, r_stop))
    self.em.emit(
      f"setp.{latch_cmp}.u64 {p_last_neg}, {r_rem_neg}, {r_neg_step};",
      defs=(p_last_neg,),
      uses=(r_rem_neg, r_neg_step),
    )
    self.em.emit(f"@{p_last_neg} bra {lbl_end};", uses=(p_last_neg,), side_effect=True)
    self.em.emit_label(lbl_inc)
    self.em.emit(f"add.s64 {r_iv}, {r_iv}, {r_step};", defs=(r_iv,), uses=(r_iv, r_step))
    self.em.emit(f"bra {lbl_hdr};", side_effect=True)
    self.em.emit_label(lbl_end)
    return

  def _emit_stmt(self, st: KernelStmt) -> None:
    if isinstance(st, IRStmtBlock):
      self.em.block(list(st.stmts))
      return

    if isinstance(st, LocalDeclsForIR):
      from .cfamily import defined_vars

      for uid, v in sorted(defined_vars(list(st.stmts), into_parloops=True).items()):
        if uid in st.declared_uids or isinstance(v.type, BufType):
          continue
        reg = self.em.new_reg(v.type)
        self.em.var_regs[uid] = reg
        self.em.emit_zero_reg(reg, v.type)
      return

    if isinstance(st, BuiltinThreadIds):
      if st.need_blk:
        r32 = self.em.new_b32()
        r64 = self.em.new_b64()
        self.em.emit(f"mov.u32 {r32}, %ctaid.x;", defs=(r32,))
        self.em.emit(f"cvt.s64.u32 {r64}, {r32};", defs=(r64,), uses=(r32,))
        self._bind_named(st.blk_name, r64, ".b64", c_ty="int64")
      if st.need_tid:
        r32 = self.em.new_b32()
        self.em.emit(f"mov.u32 {r32}, %tid.x;", defs=(r32,))
        self._bind_named(st.tid_name, r32, ".b32", c_ty="int32")
      if st.need_wid:
        r32 = self.em.new_b32()
        self.em.emit(f"mov.u32 {r32}, %tid.x;", defs=(r32,))
        self.em.emit(f"shr.u32 {r32}, {r32}, 5;", defs=(r32,), uses=(r32,))
        self._bind_named(st.wid_name, r32, ".b32", c_ty="int32")
      if st.need_lane:
        r32 = self.em.new_b32()
        self.em.emit(f"mov.u32 {r32}, %laneid;", defs=(r32,))
        self._bind_named(st.lane_name, r32, ".b32", c_ty="uint32" if st.lane_unsigned else "int32")
      return

    if isinstance(st, ScalarDecl):
      vt = st.scalar_type if st.scalar_type is not None else (st.var.type if isinstance(st.var, ir.Var) else Int64)
      vname = st.var.name if isinstance(st.var, ir.Var) else st.var
      reg = self.em.new_reg(vt)
      if st.init_expr is not None:
        src = self.em.expr(st.init_expr)
        rty = self.em.reg_types[reg]
        self.em.emit(f"mov{rty} {reg}, {src};", defs=(reg,), uses=(src,))
      elif st.raw_c_init is not None:
        rty = self.em.reg_types[reg]
        rs = st.raw_c_init.strip()
        if rty == ".b32":
          src = self._eval_u32_expr(rs)
          self.em.emit(f"mov.b32 {reg}, {src};", defs=(reg,), uses=(src,))
        elif rty == ".b64":
          src = self._eval_i64_expr(rs)
          self.em.emit(f"mov.b64 {reg}, {src};", defs=(reg,), uses=(src,))
        elif rty == ".pred":
          src = self._eval_pred_expr(rs)
          self.em.emit(f"mov.pred {reg}, {src};", defs=(reg,), uses=(src,))
        elif rs in ("0", "0.0", "0.0f", "0.0F", "0.0L"):
          self.em.emit_zero_reg(reg, vt)
        else:
          raise PtxUnsupported(f"unsupported ScalarDecl raw_c_init `{rs}` for type `{vt}` in direct PTX")
      else:
        self.em.emit_zero_reg(reg, vt)
      if isinstance(st.var, ir.Var):
        self.em.var_regs[st.var.uid] = reg
      self._bind_named(vname, reg, self.em.reg_types[reg], c_ty=_SCALAR_TO_C_TYPE.get(vt.name))
      return

    if isinstance(st, SharedArrayDecl):
      elem_b = max(1, st.elt_type.itemsize)
      cnt = 1 if st.count is None else (st.count if isinstance(st.count, int) else 64)
      self._ensure_smem_symbol(st.name, byte_size=cnt * elem_b, align=max(8, st.align_bytes))
      return

    if isinstance(st, AssignStmt):
      self._emit_assignment(st)
      return

    if isinstance(st, ReturnGuard):
      p_ret = self._eval_pred_expr(st.cond_expr)
      lbl_cont = self.em.new_label("L_guard_ok")
      self.em.emit(f"@!{p_ret} bra {lbl_cont};", uses=(p_ret,), side_effect=True)
      self.em.emit("ret;", side_effect=True)
      self.em.emit_label(lbl_cont)
      return

    if isinstance(st, SyncThreads):
      if st.scope == IssueScope.CTA_PAIR_2SM and self.sm >= 90:
        self.em.emit("barrier.cluster.arrive;", side_effect=True)
        self.em.emit("barrier.cluster.wait;", side_effect=True)
      else:
        self.em.emit("bar.sync 0;", side_effect=True)
      return

    if isinstance(st, ScopeGuard):
      sg_plan = analyze_scope_guard(st)
      if sg_plan.mode == "explicit_pred":
        assert sg_plan.pred_expr is not None
        p_run = self._eval_pred_expr(sg_plan.pred_expr)
      elif sg_plan.mode == "elected_leader":
        p_run = self.em.new_pred()
        if self.sm >= 90:
          r_dummy = self.em.new_b32()
          self.em.emit(f"elect.sync {r_dummy}|{p_run}, 0xffffffff;", defs=(r_dummy, p_run), side_effect=True)
        else:
          r_lane = self.em.new_b32()
          self.em.emit(f"mov.u32 {r_lane}, %laneid;", defs=(r_lane,))
          self.em.emit(f"setp.eq.u32 {p_run}, {r_lane}, 0;", defs=(p_run,), uses=(r_lane,))
      elif sg_plan.mode == "lane_id":
        p_run = self.em.new_pred()
        r_lane = self.em.new_b32()
        self.em.emit(f"mov.u32 {r_lane}, %laneid;", defs=(r_lane,))
        self.em.emit(f"setp.eq.u32 {p_run}, {r_lane}, {sg_plan.lane_id};", defs=(p_run,), uses=(r_lane,))
      else:
        p_run = self.em.new_pred()
        r_tid = self.em.new_b32()
        self.em.emit(f"mov.u32 {r_tid}, %tid.x;", defs=(r_tid,))
        self.em.emit(f"setp.eq.u32 {p_run}, {r_tid}, {sg_plan.lane_id};", defs=(p_run,), uses=(r_tid,))
      lbl_skip = self.em.new_label("L_scope_skip")
      self.em.emit(f"@!{p_run} bra {lbl_skip};", uses=(p_run,), side_effect=True)
      self._emit_scoped(st.body)
      self.em.emit_label(lbl_skip)
      return

    if isinstance(st, BlockScope):
      self._emit_scoped(st.body)
      return

    if isinstance(st, IfBranch):
      p = self._eval_pred_expr(st.cond)
      lbl_else = self.em.new_label("L_else")
      lbl_end = self.em.new_label("L_endif")
      self.em.emit(f"@!{p} bra {lbl_else if st.else_body else lbl_end};", uses=(p,), side_effect=True)
      self._emit_scoped(st.then_body)
      if st.else_body:
        self.em.emit(f"bra {lbl_end};", side_effect=True)
        self.em.emit_label(lbl_else)
        self._emit_scoped(st.else_body)
      self.em.emit_label(lbl_end)
      return

    if isinstance(st, ForLoop):
      with self._lexical_scope():
        self._emit_for_loop(st)
      return

    if isinstance(st, GridStrideLoop):
      r_tot = self._eval_i64_expr(st.total_expr)
      r_tid0 = self._emit_tid0_i64()
      r_gs = self._emit_gstride_i64()
      if st.warp_level:
        shift = st.subgroup_size.bit_length() - 1
        r_t0w = self.em.new_b64()
        r_gsw = self.em.new_b64()
        self.em.emit(f"shr.u64 {r_t0w}, {r_tid0}, {shift};", defs=(r_t0w,), uses=(r_tid0,))
        self.em.emit(f"shr.u64 {r_gsw}, {r_gs}, {shift};", defs=(r_gsw,), uses=(r_gs,))
        r_tid0, r_gs = r_t0w, r_gsw
      r_flat = self.em.new_b64()
      self.em.emit(f"mov.s64 {r_flat}, {r_tid0};", defs=(r_flat,), uses=(r_tid0,))
      lbl_hdr = self.em.new_label("L_gs_hdr")
      lbl_end = self.em.new_label("L_gs_end")
      self.em.emit_label(lbl_hdr)
      p_done = self.em.new_pred()
      self.em.emit(f"setp.ge.s64 {p_done}, {r_flat}, {r_tot};", defs=(p_done,), uses=(r_flat, r_tot))
      self.em.emit(f"@{p_done} bra {lbl_end};", uses=(p_done,), side_effect=True)
      if st.kind == "flat":
        self.em.var_regs[st.iv.uid] = r_flat
        self._bind_named(st.iv.name, r_flat, ".b64")
      else:
        assert st.row_var is not None and st.width_expr is not None
        r_w = self._eval_i64_expr(st.width_expr)
        r_row = self.em.new_b64()
        r_col = self.em.new_b64()
        r_mul = self.em.new_b64()
        self.em.emit(f"div.s64 {r_row}, {r_flat}, {r_w};", defs=(r_row,), uses=(r_flat, r_w))
        self.em.emit(f"mul.lo.s64 {r_mul}, {r_row}, {r_w};", defs=(r_mul,), uses=(r_row, r_w))
        self.em.emit(f"sub.s64 {r_col}, {r_flat}, {r_mul};", defs=(r_col,), uses=(r_flat, r_mul))
        self.em.var_regs[st.row_var.uid] = r_row
        self.em.var_regs[st.iv.uid] = r_col
      for sub in st.body:
        self._emit_stmt(sub)
      self.em.emit(f"add.s64 {r_flat}, {r_flat}, {r_gs};", defs=(r_flat,), uses=(r_flat, r_gs))
      self.em.emit(f"bra {lbl_hdr};", side_effect=True)
      self.em.emit_label(lbl_end)
      return

    # ---- Stage 3A: Packed 1-bit Arrow validity bitmap unpacking & Warp collectives ----
    if isinstance(st, PackedNullUnpack):
      b_reg = self.named_regs[st.bitmap_buf][0]
      r_idx = self._eval_i64_expr(st.index_expr)
      r_off = self._eval_i64_expr(st.bit_offset_expr)
      r_bit = self.em.new_b64()
      r_byte_off = self.em.new_b64()
      r_ptr = self.em.new_b64()
      r_byte = self.em.new_b32()
      r_shift = self.em.new_b32()
      r_b32 = self.em.new_b32()
      r_bitval = self.em.new_b32()
      p_valid = self.em.new_pred()
      self.em.emit(f"add.s64 {r_bit}, {r_idx}, {r_off};", defs=(r_bit,), uses=(r_idx, r_off))
      self.em.emit(f"shr.u64 {r_byte_off}, {r_bit}, 3;", defs=(r_byte_off,), uses=(r_bit,))
      self.em.emit(f"add.u64 {r_ptr}, {b_reg}, {r_byte_off};", defs=(r_ptr,), uses=(b_reg, r_byte_off))
      self.em.emit(f"ld.global.nc.u8 {r_byte}, [{r_ptr}];", defs=(r_byte,), uses=(r_ptr,))
      self.em.emit(f"cvt.u32.u64 {r_b32}, {r_bit};", defs=(r_b32,), uses=(r_bit,))
      self.em.emit(f"and.b32 {r_shift}, {r_b32}, 7;", defs=(r_shift,), uses=(r_b32,))
      self.em.emit(f"shr.u32 {r_bitval}, {r_byte}, {r_shift};", defs=(r_bitval,), uses=(r_byte, r_shift))
      self.em.emit(f"and.b32 {r_bitval}, {r_bitval}, 1;", defs=(r_bitval,), uses=(r_bitval,))
      self.em.emit(f"setp.ne.u32 {p_valid}, {r_bitval}, 0;", defs=(p_valid,), uses=(r_bitval,))
      self._bind_named(st.out_valid_var, p_valid, ".pred")
      return

    if isinstance(st, WarpBallotStep):
      num_warps = int(st.num_warps)
      if num_warps < 1 or num_warps > 32:
        raise PtxUnsupported(f"WarpBallotStep num_warps={num_warps} out of supported range [1, 32]")
      p_keep = self._eval_pred_expr(st.keep_var)
      r_mask = self.em.new_b32()
      r_lane = self.em.new_b32()
      r_tid = self.em.new_b32()
      r_wid = self.em.new_b32()
      r_one = self.em.new_b32()
      r_lom = self.em.new_b32()
      r_and = self.em.new_b32()
      r_loff = self.em.new_b32()
      r_wcnt = self.em.new_b32()
      self.em.emit(
        f"vote.sync.ballot.b32 {r_mask}, {p_keep}, 0xffffffff;",
        defs=(r_mask,),
        uses=(p_keep,),
        side_effect=True,
      )
      self.em.emit(f"mov.u32 {r_lane}, %laneid;", defs=(r_lane,))
      self.em.emit(f"mov.u32 {r_tid}, %tid.x;", defs=(r_tid,))
      self.em.emit(f"shr.u32 {r_wid}, {r_tid}, 5;", defs=(r_wid,), uses=(r_tid,))
      self.em.emit(f"mov.u32 {r_one}, 1;", defs=(r_one,))
      self.em.emit(f"shl.b32 {r_lom}, {r_one}, {r_lane};", defs=(r_lom,), uses=(r_one, r_lane))
      self.em.emit(f"sub.u32 {r_lom}, {r_lom}, 1;", defs=(r_lom,), uses=(r_lom,))
      self.em.emit(f"and.b32 {r_and}, {r_mask}, {r_lom};", defs=(r_and,), uses=(r_mask, r_lom))
      self.em.emit(f"popc.b32 {r_loff}, {r_and};", defs=(r_loff,), uses=(r_and,))
      self.em.emit(f"popc.b32 {r_wcnt}, {r_mask};", defs=(r_wcnt,), uses=(r_mask,))
      sh_sym = self._ensure_smem_symbol(st.sh_wcnt_name, byte_size=max(32, num_warps * 4), align=4)
      stot_sym = self._ensure_smem_symbol(st.step_tot_name, byte_size=4, align=4)
      r_sh = self._smem_u32_addr(sh_sym)
      r_stot = self._smem_u32_addr(stot_sym)
      r_woff = self.em.new_b32()
      r_wptr = self.em.new_b32()
      p_l0 = self.em.new_pred()
      lbl_skip_wc = self.em.new_label("L_wb_skip_wc")
      self.em.emit(f"setp.eq.u32 {p_l0}, {r_lane}, 0;", defs=(p_l0,), uses=(r_lane,))
      self.em.emit(f"@!{p_l0} bra {lbl_skip_wc};", uses=(p_l0,), side_effect=True)
      self.em.emit(f"shl.b32 {r_woff}, {r_wid}, 2;", defs=(r_woff,), uses=(r_wid,))
      self.em.emit(f"add.u32 {r_wptr}, {r_sh}, {r_woff};", defs=(r_wptr,), uses=(r_sh, r_woff))
      self.em.emit(f"st.shared.u32 [{r_wptr}], {r_wcnt};", uses=(r_wptr, r_wcnt), side_effect=True)
      self.em.emit_label(lbl_skip_wc)
      self.em.emit("bar.sync 0;", side_effect=True)

      # Warp 0 performs cross-warp exclusive prefix scan over sh_wcnt[0..num_warps-1],
      # writes the step total to step_tot, and stores exclusive warp offsets back into sh_wcnt.
      p_not_w0 = self.em.new_pred()
      lbl_skip_scan = self.em.new_label("L_wb_skip_scan")
      self.em.emit(f"setp.ne.u32 {p_not_w0}, {r_wid}, 0;", defs=(p_not_w0,), uses=(r_wid,))
      self.em.emit(f"@{p_not_w0} bra {lbl_skip_scan};", uses=(p_not_w0,), side_effect=True)
      r_wo = self.em.new_b32()
      self.em.emit(f"mov.u32 {r_wo}, 0;", defs=(r_wo,))
      r_loff_b = self.em.new_b32()
      r_lptr = self.em.new_b32()
      p_oob = self.em.new_pred()
      lbl_skip_ld = self.em.new_label("L_wb_skip_ld")
      self.em.emit(f"shl.b32 {r_loff_b}, {r_lane}, 2;", defs=(r_loff_b,), uses=(r_lane,))
      self.em.emit(f"add.u32 {r_lptr}, {r_sh}, {r_loff_b};", defs=(r_lptr,), uses=(r_sh, r_loff_b))
      self.em.emit(f"setp.ge.u32 {p_oob}, {r_lane}, {num_warps};", defs=(p_oob,), uses=(r_lane,))
      self.em.emit(f"@{p_oob} bra {lbl_skip_ld};", uses=(p_oob,), side_effect=True)
      self.em.emit(f"ld.shared.u32 {r_wo}, [{r_lptr}];", defs=(r_wo,), uses=(r_lptr,))
      self.em.emit_label(lbl_skip_ld)
      r_wx = self.em.new_b32()
      self.em.emit(f"mov.b32 {r_wx}, {r_wo};", defs=(r_wx,), uses=(r_wo,))
      off = 1
      while off < num_warps:
        r_wy = self.em.new_b32()
        r_sum = self.em.new_b32()
        p_ge = self.em.new_pred()
        self.em.emit(
          f"shfl.sync.up.b32 {r_wy}, {r_wx}, {off}, 0, 0xffffffff;",
          defs=(r_wy,),
          uses=(r_wx,),
          side_effect=True,
        )
        self.em.emit(f"setp.ge.u32 {p_ge}, {r_lane}, {off};", defs=(p_ge,), uses=(r_lane,))
        self.em.emit(f"add.u32 {r_sum}, {r_wx}, {r_wy};", defs=(r_sum,), uses=(r_wx, r_wy))
        self.em.emit(f"selp.u32 {r_wx}, {r_sum}, {r_wx}, {p_ge};", defs=(r_wx,), uses=(r_sum, r_wx, p_ge))
        off <<= 1
      p_not_last = self.em.new_pred()
      lbl_skip_stot = self.em.new_label("L_wb_skip_stot")
      self.em.emit(f"setp.ne.u32 {p_not_last}, {r_lane}, {num_warps - 1};", defs=(p_not_last,), uses=(r_lane,))
      self.em.emit(f"@{p_not_last} bra {lbl_skip_stot};", uses=(p_not_last,), side_effect=True)
      self.em.emit(f"st.shared.u32 [{r_stot}], {r_wx};", uses=(r_stot, r_wx), side_effect=True)
      self.em.emit_label(lbl_skip_stot)
      lbl_skip_excl = self.em.new_label("L_wb_skip_excl")
      self.em.emit(f"@{p_oob} bra {lbl_skip_excl};", uses=(p_oob,), side_effect=True)
      r_excl = self.em.new_b32()
      self.em.emit(f"sub.u32 {r_excl}, {r_wx}, {r_wo};", defs=(r_excl,), uses=(r_wx, r_wo))
      self.em.emit(f"st.shared.u32 [{r_lptr}], {r_excl};", uses=(r_lptr, r_excl), side_effect=True)
      self.em.emit_label(lbl_skip_excl)
      self.em.emit_label(lbl_skip_scan)
      self.em.emit("bar.sync 0;", side_effect=True)
      self._bind_named(st.out_loff_var, r_loff, ".b32")
      return

    if isinstance(st, WarpReduce):
      if st.subgroup_size != 32:
        raise PtxUnsupported(f"WarpReduce subgroup_size={st.subgroup_size} unsupported in direct PTX (need 32)")
      delta = st.subgroup_size // 2
      while delta > 0:
        for av, pv in zip(st.acc_vars, st.peer_vars, strict=True):
          ar = self.em.var_regs[av.uid]
          pr = self.em.emit_shfl_down(ar, delta, av.type)
          self.em.var_regs[pv.uid] = pr
        if st.combiner_stmts:
          self.em.block(list(st.combiner_stmts))
        new_vals = [self.em.expr(ce) for ce in st.combiner_exprs]
        for av, res in zip(st.acc_vars, new_vals, strict=True):
          ar = self.em.var_regs[av.uid]
          self.em.emit(f"mov{self.em.reg_types[ar]} {ar}, {res};", defs=(ar,), uses=(res,))
        delta >>= 1
      if st.broadcast_lane0:
        for av in st.acc_vars:
          ar = self.em.var_regs[av.uid]
          bc = self.em.emit_shfl_bcast(ar, 0, av.type)
          self.em.emit(f"mov{self.em.reg_types[ar]} {ar}, {bc};", defs=(ar,), uses=(bc,))
      return

    # ---- Stage 3B: cp.async, MmaSync (FP16/BF16/TF32), RingPipeline, TileContract ----
    if isinstance(st, CpAsyncCopy):
      if self.sm < 80:
        raise PtxUnsupported("cp.async requires sm_80+")
      if st.src_global not in self.named_regs:
        raise PtxUnsupported(f"unresolved CpAsyncCopy src_global `{st.src_global}` in direct PTX")
      pred_reg: str | None = None
      if st.pred_expr is not None:
        const_p = self._try_const_int(st.pred_expr)
        if const_p is not None:
          if const_p == 0:
            return
        else:
          pred_reg = self._eval_pred_expr(st.pred_expr)
      sh_sym = self._ensure_smem_symbol(st.dst_smem)
      r_sh = self._smem_u32_addr(sh_sym)
      r_g = self.named_regs[st.src_global][0]
      nb = int(st.nbytes)
      if nb not in (4, 8, 16):
        raise PtxUnsupported(f"cp.async invalid nbytes={nb} in direct PTX")
      cache_op = "cg" if nb == 16 else "ca"
      if pred_reg is not None:
        lbl_skip_cp = self.em.new_label("L_cp_skip")
        self.em.emit(f"@!{pred_reg} bra {lbl_skip_cp};", uses=(pred_reg,), side_effect=True)
        self.em.emit_cp_async(r_sh, r_g, nb, cache_op=cache_op)
        self.em.emit_label(lbl_skip_cp)
      else:
        self.em.emit_cp_async(r_sh, r_g, nb, cache_op=cache_op)
      return

    if isinstance(st, CpAsyncCommit):
      if self.sm < 80:
        raise PtxUnsupported("cp.async.commit_group requires sm_80+")
      self.em.emit_cp_async_commit()
      return

    if isinstance(st, CpAsyncWait):
      if self.sm < 80:
        raise PtxUnsupported("cp.async.wait_group requires sm_80+")
      self.em.emit_cp_async_wait(int(st.wait_group))
      return

    if isinstance(st, RingPipeline):
      stages = int(st.stages)
      bk = int(st.bk)
      if stages < 1 or bk <= 0:
        raise PtxUnsupported(f"RingPipeline invalid stages={stages}, bk={bk}")
      if st.sync == "cp_async" and self.sm < 80:
        raise PtxUnsupported("RingPipeline(sync='cp_async') requires sm_80+")
      if st.sync == "mbarrier_tma" and (self.sm < 90 or not st.mbar_channel):
        raise PtxUnsupported("RingPipeline(sync='mbarrier_tma') requires sm_90+ and mbar_channel")
      ks_const = self._try_const_int(st.k_start)
      ke_const = self._try_const_int(st.k_end)
      if ks_const is not None and ke_const is not None and ks_const >= ke_const:
        # Statically zero-trip range: eliminate loads, compute, and barriers completely.
        return
      r_kstart = self._eval_i64_expr(st.k_start)
      r_kend = self._eval_i64_expr(st.k_end)
      lbl_ring_end = self.em.new_label("L_ring_end")
      p_empty = self.em.new_pred()
      self.em.emit(f"setp.ge.s64 {p_empty}, {r_kstart}, {r_kend};", defs=(p_empty,), uses=(r_kstart, r_kend))
      self.em.emit(f"@{p_empty} bra {lbl_ring_end};", uses=(p_empty,), side_effect=True)

      r_span = self.em.new_b64()
      r_span_adj = self.em.new_b64()
      r_bk64 = self.em.new_b64()
      r_ntiles = self.em.new_b64()
      self.em.emit(f"sub.s64 {r_span}, {r_kend}, {r_kstart};", defs=(r_span,), uses=(r_kend, r_kstart))
      self.em.emit(f"add.s64 {r_span_adj}, {r_span}, {bk - 1};", defs=(r_span_adj,), uses=(r_span,))
      self.em.emit(f"mov.s64 {r_bk64}, {bk};", defs=(r_bk64,))
      self.em.emit(f"div.s64 {r_ntiles}, {r_span_adj}, {r_bk64};", defs=(r_ntiles,), uses=(r_span_adj, r_bk64))

      from .kernel_ir import walk_kernel_stmts as _walk_kstmts

      load_has_wait = any(isinstance(sub, CpAsyncWait) for sub in _walk_kstmts(st.load_body))
      use_pipelined_cp = st.sync == "cp_async" and stages >= 2 and not load_has_wait

      if use_pipelined_cp:
        # Multi-stage cp.async ring: prologue primes min(stages - 1, ntiles) stages,
        # steady-state prefetches + wait_group(stages - 1), tail drains via wait_group(0).
        r_sm1 = self.em.new_b64()
        r_prime_lim = self.em.new_b64()
        self.em.emit(f"mov.s64 {r_sm1}, {stages - 1};", defs=(r_sm1,))
        self.em.emit(f"min.s64 {r_prime_lim}, {r_ntiles}, {r_sm1};", defs=(r_prime_lim,), uses=(r_ntiles, r_sm1))
        r_pt = self.em.new_b64()
        r_pk = self.em.new_b64()
        r_pstage = self.em.new_b32()
        self.em.emit(f"mov.s64 {r_pt}, 0;", defs=(r_pt,))
        self.em.emit(f"mov.s64 {r_pk}, {r_kstart};", defs=(r_pk,), uses=(r_kstart,))
        self.em.emit(f"mov.u32 {r_pstage}, 0;", defs=(r_pstage,))
        lbl_pro_hdr = self.em.new_label("L_ring_pro_hdr")
        lbl_pro_end = self.em.new_label("L_ring_pro_end")
        self.em.emit_label(lbl_pro_hdr)
        p_pro_done = self.em.new_pred()
        self.em.emit(f"setp.ge.s64 {p_pro_done}, {r_pt}, {r_prime_lim};", defs=(p_pro_done,), uses=(r_pt, r_prime_lim))
        self.em.emit(f"@{p_pro_done} bra {lbl_pro_end};", uses=(p_pro_done,), side_effect=True)
        self._bind_named("parakeet_k", r_pk, ".b64")
        self._bind_named("parakeet_stage", r_pstage, ".b32")
        self._bind_named("parakeet_prod_stage", r_pstage, ".b32")
        for sub in st.load_body:
          self._emit_stmt(sub)
        self.em.emit(f"add.s64 {r_pt}, {r_pt}, 1;", defs=(r_pt,), uses=(r_pt,))
        self.em.emit(f"add.s64 {r_pk}, {r_pk}, {bk};", defs=(r_pk,), uses=(r_pk,))
        self._emit_inc_mod_u32(r_pstage, stages)
        self.em.emit(f"bra {lbl_pro_hdr};", side_effect=True)
        self.em.emit_label(lbl_pro_end)

        r_ct = self.em.new_b64()
        r_ck = self.em.new_b64()
        r_cstage = self.em.new_b32()
        self.em.emit(f"mov.s64 {r_ct}, 0;", defs=(r_ct,))
        self.em.emit(f"mov.s64 {r_ck}, {r_kstart};", defs=(r_ck,), uses=(r_kstart,))
        self.em.emit(f"mov.u32 {r_cstage}, 0;", defs=(r_cstage,))
        lbl_main_hdr = self.em.new_label("L_ring_hdr")
        self.em.emit_label(lbl_main_hdr)
        p_main_done = self.em.new_pred()
        self.em.emit(f"setp.ge.s64 {p_main_done}, {r_ct}, {r_ntiles};", defs=(p_main_done,), uses=(r_ct, r_ntiles))
        self.em.emit(f"@{p_main_done} bra {lbl_ring_end};", uses=(p_main_done,), side_effect=True)
        p_has_pf = self.em.new_pred()
        lbl_tail_wait = self.em.new_label("L_ring_tail_wait")
        lbl_after_wait = self.em.new_label("L_ring_after_wait")
        self.em.emit(f"setp.lt.s64 {p_has_pf}, {r_pt}, {r_ntiles};", defs=(p_has_pf,), uses=(r_pt, r_ntiles))
        self.em.emit(f"@!{p_has_pf} bra {lbl_tail_wait};", uses=(p_has_pf,), side_effect=True)
        self._bind_named("parakeet_k", r_pk, ".b64")
        self._bind_named("parakeet_stage", r_pstage, ".b32")
        self._bind_named("parakeet_prod_stage", r_pstage, ".b32")
        for sub in st.load_body:
          self._emit_stmt(sub)
        self.em.emit(f"add.s64 {r_pt}, {r_pt}, 1;", defs=(r_pt,), uses=(r_pt,))
        self.em.emit(f"add.s64 {r_pk}, {r_pk}, {bk};", defs=(r_pk,), uses=(r_pk,))
        self._emit_inc_mod_u32(r_pstage, stages)
        self.em.emit_cp_async_wait(stages - 1)
        self.em.emit(f"bra {lbl_after_wait};", side_effect=True)
        self.em.emit_label(lbl_tail_wait)
        self.em.emit_cp_async_wait(0)
        self.em.emit_label(lbl_after_wait)
        self.em.emit("bar.sync 0;", side_effect=True)
        self._bind_named("parakeet_k", r_ck, ".b64")
        self._bind_named("parakeet_stage", r_cstage, ".b32")
        self._bind_named("parakeet_cons_stage", r_cstage, ".b32")
        for sub in st.compute_body:
          self._emit_stmt(sub)
        self.em.emit("bar.sync 0;", side_effect=True)
        self.em.emit(f"add.s64 {r_ct}, {r_ct}, 1;", defs=(r_ct,), uses=(r_ct,))
        self.em.emit(f"add.s64 {r_ck}, {r_ck}, {bk};", defs=(r_ck,), uses=(r_ck,))
        self._emit_inc_mod_u32(r_cstage, stages)
        self.em.emit(f"bra {lbl_main_hdr};", side_effect=True)
        self.em.emit_label(lbl_ring_end)
        return

      # Counted K-loop with circular stage progression (bar_sync, mbarrier_tma, 1-stage, or self-waited load_body).
      r_t = self.em.new_b64()
      r_k = self.em.new_b64()
      r_stage = self.em.new_b32()
      r_phase = self.em.new_b32()
      self.em.emit(f"mov.s64 {r_t}, 0;", defs=(r_t,))
      self.em.emit(f"mov.s64 {r_k}, {r_kstart};", defs=(r_k,), uses=(r_kstart,))
      self.em.emit(f"mov.u32 {r_stage}, 0;", defs=(r_stage,))
      self.em.emit(f"mov.u32 {r_phase}, 0;", defs=(r_phase,))
      lbl_hdr = self.em.new_label("L_ring_hdr")
      self.em.emit_label(lbl_hdr)
      p_done = self.em.new_pred()
      self.em.emit(f"setp.ge.s64 {p_done}, {r_t}, {r_ntiles};", defs=(p_done,), uses=(r_t, r_ntiles))
      self.em.emit(f"@{p_done} bra {lbl_ring_end};", uses=(p_done,), side_effect=True)
      self._bind_named("parakeet_k", r_k, ".b64")
      self._bind_named("parakeet_stage", r_stage, ".b32")
      self._bind_named("parakeet_prod_stage", r_stage, ".b32")
      self._bind_named("parakeet_cons_stage", r_stage, ".b32")
      self._bind_named("parakeet_phase", r_phase, ".b32")
      for sub in st.load_body:
        self._emit_stmt(sub)
      if st.sync == "cp_async" and not load_has_wait:
        self.em.emit_cp_async_wait(0)
      elif st.sync == "mbarrier_tma" and st.mbar_channel:
        mb_sym = self._ensure_mbar_symbol(st.mbar_channel, stages=stages)
        r_mb_base = self._smem_u32_addr(mb_sym)
        r_mb_off = self.em.new_b32()
        r_mb = self.em.new_b32()
        self.em.emit(f"shl.b32 {r_mb_off}, {r_stage}, 3;", defs=(r_mb_off,), uses=(r_stage,))
        self.em.emit(f"add.u32 {r_mb}, {r_mb_base}, {r_mb_off};", defs=(r_mb,), uses=(r_mb_base, r_mb_off))
        self.em.emit_mbarrier_wait_parity(r_mb, r_phase)
      self.em.emit("bar.sync 0;", side_effect=True)
      for sub in st.compute_body:
        self._emit_stmt(sub)
      self.em.emit("bar.sync 0;", side_effect=True)
      self.em.emit(f"add.s64 {r_t}, {r_t}, 1;", defs=(r_t,), uses=(r_t,))
      self.em.emit(f"add.s64 {r_k}, {r_k}, {bk};", defs=(r_k,), uses=(r_k,))
      if stages > 1:
        r_next_s = self.em.new_b32()
        p_wrap = self.em.new_pred()
        r_zero = self.em.new_b32()
        r_ph_flip = self.em.new_b32()
        self.em.emit(f"add.u32 {r_next_s}, {r_stage}, 1;", defs=(r_next_s,), uses=(r_stage,))
        self.em.emit(f"setp.eq.u32 {p_wrap}, {r_next_s}, {stages};", defs=(p_wrap,), uses=(r_next_s,))
        self.em.emit(f"mov.u32 {r_zero}, 0;", defs=(r_zero,))
        self.em.emit(
          f"selp.u32 {r_stage}, {r_zero}, {r_next_s}, {p_wrap};",
          defs=(r_stage,),
          uses=(r_zero, r_next_s, p_wrap),
        )
        self.em.emit(f"xor.b32 {r_ph_flip}, {r_phase}, 1;", defs=(r_ph_flip,), uses=(r_phase,))
        self.em.emit(
          f"selp.u32 {r_phase}, {r_ph_flip}, {r_phase}, {p_wrap};",
          defs=(r_phase,),
          uses=(r_ph_flip, r_phase, p_wrap),
        )
      else:
        self.em.emit(f"xor.b32 {r_phase}, {r_phase}, 1;", defs=(r_phase,), uses=(r_phase,))
      self.em.emit(f"bra {lbl_hdr};", side_effect=True)
      self.em.emit_label(lbl_ring_end)
      if st.sync == "cp_async" and st.drain_tail and not load_has_wait:
        self.em.emit_cp_async_wait(0)
      return

    if isinstance(st, TileContract):
      atom = st.mma_atom
      if st.atom_kind == "mma_sync":
        if self.sm < 80:
          raise PtxUnsupported("mma.sync requires sm_80+")
        a_dt = atom.a_dtype if atom is not None else "float16"
        d_regs = [self.em.new_f32() for _ in range(4)]
        for dr in d_regs:
          self.em.emit(f"mov.f32 {dr}, 0f00000000;", defs=(dr,))
        a_regs = [self.em.new_b32() for _ in range(4)]
        b_regs = [self.em.new_b32() for _ in range(2)]
        if a_dt == "tf32" and st.tf32_rounding == "rtne":
          f_zero = self.em.new_f32()
          self.em.emit(f"mov.f32 {f_zero}, 0f00000000;", defs=(f_zero,))
          for ar in a_regs:
            self.em.emit(f"cvt.rna.tf32.f32 {ar}, {f_zero};", defs=(ar,), uses=(f_zero,))
          for br in b_regs:
            self.em.emit(f"cvt.rna.tf32.f32 {br}, {f_zero};", defs=(br,), uses=(f_zero,))
        else:
          for ar in a_regs:
            self.em.emit(f"mov.u32 {ar}, 0;", defs=(ar,))
          for br in b_regs:
            self.em.emit(f"mov.u32 {br}, 0;", defs=(br,))
        if a_dt == "float16":
          self.em.emit_mma_sync_m16n8k16(d_regs, a_regs, b_regs, d_regs, ab_type="f16", cd_type="f32")
        elif a_dt == "bfloat16":
          self.em.emit_mma_sync_m16n8k16(d_regs, a_regs, b_regs, d_regs, ab_type="bf16", cd_type="f32")
        else:
          self.em.emit_mma_sync_m16n8k8_tf32(d_regs, a_regs, b_regs, d_regs)
      elif st.atom_kind == "wgmma":
        if self.arch.lower() != "sm_90a":
          raise PtxUnsupported(f"TileContract(atom_kind='wgmma') requires sm_90a (got {self.arch})")
        m_dim = atom.m if atom is not None else 64
        n_dim = atom.n if atom is not None else 64
        k_dim = atom.k if atom is not None else 16
        a_dt = atom.a_dtype if atom is not None else "float16"
        n_regs = max(4, n_dim // 2)
        d_regs = [self.em.new_f32() for _ in range(n_regs)]
        for dr in d_regs:
          self.em.emit(f"mov.f32 {dr}, 0f00000000;", defs=(dr,))
        r_da = self.em.new_b64()
        r_db = self.em.new_b64()
        self.em.emit(f"mov.u64 {r_da}, 0;", defs=(r_da,))
        self.em.emit(f"mov.u64 {r_db}, 0;", defs=(r_db,))
        ptx_ty = "f16" if a_dt == "float16" else ("bf16" if a_dt == "bfloat16" else "tf32")
        d_s = ", ".join(d_regs)
        self.em.emit_fence_proxy_async_shared()
        self.em.emit_wgmma_fence()
        if ptx_ty in ("f16", "bf16"):
          self.em.emit(
            f"wgmma.mma_async.sync.aligned.m{m_dim}n{n_dim}k{k_dim}.f32.{ptx_ty}.{ptx_ty} "
            f"{{{d_s}}}, {r_da}, {r_db}, 1, 1, 1, 0, 0;",
            defs=tuple(d_regs),
            uses=(r_da, r_db, *d_regs),
            side_effect=True,
          )
        else:
          self.em.emit(
            f"wgmma.mma_async.sync.aligned.m{m_dim}n{n_dim}k{k_dim}.f32.tf32.tf32 {{{d_s}}}, {r_da}, {r_db}, 1, 1, 1;",
            defs=tuple(d_regs),
            uses=(r_da, r_db, *d_regs),
            side_effect=True,
          )
        self.em.emit_wgmma_commit_group()
        self.em.emit_wgmma_wait_group(0)
      elif st.atom_kind == "tcgen05":
        if self.arch.lower() not in ("sm_100a", "sm_103a"):
          raise PtxUnsupported(f"TileContract(atom_kind='tcgen05') requires sm_100a/sm_103a (got {self.arch})")
        a_dt = atom.a_dtype if atom is not None else "float16"
        cg = int(atom.cta_group) if atom is not None else int(self.fn.launch_contract.cta_group or 1)
        tc_kind = "f16" if a_dt in ("float16", "bfloat16") else "tf32"
        r_tmem = next(iter(self.tmem_addr_regs.values()), None)
        if r_tmem is None:
          r_tmem = self.em.new_b32()
          self.em.emit(f"mov.u32 {r_tmem}, 0;", defs=(r_tmem,))
        r_da = self.em.new_b64()
        r_db = self.em.new_b64()
        r_id = self.em.new_b32()
        p_acc = self.em.new_pred()
        self.em.emit(f"mov.u64 {r_da}, 0;", defs=(r_da,))
        self.em.emit(f"mov.u64 {r_db}, 0;", defs=(r_db,))
        self.em.emit(f"mov.u32 {r_id}, 0;", defs=(r_id,))
        self.em.emit(f"setp.ne.u32 {p_acc}, {r_id}, 0;", defs=(p_acc,), uses=(r_id,))
        self.em.emit_fence_proxy_async_shared()
        self.em.emit(
          f"tcgen05.mma.cta_group::{cg}.kind::{tc_kind} [{r_tmem}], {r_da}, {r_db}, {r_id}, {p_acc};",
          uses=(r_tmem, r_da, r_db, r_id, p_acc),
          side_effect=True,
        )
        if self.fn.mbarrier_channels:
          mb_sym = self._ensure_mbar_symbol(self.fn.mbarrier_channels[0].name)
          r_mb = self._smem_u32_addr(mb_sym)
          self.em.emit_tcgen05_commit(r_mb, cta_group=cg)
      for sub in st.body:
        self._emit_stmt(sub)
      return

    # ---- Stage 3C: Mbarrier, TMA, Cluster, Blackwell TMEM, CLC ----
    if isinstance(st, MbarrierArrive):
      if self.sm < 80:
        raise PtxUnsupported("mbarrier.arrive requires sm_80+")
      sym = self._ensure_mbar_symbol(st.mbar_name)
      r_mb = self._smem_u32_addr(sym)
      if st.is_cp_async:
        self.em.emit(f"cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{r_mb}];", uses=(r_mb,), side_effect=True)
      elif st.tx_bytes > 0:
        if self.sm < 90:
          raise PtxUnsupported("mbarrier.arrive.expect_tx requires sm_90+")
        r_tx = self._eval_u32_expr(st.tx_bytes)
        r_tok = self.em.new_b64()
        self.em.emit_mbarrier_arrive_expect_tx(r_mb, r_tx, state_r=r_tok)
      else:
        r_tok = self.em.new_b64()
        self.em.emit(f"mbarrier.arrive.shared.b64 {r_tok}, [{r_mb}];", defs=(r_tok,), uses=(r_mb,), side_effect=True)
      return

    if isinstance(st, MbarrierWait):
      if self.sm < 80:
        raise PtxUnsupported("mbarrier wait requires sm_80+")
      sym = self._ensure_mbar_symbol(st.mbar_name)
      r_mb = self._smem_u32_addr(sym)
      r_ph = self._eval_u32_expr(st.phase_expr)
      self.em.emit_mbarrier_wait_parity(r_mb, r_ph)
      return

    if isinstance(st, ClusterPeerOp):
      if self.sm < 90:
        raise PtxUnsupported("ClusterPeerOp requires sm_90+")
      if st.kind == "cluster_sync":
        self.em.emit("barrier.cluster.arrive;", side_effect=True)
        self.em.emit("barrier.cluster.wait;", side_effect=True)
      return

    if isinstance(st, TmaPrefetch):
      if self.sm < 90:
        raise PtxUnsupported("TMA prefetch requires sm_90+")
      r_tm = self.tmap_params[st.tmap_param]
      self.em.emit(f"prefetch.tensormap [{r_tm}];", uses=(r_tm,), side_effect=True)
      return

    if isinstance(st, TmaLoad):
      if self.sm < 90:
        raise PtxUnsupported("TMA load requires sm_90+")
      sh_sym = self._ensure_smem_symbol(st.dst_smem, align=128)
      mb_sym = self._ensure_mbar_symbol(st.mbar_name)
      r_sh = self._smem_u32_addr(sh_sym)
      r_mb = self._smem_u32_addr(mb_sym)
      r_tm = self.tmap_params[st.tmap_param]
      c_regs = [self._eval_u32_expr(c) for c in (st.coords or ("0", "0"))]
      if len(c_regs) == 2:
        self.em.emit_tma_load_2d(r_sh, r_tm, r_mb, c_regs[0], c_regs[1])
      else:
        c_str = ", ".join(c_regs)
        dim_tag = f"{len(c_regs)}d"
        self.em.emit(
          f"cp.async.bulk.tensor.{dim_tag}.shared::cluster.global.mbarrier::complete_tx::bytes "
          f"[{r_sh}], [{r_tm}, {{{c_str}}}], [{r_mb}];",
          uses=(r_sh, r_tm, r_mb, *c_regs),
          side_effect=True,
        )
      return

    if isinstance(st, TmaStore):
      if self.sm < 90:
        raise PtxUnsupported("TMA store requires sm_90+")
      sh_sym = self._ensure_smem_symbol(st.src_smem, align=128)
      r_sh = self._smem_u32_addr(sh_sym)
      r_tm = self.tmap_params[st.tmap_param]
      c_regs = [self._eval_u32_expr(c) for c in (st.coords or ("0", "0"))]
      if len(c_regs) == 2:
        self.em.emit_tma_store_2d(r_tm, r_sh, c_regs[0], c_regs[1])
      else:
        c_str = ", ".join(c_regs)
        dim_tag = f"{len(c_regs)}d"
        self.em.emit(
          f"cp.async.bulk.tensor.{dim_tag}.global.shared::cta.bulk_group [{r_tm}, {{{c_str}}}], [{r_sh}];",
          uses=(r_tm, r_sh, *c_regs),
          side_effect=True,
        )
      return

    if isinstance(st, TmaReduce):
      if self.sm < 90:
        raise PtxUnsupported("TMA reduce requires sm_90+")
      sh_sym = self._ensure_smem_symbol(st.src_smem, align=128)
      r_sh = self._smem_u32_addr(sh_sym)
      r_tm = self.tmap_params[st.tmap_param]
      c_regs = [self._eval_u32_expr(c) for c in (st.coords or ("0", "0"))]
      c_str = ", ".join(c_regs)
      dim_tag = f"{len(c_regs)}d"
      self.em.emit(
        f"cp.reduce.async.bulk.tensor.{dim_tag}.global.shared::cta.{st.reduce_op}.bulk_group "
        f"[{r_tm}, {{{c_str}}}], [{r_sh}];",
        uses=(r_tm, r_sh, *c_regs),
        side_effect=True,
      )
      return

    if isinstance(st, TmemAlloc):
      if self.arch.lower() not in ("sm_100a", "sm_103a"):
        raise PtxUnsupported(f"TmemAlloc requires sm_100a/sm_103a (got {self.arch})")
      sym = f"parakeet_tmem_addr_{st.alloc_name}"
      self.tmem_addr_smem[st.alloc_name] = sym
      self.decls.append(f".shared .align 4 .u32 {sym};")
      r_sh = self._smem_u32_addr(sym)
      total_cols = int(st.cols) * max(1, int(st.acc_stages))
      r_cols = self.em.new_b32()
      self.em.emit(f"mov.u32 {r_cols}, {total_cols};", defs=(r_cols,))
      cg = f"cta_group::{int(st.cta_group)}"
      self.em.emit_tcgen05_alloc(r_sh, r_cols, cta_group=int(st.cta_group))
      self.em.emit(f"tcgen05.relinquish_alloc_permit.{cg}.sync.aligned;", side_effect=True)
      self.em.emit("bar.sync 0;", side_effect=True)
      r_addr = self.em.new_b32()
      self.em.emit(f"ld.shared.u32 {r_addr}, [{r_sh}];", defs=(r_addr,), uses=(r_sh,))
      self.tmem_addr_regs[st.alloc_name] = r_addr
      return

    if isinstance(st, TmemLoad):
      if self.arch.lower() not in ("sm_100a", "sm_103a"):
        raise PtxUnsupported(f"TmemLoad requires sm_100a/sm_103a (got {self.arch})")
      r_tmem = self.tmem_addr_regs.get(st.tmem_slice.alloc_name)
      if r_tmem is None:
        r_tmem = self.em.new_b32()
        self.em.emit(f"mov.u32 {r_tmem}, 0;", defs=(r_tmem,))
      out_regs = [self.em.new_b32() for _ in range(32)]
      out_s = ", ".join(out_regs)
      self.em.emit("tcgen05.fence::after_thread_sync;", side_effect=True)
      self.em.emit(
        f"tcgen05.ld.sync.aligned.16x256b.x8.b32 {{{out_s}}}, [{r_tmem}];",
        defs=tuple(out_regs),
        uses=(r_tmem,),
        side_effect=True,
      )
      self.em.emit("tcgen05.wait::ld.sync.aligned;", side_effect=True)
      return

    if isinstance(st, TmemStore):
      if self.arch.lower() not in ("sm_100a", "sm_103a"):
        raise PtxUnsupported(f"TmemStore requires sm_100a/sm_103a (got {self.arch})")
      r_tmem = self.tmem_addr_regs.get(st.tmem_slice.alloc_name)
      if r_tmem is None:
        r_tmem = self.em.new_b32()
        self.em.emit(f"mov.u32 {r_tmem}, 0;", defs=(r_tmem,))
      in_regs = [self.em.new_b32() for _ in range(32)]
      for irg in in_regs:
        self.em.emit(f"mov.u32 {irg}, 0;", defs=(irg,))
      in_s = ", ".join(in_regs)
      self.em.emit(
        f"tcgen05.st.sync.aligned.16x256b.x8.b32 [{r_tmem}], {{{in_s}}};",
        uses=(r_tmem, *in_regs),
        side_effect=True,
      )
      self.em.emit("tcgen05.wait::st.sync.aligned;", side_effect=True)
      return

    if isinstance(st, TmemDealloc):
      if self.arch.lower() not in ("sm_100a", "sm_103a"):
        raise PtxUnsupported(f"TmemDealloc requires sm_100a/sm_103a (got {self.arch})")
      r_tmem = self.tmem_addr_regs.get(st.alloc_name)
      if r_tmem is None:
        r_tmem = self.em.new_b32()
        self.em.emit(f"mov.u32 {r_tmem}, 0;", defs=(r_tmem,))
      total_cols = max(32, int(self.fn.launch_contract.tmem_columns or 128))
      r_cols = self.em.new_b32()
      self.em.emit(f"mov.u32 {r_cols}, {total_cols};", defs=(r_cols,))
      self.em.emit("bar.sync 0;", side_effect=True)
      self.em.emit_tcgen05_dealloc(r_tmem, r_cols, cta_group=int(st.cta_group))
      return

    if isinstance(st, ClcTryCancel):
      if self.arch.lower() not in ("sm_100a", "sm_103a"):
        raise PtxUnsupported(f"ClcTryCancel requires sm_100a/sm_103a (got {self.arch})")
      resp_sym = self._ensure_smem_symbol("clc_response", byte_size=16 * max(1, int(st.clc_stages)), align=16)
      mb_sym = self._ensure_mbar_symbol(st.mbar_name)
      r_resp = self._smem_u32_addr(resp_sym)
      r_mb = self._smem_u32_addr(mb_sym)
      self.em.emit_clc_try_cancel(r_resp, r_mb, multicast=bool(st.multicast_all))
      return

    if isinstance(st, ClcQueryCancel):
      if self.arch.lower() not in ("sm_100a", "sm_103a"):
        raise PtxUnsupported(f"ClcQueryCancel requires sm_100a/sm_103a (got {self.arch})")
      r_lo = self.em.new_b64()
      r_hi = self.em.new_b64()
      self.em.emit(f"mov.u64 {r_lo}, 0;", defs=(r_lo,))
      self.em.emit(f"mov.u64 {r_hi}, 0;", defs=(r_hi,))
      p_valid = self.em.new_pred()
      r_cm = self.em.new_b32()
      r_cn = self.em.new_b32()
      self.em.emit_clc_query_cancel(p_valid, (r_lo, r_hi), query="is_canceled")
      self.em.emit_clc_query_cancel(r_cm, (r_lo, r_hi), query="x")
      self.em.emit_clc_query_cancel(r_cn, (r_lo, r_hi), query="y")
      self._bind_named(st.out_valid_var, p_valid, ".pred")
      self._bind_named(st.out_cta_m_var, r_cm, ".b32")
      self._bind_named(st.out_cta_n_var, r_cn, ".b32")
      return

    if isinstance(st, WarpSpecialize):
      r_tid = self.em.new_b32()
      r_warp = self.em.new_b32()
      self.em.emit(f"mov.u32 {r_tid}, %tid.x;", defs=(r_tid,))
      self.em.emit(f"shr.u32 {r_warp}, {r_tid}, 5;", defs=(r_warp,), uses=(r_tid,))
      lbl_end = self.em.new_label("L_ws_end")
      for role in st.roles:
        lo_w, hi_w = role.warp_range
        p_ge = self.em.new_pred()
        p_lt = self.em.new_pred()
        p_in = self.em.new_pred()
        self.em.emit(f"setp.ge.u32 {p_ge}, {r_warp}, {lo_w};", defs=(p_ge,), uses=(r_warp,))
        self.em.emit(f"setp.lt.u32 {p_lt}, {r_warp}, {hi_w};", defs=(p_lt,), uses=(r_warp,))
        self.em.emit(f"and.pred {p_in}, {p_ge}, {p_lt};", defs=(p_in,), uses=(p_ge, p_lt))
        lbl_next = self.em.new_label(f"L_ws_next_{role.name}")
        self.em.emit(f"@!{p_in} bra {lbl_next};", uses=(p_in,), side_effect=True)
        if self.arch.lower() in ("sm_90a", "sm_100a", "sm_103a") and role.reg_budget >= 24 and role.reg_budget % 8 == 0:
          op_reg = "dec" if role.reg_budget <= 64 else "inc"
          self.em.emit(f"setmaxnreg.{op_reg}.sync.aligned.u32 {role.reg_budget};", side_effect=True)
        for sub in role.body:
          self._emit_stmt(sub)
        self.em.emit(f"bra {lbl_end};", side_effect=True)
        self.em.emit_label(lbl_next)
      self.em.emit_label(lbl_end)
      return

    # ---- Stage 3C: Persistent Megakernel Barriers & Task Tapes ----
    if isinstance(st, EpochBarrier):
      sync_plan = resolve_epoch_barrier_sync(st, self.epoch_args.get(st.barrier_param))
      if sync_plan.scope not in ("gpu", "sys"):
        raise PtxUnsupported(f"unsupported EpochBarrier scope `{st.scope}` in direct PTX")
      if self.sm < sync_plan.min_ptx_sm:
        raise PtxUnsupported(f"EpochBarrier({sync_plan.scope}) requires sm_{sync_plan.min_ptx_sm}+ (got {self.arch})")
      r_arr_base, r_gen_base, dual_bank = self.epoch_params[st.barrier_param]
      r_nctas = self._eval_u32_expr(st.n_ctas_expr)
      r_ep = self.named_regs[st.local_epoch_var][0]
      self.em.emit("bar.sync 0;", side_effect=True)
      r_tid = self.em.new_b32()
      p_t0 = self.em.new_pred()
      lbl_after = self.em.new_label("L_ep_after")
      self.em.emit(f"mov.u32 {r_tid}, %tid.x;", defs=(r_tid,))
      self.em.emit(f"setp.eq.u32 {p_t0}, {r_tid}, 0;", defs=(p_t0,), uses=(r_tid,))
      self.em.emit(f"@!{p_t0} bra {lbl_after};", uses=(p_t0,), side_effect=True)
      r_next = self.em.new_b32()
      self.em.emit(f"add.u32 {r_next}, {r_ep}, 1;", defs=(r_next,), uses=(r_ep,))
      if dual_bank:
        r_bank = self.em.new_b32()
        r_boff = self.em.new_b64()
        r_arr_p = self.em.new_b64()
        r_gen_p = self.em.new_b64()
        self.em.emit(f"and.b32 {r_bank}, {r_ep}, 1;", defs=(r_bank,), uses=(r_ep,))
        self.em.emit(f"mul.wide.u32 {r_boff}, {r_bank}, 4;", defs=(r_boff,), uses=(r_bank,))
        self.em.emit(f"add.u64 {r_arr_p}, {r_arr_base}, {r_boff};", defs=(r_arr_p,), uses=(r_arr_base, r_boff))
        self.em.emit(f"add.u64 {r_gen_p}, {r_gen_base}, {r_boff};", defs=(r_gen_p,), uses=(r_gen_base, r_boff))
      else:
        r_arr_p, r_gen_p = r_arr_base, r_gen_base
      self.em.emit(sync_plan.ptx_fence, side_effect=True)
      r_old = self.em.new_b32()
      r_arr = self.em.new_b32()
      self.em.emit(
        f"{sync_plan.ptx_atom_op} {r_old}, [{r_arr_p}], 1;", defs=(r_old,), uses=(r_arr_p,), side_effect=True
      )
      self.em.emit(f"add.u32 {r_arr}, {r_old}, 1;", defs=(r_arr,), uses=(r_old,))
      p_last = self.em.new_pred()
      lbl_spin = self.em.new_label("L_ep_spin")
      lbl_done = self.em.new_label("L_ep_done")
      self.em.emit(f"setp.eq.u32 {p_last}, {r_arr}, {r_nctas};", defs=(p_last,), uses=(r_arr, r_nctas))
      self.em.emit(f"@!{p_last} bra {lbl_spin};", uses=(p_last,), side_effect=True)
      r_z = self.em.new_b32()
      r_sink = self.em.new_b32()
      self.em.emit(f"mov.u32 {r_z}, 0;", defs=(r_z,))
      self.em.emit(
        f"{sync_plan.ptx_atom_exch_op} {r_sink}, [{r_arr_p}], {r_z};",
        defs=(r_sink,),
        uses=(r_arr_p, r_z),
        side_effect=True,
      )
      self.em.emit(sync_plan.ptx_fence, side_effect=True)
      self.em.emit(
        f"{sync_plan.ptx_atom_exch_op} {r_sink}, [{r_gen_p}], {r_next};",
        defs=(r_sink,),
        uses=(r_gen_p, r_next),
        side_effect=True,
      )
      self.em.emit(f"bra {lbl_done};", side_effect=True)
      self.em.emit_label(lbl_spin)
      r_cur = self.em.new_b32()
      p_wait = self.em.new_pred()
      self.em.emit(f"{sync_plan.ptx_load_op} {r_cur}, [{r_gen_p}];", defs=(r_cur,), uses=(r_gen_p,), side_effect=True)
      self.em.emit(f"setp.lt.u32 {p_wait}, {r_cur}, {r_next};", defs=(p_wait,), uses=(r_cur, r_next))
      self.em.emit(f"@{p_wait} bra {lbl_spin};", uses=(p_wait,), side_effect=True)
      self.em.emit_label(lbl_done)
      self.em.emit(f"mov.u32 {r_ep}, {r_next};", defs=(r_ep,), uses=(r_next,))
      self.em.emit_label(lbl_after)
      self.em.emit("bar.sync 0;", side_effect=True)
      return

    if isinstance(st, MegakernelStage):
      for sub in st.body:
        self._emit_stmt(sub)
      if st.barrier_after is not None:
        self._emit_stmt(st.barrier_after)
      return

    if isinstance(st, PageCounterBarrier):
      page_arg = self.page_args.get(st.counter_param)
      sync_plan = resolve_page_counter_sync(
        st,
        page_arg,
        target=self.fn.target,
        cluster_size=self.fn.launch_contract.cluster_size,
        resident_ctas=max(1, self.fn.launch_contract.persistent_grid_ctas),
      )
      if sync_plan.scope not in ("cluster", "gpu", "sys"):
        raise PtxUnsupported(f"unsupported PageCounterBarrier scope `{st.scope}` in direct PTX")
      if page_arg is not None and page_arg.scope != st.scope:
        raise PtxUnsupported(
          f"PageCounterBarrier scope `{st.scope}` does not match PageCounterArg `{page_arg.name}` scope `{page_arg.scope}`"
        )
      if sync_plan.requires_cluster_hw and (self.sm < 90 or self.sm >= 120):
        raise PtxUnsupported(f"cluster-scope PageCounterBarrier requires sm_90/sm_100 (got {self.arch})")
      if self.sm < sync_plan.min_ptx_sm:
        raise PtxUnsupported(
          f"PageCounterBarrier({sync_plan.scope}) requires sm_{sync_plan.min_ptx_sm}+ (got {self.arch})"
        )
      c_info = analyze_counter_expr(st.expected_val)
      if c_info.kind == "const" and (c_info.negative or c_info.overflows_u32):
        raise PtxUnsupported(
          f"PageCounterBarrier value `{st.expected_val}` ({c_info.exact_val}) out of uint32 range in direct PTX"
        )
      r_base = self.page_params[st.counter_param]
      r_ptr = self.em.new_b64()
      self.em.emit(f"add.u64 {r_ptr}, {r_base}, {int(st.page_id) * 4};", defs=(r_ptr,), uses=(r_base,))
      r_tid = self.em.new_b32()
      p_t0 = self.em.new_pred()
      lbl_skip = self.em.new_label("L_pg_skip")
      if st.op == "signal":
        self.em.emit("bar.sync 0;", side_effect=True)
        self.em.emit(f"mov.u32 {r_tid}, %tid.x;", defs=(r_tid,))
        self.em.emit(f"setp.eq.u32 {p_t0}, {r_tid}, 0;", defs=(p_t0,), uses=(r_tid,))
        self.em.emit(f"@!{p_t0} bra {lbl_skip};", uses=(p_t0,), side_effect=True)
        r_val = self._eval_u32_expr(st.expected_val)
        r_old = self.em.new_b32()
        self.em.emit(sync_plan.ptx_fence, side_effect=True)
        self.em.emit(
          f"{sync_plan.ptx_atom_op} {r_old}, [{r_ptr}], {r_val};",
          defs=(r_old,),
          uses=(r_ptr, r_val),
          side_effect=True,
        )
        self.em.emit_label(lbl_skip)
      else:
        self.em.emit(f"mov.u32 {r_tid}, %tid.x;", defs=(r_tid,))
        self.em.emit(f"setp.eq.u32 {p_t0}, {r_tid}, 0;", defs=(p_t0,), uses=(r_tid,))
        self.em.emit(f"@!{p_t0} bra {lbl_skip};", uses=(p_t0,), side_effect=True)
        r_tgt = self._eval_u32_expr(st.expected_val)
        lbl_spin = self.em.new_label("L_pg_wait")
        self.em.emit_label(lbl_spin)
        r_cur = self.em.new_b32()
        p_lt = self.em.new_pred()
        self.em.emit(f"{sync_plan.ptx_load_op} {r_cur}, [{r_ptr}];", defs=(r_cur,), uses=(r_ptr,), side_effect=True)
        self.em.emit(f"setp.lt.u32 {p_lt}, {r_cur}, {r_tgt};", defs=(p_lt,), uses=(r_cur, r_tgt))
        self.em.emit(f"@{p_lt} bra {lbl_spin};", uses=(p_lt,), side_effect=True)
        self.em.emit_label(lbl_skip)
        self.em.emit("bar.sync 0;", side_effect=True)
      return

    if isinstance(st, MegakernelTaskTape):
      for hint in st.l2_pins:
        if hint.buf_name in self.named_regs and self.sm >= 80:
          r_p = self.named_regs[hint.buf_name][0]
          self.em.emit(f"prefetch.global.L2 [{r_p}];", uses=(r_p,), side_effect=True)
      for sc in st.scratch:
        if sc.space == "smem" and sc.byte_size > 0:
          self._ensure_smem_symbol(f"scratch_{sc.name}", byte_size=sc.byte_size, align=16)
      for task in st.tasks:
        for wt in task.wait_deps:
          self._emit_stmt(wt)
        for sub in task.body:
          self._emit_stmt(sub)
        for sig in task.signal_deps:
          self._emit_stmt(sig)
      return

    raise PtxUnsupported(f"KernelStmt `{type(st).__name__}` not yet lowered in kernel_emit_ptx")

  def lower(self) -> PtxEntry:
    self._bind_params()
    for d in self.fn.local_decls:
      self._emit_stmt(d)
    for st in self.fn.body:
      self._emit_stmt(st)
    self.em.emit("ret;", side_effect=True)
    return PtxEntry(
      name=self.entry_name,
      params=self.params,
      reg_types=self.em.reg_types,
      insts=self.em.insts,
      declarations=self.decls,
    )


def emit_ptx_entry_from_kernel_fn(
  fn: KernelFn,
  *,
  arch: str = "sm_80",
  entry_name: str | None = None,
  verify: bool = True,
) -> str:
  """Verify `fn` via `verify_kernel_ir` and return a tidied `.visible .entry` PTX block."""
  if verify:
    verify_kernel_ir(fn)
  entry = _KernelPtxLowering(fn, arch=arch, entry_name=entry_name).lower()
  return format_ptx_entry(ptx_tidy(entry))


def emit_ptx_from_kernel_fn(
  fn: KernelFn,
  *,
  arch: str = "sm_80",
  version: str | None = None,
  entry_name: str | None = None,
  verify: bool = True,
) -> str:
  """Verify `fn` and emit a complete standalone, `ptx_check`-verified PTX module."""
  body = emit_ptx_entry_from_kernel_fn(fn, arch=arch, entry_name=entry_name, verify=verify)
  ver = version if version else default_ptx_version_for_arch(arch)
  dyn_align = max((ss.align_bytes for ss in fn.shared_stages if ss.dynamic), default=16)
  ptx = bundle_ptx_module([body], arch=arch, version=ver, dyn_smem_align=dyn_align)
  verify_ptx(ptx)
  return ptx


def _is_executable_kernel_fn(fn: KernelFn) -> bool:
  """Return True when `fn` contains executable IR/megakernel statements (not a contract-only stub)."""
  from .kernel_ir import walk_kernel_stmts

  has_exec = False
  for st in walk_kernel_stmts(fn.body):
    if isinstance(st, (IRStmtBlock, MegakernelStage, MegakernelTaskTape)):
      has_exec = True
    elif isinstance(st, TileContract) and not st.body:
      # Contract-only verifier wrapper produced alongside full CUDA source
      return False
  return has_exec


def try_emit_ptx_entry_from_plan(
  plan: KernelPlan,
  entry_name: str = "parakeet_kernel",
  *,
  arch: str = "sm_80",
) -> str | None:
  """Attempt direct PTX emission directly from `plan.extra['kernel_fn']`; returns `None` on fallback."""
  kfn = plan.extra.get("kernel_fn")
  if not isinstance(kfn, KernelFn):
    return None
  if not plan.extra.get("kernel_fn_executable", False) and not _is_executable_kernel_fn(kfn):
    return None
  try:
    return emit_ptx_entry_from_kernel_fn(kfn, arch=arch, entry_name=entry_name, verify=True)
  except PtxUnsupported:
    return None


__all__ = [
  "emit_ptx_entry_from_kernel_fn",
  "emit_ptx_from_kernel_fn",
  "try_emit_ptx_entry_from_plan",
]
