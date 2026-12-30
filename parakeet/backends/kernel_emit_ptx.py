"""Direct PTX 7.8–9.0 emitter reading directly from verified :mod:`kernel_ir` (#763).

Consumes statically verified :class:`~parakeet.backends.kernel_ir.KernelFn` trees
and emits legal, ``ptx_check``- and ``ptxas``-verified PTX modules without NVRTC
C++ parsing overhead across all three roadmap stages:

* **Stage 3A (General + Collectives + Packed Nulls):** ``GridStrideLoop``,
  ``WarpReduce``, ``WarpInclusiveScan``, ``WarpBallotStep``, ``DecoupledLookbackStep``,
  ``CoopIndexMap``, ``AtomicStoreStmt``, ``FoldCombineStmt``, and ``PackedNullUnpack``
  (1-bit Arrow validity bitmasks directly in PTX registers).
* **Stage 3B (``mma.sync`` Tensor Cores & Multi-Stage ``cp.async``):** ``CpAsyncCopy``,
  ``CpAsyncCommit``, ``CpAsyncWait``, ``MmaSync`` (``fp16``/``bf16`` ``m16n8k16`` and
  ``tf32`` ``m16n8k8`` with RTNE ``cvt.rna.tf32.f32``), ``RingPipeline``, and ``TileContract``.
* **Stage 3C (Hopper ``sm_90a`` / Blackwell ``sm_100a`` & Persistent Megakernels):**
  ``MbarrierInit`` / ``MbarrierExpectTx`` / ``MbarrierArrive`` / ``MbarrierWait``,
  ``TmaPrefetch`` / ``TmaLoad`` / ``TmaStore`` / ``TmaReduce``, ``WgmmaAsync``
  (``sm_90a``, PTX 8.4+), ``TmemAlloc`` / ``Tcgen05Mma`` / ``TmemLoad`` / ``TmemStore`` /
  ``TmemDealloc`` (``sm_100a``, PTX 8.7+), ``ClcTryCancel`` (``sm_100a``),
  ``WarpSpecialize`` + ``setmaxnreg``, dual-bank ``EpochBarrier``, ``MegakernelStage``,
  ``PageCounterBarrier``, ``MegakernelTaskTape``, ``ResidentScratch``, and ``L2PinHint``.
"""

from __future__ import annotations

import ast
import re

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

_C_INT_SUFFIX_RE = re.compile(r"\b(0[xX][0-9a-fA-F]+|\d+)(?:[uU][lL]{0,2}|[lL]{1,2}[uU]?)\b")
_C_LOGICAL_NOT_RE = re.compile(r"!(?!=)")
_C_CAST_PREFIX_RE = re.compile(r"^\(\s*(?:unsigned\s+int|unsigned\s+long\s+long|long\s+long|int|unsigned)\s*\)")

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


def _normalize_c_expr(s: str) -> str:
  text = s.strip()
  while True:
    m = _C_CAST_PREFIX_RE.match(text)
    if not m:
      break
    text = text[m.end() :].strip()
  text = _C_INT_SUFFIX_RE.sub(r"\1", text)
  text = text.replace("&&", " and ").replace("||", " or ")
  text = _C_LOGICAL_NOT_RE.sub(" not ", text)
  return text


def _parse_c_expr_ast(s: str) -> ast.Expression:
  norm = _normalize_c_expr(s)
  if not norm:
    raise PtxUnsupported("empty expression in direct PTX")
  try:
    return ast.parse(norm, mode="eval")
  except SyntaxError as exc:
    raise PtxUnsupported(f"unsupported expression `{s}` in direct PTX") from exc


def _try_const_int_ast(node: ast.AST) -> int | None:
  if isinstance(node, ast.Constant):
    if isinstance(node.value, bool):
      return int(node.value)
    if isinstance(node.value, int):
      return node.value
    return None
  if isinstance(node, ast.Name):
    if node.id in ("true", "True"):
      return 1
    if node.id in ("false", "False"):
      return 0
    return None
  if isinstance(node, ast.UnaryOp):
    val = _try_const_int_ast(node.operand)
    if val is None:
      return None
    if isinstance(node.op, ast.UAdd):
      return +val
    if isinstance(node.op, ast.USub):
      return -val
    if isinstance(node.op, ast.Invert):
      return ~val
    if isinstance(node.op, ast.Not):
      return 1 if val == 0 else 0
    return None
  if isinstance(node, ast.BinOp):
    lv = _try_const_int_ast(node.left)
    rv = _try_const_int_ast(node.right)
    if lv is None or rv is None:
      return None
    if isinstance(node.op, ast.Add):
      return lv + rv
    if isinstance(node.op, ast.Sub):
      return lv - rv
    if isinstance(node.op, ast.Mult):
      return lv * rv
    if isinstance(node.op, (ast.Div, ast.FloorDiv)):
      if rv == 0:
        raise PtxUnsupported("division by zero in direct PTX constant expression")
      q = abs(lv) // abs(rv)
      return -q if (lv < 0) ^ (rv < 0) else q
    if isinstance(node.op, ast.Mod):
      if rv == 0:
        raise PtxUnsupported("modulo by zero in direct PTX constant expression")
      q = abs(lv) // abs(rv)
      q = -q if (lv < 0) ^ (rv < 0) else q
      return lv - q * rv
    if isinstance(node.op, ast.LShift):
      if rv < 0:
        raise PtxUnsupported("negative shift in direct PTX constant expression")
      return lv << rv
    if isinstance(node.op, ast.RShift):
      if rv < 0:
        raise PtxUnsupported("negative shift in direct PTX constant expression")
      return lv >> rv
    if isinstance(node.op, ast.BitAnd):
      return lv & rv
    if isinstance(node.op, ast.BitOr):
      return lv | rv
    if isinstance(node.op, ast.BitXor):
      return lv ^ rv
    return None
  if isinstance(node, ast.Compare):
    cur = _try_const_int_ast(node.left)
    if cur is None:
      return None
    for op, comp in zip(node.ops, node.comparators, strict=True):
      nxt = _try_const_int_ast(comp)
      if nxt is None:
        return None
      if isinstance(op, ast.Eq):
        ok = cur == nxt
      elif isinstance(op, ast.NotEq):
        ok = cur != nxt
      elif isinstance(op, ast.Lt):
        ok = cur < nxt
      elif isinstance(op, ast.LtE):
        ok = cur <= nxt
      elif isinstance(op, ast.Gt):
        ok = cur > nxt
      elif isinstance(op, ast.GtE):
        ok = cur >= nxt
      else:
        return None
      if not ok:
        return 0
      cur = nxt
    return 1
  if isinstance(node, ast.BoolOp):
    vals = [_try_const_int_ast(v) for v in node.values]
    if any(v is None for v in vals):
      return None
    if isinstance(node.op, ast.And):
      return 1 if all(v != 0 for v in vals) else 0
    if isinstance(node.op, ast.Or):
      return 1 if any(v != 0 for v in vals) else 0
  return None


class _KernelPtxLowering:
  """Stateful lowering context converting one verified :class:`KernelFn` to :class:`PtxEntry`."""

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
    self.smem_syms: dict[str, str] = {}  # logical shared buffer/mbar name -> PTX .shared symbol
    self.tmap_params: dict[str, str] = {}  # tmap param name -> .param symbol
    self.epoch_params: dict[str, tuple[str, str, bool]] = {}  # name -> (arrive_reg, gen_reg, dual_bank)
    self.page_params: dict[str, str] = {}  # name -> page_ctr_ptr_reg
    self.tmem_addr_regs: dict[str, str] = {}  # alloc_name -> u32 TMEM base address reg
    self.tmem_addr_smem: dict[str, str] = {}  # alloc_name -> .shared .u32 symbol

  def _bind_named(self, name: str, reg: str, ptx_ty: str) -> str:
    self.named_regs[name] = (reg, ptx_ty)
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
    if isinstance(expr, bool):
      return int(expr)
    if isinstance(expr, int):
      return expr
    if isinstance(expr, ir.Const):
      if isinstance(expr.value, bool):
        return int(expr.value)
      if isinstance(expr.value, int):
        return expr.value
      return None
    if isinstance(expr, str):
      try:
        tree = _parse_c_expr_ast(expr)
      except PtxUnsupported:
        return None
      return _try_const_int_ast(tree.body)
    return None

  def _ast_uses_i64(self, node: ast.AST) -> bool:
    for sub in ast.walk(node):
      if isinstance(sub, ast.Name):
        if sub.id in ("parakeet_tid0", "parakeet_gstride"):
          return True
        entry = self.named_regs.get(sub.id)
        if entry is not None and entry[1] in (".b64", ".s64", ".u64"):
          return True
      elif isinstance(sub, ast.UnaryOp) and isinstance(sub.op, ast.USub):
        return True
    return False

  def _eval_u32_ast(self, node: ast.AST, raw_expr: object) -> str:
    cval = _try_const_int_ast(node)
    if cval is not None:
      r = self.em.new_b32()
      self.em.emit(f"mov.u32 {r}, {cval & 0xFFFFFFFF};", defs=(r,))
      return r
    if isinstance(node, ast.Name):
      entry = self.named_regs.get(node.id)
      if entry is None:
        raise PtxUnsupported(f"unresolved identifier `{node.id}` in direct PTX u32 expression `{raw_expr}`")
      r, ty = entry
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
      raise PtxUnsupported(f"unsupported register type `{ty}` for `{node.id}` in direct PTX u32 expression")
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
      sreg = _CUDA_SPECIAL_U32_REGS.get((node.value.id, node.attr))
      if sreg is not None:
        r = self.em.new_b32()
        self.em.emit(f"mov.u32 {r}, {sreg};", defs=(r,))
        return r
      raise PtxUnsupported(f"unsupported attribute `{node.value.id}.{node.attr}` in direct PTX u32 expression")
    if isinstance(node, ast.UnaryOp):
      if isinstance(node.op, ast.UAdd):
        return self._eval_u32_ast(node.operand, raw_expr)
      if isinstance(node.op, ast.USub):
        ra = self._eval_u32_ast(node.operand, raw_expr)
        rz = self.em.new_b32()
        ro = self.em.new_b32()
        self.em.emit(f"mov.u32 {rz}, 0;", defs=(rz,))
        self.em.emit(f"sub.u32 {ro}, {rz}, {ra};", defs=(ro,), uses=(rz, ra))
        return ro
      if isinstance(node.op, ast.Invert):
        ra = self._eval_u32_ast(node.operand, raw_expr)
        ro = self.em.new_b32()
        self.em.emit(f"xor.b32 {ro}, {ra}, 0xffffffff;", defs=(ro,), uses=(ra,))
        return ro
      if isinstance(node.op, ast.Not):
        p = self._eval_pred_ast(node.operand, raw_expr)
        ro = self.em.new_b32()
        self.em.emit(f"selp.u32 {ro}, 0, 1, {p};", defs=(ro,), uses=(p,))
        return ro
      raise PtxUnsupported(f"unsupported unary op in direct PTX u32 expression `{raw_expr}`")
    if isinstance(node, ast.BinOp):
      ra = self._eval_u32_ast(node.left, raw_expr)
      rb = self._eval_u32_ast(node.right, raw_expr)
      ro = self.em.new_b32()
      if isinstance(node.op, ast.Add):
        op_s = "add.u32"
      elif isinstance(node.op, ast.Sub):
        op_s = "sub.u32"
      elif isinstance(node.op, ast.Mult):
        op_s = "mul.lo.u32"
      elif isinstance(node.op, (ast.Div, ast.FloorDiv)):
        op_s = "div.u32"
      elif isinstance(node.op, ast.Mod):
        op_s = "rem.u32"
      elif isinstance(node.op, ast.LShift):
        op_s = "shl.b32"
      elif isinstance(node.op, ast.RShift):
        op_s = "shr.u32"
      elif isinstance(node.op, ast.BitAnd):
        op_s = "and.b32"
      elif isinstance(node.op, ast.BitOr):
        op_s = "or.b32"
      elif isinstance(node.op, ast.BitXor):
        op_s = "xor.b32"
      else:
        raise PtxUnsupported(f"unsupported binary op in direct PTX u32 expression `{raw_expr}`")
      self.em.emit(f"{op_s} {ro}, {ra}, {rb};", defs=(ro,), uses=(ra, rb))
      return ro
    if isinstance(node, (ast.Compare, ast.BoolOp)):
      p = self._eval_pred_ast(node, raw_expr)
      ro = self.em.new_b32()
      self.em.emit(f"selp.u32 {ro}, 1, 0, {p};", defs=(ro,), uses=(p,))
      return ro
    raise PtxUnsupported(f"unsupported u32 expression `{raw_expr}` in direct PTX")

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
    tree = _parse_c_expr_ast(s)
    return self._eval_u32_ast(tree.body, expr)

  def _eval_i64_ast(self, node: ast.AST, raw_expr: object) -> str:
    cval = _try_const_int_ast(node)
    if cval is not None:
      r = self.em.new_b64()
      self.em.emit(f"mov.s64 {r}, {cval};", defs=(r,))
      return r
    if isinstance(node, ast.Name):
      if node.id == "parakeet_tid0":
        return self._emit_tid0_i64()
      if node.id == "parakeet_gstride":
        return self._emit_gstride_i64()
      entry = self.named_regs.get(node.id)
      if entry is None:
        raise PtxUnsupported(f"unresolved identifier `{node.id}` in direct PTX i64 expression `{raw_expr}`")
      r, ty = entry
      if ty in (".b64", ".s64", ".u64"):
        return r
      if ty in (".b32", ".u32", ".s32"):
        r64 = self.em.new_b64()
        self.em.emit(f"cvt.s64.u32 {r64}, {r};", defs=(r64,), uses=(r,))
        return r64
      if ty == ".pred":
        r32 = self.em.new_b32()
        r64 = self.em.new_b64()
        self.em.emit(f"selp.u32 {r32}, 1, 0, {r};", defs=(r32,), uses=(r,))
        self.em.emit(f"cvt.s64.u32 {r64}, {r32};", defs=(r64,), uses=(r32,))
        return r64
      raise PtxUnsupported(f"unsupported register type `{ty}` for `{node.id}` in direct PTX i64 expression")
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
      sreg = _CUDA_SPECIAL_U32_REGS.get((node.value.id, node.attr))
      if sreg is not None:
        r32 = self.em.new_b32()
        r64 = self.em.new_b64()
        self.em.emit(f"mov.u32 {r32}, {sreg};", defs=(r32,))
        self.em.emit(f"cvt.s64.u32 {r64}, {r32};", defs=(r64,), uses=(r32,))
        return r64
      raise PtxUnsupported(f"unsupported attribute `{node.value.id}.{node.attr}` in direct PTX i64 expression")
    if isinstance(node, ast.UnaryOp):
      if isinstance(node.op, ast.UAdd):
        return self._eval_i64_ast(node.operand, raw_expr)
      if isinstance(node.op, ast.USub):
        ra = self._eval_i64_ast(node.operand, raw_expr)
        rz = self.em.new_b64()
        ro = self.em.new_b64()
        self.em.emit(f"mov.s64 {rz}, 0;", defs=(rz,))
        self.em.emit(f"sub.s64 {ro}, {rz}, {ra};", defs=(ro,), uses=(rz, ra))
        return ro
      if isinstance(node.op, ast.Invert):
        ra = self._eval_i64_ast(node.operand, raw_expr)
        ro = self.em.new_b64()
        self.em.emit(f"xor.b64 {ro}, {ra}, -1;", defs=(ro,), uses=(ra,))
        return ro
      raise PtxUnsupported(f"unsupported unary op in direct PTX i64 expression `{raw_expr}`")
    if isinstance(node, ast.BinOp):
      ra = self._eval_i64_ast(node.left, raw_expr)
      rb = self._eval_i64_ast(node.right, raw_expr)
      ro = self.em.new_b64()
      if isinstance(node.op, ast.Add):
        op_s = "add.s64"
      elif isinstance(node.op, ast.Sub):
        op_s = "sub.s64"
      elif isinstance(node.op, ast.Mult):
        op_s = "mul.lo.s64"
      elif isinstance(node.op, (ast.Div, ast.FloorDiv)):
        op_s = "div.s64"
      elif isinstance(node.op, ast.Mod):
        op_s = "rem.s64"
      elif isinstance(node.op, ast.LShift):
        rb32 = self._eval_u32_ast(node.right, raw_expr)
        self.em.emit(f"shl.b64 {ro}, {ra}, {rb32};", defs=(ro,), uses=(ra, rb32))
        return ro
      elif isinstance(node.op, ast.RShift):
        rb32 = self._eval_u32_ast(node.right, raw_expr)
        self.em.emit(f"shr.s64 {ro}, {ra}, {rb32};", defs=(ro,), uses=(ra, rb32))
        return ro
      elif isinstance(node.op, ast.BitAnd):
        op_s = "and.b64"
      elif isinstance(node.op, ast.BitOr):
        op_s = "or.b64"
      elif isinstance(node.op, ast.BitXor):
        op_s = "xor.b64"
      else:
        raise PtxUnsupported(f"unsupported binary op in direct PTX i64 expression `{raw_expr}`")
      self.em.emit(f"{op_s} {ro}, {ra}, {rb};", defs=(ro,), uses=(ra, rb))
      return ro
    raise PtxUnsupported(f"unsupported symbolic i64 expression `{raw_expr}` in direct PTX")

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
        self.em.emit(f"cvt.s64.s32 {r64}, {r};", defs=(r64,), uses=(r,))
        return r64
      return r
    s = str(expr).strip()
    if s in self.named_regs:
      r, ty = self.named_regs[s]
      if ty in (".b32", ".u32", ".s32"):
        r64 = self.em.new_b64()
        self.em.emit(f"cvt.s64.u32 {r64}, {r};", defs=(r64,), uses=(r,))
        return r64
      return r
    if s == "parakeet_tid0":
      return self._emit_tid0_i64()
    if s == "parakeet_gstride":
      return self._emit_gstride_i64()
    tree = _parse_c_expr_ast(s)
    return self._eval_i64_ast(tree.body, expr)

  def _eval_pred_ast(self, node: ast.AST, raw_expr: object) -> str:
    if isinstance(node, ast.Name):
      if node.id in ("true", "True"):
        r = self.em.new_b32()
        p = self.em.new_pred()
        self.em.emit(f"mov.u32 {r}, 1;", defs=(r,))
        self.em.emit(f"setp.ne.u32 {p}, {r}, 0;", defs=(p,), uses=(r,))
        return p
      if node.id in ("false", "False"):
        r = self.em.new_b32()
        p = self.em.new_pred()
        self.em.emit(f"mov.u32 {r}, 0;", defs=(r,))
        self.em.emit(f"setp.ne.u32 {p}, {r}, 0;", defs=(p,), uses=(r,))
        return p
      entry = self.named_regs.get(node.id)
      if entry is None:
        raise PtxUnsupported(f"unresolved identifier `{node.id}` in direct PTX predicate `{raw_expr}`")
      r, ty = entry
      if ty == ".pred":
        return r
      p = self.em.new_pred()
      if ty in (".b64", ".s64", ".u64"):
        self.em.emit(f"setp.ne.s64 {p}, {r}, 0;", defs=(p,), uses=(r,))
      elif ty in (".b32", ".u32", ".s32"):
        self.em.emit(f"setp.ne.u32 {p}, {r}, 0;", defs=(p,), uses=(r,))
      else:
        raise PtxUnsupported(f"unsupported predicate register type `{ty}` for `{node.id}` in direct PTX")
      return p
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
      inner = self._eval_pred_ast(node.operand, raw_expr)
      p = self.em.new_pred()
      self.em.emit(f"not.pred {p}, {inner};", defs=(p,), uses=(inner,))
      return p
    if isinstance(node, ast.BoolOp):
      preds = [self._eval_pred_ast(v, raw_expr) for v in node.values]
      op_s = "and.pred" if isinstance(node.op, ast.And) else "or.pred"
      cur = preds[0]
      for nxt in preds[1:]:
        out = self.em.new_pred()
        self.em.emit(f"{op_s} {out}, {cur}, {nxt};", defs=(out,), uses=(cur, nxt))
        cur = out
      return cur
    if isinstance(node, ast.Compare):
      use_i64 = self._ast_uses_i64(node)
      cmp_map = {
        ast.Eq: "eq",
        ast.NotEq: "ne",
        ast.Lt: "lt",
        ast.LtE: "le",
        ast.Gt: "gt",
        ast.GtE: "ge",
      }
      lhs_node = node.left
      acc_p: str | None = None
      for op, rhs_node in zip(node.ops, node.comparators, strict=True):
        cmp_tok = cmp_map.get(type(op))
        if cmp_tok is None:
          raise PtxUnsupported(f"unsupported comparison op in direct PTX predicate `{raw_expr}`")
        if use_i64:
          ra = self._eval_i64_ast(lhs_node, raw_expr)
          rb = self._eval_i64_ast(rhs_node, raw_expr)
          ty_s = "s64"
        else:
          ra = self._eval_u32_ast(lhs_node, raw_expr)
          rb = self._eval_u32_ast(rhs_node, raw_expr)
          ty_s = "u32"
        p = self.em.new_pred()
        self.em.emit(f"setp.{cmp_tok}.{ty_s} {p}, {ra}, {rb};", defs=(p,), uses=(ra, rb))
        if acc_p is None:
          acc_p = p
        else:
          comb = self.em.new_pred()
          self.em.emit(f"and.pred {comb}, {acc_p}, {p};", defs=(comb,), uses=(acc_p, p))
          acc_p = comb
        lhs_node = rhs_node
      assert acc_p is not None
      return acc_p
    if self._ast_uses_i64(node):
      r64 = self._eval_i64_ast(node, raw_expr)
      p = self.em.new_pred()
      self.em.emit(f"setp.ne.s64 {p}, {r64}, 0;", defs=(p,), uses=(r64,))
      return p
    r32 = self._eval_u32_ast(node, raw_expr)
    p = self.em.new_pred()
    self.em.emit(f"setp.ne.u32 {p}, {r32}, 0;", defs=(p,), uses=(r32,))
    return p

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
    tree = _parse_c_expr_ast(s)
    return self._eval_pred_ast(tree.body, expr)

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
        self._bind_named(p.name, reg, self.em.reg_types.get(reg, ".b64"))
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
      elif isinstance(p, PageCounterArg):
        pname = f"p_{p.name}"
        self.params.append((".u64", pname))
        reg = self.em.new_b64()
        self.em.emit(f"ld.param.u64 {reg}, [{pname}];", defs=(reg,))
        self.page_params[p.name] = reg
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
        self._bind_named(st.blk_name, r64, ".b64")
      if st.need_tid:
        r32 = self.em.new_b32()
        self.em.emit(f"mov.u32 {r32}, %tid.x;", defs=(r32,))
        self._bind_named(st.tid_name, r32, ".b32")
      if st.need_wid:
        r32 = self.em.new_b32()
        self.em.emit(f"mov.u32 {r32}, %tid.x;", defs=(r32,))
        self.em.emit(f"shr.u32 {r32}, {r32}, 5;", defs=(r32,), uses=(r32,))
        self._bind_named(st.wid_name, r32, ".b32")
      if st.need_lane:
        r32 = self.em.new_b32()
        self.em.emit(f"mov.u32 {r32}, %laneid;", defs=(r32,))
        self._bind_named(st.lane_name, r32, ".b32")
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
      self._bind_named(vname, reg, self.em.reg_types[reg])
      return

    if isinstance(st, SharedArrayDecl):
      elem_b = max(1, st.elt_type.itemsize)
      cnt = 1 if st.count is None else (st.count if isinstance(st.count, int) else 64)
      self._ensure_smem_symbol(st.name, byte_size=cnt * elem_b, align=max(8, st.align_bytes))
      return

    if isinstance(st, AssignStmt):
      rhs = st.rhs
      if isinstance(rhs, str):
        rs = rhs.strip()
        if rs == "(long long)blockIdx.x * blockDim.x + threadIdx.x" or rs == (
          "(long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x"
        ):
          reg = self._emit_tid0_i64()
          self._bind_named(st.lhs, reg, ".b64")
          return
        if rs == "(long long)parakeet_n_ctas * (long long)blockDim.x":
          reg = self._emit_gstride_i64()
          self._bind_named(st.lhs, reg, ".b64")
          return
        if rs.startswith("(gridDim.x <=") and "u ? gridDim.x :" in rs:
          cap_str = rs.split("<=")[1].split("u")[0].strip()
          cap = int(cap_str)
          r_gd = self.em.new_b32()
          r_cap = self.em.new_b32()
          r_out = self.em.new_b32()
          self.em.emit(f"mov.u32 {r_gd}, %nctaid.x;", defs=(r_gd,))
          self.em.emit(f"mov.u32 {r_cap}, {cap};", defs=(r_cap,))
          self.em.emit(f"min.u32 {r_out}, {r_gd}, {r_cap};", defs=(r_out,), uses=(r_gd, r_cap))
          self._bind_named(st.lhs, r_out, ".b32")
          return
        if rs.startswith("(long long)(") and rs.endswith(")"):
          # Handle simple `AssignStmt(tot_var, f"(long long)({em.expr(loop.total)})")`
          inner = rs[len("(long long)(") : -1].strip()
          if inner in self.named_regs:
            self._bind_named(st.lhs, self._eval_i64_expr(inner), ".b64")
            return
          inner_num = inner.removesuffix("LL")
          if inner_num.lstrip("-").isdigit():
            self._bind_named(st.lhs, self._eval_i64_expr(int(inner_num)), ".b64")
            return
        if rs.endswith(" * parakeet_csize"):
          lhs_n = rs[: -len(" * parakeet_csize")].strip()
          ra = self._eval_i64_expr(lhs_n)
          rb = self._eval_i64_expr("parakeet_csize")
          ro = self.em.new_b64()
          self.em.emit(f"mul.lo.s64 {ro}, {ra}, {rb};", defs=(ro,), uses=(ra, rb))
          self._bind_named(st.lhs, ro, ".b64")
          return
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
            self._bind_named(st.lhs, ro, ".b64")
            return
        if rs.endswith(" + 1LL"):
          base_n = rs[: -len(" + 1LL")].strip()
          ra = self._eval_i64_expr(base_n)
          ro = self.em.new_b64()
          self.em.emit(f"add.s64 {ro}, {ra}, 1;", defs=(ro,), uses=(ra,))
          self._bind_named(st.lhs, ro, ".b64")
          return
        if rs in self.named_regs:
          self._bind_named(st.lhs, self.named_regs[rs][0], self.named_regs[rs][1])
          return
        raise PtxUnsupported(f"unsupported AssignStmt RHS `{rs}` in direct PTX")
      val_r = self.em.expr(rhs)
      self._bind_named(st.lhs, val_r, self.em.reg_types.get(val_r, ".b64"))
      return

    if isinstance(st, ReturnGuard):
      ce = st.cond_expr
      p_ret = self.em.new_pred()
      if isinstance(ce, str):
        cs = ce.strip()
        if cs == "blockIdx.x >= parakeet_n_ctas":
          r_cta = self.em.new_b32()
          r_n = self._eval_u32_expr("parakeet_n_ctas")
          self.em.emit(f"mov.u32 {r_cta}, %ctaid.x;", defs=(r_cta,))
          self.em.emit(f"setp.ge.u32 {p_ret}, {r_cta}, {r_n};", defs=(p_ret,), uses=(r_cta, r_n))
        elif " >= " in cs:
          a_s, b_s = cs.split(" >= ", 1)
          ra, rb = self._eval_i64_expr(a_s), self._eval_i64_expr(b_s)
          self.em.emit(f"setp.ge.s64 {p_ret}, {ra}, {rb};", defs=(p_ret,), uses=(ra, rb))
        else:
          raise PtxUnsupported(f"unsupported ReturnGuard cond `{cs}`")
      else:
        p_ret = self.em.expr(ce)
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
      if st.pred_expr is not None:
        p_run = self._eval_pred_expr(st.pred_expr)
      elif st.scope == IssueScope.ELECTED_LEADER:
        p_run = self.em.new_pred()
        if self.sm >= 90:
          r_dummy = self.em.new_b32()
          self.em.emit(f"elect.sync {r_dummy}|{p_run}, 0xffffffff;", defs=(r_dummy, p_run), side_effect=True)
        else:
          r_lane = self.em.new_b32()
          self.em.emit(f"mov.u32 {r_lane}, %laneid;", defs=(r_lane,))
          self.em.emit(f"setp.eq.u32 {p_run}, {r_lane}, 0;", defs=(p_run,), uses=(r_lane,))
      elif st.scope == IssueScope.LANE:
        p_run = self.em.new_pred()
        r_lane = self.em.new_b32()
        self.em.emit(f"mov.u32 {r_lane}, %laneid;", defs=(r_lane,))
        self.em.emit(f"setp.eq.u32 {p_run}, {r_lane}, {st.lane_id};", defs=(p_run,), uses=(r_lane,))
      else:
        p_run = self.em.new_pred()
        r_tid = self.em.new_b32()
        self.em.emit(f"mov.u32 {r_tid}, %tid.x;", defs=(r_tid,))
        self.em.emit(f"setp.eq.u32 {p_run}, {r_tid}, {st.lane_id};", defs=(p_run,), uses=(r_tid,))
      lbl_skip = self.em.new_label("L_scope_skip")
      self.em.emit(f"@!{p_run} bra {lbl_skip};", uses=(p_run,), side_effect=True)
      for sub in st.body:
        self._emit_stmt(sub)
      self.em.emit_label(lbl_skip)
      return

    if isinstance(st, BlockScope):
      for sub in st.body:
        self._emit_stmt(sub)
      return

    if isinstance(st, IfBranch):
      p = self._eval_pred_expr(st.cond)
      lbl_else = self.em.new_label("L_else")
      lbl_end = self.em.new_label("L_endif")
      self.em.emit(f"@!{p} bra {lbl_else if st.else_body else lbl_end};", uses=(p,), side_effect=True)
      for sub in st.then_body:
        self._emit_stmt(sub)
      if st.else_body:
        self.em.emit(f"bra {lbl_end};", side_effect=True)
        self.em.emit_label(lbl_else)
        for sub in st.else_body:
          self._emit_stmt(sub)
      self.em.emit_label(lbl_end)
      return

    if isinstance(st, ForLoop):
      r_start = self._eval_i64_expr(st.start)
      r_stop = self._eval_i64_expr(st.stop)
      r_step = self._eval_i64_expr(st.step)
      r_iv = self.em.new_b64()
      self.em.emit(f"mov.s64 {r_iv}, {r_start};", defs=(r_iv,), uses=(r_start,))
      if isinstance(st.var, ir.Var):
        self.em.var_regs[st.var.uid] = r_iv
        self._bind_named(st.var.name, r_iv, ".b64")
      else:
        self._bind_named(st.var, r_iv, ".b64")
      for lv in st.local_decls:
        lreg = self.em.new_reg(lv.type)
        self.em.var_regs[lv.uid] = lreg
        self.em.emit_zero_reg(lreg, lv.type)
      lbl_hdr = self.em.new_label("L_for_hdr")
      lbl_end = self.em.new_label("L_for_end")
      self.em.emit_label(lbl_hdr)
      p_done = self.em.new_pred()
      cmp_op = "gt" if st.inclusive else "ge"
      self.em.emit(f"setp.{cmp_op}.s64 {p_done}, {r_iv}, {r_stop};", defs=(p_done,), uses=(r_iv, r_stop))
      self.em.emit(f"@{p_done} bra {lbl_end};", uses=(p_done,), side_effect=True)
      for sub in st.body:
        self._emit_stmt(sub)
      self.em.emit(f"add.s64 {r_iv}, {r_iv}, {r_step};", defs=(r_iv,), uses=(r_iv, r_step))
      self.em.emit(f"bra {lbl_hdr};", side_effect=True)
      self.em.emit_label(lbl_end)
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
      self.em.emit("fence.acq_rel.gpu;", side_effect=True)
      r_old = self.em.new_b32()
      r_arr = self.em.new_b32()
      self.em.emit(f"atom.global.add.u32 {r_old}, [{r_arr_p}], 1;", defs=(r_old,), uses=(r_arr_p,), side_effect=True)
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
        f"atom.global.exch.b32 {r_sink}, [{r_arr_p}], {r_z};", defs=(r_sink,), uses=(r_arr_p, r_z), side_effect=True
      )
      self.em.emit("fence.acq_rel.gpu;", side_effect=True)
      self.em.emit(
        f"atom.global.exch.b32 {r_sink}, [{r_gen_p}], {r_next};",
        defs=(r_sink,),
        uses=(r_gen_p, r_next),
        side_effect=True,
      )
      self.em.emit(f"bra {lbl_done};", side_effect=True)
      self.em.emit_label(lbl_spin)
      r_cur = self.em.new_b32()
      p_wait = self.em.new_pred()
      self.em.emit(f"ld.global.acquire.gpu.b32 {r_cur}, [{r_gen_p}];", defs=(r_cur,), uses=(r_gen_p,), side_effect=True)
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
        self.em.emit("fence.acq_rel.gpu;", side_effect=True)
        self.em.emit(
          f"atom.global.add.u32 {r_old}, [{r_ptr}], {r_val};", defs=(r_old,), uses=(r_ptr, r_val), side_effect=True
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
        self.em.emit(f"ld.global.acquire.gpu.b32 {r_cur}, [{r_ptr}];", defs=(r_cur,), uses=(r_ptr,), side_effect=True)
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
  """Verify ``fn`` via :func:`verify_kernel_ir` and return a tidied ``.visible .entry`` PTX block."""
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
  """Verify ``fn`` and emit a complete standalone, ``ptx_check``-verified PTX module."""
  body = emit_ptx_entry_from_kernel_fn(fn, arch=arch, entry_name=entry_name, verify=verify)
  ver = version if version else default_ptx_version_for_arch(arch)
  dyn_align = max((ss.align_bytes for ss in fn.shared_stages if ss.dynamic), default=16)
  ptx = bundle_ptx_module([body], arch=arch, version=ver, dyn_smem_align=dyn_align)
  verify_ptx(ptx)
  return ptx


def _is_executable_kernel_fn(fn: KernelFn) -> bool:
  """Return True when ``fn`` contains executable IR/megakernel statements (not a contract-only stub)."""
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
  """Attempt direct PTX emission directly from ``plan.extra['kernel_fn']``; returns ``None`` on fallback."""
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
