"""Direct PTX emitter (PTX 7.8 / 8.4 / 8.7), dead-register tidy pass, and offline static verifier.

Bypasses NVRTC for plain ``ir.ParLoop`` kernels (maps, broadcasts, transposes,
gathers, Adam updates, atomic split-reductions, activations, softmax),
``WarpRowReducePlan`` kernels (coalesced warp-shuffle row reductions such as
LayerNorm and softmax), ``ColumnReducePlan`` kernels, and SIMT
``SharedTilePlan`` kernels (2D/batched GEMMs and fused contractions with
register micro-tile FMA loops and cooperative shared-memory tiling), including
``float16`` and ``bfloat16`` storage and inline ``float32``
``exp``/``exp2``/``log``/``log2``/``tanh``. Kernels that use unsupported
operations (e.g. ``float64`` transcendentals, trig/erf, 8/16-bit integer
arithmetic, stack buffers, WMMA tensor-core / split-K / ``row_fold`` /
``pre_checks`` schedules, or ``MonoidalTilePlan`` kernels) raise
:class:`PtxUnsupported` and return ``None`` so ``CuPyDriver`` routes them
cleanly through NVRTC.
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field, replace

import numpy as np

from ..ndtypes import CUDA_ATOMIC_ADD_TYPES, BufType, ScalarType
from ..syntax import ir, ops
from ..target import default_ptx_version_for_arch, min_ptx_version_for_arch
from ..transforms.lowering import identity as fold_identity
from ..transforms.tiling import FoldMonoidInfo, analyze_fold_monoid
from .cfamily import defined_vars, used_vars
from .device import KernelPlan
from .gpu_schedule import choose_l2_swizzle_group, emit_ptx_snake_tile_coords
from .kernel_lower_collectives import (
  CUDA_ATOMIC_CAS_TYPES,
  CUDA_ATOMIC_INT_TYPES,
  canonical_atomic_op,
  column_reduce_geometry,
  hoist_warp_reduce_plan,
)
from .kernel_lower_tiled import (
  BLOCK_THREADS,
  NTX,
  NTY,
  _collect_epilogue_before,
  _extract_unit_stride_load,
  _stage_prefers_dim0_fast,
)

_MAX_STATIC_SMEM_BYTES = 48 * 1024  # 48 KiB standard CUDA static shared-memory limit per CTA

# ---------------------------------------------------------------------------
# Types, errors, and structured PTX instruction representation
# ---------------------------------------------------------------------------


class PtxUnsupported(Exception):
  """Raised when an IR construct is outside the direct-PTX subset."""


class PtxCheckError(Exception):
  """Raised by :func:`verify_ptx` when generated PTX fails static checks."""


_SCALAR_REG_CLASS: dict[str, tuple[str, str, int]] = {
  # parakeet scalar name -> (reg_decl_type, reg_prefix, byte_size)
  "bool": (".pred", "%p", 1),
  "int32": (".b32", "%r", 4),
  "uint32": (".b32", "%r", 4),
  "int64": (".b64", "%rd", 8),
  "uint64": (".b64", "%rd", 8),
  "float16": (".f32", "%f", 2),
  "bfloat16": (".f32", "%f", 2),
  "float32": (".f32", "%f", 4),
  "float64": (".f64", "%fd", 8),
}

_PTX_ARITH_TYPE: dict[str, str] = {
  "bool": "pred",
  "int32": "s32",
  "uint32": "u32",
  "int64": "s64",
  "uint64": "u64",
  "float16": "f32",
  "bfloat16": "f32",
  "float32": "f32",
  "float64": "f64",
}

_PTX_PARAM_TYPE: dict[str, str] = {
  "bool": ".u8",
  "int32": ".s32",
  "uint32": ".u32",
  "int64": ".s64",
  "uint64": ".u64",
  "float16": ".u16",
  "bfloat16": ".u16",
  "float32": ".f32",
  "float64": ".f64",
}

_BIT_TYPE: dict[str, str] = {
  "int32": "b32",
  "uint32": "b32",
  "int64": "b64",
  "uint64": "b64",
}

# Float32 inline-math minimax / Cody-Waite constants (verified <= 1-3 ULP vs libm)
_LN2_HI_F32 = 0.693145751953125  # 0x3f317200 (8 trailing zero bits -> exact k*LN2_HI for |k| < 256)
_LN2_LO_F32 = float(np.float32(math.log(2.0) - _LN2_HI_F32))  # 0x35bfbe8e
_LOG2E_F32 = float(np.float32(1.0 / math.log(2.0)))  # 0x3fb8aa3b
_EXP_OVF_F32 = 88.72283935546875  # 0x42b17218 -> expf overflows to +inf
_EXP_UDF_F32 = -103.97208404541016  # 0xc2cff1b5 -> expf underflows to 0.0
# Minimax poly for exp(r) = 1 + r + r^2*(c2 + r*(c3 + r*(c4 + r*(c5 + r*c6)))) on [-ln(2)/2, ln(2)/2]
_EXP_COEFFS_F32 = (
  0.5,
  0.16666598618030548,
  0.04166650399565697,
  0.008359869010746479,
  0.0013929592678323388,
)
# Minimax poly for 2^r = 1 + r*(c1 + r*(c2 + r*(c3 + r*(c4 + r*(c5 + r*c6))))) on [-0.5, 0.5]
_EXP2_COEFFS_F32 = (
  0.6931471824645996,
  0.24022650718688965,
  0.05550367385149002,
  0.009618068113923073,
  0.0013385678175836802,
  0.00015457012341357768,
)
# Series for ln((1+s)/(1-s)) = 2*s + s*z*(c1 + z*(c2 + z*(c3 + z*c4))), z=s^2, |s| <= (sqrt(2)-1)/(sqrt(2)+1)
_LOG_COEFFS_F32 = (
  0.6666666865348816,
  0.4000000059604645,
  0.2857142984867096,
  0.22494949400424957,
)
# Minimax odd poly for tanh(a) = a + a*z*(c1 + z*(c2 + z*(c3 + z*(c4 + z*c5)))), z=a^2, a in [0, 0.55]
_TANH_COEFFS_F32 = (
  -0.3333333134651184,
  0.13333159685134888,
  -0.0539158470928669,
  0.021340250968933105,
  -0.006658222060650587,
)
_TANH_SMALL_THRESH_F32 = 0.55
_TANH_SAT_THRESH_F32 = 9.02


def _parse_sm_number(arch: str) -> int | None:
  m = re.match(r"^sm_(\d+)[af]?$", arch.strip().lower())
  return int(m.group(1)) if m is not None else None


def _arch_supports_bf16_cvt(arch: str) -> bool:
  sm = _parse_sm_number(arch)
  return sm is not None and sm >= 80


def _arch_supports_tanh_approx(arch: str) -> bool:
  sm = _parse_sm_number(arch)
  return sm is not None and sm >= 75


def _round_bf16_as_f32(val: float) -> float:
  u = struct.unpack(">I", struct.pack(">f", float(val)))[0]
  if (u & 0x7FFFFFFF) > 0x7F800000:
    h = ((u >> 16) | 0x0040) & 0xFFFF
  else:
    h = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
  return struct.unpack(">f", struct.pack(">I", h << 16))[0]


def _f32_hex(val: float) -> str:
  bits = struct.unpack(">I", struct.pack(">f", float(val)))[0]
  return f"0f{bits:08X}"


def _f64_hex(val: float) -> str:
  bits = struct.unpack(">Q", struct.pack(">d", float(val)))[0]
  return f"0d{bits:016X}"


def _const_literal(val, t: ScalarType) -> str:
  if t.name == "float16":
    return _f32_hex(float(np.float16(val)))
  if t.name == "bfloat16":
    return _f32_hex(_round_bf16_as_f32(float(val)))
  if t.name == "float32":
    return _f32_hex(float(val))
  if t.name == "float64":
    return _f64_hex(float(val))
  if t.name == "int64":
    return str(int(val))
  if t.name == "uint64":
    return f"{int(val) & 0xFFFFFFFFFFFFFFFF}U"
  if t.name == "uint32":
    return f"{int(val) & 0xFFFFFFFF}U"
  if t.name == "int32":
    return str(int(val))
  raise PtxUnsupported(f"unsupported constant type {t.name}")


@dataclass
class PtxInst:
  """One emitted PTX instruction or label with explicit def/use register sets."""

  text: str
  defs: tuple[str, ...] = ()
  uses: tuple[str, ...] = ()
  side_effect: bool = False
  is_label: bool = False


@dataclass
class PtxEntry:
  """Structured PTX kernel entry before tidy and serialization."""

  name: str
  params: list[tuple[str, str]]  # (ptx_param_type, param_name)
  reg_types: dict[str, str] = field(default_factory=dict)  # reg_name -> .pred/.b16/.b32/.b64/.f32/.f64
  insts: list[PtxInst] = field(default_factory=list)
  declarations: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Virtual-register SSA PTX emitter
# ---------------------------------------------------------------------------


class PtxEmitter:
  """Lowers Parakeet loop IR into virtual-register PTX (7.8 / 8.4 / 8.7) instructions."""

  def __init__(self, *, arch: str = "sm_80", ro_bufs: frozenset[int] = frozenset(), approx_math: bool = False) -> None:
    self.arch = arch
    self.approx_math = approx_math
    self._has_bf16_cvt = _arch_supports_bf16_cvt(arch)
    self._has_tanh_approx = approx_math and _arch_supports_tanh_approx(arch)
    self.ro_bufs = ro_bufs
    self._counters: dict[str, int] = {"%p": 0, "%h": 0, "%r": 0, "%rd": 0, "%f": 0, "%fd": 0, "%rq": 0}
    self._label_id = 0
    self.reg_types: dict[str, str] = {}
    self.insts: list[PtxInst] = []
    self.var_regs: dict[int, str] = {}
    self.buf_regs: dict[int, str] = {}
    self.errors: list[ir.ErrorInfo] = []
    self._error_ids: dict[ir.ErrorInfo, int] = {}
    self._loop_stack: list[tuple[str, str]] = []  # (continue_label, break_label)
    self._packed_low: dict[str, tuple[str, str]] = {}  # f32_reg -> (low_type_name, b16_reg)
    self._cse: dict[tuple, str] = {}
    self._sqrt_reg_src: dict[str, str] = {}  # f32 sqrt result reg -> f32 input reg
    self.flag_reg: str = ""
    self.info_reg: str = ""
    self.check_fail_label: str | None = None

  # ---- register and label allocation ---------------------------------------

  def _new_reg_raw(self, decl_type: str, prefix: str) -> str:
    idx = self._counters[prefix]
    self._counters[prefix] = idx + 1
    name = f"{prefix}{idx}"
    self.reg_types[name] = decl_type
    return name

  def new_reg(self, t: ScalarType) -> str:
    info = _SCALAR_REG_CLASS.get(t.name)
    if info is None:
      raise PtxUnsupported(f"scalar type {t.name} not supported in direct PTX")
    decl_type, prefix, _ = info
    return self._new_reg_raw(decl_type, prefix)

  def new_pred(self) -> str:
    return self._new_reg_raw(".pred", "%p")

  def new_b16(self) -> str:
    return self._new_reg_raw(".b16", "%h")

  def new_b32(self) -> str:
    return self._new_reg_raw(".b32", "%r")

  def new_b64(self) -> str:
    return self._new_reg_raw(".b64", "%rd")

  def new_f32(self) -> str:
    return self._new_reg_raw(".f32", "%f")

  def new_f64(self) -> str:
    return self._new_reg_raw(".f64", "%fd")

  def new_b128(self) -> str:
    return self._new_reg_raw(".b128", "%rq")

  def new_label(self, prefix: str = "L") -> str:
    idx = self._label_id
    self._label_id += 1
    return f"{prefix}_{idx}"

  def emit(
    self,
    text: str,
    *,
    defs: tuple[str, ...] = (),
    uses: tuple[str, ...] = (),
    side_effect: bool = False,
  ) -> None:
    if side_effect and "bra " in text:
      self._cse.clear()
    elif self._cse and defs:
      for d in defs:
        self._invalidate_cse_reg(d)
    self.insts.append(PtxInst(text=text, defs=defs, uses=uses, side_effect=side_effect))

  def emit_label(self, label: str) -> None:
    self._cse.clear()
    self.insts.append(PtxInst(text=f"{label}:", side_effect=True, is_label=True))

  def _invalidate_cse_reg(self, reg: str) -> None:
    if not self._cse:
      return
    dead = [k for k, v in self._cse.items() if v == reg or reg in k]
    for k in dead:
      self._cse.pop(k, None)

  def error_id(self, err: ir.ErrorInfo) -> int:
    eid = self._error_ids.get(err)
    if eid is None:
      eid = len(self.errors)
      self.errors.append(err)
      self._error_ids[err] = eid
    return eid

  # ---- helpers -------------------------------------------------------------

  def emit_zero_reg(self, reg: str, t: ScalarType) -> None:
    if t.name == "bool":
      z = self.new_b32()
      self.emit(f"mov.u32 {z}, 0;", defs=(z,))
      self.emit(f"setp.ne.u32 {reg}, {z}, 0;", defs=(reg,), uses=(z,))
    elif t.name in ("float16", "bfloat16", "float32"):
      self.emit(f"mov.f32 {reg}, {_f32_hex(0.0)};", defs=(reg,))
    elif t.name == "float64":
      self.emit(f"mov.f64 {reg}, {_f64_hex(0.0)};", defs=(reg,))
    elif t.name in ("int32", "uint32"):
      self.emit(f"mov.b32 {reg}, 0;", defs=(reg,))
    elif t.name in ("int64", "uint64"):
      self.emit(f"mov.b64 {reg}, 0;", defs=(reg,))
    else:
      raise PtxUnsupported(f"unsupported zero init for {t.name}")

  def emit_const_into(self, reg: str, val, t: ScalarType) -> None:
    if t.name == "bool":
      z = self.new_b32()
      self.emit(f"mov.u32 {z}, 0;", defs=(z,))
      if bool(val):
        self.emit(f"setp.eq.u32 {reg}, {z}, 0;", defs=(reg,), uses=(z,))
      else:
        self.emit(f"setp.ne.u32 {reg}, {z}, 0;", defs=(reg,), uses=(z,))
      return
    lit = _const_literal(val, t)
    mov_ty = _PTX_ARITH_TYPE[t.name]
    self.emit(f"mov.{mov_ty} {reg}, {lit};", defs=(reg,))

  def emit_mov(self, dst: str, src: str, t: ScalarType) -> None:
    if dst == src:
      return
    if t.name == "bool":
      self.emit(f"mov.pred {dst}, {src};", defs=(dst,), uses=(src,))
    elif t.name in ("int32", "uint32"):
      self.emit(f"mov.b32 {dst}, {src};", defs=(dst,), uses=(src,))
    elif t.name in ("int64", "uint64"):
      self.emit(f"mov.b64 {dst}, {src};", defs=(dst,), uses=(src,))
    elif t.name in ("float16", "bfloat16", "float32"):
      self.emit(f"mov.f32 {dst}, {src};", defs=(dst,), uses=(src,))
    elif t.name == "float64":
      self.emit(f"mov.f64 {dst}, {src};", defs=(dst,), uses=(src,))
    else:
      raise PtxUnsupported(f"unsupported mov for {t.name}")

  def _unpack_low_precision(self, reg_b16: str, t: ScalarType) -> str:
    """Convert raw 16-bit ``float16`` or ``bfloat16`` storage in ``.b16`` to ``.f32``."""
    if t.name == "float16":
      dst = self.new_f32()
      self.emit(f"cvt.f32.f16 {dst}, {reg_b16};", defs=(dst,), uses=(reg_b16,))
      return dst
    if t.name == "bfloat16":
      u32 = self.new_b32()
      sh = self.new_b32()
      dst = self.new_f32()
      self.emit(f"cvt.u32.u16 {u32}, {reg_b16};", defs=(u32,), uses=(reg_b16,))
      self.emit(f"shl.b32 {sh}, {u32}, 16;", defs=(sh,), uses=(u32,))
      self.emit(f"mov.b32 {dst}, {sh};", defs=(dst,), uses=(sh,))
      return dst
    raise PtxUnsupported(f"unsupported low-precision unpack for {t.name}")

  def _pack_low_precision(self, reg_f32: str, t: ScalarType) -> str:
    """Convert ``.f32`` register to raw 16-bit ``float16`` or ``bfloat16`` in ``.b16``."""
    cached = self._packed_low.get(reg_f32)
    if cached is not None and cached[0] == t.name:
      return cached[1]
    if t.name == "float16":
      dst = self.new_b16()
      self.emit(f"cvt.rn.f16.f32 {dst}, {reg_f32};", defs=(dst,), uses=(reg_f32,))
      return dst
    if t.name == "bfloat16":
      if self._has_bf16_cvt:
        dst = self.new_b16()
        self.emit(f"cvt.rn.bf16.f32 {dst}, {reg_f32};", defs=(dst,), uses=(reg_f32,))
        return dst
      # Portable IEEE round-to-nearest-even bit-rounding fallback for < sm_80
      u = self.new_b32()
      abs_u = self.new_b32()
      p_nan = self.new_pred()
      hi = self.new_b32()
      nan_h = self.new_b32()
      lsb = self.new_b32()
      bias = self.new_b32()
      rnd = self.new_b32()
      norm_h = self.new_b32()
      res32 = self.new_b32()
      dst = self.new_b16()
      self.emit(f"mov.b32 {u}, {reg_f32};", defs=(u,), uses=(reg_f32,))
      self.emit(f"and.b32 {abs_u}, {u}, 0x7fffffff;", defs=(abs_u,), uses=(u,))
      self.emit(f"setp.gt.u32 {p_nan}, {abs_u}, 0x7f800000;", defs=(p_nan,), uses=(abs_u,))
      self.emit(f"shr.u32 {hi}, {u}, 16;", defs=(hi,), uses=(u,))
      self.emit(f"or.b32 {nan_h}, {hi}, 0x0040;", defs=(nan_h,), uses=(hi,))
      self.emit(f"and.b32 {lsb}, {hi}, 1;", defs=(lsb,), uses=(hi,))
      self.emit(f"add.u32 {bias}, {lsb}, 0x7fff;", defs=(bias,), uses=(lsb,))
      self.emit(f"add.u32 {rnd}, {u}, {bias};", defs=(rnd,), uses=(u, bias))
      self.emit(f"shr.u32 {norm_h}, {rnd}, 16;", defs=(norm_h,), uses=(rnd,))
      self.emit(f"selp.u32 {res32}, {nan_h}, {norm_h}, {p_nan};", defs=(res32,), uses=(nan_h, norm_h, p_nan))
      self.emit(f"cvt.u16.u32 {dst}, {res32};", defs=(dst,), uses=(res32,))
      return dst
    raise PtxUnsupported(f"unsupported low-precision pack for {t.name}")

  def _round_low_precision(self, reg_f32: str, t: ScalarType) -> str:
    """Round an ``.f32`` value to ``float16`` or ``bfloat16`` precision and widen back to ``.f32``."""
    packed = self._pack_low_precision(reg_f32, t)
    unpacked = self._unpack_low_precision(packed, t)
    self._packed_low[unpacked] = (t.name, packed)
    return unpacked

  def ensure_var_reg(self, v: ir.Var) -> str:
    reg = self.var_regs.get(v.uid)
    if reg is None:
      reg = self.new_reg(v.type)
      self.var_regs[v.uid] = reg
    return reg

  def _to_i64(self, reg: str, t: ScalarType) -> str:
    if t.name == "int64":
      return reg
    if t.name == "uint64":
      return reg
    dst = self.new_b64()
    if t.name == "int32":
      self.emit(f"cvt.s64.s32 {dst}, {reg};", defs=(dst,), uses=(reg,))
    elif t.name == "uint32":
      self.emit(f"cvt.u64.u32 {dst}, {reg};", defs=(dst,), uses=(reg,))
    elif t.name == "bool":
      self.emit(f"selp.s64 {dst}, 1, 0, {reg};", defs=(dst,), uses=(reg,))
    else:
      raise PtxUnsupported(f"cannot widen {t.name} to 64-bit index")
    return dst

  def _elem_addr(self, buf: ir.Var, idx_expr: ir.Expr) -> str:
    base = self.buf_regs.get(buf.uid)
    if base is None:
      raise PtxUnsupported(f"unmapped buffer {buf.name}")
    idx_r = self._to_i64(self.expr(idx_expr), idx_expr.type)
    elt = buf.type.elt
    info = _SCALAR_REG_CLASS.get(elt.name)
    if info is None:
      raise PtxUnsupported(f"unsupported element type {elt.name}")
    itemsize = info[2]
    if itemsize == 1:
      off = idx_r
    else:
      shift = itemsize.bit_length() - 1
      off = self.new_b64()
      self.emit(f"shl.b64 {off}, {idx_r}, {shift};", defs=(off,), uses=(idx_r,))
    addr = self.new_b64()
    self.emit(f"add.u64 {addr}, {base}, {off};", defs=(addr,), uses=(base, off))
    return addr

  # ---- expressions ---------------------------------------------------------

  def expr(self, e: ir.Expr) -> str:
    if isinstance(e, ir.Const):
      ckey = ("const", e.type.name, type(e.value).__name__, repr(e.value))
      cached = self._cse.get(ckey)
      if cached is not None:
        return cached
      r = self.new_reg(e.type)
      self.emit_const_into(r, e.value, e.type)
      self._cse[ckey] = r
      return r
    if isinstance(e, ir.Var):
      if isinstance(e.type, BufType):
        raise PtxUnsupported("buffer value used as scalar expression")
      reg = self.var_regs.get(e.uid)
      if reg is None:
        raise PtxUnsupported(f"undefined scalar var {e.name}")
      return reg
    if isinstance(e, ir.Load):
      return self._emit_load(e)
    if isinstance(e, ir.Cast):
      return self._emit_cast(e)
    if isinstance(e, ir.Prim):
      return self._emit_prim(e)
    raise PtxUnsupported(f"unsupported expression {type(e).__name__}")

  def _emit_load(self, e: ir.Load) -> str:
    elt = e.buf.type.elt
    is_ro = e.buf.uid in self.ro_bufs
    if is_ro:
      idx_r = self._to_i64(self.expr(e.index), e.index.type)
      ckey = ("ro_load", e.buf.uid, idx_r)
      cached = self._cse.get(ckey)
      if cached is not None:
        return cached
      base = self.buf_regs.get(e.buf.uid)
      if base is None:
        raise PtxUnsupported(f"unmapped buffer {e.buf.name}")
      info = _SCALAR_REG_CLASS.get(elt.name)
      if info is None:
        raise PtxUnsupported(f"unsupported element type {elt.name}")
      itemsize = info[2]
      if itemsize == 1:
        off = idx_r
      else:
        shift = itemsize.bit_length() - 1
        off = self.new_b64()
        self.emit(f"shl.b64 {off}, {idx_r}, {shift};", defs=(off,), uses=(idx_r,))
      addr = self.new_b64()
      self.emit(f"add.u64 {addr}, {base}, {off};", defs=(addr,), uses=(base, off))
      ld_pfx = "ld.global.nc"
    else:
      addr = self._elem_addr(e.buf, e.index)
      ld_pfx = "ld.global"
    if elt.name == "bool":
      tmp = self.new_b16()
      dst = self.new_pred()
      self.emit(f"{ld_pfx}.u8 {tmp}, [{addr}];", defs=(tmp,), uses=(addr,))
      self.emit(f"setp.ne.u16 {dst}, {tmp}, 0;", defs=(dst,), uses=(tmp,))
      if is_ro:
        self._cse[ckey] = dst
      return dst
    if elt.low_precision:
      tmp = self.new_b16()
      self.emit(f"{ld_pfx}.u16 {tmp}, [{addr}];", defs=(tmp,), uses=(addr,))
      dst = self._unpack_low_precision(tmp, elt)
      if is_ro:
        self._cse[ckey] = dst
      return dst
    ptx_ty = _PTX_ARITH_TYPE.get(elt.name)
    if ptx_ty is None:
      raise PtxUnsupported(f"unsupported load type {elt.name}")
    dst = self.new_reg(elt)
    self.emit(f"{ld_pfx}.{ptx_ty} {dst}, [{addr}];", defs=(dst,), uses=(addr,))
    if is_ro:
      self._cse[ckey] = dst
    return dst

  def _emit_cast(self, e: ir.Cast) -> str:
    x = self.expr(e.arg)
    if e.arg.type.name == e.type.name:
      return x
    ckey = ("cast", x, e.arg.type.name, e.type.name)
    cached = self._cse.get(ckey)
    if cached is not None:
      return cached
    dst = self._emit_cast_reg(x, e.arg.type, e.type)
    self._cse[ckey] = dst
    return dst

  def _emit_cast_reg(self, x: str, src_t: ScalarType, dst_t: ScalarType) -> str:
    if src_t.name == dst_t.name:
      return x
    if src_t.name not in _SCALAR_REG_CLASS or dst_t.name not in _SCALAR_REG_CLASS:
      raise PtxUnsupported(f"cast {src_t.name} -> {dst_t.name} unsupported")

    # -> bool
    if dst_t.name == "bool":
      dst = self.new_pred()
      if src_t.name in ("int32", "uint32"):
        self.emit(f"setp.ne.u32 {dst}, {x}, 0;", defs=(dst,), uses=(x,))
      elif src_t.name in ("int64", "uint64"):
        self.emit(f"setp.ne.u64 {dst}, {x}, 0;", defs=(dst,), uses=(x,))
      elif src_t.name in ("float16", "bfloat16", "float32"):
        self.emit(f"setp.neu.f32 {dst}, {x}, {_f32_hex(0.0)};", defs=(dst,), uses=(x,))
      elif src_t.name == "float64":
        self.emit(f"setp.neu.f64 {dst}, {x}, {_f64_hex(0.0)};", defs=(dst,), uses=(x,))
      return dst

    # bool -> numeric
    if src_t.name == "bool":
      dst = self.new_reg(dst_t)
      one = _const_literal(1, dst_t)
      zero = _const_literal(0, dst_t)
      ty = _PTX_ARITH_TYPE[dst_t.name]
      self.emit(f"selp.{ty} {dst}, {one}, {zero}, {x};", defs=(dst,), uses=(x,))
      return dst

    # float -> int (keep NVRTC fallback for exact parakeet_f2i64 / parakeet_f2u64 edge semantics)
    if src_t.kind == "f" and dst_t.kind in "iu":
      raise PtxUnsupported(f"float-to-int cast {src_t.name} -> {dst_t.name} uses NVRTC helper")

    # float64 -> float16/bfloat16 uses parakeet_f64_to_low in NVRTC to avoid double rounding
    if src_t.name == "float64" and dst_t.low_precision:
      raise PtxUnsupported(f"cast {src_t.name} -> {dst_t.name} uses NVRTC single-rounding helper")

    # float16/bfloat16 -> float32 (already held in exact .f32 register)
    if src_t.low_precision and dst_t.name == "float32":
      return x

    # float32/float16/bfloat16 -> float16/bfloat16
    if src_t.kind == "f" and dst_t.low_precision:
      return self._round_low_precision(x, dst_t)

    s_ty = _PTX_ARITH_TYPE[src_t.name]
    d_ty = _PTX_ARITH_TYPE[dst_t.name]

    # Same-width integer reinterpret
    if src_t.kind in "iu" and dst_t.kind in "iu" and src_t.itemsize == dst_t.itemsize:
      dst = self.new_reg(dst_t)
      bty = "b32" if dst_t.itemsize == 4 else "b64"
      self.emit(f"mov.{bty} {dst}, {x};", defs=(dst,), uses=(x,))
      return dst

    # int -> int widening/narrowing
    if src_t.kind in "iu" and dst_t.kind in "iu":
      dst = self.new_reg(dst_t)
      self.emit(f"cvt.{d_ty}.{s_ty} {dst}, {x};", defs=(dst,), uses=(x,))
      return dst

    # int -> float (including low-precision)
    if src_t.kind in "iu" and dst_t.kind == "f":
      dst = self.new_reg(dst_t)
      self.emit(f"cvt.rn.{d_ty}.{s_ty} {dst}, {x};", defs=(dst,), uses=(x,))
      if dst_t.low_precision:
        return self._round_low_precision(dst, dst_t)
      return dst

    # float <-> float64
    if src_t.name in ("float16", "bfloat16", "float32") and dst_t.name == "float64":
      dst = self.new_reg(dst_t)
      self.emit(f"cvt.f64.f32 {dst}, {x};", defs=(dst,), uses=(x,))
      return dst
    if src_t.name == "float64" and dst_t.name == "float32":
      dst = self.new_reg(dst_t)
      self.emit(f"cvt.rn.f32.f64 {dst}, {x};", defs=(dst,), uses=(x,))
      return dst

    raise PtxUnsupported(f"unsupported cast {src_t.name} -> {dst_t.name}")

  def _emit_prim(self, e: ir.Prim) -> str:
    op, t = e.op, e.type
    at = e.args[0].type
    if t.name not in _SCALAR_REG_CLASS or any(a.type.name not in _SCALAR_REG_CLASS for a in e.args):
      raise PtxUnsupported(f"unsupported types for prim {op}")

    # Logical / predicate ops
    if op == "and":
      a, b = self.expr(e.args[0]), self.expr(e.args[1])
      dst = self.new_pred()
      self.emit(f"and.pred {dst}, {a}, {b};", defs=(dst,), uses=(a, b))
      return dst
    if op == "or":
      a, b = self.expr(e.args[0]), self.expr(e.args[1])
      dst = self.new_pred()
      self.emit(f"or.pred {dst}, {a}, {b};", defs=(dst,), uses=(a, b))
      return dst
    if op == "not":
      a = self.expr(e.args[0])
      dst = self.new_pred()
      self.emit(f"not.pred {dst}, {a};", defs=(dst,), uses=(a,))
      return dst

    # Comparisons
    if op in ("eq", "ne", "lt", "le", "gt", "ge"):
      a, b = self.expr(e.args[0]), self.expr(e.args[1])
      ckey = ("cmp", op, at.name, (min(a, b), max(a, b)) if op in ("eq", "ne") else (a, b))
      cached = self._cse.get(ckey)
      if cached is not None:
        return cached
      dst = self.new_pred()
      if at.name == "bool":
        if op == "ne":
          self.emit(f"xor.pred {dst}, {a}, {b};", defs=(dst,), uses=(a, b))
        elif op == "eq":
          tmp = self.new_pred()
          self.emit(f"xor.pred {tmp}, {a}, {b};", defs=(tmp,), uses=(a, b))
          self.emit(f"not.pred {dst}, {tmp};", defs=(dst,), uses=(tmp,))
        else:
          raise PtxUnsupported(f"ordering comparison {op} on bool")
        self._cse[ckey] = dst
        return dst
      cmp_op = "neu" if (op == "ne" and at.kind == "f") else op
      aty = _PTX_ARITH_TYPE[at.name]
      self.emit(f"setp.{cmp_op}.{aty} {dst}, {a}, {b};", defs=(dst,), uses=(a, b))
      self._cse[ckey] = dst
      return dst

    # Select
    if op == "select":
      cond = self.expr(e.args[0])
      vt = self.expr(e.args[1])
      vf = self.expr(e.args[2])
      ckey = ("select", t.name, cond, vt, vf)
      cached = self._cse.get(ckey)
      if cached is not None:
        return cached
      if t.name == "bool":
        # (cond & vt) | (!cond & vf)
        t1, nc, t2, dst = self.new_pred(), self.new_pred(), self.new_pred(), self.new_pred()
        self.emit(f"and.pred {t1}, {cond}, {vt};", defs=(t1,), uses=(cond, vt))
        self.emit(f"not.pred {nc}, {cond};", defs=(nc,), uses=(cond,))
        self.emit(f"and.pred {t2}, {nc}, {vf};", defs=(t2,), uses=(nc, vf))
        self.emit(f"or.pred {dst}, {t1}, {t2};", defs=(dst,), uses=(t1, t2))
        self._cse[ckey] = dst
        return dst
      dst = self.new_reg(t)
      ty = _PTX_ARITH_TYPE[t.name]
      self.emit(f"selp.{ty} {dst}, {vt}, {vf}, {cond};", defs=(dst,), uses=(vt, vf, cond))
      self._cse[ckey] = dst
      return dst

    # Float classification predicates
    if op == "isnan":
      a = self.expr(e.args[0])
      dst = self.new_pred()
      aty = _PTX_ARITH_TYPE[at.name]
      self.emit(f"setp.neu.{aty} {dst}, {a}, {a};", defs=(dst,), uses=(a,))
      return dst
    if op in ("isinf", "isfinite"):
      a = self.expr(e.args[0])
      abs_r = self.new_reg(at)
      dst = self.new_pred()
      aty = _PTX_ARITH_TYPE[at.name]
      inf_lit = _f64_hex(math.inf) if at.name == "float64" else _f32_hex(math.inf)
      cmp_op = "eq" if op == "isinf" else "lt"
      self.emit(f"abs.{aty} {abs_r}, {a};", defs=(abs_r,), uses=(a,))
      self.emit(f"setp.{cmp_op}.{aty} {dst}, {abs_r}, {inf_lit};", defs=(dst,), uses=(abs_r,))
      return dst
    if op == "signbit":
      a = self.expr(e.args[0])
      dst = self.new_pred()
      if at.name != "float64":
        bits = self.new_b32()
        self.emit(f"mov.b32 {bits}, {a};", defs=(bits,), uses=(a,))
        self.emit(f"setp.lt.s32 {dst}, {bits}, 0;", defs=(dst,), uses=(bits,))
      else:
        bits = self.new_b64()
        self.emit(f"mov.b64 {bits}, {a};", defs=(bits,), uses=(a,))
        self.emit(f"setp.lt.s64 {dst}, {bits}, 0;", defs=(dst,), uses=(bits,))
      return dst

    if t.kind == "f":
      return self._emit_float_prim(op, e.args, t)
    if t.kind in "iu":
      return self._emit_int_prim(op, e.args, t)
    raise PtxUnsupported(f"unsupported prim {op} on {t.name}")

  def _emit_scale_pow2_f32(self, p: str, k: str) -> str:
    """Compute ``p * 2^k`` via split ``2^k1 * 2^k2`` using ``ex2.approx.ftz.f32``."""
    k_half = self.new_f32()
    k1 = self.new_f32()
    k2 = self.new_f32()
    s1 = self.new_f32()
    s2 = self.new_f32()
    m1 = self.new_f32()
    res = self.new_f32()
    self.emit(f"mul.f32 {k_half}, {k}, {_f32_hex(0.5)};", defs=(k_half,), uses=(k,))
    self.emit(f"cvt.rni.f32.f32 {k1}, {k_half};", defs=(k1,), uses=(k_half,))
    self.emit(f"sub.f32 {k2}, {k}, {k1};", defs=(k2,), uses=(k, k1))
    self.emit(f"ex2.approx.ftz.f32 {s1}, {k1};", defs=(s1,), uses=(k1,))
    self.emit(f"ex2.approx.ftz.f32 {s2}, {k2};", defs=(s2,), uses=(k2,))
    self.emit(f"mul.f32 {m1}, {p}, {s1};", defs=(m1,), uses=(p, s1))
    self.emit(f"mul.f32 {res}, {m1}, {s2};", defs=(res,), uses=(m1, s2))
    return res

  def _emit_exp_f32(self, x: str) -> str:
    """Inline float32 ``exp(x)`` via Cody-Waite reduction + degree-6 minimax poly."""
    kf = self.new_f32()
    k = self.new_f32()
    neg_k = self.new_f32()
    r1 = self.new_f32()
    r = self.new_f32()
    self.emit(f"mul.f32 {kf}, {x}, {_f32_hex(_LOG2E_F32)};", defs=(kf,), uses=(x,))
    self.emit(f"cvt.rni.f32.f32 {k}, {kf};", defs=(k,), uses=(kf,))
    self.emit(f"neg.f32 {neg_k}, {k};", defs=(neg_k,), uses=(k,))
    self.emit(f"fma.rn.f32 {r1}, {neg_k}, {_f32_hex(_LN2_HI_F32)}, {x};", defs=(r1,), uses=(neg_k, x))
    self.emit(f"fma.rn.f32 {r}, {neg_k}, {_f32_hex(_LN2_LO_F32)}, {r1};", defs=(r,), uses=(neg_k, r1))

    p = self.new_f32()
    self.emit(f"mov.f32 {p}, {_f32_hex(_EXP_COEFFS_F32[4])};", defs=(p,))
    for coeff in (_EXP_COEFFS_F32[3], _EXP_COEFFS_F32[2], _EXP_COEFFS_F32[1], _EXP_COEFFS_F32[0], 1.0, 1.0):
      nxt = self.new_f32()
      self.emit(f"fma.rn.f32 {nxt}, {p}, {r}, {_f32_hex(coeff)};", defs=(nxt,), uses=(p, r))
      p = nxt

    res = self._emit_scale_pow2_f32(p, k)
    p_ovf = self.new_pred()
    p_udf = self.new_pred()
    r_ovf = self.new_f32()
    dst = self.new_f32()
    self.emit(f"setp.ge.f32 {p_ovf}, {x}, {_f32_hex(_EXP_OVF_F32)};", defs=(p_ovf,), uses=(x,))
    self.emit(f"selp.f32 {r_ovf}, {_f32_hex(math.inf)}, {res}, {p_ovf};", defs=(r_ovf,), uses=(res, p_ovf))
    self.emit(f"setp.le.f32 {p_udf}, {x}, {_f32_hex(_EXP_UDF_F32)};", defs=(p_udf,), uses=(x,))
    self.emit(f"selp.f32 {dst}, {_f32_hex(0.0)}, {r_ovf}, {p_udf};", defs=(dst,), uses=(r_ovf, p_udf))
    return dst

  def _emit_exp2_f32(self, x: str) -> str:
    """Inline float32 ``exp2(x)`` via integer/fractional split + degree-6 minimax poly."""
    k = self.new_f32()
    r = self.new_f32()
    self.emit(f"cvt.rni.f32.f32 {k}, {x};", defs=(k,), uses=(x,))
    self.emit(f"sub.f32 {r}, {x}, {k};", defs=(r,), uses=(x, k))

    p = self.new_f32()
    self.emit(f"mov.f32 {p}, {_f32_hex(_EXP2_COEFFS_F32[5])};", defs=(p,))
    for coeff in (
      _EXP2_COEFFS_F32[4],
      _EXP2_COEFFS_F32[3],
      _EXP2_COEFFS_F32[2],
      _EXP2_COEFFS_F32[1],
      _EXP2_COEFFS_F32[0],
      1.0,
    ):
      nxt = self.new_f32()
      self.emit(f"fma.rn.f32 {nxt}, {p}, {r}, {_f32_hex(coeff)};", defs=(nxt,), uses=(p, r))
      p = nxt

    res = self._emit_scale_pow2_f32(p, k)
    p_ovf = self.new_pred()
    p_udf = self.new_pred()
    r_ovf = self.new_f32()
    dst = self.new_f32()
    self.emit(f"setp.ge.f32 {p_ovf}, {x}, {_f32_hex(128.0)};", defs=(p_ovf,), uses=(x,))
    self.emit(f"selp.f32 {r_ovf}, {_f32_hex(math.inf)}, {res}, {p_ovf};", defs=(r_ovf,), uses=(res, p_ovf))
    self.emit(f"setp.le.f32 {p_udf}, {x}, {_f32_hex(-150.0)};", defs=(p_udf,), uses=(x,))
    self.emit(f"selp.f32 {dst}, {_f32_hex(0.0)}, {r_ovf}, {p_udf};", defs=(dst,), uses=(r_ovf, p_udf))
    return dst

  def _emit_log_common_f32(self, x: str) -> tuple[str, str]:
    """Decompose ``x > 0`` into ``(e_f, ln_m)`` where ``x = 2^e * m``, ``m in [sqrt(0.5), sqrt(2)]``."""
    p_sub = self.new_pred()
    x_scaled = self.new_f32()
    x_norm = self.new_f32()
    bias = self.new_b32()
    self.emit(f"setp.lt.f32 {p_sub}, {x}, 0f00800000;", defs=(p_sub,), uses=(x,))
    self.emit(f"mul.f32 {x_scaled}, {x}, {_f32_hex(16777216.0)};", defs=(x_scaled,), uses=(x,))
    self.emit(f"selp.f32 {x_norm}, {x_scaled}, {x}, {p_sub};", defs=(x_norm,), uses=(x_scaled, x, p_sub))
    self.emit(f"selp.s32 {bias}, 151, 127, {p_sub};", defs=(bias,), uses=(p_sub,))

    u = self.new_b32()
    u_adj = self.new_b32()
    e_raw = self.new_b32()
    e_i = self.new_b32()
    e_f = self.new_f32()
    m_lo = self.new_b32()
    m_bits = self.new_b32()
    m = self.new_f32()
    self.emit(f"mov.b32 {u}, {x_norm};", defs=(u,), uses=(x_norm,))
    self.emit(f"add.u32 {u_adj}, {u}, 0x004afb0d;", defs=(u_adj,), uses=(u,))
    self.emit(f"shr.u32 {e_raw}, {u_adj}, 23;", defs=(e_raw,), uses=(u_adj,))
    self.emit(f"sub.s32 {e_i}, {e_raw}, {bias};", defs=(e_i,), uses=(e_raw, bias))
    self.emit(f"cvt.rn.f32.s32 {e_f}, {e_i};", defs=(e_f,), uses=(e_i,))
    self.emit(f"and.b32 {m_lo}, {u_adj}, 0x007fffff;", defs=(m_lo,), uses=(u_adj,))
    self.emit(f"add.u32 {m_bits}, {m_lo}, 0x3f3504f3;", defs=(m_bits,), uses=(m_lo,))
    self.emit(f"mov.b32 {m}, {m_bits};", defs=(m,), uses=(m_bits,))

    num = self.new_f32()
    den = self.new_f32()
    s = self.new_f32()
    z = self.new_f32()
    sz = self.new_f32()
    two_s = self.new_f32()
    self.emit(f"sub.f32 {num}, {m}, {_f32_hex(1.0)};", defs=(num,), uses=(m,))
    self.emit(f"add.f32 {den}, {m}, {_f32_hex(1.0)};", defs=(den,), uses=(m,))
    self.emit(f"div.rn.f32 {s}, {num}, {den};", defs=(s,), uses=(num, den))
    self.emit(f"mul.f32 {z}, {s}, {s};", defs=(z,), uses=(s,))
    p = self.new_f32()
    self.emit(f"mov.f32 {p}, {_f32_hex(_LOG_COEFFS_F32[3])};", defs=(p,))
    for coeff in (_LOG_COEFFS_F32[2], _LOG_COEFFS_F32[1], _LOG_COEFFS_F32[0]):
      nxt = self.new_f32()
      self.emit(f"fma.rn.f32 {nxt}, {p}, {z}, {_f32_hex(coeff)};", defs=(nxt,), uses=(p, z))
      p = nxt
    self.emit(f"mul.f32 {sz}, {s}, {z};", defs=(sz,), uses=(s, z))
    self.emit(f"add.f32 {two_s}, {s}, {s};", defs=(two_s,), uses=(s,))
    ln_m = self.new_f32()
    self.emit(f"fma.rn.f32 {ln_m}, {sz}, {p}, {two_s};", defs=(ln_m,), uses=(sz, p, two_s))
    return e_f, ln_m

  def _emit_log_specials_f32(self, x: str, res: str) -> str:
    p_inf = self.new_pred()
    p_zero = self.new_pred()
    p_bad = self.new_pred()
    r1 = self.new_f32()
    r2 = self.new_f32()
    dst = self.new_f32()
    self.emit(f"setp.eq.f32 {p_inf}, {x}, {_f32_hex(math.inf)};", defs=(p_inf,), uses=(x,))
    self.emit(f"selp.f32 {r1}, {_f32_hex(math.inf)}, {res}, {p_inf};", defs=(r1,), uses=(res, p_inf))
    self.emit(f"setp.eq.f32 {p_zero}, {x}, {_f32_hex(0.0)};", defs=(p_zero,), uses=(x,))
    self.emit(f"selp.f32 {r2}, {_f32_hex(-math.inf)}, {r1}, {p_zero};", defs=(r2,), uses=(r1, p_zero))
    self.emit(f"setp.ltu.f32 {p_bad}, {x}, {_f32_hex(0.0)};", defs=(p_bad,), uses=(x,))
    self.emit(f"selp.f32 {dst}, 0f7FC00000, {r2}, {p_bad};", defs=(dst,), uses=(r2, p_bad))
    return dst

  def _emit_log_f32(self, x: str) -> str:
    """Inline float32 ``log(x)`` via exponent/mantissa extraction + odd rational series."""
    e_f, ln_m = self._emit_log_common_f32(x)
    t1 = self.new_f32()
    res = self.new_f32()
    self.emit(f"fma.rn.f32 {t1}, {e_f}, {_f32_hex(_LN2_LO_F32)}, {ln_m};", defs=(t1,), uses=(e_f, ln_m))
    self.emit(f"fma.rn.f32 {res}, {e_f}, {_f32_hex(_LN2_HI_F32)}, {t1};", defs=(res,), uses=(e_f, t1))
    return self._emit_log_specials_f32(x, res)

  def _emit_log2_f32(self, x: str) -> str:
    """Inline float32 ``log2(x)`` via exponent/mantissa extraction + odd rational series."""
    e_f, ln_m = self._emit_log_common_f32(x)
    res = self.new_f32()
    self.emit(f"fma.rn.f32 {res}, {ln_m}, {_f32_hex(_LOG2E_F32)}, {e_f};", defs=(res,), uses=(ln_m, e_f))
    return self._emit_log_specials_f32(x, res)

  def _emit_tanh_f32(self, x: str) -> str:
    """Inline float32 ``tanh(x)`` using hardware ``tanh.approx.f32`` on sm_75+."""
    if self._has_tanh_approx:
      dst = self.new_f32()
      self.emit(f"tanh.approx.f32 {dst}, {x};", defs=(dst,), uses=(x,))
      return dst
    a = self.new_f32()
    self.emit(f"abs.f32 {a}, {x};", defs=(a,), uses=(x,))

    z = self.new_f32()
    az = self.new_f32()
    self.emit(f"mul.f32 {z}, {a}, {a};", defs=(z,), uses=(a,))
    p = self.new_f32()
    self.emit(f"mov.f32 {p}, {_f32_hex(_TANH_COEFFS_F32[4])};", defs=(p,))
    for coeff in (_TANH_COEFFS_F32[3], _TANH_COEFFS_F32[2], _TANH_COEFFS_F32[1], _TANH_COEFFS_F32[0]):
      nxt = self.new_f32()
      self.emit(f"fma.rn.f32 {nxt}, {p}, {z}, {_f32_hex(coeff)};", defs=(nxt,), uses=(p, z))
      p = nxt
    self.emit(f"mul.f32 {az}, {a}, {z};", defs=(az,), uses=(a, z))
    small = self.new_f32()
    self.emit(f"fma.rn.f32 {small}, {az}, {p}, {a};", defs=(small,), uses=(az, p, a))

    neg2a = self.new_f32()
    self.emit(f"mul.f32 {neg2a}, {a}, {_f32_hex(-2.0)};", defs=(neg2a,), uses=(a,))
    t = self._emit_exp_f32(neg2a)
    two_t = self.new_f32()
    one_p_t = self.new_f32()
    frac = self.new_f32()
    med = self.new_f32()
    self.emit(f"add.f32 {two_t}, {t}, {t};", defs=(two_t,), uses=(t,))
    self.emit(f"add.f32 {one_p_t}, {t}, {_f32_hex(1.0)};", defs=(one_p_t,), uses=(t,))
    self.emit(f"div.rn.f32 {frac}, {two_t}, {one_p_t};", defs=(frac,), uses=(two_t, one_p_t))
    self.emit(f"sub.f32 {med}, {_f32_hex(1.0)}, {frac};", defs=(med,), uses=(frac,))

    p_small = self.new_pred()
    p_sat = self.new_pred()
    mag1 = self.new_f32()
    mag = self.new_f32()
    self.emit(f"setp.lt.f32 {p_small}, {a}, {_f32_hex(_TANH_SMALL_THRESH_F32)};", defs=(p_small,), uses=(a,))
    self.emit(f"selp.f32 {mag1}, {small}, {med}, {p_small};", defs=(mag1,), uses=(small, med, p_small))
    self.emit(f"setp.ge.f32 {p_sat}, {a}, {_f32_hex(_TANH_SAT_THRESH_F32)};", defs=(p_sat,), uses=(a,))
    self.emit(f"selp.f32 {mag}, {_f32_hex(1.0)}, {mag1}, {p_sat};", defs=(mag,), uses=(mag1, p_sat))

    x_bits = self.new_b32()
    sign_bits = self.new_b32()
    mag_bits = self.new_b32()
    out_bits = self.new_b32()
    dst = self.new_f32()
    self.emit(f"mov.b32 {x_bits}, {x};", defs=(x_bits,), uses=(x,))
    self.emit(f"and.b32 {sign_bits}, {x_bits}, 0x80000000;", defs=(sign_bits,), uses=(x_bits,))
    self.emit(f"mov.b32 {mag_bits}, {mag};", defs=(mag_bits,), uses=(mag,))
    self.emit(f"or.b32 {out_bits}, {mag_bits}, {sign_bits};", defs=(out_bits,), uses=(mag_bits, sign_bits))
    self.emit(f"mov.b32 {dst}, {out_bits};", defs=(dst,), uses=(out_bits,))
    return dst

  def _emit_float_prim(self, op: str, args: tuple[ir.Expr, ...], t: ScalarType) -> str:
    ty = _PTX_ARITH_TYPE[t.name]
    needs_low_round = t.low_precision and op not in ("neg", "abs", "min", "max")
    if op in ("add", "sub", "mul"):
      a, b = self.expr(args[0]), self.expr(args[1])
      ckey = ("fprim", op, t.name, (a, b) if op == "sub" else (min(a, b), max(a, b)))
      cached = self._cse.get(ckey)
      if cached is not None:
        return cached
      dst = self.new_reg(t)
      self.emit(f"{op}.{ty} {dst}, {a}, {b};", defs=(dst,), uses=(a, b))
      if needs_low_round:
        dst = self._round_low_precision(dst, t)
      self._cse[ckey] = dst
      return dst
    elif op == "div":
      if (
        self.approx_math
        and ty == "f32"
        and not needs_low_round
        and isinstance(args[1], ir.Prim)
        and args[1].op == "sqrt"
      ):
        inner_r = self.expr(args[1].args[0])
        rsq_key = ("fprim", "rsqrt", t.name, inner_r)
        inv_r = self._cse.get(rsq_key)
        if inv_r is None:
          inv_r = self.new_reg(t)
          self.emit(f"rsqrt.approx.f32 {inv_r}, {inner_r};", defs=(inv_r,), uses=(inner_r,))
          self._cse[rsq_key] = inv_r
        if isinstance(args[0], ir.Const) and float(args[0].value) == 1.0:
          return inv_r
        a = self.expr(args[0])
        ckey = ("fprim", "mul", t.name, a, inv_r)
        cached = self._cse.get(ckey)
        if cached is not None:
          return cached
        dst = self.new_reg(t)
        self.emit(f"mul.f32 {dst}, {a}, {inv_r};", defs=(dst,), uses=(a, inv_r))
        self._cse[ckey] = dst
        return dst
      a, b = self.expr(args[0]), self.expr(args[1])
      if self.approx_math and ty == "f32" and not needs_low_round and b in self._sqrt_reg_src:
        inner_r = self._sqrt_reg_src[b]
        rsq_key = ("fprim", "rsqrt", t.name, inner_r)
        inv_r = self._cse.get(rsq_key)
        if inv_r is None:
          inv_r = self.new_reg(t)
          self.emit(f"rsqrt.approx.f32 {inv_r}, {inner_r};", defs=(inv_r,), uses=(inner_r,))
          self._cse[rsq_key] = inv_r
        if isinstance(args[0], ir.Const) and float(args[0].value) == 1.0:
          return inv_r
        ckey = ("fprim", "mul", t.name, a, inv_r)
        cached = self._cse.get(ckey)
        if cached is not None:
          return cached
        dst = self.new_reg(t)
        self.emit(f"mul.f32 {dst}, {a}, {inv_r};", defs=(dst,), uses=(a, inv_r))
        self._cse[ckey] = dst
        return dst
      ckey = ("fprim", op, t.name, a, b)
      cached = self._cse.get(ckey)
      if cached is not None:
        return cached
      dst = self.new_reg(t)
      div_op = "div.approx.f32" if (self.approx_math and ty == "f32") else f"div.rn.{ty}"
      self.emit(f"{div_op} {dst}, {a}, {b};", defs=(dst,), uses=(a, b))
      if needs_low_round:
        dst = self._round_low_precision(dst, t)
      self._cse[ckey] = dst
      return dst
    elif op == "neg":
      a = self.expr(args[0])
      ckey = ("fprim", "neg", t.name, a)
      cached = self._cse.get(ckey)
      if cached is not None:
        return cached
      dst = self.new_reg(t)
      self.emit(f"neg.{ty} {dst}, {a};", defs=(dst,), uses=(a,))
      self._cse[ckey] = dst
      return dst
    elif op == "abs":
      a = self.expr(args[0])
      dst = self.new_reg(t)
      self.emit(f"abs.{ty} {dst}, {a};", defs=(dst,), uses=(a,))
    elif op == "sqrt":
      a = self.expr(args[0])
      dst = self.new_reg(t)
      sqrt_op = "sqrt.approx.f32" if (self.approx_math and ty == "f32") else f"sqrt.rn.{ty}"
      self.emit(f"{sqrt_op} {dst}, {a};", defs=(dst,), uses=(a,))
      if self.approx_math and ty == "f32" and not needs_low_round:
        self._sqrt_reg_src[dst] = a
    elif op in ("min", "max"):
      # Exact NaN-propagating semantics matching parakeet_min_float32/parakeet_max_float32:
      # (a != a) ? a : ((b != b) ? b : (a < b ? a : b))
      a, b = self.expr(args[0]), self.expr(args[1])
      p_an, p_bn, p_cmp = self.new_pred(), self.new_pred(), self.new_pred()
      t1, t2, dst = self.new_reg(t), self.new_reg(t), self.new_reg(t)
      cmp_op = "lt" if op == "min" else "gt"
      self.emit(f"setp.{cmp_op}.{ty} {p_cmp}, {a}, {b};", defs=(p_cmp,), uses=(a, b))
      self.emit(f"selp.{ty} {t1}, {a}, {b}, {p_cmp};", defs=(t1,), uses=(a, b, p_cmp))
      self.emit(f"setp.neu.{ty} {p_bn}, {b}, {b};", defs=(p_bn,), uses=(b,))
      self.emit(f"selp.{ty} {t2}, {b}, {t1}, {p_bn};", defs=(t2,), uses=(b, t1, p_bn))
      self.emit(f"setp.neu.{ty} {p_an}, {a}, {a};", defs=(p_an,), uses=(a,))
      self.emit(f"selp.{ty} {dst}, {a}, {t2}, {p_an};", defs=(dst,), uses=(a, t2, p_an))
    elif op in ("exp", "exp2", "log", "log2", "tanh") and t.name != "float64":
      a = self.expr(args[0])
      if op == "exp":
        dst = self._emit_exp_f32(a)
      elif op == "exp2":
        dst = self._emit_exp2_f32(a)
      elif op == "log":
        dst = self._emit_log_f32(a)
      elif op == "log2":
        dst = self._emit_log2_f32(a)
      else:
        dst = self._emit_tanh_f32(a)
    else:
      raise PtxUnsupported(f"float op {op} on {t.name} falls back to NVRTC")
    if needs_low_round:
      return self._round_low_precision(dst, t)
    return dst

  def _emit_int_prim(self, op: str, args: tuple[ir.Expr, ...], t: ScalarType) -> str:
    ty = _PTX_ARITH_TYPE[t.name]
    bty = _BIT_TYPE[t.name]
    signed = t.kind == "i"
    bits = t.itemsize * 8

    if op in ("add", "sub", "min", "max"):
      a, b = self.expr(args[0]), self.expr(args[1])
      ckey = ("iprim", op, t.name, (a, b) if op == "sub" else (min(a, b), max(a, b)))
      cached = self._cse.get(ckey)
      if cached is not None:
        return cached
      dst = self.new_reg(t)
      self.emit(f"{op}.{ty} {dst}, {a}, {b};", defs=(dst,), uses=(a, b))
      self._cse[ckey] = dst
      return dst
    if op == "mul":
      a, b = self.expr(args[0]), self.expr(args[1])
      ckey = ("iprim", op, t.name, min(a, b), max(a, b))
      cached = self._cse.get(ckey)
      if cached is not None:
        return cached
      dst = self.new_reg(t)
      self.emit(f"mul.lo.{ty} {dst}, {a}, {b};", defs=(dst,), uses=(a, b))
      self._cse[ckey] = dst
      return dst
    if op == "neg":
      a = self.expr(args[0])
      dst = self.new_reg(t)
      if signed:
        self.emit(f"neg.{ty} {dst}, {a};", defs=(dst,), uses=(a,))
      else:
        zero = self.new_reg(t)
        self.emit(f"mov.{bty} {zero}, 0;", defs=(zero,))
        self.emit(f"sub.{ty} {dst}, {zero}, {a};", defs=(dst,), uses=(zero, a))
      return dst
    if op == "abs":
      a = self.expr(args[0])
      if not signed:
        return a
      dst = self.new_reg(t)
      self.emit(f"abs.{ty} {dst}, {a};", defs=(dst,), uses=(a,))
      return dst
    if op in ("bitand", "bitor", "bitxor"):
      a, b = self.expr(args[0]), self.expr(args[1])
      dst = self.new_reg(t)
      ptx_op = {"bitand": "and", "bitor": "or", "bitxor": "xor"}[op]
      self.emit(f"{ptx_op}.{bty} {dst}, {a}, {b};", defs=(dst,), uses=(a, b))
      return dst
    if op == "invert":
      a = self.expr(args[0])
      dst = self.new_reg(t)
      self.emit(f"not.{bty} {dst}, {a};", defs=(dst,), uses=(a,))
      return dst
    if op in ("lshift", "rshift"):
      a, b = self.expr(args[0]), self.expr(args[1])
      # Match parakeet_shl / parakeet_shr: out-of-range shift returns 0 (or -1 for signed negative rshift)
      p_oob = self.new_pred()
      if signed:
        p_neg, p_hi = self.new_pred(), self.new_pred()
        self.emit(f"setp.lt.{ty} {p_neg}, {b}, 0;", defs=(p_neg,), uses=(b,))
        self.emit(f"setp.ge.{ty} {p_hi}, {b}, {bits};", defs=(p_hi,), uses=(b,))
        self.emit(f"or.pred {p_oob}, {p_neg}, {p_hi};", defs=(p_oob,), uses=(p_neg, p_hi))
      else:
        self.emit(f"setp.ge.{ty} {p_oob}, {b}, {bits};", defs=(p_oob,), uses=(b,))
      # PTX shift amount must be 32-bit unsigned
      if bits == 64:
        b32 = self.new_b32()
        self.emit(f"cvt.u32.u64 {b32}, {b};", defs=(b32,), uses=(b,))
      else:
        b32 = b
      safe_b32 = self.new_b32()
      self.emit(f"selp.u32 {safe_b32}, 0, {b32}, {p_oob};", defs=(safe_b32,), uses=(b32, p_oob))
      shifted = self.new_reg(t)
      if op == "lshift":
        self.emit(f"shl.{bty} {shifted}, {a}, {safe_b32};", defs=(shifted,), uses=(a, safe_b32))
        fallback = self.new_reg(t)
        self.emit(f"mov.{bty} {fallback}, 0;", defs=(fallback,))
      else:
        self.emit(f"shr.{ty} {shifted}, {a}, {safe_b32};", defs=(shifted,), uses=(a, safe_b32))
        if signed:
          p_aneg = self.new_pred()
          fallback = self.new_reg(t)
          self.emit(f"setp.lt.{ty} {p_aneg}, {a}, 0;", defs=(p_aneg,), uses=(a,))
          self.emit(f"selp.{ty} {fallback}, -1, 0, {p_aneg};", defs=(fallback,), uses=(p_aneg,))
        else:
          fallback = self.new_reg(t)
          self.emit(f"mov.{bty} {fallback}, 0;", defs=(fallback,))
      dst = self.new_reg(t)
      self.emit(f"selp.{ty} {dst}, {fallback}, {shifted}, {p_oob};", defs=(dst,), uses=(fallback, shifted, p_oob))
      return dst
    if op in ("floordiv", "mod", "fmod"):
      return self._emit_int_divmod(op, args, t)
    if op == "popcount":
      a = self.expr(args[0])
      at = args[0].type
      dst = self.new_reg(t)
      pop32 = self.new_b32()
      if at.itemsize == 4:
        self.emit(f"popc.b32 {pop32}, {a};", defs=(pop32,), uses=(a,))
      elif at.itemsize == 8:
        self.emit(f"popc.b64 {pop32}, {a};", defs=(pop32,), uses=(a,))
      else:
        raise PtxUnsupported(f"popcount on {at.name}")
      if t.itemsize == 4:
        self.emit(f"mov.b32 {dst}, {pop32};", defs=(dst,), uses=(pop32,))
      else:
        self.emit(f"cvt.{ty}.u32 {dst}, {pop32};", defs=(dst,), uses=(pop32,))
      return dst
    if op in ("clz", "ctz"):
      a = self.expr(args[0])
      at = args[0].type
      dst = self.new_reg(t)
      cnt32 = self.new_b32()
      if at.itemsize == 4:
        src = a
        if op == "ctz":
          src = self.new_b32()
          self.emit(f"brev.b32 {src}, {a};", defs=(src,), uses=(a,))
        self.emit(f"clz.b32 {cnt32}, {src};", defs=(cnt32,), uses=(src,))
      elif at.itemsize == 8:
        src = a
        if op == "ctz":
          src = self.new_b64()
          self.emit(f"brev.b64 {src}, {a};", defs=(src,), uses=(a,))
        self.emit(f"clz.b64 {cnt32}, {src};", defs=(cnt32,), uses=(src,))
      else:
        raise PtxUnsupported(f"{op} on {at.name}")
      if t.itemsize == 4:
        self.emit(f"mov.b32 {dst}, {cnt32};", defs=(dst,), uses=(cnt32,))
      else:
        self.emit(f"cvt.{ty}.u32 {dst}, {cnt32};", defs=(dst,), uses=(cnt32,))
      return dst

    raise PtxUnsupported(f"integer op {op} falls back to NVRTC")

  def _emit_int_divmod(self, op: str, args: tuple[ir.Expr, ...], t: ScalarType) -> str:
    a, b = self.expr(args[0]), self.expr(args[1])
    ty = _PTX_ARITH_TYPE[t.name]
    bty = _BIT_TYPE[t.name]
    signed = t.kind == "i"

    if signed and t.name == "int64" and op in ("floordiv", "mod"):
      # Fast warp-uniform path for non-negative 32-bit index arithmetic (power-of-2 shift/mask or u32 div/rem),
      # preserving exact 64-bit signed Python floor-division / modulo semantics on the slow path.
      dst = self.new_reg(t)
      p_pos, p_u32, p_fast, p_pow2 = self.new_pred(), self.new_pred(), self.new_pred(), self.new_pred()
      ab_or = self.new_b64()
      a32, b32, bm1, p2_chk, res32 = (
        self.new_b32(),
        self.new_b32(),
        self.new_b32(),
        self.new_b32(),
        self.new_b32(),
      )
      l_u32 = self.new_label("L_div_u32")
      l_slow = self.new_label("L_div_slow")
      l_done = self.new_label("L_div_done")
      self.emit(f"setp.gt.s64 {p_pos}, {b}, 0;", defs=(p_pos,), uses=(b,))
      self.emit(f"or.b64 {ab_or}, {a}, {b};", defs=(ab_or,), uses=(a, b))
      self.emit(f"setp.le.u64 {p_u32}, {ab_or}, 4294967295U;", defs=(p_u32,), uses=(ab_or,))
      self.emit(f"and.pred {p_fast}, {p_pos}, {p_u32};", defs=(p_fast,), uses=(p_pos, p_u32))
      self.emit(f"@!{p_fast} bra {l_slow};", uses=(p_fast,), side_effect=True)
      self.emit(f"cvt.u32.u64 {a32}, {a};", defs=(a32,), uses=(a,))
      self.emit(f"cvt.u32.u64 {b32}, {b};", defs=(b32,), uses=(b,))
      self.emit(f"sub.u32 {bm1}, {b32}, 1;", defs=(bm1,), uses=(b32,))
      self.emit(f"and.b32 {p2_chk}, {b32}, {bm1};", defs=(p2_chk,), uses=(b32, bm1))
      self.emit(f"setp.eq.u32 {p_pow2}, {p2_chk}, 0;", defs=(p_pow2,), uses=(p2_chk,))
      self.emit(f"@!{p_pow2} bra {l_u32};", uses=(p_pow2,), side_effect=True)
      if op == "floordiv":
        sh = self.new_b32()
        self.emit(f"bfind.u32 {sh}, {b32};", defs=(sh,), uses=(b32,))
        self.emit(f"shr.u32 {res32}, {a32}, {sh};", defs=(res32,), uses=(a32, sh))
      else:
        self.emit(f"and.b32 {res32}, {a32}, {bm1};", defs=(res32,), uses=(a32, bm1))
      self.emit(f"cvt.u64.u32 {dst}, {res32};", defs=(dst,), uses=(res32,))
      self.emit(f"bra {l_done};", side_effect=True)
      self.emit_label(l_u32)
      ptx_op = "div" if op == "floordiv" else "rem"
      self.emit(f"{ptx_op}.u32 {res32}, {a32}, {b32};", defs=(res32,), uses=(a32, b32))
      self.emit(f"cvt.u64.u32 {dst}, {res32};", defs=(dst,), uses=(res32,))
      self.emit(f"bra {l_done};", side_effect=True)
      self.emit_label(l_slow)
      p_zero = self.new_pred()
      p_neg1 = self.new_pred()
      p_special = self.new_pred()
      self.emit(f"setp.eq.s64 {p_zero}, {b}, 0;", defs=(p_zero,), uses=(b,))
      self.emit(f"setp.eq.s64 {p_neg1}, {b}, -1;", defs=(p_neg1,), uses=(b,))
      self.emit(f"or.pred {p_special}, {p_zero}, {p_neg1};", defs=(p_special,), uses=(p_zero, p_neg1))
      safe_b = self.new_reg(t)
      self.emit(f"selp.s64 {safe_b}, 1, {b}, {p_special};", defs=(safe_b,), uses=(b, p_special))
      r = self.new_reg(t)
      self.emit(f"rem.s64 {r}, {a}, {safe_b};", defs=(r,), uses=(a, safe_b))
      p_rnz = self.new_pred()
      self.emit(f"setp.ne.s64 {p_rnz}, {r}, 0;", defs=(p_rnz,), uses=(r,))
      if op == "floordiv":
        q = self.new_reg(t)
        self.emit(f"div.s64 {q}, {a}, {safe_b};", defs=(q,), uses=(a, safe_b))
        xab = self.new_reg(t)
        p_diff, p_adj = self.new_pred(), self.new_pred()
        q_m1, q_adj, neg_a, q_n1 = self.new_reg(t), self.new_reg(t), self.new_reg(t), self.new_reg(t)
        self.emit(f"xor.b64 {xab}, {a}, {b};", defs=(xab,), uses=(a, b))
        self.emit(f"setp.lt.s64 {p_diff}, {xab}, 0;", defs=(p_diff,), uses=(xab,))
        self.emit(f"and.pred {p_adj}, {p_rnz}, {p_diff};", defs=(p_adj,), uses=(p_rnz, p_diff))
        self.emit(f"sub.s64 {q_m1}, {q}, 1;", defs=(q_m1,), uses=(q,))
        self.emit(f"selp.s64 {q_adj}, {q_m1}, {q}, {p_adj};", defs=(q_adj,), uses=(q_m1, q, p_adj))
        self.emit(f"neg.s64 {neg_a}, {a};", defs=(neg_a,), uses=(a,))
        self.emit(f"selp.s64 {q_n1}, {neg_a}, {q_adj}, {p_neg1};", defs=(q_n1,), uses=(neg_a, q_adj, p_neg1))
        self.emit(f"selp.s64 {dst}, 0, {q_n1}, {p_zero};", defs=(dst,), uses=(q_n1, p_zero))
      else:
        xrb = self.new_reg(t)
        p_diff, p_adj = self.new_pred(), self.new_pred()
        r_pb, r_adj = self.new_reg(t), self.new_reg(t)
        self.emit(f"xor.b64 {xrb}, {r}, {b};", defs=(xrb,), uses=(r, b))
        self.emit(f"setp.lt.s64 {p_diff}, {xrb}, 0;", defs=(p_diff,), uses=(xrb,))
        self.emit(f"and.pred {p_adj}, {p_rnz}, {p_diff};", defs=(p_adj,), uses=(p_rnz, p_diff))
        self.emit(f"add.s64 {r_pb}, {r}, {b};", defs=(r_pb,), uses=(r, b))
        self.emit(f"selp.s64 {r_adj}, {r_pb}, {r}, {p_adj};", defs=(r_adj,), uses=(r_pb, r, p_adj))
        self.emit(f"selp.s64 {dst}, 0, {r_adj}, {p_special};", defs=(dst,), uses=(r_adj, p_special))
      self.emit_label(l_done)
      return dst

    p_zero = self.new_pred()
    self.emit(f"setp.eq.{ty} {p_zero}, {b}, 0;", defs=(p_zero,), uses=(b,))

    if not signed:
      safe_b = self.new_reg(t)
      self.emit(f"selp.{ty} {safe_b}, 1, {b}, {p_zero};", defs=(safe_b,), uses=(b, p_zero))
      raw = self.new_reg(t)
      ptx_op = "div" if op == "floordiv" else "rem"
      self.emit(f"{ptx_op}.{ty} {raw}, {a}, {safe_b};", defs=(raw,), uses=(a, safe_b))
      dst = self.new_reg(t)
      self.emit(f"selp.{ty} {dst}, 0, {raw}, {p_zero};", defs=(dst,), uses=(raw, p_zero))
      return dst

    p_neg1 = self.new_pred()
    p_special = self.new_pred()
    self.emit(f"setp.eq.{ty} {p_neg1}, {b}, -1;", defs=(p_neg1,), uses=(b,))
    self.emit(f"or.pred {p_special}, {p_zero}, {p_neg1};", defs=(p_special,), uses=(p_zero, p_neg1))
    safe_b = self.new_reg(t)
    self.emit(f"selp.{ty} {safe_b}, 1, {b}, {p_special};", defs=(safe_b,), uses=(b, p_special))

    if op == "fmod":
      r = self.new_reg(t)
      self.emit(f"rem.{ty} {r}, {a}, {safe_b};", defs=(r,), uses=(a, safe_b))
      dst = self.new_reg(t)
      self.emit(f"selp.{ty} {dst}, 0, {r}, {p_special};", defs=(dst,), uses=(r, p_special))
      return dst

    r = self.new_reg(t)
    self.emit(f"rem.{ty} {r}, {a}, {safe_b};", defs=(r,), uses=(a, safe_b))
    p_rnz = self.new_pred()
    self.emit(f"setp.ne.{ty} {p_rnz}, {r}, 0;", defs=(p_rnz,), uses=(r,))

    if op == "floordiv":
      q = self.new_reg(t)
      self.emit(f"div.{ty} {q}, {a}, {safe_b};", defs=(q,), uses=(a, safe_b))
      xab = self.new_reg(t)
      p_diff, p_adj = self.new_pred(), self.new_pred()
      q_m1, q_adj = self.new_reg(t), self.new_reg(t)
      neg_a, q_n1, dst = self.new_reg(t), self.new_reg(t), self.new_reg(t)
      self.emit(f"xor.{bty} {xab}, {a}, {b};", defs=(xab,), uses=(a, b))
      self.emit(f"setp.lt.{ty} {p_diff}, {xab}, 0;", defs=(p_diff,), uses=(xab,))
      self.emit(f"and.pred {p_adj}, {p_rnz}, {p_diff};", defs=(p_adj,), uses=(p_rnz, p_diff))
      self.emit(f"sub.{ty} {q_m1}, {q}, 1;", defs=(q_m1,), uses=(q,))
      self.emit(f"selp.{ty} {q_adj}, {q_m1}, {q}, {p_adj};", defs=(q_adj,), uses=(q_m1, q, p_adj))
      self.emit(f"neg.{ty} {neg_a}, {a};", defs=(neg_a,), uses=(a,))
      self.emit(f"selp.{ty} {q_n1}, {neg_a}, {q_adj}, {p_neg1};", defs=(q_n1,), uses=(neg_a, q_adj, p_neg1))
      self.emit(f"selp.{ty} {dst}, 0, {q_n1}, {p_zero};", defs=(dst,), uses=(q_n1, p_zero))
      return dst

    # Python mod: r != 0 && ((r < 0) != (b < 0)) -> r + b
    xrb = self.new_reg(t)
    p_diff, p_adj = self.new_pred(), self.new_pred()
    r_pb, r_adj, dst = self.new_reg(t), self.new_reg(t), self.new_reg(t)
    self.emit(f"xor.{bty} {xrb}, {r}, {b};", defs=(xrb,), uses=(r, b))
    self.emit(f"setp.lt.{ty} {p_diff}, {xrb}, 0;", defs=(p_diff,), uses=(xrb,))
    self.emit(f"and.pred {p_adj}, {p_rnz}, {p_diff};", defs=(p_adj,), uses=(p_rnz, p_diff))
    self.emit(f"add.{ty} {r_pb}, {r}, {b};", defs=(r_pb,), uses=(r, b))
    self.emit(f"selp.{ty} {r_adj}, {r_pb}, {r}, {p_adj};", defs=(r_adj,), uses=(r_pb, r, p_adj))
    self.emit(f"selp.{ty} {dst}, 0, {r_adj}, {p_special};", defs=(dst,), uses=(r_adj, p_special))
    return dst

  # ---- statements ----------------------------------------------------------

  def block(self, stmts: list[ir.Stmt]) -> None:
    for s in stmts:
      self.stmt(s)

  def stmt(self, s: ir.Stmt) -> None:
    if isinstance(s, ir.Assign):
      if isinstance(s.var.type, BufType):
        raise PtxUnsupported("buffer assignment inside kernel")
      val_r = self.expr(s.value)
      dst_r = self.ensure_var_reg(s.var)
      self.emit_mov(dst_r, val_r, s.var.type)
      self._invalidate_cse_reg(dst_r)
      if val_r in self._sqrt_reg_src:
        self._sqrt_reg_src[dst_r] = self._sqrt_reg_src[val_r]
      else:
        self._sqrt_reg_src.pop(dst_r, None)
    elif isinstance(s, ir.Store):
      self._emit_store(s)
    elif isinstance(s, ir.If):
      self._emit_if(s)
    elif isinstance(s, ir.ForRange):
      self._emit_for_range(s)
    elif isinstance(s, ir.While):
      self._emit_while(s)
    elif isinstance(s, ir.Break):
      if not self._loop_stack:
        raise PtxUnsupported("break outside loop")
      self.emit(f"bra {self._loop_stack[-1][1]};", side_effect=True)
    elif isinstance(s, ir.Continue):
      if not self._loop_stack:
        raise PtxUnsupported("continue outside loop")
      self.emit(f"bra {self._loop_stack[-1][0]};", side_effect=True)
    elif isinstance(s, ir.Check):
      self._emit_check(s)
    elif isinstance(s, ir.Comment):
      pass
    elif isinstance(s, ir.ReleaseScope):
      if s.scope.owned:
        raise PtxUnsupported("non-empty ReleaseScope inside kernel")
    else:
      raise PtxUnsupported(f"unsupported statement {type(s).__name__}")

  def _emit_atomic_cas_op(self, addr: str, val: str, op: str, elt: ScalarType, *, space: str = "global") -> None:
    """Emit an ``atom.{space}.cas.{b32,b64}`` retry loop for ``op`` on ``elt``."""
    is_32 = elt.itemsize == 4
    bty = "b32" if is_32 else "b64"
    uty = "u32" if is_32 else "u64"
    new_bits = self.new_b32 if is_32 else self.new_b64
    r_old, r_ass, r_new = new_bits(), new_bits(), new_bits()
    self.emit(f"ld.{space}.{bty} {r_old}, [{addr}];", defs=(r_old,), uses=(addr,), side_effect=True)
    l_loop = self.new_label("L_cas_loop")
    l_done = self.new_label("L_cas_done")
    self.emit_label(l_loop)
    self.emit(f"mov.{bty} {r_ass}, {r_old};", defs=(r_ass,), uses=(r_old,))
    if elt.kind == "f":
      v_old = self.new_reg(elt)
      self.emit(f"mov.{bty} {v_old}, {r_ass};", defs=(v_old,), uses=(r_ass,))
    else:
      v_old = r_ass
    v_comb = self.emit_combine(op, v_old, val, elt)
    self.emit(f"mov.{bty} {r_new}, {v_comb};", defs=(r_new,), uses=(v_comb,))
    p_same = self.new_pred()
    self.emit(f"setp.eq.{uty} {p_same}, {r_new}, {r_ass};", defs=(p_same,), uses=(r_new, r_ass))
    self.emit(f"@{p_same} bra {l_done};", uses=(p_same,), side_effect=True)
    self.emit(
      f"atom.{space}.cas.{bty} {r_old}, [{addr}], {r_ass}, {r_new};",
      defs=(r_old,),
      uses=(addr, r_ass, r_new),
      side_effect=True,
    )
    p_retry = self.new_pred()
    self.emit(f"setp.ne.{uty} {p_retry}, {r_old}, {r_ass};", defs=(p_retry,), uses=(r_old, r_ass))
    self.emit(f"@{p_retry} bra {l_loop};", uses=(p_retry,), side_effect=True)
    self.emit_label(l_done)

  def emit_atomic_cas_monoid(
    self, addr: str, val: str, fold: ir.Fold, elt: ScalarType, *, space: str = "global"
  ) -> None:
    """Emit an ``atom.{space}.cas.{b32,b64}`` retry loop for a scalar associative ``Fold``."""
    info = analyze_fold_monoid(fold)
    if not info.associative or fold.carries or elt.name not in CUDA_ATOMIC_CAS_TYPES:
      raise PtxUnsupported(f"unsupported atomic monoid on {elt.name}")
    is_32 = elt.itemsize == 4
    bty = "b32" if is_32 else "b64"
    uty = "u32" if is_32 else "u64"
    new_bits = self.new_b32 if is_32 else self.new_b64
    r_old, r_ass, r_new = new_bits(), new_bits(), new_bits()
    self.emit(f"ld.{space}.{bty} {r_old}, [{addr}];", defs=(r_old,), uses=(addr,), side_effect=True)
    l_loop = self.new_label("L_mcas_loop")
    l_done = self.new_label("L_mcas_done")
    self.emit_label(l_loop)
    self.emit(f"mov.{bty} {r_ass}, {r_old};", defs=(r_ass,), uses=(r_old,))
    if elt.kind == "f":
      v_old = self.new_reg(elt)
      self.emit(f"mov.{bty} {v_old}, {r_ass};", defs=(v_old,), uses=(r_ass,))
    else:
      v_old = r_ass
    v_comb = self.emit_fold_combine_regs(fold, info, [v_old], [val])[0]
    self.emit(f"mov.{bty} {r_new}, {v_comb};", defs=(r_new,), uses=(v_comb,))
    p_same = self.new_pred()
    self.emit(f"setp.eq.{uty} {p_same}, {r_new}, {r_ass};", defs=(p_same,), uses=(r_new, r_ass))
    self.emit(f"@{p_same} bra {l_done};", uses=(p_same,), side_effect=True)
    self.emit(
      f"atom.{space}.cas.{bty} {r_old}, [{addr}], {r_ass}, {r_new};",
      defs=(r_old,),
      uses=(addr, r_ass, r_new),
      side_effect=True,
    )
    p_retry = self.new_pred()
    self.emit(f"setp.ne.{uty} {p_retry}, {r_old}, {r_ass};", defs=(p_retry,), uses=(r_old, r_ass))
    self.emit(f"@{p_retry} bra {l_loop};", uses=(p_retry,), side_effect=True)
    self.emit_label(l_done)

  def emit_atomic_at(
    self,
    addr: str,
    val: str,
    elt: ScalarType,
    atomic: str,
    atomic_fold: ir.Fold | None,
    *,
    space: str = "global",
  ) -> None:
    """Emit a ``global`` or ``shared`` atomic update at address register ``addr``."""
    if atomic == "fold" and atomic_fold is not None:
      self.emit_atomic_cas_monoid(addr, val, atomic_fold, elt, space=space)
      return
    op = canonical_atomic_op(atomic)
    if op == "add" and elt.name in CUDA_ATOMIC_ADD_TYPES:
      if space == "shared" and elt.name == "float64":
        # PTX atom.shared.add.f64 requires sm_90+; use portable atom.shared.cas.b64 on sm_80.
        self._emit_atomic_cas_op(addr, val, "add", elt, space="shared")
        return
      ptx_ty = "u64" if elt.name in ("int64", "uint64") else _PTX_ARITH_TYPE[elt.name]
      old = self.new_reg(elt)
      self.emit(f"atom.{space}.add.{ptx_ty} {old}, [{addr}], {val};", defs=(old,), uses=(addr, val), side_effect=True)
      return
    if op in ("min", "max") and elt.name in CUDA_ATOMIC_INT_TYPES:
      ptx_ty = _PTX_ARITH_TYPE[elt.name]
      old = self.new_reg(elt)
      self.emit(f"atom.{space}.{op}.{ptx_ty} {old}, [{addr}], {val};", defs=(old,), uses=(addr, val), side_effect=True)
      return
    if op in ("bitand", "bitor", "bitxor") and elt.name in CUDA_ATOMIC_INT_TYPES:
      ptx_op = {"bitand": "and", "bitor": "or", "bitxor": "xor"}[op]
      bty = _BIT_TYPE[elt.name]
      old = self.new_reg(elt)
      self.emit(f"atom.{space}.{ptx_op}.{bty} {old}, [{addr}], {val};", defs=(old,), uses=(addr, val), side_effect=True)
      return
    if op in ("min", "max", "mul") and elt.name in CUDA_ATOMIC_CAS_TYPES:
      self._emit_atomic_cas_op(addr, val, op, elt, space=space)
      return
    raise PtxUnsupported(f"unsupported atomic store {atomic} on {elt.name}")

  def _emit_store(self, s: ir.Store) -> None:
    addr = self._elem_addr(s.buf, s.index)
    elt = s.buf.type.elt
    if s.atomic:
      val = self.expr(s.value)
      if s.value.type.name != elt.name:
        val = self._emit_cast_reg(val, s.value.type, elt)
      self.emit_atomic_at(addr, val, elt, s.atomic, s.atomic_fold, space="global")
      return
    if elt.low_precision:
      # Avoid redundant f32 -> low -> f32 -> low round-trip when storing a cast from f32
      if isinstance(s.value, ir.Cast) and s.value.type.name == elt.name and s.value.arg.type.name == "float32":
        val = self.expr(s.value.arg)
      else:
        val = self.expr(s.value)
        if s.value.type.name != elt.name:
          val = self._emit_cast_reg(val, s.value.type, elt)
      packed = self._pack_low_precision(val, elt)
      self.emit(f"st.global.u16 [{addr}], {packed};", uses=(addr, packed), side_effect=True)
      return
    val = self.expr(s.value)
    if s.value.type.name != elt.name:
      val = self._emit_cast_reg(val, s.value.type, elt)
    if elt.name == "bool":
      tmp = self.new_b16()
      self.emit(f"selp.u16 {tmp}, 1, 0, {val};", defs=(tmp,), uses=(val,))
      self.emit(f"st.global.u8 [{addr}], {tmp};", uses=(addr, tmp), side_effect=True)
      return
    ptx_ty = _PTX_ARITH_TYPE.get(elt.name)
    if ptx_ty is None:
      raise PtxUnsupported(f"unsupported store type {elt.name}")
    self.emit(f"st.global.{ptx_ty} [{addr}], {val};", uses=(addr, val), side_effect=True)

  def _emit_if(self, s: ir.If) -> None:
    cond = self.expr(s.cond)
    if s.orelse:
      l_else = self.new_label("L_else")
      l_end = self.new_label("L_endif")
      self.emit(f"@!{cond} bra {l_else};", uses=(cond,), side_effect=True)
      self.block(s.then)
      self.emit(f"bra {l_end};", side_effect=True)
      self.emit_label(l_else)
      self.block(s.orelse)
      self.emit_label(l_end)
    else:
      l_end = self.new_label("L_endif")
      self.emit(f"@!{cond} bra {l_end};", uses=(cond,), side_effect=True)
      self.block(s.then)
      self.emit_label(l_end)

  def _emit_for_range(self, s: ir.ForRange) -> None:
    iv_t = s.var.type
    if iv_t.name not in ("int32", "int64"):
      raise PtxUnsupported(f"ForRange index type {iv_t.name}")
    ty = _PTX_ARITH_TYPE[iv_t.name]
    iv_r = self.ensure_var_reg(s.var)
    start_r = self.expr(s.start)
    stop_raw = self.expr(s.stop)
    if isinstance(s.stop, ir.Var):
      stop_r = self.new_reg(iv_t)
      self.emit_mov(stop_r, stop_raw, iv_t)
    else:
      stop_r = stop_raw
    if s.step is not None:
      step_raw = self.expr(s.step)
      if isinstance(s.step, ir.Var):
        step_r = self.new_reg(iv_t)
        self.emit_mov(step_r, step_raw, iv_t)
      else:
        step_r = step_raw
    else:
      step_r = None
    self.emit_mov(iv_r, start_r, iv_t)

    l_head = self.new_label("L_for_head")
    l_cont = self.new_label("L_for_cont")
    l_end = self.new_label("L_for_end")

    self.emit_label(l_head)
    p_done = self.new_pred()
    if step_r is None or (isinstance(s.step, ir.Const) and int(s.step.value) > 0):
      self.emit(f"setp.ge.{ty} {p_done}, {iv_r}, {stop_r};", defs=(p_done,), uses=(iv_r, stop_r))
    elif isinstance(s.step, ir.Const) and int(s.step.value) < 0:
      self.emit(f"setp.le.{ty} {p_done}, {iv_r}, {stop_r};", defs=(p_done,), uses=(iv_r, stop_r))
    else:
      p_pos, p_ge, p_le = self.new_pred(), self.new_pred(), self.new_pred()
      p_t1, p_neg, p_t2 = self.new_pred(), self.new_pred(), self.new_pred()
      self.emit(f"setp.gt.{ty} {p_pos}, {step_r}, 0;", defs=(p_pos,), uses=(step_r,))
      self.emit(f"setp.ge.{ty} {p_ge}, {iv_r}, {stop_r};", defs=(p_ge,), uses=(iv_r, stop_r))
      self.emit(f"setp.le.{ty} {p_le}, {iv_r}, {stop_r};", defs=(p_le,), uses=(iv_r, stop_r))
      self.emit(f"and.pred {p_t1}, {p_pos}, {p_ge};", defs=(p_t1,), uses=(p_pos, p_ge))
      self.emit(f"not.pred {p_neg}, {p_pos};", defs=(p_neg,), uses=(p_pos,))
      self.emit(f"and.pred {p_t2}, {p_neg}, {p_le};", defs=(p_t2,), uses=(p_neg, p_le))
      self.emit(f"or.pred {p_done}, {p_t1}, {p_t2};", defs=(p_done,), uses=(p_t1, p_t2))
    self.emit(f"@{p_done} bra {l_end};", uses=(p_done,), side_effect=True)

    self._loop_stack.append((l_cont, l_end))
    self.block(s.body)
    self._loop_stack.pop()

    self.emit_label(l_cont)
    if step_r is None:
      self.emit(f"add.{ty} {iv_r}, {iv_r}, 1;", defs=(iv_r,), uses=(iv_r,))
    else:
      self.emit(f"add.{ty} {iv_r}, {iv_r}, {step_r};", defs=(iv_r,), uses=(iv_r, step_r))
    self.emit(f"bra {l_head};", side_effect=True)
    self.emit_label(l_end)

  def _emit_while(self, s: ir.While) -> None:
    l_head = self.new_label("L_while_head")
    l_end = self.new_label("L_while_end")
    self.emit_label(l_head)
    self._loop_stack.append((l_head, l_end))
    self.block(s.body)
    self._loop_stack.pop()
    self.emit(f"bra {l_head};", side_effect=True)
    self.emit_label(l_end)

  def _emit_check(self, s: ir.Check) -> None:
    cond = self.expr(s.cond)
    eid = self.error_id(s.err)
    l_ok = self.new_label("L_chk_ok")
    l_ret = self.new_label("L_chk_ret")
    self.emit(f"@{cond} bra {l_ok};", uses=(cond,), side_effect=True)
    self._emit_fail_body(eid, [self._to_i64(self.expr(a), a.type) for a in s.args[:4]], l_ret)
    self.emit_label(l_ok)

  def _emit_fail_body(self, eid: int, arg_regs: list[str], l_ret: str) -> None:
    old = self.new_b32()
    zero_r = self.new_b32()
    eid_r = self.new_b32()
    p_lost = self.new_pred()
    self.emit(f"mov.b32 {zero_r}, 0;", defs=(zero_r,))
    self.emit(f"mov.b32 {eid_r}, {eid + 1};", defs=(eid_r,))
    self.emit(
      f"atom.global.cas.b32 {old}, [{self.flag_reg}], {zero_r}, {eid_r};",
      defs=(old,),
      uses=(self.flag_reg, zero_r, eid_r),
      side_effect=True,
    )
    self.emit(f"setp.ne.u32 {p_lost}, {old}, 0;", defs=(p_lost,), uses=(old,))
    self.emit(f"@{p_lost} bra {l_ret};", uses=(p_lost,), side_effect=True)
    for slot in range(4):
      if slot < len(arg_regs):
        ar = arg_regs[slot]
      else:
        ar = self.new_b64()
        self.emit(f"mov.s64 {ar}, 0;", defs=(ar,))
      off_txt = f"+{slot * 8}" if slot > 0 else ""
      self.emit(f"st.global.s64 [{self.info_reg}{off_txt}], {ar};", uses=(self.info_reg, ar), side_effect=True)
    self.emit_label(l_ret)
    if self.check_fail_label is not None:
      self.emit(f"bra {self.check_fail_label};", side_effect=True)
    else:
      self.emit("ret;", side_effect=True)

  # ---- parameter setup & warp shuffle helpers ------------------------------

  def load_params(self, scalars: list[ir.Var], bufs: list[ir.Var]) -> tuple[list[tuple[str, str]], str, str]:
    params: list[tuple[str, str]] = [(".s64", "parakeet_total"), (".s64", "parakeet_csize")]
    for v in scalars:
      pty = _PTX_PARAM_TYPE.get(v.type.name)
      if pty is None:
        raise PtxUnsupported(f"unsupported scalar param type {v.type.name}")
      params.append((pty, f"p_s_{v.uid}"))
    params.append((".u64", "parakeet_flag"))
    params.append((".u64", "parakeet_info"))
    for v in bufs:
      if v.type.elt.name not in _SCALAR_REG_CLASS:
        raise PtxUnsupported(f"unsupported buffer element type {v.type.elt.name}")
      params.append((".u64", f"p_b_{v.uid}"))

    total_r = self.new_b64()
    csize_r = self.new_b64()
    self.emit(f"ld.param.s64 {total_r}, [parakeet_total];", defs=(total_r,))
    self.emit(f"ld.param.s64 {csize_r}, [parakeet_csize];", defs=(csize_r,))

    for v in scalars:
      pname = f"p_s_{v.uid}"
      reg = self.ensure_var_reg(v)
      if v.type.name == "bool":
        tmp = self.new_b16()
        self.emit(f"ld.param.u8 {tmp}, [{pname}];", defs=(tmp,))
        self.emit(f"setp.ne.u16 {reg}, {tmp}, 0;", defs=(reg,), uses=(tmp,))
      elif v.type.low_precision:
        tmp = self.new_b16()
        self.emit(f"ld.param.u16 {tmp}, [{pname}];", defs=(tmp,))
        unpacked = self._unpack_low_precision(tmp, v.type)
        self.emit_mov(reg, unpacked, v.type)
      else:
        pty = _PTX_ARITH_TYPE[v.type.name]
        self.emit(f"ld.param.{pty} {reg}, [{pname}];", defs=(reg,))

    self.flag_reg = self.new_b64()
    self.info_reg = self.new_b64()
    self.emit(f"ld.param.u64 {self.flag_reg}, [parakeet_flag];", defs=(self.flag_reg,))
    self.emit(f"ld.param.u64 {self.info_reg}, [parakeet_info];", defs=(self.info_reg,))

    for v in bufs:
      reg = self.new_b64()
      self.buf_regs[v.uid] = reg
      self.emit(f"ld.param.u64 {reg}, [p_b_{v.uid}];", defs=(reg,))

    return params, total_r, csize_r

  def emit_shfl_down(self, src: str, delta: int, t: ScalarType) -> str:
    if t.name == "bool":
      r_in, r_out = self.new_b32(), self.new_b32()
      dst = self.new_pred()
      self.emit(f"selp.u32 {r_in}, 1, 0, {src};", defs=(r_in,), uses=(src,))
      self.emit(
        f"shfl.sync.down.b32 {r_out}, {r_in}, {delta}, 31, 0xffffffff;",
        defs=(r_out,),
        uses=(r_in,),
        side_effect=True,
      )
      self.emit(f"setp.ne.u32 {dst}, {r_out}, 0;", defs=(dst,), uses=(r_out,))
      return dst
    if t.name in ("float16", "bfloat16", "float32"):
      r_in, r_out = self.new_b32(), self.new_b32()
      dst = self.new_f32()
      self.emit(f"mov.b32 {r_in}, {src};", defs=(r_in,), uses=(src,))
      self.emit(
        f"shfl.sync.down.b32 {r_out}, {r_in}, {delta}, 31, 0xffffffff;",
        defs=(r_out,),
        uses=(r_in,),
        side_effect=True,
      )
      self.emit(f"mov.b32 {dst}, {r_out};", defs=(dst,), uses=(r_out,))
      return dst
    if t.itemsize == 4:
      dst = self.new_reg(t)
      self.emit(
        f"shfl.sync.down.b32 {dst}, {src}, {delta}, 31, 0xffffffff;",
        defs=(dst,),
        uses=(src,),
        side_effect=True,
      )
      return dst
    if t.itemsize == 8:
      lo, hi = self.new_b32(), self.new_b32()
      lo2, hi2 = self.new_b32(), self.new_b32()
      dst = self.new_reg(t)
      self.emit(f"mov.b64 {{{lo}, {hi}}}, {src};", defs=(lo, hi), uses=(src,))
      self.emit(
        f"shfl.sync.down.b32 {lo2}, {lo}, {delta}, 31, 0xffffffff;",
        defs=(lo2,),
        uses=(lo,),
        side_effect=True,
      )
      self.emit(
        f"shfl.sync.down.b32 {hi2}, {hi}, {delta}, 31, 0xffffffff;",
        defs=(hi2,),
        uses=(hi,),
        side_effect=True,
      )
      self.emit(f"mov.b64 {dst}, {{{lo2}, {hi2}}};", defs=(dst,), uses=(lo2, hi2))
      return dst
    raise PtxUnsupported(f"shfl_down unsupported for {t.name}")

  def emit_shfl_bcast(self, src: str, src_lane: int, t: ScalarType) -> str:
    if t.name == "bool":
      r_in, r_out = self.new_b32(), self.new_b32()
      dst = self.new_pred()
      self.emit(f"selp.u32 {r_in}, 1, 0, {src};", defs=(r_in,), uses=(src,))
      self.emit(
        f"shfl.sync.idx.b32 {r_out}, {r_in}, {src_lane}, 31, 0xffffffff;",
        defs=(r_out,),
        uses=(r_in,),
        side_effect=True,
      )
      self.emit(f"setp.ne.u32 {dst}, {r_out}, 0;", defs=(dst,), uses=(r_out,))
      return dst
    if t.name in ("float16", "bfloat16", "float32"):
      r_in, r_out = self.new_b32(), self.new_b32()
      dst = self.new_f32()
      self.emit(f"mov.b32 {r_in}, {src};", defs=(r_in,), uses=(src,))
      self.emit(
        f"shfl.sync.idx.b32 {r_out}, {r_in}, {src_lane}, 31, 0xffffffff;",
        defs=(r_out,),
        uses=(r_in,),
        side_effect=True,
      )
      self.emit(f"mov.b32 {dst}, {r_out};", defs=(dst,), uses=(r_out,))
      return dst
    if t.itemsize == 4:
      dst = self.new_reg(t)
      self.emit(
        f"shfl.sync.idx.b32 {dst}, {src}, {src_lane}, 31, 0xffffffff;",
        defs=(dst,),
        uses=(src,),
        side_effect=True,
      )
      return dst
    if t.itemsize == 8:
      lo, hi = self.new_b32(), self.new_b32()
      lo2, hi2 = self.new_b32(), self.new_b32()
      dst = self.new_reg(t)
      self.emit(f"mov.b64 {{{lo}, {hi}}}, {src};", defs=(lo, hi), uses=(src,))
      self.emit(
        f"shfl.sync.idx.b32 {lo2}, {lo}, {src_lane}, 31, 0xffffffff;",
        defs=(lo2,),
        uses=(lo,),
        side_effect=True,
      )
      self.emit(
        f"shfl.sync.idx.b32 {hi2}, {hi}, {src_lane}, 31, 0xffffffff;",
        defs=(hi2,),
        uses=(hi,),
        side_effect=True,
      )
      self.emit(f"mov.b64 {dst}, {{{lo2}, {hi2}}};", defs=(dst,), uses=(lo2, hi2))
      return dst
    raise PtxUnsupported(f"shfl_bcast unsupported for {t.name}")

  def emit_selp(self, pred: str, t_reg: str, f_reg: str, t: ScalarType) -> str:
    """Select between ``t_reg`` and ``f_reg`` under predicate ``pred`` (including ``bool``)."""
    if t.name == "bool":
      a, np_r, b, dst = self.new_pred(), self.new_pred(), self.new_pred(), self.new_pred()
      self.emit(f"and.pred {a}, {pred}, {t_reg};", defs=(a,), uses=(pred, t_reg))
      self.emit(f"not.pred {np_r}, {pred};", defs=(np_r,), uses=(pred,))
      self.emit(f"and.pred {b}, {np_r}, {f_reg};", defs=(b,), uses=(np_r, f_reg))
      self.emit(f"or.pred {dst}, {a}, {b};", defs=(dst,), uses=(a, b))
      return dst
    ty = _PTX_ARITH_TYPE[t.name]
    dst = self.new_reg(t)
    self.emit(f"selp.{ty} {dst}, {t_reg}, {f_reg}, {pred};", defs=(dst,), uses=(t_reg, f_reg, pred))
    return dst

  def emit_combine(self, op: str, lhs: str, rhs: str, t: ScalarType) -> str:
    if t.name == "bool":
      if op in ("and", "bitand", "min"):
        dst = self.new_pred()
        self.emit(f"and.pred {dst}, {lhs}, {rhs};", defs=(dst,), uses=(lhs, rhs))
        return dst
      if op in ("or", "bitor", "max"):
        dst = self.new_pred()
        self.emit(f"or.pred {dst}, {lhs}, {rhs};", defs=(dst,), uses=(lhs, rhs))
        return dst
      if op in ("xor", "bitxor"):
        dst = self.new_pred()
        self.emit(f"xor.pred {dst}, {lhs}, {rhs};", defs=(dst,), uses=(lhs, rhs))
        return dst
      raise PtxUnsupported(f"unsupported bool combine op {op}")
    ty = _PTX_ARITH_TYPE[t.name]
    if op == "add":
      dst = self.new_reg(t)
      self.emit(f"add.{ty} {dst}, {lhs}, {rhs};", defs=(dst,), uses=(lhs, rhs))
      return dst
    if op == "mul":
      dst = self.new_reg(t)
      if t.kind == "f":
        self.emit(f"mul.{ty} {dst}, {lhs}, {rhs};", defs=(dst,), uses=(lhs, rhs))
      else:
        self.emit(f"mul.lo.{ty} {dst}, {lhs}, {rhs};", defs=(dst,), uses=(lhs, rhs))
      return dst
    if op in ("bitand", "bitor", "bitxor", "and", "or", "xor"):
      bty = _BIT_TYPE.get(t.name)
      if bty is None:
        raise PtxUnsupported(f"bitwise combine {op} unsupported on {t.name}")
      ptx_op = {"bitand": "and", "and": "and", "bitor": "or", "or": "or", "bitxor": "xor", "xor": "xor"}[op]
      dst = self.new_reg(t)
      self.emit(f"{ptx_op}.{bty} {dst}, {lhs}, {rhs};", defs=(dst,), uses=(lhs, rhs))
      return dst
    if op in ("min", "max"):
      if t.kind == "f":
        p_an, p_bn, p_cmp = self.new_pred(), self.new_pred(), self.new_pred()
        t1, t2, dst = self.new_reg(t), self.new_reg(t), self.new_reg(t)
        cmp_op = "lt" if op == "min" else "gt"
        self.emit(f"setp.{cmp_op}.{ty} {p_cmp}, {lhs}, {rhs};", defs=(p_cmp,), uses=(lhs, rhs))
        self.emit(f"selp.{ty} {t1}, {lhs}, {rhs}, {p_cmp};", defs=(t1,), uses=(lhs, rhs, p_cmp))
        self.emit(f"setp.neu.{ty} {p_bn}, {rhs}, {rhs};", defs=(p_bn,), uses=(rhs,))
        self.emit(f"selp.{ty} {t2}, {rhs}, {t1}, {p_bn};", defs=(t2,), uses=(rhs, t1, p_bn))
        self.emit(f"setp.neu.{ty} {p_an}, {lhs}, {lhs};", defs=(p_an,), uses=(lhs,))
        self.emit(f"selp.{ty} {dst}, {lhs}, {t2}, {p_an};", defs=(dst,), uses=(lhs, t2, p_an))
        return dst
      dst = self.new_reg(t)
      self.emit(f"{op}.{ty} {dst}, {lhs}, {rhs};", defs=(dst,), uses=(lhs, rhs))
      return dst
    raise PtxUnsupported(f"unsupported warp-reduce combine op {op}")

  def emit_fold_combine_regs(
    self,
    f: ir.Fold,
    info: FoldMonoidInfo,
    acc_regs: list[str],
    rhs_regs: list[str],
    *,
    index_tiebreak: bool = False,
  ) -> list[str]:
    """Combine register-tuple ``acc_regs`` with ``rhs_regs`` under ``f``'s monoid law."""
    if info.primitive_op is not None and not f.combine and not f.carries:
      return [self.emit_combine(info.primitive_op, acc_regs[0], rhs_regs[0], f.a.type)]

    if index_tiebreak and info.is_witnessed_arg and len(acc_regs) == 2:
      a_v, a_i = acc_regs[0], acc_regs[1]
      b_v, b_i = rhs_regs[0], rhs_regs[1]
      val_t = f.a.type
      idx_t = f.carries[0].a.type
      cmp_op = "lt" if (info.witnessed_arg_op or f.op) == "argmin" else "gt"
      idx_ty = _PTX_ARITH_TYPE[idx_t.name]
      p_idx_lt = self.new_pred()
      self.emit(f"setp.lt.{idx_ty} {p_idx_lt}, {b_i}, {a_i};", defs=(p_idx_lt,), uses=(b_i, a_i))
      if val_t.kind == "f":
        ty = _PTX_ARITH_TYPE[val_t.name]
        p_an, p_bn = self.new_pred(), self.new_pred()
        p_both_nan, p_not_an, p_b_only_nan = self.new_pred(), self.new_pred(), self.new_pred()
        p_nan_tie, p_nan_win = self.new_pred(), self.new_pred()
        p_strict, p_eq, p_eq_tie, p_ord_win, p_take = (
          self.new_pred(),
          self.new_pred(),
          self.new_pred(),
          self.new_pred(),
          self.new_pred(),
        )
        self.emit(f"setp.neu.{ty} {p_an}, {a_v}, {a_v};", defs=(p_an,), uses=(a_v,))
        self.emit(f"setp.neu.{ty} {p_bn}, {b_v}, {b_v};", defs=(p_bn,), uses=(b_v,))
        self.emit(f"and.pred {p_both_nan}, {p_an}, {p_bn};", defs=(p_both_nan,), uses=(p_an, p_bn))
        self.emit(f"not.pred {p_not_an}, {p_an};", defs=(p_not_an,), uses=(p_an,))
        self.emit(f"and.pred {p_b_only_nan}, {p_bn}, {p_not_an};", defs=(p_b_only_nan,), uses=(p_bn, p_not_an))
        self.emit(f"and.pred {p_nan_tie}, {p_both_nan}, {p_idx_lt};", defs=(p_nan_tie,), uses=(p_both_nan, p_idx_lt))
        self.emit(
          f"or.pred {p_nan_win}, {p_b_only_nan}, {p_nan_tie};", defs=(p_nan_win,), uses=(p_b_only_nan, p_nan_tie)
        )
        self.emit(f"setp.{cmp_op}.{ty} {p_strict}, {b_v}, {a_v};", defs=(p_strict,), uses=(b_v, a_v))
        self.emit(f"setp.eq.{ty} {p_eq}, {b_v}, {a_v};", defs=(p_eq,), uses=(b_v, a_v))
        self.emit(f"and.pred {p_eq_tie}, {p_eq}, {p_idx_lt};", defs=(p_eq_tie,), uses=(p_eq, p_idx_lt))
        self.emit(f"or.pred {p_ord_win}, {p_strict}, {p_eq_tie};", defs=(p_ord_win,), uses=(p_strict, p_eq_tie))
        self.emit(f"or.pred {p_take}, {p_nan_win}, {p_ord_win};", defs=(p_take,), uses=(p_nan_win, p_ord_win))
      elif val_t.name == "bool":
        a_u, b_u = self.new_b32(), self.new_b32()
        self.emit(f"selp.u32 {a_u}, 1, 0, {a_v};", defs=(a_u,), uses=(a_v,))
        self.emit(f"selp.u32 {b_u}, 1, 0, {b_v};", defs=(b_u,), uses=(b_v,))
        p_strict, p_eq, p_eq_tie, p_take = self.new_pred(), self.new_pred(), self.new_pred(), self.new_pred()
        self.emit(f"setp.{cmp_op}.u32 {p_strict}, {b_u}, {a_u};", defs=(p_strict,), uses=(b_u, a_u))
        self.emit(f"setp.eq.u32 {p_eq}, {b_u}, {a_u};", defs=(p_eq,), uses=(b_u, a_u))
        self.emit(f"and.pred {p_eq_tie}, {p_eq}, {p_idx_lt};", defs=(p_eq_tie,), uses=(p_eq, p_idx_lt))
        self.emit(f"or.pred {p_take}, {p_strict}, {p_eq_tie};", defs=(p_take,), uses=(p_strict, p_eq_tie))
      else:
        ty = _PTX_ARITH_TYPE[val_t.name]
        p_strict, p_eq, p_eq_tie, p_take = self.new_pred(), self.new_pred(), self.new_pred(), self.new_pred()
        self.emit(f"setp.{cmp_op}.{ty} {p_strict}, {b_v}, {a_v};", defs=(p_strict,), uses=(b_v, a_v))
        self.emit(f"setp.eq.{ty} {p_eq}, {b_v}, {a_v};", defs=(p_eq,), uses=(b_v, a_v))
        self.emit(f"and.pred {p_eq_tie}, {p_eq}, {p_idx_lt};", defs=(p_eq_tie,), uses=(p_eq, p_idx_lt))
        self.emit(f"or.pred {p_take}, {p_strict}, {p_eq_tie};", defs=(p_take,), uses=(p_strict, p_eq_tie))
      out_v = self.emit_selp(p_take, b_v, a_v, val_t)
      out_i = self.emit_selp(p_take, b_i, a_i, idx_t)
      return [out_v, out_i]

    # General Fold + Carry combiner body
    param_vars = [f.a, f.b]
    param_regs = [acc_regs[0], rhs_regs[0]]
    for ci, cy in enumerate(f.carries):
      param_vars.extend((cy.a, cy.b))
      param_regs.extend((acc_regs[1 + ci], rhs_regs[1 + ci]))
    local_defs = defined_vars(f.combine, into_parloops=True)
    touched_uids = {v.uid for v in param_vars} | set(local_defs)
    saved = {uid: self.var_regs[uid] for uid in touched_uids if uid in self.var_regs}
    try:
      for v, r in zip(param_vars, param_regs, strict=True):
        self.var_regs[v.uid] = r
      need_zero = _has_control_flow(f.combine)
      for uid, v in sorted(local_defs.items()):
        if isinstance(v.type, BufType):
          raise PtxUnsupported("local buffer in fold combiner")
        r = self.new_reg(v.type)
        self.var_regs[uid] = r
        if need_zero:
          self.emit_zero_reg(r, v.type)
      self.block(f.combine)
      out_exprs = [f.combined, *(cy.combined for cy in f.carries)]
      out_types = [f.a.type, *(cy.a.type for cy in f.carries)]
      raw_outs: list[str] = []
      for oe, ot in zip(out_exprs, out_types, strict=True):
        r = self.expr(oe)
        if oe.type.name != ot.name:
          r = self._emit_cast_reg(r, oe.type, ot)
        raw_outs.append(r)
      # Snapshot results into fresh regs so multi-register state updates never clobber live inputs
      snap: list[str] = []
      for r, ot in zip(raw_outs, out_types, strict=True):
        nr = self.new_reg(ot)
        self.emit_mov(nr, r, ot)
        snap.append(nr)
      return snap
    finally:
      for uid in touched_uids:
        if uid in saved:
          self.var_regs[uid] = saved[uid]
        else:
          self.var_regs.pop(uid, None)

  def emit_shared_store(self, addr: str, val_reg: str, elt: ScalarType, offset: int = 0) -> None:
    """Emit a ``st.shared.*`` store of ``val_reg`` (scalar of type ``elt``) to ``[addr+offset]``."""
    addr_expr = f"{addr}+{offset}" if offset > 0 else addr
    if elt.name == "bool":
      tmp = self.new_b16()
      self.emit(f"selp.u16 {tmp}, 1, 0, {val_reg};", defs=(tmp,), uses=(val_reg,))
      self.emit(f"st.shared.u8 [{addr_expr}], {tmp};", uses=(addr, tmp), side_effect=True)
      return
    if elt.low_precision:
      packed = self._pack_low_precision(val_reg, elt)
      self.emit(f"st.shared.u16 [{addr_expr}], {packed};", uses=(addr, packed), side_effect=True)
      return
    ptx_ty = _PTX_ARITH_TYPE.get(elt.name)
    if ptx_ty is None:
      raise PtxUnsupported(f"unsupported shared store type {elt.name}")
    self.emit(f"st.shared.{ptx_ty} [{addr_expr}], {val_reg};", uses=(addr, val_reg), side_effect=True)

  def emit_shared_load(self, addr: str, elt: ScalarType, offset: int = 0) -> str:
    """Emit a ``ld.shared.*`` load of type ``elt`` from ``[addr+offset]``."""
    addr_expr = f"{addr}+{offset}" if offset > 0 else addr
    if elt.name == "bool":
      tmp = self.new_b16()
      dst = self.new_pred()
      self.emit(f"ld.shared.u8 {tmp}, [{addr_expr}];", defs=(tmp,), uses=(addr,))
      self.emit(f"setp.ne.u16 {dst}, {tmp}, 0;", defs=(dst,), uses=(tmp,))
      return dst
    if elt.low_precision:
      tmp = self.new_b16()
      self.emit(f"ld.shared.u16 {tmp}, [{addr_expr}];", defs=(tmp,), uses=(addr,))
      return self._unpack_low_precision(tmp, elt)
    ptx_ty = _PTX_ARITH_TYPE.get(elt.name)
    if ptx_ty is None:
      raise PtxUnsupported(f"unsupported shared load type {elt.name}")
    dst = self.new_reg(elt)
    self.emit(f"ld.shared.{ptx_ty} {dst}, [{addr_expr}];", defs=(dst,), uses=(addr,))
    return dst

  # ---- modern SM80 / SM90a / SM100a PTX instruction helpers ----------------

  def _to_shared_u32(self, sh_addr_r: str) -> str:
    """Narrow a 64-bit ``.shared`` state-space register to 32-bit ``.b32`` if needed."""
    if self.reg_types.get(sh_addr_r) == ".b64":
      sh32 = self.new_b32()
      self.emit(f"cvt.u32.u64 {sh32}, {sh_addr_r};", defs=(sh32,), uses=(sh_addr_r,))
      return sh32
    return sh_addr_r

  def emit_cvta_to_shared(self, generic_addr_r: str) -> str:
    """Convert a generic 64-bit pointer into a 32-bit ``.shared`` state-space address."""
    sh64 = self.new_b64()
    sh32 = self.new_b32()
    self.emit(f"cvta.to.shared.u64 {sh64}, {generic_addr_r};", defs=(sh64,), uses=(generic_addr_r,))
    self.emit(f"cvt.u32.u64 {sh32}, {sh64};", defs=(sh32,), uses=(sh64,))
    return sh32

  def emit_cp_async(self, dst_sh_r: str, src_g_r: str, nbytes: int, *, cache_op: str = "ca") -> None:
    """Emit ``cp.async.{ca,cg}.shared.global [dst], [src], nbytes;`` (``sm_80+``)."""
    if cache_op not in ("ca", "cg"):
      raise ValueError(f"cp.async cache_op must be 'ca' or 'cg', got {cache_op!r}")
    if cache_op == "cg" and nbytes != 16:
      raise ValueError(f"cp.async.cg requires nbytes == 16, got {nbytes}")
    if cache_op == "ca" and nbytes not in (4, 8, 16):
      raise ValueError(f"cp.async.ca requires nbytes in (4, 8, 16), got {nbytes}")
    sh_op = self._to_shared_u32(dst_sh_r)
    self.emit(
      f"cp.async.{cache_op}.shared.global [{sh_op}], [{src_g_r}], {nbytes};",
      uses=(sh_op, src_g_r),
      side_effect=True,
    )

  def emit_cp_async_commit(self) -> None:
    """Emit ``cp.async.commit_group;`` (``sm_80+``)."""
    self.emit("cp.async.commit_group;", side_effect=True)

  def emit_cp_async_wait(self, n: int = 0) -> None:
    """Emit ``cp.async.wait_group n;`` (``sm_80+``)."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
      raise ValueError(f"cp.async.wait_group requires non-negative integer, got {n!r}")
    self.emit(f"cp.async.wait_group {n};", side_effect=True)

  def emit_ldmatrix_x4(
    self, dst_regs: tuple[str, str, str, str] | list[str], sh_addr_r: str, *, trans: bool = False
  ) -> None:
    """Emit ``ldmatrix.sync.aligned.m8n8.x4{.trans}.shared.b16 {r0..r3}, [addr];`` (``sm_75+``)."""
    if len(dst_regs) != 4:
      raise ValueError(f"ldmatrix.x4 requires 4 destination registers, got {len(dst_regs)}")
    sh_op = self._to_shared_u32(sh_addr_r)
    op = "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16" if trans else "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
    r0, r1, r2, r3 = dst_regs
    self.emit(f"{op} {{{r0}, {r1}, {r2}, {r3}}}, [{sh_op}];", defs=(r0, r1, r2, r3), uses=(sh_op,), side_effect=True)

  def emit_stmatrix_x4(
    self, sh_addr_r: str, src_regs: tuple[str, str, str, str] | list[str], *, trans: bool = False
  ) -> None:
    """Emit ``stmatrix.sync.aligned.m8n8.x4{.trans}.shared::cta.b16 [addr], {r0..r3};`` (``sm_90a+``)."""
    if len(src_regs) != 4:
      raise ValueError(f"stmatrix.x4 requires 4 source registers, got {len(src_regs)}")
    sh_op = self._to_shared_u32(sh_addr_r)
    op = (
      "stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16"
      if trans
      else "stmatrix.sync.aligned.m8n8.x4.shared::cta.b16"
    )
    r0, r1, r2, r3 = src_regs
    self.emit(f"{op} [{sh_op}], {{{r0}, {r1}, {r2}, {r3}}};", uses=(sh_op, r0, r1, r2, r3), side_effect=True)

  def emit_mma_sync_m16n8k8_tf32(
    self,
    d_regs: tuple[str, str, str, str] | list[str],
    a_regs: tuple[str, str, str, str] | list[str],
    b_regs: tuple[str, str] | list[str],
    c_regs: tuple[str, str, str, str] | list[str],
  ) -> None:
    """Emit ``mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`` (``sm_80+``)."""
    if len(d_regs) != 4 or len(a_regs) != 4 or len(b_regs) != 2 or len(c_regs) != 4:
      raise ValueError("mma.sync.m16n8k8.tf32 requires 4 d, 4 a, 2 b, 4 c registers")
    d0, d1, d2, d3 = d_regs
    a0, a1, a2, a3 = a_regs
    b0, b1 = b_regs
    c0, c1, c2, c3 = c_regs
    self.emit(
      f"mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      f"{{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}}, {{{b0}, {b1}}}, {{{c0}, {c1}, {c2}, {c3}}};",
      defs=(d0, d1, d2, d3),
      uses=(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3),
      side_effect=True,
    )

  def emit_mma_sync_m16n8k16(
    self,
    d_regs: tuple[str, str, str, str] | list[str],
    a_regs: tuple[str, str, str, str] | list[str],
    b_regs: tuple[str, str] | list[str],
    c_regs: tuple[str, str, str, str] | list[str],
    *,
    ab_type: str = "f16",
    cd_type: str = "f32",
  ) -> None:
    """Emit ``mma.sync.aligned.m16n8k16.row.col.{cd}.{ab}.{ab}.{cd}`` (``sm_80+``)."""
    if len(d_regs) != 4 or len(a_regs) != 4 or len(b_regs) != 2 or len(c_regs) != 4:
      raise ValueError("mma.sync.m16n8k16 requires 4 d, 4 a, 2 b, 4 c registers")
    if ab_type not in ("f16", "bf16"):
      raise ValueError(f"mma.sync.m16n8k16 ab_type must be 'f16' or 'bf16', got {ab_type!r}")
    if cd_type not in ("f32", "f16") or (ab_type == "bf16" and cd_type != "f32"):
      raise ValueError(f"invalid mma.sync.m16n8k16 type pair ab={ab_type!r}, cd={cd_type!r}")
    d0, d1, d2, d3 = d_regs
    a0, a1, a2, a3 = a_regs
    b0, b1 = b_regs
    c0, c1, c2, c3 = c_regs
    self.emit(
      f"mma.sync.aligned.m16n8k16.row.col.{cd_type}.{ab_type}.{ab_type}.{cd_type} "
      f"{{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}}, {{{b0}, {b1}}}, {{{c0}, {c1}, {c2}, {c3}}};",
      defs=(d0, d1, d2, d3),
      uses=(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3),
      side_effect=True,
    )

  def emit_mbarrier_init(self, mbar_r: str, count_r: str | int) -> None:
    """Emit ``mbarrier.init.shared.b64 [mbar], count;`` (``sm_80+``)."""
    sh_op = self._to_shared_u32(mbar_r)
    uses = (sh_op, count_r) if isinstance(count_r, str) else (sh_op,)
    self.emit(f"mbarrier.init.shared.b64 [{sh_op}], {count_r};", uses=uses, side_effect=True)

  def emit_mbarrier_arrive_expect_tx(self, mbar_r: str, tx_bytes_r: str | int, *, state_r: str | None = None) -> None:
    """Emit ``mbarrier.arrive.expect_tx.shared::cta.b64 dst, [mbar], tx_bytes;`` (``sm_90+``)."""
    sh_op = self._to_shared_u32(mbar_r)
    dst = state_r if state_r is not None else "_"
    defs = (state_r,) if state_r is not None else ()
    uses = (sh_op, tx_bytes_r) if isinstance(tx_bytes_r, str) else (sh_op,)
    self.emit(
      f"mbarrier.arrive.expect_tx.shared::cta.b64 {dst}, [{sh_op}], {tx_bytes_r};",
      defs=defs,
      uses=uses,
      side_effect=True,
    )

  def emit_mbarrier_test_wait_parity(self, pred_r: str, mbar_r: str, parity_r: str | int) -> None:
    """Emit ``mbarrier.test_wait.parity.shared.b64 pred, [mbar], parity;`` (``sm_80+``)."""
    sh_op = self._to_shared_u32(mbar_r)
    uses = (sh_op, parity_r) if isinstance(parity_r, str) else (sh_op,)
    self.emit(
      f"mbarrier.test_wait.parity.shared.b64 {pred_r}, [{sh_op}], {parity_r};",
      defs=(pred_r,),
      uses=uses,
      side_effect=True,
    )

  def emit_mbarrier_try_wait_parity(self, pred_r: str, mbar_r: str, parity_r: str | int) -> None:
    """Emit ``mbarrier.try_wait.parity.shared.b64 pred, [mbar], parity;`` (``sm_90+``, PTX 7.8+)."""
    sh_op = self._to_shared_u32(mbar_r)
    uses = (sh_op, parity_r) if isinstance(parity_r, str) else (sh_op,)
    self.emit(
      f"mbarrier.try_wait.parity.shared.b64 {pred_r}, [{sh_op}], {parity_r};",
      defs=(pred_r,),
      uses=uses,
      side_effect=True,
    )

  def emit_mbarrier_wait_parity(self, mbar_r: str, parity_r: str | int) -> None:
    """Emit an arch-appropriate mbarrier parity polling loop.

    Uses ``mbarrier.try_wait.parity.shared.b64`` on ``sm_90+`` (PTX ISA §9.7.15.16.19)
    and ``mbarrier.test_wait.parity.shared.b64`` on Ampere/Ada (``sm_80``/``sm_89``).
    """
    sm = _parse_sm_number(self.arch)
    lbl = self.new_label("mbar_wait")
    p_done = self.new_pred()
    self.emit(f"{lbl}:", side_effect=True)
    if sm is not None and sm >= 90:
      self.emit_mbarrier_try_wait_parity(p_done, mbar_r, parity_r)
    else:
      self.emit_mbarrier_test_wait_parity(p_done, mbar_r, parity_r)
    self.emit(f"@!{p_done} bra {lbl};", uses=(p_done,), side_effect=True)

  def emit_fence_proxy_async_shared(self) -> None:
    """Emit ``fence.proxy.async.shared::cta;`` (``sm_90+``)."""
    self.emit("fence.proxy.async.shared::cta;", side_effect=True)

  def emit_tma_load_2d(self, dst_sh_r: str, desc_r: str, mbar_r: str, coord0_r: str, coord1_r: str) -> None:
    """Emit 2D TMA tensor load ``cp.async.bulk.tensor.2d.shared::cluster.global...`` (``sm_90+``)."""
    sh_op = self._to_shared_u32(dst_sh_r)
    mbar_op = self._to_shared_u32(mbar_r)
    self.emit(
      f"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
      f"[{sh_op}], [{desc_r}, {{{coord0_r}, {coord1_r}}}], [{mbar_op}];",
      uses=(sh_op, desc_r, coord0_r, coord1_r, mbar_op),
      side_effect=True,
    )

  def emit_tma_store_2d(self, desc_r: str, src_sh_r: str, coord0_r: str, coord1_r: str) -> None:
    """Emit 2D TMA tensor store ``cp.async.bulk.tensor.2d.global.shared::cta.bulk_group`` (``sm_90+``)."""
    sh_op = self._to_shared_u32(src_sh_r)
    self.emit(
      f"cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [{desc_r}, {{{coord0_r}, {coord1_r}}}], [{sh_op}];",
      uses=(desc_r, coord0_r, coord1_r, sh_op),
      side_effect=True,
    )

  def emit_setmaxnreg(self, nregs: int, *, dec: bool = True) -> None:
    """Emit ``setmaxnreg.{dec,inc}.sync.aligned.u32 nregs;`` (``sm_90a+``)."""
    if not isinstance(nregs, int) or isinstance(nregs, bool) or nregs < 24 or nregs > 256 or nregs % 8 != 0:
      raise ValueError(f"setmaxnreg requires register count divisible by 8 in [24, 256], got {nregs!r}")
    direction = "dec" if dec else "inc"
    self.emit(f"setmaxnreg.{direction}.sync.aligned.u32 {nregs};", side_effect=True)

  def emit_wgmma_fence(self) -> None:
    """Emit ``wgmma.fence.sync.aligned;`` (``sm_90a+``)."""
    self.emit("wgmma.fence.sync.aligned;", side_effect=True)

  def emit_wgmma_commit_group(self) -> None:
    """Emit ``wgmma.commit_group.sync.aligned;`` (``sm_90a+``)."""
    self.emit("wgmma.commit_group.sync.aligned;", side_effect=True)

  def emit_wgmma_wait_group(self, n: int = 0) -> None:
    """Emit ``wgmma.wait_group.sync.aligned n;`` (``sm_90a+``)."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
      raise ValueError(f"wgmma.wait_group requires non-negative integer, got {n!r}")
    self.emit(f"wgmma.wait_group.sync.aligned {n};", side_effect=True)

  def emit_tcgen05_alloc(self, dst_sh_r: str, n_cols: int | str, *, cta_group: int = 1) -> None:
    """Emit ``tcgen05.alloc.cta_group::{1,2}.sync.aligned.shared::cta.b32 [dst], n_cols;`` (``sm_100a+``)."""
    if cta_group not in (1, 2):
      raise ValueError(f"tcgen05.alloc cta_group must be 1 or 2, got {cta_group!r}")
    if isinstance(n_cols, int) and (
      isinstance(n_cols, bool) or n_cols < 32 or n_cols > 512 or (n_cols & (n_cols - 1)) != 0
    ):
      raise ValueError(f"tcgen05.alloc n_cols must be power-of-two in [32, 512], got {n_cols!r}")
    sh_op = self._to_shared_u32(dst_sh_r)
    uses = (sh_op, n_cols) if isinstance(n_cols, str) else (sh_op,)
    self.emit(
      f"tcgen05.alloc.cta_group::{cta_group}.sync.aligned.shared::cta.b32 [{sh_op}], {n_cols};",
      uses=uses,
      side_effect=True,
    )

  def emit_tcgen05_dealloc(self, taddr_r: str, n_cols: int | str, *, cta_group: int = 1) -> None:
    """Emit ``tcgen05.dealloc.cta_group::{1,2}.sync.aligned.b32 taddr, n_cols;`` (``sm_100a+``)."""
    if cta_group not in (1, 2):
      raise ValueError(f"tcgen05.dealloc cta_group must be 1 or 2, got {cta_group!r}")
    if isinstance(n_cols, int) and (
      isinstance(n_cols, bool) or n_cols < 32 or n_cols > 512 or (n_cols & (n_cols - 1)) != 0
    ):
      raise ValueError(f"tcgen05.dealloc n_cols must be power-of-two in [32, 512], got {n_cols!r}")
    uses = (taddr_r, n_cols) if isinstance(n_cols, str) else (taddr_r,)
    self.emit(
      f"tcgen05.dealloc.cta_group::{cta_group}.sync.aligned.b32 {taddr_r}, {n_cols};",
      uses=uses,
      side_effect=True,
    )

  def emit_tcgen05_commit(self, mbar_r: str, *, cta_group: int = 1, multicast_mask_r: str | None = None) -> None:
    """Emit ``tcgen05.commit.cta_group::{1,2}.mbarrier::arrive::one.shared::cluster...`` (``sm_100a+``)."""
    if cta_group not in (1, 2):
      raise ValueError(f"tcgen05.commit cta_group must be 1 or 2, got {cta_group!r}")
    mbar_op = self._to_shared_u32(mbar_r)
    if multicast_mask_r is not None:
      self.emit(
        f"tcgen05.commit.cta_group::{cta_group}.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 "
        f"[{mbar_op}], {multicast_mask_r};",
        uses=(mbar_op, multicast_mask_r),
        side_effect=True,
      )
    else:
      self.emit(
        f"tcgen05.commit.cta_group::{cta_group}.mbarrier::arrive::one.shared::cluster.b64 [{mbar_op}];",
        uses=(mbar_op,),
        side_effect=True,
      )

  def emit_clc_try_cancel(self, dst_sh_r: str, mbar_r: str, *, multicast: bool = False) -> None:
    """Emit ``clusterlaunchcontrol.try_cancel.async...`` (``sm_100a+``)."""
    sh_op = self._to_shared_u32(dst_sh_r)
    mbar_op = self._to_shared_u32(mbar_r)
    mc = ".multicast::cluster::all" if multicast else ""
    self.emit(
      f"clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes{mc}.b128 [{sh_op}], [{mbar_op}];",
      uses=(sh_op, mbar_op),
      side_effect=True,
    )

  def emit_clc_query_cancel(self, dst_r: str, response_r: str | tuple[str, str], *, query: str = "is_canceled") -> None:
    """Emit ``clusterlaunchcontrol.query_cancel.{is_canceled,get_first_ctaid::{x,y,z}}`` (``sm_100a+``)."""
    if isinstance(response_r, tuple):
      if len(response_r) != 2:
        raise ValueError(f"response_r tuple must have 2 .b64 registers, got {len(response_r)}")
      resp_b128 = self.new_b128()
      self.emit(f"mov.b128 {resp_b128}, {{{response_r[0]}, {response_r[1]}}};", defs=(resp_b128,), uses=response_r)
    else:
      resp_b128 = response_r
    if query == "is_canceled":
      op = "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128"
    elif query in ("x", "y", "z"):
      op = f"clusterlaunchcontrol.query_cancel.get_first_ctaid::{query}.b32.b128"
    elif query in ("get_first_ctaid::x", "get_first_ctaid::y", "get_first_ctaid::z"):
      op = f"clusterlaunchcontrol.query_cancel.{query}.b32.b128"
    else:
      raise ValueError(f"unsupported clusterlaunchcontrol.query_cancel query {query!r}")
    self.emit(f"{op} {dst_r}, {resp_b128};", defs=(dst_r,), uses=(resp_b128,), side_effect=True)


# ---------------------------------------------------------------------------
# Entry generators (plain ParLoop, ColumnReduce, WarpRowReduce, SharedTile)
# ---------------------------------------------------------------------------


def _expr_has_uid(e: ir.Expr, uid: int) -> bool:
  return any(isinstance(x, ir.Var) and x.uid == uid for x in ir.walk_expr(e))


def _affine_unit_base(expr: ir.Expr, iv_uid: int, affine_vars: dict[int, ir.Expr]) -> tuple[bool, ir.Expr | None]:
  """Check whether ``expr`` is either invariant in ``iv_uid`` (returns ``(True, None)``)
  or strictly affine with coefficient +1 in ``iv_uid`` (returns ``(True, base_expr)``
  so ``expr(iv + k) == base_expr + iv + k`` for all ``k``)."""
  if isinstance(expr, ir.Var):
    if expr.uid == iv_uid:
      return True, ir.Const(0, ops.I)
    if expr.uid in affine_vars:
      return True, affine_vars[expr.uid]
    return True, None
  if isinstance(expr, ir.Const):
    return True, None
  if isinstance(expr, ir.Cast):
    if expr.type.kind in ("i", "u") and expr.arg.type.kind in ("i", "u") and expr.type.bits >= expr.arg.type.bits:
      return _affine_unit_base(expr.arg, iv_uid, affine_vars)
    if _expr_has_uid(expr, iv_uid) or any(isinstance(x, ir.Var) and x.uid in affine_vars for x in ir.walk_expr(expr)):
      return False, None
    return True, None
  if isinstance(expr, ir.Prim):
    if expr.op == "add" and len(expr.args) == 2:
      ok_a, ba = _affine_unit_base(expr.args[0], iv_uid, affine_vars)
      ok_b, bb = _affine_unit_base(expr.args[1], iv_uid, affine_vars)
      if not (ok_a and ok_b):
        return False, None
      if ba is None and bb is None:
        return True, None
      if ba is not None and bb is None:
        return True, expr.args[1] if (isinstance(ba, ir.Const) and ba.value == 0) else ops.iadd(ba, expr.args[1])
      if bb is not None and ba is None:
        return True, expr.args[0] if (isinstance(bb, ir.Const) and bb.value == 0) else ops.iadd(expr.args[0], bb)
      return False, None
    if expr.op == "sub" and len(expr.args) == 2:
      ok_a, ba = _affine_unit_base(expr.args[0], iv_uid, affine_vars)
      ok_b, bb = _affine_unit_base(expr.args[1], iv_uid, affine_vars)
      if not (ok_a and ok_b) or bb is not None:
        return False, None
      if ba is None:
        return True, None
      return True, ops.isub(ba, expr.args[1])
  if _expr_has_uid(expr, iv_uid) or any(isinstance(x, ir.Var) and x.uid in affine_vars for x in ir.walk_expr(expr)):
    return False, None
  return True, None


def _match_ptx_vec4_map(
  gs_kind: str,
  gs_iv: ir.Var,
  gs_inner: list[ir.Stmt],
  plan: KernelPlan,
) -> tuple[dict[int, ir.Expr], list[tuple[ir.Var, ir.Expr]], list[ir.Expr]] | None:
  """Return ``(affine_vars, vec_base_pairs, if_bounds)`` when ``gs_inner`` is safe to emit as a
  4-wide ``v4.f32`` vectorized grid-stride loop with a runtime 16-byte alignment guard.

  For ``gs_kind == "flat"``, also supports pure binary-search ``If(lt(gs_iv, bound), then, orelse)``
  trees (such as batched multi-tensor Adam/elementwise kernels), checking ``(bound & 3) == 0`` in
  the entry alignment mask so all 4 lanes always take the same branch.
  """
  if not plan.extra.get("disjoint_ro"):
    return None
  affine_vars: dict[int, ir.Expr] = {}
  local_assigned: set[int] = set()
  div_dims: list[ir.Expr] = []
  vec_pairs: list[tuple[ir.Var, ir.Expr]] = []
  if_bounds: list[ir.Expr] = []
  store_buf_idx: dict[int, list[tuple[int, str]]] = {}
  load_buf_idx: dict[int, list[tuple[int, str]]] = {}
  n_vec_mem = 0

  def _check_expr_no_iv(e: ir.Expr) -> bool:
    """Return True if ``e`` only uses ``gs_iv`` / ``affine_vars`` inside valid float32 Load indices."""
    nonlocal n_vec_mem
    if isinstance(e, ir.Load):
      ok, base = _affine_unit_base(e.index, gs_iv.uid, affine_vars)
      if not ok:
        return False
      if base is not None:
        if e.buf.type.elt.name != "float32":
          return False
        n_vec_mem += 1
        vec_pairs.append((e.buf, base))
        load_buf_idx.setdefault(e.buf.uid, []).append((e.buf.uid, repr(e.index)))
      return True
    if isinstance(e, ir.Var):
      return e.uid != gs_iv.uid and e.uid not in affine_vars
    if isinstance(e, ir.Const):
      return True
    if isinstance(e, ir.Prim):
      return all(_check_expr_no_iv(a) for a in e.args)
    if isinstance(e, ir.Cast):
      return _check_expr_no_iv(e.arg)
    if isinstance(e, ir.Select):
      return _check_expr_no_iv(e.cond) and _check_expr_no_iv(e.when_true) and _check_expr_no_iv(e.when_false)
    return False

  def _check_stmts(stmts: list[ir.Stmt]) -> bool:
    nonlocal n_vec_mem
    for s in stmts:
      if isinstance(s, (ir.Comment, ir.ReleaseScope)):
        continue
      if isinstance(s, ir.Assign):
        if s.var.uid in local_assigned:
          return False
        local_assigned.add(s.var.uid)
        if (
          gs_kind == "flat"
          and s.var.type.kind == "i"
          and isinstance(s.value, ir.Prim)
          and s.value.op == "floordiv"
          and isinstance(s.value.args[0], ir.Var)
          and s.value.args[0].uid == gs_iv.uid
          and (
            isinstance(s.value.args[1], ir.Const)
            or (
              isinstance(s.value.args[1], ir.Var)
              and s.value.args[1].uid not in local_assigned
              and s.value.args[1].uid != gs_iv.uid
            )
          )
        ):
          # floordiv(iv + k, D) == floordiv(iv, D) for k in 0..3 whenever (iv & 3) == 0 and (D & 3) == 0
          d_expr = s.value.args[1]
          if_bounds.append(d_expr)
          div_dims.append(d_expr)
          continue
        if s.var.type.kind == "i" and not any(isinstance(x, ir.Load) for x in ir.walk_expr(s.value)):
          ok, base = _affine_unit_base(s.value, gs_iv.uid, affine_vars)
          if ok and base is not None:
            affine_vars[s.var.uid] = base
            continue
        if not _check_expr_no_iv(s.value):
          return False
      elif isinstance(s, ir.Store):
        if s.atomic is not None or s.buf.type.elt.name != "float32":
          return False
        ok, base = _affine_unit_base(s.index, gs_iv.uid, affine_vars)
        if not ok or base is None:
          return False
        if not _check_expr_no_iv(s.value):
          return False
        n_vec_mem += 1
        vec_pairs.append((s.buf, base))
        store_buf_idx.setdefault(s.buf.uid, []).append((s.buf.uid, repr(s.index)))
      elif (
        gs_kind == "flat"
        and isinstance(s, ir.If)
        and isinstance(s.cond, ir.Prim)
        and s.cond.op == "lt"
        and isinstance(s.cond.args[0], ir.Var)
        and s.cond.args[0].uid == gs_iv.uid
        and (
          isinstance(s.cond.args[1], ir.Const)
          or (
            isinstance(s.cond.args[1], ir.Var)
            and s.cond.args[1].uid not in local_assigned
            and s.cond.args[1].uid != gs_iv.uid
          )
        )
      ):
        if_bounds.append(s.cond.args[1])
        if not _check_stmts(s.then) or not _check_stmts(s.orelse):
          return False
      else:
        return False
    return True

  if not _check_stmts(gs_inner):
    return None

  if n_vec_mem == 0:
    return None
  # If a buffer is both read and written, require every load/store on that buffer to use the exact same index
  for buid, s_list in store_buf_idx.items():
    if buid in load_buf_idx:
      if len(s_list) != 1 or any(lk != s_list[0] for lk in load_buf_idx[buid]):
        return None
  # Deduplicate (buf, base) pairs for alignment checks
  seen_align: set[tuple[int, str]] = set()
  uniq_pairs: list[tuple[ir.Var, ir.Expr]] = []
  for b, base in vec_pairs:
    key = (b.uid, repr(base))
    if key not in seen_align:
      seen_align.add(key)
      uniq_pairs.append((b, base))
  if gs_kind == "flat":
    # Require flat bases to be loop-invariant (so alignment is checked ONCE before the loop),
    # OR provably a multiple of 4 whenever the guarded divisor(s) D satisfy (D & 3) == 0.
    checked_pairs: list[tuple[ir.Var, ir.Expr]] = []
    for b, base in uniq_pairs:
      if any(isinstance(x, ir.Var) and x.uid in local_assigned for x in ir.walk_expr(base)):
        if not any(_is_mult_of_c_or_4(base, d) for d in div_dims):
          return None
        checked_pairs.append((b, ir.Const(0, ops.I)))
      else:
        checked_pairs.append((b, base))
    uniq_pairs = checked_pairs
  elif len(uniq_pairs) > 16:
    return None
  return affine_vars, uniq_pairs, if_bounds


def _emit_ptx_vec4_stmts(
  em: PtxEmitter,
  gs_iv: ir.Var,
  gs_inner: list[ir.Stmt],
  affine_vars: dict[int, ir.Expr],
) -> None:
  """Emit 4-wide vectorized PTX (``ld.global.{nc.}v4.f32`` / ``st.global.v4.f32``) for ``gs_inner``."""
  em._cse.clear()
  lane_regs: dict[int, tuple[str, str, str, str]] = {}
  load_v4_cache: dict[tuple[int, str], tuple[str, str, str, str]] = {}
  iv_r = em.ensure_var_reg(gs_iv)

  def _addr_f32_v4(buf: ir.Var, base: ir.Expr) -> str:
    base_r = em._to_i64(em.expr(base), base.type)
    idx_r = em.new_b64()
    em.emit(f"add.s64 {idx_r}, {base_r}, {iv_r};", defs=(idx_r,), uses=(base_r, iv_r))
    off_r = em.new_b64()
    em.emit(f"shl.b64 {off_r}, {idx_r}, 2;", defs=(off_r,), uses=(idx_r,))
    ptr_r = em.buf_regs[buf.uid]
    addr_r = em.new_b64()
    em.emit(f"add.u64 {addr_r}, {ptr_r}, {off_r};", defs=(addr_r,), uses=(ptr_r, off_r))
    return addr_r

  def _eval_v4(e: ir.Expr) -> tuple[str, str, str, str] | str:
    if isinstance(e, ir.Const):
      return em.expr(e)
    if isinstance(e, ir.Var):
      if e.uid in lane_regs:
        return lane_regs[e.uid]
      return em.expr(e)
    if isinstance(e, ir.Load):
      ok, base = _affine_unit_base(e.index, gs_iv.uid, affine_vars)
      assert ok
      if base is None:
        return em.expr(e)
      key = (e.buf.uid, repr(base))
      if e.buf.uid in em.ro_bufs and key in load_v4_cache:
        return load_v4_cache[key]
      addr_r = _addr_f32_v4(e.buf, base)
      r0, r1, r2, r3 = em.new_f32(), em.new_f32(), em.new_f32(), em.new_f32()
      ld_op = "ld.global.nc.v4.f32" if e.buf.uid in em.ro_bufs else "ld.global.v4.f32"
      em.emit(f"{ld_op} {{{r0}, {r1}, {r2}, {r3}}}, [{addr_r}];", defs=(r0, r1, r2, r3), uses=(addr_r,))
      tup = (r0, r1, r2, r3)
      if e.buf.uid in em.ro_bufs:
        load_v4_cache[key] = tup
      return tup
    if isinstance(e, ir.Prim):
      arg_vals = [_eval_v4(a) for a in e.args]
      if not any(isinstance(v, tuple) for v in arg_vals):
        return em.expr(e)
      out_r: list[str] = []
      for k in range(4):
        k_args = []
        for av, a in zip(arg_vals, e.args, strict=True):
          tv = ir.Var(f"_v4a_{k}", a.type)
          em.var_regs[tv.uid] = av[k] if isinstance(av, tuple) else av
          k_args.append(tv)
        out_r.append(em.expr(ir.Prim(e.op, tuple(k_args), e.type)))
      return (out_r[0], out_r[1], out_r[2], out_r[3])
    if isinstance(e, ir.Cast):
      av = _eval_v4(e.arg)
      if not isinstance(av, tuple):
        return em.expr(e)
      out_r = []
      for k in range(4):
        tv = ir.Var(f"_v4c_{k}", e.arg.type)
        em.var_regs[tv.uid] = av[k]
        out_r.append(em.expr(ir.Cast(tv, e.type)))
      return (out_r[0], out_r[1], out_r[2], out_r[3])
    if isinstance(e, ir.Select):
      cv = _eval_v4(e.cond)
      tv = _eval_v4(e.when_true)
      fv = _eval_v4(e.when_false)
      if not (isinstance(cv, tuple) or isinstance(tv, tuple) or isinstance(fv, tuple)):
        return em.expr(e)
      out_r = []
      for k in range(4):
        kc = ir.Var(f"_v4sc_{k}", e.cond.type)
        kt = ir.Var(f"_v4st_{k}", e.when_true.type)
        kf = ir.Var(f"_v4sf_{k}", e.when_false.type)
        em.var_regs[kc.uid] = cv[k] if isinstance(cv, tuple) else cv
        em.var_regs[kt.uid] = tv[k] if isinstance(tv, tuple) else tv
        em.var_regs[kf.uid] = fv[k] if isinstance(fv, tuple) else fv
        out_r.append(em.expr(ir.Select(kc, kt, kf, e.type)))
      return (out_r[0], out_r[1], out_r[2], out_r[3])
    raise PtxUnsupported(f"vec4 unsupported expr {type(e).__name__}")

  def _emit_v4_stmts(stmts: list[ir.Stmt]) -> None:
    for s in stmts:
      if isinstance(s, (ir.Comment, ir.ReleaseScope)):
        continue
      if isinstance(s, ir.Assign):
        if s.var.uid in affine_vars:
          continue
        val_r = _eval_v4(s.value)
        if isinstance(val_r, tuple):
          lane_regs[s.var.uid] = val_r
        else:
          dst_r = em.ensure_var_reg(s.var)
          em.emit_mov(dst_r, val_r, s.var.type)
      elif isinstance(s, ir.Store):
        ok, base = _affine_unit_base(s.index, gs_iv.uid, affine_vars)
        assert ok and base is not None
        val_r = _eval_v4(s.value)
        if isinstance(val_r, tuple):
          v0, v1, v2, v3 = val_r
        else:
          v0 = v1 = v2 = v3 = val_r
        addr_r = _addr_f32_v4(s.buf, base)
        em.emit(
          f"st.global.v4.f32 [{addr_r}], {{{v0}, {v1}, {v2}, {v3}}};",
          uses=(addr_r, v0, v1, v2, v3),
          side_effect=True,
        )
      elif isinstance(s, ir.If) and isinstance(s.cond, ir.Prim) and s.cond.op == "lt":
        bnd_r = em._to_i64(em.expr(s.cond.args[1]), s.cond.args[1].type)
        p_br = em.new_pred()
        l_else = em.new_label("L_v4if_else")
        l_end = em.new_label("L_v4if_end")
        em.emit(f"setp.lt.s64 {p_br}, {iv_r}, {bnd_r};", defs=(p_br,), uses=(iv_r, bnd_r))
        em.emit(f"@!{p_br} bra {l_else};", uses=(p_br,), side_effect=True)
        em._cse.clear()
        load_v4_cache.clear()
        _emit_v4_stmts(s.then)
        em.emit(f"bra {l_end};", side_effect=True)
        em.emit_label(l_else)
        load_v4_cache.clear()
        _emit_v4_stmts(s.orelse)
        em.emit_label(l_end)
        load_v4_cache.clear()

  _emit_v4_stmts(gs_inner)
  em._cse.clear()


def _emit_plain_parloop_entry(plan: KernelPlan, entry_name: str, *, arch: str = "sm_80") -> PtxEntry:
  loop = plan.loop
  if (
    loop.shared_tile is not None
    or loop.monoidal_tile is not None
    or loop.warp_reduce is not None
    or loop.block_resident is not None
    or loop.chained_scan is not None
    or loop.block_reduce is not None
    or loop.block_filter is not None
    or loop.block_scatter is not None
  ):
    raise PtxUnsupported("specialized tiled/monoidal/warp/block loop")

  from .cuda import match_grid_stride_map

  ro_bufs = (
    frozenset(v.uid for v in plan.bufs if v.uid not in plan.written) if plan.extra.get("disjoint_ro") else frozenset()
  )
  em = PtxEmitter(arch=arch, ro_bufs=ro_bufs, approx_math=bool(plan.extra.get("approx_math", False)))
  params, total_r, csize_r = em.load_params(plan.scalars, plan.bufs)

  gs = match_grid_stride_map(loop) if plan.extra.get("grid_stride") else None
  if gs is not None:
    gs_kind, gs_iv, gs_row, gs_w, gs_inner = gs
    r_cta, r_ntid, r_tid, r_ncta = em.new_b32(), em.new_b32(), em.new_b32(), em.new_b32()
    rd_prod, rd_tid, flat_r, gstride_r = em.new_b64(), em.new_b64(), em.new_b64(), em.new_b64()
    em.emit(f"mov.u32 {r_cta}, %ctaid.x;", defs=(r_cta,))
    em.emit(f"mov.u32 {r_ntid}, %ntid.x;", defs=(r_ntid,))
    em.emit(f"mov.u32 {r_tid}, %tid.x;", defs=(r_tid,))
    em.emit(f"mov.u32 {r_ncta}, %nctaid.x;", defs=(r_ncta,))
    em.emit(f"mul.wide.u32 {rd_prod}, {r_cta}, {r_ntid};", defs=(rd_prod,), uses=(r_cta, r_ntid))
    em.emit(f"cvt.u64.u32 {rd_tid}, {r_tid};", defs=(rd_tid,), uses=(r_tid,))
    em.emit(f"add.s64 {flat_r}, {rd_prod}, {rd_tid};", defs=(flat_r,), uses=(rd_prod, rd_tid))
    em.emit(f"mul.wide.u32 {gstride_r}, {r_ncta}, {r_ntid};", defs=(gstride_r,), uses=(r_ncta, r_ntid))

    gs_defined = defined_vars(gs_inner, into_parloops=True)
    skip_uids = {loop.chunk.uid, loop.start.uid, loop.stop.uid, gs_iv.uid}
    if gs_row is not None:
      skip_uids.add(gs_row.uid)
    for _uid, v in sorted(gs_defined.items()):
      if v.uid in skip_uids:
        continue
      if isinstance(v.type, BufType):
        raise PtxUnsupported("local buffer inside plain kernel")
      r = em.ensure_var_reg(v)
      em.emit_zero_reg(r, v.type)

    vec4_match = _match_ptx_vec4_map(gs_kind, gs_iv, gs_inner, plan)

    if gs_kind == "flat":
      iv_r = em.ensure_var_reg(gs_iv)
      if vec4_match is not None:
        affine_vars, uniq_pairs, if_bounds = vec4_match
        # Check loop-invariant 16-byte alignment across all vectorized buffers & If-tree bounds once before the loop
        align_or = em.new_b64()
        em.emit(f"mov.u64 {align_or}, 0;", defs=(align_or,))
        for b_var, base_e in uniq_pairs:
          ptr_r = em.buf_regs[b_var.uid]
          if isinstance(base_e, ir.Const) and base_e.value == 0:
            em.emit(f"or.b64 {align_or}, {align_or}, {ptr_r};", defs=(align_or,), uses=(align_or, ptr_r))
          else:
            br = em._to_i64(em.expr(base_e), base_e.type)
            boff = em.new_b64()
            baddr = em.new_b64()
            em.emit(f"shl.b64 {boff}, {br}, 2;", defs=(boff,), uses=(br,))
            em.emit(f"add.u64 {baddr}, {ptr_r}, {boff};", defs=(baddr,), uses=(ptr_r, boff))
            em.emit(f"or.b64 {align_or}, {align_or}, {baddr};", defs=(align_or,), uses=(align_or, baddr))
        for bnd_e in if_bounds:
          br = em._to_i64(em.expr(bnd_e), bnd_e.type)
          bsh = em.new_b64()
          em.emit(f"shl.b64 {bsh}, {br}, 2;", defs=(bsh,), uses=(br,))
          em.emit(f"or.b64 {align_or}, {align_or}, {bsh};", defs=(align_or,), uses=(align_or, bsh))
        align_lo = em.new_b64()
        p_al = em.new_pred()
        l_scalar = em.new_label("L_gsv4_scalar")
        l_v4h = em.new_label("L_gsv4_head")
        l_v4t = em.new_label("L_gsv4_tail")
        l_done = em.new_label("L_gsv4_done")
        em.emit(f"and.b64 {align_lo}, {align_or}, 15;", defs=(align_lo,), uses=(align_or,))
        em.emit(f"setp.eq.u64 {p_al}, {align_lo}, 0;", defs=(p_al,), uses=(align_lo,))
        em.emit(f"@!{p_al} bra {l_scalar};", uses=(p_al,), side_effect=True)
        lim4_r, gstride4_r = em.new_b64(), em.new_b64()
        em.emit(f"and.b64 {lim4_r}, {total_r}, -4;", defs=(lim4_r,), uses=(total_r,))
        em.emit(f"shl.b64 {iv_r}, {flat_r}, 2;", defs=(iv_r,), uses=(flat_r,))
        em.emit(f"shl.b64 {gstride4_r}, {gstride_r}, 2;", defs=(gstride4_r,), uses=(gstride_r,))
        em.emit_label(l_v4h)
        p_v4d = em.new_pred()
        em.emit(f"setp.ge.s64 {p_v4d}, {iv_r}, {lim4_r};", defs=(p_v4d,), uses=(iv_r, lim4_r))
        em.emit(f"@{p_v4d} bra {l_v4t};", uses=(p_v4d,), side_effect=True)
        _emit_ptx_vec4_stmts(em, gs_iv, gs_inner, affine_vars)
        em.emit(f"add.s64 {iv_r}, {iv_r}, {gstride4_r};", defs=(iv_r,), uses=(iv_r, gstride4_r))
        em.emit(f"bra {l_v4h};", side_effect=True)
        em.emit_label(l_v4t)
        em.emit(f"add.s64 {iv_r}, {lim4_r}, {flat_r};", defs=(iv_r,), uses=(lim4_r, flat_r))
        p_td = em.new_pred()
        em.emit(f"setp.ge.s64 {p_td}, {iv_r}, {total_r};", defs=(p_td,), uses=(iv_r, total_r))
        em.emit(f"@{p_td} bra {l_done};", uses=(p_td,), side_effect=True)
        em.block(gs_inner)
        em.emit(f"bra {l_done};", side_effect=True)
        em.emit_label(l_scalar)
        em.emit(f"mov.b64 {iv_r}, {flat_r};", defs=(iv_r,), uses=(flat_r,))
        l_head = em.new_label("L_gs_head")
        em.emit_label(l_head)
        p_done = em.new_pred()
        em.emit(f"setp.ge.s64 {p_done}, {iv_r}, {total_r};", defs=(p_done,), uses=(iv_r, total_r))
        em.emit(f"@{p_done} bra {l_done};", uses=(p_done,), side_effect=True)
        em.block(gs_inner)
        em.emit(f"add.s64 {iv_r}, {iv_r}, {gstride_r};", defs=(iv_r,), uses=(iv_r, gstride_r))
        em.emit(f"bra {l_head};", side_effect=True)
        em.emit_label(l_done)
      else:
        em.emit(f"mov.b64 {iv_r}, {flat_r};", defs=(iv_r,), uses=(flat_r,))
        l_head = em.new_label("L_gs_head")
        l_end = em.new_label("L_gs_end")
        em.emit_label(l_head)
        p_done = em.new_pred()
        em.emit(f"setp.ge.s64 {p_done}, {iv_r}, {total_r};", defs=(p_done,), uses=(iv_r, total_r))
        em.emit(f"@{p_done} bra {l_end};", uses=(p_done,), side_effect=True)
        em.block(gs_inner)
        em.emit(f"add.s64 {iv_r}, {iv_r}, {gstride_r};", defs=(iv_r,), uses=(iv_r, gstride_r))
        em.emit(f"bra {l_head};", side_effect=True)
        em.emit_label(l_end)
    else:
      assert gs_row is not None and gs_w is not None
      row_r = em.ensure_var_reg(gs_row)
      iv_r = em.ensure_var_reg(gs_iv)
      w_r = em._to_i64(em.expr(gs_w), gs_w.type)
      w_desc = _prepare_ptx_divmod_dim(em, gs_w, dim_reg=w_r)
      if vec4_match is not None:
        affine_vars, uniq_pairs, _ = vec4_match
        w_lo = em.new_b64()
        p_w4 = em.new_pred()
        l_scalar = em.new_label("L_gsc4_scalar")
        l_v4h = em.new_label("L_gsc4_head")
        l_v4t = em.new_label("L_gsc4_tail")
        l_done = em.new_label("L_gsc4_done")
        em.emit(f"and.b64 {w_lo}, {w_r}, 3;", defs=(w_lo,), uses=(w_r,))
        em.emit(f"setp.eq.u64 {p_w4}, {w_lo}, 0;", defs=(p_w4,), uses=(w_lo,))
        em.emit(f"@!{p_w4} bra {l_scalar};", uses=(p_w4,), side_effect=True)
        lim4_r, flat4_r, gstride4_r = em.new_b64(), em.new_b64(), em.new_b64()
        em.emit(f"and.b64 {lim4_r}, {total_r}, -4;", defs=(lim4_r,), uses=(total_r,))
        em.emit(f"shl.b64 {flat4_r}, {flat_r}, 2;", defs=(flat4_r,), uses=(flat_r,))
        em.emit(f"shl.b64 {gstride4_r}, {gstride_r}, 2;", defs=(gstride4_r,), uses=(gstride_r,))
        em.emit_label(l_v4h)
        p_v4d = em.new_pred()
        em.emit(f"setp.ge.s64 {p_v4d}, {flat4_r}, {lim4_r};", defs=(p_v4d,), uses=(flat4_r, lim4_r))
        em.emit(f"@{p_v4d} bra {l_v4t};", uses=(p_v4d,), side_effect=True)
        _emit_ptx_divmod_u64(em, flat4_r, w_desc, row_r, iv_r)
        # Emit row-invariant prep assigns before checking per-row 16-byte alignment
        row_prep_stmts: list[ir.Stmt] = []
        vec_body_stmts: list[ir.Stmt] = []
        row_prep_done = False
        for st in gs_inner:
          if (
            not row_prep_done
            and isinstance(st, ir.Assign)
            and st.var.uid not in affine_vars
            and not _expr_has_uid(st.value, gs_iv.uid)
            and not any(isinstance(x, ir.Load) for x in ir.walk_expr(st.value))
          ):
            row_prep_stmts.append(st)
          else:
            row_prep_done = True
            vec_body_stmts.append(st)
        if row_prep_stmts:
          em.block(row_prep_stmts)
        align_or = em.new_b64()
        em.emit(f"mov.u64 {align_or}, 0;", defs=(align_or,))
        for b_var, base_e in uniq_pairs:
          ptr_r = em.buf_regs[b_var.uid]
          br = em._to_i64(em.expr(base_e), base_e.type)
          idx0_r = em.new_b64()
          boff = em.new_b64()
          baddr = em.new_b64()
          em.emit(f"add.s64 {idx0_r}, {br}, {iv_r};", defs=(idx0_r,), uses=(br, iv_r))
          em.emit(f"shl.b64 {boff}, {idx0_r}, 2;", defs=(boff,), uses=(idx0_r,))
          em.emit(f"add.u64 {baddr}, {ptr_r}, {boff};", defs=(baddr,), uses=(ptr_r, boff))
          em.emit(f"or.b64 {align_or}, {align_or}, {baddr};", defs=(align_or,), uses=(align_or, baddr))
        align_lo = em.new_b64()
        p_al = em.new_pred()
        l_unal = em.new_label("L_gsc4_unal")
        l_next = em.new_label("L_gsc4_next")
        em.emit(f"and.b64 {align_lo}, {align_or}, 15;", defs=(align_lo,), uses=(align_or,))
        em.emit(f"setp.eq.u64 {p_al}, {align_lo}, 0;", defs=(p_al,), uses=(align_lo,))
        em.emit(f"@!{p_al} bra {l_unal};", uses=(p_al,), side_effect=True)
        _emit_ptx_vec4_stmts(em, gs_iv, vec_body_stmts, affine_vars)
        em.emit(f"bra {l_next};", side_effect=True)
        em.emit_label(l_unal)
        for _k in range(4):
          em.block(vec_body_stmts)
          if _k < 3:
            em.emit(f"add.s64 {iv_r}, {iv_r}, 1;", defs=(iv_r,), uses=(iv_r,))
        em.emit_label(l_next)
        em.emit(f"add.s64 {flat4_r}, {flat4_r}, {gstride4_r};", defs=(flat4_r,), uses=(flat4_r, gstride4_r))
        em.emit(f"bra {l_v4h};", side_effect=True)
        em.emit_label(l_v4t)
        tail_f = em.new_b64()
        em.emit(f"add.s64 {tail_f}, {lim4_r}, {flat_r};", defs=(tail_f,), uses=(lim4_r, flat_r))
        p_td = em.new_pred()
        em.emit(f"setp.ge.s64 {p_td}, {tail_f}, {total_r};", defs=(p_td,), uses=(tail_f, total_r))
        em.emit(f"@{p_td} bra {l_done};", uses=(p_td,), side_effect=True)
        _emit_ptx_divmod_u64(em, tail_f, w_desc, row_r, iv_r)
        em.block(gs_inner)
        em.emit(f"bra {l_done};", side_effect=True)
        em.emit_label(l_scalar)
        l_head = em.new_label("L_gs_head")
        em.emit_label(l_head)
        p_done = em.new_pred()
        em.emit(f"setp.ge.s64 {p_done}, {flat_r}, {total_r};", defs=(p_done,), uses=(flat_r, total_r))
        em.emit(f"@{p_done} bra {l_done};", uses=(p_done,), side_effect=True)
        _emit_ptx_divmod_u64(em, flat_r, w_desc, row_r, iv_r)
        em.block(gs_inner)
        em.emit(f"add.s64 {flat_r}, {flat_r}, {gstride_r};", defs=(flat_r,), uses=(flat_r, gstride_r))
        em.emit(f"bra {l_head};", side_effect=True)
        em.emit_label(l_done)
      else:
        l_head = em.new_label("L_gs_head")
        l_end = em.new_label("L_gs_end")
        em.emit_label(l_head)
        p_done = em.new_pred()
        em.emit(f"setp.ge.s64 {p_done}, {flat_r}, {total_r};", defs=(p_done,), uses=(flat_r, total_r))
        em.emit(f"@{p_done} bra {l_end};", uses=(p_done,), side_effect=True)
        _emit_ptx_divmod_u64(em, flat_r, w_desc, row_r, iv_r)
        em.block(gs_inner)
        em.emit(f"add.s64 {flat_r}, {flat_r}, {gstride_r};", defs=(flat_r,), uses=(flat_r, gstride_r))
        em.emit(f"bra {l_head};", side_effect=True)
        em.emit_label(l_end)
    em.emit("ret;", side_effect=True)
    if em.errors != plan.errors:
      raise PtxUnsupported("error ID mismatch with CUDA plan")
    return PtxEntry(name=entry_name, params=params, reg_types=em.reg_types, insts=em.insts)

  # chunk = (long long)blockIdx.x * blockDim.x + threadIdx.x
  r_cta, r_ntid, r_tid = em.new_b32(), em.new_b32(), em.new_b32()
  rd_prod, rd_tid = em.new_b64(), em.new_b64()
  chunk_r = em.ensure_var_reg(loop.chunk)
  start_r = em.ensure_var_reg(loop.start)
  stop_r = em.ensure_var_reg(loop.stop)

  em.emit(f"mov.u32 {r_cta}, %ctaid.x;", defs=(r_cta,))
  em.emit(f"mov.u32 {r_ntid}, %ntid.x;", defs=(r_ntid,))
  em.emit(f"mov.u32 {r_tid}, %tid.x;", defs=(r_tid,))
  em.emit(f"mul.wide.u32 {rd_prod}, {r_cta}, {r_ntid};", defs=(rd_prod,), uses=(r_cta, r_ntid))
  em.emit(f"cvt.u64.u32 {rd_tid}, {r_tid};", defs=(rd_tid,), uses=(r_tid,))
  em.emit(f"add.s64 {chunk_r}, {rd_prod}, {rd_tid};", defs=(chunk_r,), uses=(rd_prod, rd_tid))
  em.emit(f"mul.lo.s64 {start_r}, {chunk_r}, {csize_r};", defs=(start_r,), uses=(chunk_r, csize_r))

  p_oob = em.new_pred()
  l_run = em.new_label("L_run")
  em.emit(f"setp.lt.s64 {p_oob}, {start_r}, {total_r};", defs=(p_oob,), uses=(start_r, total_r))
  em.emit(f"@{p_oob} bra {l_run};", uses=(p_oob,), side_effect=True)
  em.emit("ret;", side_effect=True)
  em.emit_label(l_run)

  rd_end = em.new_b64()
  em.emit(f"add.s64 {rd_end}, {start_r}, {csize_r};", defs=(rd_end,), uses=(start_r, csize_r))
  em.emit(f"min.s64 {stop_r}, {rd_end}, {total_r};", defs=(stop_r,), uses=(rd_end, total_r))

  # Zero-initialize every defined local scalar (matches CudaPlanner semantics)
  defined = defined_vars(loop.body, into_parloops=True)
  for _uid, v in sorted(defined.items()):
    if v is loop.chunk or v is loop.start or v is loop.stop:
      continue
    if isinstance(v.type, BufType):
      raise PtxUnsupported("local buffer inside plain kernel")
    r = em.ensure_var_reg(v)
    em.emit_zero_reg(r, v.type)

  em.block(loop.body)
  em.emit("ret;", side_effect=True)

  if em.errors != plan.errors:
    raise PtxUnsupported("error ID mismatch with CUDA plan")
  return PtxEntry(name=entry_name, params=params, reg_types=em.reg_types, insts=em.insts)


def _ptx_is_trivial_init(f: ir.Fold, info: FoldMonoidInfo) -> bool:
  if not info.has_safe_identity or f.init is None or not isinstance(f.init, ir.Const):
    return False
  id_c = fold_identity(info.primitive_op, f.a.type)
  return id_c is not None and f.init.value == id_c.value


def _prepare_ptx_divmod_dim(em: PtxEmitter, dim_expr: ir.Expr | None, dim_reg: str | None = None) -> tuple:
  """Precompute loop-invariant fast-divmod metadata for a positive dimension."""
  if dim_expr is not None and isinstance(dim_expr, ir.Const):
    dv = int(dim_expr.value)
    if dv <= 1:
      return ("const_one",)
    if dv & (dv - 1) == 0:
      return ("const_pow2", dv - 1, dv.bit_length() - 1)
    if dv <= 0xFFFFFFFF:
      return ("const_u32", dv)
    return ("const_u64", dv)
  d_r = dim_reg if dim_reg is not None else em._to_i64(em.expr(dim_expr), dim_expr.type)  # type: ignore[arg-type]
  p_pos = em.new_pred()
  safe_d = em.new_b64()
  em.emit(f"setp.gt.s64 {p_pos}, {d_r}, 0;", defs=(p_pos,), uses=(d_r,))
  em.emit(f"selp.s64 {safe_d}, {d_r}, 1, {p_pos};", defs=(safe_d,), uses=(d_r, p_pos))
  p_du32 = em.new_pred()
  d32 = em.new_b32()
  dm1 = em.new_b32()
  p2_chk = em.new_b32()
  p_p2raw = em.new_pred()
  p_pow2 = em.new_pred()
  sh = em.new_b32()
  em.emit(f"setp.le.u64 {p_du32}, {safe_d}, 4294967295U;", defs=(p_du32,), uses=(safe_d,))
  em.emit(f"cvt.u32.u64 {d32}, {safe_d};", defs=(d32,), uses=(safe_d,))
  em.emit(f"sub.u32 {dm1}, {d32}, 1;", defs=(dm1,), uses=(d32,))
  em.emit(f"and.b32 {p2_chk}, {d32}, {dm1};", defs=(p2_chk,), uses=(d32, dm1))
  em.emit(f"setp.eq.u32 {p_p2raw}, {p2_chk}, 0;", defs=(p_p2raw,), uses=(p2_chk,))
  em.emit(f"and.pred {p_pow2}, {p_p2raw}, {p_du32};", defs=(p_pow2,), uses=(p_p2raw, p_du32))
  em.emit(f"bfind.u32 {sh}, {d32};", defs=(sh,), uses=(d32,))
  return ("dyn", safe_d, p_du32, d32, dm1, p_pow2, sh)


def _emit_ptx_divmod_u64(em: PtxEmitter, coord_r: str, desc: tuple, q_dst: str, rem_dst: str) -> None:
  """Emit exact unsigned ``q_dst = coord_r // d`` and ``rem_dst = coord_r % d`` for ``coord_r >= 0``."""
  kind = desc[0]
  if kind == "const_one":
    em.emit(f"mov.b64 {q_dst}, {coord_r};", defs=(q_dst,), uses=(coord_r,))
    em.emit(f"mov.s64 {rem_dst}, 0;", defs=(rem_dst,))
    return
  if kind == "const_pow2":
    _, mask, shift = desc
    em.emit(f"and.b64 {rem_dst}, {coord_r}, {mask};", defs=(rem_dst,), uses=(coord_r,))
    em.emit(f"shr.u64 {q_dst}, {coord_r}, {shift};", defs=(q_dst,), uses=(coord_r,))
    return
  if kind == "const_u64":
    _, dv = desc
    em.emit(f"div.u64 {q_dst}, {coord_r}, {dv};", defs=(q_dst,), uses=(coord_r,))
    em.emit(f"rem.u64 {rem_dst}, {coord_r}, {dv};", defs=(rem_dst,), uses=(coord_r,))
    return
  if kind == "const_u32":
    _, dv = desc
    p_c32 = em.new_pred()
    c32, q32, qd32, r32 = em.new_b32(), em.new_b32(), em.new_b32(), em.new_b32()
    l_slow = em.new_label("L_udm_slow")
    l_done = em.new_label("L_udm_done")
    em.emit(f"setp.le.u64 {p_c32}, {coord_r}, 4294967295U;", defs=(p_c32,), uses=(coord_r,))
    em.emit(f"@!{p_c32} bra {l_slow};", uses=(p_c32,), side_effect=True)
    em.emit(f"cvt.u32.u64 {c32}, {coord_r};", defs=(c32,), uses=(coord_r,))
    em.emit(f"div.u32 {q32}, {c32}, {dv};", defs=(q32,), uses=(c32,))
    em.emit(f"mul.lo.u32 {qd32}, {q32}, {dv};", defs=(qd32,), uses=(q32,))
    em.emit(f"sub.u32 {r32}, {c32}, {qd32};", defs=(r32,), uses=(c32, qd32))
    em.emit(f"cvt.u64.u32 {q_dst}, {q32};", defs=(q_dst,), uses=(q32,))
    em.emit(f"cvt.u64.u32 {rem_dst}, {r32};", defs=(rem_dst,), uses=(r32,))
    em.emit(f"bra {l_done};", side_effect=True)
    em.emit_label(l_slow)
    em.emit(f"div.u64 {q_dst}, {coord_r}, {dv};", defs=(q_dst,), uses=(coord_r,))
    em.emit(f"rem.u64 {rem_dst}, {coord_r}, {dv};", defs=(rem_dst,), uses=(coord_r,))
    em.emit_label(l_done)
    return
  # kind == "dyn"
  _, safe_d, p_du32, d32, dm1, p_pow2, sh = desc
  p_c32, p_fast = em.new_pred(), em.new_pred()
  c32, q32, qd32, r32 = em.new_b32(), em.new_b32(), em.new_b32(), em.new_b32()
  l_u32 = em.new_label("L_udm_u32")
  l_slow = em.new_label("L_udm_slow")
  l_done = em.new_label("L_udm_done")
  em.emit(f"setp.le.u64 {p_c32}, {coord_r}, 4294967295U;", defs=(p_c32,), uses=(coord_r,))
  em.emit(f"and.pred {p_fast}, {p_c32}, {p_du32};", defs=(p_fast,), uses=(p_c32, p_du32))
  em.emit(f"@!{p_fast} bra {l_slow};", uses=(p_fast,), side_effect=True)
  em.emit(f"cvt.u32.u64 {c32}, {coord_r};", defs=(c32,), uses=(coord_r,))
  em.emit(f"@!{p_pow2} bra {l_u32};", uses=(p_pow2,), side_effect=True)
  em.emit(f"and.b32 {r32}, {c32}, {dm1};", defs=(r32,), uses=(c32, dm1))
  em.emit(f"shr.u32 {q32}, {c32}, {sh};", defs=(q32,), uses=(c32, sh))
  em.emit(f"cvt.u64.u32 {q_dst}, {q32};", defs=(q_dst,), uses=(q32,))
  em.emit(f"cvt.u64.u32 {rem_dst}, {r32};", defs=(rem_dst,), uses=(r32,))
  em.emit(f"bra {l_done};", side_effect=True)
  em.emit_label(l_u32)
  em.emit(f"div.u32 {q32}, {c32}, {d32};", defs=(q32,), uses=(c32, d32))
  em.emit(f"mul.lo.u32 {qd32}, {q32}, {d32};", defs=(qd32,), uses=(q32, d32))
  em.emit(f"sub.u32 {r32}, {c32}, {qd32};", defs=(r32,), uses=(c32, qd32))
  em.emit(f"cvt.u64.u32 {q_dst}, {q32};", defs=(q_dst,), uses=(q32,))
  em.emit(f"cvt.u64.u32 {rem_dst}, {r32};", defs=(rem_dst,), uses=(r32,))
  em.emit(f"bra {l_done};", side_effect=True)
  em.emit_label(l_slow)
  em.emit(f"div.u64 {q_dst}, {coord_r}, {safe_d};", defs=(q_dst,), uses=(coord_r, safe_d))
  em.emit(f"rem.u64 {rem_dst}, {coord_r}, {safe_d};", defs=(rem_dst,), uses=(coord_r, safe_d))
  em.emit_label(l_done)


def _prepare_ptx_unravel_dims(em: PtxEmitter, shape: tuple[ir.Expr, ...]) -> list[tuple[int, tuple]]:
  """Hoist fast-divmod descriptors for ``shape[1:]`` before an unravel loop."""
  return [(ax, _prepare_ptx_divmod_dim(em, shape[ax])) for ax in reversed(range(1, len(shape)))]


def _emit_ptx_unravel(
  em: PtxEmitter,
  flat_r: str,
  indices: tuple[ir.Var, ...],
  shape: tuple[ir.Expr, ...],
  *,
  prepared: list[tuple[int, tuple]] | None = None,
) -> None:
  """Unravel non-negative 64-bit ``flat_r`` into row-major coordinates ``indices`` over ``shape``."""
  if len(indices) == 1:
    idx0_r = em.ensure_var_reg(indices[0])
    em.emit(f"mov.b64 {idx0_r}, {flat_r};", defs=(idx0_r,), uses=(flat_r,))
    return
  dims = prepared if prepared is not None else _prepare_ptx_unravel_dims(em, shape)
  coord_r = flat_r
  for ax, desc in dims:
    iv_r = em.ensure_var_reg(indices[ax])
    next_coord = em.new_b64()
    _emit_ptx_divmod_u64(em, coord_r, desc, next_coord, iv_r)
    coord_r = next_coord
  idx0_r = em.ensure_var_reg(indices[0])
  em.emit(f"mov.b64 {idx0_r}, {coord_r};", defs=(idx0_r,), uses=(coord_r,))


def _flatten_row_major_red_axes(
  red_index: tuple[ir.Var, ...],
  red_shape: tuple[ir.Expr, ...],
  red_body: list[ir.Stmt],
  folds: list[ir.Fold],
) -> tuple[ir.Var, list[ir.Stmt], list[ir.Fold]] | None:
  """When a multi-axis column reduction only uses ``red_index`` via row-major flat
  expressions ``i0*D1 + i1`` or ``i0*(D1*S) + i1*S`` (e.g. ``(b*T + t)*C + col``),
  rewrite those directly in terms of a single ``flat_row`` variable so the PTX inner
  loop eliminates all per-iteration 64-bit div/mod unravels."""
  if len(red_index) != 2:
    return None
  i0, i1 = red_index
  d1 = red_shape[1]
  d1_key = repr(d1)
  idx_uids = {i0.uid, i1.uid}
  flat_v = ir.Var("col_flat_r", ops.I)

  def _mul_other(e: ir.Expr, target_uid: int) -> ir.Expr | None:
    if isinstance(e, ir.Var) and e.uid == target_uid:
      return ops.ONE
    if isinstance(e, ir.Prim) and e.op == "mul":
      if isinstance(e.args[0], ir.Var) and e.args[0].uid == target_uid:
        return e.args[1]
      if isinstance(e.args[1], ir.Var) and e.args[1].uid == target_uid:
        return e.args[0]
    return None

  def _strip_factor_d1(e: ir.Expr) -> ir.Expr | None:
    if repr(e) == d1_key:
      return ops.ONE
    if isinstance(e, ir.Prim) and e.op == "mul":
      if repr(e.args[0]) == d1_key:
        return e.args[1]
      if repr(e.args[1]) == d1_key:
        return e.args[0]
      r0 = _strip_factor_d1(e.args[0])
      if r0 is not None:
        return e.args[1] if (isinstance(r0, ir.Const) and r0.value == 1) else ops.imul(r0, e.args[1])
      r1 = _strip_factor_d1(e.args[1])
      if r1 is not None:
        return e.args[0] if (isinstance(r1, ir.Const) and r1.value == 1) else ops.imul(e.args[0], r1)
    return None

  def _rw_expr(e: ir.Expr) -> ir.Expr:
    if isinstance(e, ir.Prim) and e.op == "add":
      terms: list[ir.Expr] = []

      def _flat(x: ir.Expr) -> None:
        if isinstance(x, ir.Prim) and x.op == "add":
          _flat(x.args[0])
          _flat(x.args[1])
        else:
          terms.append(x)

      _flat(e)
      t0_idx = -1
      t1_idx = -1
      s_match: ir.Expr | None = None
      for a_i, ta in enumerate(terms):
        m0 = _mul_other(ta, i0.uid)
        if m0 is None:
          continue
        s0 = _strip_factor_d1(m0)
        if s0 is None:
          continue
        for b_i, tb in enumerate(terms):
          if b_i == a_i:
            continue
          s1 = _mul_other(tb, i1.uid)
          if s1 is not None and repr(s0) == repr(s1):
            t0_idx, t1_idx, s_match = a_i, b_i, s1
            break
        if t0_idx >= 0:
          break
      if t0_idx >= 0 and t1_idx >= 0 and s_match is not None:
        repl: ir.Expr = flat_v if (isinstance(s_match, ir.Const) and s_match.value == 1) else ops.imul(flat_v, s_match)
        rest = [_rw_expr(t) for ti, t in enumerate(terms) if ti not in (t0_idx, t1_idx)]
        acc = repl
        for r_t in rest:
          acc = ops.iadd(acc, r_t)
        return acc
      return ir.Prim("add", (_rw_expr(e.args[0]), _rw_expr(e.args[1])), e.type)
    if isinstance(e, ir.Prim):
      return ir.Prim(e.op, tuple(_rw_expr(a) for a in e.args), e.type)
    if isinstance(e, ir.Load):
      return ir.Load(e.buf, _rw_expr(e.index))
    if isinstance(e, ir.Cast):
      return ir.Cast(_rw_expr(e.arg), e.type)
    return e

  new_body: list[ir.Stmt] = []
  for st in red_body:
    if isinstance(st, ir.Assign):
      new_body.append(ir.Assign(st.var, _rw_expr(st.value)))
    elif isinstance(st, ir.Comment):
      new_body.append(st)
    else:
      return None
  new_folds = [
    replace(f, value=_rw_expr(f.value), carries=[replace(c, value=_rw_expr(c.value)) for c in f.carries]) for f in folds
  ]
  for st in new_body:
    for ex in ir.stmt_exprs(st):
      if any(isinstance(x, ir.Var) and x.uid in idx_uids for x in ir.walk_expr(ex)):
        return None
  for f in new_folds:
    for ex in (f.value, *(c.value for c in f.carries)):
      if any(isinstance(x, ir.Var) and x.uid in idx_uids for x in ir.walk_expr(ex)):
        return None
  return flat_v, new_body, new_folds


def _is_mult_of_c_or_4(expr: ir.Expr, c_expr: ir.Expr) -> bool:
  """Return True if ``expr`` is provably a multiple of 4 whenever ``(c_expr & 3) == 0``."""
  if repr(expr) == repr(c_expr):
    return True
  if isinstance(expr, ir.Const):
    return isinstance(expr.value, int) and (int(expr.value) & 3) == 0
  if isinstance(expr, ir.Cast):
    return expr.type.kind in ("i", "u") and expr.arg.type.kind in ("i", "u") and _is_mult_of_c_or_4(expr.arg, c_expr)
  if isinstance(expr, ir.Prim):
    if expr.op == "mul" and len(expr.args) == 2:
      return _is_mult_of_c_or_4(expr.args[0], c_expr) or _is_mult_of_c_or_4(expr.args[1], c_expr)
    if expr.op in ("add", "sub") and len(expr.args) == 2:
      return _is_mult_of_c_or_4(expr.args[0], c_expr) and _is_mult_of_c_or_4(expr.args[1], c_expr)
    if expr.op == "neg" and len(expr.args) == 1:
      return _is_mult_of_c_or_4(expr.args[0], c_expr)
  return False


def _split_col_red_align_guards(
  expr: ir.Expr,
  c_expr: ir.Expr,
  param_uids: frozenset[int],
) -> list[ir.Expr] | None:
  """Return loop-invariant scalar expressions whose ``(e & 3) == 0`` guarantees ``(expr & 3) == 0``
  whenever ``(c_expr & 3) == 0``, or ``None`` if ``expr`` cannot be statically/entry-guarded."""
  if _is_mult_of_c_or_4(expr, c_expr):
    return []
  terms: list[ir.Expr] = []

  def _collect(e: ir.Expr) -> None:
    if isinstance(e, ir.Prim) and e.op in ("add", "sub") and len(e.args) == 2:
      _collect(e.args[0])
      _collect(e.args[1])
    elif isinstance(e, ir.Prim) and e.op == "neg" and len(e.args) == 1:
      _collect(e.args[0])
    else:
      terms.append(e)

  _collect(expr)
  guards: list[ir.Expr] = []
  for t in terms:
    if _is_mult_of_c_or_4(t, c_expr):
      continue
    if all(
      (isinstance(x, ir.Var) and x.uid in param_uids)
      or isinstance(x, ir.Const)
      or (isinstance(x, ir.Prim) and x.op in ("add", "sub", "mul", "neg"))
      or (isinstance(x, ir.Cast) and x.type.kind in ("i", "u"))
      for x in ir.walk_expr(t)
    ):
      guards.append(t)
    else:
      return None
  return guards


def _match_col_red_vec4(
  col_var: ir.Var,
  c_expr: ir.Expr,
  step_body: list[ir.Stmt],
  step_folds: list[ir.Fold],
  param_uids: frozenset[int] = frozenset(),
) -> tuple[list[ir.Var], list[ir.Expr]] | None:
  """Check whether a column_reduce step body can be vectorized 4-wide along ``col_var``
  using 128-bit ``v4.f32`` loads and stores.

  Returns ``(vec_bufs, align_exprs)`` (float32 buffers to guard for 16-byte alignment and
  loop-invariant offset expressions to guard for 4-element alignment at kernel entry),
  or ``None`` if not eligible.
  """
  col_uid = col_var.uid
  affine_vars: dict[int, ir.Expr] = {}
  vec_bufs: list[ir.Var] = []
  vec_buf_uids: set[int] = set()
  align_exprs: list[ir.Expr] = []
  seen_align: set[str] = set()
  n_vec_mem = 0

  def _add_guards(base: ir.Expr) -> bool:
    guards = _split_col_red_align_guards(base, c_expr, param_uids)
    if guards is None:
      return False
    for g in guards:
      gk = repr(g)
      if gk not in seen_align:
        seen_align.add(gk)
        align_exprs.append(g)
    return True

  def _check_expr(e: ir.Expr) -> bool:
    nonlocal n_vec_mem
    if isinstance(e, ir.Load):
      ok, base = _affine_unit_base(e.index, col_uid, affine_vars)
      if not ok:
        return False
      if base is not None:
        if e.buf.type.elt.name != "float32" or not _add_guards(base):
          return False
        n_vec_mem += 1
        if e.buf.uid not in vec_buf_uids:
          vec_buf_uids.add(e.buf.uid)
          vec_bufs.append(e.buf)
      return True
    if isinstance(e, ir.Var):
      return e.uid != col_uid and e.uid not in affine_vars
    if isinstance(e, ir.Const):
      return True
    if isinstance(e, ir.Prim):
      return all(_check_expr(a) for a in e.args)
    if isinstance(e, ir.Cast):
      return _check_expr(e.arg)
    return False

  assigned_uids: set[int] = set()
  for s in step_body:
    if isinstance(s, (ir.Comment, ir.ReleaseScope)):
      continue
    if isinstance(s, ir.Assign):
      if s.var.uid in assigned_uids:
        return None
      assigned_uids.add(s.var.uid)
      if s.var.type.kind == "i" and not any(isinstance(x, ir.Load) for x in ir.walk_expr(s.value)):
        ok, base = _affine_unit_base(s.value, col_uid, affine_vars)
        if ok and base is not None:
          affine_vars[s.var.uid] = base
          continue
      if not _check_expr(s.value):
        return None
    elif isinstance(s, ir.Store):
      if s.atomic is not None or s.buf.type.elt.name != "float32":
        return None
      ok, base = _affine_unit_base(s.index, col_uid, affine_vars)
      if not ok or base is None or not _add_guards(base):
        return None
      if not _check_expr(s.value):
        return None
      n_vec_mem += 1
      if s.buf.uid not in vec_buf_uids:
        vec_buf_uids.add(s.buf.uid)
        vec_bufs.append(s.buf)
    else:
      return None

  for f in step_folds:
    if f.carries or not _check_expr(f.value):
      return None

  return (vec_bufs, align_exprs) if n_vec_mem > 0 else None


def _emit_col_red_vec4_step(
  em: PtxEmitter,
  col_var: ir.Var,
  col4_r: str,
  step_body: list[ir.Stmt],
  step_folds: list[ir.Fold],
  infos: list,
  v4_accs: list[list[str]],
) -> None:
  """Emit one 4-column vectorized step of ``column_reduce`` using ``v4.f32`` loads/stores."""
  col_uid = col_var.uid
  affine_vars: dict[int, ir.Expr] = {}
  v4_vars: dict[int, tuple[str, str, str, str]] = {}
  v4_ro_loads: dict[tuple[int, str], tuple[str, str, str, str]] = {}

  def _v4_addr(buf: ir.Var, base_expr: ir.Expr) -> str:
    base_ptr = em.buf_regs.get(buf.uid)
    if base_ptr is None:
      raise PtxUnsupported(f"unmapped buffer {buf.name}")
    if isinstance(base_expr, ir.Const) and base_expr.value == 0:
      idx_r = col4_r
    else:
      b_r = em._to_i64(em.expr(base_expr), base_expr.type)
      idx_r = em.new_b64()
      em.emit(f"add.s64 {idx_r}, {b_r}, {col4_r};", defs=(idx_r,), uses=(b_r, col4_r))
    off_r = em.new_b64()
    addr_r = em.new_b64()
    em.emit(f"shl.b64 {off_r}, {idx_r}, 2;", defs=(off_r,), uses=(idx_r,))
    em.emit(f"add.u64 {addr_r}, {base_ptr}, {off_r};", defs=(addr_r,), uses=(base_ptr, off_r))
    return addr_r

  def _eval_v4(e: ir.Expr) -> tuple[str, str, str, str] | str:
    if isinstance(e, ir.Const):
      return em.expr(e)
    if isinstance(e, ir.Var):
      if e.uid in v4_vars:
        return v4_vars[e.uid]
      return em.expr(e)
    if isinstance(e, ir.Load):
      ok, base = _affine_unit_base(e.index, col_uid, affine_vars)
      assert ok
      if base is None:
        return em.expr(e)
      is_ro = e.buf.uid in em.ro_bufs
      lkey = (e.buf.uid, repr(base))
      if is_ro and lkey in v4_ro_loads:
        return v4_ro_loads[lkey]
      addr_r = _v4_addr(e.buf, base)
      r0, r1, r2, r3 = em.new_f32(), em.new_f32(), em.new_f32(), em.new_f32()
      ld_op = "ld.global.nc.v4.f32" if is_ro else "ld.global.v4.f32"
      em.emit(f"{ld_op} {{{r0}, {r1}, {r2}, {r3}}}, [{addr_r}];", defs=(r0, r1, r2, r3), uses=(addr_r,))
      tup = (r0, r1, r2, r3)
      if is_ro:
        v4_ro_loads[lkey] = tup
      return tup
    if isinstance(e, ir.Prim):
      arg_vals = [_eval_v4(a) for a in e.args]
      if not any(isinstance(v, tuple) for v in arg_vals):
        return em.expr(e)
      out_r: list[str] = []
      for k in range(4):
        k_args: list[ir.Expr] = []
        for a, av in zip(e.args, arg_vals, strict=True):
          tv = ir.Var(f"_crv4_{k}", a.type)
          em.var_regs[tv.uid] = av[k] if isinstance(av, tuple) else av
          k_args.append(tv)
        out_r.append(em.expr(ir.Prim(e.op, tuple(k_args), e.type)))
      return (out_r[0], out_r[1], out_r[2], out_r[3])
    if isinstance(e, ir.Cast):
      av = _eval_v4(e.arg)
      if not isinstance(av, tuple):
        return em.expr(e)
      out_r = []
      for k in range(4):
        tv = ir.Var(f"_crv4c_{k}", e.arg.type)
        em.var_regs[tv.uid] = av[k]
        out_r.append(em.expr(ir.Cast(tv, e.type)))
      return (out_r[0], out_r[1], out_r[2], out_r[3])
    raise PtxUnsupported(f"unsupported v4 col_red expr {type(e).__name__}")

  for s in step_body:
    if isinstance(s, (ir.Comment, ir.ReleaseScope)):
      continue
    if isinstance(s, ir.Assign):
      if s.var.type.kind == "i" and not any(isinstance(x, ir.Load) for x in ir.walk_expr(s.value)):
        ok, base = _affine_unit_base(s.value, col_uid, affine_vars)
        if ok and base is not None:
          affine_vars[s.var.uid] = base
          continue
      vr = _eval_v4(s.value)
      if isinstance(vr, tuple):
        v4_vars[s.var.uid] = vr
      else:
        dst = em.ensure_var_reg(s.var)
        em.emit_mov(dst, vr, s.var.type)
    elif isinstance(s, ir.Store):
      ok, base = _affine_unit_base(s.index, col_uid, affine_vars)
      assert ok and base is not None
      addr_r = _v4_addr(s.buf, base)
      vr = _eval_v4(s.value)
      v0, v1, v2, v3 = vr if isinstance(vr, tuple) else (vr, vr, vr, vr)
      em.emit(
        f"st.global.v4.f32 [{addr_r}], {{{v0}, {v1}, {v2}, {v3}}};",
        uses=(addr_r, v0, v1, v2, v3),
        side_effect=True,
      )

  for fi, (f, info) in enumerate(zip(step_folds, infos, strict=True)):
    vr = _eval_v4(f.value)
    vals = vr if isinstance(vr, tuple) else (vr, vr, vr, vr)
    for k in range(4):
      out_k = em.emit_fold_combine_regs(f, info, [v4_accs[fi][k]], [vals[k]])
      em.emit_mov(v4_accs[fi][k], out_k[0], f.a.type)


def _emit_column_reduce_entry(plan: KernelPlan, entry_name: str, *, arch: str = "sm_80") -> PtxEntry:
  """Emit the column tile's lane mapping, generalized monoid fold body and block reduction."""
  cp = plan.loop.column_reduce
  assert cp is not None
  red = cp.reduce
  if any(isinstance(stmt, ir.Check) for stmt in ir.walk_stmts([*cp.before, *red.body])):
    raise PtxUnsupported("a failing lane cannot exit before a block barrier")
  folds = red.folds
  infos = [analyze_fold_monoid(f, red_indices=red.index, red_shape=red.shape, red_body=red.body) for f in folds]
  has_unseeded = any(not info.has_safe_identity for info in infos)

  columns, threads = column_reduce_geometry(cp)
  lanes = threads // columns
  ro_bufs = (
    frozenset(v.uid for v in plan.bufs if v.uid not in plan.written) if plan.extra.get("disjoint_ro") else frozenset()
  )
  em = PtxEmitter(arch=arch, ro_bufs=ro_bufs, approx_math=bool(plan.extra.get("approx_math", False)))
  params, _, _ = em.load_params(plan.scalars, plan.bufs)

  def coordinate(name: str) -> tuple[ir.Var, str]:
    var = ir.Var(name, ops.I)
    narrow = em.new_b32()
    reg = em.ensure_var_reg(var)
    em.emit(f"mov.u32 {narrow}, %{name}.x;", defs=(narrow,))
    em.emit(f"cvt.u64.u32 {reg}, {narrow};", defs=(reg,), uses=(narrow,))
    return var, narrow

  tid, tid32 = coordinate("tid")
  block, blk32 = coordinate("ctaid")
  tid_r = em.ensure_var_reg(tid)

  def _u32_div_const(src32: str, c: int) -> str:
    q32 = em.new_b32()
    if c == 1:
      em.emit(f"mov.b32 {q32}, {src32};", defs=(q32,), uses=(src32,))
    elif c & (c - 1) == 0:
      em.emit(f"shr.u32 {q32}, {src32}, {c.bit_length() - 1};", defs=(q32,), uses=(src32,))
    else:
      em.emit(f"div.u32 {q32}, {src32}, {c};", defs=(q32,), uses=(src32,))
    q64 = em.new_b64()
    em.emit(f"cvt.u64.u32 {q64}, {q32};", defs=(q64,), uses=(q32,))
    return q64

  def _u32_rem_const(src32: str, c: int) -> str:
    r32 = em.new_b32()
    if c == 1:
      em.emit(f"mov.u32 {r32}, 0;", defs=(r32,))
    elif c & (c - 1) == 0:
      em.emit(f"and.b32 {r32}, {src32}, {c - 1};", defs=(r32,), uses=(src32,))
    else:
      em.emit(f"rem.u32 {r32}, {src32}, {c};", defs=(r32,), uses=(src32,))
    r64 = em.new_b64()
    em.emit(f"cvt.u64.u32 {r64}, {r32};", defs=(r64,), uses=(r32,))
    return r64

  blk_col_r = _u32_div_const(blk32, cp.partitions)
  tid_col_r = _u32_rem_const(tid32, columns)
  col_r = em.ensure_var_reg(cp.column_index)
  blk_col_scaled = em.new_b64()
  if columns & (columns - 1) == 0:
    em.emit(
      f"shl.b64 {blk_col_scaled}, {blk_col_r}, {columns.bit_length() - 1};",
      defs=(blk_col_scaled,),
      uses=(blk_col_r,),
    )
  else:
    em.emit(f"mul.lo.s64 {blk_col_scaled}, {blk_col_r}, {columns};", defs=(blk_col_scaled,), uses=(blk_col_r,))
  em.emit(f"add.s64 {col_r}, {blk_col_scaled}, {tid_col_r};", defs=(col_r,), uses=(blk_col_scaled, tid_col_r))
  live = ops.cmp("lt", cp.column_index, cp.columns)
  live_r = em.expr(live)

  # Block-uniform empty-reduction check BEFORE any bar.sync 0
  empty_errs = [f.empty for f in folds if f.empty is not None]
  if empty_errs:
    eid = em.error_id(empty_errs[0])
    total_e: ir.Expr = ops.ONE
    for d in red.shape:
      total_e = ops.imul(total_e, d)
    tot_r = em._to_i64(em.expr(total_e), total_e.type)
    p_pos = em.new_pred()
    l_nonempty = em.new_label("L_col_pos")
    l_empty_ret = em.new_label("L_col_empty_ret")
    em.emit(f"setp.gt.s64 {p_pos}, {tot_r}, 0;", defs=(p_pos,), uses=(tot_r,))
    em.emit(f"@{p_pos} bra {l_nonempty};", uses=(p_pos,), side_effect=True)
    p_tid0 = em.new_pred()
    p_do_fail = em.new_pred()
    em.emit(f"setp.eq.s64 {p_tid0}, {tid_r}, 0;", defs=(p_tid0,), uses=(tid_r,))
    em.emit(f"and.pred {p_do_fail}, {p_tid0}, {live_r};", defs=(p_do_fail,), uses=(p_tid0, live_r))
    em.emit(f"@!{p_do_fail} bra {l_empty_ret};", uses=(p_do_fail,), side_effect=True)
    em._emit_fail_body(eid, [], l_empty_ret)
    em.emit_label(l_nonempty)

  # Allocate register tuples per fold: acc_regs[fi] = [main_reg, *carry_regs]
  acc_types: list[list[ScalarType]] = [[f.a.type, *(cy.a.type for cy in f.carries)] for f in folds]
  acc_regs: list[list[str]] = []
  for info, st_types in zip(infos, acc_types, strict=True):
    f_regs: list[str] = []
    for st_t in st_types:
      r = em.new_reg(st_t)
      if info.has_safe_identity:
        id_c = fold_identity(info.primitive_op, st_t)
        assert id_c is not None
        em.emit_const_into(r, id_c.value, st_t)
      else:
        em.emit_zero_reg(r, st_t)
      f_regs.append(r)
    acc_regs.append(f_regs)

  has_r = em.new_b32() if has_unseeded else ""
  if has_unseeded:
    em.emit(f"mov.b32 {has_r}, 0;", defs=(has_r,))

  declared_uids: set[int] = {cp.column_index.uid}

  def _init_locals(stmts: list[ir.Stmt], extra_skip: set[int] = frozenset()) -> None:
    for uid, v in sorted(defined_vars(stmts, into_parloops=True).items()):
      if uid in declared_uids or uid in extra_skip:
        continue
      if isinstance(v.type, BufType):
        raise PtxUnsupported("local buffer in column_reduce")
      r = em.ensure_var_reg(v)
      em.emit_zero_reg(r, v.type)

  def _emit_step_body(step_body=None, step_folds=None, extra_skip=None) -> None:
    sb = red.body if step_body is None else step_body
    sf = folds if step_folds is None else step_folds
    sk = {v.uid for v in red.index} if extra_skip is None else extra_skip
    _init_locals(sb, sk)
    em.block(sb)
    for fi, (f, info, st_types) in enumerate(zip(sf, infos, acc_types, strict=True)):
      st_exprs = [f.value, *(cy.value for cy in f.carries)]
      rhs_regs: list[str] = []
      for se, st_t in zip(st_exprs, st_types, strict=True):
        vr = em.expr(se)
        if se.type.name != st_t.name:
          vr = em._emit_cast_reg(vr, se.type, st_t)
        rhs_regs.append(vr)
      if not has_unseeded or info.has_safe_identity:
        out_regs = em.emit_fold_combine_regs(f, info, acc_regs[fi], rhs_regs)
        for ar, nr, st_t in zip(acc_regs[fi], out_regs, st_types, strict=True):
          em.emit_mov(ar, nr, st_t)
      else:
        p_has = em.new_pred()
        l_comb = em.new_label("L_col_comb")
        l_next = em.new_label("L_col_cnext")
        em.emit(f"setp.ne.u32 {p_has}, {has_r}, 0;", defs=(p_has,), uses=(has_r,))
        em.emit(f"@{p_has} bra {l_comb};", uses=(p_has,), side_effect=True)
        for ar, vr, st_t in zip(acc_regs[fi], rhs_regs, st_types, strict=True):
          em.emit_mov(ar, vr, st_t)
        em.emit(f"bra {l_next};", side_effect=True)
        em.emit_label(l_comb)
        out_regs = em.emit_fold_combine_regs(f, info, acc_regs[fi], rhs_regs)
        for ar, nr, st_t in zip(acc_regs[fi], out_regs, st_types, strict=True):
          em.emit_mov(ar, nr, st_t)
        em.emit_label(l_next)
    if has_unseeded:
      em.emit(f"mov.b32 {has_r}, 1;", defs=(has_r,))

  # Pre-compute shared memory layout for every state register (shared between v4 and scalar paths)
  scratch_decls: list[str] = []
  slot_addrs: list[list[tuple[str, int, ScalarType]]] = []
  slot_bases: list[list[str]] = []
  for fi, st_types in enumerate(acc_types):
    f_slots: list[tuple[str, int, ScalarType]] = []
    f_bases: list[str] = []
    for si, st_t in enumerate(st_types):
      slot_size = 1 if st_t.name == "bool" else (4 if st_t.low_precision else st_t.itemsize)
      align = max(slot_size, 16 if (slot_size == 4 and columns == 32) else 1)
      sym = f"scratch_{fi}_{si}"
      scratch_decls.append(f".shared .align {align} .b8 {sym}[{threads * slot_size}];")
      step = em.new_b64()
      if slot_size & (slot_size - 1) == 0:
        if slot_size == 1:
          em.emit(f"mov.b64 {step}, {tid_r};", defs=(step,), uses=(tid_r,))
        else:
          em.emit(f"shl.b64 {step}, {tid_r}, {slot_size.bit_length() - 1};", defs=(step,), uses=(tid_r,))
      else:
        em.emit(f"mul.lo.s64 {step}, {tid_r}, {slot_size};", defs=(step,), uses=(tid_r,))
      base = em.new_b64()
      addr = em.new_b64()
      em.emit(f"mov.u64 {base}, {sym};", defs=(base,))
      em.emit(f"add.u64 {addr}, {base}, {step};", defs=(addr,), uses=(base, step))
      f_slots.append((addr, slot_size, st_t))
      f_bases.append(base)
    slot_addrs.append(f_slots)
    slot_bases.append(f_bases)

  l_tree_reduce = em.new_label("L_col_tree_reduce")
  flat_opt = (
    _flatten_row_major_red_axes(red.index, red.shape, red.body, folds)
    if (cp.partitions > 1 and len(red.index) > 1)
    else None
  )

  # Optional 128-bit v4.f32 fast path (8 col-lanes x 32 row-lanes = 256 threads, same 32 cols/CTA!)
  v4_match: tuple[list[ir.Var], list[ir.Expr]] | None = None
  if (
    cp.partitions > 1
    and columns == 32
    and threads == 256
    and not cp.before
    and not has_unseeded
    and all(len(st) == 1 and st[0].name == "float32" for st in acc_types)
    and all(info.has_safe_identity for info in infos)
    and (len(red.index) == 1 or flat_opt is not None)
    and len(red.body) <= 24
  ):
    v4_body = flat_opt[1] if flat_opt is not None else red.body
    v4_folds = flat_opt[2] if flat_opt is not None else folds
    param_uids = frozenset(v.uid for v in plan.scalars)
    v4_match = _match_col_red_vec4(cp.column_index, cp.columns, v4_body, v4_folds, param_uids)

  if v4_match is not None:
    v4_vec_bufs, v4_align_exprs = v4_match
    l_col_scalar = em.new_label("L_col_scalar")
    c_lim_r = em._to_i64(em.expr(cp.columns), cp.columns.type)
    # Guard: (C & 3) == 0 && blk_col_scaled + 32 <= C && all vec_bufs 16-byte aligned && offsets 4-aligned
    c_mod4 = em.new_b64()
    blk_end_c = em.new_b64()
    p_c4 = em.new_pred()
    p_blk_in = em.new_pred()
    p_v4 = em.new_pred()
    em.emit(f"and.b64 {c_mod4}, {c_lim_r}, 3;", defs=(c_mod4,), uses=(c_lim_r,))
    em.emit(f"setp.eq.s64 {p_c4}, {c_mod4}, 0;", defs=(p_c4,), uses=(c_mod4,))
    em.emit(f"add.s64 {blk_end_c}, {blk_col_scaled}, 32;", defs=(blk_end_c,), uses=(blk_col_scaled,))
    em.emit(f"setp.le.s64 {p_blk_in}, {blk_end_c}, {c_lim_r};", defs=(p_blk_in,), uses=(blk_end_c, c_lim_r))
    em.emit(f"and.pred {p_v4}, {p_c4}, {p_blk_in};", defs=(p_v4,), uses=(p_c4, p_blk_in))
    for g_expr in v4_align_exprs:
      g_r = em._to_i64(em.expr(g_expr), g_expr.type)
      g_mod4 = em.new_b64()
      p_g4 = em.new_pred()
      em.emit(f"and.b64 {g_mod4}, {g_r}, 3;", defs=(g_mod4,), uses=(g_r,))
      em.emit(f"setp.eq.s64 {p_g4}, {g_mod4}, 0;", defs=(p_g4,), uses=(g_mod4,))
      em.emit(f"and.pred {p_v4}, {p_v4}, {p_g4};", defs=(p_v4,), uses=(p_v4, p_g4))
    for vb in v4_vec_bufs:
      bptr = em.buf_regs.get(vb.uid)
      if bptr is None:
        raise PtxUnsupported(f"unmapped buffer {vb.name}")
      al_r = em.new_b64()
      p_al = em.new_pred()
      em.emit(f"and.b64 {al_r}, {bptr}, 15;", defs=(al_r,), uses=(bptr,))
      em.emit(f"setp.eq.u64 {p_al}, {al_r}, 0;", defs=(p_al,), uses=(al_r,))
      em.emit(f"and.pred {p_v4}, {p_v4}, {p_al};", defs=(p_v4,), uses=(p_v4, p_al))
    em.emit(f"@!{p_v4} bra {l_col_scalar};", uses=(p_v4,), side_effect=True)

    # 8 contiguous 4-float column lanes x 32 row lanes
    tx4_32 = em.new_b32()
    ty32_32 = em.new_b32()
    tx4_off = em.new_b32()
    tx4_64 = em.new_b64()
    ty32_64 = em.new_b64()
    col4_r = em.new_b64()
    em.emit(f"and.b32 {tx4_32}, {tid32}, 7;", defs=(tx4_32,), uses=(tid32,))
    em.emit(f"shr.u32 {ty32_32}, {tid32}, 3;", defs=(ty32_32,), uses=(tid32,))
    em.emit(f"shl.b32 {tx4_off}, {tx4_32}, 2;", defs=(tx4_off,), uses=(tx4_32,))
    em.emit(f"cvt.u64.u32 {tx4_64}, {tx4_off};", defs=(tx4_64,), uses=(tx4_off,))
    em.emit(f"cvt.u64.u32 {ty32_64}, {ty32_32};", defs=(ty32_64,), uses=(ty32_32,))
    em.emit(f"add.s64 {col4_r}, {blk_col_scaled}, {tx4_64};", defs=(col4_r,), uses=(blk_col_scaled, tx4_64))

    v4_accs: list[list[str]] = []
    for info, st_types in zip(infos, acc_types, strict=True):
      id_c = fold_identity(info.primitive_op, st_types[0])
      assert id_c is not None
      a4 = [em.new_f32() for _ in range(4)]
      for r in a4:
        em.emit_const_into(r, id_c.value, st_types[0])
      v4_accs.append(a4)

    size_e_v4: ir.Expr = ops.ONE
    for dimension in red.shape:
      size_e_v4 = ops.imul(size_e_v4, dimension)
    size_v4 = em._to_i64(em.expr(size_e_v4), size_e_v4.type)
    part_v4 = _u32_rem_const(blk32, cp.partitions)
    p_c = cp.partitions
    chunk_v4 = em.new_b64()
    tmp_p4 = em.new_b64()
    em.emit(f"add.s64 {tmp_p4}, {size_v4}, {p_c - 1};", defs=(tmp_p4,), uses=(size_v4,))
    if p_c & (p_c - 1) == 0:
      em.emit(f"shr.s64 {chunk_v4}, {tmp_p4}, {p_c.bit_length() - 1};", defs=(chunk_v4,), uses=(tmp_p4,))
    else:
      em.emit(f"div.s64 {chunk_v4}, {tmp_p4}, {p_c};", defs=(chunk_v4,), uses=(tmp_p4,))
    tmp_l4 = em.new_b64()
    tmp_l4b = em.new_b64()
    em.emit(f"add.s64 {tmp_l4}, {chunk_v4}, 31;", defs=(tmp_l4,), uses=(chunk_v4,))
    em.emit(f"shr.s64 {tmp_l4b}, {tmp_l4}, 5;", defs=(tmp_l4b,), uses=(tmp_l4,))
    em.emit(f"shl.b64 {chunk_v4}, {tmp_l4b}, 5;", defs=(chunk_v4,), uses=(tmp_l4b,))

    base_v4 = em.new_b64()
    end_raw4 = em.new_b64()
    end_v4 = em.new_b64()
    flat_v4 = em.new_b64()
    em.emit(f"mul.lo.s64 {base_v4}, {part_v4}, {chunk_v4};", defs=(base_v4,), uses=(part_v4, chunk_v4))
    em.emit(f"add.s64 {end_raw4}, {base_v4}, {chunk_v4};", defs=(end_raw4,), uses=(base_v4, chunk_v4))
    em.emit(f"min.s64 {end_v4}, {end_raw4}, {size_v4};", defs=(end_v4,), uses=(end_raw4, size_v4))
    em.emit(f"add.s64 {flat_v4}, {base_v4}, {ty32_64};", defs=(flat_v4,), uses=(base_v4, ty32_64))

    row_iv = flat_opt[0] if flat_opt is not None else red.index[0]
    v4_body = flat_opt[1] if flat_opt is not None else red.body
    v4_folds = flat_opt[2] if flat_opt is not None else folds

    # 2x unrolled main loop (each thread does 2 x 4 = 8 floats = 32B/iter, 256B/warp/iter)
    ulim_v4 = em.new_b64()
    em.emit(f"sub.s64 {ulim_v4}, {end_v4}, 32;", defs=(ulim_v4,), uses=(end_v4,))
    l_v4_uh = em.new_label("L_col_v4_uh")
    l_v4_ue = em.new_label("L_col_v4_ue")
    em.emit_label(l_v4_uh)
    p_u4 = em.new_pred()
    em.emit(f"setp.ge.s64 {p_u4}, {flat_v4}, {ulim_v4};", defs=(p_u4,), uses=(flat_v4, ulim_v4))
    em.emit(f"@{p_u4} bra {l_v4_ue};", uses=(p_u4,), side_effect=True)
    for u_k in range(2):
      em._cse.clear()
      if u_k == 0:
        fk4 = flat_v4
      else:
        fk4 = em.new_b64()
        em.emit(f"add.s64 {fk4}, {flat_v4}, 32;", defs=(fk4,), uses=(flat_v4,))
      em.var_regs[row_iv.uid] = fk4
      _emit_col_red_vec4_step(em, cp.column_index, col4_r, v4_body, v4_folds, infos, v4_accs)
    em.emit(f"add.s64 {flat_v4}, {flat_v4}, 64;", defs=(flat_v4,), uses=(flat_v4,))
    em.emit(f"bra {l_v4_uh};", side_effect=True)
    em.emit_label(l_v4_ue)

    l_v4_th = em.new_label("L_col_v4_th")
    l_v4_te = em.new_label("L_col_v4_te")
    em.emit_label(l_v4_th)
    p_t4 = em.new_pred()
    em.emit(f"setp.ge.s64 {p_t4}, {flat_v4}, {end_v4};", defs=(p_t4,), uses=(flat_v4, end_v4))
    em.emit(f"@{p_t4} bra {l_v4_te};", uses=(p_t4,), side_effect=True)
    em._cse.clear()
    em.var_regs[row_iv.uid] = flat_v4
    _emit_col_red_vec4_step(em, cp.column_index, col4_r, v4_body, v4_folds, infos, v4_accs)
    em.emit(f"add.s64 {flat_v4}, {flat_v4}, 32;", defs=(flat_v4,), uses=(flat_v4,))
    em.emit(f"bra {l_v4_th};", side_effect=True)
    em.emit_label(l_v4_te)

    # Warp shuffle reduction across the 4 rows within each warp (offsets 16, 8)
    for off_shfl in (16, 8):
      for fi, (f, info) in enumerate(zip(v4_folds, infos, strict=True)):
        for k in range(4):
          src_b = em.new_b32()
          oth_b = em.new_b32()
          oth_f = em.new_f32()
          em.emit(f"mov.b32 {src_b}, {v4_accs[fi][k]};", defs=(src_b,), uses=(v4_accs[fi][k],))
          em.emit(
            f"shfl.sync.down.b32 {oth_b}, {src_b}, {off_shfl}, 31, 0xffffffff;",
            defs=(oth_b,),
            uses=(src_b,),
            side_effect=True,
          )
          em.emit(f"mov.b32 {oth_f}, {oth_b};", defs=(oth_f,), uses=(oth_b,))
          comb_k = em.emit_fold_combine_regs(f, info, [v4_accs[fi][k]], [oth_f])
          em.emit_mov(v4_accs[fi][k], comb_k[0], f.a.type)

    # Row-0 threads in each warp (tid32 & 24 == 0) store 4 floats into scratch[warp_id*32 + tx4*4 .. +3]
    rw_mask = em.new_b32()
    p_rw0 = em.new_pred()
    l_v4_skip_st = em.new_label("L_col_v4_skip_st")
    em.emit(f"and.b32 {rw_mask}, {tid32}, 24;", defs=(rw_mask,), uses=(tid32,))
    em.emit(f"setp.ne.u32 {p_rw0}, {rw_mask}, 0;", defs=(p_rw0,), uses=(rw_mask,))
    em.emit(f"@{p_rw0} bra {l_v4_skip_st};", uses=(p_rw0,), side_effect=True)
    wid_v4 = em.new_b32()
    wid_sh = em.new_b32()
    tx4_sh = em.new_b32()
    sh_boff32 = em.new_b32()
    sh_boff64 = em.new_b64()
    em.emit(f"shr.u32 {wid_v4}, {tid32}, 5;", defs=(wid_v4,), uses=(tid32,))
    em.emit(f"shl.b32 {wid_sh}, {wid_v4}, 7;", defs=(wid_sh,), uses=(wid_v4,))
    em.emit(f"shl.b32 {tx4_sh}, {tx4_32}, 4;", defs=(tx4_sh,), uses=(tx4_32,))
    em.emit(f"add.u32 {sh_boff32}, {wid_sh}, {tx4_sh};", defs=(sh_boff32,), uses=(wid_sh, tx4_sh))
    em.emit(f"cvt.u64.u32 {sh_boff64}, {sh_boff32};", defs=(sh_boff64,), uses=(sh_boff32,))
    for fi in range(len(v4_folds)):
      saddr = em.new_b64()
      em.emit(f"add.u64 {saddr}, {slot_bases[fi][0]}, {sh_boff64};", defs=(saddr,), uses=(slot_bases[fi][0], sh_boff64))
      a0, a1, a2, a3 = v4_accs[fi]
      em.emit(
        f"st.shared.v4.f32 [{saddr}], {{{a0}, {a1}, {a2}, {a3}}};",
        uses=(saddr, a0, a1, a2, a3),
        side_effect=True,
      )
    em.emit_label(l_v4_skip_st)
    em.emit("bar.sync 0;", side_effect=True)
    # Load per-thread scalar slot back into acc_regs and merge straight into shared tree reduction
    for fi in range(len(v4_folds)):
      ld_v = em.emit_shared_load(slot_addrs[fi][0][0], acc_types[fi][0])
      em.emit_mov(acc_regs[fi][0], ld_v, acc_types[fi][0])
    em.emit(f"bra {l_tree_reduce};", side_effect=True)
    em.emit_label(l_col_scalar)

  # Guard per-thread fold loop under `live`
  l_skip_live = em.new_label("L_col_not_live")
  em.emit(f"@!{live_r} bra {l_skip_live};", uses=(live_r,), side_effect=True)
  if cp.before:
    _init_locals(cp.before)
    em.block(cp.before)
    declared_uids |= set(defined_vars(cp.before))

  lane_r = _u32_div_const(tid32, columns)
  lane = ir.Var("_col_lane", ops.I)
  em.var_regs[lane.uid] = lane_r
  if cp.partitions > 1:
    size_e: ir.Expr = ops.ONE
    for dimension in red.shape:
      size_e = ops.imul(size_e, dimension)
    size_r = em._to_i64(em.expr(size_e), size_e.type)
    part_r = _u32_rem_const(blk32, cp.partitions)
    # Contiguous row chunk per partition, rounded up to a multiple of `lanes`,
    # so each CTA sweeps contiguous rows in L2 instead of striding across the whole tensor.
    p_c = cp.partitions
    chunk_r = em.new_b64()
    tmp_p = em.new_b64()
    em.emit(f"add.s64 {tmp_p}, {size_r}, {p_c - 1};", defs=(tmp_p,), uses=(size_r,))
    if p_c & (p_c - 1) == 0:
      em.emit(f"shr.s64 {chunk_r}, {tmp_p}, {p_c.bit_length() - 1};", defs=(chunk_r,), uses=(tmp_p,))
    else:
      em.emit(f"div.s64 {chunk_r}, {tmp_p}, {p_c};", defs=(chunk_r,), uses=(tmp_p,))
    if lanes > 1:
      tmp_l = em.new_b64()
      em.emit(f"add.s64 {tmp_l}, {chunk_r}, {lanes - 1};", defs=(tmp_l,), uses=(chunk_r,))
      if lanes & (lanes - 1) == 0:
        sh_l = lanes.bit_length() - 1
        tmp_l2 = em.new_b64()
        em.emit(f"shr.s64 {tmp_l2}, {tmp_l}, {sh_l};", defs=(tmp_l2,), uses=(tmp_l,))
        em.emit(f"shl.b64 {chunk_r}, {tmp_l2}, {sh_l};", defs=(chunk_r,), uses=(tmp_l2,))
      else:
        tmp_l2 = em.new_b64()
        em.emit(f"div.s64 {tmp_l2}, {tmp_l}, {lanes};", defs=(tmp_l2,), uses=(tmp_l,))
        em.emit(f"mul.lo.s64 {chunk_r}, {tmp_l2}, {lanes};", defs=(chunk_r,), uses=(tmp_l2,))
    base_r = em.new_b64()
    end_raw = em.new_b64()
    end_r = em.new_b64()
    start_r = em.new_b64()
    em.emit(f"mul.lo.s64 {base_r}, {part_r}, {chunk_r};", defs=(base_r,), uses=(part_r, chunk_r))
    em.emit(f"add.s64 {end_raw}, {base_r}, {chunk_r};", defs=(end_raw,), uses=(base_r, chunk_r))
    em.emit(f"min.s64 {end_r}, {end_raw}, {size_r};", defs=(end_r,), uses=(end_raw, size_r))
    em.emit(f"add.s64 {start_r}, {base_r}, {lane_r};", defs=(start_r,), uses=(base_r, lane_r))
    unravel_dims = _prepare_ptx_unravel_dims(em, red.shape) if (len(red.index) > 1 and flat_opt is None) else None
    flat_r = em.new_b64()
    em.emit(f"mov.b64 {flat_r}, {start_r};", defs=(flat_r,), uses=(start_r,))
    if not has_unseeded and len(red.body) <= 24:
      # 4x unrolled main loop to keep 4 coalesced warp loads in flight simultaneously.
      unroll_lim = em.new_b64()
      em.emit(f"sub.s64 {unroll_lim}, {end_r}, {3 * lanes};", defs=(unroll_lim,), uses=(end_r,))
      l_uh = em.new_label("L_col_uh")
      l_ue = em.new_label("L_col_ue")
      em.emit_label(l_uh)
      p_udone = em.new_pred()
      em.emit(f"setp.ge.s64 {p_udone}, {flat_r}, {unroll_lim};", defs=(p_udone,), uses=(flat_r, unroll_lim))
      em.emit(f"@{p_udone} bra {l_ue};", uses=(p_udone,), side_effect=True)
      for u_k in range(4):
        em._cse.clear()
        if u_k == 0:
          f_k = flat_r
        else:
          f_k = em.new_b64()
          em.emit(f"add.s64 {f_k}, {flat_r}, {u_k * lanes};", defs=(f_k,), uses=(flat_r,))
        if flat_opt is not None:
          fv, fb, ff = flat_opt
          em.var_regs[fv.uid] = f_k
          _emit_step_body(fb, ff, {fv.uid})
        else:
          _emit_ptx_unravel(em, f_k, red.index, red.shape, prepared=unravel_dims)
          _emit_step_body()
      em.emit(f"add.s64 {flat_r}, {flat_r}, {4 * lanes};", defs=(flat_r,), uses=(flat_r,))
      em.emit(f"bra {l_uh};", side_effect=True)
      em.emit_label(l_ue)
    l_h = em.new_label("L_col_fh")
    l_e = em.new_label("L_col_fe")
    em.emit_label(l_h)
    p_done = em.new_pred()
    em.emit(f"setp.ge.s64 {p_done}, {flat_r}, {end_r};", defs=(p_done,), uses=(flat_r, end_r))
    em.emit(f"@{p_done} bra {l_e};", uses=(p_done,), side_effect=True)
    em._cse.clear()
    if flat_opt is not None:
      fv, fb, ff = flat_opt
      em.var_regs[fv.uid] = flat_r
      _emit_step_body(fb, ff, {fv.uid})
    else:
      _emit_ptx_unravel(em, flat_r, red.index, red.shape, prepared=unravel_dims)
      _emit_step_body()
    em.emit(f"add.s64 {flat_r}, {flat_r}, {lanes};", defs=(flat_r,), uses=(flat_r,))
    em.emit(f"bra {l_h};", side_effect=True)
    em.emit_label(l_e)
  else:
    lane_r = em._to_i64(em.expr(lane), ops.I)

    def _emit_axis_loop(ax: int) -> None:
      if ax == len(red.index):
        _emit_step_body()
        return
      inner = ax == len(red.index) - 1
      iv_r = em.ensure_var_reg(red.index[ax])
      lim_r = em._to_i64(em.expr(red.shape[ax]), red.shape[ax].type)
      if inner:
        em.emit(f"mov.b64 {iv_r}, {lane_r};", defs=(iv_r,), uses=(lane_r,))
      else:
        em.emit(f"mov.s64 {iv_r}, 0;", defs=(iv_r,))
      l_ah = em.new_label(f"L_cax_{ax}_h")
      l_ae = em.new_label(f"L_cax_{ax}_e")
      em.emit_label(l_ah)
      p_d = em.new_pred()
      em.emit(f"setp.ge.s64 {p_d}, {iv_r}, {lim_r};", defs=(p_d,), uses=(iv_r, lim_r))
      em.emit(f"@{p_d} bra {l_ae};", uses=(p_d,), side_effect=True)
      _emit_axis_loop(ax + 1)
      em.emit(f"add.s64 {iv_r}, {iv_r}, {lanes if inner else 1};", defs=(iv_r,), uses=(iv_r,))
      em.emit(f"bra {l_ah};", side_effect=True)
      em.emit_label(l_ae)

    _emit_axis_loop(0)

  em.emit_label(l_skip_live)

  has_addr = ""
  if has_unseeded:
    scratch_decls.append(f".shared .align 4 .b8 scratch_has[{threads * 4}];")
    hstep = em.expr(ops.imul(tid, 4))
    hbase = em.new_b64()
    has_addr = em.new_b64()
    em.emit(f"mov.u64 {hbase}, scratch_has;", defs=(hbase,))
    em.emit(f"add.u64 {has_addr}, {hbase}, {hstep};", defs=(has_addr,), uses=(hbase, hstep))

  # Store thread partials into shared memory
  for f_slots, f_regs in zip(slot_addrs, acc_regs, strict=True):
    for (addr, _ss, st_t), reg in zip(f_slots, f_regs, strict=True):
      em.emit_shared_store(addr, reg, st_t)
  if has_unseeded:
    em.emit(f"st.shared.u32 [{has_addr}], {has_r};", uses=(has_addr, has_r), side_effect=True)
  em.emit("bar.sync 0;", side_effect=True)
  em.emit_label(l_tree_reduce)

  # Tree reduction across block lanes
  delta = threads // 2
  while delta >= columns:
    skip = em.new_label("L_reduce_next")
    outside = em.expr(ops.cmp("ge", tid, ir.Const(delta, ops.I)))
    em.emit(f"@{outside} bra {skip};", uses=(outside,), side_effect=True)
    if has_unseeded:
      ohas_r = em.new_b32()
      em.emit(f"ld.shared.u32 {ohas_r}, [{has_addr}+{delta * 4}];", defs=(ohas_r,), uses=(has_addr,))
      p_ohas = em.new_pred()
      em.emit(f"setp.eq.u32 {p_ohas}, {ohas_r}, 0;", defs=(p_ohas,), uses=(ohas_r,))
      em.emit(f"@{p_ohas} bra {skip};", uses=(p_ohas,), side_effect=True)
      for fi, (f, info, f_slots, f_regs) in enumerate(zip(folds, infos, slot_addrs, acc_regs, strict=True)):
        rhs_regs = [em.emit_shared_load(addr, st_t, offset=delta * ss) for addr, ss, st_t in f_slots]
        st_types = acc_types[fi]
        if info.has_safe_identity:
          out_regs = em.emit_fold_combine_regs(f, info, f_regs, rhs_regs)
          for ar, nr, st_t in zip(f_regs, out_regs, st_types, strict=True):
            em.emit_mov(ar, nr, st_t)
        else:
          p_has = em.new_pred()
          l_tc = em.new_label("L_col_tc")
          l_td = em.new_label("L_col_td")
          em.emit(f"setp.ne.u32 {p_has}, {has_r}, 0;", defs=(p_has,), uses=(has_r,))
          em.emit(f"@{p_has} bra {l_tc};", uses=(p_has,), side_effect=True)
          for ar, vr, st_t in zip(f_regs, rhs_regs, st_types, strict=True):
            em.emit_mov(ar, vr, st_t)
          em.emit(f"bra {l_td};", side_effect=True)
          em.emit_label(l_tc)
          out_regs = em.emit_fold_combine_regs(f, info, f_regs, rhs_regs, index_tiebreak=True)
          for ar, nr, st_t in zip(f_regs, out_regs, st_types, strict=True):
            em.emit_mov(ar, nr, st_t)
          em.emit_label(l_td)
        for (addr, _ss, st_t), reg in zip(f_slots, f_regs, strict=True):
          em.emit_shared_store(addr, reg, st_t)
      em.emit(f"mov.b32 {has_r}, 1;", defs=(has_r,))
      em.emit(f"st.shared.u32 [{has_addr}], {has_r};", uses=(has_addr, has_r), side_effect=True)
    else:
      for f, info, f_slots, f_regs in zip(folds, infos, slot_addrs, acc_regs, strict=True):
        rhs_regs = [em.emit_shared_load(addr, st_t, offset=delta * ss) for addr, ss, st_t in f_slots]
        out_regs = em.emit_fold_combine_regs(f, info, f_regs, rhs_regs)
        for (addr, _ss, st_t), ar, nr in zip(f_slots, f_regs, out_regs, strict=True):
          em.emit_mov(ar, nr, st_t)
          em.emit_shared_store(addr, ar, st_t)
    em.emit_label(skip)
    em.emit("bar.sync 0;", side_effect=True)
    delta //= 2

  # Epilogue: tid < columns && live
  l_done = em.new_label("L_col_done")
  p_in_cols = em.new_pred()
  p_ep = em.new_pred()
  em.emit(f"setp.lt.s64 {p_in_cols}, {tid_r}, {columns};", defs=(p_in_cols,), uses=(tid_r,))
  em.emit(f"and.pred {p_ep}, {p_in_cols}, {live_r};", defs=(p_ep,), uses=(p_in_cols, live_r))
  em.emit(f"@!{p_ep} bra {l_done};", uses=(p_ep,), side_effect=True)

  res_uids: set[int] = set()
  for f, info, f_regs, st_types in zip(folds, infos, acc_regs, acc_types, strict=True):
    if f.init is not None and not _ptx_is_trivial_init(f, info):
      init_regs: list[str] = []
      ir0 = em.expr(f.init)
      if f.init.type.name != f.a.type.name:
        ir0 = em._emit_cast_reg(ir0, f.init.type, f.a.type)
      init_regs.append(ir0)
      for cy in f.carries:
        if cy.init is not None:
          irc = em.expr(cy.init)
          if cy.init.type.name != cy.a.type.name:
            irc = em._emit_cast_reg(irc, cy.init.type, cy.a.type)
        else:
          irc = em.new_reg(cy.a.type)
          em.emit_zero_reg(irc, cy.a.type)
        init_regs.append(irc)
      if has_unseeded:
        p_has = em.new_pred()
        l_ic = em.new_label("L_col_ic")
        l_id = em.new_label("L_col_id")
        em.emit(f"setp.ne.u32 {p_has}, {has_r}, 0;", defs=(p_has,), uses=(has_r,))
        em.emit(f"@{p_has} bra {l_ic};", uses=(p_has,), side_effect=True)
        for ar, irg, st_t in zip(f_regs, init_regs, st_types, strict=True):
          em.emit_mov(ar, irg, st_t)
        em.emit(f"bra {l_id};", side_effect=True)
        em.emit_label(l_ic)
        comb_regs = em.emit_fold_combine_regs(f, info, init_regs, f_regs)
        for ar, nr, st_t in zip(f_regs, comb_regs, st_types, strict=True):
          em.emit_mov(ar, nr, st_t)
        em.emit_label(l_id)
      else:
        comb_regs = em.emit_fold_combine_regs(f, info, init_regs, f_regs)
        for ar, nr, st_t in zip(f_regs, comb_regs, st_types, strict=True):
          em.emit_mov(ar, nr, st_t)
    res_vars = [f.result, *(cy.result for cy in f.carries)]
    for rv, ar, st_t in zip(res_vars, f_regs, st_types, strict=True):
      dst_r = em.ensure_var_reg(rv)
      src_r = em._emit_cast_reg(ar, st_t, rv.type) if st_t.name != rv.type.name else ar
      em.emit_mov(dst_r, src_r, rv.type)
      res_uids.add(rv.uid)

  epilogue = [replace(s, atomic="add") if cp.partitions > 1 and isinstance(s, ir.Store) else s for s in cp.after]
  _init_locals(epilogue, res_uids)
  em.block(epilogue)
  em.emit_label(l_done)
  em.emit("ret;", side_effect=True)
  if em.errors != plan.errors:
    raise PtxUnsupported("error ID mismatch with CUDA plan")
  return PtxEntry(entry_name, params, em.reg_types, em.insts, scratch_decls)


def _emit_warp_reduce_entry(plan: KernelPlan, entry_name: str, *, arch: str = "sm_80") -> PtxEntry:
  loop = plan.loop
  wplan = loop.warp_reduce
  if wplan is None or not wplan.stages:
    raise PtxUnsupported("missing warp_reduce plan")

  ro_bufs = (
    frozenset(v.uid for v in plan.bufs if v.uid not in plan.written) if plan.extra.get("disjoint_ro") else frozenset()
  )
  em = PtxEmitter(arch=arch, ro_bufs=ro_bufs, approx_math=bool(plan.extra.get("approx_math", False)))
  params, _total_r, _csize_r = em.load_params(plan.scalars, plan.bufs)

  r_cta, r_tid = em.new_b32(), em.new_b32()
  blk_r = em.new_b64()
  wid_r = em.new_b64()
  lane32_r = em.new_b32()
  lane64_r = em.new_b64()
  r_wid32 = em.new_b32()

  em.emit(f"mov.u32 {r_cta}, %ctaid.x;", defs=(r_cta,))
  em.emit(f"mov.u32 {r_tid}, %tid.x;", defs=(r_tid,))
  em.emit(f"cvt.u64.u32 {blk_r}, {r_cta};", defs=(blk_r,), uses=(r_cta,))
  em.emit(f"shr.u32 {r_wid32}, {r_tid}, 5;", defs=(r_wid32,), uses=(r_tid,))
  em.emit(f"cvt.u64.u32 {wid_r}, {r_wid32};", defs=(wid_r,), uses=(r_wid32,))
  em.emit(f"and.b32 {lane32_r}, {r_tid}, 31;", defs=(lane32_r,), uses=(r_tid,))
  em.emit(f"cvt.u64.u32 {lane64_r}, {lane32_r};", defs=(lane64_r,), uses=(lane32_r,))

  n_div_8 = False
  k_nonempty = False
  k_unroll_iters = 0
  if wplan.dim_hints is not None:
    nh, kh = wplan.dim_hints
    n_div_8 = nh.divisible_by(8)
    k_nonempty = kh.lo >= 1
    if kh.exact is not None and 32 <= kh.exact <= 512 and kh.exact % 32 == 0:
      k_unroll_iters = kh.exact // 32

  n_r = em._to_i64(em.expr(wplan.shape[-1]), wplan.shape[-1].type)

  # parakeet_nb_n = (parakeet_N + 7) / 8; parakeet_blk_n = parakeet_blk % parakeet_nb_n; idx[-1] = parakeet_blk_n * 8 + parakeet_wid
  n_p7, nb_n = em.new_b64(), em.new_b64()
  blk_n, blk_n8, rem_r = em.new_b64(), em.new_b64(), em.new_b64()
  em.emit(f"add.s64 {n_p7}, {n_r}, 7;", defs=(n_p7,), uses=(n_r,))
  em.emit(f"shr.s64 {nb_n}, {n_p7}, 3;", defs=(nb_n,), uses=(n_p7,))
  nb_desc = _prepare_ptx_divmod_dim(em, None, dim_reg=nb_n)
  _emit_ptx_divmod_u64(em, blk_r, nb_desc, rem_r, blk_n)
  em.emit(f"shl.b64 {blk_n8}, {blk_n}, 3;", defs=(blk_n8,), uses=(blk_n,))
  last_idx_r = em.ensure_var_reg(wplan.index[-1])
  em.emit(f"add.s64 {last_idx_r}, {blk_n8}, {wid_r};", defs=(last_idx_r,), uses=(blk_n8, wid_r))

  if not n_div_8:
    p_in = em.new_pred()
    l_in = em.new_label("L_row_in")
    em.emit(f"setp.lt.s64 {p_in}, {last_idx_r}, {n_r};", defs=(p_in,), uses=(last_idx_r, n_r))
    em.emit(f"@{p_in} bra {l_in};", uses=(p_in,), side_effect=True)
    em.emit("ret;", side_effect=True)
    em.emit_label(l_in)

  if len(wplan.shape) >= 2:
    for ax in range(len(wplan.shape) - 2, 0, -1):
      ax_desc = _prepare_ptx_divmod_dim(em, wplan.shape[ax])
      iv_r = em.ensure_var_reg(wplan.index[ax])
      next_rem = em.new_b64()
      _emit_ptx_divmod_u64(em, rem_r, ax_desc, next_rem, iv_r)
      rem_r = next_rem
    idx0_r = em.ensure_var_reg(wplan.index[0])
    em.emit(f"mov.b64 {idx0_r}, {rem_r};", defs=(idx0_r,), uses=(rem_r,))

  declared_uids: set[int] = {v.uid for v in wplan.index}
  free_uids: set[int] = {v.uid for v in (*plan.scalars, *plan.bufs)}
  approx_math = bool(plan.extra.get("approx_math", False))
  _all_written_bufs, stage_opt, ep_opt = hoist_warp_reduce_plan(wplan, free_uids, use_recip_hoist=approx_math)

  def _init_locals(stmts: list[ir.Stmt], extra_skip: set[int] = frozenset()) -> None:
    for uid, v in sorted(defined_vars(stmts, into_parloops=True).items()):
      if uid in declared_uids or uid in extra_skip:
        continue
      if isinstance(v.type, BufType):
        raise PtxUnsupported("local buffer in warp_reduce")
      r = em.ensure_var_reg(v)
      em.emit_zero_reg(r, v.type)

  # CRITICAL (v1.41.1): emit stage-0 prelude BEFORE evaluating k_dim and empty-reduction check!
  if wplan.stages and wplan.stages[0].before:
    _init_locals(wplan.stages[0].before)
    em.block(wplan.stages[0].before)
    declared_uids |= set(defined_vars(wplan.stages[0].before))

  k_r = em._to_i64(em.expr(wplan.k_dim), wplan.k_dim.type)

  empty_errs = [f.empty for st in wplan.stages for f in st.reduce.folds if f.empty is not None]
  if empty_errs and not k_nonempty:
    eid = em.error_id(empty_errs[0])
    p_kpos = em.new_pred()
    p_l0 = em.new_pred()
    l_nonempty = em.new_label("L_k_pos")
    l_empty_ret = em.new_label("L_k_empty_ret")
    em.emit(f"setp.gt.s64 {p_kpos}, {k_r}, 0;", defs=(p_kpos,), uses=(k_r,))
    em.emit(f"@{p_kpos} bra {l_nonempty};", uses=(p_kpos,), side_effect=True)
    em.emit(f"setp.ne.u32 {p_l0}, {lane32_r}, 0;", defs=(p_l0,), uses=(lane32_r,))
    em.emit(f"@{p_l0} bra {l_empty_ret};", uses=(p_l0,), side_effect=True)
    em._emit_fail_body(eid, [], l_empty_ret)
    em.emit_label(l_nonempty)

  # Cross-stage per-warp .shared row caching (K <= 512, up to 2 read-only float32 rows = 32 KiB max).
  # Eliminates redundant global HBM reads across multi-stage warp reductions (LayerNorm fwd/bwd,
  # softmax, RMSNorm, custom normalizations) with zero barriers (same lane owns the same k indices).
  stage_infos = [
    [
      analyze_fold_monoid(f, red_indices=st.reduce.index, red_shape=st.reduce.shape, red_body=st.reduce.body)
      for f in st.reduce.folds
    ]
    for st in wplan.stages
  ]
  n_total_loops = len(wplan.stages) + (1 if ep_opt is not None else 0)
  can_rc = (
    n_total_loops >= 2
    and all(len(st.reduce.index) == 1 for st in wplan.stages)
    and (wplan.epilogue is None or len(wplan.epilogue.index) == 1)
    and all(info.commutative or info.is_witnessed_arg for infos_s in stage_infos for info in infos_s)
  )
  # Each entry: (buf_var, base_var_or_None, first_loop_idx, set_of_used_loop_idxs, wbase_reg)
  rc_slots: list[tuple[ir.Var, ir.Var | None, int, set[int], str]] = []
  rc_decls: list[str] = []
  p_rc = ""
  if can_rc and ro_bufs:

    def _match_row_k_load(e: ir.Expr, k_uid: int) -> tuple[ir.Var, ir.Var | None] | None:
      if not (isinstance(e, ir.Load) and e.buf.uid in ro_bufs and e.buf.type.elt.name == "float32"):
        return None
      idx = e.index
      if isinstance(idx, ir.Var) and idx.uid == k_uid:
        return (e.buf, None)
      if isinstance(idx, ir.Prim) and idx.op == "add" and len(idx.args) == 2:
        a, b = idx.args
        if isinstance(b, ir.Var) and b.uid == k_uid and isinstance(a, ir.Var):
          return (e.buf, a)
        if isinstance(a, ir.Var) and a.uid == k_uid and isinstance(b, ir.Var):
          return (e.buf, b)
      return None

    def _walk_uncond_loads(
      e: ir.Expr,
      k_uid: int,
      out_set: set[tuple[int, int]],
      meta_map: dict[tuple[int, int], tuple[ir.Var, ir.Var | None]],
    ) -> None:
      m = _match_row_k_load(e, k_uid)
      if m is not None:
        key = (m[0].uid, m[1].uid if m[1] is not None else -1)
        out_set.add(key)
        meta_map.setdefault(key, m)
        return
      if isinstance(e, ir.Prim):
        if e.op == "select":
          _walk_uncond_loads(e.args[0], k_uid, out_set, meta_map)
          return
        for a in e.args:
          _walk_uncond_loads(a, k_uid, out_set, meta_map)
      elif isinstance(e, ir.Cast):
        _walk_uncond_loads(e.arg, k_uid, out_set, meta_map)
      elif isinstance(e, ir.Load):
        _walk_uncond_loads(e.index, k_uid, out_set, meta_map)

    uncond_per_loop: list[set[tuple[int, int]]] = []
    any_per_loop: list[set[tuple[int, int]]] = []
    cand_meta: dict[tuple[int, int], tuple[ir.Var, ir.Var | None]] = {}
    avail_by_loop: list[set[int]] = []
    cur_avail = set(free_uids) | set(declared_uids)
    for si, stage in enumerate(wplan.stages):
      if si > 0 and stage.before:
        cur_avail |= set(defined_vars(stage.before))
      sh_s, rb_s, fv_s, cv_s = stage_opt[si]
      cur_avail |= {h.var.uid for h in sh_s}
      avail_by_loop.append(set(cur_avail))
      k_uid = stage.reduce.index[0].uid
      u_set: set[tuple[int, int]] = set()
      a_set: set[tuple[int, int]] = set()
      straight = all(isinstance(t, (ir.Assign, ir.Store, ir.Comment, ir.ReleaseScope)) for t in rb_s)
      if straight:
        for t in rb_s:
          if isinstance(t, ir.Assign):
            _walk_uncond_loads(t.value, k_uid, u_set, cand_meta)
          elif isinstance(t, ir.Store):
            _walk_uncond_loads(t.index, k_uid, u_set, cand_meta)
            _walk_uncond_loads(t.value, k_uid, u_set, cand_meta)
        for fe in fv_s:
          _walk_uncond_loads(fe, k_uid, u_set, cand_meta)
        for c_list in cv_s:
          for ce in c_list:
            _walk_uncond_loads(ce, k_uid, u_set, cand_meta)
      for t in rb_s:
        for ex in ir.stmt_exprs(t):
          for x in ir.walk_expr(ex):
            m = _match_row_k_load(x, k_uid)
            if m is not None:
              key = (m[0].uid, m[1].uid if m[1] is not None else -1)
              a_set.add(key)
              cand_meta.setdefault(key, m)
      for fe in fv_s:
        for x in ir.walk_expr(fe):
          m = _match_row_k_load(x, k_uid)
          if m is not None:
            key = (m[0].uid, m[1].uid if m[1] is not None else -1)
            a_set.add(key)
            cand_meta.setdefault(key, m)
      uncond_per_loop.append(u_set)
      any_per_loop.append(a_set)
      cur_avail |= {bv.uid for bv in stage.broadcast_vars}
    if ep_opt is not None and wplan.epilogue is not None:
      ep_h, ep_b = ep_opt
      cur_avail |= {h.var.uid for h in ep_h}
      avail_by_loop.append(set(cur_avail))
      k_uid = wplan.epilogue.index[0].uid
      u_set = set()
      a_set = set()
      for t in ep_b:
        for ex in ir.stmt_exprs(t):
          for x in ir.walk_expr(ex):
            m = _match_row_k_load(x, k_uid)
            if m is not None:
              key = (m[0].uid, m[1].uid if m[1] is not None else -1)
              a_set.add(key)
              cand_meta.setdefault(key, m)
      uncond_per_loop.append(u_set)
      any_per_loop.append(a_set)

    # Pick up to 2 candidates that appear unconditionally in some loop first_L and are reused in >= 1 later loop
    scored: list[tuple[int, int, tuple[int, int], int, set[int]]] = []
    for key, (_bvar, base_v) in cand_meta.items():
      first_l = next((li for li in range(n_total_loops - 1) if key in uncond_per_loop[li]), -1)
      if first_l < 0:
        continue
      if base_v is not None and base_v.uid not in avail_by_loop[first_l]:
        continue
      later = {li for li in range(first_l + 1, n_total_loops) if key in any_per_loop[li]}
      if not later:
        continue
      # Prioritize row-offset tensors (base_v is not None) over small 1-D broadcast vectors
      pri = (1 if base_v is not None else 0, len(later))
      scored.append((pri[0], pri[1], key, first_l, {first_l} | later))
    scored.sort(key=lambda item: (-item[0], -item[1], item[3], item[2]))
    chosen = scored[:2]
    if chosen:
      p_rc = em.new_pred()
      em.emit(f"setp.le.s64 {p_rc}, {k_r}, 512;", defs=(p_rc,), uses=(k_r,))
      wid_sh_off = em.new_b64()
      em.emit(f"shl.b64 {wid_sh_off}, {wid_r}, 11;", defs=(wid_sh_off,), uses=(wid_r,))
      for slot_i, (_p0, _p1, key, first_l, used_ls) in enumerate(chosen):
        bvar, base_v = cand_meta[key]
        sym = f"rc_row_{slot_i}"
        rc_decls.append(f".shared .align 4 .b8 {sym}[16384];")
        s_raw = em.new_b64()
        s_wbase = em.new_b64()
        em.emit(f"mov.u64 {s_raw}, {sym};", defs=(s_raw,))
        em.emit(f"add.u64 {s_wbase}, {s_raw}, {wid_sh_off};", defs=(s_wbase,), uses=(s_raw, wid_sh_off))
        rc_slots.append((bvar, base_v, first_l, used_ls, s_wbase))

  def _rc_active_for(loop_idx: int) -> bool:
    return any(loop_idx in used_ls for _, _, _, used_ls, _ in rc_slots)

  def _emit_rc_iter_preamble(loop_idx: int, k_var: ir.Var, k_reg: str, *, branchless_smem: bool = False) -> None:
    if not rc_slots:
      return
    k_sh_off = ""
    for bvar, base_v, first_l, used_ls, s_wbase in rc_slots:
      if loop_idx not in used_ls:
        continue
      idx_e: ir.Expr = ir.Prim("add", (base_v, k_var), ops.I) if base_v is not None else k_var
      if not k_sh_off:
        k_sh_off = em.new_b64()
        em.emit(f"shl.b64 {k_sh_off}, {k_reg}, 2;", defs=(k_sh_off,), uses=(k_reg,))
      if loop_idx == first_l:
        val_r = em._emit_load(ir.Load(bvar, idx_e))
        if branchless_smem:
          saddr = em.new_b64()
          em.emit(f"add.u64 {saddr}, {s_wbase}, {k_sh_off};", defs=(saddr,), uses=(s_wbase, k_sh_off))
          em.emit(f"st.shared.f32 [{saddr}], {val_r};", uses=(saddr, val_r), side_effect=True)
        else:
          saved_cse = dict(em._cse)
          l_skip_st = em.new_label("L_rc_skip_st")
          em.emit(f"@!{p_rc} bra {l_skip_st};", uses=(p_rc,), side_effect=True)
          saddr = em.new_b64()
          em.emit(f"add.u64 {saddr}, {s_wbase}, {k_sh_off};", defs=(saddr,), uses=(s_wbase, k_sh_off))
          em.emit(f"st.shared.f32 [{saddr}], {val_r};", uses=(saddr, val_r), side_effect=True)
          em.emit_label(l_skip_st)
          em._cse = saved_cse
      else:
        idx_r = em._to_i64(em.expr(idx_e), idx_e.type)
        if branchless_smem:
          val_r = em.new_f32()
          saddr = em.new_b64()
          em.emit(f"add.u64 {saddr}, {s_wbase}, {k_sh_off};", defs=(saddr,), uses=(s_wbase, k_sh_off))
          em.emit(f"ld.shared.f32 {val_r}, [{saddr}];", defs=(val_r,), uses=(saddr,))
          em._cse[("ro_load", bvar.uid, idx_r)] = val_r
        else:
          saved_cse = dict(em._cse)
          val_r = em.new_f32()
          l_gld = em.new_label("L_rc_gld")
          l_done = em.new_label("L_rc_done")
          em.emit(f"@!{p_rc} bra {l_gld};", uses=(p_rc,), side_effect=True)
          saddr = em.new_b64()
          em.emit(f"add.u64 {saddr}, {s_wbase}, {k_sh_off};", defs=(saddr,), uses=(s_wbase, k_sh_off))
          em.emit(f"ld.shared.f32 {val_r}, [{saddr}];", defs=(val_r,), uses=(saddr,))
          em.emit(f"bra {l_done};", side_effect=True)
          em.emit_label(l_gld)
          goff = em.new_b64()
          gaddr = em.new_b64()
          b_reg = em.buf_regs[bvar.uid]
          em.emit(f"shl.b64 {goff}, {idx_r}, 2;", defs=(goff,), uses=(idx_r,))
          em.emit(f"add.u64 {gaddr}, {b_reg}, {goff};", defs=(gaddr,), uses=(b_reg, goff))
          em.emit(f"ld.global.nc.f32 {val_r}, [{gaddr}];", defs=(val_r,), uses=(gaddr,))
          em.emit_label(l_done)
          em._cse = saved_cse
          em._cse[("ro_load", bvar.uid, idx_r)] = val_r

  int32_t = ScalarType("int32")

  for si, stage in enumerate(wplan.stages):
    red = stage.reduce
    folds = red.folds
    infos = stage_infos[si]
    is_ordered = any(not info.commutative and not info.is_witnessed_arg for info in infos)
    has_unseeded = is_ordered or any(not info.has_safe_identity for info in infos)
    multi_axis = len(red.index) > 1

    if si > 0 and stage.before:
      _init_locals(stage.before)
      em.block(stage.before)
      declared_uids |= set(defined_vars(stage.before))

    stage_hoisted, red_body_opt, fold_vals_opt, carry_vals_opt = stage_opt[si]
    if stage_hoisted:
      _init_locals(stage_hoisted)
      em.block(stage_hoisted)
      declared_uids |= {h.var.uid for h in stage_hoisted}

    acc_types: list[list[ScalarType]] = [[f.a.type, *(cy.a.type for cy in f.carries)] for f in folds]
    acc_regs: list[list[str]] = []
    for info, st_types in zip(infos, acc_types, strict=True):
      f_regs: list[str] = []
      for st_t in st_types:
        ar = em.new_reg(st_t)
        if info.has_safe_identity:
          id_c = fold_identity(info.primitive_op, st_t)
          assert id_c is not None
          em.emit_const_into(ar, id_c.value, st_t)
        else:
          em.emit_zero_reg(ar, st_t)
        f_regs.append(ar)
      acc_regs.append(f_regs)

    has_r = em.new_b32() if has_unseeded else ""
    if has_unseeded:
      em.emit(f"mov.b32 {has_r}, 0;", defs=(has_r,))

    idx_skip = {v.uid for v in red.index}
    outer_cse = dict(em._cse)

    def _emit_fold_iter(k_reg_for_rc: str = "", *, branchless_smem: bool = False) -> None:
      em._cse = dict(outer_cse)
      if k_reg_for_rc:
        _emit_rc_iter_preamble(si, red.index[0], k_reg_for_rc, branchless_smem=branchless_smem)
      _init_locals(red_body_opt, idx_skip)
      em.block(red_body_opt)
      for fi, (f, info, st_types) in enumerate(zip(folds, infos, acc_types, strict=True)):
        st_exprs = [fold_vals_opt[fi], *carry_vals_opt[fi]]
        rhs_regs: list[str] = []
        for se, st_t in zip(st_exprs, st_types, strict=True):
          vr = em.expr(se)
          if se.type.name != st_t.name:
            vr = em._emit_cast_reg(vr, se.type, st_t)
          rhs_regs.append(vr)
        if not has_unseeded or info.has_safe_identity:
          out_regs = em.emit_fold_combine_regs(f, info, acc_regs[fi], rhs_regs)
          for ar, nr, st_t in zip(acc_regs[fi], out_regs, st_types, strict=True):
            em.emit_mov(ar, nr, st_t)
        elif info.primitive_op is not None and not f.combine and not f.carries:
          # Branchless selp fast path for primitive min/max
          comb = em.emit_combine(info.primitive_op, acc_regs[fi][0], rhs_regs[0], st_types[0])
          p_has = em.new_pred()
          em.emit(f"setp.ne.u32 {p_has}, {has_r}, 0;", defs=(p_has,), uses=(has_r,))
          sel = em.emit_selp(p_has, comb, rhs_regs[0], st_types[0])
          em.emit_mov(acc_regs[fi][0], sel, st_types[0])
        else:
          p_has = em.new_pred()
          l_comb = em.new_label("L_wr_comb")
          l_next = em.new_label("L_wr_cnext")
          em.emit(f"setp.ne.u32 {p_has}, {has_r}, 0;", defs=(p_has,), uses=(has_r,))
          em.emit(f"@{p_has} bra {l_comb};", uses=(p_has,), side_effect=True)
          for ar, vr, st_t in zip(acc_regs[fi], rhs_regs, st_types, strict=True):
            em.emit_mov(ar, vr, st_t)
          em.emit(f"bra {l_next};", side_effect=True)
          em.emit_label(l_comb)
          out_regs = em.emit_fold_combine_regs(f, info, acc_regs[fi], rhs_regs)
          for ar, nr, st_t in zip(acc_regs[fi], out_regs, st_types, strict=True):
            em.emit_mov(ar, nr, st_t)
          em.emit_label(l_next)
      if has_unseeded:
        em.emit(f"mov.b32 {has_r}, 1;", defs=(has_r,))

    unravel_dims = _prepare_ptx_unravel_dims(em, red.shape) if multi_axis else None
    if is_ordered:
      kp31, ch_r, ks_r, ks_end, ke_r = em.new_b64(), em.new_b64(), em.new_b64(), em.new_b64(), em.new_b64()
      em.emit(f"add.s64 {kp31}, {k_r}, 31;", defs=(kp31,), uses=(k_r,))
      em.emit(f"shr.s64 {ch_r}, {kp31}, 5;", defs=(ch_r,), uses=(kp31,))
      em.emit(f"mul.lo.s64 {ks_r}, {lane64_r}, {ch_r};", defs=(ks_r,), uses=(lane64_r, ch_r))
      em.emit(f"add.s64 {ks_end}, {ks_r}, {ch_r};", defs=(ks_end,), uses=(ks_r, ch_r))
      em.emit(f"min.s64 {ke_r}, {ks_end}, {k_r};", defs=(ke_r,), uses=(ks_end, k_r))
      flat_r = em.new_b64() if multi_axis else em.ensure_var_reg(red.index[0])
      em.emit(f"mov.b64 {flat_r}, {ks_r};", defs=(flat_r,), uses=(ks_r,))
      l_kh = em.new_label("L_wko_head")
      l_ke = em.new_label("L_wko_end")
      em.emit_label(l_kh)
      p_kd = em.new_pred()
      em.emit(f"setp.ge.s64 {p_kd}, {flat_r}, {ke_r};", defs=(p_kd,), uses=(flat_r, ke_r))
      em.emit(f"@{p_kd} bra {l_ke};", uses=(p_kd,), side_effect=True)
      if multi_axis:
        _emit_ptx_unravel(em, flat_r, red.index, red.shape, prepared=unravel_dims)
      _emit_fold_iter()
      em.emit(f"add.s64 {flat_r}, {flat_r}, 1;", defs=(flat_r,), uses=(flat_r,))
      em.emit(f"bra {l_kh};", side_effect=True)
      em.emit_label(l_ke)
    elif not multi_axis and k_unroll_iters > 0:
      k_var_r = em.ensure_var_reg(red.index[0])
      for ki in range(k_unroll_iters):
        if ki == 0:
          em.emit(f"mov.b64 {k_var_r}, {lane64_r};", defs=(k_var_r,), uses=(lane64_r,))
        else:
          em.emit(f"add.s64 {k_var_r}, {lane64_r}, {ki * 32};", defs=(k_var_r,), uses=(lane64_r,))
        _emit_fold_iter(k_var_r)
    elif not multi_axis and _rc_active_for(si):
      flat_r = em.ensure_var_reg(red.index[0])
      l_slow = em.new_label("L_wk_slow")
      l_done_k = em.new_label("L_wk_done")
      em.emit(f"@!{p_rc} bra {l_slow};", uses=(p_rc,), side_effect=True)
      em.emit(f"mov.b64 {flat_r}, {lane64_r};", defs=(flat_r,), uses=(lane64_r,))
      l_fh = em.new_label("L_wkf_head")
      em.emit_label(l_fh)
      p_fd = em.new_pred()
      em.emit(f"setp.ge.s64 {p_fd}, {flat_r}, {k_r};", defs=(p_fd,), uses=(flat_r, k_r))
      em.emit(f"@{p_fd} bra {l_done_k};", uses=(p_fd,), side_effect=True)
      _emit_fold_iter(flat_r, branchless_smem=True)
      em.emit(f"add.s64 {flat_r}, {flat_r}, 32;", defs=(flat_r,), uses=(flat_r,))
      em.emit(f"bra {l_fh};", side_effect=True)
      em.emit_label(l_slow)
      em.emit(f"mov.b64 {flat_r}, {lane64_r};", defs=(flat_r,), uses=(lane64_r,))
      l_sh = em.new_label("L_wks_head")
      em.emit_label(l_sh)
      p_sd = em.new_pred()
      em.emit(f"setp.ge.s64 {p_sd}, {flat_r}, {k_r};", defs=(p_sd,), uses=(flat_r, k_r))
      em.emit(f"@{p_sd} bra {l_done_k};", uses=(p_sd,), side_effect=True)
      _emit_fold_iter()
      em.emit(f"add.s64 {flat_r}, {flat_r}, 32;", defs=(flat_r,), uses=(flat_r,))
      em.emit(f"bra {l_sh};", side_effect=True)
      em.emit_label(l_done_k)
    else:
      flat_r = em.new_b64() if multi_axis else em.ensure_var_reg(red.index[0])
      em.emit(f"mov.b64 {flat_r}, {lane64_r};", defs=(flat_r,), uses=(lane64_r,))
      l_kh = em.new_label("L_wk_head")
      l_ke = em.new_label("L_wk_end")
      em.emit_label(l_kh)
      p_kd = em.new_pred()
      em.emit(f"setp.ge.s64 {p_kd}, {flat_r}, {k_r};", defs=(p_kd,), uses=(flat_r, k_r))
      em.emit(f"@{p_kd} bra {l_ke};", uses=(p_kd,), side_effect=True)
      if multi_axis:
        _emit_ptx_unravel(em, flat_r, red.index, red.shape, prepared=unravel_dims)
      _emit_fold_iter("" if multi_axis else flat_r)
      em.emit(f"add.s64 {flat_r}, {flat_r}, 32;", defs=(flat_r,), uses=(flat_r,))
      em.emit(f"bra {l_kh};", side_effect=True)
      em.emit_label(l_ke)
    em._cse = outer_cse

    # 5-step unrolled warp shuffle reduction (all shfl.sync.down execute warp-uniformly!)
    offsets = (1, 2, 4, 8, 16) if is_ordered else (16, 8, 4, 2, 1)
    for off in offsets:
      if has_unseeded:
        ohas_raw = em.emit_shfl_down(has_r, off, int32_t)
        lane_p = em.new_b32()
        p_in_warp = em.new_pred()
        ohas_r = em.new_b32()
        em.emit(f"add.u32 {lane_p}, {lane32_r}, {off};", defs=(lane_p,), uses=(lane32_r,))
        em.emit(f"setp.lt.u32 {p_in_warp}, {lane_p}, 32;", defs=(p_in_warp,), uses=(lane_p,))
        em.emit(f"selp.u32 {ohas_r}, {ohas_raw}, 0, {p_in_warp};", defs=(ohas_r,), uses=(ohas_raw, p_in_warp))
      else:
        ohas_r = ""

      shfl_regs: list[list[str]] = [
        [em.emit_shfl_down(ar, off, st_t) for ar, st_t in zip(f_regs, st_types, strict=True)]
        for f_regs, st_types in zip(acc_regs, acc_types, strict=True)
      ]

      if has_unseeded:
        # Branchless fast path if every fold is a pure primitive (no custom combine / carries)
        if all(info.primitive_op is not None and not f.combine and not f.carries for f, info in zip(folds, infos)):
          for fi, (info, st_types) in enumerate(zip(infos, acc_types, strict=True)):
            other = shfl_regs[fi][0]
            if info.has_safe_identity:
              comb = em.emit_combine(info.primitive_op, acc_regs[fi][0], other, st_types[0])  # type: ignore[arg-type]
              em.emit_mov(acc_regs[fi][0], comb, st_types[0])
            else:
              comb = em.emit_combine(info.primitive_op, acc_regs[fi][0], other, st_types[0])  # type: ignore[arg-type]
              p_has, p_ohas = em.new_pred(), em.new_pred()
              em.emit(f"setp.ne.u32 {p_has}, {has_r}, 0;", defs=(p_has,), uses=(has_r,))
              cand = em.emit_selp(p_has, comb, other, st_types[0])
              em.emit(f"setp.ne.u32 {p_ohas}, {ohas_r}, 0;", defs=(p_ohas,), uses=(ohas_r,))
              sel = em.emit_selp(p_ohas, cand, acc_regs[fi][0], st_types[0])
              em.emit_mov(acc_regs[fi][0], sel, st_types[0])
          em.emit(f"or.b32 {has_r}, {has_r}, {ohas_r};", defs=(has_r,), uses=(has_r, ohas_r))
        else:
          p_no_ohas = em.new_pred()
          l_skip_sh = em.new_label("L_sh_skip")
          em.emit(f"setp.eq.u32 {p_no_ohas}, {ohas_r}, 0;", defs=(p_no_ohas,), uses=(ohas_r,))
          em.emit(f"@{p_no_ohas} bra {l_skip_sh};", uses=(p_no_ohas,), side_effect=True)
          for fi, (f, info, st_types) in enumerate(zip(folds, infos, acc_types, strict=True)):
            if info.has_safe_identity:
              out_regs = em.emit_fold_combine_regs(f, info, acc_regs[fi], shfl_regs[fi])
              for ar, nr, st_t in zip(acc_regs[fi], out_regs, st_types, strict=True):
                em.emit_mov(ar, nr, st_t)
            else:
              p_has = em.new_pred()
              l_sc = em.new_label("L_sh_comb")
              l_sd = em.new_label("L_sh_done")
              em.emit(f"setp.ne.u32 {p_has}, {has_r}, 0;", defs=(p_has,), uses=(has_r,))
              em.emit(f"@{p_has} bra {l_sc};", uses=(p_has,), side_effect=True)
              for ar, ov, st_t in zip(acc_regs[fi], shfl_regs[fi], st_types, strict=True):
                em.emit_mov(ar, ov, st_t)
              em.emit(f"bra {l_sd};", side_effect=True)
              em.emit_label(l_sc)
              out_regs = em.emit_fold_combine_regs(f, info, acc_regs[fi], shfl_regs[fi], index_tiebreak=not is_ordered)
              for ar, nr, st_t in zip(acc_regs[fi], out_regs, st_types, strict=True):
                em.emit_mov(ar, nr, st_t)
              em.emit_label(l_sd)
          em.emit(f"mov.b32 {has_r}, 1;", defs=(has_r,))
          em.emit_label(l_skip_sh)
      else:
        for fi, (f, info, st_types) in enumerate(zip(folds, infos, acc_types, strict=True)):
          out_regs = em.emit_fold_combine_regs(f, info, acc_regs[fi], shfl_regs[fi])
          for ar, nr, st_t in zip(acc_regs[fi], out_regs, st_types, strict=True):
            em.emit_mov(ar, nr, st_t)

    # Declare broadcast vars at warp scope
    for bv in stage.broadcast_vars:
      if bv.uid not in declared_uids:
        r = em.ensure_var_reg(bv)
        em.emit_zero_reg(r, bv.type)
        declared_uids.add(bv.uid)

    # Lane 0 applies non-identity init and runs stage.after
    p_not_l0 = em.new_pred()
    l_after_l0 = em.new_label("L_after_l0")
    em.emit(f"setp.ne.u32 {p_not_l0}, {lane32_r}, 0;", defs=(p_not_l0,), uses=(lane32_r,))
    em.emit(f"@{p_not_l0} bra {l_after_l0};", uses=(p_not_l0,), side_effect=True)

    fold_res_uids: set[int] = set()
    for f, info, f_regs, st_types in zip(folds, infos, acc_regs, acc_types, strict=True):
      if f.init is not None and not _ptx_is_trivial_init(f, info):
        init_regs: list[str] = []
        ir0 = em.expr(f.init)
        if f.init.type.name != f.a.type.name:
          ir0 = em._emit_cast_reg(ir0, f.init.type, f.a.type)
        init_regs.append(ir0)
        for cy in f.carries:
          if cy.init is not None:
            irc = em.expr(cy.init)
            if cy.init.type.name != cy.a.type.name:
              irc = em._emit_cast_reg(irc, cy.init.type, cy.a.type)
          else:
            irc = em.new_reg(cy.a.type)
            em.emit_zero_reg(irc, cy.a.type)
          init_regs.append(irc)
        if has_unseeded:
          p_has = em.new_pred()
          l_ic = em.new_label("L_wr_ic")
          l_id = em.new_label("L_wr_id")
          em.emit(f"setp.ne.u32 {p_has}, {has_r}, 0;", defs=(p_has,), uses=(has_r,))
          em.emit(f"@{p_has} bra {l_ic};", uses=(p_has,), side_effect=True)
          for ar, irg, st_t in zip(f_regs, init_regs, st_types, strict=True):
            em.emit_mov(ar, irg, st_t)
          em.emit(f"bra {l_id};", side_effect=True)
          em.emit_label(l_ic)
          comb_regs = em.emit_fold_combine_regs(f, info, init_regs, f_regs)
          for ar, nr, st_t in zip(f_regs, comb_regs, st_types, strict=True):
            em.emit_mov(ar, nr, st_t)
          em.emit_label(l_id)
        else:
          comb_regs = em.emit_fold_combine_regs(f, info, init_regs, f_regs)
          for ar, nr, st_t in zip(f_regs, comb_regs, st_types, strict=True):
            em.emit_mov(ar, nr, st_t)
      res_vars = [f.result, *(cy.result for cy in f.carries)]
      for rv, ar, st_t in zip(res_vars, f_regs, st_types, strict=True):
        dst_r = em.ensure_var_reg(rv)
        src_r = em._emit_cast_reg(ar, st_t, rv.type) if st_t.name != rv.type.name else ar
        em.emit_mov(dst_r, src_r, rv.type)
        fold_res_uids.add(rv.uid)

    _init_locals(stage.after, fold_res_uids)
    em.block(stage.after)
    em.emit_label(l_after_l0)

    for bv in stage.broadcast_vars:
      br = em.ensure_var_reg(bv)
      bcast = em.emit_shfl_bcast(br, 0, bv.type)
      em.emit_mov(br, bcast, bv.type)

  if wplan.epilogue is not None and ep_opt is not None:
    ep = wplan.epilogue
    ep_hoisted, ep_body = ep_opt
    if ep_hoisted:
      _init_locals(ep_hoisted)
      em.block(ep_hoisted)
      declared_uids |= {h.var.uid for h in ep_hoisted}
    ep_multi = len(ep.index) > 1
    ep_skip = {v.uid for v in ep.index}
    ep_loop_idx = len(wplan.stages)
    ep_outer_cse = dict(em._cse)
    if not ep_multi and k_unroll_iters > 0:
      ep_k_r = em.ensure_var_reg(ep.index[0])
      for ki in range(k_unroll_iters):
        if ki == 0:
          em.emit(f"mov.b64 {ep_k_r}, {lane64_r};", defs=(ep_k_r,), uses=(lane64_r,))
        else:
          em.emit(f"add.s64 {ep_k_r}, {lane64_r}, {ki * 32};", defs=(ep_k_r,), uses=(lane64_r,))
        em._cse = dict(ep_outer_cse)
        _emit_rc_iter_preamble(ep_loop_idx, ep.index[0], ep_k_r)
        _init_locals(ep_body, ep_skip)
        em.block(ep_body)
    elif not ep_multi and _rc_active_for(ep_loop_idx):
      flat_r = em.ensure_var_reg(ep.index[0])
      l_eslow = em.new_label("L_ep_slow")
      l_edone = em.new_label("L_ep_done")
      em.emit(f"@!{p_rc} bra {l_eslow};", uses=(p_rc,), side_effect=True)
      em.emit(f"mov.b64 {flat_r}, {lane64_r};", defs=(flat_r,), uses=(lane64_r,))
      l_efh = em.new_label("L_epf_head")
      em.emit_label(l_efh)
      p_efd = em.new_pred()
      em.emit(f"setp.ge.s64 {p_efd}, {flat_r}, {k_r};", defs=(p_efd,), uses=(flat_r, k_r))
      em.emit(f"@{p_efd} bra {l_edone};", uses=(p_efd,), side_effect=True)
      em._cse = dict(ep_outer_cse)
      _emit_rc_iter_preamble(ep_loop_idx, ep.index[0], flat_r, branchless_smem=True)
      _init_locals(ep_body, ep_skip)
      em.block(ep_body)
      em.emit(f"add.s64 {flat_r}, {flat_r}, 32;", defs=(flat_r,), uses=(flat_r,))
      em.emit(f"bra {l_efh};", side_effect=True)
      em.emit_label(l_eslow)
      em.emit(f"mov.b64 {flat_r}, {lane64_r};", defs=(flat_r,), uses=(lane64_r,))
      l_esh = em.new_label("L_eps_head")
      em.emit_label(l_esh)
      p_esd = em.new_pred()
      em.emit(f"setp.ge.s64 {p_esd}, {flat_r}, {k_r};", defs=(p_esd,), uses=(flat_r, k_r))
      em.emit(f"@{p_esd} bra {l_edone};", uses=(p_esd,), side_effect=True)
      em._cse = dict(ep_outer_cse)
      _init_locals(ep_body, ep_skip)
      em.block(ep_body)
      em.emit(f"add.s64 {flat_r}, {flat_r}, 32;", defs=(flat_r,), uses=(flat_r,))
      em.emit(f"bra {l_esh};", side_effect=True)
      em.emit_label(l_edone)
    else:
      flat_r = em.new_b64() if ep_multi else em.ensure_var_reg(ep.index[0])
      em.emit(f"mov.b64 {flat_r}, {lane64_r};", defs=(flat_r,), uses=(lane64_r,))
      l_eh = em.new_label("L_ep_head")
      l_ee = em.new_label("L_ep_end")
      em.emit_label(l_eh)
      p_ed = em.new_pred()
      em.emit(f"setp.ge.s64 {p_ed}, {flat_r}, {k_r};", defs=(p_ed,), uses=(flat_r, k_r))
      em.emit(f"@{p_ed} bra {l_ee};", uses=(p_ed,), side_effect=True)
      if ep_multi:
        _emit_ptx_unravel(em, flat_r, ep.index, ep.shape)
      em._cse = dict(ep_outer_cse)
      if not ep_multi:
        _emit_rc_iter_preamble(ep_loop_idx, ep.index[0], flat_r)
      _init_locals(ep_body, ep_skip)
      em.block(ep_body)
      em.emit(f"add.s64 {flat_r}, {flat_r}, 32;", defs=(flat_r,), uses=(flat_r,))
      em.emit(f"bra {l_eh};", side_effect=True)
      em.emit_label(l_ee)
    em._cse = ep_outer_cse

  em.emit("ret;", side_effect=True)
  if em.errors != plan.errors:
    raise PtxUnsupported("error ID mismatch with CUDA plan")
  return PtxEntry(name=entry_name, params=params, reg_types=em.reg_types, insts=em.insts, declarations=rc_decls)


def _has_control_flow(stmts: list[ir.Stmt]) -> bool:
  return any(isinstance(s, (ir.If, ir.ForRange, ir.While)) for s in stmts)


def _prepare_scoped_locals(em: PtxEmitter, stmts: list[ir.Stmt], skip_uids: set[int]) -> None:
  """Bind fresh virtual registers for block-scoped local scalars (zero-initialized if control flow exists)."""
  locs = defined_vars(stmts, into_parloops=True)
  need_zero = _has_control_flow(stmts)
  for uid, v in sorted(locs.items()):
    if uid in skip_uids:
      continue
    if isinstance(v.type, BufType):
      raise PtxUnsupported("local buffer inside shared_tile kernel")
    em.var_regs.pop(uid, None)
    if need_zero:
      r = em.ensure_var_reg(v)
      em.emit_zero_reg(r, v.type)


def _match_fma_stage_mul(stplan: ir.SharedTilePlan) -> tuple[int, int] | None:
  """If ``stplan`` is a pure single-fold float32/float64 ``acc += sv_a * sv_b`` contraction,
  return ``(stage_idx_a, stage_idx_b)`` so the micro-tile emits direct ``fma.rn.{f32,f64}``."""
  if stplan.has_mixed_loads or len(stplan.mixed_folds) != 1:
    return None
  f = stplan.mixed_folds[0]
  if f.op != "add" or f.combine or f.carries or f.init is None:
    return None
  if f.a.type.name not in ("float32", "float64"):
    return None
  defs: dict[int, ir.Expr] = {}
  for s in stplan.mixed_body:
    if isinstance(s, ir.Comment):
      continue
    if not isinstance(s, ir.Assign):
      return None
    defs[s.var.uid] = s.value

  def unwrap(e: ir.Expr, depth: int = 8) -> ir.Expr:
    while depth > 0:
      if isinstance(e, ir.Cast) and e.type == f.a.type:
        if e.arg.type == f.a.type or (e.arg.type.low_precision and f.a.type.name == "float32"):
          e = e.arg
        else:
          break
      elif isinstance(e, ir.Var) and e.uid in defs:
        e = defs[e.uid]
      else:
        break
      depth -= 1
    return e

  val = unwrap(f.value)
  if not isinstance(val, ir.Prim) or val.op != "mul" or len(val.args) != 2 or val.type != f.a.type:
    return None
  a = unwrap(val.args[0])
  b = unwrap(val.args[1])
  if not (isinstance(a, ir.Var) and isinstance(b, ir.Var)):
    return None
  sv_by_uid = {sv.uid: idx for idx, sv in enumerate(stplan.stage_vars)}
  idx_a = sv_by_uid.get(a.uid)
  idx_b = sv_by_uid.get(b.uid)
  if idx_a is None or idx_b is None:
    return None
  for idx in (idx_a, idx_b):
    sv_t = stplan.stage_vars[idx].type
    if sv_t != f.a.type and not (sv_t.low_precision and f.a.type.name == "float32"):
      return None
  return idx_a, idx_b


def _emit_shared_tile_fold_step(
  em: PtxEmitter,
  f: ir.Fold,
  acc_r: str,
  pacc_rs: list[str],
  val_r: str,
  pval_rs: list[str],
  p_first_k: str | None,
  base_skip: set[int],
) -> None:
  """Emit one accumulation step updating ``acc_r`` (and any carried ``pacc_rs``)."""
  acc_t = f.a.type
  if not f.combine and not f.carries and f.op is not None:
    comb = em.emit_combine(f.op, acc_r, val_r, acc_t)
    if acc_t.low_precision and f.op in ("add", "mul"):
      comb = em._round_low_precision(comb, acc_t)
    if p_first_k is not None:
      ty = _PTX_ARITH_TYPE[acc_t.name]
      sel = em.new_reg(acc_t)
      em.emit(f"selp.{ty} {sel}, {val_r}, {comb}, {p_first_k};", defs=(sel,), uses=(val_r, comb, p_first_k))
      em.emit_mov(acc_r, sel, acc_t)
    else:
      em.emit_mov(acc_r, comb, acc_t)
    return

  def _emit_combine_body() -> None:
    a_copy = em.new_reg(f.a.type)
    em.emit_mov(a_copy, acc_r, f.a.type)
    em.var_regs[f.a.uid] = a_copy
    em.var_regs[f.b.uid] = val_r
    skip = base_skip | {f.a.uid, f.b.uid}
    for c, pacc, pval in zip(f.carries, pacc_rs, pval_rs, strict=True):
      ca_copy = em.new_reg(c.a.type)
      em.emit_mov(ca_copy, pacc, c.a.type)
      em.var_regs[c.a.uid] = ca_copy
      em.var_regs[c.b.uid] = pval
      skip.add(c.a.uid)
      skip.add(c.b.uid)
    _prepare_scoped_locals(em, f.combine, skip)
    em.block(f.combine)
    new_acc = em.expr(f.combined)
    if f.combined.type.name != acc_t.name:
      new_acc = em._emit_cast_reg(new_acc, f.combined.type, acc_t)
    new_paccs = []
    for c in f.carries:
      nc = em.expr(c.combined)
      if c.combined.type.name != c.a.type.name:
        nc = em._emit_cast_reg(nc, c.combined.type, c.a.type)
      new_paccs.append(nc)
    em.emit_mov(acc_r, new_acc, acc_t)
    for c, pacc, nc in zip(f.carries, pacc_rs, new_paccs, strict=True):
      em.emit_mov(pacc, nc, c.a.type)

  if p_first_k is not None:
    l_comb = em.new_label("L_fold_comb")
    l_done = em.new_label("L_fold_done")
    em.emit(f"@!{p_first_k} bra {l_comb};", uses=(p_first_k,), side_effect=True)
    em.emit_mov(acc_r, val_r, acc_t)
    for c, pacc, pval in zip(f.carries, pacc_rs, pval_rs, strict=True):
      em.emit_mov(pacc, pval, c.a.type)
    em.emit(f"bra {l_done};", side_effect=True)
    em.emit_label(l_comb)
    _emit_combine_body()
    em.emit_label(l_done)
  else:
    _emit_combine_body()


def _pick_ptx_simt_swizzle(
  fast_dim: int,
  itemsize: int,
  *,
  side: str,
  nat_t: bool,
) -> tuple[str, int]:
  """Choose bank-conflict-free XOR swizzle mode and row stride for a 2D SIMT SMEM tile.

  Applies XOR swizzling for power-of-two ``fast_dim >= 32`` on 16-bit and 32-bit
  stages (eliminating padding while maintaining zero SMEM bank conflicts). Returns
  ``("", 0)`` when ``fast_dim < 32`` or non-eligible so the caller uses padded stride.
  """
  if fast_dim < 32 or (fast_dim & (fast_dim - 1)) != 0 or itemsize not in (2, 4):
    return "", 0
  if itemsize == 4:
    if nat_t or side == "row":
      return "xor32_vec4", fast_dim
    return "xor32_elem", fast_dim
  # itemsize == 2 (float16 / bfloat16)
  if nat_t or side == "row":
    return ("xor16_64", fast_dim) if fast_dim >= 64 else ("xor16_32", fast_dim)
  return ("xor16_elem64", fast_dim) if fast_dim >= 64 else ("xor16_elem32", fast_dim)


def _swizzle_mask_const(row: int, swiz_mode: str) -> int:
  if swiz_mode == "xor32_vec4":
    return (row & 7) << 2
  if swiz_mode == "xor32_elem":
    return row & 31
  if swiz_mode == "xor16_64":
    return (row & 7) << 3
  if swiz_mode == "xor16_32":
    return ((row >> 1) & 3) << 3
  if swiz_mode == "xor16_elem64":
    return (row & 31) << 1
  if swiz_mode == "xor16_elem32":
    return (row & 15) << 1
  return 0


def _emit_ptx_swizzle_mask(em: PtxEmitter, row_r: str, swiz_mode: str) -> str:
  """Emit PTX ``and.b64`` / ``shl.b64`` instructions for the row-dependent XOR swizzle mask."""
  if swiz_mode == "xor32_vec4":
    t0, t1 = em.new_b64(), em.new_b64()
    em.emit(f"and.b64 {t0}, {row_r}, 7;", defs=(t0,), uses=(row_r,))
    em.emit(f"shl.b64 {t1}, {t0}, 2;", defs=(t1,), uses=(t0,))
    return t1
  if swiz_mode == "xor32_elem":
    t0 = em.new_b64()
    em.emit(f"and.b64 {t0}, {row_r}, 31;", defs=(t0,), uses=(row_r,))
    return t0
  if swiz_mode == "xor16_64":
    t0, t1 = em.new_b64(), em.new_b64()
    em.emit(f"and.b64 {t0}, {row_r}, 7;", defs=(t0,), uses=(row_r,))
    em.emit(f"shl.b64 {t1}, {t0}, 3;", defs=(t1,), uses=(t0,))
    return t1
  if swiz_mode == "xor16_32":
    t0, t1, t2 = em.new_b64(), em.new_b64(), em.new_b64()
    em.emit(f"shr.u64 {t0}, {row_r}, 1;", defs=(t0,), uses=(row_r,))
    em.emit(f"and.b64 {t1}, {t0}, 3;", defs=(t1,), uses=(t0,))
    em.emit(f"shl.b64 {t2}, {t1}, 3;", defs=(t2,), uses=(t1,))
    return t2
  if swiz_mode == "xor16_elem64":
    t0, t1 = em.new_b64(), em.new_b64()
    em.emit(f"and.b64 {t0}, {row_r}, 31;", defs=(t0,), uses=(row_r,))
    em.emit(f"shl.b64 {t1}, {t0}, 1;", defs=(t1,), uses=(t0,))
    return t1
  if swiz_mode == "xor16_elem32":
    t0, t1 = em.new_b64(), em.new_b64()
    em.emit(f"and.b64 {t0}, {row_r}, 15;", defs=(t0,), uses=(row_r,))
    em.emit(f"shl.b64 {t1}, {t0}, 1;", defs=(t1,), uses=(t0,))
    return t1
  raise ValueError(f"unknown swizzle mode {swiz_mode!r}")


def _emit_ptx_swizzle_col(em: PtxEmitter, row_r: str, col_r: str, swiz_mode: str) -> str:
  """Return swizzled column register ``col_r ^ mask(row_r)`` (or ``col_r`` when unswizzled)."""
  if not swiz_mode:
    return col_r
  mask_r = _emit_ptx_swizzle_mask(em, row_r, swiz_mode)
  out_r = em.new_b64()
  em.emit(f"xor.b64 {out_r}, {col_r}, {mask_r};", defs=(out_r,), uses=(col_r, mask_r))
  return out_r


def _plan_ptx_simt_stages(
  stplan: ir.SharedTilePlan,
  bm: int,
  bn: int,
  bk: int,
  *,
  arch_has_cp_async: bool,
) -> tuple[list[dict], int]:
  """Plan per-stage SMEM orientation, XOR swizzle / padding, ``cp.async`` width,
  and 16-byte-aligned byte offsets for one pipeline slot."""
  layouts: list[dict] = []
  rel_off = 0
  for s_idx, (st, side) in enumerate(zip(stplan.stages, stplan.stage_sides, strict=True)):
    elt = st.buf.type.elt
    info = _SCALAR_REG_CLASS.get(elt.name)
    if info is None:
      raise PtxUnsupported(f"unsupported stage element type {elt.name}")
    itemsize = info[2]
    item_shift = itemsize.bit_length() - 1
    if side == "k":
      if len(st.index) != 1 or st.index[0].type.name != "int64":
        raise PtxUnsupported("invalid k stage index")
      layouts.append(
        {
          "s_idx": s_idx,
          "side": "k",
          "elt": elt,
          "itemsize": itemsize,
          "item_shift": item_shift,
          "d0_fast": False,
          "nat_t": False,
          "slow_dim": 1,
          "fast_dim": bk,
          "stride": bk,
          "size": bk,
          "swiz_mode": "",
          "unit_load": None,
          "cp_mode": 0,
          "rel_off": rel_off,
        }
      )
      rel_off = (rel_off + bk * itemsize + 15) & ~15
      continue
    if side not in ("row", "col"):
      raise PtxUnsupported(f"unsupported stage side {side!r}")
    if len(st.index) != 2 or any(v.type.name != "int64" for v in st.index):
      raise PtxUnsupported(f"invalid {side} stage indices")
    dim_mn = bm if side == "row" else bn
    d0_fast = _stage_prefers_dim0_fast(st)
    fast_var = st.index[0] if d0_fast else st.index[1]
    unit_load = _extract_unit_stride_load(st, fast_var, expected_elt=elt) if arch_has_cp_async else None
    nat_t = d0_fast
    slow_dim, fast_dim = (bk, dim_mn) if nat_t else (dim_mn, bk)
    swiz_mode, swiz_stride = _pick_ptx_simt_swizzle(fast_dim, itemsize, side=side, nat_t=nat_t)
    vec_elts = (16 // itemsize) if itemsize in (2, 4, 8) else 0
    can_cg_16 = (
      unit_load is not None
      and vec_elts > 0
      and fast_dim % vec_elts == 0
      and ((fast_dim // vec_elts) & ((fast_dim // vec_elts) - 1)) == 0
    )
    if swiz_mode:
      stride = swiz_stride
      if swiz_mode in ("xor32_vec4", "xor16_64", "xor16_32") and can_cg_16:
        cp_mode = 16
      elif unit_load is not None and itemsize in (4, 8):
        cp_mode = itemsize
      else:
        cp_mode = 0
    elif nat_t:
      stride = fast_dim
      if can_cg_16:
        cp_mode = 16
      elif unit_load is not None and itemsize in (4, 8):
        cp_mode = itemsize
      else:
        cp_mode = 0
    elif side == "row":
      if can_cg_16:
        stride = bk + vec_elts
        cp_mode = 16
      else:
        stride = bk + 1
        cp_mode = itemsize if (unit_load is not None and itemsize in (4, 8)) else 0
    else:
      stride = bk + 1
      cp_mode = itemsize if (unit_load is not None and itemsize in (4, 8)) else 0
    size = slow_dim * stride
    layouts.append(
      {
        "s_idx": s_idx,
        "side": side,
        "elt": elt,
        "itemsize": itemsize,
        "item_shift": item_shift,
        "d0_fast": d0_fast,
        "nat_t": nat_t,
        "slow_dim": slow_dim,
        "fast_dim": fast_dim,
        "stride": stride,
        "size": size,
        "swiz_mode": swiz_mode,
        "unit_load": unit_load,
        "cp_mode": cp_mode,
        "rel_off": rel_off,
      }
    )
    rel_off = (rel_off + size * itemsize + 15) & ~15
  return layouts, rel_off


def _emit_shared_tile_entry(plan: KernelPlan, entry_name: str, *, arch: str = "sm_80") -> PtxEntry:
  """Emit direct PTX for a general SIMT ``SharedTilePlan`` block-tiled contraction kernel.

  Supports arbitrary user-defined ``TileStage`` prologues, ``mixed_body`` / ``mixed_folds``
  (including custom semirings and multi-carry folds), arbitrary epilogues, dynamic
  ``.extern .shared`` memory, 2/3-stage ``cp.async.{cg,ca}`` circular pipelining on
  ``sm_80+`` (with clean 1-stage synchronous fallback on ``sm_75`` and per-stage
  synchronous fallback for fused prologues), bank-conflict-free XOR swizzling, L2
  boustrophedon (snake) CTA swizzling, and ``8x8`` (``128x128x16``) micro-tiling.
  """
  stplan = plan.loop.shared_tile
  tiled_meta = plan.extra.get("tiled")
  if stplan is None or tiled_meta is None:
    raise PtxUnsupported("missing shared_tile plan or tiled launch metadata")

  # Cleanly decline features that belong on NVRTC (WMMA, split-K, row_fold, pre_checks)
  if tiled_meta.get("matrix_unit") is not None:
    raise PtxUnsupported("WMMA/matrix-unit tiled plan uses NVRTC")
  if tiled_meta.get("split_k") is not None:
    raise PtxUnsupported("split-K tiled plan uses NVRTC")
  if tiled_meta.get("variants"):
    raise PtxUnsupported("multi-variant tiled plan uses NVRTC")
  if stplan.row_fold is not None:
    raise PtxUnsupported("row_fold tiled plan uses NVRTC")
  if stplan.pre_checks:
    raise PtxUnsupported("pre_checks tiled plan uses NVRTC")
  if len(stplan.shape) < 2 or len(stplan.index) != len(stplan.shape):
    raise PtxUnsupported("invalid shared_tile shape/index rank")
  if len(stplan.reduce.shape) != 1 or len(stplan.reduce.index) != 1:
    raise PtxUnsupported("shared_tile requires 1D reduction axis")
  if len(stplan.stages) != len(stplan.stage_sides) or len(stplan.stages) != len(stplan.stage_vars):
    raise PtxUnsupported("inconsistent shared_tile stages")
  if any(v.type.name != "int64" for v in (*stplan.index, *stplan.reduce.index)):
    raise PtxUnsupported("non-int64 shared_tile loop index")

  bm = int(tiled_meta.get("bm", 0))
  bn = int(tiled_meta.get("bn", 0))
  bk = int(tiled_meta.get("bk", 0))
  tm = int(tiled_meta.get("tm", 0))
  tn = int(tiled_meta.get("tn", 0))
  threads = int(tiled_meta.get("threads", 0))
  if (
    threads != BLOCK_THREADS
    or bm <= 0
    or bn <= 0
    or bk <= 0
    or tm <= 0
    or tn <= 0
    or (bm & (bm - 1)) != 0
    or (bn & (bn - 1)) != 0
    or (bk & (bk - 1)) != 0
    or bm != tm * NTY
    or bn != tn * NTX
  ):
    raise PtxUnsupported(f"unsupported shared_tile geometry ({bm}, {bn}, {bk}, {tm}, {tn}, threads={threads})")

  # Reject ir.Check inside stage loads / mixed body / fold combine to prevent barrier deadlocks
  pre_barrier_stmts: list[ir.Stmt] = [*stplan.mixed_body]
  for st in stplan.stages:
    pre_barrier_stmts.extend(st.body)
  for f in stplan.mixed_folds:
    pre_barrier_stmts.extend(f.combine)
  if any(isinstance(s, ir.Check) for s in ir.walk_stmts(pre_barrier_stmts)):
    raise PtxUnsupported("a failing check before bar.sync could deadlock")

  sm_num = _parse_sm_number(arch)
  arch_has_cp_async = sm_num is not None and sm_num >= 80

  stage_layouts, slot_bytes = _plan_ptx_simt_stages(stplan, bm, bn, bk, arch_has_cp_async=arch_has_cp_async)
  has_async_stage = any(lay["cp_mode"] > 0 for lay in stage_layouts)
  req_dyn_smem = int(tiled_meta.get("dynamic_smem_bytes", 0))

  if req_dyn_smem > 0:
    if slot_bytes > req_dyn_smem:
      raise PtxUnsupported(f"shared memory {slot_bytes} bytes exceeds dynamic_smem_bytes {req_dyn_smem}")
    if arch_has_cp_async and has_async_stage and slot_bytes > 0:
      if 3 * slot_bytes <= req_dyn_smem:
        n_pipe = 3
      elif 2 * slot_bytes <= req_dyn_smem:
        n_pipe = 2
      else:
        n_pipe = 1
    else:
      n_pipe = 1
    total_smem = n_pipe * slot_bytes
    use_dyn_smem = total_smem > 0
    tiled_meta["ptx_dynamic_smem_bytes"] = int(total_smem) if use_dyn_smem else 0
  else:
    if slot_bytes > _MAX_STATIC_SMEM_BYTES:
      raise PtxUnsupported(f"shared memory {slot_bytes} bytes exceeds static limit {_MAX_STATIC_SMEM_BYTES}")
    if arch_has_cp_async and has_async_stage and slot_bytes > 0:
      if 3 * slot_bytes <= 36 * 1024:
        n_pipe = 3
      elif 2 * slot_bytes <= _MAX_STATIC_SMEM_BYTES:
        n_pipe = 2
      else:
        n_pipe = 1
    else:
      n_pipe = 1
    total_smem = n_pipe * slot_bytes
    use_dyn_smem = False
    tiled_meta["ptx_dynamic_smem_bytes"] = 0

  bm_shift = bm.bit_length() - 1
  bn_shift = bn.bit_length() - 1

  em = PtxEmitter(arch=arch, approx_math=bool(plan.extra.get("approx_math", False)))
  params, _total_r, _csize_r = em.load_params(plan.scalars, plan.bufs)

  # Block / thread coordinates: 16 x 16 = 256 threads per CTA
  r_cta, r_tid = em.new_b32(), em.new_b32()
  blk_r, tid_r = em.new_b64(), em.new_b64()
  tx_r, ty_r = em.new_b64(), em.new_b64()
  em.emit(f"mov.u32 {r_cta}, %ctaid.x;", defs=(r_cta,))
  em.emit(f"mov.u32 {r_tid}, %tid.x;", defs=(r_tid,))
  em.emit(f"cvt.u64.u32 {blk_r}, {r_cta};", defs=(blk_r,), uses=(r_cta,))
  em.emit(f"cvt.u64.u32 {tid_r}, {r_tid};", defs=(tid_r,), uses=(r_tid,))
  em.emit(f"and.b64 {tx_r}, {tid_r}, {NTX - 1};", defs=(tx_r,), uses=(tid_r,))
  em.emit(f"shr.u64 {ty_r}, {tid_r}, 4;", defs=(ty_r,), uses=(tid_r,))

  # Shape dimensions & L2 boustrophedon (snake) CTA swizzling (batch-first when rank > 2)
  m_r = em._to_i64(em.expr(stplan.shape[-2]), stplan.shape[-2].type)
  n_r = em._to_i64(em.expr(stplan.shape[-1]), stplan.shape[-1].type)
  k_r = em._to_i64(em.expr(stplan.reduce.shape[0]), stplan.reduce.shape[0].type)

  swizzle_raw = tiled_meta.get("swizzle_group")
  if swizzle_raw is not None:
    swizzle_group = int(swizzle_raw)
  else:
    ptx_elem_bytes = max((int(lay["itemsize"]) for lay in stage_layouts), default=4)
    ptx_k_hint = int(stplan.reduce.shape[0].value) if isinstance(stplan.reduce.shape[0], ir.Const) else None
    swizzle_group = choose_l2_swizzle_group(None, bm, bn, ptx_elem_bytes, k_hint=ptx_k_hint)

  n_pad, nb_n = em.new_b64(), em.new_b64()
  m_pad, nb_m = em.new_b64(), em.new_b64()
  em.emit(f"add.s64 {n_pad}, {n_r}, {bn - 1};", defs=(n_pad,), uses=(n_r,))
  em.emit(f"shr.s64 {nb_n}, {n_pad}, {bn_shift};", defs=(nb_n,), uses=(n_pad,))
  em.emit(f"add.s64 {m_pad}, {m_r}, {bm - 1};", defs=(m_pad,), uses=(m_r,))
  em.emit(f"shr.s64 {nb_m}, {m_pad}, {bm_shift};", defs=(nb_m,), uses=(m_pad,))

  if len(stplan.shape) > 2:
    tiles_mn = em.new_b64()
    bflat = em.new_b64()
    bflat_tiles = em.new_b64()
    tile_blk = em.new_b64()
    em.emit(f"mul.lo.s64 {tiles_mn}, {nb_m}, {nb_n};", defs=(tiles_mn,), uses=(nb_m, nb_n))
    em.emit(f"div.s64 {bflat}, {blk_r}, {tiles_mn};", defs=(bflat,), uses=(blk_r, tiles_mn))
    em.emit(f"mul.lo.s64 {bflat_tiles}, {bflat}, {tiles_mn};", defs=(bflat_tiles,), uses=(bflat, tiles_mn))
    em.emit(f"sub.s64 {tile_blk}, {blk_r}, {bflat_tiles};", defs=(tile_blk,), uses=(blk_r, bflat_tiles))
    blk_m, blk_n = emit_ptx_snake_tile_coords(em, tile_blk, nb_m, nb_n, swizzle_group)
    batch_dims = stplan.shape[:-2]
    batch_vars = stplan.index[:-2]
    for b_idx in range(len(batch_dims) - 1, 0, -1):
      d_r = em._to_i64(em.expr(batch_dims[b_idx]), batch_dims[b_idx].type)
      bv_r = em.ensure_var_reg(batch_vars[b_idx])
      next_bflat = em.new_b64()
      em.emit(f"rem.s64 {bv_r}, {bflat}, {d_r};", defs=(bv_r,), uses=(bflat, d_r))
      em.emit(f"div.s64 {next_bflat}, {bflat}, {d_r};", defs=(next_bflat,), uses=(bflat, d_r))
      bflat = next_bflat
    bv0_r = em.ensure_var_reg(batch_vars[0])
    em.emit(f"mov.b64 {bv0_r}, {bflat};", defs=(bv0_r,), uses=(bflat,))
  else:
    blk_m, blk_n = emit_ptx_snake_tile_coords(em, blk_r, nb_m, nb_n, swizzle_group)

  i0_r, j0_r = em.new_b64(), em.new_b64()
  em.emit(f"shl.b64 {i0_r}, {blk_m}, {bm_shift};", defs=(i0_r,), uses=(blk_m,))
  em.emit(f"shl.b64 {j0_r}, {blk_n}, {bn_shift};", defs=(j0_r,), uses=(blk_n,))

  # Uniform empty-reduction check (deadlock-free across the entire CTA)
  empty_err = next((f.empty for f in stplan.mixed_folds if f.init is None and f.empty is not None), None)
  if empty_err is not None:
    eid = em.error_id(empty_err)
    p_kpos = em.new_pred()
    p_mpos, p_npos, p_mnpos = em.new_pred(), em.new_pred(), em.new_pred()
    p_t0, p_do_fail = em.new_pred(), em.new_pred()
    l_k_ok = em.new_label("L_st_k_ok")
    l_empty_ret = em.new_label("L_st_empty_ret")
    em.emit(f"setp.gt.s64 {p_kpos}, {k_r}, 0;", defs=(p_kpos,), uses=(k_r,))
    em.emit(f"@{p_kpos} bra {l_k_ok};", uses=(p_kpos,), side_effect=True)
    em.emit(f"setp.gt.s64 {p_mpos}, {m_r}, 0;", defs=(p_mpos,), uses=(m_r,))
    em.emit(f"setp.gt.s64 {p_npos}, {n_r}, 0;", defs=(p_npos,), uses=(n_r,))
    em.emit(f"and.pred {p_mnpos}, {p_mpos}, {p_npos};", defs=(p_mnpos,), uses=(p_mpos, p_npos))
    em.emit(f"setp.eq.u32 {p_t0}, {r_tid}, 0;", defs=(p_t0,), uses=(r_tid,))
    em.emit(f"and.pred {p_do_fail}, {p_mnpos}, {p_t0};", defs=(p_do_fail,), uses=(p_mnpos, p_t0))
    em.emit(f"@!{p_do_fail} bra {l_empty_ret};", uses=(p_do_fail,), side_effect=True)
    em._emit_fail_body(eid, [], l_empty_ret)
    em.emit_label(l_k_ok)

  # Base shared-memory pointer (static parakeet_smem or dynamic parakeet_dyn_smem)
  smem_sym = "parakeet_dyn_smem" if use_dyn_smem else "parakeet_smem"
  smem_base: str | None = None
  if total_smem > 0:
    smem_base = em.new_b64()
    em.emit(f"mov.u64 {smem_base}, {smem_sym};", defs=(smem_base,))

  # Loop-invariant per-stage Phase 2 row byte offsets & XOR swizzle masks
  stage_row0_off: dict[int, str] = {}  # s_idx -> byte offset of (ty or tx) row from stage base (nat_t == False)
  stage_swiz_masks: dict[int, tuple[str, ...]] = {}  # s_idx -> 1 or 2 loop-invariant swizzle mask regs (nat_t == False)
  for lay in stage_layouts:
    s_idx = lay["s_idx"]
    side = lay["side"]
    if side == "k" or lay["nat_t"]:
      continue
    mn0_r = ty_r if side == "row" else tx_r
    row_stride_bytes = lay["stride"] * lay["itemsize"]
    off0 = em.new_b64()
    em.emit(f"mul.lo.s64 {off0}, {mn0_r}, {row_stride_bytes};", defs=(off0,), uses=(mn0_r,))
    stage_row0_off[s_idx] = off0
    swiz_mode = lay["swiz_mode"]
    if swiz_mode in ("xor32_vec4", "xor16_64", "xor16_32", "xor16_elem32"):
      stage_swiz_masks[s_idx] = (_emit_ptx_swizzle_mask(em, mn0_r, swiz_mode),)
    elif swiz_mode in ("xor32_elem", "xor16_elem64"):
      m_even = _emit_ptx_swizzle_mask(em, mn0_r, swiz_mode)
      mn1_r = em.new_b64()
      em.emit(f"add.s64 {mn1_r}, {mn0_r}, {NTY if side == 'row' else NTX};", defs=(mn1_r,), uses=(mn0_r,))
      m_odd = _emit_ptx_swizzle_mask(em, mn1_r, swiz_mode)
      stage_swiz_masks[s_idx] = (m_even, m_odd)

  # Register accumulators for TM x TN micro-tile across all folds (and any carries)
  acc_regs: list[list[list[str]]] = []
  pacc_regs: list[list[list[list[str]]]] = []
  for f in stplan.mixed_folds:
    init_r: str | None = None
    if f.init is not None:
      init_r = em.expr(f.init)
      if f.init.type.name != f.a.type.name:
        init_r = em._emit_cast_reg(init_r, f.init.type, f.a.type)
    f_acc: list[list[str]] = []
    f_pacc: list[list[list[str]]] = [[[] for _ in range(tn)] for _ in range(tm)]
    for mi in range(tm):
      row_acc: list[str] = []
      for nj in range(tn):
        ar = em.new_reg(f.a.type)
        if init_r is not None:
          em.emit_mov(ar, init_r, f.a.type)
        else:
          em.emit_zero_reg(ar, f.a.type)
        row_acc.append(ar)
        for c in f.carries:
          pr = em.new_reg(c.a.type)
          em.emit_zero_reg(pr, c.a.type)
          f_pacc[mi][nj].append(pr)
      f_acc.append(row_acc)
    acc_regs.append(f_acc)
    pacc_regs.append(f_pacc)

  # Inspect which coordinate vars mixed_body / mixed_folds reference
  mixed_used = used_vars(stplan.mixed_body)
  for f in stplan.mixed_folds:
    for e in (f.value, *(c.value for c in f.carries)):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Var):
          mixed_used[x.uid] = x
  i_var, j_var = stplan.index[-2], stplan.index[-1]
  k_var = stplan.reduce.index[0]
  mixed_uses_i = i_var.uid in mixed_used
  mixed_uses_j = j_var.uid in mixed_used
  mixed_uses_k = k_var.uid in mixed_used
  base_skip: set[int] = {v.uid for v in plan.scalars} | {v.uid for v in stplan.index[:-2]}
  stage_var_uids = {sv.uid for sv in stplan.stage_vars}

  # Shape-divisibility facts for interior tile fast path
  m_div_bm = isinstance(stplan.shape[-2], ir.Const) and int(stplan.shape[-2].value) % bm == 0
  n_div_bn = isinstance(stplan.shape[-1], ir.Const) and int(stplan.shape[-1].value) % bn == 0
  k_div_bk = isinstance(stplan.reduce.shape[0], ir.Const) and int(stplan.reduce.shape[0].value) % bk == 0
  if stplan.dim_hints is not None:
    mh, nh, kh = stplan.dim_hints
    m_div_bm = m_div_bm or mh.divisible_by(bm)
    n_div_bn = n_div_bn or nh.divisible_by(bn)
    k_div_bk = k_div_bk or kh.divisible_by(bk)

  fma_pair = _match_fma_stage_mul(stplan)
  has_unseeded = any(f.init is None for f in stplan.mixed_folds)

  def _build_tile_coords(base_r: str, t_r: str, count: int, step: int) -> list[str]:
    out: list[str] = []
    for idx_t in range(count):
      c_reg = em.new_b64()
      if idx_t == 0:
        em.emit(f"add.s64 {c_reg}, {base_r}, {t_r};", defs=(c_reg,), uses=(base_r, t_r))
      else:
        t = em.new_b64()
        em.emit(f"add.s64 {t}, {t_r}, {idx_t * step};", defs=(t,), uses=(t_r,))
        em.emit(f"add.s64 {c_reg}, {base_r}, {t};", defs=(c_reg,), uses=(base_r, t))
      out.append(c_reg)
    return out

  # Only keep i_tile_regs / j_tile_regs live across K-loop if mixed_body actually reads them
  # (saves 32 32-bit registers across the inner K-loop for 8x8 register micro-tiling).
  i_tile_regs: list[str] = _build_tile_coords(i0_r, ty_r, tm, NTY) if (stplan.has_mixed_loads or mixed_uses_i) else []
  j_tile_regs: list[str] = _build_tile_coords(j0_r, tx_r, tn, NTX) if (stplan.has_mixed_loads or mixed_uses_j) else []

  # ---- Phase 1 helper: cooperative load of all stages into a pipeline slot ----

  def _emit_zero_raw_16b(sh_addr: str) -> None:
    z64 = em.new_b64()
    em.emit(f"mov.b64 {z64}, 0;", defs=(z64,))
    em.emit(f"st.shared.u64 [{sh_addr}], {z64};", uses=(sh_addr, z64), side_effect=True)
    em.emit(f"st.shared.u64 [{sh_addr}+8], {z64};", uses=(sh_addr, z64), side_effect=True)

  def _emit_raw_copy_elem(sh_addr: str, g_addr: str, itemsize: int, byte_off: int) -> None:
    raw_ty = {2: "u16", 4: "u32", 8: "u64"}[itemsize]
    tmp = em.new_b16() if itemsize == 2 else (em.new_b32() if itemsize == 4 else em.new_b64())
    g_expr = f"{g_addr}+{byte_off}" if byte_off > 0 else g_addr
    s_expr = f"{sh_addr}+{byte_off}" if byte_off > 0 else sh_addr
    em.emit(f"ld.global.{raw_ty} {tmp}, [{g_expr}];", defs=(tmp,), uses=(g_addr,))
    em.emit(f"st.shared.{raw_ty} [{s_expr}], {tmp};", uses=(sh_addr, tmp), side_effect=True)

  def _emit_raw_zero_elem(sh_addr: str, itemsize: int, byte_off: int) -> None:
    raw_ty = {2: "u16", 4: "u32", 8: "u64"}[itemsize]
    b_ty = {2: "b16", 4: "b32", 8: "b64"}[itemsize]
    z = em.new_b16() if itemsize == 2 else (em.new_b32() if itemsize == 4 else em.new_b64())
    s_expr = f"{sh_addr}+{byte_off}" if byte_off > 0 else sh_addr
    em.emit(f"mov.{b_ty} {z}, 0;", defs=(z,))
    em.emit(f"st.shared.{raw_ty} [{s_expr}], {z};", uses=(sh_addr, z), side_effect=True)

  def _emit_stage_load(lay: dict, slot_base: str, k_base_r: str) -> None:
    s_idx = lay["s_idx"]
    st = stplan.stages[s_idx]
    side = lay["side"]
    elt = lay["elt"]
    itemsize = lay["itemsize"]
    item_shift = lay["item_shift"]
    rel_off = lay["rel_off"]
    if rel_off == 0:
      sh_base = slot_base
    else:
      sh_base = em.new_b64()
      em.emit(f"add.u64 {sh_base}, {slot_base}, {rel_off};", defs=(sh_base,), uses=(slot_base,))

    if side == "k":
      p_tlt = em.new_pred()
      l_ks_done = em.new_label("L_ks_done")
      em.emit(f"setp.lt.s64 {p_tlt}, {tid_r}, {bk};", defs=(p_tlt,), uses=(tid_r,))
      em.emit(f"@!{p_tlt} bra {l_ks_done};", uses=(p_tlt,), side_effect=True)
      v_k_r = em.new_b64()
      em.emit(f"add.s64 {v_k_r}, {k_base_r}, {tid_r};", defs=(v_k_r,), uses=(k_base_r, tid_r))
      em.var_regs[st.index[0].uid] = v_k_r
      if itemsize > 1:
        sh_boff = em.new_b64()
        em.emit(f"shl.b64 {sh_boff}, {tid_r}, {item_shift};", defs=(sh_boff,), uses=(tid_r,))
      else:
        sh_boff = tid_r
      sh_addr = em.new_b64()
      em.emit(f"add.u64 {sh_addr}, {sh_base}, {sh_boff};", defs=(sh_addr,), uses=(sh_base, sh_boff))
      st_skip = base_skip | {st.index[0].uid}
      if k_div_bk:
        _prepare_scoped_locals(em, st.body, st_skip)
        em.block(st.body)
        val_r = em.expr(st.value)
        if st.value.type.name != elt.name:
          val_r = em._emit_cast_reg(val_r, st.value.type, elt)
        em.emit_shared_store(sh_addr, val_r, elt)
      else:
        p_in = em.new_pred()
        l_oob = em.new_label("L_ks_oob")
        l_fin = em.new_label("L_ks_fin")
        em.emit(f"setp.lt.s64 {p_in}, {v_k_r}, {k_r};", defs=(p_in,), uses=(v_k_r, k_r))
        em.emit(f"@!{p_in} bra {l_oob};", uses=(p_in,), side_effect=True)
        _prepare_scoped_locals(em, st.body, st_skip)
        em.block(st.body)
        val_r = em.expr(st.value)
        if st.value.type.name != elt.name:
          val_r = em._emit_cast_reg(val_r, st.value.type, elt)
        em.emit_shared_store(sh_addr, val_r, elt)
        em.emit(f"bra {l_fin};", side_effect=True)
        em.emit_label(l_oob)
        z_r = em.new_reg(elt)
        em.emit_zero_reg(z_r, elt)
        em.emit_shared_store(sh_addr, z_r, elt)
        em.emit_label(l_fin)
      em.emit_label(l_ks_done)
      return

    d0_fast = lay["d0_fast"]
    nat_t = lay["nat_t"]
    slow_dim = lay["slow_dim"]
    fast_dim = lay["fast_dim"]
    stride = lay["stride"]
    swiz_mode = lay["swiz_mode"]
    cp_mode = lay["cp_mode"]
    unit_load = lay["unit_load"]
    mn_base = i0_r if side == "row" else j0_r
    mn_lim = m_r if side == "row" else n_r
    mn_full = m_div_bm if side == "row" else n_div_bn

    if nat_t:
      slow_var, fast_var = st.index[1], st.index[0]
      slow_base, fast_base = k_base_r, mn_base
      slow_lim, fast_lim = k_r, mn_lim
      slow_full, fast_full = k_div_bk, mn_full
    else:
      slow_var, fast_var = st.index[0], st.index[1]
      slow_base, fast_base = mn_base, k_base_r
      slow_lim, fast_lim = mn_lim, k_r
      slow_full, fast_full = mn_full, k_div_bk

    st_skip = base_skip | {st.index[0].uid, st.index[1].uid}

    if cp_mode == 16 and unit_load is not None:
      u_buf, u_prep, u_idx = unit_load
      g_base = em.buf_regs.get(u_buf.uid)
      if g_base is None:
        raise PtxUnsupported(f"unmapped buffer {u_buf.name}")
      vec_elts = 16 // itemsize
      vec_shift = vec_elts.bit_length() - 1
      chunks_per_row = fast_dim // vec_elts
      chunks_shift = chunks_per_row.bit_length() - 1
      total_chunks = slow_dim * chunks_per_row
      align_idx = 0 if d0_fast else 1
      aligned_16 = itemsize >= 4 and s_idx < len(stplan.stage_align4) and bool(stplan.stage_align4[s_idx][align_idx])

      use_loop = total_chunks > BLOCK_THREADS
      l_end = em.new_label("L_cpg_end")
      if use_loop:
        c_r = em.new_b64()
        em.emit(f"mov.b64 {c_r}, {tid_r};", defs=(c_r,), uses=(tid_r,))
        l_head = em.new_label("L_cpg_head")
        em.emit_label(l_head)
        p_done = em.new_pred()
        em.emit(f"setp.ge.s64 {p_done}, {c_r}, {total_chunks};", defs=(p_done,), uses=(c_r,))
        em.emit(f"@{p_done} bra {l_end};", uses=(p_done,), side_effect=True)
      elif total_chunks < BLOCK_THREADS:
        c_r = tid_r
        p_done = em.new_pred()
        em.emit(f"setp.ge.s64 {p_done}, {c_r}, {total_chunks};", defs=(p_done,), uses=(c_r,))
        em.emit(f"@{p_done} bra {l_end};", uses=(p_done,), side_effect=True)
      else:
        c_r = tid_r

      ts_r, tf_chk, tf_r = em.new_b64(), em.new_b64(), em.new_b64()
      em.emit(f"shr.s64 {ts_r}, {c_r}, {chunks_shift};", defs=(ts_r,), uses=(c_r,))
      em.emit(f"and.b64 {tf_chk}, {c_r}, {chunks_per_row - 1};", defs=(tf_chk,), uses=(c_r,))
      em.emit(f"shl.b64 {tf_r}, {tf_chk}, {vec_shift};", defs=(tf_r,), uses=(tf_chk,))
      v_slow_r, v_fast_r = em.new_b64(), em.new_b64()
      em.emit(f"add.s64 {v_slow_r}, {slow_base}, {ts_r};", defs=(v_slow_r,), uses=(slow_base, ts_r))
      em.emit(f"add.s64 {v_fast_r}, {fast_base}, {tf_r};", defs=(v_fast_r,), uses=(fast_base, tf_r))
      em.var_regs[slow_var.uid] = v_slow_r
      em.var_regs[fast_var.uid] = v_fast_r

      tf_swiz = _emit_ptx_swizzle_col(em, ts_r, tf_r, swiz_mode)
      sh_row_off, sh_eidx, sh_boff, sh_addr = em.new_b64(), em.new_b64(), em.new_b64(), em.new_b64()
      em.emit(f"mul.lo.s64 {sh_row_off}, {ts_r}, {stride};", defs=(sh_row_off,), uses=(ts_r,))
      em.emit(f"add.s64 {sh_eidx}, {sh_row_off}, {tf_swiz};", defs=(sh_eidx,), uses=(sh_row_off, tf_swiz))
      em.emit(f"shl.b64 {sh_boff}, {sh_eidx}, {item_shift};", defs=(sh_boff,), uses=(sh_eidx,))
      em.emit(f"add.u64 {sh_addr}, {sh_base}, {sh_boff};", defs=(sh_addr,), uses=(sh_base, sh_boff))

      def _emit_cg_copy(gaddr_r: str) -> None:
        if aligned_16:
          em.emit_cp_async(sh_addr, gaddr_r, 16, cache_op="cg")
        else:
          aln_r = em.new_b64()
          p_aln = em.new_pred()
          l_unaln = em.new_label("L_cpg_unaln")
          l_cdone = em.new_label("L_cpg_done")
          em.emit(f"and.b64 {aln_r}, {gaddr_r}, 15;", defs=(aln_r,), uses=(gaddr_r,))
          em.emit(f"setp.eq.u64 {p_aln}, {aln_r}, 0;", defs=(p_aln,), uses=(aln_r,))
          em.emit(f"@!{p_aln} bra {l_unaln};", uses=(p_aln,), side_effect=True)
          em.emit_cp_async(sh_addr, gaddr_r, 16, cache_op="cg")
          em.emit(f"bra {l_cdone};", side_effect=True)
          em.emit_label(l_unaln)
          for v_i in range(vec_elts):
            _emit_raw_copy_elem(sh_addr, gaddr_r, itemsize, v_i * itemsize)
          em.emit_label(l_cdone)

      def _compute_gaddr() -> str:
        _prepare_scoped_locals(em, u_prep, st_skip)
        em.block(u_prep)
        goff_r = em._to_i64(em.expr(u_idx), u_idx.type)
        g_boff, gaddr_r = em.new_b64(), em.new_b64()
        em.emit(f"shl.b64 {g_boff}, {goff_r}, {item_shift};", defs=(g_boff,), uses=(goff_r,))
        em.emit(f"add.u64 {gaddr_r}, {g_base}, {g_boff};", defs=(gaddr_r,), uses=(g_base, g_boff))
        return gaddr_r

      if slow_full and fast_full:
        _emit_cg_copy(_compute_gaddr())
      else:
        l_slow_oob = em.new_label("L_cpg_soob") if not slow_full else None
        l_chunk_done = em.new_label("L_cpg_cdone")
        if l_slow_oob is not None:
          p_s = em.new_pred()
          em.emit(f"setp.lt.s64 {p_s}, {v_slow_r}, {slow_lim};", defs=(p_s,), uses=(v_slow_r, slow_lim))
          em.emit(f"@!{p_s} bra {l_slow_oob};", uses=(p_s,), side_effect=True)
        gaddr_r = _compute_gaddr()
        if fast_full:
          _emit_cg_copy(gaddr_r)
        else:
          v_fast_end = em.new_b64()
          p_f = em.new_pred()
          l_ftail = em.new_label("L_cpg_ftail")
          em.emit(f"add.s64 {v_fast_end}, {v_fast_r}, {vec_elts - 1};", defs=(v_fast_end,), uses=(v_fast_r,))
          em.emit(f"setp.lt.s64 {p_f}, {v_fast_end}, {fast_lim};", defs=(p_f,), uses=(v_fast_end, fast_lim))
          em.emit(f"@!{p_f} bra {l_ftail};", uses=(p_f,), side_effect=True)
          _emit_cg_copy(gaddr_r)
          em.emit(f"bra {l_chunk_done};", side_effect=True)
          em.emit_label(l_ftail)
          for v_i in range(vec_elts):
            if v_i == 0:
              fv_i = v_fast_r
            else:
              fv_i = em.new_b64()
              em.emit(f"add.s64 {fv_i}, {v_fast_r}, {v_i};", defs=(fv_i,), uses=(v_fast_r,))
            p_vi = em.new_pred()
            l_tz = em.new_label("L_cpg_tz")
            l_td = em.new_label("L_cpg_td")
            em.emit(f"setp.lt.s64 {p_vi}, {fv_i}, {fast_lim};", defs=(p_vi,), uses=(fv_i, fast_lim))
            em.emit(f"@!{p_vi} bra {l_tz};", uses=(p_vi,), side_effect=True)
            _emit_raw_copy_elem(sh_addr, gaddr_r, itemsize, v_i * itemsize)
            em.emit(f"bra {l_td};", side_effect=True)
            em.emit_label(l_tz)
            _emit_raw_zero_elem(sh_addr, itemsize, v_i * itemsize)
            em.emit_label(l_td)
        if l_slow_oob is not None:
          em.emit(f"bra {l_chunk_done};", side_effect=True)
          em.emit_label(l_slow_oob)
          _emit_zero_raw_16b(sh_addr)
        em.emit_label(l_chunk_done)

      if use_loop:
        em.emit(f"add.s64 {c_r}, {c_r}, {BLOCK_THREADS};", defs=(c_r,), uses=(c_r,))
        em.emit(f"bra {l_head};", side_effect=True)
      if use_loop or total_chunks < BLOCK_THREADS:
        em.emit_label(l_end)
      return

    if cp_mode in (4, 8) and unit_load is not None:
      u_buf, u_prep, u_idx = unit_load
      g_base = em.buf_regs.get(u_buf.uid)
      if g_base is None:
        raise PtxUnsupported(f"unmapped buffer {u_buf.name}")
      total_elts = slow_dim * fast_dim
      fast_shift = fast_dim.bit_length() - 1
      use_loop = total_elts > BLOCK_THREADS
      l_end = em.new_label("L_cpa_end")
      if use_loop:
        idx_r = em.new_b64()
        em.emit(f"mov.b64 {idx_r}, {tid_r};", defs=(idx_r,), uses=(tid_r,))
        l_head = em.new_label("L_cpa_head")
        em.emit_label(l_head)
        p_done = em.new_pred()
        em.emit(f"setp.ge.s64 {p_done}, {idx_r}, {total_elts};", defs=(p_done,), uses=(idx_r,))
        em.emit(f"@{p_done} bra {l_end};", uses=(p_done,), side_effect=True)
      elif total_elts < BLOCK_THREADS:
        idx_r = tid_r
        p_done = em.new_pred()
        em.emit(f"setp.ge.s64 {p_done}, {idx_r}, {total_elts};", defs=(p_done,), uses=(idx_r,))
        em.emit(f"@{p_done} bra {l_end};", uses=(p_done,), side_effect=True)
      else:
        idx_r = tid_r

      ts_r, tf_r = em.new_b64(), em.new_b64()
      em.emit(f"shr.s64 {ts_r}, {idx_r}, {fast_shift};", defs=(ts_r,), uses=(idx_r,))
      em.emit(f"and.b64 {tf_r}, {idx_r}, {fast_dim - 1};", defs=(tf_r,), uses=(idx_r,))
      v_slow_r, v_fast_r = em.new_b64(), em.new_b64()
      em.emit(f"add.s64 {v_slow_r}, {slow_base}, {ts_r};", defs=(v_slow_r,), uses=(slow_base, ts_r))
      em.emit(f"add.s64 {v_fast_r}, {fast_base}, {tf_r};", defs=(v_fast_r,), uses=(fast_base, tf_r))
      em.var_regs[slow_var.uid] = v_slow_r
      em.var_regs[fast_var.uid] = v_fast_r

      tf_swiz = _emit_ptx_swizzle_col(em, ts_r, tf_r, swiz_mode)
      sh_row_off, sh_eidx, sh_boff, sh_addr = em.new_b64(), em.new_b64(), em.new_b64(), em.new_b64()
      em.emit(f"mul.lo.s64 {sh_row_off}, {ts_r}, {stride};", defs=(sh_row_off,), uses=(ts_r,))
      em.emit(f"add.s64 {sh_eidx}, {sh_row_off}, {tf_swiz};", defs=(sh_eidx,), uses=(sh_row_off, tf_swiz))
      em.emit(f"shl.b64 {sh_boff}, {sh_eidx}, {item_shift};", defs=(sh_boff,), uses=(sh_eidx,))
      em.emit(f"add.u64 {sh_addr}, {sh_base}, {sh_boff};", defs=(sh_addr,), uses=(sh_base, sh_boff))

      def _emit_ca_load() -> None:
        _prepare_scoped_locals(em, u_prep, st_skip)
        em.block(u_prep)
        goff_r = em._to_i64(em.expr(u_idx), u_idx.type)
        g_boff, gaddr_r = em.new_b64(), em.new_b64()
        em.emit(f"shl.b64 {g_boff}, {goff_r}, {item_shift};", defs=(g_boff,), uses=(goff_r,))
        em.emit(f"add.u64 {gaddr_r}, {g_base}, {g_boff};", defs=(gaddr_r,), uses=(g_base, g_boff))
        em.emit_cp_async(sh_addr, gaddr_r, cp_mode, cache_op="ca")

      if slow_full and fast_full:
        _emit_ca_load()
      else:
        if not slow_full and not fast_full:
          p_s, p_f, p_in = em.new_pred(), em.new_pred(), em.new_pred()
          em.emit(f"setp.lt.s64 {p_s}, {v_slow_r}, {slow_lim};", defs=(p_s,), uses=(v_slow_r, slow_lim))
          em.emit(f"setp.lt.s64 {p_f}, {v_fast_r}, {fast_lim};", defs=(p_f,), uses=(v_fast_r, fast_lim))
          em.emit(f"and.pred {p_in}, {p_s}, {p_f};", defs=(p_in,), uses=(p_s, p_f))
        elif not slow_full:
          p_in = em.new_pred()
          em.emit(f"setp.lt.s64 {p_in}, {v_slow_r}, {slow_lim};", defs=(p_in,), uses=(v_slow_r, slow_lim))
        else:
          p_in = em.new_pred()
          em.emit(f"setp.lt.s64 {p_in}, {v_fast_r}, {fast_lim};", defs=(p_in,), uses=(v_fast_r, fast_lim))
        l_oob = em.new_label("L_cpa_oob")
        l_done = em.new_label("L_cpa_done")
        em.emit(f"@!{p_in} bra {l_oob};", uses=(p_in,), side_effect=True)
        _emit_ca_load()
        em.emit(f"bra {l_done};", side_effect=True)
        em.emit_label(l_oob)
        _emit_raw_zero_elem(sh_addr, itemsize, 0)
        em.emit_label(l_done)

      if use_loop:
        em.emit(f"add.s64 {idx_r}, {idx_r}, {BLOCK_THREADS};", defs=(idx_r,), uses=(idx_r,))
        em.emit(f"bra {l_head};", side_effect=True)
      if use_loop or total_elts < BLOCK_THREADS:
        em.emit_label(l_end)
      return

    # Synchronous cooperative load (fused prologues, sm_75 fallback, widening stages, bool)
    total_elts = slow_dim * fast_dim
    fast_shift = fast_dim.bit_length() - 1
    use_loop = total_elts > BLOCK_THREADS
    l_st_e = em.new_label("L_st_end")
    if use_loop:
      idx_r = em.new_b64()
      em.emit(f"mov.b64 {idx_r}, {tid_r};", defs=(idx_r,), uses=(tid_r,))
      l_st_h = em.new_label("L_st_head")
      em.emit_label(l_st_h)
      p_st_done = em.new_pred()
      em.emit(f"setp.ge.s64 {p_st_done}, {idx_r}, {total_elts};", defs=(p_st_done,), uses=(idx_r,))
      em.emit(f"@{p_st_done} bra {l_st_e};", uses=(p_st_done,), side_effect=True)
    elif total_elts < BLOCK_THREADS:
      idx_r = tid_r
      p_st_done = em.new_pred()
      em.emit(f"setp.ge.s64 {p_st_done}, {idx_r}, {total_elts};", defs=(p_st_done,), uses=(idx_r,))
      em.emit(f"@{p_st_done} bra {l_st_e};", uses=(p_st_done,), side_effect=True)
    else:
      idx_r = tid_r

    ts_r, tf_r = em.new_b64(), em.new_b64()
    em.emit(f"shr.s64 {ts_r}, {idx_r}, {fast_shift};", defs=(ts_r,), uses=(idx_r,))
    em.emit(f"and.b64 {tf_r}, {idx_r}, {fast_dim - 1};", defs=(tf_r,), uses=(idx_r,))
    v_slow_r, v_fast_r = em.new_b64(), em.new_b64()
    em.emit(f"add.s64 {v_slow_r}, {slow_base}, {ts_r};", defs=(v_slow_r,), uses=(slow_base, ts_r))
    em.emit(f"add.s64 {v_fast_r}, {fast_base}, {tf_r};", defs=(v_fast_r,), uses=(fast_base, tf_r))
    em.var_regs[slow_var.uid] = v_slow_r
    em.var_regs[fast_var.uid] = v_fast_r

    tf_swiz = _emit_ptx_swizzle_col(em, ts_r, tf_r, swiz_mode)
    sh_row_off, sh_eidx = em.new_b64(), em.new_b64()
    em.emit(f"mul.lo.s64 {sh_row_off}, {ts_r}, {stride};", defs=(sh_row_off,), uses=(ts_r,))
    em.emit(f"add.s64 {sh_eidx}, {sh_row_off}, {tf_swiz};", defs=(sh_eidx,), uses=(sh_row_off, tf_swiz))
    if itemsize > 1:
      sh_boff = em.new_b64()
      em.emit(f"shl.b64 {sh_boff}, {sh_eidx}, {item_shift};", defs=(sh_boff,), uses=(sh_eidx,))
    else:
      sh_boff = sh_eidx
    sh_addr = em.new_b64()
    em.emit(f"add.u64 {sh_addr}, {sh_base}, {sh_boff};", defs=(sh_addr,), uses=(sh_base, sh_boff))

    if slow_full and fast_full:
      _prepare_scoped_locals(em, st.body, st_skip)
      em.block(st.body)
      val_r = em.expr(st.value)
      if st.value.type.name != elt.name:
        val_r = em._emit_cast_reg(val_r, st.value.type, elt)
      em.emit_shared_store(sh_addr, val_r, elt)
    else:
      if not slow_full and not fast_full:
        p_s, p_f, p_in = em.new_pred(), em.new_pred(), em.new_pred()
        em.emit(f"setp.lt.s64 {p_s}, {v_slow_r}, {slow_lim};", defs=(p_s,), uses=(v_slow_r, slow_lim))
        em.emit(f"setp.lt.s64 {p_f}, {v_fast_r}, {fast_lim};", defs=(p_f,), uses=(v_fast_r, fast_lim))
        em.emit(f"and.pred {p_in}, {p_s}, {p_f};", defs=(p_in,), uses=(p_s, p_f))
      elif not slow_full:
        p_in = em.new_pred()
        em.emit(f"setp.lt.s64 {p_in}, {v_slow_r}, {slow_lim};", defs=(p_in,), uses=(v_slow_r, slow_lim))
      else:
        p_in = em.new_pred()
        em.emit(f"setp.lt.s64 {p_in}, {v_fast_r}, {fast_lim};", defs=(p_in,), uses=(v_fast_r, fast_lim))
      l_oob = em.new_label("L_st_oob")
      l_done = em.new_label("L_st_done")
      em.emit(f"@!{p_in} bra {l_oob};", uses=(p_in,), side_effect=True)
      _prepare_scoped_locals(em, st.body, st_skip)
      em.block(st.body)
      val_r = em.expr(st.value)
      if st.value.type.name != elt.name:
        val_r = em._emit_cast_reg(val_r, st.value.type, elt)
      em.emit_shared_store(sh_addr, val_r, elt)
      em.emit(f"bra {l_done};", side_effect=True)
      em.emit_label(l_oob)
      z_r = em.new_reg(elt)
      em.emit_zero_reg(z_r, elt)
      em.emit_shared_store(sh_addr, z_r, elt)
      em.emit_label(l_done)

    if use_loop:
      em.emit(f"add.s64 {idx_r}, {idx_r}, {BLOCK_THREADS};", defs=(idx_r,), uses=(idx_r,))
      em.emit(f"bra {l_st_h};", side_effect=True)
    if use_loop or total_elts < BLOCK_THREADS:
      em.emit_label(l_st_e)

  def _emit_all_stages(slot_base: str | None, k_base_r: str) -> None:
    if slot_base is None:
      return
    for lay in stage_layouts:
      _emit_stage_load(lay, slot_base, k_base_r)

  # ---- Phase 2 helper: register-blocked TM x TN micro-tile compute ----

  def _emit_compute_k_tile(cur_slot_base: str | None, k0_reg: str) -> None:
    cur_stage_bases: list[str] = []
    cur_row0_bases: dict[int, str] = {}
    if cur_slot_base is not None:
      for lay in stage_layouts:
        s_idx = lay["s_idx"]
        rel_off = lay["rel_off"]
        if rel_off == 0:
          sb = cur_slot_base
        else:
          sb = em.new_b64()
          em.emit(f"add.u64 {sb}, {cur_slot_base}, {rel_off};", defs=(sb,), uses=(cur_slot_base,))
        cur_stage_bases.append(sb)
        if s_idx in stage_row0_off:
          r0b = em.new_b64()
          em.emit(f"add.u64 {r0b}, {sb}, {stage_row0_off[s_idx]};", defs=(r0b,), uses=(sb, stage_row0_off[s_idx]))
          cur_row0_bases[s_idx] = r0b

    def _emit_tk_step(tk_const: int | None, tk_reg: str | None) -> None:
      row_vals: dict[int, list[str]] = {}
      col_vals: dict[int, list[str]] = {}
      k_vals: dict[int, str] = {}

      for lay in stage_layouts:
        s_idx = lay["s_idx"]
        side = lay["side"]
        elt = lay["elt"]
        itemsize = lay["itemsize"]
        item_shift = lay["item_shift"]
        stride = lay["stride"]
        swiz_mode = lay["swiz_mode"]
        nat_t = lay["nat_t"]
        sb = cur_stage_bases[s_idx]

        if side == "k":
          if tk_const is not None:
            k_vals[s_idx] = em.emit_shared_load(sb, elt, offset=tk_const * itemsize)
          else:
            assert tk_reg is not None
            if itemsize > 1:
              tk_boff = em.new_b64()
              em.emit(f"shl.b64 {tk_boff}, {tk_reg}, {item_shift};", defs=(tk_boff,), uses=(tk_reg,))
            else:
              tk_boff = tk_reg
            addr_r = em.new_b64()
            em.emit(f"add.u64 {addr_r}, {sb}, {tk_boff};", defs=(addr_r,), uses=(sb, tk_boff))
            k_vals[s_idx] = em.emit_shared_load(addr_r, elt)
          continue

        count = tm if side == "row" else tn
        step = NTY if side == "row" else NTX
        mn0_r = ty_r if side == "row" else tx_r
        vals: list[str] = []

        if nat_t:
          # SMEM layout [bk][dim_mn]: ts = tk, tf = mn0 + idx * step
          row_stride_bytes = stride * itemsize
          if tk_const is not None:
            tk_off_b = tk_const * row_stride_bytes
            if tk_off_b == 0:
              tk_row_base = sb
            else:
              tk_row_base = em.new_b64()
              em.emit(f"add.u64 {tk_row_base}, {sb}, {tk_off_b};", defs=(tk_row_base,), uses=(sb,))
          else:
            assert tk_reg is not None
            tk_row_off = em.new_b64()
            tk_row_base = em.new_b64()
            em.emit(f"mul.lo.s64 {tk_row_off}, {tk_reg}, {row_stride_bytes};", defs=(tk_row_off,), uses=(tk_reg,))
            em.emit(f"add.u64 {tk_row_base}, {sb}, {tk_row_off};", defs=(tk_row_base,), uses=(sb, tk_row_off))

          if not swiz_mode:
            if itemsize > 1:
              mn0_b = em.new_b64()
              em.emit(f"shl.b64 {mn0_b}, {mn0_r}, {item_shift};", defs=(mn0_b,), uses=(mn0_r,))
            else:
              mn0_b = mn0_r
            base0 = em.new_b64()
            em.emit(f"add.u64 {base0}, {tk_row_base}, {mn0_b};", defs=(base0,), uses=(tk_row_base, mn0_b))
            for idx_m in range(count):
              vals.append(em.emit_shared_load(base0, elt, offset=idx_m * step * itemsize))
          else:
            if tk_const is not None:
              mask_imm = _swizzle_mask_const(tk_const, swiz_mode)
              mask_r = None
            else:
              assert tk_reg is not None
              mask_imm = None
              mask_r = _emit_ptx_swizzle_mask(em, tk_reg, swiz_mode)
            for idx_m in range(count):
              if idx_m == 0:
                mn_r = mn0_r
              else:
                mn_r = em.new_b64()
                em.emit(f"add.s64 {mn_r}, {mn0_r}, {idx_m * step};", defs=(mn_r,), uses=(mn0_r,))
              if mask_r is not None:
                col_sw = em.new_b64()
                em.emit(f"xor.b64 {col_sw}, {mn_r}, {mask_r};", defs=(col_sw,), uses=(mn_r, mask_r))
              elif mask_imm:
                col_sw = em.new_b64()
                em.emit(f"xor.b64 {col_sw}, {mn_r}, {mask_imm};", defs=(col_sw,), uses=(mn_r,))
              else:
                col_sw = mn_r
              if itemsize > 1:
                c_boff = em.new_b64()
                em.emit(f"shl.b64 {c_boff}, {col_sw}, {item_shift};", defs=(c_boff,), uses=(col_sw,))
              else:
                c_boff = col_sw
              addr_r = em.new_b64()
              em.emit(f"add.u64 {addr_r}, {tk_row_base}, {c_boff};", defs=(addr_r,), uses=(tk_row_base, c_boff))
              vals.append(em.emit_shared_load(addr_r, elt))
        else:
          # SMEM layout [dim_mn][stride]: ts = mn0 + idx * step, tf = tk
          r0b = cur_row0_bases[s_idx]
          step_bytes = step * stride * itemsize
          if not swiz_mode:
            if tk_const is not None:
              tk_b = tk_const * itemsize
              for idx_m in range(count):
                vals.append(em.emit_shared_load(r0b, elt, offset=idx_m * step_bytes + tk_b))
            else:
              assert tk_reg is not None
              if itemsize > 1:
                tk_boff = em.new_b64()
                em.emit(f"shl.b64 {tk_boff}, {tk_reg}, {item_shift};", defs=(tk_boff,), uses=(tk_reg,))
              else:
                tk_boff = tk_reg
              base_tk = em.new_b64()
              em.emit(f"add.u64 {base_tk}, {r0b}, {tk_boff};", defs=(base_tk,), uses=(r0b, tk_boff))
              for idx_m in range(count):
                vals.append(em.emit_shared_load(base_tk, elt, offset=idx_m * step_bytes))
          else:
            masks = stage_swiz_masks[s_idx]
            # Precompute swizzled tk byte offset for the 1 (or 2) distinct row parity masks
            sw_tk_boffs: list[str] = []
            for m_r_sw in masks:
              if tk_const is not None:
                if tk_const == 0:
                  col_sw = m_r_sw
                else:
                  col_sw = em.new_b64()
                  em.emit(f"xor.b64 {col_sw}, {m_r_sw}, {tk_const};", defs=(col_sw,), uses=(m_r_sw,))
              else:
                assert tk_reg is not None
                col_sw = em.new_b64()
                em.emit(f"xor.b64 {col_sw}, {tk_reg}, {m_r_sw};", defs=(col_sw,), uses=(tk_reg, m_r_sw))
              if itemsize > 1:
                c_boff = em.new_b64()
                em.emit(f"shl.b64 {c_boff}, {col_sw}, {item_shift};", defs=(c_boff,), uses=(col_sw,))
              else:
                c_boff = col_sw
              sw_tk_boffs.append(c_boff)
            base_by_parity: list[str] = []
            for c_boff in sw_tk_boffs:
              b_p = em.new_b64()
              em.emit(f"add.u64 {b_p}, {r0b}, {c_boff};", defs=(b_p,), uses=(r0b, c_boff))
              base_by_parity.append(b_p)
            for idx_m in range(count):
              bp = base_by_parity[0] if len(base_by_parity) == 1 else base_by_parity[idx_m & 1]
              vals.append(em.emit_shared_load(bp, elt, offset=idx_m * step_bytes))

        if side == "row":
          row_vals[s_idx] = vals
        else:
          col_vals[s_idx] = vals

      def _stage_val(s_idx: int, mi: int, nj: int) -> str:
        side = stplan.stage_sides[s_idx]
        if side == "row":
          return row_vals[s_idx][mi]
        if side == "col":
          return col_vals[s_idx][nj]
        return k_vals[s_idx]

      if fma_pair is not None:
        idx_a, idx_b = fma_pair
        fma_ty = _PTX_ARITH_TYPE[stplan.mixed_folds[0].a.type.name]
        for mi in range(tm):
          for nj in range(tn):
            ra = _stage_val(idx_a, mi, nj)
            rb = _stage_val(idx_b, mi, nj)
            acc = acc_regs[0][mi][nj]
            em.emit(f"fma.rn.{fma_ty} {acc}, {ra}, {rb}, {acc};", defs=(acc,), uses=(ra, rb, acc))
        return

      # General mixed_body + mixed_folds path (arbitrary semirings, multi-carry folds, custom combiners)
      if mixed_uses_k:
        kv_r = em.new_b64()
        if tk_const is not None:
          if tk_const == 0:
            em.emit(f"mov.b64 {kv_r}, {k0_reg};", defs=(kv_r,), uses=(k0_reg,))
          else:
            em.emit(f"add.s64 {kv_r}, {k0_reg}, {tk_const};", defs=(kv_r,), uses=(k0_reg,))
        else:
          assert tk_reg is not None
          em.emit(f"add.s64 {kv_r}, {k0_reg}, {tk_reg};", defs=(kv_r,), uses=(k0_reg, tk_reg))
        em.var_regs[k_var.uid] = kv_r

      p_first_k: str | None = None
      if has_unseeded:
        p_k0z = em.new_pred()
        em.emit(f"setp.eq.s64 {p_k0z}, {k0_reg}, 0;", defs=(p_k0z,), uses=(k0_reg,))
        if tk_const is not None:
          p_first_k = p_k0z if tk_const == 0 else None
        else:
          assert tk_reg is not None
          p_tkz = em.new_pred()
          p_first_k = em.new_pred()
          em.emit(f"setp.eq.s64 {p_tkz}, {tk_reg}, 0;", defs=(p_tkz,), uses=(tk_reg,))
          em.emit(f"and.pred {p_first_k}, {p_k0z}, {p_tkz};", defs=(p_first_k,), uses=(p_k0z, p_tkz))

      mx_skip = base_skip | stage_var_uids | {i_var.uid, j_var.uid, k_var.uid}
      for mi in range(tm):
        for nj in range(tn):
          if stplan.has_mixed_loads or mixed_uses_i:
            em.var_regs[i_var.uid] = i_tile_regs[mi]
          if stplan.has_mixed_loads or mixed_uses_j:
            em.var_regs[j_var.uid] = j_tile_regs[nj]
          l_mx_skip: str | None = None
          if stplan.has_mixed_loads:
            p_mi, p_nj, p_mn = em.new_pred(), em.new_pred(), em.new_pred()
            em.emit(f"setp.lt.s64 {p_mi}, {i_tile_regs[mi]}, {m_r};", defs=(p_mi,), uses=(i_tile_regs[mi], m_r))
            em.emit(f"setp.lt.s64 {p_nj}, {j_tile_regs[nj]}, {n_r};", defs=(p_nj,), uses=(j_tile_regs[nj], n_r))
            em.emit(f"and.pred {p_mn}, {p_mi}, {p_nj};", defs=(p_mn,), uses=(p_mi, p_nj))
            l_mx_skip = em.new_label("L_mx_skip")
            em.emit(f"@!{p_mn} bra {l_mx_skip};", uses=(p_mn,), side_effect=True)
          for s_idx, sv in enumerate(stplan.stage_vars):
            em.var_regs[sv.uid] = _stage_val(s_idx, mi, nj)
          _prepare_scoped_locals(em, stplan.mixed_body, mx_skip)
          em.block(stplan.mixed_body)
          for f_idx, f in enumerate(stplan.mixed_folds):
            acc_r = acc_regs[f_idx][mi][nj]
            if (
              f.op == "add"
              and not f.combine
              and not f.carries
              and f.init is not None
              and f.a.type.name in ("float32", "float64")
              and isinstance(f.value, ir.Prim)
              and f.value.op == "mul"
              and len(f.value.args) == 2
              and f.value.type == f.a.type
            ):
              ra = em.expr(f.value.args[0])
              rb = em.expr(f.value.args[1])
              fma_ty = _PTX_ARITH_TYPE[f.a.type.name]
              em.emit(f"fma.rn.{fma_ty} {acc_r}, {ra}, {rb}, {acc_r};", defs=(acc_r,), uses=(ra, rb, acc_r))
              continue
            val_r = em.expr(f.value)
            if f.value.type.name != f.a.type.name:
              val_r = em._emit_cast_reg(val_r, f.value.type, f.a.type)
            pval_rs = []
            for c in f.carries:
              pv = em.expr(c.value)
              if c.value.type.name != c.a.type.name:
                pv = em._emit_cast_reg(pv, c.value.type, c.a.type)
              pval_rs.append(pv)
            _emit_shared_tile_fold_step(
              em,
              f,
              acc_r,
              pacc_regs[f_idx][mi][nj],
              val_r,
              pval_rs,
              p_first_k if f.init is None else None,
              base_skip,
            )
          if l_mx_skip is not None:
            em.emit_label(l_mx_skip)

    if k_div_bk and fma_pair is not None and bk * tm * tn <= 1024:
      for tk_const in range(bk):
        _emit_tk_step(tk_const, None)
    else:
      if k_div_bk:
        klim_r = em.new_b64()
        em.emit(f"mov.s64 {klim_r}, {bk};", defs=(klim_r,))
      else:
        rem_k = em.new_b64()
        klim_r = em.new_b64()
        em.emit(f"sub.s64 {rem_k}, {k_r}, {k0_reg};", defs=(rem_k,), uses=(k_r, k0_reg))
        em.emit(f"min.s64 {klim_r}, {rem_k}, {bk};", defs=(klim_r,), uses=(rem_k,))
      tk_r = em.new_b64()
      em.emit(f"mov.s64 {tk_r}, 0;", defs=(tk_r,))
      l_tk_head = em.new_label("L_tk_head")
      l_tk_end = em.new_label("L_tk_end")
      em.emit_label(l_tk_head)
      p_tk_done = em.new_pred()
      em.emit(f"setp.ge.s64 {p_tk_done}, {tk_r}, {klim_r};", defs=(p_tk_done,), uses=(tk_r, klim_r))
      em.emit(f"@{p_tk_done} bra {l_tk_end};", uses=(p_tk_done,), side_effect=True)
      _emit_tk_step(None, tk_r)
      em.emit(f"add.s64 {tk_r}, {tk_r}, 1;", defs=(tk_r,), uses=(tk_r,))
      em.emit(f"bra {l_tk_head};", side_effect=True)
      em.emit_label(l_tk_end)

  def _slot_base_for_reg(stage_reg: str) -> str:
    assert smem_base is not None
    off = em.new_b64()
    ptr = em.new_b64()
    em.emit(f"mul.lo.s64 {off}, {stage_reg}, {slot_bytes};", defs=(off,), uses=(stage_reg,))
    em.emit(f"add.u64 {ptr}, {smem_base}, {off};", defs=(ptr,), uses=(smem_base, off))
    return ptr

  # ---- Main K-tile loop (3-stage / 2-stage cp.async pipeline or 1-stage sync) ----
  k0_r = em.new_b64()
  em.emit(f"mov.s64 {k0_r}, 0;", defs=(k0_r,))

  if n_pipe == 3:
    assert smem_base is not None
    l_k_skip = em.new_label("L_k_skip")
    p_kpos0 = em.new_pred()
    em.emit(f"setp.le.s64 {p_kpos0}, {k_r}, 0;", defs=(p_kpos0,), uses=(k_r,))
    em.emit(f"@{p_kpos0} bra {l_k_skip};", uses=(p_kpos0,), side_effect=True)

    # Prologue: prefetch tiles 0 -> slot 0 and 1 -> slot 1, wait_group 1 + bar.sync
    _emit_all_stages(smem_base, k0_r)
    em.emit_cp_async_commit()

    k1_r = em.new_b64()
    em.emit(f"mov.s64 {k1_r}, {bk};", defs=(k1_r,))
    p_k1 = em.new_pred()
    l_pro1_skip = em.new_label("L_pro1_skip")
    em.emit(f"setp.ge.s64 {p_k1}, {k1_r}, {k_r};", defs=(p_k1,), uses=(k1_r, k_r))
    em.emit(f"@{p_k1} bra {l_pro1_skip};", uses=(p_k1,), side_effect=True)
    slot1_base = em.new_b64()
    em.emit(f"add.u64 {slot1_base}, {smem_base}, {slot_bytes};", defs=(slot1_base,), uses=(smem_base,))
    _emit_all_stages(slot1_base, k1_r)
    em.emit_label(l_pro1_skip)
    em.emit_cp_async_commit()
    em.emit_cp_async_wait(1)
    em.emit("bar.sync 0;", side_effect=True)

    stage_r = em.new_b64()
    em.emit(f"mov.s64 {stage_r}, 0;", defs=(stage_r,))
    l_k0_head = em.new_label("L_k0_head")
    l_k0_end = em.new_label("L_k0_end")
    em.emit_label(l_k0_head)
    p_k0_done = em.new_pred()
    em.emit(f"setp.ge.s64 {p_k0_done}, {k0_r}, {k_r};", defs=(p_k0_done,), uses=(k0_r, k_r))
    em.emit(f"@{p_k0_done} bra {l_k0_end};", uses=(p_k0_done,), side_effect=True)

    # Prefetch tile k0 + 2*bk into (stage == 0 ? 2 : stage - 1)
    k_pref_r = em.new_b64()
    em.emit(f"add.s64 {k_pref_r}, {k0_r}, {2 * bk};", defs=(k_pref_r,), uses=(k0_r,))
    p_pref_skip = em.new_pred()
    l_pref_skip = em.new_label("L_pref_skip")
    em.emit(f"setp.ge.s64 {p_pref_skip}, {k_pref_r}, {k_r};", defs=(p_pref_skip,), uses=(k_pref_r, k_r))
    em.emit(f"@{p_pref_skip} bra {l_pref_skip};", uses=(p_pref_skip,), side_effect=True)
    p_st0 = em.new_pred()
    st_m1, pref_st_r = em.new_b64(), em.new_b64()
    em.emit(f"setp.eq.s64 {p_st0}, {stage_r}, 0;", defs=(p_st0,), uses=(stage_r,))
    em.emit(f"sub.s64 {st_m1}, {stage_r}, 1;", defs=(st_m1,), uses=(stage_r,))
    em.emit(f"selp.s64 {pref_st_r}, 2, {st_m1}, {p_st0};", defs=(pref_st_r,), uses=(st_m1, p_st0))
    _emit_all_stages(_slot_base_for_reg(pref_st_r), k_pref_r)
    em.emit_label(l_pref_skip)
    em.emit_cp_async_commit()

    # Compute on current stage
    _emit_compute_k_tile(_slot_base_for_reg(stage_r), k0_r)

    # Advance to next tile and wait for next stage
    k_next_r = em.new_b64()
    em.emit(f"add.s64 {k_next_r}, {k0_r}, {bk};", defs=(k_next_r,), uses=(k0_r,))
    p_wait_skip = em.new_pred()
    l_wait_skip = em.new_label("L_wait_skip")
    em.emit(f"setp.ge.s64 {p_wait_skip}, {k_next_r}, {k_r};", defs=(p_wait_skip,), uses=(k_next_r, k_r))
    em.emit(f"@{p_wait_skip} bra {l_wait_skip};", uses=(p_wait_skip,), side_effect=True)
    em.emit_cp_async_wait(1)
    em.emit("bar.sync 0;", side_effect=True)
    em.emit_label(l_wait_skip)

    p_st2 = em.new_pred()
    st_p1, next_st_r = em.new_b64(), em.new_b64()
    em.emit(f"setp.eq.s64 {p_st2}, {stage_r}, 2;", defs=(p_st2,), uses=(stage_r,))
    em.emit(f"add.s64 {st_p1}, {stage_r}, 1;", defs=(st_p1,), uses=(stage_r,))
    em.emit(f"selp.s64 {next_st_r}, 0, {st_p1}, {p_st2};", defs=(next_st_r,), uses=(st_p1, p_st2))
    em.emit(f"mov.b64 {stage_r}, {next_st_r};", defs=(stage_r,), uses=(next_st_r,))
    em.emit(f"mov.b64 {k0_r}, {k_next_r};", defs=(k0_r,), uses=(k_next_r,))
    em.emit(f"bra {l_k0_head};", side_effect=True)
    em.emit_label(l_k0_end)
    em.emit_label(l_k_skip)
  elif n_pipe == 2:
    assert smem_base is not None
    l_k_skip = em.new_label("L_k_skip")
    p_kpos0 = em.new_pred()
    em.emit(f"setp.le.s64 {p_kpos0}, {k_r}, 0;", defs=(p_kpos0,), uses=(k_r,))
    em.emit(f"@{p_kpos0} bra {l_k_skip};", uses=(p_kpos0,), side_effect=True)

    # Prologue: load tile 0 -> slot 0, commit, wait 0, bar.sync
    _emit_all_stages(smem_base, k0_r)
    em.emit_cp_async_commit()
    em.emit_cp_async_wait(0)
    em.emit("bar.sync 0;", side_effect=True)

    stage_r = em.new_b64()
    em.emit(f"mov.s64 {stage_r}, 0;", defs=(stage_r,))
    l_k0_head = em.new_label("L_k0_head")
    l_k0_end = em.new_label("L_k0_end")
    em.emit_label(l_k0_head)
    p_k0_done = em.new_pred()
    em.emit(f"setp.ge.s64 {p_k0_done}, {k0_r}, {k_r};", defs=(p_k0_done,), uses=(k0_r, k_r))
    em.emit(f"@{p_k0_done} bra {l_k0_end};", uses=(p_k0_done,), side_effect=True)

    k_next_r = em.new_b64()
    next_st_r = em.new_b64()
    em.emit(f"add.s64 {k_next_r}, {k0_r}, {bk};", defs=(k_next_r,), uses=(k0_r,))
    em.emit(f"xor.b64 {next_st_r}, {stage_r}, 1;", defs=(next_st_r,), uses=(stage_r,))
    p_pref_skip = em.new_pred()
    l_pref_skip = em.new_label("L_pref_skip")
    em.emit(f"setp.ge.s64 {p_pref_skip}, {k_next_r}, {k_r};", defs=(p_pref_skip,), uses=(k_next_r, k_r))
    em.emit(f"@{p_pref_skip} bra {l_pref_skip};", uses=(p_pref_skip,), side_effect=True)
    _emit_all_stages(_slot_base_for_reg(next_st_r), k_next_r)
    em.emit_cp_async_commit()
    em.emit_label(l_pref_skip)

    _emit_compute_k_tile(_slot_base_for_reg(stage_r), k0_r)

    p_wait_skip = em.new_pred()
    l_wait_skip = em.new_label("L_wait_skip")
    em.emit(f"setp.ge.s64 {p_wait_skip}, {k_next_r}, {k_r};", defs=(p_wait_skip,), uses=(k_next_r, k_r))
    em.emit(f"@{p_wait_skip} bra {l_wait_skip};", uses=(p_wait_skip,), side_effect=True)
    em.emit_cp_async_wait(0)
    em.emit("bar.sync 0;", side_effect=True)
    em.emit_label(l_wait_skip)

    em.emit(f"mov.b64 {stage_r}, {next_st_r};", defs=(stage_r,), uses=(next_st_r,))
    em.emit(f"mov.b64 {k0_r}, {k_next_r};", defs=(k0_r,), uses=(k_next_r,))
    em.emit(f"bra {l_k0_head};", side_effect=True)
    em.emit_label(l_k0_end)
    em.emit_label(l_k_skip)
  else:
    l_k0_head = em.new_label("L_k0_head")
    l_k0_end = em.new_label("L_k0_end")
    em.emit_label(l_k0_head)
    p_k0_done = em.new_pred()
    em.emit(f"setp.ge.s64 {p_k0_done}, {k0_r}, {k_r};", defs=(p_k0_done,), uses=(k0_r, k_r))
    em.emit(f"@{p_k0_done} bra {l_k0_end};", uses=(p_k0_done,), side_effect=True)
    _emit_all_stages(smem_base, k0_r)
    if has_async_stage:
      em.emit_cp_async_commit()
      em.emit_cp_async_wait(0)
    em.emit("bar.sync 0;", side_effect=True)
    _emit_compute_k_tile(smem_base, k0_r)
    em.emit("bar.sync 0;", side_effect=True)
    em.emit(f"add.s64 {k0_r}, {k0_r}, {bk};", defs=(k0_r,), uses=(k0_r,))
    em.emit(f"bra {l_k0_head};", side_effect=True)
    em.emit_label(l_k0_end)

  # Epilogue: compute (i, j) tile coordinates if deferred, bind fold results, run stplan.after
  if not i_tile_regs:
    i_tile_regs = _build_tile_coords(i0_r, ty_r, tm, NTY)
  if not j_tile_regs:
    j_tile_regs = _build_tile_coords(j0_r, tx_r, tn, NTX)
  epilogue_before = _collect_epilogue_before(stplan.before, stplan.after)
  epilogue_stmts = epilogue_before + stplan.after
  fold_result_uids = {f.result.uid for f in stplan.mixed_folds} | {
    c.result.uid for f in stplan.mixed_folds for c in f.carries
  }
  ep_skip = base_skip | fold_result_uids | {i_var.uid, j_var.uid}
  simt_ep_full = m_div_bm and n_div_bn

  for mi in range(tm):
    for nj in range(tn):
      ir_reg = i_tile_regs[mi]
      jr_reg = j_tile_regs[nj]
      em.var_regs[i_var.uid] = ir_reg
      em.var_regs[j_var.uid] = jr_reg
      l_ep_skip: str | None = None
      if not simt_ep_full:
        if not m_div_bm and not n_div_bn:
          p_mi, p_nj, p_in = em.new_pred(), em.new_pred(), em.new_pred()
          em.emit(f"setp.lt.s64 {p_mi}, {ir_reg}, {m_r};", defs=(p_mi,), uses=(ir_reg, m_r))
          em.emit(f"setp.lt.s64 {p_nj}, {jr_reg}, {n_r};", defs=(p_nj,), uses=(jr_reg, n_r))
          em.emit(f"and.pred {p_in}, {p_mi}, {p_nj};", defs=(p_in,), uses=(p_mi, p_nj))
        elif not m_div_bm:
          p_in = em.new_pred()
          em.emit(f"setp.lt.s64 {p_in}, {ir_reg}, {m_r};", defs=(p_in,), uses=(ir_reg, m_r))
        else:
          p_in = em.new_pred()
          em.emit(f"setp.lt.s64 {p_in}, {jr_reg}, {n_r};", defs=(p_in,), uses=(jr_reg, n_r))
        l_ep_skip = em.new_label("L_ep_skip")
        em.emit(f"@!{p_in} bra {l_ep_skip};", uses=(p_in,), side_effect=True)
      for f_idx, f in enumerate(stplan.mixed_folds):
        ar = acc_regs[f_idx][mi][nj]
        if f.result.type.name != f.a.type.name:
          ar = em._emit_cast_reg(ar, f.a.type, f.result.type)
        em.var_regs[f.result.uid] = ar
        for c_idx, c in enumerate(f.carries):
          pr = pacc_regs[f_idx][mi][nj][c_idx]
          if c.result.type.name != c.a.type.name:
            pr = em._emit_cast_reg(pr, c.a.type, c.result.type)
          em.var_regs[c.result.uid] = pr
      _prepare_scoped_locals(em, epilogue_stmts, ep_skip)
      em.block(epilogue_stmts)
      if l_ep_skip is not None:
        em.emit_label(l_ep_skip)

  em.emit("ret;", side_effect=True)
  if em.errors != plan.errors:
    raise PtxUnsupported("error ID mismatch with CUDA plan")
  if total_smem > 0 and not use_dyn_smem:
    decls = [f".shared .align 16 .b8 parakeet_smem[{total_smem}];"]
  else:
    decls = []
  return PtxEntry(name=entry_name, params=params, reg_types=em.reg_types, insts=em.insts, declarations=decls)


# ---------------------------------------------------------------------------
# PtxTidy: use-count dead-register pruning (fixed-point)
# ---------------------------------------------------------------------------


def ptx_tidy(entry: PtxEntry) -> PtxEntry:
  """Prune dead pure instructions and unused virtual registers to fixed point."""
  insts = list(entry.insts)
  while True:
    use_counts: dict[str, int] = {}
    for ins in insts:
      for r in ins.uses:
        use_counts[r] = use_counts.get(r, 0) + 1
    kept: list[PtxInst] = []
    removed = 0
    for ins in insts:
      if not ins.side_effect and ins.defs and all(use_counts.get(d, 0) == 0 for d in ins.defs):
        removed += 1
        continue
      kept.append(ins)
    insts = kept
    if removed == 0:
      break

  live_regs: set[str] = set()
  for ins in insts:
    live_regs.update(ins.defs)
    live_regs.update(ins.uses)
  reg_types = {r: t for r, t in entry.reg_types.items() if r in live_regs}
  return PtxEntry(
    name=entry.name, params=entry.params, reg_types=reg_types, insts=insts, declarations=entry.declarations
  )


def format_ptx_entry(entry: PtxEntry) -> str:
  """Serialize one :class:`PtxEntry` to a ``.visible .entry`` PTX block."""
  param_lines = [f"  .param {pty} {pname}" for pty, pname in entry.params]
  lines = [f".visible .entry {entry.name}(", ",\n".join(param_lines), ")", "{"]

  lines.extend(f"  {decl}" for decl in entry.declarations)

  # Group declared registers by PTX type for compact declarations
  by_type: dict[str, list[str]] = {}
  for rname, rty in entry.reg_types.items():
    by_type.setdefault(rty, []).append(rname)
  ordered_types = (
    ".pred",
    ".b16",
    ".u16",
    ".s16",
    ".b32",
    ".u32",
    ".s32",
    ".b64",
    ".u64",
    ".s64",
    ".b128",
    ".f32",
    ".f64",
  )
  for rty in ordered_types:
    regs = by_type.pop(rty, None)
    if regs:
      lines.append(f"  .reg {rty} {', '.join(regs)};")
  for rty in sorted(by_type):
    lines.append(f"  .reg {rty} {', '.join(by_type[rty])};")

  for ins in entry.insts:
    if ins.is_label:
      lines.append(ins.text)
    else:
      lines.append(f"  {ins.text}")
  lines.append("}")
  return "\n".join(lines)


def bundle_ptx_module(
  entry_bodies: list[str],
  arch: str = "sm_80",
  version: str | None = None,
  *,
  dyn_smem_align: int = 16,
) -> str:
  """Wrap one or more serialized ``.visible .entry`` bodies into a PTX module.

  PTX requires ``.extern .shared`` declarations at module scope (not inside
  ``.entry``).  Whenever any entry body references ``parakeet_dyn_smem``, emit
  one module-scope ``.extern .shared .align <dyn_smem_align> .b8 parakeet_dyn_smem[];``.
  """
  ver = version if version else default_ptx_version_for_arch(arch)
  header = f".version {ver}\n.target {arch}\n.address_size 64\n"
  if any("parakeet_dyn_smem" in body for body in entry_bodies):
    header += f".extern .shared .align {max(16, int(dyn_smem_align))} .b8 parakeet_dyn_smem[];\n"
  return header + "\n" + "\n\n".join(entry_bodies) + "\n"


def _emit_block_reduce_entry(plan: KernelPlan, entry_name: str, *, arch: str = "sm_80") -> PtxEntry:
  """Emit Direct PTX for ``BlockReducePlan`` (coalesced 256-thread grid-stride block reduction)."""
  bp = plan.loop.block_reduce
  if bp is None or not bp.folds:
    raise PtxUnsupported("missing block_reduce plan")
  threads = bp.threads
  if threads <= 0 or threads > 256 or (threads & 31) != 0:
    raise PtxUnsupported("unsupported block_reduce thread count")
  num_warps = threads // 32
  if num_warps < 1 or num_warps > 8 or not isinstance(bp.nblocks, (ir.Const, ir.Var)):
    raise PtxUnsupported("unsupported block_reduce geometry")
  folds = bp.folds
  if any(
    isinstance(st, ir.Check) for st in ir.walk_stmts([*bp.pre, *bp.body, *(st2 for f in folds for st2 in f.combine)])
  ):
    raise PtxUnsupported("check inside block_reduce")

  infos = [analyze_fold_monoid(f, red_indices=bp.index, red_shape=bp.shape, red_body=bp.body) for f in folds]
  if not all(info.associative and (info.commutative or info.is_witnessed_arg) for info in infos):
    raise PtxUnsupported("non-commutative block_reduce")

  acc_types: list[list[ScalarType]] = [[f.a.type, *(cy.a.type for cy in f.carries)] for f in folds]
  for st_types in acc_types:
    for t in st_types:
      if isinstance(t, BufType) or (t.itemsize not in (4, 8) and t.name not in ("bool", "float16", "bfloat16")):
        raise PtxUnsupported(f"unsupported block_reduce state type {t.name}")

  use_identity = (
    bp.where is None
    and bp.has_partials is None
    and all(
      info.has_safe_identity and info.primitive_op is not None and not f.combine and not f.carries
      for f, info in zip(folds, infos, strict=True)
    )
  )

  ro_bufs = (
    frozenset(v.uid for v in plan.bufs if v.uid not in plan.written) if plan.extra.get("disjoint_ro") else frozenset()
  )
  em = PtxEmitter(arch=arch, ro_bufs=ro_bufs, approx_math=bool(plan.extra.get("approx_math", False)))
  params, _total_r, _csize_r = em.load_params(plan.scalars, plan.bufs)

  r_cta, r_tid, r_ncta = em.new_b32(), em.new_b32(), em.new_b32()
  warp32_r, lane32_r = em.new_b32(), em.new_b32()
  blk64_r, tid64_r, prod_r, flat_r, gstride_r = (
    em.new_b64(),
    em.new_b64(),
    em.new_b64(),
    em.new_b64(),
    em.new_b64(),
  )
  em.emit(f"mov.u32 {r_cta}, %ctaid.x;", defs=(r_cta,))
  em.emit(f"mov.u32 {r_tid}, %tid.x;", defs=(r_tid,))
  em.emit(f"mov.u32 {r_ncta}, %nctaid.x;", defs=(r_ncta,))
  em.emit(f"shr.u32 {warp32_r}, {r_tid}, 5;", defs=(warp32_r,), uses=(r_tid,))
  em.emit(f"and.b32 {lane32_r}, {r_tid}, 31;", defs=(lane32_r,), uses=(r_tid,))
  em.emit(f"cvt.u64.u32 {blk64_r}, {r_cta};", defs=(blk64_r,), uses=(r_cta,))
  em.emit(f"cvt.u64.u32 {tid64_r}, {r_tid};", defs=(tid64_r,), uses=(r_tid,))
  em.emit(f"mul.wide.u32 {prod_r}, {r_cta}, {threads};", defs=(prod_r,), uses=(r_cta,))
  em.emit(f"add.s64 {flat_r}, {prod_r}, {tid64_r};", defs=(flat_r,), uses=(prod_r, tid64_r))
  em.emit(f"mul.wide.u32 {gstride_r}, {r_ncta}, {threads};", defs=(gstride_r,), uses=(r_ncta,))
  n_r = em._to_i64(em.expr(bp.total), bp.total.type)

  acc_regs: list[list[str]] = []
  for info, st_types in zip(infos, acc_types, strict=True):
    f_regs: list[str] = []
    for si, st_t in enumerate(st_types):
      r = em.new_reg(st_t)
      if use_identity and si == 0 and info.primitive_op is not None:
        id_c = fold_identity(info.primitive_op, st_t)
        assert id_c is not None
        em.emit_const_into(r, id_c.value, st_t)
      else:
        em.emit_zero_reg(r, st_t)
      f_regs.append(r)
    acc_regs.append(f_regs)

  int32_t = ScalarType("int32")
  has_r = ""
  if not use_identity:
    has_r = em.new_b32()
    em.emit(f"mov.b32 {has_r}, 0;", defs=(has_r,))

  pre_stmts = [t for t in bp.pre if not isinstance(t, ir.ReleaseScope)]
  body_stmts = [t for t in bp.body if not isinstance(t, ir.ReleaseScope)]
  declared_uids: set[int] = {v.uid for v in (*plan.scalars, *plan.bufs, *bp.index)}
  for blk in (pre_stmts, body_stmts):
    for uid, v in sorted(defined_vars(blk, into_parloops=True).items()):
      if uid in declared_uids:
        continue
      if isinstance(v.type, BufType):
        raise PtxUnsupported("local buffer in block_reduce")
      r = em.ensure_var_reg(v)
      em.emit_zero_reg(r, v.type)
      declared_uids.add(uid)

  multi_axis = len(bp.index) > 1
  unravel_dims = _prepare_ptx_unravel_dims(em, bp.shape) if multi_axis else None
  outer_cse = dict(em._cse)

  l_head = em.new_label("L_br_head")
  l_end = em.new_label("L_br_end")
  em.emit_label(l_head)
  p_done = em.new_pred()
  em.emit(f"setp.ge.s64 {p_done}, {flat_r}, {n_r};", defs=(p_done,), uses=(flat_r, n_r))
  em.emit(f"@{p_done} bra {l_end};", uses=(p_done,), side_effect=True)
  em._cse.clear()

  if multi_axis:
    _emit_ptx_unravel(em, flat_r, bp.index, bp.shape, prepared=unravel_dims)
  else:
    em.var_regs[bp.index[0].uid] = flat_r

  if pre_stmts:
    em.block(pre_stmts)
  l_skip_w = ""
  if bp.where is not None:
    w_r = em.expr(bp.where)
    l_skip_w = em.new_label("L_br_skip_w")
    em.emit(f"@!{w_r} bra {l_skip_w};", uses=(w_r,), side_effect=True)
  if body_stmts:
    em.block(body_stmts)

  rhs_regs: list[list[str]] = []
  for f, st_types in zip(folds, acc_types, strict=True):
    st_exprs = [f.value, *(cy.value for cy in f.carries)]
    f_rhs: list[str] = []
    for se, st_t in zip(st_exprs, st_types, strict=True):
      vr = em.expr(se)
      if se.type.name != st_t.name:
        vr = em._emit_cast_reg(vr, se.type, st_t)
      f_rhs.append(vr)
    rhs_regs.append(f_rhs)

  if use_identity:
    for f, info, f_regs, f_rhs, st_types in zip(folds, infos, acc_regs, rhs_regs, acc_types, strict=True):
      out_regs = em.emit_fold_combine_regs(f, info, f_regs, f_rhs)
      for ar, nr, st_t in zip(f_regs, out_regs, st_types, strict=True):
        em.emit_mov(ar, nr, st_t)
  else:
    p_has = em.new_pred()
    l_comb = em.new_label("L_br_comb")
    l_mdone = em.new_label("L_br_mdone")
    em.emit(f"setp.ne.u32 {p_has}, {has_r}, 0;", defs=(p_has,), uses=(has_r,))
    em.emit(f"@{p_has} bra {l_comb};", uses=(p_has,), side_effect=True)
    for f_regs, f_rhs, st_types in zip(acc_regs, rhs_regs, acc_types, strict=True):
      for ar, vr, st_t in zip(f_regs, f_rhs, st_types, strict=True):
        em.emit_mov(ar, vr, st_t)
    em.emit(f"mov.b32 {has_r}, 1;", defs=(has_r,))
    em.emit(f"bra {l_mdone};", side_effect=True)
    em.emit_label(l_comb)
    for f, info, f_regs, f_rhs, st_types in zip(folds, infos, acc_regs, rhs_regs, acc_types, strict=True):
      out_regs = em.emit_fold_combine_regs(f, info, f_regs, f_rhs, index_tiebreak=info.is_witnessed_arg)
      for ar, nr, st_t in zip(f_regs, out_regs, st_types, strict=True):
        em.emit_mov(ar, nr, st_t)
    em.emit_label(l_mdone)

  if l_skip_w:
    em.emit_label(l_skip_w)
  em.emit(f"add.s64 {flat_r}, {flat_r}, {gstride_r};", defs=(flat_r,), uses=(flat_r, gstride_r))
  em.emit(f"bra {l_head};", side_effect=True)
  em.emit_label(l_end)
  em._cse = outer_cse

  def _emit_warp_tree(offsets: tuple[int, ...], limit: int) -> None:
    for off in offsets:
      if not use_identity:
        ohas_raw = em.emit_shfl_down(has_r, off, int32_t)
        lane_p = em.new_b32()
        p_in = em.new_pred()
        ohas_r = em.new_b32()
        em.emit(f"add.u32 {lane_p}, {lane32_r}, {off};", defs=(lane_p,), uses=(lane32_r,))
        em.emit(f"setp.lt.u32 {p_in}, {lane_p}, {limit};", defs=(p_in,), uses=(lane_p,))
        em.emit(f"selp.u32 {ohas_r}, {ohas_raw}, 0, {p_in};", defs=(ohas_r,), uses=(ohas_raw, p_in))
      else:
        ohas_r = ""
      shfl_regs: list[list[str]] = [
        [em.emit_shfl_down(ar, off, st_t) for ar, st_t in zip(f_regs, st_types, strict=True)]
        for f_regs, st_types in zip(acc_regs, acc_types, strict=True)
      ]
      if use_identity:
        for f, info, f_regs, s_regs, st_types in zip(folds, infos, acc_regs, shfl_regs, acc_types, strict=True):
          out_regs = em.emit_fold_combine_regs(f, info, f_regs, s_regs)
          for ar, nr, st_t in zip(f_regs, out_regs, st_types, strict=True):
            em.emit_mov(ar, nr, st_t)
      else:
        p_no_oh = em.new_pred()
        l_skip = em.new_label("L_br_sh_skip")
        em.emit(f"setp.eq.u32 {p_no_oh}, {ohas_r}, 0;", defs=(p_no_oh,), uses=(ohas_r,))
        em.emit(f"@{p_no_oh} bra {l_skip};", uses=(p_no_oh,), side_effect=True)
        p_has_s = em.new_pred()
        l_sc = em.new_label("L_br_sh_comb")
        l_sd = em.new_label("L_br_sh_done")
        em.emit(f"setp.ne.u32 {p_has_s}, {has_r}, 0;", defs=(p_has_s,), uses=(has_r,))
        em.emit(f"@{p_has_s} bra {l_sc};", uses=(p_has_s,), side_effect=True)
        for f_regs, s_regs, st_types in zip(acc_regs, shfl_regs, acc_types, strict=True):
          for ar, ov, st_t in zip(f_regs, s_regs, st_types, strict=True):
            em.emit_mov(ar, ov, st_t)
        em.emit(f"mov.b32 {has_r}, 1;", defs=(has_r,))
        em.emit(f"bra {l_sd};", side_effect=True)
        em.emit_label(l_sc)
        for f, info, f_regs, s_regs, st_types in zip(folds, infos, acc_regs, shfl_regs, acc_types, strict=True):
          out_regs = em.emit_fold_combine_regs(f, info, f_regs, s_regs, index_tiebreak=info.is_witnessed_arg)
          for ar, nr, st_t in zip(f_regs, out_regs, st_types, strict=True):
            em.emit_mov(ar, nr, st_t)
        em.emit_label(l_sd)
        em.emit_label(l_skip)

  _emit_warp_tree((16, 8, 4, 2, 1), 32)

  scratch_decls: list[str] = []
  sh_bases: list[list[tuple[str, int, ScalarType]]] = []
  for fi, st_types in enumerate(acc_types):
    f_sh: list[tuple[str, int, ScalarType]] = []
    for si, st_t in enumerate(st_types):
      stride = max(4, st_t.itemsize)
      sname = f"br_sh_{fi}_{si}"
      scratch_decls.append(f".shared .align {stride} .b8 {sname}[{num_warps * stride}];")
      base_r = em.new_b64()
      em.emit(f"mov.u64 {base_r}, {sname};", defs=(base_r,))
      f_sh.append((base_r, stride, st_t))
    sh_bases.append(f_sh)

  has_base_r = ""
  if not use_identity:
    scratch_decls.append(f".shared .align 4 .b8 br_sh_has[{num_warps * 4}];")
    has_base_r = em.new_b64()
    em.emit(f"mov.u64 {has_base_r}, br_sh_has;", defs=(has_base_r,))

  # Lane 0 of each warp writes its partial to shared memory
  p_l0 = em.new_pred()
  l_skip_st = em.new_label("L_br_skip_shst")
  em.emit(f"setp.ne.u32 {p_l0}, {lane32_r}, 0;", defs=(p_l0,), uses=(lane32_r,))
  em.emit(f"@{p_l0} bra {l_skip_st};", uses=(p_l0,), side_effect=True)
  w_idx64 = em.new_b64()
  em.emit(f"cvt.u64.u32 {w_idx64}, {warp32_r};", defs=(w_idx64,), uses=(warp32_r,))
  for f_sh, f_regs in zip(sh_bases, acc_regs, strict=True):
    for (base_r, stride, st_t), ar in zip(f_sh, f_regs, strict=True):
      off_r = em.new_b64()
      addr_r = em.new_b64()
      em.emit(f"shl.b64 {off_r}, {w_idx64}, {stride.bit_length() - 1};", defs=(off_r,), uses=(w_idx64,))
      em.emit(f"add.u64 {addr_r}, {base_r}, {off_r};", defs=(addr_r,), uses=(base_r, off_r))
      em.emit_shared_store(addr_r, ar, st_t)
  if not use_identity:
    hoff = em.new_b64()
    haddr = em.new_b64()
    em.emit(f"shl.b64 {hoff}, {w_idx64}, 2;", defs=(hoff,), uses=(w_idx64,))
    em.emit(f"add.u64 {haddr}, {has_base_r}, {hoff};", defs=(haddr,), uses=(has_base_r, hoff))
    em.emit(f"st.shared.u32 [{haddr}], {has_r};", uses=(haddr, has_r), side_effect=True)
  em.emit_label(l_skip_st)
  em.emit("bar.sync 0;", side_effect=True)

  # Warp 0 reduces the num_warps partials and writes block outputs
  p_not_w0 = em.new_pred()
  l_ret = em.new_label("L_br_ret")
  em.emit(f"setp.ne.u32 {p_not_w0}, {warp32_r}, 0;", defs=(p_not_w0,), uses=(warp32_r,))
  em.emit(f"@{p_not_w0} bra {l_ret};", uses=(p_not_w0,), side_effect=True)

  p_in_w = em.new_pred()
  l_ld_w = em.new_label("L_br_ld_w")
  l_ld_done = em.new_label("L_br_ld_done")
  em.emit(f"setp.lt.u32 {p_in_w}, {lane32_r}, {num_warps};", defs=(p_in_w,), uses=(lane32_r,))
  em.emit(f"@{p_in_w} bra {l_ld_w};", uses=(p_in_w,), side_effect=True)
  if not use_identity:
    em.emit(f"mov.b32 {has_r}, 0;", defs=(has_r,))
  for info, f_regs, st_types in zip(infos, acc_regs, acc_types, strict=True):
    for si, (ar, st_t) in enumerate(zip(f_regs, st_types, strict=True)):
      if use_identity and si == 0 and info.primitive_op is not None:
        id_c = fold_identity(info.primitive_op, st_t)
        assert id_c is not None
        em.emit_const_into(ar, id_c.value, st_t)
      else:
        em.emit_zero_reg(ar, st_t)
  em.emit(f"bra {l_ld_done};", side_effect=True)
  em.emit_label(l_ld_w)
  l_idx64 = em.new_b64()
  em.emit(f"cvt.u64.u32 {l_idx64}, {lane32_r};", defs=(l_idx64,), uses=(lane32_r,))
  if not use_identity:
    hoff2 = em.new_b64()
    haddr2 = em.new_b64()
    em.emit(f"shl.b64 {hoff2}, {l_idx64}, 2;", defs=(hoff2,), uses=(l_idx64,))
    em.emit(f"add.u64 {haddr2}, {has_base_r}, {hoff2};", defs=(haddr2,), uses=(has_base_r, hoff2))
    em.emit(f"ld.shared.u32 {has_r}, [{haddr2}];", defs=(has_r,), uses=(haddr2,))
  for f_sh, f_regs in zip(sh_bases, acc_regs, strict=True):
    for (base_r, stride, st_t), ar in zip(f_sh, f_regs, strict=True):
      off_r = em.new_b64()
      addr_r = em.new_b64()
      em.emit(f"shl.b64 {off_r}, {l_idx64}, {stride.bit_length() - 1};", defs=(off_r,), uses=(l_idx64,))
      em.emit(f"add.u64 {addr_r}, {base_r}, {off_r};", defs=(addr_r,), uses=(base_r, off_r))
      ld_v = em.emit_shared_load(addr_r, st_t)
      em.emit_mov(ar, ld_v, st_t)
  em.emit_label(l_ld_done)

  w_offs = tuple(o for o in (4, 2, 1) if o < num_warps)
  if w_offs:
    _emit_warp_tree(w_offs, num_warps)

  p_not_l0 = em.new_pred()
  em.emit(f"setp.ne.u32 {p_not_l0}, {lane32_r}, 0;", defs=(p_not_l0,), uses=(lane32_r,))
  em.emit(f"@{p_not_l0} bra {l_ret};", uses=(p_not_l0,), side_effect=True)

  blk_var = ir.Var("_br_blk", ops.I)
  em.var_regs[blk_var.uid] = blk64_r
  if bp.has_partials is not None:
    p_hb = em.new_pred()
    em.emit(f"setp.ne.u32 {p_hb}, {has_r}, 0;", defs=(p_hb,), uses=(has_r,))
    hv = ir.Var("_br_has_out", ScalarType("bool"))
    em.var_regs[hv.uid] = p_hb
    em._emit_store(ir.Store(bp.has_partials, blk_var, hv))
  for pbuf, pbufs, f_regs, st_types in zip(bp.partials, bp.p_partials, acc_regs, acc_types, strict=True):
    v0 = ir.Var("_br_out0", st_types[0])
    em.var_regs[v0.uid] = f_regs[0]
    em._emit_store(
      ir.Store(pbuf, blk_var, v0 if st_types[0].name == pbuf.type.elt.name else ir.Cast(v0, pbuf.type.elt))
    )
    for ci, pb in enumerate(pbufs):
      vc = ir.Var(f"_br_outc_{ci}", st_types[1 + ci])
      em.var_regs[vc.uid] = f_regs[1 + ci]
      em._emit_store(
        ir.Store(pb, blk_var, vc if st_types[1 + ci].name == pb.type.elt.name else ir.Cast(vc, pb.type.elt))
      )

  em.emit_label(l_ret)
  em.emit("ret;", side_effect=True)
  if em.errors != plan.errors:
    raise PtxUnsupported("error ID mismatch with CUDA plan")
  return PtxEntry(entry_name, params, em.reg_types, em.insts, scratch_decls)


def _emit_block_filter_entry(plan: KernelPlan, entry_name: str, *, arch: str = "sm_80") -> PtxEntry:
  """Emit Direct PTX for ``BlockFilterPlan`` (coalesced 256-thread warp-ballot stream compaction)."""
  bf = plan.loop.block_filter
  if bf is None or not isinstance(bf.n, (ir.Const, ir.Var)):
    raise PtxUnsupported("missing block_filter plan")
  threads = bf.threads
  tile_items = bf.tile_items
  if threads <= 0 or threads > 256 or (threads & 31) != 0 or tile_items % threads != 0:
    raise PtxUnsupported("unsupported block_filter geometry")
  ipt = tile_items // threads
  num_warps = threads // 32
  if num_warps < 1 or num_warps > 8 or ipt < 1:
    raise PtxUnsupported("unsupported block_filter warp/tile geometry")
  body_stmts = [t for t in bf.body if not isinstance(t, ir.ReleaseScope)]
  if any(isinstance(st, ir.Check) for st in ir.walk_stmts(body_stmts)):
    raise PtxUnsupported("check inside block_filter")
  if bf.mode not in ("count", "write") or (bf.mode == "write" and bf.out is None):
    raise PtxUnsupported(f"unsupported block_filter mode {bf.mode}")

  ro_bufs = (
    frozenset(v.uid for v in plan.bufs if v.uid not in plan.written) if plan.extra.get("disjoint_ro") else frozenset()
  )
  em = PtxEmitter(arch=arch, ro_bufs=ro_bufs, approx_math=bool(plan.extra.get("approx_math", False)))
  params, _total_r, _csize_r = em.load_params(plan.scalars, plan.bufs)

  r_cta, r_tid = em.new_b32(), em.new_b32()
  warp32_r, lane32_r = em.new_b32(), em.new_b32()
  blk64_r, tid64_r, tile_base_r = em.new_b64(), em.new_b64(), em.new_b64()
  em.emit(f"mov.u32 {r_cta}, %ctaid.x;", defs=(r_cta,))
  em.emit(f"mov.u32 {r_tid}, %tid.x;", defs=(r_tid,))
  em.emit(f"shr.u32 {warp32_r}, {r_tid}, 5;", defs=(warp32_r,), uses=(r_tid,))
  em.emit(f"and.b32 {lane32_r}, {r_tid}, 31;", defs=(lane32_r,), uses=(r_tid,))
  em.emit(f"cvt.u64.u32 {blk64_r}, {r_cta};", defs=(blk64_r,), uses=(r_cta,))
  em.emit(f"cvt.u64.u32 {tid64_r}, {r_tid};", defs=(tid64_r,), uses=(r_tid,))
  em.emit(f"mul.wide.u32 {tile_base_r}, {r_cta}, {tile_items};", defs=(tile_base_r,), uses=(r_cta,))
  n_r = em._to_i64(em.expr(bf.n), bf.n.type)

  declared_uids: set[int] = {v.uid for v in (*plan.scalars, *plan.bufs, bf.index)}
  for uid, v in sorted(defined_vars(body_stmts, into_parloops=True).items()):
    if uid in declared_uids:
      continue
    if isinstance(v.type, BufType):
      raise PtxUnsupported("local buffer in block_filter")
    r = em.ensure_var_reg(v)
    em.emit_zero_reg(r, v.type)
    declared_uids.add(uid)

  idx_r = em.ensure_var_reg(bf.index)
  j_r = em.new_b32()
  em.emit(f"mov.u32 {j_r}, 0;", defs=(j_r,))
  scratch_decls: list[str] = []
  blk_var = ir.Var("_bf_blk", ops.I)
  em.var_regs[blk_var.uid] = blk64_r

  if bf.mode == "count":
    scratch_decls.append(f".shared .align 4 .b8 bf_sh_cnt[{num_warps * 4}];")
    sh_base = em.new_b64()
    em.emit(f"mov.u64 {sh_base}, bf_sh_cnt;", defs=(sh_base,))
    cnt_r = em.new_b32()
    em.emit(f"mov.u32 {cnt_r}, 0;", defs=(cnt_r,))
    outer_cse = dict(em._cse)

    l_head = em.new_label("L_bfc_head")
    l_end = em.new_label("L_bfc_end")
    em.emit_label(l_head)
    p_jdone = em.new_pred()
    em.emit(f"setp.ge.u32 {p_jdone}, {j_r}, {ipt};", defs=(p_jdone,), uses=(j_r,))
    em.emit(f"@{p_jdone} bra {l_end};", uses=(p_jdone,), side_effect=True)
    em._cse.clear()

    j_off = em.new_b64()
    base_j = em.new_b64()
    em.emit(f"mul.wide.u32 {j_off}, {j_r}, {threads};", defs=(j_off,), uses=(j_r,))
    em.emit(f"add.s64 {base_j}, {tile_base_r}, {j_off};", defs=(base_j,), uses=(tile_base_r, j_off))
    em.emit(f"add.s64 {idx_r}, {base_j}, {tid64_r};", defs=(idx_r,), uses=(base_j, tid64_r))

    p_oob = em.new_pred()
    l_next = em.new_label("L_bfc_next")
    em.emit(f"setp.ge.s64 {p_oob}, {idx_r}, {n_r};", defs=(p_oob,), uses=(idx_r, n_r))
    em.emit(f"@{p_oob} bra {l_next};", uses=(p_oob,), side_effect=True)
    if body_stmts:
      em.block(body_stmts)
    keep_r = em.expr(bf.keep)
    if bf.keep.type.name != "bool":
      keep_r = em._emit_cast_reg(keep_r, bf.keep.type, ScalarType("bool"))
    inc_r = em.new_b32()
    em.emit(f"selp.u32 {inc_r}, 1, 0, {keep_r};", defs=(inc_r,), uses=(keep_r,))
    em.emit(f"add.u32 {cnt_r}, {cnt_r}, {inc_r};", defs=(cnt_r,), uses=(cnt_r, inc_r))
    em.emit_label(l_next)
    em.emit(f"add.u32 {j_r}, {j_r}, 1;", defs=(j_r,), uses=(j_r,))
    em.emit(f"bra {l_head};", side_effect=True)
    em.emit_label(l_end)
    em._cse = outer_cse

    for off in (16, 8, 4, 2, 1):
      oc = em.new_b32()
      em.emit(
        f"shfl.sync.down.b32 {oc}, {cnt_r}, {off}, 31, 0xffffffff;",
        defs=(oc,),
        uses=(cnt_r,),
        side_effect=True,
      )
      em.emit(f"add.u32 {cnt_r}, {cnt_r}, {oc};", defs=(cnt_r,), uses=(cnt_r, oc))

    p_not_l0 = em.new_pred()
    l_skip_st = em.new_label("L_bfc_skip_st")
    em.emit(f"setp.ne.u32 {p_not_l0}, {lane32_r}, 0;", defs=(p_not_l0,), uses=(lane32_r,))
    em.emit(f"@{p_not_l0} bra {l_skip_st};", uses=(p_not_l0,), side_effect=True)
    w_idx64 = em.new_b64()
    w_off = em.new_b64()
    w_addr = em.new_b64()
    em.emit(f"cvt.u64.u32 {w_idx64}, {warp32_r};", defs=(w_idx64,), uses=(warp32_r,))
    em.emit(f"shl.b64 {w_off}, {w_idx64}, 2;", defs=(w_off,), uses=(w_idx64,))
    em.emit(f"add.u64 {w_addr}, {sh_base}, {w_off};", defs=(w_addr,), uses=(sh_base, w_off))
    em.emit(f"st.shared.u32 [{w_addr}], {cnt_r};", uses=(w_addr, cnt_r), side_effect=True)
    em.emit_label(l_skip_st)
    em.emit("bar.sync 0;", side_effect=True)

    p_not_w0 = em.new_pred()
    l_ret = em.new_label("L_bfc_ret")
    em.emit(f"setp.ne.u32 {p_not_w0}, {warp32_r}, 0;", defs=(p_not_w0,), uses=(warp32_r,))
    em.emit(f"@{p_not_w0} bra {l_ret};", uses=(p_not_w0,), side_effect=True)

    w_val = em.new_b32()
    em.emit(f"mov.u32 {w_val}, 0;", defs=(w_val,))
    p_in_w = em.new_pred()
    l_ld_skip = em.new_label("L_bfc_ld_skip")
    em.emit(f"setp.ge.u32 {p_in_w}, {lane32_r}, {num_warps};", defs=(p_in_w,), uses=(lane32_r,))
    em.emit(f"@{p_in_w} bra {l_ld_skip};", uses=(p_in_w,), side_effect=True)
    l_idx64 = em.new_b64()
    l_off = em.new_b64()
    l_addr = em.new_b64()
    em.emit(f"cvt.u64.u32 {l_idx64}, {lane32_r};", defs=(l_idx64,), uses=(lane32_r,))
    em.emit(f"shl.b64 {l_off}, {l_idx64}, 2;", defs=(l_off,), uses=(l_idx64,))
    em.emit(f"add.u64 {l_addr}, {sh_base}, {l_off};", defs=(l_addr,), uses=(sh_base, l_off))
    em.emit(f"ld.shared.u32 {w_val}, [{l_addr}];", defs=(w_val,), uses=(l_addr,))
    em.emit_label(l_ld_skip)

    for off in (4, 2, 1):
      if off < num_warps:
        ow = em.new_b32()
        em.emit(
          f"shfl.sync.down.b32 {ow}, {w_val}, {off}, 31, 0xffffffff;",
          defs=(ow,),
          uses=(w_val,),
          side_effect=True,
        )
        em.emit(f"add.u32 {w_val}, {w_val}, {ow};", defs=(w_val,), uses=(w_val, ow))

    p_not_l0_2 = em.new_pred()
    em.emit(f"setp.ne.u32 {p_not_l0_2}, {lane32_r}, 0;", defs=(p_not_l0_2,), uses=(lane32_r,))
    em.emit(f"@{p_not_l0_2} bra {l_ret};", uses=(p_not_l0_2,), side_effect=True)
    tot64 = em.new_b64()
    em.emit(f"cvt.u64.u32 {tot64}, {w_val};", defs=(tot64,), uses=(w_val,))
    tv = ir.Var("_bf_tot", ops.I)
    em.var_regs[tv.uid] = tot64
    em._emit_store(ir.Store(bf.starts, blk_var, tv))
    em.emit_label(l_ret)
    em.emit("ret;", side_effect=True)
    if em.errors != plan.errors:
      raise PtxUnsupported("error ID mismatch with CUDA plan")
    return PtxEntry(entry_name, params, em.reg_types, em.insts, scratch_decls)

  # mode == "write"
  assert bf.out is not None
  scratch_decls.append(".shared .align 8 .b8 bf_blk_off[8];")
  scratch_decls.append(f".shared .align 4 .b8 bf_sh_wcnt[{num_warps * 4}];")
  scratch_decls.append(".shared .align 4 .b8 bf_step_tot[4];")
  boff_base = em.new_b64()
  wcnt_base = em.new_b64()
  stot_base = em.new_b64()
  em.emit(f"mov.u64 {boff_base}, bf_blk_off;", defs=(boff_base,))
  em.emit(f"mov.u64 {wcnt_base}, bf_sh_wcnt;", defs=(wcnt_base,))
  em.emit(f"mov.u64 {stot_base}, bf_step_tot;", defs=(stot_base,))

  p_not_t0 = em.new_pred()
  l_init_done = em.new_label("L_bfw_init_done")
  em.emit(f"setp.ne.u32 {p_not_t0}, {r_tid}, 0;", defs=(p_not_t0,), uses=(r_tid,))
  em.emit(f"@{p_not_t0} bra {l_init_done};", uses=(p_not_t0,), side_effect=True)
  init_off_r = em.expr(ir.Load(bf.starts, blk_var))
  em.emit_shared_store(boff_base, init_off_r, ops.I)
  em.emit_label(l_init_done)
  em.emit("bar.sync 0;", side_effect=True)

  # Precompute lane low-bit mask: (1u << lane) - 1u (exact for all lanes 0..31)
  one32_r, bit_r, lo_mask_r = em.new_b32(), em.new_b32(), em.new_b32()
  em.emit(f"mov.u32 {one32_r}, 1;", defs=(one32_r,))
  em.emit(f"shl.b32 {bit_r}, {one32_r}, {lane32_r};", defs=(bit_r,), uses=(one32_r, lane32_r))
  em.emit(f"sub.u32 {lo_mask_r}, {bit_r}, 1;", defs=(lo_mask_r,), uses=(bit_r,))
  w_idx64 = em.new_b64()
  w_off = em.new_b64()
  w_addr = em.new_b64()
  em.emit(f"cvt.u64.u32 {w_idx64}, {warp32_r};", defs=(w_idx64,), uses=(warp32_r,))
  em.emit(f"shl.b64 {w_off}, {w_idx64}, 2;", defs=(w_off,), uses=(w_idx64,))
  em.emit(f"add.u64 {w_addr}, {wcnt_base}, {w_off};", defs=(w_addr,), uses=(wcnt_base, w_off))
  outer_cse = dict(em._cse)

  l_head = em.new_label("L_bfw_head")
  l_end = em.new_label("L_bfw_end")
  em.emit_label(l_head)
  p_jdone = em.new_pred()
  em.emit(f"setp.ge.u32 {p_jdone}, {j_r}, {ipt};", defs=(p_jdone,), uses=(j_r,))
  em.emit(f"@{p_jdone} bra {l_end};", uses=(p_jdone,), side_effect=True)
  em._cse.clear()

  j_off = em.new_b64()
  base_j = em.new_b64()
  em.emit(f"mul.wide.u32 {j_off}, {j_r}, {threads};", defs=(j_off,), uses=(j_r,))
  em.emit(f"add.s64 {base_j}, {tile_base_r}, {j_off};", defs=(base_j,), uses=(tile_base_r, j_off))
  em.emit(f"add.s64 {idx_r}, {base_j}, {tid64_r};", defs=(idx_r,), uses=(base_j, tid64_r))

  keep_p = em.new_pred()
  em.emit_zero_reg(keep_p, ScalarType("bool"))
  p_oob = em.new_pred()
  l_kdone = em.new_label("L_bfw_kdone")
  em.emit(f"setp.ge.s64 {p_oob}, {idx_r}, {n_r};", defs=(p_oob,), uses=(idx_r, n_r))
  em.emit(f"@{p_oob} bra {l_kdone};", uses=(p_oob,), side_effect=True)
  if body_stmts:
    em.block(body_stmts)
  kv_r = em.expr(bf.keep)
  if bf.keep.type.name != "bool":
    kv_r = em._emit_cast_reg(kv_r, bf.keep.type, ScalarType("bool"))
  em.emit_mov(keep_p, kv_r, ScalarType("bool"))
  em.emit_label(l_kdone)

  mask_r = em.new_b32()
  masked_r = em.new_b32()
  loff_r = em.new_b32()
  em.emit(f"vote.sync.ballot.b32 {mask_r}, {keep_p}, 0xffffffff;", defs=(mask_r,), uses=(keep_p,), side_effect=True)
  em.emit(f"and.b32 {masked_r}, {mask_r}, {lo_mask_r};", defs=(masked_r,), uses=(mask_r, lo_mask_r))
  em.emit(f"popc.b32 {loff_r}, {masked_r};", defs=(loff_r,), uses=(masked_r,))

  p_not_l0 = em.new_pred()
  l_skip_wc = em.new_label("L_bfw_skip_wc")
  em.emit(f"setp.ne.u32 {p_not_l0}, {lane32_r}, 0;", defs=(p_not_l0,), uses=(lane32_r,))
  em.emit(f"@{p_not_l0} bra {l_skip_wc};", uses=(p_not_l0,), side_effect=True)
  wpop_r = em.new_b32()
  em.emit(f"popc.b32 {wpop_r}, {mask_r};", defs=(wpop_r,), uses=(mask_r,))
  em.emit(f"st.shared.u32 [{w_addr}], {wpop_r};", uses=(w_addr, wpop_r), side_effect=True)
  em.emit_label(l_skip_wc)
  em.emit("bar.sync 0;", side_effect=True)

  p_not_w0 = em.new_pred()
  l_skip_scan = em.new_label("L_bfw_skip_scan")
  em.emit(f"setp.ne.u32 {p_not_w0}, {warp32_r}, 0;", defs=(p_not_w0,), uses=(warp32_r,))
  em.emit(f"@{p_not_w0} bra {l_skip_scan};", uses=(p_not_w0,), side_effect=True)
  wo_r = em.new_b32()
  em.emit(f"mov.u32 {wo_r}, 0;", defs=(wo_r,))
  p_in_w = em.new_pred()
  l_ld_s = em.new_label("L_bfw_ld_s")
  l_idx64 = em.new_b64()
  l_off = em.new_b64()
  l_addr = em.new_b64()
  em.emit(f"cvt.u64.u32 {l_idx64}, {lane32_r};", defs=(l_idx64,), uses=(lane32_r,))
  em.emit(f"shl.b64 {l_off}, {l_idx64}, 2;", defs=(l_off,), uses=(l_idx64,))
  em.emit(f"add.u64 {l_addr}, {wcnt_base}, {l_off};", defs=(l_addr,), uses=(wcnt_base, l_off))
  em.emit(f"setp.ge.u32 {p_in_w}, {lane32_r}, {num_warps};", defs=(p_in_w,), uses=(lane32_r,))
  em.emit(f"@{p_in_w} bra {l_ld_s};", uses=(p_in_w,), side_effect=True)
  em.emit(f"ld.shared.u32 {wo_r}, [{l_addr}];", defs=(wo_r,), uses=(l_addr,))
  em.emit_label(l_ld_s)

  wx_r = em.new_b32()
  em.emit(f"mov.b32 {wx_r}, {wo_r};", defs=(wx_r,), uses=(wo_r,))
  for off in (1, 2, 4):
    if off < num_warps:
      wy_r = em.new_b32()
      sum_w = em.new_b32()
      p_ge = em.new_pred()
      em.emit(f"shfl.sync.up.b32 {wy_r}, {wx_r}, {off}, 0, 0xffffffff;", defs=(wy_r,), uses=(wx_r,), side_effect=True)
      em.emit(f"setp.ge.u32 {p_ge}, {lane32_r}, {off};", defs=(p_ge,), uses=(lane32_r,))
      em.emit(f"add.u32 {sum_w}, {wx_r}, {wy_r};", defs=(sum_w,), uses=(wx_r, wy_r))
      em.emit(f"selp.u32 {wx_r}, {sum_w}, {wx_r}, {p_ge};", defs=(wx_r,), uses=(sum_w, wx_r, p_ge))
  p_not_last_w = em.new_pred()
  l_skip_stot = em.new_label("L_bfw_skip_stot")
  em.emit(f"setp.ne.u32 {p_not_last_w}, {lane32_r}, {num_warps - 1};", defs=(p_not_last_w,), uses=(lane32_r,))
  em.emit(f"@{p_not_last_w} bra {l_skip_stot};", uses=(p_not_last_w,), side_effect=True)
  em.emit(f"st.shared.u32 [{stot_base}], {wx_r};", uses=(stot_base, wx_r), side_effect=True)
  em.emit_label(l_skip_stot)
  l_st_ex = em.new_label("L_bfw_st_ex")
  em.emit(f"@{p_in_w} bra {l_st_ex};", uses=(p_in_w,), side_effect=True)
  excl_r = em.new_b32()
  em.emit(f"sub.u32 {excl_r}, {wx_r}, {wo_r};", defs=(excl_r,), uses=(wx_r, wo_r))
  em.emit(f"st.shared.u32 [{l_addr}], {excl_r};", uses=(l_addr, excl_r), side_effect=True)
  em.emit_label(l_st_ex)
  em.emit_label(l_skip_scan)
  em.emit("bar.sync 0;", side_effect=True)

  l_skip_wr = em.new_label("L_bfw_skip_wr")
  em.emit(f"@!{keep_p} bra {l_skip_wr};", uses=(keep_p,), side_effect=True)
  boff_r = em.emit_shared_load(boff_base, ops.I)
  wbase_r = em.new_b32()
  rel32_r = em.new_b32()
  rel64_r = em.new_b64()
  dst_r = em.new_b64()
  em.emit(f"ld.shared.u32 {wbase_r}, [{w_addr}];", defs=(wbase_r,), uses=(w_addr,))
  em.emit(f"add.u32 {rel32_r}, {wbase_r}, {loff_r};", defs=(rel32_r,), uses=(wbase_r, loff_r))
  em.emit(f"cvt.u64.u32 {rel64_r}, {rel32_r};", defs=(rel64_r,), uses=(rel32_r,))
  em.emit(f"add.s64 {dst_r}, {boff_r}, {rel64_r};", defs=(dst_r,), uses=(boff_r, rel64_r))
  dst_v = ir.Var("_bf_dst", ops.I)
  em.var_regs[dst_v.uid] = dst_r
  out_val = bf.index if bf.out.type.elt.name == bf.index.type.name else ir.Cast(bf.index, bf.out.type.elt)
  em._emit_store(ir.Store(bf.out, dst_v, out_val))
  em.emit_label(l_skip_wr)
  em.emit("bar.sync 0;", side_effect=True)

  p_not_t0_2 = em.new_pred()
  l_skip_adv = em.new_label("L_bfw_skip_adv")
  em.emit(f"setp.ne.u32 {p_not_t0_2}, {r_tid}, 0;", defs=(p_not_t0_2,), uses=(r_tid,))
  em.emit(f"@{p_not_t0_2} bra {l_skip_adv};", uses=(p_not_t0_2,), side_effect=True)
  boff2_r = em.emit_shared_load(boff_base, ops.I)
  stot32_r = em.new_b32()
  stot64_r = em.new_b64()
  boff3_r = em.new_b64()
  em.emit(f"ld.shared.u32 {stot32_r}, [{stot_base}];", defs=(stot32_r,), uses=(stot_base,))
  em.emit(f"cvt.u64.u32 {stot64_r}, {stot32_r};", defs=(stot64_r,), uses=(stot32_r,))
  em.emit(f"add.s64 {boff3_r}, {boff2_r}, {stot64_r};", defs=(boff3_r,), uses=(boff2_r, stot64_r))
  em.emit_shared_store(boff_base, boff3_r, ops.I)
  em.emit_label(l_skip_adv)
  em.emit("bar.sync 0;", side_effect=True)

  em.emit(f"add.u32 {j_r}, {j_r}, 1;", defs=(j_r,), uses=(j_r,))
  em.emit(f"bra {l_head};", side_effect=True)
  em.emit_label(l_end)
  em._cse = outer_cse
  em.emit("ret;", side_effect=True)
  if em.errors != plan.errors:
    raise PtxUnsupported("error ID mismatch with CUDA plan")
  return PtxEntry(entry_name, params, em.reg_types, em.insts, scratch_decls)


def _emit_block_scatter_entry(plan: KernelPlan, entry_name: str, *, arch: str = "sm_80") -> PtxEntry:
  """Direct PTX emitter for coalesced multi-block SMEM-privatized ``BlockScatterPlan``."""
  bs = plan.loop.block_scatter
  if bs is None or not bs.updates:
    raise PtxUnsupported("missing block_scatter plan")
  threads = bs.threads
  if threads <= 0 or (threads & (threads - 1)) != 0 or threads > 256:
    raise PtxUnsupported("unsupported block_scatter thread count")
  smem_bytes = ((bs.smem_bytes + 7) // 8) * 8
  if smem_bytes <= 0:
    raise PtxUnsupported("invalid block_scatter smem_bytes")

  body_stmts = [t for t in bs.body if not isinstance(t, ir.ReleaseScope)]
  has_checks = any(isinstance(t, ir.Check) for t in ir.walk_stmts(body_stmts))

  ro_bufs = (
    frozenset(v.uid for v in plan.bufs if v.uid not in plan.written) if plan.extra.get("disjoint_ro") else frozenset()
  )
  em = PtxEmitter(arch=arch, ro_bufs=ro_bufs, approx_math=bool(plan.extra.get("approx_math", False)))
  params, _total_r, _csize_r = em.load_params(plan.scalars, plan.bufs)

  n_r = em._to_i64(em.expr(bs.total), bs.total.type)
  dsize_r = em._to_i64(em.expr(bs.dest_size), bs.dest_size.type)
  l_ret = em.new_label("L_bs_ret")
  p_empty = em.new_pred()
  em.emit(f"setp.le.s64 {p_empty}, {n_r}, 0;", defs=(p_empty,), uses=(n_r,))
  em.emit(f"@{p_empty} bra {l_ret};", uses=(p_empty,), side_effect=True)

  r_cta, r_tid, r_ncta = em.new_b32(), em.new_b32(), em.new_b32()
  tid64_r, prod_r, flat_r, gstride_r = em.new_b64(), em.new_b64(), em.new_b64(), em.new_b64()
  em.emit(f"mov.u32 {r_cta}, %ctaid.x;", defs=(r_cta,))
  em.emit(f"mov.u32 {r_tid}, %tid.x;", defs=(r_tid,))
  em.emit(f"mov.u32 {r_ncta}, %nctaid.x;", defs=(r_ncta,))
  em.emit(f"cvt.u64.u32 {tid64_r}, {r_tid};", defs=(tid64_r,), uses=(r_tid,))
  em.emit(f"mul.wide.u32 {prod_r}, {r_cta}, {threads};", defs=(prod_r,), uses=(r_cta,))
  em.emit(f"add.s64 {flat_r}, {prod_r}, {tid64_r};", defs=(flat_r,), uses=(prod_r, tid64_r))
  em.emit(f"mul.wide.u32 {gstride_r}, {r_ncta}, {threads};", defs=(gstride_r,), uses=(r_ncta,))

  # p_smem = (dsize > 0) & (dsize <= max_bins) & (n >= dsize * 4)
  d4_r = em.new_b64()
  p_gt0, p_le_mb, p_ge4, p_sm0, p_smem = (em.new_pred() for _ in range(5))
  em.emit(f"shl.b64 {d4_r}, {dsize_r}, 2;", defs=(d4_r,), uses=(dsize_r,))
  em.emit(f"setp.gt.s64 {p_gt0}, {dsize_r}, 0;", defs=(p_gt0,), uses=(dsize_r,))
  em.emit(f"setp.le.s64 {p_le_mb}, {dsize_r}, {bs.max_bins};", defs=(p_le_mb,), uses=(dsize_r,))
  em.emit(f"setp.ge.s64 {p_ge4}, {n_r}, {d4_r};", defs=(p_ge4,), uses=(n_r, d4_r))
  em.emit(f"and.pred {p_sm0}, {p_gt0}, {p_le_mb};", defs=(p_sm0,), uses=(p_gt0, p_le_mb))
  em.emit(f"and.pred {p_smem}, {p_sm0}, {p_ge4};", defs=(p_smem,), uses=(p_sm0, p_ge4))

  scratch_decls: list[str] = [f".shared .align 8 .b8 bs_sh_pool[{smem_bytes}];"]
  sh_pool_r = em.new_b64()
  em.emit(f"mov.u64 {sh_pool_r}, bs_sh_pool;", defs=(sh_pool_r,))

  sh_fail_r = ""
  if has_checks:
    scratch_decls.append(".shared .align 4 .b8 bs_sh_fail[4];")
    sh_fail_r = em.new_b64()
    em.emit(f"mov.u64 {sh_fail_r}, bs_sh_fail;", defs=(sh_fail_r,))
    p_not0 = em.new_pred()
    l_finit_skip = em.new_label("L_bs_finit")
    em.emit(f"setp.ne.u32 {p_not0}, {r_tid}, 0;", defs=(p_not0,), uses=(r_tid,))
    em.emit(f"@{p_not0} bra {l_finit_skip};", uses=(p_not0,), side_effect=True)
    z32 = em.new_b32()
    em.emit(f"mov.b32 {z32}, 0;", defs=(z32,))
    em.emit(f"st.shared.u32 [{sh_fail_r}], {z32};", uses=(sh_fail_r, z32), side_effect=True)
    em.emit_label(l_finit_skip)

  # Deduplicate SMEM histograms per unique destination buffer
  unique_slots: list[tuple[ir.ScatterUpdate, ir.Expr]] = []
  slot_of_upd: list[int] = []
  buf_to_slot: dict[int, int] = {}
  for u, ident in zip(bs.updates, bs.identities, strict=True):
    si = buf_to_slot.get(u.buf.uid)
    if si is None:
      si = len(unique_slots)
      buf_to_slot[u.buf.uid] = si
      unique_slots.append((u, ident))
    slot_of_upd.append(si)

  # Compute 8-byte aligned SMEM base pointer and identity register per unique destination buffer
  sh_base_regs: list[str] = []
  id_regs: list[str] = []
  sh_off_r = em.new_b64()
  em.emit(f"mov.s64 {sh_off_r}, 0;", defs=(sh_off_r,))
  for u, ident in unique_slots:
    elt = u.buf.type.elt
    base_k = em.new_b64()
    em.emit(f"add.u64 {base_k}, {sh_pool_r}, {sh_off_r};", defs=(base_k,), uses=(sh_pool_r, sh_off_r))
    sh_base_regs.append(base_k)
    sz_shift = elt.itemsize.bit_length() - 1
    bytes_k, add7_k, next_off = em.new_b64(), em.new_b64(), em.new_b64()
    em.emit(f"shl.b64 {bytes_k}, {dsize_r}, {sz_shift};", defs=(bytes_k,), uses=(dsize_r,))
    em.emit(f"add.u64 {add7_k}, {sh_off_r}, {bytes_k};", defs=(add7_k,), uses=(sh_off_r, bytes_k))
    em.emit(f"add.u64 {add7_k}, {add7_k}, 7;", defs=(add7_k,), uses=(add7_k,))
    em.emit(f"and.b64 {next_off}, {add7_k}, -8;", defs=(next_off,), uses=(add7_k,))
    sh_off_r = next_off
    id_v = em.expr(ident)
    if ident.type.name != elt.name:
      id_v = em._emit_cast_reg(id_v, ident.type, elt)
    id_regs.append(id_v)

  # Cooperative SMEM initialization
  l_init_done = em.new_label("L_bs_init_done")
  l_init_head = em.new_label("L_bs_init_head")
  em.emit(f"@!{p_smem} bra {l_init_done};", uses=(p_smem,), side_effect=True)
  si_r = em.new_b64()
  em.emit(f"mov.s64 {si_r}, {tid64_r};", defs=(si_r,), uses=(tid64_r,))
  em.emit_label(l_init_head)
  p_si_done = em.new_pred()
  em.emit(f"setp.ge.s64 {p_si_done}, {si_r}, {dsize_r};", defs=(p_si_done,), uses=(si_r, dsize_r))
  em.emit(f"@{p_si_done} bra {l_init_done};", uses=(p_si_done,), side_effect=True)
  for (u, _ident), base_k, id_v in zip(unique_slots, sh_base_regs, id_regs, strict=True):
    elt = u.buf.type.elt
    sz_shift = elt.itemsize.bit_length() - 1
    boff_r, addr_r = em.new_b64(), em.new_b64()
    em.emit(f"shl.b64 {boff_r}, {si_r}, {sz_shift};", defs=(boff_r,), uses=(si_r,))
    em.emit(f"add.u64 {addr_r}, {base_k}, {boff_r};", defs=(addr_r,), uses=(base_k, boff_r))
    em.emit_shared_store(addr_r, id_v, elt)
  em.emit(f"add.s64 {si_r}, {si_r}, {threads};", defs=(si_r,), uses=(si_r,))
  em.emit(f"bra {l_init_head};", side_effect=True)
  em.emit_label(l_init_done)
  em.emit("bar.sync 0;", side_effect=True)

  # Pre-declare local body vars
  declared_uids: set[int] = {v.uid for v in (*plan.scalars, *plan.bufs, *bs.index)}
  for uid, v in sorted(defined_vars(body_stmts, into_parloops=True).items()):
    if uid in declared_uids:
      continue
    if isinstance(v.type, BufType):
      raise PtxUnsupported("local buffer in block_scatter")
    r = em.ensure_var_reg(v)
    em.emit_zero_reg(r, v.type)
    declared_uids.add(uid)

  multi_axis = len(bs.index) > 1
  unravel_dims = _prepare_ptx_unravel_dims(em, bs.shape) if multi_axis else None

  l_head = em.new_label("L_bs_head")
  l_after_loop = em.new_label("L_bs_after")
  l_fail = em.new_label("L_bs_fail") if has_checks else ""
  em.emit_label(l_head)
  p_done = em.new_pred()
  em.emit(f"setp.ge.s64 {p_done}, {flat_r}, {n_r};", defs=(p_done,), uses=(flat_r, n_r))
  em.emit(f"@{p_done} bra {l_after_loop};", uses=(p_done,), side_effect=True)
  em._cse.clear()

  if multi_axis:
    _emit_ptx_unravel(em, flat_r, bs.index, bs.shape, prepared=unravel_dims)
  else:
    iv0 = bs.index[0]
    iv0_r = em.ensure_var_reg(iv0)
    em.emit(f"mov.s64 {iv0_r}, {flat_r};", defs=(iv0_r,), uses=(flat_r,))

  prev_fail_lbl = em.check_fail_label
  if has_checks:
    em.check_fail_label = l_fail
  try:
    em.block(body_stmts)
    l_step = em.new_label("L_bs_step")
    if bs.where is not None:
      cond_r = em.expr(bs.where)
      em.emit(f"@!{cond_r} bra {l_step};", uses=(cond_r,), side_effect=True)
    shared_pos_r = em._to_i64(em.expr(bs.target), bs.target.type) if any(u.target is None for u in bs.updates) else ""
    upd_pos_regs: list[str] = []
    for u in bs.updates:
      if u.target is None:
        upd_pos_regs.append(shared_pos_r)
      else:
        upd_pos_regs.append(em._to_i64(em.expr(u.target), u.target.type))
    val_regs: list[str] = []
    for u in bs.updates:
      elt = u.buf.type.elt
      vr = em.expr(u.value)
      if u.value.type.name != elt.name:
        vr = em._emit_cast_reg(vr, u.value.type, elt)
      val_regs.append(vr)
    l_glob = em.new_label("L_bs_glob")
    em.emit(f"@!{p_smem} bra {l_glob};", uses=(p_smem,), side_effect=True)
    for k, (u, upos_r, vr) in enumerate(zip(bs.updates, upd_pos_regs, val_regs, strict=True)):
      elt = u.buf.type.elt
      sz_shift = elt.itemsize.bit_length() - 1
      boff_r, saddr_r = em.new_b64(), em.new_b64()
      base_k = sh_base_regs[slot_of_upd[k]]
      em.emit(f"shl.b64 {boff_r}, {upos_r}, {sz_shift};", defs=(boff_r,), uses=(upos_r,))
      em.emit(f"add.u64 {saddr_r}, {base_k}, {boff_r};", defs=(saddr_r,), uses=(base_k, boff_r))
      em.emit_atomic_at(saddr_r, vr, elt, u.op, u.fold, space="shared")
    em.emit(f"bra {l_step};", side_effect=True)
    em.emit_label(l_glob)
    for u, upos_r, vr in zip(bs.updates, upd_pos_regs, val_regs, strict=True):
      elt = u.buf.type.elt
      sz_shift = elt.itemsize.bit_length() - 1
      boff_r, gaddr_r = em.new_b64(), em.new_b64()
      em.emit(f"shl.b64 {boff_r}, {upos_r}, {sz_shift};", defs=(boff_r,), uses=(upos_r,))
      gbase = em.buf_regs[u.buf.uid]
      em.emit(f"add.u64 {gaddr_r}, {gbase}, {boff_r};", defs=(gaddr_r,), uses=(gbase, boff_r))
      em.emit_atomic_at(gaddr_r, vr, elt, u.op, u.fold, space="global")
    em.emit_label(l_step)
    em._cse.clear()
    em.emit(f"add.s64 {flat_r}, {flat_r}, {gstride_r};", defs=(flat_r,), uses=(flat_r, gstride_r))
    em.emit(f"bra {l_head};", side_effect=True)
  finally:
    em.check_fail_label = prev_fail_lbl

  if has_checks:
    em.emit_label(l_fail)
    em._cse.clear()
    one32 = em.new_b32()
    em.emit(f"mov.b32 {one32}, 1;", defs=(one32,))
    em.emit(f"st.shared.u32 [{sh_fail_r}], {one32};", uses=(sh_fail_r, one32), side_effect=True)

  em.emit_label(l_after_loop)
  em._cse.clear()
  em.emit(f"@!{p_smem} bra {l_ret};", uses=(p_smem,), side_effect=True)
  em.emit("bar.sync 0;", side_effect=True)
  if has_checks:
    fval_r = em.new_b32()
    p_failed = em.new_pred()
    em.emit(f"ld.shared.u32 {fval_r}, [{sh_fail_r}];", defs=(fval_r,), uses=(sh_fail_r,), side_effect=True)
    em.emit(f"setp.ne.u32 {p_failed}, {fval_r}, 0;", defs=(p_failed,), uses=(fval_r,))
    em.emit(f"@{p_failed} bra {l_ret};", uses=(p_failed,), side_effect=True)

  # Flush non-identity SMEM bins to global destination buffers
  bi_r = em.new_b64()
  em.emit(f"mov.s64 {bi_r}, {tid64_r};", defs=(bi_r,), uses=(tid64_r,))
  l_fl_head = em.new_label("L_bs_fl_head")
  em.emit_label(l_fl_head)
  p_fl_done = em.new_pred()
  em.emit(f"setp.ge.s64 {p_fl_done}, {bi_r}, {dsize_r};", defs=(p_fl_done,), uses=(bi_r, dsize_r))
  em.emit(f"@{p_fl_done} bra {l_ret};", uses=(p_fl_done,), side_effect=True)
  em._cse.clear()
  for (u, _ident), base_k, id_v in zip(unique_slots, sh_base_regs, id_regs, strict=True):
    elt = u.buf.type.elt
    sz_shift = elt.itemsize.bit_length() - 1
    boff_r, saddr_r = em.new_b64(), em.new_b64()
    em.emit(f"shl.b64 {boff_r}, {bi_r}, {sz_shift};", defs=(boff_r,), uses=(bi_r,))
    em.emit(f"add.u64 {saddr_r}, {base_k}, {boff_r};", defs=(saddr_r,), uses=(base_k, boff_r))
    bv_r = em.emit_shared_load(saddr_r, elt)
    is_32 = elt.itemsize == 4
    bty = "b32" if is_32 else "b64"
    uty = "u32" if is_32 else "u64"
    new_bits = em.new_b32 if is_32 else em.new_b64
    b_bv, b_id = new_bits(), new_bits()
    em.emit(f"mov.{bty} {b_bv}, {bv_r};", defs=(b_bv,), uses=(bv_r,))
    em.emit(f"mov.{bty} {b_id}, {id_v};", defs=(b_id,), uses=(id_v,))
    p_eq = em.new_pred()
    l_skip_fl = em.new_label("L_bs_fl_skip")
    em.emit(f"setp.eq.{uty} {p_eq}, {b_bv}, {b_id};", defs=(p_eq,), uses=(b_bv, b_id))
    em.emit(f"@{p_eq} bra {l_skip_fl};", uses=(p_eq,), side_effect=True)
    gaddr_r = em.new_b64()
    gbase = em.buf_regs[u.buf.uid]
    em.emit(f"add.u64 {gaddr_r}, {gbase}, {boff_r};", defs=(gaddr_r,), uses=(gbase, boff_r))
    em.emit_atomic_at(gaddr_r, bv_r, elt, u.op, u.fold, space="global")
    em.emit_label(l_skip_fl)
  em.emit(f"add.s64 {bi_r}, {bi_r}, {threads};", defs=(bi_r,), uses=(bi_r,))
  em.emit(f"bra {l_fl_head};", side_effect=True)

  em.emit_label(l_ret)
  em.emit("ret;", side_effect=True)
  if em.errors != plan.errors:
    raise PtxUnsupported("error ID mismatch with CUDA plan")
  return PtxEntry(entry_name, params, em.reg_types, em.insts, scratch_decls)


def emit_ptx_entry_body(plan: KernelPlan, entry_name: str = "parakeet_kernel", arch: str = "sm_80") -> str | None:
  """Try to emit a tidied ``.visible .entry`` body for ``plan``; return ``None`` on fallback."""
  if not isinstance(plan.loop, ir.ParLoop):
    cached_ptx = plan.extra.get("_cached_ptx_body")
    cached_arch = plan.extra.get("_cached_ptx_arch")
    if isinstance(cached_ptx, str) and cached_arch == arch:
      if "_cached_ptx_dyn_smem" in plan.extra and isinstance(plan.extra.get("tiled"), dict):
        plan.extra["tiled"]["ptx_dynamic_smem_bytes"] = int(plan.extra["_cached_ptx_dyn_smem"])
      if entry_name == "parakeet_kernel":
        return cached_ptx
      return cached_ptx.replace(".visible .entry parakeet_kernel(", f".visible .entry {entry_name}(", 1)
    return None
  try:
    if plan.loop.column_reduce is not None:
      entry = _emit_column_reduce_entry(plan, entry_name, arch=arch)
    elif plan.loop.warp_reduce is not None:
      entry = _emit_warp_reduce_entry(plan, entry_name, arch=arch)
    elif plan.loop.block_reduce is not None:
      entry = _emit_block_reduce_entry(plan, entry_name, arch=arch)
    elif plan.loop.block_filter is not None:
      entry = _emit_block_filter_entry(plan, entry_name, arch=arch)
    elif plan.extra.get("block_scatter"):
      entry = _emit_block_scatter_entry(plan, entry_name, arch=arch)
    elif plan.loop.shared_tile is not None:
      entry = _emit_shared_tile_entry(plan, entry_name, arch=arch)
    elif (
      plan.loop.monoidal_tile is None
      and plan.loop.block_resident is None
      and plan.loop.chained_scan is None
      and plan.extra.get("tiled") is None
    ):
      entry = _emit_plain_parloop_entry(plan, entry_name, arch=arch)
    else:
      from .kernel_emit_ptx import try_emit_ptx_entry_from_plan

      return try_emit_ptx_entry_from_plan(plan, entry_name=entry_name, arch=arch)
  except PtxUnsupported:
    from .kernel_emit_ptx import try_emit_ptx_entry_from_plan

    return try_emit_ptx_entry_from_plan(plan, entry_name=entry_name, arch=arch)
  return format_ptx_entry(ptx_tidy(entry))


def emit_ptx_kernel(
  plan: KernelPlan,
  entry_name: str = "parakeet_kernel",
  arch: str = "sm_80",
  version: str | None = None,
) -> str | None:
  """Emit a complete standalone PTX module for ``plan``, or ``None`` if unsupported."""
  body = emit_ptx_entry_body(plan, entry_name=entry_name, arch=arch)
  if body is None:
    return None
  return bundle_ptx_module([body], arch=arch, version=version)


# ---------------------------------------------------------------------------
# PtxCheck: offline static PTX validator (no GPU required)
# ---------------------------------------------------------------------------

_SPECIAL_REGS = frozenset(
  {
    "%ctaid.x",
    "%ctaid.y",
    "%ctaid.z",
    "%nctaid.x",
    "%nctaid.y",
    "%nctaid.z",
    "%ntid.x",
    "%ntid.y",
    "%ntid.z",
    "%tid.x",
    "%tid.y",
    "%tid.z",
    "%laneid",
    "%warpid",
  }
)
_REG_RE = re.compile(r"%[a-zA-Z_][a-zA-Z0-9_.]*")
_PARAM_DECL_RE = re.compile(r"\.param\s+(\.[a-z0-9]+)\s+([a-zA-Z_][a-zA-Z0-9_]*)")
_REG_DECL_RE = re.compile(r"^\.reg\s+(\.[a-z0-9]+)\s+([^;]+);$")
_SHARED_DECL_RE = re.compile(
  r"^\.shared\s+(?:\.align\s+(\d+)\s+)?(\.[a-z0-9]+)\s+([a-zA-Z_][a-zA-Z0-9_]*)(?:\[(\d+)\])?;$"
)
_EXTERN_SHARED_DECL_RE = re.compile(
  r"^\.extern\s+\.shared\s+(?:\.align\s+(\d+)\s+)?(\.[a-z0-9]+)\s+([a-zA-Z_][a-zA-Z0-9_]*)\[\s*\];$"
)
_LD_PARAM_RE = re.compile(r"ld\.param\.[a-z0-9]+\s+%[a-zA-Z0-9_]+,\s*\[([a-zA-Z_][a-zA-Z0-9_]*)\]")
_BRA_RE = re.compile(r"\bbra\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*;")
_LABEL_RE = re.compile(r"^([a-zA-Z_][a-zA-Z0-9_]*):$")
_ENTRY_RE = re.compile(r"^\.visible\s+\.entry\s+([a-zA-Z_][a-zA-Z0-9_]*)\(")
_PTX_VERSION_RE = re.compile(r"^(\d+)\.(\d+)$")
_PTX_TARGET_RE = re.compile(r"^sm_(\d+)([af]?)$")


def _split_top_level_operands(operand_str: str) -> list[str]:
  """Split a PTX operand list on commas outside ``[...]`` and ``{...}``."""
  if not operand_str.strip():
    return []
  parts: list[str] = []
  cur: list[str] = []
  depth = 0
  for ch in operand_str:
    if ch in "[{":
      depth += 1
      cur.append(ch)
    elif ch in "]}":
      depth -= 1
      cur.append(ch)
    elif ch == "," and depth == 0:
      parts.append("".join(cur).strip())
      cur = []
    else:
      cur.append(ch)
  if cur:
    parts.append("".join(cur).strip())
  return parts


def ptx_check(ptx_source: str) -> list[str]:
  """Statically validate generated PTX source; returns a list of error strings (empty = valid)."""
  errors: list[str] = []
  lines = [ln.strip() for ln in ptx_source.splitlines()]

  version_str = ""
  for ln in lines:
    if ln.startswith(".version "):
      version_str = ln.split(None, 1)[1].strip()
      break
  target_arch = ""
  for ln in lines:
    if ln.startswith(".target "):
      target_arch = ln.split(None, 1)[1].split(",", 1)[0].strip()
      break
  has_ver = bool(version_str)
  has_tgt = bool(target_arch)
  has_addr = any(ln == ".address_size 64" for ln in lines)
  if not has_ver:
    errors.append("missing .version directive")
  if not has_tgt:
    errors.append("missing .target directive")
  if not has_addr:
    errors.append("missing .address_size 64 directive")

  ptx_ver: tuple[int, int] | None = None
  if has_ver:
    vm = _PTX_VERSION_RE.match(version_str)
    if vm is None:
      errors.append(f"invalid .version directive: {version_str!r}")
    else:
      ptx_ver = (int(vm.group(1)), int(vm.group(2)))
  target_sm: int | None = None
  target_suffix = ""
  if has_tgt:
    tm = _PTX_TARGET_RE.match(target_arch.lower())
    if tm is None:
      errors.append(f"invalid .target directive: {target_arch!r}")
    else:
      target_sm = int(tm.group(1))
      target_suffix = tm.group(2)
      if ptx_ver is not None:
        min_ver_str = min_ptx_version_for_arch(target_arch)
        min_ver = tuple(int(x) for x in min_ver_str.split("."))
        if ptx_ver < min_ver:
          errors.append(f".target {target_arch} requires .version {min_ver_str} or higher (got {version_str})")

  i = 0
  n = len(lines)
  n_entries = 0
  module_extern_shared: set[str] = set()
  while i < n:
    ln = lines[i]
    m = _ENTRY_RE.match(ln)
    if not m:
      if ln.startswith(".extern"):
        esm = _EXTERN_SHARED_DECL_RE.match(ln)
        if not esm:
          errors.append(f"invalid .extern .shared declaration: {ln}")
        else:
          align_s, _elem_ty, sym = esm.groups()
          if align_s is not None:
            align = int(align_s)
            if align <= 0 or (align & (align - 1)) != 0:
              errors.append(f"non-power-of-two .extern .shared alignment {align}: {ln}")
          module_extern_shared.add(sym)
      i += 1
      continue
    n_entries += 1
    entry_name = m.group(1)
    # Collect parameter list until ')'
    declared_params: set[str] = set()
    while i < n and ")" not in lines[i]:
      pm = _PARAM_DECL_RE.search(lines[i])
      if pm:
        declared_params.add(pm.group(2))
      i += 1
    if i < n:
      pm = _PARAM_DECL_RE.search(lines[i])
      if pm:
        declared_params.add(pm.group(2))
      i += 1
    while i < n and lines[i] == "":
      i += 1
    if i >= n or lines[i] != "{":
      errors.append(f"{entry_name}: missing opening '{{'")
      break
    i += 1

    declared_regs: dict[str, str] = {}
    declared_shared: dict[str, int] = {}
    defined_labels: set[str] = set()
    used_labels: list[str] = []
    entry_insts: list[str] = []

    depth = 1
    while i < n and depth > 0:
      body_ln = lines[i]
      if body_ln == "{":
        depth += 1
      elif body_ln == "}":
        depth -= 1
        if depth == 0:
          i += 1
          break
      elif body_ln and not body_ln.startswith("//"):
        rm = _REG_DECL_RE.match(body_ln)
        if rm:
          rty = rm.group(1)
          for rtok in rm.group(2).split(","):
            rname = rtok.strip()
            if rname:
              declared_regs[rname] = rty
        elif body_ln.startswith(".extern"):
          errors.append(f"{entry_name}: .extern .shared must be declared at module scope, not inside .entry: {body_ln}")
          esm = _EXTERN_SHARED_DECL_RE.match(body_ln)
          if esm and esm.group(1) is not None:
            align = int(esm.group(1))
            if align <= 0 or (align & (align - 1)) != 0:
              errors.append(f"{entry_name}: non-power-of-two .extern .shared alignment {align}: {body_ln}")
        elif body_ln.startswith(".shared"):
          sm = _SHARED_DECL_RE.match(body_ln)
          if not sm:
            errors.append(f"{entry_name}: invalid .shared declaration: {body_ln}")
          else:
            align_s, elem_ty, sym, count_s = sm.groups()
            if align_s is not None:
              align = int(align_s)
              if align <= 0 or (align & (align - 1)) != 0:
                errors.append(f"{entry_name}: non-power-of-two .shared alignment {align}: {body_ln}")
            elem_bytes = {
              ".b8": 1,
              ".u8": 1,
              ".s8": 1,
              ".b16": 2,
              ".u16": 2,
              ".b32": 4,
              ".f32": 4,
              ".b64": 8,
              ".f64": 8,
            }.get(elem_ty, 1)
            nbytes = (int(count_s) if count_s is not None else 1) * elem_bytes
            if nbytes <= 0:
              errors.append(f"{entry_name}: invalid .shared size {nbytes}: {body_ln}")
            declared_shared[sym] = nbytes
        else:
          lm = _LABEL_RE.match(body_ln)
          if lm:
            defined_labels.add(lm.group(1))
          else:
            entry_insts.append(body_ln)
      i += 1
    if depth != 0:
      errors.append(f"{entry_name}: unbalanced braces")
    total_shared = sum(declared_shared.values())
    if total_shared > _MAX_STATIC_SMEM_BYTES:
      errors.append(f"{entry_name}: static shared memory {total_shared} exceeds {_MAX_STATIC_SMEM_BYTES} bytes")

    for inst in entry_insts:
      if not inst.endswith(";"):
        errors.append(f"{entry_name}: instruction missing ';': {inst}")
      for reg in _REG_RE.findall(inst):
        if reg in _SPECIAL_REGS:
          continue
        if reg not in declared_regs:
          errors.append(f"{entry_name}: undeclared register {reg} in: {inst}")
      lpm = _LD_PARAM_RE.search(inst)
      if lpm and lpm.group(1) not in declared_params:
        errors.append(f"{entry_name}: undeclared param {lpm.group(1)} in: {inst}")
      bm = _BRA_RE.search(inst)
      if bm:
        used_labels.append(bm.group(1))

      # Opcode & operand sanity rules + architecture/version gates
      body_no_semi = inst.rstrip(";").strip()
      if body_no_semi.startswith("@"):
        pred_parts = body_no_semi.split(None, 1)
        if len(pred_parts) < 2:
          errors.append(f"{entry_name}: malformed predicated instruction missing opcode: {inst}")
          continue
        _pred_tok, body_no_semi = pred_parts
      parts = body_no_semi.split(None, 1)
      if not parts:
        errors.append(f"{entry_name}: empty instruction: {inst}")
        continue
      op_tok = parts[0]
      op_rest = parts[1].strip() if len(parts) > 1 else ""
      operands = _split_top_level_operands(op_rest)
      if "parakeet_dyn_smem" in op_rest and "parakeet_dyn_smem" not in module_extern_shared:
        errors.append(
          f"{entry_name}: references parakeet_dyn_smem without module-scope .extern .shared declaration: {inst}"
        )

      if op_tok in ("mul.s32", "mul.u32", "mul.s64", "mul.u64"):
        errors.append(f"{entry_name}: integer mul requires .lo/.hi/.wide: {inst}")
      if op_tok in ("div.f32", "div.f64", "sqrt.f32", "sqrt.f64", "fma.f32", "fma.f64"):
        errors.append(f"{entry_name}: float {op_tok} requires rounding mode (.rn/.approx): {inst}")
      if op_tok == "ex2.f32":
        errors.append(f"{entry_name}: ex2.f32 requires .approx modifier: {inst}")
      if ".bf16." in op_tok and target_arch and not _arch_supports_bf16_cvt(target_arch):
        errors.append(f"{entry_name}: {op_tok} requires .target sm_80 or higher (got {target_arch}): {inst}")
      if op_tok.startswith(("and.", "or.", "xor.", "not.")):
        suffix = op_tok.split(".")[-1]
        if suffix not in ("pred", "b16", "b32", "b64"):
          errors.append(f"{entry_name}: bitwise op {op_tok} requires .pred/.b* type: {inst}")
      if op_tok.startswith("stmatrix."):
        if ptx_ver is not None and ptx_ver < (8, 0):
          errors.append(f"{entry_name}: {op_tok} requires .version 8.0 or higher (got {version_str}): {inst}")
        if target_sm is not None and target_sm < 90:
          errors.append(f"{entry_name}: {op_tok} requires .target sm_90 or higher (got {target_arch}): {inst}")
        if ".shared" not in op_tok:
          errors.append(f"{entry_name}: stmatrix requires .shared or .shared::cta state space: {inst}")
      if op_tok.startswith("atom.") and ".cas." in op_tok:
        rhs = inst.rstrip(";").split(",", 2)
        if len(rhs) == 3:
          for arg_tok in rhs[2].split(","):
            if not arg_tok.strip().startswith("%"):
              errors.append(f"{entry_name}: {op_tok} requires register operands, got {arg_tok.strip()!r}: {inst}")

      # Memory ordering and scope validation on fence/atom/ld
      if op_tok.startswith(("fence.", "atom.", "ld.")) and not op_tok.startswith("fence.proxy."):
        toks = set(op_tok.split("."))
        mem_sems = toks & {"relaxed", "acquire", "release", "acq_rel"}
        mem_scopes = toks & {"cta", "cluster", "gpu", "sys"}
        if mem_sems:
          if not mem_scopes:
            errors.append(f"{entry_name}: scoped memory op {op_tok} requires .cta/.cluster/.gpu/.sys scope: {inst}")
          if target_sm is not None and target_sm < 70:
            errors.append(f"{entry_name}: {op_tok} requires .target sm_70 or higher (got {target_arch}): {inst}")
          if ptx_ver is not None and ptx_ver < (6, 0):
            errors.append(f"{entry_name}: {op_tok} requires .version 6.0 or higher (got {version_str}): {inst}")
        if "cluster" in mem_scopes:
          if target_sm is not None and (target_sm < 90 or target_sm >= 120):
            errors.append(
              f"{entry_name}: cluster-scope {op_tok} requires .target sm_90/sm_100 (got {target_arch}): {inst}"
            )
          if ptx_ver is not None and ptx_ver < (7, 8):
            errors.append(
              f"{entry_name}: cluster-scope {op_tok} requires .version 7.8 or higher (got {version_str}): {inst}"
            )

      # Modern SM80 / SM90 / SM90a / SM100a instruction validation
      if op_tok.startswith("cp.async.bulk.tensor."):
        if target_sm is not None and target_sm < 90:
          errors.append(f"{entry_name}: {op_tok} requires .target sm_90 or higher (got {target_arch}): {inst}")
        if ptx_ver is not None and ptx_ver < (8, 0):
          errors.append(f"{entry_name}: {op_tok} requires .version 8.0 or higher (got {version_str}): {inst}")
        if (".shared::cluster" not in op_tok and ".shared::cta" not in op_tok) or ".global" not in op_tok:
          errors.append(
            f"{entry_name}: {op_tok} requires .shared::cta/.shared::cluster and .global state spaces: {inst}"
          )
        if len(operands) < 2 or not all(op.startswith("[") and op.endswith("]") for op in operands[:2]):
          errors.append(f"{entry_name}: {op_tok} requires bracketed memory/tensor-map operands: {inst}")
        if "{" not in op_rest or "}" not in op_rest:
          errors.append(f"{entry_name}: {op_tok} requires coordinate vector {{...}} operand: {inst}")
      elif op_tok.startswith("cp.async.cg."):
        if target_sm is not None and target_sm < 80:
          errors.append(f"{entry_name}: {op_tok} requires .target sm_80 or higher (got {target_arch}): {inst}")
        if ".shared" not in op_tok or ".global" not in op_tok:
          errors.append(f"{entry_name}: {op_tok} requires .shared and .global state spaces: {inst}")
        if (
          len(operands) < 3
          or not (operands[0].startswith("[") and operands[0].endswith("]"))
          or not (operands[1].startswith("[") and operands[1].endswith("]"))
        ):
          errors.append(f"{entry_name}: {op_tok} requires [dst_shared], [src_global], 16 operands: {inst}")
        elif operands[2] != "16":
          errors.append(f"{entry_name}: {op_tok} requires copy size 16 bytes (got {operands[2]!r}): {inst}")
      elif op_tok.startswith("cp.async.ca."):
        if target_sm is not None and target_sm < 80:
          errors.append(f"{entry_name}: {op_tok} requires .target sm_80 or higher (got {target_arch}): {inst}")
        if ".shared" not in op_tok or ".global" not in op_tok:
          errors.append(f"{entry_name}: {op_tok} requires .shared and .global state spaces: {inst}")
        if (
          len(operands) < 3
          or not (operands[0].startswith("[") and operands[0].endswith("]"))
          or not (operands[1].startswith("[") and operands[1].endswith("]"))
        ):
          errors.append(f"{entry_name}: {op_tok} requires [dst_shared], [src_global], size operands: {inst}")
        elif operands[2] not in ("4", "8", "16"):
          errors.append(f"{entry_name}: {op_tok} requires copy size 4, 8, or 16 bytes (got {operands[2]!r}): {inst}")
      elif op_tok == "cp.async.commit_group":
        if target_sm is not None and target_sm < 80:
          errors.append(f"{entry_name}: {op_tok} requires .target sm_80 or higher (got {target_arch}): {inst}")
        if operands:
          errors.append(f"{entry_name}: {op_tok} takes no operands: {inst}")
      elif op_tok == "cp.async.wait_group":
        if target_sm is not None and target_sm < 80:
          errors.append(f"{entry_name}: {op_tok} requires .target sm_80 or higher (got {target_arch}): {inst}")
        if len(operands) != 1 or not re.fullmatch(r"\d+", operands[0]):
          errors.append(
            f"{entry_name}: cp.async.wait_group requires non-negative integer immediate (got {op_rest!r}): {inst}"
          )
      elif op_tok == "cp.async.wait_all":
        if target_sm is not None and target_sm < 80:
          errors.append(f"{entry_name}: {op_tok} requires .target sm_80 or higher (got {target_arch}): {inst}")
      elif op_tok.startswith("ldmatrix."):
        # Original m8n8.x{1,2,4}[.trans].shared[.cta].b16 is valid on sm_75+ (PTX 6.5+);
        # newer Blackwell sub-byte/wide forms require sm_100+ (PTX 8.6+).
        is_sm100_ldm = any(tok in op_tok for tok in (".m8n16", ".m16n16", ".b8x16", ".b4x16", ".b6x16"))
        req_ldm_sm = 100 if is_sm100_ldm else 75
        if target_sm is not None and target_sm < req_ldm_sm:
          errors.append(
            f"{entry_name}: {op_tok} requires .target sm_{req_ldm_sm} or higher (got {target_arch}): {inst}"
          )
        if is_sm100_ldm and ptx_ver is not None and ptx_ver < (8, 6):
          errors.append(f"{entry_name}: {op_tok} requires .version 8.6 or higher (got {version_str}): {inst}")
        if ".shared" not in op_tok or (not is_sm100_ldm and ".b16" not in op_tok):
          errors.append(f"{entry_name}: {op_tok} requires .shared and .b16 qualifiers: {inst}")
        if (
          len(operands) != 2
          or not (operands[0].startswith("{") and operands[0].endswith("}"))
          or not (operands[1].startswith("[") and operands[1].endswith("]"))
        ):
          errors.append(f"{entry_name}: {op_tok} requires {{dst_regs}}, [sh_addr] operands: {inst}")
        else:
          vec_cnt = len([t for t in operands[0][1:-1].split(",") if t.strip()])
          for tag, exp_n in ((".x1", 1), (".x2", 2), (".x4", 4)):
            if tag in op_tok and vec_cnt != exp_n:
              errors.append(f"{entry_name}: {op_tok} expects {exp_n} destination registers (got {vec_cnt}): {inst}")
      elif op_tok.startswith("stmatrix."):
        if target_sm is not None and target_sm < 90:
          errors.append(f"{entry_name}: {op_tok} requires .target sm_90 or higher (got {target_arch}): {inst}")
        if ptx_ver is not None and ptx_ver < (8, 0):
          errors.append(f"{entry_name}: {op_tok} requires .version 8.0 or higher (got {version_str}): {inst}")
        if ".shared" not in op_tok or ".b16" not in op_tok:
          errors.append(f"{entry_name}: {op_tok} requires .shared and .b16 qualifiers: {inst}")
        if (
          len(operands) != 2
          or not (operands[0].startswith("[") and operands[0].endswith("]"))
          or not (operands[1].startswith("{") and operands[1].endswith("}"))
        ):
          errors.append(f"{entry_name}: {op_tok} requires [sh_addr], {{src_regs}} operands: {inst}")
        else:
          vec_cnt = len([t for t in operands[1][1:-1].split(",") if t.strip()])
          for tag, exp_n in ((".x1", 1), (".x2", 2), (".x4", 4)):
            if tag in op_tok and vec_cnt != exp_n:
              errors.append(f"{entry_name}: {op_tok} expects {exp_n} source registers (got {vec_cnt}): {inst}")
      elif op_tok.startswith("mma.sync."):
        if target_sm is not None and target_sm < 80:
          errors.append(f"{entry_name}: {op_tok} requires .target sm_80 or higher (got {target_arch}): {inst}")
        if len(operands) != 4 or not all(op.startswith("{") and op.endswith("}") for op in operands):
          errors.append(
            f"{entry_name}: {op_tok} requires 4 brace-enclosed register vectors {{d}}, {{a}}, {{b}}, {{c}}: {inst}"
          )
      elif op_tok.startswith("mbarrier.arrive.expect_tx."):
        if target_sm is not None and target_sm < 90:
          errors.append(f"{entry_name}: {op_tok} requires .target sm_90 or higher (got {target_arch}): {inst}")
        if ptx_ver is not None and ptx_ver < (8, 0):
          errors.append(f"{entry_name}: {op_tok} requires .version 8.0 or higher (got {version_str}): {inst}")
        if ".shared" not in op_tok or ".b64" not in op_tok:
          errors.append(f"{entry_name}: {op_tok} requires .shared and .b64 qualifiers: {inst}")
        if len(operands) != 3 or not (operands[1].startswith("[") and operands[1].endswith("]")):
          errors.append(f"{entry_name}: {op_tok} requires dst, [mbar], tx_bytes operands: {inst}")
      elif op_tok.startswith("mbarrier.try_wait."):
        # PTX ISA §9.7.15.16.19: mbarrier.try_wait requires sm_90+ and PTX ISA 7.8+.
        if target_sm is not None and target_sm < 90:
          errors.append(f"{entry_name}: {op_tok} requires .target sm_90 or higher (got {target_arch}): {inst}")
        if ptx_ver is not None and ptx_ver < (7, 8):
          errors.append(f"{entry_name}: {op_tok} requires .version 7.8 or higher (got {version_str}): {inst}")
        if ".b64" not in op_tok or not any(op.startswith("[") and op.endswith("]") for op in operands):
          errors.append(f"{entry_name}: {op_tok} requires .b64 qualifier and [mbar] address operand: {inst}")
      elif op_tok.startswith("mbarrier."):
        if target_sm is not None and target_sm < 80:
          errors.append(f"{entry_name}: {op_tok} requires .target sm_80 or higher (got {target_arch}): {inst}")
        if ".b64" not in op_tok or not any(op.startswith("[") and op.endswith("]") for op in operands):
          errors.append(f"{entry_name}: {op_tok} requires .b64 qualifier and [mbar] address operand: {inst}")
      elif op_tok.startswith("fence.proxy.async"):
        if target_sm is not None and target_sm < 90:
          errors.append(f"{entry_name}: {op_tok} requires .target sm_90 or higher (got {target_arch}): {inst}")
        if ptx_ver is not None and ptx_ver < (8, 0):
          errors.append(f"{entry_name}: {op_tok} requires .version 8.0 or higher (got {version_str}): {inst}")
      elif op_tok.startswith("wgmma."):
        if target_sm is not None and (target_sm != 90 or target_suffix != "a"):
          errors.append(
            f"{entry_name}: {op_tok} requires Hopper architecture-accelerated .target sm_90a (got {target_arch}): {inst}"
          )
        if ptx_ver is not None and ptx_ver < (8, 0):
          errors.append(f"{entry_name}: {op_tok} requires .version 8.0 or higher (got {version_str}): {inst}")
        if op_tok == "wgmma.wait_group.sync.aligned" and (len(operands) != 1 or not re.fullmatch(r"\d+", operands[0])):
          errors.append(
            f"{entry_name}: wgmma.wait_group.sync.aligned requires non-negative integer immediate (got {op_rest!r}): {inst}"
          )
      elif op_tok.startswith("setmaxnreg."):
        if target_sm is not None and (target_sm < 90 or target_sm >= 120 or target_suffix != "a"):
          errors.append(
            f"{entry_name}: {op_tok} requires architecture-accelerated .target sm_90a/sm_100a (got {target_arch}): {inst}"
          )
        if ptx_ver is not None and ptx_ver < (8, 0):
          errors.append(f"{entry_name}: {op_tok} requires .version 8.0 or higher (got {version_str}): {inst}")
        if op_tok not in ("setmaxnreg.dec.sync.aligned.u32", "setmaxnreg.inc.sync.aligned.u32"):
          errors.append(f"{entry_name}: invalid setmaxnreg opcode {op_tok}: {inst}")
        if len(operands) != 1 or not re.fullmatch(r"\d+", operands[0]):
          errors.append(
            f"{entry_name}: {op_tok} requires register count divisible by 8 in [24, 256] (got {op_rest!r}): {inst}"
          )
        else:
          nregs_val = int(operands[0])
          if nregs_val < 24 or nregs_val > 256 or nregs_val % 8 != 0:
            errors.append(
              f"{entry_name}: {op_tok} requires register count divisible by 8 in [24, 256] (got {nregs_val}): {inst}"
            )
      elif op_tok.startswith("tcgen05."):
        if target_sm is not None and (target_sm not in (100, 103) or target_suffix != "a"):
          errors.append(
            f"{entry_name}: {op_tok} requires datacenter Blackwell .target sm_100a/sm_103a (got {target_arch}): {inst}"
          )
        if ptx_ver is not None and ptx_ver < (8, 6):
          errors.append(f"{entry_name}: {op_tok} requires .version 8.6 or higher (got {version_str}): {inst}")
        if op_tok.startswith(("tcgen05.alloc.", "tcgen05.dealloc.")) and len(operands) >= 2:
          if re.fullmatch(r"\d+", operands[1]):
            ncols = int(operands[1])
            if ncols < 32 or ncols > 512 or (ncols & (ncols - 1)) != 0:
              errors.append(
                f"{entry_name}: {op_tok} requires power-of-two column count in [32, 512] (got {ncols}): {inst}"
              )
      elif op_tok.startswith("clusterlaunchcontrol."):
        if target_sm is not None and (target_sm < 100 or target_sm >= 120 or target_suffix != "a"):
          errors.append(
            f"{entry_name}: {op_tok} requires datacenter Blackwell .target sm_100a/sm_103a (got {target_arch}): {inst}"
          )
        if ptx_ver is not None and ptx_ver < (8, 6):
          errors.append(f"{entry_name}: {op_tok} requires .version 8.6 or higher (got {version_str}): {inst}")
        if op_tok.startswith("clusterlaunchcontrol.try_cancel."):
          if (
            len(operands) != 2
            or not (operands[0].startswith("[") and operands[0].endswith("]"))
            or not (operands[1].startswith("[") and operands[1].endswith("]"))
          ):
            errors.append(f"{entry_name}: {op_tok} requires [dst_sh], [mbar] operands: {inst}")
        elif op_tok.startswith("clusterlaunchcontrol.query_cancel."):
          if ".b128" not in op_tok or len(operands) != 2:
            errors.append(f"{entry_name}: {op_tok} requires .b128 qualifier and dst, response operands: {inst}")

    for lbl in used_labels:
      if lbl not in defined_labels:
        errors.append(f"{entry_name}: branch to undefined label {lbl}")

  if n_entries == 0:
    errors.append("no .visible .entry found")
  return errors


def verify_ptx(ptx_source: str) -> None:
  """Raise :class:`PtxCheckError` if ``ptx_source`` fails static validation."""
  errs = ptx_check(ptx_source)
  if errs:
    raise PtxCheckError("\n".join(errs[:10]))
