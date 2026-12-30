"""Shared typed GPU KernelIR semantics consumed by verifier and all backend emitters.

Provides a single source of truth for:

* **C/CUDA scalar expression parsing and constant evaluation** with exact ISO C
  operator precedence, left-associative comparisons, usual arithmetic conversions,
  signedness, and short-circuiting (used by :mod:`kernel_verify`,
  :mod:`kernel_emit_ptx`, and :mod:`kernel_emit_cuda`).
* **32-bit unsigned task-tape counter analysis** distinguishing known constants,
  bounded affine functions of active persistent CTAs, and unproven symbolic values,
  with representable-range and wraparound checks.
* **Canonical counted-loop analysis** (:class:`ForLoopPlan`) unifying ascending,
  descending, inclusive/exclusive, zero-step, dynamic-step, and compound-step
  semantics across verification and code generation.
* **Collective participation and uniformity analysis** (:class:`ScopeGuardPlan`)
  deriving barrier uniformity directly from the exact emitted participation guard.
* **Complete synchronization scope resolution** (:class:`SyncOpPlan`) pairing
  counter/barrier declarations, memory order, target capabilities, and scoped
  PTX/CUDA instructions so visibility is never silently narrowed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ..syntax import ir
from .kernel_ir import (
  EpochBarrier,
  EpochBarrierArg,
  ForLoop,
  IssueScope,
  MemOrder,
  MemScope,
  PageCounterArg,
  PageCounterBarrier,
  ScopeGuard,
)

if TYPE_CHECKING:
  from ..target import TargetProfile

UINT32_MAX = 0xFFFFFFFF
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
UINT64_MAX = (1 << 64) - 1

CType = Literal["int32", "uint32", "int64", "uint64"]
UniformityLevel = Literal["all_grid", "subset_grid", "subset_cta"]

_CUDA_ATTR_UNIFORMITY: dict[tuple[str, str], UniformityLevel] = {
  ("gridDim", "x"): "all_grid",
  ("gridDim", "y"): "all_grid",
  ("gridDim", "z"): "all_grid",
  ("blockDim", "x"): "all_grid",
  ("blockDim", "y"): "all_grid",
  ("blockDim", "z"): "all_grid",
  ("blockIdx", "x"): "subset_grid",
  ("blockIdx", "y"): "subset_grid",
  ("blockIdx", "z"): "subset_grid",
  ("threadIdx", "x"): "subset_cta",
  ("threadIdx", "y"): "subset_cta",
  ("threadIdx", "z"): "subset_cta",
}

_BUILTIN_GRID_UNIFORM_NAMES: frozenset[str] = frozenset(
  {
    "parakeet_n_ctas",
    "parakeet_gstride",
    "parakeet_total",
    "parakeet_csize",
  }
)

_BUILTIN_CTA_UNIFORM_NAMES: frozenset[str] = frozenset(
  {
    "parakeet_blk",
    "parakeet_cta",
  }
)

_BUILTIN_THREAD_VARYING_NAMES: frozenset[str] = frozenset(
  {
    "parakeet_tid",
    "parakeet_tid0",
    "parakeet_lane",
    "parakeet_warp",
    "tid",
    "lane",
    "warp",
  }
)

_KNOWN_POSITIVE_STRIDE_NAMES: frozenset[str] = frozenset(
  {
    "parakeet_gstride",
  }
)


# ---------------------------------------------------------------------------
# Typed C/CUDA Scalar Expression AST & Recursive-Descent Parser (C Precedence)
# ---------------------------------------------------------------------------


class CExprError(ValueError):
  """Raised when a C/CUDA expression string is invalid or outside the supported grammar."""


class CExpr:
  """Base class for C/CUDA scalar expressions parsed with ISO C precedence."""


@dataclass(frozen=True)
class CIntLit(CExpr):
  """Integer literal carrying its exact mathematical value, base class, and C suffix."""

  value: int
  unsigned: bool = False
  long_count: int = 0
  is_decimal: bool = True


@dataclass(frozen=True)
class CBoolLit(CExpr):
  """Boolean literal (``true`` or ``false``)."""

  value: bool


@dataclass(frozen=True)
class CIdent(CExpr):
  """Scalar identifier reference."""

  name: str


@dataclass(frozen=True)
class CAttr(CExpr):
  """Member access (e.g. ``threadIdx.x``, ``blockIdx.x``, ``gridDim.x``)."""

  obj: str
  attr: str


@dataclass(frozen=True)
class CCast(CExpr):
  """Explicit C scalar cast (e.g. ``(unsigned int)x``, ``(long long)blockIdx.x``)."""

  target_type: Literal["bool", "int32", "uint32", "int64", "uint64"]
  operand: CExpr


@dataclass(frozen=True)
class CUnary(CExpr):
  """Unary prefix operator (``+``, ``-``, ``~``, ``!``)."""

  op: Literal["+", "-", "~", "!"]
  operand: CExpr


@dataclass(frozen=True)
class CBinary(CExpr):
  """Binary operator with true C precedence and left-associativity."""

  op: str
  left: CExpr
  right: CExpr


@dataclass(frozen=True)
class CTernary(CExpr):
  """C conditional ternary operator ``cond ? then_expr : else_expr``."""

  cond: CExpr
  then_expr: CExpr
  else_expr: CExpr


_CAST_SPEC_MAP: dict[tuple[str, ...], Literal["bool", "int32", "uint32", "int64", "uint64"]] = {
  ("bool",): "bool",
  ("int",): "int32",
  ("signed",): "int32",
  ("signed", "int"): "int32",
  ("int32_t",): "int32",
  ("unsigned",): "uint32",
  ("unsigned", "int"): "uint32",
  ("uint32_t",): "uint32",
  ("long",): "int64",
  ("long", "int"): "int64",
  ("signed", "long"): "int64",
  ("signed", "long", "int"): "int64",
  ("long", "long"): "int64",
  ("long", "long", "int"): "int64",
  ("signed", "long", "long"): "int64",
  ("signed", "long", "long", "int"): "int64",
  ("int64_t",): "int64",
  ("unsigned", "long"): "uint64",
  ("unsigned", "long", "int"): "uint64",
  ("unsigned", "long", "long"): "uint64",
  ("unsigned", "long", "long", "int"): "uint64",
  ("uint64_t",): "uint64",
  ("size_t",): "uint64",
}

_TWO_CHAR_OPS = frozenset({"||", "&&", "==", "!=", "<=", ">=", "<<", ">>"})
_ONE_CHAR_OPS = frozenset({"+", "-", "*", "/", "%", "&", "|", "^", "~", "!", "<", ">", "?", ":", "(", ")", "."})


@dataclass(frozen=True)
class _Tok:
  kind: Literal["INT", "IDENT", "OP", "EOF"]
  text: str
  pos: int
  int_val: int = 0
  unsigned: bool = False
  long_count: int = 0
  is_decimal: bool = True


def _parse_int_suffix(sfx: str, raw: str, pos: int) -> tuple[bool, int]:
  low = sfx.lower()
  if not low:
    return False, 0
  if low == "u":
    return True, 0
  if low in ("l", "ll"):
    if len(sfx) == 2 and sfx[0] != sfx[1]:
      raise CExprError(f"invalid mixed-case integer suffix `{sfx}` in `{raw}` at {pos}")
    return False, len(low)
  if low in ("ul", "lu"):
    return True, 1
  if low in ("ull", "llu"):
    ls = sfx[1:] if low.startswith("u") else sfx[:2]
    if ls[0] != ls[1]:
      raise CExprError(f"invalid mixed-case integer suffix `{sfx}` in `{raw}` at {pos}")
    return True, 2
  raise CExprError(f"unsupported integer suffix `{sfx}` in `{raw}` at {pos}")


def _tokenize_c_expr(src: str) -> list[_Tok]:
  tokens: list[_Tok] = []
  i = 0
  n = len(src)
  while i < n:
    ch = src[i]
    if ch.isspace():
      i += 1
      continue
    if ch.isdigit():
      start = i
      if ch == "0" and i + 1 < n and src[i + 1] in "xX":
        i += 2
        d_start = i
        while i < n and src[i] in "0123456789abcdefABCDEF":
          i += 1
        if i == d_start:
          raise CExprError(f"malformed hex literal in `{src}` at {start}")
        val = int(src[d_start:i], 16)
        is_dec = False
      elif ch == "0" and i + 1 < n and src[i + 1] in "bB":
        i += 2
        d_start = i
        while i < n and src[i] in "01":
          i += 1
        if i == d_start:
          raise CExprError(f"malformed binary literal in `{src}` at {start}")
        val = int(src[d_start:i], 2)
        is_dec = False
      elif ch == "0" and i + 1 < n and src[i + 1].isdigit():
        i += 1
        d_start = i
        while i < n and src[i].isdigit():
          if src[i] not in "01234567":
            raise CExprError(f"invalid octal digit `{src[i]}` in `{src}` at {i}")
          i += 1
        val = int(src[d_start:i], 8)
        is_dec = False
      else:
        while i < n and src[i].isdigit():
          i += 1
        val = int(src[start:i], 10)
        is_dec = True
      if i < n and src[i] == ".":
        raise CExprError(f"floating-point literal unsupported in integer C expression `{src}` at {start}")
      sfx_start = i
      while i < n and (src[i].isalnum() or src[i] == "_"):
        i += 1
      sfx = src[sfx_start:i]
      if is_dec and sfx and sfx[0] in "eE":
        raise CExprError(f"floating-point literal unsupported in integer C expression `{src}` at {start}")
      unsigned, long_count = _parse_int_suffix(sfx, src, start)
      tokens.append(_Tok("INT", src[start:i], start, val, unsigned, long_count, is_dec))
      continue
    if ch.isalpha() or ch == "_":
      start = i
      i += 1
      while i < n and (src[i].isalnum() or src[i] == "_"):
        i += 1
      tokens.append(_Tok("IDENT", src[start:i], start))
      continue
    if i + 1 < n and src[i : i + 2] in _TWO_CHAR_OPS:
      tokens.append(_Tok("OP", src[i : i + 2], i))
      i += 2
      continue
    if ch in _ONE_CHAR_OPS:
      tokens.append(_Tok("OP", ch, i))
      i += 1
      continue
    raise CExprError(f"unexpected character `{ch}` in C expression `{src}` at {i}")
  tokens.append(_Tok("EOF", "", n))
  return tokens


class _CExprParser:
  def __init__(self, src: str, tokens: list[_Tok]) -> None:
    self.src = src
    self.tokens = tokens
    self.pos = 0

  def _cur(self) -> _Tok:
    return self.tokens[self.pos]

  def _peek(self, offset: int = 1) -> _Tok:
    idx = self.pos + offset
    return self.tokens[idx] if idx < len(self.tokens) else self.tokens[-1]

  def _advance(self) -> _Tok:
    tok = self.tokens[self.pos]
    self.pos += 1
    return tok

  def _match_op(self, *ops: str) -> str | None:
    tok = self._cur()
    if tok.kind == "OP" and tok.text in ops:
      self.pos += 1
      return tok.text
    return None

  def _expect_op(self, op: str) -> None:
    tok = self._cur()
    if tok.kind != "OP" or tok.text != op:
      raise CExprError(f"expected `{op}` in `{self.src}` at {tok.pos}, got `{tok.text or 'EOF'}`")
    self.pos += 1

  def parse(self) -> CExpr:
    expr = self._parse_ternary()
    if self._cur().kind != "EOF":
      tok = self._cur()
      raise CExprError(f"unexpected trailing token `{tok.text}` in `{self.src}` at {tok.pos}")
    return expr

  def _parse_ternary(self) -> CExpr:
    cond = self._parse_log_or()
    if self._match_op("?"):
      then_e = self._parse_ternary()
      self._expect_op(":")
      else_e = self._parse_ternary()
      return CTernary(cond, then_e, else_e)
    return cond

  def _parse_log_or(self) -> CExpr:
    left = self._parse_log_and()
    while self._match_op("||"):
      left = CBinary("||", left, self._parse_log_and())
    return left

  def _parse_log_and(self) -> CExpr:
    left = self._parse_bit_or()
    while self._match_op("&&"):
      left = CBinary("&&", left, self._parse_bit_or())
    return left

  def _parse_bit_or(self) -> CExpr:
    left = self._parse_bit_xor()
    while self._match_op("|"):
      left = CBinary("|", left, self._parse_bit_xor())
    return left

  def _parse_bit_xor(self) -> CExpr:
    left = self._parse_bit_and()
    while self._match_op("^"):
      left = CBinary("^", left, self._parse_bit_and())
    return left

  def _parse_bit_and(self) -> CExpr:
    left = self._parse_equality()
    while self._match_op("&"):
      left = CBinary("&", left, self._parse_equality())
    return left

  def _parse_equality(self) -> CExpr:
    left = self._parse_relational()
    while (op := self._match_op("==", "!=")) is not None:
      left = CBinary(op, left, self._parse_relational())
    return left

  def _parse_relational(self) -> CExpr:
    left = self._parse_shift()
    while (op := self._match_op("<", "<=", ">", ">=")) is not None:
      left = CBinary(op, left, self._parse_shift())
    return left

  def _parse_shift(self) -> CExpr:
    left = self._parse_additive()
    while (op := self._match_op("<<", ">>")) is not None:
      left = CBinary(op, left, self._parse_additive())
    return left

  def _parse_additive(self) -> CExpr:
    left = self._parse_multiplicative()
    while (op := self._match_op("+", "-")) is not None:
      left = CBinary(op, left, self._parse_multiplicative())
    return left

  def _parse_multiplicative(self) -> CExpr:
    left = self._parse_unary()
    while (op := self._match_op("*", "/", "%")) is not None:
      left = CBinary(op, left, self._parse_unary())
    return left

  def _try_parse_cast_spec(self) -> tuple[Literal["bool", "int32", "uint32", "int64", "uint64"], int] | None:
    if self._cur().kind != "OP" or self._cur().text != "(":
      return None
    j = self.pos + 1
    words: list[str] = []
    while j < len(self.tokens) and self.tokens[j].kind == "IDENT":
      words.append(self.tokens[j].text)
      j += 1
    if not words or j >= len(self.tokens):
      return None
    if self.tokens[j].kind != "OP" or self.tokens[j].text != ")":
      return None
    spec = _CAST_SPEC_MAP.get(tuple(words))
    if spec is None:
      return None
    return spec, j + 1

  def _parse_unary(self) -> CExpr:
    op = self._match_op("+", "-", "~", "!")
    if op is not None:
      return CUnary(op, self._parse_unary())  # type: ignore[arg-type]
    cast_info = self._try_parse_cast_spec()
    if cast_info is not None:
      target_type, next_pos = cast_info
      self.pos = next_pos
      return CCast(target_type, self._parse_unary())
    return self._parse_primary()

  def _parse_primary(self) -> CExpr:
    tok = self._cur()
    if tok.kind == "INT":
      self._advance()
      return CIntLit(
        value=tok.int_val,
        unsigned=tok.unsigned,
        long_count=tok.long_count,
        is_decimal=tok.is_decimal,
      )
    if tok.kind == "IDENT":
      self._advance()
      if tok.text in ("true", "True"):
        return CBoolLit(True)
      if tok.text in ("false", "False"):
        return CBoolLit(False)
      if self._match_op("."):
        attr = self._cur()
        if attr.kind != "IDENT":
          raise CExprError(f"expected attribute name after `{tok.text}.` in `{self.src}` at {attr.pos}")
        self._advance()
        if self._cur().kind == "OP" and self._cur().text == "(":
          raise CExprError(f"call expression `{tok.text}.{attr.text}(...)` unsupported in `{self.src}`")
        return CAttr(tok.text, attr.text)
      if self._cur().kind == "OP" and self._cur().text == "(":
        raise CExprError(f"call expression `{tok.text}(...)` unsupported in `{self.src}`")
      return CIdent(tok.text)
    if self._match_op("("):
      inner = self._parse_ternary()
      self._expect_op(")")
      return inner
    raise CExprError(f"unexpected token `{tok.text or 'EOF'}` in `{self.src}` at {tok.pos}")


def parse_c_expr(expr: str) -> CExpr:
  """Parse a C/CUDA scalar expression string using exact ISO C operator precedence."""
  text = expr.strip()
  if not text:
    raise CExprError("empty C expression")
  tokens = _tokenize_c_expr(text)
  return _CExprParser(text, tokens).parse()


# ---------------------------------------------------------------------------
# Typed C Constant Evaluation (Usual Arithmetic Conversions + Wrap Detection)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TypedConst:
  """Result of evaluating a constant C expression under ISO C/CUDA integer semantics."""

  value: int
  ctype: CType
  exact_value: int
  wrapped: bool = False


def common_c_type(t1: CType, t2: CType) -> CType:
  """ISO C / CUDA LP64 usual arithmetic conversion between 32/64-bit integer types."""
  if t1 == t2:
    return t1
  if "uint64" in (t1, t2):
    return "uint64"
  if "int64" in (t1, t2):
    return "int64"
  return "uint32"


def _c_type_bounds(ctype: CType) -> tuple[int, int, int]:
  if ctype == "int32":
    return INT32_MIN, INT32_MAX, 32
  if ctype == "uint32":
    return 0, UINT32_MAX, 32
  if ctype == "int64":
    return INT64_MIN, INT64_MAX, 64
  return 0, UINT64_MAX, 64


def _coerce_c_value(val: int, ctype: CType) -> tuple[int, bool]:
  lo, hi, bits = _c_type_bounds(ctype)
  wrapped = val < lo or val > hi
  mask = (1 << bits) - 1
  u = val & mask
  if lo < 0 and u >= (1 << (bits - 1)):
    return u - (1 << bits), wrapped
  return u, wrapped


def _literal_c_type(lit: CIntLit) -> tuple[CType, bool]:
  v = lit.value
  if lit.unsigned:
    if lit.long_count == 0 and v <= UINT32_MAX:
      return "uint32", False
    return "uint64", v > UINT64_MAX
  if lit.long_count == 0:
    if v <= INT32_MAX:
      return "int32", False
    if not lit.is_decimal and v <= UINT32_MAX:
      return "uint32", False
    if v <= INT64_MAX:
      return "int64", False
    return "uint64", v > UINT64_MAX
  if v <= INT64_MAX:
    return "int64", False
  return "uint64", v > UINT64_MAX


def _c_trunc_div(a: int, b: int) -> int:
  q = abs(a) // abs(b)
  return -q if (a < 0) ^ (b < 0) else q


def _c_trunc_mod(a: int, b: int) -> int:
  return a - _c_trunc_div(a, b) * b


def eval_const_cexpr(
  node: CExpr,
  env: dict[str, TypedConst] | None = None,
) -> TypedConst | None:
  """Evaluate ``node`` as a typed C constant, or return ``None`` if non-constant.

  Raises :class:`CExprError` on undefined constant operations (division/modulo by
  zero or out-of-range shift counts).
  """
  if isinstance(node, CBoolLit):
    v = 1 if node.value else 0
    return TypedConst(v, "int32", v, False)

  if isinstance(node, CIntLit):
    ct, ov = _literal_c_type(node)
    coerced, wr = _coerce_c_value(node.value, ct)
    return TypedConst(coerced, ct, node.value, ov or wr)

  if isinstance(node, CIdent):
    return env.get(node.name) if env else None

  if isinstance(node, CAttr):
    return None

  if isinstance(node, CCast):
    inner = eval_const_cexpr(node.operand, env)
    if inner is None:
      return None
    if node.target_type == "bool":
      bv = 1 if inner.value != 0 else 0
      return TypedConst(bv, "int32", bv, False)
    coerced, wr = _coerce_c_value(inner.value, node.target_type)
    exact_oob = inner.exact_value < _c_type_bounds(node.target_type)[0] or (
      inner.exact_value > _c_type_bounds(node.target_type)[1]
    )
    return TypedConst(coerced, node.target_type, inner.exact_value, inner.wrapped or wr or exact_oob)

  if isinstance(node, CUnary):
    inner = eval_const_cexpr(node.operand, env)
    if inner is None:
      return None
    if node.op == "+":
      return inner
    if node.op == "!":
      bv = 1 if inner.value == 0 else 0
      return TypedConst(bv, "int32", bv, False)
    if node.op == "-":
      exact = -inner.exact_value
      coerced, wr = _coerce_c_value(-inner.value, inner.ctype)
      return TypedConst(coerced, inner.ctype, exact, inner.wrapped or wr)
    if node.op == "~":
      lo, _, bits = _c_type_bounds(inner.ctype)
      if lo == 0:
        inv = ((1 << bits) - 1) ^ (inner.value & ((1 << bits) - 1))
        return TypedConst(inv, inner.ctype, inv, inner.wrapped)
      inv = ~inner.value
      return TypedConst(inv, inner.ctype, ~inner.exact_value, inner.wrapped)
    return None

  if isinstance(node, CTernary):
    cv = eval_const_cexpr(node.cond, env)
    if cv is None:
      return None
    branch = node.then_expr if cv.value != 0 else node.else_expr
    return eval_const_cexpr(branch, env)

  if isinstance(node, CBinary):
    if node.op == "&&":
      lv = eval_const_cexpr(node.left, env)
      if lv is None:
        return None
      if lv.value == 0:
        return TypedConst(0, "int32", 0, False)
      rv = eval_const_cexpr(node.right, env)
      if rv is None:
        return None
      bv = 1 if rv.value != 0 else 0
      return TypedConst(bv, "int32", bv, False)
    if node.op == "||":
      lv = eval_const_cexpr(node.left, env)
      if lv is None:
        return None
      if lv.value != 0:
        return TypedConst(1, "int32", 1, False)
      rv = eval_const_cexpr(node.right, env)
      if rv is None:
        return None
      bv = 1 if rv.value != 0 else 0
      return TypedConst(bv, "int32", bv, False)

    lv = eval_const_cexpr(node.left, env)
    rv = eval_const_cexpr(node.right, env)
    if lv is None or rv is None:
      return None

    if node.op in ("<", "<=", ">", ">=", "==", "!="):
      ct = common_c_type(lv.ctype, rv.ctype)
      la, _ = _coerce_c_value(lv.value, ct)
      rb, _ = _coerce_c_value(rv.value, ct)
      ok = {
        "<": la < rb,
        "<=": la <= rb,
        ">": la > rb,
        ">=": la >= rb,
        "==": la == rb,
        "!=": la != rb,
      }[node.op]
      bv = 1 if ok else 0
      return TypedConst(bv, "int32", bv, False)

    if node.op in ("<<", ">>"):
      _, _, bits = _c_type_bounds(lv.ctype)
      if rv.value < 0 or rv.value >= bits:
        raise CExprError(f"shift count {rv.value} out of range [0, {bits}) for {lv.ctype}")
      if node.op == "<<":
        exact = lv.exact_value << rv.value
        coerced, wr = _coerce_c_value(lv.value << rv.value, lv.ctype)
        return TypedConst(coerced, lv.ctype, exact, lv.wrapped or rv.wrapped or wr)
      lo, _, _ = _c_type_bounds(lv.ctype)
      if lo == 0:
        res = (lv.value & ((1 << bits) - 1)) >> rv.value
        return TypedConst(res, lv.ctype, res, lv.wrapped or rv.wrapped)
      res = lv.value >> rv.value
      return TypedConst(res, lv.ctype, lv.exact_value >> rv.value, lv.wrapped or rv.wrapped)

    ct = common_c_type(lv.ctype, rv.ctype)
    la, wr_l = _coerce_c_value(lv.value, ct)
    rb, wr_r = _coerce_c_value(rv.value, ct)
    base_wrap = lv.wrapped or rv.wrapped or wr_l or wr_r

    if node.op == "+":
      exact = lv.exact_value + rv.exact_value
      coerced, wr = _coerce_c_value(la + rb, ct)
      return TypedConst(coerced, ct, exact, base_wrap or wr)
    if node.op == "-":
      exact = lv.exact_value - rv.exact_value
      coerced, wr = _coerce_c_value(la - rb, ct)
      return TypedConst(coerced, ct, exact, base_wrap or wr)
    if node.op == "*":
      exact = lv.exact_value * rv.exact_value
      coerced, wr = _coerce_c_value(la * rb, ct)
      return TypedConst(coerced, ct, exact, base_wrap or wr)
    if node.op == "/":
      if rb == 0:
        raise CExprError("division by zero in constant C expression")
      exact = _c_trunc_div(lv.exact_value, rv.exact_value) if rv.exact_value != 0 else 0
      coerced, wr = _coerce_c_value(_c_trunc_div(la, rb), ct)
      return TypedConst(coerced, ct, exact, base_wrap or wr)
    if node.op == "%":
      if rb == 0:
        raise CExprError("modulo by zero in constant C expression")
      exact = _c_trunc_mod(lv.exact_value, rv.exact_value) if rv.exact_value != 0 else 0
      coerced, wr = _coerce_c_value(_c_trunc_mod(la, rb), ct)
      return TypedConst(coerced, ct, exact, base_wrap or wr)
    if node.op == "&":
      val = la & rb
      coerced, wr = _coerce_c_value(val, ct)
      return TypedConst(coerced, ct, coerced, base_wrap or wr)
    if node.op == "|":
      val = la | rb
      coerced, wr = _coerce_c_value(val, ct)
      return TypedConst(coerced, ct, coerced, base_wrap or wr)
    if node.op == "^":
      val = la ^ rb
      coerced, wr = _coerce_c_value(val, ct)
      return TypedConst(coerced, ct, coerced, base_wrap or wr)
  return None


def _eval_const_ir_expr(expr: ir.Expr) -> int | None:
  if isinstance(expr, ir.Const):
    if isinstance(expr.value, bool):
      return int(expr.value)
    if isinstance(expr.value, int):
      return expr.value
    return None
  if isinstance(expr, ir.Cast):
    inner = _eval_const_ir_expr(expr.arg)
    if inner is None:
      return None
    if expr.type.name == "bool":
      return 1 if inner != 0 else 0
    if expr.type.kind in ("i", "u"):
      ct: CType = (
        "uint32"
        if expr.type.name == "uint32"
        else ("int32" if expr.type.name == "int32" else ("uint64" if expr.type.name == "uint64" else "int64"))
      )
      coerced, _ = _coerce_c_value(inner, ct)
      return coerced
    return None
  if isinstance(expr, ir.Prim):
    vals = [_eval_const_ir_expr(a) for a in expr.args]
    if any(v is None for v in vals):
      return None
    iv = [int(v) for v in vals if v is not None]
    op = expr.op
    if op == "neg" and len(iv) == 1:
      return -iv[0]
    if op == "not" and len(iv) == 1:
      return 1 if iv[0] == 0 else 0
    if len(iv) == 2:
      a, b = iv
      if op == "add":
        return a + b
      if op == "sub":
        return a - b
      if op == "mul":
        return a * b
      if op in ("floordiv", "div") and b != 0:
        return a // b if op == "floordiv" else _c_trunc_div(a, b)
      if op == "mod" and b != 0:
        return a % b
      if op == "bitand":
        return a & b
      if op == "bitor":
        return a | b
      if op == "bitxor":
        return a ^ b
      if op == "eq":
        return 1 if a == b else 0
      if op == "ne":
        return 1 if a != b else 0
      if op == "lt":
        return 1 if a < b else 0
      if op == "le":
        return 1 if a <= b else 0
      if op == "gt":
        return 1 if a > b else 0
      if op == "ge":
        return 1 if a >= b else 0
      if op == "and":
        return 1 if (a != 0 and b != 0) else 0
      if op == "or":
        return 1 if (a != 0 or b != 0) else 0
  return None


def eval_const_int(
  expr: int | str | ir.Expr | None,
  *,
  env: dict[str, TypedConst] | None = None,
) -> int | None:
  """Evaluate ``expr`` to its exact C-typed constant integer value, or ``None`` if non-constant."""
  if expr is None:
    return None
  if isinstance(expr, bool):
    return int(expr)
  if isinstance(expr, int):
    return expr
  if isinstance(expr, ir.Expr):
    return _eval_const_ir_expr(expr)
  if isinstance(expr, str):
    try:
      node = parse_c_expr(expr)
      tc = eval_const_cexpr(node, env)
    except CExprError:
      return None
    return None if tc is None else tc.value
  return None


def eval_const_truthiness(
  expr: int | str | ir.Expr | None,
  *,
  env: dict[str, TypedConst] | None = None,
) -> bool | None:
  """Return ``True``/``False`` when ``expr`` is statically constant under C precedence, else ``None``."""
  val = eval_const_int(expr, env=env)
  return None if val is None else (val != 0)


# ---------------------------------------------------------------------------
# Task-Tape 32-Bit Unsigned Counter Analysis (#834)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CounterExprSummary:
  """Normalized 32-bit unsigned counter expression semantics shared across verifier and emitters."""

  kind: Literal["const", "cta_linear", "unknown", "invalid_syntax"]
  raw: object
  c_expr: CExpr | None = None
  exact_val: int | None = None
  u32_val: int | None = None
  negative: bool = False
  overflows_u32: bool = False
  cta_coeff: int = 0
  cta_offset: int = 0
  reason: str = ""


def _eval_cta_affine(
  node: CExpr,
  cta_vars: frozenset[str],
  env: dict[str, TypedConst],
) -> tuple[int, int] | None:
  """Try to represent ``node`` as an exact affine form ``(coeff, offset)`` meaning ``coeff * N + offset``."""
  tc = eval_const_cexpr(node, env)
  if tc is not None:
    if tc.wrapped:
      return None
    return (0, tc.exact_value)
  if isinstance(node, CIdent):
    if node.name in cta_vars:
      return (1, 0)
    return None
  if isinstance(node, CCast):
    if node.target_type in ("uint32", "int32", "int64", "uint64"):
      return _eval_cta_affine(node.operand, cta_vars, env)
    return None
  if isinstance(node, CUnary):
    inner = _eval_cta_affine(node.operand, cta_vars, env)
    if inner is None:
      return None
    if node.op == "+":
      return inner
    if node.op == "-":
      return (-inner[0], -inner[1])
    return None
  if isinstance(node, CBinary):
    la = _eval_cta_affine(node.left, cta_vars, env)
    ra = _eval_cta_affine(node.right, cta_vars, env)
    if la is None or ra is None:
      return None
    if node.op == "+":
      return (la[0] + ra[0], la[1] + ra[1])
    if node.op == "-":
      return (la[0] - ra[0], la[1] - ra[1])
    if node.op == "*":
      if la[0] == 0:
        return (la[1] * ra[0], la[1] * ra[1])
      if ra[0] == 0:
        return (la[0] * ra[1], la[1] * ra[1])
  return None


def analyze_counter_expr(
  expr: int | str | ir.Expr,
  *,
  const_env: dict[str, TypedConst] | None = None,
  cta_vars: frozenset[str] = frozenset({"parakeet_n_ctas"}),
) -> CounterExprSummary:
  """Normalize and range-check a ``PageCounterBarrier`` increment or threshold expression."""
  env = const_env or {}
  if isinstance(expr, bool):
    v = int(expr)
    return CounterExprSummary("const", expr, exact_val=v, u32_val=v)
  if isinstance(expr, int):
    neg = expr < 0
    ov = expr > UINT32_MAX
    u32 = expr if (0 <= expr <= UINT32_MAX) else None
    return CounterExprSummary("const", expr, exact_val=expr, u32_val=u32, negative=neg, overflows_u32=ov)
  if isinstance(expr, ir.Expr):
    if isinstance(expr, ir.Var) and expr.name in cta_vars:
      return CounterExprSummary("cta_linear", expr, cta_coeff=1, cta_offset=0)
    iv = _eval_const_ir_expr(expr)
    if iv is not None:
      neg = iv < 0
      ov = iv > UINT32_MAX
      u32 = iv if (0 <= iv <= UINT32_MAX) else None
      return CounterExprSummary("const", expr, exact_val=iv, u32_val=u32, negative=neg, overflows_u32=ov)
    return CounterExprSummary("unknown", expr, reason=f"unproven symbolic IR counter expression `{expr}`")
  if isinstance(expr, str):
    try:
      node = parse_c_expr(expr)
    except CExprError as exc:
      return CounterExprSummary("invalid_syntax", expr, reason=str(exc))
    try:
      tc = eval_const_cexpr(node, env)
    except CExprError as exc:
      return CounterExprSummary("invalid_syntax", expr, c_expr=node, reason=str(exc))
    if tc is not None:
      neg = tc.exact_value < 0
      ov = tc.exact_value > UINT32_MAX or (tc.wrapped and not neg)
      if tc.wrapped and tc.exact_value < 0:
        neg = True
        ov = True
      u32 = tc.exact_value if (not neg and not ov and 0 <= tc.exact_value <= UINT32_MAX) else None
      return CounterExprSummary(
        "const",
        expr,
        c_expr=node,
        exact_val=tc.exact_value,
        u32_val=u32,
        negative=neg,
        overflows_u32=ov,
      )
    aff = _eval_cta_affine(node, cta_vars, env)
    if aff is not None:
      coeff, offset = aff
      if coeff == 0:
        neg = offset < 0
        ov = offset > UINT32_MAX
        u32 = offset if (0 <= offset <= UINT32_MAX) else None
        return CounterExprSummary(
          "const",
          expr,
          c_expr=node,
          exact_val=offset,
          u32_val=u32,
          negative=neg,
          overflows_u32=ov,
        )
      return CounterExprSummary("cta_linear", expr, c_expr=node, cta_coeff=coeff, cta_offset=offset)
    return CounterExprSummary("unknown", expr, c_expr=node, reason=f"unproven symbolic counter expression `{expr}`")
  return CounterExprSummary("invalid_syntax", expr, reason=f"unsupported counter expression type {type(expr).__name__}")


def extract_cta_clamp_bound(expr: str) -> int | None:
  """Recognize ``(gridDim.x <= K ? gridDim.x : K)`` and return ``K`` if valid, else ``None``."""
  try:
    node = parse_c_expr(expr)
  except CExprError:
    return None
  if not isinstance(node, CTernary):
    return None
  cond = node.cond
  if not isinstance(cond, CBinary) or cond.op not in ("<=", "<"):
    return None
  if not (isinstance(cond.left, CAttr) and cond.left.obj == "gridDim" and cond.left.attr == "x"):
    return None
  if not (isinstance(node.then_expr, CAttr) and node.then_expr.obj == "gridDim" and node.then_expr.attr == "x"):
    return None
  c_cond = eval_const_cexpr(cond.right)
  c_else = eval_const_cexpr(node.else_expr)
  if c_cond is None or c_else is None or c_cond.value != c_else.value or c_cond.value <= 0:
    return None
  return c_cond.value


# ---------------------------------------------------------------------------
# Canonical Counted-Loop Semantics (#836)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForLoopPlan:
  """Single counted-loop definition shared by verification, CUDA/Metal, and Direct PTX."""

  var_name: str
  step_kind: Literal[
    "const_pos",
    "const_neg",
    "const_zero",
    "known_pos_dynamic",
    "dynamic",
    "compound_div",
    "compound_shr",
    "compound_shl",
    "invalid_compound",
  ]
  inclusive: bool
  start_const: int | None
  stop_const: int | None
  step_const: int | None
  min_trips: int
  max_trips: int | None
  error_code: str | None = None
  error_message: str = ""


def _compound_trip_count(
  kind: Literal["compound_div", "compound_shr", "compound_shl"],
  start: int | None,
  stop: int | None,
  rhs: int | None,
  inclusive: bool,
) -> tuple[int, int | None]:
  if start is None or stop is None or rhs is None:
    return (0, None)
  trips = 0
  cur = start
  if kind == "compound_div":
    if start < 0 or rhs <= 1:
      return (0, None)
    while (cur >= stop if inclusive else cur > stop) and trips < 128:
      if cur == 0:
        return (0, None)
      trips += 1
      cur = _c_trunc_div(cur, rhs)
    return (trips, trips) if trips < 128 else (0, None)
  if kind == "compound_shr":
    if start < 0 or rhs <= 0:
      return (0, None)
    while (cur >= stop if inclusive else cur > stop) and trips < 128:
      if cur == 0:
        return (0, None)
      trips += 1
      cur >>= rhs
    return (trips, trips) if trips < 128 else (0, None)
  if start <= 0 or rhs <= 0:
    return (0, None)
  while (cur <= stop if inclusive else cur < stop) and trips < 128:
    trips += 1
    cur <<= rhs
  return (trips, trips) if trips < 128 else (0, None)


def analyze_for_loop(
  st: ForLoop,
  *,
  const_env: dict[str, TypedConst] | None = None,
) -> ForLoopPlan:
  """Normalize induction bounds, direction, zero-step guard, and exact trip counts for ``st``."""
  vname = st.var.name if isinstance(st.var, ir.Var) else str(st.var)
  start_c = eval_const_int(st.start, env=const_env)
  stop_c = eval_const_int(st.stop, env=const_env)

  if isinstance(st.step, str):
    step_s = st.step.strip()
    for prefix, kind in (("/=", "compound_div"), (">>=", "compound_shr"), ("<<=", "compound_shl")):
      if step_s.startswith(prefix):
        rhs_s = step_s[len(prefix) :].strip()
        rhs_c = eval_const_int(rhs_s, env=const_env)
        if kind == "compound_div" and rhs_c is not None and rhs_c <= 1:
          return ForLoopPlan(
            vname,
            "invalid_compound",
            st.inclusive,
            start_c,
            stop_c,
            None,
            0,
            0,
            error_code="for_loop_invalid_step",
            error_message=f"ForLoop `{vname}` has non-converging compound step `{st.step}`",
          )
        if kind in ("compound_shr", "compound_shl") and rhs_c is not None and rhs_c <= 0:
          return ForLoopPlan(
            vname,
            "invalid_compound",
            st.inclusive,
            start_c,
            stop_c,
            None,
            0,
            0,
            error_code="for_loop_invalid_step",
            error_message=f"ForLoop `{vname}` has non-converging compound shift step `{st.step}`",
          )
        lo, hi = _compound_trip_count(kind, start_c, stop_c, rhs_c, st.inclusive)
        return ForLoopPlan(vname, kind, st.inclusive, start_c, stop_c, None, lo, hi)

  step_c = eval_const_int(st.step, env=const_env)
  if step_c is not None:
    if step_c == 0:
      return ForLoopPlan(
        vname,
        "const_zero",
        st.inclusive,
        start_c,
        stop_c,
        0,
        0,
        0,
        error_code="for_loop_zero_step",
        error_message=f"ForLoop `{vname}` has zero step `{st.step}` (non-terminating loop)",
      )
    if step_c > 0:
      if start_c is not None and stop_c is not None:
        span = (stop_c - start_c + 1) if st.inclusive else (stop_c - start_c)
        trips = (span + step_c - 1) // step_c if span > 0 else 0
        return ForLoopPlan(vname, "const_pos", st.inclusive, start_c, stop_c, step_c, trips, trips)
      return ForLoopPlan(vname, "const_pos", st.inclusive, start_c, stop_c, step_c, 0, None)
    neg_step = -step_c
    if start_c is not None and stop_c is not None:
      span = (start_c - stop_c + 1) if st.inclusive else (start_c - stop_c)
      trips = (span + neg_step - 1) // neg_step if span > 0 else 0
      return ForLoopPlan(vname, "const_neg", st.inclusive, start_c, stop_c, step_c, trips, trips)
    return ForLoopPlan(vname, "const_neg", st.inclusive, start_c, stop_c, step_c, 0, None)

  if isinstance(st.step, str) and st.step.strip() in _KNOWN_POSITIVE_STRIDE_NAMES:
    return ForLoopPlan(vname, "known_pos_dynamic", st.inclusive, start_c, stop_c, None, 0, None)

  return ForLoopPlan(vname, "dynamic", st.inclusive, start_c, stop_c, None, 0, None)


# ---------------------------------------------------------------------------
# Collective Participation & Uniformity Semantics (#835)
# ---------------------------------------------------------------------------


def _merge_uniformity(a: UniformityLevel, b: UniformityLevel) -> UniformityLevel:
  if a == "subset_cta" or b == "subset_cta":
    return "subset_cta"
  if a == "subset_grid" or b == "subset_grid":
    return "subset_grid"
  return "all_grid"


def _walk_cexpr_uniformity(
  node: CExpr,
  grid_uniform_names: frozenset[str],
  cta_uniform_names: frozenset[str],
) -> UniformityLevel:
  if isinstance(node, (CIntLit, CBoolLit)):
    return "all_grid"
  if isinstance(node, CAttr):
    return _CUDA_ATTR_UNIFORMITY.get((node.obj, node.attr), "subset_cta")
  if isinstance(node, CIdent):
    if node.name in _BUILTIN_THREAD_VARYING_NAMES:
      return "subset_cta"
    if node.name in grid_uniform_names or node.name in _BUILTIN_GRID_UNIFORM_NAMES:
      return "all_grid"
    if node.name in cta_uniform_names or node.name in _BUILTIN_CTA_UNIFORM_NAMES:
      return "subset_grid"
    return "subset_cta"
  if isinstance(node, (CCast, CUnary)):
    return _walk_cexpr_uniformity(node.operand, grid_uniform_names, cta_uniform_names)
  if isinstance(node, CBinary):
    return _merge_uniformity(
      _walk_cexpr_uniformity(node.left, grid_uniform_names, cta_uniform_names),
      _walk_cexpr_uniformity(node.right, grid_uniform_names, cta_uniform_names),
    )
  if isinstance(node, CTernary):
    return _merge_uniformity(
      _walk_cexpr_uniformity(node.cond, grid_uniform_names, cta_uniform_names),
      _merge_uniformity(
        _walk_cexpr_uniformity(node.then_expr, grid_uniform_names, cta_uniform_names),
        _walk_cexpr_uniformity(node.else_expr, grid_uniform_names, cta_uniform_names),
      ),
    )
  return "subset_cta"


def classify_expr_uniformity(
  expr: int | str | ir.Expr | None,
  *,
  grid_uniform_names: frozenset[str] = frozenset(),
  cta_uniform_names: frozenset[str] = frozenset(),
  const_env: dict[str, TypedConst] | None = None,
) -> UniformityLevel:
  """Classify whether ``expr`` evaluates identically across the whole grid, each CTA, or varies by thread."""
  if expr is None or isinstance(expr, (bool, int)):
    return "all_grid"
  if eval_const_int(expr, env=const_env) is not None:
    return "all_grid"
  if isinstance(expr, str):
    try:
      node = parse_c_expr(expr)
    except CExprError:
      return "subset_cta"
    return _walk_cexpr_uniformity(node, grid_uniform_names, cta_uniform_names)
  if isinstance(expr, ir.Expr):
    level: UniformityLevel = "all_grid"
    for sub in ir.walk_expr(expr):
      if isinstance(sub, (ir.Load, ir.RtCall)):
        return "subset_cta"
      if isinstance(sub, ir.Var):
        if sub.name in _BUILTIN_THREAD_VARYING_NAMES:
          return "subset_cta"
        if sub.name in grid_uniform_names or sub.name in _BUILTIN_GRID_UNIFORM_NAMES:
          continue
        if sub.name in cta_uniform_names or sub.name in _BUILTIN_CTA_UNIFORM_NAMES:
          level = _merge_uniformity(level, "subset_grid")
        else:
          return "subset_cta"
    return level
  return "subset_cta"


def expr_explicitly_mentions_thread_id(expr: int | str | ir.Expr | None) -> bool:
  """Return True when ``expr`` explicitly references an intra-CTA thread, lane, or warp ID."""
  if expr is None or isinstance(expr, (bool, int)):
    return False
  if isinstance(expr, str):
    try:
      node = parse_c_expr(expr)
    except CExprError:
      return any(tok in expr for tok in ("threadIdx", "parakeet_tid", "parakeet_lane", "parakeet_warp"))
    stack: list[CExpr] = [node]
    while stack:
      cur = stack.pop()
      if isinstance(cur, CAttr) and cur.obj == "threadIdx":
        return True
      if isinstance(cur, CIdent) and cur.name in _BUILTIN_THREAD_VARYING_NAMES:
        return True
      if isinstance(cur, (CCast, CUnary)):
        stack.append(cur.operand)
      elif isinstance(cur, CBinary):
        stack.append(cur.left)
        stack.append(cur.right)
      elif isinstance(cur, CTernary):
        stack.append(cur.cond)
        stack.append(cur.then_expr)
        stack.append(cur.else_expr)
    return False
  if isinstance(expr, ir.Expr):
    return any(isinstance(sub, ir.Var) and sub.name in _BUILTIN_THREAD_VARYING_NAMES for sub in ir.walk_expr(expr))
  return False


@dataclass(frozen=True)
class ScopeGuardPlan:
  """Actual emitted participation predicate and uniformity summary for a :class:`ScopeGuard`."""

  mode: Literal["explicit_pred", "lane_id", "elected_leader", "cta_thread_id"]
  scope: IssueScope
  lane_id: int
  pred_expr: str | ir.Expr | None
  parsed_pred: CExpr | None
  const_truth: bool | None
  participation: UniformityLevel
  reason: str


def analyze_scope_guard(
  st: ScopeGuard,
  *,
  grid_uniform_names: frozenset[str] = frozenset(),
  cta_uniform_names: frozenset[str] = frozenset(),
  const_env: dict[str, TypedConst] | None = None,
) -> ScopeGuardPlan:
  """Derive both the emitted guard form and its true thread-participation domain."""
  if st.pred_expr is not None:
    parsed: CExpr | None = None
    if isinstance(st.pred_expr, str):
      try:
        parsed = parse_c_expr(st.pred_expr)
      except CExprError:
        parsed = None
    truth = eval_const_truthiness(st.pred_expr, env=const_env)
    if truth is not None:
      part: UniformityLevel = "all_grid"
      reason = f"ScopeGuard({st.scope.value}, const pred={truth})"
    else:
      part = classify_expr_uniformity(
        st.pred_expr,
        grid_uniform_names=grid_uniform_names,
        cta_uniform_names=cta_uniform_names,
        const_env=const_env,
      )
      reason = f"ScopeGuard({st.scope.value}, pred=`{st.pred_expr}`, participation={part})"
    return ScopeGuardPlan(
      mode="explicit_pred",
      scope=st.scope,
      lane_id=st.lane_id,
      pred_expr=st.pred_expr,
      parsed_pred=parsed,
      const_truth=truth,
      participation=part,
      reason=reason,
    )

  if st.scope == IssueScope.LANE:
    return ScopeGuardPlan(
      mode="lane_id",
      scope=st.scope,
      lane_id=st.lane_id,
      pred_expr=None,
      parsed_pred=None,
      const_truth=None,
      participation="subset_cta",
      reason=f"ScopeGuard(lane, lane_id={st.lane_id}) elects a single lane per warp",
    )
  if st.scope == IssueScope.ELECTED_LEADER:
    return ScopeGuardPlan(
      mode="elected_leader",
      scope=st.scope,
      lane_id=st.lane_id,
      pred_expr=None,
      parsed_pred=None,
      const_truth=None,
      participation="subset_cta",
      reason="ScopeGuard(elected_leader) elects a single leader lane per warp",
    )
  return ScopeGuardPlan(
    mode="cta_thread_id",
    scope=st.scope,
    lane_id=st.lane_id,
    pred_expr=None,
    parsed_pred=None,
    const_truth=None,
    participation="subset_cta",
    reason=f"ScopeGuard({st.scope.value}, lane_id={st.lane_id}) restricts execution to single thread (tid == {st.lane_id})",
  )


# ---------------------------------------------------------------------------
# Unified Memory Scope Resolution for Synchronization Operations (#844)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyncOpPlan:
  """Complete checked synchronization description shared by verifier, CUDA, and Direct PTX."""

  kind: Literal["page_signal", "page_wait", "epoch_barrier"]
  scope: MemScope
  order: MemOrder
  ptx_fence: str
  ptx_atom_op: str
  ptx_atom_exch_op: str
  ptx_load_op: str
  cuda_helper: str
  min_ptx_sm: int
  requires_cluster_hw: bool
  errors: tuple[tuple[str, str], ...] = ()


def resolve_page_counter_sync(
  pb: PageCounterBarrier,
  arg: PageCounterArg | None,
  *,
  target: TargetProfile | None = None,
  cluster_size: int = 1,
  resident_ctas: int = 1,
) -> SyncOpPlan:
  """Resolve and validate memory scope, ordering, target capability, and emitted ops for ``pb``."""
  errs: list[tuple[str, str]] = []
  scope = pb.scope
  legal_scopes = ("cluster", "gpu", "sys")

  if scope not in legal_scopes:
    errs.append(
      (
        "page_counter_invalid_scope",
        f"PageCounterBarrier(page={pb.page_id}) uses illegal inter-CTA scope `{scope}` (need cluster/gpu/sys)",
      )
    )
  if arg is not None:
    if arg.scope not in legal_scopes:
      errs.append(
        (
          "page_counter_invalid_scope",
          f"PageCounterArg `{arg.name}` uses illegal inter-CTA scope `{arg.scope}` (need cluster/gpu/sys)",
        )
      )
    elif scope in legal_scopes and arg.scope != scope:
      errs.append(
        (
          "page_counter_scope_mismatch",
          f"PageCounterBarrier(page={pb.page_id}) scope `{scope}` does not match PageCounterArg `{arg.name}` scope `{arg.scope}`",
        )
      )

  if pb.op == "wait" and pb.order not in ("acquire", "acq_rel"):
    errs.append(
      (
        "page_counter_wait_order",
        f"PageCounterBarrier wait on page {pb.page_id} requires `acquire` or `acq_rel`, got `{pb.order}`",
      )
    )
  if pb.op == "signal" and pb.order not in ("release", "acq_rel"):
    errs.append(
      (
        "page_counter_signal_order",
        f"PageCounterBarrier signal on page {pb.page_id} requires `release` or `acq_rel`, got `{pb.order}`",
      )
    )

  requires_cluster = scope == "cluster"
  if requires_cluster:
    if target is not None and target.kind == "cuda" and target.max_cluster_size <= 1:
      errs.append(
        (
          "page_counter_cluster_unsupported_target",
          f"PageCounterBarrier(page={pb.page_id}) cluster scope is unsupported on {target.name} "
          f"(max_cluster_size={target.max_cluster_size})",
        )
      )
    elif resident_ctas > max(1, cluster_size):
      errs.append(
        (
          "page_counter_cluster_scope_exceeds_cluster",
          f"PageCounterBarrier(page={pb.page_id}) cluster scope cannot synchronize "
          f"resident_ctas={resident_ctas} across cluster_size={cluster_size}",
        )
      )

  eff_scope = scope if scope in legal_scopes else "gpu"
  atom_sem = pb.order if pb.order in ("release", "acq_rel") else "release"
  if pb.op == "signal":
    cuda_helper = {
      "gpu": "parakeet_page_signal",
      "sys": "parakeet_page_signal_sys",
      "cluster": "parakeet_page_signal_cluster",
    }[eff_scope]
  else:
    cuda_helper = {
      "gpu": "parakeet_page_wait",
      "sys": "parakeet_page_wait_sys",
      "cluster": "parakeet_page_wait_cluster",
    }[eff_scope]

  return SyncOpPlan(
    kind="page_signal" if pb.op == "signal" else "page_wait",
    scope=scope,
    order=pb.order,
    ptx_fence=f"fence.acq_rel.{eff_scope};",
    ptx_atom_op=f"atom.{atom_sem}.{eff_scope}.global.add.u32",
    ptx_atom_exch_op=f"atom.release.{eff_scope}.global.exch.b32",
    ptx_load_op=f"ld.global.acquire.{eff_scope}.b32",
    cuda_helper=cuda_helper,
    min_ptx_sm=90 if requires_cluster else 70,
    requires_cluster_hw=requires_cluster,
    errors=tuple(errs),
  )


def resolve_epoch_barrier_sync(
  eb: EpochBarrier,
  arg: EpochBarrierArg | None,
) -> SyncOpPlan:
  """Resolve and validate memory scope and emitted synchronization ops for an :class:`EpochBarrier`."""
  errs: list[tuple[str, str]] = []
  scope = eb.scope
  if scope not in ("gpu", "sys"):
    errs.append(
      (
        "epoch_barrier_invalid_scope",
        f"EpochBarrier requires `gpu` or `sys` memory scope across CTAs, got `{scope}`",
      )
    )
  if not eb.dual_bank:
    errs.append(
      (
        "epoch_barrier_not_dual_bank",
        "EpochBarrier must use dual-bank / monotonic generation counters for CUDA Graph replay safety",
      )
    )
  eff_scope = scope if scope in ("gpu", "sys") else "gpu"
  dual = arg.dual_bank if arg is not None else eb.dual_bank
  if eff_scope == "sys":
    cuda_helper = "parakeet_grid_epoch_barrier_dual_sys" if dual else "parakeet_grid_epoch_barrier_sys"
  else:
    cuda_helper = "parakeet_grid_epoch_barrier_dual" if dual else "parakeet_grid_epoch_barrier"
  return SyncOpPlan(
    kind="epoch_barrier",
    scope=scope,
    order="acq_rel",
    ptx_fence=f"fence.acq_rel.{eff_scope};",
    ptx_atom_op=f"atom.acq_rel.{eff_scope}.global.add.u32",
    ptx_atom_exch_op=f"atom.release.{eff_scope}.global.exch.b32",
    ptx_load_op=f"ld.global.acquire.{eff_scope}.b32",
    cuda_helper=cuda_helper,
    min_ptx_sm=70,
    requires_cluster_hw=False,
    errors=tuple(errs),
  )


__all__ = [
  "CAttr",
  "CBinary",
  "CBoolLit",
  "CCast",
  "CExpr",
  "CExprError",
  "CIdent",
  "CIntLit",
  "CTernary",
  "CType",
  "CUnary",
  "CounterExprSummary",
  "ForLoopPlan",
  "INT32_MAX",
  "INT32_MIN",
  "INT64_MAX",
  "INT64_MIN",
  "ScopeGuardPlan",
  "SyncOpPlan",
  "TypedConst",
  "UINT32_MAX",
  "UINT64_MAX",
  "UniformityLevel",
  "analyze_counter_expr",
  "analyze_for_loop",
  "analyze_scope_guard",
  "classify_expr_uniformity",
  "common_c_type",
  "eval_const_cexpr",
  "eval_const_int",
  "eval_const_truthiness",
  "expr_explicitly_mentions_thread_id",
  "extract_cta_clamp_bound",
  "parse_c_expr",
  "resolve_epoch_barrier_sync",
  "resolve_page_counter_sync",
]
