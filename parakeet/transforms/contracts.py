"""Zero-runtime-cost declarative pass contracts, lightweight abstract interpretation,
and static compiler invariant audits.

Production compilation and execution pay **zero overhead** when disabled (the default):
:func:`pipeline.run` executes a single boolean check on ``config.verify_contracts``
(or ``PARAKEET_VERIFY_CONTRACTS=1``). When enabled in tests, CI, or debugging, every
SSA and middle-end pass is bracketed by a fast single-pass abstract interpreter that
checks the pass's declared :class:`PassContract`:

1. **Signed-integer interval & non-zero domain** (:class:`SignedInterval`): tracks
   unknown signed integers as ``(-inf, +inf)`` (never conflating them with non-negative
   shape bounds), narrows on ``Check`` / ``If`` / operator extents, and detects newly
   introduced unguarded potentially-zero integer divisions/modulos.
2. **Buffer initialization & alias lattice** (:class:`BufState`): tracks fresh
   ``Alloc(zero=False)`` vs ``zero=True`` vs written vs external buffers through alias
   ``Assign`` chains, catching newly introduced reads/accumulations of uninitialized
   buffers and silently dropped writes to result or writable-parameter buffers.
3. **Observable-effect & ordering preservation**: checks signature preservation,
   impure ``RtCall`` preservation, check exception-class preservation, monotonic
   ``dim_guards`` commitment, and strict ordering invariants (e.g. never marking
   ``ordered=True`` ops or ``assign`` / non-associative scatters ``parallel=True``).
4. **Offline static audits** (:func:`audit_compiler_invariants`): verifies 100% pass
   contract coverage, checks ``ir.*`` / ``ssa.*`` attribute accesses via Python AST,
   bans unsafe ``dim_info(...)[0].lo >= 0`` / ``.lo == 0`` non-negativity traps, and
   verifies unique negative :class:`~parakeet.backends.device.DeviceHook` IDs.
"""

from __future__ import annotations

import ast
import inspect
from collections import Counter
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from ..errors import InternalError
from ..ndtypes import BufType, ScalarType
from ..ssa import ir as ssa
from ..syntax import ir
from .verify import LoweringLevel

# ---------------------------------------------------------------------------
# 1. Declarative Pass Contracts
# ---------------------------------------------------------------------------

_LIBRARY_RTCALLS = frozenset(
  {"gemm", "gemm_acc", "micro_gemm", "micro_gemm_acc", "argsort", "fft", "rfft", "ifft", "irfft", "sort"}
)
_RUNTIME_QUERY_RTCALLS = frozenset(
  {"num_chunks", "num_threads", "nthreads", "mat_all_finite", "block_max_f32", "block_max_f64"}
)


@dataclass(frozen=True, slots=True)
class PassContract:
  """Explicit preconditions and relational postconditions for one compiler pass."""

  name: str
  stage: str  # "ssa" | "ir" | "schedule" | "lowering"
  expects_level: LoweringLevel | None = None
  produces_level: LoweringLevel | None = None
  preserves_signature: bool = True
  preserves_result_writes: bool = True
  preserves_param_writes: bool = True
  preserves_uninit_safety: bool = True
  preserves_impure_calls: bool = True
  preserves_check_exc_types: bool = True
  may_introduce_check_exc_types: bool = False
  preserves_div_safety: bool = True
  preserves_ordered_ops: bool = True
  may_mutate_dim_guards: bool = False
  may_introduce_library_calls: bool = False
  description: str = ""


SSA_PASS_CONTRACTS: dict[str, PassContract] = {
  "lift_ssa_loops": PassContract(
    name="lift_ssa_loops",
    stage="ssa",
    expects_level=LoweringLevel.VALUE_SSA,
    produces_level=LoweringLevel.VALUE_SSA,
    preserves_check_exc_types=False,
    description="Lift structured SSA ForRange loops into Map/Reduce/Recur/Expand/Scatter.",
  ),
  "ssa_algebraic_simplify": PassContract(
    name="ssa_algebraic_simplify",
    stage="ssa",
    expects_level=LoweringLevel.VALUE_SSA,
    produces_level=LoweringLevel.ALGEBRAIC_SSA,
    preserves_check_exc_types=False,
    description="Identity Scatter->Map, filter-reduce fusion, reassociation, vertical/sibling fusion, remat, pure DCE.",
  ),
  "ssa_attach_schedules": PassContract(
    name="ssa_attach_schedules",
    stage="ssa",
    expects_level=LoweringLevel.ALGEBRAIC_SSA,
    produces_level=LoweringLevel.ALGEBRAIC_SSA,
    description="Attach target-aware schedule metadata to SSA operators without altering semantics.",
  ),
  "bufferize_ssa_to_ir": PassContract(
    name="bufferize_ssa_to_ir",
    stage="ssa",
    expects_level=LoweringLevel.ALGEBRAIC_SSA,
    produces_level=LoweringLevel.BUFFERIZED_OPS,
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Materialize value-level SSA operators into bufferized Index* operator IR.",
  ),
}

IR_PASS_CONTRACTS: dict[str, PassContract] = {
  "block outlining": PassContract(
    name="block outlining",
    stage="ir",
    description="Outline structurally identical repeated blocks into reusable subfunctions.",
  ),
  "loop lift": PassContract(
    name="loop lift",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Lift bufferized ForRange loops into IndexMap/IndexReduce/IndexScan/IndexFilter/IndexScatter.",
  ),
  "dead code": PassContract(
    name="dead code",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Remove provably dead allocations, assignments, and pure unreferenced operators.",
  ),
  "normalize": PassContract(
    name="normalize",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Simplify index arithmetic, Euclidean divmod, size-1 dims, and hoist/elide redundant checks.",
  ),
  "pointwise recurrence interchange": PassContract(
    name="pointwise recurrence interchange",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Interchange outer maps with inner causal recurrences/scans when dependence-free.",
  ),
  "algebraic graph rewrites": PassContract(
    name="algebraic graph rewrites",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Rewrite operator graphs using proven monoid/semiring/distributive algebraic identities.",
  ),
  "index network planning": PassContract(
    name="index network planning",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    may_introduce_library_calls=True,
    description="Plan contraction trees and optional dense GEMM dispatch over index networks.",
  ),
  "map distribution": PassContract(
    name="map distribution",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    may_introduce_library_calls=True,
    description="Distribute outer IndexMaps across inner operators and run fusion passes on sub-bodies.",
  ),
  "private workspace tiling": PassContract(
    name="private workspace tiling",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Promote small per-iteration GPU workspaces into block-resident shared/register memory.",
  ),
  "vertical fusion": PassContract(
    name="vertical fusion",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Fuse producer operators into downstream consumers to eliminate intermediate buffers.",
  ),
  "filter fusion": PassContract(
    name="filter fusion",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Fuse IndexFilter producers directly into downstream maps and reductions.",
  ),
  "sibling fusion": PassContract(
    name="sibling fusion",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Merge sibling IndexMap/IndexReduce/IndexScatter operators sharing a domain.",
  ),
  "contraction reassociation": PassContract(
    name="contraction reassociation",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Reassociate multi-operand tensor contractions to minimize intermediate flops/memory.",
  ),
  "monoidal tiling": PassContract(
    name="monoidal tiling",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Fuse online monoidal reductions (e.g. FlashAttention/softmax-matmul) into single-pass tiles.",
  ),
  "row pipeline fusion": PassContract(
    name="row pipeline fusion",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Fuse multi-stage row-wise map/reduce pipelines into warp/register-resident kernels.",
  ),
  "chunkwise scan": PassContract(
    name="chunkwise scan",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Tile associative/affine prefix scans into 3-stage parallel chunk summaries.",
  ),
  "pairwise fold tiling": PassContract(
    name="pairwise fold tiling",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Tile coupled-carry ordered folds (e.g. argmax/Welford/logsumexp) into parallel blocks.",
  ),
  "projected reduction tiling": PassContract(
    name="projected reduction tiling",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Tile projected reductions over shared/strided axes for cache and SM locality.",
  ),
  "reduction interchange": PassContract(
    name="reduction interchange",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Interchange outer/inner reduction axes to improve stride locality and vectorization.",
  ),
  "shared-factor tiling": PassContract(
    name="shared-factor tiling",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Fuse and tile reductions sharing common broadcast/factor operands.",
  ),
  "memoize gather": PassContract(
    name="memoize gather",
    stage="ir",
    preserves_check_exc_types=True,
    may_mutate_dim_guards=False,
    description="Precompute pure indexed-bucket suffixes over small unique domains when query count dominates.",
  ),
  "tiling": PassContract(
    name="tiling",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    may_introduce_library_calls=True,
    description="Tile dense contractions, stencils, and reductions for L1/L2/SMEM reuse.",
  ),
}

POST_PASS_CONTRACTS: dict[str, PassContract] = {
  "schedule": PassContract(
    name="schedule",
    stage="schedule",
    expects_level=LoweringLevel.BUFFERIZED_OPS,
    produces_level=LoweringLevel.SCHEDULED_OPS,
    may_mutate_dim_guards=True,
    description="Attach target hardware schedules to Index* operators without changing program semantics.",
  ),
  "elide dead zero allocs": PassContract(
    name="elide dead zero allocs",
    stage="ir",
    preserves_result_writes=True,
    preserves_uninit_safety=True,
    preserves_check_exc_types=True,
    may_mutate_dim_guards=True,
    description="Clear Alloc.zero=True iff the buffer is totally overwritten before any read or escape.",
  ),
  "lowering": PassContract(
    name="lowering",
    stage="lowering",
    expects_level=LoweringLevel.SCHEDULED_OPS,
    produces_level=LoweringLevel.LOWERED_LOOPS,
    preserves_check_exc_types=False,
    may_introduce_check_exc_types=True,
    may_mutate_dim_guards=True,
    may_introduce_library_calls=True,
    description="Lower Index* operators into ParLoop/ForRange loop IR and optional vendor/native kernels.",
  ),
}

ALL_PASS_CONTRACTS: dict[str, PassContract] = {
  **SSA_PASS_CONTRACTS,
  **IR_PASS_CONTRACTS,
  **POST_PASS_CONTRACTS,
}


# ---------------------------------------------------------------------------
# 2. Sound Signed Integer Interval Domain (default TOP = (-inf, +inf))
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SignedInterval:
  """Sound signed integer interval ``[lo, hi]`` where ``None`` means unbounded ``±inf``."""

  lo: int | None = None
  hi: int | None = None

  @property
  def is_nonneg(self) -> bool:
    return self.lo is not None and self.lo >= 0

  @property
  def is_pos(self) -> bool:
    return self.lo is not None and self.lo >= 1

  @property
  def is_neg(self) -> bool:
    return self.hi is not None and self.hi < 0

  @property
  def may_be_zero(self) -> bool:
    return (self.lo is None or self.lo <= 0) and (self.hi is None or self.hi >= 0)

  @property
  def exact(self) -> int | None:
    return self.lo if self.lo is not None and self.lo == self.hi else None

  def join(self, other: SignedInterval) -> SignedInterval:
    lo = None if (self.lo is None or other.lo is None) else min(self.lo, other.lo)
    hi = None if (self.hi is None or other.hi is None) else max(self.hi, other.hi)
    return SignedInterval(lo, hi)

  def meet(self, other: SignedInterval) -> SignedInterval:
    lo = other.lo if self.lo is None else (self.lo if other.lo is None else max(self.lo, other.lo))
    hi = other.hi if self.hi is None else (self.hi if other.hi is None else min(self.hi, other.hi))
    if lo is not None and hi is not None and lo > hi:
      return self
    return SignedInterval(lo, hi)

  def add(self, other: SignedInterval) -> SignedInterval:
    lo = None if (self.lo is None or other.lo is None) else self.lo + other.lo
    hi = None if (self.hi is None or other.hi is None) else self.hi + other.hi
    return SignedInterval(lo, hi)

  def neg(self) -> SignedInterval:
    lo = None if self.hi is None else -self.hi
    hi = None if self.lo is None else -self.lo
    return SignedInterval(lo, hi)

  def sub(self, other: SignedInterval) -> SignedInterval:
    return self.add(other.neg())

  def mul(self, other: SignedInterval) -> SignedInterval:
    if self.exact == 0 or other.exact == 0:
      return SignedInterval(0, 0)
    if self.lo is not None and self.hi is not None and other.lo is not None and other.hi is not None:
      prods = (self.lo * other.lo, self.lo * other.hi, self.hi * other.lo, self.hi * other.hi)
      return SignedInterval(min(prods), max(prods))
    if self.is_nonneg and other.is_nonneg:
      return SignedInterval(self.lo * other.lo, None)  # type: ignore[operator]
    if self.hi is not None and self.hi <= 0 and other.is_nonneg:
      return SignedInterval(None, self.hi * other.lo)  # type: ignore[operator]
    if self.is_nonneg and other.hi is not None and other.hi <= 0:
      return SignedInterval(None, self.lo * other.hi)  # type: ignore[operator]
    if self.hi is not None and self.hi <= 0 and other.hi is not None and other.hi <= 0:
      return SignedInterval(self.hi * other.hi, None)
    return SIGNED_TOP

  def imin(self, other: SignedInterval) -> SignedInterval:
    lo = None if (self.lo is None or other.lo is None) else min(self.lo, other.lo)
    if self.hi is None:
      hi = other.hi
    elif other.hi is None:
      hi = self.hi
    else:
      hi = min(self.hi, other.hi)
    return SignedInterval(lo, hi)

  def imax(self, other: SignedInterval) -> SignedInterval:
    if self.lo is None:
      lo = other.lo
    elif other.lo is None:
      lo = self.lo
    else:
      lo = max(self.lo, other.lo)
    hi = None if (self.hi is None or other.hi is None) else max(self.hi, other.hi)
    return SignedInterval(lo, hi)


SIGNED_TOP = SignedInterval(None, None)


# ---------------------------------------------------------------------------
# 3. Lightweight Abstract Interpretation over ir.Function
# ---------------------------------------------------------------------------


class BufState:
  """Abstract initialization state of a buffer equivalence class."""

  UNINIT = 0
  ZEROED = 1
  WRITTEN = 2
  EXTERNAL = 3


@dataclass(frozen=True, slots=True)
class IRAbstractState:
  """Compact sound abstract summary of an :class:`~parakeet.syntax.ir.Function`."""

  param_sig: tuple[tuple[str, bool], ...]
  result_sig: tuple[tuple[str, int], ...]
  written_results: frozenset[int]
  written_params: frozenset[int]
  uninit_reads: tuple[tuple[str, str], ...]
  impure_calls: tuple[tuple[str, int], ...]
  library_calls: tuple[tuple[str, int], ...]
  check_exc_types: frozenset[str]
  unguarded_zero_divs: int
  ordered_violations: tuple[str, ...]
  dim_guards: frozenset[tuple]
  unguarded_zero_divisors: frozenset[str] = frozenset()


class _IRAbstractInterpreter:
  """Single-pass lightweight abstract interpreter over ``ir.Function``."""

  def __init__(self, fn: ir.Function):
    self.fn = fn
    self.intervals: dict[int, SignedInterval] = {}
    self.nonzero: set[int] = set()
    self.defs: dict[int, ir.Expr] = {}
    # Buffer alias union-find + init states
    self.parent: dict[int, int] = {}
    self.buf_state: dict[int, int] = {}
    self.zero_len_bufs: set[int] = set()
    self.param_bufs: set[int] = set()
    self.written_params: set[int] = set()
    self.uninit_reads: list[tuple[str, str]] = []
    self.impure_calls: Counter[str] = Counter()
    self.library_calls: Counter[str] = Counter()
    self.check_exc_types: set[str] = set()
    self.unguarded_zero_divs: int = 0
    self.unguarded_zero_divisors: set[str] = set()
    self.ordered_violations: list[str] = []
    self._sub_cache: dict[int, IRAbstractState] = {}

  def _root(self, uid: int) -> int:
    r = uid
    while self.parent.get(r, r) != r:
      r = self.parent[r]
    while self.parent.get(uid, uid) != r:
      nxt = self.parent[uid]
      self.parent[uid] = r
      uid = nxt
    return r

  def _alias(self, a: int, b: int) -> None:
    ra, rb = self._root(a), self._root(b)
    if ra == rb:
      return
    sa = self.buf_state.get(ra, BufState.EXTERNAL)
    sb = self.buf_state.get(rb, BufState.EXTERNAL)
    self.parent[ra] = rb
    self.buf_state[rb] = max(sa, sb)
    if ra in self.zero_len_bufs and rb in self.zero_len_bufs:
      self.zero_len_bufs.add(rb)
    else:
      self.zero_len_bufs.discard(rb)

  def _state(self, uid: int) -> int:
    return self.buf_state.get(self._root(uid), BufState.EXTERNAL)

  def _mark_write(self, uid: int) -> None:
    r = self._root(uid)
    cur = self.buf_state.get(r, BufState.EXTERNAL)
    if cur < BufState.WRITTEN:
      self.buf_state[r] = BufState.WRITTEN
    if r in self.param_bufs or uid in self.param_bufs:
      self.written_params.add(r)

  def _mark_read(self, buf: ir.Var, kind: str, *, loop_guarded_written: frozenset[int] = frozenset()) -> None:
    r = self._root(buf.uid)
    if self.buf_state.get(r, BufState.EXTERNAL) == BufState.UNINIT and r not in self.zero_len_bufs:
      if kind == "load" and r in loop_guarded_written:
        return
      self.uninit_reads.append((buf.name, kind))

  def _eval_iv(self, e: ir.Expr, env: dict[int, SignedInterval], nz: set[int], depth: int = 0) -> SignedInterval:
    if depth > 16:
      return SIGNED_TOP
    if isinstance(e, ir.Const):
      if isinstance(e.value, int) and not isinstance(e.value, bool):
        return SignedInterval(int(e.value), int(e.value))
      return SIGNED_TOP
    if isinstance(e, ir.Var):
      if e.uid in env:
        return env[e.uid]
      if isinstance(e.type, ScalarType) and e.type.kind == "u":
        return SignedInterval(0, (1 << e.type.bits) - 1)
      return SIGNED_TOP
    if isinstance(e, ir.Cast):
      if isinstance(e.type, ScalarType) and e.type.kind == "u":
        iv = self._eval_iv(e.arg, env, nz, depth + 1)
        if iv.is_nonneg and iv.hi is not None and iv.hi < (1 << e.type.bits):
          return iv
        return SignedInterval(0, (1 << e.type.bits) - 1)
      if isinstance(e.arg.type, ScalarType) and isinstance(e.type, ScalarType):
        if e.arg.type.kind in "iu" and e.type.kind in "iu" and e.type.bits >= e.arg.type.bits:
          return self._eval_iv(e.arg, env, nz, depth + 1)
      return SIGNED_TOP
    if isinstance(e, ir.Prim):
      op = e.op
      if op == "neg" and len(e.args) == 1:
        return self._eval_iv(e.args[0], env, nz, depth + 1).neg()
      if len(e.args) == 2:
        a = self._eval_iv(e.args[0], env, nz, depth + 1)
        b = self._eval_iv(e.args[1], env, nz, depth + 1)
        if op == "add":
          return a.add(b)
        if op == "sub":
          res_iv = a.sub(b)
          # Algebraic identity: ``max(x, b) - b >= 0`` and ``max(b, x) - b >= 0`` for all integers!
          if not res_iv.is_nonneg and isinstance(e.args[1], ir.Var):
            a_arg = e.args[0]
            a_def = self.defs.get(a_arg.uid, a_arg) if isinstance(a_arg, ir.Var) else a_arg
            if isinstance(a_def, ir.Prim) and a_def.op == "max" and len(a_def.args) == 2:
              b_uid = e.args[1].uid
              if any(isinstance(mx, ir.Var) and mx.uid == b_uid for mx in a_def.args):
                res_iv = res_iv.meet(SignedInterval(0, None))
          return res_iv
        if op == "mul":
          return a.mul(b)
        if op == "min":
          return a.imin(b)
        if op == "max":
          return a.imax(b)
        if op == "floordiv" and b.is_pos:
          lo = None if a.lo is None else (a.lo // b.hi if b.hi is not None and a.lo >= 0 else None)
          hi = None if a.hi is None else (a.hi // b.lo if a.hi >= 0 else None)
          if a.is_nonneg and lo is None:
            lo = 0
          return SignedInterval(lo, hi)
        if op == "mod" and b.is_pos:
          return SignedInterval(0, None if b.hi is None else b.hi - 1)
      if op == "select" and len(e.args) == 3:
        return self._eval_iv(e.args[1], env, nz, depth + 1).join(self._eval_iv(e.args[2], env, nz, depth + 1))
    return SIGNED_TOP

  def _is_nonzero(self, e: ir.Expr, env: dict[int, SignedInterval], nz: set[int]) -> bool:
    iv = self._eval_iv(e, env, nz)
    if not iv.may_be_zero:
      return True
    if isinstance(e, ir.Var) and e.uid in nz:
      return True
    if isinstance(e, ir.Cast) and isinstance(e.arg.type, ScalarType) and e.arg.type.kind in "iu":
      if isinstance(e.type, ScalarType) and e.type.kind in "iu" and e.type.bits >= e.arg.type.bits:
        return self._is_nonzero(e.arg, env, nz)
    if isinstance(e, ir.Prim) and e.op == "mul" and len(e.args) == 2:
      return self._is_nonzero(e.args[0], env, nz) and self._is_nonzero(e.args[1], env, nz)
    return False

  def _narrow_positive_product(self, e: ir.Expr, env: dict[int, SignedInterval], nz: set[int], depth: int = 0) -> None:
    """When ``e > 0`` holds, soundly propagate positivity/non-zero facts into subexpressions:

    * ``a * b != 0 ==> a != 0 and b != 0`` (and ``>= 1`` if provably non-negative)
    * ``min(a, b) > 0 ==> a > 0 and b > 0``
    * ``(0 + x) > 0 ==> x > 0``
    * ``((b + c) - b) > 0 ==> c > 0`` (coalesced ParLoop sub-range guards)
    """
    if depth > 10:
      return
    if isinstance(e, ir.Var):
      cur = env.get(e.uid, SIGNED_TOP)
      if cur.is_nonneg:
        env[e.uid] = cur.meet(SignedInterval(1, None))
      nz.add(e.uid)
      rhs = self.defs.get(e.uid)
      if rhs is not None:
        self._narrow_positive_product(rhs, env, nz, depth + 1)
    elif isinstance(e, ir.Cast) and isinstance(e.arg.type, ScalarType) and e.arg.type.kind in "iu":
      self._narrow_positive_product(e.arg, env, nz, depth + 1)
    elif isinstance(e, ir.Prim) and len(e.args) == 2:
      a, b = e.args
      if e.op in ("mul", "min"):
        self._narrow_positive_product(a, env, nz, depth + 1)
        self._narrow_positive_product(b, env, nz, depth + 1)
      elif e.op == "max":
        a_iv = self._eval_iv(a, env, nz)
        b_iv = self._eval_iv(b, env, nz)
        if b_iv.hi is not None and b_iv.hi <= 0:
          self._narrow_positive_product(a, env, nz, depth + 1)
        elif a_iv.hi is not None and a_iv.hi <= 0:
          self._narrow_positive_product(b, env, nz, depth + 1)
      elif e.op == "add":
        if self._eval_iv(a, env, nz).exact == 0:
          self._narrow_positive_product(b, env, nz, depth + 1)
        elif self._eval_iv(b, env, nz).exact == 0:
          self._narrow_positive_product(a, env, nz, depth + 1)
      elif e.op == "floordiv":
        # ``ceil_div(x, B)`` written as ``(x + (B - 1)) // B > 0`` OR ``((x + B) - 1) // B > 0``
        # with ``B >= 1`` and ``x >= 0`` proves ``x >= 1`` (since at ``x = 0`` it equals ``(B - 1) // B == 0``).
        b_iv = self._eval_iv(b, env, nz)
        if b_iv.is_pos:
          a_r = self.defs.get(a.uid, a) if isinstance(a, ir.Var) else a
          # Form 1: ((x + B) - 1) // B
          if (
            isinstance(a_r, ir.Prim)
            and a_r.op == "sub"
            and len(a_r.args) == 2
            and self._eval_iv(a_r.args[1], env, nz).exact == 1
          ):
            inner = self.defs.get(a_r.args[0].uid, a_r.args[0]) if isinstance(a_r.args[0], ir.Var) else a_r.args[0]
            if isinstance(inner, ir.Prim) and inner.op == "add" and len(inner.args) == 2:
              x0, x1 = inner.args
              b_ex = b_iv.exact
              b_uid = b.uid if isinstance(b, ir.Var) else None
              if (
                (b_uid is not None and isinstance(x1, ir.Var) and x1.uid == b_uid)
                or (b_ex is not None and self._eval_iv(x1, env, nz).exact == b_ex)
              ) and self._eval_iv(x0, env, nz).is_nonneg:
                self._narrow_positive_product(x0, env, nz, depth + 1)
              elif (
                (b_uid is not None and isinstance(x0, ir.Var) and x0.uid == b_uid)
                or (b_ex is not None and self._eval_iv(x0, env, nz).exact == b_ex)
              ) and self._eval_iv(x1, env, nz).is_nonneg:
                self._narrow_positive_product(x1, env, nz, depth + 1)
          # Form 2: (x + c) // k with 0 <= c < k
          k_val = b_iv.exact
          if k_val is not None and isinstance(a_r, ir.Prim) and a_r.op == "add" and len(a_r.args) == 2:
            x0, x1 = a_r.args
            x0_ex = self._eval_iv(x0, env, nz).exact
            x1_ex = self._eval_iv(x1, env, nz).exact
            if x1_ex is not None and 0 <= x1_ex < k_val and self._eval_iv(x0, env, nz).is_nonneg:
              self._narrow_positive_product(x0, env, nz, depth + 1)
            elif x0_ex is not None and 0 <= x0_ex < k_val and self._eval_iv(x1, env, nz).is_nonneg:
              self._narrow_positive_product(x1, env, nz, depth + 1)
      elif e.op == "sub":
        b_iv = self._eval_iv(b, env, nz)
        if b_iv.exact == 0:
          self._narrow_positive_product(a, env, nz, depth + 1)
        else:
          # ``a - b > 0`` implies ``a >= b.lo + 1`` whenever ``b`` has a finite lower bound
          # (e.g. ``max(x - 1, 0) > 0 ==> x - 1 > 0 ==> x >= 2``).
          if isinstance(a, ir.Var) and b_iv.lo is not None:
            cur = env.get(a.uid, SIGNED_TOP)
            env[a.uid] = cur.meet(SignedInterval(b_iv.lo + 1, None))
            if b_iv.lo + 1 >= 1:
              nz.add(a.uid)
          # ``sub(min(stop, off_k), off_prev) > 0`` where ``off_k = off_prev + total_k``
          # implies ``min(stop, off_k) > off_prev``, hence ``off_k > off_prev``, hence ``total_k > 0``.
          a_resolved = self.defs.get(a.uid, a) if isinstance(a, ir.Var) else a
          cands = list(a_resolved.args) if isinstance(a_resolved, ir.Prim) and a_resolved.op == "min" else [a_resolved]
          b_uid = b.uid if isinstance(b, ir.Var) else None
          for cnd in cands:
            cnd_r = self.defs.get(cnd.uid, cnd) if isinstance(cnd, ir.Var) else cnd
            if isinstance(cnd_r, ir.Prim) and cnd_r.op == "add" and len(cnd_r.args) == 2:
              x0, x1 = cnd_r.args
              if b_uid is not None and isinstance(x0, ir.Var) and x0.uid == b_uid:
                self._narrow_positive_product(x1, env, nz, depth + 1)
              elif b_uid is not None and isinstance(x1, ir.Var) and x1.uid == b_uid:
                self._narrow_positive_product(x0, env, nz, depth + 1)

  def _narrow_cond(
    self,
    cond: ir.Expr,
    truth: bool,
    env: dict[int, SignedInterval],
    nz: set[int],
    _seen: frozenset[int] = frozenset(),
    depth: int = 0,
  ) -> None:
    if depth > 8:
      return
    if isinstance(cond, ir.Var):
      if cond.uid in _seen:
        return
      rhs = self.defs.get(cond.uid)
      if rhs is not None and rhs is not cond:
        self._narrow_cond(rhs, truth, env, nz, _seen | {cond.uid}, depth + 1)
      return
    if isinstance(cond, ir.Prim):
      op = cond.op
      if op == "not" and len(cond.args) == 1:
        self._narrow_cond(cond.args[0], not truth, env, nz, _seen, depth + 1)
        return
      if op == "and" and len(cond.args) == 2 and truth:
        self._narrow_cond(cond.args[0], True, env, nz, _seen, depth + 1)
        self._narrow_cond(cond.args[1], True, env, nz, _seen, depth + 1)
        return
      if op == "or" and len(cond.args) == 2 and not truth:
        self._narrow_cond(cond.args[0], False, env, nz, _seen, depth + 1)
        self._narrow_cond(cond.args[1], False, env, nz, _seen, depth + 1)
        return
      if op in ("eq", "ne", "lt", "le", "gt", "ge") and len(cond.args) == 2:
        flip = {"eq": "ne", "ne": "eq", "lt": "ge", "ge": "lt", "le": "gt", "gt": "le"}
        eff = op if truth else flip[op]
        a, b = cond.args
        a_iv = self._eval_iv(a, env, nz)
        b_iv = self._eval_iv(b, env, nz)
        # Check var vs const/expr
        if eff == "gt" and (b_iv.exact == 0 or b_iv.is_nonneg):
          self._narrow_positive_product(a, env, nz)
        elif eff == "lt" and (a_iv.exact == 0 or a_iv.is_nonneg):
          self._narrow_positive_product(b, env, nz)
        elif eff == "ge" and b_iv.is_pos:
          self._narrow_positive_product(a, env, nz)
        elif eff == "le" and a_iv.is_pos:
          self._narrow_positive_product(b, env, nz)
        if isinstance(a, ir.Var):
          cur = env.get(a.uid, SIGNED_TOP)
          if eff == "eq" and b_iv.exact is not None:
            env[a.uid] = cur.meet(SignedInterval(b_iv.exact, b_iv.exact))
            if b_iv.exact != 0:
              nz.add(a.uid)
          elif eff == "ne" and b_iv.exact == 0:
            nz.add(a.uid)
            if cur.is_nonneg:
              env[a.uid] = cur.meet(SignedInterval(1, None))
          elif eff == "ge" and b_iv.lo is not None:
            env[a.uid] = cur.meet(SignedInterval(b_iv.lo, None))
            if b_iv.lo >= 1:
              nz.add(a.uid)
          elif eff == "gt" and b_iv.lo is not None:
            env[a.uid] = cur.meet(SignedInterval(b_iv.lo + 1, None))
            if b_iv.lo >= 0:
              nz.add(a.uid)
          elif eff == "le" and b_iv.hi is not None:
            env[a.uid] = cur.meet(SignedInterval(None, b_iv.hi))
            if b_iv.hi <= -1:
              nz.add(a.uid)
          elif eff == "lt" and b_iv.hi is not None:
            env[a.uid] = cur.meet(SignedInterval(None, b_iv.hi - 1))
            if b_iv.hi <= 0:
              nz.add(a.uid)
        elif isinstance(b, ir.Var):
          swap = {"eq": "eq", "ne": "ne", "lt": "gt", "gt": "lt", "le": "ge", "ge": "le"}
          self._narrow_cond(ir.Prim(swap[eff], (b, a), cond.type), True, env, nz, _seen, depth + 1)

  def _scan_expr(
    self,
    e: ir.Expr,
    env: dict[int, SignedInterval],
    nz: set[int],
    *,
    in_guard: bool = False,
    loop_guarded_written: frozenset[int] = frozenset(),
    loop_written: frozenset[int] = frozenset(),
  ) -> None:
    if isinstance(e, ir.Load):
      self._scan_expr(
        e.index, env, nz, in_guard=in_guard, loop_guarded_written=loop_guarded_written, loop_written=loop_written
      )
      self._mark_read(e.buf, "load", loop_guarded_written=loop_guarded_written)
      return
    if isinstance(e, ir.RtCall):
      for a in e.args:
        self._scan_expr(
          a, env, nz, in_guard=in_guard, loop_guarded_written=loop_guarded_written, loop_written=loop_written
        )
      if not e.pure and e.name not in _RUNTIME_QUERY_RTCALLS:
        if e.name in _LIBRARY_RTCALLS:
          self.library_calls[e.name] += 1
        else:
          self.impure_calls[e.name] += 1
        # Library/impure RtCalls may write buffer arguments (e.g. gemm C, argsort out)
        for a in e.args:
          if isinstance(a, ir.Var) and isinstance(a.type, BufType):
            self._mark_write(a.uid)
      return
    if isinstance(e, ir.Cast):
      self._scan_expr(
        e.arg, env, nz, in_guard=in_guard, loop_guarded_written=loop_guarded_written, loop_written=loop_written
      )
      return
    if isinstance(e, ir.Prim):
      if e.op == "select" and len(e.args) == 3:
        self._scan_expr(
          e.args[0], env, nz, in_guard=in_guard, loop_guarded_written=loop_guarded_written, loop_written=loop_written
        )
        sel_lgw = loop_guarded_written | loop_written
        t_env, t_nz = dict(env), set(nz)
        self._narrow_cond(e.args[0], True, t_env, t_nz)
        self._scan_expr(e.args[1], t_env, t_nz, in_guard=True, loop_guarded_written=sel_lgw, loop_written=loop_written)
        f_env, f_nz = dict(env), set(nz)
        self._narrow_cond(e.args[0], False, f_env, f_nz)
        self._scan_expr(e.args[2], f_env, f_nz, in_guard=True, loop_guarded_written=sel_lgw, loop_written=loop_written)
        return
      if e.op in ("and", "or") and len(e.args) == 2:
        self._scan_expr(
          e.args[0], env, nz, in_guard=in_guard, loop_guarded_written=loop_guarded_written, loop_written=loop_written
        )
        b_env, b_nz = dict(env), set(nz)
        self._narrow_cond(e.args[0], e.op == "and", b_env, b_nz)
        self._scan_expr(
          e.args[1],
          b_env,
          b_nz,
          in_guard=True,
          loop_guarded_written=loop_guarded_written | loop_written,
          loop_written=loop_written,
        )
        return
      for a in e.args:
        self._scan_expr(
          a, env, nz, in_guard=in_guard, loop_guarded_written=loop_guarded_written, loop_written=loop_written
        )
      if (
        e.op in ("div", "floordiv", "mod", "fmod")
        and len(e.args) == 2
        and isinstance(e.type, ScalarType)
        and e.type.kind in "iu"
        and not in_guard
      ):
        if not self._is_nonzero(e.args[1], env, nz):
          self.unguarded_zero_divs += 1
          denom = e.args[1]
          while (
            isinstance(denom, ir.Cast)
            and isinstance(denom.arg.type, ScalarType)
            and denom.arg.type.kind in "iub"
            and isinstance(denom.type, ScalarType)
            and denom.type.bits >= denom.arg.type.bits
          ):
            denom = denom.arg
          if isinstance(denom, ir.Var):
            dkey = f"var:{denom.name.rsplit('_', 1)[0]}"
          elif isinstance(denom, ir.Load):
            dkey = f"load:{denom.buf.name.rsplit('_', 1)[0]}"
          else:
            dkey = ir.fmt_expr(denom)
          self.unguarded_zero_divisors.add(dkey)

  def _walk_block(
    self,
    block: list[ir.Stmt],
    env: dict[int, SignedInterval],
    nz: set[int],
    *,
    loop_written: frozenset[int] = frozenset(),
    in_if: bool = False,
  ) -> None:
    lgw = loop_written if in_if else frozenset()
    for s in block:
      if isinstance(s, (ir.Comment, ir.ReleaseScope, ir.Release, ir.Incref, ir.Break, ir.Continue)):
        continue
      if isinstance(s, ir.Alloc):
        self._scan_expr(s.count, env, nz, loop_guarded_written=lgw)
        self.parent[s.var.uid] = s.var.uid
        self.buf_state[s.var.uid] = BufState.ZEROED if s.zero else BufState.UNINIT
        if self._eval_iv(s.count, env, nz).exact == 0:
          self.zero_len_bufs.add(s.var.uid)
      elif isinstance(s, ir.Assign):
        if isinstance(s.var.type, BufType):
          if isinstance(s.value, ir.Var) and isinstance(s.value.type, BufType):
            self._alias(s.var.uid, s.value.uid)
          else:
            self.parent[s.var.uid] = s.var.uid
            self.buf_state[s.var.uid] = BufState.EXTERNAL
        else:
          self._scan_expr(s.value, env, nz, loop_guarded_written=lgw, loop_written=loop_written)
          iv = self._eval_iv(s.value, env, nz)
          env[s.var.uid] = iv
          self.defs[s.var.uid] = s.value
          if self._is_nonzero(s.value, env, nz):
            nz.add(s.var.uid)
          else:
            nz.discard(s.var.uid)
      elif isinstance(s, ir.Store):
        self._scan_expr(s.index, env, nz, loop_guarded_written=lgw, loop_written=loop_written)
        self._scan_expr(s.value, env, nz, loop_guarded_written=lgw, loop_written=loop_written)
        if s.atomic is not None or s.atomic_fold is not None:
          self._mark_read(s.buf, "atomic_store")
        self._mark_write(s.buf.uid)
      elif isinstance(s, ir.Check):
        self._scan_expr(s.cond, env, nz, loop_guarded_written=lgw)
        for a in s.args:
          self._scan_expr(a, env, nz, loop_guarded_written=lgw)
        self.check_exc_types.add(s.err.exc)
        self._narrow_cond(s.cond, True, env, nz)
      elif isinstance(s, ir.If):
        self._scan_expr(s.cond, env, nz, loop_guarded_written=lgw)
        if isinstance(s.cond, ir.Const) and isinstance(s.cond.value, bool):
          live_blk = s.then if s.cond.value else s.orelse
          self._walk_block(live_blk, env, nz, loop_written=loop_written, in_if=in_if)
          continue
        pre_uninit = self.uninit_reads
        t_env, t_nz = dict(env), set(nz)
        self._narrow_cond(s.cond, True, t_env, t_nz)
        self.uninit_reads = []
        self._walk_block(s.then, t_env, t_nz, loop_written=loop_written, in_if=True)
        then_uninit = self.uninit_reads
        e_env, e_nz = dict(env), set(nz)
        self._narrow_cond(s.cond, False, e_env, e_nz)
        self.uninit_reads = []
        self._walk_block(s.orelse, e_env, e_nz, loop_written=loop_written, in_if=True)
        else_uninit = self.uninit_reads
        # Path-wise max across mutually exclusive branches (prevents doubling pre-existing
        # np.empty reads when a pass clones a body into fast/slow branches).
        self.uninit_reads = pre_uninit
        if then_uninit or else_uninit:
          t_by_k: dict[str, list[tuple[str, str]]] = {}
          e_by_k: dict[str, list[tuple[str, str]]] = {}
          for item in then_uninit:
            t_by_k.setdefault(item[1], []).append(item)
          for item in else_uninit:
            e_by_k.setdefault(item[1], []).append(item)
          for kind in sorted(set(t_by_k) | set(e_by_k)):
            tl = t_by_k.get(kind, [])
            el = e_by_k.get(kind, [])
            self.uninit_reads.extend(tl if len(tl) >= len(el) else el)
        # If the then-branch unconditionally breaks or raises (Check(False)), narrow ``not cond``!
        then_terminates = bool(s.then) and (
          isinstance(s.then[-1], ir.Break)
          or any(isinstance(t, ir.Check) and isinstance(t.cond, ir.Const) and t.cond.value is False for t in s.then)
        )
        if then_terminates and not s.orelse:
          self._narrow_cond(s.cond, False, env, nz)
        else:
          for u in set(t_env) & set(e_env):
            env[u] = t_env[u].join(e_env[u])
          nz.intersection_update(t_nz & e_nz)
      elif isinstance(s, ir.ForRange):
        self._scan_expr(s.start, env, nz, loop_guarded_written=lgw)
        self._scan_expr(s.stop, env, nz, loop_guarded_written=lgw)
        self._scan_expr(s.step, env, nz, loop_guarded_written=lgw)
        b_env, b_nz = dict(env), set(nz)
        st_iv = self._eval_iv(s.start, env, nz)
        sp_iv = self._eval_iv(s.stop, env, nz)
        step_iv = self._eval_iv(s.step, env, nz)
        if step_iv.is_pos:
          b_env[s.var.uid] = SignedInterval(st_iv.lo, None if sp_iv.hi is None else sp_iv.hi - 1)
          if st_iv.is_nonneg:
            self._narrow_positive_product(s.stop, b_env, b_nz)
        elif step_iv.is_neg:
          b_env[s.var.uid] = SignedInterval(None if sp_iv.lo is None else sp_iv.lo + 1, st_iv.hi)
        else:
          b_env[s.var.uid] = SIGNED_TOP
        reassigned = {t.var.uid for t in ir.walk_stmts(s.body) if isinstance(t, ir.Assign)}
        for u in reassigned:
          b_env.pop(u, None)
          b_nz.discard(u)
        plain_writes = frozenset(
          self._root(t.buf.uid)
          for t in ir.walk_stmts(s.body)
          if isinstance(t, ir.Store) and t.atomic is None and t.atomic_fold is None
        )
        self._walk_block(s.body, b_env, b_nz, loop_written=loop_written | plain_writes, in_if=in_if)
        for u in reassigned:
          env.pop(u, None)
          nz.discard(u)
      elif isinstance(s, ir.While):
        reassigned = {t.var.uid for t in ir.walk_stmts(s.body) if isinstance(t, ir.Assign)}
        # Entry-guard theorem: if the first statement is ``if (v >= stop) break;`` (or ``v > stop``)
        # where ``stop`` is loop-invariant and ``v`` has pre-loop interval ``>= 0``, then reaching
        # any statement past the break on ANY iteration implies iteration 0 did not break, so
        # ``pre_env[v] < stop`` (hence ``stop >= 1``) holds as a sound loop invariant!
        w_env = dict(env)
        w_nz = set(nz)
        if (
          s.body
          and isinstance(s.body[0], ir.If)
          and s.body[0].then
          and isinstance(s.body[0].then[-1], ir.Break)
          and not s.body[0].orelse
        ):
          bcond = s.body[0].cond
          if isinstance(bcond, ir.Prim) and bcond.op in ("ge", "gt") and len(bcond.args) == 2:
            lhs, rhs = bcond.args
            rhs_inv = not any(isinstance(x, ir.Var) and x.uid in reassigned for x in ir.walk_expr(rhs))
            if rhs_inv and self._eval_iv(lhs, env, nz).is_nonneg:
              self._narrow_positive_product(rhs, w_env, w_nz)
        for u in reassigned:
          env.pop(u, None)
          nz.discard(u)
          w_env.pop(u, None)
          w_nz.discard(u)
        plain_writes = frozenset(
          self._root(t.buf.uid)
          for t in ir.walk_stmts(s.body)
          if isinstance(t, ir.Store) and t.atomic is None and t.atomic_fold is None
        )
        self._walk_block(s.body, w_env, w_nz, loop_written=loop_written | plain_writes, in_if=in_if)
      elif isinstance(s, ir.ParLoop):
        self._scan_expr(s.total, env, nz, loop_guarded_written=lgw)
        self._scan_expr(s.nchunks, env, nz, loop_guarded_written=lgw)
        if s.work is not None:
          self._scan_expr(s.work, env, nz, loop_guarded_written=lgw)
        if s.monoidal_tile is not None:
          for ob in s.monoidal_tile.out_bufs.values():
            self._mark_write(ob.uid)
        b_env, b_nz = dict(env), set(nz)
        self._narrow_positive_product(s.total, b_env, b_nz)
        self._narrow_positive_product(s.nchunks, b_env, b_nz)
        b_env[s.chunk.uid] = SignedInterval(0, None)
        b_env[s.start.uid] = SignedInterval(0, None)
        b_env[s.stop.uid] = SignedInterval(0, None)
        self._walk_block(s.body, b_env, b_nz, loop_written=loop_written, in_if=in_if)
      elif isinstance(s, ir.IndexMap):
        if s.ordered and s.parallel:
          self.ordered_violations.append("IndexMap(ordered=True, parallel=True)")
        b_env, b_nz = dict(env), set(nz)
        for d, iv in zip(s.shape, s.index):
          self._scan_expr(d, env, nz, loop_guarded_written=lgw)
          self._narrow_positive_product(d, b_env, b_nz)
          d_iv = self._eval_iv(d, b_env, b_nz)
          b_env[iv.uid] = SignedInterval(0, None if d_iv.hi is None else d_iv.hi - 1)
        self._walk_block(s.body, b_env, b_nz, loop_written=loop_written, in_if=in_if)
      elif isinstance(s, ir.IndexReduce):
        b_env, b_nz = dict(env), set(nz)
        for d, iv in zip(s.shape, s.index):
          self._scan_expr(d, env, nz, loop_guarded_written=lgw)
          self._narrow_positive_product(d, b_env, b_nz)
          d_iv = self._eval_iv(d, b_env, b_nz)
          b_env[iv.uid] = SignedInterval(0, None if d_iv.hi is None else d_iv.hi - 1)
        self._walk_block(s.pre, b_env, b_nz, loop_written=loop_written, in_if=in_if)
        if s.where is not None:
          self._scan_expr(s.where, b_env, b_nz, loop_guarded_written=lgw)
          self._narrow_cond(s.where, True, b_env, b_nz)
        self._walk_block(s.body, b_env, b_nz, loop_written=loop_written, in_if=in_if)
        for f in s.folds:
          if f.init is not None:
            self._scan_expr(f.init, env, nz, loop_guarded_written=lgw)
          self._scan_expr(f.value, b_env, b_nz, loop_guarded_written=lgw)
          if f.empty is not None:
            self.check_exc_types.add(f.empty.exc)
          for cy in f.carries:
            if cy.init is not None:
              self._scan_expr(cy.init, env, nz, loop_guarded_written=lgw)
            self._scan_expr(cy.value, b_env, b_nz, loop_guarded_written=lgw)
      elif isinstance(s, ir.IndexScatter):
        if s.parallel and any(u.op == "assign" or not (u.associative and u.commutative) for u in s.updates):
          self.ordered_violations.append("IndexScatter(parallel=True) with assign/non-assoc-comm update")
        b_env, b_nz = dict(env), set(nz)
        for d, iv in zip(s.shape, s.index):
          self._scan_expr(d, env, nz)
          self._narrow_positive_product(d, b_env, b_nz)
          d_iv = self._eval_iv(d, b_env, b_nz)
          b_env[iv.uid] = SignedInterval(0, None if d_iv.hi is None else d_iv.hi - 1)
        self._walk_block(s.body, b_env, b_nz)
        if s.where is not None:
          self._scan_expr(s.where, b_env, b_nz)
        self._scan_expr(s.dest_size, env, nz)
        self._scan_expr(s.target, b_env, b_nz)
        for u in s.updates:
          if u.target is not None:
            self._scan_expr(u.target, b_env, b_nz)
          self._scan_expr(u.value, b_env, b_nz)
          if u.op != "assign":
            self._mark_read(u.buf, f"scatter_{u.op}")
          self._mark_write(u.buf.uid)
      elif isinstance(s, (ir.IndexScan, ir.IndexFilter, ir.IndexExpand, ir.IndexWavefront, ir.IndexTile)):
        if isinstance(s, ir.IndexTile) and s.monoidal_tile is not None:
          for ob in s.monoidal_tile.out_bufs.values():
            self._mark_write(ob.uid)
        shape_exprs = getattr(s, "shape", ())
        tile_exprs = tuple(d for d in getattr(s, "tile_shape", ()) if d is not None)
        outer_expr_ids = {id(e) for e in (*shape_exprs, *tile_exprs)}
        for e in (*shape_exprs, *tile_exprs):
          self._scan_expr(e, env, nz)
        b_env, b_nz = dict(env), set(nz)
        for d in shape_exprs:
          self._narrow_positive_product(d, b_env, b_nz)
        raw_idx = getattr(s, "index", ())
        idx_vars = raw_idx if isinstance(raw_idx, tuple) else ((raw_idx,) if isinstance(raw_idx, ir.Var) else ())
        for iv in idx_vars:
          b_env[iv.uid] = SignedInterval(0, None)
        for iv in getattr(s, "origin", ()):
          b_env[iv.uid] = SignedInterval(0, None)
        for iv in getattr(s, "extent", ()):
          b_env[iv.uid] = SignedInterval(1, None)
          b_nz.add(iv.uid)
        for e in ir.stmt_exprs(s):
          if id(e) not in outer_expr_ids:
            self._scan_expr(e, b_env, b_nz)
        for b in ir.sub_blocks(s):
          self._walk_block(b, dict(b_env), set(b_nz))
        for attr in ("out", "offsets_out"):
          ob = getattr(s, attr, None)
          if isinstance(ob, ir.Var) and isinstance(ob.type, BufType):
            self._mark_write(ob.uid)
        for ob in getattr(s, "outs", ()):
          if isinstance(ob, ir.Var) and isinstance(ob.type, BufType):
            self._mark_write(ob.uid)
      elif isinstance(s, ir.CallSub):
        for a in s.args:
          self._scan_expr(a, env, nz)
          if isinstance(a, ir.Var) and isinstance(a.type, BufType):
            self._mark_write(a.uid)
        if 0 <= s.sub_idx < len(self.fn.subfunctions):
          sub_state = self._sub_cache.get(s.sub_idx)
          if sub_state is None:
            sub_state = abstract_interpret_ir(self.fn.subfunctions[s.sub_idx])
            self._sub_cache[s.sub_idx] = sub_state
          for name, cnt in sub_state.impure_calls:
            self.impure_calls[name] += cnt
          for name, cnt in sub_state.library_calls:
            self.library_calls[name] += cnt
          self.check_exc_types.update(sub_state.check_exc_types)
        for ov in s.outs:
          if isinstance(ov.type, BufType):
            self.parent[ov.uid] = ov.uid
            self.buf_state[ov.uid] = BufState.WRITTEN

  def _apply_committed_dim_guard(self, uid: int) -> None:
    """Seed interval/non-zero bounds from runtime-committed ``fn.dim_guards``."""
    entry = self.fn.dim_facts.get(uid)
    if entry is None:
      return
    if len(entry) == 2:
      info, guards = entry
      guard_set = frozenset(guards)
    else:
      info = entry[2]
      guard_set = frozenset({entry})
    if guard_set <= self.fn.dim_guards:
      cur = self.intervals.get(uid, SIGNED_TOP)
      bound = SignedInterval(info.lo, info.hi)
      self.intervals[uid] = cur.meet(bound)
      if info.lo is not None and info.lo >= 1:
        self.nonzero.add(uid)

  def run(self) -> IRAbstractState:
    param_sig: list[tuple[str, bool]] = []
    for p in self.fn.params:
      if isinstance(p, ir.ArrayParam):
        self.parent[p.buf.uid] = p.buf.uid
        self.buf_state[p.buf.uid] = BufState.EXTERNAL
        self.param_bufs.add(p.buf.uid)
        for d in p.shape:
          self.intervals[d.uid] = SignedInterval(0, None)
          self._apply_committed_dim_guard(d.uid)
        param_sig.append((f"array[{p.buf.type.elt.name},{len(p.shape)}d]", bool(p.writes)))
      else:
        if isinstance(p.type, BufType):
          self.parent[p.uid] = p.uid
          self.buf_state[p.uid] = BufState.EXTERNAL
          self.param_bufs.add(p.uid)
          param_sig.append((f"buf[{p.type.elt.name}]", False))
        else:
          if isinstance(p.type, ScalarType) and p.type.kind == "u":
            self.intervals[p.uid] = SignedInterval(0, (1 << p.type.bits) - 1)
          elif p.uid in self.fn.dim_samples:
            # Outlined subfunction dimension parameters carry array-shape extents (>= 0).
            self.intervals[p.uid] = SignedInterval(0, None)
          self._apply_committed_dim_guard(p.uid)
          param_sig.append((p.type.name, False))

    self._walk_block(self.fn.body, self.intervals, self.nonzero)

    result_sig: list[tuple[str, int]] = []
    written_results: set[int] = set()
    for ri, r in enumerate(self.fn.results):
      if isinstance(r, ir.ArrayResult):
        result_sig.append((r.elt.name, len(r.shape)))
        if isinstance(r.buf, ir.Var):
          root = self._root(r.buf.uid)
          st = self.buf_state.get(root, BufState.EXTERNAL)
          is_zero_shape = any(self._eval_iv(d, self.intervals, self.nonzero).exact == 0 for d in r.shape)
          if st != BufState.UNINIT or root in self.zero_len_bufs or is_zero_shape:
            written_results.add(ri)
        else:
          written_results.add(ri)
      elif isinstance(r.type, BufType):
        result_sig.append((f"buf[{r.type.elt.name}]", 1))
        if isinstance(r, ir.Var):
          root = self._root(r.uid)
          if self.buf_state.get(root, BufState.EXTERNAL) != BufState.UNINIT or root in self.zero_len_bufs:
            written_results.add(ri)
      else:
        result_sig.append((r.type.name, 0))
        written_results.add(ri)

    return IRAbstractState(
      param_sig=tuple(param_sig),
      result_sig=tuple(result_sig),
      written_results=frozenset(written_results),
      written_params=frozenset(self.written_params),
      uninit_reads=tuple(self.uninit_reads),
      impure_calls=tuple(sorted(self.impure_calls.items())),
      library_calls=tuple(sorted(self.library_calls.items())),
      check_exc_types=frozenset(self.check_exc_types),
      unguarded_zero_divs=self.unguarded_zero_divs,
      ordered_violations=tuple(self.ordered_violations),
      dim_guards=frozenset(self.fn.dim_guards),
      unguarded_zero_divisors=frozenset(self.unguarded_zero_divisors),
    )


def abstract_interpret_ir(fn: ir.Function) -> IRAbstractState:
  """Compute a sound lightweight abstract summary of ``fn``."""
  return _IRAbstractInterpreter(fn).run()


def check_ir_contract(
  contract: PassContract,
  before: IRAbstractState,
  after: IRAbstractState,
  fn: ir.Function,
) -> None:
  """Verify ``contract`` relationally between ``before`` and ``after`` abstract states."""
  violations: list[str] = []

  if contract.preserves_signature:
    if before.param_sig != after.param_sig:
      violations.append(f"signature params changed: {before.param_sig} -> {after.param_sig}")
    if before.result_sig != after.result_sig:
      violations.append(f"signature results changed: {before.result_sig} -> {after.result_sig}")

  if contract.preserves_result_writes:
    dropped_res = before.written_results - after.written_results
    if dropped_res:
      violations.append(f"result buffer(s) {sorted(dropped_res)} lost all writes/initialization (now UNINIT)")

  if contract.preserves_param_writes:
    dropped_pw = before.written_params - after.written_params
    if dropped_pw:
      violations.append(f"writable input param buffer(s) {sorted(dropped_pw)} silently lost writes")

  if contract.preserves_uninit_safety:
    before_kinds = Counter(k for _, k in before.uninit_reads)
    after_kinds = Counter(k for _, k in after.uninit_reads)
    extra_kinds = after_kinds - before_kinds
    if extra_kinds:
      sample = [item for item in after.uninit_reads if extra_kinds[item[1]] > 0]
      violations.append(f"introduced read/accumulation of uninitialized buffer(s): {sample[:4]}")

  if contract.preserves_impure_calls:
    if dict(before.impure_calls) != dict(after.impure_calls):
      violations.append(f"impure RtCall multiset changed: {before.impure_calls} -> {after.impure_calls}")
    if not contract.may_introduce_library_calls and dict(before.library_calls) != dict(after.library_calls):
      violations.append(
        f"library RtCall multiset changed unexpectedly: {before.library_calls} -> {after.library_calls}"
      )

  if contract.preserves_check_exc_types:
    dropped_exc = before.check_exc_types - after.check_exc_types
    if dropped_exc:
      violations.append(f"dropped Check exception class(es) without contract permission: {sorted(dropped_exc)}")

  if not contract.may_introduce_check_exc_types:
    added_exc = after.check_exc_types - before.check_exc_types
    if added_exc:
      violations.append(f"introduced new Check exception class(es): {sorted(added_exc)}")

  if contract.preserves_div_safety:
    new_divs = after.unguarded_zero_divisors - before.unguarded_zero_divisors
    if new_divs:
      violations.append(f"introduced unguarded potentially-zero integer div/mod divisor(s): {sorted(new_divs)[:4]}")

  if contract.preserves_ordered_ops and after.ordered_violations:
    violations.append(f"ordering/parallelism violation(s): {after.ordered_violations[:3]}")

  if before.dim_guards - after.dim_guards:
    violations.append(f"dropped committed dim_guards: {sorted(before.dim_guards - after.dim_guards)}")
  if not contract.may_mutate_dim_guards and after.dim_guards != before.dim_guards:
    violations.append(f"mutated dim_guards without contract permission: {sorted(after.dim_guards - before.dim_guards)}")

  if violations:
    detail = "; ".join(violations)
    raise InternalError(f"Pass contract violation in {fn.name} after {contract.name!r}: {detail}")


# ---------------------------------------------------------------------------
# 4. Lightweight Abstract Interpretation over ssa.Function
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SSAAbstractState:
  """Compact sound abstract summary of an :class:`~parakeet.ssa.ir.Function`."""

  result_sig: tuple[str, ...]
  impure_calls: tuple[tuple[str, int], ...]
  check_exc_types: frozenset[str]
  ordered_violations: tuple[str, ...]
  dim_guards: frozenset[tuple]


def abstract_interpret_ssa(fn: ssa.Function) -> SSAAbstractState:
  """Compute a sound lightweight abstract summary of an SSA function."""
  impure: Counter[str] = Counter()
  excs: set[str] = set()
  ord_viols: list[str] = []

  for st in ssa.walk_ssa_stmts(fn.body):
    if isinstance(st, ssa.Check):
      excs.add(st.err.exc)
    elif isinstance(st, ssa.Map) and st.ordered and st.parallel:
      ord_viols.append("ssa.Map(ordered=True, parallel=True)")
    elif isinstance(st, ssa.Scatter):
      if st.parallel and (
        st.ordered
        or (not st.injective and any(u.op == "assign" or not (u.associative and u.commutative) for u in st.updates))
      ):
        ord_viols.append("ssa.Scatter(parallel=True) with ordered/assign/non-assoc-comm update")
    elif isinstance(st, ssa.LegacyStmt):
      for sub in ir.walk_stmts([st.stmt]):
        if isinstance(sub, ir.Check):
          excs.add(sub.err.exc)
        for e in ir.stmt_exprs(sub):
          for x in ir.walk_expr(e):
            if isinstance(x, ir.RtCall) and not x.pure and x.name not in _LIBRARY_RTCALLS:
              impure[x.name] += 1
    for e in ssa.ssa_stmt_reads(st):
      for x in ssa.walk_ssa_expr(e):
        if isinstance(x, ir.RtCall) and not x.pure and x.name not in _LIBRARY_RTCALLS:
          impure[x.name] += 1

  res_sig: list[str] = []
  for r in fn.results:
    if isinstance(r, ssa.Val):
      if isinstance(r.ty, ssa.TensorType):
        res_sig.append(f"tensor[{r.ty.dtype.name},{len(r.ty.shape)}d]")
      else:
        res_sig.append(r.ty.name)
    elif isinstance(r, ir.ArrayResult):
      res_sig.append(f"array[{r.elt.name},{len(r.shape)}d]")
    else:
      res_sig.append(r.type.name)

  return SSAAbstractState(
    result_sig=tuple(res_sig),
    impure_calls=tuple(sorted(impure.items())),
    check_exc_types=frozenset(excs),
    ordered_violations=tuple(ord_viols),
    dim_guards=frozenset(fn.dim_guards),
  )


def check_ssa_contract(
  contract: PassContract,
  before: SSAAbstractState,
  after: SSAAbstractState,
  fn: ssa.Function,
) -> None:
  """Verify ``contract`` relationally between ``before`` and ``after`` SSA abstract states."""
  violations: list[str] = []

  if contract.preserves_signature and before.result_sig != after.result_sig:
    violations.append(f"SSA result signature changed: {before.result_sig} -> {after.result_sig}")

  if contract.preserves_impure_calls and dict(before.impure_calls) != dict(after.impure_calls):
    violations.append(f"SSA impure RtCall multiset changed: {before.impure_calls} -> {after.impure_calls}")

  if contract.preserves_check_exc_types:
    dropped = before.check_exc_types - after.check_exc_types
    if dropped:
      violations.append(f"SSA pass dropped Check exception class(es): {sorted(dropped)}")

  if not contract.may_introduce_check_exc_types:
    added = after.check_exc_types - before.check_exc_types
    if added:
      violations.append(f"SSA pass introduced new Check exception class(es): {sorted(added)}")

  if contract.preserves_ordered_ops and after.ordered_violations:
    violations.append(f"SSA ordering/parallelism violation(s): {after.ordered_violations[:3]}")

  if before.dim_guards - after.dim_guards:
    violations.append(f"SSA pass dropped committed dim_guards: {sorted(before.dim_guards - after.dim_guards)}")

  if violations:
    raise InternalError(f"SSA pass contract violation in {fn.name} after {contract.name!r}: {'; '.join(violations)}")


# ---------------------------------------------------------------------------
# 5. Offline Static Compiler Invariant Audits (zero runtime cost)
# ---------------------------------------------------------------------------


_ABSTRACT_IR_BASES = frozenset({"Expr", "Stmt", "ValueType", "Type"})


def _ir_class_valid_attrs(mod: Any) -> dict[str, frozenset[str]]:
  out: dict[str, frozenset[str]] = {}
  for name, obj in inspect.getmembers(mod, inspect.isclass):
    if obj.__module__ != mod.__name__ or name in _ABSTRACT_IR_BASES:
      continue
    is_ir_node = issubclass(obj, (ir.Expr, ir.Stmt, ssa.Stmt))
    try:
      flds = fields(obj)
      has_dc = True
    except TypeError:
      flds = ()
      has_dc = False
    if not (has_dc or is_ir_node):
      continue
    attrs = set(dir(obj)) | {f.name for f in flds}
    out[name] = frozenset(attrs)
  return out


def _extract_isinstance_narrowing(test: ast.expr, known_classes: dict[str, frozenset[str]]) -> dict[str, set[str]]:
  """Extract ``var_name -> {ClassName, ...}`` from ``isinstance(x, (ir.Cast, ...))`` conditions."""
  narrowed: dict[str, set[str]] = {}

  def _cls_names(node: ast.expr) -> set[str]:
    if isinstance(node, ast.Name) and node.id in known_classes:
      return {node.id}
    if isinstance(node, ast.Attribute) and node.attr in known_classes:
      # Never confuse Python ``ast.While`` / ``ast.If`` with ``ir.While`` / ``ir.If``.
      if isinstance(node.value, ast.Name) and node.value.id in ("ast", "pyast", "types", "np"):
        return set()
      return {node.attr}
    if isinstance(node, ast.Tuple):
      res: set[str] = set()
      for elt in node.elts:
        res |= _cls_names(elt)
      return res
    return set()

  def _visit(node: ast.expr) -> None:
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
      for v in node.values:
        _visit(v)
    elif (
      isinstance(node, ast.Call)
      and isinstance(node.func, ast.Name)
      and node.func.id == "isinstance"
      and len(node.args) == 2
      and isinstance(node.args[0], ast.Name)
    ):
      cnames = _cls_names(node.args[1])
      if cnames:
        narrowed.setdefault(node.args[0].id, set()).update(cnames)

  _visit(test)
  return narrowed


def audit_ir_attribute_accesses(root_dir: Path | None = None) -> list[str]:
  """Statically audit ``parakeet/transforms`` and ``parakeet/ssa`` for invalid IR node
  attribute accesses inside ``isinstance(x, ir.Node)`` blocks (e.g. ``Cast.value`` instead
  of ``Cast.arg``, ``If.else_`` instead of ``If.orelse``)."""
  pkg_root = root_dir or Path(__file__).resolve().parents[1]
  ir_attrs = _ir_class_valid_attrs(ir)
  ssa_attrs = _ir_class_valid_attrs(ssa)
  all_attrs: dict[str, frozenset[str]] = {}
  for name in set(ir_attrs) | set(ssa_attrs):
    # Union when both ir and ssa define a same-named class (e.g. If, ForRange, Check, Function)
    all_attrs[name] = ir_attrs.get(name, frozenset()) | ssa_attrs.get(name, frozenset())

  errors: list[str] = []
  for sub in ("transforms", "ssa", "frontend", "backends", "lib"):
    sub_dir = pkg_root / sub
    if not sub_dir.is_dir():
      continue
    for py_file in sorted(sub_dir.glob("*.py")):
      src = py_file.read_text(encoding="utf-8")
      if "isinstance" not in src and ":" not in src:
        continue
      tree = ast.parse(src, filename=str(py_file))

      def _check_block(stmts: list[ast.stmt], env: dict[str, set[str]], rel: str) -> None:
        for st in stmts:
          if isinstance(st, ast.If):
            narrow = _extract_isinstance_narrowing(st.test, all_attrs)
            then_env = {**env, **narrow}
            _check_expr_attrs(st.test, env, rel)
            _check_block(st.body, then_env, rel)
            _check_block(st.orelse, env, rel)
          elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Fresh local scope inside nested function definitions (with typed arg narrowing)
            fn_env: dict[str, set[str]] = {}
            for arg in st.args.args + st.args.kwonlyargs:
              if arg.annotation is not None:
                ann_name = (
                  arg.annotation.id
                  if isinstance(arg.annotation, ast.Name)
                  else (arg.annotation.attr if isinstance(arg.annotation, ast.Attribute) else None)
                )
                if ann_name and ann_name in all_attrs:
                  fn_env[arg.arg] = {ann_name}
            _check_block(st.body, fn_env, rel)
          elif isinstance(st, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
            _check_expr_attrs(st, env, rel, skip_body=True)
            _check_block(st.body, env, rel)
            orelse = getattr(st, "orelse", None)
            if orelse:
              _check_block(orelse, env, rel)
          elif isinstance(st, ast.Assign):
            _check_expr_attrs(st.value, env, rel)
            # Reassigning a narrowed variable clears its narrowed type
            for tgt in st.targets:
              if isinstance(tgt, ast.Name) and tgt.id in env:
                env = {k: v for k, v in env.items() if k != tgt.id}
          else:
            _check_expr_attrs(st, env, rel)

      def _check_expr_attrs(node: ast.AST, env: dict[str, set[str]], rel: str, *, skip_body: bool = False) -> None:
        # Handle inline ``isinstance(x, Cast) and x.arg`` narrowing inside BoolOp(And)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
          cur_env = dict(env)
          for val in node.values:
            _check_expr_attrs(val, cur_env, rel)
            cur_env.update(_extract_isinstance_narrowing(val, all_attrs))
          return
        if isinstance(node, ast.IfExp):
          _check_expr_attrs(node.test, env, rel)
          _check_expr_attrs(node.body, {**env, **_extract_isinstance_narrowing(node.test, all_attrs)}, rel)
          _check_expr_attrs(node.orelse, env, rel)
          return
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
          cnames = env.get(node.value.id)
          if cnames and not node.attr.startswith("_"):
            allowed = set().union(*(all_attrs[cn] for cn in cnames))
            if node.attr not in allowed:
              errors.append(f"{rel}:{node.lineno}: attribute .{node.attr!s} does not exist on {sorted(cnames)}")
          return
        for child in ast.iter_child_nodes(node):
          if skip_body and isinstance(child, ast.stmt):
            continue
          _check_expr_attrs(child, env, rel)

      rel_path = str(py_file.relative_to(pkg_root))
      _check_block(tree.body, {}, rel_path)
  return errors


def audit_dim_info_hygiene(root_dir: Path | None = None) -> list[str]:
  """Statically audit ``parakeet/transforms`` and ``parakeet/ssa`` for unsafe
  ``dim_info(...)[0].lo >= 0`` / ``.lo == 0`` checks that falsely treat ``DIM_TOP``
  (unknown signed integers) as non-negative."""
  pkg_root = root_dir or Path(__file__).resolve().parents[1]
  errors: list[str] = []
  for sub in ("transforms", "ssa"):
    sub_dir = pkg_root / sub
    if not sub_dir.is_dir():
      continue
    for py_file in sorted(sub_dir.glob("*.py")):
      src = py_file.read_text(encoding="utf-8")
      if "dim_info" not in src:
        continue
      tree = ast.parse(src, filename=str(py_file))
      rel = str(py_file.relative_to(pkg_root))
      # Track variables assigned from ``x, _ = *.dim_info(...)`` or ``x = *.dim_info(...)[0]``
      dim_info_vars: set[str] = set()
      for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
          val = node.value
          is_di_call = isinstance(val, ast.Call) and isinstance(val.func, ast.Attribute) and val.func.attr == "dim_info"
          is_di_sub = (
            isinstance(val, ast.Subscript)
            and isinstance(val.value, ast.Call)
            and isinstance(val.value.func, ast.Attribute)
            and val.value.func.attr == "dim_info"
          )
          if is_di_call and len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple) and node.targets[0].elts:
            first = node.targets[0].elts[0]
            if isinstance(first, ast.Name):
              dim_info_vars.add(first.id)
          elif is_di_sub and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            dim_info_vars.add(node.targets[0].id)
      for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
          op = node.ops[0]
          rhs = node.comparators[0]
          lhs = node.left
          if (
            isinstance(op, (ast.GtE, ast.Eq))
            and isinstance(rhs, ast.Constant)
            and rhs.value == 0
            and isinstance(lhs, ast.Attribute)
            and lhs.attr == "lo"
          ):
            is_direct_di = (
              isinstance(lhs.value, ast.Subscript)
              and isinstance(lhs.value.value, ast.Call)
              and isinstance(lhs.value.value.func, ast.Attribute)
              and lhs.value.value.func.attr == "dim_info"
            )
            is_var_di = isinstance(lhs.value, ast.Name) and lhs.value.id in dim_info_vars
            if is_direct_di or is_var_di:
              errors.append(
                f"{rel}:{node.lineno}: unsafe .lo >= 0 / == 0 check on dim_info() result "
                f"(DIM_TOP.lo == 0 for arbitrary signed ints; use facts.is_proven_nonneg() instead)"
              )
  return errors


def audit_pass_contract_coverage() -> list[str]:
  """Verify every pass in ``pipeline.PASSES`` and every SSA/post stage has a registered ``PassContract``."""
  from . import pipeline

  errors: list[str] = []
  for name, _ in pipeline.PASSES:
    if name not in IR_PASS_CONTRACTS:
      errors.append(f"pipeline.PASSES entry {name!r} is missing a PassContract in IR_PASS_CONTRACTS")
  for req in ("block outlining", "schedule", "elide dead zero allocs", "lowering"):
    if req not in ALL_PASS_CONTRACTS:
      errors.append(f"pipeline stage {req!r} is missing a PassContract in ALL_PASS_CONTRACTS")
  for req in ("lift_ssa_loops", "ssa_algebraic_simplify", "ssa_attach_schedules", "bufferize_ssa_to_ir"):
    if req not in SSA_PASS_CONTRACTS:
      errors.append(f"SSA stage {req!r} is missing a PassContract in SSA_PASS_CONTRACTS")
  return errors


def audit_device_hooks() -> list[str]:
  """Verify :class:`~parakeet.backends.device.DeviceHook` IDs are strictly negative and unique."""
  from ..backends.device import DeviceHook

  errors: list[str] = []
  seen: dict[int, str] = {}
  for member in DeviceHook:
    val = int(member.value)
    if val >= 0:
      errors.append(f"DeviceHook.{member.name} has non-negative ID {val}")
    if val in seen:
      errors.append(f"Duplicate DeviceHook ID {val}: {seen[val]} and {member.name}")
    seen[val] = member.name
  return errors


def audit_ir_visitor_completeness() -> list[str]:
  """Fast (<50 ms) reflection-driven synthetic probe suite verifying that every ``ir.Stmt``
  visitor (``stmt_exprs``, ``sub_blocks``, ``stmt_defs``, ``Cloner``, ``buffer_liveness``,
  ``_buf_read_in_stmt``, ``dead_code``, ``Loops.unravel``, and ``IndexFacts`` signed-vs-shape
  lattice) covers every expression, block, and buffer field without silent omissions."""
  import dataclasses

  from ..ndtypes import Bool as _Bool
  from ..ndtypes import Float32 as _F32
  from ..ndtypes import Int64 as _I64
  from ..shape_lattice import DimInfo
  from ..syntax import ops
  from ..syntax.clone import Cloner
  from .analysis import IndexFacts
  from .lowering import Loops
  from .simplify import _buf_read_in_stmt, buffer_liveness, dead_code

  errors: list[str] = []

  def _mk_probe(name: str) -> tuple[ir.Var, ir.Load]:
    buf = ir.Var(name, BufType(_F32))
    return buf, ir.Load(buf, ops.ZERO)

  def _expr_has_uid(exprs, uid: int) -> bool:
    return any(isinstance(x, ir.Var) and x.uid == uid for e in exprs for x in ir.walk_expr(e))

  def _stmt_all_exprs(stmt: ir.Stmt) -> list[ir.Expr]:
    out: list[ir.Expr] = []
    for sub in ir.walk_stmts([stmt]):
      out.extend(ir.stmt_exprs(sub))
    return out

  def _check_probe(label: str, stmt: ir.Stmt, probe_buf: ir.Var, *, check_liveness: bool = True) -> None:
    all_e = _stmt_all_exprs(stmt)
    if not _expr_has_uid(all_e, probe_buf.uid):
      errors.append(f"ir.walk_stmts/stmt_exprs missed probe buffer in {label}")
    # Verify Cloner substitutes every reference to probe_buf
    repl_buf = ir.Var(f"{probe_buf.name}_cloned", probe_buf.type)
    cloned = Cloner({probe_buf.uid: repl_buf}).stmt(stmt)
    cloned_e = _stmt_all_exprs(cloned)
    if _expr_has_uid(cloned_e, probe_buf.uid):
      errors.append(f"Cloner left stale Var reference in {label}")
    if not _expr_has_uid(cloned_e, repl_buf.uid):
      errors.append(f"Cloner dropped substituted Var in {label}")
    if check_liveness:
      sc = ir.Scope("fn")
      fn = ir.Function("probe", [], [stmt, ir.ReleaseScope(sc)], [ops.ZERO], sc)
      _, read_bufs, _ = buffer_liveness(fn)
      if probe_buf.uid not in read_bufs:
        errors.append(f"simplify.buffer_liveness missed read buffer in {label}")
      if not _buf_read_in_stmt(stmt, probe_buf.uid):
        errors.append(f"simplify._buf_read_in_stmt missed read buffer in {label}")

  # 1. Verify every ir.Stmt concrete dataclass is explicitly known to the probe registry.
  known_stmts = {
    "Alloc",
    "Assign",
    "Break",
    "CallSub",
    "Check",
    "Comment",
    "Continue",
    "ForRange",
    "If",
    "Incref",
    "IndexExpand",
    "IndexFilter",
    "IndexMap",
    "IndexReduce",
    "IndexScan",
    "IndexScatter",
    "IndexTile",
    "IndexWavefront",
    "ParLoop",
    "Release",
    "ReleaseScope",
    "Store",
    "While",
  }
  actual_stmts = {
    name
    for name, obj in vars(ir).items()
    if isinstance(obj, type) and issubclass(obj, ir.Stmt) and obj is not ir.Stmt and dataclasses.is_dataclass(obj)
  }
  unknown = sorted(actual_stmts - known_stmts)
  if unknown:
    errors.append(f"New ir.Stmt subclass(es) {unknown} missing from audit_ir_visitor_completeness() probes")

  # 2. Store with atomic_fold (combine block, combined expr, carry combined)
  dst_s = ir.Var("dst_s", BufType(_F32))
  p_comb_b, ld_comb_b = _mk_probe("p_af_combine")
  p_comb_e, ld_comb_e = _mk_probe("p_af_combined")
  t_af = ir.Var("t_af", _F32)
  af = ir.Fold(
    ir.Var("af_r", _F32),
    ops.const(1.0, _F32),
    ir.Var("af_a", _F32),
    ir.Var("af_b", _F32),
    [ir.Assign(t_af, ld_comb_b)],
    ops.prim("add", (t_af, ld_comb_e), _F32),
    ops.const(0.0, _F32),
  )
  st_af = ir.Store(dst_s, ops.ZERO, ops.const(1.0, _F32), atomic="fold", atomic_fold=af)
  _check_probe("Store.atomic_fold.combine", st_af, p_comb_b)
  _check_probe("Store.atomic_fold.combined", st_af, p_comb_e)
  if af.a not in ir.stmt_defs(st_af) or af.b not in ir.stmt_defs(st_af):
    errors.append("ir.stmt_defs(Store) missed atomic_fold.a / atomic_fold.b")

  # 3. ParLoop.work expression
  p_work, ld_work = _mk_probe("p_pl_work")
  pl = ir.ParLoop(
    ops.ONE,
    ops.ONE,
    ir.Var("ch", _I64),
    ir.Var("s0", _I64),
    ir.Var("s1", _I64),
    [],
    ir.Scope("par"),
    work=ops.cast(ld_work, _I64),
  )
  _check_probe("ParLoop.work", pl, p_work)

  # 4. IndexScatter with coupled fold + fold_carry + fold.combine + fold.combined + carry.combined + where
  sc_fn = ir.Scope("fn")
  sc_s = ir.Scope("sc", sc_fn)
  b0 = ir.Var("sc_b0", BufType(_F32))
  b1 = ir.Var("sc_b1", BufType(_F32))
  p_sc_cb, ld_sc_cb = _mk_probe("p_sc_combine")
  p_sc_ce, ld_sc_ce = _mk_probe("p_sc_combined")
  p_sc_cy, ld_sc_cy = _mk_probe("p_sc_carry_comb")
  p_sc_w, ld_sc_w = _mk_probe("p_sc_where")
  p_sc_utgt, ld_sc_utgt = _mk_probe("p_sc_upd_target")
  t_sc = ir.Var("t_sc", _F32)
  cy_f = ir.Carry(
    ir.Var("cy_r", _F32),
    ops.const(1.0, _F32),
    ir.Var("cy_a", _F32),
    ir.Var("cy_b", _F32),
    ops.prim("add", (ir.Var("cy_a2", _F32), ld_sc_cy), _F32),
    ops.const(10.0, _F32),
  )
  f_sc = ir.Fold(
    ir.Var("f_r", _F32),
    ops.const(1.0, _F32),
    ir.Var("f_a", _F32),
    ir.Var("f_b", _F32),
    [ir.Assign(t_sc, ld_sc_cb)],
    ops.prim("add", (t_sc, ld_sc_ce), _F32),
    ops.const(0.0, _F32),
    carries=[cy_f],
  )
  sct = ir.IndexScatter(
    (ops.ONE,),
    (ir.Var("si", _I64),),
    [ir.ReleaseScope(sc_s)],
    ops.ONE,
    ops.ZERO,
    [
      ir.ScatterUpdate(b0, ops.const(1.0, _F32), "fold", fold=f_sc, associative=False, commutative=False),
      ir.ScatterUpdate(
        b1,
        ops.const(2.0, _F32),
        "fold_carry",
        associative=False,
        commutative=False,
        target=ops.cast(ld_sc_utgt, _I64),
      ),
    ],
    sc_s,
    where=ops.cmp("gt", ld_sc_w, ops.const(0.0, _F32)),
  )
  _check_probe("IndexScatter.fold.combine", sct, p_sc_cb)
  _check_probe("IndexScatter.fold.combined", sct, p_sc_ce)
  _check_probe("IndexScatter.fold.carries.combined", sct, p_sc_cy)
  _check_probe("IndexScatter.where", sct, p_sc_w)
  _check_probe("IndexScatter.updates.target", sct, p_sc_utgt)

  # Coupled carry buffer b1 must NOT have its initializer dropped by dead_code when b0 is live!
  sc_fn.owned.extend([b0, b1])
  init_m_sc = ir.Scope("map", sc_fn)
  init_i = ir.Var("ii", _I64)
  init_map = ir.IndexMap(
    (ops.ONE,), (init_i,), [ir.Store(b1, init_i, ops.const(10.0, _F32)), ir.ReleaseScope(init_m_sc)], init_m_sc
  )
  fn_coupled = ir.Function(
    "probe_coupled_scatter",
    [],
    [ir.Alloc(b0, ops.ONE, zero=True), ir.Alloc(b1, ops.ONE, zero=False), init_map, sct, ir.ReleaseScope(sc_fn)],
    [ir.ArrayResult(b0, ops.ZERO, (ops.ONE,), (ops.ONE,), _F32)],
    sc_fn,
  )
  dead_code(fn_coupled, None)
  if not any(isinstance(st, ir.IndexMap) for st in fn_coupled.body):
    errors.append("simplify.dead_code dropped initializer of live coupled IndexScatter carry buffer")

  # 5. IndexReduce (pre, where, fold.combine, fold.combined, carry.combined)
  p_r_pre, ld_r_pre = _mk_probe("p_red_pre")
  p_r_wh, ld_r_wh = _mk_probe("p_red_where")
  p_r_cb, ld_r_cb = _mk_probe("p_red_comb")
  sc_r = ir.Scope("red")
  t_rp = ir.Var("t_rp", _F32)
  f_r = ir.Fold(
    ir.Var("rr", _F32),
    t_rp,
    ir.Var("ra", _F32),
    ir.Var("rb", _F32),
    [],
    ops.prim("add", (ir.Var("ra2", _F32), ld_r_cb), _F32),
    ops.const(0.0, _F32),
  )
  red = ir.IndexReduce(
    (ops.ONE,),
    (ir.Var("ri", _I64),),
    [ir.ReleaseScope(sc_r)],
    [f_r],
    sc_r,
    sc_r,
    pre=[ir.Assign(t_rp, ld_r_pre)],
    where=ops.cmp("gt", ld_r_wh, ops.const(0.0, _F32)),
  )
  _check_probe("IndexReduce.pre", red, p_r_pre)
  _check_probe("IndexReduce.where", red, p_r_wh)
  _check_probe("IndexReduce.fold.combined", red, p_r_cb)

  # 6. IndexScan (body, fold.combine, emit)
  p_sn_e, ld_sn_e = _mk_probe("p_scan_emit")
  sc_sn = ir.Scope("scan")
  dst_sn = ir.Var("dst_sn", BufType(_F32))
  sn = ir.IndexScan(
    ops.ONE,
    ir.Var("sni", _I64),
    [],
    ir.Fold(
      ir.Var("snr", _F32),
      ops.const(1.0, _F32),
      ir.Var("sna", _F32),
      ir.Var("snb", _F32),
      [],
      ops.const(1.0, _F32),
      ops.const(0.0, _F32),
    ),
    [ir.Store(dst_sn, ops.ZERO, ld_sn_e)],
    sc_sn,
  )
  _check_probe("IndexScan.emit", sn, p_sn_e)

  # 7. IndexWavefront (boundaries, initial, next_vals, band)
  p_wf_b, ld_wf_b = _mk_probe("p_wf_bound")
  p_wf_n, ld_wf_n = _mk_probe("p_wf_next")
  sc_wf = ir.Scope("wf")
  wf = ir.IndexWavefront(
    (ops.ONE,),
    (ir.Var("wfc", _I64),),
    ((-1,),),
    ((ir.Var("wfp", _F32),),),
    ((ld_wf_b,),),
    (ops.const(0.0, _F32),),
    [],
    (ld_wf_n,),
    (ir.Var("wfr", _F32),),
    sc_wf,
    (1,),
  )
  _check_probe("IndexWavefront.boundaries", wf, p_wf_b)
  _check_probe("IndexWavefront.next_vals", wf, p_wf_n)

  # 8. IndexTile (TileStage.value + body)
  p_tl_v, ld_tl_v = _mk_probe("p_tile_stage")
  sc_tl = ir.Scope("tile")
  st_tl = ir.TileStage(
    ir.Var("tsb", BufType(_F32)), (ops.ONE,), (ir.Var("tsi", _I64),), [], ld_tl_v, ir.Scope("stage", sc_tl)
  )
  tl = ir.IndexTile((ops.ONE,), (ops.ONE,), (ir.Var("to", _I64),), (ir.Var("te", _I64),), [st_tl], [], sc_tl)
  _check_probe("IndexTile.stages.value", tl, p_tl_v)

  # 9. Loops.unravel(ZERO, shape) must emit zero divisions
  m_v, n_v, k_v = ir.Var("m_u", _I64), ir.Var("n_u", _I64), ir.Var("k_u", _I64)
  u_blk: list[ir.Stmt] = []
  u_coords = Loops(u_blk, {}, ir.Scope("fn")).unravel(ops.ZERO, (m_v, n_v, k_v))
  if u_blk or len(u_coords) != 3 or any(not (isinstance(c, ir.Const) and c.value == 0) for c in u_coords):
    errors.append(f"Loops.unravel(ZERO, shape) emitted unexpected stmts/coords: blk={u_blk} coords={u_coords}")

  # 10. Signed-vs-shape IndexFacts lattice soundness
  facts = IndexFacts()
  x_s = ir.Var("x_signed_probe", _I64)
  n_s = ir.Var("n_shape_probe", _I64)
  facts.dim_facts[n_s.uid] = (DimInfo(0, None, 1), frozenset())
  if facts.is_proven_nonneg(x_s) or facts.is_proven_positive(ops.iadd(x_s, ops.ONE)):
    errors.append("IndexFacts falsely proved arbitrary signed int nonneg/positive")
  if facts.dim_info(ops.isub(ops.const(2, _I64), ops.const(5, _I64)))[0].exact == 0:
    errors.append("IndexFacts.dim_info(2 - 5) folded to exact 0")
  facts.record_stmt(ir.Check(ops.cmp("ne", x_s, ops.ZERO), ir.ErrorInfo("ValueError", "nz"), ()))
  if facts.is_proven_nonneg(x_s) or facts.is_proven_positive(x_s):
    errors.append("IndexFacts.Check(signed_x != 0) falsely upgraded signed int to >= 1")
  if not facts.is_proven_nonneg(n_s):
    errors.append("IndexFacts failed to prove known shape dim nonneg")
  _ = _Bool

  return errors


def audit_compiler_invariants(root_dir: Path | None = None) -> list[str]:
  """Run all zero-runtime-cost static compiler invariant audits and return any violations."""
  return [
    *audit_pass_contract_coverage(),
    *audit_device_hooks(),
    *audit_dim_info_hygiene(root_dir),
    *audit_ir_attribute_accesses(root_dir),
    *audit_ir_visitor_completeness(),
  ]


__all__ = [
  "ALL_PASS_CONTRACTS",
  "IR_PASS_CONTRACTS",
  "POST_PASS_CONTRACTS",
  "SSA_PASS_CONTRACTS",
  "BufState",
  "IRAbstractState",
  "PassContract",
  "SSAAbstractState",
  "SignedInterval",
  "abstract_interpret_ir",
  "abstract_interpret_ssa",
  "audit_compiler_invariants",
  "audit_device_hooks",
  "audit_dim_info_hygiene",
  "audit_ir_attribute_accesses",
  "audit_ir_visitor_completeness",
  "audit_pass_contract_coverage",
  "check_ir_contract",
  "check_ssa_contract",
]
