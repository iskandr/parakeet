"""Zero-runtime-cost declarative pass contracts, lightweight abstract interpretation,
and static compiler invariant audits.

Production compilation and execution pay **zero overhead** when disabled (the default):
`pipeline.run` executes a single boolean check on `config.verify_contracts`
(or `PARAKEET_VERIFY_CONTRACTS=1`). When enabled in tests, CI, or debugging, every
SSA and middle-end pass is bracketed by a fast single-pass abstract interpreter that
checks the pass's declared `PassContract`:

1. **Signed-integer interval & non-zero domain** (`SignedInterval`): tracks
   unknown signed integers as `(-inf, +inf)` (never conflating them with non-negative
   shape bounds), narrows on `Check` / `If` / operator extents, and detects newly
   introduced unguarded potentially-zero integer divisions/modulos.
2. **Buffer initialization & alias lattice** (`BufState`): tracks fresh
   `Alloc(zero=False)` vs `zero=True` vs written vs external buffers through alias
   `Assign` chains, catching newly introduced reads/accumulations of uninitialized
   buffers and silently dropped writes to result or writable-parameter buffers.
3. **Observable-effect & ordering preservation**: checks signature preservation,
   impure `RtCall` preservation, check exception-class preservation, monotonic
   `dim_guards` commitment, and strict ordering invariants (e.g. never marking
   `ordered=True` ops or `assign` / non-associative scatters `parallel=True`).
4. **Offline static audits** (`audit_compiler_invariants`): verifies 100% pass
   contract coverage, checks `ir.*` / `ssa.*` attribute accesses via Python AST,
   bans unsafe `dim_info(...)[0].lo >= 0` / `.lo == 0` non-negativity traps, and
   verifies unique negative `DeviceHook` IDs.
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
  {
    "gemm",
    "gemm_acc",
    "micro_gemm",
    "micro_gemm_acc",
    "argsort",
    "fft",
    "rfft",
    "ifft",
    "irfft",
    "sort",
    "svd_tall_f32",
    "svd_tall_f64",
    "eigh_jacobi_f32",
    "eigh_jacobi_f64",
  }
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
  "boundary peeling": PassContract(
    name="boundary peeling",
    stage="ir",
    preserves_check_exc_types=False,
    may_mutate_dim_guards=True,
    description="Peel lightweight frontier Map skins or inline cancelling CallSub boundaries via BoundaryProfile.",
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
  """Sound signed integer interval `[lo, hi]` where `None` means unbounded `±inf`."""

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
  """Compact sound abstract summary of an `Function`."""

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
  """Single-pass lightweight abstract interpreter over `ir.Function`."""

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
          # Algebraic identity: `max(x, b) - b >= 0` and `max(b, x) - b >= 0` for all integers!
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
    """When `e > 0` holds, soundly propagate positivity/non-zero facts into subexpressions:

    * `a * b != 0 ==> a != 0 and b != 0` (and `>= 1` if provably non-negative)
    * `min(a, b) > 0 ==> a > 0 and b > 0`
    * `(0 + x) > 0 ==> x > 0`
    * `((b + c) - b) > 0 ==> c > 0` (coalesced ParLoop sub-range guards)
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
        # `ceil_div(x, B)` written as `(x + (B - 1)) // B > 0` OR `((x + B) - 1) // B > 0`
        # with `B >= 1` and `x >= 0` proves `x >= 1` (since at `x = 0` it equals `(B - 1) // B == 0`).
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
          # `a - b > 0` implies `a >= b.lo + 1` whenever `b` has a finite lower bound
          # (e.g. `max(x - 1, 0) > 0 ==> x - 1 > 0 ==> x >= 2`).
          if isinstance(a, ir.Var) and b_iv.lo is not None:
            cur = env.get(a.uid, SIGNED_TOP)
            env[a.uid] = cur.meet(SignedInterval(b_iv.lo + 1, None))
            if b_iv.lo + 1 >= 1:
              nz.add(a.uid)
          # `sub(min(stop, off_k), off_prev) > 0` where `off_k = off_prev + total_k`
          # implies `min(stop, off_k) > off_prev`, hence `off_k > off_prev`, hence `total_k > 0`.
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
        # If the then-branch unconditionally breaks or raises (Check(False)), narrow `not cond`!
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
        # Entry-guard theorem: if the first statement is `if (v >= stop) break;` (or `v > stop`)
        # where `stop` is loop-invariant and `v` has pre-loop interval `>= 0`, then reaching
        # any statement past the break on ANY iteration implies iteration 0 did not break, so
        # `pre_env[v] < stop` (hence `stop >= 1`) holds as a sound loop invariant!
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
        sub_fn = None
        sub_state = None
        if 0 <= s.sub_idx < len(self.fn.subfunctions):
          sub_fn = self.fn.subfunctions[s.sub_idx]
          sub_state = self._sub_cache.get(s.sub_idx)
          if sub_state is None:
            sub_state = abstract_interpret_ir(sub_fn)
            self._sub_cache[s.sub_idx] = sub_state
          for name, cnt in sub_state.impure_calls:
            self.impure_calls[name] += cnt
          for name, cnt in sub_state.library_calls:
            self.library_calls[name] += cnt
          self.check_exc_types.update(sub_state.check_exc_types)
        for pi, a in enumerate(s.args):
          self._scan_expr(a, env, nz)
          if isinstance(a, ir.Var) and isinstance(a.type, BufType):
            if sub_fn is not None and sub_state is not None and pi < len(sub_fn.params):
              sp = sub_fn.params[pi]
              sp_uid = sp.buf.uid if isinstance(sp, ir.ArrayParam) else sp.uid
              if sp_uid in sub_state.written_params:
                self._mark_write(a.uid)
            else:
              self._mark_write(a.uid)
        for ov in s.outs:
          if isinstance(ov.type, BufType):
            self.parent[ov.uid] = ov.uid
            self.buf_state[ov.uid] = BufState.WRITTEN

  def _apply_committed_dim_guard(self, uid: int) -> None:
    """Seed interval/non-zero bounds from runtime-committed `fn.dim_guards`."""
    from ..shape_lattice import DimInfo

    entry = self.fn.dim_facts.get(uid)
    if entry is None:
      return

    def _committed_for(li: int, ax: int) -> DimInfo | None:
      acc: DimInfo | None = None
      for g in self.fn.dim_guards:
        if len(g) == 3 and g[0] == li and g[1] == ax and isinstance(g[2], DimInfo):
          acc = g[2] if acc is None else acc.meet(g[2])
      return acc

    if len(entry) == 2:
      info, guards = entry
      for g in guards:
        if not (len(g) == 3 and isinstance(g[2], DimInfo)):
          if g not in self.fn.dim_guards:
            return
          continue
        li, ax, raw = g
        comm = _committed_for(li, ax)
        if comm is None:
          return
        if comm.lo < raw.lo:
          return
        if raw.hi is not None and (comm.hi is None or comm.hi > raw.hi):
          return
    else:
      li, ax, _raw = entry
      comm = _committed_for(li, ax)
      if comm is None:
        return
      info = comm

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
  """Compute a sound lightweight abstract summary of `fn`."""
  return _IRAbstractInterpreter(fn).run()


def check_ir_contract(
  contract: PassContract,
  before: IRAbstractState,
  after: IRAbstractState,
  fn: ir.Function,
) -> None:
  """Verify `contract` relationally between `before` and `after` abstract states."""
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
  """Compact sound abstract summary of an `Function`."""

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
  """Verify `contract` relationally between `before` and `after` SSA abstract states."""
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


def _get_src(py_file: Path, ast_cache: dict[Path, tuple[str, ast.AST | None]] | None = None) -> str:
  """Read `py_file` once, reusing `ast_cache` without parsing until needed."""
  if ast_cache is not None:
    hit = ast_cache.get(py_file)
    if hit is not None:
      return hit[0]
  src = py_file.read_text(encoding="utf-8")
  if ast_cache is not None:
    ast_cache[py_file] = (src, None)
  return src


def _get_ast(py_file: Path, ast_cache: dict[Path, tuple[str, ast.AST | None]] | None = None) -> tuple[str, ast.AST]:
  """Read and parse `py_file` once, reusing `ast_cache` across static audits."""
  if ast_cache is not None:
    hit = ast_cache.get(py_file)
    if hit is not None and hit[1] is not None:
      return hit[0], hit[1]
    src = hit[0] if hit is not None else py_file.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(py_file))
    ast_cache[py_file] = (src, tree)
    return src, tree
  src = py_file.read_text(encoding="utf-8")
  return src, ast.parse(src, filename=str(py_file))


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
  """Extract `var_name -> {ClassName, ...}` from `isinstance(x, (ir.Cast, ...))` conditions."""
  narrowed: dict[str, set[str]] = {}

  def _cls_names(node: ast.expr) -> set[str]:
    if isinstance(node, ast.Name) and node.id in known_classes:
      return {node.id}
    if isinstance(node, ast.Attribute) and node.attr in known_classes:
      # Never confuse Python `ast.While` / `ast.If` with `ir.While` / `ir.If`.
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


def audit_ir_attribute_accesses(
  root_dir: Path | None = None,
  *,
  _ast_cache: dict[Path, tuple[str, ast.AST | None]] | None = None,
) -> list[str]:
  """Statically audit `parakeet/transforms` and `parakeet/ssa` for invalid IR node
  attribute accesses inside `isinstance(x, ir.Node)` blocks (e.g. `Cast.value` instead
  of `Cast.arg`, `If.else_` instead of `If.orelse`)."""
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
      src = _get_src(py_file, _ast_cache)
      if "isinstance" not in src and ":" not in src:
        continue
      _, tree = _get_ast(py_file, _ast_cache)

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
        # Handle inline `isinstance(x, Cast) and x.arg` narrowing inside BoolOp(And)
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


def audit_dim_info_hygiene(
  root_dir: Path | None = None,
  *,
  _ast_cache: dict[Path, tuple[str, ast.AST | None]] | None = None,
) -> list[str]:
  """Statically audit `parakeet/transforms` and `parakeet/ssa` for unsafe
  `dim_info(...)[0].lo >= 0` / `.lo == 0` checks that falsely treat `DIM_TOP`
  (unknown signed integers) as non-negative."""
  pkg_root = root_dir or Path(__file__).resolve().parents[1]
  errors: list[str] = []
  for sub in ("transforms", "ssa"):
    sub_dir = pkg_root / sub
    if not sub_dir.is_dir():
      continue
    for py_file in sorted(sub_dir.glob("*.py")):
      src = _get_src(py_file, _ast_cache)
      if "dim_info" not in src:
        continue
      _, tree = _get_ast(py_file, _ast_cache)
      rel = str(py_file.relative_to(pkg_root))
      # Track variables assigned from `x, _ = *.dim_info(...)` or `x = *.dim_info(...)[0]`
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
  """Verify every pass in `pipeline.PASSES` and every SSA/post stage has a registered `PassContract`."""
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
  """Verify `DeviceHook` IDs are strictly negative and unique."""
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
  """Fast (<50 ms) reflection-driven synthetic probe suite verifying that every `ir.Stmt`
  visitor (`stmt_exprs`, `sub_blocks`, `stmt_defs`, `Cloner`, `buffer_liveness`,
  `_buf_read_in_stmt`, `dead_code`, `Loops.unravel`, and `IndexFacts` signed-vs-shape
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


def audit_ssa_visitor_completeness() -> list[str]:
  """Fast (<50 ms) reflection-driven synthetic probe suite verifying that every `ssa.Stmt`
  visitor (`walk_ssa_stmts`, `ssa_stmt_reads`, `ssa_stmt_defs`, `ssa_sub_blocks`,
  `clone_ssa_block`, `subst_ssa_expr`, and `count_ssa_uses`) covers every expression,
  sub-block, and `ssa.Val` operand without silent omissions."""
  import dataclasses

  from ..ndtypes import Bool as _Bool
  from ..ndtypes import Float32 as _F32
  from ..ndtypes import Int64 as _I64
  from ..ssa.analysis import clone_ssa_block, count_ssa_uses
  from ..syntax import ops

  errors: list[str] = []

  known_ssa_stmts = {
    "BridgeFromBuf",
    "BridgeToBuf",
    "CallSub",
    "Check",
    "Checkpoint",
    "Const",
    "CustomAD",
    "Expand",
    "ForRange",
    "If",
    "LegacyStmt",
    "LiteralTensor",
    "Map",
    "Recur",
    "Reduce",
    "Scatter",
    "SetItem",
    "SetSlice",
    "SliceView",
    "StopGrad",
    "While",
  }
  actual_ssa_stmts = {
    name
    for name, obj in vars(ssa).items()
    if isinstance(obj, type) and issubclass(obj, ssa.Stmt) and obj is not ssa.Stmt and dataclasses.is_dataclass(obj)
  }
  unknown = sorted(actual_ssa_stmts - known_ssa_stmts)
  if unknown:
    errors.append(f"New ssa.Stmt subclass(es) {unknown} missing from audit_ssa_visitor_completeness() probes")

  def _expr_has_val(exprs, uid: int) -> bool:
    return any(isinstance(n, ssa.Val) and n.uid == uid for e in exprs for n in ssa.walk_ssa_expr(e))

  def _all_reads(stmt: ssa.Stmt) -> list[ir.Expr]:
    out: list[ir.Expr] = []
    for sub in ssa.walk_ssa_stmts([stmt]):
      out.extend(ssa.ssa_stmt_reads(sub))
    return out

  def _check_ssa_probe(label: str, stmt: ssa.Stmt, probe_val: ssa.Val) -> None:
    reads = _all_reads(stmt)
    if not _expr_has_val(reads, probe_val.uid):
      errors.append(f"ssa.walk_ssa_stmts/ssa_stmt_reads missed probe Val in {label}")
    repl = ssa.Val(f"{probe_val.name}_repl", probe_val.ty)
    cloned = clone_ssa_block([stmt], {}, {probe_val.uid: repl}, suffix="_prb")
    c_reads = _all_reads(cloned[0])
    if _expr_has_val(c_reads, probe_val.uid):
      errors.append(f"clone_ssa_block left stale Val reference in {label}")
    if not _expr_has_val(c_reads, repl.uid):
      errors.append(f"clone_ssa_block dropped substituted Val in {label}")
    fn = ssa.Function("probe_ssa", [probe_val], [stmt], [ops.ZERO])
    uses = count_ssa_uses(fn)
    if uses.get(probe_val.uid, 0) < 1:
      errors.append(f"count_ssa_uses missed probe Val in {label}")

  t1 = ssa.TensorType(_F32, (ops.ONE,))
  p_s = ssa.Val("ps", _F32)
  p_i = ssa.Val("pi", _I64)
  p_t = ssa.Val("pt", t1)
  p_b = ssa.Val("pb", _Bool)

  # Map (body + yield)
  mv = ssa.Val("mv", t1)
  m_st = ssa.Map(
    shape=(ops.ONE,),
    indices=(ir.Var("mi", _I64),),
    body=[],
    results=(mv,),
    yields=(ssa.TensorGet(p_t, (ops.ZERO,)),),
  )
  _check_ssa_probe("ssa.Map.yields", m_st, p_t)

  # Reduce (pre + where + fold.value + fold.combine + fold.combined + carry.combined)
  rv = ssa.Val("rv", _F32)
  rcy = ir.Carry(
    ir.Var("rcy_r", _F32), p_s, ir.Var("rcy_a", _F32), ir.Var("rcy_b", _F32), ops.prim("add", (p_s, p_s), _F32), p_s
  )
  rf = ir.Fold(
    ir.Var("rf_r", _F32),
    p_s,
    ir.Var("rf_a", _F32),
    ir.Var("rf_b", _F32),
    [ir.Assign(ir.Var("rf_c", _F32), p_s)],
    ops.prim("add", (p_s, p_s), _F32),
    ops.const(0.0, _F32),
    carries=[rcy],
  )
  red_st = ssa.Reduce(
    shape=(ops.ONE,),
    indices=(ir.Var("ri", _I64),),
    folds=(rf,),
    body=[],
    results=(rv,),
    where=p_b,
    pre=[ssa.Const(ssa.Val("rp", _F32), p_s)],
  )
  _check_ssa_probe("ssa.Reduce.where", red_st, p_b)
  _check_ssa_probe("ssa.Reduce.fold", red_st, p_s)

  # Recur (init_regions + initial + next_vals)
  rec_st = ssa.Recur(
    shape=(ops.ONE,),
    indices=(ir.Var("reci", _I64),),
    offsets=((-1,),),
    fields=(_F32,),
    init_regions=(ssa.RecurInitRegion(values=(p_s,)),),
    step_body=[],
    results=(ssa.Val("rec_r", t1),),
    predecessors=((ir.Var("recp", _F32),),),
    next_vals=(ssa.TensorGet(p_t, (ops.ZERO,)),),
    initial=(ops.const(0.0, _F32),),
  )
  _check_ssa_probe("ssa.Recur.init_regions", rec_st, p_s)
  _check_ssa_probe("ssa.Recur.next_vals", rec_st, p_t)

  # Expand (count_expr + emit_exprs)
  exp_st = ssa.Expand(
    shape=(ops.ONE,),
    indices=(ir.Var("ei", _I64),),
    count_body=[],
    emit_body=[],
    flat_result=(ssa.Val("ef", t1),),
    offsets_result=ssa.Val("eoff", ssa.TensorType(_I64, (ops.ONE,))),
    total_result=ssa.Val("etot", _I64),
    count_expr=p_i,
    emit_index=ir.Var("ek", _I64),
    emit_exprs=(ssa.TensorGet(p_t, (ops.ZERO,)),),
  )
  _check_ssa_probe("ssa.Expand.count_expr", exp_st, p_i)
  _check_ssa_probe("ssa.Expand.emit_exprs", exp_st, p_t)

  # Scatter (init_tensor + dests + updates.value + where)
  sc_u = ssa.ScatterUpdate(value=p_s, op="add")
  sc_st = ssa.Scatter(
    shape=(ops.ONE,),
    indices=(ir.Var("sci", _I64),),
    updates=(sc_u,),
    dests=(p_i,),
    init_tensor=(p_t,),
    result=(ssa.Val("sco", t1),),
    where=p_b,
    body=[],
  )
  _check_ssa_probe("ssa.Scatter.init_tensor", sc_st, p_t)
  _check_ssa_probe("ssa.Scatter.updates.value", sc_st, p_s)
  _check_ssa_probe("ssa.Scatter.dests", sc_st, p_i)
  _check_ssa_probe("ssa.Scatter.where", sc_st, p_b)

  # ForRange + While (carries + cond)
  fc_it = ssa.Val("f_it", _F32)
  fc = ssa.LoopCarry(init=p_s, iter_arg=fc_it, next_val=fc_it, result=ssa.Val("f_res", _F32))
  fr_st = ssa.ForRange(var=ir.Var("fi", _I64), start=ops.ZERO, stop=p_i, step=ops.ONE, body=[], carries=(fc,))
  _check_ssa_probe("ssa.ForRange.stop", fr_st, p_i)
  _check_ssa_probe("ssa.ForRange.carries.init", fr_st, p_s)
  wh_it = ssa.Val("w_it", _F32)
  wc = ssa.LoopCarry(init=p_s, iter_arg=wh_it, next_val=wh_it, result=ssa.Val("w_res", _F32))
  wh_st = ssa.While(body=[], cond=p_b, cond_body=[], carries=(wc,))
  _check_ssa_probe("ssa.While.cond", wh_st, p_b)
  _check_ssa_probe("ssa.While.carries.init", wh_st, p_s)

  # If, Checkpoint, CustomAD, SliceView, SetItem, SetSlice, LiteralTensor, Const, StopGrad, Check, CallSub, Bridges
  if_st = ssa.If(
    cond=p_b, then=[], orelse=[], phis=(ssa.Phi(result=ssa.Val("iphi", _F32), then_val=p_s, else_val=p_s),)
  )
  _check_ssa_probe("ssa.If.cond", if_st, p_b)
  _check_ssa_probe("ssa.If.phis", if_st, p_s)
  ck_st = ssa.Checkpoint(body=[], results=(ssa.Val("ckr", _F32),), yields=(p_s,))
  _check_ssa_probe("ssa.Checkpoint.yields", ck_st, p_s)
  cad_st = ssa.CustomAD(
    name="probe",
    inputs=(p_s,),
    outputs=(ssa.Val("cao", _F32),),
    primal_body=[],
    primal_yields=(p_s,),
    residuals=(ssa.Val("car", _F32),),
    residual_yields=(p_s,),
  )
  _check_ssa_probe("ssa.CustomAD.inputs", cad_st, p_s)
  sv_st = ssa.SliceView(result=ssa.Val("svr", t1), base=p_t, starts=(ops.ZERO,), stops=(p_i,), steps=(ops.ONE,))
  _check_ssa_probe("ssa.SliceView.base", sv_st, p_t)
  _check_ssa_probe("ssa.SliceView.stops", sv_st, p_i)
  si_st = ssa.SetItem(result=ssa.Val("sir", t1), base=p_t, coords=(p_i,), value=p_s)
  _check_ssa_probe("ssa.SetItem.value", si_st, p_s)
  ss_st = ssa.SetSlice(
    result=ssa.Val("ssr", t1), base=p_t, starts=(ops.ZERO,), stops=(ops.ONE,), steps=(ops.ONE,), value=p_t
  )
  _check_ssa_probe("ssa.SetSlice.base", ss_st, p_t)
  lt_st = ssa.LiteralTensor(result=ssa.Val("ltr", t1), fill_value=p_s)
  _check_ssa_probe("ssa.LiteralTensor.fill_value", lt_st, p_s)
  co_st = ssa.Const(result=ssa.Val("cor", _F32), value=p_s)
  _check_ssa_probe("ssa.Const.value", co_st, p_s)
  sg_st = ssa.StopGrad(result=ssa.Val("sgr", _F32), value=p_s)
  _check_ssa_probe("ssa.StopGrad.value", sg_st, p_s)
  chk_st = ssa.Check(cond=p_b, err=ir.ErrorInfo("ValueError", "probe"), args=(p_i,))
  _check_ssa_probe("ssa.Check.cond", chk_st, p_b)
  _check_ssa_probe("ssa.Check.args", chk_st, p_i)
  cs_st = ssa.CallSub(sub_idx=0, args=(p_s,), outs=(ssa.Val("cso", _F32),))
  _check_ssa_probe("ssa.CallSub.args", cs_st, p_s)
  bf_st = ssa.BridgeFromBuf(
    result=ssa.Val("bfr", t1), buf=ir.Var("bbuf0", BufType(_F32)), offset=p_i, strides=(ops.ONE,)
  )
  _check_ssa_probe("ssa.BridgeFromBuf.offset", bf_st, p_i)
  bt_st = ssa.BridgeToBuf(tensor=p_t, buf=ir.Var("bbuf", BufType(_F32)), offset=ops.ZERO, strides=(ops.ONE,))
  _check_ssa_probe("ssa.BridgeToBuf.tensor", bt_st, p_t)

  # Verify ssa_stmt_defs reports every expected Val definition across defining SSA nodes
  for label, stmt, expected_count in (
    ("ssa.Map", m_st, 1),
    ("ssa.Reduce", red_st, 1),
    ("ssa.Recur", rec_st, 1),
    ("ssa.Expand", exp_st, 3),
    ("ssa.Scatter", sc_st, 1),
    ("ssa.ForRange", fr_st, 2),
    ("ssa.While", wh_st, 2),
    ("ssa.If", if_st, 1),
    ("ssa.Checkpoint", ck_st, 1),
    ("ssa.CustomAD", cad_st, 2),
    ("ssa.SliceView", sv_st, 1),
    ("ssa.SetItem", si_st, 1),
    ("ssa.SetSlice", ss_st, 1),
    ("ssa.LiteralTensor", lt_st, 1),
    ("ssa.Const", co_st, 1),
    ("ssa.StopGrad", sg_st, 1),
    ("ssa.CallSub", cs_st, 1),
    ("ssa.BridgeFromBuf", bf_st, 1),
  ):
    defs = ssa.ssa_stmt_defs(stmt)
    if len(defs) != expected_count:
      errors.append(f"ssa_stmt_defs({label}) returned {len(defs)} defs, expected {expected_count}")

  # Verify ssa.verify.verify_ssa accepts a well-formed synthetic 5-op SSA function
  from ..ssa.verify import verify_ssa

  v_in = ssa.Val("vin", t1)
  v_m = ssa.Val("vm", t1)
  v_r = ssa.Val("vr", _F32)
  v_rec = ssa.Val("vrec", t1)
  v_ef = ssa.Val("vef", t1)
  v_eoff = ssa.Val("veoff", ssa.TensorType(_I64, (ops.const(2, _I64),)))
  v_etot = ssa.Val("vetot", _I64)
  v_sc = ssa.Val("vsc", t1)
  v_fa, v_fb = ir.Var("fa", _F32), ir.Var("fb", _F32)
  vf = ir.Fold(
    ir.Var("fr", _F32),
    ssa.TensorGet(v_m, (ir.Var("ri0", _I64),)),
    v_fa,
    v_fb,
    [],
    ops.prim("add", (v_fa, v_fb), _F32),
    ops.const(0.0, _F32),
  )
  ri0 = ir.Var("ri0", _I64)
  vf.value = ssa.TensorGet(v_m, (ri0,))
  rec_p = ir.Var("rp0", _F32)
  rec_i = ir.Var("rci0", _I64)
  syn_fn = ssa.Function(
    "probe_5op_valid",
    [v_in],
    [
      ssa.Map(
        shape=(ops.ONE,),
        indices=(ir.Var("mi0", _I64),),
        body=[],
        results=(v_m,),
        yields=(ssa.TensorGet(v_in, (ops.ZERO,)),),
      ),
      ssa.Reduce(shape=(ops.ONE,), indices=(ri0,), folds=(vf,), body=[], results=(v_r,)),
      ssa.Recur(
        shape=(ops.ONE,),
        indices=(rec_i,),
        offsets=((-1,),),
        fields=(_F32,),
        init_regions=(ssa.RecurInitRegion(values=(ops.const(0.0, _F32),)),),
        step_body=[],
        results=(v_rec,),
        predecessors=((rec_p,),),
        next_vals=(ops.prim("add", (rec_p, ssa.TensorGet(v_m, (rec_i,))), _F32),),
        initial=(ops.const(0.0, _F32),),
      ),
      ssa.Expand(
        shape=(ops.ONE,),
        indices=(ir.Var("ei0", _I64),),
        count_body=[],
        emit_body=[],
        flat_result=v_ef,
        offsets_result=v_eoff,
        total_result=v_etot,
        count_expr=ops.ONE,
        emit_index=ir.Var("ek0", _I64),
        emit_exprs=(v_r,),
      ),
      ssa.Scatter(
        shape=(ops.ONE,),
        indices=(ir.Var("si0", _I64),),
        updates=(ssa.ScatterUpdate(value=v_r, op="add"),),
        dests=(ops.ZERO,),
        init_tensor=v_rec,
        result=v_sc,
      ),
    ],
    [v_sc],
  )
  try:
    verify_ssa(syn_fn, "audit_ssa_visitor_completeness")
  except Exception as exc:
    errors.append(f"verify_ssa rejected valid synthetic 5-op SSA function: {exc}")

  return errors


def audit_prim_op_coverage(
  root_dir: Path | None = None,
  *,
  _ast_cache: dict[Path, tuple[str, ast.AST | None]] | None = None,
) -> list[str]:
  """Verify every floating-point `ir.Prim` op emitted anywhere in Parakeet or declared in
  `CFamilyEmitter._C_MATH` is handled by `HostEmitter`, `CudaEmitter`, `MetalEmitter`
  (except Metal's explicit unsupported MSL math list), and SSA autodiff."""
  from ..backends import cfamily
  from ..backends.c import HostEmitter
  from ..backends.cuda import CudaEmitter
  from ..backends.metal import MetalEmitter
  from ..ndtypes import Float32 as _F32
  from ..ssa import autodiff as ad_mod

  pkg_root = root_dir or Path(__file__).resolve().parents[1]
  errors: list[str] = []

  # Collect every literal op string passed to ir.Prim/ops.prim in the codebase
  ast_ops: set[str] = set()
  for sub in ("prims.py", "syntax", "frontend", "lib", "ssa", "transforms"):
    p = pkg_root / sub
    files = [p] if p.is_file() else sorted(p.glob("*.py"))
    for pf in files:
      src = _get_src(pf, _ast_cache)
      if "Prim(" not in src and "prim(" not in src and "_fop(" not in src and "_iop(" not in src:
        continue
      _, tree = _get_ast(pf, _ast_cache)
      for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args:
          fn_name = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
          )
          if fn_name in ("Prim", "prim", "_fop", "_iop"):
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
              ast_ops.add(first.value)

  dummy_fn = ir.Function("prim_probe", [], [], [], ir.Scope("fn"))
  he = HostEmitter(dummy_fn)
  ce = CudaEmitter()
  me = MetalEmitter()
  xf = ir.Var("xf", _F32)
  yf = ir.Var("yf", _F32)

  bin_f_ops = frozenset(
    {"add", "sub", "mul", "div", "min", "max", "floordiv", "mod", "fmod", "pow", "arctan2", "copysign", "hypot"}
  )
  metal_unsupported = frozenset({"erfc", "lgamma", "tgamma"})
  float_ops = bin_f_ops | set(cfamily._C_MATH) | {"neg", "abs"}

  for op in sorted(float_ops):
    args = (xf, yf) if op in bin_f_ops else (xf,)
    e = ir.Prim(op, args, _F32)
    for tag, em in (("HostEmitter", he), ("CudaEmitter", ce)):
      try:
        em.prim(e)
      except Exception as exc:
        errors.append(f"{tag}.prim failed on float32 {op!r}: {exc}")
    if op not in metal_unsupported:
      try:
        me.prim(e)
      except Exception as exc:
        errors.append(f"MetalEmitter.prim failed on float32 {op!r}: {exc}")
    if op not in ad_mod._FLAT_OPS and op not in ("min", "max"):
      try:
        ad_mod._ssa_partials(e, xf)
      except Exception as exc:
        errors.append(f"ssa.autodiff._ssa_partials missing float32 {op!r}: {exc}")

  # Every AST-emitted op must be accepted by HostEmitter + CudaEmitter for at least one valid type signature
  from ..ndtypes import Bool as _Bool
  from ..ndtypes import Int64 as _I64
  from ..ndtypes import UInt64 as _U64

  xi, yi = ir.Var("xi", _I64), ir.Var("yi", _I64)
  xu, yu = ir.Var("xu", _U64), ir.Var("yu", _U64)
  cb = ir.Var("cb", _Bool)
  sigs = (
    ((xf,), _F32),
    ((xf, yf), _F32),
    ((xi,), _I64),
    ((xi, yi), _I64),
    ((xu,), _U64),
    ((xu, yu), _U64),
    ((cb, xf, yf), _F32),
    ((cb, cb), _Bool),
    ((cb,), _Bool),
    ((xf, yf), _Bool),
    ((xf,), _Bool),
  )
  for op in sorted(ast_ops):
    matched = False
    for a_try, rty in sigs:
      e = ir.Prim(op, a_try, rty)
      try:
        he.prim(e)
        ce.prim(e)
        matched = True
        break
      except Exception:
        continue
    if not matched:
      errors.append(f"AST-emitted Prim op {op!r} was rejected by HostEmitter/CudaEmitter for all standard signatures")
  return errors


def audit_backend_stmt_coverage() -> list[str]:
  """Reflectively verify every concrete `ir.Stmt` subclass is either in `ir.OPERATORS`
  (guaranteed lowered away before `LoweringLevel.LOWERED_LOOPS`) or handled directly by
  `CFamilyEmitter.stmt`."""
  import dataclasses

  from ..backends.cfamily import CFamilyEmitter

  errors: list[str] = []
  op_names = {cls.__name__ for cls in ir.OPERATORS}
  all_stmts = {
    name
    for name, obj in vars(ir).items()
    if isinstance(obj, type) and issubclass(obj, ir.Stmt) and obj is not ir.Stmt and dataclasses.is_dataclass(obj)
  }
  lowered_stmts = all_stmts - op_names
  # Extract concrete `isinstance(s, ir.X)` classes handled in CFamilyEmitter.stmt
  src = inspect.getsource(CFamilyEmitter.stmt)
  tree = ast.parse(src.lstrip())
  handled: set[str] = set()
  for node in ast.walk(tree):
    if (
      isinstance(node, ast.Call)
      and isinstance(node.func, ast.Name)
      and node.func.id == "isinstance"
      and len(node.args) == 2
    ):
      arg2 = node.args[1]
      if isinstance(arg2, ast.Attribute) and arg2.attr in all_stmts:
        handled.add(arg2.attr)
      elif isinstance(arg2, ast.Tuple):
        for elt in arg2.elts:
          if isinstance(elt, ast.Attribute) and elt.attr in all_stmts:
            handled.add(elt.attr)
  missing = sorted(lowered_stmts - handled)
  if missing:
    errors.append(f"Concrete non-operator ir.Stmt subclass(es) missing from CFamilyEmitter.stmt: {missing}")
  return errors


def audit_rtcall_runtime_symbols(
  root_dir: Path | None = None,
  *,
  _ast_cache: dict[Path, tuple[str, ast.AST | None]] | None = None,
) -> list[str]:
  """Statically verify every literal `ir.RtCall` / `ops.rtcall` symbol emitted in the
  compiler has a corresponding `parakeet_<name>` runtime symbol or emitter handler in
  `parakeet/backends/*.py` (excluding frontend-stripped AD markers)."""
  pkg_root = root_dir or Path(__file__).resolve().parents[1]
  errors: list[str] = []
  frontend_markers = frozenset({"__pk_stop_grad", "__pk_stop_grad_buf"})
  rtcalls: dict[str, str] = {}
  for sub in ("transforms", "ssa", "frontend", "backends", "lib", "syntax"):
    d = pkg_root / sub
    if not d.is_dir():
      continue
    for pf in sorted(d.glob("*.py")):
      src = _get_src(pf, _ast_cache)
      if "RtCall(" not in src and "rtcall(" not in src:
        continue
      _, tree = _get_ast(pf, _ast_cache)
      for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args:
          nm = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
          )
          if nm in ("RtCall", "rtcall"):
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
              rtcalls.setdefault(first.value, f"{pf.relative_to(pkg_root)}:{node.lineno}")
  backends_dir = pkg_root / "backends"
  rt_src = (
    "\n".join(p.read_text(encoding="utf-8") for p in sorted(backends_dir.glob("*.py"))) if backends_dir.is_dir() else ""
  )
  for name, loc in sorted(rtcalls.items()):
    if name in frontend_markers:
      continue
    if f"parakeet_{name}" not in rt_src and f'"{name}"' not in rt_src and f"'{name}'" not in rt_src:
      errors.append(f"{loc}: RtCall({name!r}) has no matching parakeet_{name} symbol or handler in backends/")
  return errors


def audit_ad_partials_soundness() -> list[str]:
  """Pure-Python symbolic + finite-difference verifier (<25 ms, zero C compiler needed)
  checking every single entry in `derivatives.PARTIALS` (via `ssa.autodiff._ssa_partials`):
  1. Verifies `derivatives._USES_RESULT` matches the exact set of ops whose rule reads `r`;
  2. Evaluates each symbolic partial `ir.Expr` across domain-safe float64 points (including all
     3 reflection/recurrence/asymptotic regions of `_digamma_expr`) and asserts agreement with
     central finite differences `(f(x+h) - f(x-h)) / (2h)`."""
  import math

  from ..ndtypes import Float64 as _F64
  from ..ssa import autodiff as ad_mod
  from . import derivatives as deriv_mod

  errors: list[str] = []

  def _eval_f64(e: ir.Expr, env: dict[int, float]) -> float:
    if isinstance(e, ir.Const):
      return float(e.value) if not isinstance(e.value, bool) else (1.0 if e.value else 0.0)
    if isinstance(e, ir.Var):
      return env[e.uid]
    if isinstance(e, ir.Cast):
      return float(_eval_f64(e.arg, env))
    if isinstance(e, ir.Prim):
      op = e.op
      if op == "select":
        c = _eval_bool(e.args[0], env)
        return _eval_f64(e.args[1] if c else e.args[2], env)
      vs = [_eval_f64(a, env) for a in e.args]
      if op == "add":
        return vs[0] + vs[1]
      if op == "sub":
        return vs[0] - vs[1]
      if op == "mul":
        return vs[0] * vs[1]
      if op == "div":
        return vs[0] / vs[1]
      if op == "neg":
        return -vs[0]
      if op == "abs":
        return abs(vs[0])
      if op == "pow":
        return vs[0] ** vs[1]
      if op == "min":
        return min(vs[0], vs[1])
      if op == "max":
        return max(vs[0], vs[1])
      if op == "sqrt":
        return math.sqrt(vs[0])
      if op == "cbrt":
        return math.copysign(abs(vs[0]) ** (1.0 / 3.0), vs[0])
      if op == "exp":
        return math.exp(vs[0])
      if op == "exp2":
        return 2.0 ** vs[0]
      if op == "expm1":
        return math.expm1(vs[0])
      if op == "log":
        return math.log(vs[0])
      if op == "log2":
        return math.log2(vs[0])
      if op == "log10":
        return math.log10(vs[0])
      if op == "log1p":
        return math.log1p(vs[0])
      if op == "sin":
        return math.sin(vs[0])
      if op == "cos":
        return math.cos(vs[0])
      if op == "tan":
        return math.tan(vs[0])
      if op == "arcsin":
        return math.asin(vs[0])
      if op == "arccos":
        return math.acos(vs[0])
      if op == "arctan":
        return math.atan(vs[0])
      if op == "sinh":
        return math.sinh(vs[0])
      if op == "cosh":
        return math.cosh(vs[0])
      if op == "tanh":
        return math.tanh(vs[0])
      if op == "arcsinh":
        return math.asinh(vs[0])
      if op == "arccosh":
        return math.acosh(vs[0])
      if op == "arctanh":
        return math.atanh(vs[0])
      if op == "arctan2":
        return math.atan2(vs[0], vs[1])
      if op == "hypot":
        return math.hypot(vs[0], vs[1])
      if op == "copysign":
        return math.copysign(vs[0], vs[1])
      if op == "mod":
        return vs[0] % vs[1]
      if op == "fmod":
        return math.fmod(vs[0], vs[1])
      if op == "erf":
        return math.erf(vs[0])
      if op == "erfc":
        return math.erfc(vs[0])
      if op == "lgamma":
        return math.lgamma(vs[0])
      if op == "tgamma":
        return math.gamma(vs[0])
      if op == "floor":
        return float(math.floor(vs[0]))
      if op == "ceil":
        return float(math.ceil(vs[0]))
      if op == "trunc":
        return float(math.trunc(vs[0]))
      if op == "rint":
        return float(round(vs[0]))
      if op == "floordiv":
        return float(math.floor(vs[0] / vs[1]))
    raise AssertionError(f"unsupported float expr in AD partials verifier: {e}")

  def _eval_bool(e: ir.Expr, env: dict[int, float]) -> bool:
    if isinstance(e, ir.Const):
      return bool(e.value)
    if isinstance(e, ir.Prim):
      if e.op == "not":
        return not _eval_bool(e.args[0], env)
      if e.op == "and":
        return _eval_bool(e.args[0], env) and _eval_bool(e.args[1], env)
      if e.op == "or":
        return _eval_bool(e.args[0], env) or _eval_bool(e.args[1], env)
      a, b = _eval_f64(e.args[0], env), _eval_f64(e.args[1], env)
      if e.op == "lt":
        return a < b
      if e.op == "le":
        return a <= b
      if e.op == "gt":
        return a > b
      if e.op == "ge":
        return a >= b
      if e.op == "eq":
        return a == b
      if e.op == "ne":
        return a != b
    raise AssertionError(f"unsupported bool expr in AD partials verifier: {e}")

  xv, yv, rv = ir.Var("ad_x", _F64), ir.Var("ad_y", _F64), ir.Var("ad_r", _F64)
  binary_pts: dict[str, list[tuple[float, float]]] = {
    "add": [(-1.3, 2.7), (0.4, -0.8)],
    "sub": [(-1.3, 2.7), (0.4, -0.8)],
    "mul": [(-1.3, 2.7), (0.4, -0.8)],
    "div": [(1.7, 2.3), (-2.1, 0.7)],
    "pow": [(1.8, 2.3), (0.7, -1.4)],
    "min": [(1.2, 2.5), (3.1, -0.4)],
    "max": [(1.2, 2.5), (3.1, -0.4)],
    "arctan2": [(0.7, 1.3), (-0.9, -0.4)],
    "hypot": [(0.8, 1.5), (-1.2, 0.5)],
    "copysign": [(1.4, -2.0), (-0.9, 3.0)],
    "mod": [(5.3, 2.1), (-4.7, 2.3)],
    "fmod": [(5.3, 2.1), (-4.7, 2.3)],
    "floordiv": [(5.3, 2.1), (-4.7, 2.3)],
  }
  unary_pts: dict[str, list[float]] = {
    "neg": [-1.5, 0.7],
    "abs": [-1.5, 0.7],
    "sqrt": [0.4, 2.5],
    "cbrt": [-1.7, 2.3],
    "exp": [-0.8, 1.1],
    "exp2": [-0.7, 1.3],
    "expm1": [-0.6, 0.9],
    "log": [0.35, 2.4],
    "log2": [0.35, 2.4],
    "log10": [0.35, 2.4],
    "log1p": [-0.4, 1.8],
    "sin": [-0.9, 1.1],
    "cos": [-0.9, 1.1],
    "tan": [-0.6, 0.7],
    "arcsin": [-0.55, 0.45],
    "arccos": [-0.55, 0.45],
    "arctan": [-1.2, 0.8],
    "sinh": [-0.8, 0.9],
    "cosh": [-0.8, 0.9],
    "tanh": [-1.1, 0.7],
    "arcsinh": [-1.3, 0.9],
    "arccosh": [1.35, 2.8],
    "arctanh": [-0.55, 0.45],
    "erf": [-0.9, 0.7],
    "erfc": [-0.9, 0.7],
    # Cover all 3 _digamma_expr regimes: reflection (<0.5), recurrence [0.5, 8), asymptotic (>=8)
    "lgamma": [-1.35, 0.25, 2.4, 9.5],
    "tgamma": [-1.35, 0.25, 2.4, 9.5],
    "floor": [-1.4, 2.3],
    "ceil": [-1.4, 2.3],
    "trunc": [-1.4, 2.3],
    "rint": [-1.4, 2.3],
  }

  h = 1e-6
  for op in sorted(deriv_mod.PARTIALS):
    is_bin = op in binary_pts
    if not is_bin and op not in unary_pts:
      errors.append(f"derivatives.PARTIALS op {op!r} is missing domain test points in audit_ad_partials_soundness()")
      continue
    args = (xv, yv) if is_bin else (xv,)
    prim_e = ir.Prim(op, args, _F64)
    parts = ad_mod._ssa_partials(prim_e, rv)
    if len(parts) != len(args):
      errors.append(f"AD partial arity mismatch for {op!r}: got {len(parts)}, expected {len(args)}")
      continue
    # 1. Exact _USES_RESULT consistency check
    uses_r = any(
      p is not None and any(isinstance(n, ir.Var) and n.uid == rv.uid for n in ir.walk_expr(p)) for p in parts
    )
    in_set = op in deriv_mod._USES_RESULT
    if uses_r != in_set:
      errors.append(f"derivatives._USES_RESULT mismatch for {op!r}: rule reads r={uses_r}, in _USES_RESULT={in_set}")

    # 2. Central finite-difference verification of every partial
    pts = binary_pts[op] if is_bin else [(p,) for p in unary_pts[op]]
    for pt in pts:
      env: dict[int, float] = {xv.uid: pt[0]}
      if is_bin:
        env[yv.uid] = pt[1]
      env[rv.uid] = _eval_f64(prim_e, env)
      for ai, p_expr in enumerate(parts):
        env_p = dict(env)
        env_m = dict(env)
        v_uid = xv.uid if ai == 0 else yv.uid
        env_p[v_uid] = pt[ai] + h
        env_m[v_uid] = pt[ai] - h
        fd = (_eval_f64(prim_e, env_p) - _eval_f64(prim_e, env_m)) / (2.0 * h)
        ana = 0.0 if p_expr is None else _eval_f64(p_expr, env)
        if not math.isfinite(ana) or abs(ana - fd) > 1e-5 * (1.0 + abs(fd)):
          errors.append(f"AD partial UNSOUND for {op!r} arg {ai} at {pt}: symbolic={ana:.9g}, fd={fd:.9g}")
  return errors


def audit_delayed_roots_and_cost(
  root_dir: Path | None = None,
  *,
  _ast_cache: dict[Path, tuple[str, ast.AST | None]] | None = None,
) -> list[str]:
  """Statically audit `parakeet/lib/*.py` for `el.delayed(...)` calls that:
  1. Read array elements (`el.elem(...)`) without passing `roots=` (aliasing hazard
     if a source array is mutated before materialization), unless immediately wrapped in
     `el.as_concrete(...)` / `el.materialize(...)`; or
  2. Embed loop constructs (`ForRange`, `While`, `IndexReduce`, `for_range`,
     `_searchsorted_scalar`) while specifying a constant `cost <= CHEAP_COST`
     (which silently duplicates the entire loop on multi-use)."""
  from ..syntax.values import CHEAP_COST

  pkg_root = root_dir or Path(__file__).resolve().parents[1]
  lib_dir = pkg_root / "lib"
  errors: list[str] = []
  if not lib_dir.is_dir():
    return errors

  loop_names = frozenset({"ForRange", "While", "IndexReduce", "for_range", "_searchsorted_scalar"})

  def _node_calls_elem(node: ast.AST) -> bool:
    for sub in ast.walk(node):
      if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "elem":
        return True
    return False

  def _node_has_loop(node: ast.AST) -> bool:
    for sub in ast.walk(node):
      if isinstance(sub, ast.Call):
        nm = (
          sub.func.id
          if isinstance(sub.func, ast.Name)
          else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
        )
        if nm in loop_names:
          return True
    return False

  for py_file in sorted(lib_dir.glob("*.py")):
    src = _get_src(py_file, _ast_cache)
    if ".delayed(" not in src:
      continue
    _, tree = _get_ast(py_file, _ast_cache)
    rel = str(py_file.relative_to(pkg_root))

    # Build parent map to detect immediate el.as_concrete(el.delayed(...)) / el.materialize(el.delayed(...))
    parent_of: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
      for child in ast.iter_child_nodes(parent):
        parent_of[id(child)] = parent

    def _visit_fn(fn_node: ast.AST) -> None:
      local_defs: dict[str, ast.FunctionDef] = {}
      for st in getattr(fn_node, "body", ()):
        if isinstance(st, ast.FunctionDef):
          local_defs[st.name] = st
      for node in ast.walk(fn_node):
        if isinstance(node, ast.FunctionDef) and node is not fn_node:
          local_defs.setdefault(node.name, node)
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "delayed"):
          continue
        # Resolve callback AST (3rd positional arg or fn= kwarg)
        cb_node: ast.AST | None = node.args[2] if len(node.args) >= 3 else None
        kw_map = {k.arg: k.value for k in node.keywords if k.arg is not None}
        if cb_node is None:
          cb_node = kw_map.get("fn")
        cb_body: ast.AST | None = cb_node
        if isinstance(cb_node, ast.Name) and cb_node.id in local_defs:
          cb_body = local_defs[cb_node.id]
        if cb_body is None:
          continue

        # Check immediate materialization wrapper
        par_node = parent_of.get(id(node))
        imm_mat = (
          isinstance(par_node, ast.Call)
          and isinstance(par_node.func, ast.Attribute)
          and par_node.func.attr in ("as_concrete", "materialize")
        )
        has_roots = "roots" in kw_map or len(node.args) >= 4
        if not imm_mat and not has_roots and _node_calls_elem(cb_body):
          errors.append(
            f"{rel}:{node.lineno}: el.delayed() callback reads array via .elem() without passing roots= "
            f"(aliasing risk if source array is mutated before materialization)"
          )
        if _node_has_loop(cb_body):
          cost_node = kw_map.get("cost")
          if cost_node is None and len(node.args) >= 5:
            cost_node = node.args[4]
          if cost_node is None or (
            isinstance(cost_node, ast.Constant) and isinstance(cost_node.value, int) and cost_node.value <= CHEAP_COST
          ):
            errors.append(
              f"{rel}:{node.lineno}: el.delayed() callback embeds a loop with cost <= CHEAP_COST ({CHEAP_COST}); "
              f"use cost=CHEAP_COST + 1 to prevent multi-use loop duplication"
            )

    for top in tree.body:
      if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        _visit_fn(top)
  return errors


def audit_id_memo_pinning(
  root_dir: Path | None = None,
  *,
  _ast_cache: dict[Path, tuple[str, ast.AST | None]] | None = None,
) -> list[str]:
  """Statically audit `parakeet/{transforms,ssa,frontend,backends,lib}` for shared
  `memo[id(expr)] = val` (or `k = id(expr); memo[k] = val`) caches inside
  expression-rebuilding modules where `expr` is not pinned in `val` (preventing
  Python allocator `id()` reuse bugs when temporary rebuilt IR nodes are collected)."""
  pkg_root = root_dir or Path(__file__).resolve().parents[1]
  errors: list[str] = []
  node_ctors = frozenset({"Prim", "Cast", "Load", "TensorGet"})
  memo_names = ("memo", "ekey_memo", "key_memo", "cache")

  for sub in ("transforms", "ssa", "frontend", "backends", "lib"):
    sub_dir = pkg_root / sub
    if not sub_dir.is_dir():
      continue
    for py_file in sorted(sub_dir.glob("*.py")):
      src = _get_src(py_file, _ast_cache)
      if "id(" not in src:
        continue
      _, tree = _get_ast(py_file, _ast_cache)
      has_node_ctor = any(
        isinstance(c, ast.Call)
        and (
          (isinstance(c.func, ast.Name) and c.func.id in node_ctors)
          or (isinstance(c.func, ast.Attribute) and c.func.attr in node_ctors)
        )
        for c in ast.walk(tree)
      )
      if not has_node_ctor:
        continue
      rel = str(py_file.relative_to(pkg_root))
      for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef):
          continue
        param_names = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
        memo_params = {p for p in param_names if any(tok in p for tok in memo_names)}
        if not memo_params:
          continue
        # Track simple local aliases `k = id(expr)`
        id_aliases: dict[str, str] = {}
        for node in ast.walk(fn):
          if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            v = node.value
            if (
              isinstance(v, ast.Call)
              and isinstance(v.func, ast.Name)
              and v.func.id == "id"
              and len(v.args) == 1
              and isinstance(v.args[0], ast.Name)
            ):
              id_aliases[node.targets[0].id] = v.args[0].id
        for node in ast.walk(fn):
          if not (
            isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Subscript)
          ):
            continue
          tgt = node.targets[0]
          if not (isinstance(tgt.value, ast.Name) and tgt.value.id in memo_params):
            continue
          sl = tgt.slice
          key_name: str | None = None
          if (
            isinstance(sl, ast.Call)
            and isinstance(sl.func, ast.Name)
            and sl.func.id == "id"
            and len(sl.args) == 1
            and isinstance(sl.args[0], ast.Name)
          ):
            key_name = sl.args[0].id
          elif isinstance(sl, ast.Name) and sl.id in id_aliases:
            key_name = id_aliases[sl.id]
          if key_name is None:
            continue
          val_refs = {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)}
          if key_name not in val_refs:
            errors.append(
              f"{rel}:{node.lineno} ({fn.name}): external memo {tgt.value.id}[id({key_name})] does not pin "
              f"{key_name!r} in stored value (risk of Python id() reuse on transient rebuilt IR nodes)"
            )
  return errors


def audit_bounds_and_algebra_soundness() -> list[str]:
  """Offline bounded model checker (<150 ms, no C compiler needed) verifying:
  1. Soundness of `normalize.py` affine/interval bounds proofs (`_proven_in_range_inner`,
     `_proven_nonneg_inner`, `_proven_lt_bound_inner`) across 2-var and 3-var structured
     stencils, tiles, triangular nests, adversarial OOB cases, and 120 randomized affine probes;
  2. Concrete witness soundness of `algebraic_properties.analyze_combiner_ir` across
     scalar, bitwise, coupled-carry (argmax/online-LSE), affine-pair, and random combiners."""
  import math
  import random

  from ..ndtypes import Bool as _Bool
  from ..ndtypes import Float64 as _F64
  from ..ndtypes import Int64 as _I64
  from ..shape_lattice import DimInfo
  from ..syntax import ops
  from .algebraic_properties import analyze_combiner_ir
  from .analysis import IndexFacts
  from .normalize import _proven_in_range_inner, _proven_lt_bound_inner, _proven_nonneg_inner

  errors: list[str] = []

  def _eval_int(e: ir.Expr, env: dict[int, int]) -> int:
    if isinstance(e, ir.Const):
      return int(e.value)
    if isinstance(e, ir.Var):
      return env[e.uid]
    if isinstance(e, ir.Cast):
      return _eval_int(e.arg, env)
    if isinstance(e, ir.Prim):
      vs = [_eval_int(a, env) for a in e.args]
      if e.op == "add":
        return vs[0] + vs[1]
      if e.op == "sub":
        return vs[0] - vs[1]
      if e.op == "mul":
        return vs[0] * vs[1]
      if e.op == "neg":
        return -vs[0]
      if e.op == "min":
        return min(vs[0], vs[1])
      if e.op == "max":
        return max(vs[0], vs[1])
      if e.op == "floordiv":
        return vs[0] // vs[1]
    raise AssertionError(f"unsupported expr in bounds model checker: {e}")

  # 1. 2-variable and 3-variable stencil, tiled, strided, triangular, and randomized affine checks
  n_v = ir.Var("N", _I64)
  i_v = ir.Var("i", _I64)
  j_v = ir.Var("j", _I64)
  k_v = ir.Var("k", _I64)
  facts = IndexFacts()
  facts.dim_facts[n_v.uid] = (DimInfo(0, None, 1), frozenset())
  for v in (n_v, i_v, j_v, k_v):
    facts.note_var(v)

  max0 = lambda x: ops.imax(x, ops.ZERO)  # noqa: E731
  c = lambda v: ops.const(v, _I64)  # noqa: E731
  # (name, ordered_vars, range_bounds, expr, bound_n, must_be_true, must_be_false)
  templates: list[tuple[str, tuple[ir.Var, ...], dict[int, tuple[ir.Expr, ir.Expr]], ir.Expr, ir.Expr, bool, bool]] = [
    # Valid 3x3 & 5x5 stencils (must prove True!)
    (
      "stencil_3x3",
      (i_v, k_v),
      {i_v.uid: (ops.ZERO, max0(ops.isub(n_v, c(2)))), k_v.uid: (ops.ZERO, c(3))},
      ops.iadd(ops.isub(i_v, k_v), c(2)),
      n_v,
      True,
      False,
    ),
    (
      "stencil_5x5",
      (i_v, k_v),
      {i_v.uid: (ops.ZERO, max0(ops.isub(n_v, c(4)))), k_v.uid: (ops.ZERO, c(5))},
      ops.iadd(ops.isub(i_v, k_v), c(4)),
      n_v,
      True,
      False,
    ),
    (
      "stencil_plus",
      (i_v, k_v),
      {i_v.uid: (ops.ZERO, max0(ops.isub(n_v, c(2)))), k_v.uid: (ops.ZERO, c(3))},
      ops.iadd(i_v, k_v),
      n_v,
      True,
      False,
    ),
    # Valid triangular loop: 0 <= i < N, 0 <= k < N - 1 - i => 0 <= i + 1 + k < N
    (
      "triangular",
      (i_v, k_v),
      {i_v.uid: (ops.ZERO, n_v), k_v.uid: (ops.ZERO, ops.isub(ops.isub(n_v, ops.ONE), i_v))},
      ops.iadd(ops.iadd(i_v, ops.ONE), k_v),
      n_v,
      True,
      False,
    ),
    # Valid strided 2*i + k with 0 <= i < N // 2, 0 <= k < 2
    (
      "strided_2i_k",
      (i_v, k_v),
      {i_v.uid: (ops.ZERO, ops.idiv(n_v, c(2))), k_v.uid: (ops.ZERO, c(2))},
      ops.iadd(ops.imul(c(2), i_v), k_v),
      n_v,
      True,
      False,
    ),
    # Valid tiled loop with clamped inner extent: 0 <= i < (N + 3) // 4, 0 <= k < min(4, N - 4*i) => 0 <= 4*i + k < N
    (
      "tiled_clamped",
      (i_v, k_v),
      {
        i_v.uid: (ops.ZERO, ops.idiv(ops.iadd(n_v, c(3)), c(4))),
        k_v.uid: (ops.ZERO, ops.imin(c(4), ops.isub(n_v, ops.imul(c(4), i_v)))),
      },
      ops.iadd(ops.imul(c(4), i_v), k_v),
      n_v,
      True,
      False,
    ),
    # Valid 3-var nested stencil: 0 <= i < max(N-4, 0), 0 <= j < 3, 0 <= k < 3 => 0 <= i + j + k < N
    (
      "stencil_3var_sum",
      (i_v, j_v, k_v),
      {i_v.uid: (ops.ZERO, max0(ops.isub(n_v, c(4)))), j_v.uid: (ops.ZERO, c(3)), k_v.uid: (ops.ZERO, c(3))},
      ops.iadd(ops.iadd(i_v, j_v), k_v),
      n_v,
      True,
      False,
    ),
    # Adversarial OOB 2-var and 3-var stencils (MUST return False!)
    (
      "oob_stencil_lo",
      (i_v, k_v),
      {i_v.uid: (ops.ZERO, max0(ops.isub(n_v, c(2)))), k_v.uid: (ops.ZERO, c(4))},
      ops.iadd(ops.isub(i_v, k_v), c(2)),
      n_v,
      False,
      True,
    ),
    (
      "oob_stencil_hi",
      (i_v, k_v),
      {i_v.uid: (ops.ZERO, max0(ops.isub(n_v, c(2)))), k_v.uid: (ops.ZERO, c(4))},
      ops.iadd(ops.isub(i_v, k_v), c(3)),
      n_v,
      False,
      True,
    ),
    (
      "oob_neg_lo_unwrap",
      (i_v, k_v),
      {i_v.uid: (c(-2), max0(ops.isub(n_v, c(2)))), k_v.uid: (ops.ZERO, c(3))},
      ops.iadd(ops.isub(i_v, k_v), c(2)),
      n_v,
      False,
      True,
    ),
    (
      "oob_triangular_hi",
      (i_v, k_v),
      {i_v.uid: (ops.ZERO, n_v), k_v.uid: (ops.ZERO, ops.isub(n_v, i_v))},
      ops.iadd(ops.iadd(i_v, ops.ONE), k_v),
      n_v,
      False,
      True,
    ),
    (
      "oob_3var_hi",
      (i_v, j_v, k_v),
      {i_v.uid: (ops.ZERO, max0(ops.isub(n_v, c(3)))), j_v.uid: (ops.ZERO, c(3)), k_v.uid: (ops.ZERO, c(3))},
      ops.iadd(ops.iadd(i_v, j_v), k_v),
      n_v,
      False,
      True,
    ),
  ]

  # Add 80 deterministic randomized 2-var + 40 randomized 3-var affine probes
  rng = random.Random(2026)
  for trial in range(80):
    pad = rng.randint(0, 4)
    k_lim = rng.randint(1, 5)
    lo_i = rng.choice([0, 1, -2])
    ci = rng.choice([-2, -1, 1, 2])
    ck = rng.choice([-2, -1, 1, 2])
    off = rng.randint(-4, 6)
    hi_e = max0(ops.isub(n_v, c(pad))) if pad > 0 else n_v
    rb = {i_v.uid: (c(lo_i), hi_e), k_v.uid: (ops.ZERO, c(k_lim))}
    term_i = ops.imul(c(ci), i_v) if ci != 1 else i_v
    term_k = ops.imul(c(ck), k_v) if ck != 1 else k_v
    expr = ops.iadd(ops.iadd(term_i, term_k), c(off))
    templates.append((f"rand2_{trial}", (i_v, k_v), rb, expr, n_v, False, False))

  for trial in range(40):
    pad = rng.randint(0, 5)
    j_lim = rng.randint(1, 4)
    k_lim = rng.randint(1, 4)
    ci = rng.choice([-1, 1, 2])
    cj = rng.choice([-1, 1])
    ck = rng.choice([-1, 1])
    off = rng.randint(-3, 5)
    hi_e = max0(ops.isub(n_v, c(pad))) if pad > 0 else n_v
    rb = {i_v.uid: (ops.ZERO, hi_e), j_v.uid: (ops.ZERO, c(j_lim)), k_v.uid: (ops.ZERO, c(k_lim))}
    ti = ops.imul(c(ci), i_v) if ci != 1 else i_v
    tj = ops.imul(c(cj), j_v) if cj != 1 else j_v
    tk = ops.imul(c(ck), k_v) if ck != 1 else k_v
    expr = ops.iadd(ops.iadd(ops.iadd(ti, tj), tk), c(off))
    templates.append((f"rand3_{trial}", (i_v, j_v, k_v), rb, expr, n_v, False, False))

  for name, loop_vars, rb, expr, n_e, must_true, must_false in templates:
    nn_uids = {n_v.uid}
    for uid, (lo_e, _) in rb.items():
      if isinstance(lo_e, ir.Const) and int(lo_e.value) >= 0:
        nn_uids.add(uid)
    in_r = _proven_in_range_inner(expr, n_e, {}, {n_v.uid: n_v}, rb, facts, nn_uids)
    is_nn = _proven_nonneg_inner(expr, {}, rb, facts, nn_uids, {n_v.uid: n_v})
    is_lt = _proven_lt_bound_inner(expr, n_e, {}, {n_v.uid: n_v}, rb, facts, nn_uids)
    if must_true and not in_r:
      errors.append(f"bounds model checker: expected {name} to be proven in-range, got False")
    if must_false and in_r:
      errors.append(f"bounds model checker: UNSOUND! adversarial OOB {name} was proven in-range")
    if in_r or is_nn or is_lt:
      max_n = 8 if len(loop_vars) == 3 else 11
      bad = False

      def _check_nest(depth: int, env: dict[int, int]) -> None:
        nonlocal bad
        if bad:
          return
        if depth == len(loop_vars):
          val = _eval_int(expr, env)
          n_val = env[n_v.uid]
          if in_r and not (0 <= val < n_val):
            errors.append(f"bounds model checker UNSOUND in_range on {name}: env={env} -> val={val}")
            bad = True
          elif is_nn and not (val >= 0):
            errors.append(f"bounds model checker UNSOUND nonneg on {name}: env={env} -> val={val}")
            bad = True
          elif is_lt and not (val < n_val):
            errors.append(f"bounds model checker UNSOUND lt_bound on {name}: env={env} -> val={val}")
            bad = True
          return
        v = loop_vars[depth]
        lo_e, hi_e = rb[v.uid]
        for vv in range(_eval_int(lo_e, env), _eval_int(hi_e, env)):
          env[v.uid] = vv
          _check_nest(depth + 1, env)
          if bad:
            return

      for n_val in range(0, max_n):
        _check_nest(0, {n_v.uid: n_val})
        if bad:
          break

  # 2. Concrete witness verification of algebraic_properties.analyze_combiner_ir
  a_v, b_v = ir.Var("ca", _F64), ir.Var("cb", _F64)
  a2_v, b2_v = ir.Var("ca2", _F64), ir.Var("cb2", _F64)
  ia_v, ib_v = ir.Var("cia", _I64), ir.Var("cib", _I64)
  ja_v, jb_v = ir.Var("cja", _I64), ir.Var("cjb", _I64)
  m_var = ir.Var("lse_m", _F64)
  comb_cases: list[
    tuple[str, list[ir.Stmt], list[ir.Var], list[ir.Var], list[ir.Expr], Any, bool, bool, bool, list[tuple]]
  ] = [
    (
      "add",
      [],
      [a_v],
      [b_v],
      [ops.prim("add", (a_v, b_v), _F64)],
      lambda x, y: (x[0] + y[0],),
      True,
      True,
      False,
      [(-3.5,), (-1.0,), (0.0,), (2.25,), (5.0,)],
    ),
    (
      "mul",
      [],
      [a_v],
      [b_v],
      [ops.prim("mul", (a_v, b_v), _F64)],
      lambda x, y: (x[0] * y[0],),
      True,
      True,
      False,
      [(-3.5,), (-1.0,), (0.0,), (2.25,), (5.0,)],
    ),
    (
      "max",
      [],
      [a_v],
      [b_v],
      [ops.prim("max", (a_v, b_v), _F64)],
      lambda x, y: (max(x[0], y[0]),),
      True,
      True,
      True,
      [(-3.5,), (-1.0,), (0.0,), (2.25,), (5.0,)],
    ),
    (
      "min",
      [],
      [a_v],
      [b_v],
      [ops.prim("min", (a_v, b_v), _F64)],
      lambda x, y: (min(x[0], y[0]),),
      True,
      True,
      True,
      [(-3.5,), (-1.0,), (0.0,), (2.25,), (5.0,)],
    ),
    (
      "bitand",
      [],
      [ia_v],
      [ib_v],
      [ops.prim("bitand", (ia_v, ib_v), _I64)],
      lambda x, y: (x[0] & y[0],),
      True,
      True,
      True,
      [(0,), (3,), (5,), (7,), (12,)],
    ),
    (
      "bitor",
      [],
      [ia_v],
      [ib_v],
      [ops.prim("bitor", (ia_v, ib_v), _I64)],
      lambda x, y: (x[0] | y[0],),
      True,
      True,
      True,
      [(0,), (3,), (5,), (7,), (12,)],
    ),
    (
      "bitxor",
      [],
      [ia_v],
      [ib_v],
      [ops.prim("bitxor", (ia_v, ib_v), _I64)],
      lambda x, y: (x[0] ^ y[0],),
      True,
      True,
      False,
      [(0,), (3,), (5,), (7,), (12,)],
    ),
    (
      "sub_nonassoc",
      [],
      [a_v],
      [b_v],
      [ops.prim("sub", (a_v, b_v), _F64)],
      lambda x, y: (x[0] - y[0],),
      False,
      False,
      False,
      [(-3.5,), (1.0,), (2.25,)],
    ),
    (
      "div_nonassoc",
      [],
      [a_v],
      [b_v],
      [ops.prim("div", (a_v, b_v), _F64)],
      lambda x, y: (x[0] / y[0],),
      False,
      False,
      False,
      [(-2.0,), (1.5,), (3.0,)],
    ),
    (
      "decay_nonassoc",
      [],
      [a_v],
      [b_v],
      [ops.prim("add", (ops.prim("mul", (ops.const(0.75, _F64), a_v), _F64), b_v), _F64)],
      lambda x, y: (0.75 * x[0] + y[0],),
      False,
      False,
      False,
      [(-3.5,), (1.0,), (2.25,)],
    ),
    (
      "affine_pair",
      [],
      [a_v, a2_v],
      [b_v, b2_v],
      [ops.prim("mul", (a_v, b_v), _F64), ops.prim("add", (ops.prim("mul", (b_v, a2_v), _F64), b2_v), _F64)],
      lambda x, y: (x[0] * y[0], y[0] * x[1] + y[1]),
      True,
      False,
      False,
      [(-2.0, 1.5), (0.5, -3.0), (3.0, 2.0), (1.0, 0.0)],
    ),
    (
      "argmax_int_first_wins",
      [],
      [ia_v, ja_v],
      [ib_v, jb_v],
      [
        ops.prim("max", (ia_v, ib_v), _I64),
        ops.select(ops.prim("ge", (ia_v, ib_v), _Bool), ja_v, jb_v),
      ],
      lambda x, y: (max(x[0], y[0]), x[1] if x[0] >= y[0] else y[1]),
      True,
      False,
      True,
      [(1, 0), (5, 1), (5, 2), (-2, 3)],
    ),
    (
      "argmax_f64_strict_nan_guard",
      [],
      [a_v, ia_v],
      [b_v, ib_v],
      [
        ops.prim("max", (a_v, b_v), _F64),
        ops.select(ops.prim("ge", (a_v, b_v), _Bool), ia_v, ib_v),
      ],
      lambda x, y: (max(x[0], y[0]), x[1] if x[0] >= y[0] else y[1]),
      False,
      False,
      False,
      [(1.0, 0), (2.5, 1), (2.5, 2), (-0.5, 3)],
    ),
    (
      "online_lse",
      [ir.Assign(m_var, ops.prim("max", (a_v, b_v), _F64))],
      [a_v, a2_v],
      [b_v, b2_v],
      [
        m_var,
        ops.prim(
          "add",
          (
            ops.prim("mul", (a2_v, ops.prim("exp", (ops.prim("sub", (a_v, m_var), _F64),), _F64)), _F64),
            ops.prim("mul", (b2_v, ops.prim("exp", (ops.prim("sub", (b_v, m_var), _F64),), _F64)), _F64),
          ),
          _F64,
        ),
      ],
      lambda x, y: (max(x[0], y[0]), x[1] * math.exp(x[0] - max(x[0], y[0])) + y[1] * math.exp(y[0] - max(x[0], y[0]))),
      True,
      True,
      False,
      [(-1.5, 1.0), (0.2, 2.5), (2.0, 0.8), (2.0, 1.3)],
    ),
  ]

  # Also generate 16 randomized scalar combiners and verify EVERY claimed property holds on witnesses!
  for trial in range(16):
    ca = rng.choice([-2.0, -1.0, 0.5, 1.0, 2.0])
    cb = rng.choice([-2.0, -1.0, 0.5, 1.0, 2.0])
    off = rng.choice([-1.0, 0.0, 1.5])
    expr = ops.prim(
      "add",
      (
        ops.prim(
          "add",
          (ops.prim("mul", (ops.const(ca, _F64), a_v), _F64), ops.prim("mul", (ops.const(cb, _F64), b_v), _F64)),
          _F64,
        ),
        ops.const(off, _F64),
      ),
      _F64,
    )
    laws = analyze_combiner_ir([], [a_v], [b_v], [expr], use_cache=False)
    fn_r = lambda x, y, _ca=ca, _cb=cb, _off=off: (_ca * x[0] + _cb * y[0] + _off,)  # noqa: E731
    pts_r = [(-2.5,), (0.0,), (1.25,), (3.5,)]
    if all(g.associative for g in laws):
      for x in pts_r:
        for y in pts_r:
          for z in pts_r:
            if abs(fn_r(fn_r(x, y), z)[0] - fn_r(x, fn_r(y, z))[0]) > 1e-9:
              errors.append(f"algebraic_properties UNSOUND assoc on rand_lin_{trial} ({ca}*a+{cb}*b+{off})")
              break
    if all(g.commutative for g in laws):
      for x in pts_r:
        for y in pts_r:
          if abs(fn_r(x, y)[0] - fn_r(y, x)[0]) > 1e-9:
            errors.append(f"algebraic_properties UNSOUND comm on rand_lin_{trial} ({ca}*a+{cb}*b+{off})")
            break

  for cname, body_s, lv, rv, outs, fn, exp_a, exp_c, exp_i, pts in comb_cases:
    laws = analyze_combiner_ir(body_s, lv, rv, outs, use_cache=False)
    is_a = all(g.associative for g in laws)
    is_c = all(g.commutative for g in laws)
    is_i = all(g.idempotent for g in laws)
    if is_a != exp_a or is_c != exp_c or is_i != exp_i:
      errors.append(
        f"algebraic_properties mismatch on {cname}: got (assoc={is_a}, comm={is_c}, idemp={is_i}), "
        f"expected ({exp_a}, {exp_c}, {exp_i})"
      )
    if is_a:
      for x in pts:
        for y in pts:
          for z in pts:
            lhs = fn(fn(x, y), z)
            rhs = fn(x, fn(y, z))
            if any(abs(u - v) > 1e-9 * (1.0 + abs(u) + abs(v)) for u, v in zip(lhs, rhs)):
              errors.append(f"algebraic_properties UNSOUND assoc on {cname}: {x}, {y}, {z}")
              break
    if is_c:
      for x in pts:
        for y in pts:
          lhs, rhs = fn(x, y), fn(y, x)
          if any(abs(u - v) > 1e-9 * (1.0 + abs(u) + abs(v)) for u, v in zip(lhs, rhs)):
            errors.append(f"algebraic_properties UNSOUND comm on {cname}: {x}, {y}")
            break
    if is_i:
      for x in pts:
        lhs = fn(x, x)
        if any(abs(u - v) > 1e-9 * (1.0 + abs(u) + abs(v)) for u, v in zip(lhs, x)):
          errors.append(f"algebraic_properties UNSOUND idemp on {cname}: {x}")
          break

  return errors


def audit_markdown_docstrings(root_dir: Path | None = None) -> list[str]:
  """Verify all docstrings under `parakeet/` use Markdown rather than rST/Sphinx markup."""
  import re

  pkg_root = (Path(root_dir) if root_dir is not None else Path(__file__).resolve().parents[1]).resolve()
  if pkg_root.name != "parakeet" and (pkg_root / "parakeet").is_dir():
    pkg_root = pkg_root / "parakeet"

  role_re = re.compile(r":(?:py:|c:)?(?:mod|class|func|meth|attr|data|exc|obj|const|math):`[^`\n]+`")
  dbt_re = re.compile(r"(?<!`)``[^`\n]+``(?!`)")
  directive_re = re.compile(r"(?m)^\s*\.\.\s+code-block::")
  fence_re = re.compile(r"```[\s\S]*?```")

  errors: list[str] = []
  for py in sorted(pkg_root.rglob("*.py")):
    src = py.read_text(encoding="utf-8")
    if "``" not in src and ":`" not in src and "code-block::" not in src:
      continue
    tree = ast.parse(src, filename=str(py))
    for node in ast.walk(tree):
      body = getattr(node, "body", None)
      if not isinstance(body, list):
        continue
      for idx, stmt in enumerate(body):
        if (
          isinstance(stmt, ast.Expr)
          and isinstance(stmt.value, ast.Constant)
          and isinstance(stmt.value.value, str)
          and (
            (idx == 0 and isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)))
            or (idx > 0 and isinstance(body[idx - 1], (ast.Assign, ast.AnnAssign)))
          )
        ):
          doc = fence_re.sub("", stmt.value.value)
          for label, pat in (
            ("Sphinx role", role_re),
            ("rST double-backticks", dbt_re),
            ("rST directive", directive_re),
          ):
            m = pat.search(doc)
            if m:
              rel = py.relative_to(pkg_root.parent) if pkg_root.parent in py.parents else py
              errors.append(f"non-Markdown docstring in {rel}:{stmt.lineno} ({label}): {m.group(0)!r}")
              break
  return errors


def audit_compiler_invariants(root_dir: Path | None = None) -> list[str]:
  """Run all zero-runtime-cost static compiler invariant audits and return any violations."""
  from ..backends.gpu_static_audit import audit_gpu_backends

  ast_cache: dict[Path, tuple[str, ast.AST | None]] = {}
  return [
    *audit_pass_contract_coverage(),
    *audit_device_hooks(),
    *audit_dim_info_hygiene(root_dir, _ast_cache=ast_cache),
    *audit_ir_attribute_accesses(root_dir, _ast_cache=ast_cache),
    *audit_ir_visitor_completeness(),
    *audit_ssa_visitor_completeness(),
    *audit_backend_stmt_coverage(),
    *audit_prim_op_coverage(root_dir, _ast_cache=ast_cache),
    *audit_rtcall_runtime_symbols(root_dir, _ast_cache=ast_cache),
    *audit_ad_partials_soundness(),
    *audit_delayed_roots_and_cost(root_dir, _ast_cache=ast_cache),
    *audit_id_memo_pinning(root_dir, _ast_cache=ast_cache),
    *audit_bounds_and_algebra_soundness(),
    *audit_markdown_docstrings(root_dir),
    *audit_gpu_backends(root_dir),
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
  "audit_ad_partials_soundness",
  "audit_backend_stmt_coverage",
  "audit_bounds_and_algebra_soundness",
  "audit_compiler_invariants",
  "audit_delayed_roots_and_cost",
  "audit_device_hooks",
  "audit_dim_info_hygiene",
  "audit_id_memo_pinning",
  "audit_ir_attribute_accesses",
  "audit_ir_visitor_completeness",
  "audit_markdown_docstrings",
  "audit_pass_contract_coverage",
  "audit_prim_op_coverage",
  "audit_rtcall_runtime_symbols",
  "audit_ssa_visitor_completeness",
  "check_ir_contract",
  "check_ssa_contract",
]
