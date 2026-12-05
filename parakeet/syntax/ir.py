"""The low-level typed IR that every backend consumes.

By the time a function reaches this form all Python-level structure is gone:
closures, tuples, slices, array views and higher-order operators have been
resolved by the frontend.  What remains is a C-like program over typed scalars
and flat buffers, with one parallel construct (:class:`ParLoop`).

Expressions are immutable trees; statements are mutable so the frontend can
patch them (e.g. hoist a materialisation) while it elaborates.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import StrEnum

from ..errors import SourceLocation
from ..ndtypes import Bool, BufType, Int64, ScalarType

# --------------------------------------------------------------------------
# expressions
# --------------------------------------------------------------------------


class Expr:
  """Base class for all immutable scalar and buffer-reference expressions in the bufferized IR."""

  __slots__ = ("type",)
  type: ScalarType | BufType


class Const(Expr):
  """Typed scalar literal constant."""

  __slots__ = ("value",)

  def __init__(self, value, type: ScalarType):
    if type.kind == "b":
      value = bool(value)
    elif type.kind == "f":
      value = float(value)
    else:
      value = int(value)
    self.value = value
    self.type = type

  def __repr__(self) -> str:
    return f"{self.value!r}:{self.type}"


class Var(Expr):
  """Uniquely-identified typed scalar or buffer variable."""

  __slots__ = ("name", "uid")
  _counter = 0

  def __init__(self, name: str, type: ScalarType | BufType):
    Var._counter += 1
    self.uid = Var._counter
    self.name = f"{name}_{self.uid}"
    self.type = type

  def __repr__(self) -> str:
    return self.name


class Prim(Expr):
  """A primitive scalar operation; all operands already have their final types."""

  __slots__ = ("op", "args")

  def __init__(self, op: str, args: tuple[Expr, ...], type: ScalarType):
    self.op = op
    self.args = args
    self.type = type

  def __repr__(self) -> str:
    return f"{self.op}({', '.join(map(repr, self.args))})"


class Cast(Expr):
  """Explicit scalar type conversion ``type(arg)``."""

  __slots__ = ("arg",)

  def __init__(self, arg: Expr, type: ScalarType):
    self.arg = arg
    self.type = type

  def __repr__(self) -> str:
    return f"{self.type}({self.arg!r})"


class Load(Expr):
  """Flat element read ``buf[index]`` from a concrete typed buffer."""

  __slots__ = ("buf", "index")

  def __init__(self, buf: Var, index: Expr):
    self.buf = buf
    self.index = index
    self.type = buf.type.elt  # type: ignore[union-attr]

  def __repr__(self) -> str:
    return f"{self.buf!r}[{self.index!r}]"


class Null(Expr):
  """The empty buffer reference."""

  __slots__ = ()

  def __init__(self, type: BufType):
    self.type = type

  def __repr__(self) -> str:
    return "NULL"


class RtCall(Expr):
  """A call into the runtime (thread count, RNG key, ...); host-side only
  unless ``pure`` (pure calls are plain functions available on every device)."""

  __slots__ = ("name", "args", "pure")

  def __init__(self, name: str, args: tuple[Expr, ...], type: ScalarType, pure: bool = False):
    self.name = name
    self.args = args
    self.type = type
    self.pure = pure

  def __repr__(self) -> str:
    return f"@{self.name}({', '.join(map(repr, self.args))})"


def children(e: Expr) -> tuple[Expr, ...]:
  t = type(e)
  if t is Prim or t is RtCall:
    return e.args  # type: ignore[union-attr]
  if t is Const or t is Var or t is Null:
    return ()
  if t is Load:
    return (e.buf, e.index)  # type: ignore[union-attr]
  if t is Cast:
    return (e.arg,)  # type: ignore[union-attr]
  if isinstance(e, (Prim, RtCall)):
    return e.args
  if isinstance(e, Cast):
    return (e.arg,)
  if isinstance(e, Load):
    return (e.buf, e.index)
  return ()


def walk_expr(e: Expr) -> Iterator[Expr]:
  t = type(e)
  if t is Const or t is Var or t is Null:
    yield e
    return
  stack = [e]
  pop = stack.pop
  append = stack.append
  extend = stack.extend
  while stack:
    cur = pop()
    yield cur
    t = type(cur)
    if t is Prim or t is RtCall:
      extend(cur.args)  # type: ignore[union-attr]
    elif t is Load:
      append(cur.buf)  # type: ignore[union-attr]
      append(cur.index)  # type: ignore[union-attr]
    elif t is Cast:
      append(cur.arg)  # type: ignore[union-attr]
    elif t is Const or t is Var or t is Null:
      continue
    else:
      ch = children(cur)
      if ch:
        extend(ch)


def is_trivial(e: Expr) -> bool:
  t = type(e)
  return t is Const or t is Var or isinstance(e, (Const, Var))


def same(a: Expr, b: Expr) -> bool:
  """Structural equality (used to recognise identical views)."""
  if a is b:
    return True
  if type(a) is not type(b) or a.type is not b.type:
    return False
  if isinstance(a, Const):
    return a.value == b.value  # type: ignore[attr-defined]
  if isinstance(a, Var):
    return False
  if hasattr(a, "uid") and hasattr(b, "uid"):
    return a.uid == b.uid  # type: ignore[attr-defined]
  if hasattr(a, "tensor") and hasattr(a, "coords"):
    return (
      same(a.tensor, b.tensor)  # type: ignore[attr-defined]
      and len(a.coords) == len(b.coords)  # type: ignore[attr-defined]
      and all(same(x, y) for x, y in zip(a.coords, b.coords))  # type: ignore[attr-defined]
    )
  if isinstance(a, (Prim, RtCall)):
    if (a.op if isinstance(a, Prim) else a.name) != (
      b.op if isinstance(b, Prim) else b.name  # type: ignore[attr-defined]
    ):
      return False
  ca, cb = children(a), children(b)
  return len(ca) == len(cb) and all(same(x, y) for x, y in zip(ca, cb))


# --------------------------------------------------------------------------
# statements
# --------------------------------------------------------------------------


@dataclass(eq=False)
class ErrorInfo:
  """A runtime failure the generated code can report."""

  exc: str  # name of a built-in exception class
  fmt: str  # message; "{0}", "{1}", ... are filled with int64 runtime values
  loc: SourceLocation | None = None


@dataclass(eq=False)
class Scope:
  """A region (function body or one loop iteration) that owns allocations.

  Buffers allocated inside a scope are released when the scope exits, unless
  they were handed to a longer-lived owner first.
  """

  kind: str
  parent: Scope | None = None
  owned: list[Var] = field(default_factory=list)
  depth: int = 0

  def __post_init__(self) -> None:
    self.depth = 0 if self.parent is None else self.parent.depth + 1

  def encloses(self, other: Scope | None) -> bool:
    """True if ``other`` is this scope or nested inside it."""
    while other is not None:
      if other is self:
        return True
      other = other.parent
    return False


class Stmt:
  """Base class for all statements in the bufferized ``Index*`` IR."""

  __slots__ = ()


@dataclass(eq=False, slots=True)
class Assign(Stmt):
  """Bind or update scalar/buffer variable ``var = value``."""

  var: Var
  value: Expr


@dataclass(eq=False, slots=True)
class Store(Stmt):
  """Write ``value`` to ``buf[index]`` (optionally with an atomic ``op``)."""

  buf: Var
  index: Expr
  value: Expr
  atomic: str | None = None


@dataclass(eq=False, slots=True)
class If(Stmt):
  """Structured conditional statement executing ``then`` if ``cond`` holds, else ``orelse``."""

  cond: Expr
  then: list[Stmt]
  orelse: list[Stmt]


@dataclass(eq=False, slots=True)
class ForRange(Stmt):
  """Counted scalar loop ``for var in range(start, stop, step)`` with optional SIMD/reduction hints."""

  var: Var
  start: Expr
  stop: Expr
  step: Expr
  body: list[Stmt]
  scope: Scope
  simd: bool = False  # iterations are independent: safe to vectorise
  reduction: tuple | None = None  # (op, accumulator or accumulators): associative folds, may be reordered


@dataclass(eq=False, slots=True)
class While(Stmt):
  """``while (true) body`` - exits through :class:`Break`."""

  body: list[Stmt]
  scope: Scope


@dataclass(eq=False, slots=True)
class Break(Stmt):
  """Exit the innermost enclosing :class:`ForRange` or :class:`While` loop."""

  pass


@dataclass(eq=False, slots=True)
class Continue(Stmt):
  """Skip to the next iteration of the innermost enclosing :class:`ForRange` or :class:`While` loop."""

  pass


@dataclass(eq=False, slots=True)
class Alloc(Stmt):
  """Allocate a flat buffer ``var`` of ``count`` elements (heap-allocated or stack-allocated, optionally zeroed)."""

  var: Var
  count: Expr
  zero: bool = False
  stack: bool = False


@dataclass(eq=False, slots=True)
class Incref(Stmt):
  """Increment the runtime reference count on buffer ``buf`` before returning or aliasing it."""

  buf: Expr


@dataclass(eq=False, slots=True)
class Release(Stmt):
  """Drop the reference held in ``var`` (if any) and clear it."""

  var: Var


@dataclass(eq=False, slots=True)
class ReleaseScope(Stmt):
  """Release everything ``scope`` owns (expanded once the scope is complete)."""

  scope: Scope


@dataclass(eq=False, slots=True)
class ParLoop(Stmt):
  """Run ``body`` for every chunk of ``[0, total)``, possibly concurrently.

  Chunk ``c`` covers ``[c * size, min((c + 1) * size, total))`` where
  ``size = ceil(total / nchunks)``.  The body sees ``chunk``, ``start`` and
  ``stop`` and may only write to buffers (never to outer variables).
  """

  total: Expr
  nchunks: Expr
  chunk: Var
  start: Var
  stop: Var
  body: list[Stmt]
  scope: Scope
  kind: str = "map"  # "map" | "reduce"
  loc: SourceLocation | None = None
  heavy: bool = False  # each iteration contains loops of its own
  work: Expr | None = None  # estimated inner iterations per element (None: one), valid just before the loop
  shared_tile: SharedTilePlan | None = None  # optional GPU __shared__/threadgroup block-tiling plan
  monoidal_tile: MonoidalTilePlan | None = None  # optional GPU SRAM-tiled rescaled-monoid plan (Laws 1, 2, 5)
  warp_reduce: WarpRowReducePlan | None = None  # optional CUDA 1-warp-per-row coalesced reduction plan
  column_reduce: ColumnReducePlan | None = None
  single_thread_blas: bool = False  # switch OpenBLAS/MKL to 1 thread around CPU ParLoop to avoid nested contention


# ---- operators -------------------------------------------------------------
#
# The frontend does not emit the loops of an array operation itself.  It
# emits one of the statements below, whose body is a block of this same IR
# parameterised by index variables; the passes in parakeet.transforms rewrite
# them (fusion, tiling), ``schedule.py`` attaches a target-aware OpSchedule,
# and lowering turns them into the loops above.


class AxisBinding(StrEnum):
  """Hardware execution level assigned to one operator axis by ``schedule.py``."""

  SERIAL = "serial"
  SIMD = "simd"
  CACHE_TILE = "cache_tile"
  THREAD_POOL = "threads"
  GPU_GRID = "gpu_grid"
  GPU_SHARED = "gpu_shared"
  GPU_WARP = "gpu_warp"
  GPU_LANE = "gpu_lane"
  GPU_REG = "gpu_reg"


@dataclass(eq=False)
class OpSchedule:
  """Target-aware execution schedule attached to an operator by ``schedule.py``.

  Cleanly separates *how* hardware executes an operator (axis bindings,
  parallel dispatch, tile mapping) from its dependence semantics (``ordered``,
  associative fold/scan/scatter ops).
  """

  axes: tuple[AxisBinding, ...]
  dispatch: AxisBinding
  reason: str = ""

  @property
  def is_parallel(self) -> bool:
    return self.dispatch in (
      AxisBinding.THREAD_POOL,
      AxisBinding.GPU_GRID,
      AxisBinding.GPU_SHARED,
      AxisBinding.GPU_WARP,
    )


@dataclass(eq=False, slots=True)
class IndexMap(Stmt):
  """Run ``body`` once for every index of ``shape``.

  Unless ``ordered``, the iterations are independent: they may run in any
  order or at the same time, and the body writes nothing but array elements
  no other iteration touches."""

  shape: tuple[Expr, ...]
  index: tuple[Var, ...]
  body: list[Stmt]
  scope: Scope
  ordered: bool = False
  parallel: bool = True  # semantic/schedule mirror updated by schedule.py
  loc: SourceLocation | None = None
  warp_reduce: WarpRowReducePlan | None = None
  schedule: OpSchedule | None = None
  column_reduce: ColumnReducePlan | None = None


@dataclass(eq=False, slots=True)
class Carry:
  """One extra monoid state carried alongside a :class:`Fold` accumulator
  (e.g. the winning index in ``argmin``/``argmax``, running counts/sums in
  online variance / online softmax, or a running output tile in FlashAttention)."""

  result: Var
  value: Expr
  a: Var
  b: Var
  combined: Expr
  init: Expr | None = None


@dataclass(eq=False, slots=True)
class Fold:
  """One accumulator of an :class:`IndexReduce`: ``result = fold(combine, value(idx))``.

  ``combine`` is the block that computes ``combined`` from the accumulator
  ``a`` and the next value ``b``; ``op`` names it when it is an associative
  operation (the fold may then be regrouped across chunks and, for ``add``/``mul``,
  vectorised).  ``carries`` holds zero, one, or many extra monoid states updated
  alongside ``a`` by the same combiner."""

  result: Var
  value: Expr
  a: Var
  b: Var
  combine: list[Stmt]
  combined: Expr
  init: Expr | None = None
  op: str | None = None
  empty: ErrorInfo | None = None  # raised for an empty index space when there is no init
  carries: list[Carry] = field(default_factory=list)


@dataclass(eq=False, slots=True)
class IndexReduce(Stmt):
  """Fold the values ``body`` computes at every index of ``shape`` (in index
  order, unless every fold's ``op`` allows regrouping).

  With ``where`` it is the thesis's *FilterReduce*: ``pre`` runs at every
  index, and only where ``where`` then holds does ``body`` run and its value
  get folded.  Such a reduction always has an ``init``."""

  shape: tuple[Expr, ...]
  index: tuple[Var, ...]
  body: list[Stmt]
  folds: list[Fold]
  scope: Scope
  home: Scope  # owns the temporaries lowering needs
  parallel: bool = False
  loc: SourceLocation | None = None
  pre: list[Stmt] = field(default_factory=list)
  where: Expr | None = None
  schedule: OpSchedule | None = None


@dataclass(eq=False, slots=True)
class IndexFilter(Stmt):
  """The indices in ``[0, n)`` at which ``keep`` holds, in order: allocates
  the int64 buffer ``out`` and sets ``count`` to how many there are."""

  n: Expr
  index: Var
  body: list[Stmt]
  keep: Expr
  out: Var
  count: Var
  scope: Scope
  parallel: bool = False
  loc: SourceLocation | None = None
  schedule: OpSchedule | None = None


@dataclass(eq=False, slots=True)
class IndexExpand(Stmt):
  """Two-pass 1-to-K ragged compaction (flatmap):
  Pass 1 computes ``count`` for each ``index`` in ``[0, n)``, exclusive-scans
  counts into ``offsets`` (length ``n + 1``) with ``total = offsets[n]``,
  allocates each output buffer in ``values`` to length ``total``, and Pass 2
  runs ``emit_body`` for ``emit_index`` in ``[0, count)`` storing each value at
  ``offsets[index] + emit_index``."""

  n: Expr
  index: Var
  count_body: list[Stmt]
  count: Expr
  emit_index: Var
  emit_body: list[Stmt]
  values: list[tuple[Var, Expr]]
  offsets: Var
  total: Var
  count_scope: Scope
  emit_scope: Scope
  parallel: bool = True
  loc: SourceLocation | None = None
  schedule: OpSchedule | None = None


@dataclass(eq=False, slots=True)
class IndexScan(Stmt):
  """A running fold over ``[0, n)``: at every index, in order, the value
  ``body`` computes is folded in, and ``emit`` runs with ``fold.result``
  holding the running value (it usually stores it).  When ``fold.op`` is set
  (associative combiner), chunks may be folded independently first."""

  n: Expr
  index: Var
  body: list[Stmt]
  fold: Fold
  emit: list[Stmt]
  scope: Scope
  parallel: bool = False
  loc: SourceLocation | None = None
  schedule: OpSchedule | None = None


@dataclass(eq=False, slots=True)
class IndexWavefront(Stmt):
  """Causal recurrence over hyperplanes with statically known predecessor offsets."""

  shape: tuple[Expr, ...]
  coords: tuple[Var, ...]
  offsets: tuple[tuple[int, ...], ...]
  predecessors: tuple[tuple[Var, ...], ...]
  boundaries: tuple[tuple[Expr, ...], ...]
  initial: tuple[Expr, ...]
  body: list[Stmt]
  next_vals: tuple[Expr, ...]
  results: tuple[Var, ...]
  scope: Scope
  normal: tuple[int, ...] = (1, 1)
  legacy_edges: bool = False
  band: Expr | None = None
  track_max: bool = False
  max_val: Var | None = None
  best_i: Var | None = None
  best_j: Var | None = None
  loc: SourceLocation | None = None


@dataclass(eq=False, slots=True)
class TileStage:
  """An N-dimensional tile of an input expression (or fused prologue) staged
  into a tile-local buffer before an :class:`IndexTile`'s body runs.

  Works for any number of inputs, any rank, and any axis traversal: ``body``
  computes ``value`` at tile-local coordinates ``index`` over ``shape`` and
  writes into ``buf`` (L1 scratch on CPU, ``__shared__`` / ``threadgroup``
  memory on GPUs)."""

  buf: Var
  shape: tuple[Expr, ...]
  index: tuple[Var, ...]
  body: list[Stmt]
  value: Expr
  scope: Scope


@dataclass(eq=False)
class TileRowFold:
  """Finish a shared score tile by folding each valid row into an ordered partial state."""

  scores: Var
  origin: tuple[Var, Var]
  width: Var
  rows: IndexMap  # same row map as the tile body; ordinary lowering lowers its fold
  tile_config: tuple[int, int, int, int, int]


@dataclass(eq=False)
class ColumnReducePlan:
  """A block cooperatively folds a projected index domain for adjacent outputs."""

  columns: Expr
  column_index: Var
  before: list[Stmt]
  reduce: IndexReduce
  after: list[Stmt]
  partitions: int = 1


@dataclass(eq=False)
class WarpRowStage:
  """One 1-D coalesced warp-reduction stage inside a :class:`WarpRowReducePlan`."""

  before: list[Stmt]
  reduce: IndexReduce
  after: list[Stmt]
  broadcast_vars: list[Var] = field(default_factory=list)


@dataclass(eq=False)
class WarpRowReducePlan:
  """CUDA 1-warp-per-row coalesced row-pipeline plan: 1+ sequential 1-D
  contiguous warp reductions over the same inner axis ``k_dim`` plus an
  optional trailing coalesced 1-D row epilogue ``IndexMap`` over ``k_dim``
  (e.g. fused LayerNorm forward/backward, RMSNorm, Softmax, ``D_i``)."""

  shape: tuple[Expr, ...]
  index: tuple[Var, ...]
  k_dim: Expr
  stages: list[WarpRowStage]
  epilogue: IndexMap | None = None
  pre_checks: list[Check] = field(default_factory=list)
  dim_hints: tuple | None = None  # optional (N_rows_info, K_info) DimInfo pair

  @property
  def reduce(self) -> IndexReduce:
    return self.stages[0].reduce


@dataclass(eq=False)
class SharedTilePlan:
  """GPU ``__shared__`` / ``threadgroup`` block-tiling plan for an N-D
  map-of-reduction (any batch rank, any number of staged prologue inputs,
  arbitrary folds/carries, and arbitrary epilogue).

  Attached to an outer :class:`IndexTile` by :mod:`parakeet.transforms.tiling`
  and preserved onto its lowered :class:`ParLoop` so CUDA and Metal backends
  emit cooperative shared-memory + register-blocked kernels while the CPU
  runs ``ParLoop.body``."""

  shape: tuple[Expr, ...]  # (batch..., M, N)
  index: tuple[Var, ...]  # (b..., i, j)
  before: list[Stmt]  # original map setup statements (for epilogue / mixed deps)
  reduce: IndexReduce  # original inner reduction (1D extent K)
  after: list[Stmt]  # epilogue statements (activation, bias, output stores)
  stages: list[TileStage]  # staged operands/prologues
  stage_sides: tuple[str, ...]  # parallel to stages: "row" | "col" | "k"
  stage_vars: tuple[Var, ...]  # scalar placeholder Vars in mixed_body/mixed_folds
  mixed_body: list[Stmt]  # reduction body with staged expressions replaced by stage_vars
  mixed_folds: list[Fold]  # reduction folds with staged expressions replaced by stage_vars
  has_mixed_loads: bool = False  # True if mixed_body/mixed_folds still contain global Loads
  pre_checks: list[Check] = field(default_factory=list)  # uniform (i,j-invariant) checks from before
  row_fold: TileRowFold | None = None
  dim_hints: tuple | None = None  # optional (M_info, N_info, K_info) DimInfo triple
  stage_align4: tuple[tuple[bool, bool], ...] = ()  # per-stage (align4_when_d0_div4, align4_when_d1_div4)


@dataclass(eq=False)
class MonoidalTilePlan:
  """SRAM-tiled rescaled-monoid execution plan (Laws 1, 2, 5) attached to an
  :class:`IndexTile` / :class:`ParLoop`.

  Unifies single-pass tiled semiring monoids that eliminate ``O(N^2)`` or
  ``O(N*V)`` HBM materialization:

  * ``"flash_monoid"``: 2-level online ``(m, l, O)`` monoid fusing
    ``softmax(score_mod(Q @ K^T, mask)) @ V`` (plus Split-K FlashDecoding
    and general pairwise kernel smoothing).
  * ``"flash_monoid_bwd"``: ``D_i``-recomputed SRAM backward saving only
    ``(Q, K, V, O, lse)`` — zero ``N x N`` HBM.
  * ``"monoid_lse"``: 1-pass contraction + online ``(m, l)`` monoid + optional
    ``O(M)`` target gather (Cut Cross-Entropy / pairwise LogSumExp).
  * ``"cce_bwd"``: SRAM-recomputed linear cross-entropy backward saving only
    ``(H, W, target, lse)`` — zero ``M x V`` HBM.
  """

  kind: str  # "flash_monoid" | "flash_monoid_bwd" | "monoid_lse" | "cce_bwd"
  elt: ScalarType
  batch_shape: tuple[Expr, ...]
  batch_index: tuple[Var, ...]
  m_dim: Expr
  n_dim: Expr
  k_dim: Expr
  d_dim: Expr | None = None
  stages: dict[str, TileStage] = field(default_factory=dict)
  score_op: str = "dot"  # "dot" (sum_k a*b) | "sqdist" (sum_k (a-b)^2)
  score_scale: Expr | None = None
  mask_cond: Expr | None = None
  mask_index_vars: tuple[Var, Var] | None = None
  mask_buf: Var | None = None
  mask_index: Expr | None = None
  mask_fill: Expr | None = None
  tile_false_guard: Expr | None = None
  tile_true_guard: Expr | None = None
  tile_origin_vars: tuple[Var, Var] | None = None
  out_bufs: dict[str, Var] = field(default_factory=dict)
  aux_exprs: dict[str, Expr] = field(default_factory=dict)
  split_k: bool = False


@dataclass(eq=False, slots=True)
class IndexTile(Stmt):
  """Split an N-dimensional index space ``shape`` into tiles of ``tile_shape``.

  Along each axis ``k``:

  * if ``tile_shape[k]`` is an expression ``B``, ``origin[k]`` steps by ``B``
    across ``[0, shape[k])`` and ``extent[k] = min(B, shape[k] - origin[k])``;
  * if ``tile_shape[k] is None``, axis ``k`` is left whole (``origin[k] = 0``,
    ``extent[k] = shape[k]``).

  ``body`` holds ordinary operator IR (including nested :class:`IndexTile`s),
  so multi-level cache blocking, K-tiling, reduction interchange, register
  jamming, and GPU shared-memory tiling are all compositions of one operator.
  """

  shape: tuple[Expr, ...]
  tile_shape: tuple[Expr | None, ...]
  origin: tuple[Var, ...]
  extent: tuple[Var, ...]
  stages: list[TileStage]
  body: list[Stmt]
  scope: Scope
  level: str = "cache"  # "cache" | "shared" | "register"
  parallel: bool = True
  loc: SourceLocation | None = None
  shared_tile: SharedTilePlan | None = None
  monoidal_tile: MonoidalTilePlan | None = None
  schedule: OpSchedule | None = None


@dataclass(eq=False, slots=True)
class ScatterUpdate:
  """One destination channel ``(buf, value, op)`` updated by an :class:`IndexScatter`."""

  buf: Var
  value: Expr
  op: str


@dataclass(eq=False, slots=True)
class IndexScatter(Stmt):
  """Generalized scatter-reduce (``ReduceByIndex`` / histogram / scatter-add):
  for every coordinate ``index`` in ``shape``, evaluate ``body`` and fold
  ``value`` into ``buf[target]`` using associative ``op`` (``"add"``, ``"mul"``,
  ``"min"``, ``"max"``, or ``"assign"``), optionally guarded by ``where``.

  Lowers to thread-privatized partial buffers combined into ``buf`` when
  ``parallel`` and ``dest_size`` fits the privatization budget (works cleanly
  on multi-core CPU, CUDA, and Metal without requiring float/int64 atomics),
  falling back to a sequential loop otherwise."""

  shape: tuple[Expr, ...]
  index: tuple[Var, ...]
  body: list[Stmt]
  dest_size: Expr
  target: Expr
  updates: list[ScatterUpdate]
  scope: Scope
  parallel: bool = True
  loc: SourceLocation | None = None
  where: Expr | None = None
  schedule: OpSchedule | None = None


OPERATORS = (IndexMap, IndexReduce, IndexFilter, IndexExpand, IndexScan, IndexWavefront, IndexTile, IndexScatter)


@dataclass(eq=False, slots=True)
class Check(Stmt):
  """Fail with ``err`` unless ``cond`` holds."""

  cond: Expr
  err: ErrorInfo
  args: tuple[Expr, ...] = ()


@dataclass(eq=False, slots=True)
class Comment(Stmt):
  """Non-executable diagnostic comment preserved in IR dumps and generated C/CUDA/Metal source."""

  text: str


@dataclass(eq=False, slots=True)
class CallSub(Stmt):
  """Invoke an outlined sub-function ``fn.subfunctions[sub_idx]`` with ``args``, writing ``outs``."""

  sub_idx: int
  args: tuple[Expr, ...]
  outs: tuple[Var, ...]
  slot_base: int = -1


# --------------------------------------------------------------------------
# function-level containers
# --------------------------------------------------------------------------


@dataclass(eq=False)
class ArrayParam:
  """How one array crosses the Python/native boundary."""

  buf: Var
  offset: Var
  shape: tuple[Var, ...]
  strides: tuple[Var, ...] | None  # None: Packed layout, all strides derived from shape
  writes: bool = False  # generated code may store into it
  disjoint: bool = False  # proven separate from every other marked argument
  stride_axes: tuple[int, ...] | None = None  # axes whose runtime strides appear in ``strides``


@dataclass(eq=False)
class ArrayResult:
  """Descriptor of an array returned across the native/Python boundary (buffer, offset, shape, strides, dtype)."""

  buf: Expr
  offset: Expr
  shape: tuple[Expr, ...]
  strides: tuple[Expr, ...]
  elt: ScalarType


@dataclass(eq=False)
class Function:
  """Top-level bufferized IR function passed through optimization passes and lowered to C/CUDA/Metal."""

  name: str
  params: list[Var | ArrayParam]
  body: list[Stmt]
  results: list[Expr | ArrayResult]
  scope: Scope
  loc: SourceLocation | None = None
  dim_facts: dict[int, tuple] = field(default_factory=dict)  # shape Var.uid -> (leaf_idx, axis, DimInfo)
  dim_samples: dict[int, int] = field(default_factory=dict)  # planning estimates, never emitted as constants
  order_guards: list = field(default_factory=list)
  dim_guards: set[tuple] = field(default_factory=set)  # relied-upon (leaf_idx, axis, DimInfo) guards
  subfunctions: list[Function] = field(default_factory=list)
  disjoint_var_params: set[int] = field(
    default_factory=set
  )  # BufType Var.uids proven disjoint across all CallSub sites

  @property
  def disjoint_params(self):
    res = {p.buf.uid for p in self.params if isinstance(p, ArrayParam) and p.disjoint}
    if self.disjoint_var_params:
      res |= self.disjoint_var_params
    return res


# --------------------------------------------------------------------------
# traversal helpers
# --------------------------------------------------------------------------


def sub_blocks(s: Stmt) -> tuple[list[Stmt], ...]:
  t = type(s)
  if (
    t is Assign
    or t is Store
    or t is Alloc
    or t is Check
    or t is ReleaseScope
    or t is Comment
    or t is Incref
    or t is Release
    or t is CallSub
    or t is Break
    or t is Continue
  ):
    return ()
  if (
    t is IndexMap
    or t is ForRange
    or t is ParLoop
    or t is While
    or t is IndexFilter
    or t is IndexScatter
    or t is IndexWavefront
  ):
    return (s.body,)  # type: ignore[union-attr]
  if t is If:
    return (s.then, s.orelse)  # type: ignore[union-attr]
  if t is IndexReduce:
    return (s.pre, s.body, *[f.combine for f in s.folds])  # type: ignore[union-attr]
  if t is IndexTile:
    blks = [st.body for st in s.stages]  # type: ignore[union-attr]
    if s.monoidal_tile is not None:  # type: ignore[union-attr]
      blks.extend(st.body for st in s.monoidal_tile.stages.values())  # type: ignore[union-attr]
    blks.append(s.body)  # type: ignore[union-attr]
    return tuple(blks)
  if t is IndexScan:
    return (s.body, s.fold.combine, s.emit)  # type: ignore[union-attr]
  if t is IndexExpand:
    return (s.count_body, s.emit_body)  # type: ignore[union-attr]
  if isinstance(s, If):
    return (s.then, s.orelse)
  if isinstance(s, (ForRange, While, ParLoop, IndexMap, IndexFilter, IndexScatter, IndexWavefront)):
    return (s.body,)
  if isinstance(s, IndexTile):
    blks = [st.body for st in s.stages]
    if s.monoidal_tile is not None:
      blks.extend(st.body for st in s.monoidal_tile.stages.values())
    blks.append(s.body)
    return tuple(blks)
  if isinstance(s, IndexReduce):
    return (s.pre, s.body, *[f.combine for f in s.folds])
  if isinstance(s, IndexScan):
    return (s.body, s.fold.combine, s.emit)
  if isinstance(s, IndexExpand):
    return (s.count_body, s.emit_body)
  return ()


def stmt_exprs(s: Stmt) -> tuple[Expr, ...]:
  """Expressions *read* directly by ``s`` (not by nested blocks)."""
  t = type(s)
  if t is Assign:
    return (s.value,)  # type: ignore[union-attr]
  if t is Store:
    return (s.buf, s.index, s.value)  # type: ignore[union-attr]
  if t is Alloc:
    return (s.count,)  # type: ignore[union-attr]
  if t is IndexMap:
    return s.shape  # type: ignore[union-attr]
  if t is Check:
    return (s.cond, *s.args)  # type: ignore[union-attr]
  if t is ReleaseScope or t is Comment or t is Release or t is Break or t is Continue or t is While:
    return ()
  if t is If:
    return (s.cond,)  # type: ignore[union-attr]
  if t is ForRange:
    return (s.start, s.stop, s.step)  # type: ignore[union-attr]
  if t is IndexReduce:
    out: list[Expr] = list(s.shape)  # type: ignore[union-attr]
    if s.where is not None:  # type: ignore[union-attr]
      out.append(s.where)  # type: ignore[union-attr]
    for f in s.folds:  # type: ignore[union-attr]
      out.append(f.value)
      out.append(f.combined)
      if f.init is not None:
        out.append(f.init)
      for c in f.carries:
        out.append(c.value)
        out.append(c.combined)
    return tuple(out)
  if t is CallSub:
    return s.args  # type: ignore[union-attr]
  if t is ParLoop:
    return (s.total, s.nchunks)  # type: ignore[union-attr]
  if t is Incref:
    return (s.buf,)  # type: ignore[union-attr]
  if isinstance(s, Assign):
    return (s.value,)
  if isinstance(s, Store):
    return (s.buf, s.index, s.value)
  if isinstance(s, If):
    return (s.cond,)
  if isinstance(s, ForRange):
    return (s.start, s.stop, s.step)
  if isinstance(s, Alloc):
    return (s.count,)
  if isinstance(s, Incref):
    return (s.buf,)
  if isinstance(s, ParLoop):
    return (s.total, s.nchunks)
  if isinstance(s, Check):
    return (s.cond, *s.args)
  if isinstance(s, CallSub):
    return s.args
  if isinstance(s, IndexMap):
    return s.shape
  if isinstance(s, IndexScatter):
    return (
      *s.shape,
      s.dest_size,
      s.target,
      *(e for u in s.updates for e in (u.buf, u.value)),
      *(() if s.where is None else (s.where,)),
    )
  if isinstance(s, IndexTile):
    out = list(s.shape) + [d for d in s.tile_shape if d is not None]
    for st in s.stages:
      out.extend(st.shape)
      out.append(st.value)
    mp = s.monoidal_tile
    if mp is not None:
      out.extend(mp.batch_shape)
      out.extend((mp.m_dim, mp.n_dim, mp.k_dim))
      if mp.d_dim is not None:
        out.append(mp.d_dim)
      for st in mp.stages.values():
        out.extend(st.shape)
        out.append(st.value)
      for opt_e in (
        mp.score_scale,
        mp.mask_cond,
        mp.mask_buf,
        mp.mask_index,
        mp.mask_fill,
        mp.tile_false_guard,
        mp.tile_true_guard,
      ):
        if opt_e is not None:
          out.append(opt_e)
      out.extend(mp.out_bufs.values())
      out.extend(mp.aux_exprs.values())
    return tuple(out)
  if isinstance(s, IndexFilter):
    return (s.n, s.keep)
  if isinstance(s, IndexExpand):
    return (s.n, s.count, *(val for _, val in s.values))
  if isinstance(s, IndexScan):
    f = s.fold
    out = [s.n, f.value, f.combined] + ([f.init] if f.init is not None else [])
    for c in f.carries:
      out += [c.value, c.combined] + ([c.init] if c.init is not None else [])
    return tuple(out)
  if isinstance(s, IndexWavefront):
    return (
      *s.shape,
      *(e for boundary in s.boundaries for e in boundary),
      *s.initial,
      *s.next_vals,
      *(() if s.band is None else (s.band,)),
    )
  if isinstance(s, IndexReduce):
    out = list(s.shape) + ([s.where] if s.where is not None else [])
    for f in s.folds:
      out += [f.value, f.combined] + ([f.init] if f.init is not None else [])
      for c in f.carries:
        out += [c.value, c.combined]
    return tuple(out)
  return ()


def stmt_defs(s: Stmt) -> tuple[Var, ...]:
  """Variables written directly by ``s``."""
  if isinstance(s, Assign):
    return (s.var,)
  if isinstance(s, ForRange):
    return (s.var,)
  if isinstance(s, Alloc):
    return (s.var,)
  if isinstance(s, Release):
    return (s.var,)
  if isinstance(s, CallSub):
    return s.outs
  if isinstance(s, ParLoop):
    return (s.chunk, s.start, s.stop)
  if isinstance(s, IndexMap):
    return s.index
  if isinstance(s, IndexScatter):
    return s.index
  if isinstance(s, IndexTile):
    defs: list[Var] = [*s.origin, *s.extent]
    seen_uids = {v.uid for v in defs}

    def _add_def(v: Var) -> None:
      if v.uid not in seen_uids:
        seen_uids.add(v.uid)
        defs.append(v)

    for st in s.stages:
      _add_def(st.buf)
      for v in st.index:
        _add_def(v)
    mp = s.monoidal_tile
    if mp is not None:
      for v in mp.batch_index:
        _add_def(v)
      if mp.mask_index_vars is not None:
        for v in mp.mask_index_vars:
          _add_def(v)
      if mp.tile_origin_vars is not None:
        for v in mp.tile_origin_vars:
          _add_def(v)
      for st in mp.stages.values():
        _add_def(st.buf)
        for v in st.index:
          _add_def(v)
    return tuple(defs)
  if isinstance(s, IndexFilter):
    return (s.index, s.out, s.count)
  if isinstance(s, IndexExpand):
    return (s.index, s.emit_index, s.offsets, s.total, *(buf for buf, _ in s.values))
  if isinstance(s, IndexScan):
    defs = [s.index, s.fold.result, s.fold.a, s.fold.b]
    for c in s.fold.carries:
      defs.extend((c.result, c.a, c.b))
    return tuple(defs)
  if isinstance(s, IndexWavefront):
    extra = (s.max_val, s.best_i, s.best_j) if s.track_max and s.max_val is not None else ()
    return (
      *s.coords,
      *(v for fields in s.predecessors for v in fields),
      *s.results,
      *(v for v in extra if v is not None),
    )
  if isinstance(s, IndexReduce):
    defs = list(s.index)
    for f in s.folds:
      defs.extend((f.result, f.a, f.b))
      for c in f.carries:
        defs.extend((c.result, c.a, c.b))
    return tuple(defs)
  return ()


def walk_stmts(block: list[Stmt]) -> Iterator[Stmt]:
  for s in block:
    yield s
    t = type(s)
    if (
      t is Assign
      or t is Store
      or t is Alloc
      or t is Check
      or t is ReleaseScope
      or t is Comment
      or t is Incref
      or t is Release
      or t is CallSub
      or t is Break
      or t is Continue
    ):
      continue
    if (
      t is IndexMap
      or t is ForRange
      or t is ParLoop
      or t is While
      or t is IndexFilter
      or t is IndexScatter
      or t is IndexWavefront
    ):
      if s.body:  # type: ignore[union-attr]
        yield from walk_stmts(s.body)  # type: ignore[union-attr]
    elif t is If:
      if s.then:  # type: ignore[union-attr]
        yield from walk_stmts(s.then)  # type: ignore[union-attr]
      if s.orelse:  # type: ignore[union-attr]
        yield from walk_stmts(s.orelse)  # type: ignore[union-attr]
    elif t is IndexReduce:
      if s.pre:  # type: ignore[union-attr]
        yield from walk_stmts(s.pre)  # type: ignore[union-attr]
      if s.body:  # type: ignore[union-attr]
        yield from walk_stmts(s.body)  # type: ignore[union-attr]
      for f in s.folds:  # type: ignore[union-attr]
        if f.combine:
          yield from walk_stmts(f.combine)
    elif t is IndexTile:
      for st in s.stages:  # type: ignore[union-attr]
        if st.body:
          yield from walk_stmts(st.body)
      if s.monoidal_tile is not None:  # type: ignore[union-attr]
        for st in s.monoidal_tile.stages.values():  # type: ignore[union-attr]
          if st.body:
            yield from walk_stmts(st.body)
      if s.body:  # type: ignore[union-attr]
        yield from walk_stmts(s.body)  # type: ignore[union-attr]
    elif t is IndexScan:
      if s.body:  # type: ignore[union-attr]
        yield from walk_stmts(s.body)  # type: ignore[union-attr]
      if s.fold.combine:  # type: ignore[union-attr]
        yield from walk_stmts(s.fold.combine)  # type: ignore[union-attr]
      if s.emit:  # type: ignore[union-attr]
        yield from walk_stmts(s.emit)  # type: ignore[union-attr]
    elif t is IndexExpand:
      if s.count_body:  # type: ignore[union-attr]
        yield from walk_stmts(s.count_body)  # type: ignore[union-attr]
      if s.emit_body:  # type: ignore[union-attr]
        yield from walk_stmts(s.emit_body)  # type: ignore[union-attr]
    else:
      for b in sub_blocks(s):
        if b:
          yield from walk_stmts(b)


# --------------------------------------------------------------------------
# pretty printer (for ``Specialization.ir`` / debugging)
# --------------------------------------------------------------------------

_INFIX = {
    "add": "+", "sub": "-", "mul": "*", "div": "/", "floordiv": "//", "mod": "%",
    "eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">=",
    "and": "and", "or": "or", "bitand": "&", "bitor": "|", "bitxor": "^",
    "lshift": "<<", "rshift": ">>", "pow": "**",
}  # fmt: skip


def fmt_expr(e: Expr) -> str:
  if isinstance(e, Const):
    return repr(e.value)
  if isinstance(e, Var):
    return e.name
  if isinstance(e, Prim):
    if e.op in _INFIX and len(e.args) == 2:
      return f"({fmt_expr(e.args[0])} {_INFIX[e.op]} {fmt_expr(e.args[1])})"
    return f"{e.op}({', '.join(map(fmt_expr, e.args))})"
  if isinstance(e, Cast):
    return f"{e.type.name}({fmt_expr(e.arg)})"
  if isinstance(e, Load):
    return f"{e.buf.name}[{fmt_expr(e.index)}]"
  if isinstance(e, RtCall):
    return f"@{e.name}({', '.join(map(fmt_expr, e.args))})"
  if isinstance(e, Null):
    return "NULL"
  return repr(e)


def fmt_block(block: list[Stmt], indent: int = 1) -> list[str]:
  pad = "    " * indent
  out: list[str] = []
  for s in block:
    if isinstance(s, Assign):
      out.append(f"{pad}{s.var.name}: {s.var.type} = {fmt_expr(s.value)}")
    elif isinstance(s, Store):
      op = f" {s.atomic}= /*atomic*/ " if s.atomic else " = "
      out.append(f"{pad}{s.buf.name}[{fmt_expr(s.index)}]{op}{fmt_expr(s.value)}")
    elif isinstance(s, If):
      out.append(f"{pad}if {fmt_expr(s.cond)}:")
      out += fmt_block(s.then, indent + 1) or [f"{pad}    pass"]
      if s.orelse:
        out.append(f"{pad}else:")
        out += fmt_block(s.orelse, indent + 1)
    elif isinstance(s, ForRange):
      tag = "  # simd" if s.simd else ""
      out.append(f"{pad}for {s.var.name} in range({fmt_expr(s.start)}, {fmt_expr(s.stop)}, {fmt_expr(s.step)}):{tag}")
      out += fmt_block(s.body, indent + 1) or [f"{pad}    pass"]
    elif isinstance(s, While):
      out.append(f"{pad}while True:")
      out += fmt_block(s.body, indent + 1) or [f"{pad}    pass"]
    elif isinstance(s, Break):
      out.append(f"{pad}break")
    elif isinstance(s, Continue):
      out.append(f"{pad}continue")
    elif isinstance(s, Alloc):
      z = ", zeroed" if s.zero else ""
      st = ", stack" if s.stack else ""
      out.append(f"{pad}{s.var.name} = alloc({s.var.type.elt}, {fmt_expr(s.count)}{z}{st})")
    elif isinstance(s, Incref):
      out.append(f"{pad}incref({fmt_expr(s.buf)})")
    elif isinstance(s, Release):
      out.append(f"{pad}release({s.var.name})")
    elif isinstance(s, ReleaseScope):
      if s.scope.owned:
        out.append(f"{pad}release({', '.join(v.name for v in s.scope.owned)})")
    elif isinstance(s, ParLoop):
      out.append(
        f"{pad}parallel[{s.kind}] for {s.chunk.name}, ({s.start.name}, {s.stop.name}) "
        f"in chunks({fmt_expr(s.total)}, n={fmt_expr(s.nchunks)}):"
      )
      out += fmt_block(s.body, indent + 1) or [f"{pad}    pass"]
    elif isinstance(s, IndexMap):
      how = "ordered " if s.ordered else ("" if s.parallel else "nested ")
      out.append(f"{pad}{how}map {', '.join(v.name for v in s.index)} over ({', '.join(map(fmt_expr, s.shape))}):")
      out += fmt_block(s.body, indent + 1) or [f"{pad}    pass"]
    elif isinstance(s, IndexTile):
      how = "parallel " if s.parallel else ""
      tiles = ", ".join("*" if d is None else fmt_expr(d) for d in s.tile_shape)
      coords = ", ".join(f"({o.name}:{e.name})" for o, e in zip(s.origin, s.extent))
      out.append(f"{pad}{how}tile[{s.level}] {coords} over ({', '.join(map(fmt_expr, s.shape))}) by ({tiles}):")
      for st in s.stages:
        out.append(
          f"{pad}    stage {st.buf.name}[{', '.join(v.name for v in st.index)}] over ({', '.join(map(fmt_expr, st.shape))}):"
        )
        out += fmt_block(st.body, indent + 2)
        out.append(f"{pad}        = {fmt_expr(st.value)}")
      out += fmt_block(s.body, indent + 1) or [f"{pad}    pass"]
    elif isinstance(s, IndexReduce):
      how = "parallel " if s.parallel else ""
      out.append(f"{pad}{how}reduce {', '.join(v.name for v in s.index)} over ({', '.join(map(fmt_expr, s.shape))}):")
      out += fmt_block(s.pre, indent + 1)
      if s.where is not None:
        out.append(f"{pad}    where {fmt_expr(s.where)}:")
      out += fmt_block(s.body, indent + (1 if s.where is None else 2))
      for f in s.folds:
        init = "" if f.init is None else f", init={fmt_expr(f.init)}"
        if f.carries:
          lhs = ", ".join([f.result.name, *(c.result.name for c in f.carries)])
          vals = ", ".join([fmt_expr(f.value), *(fmt_expr(c.value) for c in f.carries)])
          how = f.op or f"lambda ({f.a.name}, ...), ({f.b.name}, ...): ({fmt_expr(f.combined)}, ...)"
          out.append(f"{pad}    {lhs} = fold({how}, ({vals}){init})")
        else:
          if f.op is not None and not f.combine:
            how = f.op
          else:
            how = f"lambda {f.a.name}, {f.b.name}: {fmt_expr(f.combined)}"
          out.append(f"{pad}    {f.result.name}: {f.result.type} = fold({how}, {fmt_expr(f.value)}{init})")
        if f.op is None or f.combine:
          out += fmt_block(f.combine, indent + 2)
    elif isinstance(s, IndexScan):
      how, f = "parallel " if s.parallel else "", s.fold
      out.append(f"{pad}{how}scan {s.index.name} over ({fmt_expr(s.n)}):")
      out += fmt_block(s.body, indent + 1)
      init = "" if f.init is None else f", init={fmt_expr(f.init)}"
      out.append(
        f"{pad}    {f.result.name}: {f.result.type} = "
        f"fold(lambda {f.a.name}, {f.b.name}: {fmt_expr(f.combined)}, {fmt_expr(f.value)}{init})"
      )
      out += fmt_block(f.combine, indent + 2)
      out += fmt_block(s.emit, indent + 1)
    elif isinstance(s, IndexFilter):
      how = "parallel " if s.parallel else ""
      out.append(f"{pad}{how}filter {s.index.name} over ({fmt_expr(s.n)}):")
      out += fmt_block(s.body, indent + 1)
      out.append(f"{pad}    {s.out.name}, {s.count.name} = keep({s.index.name}, where={fmt_expr(s.keep)})")
    elif isinstance(s, IndexExpand):
      how = "parallel " if s.parallel else ""
      outs = ", ".join(b.name for b, _ in s.values) or "()"
      out.append(f"{pad}{how}expand {s.index.name} over ({fmt_expr(s.n)}) -> ({outs}), {s.offsets.name}:")
      out += fmt_block(s.count_body, indent + 1)
      out.append(f"{pad}    count = {fmt_expr(s.count)}")
      if s.values:
        out.append(f"{pad}    emit {s.emit_index.name} in range(count):")
        out += fmt_block(s.emit_body, indent + 2)
        for buf, val in s.values:
          out.append(
            f"{pad}        {buf.name}[{s.offsets.name}[{s.index.name}] + {s.emit_index.name}] = {fmt_expr(val)}"
          )
    elif isinstance(s, IndexWavefront):
      bstr = "" if s.band is None else f", band={fmt_expr(s.band)}"
      coords = ", ".join(v.name for v in s.coords)
      shape = ", ".join(map(fmt_expr, s.shape))
      out.append(f"{pad}wavefront ({coords}) over ({shape}{bstr}) offsets={s.offsets}:")
      out += fmt_block(s.body, indent + 1)
      res_s = ", ".join(v.name for v in s.results)
      nxt_s = ", ".join(fmt_expr(v) for v in s.next_vals)
      out.append(f"{pad}    ({res_s}) = step({nxt_s})")
    elif isinstance(s, IndexScatter):
      how = "parallel " if s.parallel else ""
      out.append(
        f"{pad}{how}scatter[{','.join(u.op for u in s.updates)}] {', '.join(v.name for v in s.index)} over ({', '.join(map(fmt_expr, s.shape))}):"
      )
      out += fmt_block(s.body, indent + 1)
      guard = "" if s.where is None else f" if {fmt_expr(s.where)}"
      for u in s.updates:
        out.append(f"{pad}    {u.buf.name}[{fmt_expr(s.target)}] {u.op}= {fmt_expr(u.value)}{guard}")
    elif isinstance(s, Check):
      out.append(f"{pad}check {fmt_expr(s.cond)}  # else {s.err.exc}: {s.err.fmt}")
    elif isinstance(s, CallSub):
      lhs = ", ".join(v.name for v in s.outs)
      rhs = ", ".join(fmt_expr(a) for a in s.args)
      out.append(f"{pad}{lhs} = call_sub[{s.sub_idx}]({rhs})" if lhs else f"{pad}call_sub[{s.sub_idx}]({rhs})")
    elif isinstance(s, Comment):
      out.append(f"{pad}# {s.text}")
    else:  # pragma: no cover
      out.append(f"{pad}{s!r}")
  return out


def fmt_function(fn: Function) -> str:
  lines: list[str] = []
  for idx, sub in enumerate(fn.subfunctions):
    sub_params = ", ".join(f"{p.name}: {p.type}" for p in sub.params)
    lines.append(f"def sub_{idx}({sub_params}):")
    lines += fmt_block(sub.body)
    sub_res = ", ".join(fmt_expr(r) for r in sub.results) if sub.results else "None"
    lines.append(f"    return {sub_res}")
    lines.append("")
  params = []
  for p in fn.params:
    if isinstance(p, ArrayParam):
      params.append(f"{p.buf.name}: array[{p.buf.type.elt}, {len(p.shape)}d]")
    else:
      params.append(f"{p.name}: {p.type}")
  lines.append(f"def {fn.name}({', '.join(params)}):")
  lines += fmt_block(fn.body)
  res = []
  for r in fn.results:
    if isinstance(r, ArrayResult):
      res.append(f"array({fmt_expr(r.buf)}, shape=({', '.join(map(fmt_expr, r.shape))}))")
    else:
      res.append(fmt_expr(r))
  lines.append(f"    return {', '.join(res) if res else 'None'}")
  return "\n".join(lines)


__all__ = [n for n in dir() if n[0].isupper()] + [
    "children", "walk_expr", "walk_stmts", "sub_blocks", "stmt_exprs", "stmt_defs",
    "is_trivial", "same", "fmt_expr", "fmt_block", "fmt_function",
]  # fmt: skip
_ = (Bool, Int64)
