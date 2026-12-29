"""5-Op Value-Level SSA IR for Parakeet.

Separates **data-dependence topology** (5 value-level SSA primitives) from
**algebraic combiners** (:class:`~parakeet.syntax.ir.Fold` + :class:`~parakeet.syntax.ir.Carry`)
and **locality schedules** (:class:`IndexTileHint`):

1. :class:`Map` — 0-dependence N-D grid reading tensors via :class:`TensorGet`.
2. :class:`Reduce` — N-D collapse parameterized by any ``Fold`` + ``Carry``.
3. :class:`Recur` — causal N-D recurrence unifying ``IndexScan`` (1D, offset
   ``((-1,),)``) and ``IndexWavefront`` (multi-field DP, boundaries, diagonal band).
4. :class:`Expand` — two-pass lock-free 1-to-K ragged expansion (with
   ``is_filter=True`` for 0/1 boolean compaction).
5. :class:`Scatter` — indexed accumulation parameterized by a ``Fold`` op,
   with mandatory ``ordered=True`` for ``op="assign"`` updates.

Views and mutations are functional SSA value updates (:class:`SliceView`,
:class:`SetItem`, :class:`SetSlice`) lowered to minimal in-place / copy-on-write
buffers during late :mod:`parakeet.ssa.bufferize`.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from ..errors import SourceLocation
from ..ndtypes import BufType, Int64, ScalarType
from ..syntax import ir

# ---------------------------------------------------------------------------
# Helpers for normalizing integer dimensions / coordinates
# ---------------------------------------------------------------------------


def _as_dim_expr(d: ir.Expr | int) -> ir.Expr:
  if isinstance(d, int) and not isinstance(d, bool):
    return ir.Const(d, Int64)
  return d  # type: ignore[return-value]


def _as_dim_tuple(dims: tuple[ir.Expr | int, ...] | list[ir.Expr | int]) -> tuple[ir.Expr, ...]:
  return tuple(_as_dim_expr(d) for d in dims)


# ---------------------------------------------------------------------------
# Types & SSA Values
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TensorType:
  """Value-level N-D tensor type: element dtype plus symbolic/constant shape."""

  dtype: ScalarType
  shape: tuple[ir.Expr, ...]

  def __init__(self, dtype: ScalarType, shape: tuple[ir.Expr | int, ...] | list[ir.Expr | int]) -> None:
    if not isinstance(dtype, ScalarType):
      raise TypeError(f"TensorType dtype must be a ScalarType, got {type(dtype).__name__}")
    object.__setattr__(self, "dtype", dtype.strong)
    object.__setattr__(self, "shape", _as_dim_tuple(shape))

  @property
  def ndim(self) -> int:
    return len(self.shape)

  @property
  def rank(self) -> int:
    return len(self.shape)

  @property
  def elt(self) -> ScalarType:
    return self.dtype

  def same_type(self, other: object) -> bool:
    if not isinstance(other, TensorType):
      return False
    if self.dtype is not other.dtype or len(self.shape) != len(other.shape):
      return False
    return all(ir.same(a, b) for a, b in zip(self.shape, other.shape))

  def __repr__(self) -> str:
    dims = ", ".join(fmt_ssa_expr(d) for d in self.shape)
    return f"tensor[{self.dtype}, ({dims})]"


ValueType = ScalarType | TensorType | BufType
"""Union of types carried by an SSA :class:`Val` (scalar, value-level tensor, or low-level buffer)."""


class Val(ir.Expr):
  """Single-assignment SSA value (scalar or value-level tensor).

  Subclasses :class:`~parakeet.syntax.ir.Expr` so scalar SSA values can be used
  directly inside scalar arithmetic trees (:class:`~parakeet.syntax.ir.Prim`,
  :class:`~parakeet.syntax.ir.Cast`, etc.). Identity and hashing follow unique
  ``uid`` (matching :class:`~parakeet.syntax.ir.Var`).
  """

  __slots__ = ("name", "ty", "uid")
  _counter = 0

  def __init__(self, name: str, ty: ValueType) -> None:
    Val._counter += 1
    self.uid = Val._counter
    self.name = name
    self.ty = ty
    self.type = ty  # type: ignore[assignment]

  @property
  def is_tensor(self) -> bool:
    return isinstance(self.ty, TensorType)

  @property
  def is_scalar(self) -> bool:
    return isinstance(self.ty, ScalarType)

  @property
  def dtype(self) -> ScalarType:
    if isinstance(self.ty, TensorType):
      return self.ty.dtype
    if isinstance(self.ty, BufType):
      return self.ty.elt
    return self.ty

  def __hash__(self) -> int:
    return hash(self.uid)

  def __eq__(self, other: object) -> bool:
    return self is other

  def __repr__(self) -> str:
    return f"%{self.name}_{self.uid}"


# ---------------------------------------------------------------------------
# Value-level tensor indexing expression
# ---------------------------------------------------------------------------


class TensorGet(ir.Expr):
  """Pure value-level N-D element read ``tensor[c0, ..., ck]``."""

  __slots__ = ("tensor", "coords")

  def __init__(self, tensor: Val, coords: tuple[ir.Expr | int, ...] | list[ir.Expr | int]) -> None:
    self.tensor = tensor
    self.coords = _as_dim_tuple(coords)
    self.type = tensor.dtype

  def __repr__(self) -> str:
    cs = ", ".join(fmt_ssa_expr(c) for c in self.coords)
    return f"{self.tensor!r}[{cs}]"


# ---------------------------------------------------------------------------
# Schedule Annotation (post-AD, pre-bufferize)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IndexTileHint:
  """Post-AD locality schedule hint attached to an SSA op without altering value semantics."""

  tile_shape: tuple[ir.Expr | int | None, ...]
  stages: tuple[str, ...] = ()
  monoidal_tile: str | None = None


# ---------------------------------------------------------------------------
# SSA Statements
# ---------------------------------------------------------------------------


class Stmt:
  """Base class for all statements in the 5-op value-level SSA IR."""

  __slots__ = ()


# ---- The 5 Core Value-Level SSA Ops ---------------------------------------


@dataclass(eq=False, slots=True)
class Map(Stmt):
  """Evaluate an independent body at every coordinate of an N-dimensional box, producing one or more output tensors.

  Each coordinate ``indices = (i_0, ..., i_{k-1})`` in ``0 <= i_d < shape[d]``
  runs ``body`` independently and yields one scalar per output tensor in
  ``results``. Inputs are read purely through :class:`TensorGet` rather than raw
  buffer pointers.

  Examples of user code that lower to ``Map``: element-wise ufuncs
  (``a + b * c``), broadcasts (``x[:, None] - y[None, :]``), transposes,
  slices, ``par.map``, ``par.imap``, and independent comprehensions.

  Attributes:
    shape: Extent of each axis of the iteration grid (symbolic or constant ``int64``).
    indices: Loop coordinate variables bound to ``0 <= indices[d] < shape[d]`` inside ``body``.
    body: Local SSA statements evaluated at each coordinate (may contain nested ``Reduce`` or scalar control flow).
    results: Output tensor :class:`Val` nodes defined by this ``Map`` (one per entry in ``yields``).
    yields: Scalar expressions evaluated at the end of ``body`` that become ``results[k][indices]``.
    ordered: When ``True``, iterations must execute sequentially in lexicographic index order.
    parallel: Hint indicating whether the coordinate grid may execute in parallel.
    schedule_hint: Optional locality/tiling schedule hint attached before bufferization.
    loc: Optional Python source location for diagnostics and runtime error notes.
  """

  shape: tuple[ir.Expr, ...]
  indices: tuple[ir.Var, ...]
  body: list[Stmt]
  results: tuple[Val, ...]
  yields: tuple[ir.Expr, ...] = ()
  ordered: bool = False
  parallel: bool = True
  schedule_hint: IndexTileHint | None = None
  op_schedule: ir.OpSchedule | None = None
  loc: SourceLocation | None = None

  def __post_init__(self) -> None:
    self.shape = _as_dim_tuple(self.shape)
    self.indices = tuple(self.indices)
    self.results = tuple(self.results)
    self.yields = tuple(self.yields)


@dataclass(eq=False, slots=True)
class Reduce(Stmt):
  """Collapse an N-dimensional coordinate grid into one or more scalar summaries using associative or ordered folds.

  At each coordinate ``indices`` in ``shape``, ``pre`` runs first. If ``where``
  is present and evaluates to ``False``, that coordinate is skipped (filtered
  reduction); otherwise ``body`` runs and each :class:`~parakeet.syntax.ir.Fold`
  combines its element value (plus any extra :class:`~parakeet.syntax.ir.Carry`
  states) into the running accumulator.

  Examples of user code that lower to ``Reduce``: ``np.sum``, ``np.mean``,
  ``np.max``, ``np.argmin`` (value + winning index carry), ``np.var`` (Welford
  monoid), online ``softmax`` / ``logsumexp``, matrix multiplication inner dot
  products, and ``par.reduce`` / ``par.fold``.

  Attributes:
    shape: Extent of each reduced axis.
    indices: Coordinate variables bound over ``shape`` inside ``pre`` and ``body``.
    folds: One or more :class:`~parakeet.syntax.ir.Fold` accumulators (each may carry auxiliary state via ``carries``).
    body: Statements evaluated for every active coordinate to compute fold inputs.
    results: Scalar SSA :class:`Val` outputs (each fold's primary result followed by its carry results).
    where: Optional boolean mask expression evaluated after ``pre``; elements with ``where == False`` are excluded.
    pre: Statements executed unconditionally at every coordinate before evaluating ``where``.
    parallel: Whether the reduction may execute as a parallel tree reduction (requires associative folds).
    schedule_hint: Optional locality/tiling hint attached before bufferization.
    loc: Optional Python source location.
  """

  shape: tuple[ir.Expr, ...]
  indices: tuple[ir.Var, ...]
  folds: tuple[ir.Fold, ...]
  body: list[Stmt]
  results: tuple[Val, ...]
  where: ir.Expr | None = None
  pre: list[Stmt] = field(default_factory=list)
  parallel: bool = False
  schedule_hint: IndexTileHint | None = None
  op_schedule: ir.OpSchedule | None = None
  loc: SourceLocation | None = None

  def __post_init__(self) -> None:
    self.shape = _as_dim_tuple(self.shape)
    self.indices = tuple(self.indices)
    self.folds = tuple(self.folds)
    self.results = tuple(self.results)


@dataclass(eq=False, slots=True)
class RecurInitRegion:
  """Boundary initial values supplied to :class:`Recur` when a predecessor coordinate falls outside the grid.

  Attributes:
    values: One boundary scalar expression per recurrence state field.
    body: Optional setup statements evaluated when computing ``values``.
  """

  values: tuple[ir.Expr, ...]
  body: list[Stmt] = field(default_factory=list)

  def __post_init__(self) -> None:
    self.values = tuple(self.values)


@dataclass(eq=False, slots=True)
class Recur(Stmt):
  """Compute a causal recurrence over a 1-D sequence or an N-dimensional grid where each cell depends on earlier cells.

  At each coordinate ``coord`` in ``shape``, the recurrence reads previously
  computed state values at ``coord + offsets[k]`` (falling back to
  ``init_regions`` when a predecessor lies outside ``[0, shape)``), executes
  ``step_body``, and produces the new cell state ``next_vals``.

  Because the dependency offsets are statically known and acyclic, the compiler
  chooses the fastest parallel lowering automatically:

  * **1-D single-step prefix scan** (``len(shape) == 1`` and ``offsets == ((-1,),)``,
    e.g. ``np.cumsum``, ``par.scan``, 1st-order IIR ``lfilter``, or linear
    state-space recurrences): lowers to :class:`~parakeet.syntax.ir.IndexScan`,
    which uses a 3-stage parallel prefix scan (chunk summary -> scan summaries
    -> apply carry) whenever the combiner is associative or affine. Scanning
    along one axis of an N-D array wraps this 1-D ``Recur`` inside an outer
    :class:`Map` over the remaining batch axes.
  * **N-D causal recurrence / dynamic programming** (e.g. Smith-Waterman,
    Needleman-Wunsch, ``par.wavefront``, or 3-D Gauss-Seidel stencils with
    offsets like ``((-1, 0), (0, -1), (-1, -1))``): lowers to
    :class:`~parakeet.syntax.ir.IndexWavefront`, sweeping parallel hyperplanes
    (anti-diagonals in 2-D) in rolling memory without allocating the full grid.

  Attributes:
    shape: Extent of each causal axis of the recurrence domain.
    indices: Coordinate variables bound to the current cell ``(i_0, ..., i_{d-1})``.
    offsets: Strictly causal displacement vectors to predecessor cells (e.g. ``((-1,),)`` for 1-D scan or ``((-1, 0), (0, -1), (-1, -1))`` for 2-D DP).
    fields: Scalar dtype of each state field carried from cell to cell.
    init_regions: Boundary values used when a predecessor coordinate falls outside the domain (or along a band edge).
    step_body: Statements executed at each cell to compute ``next_vals`` from ``predecessors`` and input tensors.
    results: Output SSA :class:`Val` nodes (either full-grid tensors or final corner scalars, one per state field).
    band: Optional diagonal half-width restricting 2-D evaluation to ``|i - j| <= band``.
    predecessors: Nested tuple ``predecessors[k][f]`` of scalar variables holding state field ``f`` loaded from ``coord + offsets[k]``.
    next_vals: Scalar expressions producing the updated state for each field at ``indices``.
    initial: Default initial values returned when the recurrence domain is empty.
    normal: Optional hyperplane normal vector ``h`` (requiring ``h · offset < 0`` for every offset) defining the parallel wavefront sweep direction.
    scan_fold: For 1-D scans, the :class:`~parakeet.syntax.ir.Fold` describing the running accumulator combiner.
    scan_emit: For 1-D scans, statements emitted at each step to yield or store the running prefix output.
    legacy_edges: Internal compatibility flag preserving explicit 2-D top/left/corner boundary indexing.
    track_max: When ``True`` on 2-D DP (e.g. Smith-Waterman), tracks the global maximum cell value and its ``(best_i, best_j)`` coordinates.
    max_results: Optional ``(max_val, best_i, best_j)`` SSA outputs when ``track_max=True``.
    parallel: Whether the recurrence may execute in parallel (chunkwise scan for 1-D, wavefront hyperplanes for N-D).
    schedule_hint: Optional locality/tiling schedule hint attached before bufferization.
    loc: Optional Python source location.
  """

  shape: tuple[ir.Expr, ...]
  indices: tuple[ir.Var, ...]
  offsets: tuple[tuple[int, ...], ...]
  fields: tuple[ScalarType, ...]
  init_regions: tuple[RecurInitRegion, ...]
  step_body: list[Stmt]
  results: tuple[Val, ...]
  band: ir.Expr | None = None
  predecessors: tuple[tuple[ir.Var, ...], ...] = ()
  next_vals: tuple[ir.Expr, ...] = ()
  initial: tuple[ir.Expr, ...] = ()
  normal: tuple[int, ...] | None = None
  scan_fold: ir.Fold | None = None
  scan_emit: list[Stmt] = field(default_factory=list)
  legacy_edges: bool = False
  track_max: bool = False
  max_results: tuple[Val, Val, Val] | None = None
  parallel: bool = False
  schedule_hint: IndexTileHint | None = None
  op_schedule: ir.OpSchedule | None = None
  loc: SourceLocation | None = None

  def __post_init__(self) -> None:
    self.shape = _as_dim_tuple(self.shape)
    self.indices = tuple(self.indices)
    self.offsets = tuple(tuple(int(d) for d in off) for off in self.offsets)
    self.fields = tuple(f.strong for f in self.fields)
    self.init_regions = tuple(self.init_regions)
    self.results = tuple(self.results)
    self.predecessors = tuple(tuple(p) for p in self.predecessors)
    self.next_vals = tuple(self.next_vals)
    self.initial = tuple(self.initial)
    if self.normal is not None:
      self.normal = tuple(int(n) for n in self.normal)

  @property
  def is_1d_scan(self) -> bool:
    return len(self.shape) == 1 and self.offsets == ((-1,),)


@dataclass(eq=False, slots=True)
class Expand(Stmt):
  """Produce a variable number of output elements (0, 1, or ``K``) per input coordinate without locks or dynamic resizing.

  ``Expand`` executes in two parallel passes over ``shape``:

  1. **Count pass:** runs ``count_body`` at every input coordinate to determine
     how many outputs that coordinate will emit (``count_expr``; or ``0``/``1``
     from ``keep_expr`` when ``is_filter=True``), then runs a prefix sum to
     compute CSR row boundaries ``offsets_result`` and total output length
     ``total_result``.
  2. **Emit pass:** allocates exact-sized output tensors of length
     ``total_result`` and runs ``emit_body`` in parallel for
     ``0 <= emit_index < count``, writing each emitted item directly to its
     disjoint slot ``offsets[i] + emit_index``.

  Examples of user code that lower to ``Expand``: boolean masking
  (``x[x > 0]`` -> ``is_filter=True``), ``par.filter``, ``par.flatmap``,
  ``par.filter_pairs``, filtered comprehensions, and ``np.nonzero``.

  Attributes:
    shape: Extent of the input iteration domain.
    indices: Input coordinate variables bound over ``shape``.
    count_body: Statements run in Pass 1 to compute ``count_expr`` (or ``keep_expr`` for filters).
    emit_body: Statements run in Pass 2 for each ``emit_index`` to compute ``emit_exprs``.
    flat_result: Output 1-D SSA tensor(s) of length ``total_result`` holding the compacted/expanded elements (or kept indices for filters).
    offsets_result: Optional CSR offsets tensor of length ``shape[0] + 1`` mapping each input index to its output slice.
    total_result: Scalar ``int64`` SSA value holding the total number of emitted elements.
    count_expr: Integer expression giving the number of outputs emitted by the current input coordinate (general expansion).
    emit_index: Inner loop variable ``0 <= emit_index < count_expr`` used in Pass 2.
    emit_exprs: Tuple of scalar expressions emitted into each tensor of ``flat_result``.
    is_filter: ``True`` for the 0/1 boolean compaction specialization (lowers to :class:`~parakeet.syntax.ir.IndexFilter`).
    keep_expr: Boolean predicate evaluated in Pass 1 when ``is_filter=True``.
    parallel: Whether both passes may execute in parallel.
    schedule_hint: Optional schedule hint attached before bufferization.
    loc: Optional Python source location.
  """

  shape: tuple[ir.Expr, ...]
  indices: tuple[ir.Var, ...]
  count_body: list[Stmt]
  emit_body: list[Stmt]
  flat_result: Val | tuple[Val, ...]
  offsets_result: Val | None
  total_result: Val
  count_expr: ir.Expr | None = None
  emit_index: ir.Var | None = None
  emit_exprs: tuple[ir.Expr, ...] = ()
  is_filter: bool = False
  keep_expr: ir.Expr | None = None
  parallel: bool = True
  schedule_hint: IndexTileHint | None = None
  op_schedule: ir.OpSchedule | None = None
  loc: SourceLocation | None = None

  def __post_init__(self) -> None:
    self.shape = _as_dim_tuple(self.shape)
    self.indices = tuple(self.indices)
    self.emit_exprs = tuple(self.emit_exprs)

  @property
  def flat_results(self) -> tuple[Val, ...]:
    if isinstance(self.flat_result, Val):
      return (self.flat_result,)
    return tuple(self.flat_result)


VALID_SCATTER_OPS = frozenset(
  {"add", "mul", "min", "max", "bitand", "bitor", "bitxor", "and", "or", "xor", "fold", "fold_carry", "assign"}
)


@dataclass(eq=False, slots=True)
class ScatterUpdate:
  """One value channel accumulated into a destination tensor by :class:`Scatter`.

  Attributes:
    value: Scalar expression contributed by the current source coordinate.
    op: Combining operation (``"add"``, ``"mul"``, ``"min"``, ``"max"``, bitwise op, ``"fold"``, coupled ``"fold_carry"``, or ``"assign"``).
    fold: Optional custom :class:`~parakeet.syntax.ir.Fold` when ``op == "fold"``.
    associative: Whether the combiner is proven associative by :func:`~parakeet.transforms.algebraic_properties.analyze_combiner_ir`.
    commutative: Whether the combiner is proven commutative by :func:`~parakeet.transforms.algebraic_properties.analyze_combiner_ir`.
  """

  value: ir.Expr
  op: str
  fold: ir.Fold | None = None
  associative: bool = True
  commutative: bool = True


@dataclass(eq=False, slots=True)
class Scatter(Stmt):
  """Accumulate values computed over a source grid into computed destination coordinates of one or more tensors.

  Starting from ``init_tensor``, visits every coordinate ``indices`` in
  ``shape`` (skipping coordinates where ``where`` is ``False``), evaluates
  ``body`` and destination coordinates ``dests``, and combines each channel's
  ``updates[c].value`` into ``result[c][dests]`` using ``updates[c].op``.
  Because SSA tensors are immutable values, ``result`` is a new tensor version
  (lowered to in-place updates when ``init_tensor`` has no later live uses).

  Examples of user code that lower to ``Scatter``: ``par.scatter_add``,
  ``par.scatter_reduce``, ``np.bincount``, ``np.add.at``, ``df.groupby(...).agg(...)``,
  and the reverse-mode adjoint of array indexing/gather (``x[idx]``).

  Associative/commutative ops (``add``, ``mul``, ``min``, ``max``, bitwise ops)
  execute in parallel via thread-privatized histograms or GPU atomics. Plain
  overwrites (``op="assign"``) require ``ordered=True`` so duplicate destination
  indices preserve deterministic last-write-wins semantics.

  Attributes:
    shape: Extent of the source iteration grid.
    indices: Source coordinate variables bound over ``shape``.
    updates: One :class:`ScatterUpdate` per destination tensor channel.
    dests: Destination coordinate expressions (one per axis of the destination tensor).
    init_tensor: Starting SSA tensor(s) before accumulation.
    result: Output SSA tensor(s) produced after all updates are applied.
    where: Optional boolean guard expression; coordinates where ``where`` is false do not update destinations.
    ordered: When ``True``, updates execute sequentially in source-index order (mandatory for ``op="assign"``).
    body: Local statements evaluated at each source coordinate before computing ``dests`` and ``updates``.
    dest_size: Optional flat destination element count used for privatization sizing.
    parallel: Whether the scatter may execute in parallel.
    schedule_hint: Optional schedule hint attached before bufferization.
    loc: Optional Python source location.
  """

  shape: tuple[ir.Expr, ...]
  indices: tuple[ir.Var, ...]
  updates: tuple[ScatterUpdate, ...]
  dests: tuple[ir.Expr, ...]
  init_tensor: Val | tuple[Val, ...]
  result: Val | tuple[Val, ...]
  where: ir.Expr | None = None
  ordered: bool = False
  body: list[Stmt] = field(default_factory=list)
  dest_size: ir.Expr | None = None
  parallel: bool = True
  injective: bool = False
  schedule_hint: IndexTileHint | None = None
  op_schedule: ir.OpSchedule | None = None
  loc: SourceLocation | None = None

  def __post_init__(self) -> None:
    self.shape = _as_dim_tuple(self.shape)
    self.indices = tuple(self.indices)
    self.updates = tuple(self.updates)
    self.dests = _as_dim_tuple(self.dests)

  @property
  def init_tensors(self) -> tuple[Val, ...]:
    if isinstance(self.init_tensor, Val):
      return (self.init_tensor,)
    return tuple(self.init_tensor)

  @property
  def result_tensors(self) -> tuple[Val, ...]:
    if isinstance(self.result, Val):
      return (self.result,)
    return tuple(self.result)


CORE_SSA_OPS = (Map, Reduce, Recur, Expand, Scatter)


# ---- Explicit SSA Value / View / Functional Mutation / Bridge Ops ---------


@dataclass(eq=False, slots=True)
class SliceView(Stmt):
  """Strided sub-tensor view tracking explicit ``view_of`` lineage."""

  result: Val
  base: Val
  starts: tuple[ir.Expr, ...]
  stops: tuple[ir.Expr, ...]
  steps: tuple[ir.Expr, ...]
  view_of: Val | None = None

  def __post_init__(self) -> None:
    self.starts = _as_dim_tuple(self.starts)
    self.stops = _as_dim_tuple(self.stops)
    self.steps = _as_dim_tuple(self.steps)
    if self.view_of is None:
      self.view_of = self.base


@dataclass(eq=False, slots=True)
class SetItem(Stmt):
  """Functional SSA single-element update ``result = base[coords := value]``."""

  result: Val
  base: Val
  coords: tuple[ir.Expr, ...]
  value: ir.Expr

  def __post_init__(self) -> None:
    self.coords = _as_dim_tuple(self.coords)


@dataclass(eq=False, slots=True)
class SetSlice(Stmt):
  """Functional SSA slice update ``result = base[starts:stops:steps := value]``."""

  result: Val
  base: Val
  starts: tuple[ir.Expr, ...]
  stops: tuple[ir.Expr, ...]
  steps: tuple[ir.Expr, ...]
  value: Val | ir.Expr

  def __post_init__(self) -> None:
    self.starts = _as_dim_tuple(self.starts)
    self.stops = _as_dim_tuple(self.stops)
    self.steps = _as_dim_tuple(self.steps)


@dataclass(eq=False, slots=True)
class LiteralTensor(Stmt):
  """Create a fresh SSA tensor (uninitialized, zeroed, or filled with a constant)."""

  result: Val
  fill_value: ir.Expr | None = None
  zero: bool = False
  stack: bool = False
  backing_buf: ir.Var | None = None


@dataclass(eq=False, slots=True)
class Const(Stmt):
  """Define a scalar SSA value from a pure scalar expression."""

  result: Val
  value: ir.Expr
  ir_var: ir.Var | None = None


@dataclass(eq=False, slots=True)
class BridgeFromBuf(Stmt):
  """Import a concrete ``ir.Var`` buffer into a typed value-level SSA tensor."""

  result: Val
  buf: ir.Var
  offset: ir.Expr = field(default_factory=lambda: ir.Const(0, Int64))
  strides: tuple[ir.Expr, ...] | None = None
  writable: bool = False


@dataclass(eq=False, slots=True)
class BridgeToBuf(Stmt):
  """Export a value-level SSA tensor back into a concrete ``ir.Var`` buffer."""

  tensor: Val
  buf: ir.Var
  offset: ir.Expr | None = None
  strides: tuple[ir.Expr, ...] | None = None
  define_buf: bool = False


# ---- Explicit Control Flow & Interop Ops ----------------------------------


@dataclass(eq=False, slots=True)
class Phi:
  """SSA merge node at the exit of an :class:`If`."""

  result: Val
  then_val: Val | ir.Expr
  else_val: Val | ir.Expr


@dataclass(eq=False, slots=True)
class If(Stmt):
  """Structured SSA conditional merging branch outputs through explicit :class:`Phi` nodes."""

  cond: ir.Expr
  then: list[Stmt]
  orelse: list[Stmt]
  phis: tuple[Phi, ...] = ()

  def __post_init__(self) -> None:
    self.phis = tuple(self.phis)


@dataclass(eq=False, slots=True)
class LoopCarry:
  """One SSA loop-carried state variable across a :class:`ForRange` or :class:`While` loop."""

  init: Val | ir.Expr
  iter_arg: Val
  next_val: Val | ir.Expr
  result: Val


@dataclass(eq=False, slots=True)
class ForRange(Stmt):
  """Structured SSA counted loop ``for var in range(start, stop, step)`` with explicit :class:`LoopCarry` state."""

  var: ir.Var
  start: ir.Expr
  stop: ir.Expr
  step: ir.Expr
  body: list[Stmt]
  simd: bool = False
  reduction: tuple | None = None
  scope: ir.Scope | None = None
  carries: tuple[LoopCarry, ...] = ()

  def __post_init__(self) -> None:
    self.carries = tuple(self.carries)


@dataclass(eq=False, slots=True)
class While(Stmt):
  """Structured SSA ``while`` loop with explicit condition block and :class:`LoopCarry` state."""

  body: list[Stmt]
  scope: ir.Scope | None = None
  cond: ir.Expr | None = None
  cond_body: list[Stmt] = field(default_factory=list)
  carries: tuple[LoopCarry, ...] = ()

  def __post_init__(self) -> None:
    self.carries = tuple(self.carries)


@dataclass(eq=False, slots=True)
class StopGrad(Stmt):
  """Zero-copy gradient barrier: identity in forward pass, zero derivative in JVP/VJP."""

  result: Val
  value: Val | ir.Expr


@dataclass(eq=False, slots=True)
class Checkpoint(Stmt):
  """Rematerialization boundary: forward runs ``body`` and binds ``results = yields``;
  reverse pass drops intermediates inside ``body`` and recomputes ``body`` on demand."""

  body: list[Stmt]
  results: tuple[Val, ...]
  yields: tuple[Val | ir.Expr, ...]

  def __post_init__(self) -> None:
    self.results = tuple(self.results)
    self.yields = tuple(self.yields)


@dataclass(eq=False, slots=True)
class CustomAD(Stmt):
  """Explicit custom-derivative boundary (``@custom_vjp``, ``@custom_jvp``, ``@vjp_for``, ``@jvp_for``)."""

  name: str
  inputs: tuple[Val | ir.Expr, ...]
  outputs: tuple[Val, ...]
  primal_body: list[Stmt]
  primal_yields: tuple[Val | ir.Expr, ...]
  residuals: tuple[Val, ...] = ()
  residual_yields: tuple[Val | ir.Expr, ...] = ()
  vjp_rule: object = None
  jvp_rule: object = None

  def __post_init__(self) -> None:
    self.inputs = tuple(self.inputs)
    self.outputs = tuple(self.outputs)
    self.primal_yields = tuple(self.primal_yields)
    self.residuals = tuple(self.residuals)
    self.residual_yields = tuple(self.residual_yields)


@dataclass(eq=False, slots=True)
class Check(Stmt):
  """Runtime assertion that raises ``err`` with formatted ``args`` if ``cond`` is false."""

  cond: ir.Expr
  err: ir.ErrorInfo
  args: tuple[ir.Expr, ...] = ()


@dataclass(eq=False, slots=True)
class CallSub(Stmt):
  """Invoke an outlined sub-function ``subfunctions[sub_idx]`` with ``args``, defining SSA ``outs``."""

  sub_idx: int
  args: tuple[ir.Expr, ...]
  outs: tuple[Val, ...]
  slot_base: int = -1
  ir_outs: tuple[ir.Var, ...] = ()


@dataclass(eq=False, slots=True)
class LegacyStmt(Stmt):
  """Opaque fallback wrapper for legacy ``ir.Stmt`` nodes not lifted into 5-op SSA."""

  stmt: ir.Stmt


# ---------------------------------------------------------------------------
# Function Container
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class Function:
  """Top-level value-level SSA function container."""

  name: str
  params: list[Val | ir.Var | ir.ArrayParam]
  body: list[Stmt]
  results: list[Val | ir.Expr | ir.ArrayResult]
  # Preserved metadata for lossless ir.Function round-tripping:
  ir_params: list[ir.Var | ir.ArrayParam] = field(default_factory=list)
  ir_results: list[ir.Expr | ir.ArrayResult] = field(default_factory=list)
  param_tensors: dict[int, Val] = field(default_factory=dict)  # ArrayParam.buf.uid -> initial Val
  loc: SourceLocation | None = None
  dim_facts: dict[int, tuple] = field(default_factory=dict)
  dim_samples: dict[int, int] = field(default_factory=dict)
  order_guards: list = field(default_factory=list)
  dim_guards: set[tuple] = field(default_factory=set)
  subfunctions: list[ir.Function | Function] = field(default_factory=list)
  # Mapping of Val.uid -> concrete ir.Var when lifted from an existing ir.Function
  val_to_ir_var: dict[int, ir.Var] = field(default_factory=dict)
  # Set of ir.Var.uid for buffers that were mutated or allocated in legacy statements
  legacy_bufs: set[int] = field(default_factory=set)
  # Buffers owned by the original ir.Function.scope (for lossless CallSub/If ownership transfer)
  orig_owned_bufs: frozenset[int] = field(default_factory=frozenset)
  # Optional strided/offset layouts for SSA tensor params: Val.uid -> (offset, strides)
  param_layouts: dict[int, tuple[ir.Expr, tuple[ir.Expr, ...]]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Traversal, Substitution, and Algebraic Combiner Classification
# ---------------------------------------------------------------------------


_IR_CONST = ir.Const
_IR_VAR = ir.Var
_IR_NULL = ir.Null
_IR_PRIM = ir.Prim
_IR_CAST = ir.Cast
_IR_LOAD = ir.Load
_IR_RTCALL = ir.RtCall


def ssa_expr_children(e: ir.Expr) -> tuple[ir.Expr, ...]:
  t = type(e)
  if t is _IR_PRIM or t is _IR_RTCALL:
    return e.args  # type: ignore[union-attr]
  if t is _IR_CONST or t is _IR_VAR or t is Val or t is _IR_NULL:
    return ()
  if t is TensorGet:
    return (e.tensor, *e.coords)  # type: ignore[union-attr]
  if t is _IR_CAST:
    return (e.arg,)  # type: ignore[union-attr]
  if t is _IR_LOAD:
    return (e.buf, e.index)  # type: ignore[union-attr]
  if isinstance(e, TensorGet):
    return (e.tensor, *e.coords)
  if isinstance(e, Val):
    return ()
  return ir.children(e)


def walk_ssa_expr(e: ir.Expr) -> Iterator[ir.Expr]:
  t = type(e)
  if t is _IR_CONST or t is _IR_VAR or t is Val or t is _IR_NULL:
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
    if t is _IR_PRIM or t is _IR_RTCALL:
      extend(cur.args)  # type: ignore[union-attr]
    elif t is TensorGet:
      append(cur.tensor)  # type: ignore[union-attr]
      extend(cur.coords)  # type: ignore[union-attr]
    elif t is _IR_LOAD:
      append(cur.buf)  # type: ignore[union-attr]
      append(cur.index)  # type: ignore[union-attr]
    elif t is _IR_CAST:
      append(cur.arg)  # type: ignore[union-attr]
    elif t is _IR_CONST or t is _IR_VAR or t is Val or t is _IR_NULL:
      continue
    else:
      ch = ssa_expr_children(cur)
      if ch:
        extend(ch)


def subst_ssa_expr(
  e: ir.Expr,
  var_map: dict[int, ir.Expr] | None = None,
  ssa_map: dict[int, ir.Expr] | None = None,
) -> ir.Expr:
  """Substitute ``ir.Var`` (via ``var_map``) and ``Val`` (via ``ssa_map``) in an SSA expression."""
  if not var_map and not ssa_map:
    return e
  vm = var_map
  sm = ssa_map

  def _sub(cur: ir.Expr) -> ir.Expr:
    t = type(cur)
    if t is Val:
      return sm.get(cur.uid, cur) if sm else cur  # type: ignore[union-attr]
    if t is _IR_VAR:
      return vm.get(cur.uid, cur) if vm else cur  # type: ignore[union-attr]
    if t is _IR_CONST or t is _IR_NULL:
      return cur
    if t is TensorGet:
      bt = cur.tensor  # type: ignore[union-attr]
      nt = sm.get(bt.uid, bt) if sm else bt
      old_c = cur.coords  # type: ignore[union-attr]
      nc = tuple(_sub(c) for c in old_c)
      if nt is bt and all(x is y for x, y in zip(nc, old_c)):
        return cur
      assert isinstance(nt, Val), f"TensorGet base must remain Val, got {type(nt).__name__}"
      return TensorGet(nt, nc)
    if t is _IR_PRIM:
      old = cur.args  # type: ignore[union-attr]
      n = len(old)
      if n == 2:
        a0 = _sub(old[0])
        a1 = _sub(old[1])
        return cur if (a0 is old[0] and a1 is old[1]) else _IR_PRIM(cur.op, (a0, a1), cur.type)  # type: ignore[union-attr]
      if n == 1:
        a0 = _sub(old[0])
        return cur if a0 is old[0] else _IR_PRIM(cur.op, (a0,), cur.type)  # type: ignore[union-attr]
      args = tuple(_sub(a) for a in old)
      return cur if all(x is y for x, y in zip(args, old)) else _IR_PRIM(cur.op, args, cur.type)  # type: ignore[union-attr]
    if t is _IR_CAST:
      arg = _sub(cur.arg)  # type: ignore[union-attr]
      return cur if arg is cur.arg else _IR_CAST(arg, cur.type)  # type: ignore[union-attr]
    if t is _IR_LOAD:
      buf = _sub(cur.buf)  # type: ignore[union-attr]
      idx = _sub(cur.index)  # type: ignore[union-attr]
      return cur if buf is cur.buf and idx is cur.index else _IR_LOAD(buf, idx)  # type: ignore[arg-type,union-attr]
    if t is _IR_RTCALL:
      old = cur.args  # type: ignore[union-attr]
      args = tuple(_sub(a) for a in old)
      return cur if all(x is y for x, y in zip(args, old)) else _IR_RTCALL(cur.name, args, cur.type, cur.pure)  # type: ignore[union-attr]
    if isinstance(cur, Val):
      return sm.get(cur.uid, cur) if sm else cur
    if isinstance(cur, _IR_VAR):
      return vm.get(cur.uid, cur) if vm else cur
    if isinstance(cur, (_IR_CONST, _IR_NULL)):
      return cur
    if isinstance(cur, TensorGet):
      nt = sm.get(cur.tensor.uid, cur.tensor) if sm else cur.tensor
      nc = tuple(_sub(c) for c in cur.coords)
      if nt is cur.tensor and all(x is y for x, y in zip(nc, cur.coords)):
        return cur
      assert isinstance(nt, Val), f"TensorGet base must remain Val, got {type(nt).__name__}"
      return TensorGet(nt, nc)
    if isinstance(cur, _IR_PRIM):
      args = tuple(_sub(a) for a in cur.args)
      return cur if all(x is y for x, y in zip(args, cur.args)) else _IR_PRIM(cur.op, args, cur.type)
    if isinstance(cur, _IR_CAST):
      arg = _sub(cur.arg)
      return cur if arg is cur.arg else _IR_CAST(arg, cur.type)
    if isinstance(cur, _IR_LOAD):
      buf = _sub(cur.buf)
      idx = _sub(cur.index)
      return cur if buf is cur.buf and idx is cur.index else _IR_LOAD(buf, idx)  # type: ignore[arg-type]
    if isinstance(cur, _IR_RTCALL):
      args = tuple(_sub(a) for a in cur.args)
      return cur if all(x is y for x, y in zip(args, cur.args)) else _IR_RTCALL(cur.name, args, cur.type, cur.pure)
    return cur

  return _sub(e)


def ssa_sub_blocks(s: Stmt) -> tuple[list[Stmt], ...]:
  t = type(s)
  if (
    t is Const
    or t is BridgeFromBuf
    or t is BridgeToBuf
    or t is LiteralTensor
    or t is SliceView
    or t is SetItem
    or t is SetSlice
    or t is StopGrad
    or t is Check
    or t is CallSub
    or t is LegacyStmt
  ):
    return ()
  if t is Map or t is Scatter or t is ForRange or t is Checkpoint:
    return (s.body,)  # type: ignore[union-attr]
  if t is While:
    return (s.cond_body, s.body) if s.cond_body else (s.body,)  # type: ignore[union-attr]
  if t is CustomAD:
    return (s.primal_body,)  # type: ignore[union-attr]
  if t is Reduce:
    return (s.pre, s.body)  # type: ignore[union-attr]
  if t is If:
    return (s.then, s.orelse)  # type: ignore[union-attr]
  if t is Expand:
    return (s.count_body, s.emit_body)  # type: ignore[union-attr]
  if t is Recur:
    return (*(r.body for r in s.init_regions), s.step_body, s.scan_emit)  # type: ignore[union-attr]
  if isinstance(s, (Map, Scatter, ForRange, Checkpoint)):
    return (s.body,)
  if isinstance(s, While):
    return (s.cond_body, s.body) if s.cond_body else (s.body,)
  if isinstance(s, CustomAD):
    return (s.primal_body,)
  if isinstance(s, Reduce):
    return (s.pre, s.body)
  if isinstance(s, Recur):
    return (*(r.body for r in s.init_regions), s.step_body, s.scan_emit)
  if isinstance(s, Expand):
    return (s.count_body, s.emit_body)
  if isinstance(s, If):
    return (s.then, s.orelse)
  return ()


def walk_ssa_stmts(block: list[Stmt]) -> Iterator[Stmt]:
  for s in block:
    yield s
    t = type(s)
    if (
      t is Const
      or t is BridgeFromBuf
      or t is BridgeToBuf
      or t is LiteralTensor
      or t is SliceView
      or t is SetItem
      or t is SetSlice
      or t is StopGrad
      or t is Check
      or t is CallSub
      or t is LegacyStmt
    ):
      continue
    if t is Map or t is Scatter or t is ForRange or t is Checkpoint:
      if s.body:  # type: ignore[union-attr]
        yield from walk_ssa_stmts(s.body)  # type: ignore[union-attr]
    elif t is While:
      if s.cond_body:  # type: ignore[union-attr]
        yield from walk_ssa_stmts(s.cond_body)  # type: ignore[union-attr]
      if s.body:  # type: ignore[union-attr]
        yield from walk_ssa_stmts(s.body)  # type: ignore[union-attr]
    elif t is CustomAD:
      if s.primal_body:  # type: ignore[union-attr]
        yield from walk_ssa_stmts(s.primal_body)  # type: ignore[union-attr]
    elif t is Reduce:
      if s.pre:  # type: ignore[union-attr]
        yield from walk_ssa_stmts(s.pre)  # type: ignore[union-attr]
      if s.body:  # type: ignore[union-attr]
        yield from walk_ssa_stmts(s.body)  # type: ignore[union-attr]
    elif t is If:
      if s.then:  # type: ignore[union-attr]
        yield from walk_ssa_stmts(s.then)  # type: ignore[union-attr]
      if s.orelse:  # type: ignore[union-attr]
        yield from walk_ssa_stmts(s.orelse)  # type: ignore[union-attr]
    elif t is Expand:
      if s.count_body:  # type: ignore[union-attr]
        yield from walk_ssa_stmts(s.count_body)  # type: ignore[union-attr]
      if s.emit_body:  # type: ignore[union-attr]
        yield from walk_ssa_stmts(s.emit_body)  # type: ignore[union-attr]
    elif t is Recur:
      for r in s.init_regions:  # type: ignore[union-attr]
        if r.body:
          yield from walk_ssa_stmts(r.body)
      if s.step_body:  # type: ignore[union-attr]
        yield from walk_ssa_stmts(s.step_body)  # type: ignore[union-attr]
      if s.scan_emit:  # type: ignore[union-attr]
        yield from walk_ssa_stmts(s.scan_emit)  # type: ignore[union-attr]
    else:
      for b in ssa_sub_blocks(s):
        if b:
          yield from walk_ssa_stmts(b)


def ssa_stmt_defs(s: Stmt) -> tuple[Val, ...]:
  """SSA values defined directly by ``s``."""
  if isinstance(s, (Map, Reduce)):
    return s.results
  if isinstance(s, Recur):
    if s.max_results is not None:
      return (*s.results, *s.max_results)
    return s.results
  if isinstance(s, Expand):
    out: list[Val] = [*s.flat_results, s.total_result]
    if s.offsets_result is not None:
      out.append(s.offsets_result)
    return tuple(out)
  if isinstance(s, Scatter):
    return s.result_tensors
  if isinstance(s, (SliceView, SetItem, SetSlice, LiteralTensor, Const, BridgeFromBuf, StopGrad)):
    return (s.result,)
  if isinstance(s, If):
    return tuple(p.result for p in s.phis)
  if isinstance(s, (ForRange, While)):
    out_l: list[Val] = []
    for c in s.carries:
      out_l.append(c.iter_arg)
      out_l.append(c.result)
    return tuple(out_l)
  if isinstance(s, Checkpoint):
    return s.results
  if isinstance(s, CustomAD):
    return (*s.outputs, *s.residuals)
  if isinstance(s, CallSub):
    return s.outs
  return ()


def ssa_stmt_reads(s: Stmt) -> tuple[ir.Expr, ...]:
  """Expressions directly referenced by ``s`` (excluding nested SSA blocks)."""
  if isinstance(s, Map):
    return (*s.shape, *s.yields)
  if isinstance(s, Reduce):
    out: list[ir.Expr] = [*s.shape]
    if s.where is not None:
      out.append(s.where)
    for f in s.folds:
      out.append(f.value)
      for sub in ir.walk_stmts(f.combine):
        out.extend(ir.stmt_exprs(sub))
      out.append(f.combined)
      if f.init is not None:
        out.append(f.init)
      for c in f.carries:
        out.append(c.value)
        out.append(c.combined)
        if c.init is not None:
          out.append(c.init)
    return tuple(out)
  if isinstance(s, Recur):
    out = [*s.shape]
    if s.band is not None:
      out.append(s.band)
    for r in s.init_regions:
      out.extend(r.values)
    out.extend(s.initial)
    out.extend(s.next_vals)
    if s.scan_fold is not None:
      f = s.scan_fold
      for sub in ir.walk_stmts(f.combine):
        out.extend(ir.stmt_exprs(sub))
      out.extend((f.value, f.combined))
      if f.init is not None:
        out.append(f.init)
      for c in f.carries:
        out.extend((c.value, c.combined))
        if c.init is not None:
          out.append(c.init)
    return tuple(out)
  if isinstance(s, Expand):
    out = [*s.shape, *s.emit_exprs]
    if s.count_expr is not None:
      out.append(s.count_expr)
    if s.keep_expr is not None:
      out.append(s.keep_expr)
    return tuple(out)
  if isinstance(s, Scatter):
    out = [*s.shape, *s.dests, *s.init_tensors]
    if s.dest_size is not None:
      out.append(s.dest_size)
    if s.where is not None:
      out.append(s.where)
    for u in s.updates:
      out.append(u.value)
      if u.fold is not None:
        for sub in ir.walk_stmts(u.fold.combine):
          out.extend(ir.stmt_exprs(sub))
        out.append(u.fold.combined)
        if u.fold.init is not None:
          out.append(u.fold.init)
        for c in u.fold.carries:
          out.append(c.combined)
          if c.init is not None:
            out.append(c.init)
    return tuple(out)
  if isinstance(s, SliceView):
    return (s.base, *s.starts, *s.stops, *s.steps)
  if isinstance(s, SetItem):
    return (s.base, *s.coords, s.value)
  if isinstance(s, SetSlice):
    return (s.base, *s.starts, *s.stops, *s.steps, s.value)
  if isinstance(s, LiteralTensor):
    out = list(s.result.ty.shape) if isinstance(s.result.ty, TensorType) else []
    if s.fill_value is not None:
      out.append(s.fill_value)
    return tuple(out)
  if isinstance(s, Const):
    return (s.value,)
  if isinstance(s, BridgeFromBuf):
    out = [s.buf, s.offset]
    if s.strides is not None:
      out.extend(s.strides)
    return tuple(out)
  if isinstance(s, BridgeToBuf):
    out = [s.tensor, s.buf]
    if s.offset is not None:
      out.append(s.offset)
    if s.strides is not None:
      out.extend(s.strides)
    return tuple(out)
  if isinstance(s, If):
    out = [s.cond]
    for p in s.phis:
      out.extend((p.then_val, p.else_val))
    return tuple(out)
  if isinstance(s, ForRange):
    out = [s.start, s.stop, s.step]
    for c in s.carries:
      out.extend((c.init, c.next_val))
    return tuple(out)
  if isinstance(s, While):
    out = []
    if s.cond is not None:
      out.append(s.cond)
    for c in s.carries:
      out.extend((c.init, c.next_val))
    return tuple(out)
  if isinstance(s, StopGrad):
    return (s.value,)
  if isinstance(s, Checkpoint):
    return s.yields
  if isinstance(s, CustomAD):
    return (*s.inputs, *s.primal_yields, *s.residual_yields)
  if isinstance(s, Check):
    return (s.cond, *s.args)
  if isinstance(s, CallSub):
    return s.args
  if isinstance(s, LegacyStmt):
    return ir.stmt_exprs(s.stmt)
  return ()


def classify_fold_laws(fold: ir.Fold, body: list[ir.Stmt] | tuple[ir.Stmt, ...] = ()):
  """Classify algebraic properties of a ``Fold`` combiner using ``analyze_combiner_ir``."""
  from ..transforms.algebraic_properties import analyze_combiner_ir, infer_fold_sign_fields

  left = [fold.a, *(c.a for c in fold.carries)]
  right = [fold.b, *(c.b for c in fold.carries)]
  outs = [fold.combined, *(c.combined for c in fold.carries)]
  vals = [fold.value, *(c.value for c in fold.carries)]
  inits = [fold.init, *(c.init for c in fold.carries)]
  pos_f, nn_f = infer_fold_sign_fields(vals, body, inits)
  return analyze_combiner_ir(fold.combine, left, right, outs, positive_fields=pos_f, nonneg_fields=nn_f)


# ---------------------------------------------------------------------------
# Pretty Printer
# ---------------------------------------------------------------------------


def fmt_ssa_expr(e: ir.Expr) -> str:
  if isinstance(e, Val):
    return repr(e)
  if isinstance(e, TensorGet):
    cs = ", ".join(fmt_ssa_expr(c) for c in e.coords)
    return f"{e.tensor!r}[{cs}]"
  if isinstance(e, ir.Const):
    return repr(e.value)
  if isinstance(e, ir.Var):
    return e.name
  if isinstance(e, ir.Prim):
    return f"{e.op}({', '.join(fmt_ssa_expr(a) for a in e.args)})"
  if isinstance(e, ir.Cast):
    return f"{e.type.name}({fmt_ssa_expr(e.arg)})"
  if isinstance(e, ir.Load):
    return f"{e.buf.name}[{fmt_ssa_expr(e.index)}]"
  if isinstance(e, ir.RtCall):
    return f"@{e.name}({', '.join(fmt_ssa_expr(a) for a in e.args)})"
  if isinstance(e, ir.Null):
    return "NULL"
  return repr(e)


def _fmt_op_schedule_comment(hint: IndexTileHint | None, sched: ir.OpSchedule | None) -> str:
  parts: list[str] = []
  if hint is not None:
    parts.append(f"tile={hint.tile_shape}")
  if sched is not None:
    axes_s = ",".join(a.value for a in sched.axes)
    parts.append(f"sched={sched.dispatch.value}({axes_s})")
  return f"  # {' '.join(parts)}" if parts else ""


def fmt_ssa_block(block: list[Stmt], indent: int = 1) -> list[str]:
  pad = "    " * indent
  out: list[str] = []
  for s in block:
    if isinstance(s, Map):
      lhs = ", ".join(f"{r!r}: {r.ty}" for r in s.results)
      idx = ", ".join(v.name for v in s.indices)
      shp = ", ".join(fmt_ssa_expr(d) for d in s.shape)
      hint = _fmt_op_schedule_comment(s.schedule_hint, s.op_schedule)
      out.append(f"{pad}{lhs} = ssa.map ({idx}) over ({shp}):{hint}")
      out.extend(fmt_ssa_block(s.body, indent + 1))
      y = ", ".join(fmt_ssa_expr(e) for e in s.yields)
      out.append(f"{pad}    yield ({y})")
    elif isinstance(s, Reduce):
      lhs = ", ".join(f"{r!r}: {r.ty}" for r in s.results)
      idx = ", ".join(v.name for v in s.indices)
      shp = ", ".join(fmt_ssa_expr(d) for d in s.shape)
      w = "" if s.where is None else f" where {fmt_ssa_expr(s.where)}"
      hint = _fmt_op_schedule_comment(s.schedule_hint, s.op_schedule)
      out.append(f"{pad}{lhs} = ssa.reduce ({idx}) over ({shp}){w}:{hint}")
      out.extend(fmt_ssa_block(s.pre, indent + 1))
      out.extend(fmt_ssa_block(s.body, indent + 1))
      for f in s.folds:
        op_name = f.op or "custom"
        out.append(f"{pad}    fold[{op_name}]({fmt_ssa_expr(f.value)})")
    elif isinstance(s, Recur):
      lhs = ", ".join(f"{r!r}: {r.ty}" for r in s.results)
      idx = ", ".join(v.name for v in s.indices)
      shp = ", ".join(fmt_ssa_expr(d) for d in s.shape)
      b = "" if s.band is None else f", band={fmt_ssa_expr(s.band)}"
      hint = _fmt_op_schedule_comment(s.schedule_hint, s.op_schedule)
      out.append(f"{pad}{lhs} = ssa.recur ({idx}) over ({shp}{b}) offsets={s.offsets}:{hint}")
      out.extend(fmt_ssa_block(s.step_body, indent + 1))
      if s.next_vals:
        nv = ", ".join(fmt_ssa_expr(e) for e in s.next_vals)
        out.append(f"{pad}    step -> ({nv})")
    elif isinstance(s, Expand):
      flats = ", ".join(repr(r) for r in s.flat_results)
      off = repr(s.offsets_result) if s.offsets_result is not None else "_"
      tag = "ssa.expand[filter]" if s.is_filter else "ssa.expand"
      idx = ", ".join(v.name for v in s.indices)
      shp = ", ".join(fmt_ssa_expr(d) for d in s.shape)
      hint = _fmt_op_schedule_comment(s.schedule_hint, s.op_schedule)
      out.append(f"{pad}({flats}), {off}, {s.total_result!r} = {tag} ({idx}) over ({shp}):{hint}")
      out.extend(fmt_ssa_block(s.count_body, indent + 1))
      out.extend(fmt_ssa_block(s.emit_body, indent + 1))
    elif isinstance(s, Scatter):
      lhs = ", ".join(repr(r) for r in s.result_tensors)
      ops_s = ",".join(u.op for u in s.updates)
      ord_s = " ordered" if s.ordered else ""
      idx = ", ".join(v.name for v in s.indices)
      shp = ", ".join(fmt_ssa_expr(d) for d in s.shape)
      hint = _fmt_op_schedule_comment(s.schedule_hint, s.op_schedule)
      out.append(f"{pad}{lhs} = ssa.scatter[{ops_s}]{ord_s} ({idx}) over ({shp}):{hint}")
      out.extend(fmt_ssa_block(s.body, indent + 1))
      dst = ", ".join(fmt_ssa_expr(d) for d in s.dests)
      vals = ", ".join(fmt_ssa_expr(u.value) for u in s.updates)
      out.append(f"{pad}    dest=({dst}) <= ({vals})")
    elif isinstance(s, SliceView):
      sl = ", ".join(
        f"{fmt_ssa_expr(a)}:{fmt_ssa_expr(b)}:{fmt_ssa_expr(c)}" for a, b, c in zip(s.starts, s.stops, s.steps)
      )
      out.append(f"{pad}{s.result!r}: {s.result.ty} = slice_view({s.base!r}[{sl}], view_of={s.view_of!r})")
    elif isinstance(s, SetItem):
      cs = ", ".join(fmt_ssa_expr(c) for c in s.coords)
      out.append(f"{pad}{s.result!r}: {s.result.ty} = set_item({s.base!r}, ({cs}), {fmt_ssa_expr(s.value)})")
    elif isinstance(s, SetSlice):
      sl = ", ".join(
        f"{fmt_ssa_expr(a)}:{fmt_ssa_expr(b)}:{fmt_ssa_expr(c)}" for a, b, c in zip(s.starts, s.stops, s.steps)
      )
      out.append(f"{pad}{s.result!r}: {s.result.ty} = set_slice({s.base!r}[{sl}], {fmt_ssa_expr(s.value)})")
    elif isinstance(s, LiteralTensor):
      extra = "zeroed" if s.zero else (f"fill={fmt_ssa_expr(s.fill_value)}" if s.fill_value is not None else "empty")
      out.append(f"{pad}{s.result!r}: {s.result.ty} = literal_tensor({extra})")
    elif isinstance(s, Const):
      out.append(f"{pad}{s.result!r}: {s.result.ty} = {fmt_ssa_expr(s.value)}")
    elif isinstance(s, BridgeFromBuf):
      out.append(f"{pad}{s.result!r}: {s.result.ty} = from_buf({s.buf.name}, off={fmt_ssa_expr(s.offset)})")
    elif isinstance(s, BridgeToBuf):
      out.append(f"{pad}to_buf({s.tensor!r} -> {s.buf.name})")
    elif isinstance(s, Check):
      out.append(f"{pad}check {fmt_ssa_expr(s.cond)}  # else {s.err.exc}: {s.err.fmt}")
    elif isinstance(s, If):
      out.append(f"{pad}if {fmt_ssa_expr(s.cond)}:")
      out.extend(fmt_ssa_block(s.then, indent + 1) or [f"{pad}    pass"])
      if s.orelse:
        out.append(f"{pad}else:")
        out.extend(fmt_ssa_block(s.orelse, indent + 1))
    elif isinstance(s, ForRange):
      carries_s = "" if not s.carries else f" carries=({', '.join(f'{c.result!r}<-{c.iter_arg!r}' for c in s.carries)})"
      out.append(
        f"{pad}for {s.var.name} in range({fmt_ssa_expr(s.start)}, {fmt_ssa_expr(s.stop)}, {fmt_ssa_expr(s.step)}):{carries_s}"
      )
      out.extend(fmt_ssa_block(s.body, indent + 1) or [f"{pad}    pass"])
    elif isinstance(s, While):
      cond_s = "True" if s.cond is None else fmt_ssa_expr(s.cond)
      carries_s = "" if not s.carries else f" carries=({', '.join(f'{c.result!r}<-{c.iter_arg!r}' for c in s.carries)})"
      out.append(f"{pad}while {cond_s}:{carries_s}")
      if s.cond_body:
        out.extend(fmt_ssa_block(s.cond_body, indent + 1))
      out.extend(fmt_ssa_block(s.body, indent + 1) or [f"{pad}    pass"])
    elif isinstance(s, StopGrad):
      out.append(f"{pad}{s.result!r}: {s.result.ty} = stop_grad({fmt_ssa_expr(s.value)})")
    elif isinstance(s, Checkpoint):
      lhs = ", ".join(repr(r) for r in s.results)
      out.append(f"{pad}{lhs} = checkpoint:")
      out.extend(fmt_ssa_block(s.body, indent + 1) or [f"{pad}    pass"])
    elif isinstance(s, CustomAD):
      lhs = ", ".join(repr(r) for r in s.outputs)
      rhs = ", ".join(fmt_ssa_expr(a) for a in s.inputs)
      out.append(f"{pad}{lhs} = custom_ad[{s.name}]({rhs})")
      out.extend(fmt_ssa_block(s.primal_body, indent + 1))
    elif isinstance(s, CallSub):
      lhs = ", ".join(repr(o) for o in s.outs)
      rhs = ", ".join(fmt_ssa_expr(a) for a in s.args)
      out.append(f"{pad}{lhs} = call_sub[{s.sub_idx}]({rhs})" if lhs else f"{pad}call_sub[{s.sub_idx}]({rhs})")
    elif isinstance(s, LegacyStmt):
      out.extend(ir.fmt_block([s.stmt], indent))
    else:  # pragma: no cover
      out.append(f"{pad}{s!r}")
  return out


def fmt_ssa_function(fn: Function) -> str:
  params: list[str] = []
  for p in fn.params:
    if isinstance(p, Val):
      params.append(f"{p!r}: {p.ty}")
    elif isinstance(p, ir.ArrayParam):
      params.append(f"{p.buf.name}: array[{p.buf.type.elt}, {len(p.shape)}d]")
    else:
      params.append(f"{p.name}: {p.type}")
  lines = [f"ssa def {fn.name}({', '.join(params)}):"]
  for sub_idx, sub in enumerate(fn.subfunctions):
    if isinstance(sub, Function):
      sub_txt = fmt_ssa_function(sub)
      lines.append(f"    # subfunction[{sub_idx}]:")
      for ln in sub_txt.splitlines():
        lines.append(f"    {ln}")
  lines.extend(fmt_ssa_block(fn.body))
  res = []
  for r in fn.results:
    if isinstance(r, ir.ArrayResult):
      res.append(f"array({fmt_ssa_expr(r.buf)}, shape=({', '.join(fmt_ssa_expr(d) for d in r.shape)}))")
    else:
      res.append(fmt_ssa_expr(r))
  lines.append(f"    return {', '.join(res) if res else 'None'}")
  return "\n".join(lines)


__all__ = [
  "CORE_SSA_OPS",
  "VALID_SCATTER_OPS",
  "BridgeFromBuf",
  "BridgeToBuf",
  "CallSub",
  "Check",
  "Checkpoint",
  "Const",
  "CustomAD",
  "Expand",
  "ForRange",
  "Function",
  "If",
  "IndexTileHint",
  "LegacyStmt",
  "LiteralTensor",
  "LoopCarry",
  "Map",
  "Phi",
  "Recur",
  "RecurInitRegion",
  "Reduce",
  "Scatter",
  "ScatterUpdate",
  "SetItem",
  "SetSlice",
  "SliceView",
  "Stmt",
  "StopGrad",
  "TensorGet",
  "TensorType",
  "Val",
  "ValueType",
  "While",
  "classify_fold_laws",
  "fmt_ssa_block",
  "fmt_ssa_expr",
  "fmt_ssa_function",
  "ssa_expr_children",
  "ssa_stmt_defs",
  "ssa_stmt_reads",
  "ssa_sub_blocks",
  "subst_ssa_expr",
  "walk_ssa_expr",
  "walk_ssa_stmts",
]
