"""The frontend: turn a Python function plus argument types into typed loop IR.

The `Elaborator` is a *staged interpreter*.  It walks the Python AST of
the function with an environment of compile-time values (see
`parakeet.syntax.values`) and emits IR for whatever can only be known at run
time.  Calls are inlined, closures and tuples disappear, and array expressions
are fused (see `parakeet.frontend.arrays`).

Three things cannot be decided in a single forward pass, and are handled by
*restarting* elaboration with better assumptions recorded in
`ElabState`:

* the type of a variable modified in a loop (widened until stable),
* whether an array expression must be evaluated eagerly,
* which scalar arguments must be compile-time constants (e.g. `axis`).
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import enum
import functools
import inspect
import mmap
import operator
import types as pytypes
from collections import defaultdict
from collections.abc import Callable
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from typing import Any

import numpy as np

from .. import prims
from ..errors import (
  CompileError,
  InternalError,
  ParakeetError,
  SourceLocation,
  StaticValueError,
  TypeInferenceError,
  UnsupportedError,
)
from ..ndtypes import Bool, BufType, Float32, Float64, Int64, ScalarType, UInt64, WeakBool, WeakFloat, WeakInt, join
from ..ragged import RaggedArray
from ..syntax import ops
from ..syntax.ir import (
  Alloc,
  ArrayParam,
  ArrayResult,
  Assign,
  Break,
  Check,
  Const,
  Continue,
  Expr,
  ForRange,
  Function,
  If,
  Incref,
  IndexScatter,
  Load,
  Null,
  Release,
  ReleaseScope,
  RtCall,
  Scope,
  Store,
  Var,
  While,
  is_trivial,
  walk_expr,
  walk_stmts,
)
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, imul, isub
from ..syntax.records import (
  ComplexArray,
  ComplexScalar,
  ComplexTypeVal,
  Record,
  RecordArrayView,
  StructuredRow,
  StructuredView,
  is_plain_record_class,
  record_type,
)
from ..syntax.values import (
  ArrayVal,
  BatchedVal,
  BoundMethod,
  ChainVal,
  Closure,
  EnumerateVal,
  FixedListVal,
  ListVal,
  Partial,
  ProductVal,
  PyFunc,
  RangeVal,
  Root,
  SuperInitCall,
  SuperProxy,
  TypeVal,
  Undefined,
  VecVal,
  ZipVal,
  describe,
)
from ..target import TargetProfile
from . import byte_keys, local_dicts, local_groups, local_sets
from .arrays import ArrayMixin, LiveRoots, Restart
from .signature import CODE_FUNCTIONS, STAGED, Key, Ref, Unsupported, classify, type_value, with_static_leaves
from .source import FunctionSource, assigned_names, get_source
from .ssa_emit import DirectSSAEmitter

MAX_INLINE_DEPTH = 100
_MISSING = object()


@dataclass
class Options:
  """Frontend switches (part of every specialization key)."""

  bounds_check: bool = True
  disjoint_inputs: bool = False  # selected by a runtime alias guard after ordinary elaboration
  parallel: bool = True
  fusion: bool = True
  tiling: bool = True
  tile_bytes: int = 256 * 1024
  blas: bool = False  # hand float matrix products to the BLAS NumPy uses
  skip: tuple = ()  # middle-end passes not to run
  target: TargetProfile = field(default_factory=TargetProfile)
  shape_specialization: bool = True  # demand-driven shape-bucket & divisibility guards
  fast_math: bool = False  # allow FP_RESCALED algebraic rewrites such as prod(exp(x)) -> exp(sum(x))
  verify: bool = False  # verify incremental AnalysisContext against fresh rebuild after every pass
  verify_contracts: bool = False  # check declarative pass contracts & abstract invariants (zero cost when off)

  def key(self) -> tuple:
    return (
      self.bounds_check,
      self.parallel,
      self.fusion,
      self.tiling,
      self.tile_bytes,
      self.blas,
      self.skip,
      self.target,
      self.shape_specialization,
      self.fast_math,
    )


@dataclass
class ElabState:
  """Assumptions that survive restarts of one specialization."""

  eager: set[int] = field(default_factory=set)
  strict: set[int] = field(default_factory=set)
  synthetic_origins: set[int] = field(default_factory=set)  # origins never visited by elab.eval()
  keep: list = field(default_factory=list)  # keeps AST nodes alive so ids stay unique
  hints: dict = field(default_factory=dict)
  static_leaves: set[int] = field(default_factory=set)
  static_implicit: set = field(default_factory=set)
  tokens: dict = field(default_factory=dict)  # stand-in origins for arrays made by the backward pass
  restarts: int = 0


@dataclass(eq=False)
class Implicit:
  """A global/closure value read by compiled code, re-fetched on every call."""

  key: tuple
  getter: Any
  type_key: Key
  static: frozenset[int]
  _fast: tuple | None = None


@dataclass(eq=False)
class Ret:
  value: Any = _MISSING
  target: Any = _MISSING
  vtype: Any = None
  flag: Var | None = None
  done: bool = False
  count: int = 0


@dataclass(eq=False)
class LoopCtx:
  node: ast.AST
  home: Scope
  pre_block: list
  scope: Scope
  carried: dict = field(default_factory=dict)
  post: dict = field(default_factory=dict)
  post_names: tuple = ()
  static: dict = field(default_factory=dict)
  ret_seen: bool = False
  exhausted: Var | None = None


@dataclass(eq=False)
class Frame:
  src: FunctionSource
  node: ast.AST
  env: dict
  lexical: Frame | None
  cells: dict | None
  globals: dict
  path: tuple
  scope: Scope
  entry_block: list
  entry_pos: int
  call_loc: SourceLocation | None
  locals: frozenset
  ret: Ret = field(default_factory=Ret)
  loops: list = field(default_factory=list)
  return_self: str | None = None


@dataclass(eq=False)
class TargetInfo:
  home: Scope
  hint_key: Any
  slot: Var | None = None
  assigned: list[ArrayVal] = field(default_factory=list)


@dataclass(eq=False)
class Elaborated:
  function: Function
  result_spec: tuple
  implicits: list[Implicit]
  writes_unknown: bool
  operators: str | None = None  # the function before the middle-end passes, formatted lazily on demand
  _operators_thunk: Any = None
  ssa_function: Any = None  # directly emitted Level-0 5-op ssa.Function when complete & verified
  ssa_bailout_reason: str | None = None
  input_mask: Any = None  # InputMask when record/dict fields were pruned or dict keys canonicalized
  projected_arg_keys: tuple | None = None
  projected_static: frozenset | None = None
  keep_arg_leaves: tuple[int, ...] | None = None


_MISSING_FACT = object()


class _TrackedDict(dict):
  """dict subclass that appends undo/redo records to `_log` when checkpointing."""

  __slots__ = ("_log",)

  def __init__(self):
    super().__init__()
    self._log: list | None = None

  def __setitem__(self, key, value):
    log = self._log
    if log is not None:
      old = super().get(key, _MISSING_FACT)
      if old is not value and old != value:
        super().__setitem__(key, value)
        log.append((0, self, key, old, value))
      return
    super().__setitem__(key, value)

  def __delitem__(self, key):
    log = self._log
    if log is not None:
      old = super().__getitem__(key)
      super().__delitem__(key)
      log.append((0, self, key, old, _MISSING_FACT))
      return
    super().__delitem__(key)

  def pop(self, key, *default):
    log = self._log
    if log is not None:
      if key in self:
        old = super().pop(key)
        log.append((0, self, key, old, _MISSING_FACT))
        return old
      return super().pop(key, *default)
    return super().pop(key, *default)

  def popitem(self):
    log = self._log
    if log is not None:
      key, old = super().popitem()
      log.append((0, self, key, old, _MISSING_FACT))
      return key, old
    return super().popitem()

  def setdefault(self, key, default=None):
    if key in self:
      return super().__getitem__(key)
    self[key] = default
    return default

  def update(self, *args, **kwargs):
    if self._log is None:
      super().update(*args, **kwargs)
      return
    tmp = dict(*args, **kwargs)
    for k, v in tmp.items():
      self[k] = v

  def clear(self):
    log = self._log
    if log is not None:
      for k, v in list(self.items()):
        log.append((0, self, k, v, _MISSING_FACT))
    super().clear()

  def __ior__(self, other):
    self.update(other)
    return self


class _TrackedSet(set):
  """set subclass that appends undo/redo records to `_log` when checkpointing."""

  __slots__ = ("_log",)

  def __init__(self):
    super().__init__()
    self._log: list | None = None

  def add(self, item):
    log = self._log
    if log is not None:
      if item not in self:
        super().add(item)
        log.append((1, self, item))
      return
    super().add(item)

  def update(self, *others):
    log = self._log
    if log is None:
      super().update(*others)
      return
    for other in others:
      for item in other:
        if item not in self:
          super().add(item)
          log.append((1, self, item))

  def discard(self, item):
    log = self._log
    if log is not None:
      if item in self:
        super().discard(item)
        log.append((2, self, item))
      return
    super().discard(item)

  def remove(self, item):
    log = self._log
    if log is not None:
      super().remove(item)
      log.append((2, self, item))
      return
    super().remove(item)

  def pop(self):
    log = self._log
    if log is not None:
      item = super().pop()
      log.append((2, self, item))
      return item
    return super().pop()

  def clear(self):
    log = self._log
    if log is not None:
      for item in list(self):
        log.append((2, self, item))
    super().clear()

  def difference_update(self, *others):
    if self._log is None:
      super().difference_update(*others)
      return
    for other in others:
      for item in list(other):
        self.discard(item)

  def intersection_update(self, *others):
    if self._log is None:
      super().intersection_update(*others)
      return
    keep = set(self)
    keep.intersection_update(*others)
    for item in list(self):
      if item not in keep:
        self.discard(item)

  def symmetric_difference_update(self, other):
    if self._log is None:
      super().symmetric_difference_update(other)
      return
    for item in list(other):
      if item in self:
        self.discard(item)
      else:
        self.add(item)

  def __ior__(self, other):
    self.update(other)
    return self

  def __isub__(self, other):
    self.difference_update(other)
    return self

  def __iand__(self, other):
    self.intersection_update(other)
    return self

  def __ixor__(self, other):
    self.symmetric_difference_update(other)
    return self


_BINOPS = {
    ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.FloorDiv: "floordiv",
    ast.Mod: "mod", ast.Pow: "pow", ast.BitAnd: "bitand", ast.BitOr: "bitor",
    ast.BitXor: "bitxor", ast.LShift: "lshift", ast.RShift: "rshift",
}  # fmt: skip
_CMPOPS = {ast.Eq: "eq", ast.NotEq: "ne", ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge"}
_UNARY = {ast.USub: "neg", ast.UAdd: "pos", ast.Invert: "invert"}
_SYMBOL = {
    "add": "+", "sub": "-", "mul": "*", "div": "/", "floordiv": "//", "mod": "%", "pow": "**",
    "bitand": "&", "bitor": "|", "bitxor": "^", "lshift": "<<", "rshift": ">>", "eq": "==",
    "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">=", "neg": "-", "pos": "+", "invert": "~",
}  # fmt: skip
_EXCEPTIONS = {
  n: getattr(builtins, n)
  for n in (
    "ValueError TypeError IndexError ZeroDivisionError AssertionError RuntimeError "
    "ArithmeticError AttributeError OverflowError KeyError NotImplementedError FloatingPointError"
  ).split()
}


def _sanitize(name: str) -> str:
  out = "".join(c if (c.isascii() and (c.isalnum() or c == "_")) else "_" for c in name)
  return out if out and not out[0].isdigit() else "v" + out


class Elaborator(ArrayMixin):
  def __init__(
    self,
    fn: pytypes.FunctionType,
    arg_keys: tuple,
    state: ElabState,
    options: Options,
    leaf_shapes: dict[int, tuple[int, ...]] | None = None,
    *,
    allow_input_mask: bool = False,
  ):
    self.state = state
    self.options = options
    self.leaf_shapes: dict[int, tuple[int, ...]] = {} if leaf_shapes is None else leaf_shapes
    self._allow_input_mask: bool = allow_input_mask
    self.dim_facts: dict[int, tuple] = {}
    self.dim_samples: dict[int, int] = {}
    self.root_fn = fn
    self.arg_keys = arg_keys
    self.fn_scope = Scope("function")
    self.scope = self.fn_scope
    self.entry_block: list = []
    self.body_block: list = []
    self.block = self.body_block
    self.loop_depth = 0
    self.par_depth = 0
    self.frames: list[Frame] = []
    self.node_stack: list[ast.AST] = []
    self.params: list = []
    self.param_origin: dict[int, tuple] = {}
    self._input_tracker: Any = None
    self._leaf_to_param_slice: dict[int, tuple[int, int]] = {}
    self.implicits: list[Implicit] = []
    self.implicit_cache: dict = {}
    self.array_params: list[ArrayParam] = []
    self.mutables: set[int] = set()
    self.nonneg: set[int] = _TrackedSet()
    self.not_one: set[int] = _TrackedSet()
    self.facts: dict[int, int] = _TrackedDict()
    self.bcast_leaves: dict[int, frozenset] = _TrackedDict()
    self.bcast_by_leaves: dict[frozenset, tuple[Var, int]] = _TrackedDict()
    self._enclosing_blocks: list[int] = []
    self._fact_log: list = []
    self._fact_depth: int = 0
    self.upper: dict[int, Expr] = {}
    self.stores: list = []
    self.frozen_posting_roots: set[Root] = set()
    self.writes_unknown = False
    self.journal: list | None = None
    self._write_journal: list | None = None
    self.targets: dict[int, TargetInfo] = {}
    self._dict_origins: dict[int, tuple] = {}
    self._keep: list = []
    self.results: list = []
    self.pure_defs: dict[int, Expr] = {}
    self.jam = None  # set while a tiled map collects its elements' reductions
    self.if_stack: list = []  # (frame, node) of the if statements with a run-time condition being elaborated
    self.reach: dict[int, set | None] = {}  # buffer of a merged array -> the allocations it may be
    self.lib_calls: list[tuple[str, int]] = []  # library functions being elaborated (name, frame depth)
    self._force_list_node: ast.AST | None = None  # ast.List bound to a mutated local list name
    self._pending_gather_checks: list = []
    self._loop_entry_stack: list = []
    self._nonzero_upper: dict[int, Expr] = {}
    self._perm_upper: dict[int, Expr] = {}
    self._fresh_bufs: dict[int, tuple[int, Any, Any]] = {}
    self.subfunctions: list[Function] = []
    self._modular_subs: dict = {}
    self._in_modular_sub: bool = False
    self._modular_call_hint: int = 0
    self._modular_tree_map_group: int = 0
    self._modular_capture_hook: Any = None
    self.ssa_emitter = DirectSSAEmitter()

  # ================================================================ plumbing

  @property
  def frame(self) -> Frame:
    return self.frames[-1]

  def emit(self, stmt) -> None:
    self.block.append(stmt)
    if self._fresh_bufs and self.journal is None:
      rt = (
        stmt
        if isinstance(stmt, RtCall)
        else (stmt.value if isinstance(stmt, Assign) and isinstance(stmt.value, RtCall) else None)
      )
      if rt is not None:
        for arg in rt.args:
          if isinstance(arg, Var):
            self._fresh_bufs.pop(arg.uid, None)
    if (sctx := getattr(self, "_ssa_ad_ctx", None)) is not None:
      bname = sctx.blame_override or (self.blame() if self.lib_calls else None)
      if bname is not None:
        sctx.stmt_blame[id(stmt)] = bname

  def tmp(self, e, name: str = "t") -> Expr:
    """Bind a non-trivial scalar expression to a fresh variable."""
    if isinstance(e, int):
      return Const(e, I)
    if is_trivial(e):
      return e
    v = Var(name, e.type)
    self.block.append(Assign(v, e))
    if e.type.kind in "iu":
      if self.is_nonneg(e):
        self.nonneg.add(v.uid)
      self.pure_defs[v.uid] = e
    return v

  def copy_scalar(self, e: Expr, name: str = "t") -> Expr:
    if isinstance(e, Const):
      return e
    v = Var(name, e.type)
    self.emit(Assign(v, e))
    return v

  def _push_fact_scope(self) -> int:
    self._fact_depth += 1
    if self._fact_depth == 1:
      log = self._fact_log
      log.clear()
      self.facts._log = log  # type: ignore[attr-defined]
      self.nonneg._log = log  # type: ignore[attr-defined]
      self.not_one._log = log  # type: ignore[attr-defined]
      self.bcast_leaves._log = log  # type: ignore[attr-defined]
      self.bcast_by_leaves._log = log  # type: ignore[attr-defined]
      return 0
    return len(self._fact_log)

  def _undo_facts_to(self, mark: int) -> None:
    log = self._fact_log
    while len(log) > mark:
      entry = log.pop()
      kind = entry[0]
      if kind == 1:
        set.discard(entry[1], entry[2])
      elif kind == 0:
        _, dct, key, old, _ = entry
        if old is _MISSING_FACT:
          dict.pop(dct, key, None)
        else:
          dict.__setitem__(dct, key, old)
      else:
        set.add(entry[1], entry[2])

  def _pop_fact_scope(self, mark: int, rollback: bool = True) -> None:
    if rollback:
      self._undo_facts_to(mark)
    self._fact_depth -= 1
    if self._fact_depth == 0:
      self._fact_log.clear()
      self.facts._log = None  # type: ignore[attr-defined]
      self.nonneg._log = None  # type: ignore[attr-defined]
      self.not_one._log = None  # type: ignore[attr-defined]
      self.bcast_leaves._log = None  # type: ignore[attr-defined]
      self.bcast_by_leaves._log = None  # type: ignore[attr-defined]

  def _replay_facts(self, delta: list) -> None:
    for entry in delta:
      kind = entry[0]
      if kind == 1:
        entry[1].add(entry[2])
      elif kind == 0:
        _, dct, key, _, new = entry
        if new is _MISSING_FACT:
          dct.pop(key, None)
        else:
          dct[key] = new
      else:
        entry[1].discard(entry[2])

  def save_facts(self):
    return (
      dict(self.facts),
      set(self.nonneg),
      set(self.not_one),
      dict(self.bcast_leaves),
      dict(self.bcast_by_leaves),
    )

  def restore_facts(self, saved) -> None:
    self.facts.clear()
    self.facts.update(saved[0])
    self.nonneg.clear()
    self.nonneg.update(saved[1])
    self.not_one.clear()
    self.not_one.update(saved[2])
    self.bcast_leaves.clear()
    self.bcast_leaves.update(saved[3])
    self.bcast_by_leaves.clear()
    self.bcast_by_leaves.update(saved[4])

  @contextlib.contextmanager
  def in_block(
    self, blk: list, scope: Scope | None = None, loop: bool = False, par: bool = False, full_axes: tuple = ()
  ):
    saved_block, saved_scope = self.block, self.scope
    fact_mark = self._push_fact_scope()
    self._enclosing_blocks.append(id(saved_block))
    self.block = blk
    if scope is not None:
      self.scope = scope
    self.loop_depth += loop
    self.par_depth += par
    if loop:
      self._loop_entry_stack.append(full_axes if full_axes else None)
    try:
      yield
    except BaseException:
      if self._pending_gather_checks:
        self._pending_gather_checks = [rec for rec in self._pending_gather_checks if rec.block is not blk]
      raise
    else:
      if self.journal is None:
        self._flush_gather_checks_in_block(blk)
    finally:
      if loop:
        self._loop_entry_stack.pop()
      self.loop_depth -= loop
      self.par_depth -= par
      self.block, self.scope = saved_block, saved_scope
      self._enclosing_blocks.pop()
      self._pop_fact_scope(fact_mark, rollback=True)

  @contextlib.contextmanager
  def trial(self):
    """Elaborate into a scratch block whose effects are discarded."""
    blk: list = []
    owned_len = len(self.scope.owned)
    stores_len = len(self.stores)
    journal, self.journal = self.journal, []
    write_journal, self._write_journal = self._write_journal, []
    pending_checks = list(self._pending_gather_checks)
    loop_entries = list(self._loop_entry_stack)
    writes = self.writes_unknown
    n_frames = len(self.frames)
    ssa_snap = self.ssa_emitter.snapshot()
    try:
      with self.in_block(blk):
        yield blk
    finally:
      for arr, uses in reversed(self.journal):
        arr.uses = uses
      self.journal = journal
      for p in self._write_journal:
        p.writes = False
      self._write_journal = write_journal
      self._pending_gather_checks = pending_checks
      self._loop_entry_stack = loop_entries
      del self.scope.owned[owned_len:]
      del self.stores[stores_len:]
      del self.frames[n_frames:]
      self.writes_unknown = writes
      self.ssa_emitter.restore(ssa_snap)

  def capture(self):
    """Snapshot the lexical context so user code can be elaborated later
    (when a delayed array is finally evaluated) exactly as it would have
    been now."""
    return (list(self.frames), [dict(f.env) for f in self.frames], list(self.node_stack))

  @contextlib.contextmanager
  def restored(self, ctx):
    frames, envs, nodes = ctx
    saved_frames, saved_nodes = self.frames, self.node_stack
    saved_envs = [f.env for f in frames]
    self.frames, self.node_stack = list(frames), list(nodes)
    for f, e in zip(frames, envs):
      f.env = dict(e)
    try:
      yield
    finally:
      for f, e in zip(frames, saved_envs):
        f.env = e
      self.frames, self.node_stack = saved_frames, saved_nodes

  def loc(self, node: ast.AST | None = None) -> SourceLocation | None:
    if not self.frames:
      return None
    if node is None:
      node = self.node_stack[-1] if self.node_stack else None
    fr = self.frame
    if node is not None and not hasattr(node, "lineno"):
      node = None
    return fr.src.location(node)

  def call_chain(self) -> tuple[SourceLocation, ...]:
    return tuple(f.call_loc for f in self.frames if f.call_loc is not None)

  def error(self, cls, message: str, node: ast.AST | None = None, hint: str | None = None) -> CompileError:
    return cls(message, self.loc(node), self.call_chain(), hint)

  def hint_get(self, key):
    return self.state.hints.get(key)

  def restart(self, why: str) -> None:
    raise Restart(why)

  # ============================================================== value types

  def vtype(self, v) -> tuple:
    """Hashable type descriptor of a compile-time value."""
    if isinstance(v, Expr):
      return ("s", v.type)
    if isinstance(v, ArrayVal):
      return ("a", v.elt, v.rank)
    if record := record_type(v):
      return ("rec", record, self.vtype(record.values(v)))
    if isinstance(v, tuple):
      return ("t", *[self.vtype(x) for x in v])
    if v is None:
      return ("n",)
    if isinstance(v, TypeVal):
      return ("ty", v.type)
    if isinstance(v, ComplexTypeVal):
      return ("cty", v.elt, v.weak)
    if isinstance(v, Closure):
      return ("cl", id(v.node))
    if isinstance(v, PyFunc):
      return ("fn", v.fn.__code__)
    if isinstance(v, str):
      return ("str", v)
    if isinstance(v, RangeVal):
      return ("r",)
    if isinstance(v, slice):
      return ("sl", self.vtype(v.start), self.vtype(v.stop), self.vtype(v.step))
    if isinstance(v, BoundMethod):
      return ("bm", v.name, self.vtype(v.obj))
    if isinstance(v, Undefined):
      return ("undef",)
    return ("o", id(v))

  def join_vtypes(self, a, b):
    if a is None:
      return b
    if b is None:
      return a
    if a == b:
      return a
    if a[0] != b[0]:
      return None
    if a[0] == "s":
      return ("s", join(a[1], b[1]))
    if a[0] == "a":
      if a[2] != b[2]:
        return None
      return ("a", join(a[1], b[1]).strong, a[2])
    if a[0] == "rec":
      parts = self.join_vtypes(a[2], b[2]) if a[1] == b[1] else None
      return ("rec", a[1], parts) if parts is not None else None
    if a[0] in ("t", "sl"):
      if len(a) != len(b):
        return None
      parts = [self.join_vtypes(x, y) for x, y in zip(a[1:], b[1:])]
      if any(p is None for p in parts):
        return None
      return (a[0], *parts)
    return None

  def describe_vtype(self, t) -> str:
    if t[0] == "s":
      return describe(Var("x", t[1]))
    if t[0] == "a":
      return f"array[{t[1].name}, {t[2]}d]"
    if t[0] == "rec":
      schema, fields = t[1], t[2][1:]
      parts = (f"{name}={self.describe_vtype(field)}" for name, field in zip(schema.names, fields))
      return f"{schema.cls.__name__}({', '.join(parts)})"
    if t[0] == "t":
      return "(" + ", ".join(self.describe_vtype(x) for x in t[1:]) + ")"
    if t[0] == "n":
      return "None"
    return {"cl": "function", "fn": "function", "ty": "dtype", "str": "str", "r": "range"}.get(t[0], "object")

  # ================================================================ targets

  def _preserve_dict_origin(self, src, dst):
    if type(src) is dict and id(src) in self._dict_origins:
      self._dict_origins[id(dst)] = self._dict_origins[id(src)]
      self._keep.append(dst)
    return dst

  def make_target(
    self,
    vt,
    like,
    name: str,
    home: Scope,
    hint_key=None,
    init_block: list | None = None,
    unknown_roots: bool = False,
  ):
    """A mutable twin of a value of type `vt` (for variables that merge)."""
    tag = vt[0]
    name = _sanitize(name)
    if tag == "s":
      var = Var(name, vt[1])
      self.mutables.add(var.uid)
      if init_block is not None:
        init_block.append(Assign(var, Const(0, vt[1])))
      return var
    if tag == "a":
      elt, rank = vt[1], vt[2]
      buf = Var(name, BufType(elt))
      off = Var(name + "_off", I)
      shape = tuple(Var(f"{name}_n{k}", I) for k in range(rank))
      strides = tuple(Var(f"{name}_s{k}", I) for k in range(rank))
      for v in (buf, off, *shape, *strides):
        self.mutables.add(v.uid)
      self.nonneg.update(v.uid for v in shape)
      if init_block is not None:
        init_block.append(Assign(buf, Null(buf.type)))
        for v in (off, *shape, *strides):
          init_block.append(Assign(v, ZERO))
      unknown = unknown_roots or (hint_key is not None and self.hint_get((hint_key, "roots")) == "unknown")
      arr = ArrayVal(
                elt, shape, buf=buf, offset=off, strides=strides,
                roots=None if unknown else LiveRoots((), hint_key),
            )  # fmt: skip
      self.targets[id(arr)] = TargetInfo(home, hint_key)
      self._keep.append(arr)
      return arr
    if tag == "rec":
      record = vt[1]
      built = record.build(
        self.make_target(vt[2], record.values(like), name, home, hint_key, init_block, unknown_roots)
      )
      return self._preserve_dict_origin(like, built)
    if tag in ("t", "sl"):
      likes = like if isinstance(like, tuple) else (like.start, like.stop, like.step)
      parts = tuple(
        self.make_target(
          t, x, f"{name}_{k}", home, None if hint_key is None else (hint_key, k), init_block, unknown_roots
        )
        for k, (t, x) in enumerate(zip(vt[1:], likes))
      )
      return parts if tag == "t" else slice(*parts)
    return like  # static values merge only with themselves

  def assign_target(self, target, v, _deferred: list[tuple[Var, Expr]] | None = None) -> None:
    top_level = _deferred is None
    deferred: list[tuple[Var, Expr]] = [] if top_level else _deferred
    if isinstance(target, Var):
      sv = self.as_scalar(v, "value")
      self.emit(Assign(target, cast(sv, target.type)))
      return
    elif isinstance(target, ArrayVal):
      info = self.targets[id(target)]
      c = self.as_concrete(self.cast_array(v, target.elt))
      info.assigned.append(c)
      buf_assign = Assign(target.buf, c.buf)
      self.emit(buf_assign)
      self.ssa_emitter.record_target_assign(buf_assign, target, c)
      self.emit(Assign(target.offset, c.offset))
      for tv, sv in zip(target.shape + target.strides, c.shape + c.strides):
        self.emit(Assign(tv, sv))
      roots = self.get_roots(c)
      # which allocations a merged variable may refer to, kept even when its
      # alias information is given up on: a store through it reaches only those
      source = roots if roots is not None else self.reach.get(c.buf.uid)
      mine = self.reach.setdefault(target.buf.uid, set())
      if source is None or mine is None:
        self.reach[target.buf.uid] = None
      else:
        mine |= source
      live = target.roots
      if isinstance(live, LiveRoots):
        if roots is None:
          self._roots_unknown(target, live)
        else:
          new = roots - live.known
          if new:
            if live.consulted:
              self._roots_unknown(target, live)
            else:
              live.known |= new
      if roots is None or any(r.scope is not None and not r.scope.encloses(info.home) for r in roots):
        if info.slot is None:
          info.slot = Var("keep", target.buf.type)
          info.home.owned.append(info.slot)
        self.emit(Incref(c.buf))
        if top_level:
          self.emit(Release(info.slot))
          self.emit(Assign(info.slot, c.buf))
        else:
          deferred.append((info.slot, c.buf))
      return
    elif record := record_type(target):
      self.assign_target(record.values(target), record.values(v), deferred)
    elif isinstance(target, tuple):
      for t, x in zip(target, v):
        self.assign_target(t, x, deferred)
    elif isinstance(target, slice):
      for t, x in zip((target.start, target.stop, target.step), (v.start, v.stop, v.step)):
        self.assign_target(t, x, deferred)
    if top_level and deferred:
      for slot, buf in deferred:
        self.emit(Release(slot))
        self.emit(Assign(slot, buf))

  def _roots_unknown(self, target: ArrayVal, live: LiveRoots) -> None:
    if live.consulted:
      if live.hint_key is None:
        raise InternalError("alias information of a merged array changed after use")
      self.state.hints[(live.hint_key, "roots")] = "unknown"
      self.restart("array aliasing")
    target.roots = None

  def refs_mutable(self, e: Expr) -> bool:
    return any(isinstance(x, Var) and x.uid in self.mutables for x in walk_expr(e))

  def snapshot(self, v):
    """Copy a value out of mutable variables (for simultaneous assignment)."""
    if isinstance(v, Expr):
      return self.copy_scalar(v) if self.refs_mutable(v) else v
    if isinstance(v, ArrayVal):
      if v.buf is None:
        return self.as_concrete(v)
      comps = (v.buf, v.offset, *v.shape, *v.strides)
      if not any(isinstance(c, Var) and c.uid in self.mutables for c in comps):
        return v
      buf = Var("snap", v.buf.type)
      snap_assign = Assign(buf, v.buf)
      self.emit(snap_assign)
      sn = ArrayVal(
                v.elt, tuple(self.copy_scalar(s) for s in v.shape), buf=buf,
                offset=self.copy_scalar(v.offset), strides=tuple(self.copy_scalar(s) for s in v.strides),
                roots=self.get_roots(v), contig=v.contig,
            )  # fmt: skip
      self.ssa_emitter.record_target_assign(snap_assign, sn, v)
      return sn
    if record := record_type(v):
      built = self._preserve_dict_origin(v, record.build(self.snapshot(x) for x in record.values(v)))
      if self._input_tracker is not None:
        self._input_tracker.propagate(v, built)
      return built
    if isinstance(v, tuple):
      built = tuple(self.snapshot(x) for x in v)
      if self._input_tracker is not None:
        self._input_tracker.propagate(v, built)
      return built
    return v

  @staticmethod
  def static_equal(a, b) -> bool:
    if a is b:
      return True
    if isinstance(a, Const) and isinstance(b, Const):
      return a.type is b.type and a.value == b.value and type(a.value) is type(b.value)
    if isinstance(a, TypeVal) and isinstance(b, TypeVal):
      return a.type is b.type
    if isinstance(a, str) and isinstance(b, str):
      return a == b
    if record := record_type(a):
      return record == record_type(b) and Elaborator.static_equal(record.values(a), record.values(b))
    if isinstance(a, tuple) and type(a) is type(b):
      return len(a) == len(b) and all(Elaborator.static_equal(x, y) for x, y in zip(a, b))
    return False

  # ============================================================== parameters

  def value_from_key(self, key: Key, source, pos: list[int], name: str = "arg"):
    """Build the compile-time value for a classified argument, creating
    IR parameters for its runtime leaves."""
    tag = key[0]
    name = _sanitize(name)
    if tag == "s":
      li = pos[0]
      p0 = len(self.params)
      v = Var(name, key[1])
      self.params.append(v)
      self.param_origin[v.uid] = (source, li)
      if source == "arg":
        self._leaf_to_param_slice[li] = (p0, len(self.params))
      pos[0] += 1
      return v
    if tag == "literal_int":
      return Const(key[1], WeakInt)
    if tag == "c":
      if source == "arg":
        self._leaf_to_param_slice[pos[0]] = (len(self.params), len(self.params))
      pos[0] += 1
      return Const(key[2], key[1])
    if tag == "a":
      leaf = pos[0]
      p0 = len(self.params)
      pos[0] += 1
      elt, rank, layout, ones = key[1], key[2], key[3], key[4]
      fixed = key[5] if len(key) > 5 else (None,) * rank  # dimensions this specialization is keyed on
      buf = Var(name, BufType(elt))
      off = Var(name + "_off", I)
      shape_vars = tuple(Var(f"{name}_n{k}", I) for k in range(rank))
      self.nonneg.update(v.uid for v in shape_vars)
      self.nonneg.add(off.uid)
      raw_shape = self.leaf_shapes.get(leaf) if source == "arg" else None
      spec_shape = raw_shape if self.options.shape_specialization else None
      if spec_shape is not None:
        from ..shape_lattice import classify_dim
      shape: list[Expr] = []
      for k, (v, one) in enumerate(zip(shape_vars, ones)):
        if one:
          shape.append(ONE)
        elif fixed[k] is not None:
          shape.append(Const(fixed[k], I))
        else:
          self.not_one.add(v.uid)
          self.param_origin[v.uid] = (source, (leaf, k))
          if raw_shape is not None and k < len(raw_shape):
            self.dim_samples[v.uid] = int(raw_shape[k])
            if spec_shape is not None:
              self.dim_facts[v.uid] = (leaf, k, classify_dim(int(raw_shape[k])))
          shape.append(v)
      lkind = layout if isinstance(layout, str) else layout[0]
      is_c = lkind == "C" or (lkind == "P" and layout[1] == tuple(range(rank)))
      if is_c:
        stride_vars = None
        stride_axes = None
        with self.in_entry():
          strides = self.c_strides(shape)
        is_packed = True
      elif lkind == "P":
        order = layout[1]
        stride_vars = None
        stride_axes = None
        with self.in_entry():
          ordered = self.c_strides([shape[ax] for ax in order])
          s_list: list[Expr] = [ONE] * rank
          for pos_i, ax in enumerate(order):
            s_list[ax] = ordered[pos_i]
          strides = tuple(s_list)
        is_packed = True
      elif lkind == "U":
        unit_ax = layout[1]
        stride_axes = tuple(k for k in range(rank) if k != unit_ax)
        stride_vars = tuple(Var(f"{name}_s{k}", I) for k in stride_axes)
        var_by_ax = dict(zip(stride_axes, stride_vars))
        strides = tuple(ONE if k == unit_ax else var_by_ax[k] for k in range(rank))
        is_packed = False
      else:
        stride_axes = tuple(range(rank))
        stride_vars = tuple(Var(f"{name}_s{k}", I) for k in range(rank))
        strides = stride_vars
        is_packed = False
      param = ArrayParam(buf, off, shape_vars, stride_vars, stride_axes=stride_axes)
      self.params.append(param)
      if source == "arg":
        self._leaf_to_param_slice[leaf] = (p0, len(self.params))
      self.array_params.append(param)
      root = Root(None, name, param)
      arr = ArrayVal(
                elt, tuple(shape), buf=buf, offset=off, strides=strides,
                roots=frozenset({root}), contig=is_c,
            )  # fmt: skip
      arr.inj = is_packed
      self.ssa_emitter.record_array(arr)
      return arr
    if tag == "rec":
      return key[1].build(self.value_from_key(key[2], source, pos, name))
    if tag == "t":
      return tuple(self.value_from_key(k, source, pos, f"{name}_{i}") for i, k in enumerate(key[1:]))
    if tag == "n":
      return None
    if tag == "str":
      return key[1]
    if tag == "set":
      return frozenset(v for _, v in key[1])
    if tag == "e":
      return Ellipsis
    if tag == "sl":
      parts = [self.value_from_key(k, source, pos, name) for k in key[1:]]
      return slice(*parts)
    if tag == "r":
      parts = [self.value_from_key(("s", WeakInt), source, pos, name) for _ in range(3)]
      return RangeVal(*parts)
    if tag == "ty":
      return self.type_val(key[1])
    if tag == "fn":
      code, cells = key[1], key[3]
      if isinstance(cells, Ref):
        return PyFunc(cells.obj, {})
      fn = CODE_FUNCTIONS[code]
      cell_values = {}
      for cname, ckey in cells:
        if ckey == ("unbound",):
          cell_values[cname] = Undefined(cname, "is a closure variable that has not been assigned yet")
        else:
          cell_values[cname] = self.value_from_key(ckey, source, pos, cname)
      def_values = (
        tuple(self.value_from_key(dk, source, pos, f"def{i}") for i, dk in enumerate(key[4])) if len(key) > 4 else None
      )
      kwdef_values = {k: self.value_from_key(vk, source, pos, k) for k, vk in key[5]} if len(key) > 5 else None
      return PyFunc(fn, cell_values, def_values, kwdef_values)
    if tag == "bm":
      fn_val = self.value_from_key(key[1], source, pos, f"{name}_fn")
      self_val = self.value_from_key(key[2], source, pos, f"{name}_self")
      return Partial(fn_val, (self_val,), {})
    if tag == "partial":
      fn_val = self.value_from_key(key[1], source, pos, f"{name}_fn")
      args_val = self.value_from_key(key[2], source, pos, f"{name}_args")
      kw_val = self.value_from_key(key[3], source, pos, f"{name}_kw")
      return Partial(fn_val, args_val, kw_val)
    if tag == "o":
      return key[1].obj
    raise InternalError(f"unknown key {key!r}")

  @contextlib.contextmanager
  def in_entry(self):
    saved = self.block
    self.block = self.entry_block
    try:
      yield
    finally:
      self.block = saved

  @staticmethod
  def type_val(t) -> TypeVal | ComplexTypeVal:
    if isinstance(t, ComplexTypeVal):
      return t
    if t is bool:
      return TypeVal(WeakBool)
    if t is int:
      return TypeVal(WeakInt)
    if t is float:
      return TypeVal(WeakFloat)
    return TypeVal(t)

  def implicit_value(self, key: tuple, getter, obj):
    """The value of a global / closure variable / default object.

    Data (scalars, arrays) becomes a hidden runtime parameter that is
    re-read on every call; everything else is guarded by identity."""
    hit = self.implicit_cache.get(key, _MISSING)
    if hit is not _MISSING:
      if self._modular_capture_hook is not None:
        return self._modular_capture_hook(key, hit)
      return hit
    leaves: list = []
    try:
      k = classify(obj, leaves)
    except Unsupported:
      self.implicit_cache[key] = obj
      return obj
    static_set = {i for kk, i in self.state.static_implicit if kk == key}
    for li, lf in enumerate(leaves):
      if isinstance(lf, np.ndarray) and lf.ndim == 1 and not lf.flags.writeable and 1 <= lf.shape[0] <= 65536:
        static_set.add((li, 0))
    static = frozenset(static_set)
    k2 = with_static_leaves(k, leaves, static)
    self.implicits.append(Implicit(key, getter, k2, static))
    value = self.value_from_key(k2, ("imp", key), [0], key[-1] if isinstance(key[-1], str) else "g")
    self.implicit_cache[key] = value
    if self._modular_capture_hook is not None:
      return self._modular_capture_hook(key, value)
    return value

  def lift(self, obj):
    """Convert a Python object met at compile time into a value."""
    if isinstance(obj, bool):
      return Const(obj, WeakBool)
    if isinstance(obj, int):
      return Const(int(obj), WeakInt)
    if isinstance(obj, float):
      return Const(obj, WeakFloat)
    if isinstance(obj, complex):
      return ComplexScalar(Const(obj.real, WeakFloat), Const(obj.imag, WeakFloat), python_complex=True)
    if obj is None or isinstance(obj, str) or obj is Ellipsis:
      return obj
    if isinstance(obj, np.complexfloating):
      elt = Float32 if obj.dtype.itemsize <= 8 else Float64
      return ComplexScalar(Const(float(obj.real), elt), Const(float(obj.imag), elt))
    if isinstance(obj, np.generic):
      try:
        tv = type_value(obj.dtype)
      except Unsupported as e:
        raise self.error(UnsupportedError, str(e)) from None
      return Const(obj.item(), tv)
    if record := record_type(obj):
      lifting = getattr(self, "_lifting_records", None)
      if lifting is None:
        lifting = self._lifting_records = set()
      oid = id(obj)
      if oid in lifting:
        raise self.error(UnsupportedError, f"cyclic object reference in {record.cls.__qualname__} is not supported")
      lifting.add(oid)
      try:
        return record.build(self.lift(x) for x in record.values(obj))
      finally:
        lifting.discard(oid)
    if isinstance(obj, tuple):
      return tuple(self.lift(x) for x in obj)
    try:
      tv = type_value(obj)
    except Unsupported as e:
      raise self.error(UnsupportedError, str(e)) from None
    if tv is not None:
      return self.type_val(tv)
    if isinstance(obj, functools.partial):
      return Partial(
        self.lift(obj.func),
        tuple(self.lift(a) for a in obj.args),
        {k: self.lift(v) for k, v in obj.keywords.items()},
      )
    if isinstance(obj, pytypes.MethodType) and (
      record_type(obj.__self__) is not None or isinstance(obj.__self__, type)
    ):
      from .. import lib

      if lib.lookup(obj) is not None:
        return obj
      return Partial(self.lift(obj.__func__), (self.lift(obj.__self__),), {})
    if hasattr(obj, "__parakeet_fn__"):
      obj = obj.__parakeet_fn__
    if isinstance(obj, pytypes.FunctionType):
      from .. import lib

      if obj in STAGED or lib.lookup(obj) is not None:
        return obj
    if isinstance(obj, (np.ndarray, bytes, bytearray, memoryview, mmap.mmap, pytypes.FunctionType, list)):
      return self.implicit_value(("const", id(obj)), lambda o=obj: o, obj)
    return obj

  def require_static(self, v, what: str):
    """Return the Python value of `v`, which must be known at compile time."""
    if isinstance(v, Const):
      return v.value
    if isinstance(v, Expr):
      # scalar arguments and array dimensions this value is computed from
      # become part of the specialization key; then it folds to a constant
      new_leaves: list = []
      new_implicit: list = []
      visited: set[int] = set()
      stack, seen, ok = [v], 0, True
      while stack:
        seen += 1
        if seen > 1000:
          ok = False
          break
        e = stack.pop()
        if isinstance(e, Var):
          if e.uid in visited:
            continue
          visited.add(e.uid)
          origin = self.param_origin.get(e.uid)
          if origin is not None:
            source, index = origin
            if source == "arg":
              new_leaves.append(index)
            else:
              new_implicit.append((source[1], index))
          elif e.uid in self.pure_defs:
            stack.append(self.pure_defs[e.uid])
          else:
            ok = False
            break
        elif isinstance(e, (ops.Prim, ops.Cast)):
          stack.extend(e.args if isinstance(e, ops.Prim) else (e.arg,))
        elif not isinstance(e, Const):
          ok = False
          break
      if ok and (new_leaves or new_implicit):
        self.state.static_leaves.update(new_leaves)
        self.state.static_implicit.update(new_implicit)
        self.restart("static argument")
    if isinstance(v, Expr):
      raise self.error(
        StaticValueError,
        f"{what} must be a compile-time constant",
        hint="use a literal, or a value computed only from literals and scalar arguments "
        "passed directly to the compiled function",
      )
    return v

  def static_int(self, v, what: str) -> int:
    if isinstance(v, ArrayVal) and v.rank == 0:
      v = self.elem(v, ())
    value = self.require_static(v, what)
    if isinstance(value, bool) or not isinstance(value, int):
      raise self.error(TypeInferenceError, f"{what} must be an integer, got {describe(v)}")
    return value

  def static_bool(self, v, what: str) -> bool:
    value = self.require_static(v, what)
    if not isinstance(value, (bool, int)):
      raise self.error(TypeInferenceError, f"{what} must be a boolean, got {describe(v)}")
    return bool(value)

  # ================================================================== entry

  def run(self) -> Elaborated:
    from .input_mask import (
      InputAccessTracker,
      param_var_uids,
      prune_dead_entry_stmts,
      remap_dim_facts,
      remap_static_leaves,
    )

    # variable names only need to be unique within one function; restarting
    # the numbering makes the generated source (and so the on-disk cache
    # key) independent of what was compiled before
    Var._counter = 0
    fn = self.root_fn
    src = get_source(fn)
    pos = [0]
    tracker = InputAccessTracker() if self._allow_input_mask else None
    self._input_tracker = tracker
    arg_values = []
    for k, n in zip(self.arg_keys[1], self.arg_keys[0]):
      leaf_start = pos[0]
      val = self.value_from_key(k, "arg", pos, n)
      if tracker is not None:
        tracker.register_arg(k, val, leaf_start)
      arg_values.append(val)
    self.n_arg_leaves = pos[0]
    cell_params_start = len(self.params)
    cells = {}
    for cname, ckey in self.arg_keys[2]:
      if ckey == ("unbound",):
        cells[cname] = Undefined(cname, "is a closure variable that has not been assigned yet")
      else:
        cells[cname] = self.value_from_key(ckey, "arg", pos, cname)
    total_leaves = pos[0]
    if self.options.disjoint_inputs:
      for param in self.array_params:
        param.disjoint = True
    root = PyFunc(fn, cells)
    self._deferred_restart: str | None = None
    self._deferred_count: int = 0
    self._deferred_keys: set[int] = set()
    try:
      result = self.call_user(root, [], {}, None, env=dict(zip(self.arg_keys[0], arg_values)))
      self._check_returned_delayed_views(result)
      spec = self.export(result)
      self._flush_gather_checks_in_block(self.body_block)
    except CompileError as e:
      if self._deferred_restart is not None:
        raise Restart(self._deferred_restart) from None
      if e.location is None and self.frames:
        e.location = self.loc()
      raise
    if self._deferred_restart is not None:
      raise Restart(self._deferred_restart)

    # Prune dead pure entry-block stride computations and cross-check tracked
    # record/dict field accesses against actual IR variable references.
    input_mask = None
    proj_arg_keys: tuple | None = None
    proj_static: frozenset | None = None
    keep_arg_leaves_t: tuple[int, ...] | None = None
    if tracker is not None:
      self.entry_block, used_uids = prune_dead_entry_stmts(
        self.entry_block, self.body_block, self.results, self.subfunctions
      )
      static_leaf_indices: set[int] = set()
      for st_entry in self.state.static_leaves:
        if isinstance(st_entry, int):
          static_leaf_indices.add(st_entry)
        elif isinstance(st_entry, tuple) and len(st_entry) == 2:
          static_leaf_indices.add(int(st_entry[0]))
      used_arg_leaves: set[int] = set()
      for li in range(self.n_arg_leaves):
        if li in static_leaf_indices:
          used_arg_leaves.add(li)
          continue
        pslice = self._leaf_to_param_slice.get(li)
        if pslice is not None:
          p0, p1 = pslice
          for p in self.params[p0:p1]:
            if any(u in used_uids for u in param_var_uids(p)):
              used_arg_leaves.add(li)
              break

      cand_mask = tracker.finalize(used_arg_leaves)
      if not cand_mask.is_identity:
        input_mask = cand_mask
        proj_arg_keys, keep_arg_leaves = input_mask.project_key_and_leaf_order(self.arg_keys[1])
        keep_arg_leaves_t = tuple(keep_arg_leaves)
        old_to_new_leaf: dict[int, int] = {old_i: new_i for new_i, old_i in enumerate(keep_arg_leaves)}
        for offset, old_i in enumerate(range(self.n_arg_leaves, total_leaves)):
          old_to_new_leaf[old_i] = len(keep_arg_leaves) + offset
        new_params: list = []
        for old_li in keep_arg_leaves:
          p0, p1 = self._leaf_to_param_slice[old_li]
          new_params.extend(self.params[p0:p1])
        new_params.extend(self.params[cell_params_start:])
        self.params = new_params
        self.dim_facts = remap_dim_facts(self.dim_facts, old_to_new_leaf)
        proj_static = remap_static_leaves(frozenset(self.state.static_leaves), old_to_new_leaf)

    function = Function(
            _sanitize(fn.__name__), self.params, self.entry_block + self.body_block,
            self.results, self.fn_scope, src.location(),
            dim_facts=self.dim_facts, dim_samples=self.dim_samples,
            subfunctions=self.subfunctions,
        )  # fmt: skip
    ssa_fn, ssa_bailout = self.ssa_emitter.emit_function(function, lift_control_flow=True, verify=True)
    function._ssa_function = ssa_fn
    function._ssa_direct_bailout_reason = ssa_bailout
    return Elaborated(
      function,
      spec,
      self.implicits,
      self.writes_unknown,
      ssa_function=ssa_fn,
      ssa_bailout_reason=ssa_bailout,
      input_mask=input_mask,
      projected_arg_keys=proj_arg_keys,
      projected_static=proj_static,
      keep_arg_leaves=keep_arg_leaves_t,
    )

  def _check_returned_delayed_views(self, v) -> None:
    """If multiple returned arrays share an unmaterialized delayed view root
    (e.g. `return base, base[1:]`), materialize the root so the returned
    NumPy arrays share memory as expected."""
    seen: dict[int, ArrayVal] = {}

    def walk(x):
      if isinstance(x, ArrayVal):
        if x.buf is None:
          root_d = self._delayed_view_root(x)
          rid = id(root_d)
          if rid in seen:
            if root_d.origin is not None:
              self._conflict_delayed_view_root(root_d, "returned array and view must share memory")
          else:
            seen[rid] = root_d
        return
      if isinstance(x, ListVal):
        for item in x.items:
          walk(item)
        return
      if record := record_type(x):
        for item in record.values(x):
          walk(item)
        return
      if isinstance(x, tuple):
        for item in x:
          walk(item)

    walk(v)

  def export(self, v) -> tuple:
    """Turn the function's result into IR results plus a decoding spec."""
    if isinstance(v, local_groups.GroupMap):
      raise self.error(UnsupportedError, "returning a mutable defaultdict is unsupported")
    if isinstance(v, local_sets.LocalSet):
      raise self.error(
        UnsupportedError, "returning a mutable set is unsupported; return sorted(s) or np.array(sorted(s))"
      )
    if isinstance(v, local_dicts.LocalDict):
      keep = local_dicts._active_slots(self, v)
      ks = local_dicts.keys_view(self, v, keep=keep)
      vs = local_dicts.values_view(self, v, keep=keep)
      return ("local_dict", self.export((ks, vs)))
    if isinstance(v, byte_keys.ByteRows):
      return ("byte_rows", self.export((v.ids, v.arena, v.offsets)))
    if isinstance(v, local_sets.SortedRows):
      return ("sorted_rows", v.tuple_keys, self.export(v.columns))

    if isinstance(v, VecVal):
      return self.export(self.vec_to_array(v))
    if isinstance(v, FixedListVal):
      return self.export(self.fixed_list_to_array(v))
    if isinstance(v, ListVal):
      try:
        with self.trial():
          self.as_array(v)
      except ParakeetError:
        return self.export(tuple(v.items))
      return self.export(self.as_array(v))
    if isinstance(v, Expr):
      self.results.append(self.tmp(v, "res"))
      return ("s", v.type)
    if isinstance(v, ArrayVal):
      c = self.as_concrete(v)
      self.emit(Incref(c.buf))
      self.results.append(ArrayResult(c.buf, c.offset, c.shape, c.strides, c.elt))
      return ("a", c.elt, c.rank, True) if v.readonly else ("a", c.elt, c.rank)
    if record := record_type(v):
      if self._input_tracker is not None:
        self._input_tracker.mark_opaque(v)
      return ("rec", record, self.export(record.values(v)))
    if isinstance(v, tuple):
      return ("t", *[self.export(x) for x in v])
    if v is None:
      return ("n",)
    if isinstance(v, str):
      return ("static", v)
    if isinstance(v, TypeVal):
      return ("static", v.type.dtype if not v.type.weak else v.type.python_type())
    if isinstance(v, ComplexTypeVal):
      return ("static", complex if v.weak else v.dtype)
    if isinstance(v, RangeVal):
      for part in (v.start, v.stop, v.step):
        self.results.append(self.tmp(cast(part, WeakInt), "res"))
      return ("r",)
    if isinstance(v, Undefined):
      raise self.error(CompileError, f"result variable '{v.name}' {v.reason}")
    raise self.error(
      UnsupportedError,
      f"cannot return a {describe(v)} from compiled code to Python",
      hint="compiled functions can return scalars, arrays, tuples of those, or None",
    )

  # ================================================================ calling

  def call_user(
    self,
    fnval,
    args: list,
    kwargs: dict,
    node: ast.AST | None,
    env: dict | None = None,
    *,
    return_self_param: bool = False,
  ):
    if isinstance(fnval, PyFunc) and env is None:
      from ..lib.adverbs import CUSTOM_JVP_RULES, CUSTOM_VJP_RULES

      raw_fn = fnval.fn
      guard = getattr(self, "_in_custom_ad", None)
      if guard is None:
        guard = self._in_custom_ad = set()
      if id(raw_fn) not in guard:
        ssa_ctx = getattr(self, "_ssa_ad_ctx", None)
        jvp_entry = CUSTOM_JVP_RULES.get(raw_fn)
        if jvp_entry is not None and ssa_ctx is not None and ssa_ctx.mode == "jvp":
          from ..ssa.frontend_ad import custom_jvp_call

          rule_fn, flat_args = jvp_entry
          guard.add(id(raw_fn))
          try:
            return custom_jvp_call(self, fnval, self.lift(rule_fn), args, kwargs, flat_args=flat_args)
          finally:
            guard.discard(id(raw_fn))
        vjp_entry = CUSTOM_VJP_RULES.get(raw_fn)
        if vjp_entry is not None and ssa_ctx is not None and ssa_ctx.mode in ("vjp", "hvp"):
          from ..ssa.frontend_ad import custom_vjp_call

          fwd_fn, bwd_fn = vjp_entry
          guard.add(id(raw_fn))
          try:
            return custom_vjp_call(
              self, fnval, self.lift(fwd_fn), None if bwd_fn is None else self.lift(bwd_fn), args, kwargs
            )
          finally:
            guard.discard(id(raw_fn))
    if isinstance(fnval, PyFunc):
      try:
        src = get_source(fnval.fn)
      except CompileError as e:
        if e.location is None:
          e.location, e.call_chain = self.loc(node), self.call_chain()
        raise
      fnode = src.node
      lexical = None
      cells = fnval.cells
      if cells is None:
        cells = self._lift_cells(fnval.fn)
        fnval.cells = cells
      gl = fnval.fn.__globals__
      name = fnval.fn.__name__
    else:
      src = fnval.frame.src
      fnode = fnval.node
      lexical = fnval.frame
      cells = None
      gl = fnval.frame.globals
      name = fnval.name
    if any(f.node is fnode for f in self.frames):
      raise self.error(
        UnsupportedError,
        f"recursive call to {name}()",
        node,
        hint="Parakeet inlines every call, so recursion cannot be compiled; rewrite it as a loop",
      )
    if len(self.frames) >= MAX_INLINE_DEPTH:
      raise self.error(UnsupportedError, f"calls nested more than {MAX_INLINE_DEPTH} deep", node)
    call_loc = self.loc(node) if self.frames else None
    if env is None:
      env = self.bind_arguments(fnval, fnode, name, args, kwargs, node)
    else:
      env = {k: self.bindable(v, k) for k, v in env.items()}
    sub_src = src if src.node is fnode else FunctionSource(fnode, src.filename, name)
    if self.journal is None and self._deferred_restart is None:
      _, _, multi2_params = sub_src.eager_hints()
      if multi2_params:
        for pname in multi2_params:
          val = env.get(pname)
          if (
            isinstance(val, ArrayVal)
            and val.buf is None
            and val.depth == self.loop_depth
            and val.epoch == len(self.stores)
            and self._is_expensive_delayed(val)
          ):
            env[pname] = self.as_concrete(val)
    sig = tuple(self.vtype(v) for v in env.values())
    parent_path = self.frame.path if self.frames else ()
    local_names = _local_names(fnode)
    if not return_self_param and self.frames:
      from .modular import try_call_modular

      mod_ok, mod_res = try_call_modular(
        self,
        fnval,
        fnode,
        name,
        env,
        sub_src,
        lexical,
        cells,
        gl,
        node,
        call_loc,
        local_names,
        parent_path,
        sig,
      )
      if mod_ok and self._input_tracker is not None:
        for mv in env.values():
          self._input_tracker.mark_opaque(mv)
      if mod_ok:
        return mod_res
    path = parent_path + ((id(node) if node is not None else 0, id(fnode), sig),)
    return_self_name: str | None = None
    if return_self_param:
      all_pos = [*fnode.args.posonlyargs, *fnode.args.args]
      if not all_pos:
        raise self.error(UnsupportedError, "record __init__ must accept an explicit self parameter", node)
      return_self_name = all_pos[0].arg
    frame = Frame(
            sub_src, fnode, env, lexical, cells, gl, path, self.scope, self.block,
            len(self.block), call_loc, local_names, return_self=return_self_name,
        )  # fmt: skip
    fact_mark = self._push_fact_scope()
    # Do not leak an enclosing unrolled-loop / tree_map modularization hint into inner helper
    # calls inside an inlined callee (e.g. Tensor.__matmul__ / Tensor.mean inside a block).
    saved_mod_hint = self._modular_call_hint
    saved_tm_group = self._modular_tree_map_group
    self._modular_call_hint = 0
    self._modular_tree_map_group = 0
    self.frames.append(frame)
    depth = len(self.node_stack)
    try:
      if isinstance(fnode, ast.Lambda):
        result = self.eval(fnode.body)
      else:
        terminated = self.exec_block(fnode.body)
        if return_self_name is not None and not terminated:
          self.exec_Return(ast.Return(value=None))
        ret = frame.ret
        if ret.target is not _MISSING:
          result = (
            self._refine_merged_target(ret.target, self._subblock_defined_uids(frame.entry_block[frame.entry_pos :]))
            if terminated
            else ret.target
          )
        elif ret.done:
          result = ret.value
        else:
          result = None
    finally:
      self._modular_call_hint = saved_mod_hint
      self._modular_tree_map_group = saved_tm_group
      del self.node_stack[depth:]
      self.frames.pop()
      if self.block is not frame.entry_block:
        self.block = frame.entry_block
        self._pop_fact_scope(fact_mark, rollback=True)
      else:
        self._pop_fact_scope(fact_mark, rollback=False)
    return result

  def _lift_cells(self, fn) -> dict:
    cells = {}
    code = fn.__code__
    for cname, cell in zip(code.co_freevars, fn.__closure__ or ()):
      try:
        contents = cell.cell_contents
      except ValueError:
        cells[cname] = Undefined(cname, "is a closure variable that has not been assigned yet")
        continue
      if isinstance(
        contents,
        (
          bool,
          int,
          float,
          np.generic,
          np.ndarray,
          bytes,
          bytearray,
          memoryview,
          mmap.mmap,
          tuple,
          list,
          pytypes.FunctionType,
        ),
      ):
        cells[cname] = self.implicit_value(("cell", id(cell), cname), lambda c=cell: c.cell_contents, contents)
      else:
        cells[cname] = self.lift(contents)
    return cells

  def bind_arguments(self, fnval, fnode, name: str, args: list, kwargs: dict, node) -> dict:
    a: ast.arguments = fnode.args
    positional = [p.arg for p in a.posonlyargs + a.args]
    n_posonly = len(a.posonlyargs)
    env: dict[str, Any] = {}
    if len(args) > len(positional) and a.vararg is None:
      raise self.error(
        TypeInferenceError,
        f"{name}() takes {len(positional)} positional argument{'s' * (len(positional) != 1)} "
        f"but {len(args)} were given",
        node,
      )
    for pname, v in zip(positional, args):
      env[pname] = v
    if a.vararg is not None:
      env[a.vararg.arg] = tuple(args[len(positional) :])
    kwonly = [p.arg for p in a.kwonlyargs]
    extra_kw: dict[str, Any] = {}
    for k, v in kwargs.items():
      if k in env and k in positional:
        raise self.error(TypeInferenceError, f"{name}() got multiple values for argument '{k}'", node)
      if (k in positional and positional.index(k) >= n_posonly) or k in kwonly:
        env[k] = v
      elif a.kwarg is not None:
        extra_kw[k] = v
      else:
        raise self.error(TypeInferenceError, f"{name}() got an unexpected keyword argument '{k}'", node)
    if a.kwarg is not None:
      env[a.kwarg.arg] = extra_kw
    # defaults
    if isinstance(fnval, PyFunc):
      fn = fnval.fn
      if fnval.defaults is not None:
        first = len(positional) - len(fnval.defaults)
        for i, pname in enumerate(positional):
          if pname not in env and i >= first:
            env[pname] = fnval.defaults[i - first]
      else:
        n_def = len(fn.__defaults__ or ())
        first = len(positional) - n_def
        for i, pname in enumerate(positional):
          if pname not in env and i >= first:
            env[pname] = self._default(fn, i - first, None)
      if fnval.kw_defaults is not None:
        for pname in kwonly:
          if pname not in env and pname in fnval.kw_defaults:
            env[pname] = fnval.kw_defaults[pname]
      else:
        for pname in kwonly:
          if pname not in env and fn.__kwdefaults__ and pname in fn.__kwdefaults__:
            env[pname] = self._default(fn, None, pname)
    else:
      first = len(positional) - len(fnval.defaults)
      for i, pname in enumerate(positional):
        if pname not in env and i >= first:
          env[pname] = fnval.defaults[i - first]
      for pname in kwonly:
        if pname not in env and pname in fnval.kw_defaults:
          env[pname] = fnval.kw_defaults[pname]
    missing = [p for p in positional + kwonly if p not in env]
    if missing:
      raise self.error(
        TypeInferenceError,
        f"{name}() missing {len(missing)} required argument{'s' * (len(missing) != 1)}: "
        + ", ".join(repr(m) for m in missing),
        node,
      )
    # parameters are variables: bind them like assignments
    order = positional + ([a.vararg.arg] if a.vararg else []) + kwonly + ([a.kwarg.arg] if a.kwarg else [])
    return {p: self.bindable(env[p], p) for p in order}

  def _default(self, fn, index, kwname):
    if index is not None:
      obj = fn.__defaults__[index]
      key = ("default", id(fn), index)

      def getter(fn=fn, index=index):
        return fn.__defaults__[index]

    else:
      obj = fn.__kwdefaults__[kwname]
      key = ("kwdefault", id(fn), kwname)

      def getter(fn=fn, kwname=kwname):
        return fn.__kwdefaults__[kwname]

    if isinstance(obj, (np.ndarray, bytes, bytearray, memoryview, mmap.mmap, pytypes.FunctionType, list)) or hasattr(
      obj, "__parakeet_fn__"
    ):
      return self.implicit_value(key, getter, obj)
    return self.lift(obj)

  def call(self, fn, args: list, kwargs: dict | None = None, node: ast.AST | None = None):
    """Call any callable value."""
    kwargs = kwargs or {}
    if getattr(fn, "__parakeet_core_op__", False):
      return fn._elaborate_call(self, args, kwargs, node)
    if isinstance(fn, (PyFunc, Closure)):
      return self.call_user(fn, args, kwargs, node)
    from .. import lib

    if fn is defaultdict:
      if len(args) != 1 or kwargs:
        raise self.error(UnsupportedError, "defaultdict requires one supported factory", node)
      factory = args[0]
      if isinstance(factory, TypeVal) and factory.type in (WeakInt, WeakFloat):
        factory = int if factory.type is WeakInt else float
      if factory not in (list, set, int, float):
        raise self.error(UnsupportedError, "defaultdict factory must be list, set, int or float", node)
      return local_groups.GroupMap(self, node, factory)
    if fn is set:
      if len(args) > 1 or kwargs:
        raise self.error(TypeInferenceError, "set() takes at most one iterable", node)
      value = local_sets.new(self, node)
      if args:
        local_sets.mutate(self, value, "update", args[0])
      return value
    if fn is dict:
      origin = (self.frame.path, id(node))
      if args or kwargs:
        if len(args) == 1 and not kwargs and isinstance(args[0], dict):
          d_out = dict(args[0])
          self._dict_origins[id(d_out)] = origin
          self._keep.append(d_out)
          return d_out
        if not args and kwargs:
          d_out = dict(kwargs)
          self._dict_origins[id(d_out)] = origin
          self._keep.append(d_out)
          return d_out
        raise self.error(
          UnsupportedError, "dict() with non-keyword iterable arguments is unsupported; use a dict comprehension", node
        )
      if self.hint_get((*origin, "dict_schema")) is not None:
        return local_dicts.new(self, origin)
      d_out = {}
      self._dict_origins[id(d_out)] = origin
      self._keep.append(d_out)
      return d_out
    if fn is RaggedArray:
      if len(args) + len(kwargs) != 2:
        raise self.error(TypeInferenceError, "RaggedArray() expects (values, offsets)", node)
      vals = args[0] if len(args) >= 1 else kwargs.get("values")
      offs = args[1] if len(args) >= 2 else kwargs.get("offsets")
      if vals is None or offs is None:
        raise self.error(TypeInferenceError, "RaggedArray() expects (values, offsets)", node)
      return RaggedArray(vals, self.as_array(offs, "RaggedArray offsets"))
    if isinstance(fn, type) and issubclass(fn, tuple) and hasattr(fn, "_fields"):
      try:
        result = fn(*args, **kwargs)
      except TypeError as e:
        raise self.error(TypeInferenceError, str(e), node) from None
      # Explicit arguments are already staged. Only Python-supplied defaults need lifting.
      return tuple.__new__(
        fn,
        (
          self.lift(value) if i >= len(args) and name not in kwargs else value
          for i, (name, value) in enumerate(zip(fn._fields, result))
        ),
      )
    if (
      isinstance(fn, type)
      and is_dataclass(fn)
      and getattr(fn, "__dataclass_params__", None) is not None
      and (not fn.__module__.startswith("parakeet.") or getattr(fn, "__parakeet_record__", False))
    ):
      return self._construct_dataclass(fn, args, kwargs, node)
    if fn is pytypes.SimpleNamespace:
      if args:
        raise self.error(TypeInferenceError, "SimpleNamespace() inside @jit expects keyword arguments only", node)
      names = tuple(sorted(kwargs.keys()))
      return Record(pytypes.SimpleNamespace, names).build([kwargs[k] for k in names])
    if fn is super:
      return self._eval_super_call(args, kwargs, node)
    if isinstance(fn, SuperInitCall):
      if fn.fn is None:
        if args or kwargs:
          raise self.error(TypeInferenceError, "object.__init__() takes no arguments", node)
        return None
      if fn.self_var is None:
        raise self.error(UnsupportedError, "super().__init__() requires a local self variable", node)
      updated_self = self.call_user(self.lift(fn.fn), [fn.obj, *args], kwargs, node, return_self_param=True)
      self.bind(fn.self_var, updated_self)
      return None
    if isinstance(fn, type) and is_plain_record_class(fn):
      return self._construct_record_class(fn, args, kwargs, node)
    if isinstance(fn, operator.itemgetter):
      if len(args) != 1 or kwargs:
        raise self.error(TypeInferenceError, "itemgetter expected 1 positional argument", node)
      items = fn.__reduce__()[1]
      if len(items) == 1:
        return self.getitem(args[0], self.lift(items[0]), node)
      return tuple(self.getitem(args[0], self.lift(it), node) for it in items)
    if isinstance(fn, operator.attrgetter):
      if len(args) != 1 or kwargs:
        raise self.error(TypeInferenceError, "attrgetter expected 1 positional argument", node)
      attrs = fn.__reduce__()[1]

      def _get_path(obj, path: str):
        cur = obj
        for part in path.split("."):
          cur = self.getattr(cur, part, node)
        return cur

      if len(attrs) == 1:
        return _get_path(args[0], attrs[0])
      return tuple(_get_path(args[0], a) for a in attrs)
    if (rec := record_type(fn)) is not None and rec.cls is not dict:
      raw_call = inspect.getattr_static(rec.cls, "__call__", None)
      if isinstance(raw_call, pytypes.FunctionType):
        return self.call_user(self.lift(raw_call), [fn, *args], kwargs, node)
    if isinstance(fn, type) and issubclass(fn, enum.IntEnum):
      if len(args) != 1 or kwargs:
        raise self.error(TypeInferenceError, f"{fn.__name__}() takes 1 positional argument", node)
      val = self.as_scalar(args[0], f"argument of {fn.__name__}()")
      if val.type.kind not in "iub":
        raise self.error(TypeInferenceError, f"{fn.__name__}() expects an integer, got {describe(val)}", node)
      return cast(val, WeakInt)
    if isinstance(fn, BoundMethod):
      if isinstance(fn.obj, local_groups.BucketWriter):
        if len(args) != 1 or kwargs:
          raise self.error(TypeInferenceError, "defaultdict bucket mutation expects one argument", node)
        bucket = fn.obj
        if fn.name == "update":
          n, getter = self.iter_source(args[0])
          i = Var("bucket_item", I)
          sc = Scope("loop")
          body = []
          with self.in_block(body, sc, loop=True):
            local_groups.add(self, bucket.groups, bucket.key, getter(i))
            self.emit(ReleaseScope(sc))
          self.emit(ForRange(i, ZERO, n, ONE, body, sc))
        else:
          local_groups.add(self, bucket.groups, bucket.key, args[0])
        return None
      if isinstance(fn.obj, local_groups.GroupMap):
        if fn.name == "items" and not args and not kwargs:
          return local_groups.Items(local_groups.freeze(self, fn.obj))
        if fn.name == "keys" and not args and not kwargs:
          entries = local_groups.freeze(self, fn.obj)
          perm = entries.get_permutation(self)
          cols = tuple(self.as_concrete(self.getitem(col, perm)) for col in entries.keys)
          if entries.tuple_keys == "bytes":
            return byte_keys.ByteRows(cols[0], entries.byte_arena, entries.byte_offsets)
          return local_sets.SortedRows(cols, entries.tuple_keys)
        if fn.name == "get" and len(args) == 2 and not kwargs:
          entries, row = local_groups.lookup(self, fn.obj, args[0])
          default = args[1]
          if fn.obj.factory in (int, float):
            return local_sets._call(self, local_groups._get_scalar, entries.values, row, default)
          if isinstance(default, (ListVal, tuple)) and not (default.items if isinstance(default, ListVal) else default):
            # A missing empty bucket is the zero-width slice at offset 0.
            first = self.tmp(ops.imax(row, ZERO), "bucket_first")
            last = self.tmp(ops.imax(iadd(row, ONE), ZERO), "bucket_last")
            return self.getitem(
              entries.values, slice(self.elem(entries.offsets, (first,)), self.elem(entries.offsets, (last,)))
            )
          return local_sets._call(self, local_groups._get, entries.offsets, entries.values, row, default)
        raise self.error(
          UnsupportedError, "defaultdict.get requires an explicit array default of the bucket type", node
        )
      if isinstance(fn.obj, local_sets.LocalSet):
        if len(args) != 1 or kwargs:
          raise self.error(TypeInferenceError, f"set.{fn.name} expects one argument", node)
        local_sets.mutate(self, fn.obj, fn.name, args[0])
        return None
      if isinstance(fn.obj, local_dicts.LocalDict):
        if fn.name == "get":
          if not 1 <= len(args) <= 2 or kwargs:
            raise self.error(TypeInferenceError, "dict.get() takes 1 or 2 positional arguments", node)
          return local_dicts.get(self, fn.obj, args[0], args[1] if len(args) == 2 else None)
        if fn.name == "pop":
          if not 1 <= len(args) <= 2 or kwargs:
            raise self.error(TypeInferenceError, "dict.pop() takes 1 or 2 positional arguments", node)
          if len(args) == 2:
            return local_dicts.pop(self, fn.obj, args[0], args[1])
          return local_dicts.pop(self, fn.obj, args[0])
        if fn.name == "clear":
          if args or kwargs:
            raise self.error(TypeInferenceError, "dict.clear() takes no arguments", node)
          local_dicts.clear(self, fn.obj)
          return None
        if fn.name in ("keys", "values", "items"):
          if args or kwargs:
            raise self.error(TypeInferenceError, f"dict.{fn.name}() takes no arguments", node)
          if fn.name == "keys":
            return local_dicts.keys_view(self, fn.obj)
          if fn.name == "values":
            return local_dicts.values_view(self, fn.obj)
          return local_dicts.items_view(self, fn.obj)
      if isinstance(fn.obj, str):
        _s_args = []
        for a in args:
          if a is None or isinstance(a, (str, tuple)):
            _s_args.append(a)
          elif isinstance(a, ListVal):
            _s_args.append(tuple(a.items))
          elif isinstance(a, Const):
            _s_args.append(a.value)
          else:
            raise self.error(StaticValueError, f"str.{fn.name}() arguments must be compile-time constants", node)
        if kwargs:
          raise self.error(UnsupportedError, f"str.{fn.name}() keyword arguments are not supported", node)
        res = getattr(fn.obj, fn.name)(*_s_args)
        if isinstance(res, bytes):
          return self.lift(res)
        if isinstance(res, list):
          return tuple(res)
        if isinstance(res, bool):
          return Const(res, WeakBool)
        if isinstance(res, int):
          return Const(res, WeakInt)
        return res
      if isinstance(fn.obj, dict):
        if fn.name == "get":
          if not 1 <= len(args) <= 2 or kwargs:
            raise self.error(TypeInferenceError, "dict.get() takes 1 or 2 positional arguments", node)
          key_arg = args[0]
          default_arg = args[1] if len(args) == 2 else None
          if isinstance(key_arg, str):
            if self._input_tracker is not None:
              if key_arg in fn.obj:
                self._input_tracker.note_field_read(fn.obj, key_arg)
              else:
                self._input_tracker.note_key_absent(fn.obj, key_arg)
            return fn.obj.get(key_arg, default_arg)
          if self._input_tracker is not None:
            self._input_tracker.mark_opaque(fn.obj)
          lut = self._char_dict_lut(fn.obj, key_arg, default=default_arg, node=node)
          if lut is not None:
            return lut
          if not fn.obj and id(fn.obj) in self._dict_origins:
            local_dicts.promote_from_static(self, fn.obj, key_arg, default=default_arg)
          raise self.error(StaticValueError, "dictionary lookup requires a known string key", node)
        if fn.name in ("keys", "values", "items"):
          if args or kwargs:
            raise self.error(TypeInferenceError, f"dict.{fn.name}() takes no arguments", node)
          if self._input_tracker is not None:
            self._input_tracker.mark_opaque(fn.obj)
          if fn.name == "keys":
            return tuple(fn.obj.keys())
          if fn.name == "values":
            return tuple(fn.obj.values())
          return tuple(fn.obj.items())
      impl = lib.lookup_method(fn.obj, fn.name)
      if impl is None:
        raise self.error(UnsupportedError, f"method '{fn.name}' of {describe(fn.obj)} is not supported", node)
      return lib.invoke(self, impl, [fn.obj, *args], kwargs, fn.name)
    if isinstance(fn, TypeVal):
      return lib.invoke(self, lib.convert, [fn.type, *args], kwargs, fn.type.name)
    if isinstance(fn, ComplexTypeVal):
      from ..lib import complex_lib

      return complex_lib.call_complex_type(self, fn, args, kwargs)
    if isinstance(fn, Partial):
      return self.call(fn.fn, [*fn.args, *args], {**fn.kwargs, **kwargs}, node)
    if isinstance(fn, prims.UFunc):
      return lib.invoke(self, lib.call_ufunc, [fn, *args], kwargs, fn.name)
    impl = lib.lookup(fn)
    if impl is not None:
      return lib.invoke(self, impl, args, kwargs, getattr(fn, "__name__", "function"))
    if (isinstance(fn, pytypes.FunctionType) and fn not in STAGED) or hasattr(fn, "__parakeet_fn__"):
      return self.call(self.lift(fn), args, kwargs, node)
    staged = getattr(fn, "__parakeet_value__", None)
    if staged is not None:
      return self.call(staged(self), args, kwargs, node)
    if isinstance(fn, (Expr, ArrayVal, tuple)) or fn is None:
      raise self.error(TypeInferenceError, f"{describe(fn)} is not callable", node)
    raise self.error(UnsupportedError, lib.unsupported_message(fn), node)

  def _eval_super_call(self, args: list, kwargs: dict, node) -> SuperProxy:
    if kwargs:
      raise self.error(TypeInferenceError, "super() takes no keyword arguments", node)
    if len(args) == 0:
      fnode = self.frame.node
      if not isinstance(fnode, ast.FunctionDef):
        raise self.error(UnsupportedError, "zero-argument super() can only be used inside a method", node)
      params = list(fnode.args.posonlyargs) + list(fnode.args.args)
      if not params:
        raise self.error(UnsupportedError, "zero-argument super() requires a self parameter", node)
      self_var = params[0].arg
      obj = self.frame.env.get(self_var, _MISSING)
      if obj is _MISSING:
        raise self.error(UnsupportedError, "super(): self is not bound", node)
      owner_cls = None
      if self.frame.cells and "__class__" in self.frame.cells:
        cand_cls = self.frame.cells["__class__"]
        if isinstance(cand_cls, type):
          owner_cls = cand_cls
      if owner_cls is None:
        # Fallback: locate the class in MRO owning a function with matching name
        mro = obj.__mro__ if isinstance(obj, type) else type(obj).__mro__
        for base in mro:
          raw = base.__dict__.get(fnode.name)
          if isinstance(raw, property):
            raw = raw.fget
          elif isinstance(raw, (staticmethod, classmethod)):
            raw = raw.__func__
          if isinstance(raw, pytypes.FunctionType) and raw.__name__ == fnode.name:
            owner_cls = base
            break
      if owner_cls is None:
        raise self.error(UnsupportedError, "could not resolve enclosing class for super()", node)
      return SuperProxy(owner_cls, obj, self_var=self_var)
    if len(args) == 2:
      cls_arg, obj_arg = args
      if not isinstance(cls_arg, type):
        raise self.error(TypeInferenceError, f"super() first argument must be a type, got {describe(cls_arg)}", node)
      self_var = None
      if isinstance(node, ast.Call) and len(node.args) == 2 and isinstance(node.args[1], ast.Name):
        self_var = node.args[1].id
      return SuperProxy(cls_arg, obj_arg, self_var=self_var)
    raise self.error(TypeInferenceError, "super() takes 0 or 2 arguments inside @jit", node)

  def _construct_record_class(self, cls: type, args: list, kwargs: dict, node):
    """Construct a non-dataclass `@par.record` / `par.nn.Module` object via its `__init__`."""
    init_fn = None
    for base in cls.__mro__:
      if base is object:
        break
      cand = inspect.getattr_static(base, "__init__", None)
      if isinstance(cand, pytypes.FunctionType):
        init_fn = cand
        break
    inst = Record(cls, ()).build([])
    if init_fn is None:
      if args or kwargs:
        raise self.error(TypeInferenceError, f"{cls.__name__}() takes no arguments", node)
      return inst
    return self.call_user(self.lift(init_fn), [inst, *args], kwargs, node, return_self_param=True)

  def _construct_dataclass(self, cls: type, args: list, kwargs: dict, node):
    if hasattr(cls, "__post_init__"):
      raise self.error(
        UnsupportedError,
        f"dataclass {cls.__name__} with __post_init__ cannot be constructed inside compiled code",
        node,
      )
    dc_fields = fields(cls)
    pos_fields = [f for f in dc_fields if f.init and not f.kw_only]
    kw_fields = {f.name: f for f in dc_fields if f.init and f.kw_only}
    pos_names = {f.name: f for f in pos_fields}
    if len(args) > len(pos_fields):
      raise self.error(
        TypeInferenceError,
        f"{cls.__name__}() takes {len(pos_fields)} positional argument(s) but {len(args)} were given",
        node,
      )
    bound: dict[str, Any] = {}
    for f, v in zip(pos_fields, args):
      bound[f.name] = v
    for k, v in kwargs.items():
      if k in bound:
        raise self.error(TypeInferenceError, f"{cls.__name__}() got multiple values for argument '{k}'", node)
      if k in pos_names or k in kw_fields:
        bound[k] = v
      else:
        raise self.error(TypeInferenceError, f"{cls.__name__}() got an unexpected keyword argument '{k}'", node)
    values = []
    missing = []
    for f in dc_fields:
      if f.name in bound:
        values.append(bound[f.name])
      elif f.default is not MISSING:
        values.append(self.lift(f.default))
      elif f.default_factory is not MISSING:
        values.append(self.lift(f.default_factory()))
      elif f.init:
        missing.append(f.name)
      else:
        raise self.error(
          UnsupportedError, f"frozen dataclass {cls.__name__} field '{f.name}' has init=False and no default", node
        )
    if missing:
      raise self.error(
        TypeInferenceError,
        f"{cls.__name__}() missing {len(missing)} required argument(s): " + ", ".join(repr(m) for m in missing),
        node,
      )
    return Record(cls, tuple(f.name for f in dc_fields)).build(values)

  # =============================================================== statements

  def exec_block(self, stmts: list[ast.stmt]) -> bool:
    """Elaborate statements; True if control cannot fall off the end."""
    entry = self.block
    inherited = set(self._pending_gather_checks) if self._pending_gather_checks else ()
    terminated = False
    for stmt in stmts:
      self.node_stack.append(stmt)
      try:
        method = getattr(self, "exec_" + type(stmt).__name__, None)
        if method is None:
          raise self.error(
            UnsupportedError,
            f"'{_stmt_name(stmt)}' statements are not supported in compiled code",
            stmt,
          )
        try:
          terminated = method(stmt)
        except (Restart, ParakeetError):
          raise
        except RecursionError:
          raise self.error(CompileError, "expression nesting too deep to compile", stmt) from None
        except Exception as e:  # a bug in Parakeet: say where we were
          raise InternalError(
            f"{type(e).__name__}: {e}\nwhile compiling\n{self.loc(stmt).frame() if self.loc(stmt) else '?'}"
          ) from e
      except CompileError as e:
        if e.location is None:
          e.location, e.call_chain = self.loc(stmt), self.call_chain()
        raise
      finally:
        self.node_stack.pop()
      if terminated:
        break

    # An early exit can move the rest of this suite into a nested continuation.
    # Its gathers are unreachable on the other path. Retire them here, before
    # we restore an inlined caller or leave a loop. Explicit exits already
    # emitted their checks. Gathers in the entry block can still fuse later.
    if self.block is not entry and self._pending_gather_checks:
      local = [rec for rec in self._pending_gather_checks if rec.block is not entry and rec not in inherited]
      if local:
        self._pending_gather_checks = [
          rec for rec in self._pending_gather_checks if rec.block is entry or rec in inherited
        ]
        if not terminated:
          self._flush_gather_checks_list(local, self.block)
    return terminated

  def exec_Pass(self, node) -> bool:
    return False

  def exec_Expr(self, node: ast.Expr) -> bool:
    if isinstance(node.value, ast.Constant):
      return False  # docstring
    self.eval(node.value)
    return False

  def bindable(self, v, name: str):
    """Prepare a value for being held in a variable."""
    if isinstance(v, Expr) and not is_trivial(v):
      return self.tmp(v, _sanitize(name))
    if record := record_type(v):
      built = self._preserve_dict_origin(v, record.build(self.bindable(x, name) for x in record.values(v)))
      if self._input_tracker is not None:
        self._input_tracker.propagate(v, built)
      return built
    if isinstance(v, tuple):
      built = tuple(self.bindable(x, name) for x in v)
      if self._input_tracker is not None:
        self._input_tracker.propagate(v, built)
      return built
    return v

  def bind(self, name: str, v) -> None:
    self.frame.env[name] = self.bindable(v, name)

  def assign(self, target: ast.expr, v) -> None:
    if isinstance(target, ast.Name):
      self.bind(target.id, v)
    elif isinstance(target, (ast.Tuple, ast.List)):
      star_positions = [i for i, e in enumerate(target.elts) if isinstance(e, ast.Starred)]
      if star_positions:
        if len(star_positions) > 1:
          raise self.error(StaticValueError, "multiple starred expressions in assignment", target)
        star_idx = star_positions[0]
        pre = target.elts[:star_idx]
        star_node = target.elts[star_idx]
        assert isinstance(star_node, ast.Starred)
        post = target.elts[star_idx + 1 :]
        pre_vals, mid_val, post_vals = self.unpack_starred(v, len(pre), len(post), target)
        for t, x in zip(pre, pre_vals):
          self.assign(t, x)
        self.assign(star_node.value, mid_val)
        for t, x in zip(post, post_vals):
          self.assign(t, x)
        return
      parts = self.unpack(v, len(target.elts), target)
      for t, x in zip(target.elts, parts):
        self.assign(t, x)
    elif isinstance(target, ast.Subscript):
      obj = self.eval(target.value)
      index = self.eval_index(target.slice)
      if isinstance(obj, ArrayVal):
        if isinstance(v, tuple):
          v = self.as_array(v)
        self.setitem(obj, index, v)
      elif isinstance(obj, RecordArrayView):
        self._record_array_setitem(obj, index, v, target)
      elif isinstance(obj, ComplexArray):
        from ..lib import complex_lib

        re_v, im_v = complex_lib.to_parts(self, v, obj.elt)
        self.setitem_complex(obj.re, obj.im, index, re_v, im_v)
      elif isinstance(obj, ListVal):
        self.list_setitem(obj, index, v, target)
      elif isinstance(obj, VecVal):
        self.vec_setitem(obj, index, v, target)
      elif isinstance(obj, FixedListVal):
        self.fixed_list_setitem(obj, index, v, target)
      elif isinstance(obj, local_dicts.LocalDict):
        local_dicts.setitem(self, obj, index, v)
      elif type(obj) is dict and not obj and not isinstance(index, str) and id(obj) in self._dict_origins:
        local_dicts.promote_from_static(self, obj, index, value=v)
      elif (rec := record_type(obj)) is not None and isinstance(target.value, ast.Name):
        if target.value.id not in self.frame.env:
          raise self.error(
            UnsupportedError,
            f"cannot mutate global or captured {describe(obj)} '{target.value.id}' inside compiled code; "
            "pass it as an argument and return the updated value",
            target,
          )
        if rec.cls is dict and isinstance(index, str):
          if self._input_tracker is not None:
            self._input_tracker.mark_opaque(obj)
          updated = dict(obj)
          updated[index] = v
          self.bind(target.value.id, updated)
        else:
          setter = inspect.getattr_static(rec.cls, "_pk_setitem", _MISSING)
          if isinstance(setter, pytypes.FunctionType):
            updated = self.call_user(self.lift(setter), [obj, index, v], {}, target)
            self.bind(target.value.id, updated)
          else:
            raise self.error(TypeInferenceError, f"{describe(obj)} does not support item assignment", target)
      else:
        raise self.error(TypeInferenceError, f"{describe(obj)} does not support item assignment", target)
    elif isinstance(target, ast.Attribute):
      self._assign_attribute(target, v)
    else:
      raise self.error(UnsupportedError, "unsupported assignment target", target)

  def _mangle_private_attr(self, name: str) -> str:
    """Apply CPython's syntactic private-attribute name mangling (`__x` -> `_Class__x`)."""
    if not (name.startswith("__") and not name.endswith("__")):
      return name
    f: Frame | None = self.frame
    while f is not None:
      cls_name: str | None = None
      if f.cells and isinstance(f.cells.get("__class__"), type):
        cls_name = f.cells["__class__"].__name__
      else:
        qname = f.src.qualname or f.src.name
        parts = qname.split(".")
        if len(parts) >= 2 and parts[-2] != "<locals>":
          cls_name = parts[-2]
      if cls_name is not None:
        stripped = cls_name.lstrip("_")
        return f"_{stripped}{name}" if stripped else name
      f = f.lexical
    return name

  def _assign_attribute(self, target: ast.Attribute, v) -> None:
    """Functional local field rebinding on non-frozen dataclasses:
    `obj.x = v` or `obj.a.b = v` rebuilds the compile-time Record chain
    and rebinds the local root variable (value semantics, zero heap mutation)."""
    attrs: list[str] = []
    cur: ast.expr = target
    while isinstance(cur, ast.Attribute):
      attrs.append(self._mangle_private_attr(cur.attr))
      cur = cur.value
    if not isinstance(cur, ast.Name):
      raise self.error(
        UnsupportedError,
        "assigning to attributes is only supported on local dataclass or @par.record variables",
        target,
      )
    attrs.reverse()
    root_name = cur.id
    root_val = self.load_name(root_name, cur)
    if root_name not in self.frame.env:
      raise self.error(
        UnsupportedError,
        f"cannot mutate global or captured object '{root_name}' inside compiled code; "
        "pass it as an argument and return the updated value",
        target,
      )

    def _rebuild(obj, path: list[str], new_leaf):
      rec = record_type(obj)
      is_user_record = (
        rec is not None
        and is_plain_record_class(rec.cls)
        and not is_dataclass(rec.cls)
        and not issubclass(rec.cls, tuple)
      )
      if rec is None or (not is_dataclass(rec.cls) and not is_user_record):
        raise self.error(
          TypeInferenceError,
          f"cannot assign to attribute {path[0]!r} of {describe(obj)}; attribute assignment is supported on non-frozen dataclasses and plain Python / @par.record objects",
          target,
        )
      if is_dataclass(rec.cls) and rec.cls.__dataclass_params__.frozen:
        raise self.error(
          TypeInferenceError,
          f"cannot assign to field {path[0]!r} of frozen dataclass {rec.cls.__name__}",
          target,
        )
      fname = path[0]
      if fname not in rec.names:
        if is_user_record and len(path) == 1:
          new_names = tuple(sorted(rec.names + (fname,)))
          new_rec = Record(rec.cls, new_names)
          val_map = {n: getattr(obj, n) for n in rec.names}
          val_map[fname] = new_leaf
          try:
            return new_rec.build([val_map[n] for n in new_names])
          except AttributeError as exc:
            raise self.error(TypeInferenceError, str(exc), target) from None
        raise self.error(TypeInferenceError, f"{rec.cls.__name__} has no field {fname!r}", target)
      updated = new_leaf if len(path) == 1 else _rebuild(getattr(obj, fname), path[1:], new_leaf)
      vals = [updated if n == fname else getattr(obj, n) for n in rec.names]
      if self._input_tracker is not None:
        self._input_tracker.mark_opaque(obj)
      return rec.build(vals)

    self.bind(root_name, _rebuild(root_val, attrs, v))

  def unpack(self, v, n: int, node=None) -> list:
    if isinstance(v, ListVal):
      v = tuple(v.items)
    elif isinstance(v, VecVal):
      v = self.vec_to_array(v)
    elif isinstance(v, FixedListVal):
      v = self.fixed_list_to_array(v)
    elif isinstance(v, RangeVal):
      v = self.range_array(v)
    if isinstance(v, tuple):
      if self._input_tracker is not None and record_type(v) is not None:
        self._input_tracker.note_all_fields_read(v)
      if len(v) != n:
        raise self.error(
          TypeInferenceError,
          f"cannot unpack {len(v)} value{'s' * (len(v) != 1)} into {n} target{'s' * (n != 1)}",
          node,
        )
      return list(v)
    if isinstance(v, ArrayVal) and v.rank >= 1:
      dim = v.shape[0]
      if isinstance(dim, Const):
        if dim.value != n:
          raise self.error(TypeInferenceError, f"cannot unpack array of length {dim.value} into {n} targets", node)
      else:
        self.check(cmp("eq", dim, n), "ValueError", f"cannot unpack array of length {{0}} into {n} targets", dim)
      return [self.getitem(v, Const(k, I)) for k in range(n)]
    raise self.error(TypeInferenceError, f"cannot unpack {describe(v)}", node)

  def unpack_starred(self, v, n_pre: int, n_post: int, node=None) -> tuple[list, Any, list]:
    """Unpack `a, *mid, b = v` for tuples, static lists, ranges, vecs, and arrays."""
    min_len = n_pre + n_post
    if isinstance(v, ListVal):
      v = tuple(v.items)
    elif isinstance(v, VecVal):
      v = self.vec_to_array(v)
    elif isinstance(v, FixedListVal):
      v = self.fixed_list_to_array(v)
    elif isinstance(v, RangeVal):
      v = self.range_array(v)
    if isinstance(v, tuple):
      if self._input_tracker is not None and record_type(v) is not None:
        self._input_tracker.note_all_fields_read(v)
      if len(v) < min_len:
        raise self.error(
          StaticValueError,
          f"not enough values to unpack (expected at least {min_len}, got {len(v)})",
          node,
        )
      end = len(v) - n_post
      pre_vals = list(v[:n_pre])
      mid_items = list(v[n_pre:end])
      post_vals = list(v[end:])
      mid_val = ListVal(mid_items, loop_depth=self.loop_depth, branch_depth=len(self.if_stack))
      return pre_vals, mid_val, post_vals
    if isinstance(v, ArrayVal) and v.rank >= 1:
      dim = v.shape[0]
      if isinstance(dim, Const):
        if dim.value < min_len:
          raise self.error(
            StaticValueError,
            f"not enough values to unpack (expected at least {min_len}, got {dim.value})",
            node,
          )
      elif min_len > 0:
        self.check(
          cmp("ge", dim, Const(min_len, I)),
          "ValueError",
          f"not enough values to unpack (expected at least {min_len}, got {{0}})",
          dim,
        )
      pre_vals = [self.getitem(v, Const(k, I)) for k in range(n_pre)]
      mid_end = None if n_post == 0 else isub(dim, Const(n_post, I))
      mid_val = self.getitem(v, slice(Const(n_pre, I), mid_end, None))
      post_vals = [self.getitem(v, isub(dim, Const(n_post - k, I))) for k in range(n_post)]
      return pre_vals, mid_val, post_vals
    raise self.error(TypeInferenceError, f"cannot unpack {describe(v)}", node)

  def _maybe_eager_assign(
    self,
    v,
    key: tuple[int, int],
    multi2_assigns: frozenset[tuple[int, int]],
    loop_assigns: frozenset[tuple[int, int]],
  ):
    if (
      isinstance(v, ArrayVal)
      and v.buf is None
      and v.depth == self.loop_depth
      and v.epoch == len(self.stores)
      and (key in loop_assigns or (key in multi2_assigns and self._is_expensive_delayed(v)))
    ):
      return self.as_concrete(v)
    return v

  def exec_Assign(self, node: ast.Assign) -> bool:
    prev_force = self._force_list_node
    if (
      isinstance(node.value, (ast.List, ast.ListComp))
      and len(node.targets) == 1
      and isinstance(node.targets[0], ast.Name)
      and node.targets[0].id in self.frame.src.mutated_list_names()
    ):
      self._force_list_node = node.value
    try:
      v = self.eval(node.value)
    finally:
      self._force_list_node = prev_force
    if self.journal is None and self._deferred_restart is None and len(node.targets) == 1:
      t0 = node.targets[0]
      if type(t0) is ast.Name:
        if isinstance(v, ArrayVal) and v.buf is None:
          m2, lp, _ = self.frame.src.eager_hints()
          v = self._maybe_eager_assign(v, (id(node), -1), m2, lp)
      elif type(t0) is ast.Tuple and isinstance(v, tuple) and len(v) == len(t0.elts):
        if any(isinstance(x, ArrayVal) and x.buf is None for x in v):
          m2, lp, _ = self.frame.src.eager_hints()
          nid = id(node)
          v = tuple(self._maybe_eager_assign(x, (nid, i), m2, lp) for i, x in enumerate(v))
    if len(node.targets) > 1:
      v = self.bindable(v, "t")
    for target in node.targets:
      self.assign(target, v)
    return False

  def exec_AnnAssign(self, node: ast.AnnAssign) -> bool:
    if node.value is not None:
      v = self.eval(node.value)
      if (
        self.journal is None
        and self._deferred_restart is None
        and isinstance(v, ArrayVal)
        and v.buf is None
        and type(node.target) is ast.Name
      ):
        m2, lp, _ = self.frame.src.eager_hints()
        v = self._maybe_eager_assign(v, (id(node), -1), m2, lp)
      self.assign(node.target, v)
    return False

  def exec_AugAssign(self, node: ast.AugAssign) -> bool:
    op = _BINOPS.get(type(node.op))
    target = node.target
    if isinstance(target, ast.Name):
      cur = self.load_name(target.id, target)
      rhs = self.eval(node.value)
      if isinstance(cur, ArrayVal):
        # NumPy semantics: arrays are updated in place
        if cur.readonly:
          raise self.error(StaticValueError, "assignment destination is read-only")
        new = self.matmul(cur, rhs) if op is None else self.binop(op, cur, rhs)
        if isinstance(new, Expr):
          if cur.rank != 0:
            raise self.error(
              StaticValueError,
              f"non-broadcastable output operand of rank {cur.rank} cannot receive a scalar result",
            )
          new_elt = new.type.strong
          if not np.can_cast(new_elt.dtype, cur.elt.dtype, "same_kind"):
            raise self.error(
              TypeInferenceError,
              f"cannot cast the result of '{_SYMBOL.get(op, '@')}=' from {new_elt.name} to {cur.elt.name} in place",
              hint=f"write `{target.id} = {target.id} {_SYMBOL.get(op, '@')} ...` to create a new array",
            )
          self.force_inplace(cur)
          self.store_array(cur, new)
          return False
        if not isinstance(new, ArrayVal):
          self.bind(target.id, new)
          return False
        if new.rank > cur.rank:
          raise self.error(
            StaticValueError,
            f"non-broadcastable output operand of rank {cur.rank} doesn't match the broadcast result of rank {new.rank}",
          )
        if not np.can_cast(new.elt.dtype, cur.elt.dtype, "same_kind"):
          raise self.error(
            TypeInferenceError,
            f"cannot cast the result of '{_SYMBOL.get(op, '@')}=' from {new.elt.name} to {cur.elt.name} in place",
            hint=f"write `{target.id} = {target.id} {_SYMBOL.get(op, '@')} ...` to create a new array",
          )
        self.force_inplace(cur)
        self.store_array(cur, new)
      elif isinstance(cur, ComplexArray):
        from ..lib import complex_lib

        if cur.re.readonly or cur.im.readonly:
          raise self.error(StaticValueError, "assignment destination is read-only")
        new = self.matmul(cur, rhs) if op is None else self.binop(op, cur, rhs)
        if isinstance(new, ComplexArray) and new.rank > cur.rank:
          raise self.error(
            StaticValueError,
            f"non-broadcastable output operand of rank {cur.rank} doesn't match the broadcast result of rank {new.rank}",
          )
        if not isinstance(new, ComplexArray) and cur.rank != 0:
          self.bind(target.id, new)
          return False
        re_n, im_n = complex_lib.to_parts(self, new, cur.elt)
        self.force_inplace(cur.re)
        self.force_inplace(cur.im)
        self.store_complex_array(cur.re, cur.im, re_n, im_n)
      else:
        self.bind(target.id, self.matmul(cur, rhs) if op is None else self.binop(op, cur, rhs))
    elif isinstance(target, ast.Subscript):
      obj = self.eval(target.value)
      if isinstance(obj, local_groups.GroupMap):
        if obj.factory not in (int, float) or op != "add":
          raise self.error(UnsupportedError, "scalar defaultdict updates require += with int or float factory", node)
        key = self.eval_index(target.slice)
        value = self.as_scalar(self.eval(node.value))
        value = cast(value, Float64 if obj.factory is float else value.type.strong)
        local_groups.add(self, obj, key, value)
        return False
      if isinstance(obj, local_dicts.LocalDict):
        key = self.bindable(self.eval_index(target.slice), "dkey")
        cur = local_dicts.getitem(self, obj, key)
        rhs = self.eval(node.value)
        new = self.matmul(cur, rhs) if op is None else self.binop(op, cur, rhs)
        local_dicts.setitem(self, obj, key, new)
        return False
      if type(obj) is dict and not obj and id(obj) in self._dict_origins:
        key = self.eval_index(target.slice)
        if not isinstance(key, str):
          rhs = self.eval(node.value)
          local_dicts.promote_from_static(self, obj, key, value=rhs)
      if isinstance(obj, ComplexArray):
        from ..lib import complex_lib

        index = self.bindable(self.eval_index(target.slice), "idx")
        self.force_inplace(obj.re)
        self.force_inplace(obj.im)
        cur = self.subscript(obj, index, target)
        rhs = self.eval(node.value)
        new = self.matmul(cur, rhs) if op is None else self.binop(op, cur, rhs)
        re_n, im_n = complex_lib.to_parts(self, new, obj.elt)
        self.setitem_complex(obj.re, obj.im, index, re_n, im_n)
        return False
      if not isinstance(obj, ArrayVal):
        raise self.error(TypeInferenceError, f"{describe(obj)} does not support item assignment", target)
      if obj.readonly:
        raise self.error(StaticValueError, "assignment destination is read-only")
      index = self.bindable(self.eval_index(target.slice), "idx")
      self.force_inplace(obj)
      cur = self.getitem(obj, index)
      rhs = self.eval(node.value)
      new = self.matmul(cur, rhs) if op is None else self.binop(op, cur, rhs)
      if isinstance(cur, ArrayVal):
        if isinstance(new, ArrayVal):
          if new.rank > cur.rank:
            raise self.error(
              StaticValueError,
              f"non-broadcastable output operand of rank {cur.rank} doesn't match the broadcast result of rank {new.rank}",
            )
          new_elt = new.elt
        elif isinstance(new, Expr):
          new_elt = new.type.strong
        else:
          new_elt = None
        if new_elt is not None and not np.can_cast(new_elt.dtype, obj.elt.dtype, "same_kind"):
          raise self.error(
            TypeInferenceError,
            f"cannot cast the result of '{_SYMBOL.get(op, '@')}=' from {new_elt.name} to {obj.elt.name} in place",
          )
      self.setitem(obj, index, new)
    elif isinstance(target, ast.Attribute):
      cur = self.eval(target)
      rhs = self.eval(node.value)
      new = self.matmul(cur, rhs) if op is None else self.binop(op, cur, rhs)
      self._assign_attribute(target, new)
    else:
      raise self.error(UnsupportedError, "unsupported augmented assignment target", target)
    return False

  def exec_FunctionDef(self, node: ast.FunctionDef) -> bool:
    for d in node.decorator_list:
      dv = self.eval(d)
      if not getattr(dv, "__parakeet_decorator__", False):
        raise self.error(UnsupportedError, "decorators on nested functions are not supported", d)
    self.frame.env[node.name] = self.make_closure(node, node.name)
    return False

  def make_closure(self, node, name: str) -> Closure:
    a = node.args
    defaults = [self.bindable(self.eval(d), "default") for d in a.defaults]
    kw_defaults = {
      p.arg: self.bindable(self.eval(d), "default") for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None
    }
    return Closure(node, self.frame, defaults, kw_defaults, name)

  def exec_Assert(self, node: ast.Assert) -> bool:
    cond = self.truth(self.eval(node.test), node.test)
    if isinstance(cond, Const) and cond.value:
      return False
    if node.msg is None:
      self.check(cond, "AssertionError", "")
      return False
    if isinstance(node.msg, ast.Constant) and isinstance(node.msg.value, str):
      self.check(cond, "AssertionError", _escape(node.msg.value))
      return False
    if isinstance(cond, Const) and not cond.value:
      m = self.eval(node.msg)
      msg = m if isinstance(m, str) else "assertion failed"
      self.check(cond, "AssertionError", _escape(msg))
      return False
    # Runtime condition with non-literal message expression: only evaluate the
    # message (and any side effects or bounds checks inside it) when the
    # assertion actually fails.
    fail_blk: list = []
    fail_scope = self.new_scope("if")
    saved_envs = [dict(f.env) for f in self.frames]
    saved_if = len(self.if_stack)
    self.if_stack.append((self.frame, node))
    try:
      with self.in_block(fail_blk, fail_scope):
        m = self.eval(node.msg)
        msg = m if isinstance(m, str) else "assertion failed"
        self.check(Const(False, Bool), "AssertionError", _escape(msg))
        self.emit(ReleaseScope(fail_scope))
    finally:
      del self.if_stack[saved_if:]
      for f, env in zip(self.frames, saved_envs):
        f.env = env
    self.emit(If(ops.lnot(cond), fail_blk, []))
    return False

  def exec_Raise(self, node: ast.Raise) -> bool:
    exc_name, msg = "RuntimeError", ""
    if node.exc is not None:
      target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
      cls = self.eval(target)
      if not (isinstance(cls, type) and cls.__name__ in _EXCEPTIONS and _EXCEPTIONS[cls.__name__] is cls):
        raise self.error(
          UnsupportedError,
          "only built-in exceptions can be raised from compiled code: " + ", ".join(sorted(_EXCEPTIONS)),
          node,
        )
      exc_name = cls.__name__
      if isinstance(node.exc, ast.Call) and node.exc.args:
        m = self.eval(node.exc.args[0])
        if not isinstance(m, str):
          raise self.error(UnsupportedError, "exception messages must be string literals", node)
        msg = m
    self._flush_gather_checks_on_exit()
    self.check(Const(False, Bool), exc_name, _escape(msg))
    return True

  def exec_Delete(self, node: ast.Delete) -> bool:
    for t in node.targets:
      if isinstance(t, ast.Subscript):
        obj = self.eval(t.value)
        if isinstance(obj, local_dicts.LocalDict):
          local_dicts.delete(self, obj, self.eval_index(t.slice))
          continue
        raise self.error(UnsupportedError, f"del {describe(obj)}[...] is not supported", t)
      if not isinstance(t, ast.Name):
        raise self.error(UnsupportedError, "only plain variables and runtime dict entries can be deleted", t)
      self.frame.env[t.id] = Undefined(t.id, "was deleted")
    return False

  # ---- control flow ---------------------------------------------------------

  @staticmethod
  def _has_short_circuit_walrus(node: ast.AST) -> bool:
    for sub in ast.walk(node):
      if isinstance(sub, ast.BoolOp) and any(isinstance(n, ast.NamedExpr) for v in sub.values[1:] for n in ast.walk(v)):
        return True
    return False

  def _eval_bool_with_envs(self, node: ast.expr) -> tuple[Expr, dict, dict]:
    """Evaluate a boolean test, returning `(cond, true_env, false_env)` while preserving
    short-circuit `:=` bindings on the branch guaranteed to have executed them (#662)."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not) and self._has_short_circuit_walrus(node.operand):
      c, t_env, f_env = self._eval_bool_with_envs(node.operand)
      return ops.lnot(c), f_env, t_env
    if isinstance(node, ast.BoolOp) and self._has_short_circuit_walrus(node):
      is_and = isinstance(node.op, ast.And)
      cur_cond, cur_true, cur_false = self._eval_bool_with_envs(node.values[0])
      for sub in node.values[1:]:
        if isinstance(cur_cond, Const):
          if bool(cur_cond.value) == is_and:
            self.frame.env = dict(cur_true if is_and else cur_false)
            cur_cond, cur_true, cur_false = self._eval_bool_with_envs(sub)
            continue
          break
        c_tmp = self.tmp(cur_cond, "cond")
        outer_env = dict(self.frame.env)
        blk: list = []
        skipped: list = []
        self.frame.env = dict(cur_true if is_and else cur_false)
        with self.in_block(blk):
          sub_cond, sub_true, sub_false = self._eval_bool_with_envs(sub)
          end_blk = self.block
        rhs_after = dict(self.frame.env)
        rhs_taken = dict(sub_true if is_and else sub_false)
        # Materialize newly introduced bindings from the short-circuit branch into outer targets
        # initialized before `If(c_tmp, ...)` so they are in-scope on the taken branch while
        # remaining `Undefined` on the untaken/merged path.
        promoted: dict[str, Any] = {}
        for nm, val in list(rhs_taken.items()):
          if isinstance(val, Undefined):
            continue
          prev = outer_env.get(nm, _MISSING)
          if prev is _MISSING or isinstance(prev, Undefined):
            vt = self.vtype(val)
            if vt[0] in ("s", "a", "t", "sl", "rec"):
              tgt = self.make_target(vt, val, nm, self.scope, init_block=self.block)
              saved_b = self.block
              self.block = end_blk
              self.assign_target(tgt, val)
              self.block = saved_b
              promoted[nm] = tgt
            else:
              promoted[nm] = val
        merged_env = self.merge_envs(rhs_after, end_blk, outer_env, skipped, self.block)
        res_cond = self.make_target(("s", Bool), ops.FALSE, "bcond", self.scope)
        self.assign_target(res_cond, ops.FALSE if is_and else ops.TRUE)
        saved_b = self.block
        self.block = end_blk
        self.assign_target(res_cond, sub_cond)
        self.block = saved_b
        self.emit(If(c_tmp, blk, skipped) if is_and else If(c_tmp, skipped, blk))
        self.frame.env = merged_env
        taken_env = dict(merged_env)
        for nm, val in promoted.items():
          taken_env[nm] = val
        # Also carry forward any earlier guaranteed bindings from `cur_true`/`cur_false`
        # that weren't shadowed by `merged_env`
        prior_taken = cur_true if is_and else cur_false
        for nm, val in prior_taken.items():
          if nm not in promoted and isinstance(taken_env.get(nm), Undefined) and not isinstance(val, Undefined):
            taken_env[nm] = val
        cur_cond = res_cond
        if is_and:
          cur_true, cur_false = taken_env, dict(merged_env)
        else:
          cur_true, cur_false = dict(merged_env), taken_env
      return cur_cond, cur_true, cur_false
    c = self.truth(self.eval(node), node)
    env = dict(self.frame.env)
    return c, env, env

  def _exec_block_with_env(self, body: list[ast.stmt], env: dict) -> bool:
    self.frame.env = dict(env)
    return self.exec_block(body)

  def exec_If(self, node: ast.If) -> bool:
    if self._has_short_circuit_walrus(node.test):
      cond, then_env, else_env = self._eval_bool_with_envs(node.test)
      if isinstance(cond, Const):
        self.frame.env = dict(then_env if cond.value else else_env)
        return self.exec_block(node.body if cond.value else node.orelse)
      return self._branch(
        node,
        self.tmp(cond, "cond"),
        lambda: self._exec_block_with_env(node.body, then_env),
        lambda: self._exec_block_with_env(node.orelse, else_env),
      )
    return self._conditional(node, self.truth(self.eval(node.test), node.test))

  def exec_Match(self, node: ast.Match) -> bool:
    subject = self.bindable(self.eval(node.subject), "match_subj")
    return self._exec_match_cases(node, subject, list(node.cases), 0)

  def _expand_match_or(self, pat: ast.pattern) -> list[ast.pattern]:
    """Expand nested MatchOr patterns that bind names into a flat list of alternatives."""
    if not self._pattern_binds_names(pat):
      return [pat]
    if isinstance(pat, ast.MatchOr):
      out: list[ast.pattern] = []
      for sub in pat.patterns:
        out.extend(self._expand_match_or(sub))
      return out
    if isinstance(pat, ast.MatchAs):
      if pat.pattern is None:
        return [pat]
      return [ast.MatchAs(pattern=sub, name=pat.name) for sub in self._expand_match_or(pat.pattern)]
    if isinstance(pat, ast.MatchSequence):
      choices = [self._expand_match_or(p) for p in pat.patterns]
      if all(len(c) == 1 for c in choices):
        return [pat]
      combos: list[list[ast.pattern]] = [[]]
      for c in choices:
        combos = [[*prev, item] for prev in combos for item in c]
      return [ast.MatchSequence(patterns=seq) for seq in combos]
    if isinstance(pat, ast.MatchClass):
      pos_choices = [self._expand_match_or(p) for p in pat.patterns]
      kw_choices = [self._expand_match_or(p) for p in pat.kwd_patterns]
      if all(len(c) == 1 for c in pos_choices) and all(len(c) == 1 for c in kw_choices):
        return [pat]
      pos_combos: list[list[ast.pattern]] = [[]]
      for c in pos_choices:
        pos_combos = [[*prev, item] for prev in pos_combos for item in c]
      kw_combos: list[list[ast.pattern]] = [[]]
      for c in kw_choices:
        kw_combos = [[*prev, item] for prev in kw_combos for item in c]
      return [
        ast.MatchClass(cls=pat.cls, patterns=ps, kwd_attrs=pat.kwd_attrs, kwd_patterns=ks)
        for ps in pos_combos
        for ks in kw_combos
      ]
    return [pat]

  def _exec_match_cases(self, node: ast.Match, subject, cases: list[ast.match_case], idx: int) -> bool:
    if idx >= len(cases):
      return False
    case = cases[idx]
    pat = case.pattern
    # Expand any top-level or nested OR patterns that bind names into sequential cases.
    if self._pattern_binds_names(pat):
      alts = self._expand_match_or(pat)
      if len(alts) > 1:
        expanded = [ast.match_case(pattern=sub, guard=case.guard, body=case.body) for sub in alts]
        return self._exec_match_cases(node, subject, cases[:idx] + expanded + cases[idx + 1 :], idx)

    fr = self.frame
    base_env = fr.env
    pat_cond, binds = self._match_pattern(pat, subject)

    def next_case():
      return self._exec_match_cases(node, subject, cases, idx + 1)

    def run_case():
      for bname, bval in binds:
        self.bind(bname, bval)
      return self.exec_block(case.body)

    if isinstance(pat_cond, Const):
      if not pat_cond.value:
        return next_case()
      if case.guard is None:
        return run_case()
      fr.env = dict(base_env)
      for bname, bval in binds:
        self.bind(bname, bval)
      guard_cond = self.truth(self.eval(case.guard), case.guard)
      guard_env, fr.env = fr.env, base_env

      def run_guarded_case():
        fr.env = guard_env
        return self.exec_block(case.body)

      if isinstance(guard_cond, Const):
        return run_guarded_case() if guard_cond.value else next_case()
      return self._branch(node, self.tmp(guard_cond, "guard_cond"), run_guarded_case, next_case)

    cond = self.tmp(pat_cond, "match_cond")
    if case.guard is None:
      return self._branch(node, cond, run_case, next_case)

    # Evaluate the guard only when the pattern matched, with captures in scope.
    matched = Var("match_ok", Bool)
    self.mutables.add(matched.uid)
    self.emit(Assign(matched, ops.FALSE))
    guard_blk: list = []
    fr.env = dict(base_env)
    self.if_stack.append((fr, node))
    try:
      with self.in_block(guard_blk):
        for bname, bval in binds:
          self.bind(bname, bval)
        gcond = self.truth(self.eval(case.guard), case.guard)
        self.emit(Assign(matched, cast(gcond, Bool)))
    finally:
      self.if_stack.pop()
      fr.env = base_env
    self.emit(If(cond, guard_blk, []))
    return self._branch(node, matched, run_case, next_case)

  @staticmethod
  def _pattern_binds_names(pat: ast.pattern) -> bool:
    for n in ast.walk(pat):
      if isinstance(n, ast.MatchAs) and n.name is not None:
        return True
      if isinstance(n, ast.MatchStar) and n.name is not None:
        return True
      if isinstance(n, ast.MatchMapping) and n.rest is not None:
        return True
    return False

  def _match_pattern(self, pat: ast.pattern, subject) -> tuple[Expr, list[tuple[str, Any]]]:
    if isinstance(pat, ast.MatchAs):
      if pat.pattern is None:
        cond: Expr = ops.TRUE
        binds: list[tuple[str, Any]] = []
      else:
        cond, binds = self._match_pattern(pat.pattern, subject)
      if pat.name is not None:
        binds = [*binds, (pat.name, subject)]
      return cond, binds
    if isinstance(pat, ast.MatchValue):
      val = self.eval(pat.value)
      if isinstance(subject, ArrayVal) or isinstance(val, ArrayVal):
        return ops.FALSE, []
      if isinstance(subject, (str, type(None))) != isinstance(val, (str, type(None))):
        return ops.FALSE, []
      if isinstance(subject, tuple) != isinstance(val, tuple):
        return ops.FALSE, []
      if (record_type(subject) is not None) != (record_type(val) is not None):
        return ops.FALSE, []
      return self.truth(self.compare(ast.Eq(), subject, val, pat), pat), []
    if isinstance(pat, ast.MatchSingleton):
      v = pat.value
      if v is None:
        return Const(subject is None, WeakBool), []
      if isinstance(subject, Expr) and subject.type.kind == "b":
        return (subject if v else ops.lnot(subject)), []
      return ops.FALSE, []
    if isinstance(pat, ast.MatchOr):
      acc: Expr = ops.FALSE
      for sub in pat.patterns:
        c, _ = self._match_pattern(sub, subject)
        if isinstance(c, Const):
          if c.value:
            return ops.TRUE, []
          continue
        acc = ops.lor(acc, c)
      return acc, []
    if isinstance(pat, ast.MatchSequence):
      return self._match_sequence(pat, subject)
    if isinstance(pat, ast.MatchClass):
      return self._match_class(pat, subject)
    if isinstance(pat, ast.MatchMapping):
      return self._match_mapping(pat, subject)
    raise self.error(UnsupportedError, f"pattern '{type(pat).__name__}' is not supported in match statements", pat)

  def _match_mapping(self, pat: ast.MatchMapping, subject) -> tuple[Expr, list[tuple[str, Any]]]:
    if not isinstance(subject, dict):
      return ops.FALSE, []
    matched_keys: set[str] = set()
    cond: Expr = ops.TRUE
    binds: list[tuple[str, Any]] = []
    for k_node, sub_p in zip(pat.keys, pat.patterns):
      kv = self.eval(k_node)
      if not isinstance(kv, str):
        if self._input_tracker is not None:
          self._input_tracker.mark_opaque(subject)
        return ops.FALSE, []
      if kv not in subject:
        if self._input_tracker is not None:
          self._input_tracker.note_key_absent(subject, kv)
        return ops.FALSE, []
      if self._input_tracker is not None:
        self._input_tracker.note_field_read(subject, kv)
      matched_keys.add(kv)
      c, b = self._match_pattern(sub_p, subject[kv])
      if isinstance(c, Const) and not c.value:
        return ops.FALSE, []
      cond = ops.land(cond, c)
      binds.extend(b)
    if pat.rest is not None:
      if self._input_tracker is not None:
        self._input_tracker.mark_opaque(subject)
      rest_dict = {k: v for k, v in subject.items() if k not in matched_keys}
      binds.append((pat.rest, rest_dict))
    return cond, binds

  def _match_sequence(self, pat: ast.MatchSequence, subject) -> tuple[Expr, list[tuple[str, Any]]]:
    star_idx = next((i for i, p in enumerate(pat.patterns) if isinstance(p, ast.MatchStar)), None)
    if isinstance(subject, tuple):
      n = len(subject)
      if star_idx is None:
        if n != len(pat.patterns):
          return ops.FALSE, []
        elems = subject
        pats = pat.patterns
        binds: list[tuple[str, Any]] = []
      else:
        n_before = star_idx
        n_after = len(pat.patterns) - star_idx - 1
        if n < n_before + n_after:
          return ops.FALSE, []
        star_pat = pat.patterns[star_idx]
        assert isinstance(star_pat, ast.MatchStar)
        mid = subject[n_before : n - n_after if n_after else n]
        binds = [(star_pat.name, mid)] if star_pat.name is not None else []
        elems = subject[:n_before] + (subject[n - n_after :] if n_after else ())
        pats = pat.patterns[:n_before] + pat.patterns[star_idx + 1 :]
      cond: Expr = ops.TRUE
      for sub_p, elem in zip(pats, elems):
        c, b = self._match_pattern(sub_p, elem)
        if isinstance(c, Const) and not c.value:
          return ops.FALSE, []
        cond = ops.land(cond, c)
        binds.extend(b)
      return cond, binds
    if isinstance(subject, ArrayVal) and subject.rank >= 1:
      dim = subject.shape[0]
      dim_val = dim.value if isinstance(dim, Const) else self.static_int(dim, "sequence pattern array length")
      if star_idx is None:
        if dim_val != len(pat.patterns):
          return ops.FALSE, []
        cond = ops.TRUE
        binds = []
        for k, sub_p in enumerate(pat.patterns):
          elem = self.getitem(subject, Const(k, I))
          c, b = self._match_pattern(sub_p, elem)
          if isinstance(c, Const) and not c.value:
            return ops.FALSE, []
          cond = ops.land(cond, c)
          binds.extend(b)
        return cond, binds
      n_before = star_idx
      n_after = len(pat.patterns) - star_idx - 1
      if dim_val < n_before + n_after:
        return ops.FALSE, []
      star_pat = pat.patterns[star_idx]
      assert isinstance(star_pat, ast.MatchStar)
      cond = ops.TRUE
      binds = []
      for k in range(n_before):
        elem = self.getitem(subject, Const(k, I))
        c, b = self._match_pattern(pat.patterns[k], elem)
        if isinstance(c, Const) and not c.value:
          return ops.FALSE, []
        cond = ops.land(cond, c)
        binds.extend(b)
      if star_pat.name is not None:
        mid = self._slice_leading(subject, Const(n_before, I), Const(dim_val - n_after, I))
        binds.append((star_pat.name, mid))
      for offset in range(n_after):
        k = dim_val - n_after + offset
        elem = self.getitem(subject, Const(k, I))
        c, b = self._match_pattern(pat.patterns[star_idx + 1 + offset], elem)
        if isinstance(c, Const) and not c.value:
          return ops.FALSE, []
        cond = ops.land(cond, c)
        binds.extend(b)
      return cond, binds
    return ops.FALSE, []

  def _match_class(self, pat: ast.MatchClass, subject) -> tuple[Expr, list[tuple[str, Any]]]:
    cls = self.eval(pat.cls)
    if isinstance(cls, TypeVal):
      t = cls.type
      if not t.weak:
        ok = isinstance(subject, Expr) and subject.type.kind == t.kind and subject.type.bits == t.bits
      else:
        ok = isinstance(subject, Expr) and (
          (t.kind == "b" and subject.type.kind == "b")
          or (t.kind in "iu" and subject.type.kind in "iu")
          or (t.kind == "f" and subject.type.kind == "f")
        )
      if not ok:
        return ops.FALSE, []
      if pat.kwd_attrs or len(pat.patterns) > 1:
        raise self.error(UnsupportedError, "scalar class patterns take at most one positional sub-pattern", pat)
      if pat.patterns:
        return self._match_pattern(pat.patterns[0], subject)
      return ops.TRUE, []
    if cls is np.ndarray:
      if not isinstance(subject, ArrayVal):
        return ops.FALSE, []
      if pat.patterns:
        if len(pat.patterns) > 1:
          raise self.error(UnsupportedError, "np.ndarray class pattern takes at most one positional sub-pattern", pat)
        return self._match_pattern(pat.patterns[0], subject)
      cond_a: Expr = ops.TRUE
      binds_a: list[tuple[str, Any]] = []
      for attr, sub_p in zip(pat.kwd_attrs, pat.kwd_patterns):
        val = self.getattr(subject, attr, pat)
        c, b = self._match_pattern(sub_p, val)
        if isinstance(c, Const) and not c.value:
          return ops.FALSE, []
        cond_a = ops.land(cond_a, c)
        binds_a.extend(b)
      return cond_a, binds_a
    if cls is tuple:
      if not isinstance(subject, tuple):
        return ops.FALSE, []
      if pat.kwd_attrs:
        return ops.FALSE, []
      if pat.patterns:
        if len(pat.patterns) > 1:
          raise self.error(UnsupportedError, "tuple class pattern takes at most one positional sub-pattern", pat)
        return self._match_pattern(pat.patterns[0], subject)
      return ops.TRUE, []
    if cls is dict:
      if not isinstance(subject, dict):
        return ops.FALSE, []
      if pat.kwd_attrs:
        return ops.FALSE, []
      if pat.patterns:
        if len(pat.patterns) > 1:
          raise self.error(UnsupportedError, "dict class pattern takes at most one positional sub-pattern", pat)
        return self._match_pattern(pat.patterns[0], subject)
      return ops.TRUE, []
    rec = record_type(subject)
    if rec is None or not isinstance(cls, type) or not issubclass(rec.cls, cls):
      return ops.FALSE, []
    default_match_args = rec.names if (is_dataclass(cls) or issubclass(cls, tuple)) else ()
    match_args = getattr(cls, "__match_args__", default_match_args)
    if len(pat.patterns) > len(match_args):
      raise self.error(
        TypeInferenceError,
        f"{cls.__name__}() accepts {len(match_args)} positional sub-patterns ({len(pat.patterns)} given)",
        pat,
      )
    cond: Expr = ops.TRUE
    binds: list[tuple[str, Any]] = []
    for attr, sub_p in zip(match_args, pat.patterns):
      val = self.getattr(subject, attr, pat)
      c, b = self._match_pattern(sub_p, val)
      if isinstance(c, Const) and not c.value:
        return ops.FALSE, []
      cond = ops.land(cond, c)
      binds.extend(b)
    for attr, sub_p in zip(pat.kwd_attrs, pat.kwd_patterns):
      val = self.getattr(subject, attr, pat)
      c, b = self._match_pattern(sub_p, val)
      if isinstance(c, Const) and not c.value:
        return ops.FALSE, []
      cond = ops.land(cond, c)
      binds.extend(b)
    return cond, binds

  def _conditional(self, node: ast.If, cond: Expr) -> bool:
    if isinstance(cond, Const):
      return self.exec_block(node.body if cond.value else node.orelse)
    return self._branch(
      node, self.tmp(cond, "cond"), lambda: self.exec_block(node.body), lambda: self.exec_block(node.orelse)
    )

  def _branch(
    self, node: ast.If | ast.Match, cond: Expr, run_then: Callable[[], bool], run_else: Callable[[], bool]
  ) -> bool:
    """Elaborate both paths of a runtime branch and merge only their fallthroughs."""
    fr = self.frame
    base_env = fr.env
    outer = self.block
    fact_mark = self._push_fact_scope()
    ret_before = fr.ret.count
    outer_pending = list(self._pending_gather_checks)
    inherited = set(outer_pending)
    then_blk: list = []
    else_blk: list = []

    self.if_stack.append((fr, node))
    try:
      fr.env = dict(base_env)
      self.block = then_blk
      t_term = run_then()
      then_env, then_end = fr.env, self.block
      then_delta = self._fact_log[fact_mark:]
      then_local = [rec for rec in self._pending_gather_checks if rec not in inherited]
      self._pending_gather_checks = list(outer_pending)

      self._undo_facts_to(fact_mark)
      fr.env = dict(base_env)
      self.block = else_blk
      e_term = run_else()
      else_env, else_end = fr.env, self.block
      else_local = [rec for rec in self._pending_gather_checks if rec not in inherited]
      self._pending_gather_checks = list(outer_pending)
    except BaseException:
      self._pending_gather_checks = list(outer_pending)
      self._pop_fact_scope(fact_mark, rollback=True)
      raise
    finally:
      self.if_stack.pop()

    if isinstance(node, ast.If) and t_term != e_term:
      # a guard: one branch never falls through.  If all it does is raise, what
      # follows always runs, so it continues in the enclosing block
      taken, taken_end = (else_blk, else_end) if t_term else (then_blk, then_end)
      if taken_end is taken and _only_raises(node.body if t_term else node.orelse):
        outer.append(If(cond, then_blk, []) if t_term else If(cond, [], else_blk))
        outer.extend(taken)
        self.block, fr.env = outer, else_env if t_term else then_env
        surviving = else_local if t_term else then_local
        for rec in surviving:
          if rec.block is taken:
            rec.block = outer
        self._pending_gather_checks.extend(surviving)
        if e_term:
          self._undo_facts_to(fact_mark)
          self._replay_facts(then_delta)
        self._pop_fact_scope(fact_mark, rollback=False)
        return False
    if t_term and e_term:
      outer.append(If(cond, then_blk, else_blk))
      self.block, fr.env = outer, base_env
      self._pop_fact_scope(fact_mark, rollback=True)
      return True
    if t_term:
      outer.append(If(cond, then_blk, else_blk))
      self.block, fr.env = else_end, else_env
      self._pending_gather_checks.extend(else_local)
      self._pop_fact_scope(fact_mark, rollback=False)
      return False
    if e_term:
      outer.append(If(cond, then_blk, else_blk))
      self.block, fr.env = then_end, then_env
      self._pending_gather_checks.extend(then_local)
      self._undo_facts_to(fact_mark)
      self._replay_facts(then_delta)
      self._pop_fact_scope(fact_mark, rollback=False)
      return False
    self._pop_fact_scope(fact_mark, rollback=True)
    # If either branch had a nested partial early-return (so its fallthrough block
    # is nested inside an inner If), guard all subsequent statements with a local
    # fallthrough flag so paths that already returned never fall through and overwrite ret.
    nested_ret = (fr.ret.count > ret_before) and (then_end is not then_blk or else_end is not else_blk)
    fell_through: Var | None = None
    if nested_ret:
      fell_through = Var("cont", Bool)
      self.mutables.add(fell_through.uid)
      outer.append(Assign(fell_through, Const(False, Bool)))
    outer.append(If(cond, then_blk, else_blk))
    self.if_stack.append((fr, node))  # the merged variables are assigned on behalf of this statement
    try:
      fr.env = self.merge_envs(then_env, then_end, else_env, else_end, outer)
    finally:
      self.if_stack.pop()
    if then_local:
      self._flush_gather_checks_list(then_local, then_end)
    if else_local:
      self._flush_gather_checks_list(else_local, else_end)
    if fell_through is not None:
      then_end.append(Assign(fell_through, Const(True, Bool)))
      else_end.append(Assign(fell_through, Const(True, Bool)))
      rest: list = []
      outer.append(If(fell_through, rest, []))
      self.block = rest
    else:
      self.block = outer
    return False

  def merge_envs(self, env_a: dict, blk_a: list, env_b: dict, blk_b: list, outer: list) -> dict:
    merged: dict[str, Any] = {}
    for name in env_a.keys() | env_b.keys():
      va, vb = env_a.get(name, _MISSING), env_b.get(name, _MISSING)
      if va is vb:
        merged[name] = va
        continue
      if va is _MISSING or vb is _MISSING or isinstance(va, Undefined) or isinstance(vb, Undefined):
        merged[name] = Undefined(name)
        continue
      if self.static_equal(va, vb):
        merged[name] = va
        continue
      merged[name] = self.merge_values(name, va, blk_a, vb, blk_b)
    return merged

  def merge_values(self, name: str, va, blk_a: list, vb, blk_b: list):
    if self._input_tracker is not None:
      self._input_tracker.mark_opaque(va)
      self._input_tracker.mark_opaque(vb)
    ta, tb = self.vtype(va), self.vtype(vb)
    vt = self.join_vtypes(ta, tb)
    if vt is None or vt[0] not in ("s", "a", "t", "sl", "rec", "n"):
      return Undefined(
        name,
        f"has incompatible types on different paths ({self.describe_vtype(ta)} vs {self.describe_vtype(tb)})",
      )
    if not self._mergeable(vt, va, vb):
      return Undefined(name, "holds different functions or objects on different paths")
    target = self.make_target(vt, va, name, self.scope)
    saved = self.block
    for blk, v in ((blk_a, va), (blk_b, vb)):
      self.block = blk
      self.assign_target(target, v)
    self.block = saved
    return self._refine_merged_target(target, self._block_defined_uids(blk_a) | self._block_defined_uids(blk_b))

  @staticmethod
  def _expr_struct_eq(a: Expr, b: Expr) -> bool:
    if a is b:
      return True
    if type(a) is not type(b):
      return False
    if isinstance(a, Var):
      return a.uid == b.uid  # type: ignore[union-attr]
    if isinstance(a, Const):
      return a.value == b.value and a.type == b.type  # type: ignore[union-attr]
    if isinstance(a, ops.Prim):
      return (
        a.op == b.op  # type: ignore[union-attr]
        and a.type == b.type
        and len(a.args) == len(b.args)  # type: ignore[union-attr]
        and all(Elaborator._expr_struct_eq(x, y) for x, y in zip(a.args, b.args))  # type: ignore[union-attr]
      )
    if isinstance(a, ops.Cast):
      return a.type == b.type and Elaborator._expr_struct_eq(a.arg, b.arg)  # type: ignore[union-attr]
    return False

  @staticmethod
  def _block_defined_uids(stmts: list) -> set[int]:
    uids: set[int] = set()
    for s in walk_stmts(stmts):
      if isinstance(s, (Assign, Alloc)):
        uids.add(s.var.uid)
      elif isinstance(s, ForRange):
        uids.add(s.var.uid)
    return uids

  @classmethod
  def _subblock_defined_uids(cls, stmts: list) -> set[int]:
    uids: set[int] = set()
    for s in stmts:
      if isinstance(s, If):
        uids |= cls._block_defined_uids(s.then)
        uids |= cls._block_defined_uids(s.orelse)
      elif isinstance(s, ForRange):
        uids.add(s.var.uid)
        uids |= cls._block_defined_uids(s.body)
      elif isinstance(s, While):
        uids |= cls._block_defined_uids(s.body)
    return uids

  def _expr_outer_invariant(self, e: Expr, local_uids: set[int]) -> bool:
    for n in walk_expr(e):
      if isinstance(n, Var):
        if n.uid in local_uids or n.uid in self.mutables:
          return False
      elif not isinstance(n, (Const, ops.Prim, ops.Cast)):
        return False
    return True

  def _refine_merged_target(self, target, local_uids: set[int]):
    """Preserve common outer-scoped shape, offset, strides, and contiguity across merged branches."""
    if isinstance(target, ArrayVal):
      info = self.targets.get(id(target))
      if info is None or not info.assigned:
        return target
      assigned = info.assigned
      if not all(isinstance(c, ArrayVal) and c.rank == target.rank for c in assigned):
        return target
      c0 = assigned[0]
      new_shape = list(target.shape)
      all_dims_matched = True
      for k in range(target.rank):
        d0 = c0.shape[k]
        if self._expr_outer_invariant(d0, local_uids) and all(
          self._expr_struct_eq(d0, c.shape[k]) for c in assigned[1:]
        ):
          new_shape[k] = d0
        else:
          all_dims_matched = False
      new_shape_t = tuple(new_shape)
      off0 = c0.offset
      if self._expr_outer_invariant(off0, local_uids) and all(
        self._expr_struct_eq(off0, c.offset) for c in assigned[1:]
      ):
        new_off = off0
      else:
        new_off = target.offset
      all_contig = all(c.contig for c in assigned)
      off_is_zero = isinstance(new_off, Const) and int(new_off.value) == 0
      if all_contig and all_dims_matched and off_is_zero:
        stride: Expr = ONE
        rm_strides: list[Expr] = []
        for d in reversed(new_shape_t):
          rm_strides.append(stride)
          stride = imul(stride, d)
        rm_strides.reverse()
        new_strides_t = tuple(rm_strides)
        new_contig = True
      else:
        new_strides = list(target.strides)
        for k in range(target.rank):
          s0 = c0.strides[k]
          if self._expr_outer_invariant(s0, local_uids) and all(
            self._expr_struct_eq(s0, c.strides[k]) for c in assigned[1:]
          ):
            new_strides[k] = s0
        new_strides_t = tuple(new_strides)
        new_contig = False
      if (
        new_shape_t == target.shape
        and new_off is target.offset
        and new_strides_t == target.strides
        and new_contig == target.contig
      ):
        return target
      refined = ArrayVal(
        target.elt,
        new_shape_t,
        buf=target.buf,
        offset=new_off,
        strides=new_strides_t,
        contig=new_contig,
        roots=target.roots,
      )
      self._keep.append(refined)
      return refined
    if record := record_type(target):
      return record.build(self._refine_merged_target(record.values(target), local_uids))
    if isinstance(target, tuple):
      return tuple(self._refine_merged_target(x, local_uids) for x in target)
    if isinstance(target, slice):
      return slice(
        self._refine_merged_target(target.start, local_uids),
        self._refine_merged_target(target.stop, local_uids),
        self._refine_merged_target(target.step, local_uids),
      )
    return target

  def _mergeable(self, vt, va, vb) -> bool:
    if vt[0] == "rec":
      return self._mergeable(vt[2], vt[1].values(va), vt[1].values(vb))
    if vt[0] in ("s", "a", "n"):
      return True
    if vt[0] == "t":
      return all(self._mergeable(t, x, y) for t, x, y in zip(vt[1:], va, vb))
    if vt[0] == "sl":
      return all(
        self._mergeable(t, x, y) for t, x, y in zip(vt[1:], (va.start, va.stop, va.step), (vb.start, vb.stop, vb.step))
      )
    return self.static_equal(va, vb)

  # ---- loops ----------------------------------------------------------------

  def begin_loop(self, node: ast.AST, names: frozenset[str]) -> LoopCtx:
    from .source import subscript_assigned_names

    fr = self.frame
    ctx = LoopCtx(node, self.scope, self.block, self.new_scope("loop"))
    outside = fr.src.loads_outside(node) | {
      n.id for stmt in node.orelse for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    # Carry record / dict variables whose subscripts are functionally rebound (e.g. d["k"] = v, df["c"] = expr)
    sub_names = {
      n
      for n in subscript_assigned_names(node.body)
      if record_type(fr.env.get(n, _MISSING)) is not None  # type: ignore[attr-defined]
    }
    all_names = names | sub_names
    post = []
    for name in sorted(all_names):
      v = fr.env.get(name, _MISSING)
      if v is _MISSING or isinstance(v, Undefined):
        if name in outside:
          post.append(name)
        continue
      hint_key = (fr.path, id(node), name)
      vt = self.join_vtypes(self.vtype(v), self.hint_get(hint_key))
      if vt is None or vt[0] not in ("s", "a", "t", "sl", "rec"):
        ctx.static[name] = v  # functions, None, ...: must not change in the loop
        continue
      target = self.make_target(vt, v, name, self.scope, hint_key)
      self.assign_target(target, v)
      ctx.carried[name] = (target, vt)
      fr.env[name] = target
    ctx.post_names = tuple(post)
    fr.loops.append(ctx)
    return ctx

  def sync(self, ctx: LoopCtx) -> None:
    """Write the current values of loop-carried variables to their homes."""
    fr = self.frame
    pending = []
    for name, (target, vt) in ctx.carried.items():
      v = fr.env.get(name, _MISSING)
      if v is target:
        continue
      if v is _MISSING or isinstance(v, Undefined):
        continue
      new = self.join_vtypes(vt, self.vtype(v))
      if new is None:
        raise self.error(
          TypeInferenceError,
          f"variable '{name}' changes type inside a loop: {self.describe_vtype(vt)} "
          f"becomes {self.describe_vtype(self.vtype(v))}",
        )
      if new != vt:
        self.state.hints[(fr.path, id(ctx.node), name)] = new
        self.restart("loop variable type")
      pending.append((target, v))
    for name, before in ctx.static.items():
      v = fr.env.get(name, _MISSING)
      if v is not _MISSING and not self.static_equal(v, before):
        raise self.error(
          TypeInferenceError,
          f"variable '{name}' changes from {describe(before)} to {describe(v)} inside a loop",
          hint=f"initialise '{name}' before the loop with a value of its final type",
        )
    for name in ctx.post_names:
      v = fr.env.get(name, _MISSING)
      if v is _MISSING or isinstance(v, Undefined):
        continue
      vt_v = self.vtype(v)
      if vt_v[0] not in ("s", "a", "t", "sl", "rec"):
        continue
      hint_key = (fr.path, id(ctx.node), name)
      entry = ctx.post.get(name)
      if entry is None:
        vt = self.join_vtypes(vt_v, self.hint_get(hint_key))
        if vt is None:
          continue
        target = self.make_target(vt, v, name, ctx.home, hint_key, init_block=ctx.pre_block)
        entry = ctx.post[name] = (target, vt)
      target, vt = entry
      new = self.join_vtypes(vt, vt_v)
      if new is None:
        ctx.post[name] = (Undefined(name, "has different types on different loop iterations"), vt)
        continue
      if new != vt:
        self.state.hints[hint_key] = new
        self.restart("loop variable type")
      if not isinstance(target, Undefined):
        pending.append((target, v))
    if len(pending) > 1 or any(isinstance(t, (tuple, slice)) or record_type(t) is not None for t, _ in pending):
      pending = [(t, self.snapshot(v)) for t, v in pending]
    deferred_keep: list[tuple[Var, Expr]] = []
    for target, v in pending:
      self.assign_target(target, v, deferred_keep)
    for slot, buf in deferred_keep:
      self.emit(Release(slot))
      self.emit(Assign(slot, buf))

  def end_loop(self, ctx: LoopCtx) -> None:
    fr = self.frame
    fr.loops.pop()
    for name, (target, _) in ctx.carried.items():
      fr.env[name] = target
    for name in ctx.post_names:
      entry = ctx.post.get(name)
      if entry is None:
        fr.env.pop(name, None)
      else:
        fr.env[name] = entry[0]
    # names assigned in the body but neither carried nor needed afterwards
    for name in assigned_names(ctx.node.body, ctx.node) | _target_names(ctx.node):  # type: ignore[attr-defined]
      if name in ctx.static:
        fr.env[name] = ctx.static[name]
      elif name not in ctx.carried and name not in ctx.post_names and name in fr.env:
        fr.env[name] = Undefined(name, "is only assigned inside a loop that may not have run")
    if ctx.ret_seen:
      flag = fr.ret.flag
      if fr.loops:
        outer = fr.loops[-1]
        outer.ret_seen = True
        self.emit(If(flag, [ReleaseScope(outer.scope), Break()], []))
      else:
        rest: list = []
        self.emit(If(ops.lnot(flag), rest, []))
        self.block = rest

  def blame(self) -> str | None:
    """The library function whose own code (not a function passed to it) is
    being elaborated, for error messages."""
    best = None
    for name, depth in reversed(self.lib_calls):
      if name in ("gradient", "value_and_gradient"):
        break
      # every function entered since that call has to be library code
      if not all(f.globals.get("__parakeet_lib__") for f in self.frames[depth:]):
        break
      best = name
    return best

  def no_derivative(self, message: str, node: ast.AST | None = None, hint: str | None = None) -> CompileError:
    name = self.blame()
    if name is not None:
      return self.error(UnsupportedError, f"cannot differentiate through {name}(): its derivative is not implemented")
    return self.error(UnsupportedError, message, node, hint)

  def exec_While(self, node: ast.While) -> bool:
    names = assigned_names(node.body, node) | assigned_names(node.test)
    ctx = self.begin_loop(node, names)
    self._track_exhaustion(ctx, node.orelse)
    blk: list = []
    with self.in_block(blk, ctx.scope, loop=True):
      if self._has_short_circuit_walrus(node.test):
        cond, then_env, _ = self._eval_bool_with_envs(node.test)
      else:
        cond = self.truth(self.eval(node.test), node.test)
        then_env = None
      if not (isinstance(cond, Const) and cond.value):
        self.emit(If(ops.lnot(cond), [ReleaseScope(ctx.scope), Break()], []))
      if then_env is not None:
        self.frame.env = dict(then_env)
      if not self.exec_block(node.body):
        self.sync(ctx)
        self.emit(ReleaseScope(ctx.scope))
    self.emit(While(blk, ctx.scope))
    return self._finish_loop(ctx, node, [])

  def exec_For(self, node: ast.For) -> bool:
    from ..index import SortedIndex

    it = self.eval(node.iter)
    if isinstance(it, dict):
      if self._input_tracker is not None:
        self._input_tracker.mark_opaque(it)
      it = tuple(it.keys())
    elif isinstance(it, SortedIndex):
      it = it.keys
    elif isinstance(it, (set, frozenset)):
      it = tuple(self.lift(v) for v in sorted(it, key=lambda item: (type(item).__name__, str(item))))
    elif (
      not isinstance(it, RaggedArray)
      and (ifn := self._record_dunder(it, "__iter__")) is not None
      and not inspect.isgeneratorfunction(ifn)
    ):
      it = self.call_user(self.lift(ifn), [it], {}, node.iter)
    if isinstance(it, ListVal):
      it = tuple(it.items)
    if isinstance(it, ChainVal):
      if node.orelse or _loop_transfers(node.body):
        # Fall back to single flat loop via iter_source when break/continue/else is present
        pass
      else:
        for sub_it in it.items:
          if isinstance(sub_it, ListVal):
            sub_it = tuple(sub_it.items)
          if isinstance(sub_it, tuple):
            if self._unrolled_for(node, sub_it):
              return True
          else:
            if self._exec_for_iterable(node, sub_it):
              return True
        return False
    if isinstance(it, ProductVal) and not node.orelse and not _loop_transfers(node.body):
      return self._exec_for_product(node, it)
    if isinstance(it, BatchedVal):
      return self._exec_for_batched(node, it)
    return self._exec_for_iterable(node, it)

  def _exec_for_product(self, node: ast.For, prod: ProductVal) -> bool:
    """Lower `for a, b, ... in itertools.product(p0, p1, ...):` directly to nested loops."""
    pools = prod.items
    if not pools:
      return False
    end_checks_all: list = []
    domains: list[tuple[Expr, Any]] = []
    for p in pools:
      if isinstance(p, ListVal):
        p = tuple(p.items)
      if isinstance(p, tuple):
        domains.append((Const(len(p), I), lambda i, _p=p: self.tuple_index(_p, i, node)))
      else:
        checks: list = []
        ln, gt = self.iter_source(p, node.iter, checks)
        domains.append((self.tmp(ln, "pn"), gt))
        end_checks_all.extend(checks)

    names = assigned_names(node.body, node) | _target_names(node)

    def _nest(level: int, chosen: list) -> None:
      n_d, getter = domains[level]
      ctx = self.begin_loop(node, names)
      iv = Var(f"pi{level}", I)
      self.nonneg.add(iv.uid)
      self.upper[iv.uid] = n_d
      blk: list = []
      with self.in_block(blk, ctx.scope, loop=True):
        val = getter(iv)
        if level + 1 < len(domains):
          _nest(level + 1, [*chosen, val])
          self.sync(ctx)
          self.emit(ReleaseScope(ctx.scope))
        else:
          self.assign(node.target, tuple([*chosen, val]))
          if not self.exec_block(node.body):
            self.sync(ctx)
            self.emit(ReleaseScope(ctx.scope))
      self.emit(ForRange(iv, ZERO, n_d, ONE, blk, ctx.scope))
      self.end_loop(ctx)

    _nest(0, [])
    self.block.extend(end_checks_all)
    return False

  def _exec_for_batched(self, node: ast.For, bval: BatchedVal) -> bool:
    """Lower `for batch in itertools.batched(arr, n):` into a chunked slice loop."""
    arr = self.as_array(bval.item, "itertools.batched() argument")
    if arr.rank == 0:
      raise self.error(TypeInferenceError, "itertools.batched() requires a 1-d or higher array", node)
    if arr.buf is None and arr.cost > 24:
      arr = self.as_concrete(arr)
    self.consume(arr)
    total = self.tmp(arr.shape[0], "btot")
    step = self.tmp(bval.n, "bstep")
    n_batches = self.tmp(ops.prim("floordiv", (iadd(total, isub(step, ONE)), step), I), "nbatch")
    names = assigned_names(node.body, node) | _target_names(node)
    ctx = self.begin_loop(node, names)
    self._track_exhaustion(ctx, node.orelse)
    iv = Var("bi", I)
    self.nonneg.add(iv.uid)
    self.upper[iv.uid] = n_batches
    blk: list = []
    with self.in_block(blk, ctx.scope, loop=True):
      s0 = self.tmp(imul(iv, step), "bs0")
      s1 = self.tmp(ops.imin(iadd(s0, step), total), "bs1")
      chunk = self._slice_leading(arr, s0, s1)
      self.assign(node.target, chunk)
      if not self.exec_block(node.body):
        self.sync(ctx)
        self.emit(ReleaseScope(ctx.scope))
    self.emit(ForRange(iv, ZERO, n_batches, ONE, blk, ctx.scope))
    return self._finish_loop(ctx, node, [])

  def _exec_for_iterable(self, node: ast.For, it) -> bool:
    def iterated_sets(source):
      if isinstance(source, (local_sets.LocalSet, local_dicts.LocalDict)):
        yield source
      elif isinstance(source, (EnumerateVal, BatchedVal)):
        yield from iterated_sets(source.item)
      elif isinstance(source, (ZipVal, ChainVal, ProductVal)):
        for item in source.items:
          yield from iterated_sets(item)

    guarded = [value for value in set(iterated_sets(it)) if not value.iterating]
    for value in guarded:
      value.iterating = True
    try:
      return self._exec_for_iterable_body(node, it)
    finally:
      for value in guarded:
        value.iterating = False

  def _exec_for_iterable_body(self, node, it):
    tuple_domain = isinstance(it, tuple)
    if tuple_domain and (not it or not _loop_transfers(node.body)):
      return self._unrolled_for(node, it)
    end_checks = []
    if tuple_domain:
      length, getter = self._tuple_loop_domain(it, node)
      start, stop, step = ZERO, length, ONE
    elif isinstance(it, RangeVal):
      start, stop, step = (self.tmp(x, n) for x, n in zip((it.start, it.stop, it.step), ("start", "stop", "step")))
      length = None
      getter = None
    else:
      length, getter = self.iter_source(it, node.iter, end_checks)
      start, stop, step = ZERO, self.tmp(length, "n"), ONE
    names = assigned_names(node.body, node) | _target_names(node)
    ctx = self.begin_loop(node, names)
    self._track_exhaustion(ctx, node.orelse or end_checks)
    var = Var("i", I)
    if self.is_nonneg(start) and isinstance(step, Const) and step.value > 0:
      self.nonneg.add(var.uid)
    if isinstance(step, Const) and step.value > 0:
      self.upper[var.uid] = stop
    blk: list = []
    with self.in_block(blk, ctx.scope, loop=True):
      self.assign(node.target, var if getter is None else getter(var))
      if not self.exec_block(node.body):
        self.sync(ctx)
        self.emit(ReleaseScope(ctx.scope))
    if not isinstance(step, Const):
      self.check(cmp("ne", step, 0), "ValueError", "range() arg 3 must not be zero")
    self.emit(ForRange(var, start, stop, step, blk, ctx.scope))
    return self._finish_loop(ctx, node, end_checks)

  def _track_exhaustion(self, ctx, needed):
    if needed and any(isinstance(t, ast.Break) for t in _loop_transfers(ctx.node.body)):
      ctx.exhausted = Var("exhausted", Bool)
      self.mutables.add(ctx.exhausted.uid)
      self.emit(Assign(ctx.exhausted, ops.TRUE))

  def _finish_loop(self, ctx, node, end_checks):
    self.end_loop(ctx)
    if ctx.exhausted is None:
      self.block.extend(end_checks)
      return self.exec_block(node.orelse)
    if end_checks:
      self.emit(If(ctx.exhausted, end_checks, []))
    if node.orelse:
      key = (id(node), "else guard")
      guard = self.hint_get(key)
      if guard is None:
        guard = ast.copy_location(ast.If(test=ast.Constant(True), body=node.orelse, orelse=[]), node)
        self.state.hints[key] = guard
      return self._conditional(guard, ctx.exhausted)
    return False

  def _tuple_loop_domain(self, items, node):
    """Select a fixed product of scalar columns without promoting unlike fields."""
    if all(isinstance(x, Expr) and x.type is items[0].type for x in items):
      return Const(len(items), I), lambda i: self.tuple_index(items, i, node)
    first = items[0]
    if isinstance(first, tuple) and all(type(x) is type(first) and len(x) == len(first) for x in items):
      columns = [self._tuple_loop_domain(col, node)[1] for col in zip(*items)]
      record = record_type(first)
      pack = record.build if record else tuple
      return Const(len(items), I), lambda i: pack(get(i) for get in columns)
    raise self.error(UnsupportedError, "break/continue in a tuple loop requires matching scalar or record types", node)

  def _unrolled_for(self, node: ast.For, items: tuple) -> bool:
    if items and _loop_transfers(node.body):
      raise self.error(UnsupportedError, "break/continue in an unrolled differentiated loop is unsupported", node)
    prev_hint = self._modular_call_hint
    item_hints: list[int] | None = None
    if len(items) >= 2:
      from .modular import unrolled_item_repeat_counts

      item_hints = unrolled_item_repeat_counts(items, self.not_one)
    try:
      for idx, item in enumerate(items):
        if item_hints is not None:
          cnt = item_hints[idx]
          self._modular_call_hint = max(prev_hint, cnt) if cnt >= 2 else prev_hint
        self.assign(node.target, item)
        if self.exec_block(node.body):
          return True
    finally:
      self._modular_call_hint = prev_hint
    return self.exec_block(node.orelse)

  def iter_source(self, v, node=None, end_checks=None):
    """`(length, getter)` for a value being iterated at run time."""
    if isinstance(v, (local_groups.GroupMap, local_groups.Items)):
      en = local_groups.freeze(self, v) if isinstance(v, local_groups.GroupMap) else v.entries
      perm = en.get_permutation(self)
      if isinstance(v, local_groups.Items):
        return perm.shape[0], lambda i: (en.key_at(self, i), en.bucket(self, self.elem(perm, (i,))))
      return perm.shape[0], lambda i: en.key_at(self, i)
    if isinstance(v, local_sets.LocalSet):
      v = local_sets.sorted_rows(self, v)
    if isinstance(v, local_dicts.LocalDict):
      v = local_dicts.keys_view(self, v)
    from ..index import SortedIndex

    if isinstance(v, SortedIndex):
      v = v.keys
    if isinstance(v, byte_keys.ByteRows):
      return v.ids.shape[0], lambda i: v.at(self, i)
    if isinstance(v, local_sets.SortedRows):
      return v.columns[0].shape[0], lambda i: v.at(self, i)
    if isinstance(v, ListVal):
      return self.iter_source(tuple(v.items), node, end_checks)
    if isinstance(v, (VecVal, FixedListVal)):
      return v.length, lambda i, _v=v: Load(_v.buf, i)
    if isinstance(v, ChainVal):
      arr = self.as_array(v, "itertools.chain()")
      return self.iter_source(arr, node, end_checks)
    if isinstance(v, ProductVal):
      pools = v.items
      if not pools:
        return ONE, lambda _i: ()
      parts = []
      for p in pools:
        if isinstance(p, ListVal):
          p = tuple(p.items)
        if isinstance(p, tuple):
          parts.append((Const(len(p), I), lambda i, _p=p: self.tuple_index(_p, i, node)))
        else:
          parts.append(self.iter_source(p, node, end_checks))
      lens = [self.tmp(ln, "pl") for ln, _ in parts]
      total = self.tmp(ops.iprod(lens), "ptot")

      def _get_prod(idx):
        rem = idx
        coords = [None] * len(parts)
        for k in range(len(parts) - 1, -1, -1):
          ln_k = lens[k]
          if k == 0:
            coords[k] = rem
          else:
            coords[k] = self.tmp(ops.prim("mod", (rem, ln_k), I), "pc")
            rem = self.tmp(ops.prim("floordiv", (rem, ln_k), I), "pr")
        return tuple(parts[k][1](coords[k]) for k in range(len(parts)))

      return total, _get_prod
    if isinstance(v, ArrayVal):
      if v.rank == 0:
        raise self.error(TypeInferenceError, "iteration over a 0-d array", node)
      if v.buf is None and v.cost > 24:
        v = self.as_concrete(v)
      self.consume(v)
      return v.shape[0], lambda i: self.axis_view(v, 0, i, consumed=True)
    if isinstance(v, RangeVal):
      start, step = self.tmp(v.start), self.tmp(v.step)
      return self.range_length(v), lambda i: iadd(start, imul(i, step))
    if isinstance(v, ZipVal):
      child_checks = [[] for _ in v.items]
      parts = [self.iter_source(x, node, checks) for x, checks in zip(v.items, child_checks)]
      length = parts[0][0]
      for other, _ in parts[1:]:
        length = ops.imin(length, other)
      if end_checks is not None:
        # On the final next(), zip visits children left to right. Strict zip
        # also probes remaining children when its first child is exhausted.
        live = ops.TRUE
        probe = ops.FALSE
        for i, ((n, _), checks) in enumerate(zip(parts, child_checks)):
          ended = cmp("eq", n, length)
          if checks:
            end_checks.append(If(ops.land(ops.lor(live, probe), ended), checks, []))
          if i == 0:
            probe = ops.land(v.strict, ended)
          else:
            probe = ops.land(probe, ended)
          live = ops.land(live, ops.lnot(ended))
        with self.in_block(end_checks):
          for n, _ in parts[1:]:
            self.check(
              ops.lor(ops.lnot(v.strict), cmp("eq", parts[0][0], n)),
              "ValueError",
              "zip() arguments have different lengths",
            )
      return self.tmp(length, "n"), lambda i: tuple(g(i) for _, g in parts)
    if isinstance(v, EnumerateVal):
      length, getter = self.iter_source(v.item, node, end_checks)
      start = self.tmp(v.start)
      return length, lambda i: (iadd(start, i), getter(i))
    if isinstance(v, RecordArrayView):
      if v.rank == 0:
        raise self.error(TypeInferenceError, "iteration over a 0-d RecordArray", node)
      return v.shape[0], lambda i: self._record_array_index(v, i, node)
    if isinstance(v, StructuredView):
      if v.rank == 0:
        raise self.error(TypeInferenceError, "iteration over a 0-d structured array", node)
      return v.shape[0], lambda i: self._struct_index(v, i, node)
    if isinstance(v, RaggedArray):
      if self.options.bounds_check:
        self.check(cmp("ge", v.offsets.shape[0], ONE), "ValueError", "RaggedArray offsets must have length >= 1")
      n_seg = self.tmp(isub(v.offsets.shape[0], ONE), "nseg")
      return n_seg, lambda i: self._ragged_getitem(v, i, node)
    if isinstance(v, tuple):
      arr = self.as_array(v)
      return self.iter_source(arr, node)
    raise self.error(TypeInferenceError, f"{describe(v)} is not iterable", node)

  def range_length(self, r: RangeVal) -> Expr:
    start, stop, step = r.start, r.stop, r.step
    if isinstance(step, Const):
      if step.value == 0:
        raise self.error(StaticValueError, "range() arg 3 must not be zero")
      if step.value > 0:
        span = isub(stop, start)
        n = span if step.value == 1 else ops.idiv(iadd(span, step.value - 1), step)
      else:
        n = ops.idiv(iadd(isub(start, stop), -step.value - 1), -step.value)
      if (isinstance(n, Var) and n.uid in self.nonneg) or (isinstance(n, Const) and n.value >= 0):
        return n
      length = self.tmp(ops.imax(n, 0), "n")
    else:
      step = self.tmp(step)
      self.check(cmp("ne", step, 0), "ValueError", "range() arg 3 must not be zero")
      pos = cmp("gt", step, 0)
      mag = ops.select(pos, step, isub(0, step))
      dist = ops.select(pos, isub(stop, start), isub(start, stop))
      length = self.tmp(ops.imax(ops.idiv(iadd(dist, isub(mag, 1)), mag), 0), "n")
    if isinstance(length, Var):
      self.nonneg.add(length.uid)
    return length

  def _innermost_loop(self, node) -> LoopCtx:
    fr = self.frame
    if not fr.loops:
      raise self.error(CompileError, f"'{_stmt_name(node)}' outside loop", node)
    return fr.loops[-1]

  def exec_Break(self, node) -> bool:
    ctx = self._innermost_loop(node)
    self._flush_gather_checks_on_exit(min_loop_stack_depth=len(self._loop_entry_stack))
    if ctx.exhausted is not None:
      self.emit(Assign(ctx.exhausted, ops.FALSE))
    self.sync(ctx)
    self.emit(ReleaseScope(ctx.scope))
    self.emit(Break())
    return True

  def exec_Continue(self, node) -> bool:
    ctx = self._innermost_loop(node)
    self._flush_gather_checks_on_exit(min_loop_stack_depth=len(self._loop_entry_stack))
    self.sync(ctx)
    self.emit(ReleaseScope(ctx.scope))
    self.emit(Continue())
    return True

  def exec_Return(self, node: ast.Return) -> bool:
    v = self.eval(node.value) if node.value is not None else None
    fr = self.frame
    if fr.return_self is not None:
      if v is not None:
        raise self.error(TypeInferenceError, "__init__() should return None", node)
      v = fr.env[fr.return_self]
    ret = fr.ret
    ret.count += 1
    if self.block is fr.entry_block and not fr.loops and ret.target is _MISSING:
      ret.value, ret.done = v, True
      return True
    v = self.bindable(v, "ret")
    vt = self.vtype(v)
    hint_key = (fr.path, "ret")
    if ret.target is _MISSING:
      joined = self.join_vtypes(vt, self.hint_get(hint_key))
      if joined is None:
        joined = vt
      ret.vtype = joined
      if joined[0] in ("s", "a", "t", "sl", "rec"):
        ret.target = self.make_target(joined, v, "ret", fr.scope, hint_key)
      else:
        ret.target = v
    else:
      joined = self.join_vtypes(ret.vtype, vt)
      if joined is None or (
        joined[0] not in ("s", "a", "t", "sl", "rec", "n") and not self.static_equal(ret.target, v)
      ):
        raise self.error(
          TypeInferenceError,
          f"function returns values of incompatible types: {self.describe_vtype(ret.vtype)} "
          f"and {self.describe_vtype(vt)}",
          node,
        )
      if joined != ret.vtype:
        self.state.hints[hint_key] = joined
        self.restart("return type")
    if ret.vtype[0] in ("s", "a", "t", "sl", "rec"):
      self.assign_target(ret.target, v)
    self._flush_gather_checks_on_exit(min_loop_stack_depth=0)
    if fr.loops:
      if ret.flag is None:
        ret.flag = Var("returned", Bool)
        self.mutables.add(ret.flag.uid)
        fr.entry_block.insert(fr.entry_pos, Assign(ret.flag, Const(False, Bool)))
      self.emit(Assign(ret.flag, Const(True, Bool)))
      inner = fr.loops[-1]
      inner.ret_seen = True
      self.emit(ReleaseScope(inner.scope))
      self.emit(Break())
    return True

  # ============================================================== expressions

  def eval(self, node: ast.expr):
    self.node_stack.append(node)
    try:
      method = getattr(self, "eval_" + type(node).__name__, None)
      if method is None:
        raise self.error(
          UnsupportedError, f"'{type(node).__name__}' expressions are not supported in compiled code", node
        )
      v = method(node)
      if id(node) in self.state.eager:
        v = self.force_eager(v)
      return v
    except CompileError as e:
      if e.location is None:
        e.location, e.call_chain = self.loc(node), self.call_chain()
      raise
    finally:
      self.node_stack.pop()

  def force_eager(self, v):
    if isinstance(v, ArrayVal):
      return self.as_concrete(v)
    if record := record_type(v):
      return record.build(self.force_eager(x) for x in record.values(v))
    if isinstance(v, tuple):
      return tuple(self.force_eager(x) for x in v)
    return v

  def eval_Constant(self, node: ast.Constant):
    v = node.value
    if isinstance(v, (bytes, complex)):
      return self.lift(v)
    if isinstance(v, (bool, int, float)) or v is None or isinstance(v, str) or v is Ellipsis:
      if isinstance(v, int) and not isinstance(v, bool) and not -(2**63) <= v < 2**64:
        raise self.error(StaticValueError, f"integer literal {v} does not fit in 64 bits", node)
      return self.lift(v) if not (isinstance(v, int) and v >= 2**63) else Const(v, ScalarType("uint64"))
    raise self.error(UnsupportedError, f"{type(v).__name__} literals are not supported", node)

  def load_name(self, name: str, node=None):
    fr: Frame | None = self.frame
    last = fr
    while fr is not None:
      v = fr.env.get(name, _MISSING)
      if v is not _MISSING:
        if isinstance(v, Undefined):
          raise self.error(CompileError, f"variable '{name}' {v.reason}", node)
        return v
      if name in fr.locals:
        raise self.error(CompileError, f"local variable '{name}' is used before it is assigned", node)
      if fr.cells is not None and name in fr.cells:
        v = fr.cells[name]
        if isinstance(v, Undefined):
          raise self.error(CompileError, f"variable '{name}' {v.reason}", node)
        return v
      last = fr
      fr = fr.lexical
    g = last.globals
    if name in g:
      obj = g[name]
      if isinstance(obj, pytypes.ModuleType):
        return obj
      if g.get("__parakeet_lib__"):
        return self.lift(obj)
      return self.implicit_value(("global", id(g), name), lambda g=g, name=name: g[name], obj)
    b = builtins.__dict__
    if name in b:
      return self.lift(b[name])
    raise self.error(CompileError, f"name '{name}' is not defined", node)

  def eval_Name(self, node: ast.Name):
    return self.load_name(node.id, node)

  def eval_NamedExpr(self, node: ast.NamedExpr):
    v = self.bindable(self.eval(node.value), node.target.id)
    self.frame.env[node.target.id] = v
    return v

  def eval_Tuple(self, node: ast.Tuple):
    out = []
    for e in node.elts:
      if isinstance(e, ast.Starred):
        v = self.eval(e.value)
        out.extend(self.unpack_star(v, e))
      else:
        out.append(self.eval(e))
    return tuple(out)

  def unpack_star(self, v, node) -> list:
    if isinstance(v, tuple):
      if self._input_tracker is not None and record_type(v) is not None:
        self._input_tracker.note_all_fields_read(v)
      return list(v)
    if isinstance(v, ListVal):
      return list(v.items)
    if isinstance(v, ArrayVal) and v.rank >= 1 and isinstance(v.shape[0], Const):
      return [self.getitem(v, Const(k, I)) for k in range(v.shape[0].value)]
    raise self.error(
      TypeInferenceError, f"cannot unpack {describe(v)} with '*': its length is not known at compile time", node
    )

  def eval_List(self, node: ast.List):
    from .. import lib

    items = list(self.eval_Tuple(node))  # type: ignore[arg-type]
    hint_key = (self.frame.path, id(node), "vec_elt")
    vec_elt = self.hint_get(hint_key)
    if vec_elt is not None:
      return self._alloc_vec(vec_elt, items)
    if not items or self._force_list_node is node:
      return ListVal(
        items,
        origin=node,
        path=self.frame.path,
        loop_depth=self.loop_depth,
        branch_depth=len(self.if_stack),
      )
    # Try building an ArrayVal for ordinary homogeneous numeric literals; fall back to ListVal for heterogeneous lists
    try:
      with self.trial():
        lib.array_literal(self, items)
    except ParakeetError:
      return ListVal(
        items,
        origin=node,
        path=self.frame.path,
        loop_depth=self.loop_depth,
        branch_depth=len(self.if_stack),
      )
    return lib.array_literal(self, items)

  def eval_Set(self, node: ast.Set):
    items = []
    for e in node.elts:
      v = self.eval(e)
      if isinstance(v, Const):
        items.append(v.value)
      elif isinstance(v, (str, bool, int, float)) or v is None:
        items.append(v)
      else:
        raise self.error(
          StaticValueError,
          f"set literals inside @jit require compile-time scalar/string constants, got {describe(v)}",
          e,
        )
    return frozenset(items)

  def eval_SetComp(self, node: ast.SetComp):
    if any(g.is_async for g in node.generators):
      raise self.error(UnsupportedError, "async set comprehensions are not supported", node)
    pre_source = None
    if len(node.generators) == 1:
      gen = node.generators[0]
      src = self.eval(gen.iter)
      if isinstance(src, (dict, tuple, ListVal, set, frozenset)):
        if isinstance(src, dict):
          seq = tuple(src.keys())
        elif isinstance(src, tuple):
          seq = src
        elif isinstance(src, ListVal):
          seq = tuple(src.items)
        else:
          seq = tuple(self.lift(v) for v in sorted(src, key=lambda item: (type(item).__name__, str(item))))
        out: list[Any] = []
        is_static = True
        saved_env = dict(self.frame.env)
        try:
          with self.trial() as tblk:
            for item in seq:
              self._bind_static_target(gen.target, item)
              keep = True
              for cond_node in gen.ifs:
                cv = self.truth(self.eval(cond_node), cond_node)
                if not isinstance(cv, Const):
                  is_static = False
                  break
                if not cv.value:
                  keep = False
                  break
              if not is_static:
                break
              if not keep:
                continue
              v = self.eval(node.elt)
              if isinstance(v, Const):
                out.append(v.value)
              elif isinstance(v, (str, bool, int, float)) or v is None:
                out.append(v)
              else:
                is_static = False
                break
            if tblk:
              is_static = False
        finally:
          self.frame.env = saved_env
        if is_static:
          return frozenset(out)
        # Runtime fallback over static container (e.g. runtime scalar elements or runtime if guards)
        from .. import lib

        vals: list[Any] = []
        masks: list[Expr] = []
        has_runtime_mask = False
        saved_env = dict(self.frame.env)
        try:
          for item in seq:
            self._bind_static_target(gen.target, item)
            keep_expr: Expr = ops.TRUE
            skip = False
            for cond_node in gen.ifs:
              cv = self.truth(self.eval(cond_node), cond_node)
              if isinstance(cv, Const):
                if not cv.value:
                  skip = True
                  break
              else:
                has_runtime_mask = True
                keep_expr = ops.land(keep_expr, cv)
            if skip:
              continue
            vals.append(self.eval(node.elt))
            masks.append(keep_expr)
        finally:
          self.frame.env = saved_env
        arr = lib.array_literal(self, vals)
        if not isinstance(arr, ArrayVal) or arr.rank != 1:
          raise self.error(
            TypeInferenceError,
            f"runtime set comprehension elements must be scalars, got {describe(arr)}",
            node.elt,
          )
        if has_runtime_mask:
          mask_arr = lib.array_literal(self, masks)
          arr = self.getitem(arr, mask_arr)
        return self.call(self.lift(np.unique), [arr], {}, node)
      pre_source = src
    # Runtime set comprehension: evaluate comprehension and deduplicate via np.unique
    arr = self._comprehension(node, node.elt, pre_source=pre_source)
    if not isinstance(arr, ArrayVal) or arr.rank != 1:
      raise self.error(
        TypeInferenceError,
        f"runtime set comprehension elements must be scalars, got {describe(arr)}",
        node.elt,
      )
    return self.call(self.lift(np.unique), [arr], {}, node)

  def eval_Dict(self, node: ast.Dict):
    origin = (self.frame.path, id(node))
    if self.hint_get((*origin, "dict_schema")) is not None:
      d = local_dicts.new(self, origin)
      for k_node, v_node in zip(node.keys, node.values):
        if k_node is None:
          mapping = self.eval(v_node)
          if isinstance(mapping, local_dicts.LocalDict):
            n_m, get_m = self.iter_source(local_dicts.items_view(self, mapping), v_node)
            iv = Var("du", I)
            sc = self.new_scope("loop")
            blk: list = []
            with self.in_block(blk, sc, loop=True):
              mk, mv = get_m(iv)
              local_dicts.setitem(self, d, mk, mv)
              self.emit(ReleaseScope(sc))
            self.emit(ForRange(iv, ZERO, n_m, ONE, blk, sc))
          else:
            raise self.error(
              TypeInferenceError,
              f"'**' dict unpacking into a runtime dict expects a runtime dict, got {describe(mapping)}",
              v_node,
            )
        else:
          local_dicts.setitem(self, d, self.eval(k_node), self.eval(v_node))
      return d

    out: dict[str, Any] = {}
    raw_pairs: list[tuple[Any, Any]] = []
    has_non_str = False
    for k_node, v_node in zip(node.keys, node.values):
      if k_node is None:
        mapping = self.eval(v_node)
        if not isinstance(mapping, dict):
          raise self.error(
            TypeInferenceError,
            f"'**' dict unpacking requires a compile-time dict, got {describe(mapping)}",
            v_node,
          )
        if self._input_tracker is not None:
          self._input_tracker.mark_opaque(mapping)
        for mk, mv in mapping.items():
          if not isinstance(mk, str):
            has_non_str = True
          raw_pairs.append((mk, mv))
      else:
        key = self.eval(k_node)
        val = self.eval(v_node)
        if not isinstance(key, str):
          has_non_str = True
        raw_pairs.append((key, val))

    if has_non_str:
      # Promote non-string-keyed dict literals (e.g. `{1: 10.0, 2: 20.0}`) directly to LocalDict
      k_mode, k_types = local_dicts.key_schema_of(self, raw_pairs[0][0])
      v_type = local_dicts.val_type_of(self, raw_pairs[0][1])
      for rk, rv in raw_pairs[1:]:
        km2, kt2 = local_dicts.key_schema_of(self, rk)
        if km2 != k_mode or len(kt2) != len(k_types):
          raise self.error(TypeInferenceError, "runtime dict keys must have a single uniform key structure", node)
        k_types = tuple(join(a, b).strong for a, b in zip(k_types, kt2))
        v_type = join(v_type, local_dicts.val_type_of(self, rv)).strong
      schema = (k_mode, k_types, v_type)
      self.state.hints[(*origin, "dict_schema")] = schema
      d = local_dicts.new(self, origin, schema)
      for rk, rv in raw_pairs:
        local_dicts.setitem(self, d, rk, rv)
      return d

    for mk, mv in raw_pairs:
      out[mk] = mv
    self._dict_origins[id(out)] = origin
    self._keep.append(out)
    return out

  def eval_DictComp(self, node: ast.DictComp):
    if any(g.is_async for g in node.generators):
      raise self.error(UnsupportedError, "async dict comprehensions are not supported", node)
    pre_source = None
    k_arr: ArrayVal | None = None
    v_arr: ArrayVal | None = None
    if len(node.generators) == 1:
      gen = node.generators[0]
      src = self.eval(gen.iter)
      if isinstance(src, (dict, tuple, ListVal, set, frozenset)):
        if isinstance(src, dict):
          items = tuple(src.keys())
        elif isinstance(src, tuple):
          items = src
        elif isinstance(src, ListVal):
          items = tuple(src.items)
        else:
          items = tuple(self.lift(v) for v in sorted(src, key=lambda item: (type(item).__name__, str(item))))
        # Check if all guards are compile-time constants and all kept keys are compile-time strings
        is_static_str_dict = True
        saved_env = dict(self.frame.env)
        try:
          with self.trial():
            for item in items:
              self._bind_static_target(gen.target, item)
              keep = True
              for cond_node in gen.ifs:
                cv = self.truth(self.eval(cond_node), cond_node)
                if not isinstance(cv, Const):
                  is_static_str_dict = False
                  break
                if not cv.value:
                  keep = False
                  break
              if not is_static_str_dict:
                break
              if not keep:
                continue
              k = self.eval(node.key)
              if not isinstance(k, str):
                is_static_str_dict = False
                break
        finally:
          self.frame.env = saved_env
        if is_static_str_dict:
          out: dict[str, Any] = {}
          saved_env = dict(self.frame.env)
          try:
            for item in items:
              self._bind_static_target(gen.target, item)
              keep = True
              for cond_node in gen.ifs:
                cv = self.truth(self.eval(cond_node), cond_node)
                if not cv.value:
                  keep = False
                  break
              if not keep:
                continue
              k = self.eval(node.key)
              out[k] = self.eval(node.value)
          finally:
            self.frame.env = saved_env
          return out
        # Runtime SortedIndex fallback over static container (e.g. int/scalar keys or runtime guards)
        from .. import lib

        keys_list: list[Any] = []
        vals_list: list[Any] = []
        masks_list: list[Expr] = []
        has_runtime_mask = False
        saved_env = dict(self.frame.env)
        try:
          for item in items:
            self._bind_static_target(gen.target, item)
            keep_expr: Expr = ops.TRUE
            skip = False
            for cond_node in gen.ifs:
              cv = self.truth(self.eval(cond_node), cond_node)
              if isinstance(cv, Const):
                if not cv.value:
                  skip = True
                  break
              else:
                has_runtime_mask = True
                keep_expr = ops.land(keep_expr, cv)
            if skip:
              continue
            keys_list.append(self.eval(node.key))
            vals_list.append(self.eval(node.value))
            masks_list.append(keep_expr)
        finally:
          self.frame.env = saved_env
        k_arr = lib.array_literal(self, keys_list)
        v_arr = lib.array_literal(self, vals_list)
        if has_runtime_mask:
          mask_arr = lib.array_literal(self, masks_list)
          k_arr = self.getitem(k_arr, mask_arr)
          v_arr = self.getitem(v_arr, mask_arr)
      else:
        pre_source = src
    if k_arr is None or v_arr is None:
      # Runtime dict comprehension: evaluate (keys, values) and lower to SortedIndex
      pair_node = ast.Tuple(elts=[node.key, node.value], ctx=ast.Load())
      ast.copy_location(pair_node, node)
      kv = self._comprehension(node, pair_node, pre_source=pre_source)
      if not (isinstance(kv, tuple) and len(kv) == 2 and isinstance(kv[0], ArrayVal) and isinstance(kv[1], ArrayVal)):
        raise self.error(
          TypeInferenceError,
          f"runtime dict comprehension expects scalar key/value pairs, got {describe(kv)}",
          node,
        )
      k_arr, v_arr = kv
    if not isinstance(k_arr, ArrayVal) or not isinstance(v_arr, ArrayVal) or k_arr.rank != 1 or v_arr.rank != 1:
      raise self.error(
        TypeInferenceError,
        "runtime dict comprehension requires scalar keys and scalar values",
        node,
      )
    from ..index import SortedIndex

    order = self.call(self.lift(np.argsort), [k_arr], {}, node)
    sk = self.as_concrete(self.getitem(k_arr, order))
    sv = self.as_concrete(self.getitem(v_arr, order))
    n = sk.shape[0]
    # Keep the last occurrence for duplicate keys (matching Python dict semantics)
    from .. import lib

    def _keep_last(idx):
      i = idx[0]
      is_last = cmp("eq", iadd(i, ONE), n)
      nxt = ops.select(is_last, i, iadd(i, ONE))
      return ops.lor(is_last, ops.prim("ne", (self.elem(sk, (i,)), self.elem(sk, (nxt,))), Bool))

    keep = lib.build_map(self, (n,), _keep_last, "dict comprehension dedup")
    picks = self.nonzero1d(keep)
    return SortedIndex(self.as_concrete(self.getitem(sk, picks)), self.as_concrete(self.getitem(sv, picks)))

  def _bind_static_target(self, target: ast.expr, value) -> None:
    if isinstance(target, ast.Name):
      self.frame.env[target.id] = value
      return
    if isinstance(target, (ast.Tuple, ast.List)):
      if not isinstance(value, tuple) or len(value) != len(target.elts):
        raise self.error(TypeInferenceError, f"cannot unpack {describe(value)} into {len(target.elts)} names", target)
      for sub_t, sub_v in zip(target.elts, value):
        self._bind_static_target(sub_t, sub_v)
      return
    raise self.error(UnsupportedError, "unsupported dict comprehension loop target", target)

  # ---- static ListVal, CPU VecVal, and GPU FixedListVal operations ----------

  def _promote_list_to_vec(self, lst: ListVal, elt: ScalarType) -> None:
    if lst.origin is None:
      raise self.error(
        UnsupportedError,
        "cannot mutate a compile-time list inside a dynamic loop or branch without a list literal origin",
      )
    hint_key = (lst.path, id(lst.origin), "vec_elt")
    prev = self.hint_get(hint_key)
    target_elt = elt.strong if prev is None else join(prev, elt.strong).strong
    self.state.hints[hint_key] = target_elt
    self.restart("runtime growable list")

  def _alloc_vec(self, elt: ScalarType, init_items: list) -> VecVal:
    elt = elt.strong
    init_cap = max(8, len(init_items))
    buf = Var("vec_buf", BufType(elt))
    slot = Var("vec_keep", BufType(elt))
    length = Var("vec_len", I)
    cap = Var("vec_cap", I)
    for v in (buf, slot, length, cap):
      self.mutables.add(v.uid)
    self.nonneg.add(length.uid)
    self.nonneg.add(cap.uid)
    self.scope.owned.append(slot)
    self.emit(Alloc(buf, Const(init_cap, I), zero=False))
    self.emit(Assign(slot, buf))
    self.emit(Assign(cap, Const(init_cap, I)))
    for k, item in enumerate(init_items):
      sv = cast(self.as_scalar(item, "list element"), elt)
      self.emit(Store(buf, Const(k, I), sv))
    self.emit(Assign(length, Const(len(init_items), I)))
    return VecVal(buf, length, cap, elt, slot, self.scope)

  def _alloc_vec_from_array(self, arr: ArrayVal, elt: ScalarType, hint_key=None) -> VecVal:
    """Materialize a 1-d `ArrayVal` into a growable `VecVal`."""
    elt = elt.strong
    if hint_key is not None and hint_key not in self.state.hints:
      self.state.hints[hint_key] = elt
    src = self.as_concrete(arr) if arr.buf is None and arr.cost > 4 else arr
    self.consume(src)
    n = self.tmp(src.shape[0], "vec_n")
    init_cap = self.tmp(ops.imax(Const(8, I), n), "vec_icap")
    buf = Var("vec_buf", BufType(elt))
    slot = Var("vec_keep", BufType(elt))
    length = Var("vec_len", I)
    cap = Var("vec_cap", I)
    for v in (buf, slot, length, cap):
      self.mutables.add(v.uid)
    self.nonneg.add(length.uid)
    self.nonneg.add(cap.uid)
    self.scope.owned.append(slot)
    self.emit(Alloc(buf, init_cap, zero=False))
    self.emit(Assign(slot, buf))
    self.emit(Assign(cap, init_cap))
    ci = Var("vi", I)
    self.nonneg.add(ci.uid)
    self.upper[ci.uid] = n
    cp_scope = Scope("loop")
    cp_body: list = []
    with self.in_block(cp_body, cp_scope, loop=True):
      self.emit(Store(buf, ci, cast(self.elem(src, (ci,)), elt)))
      self.emit(ReleaseScope(cp_scope))
    self.emit(ForRange(ci, ZERO, n, ONE, cp_body, cp_scope, simd=True))
    self.emit(Assign(length, n))
    return VecVal(buf, length, cap, elt, slot, self.scope)

  def list_append(self, lst: ListVal, value) -> None:
    if self.loop_depth > lst.loop_depth or len(self.if_stack) > lst.branch_depth:
      sv = self.as_scalar(value, "list.append() element")
      self._promote_list_to_vec(lst, sv.type)
    lst.items.append(value)

  def list_extend(self, lst: ListVal, values) -> None:
    if self.loop_depth > lst.loop_depth or len(self.if_stack) > lst.branch_depth:
      arr = self.as_array(values, "list.extend() iterable")
      if arr.rank != 1:
        raise self.error(TypeInferenceError, "runtime list.extend() expects a 1-d iterable")
      self._promote_list_to_vec(lst, arr.elt)
    if isinstance(values, ListVal):
      lst.items.extend(values.items)
    elif isinstance(values, tuple):
      lst.items.extend(values)
    elif isinstance(values, ArrayVal) and values.rank >= 1 and isinstance(values.shape[0], Const):
      for k in range(values.shape[0].value):
        lst.items.append(self.getitem(values, Const(k, I)))
    else:
      arr = self.as_array(values, "list.extend() iterable")
      if arr.rank != 1:
        raise self.error(TypeInferenceError, "list.extend() expects a 1-d iterable")
      self._promote_list_to_vec(lst, arr.elt)

  def list_pop(self, lst: ListVal, index=None):
    if self.loop_depth > lst.loop_depth or len(self.if_stack) > lst.branch_depth:
      elt = self.as_scalar(lst.items[0], "list element").type if lst.items else WeakFloat
      self._promote_list_to_vec(lst, elt)
    if not lst.items:
      raise self.error(StaticValueError, "pop from empty list")
    k = -1 if index is None else self.static_int(index, "list.pop() index")
    if not -len(lst.items) <= k < len(lst.items):
      raise self.error(StaticValueError, f"pop index {k} out of range")
    return lst.items.pop(k)

  def list_clear(self, lst: ListVal) -> None:
    if self.loop_depth > lst.loop_depth or len(self.if_stack) > lst.branch_depth:
      elt = self.as_scalar(lst.items[0], "list element").type if lst.items else WeakFloat
      self._promote_list_to_vec(lst, elt)
    lst.items.clear()

  def list_setitem(self, lst: ListVal, index, value, node=None) -> None:
    if self.loop_depth > lst.loop_depth or len(self.if_stack) > lst.branch_depth:
      sv = self.as_scalar(value, "list element")
      self._promote_list_to_vec(lst, sv.type)
    k = self.static_int(index, "list index")
    if not -len(lst.items) <= k < len(lst.items):
      raise self.error(StaticValueError, f"list assignment index {k} out of range", node)
    lst.items[k] = value

  def vec_append(self, vec: VecVal, value) -> None:
    sv = self.as_scalar(value, "list.append() element")
    if join(vec.elt, sv.type.strong).strong is not vec.elt:
      # Widen element type on restart if an int vec receives a float
      new_elt = join(vec.elt, sv.type.strong).strong
      for k, v in list(self.state.hints.items()):
        if len(k) == 3 and k[2] == "vec_elt" and v is vec.elt:
          self.state.hints[k] = new_elt
      self.restart("runtime list element type widening")
    val = self.tmp(cast(sv, vec.elt), "vval")
    grow_blk: list = []
    with self.in_block(grow_blk):
      new_cap = self.tmp(imul(vec.cap, Const(2, I)), "ncap")
      new_buf = Var("nbuf", BufType(vec.elt))
      self.emit(Alloc(new_buf, new_cap, zero=False))
      cp_i = Var("vi", I)
      self.nonneg.add(cp_i.uid)
      cp_scope = Scope("loop")
      cp_body: list = [Store(new_buf, cp_i, Load(vec.buf, cp_i)), ReleaseScope(cp_scope)]
      self.emit(ForRange(cp_i, ZERO, vec.length, ONE, cp_body, cp_scope, simd=True))
      self.emit(Release(vec.slot))
      self.emit(Assign(vec.slot, new_buf))
      self.emit(Assign(vec.buf, new_buf))
      self.emit(Assign(vec.cap, new_cap))
    self.emit(If(cmp("ge", vec.length, vec.cap), grow_blk, []))
    self.emit(Store(vec.buf, vec.length, val))
    self.emit(Assign(vec.length, iadd(vec.length, ONE)))

  def vec_extend(self, vec: VecVal, values) -> None:
    length, getter = self.iter_source(values)
    n = self.tmp(length, "en")
    iv = Var("ei", I)
    self.nonneg.add(iv.uid)
    self.upper[iv.uid] = n
    sc = Scope("loop")
    blk: list = []
    with self.in_block(blk, sc, loop=True):
      self.vec_append(vec, getter(iv))
      self.emit(ReleaseScope(sc))
    self.emit(ForRange(iv, ZERO, n, ONE, blk, sc))

  def vec_pop(self, vec: VecVal) -> Expr:
    self.check(cmp("gt", vec.length, ZERO), "IndexError", "pop from empty list")
    self.emit(Assign(vec.length, isub(vec.length, ONE)))
    return self.tmp(Load(vec.buf, vec.length), "vpop")

  def vec_clear(self, vec: VecVal) -> None:
    self.emit(Assign(vec.length, ZERO))

  def vec_getitem(self, vec: VecVal, index, node=None):
    if isinstance(index, slice):
      return self.getitem(self.vec_to_array(vec), index)
    idx = self.normalize_index(self.as_index(index, "list index"), vec.length)
    return self.tmp(Load(vec.buf, idx), "velem")

  def vec_setitem(self, vec: VecVal, index, value, node=None) -> None:
    idx = self.normalize_index(self.as_index(index, "list index"), vec.length)
    sv = cast(self.as_scalar(value, "list element"), vec.elt)
    self.emit(Store(vec.buf, idx, sv))

  def vec_to_array(self, vec: VecVal) -> ArrayVal:
    # Zero-copy 1-d view over the first `vec.length` elements of `vec.buf`
    root = Root(vec.home, "vec")
    length_snap = self.copy_scalar(vec.length, "vlen")
    buf_snap = Var("vbuf", BufType(vec.elt))
    self.emit(Assign(buf_snap, vec.buf))
    arr = ArrayVal(
      vec.elt,
      (length_snap,),
      buf=buf_snap,
      offset=ZERO,
      strides=(ONE,),
      roots=frozenset({root}),
      contig=True,
    )
    arr.inj = True
    return arr

  def fixed_list_append(self, fl: FixedListVal, value) -> None:
    sv = self.tmp(cast(self.as_scalar(value, "fixed_list.append() element"), fl.elt), "fval")
    if self.options.bounds_check:
      self.check(
        cmp("lt", fl.length, Const(fl.cap, I)),
        "IndexError",
        "fixed_list capacity {0} exceeded",
        Const(fl.cap, I),
      )
    self.emit(Store(fl.buf, fl.length, sv))
    self.emit(Assign(fl.length, iadd(fl.length, ONE)))

  def fixed_list_extend(self, fl: FixedListVal, values) -> None:
    length, getter = self.iter_source(values)
    n = self.tmp(length, "fen")
    iv = Var("fei", I)
    self.nonneg.add(iv.uid)
    self.upper[iv.uid] = n
    sc = Scope("loop")
    blk: list = []
    with self.in_block(blk, sc, loop=True):
      self.fixed_list_append(fl, getter(iv))
      self.emit(ReleaseScope(sc))
    self.emit(ForRange(iv, ZERO, n, ONE, blk, sc))

  def fixed_list_pop(self, fl: FixedListVal) -> Expr:
    if self.options.bounds_check:
      self.check(cmp("gt", fl.length, ZERO), "IndexError", "pop from empty fixed_list")
    self.emit(Assign(fl.length, isub(fl.length, ONE)))
    return self.tmp(Load(fl.buf, fl.length), "fpop")

  def fixed_list_clear(self, fl: FixedListVal) -> None:
    self.emit(Assign(fl.length, ZERO))

  def fixed_list_getitem(self, fl: FixedListVal, index, node=None):
    idx = self.normalize_index(self.as_index(index, "fixed_list index"), fl.length)
    return self.tmp(Load(fl.buf, idx), "felem")

  def fixed_list_setitem(self, fl: FixedListVal, index, value, node=None) -> None:
    idx = self.normalize_index(self.as_index(index, "fixed_list index"), fl.length)
    sv = cast(self.as_scalar(value, "fixed_list element"), fl.elt)
    self.emit(Store(fl.buf, idx, sv))

  def fixed_list_to_array(self, fl: FixedListVal) -> ArrayVal:
    # Copy stack buffer out to a heap ArrayVal (stack buffers cannot escape their scope)
    n = self.copy_scalar(fl.length, "flen")
    out = self.alloc_array(fl.elt, (n,), zero=False, label="fl_out")
    iv = Var("fi", I)
    self.nonneg.add(iv.uid)
    sc = Scope("loop")
    self.emit(ForRange(iv, ZERO, n, ONE, [Store(out.buf, iv, Load(fl.buf, iv)), ReleaseScope(sc)], sc, simd=True))
    self.record_store(out)
    return out

  def eval_Slice(self, node: ast.Slice):
    return slice(
      None if node.lower is None else self.eval(node.lower),
      None if node.upper is None else self.eval(node.upper),
      None if node.step is None else self.eval(node.step),
    )

  def eval_index(self, node: ast.expr):
    if isinstance(node, ast.Tuple):
      return tuple(self.eval(e) for e in node.elts)
    return self.eval(node)

  def eval_Subscript(self, node: ast.Subscript):
    obj = self.eval(node.value)
    index = self.eval_index(node.slice)
    return self.subscript(obj, index, node)

  def subscript(self, obj, index, node=None):
    if isinstance(obj, local_groups.GroupMap):
      parent = self.node_stack[-2] if len(self.node_stack) > 1 else None
      if isinstance(parent, ast.Attribute) and parent.value is node and parent.attr in ("append", "add", "update"):
        call = self.node_stack[-3] if len(self.node_stack) > 2 else None
        if not isinstance(call, ast.Call) or call.func is not parent:
          raise self.error(
            UnsupportedError, "mutating an aliased defaultdict bucket is unsupported; call the method directly", node
          )
        return local_groups.BucketWriter(obj, index)
      entries, row = local_groups.lookup(self, obj, index)
      self.check(cmp("ge", row, ZERO), "KeyError", "missing key would mutate a frozen defaultdict")
      return entries.bucket(self, row)
    if isinstance(obj, (local_sets.SortedRows, byte_keys.ByteRows)):
      return obj.at(self, index)
    if isinstance(obj, ArrayVal):
      if isinstance(index, tuple):
        index = tuple(self._index_item(x) for x in index)
      else:
        index = self._index_item(index)
      return self.getitem(obj, index)
    if isinstance(obj, ComplexArray):
      if isinstance(index, tuple):
        index = tuple(self._index_item(x) for x in index)
      else:
        index = self._index_item(index)
      re_i = self.getitem(obj.re, index)
      im_i = self.getitem(obj.im, index)
      if isinstance(re_i, Expr) and isinstance(im_i, Expr):
        return ComplexScalar(re_i, im_i)
      return ComplexArray(re_i, im_i)
    if isinstance(obj, RecordArrayView):
      if isinstance(index, str):
        if index not in obj.names:
          raise self.error(StaticValueError, f"RecordArray({obj.cls.__name__}) has no field {index!r}", node)
        return obj.field(index)
      return self._record_array_index(obj, index, node)
    if isinstance(obj, StructuredView):
      if isinstance(index, str):
        if index not in obj.names:
          raise self.error(StaticValueError, f"structured array has no field {index!r}", node)
        return obj.field(index)
      return self._struct_index(obj, index, node)
    if isinstance(obj, StructuredRow):
      if not isinstance(index, str) or index not in obj.names:
        raise self.error(StaticValueError, f"structured row has no field {index!r}", node)
      return obj.field(index)
    if isinstance(obj, RaggedArray):
      return self._ragged_getitem(obj, index, node)
    from ..index import SortedIndex

    if isinstance(obj, SortedIndex):
      from ..lib.index_lib import _sorted_index_getitem

      return _sorted_index_getitem(self, obj, index)
    if isinstance(obj, local_dicts.LocalDict):
      return local_dicts.getitem(self, obj, index)
    if isinstance(obj, dict):
      if isinstance(index, str) and index in obj:
        if self._input_tracker is not None:
          self._input_tracker.note_field_read(obj, index)
        return obj[index]
      if self._input_tracker is not None:
        self._input_tracker.mark_opaque(obj)
      lut = self._char_dict_lut(obj, index, default=None, node=node)
      if lut is not None:
        return lut
      if not obj and id(obj) in self._dict_origins:
        local_dicts.promote_from_static(self, obj, index)
      raise self.error(StaticValueError, "dictionary lookup requires a known string key", node)
    if (rec := record_type(obj)) is not None and rec.cls is not dict:
      raw_getitem = inspect.getattr_static(rec.cls, "__getitem__", None)
      if isinstance(raw_getitem, pytypes.FunctionType):
        return self.call_user(self.lift(raw_getitem), [obj, index], {}, node)
    if isinstance(obj, ListVal):
      if isinstance(index, slice):
        parts = [
          None if p is None else self.static_int(p, "list slice bounds") for p in (index.start, index.stop, index.step)
        ]
        return ListVal(
          list(obj.items[slice(*parts)]),
          loop_depth=self.loop_depth,
          branch_depth=len(self.if_stack),
        )
      return self.tuple_index(tuple(obj.items), index, node)
    if isinstance(obj, VecVal):
      return self.vec_getitem(obj, index, node)
    if isinstance(obj, FixedListVal):
      return self.fixed_list_getitem(obj, index, node)
    if isinstance(obj, tuple):
      return self.tuple_index(obj, index, node)
    if isinstance(obj, RangeVal):
      return self.getitem(self.range_array(obj), index)
    if isinstance(obj, Expr):
      if index == () or index is Ellipsis:
        return obj
      raise self.error(TypeInferenceError, f"a scalar ({describe(obj)}) cannot be indexed", node)
    raise self.error(TypeInferenceError, f"{describe(obj)} is not subscriptable", node)

  def _record_array_index(self, rv: RecordArrayView, index, node=None):
    if not rv._fields:
      raise self.error(UnsupportedError, "indexing a zero-field RecordArray is not supported", node)
    if isinstance(index, tuple):
      items = tuple(self._index_item(x) for x in index)
    else:
      items = (self._index_item(index),)
    n_ell = sum(1 for x in items if x is Ellipsis)
    if n_ell > 1:
      raise self.error(TypeInferenceError, "an index can only have a single ellipsis ('...')", node)
    explicit = sum(
      x.rank if (isinstance(x, ArrayVal) and x.elt.kind == "b") else 1
      for x in items
      if x is not Ellipsis and x is not None and not (isinstance(x, Expr) and x.type.kind == "b")
    )
    if explicit > rv.rank:
      raise self.error(
        StaticValueError,
        f"too many indices for RecordArray: domain is {rv.rank}-dimensional, but {explicit} were indexed",
        node,
      )
    sliced_list = []
    for f in rv._fields:
      sub_rank = max(0, f.rank - rv.rank)
      full_items = (*items, *(slice(None) for _ in range(sub_rank))) if sub_rank > 0 else items
      idx_arg = full_items[0] if (len(full_items) == 1 and not isinstance(full_items[0], tuple)) else full_items
      sliced_list.append(
        self._record_array_index(f, idx_arg, node) if isinstance(f, RecordArrayView) else self.getitem(f, idx_arg)
      )
    sliced = tuple(sliced_list)
    f0 = rv._fields[0]
    sub_rank = f0.rank - rv.rank
    first_rank = sliced[0].rank if isinstance(sliced[0], (ArrayVal, RecordArrayView)) else 0
    new_rank = first_rank - sub_rank
    if new_rank <= 0 and n_ell == 0:
      return Record(rv.cls, rv.names).build(sliced)
    return RecordArrayView(rv.cls, rv.names, sliced, max(0, new_rank), dtype=rv.dtype)

  def _record_array_axis_view(self, rv: RecordArrayView, axis: int, idx, node=None):
    if rv.rank == 1 and axis == 0:
      return self._record_array_index(rv, idx, node)
    items = tuple(idx if k == axis else slice(None) for k in range(rv.rank))
    return self._record_array_index(rv, items, node)

  def _record_array_setitem(self, rv: RecordArrayView, index, value, node=None) -> None:
    rec = record_type(value)
    if rec is None or rec.cls is not rv.cls or rec.names != rv.names:
      raise self.error(
        TypeInferenceError,
        f"cannot assign {describe(value)} to element of RecordArray({rv.cls.__name__})",
        node,
      )
    vals = rec.values(value)
    for f, v in zip(rv._fields, vals, strict=True):
      if isinstance(f, RecordArrayView):
        self._record_array_setitem(f, index, v, node)
      else:
        self.setitem(f, index, v)

  def _struct_index(self, sv: StructuredView, index, node=None):
    if not sv._fields:
      raise self.error(UnsupportedError, "indexing a zero-field structured array is not supported", node)
    if isinstance(index, tuple):
      items = tuple(self._index_item(x) for x in index)
    else:
      items = (self._index_item(index),)
    n_ell = sum(1 for x in items if x is Ellipsis)
    if n_ell > 1:
      raise self.error(TypeInferenceError, "an index can only have a single ellipsis ('...')", node)
    explicit = sum(
      x.rank if (isinstance(x, ArrayVal) and x.elt.kind == "b") else 1
      for x in items
      if x is not Ellipsis and x is not None and not (isinstance(x, Expr) and x.type.kind == "b")
    )
    if explicit > sv.rank:
      raise self.error(
        StaticValueError,
        f"too many indices for structured array: domain is {sv.rank}-dimensional, but {explicit} were indexed",
        node,
      )
    sliced_list = []
    for f in sv._fields:
      sub_rank = max(0, f.rank - sv.rank)
      full_items = (*items, *(slice(None) for _ in range(sub_rank))) if sub_rank > 0 else items
      idx_arg = full_items[0] if (len(full_items) == 1 and not isinstance(full_items[0], tuple)) else full_items
      sliced_list.append(self.getitem(f, idx_arg))
    sliced = tuple(sliced_list)
    sub_rank = sv._fields[0].rank - sv.rank
    first_rank = sliced[0].rank if isinstance(sliced[0], ArrayVal) else 0
    new_rank = first_rank - sub_rank
    if new_rank <= 0 and n_ell == 0:
      return StructuredRow(sv.dtype, sv.names, sliced)
    return StructuredView(sv.dtype, sv.names, sliced, max(0, new_rank))

  def _slice_leading(self, v, start: Expr, stop: Expr):
    if isinstance(v, RaggedArray):
      sub_off = self.getitem(v.offsets, slice(start, iadd(stop, ONE), None))
      base = self.tmp(cast(self.elem(v.offsets, (start,)), I), "rbase")
      end = self.tmp(cast(self.elem(v.offsets, (stop,)), I), "rend")
      rebased = self.binop("sub", sub_off, cast(base, sub_off.elt))
      return RaggedArray(self._slice_leading(v.values, base, end), rebased)
    if isinstance(v, ArrayVal):
      return self.getitem(v, slice(start, stop, None))
    if rec := record_type(v):
      return rec.build(self._slice_leading(x, start, stop) for x in rec.values(v))
    raise self.error(TypeInferenceError, f"cannot slice {describe(v)} along leading axis")

  def _ragged_leading_len(self, v) -> Expr:
    if isinstance(v, RaggedArray):
      return isub(v.offsets.shape[0], ONE)
    if isinstance(v, ArrayVal):
      return v.shape[0]
    if rec := record_type(v):
      vals = rec.values(v)
      return self._ragged_leading_len(vals[0]) if vals else ZERO
    return ZERO

  def _ragged_getitem(self, r: RaggedArray, index, node=None):
    if isinstance(index, tuple):
      if not index or not isinstance(index[0], Expr):
        raise self.error(UnsupportedError, "ragged multi-axis indexing requires a scalar row index", node)
      row = self._ragged_getitem(r, index[0], node)
      return row if len(index) == 1 else self.subscript(row, index[1] if len(index) == 2 else index[1:], node)
    offsets = r.offsets
    if self.options.bounds_check:
      self.check(cmp("ge", offsets.shape[0], ONE), "ValueError", "RaggedArray offsets must have length >= 1")
    n_seg = self.tmp(isub(offsets.shape[0], ONE), "nseg")
    if isinstance(index, slice):
      if index.step is not None and not (isinstance(index.step, Const) and index.step.value == 1):
        raise self.error(UnsupportedError, "RaggedArray slicing only supports step == 1", node)
      s = ZERO if index.start is None else self.as_index(index.start, "slice start")
      e = n_seg if index.stop is None else self.as_index(index.stop, "slice stop")
      s = ops.imax(ZERO, ops.imin(ops.select(cmp("lt", s, ZERO), iadd(s, n_seg), s), n_seg))
      e = ops.imax(s, ops.imin(ops.select(cmp("lt", e, ZERO), iadd(e, n_seg), e), n_seg))
      return self._slice_leading(r, s, e)
    if isinstance(index, (ListVal, tuple)):
      seq = index.items if isinstance(index, ListVal) else index
      if not seq:
        from ..lib import expand_lib, numpy_lib
        from ..ndtypes import Int64

        empty_idx = numpy_lib.zeros(self, Const(0, I), dtype=self.type_val(Int64))
        return expand_lib.ragged_take(self, r, empty_idx)
      index = self.as_array(index, "RaggedArray index")
    if isinstance(index, ArrayVal) and index.rank == 1:
      from ..lib import expand_lib, numpy_lib

      if index.elt.kind == "b":
        if self.options.bounds_check:
          self.check(
            cmp("eq", index.shape[0], n_seg),
            "IndexError",
            "boolean mask length ({0}) does not match RaggedArray length ({1})",
            index.shape[0],
            n_seg,
          )
        kept = numpy_lib.nonzero(self, index)[0]
        return expand_lib.ragged_take(self, r, kept)
      if index.elt.kind in "iu":
        return expand_lib.ragged_take(self, r, index)
    idx = self.normalize_index(self.as_index(index, "RaggedArray index"), n_seg)
    start = self.tmp(cast(self.elem(offsets, (idx,)), I), "rstart")
    stop = self.tmp(cast(self.elem(offsets, (iadd(idx, ONE),)), I), "rstop")
    if self.options.bounds_check:
      total = self._ragged_leading_len(r.values)
      self.check(cmp("ge", start, ZERO), "ValueError", "RaggedArray offset must be non-negative")
      self.check(cmp("le", start, stop), "ValueError", "RaggedArray offsets must be non-decreasing")
      self.check(cmp("le", stop, total), "ValueError", "RaggedArray offset exceeds len(values)")
    return self._slice_leading(r.values, start, stop)

  def _index_item(self, x):
    if isinstance(x, tuple):  # x[(1, 2), ...]: a sequence index is an integer array
      return self.as_array(x)
    if isinstance(x, RangeVal):
      return self.range_array(x)
    return x

  def tuple_index(self, tup: tuple, index, node=None):
    if isinstance(index, slice):
      if self._input_tracker is not None:
        self._input_tracker.mark_opaque(tup)
      parts = [
        None if p is None else self.static_int(p, "tuple slice bounds") for p in (index.start, index.stop, index.step)
      ]
      return tup[slice(*parts)]
    if isinstance(index, ArrayVal) and index.rank == 0:
      index = self.elem(index, ())
    if not isinstance(index, Expr) or index.type.kind not in "iub":
      raise self.error(TypeInferenceError, f"tuple indices must be integers, not {describe(index)}", node)
    if isinstance(index, Const):
      i = int(index.value)
      if not -len(tup) <= i < len(tup):
        raise self.error(StaticValueError, f"tuple index {i} out of range for tuple of length {len(tup)}", node)
      if self._input_tracker is not None and (rec := record_type(tup)) is not None:
        self._input_tracker.note_field_read(tup, rec.names[i if i >= 0 else len(tup) + i])
      return tup[i]
    if self._input_tracker is not None:
      self._input_tracker.mark_opaque(tup)
    # run-time index: possible when all elements have one scalar type
    vts = [self.vtype(x) for x in tup]
    joined = vts[0] if vts else None
    for t in vts[1:]:
      joined = self.join_vtypes(joined, t) if joined is not None else None
    if joined is None or joined[0] != "s":
      return tup[self.static_int(index, "the index of a tuple with elements of different types")]
    i = self.normalize_index(index, Const(len(tup), I))
    out = cast(tup[-1], joined[1])
    for k in range(len(tup) - 2, -1, -1):
      out = ops.select(cmp("eq", i, k), cast(tup[k], joined[1]), out)
    return self.tmp(out, "elt")

  def eval_Attribute(self, node: ast.Attribute):
    obj = self.eval(node.value)
    return self.getattr(obj, self._mangle_private_attr(node.attr), node)

  def getattr(self, obj, name: str, node=None):
    from .. import lib

    if isinstance(obj, local_groups.GroupMap):
      if name in ("items", "keys", "get"):
        return BoundMethod(obj, name)
      raise self.error(UnsupportedError, f"defaultdict.{name} is unsupported", node)
    if isinstance(obj, local_groups.BucketWriter):
      methods = ("add", "update") if obj.groups.factory is set else ("append",)
      if name not in methods:
        raise self.error(UnsupportedError, f"unsupported defaultdict bucket method {name}", node)
      return BoundMethod(obj, name)
    if isinstance(obj, local_sets.LocalSet):
      if name in ("add", "discard", "update"):
        return BoundMethod(obj, name)
      raise self.error(UnsupportedError, f"set.{name} is unsupported in compiled code", node)
    if isinstance(obj, local_dicts.LocalDict):
      if name in ("get", "keys", "values", "items", "pop", "clear"):
        return BoundMethod(obj, name)
      raise self.error(UnsupportedError, f"dict.{name} is unsupported in compiled code", node)
    if isinstance(obj, (np.ufunc, prims.UFunc)) and name == "at":
      uf_name = obj.name if isinstance(obj, prims.UFunc) else obj.__name__
      from ..lib.adverbs import LibFunction
      from ..lib.numpy_lib import ufunc_at

      return LibFunction(
        f"{uf_name}.at",
        lambda el, a, indices, b=None, _op=uf_name, _uf=obj: ufunc_at(el, _op, a, indices, b, ufunc=_uf),
      )
    if isinstance(obj, (ArrayVal, Expr)):
      prop = lib.lookup_property(name)
      if prop is not None:
        return prop(self, obj)
      if lib.lookup_method(obj, name) is not None:
        return BoundMethod(obj, name)
      raise self.error(
        UnsupportedError,
        f"attribute '{name}' of {describe(obj)} is not supported",
        node,
        hint=lib.suggest_attribute(name),
      )
    if isinstance(obj, ComplexArray):
      if name == "real":
        return obj.re
      if name == "imag":
        return obj.im
      if name == "shape":
        return obj.shape
      if name == "ndim":
        return Const(obj.rank, I)
      if name == "size":
        return ops.iprod(obj.shape)
      if name == "dtype":
        return ComplexTypeVal(obj.elt)
      if name == "T":
        return ComplexArray(self.transpose(obj.re), self.transpose(obj.im))
      if name in ("conj", "conjugate", "astype", "reshape", "transpose", "sum", "mean", "copy", "ravel", "flatten"):
        return BoundMethod(obj, name)
      raise self.error(TypeInferenceError, f"complex array has no attribute {name!r}", node)
    if isinstance(obj, ComplexScalar):
      if name == "real":
        return obj.re
      if name == "imag":
        return obj.im
      if name == "dtype":
        return ComplexTypeVal(obj.elt.strong, weak=obj.python_complex)
      if name in ("conj", "conjugate", "astype"):
        return BoundMethod(obj, name)
      raise self.error(TypeInferenceError, f"complex scalar has no attribute {name!r}", node)
    if isinstance(obj, RecordArrayView):
      if name == "shape":
        return obj.shape
      if name == "ndim":
        return Const(obj.rank, I)
      if name == "size":
        return ops.iprod(obj.shape)
      if name == "dtype":
        if obj.dtype is not None:
          return obj.dtype
        raise self.error(
          UnsupportedError,
          "RecordArray.dtype is only statically available when constructed with a NumPy structured dtype",
          node,
        )
      if name == "cls":
        return self.lift(obj.cls)
      if name == "names":
        return obj.names
      if name in obj.names:
        return obj.field(name)
      raise self.error(TypeInferenceError, f"RecordArray({obj.cls.__name__}) has no attribute or field {name!r}", node)
    if isinstance(obj, StructuredView):
      if name == "shape":
        return obj.shape
      if name == "ndim":
        return Const(obj.rank, I)
      if name == "size":
        return ops.iprod(obj.shape)
      if name == "dtype":
        return obj.dtype
      if name in obj.names:
        return obj.field(name)
      raise self.error(TypeInferenceError, f"structured array has no attribute or field {name!r}", node)
    if isinstance(obj, StructuredRow):
      if name in obj.names:
        return obj.field(name)
      raise self.error(TypeInferenceError, f"structured row has no field {name!r}", node)
    if isinstance(obj, RaggedArray):
      if name == "values":
        if self._input_tracker is not None:
          self._input_tracker.note_field_read(obj, "values")
        return obj.values
      if name == "offsets":
        if self._input_tracker is not None:
          self._input_tracker.note_field_read(obj, "offsets")
        return obj.offsets
      if name == "num_segments":
        if self._input_tracker is not None:
          self._input_tracker.note_field_read(obj, "offsets")
        if self.options.bounds_check:
          self.check(cmp("ge", obj.offsets.shape[0], ONE), "ValueError", "RaggedArray offsets must have length >= 1")
        return isub(obj.offsets.shape[0], ONE)
      if name == "lengths":
        if self._input_tracker is not None:
          self._input_tracker.note_field_read(obj, "offsets")
        if self.options.bounds_check:
          self.check(cmp("ge", obj.offsets.shape[0], ONE), "ValueError", "RaggedArray offsets must have length >= 1")
        return self.binop(
          "sub",
          self.getitem(obj.offsets, slice(ONE, None, None)),
          self.getitem(obj.offsets, slice(None, Const(-1, I), None)),
        )
      raise self.error(TypeInferenceError, f"RaggedArray has no attribute {name!r}", node)
    if isinstance(obj, SuperProxy):
      is_cls_target = isinstance(obj.obj, type)
      target_cls = obj.obj if is_cls_target else type(obj.obj)
      mro = target_cls.__mro__
      if obj.cls not in mro:
        raise self.error(TypeInferenceError, f"super({obj.cls.__name__}, {target_cls.__name__}): not a subtype", node)
      start_idx = mro.index(obj.cls) + 1
      for base in mro[start_idx:]:
        if base is object:
          if name == "__init__" and not is_cls_target:
            return SuperInitCall(None, obj.obj, obj.self_var)
          break
        raw_attr = base.__dict__.get(name, _MISSING)
        if raw_attr is _MISSING:
          continue
        if isinstance(raw_attr, property) and raw_attr.fget is not None and not is_cls_target:
          return self.call_user(self.lift(raw_attr.fget), [obj.obj], {}, node)
        if isinstance(raw_attr, staticmethod):
          return self.lift(raw_attr.__func__)
        if isinstance(raw_attr, classmethod):
          return Partial(self.lift(raw_attr.__func__), (target_cls,), {})
        if isinstance(raw_attr, pytypes.FunctionType):
          if is_cls_target:
            return self.lift(raw_attr)
          if name == "__init__":
            return SuperInitCall(raw_attr, obj.obj, obj.self_var)
          return Partial(self.lift(raw_attr), (obj.obj,), {})
        if isinstance(raw_attr, pytypes.MemberDescriptorType) and not is_cls_target:
          rec_obj = record_type(obj.obj)
          if rec_obj is not None and name in rec_obj.names:
            if self._input_tracker is not None:
              self._input_tracker.note_field_read(obj.obj, name)
            return getattr(obj.obj, name)
          raise self.error(TypeInferenceError, f"{target_cls.__name__} has no initialized slot {name!r}", node)
        if not hasattr(raw_attr, "__get__"):
          return self.lift(raw_attr)
      raise self.error(TypeInferenceError, f"'super' object has no supported attribute {name!r}", node)
    if (record := record_type(obj)) and record.cls is not dict and name in record.names:
      if self._input_tracker is not None:
        self._input_tracker.note_field_read(obj, name)
      return getattr(obj, name)
    if record is not None and issubclass(record.cls, tuple) and name == "_replace":
      if self._input_tracker is not None:
        self._input_tracker.mark_opaque(obj)
      return BoundMethod(obj, "_replace")
    if record is not None and record.cls.__module__ == "parakeet.index":
      if (record.cls.__name__ == "SortedIndex" and name in ("get", "range", "items")) or (
        record.cls.__name__ == "FrozenHashTable" and name == "get"
      ):
        if self._input_tracker is not None:
          self._input_tracker.mark_opaque(obj)
        return BoundMethod(obj, name)
    if record is not None and record.cls is not dict:
      raw_attr = inspect.getattr_static(record.cls, name, _MISSING)
      if raw_attr is _MISSING and not name.startswith("__"):
        method_source = getattr(record.cls, "__parakeet_method_source__", None)
        if method_source is not None:
          upstream = inspect.getattr_static(method_source(obj), name, _MISSING)
          if isinstance(upstream, (pytypes.FunctionType, property, staticmethod)):
            raw_attr = upstream
      if isinstance(raw_attr, property) and raw_attr.fget is not None:
        return self.call_user(self.lift(raw_attr.fget), [obj], {}, node)
      if isinstance(raw_attr, staticmethod):
        return self.lift(raw_attr.__func__)
      if isinstance(raw_attr, classmethod):
        return Partial(self.lift(raw_attr.__func__), (record.cls,), {})
      if isinstance(raw_attr, pytypes.FunctionType):
        return Partial(self.lift(raw_attr), (obj,), {})
      if raw_attr is not _MISSING and not hasattr(raw_attr, "__get__"):
        return self.lift(raw_attr)
      if not (name.startswith("__") and name.endswith("__")):
        raw_ga = inspect.getattr_static(record.cls, "__getattr__", _MISSING)
        if isinstance(raw_ga, pytypes.FunctionType):
          if self._input_tracker is not None:
            self._input_tracker.mark_opaque(obj)
          pos = len(self.block)
          res = self.call_user(self.lift(raw_ga), [obj, name], {}, node)
          if res is None and len(self.block) > pos and isinstance(self.block[-1], Check):
            chk = self.block[-1]
            if isinstance(chk.cond, Const) and not chk.cond.value and chk.err.exc == "AttributeError":
              del self.block[pos:]
              raise self.error(TypeInferenceError, chk.err.fmt or f"unsupported record attribute {name!r}", node)
          return res
    if isinstance(obj, dict):
      if name in ("get", "keys", "values", "items"):
        return BoundMethod(obj, name)
      raise self.error(TypeInferenceError, f"unsupported record attribute {name!r}", node)
    if record is not None:
      raise self.error(TypeInferenceError, f"unsupported record attribute {name!r}", node)
    if isinstance(obj, str):
      if name in (
        "startswith",
        "endswith",
        "lower",
        "upper",
        "strip",
        "lstrip",
        "rstrip",
        "replace",
        "split",
        "join",
        "encode",
      ):
        return BoundMethod(obj, name)
      raise self.error(TypeInferenceError, f"str has no supported attribute {name!r}", node)
    if isinstance(obj, (ListVal, VecVal, FixedListVal)):
      if name in ("append", "extend", "pop", "clear"):
        return BoundMethod(obj, name)
      raise self.error(TypeInferenceError, f"{describe(obj)} has no attribute {name!r}", node)
    if isinstance(obj, ComplexTypeVal):
      if name == "itemsize":
        return Const(obj.itemsize, I)
      if name == "type":
        return obj
      if name == "name":
        return obj.name
    if isinstance(obj, (tuple, PyFunc, Closure, BoundMethod, RangeVal, TypeVal)) or obj is None:
      if isinstance(obj, TypeVal):
        if name == "itemsize":
          return Const(obj.type.itemsize, I)
        if name == "type":
          return obj
        if name == "kind":
          return obj.type.kind
        if name == "name":
          return obj.type.name
      raise self.error(TypeInferenceError, f"{describe(obj)} has no attribute '{name}'", node)
    try:
      value = getattr(obj, name)
    except AttributeError:
      raise self.error(CompileError, f"{describe(obj)} has no attribute '{name}'", node) from None
    return self.lift(value)

  # ---- operators ---------------------------------------------------------------

  def eval_BinOp(self, node: ast.BinOp):
    a = self.eval(node.left)
    b = self.eval(node.right)
    if (
      isinstance(node.op, ast.BitOr)
      and isinstance(a, (type, TypeVal, pytypes.UnionType, tuple))
      and isinstance(b, (type, TypeVal, pytypes.UnionType, tuple))
    ):
      if isinstance(a, (type, TypeVal, pytypes.UnionType)) or isinstance(b, (type, TypeVal, pytypes.UnionType)):
        if isinstance(a, (type, pytypes.UnionType)) and isinstance(b, (type, pytypes.UnionType)):
          return a | b
        ta = a if isinstance(a, tuple) else (a,)
        tb = b if isinstance(b, tuple) else (b,)
        return (*ta, *tb)
    if isinstance(node.op, ast.MatMult):
      return self.matmul(a, b, node)
    return self.binop(_BINOPS[type(node.op)], a, b, node)

  @staticmethod
  def _record_dunder(obj, dunder: str) -> pytypes.FunctionType | None:
    """Look up a user-defined Python dunder method on a compile-time record class.

    Synthetic methods generated via `exec` (such as `@dataclass` `__eq__` /
    `__lt__` with `co_filename == '<string>'`) are skipped so they fall
    through to structural record handling rather than failing AST inspection."""
    rec = record_type(obj)
    if rec is None or rec.cls is dict:
      return None
    raw = inspect.getattr_static(rec.cls, dunder, None)
    if not isinstance(raw, pytypes.FunctionType):
      return None
    if raw.__code__.co_filename == "<string>":
      return None
    return raw

  def matmul(self, a, b, node=None):
    fn = self._record_dunder(a, "__matmul__")
    if fn is not None:
      res = self.call_user(self.lift(fn), [a, b], {}, node)
      if res is not NotImplemented:
        return res
    rfn = self._record_dunder(b, "__rmatmul__")
    if rfn is not None:
      res = self.call_user(self.lift(rfn), [b, a], {}, node)
      if res is not NotImplemented:
        return res
    from .. import lib

    return lib.matmul(self, a, b)

  def binop(self, op: str, a, b, node=None):
    if isinstance(a, (ComplexArray, ComplexScalar)) or isinstance(b, (ComplexArray, ComplexScalar)):
      from ..lib import complex_lib

      return complex_lib.complex_binop(self, op, a, b)
    _dunders = {
      "add": ("__add__", "__radd__"),
      "sub": ("__sub__", "__rsub__"),
      "mul": ("__mul__", "__rmul__"),
      "div": ("__truediv__", "__rtruediv__"),
      "floordiv": ("__floordiv__", "__rfloordiv__"),
      "mod": ("__mod__", "__rmod__"),
      "pow": ("__pow__", "__rpow__"),
      "bitand": ("__and__", "__rand__"),
      "bitor": ("__or__", "__ror__"),
      "bitxor": ("__xor__", "__rxor__"),
      "lshift": ("__lshift__", "__rlshift__"),
      "rshift": ("__rshift__", "__rrshift__"),
    }
    pair = _dunders.get(op)
    if pair is not None:
      fwd_name, rev_name = pair
      fn = self._record_dunder(a, fwd_name)
      if fn is not None:
        res = self.call_user(self.lift(fn), [a, b], {}, node)
        if res is not NotImplemented:
          return res
      rfn = self._record_dunder(b, rev_name)
      if rfn is not None:
        res = self.call_user(self.lift(rfn), [b, a], {}, node)
        if res is not NotImplemented:
          return res
    if isinstance(a, str) and isinstance(b, str) and op == "add":
      return a + b
    if op == "mul" and ((isinstance(a, str) and isinstance(b, Expr)) or (isinstance(b, str) and isinstance(a, Expr))):
      s_val, n_val = (a, b) if isinstance(a, str) else (b, a)
      return s_val * self.static_int(n_val, "string repetition count")
    if isinstance(a, tuple) or isinstance(b, tuple):
      if op == "add" and isinstance(a, tuple) and isinstance(b, tuple):
        return a + b
      if op == "mul":
        tup, n = (a, b) if isinstance(a, tuple) else (b, a)
        if isinstance(n, Expr) and not isinstance(tup, Expr):
          return tup * self.static_int(n, "tuple repetition count")
      a = self.as_array(a) if isinstance(a, tuple) else a
      b = self.as_array(b) if isinstance(b, tuple) else b
    return self.apply_ufunc(prims.UFUNCS[op], [a, b], python=True, symbol=_SYMBOL[op])

  def _try_dunder_array(self, v):
    rec = record_type(v)
    if rec is not None and rec.cls is not dict:
      raw = inspect.getattr_static(rec.cls, "__array__", _MISSING)
      if isinstance(raw, pytypes.FunctionType):
        out = self.call_user(self.lift(raw), [v], {}, None)
        if not isinstance(out, (Expr, ArrayVal, RangeVal, tuple)):
          raise self.error(
            TypeInferenceError,
            f"{rec.cls.__name__}.__array__() must return an array or scalar, got {describe(out)}",
          )
        return out
    return None

  def operand(self, v, symbol: str = ""):
    """Scalar expression or array for use in an element-wise operation."""
    if isinstance(v, (Expr, ArrayVal)):
      return v
    if isinstance(v, RangeVal):
      return self.range_array(v)
    if isinstance(v, tuple):
      return self.as_array(v)
    coerced = self._try_dunder_array(v)
    if coerced is not None:
      return self.operand(coerced, symbol)
    what = f"operand of '{symbol}'" if symbol else "operand"
    raise self.error(TypeInferenceError, f"unsupported {what}: {describe(v)}")

  def apply_ufunc(
    self, uf: prims.UFunc, args: list, python: bool = False, symbol: str = "", dtype: ScalarType | None = None
  ):
    if uf.nin == 1 and (method := self._record_dunder(args[0], "__parakeet_unary__")) is not None:
      return self.call_user(PyFunc(method, {}), [args[0], uf], {}, None)
    if any(isinstance(a, (ComplexArray, ComplexScalar)) for a in args):
      from ..lib import complex_lib

      if uf.nin == 2 and uf.name in ("add", "sub", "mul", "div", "pow", "eq", "ne"):
        return complex_lib.complex_binop(self, uf.name, args[0], args[1])
      if uf.nin == 1:
        _c_unary = {
          "abs": complex_lib.complex_abs,
          "neg": lambda el, z: complex_lib.complex_unary(el, "neg", z),
          "exp": complex_lib.complex_exp,
          "log": complex_lib.complex_log,
          "sqrt": complex_lib.complex_sqrt,
          "sin": complex_lib.complex_sin,
          "cos": complex_lib.complex_cos,
          "square": complex_lib.complex_square,
        }
        fn = _c_unary.get(uf.name)
        if fn is not None:
          return fn(self, args[0])
      raise self.error(TypeInferenceError, f"ufunc '{uf.name}' is not supported for complex operands")
    vals = [self.operand(a, symbol or uf.name) for a in args]
    if len(vals) != uf.nin:
      raise self.error(TypeInferenceError, f"{uf.name} takes {uf.nin} argument(s), got {len(vals)}")
    if not any(isinstance(v, ArrayVal) and v.rank > 0 for v in vals):
      # as in NumPy, arithmetic on 0-d arrays yields scalars
      vals = [self.tmp(self.elem(v, ()), "x") if isinstance(v, ArrayVal) else v for v in vals]
    types = tuple(v.elt if isinstance(v, ArrayVal) else v.type for v in vals)
    all_weak = all(t.weak for t in types)
    if dtype is None and python and all_weak and uf.kind == "pow" and types[0].kind != "f" and types[1].kind != "f":
      if isinstance(vals[1], Const):
        if vals[1].value < 0:
          types = (WeakFloat, WeakFloat)
      elif not self.is_nonneg(vals[1]):
        # Runtime Python int exponent whose sign is unknown at compile time:
        # Python evaluates `2 ** -1` as `0.5` (float), so use float64 power
        # rather than returning 0 from integer pow.
        types = (WeakFloat, WeakFloat)
    try:
      ins, out = prims.resolve(uf, types, python)
      if dtype is None and uf.kind == "cmp" and not all_weak and len(vals) == 2:
        # Preserve NumPy 2 exact value-range comparisons when a weak Python int
        # (int64?) is compared against a strong integer whose range may not hold
        # the runtime or out-of-range constant value (e.g. uint8 < -1, uint64 == -1).
        # Keep narrow (st, st) comparisons when the weak operand is an in-range
        # constant so byte-width SIMD codegen stays unchanged.
        t0, t1 = types
        if (t0.weak and t0.kind == "i" and not t1.weak and t1.kind in "iu") or (
          t1.weak and t1.kind == "i" and not t0.weak and t0.kind in "iu"
        ):
          w_idx, s_idx = (0, 1) if t0.weak else (1, 0)
          w_val = vals[w_idx]
          st = types[s_idx]
          ii = np.iinfo(st.dtype)
          in_range_const = (
            isinstance(w_val, Const) and not isinstance(w_val.value, bool) and ii.min <= int(w_val.value) <= ii.max
          )
          if not in_range_const:
            if st.kind == "u" and st.bits == 64:
              ins = (Int64, UInt64) if w_idx == 0 else (UInt64, Int64)
            else:
              ins = (Int64, Int64)
      if dtype is not None and out.strong != dtype:
        ins, out = prims.resolve(uf, (dtype,) * len(types), False)
        for idx_i, (orig_t, target_t) in enumerate(zip(types, ins)):
          if not np.can_cast(orig_t.strong.dtype, target_t.strong.dtype, "same_kind"):
            raise TypeError(
              f"Cannot cast ufunc '{uf.name}' input {idx_i} from dtype('{orig_t.strong.name}') "
              f"to dtype('{target_t.strong.name}') with casting rule 'same_kind'"
            )
    except TypeError as e:
      shown = ", ".join(describe(v) for v in vals)
      raise self.error(
        TypeInferenceError, f"'{symbol or uf.name}' is not supported for operands ({shown}): {e}"
      ) from None
    check_neg_int_pow = (
      uf.kind == "pow"
      and out.kind in "iu"
      and ins[1].kind == "i"
      and not (isinstance(vals[1], Expr) and self.is_nonneg(vals[1]))
    )
    if python and all_weak and uf.kind in ("div", "intdiv") and not any(isinstance(v, ArrayVal) for v in vals):
      vals[1] = self.tmp(vals[1])
      self.check(
                ops.prim("ne", (vals[1], Const(0, vals[1].type)), Bool), "ZeroDivisionError",
                "float division by zero" if out.kind == "f" and uf.kind == "div" else "division by zero",
            )  # fmt: skip
    if not any(isinstance(v, ArrayVal) for v in vals):
      casted = tuple(cast(v, t) for v, t in zip(vals, ins))
      if check_neg_int_pow:
        self.check(
          cmp("ge", casted[1], Const(0, ins[1])),
          "ValueError",
          "Integers to negative integer powers are not allowed.",
        )
      return uf.emit(casted, out)

    def f(*xs):
      casted = tuple(cast(x, t) for x, t in zip(xs, ins))
      if check_neg_int_pow:
        self.check(
          cmp("ge", casted[1], Const(0, ins[1])),
          "ValueError",
          "Integers to negative integer powers are not allowed.",
        )
      return uf.emit(casted, out)

    return self.elementwise(vals, f, out.strong, cost=uf.cost)

  def eval_UnaryOp(self, node: ast.UnaryOp):
    v = self.eval(node.operand)
    if isinstance(node.op, ast.Not):
      return ops.lnot(self.truth(v, node.operand))
    op = _UNARY[type(node.op)]
    if isinstance(v, (ComplexArray, ComplexScalar)):
      from ..lib import complex_lib

      return complex_lib.complex_unary(self, op, v)
    _u_dunder = {"neg": "__neg__", "pos": "__pos__", "bitnot": "__invert__"}.get(op)
    if _u_dunder is not None:
      ufn = self._record_dunder(v, _u_dunder)
      if ufn is not None:
        return self.call_user(self.lift(ufn), [v], {}, node)
    if op == "pos" and isinstance(v, (Expr, ArrayVal)):
      return v
    if isinstance(v, Const) and op == "neg" and v.type.weak and v.type.kind != "b":
      return Const(-v.value, v.type)
    return self.apply_ufunc(prims.UFUNCS[op], [v], python=True, symbol=_SYMBOL[op])

  def truth(self, v, node=None) -> Expr:
    """Python truthiness as a boolean expression."""
    from ..index import SortedIndex

    if isinstance(v, local_sets.LocalSet):
      return cmp("ne", local_sets.length(self, v), ZERO)
    if isinstance(v, local_dicts.LocalDict):
      return cmp("ne", local_dicts.length(self, v), ZERO)
    if isinstance(v, SortedIndex):
      return cmp("ne", v.keys.shape[0], ZERO)
    if isinstance(v, Expr):
      if v.type.kind == "b":
        return v
      return cast(v, WeakBool if v.type.weak else Bool)
    if isinstance(v, ArrayVal):
      if v.rank == 0:
        return cast(self.tmp(self.elem(v, ())), Bool)
      if all(isinstance(d, Const) for d in v.shape) and all(d.value == 1 for d in v.shape):
        return cast(self.tmp(self.elem(v, (ZERO,) * v.rank)), Bool)
      raise self.error(
        TypeInferenceError,
        "the truth value of an array with more than one element is ambiguous",
        node,
        hint="use np.any(...) or np.all(...) (or .any() / .all())",
      )
    if v is None:
      return ops.FALSE
    if isinstance(v, (tuple, str)):
      if isinstance(v, tuple) and self._input_tracker is not None and record_type(v) is not None:
        self._input_tracker.mark_opaque(v)
      return Const(len(v) > 0, WeakBool)
    if isinstance(v, dict) and self._input_tracker is not None:
      self._input_tracker.mark_opaque(v)
    if isinstance(v, Undefined):
      raise self.error(CompileError, f"variable '{v.name}' {v.reason}", node)
    return ops.TRUE

  def eval_BoolOp(self, node: ast.BoolOp):
    is_and = isinstance(node.op, ast.And)
    result = self.eval(node.values[0])
    for sub in node.values[1:]:
      result = self._short_circuit(is_and, result, lambda: self.eval(sub), sub)
    return result

  def _short_circuit(self, is_and: bool, left, eval_right, right_node: ast.expr):
    cond = self.truth(left, right_node)
    if isinstance(cond, Const):
      take_right = bool(cond.value) == is_and
      return eval_right() if take_right else left
    cond = self.tmp(cond, "cond")
    blk: list = []
    skipped: list = []
    before = self.frame.env
    self.frame.env = dict(before)
    with self.in_block(blk):
      right = eval_right()
      end_blk = self.block
    self.frame.env = self.merge_envs(self.frame.env, end_blk, before, skipped, self.block)
    lt, rt = self.vtype(left), self.vtype(right)
    both_bool = lt[0] == "s" and rt[0] == "s" and lt[1].kind == "b" and rt[1].kind == "b"
    if not blk and not skipped and both_bool:
      out_t = WeakBool if (lt[1].weak and rt[1].weak) else Bool
      return ops.prim("and" if is_and else "or", (cond, right), out_t)
    vt = self.join_vtypes(lt, rt)
    if vt is None or vt[0] not in ("s", "a"):
      raise self.error(
        TypeInferenceError,
        f"operands of '{'and' if is_and else 'or'}' have incompatible types: {describe(left)} and {describe(right)}",
        right_node,
      )
    target = self.make_target(vt, left, "bool", self.scope)
    self.assign_target(target, left)
    saved = self.block
    self.block = end_blk
    self.assign_target(target, right)
    self.block = saved
    self.emit(If(cond, blk, skipped) if is_and else If(cond, skipped, blk))
    return target

  def eval_IfExp(self, node: ast.IfExp):
    cond = self.truth(self.eval(node.test), node.test)
    if isinstance(cond, Const):
      return self.eval(node.body if cond.value else node.orelse)
    cond = self.tmp(cond, "cond")
    a_blk: list = []
    b_blk: list = []
    base_env = self.frame.env
    self.frame.env = dict(base_env)
    with self.in_block(a_blk):
      a = self.eval(node.body)
      a_end = self.block
    a_env = self.frame.env
    self.frame.env = dict(base_env)
    with self.in_block(b_blk):
      b = self.eval(node.orelse)
      b_end = self.block
    self.frame.env = self.merge_envs(a_env, a_end, self.frame.env, b_end, self.block)
    ta, tb = self.vtype(a), self.vtype(b)
    if not a_blk and not b_blk and ta[0] == "s" and tb[0] == "s":
      t = join(ta[1], tb[1])
      return ops.select(cond, cast(a, t), cast(b, t))
    if self.static_equal(a, b):
      if a_blk or b_blk:
        self.emit(If(cond, a_blk, b_blk))
      return a
    merged = self.merge_values("ifexp", a, a_end, b, b_end)
    if isinstance(merged, Undefined):
      raise self.error(
        TypeInferenceError,
        f"both branches of a conditional expression must have compatible types, got {describe(a)} and {describe(b)}",
        node,
      )
    self.emit(If(cond, a_blk, b_blk))
    return merged

  def eval_Compare(self, node: ast.Compare):
    left = self.eval(node.left)
    return self._compare_part(node, 0, left)

  def _compare_part(self, node: ast.Compare, k: int, left):
    # A self-recursive local function retains the elaborator until cyclic GC.
    right_node = node.comparators[k]
    right = self.eval(right_node)
    if k + 1 == len(node.ops):
      return self.compare(node.ops[k], left, right, node)
    right = self.bindable(right, "cmp")
    condition = self.compare(node.ops[k], left, right, node)
    return self._short_circuit(True, condition, lambda: self._compare_part(node, k + 1, right), right_node)

  def logical_and(self, a, b):
    if isinstance(a, Expr) and isinstance(b, Expr):
      ta, tb = self.truth(a), self.truth(b)
      return ops.prim("and", (ta, tb), WeakBool if (ta.type.weak and tb.type.weak) else Bool)
    return self.apply_ufunc(prims.UFUNCS["logical_and"], [a, b])

  @staticmethod
  def _is_byte_value(v) -> bool:
    """True when `v` is a `uint8` scalar expression or `uint8` array."""
    return (isinstance(v, Expr) and v.type.name == "uint8") or (isinstance(v, ArrayVal) and v.elt.name == "uint8")

  def _char_dict_lut(self, mapping: dict, index, default=None, node=None):
    """Lower a constant single-ASCII-char dict lookup `d[ch]` / `d.get(ch, default)`
    over a `uint8` scalar or array to a static 256-entry L1-resident lookup table."""
    if not mapping or not self._is_byte_value(index):
      return None
    if not all(isinstance(k, str) and len(k) == 1 and ord(k) < 128 for k in mapping):
      return None
    pairs: list[tuple[int, int | float | bool]] = []
    has_float = False
    all_bool = True
    for k, raw_v in mapping.items():
      v = self.require_static(raw_v, "character lookup table value")
      if isinstance(v, (bool, np.bool_)):
        pairs.append((ord(k), bool(v)))
      elif isinstance(v, (float, np.floating)):
        has_float = True
        all_bool = False
        pairs.append((ord(k), float(v)))
      elif isinstance(v, (int, np.integer)):
        all_bool = False
        pairs.append((ord(k), int(v)))
      else:
        return None
    if default is None:
      fill: int | float | bool = False if all_bool else (0.0 if has_float else 0)
    else:
      dv = self.require_static(default, "character lookup table default")
      if isinstance(dv, (bool, np.bool_)):
        fill = bool(dv)
      elif isinstance(dv, (float, np.floating)):
        has_float = True
        all_bool = False
        fill = float(dv)
      elif isinstance(dv, (int, np.integer)):
        all_bool = False
        fill = int(dv)
      else:
        return None
    if all_bool:
      dt = np.dtype(np.bool_)
    elif has_float:
      dt = np.dtype(np.float64)
    else:
      all_ints = [int(fill), *(int(v) for _, v in pairs)]
      dt = np.dtype(np.uint8) if min(all_ints) >= 0 and max(all_ints) <= 255 else np.dtype(np.int64)
    lut = np.full(256, fill, dtype=dt)
    for byte_val, val in pairs:
      lut[byte_val] = val
    lut.flags.writeable = False
    cache_key = (dt.name, fill, tuple(sorted(pairs)))
    lut_arr = self.implicit_value(("char_lut", cache_key), lambda a=lut: a, lut)
    return self.getitem(lut_arr, index)

  def compare(self, op: ast.cmpop, a, b, node=None):
    if isinstance(op, (ast.Is, ast.IsNot)):
      same = self._identical(a, b)
      return Const(same if isinstance(op, ast.Is) else not same, WeakBool)
    if isinstance(op, (ast.In, ast.NotIn)):
      from .. import lib

      res = cast(self.truth(lib.contains(self, b, a)), WeakBool)
      return res if isinstance(op, ast.In) else ops.lnot(res)
    name = _CMPOPS[type(op)]
    if isinstance(a, (ComplexArray, ComplexScalar)) or isinstance(b, (ComplexArray, ComplexScalar)):
      if name in ("eq", "ne"):
        from ..lib import complex_lib

        return complex_lib.complex_binop(self, name, a, b)
      raise self.error(TypeInferenceError, "ordering comparisons are not supported for complex numbers", node)
    _cmp_dunders = {
      "lt": ("__lt__", "__gt__"),
      "le": ("__le__", "__ge__"),
      "gt": ("__gt__", "__lt__"),
      "ge": ("__ge__", "__le__"),
      "eq": ("__eq__", "__eq__"),
      "ne": ("__ne__", "__ne__"),
    }
    cpair = _cmp_dunders.get(name)
    if cpair is not None:
      cfn = self._record_dunder(a, cpair[0])
      if cfn is not None:
        res = self.call_user(self.lift(cfn), [a, b], {}, node)
        if res is not NotImplemented:
          return res
      rcfn = self._record_dunder(b, cpair[1])
      if rcfn is not None:
        res = self.call_user(self.lift(rcfn), [b, a], {}, node)
        if res is not NotImplemented:
          return res
    # Single-character ASCII string literal compared against uint8 byte scalar or array
    if name in ("eq", "ne", "lt", "le", "gt", "ge"):
      if isinstance(a, str) and len(a) == 1 and ord(a) < 128 and self._is_byte_value(b):
        a = Const(ord(a), ScalarType("uint8"))
      elif isinstance(b, str) and len(b) == 1 and ord(b) < 128 and self._is_byte_value(a):
        b = Const(ord(b), ScalarType("uint8"))
    if (a is None or b is None or isinstance(a, (str, TypeVal)) or isinstance(b, (str, TypeVal))) and name in (
      "eq",
      "ne",
    ):
      eq = self.static_equal(a, b)
      return Const(eq if name == "eq" else not eq, WeakBool)
    if isinstance(a, tuple) and isinstance(b, tuple):
      if name in ("eq", "ne"):
        if len(a) != len(b):
          return Const(name == "ne", WeakBool)
        acc: Expr = ops.TRUE
        for x, y in zip(a, b):
          acc = ops.land(acc, self.truth(self.compare(ast.Eq(), x, y, node)))
        return acc if name == "eq" else ops.lnot(acc)
      raise self.error(UnsupportedError, "ordering comparisons between tuples are not supported", node)
    if (ra := record_type(a)) is not None and (rb := record_type(b)) is not None and name in ("eq", "ne"):
      if self._input_tracker is not None:
        self._input_tracker.mark_opaque(a)
        self._input_tracker.mark_opaque(b)
      if ra != rb:
        return Const(name == "ne", WeakBool)
      acc = ops.TRUE
      for x, y in zip(ra.values(a), rb.values(b)):
        acc = ops.land(acc, self.truth(self.compare(ast.Eq(), x, y, node)))
      return acc if name == "eq" else ops.lnot(acc)
    return self.apply_ufunc(prims.UFUNCS[name], [a, b], python=True, symbol=_SYMBOL[name])

  @staticmethod
  def _identical(a, b) -> bool:
    if a is b:
      return True
    if isinstance(a, TypeVal) and isinstance(b, TypeVal):
      return a.type is b.type
    if isinstance(a, Const) and isinstance(b, Const) and a.type.kind == "b" and b.type.kind == "b":
      return a.value == b.value
    return False

  # ---- calls, lambdas, comprehensions ---------------------------------------------

  def eval_Call(self, node: ast.Call):
    if isinstance(node.func, ast.Attribute) and node.func.attr in ("keys", "values", "items"):
      from ..index import SortedIndex

      recv = self.eval(node.func.value)
      if isinstance(recv, SortedIndex):
        if node.args or node.keywords:
          raise self.error(TypeInferenceError, f"SortedIndex.{node.func.attr}() takes no arguments", node)
        if node.func.attr == "keys":
          return recv.keys
        if node.func.attr == "values":
          return recv.values
        return ZipVal((recv.keys, recv.values), ops.FALSE)
      fn = self.getattr(recv, node.func.attr, node.func)
    else:
      fn = self.eval(node.func)
    # Keyed generator scatter: par.scatter_add(n, ((idx, val) for ... [if ...]))
    if (
      len(node.args) == 2
      and not node.keywords
      and isinstance(node.args[1], (ast.GeneratorExp, ast.ListComp))
      and not isinstance(node.args[0], ast.Starred)
    ):
      from ..lib.adverbs import _scatter_add_entry, _scatter_reduce_entry

      if getattr(fn, "impl", None) in (_scatter_add_entry, _scatter_reduce_entry):
        return self._scatter_from_genexp(node.args[0], node.args[1], node)
    args: list = []
    for a in node.args:
      if isinstance(a, ast.Starred):
        args.extend(self.unpack_star(self.eval(a.value), a))
      else:
        args.append(self.eval(a))
    kwargs = {}
    for kw in node.keywords:
      if kw.arg is None:
        mapping = self.eval(kw.value)
        if not isinstance(mapping, dict):
          raise self.error(
            TypeInferenceError, f"'**' argument unpacking requires a compile-time dict, got {describe(mapping)}", node
          )
        if self._input_tracker is not None:
          self._input_tracker.mark_opaque(mapping)
        for mk, mv in mapping.items():
          if mk in kwargs:
            raise self.error(TypeInferenceError, f"got multiple values for keyword argument {mk!r}", node)
          kwargs[mk] = mv
      else:
        if kw.arg in kwargs:
          raise self.error(TypeInferenceError, f"got multiple values for keyword argument {kw.arg!r}", node)
        kwargs[kw.arg] = self.eval(kw.value)
    return self.call(fn, args, kwargs, node)

  def _direct_1d_range_slice(self, expr_n: ast.AST, target: ast.AST, source, n_len: Expr) -> ArrayVal | None:
    """When iterating `for i in range(n)` (start=0, step=1), turn a direct
    1-D subscript `arr[i]` into `arr` (or `arr[:n]` with one hoisted
    bounds check) so the resulting `IndexScatter` has no per-element bounds
    checks and fuses cleanly with sibling scatters."""
    if (
      not isinstance(target, ast.Name)
      or not isinstance(source, RangeVal)
      or not (isinstance(source.start, Const) and source.start.value == 0)
      or not (isinstance(source.step, Const) and source.step.value == 1)
    ):
      return None
    if (
      isinstance(expr_n, ast.Subscript)
      and isinstance(expr_n.value, ast.Name)
      and isinstance(expr_n.slice, ast.Name)
      and expr_n.slice.id == target.id
    ):
      arr = self.frame.env.get(expr_n.value.id, _MISSING)
      if isinstance(arr, ArrayVal) and arr.rank == 1:
        same_stop = (
          isinstance(arr.shape[0], Var) and isinstance(source.stop, Var) and arr.shape[0].uid == source.stop.uid
        ) or (
          isinstance(arr.shape[0], Const) and isinstance(source.stop, Const) and arr.shape[0].value == source.stop.value
        )
        same_n = (isinstance(arr.shape[0], Var) and isinstance(n_len, Var) and arr.shape[0].uid == n_len.uid) or (
          isinstance(arr.shape[0], Const) and isinstance(n_len, Const) and arr.shape[0].value == n_len.value
        )
        if same_stop or same_n:
          return arr
        self.check(
          ops.cmp("le", n_len, arr.shape[0]),
          "IndexError",
          "index {0} is out of bounds for axis 0 with size {1}",
          n_len,
          arr.shape[0],
        )
        return self._slice_leading(arr, ZERO, n_len)
    return None

  def _scatter_from_genexp(self, n_node: ast.expr, gen_node: ast.GeneratorExp | ast.ListComp, call_node: ast.Call):
    """Lower `par.scatter_add(n, ((key, val) for target in iter [if ...]))`
    directly to a single guarded `IndexScatter` with zero intermediate arrays."""
    from ..lib.adverbs import _scatter_add_impl
    from ..ndtypes import Bool

    if len(gen_node.generators) != 1:
      raise self.error(UnsupportedError, "scatter_add() generator supports a single for-clause", gen_node)
    gen = gen_node.generators[0]
    if gen.is_async:
      raise self.error(UnsupportedError, "async generators are not supported", gen_node)
    if not isinstance(gen_node.elt, ast.Tuple) or len(gen_node.elt.elts) != 2:
      raise self.error(
        TypeInferenceError,
        "scatter_add(n, gen) expects a generator of (index, value) pairs",
        gen_node.elt,
      )
    key_node, val_node = gen_node.elt.elts
    n_val = self.eval(n_node)
    source = self.eval(gen.iter)
    fr = self.frame

    def _bind_eval(target_val, expr_node):
      saved = dict(fr.env)
      try:
        self.assign(gen.target, target_val)
        return self.eval(expr_node)
      finally:
        fr.env.clear()
        fr.env.update(saved)

    if isinstance(source, tuple):
      from .. import lib

      ks, vs = [], []
      for item in source:
        if gen.ifs:
          if not self._static_filter(gen, item, lambda fn: lambda it: _bind_eval(it, fn)):
            continue
        ks.append(_bind_eval(item, key_node))
        vs.append(_bind_eval(item, val_node))
      if not ks:
        from ..ndtypes import Float64

        size = cast(self.as_scalar(n_val, "n"), I)
        self.check(ops.cmp("ge", size, ZERO), "ValueError", "scatter_add() length must not be negative")
        return self.alloc_array(Float64, (size,), zero=True, label="scatter")
      return _scatter_add_impl(self, n_val, lib.array_literal(self, ks), lib.array_literal(self, vs))

    end_checks: list = []
    length, getter = self.iter_source(source, gen.iter, end_checks)
    n_len = self.tmp(length, "n")

    # Trial-probe element types for key, value, and optional filter predicates
    probe_i = Var("i", I)
    self.nonneg.add(probe_i.uid)
    self.upper[probe_i.uid] = n_len
    saved_env = dict(fr.env)
    self.loop_depth += 1
    try:
      with self.trial():
        item_p = getter(probe_i)
        self.assign(gen.target, item_p)
        kp = self.as_scalar(self.eval(key_node), "index")
        if kp.type.kind not in "iu":
          raise self.error(TypeInferenceError, f"scatter_add() index must be integer, got {kp.type}", key_node)
        vp = self.as_scalar(self.eval(val_node), "value")
        val_elt = vp.type.strong
        for cond in gen.ifs:
          self.truth(self.eval(cond), cond)
    finally:
      fr.env.clear()
      fr.env.update(saved_env)
      self.loop_depth -= 1

    idx_direct = self._direct_1d_range_slice(key_node, gen.target, source, n_len)
    val_direct = self._direct_1d_range_slice(val_node, gen.target, source, n_len)
    where_direct = self._direct_1d_range_slice(gen.ifs[0], gen.target, source, n_len) if len(gen.ifs) == 1 else None
    if where_direct is not None and where_direct.elt.kind != "b":
      where_direct = self.cast_array(where_direct, Bool)

    ctx = self.capture()

    def _eval_key(coord):
      with self.restored(ctx):
        self.assign(gen.target, getter(coord[0]))
        return cast(self.as_scalar(self.eval(key_node), "index"), I)

    def _eval_val(coord):
      with self.restored(ctx):
        self.assign(gen.target, getter(coord[0]))
        return cast(self.as_scalar(self.eval(val_node), "value"), val_elt)

    idx_arr = idx_direct if idx_direct is not None else self.delayed(I, (n_len,), _eval_key, cost=2)
    val_arr = val_direct if val_direct is not None else self.delayed(val_elt, (n_len,), _eval_val, cost=2)
    where_arr = where_direct
    if gen.ifs and where_arr is None:

      def _eval_cond(coord):
        with self.restored(ctx):
          self.assign(gen.target, getter(coord[0]))
          acc: Expr = ops.TRUE
          for cond in gen.ifs:
            acc = ops.land(acc, self.truth(self.eval(cond), cond))
          return acc

      where_arr = self.delayed(Bool, (n_len,), _eval_cond, cost=2)

    out = _scatter_add_impl(self, n_val, idx_arr, val_arr, where=where_arr, ignore_oob=False)
    if end_checks:
      self.block.extend(end_checks)
    return out

  def _try_invert_scatter_comp(self, node, elt: ast.expr, b_name: str, stop_expr: Expr):
    """Invert pull-style histogram comprehensions into O(N) `IndexScatter`:
    - `[np.sum(vals[idx == b]) for b in range(n)]` (and `.sum()`, `& mask`, `np.where(..., 0)`, counts)
    - `[sum(vals[i] for i in range(N) if idx[i] == b) for b in range(n)]` (and `zip`, extra `if`s)."""
    import numpy as _np

    from ..lib.adverbs import _scatter_add_impl
    from ..ndtypes import Bool, Int64

    def _has_name(tree: ast.AST, name: str) -> bool:
      return any(isinstance(sub, ast.Name) and sub.id == name for sub in ast.walk(tree))

    def _flatten_conj(expr: ast.expr, allow_bitand: bool) -> list[ast.expr]:
      if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And):
        out: list[ast.expr] = []
        for v in expr.values:
          out.extend(_flatten_conj(v, allow_bitand))
        return out
      if allow_bitand and isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitAnd):
        return _flatten_conj(expr.left, True) + _flatten_conj(expr.right, True)
      return [expr]

    def _extract_bin_eq(conds: list[ast.expr], allow_bitand: bool) -> tuple[ast.expr, list[ast.expr]] | None:
      flat: list[ast.expr] = []
      for c in conds:
        flat.extend(_flatten_conj(c, allow_bitand))
      key_expr: ast.expr | None = None
      extras: list[ast.expr] = []
      for term in flat:
        if (
          isinstance(term, ast.Compare)
          and len(term.ops) == 1
          and isinstance(term.ops[0], ast.Eq)
          and len(term.comparators) == 1
        ):
          left, right = term.left, term.comparators[0]
          if isinstance(left, ast.Name) and left.id == b_name and not _has_name(right, b_name):
            if key_expr is not None:
              return None
            key_expr = right
            continue
          if isinstance(right, ast.Name) and right.id == b_name and not _has_name(left, b_name):
            if key_expr is not None:
              return None
            key_expr = left
            continue
        if _has_name(term, b_name):
          return None
        extras.append(term)
      if key_expr is None:
        return None
      return key_expr, extras

    def _is_zero_literal(expr: ast.expr) -> bool:
      if isinstance(expr, ast.Constant) and isinstance(expr.value, (int, float)) and not isinstance(expr.value, bool):
        return expr.value == 0
      if (
        isinstance(expr, ast.Call)
        and len(expr.args) == 1
        and not expr.keywords
        and isinstance(expr.args[0], ast.Constant)
        and isinstance(expr.args[0].value, (int, float))
        and expr.args[0].value == 0
      ):
        return True
      return False

    # 1. Check `elt` is a sum(...) / np.sum(...) / X.sum() call
    if not isinstance(elt, ast.Call):
      return None
    if elt.keywords:
      # Only allow axis=None
      if not all(
        kw.arg == "axis" and isinstance(kw.value, ast.Constant) and kw.value.value is None for kw in elt.keywords
      ):
        return None
    sum_arg: ast.expr | None = None
    if isinstance(elt.func, ast.Attribute) and elt.func.attr == "sum" and len(elt.args) == 0:
      # Could be `arr.sum()` OR `np.sum`? `np.sum` would have 1 arg, so 0 args means method `.sum()`.
      sum_arg = elt.func.value
    elif len(elt.args) == 1 and not isinstance(elt.args[0], ast.Starred):
      try:
        with self.trial():
          fn_val = self.eval(elt.func)
      except Exception:  # noqa: BLE001
        return None
      from ..lib import numpy_lib

      np_sum = getattr(numpy_lib, "sum_", None)
      if (
        fn_val is builtins.sum
        or fn_val is _np.sum
        or (
          np_sum is not None
          and (fn_val is np_sum or getattr(fn_val, "impl", None) is getattr(np_sum, "impl", object()))
        )
      ):
        sum_arg = elt.args[0]
    if sum_arg is None:
      return None

    # 2. Case B2: `[sum(val_expr for target in iter if ... and key == b) for b in range(n)]`
    if isinstance(sum_arg, (ast.GeneratorExp, ast.ListComp)):
      if len(sum_arg.generators) != 1:
        return None
      g2 = sum_arg.generators[0]
      if g2.is_async or not g2.ifs:
        return None
      if _has_name(g2.iter, b_name) or _has_name(sum_arg.elt, b_name) or _has_name(g2.target, b_name):
        return None
      extracted = _extract_bin_eq(g2.ifs, allow_bitand=False)
      if extracted is None:
        return None
      key_ast, extra_ifs = extracted
      fr = self.frame
      saved_env = dict(fr.env)
      self.loop_depth += 1
      try:
        with self.trial() as tblk:
          src_p = self.eval(g2.iter)
          if isinstance(src_p, tuple):
            return None
          len_p, get_p = self.iter_source(src_p, g2.iter, [])
          probe_i = Var("i", I)
          self.nonneg.add(probe_i.uid)
          self.upper[probe_i.uid] = len_p
          self.assign(g2.target, get_p(probe_i))
          kp = self.as_scalar(self.eval(key_ast), "index")
          if kp.type.kind not in "iu":
            return None
          vp = self.as_scalar(self.eval(sum_arg.elt), "value")
          if vp.type.kind not in "iufb":
            return None
          val_elt = Int64 if vp.type.kind == "b" else vp.type.strong
          for cond in extra_ifs:
            self.truth(self.eval(cond), cond)
          for st_ir in walk_stmts(tblk):
            if isinstance(st_ir, (Store, IndexScatter)):
              return None
      except Exception:  # noqa: BLE001
        return None
      finally:
        fr.env.clear()
        fr.env.update(saved_env)
        self.loop_depth -= 1

      # Commit: invert to O(N) guarded IndexScatter!
      n_bins = self.tmp(ops.imax(stop_expr, ZERO), "nbins")
      end_checks: list = []
      src2 = self.eval(g2.iter)
      length2, getter2 = self.iter_source(src2, g2.iter, end_checks)
      n_len = self.tmp(length2, "n")
      idx_direct = self._direct_1d_range_slice(key_ast, g2.target, src2, n_len)
      val_direct = self._direct_1d_range_slice(sum_arg.elt, g2.target, src2, n_len)
      where_direct = self._direct_1d_range_slice(extra_ifs[0], g2.target, src2, n_len) if len(extra_ifs) == 1 else None
      if where_direct is not None and where_direct.elt.kind != "b":
        where_direct = self.cast_array(where_direct, Bool)
      ctx = self.capture()

      def _eval_key2(coord):
        with self.restored(ctx):
          self.assign(g2.target, getter2(coord[0]))
          return cast(self.as_scalar(self.eval(key_ast), "index"), I)

      def _eval_val2(coord):
        with self.restored(ctx):
          self.assign(g2.target, getter2(coord[0]))
          return cast(self.as_scalar(self.eval(sum_arg.elt), "value"), val_elt)

      idx_arr = idx_direct if idx_direct is not None else self.delayed(I, (n_len,), _eval_key2, cost=2)
      val_arr = val_direct if val_direct is not None else self.delayed(val_elt, (n_len,), _eval_val2, cost=2)
      where_arr = where_direct
      if extra_ifs and where_arr is None:

        def _eval_cond2(coord):
          with self.restored(ctx):
            self.assign(g2.target, getter2(coord[0]))
            acc: Expr = ops.TRUE
            for cond in extra_ifs:
              acc = ops.land(acc, self.truth(self.eval(cond), cond))
            return acc

        where_arr = self.delayed(Bool, (n_len,), _eval_cond2, cost=2)

      out = _scatter_add_impl(self, n_bins, idx_arr, val_arr, where=where_arr, ignore_oob=True, out_elt=val_elt)
      if end_checks:
        self.block.extend(end_checks)
      return out

    # 3. Case B1: NumPy masked sum `[np.sum(vals[idx == b]) for b in range(n)]`,
    #    `[np.sum(np.where(idx == b, vals, 0)) for b in range(n)]`, or counts `[np.sum(idx == b) for b in range(n)]`
    val_ast: ast.expr | None = None
    cond_ast: ast.expr | None = None
    if isinstance(sum_arg, ast.Subscript) and not _has_name(sum_arg.value, b_name):
      val_ast = sum_arg.value
      cond_ast = sum_arg.slice
    elif isinstance(sum_arg, ast.Call) and len(sum_arg.args) == 3 and not sum_arg.keywords:
      try:
        with self.trial():
          wfn = self.eval(sum_arg.func)
      except Exception:  # noqa: BLE001
        wfn = None
      from ..lib import numpy_lib

      if (
        (wfn is _np.where or wfn is numpy_lib.where)
        and _is_zero_literal(sum_arg.args[2])
        and not _has_name(sum_arg.args[1], b_name)
      ):
        cond_ast = sum_arg.args[0]
        val_ast = sum_arg.args[1]
    if cond_ast is None:
      cond_ast = sum_arg

    extracted = _extract_bin_eq([cond_ast], allow_bitand=True)
    if extracted is None:
      return None
    idx_ast, extra_masks = extracted

    # Trial-probe arrays to confirm 1-D integer keys and compatible 1-D values/masks
    try:
      with self.trial() as tblk:
        idx_p = self.eval(idx_ast)
        if not isinstance(idx_p, ArrayVal) or idx_p.rank != 1 or idx_p.elt.kind not in "iu":
          return None
        val_p = self.eval(val_ast) if val_ast is not None else None
        if val_p is not None:
          if isinstance(val_p, ArrayVal):
            if val_p.rank != 1:
              return None
          elif not isinstance(val_p, Expr) and type(val_p) not in (int, float, bool):
            return None
        for em in extra_masks:
          mp = self.eval(em)
          if not isinstance(mp, ArrayVal) or mp.rank != 1:
            return None
        for st_ir in walk_stmts(tblk):
          if isinstance(st_ir, (Store, IndexScatter)):
            return None
    except Exception:  # noqa: BLE001
      return None

    # Commit: invert pull comprehension to O(N) guarded IndexScatter!
    n_bins = self.tmp(ops.imax(stop_expr, ZERO), "nbins")
    idx_arr = self.eval(idx_ast)
    val_arr: ArrayVal | None = None
    out_elt = Int64
    if val_ast is not None:
      v = self.eval(val_ast)
      if isinstance(v, ArrayVal):
        val_arr = v
        out_elt = Int64 if v.elt.kind == "b" else v.elt.strong
      else:
        vs = self.as_scalar(v, "value")
        out_elt = Int64 if vs.type.kind == "b" else vs.type.strong
        val_arr = self.delayed(out_elt, idx_arr.shape, lambda _: cast(vs, out_elt), cost=0)
    where_arr: ArrayVal | None = None
    if extra_masks:
      from ..prims import UFUNCS as _UF

      cur = self.eval(extra_masks[0])
      if cur.elt.kind != "b":
        cur = self.cast_array(cur, Bool)
      for em in extra_masks[1:]:
        nxt = self.eval(em)
        if nxt.elt.kind != "b":
          nxt = self.cast_array(nxt, Bool)
        cur = self.apply_ufunc(_UF["logical_and"], [cur, nxt])
      where_arr = cur
    return _scatter_add_impl(self, n_bins, idx_arr, val_arr, where=where_arr, ignore_oob=True, out_elt=out_elt)

  def eval_Lambda(self, node: ast.Lambda):
    return self.make_closure(node, "<lambda>")

  def _has_ragged_source(self, src) -> bool:
    if isinstance(src, RaggedArray):
      return True
    if isinstance(src, EnumerateVal):
      return self._has_ragged_source(src.item)
    if isinstance(src, ZipVal):
      return any(self._has_ragged_source(x) for x in src.items)
    return False

  def _ragged_comprehension(self, length: Expr, getter, body, node) -> RaggedArray:
    """Lower a 1D variable-length comprehension over ragged inputs to two-pass `IndexExpand`."""
    from ..lib.expand_lib import _check_pure
    from ..syntax.ir import IndexExpand

    n = self.tmp(length, "n")
    idx = Var("i", I)
    self.nonneg.add(idx.uid)
    self.upper[idx.uid] = n

    count_scope = self.new_scope("comp_rag_cnt")
    count_blk: list = []
    with self.in_block(count_blk, count_scope, loop=True, par=self.can_parallel((n,))):
      seg = self.as_array(body(getter(idx)))
      if seg.rank != 1:
        raise self.error(
          UnsupportedError, f"ragged comprehension body must yield a 1-D array, got {describe(seg)}", node
        )
      count_expr = self.tmp(seg.shape[0], "cnt")
      elt = seg.elt.strong
    _check_pure(self, count_blk, "ragged comprehension")

    emit_k = Var("k", I)
    self.nonneg.add(emit_k.uid)
    emit_scope = self.new_scope("comp_rag_emit")
    emit_blk: list = []
    with self.in_block(emit_blk, emit_scope, loop=True, par=self.can_parallel((n,))):
      seg2 = self.as_array(body(getter(idx)))
      val = self.tmp(cast(self.elem(seg2, (emit_k,)), elt), "val")
    _check_pure(self, emit_blk, "ragged comprehension")

    offsets_buf = Var("rc_off", BufType(I))
    out_buf = Var("rc_val", BufType(elt))
    total_var = Var("rc_tot", I)
    self.nonneg.add(total_var.uid)
    self.scope.owned.extend((offsets_buf, out_buf))

    self.emit(
      IndexExpand(
        n,
        idx,
        count_blk,
        count_expr,
        emit_k,
        emit_blk,
        [(out_buf, val)],
        offsets_buf,
        total_var,
        count_scope,
        emit_scope,
        self.can_parallel((n,)),
        self.loc(node),
      )
    )
    offsets_arr = ArrayVal(
      I,
      (self.tmp(iadd(n, ONE), "n1"),),
      buf=offsets_buf,
      offset=ZERO,
      strides=(ONE,),
      roots=frozenset({Root(self.scope, "rc_off")}),
      contig=True,
    )
    offsets_arr.inj = True
    out_arr = ArrayVal(
      elt,
      (total_var,),
      buf=out_buf,
      offset=ZERO,
      strides=(ONE,),
      roots=frozenset({Root(self.scope, out_buf.name)}),
      contig=True,
    )
    out_arr.inj = True
    return RaggedArray(out_arr, offsets_arr)

  def _expand_comprehension(self, node, elt: ast.expr):
    """Lower a 2-clause dependent or filtered comprehension to parallel two-pass prefix-sum expansion."""
    from .. import lib
    from ..lib.expand_lib import _check_pure, _flatten_scalars
    from ..lib.numpy_lib import cumsum as _np_cumsum

    if getattr(self, "_ssa_ad_ctx", None) is not None:
      raise self.error(
        UnsupportedError,
        "differentiating through filtered or dependent multi-clause comprehensions is not yet supported",
        node,
      )

    gen0, gen1 = node.generators
    if gen0.is_async or gen1.is_async:
      raise self.error(UnsupportedError, "async comprehensions are not supported", node)
    if any(isinstance(n, ast.NamedExpr) for n in ast.walk(node)):
      raise self.error(UnsupportedError, "assignments inside multi-clause comprehensions are unsupported", node)
    fr = self.frame

    def bind_target(target, item, fn):
      saved = dict(fr.env)
      try:
        self.assign(target, item)
        return fn()
      finally:
        fr.env.clear()
        fr.env.update(saved)

    end_checks = []
    source0 = self.eval(gen0.iter)
    n0, get0 = self.iter_source(source0, gen0.iter, end_checks)
    if gen0.ifs:

      def keep0():
        acc: Expr = ops.TRUE
        for cond in gen0.ifs:
          acc = ops.land(acc, self.truth(self.eval(cond), cond))
        return acc

      flags0 = lib.build_map(self, (n0,), lambda idx: bind_target(gen0.target, get0(idx[0]), keep0))
      picks0 = self.nonzero1d(flags0)
      n0 = picks0.shape[0]
      orig_get0 = get0
      get0 = lambda k, _p=picks0, _g=orig_get0: _g(self.tmp(self.elem(_p, (k,)), "oi"))  # noqa: E731
    n0 = self.tmp(n0, "n0")

    # Pass 1: count emitted elements per outer item i in parallel
    counts = self.alloc_array(I, (n0,), label="ec_cnt")

    def count_i(idx):
      i = idx[0]

      def _inner():
        start_len = len(self.block)
        inner_checks = []
        src1 = self.eval(gen1.iter)
        n1, get1 = self.iter_source(src1, gen1.iter, inner_checks)
        if inner_checks:
          raise self.error(
            UnsupportedError, "strict zip() is not supported in inner multi-clause comprehension iterator", gen1.iter
          )
        _check_pure(self, self.block[start_len:], "comprehension iterator")
        if not gen1.ifs:
          self.emit(Store(counts.buf, i, cast(n1, I)))
          return
        cnt = Var("cnt", I)
        self.mutables.add(cnt.uid)
        self.emit(Assign(cnt, Const(0, I)))
        j = Var("j", I)
        self.nonneg.add(j.uid)
        self.upper[j.uid] = n1
        jscope = self.new_scope("loop")
        jbody: list = []
        with self.in_block(jbody, jscope, loop=True):

          def _chk():
            acc: Expr = ops.TRUE
            for cond in gen1.ifs:
              acc = ops.land(acc, self.truth(self.eval(cond), cond))
            return acc

          keep = bind_target(gen1.target, get1(j), _chk)
          self.emit(Assign(cnt, ops.prim("add", (cnt, ops.select(keep, Const(1, I), Const(0, I))), I)))
        _check_pure(self, jbody, "comprehension filter")
        self.emit(ForRange(j, ZERO, n1, ONE, jbody, jscope))
        self.emit(Store(counts.buf, i, cnt))

      bind_target(gen0.target, get0(i), _inner)

    self.index_map((n0,), count_i, ordered=False)

    # Exclusive prefix sum -> offsets[n0 + 1], total = offsets[n0]
    n0_1 = self.tmp(iadd(n0, ONE), "n0_1")
    offsets = self.alloc_array(I, (n0_1,), zero=True, label="ec_off")
    if not (isinstance(n0, Const) and n0.value == 0):
      cs = _np_cumsum(self, counts, None, None)
      self.store_array(self.getitem(offsets, slice(ONE, n0_1, None)), cs)
    total = self.tmp(cast(self.elem(offsets, (n0,)), I), "ec_tot")

    # Trial-probe elt leaf types
    with self.trial():
      pi, pj = Var("pi", I), Var("pj", I)
      self.nonneg.update((pi.uid, pj.uid))

      def _probe_outer():
        inner_checks = []
        src1 = self.eval(gen1.iter)
        _, get1 = self.iter_source(src1, gen1.iter, inner_checks)
        return bind_target(gen1.target, get1(pj), lambda: self.eval(elt))

      sample = bind_target(gen0.target, get0(pi), _probe_outer)
      sample_leaves, rebuild = _flatten_scalars(self, sample, "multi-clause comprehension")
      leaf_elts = [lf.type.strong for lf in sample_leaves]

    val_arrays = [self.alloc_array(le, (total,), label=f"ec_v{m}") for m, le in enumerate(leaf_elts)]

    # Pass 2: scatter emitted elements into [offsets[i], offsets[i + 1]) in parallel
    def fill_i(idx):
      i = idx[0]

      def _inner():
        start_len = len(self.block)
        inner_checks = []
        src1 = self.eval(gen1.iter)
        n1, get1 = self.iter_source(src1, gen1.iter, inner_checks)
        if inner_checks:
          raise self.error(
            UnsupportedError, "strict zip() is not supported in inner multi-clause comprehension iterator", gen1.iter
          )
        _check_pure(self, self.block[start_len:], "comprehension iterator")
        pos = Var("pos", I)
        self.mutables.add(pos.uid)
        self.emit(Assign(pos, cast(self.elem(offsets, (i,)), I)))
        j = Var("j", I)
        self.nonneg.add(j.uid)
        self.upper[j.uid] = n1
        jscope = self.new_scope("loop")
        jbody: list = []
        with self.in_block(jbody, jscope, loop=True):

          def _emit_one():
            val = self.eval(elt)
            vleaves, _ = _flatten_scalars(self, val, "multi-clause comprehension")
            for va, lf, le in zip(val_arrays, vleaves, leaf_elts):
              self.emit(Store(va.buf, pos, cast(lf, le)))
            self.emit(Assign(pos, iadd(pos, ONE)))

          def _step():
            if gen1.ifs:
              cond_start = len(self.block)
              acc: Expr = ops.TRUE
              for cond in gen1.ifs:
                acc = ops.land(acc, self.truth(self.eval(cond), cond))
              _check_pure(self, self.block[cond_start:], "comprehension filter")
              tblk: list = []
              with self.in_block(tblk):
                _emit_one()
              _check_pure(self, tblk[: -len(val_arrays) - 1], "comprehension body")
              self.emit(If(acc, tblk, []))
            else:
              start_len_e = len(self.block)
              _emit_one()
              _check_pure(self, self.block[start_len_e : -len(val_arrays) - 1], "comprehension body")

          get_start = len(self.block)
          item1 = get1(j)
          _check_pure(self, self.block[get_start:], "comprehension iterator")
          bind_target(gen1.target, item1, _step)
        self.emit(ForRange(j, ZERO, n1, ONE, jbody, jscope))

      bind_target(gen0.target, get0(i), _inner)

    self.index_map((n0,), fill_i, ordered=False)
    if end_checks:
      self.block.extend(end_checks)
    return rebuild(val_arrays)

  def _comprehension(self, node, elt: ast.expr, pre_source=None):
    from .. import lib

    if len(node.generators) > 1:
      if len(node.generators) == 2:
        g0, g1 = node.generators
        g0_names = {n.id for n in ast.walk(g0.target) if isinstance(n, ast.Name)}
        is_dependent = any(isinstance(n, ast.Name) and n.id in g0_names for n in ast.walk(g1.iter))
        if g0.ifs or g1.ifs or is_dependent:
          return self._expand_comprehension(node, elt)
      return self._cartesian_comprehension(node, elt)
    gen = node.generators[0]
    if gen.is_async:
      raise self.error(UnsupportedError, "async comprehensions are not supported", node)
    source = pre_source if pre_source is not None else self.eval(gen.iter)
    if (
      not gen.ifs
      and isinstance(gen.target, ast.Name)
      and isinstance(source, RangeVal)
      and isinstance(source.start, Const)
      and source.start.value == 0
      and isinstance(source.step, Const)
      and source.step.value == 1
    ):
      inv = self._try_invert_scatter_comp(node, elt, gen.target.id, source.stop)
      if inv is not None:
        return inv
    fr = self.frame

    def bind_and(fn):
      def run(item):
        saved = dict(fr.env)
        try:
          self.assign(gen.target, item)
          return fn()
        finally:
          fr.env.clear()
          fr.env.update(saved)

      return run

    if isinstance(source, tuple):
      items = []
      for x in source:

        def _eval_static_item():
          for cond in gen.ifs:
            if not self.static_bool(self.truth(self.eval(cond), cond), "a filter over a tuple"):
              return _MISSING
          return self.eval(elt)

        val = bind_and(_eval_static_item)(x)
        if val is not _MISSING:
          items.append(val)
      return lib.array_literal(self, items)
    end_checks = []
    length, getter = self.iter_source(source, gen.iter, end_checks)
    if gen.ifs and any(isinstance(n, ast.NamedExpr) for cond in gen.ifs for n in ast.walk(cond)):

      def _eval_elt_with_filter_binds():
        for cond in gen.ifs:
          self.truth(self.eval(cond), cond)
        return self.eval(elt)

      body = bind_and(_eval_elt_with_filter_binds)
    else:
      body = bind_and(lambda: self.eval(elt))
    if gen.ifs:

      def keep():
        acc: Expr = ops.TRUE
        for cond in gen.ifs:
          acc = ops.land(acc, self.truth(self.eval(cond), cond))
        return acc

      flags = lib.build_map(self, (length,), lambda idx: bind_and(keep)(getter(idx[0])))
      picks = self.nonzero1d(flags)
      eff_len = picks.shape[0]
      eff_get = lambda i, _p=picks, _g=getter: _g(self.tmp(self.elem(_p, (i,)), "i"))  # noqa: E731
    else:
      eff_len = self.tmp(length, "n")
      eff_get = getter
    if self._has_ragged_source(source):
      from ..lib.core import _defined_vars, outer_expr

      is_varlen = False
      with self.trial() as tblk:
        pi = Var("pi", I)
        self.nonneg.add(pi.uid)
        self.upper[pi.uid] = eff_len
        probe_r = body(eff_get(pi))
        if isinstance(probe_r, ArrayVal) and probe_r.rank == 1:
          inner_vars = _defined_vars(tblk) | {pi.uid}
          if outer_expr(self, probe_r.shape[0], inner_vars) is None:
            is_varlen = True
      if is_varlen:
        result = self._ragged_comprehension(eff_len, eff_get, body, node)
        if end_checks:
          self.block.extend(end_checks)
        return result
    result = lib.build_map(self, (eff_len,), lambda idx: body(eff_get(idx[0])))
    if end_checks:
      result = self.as_concrete(result)
      self.block.extend(end_checks)
    return result

  def _cartesian_comprehension(self, node, elt):
    """Stage independent iteration domains once and retain Python's flat order."""
    from .. import lib
    from ..syntax import ir

    bound = set()
    shape = []
    getters = []
    for gen in node.generators:
      if gen.ifs or gen.is_async:
        raise self.error(
          UnsupportedError, "Cartesian comprehensions require unfiltered synchronous iterators", gen.iter
        )
      if any(isinstance(n, ast.Name) and n.id in bound for n in ast.walk(gen.iter)):
        raise self.error(UnsupportedError, "Cartesian comprehensions require independent iteration domains", gen.iter)
      if any(isinstance(n, ast.NamedExpr) for n in ast.walk(gen.iter)):
        raise self.error(UnsupportedError, "assignments in Cartesian iteration domains are unsupported", gen.iter)
      setup = []
      checks = []
      with self.in_block(setup):
        length, getter = self.iter_source(self.eval(gen.iter), gen.iter, checks)
      # Inner iterators may never be entered. Only hoist scalar setup that
      # cannot raise, change visible state, or allocate temporary storage.
      if checks or (
        getters
        and any(
          not isinstance(s, Assign) or any(isinstance(e, (ir.RtCall, ir.Load)) for e in ir.walk_expr(s.value))
          for s in setup
        )
      ):
        raise self.error(UnsupportedError, "Cartesian iterator setup must be safe to hoist", gen.iter)
      self.block.extend(setup)
      shape.append(length)
      getters.append(getter)
      bound.update(n.id for n in ast.walk(gen.target) if isinstance(n, ast.Name))
    if any(isinstance(n, ast.NamedExpr) for n in ast.walk(elt)):
      raise self.error(UnsupportedError, "assignments in Cartesian comprehension bodies are unsupported", elt)
    fr = self.frame

    def body(indices):
      saved = dict(fr.env)
      start = len(self.block)
      try:
        for gen, get, index in zip(node.generators, getters, indices):
          self.assign(gen.target, get(index))
        value = self.eval(elt)
        for s in ir.walk_stmts(self.block[start:]):
          if isinstance(s, (ir.Store, ir.IndexScatter)) or any(
            isinstance(e, ir.RtCall) and not e.pure for x in ir.stmt_exprs(s) for e in ir.walk_expr(x)
          ):
            raise self.error(UnsupportedError, "Cartesian comprehension bodies must be pure", elt)
        return value
      finally:
        fr.env.clear()
        fr.env.update(saved)

    mapped = lib.build_map(self, tuple(shape), body, "Cartesian comprehension")
    flat_n = ops.iprod(shape)

    def _flatten_mapped(x):
      if isinstance(x, tuple):
        return tuple(_flatten_mapped(m) for m in x)
      return self.reshape(x, (flat_n, *x.shape[len(shape) :]), checked=True)

    return _flatten_mapped(mapped)

  def _static_filter(self, gen, item, bind_and) -> bool:
    def keep():
      for cond in gen.ifs:
        if not self.static_bool(self.truth(self.eval(cond), cond), "a filter over a tuple"):
          return False
      return True

    return bind_and(keep)(item)

  def eval_ListComp(self, node: ast.ListComp):
    hint_key = (self.frame.path, id(node), "vec_elt")
    vec_elt = self.hint_get(hint_key)
    arr = self._comprehension(node, node.elt)
    if vec_elt is not None or self._force_list_node is node:
      if isinstance(arr, ArrayVal) and arr.rank == 1:
        return self._alloc_vec_from_array(arr, vec_elt or arr.elt, hint_key=hint_key)
    return arr

  def eval_GeneratorExp(self, node: ast.GeneratorExp):
    return self._comprehension(node, node.elt)

  def eval_JoinedStr(self, node: ast.JoinedStr):
    parts: list[str] = []
    for part in node.values:
      if isinstance(part, ast.Constant) and isinstance(part.value, str):
        parts.append(part.value)
        continue
      if isinstance(part, ast.FormattedValue):
        val = self.eval(part.value)
        if isinstance(val, Const):
          raw = val.value
        elif isinstance(val, (str, bool, int, float)) or val is None:
          raw = val
        else:
          raise self.error(
            UnsupportedError,
            "f-strings with runtime values are not supported in compiled code; only compile-time constants can be formatted",
            part,
          )
        if part.conversion == 114:  # !r
          raw = repr(raw)
        elif part.conversion == 115:  # !s
          raw = str(raw)
        elif part.conversion == 97:  # !a
          raw = ascii(raw)
        spec = self.eval(part.format_spec) if part.format_spec is not None else ""
        if not isinstance(spec, str):
          raise self.error(StaticValueError, "f-string format spec must be a compile-time string", part)
        try:
          parts.append(format(raw, spec))
        except (ValueError, TypeError) as e:
          raise self.error(StaticValueError, f"invalid f-string format spec {spec!r}: {e}", part) from None
        continue
      raise self.error(UnsupportedError, "unsupported f-string element", part)
    return "".join(parts)

  # ================================================================ coercions

  def as_scalar(self, v, what: str = "value") -> Expr:
    if isinstance(v, Expr):
      return v
    if type(v) in (bool, int, float):
      return self.lift(v)
    if isinstance(v, ArrayVal):
      if v.rank == 0:
        return self.tmp(self.elem(v, ()), "x")
      if all(isinstance(d, Const) and d.value == 1 for d in v.shape):
        return self.tmp(self.elem(v, (ZERO,) * v.rank), "x")
      raise self.error(TypeInferenceError, f"{what} must be a scalar, got {describe(v)}")
    raise self.error(TypeInferenceError, f"{what} must be a scalar, got {describe(v)}")

  def as_index(self, v, what: str = "index") -> Expr:
    v = self.as_scalar(v, what)
    if v.type.kind not in "iub":
      raise self.error(TypeInferenceError, f"{what} must be integers, got {describe(v)}")
    return cast(v, I)

  def as_array(self, v, what: str = "value") -> ArrayVal:
    from .. import lib

    if isinstance(v, local_sets.SortedRows):
      return lib.numpy_lib.stack(self, v.columns, axis=1) if v.tuple_keys else v.columns[0]

    if isinstance(v, ArrayVal):
      return v
    if isinstance(v, ListVal):
      return lib.array_literal(self, list(v.items))
    if isinstance(v, VecVal):
      return self.vec_to_array(v)
    if isinstance(v, FixedListVal):
      return self.fixed_list_to_array(v)
    if isinstance(v, ChainVal):
      from ..lib import numpy_lib as _npl

      arrs = [self.as_array(x, "itertools.chain() item") for x in v.items]
      return _npl.concatenate(self, tuple(arrs), axis=0)
    if isinstance(v, (ProductVal, ZipVal, EnumerateVal)):
      length, getter = self.iter_source(v)
      return lib.build_map(self, (self.tmp(length, "n"),), lambda idx: getter(idx[0]))
    if isinstance(v, Expr):
      return self.scalar_to_array(v)
    if isinstance(v, tuple):
      return lib.array_literal(self, list(v))
    if isinstance(v, RangeVal):
      return self.range_array(v)
    coerced = self._try_dunder_array(v)
    if coerced is not None:
      return self.as_array(coerced, what)
    raise self.error(TypeInferenceError, f"{what} must be an array, got {describe(v)}")

  def range_array(self, r: RangeVal) -> ArrayVal:
    start, step = self.tmp(r.start), self.tmp(r.step)
    n = self.range_length(r)
    from ..ndtypes import Int64

    return self.delayed(Int64, (n,), lambda idx: cast(iadd(start, imul(idx[0], step)), Int64), cost=1)

  def as_dtype(self, v, what: str = "dtype") -> ScalarType:
    """A strong element type from a dtype-like value."""
    if isinstance(v, TypeVal):
      return v.type.strong
    if isinstance(v, str):
      try:
        tv = type_value(np.dtype(v))
      except (TypeError, Unsupported) as e:
        raise self.error(TypeInferenceError, f"invalid {what} {v!r}: {e}") from None
      return tv
    if isinstance(v, (ArrayVal,)):
      return v.elt
    raise self.error(TypeInferenceError, f"{what} must be a dtype, got {describe(v)}")

  def shape_tuple(self, v, what: str = "shape") -> tuple[Expr, ...]:
    """Normalise an int / tuple / small array into a tuple of dimensions."""
    if isinstance(v, Expr):
      return (self.as_index(v, what),)
    if isinstance(v, tuple):
      return tuple(self.as_index(x, what) for x in v)
    if isinstance(v, ArrayVal):
      if v.rank == 0:
        return (self.as_index(self.elem(v, ()), what),)
      if v.rank == 1 and isinstance(v.shape[0], Const):
        if v.elt.kind not in "iu":
          raise self.error(TypeInferenceError, f"{what} must be integers, got {describe(v)}")
        return tuple(self.tmp(cast(self.elem(v, (Const(k, I),)), I), "dim") for k in range(v.shape[0].value))
      raise self.error(
        StaticValueError,
        f"the number of dimensions in {what} must be known at compile time",
        hint="pass a tuple such as (n, m) instead of an array",
      )
    raise self.error(TypeInferenceError, f"{what} must be an int or a tuple of ints, got {describe(v)}")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

_locals_cache: dict[int, tuple[ast.AST, frozenset[str]]] = {}


def _local_names(fnode) -> frozenset[str]:
  hit = _locals_cache.get(id(fnode))
  if hit is not None and hit[0] is fnode:
    return hit[1]
  if isinstance(fnode, ast.Lambda):
    names: frozenset[str] = frozenset()
  else:
    # A field update rebuilds an existing record but does not declare a Python local.
    names = assigned_names(fnode.body, include_field_updates=False)
  a = fnode.args
  params = {p.arg for p in a.posonlyargs + a.args + a.kwonlyargs}
  if a.vararg:
    params.add(a.vararg.arg)
  if a.kwarg:
    params.add(a.kwarg.arg)
  result = frozenset(names - params)
  _locals_cache[id(fnode)] = (fnode, result)
  return result


def _only_raises(stmts: list[ast.stmt]) -> bool:
  """Does this branch end by raising, with no other way out?"""
  if not stmts or not isinstance(stmts[-1], ast.Raise):
    return False
  return not any(isinstance(n, (ast.Return, ast.Break, ast.Continue)) for s in stmts for n in ast.walk(s))


def _target_names(node) -> frozenset[str]:
  target = getattr(node, "target", None)
  if target is None:
    return frozenset()
  return frozenset(n.id for n in ast.walk(target) if isinstance(n, ast.Name))


def _loop_transfers(body):
  """Breaks and continues targeting this loop, including those in an inner loop's else."""
  pending = list(body)
  transfers = []
  while pending:
    stmt = pending.pop()
    if isinstance(stmt, (ast.Break, ast.Continue)):
      transfers.append(stmt)
    elif isinstance(stmt, (ast.For, ast.While)):
      pending.extend(stmt.orelse)
    elif not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
      pending.extend(ast.iter_child_nodes(stmt))
  return transfers


def _stmt_name(node) -> str:
  return {
        "Try": "try", "With": "with", "Global": "global", "Nonlocal": "nonlocal", "Import": "import",
        "ImportFrom": "import", "ClassDef": "class", "AsyncFunctionDef": "async def",
        "Match": "match", "Break": "break", "Continue": "continue", "TryStar": "try",
        "AsyncFor": "async for", "AsyncWith": "async with",
    }.get(type(node).__name__, type(node).__name__)  # fmt: skip


def _escape(msg: str) -> str:
  return msg.replace("{", "{{").replace("}", "}}")
