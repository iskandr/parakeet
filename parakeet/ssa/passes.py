"""5-Op Value-Level SSA Optimization and Scheduling Passes.

Provides value-level fusion, algebraic reassociation, and unified scheduling
directly over Parakeet's 5 core SSA operators (:class:`~parakeet.ssa.ir.Map`,
:class:`~parakeet.ssa.ir.Reduce`, :class:`~parakeet.ssa.ir.Recur`,
:class:`~parakeet.ssa.ir.Expand`, :class:`~parakeet.ssa.ir.Scatter`):

* :func:`ssa_attach_schedules`: attaches target-aware :class:`~parakeet.syntax.ir.OpSchedule`
  and preliminary locality :class:`~parakeet.ssa.ir.IndexTileHint` annotations
  across all 5 core SSA ops using algebraic combiner analysis.
* :func:`ssa_fuse_vertical`: fuses single-use pure unordered ``ssa.Map``
  producers directly into downstream ``Map``, ``Reduce``, ``Expand``,
  ``Scatter``, and ``Recur`` consumers without buffer-alias analysis.
* :func:`ssa_fuse_siblings`: merges independent same-shape sibling ``ssa.Map``s
  into a multi-output ``ssa.Map`` and independent same-shape, same-mask sibling
  ``ssa.Reduce``s into a multi-fold ``ssa.Reduce``.
* :func:`ssa_algebraic_reassociate`: flattens nested associative reductions,
  hoists proven distributive factors and scalar homomorphisms out of
  ``ssa.Reduce``, and eliminates terminal 1-D scan buffers
  (``TensorGet(ssa.Recur(1D scan), (N - 1,)) -> ssa.Reduce``).

All associativity, commutativity, identity, equivalence, and distributivity
proofs come from :mod:`parakeet.transforms.algebraic_properties`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..ndtypes import Bool, Int64, ScalarType
from ..syntax import ir, ops
from ..syntax.ir import AxisBinding, OpSchedule
from ..transforms.algebraic_properties import (
  Exactness,
  analyze_combiner_ir,
  folds_equivalent_ir,
  infer_homomorphism_ir,
)
from . import ir as ssa
from .analysis import (
  CHEAP_FUSE_COST,
  _build_dim_context,
  _clone_fold,
  _const_int,
  _dim_key,
  clone_ssa_block,
  collect_external_tensor_reads,
  count_ssa_uses,
  ssa_map_cost,
  ssa_map_is_pure,
)
from .ir import (
  TensorGet,
  TensorType,
  classify_fold_laws,
  ssa_stmt_defs,
  ssa_stmt_reads,
  ssa_sub_blocks,
  subst_ssa_expr,
  walk_ssa_expr,
  walk_ssa_stmts,
)

TINY_PARALLEL_THRESHOLD = 64
MAX_SIBLING_TENSORS = 20
MAX_POINTWISE_FANOUT = 4

_INNER_OP_TYPES = (
  ssa.Map,
  ssa.Reduce,
  ssa.Recur,
  ssa.Expand,
  ssa.Scatter,
  ssa.ForRange,
  ssa.While,
)


# ---------------------------------------------------------------------------
# Shared SSA helpers (symbolic dims, purity, expression equivalence)
# ---------------------------------------------------------------------------


def _collect_fn_result_uids(fn: ssa.Function) -> set[int]:
  uids: set[int] = set()

  def _scan(e: ir.Expr) -> None:
    for node in walk_ssa_expr(e):
      if isinstance(node, ssa.Val):
        uids.add(node.uid)

  for r in fn.results:
    if isinstance(r, ir.ArrayResult):
      _scan(r.buf)
      _scan(r.offset)
      for d in r.shape:
        _scan(d)
      for st in r.strides:
        _scan(st)
    elif isinstance(r, ir.Expr):
      _scan(r)
  return uids


def _is_lossless_int_cast(src: ir.Type, dst: ir.Type) -> bool:
  if isinstance(src, ir.BufType) or isinstance(dst, ir.BufType):
    return False
  s, d = src.strong, dst.strong
  if s.kind not in "iu" or d.kind not in "iu":
    return False
  if s.kind == d.kind:
    return d.bits >= s.bits
  return s.kind == "u" and d.kind == "i" and d.bits > s.bits


def _wrap_int_to_type(val: int, tp: ir.Type) -> int | None:
  if isinstance(tp, ir.BufType):
    return None
  s = tp.strong
  if s.kind == "u":
    return val & ((1 << s.bits) - 1)
  if s.kind == "i":
    mask = (1 << s.bits) - 1
    out = val & mask
    if out >= (1 << (s.bits - 1)):
      out -= 1 << s.bits
    return out
  return None


def _make_dim_resolver(fn: ssa.Function):
  cdefs, parent = _build_dim_context(fn, None, None)

  def _dfind(k: tuple) -> tuple:
    while parent.get(k, k) != k:
      parent[k] = parent.get(parent[k], parent[k])
      k = parent[k]
    return k

  def _chase(e: ir.Expr, depth: int = 0) -> ir.Expr:
    if depth > 8:
      return e
    if isinstance(e, ssa.Val) and ("s", e.uid) in cdefs:
      return _chase(cdefs[("s", e.uid)], depth + 1)
    if isinstance(e, ir.Var) and ("v", e.uid) in cdefs:
      return _chase(cdefs[("v", e.uid)], depth + 1)
    if isinstance(e, ir.Cast) and e.type.strong is Int64 and _is_lossless_int_cast(e.arg.type, e.type):
      return _chase(e.arg, depth + 1)
    return e

  def _same_dim(a: ir.Expr, b: ir.Expr) -> bool:
    if a is b:
      return True
    ca, cb = _chase(a), _chase(b)
    if _dfind(_dim_key(ca)) == _dfind(_dim_key(cb)):
      return True
    if _dfind(_dim_key(a)) == _dfind(_dim_key(b)):
      return True
    return False

  def _same_shape(s1: tuple[ir.Expr, ...], s2: tuple[ir.Expr, ...]) -> bool:
    return len(s1) == len(s2) and all(_same_dim(a, b) for a, b in zip(s1, s2))

  return cdefs, _dfind, _chase, _same_dim, _same_shape


def _same_ssa_expr(a: ir.Expr, b: ir.Expr) -> bool:
  if a is b:
    return True
  if type(a) is not type(b):
    return False
  if isinstance(a, ssa.Val):
    assert isinstance(b, ssa.Val)
    return a.uid == b.uid
  if isinstance(a, ir.Var):
    assert isinstance(b, ir.Var)
    return a.uid == b.uid
  if isinstance(a, ir.Const):
    assert isinstance(b, ir.Const)
    return a.type is b.type and a.value == b.value and type(a.value) is type(b.value)
  if isinstance(a, TensorGet):
    assert isinstance(b, TensorGet)
    return (
      a.tensor.uid == b.tensor.uid
      and len(a.coords) == len(b.coords)
      and all(_same_ssa_expr(x, y) for x, y in zip(a.coords, b.coords))
    )
  if isinstance(a, ir.Prim):
    assert isinstance(b, ir.Prim)
    return (
      a.op == b.op
      and a.type is b.type
      and len(a.args) == len(b.args)
      and all(_same_ssa_expr(x, y) for x, y in zip(a.args, b.args))
    )
  if isinstance(a, ir.Cast):
    assert isinstance(b, ir.Cast)
    return a.type is b.type and _same_ssa_expr(a.arg, b.arg)
  if isinstance(a, ir.Load):
    assert isinstance(b, ir.Load)
    return _same_ssa_expr(a.buf, b.buf) and _same_ssa_expr(a.index, b.index)
  if isinstance(a, ir.RtCall):
    assert isinstance(b, ir.RtCall)
    return (
      a.name == b.name
      and a.type is b.type
      and a.pure == b.pure
      and len(a.args) == len(b.args)
      and all(_same_ssa_expr(x, y) for x, y in zip(a.args, b.args))
    )
  return ir.same(a, b)


def _cast_if_needed_ssa(e: ir.Expr, target_ty: ScalarType) -> ir.Expr:
  if isinstance(e.type, ScalarType) and e.type.strong is target_ty.strong:
    return e
  return ir.Cast(e, target_ty.strong)


def _has_inner_op(stmts: list[ssa.Stmt]) -> bool:
  return any(isinstance(s, _INNER_OP_TYPES) for s in walk_ssa_stmts(stmts))


def _is_pure_scalar_expr(e: ir.Expr) -> bool:
  for node in walk_ssa_expr(e):
    if isinstance(node, ir.RtCall) and not node.pure:
      return False
    if isinstance(node, (ir.Load, TensorGet)):
      return False
  return True


def _expr_uses_ssa_uids(e: ir.Expr, uids: set[int]) -> bool:
  if not uids:
    return False
  return any(isinstance(n, ssa.Val) and n.uid in uids for n in walk_ssa_expr(e))


def _expr_uses_var_uids(e: ir.Expr, uids: set[int]) -> bool:
  if not uids:
    return False
  return any(isinstance(n, ir.Var) and n.uid in uids for n in walk_ssa_expr(e))


def _stmt_uses_ssa_uids(s: ssa.Stmt, uids: set[int]) -> bool:
  if not uids:
    return False
  for sub in walk_ssa_stmts([s]):
    for e in ssa_stmt_reads(sub):
      if _expr_uses_ssa_uids(e, uids):
        return True
  return False


def _stmt_all_defined_ssa_uids(s: ssa.Stmt) -> set[int]:
  return {v.uid for sub in walk_ssa_stmts([s]) for v in ssa_stmt_defs(sub)}


def _stmt_is_memory_barrier(s: ssa.Stmt) -> bool:
  """True if ``s`` (or any nested statement) can mutate a bridged or legacy
  buffer in memory (``BridgeToBuf``, ``LegacyStmt``, ``CallSub``)."""
  for sub in walk_ssa_stmts([s]):
    if isinstance(sub, (ssa.LegacyStmt, ssa.CallSub, ssa.BridgeToBuf)):
      return True
  return False


def _fold_is_associative(fold: ir.Fold) -> tuple[bool, bool, str | None]:
  """Return ``(associative, commutative, canonical_op)`` inferred via ``analyze_combiner_ir``."""
  laws = classify_fold_laws(fold)
  if not laws:
    return False, False, None
  assoc = all(law.associative for law in laws)
  comm = all(law.associative and law.commutative for law in laws)
  canon = laws[0].canonical_op if len(laws) == 1 and assoc else None
  return assoc, comm, canon


def _init_matches_neutral(init: ir.Expr | None, neutral: object) -> bool:
  if init is None:
    return True
  if neutral is None or not isinstance(init, ir.Const):
    return False
  v = init.value
  if isinstance(neutral, bool):
    return isinstance(v, bool) and v is neutral
  if isinstance(v, bool):
    return False
  if isinstance(neutral, (float, np.floating)):
    fv = float(v)
    fn = float(neutral)
    if math.isinf(fn):
      return math.isinf(fv) and (fv > 0) == (fn > 0)
    return fv == fn
  return v == neutral


# ---------------------------------------------------------------------------
# 1. Unified SSA Scheduling Pass: ssa_attach_schedules
# ---------------------------------------------------------------------------


def _ssa_static_int(e: ir.Expr, cdefs: dict[tuple, ir.Expr], depth: int = 0) -> int | None:
  if depth > 8:
    return None
  ci = _const_int(e)
  if ci is not None:
    return ci
  if isinstance(e, ssa.Val) and ("s", e.uid) in cdefs:
    return _ssa_static_int(cdefs[("s", e.uid)], cdefs, depth + 1)
  if isinstance(e, ir.Var) and ("v", e.uid) in cdefs:
    return _ssa_static_int(cdefs[("v", e.uid)], cdefs, depth + 1)
  if isinstance(e, ir.Cast) and e.type.strong.kind in "iu" and e.arg.type.strong.kind in "iu":
    v = _ssa_static_int(e.arg, cdefs, depth + 1)
    if v is None:
      return None
    if _is_lossless_int_cast(e.arg.type, e.type):
      return v
    return _wrap_int_to_type(v, e.type)
  if isinstance(e, ir.Prim) and len(e.args) == 2:
    a = _ssa_static_int(e.args[0], cdefs, depth + 1)
    b = _ssa_static_int(e.args[1], cdefs, depth + 1)
    if a is None or b is None:
      return None
    if e.op == "add":
      return a + b
    if e.op == "sub" and e.type.strong.kind == "i":
      return a - b
    if e.op == "mul":
      return a * b
    if e.op == "min":
      return min(a, b)
    if e.op == "max":
      return max(a, b)
  return None


def _ssa_shape_bound(shape: tuple[ir.Expr, ...], cdefs: dict[tuple, ir.Expr]) -> int | None:
  total = 1
  for d in shape:
    c = _ssa_static_int(d, cdefs)
    if c is None:
      return None
    if c <= 0:
      return 0
    total *= c
  return total


def _cpu_serial_axes(rank: int, vectorizable: bool = True) -> tuple[AxisBinding, ...]:
  if rank <= 0:
    return ()
  if not vectorizable:
    return (AxisBinding.SERIAL,) * rank
  return (*((AxisBinding.SERIAL,) * (rank - 1)), AxisBinding.SIMD)


def _gpu_inner_axes(rank: int, enclosing: AxisBinding) -> tuple[AxisBinding, ...]:
  if rank <= 0:
    return ()
  if enclosing in (AxisBinding.GPU_SHARED, AxisBinding.GPU_WARP):
    return (*((AxisBinding.GPU_LANE,) * (rank - 1)), AxisBinding.GPU_REG)
  return (AxisBinding.GPU_REG,) * rank


def _outer_parallel_axes(rank: int, is_gpu: bool, vectorizable: bool = True) -> tuple[AxisBinding, ...]:
  if rank <= 0:
    return ()
  if is_gpu:
    if rank == 1:
      return (AxisBinding.GPU_GRID,)
    return (*((AxisBinding.GPU_GRID,) * (rank - 1)), AxisBinding.GPU_LANE)
  if rank == 1:
    return (AxisBinding.THREAD_POOL,)
  inner = AxisBinding.SIMD if vectorizable else AxisBinding.SERIAL
  return (AxisBinding.THREAD_POOL, *((AxisBinding.SERIAL,) * (rank - 2)), inner)


def _decide_ssa_schedule(
  shape: tuple[ir.Expr, ...],
  *,
  semantically_parallel: bool,
  non_par_reason: str,
  vectorizable: bool,
  heavy: bool,
  cdefs: dict[tuple, ir.Expr],
  allow_parallel: bool,
  is_gpu: bool,
  in_parallel: bool,
  enclosing: AxisBinding,
) -> OpSchedule:
  rank = len(shape)
  if not semantically_parallel:
    return OpSchedule((AxisBinding.SERIAL,) * rank, AxisBinding.SERIAL, non_par_reason)
  if in_parallel:
    axes = _gpu_inner_axes(rank, enclosing) if is_gpu else _cpu_serial_axes(rank, vectorizable)
    return OpSchedule(axes, AxisBinding.SERIAL, "nested")
  if not allow_parallel:
    return OpSchedule(_cpu_serial_axes(rank, vectorizable), AxisBinding.SERIAL, "backend_serial")
  hi = _ssa_shape_bound(shape, cdefs)
  if hi is not None and hi < TINY_PARALLEL_THRESHOLD and (not heavy or hi == 0 or (hi == 1 and not is_gpu)):
    axes = (AxisBinding.SERIAL,) * rank if is_gpu else _cpu_serial_axes(rank, vectorizable)
    return OpSchedule(axes, AxisBinding.SERIAL, "unit" if hi <= 1 else "tiny")
  dispatch = AxisBinding.GPU_GRID if is_gpu else AxisBinding.THREAD_POOL
  axes = _outer_parallel_axes(rank, is_gpu, vectorizable)
  return OpSchedule(axes, dispatch, "gpu_grid" if is_gpu else "cpu_threads")


def _default_tile_hint(
  s: ssa.Map | ssa.Reduce | ssa.Recur | ssa.Expand | ssa.Scatter,
  *,
  is_gpu: bool,
  cdefs: dict[tuple, ir.Expr],
) -> ssa.IndexTileHint | None:
  rank = len(s.shape)
  if rank == 0:
    return None
  hi = _ssa_shape_bound(s.shape, cdefs)
  if hi is not None and hi <= 1:
    return None
  if isinstance(s, ssa.Map):
    has_red = any(isinstance(sub, ssa.Reduce) for sub in walk_ssa_stmts(s.body))
    if rank >= 2 and (has_red or hi is None or hi >= TINY_PARALLEL_THRESHOLD):
      tb = 32 if is_gpu else 64
      tile = (*((None,) * (rank - 2)), tb, tb)
      return ssa.IndexTileHint(tile_shape=tile)
    if rank == 1 and (hi is None or hi >= TINY_PARALLEL_THRESHOLD):
      return ssa.IndexTileHint(tile_shape=(256 if is_gpu else 128,))
    return None
  if isinstance(s, ssa.Reduce):
    tk = 64 if is_gpu else 128
    return ssa.IndexTileHint(tile_shape=(*((None,) * (rank - 1)), tk))
  if isinstance(s, ssa.Recur):
    if rank == 1:
      return ssa.IndexTileHint(tile_shape=(256 if is_gpu else 1024,))
    tb = 16 if is_gpu else 32
    return ssa.IndexTileHint(tile_shape=(tb,) * rank)
  if isinstance(s, (ssa.Expand, ssa.Scatter)):
    tb = 256 if is_gpu else 1024
    return ssa.IndexTileHint(tile_shape=(*((None,) * (rank - 1)), tb))
  return None


def ssa_attach_schedules(
  fn: ssa.Function,
  target=None,
  *,
  allow_parallel: bool = True,
  attach_tile_hints: bool = True,
) -> ssa.Function:
  """Attach target-aware :class:`OpSchedule` and preliminary :class:`IndexTileHint`
  annotations across all 5 core SSA ops in ``fn`` without altering value semantics."""
  is_gpu = bool(target is not None and getattr(target, "is_gpu", False))
  cdefs, _ = _build_dim_context(fn, None, None)

  def _sched_block(block: list[ssa.Stmt], in_parallel: bool, enclosing: AxisBinding) -> None:
    for s in block:
      if isinstance(s, ssa.Map):
        heavy = _has_inner_op(s.body)
        sched = _decide_ssa_schedule(
          s.shape,
          semantically_parallel=not s.ordered,
          non_par_reason="ordered",
          vectorizable=not s.ordered,
          heavy=heavy,
          cdefs=cdefs,
          allow_parallel=allow_parallel,
          is_gpu=is_gpu,
          in_parallel=in_parallel,
          enclosing=enclosing,
        )
        s.op_schedule = sched
        s.parallel = sched.is_parallel
        if attach_tile_hints and s.schedule_hint is None:
          s.schedule_hint = _default_tile_hint(s, is_gpu=is_gpu, cdefs=cdefs)
        child_in_par = in_parallel or sched.is_parallel
        child_enc = sched.dispatch if sched.is_parallel else enclosing
        _sched_block(s.body, child_in_par, child_enc)

      elif isinstance(s, ssa.Reduce):
        fold_props = [_fold_is_associative(f) for f in s.folds]
        assoc = bool(fold_props) and all(a for a, _, _ in fold_props)
        vec = (
          s.where is None
          and assoc
          and all(not f.carries and canon in ops.ASSOCIATIVE for f, (_, _, canon) in zip(s.folds, fold_props))
        )
        heavy = _has_inner_op(s.body) or _has_inner_op(s.pre)
        sched = _decide_ssa_schedule(
          s.shape,
          semantically_parallel=assoc,
          non_par_reason="non_associative",
          vectorizable=vec,
          heavy=heavy,
          cdefs=cdefs,
          allow_parallel=allow_parallel,
          is_gpu=is_gpu,
          in_parallel=in_parallel,
          enclosing=enclosing,
        )
        s.op_schedule = sched
        s.parallel = sched.is_parallel
        if attach_tile_hints and s.schedule_hint is None:
          s.schedule_hint = _default_tile_hint(s, is_gpu=is_gpu, cdefs=cdefs)
        child_in_par = in_parallel or sched.is_parallel
        child_enc = sched.dispatch if sched.is_parallel else enclosing
        _sched_block(s.pre, child_in_par, child_enc)
        _sched_block(s.body, child_in_par, child_enc)

      elif isinstance(s, ssa.Recur):
        if s.is_1d_scan:
          if s.scan_fold is not None:
            assoc, _, _ = _fold_is_associative(s.scan_fold)
          else:
            assoc = False
          sem_par = assoc
          reason = "non_associative"
        else:
          # Multi-D causal recurrences sweep independent parallel hyperplanes
          sem_par = len(s.shape) >= 2
          reason = "causal_1d"
        heavy = _has_inner_op(s.step_body) or _has_inner_op(s.scan_emit)
        sched = _decide_ssa_schedule(
          s.shape,
          semantically_parallel=sem_par,
          non_par_reason=reason,
          vectorizable=False,
          heavy=heavy,
          cdefs=cdefs,
          allow_parallel=allow_parallel,
          is_gpu=is_gpu,
          in_parallel=in_parallel,
          enclosing=enclosing,
        )
        s.op_schedule = sched
        s.parallel = sched.is_parallel
        if attach_tile_hints and s.schedule_hint is None:
          s.schedule_hint = _default_tile_hint(s, is_gpu=is_gpu, cdefs=cdefs)
        child_in_par = in_parallel or sched.is_parallel
        child_enc = sched.dispatch if sched.is_parallel else enclosing
        for reg in s.init_regions:
          _sched_block(reg.body, child_in_par, child_enc)
        _sched_block(s.step_body, child_in_par, child_enc)
        _sched_block(s.scan_emit, child_in_par, child_enc)

      elif isinstance(s, ssa.Expand):
        heavy = _has_inner_op(s.count_body) or _has_inner_op(s.emit_body)
        sched = _decide_ssa_schedule(
          s.shape,
          semantically_parallel=True,
          non_par_reason="",
          vectorizable=False,
          heavy=heavy,
          cdefs=cdefs,
          allow_parallel=allow_parallel,
          is_gpu=is_gpu,
          in_parallel=in_parallel,
          enclosing=enclosing,
        )
        s.op_schedule = sched
        s.parallel = sched.is_parallel
        if attach_tile_hints and s.schedule_hint is None:
          s.schedule_hint = _default_tile_hint(s, is_gpu=is_gpu, cdefs=cdefs)
        child_in_par = in_parallel or sched.is_parallel
        child_enc = sched.dispatch if sched.is_parallel else enclosing
        _sched_block(s.count_body, child_in_par, child_enc)
        _sched_block(s.emit_body, child_in_par, child_enc)

      elif isinstance(s, ssa.Scatter):

        def _upd_par(u: ssa.ScatterUpdate) -> bool:
          if u.op == "assign":
            return False
          if u.op == "fold":
            if u.fold is None:
              return False
            assoc, comm, _ = _fold_is_associative(u.fold)
            if not (assoc and comm and u.associative and u.commutative):
              return False
            if u.fold.carries:
              return (not is_gpu) and u.fold.init is not None and all(c.init is not None for c in u.fold.carries)
            return True if is_gpu else (u.fold.init is not None)
          if u.op == "fold_carry":
            return (not is_gpu) and u.associative and u.commutative
          return u.associative and u.commutative

        sem_par = (not s.ordered) and bool(s.updates) and all(_upd_par(u) for u in s.updates)
        reason = "ordered" if s.ordered else "non_commutative"
        heavy = _has_inner_op(s.body)
        sched = _decide_ssa_schedule(
          s.shape,
          semantically_parallel=sem_par,
          non_par_reason=reason,
          vectorizable=False,
          heavy=heavy,
          cdefs=cdefs,
          allow_parallel=allow_parallel,
          is_gpu=is_gpu,
          in_parallel=in_parallel,
          enclosing=enclosing,
        )
        s.op_schedule = sched
        s.parallel = sched.is_parallel
        if attach_tile_hints and s.schedule_hint is None:
          s.schedule_hint = _default_tile_hint(s, is_gpu=is_gpu, cdefs=cdefs)
        child_in_par = in_parallel or sched.is_parallel
        child_enc = sched.dispatch if sched.is_parallel else enclosing
        _sched_block(s.body, child_in_par, child_enc)

      else:
        for sub in ssa_sub_blocks(s):
          _sched_block(sub, in_parallel, enclosing)

  for sub in fn.subfunctions:
    if isinstance(sub, ssa.Function):
      ssa_attach_schedules(
        sub,
        target=target,
        allow_parallel=allow_parallel,
        attach_tile_hints=attach_tile_hints,
      )
  _sched_block(fn.body, False, AxisBinding.SERIAL)
  return fn


# ---------------------------------------------------------------------------
# 2. Value-SSA Vertical Fusion: ssa_fuse_vertical
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _VerticalUseInfo:
  tensor_uid: int
  result_idx: int
  coords: tuple[ir.Expr, ...]
  amplified: bool
  in_reduce: bool
  in_scatter_guarded: bool
  in_expand_emit: bool
  in_top_straight_line: bool


def _analyze_consumer_uses(
  consumer: ssa.Stmt,
  prod: ssa.Map,
) -> tuple[bool, list[_VerticalUseInfo]]:
  """Verify every occurrence of ``prod.results`` inside ``consumer`` is a spliceable ``TensorGet``."""
  res_index = {r.uid: idx for idx, r in enumerate(prod.results)}
  res_uids = set(res_index)
  prod_rank = len(prod.shape)
  sites: list[_VerticalUseInfo] = []
  local_exprs: dict[int, ir.Expr] = {}
  valid = True

  def _coords_may_amplify(coords: tuple[ir.Expr, ...]) -> bool:
    """True when ``coords`` is many-to-one via quotient-only ``floordiv``
    without a companion remainder coordinate (e.g. flattened broadcast ``(i // C, 0)``)."""
    div_sources: set[int] = set()
    rem_sources: set[int] = set()

    def _walk(e: ir.Expr, seen: set[int]) -> None:
      if isinstance(e, TensorGet):
        return
      if isinstance(e, ssa.Val) and e.uid in local_exprs and e.uid not in seen:
        seen.add(e.uid)
        _walk(local_exprs[e.uid], seen)
        return
      if isinstance(e, ir.Prim):
        if e.op == "floordiv" and len(e.args) == 2 and _const_int(e.args[1]) != 1:
          if isinstance(e.args[0], ir.Var):
            div_sources.add(e.args[0].uid)
          else:
            div_sources.add(-1)
        elif e.op == "mod" and len(e.args) == 2 and _const_int(e.args[1]) != 1:
          if isinstance(e.args[0], ir.Var):
            rem_sources.add(e.args[0].uid)
          else:
            rem_sources.add(-1)
        elif e.op == "sub" and len(e.args) == 2 and isinstance(e.args[0], ir.Var):
          # Standard unravel remainder: `i - (i // d) * d`
          rhs = e.args[1]
          if isinstance(rhs, ssa.Val) and rhs.uid in local_exprs:
            rhs = local_exprs[rhs.uid]
          if isinstance(rhs, ir.Prim) and rhs.op == "mul":
            rem_sources.add(e.args[0].uid)
        for a in e.args:
          _walk(a, seen)
      elif isinstance(e, ir.Cast):
        _walk(e.arg, seen)

    for c in coords:
      _walk(c, set())
    return bool(div_sources - rem_sources)

  def _forbid(e: ir.Expr) -> None:
    nonlocal valid
    if valid and _expr_uses_ssa_uids(e, res_uids):
      valid = False

  def _dep_vars(e: ir.Expr, local_deps: dict[int, set[int]]) -> set[int]:
    out: set[int] = set()
    for n in walk_ssa_expr(e):
      if isinstance(n, ir.Var):
        out.add(n.uid)
      elif isinstance(n, ssa.Val) and n.uid in local_deps:
        out.update(local_deps[n.uid])
    return out

  def _scan_expr(
    e: ir.Expr,
    loop_vars: set[int],
    in_reduce: bool,
    in_scatter_guarded: bool,
    in_expand_emit: bool,
    top_straight: bool,
    local_deps: dict[int, set[int]],
  ) -> None:
    nonlocal valid
    if not valid:
      return
    if isinstance(e, TensorGet):
      for c in e.coords:
        _scan_expr(c, loop_vars, in_reduce, in_scatter_guarded, in_expand_emit, top_straight, local_deps)
        if not valid:
          return
      if e.tensor.uid in res_index:
        if len(e.coords) != prod_rank or any(_expr_uses_ssa_uids(c, res_uids) for c in e.coords):
          valid = False
          return
        coord_vars: set[int] = set()
        for c in e.coords:
          coord_vars.update(_dep_vars(c, local_deps))
        amplified = any(u not in coord_vars for u in loop_vars) or _coords_may_amplify(e.coords)
        sites.append(
          _VerticalUseInfo(
            tensor_uid=e.tensor.uid,
            result_idx=res_index[e.tensor.uid],
            coords=e.coords,
            amplified=amplified,
            in_reduce=in_reduce,
            in_scatter_guarded=in_scatter_guarded,
            in_expand_emit=in_expand_emit,
            in_top_straight_line=top_straight,
          )
        )
      return
    if isinstance(e, ssa.Val):
      if e.uid in res_uids:
        valid = False
      return
    if isinstance(e, (ir.Const, ir.Var, ir.Null)):
      return
    if isinstance(e, ir.Prim):
      for a in e.args:
        _scan_expr(a, loop_vars, in_reduce, in_scatter_guarded, in_expand_emit, top_straight, local_deps)
      return
    if isinstance(e, ir.Cast):
      _scan_expr(e.arg, loop_vars, in_reduce, in_scatter_guarded, in_expand_emit, top_straight, local_deps)
      return
    if isinstance(e, ir.Load):
      _forbid(e.buf)
      _scan_expr(e.index, loop_vars, in_reduce, in_scatter_guarded, in_expand_emit, top_straight, local_deps)
      return
    if isinstance(e, ir.RtCall):
      for a in e.args:
        _scan_expr(a, loop_vars, in_reduce, in_scatter_guarded, in_expand_emit, top_straight, local_deps)
      return
    _forbid(e)

  def _non_unit_vars(indices: tuple[ir.Var, ...], shape: tuple[ir.Expr, ...]) -> set[int]:
    return {iv.uid for iv, d in zip(indices, shape) if _const_int(d) != 1}

  def _scan_block(
    block: list[ssa.Stmt],
    loop_vars: set[int],
    in_reduce: bool,
    in_scatter_guarded: bool,
    in_expand_emit: bool,
    top_straight: bool,
    local_deps: dict[int, set[int]],
  ) -> None:
    nonlocal valid
    for st in block:
      if not valid:
        return
      if isinstance(st, ssa.Const):
        _scan_expr(st.value, loop_vars, in_reduce, in_scatter_guarded, in_expand_emit, top_straight, local_deps)
        local_exprs[st.result.uid] = st.value
        deps = _dep_vars(st.value, local_deps)
        if deps:
          local_deps[st.result.uid] = deps
      elif isinstance(st, ssa.StopGrad):
        _scan_expr(st.value, loop_vars, in_reduce, in_scatter_guarded, in_expand_emit, top_straight, local_deps)
      elif isinstance(st, ssa.Check):
        _scan_expr(st.cond, loop_vars, in_reduce, in_scatter_guarded, in_expand_emit, top_straight, local_deps)
        for a in st.args:
          _scan_expr(a, loop_vars, in_reduce, in_scatter_guarded, in_expand_emit, top_straight, local_deps)
      elif isinstance(st, ssa.If):
        _scan_expr(st.cond, loop_vars, in_reduce, in_scatter_guarded, in_expand_emit, top_straight, local_deps)
        td, ed = dict(local_deps), dict(local_deps)
        _scan_block(st.then, loop_vars, in_reduce, in_scatter_guarded, in_expand_emit, False, td)
        _scan_block(st.orelse, loop_vars, in_reduce, in_scatter_guarded, in_expand_emit, False, ed)
        for p in st.phis:
          if p.result.is_scalar:
            _scan_expr(p.then_val, loop_vars, in_reduce, in_scatter_guarded, in_expand_emit, False, td)
            _scan_expr(p.else_val, loop_vars, in_reduce, in_scatter_guarded, in_expand_emit, False, ed)
          else:
            _forbid(p.then_val)
            _forbid(p.else_val)
      elif isinstance(st, ssa.Map):
        for d in st.shape:
          _forbid(d)
        lv = loop_vars | _non_unit_vars(st.indices, st.shape)
        ld = dict(local_deps)
        _scan_block(st.body, lv, in_reduce, in_scatter_guarded, in_expand_emit, False, ld)
        for y in st.yields:
          _scan_expr(y, lv, in_reduce, in_scatter_guarded, in_expand_emit, False, ld)
      elif isinstance(st, ssa.Reduce):
        for d in st.shape:
          _forbid(d)
        for f in st.folds:
          if f.init is not None:
            _forbid(f.init)
          for sub in ir.walk_stmts(f.combine):
            for ex in ir.stmt_exprs(sub):
              _forbid(ex)
          _forbid(f.combined)
          for c in f.carries:
            if c.init is not None:
              _forbid(c.init)
            _forbid(c.combined)
        lv = loop_vars | _non_unit_vars(st.indices, st.shape)
        ld = dict(local_deps)
        _scan_block(st.pre, lv, True, in_scatter_guarded, in_expand_emit, False, ld)
        if st.where is not None:
          _scan_expr(st.where, lv, True, in_scatter_guarded, in_expand_emit, False, ld)
        _scan_block(st.body, lv, True, in_scatter_guarded, in_expand_emit, False, ld)
        for f in st.folds:
          _scan_expr(f.value, lv, True, in_scatter_guarded, in_expand_emit, False, ld)
          for c in f.carries:
            _scan_expr(c.value, lv, True, in_scatter_guarded, in_expand_emit, False, ld)
      elif isinstance(st, (ssa.ForRange, ssa.While)):
        for sub in walk_ssa_stmts([st]):
          for ex in ssa_stmt_reads(sub):
            _forbid(ex)
      else:
        for sub in walk_ssa_stmts([st]):
          for ex in ssa_stmt_reads(sub):
            _forbid(ex)

  if isinstance(consumer, ssa.Map):
    for d in consumer.shape:
      _forbid(d)
    lv = _non_unit_vars(consumer.indices, consumer.shape)
    ld: dict[int, set[int]] = {}
    _scan_block(consumer.body, lv, False, False, False, True, ld)
    for y in consumer.yields:
      _scan_expr(y, lv, False, False, False, True, ld)
  elif isinstance(consumer, ssa.Reduce):
    for d in consumer.shape:
      _forbid(d)
    for f in consumer.folds:
      if f.init is not None:
        _forbid(f.init)
      for sub in ir.walk_stmts(f.combine):
        for ex in ir.stmt_exprs(sub):
          _forbid(ex)
      _forbid(f.combined)
      for c in f.carries:
        if c.init is not None:
          _forbid(c.init)
        _forbid(c.combined)
    lv = _non_unit_vars(consumer.indices, consumer.shape)
    ld = {}
    _scan_block(consumer.pre, lv, True, False, False, False, ld)
    if consumer.where is not None:
      _scan_expr(consumer.where, lv, True, False, False, False, ld)
    _scan_block(consumer.body, lv, True, False, False, consumer.where is None and not consumer.pre, ld)
    for f in consumer.folds:
      _scan_expr(f.value, lv, True, False, False, consumer.where is None and not consumer.pre, ld)
      for c in f.carries:
        _scan_expr(c.value, lv, True, False, False, consumer.where is None and not consumer.pre, ld)
  elif isinstance(consumer, ssa.Expand):
    for d in consumer.shape:
      _forbid(d)
    lv_c = _non_unit_vars(consumer.indices, consumer.shape)
    ld_c: dict[int, set[int]] = {}
    _scan_block(consumer.count_body, lv_c, False, False, False, False, ld_c)
    if consumer.count_expr is not None:
      _scan_expr(consumer.count_expr, lv_c, False, False, False, False, ld_c)
    if consumer.keep_expr is not None:
      _scan_expr(consumer.keep_expr, lv_c, False, False, False, False, ld_c)
    lv_e = set(lv_c)
    if consumer.emit_index is not None:
      lv_e.add(consumer.emit_index.uid)
    ld_e = dict(ld_c)
    _scan_block(consumer.emit_body, lv_e, False, False, True, False, ld_e)
    for ee in consumer.emit_exprs:
      _scan_expr(ee, lv_e, False, False, True, False, ld_e)
  elif isinstance(consumer, ssa.Scatter):
    for d in consumer.shape:
      _forbid(d)
    for it in consumer.init_tensors:
      _forbid(it)
    if consumer.dest_size is not None:
      _forbid(consumer.dest_size)
    lv = _non_unit_vars(consumer.indices, consumer.shape)
    ld = {}
    _scan_block(consumer.body, lv, False, False, False, consumer.where is None, ld)
    if consumer.where is not None:
      _scan_expr(consumer.where, lv, False, False, False, False, ld)
    guarded = consumer.where is not None
    for dst in consumer.dests:
      _scan_expr(dst, lv, False, guarded, False, not guarded, ld)
    for u in consumer.updates:
      _scan_expr(u.value, lv, False, guarded, False, not guarded, ld)
      if u.fold is not None:
        if u.fold.init is not None:
          _forbid(u.fold.init)
        for sub in ir.walk_stmts(u.fold.combine):
          for ex in ir.stmt_exprs(sub):
            _forbid(ex)
        _forbid(u.fold.combined)
        for c in u.fold.carries:
          if c.init is not None:
            _forbid(c.init)
          _forbid(c.combined)
  elif isinstance(consumer, ssa.Recur):
    for d in consumer.shape:
      _forbid(d)
    if consumer.band is not None:
      _forbid(consumer.band)
    for e in consumer.initial:
      _forbid(e)
    for reg in consumer.init_regions:
      for sub in walk_ssa_stmts(reg.body):
        for ex in ssa_stmt_reads(sub):
          _forbid(ex)
      for v_e in reg.values:
        _forbid(v_e)
    if consumer.scan_fold is not None:
      f = consumer.scan_fold
      if f.init is not None:
        _forbid(f.init)
      for sub in ir.walk_stmts(f.combine):
        for ex in ir.stmt_exprs(sub):
          _forbid(ex)
      _forbid(f.combined)
      for c in f.carries:
        if c.init is not None:
          _forbid(c.init)
        _forbid(c.combined)
    lv = _non_unit_vars(consumer.indices, consumer.shape)
    ld = {}
    _scan_block(consumer.step_body, lv, False, False, False, True, ld)
    for nv in consumer.next_vals:
      _scan_expr(nv, lv, False, False, False, True, ld)
    if consumer.scan_fold is not None:
      _scan_expr(consumer.scan_fold.value, lv, False, False, False, True, ld)
      for c in consumer.scan_fold.carries:
        _scan_expr(c.value, lv, False, False, False, True, ld)
    _scan_block(consumer.scan_emit, lv, False, False, False, False, dict(ld))
  else:
    return False, []

  return valid, sites


def _coords_is_index_bijection(coords: tuple[ir.Expr, ...], indices: tuple[ir.Var, ...]) -> bool:
  if len(coords) != len(indices):
    return False
  idx_uids = {v.uid for v in indices}
  seen: set[int] = set()
  for c in coords:
    if not isinstance(c, ir.Var) or c.uid not in idx_uids or c.uid in seen:
      return False
    seen.add(c.uid)
  return len(seen) == len(indices)


_VF_INLINE_NODE_LIMIT = 6


def _ssa_expr_exceeds_nodes(e: ir.Expr, limit: int = _VF_INLINE_NODE_LIMIT) -> bool:
  """True iff expression tree ``e`` has strictly more than ``limit`` AST nodes (bounded walk)."""
  n = 0
  stack = [e]
  while stack:
    cur = stack.pop()
    n += 1
    if n > limit:
      return True
    if isinstance(cur, ir.Prim):
      stack.extend(cur.args)
    elif isinstance(cur, ir.Cast):
      stack.append(cur.arg)
    elif isinstance(cur, TensorGet):
      stack.extend(cur.coords)
    elif isinstance(cur, ir.Load):
      stack.append(cur.index)
    elif isinstance(cur, ir.RtCall):
      stack.extend(cur.args)
  return False


def _rewrite_expr_inline_map(
  e: ir.Expr,
  res_index: dict[int, int],
  prod: ssa.Map,
  emitted: list[ssa.Stmt],
  counter: list[int],
  shared_vals: dict[int, ssa.Val] | None = None,
  *,
  conditional: bool = False,
) -> ir.Expr:
  if isinstance(e, TensorGet):
    new_coords = tuple(
      _rewrite_expr_inline_map(c, res_index, prod, emitted, counter, shared_vals, conditional=conditional)
      for c in e.coords
    )
    if e.tensor.uid in res_index:
      if shared_vals is not None and e.tensor.uid in shared_vals:
        return shared_vals[e.tensor.uid]
      r_idx = res_index[e.tensor.uid]
      counter[0] += 1
      vm: dict[int, ir.Expr] = {iv.uid: coord for iv, coord in zip(prod.indices, new_coords)}
      sm: dict[int, ir.Expr] = {}
      cloned_body = clone_ssa_block(prod.body, vm, sm, suffix=f"_vf{counter[0]}")
      emitted.extend(cloned_body)
      y_expr = subst_ssa_expr(prod.yields[r_idx], vm, sm)
      r_val = prod.results[r_idx]
      y_cast = _cast_if_needed_ssa(y_expr, r_val.dtype)
      if not conditional and _ssa_expr_exceeds_nodes(y_cast):
        elem_v = ssa.Val(f"{r_val.name}_vf{counter[0]}", r_val.dtype)
        emitted.append(ssa.Const(elem_v, y_cast))
        return elem_v
      return y_cast
    if all(x is y for x, y in zip(new_coords, e.coords)):
      return e
    return TensorGet(e.tensor, new_coords)
  if isinstance(e, (ir.Const, ir.Var, ir.Null, ssa.Val)):
    return e
  if isinstance(e, ir.Prim):
    if e.op in ("select", "and", "or"):
      args = tuple(
        _rewrite_expr_inline_map(
          a, res_index, prod, emitted, counter, shared_vals, conditional=(conditional or idx_a > 0)
        )
        for idx_a, a in enumerate(e.args)
      )
    else:
      args = tuple(
        _rewrite_expr_inline_map(a, res_index, prod, emitted, counter, shared_vals, conditional=conditional)
        for a in e.args
      )
    return e if all(x is y for x, y in zip(args, e.args)) else ir.Prim(e.op, args, e.type)
  if isinstance(e, ir.Cast):
    arg = _rewrite_expr_inline_map(e.arg, res_index, prod, emitted, counter, shared_vals, conditional=conditional)
    return e if arg is e.arg else ir.Cast(arg, e.type)
  if isinstance(e, ir.Load):
    idx = _rewrite_expr_inline_map(e.index, res_index, prod, emitted, counter, shared_vals, conditional=conditional)
    return e if idx is e.index else ir.Load(e.buf, idx)
  if isinstance(e, ir.RtCall):
    args = tuple(
      _rewrite_expr_inline_map(a, res_index, prod, emitted, counter, shared_vals, conditional=conditional)
      for a in e.args
    )
    return e if all(x is y for x, y in zip(args, e.args)) else ir.RtCall(e.name, args, e.type, e.pure)
  return e


def _inline_map_in_block(
  block: list[ssa.Stmt],
  res_index: dict[int, int],
  prod: ssa.Map,
  counter: list[int],
  shared_vals: dict[int, ssa.Val] | None = None,
) -> None:
  out: list[ssa.Stmt] = []
  for s in block:
    if isinstance(s, ssa.Const):
      pre: list[ssa.Stmt] = []
      s.value = _rewrite_expr_inline_map(s.value, res_index, prod, pre, counter, shared_vals)
      out.extend(pre)
      out.append(s)
    elif isinstance(s, ssa.StopGrad):
      pre = []
      s.value = _rewrite_expr_inline_map(s.value, res_index, prod, pre, counter, shared_vals)
      out.extend(pre)
      out.append(s)
    elif isinstance(s, ssa.Check):
      pre = []
      s.cond = _rewrite_expr_inline_map(s.cond, res_index, prod, pre, counter, shared_vals)
      s.args = tuple(_rewrite_expr_inline_map(a, res_index, prod, pre, counter, shared_vals) for a in s.args)
      out.extend(pre)
      out.append(s)
    elif isinstance(s, ssa.If):
      pre = []
      s.cond = _rewrite_expr_inline_map(s.cond, res_index, prod, pre, counter, shared_vals)
      out.extend(pre)
      _inline_map_in_block(s.then, res_index, prod, counter, shared_vals)
      _inline_map_in_block(s.orelse, res_index, prod, counter, shared_vals)
      new_phis: list[ssa.Phi] = []
      for p in s.phis:
        tpre: list[ssa.Stmt] = []
        ntv = _rewrite_expr_inline_map(p.then_val, res_index, prod, tpre, counter, shared_vals)
        s.then.extend(tpre)
        epre: list[ssa.Stmt] = []
        nev = _rewrite_expr_inline_map(p.else_val, res_index, prod, epre, counter, shared_vals)
        s.orelse.extend(epre)
        new_phis.append(ssa.Phi(p.result, ntv, nev))
      s.phis = tuple(new_phis)
      out.append(s)
    elif isinstance(s, ssa.Map):
      _inline_map_in_block(s.body, res_index, prod, counter, shared_vals)
      new_yields: list[ir.Expr] = []
      for y in s.yields:
        pre = []
        ny = _rewrite_expr_inline_map(y, res_index, prod, pre, counter, shared_vals)
        s.body.extend(pre)
        new_yields.append(ny)
      s.yields = tuple(new_yields)
      out.append(s)
    elif isinstance(s, ssa.Reduce):
      _inline_map_in_block(s.pre, res_index, prod, counter, shared_vals)
      if s.where is not None:
        pre = []
        s.where = _rewrite_expr_inline_map(s.where, res_index, prod, pre, counter, shared_vals)
        s.pre.extend(pre)
      _inline_map_in_block(s.body, res_index, prod, counter, shared_vals)
      new_folds: list[ir.Fold] = []
      for f in s.folds:
        pre = []
        nfv = _rewrite_expr_inline_map(f.value, res_index, prod, pre, counter, shared_vals)
        s.body.extend(pre)
        new_carries: list[ir.Carry] = []
        for c in f.carries:
          cpre: list[ssa.Stmt] = []
          ncv = _rewrite_expr_inline_map(c.value, res_index, prod, cpre, counter, shared_vals)
          s.body.extend(cpre)
          new_carries.append(ir.Carry(c.result, ncv, c.a, c.b, c.combined, c.init))
        new_folds.append(ir.Fold(f.result, nfv, f.a, f.b, f.combine, f.combined, f.init, f.op, f.empty, new_carries))
      s.folds = tuple(new_folds)
      out.append(s)
    else:
      out.append(s)
  block[:] = out


def _inline_map_into_consumer(
  consumer: ssa.Stmt,
  prod: ssa.Map,
  sites: list[_VerticalUseInfo],
  counter: list[int],
) -> None:
  res_index = {r.uid: idx for idx, r in enumerate(prod.results)}

  # Fast path: when every use is in top-level straight-line scope of consumer with identical
  # coordinate expressions referencing only consumer's own loop indices (e.g. y[i] * y[i]),
  # hoist ONE clone of prod.body + ssa.Const(elem_k, yield_k) to avoid recomputation!
  shared_vals: dict[int, ssa.Val] | None = None
  hoisted_prefix: list[ssa.Stmt] = []
  if len(sites) > 1 and all(st.in_top_straight_line for st in sites):
    c0 = sites[0].coords
    if all(len(st.coords) == len(c0) and all(_same_ssa_expr(a, b) for a, b in zip(st.coords, c0)) for st in sites[1:]):
      # Only hoist to start of consumer body if coords depend solely on consumer's loop indices / outer vals
      consumer_body = consumer.step_body if isinstance(consumer, ssa.Recur) else consumer.body  # type: ignore[union-attr]
      local_def_uids = _stmt_all_defined_ssa_uids_in_block(consumer_body)
      if not any(_expr_uses_ssa_uids(c, local_def_uids) for c in c0):
        counter[0] += 1
        vm: dict[int, ir.Expr] = {iv.uid: coord for iv, coord in zip(prod.indices, c0)}
        sm: dict[int, ir.Expr] = {}
        hoisted_prefix.extend(clone_ssa_block(prod.body, vm, sm, suffix=f"_vf{counter[0]}"))
        shared_vals = {}
        used_r_idxs = sorted({st.result_idx for st in sites})
        for r_idx in used_r_idxs:
          r_val = prod.results[r_idx]
          elem_v = ssa.Val(f"{r_val.name}_vf{counter[0]}", r_val.dtype)
          y_expr = _cast_if_needed_ssa(subst_ssa_expr(prod.yields[r_idx], vm, sm), r_val.dtype)
          hoisted_prefix.append(ssa.Const(elem_v, y_expr))
          shared_vals[r_val.uid] = elem_v

  if isinstance(consumer, ssa.Map):
    _inline_map_in_block(consumer.body, res_index, prod, counter, shared_vals)
    new_yields: list[ir.Expr] = []
    for y in consumer.yields:
      pre: list[ssa.Stmt] = []
      ny = _rewrite_expr_inline_map(y, res_index, prod, pre, counter, shared_vals)
      consumer.body.extend(pre)
      new_yields.append(ny)
    consumer.yields = tuple(new_yields)
    if hoisted_prefix:
      consumer.body[:0] = hoisted_prefix
  elif isinstance(consumer, ssa.Reduce):
    _inline_map_in_block(consumer.pre, res_index, prod, counter, shared_vals)
    if consumer.where is not None:
      pre = []
      consumer.where = _rewrite_expr_inline_map(consumer.where, res_index, prod, pre, counter, shared_vals)
      consumer.pre.extend(pre)
    _inline_map_in_block(consumer.body, res_index, prod, counter, shared_vals)
    new_folds: list[ir.Fold] = []
    for f in consumer.folds:
      pre = []
      nfv = _rewrite_expr_inline_map(f.value, res_index, prod, pre, counter, shared_vals)
      consumer.body.extend(pre)
      new_carries: list[ir.Carry] = []
      for c in f.carries:
        cpre: list[ssa.Stmt] = []
        ncv = _rewrite_expr_inline_map(c.value, res_index, prod, cpre, counter, shared_vals)
        consumer.body.extend(cpre)
        new_carries.append(ir.Carry(c.result, ncv, c.a, c.b, c.combined, c.init))
      new_folds.append(ir.Fold(f.result, nfv, f.a, f.b, f.combine, f.combined, f.init, f.op, f.empty, new_carries))
    consumer.folds = tuple(new_folds)
    if hoisted_prefix:
      consumer.body[:0] = hoisted_prefix
  elif isinstance(consumer, ssa.Expand):
    _inline_map_in_block(consumer.count_body, res_index, prod, counter, shared_vals)
    if consumer.count_expr is not None:
      pre = []
      consumer.count_expr = _rewrite_expr_inline_map(consumer.count_expr, res_index, prod, pre, counter, shared_vals)
      consumer.count_body.extend(pre)
    if consumer.keep_expr is not None:
      pre = []
      consumer.keep_expr = _rewrite_expr_inline_map(consumer.keep_expr, res_index, prod, pre, counter, shared_vals)
      consumer.count_body.extend(pre)
    _inline_map_in_block(consumer.emit_body, res_index, prod, counter, shared_vals)
    new_emits: list[ir.Expr] = []
    for ee in consumer.emit_exprs:
      pre = []
      nee = _rewrite_expr_inline_map(ee, res_index, prod, pre, counter, shared_vals)
      consumer.emit_body.extend(pre)
      new_emits.append(nee)
    consumer.emit_exprs = tuple(new_emits)
  elif isinstance(consumer, ssa.Scatter):
    _inline_map_in_block(consumer.body, res_index, prod, counter, shared_vals)
    if consumer.where is not None:
      pre = []
      consumer.where = _rewrite_expr_inline_map(consumer.where, res_index, prod, pre, counter, shared_vals)
      consumer.body.extend(pre)
    new_dests: list[ir.Expr] = []
    for d in consumer.dests:
      pre = []
      nd = _rewrite_expr_inline_map(d, res_index, prod, pre, counter, shared_vals)
      consumer.body.extend(pre)
      new_dests.append(nd)
    consumer.dests = tuple(new_dests)
    new_updates: list[ssa.ScatterUpdate] = []
    for u in consumer.updates:
      pre = []
      nuv = _rewrite_expr_inline_map(u.value, res_index, prod, pre, counter, shared_vals)
      consumer.body.extend(pre)
      new_updates.append(ssa.ScatterUpdate(nuv, u.op, u.fold, u.associative, u.commutative))
    consumer.updates = tuple(new_updates)
    if hoisted_prefix:
      consumer.body[:0] = hoisted_prefix
  elif isinstance(consumer, ssa.Recur):
    _inline_map_in_block(consumer.step_body, res_index, prod, counter, shared_vals)
    new_nexts: list[ir.Expr] = []
    for nv in consumer.next_vals:
      pre = []
      nnv = _rewrite_expr_inline_map(nv, res_index, prod, pre, counter, shared_vals)
      consumer.step_body.extend(pre)
      new_nexts.append(nnv)
    consumer.next_vals = tuple(new_nexts)
    if consumer.scan_fold is not None:
      f = consumer.scan_fold
      pre = []
      nfv = _rewrite_expr_inline_map(f.value, res_index, prod, pre, counter, shared_vals)
      consumer.step_body.extend(pre)
      new_carries = []
      for c in f.carries:
        cpre = []
        ncv = _rewrite_expr_inline_map(c.value, res_index, prod, cpre, counter, shared_vals)
        consumer.step_body.extend(cpre)
        new_carries.append(ir.Carry(c.result, ncv, c.a, c.b, c.combined, c.init))
      consumer.scan_fold = ir.Fold(f.result, nfv, f.a, f.b, f.combine, f.combined, f.init, f.op, f.empty, new_carries)
    _inline_map_in_block(consumer.scan_emit, res_index, prod, counter, shared_vals)
    if hoisted_prefix:
      consumer.step_body[:0] = hoisted_prefix


def _stmt_all_defined_ssa_uids_in_block(block: list[ssa.Stmt]) -> set[int]:
  return {v.uid for sub in walk_ssa_stmts(block) for v in ssa_stmt_defs(sub)}


def _count_uses_in_stmt(stmt: ssa.Stmt, target_uids: set[int]) -> dict[int, int]:
  counts: dict[int, int] = {uid: 0 for uid in target_uids}
  for sub in walk_ssa_stmts([stmt]):
    for e in ssa_stmt_reads(sub):
      for n in walk_ssa_expr(e):
        if isinstance(n, ssa.Val) and n.uid in counts:
          counts[n.uid] += 1
  return counts


def ssa_fuse_vertical(fn: ssa.Function) -> bool:
  """Fuse single-use pure unordered ``ssa.Map`` producers into downstream ``Map``,
  ``Reduce``, ``Expand``, ``Scatter``, and ``Recur`` consumers in place."""
  result_uids = _collect_fn_result_uids(fn)
  any_changed = False
  counter = [0]

  def _fuse_block(block: list[ssa.Stmt], use_counts: dict[int, int]) -> bool:
    changed = False
    # First recurse into nested blocks
    for st in block:
      for sub in ssa_sub_blocks(st):
        if _fuse_block(sub, use_counts):
          changed = True

    i = 0
    while i < len(block):
      prod = block[i]
      if (
        isinstance(prod, ssa.Map)
        and prod.results
        and len(prod.results) == len(prod.yields)
        and ssa_map_is_pure(prod)
        and all(r.is_tensor and r.uid not in result_uids for r in prod.results)
      ):
        res_uids = {r.uid for r in prod.results}
        total_uses = {uid: use_counts.get(uid, 0) for uid in res_uids}
        if sum(total_uses.values()) > 0:
          # Find the single downstream core-op consumer in this block
          cons_pos = -1
          blocked = False
          for j in range(i + 1, len(block)):
            cand = block[j]
            if _stmt_is_memory_barrier(cand):
              blocked = True
              break
            c_counts = _count_uses_in_stmt(cand, res_uids)
            if sum(c_counts.values()) > 0:
              if isinstance(cand, ssa.CORE_SSA_OPS) and all(c_counts[uid] == total_uses[uid] for uid in res_uids):
                cons_pos = j
              break
          if cons_pos > i and not blocked:
            cons = block[cons_pos]
            ok, sites = _analyze_consumer_uses(cons, prod)
            if ok and sites:
              prod_has_inner = _has_inner_op(prod.body)
              prod_cost = ssa_map_cost(prod)
              any_amp = any(st.amplified for st in sites)
              any_in_red = any(st.in_reduce for st in sites)
              any_guarded_sc = any(st.in_scatter_guarded for st in sites)
              n_sites = len(sites)

              can_fuse = True
              # Guard 1: Don't hoist non-empty prod.body before Scatter.where
              if any_guarded_sc and prod.body:
                can_fuse = False

              # Guard 2: Filter (Expand is_filter=True) runs count_body twice; only inline straight-line maps
              if (
                isinstance(cons, ssa.Expand)
                and cons.is_filter
                and (prod_has_inner or any(isinstance(t, ssa.If) for t in walk_ssa_stmts(prod.body)))
              ):
                can_fuse = False

              # Guard 3: Producer with nested ops (e.g. Map(Reduce)):
              # Only allow 1-to-1 same-rank non-amplified epilogue fusion into a plain ssa.Map!
              if prod_has_inner:
                if (
                  not isinstance(cons, ssa.Map)
                  or _has_inner_op(cons.body)
                  or len(prod.results) != 1
                  or any_amp
                  or not all(
                    st.in_top_straight_line and _coords_is_index_bijection(st.coords, cons.indices) for st in sites
                  )
                ):
                  can_fuse = False
              else:
                # Pure pointwise producer (no nested operators)
                if any_amp:
                  # Never amplify into a reduction / contraction (protects GEMM & layout copies)
                  if any_in_red or any(isinstance(sub, ssa.Reduce) for sub in walk_ssa_stmts([cons])):
                    can_fuse = False
                  elif any(st.in_expand_emit for st in sites):
                    can_fuse = False
                  elif prod_cost > CHEAP_FUSE_COST or n_sites > MAX_POINTWISE_FANOUT:
                    can_fuse = False
                elif n_sites > 1:
                  # Check if all uses share identical straight-line coords (evaluated once)
                  c0 = sites[0].coords
                  same_top_coords = all(
                    st.in_top_straight_line
                    and len(st.coords) == len(c0)
                    and all(_same_ssa_expr(a, b) for a, b in zip(st.coords, c0))
                    for st in sites[1:]
                  )
                  if not same_top_coords and (prod_cost > CHEAP_FUSE_COST or n_sites > MAX_POINTWISE_FANOUT):
                    can_fuse = False

              if can_fuse:
                _inline_map_into_consumer(cons, prod, sites, counter)
                del block[i]
                changed = True
                # Recompute use counts for subsequent fusions in this block
                use_counts.clear()
                use_counts.update(count_ssa_uses(fn))
                continue
      i += 1
    return changed

  while True:
    use_counts = count_ssa_uses(fn)
    if not _fuse_block(fn.body, use_counts):
      break
    any_changed = True
  return any_changed


# ---------------------------------------------------------------------------
# 3. Value-SSA Sibling Fusion: ssa_fuse_siblings
# ---------------------------------------------------------------------------


def _reduce_body_is_pure_for_sibling(red: ssa.Reduce) -> bool:
  for st in walk_ssa_stmts([*red.pre, *red.body]):
    if isinstance(st, (ssa.Const, ssa.StopGrad)):
      for e in ssa_stmt_reads(st):
        for n in walk_ssa_expr(e):
          if isinstance(n, ir.RtCall) and not n.pure:
            return False
    elif isinstance(st, ssa.If):
      for e in ssa_stmt_reads(st):
        for n in walk_ssa_expr(e):
          if isinstance(n, ir.RtCall) and not n.pure:
            return False
    else:
      return False
  return True


def _reduces_have_matching_where(r1: ssa.Reduce, r2: ssa.Reduce) -> bool:
  if r1.where is None and r2.where is None:
    return not r1.pre and not r2.pre
  if r1.where is None or r2.where is None:
    return False
  if len(r1.indices) != len(r2.indices):
    return False
  # Inline pure ssa.Const definitions inside pre to compare effective where expressions
  if any(not isinstance(st, ssa.Const) for st in r1.pre) or any(not isinstance(st, ssa.Const) for st in r2.pre):
    return False
  d1 = {st.result.uid: st.value for st in r1.pre if isinstance(st, ssa.Const)}
  d2 = {st.result.uid: st.value for st in r2.pre if isinstance(st, ssa.Const)}

  def _inline_pre(e: ir.Expr, defs: dict[int, ir.Expr], seen: frozenset[int] = frozenset()) -> ir.Expr:
    if isinstance(e, ssa.Val) and e.uid in defs and e.uid not in seen:
      return _inline_pre(defs[e.uid], defs, seen | {e.uid})
    if isinstance(e, TensorGet):
      return TensorGet(e.tensor, tuple(_inline_pre(c, defs, seen) for c in e.coords))
    if isinstance(e, ir.Prim):
      return ir.Prim(e.op, tuple(_inline_pre(a, defs, seen) for a in e.args), e.type)
    if isinstance(e, ir.Cast):
      return ir.Cast(_inline_pre(e.arg, defs, seen), e.type)
    if isinstance(e, ir.RtCall):
      return ir.RtCall(e.name, tuple(_inline_pre(a, defs, seen) for a in e.args), e.type, e.pure)
    return e

  w1 = _inline_pre(r1.where, d1)
  w2_raw = _inline_pre(r2.where, d2)
  vm = {v2.uid: v1 for v1, v2 in zip(r1.indices, r2.indices)}
  w2 = subst_ssa_expr(w2_raw, vm, {})
  return _same_ssa_expr(w1, w2)


def _remap_fold_for_sibling(
  f: ir.Fold,
  body_vm: dict[int, ir.Expr],
  body_sm: dict[int, ir.Expr],
  suffix: str,
) -> ir.Fold:
  """Clone ``f`` for sibling absorption, keeping ``f.result`` and ``c.result`` intact."""
  cloned = _clone_fold(f, {}, {}, body_vm, body_sm, suffix)
  new_carries = [
    ir.Carry(
      result=orig_c.result,
      value=cl_c.value,
      a=cl_c.a,
      b=cl_c.b,
      combined=cl_c.combined,
      init=cl_c.init,
    )
    for orig_c, cl_c in zip(f.carries, cloned.carries)
  ]
  return ir.Fold(
    result=f.result,
    value=cloned.value,
    a=cloned.a,
    b=cloned.b,
    combine=cloned.combine,
    combined=cloned.combined,
    init=cloned.init,
    op=f.op,
    empty=f.empty,
    carries=new_carries,
  )


def _fold_init_matches_proven_identity(f: ir.Fold) -> bool:
  if f.init is None or f.carries:
    return False
  laws = classify_fold_laws(f)
  if len(laws) != 1 or not laws[0].associative or laws[0].identity is None:
    return False
  return _init_matches_neutral(f.init, laws[0].identity[0])


def _reduces_seed_compatible(r1: ssa.Reduce, r2: ssa.Reduce) -> tuple[bool, bool]:
  """Return ``(compatible, normalize_to_unseeded)`` for fusing two sibling ``ssa.Reduce``s.

  Lowering requires every fold inside a single ``Reduce`` to agree on ``init is None``.
  A seeded reduction whose folds all start at their proven algebraic identity can fuse
  with an unseeded reduction that raises on empty input (normalizing all folds to
  ``init=None`` when ``where is None``).
  """
  s1 = all(f.init is not None for f in r1.folds)
  u1 = all(f.init is None for f in r1.folds)
  s2 = all(f.init is not None for f in r2.folds)
  u2 = all(f.init is None for f in r2.folds)
  if not ((s1 or u1) and (s2 or u2)):
    return False, False
  if s1 == s2:
    return True, False
  if r1.where is not None or r2.where is not None:
    return False, False
  seeded_r, unseeded_r = (r1, r2) if s1 else (r2, r1)
  if not any(f.empty is not None for f in unseeded_r.folds):
    return False, False
  if not all(_fold_init_matches_proven_identity(f) for f in seeded_r.folds):
    return False, False
  return True, True


def ssa_fuse_siblings(fn: ssa.Function) -> bool:
  """Fuse independent same-shape sibling ``ssa.Map``s into a single multi-output ``ssa.Map``
  and independent same-shape, same-mask sibling ``ssa.Reduce``s into a single multi-fold ``ssa.Reduce``."""
  _, _, _, _, same_shape = _make_dim_resolver(fn)
  counter = [0]

  def _fuse_block(block: list[ssa.Stmt]) -> bool:
    changed = False
    for st in block:
      for sub in ssa_sub_blocks(st):
        if _fuse_block(sub):
          changed = True

    out: list[ssa.Stmt] = []
    k = 0
    while k < len(block):
      s = block[k]
      k += 1

      # ---- Sibling ssa.Map + ssa.Map --------------------------------------
      if isinstance(s, ssa.Map) and ssa_map_is_pure(s) and not _has_inner_op(s.body):
        cur_map = s
        sunk: list[ssa.Stmt] = []
        sunk_defs = _stmt_all_defined_ssa_uids(cur_map)
        while True:
          hoist: list[ssa.Stmt] = []
          sink_more: list[ssa.Stmt] = []
          sink_defs = set(sunk_defs)
          j = k
          while j < len(block):
            t = block[j]
            if isinstance(t, ssa.Const) and _is_pure_scalar_expr(t.value):
              if _stmt_uses_ssa_uids(t, sink_defs):
                sink_more.append(t)
                sink_defs.add(t.result.uid)
              else:
                hoist.append(t)
              j += 1
            else:
              break
          nxt = block[j] if j < len(block) else None
          if (
            isinstance(nxt, ssa.Map)
            and ssa_map_is_pure(nxt)
            and not _has_inner_op(nxt.body)
            and same_shape(cur_map.shape, nxt.shape)
            and not _stmt_uses_ssa_uids(nxt, sink_defs)
          ):
            # Enforce GPU buffer count cap
            in_uids = {v.uid for v in collect_external_tensor_reads(cur_map)} | {
              v.uid for v in collect_external_tensor_reads(nxt)
            }
            if len(in_uids) + len(cur_map.results) + len(nxt.results) <= MAX_SIBLING_TENSORS:
              counter[0] += 1
              vm: dict[int, ir.Expr] = {v2.uid: v1 for v1, v2 in zip(cur_map.indices, nxt.indices)}
              sm: dict[int, ir.Expr] = {}
              c_body = clone_ssa_block(nxt.body, vm, sm, suffix=f"_sm{counter[0]}")
              c_yields = tuple(subst_ssa_expr(y, vm, sm) for y in nxt.yields)
              cur_map = ssa.Map(
                shape=cur_map.shape,
                indices=cur_map.indices,
                body=[*cur_map.body, *c_body],
                results=(*cur_map.results, *nxt.results),
                yields=(*cur_map.yields, *c_yields),
                ordered=False,
                parallel=cur_map.parallel and nxt.parallel,
                schedule_hint=cur_map.schedule_hint or nxt.schedule_hint,
                op_schedule=cur_map.op_schedule if cur_map.op_schedule == nxt.op_schedule else None,
                loc=cur_map.loc,
              )
              out.extend(hoist)
              sunk.extend(sink_more)
              sunk_defs = sink_defs | _stmt_all_defined_ssa_uids(nxt)
              k = j + 1
              changed = True
              continue
          break
        out.append(cur_map)
        out.extend(sunk)
        continue

      # ---- Sibling ssa.Reduce + ssa.Reduce --------------------------------
      if isinstance(s, ssa.Reduce) and _reduce_body_is_pure_for_sibling(s):
        cur_red = s
        cur_assoc = all(_fold_is_associative(f)[0] for f in cur_red.folds)
        sunk = []
        sunk_defs = _stmt_all_defined_ssa_uids(cur_red)
        while True:
          hoist = []
          sink_more = []
          sink_defs = set(sunk_defs)
          j = k
          while j < len(block):
            t = block[j]
            if isinstance(t, ssa.Const) and _is_pure_scalar_expr(t.value):
              if _stmt_uses_ssa_uids(t, sink_defs):
                sink_more.append(t)
                sink_defs.add(t.result.uid)
              else:
                hoist.append(t)
              j += 1
            else:
              break
          nxt = block[j] if j < len(block) else None
          if (
            isinstance(nxt, ssa.Reduce)
            and _reduce_body_is_pure_for_sibling(nxt)
            and same_shape(cur_red.shape, nxt.shape)
            and _reduces_have_matching_where(cur_red, nxt)
            and not _stmt_uses_ssa_uids(nxt, sink_defs)
          ):
            nxt_assoc = all(_fold_is_associative(f)[0] for f in nxt.folds)
            seed_ok, norm_unseeded = _reduces_seed_compatible(cur_red, nxt)
            in_uids = {v.uid for v in collect_external_tensor_reads(cur_red)} | {
              v.uid for v in collect_external_tensor_reads(nxt)
            }
            if cur_assoc == nxt_assoc and seed_ok and len(in_uids) <= MAX_SIBLING_TENSORS:
              counter[0] += 1
              vm = {v2.uid: v1 for v1, v2 in zip(cur_red.indices, nxt.indices)}
              sm = {}
              c_pre = clone_ssa_block(nxt.pre, vm, sm, suffix=f"_sr{counter[0]}")
              c_body = clone_ssa_block(nxt.body, vm, sm, suffix=f"_sr{counter[0]}")
              c_folds = tuple(_remap_fold_for_sibling(f, vm, sm, f"_sr{counter[0]}") for f in nxt.folds)
              # Keep only cloned nxt.pre statements actually referenced by c_body or c_folds
              used_pre_uids: set[int] = set()
              for st in walk_ssa_stmts(c_body):
                for ex in ssa_stmt_reads(st):
                  for n in walk_ssa_expr(ex):
                    if isinstance(n, ssa.Val):
                      used_pre_uids.add(n.uid)
              for fl in c_folds:
                for ex in (fl.value, *(cy.value for cy in fl.carries)):
                  for n in walk_ssa_expr(ex):
                    if isinstance(n, ssa.Val):
                      used_pre_uids.add(n.uid)
              kept_c_pre: list[ssa.Stmt] = []
              for st in reversed(c_pre):
                if any(v.uid in used_pre_uids for v in ssa_stmt_defs(st)):
                  kept_c_pre.append(st)
                  for ex in ssa_stmt_reads(st):
                    for n in walk_ssa_expr(ex):
                      if isinstance(n, ssa.Val):
                        used_pre_uids.add(n.uid)
              kept_c_pre.reverse()
              merged_folds = (*cur_red.folds, *c_folds)
              if norm_unseeded:
                merged_folds = tuple(
                  ir.Fold(
                    result=f.result,
                    value=f.value,
                    a=f.a,
                    b=f.b,
                    combine=f.combine,
                    combined=f.combined,
                    init=None,
                    op=f.op,
                    empty=f.empty,
                    carries=f.carries,
                  )
                  for f in merged_folds
                )
              cur_red = ssa.Reduce(
                shape=cur_red.shape,
                indices=cur_red.indices,
                folds=merged_folds,
                body=[*cur_red.body, *c_body],
                results=(*cur_red.results, *nxt.results),
                where=cur_red.where,
                pre=[*cur_red.pre, *kept_c_pre],
                parallel=cur_red.parallel and nxt.parallel,
                schedule_hint=cur_red.schedule_hint or nxt.schedule_hint,
                op_schedule=cur_red.op_schedule if cur_red.op_schedule == nxt.op_schedule else None,
                loc=cur_red.loc,
              )
              out.extend(hoist)
              sunk.extend(sink_more)
              sunk_defs = sink_defs | _stmt_all_defined_ssa_uids(nxt)
              k = j + 1
              changed = True
              continue
          break
        out.append(cur_red)
        out.extend(sunk)
        continue

      out.append(s)

    if changed:
      block[:] = out
    return changed

  return _fuse_block(fn.body)


# ---------------------------------------------------------------------------
# 4. Value-SSA Algebraic Reassociation: ssa_algebraic_reassociate
# ---------------------------------------------------------------------------


def _inline_local_ssa_consts(
  e: ir.Expr,
  defs: dict[int, ir.Expr],
  seen: frozenset[int] = frozenset(),
) -> ir.Expr:
  if isinstance(e, ssa.Val) and e.uid in defs and e.uid not in seen:
    return _inline_local_ssa_consts(defs[e.uid], defs, seen | {e.uid})
  if isinstance(e, TensorGet):
    return TensorGet(e.tensor, tuple(_inline_local_ssa_consts(c, defs, seen) for c in e.coords))
  if isinstance(e, ir.Prim):
    return ir.Prim(e.op, tuple(_inline_local_ssa_consts(a, defs, seen) for a in e.args), e.type)
  if isinstance(e, ir.Cast):
    return ir.Cast(_inline_local_ssa_consts(e.arg, defs, seen), e.type)
  if isinstance(e, ir.Load):
    return ir.Load(e.buf, _inline_local_ssa_consts(e.index, defs, seen))
  if isinstance(e, ir.RtCall):
    return ir.RtCall(e.name, tuple(_inline_local_ssa_consts(a, defs, seen) for a in e.args), e.type, e.pure)
  return e


def _abstract_ssa_to_ir_vars(
  e: ir.Expr,
  placeholder_var: ir.Var,
  placeholder_target: ir.Expr,
  param_map: dict[int, ir.Var],
  reverse_map: dict[int, ir.Expr],
) -> ir.Expr | None:
  """Replace ``placeholder_target`` with ``placeholder_var`` and any SSA ``Val``
  references with fresh symbolic ``ir.Var`` parameters for ``infer_homomorphism_ir``."""
  if e is placeholder_target:
    return placeholder_var
  if isinstance(e, ssa.Val):
    if not isinstance(e.ty, ScalarType):
      return None
    pv = param_map.get(e.uid)
    if pv is None:
      pv = ir.Var(f"ssa_p_{len(param_map)}", e.ty)
      param_map[e.uid] = pv
      reverse_map[pv.uid] = e
    return pv
  if isinstance(e, (ir.Const, ir.Var)):
    return e
  if isinstance(e, ir.Prim):
    new_args: list[ir.Expr] = []
    for a in e.args:
      na = _abstract_ssa_to_ir_vars(a, placeholder_var, placeholder_target, param_map, reverse_map)
      if na is None:
        return None
      new_args.append(na)
    return ir.Prim(e.op, tuple(new_args), e.type)
  if isinstance(e, ir.Cast):
    na = _abstract_ssa_to_ir_vars(e.arg, placeholder_var, placeholder_target, param_map, reverse_map)
    return None if na is None else ir.Cast(na, e.type)
  if isinstance(e, ir.RtCall) and e.pure:
    new_args = []
    for a in e.args:
      na = _abstract_ssa_to_ir_vars(a, placeholder_var, placeholder_target, param_map, reverse_map)
      if na is None:
        return None
      new_args.append(na)
    return ir.RtCall(e.name, tuple(new_args), e.type, True)
  return None


def _is_multi_tensor_contraction_map(m: ssa.Map, inner_red: ssa.Reduce) -> bool:
  """True when ``m`` is a rank >= 2 multi-tensor bilinear contraction (e.g. ``A @ B``)
  that should stay intact for downstream contraction-marginal pushdown / tiled BLAS."""
  if len(m.shape) < 2:
    return False
  ext_tensors = collect_external_tensor_reads(inner_red)
  return len(ext_tensors) >= 2


def _try_flatten_direct_nested_reduce(red: ssa.Reduce, counter: list[int]) -> ssa.Reduce | None:
  """Flatten directly nested ``ssa.Reduce(..., body=[..., inner_red, ...])`` when combiners match."""
  if red.where is not None or red.pre or len(red.folds) != 1 or red.folds[0].carries:
    return None
  fold_out = red.folds[0]

  inner_pos: int | None = None
  for k, st in enumerate(red.body):
    if isinstance(st, ssa.Reduce):
      if inner_pos is not None:
        return None
      inner_pos = k
    elif isinstance(st, ssa.Const):
      if not all(not (isinstance(n, ir.RtCall) and not n.pure) for n in walk_ssa_expr(st.value)):
        return None
    else:
      return None
  if inner_pos is None:
    return None

  inner = red.body[inner_pos]
  assert isinstance(inner, ssa.Reduce)
  if inner.where is not None or inner.pre or len(inner.folds) != 1 or inner.folds[0].carries:
    return None
  fold_in = inner.folds[0]

  # Rectangular nesting: inner.shape must not depend on outer indices or outer body defs
  outer_idx_uids = {v.uid for v in red.indices}
  outer_body_defs = _stmt_all_defined_ssa_uids_in_block(red.body)
  if any(_expr_uses_var_uids(d, outer_idx_uids) or _expr_uses_ssa_uids(d, outer_body_defs) for d in inner.shape):
    return None

  elt = fold_out.result.type
  equiv, monoid_law = folds_equivalent_ir(fold_in, fold_out, elt)
  if not equiv or monoid_law is None:
    return None

  # Check neutral init soundness
  id_val = monoid_law.identity[0] if monoid_law.identity else None
  if (fold_in.init is None) != (fold_out.init is None):
    return None
  if not (_init_matches_neutral(fold_in.init, id_val) and _init_matches_neutral(fold_out.init, id_val)):
    return None

  # Verify outer fold value is either directly inner.results[0] or a proven same-monoid homomorphism
  r_in = inner.results[0]
  outer_defs = {st.result.uid: st.value for st in red.body if isinstance(st, ssa.Const)}
  val_out = _inline_local_ssa_consts(fold_out.value, outer_defs)
  if not _expr_uses_ssa_uids(val_out, {r_in.uid}):
    return None
  if val_out is not r_in:
    x_var = ir.Var("fl_x", elt)
    pmap: dict[int, ir.Var] = {}
    rmap: dict[int, ir.Expr] = {}
    abs_f = _abstract_ssa_to_ir_vars(val_out, x_var, r_in, pmap, rmap)
    if abs_f is None:
      return None
    hom = infer_homomorphism_ir(abs_f, x_var, fold_in, fold_out, elt, elt)
    if hom is None or hom.exactness == Exactness.APPROX:
      return None
    if fold_in.init is not None and not hom.preserves_identity:
      return None

  # Flatten inner into outer!
  counter[0] += 1
  inner_vm: dict[int, ir.Expr] = {}
  inner_sm: dict[int, ir.Expr] = {}
  new_inner_indices = tuple(ir.Var(f"{v.name}_fl{counter[0]}", v.type) for v in inner.indices)
  for old_v, new_v in zip(inner.indices, new_inner_indices):
    inner_vm[old_v.uid] = new_v
  cloned_inner_body = clone_ssa_block(inner.body, inner_vm, inner_sm, suffix=f"_fl{counter[0]}")
  inner_val_expr = subst_ssa_expr(fold_in.value, inner_vm, inner_sm)

  new_body: list[ssa.Stmt] = []
  for k, st in enumerate(red.body):
    if k == inner_pos:
      new_body.extend(cloned_inner_body)
      new_body.append(ssa.Const(r_in, inner_val_expr))
    else:
      new_body.append(st)

  return ssa.Reduce(
    shape=(*red.shape, *inner.shape),
    indices=(*red.indices, *new_inner_indices),
    folds=(fold_out,),
    body=new_body,
    results=red.results,
    where=None,
    pre=[],
    parallel=red.parallel and inner.parallel,
    schedule_hint=None,
    op_schedule=None,
    loc=red.loc,
  )


def _flatten_reduce_map_reduce_in_block(
  block: list[ssa.Stmt],
  fn: ssa.Function,
  result_uids: set[int],
  same_shape,
  counter: list[int],
  use_counts_box: list[dict[int, int] | None] | None = None,
) -> bool:
  """Flatten ``ssa.Reduce(ssa.Map(..., ssa.Reduce(...)))`` and directly nested ``ssa.Reduce(ssa.Reduce)``."""
  if use_counts_box is None:
    use_counts_box = [None]
  changed = False
  for st in block:
    for sub in ssa_sub_blocks(st):
      if _flatten_reduce_map_reduce_in_block(sub, fn, result_uids, same_shape, counter, use_counts_box):
        changed = True

  # 1. Direct nested ssa.Reduce(ssa.Reduce)
  for idx, st in enumerate(block):
    if isinstance(st, ssa.Reduce):
      flat = _try_flatten_direct_nested_reduce(st, counter)
      if flat is not None:
        block[idx] = flat
        changed = True
        use_counts_box[0] = None

  # 2. Cross-statement ssa.Map(..., body=[ssa.Reduce]) -> ssa.Reduce
  if not any(isinstance(st, ssa.Reduce) for st in block):
    return changed
  i = 0
  while i < len(block):
    prod = block[i]
    if (
      isinstance(prod, ssa.Map)
      and len(prod.results) == 1
      and len(prod.yields) == 1
      and ssa_map_is_pure(prod)
      and prod.results[0].is_tensor
      and prod.results[0].uid not in result_uids
    ):
      reds_in_p = [st for st in prod.body if isinstance(st, ssa.Reduce)]
      if (
        len(reds_in_p) == 1
        and all(isinstance(st, (ssa.Const, ssa.Reduce)) for st in prod.body)
        and not _is_multi_tensor_contraction_map(prod, reds_in_p[0])
      ):
        if use_counts_box[0] is None:
          use_counts_box[0] = count_ssa_uses(fn)
        if use_counts_box[0].get(prod.results[0].uid, 0) != 1:
          i += 1
          continue
        inner_red = reds_in_p[0]
        p_res = prod.results[0]
        # Find single downstream ssa.Reduce consumer in this block
        cons_pos = -1
        blocked = False
        for j in range(i + 1, len(block)):
          cand = block[j]
          if _stmt_is_memory_barrier(cand):
            blocked = True
            break
          if _stmt_uses_ssa_uids(cand, {p_res.uid}):
            if isinstance(cand, ssa.Reduce):
              cons_pos = j
            break
        if cons_pos > i and not blocked:
          outer_red = block[cons_pos]
          assert isinstance(outer_red, ssa.Reduce)
          if (
            outer_red.where is None
            and not outer_red.pre
            and len(outer_red.folds) == 1
            and not outer_red.folds[0].carries
            and inner_red.where is None
            and not inner_red.pre
            and len(inner_red.folds) == 1
            and not inner_red.folds[0].carries
            and len(prod.shape) == len(outer_red.shape)
          ):
            # Check outer_red reads p_res at a bijection of outer_red.indices with matching shape
            ok, sites = _analyze_consumer_uses(outer_red, prod)
            if ok and len(sites) == 1 and _coords_is_index_bijection(sites[0].coords, outer_red.indices):
              # Check shapes match under the coordinate permutation
              idx_pos = {v.uid: k for k, v in enumerate(outer_red.indices)}
              perm_outer_shape = tuple(
                outer_red.shape[idx_pos[c.uid]] for c in sites[0].coords if isinstance(c, ir.Var)
              )
              if same_shape(prod.shape, perm_outer_shape):
                elt = outer_red.folds[0].result.type
                equiv, monoid_law = folds_equivalent_ir(inner_red.folds[0], outer_red.folds[0], elt)
                if equiv and monoid_law is not None:
                  id_val = monoid_law.identity[0] if monoid_law.identity else None
                  fi, fo = inner_red.folds[0], outer_red.folds[0]
                  if (
                    (fi.init is None) == (fo.init is None)
                    and _init_matches_neutral(fi.init, id_val)
                    and _init_matches_neutral(fo.init, id_val)
                  ):
                    # Dry-run on a fresh shallow copy of outer_red so outer_red is untouched if flattening rejects
                    tmp_red = ssa.Reduce(
                      shape=outer_red.shape,
                      indices=outer_red.indices,
                      folds=outer_red.folds,
                      body=[
                        ssa.Const(st.result, st.value, ir_var=st.ir_var) if isinstance(st, ssa.Const) else st
                        for st in outer_red.body
                      ],
                      results=outer_red.results,
                      where=outer_red.where,
                      pre=list(outer_red.pre),
                      parallel=outer_red.parallel,
                      schedule_hint=outer_red.schedule_hint,
                      op_schedule=outer_red.op_schedule,
                      loc=outer_red.loc,
                    )
                    _inline_map_into_consumer(tmp_red, prod, sites, counter)
                    flat = _try_flatten_direct_nested_reduce(tmp_red, counter)
                    if flat is not None:
                      block[cons_pos] = flat
                      del block[i]
                      changed = True
                      use_counts_box[0] = None
                      continue
    i += 1
  return changed


def _can_hoist_invariant_subexpr(
  inv: ir.Expr,
  red_idx_uids: set[int],
  red_local_defs: set[int],
) -> bool:
  """True iff ``inv`` is a pure loop-invariant scalar expression safe to evaluate outside ``red``."""
  if not isinstance(inv.type, ScalarType):
    return False
  if _expr_uses_var_uids(inv, red_idx_uids) or _expr_uses_ssa_uids(inv, red_local_defs):
    return False
  return _is_pure_scalar_expr(inv)


def _expr_has_unsafe_div(e: ir.Expr) -> bool:
  for node in walk_ssa_expr(e):
    if isinstance(node, ir.Prim) and node.op in ("div", "floordiv", "mod") and len(node.args) == 2:
      denom = node.args[1]
      if not (isinstance(denom, ir.Const) and not isinstance(denom.value, bool) and denom.value != 0):
        return True
  return False


def _make_prim_fold(op: str, elt: ScalarType) -> ir.Fold:
  a, b, r = ir.Var("ha", elt), ir.Var("hb", elt), ir.Var("hr", elt)
  return ir.Fold(r, a, a, b, [], ops.prim(op, (a, b), elt), None, op, None)


def _hom_needs_nonempty_guard(f_tmpl: ir.Expr, x_var: ir.Var, elt: ScalarType) -> bool:
  """True if applying ``f_tmpl`` to a floating-point monoid identity on a
  0-element reduction could produce ``NaN`` (e.g. ``0.0 * inf``, ``0.0 / 0.0``,
  ``-inf + inf``)."""
  if elt.kind != "f":
    return False
  for n in walk_ssa_expr(f_tmpl):
    if isinstance(n, ir.Var):
      if n.uid != x_var.uid:
        return True
    elif isinstance(n, ssa.Val):
      return True
    elif isinstance(n, ir.Const):
      if isinstance(n.value, float) and not math.isfinite(n.value):
        return True
    elif isinstance(n, ir.Prim) and n.op in ("div", "mod", "fmod", "pow"):
      return True
  return False


def _try_hoist_homomorphism_from_reduce(
  red: ssa.Reduce,
  *,
  fast_math: bool,
  legacy_var_uids: set[int],
  in_map: bool = False,
) -> tuple[ssa.Reduce, ssa.Const] | None:
  """Hoist a proven distributive loop-invariant factor or scalar homomorphism out of ``red``.

  All distributivity and homomorphism laws are proved by
  :func:`~parakeet.transforms.algebraic_properties.infer_homomorphism_ir`
  (backed by :func:`~parakeet.transforms.algebraic_properties.analyze_combiner_ir`).
  """
  if len(red.folds) != 1 or red.folds[0].carries:
    return None
  fold = red.folds[0]
  if fold.result.uid in legacy_var_uids:
    return None
  if any(not isinstance(st, ssa.Const) for st in red.body):
    return None

  elt = fold.result.type
  red_idx_uids = {v.uid for v in red.indices}
  red_local_defs = _stmt_all_defined_ssa_uids_in_block(red.pre) | _stmt_all_defined_ssa_uids_in_block(red.body)
  local_const_map = {st.result.uid: st.value for st in red.body if isinstance(st, ssa.Const)}
  val_expr = _inline_local_ssa_consts(fold.value, local_const_map)

  if not isinstance(val_expr, ir.Prim) or val_expr.type.strong is not elt.strong:
    return None

  out_laws = analyze_combiner_ir(fold.combine, [fold.a], [fold.b], [fold.combined])
  if len(out_laws) != 1 or not out_laws[0].associative:
    return None
  out_law = out_laws[0]
  out_id = out_law.identity[0] if out_law.identity else None

  # Build candidate (f_template_expr, x_var, inner_expr, target_fold_in, reverse_map)
  candidates: list[tuple[ir.Expr, ir.Var, ir.Expr, ir.Fold, dict[int, ir.Expr]]] = []

  if len(val_expr.args) == 2:
    lhs, rhs = val_expr.args
    lhs_inv = _can_hoist_invariant_subexpr(lhs, red_idx_uids, red_local_defs)
    rhs_inv = _can_hoist_invariant_subexpr(rhs, red_idx_uids, red_local_defs)
    # Exactly one side loop-invariant, the other loop-varying of type elt
    if lhs_inv and not rhs_inv and isinstance(rhs.type, ScalarType) and rhs.type.strong is elt.strong:
      x_var = ir.Var("hom_x", elt)
      pmap: dict[int, ir.Var] = {}
      rmap: dict[int, ir.Expr] = {}
      abs_lhs = _abstract_ssa_to_ir_vars(lhs, x_var, rhs, pmap, rmap)
      if abs_lhs is not None:
        f_tmpl = ir.Prim(val_expr.op, (abs_lhs, x_var), elt)
        candidates.append((f_tmpl, x_var, rhs, fold, rmap))
    elif rhs_inv and not lhs_inv and isinstance(lhs.type, ScalarType) and lhs.type.strong is elt.strong:
      x_var = ir.Var("hom_x", elt)
      pmap = {}
      rmap = {}
      abs_rhs = _abstract_ssa_to_ir_vars(rhs, x_var, lhs, pmap, rmap)
      if abs_rhs is not None:
        f_tmpl = ir.Prim(val_expr.op, (x_var, abs_rhs), elt)
        candidates.append((f_tmpl, x_var, lhs, fold, rmap))
  elif len(val_expr.args) == 1:
    arg = val_expr.args[0]
    if isinstance(arg.type, ScalarType) and not _can_hoist_invariant_subexpr(arg, red_idx_uids, red_local_defs):
      x_var = ir.Var("hom_x", arg.type.strong)
      f_tmpl = ir.Prim(val_expr.op, (x_var,), elt)
      # Try same monoid first (e.g. -sum(x) == sum(-x)), then exact duals / fast_math homomorphisms
      # Inside a Map body, avoid hoisting zero-cost unary `neg` out of `add` so fused
      # pairwise/monoid VJP patterns remain intact.
      if arg.type.strong is elt.strong and not (in_map and val_expr.op == "neg" and fold.op == "add"):
        candidates.append((f_tmpl, x_var, arg, fold, {}))
      if val_expr.op in ("exp", "exp2") and fast_math:
        candidates.append((f_tmpl, x_var, arg, _make_prim_fold("add", arg.type.strong), {}))
      elif val_expr.op == "neg" and arg.type.strong.kind == "f":
        for dual_op in ("min", "max"):
          if fold.op != dual_op:
            candidates.append((f_tmpl, x_var, arg, _make_prim_fold(dual_op, arg.type.strong), {}))
      elif val_expr.op == "not" and arg.type.strong is Bool:
        for dual_op in ("or", "and"):
          if fold.op != dual_op:
            candidates.append((f_tmpl, x_var, arg, _make_prim_fold(dual_op, arg.type.strong), {}))

  for f_tmpl, x_var, inner_expr, fold_in, rmap in candidates:
    if fold.init is not None and _expr_has_unsafe_div(f_tmpl):
      continue
    elt_in = inner_expr.type.strong
    hom = infer_homomorphism_ir(f_tmpl, x_var, fold_in, fold, elt_in, elt)
    if hom is None:
      continue
    if hom.exactness == Exactness.APPROX:
      continue
    if hom.exactness == Exactness.FP_RESCALED and not fast_math:
      continue

    in_laws = analyze_combiner_ir(fold_in.combine, [fold_in.a], [fold_in.b], [fold_in.combined])
    if len(in_laws) != 1 or not in_laws[0].associative:
      continue
    in_law = in_laws[0]

    # Empty-axis / neutral identity soundness
    needs_nonempty_guard = False
    if fold.init is None:
      new_init: ir.Expr | None = None
      new_empty = fold.empty
    else:
      if not _init_matches_neutral(fold.init, out_id):
        continue
      if not hom.preserves_identity or in_law.identity is None:
        continue
      needs_nonempty_guard = _hom_needs_nonempty_guard(f_tmpl, x_var, elt)
      if needs_nonempty_guard and red.where is not None:
        # Masked reduction can have 0 active elements even when red.shape > 0;
        # applying f(e_in) outside the reduction would turn 0.0 into NaN.
        continue
      new_init = ir.Const(in_law.identity[0], elt_in)
      new_empty = None

    # Build inner ssa.Reduce + hoisted post-reduction ssa.Const preserving red.results[0]!
    r_orig = red.results[0]
    r_inner = ssa.Val("hom_red", elt_in)
    inner_res_var = ir.Var("hom_red", elt_in)
    cloned_in = _clone_fold(fold_in, {}, {}, {}, {}, "_hom")
    new_fold = ir.Fold(
      result=inner_res_var,
      value=inner_expr,
      a=cloned_in.a,
      b=cloned_in.b,
      combine=cloned_in.combine,
      combined=cloned_in.combined,
      init=new_init,
      op=fold_in.op,
      empty=new_empty,
      carries=[],
    )
    # Keep only red.body statements still needed by inner_expr
    needed_uids = {n.uid for n in walk_ssa_expr(inner_expr) if isinstance(n, ssa.Val)}
    new_body: list[ssa.Stmt] = []
    for st in reversed(red.body):
      if isinstance(st, ssa.Const) and st.result.uid in needed_uids:
        new_body.append(st)
        for n in walk_ssa_expr(st.value):
          if isinstance(n, ssa.Val):
            needed_uids.add(n.uid)
    new_body.reverse()

    new_red = ssa.Reduce(
      shape=red.shape,
      indices=red.indices,
      folds=(new_fold,),
      body=new_body,
      results=(r_inner,),
      where=red.where,
      pre=red.pre,
      parallel=red.parallel,
      schedule_hint=red.schedule_hint,
      op_schedule=red.op_schedule,
      loc=red.loc,
    )
    post_vm: dict[int, ir.Expr] = dict(rmap)
    post_vm[x_var.uid] = r_inner
    post_expr = subst_ssa_expr(f_tmpl, post_vm, {})
    if needs_nonempty_guard and fold.init is not None:
      if not all(isinstance(d, ir.Const) and d.value > 0 for d in red.shape):
        non_empty = ops.cmp("gt", ops.iprod(red.shape), ops.ZERO)
        post_expr = ops.select(non_empty, post_expr, fold.init)
    post_const = ssa.Const(r_orig, post_expr, ir_var=fold.result)
    return new_red, post_const

  return None


def _hoist_homomorphisms_in_block(
  block: list[ssa.Stmt],
  *,
  fast_math: bool,
  legacy_var_uids: set[int],
  in_map: bool = False,
) -> bool:
  changed = False
  out: list[ssa.Stmt] = []
  for s in block:
    child_in_map = in_map or isinstance(s, ssa.Map)
    for sub in ssa_sub_blocks(s):
      if _hoist_homomorphisms_in_block(sub, fast_math=fast_math, legacy_var_uids=legacy_var_uids, in_map=child_in_map):
        changed = True
    if isinstance(s, ssa.Reduce):
      res = _try_hoist_homomorphism_from_reduce(s, fast_math=fast_math, legacy_var_uids=legacy_var_uids, in_map=in_map)
      if res is not None:
        new_red, post_const = res
        out.append(new_red)
        out.append(post_const)
        changed = True
        continue
    out.append(s)
  if changed:
    block[:] = out
  return changed


def _is_last_index_ssa(
  idx_expr: ir.Expr,
  n_expr: ir.Expr,
  const_defs: dict[int, ir.Expr],
  same_dim,
  depth: int = 0,
) -> bool:
  """Recognize ``N - 1``, ``N + (-1)``, and negative-index wrap ``select(N - 1 < 0, (N - 1) + N, N - 1)``."""
  if depth > 8:
    return False
  if isinstance(idx_expr, ssa.Val) and idx_expr.uid in const_defs:
    return _is_last_index_ssa(const_defs[idx_expr.uid], n_expr, const_defs, same_dim, depth + 1)
  if isinstance(idx_expr, ir.Cast) and _is_lossless_int_cast(idx_expr.arg.type, idx_expr.type):
    return _is_last_index_ssa(idx_expr.arg, n_expr, const_defs, same_dim, depth + 1)
  if isinstance(idx_expr, ir.Prim):
    if idx_expr.op == "sub" and len(idx_expr.args) == 2:
      return same_dim(idx_expr.args[0], n_expr) and _const_int(idx_expr.args[1]) == 1
    if idx_expr.op == "add" and len(idx_expr.args) == 2:
      a, b = idx_expr.args
      if same_dim(a, n_expr) and _const_int(b) == -1:
        return True
      if same_dim(b, n_expr) and _const_int(a) == -1:
        return True
    if idx_expr.op == "select" and len(idx_expr.args) == 3:
      cond, t_br, f_br = idx_expr.args
      if (
        isinstance(cond, ir.Prim)
        and cond.op == "lt"
        and len(cond.args) == 2
        and _const_int(cond.args[1]) == 0
        and _is_last_index_ssa(cond.args[0], n_expr, const_defs, same_dim, depth + 1)
        and _is_last_index_ssa(f_br, n_expr, const_defs, same_dim, depth + 1)
        and isinstance(t_br, ir.Prim)
        and t_br.op == "add"
        and len(t_br.args) == 2
        and same_dim(t_br.args[1], n_expr)
        and _is_last_index_ssa(t_br.args[0], n_expr, const_defs, same_dim, depth + 1)
      ):
        return True
  # Also handle constant N: idx_expr == N - 1
  ci = _const_int(idx_expr)
  cn = _const_int(n_expr)
  if ci is not None and cn is not None and cn >= 1 and ci == cn - 1:
    return True
  return False


def _recur_to_reduce_fold(rec: ssa.Recur) -> tuple[ir.Fold, bool] | None:
  """Convert a 1-D single-field scan ``ssa.Recur`` into an equivalent ``ir.Fold`` + ``parallel`` flag."""
  if not rec.is_1d_scan or len(rec.results) != 1 or len(rec.fields) != 1:
    return None
  scan_val = rec.results[0]
  if not scan_val.is_tensor or not isinstance(scan_val.ty, TensorType) or scan_val.ty.ndim != 1:
    return None

  if rec.scan_fold is not None:
    f = rec.scan_fold
    if f.carries:
      return None
    assoc, _, _ = _fold_is_associative(f)
    empty = ir.ErrorInfo("IndexError", "index out of bounds on empty scan", rec.loc) if f.init is None else None
    new_f = ir.Fold(
      result=ir.Var(f"{f.result.name}_tr", f.result.type),
      value=f.value,
      a=f.a,
      b=f.b,
      combine=f.combine,
      combined=f.combined,
      init=f.init,
      op=f.op,
      empty=empty,
      carries=[],
    )
    return new_f, bool(rec.parallel and assoc)

  # Direct 1D Recur without pre-built scan_fold: analyze next_vals[0] against predecessors[0][0]
  if len(rec.predecessors) != 1 or len(rec.predecessors[0]) != 1 or len(rec.next_vals) != 1:
    return None
  prev_v = rec.predecessors[0][0]
  nv = rec.next_vals[0]
  elt = rec.fields[0]
  if not (isinstance(nv, ir.Prim) and len(nv.args) == 2 and nv.type.strong is elt.strong):
    return None
  a_arg, b_arg = nv.args
  if isinstance(a_arg, ir.Var) and a_arg.uid == prev_v.uid and not _expr_uses_var_uids(b_arg, {prev_v.uid}):
    elem_expr = b_arg
    fb = ir.Var("scan_x", elt)
    combined = ir.Prim(nv.op, (prev_v, fb), elt)
  elif isinstance(b_arg, ir.Var) and b_arg.uid == prev_v.uid and not _expr_uses_var_uids(a_arg, {prev_v.uid}):
    elem_expr = a_arg
    fb = ir.Var("scan_x", elt)
    combined = ir.Prim(nv.op, (fb, prev_v), elt)
  else:
    return None

  laws = analyze_combiner_ir([], [prev_v], [fb], [combined])
  assoc = len(laws) == 1 and laws[0].associative
  canon_op = laws[0].canonical_op if assoc else None

  init_expr: ir.Expr | None = None
  if rec.init_regions and len(rec.init_regions) == 1 and not rec.init_regions[0].body and rec.init_regions[0].values:
    init_expr = rec.init_regions[0].values[0]
  elif rec.initial:
    init_expr = rec.initial[0]

  empty = ir.ErrorInfo("IndexError", "index out of bounds on empty scan", rec.loc) if init_expr is None else None
  new_f = ir.Fold(
    result=ir.Var("scan_tr", elt),
    value=elem_expr,
    a=prev_v,
    b=fb,
    combine=[],
    combined=combined,
    init=init_expr,
    op=canon_op,
    empty=empty,
    carries=[],
  )
  return new_f, bool(assoc)


def _eliminate_terminal_scans_in_block(
  block: list[ssa.Stmt],
  fn: ssa.Function,
  result_uids: set[int],
  same_dim,
  is_top_level: bool,
  use_counts_box: list[dict[int, int] | None] | None = None,
) -> bool:
  """Replace ``TensorGet(ssa.Recur(1D scan), (N - 1,))`` with ``ssa.Reduce`` when the scan tensor has no other uses."""
  if use_counts_box is None:
    use_counts_box = [None]
  changed = False
  for st in block:
    for sub in ssa_sub_blocks(st):
      if _eliminate_terminal_scans_in_block(
        sub, fn, result_uids, same_dim, is_top_level=False, use_counts_box=use_counts_box
      ):
        changed = True

  if not any(isinstance(st, ssa.Recur) and st.is_1d_scan and len(st.results) == 1 for st in block):
    return changed

  local_consts: dict[int, ir.Expr] = {st.result.uid: st.value for st in block if isinstance(st, ssa.Const)}

  i = 0
  while i < len(block):
    rec = block[i]
    if isinstance(rec, ssa.Recur) and rec.is_1d_scan and len(rec.results) == 1:
      scan_val = rec.results[0]
      if scan_val.is_tensor:
        if use_counts_box[0] is None:
          use_counts_box[0] = count_ssa_uses(fn)
        use_counts = use_counts_box[0]
        if scan_val.uid not in result_uids and use_counts.get(scan_val.uid, 0) == 1:
          fold_info = _recur_to_reduce_fold(rec)
          if fold_info is not None:
            new_fold, is_par = fold_info
            n_expr = rec.shape[0]
            # Case 1: Single reader is an ssa.Const(out, TensorGet(scan_val, (N - 1,))) in this block
            reader_pos = -1
            blocked = False
            for j in range(i + 1, len(block)):
              cand = block[j]
              if _stmt_is_memory_barrier(cand):
                blocked = True
                break
              if _stmt_uses_ssa_uids(cand, {scan_val.uid}):
                if (
                  isinstance(cand, ssa.Const)
                  and isinstance(cand.value, TensorGet)
                  and cand.value.tensor.uid == scan_val.uid
                  and len(cand.value.coords) == 1
                  and _is_last_index_ssa(cand.value.coords[0], n_expr, local_consts, same_dim)
                ):
                  reader_pos = j
                break
            if reader_pos > i and not blocked:
              reader = block[reader_pos]
              assert isinstance(reader, ssa.Const)
              if reader.ir_var is not None:
                new_fold = ir.Fold(
                  result=reader.ir_var,
                  value=new_fold.value,
                  a=new_fold.a,
                  b=new_fold.b,
                  combine=new_fold.combine,
                  combined=new_fold.combined,
                  init=new_fold.init,
                  op=new_fold.op,
                  empty=new_fold.empty,
                  carries=[],
                )
              red = ssa.Reduce(
                shape=rec.shape,
                indices=rec.indices,
                folds=(new_fold,),
                body=list(rec.step_body),
                results=(reader.result,),
                where=None,
                pre=[],
                parallel=is_par,
                schedule_hint=rec.schedule_hint,
                op_schedule=rec.op_schedule,
                loc=rec.loc,
              )
              block[reader_pos] = red
              del block[i]
              changed = True
              use_counts_box[0] = None
              local_consts = {st.result.uid: st.value for st in block if isinstance(st, ssa.Const)}
              continue
        elif is_top_level and use_counts.get(scan_val.uid, 0) == 1:
          # Case 2: Single use is directly TensorGet(scan_val, (N - 1,)) in fn.results!
          fold_info = _recur_to_reduce_fold(rec)
          if fold_info is not None:
            new_fold, is_par = fold_info
            n_expr = rec.shape[0]
            blocked = any(_stmt_is_memory_barrier(st) for st in block[i + 1 :])
            if not blocked:
              for r_idx, ret in enumerate(fn.results):
                if (
                  isinstance(ret, TensorGet)
                  and ret.tensor.uid == scan_val.uid
                  and len(ret.coords) == 1
                  and _is_last_index_ssa(ret.coords[0], n_expr, local_consts, same_dim)
                ):
                  out_v = ssa.Val(f"{scan_val.name}_last", scan_val.dtype)
                  red = ssa.Reduce(
                    shape=rec.shape,
                    indices=rec.indices,
                    folds=(new_fold,),
                    body=list(rec.step_body),
                    results=(out_v,),
                    where=None,
                    pre=[],
                    parallel=is_par,
                    schedule_hint=rec.schedule_hint,
                    op_schedule=rec.op_schedule,
                    loc=rec.loc,
                  )
                  block.append(red)
                  del block[i]
                  fn.results[r_idx] = out_v
                  changed = True
                  use_counts_box[0] = None
                  break
              else:
                i += 1
                continue
              continue
    i += 1
  return changed


def _collect_legacy_var_uids(fn: ssa.Function) -> set[int]:
  uids: set[int] = set()
  for s in walk_ssa_stmts(fn.body):
    if isinstance(s, ssa.LegacyStmt):
      for sub in ir.walk_stmts([s.stmt]):
        for e in ir.stmt_exprs(sub):
          for n in ir.walk_expr(e):
            if isinstance(n, ir.Var):
              uids.add(n.uid)
  return uids


def ssa_algebraic_reassociate(fn: ssa.Function, *, fast_math: bool = False) -> bool:
  """Run algebraic reassociation & simplification directly on 5-op SSA IR:

  1. Flatten nested associative ``ssa.Reduce`` (both direct and ``Reduce(Map(..., Reduce))``).
  2. Hoist pure loop-invariant distributive factors and scalar homomorphisms out of ``ssa.Reduce``.
  3. Eliminate terminal 1-D scan buffers (``TensorGet(ssa.Recur(1D scan), (N - 1,)) -> ssa.Reduce``).
  """
  result_uids = _collect_fn_result_uids(fn)
  _, _, _, same_dim, same_shape = _make_dim_resolver(fn)
  legacy_var_uids = _collect_legacy_var_uids(fn)
  counter = [0]
  any_changed = False

  while True:
    c1 = _flatten_reduce_map_reduce_in_block(fn.body, fn, result_uids, same_shape, counter)
    c2 = _hoist_homomorphisms_in_block(fn.body, fast_math=fast_math, legacy_var_uids=legacy_var_uids)
    c3 = _eliminate_terminal_scans_in_block(fn.body, fn, result_uids, same_dim, is_top_level=True)
    if not (c1 or c2 or c3):
      break
    any_changed = True
  return any_changed


__all__ = [
  "ssa_algebraic_reassociate",
  "ssa_attach_schedules",
  "ssa_fuse_siblings",
  "ssa_fuse_vertical",
]
