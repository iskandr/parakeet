"""Frontend IR-to-IR Autodiff driver routing all public AD APIs through 5-op SSA AD.

Invoked from :mod:`parakeet.lib.adverbs` for ``par.grad``, ``par.value_and_grad``,
``par.vjp``, ``par.jvp``, ``par.hvp``, ``par.jacfwd``, ``par.jacrev``, and
``par.hessian``.

Pipeline:
  1. Resolve ``argnum`` / ``wrt`` / ``kwargs`` and flatten pytrees
     (``RaggedArray``, ``Record`` / ``__parakeet_ad_fields__``, ``tuple``).
  2. Sub-elaborate the primal cleanly inside ``el.in_block(sub_block, sub_scope)``
     while ``el._ssa_ad_ctx`` captures ``stop_gradient``, ``checkpoint``, and
     ``@custom_vjp`` / ``@custom_jvp`` / ``@vjp_for`` / ``@jvp_for`` boundaries.
  3. Lift outer captured closures/free variables as read-only parameters.
  4. Emit 5-op Value SSA directly via ``el.ssa_emitter`` and run ``lift_ssa_loops``.
  5. Run ``ssa_vjp`` / ``ssa_jvp`` / ``ssa_hvp`` (with ``verify_ssa`` when
     ``config.verify``), then ``bufferize_ssa_to_ir(ad_ssa_fn)``.
  6. Inline ``ad_ir_fn.body`` back into ``el.block`` via
     ``parakeet.syntax.clone.Cloner(subst, home=el.scope)`` (preserving
     ownership in ``el.scope.owned``) and unflatten results back to exact pytrees.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .. import config as _cfg
from ..errors import TypeInferenceError, UnsupportedError
from ..ndtypes import BufType, Int64, ScalarType
from ..ragged import RaggedArray
from ..syntax import ir, ops
from ..syntax.clone import Cloner
from ..syntax.ir import ArrayParam, ArrayResult, Assign, Const, Expr, Function, Incref, RtCall, Scope, Stmt, Store, Var
from ..syntax.ops import ZERO, I, cast, cmp, iadd
from ..syntax.records import record_type
from ..syntax.values import ArrayVal, Closure, describe
from ..transforms.ad_builders import flatten_tree, unflatten_tree, zero_like_leaf, zero_like_tree
from ..transforms.derivatives import is_float
from ..transforms.verify import LoweringLevel, verify_level
from ..transforms.verify import verify as verify_ir
from . import ir as ssa
from .autodiff import (
  _clone_ssa_block,
  _emit_const,
  _emit_zero_tensor,
  _normalize_ssa_for_ad,
  _zero_const,
  pre_ad_simplify_ssa,
  ssa_jvp,
  ssa_vjp,
)
from .bufferize import _row_major_strides, bufferize_ssa_to_ir
from .ir import TensorType, subst_ssa_expr, walk_ssa_stmts
from .verify import verify_ssa

# ---------------------------------------------------------------------------
# Telemetry: zero-fallback tracking for differential oracle & CI gates
# ---------------------------------------------------------------------------


@dataclass
class ADStats:
  """Counters tracking SSA AD usage vs legacy fallback."""

  ssa_calls: int = 0
  legacy_calls: int = 0
  fallback_calls: int = 0
  fallback_reasons: dict[str, int] = field(default_factory=dict)
  last_engine: str | None = None
  last_fallback_reason: str | None = None
  last_vjp_meta: dict[str, Any] | None = None

  def reset(self) -> None:
    self.ssa_calls = 0
    self.legacy_calls = 0
    self.fallback_calls = 0
    self.fallback_reasons.clear()
    self.last_engine = None
    self.last_fallback_reason = None
    self.last_vjp_meta = None

  def record_ssa(self) -> None:
    self.ssa_calls += 1
    self.last_engine = "ssa"

  def record_legacy(self) -> None:
    self.legacy_calls += 1
    self.last_engine = "legacy"

  def record_fallback(self, reason: str) -> None:
    self.fallback_calls += 1
    self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1
    self.last_engine = "fallback"
    self.last_fallback_reason = reason

  def snapshot(self) -> dict[str, Any]:
    return {
      "ssa_calls": self.ssa_calls,
      "legacy_calls": self.legacy_calls,
      "fallback_calls": self.fallback_calls,
      "fallback_reasons": dict(self.fallback_reasons),
      "last_engine": self.last_engine,
      "last_fallback_reason": self.last_fallback_reason,
    }


ad_stats = ADStats()


def reset_ad_stats() -> None:
  ad_stats.reset()


def get_ad_stats() -> ADStats:
  return ad_stats


class _SSAAdFallback(Exception):
  """Internal sentinel raised when an op is not yet handled by SSA AD and must fall back."""


@dataclass
class _SSAADTraceCtx:
  """Active during primal sub-elaboration for SSA AD."""

  mode: str  # "vjp" | "jvp" | "hvp"
  subfunctions: list[ir.Function] = field(default_factory=list)
  hooks: dict[int, tuple] = field(default_factory=dict)
  stmt_blame: dict[int, str] = field(default_factory=dict)
  blame_override: str | None = None
  modular_subs: dict[Any, Any] = field(default_factory=dict)


@dataclass
class _StaticSlot:
  value: Any


@dataclass
class _WrtSlot:
  param_index: int
  orig_val: Any  # Expr or ArrayVal
  is_array: bool


# ---------------------------------------------------------------------------
# Argument / target resolution & pytree binding helpers
# ---------------------------------------------------------------------------


def _param_names(f) -> list[str] | None:
  import inspect

  from ..syntax.values import Closure, PyFunc

  if isinstance(f, PyFunc):
    try:
      return list(inspect.signature(f.fn).parameters.keys())
    except (TypeError, ValueError):
      return None
  if isinstance(f, Closure):
    return [a.arg for a in f.node.args.args]
  return None


def _resolve_targets(el, f, argnum, args: list, kwargs: dict, what: str) -> tuple[list[tuple[str, int | str]], bool]:
  raw_specs = list(argnum) if isinstance(argnum, tuple) else [argnum]
  single = not isinstance(argnum, tuple)
  pnames = _param_names(f)
  targets: list[tuple[str, int | str]] = []
  for spec in raw_specs:
    if isinstance(spec, str):
      if spec in kwargs:
        targets.append(("kw", spec))
      elif pnames is not None and spec in pnames:
        idx = pnames.index(spec)
        if idx < len(args):
          targets.append(("pos", idx))
        else:
          raise el.error(
            TypeInferenceError,
            f"{what}: parameter '{spec}' was not passed to {getattr(f, 'name', 'function')}()",
          )
      else:
        avail = f" (parameters: {', '.join(pnames)})" if pnames else ""
        raise el.error(TypeInferenceError, f"{what}: unknown parameter name {spec!r}{avail}")
    else:
      k = el.static_int(spec, f"the argument number passed to {what}")
      if not 0 <= k < len(args):
        raise el.error(
          TypeInferenceError,
          f"{what}: there is no positional argument {k} (the function was called with {len(args)})",
        )
      targets.append(("pos", k))
  if len(set(targets)) != len(targets):
    raise el.error(TypeInferenceError, f"{what}: differentiated arguments must be distinct")
  return targets, single


def _as_concrete_if_needed(el, v: ArrayVal) -> ArrayVal:
  if v.buf is None:
    return el.materialize(v, "x")
  return v


def _bind_wrt_tree(
  el,
  v: Any,
  params: list[Var | ArrayParam],
  param_origs: list[Any],
  wrt_indices: list[int],
  what: str,
  *,
  in_record: bool = False,
  allow_static: bool = False,
) -> tuple[Any, Any]:
  """Replace differentiable float leaves with fresh IR params; return ``(bound_arg, slot_tree)``."""
  if isinstance(v, RaggedArray):
    vals_in, vals_slot = _bind_wrt_tree(
      el, v.values, params, param_origs, wrt_indices, what, in_record=True, allow_static=allow_static
    )
    return RaggedArray(vals_in, v.offsets), RaggedArray(vals_slot, _StaticSlot(v.offsets))
  if record := record_type(v):
    active = getattr(record.cls, "__parakeet_ad_fields__", None)
    if active is not None:
      fields = record.values(v)
      parts = [
        _bind_wrt_tree(el, val, params, param_origs, wrt_indices, what, in_record=True, allow_static=allow_static)
        if name in active
        else (val, _StaticSlot(val))
        for name, val in zip(record.names, fields, strict=True)
      ]
      return record.build(a for a, _ in parts), record.build(h for _, h in parts)
    values, slots = _bind_wrt_tree(
      el, record.values(v), params, param_origs, wrt_indices, what, in_record=True, allow_static=allow_static
    )
    return record.build(values), record.build(slots)
  if isinstance(v, tuple):
    parts = [
      _bind_wrt_tree(el, x, params, param_origs, wrt_indices, what, in_record=in_record, allow_static=allow_static)
      for x in v
    ]
    return tuple(p[0] for p in parts), tuple(p[1] for p in parts)
  if isinstance(v, Expr) and is_float(v):
    pv = Var(f"x{len(params)}", v.type.strong)
    idx = len(params)
    params.append(pv)
    param_origs.append(v)
    wrt_indices.append(idx)
    return pv, _WrtSlot(idx, v, False)
  if isinstance(v, ArrayVal) and v.elt.kind == "f":
    c = _as_concrete_if_needed(el, v)
    idx = len(params)
    pbuf = Var(f"x{idx}", c.buf.type)
    # Preserve exact offset, shape, and strides (handles strided/negative-stride views & static Const dims!)
    p_strides = None if c.contig else c.strides
    bound_strides = _row_major_strides(c.shape) if c.contig else c.strides
    ap = ArrayParam(pbuf, c.offset, c.shape, p_strides, writes=False, disjoint=True)
    params.append(ap)
    param_origs.append(c)
    wrt_indices.append(idx)
    bound_arr = ArrayVal(c.elt, c.shape, buf=pbuf, offset=c.offset, strides=bound_strides, contig=c.contig)
    el.ssa_emitter.record_array(bound_arr)
    return bound_arr, _WrtSlot(idx, c, True)
  if in_record or allow_static:
    return v, _StaticSlot(v)
  raise el.error(
    TypeInferenceError,
    f"{what} differentiates with respect to floating point scalars and arrays (and tuples of them), not {describe(v)}",
  )


def _fill_slot_tree(slot_tree: Any, grad_by_param_idx: dict[int, Any]) -> Any:
  if isinstance(slot_tree, _StaticSlot):
    return slot_tree.value
  if isinstance(slot_tree, _WrtSlot):
    return grad_by_param_idx[slot_tree.param_index]
  if isinstance(slot_tree, RaggedArray):
    return RaggedArray(
      _fill_slot_tree(slot_tree.values, grad_by_param_idx), _fill_slot_tree(slot_tree.offsets, grad_by_param_idx)
    )
  if record := record_type(slot_tree):
    return record.build(_fill_slot_tree(record.values(slot_tree), grad_by_param_idx))
  if isinstance(slot_tree, tuple):
    return tuple(_fill_slot_tree(x, grad_by_param_idx) for x in slot_tree)
  return slot_tree


# ---------------------------------------------------------------------------
# Free-variable capture (lifting outer closures & non-wrt args as read-only params)
# ---------------------------------------------------------------------------


def _collect_free_vars(
  body: list[Stmt],
  results: list[Expr | ArrayResult],
  subfunctions: list[ir.Function],
  params: list[Var | ArrayParam],
) -> tuple[list[Var], list[Var]]:
  """Return ``(free_scalar_vars, free_buf_vars)`` read in ``body``/``results`` without local def or param."""
  known: set[int] = set()
  for p in params:
    if isinstance(p, ArrayParam):
      known.add(p.buf.uid)
      for e in (p.offset, *p.shape, *(p.strides or ())):
        for n in ir.walk_expr(e):
          if isinstance(n, Var):
            known.add(n.uid)
    else:
      known.add(p.uid)

  # Also collect every locally defined var in body (and subfunctions have their own param scopes)
  defined_uids: set[int] = set(known)
  for s in ir.walk_stmts(body):
    for v in ir.stmt_defs(s):
      defined_uids.add(v.uid)

  free_scalars: list[Var] = []
  free_bufs: list[Var] = []
  seen_s: set[int] = set()
  seen_b: set[int] = set()

  def _visit_expr(e: Expr) -> None:
    for n in ir.walk_expr(e):
      if isinstance(n, Var) and n.uid not in defined_uids:
        if isinstance(n.type, BufType):
          if n.uid not in seen_b:
            seen_b.add(n.uid)
            free_bufs.append(n)
        else:
          if n.uid not in seen_s:
            seen_s.add(n.uid)
            free_scalars.append(n)

  for s in ir.walk_stmts(body):
    for e in ir.stmt_exprs(s):
      _visit_expr(e)
    if isinstance(s, ir.Store) and s.buf.uid not in defined_uids and s.buf.uid not in seen_b:
      seen_b.add(s.buf.uid)
      free_bufs.append(s.buf)
    elif isinstance(s, ir.IndexScatter):
      for u in s.updates:
        if u.buf.uid not in defined_uids and u.buf.uid not in seen_b:
          seen_b.add(u.buf.uid)
          free_bufs.append(u.buf)
  for r in results:
    if isinstance(r, ArrayResult):
      for e in (r.buf, r.offset, *r.shape, *r.strides):
        _visit_expr(e)
    else:
      _visit_expr(r)

  # Also capture scalar vars inside existing ArrayParam offset/shape/strides so they are explicit params
  param_var_uids = {p.uid for p in params if isinstance(p, Var)}
  for p in params:
    if isinstance(p, ArrayParam):
      for e in (p.offset, *p.shape, *(p.strides or ())):
        for n in ir.walk_expr(e):
          if isinstance(n, Var) and n.uid not in param_var_uids and n.uid not in seen_s:
            seen_s.add(n.uid)
            free_scalars.append(n)

  return free_scalars, free_bufs


def _collect_known_arrays(vals: list[Any], el=None) -> dict[int, ArrayVal]:
  """Map uniquely-viewed outer buffer uids to their ArrayVal (shape/offset/strides)."""
  known: dict[int, ArrayVal | None] = {}
  for v in vals:
    for lf in flatten_tree(v)[0]:
      if isinstance(lf, ArrayVal) and lf.buf is not None and lf.rank > 0:
        uid = lf.buf.uid
        if uid not in known:
          known[uid] = lf
        elif known[uid] is not lf:
          known[uid] = None
  out = {uid: arr for uid, arr in known.items() if arr is not None}
  if el is not None and hasattr(el, "ssa_emitter"):
    for uid, arr in el.ssa_emitter.array_meta.items():
      if uid not in known and isinstance(arr, ArrayVal) and arr.buf is not None and arr.rank > 0:
        out[uid] = arr
  return out


def _append_captured_params(
  params: list[Var | ArrayParam],
  param_origs: list[Any],
  free_scalars: list[Var],
  free_bufs: list[Var],
  known_arrays: dict[int, ArrayVal] | None = None,
) -> None:
  """Append captured outer scalar & buffer vars as read-only params of ``primal_fn``."""
  seen_s = {p.uid for p in params if isinstance(p, Var)}
  for v in free_scalars:
    if v.uid not in seen_s:
      seen_s.add(v.uid)
      params.append(v)
      param_origs.append(v)
  extra_scalars: list[Var] = []
  for bv in free_bufs:
    orig = known_arrays.get(bv.uid) if known_arrays else None
    if orig is not None:
      for e in (orig.offset, *orig.shape, *orig.strides):
        for n in ir.walk_expr(e):
          if isinstance(n, Var) and n.uid not in seen_s:
            seen_s.add(n.uid)
            extra_scalars.append(n)
      ap = ArrayParam(bv, orig.offset, orig.shape, orig.strides, writes=False, disjoint=False)
      params.append(ap)
      param_origs.append(orig)
    else:
      off0 = Const(0, Int64)
      len_v = Var(f"{bv.name}_caplen", Int64)
      ap = ArrayParam(bv, off0, (len_v,), None, writes=False, disjoint=False)
      params.append(ap)
      param_origs.append(("cap_buf", bv, len_v))
  for v in extra_scalars:
    params.append(v)
    param_origs.append(v)


# ---------------------------------------------------------------------------
# Materialize primal outputs into clean ir.ArrayResult / ir.Expr leaves
# ---------------------------------------------------------------------------


def _prepare_primal_outputs(
  el,
  raw_out: Any,
  param_buf_uids: set[int],
  local_buf_uids: set[int] | None = None,
) -> tuple[list[Any], Any, list[Expr | ArrayResult], list[tuple[str, int, Any]]]:
  """Flatten ``raw_out`` and ensure every float/array output is a clean IR result."""
  leaves, spec = flatten_tree(raw_out)
  ir_results: list[Expr | ArrayResult] = []
  # Each entry in out_map: ("ir", ir_res_idx, leaf_template) or ("static", -1, leaf_val)
  out_map: list[tuple[str, int, Any]] = []
  for leaf in leaves:
    if isinstance(leaf, ArrayVal):
      # Pass through outer non-float arrays (e.g. RaggedArray.offsets) statically without capture!
      if (
        leaf.elt.kind != "f"
        and leaf.buf is not None
        and leaf.buf.uid not in param_buf_uids
        and (local_buf_uids is None or leaf.buf.uid not in local_buf_uids)
      ):
        out_map.append(("static", -1, leaf))
        continue
      # Materialize lazy arrays, non-contiguous views, or pass-through param aliases so
      # DirectSSAEmitter produces an exact contiguous ssa.Val matching leaf.shape!
      if leaf.buf is None or not leaf.contig or leaf.buf.uid in param_buf_uids:
        leaf = el.materialize(leaf, "out")
      ir_idx = len(ir_results)
      ir_results.append(ArrayResult(leaf.buf, leaf.offset, leaf.shape, leaf.strides, leaf.elt))
      out_map.append(("ir", ir_idx, leaf))
    elif isinstance(leaf, Expr):
      ir_idx = len(ir_results)
      ir_results.append(leaf)
      out_map.append(("ir", ir_idx, leaf))
    else:
      out_map.append(("static", -1, leaf))
  return leaves, spec, ir_results, out_map


# ---------------------------------------------------------------------------
# Inlining bufferized AD ir.Function back into el.block
# ---------------------------------------------------------------------------


def _bind_param_subst(subst: dict[int, Expr], ad_param: Var | ArrayParam, actual: Any) -> None:
  if isinstance(ad_param, Var):
    if isinstance(actual, Expr):
      subst[ad_param.uid] = actual
    else:
      raise _SSAAdFallback(f"scalar param mismatch: expected Expr, got {type(actual).__name__}")
    return
  assert isinstance(ad_param, ArrayParam)
  if isinstance(actual, tuple) and len(actual) == 3 and actual[0] == "cap_buf":
    _, bv, len_v = actual
    subst[ad_param.buf.uid] = bv
    if isinstance(ad_param.offset, Var):
      subst[ad_param.offset.uid] = Const(0, Int64)
    for sv in ad_param.shape:
      if isinstance(sv, Var):
        subst[sv.uid] = Const(1, Int64)
    if ad_param.strides is not None:
      for sv in ad_param.strides:
        if isinstance(sv, Var):
          subst[sv.uid] = Const(1, Int64)
    return
  if not isinstance(actual, ArrayVal):
    raise _SSAAdFallback(f"array param mismatch: expected ArrayVal, got {type(actual).__name__}")
  assert actual.buf is not None
  subst[ad_param.buf.uid] = actual.buf
  if isinstance(ad_param.offset, Var):
    subst[ad_param.offset.uid] = actual.offset
  for sv, dim_e in zip(ad_param.shape, actual.shape):
    if isinstance(sv, Var):
      subst[sv.uid] = dim_e
  if ad_param.strides is not None:
    for sv, st_e in zip(ad_param.strides, actual.strides):
      if isinstance(sv, Var):
        subst[sv.uid] = st_e


def _inline_ad_fn(
  el,
  ad_ir_fn: Function,
  param_actuals: list[Any],
  *,
  split_idx_out: list[int] | None = None,
  ad_ssa_fn: ssa.Function | None = None,
) -> list[Any]:
  """Inline ``ad_ir_fn`` into ``el.block`` using ``Cloner``, preserving buffer ownership."""
  if len(ad_ir_fn.params) != len(param_actuals):
    raise _SSAAdFallback(f"AD param count mismatch: {len(ad_ir_fn.params)} vs {len(param_actuals)}")
  subst: dict[int, Expr] = {}
  for ap, act in zip(ad_ir_fn.params, param_actuals):
    _bind_param_subst(subst, ap, act)

  # Strip return-time Increfs emitted by bufferize_ssa_to_ir for ArrayResults:
  # ownership is transferred directly to el.scope.owned below!
  n_arr_res = sum(1 for r in ad_ir_fn.results if isinstance(r, ArrayResult))
  body_to_inline = list(ad_ir_fn.body)
  stripped = 0
  while stripped < n_arr_res and body_to_inline and isinstance(body_to_inline[-1], Incref):
    body_to_inline.pop()
    stripped += 1

  cloner = Cloner(subst, home=el.scope)
  cloner.scopes[id(ad_ir_fn.scope)] = el.scope
  base_len = len(el.block)
  cloned_body = cloner.block(body_to_inline)

  # Merge any modular subfunctions from ad_ir_fn into the active subfunction table and remap CallSub indices.
  if ad_ir_fn.subfunctions:
    ssa_ctx = getattr(el, "_ssa_ad_ctx", None)
    target_subs = ssa_ctx.subfunctions if ssa_ctx is not None else el.subfunctions
    sub_offset = len(target_subs)
    for sub in ad_ir_fn.subfunctions:
      if sub_offset:
        for st_sub in ir.walk_stmts(sub.body):
          if isinstance(st_sub, ir.CallSub):
            st_sub.sub_idx += sub_offset
      target_subs.append(sub)
    if sub_offset:
      for st_cb in ir.walk_stmts(cloned_body):
        if isinstance(st_cb, ir.CallSub):
          st_cb.sub_idx += sub_offset

  el.block.extend(cloned_body)
  if split_idx_out is not None and (ad_split := getattr(ad_ir_fn, "_vjp_split_idx", None)) is not None:
    split_idx_out.append(base_len + ad_split)
  # Transfer owned heap buffers cleanly to el.scope.owned
  owned_uids = {v.uid for v in el.scope.owned}
  for ov in ad_ir_fn.scope.owned:
    mapped = cloner.var(ov)
    if mapped.uid not in owned_uids:
      el.scope.owned.append(mapped)
      owned_uids.add(mapped.uid)

  # Reconstruct Parakeet results from cloned ad_ir_fn.results
  out_vals: list[Any] = []
  for r in ad_ir_fn.results:
    if isinstance(r, ArrayResult):
      cbuf = cloner.expr(r.buf)
      coff = cloner.expr(r.offset)
      cshp = tuple(cloner.expr(d) for d in r.shape)
      cstr = tuple(cloner.expr(st) for st in r.strides)
      assert isinstance(cbuf, Var)
      rm = _row_major_strides(cshp)
      is_contig = isinstance(coff, Const) and coff.value == 0 and all(ir.same(a, b) for a, b in zip(cstr, rm))
      arr = ArrayVal(r.elt, cshp, buf=cbuf, offset=coff, strides=cstr, contig=is_contig)
      el.ssa_emitter.record_array(arr)
      el.record_store(arr)
      out_vals.append(arr)
    else:
      res_e = cloner.expr(r)
      if not isinstance(res_e, (Var, Const)):
        rv = Var("ad_r", res_e.type)
        asgn = Assign(rv, res_e)
        el.block.append(asgn)
        cloned_body.append(asgn)
        res_e = rv
      out_vals.append(res_e)
  if ad_ssa_fn is not None and cloned_body:
    el.ssa_emitter.record_ad_inline(cloned_body[0], len(cloned_body), ad_ssa_fn, param_actuals, out_vals)
  return out_vals


def _emit_or_lift_ssa(el, ir_fn: Function, *, run_loop_lift: bool = False) -> ssa.Function:
  """Emit 5-op SSA directly via ``el.ssa_emitter`` (and run SSA loop lifting when requested)."""
  if el is None or not hasattr(el, "ssa_emitter"):
    raise _SSAAdFallback("direct_ssa_unavailable")
  direct_fn, bailout = el.ssa_emitter.emit_function(ir_fn, lift_control_flow=True, verify=True, for_ad=True)
  if direct_fn is None:
    raise _SSAAdFallback(bailout or "direct_ssa_failed")
  if run_loop_lift:
    from .loop_lift import lift_ssa_loops

    has_legacy = bool((getattr(direct_fn, "_ssa_lift_stats", None) or {}).get("legacy_stmts"))
    if lift_ssa_loops(direct_fn, for_ad=True) and _cfg.config.verify:
      verify_ssa(direct_fn, f"frontend_ad loop_lift ({ir_fn.name})", allow_legacy=has_legacy)
  return direct_fn


def _lift_and_check_ssa(primal_fn: Function, *, el=None) -> ssa.Function:
  """Emit 5-op Value SSA directly and reject any unlifted ``LegacyStmt`` cleanly."""
  ssa_fn = _emit_or_lift_ssa(el, primal_fn, run_loop_lift=True)

  stmt_blame: dict[int, str] = getattr(primal_fn.scope, "_ssa_stmt_blame", {})
  legacy_stmts: list[ir.Stmt] = []
  has_unlifted_callsub = False

  def _collect_legacy(block: list[ssa.Stmt], cur_subs: list) -> None:
    nonlocal has_unlifted_callsub
    for st in block:
      if isinstance(st, ssa.CustomAD):
        # CustomAD.primal_body is opaque to AD (differentiated via s.vjp_rule / s.jvp_rule)
        continue
      if isinstance(st, ssa.LegacyStmt):
        legacy_stmts.append(st.stmt)
      if isinstance(st, ssa.CallSub):
        if not (0 <= st.sub_idx < len(cur_subs)) or not isinstance(cur_subs[st.sub_idx], ssa.Function):
          has_unlifted_callsub = True
      for sub in ssa.ssa_sub_blocks(st):
        _collect_legacy(sub, cur_subs)

  _collect_legacy(ssa_fn.body, ssa_fn.subfunctions)
  for sub in ssa_fn.subfunctions:
    if isinstance(sub, ssa.Function):
      _collect_legacy(sub.body, sub.subfunctions)
  if legacy_stmts:
    for lst in legacy_stmts:
      for sub in ir.walk_stmts([lst]):
        if isinstance(sub, (ir.Break, ir.Continue)):
          raise UnsupportedError("cannot differentiate a loop with break/continue")
    if stmt_blame:
      for lst in legacy_stmts:
        for sub in ir.walk_stmts([lst]):
          if (bname := stmt_blame.get(id(sub))) is not None:
            raise UnsupportedError(f"cannot differentiate through {bname}(): its derivative is not implemented")
    raise _SSAAdFallback(f"unlifted {type(legacy_stmts[0]).__name__}")
  if has_unlifted_callsub:
    raise _SSAAdFallback("unlifted CallSub")
  if stmt_blame:
    # Direct SSA emission + lift_ssa_loops lifts nested loops inside ssa.Map without LegacyStmt;
    # if an un-differentiable library call (e.g. convolve) emitted a nested loop or a variable-shape
    # inner Reduce referencing Map-local bounds, surface its blamed library name cleanly before AD.
    def _has_undiff_in_map(block: list[ssa.Stmt], map_local_uids: set[int] | None = None) -> bool:
      for st in block:
        if isinstance(st, ssa.CustomAD):
          continue
        if map_local_uids is not None:
          if isinstance(st, (ssa.ForRange, ssa.While)):
            if not any(c.iter_arg.dtype.kind == "f" or c.result.dtype.kind == "f" for c in st.carries):
              continue
            return True
          if isinstance(st, ssa.Reduce) and any(
            isinstance(n, ssa.Val) and n.uid in map_local_uids for d in st.shape for n in ssa.walk_ssa_expr(d)
          ):
            return True
        if isinstance(st, ssa.Map):
          local_uids = {v.uid for sub in walk_ssa_stmts(st.body) for v in ssa.ssa_stmt_defs(sub)}
          if _has_undiff_in_map(st.body, local_uids):
            return True
        else:
          for sub in ssa.ssa_sub_blocks(st):
            if _has_undiff_in_map(sub, map_local_uids):
              return True
      return False

    if _has_undiff_in_map(ssa_fn.body):
      for lst in ir.walk_stmts(primal_fn.body):
        if isinstance(lst, (ir.ForRange, ir.While)) and (bname := stmt_blame.get(id(lst))) is not None:
          if bname not in ("imap", "map", "vmap", "ragged_matmul"):
            raise UnsupportedError(f"cannot differentiate through {bname}(): its derivative is not implemented")
  if _cfg.config.verify:
    verify_level(ssa_fn, LoweringLevel.VALUE_SSA, f"frontend_ad lift ({primal_fn.name})", allow_legacy=False)
  ssa_fn = pre_ad_simplify_ssa(ssa_fn)
  if _cfg.config.verify:
    verify_level(ssa_fn, LoweringLevel.VALUE_SSA, f"frontend_ad simplify ({primal_fn.name})", allow_legacy=False)
  return ssa_fn


# ---------------------------------------------------------------------------
# Checkpoint & CustomAD tracing hooks (called while el._ssa_ad_ctx is active!)
# ---------------------------------------------------------------------------


def _is_packed_callsub_leaf(leaf: Any) -> bool:
  """Return True if ``_pack_callsub_args`` packs ``leaf`` as a runtime CallSub input."""
  if isinstance(leaf, ArrayVal):
    return True
  if isinstance(leaf, Expr):
    # Preserve non-float compile-time Constants (e.g. `full_matrices=False`, `compute_uv=True`) statically!
    if isinstance(leaf, Const) and not is_float(leaf):
      return False
    return True
  return False


def _pack_callsub_args(
  el,
  arg_tree: Any,
  sub_params: list[Var | ArrayParam],
  call_args: list[Expr],
  *,
  in_record: bool = False,
) -> Any:
  """Pack an arbitrary pytree into CallSub args + subfunction params."""
  if isinstance(arg_tree, RaggedArray):
    v_b = _pack_callsub_args(el, arg_tree.values, sub_params, call_args, in_record=True)
    o_b = _pack_callsub_args(el, arg_tree.offsets, sub_params, call_args, in_record=True)
    return RaggedArray(v_b, o_b)
  if record := record_type(arg_tree):
    return record.build(_pack_callsub_args(el, record.values(arg_tree), sub_params, call_args, in_record=True))
  if isinstance(arg_tree, tuple):
    return tuple(_pack_callsub_args(el, x, sub_params, call_args, in_record=in_record) for x in arg_tree)
  if isinstance(arg_tree, ArrayVal):
    c = _as_concrete_if_needed(el, arg_tree)
    if not c.contig:
      c = el.materialize(c, "ca_c")
    idx = len(sub_params)
    pbuf = Var(f"ca{idx}", c.buf.type)
    poff = Var(f"ca{idx}_o", Int64)
    pshp = tuple(Var(f"ca{idx}_n{k}", Int64) for k in range(c.rank))
    pstr = None if c.contig else tuple(Var(f"ca{idx}_s{k}", Int64) for k in range(c.rank))
    sub_params.append(ArrayParam(pbuf, poff, pshp, pstr, writes=False, disjoint=True))
    call_args.append(c.buf)
    call_args.append(c.offset)
    call_args.extend(c.shape)
    if pstr is not None:
      call_args.extend(c.strides)
    return ArrayVal(
      c.elt,
      c.shape,  # keep static Const shapes visible inside subfunction!
      buf=pbuf,
      offset=c.offset,
      strides=_row_major_strides(c.shape) if c.contig else c.strides,
      contig=c.contig,
    )
  if isinstance(arg_tree, Expr):
    if isinstance(arg_tree, Const) and not is_float(arg_tree):
      return arg_tree
    pv = Var(f"ca{len(sub_params)}", arg_tree.type.strong)
    sub_params.append(pv)
    call_args.append(arg_tree)
    return pv
  return arg_tree


@dataclass(slots=True)
class _ResInputRef:
  """Zero-copy residual reference aliasing a read-only CallSub input."""

  inp_idx: int


@dataclass(slots=True)
class _ResOutputRef:
  """Zero-copy residual reference aliasing an already-packed CallSub primal output."""

  out_idx: int


def _expr_same_ref(a: Expr, b: Expr) -> bool:
  if a is b:
    return True
  if isinstance(a, Var) and isinstance(b, Var):
    return a.uid == b.uid
  if isinstance(a, Const) and isinstance(b, Const):
    return a.type == b.type and a.value == b.value
  return False


def _array_matches_ref(leaf: ArrayVal, ref: ArrayVal) -> bool:
  if leaf.buf is None or ref.buf is None or leaf.buf.uid != ref.buf.uid:
    return False
  if leaf.elt != ref.elt or not leaf.contig or not ref.contig or len(leaf.shape) != len(ref.shape):
    return False
  if leaf.offset is None or ref.offset is None or not _expr_same_ref(leaf.offset, ref.offset):
    return False
  return all(_expr_same_ref(d1, d2) for d1, d2 in zip(leaf.shape, ref.shape))


def _collect_written_bufs_and_vars(stmts: list[Stmt]) -> tuple[set[int], set[int]]:
  """Collect buffer and scalar variable UIDs mutated anywhere inside ``stmts``."""
  written_bufs: set[int] = set()
  written_vars: set[int] = set()
  for st in ir.walk_stmts(stmts):
    if isinstance(st, Store):
      written_bufs.add(st.buf.uid)
    elif isinstance(st, ir.IndexScatter):
      for u in st.updates:
        written_bufs.add(u.buf.uid)
    elif isinstance(st, ir.IndexTile) and st.monoidal_tile is not None:
      for v in st.monoidal_tile.out_bufs.values():
        written_bufs.add(v.uid)
    elif isinstance(st, ir.CallSub):
      for a in st.args:
        if isinstance(a, Var) and isinstance(a.type, BufType):
          written_bufs.add(a.uid)
    elif isinstance(st, Assign):
      written_vars.add(st.var.uid)
    for e in ir.stmt_exprs(st):
      for n in ir.walk_expr(e):
        if isinstance(n, RtCall) and not n.pure:
          for a in n.args:
            if isinstance(a, Var) and isinstance(a.type, BufType):
              written_bufs.add(a.uid)
  return written_bufs, written_vars


def _build_res_alias_maps(
  bound_inputs: list[Any],
  sub_params: list[Var | ArrayParam],
  out_results: list[Expr | ArrayResult],
  sub_block: list[Stmt],
) -> tuple[dict[int, tuple[int, ArrayVal | None]], dict[int, tuple[int, ArrayVal]]]:
  """Build zero-copy lookup maps for residuals aliasing read-only inputs or primal outputs."""
  written_bufs, written_vars = _collect_written_bufs_and_vars(sub_block)
  param_buf_to_inp: dict[int, int] = {}
  param_var_to_inp: dict[int, int] = {}
  for inp_i, sp in enumerate(sub_params):
    if isinstance(sp, ArrayParam) and sp.buf.uid not in written_bufs:
      param_buf_to_inp[sp.buf.uid] = inp_i
    elif isinstance(sp, Var) and sp.uid not in written_vars:
      param_var_to_inp[sp.uid] = inp_i

  res_input_map: dict[int, tuple[int, ArrayVal | None]] = {}
  for arg in bound_inputs:
    for leaf in flatten_tree(arg)[0]:
      if isinstance(leaf, ArrayVal) and leaf.buf is not None and leaf.buf.uid in param_buf_to_inp:
        res_input_map[leaf.buf.uid] = (param_buf_to_inp[leaf.buf.uid], leaf)
      elif isinstance(leaf, Var) and leaf.uid in param_var_to_inp:
        res_input_map[leaf.uid] = (param_var_to_inp[leaf.uid], None)

  res_output_map: dict[int, tuple[int, ArrayVal]] = {}
  for out_i, r in enumerate(out_results):
    if isinstance(r, ArrayResult) and isinstance(r.buf, Var) and r.buf.uid not in res_input_map:
      res_output_map[r.buf.uid] = (
        out_i,
        ArrayVal(r.elt, r.shape, buf=r.buf, offset=r.offset, strides=r.strides, contig=True),
      )
  return res_input_map, res_output_map


def _bind_res_ssa_val(
  r_ssa: ssa.Val | Expr,
  label: str,
  bwd_params: list[Var | ArrayParam],
  bwd_ssa_actuals: list[ssa.Val | ir.Expr],
  bound_cache: dict[int, Any] | None = None,
) -> Any:
  """Bind an SSA residual/input value as a backward IR parameter (deduplicating repeated refs)."""
  if bound_cache is not None and isinstance(r_ssa, ssa.Val) and r_ssa.uid in bound_cache:
    return bound_cache[r_ssa.uid]
  if isinstance(r_ssa, ssa.Val) and r_ssa.is_tensor:
    av, ap = _make_ssa_array_val_from_val(r_ssa, label)
    bwd_params.append(ap)
    bwd_ssa_actuals.append(r_ssa)
    res: Any = av
  elif isinstance(r_ssa, ssa.Val):
    rv = Var(label, r_ssa.dtype)
    bwd_params.append(rv)
    bwd_ssa_actuals.append(r_ssa)
    res = rv
  else:
    rv = Var(label, r_ssa.type.strong)
    bwd_params.append(rv)
    bwd_ssa_actuals.append(r_ssa)
    res = rv
  if bound_cache is not None and isinstance(r_ssa, ssa.Val):
    bound_cache[r_ssa.uid] = res
  return res


def _extract_uniform_scalar_adj(vjp_builder, adj_val: ssa.Val) -> tuple[bool, ssa.Val | Expr | None]:
  """If ``adj_val`` is a pure loop-invariant broadcast tensor, return ``(True, scalar_expr)``."""
  if not isinstance(adj_val, ssa.Val) or not adj_val.is_tensor:
    return False, None
  def_map: dict[int, ssa.Stmt] = {}
  for st in vjp_builder.bwd_body:
    for d in ssa.ssa_stmt_defs(st):
      def_map[d.uid] = st

  memo: dict[int, tuple[bool, ssa.Val | Expr | None]] = {}

  def _resolve_expr(e: Expr, idx_uids: set[int], local_defs: dict[int, Expr]) -> tuple[bool, Expr | None]:
    if isinstance(e, Const):
      return True, e
    if isinstance(e, ssa.TensorGet):
      ok_t, inner_s = _resolve_tensor(e.tensor)
      if not ok_t or inner_s is None:
        return False, None
      return True, inner_s
    if isinstance(e, ssa.Val):
      if e.uid in local_defs:
        return _resolve_expr(local_defs[e.uid], idx_uids, local_defs)
      if e.uid in getattr(vjp_builder, "unit_cot_uids", ()):
        return True, Const(1.0, e.dtype)
      st = def_map.get(e.uid)
      if isinstance(st, ssa.Const):
        return _resolve_expr(st.value, idx_uids, local_defs)
      if e.is_tensor:
        return False, None
      return True, e
    if isinstance(e, Var):
      if e.uid in idx_uids:
        return False, None
      if e.uid in local_defs:
        return _resolve_expr(local_defs[e.uid], idx_uids, local_defs)
      return True, e
    if isinstance(e, ir.Cast):
      ok_v, v = _resolve_expr(e.arg, idx_uids, local_defs)
      if not ok_v or v is None:
        return False, None
      if isinstance(v, Const):
        return True, cast(v, e.type.strong)
      if v.type.strong == e.type.strong:
        return True, v
      return False, None
    if isinstance(e, ir.Prim) and e.op == "add" and len(e.args) == 2:
      ok_a, a = _resolve_expr(e.args[0], idx_uids, local_defs)
      ok_b, b = _resolve_expr(e.args[1], idx_uids, local_defs)
      if not (ok_a and ok_b and a is not None and b is not None):
        return False, None
      if isinstance(a, Const) and float(a.value) == 0.0:
        return True, b
      if isinstance(b, Const) and float(b.value) == 0.0:
        return True, a
      if isinstance(a, Const) and isinstance(b, Const):
        return True, Const(float(a.value) + float(b.value), e.type.strong)
      return False, None
    if isinstance(e, ir.Prim) and e.op == "mul" and len(e.args) == 2:
      ok_a, a = _resolve_expr(e.args[0], idx_uids, local_defs)
      ok_b, b = _resolve_expr(e.args[1], idx_uids, local_defs)
      if not (ok_a and ok_b and a is not None and b is not None):
        return False, None
      if isinstance(a, Const) and float(a.value) == 1.0:
        return True, b
      if isinstance(b, Const) and float(b.value) == 1.0:
        return True, a
      if isinstance(a, Const) and isinstance(b, Const):
        return True, Const(float(a.value) * float(b.value), e.type.strong)
      return False, None
    return False, None

  def _resolve_tensor(tv: ssa.Val) -> tuple[bool, ssa.Val | Expr | None]:
    if tv.uid in memo:
      return memo[tv.uid]
    memo[tv.uid] = (False, None)
    def_st = def_map.get(tv.uid)
    if isinstance(def_st, ssa.LiteralTensor):
      if def_st.fill_value is not None:
        ok, s_val = _resolve_expr(def_st.fill_value, set(), {})
        if ok and isinstance(s_val, (Const, ssa.Val, Var)):
          memo[tv.uid] = (True, s_val)
          return True, s_val
      elif def_st.zero:
        z = _zero_const(tv.dtype)
        memo[tv.uid] = (True, z)
        return True, z
      return False, None
    if isinstance(def_st, ssa.Scatter) and def_st.where is None and len(def_st.updates) == 1:
      upd = def_st.updates[0]
      if upd.op not in ("add", "assign"):
        return False, None
      assert isinstance(tv.ty, TensorType)
      if (
        len(def_st.indices) == len(def_st.dests) == len(def_st.shape) == len(tv.ty.shape)
        and all(isinstance(d, Var) and d.uid == iv.uid for d, iv in zip(def_st.dests, def_st.indices))
        and all(
          _expr_same_ref(d1, d2) or (hasattr(vjp_builder, "_dims_equal") and vjp_builder._dims_equal(d1, d2))
          for d1, d2 in zip(def_st.shape, tv.ty.shape)
        )
      ):
        idx_uids = {v.uid for v in def_st.indices}
        local_defs: dict[int, Expr] = {}
        for bst in def_st.body:
          if isinstance(bst, ssa.Const):
            local_defs[bst.result.uid] = bst.value
          elif isinstance(bst, ir.Assign):
            local_defs[bst.var.uid] = bst.value
          else:
            return False, None
        ok_u, u_val = _resolve_expr(upd.value, idx_uids, local_defs)
        if not (ok_u and isinstance(u_val, (Const, ssa.Val, Var))):
          return False, None
        if upd.op == "assign":
          memo[tv.uid] = (True, u_val)
          return True, u_val
        init_t = def_st.init_tensor[0] if isinstance(def_st.init_tensor, tuple) else def_st.init_tensor
        ok_i, i_val = _resolve_tensor(init_t)
        if ok_i and isinstance(i_val, Const) and float(i_val.value) == 0.0:
          memo[tv.uid] = (True, u_val)
          return True, u_val
        if ok_i and isinstance(i_val, Const) and isinstance(u_val, Const):
          c = Const(float(i_val.value) + float(u_val.value), tv.dtype)
          memo[tv.uid] = (True, c)
          return True, c
      return False, None
    if not (isinstance(def_st, ssa.Map) and len(def_st.results) == 1 and len(def_st.yields) == 1):
      return False, None
    idx_uids = {v.uid for v in def_st.indices}
    local_defs: dict[int, Expr] = {}
    for bst in def_st.body:
      if isinstance(bst, ssa.Const):
        local_defs[bst.result.uid] = bst.value
      elif isinstance(bst, ir.Assign):
        local_defs[bst.var.uid] = bst.value
      else:
        return False, None
    ok, scalar_e = _resolve_expr(def_st.yields[0], idx_uids, local_defs)
    if ok and isinstance(scalar_e, (Const, ssa.Val, Var)):
      memo[tv.uid] = (True, scalar_e)
      return True, scalar_e
    return False, None

  return _resolve_tensor(adj_val)


def _make_uniform_scalar_array(dtype: ScalarType, shape: tuple[Expr, ...], scalar: Expr) -> ArrayVal:
  """Create a zero-cost delayed ``ArrayVal`` representing a uniform broadcast of ``scalar``."""

  def _fn(_idx: tuple[Expr, ...], _s: Expr = scalar) -> Expr:
    return _s

  _fn._uniform_scalar = scalar  # type: ignore[attr-defined]
  return ArrayVal(dtype, shape, fn=_fn, cost=0, reads=())


def _pack_callsub_outputs(
  el,
  raw_out: Any,
  param_buf_uids: set[int],
  sub_defined_uids: set[int] | None = None,
  exported_dims: dict[int, Var] | None = None,
  extra_dim_results: list[Expr | ArrayResult] | None = None,
  extra_dim_outs: list[Var] | None = None,
  *,
  res_input_map: dict[int, tuple[int, ArrayVal | None]] | None = None,
  res_output_map: dict[int, tuple[int, ArrayVal]] | None = None,
) -> tuple[list[Expr | ArrayResult], list[Var], Any]:
  """Materialize outputs of a subfunction and create matching outer CallSub ``outs`` vars & pytree."""
  leaves, spec = flatten_tree(raw_out)
  sub_results: list[Expr | ArrayResult] = []
  call_outs: list[Var] = []
  outer_leaves: list[Any] = []

  def _outer_dim(d: Expr) -> Expr:
    if (
      sub_defined_uids is not None
      and exported_dims is not None
      and extra_dim_results is not None
      and extra_dim_outs is not None
      and isinstance(d, Var)
      and d.uid in sub_defined_uids
    ):
      if d.uid not in exported_dims:
        od = Var(f"{d.name}_o", d.type.strong)
        exported_dims[d.uid] = od
        extra_dim_results.append(d)
        extra_dim_outs.append(od)
      return exported_dims[d.uid]
    return d

  for leaf in leaves:
    if isinstance(leaf, ArrayVal):
      if res_input_map is not None and leaf.buf is not None and leaf.buf.uid in res_input_map:
        inp_i, orig_av = res_input_map[leaf.buf.uid]
        if orig_av is not None and _array_matches_ref(leaf, orig_av):
          outer_leaves.append(_ResInputRef(inp_i))
          continue
      if res_output_map is not None and leaf.buf is not None and leaf.buf.uid in res_output_map:
        out_i, out_av = res_output_map[leaf.buf.uid]
        if _array_matches_ref(leaf, out_av):
          outer_leaves.append(_ResOutputRef(out_i))
          continue
      if leaf.buf is None or not leaf.contig or leaf.buf.uid in param_buf_uids:
        leaf = el.materialize(leaf, "co")
      sub_results.append(ArrayResult(leaf.buf, leaf.offset, leaf.shape, leaf.strides, leaf.elt))
      obuf = Var(f"co{len(call_outs)}", leaf.buf.type)
      call_outs.append(obuf)
      oshp = tuple(_outer_dim(d) for d in leaf.shape)
      outer_leaves.append(
        ArrayVal(leaf.elt, oshp, buf=obuf, offset=ZERO, strides=_row_major_strides(oshp), contig=True)
      )
    elif isinstance(leaf, Expr):
      if res_input_map is not None and isinstance(leaf, Var) and leaf.uid in res_input_map:
        inp_i, orig_av = res_input_map[leaf.uid]
        if orig_av is None:
          outer_leaves.append(_ResInputRef(inp_i))
          continue
      sub_results.append(leaf)
      ov = Var(f"co{len(call_outs)}", leaf.type.strong)
      call_outs.append(ov)
      outer_leaves.append(ov)
    else:
      outer_leaves.append(leaf)
  return sub_results, call_outs, unflatten_tree(outer_leaves, spec)


def _capture_sub_free_vars(
  sub_block: list[Stmt],
  sub_results: list[Expr | ArrayResult],
  sub_params: list[Var | ArrayParam],
  call_args: list[Expr],
) -> None:
  free_s, free_b = _collect_free_vars(sub_block, sub_results, [], sub_params)
  existing_uids = {p.uid for p in sub_params if isinstance(p, Var)}
  for p in sub_params:
    if isinstance(p, ArrayParam):
      for e in (p.offset, *p.shape, *(p.strides or ())):
        if isinstance(e, Var):
          existing_uids.add(e.uid)
  for v in free_s:
    if v.uid not in existing_uids:
      sub_params.append(v)
      call_args.append(v)
      existing_uids.add(v.uid)
  for bv in free_b:
    off_v = Var(f"{bv.name}_co", Int64)
    len_v = Var(f"{bv.name}_cl", Int64)
    sub_params.append(ArrayParam(bv, off_v, (len_v,), None, writes=False, disjoint=False))
    call_args.extend((bv, Const(0, Int64), Const(1, Int64)))


def trace_checkpoint_call(el, fn, args: list, kwargs: dict):
  """Elaborate ``par.checkpoint(fn)(*args, **kwargs)`` as an SSA ``Checkpoint`` hook."""
  ctx: _SSAADTraceCtx = el._ssa_ad_ctx
  sub_params: list[Var | ArrayParam] = []
  call_args: list[Expr] = []
  bound_args = [_pack_callsub_args(el, a, sub_params, call_args) for a in args]
  bound_kwargs = {k: _pack_callsub_args(el, v, sub_params, call_args) for k, v in kwargs.items()}
  sub_block: list[Stmt] = []
  sub_scope = Scope("checkpoint")
  param_buf_uids = {p.buf.uid for p in sub_params if isinstance(p, ArrayParam)}
  with el.in_block(sub_block, sub_scope):
    raw_out = el.call(fn, bound_args, bound_kwargs)
    sub_results, call_outs, outer_out = _pack_callsub_outputs(el, raw_out, param_buf_uids)
  _capture_sub_free_vars(sub_block, sub_results, sub_params, call_args)
  sub_fn = Function(f"ckpt_{getattr(fn, 'name', 'fn')}", sub_params, sub_block, sub_results, sub_scope, loc=el.loc())
  sub_idx = len(ctx.subfunctions)
  ctx.subfunctions.append(sub_fn)
  ctx.hooks[sub_idx] = ("checkpoint",)
  el.emit(ir.CallSub(sub_idx, tuple(call_args), tuple(call_outs)))
  return outer_out


def _make_ssa_array_val_from_val(v: ssa.Val, name: str) -> tuple[ArrayVal, ArrayParam]:
  assert isinstance(v.ty, TensorType)
  pbuf = Var(name, BufType(v.ty.dtype))
  shp = tuple(v.ty.shape)
  strs = _row_major_strides(shp)
  ap = ArrayParam(pbuf, ZERO, shp, None, writes=False, disjoint=True)
  return ArrayVal(v.ty.dtype, shp, buf=pbuf, offset=ZERO, strides=strs, contig=True), ap


def trace_custom_vjp_call(el, fn, fwd, bwd, args: list, kwargs: dict):
  """Elaborate ``@custom_vjp`` / ``@vjp_for`` as an SSA ``CustomAD`` hook."""
  ctx: _SSAADTraceCtx = el._ssa_ad_ctx
  if kwargs:
    raise el.error(UnsupportedError, "custom_vjp functions under grad do not yet accept keyword arguments")
  if fwd is None:
    raise el.error(UnsupportedError, f"custom_vjp rule for {getattr(fn, '__name__', 'function')} was not registered")

  sub_params: list[Var | ArrayParam] = []
  call_args: list[Expr] = []
  bound_args = [_pack_callsub_args(el, a, sub_params, call_args) for a in args]
  arg_leaves_per_arg = [flatten_tree(a) for a in args]
  sub_block: list[Stmt] = []
  sub_scope = Scope("custom_vjp_fwd")
  param_buf_uids = {p.buf.uid for p in sub_params if isinstance(p, ArrayParam)}
  saved_el_ctx = el.capture()

  # Disable custom_vjp re-entry during fwd execution (matches legacy `with tape.computing(el):`)
  el._ssa_ad_ctx = None
  try:
    with el.in_block(sub_block, sub_scope):
      pair = el.call(fwd, bound_args, {})
  finally:
    el._ssa_ad_ctx = ctx
  with el.in_block(sub_block, sub_scope):
    if not isinstance(pair, tuple) or len(pair) != 2:
      expected = "(output, pullback)" if bwd is None else "(output, residuals)"
      raise el.error(TypeInferenceError, f"custom VJP forward rule must return a 2-tuple {expected}")
    raw_out, second = pair
    sub_def_uids = {v.uid for st in ir.walk_stmts(sub_block) for v in ir.stmt_defs(st)}
    exported_dims: dict[int, Var] = {}
    dim_results: list[Expr | ArrayResult] = []
    dim_call_vars: list[Var] = []
    out_results, out_call_vars, outer_out = _pack_callsub_outputs(
      el, raw_out, param_buf_uids, sub_def_uids, exported_dims, dim_results, dim_call_vars
    )
    out_leaves, out_spec = flatten_tree(outer_out)
    n_outputs = len(out_call_vars)

    closure_inp_refs: dict[str, int] = {}
    closure_res_keys: list[str] = []
    res_input_map, res_output_map = _build_res_alias_maps(bound_args, sub_params, out_results, sub_block)
    if bwd is not None:
      res_results, res_call_vars, outer_res = _pack_callsub_outputs(
        el,
        second,
        param_buf_uids,
        sub_def_uids,
        exported_dims,
        dim_results,
        dim_call_vars,
        res_input_map=res_input_map,
        res_output_map=res_output_map,
      )
      res_leaves, res_spec = flatten_tree(outer_res)
      n_residuals = len(res_call_vars)
    elif isinstance(second, Closure) and hasattr(second.frame, "env"):
      # Closure-style pullback(g_out): capture forward inputs (zero-copy) & forward intermediates as residuals!
      param_buf_to_inp: dict[int, int] = {}
      param_var_to_inp: dict[int, int] = {}
      for inp_i, sp in enumerate(sub_params):
        if isinstance(sp, ArrayParam):
          param_buf_to_inp[sp.buf.uid] = inp_i
        elif isinstance(sp, Var):
          param_var_to_inp[sp.uid] = inp_i
      closure_res_vals: list[Any] = []
      for k, v in second.frame.env.items():
        if isinstance(v, ArrayVal) and v.buf is not None and v.buf.uid in param_buf_to_inp:
          closure_inp_refs[k] = param_buf_to_inp[v.buf.uid]
        elif isinstance(v, Var) and v.uid in param_var_to_inp:
          closure_inp_refs[k] = param_var_to_inp[v.uid]
        elif isinstance(v, (ArrayVal, Expr, tuple, RaggedArray)) or record_type(v) is not None:
          closure_res_keys.append(k)
          closure_res_vals.append(v)
      if closure_res_vals:
        res_results, res_call_vars, outer_res = _pack_callsub_outputs(
          el, tuple(closure_res_vals), param_buf_uids, sub_def_uids, exported_dims, dim_results, dim_call_vars
        )
        res_leaves, res_spec = flatten_tree(outer_res)
        n_residuals = len(res_call_vars)
      else:
        res_results, res_call_vars, res_leaves, res_spec, n_residuals = [], [], [], None, 0
    else:
      res_results, res_call_vars, res_leaves, res_spec, n_residuals = [], [], [], None, 0

  all_sub_results = [*out_results, *res_results, *dim_results]
  all_call_outs = [*out_call_vars, *res_call_vars, *dim_call_vars]
  n_residuals_total = n_residuals + len(dim_call_vars)
  _capture_sub_free_vars(sub_block, all_sub_results, sub_params, call_args)
  sub_fn = Function(
    f"cvjp_{getattr(fn, 'name', 'fn')}", sub_params, sub_block, all_sub_results, sub_scope, loc=el.loc()
  )

  # Build SSA-level VJP rule callback invoked inside _VJPBuilder._vjp_custom_ad!
  def _ssa_vjp_rule(vjp_builder, stmt: ssa.CustomAD) -> None:
    bwd_params: list[Var | ArrayParam] = []
    bwd_ssa_actuals: list[ssa.Val | ir.Expr] = []

    # 1. Bind cotangent tree g_out from vjp_builder.adj[stmt.outputs]
    g_leaves: list[Any] = []
    out_val_pos = 0
    for ol in out_leaves:
      if isinstance(ol, (ArrayVal, Expr)):
        o_ssa = stmt.outputs[out_val_pos]
        out_val_pos += 1
        adj_o = vjp_builder.adj.get(o_ssa.uid)
        if o_ssa.is_tensor:
          assert isinstance(o_ssa.ty, TensorType)
          if adj_o is None:
            adj_o = _emit_zero_tensor(vjp_builder.bwd_body, o_ssa.ty, f"gz_{o_ssa.name}")
          av, ap = _make_ssa_array_val_from_val(o_ssa, f"g_{o_ssa.name}")
          bwd_params.append(ap)
          bwd_ssa_actuals.append(adj_o)
          g_leaves.append(av)
        else:
          gv = Var(f"g_{o_ssa.name}", o_ssa.dtype)
          bwd_params.append(gv)
          bwd_ssa_actuals.append(adj_o if adj_o is not None else _zero_const(o_ssa.dtype))
          g_leaves.append(gv)
      else:
        g_leaves.append(ol)
    g_tree = unflatten_tree(g_leaves, out_spec)

    # 2. Bind residuals tree (explicit residuals or closure-captured env values)
    res_tree: Any = None
    rebound_pullback: Any = second
    if bwd is not None or closure_res_keys or closure_inp_refs:
      if res_spec is not None:
        r_leaves: list[Any] = []
        res_val_pos = 0
        bound_res_cache: dict[int, Any] = {}
        for rl in res_leaves:
          if isinstance(rl, _ResInputRef):
            in_ssa = stmt.inputs[rl.inp_idx]
            r_leaves.append(
              _bind_res_ssa_val(in_ssa, f"res_in{rl.inp_idx}", bwd_params, bwd_ssa_actuals, bound_res_cache)
            )
          elif isinstance(rl, _ResOutputRef):
            o_ssa = stmt.outputs[rl.out_idx]
            r_leaves.append(
              _bind_res_ssa_val(o_ssa, f"res_out{rl.out_idx}", bwd_params, bwd_ssa_actuals, bound_res_cache)
            )
          elif isinstance(rl, (ArrayVal, Expr)):
            r_ssa = stmt.residuals[res_val_pos]
            res_val_pos += 1
            r_leaves.append(_bind_res_ssa_val(r_ssa, f"res_{r_ssa.name}", bwd_params, bwd_ssa_actuals, bound_res_cache))
          else:
            r_leaves.append(rl)
        res_tree = unflatten_tree(r_leaves, res_spec)
      if bwd is None and isinstance(second, Closure):
        import copy as _copy

        new_env = dict(second.frame.env)
        for k, inp_i in closure_inp_refs.items():
          if inp_i < len(stmt.inputs):
            in_ssa = stmt.inputs[inp_i]
            if isinstance(in_ssa, ssa.Val) and in_ssa.is_tensor:
              av, ap = _make_ssa_array_val_from_val(in_ssa, f"cin_{k}")
              bwd_params.append(ap)
              bwd_ssa_actuals.append(in_ssa)
              new_env[k] = av
            elif isinstance(in_ssa, ssa.Val):
              iv = Var(f"cin_{k}", in_ssa.dtype)
              bwd_params.append(iv)
              bwd_ssa_actuals.append(in_ssa)
              new_env[k] = iv
            elif isinstance(in_ssa, Expr):
              iv = Var(f"cin_{k}", in_ssa.type.strong)
              bwd_params.append(iv)
              bwd_ssa_actuals.append(in_ssa)
              new_env[k] = iv
        if closure_res_keys and isinstance(res_tree, tuple):
          for k, val in zip(closure_res_keys, res_tree):
            new_env[k] = val
        rebound_frame = _copy.copy(second.frame)
        rebound_frame.env = new_env
        rebound_pullback = Closure(second.node, rebound_frame, second.defaults, second.kw_defaults, second.name)

    # 3. Elaborate bwd(res_tree, g_tree) or rebound_pullback(g_tree) cleanly into IR
    b_block: list[Stmt] = []
    b_scope = Scope("custom_vjp_bwd")
    b_subfuncs: list[ir.Function] = []
    b_hooks: dict[int, tuple] = {}
    saved_ssa_ctx = getattr(el, "_ssa_ad_ctx", None)
    el._ssa_ad_ctx = None
    try:
      with el.restored(saved_el_ctx):
        with el.in_block(b_block, b_scope):
          if bwd is None:
            d_args_raw = el.call(rebound_pullback, [g_tree], {})
          else:
            d_args_raw = el.call(bwd, [res_tree, g_tree], {})
          if len(args) == 1:
            if isinstance(d_args_raw, tuple) and len(d_args_raw) == 1 and not isinstance(args[0], tuple):
              d_args_tuple = (d_args_raw[0],)
            else:
              d_args_tuple = (d_args_raw,)
          else:
            if not isinstance(d_args_raw, tuple) or len(d_args_raw) != len(args):
              raise el.error(
                TypeInferenceError,
                f"custom_vjp backward rule must return a {len(args)}-tuple of cotangents",
              )
            d_args_tuple = d_args_raw
          b_param_bufs = {p.buf.uid for p in bwd_params if isinstance(p, ArrayParam)}
          # Materialize every float cotangent leaf
          b_ir_results: list[Expr | ArrayResult] = []
          b_leaf_kinds: list[tuple[int, int]] = []  # (input_ssa_idx, b_ir_res_idx)
          inp_ssa_cursor = 0
          for _arg_i, (d_arg, (a_leaves, _)) in enumerate(zip(d_args_tuple, arg_leaves_per_arg)):
            d_leaves, _ = flatten_tree(d_arg) if d_arg is not None else ([None] * len(a_leaves), None)
            for al, dl in zip(a_leaves, d_leaves):
              if _is_packed_callsub_leaf(al):
                if dl is not None and isinstance(al, ArrayVal) and al.elt.kind == "f":
                  da = el.as_array(dl)
                  da = el.cast_array(da, al.elt)
                  if da.buf is None or not da.contig or da.buf.uid in b_param_bufs:
                    da = el.materialize(da, "cbwd_g")
                  b_leaf_kinds.append((inp_ssa_cursor, len(b_ir_results)))
                  b_ir_results.append(ArrayResult(da.buf, da.offset, da.shape, da.strides, da.elt))
                elif dl is not None and isinstance(al, Expr) and is_float(al):
                  ds = cast(el.as_scalar(dl, "custom_vjp cotangent"), al.type.strong)
                  b_leaf_kinds.append((inp_ssa_cursor, len(b_ir_results)))
                  b_ir_results.append(ds)
                inp_ssa_cursor += 1
    finally:
      el._ssa_ad_ctx = saved_ssa_ctx

    # Capture any free vars referenced inside bwd (e.g. closure captures)
    free_s, free_b = _collect_free_vars(b_block, b_ir_results, b_subfuncs, bwd_params)
    if free_b:
      raise _SSAAdFallback("custom_vjp backward rule captured an outer buffer directly")
    for fv in free_s:
      bwd_params.append(fv)
      bwd_ssa_actuals.append(fv)

    bwd_ir_fn = Function(
      f"cbwd_{stmt.name}", bwd_params, b_block, b_ir_results, b_scope, loc=el.loc(), subfunctions=b_subfuncs
    )
    bwd_ir_fn._ssa_ad_hooks = b_hooks
    bwd_raw_ssa = _emit_or_lift_ssa(el, bwd_ir_fn)
    bwd_has_legacy = any(isinstance(st, ssa.LegacyStmt) for st in walk_ssa_stmts(bwd_raw_ssa.body))

    vm: dict[int, ir.Expr] = {}
    sm: dict[int, ir.Expr] = {}
    if bwd_has_legacy:
      # Preserve internal BridgeToBuf/BridgeFromBuf stmts intact; replace entry ArrayParam BridgeFromBufs
      # with BridgeToBuf(act, p.buf, define_buf=True) so legacy stmts inside CustomAD see p.buf defined!
      pre_bridges: list[ssa.Stmt] = []
      entry_buf_uids: set[int] = set()
      for ir_p, act in zip(bwd_ir_fn.params, bwd_ssa_actuals):
        if isinstance(ir_p, ArrayParam):
          entry_buf_uids.add(ir_p.buf.uid)
          pt = bwd_raw_ssa.param_tensors.get(ir_p.buf.uid)
          if pt is not None and isinstance(act, ssa.Val):
            sm[pt.uid] = act
          if isinstance(act, ssa.Val):
            pre_bridges.append(ssa.BridgeToBuf(act, ir_p.buf, define_buf=True))
        elif isinstance(ir_p, Var):
          vm[ir_p.uid] = act  # type: ignore[assignment]
      raw_body_filtered = [
        st for st in bwd_raw_ssa.body if not (isinstance(st, ssa.BridgeFromBuf) and st.buf.uid in entry_buf_uids)
      ]
      spliced = _clone_ssa_block(raw_body_filtered, vm, sm, suffix="_cvb")
      # Resolve final results from bwd_raw_ssa.results (mapping ArrayResult.buf -> latest SSA Val)
      buf_latest: dict[int, ssa.Val] = {}
      for st in spliced:
        if isinstance(st, ssa.BridgeToBuf):
          buf_latest[st.buf.uid] = st.tensor
        elif isinstance(st, ssa.BridgeFromBuf):
          buf_latest[st.buf.uid] = st.result
      for orig_uid, mapped in sm.items():
        if isinstance(mapped, ssa.Val):
          ir_v = bwd_raw_ssa.val_to_ir_var.get(orig_uid)
          if ir_v is not None and isinstance(ir_v.type, BufType):
            buf_latest.setdefault(ir_v.uid, mapped)
      spliced_results: list[ir.Expr] = []
      for r in bwd_raw_ssa.results:
        if isinstance(r, ArrayResult):
          if isinstance(r.buf, ssa.Val):
            spliced_results.append(subst_ssa_expr(r.buf, vm, sm))
          elif isinstance(r.buf, Var) and r.buf.uid in buf_latest:
            spliced_results.append(buf_latest[r.buf.uid])
          else:
            assert isinstance(r.buf, Var)
            r_shp = tuple(subst_ssa_expr(d, vm, sm) for d in r.shape)
            rv = ssa.Val(f"{r.buf.name}_out", TensorType(r.elt, r_shp))
            spliced.append(ssa.BridgeFromBuf(rv, r.buf, offset=subst_ssa_expr(r.offset, vm, sm), writable=False))
            spliced_results.append(rv)
        else:
          spliced_results.append(subst_ssa_expr(r, vm, sm))
      wrap_outs_list: list[ssa.Val] = []
      for k, (r_spliced, r_ir) in enumerate(zip(spliced_results, b_ir_results)):
        if isinstance(r_ir, ArrayResult):
          true_shp = tuple(subst_ssa_expr(d, vm, sm) for d in r_ir.shape)
          wrap_outs_list.append(ssa.Val(f"cbw_{k}", TensorType(r_ir.elt, true_shp)))
        else:
          ty_k = r_spliced.ty if isinstance(r_spliced, ssa.Val) else r_spliced.type.strong
          wrap_outs_list.append(ssa.Val(f"cbw_{k}", ty_k))
      wrap_outs = tuple(wrap_outs_list)
      vjp_builder.bwd_body.append(
        ssa.CustomAD(
          name=f"{stmt.name}_bwd",
          inputs=tuple(a for a in bwd_ssa_actuals if isinstance(a, ir.Expr)),
          outputs=wrap_outs,
          primal_body=[*pre_bridges, *spliced],
          primal_yields=tuple(spliced_results),
          residuals=(),
          residual_yields=(),
          vjp_rule=None,
          jvp_rule=None,
        )
      )
      for v in wrap_outs:
        vjp_builder.val_by_uid[v.uid] = v
      spliced_results = list(wrap_outs)
    else:
      bwd_ssa_fn = pre_ad_simplify_ssa(_normalize_ssa_for_ad(bwd_raw_ssa))
      for bp, act in zip(bwd_ssa_fn.params, bwd_ssa_actuals):
        if isinstance(bp, ssa.Val):
          if isinstance(act, ssa.Val):
            sm[bp.uid] = act
          else:
            cv = _emit_const(vjp_builder.bwd_body, act, f"cb_{bp.name}")
            sm[bp.uid] = cv
        elif isinstance(bp, ir.Var):
          vm[bp.uid] = act  # type: ignore[assignment]
      spliced = _clone_ssa_block(bwd_ssa_fn.body, vm, sm, suffix="_cvb")
      spliced_results = [subst_ssa_expr(r, vm, sm) if isinstance(r, ir.Expr) else r for r in bwd_ssa_fn.results]
      for sub in walk_ssa_stmts(spliced):
        for v in ssa.ssa_stmt_defs(sub):
          vjp_builder.val_by_uid[v.uid] = v
      vjp_builder.bwd_body.extend(spliced)

    for inp_pos, res_pos in b_leaf_kinds:
      if inp_pos >= len(stmt.inputs):
        continue
      inp_val = stmt.inputs[inp_pos]
      g_val = spliced_results[res_pos]
      if isinstance(inp_val, ssa.Val) and inp_val.is_tensor:
        assert isinstance(g_val, ssa.Val) and g_val.is_tensor
        vjp_builder._add_tensor_adj(inp_val, g_val)
      elif isinstance(inp_val, ir.Expr) and is_float(inp_val):
        vjp_builder._backprop_top_level(vjp_builder._resolve_expr_remat(inp_val), g_val)

  sub_idx = len(ctx.subfunctions)
  ctx.subfunctions.append(sub_fn)
  ctx.hooks[sub_idx] = (
    "custom_ad",
    getattr(fn, "name", getattr(fn, "__name__", "custom_vjp")),
    n_outputs,
    n_residuals_total,
    _ssa_vjp_rule,
    None,
  )
  el.emit(ir.CallSub(sub_idx, tuple(call_args), tuple(all_call_outs)))
  return outer_out


def trace_custom_jvp_call(el, fn, jvp_rule, args: list, kwargs: dict, *, flat_args: bool = False):
  """Elaborate ``@custom_jvp`` / ``@jvp_for`` as an SSA ``CustomAD`` hook."""
  ctx: _SSAADTraceCtx = el._ssa_ad_ctx
  if kwargs:
    raise el.error(UnsupportedError, "custom_jvp() does not currently support keyword arguments inside jvp()")
  if jvp_rule is None:
    return el.call(fn, args, kwargs)

  sub_params: list[Var | ArrayParam] = []
  call_args: list[Expr] = []
  bound_args = [_pack_callsub_args(el, a, sub_params, call_args) for a in args]
  arg_specs = [flatten_tree(a) for a in args]
  sub_block: list[Stmt] = []
  sub_scope = Scope("custom_jvp_primal")
  param_buf_uids = {p.buf.uid for p in sub_params if isinstance(p, ArrayParam)}
  saved_el_ctx = el.capture()

  el._ssa_ad_ctx = None
  try:
    with el.in_block(sub_block, sub_scope):
      raw_out = el.call(fn, bound_args, {})
  finally:
    el._ssa_ad_ctx = ctx
  with el.in_block(sub_block, sub_scope):
    sub_def_uids = {v.uid for st in ir.walk_stmts(sub_block) for v in ir.stmt_defs(st)}
    exported_dims: dict[int, Var] = {}
    dim_results: list[Expr | ArrayResult] = []
    dim_call_vars: list[Var] = []
    out_results, out_call_vars, outer_out = _pack_callsub_outputs(
      el, raw_out, param_buf_uids, sub_def_uids, exported_dims, dim_results, dim_call_vars
    )
    out_leaves, out_spec = flatten_tree(outer_out)
    n_outputs = len(out_call_vars)

  # Map each exported dynamic output dimension back to the (stmt_out_pos, axis) that owns it
  arr_out_by_pos: dict[int, ArrayVal] = {}
  _pos = 0
  for ol in out_leaves:
    if isinstance(ol, ArrayVal):
      arr_out_by_pos[_pos] = ol
      _pos += 1
    elif isinstance(ol, Expr):
      _pos += 1
  dim_var_to_src: list[tuple[int, int]] = []
  for dv in dim_call_vars:
    src_pair: tuple[int, int] | None = None
    for op_i, oa in arr_out_by_pos.items():
      for ax_i, d in enumerate(oa.shape):
        if isinstance(d, Var) and d.uid == dv.uid:
          src_pair = (op_i, ax_i)
          break
      if src_pair is not None:
        break
    assert src_pair is not None
    dim_var_to_src.append(src_pair)

  all_sub_results = [*out_results, *dim_results]
  all_call_outs = [*out_call_vars, *dim_call_vars]
  n_dim_res = len(dim_call_vars)
  _capture_sub_free_vars(sub_block, all_sub_results, sub_params, call_args)
  sub_fn = Function(
    f"cjvp_{getattr(fn, 'name', 'fn')}", sub_params, sub_block, all_sub_results, sub_scope, loc=el.loc()
  )

  def _ssa_jvp_rule(jvp_builder, stmt: ssa.CustomAD, out_block: list[ssa.Stmt]) -> None:
    j_params: list[Var | ArrayParam] = []
    j_ssa_actuals: list[ssa.Val | ir.Expr] = []

    primal_trees: list[Any] = []
    tangent_trees: list[Any] = []
    inp_cursor = 0
    for a_leaves, a_spec in arg_specs:
      p_ls: list[Any] = []
      t_ls: list[Any] = []
      for al in a_leaves:
        if _is_packed_callsub_leaf(al):
          p_ssa = stmt.inputs[inp_cursor]
          inp_cursor += 1
          if isinstance(p_ssa, ssa.Val) and p_ssa.is_tensor:
            assert isinstance(p_ssa.ty, TensorType)
            pav, pap = _make_ssa_array_val_from_val(p_ssa, f"jp_{p_ssa.name}")
            j_params.append(pap)
            j_ssa_actuals.append(p_ssa)
            p_ls.append(pav)
            if p_ssa.dtype.kind == "f":
              t_ssa = jvp_builder.tang_ssa.get(p_ssa.uid)
              if t_ssa is None:
                t_ssa = _emit_zero_tensor(out_block, p_ssa.ty, f"jtz_{p_ssa.name}")
              tav, tap = _make_ssa_array_val_from_val(p_ssa, f"jt_{p_ssa.name}")
              j_params.append(tap)
              j_ssa_actuals.append(t_ssa)
              t_ls.append(tav)
            else:
              t_ls.append(pav)
          else:
            p_ty = p_ssa.dtype if isinstance(p_ssa, ssa.Val) else p_ssa.type.strong
            pv = Var(f"jp_{inp_cursor}", p_ty)
            j_params.append(pv)
            j_ssa_actuals.append(p_ssa)
            p_ls.append(pv)
            if p_ty.kind == "f":
              dt = jvp_builder._push_expr(p_ssa, out_block)
              tv = Var(f"jt_{inp_cursor}", p_ty)
              j_params.append(tv)
              j_ssa_actuals.append(dt if dt is not None else _zero_const(p_ty))
              t_ls.append(tv)
            else:
              t_ls.append(pv)
        else:
          p_ls.append(al)
          t_ls.append(al)
      primal_trees.append(unflatten_tree(p_ls, a_spec))
      tangent_trees.append(unflatten_tree(t_ls, a_spec))

    call_rule_args = [*primal_trees, *tangent_trees] if flat_args else [tuple(primal_trees), tuple(tangent_trees)]
    j_block: list[Stmt] = []
    j_scope = Scope("custom_jvp_rule")
    j_subfuncs: list[ir.Function] = []
    j_hooks: dict[int, tuple] = {}
    saved_ssa_ctx = getattr(el, "_ssa_ad_ctx", None)
    el._ssa_ad_ctx = None
    try:
      with el.restored(saved_el_ctx):
        with el.in_block(j_block, j_scope):
          res = el.call(jvp_rule, call_rule_args, {})
          if not isinstance(res, tuple) or len(res) != 2:
            raise el.error(
              TypeInferenceError,
              f"custom_jvp rule must return a 2-tuple (primal_out, tangent_out), got {describe(res)}",
            )
          p_out_raw, t_out_raw = res
          p_out_leaves, _ = flatten_tree(p_out_raw)
          t_out_leaves, _ = flatten_tree(t_out_raw)
          j_param_bufs = {p.buf.uid for p in j_params if isinstance(p, ArrayParam)}
          j_ir_results: list[Expr | ArrayResult] = []
          out_pairs_idx: list[tuple[int, int, int | None]] = []  # (stmt_out_pos, p_res_idx, t_res_idx_or_None)
          stmt_out_pos = 0
          for ol, pl, tl in zip(out_leaves, p_out_leaves, t_out_leaves):
            if isinstance(ol, ArrayVal):
              pa = el.cast_array(el.as_array(pl), ol.elt)
              if pa.buf is None or not pa.contig or pa.buf.uid in j_param_bufs:
                pa = el.materialize(pa, "cjvp_p")
              p_idx = len(j_ir_results)
              j_ir_results.append(ArrayResult(pa.buf, pa.offset, pa.shape, pa.strides, pa.elt))
              t_idx: int | None = None
              if ol.elt.kind == "f":
                ta = el.cast_array(el.as_array(tl), ol.elt)
                if ta.buf is None or not ta.contig or ta.buf.uid in j_param_bufs:
                  ta = el.materialize(ta, "cjvp_t")
                t_idx = len(j_ir_results)
                j_ir_results.append(ArrayResult(ta.buf, ta.offset, ta.shape, ta.strides, ta.elt))
              out_pairs_idx.append((stmt_out_pos, p_idx, t_idx))
              stmt_out_pos += 1
            elif isinstance(ol, Expr):
              pe = cast(el.as_scalar(pl, "custom_jvp primal"), ol.type.strong)
              p_idx = len(j_ir_results)
              j_ir_results.append(pe)
              t_idx = None
              if is_float(ol):
                te = cast(el.as_scalar(tl, "custom_jvp tangent"), ol.type.strong)
                t_idx = len(j_ir_results)
                j_ir_results.append(te)
              out_pairs_idx.append((stmt_out_pos, p_idx, t_idx))
              stmt_out_pos += 1
          # Export dynamic output dimensions matching EVERY residual in stmt.residuals
          # (both dim_call_vars from _pack_callsub_outputs and extra_res_vals from ssa_emit._export_dim)
          p_idx_by_out_pos = {op_i: p_i for op_i, p_i, _ in out_pairs_idx}
          res_uid_to_src: dict[int, tuple[int, int]] = {}
          for op_i, orig_o in enumerate(stmt.outputs):
            if orig_o.is_tensor and isinstance(orig_o.ty, TensorType):
              for ax_i, d in enumerate(orig_o.ty.shape):
                if isinstance(d, ssa.Val) and d.uid not in res_uid_to_src:
                  res_uid_to_src[d.uid] = (op_i, ax_i)
          dim_res_pairs: list[tuple[ssa.Val, int]] = []
          for r_k, r_val in enumerate(stmt.residuals):
            src_pair = res_uid_to_src.get(r_val.uid)
            if src_pair is None and r_k < len(dim_var_to_src):
              src_pair = dim_var_to_src[r_k]
            if src_pair is not None:
              op_i, ax_i = src_pair
              pr = j_ir_results[p_idx_by_out_pos[op_i]]
              assert isinstance(pr, ArrayResult)
              d_idx = len(j_ir_results)
              j_ir_results.append(pr.shape[ax_i])
              dim_res_pairs.append((r_val, d_idx))
    finally:
      el._ssa_ad_ctx = saved_ssa_ctx

    free_s, free_b = _collect_free_vars(j_block, j_ir_results, j_subfuncs, j_params)
    if free_b:
      raise _SSAAdFallback("custom_jvp rule captured an outer buffer directly")
    for fv in free_s:
      j_params.append(fv)
      j_ssa_actuals.append(fv)

    j_ir_fn = Function(
      f"cjvp_r_{stmt.name}", j_params, j_block, j_ir_results, j_scope, loc=el.loc(), subfunctions=j_subfuncs
    )
    j_ir_fn._ssa_ad_hooks = j_hooks
    j_raw_ssa = _emit_or_lift_ssa(el, j_ir_fn)
    j_has_legacy = any(isinstance(st, ssa.LegacyStmt) for st in walk_ssa_stmts(j_raw_ssa.body))

    vm: dict[int, ir.Expr] = {}
    sm: dict[int, ir.Expr] = {}
    if j_has_legacy:
      pre_bridges: list[ssa.Stmt] = []
      entry_buf_uids: set[int] = set()
      for ir_p, act in zip(j_ir_fn.params, j_ssa_actuals):
        if isinstance(ir_p, ArrayParam):
          entry_buf_uids.add(ir_p.buf.uid)
          pt = j_raw_ssa.param_tensors.get(ir_p.buf.uid)
          if pt is not None and isinstance(act, ssa.Val):
            sm[pt.uid] = act
          if isinstance(act, ssa.Val):
            pre_bridges.append(ssa.BridgeToBuf(act, ir_p.buf, define_buf=True))
        elif isinstance(ir_p, Var):
          vm[ir_p.uid] = act  # type: ignore[assignment]
      raw_body_filtered = [
        st for st in j_raw_ssa.body if not (isinstance(st, ssa.BridgeFromBuf) and st.buf.uid in entry_buf_uids)
      ]
      spliced = _clone_ssa_block(raw_body_filtered, vm, sm, suffix="_cjr")
      buf_latest: dict[int, ssa.Val] = {}
      for st in spliced:
        if isinstance(st, ssa.BridgeToBuf):
          buf_latest[st.buf.uid] = st.tensor
        elif isinstance(st, ssa.BridgeFromBuf):
          buf_latest[st.buf.uid] = st.result
      for orig_uid, mapped in sm.items():
        if isinstance(mapped, ssa.Val):
          ir_v = j_raw_ssa.val_to_ir_var.get(orig_uid)
          if ir_v is not None and isinstance(ir_v.type, BufType):
            buf_latest.setdefault(ir_v.uid, mapped)
      spliced_results: list[ir.Expr] = []
      for r in j_raw_ssa.results:
        if isinstance(r, ArrayResult):
          if isinstance(r.buf, ssa.Val):
            spliced_results.append(subst_ssa_expr(r.buf, vm, sm))
          elif isinstance(r.buf, Var) and r.buf.uid in buf_latest:
            spliced_results.append(buf_latest[r.buf.uid])
          else:
            assert isinstance(r.buf, Var)
            r_shp = tuple(subst_ssa_expr(d, vm, sm) for d in r.shape)
            rv = ssa.Val(f"{r.buf.name}_out", TensorType(r.elt, r_shp))
            spliced.append(ssa.BridgeFromBuf(rv, r.buf, offset=subst_ssa_expr(r.offset, vm, sm), writable=False))
            spliced_results.append(rv)
        else:
          spliced_results.append(subst_ssa_expr(r, vm, sm))
      wrap_outs_list: list[ssa.Val] = []
      wrap_yields_list: list[ir.Expr] = []
      for out_pos, p_idx, t_idx in out_pairs_idx:
        orig_o = stmt.outputs[out_pos]
        wrap_outs_list.append(orig_o)
        wrap_yields_list.append(spliced_results[p_idx])
        if t_idx is not None:
          do = ssa.Val(f"d_{orig_o.name}", orig_o.ty)
          wrap_outs_list.append(do)
          wrap_yields_list.append(spliced_results[t_idx])
          jvp_builder.tang_ssa[orig_o.uid] = do
      res_vals = tuple(r_val for r_val, _ in dim_res_pairs)
      res_yields = tuple(spliced_results[d_idx] for _, d_idx in dim_res_pairs)
      out_block.append(
        ssa.CustomAD(
          name=f"{stmt.name}_jvp",
          inputs=tuple(a for a in j_ssa_actuals if isinstance(a, ir.Expr)),
          outputs=tuple(wrap_outs_list),
          primal_body=[*pre_bridges, *spliced],
          primal_yields=tuple(wrap_yields_list),
          residuals=res_vals,
          residual_yields=res_yields,
          vjp_rule=None,
          jvp_rule=None,
        )
      )
    else:
      j_ssa_fn = pre_ad_simplify_ssa(_normalize_ssa_for_ad(j_raw_ssa))
      for jp, act in zip(j_ssa_fn.params, j_ssa_actuals):
        if isinstance(jp, ssa.Val):
          if isinstance(act, ssa.Val):
            sm[jp.uid] = act
          else:
            sm[jp.uid] = _emit_const(out_block, act, f"cj_{jp.name}")
        elif isinstance(jp, ir.Var):
          vm[jp.uid] = act  # type: ignore[assignment]
      spliced = _clone_ssa_block(j_ssa_fn.body, vm, sm, suffix="_cjr")
      spliced_results = [subst_ssa_expr(r, vm, sm) if isinstance(r, ir.Expr) else r for r in j_ssa_fn.results]

      # Bind exported dims first, then stmt.outputs & tangents via Checkpoint
      ck_results: list[ssa.Val] = []
      ck_yields: list[ssa.Val | ir.Expr] = []
      for r_val, d_idx in dim_res_pairs:
        ck_results.append(r_val)
        ck_yields.append(spliced_results[d_idx])
      for out_pos, p_idx, t_idx in out_pairs_idx:
        orig_o = stmt.outputs[out_pos]
        ck_results.append(orig_o)
        ck_yields.append(spliced_results[p_idx])
        if t_idx is not None:
          do = ssa.Val(f"d_{orig_o.name}", orig_o.ty)
          ck_results.append(do)
          ck_yields.append(spliced_results[t_idx])
          jvp_builder.tang_ssa[orig_o.uid] = do
      out_block.append(ssa.Checkpoint(spliced, tuple(ck_results), tuple(ck_yields)))

  sub_idx = len(ctx.subfunctions)
  ctx.subfunctions.append(sub_fn)
  ctx.hooks[sub_idx] = (
    "custom_ad",
    getattr(fn, "name", getattr(fn, "__name__", "custom_jvp")),
    n_outputs,
    n_dim_res,
    None,
    _ssa_jvp_rule,
  )
  el.emit(ir.CallSub(sub_idx, tuple(call_args), tuple(all_call_outs)))
  return outer_out


def trace_builtin_custom_ad(
  el,
  name: str,
  inputs: list[Any],
  primal_fn,
  vjp_fn=None,
  jvp_fn=None,
):
  """Elaborate a builtin kernel op as an SSA ``CustomAD`` hook (zero legacy Tape/JVP needed).

  - When ``vjp_fn is None`` and ``jvp_fn is None`` (discrete/non-differentiable ops such as
    ``argsort``, ``topk_indices``, ``filter_pairs``), ``primal_fn(*bound_inputs)`` returns
    ``raw_out`` directly and SSA AD treats its non-float outputs as zero-derivative constants.
  - When ``vjp_fn is not None``, ``primal_fn(*bound_inputs)`` returns ``(raw_out, residuals)``
    and ``vjp_fn(el, residuals, g_out)`` returns a tuple of input cotangents (one per item in
    ``inputs``, or ``None`` for non-differentiable / unused inputs).
  - When ``jvp_fn is not None``, ``jvp_fn(el, bound_inputs, tangents)`` returns ``(primal_out, tangent_out)``.
  """
  ctx: _SSAADTraceCtx = el._ssa_ad_ctx
  sub_params: list[Var | ArrayParam] = []
  call_args: list[Expr] = []
  bound_inputs = [_pack_callsub_args(el, a, sub_params, call_args) for a in inputs]
  arg_leaves_per_arg = [flatten_tree(a) for a in inputs]
  sub_block: list[Stmt] = []
  sub_scope = Scope(f"builtin_{name}")
  param_buf_uids = {p.buf.uid for p in sub_params if isinstance(p, ArrayParam)}
  saved_el_ctx = el.capture()

  el._ssa_ad_ctx = None
  try:
    with el.in_block(sub_block, sub_scope):
      res_pair = primal_fn(*bound_inputs)
  finally:
    el._ssa_ad_ctx = ctx

  with el.in_block(sub_block, sub_scope):
    if vjp_fn is not None:
      raw_out, raw_res = res_pair
    else:
      raw_out, raw_res = res_pair, None
    sub_def_uids = {v.uid for st in ir.walk_stmts(sub_block) for v in ir.stmt_defs(st)}
    exported_dims: dict[int, Var] = {}
    dim_results: list[Expr | ArrayResult] = []
    dim_call_vars: list[Var] = []
    out_results, out_call_vars, outer_out = _pack_callsub_outputs(
      el, raw_out, param_buf_uids, sub_def_uids, exported_dims, dim_results, dim_call_vars
    )
    out_leaves, out_spec = flatten_tree(outer_out)
    n_outputs = len(out_call_vars)
    if raw_res is not None:
      res_input_map, res_output_map = _build_res_alias_maps(bound_inputs, sub_params, out_results, sub_block)
      res_results, res_call_vars, outer_res = _pack_callsub_outputs(
        el,
        raw_res,
        param_buf_uids,
        sub_def_uids,
        exported_dims,
        dim_results,
        dim_call_vars,
        res_input_map=res_input_map,
        res_output_map=res_output_map,
      )
      res_leaves, res_spec = flatten_tree(outer_res)
      n_residuals = len(res_call_vars)
    else:
      res_results, res_call_vars, res_leaves, res_spec, n_residuals = [], [], [], None, 0

  all_sub_results = [*out_results, *res_results, *dim_results]
  all_call_outs = [*out_call_vars, *res_call_vars, *dim_call_vars]
  n_residuals_total = n_residuals + len(dim_call_vars)
  _capture_sub_free_vars(sub_block, all_sub_results, sub_params, call_args)
  sub_fn = Function(f"bad_{name}", sub_params, sub_block, all_sub_results, sub_scope, loc=el.loc())

  def _ssa_vjp_rule(vjp_builder, stmt: ssa.CustomAD) -> None:
    assert vjp_fn is not None
    bwd_params: list[Var | ArrayParam] = []
    bwd_ssa_actuals: list[ssa.Val | ir.Expr] = []

    g_leaves: list[Any] = []
    out_val_pos = 0
    for ol in out_leaves:
      if isinstance(ol, (ArrayVal, Expr)):
        o_ssa = stmt.outputs[out_val_pos]
        out_val_pos += 1
        adj_o = vjp_builder.adj.get(o_ssa.uid)
        if o_ssa.is_tensor:
          assert isinstance(o_ssa.ty, TensorType)
          if adj_o is None:
            g_leaves.append(_make_uniform_scalar_array(o_ssa.dtype, tuple(o_ssa.ty.shape), _zero_const(o_ssa.dtype)))
          else:
            is_unif, unif_s = _extract_uniform_scalar_adj(vjp_builder, adj_o)
            if is_unif and unif_s is not None:
              if isinstance(unif_s, Const):
                g_leaves.append(
                  _make_uniform_scalar_array(o_ssa.dtype, tuple(o_ssa.ty.shape), cast(unif_s, o_ssa.dtype))
                )
              else:
                gs = Var(f"gs_{o_ssa.name}", o_ssa.dtype)
                bwd_params.append(gs)
                bwd_ssa_actuals.append(unif_s)
                g_leaves.append(_make_uniform_scalar_array(o_ssa.dtype, tuple(o_ssa.ty.shape), gs))
            else:
              av, ap = _make_ssa_array_val_from_val(o_ssa, f"g_{o_ssa.name}")
              bwd_params.append(ap)
              bwd_ssa_actuals.append(adj_o)
              g_leaves.append(av)
        else:
          gv = Var(f"g_{o_ssa.name}", o_ssa.dtype)
          bwd_params.append(gv)
          bwd_ssa_actuals.append(adj_o if adj_o is not None else _zero_const(o_ssa.dtype))
          g_leaves.append(gv)
      else:
        g_leaves.append(ol)
    g_tree = unflatten_tree(g_leaves, out_spec)

    res_tree: Any = None
    if res_spec is not None:
      r_leaves: list[Any] = []
      res_val_pos = 0
      bound_res_cache: dict[int, Any] = {}
      for rl in res_leaves:
        if isinstance(rl, _ResInputRef):
          in_ssa = stmt.inputs[rl.inp_idx]
          r_leaves.append(
            _bind_res_ssa_val(in_ssa, f"res_in{rl.inp_idx}", bwd_params, bwd_ssa_actuals, bound_res_cache)
          )
        elif isinstance(rl, _ResOutputRef):
          o_ssa = stmt.outputs[rl.out_idx]
          r_leaves.append(
            _bind_res_ssa_val(o_ssa, f"res_out{rl.out_idx}", bwd_params, bwd_ssa_actuals, bound_res_cache)
          )
        elif isinstance(rl, (ArrayVal, Expr)):
          r_ssa = stmt.residuals[res_val_pos]
          res_val_pos += 1
          r_leaves.append(_bind_res_ssa_val(r_ssa, f"res_{r_ssa.name}", bwd_params, bwd_ssa_actuals, bound_res_cache))
        else:
          r_leaves.append(rl)
      res_tree = unflatten_tree(r_leaves, res_spec)

    b_block: list[Stmt] = []
    b_scope = Scope(f"bad_bwd_{name}")
    b_param_bufs = {p.buf.uid for p in bwd_params if isinstance(p, ArrayParam)}
    b_param_buf_to_ssa: dict[int, tuple[ArrayParam, ssa.Val]] = {}
    for bp, act in zip(bwd_params, bwd_ssa_actuals):
      if isinstance(bp, ArrayParam) and isinstance(act, ssa.Val) and act.is_tensor:
        b_param_buf_to_ssa[bp.buf.uid] = (bp, act)
    b_ir_results: list[Expr | ArrayResult] = []
    b_out_to_inp: list[tuple[int, int]] = []
    b_direct_passthru: list[tuple[int, ssa.Val]] = []
    b_subfuncs: list[Function] = []
    b_hooks: dict[int, tuple] = {}
    saved_ssa_ctx = getattr(el, "_ssa_ad_ctx", None)
    el._ssa_ad_ctx = None
    try:
      with el.restored(saved_el_ctx):
        with el.in_block(b_block, b_scope):
          ct_tuple = vjp_fn(el, res_tree, g_tree)
          if not isinstance(ct_tuple, tuple):
            ct_tuple = (ct_tuple,)
          b_written_bufs, _ = _collect_written_bufs_and_vars(b_block)
          inp_cursor = 0
          for arg_i, (a_leaves, _a_spec) in enumerate(arg_leaves_per_arg):
            ct_arg = ct_tuple[arg_i] if arg_i < len(ct_tuple) else None
            ct_leaves = flatten_tree(ct_arg)[0] if ct_arg is not None else [None] * len(a_leaves)
            for al, cl in zip(a_leaves, ct_leaves):
              if not _is_packed_callsub_leaf(al):
                continue
              cur_inp_idx = inp_cursor
              inp_cursor += 1
              if cl is None:
                continue
              if isinstance(al, ArrayVal) and al.elt.kind == "f":
                ca = el.cast_array(el.as_array(cl), al.elt)
                if (
                  ca.buf is not None
                  and ca.contig
                  and ca.buf.uid in b_param_buf_to_ssa
                  and ca.buf.uid not in b_written_bufs
                ):
                  ap_ref, act_ssa = b_param_buf_to_ssa[ca.buf.uid]
                  assert isinstance(act_ssa.ty, TensorType)
                  if (
                    ca.elt == act_ssa.dtype
                    and ca.offset is not None
                    and _expr_same_ref(ca.offset, ap_ref.offset)
                    and len(ca.shape) == len(ap_ref.shape)
                    and all(_expr_same_ref(d1, d2) for d1, d2 in zip(ca.shape, ap_ref.shape))
                  ):
                    b_direct_passthru.append((cur_inp_idx, act_ssa))
                    continue
                if ca.buf is None or not ca.contig or ca.buf.uid in b_param_bufs:
                  ca = el.materialize(ca, "bad_ct")
                b_out_to_inp.append((len(b_ir_results), cur_inp_idx))
                b_ir_results.append(ArrayResult(ca.buf, ca.offset, ca.shape, ca.strides, ca.elt))
              elif isinstance(al, Expr) and is_float(al):
                ce = cast(el.as_scalar(cl, f"{name} cotangent"), al.type.strong)
                b_out_to_inp.append((len(b_ir_results), cur_inp_idx))
                b_ir_results.append(ce)
    finally:
      el._ssa_ad_ctx = saved_ssa_ctx

    has_bwd_side_effects = any(
      isinstance(st, (ir.Check, Store, ir.IndexScatter, ir.CallSub))
      or any(isinstance(n, RtCall) and not n.pure for e in ir.stmt_exprs(st) for n in ir.walk_expr(e))
      for st in ir.walk_stmts(b_block)
    )
    if b_ir_results or has_bwd_side_effects:
      free_s, free_b = _collect_free_vars(b_block, b_ir_results, b_subfuncs, bwd_params)
      if free_b:
        raise _SSAAdFallback(f"builtin_custom_ad '{name}' backward captured an outer buffer directly")
      for fv in free_s:
        bwd_params.append(fv)
        bwd_ssa_actuals.append(fv)

      bwd_ir_fn = Function(
        f"bad_bwd_{name}", bwd_params, b_block, b_ir_results, b_scope, loc=el.loc(), subfunctions=b_subfuncs
      )
      bwd_ir_fn._ssa_ad_hooks = b_hooks
      bwd_raw_ssa = _emit_or_lift_ssa(el, bwd_ir_fn)
      bwd_has_legacy = any(isinstance(st, ssa.LegacyStmt) for st in walk_ssa_stmts(bwd_raw_ssa.body))

      vm: dict[int, ir.Expr] = {}
      sm: dict[int, ir.Expr] = {}
      if bwd_has_legacy:
        pre_bridges: list[ssa.Stmt] = []
        entry_buf_uids: set[int] = set()
        for ir_p, act in zip(bwd_ir_fn.params, bwd_ssa_actuals):
          if isinstance(ir_p, ArrayParam):
            entry_buf_uids.add(ir_p.buf.uid)
            pt = bwd_raw_ssa.param_tensors.get(ir_p.buf.uid)
            if pt is not None and isinstance(act, ssa.Val):
              sm[pt.uid] = act
            if isinstance(act, ssa.Val):
              pre_bridges.append(ssa.BridgeToBuf(act, ir_p.buf, define_buf=True))
          elif isinstance(ir_p, Var):
            vm[ir_p.uid] = act  # type: ignore[assignment]
        raw_body_filtered = [
          st for st in bwd_raw_ssa.body if not (isinstance(st, ssa.BridgeFromBuf) and st.buf.uid in entry_buf_uids)
        ]
        spliced = _clone_ssa_block(raw_body_filtered, vm, sm, suffix="_bbw")
        buf_latest: dict[int, ssa.Val] = {}
        for st in spliced:
          if isinstance(st, ssa.BridgeToBuf):
            buf_latest[st.buf.uid] = st.tensor
          elif isinstance(st, ssa.BridgeFromBuf):
            buf_latest[st.buf.uid] = st.result
        for orig_uid, mapped in sm.items():
          if isinstance(mapped, ssa.Val):
            ir_v = bwd_raw_ssa.val_to_ir_var.get(orig_uid)
            if ir_v is not None and isinstance(ir_v.type, BufType):
              buf_latest.setdefault(ir_v.uid, mapped)
        spliced_results: list[ir.Expr] = []
        for r in bwd_raw_ssa.results:
          if isinstance(r, ArrayResult):
            if isinstance(r.buf, ssa.Val):
              spliced_results.append(subst_ssa_expr(r.buf, vm, sm))
            elif isinstance(r.buf, Var) and r.buf.uid in buf_latest:
              spliced_results.append(buf_latest[r.buf.uid])
            else:
              assert isinstance(r.buf, Var)
              r_shp = tuple(subst_ssa_expr(d, vm, sm) for d in r.shape)
              rv = ssa.Val(f"{r.buf.name}_out", TensorType(r.elt, r_shp))
              spliced.append(ssa.BridgeFromBuf(rv, r.buf, offset=subst_ssa_expr(r.offset, vm, sm), writable=False))
              spliced_results.append(rv)
          else:
            spliced_results.append(subst_ssa_expr(r, vm, sm))
        wrap_outs_list: list[ssa.Val] = []
        for k, (r_spliced, r_ir) in enumerate(zip(spliced_results, b_ir_results)):
          if isinstance(r_ir, ArrayResult):
            true_shp = tuple(subst_ssa_expr(d, vm, sm) for d in r_ir.shape)
            wrap_outs_list.append(ssa.Val(f"bbw_{k}", TensorType(r_ir.elt, true_shp)))
          else:
            ty_k = r_spliced.ty if isinstance(r_spliced, ssa.Val) else r_spliced.type.strong
            wrap_outs_list.append(ssa.Val(f"bbw_{k}", ty_k))
        wrap_outs = tuple(wrap_outs_list)
        vjp_builder.bwd_body.append(
          ssa.CustomAD(
            name=f"{name}_bwd",
            inputs=tuple(a for a in bwd_ssa_actuals if isinstance(a, ir.Expr)),
            outputs=wrap_outs,
            primal_body=[*pre_bridges, *spliced],
            primal_yields=tuple(spliced_results),
            residuals=(),
            residual_yields=(),
            vjp_rule=None,
            jvp_rule=None,
          )
        )
        for v in wrap_outs:
          vjp_builder.val_by_uid[v.uid] = v
        spliced_results = list(wrap_outs)
      else:
        bwd_ssa_fn = pre_ad_simplify_ssa(_normalize_ssa_for_ad(bwd_raw_ssa))
        for bp, act in zip(bwd_ssa_fn.params, bwd_ssa_actuals):
          if isinstance(bp, ssa.Val):
            if isinstance(act, ssa.Val):
              sm[bp.uid] = act
            else:
              sm[bp.uid] = _emit_const(vjp_builder.bwd_body, act, f"bb_{bp.name}")
          elif isinstance(bp, ir.Var):
            vm[bp.uid] = act  # type: ignore[assignment]
        spliced = _clone_ssa_block(bwd_ssa_fn.body, vm, sm, suffix="_bbw")
        vjp_builder.bwd_body.extend(spliced)
        for st in walk_ssa_stmts(spliced):
          for v in ssa.ssa_stmt_defs(st):
            vjp_builder.val_by_uid[v.uid] = v
        spliced_results = [subst_ssa_expr(r, vm, sm) if isinstance(r, ir.Expr) else r for r in bwd_ssa_fn.results]

      for b_res_idx, inp_idx in b_out_to_inp:
        ct_val = spliced_results[b_res_idx]
        inp_expr = stmt.inputs[inp_idx]
        if isinstance(inp_expr, ssa.Val) and inp_expr.is_tensor:
          assert isinstance(ct_val, ssa.Val) and ct_val.is_tensor
          vjp_builder._add_tensor_adj(inp_expr, ct_val)
        elif isinstance(inp_expr, ssa.Val):
          vjp_builder._add_scalar_adj(inp_expr, ct_val)
        elif isinstance(inp_expr, ir.Expr):
          vjp_builder._backprop_top_level(inp_expr, ct_val)

    for inp_idx, ct_val in b_direct_passthru:
      inp_expr = stmt.inputs[inp_idx]
      if isinstance(inp_expr, ssa.Val) and inp_expr.is_tensor:
        vjp_builder._add_tensor_adj(inp_expr, ct_val)
      elif isinstance(inp_expr, ssa.Val):
        vjp_builder._add_scalar_adj(inp_expr, ct_val)
      elif isinstance(inp_expr, ir.Expr):
        vjp_builder._backprop_top_level(inp_expr, ct_val)

  def _ssa_jvp_rule(jvp_builder, stmt: ssa.CustomAD, out_block: list[ssa.Stmt]) -> None:
    assert jvp_fn is not None
    j_params: list[Var | ArrayParam] = []
    j_ssa_actuals: list[ssa.Val | ir.Expr] = []
    prim_trees: list[Any] = []
    tang_trees: list[Any] = []
    inp_cursor = 0
    for a_leaves, a_spec in arg_leaves_per_arg:
      p_ls: list[Any] = []
      t_ls: list[Any] = []
      for al in a_leaves:
        if _is_packed_callsub_leaf(al):
          inp_e = stmt.inputs[inp_cursor]
          inp_cursor += 1
          if isinstance(al, ArrayVal):
            assert isinstance(inp_e, ssa.Val) and inp_e.is_tensor
            av, ap = _make_ssa_array_val_from_val(inp_e, f"jp_{inp_e.name}")
            j_params.append(ap)
            j_ssa_actuals.append(inp_e)
            p_ls.append(av)
            if al.elt.kind == "f":
              dt = jvp_builder.tang_ssa.get(inp_e.uid)
              if dt is None:
                assert isinstance(inp_e.ty, TensorType)
                dt = _emit_zero_tensor(out_block, inp_e.ty, f"jtz_{inp_e.name}")
              tav, tap = _make_ssa_array_val_from_val(dt, f"jt_{inp_e.name}")
              j_params.append(tap)
              j_ssa_actuals.append(dt)
              t_ls.append(tav)
            else:
              t_ls.append(av)
          elif isinstance(al, Expr):
            pv = Var(f"jp_{al.name}" if isinstance(al, Var) else "jp_s", al.type.strong)
            j_params.append(pv)
            j_ssa_actuals.append(inp_e)
            p_ls.append(pv)
            if is_float(al):
              dt = jvp_builder._push_expr(inp_e, out_block)
              tv = Var(f"jt_{pv.name}", al.type.strong)
              j_params.append(tv)
              j_ssa_actuals.append(dt if dt is not None else _zero_const(al.type.strong))
              t_ls.append(tv)
            else:
              t_ls.append(pv)
        else:
          p_ls.append(al)
          t_ls.append(al)
      prim_trees.append(unflatten_tree(p_ls, a_spec))
      tang_trees.append(unflatten_tree(t_ls, a_spec))

    j_block: list[Stmt] = []
    j_scope = Scope(f"bad_jvp_{name}")
    j_param_bufs = {p.buf.uid for p in j_params if isinstance(p, ArrayParam)}
    j_ir_results: list[Expr | ArrayResult] = []
    out_pairs_idx: list[tuple[int, int, int | None]] = []
    j_subfuncs: list[Function] = []
    saved_ssa_ctx = getattr(el, "_ssa_ad_ctx", None)
    el._ssa_ad_ctx = None
    try:
      with el.restored(saved_el_ctx):
        with el.in_block(j_block, j_scope):
          p_out, t_out = jvp_fn(el, prim_trees, tang_trees)
          p_out_leaves = flatten_tree(p_out)[0]
          t_out_leaves = flatten_tree(t_out)[0]
          stmt_out_pos = 0
          for ol, pl, tl in zip(out_leaves, p_out_leaves, t_out_leaves):
            if isinstance(ol, ArrayVal):
              pa = el.cast_array(el.as_array(pl), ol.elt)
              if pa.buf is None or not pa.contig or pa.buf.uid in j_param_bufs:
                pa = el.materialize(pa, "bjvp_p")
              p_idx = len(j_ir_results)
              j_ir_results.append(ArrayResult(pa.buf, pa.offset, pa.shape, pa.strides, pa.elt))
              t_idx: int | None = None
              if ol.elt.kind == "f":
                ta = el.cast_array(el.as_array(tl), ol.elt)
                if ta.buf is None or not ta.contig or ta.buf.uid in j_param_bufs:
                  ta = el.materialize(ta, "bjvp_t")
                t_idx = len(j_ir_results)
                j_ir_results.append(ArrayResult(ta.buf, ta.offset, ta.shape, ta.strides, ta.elt))
              out_pairs_idx.append((stmt_out_pos, p_idx, t_idx))
              stmt_out_pos += 1
            elif isinstance(ol, Expr):
              pe = cast(el.as_scalar(pl, f"{name} jvp primal"), ol.type.strong)
              p_idx = len(j_ir_results)
              j_ir_results.append(pe)
              t_idx = None
              if is_float(ol):
                te = cast(el.as_scalar(tl, f"{name} jvp tangent"), ol.type.strong)
                t_idx = len(j_ir_results)
                j_ir_results.append(te)
              out_pairs_idx.append((stmt_out_pos, p_idx, t_idx))
              stmt_out_pos += 1
    finally:
      el._ssa_ad_ctx = saved_ssa_ctx

    free_s, free_b = _collect_free_vars(j_block, j_ir_results, j_subfuncs, j_params)
    if free_b:
      raise _SSAAdFallback(f"builtin_custom_ad '{name}' jvp captured an outer buffer directly")
    for fv in free_s:
      j_params.append(fv)
      j_ssa_actuals.append(fv)

    j_ir_fn = Function(
      f"bad_jvp_{name}", j_params, j_block, j_ir_results, j_scope, loc=el.loc(), subfunctions=j_subfuncs
    )
    j_raw_ssa = _emit_or_lift_ssa(el, j_ir_fn)
    j_has_legacy = any(isinstance(st, ssa.LegacyStmt) for st in walk_ssa_stmts(j_raw_ssa.body))
    vm: dict[int, ir.Expr] = {}
    sm: dict[int, ir.Expr] = {}
    if j_has_legacy:
      pre_bridges_j: list[ssa.Stmt] = []
      entry_buf_uids_j: set[int] = set()
      for ir_p, act in zip(j_ir_fn.params, j_ssa_actuals):
        if isinstance(ir_p, ArrayParam):
          entry_buf_uids_j.add(ir_p.buf.uid)
          pt = j_raw_ssa.param_tensors.get(ir_p.buf.uid)
          if pt is not None and isinstance(act, ssa.Val):
            sm[pt.uid] = act
          if isinstance(act, ssa.Val):
            pre_bridges_j.append(ssa.BridgeToBuf(act, ir_p.buf, define_buf=True))
        elif isinstance(ir_p, Var):
          vm[ir_p.uid] = act  # type: ignore[assignment]
      raw_body_j = [
        st for st in j_raw_ssa.body if not (isinstance(st, ssa.BridgeFromBuf) and st.buf.uid in entry_buf_uids_j)
      ]
      spliced = _clone_ssa_block(raw_body_j, vm, sm, suffix="_bjr")
      buf_latest_j: dict[int, ssa.Val] = {}
      for st in spliced:
        if isinstance(st, ssa.BridgeToBuf):
          buf_latest_j[st.buf.uid] = st.tensor
        elif isinstance(st, ssa.BridgeFromBuf):
          buf_latest_j[st.buf.uid] = st.result
      for orig_uid, mapped in sm.items():
        if isinstance(mapped, ssa.Val):
          ir_v = j_raw_ssa.val_to_ir_var.get(orig_uid)
          if ir_v is not None and isinstance(ir_v.type, BufType):
            buf_latest_j.setdefault(ir_v.uid, mapped)
      spliced_results = []
      for r in j_raw_ssa.results:
        if isinstance(r, ArrayResult):
          if isinstance(r.buf, ssa.Val):
            spliced_results.append(subst_ssa_expr(r.buf, vm, sm))
          elif isinstance(r.buf, Var) and r.buf.uid in buf_latest_j:
            spliced_results.append(buf_latest_j[r.buf.uid])
          else:
            assert isinstance(r.buf, Var)
            r_shp = tuple(subst_ssa_expr(d, vm, sm) for d in r.shape)
            rv = ssa.Val(f"{r.buf.name}_out", TensorType(r.elt, r_shp))
            spliced.append(ssa.BridgeFromBuf(rv, r.buf, offset=subst_ssa_expr(r.offset, vm, sm), writable=False))
            spliced_results.append(rv)
        else:
          spliced_results.append(subst_ssa_expr(r, vm, sm))
      wrap_outs_j: list[ssa.Val] = [None] * len(spliced_results)  # type: ignore[list-item]
      for out_pos, p_idx, t_idx in out_pairs_idx:
        orig_o = stmt.outputs[out_pos]
        wrap_outs_j[p_idx] = orig_o
        if t_idx is not None:
          do = ssa.Val(f"d_{orig_o.name}", orig_o.ty)
          wrap_outs_j[t_idx] = do
          jvp_builder.tang_ssa[orig_o.uid] = do
      out_block.append(
        ssa.CustomAD(
          name=f"{name}_jvp",
          inputs=tuple(a for a in j_ssa_actuals if isinstance(a, ir.Expr)),
          outputs=tuple(wrap_outs_j),
          primal_body=[*pre_bridges_j, *spliced],
          primal_yields=tuple(spliced_results),
          residuals=(),
          residual_yields=(),
          vjp_rule=None,
          jvp_rule=None,
        )
      )
    else:
      j_ssa_fn = pre_ad_simplify_ssa(_normalize_ssa_for_ad(j_raw_ssa))
      for jp, act in zip(j_ssa_fn.params, j_ssa_actuals):
        if isinstance(jp, ssa.Val):
          if isinstance(act, ssa.Val):
            sm[jp.uid] = act
          else:
            sm[jp.uid] = _emit_const(out_block, act, f"bj_{jp.name}")
        elif isinstance(jp, ir.Var):
          vm[jp.uid] = act  # type: ignore[assignment]
      spliced = _clone_ssa_block(j_ssa_fn.body, vm, sm, suffix="_bjr")
      spliced_results = [subst_ssa_expr(r, vm, sm) if isinstance(r, ir.Expr) else r for r in j_ssa_fn.results]
      ck_results: list[ssa.Val] = []
      ck_yields: list[ssa.Val | ir.Expr] = []
      for out_pos, p_idx, t_idx in out_pairs_idx:
        orig_o = stmt.outputs[out_pos]
        ck_results.append(orig_o)
        ck_yields.append(spliced_results[p_idx])
        if t_idx is not None:
          do = ssa.Val(f"d_{orig_o.name}", orig_o.ty)
          ck_results.append(do)
          ck_yields.append(spliced_results[t_idx])
          jvp_builder.tang_ssa[orig_o.uid] = do
      out_block.append(ssa.Checkpoint(spliced, tuple(ck_results), tuple(ck_yields)))

  sub_idx = len(ctx.subfunctions)
  ctx.subfunctions.append(sub_fn)
  ctx.hooks[sub_idx] = (
    "custom_ad",
    name,
    n_outputs,
    n_residuals_total,
    _ssa_vjp_rule if vjp_fn is not None else None,
    _ssa_jvp_rule if jvp_fn is not None else None,
  )
  el.emit(ir.CallSub(sub_idx, tuple(call_args), tuple(all_call_outs)))
  return outer_out


def trace_non_diff_call(el, name: str, inputs: list[Any], fn):
  """Elaborate a discrete/non-differentiable builtin op (zero VJP/JVP) as an opaque ``CustomAD``."""
  return trace_builtin_custom_ad(el, name, inputs, fn)


# ---------------------------------------------------------------------------
# Sub-elaboration helper (zero legacy tape / zero legacy JVP!)
# ---------------------------------------------------------------------------


def _primal_dim_samples(el, primal_params: list[Var | ArrayParam], param_origs: list[Any]) -> dict[int, int]:
  """Propagate concrete sample dimensions from the outer elaborator to ``primal_fn`` parameters."""
  ds: dict[int, int] = dict(getattr(el, "dim_samples", {}))
  for p, orig in zip(primal_params, param_origs):
    if isinstance(p, ArrayParam) and isinstance(orig, ArrayVal):
      for pv, od in zip(p.shape, orig.shape):
        if isinstance(pv, Var):
          if isinstance(od, Var) and od.uid in ds:
            ds[pv.uid] = ds[od.uid]
          elif isinstance(od, Const) and isinstance(od.value, int):
            ds[pv.uid] = int(od.value)
  return ds


def _sub_elaborate_primal(
  el,
  mode: str,
  call_cb,
  *,
  primal_params: list[Var | ArrayParam] | None = None,
  param_origs: list[Any] | None = None,
  all_in_vals: list[Any] | None = None,
):
  """Run ``call_cb()`` in an isolated ``(sub_block, sub_scope)`` with legacy tape & JVP disabled."""
  sub_block: list[Stmt] = []
  sub_scope = Scope("ssa_ad_primal")
  subfunctions: list[ir.Function] = []
  hooks: dict[int, tuple] = {}
  ctx = _SSAADTraceCtx(mode=mode, subfunctions=subfunctions, hooks=hooks)

  saved_ctx = getattr(el, "_ssa_ad_ctx", None)
  el._ssa_ad_ctx = ctx
  try:
    with el.in_block(sub_block, sub_scope):
      raw_out = call_cb()
  finally:
    el._ssa_ad_ctx = saved_ctx
  if getattr(el, "_deferred_restart", None) is not None:
    from ..frontend.elab import Restart

    raise Restart(el._deferred_restart)
  _check_no_input_buffer_mutation(el, sub_block, primal_params or [], param_origs or [], all_in_vals or [])
  sub_scope._ssa_stmt_blame = ctx.stmt_blame
  return raw_out, sub_block, sub_scope, subfunctions, hooks


def _check_no_input_buffer_mutation(
  el,
  sub_block: list[Stmt],
  primal_params: list[Var | ArrayParam],
  param_origs: list[Any],
  all_in_vals: list[Any] = (),
) -> None:
  """Reject in-place mutation of an input/outer buffer after it (or an alias) was read."""
  buf_to_orig: dict[int, int] = {}
  orig_arr_by_uid: dict[int, ArrayVal] = {}

  def _register_arrs(v: Any) -> None:
    if isinstance(v, ArrayVal) and v.buf is not None:
      orig_arr_by_uid[v.buf.uid] = v
    elif isinstance(v, RaggedArray):
      _register_arrs(v.values)
      _register_arrs(v.offsets)
    elif rec := record_type(v):
      for fv in rec.values(v):
        _register_arrs(fv)
    elif isinstance(v, (tuple, list)):
      for item in v:
        _register_arrs(item)

  for v in all_in_vals:
    _register_arrs(v)
  for p, orig in zip(primal_params, param_origs):
    if isinstance(p, ArrayParam) and isinstance(orig, ArrayVal) and orig.buf is not None:
      buf_to_orig[p.buf.uid] = orig.buf.uid
      orig_arr_by_uid[orig.buf.uid] = orig

  local_bufs: set[int] = set()
  read_orig_uids: set[int] = set()
  read_roots_list: list[Any] = []

  def _orig_uid(buid: int) -> int:
    return buf_to_orig.get(buid, buid)

  def _buf_roots(buid: int):
    ouid = _orig_uid(buid)
    arr = orig_arr_by_uid.get(ouid)
    if arr is not None:
      return el.get_roots(arr)
    return None

  def _mark_read_buf(buid: int) -> None:
    if buid in local_bufs:
      return
    ouid = _orig_uid(buid)
    if ouid not in read_orig_uids:
      read_orig_uids.add(ouid)
      r = _buf_roots(buid)
      if r is not None:
        read_roots_list.append(r)

  def _check_write_buf(buid: int) -> None:
    if buid in local_bufs:
      return
    ouid = _orig_uid(buid)
    aliased_read = ouid in read_orig_uids
    if not aliased_read and read_roots_list:
      wr = _buf_roots(buid)
      if wr is not None:
        aliased_read = any(el.may_alias(wr, rr) for rr in read_roots_list)
    if aliased_read:
      raise el.error(
        UnsupportedError,
        "an input or aliased array was modified in place during differentiation, "
        "which violates functional AD semantics",
      )

  def _collect_stmt_reads_and_writes(st: Stmt, reads: set[int], writes: set[int]) -> None:
    if isinstance(st, ir.Alloc):
      local_bufs.add(st.var.uid)
      for e in ir.stmt_exprs(st):
        for n in ir.walk_expr(e):
          if isinstance(n, ir.Load) and n.buf.uid not in local_bufs:
            reads.add(n.buf.uid)
    elif isinstance(st, ir.Assign):
      for n in ir.walk_expr(st.value):
        if isinstance(n, ir.Load) and n.buf.uid not in local_bufs:
          reads.add(n.buf.uid)
      if isinstance(st.var.type, BufType) and isinstance(st.value, ir.Var):
        if st.value.uid in local_bufs:
          local_bufs.add(st.var.uid)
        else:
          buf_to_orig[st.var.uid] = _orig_uid(st.value.uid)
    elif isinstance(st, ir.Store):
      for e in (st.index, st.value):
        for n in ir.walk_expr(e):
          if isinstance(n, ir.Load) and n.buf.uid not in local_bufs:
            reads.add(n.buf.uid)
      if st.buf.uid not in local_bufs:
        writes.add(st.buf.uid)
    elif isinstance(st, ir.CallSub):
      for a in st.args:
        if isinstance(a, ir.Var) and isinstance(a.type, BufType):
          if a.uid not in local_bufs:
            reads.add(a.uid)
        else:
          for n in ir.walk_expr(a):
            if isinstance(n, ir.Load) and n.buf.uid not in local_bufs:
              reads.add(n.buf.uid)
      for ov in st.outs:
        if isinstance(ov.type, BufType):
          local_bufs.add(ov.uid)
    elif isinstance(st, ir.IndexScatter):
      for e in (*st.shape, st.dest_size, st.target, st.where):
        if e is not None:
          for n in ir.walk_expr(e):
            if isinstance(n, ir.Load) and n.buf.uid not in local_bufs:
              reads.add(n.buf.uid)
      for sub_st in st.body:
        _collect_stmt_reads_and_writes(sub_st, reads, writes)
      for u in st.updates:
        for n in ir.walk_expr(u.value):
          if isinstance(n, ir.Load) and n.buf.uid not in local_bufs:
            reads.add(n.buf.uid)
        if u.buf.uid not in local_bufs:
          writes.add(u.buf.uid)
    else:
      for e in ir.stmt_exprs(st):
        for n in ir.walk_expr(e):
          if isinstance(n, ir.Load) and n.buf.uid not in local_bufs:
            reads.add(n.buf.uid)
      for sub in ir.sub_blocks(st):
        for sub_st in sub:
          _collect_stmt_reads_and_writes(sub_st, reads, writes)

  def _scan_block(stmts: list[Stmt] | tuple[Stmt, ...]) -> None:
    for st in stmts:
      if isinstance(st, ir.If):
        for n in ir.walk_expr(st.cond):
          if isinstance(n, ir.Load):
            _mark_read_buf(n.buf.uid)
        saved_reads = set(read_orig_uids)
        saved_roots = list(read_roots_list)
        _scan_block(st.then)
        then_reads = set(read_orig_uids)
        then_roots = list(read_roots_list)
        read_orig_uids.clear()
        read_orig_uids.update(saved_reads)
        read_roots_list.clear()
        read_roots_list.extend(saved_roots)
        _scan_block(st.orelse)
        read_orig_uids.update(then_reads)
        for r in then_roots:
          if r not in read_roots_list:
            read_roots_list.append(r)
      elif isinstance(st, (ir.ForRange, ir.While)):
        for _ in range(2):
          for sub in ir.sub_blocks(st):
            _scan_block(sub)
      else:
        st_reads: set[int] = set()
        st_writes: set[int] = set()
        _collect_stmt_reads_and_writes(st, st_reads, st_writes)
        # Check writes against buffers read in *earlier* statements (not RHS of this same store)
        for wb in st_writes:
          _check_write_buf(wb)
        for rb in st_reads:
          _mark_read_buf(rb)

  _scan_block(sub_block)


# ---------------------------------------------------------------------------
# Public AD Entrypoints routed from parakeet/lib/adverbs.py
# ---------------------------------------------------------------------------


def differentiate(el, f, argnum, args: list, kwargs: dict, with_value: bool, what: str):
  """SSA-AD driver for ``par.grad`` and ``par.value_and_grad``."""
  targets, single = _resolve_targets(el, f, argnum, args, kwargs, what)
  bound_in_args = [el.bindable(a, "arg") for a in args]
  bound_in_kwargs = {k: el.bindable(v, k) for k, v in kwargs.items()}

  primal_params: list[Var | ArrayParam] = []
  param_origs: list[Any] = []
  wrt_indices: list[int] = []
  slots: dict[tuple[str, int | str], Any] = {}
  call_args = list(bound_in_args)
  call_kwargs = dict(bound_in_kwargs)

  for tgt in targets:
    kind, key = tgt
    if kind == "pos":
      call_args[key], slots[tgt] = _bind_wrt_tree(el, call_args[key], primal_params, param_origs, wrt_indices, what)
    else:
      call_kwargs[key], slots[tgt] = _bind_wrt_tree(el, call_kwargs[key], primal_params, param_origs, wrt_indices, what)

  # Sub-elaborate primal (user errors propagate directly — never swallowed as fallback!)
  raw_out, sub_block, sub_scope, subfunctions, hooks = _sub_elaborate_primal(
    el,
    "vjp",
    lambda: el.call(f, call_args, call_kwargs),
    primal_params=primal_params,
    param_origs=param_origs,
    all_in_vals=[*bound_in_args, *bound_in_kwargs.values()],
  )
  if isinstance(raw_out, ArrayVal) and raw_out.rank == 0:
    with el.in_block(sub_block, sub_scope):
      raw_out = el.as_scalar(raw_out)
  if not isinstance(raw_out, Expr) or not is_float(raw_out):
    raise el.error(
      TypeInferenceError,
      f"{what} needs a function that returns a floating point scalar; this one returns {describe(raw_out)}",
      hint="reduce the result to one number first, for example with np.sum or np.mean",
    )

  # Run SSA lift -> ssa_vjp -> bufferize -> inline (only catch genuine SSA AD gaps!)
  try:
    ir_results: list[Expr | ArrayResult] = [raw_out]
    free_s, free_b = _collect_free_vars(sub_block, ir_results, subfunctions, primal_params)
    _append_captured_params(
      primal_params,
      param_origs,
      free_s,
      free_b,
      known_arrays=_collect_known_arrays([*bound_in_args, *bound_in_kwargs.values()], el=el),
    )

    primal_fn = Function(
      getattr(f, "name", getattr(f, "__name__", "grad_primal")),
      primal_params,
      sub_block,
      ir_results,
      sub_scope,
      loc=el.loc(),
      dim_facts=dict(getattr(el, "dim_facts", {})),
      dim_samples=_primal_dim_samples(el, primal_params, param_origs),
      subfunctions=subfunctions,
    )
    primal_fn._ssa_ad_hooks = hooks

    ssa_fn = _lift_and_check_ssa(primal_fn, el=el)
    ad_ssa_fn = ssa_vjp(
      ssa_fn,
      wrt=wrt_indices,
      rematerialize=True,
      return_primals=with_value,
      name=f"{primal_fn.name}_vjp",
      unit_cotangent=True,
    )
    ad_stats.last_vjp_meta = getattr(ad_ssa_fn, "_ssa_ad_meta", None)
    if _cfg.config.verify:
      verify_ssa(ad_ssa_fn, f"frontend_ad {what}", allow_legacy=False)
    ad_ir_fn = bufferize_ssa_to_ir(ad_ssa_fn, preserve_stop_grad=getattr(el, "_ssa_ad_ctx", None) is not None)
    if _cfg.config.verify:
      verify_ir(ad_ir_fn, f"frontend_ad {what} post-bufferize")

    cot_seed = Const(1.0, raw_out.type.strong)
    inlined = _inline_ad_fn(el, ad_ir_fn, [*param_origs, cot_seed], ad_ssa_fn=ad_ssa_fn)
  except _SSAAdFallback as exc:
    raise el.error(UnsupportedError, f"cannot differentiate through {exc}") from None

  ad_stats.record_ssa()
  if with_value:
    primal_val = inlined[0]
    grad_vals = inlined[1:]
  else:
    primal_val = None
    grad_vals = inlined

  grad_by_idx = {idx: g for idx, g in zip(wrt_indices, grad_vals)}
  grads = [_fill_slot_tree(slots[tgt], grad_by_idx) for tgt in targets]
  result = grads[0] if single else tuple(grads)
  return (primal_val, result) if with_value else result


def vjp_apply(el, fn, primals, cotangent, what: str = "vjp"):
  """SSA-AD driver for ``par.vjp``."""
  p_tuple = primals if isinstance(primals, tuple) else (primals,)
  args = [el.bindable(a, "arg") for a in p_tuple]
  ct = el.bindable(cotangent, "cotangent")

  primal_params: list[Var | ArrayParam] = []
  param_origs: list[Any] = []
  wrt_indices: list[int] = []
  slots: list[Any] = []
  call_args: list[Any] = []
  for a in args:
    ba, sl = _bind_wrt_tree(el, a, primal_params, param_origs, wrt_indices, what, in_record=True, allow_static=True)
    call_args.append(ba)
    slots.append(sl)

  param_buf_uids = {p.buf.uid for p in primal_params if isinstance(p, ArrayParam)}

  def _run_primal():
    raw = el.call(fn, call_args, {})
    return raw, _prepare_primal_outputs(el, raw, param_buf_uids)

  (raw_out, (out_leaves, out_spec, ir_results, out_map)), sub_block, sub_scope, subfunctions, hooks = (
    _sub_elaborate_primal(
      el, "vjp", _run_primal, primal_params=primal_params, param_origs=param_origs, all_in_vals=args
    )
  )

  # Validate & coerce cotangent structure against output structure (matches legacy vjp_apply)
  ct_leaves, _ = flatten_tree(ct)
  if len(out_leaves) != len(ct_leaves):
    raise el.error(
      TypeInferenceError,
      f"{what}: cotangent structure does not match output ({describe(ct)} vs {describe(raw_out)})",
    )
  cot_actuals: list[Any] = []
  cot_shape_pairs: list[tuple[int, int]] = []
  for (kind, ir_i, ol), cl in zip(out_map, ct_leaves):
    if kind != "ir":
      continue
    if isinstance(ol, Expr) and is_float(ol):
      cot_actuals.append(cast(el.as_scalar(cl, f"{what} cotangent"), ol.type.strong))
    elif isinstance(ol, ArrayVal) and ol.elt.kind == "f":
      ca = el.as_array(cl)
      if ca.rank != ol.rank:
        raise el.error(TypeInferenceError, f"{what}: cotangent rank {ca.rank} does not match output rank {ol.rank}")
      ca = el.as_concrete(el.cast_array(ca, ol.elt))
      if not ca.contig:
        ca = el.materialize(ca, "ct_c")
      if ca.rank > 0:
        cot_shape_pairs.append((ir_i, len(cot_actuals)))
      cot_actuals.append(ca)
    else:
      cot_actuals.append(zero_like_leaf(el, ol))

  try:
    free_s, free_b = _collect_free_vars(sub_block, ir_results, subfunctions, primal_params)
    _append_captured_params(
      primal_params,
      param_origs,
      free_s,
      free_b,
      known_arrays=_collect_known_arrays(args, el=el),
    )

    primal_fn = Function(
      getattr(fn, "name", getattr(fn, "__name__", "vjp_primal")),
      primal_params,
      sub_block,
      ir_results,
      sub_scope,
      loc=el.loc(),
      dim_facts=dict(getattr(el, "dim_facts", {})),
      dim_samples=_primal_dim_samples(el, primal_params, param_origs),
      subfunctions=subfunctions,
    )
    primal_fn._ssa_ad_hooks = hooks

    ssa_fn = _lift_and_check_ssa(primal_fn, el=el)
    ad_ssa_fn = ssa_vjp(ssa_fn, wrt=wrt_indices, rematerialize=True, return_primals=True, name=f"{primal_fn.name}_vjp")
    if _cfg.config.verify:
      verify_ssa(ad_ssa_fn, f"frontend_ad {what}", allow_legacy=False)
    ad_ir_fn = bufferize_ssa_to_ir(ad_ssa_fn, preserve_stop_grad=getattr(el, "_ssa_ad_ctx", None) is not None)
    if cot_shape_pairs:
      # Insert cotangent shape checks inside ad_ir_fn right after each output shape dim is
      # defined (and strictly before backward ops read the cotangent buffer) so computed
      # primal output dims like conv1d l_out are always in scope.
      n_primal_p = len(ad_ir_fn.params) - len(cot_actuals)
      def_pos: dict[int, int] = {}
      for st_i, st in enumerate(ad_ir_fn.body):
        for dv in ir.stmt_defs(st):
          def_pos[dv.uid] = st_i
      checks_by_pos: dict[int, list[ir.Stmt]] = {}
      err_info = ir.ErrorInfo("ValueError", f"{what}: cotangent shape does not match output shape", el.loc())
      for ir_i, cot_i in cot_shape_pairs:
        res_item = ad_ir_fn.results[ir_i]
        ct_param = ad_ir_fn.params[n_primal_p + cot_i]
        if isinstance(res_item, ArrayResult) and isinstance(ct_param, ArrayParam):
          for r_d, c_d in zip(res_item.shape, ct_param.shape):
            if ir.same(r_d, c_d):
              continue
            ins = 0
            for node in ir.walk_expr(r_d):
              if isinstance(node, ir.Var) and node.uid in def_pos:
                ins = max(ins, def_pos[node.uid] + 1)
            checks_by_pos.setdefault(ins, []).append(ir.Check(cmp("eq", r_d, c_d), err_info, ()))
      if checks_by_pos:
        new_body: list[ir.Stmt] = []
        for st_i, st in enumerate(ad_ir_fn.body):
          if st_i in checks_by_pos:
            new_body.extend(checks_by_pos[st_i])
          new_body.append(st)
        if len(ad_ir_fn.body) in checks_by_pos:
          new_body.extend(checks_by_pos[len(ad_ir_fn.body)])
        ad_ir_fn.body = new_body
    if _cfg.config.verify:
      verify_ir(ad_ir_fn, f"frontend_ad {what} post-bufferize")

    inlined = _inline_ad_fn(el, ad_ir_fn, [*param_origs, *cot_actuals], ad_ssa_fn=ad_ssa_fn)
  except _SSAAdFallback as exc:
    raise el.error(UnsupportedError, f"cannot differentiate through {exc}") from None

  ad_stats.record_ssa()
  n_ir_outs = len(ir_results)
  primal_ir_vals = inlined[:n_ir_outs]
  grad_vals = inlined[n_ir_outs:]

  out_recon = [primal_ir_vals[ir_i] if k == "ir" else static_v for k, ir_i, static_v in out_map]
  primal_out_tree = unflatten_tree(out_recon, out_spec)
  grad_by_idx = {idx: g for idx, g in zip(wrt_indices, grad_vals)}
  grads = tuple(_fill_slot_tree(sl, grad_by_idx) for sl in slots)
  return (primal_out_tree, grads)


def _extract_tangent_actuals(
  el, primal_arg: Any, tangent_arg: Any, slot_tree: Any, out_map: dict[int, Any], what: str
) -> None:
  if isinstance(slot_tree, _StaticSlot):
    return
  if isinstance(slot_tree, _WrtSlot):
    if slot_tree.is_array:
      ta = el.as_array(tangent_arg)
      pa = slot_tree.orig_val
      if ta.rank != pa.rank:
        raise el.error(TypeInferenceError, f"{what}: tangent rank {ta.rank} does not match primal rank {pa.rank}")
      for d1, d2 in zip(pa.shape, ta.shape):
        el.check(cmp("eq", d1, d2), "ValueError", f"{what}: tangent shape does not match primal shape")
      ta = el.as_concrete(el.cast_array(ta, pa.elt))
      if not ta.contig:
        ta = el.materialize(ta, "t_c")
      out_map[slot_tree.param_index] = ta
    else:
      pe = slot_tree.orig_val
      out_map[slot_tree.param_index] = cast(el.as_scalar(tangent_arg, f"{what} tangent"), pe.type.strong)
    return
  if isinstance(slot_tree, RaggedArray):
    if not isinstance(tangent_arg, RaggedArray):
      raise el.error(TypeInferenceError, f"{what}: expected RaggedArray tangent, got {describe(tangent_arg)}")
    _extract_tangent_actuals(el, primal_arg.values, tangent_arg.values, slot_tree.values, out_map, what)
    return
  if record := record_type(slot_tree):
    t_rec = record_type(tangent_arg)
    if t_rec is None or t_rec.cls is not record.cls:
      raise el.error(TypeInferenceError, f"{what}: tangent record type mismatch")
    _extract_tangent_actuals(
      el, record.values(primal_arg), t_rec.values(tangent_arg), record.values(slot_tree), out_map, what
    )
    return
  if isinstance(slot_tree, tuple):
    if not isinstance(tangent_arg, tuple) or len(tangent_arg) != len(slot_tree):
      raise el.error(TypeInferenceError, f"{what}: tangent tuple structure mismatch")
    for p, t, s in zip(primal_arg, tangent_arg, slot_tree):
      _extract_tangent_actuals(el, p, t, s, out_map, what)


def jvp_call(el, fn, primals, tangents, what: str = "jvp"):
  """SSA-AD driver for ``par.jvp``."""
  p_tuple = primals if isinstance(primals, tuple) else (primals,)
  t_tuple = tangents if isinstance(tangents, tuple) else (tangents,)
  if len(p_tuple) != len(t_tuple):
    raise el.error(
      TypeInferenceError,
      f"{what}: primals ({len(p_tuple)}) and tangents ({len(t_tuple)}) must have the same length",
    )
  p_bound_in = [el.bindable(a, "primal") for a in p_tuple]
  t_bound_in = [el.bindable(a, "tangent") for a in t_tuple]

  primal_params: list[Var | ArrayParam] = []
  param_origs: list[Any] = []
  wrt_indices: list[int] = []
  slots: list[Any] = []
  call_args: list[Any] = []
  tang_by_idx: dict[int, Any] = {}
  for p, t in zip(p_bound_in, t_bound_in):
    bp, sl = _bind_wrt_tree(el, p, primal_params, param_origs, wrt_indices, what, in_record=True, allow_static=True)
    call_args.append(bp)
    slots.append(sl)
    _extract_tangent_actuals(el, p, t, sl, tang_by_idx, what)

  param_buf_uids = {p.buf.uid for p in primal_params if isinstance(p, ArrayParam)}

  def _run_primal():
    raw = el.call(fn, call_args, {})
    return raw, _prepare_primal_outputs(el, raw, param_buf_uids)

  (raw_out, (out_leaves, out_spec, ir_results, out_map)), sub_block, sub_scope, subfunctions, hooks = (
    _sub_elaborate_primal(
      el, "jvp", _run_primal, primal_params=primal_params, param_origs=param_origs, all_in_vals=p_bound_in
    )
  )

  try:
    free_s, free_b = _collect_free_vars(sub_block, ir_results, subfunctions, primal_params)
    _append_captured_params(
      primal_params,
      param_origs,
      free_s,
      free_b,
      known_arrays=_collect_known_arrays(p_bound_in, el=el),
    )

    primal_fn = Function(
      getattr(fn, "name", getattr(fn, "__name__", "jvp_primal")),
      primal_params,
      sub_block,
      ir_results,
      sub_scope,
      loc=el.loc(),
      dim_facts=dict(getattr(el, "dim_facts", {})),
      dim_samples=_primal_dim_samples(el, primal_params, param_origs),
      subfunctions=subfunctions,
    )
    primal_fn._ssa_ad_hooks = hooks

    ssa_fn = _lift_and_check_ssa(primal_fn, el=el)
    ad_ssa_fn = ssa_jvp(ssa_fn, wrt=wrt_indices, name=f"{primal_fn.name}_jvp")
    if _cfg.config.verify:
      verify_ssa(ad_ssa_fn, f"frontend_ad {what}", allow_legacy=False)
    ad_ir_fn = bufferize_ssa_to_ir(ad_ssa_fn, preserve_stop_grad=getattr(el, "_ssa_ad_ctx", None) is not None)
    if _cfg.config.verify:
      verify_ir(ad_ir_fn, f"frontend_ad {what} post-bufferize")

    tang_actuals = [tang_by_idx[idx] for idx in wrt_indices]
    inlined = _inline_ad_fn(el, ad_ir_fn, [*param_origs, *tang_actuals], ad_ssa_fn=ad_ssa_fn)
  except _SSAAdFallback as exc:
    raise el.error(UnsupportedError, f"cannot differentiate through {exc}") from None

  ad_stats.record_ssa()
  n_ir_outs = len(ir_results)
  primal_ir_vals = inlined[:n_ir_outs]
  tang_ir_vals = inlined[n_ir_outs:]

  p_recon = [primal_ir_vals[ir_i] if k == "ir" else static_v for k, ir_i, static_v in out_map]
  t_recon = [
    tang_ir_vals[ir_i]
    if k == "ir"
    and (
      (isinstance(static_v, Expr) and is_float(static_v))
      or (isinstance(static_v, ArrayVal) and static_v.elt.kind == "f")
    )
    else (primal_ir_vals[ir_i] if k == "ir" else static_v)
    for k, ir_i, static_v in out_map
  ]
  return (unflatten_tree(p_recon, out_spec), unflatten_tree(t_recon, out_spec))


def hvp_call(el, fn, primals, tangents, argnum=None, what: str = "hvp"):
  """SSA-AD driver for ``par.hvp`` (forward-over-reverse ``ssa_hvp``)."""
  single_input = not isinstance(primals, tuple)
  p_tuple = (primals,) if single_input else primals
  t_tuple = (tangents,) if single_input else tangents
  if len(p_tuple) != len(t_tuple):
    raise el.error(
      TypeInferenceError,
      f"{what}: primals ({len(p_tuple)}) and tangents ({len(t_tuple)}) must have the same length",
    )
  if argnum is None:
    wrt = 0 if len(p_tuple) == 1 else tuple(range(len(p_tuple)))
  else:
    wrt = argnum

  targets, single_wrt = _resolve_targets(el, fn, wrt, list(p_tuple), {}, what)
  p_bound_in = [el.bindable(a, "primal") for a in p_tuple]
  t_bound_in = [el.bindable(a, "tangent") for a in t_tuple]

  primal_params: list[Var | ArrayParam] = []
  param_origs: list[Any] = []
  all_jvp_indices: list[int] = []
  vjp_wrt_indices: list[int] = []
  slots: dict[int, Any] = {}
  call_args = list(p_bound_in)
  tang_by_idx: dict[int, Any] = {}

  # hvp(fn, primals, tangents, argnum=wrt) == jvp(grad(fn, argnum=wrt), primals, tangents):
  # inner VJP differentiates wrt `wrt_pos_set`; outer JVP differentiates wrt ALL float inputs along `tangents`!
  wrt_pos_set = {key for kind, key in targets if kind == "pos" and isinstance(key, int)}
  for pos in range(len(p_bound_in)):
    is_wrt = pos in wrt_pos_set
    before = len(all_jvp_indices)
    call_args[pos], slots[pos] = _bind_wrt_tree(
      el, call_args[pos], primal_params, param_origs, all_jvp_indices, what, allow_static=not is_wrt
    )
    if is_wrt:
      vjp_wrt_indices.extend(all_jvp_indices[before:])
    _extract_tangent_actuals(el, p_bound_in[pos], t_bound_in[pos], slots[pos], tang_by_idx, what)

  raw_out, sub_block, sub_scope, subfunctions, hooks = _sub_elaborate_primal(
    el,
    "hvp",
    lambda: el.call(fn, call_args, {}),
    primal_params=primal_params,
    param_origs=param_origs,
    all_in_vals=p_bound_in,
  )
  if isinstance(raw_out, ArrayVal) and raw_out.rank == 0:
    with el.in_block(sub_block, sub_scope):
      raw_out = el.as_scalar(raw_out)
  if not isinstance(raw_out, Expr) or not is_float(raw_out):
    raise el.error(
      TypeInferenceError,
      f"{what} needs a function that returns a floating point scalar; this one returns {describe(raw_out)}",
    )

  try:
    ir_results: list[Expr | ArrayResult] = [raw_out]
    free_s, free_b = _collect_free_vars(sub_block, ir_results, subfunctions, primal_params)
    _append_captured_params(
      primal_params,
      param_origs,
      free_s,
      free_b,
      known_arrays=_collect_known_arrays(p_bound_in, el=el),
    )

    primal_fn = Function(
      getattr(fn, "name", getattr(fn, "__name__", "hvp_primal")),
      primal_params,
      sub_block,
      ir_results,
      sub_scope,
      loc=el.loc(),
      dim_facts=dict(getattr(el, "dim_facts", {})),
      dim_samples=_primal_dim_samples(el, primal_params, param_origs),
      subfunctions=subfunctions,
    )
    primal_fn._ssa_ad_hooks = hooks

    ssa_fn = _lift_and_check_ssa(primal_fn, el=el)
    vjp_fn = ssa_vjp(
      ssa_fn,
      wrt=vjp_wrt_indices,
      rematerialize=True,
      return_primals=False,
      name=f"{primal_fn.name}_vjp",
    )
    ad_ssa_fn = ssa_jvp(vjp_fn, wrt=all_jvp_indices, name=f"{primal_fn.name}_hvp")
    if _cfg.config.verify:
      verify_ssa(ad_ssa_fn, f"frontend_ad {what}", allow_legacy=False)
    ad_ir_fn = bufferize_ssa_to_ir(ad_ssa_fn, preserve_stop_grad=getattr(el, "_ssa_ad_ctx", None) is not None)
    if _cfg.config.verify:
      verify_ir(ad_ir_fn, f"frontend_ad {what} post-bufferize")

    cot_seed = Const(1.0, raw_out.type.strong)
    tang_actuals = [tang_by_idx[idx] for idx in all_jvp_indices]
    inlined = _inline_ad_fn(el, ad_ir_fn, [*param_origs, cot_seed, *tang_actuals], ad_ssa_fn=ad_ssa_fn)
  except _SSAAdFallback as exc:
    raise el.error(UnsupportedError, f"cannot differentiate through {exc}") from None

  ad_stats.record_ssa()
  n_wrt = len(vjp_wrt_indices)
  hvp_vals = inlined[n_wrt:]
  hvp_by_idx = {idx: h for idx, h in zip(vjp_wrt_indices, hvp_vals)}
  ordered_hvps = [_fill_slot_tree(slots[key], hvp_by_idx) for _, key in targets if isinstance(key, int)]
  return ordered_hvps[0] if single_wrt else tuple(ordered_hvps)


# ---------------------------------------------------------------------------
# Public AD primitives: stop_gradient, custom_vjp, custom_jvp, checkpoint,
# jacfwd, jacrev, hessian
# ---------------------------------------------------------------------------


def stop_gradient_val(el, v):
  """Zero-copy gradient barrier: detach ``v`` from active SSA AD."""
  if getattr(el, "_ssa_ad_ctx", None) is None:
    return v
  if isinstance(v, RaggedArray):
    return RaggedArray(stop_gradient_val(el, v.values), v.offsets)
  if record := record_type(v):
    return record.build(stop_gradient_val(el, record.values(v)))
  if isinstance(v, tuple):
    return tuple(stop_gradient_val(el, x) for x in v)
  if isinstance(v, Expr):
    if not is_float(v):
      return v
    sg = Var("sg", v.type.strong)
    el.block.append(Assign(sg, RtCall("__pk_stop_grad", (cast(v, sg.type),), sg.type, pure=True)))
    return sg
  if isinstance(v, ArrayVal):
    if v.elt.kind != "f":
      return v
    c = el.as_concrete(v)
    sg_buf = Var("sg", c.buf.type)
    el.block.append(Assign(sg_buf, RtCall("__pk_stop_grad_buf", (c.buf,), c.buf.type, pure=True)))
    return ArrayVal(c.elt, c.shape, buf=sg_buf, offset=c.offset, strides=c.strides, contig=c.contig)
  return v


def custom_vjp_call(el, fn, fwd, bwd, args: list, kwargs: dict):
  """Elaborate a custom VJP call (either ``(fwd, bwd)`` pair or closure-style pullback)."""
  ssa_ctx = getattr(el, "_ssa_ad_ctx", None)
  if ssa_ctx is not None and ssa_ctx.mode in ("vjp", "hvp"):
    return trace_custom_vjp_call(el, fn, fwd, bwd, args, kwargs)
  return el.call(fn, args, kwargs)


def custom_jvp_call(el, fn, jvp_rule, args: list, kwargs: dict, *, flat_args: bool = False):
  """Staged dispatch for custom forward-mode JVP rules."""
  ssa_ctx = getattr(el, "_ssa_ad_ctx", None)
  if ssa_ctx is not None and ssa_ctx.mode == "jvp" and jvp_rule is not None:
    return trace_custom_jvp_call(el, fn, jvp_rule, args, kwargs, flat_args=flat_args)
  return el.call(fn, args, kwargs)


def checkpoint_call(el, fn, args: list, kwargs: dict):
  """Rematerialize ``fn(*args, **kwargs)`` during reverse-mode AD."""
  if getattr(el, "_ssa_ad_ctx", None) is not None:
    return trace_checkpoint_call(el, fn, args, kwargs)
  return el.call(fn, args, kwargs)


def _basis_vector(el, shape: tuple[Expr, ...], elt: ScalarType, flat_idx: Expr) -> ArrayVal:
  """Delayed 1-hot basis array of ``shape`` with ``1.0`` at flat index ``flat_idx``."""
  if not shape:
    return el.delayed(elt, (), lambda _: Const(1.0, elt), cost=1)
  strides: list[Expr] = [Const(1, I)] * len(shape)
  for k in range(len(shape) - 2, -1, -1):
    strides[k] = el.tmp(ops.imul(strides[k + 1], shape[k + 1]), "bs")

  def at(idx):
    flat: Expr = ZERO
    for iv, st in zip(idx, strides):
      flat = iadd(flat, ops.imul(iv, st))
    return ops.select(cmp("eq", flat, flat_idx), Const(1.0, elt), Const(0.0, elt))

  return el.delayed(elt, shape, at, cost=2)


def _jacobian_leaf_info(el, x, what: str):
  if isinstance(x, Expr) and is_float(x):
    return (), x.type.strong, Const(1, I), True
  if isinstance(x, ArrayVal) and x.elt.kind == "f":
    return x.shape, x.elt, el.tmp(ops.iprod(x.shape), "n_in"), False
  raise el.error(TypeInferenceError, f"{what} expects a floating-point scalar or array argument, got {describe(x)}")


def jacfwd_call(el, fn, argnum, args: list, kwargs: dict, what: str = "jacfwd"):
  """Forward-mode Jacobian of ``fn`` with respect to positional argument ``argnum``."""
  if kwargs:
    raise el.error(UnsupportedError, f"{what}() does not currently support keyword arguments")
  k = el.static_int(argnum, f"argnum for {what}")
  if not 0 <= k < len(args):
    raise el.error(TypeInferenceError, f"{what}: invalid argnum {k} for {len(args)} arguments")
  args = [el.bindable(a, "arg") for a in args]
  x = args[k]
  in_shape, in_elt, n_in, x_is_scalar = _jacobian_leaf_info(el, x, what)

  zero_tangs = tuple(zero_like_tree(el, a) for a in args)
  if x_is_scalar:
    tangs = list(zero_tangs)
    tangs[k] = Const(1.0, in_elt)
    _, dout = jvp_call(el, fn, tuple(args), tuple(tangs), what)
    return dout

  with el.trial():
    tangs0 = list(zero_tangs)
    tangs0[k] = el.materialize(_basis_vector(el, in_shape, in_elt, ZERO), "e0")
    _, sample = jvp_call(el, fn, tuple(args), tuple(tangs0), what)

  if isinstance(sample, Expr) and is_float(sample):
    out_shape, out_elt, out_is_scalar = (), sample.type.strong, True
  elif isinstance(sample, ArrayVal) and sample.elt.kind == "f":
    out_shape, out_elt, out_is_scalar = sample.shape, sample.elt, False
  else:
    raise el.error(TypeInferenceError, f"{what} expects a float scalar or array output, got {describe(sample)}")

  jac_flat = el.alloc_array(out_elt, (*out_shape, n_in), zero=False, label="jacfwd")

  def col_body(j: Expr) -> None:
    tangs = list(zero_tangs)
    tangs[k] = el.materialize(_basis_vector(el, in_shape, in_elt, j), "ej")
    _, col = jvp_call(el, fn, tuple(args), tuple(tangs), what)
    if out_is_scalar:
      el.emit(Store(jac_flat.buf, j, cast(col, out_elt)))
    else:
      dest_slice = el.getitem(jac_flat, (*(slice(None),) * len(out_shape), j))
      el.store_array(dest_slice, el.cast_array(col, out_elt))

  el.for_range(ZERO, n_in, col_body, name="j")
  el.record_store(jac_flat)
  return el.reshape(jac_flat, (*out_shape, *in_shape), checked=False)


def jacrev_call(el, fn, argnum, args: list, kwargs: dict, what: str = "jacrev"):
  """Reverse-mode Jacobian of ``fn`` with respect to positional argument ``argnum``."""
  if kwargs:
    raise el.error(UnsupportedError, f"{what}() does not currently support keyword arguments")
  k = el.static_int(argnum, f"argnum for {what}")
  if not 0 <= k < len(args):
    raise el.error(TypeInferenceError, f"{what}: invalid argnum {k} for {len(args)} arguments")
  args = [el.bindable(a, "arg") for a in args]
  x = args[k]
  in_shape, in_elt, _, x_is_scalar = _jacobian_leaf_info(el, x, what)

  with el.trial():
    sample = el.call(fn, list(args), {})
  if isinstance(sample, Expr) and is_float(sample):
    out_shape, out_elt, n_out, out_is_scalar = (), sample.type.strong, Const(1, I), True
  elif isinstance(sample, ArrayVal) and sample.elt.kind == "f":
    out_shape, out_elt, n_out, out_is_scalar = sample.shape, sample.elt, el.tmp(ops.iprod(sample.shape), "n_out"), False
  else:
    raise el.error(TypeInferenceError, f"{what} expects a float scalar or array output, got {describe(sample)}")

  if out_is_scalar:
    _, grads = vjp_apply(el, fn, tuple(args), Const(1.0, out_elt), what)
    return grads[k]

  jac_flat = el.alloc_array(in_elt, (n_out, *in_shape), zero=False, label="jacrev")

  def row_body(i: Expr) -> None:
    ct = el.materialize(_basis_vector(el, out_shape, out_elt, i), "ei")
    _, grads = vjp_apply(el, fn, tuple(args), ct, what)
    gk = grads[k]
    if x_is_scalar:
      el.emit(Store(jac_flat.buf, i, cast(gk, in_elt)))
    else:
      dest_slice = el.getitem(jac_flat, (i, *(slice(None),) * len(in_shape)))
      el.store_array(dest_slice, el.cast_array(gk, in_elt))

  el.for_range(ZERO, n_out, row_body, name="i")
  el.record_store(jac_flat)
  return el.reshape(jac_flat, (*out_shape, *in_shape), checked=False)


def hessian_call(el, fn, argnum, args: list, kwargs: dict, what: str = "hessian"):
  """Exact Hessian matrix/tensor via forward-over-reverse ``jacfwd(grad(fn))``."""
  if kwargs:
    raise el.error(UnsupportedError, f"{what}() does not currently support keyword arguments")
  k = el.static_int(argnum, f"argnum for {what}")
  if not 0 <= k < len(args):
    raise el.error(TypeInferenceError, f"{what}: invalid argnum {k} for {len(args)} arguments")
  args = [el.bindable(a, "arg") for a in args]
  x = args[k]
  in_shape, in_elt, n_in, x_is_scalar = _jacobian_leaf_info(el, x, what)
  zero_tangs = tuple(zero_like_tree(el, a) for a in args)

  if x_is_scalar:
    tangs = list(zero_tangs)
    tangs[k] = Const(1.0, in_elt)
    return hvp_call(el, fn, tuple(args), tuple(tangs), argnum=k, what=what)

  hess_flat = el.alloc_array(in_elt, (*in_shape, n_in), zero=False, label="hess")

  def col_body(j: Expr) -> None:
    tangs = list(zero_tangs)
    tangs[k] = el.materialize(_basis_vector(el, in_shape, in_elt, j), "ej")
    hv = hvp_call(el, fn, tuple(args), tuple(tangs), argnum=k, what=what)
    dest_slice = el.getitem(hess_flat, (*(slice(None),) * len(in_shape), j))
    el.store_array(dest_slice, el.cast_array(hv, in_elt))

  el.for_range(ZERO, n_in, col_body, name="j")
  el.record_store(hess_flat)
  return el.reshape(hess_flat, (*in_shape, *in_shape), checked=False)


__all__ = [
  "ADStats",
  "ad_stats",
  "checkpoint_call",
  "custom_jvp_call",
  "custom_vjp_call",
  "differentiate",
  "get_ad_stats",
  "hessian_call",
  "hvp_call",
  "jacfwd_call",
  "jacrev_call",
  "jvp_call",
  "reset_ad_stats",
  "stop_gradient_val",
  "trace_checkpoint_call",
  "trace_custom_jvp_call",
  "trace_custom_vjp_call",
  "vjp_apply",
]
