"""Split a reverse-mode VJP into residual-saving forward and backward specializations.

PyTorch's `torch.autograd.Function` invokes `forward` and `backward` as two
separate calls. Rather than recomputing the entire forward pass inside
`backward`, this module differentiates via 5-op SSA AD
(`ssa_vjp` with `rematerialize=True` so `O(N^2)`
intermediates like attention scores/probabilities and `O(BT*V)` logits are
rematerialized instead of saved), then partitions the bufferized IR into:

* `fwd_spec`: executes forward once (with Law 1 FlashAttention / CCE fusion)
  and returns `(outputs, *saved_bufs, *saved_scalars)`;
* `bwd_spec`: takes `(*primals, *saved_bufs, *saved_scalars, *cotangents)`
  and executes only the backward kernels.

If any invariant cannot be proven statically (e.g. a live buffer allocated
inside dynamic control flow), `compile_split_vjp` returns `None` and
`torch_op` falls back cleanly to the joint staged VJP.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterable
from dataclasses import dataclass

from .. import api as _api
from ..errors import ParakeetError
from ..frontend import signature as _sig
from ..frontend.arrays import Restart
from ..frontend.elab import Elaborated, Elaborator, ElabState, Options, _sanitize
from ..frontend.source import get_source
from ..ndtypes import BufType, ScalarType
from ..ssa import frontend_ad as _fad
from ..ssa.autodiff import ssa_vjp
from ..ssa.bufferize import bufferize_ssa_to_ir
from ..syntax import clone as _clone
from ..syntax import ir
from ..syntax.ir import (
  Alloc,
  ArrayParam,
  ArrayResult,
  Assign,
  CallSub,
  Cast,
  Const,
  Expr,
  Function,
  Incref,
  IndexExpand,
  IndexFilter,
  IndexReduce,
  IndexScatter,
  IndexTile,
  Load,
  Null,
  Prim,
  Release,
  ReleaseScope,
  RtCall,
  Scope,
  Stmt,
  Store,
  Var,
)
from ..syntax.ops import ONE, ZERO, I, cmp, iprod
from ..syntax.values import ArrayVal, PyFunc, Undefined
from . import boundary_peel as _boundary_peel
from . import pipeline as _pipeline
from .ad_builders import zero_like_leaf, zero_like_tree


@dataclass
class SplitVJP:
  fwd_spec: _api.Specialization
  bwd_spec: _api.Specialization
  multiple: bool
  n_outputs: int
  res_sources: tuple[tuple[str, int], ...]  # ("out", out_idx) | ("res", res_idx)
  n_saved_bufs: int
  n_saved_scalars: int
  ct_out_indices: tuple[int, ...]
  ct_dtypes: tuple[ScalarType, ...]
  out_input_deps: tuple[frozenset[int], ...] = ()


def _is_float_val(v) -> bool:
  t = getattr(v, "type", None)
  elt = getattr(t, "elt", t)
  return getattr(elt, "kind", None) == "f"


def _ssa_output_input_deps(ssa_fn, param_to_arg: dict[int, int]) -> tuple[frozenset[int], ...]:
  """For each SSA result, return primal argument indices with a non-stopped floating path."""
  from ..ssa import ir as _ssa

  deps: dict[int, set[int]] = {}
  for idx, p in enumerate(ssa_fn.params):
    arg_idx = param_to_arg.get(idx)
    if arg_idx is not None and _is_float_val(p):
      deps[p.uid] = {arg_idx}

  def _walk(stmts) -> None:
    for st in stmts:
      if isinstance(st, _ssa.StopGrad):
        deps[st.result.uid] = set()
        continue
      if isinstance(st, _ssa.If):
        _walk(st.then)
        _walk(st.orelse)
        for phi in st.phis:
          s: set[int] = set()
          for v in (phi.then_val, phi.else_val):
            for node in _ssa.walk_ssa_expr(v):
              if isinstance(node, _ssa.Val):
                s |= deps.get(node.uid, set())
          if s and _is_float_val(phi.result):
            deps[phi.result.uid] = s
        continue
      if isinstance(st, (_ssa.ForRange, _ssa.While)):
        for _ in range(2):
          for carry in st.carries:
            s = set()
            for v in (carry.init, carry.next_val):
              for node in _ssa.walk_ssa_expr(v):
                if isinstance(node, _ssa.Val):
                  s |= deps.get(node.uid, set())
            if s and _is_float_val(carry.iter_arg):
              deps[carry.iter_arg.uid] = deps.get(carry.iter_arg.uid, set()) | s
          if isinstance(st, _ssa.While) and st.cond_body:
            _walk(st.cond_body)
          _walk(st.body)
          for carry in st.carries:
            s = set(deps.get(carry.iter_arg.uid, set()))
            for node in _ssa.walk_ssa_expr(carry.next_val):
              if isinstance(node, _ssa.Val):
                s |= deps.get(node.uid, set())
            if s and _is_float_val(carry.result):
              deps[carry.result.uid] = deps.get(carry.result.uid, set()) | s
        continue
      if isinstance(st, (_ssa.CustomAD, _ssa.Checkpoint)):
        in_vals = getattr(st, "inputs", ())
        in_params = getattr(st, "primal_params", ())
        for iv, pv in zip(in_vals, in_params):
          if isinstance(iv, _ssa.Val) and iv.uid in deps:
            deps[pv.uid] = set(deps[iv.uid])
        for sub in _ssa.ssa_sub_blocks(st):
          _walk(sub)
        out_exprs = getattr(st, "primal_results", ())
        if out_exprs and len(out_exprs) == len(st.results):
          for oe, dv in zip(out_exprs, st.results):
            if _is_float_val(dv):
              rd: set[int] = set()
              for node in _ssa.walk_ssa_expr(oe):
                if isinstance(node, _ssa.Val):
                  rd |= deps.get(node.uid, set())
              if rd:
                deps[dv.uid] = deps.get(dv.uid, set()) | rd
          continue
      for sub in _ssa.ssa_sub_blocks(st):
        _walk(sub)
      read_deps: set[int] = set()
      for rv in _ssa.ssa_stmt_reads(st):
        for node in _ssa.walk_ssa_expr(rv):
          if isinstance(node, _ssa.Val):
            read_deps |= deps.get(node.uid, set())
      if read_deps:
        for dv in _ssa.ssa_stmt_defs(st):
          if isinstance(dv, _ssa.Val) and _is_float_val(dv):
            deps[dv.uid] = deps.get(dv.uid, set()) | read_deps

  _walk(ssa_fn.body)
  out_deps: list[frozenset[int]] = []
  for r in ssa_fn.results:
    if isinstance(r, _ssa.Val) and _is_float_val(r):
      out_deps.append(frozenset(deps.get(r.uid, ())))
    else:
      out_deps.append(frozenset())
  return tuple(out_deps)


def _collect_expr_vars(e: Expr, out: dict[int, Var]) -> None:
  for node in ir.walk_expr(e):
    if isinstance(node, Var):
      out[node.uid] = node


def _collect_monoidal_used(mp: ir.MonoidalTilePlan, out: dict[int, Var]) -> None:
  bound: set[int] = {v.uid for v in mp.batch_index}
  if mp.mask_index_vars is not None:
    bound.update(v.uid for v in mp.mask_index_vars)
  if mp.tile_origin_vars is not None:
    bound.update(v.uid for v in mp.tile_origin_vars)
  exprs: list[Expr] = [*mp.batch_shape, mp.m_dim, mp.n_dim, mp.k_dim]
  if mp.d_dim is not None:
    exprs.append(mp.d_dim)
  for e_opt in (mp.score_scale, mp.mask_cond, mp.mask_index, mp.mask_fill, mp.tile_false_guard, mp.tile_true_guard):
    if e_opt is not None:
      exprs.append(e_opt)
  exprs.extend(mp.aux_exprs.values())
  for e in exprs:
    for node in ir.walk_expr(e):
      if isinstance(node, Var) and node.uid not in bound:
        out[node.uid] = node
  if mp.mask_buf is not None:
    out[mp.mask_buf.uid] = mp.mask_buf
  for b in mp.out_bufs.values():
    out[b.uid] = b
  for st in mp.stages.values():
    st_def: set[int] = {v.uid for v in st.index}
    for sub in ir.walk_stmts(st.body):
      for dv in ir.stmt_defs(sub):
        st_def.add(dv.uid)
    for sub in ir.walk_stmts(st.body):
      for e in ir.stmt_exprs(sub):
        for node in ir.walk_expr(e):
          if isinstance(node, Var) and node.uid not in st_def and node.uid not in bound:
            out[node.uid] = node
    for node in ir.walk_expr(st.value):
      if isinstance(node, Var) and node.uid not in st_def and node.uid not in bound:
        out[node.uid] = node


def _collect_used_vars(stmts: list[Stmt], results: list) -> dict[int, Var]:
  used: dict[int, Var] = {}
  for s in ir.walk_stmts(stmts):
    for e in ir.stmt_exprs(s):
      _collect_expr_vars(e, used)
    if isinstance(s, IndexTile) and s.monoidal_tile is not None:
      _collect_monoidal_used(s.monoidal_tile, used)
    elif isinstance(s, Release):
      used[s.var.uid] = s.var
  for r in results:
    if isinstance(r, ArrayResult):
      used[r.buf.uid] = r.buf
      _collect_expr_vars(r.offset, used)
      for e in (*r.shape, *r.strides):
        _collect_expr_vars(e, used)
    else:
      _collect_expr_vars(r, used)
  return used


def _collect_defined_uids(stmts: list[Stmt]) -> set[int]:
  out: set[int] = set()
  for s in ir.walk_stmts(stmts):
    for v in ir.stmt_defs(s):
      out.add(v.uid)
  return out


def _collect_written_buf_uids(stmts: list[Stmt], subfunctions: list[Function] | tuple[Function, ...] = ()) -> set[int]:
  written: set[int] = set()
  for s in ir.walk_stmts(stmts):
    if isinstance(s, Store):
      written.add(s.buf.uid)
    elif isinstance(s, IndexScatter):
      for u in s.updates:
        written.add(u.buf.uid)
    elif isinstance(s, IndexTile) and s.monoidal_tile is not None:
      for b in s.monoidal_tile.out_bufs.values():
        written.add(b.uid)
    elif isinstance(s, CallSub) and 0 <= s.sub_idx < len(subfunctions):
      sub_fn = subfunctions[s.sub_idx]
      sub_written = _collect_written_buf_uids(sub_fn.body, sub_fn.subfunctions)
      for p, a in zip(sub_fn.params, s.args):
        if isinstance(p, Var) and isinstance(p.type, BufType) and p.uid in sub_written and isinstance(a, Var):
          written.add(a.uid)
    elif isinstance(s, Assign) and isinstance(s.value, RtCall) and not s.value.pure:
      if s.value.name == "gemm" and len(s.value.args) > 1:
        out_arg = s.value.args[1]
        if isinstance(out_arg, Var) and isinstance(out_arg.type, BufType):
          written.add(out_arg.uid)
      else:
        for a in s.value.args:
          if isinstance(a, Var) and isinstance(a.type, BufType):
            written.add(a.uid)
  return written


def _collect_alloc_buf_uids(stmts: list[Stmt]) -> set[int]:
  out: set[int] = set()
  for s in ir.walk_stmts(stmts):
    if isinstance(s, Alloc):
      out.add(s.var.uid)
    elif isinstance(s, IndexFilter):
      out.add(s.out.uid)
    elif isinstance(s, IndexExpand):
      out.add(s.offsets.uid)
      for buf, _ in s.values:
        out.add(buf.uid)
    elif isinstance(s, IndexTile):
      for st in s.stages:
        out.add(st.buf.uid)
    elif isinstance(s, CallSub):
      for ov in s.outs:
        if isinstance(ov.type, BufType):
          out.add(ov.uid)
  return out


def _rebind_fn_scope(stmts: list[Stmt], old_scope: Scope, new_scope: Scope) -> None:
  for s in ir.walk_stmts(stmts):
    if isinstance(s, ReleaseScope) and s.scope is old_scope:
      s.scope = new_scope
    elif isinstance(s, IndexReduce) and s.home is old_scope:
      s.home = new_scope
    sc = getattr(s, "scope", None)
    if isinstance(sc, Scope) and sc.parent is old_scope:
      sc.parent = new_scope
    if isinstance(s, IndexTile):
      for st in s.stages:
        if st.scope.parent is old_scope:
          st.scope.parent = new_scope


def _is_pure_scalar_expr(e: Expr) -> bool:
  for node in ir.walk_expr(e):
    if isinstance(node, (Load, Null)):
      return False
    if isinstance(node, RtCall) and not node.pure:
      return False
    if isinstance(node, Var) and isinstance(node.type, BufType):
      return False
    if not isinstance(node, (Var, Const, Prim, Cast, RtCall)):
      return False
  return True


def _bind_result_dimensions(sub: Function, bindings: dict[int, Expr], shapes: Iterable[tuple[Expr, ...]]) -> None:
  """Expose pure single-assignment shape expressions in the caller's scope.

  A saved intermediate can have a local dimension such as batch * length
  even when the subfunction returns no scalar for it. Leave unresolved
  shapes to the joint VJP instead of leaking a private variable.
  """
  needed = {v.uid for shape in shapes for d in shape for v in ir.walk_expr(d) if isinstance(v, Var)}
  if needed <= bindings.keys():
    return
  defined = set()
  mutable = set()
  for st in ir.walk_stmts(sub.body):
    for v in ir.stmt_defs(st):
      if v.uid in defined:
        mutable.add(v.uid)
      defined.add(v.uid)
  params = {v.uid for v in sub.params if isinstance(v, Var)}
  mutable.update(params & defined)
  chain = []
  for st in reversed(sub.body):
    if not isinstance(st, Assign) or st.var.uid not in needed or st.var.uid in bindings or st.var.uid in mutable:
      continue
    if not _is_pure_scalar_expr(st.value):
      continue
    deps = {v.uid for v in ir.walk_expr(st.value) if isinstance(v, Var)}
    if deps & mutable:
      continue
    needed.update(deps)
    chain.append((st, deps))
  for st, deps in reversed(chain):
    if deps <= bindings.keys():
      bindings[st.var.uid] = _clone.subst_expr(st.value, bindings)


def _param_var_uids(params: list) -> set[int]:
  uids: set[int] = set()
  for p in params:
    if isinstance(p, ArrayParam):
      uids.add(p.buf.uid)
      uids.add(p.offset.uid)
      for v in p.shape:
        uids.add(v.uid)
      if p.strides is not None:
        for v in p.strides:
          uids.add(v.uid)
    else:
      uids.add(p.uid)
  return uids


def _copy_param(p):
  if isinstance(p, ArrayParam):
    return ArrayParam(
      p.buf,
      p.offset,
      p.shape,
      p.strides,
      writes=False,
      disjoint=p.disjoint,
      stride_axes=p.stride_axes,
    )
  return p


def _elaborate_split(
  primal,
  names: tuple[str, ...],
  arg_keys: tuple,
  cell_keys: tuple,
  leaves: list,
  options: Options,
  static: frozenset[int],
):
  """Elaborate `primal` with a tape and partition into `(fwd_elab, bwd_elab, meta)`."""
  leaf_shapes = (
    {
      i: (lv._host.shape if isinstance(lv, _api.DeviceArray) else lv.shape)
      for i, lv in enumerate(leaves)
      if hasattr(lv, "shape")
    }
    if options.shape_specialization
    else None
  )
  state = ElabState(static_leaves=set(static))
  for _ in range(_api.MAX_RESTARTS):
    cur_static = frozenset(state.static_leaves)
    keys = _api._rewrite_keys(arg_keys, cell_keys, leaves, cur_static)
    try:
      return _elaborate_split_once(primal, (names, *keys), state, options, leaf_shapes, cur_static, keys)
    except Restart:
      state.restarts += 1
  return None


def _elaborate_split_once(primal, arg_keys, state: ElabState, options: Options, leaf_shapes, cur_static, keys):
  Var._counter = 0
  el = Elaborator(primal, arg_keys, state, options, leaf_shapes=leaf_shapes)
  src = get_source(primal)
  pos = [0]
  arg_values = [el.value_from_key(k, "arg", pos, n) for k, n in zip(arg_keys[1], arg_keys[0])]
  el.n_arg_leaves = pos[0]
  cells = {}
  for cname, ckey in arg_keys[2]:
    if ckey == ("unbound",):
      cells[cname] = Undefined(cname, "is a closure variable that has not been assigned yet")
    else:
      cells[cname] = el.value_from_key(ckey, "arg", pos, cname)
  if options.disjoint_inputs:
    for param in el.array_params:
      param.disjoint = True
  primal_params = list(el.params)
  root = PyFunc(primal, cells)
  el._deferred_restart = None
  el._deferred_count = 0
  el._deferred_keys = set()

  sub_primal_params: list[Var | ArrayParam] = []
  param_origs: list = []
  wrt_indices: list[int] = []
  slots: list = []
  bound_args: list = []
  for a in arg_values:
    ba, sl = _fad._bind_wrt_tree(
      el, a, sub_primal_params, param_origs, wrt_indices, "vjp", in_record=True, allow_static=True
    )
    bound_args.append(ba)
    slots.append(sl)
  param_to_arg: dict[int, int] = {}
  leaf_i = 0
  for p_i, p in enumerate(sub_primal_params):
    if isinstance(p, ArrayParam):
      param_to_arg[p_i] = leaf_i
      leaf_i += 1
  if not wrt_indices:
    return None

  param_buf_uids = {p.buf.uid for p in sub_primal_params if isinstance(p, ArrayParam)}

  def _run_primal():
    raw = el.call_user(root, [], {}, None, env=dict(zip(arg_keys[0], bound_args)))
    return raw, _fad._prepare_primal_outputs(el, raw, param_buf_uids)

  try:
    (out, (out_leaves, out_spec, ir_results, out_map)), sub_block, sub_scope, subfunctions, hooks = (
      _fad._sub_elaborate_primal(
        el,
        "vjp",
        _run_primal,
        primal_params=sub_primal_params,
        param_origs=param_origs,
        all_in_vals=arg_values,
      )
    )
  except ParakeetError:
    return None

  if el._deferred_restart is not None:
    raise Restart(el._deferred_restart)
  if el.writes_unknown or any(_sig.count_leaves(im.type_key) > 0 for im in el.implicits):
    return None
  if any(isinstance(p, ArrayParam) and p.writes for p in primal_params):
    return None

  # Validate flat single-tensor or tuple-of-tensors output (same contract as torch_op).
  multiple = isinstance(out, tuple)
  out_items = list(out) if multiple else [out]
  if not all(isinstance(item, ArrayVal) for item in out_items):
    return None
  if len(out_leaves) != len(out_items) or len(ir_results) != len(out_items):
    return None

  # Create contiguous cotangent parameters for each floating-point output leaf.
  ct_params: list[ArrayParam] = []
  ct_out_indices: list[int] = []
  ct_dtypes: list[ScalarType] = []
  cot_actuals: list = []
  ct_shape_checks: list[tuple[tuple[Expr, ...], tuple[Var, ...]]] = []
  ct_idx = 0
  for idx, ol in enumerate(out_leaves):
    if isinstance(ol, ArrayVal) and ol.elt.kind == "f":
      c_buf = Var(f"ct{ct_idx}", BufType(ol.elt))
      c_off = Var(f"ct{ct_idx}_off", I)
      c_shape = tuple(Var(f"ct{ct_idx}_n{k}", I) for k in range(ol.rank))
      el.nonneg.update(v.uid for v in c_shape)
      el.nonneg.add(c_off.uid)
      c_strides = _fad._row_major_strides(c_shape)
      ct_p = ArrayParam(c_buf, c_off, c_shape, None)
      ct_params.append(ct_p)
      ct_out_indices.append(idx)
      ct_dtypes.append(ol.elt)
      ct_shape_checks.append((ol.shape, c_shape))
      c_arr = ArrayVal(ol.elt, c_shape, buf=c_buf, offset=c_off, strides=c_strides, contig=True)
      cot_actuals.append(c_arr)
      ct_idx += 1
    elif isinstance(ol, ArrayVal):
      cot_actuals.append(zero_like_leaf(el, ol))
    else:
      return None
  if not ct_params:
    return None

  try:
    free_s, free_b = _fad._collect_free_vars(sub_block, ir_results, subfunctions, sub_primal_params)
    _fad._append_captured_params(
      sub_primal_params,
      param_origs,
      free_s,
      free_b,
      known_arrays=_fad._collect_known_arrays(arg_values),
    )
    primal_fn = Function(
      _sanitize(primal.__name__) + "_vjp_primal",
      sub_primal_params,
      sub_block,
      ir_results,
      sub_scope,
      loc=src.location(),
      dim_facts=dict(el.dim_facts),
      dim_samples=_fad._primal_dim_samples(el, sub_primal_params, param_origs),
      subfunctions=subfunctions,
    )
    primal_fn._ssa_ad_hooks = hooks

    ssa_fn = _fad._lift_and_check_ssa(primal_fn, el=el)
    out_input_deps = _ssa_output_input_deps(ssa_fn, param_to_arg)
    ad_ssa_fn = ssa_vjp(
      ssa_fn,
      wrt=wrt_indices,
      rematerialize=True,
      return_primals=True,
      name=f"{primal_fn.name}_vjp",
    )
    ad_ir_fn = bufferize_ssa_to_ir(ad_ssa_fn)
    split_holder: list[int] = []
    inlined = _fad._inline_ad_fn(el, ad_ir_fn, [*param_origs, *cot_actuals], split_idx_out=split_holder)
  except (_fad._SSAAdFallback, ParakeetError):
    return None

  if not split_holder:
    return None
  split_idx = split_holder[0]

  n_primals = len(ir_results)
  primal_ir_vals = inlined[:n_primals]
  grad_ir_vals = inlined[n_primals:]
  if not all(isinstance(v, ArrayVal) for v in primal_ir_vals):
    return None
  concrete_outs: list[ArrayVal] = []
  for c_out, ol, ir_res in zip(primal_ir_vals, out_leaves, ir_results):
    if c_out.rank != ol.rank:
      # Restore contiguous reshaped views (e.g. 0-d scalar loss reshaped from a (1,) buffer)
      # whose backing SSA tensor kept the producer loop's physical shape.
      if (
        c_out.contig
        and (ol.contig or isinstance(ir_res, ArrayResult))
        and all(isinstance(d, Const) for d in ol.shape)
        and all(isinstance(d, Const) for d in c_out.shape)
      ):
        ol_prod = 1
        for d in ol.shape:
          ol_prod *= int(d.value)
        co_prod = 1
        for d in c_out.shape:
          co_prod *= int(d.value)
        if ol_prod == co_prod:
          c_out = ArrayVal(
            c_out.elt,
            ol.shape,
            buf=c_out.buf,
            offset=c_out.offset,
            strides=_fad._row_major_strides(ol.shape),
            contig=True,
          )
        else:
          return None
      else:
        return None
    concrete_outs.append(c_out)

  # Emit cotangent shape checks at the start of bwd_body (after split_idx)
  bwd_checks: list[Stmt] = []
  with el.in_block(bwd_checks):
    for o_idx, c_shape in zip(ct_out_indices, [cs for _, cs in ct_shape_checks]):
      for d1, d2 in zip(concrete_outs[o_idx].shape, c_shape):
        el.check(cmp("eq", d1, d2), "ValueError", "vjp: cotangent shape does not match output shape")
  if bwd_checks:
    el.body_block[split_idx:split_idx] = bwd_checks

  grad_by_idx = {idx: g for idx, g in zip(wrt_indices, grad_ir_vals)}
  grads_list = []
  for sl, orig_a in zip(slots, arg_values):
    if isinstance(sl, _fad._StaticSlot):
      grads_list.append(zero_like_tree(el, orig_a))
    else:
      grads_list.append(_fad._fill_slot_tree(sl, grad_by_idx))
  grads = tuple(grads_list)
  if primal.__code__.co_flags & inspect.CO_VARARGS:
    grads = (*grads[:-1], *grads[-1])
  if el._deferred_restart is not None:
    raise Restart(el._deferred_restart)
  if any(_sig.count_leaves(im.type_key) > 0 for im in el.implicits):
    return None

  # Export grad results into bwd_results (emits any materializations/Increfs into el.body_block[split_idx:]).
  el.results = []
  grad_spec = el.export(grads)
  bwd_results = list(el.results)

  fwd_raw = el.body_block[:split_idx]
  bwd_body = el.body_block[split_idx:]
  orig_owned = list(el.fn_scope.owned)

  # Map top-level definitions in entry_block + fwd_raw for dependency tracing.
  top_assigns: dict[int, tuple[int, Assign]] = {}
  top_allocs: dict[int, Alloc] = {}
  top_buf_counts: dict[int, Expr] = {}
  all_allocs: dict[int, Alloc] = {}
  released_in_fwd: set[int] = set()
  all_fwd_prefix = el.entry_block + fwd_raw
  for order_i, st in enumerate(all_fwd_prefix):
    if isinstance(st, Assign):
      if st.var.uid in top_assigns:
        # Re-assigned top-level variable (mutable): disallow pure hoisting.
        top_assigns[st.var.uid] = (-1, st)
      else:
        top_assigns[st.var.uid] = (order_i, st)
    elif isinstance(st, Alloc):
      top_allocs[st.var.uid] = st
      top_buf_counts[st.var.uid] = st.count
    elif isinstance(st, CallSub) and 0 <= st.sub_idx < len(el.subfunctions):
      sub_fn = el.subfunctions[st.sub_idx]
      sub_abi = getattr(sub_fn, "_sub_abi", None)
      if sub_abi is not None:
        sub_subst: dict[int, Expr] = {
          p.uid: a for p, a in zip(sub_fn.params, st.args) if isinstance(p, Var) and not isinstance(p.type, BufType)
        }
        for sr, co in zip(sub_fn.results, st.outs):
          if isinstance(sr, Var) and not isinstance(sr.type, BufType):
            sub_subst[sr.uid] = co
        _bind_result_dimensions(sub_fn, sub_subst, (meta[1] for meta in sub_abi.buf_results.values()))
        for k, ov in enumerate(st.outs):
          if isinstance(ov.type, BufType) and k in sub_abi.buf_results:
            if any(
              isinstance(v, Var) and v.uid not in sub_subst for d in sub_abi.buf_results[k][1] for v in ir.walk_expr(d)
            ):
              continue
            shp_exprs = tuple(_clone.subst_expr(d, sub_subst) for d in sub_abi.buf_results[k][1])
            top_buf_counts[ov.uid] = iprod(shp_exprs) if shp_exprs else ONE

  def _collect_if_allocs(stmts: list[Stmt]) -> None:
    for st in stmts:
      if isinstance(st, Alloc):
        all_allocs[st.var.uid] = st
      elif isinstance(st, Release):
        released_in_fwd.add(st.var.uid)
      elif isinstance(st, ir.If):
        _collect_if_allocs(st.then)
        _collect_if_allocs(st.orelse)

  _collect_if_allocs(all_fwd_prefix)
  for st in ir.walk_stmts(all_fwd_prefix):
    if isinstance(st, Release):
      released_in_fwd.add(st.var.uid)
  orig_owned_uids = {ov.uid for ov in orig_owned}

  primal_param_uids = _param_var_uids(primal_params)
  ct_param_uids = _param_var_uids(ct_params)
  bwd_def_uids = _collect_defined_uids(bwd_body)
  bwd_used = _collect_used_vars(bwd_body, bwd_results)
  bwd_written_bufs = _collect_written_buf_uids(bwd_body, el.subfunctions)

  # Identify all variables used in backward that come from forward (not params, not defined in bwd).
  need_from_fwd = {
    uid: var
    for uid, var in bwd_used.items()
    if uid not in bwd_def_uids and uid not in primal_param_uids and uid not in ct_param_uids
  }

  # Any forward buffer that is written by backward cannot be safely shared as a read-only residual.
  if any(uid in bwd_written_bufs for uid, v in need_from_fwd.items() if isinstance(v.type, BufType)):
    return None

  # Check whether any output buffer is already an exact full-span contiguous buffer we can reuse.
  out_buf_map: dict[int, int] = {}
  for o_idx, c_out in enumerate(concrete_outs):
    if (
      c_out.buf.uid in top_buf_counts
      and c_out.contig
      and isinstance(c_out.offset, Const)
      and int(c_out.offset.value) == 0
      and c_out.buf.uid not in out_buf_map
    ):
      out_buf_map[c_out.buf.uid] = o_idx

  # Separate live buffers vs live scalars.
  out_all_buf_uids = {c_out.buf.uid for c_out in concrete_outs}
  live_bufs: list[Var] = []
  live_scalars: list[Var] = []
  # For live BufType phis defined inside top-level If branches (e.g. SDPA empty-key guard),
  # record the per-branch (block, assign_idx, count_expr) sites so we can thread a runtime length.
  if_phi_buf_sites: dict[int, list[tuple[list[Stmt], int, Expr]]] = {}

  def _resolve_if_phi_buf(
    target_uid: int,
    stmts: list[Stmt],
    alias_allocs: dict[int, Alloc],
  ) -> list[tuple[list[Stmt], int, Expr]] | None:
    """Return defining (block, assign_idx, count_expr) sites if `target_uid` is definitely
    assigned owned, non-released, read-only Alloc buffers along all paths through `stmts`."""
    cur_sites: list[tuple[list[Stmt], int, Expr]] | None = None
    local_aliases = dict(alias_allocs)
    for idx_s, st in enumerate(stmts):
      if isinstance(st, Alloc):
        if (
          st.var.uid in orig_owned_uids
          and st.var.uid not in released_in_fwd
          and st.var.uid not in bwd_written_bufs
          and st.var.uid not in out_all_buf_uids
        ):
          local_aliases[st.var.uid] = st
      elif isinstance(st, Assign) and isinstance(st.var.type, BufType):
        src_alloc = local_aliases.get(st.value.uid) if isinstance(st.value, Var) else None
        if st.var.uid == target_uid:
          if src_alloc is None:
            return None
          cur_sites = [(stmts, idx_s, src_alloc.count)]
        elif src_alloc is not None:
          local_aliases[st.var.uid] = src_alloc
        else:
          local_aliases.pop(st.var.uid, None)
      elif isinstance(st, ir.If):
        t_sites = _resolve_if_phi_buf(target_uid, st.then, local_aliases)
        e_sites = _resolve_if_phi_buf(target_uid, st.orelse, local_aliases)
        if t_sites is not None and e_sites is not None:
          cur_sites = [*t_sites, *e_sites]
        elif t_sites is not None or e_sites is not None:
          # Only one branch re-assigned target_uid: unsafe unless already defined before If
          if cur_sites is None:
            return None
          cur_sites = [*cur_sites, *(t_sites or ()), *(e_sites or ())]
      elif isinstance(st, (ir.ForRange, ir.While)):
        # Bail if target_uid is assigned inside a loop
        if any(isinstance(sub, Assign) and sub.var.uid == target_uid for sub in ir.walk_stmts([st])):
          return None
    return cur_sites

  for uid in sorted(need_from_fwd):
    v = need_from_fwd[uid]
    if isinstance(v.type, BufType):
      if uid in top_buf_counts:
        # Verify the buffer is owned by fn_scope (not freed early by a nested ReleaseScope).
        if uid not in orig_owned_uids or uid in released_in_fwd:
          return None
        live_bufs.append(v)
      else:
        sites = _resolve_if_phi_buf(uid, all_fwd_prefix, {})
        if not sites:
          # Allocated inside a nested loop or non-Alloc producer -> fall back safely.
          return None
        if_phi_buf_sites[uid] = sites
        live_bufs.append(v)
    else:
      live_scalars.append(v)

  # Any live buffer that overlaps with a non-full-contiguous output buffer falls back safely
  # (avoids duplicate address promotion on CUDA native output handoff).
  for bv in live_bufs:
    if bv.uid in out_all_buf_uids and bv.uid not in out_buf_map:
      return None

  # Partition live scalars into hoistable pure scalar chains (recomputed from primal_params) vs saved_scalars.
  pure_hoist: dict[int, tuple[int, Assign]] = {}
  saved_scalars: list[Var] = []

  def try_hoist(v: Var, visiting: set[int]) -> bool:
    if v.uid in primal_param_uids or v.uid in pure_hoist:
      return True
    if v.uid in visiting:
      return False
    entry = top_assigns.get(v.uid)
    if entry is None or entry[0] < 0:
      return False
    order_i, st = entry
    if not _is_pure_scalar_expr(st.value):
      return False
    visiting.add(v.uid)
    deps: dict[int, Var] = {}
    _collect_expr_vars(st.value, deps)
    ok = all(try_hoist(dv, visiting) for dv in deps.values())
    visiting.discard(v.uid)
    if ok:
      pure_hoist[v.uid] = (order_i, st)
    return ok

  for sv in live_scalars:
    if not try_hoist(sv, set()):
      saved_scalars.append(sv)

  # Preserve pure primal-dimension Checks (e.g. matmul inner-dim equality `K_x == K_w`)
  # in bwd_fn so IndexFacts in backward has the exact same dimension equalities as forward.
  hoisted_checks: list[ir.Check] = []
  for st in all_fwd_prefix:
    if isinstance(st, ir.Check) and _is_pure_scalar_expr(st.cond):
      c_deps: dict[int, Var] = {}
      _collect_expr_vars(st.cond, c_deps)
      for a in st.args:
        _collect_expr_vars(a, c_deps)
      if all(try_hoist(dv, set()) for dv in c_deps.values()):
        hoisted_checks.append(st)

  # Build fwd_ir: returns (outputs, *saved_bufs, *saved_scalars).
  fwd_body = list(el.entry_block) + list(fwd_raw)
  # Thread runtime length scalars for any If-phi saved buffers so ArrayResult has exact count.
  if_phi_len_vars: dict[int, Var] = {}
  if if_phi_buf_sites:
    pending_inserts: dict[int, tuple[list[Stmt], list[tuple[int, Assign]]]] = {}
    init_len_stmts: list[Stmt] = []
    for uid, sites in if_phi_buf_sites.items():
      bv = need_from_fwd[uid]
      len_v = Var(f"{bv.name}_res_len", I)
      if_phi_len_vars[uid] = len_v
      init_len_stmts.append(Assign(len_v, ZERO))
      for blk, assign_idx, cnt_e in sites:
        target_blk = fwd_body if blk is all_fwd_prefix else blk
        pending_inserts.setdefault(id(target_blk), (target_blk, []))[1].append((assign_idx, Assign(len_v, cnt_e)))
    for target_blk, items in pending_inserts.values():
      for assign_idx, ins_st in sorted(items, key=lambda x: x[0], reverse=True):
        target_blk.insert(assign_idx + 1, ins_st)
    fwd_body[:0] = init_len_stmts
  fwd_results: list = []
  out_res_specs: list = []
  for c_out in concrete_outs:
    fwd_body.append(Incref(c_out.buf))
    fwd_results.append(ArrayResult(c_out.buf, c_out.offset, c_out.shape, c_out.strides, c_out.elt))
    out_res_specs.append(("a", c_out.elt, c_out.rank))

  res_sources: list[tuple[str, int]] = []
  saved_buf_params: list[ArrayParam] = []
  saved_buf_specs: list = []
  res_idx = 0
  for bi, bv in enumerate(live_bufs):
    if bv.uid in out_buf_map:
      # Reuse output tensor directly instead of returning the same buffer twice!
      res_sources.append(("out", out_buf_map[bv.uid]))
      c_out = concrete_outs[out_buf_map[bv.uid]]
      rb_off = Var(f"res{bi}_off", I)
      rb_shape = tuple(Var(f"res{bi}_n{k}", I) for k in range(c_out.rank))
      saved_buf_params.append(ArrayParam(bv, rb_off, rb_shape, None))
    else:
      res_count: Expr = top_buf_counts[bv.uid] if bv.uid in top_buf_counts else if_phi_len_vars[bv.uid]
      res_sources.append(("res", res_idx))
      res_idx += 1
      fwd_body.append(Incref(bv))
      fwd_results.append(ArrayResult(bv, ZERO, (res_count,), (ONE,), bv.type.elt))
      saved_buf_specs.append(("a", bv.type.elt, 1))
      rb_off = Var(f"res{bi}_off", I)
      rb_n = Var(f"res{bi}_n0", I)
      saved_buf_params.append(ArrayParam(bv, rb_off, (rb_n,), None))

  saved_scalar_specs: list = []
  for sv in saved_scalars:
    fwd_results.append(sv)
    saved_scalar_specs.append(("s", sv.type))

  out_spec_tuple = ("t", *out_res_specs) if multiple else out_res_specs[0]
  fwd_result_spec = ("t", out_spec_tuple, ("t", *saved_buf_specs), ("t", *saved_scalar_specs))

  # Partition scope ownership cleanly between fwd_ir and bwd_ir.
  fwd_alloc_uids = _collect_alloc_buf_uids(fwd_body)
  bwd_alloc_uids = _collect_alloc_buf_uids(bwd_body)
  fwd_scope = el.fn_scope
  fwd_scope.owned = [v for v in orig_owned if v.uid in fwd_alloc_uids]

  bwd_scope = Scope("fn")
  bwd_scope.owned = [v for v in orig_owned if v.uid in bwd_alloc_uids]
  _rebind_fn_scope(bwd_body, fwd_scope, bwd_scope)

  hoisted_assigns = [Assign(st.var, st.value) for _, st in sorted(pure_hoist.values(), key=lambda x: x[0])]
  bwd_full_body = hoisted_assigns + hoisted_checks + bwd_body
  bwd_params = [_copy_param(p) for p in primal_params] + saved_buf_params + list(saved_scalars) + ct_params

  fwd_fn = Function(
    _sanitize(primal.__name__) + "_vjp_fwd",
    primal_params,
    fwd_body,
    fwd_results,
    fwd_scope,
    src.location(),
    dim_facts=dict(el.dim_facts),
    dim_samples=dict(el.dim_samples),
    subfunctions=list(el.subfunctions),
  )
  bwd_fn = Function(
    _sanitize(primal.__name__) + "_vjp_bwd",
    bwd_params,
    bwd_full_body,
    bwd_results,
    bwd_scope,
    src.location(),
    dim_facts=dict(el.dim_facts),
    dim_samples=dict(el.dim_samples),
    subfunctions=list(el.subfunctions),
  )
  if el.subfunctions:
    _boundary_peel._compact_unused_subfunctions(fwd_fn)
    _boundary_peel._compact_unused_subfunctions(bwd_fn)
    # If any inert subfunction is shared by both fwd_fn and bwd_fn, clone bwd_fn's copy so
    # independent pipeline optimization of fwd_fn never mutates bwd_fn's subfunction in place.
    fwd_sub_ids = {id(sf) for sf in fwd_fn.subfunctions}
    for si, sf in enumerate(bwd_fn.subfunctions):
      if id(sf) in fwd_sub_ids:
        bwd_fn.subfunctions[si] = _clone.clone_function(sf)

  fwd_elab = Elaborated(fwd_fn, fwd_result_spec, list(el.implicits), False)
  bwd_elab = Elaborated(bwd_fn, grad_spec, [], False)
  meta = (
    multiple,
    len(concrete_outs),
    tuple(res_sources),
    res_idx,
    len(saved_scalars),
    tuple(ct_out_indices),
    tuple(ct_dtypes),
    out_input_deps,
    cur_static,
    keys,
  )
  return fwd_elab, bwd_elab, meta


def compile_split_vjp(
  forward_jit: _api.jit,
  arrays: tuple,
  backend_name: str,
) -> tuple[SplitVJP, list] | None:
  """Compile a residual-saving `(fwd_spec, bwd_spec)` pair for `forward_jit(*arrays)`.

  Returns `(SplitVJP, passed_leaves)` on success, or `None` if the function
  uses constructs requiring fallback to the joint VJP.
  """
  primal = forward_jit.fn
  names, values = forward_jit._bind(arrays, {})
  leaves: list = []
  fixups: list = []
  try:
    arg_keys = tuple(_sig.classify(v, leaves, fixups) for v in values)
    fn_key = _sig.classify(primal, leaves, fixups)
  except _sig.Unsupported:
    return None
  if fixups:
    return None
  cell_keys = fn_key[3] if isinstance(fn_key[3], tuple) else ()
  backend = _api._backend_for_leaves(backend_name or forward_jit.backend or _api.config.backend, leaves)
  torch_cuda = any(getattr(v, "__parakeet_torch_cuda__", False) for v in leaves if isinstance(v, _api.DeviceArray))
  options = forward_jit._build_options(backend)
  options_bwd = forward_jit._build_options(backend)
  if sum(isinstance(v, (object,)) and hasattr(v, "shape") for v in leaves) > 1 and _api._disjoint_arrays(leaves):
    options.disjoint_inputs = False

  built = _elaborate_split(primal, names, arg_keys, cell_keys, leaves, options, frozenset())
  if built is None:
    return None
  fwd_elab, bwd_elab, meta = built
  (
    multiple,
    n_outputs,
    res_sources,
    n_saved_bufs,
    n_saved_scalars,
    ct_out_indices,
    ct_dtypes,
    out_input_deps,
    _static,
    keys,
  ) = meta

  try:
    _pipeline.run(fwd_elab.function, options)
    _pipeline.run(bwd_elab.function, options_bwd)
    fwd_mod = backend.build(fwd_elab.function, options.target)
    bwd_mod = backend.build(bwd_elab.function, options_bwd.target)
  except Exception:  # noqa: BLE001 - fall back cleanly to joint VJP on any split-pipeline edge case
    return None

  fwd_spec = _api.Specialization(primal.__name__ + "_fwd", keys, fwd_elab, fwd_mod, backend, None)
  fwd_spec.torch_cuda = torch_cuda
  bwd_spec = _api.Specialization(primal.__name__ + "_bwd", ((), ()), bwd_elab, bwd_mod, backend, None)
  bwd_spec.torch_cuda = torch_cuda

  passed = forward_jit._match(fwd_spec, leaves, [])
  if passed is None:
    return None
  split = SplitVJP(
    fwd_spec=fwd_spec,
    bwd_spec=bwd_spec,
    multiple=multiple,
    n_outputs=n_outputs,
    res_sources=res_sources,
    n_saved_bufs=n_saved_bufs,
    n_saved_scalars=n_saved_scalars,
    ct_out_indices=ct_out_indices,
    ct_dtypes=ct_dtypes,
    out_input_deps=out_input_deps,
  )
  return split, passed
