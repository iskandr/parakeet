"""Loop-Invariant Code Motion (LICM) and expression CSE for lowered ``ForRange`` loops.

Hoists loop-invariant floating-point computations (e.g. ``sqrt``, ``rsqrt``,
``div``, ``exp``, ``log``, ``tanh``) and proven read-only, non-aliasing,
in-bounds buffer loads out of positive-stride ``ForRange`` loops, deduplicating
identical hoisted subexpressions within each loop preheader.

Soundness invariants:
1. Only buffers never written in the loop and proven disjoint from every buffer
   written in the loop (either no writes in the loop, local ``Alloc`` buffers,
   or ``ArrayParam(disjoint=True)``) are eligible for load hoisting.
2. Loads are never speculated past ``If`` / ``Check`` / ``select`` unless an
   identical ``Load`` (or a ``Load`` at the exact same index into a buffer with
   an identical ``Alloc.count``) already executes unconditionally on iteration 0.
3. Whenever any hoisted expression contains a ``Load``, the hoisted preheader
   and ``ForRange`` are guarded by ``if start < stop:`` so zero-trip loops
   perform zero speculative memory reads.
4. Trapping operations (integer ``floordiv``/``mod``, float-to-int casts,
   ``RtCall``) are never speculated.
"""

from __future__ import annotations

from ..ndtypes import BufType, ScalarType
from ..syntax import ir
from ..syntax.ir import (
  Alloc,
  ArrayParam,
  Assign,
  Cast,
  Check,
  Const,
  Expr,
  ForRange,
  If,
  Load,
  ParLoop,
  Prim,
  Release,
  RtCall,
  Store,
  Var,
  While,
)
from ..syntax.ops import cmp

_EXPENSIVE_FLOAT_OPS = frozenset(
  {
    "div",
    "sqrt",
    "rsqrt",
    "exp",
    "exp2",
    "expm1",
    "log",
    "log2",
    "log1p",
    "tanh",
    "sin",
    "cos",
    "pow",
  }
)

_SAFE_FLOAT_OPS = _EXPENSIVE_FLOAT_OPS | frozenset(
  {
    "add",
    "sub",
    "mul",
    "neg",
    "abs",
    "min",
    "max",
    "select",
  }
)

_SAFE_INT_OPS = frozenset(
  {
    "add",
    "sub",
    "mul",
    "neg",
    "abs",
    "min",
    "max",
    "select",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "bitand",
    "bitor",
    "bitxor",
    "and",
    "or",
    "not",
  }
)


def _ekey(e: Expr) -> tuple:
  if isinstance(e, Var):
    return ("v", e.uid)
  if isinstance(e, Const):
    return ("c", e.type.kind, e.type.bits, e.value)
  if isinstance(e, Cast):
    return ("cast", e.type.kind, e.type.bits, _ekey(e.arg))
  if isinstance(e, Load):
    return ("l", e.buf.uid, _ekey(e.index))
  if isinstance(e, Prim):
    if e.op in ("add", "mul", "min", "max", "eq", "ne") and len(e.args) == 2:
      k0, k1 = _ekey(e.args[0]), _ekey(e.args[1])
      return ("p", e.op, e.type.name, k0, k1) if k0 <= k1 else ("p", e.op, e.type.name, k1, k0)
    return ("p", e.op, e.type.name, tuple(_ekey(a) for a in e.args))
  return ("o", id(e))


def _expr_var_uids(e: Expr) -> set[int]:
  return {x.uid for x in ir.walk_expr(e) if isinstance(x, Var)}


def _collect_loop_mutations(stmts: list) -> tuple[set[int], set[int], bool]:
  """Return ``(mutated_var_uids, written_buf_uids, has_opaque_call)`` for ``stmts``."""
  mut_vars: set[int] = set()
  written_bufs: set[int] = set()
  has_opaque_call = False
  for s in ir.walk_stmts(stmts):
    if isinstance(s, Assign):
      mut_vars.add(s.var.uid)
    elif isinstance(s, ForRange):
      mut_vars.add(s.var.uid)
    elif isinstance(s, Alloc):
      mut_vars.add(s.var.uid)
      written_bufs.add(s.var.uid)
    elif isinstance(s, Store):
      written_bufs.add(s.buf.uid)
    elif isinstance(s, Release):
      written_bufs.add(s.var.uid)
    elif isinstance(s, ir.IndexMap):
      mut_vars.update(v.uid for v in s.index)
    elif isinstance(s, ir.IndexReduce):
      mut_vars.update(v.uid for v in s.index)
      for f in s.folds:
        mut_vars.add(f.result.uid)
        mut_vars.add(f.a.uid)
        mut_vars.add(f.b.uid)
        for cy in f.carries:
          mut_vars.add(cy.result.uid)
          mut_vars.add(cy.a.uid)
          mut_vars.add(cy.b.uid)
    elif isinstance(s, ParLoop):
      mut_vars.update((s.chunk.uid, s.start.uid, s.stop.uid))
    for e in ir.stmt_exprs(s):
      for x in ir.walk_expr(e):
        if isinstance(x, RtCall) and (not x.pure or any(isinstance(a.type, BufType) for a in x.args)):
          has_opaque_call = True
  return mut_vars, written_bufs, has_opaque_call


def _collect_uncond_loads(e: Expr, out: set[tuple[int, tuple]]) -> None:
  """Collect ``(buf_uid, ekey(index))`` for loads guaranteed to execute unconditionally when ``e`` evaluates."""
  if isinstance(e, Load):
    _collect_uncond_loads(e.index, out)
    out.add((e.buf.uid, _ekey(e.index)))
  elif isinstance(e, Cast):
    _collect_uncond_loads(e.arg, out)
  elif isinstance(e, Prim):
    if e.op == "select" and len(e.args) == 3:
      _collect_uncond_loads(e.args[0], out)
    elif e.op in ("and", "or") and len(e.args) == 2:
      _collect_uncond_loads(e.args[0], out)
    else:
      for a in e.args:
        _collect_uncond_loads(a, out)


def _collect_loop_uncond_loads(body: list) -> set[tuple[int, tuple]]:
  """Collect loads that execute unconditionally on iteration 0 before any ``Check``/``If``/branch."""
  out: set[tuple[int, tuple]] = set()
  for s in body:
    if isinstance(s, Assign):
      _collect_uncond_loads(s.value, out)
    elif isinstance(s, Store):
      _collect_uncond_loads(s.index, out)
      _collect_uncond_loads(s.value, out)
    elif isinstance(s, ir.Comment):
      continue
    else:
      # Stop at Check, If, While, Break, nested loops, etc. so nothing after a guard is treated as unconditional.
      break
  return out


def _is_buf_readonly_disjoint(
  buf_uid: int,
  written_bufs: set[int],
  has_opaque_call: bool,
  local_allocs: set[int],
  disjoint_params: set[int],
) -> bool:
  if has_opaque_call or buf_uid in written_bufs:
    return False
  if not written_bufs:
    return True
  if buf_uid in local_allocs or buf_uid in disjoint_params:
    return True
  # If every written buffer is a fresh local Alloc, no external param can alias it.
  return written_bufs.issubset(local_allocs)


def _is_load_inbounds_safe(
  load: Load,
  conditional: bool,
  uncond_loads: set[tuple[int, tuple]],
  uncond_size_indices: set[tuple[tuple, tuple]],
  alloc_counts: dict[int, tuple],
) -> bool:
  if not conditional:
    return True
  idx_k = _ekey(load.index)
  if (load.buf.uid, idx_k) in uncond_loads:
    return True
  cnt_k = alloc_counts.get(load.buf.uid)
  if cnt_k is not None and (cnt_k, idx_k) in uncond_size_indices:
    return True
  return False


def _is_hoistable_expr(
  e: Expr,
  variant_vars: set[int],
  written_bufs: set[int],
  has_opaque_call: bool,
  local_allocs: set[int],
  disjoint_params: set[int],
  alloc_counts: dict[int, tuple],
  uncond_loads: set[tuple[int, tuple]],
  uncond_size_indices: set[tuple[tuple, tuple]],
  *,
  conditional: bool,
) -> tuple[bool, bool, bool]:
  """Return ``(is_hoistable, has_worthwhile_op, has_load)`` for ``e``.

  ``has_worthwhile_op`` is True when ``e`` contains an expensive float op
  (``div``/``sqrt``/``exp``/``log``/``tanh``/...) or a loop-invariant ``Load``.
  """
  if isinstance(e, Const):
    return True, False, False
  if isinstance(e, Var):
    return (e.uid not in variant_vars), False, False
  if isinstance(e, Cast):
    if isinstance(e.arg.type, ScalarType) and e.arg.type.is_float and isinstance(e.type, ScalarType) and e.type.is_int:
      return False, False, False
    ok, worth, has_ld = _is_hoistable_expr(
      e.arg,
      variant_vars,
      written_bufs,
      has_opaque_call,
      local_allocs,
      disjoint_params,
      alloc_counts,
      uncond_loads,
      uncond_size_indices,
      conditional=conditional,
    )
    return ok, worth, has_ld
  if isinstance(e, Load):
    if e.buf.uid in variant_vars:
      return False, False, False
    if not _is_buf_readonly_disjoint(e.buf.uid, written_bufs, has_opaque_call, local_allocs, disjoint_params):
      return False, False, False
    idx_ok, _, idx_ld = _is_hoistable_expr(
      e.index,
      variant_vars,
      written_bufs,
      has_opaque_call,
      local_allocs,
      disjoint_params,
      alloc_counts,
      uncond_loads,
      uncond_size_indices,
      conditional=conditional,
    )
    if not idx_ok:
      return False, False, False
    if not _is_load_inbounds_safe(e, conditional, uncond_loads, uncond_size_indices, alloc_counts):
      return False, False, False
    return True, True, True or idx_ld
  if isinstance(e, Prim):
    if not isinstance(e.type, ScalarType):
      return False, False, False
    if e.type.is_float:
      if e.op not in _SAFE_FLOAT_OPS:
        return False, False, False
    elif e.op not in _SAFE_INT_OPS:
      return False, False, False
    worth = e.type.is_float and e.op in _EXPENSIVE_FLOAT_OPS
    has_ld = False
    for a in e.args:
      a_ok, a_worth, a_ld = _is_hoistable_expr(
        a,
        variant_vars,
        written_bufs,
        has_opaque_call,
        local_allocs,
        disjoint_params,
        alloc_counts,
        uncond_loads,
        uncond_size_indices,
        conditional=conditional or (e.op in ("select", "and", "or") and a is not e.args[0]),
      )
      if not a_ok:
        return False, False, False
      worth = worth or a_worth
      has_ld = has_ld or a_ld
    return True, worth, has_ld
  return False, False, False


def _hoist_in_expr(
  e: Expr,
  *,
  conditional: bool,
  variant_vars: set[int],
  written_bufs: set[int],
  has_opaque_call: bool,
  local_allocs: set[int],
  disjoint_params: set[int],
  alloc_counts: dict[int, tuple],
  uncond_loads: set[tuple[int, tuple]],
  uncond_size_indices: set[tuple[tuple, tuple]],
  hoisted_map: dict[tuple, Var],
  hoisted_stmts: list[Assign],
  state: list[bool],  # [any_hoisted_load]
) -> Expr:
  if isinstance(e, (Const, Var)):
    return e
  ok, worth, has_ld = _is_hoistable_expr(
    e,
    variant_vars,
    written_bufs,
    has_opaque_call,
    local_allocs,
    disjoint_params,
    alloc_counts,
    uncond_loads,
    uncond_size_indices,
    conditional=conditional,
  )
  if ok and worth and isinstance(e.type, ScalarType):
    # Recursively hoist inner subexpressions first? No: hoisting maximal loop-invariant
    # expressions keeps register count minimal, while still CSE-sharing identical
    # expressions (e.g. `sqrt(var[row] / C + eps)` appearing both standalone and inside
    # `1.0 / sqrt(...)` -> check if an inner subexpression is ALREADY in hoisted_map!).
    e_sub = _rewrite_with_existing_hoisted(e, hoisted_map)
    k = _ekey(e)
    if k in hoisted_map:
      return hoisted_map[k]
    v = Var("licm", e.type)
    hoisted_map[k] = v
    hoisted_stmts.append(Assign(v, e_sub))
    if has_ld:
      state[0] = True
    return v

  # Not wholly hoistable (depends on loop var); recurse into children.
  if isinstance(e, Cast):
    arg = _hoist_in_expr(
      e.arg,
      conditional=conditional,
      variant_vars=variant_vars,
      written_bufs=written_bufs,
      has_opaque_call=has_opaque_call,
      local_allocs=local_allocs,
      disjoint_params=disjoint_params,
      alloc_counts=alloc_counts,
      uncond_loads=uncond_loads,
      uncond_size_indices=uncond_size_indices,
      hoisted_map=hoisted_map,
      hoisted_stmts=hoisted_stmts,
      state=state,
    )
    return e if arg is e.arg else Cast(arg, e.type)
  if isinstance(e, Load):
    idx = _hoist_in_expr(
      e.index,
      conditional=conditional,
      variant_vars=variant_vars,
      written_bufs=written_bufs,
      has_opaque_call=has_opaque_call,
      local_allocs=local_allocs,
      disjoint_params=disjoint_params,
      alloc_counts=alloc_counts,
      uncond_loads=uncond_loads,
      uncond_size_indices=uncond_size_indices,
      hoisted_map=hoisted_map,
      hoisted_stmts=hoisted_stmts,
      state=state,
    )
    return e if idx is e.index else Load(e.buf, idx)
  if isinstance(e, Prim):
    new_args = []
    changed = False
    for idx_a, a in enumerate(e.args):
      child_cond = conditional or (e.op in ("select", "and", "or") and idx_a > 0)
      na = _hoist_in_expr(
        a,
        conditional=child_cond,
        variant_vars=variant_vars,
        written_bufs=written_bufs,
        has_opaque_call=has_opaque_call,
        local_allocs=local_allocs,
        disjoint_params=disjoint_params,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
      )
      new_args.append(na)
      if na is not a:
        changed = True
    return Prim(e.op, tuple(new_args), e.type) if changed else e
  if isinstance(e, RtCall):
    new_args = [
      _hoist_in_expr(
        a,
        conditional=conditional,
        variant_vars=variant_vars,
        written_bufs=written_bufs,
        has_opaque_call=has_opaque_call,
        local_allocs=local_allocs,
        disjoint_params=disjoint_params,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
      )
      for a in e.args
    ]
    if any(na is not a for na, a in zip(new_args, e.args, strict=True)):
      return RtCall(e.name, tuple(new_args), e.type, e.pure)
    return e
  return e


def _rewrite_with_existing_hoisted(e: Expr, hoisted_map: dict[tuple, Var]) -> Expr:
  k = _ekey(e)
  if k in hoisted_map:
    return hoisted_map[k]
  if isinstance(e, Cast):
    na = _rewrite_with_existing_hoisted(e.arg, hoisted_map)
    return e if na is e.arg else Cast(na, e.type)
  if isinstance(e, Load):
    ni = _rewrite_with_existing_hoisted(e.index, hoisted_map)
    return e if ni is e.index else Load(e.buf, ni)
  if isinstance(e, Prim):
    nas = tuple(_rewrite_with_existing_hoisted(a, hoisted_map) for a in e.args)
    return e if all(na is a for na, a in zip(nas, e.args, strict=True)) else Prim(e.op, nas, e.type)
  return e


def _walk_and_hoist_loop(
  stmts: list,
  *,
  conditional: bool,
  variant_vars: set[int],
  written_bufs: set[int],
  has_opaque_call: bool,
  local_allocs: set[int],
  disjoint_params: set[int],
  alloc_counts: dict[int, tuple],
  uncond_loads: set[tuple[int, tuple]],
  uncond_size_indices: set[tuple[tuple, tuple]],
  hoisted_map: dict[tuple, Var],
  hoisted_stmts: list[Assign],
  state: list[bool],
) -> None:
  cond_now = conditional
  for st in stmts:
    if isinstance(st, Assign):
      st.value = _hoist_in_expr(
        st.value,
        conditional=cond_now,
        variant_vars=variant_vars,
        written_bufs=written_bufs,
        has_opaque_call=has_opaque_call,
        local_allocs=local_allocs,
        disjoint_params=disjoint_params,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
      )
    elif isinstance(st, Store):
      st.index = _hoist_in_expr(
        st.index,
        conditional=cond_now,
        variant_vars=variant_vars,
        written_bufs=written_bufs,
        has_opaque_call=has_opaque_call,
        local_allocs=local_allocs,
        disjoint_params=disjoint_params,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
      )
      st.value = _hoist_in_expr(
        st.value,
        conditional=cond_now,
        variant_vars=variant_vars,
        written_bufs=written_bufs,
        has_opaque_call=has_opaque_call,
        local_allocs=local_allocs,
        disjoint_params=disjoint_params,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
      )
    elif isinstance(st, If):
      st.cond = _hoist_in_expr(
        st.cond,
        conditional=cond_now,
        variant_vars=variant_vars,
        written_bufs=written_bufs,
        has_opaque_call=has_opaque_call,
        local_allocs=local_allocs,
        disjoint_params=disjoint_params,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
      )
      _walk_and_hoist_loop(
        st.then,
        conditional=True,
        variant_vars=variant_vars,
        written_bufs=written_bufs,
        has_opaque_call=has_opaque_call,
        local_allocs=local_allocs,
        disjoint_params=disjoint_params,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
      )
      _walk_and_hoist_loop(
        st.orelse,
        conditional=True,
        variant_vars=variant_vars,
        written_bufs=written_bufs,
        has_opaque_call=has_opaque_call,
        local_allocs=local_allocs,
        disjoint_params=disjoint_params,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
      )
      cond_now = True
    elif isinstance(st, (Check, ir.Break)):
      cond_now = True
    elif isinstance(st, (ForRange, While)):
      _walk_and_hoist_loop(
        st.body,
        conditional=True,
        variant_vars=variant_vars,
        written_bufs=written_bufs,
        has_opaque_call=has_opaque_call,
        local_allocs=local_allocs,
        disjoint_params=disjoint_params,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
      )
      cond_now = True


def _hoist_for_range(
  loop: ForRange,
  local_allocs: set[int],
  disjoint_params: set[int],
  alloc_counts: dict[int, tuple],
  mutable_vars: set[int],
  *,
  is_gpu: bool = False,
) -> list:
  """Attempt to hoist loop-invariant subexpressions out of ``loop``.
  Returns a replacement statement list (either ``[loop]`` or guarded preheader + ``loop``)."""
  # First recurse into nested blocks inside loop.body
  loop.body[:] = _hoist_block(loop.body, local_allocs, disjoint_params, alloc_counts, mutable_vars, is_gpu=is_gpu)

  if not (isinstance(loop.step, Const) and isinstance(loop.step.value, int) and loop.step.value > 0):
    return [loop]
  if not (isinstance(loop.start, (Var, Const)) and isinstance(loop.stop, (Var, Const))):
    return [loop]

  mut_vars, written_bufs, has_opaque_call = _collect_loop_mutations(loop.body)
  variant_vars = mut_vars | {loop.var.uid}

  uncond_loads = _collect_loop_uncond_loads(loop.body)
  uncond_size_indices: set[tuple[tuple, tuple]] = set()
  for b_uid, idx_k in uncond_loads:
    cnt_k = alloc_counts.get(b_uid)
    if cnt_k is not None:
      uncond_size_indices.add((cnt_k, idx_k))

  hoisted_map: dict[tuple, Var] = {}
  hoisted_stmts: list[Assign] = []
  state = [False]

  _walk_and_hoist_loop(
    loop.body,
    conditional=False,
    variant_vars=variant_vars,
    written_bufs=written_bufs,
    has_opaque_call=has_opaque_call,
    local_allocs=local_allocs,
    disjoint_params=disjoint_params,
    alloc_counts=alloc_counts,
    uncond_loads=uncond_loads,
    uncond_size_indices=uncond_size_indices,
    hoisted_map=hoisted_map,
    hoisted_stmts=hoisted_stmts,
    state=state,
  )

  if not hoisted_stmts:
    return [loop]
  if state[0]:
    # Guard hoisted loads with start < stop so zero-trip loops perform zero loads.
    return [If(cmp("lt", loop.start, loop.stop), [*hoisted_stmts, loop], [])]
  return [*hoisted_stmts, loop]


def _collect_mutable_vars(stmts: list, seen_defs: set[int], mutable: set[int], *, in_loop: bool = False) -> None:
  """Identify any variable assigned more than once or assigned inside a loop."""
  for s in stmts:
    if isinstance(s, Assign):
      if in_loop or s.var.uid in seen_defs:
        mutable.add(s.var.uid)
      seen_defs.add(s.var.uid)
    elif isinstance(s, ForRange):
      mutable.add(s.var.uid)
      _collect_mutable_vars(s.body, seen_defs, mutable, in_loop=True)
    elif isinstance(s, While):
      _collect_mutable_vars(s.body, seen_defs, mutable, in_loop=True)
    elif isinstance(s, If):
      _collect_mutable_vars(s.then, seen_defs, mutable, in_loop=in_loop)
      _collect_mutable_vars(s.orelse, seen_defs, mutable, in_loop=in_loop)
    elif isinstance(s, ParLoop):
      mutable.update((s.chunk.uid, s.start.uid, s.stop.uid))
      _collect_mutable_vars(s.body, seen_defs, mutable, in_loop=True)
    elif isinstance(s, ir.IndexMap):
      mutable.update(v.uid for v in s.index)
      _collect_mutable_vars(s.body, seen_defs, mutable, in_loop=True)
    elif isinstance(s, ir.IndexReduce):
      mutable.update(v.uid for v in s.index)
      _collect_mutable_vars(s.body, seen_defs, mutable, in_loop=True)


def _hoist_block(
  stmts: list,
  local_allocs: set[int],
  disjoint_params: set[int],
  alloc_counts: dict[int, tuple],
  mutable_vars: set[int],
  *,
  is_gpu: bool = False,
  skip_top_for_range: bool = False,
) -> list:
  out: list = []
  for s in stmts:
    if isinstance(s, Alloc):
      local_allocs.add(s.var.uid)
      if not s.stack and not (_expr_var_uids(s.count) & mutable_vars):
        alloc_counts[s.var.uid] = _ekey(s.count)
      out.append(s)
    elif isinstance(s, ForRange):
      if skip_top_for_range:
        # Preserve GPU grid-stride outer ForRange shape; still hoist inside nested loops.
        s.body[:] = _hoist_block(
          s.body,
          local_allocs,
          disjoint_params,
          alloc_counts,
          mutable_vars,
          is_gpu=is_gpu,
          skip_top_for_range=False,
        )
        out.append(s)
      else:
        out.extend(_hoist_for_range(s, local_allocs, disjoint_params, alloc_counts, mutable_vars, is_gpu=is_gpu))
    elif isinstance(s, If):
      s.then[:] = _hoist_block(s.then, local_allocs, disjoint_params, alloc_counts, mutable_vars, is_gpu=is_gpu)
      s.orelse[:] = _hoist_block(s.orelse, local_allocs, disjoint_params, alloc_counts, mutable_vars, is_gpu=is_gpu)
      out.append(s)
    elif isinstance(s, While):
      s.body[:] = _hoist_block(
        s.body,
        local_allocs,
        disjoint_params,
        alloc_counts,
        mutable_vars,
        is_gpu=is_gpu,
        skip_top_for_range=skip_top_for_range,
      )
      out.append(s)
    elif isinstance(s, ParLoop):
      if (
        s.shared_tile is None
        and s.monoidal_tile is None
        and s.warp_reduce is None
        and s.column_reduce is None
        and s.block_resident is None
        and s.chained_scan is None
        and s.block_reduce is None
        and s.block_filter is None
        and s.block_scatter is None
      ):
        # On GPU, preserve outer grid-stride map ForRange shape so match_grid_stride_map still fires.
        keep_outer = is_gpu and s.kind == "map"
        s.body[:] = _hoist_block(
          s.body,
          local_allocs,
          disjoint_params,
          alloc_counts,
          mutable_vars,
          is_gpu=is_gpu,
          skip_top_for_range=keep_outer,
        )
      out.append(s)
    else:
      out.append(s)
  return out


def hoist_for_range_invariants(fn: ir.Function, target=None) -> None:
  """Hoist loop-invariant float computations and safe read-only loads out of ``ForRange`` loops."""
  is_gpu = bool(target is not None and getattr(target, "is_gpu", False))
  seen_defs: set[int] = set()
  mutable_vars: set[int] = set()
  _collect_mutable_vars(fn.body, seen_defs, mutable_vars)
  local_allocs: set[int] = set()
  disjoint_params: set[int] = set()
  alloc_counts: dict[int, tuple] = {}
  for p in fn.params:
    if isinstance(p, ArrayParam):
      if p.disjoint:
        disjoint_params.add(p.buf.uid)
      if p.shape and p.strides is None and len(p.shape) == 1:
        if not (_expr_var_uids(p.shape[0]) & mutable_vars):
          alloc_counts[p.buf.uid] = _ekey(p.shape[0])
  fn.body[:] = _hoist_block(fn.body, local_allocs, disjoint_params, alloc_counts, mutable_vars, is_gpu=is_gpu)
  for sub in fn.subfunctions:
    hoist_for_range_invariants(sub, target=target)
