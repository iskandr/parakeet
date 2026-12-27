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

import struct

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
from .analysis import BufferInfo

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


def _ekey(e: Expr, memo: dict[int, tuple[Expr, tuple]] | None = None, *, fast_math: bool = False) -> tuple:
  if memo is not None:
    hit = memo.get(id(e))
    if hit is not None and hit[0] is e:
      return hit[1]
  if isinstance(e, Var):
    res: tuple = ("v", e.uid)
  elif isinstance(e, Const):
    if e.type.is_float:
      # IEEE-754 bit pattern distinguishes +0.0 vs -0.0 and preserves exact float width/type.
      res = ("cf", e.type.kind, e.type.bits, struct.pack("!d", float(e.value)))
    else:
      res = ("c", e.type.kind, e.type.bits, type(e.value), e.value)
  elif isinstance(e, Cast):
    res = ("cast", e.type.kind, e.type.bits, _ekey(e.arg, memo, fast_math=fast_math))
  elif isinstance(e, Load):
    res = ("l", e.buf.uid, _ekey(e.index, memo, fast_math=fast_math))
  elif isinstance(e, Prim):
    is_flt = e.type.is_float or any(isinstance(a.type, ScalarType) and a.type.is_float for a in e.args)
    can_commute = len(e.args) == 2 and (
      (not is_flt and e.op in ("add", "mul", "min", "max", "eq", "ne", "bitand", "bitor", "bitxor"))
      or (is_flt and e.op in ("eq", "ne"))
      or (fast_math and is_flt and e.op in ("add", "mul"))
    )
    if can_commute:
      k0 = _ekey(e.args[0], memo, fast_math=fast_math)
      k1 = _ekey(e.args[1], memo, fast_math=fast_math)
      res = ("p", e.op, e.type.name, k0, k1) if k0 <= k1 else ("p", e.op, e.type.name, k1, k0)
    else:
      res = ("p", e.op, e.type.name, tuple(_ekey(a, memo, fast_math=fast_math) for a in e.args))
  else:
    res = ("o", id(e))
  if memo is not None:
    memo[id(e)] = (e, res)
  return res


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


def _collect_uncond_loads(e: Expr, out: set[tuple[int, tuple]], *, fast_math: bool = False) -> None:
  """Collect ``(buf_uid, ekey(index))`` for loads guaranteed to execute unconditionally when ``e`` evaluates."""
  if isinstance(e, Load):
    _collect_uncond_loads(e.index, out, fast_math=fast_math)
    out.add((e.buf.uid, _ekey(e.index, fast_math=fast_math)))
  elif isinstance(e, Cast):
    _collect_uncond_loads(e.arg, out, fast_math=fast_math)
  elif isinstance(e, Prim):
    if e.op == "select" and len(e.args) == 3:
      _collect_uncond_loads(e.args[0], out, fast_math=fast_math)
    elif e.op in ("and", "or") and len(e.args) == 2:
      _collect_uncond_loads(e.args[0], out, fast_math=fast_math)
    else:
      for a in e.args:
        _collect_uncond_loads(a, out, fast_math=fast_math)


def _collect_loop_uncond_loads(body: list, *, fast_math: bool = False) -> set[tuple[int, tuple]]:
  """Collect loads that execute unconditionally on iteration 0 before any ``Check``/``If``/branch."""
  out: set[tuple[int, tuple]] = set()
  for s in body:
    if isinstance(s, Assign):
      _collect_uncond_loads(s.value, out, fast_math=fast_math)
    elif isinstance(s, Store):
      _collect_uncond_loads(s.index, out, fast_math=fast_math)
      _collect_uncond_loads(s.value, out, fast_math=fast_math)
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
  binfo: BufferInfo,
) -> bool:
  if has_opaque_call:
    return False
  if not written_bufs:
    return True
  return not binfo.may_alias({buf_uid}, written_bufs, same_point=False)


def _is_load_inbounds_safe(
  load: Load,
  conditional: bool,
  uncond_loads: set[tuple[int, tuple]],
  uncond_size_indices: set[tuple[tuple, tuple]],
  alloc_counts: dict[int, tuple],
  *,
  fast_math: bool = False,
) -> bool:
  if not conditional:
    return True
  idx_k = _ekey(load.index, fast_math=fast_math)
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
  binfo: BufferInfo,
  alloc_counts: dict[int, tuple],
  uncond_loads: set[tuple[int, tuple]],
  uncond_size_indices: set[tuple[tuple, tuple]],
  *,
  conditional: bool,
  fast_math: bool = False,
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
      binfo,
      alloc_counts,
      uncond_loads,
      uncond_size_indices,
      conditional=conditional,
      fast_math=fast_math,
    )
    return ok, worth, has_ld
  if isinstance(e, Load):
    if e.buf.uid in variant_vars:
      return False, False, False
    if not _is_buf_readonly_disjoint(e.buf.uid, written_bufs, has_opaque_call, binfo):
      return False, False, False
    idx_ok, _, idx_ld = _is_hoistable_expr(
      e.index,
      variant_vars,
      written_bufs,
      has_opaque_call,
      binfo,
      alloc_counts,
      uncond_loads,
      uncond_size_indices,
      conditional=conditional,
      fast_math=fast_math,
    )
    if not idx_ok:
      return False, False, False
    if not _is_load_inbounds_safe(e, conditional, uncond_loads, uncond_size_indices, alloc_counts, fast_math=fast_math):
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
        binfo,
        alloc_counts,
        uncond_loads,
        uncond_size_indices,
        conditional=conditional or (e.op in ("select", "and", "or") and a is not e.args[0]),
        fast_math=fast_math,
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
  binfo: BufferInfo,
  alloc_counts: dict[int, tuple],
  uncond_loads: set[tuple[int, tuple]],
  uncond_size_indices: set[tuple[tuple, tuple]],
  hoisted_map: dict[tuple, Var],
  hoisted_stmts: list[Assign],
  state: list[bool],  # [any_hoisted_load]
  fast_math: bool = False,
) -> Expr:
  if isinstance(e, (Const, Var)):
    return e
  ok, worth, has_ld = _is_hoistable_expr(
    e,
    variant_vars,
    written_bufs,
    has_opaque_call,
    binfo,
    alloc_counts,
    uncond_loads,
    uncond_size_indices,
    conditional=conditional,
    fast_math=fast_math,
  )
  if ok and worth and isinstance(e.type, ScalarType):
    e_sub = _rewrite_with_existing_hoisted(e, hoisted_map, fast_math=fast_math)
    k = _ekey(e, fast_math=fast_math)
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
      binfo=binfo,
      alloc_counts=alloc_counts,
      uncond_loads=uncond_loads,
      uncond_size_indices=uncond_size_indices,
      hoisted_map=hoisted_map,
      hoisted_stmts=hoisted_stmts,
      state=state,
      fast_math=fast_math,
    )
    return e if arg is e.arg else Cast(arg, e.type)
  if isinstance(e, Load):
    idx = _hoist_in_expr(
      e.index,
      conditional=conditional,
      variant_vars=variant_vars,
      written_bufs=written_bufs,
      has_opaque_call=has_opaque_call,
      binfo=binfo,
      alloc_counts=alloc_counts,
      uncond_loads=uncond_loads,
      uncond_size_indices=uncond_size_indices,
      hoisted_map=hoisted_map,
      hoisted_stmts=hoisted_stmts,
      state=state,
      fast_math=fast_math,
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
        binfo=binfo,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
        fast_math=fast_math,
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
        binfo=binfo,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
        fast_math=fast_math,
      )
      for a in e.args
    ]
    if any(na is not a for na, a in zip(new_args, e.args, strict=True)):
      return RtCall(e.name, tuple(new_args), e.type, e.pure)
    return e
  return e


def _rewrite_with_existing_hoisted(e: Expr, hoisted_map: dict[tuple, Var], *, fast_math: bool = False) -> Expr:
  k = _ekey(e, fast_math=fast_math)
  if k in hoisted_map:
    return hoisted_map[k]
  if isinstance(e, Cast):
    na = _rewrite_with_existing_hoisted(e.arg, hoisted_map, fast_math=fast_math)
    return e if na is e.arg else Cast(na, e.type)
  if isinstance(e, Load):
    ni = _rewrite_with_existing_hoisted(e.index, hoisted_map, fast_math=fast_math)
    return e if ni is e.index else Load(e.buf, ni)
  if isinstance(e, Prim):
    nas = tuple(_rewrite_with_existing_hoisted(a, hoisted_map, fast_math=fast_math) for a in e.args)
    return e if all(na is a for na, a in zip(nas, e.args, strict=True)) else Prim(e.op, nas, e.type)
  return e


def _walk_and_hoist_loop(
  stmts: list,
  *,
  conditional: bool,
  variant_vars: set[int],
  written_bufs: set[int],
  has_opaque_call: bool,
  binfo: BufferInfo,
  alloc_counts: dict[int, tuple],
  uncond_loads: set[tuple[int, tuple]],
  uncond_size_indices: set[tuple[tuple, tuple]],
  hoisted_map: dict[tuple, Var],
  hoisted_stmts: list[Assign],
  state: list[bool],
  fast_math: bool = False,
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
        binfo=binfo,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
        fast_math=fast_math,
      )
    elif isinstance(st, Store):
      st.index = _hoist_in_expr(
        st.index,
        conditional=cond_now,
        variant_vars=variant_vars,
        written_bufs=written_bufs,
        has_opaque_call=has_opaque_call,
        binfo=binfo,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
        fast_math=fast_math,
      )
      st.value = _hoist_in_expr(
        st.value,
        conditional=cond_now,
        variant_vars=variant_vars,
        written_bufs=written_bufs,
        has_opaque_call=has_opaque_call,
        binfo=binfo,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
        fast_math=fast_math,
      )
    elif isinstance(st, If):
      st.cond = _hoist_in_expr(
        st.cond,
        conditional=cond_now,
        variant_vars=variant_vars,
        written_bufs=written_bufs,
        has_opaque_call=has_opaque_call,
        binfo=binfo,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
        fast_math=fast_math,
      )
      _walk_and_hoist_loop(
        st.then,
        conditional=True,
        variant_vars=variant_vars,
        written_bufs=written_bufs,
        has_opaque_call=has_opaque_call,
        binfo=binfo,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
        fast_math=fast_math,
      )
      _walk_and_hoist_loop(
        st.orelse,
        conditional=True,
        variant_vars=variant_vars,
        written_bufs=written_bufs,
        has_opaque_call=has_opaque_call,
        binfo=binfo,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
        fast_math=fast_math,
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
        binfo=binfo,
        alloc_counts=alloc_counts,
        uncond_loads=uncond_loads,
        uncond_size_indices=uncond_size_indices,
        hoisted_map=hoisted_map,
        hoisted_stmts=hoisted_stmts,
        state=state,
        fast_math=fast_math,
      )
      cond_now = True


def _count_loop_var_defs(stmts: list) -> dict[int, int]:
  """Count total definitions of every variable anywhere inside ``stmts``."""
  counts: dict[int, int] = {}
  for s in ir.walk_stmts(stmts):
    for v in ir.stmt_defs(s):
      counts[v.uid] = counts.get(v.uid, 0) + 1
  return counts


def _hoist_prefix_invariants(
  loop: ForRange,
  variant_vars: set[int],
  written_bufs: set[int],
  has_opaque_call: bool,
  binfo: BufferInfo,
  alloc_counts: dict[int, tuple],
  *,
  fast_math: bool = False,
) -> tuple[list, set[int], bool]:
  """Hoist a leading prefix of loop-invariant ``Assign`` and ``Check`` statements
  out of ``loop.body``.

  Every hoisted statement precedes all side effects (stores / branches) in
  ``loop.body`` and executes unconditionally on iteration 0, so moving the
  prefix into an ``if start < stop:`` preheader preserves exact exception and
  memory-safety semantics while removing redundant per-iteration bounds checks
  and index loads from inner SIMD loops.
  """
  if not loop.body:
    return [], variant_vars, False
  def_counts = _count_loop_var_defs(loop.body)
  cur_variant = set(variant_vars)
  prefix: list = []
  has_check = False
  needs_guard = False
  # Track loads proved in-bounds by earlier hoisted statements in the prefix.
  seen_uncond: set[tuple[int, tuple]] = set()
  seen_size_indices: set[tuple[tuple, tuple]] = set()
  consumed = 0
  for st in loop.body:
    if isinstance(st, ir.Comment):
      prefix.append(st)
      consumed += 1
      continue
    if isinstance(st, Assign):
      if isinstance(st.var.type, BufType) or def_counts.get(st.var.uid, 0) != 1:
        break
      ok, st_worth, st_ld = _is_hoistable_expr(
        st.value,
        cur_variant,
        written_bufs,
        has_opaque_call,
        binfo,
        alloc_counts,
        seen_uncond,
        seen_size_indices,
        conditional=False,
        fast_math=fast_math,
      )
      if not ok:
        break
      prefix.append(st)
      consumed += 1
      cur_variant.discard(st.var.uid)
      if st_ld:
        needs_guard = True
        _collect_uncond_loads(st.value, seen_uncond, fast_math=fast_math)
        for b_uid, idx_k in seen_uncond:
          cnt_k = alloc_counts.get(b_uid)
          if cnt_k is not None:
            seen_size_indices.add((cnt_k, idx_k))
      continue
    if isinstance(st, Check):
      chk_ok = True
      chk_ld = False
      for e in (st.cond, *st.args):
        e_ok, _, e_ld = _is_hoistable_expr(
          e,
          cur_variant,
          written_bufs,
          has_opaque_call,
          binfo,
          alloc_counts,
          seen_uncond,
          seen_size_indices,
          conditional=False,
          fast_math=fast_math,
        )
        if not e_ok:
          chk_ok = False
          break
        chk_ld = chk_ld or e_ld
      if not chk_ok:
        break
      prefix.append(st)
      consumed += 1
      has_check = True
      needs_guard = True
      if chk_ld:
        for e in (st.cond, *st.args):
          _collect_uncond_loads(e, seen_uncond, fast_math=fast_math)
      continue
    break
  if not has_check or consumed == 0:
    return [], variant_vars, False
  del loop.body[:consumed]
  return prefix, cur_variant, needs_guard


def _hoist_for_range(
  loop: ForRange,
  binfo: BufferInfo,
  alloc_counts: dict[int, tuple],
  mutable_vars: set[int],
  *,
  is_gpu: bool = False,
  fast_math: bool = False,
) -> list:
  """Attempt to hoist loop-invariant subexpressions out of ``loop``.
  Returns a replacement statement list (either ``[loop]`` or guarded preheader + ``loop``)."""
  # First recurse into nested blocks inside loop.body
  loop.body[:] = _hoist_block(loop.body, binfo, alloc_counts, mutable_vars, is_gpu=is_gpu, fast_math=fast_math)

  if not (isinstance(loop.step, Const) and isinstance(loop.step.value, int) and loop.step.value > 0):
    return [loop]
  if not (isinstance(loop.start, (Var, Const)) and isinstance(loop.stop, (Var, Const))):
    return [loop]

  mut_vars, written_bufs, has_opaque_call = _collect_loop_mutations(loop.body)
  variant_vars = mut_vars | {loop.var.uid}

  prefix_stmts, variant_vars, prefix_needs_guard = _hoist_prefix_invariants(
    loop,
    variant_vars,
    written_bufs,
    has_opaque_call,
    binfo,
    alloc_counts,
    fast_math=fast_math,
  )

  uncond_loads = _collect_loop_uncond_loads(loop.body, fast_math=fast_math)
  uncond_size_indices: set[tuple[tuple, tuple]] = set()
  for b_uid, idx_k in uncond_loads:
    cnt_k = alloc_counts.get(b_uid)
    if cnt_k is not None:
      uncond_size_indices.add((cnt_k, idx_k))

  hoisted_map: dict[tuple, Var] = {}
  hoisted_stmts: list[Assign] = []
  state = [prefix_needs_guard]

  _walk_and_hoist_loop(
    loop.body,
    conditional=False,
    variant_vars=variant_vars,
    written_bufs=written_bufs,
    has_opaque_call=has_opaque_call,
    binfo=binfo,
    alloc_counts=alloc_counts,
    uncond_loads=uncond_loads,
    uncond_size_indices=uncond_size_indices,
    hoisted_map=hoisted_map,
    hoisted_stmts=hoisted_stmts,
    state=state,
    fast_math=fast_math,
  )

  all_hoisted = [*prefix_stmts, *hoisted_stmts]
  if not all_hoisted:
    return [loop]
  if state[0]:
    # Guard hoisted loads/checks with start < stop so zero-trip loops perform zero loads/checks.
    return [If(cmp("lt", loop.start, loop.stop), [*all_hoisted, loop], [])]
  return [*all_hoisted, loop]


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
  binfo: BufferInfo,
  alloc_counts: dict[int, tuple],
  mutable_vars: set[int],
  *,
  is_gpu: bool = False,
  skip_top_for_range: bool = False,
  fast_math: bool = False,
) -> list:
  out: list = []
  for s in stmts:
    if isinstance(s, Alloc):
      if (
        not s.stack
        and not (_expr_var_uids(s.count) & mutable_vars)
        and binfo.roots_of(s.var.uid) == frozenset({s.var.uid})
      ):
        alloc_counts[s.var.uid] = _ekey(s.count, fast_math=fast_math)
      out.append(s)
    elif isinstance(s, ForRange):
      if skip_top_for_range:
        # Preserve GPU grid-stride outer ForRange shape; still hoist inside nested loops.
        s.body[:] = _hoist_block(
          s.body,
          binfo,
          alloc_counts,
          mutable_vars,
          is_gpu=is_gpu,
          skip_top_for_range=False,
          fast_math=fast_math,
        )
        out.append(s)
      else:
        out.extend(_hoist_for_range(s, binfo, alloc_counts, mutable_vars, is_gpu=is_gpu, fast_math=fast_math))
    elif isinstance(s, If):
      s.then[:] = _hoist_block(s.then, binfo, alloc_counts, mutable_vars, is_gpu=is_gpu, fast_math=fast_math)
      s.orelse[:] = _hoist_block(s.orelse, binfo, alloc_counts, mutable_vars, is_gpu=is_gpu, fast_math=fast_math)
      out.append(s)
    elif isinstance(s, While):
      s.body[:] = _hoist_block(
        s.body,
        binfo,
        alloc_counts,
        mutable_vars,
        is_gpu=is_gpu,
        skip_top_for_range=skip_top_for_range,
        fast_math=fast_math,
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
          binfo,
          alloc_counts,
          mutable_vars,
          is_gpu=is_gpu,
          skip_top_for_range=keep_outer,
          fast_math=fast_math,
        )
      out.append(s)
    else:
      out.append(s)
  return out


def _expr_is_pure_cse(e: Expr) -> bool:
  for x in ir.walk_expr(e):
    if isinstance(x, RtCall):
      return False
    if (
      isinstance(x, Cast)
      and isinstance(x.arg.type, ScalarType)
      and x.arg.type.is_float
      and isinstance(x.type, ScalarType)
      and x.type.is_int
    ):
      return False
    if isinstance(x, Prim) and x.op in ("floordiv", "mod"):
      return False
  return True


_CSE_FLOAT_OPS = _EXPENSIVE_FLOAT_OPS - frozenset({"div"})


def _cse_expensive_in_expr(
  e: Expr,
  avail: dict[tuple, tuple[Var, set[int], bool]],
  *,
  conditional: bool,
  pre_stmts: list[Assign],
  seen_counts: dict[tuple, int],
  ekey_memo: dict[int, tuple[Expr, tuple]],
  fast_math: bool = False,
) -> Expr:
  if isinstance(e, (Const, Var)):
    return e
  if avail:
    k = _ekey(e, ekey_memo, fast_math=fast_math)
    hit = avail.get(k)
    if hit is not None:
      return hit[0]
  if isinstance(e, Cast):
    na = _cse_expensive_in_expr(
      e.arg,
      avail,
      conditional=conditional,
      pre_stmts=pre_stmts,
      seen_counts=seen_counts,
      ekey_memo=ekey_memo,
      fast_math=fast_math,
    )
    return e if na is e.arg else Cast(na, e.type)
  if isinstance(e, Load):
    ni = _cse_expensive_in_expr(
      e.index,
      avail,
      conditional=conditional,
      pre_stmts=pre_stmts,
      seen_counts=seen_counts,
      ekey_memo=ekey_memo,
      fast_math=fast_math,
    )
    return e if ni is e.index else Load(e.buf, ni)
  if isinstance(e, Prim):
    new_args = []
    changed = False
    for idx_a, a in enumerate(e.args):
      child_cond = conditional or (e.op in ("select", "and", "or") and idx_a > 0)
      na = _cse_expensive_in_expr(
        a,
        avail,
        conditional=child_cond,
        pre_stmts=pre_stmts,
        seen_counts=seen_counts,
        ekey_memo=ekey_memo,
        fast_math=fast_math,
      )
      new_args.append(na)
      if na is not a:
        changed = True
    cur = Prim(e.op, tuple(new_args), e.type) if changed else e
    is_cand = not conditional and isinstance(cur.type, ScalarType) and cur.type.is_float and cur.op in _CSE_FLOAT_OPS
    if avail or is_cand:
      ck = _ekey(cur, ekey_memo, fast_math=fast_math)
      hit2 = avail.get(ck)
      if hit2 is not None:
        return hit2[0]
      if is_cand and seen_counts.get(ck, 0) >= 2 and _expr_is_pure_cse(cur):
        v = Var("cse", cur.type)
        pre_stmts.append(Assign(v, cur))
        has_ld = any(isinstance(x, Load) for x in ir.walk_expr(cur))
        avail[ck] = (v, _expr_var_uids(cur), has_ld)
        return v
    return cur
  return e


def _count_expensive_subexprs(
  e: Expr,
  counts: dict[tuple, int],
  *,
  conditional: bool,
  ekey_memo: dict[int, tuple[Expr, tuple]],
  fast_math: bool = False,
) -> None:
  if isinstance(e, Prim):
    if not conditional and isinstance(e.type, ScalarType) and e.type.is_float and e.op in _CSE_FLOAT_OPS:
      k = _ekey(e, ekey_memo, fast_math=fast_math)
      counts[k] = counts.get(k, 0) + 1
    for idx_a, a in enumerate(e.args):
      child_cond = conditional or (e.op in ("select", "and", "or") and idx_a > 0)
      _count_expensive_subexprs(a, counts, conditional=child_cond, ekey_memo=ekey_memo, fast_math=fast_math)
  elif isinstance(e, Cast):
    _count_expensive_subexprs(e.arg, counts, conditional=conditional, ekey_memo=ekey_memo, fast_math=fast_math)
  elif isinstance(e, Load):
    _count_expensive_subexprs(e.index, counts, conditional=conditional, ekey_memo=ekey_memo, fast_math=fast_math)


def _cse_straight_line_block(stmts: list, *, fast_math: bool = False) -> list:
  """Local straight-line CSE for expensive floating-point ops (``sqrt``, ``exp``,
  ``log``, ``div``, ...) within each basic block."""
  out: list = []
  # key -> (var, used_var_uids, has_load)
  avail: dict[tuple, tuple[Var, set[int], bool]] = {}

  def _invalidate_var(uid: int) -> None:
    if not avail:
      return
    dead = [k for k, (v, uids, _) in avail.items() if v.uid == uid or uid in uids]
    for k in dead:
      del avail[k]

  def _invalidate_loads() -> None:
    if not avail:
      return
    dead = [k for k, (_, _, has_ld) in avail.items() if has_ld]
    for k in dead:
      del avail[k]

  for s in stmts:
    if isinstance(s, Assign):
      ekey_memo: dict[int, tuple[Expr, tuple]] = {}
      counts: dict[tuple, int] = {}
      _count_expensive_subexprs(s.value, counts, conditional=False, ekey_memo=ekey_memo, fast_math=fast_math)
      has_dup = any(c >= 2 for c in counts.values())
      pre: list[Assign] = []
      if avail or has_dup:
        new_val = _cse_expensive_in_expr(
          s.value, avail, conditional=False, pre_stmts=pre, seen_counts=counts, ekey_memo=ekey_memo, fast_math=fast_math
        )
      else:
        new_val = s.value
      ns = s if new_val is s.value else Assign(s.var, new_val)
      out.extend(pre)
      out.append(ns)
      _invalidate_var(ns.var.uid)
      if (
        isinstance(ns.var.type, ScalarType)
        and ns.var.type.is_float
        and isinstance(ns.value, Prim)
        and ns.value.op in _CSE_FLOAT_OPS
        and _expr_is_pure_cse(ns.value)
        and ns.var.uid not in _expr_var_uids(ns.value)
      ):
        has_ld = any(isinstance(x, Load) for x in ir.walk_expr(ns.value))
        avail[_ekey(ns.value, ekey_memo, fast_math=fast_math)] = (ns.var, _expr_var_uids(ns.value), has_ld)
    elif isinstance(s, Store):
      ekey_memo = {}
      counts = {}
      _count_expensive_subexprs(s.value, counts, conditional=False, ekey_memo=ekey_memo, fast_math=fast_math)
      has_dup = any(c >= 2 for c in counts.values())
      pre = []
      if avail or has_dup:
        new_val = _cse_expensive_in_expr(
          s.value, avail, conditional=False, pre_stmts=pre, seen_counts=counts, ekey_memo=ekey_memo, fast_math=fast_math
        )
      else:
        new_val = s.value
      ns = s if new_val is s.value else Store(s.buf, s.index, new_val, s.atomic, s.atomic_fold)
      out.extend(pre)
      out.append(ns)
      _invalidate_loads()
    elif isinstance(s, If):
      s.then[:] = _cse_straight_line_block(s.then, fast_math=fast_math)
      s.orelse[:] = _cse_straight_line_block(s.orelse, fast_math=fast_math)
      out.append(s)
      avail.clear()
    elif isinstance(s, (ForRange, While)):
      s.body[:] = _cse_straight_line_block(s.body, fast_math=fast_math)
      out.append(s)
      avail.clear()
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
        s.body[:] = _cse_straight_line_block(s.body, fast_math=fast_math)
      out.append(s)
      avail.clear()
    elif isinstance(s, ir.Comment):
      out.append(s)
    else:
      out.append(s)
      avail.clear()
  return out


def hoist_for_range_invariants(fn: ir.Function, target=None, *, fast_math: bool = False) -> None:
  """Hoist loop-invariant float computations, safe read-only loads, and leading
  invariant Assign/Check prefixes out of ``ForRange`` loops, plus straight-line
  CSE for duplicate expensive floating-point operations."""
  is_gpu = bool(target is not None and getattr(target, "is_gpu", False))
  binfo = BufferInfo.analyze(fn)
  seen_defs: set[int] = set()
  mutable_vars: set[int] = set()
  _collect_mutable_vars(fn.body, seen_defs, mutable_vars)
  alloc_counts: dict[int, tuple] = {}
  for p in fn.params:
    if isinstance(p, ArrayParam):
      if p.shape and p.strides is None and len(p.shape) == 1:
        if not (_expr_var_uids(p.shape[0]) & mutable_vars) and binfo.roots_of(p.buf.uid) == frozenset({p.buf.uid}):
          alloc_counts[p.buf.uid] = _ekey(p.shape[0], fast_math=fast_math)
  fn.body[:] = _hoist_block(fn.body, binfo, alloc_counts, mutable_vars, is_gpu=is_gpu, fast_math=fast_math)
  fn.body[:] = _cse_straight_line_block(fn.body, fast_math=fast_math)
  for sub in fn.subfunctions:
    hoist_for_range_invariants(sub, target=target, fast_math=fast_math)
