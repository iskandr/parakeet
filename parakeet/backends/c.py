"""The host backend: turn IR into a C module, compile it and load it.

Every other backend builds on this one - GPU backends run the host program
here and divert eligible parallel loops to a device.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import re
import threading
from dataclasses import dataclass, field

from ..config import config
from ..ndtypes import Bool, BufType, ScalarType
from ..syntax import ir
from ..syntax.clone import subst_expr
from . import toolchain
from .cfamily import CFamilyEmitter, defined_vars, owned_vars
from .runtime_c import HEADER_SLOTS, PRELUDE

_LINALG_RTCALLS = frozenset({"svd_tall_f32", "svd_tall_f64", "eigh_jacobi_f32", "eigh_jacobi_f64"})


@dataclass
class KernelInfo:
  """Layout of the context struct handed to a device for one parallel loop."""

  index: int
  loop: ir.ParLoop
  free: list[ir.Var]
  fields: list[tuple[str, str, object]] = field(default_factory=list)  # (name, kind, type)
  device: object = None  # backend-specific compiled kernel


def _mul_factor_uids(expr: ir.Expr, defs: dict[int, ir.Expr], depth: int = 0) -> set[int]:
  """Collect variable UIDs appearing as multiplicative factors of ``expr``."""
  if depth > 8:
    return set()
  if isinstance(expr, ir.Var):
    out = {expr.uid}
    rhs = defs.get(expr.uid)
    if rhs is not None:
      out |= _mul_factor_uids(rhs, defs, depth + 1)
    return out
  if isinstance(expr, ir.Prim) and expr.op == "mul" and len(expr.args) == 2:
    return _mul_factor_uids(expr.args[0], defs, depth + 1) | _mul_factor_uids(expr.args[1], defs, depth + 1)
  return set()


def _is_small_par_fallback_if(
  s: ir.If,
  loop_info: dict[int, tuple[bool, bool, ir.Expr | None]],
  defs: dict[int, ir.Expr],
) -> bool:
  """Return True if ``s`` is a compiler-generated runtime parallel-threshold
  dispatch ``if (total >= C) { ParLoop(...); ... } else { small serial fallback }``
  where ``C <= 4096``, ``orelse`` has no ``While``, and every ``ForRange`` in
  ``orelse`` is bounded by a multiplicative factor of ``total`` or a constant
  ``<= C``."""
  if not (
    isinstance(s.cond, ir.Prim)
    and s.cond.op in ("ge", "gt")
    and len(s.cond.args) == 2
    and isinstance(s.cond.args[1], ir.Const)
    and isinstance(s.cond.args[1].value, int)
    and s.cond.args[1].value <= 4096
  ):
    return False
  limit = int(s.cond.args[1].value)
  if not any(isinstance(t, ir.ParLoop) for t in s.then):
    return False
  if _entry_has_cpu_loops(s.then, loop_info, defs):
    return False
  bound_uids = _mul_factor_uids(s.cond.args[0], defs)
  for u in ir.walk_stmts(s.orelse):
    if isinstance(u, ir.While):
      return False
    if isinstance(u, ir.ForRange):
      if isinstance(u.stop, ir.Var) and u.stop.uid in bound_uids:
        continue
      if isinstance(u.stop, ir.Const) and isinstance(u.stop.value, int) and u.stop.value <= limit:
        continue
      return False
  return True


def _entry_has_cpu_loops(
  stmts: list[ir.Stmt],
  loop_info: dict[int, tuple[bool, bool, ir.Expr | None]],
  defs: dict[int, ir.Expr] | None = None,
) -> bool:
  """Return True if ``stmts`` contains a direct CPU loop in ``parakeet_entry`` (ignoring
  ``ParLoop`` bodies, which emit as separate static functions, 1-D chunk-combine
  loops over ``nchunks``, and small-N serial fallbacks of parallel-threshold
  dispatches)."""
  if defs is None:
    counts: dict[int, int] = {}
    cand: dict[int, ir.Expr] = {}
    for st in ir.walk_stmts(stmts):
      for v in ir.stmt_defs(st):
        counts[v.uid] = counts.get(v.uid, 0) + 1
      if isinstance(st, ir.Assign):
        cand[st.var.uid] = st.value
    defs = {uid: rhs for uid, rhs in cand.items() if counts.get(uid, 0) == 1}
  for s in stmts:
    if isinstance(s, ir.ParLoop):
      continue
    if isinstance(s, ir.While):
      return True
    if isinstance(s, ir.ForRange):
      if isinstance(s.stop, ir.Var) and s.stop.uid in loop_info and not _entry_has_cpu_loops(s.body, loop_info, defs):
        continue
      return True
    if isinstance(s, ir.If) and _is_small_par_fallback_if(s, loop_info, defs):
      continue
    for blk in ir.sub_blocks(s):
      if _entry_has_cpu_loops(blk, loop_info, defs):
        return True
  return False


_EXT_BUF_SENTINEL = -1


def _compute_fresh_bufs(fn: ir.Function) -> frozenset[int]:
  """Return UIDs of ``Alloc``-defined buffers that never participate in a buffer-to-buffer
  ``Assign`` or ``CallSub`` output (thus statically disjoint from every other buffer)."""
  alloc_uids: set[int] = set()
  aliased_bufs: set[int] = set()
  for blk in (fn.body, *(sub.body for sub in fn.subfunctions)):
    for t in ir.walk_stmts(blk):
      if isinstance(t, ir.Alloc):
        alloc_uids.add(t.var.uid)
      elif isinstance(t, ir.Assign) and isinstance(t.var.type, BufType):
        aliased_bufs.add(t.var.uid)
        for ex in ir.walk_expr(t.value):
          if isinstance(ex, ir.Var) and isinstance(ex.type, BufType):
            aliased_bufs.add(ex.uid)
      elif isinstance(t, ir.CallSub):
        for o in t.outs:
          if isinstance(o.type, BufType):
            aliased_bufs.add(o.uid)
  return frozenset(alloc_uids - aliased_bufs)


def _analyze_parloop_distinct_bufs(
  fn: ir.Function, fresh_bufs: frozenset[int]
) -> tuple[dict[int, frozenset[tuple[int, int]]], frozenset[int]]:
  """Fast O(N) forward dataflow analysis for non-fresh buffer variables only.

  Fresh ``Alloc`` buffers (``fresh_bufs``) are already statically disjoint from every
  other buffer in O(1) without quadratic pair tracking. Only the small set of buffers
  that participate in ``Assign(BufType)`` (e.g. Jacobi ping-pong swaps) are tracked as
  pairs, with all external parameter buffers collapsed to ``_EXT_BUF_SENTINEL = -1``.
  """
  result: dict[int, frozenset[tuple[int, int]]] = {}
  all_tracked_aliased: set[int] = set()

  def _pair(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)

  def _analyze_fn(params, body: list[ir.Stmt]) -> None:
    aliased: set[int] = set()
    for st in ir.walk_stmts(body):
      if isinstance(st, ir.Assign) and isinstance(st.var.type, BufType):
        aliased.add(st.var.uid)
        if isinstance(st.value, ir.Var) and isinstance(st.value.type, BufType):
          aliased.add(st.value.uid)
      elif isinstance(st, ir.CallSub):
        for o in st.outs:
          if isinstance(o.type, BufType):
            aliased.add(o.uid)
    aliased -= fresh_bufs
    # Fast path: functions with no buffer-to-buffer assignments need zero pair tracking,
    # and functions with huge numbers of aliased buffers stay O(1) by relying on fresh_bufs.
    if not aliased or len(aliased) > 48:
      return
    all_tracked_aliased.update(aliased)
    tracked = aliased | {_EXT_BUF_SENTINEL}

    def _drop(d: set[tuple[int, int]], uid: int) -> set[tuple[int, int]]:
      return {p for p in d if uid not in p}

    def _run(
      stmts: list[ir.Stmt],
      dist: set[tuple[int, int]],
      *,
      record: bool,
      breaks: list[set[tuple[int, int]]] | None,
      conts: list[set[tuple[int, int]]] | None,
    ) -> set[tuple[int, int]] | None:
      cur: set[tuple[int, int]] | None = dist
      for st in stmts:
        if cur is None:
          break
        if isinstance(st, ir.Alloc):
          uid = st.var.uid
          if uid in aliased:
            cur = set(cur)
            for other in tracked:
              if other != uid:
                cur.add(_pair(uid, other))
        elif isinstance(st, ir.Assign) and isinstance(st.var.type, BufType):
          uid = st.var.uid
          if uid in aliased:
            if isinstance(st.value, ir.Var):
              raw_src = st.value.uid
              if raw_src != uid:
                nxt = _drop(cur, uid)
                if raw_src in fresh_bufs:
                  # Copying a fresh_buf cannot happen since RHS vars are in aliased,
                  # but handle soundly just in case.
                  for other in tracked:
                    if other != uid:
                      nxt.add(_pair(uid, other))
                else:
                  src = raw_src if raw_src in aliased else _EXT_BUF_SENTINEL
                  for other in tracked:
                    if other != uid and other != src and _pair(src, other) in cur:
                      nxt.add(_pair(uid, other))
                cur = nxt
            else:
              cur = _drop(cur, uid)
        elif isinstance(st, ir.CallSub):
          for o in st.outs:
            if isinstance(o.type, BufType) and o.uid in aliased:
              cur = _drop(cur, o.uid)
        elif isinstance(st, ir.Break):
          if breaks is not None:
            breaks.append(cur)
          cur = None
        elif isinstance(st, ir.Continue):
          if conts is not None:
            conts.append(cur)
          cur = None
        elif isinstance(st, ir.If):
          dt = _run(st.then, set(cur), record=record, breaks=breaks, conts=conts)
          de = _run(st.orelse, set(cur), record=record, breaks=breaks, conts=conts)
          if dt is None and de is None:
            cur = None
          elif dt is None:
            cur = de
          elif de is None:
            cur = dt
          else:
            cur = dt & de
        elif isinstance(st, (ir.ForRange, ir.While)):
          inv = set(cur)
          while True:
            l_breaks: list[set[tuple[int, int]]] = []
            l_conts: list[set[tuple[int, int]]] = []
            end_d = _run(st.body, set(inv), record=False, breaks=l_breaks, conts=l_conts)
            next_inv = set(inv)
            if end_d is not None:
              next_inv &= end_d
            for cs in l_conts:
              next_inv &= cs
            if next_inv == inv:
              break
            inv = next_inv
          final_breaks: list[set[tuple[int, int]]] = []
          final_conts: list[set[tuple[int, int]]] = []
          _run(st.body, set(inv), record=record, breaks=final_breaks, conts=final_conts)
          out_d = set(inv)
          for bs in final_breaks:
            out_d &= bs
          cur = out_d
        elif isinstance(st, ir.ParLoop):
          if record:
            pid = id(st)
            prev = result.get(pid)
            result[pid] = frozenset(cur) if prev is None else (prev & frozenset(cur))
          _run(st.body, set(cur), record=record, breaks=None, conts=None)
      return cur

    _run(body, set(), record=True, breaks=None, conts=None)

  _analyze_fn(fn.params, fn.body)
  for sub in fn.subfunctions:
    _analyze_fn(sub.params, sub.body)
  return result, frozenset(all_tracked_aliased)


_CPU_PRELUDE_IDENTIFIERS = frozenset(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", PRELUDE))
_CPU_UID_TOKEN_RE = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*_\d+(?:_d)?\b")


def _canonicalize_cpu_worker(k: int, context: str, signature: str, definition: str) -> tuple[str, str]:
  """Alpha-canonicalize a CPU ``ParLoop`` worker so structurally identical kernels
  across depths, shapes, or specializations share one content-addressed ``.o`` file."""
  raw = f'{context}\n__attribute__((visibility("hidden"))) {signature} {definition}'
  raw = re.sub(rf"\bparakeet_ctx_{k}\b", "parakeet_wctx", raw)
  raw = re.sub(rf"\bparakeet_body_{k}\b", "PARAKEET_WORKER_SYM", raw)
  raw = re.sub(r"\bparakeet_fail_\d+\b", "parakeet_wfail", raw)
  mapping: dict[str, str] = {}

  def _repl(m: re.Match[str]) -> str:
    tok = m.group(0)
    if tok.startswith(("parakeet_", "PARAKEET_")) or tok in _CPU_PRELUDE_IDENTIFIERS:
      return tok
    out = mapping.get(tok)
    if out is None:
      out = f"w{len(mapping)}"
      mapping[tok] = out
    return out

  canon = _CPU_UID_TOKEN_RE.sub(_repl, raw)
  digest = hashlib.sha256(canon.encode()).hexdigest()[:16]
  sym = f"parakeet_w_{digest}"
  return sym, canon.replace("PARAKEET_WORKER_SYM", sym)


class HostEmitter(CFamilyEmitter):
  def __init__(self, fn: ir.Function, device=None):
    super().__init__()
    self.fn = fn
    self.device = device
    self.fresh_bufs = _compute_fresh_bufs(fn)
    self._parloop_distinct, self._tracked_aliased_bufs = _analyze_parloop_distinct_bufs(fn, self.fresh_bufs)
    if device is not None:
      device.fresh_bufs = self.fresh_bufs
      device.parloop_distinct = self._parloop_distinct
      device.tracked_aliased_bufs = self._tracked_aliased_bufs
    self.functions: list[str] = []
    self.sub_decls: list[str] = []
    self.sub_functions: list[str] = []
    self.uses_gemm = False
    self.uses_linalg = False
    self.entry_bytes = 0
    self.worker_parts: list[tuple[int, str, str, str]] = []
    self.lazy_fallbacks: dict[int, tuple[ir.ParLoop, list[ir.Var], set[int], str, bool]] = {}
    self._emitted_cpu_bodies: set[int] = set()
    self._has_nested_parloop = False
    self.build_units: tuple[str, str] | None = None
    self.entry_unit: str | None = None
    self.worker_specs: list[tuple[str, str]] | None = None
    self.entry_opt_level: int | None = None
    self.has_host_loops: bool = False
    self.kernels: list[KernelInfo] = []
    self.bodies: dict[tuple, int] = {}  # structural IR key of an outlined loop body -> the kernel that owns it
    self.device_bodies: dict[tuple, int] = {}  # structural IR key (ignoring CPU restrict) -> GPU kernel owner
    self.nesting = 0  # > 0 while printing the body of an outlined loop
    self._host_sync_suppressed = False
    self.loop_info: dict[int, tuple[bool, bool, ir.Expr | None]] = {}
    self.n_labels = 0
    self.label_used = False
    self.stack_bufs: dict[int, int] = {
      t.var.uid: int(t.count.value)
      for blk in (fn.body, *(sub.body for sub in fn.subfunctions))
      for t in ir.walk_stmts(blk)
      if isinstance(t, ir.Alloc) and t.stack and isinstance(t.count, ir.Const)
    }
    self.dev_only_bufs: dict[int, int] = {}
    self.dev_heap_bufs: dict[int, int] = {}
    self.dev_out_bufs: set[int] = set()
    self.host_param_indices: set[int] = set()
    self._sub_dev_slots: list[dict[int, int]] = []
    self._sub_dev_heap_slots: list[dict[int, int]] = []
    self._total_dev_slots: int = 0
    self._in_subfunction: bool = False
    self._need_data_ptr: set[int] | None = None
    self.graph_safe: bool = False
    self.has_argsort: bool = False
    self.ctrl_ia_slots: tuple[int, ...] = ()
    self.ctrl_fa_slots: tuple[int, ...] = ()
    self._simd_depth: int = 0
    self._simd_ind_vars: set[int] = set()
    self._simd_body_defs: set[int] = set()
    self._simd_red_accs: set[int] = set()
    self._bool_u8_mode: bool = False
    self._lane_var_exprs: dict[int, str] = {}
    self._var_read_counts: dict[int, int] = {}
    self._strip_counter: int = 0
    self._hoist_counter: int = 0
    self._hoisted_exprs: dict[int, str] = {}
    self._hoisted_scratch: dict[int, tuple[ir.Alloc, str]] = {}

  def expr(self, e: ir.Expr) -> str:
    if self._hoisted_exprs:
      h = self._hoisted_exprs.get(id(e))
      if h is not None:
        return h
    return super().expr(e)

  _SIMD_SELECT_MATH_OPS = frozenset({"exp", "log", "tanh"})

  def _is_pure_speculative_math_arg(self, e: ir.Expr) -> bool:
    """True iff ``e`` can be evaluated speculatively before a ternary ``select`` without
    risking OOB loads, runtime calls, division/shift traps, or float-to-int cast UB."""
    for x in ir.walk_expr(e):
      if isinstance(x, (ir.Load, ir.RtCall)):
        return False
      if isinstance(x, ir.Prim) and x.op in self._UNSAFE_EAGER_OPS:
        return False
      if isinstance(x, ir.Cast) and x.type.kind in "iu" and x.arg.type.kind == "f":
        return False
    return True

  def _hoist_simd_select_math(self, root: ir.Expr, out: list[str], pad: str) -> dict[int, str]:
    """Hoist pure float32/float64 ``parakeet_simd_{exp,log,tanh}[f]`` calls out of ternary ``select``
    branches inside SIMD loops so GCC and Clang can vectorize without short-circuit CFGs."""
    hoisted: dict[int, str] = {}
    if self._simd_depth <= 0:
      return hoisted

    def _visit(e: ir.Expr, in_branch: bool) -> None:
      if isinstance(e, ir.Prim):
        if e.op == "select" and len(e.args) == 3:
          _visit(e.args[0], in_branch)
          _visit(e.args[1], True)
          _visit(e.args[2], True)
          return
        for a in e.args:
          _visit(a, in_branch)
        if (
          in_branch
          and e.op in self._SIMD_SELECT_MATH_OPS
          and e.type.name in ("float32", "float64")
          and id(e) not in hoisted
          and all(self._is_pure_speculative_math_arg(a) for a in e.args)
        ):
          # Emit using any already-hoisted child math expressions
          saved = self._hoisted_exprs
          self._hoisted_exprs = {**saved, **hoisted} if saved else hoisted
          try:
            rhs = super(HostEmitter, self).expr(e)
          finally:
            self._hoisted_exprs = saved
          tmp = f"_sm_{self._hoist_counter}"
          self._hoist_counter += 1
          ctype = "float" if e.type.name == "float32" else "double"
          out.append(f"{pad}{ctype} {tmp} = {rhs};")
          hoisted[id(e)] = tmp
      elif isinstance(e, ir.Cast):
        _visit(e.arg, in_branch)

    _visit(root, False)
    return hoisted

  def var(self, v: ir.Var) -> str:
    if self._lane_var_exprs:
      ov = self._lane_var_exprs.get(v.uid)
      if ov is not None:
        return ov
    return v.name

  def math_fn(self, op: str, t: ScalarType) -> str:
    if t.name == "float32" and op in ("exp", "tanh", "log"):
      return f"parakeet_simd_{op}f"
    if t.name == "float64" and op in ("exp", "tanh", "log"):
      return f"parakeet_simd_{op}"
    return super().math_fn(op, t)

  _UNSAFE_EAGER_OPS = frozenset({"div", "floordiv", "mod", "fmod", "pow", "lshift", "rshift"})
  _CMP_OPS = frozenset({"eq", "ne", "lt", "le", "gt", "ge"})

  @staticmethod
  def _is_affine_loop_index(e: ir.Expr, ind_vars: set[int], body_defs: set[int]) -> tuple[bool, bool]:
    """Return ``(ok, uses_ind_var)``: True iff ``e`` is a pure affine expression of
    enclosing loop induction vars and loop-invariant vars (no loads, calls, selects,
    or loop-body-defined locals)."""
    if isinstance(e, ir.Const):
      return True, False
    if isinstance(e, ir.Var):
      if e.uid in body_defs:
        return False, False
      return True, e.uid in ind_vars
    if isinstance(e, ir.Cast):
      return HostEmitter._is_affine_loop_index(e.arg, ind_vars, body_defs)
    if isinstance(e, ir.Prim) and e.op in ("add", "sub", "mul", "neg"):
      uses_ind = False
      for a in e.args:
        ok, u = HostEmitter._is_affine_loop_index(a, ind_vars, body_defs)
        if not ok:
          return False, False
        uses_ind |= u
      return True, uses_ind
    return False, False

  @staticmethod
  def _lhs_guards_load(e: ir.Expr, ind_vars: set[int], red_accs: set[int] = ()) -> bool:
    """Conservatively return True if ``e`` may be a bounds or validity guard
    (e.g. a comparison mentioning an active induction variable outside a ``Load``
    index, or a bare ``Bool`` variable like ``in_bounds`` / ``nonempty``).
    Reduction accumulators (``acc = acc || rhs``) are never bounds guards."""
    if isinstance(e, ir.Load):
      return False
    if isinstance(e, ir.Var):
      if e.uid in red_accs:
        return False
      return e.type.kind == "b" or e.uid in ind_vars
    if isinstance(e, ir.Prim):
      if e.op in HostEmitter._CMP_OPS:
        return any(HostEmitter._expr_mentions_ind_outside_load(a, ind_vars) for a in e.args)
      return any(HostEmitter._lhs_guards_load(a, ind_vars, red_accs) for a in e.args)
    if isinstance(e, ir.Cast):
      return HostEmitter._lhs_guards_load(e.arg, ind_vars, red_accs)
    return False

  @staticmethod
  def _expr_mentions_ind_outside_load(e: ir.Expr, ind_vars: set[int]) -> bool:
    if isinstance(e, ir.Load):
      return False
    if isinstance(e, ir.Var):
      return e.uid in ind_vars
    if isinstance(e, ir.Prim):
      return any(HostEmitter._expr_mentions_ind_outside_load(a, ind_vars) for a in e.args)
    if isinstance(e, ir.Cast):
      return HostEmitter._expr_mentions_ind_outside_load(e.arg, ind_vars)
    if isinstance(e, ir.RtCall):
      return any(HostEmitter._expr_mentions_ind_outside_load(a, ind_vars) for a in e.args)
    return False

  def _can_bitwise_simd_bool(self, lhs: ir.Expr, rhs: ir.Expr) -> bool:
    """True iff ``lhs && rhs`` / ``lhs || rhs`` inside a ``ForRange(simd=True)`` loop
    can safely evaluate ``rhs`` unconditionally as bitwise ``&`` / ``|`` without
    risking traps, division by zero, or unguarded out-of-bounds loads."""
    has_load = False
    for x in ir.walk_expr(rhs):
      if isinstance(x, ir.RtCall):
        return False
      if isinstance(x, ir.Prim) and x.op in self._UNSAFE_EAGER_OPS:
        return False
      if isinstance(x, ir.Load):
        has_load = True
        ok, uses_ind = self._is_affine_loop_index(x.index, self._simd_ind_vars, self._simd_body_defs)
        if not ok or not uses_ind:
          return False
    if has_load and self._lhs_guards_load(lhs, self._simd_ind_vars, self._simd_red_accs):
      return False
    return True

  def prim(self, e: ir.Prim) -> str:
    if self._simd_depth > 0 and e.op in ("and", "or") and len(e.args) == 2 and e.type.kind == "b":
      lhs, rhs = e.args
      if self._can_bitwise_simd_bool(lhs, rhs):
        args = [self.unpack(self.expr(a), a.type) for a in e.args]
        sym = "&" if e.op == "and" else "|"
        if self._bool_u8_mode:
          return f"((uint8_t)({args[0]}) {sym} (uint8_t)({args[1]}))"
        return f"((bool)((uint8_t)({args[0]}) {sym} (uint8_t)({args[1]})))"
    return super().prim(e)

  @staticmethod
  def _count_stmt_var_reads(stmts: list[ir.Stmt], counts: dict[int, int]) -> None:
    for st in ir.walk_stmts(stmts):
      for e in ir.stmt_exprs(st):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var):
            counts[x.uid] = counts.get(x.uid, 0) + 1

  def _analyze_outer_vector_strip(self, s: ir.ForRange):
    """Analyze a data-parallel outer ``ForRange(simd=True, step=1)`` containing nested
    invariant-bound scalar ``ForRange`` loops for outer-loop vector strip-mining.

    Strip-mining the outer loop by ``V`` and interchanging the fixed ``0..V`` SIMD lane
    loop inside the nested scalar loops preserves exact per-element evaluation order
    (bit-for-bit identical floating-point results, no associativity required) while
    hoisting uniform index/weight computations and exposing contiguous vector loads."""
    if not any(isinstance(st, ir.ForRange) for st in s.body):
      return None

    read_bufs: dict[int, ir.Var] = {}
    write_bufs: dict[int, ir.Var] = {}
    inner_stores: list[ir.Store] = []
    inner_store_buf_counts: dict[int, int] = {}
    all_defs: dict[int, ir.Var] = {s.var.uid: s.var}
    has_store = False

    def _check_block(stmts: list[ir.Stmt], depth: int) -> bool:
      nonlocal has_store
      for st in stmts:
        if isinstance(st, ir.Comment) or (isinstance(st, ir.ReleaseScope) and not st.scope.owned):
          continue
        if isinstance(st, ir.Assign):
          if isinstance(st.var.type, BufType):
            return False
          for x in ir.walk_expr(st.value):
            if isinstance(x, ir.RtCall):
              return False
            if isinstance(x, ir.Load):
              read_bufs[x.buf.uid] = x.buf
          all_defs[st.var.uid] = st.var
          continue
        if isinstance(st, ir.Store):
          if st.atomic is not None or st.atomic_fold is not None:
            return False
          if depth != 0:
            inner_stores.append(st)
            inner_store_buf_counts[st.buf.uid] = inner_store_buf_counts.get(st.buf.uid, 0) + 1
          for ex in (st.index, st.value):
            for x in ir.walk_expr(ex):
              if isinstance(x, ir.RtCall):
                return False
              if isinstance(x, ir.Load):
                read_bufs[x.buf.uid] = x.buf
          write_bufs[st.buf.uid] = st.buf
          has_store = True
          continue
        if isinstance(st, ir.ForRange):
          if not isinstance(st.step, ir.Const) or isinstance(st.step.value, bool) or st.step.value == 0:
            return False
          for ex in (st.start, st.stop, st.step):
            for x in ir.walk_expr(ex):
              if isinstance(x, ir.RtCall):
                return False
              if isinstance(x, ir.Load):
                read_bufs[x.buf.uid] = x.buf
          all_defs[st.var.uid] = st.var
          if not _check_block(st.body, depth + 1):
            return False
          continue
        return False
      return True

    if not _check_block(s.body, 0) or not has_store:
      return None
    if set(write_bufs) & set(read_bufs):
      return None

    # Ensure no variable defined inside s.body escapes to any statement outside s.
    inside_reads: dict[int, int] = {}
    self._count_stmt_var_reads(s.body, inside_reads)
    for uid in all_defs:
      if self._var_read_counts.get(uid, 0) > inside_reads.get(uid, 0):
        return None

    # Uniform vs varying dataflow fixed-point seeded by the outer induction variable.
    varying: set[int] = {s.var.uid}
    changed = True
    while changed:
      changed = False
      for sub in ir.walk_stmts(s.body):
        if isinstance(sub, ir.Assign) and sub.var.uid not in varying:
          if any(isinstance(x, ir.Var) and x.uid in varying for x in ir.walk_expr(sub.value)):
            varying.add(sub.var.uid)
            changed = True
    if len(varying) <= 1:
      return None

    # Any Store inside a nested loop must write strictly distinct addresses across the
    # strip-mined outer lanes (unit-stride +1 in s.var, at most one inner store per buffer).
    if inner_stores:
      if any(cnt > 1 for cnt in inner_store_buf_counts.values()):
        return None

      def _is_uniform_v(e: ir.Expr) -> bool:
        return not any(isinstance(x, ir.Var) and x.uid in varying for x in ir.walk_expr(e))

      def _is_unit_stride_outer(e: ir.Expr) -> bool:
        if isinstance(e, ir.Var):
          return e.uid == s.var.uid
        if isinstance(e, ir.Prim) and e.op == "add" and len(e.args) == 2:
          a, b = e.args
          return (_is_uniform_v(a) and _is_unit_stride_outer(b)) or (_is_uniform_v(b) and _is_unit_stride_outer(a))
        if isinstance(e, ir.Prim) and e.op == "sub" and len(e.args) == 2:
          a, b = e.args
          return _is_uniform_v(b) and _is_unit_stride_outer(a)
        return False

      for ist in inner_stores:
        if not _is_unit_stride_outer(ist.index):
          return None

    # Every nested ForRange bound and induction var must be uniform across lanes.
    # Also reject nested loops whose loads gather at non-unit varying strides or call
    # hardware-scalar popcount (outer strip-mining hurts spatial locality there).
    def _is_nonunit_varying_mul(e: ir.Expr) -> bool:
      if isinstance(e, ir.Prim) and e.op == "mul" and len(e.args) == 2:
        a, b = e.args
        a_v = any(isinstance(x, ir.Var) and x.uid in varying for x in ir.walk_expr(a))
        b_v = any(isinstance(x, ir.Var) and x.uid in varying for x in ir.walk_expr(b))
        if a_v and not (isinstance(b, ir.Const) and not isinstance(b.value, bool) and b.value in (1, -1)):
          return True
        if b_v and not (isinstance(a, ir.Const) and not isinstance(a.value, bool) and a.value in (1, -1)):
          return True
      return False

    strided_varying: set[int] = set()
    sv_changed = True
    while sv_changed:
      sv_changed = False
      for sub in ir.walk_stmts(s.body):
        if isinstance(sub, ir.Assign) and sub.var.uid not in strided_varying and sub.var.uid in varying:
          if any(
            (isinstance(x, ir.Var) and x.uid in strided_varying) or _is_nonunit_varying_mul(x)
            for x in ir.walk_expr(sub.value)
          ):
            strided_varying.add(sub.var.uid)
            sv_changed = True

    for sub in ir.walk_stmts(s.body):
      if isinstance(sub, ir.ForRange):
        if sub.var.uid in varying:
          return None
        for ex in (sub.start, sub.stop, sub.step):
          if any(isinstance(x, ir.Var) and x.uid in varying for x in ir.walk_expr(ex)):
            return None
        for nst in ir.walk_stmts(sub.body):
          for nex in ir.stmt_exprs(nst):
            for x in ir.walk_expr(nex):
              if isinstance(x, ir.Prim) and x.op == "popcount":
                return None
              if isinstance(x, ir.Load) and any(
                (isinstance(y, ir.Var) and y.uid in strided_varying) or _is_nonunit_varying_mul(y)
                for y in ir.walk_expr(x.index)
              ):
                return None

    # Partition each block into uniform statements, coalesced varying runs, and nested loops.
    def _partition(stmts: list[ir.Stmt]) -> list[tuple]:
      items: list[tuple] = []
      cur_u: list[ir.Assign] = []
      cur_v: list[ir.Stmt] = []
      cur_v_reads: set[int] = set()
      cur_v_has_store = False

      def _flush() -> None:
        nonlocal cur_u, cur_v, cur_v_reads, cur_v_has_store
        for u in cur_u:
          items.append(("u", u))
        if cur_v:
          items.append(("v", cur_v))
        cur_u = []
        cur_v = []
        cur_v_reads = set()
        cur_v_has_store = False

      for st in stmts:
        if isinstance(st, ir.Comment) or (isinstance(st, ir.ReleaseScope) and not st.scope.owned):
          continue
        if isinstance(st, ir.ForRange):
          _flush()
          items.append(("for", st, _partition(st.body)))
        elif isinstance(st, ir.Assign) and st.var.uid not in varying:
          if not cur_v_has_store and st.var.uid not in cur_v_reads:
            cur_u.append(st)
          else:
            _flush()
            cur_u.append(st)
        else:
          cur_v.append(st)
          if isinstance(st, ir.Store):
            cur_v_has_store = True
          for e in ir.stmt_exprs(st):
            for x in ir.walk_expr(e):
              if isinstance(x, ir.Var):
                cur_v_reads.add(x.uid)
      _flush()
      return items

    tree = _partition(s.body)

    # A varying var needs a V-element stack array iff it is read upward-exposed in any vrun.
    lane_arr_uids: set[int] = set()

    def _collect_lane_arrs(items: list[tuple]) -> None:
      for it in items:
        if it[0] == "for":
          _collect_lane_arrs(it[2])
        elif it[0] == "v":
          defd: set[int] = set()
          for st in it[1]:
            if isinstance(st, ir.Assign):
              for x in ir.walk_expr(st.value):
                if isinstance(x, ir.Var) and x.uid in varying and x.uid != s.var.uid and x.uid not in defd:
                  lane_arr_uids.add(x.uid)
              defd.add(st.var.uid)
            elif isinstance(st, ir.Store):
              for ex in (st.index, st.value):
                for x in ir.walk_expr(ex):
                  if isinstance(x, ir.Var) and x.uid in varying and x.uid != s.var.uid and x.uid not in defd:
                    lane_arr_uids.add(x.uid)

    _collect_lane_arrs(tree)
    if len(lane_arr_uids) > 16:
      return None

    lane_arr_vars = [all_defs[uid] for uid in sorted(lane_arr_uids)]
    width = 8 if any(v.type.bits > 32 for v in lane_arr_vars) else 16
    return (width, tree, lane_arr_vars, lane_arr_uids, varying, list(write_bufs.values()), list(read_bufs.values()))

  def _emit_outer_vector_strip(self, s: ir.ForRange, plan: tuple, out: list[str], indent: int) -> None:
    width, tree, lane_arr_vars, lane_arr_uids, varying, write_bufs, read_bufs = plan
    sid = self._strip_counter
    self._strip_counter += 1
    pad = "  " * indent
    x0 = f"_vs{sid}_x0"
    stop_v = f"_vs{sid}_stop"
    xend = f"_vs{sid}_xend"
    v_idx = f"_vs{sid}_v"
    start_expr = self.expr(s.start)
    stop_expr = self.expr(s.stop)
    alias_checks = [f"((void*){self.data(w)} != (void*){self.data(r)})" for w in write_bufs for r in read_bufs]
    for i_w in range(len(write_bufs)):
      for j_w in range(i_w + 1, len(write_bufs)):
        alias_checks.append(f"((void*){self.data(write_bufs[i_w])} != (void*){self.data(write_bufs[j_w])})")
    guard = " && ".join([f"({x0} < {stop_v})", *alias_checks])

    out.append(f"{pad}{{")
    out.append(f"{pad}  int64_t {x0} = {start_expr};")
    out.append(f"{pad}  int64_t {stop_v} = {stop_expr};")
    out.append(f"{pad}  if ({guard}) {{")
    out.append(f"{pad}    int64_t {xend} = {stop_v} - INT64_C({width});")
    out.append(f"{pad}    for (; {x0} <= {xend}; {x0} += INT64_C({width})) {{")
    for lv in lane_arr_vars:
      out.append(f"{pad}      {self.ctype(lv.type)} {lv.name}_v[{width}] = {{0}};")

    base_lane_map: dict[int, str] = {s.var.uid: f"({x0} + {v_idx})"}
    for lv in lane_arr_vars:
      base_lane_map[lv.uid] = f"{lv.name}_v[{v_idx}]"

    def _inline_vlocal(e: ir.Expr, vdefs: dict[int, ir.Expr], depth: int = 4) -> ir.Expr:
      if depth <= 0:
        return e
      if isinstance(e, ir.Var) and e.uid in vdefs:
        return _inline_vlocal(vdefs[e.uid], vdefs, depth - 1)
      if isinstance(e, ir.Prim):
        return ir.Prim(e.op, tuple(_inline_vlocal(a, vdefs, depth - 1) for a in e.args), e.type)
      if isinstance(e, ir.Cast):
        return ir.Cast(_inline_vlocal(e.arg, vdefs, depth - 1), e.type)
      return e

    def _same_vexpr(a: ir.Expr, b: ir.Expr) -> bool:
      if type(a) is not type(b):
        return False
      if isinstance(a, ir.Var):
        return a.uid == b.uid  # type: ignore[union-attr]
      if isinstance(a, ir.Const):
        return a.type == b.type and a.value == b.value and type(a.value) is type(b.value)  # type: ignore[union-attr]
      if isinstance(a, ir.Cast):
        return a.type == b.type and _same_vexpr(a.arg, b.arg)  # type: ignore[union-attr]
      if isinstance(a, ir.Prim):
        return (
          a.op == b.op  # type: ignore[union-attr]
          and len(a.args) == len(b.args)  # type: ignore[union-attr]
          and all(_same_vexpr(x, y) for x, y in zip(a.args, b.args))  # type: ignore[union-attr]
        )
      return False

    def _is_zero_c(e: ir.Expr) -> bool:
      return isinstance(e, ir.Const) and not isinstance(e.value, bool) and isinstance(e.value, int) and e.value == 0

    def _is_uniform_expr(e: ir.Expr) -> bool:
      return not any(isinstance(x, ir.Var) and x.uid in varying for x in ir.walk_expr(e))

    def _extract_unit_shift(e: ir.Expr) -> tuple[ir.Expr | None, bool]:
      """If ``e`` is ``s.var + uniform`` (or ``uniform + s.var`` or ``s.var``), return ``(uniform_off, True)``."""
      if isinstance(e, ir.Var) and e.uid == s.var.uid:
        return None, True
      if isinstance(e, ir.Prim) and e.op == "add" and len(e.args) == 2:
        a, b = e.args
        if isinstance(a, ir.Var) and a.uid == s.var.uid and _is_uniform_expr(b):
          return b, True
        if isinstance(b, ir.Var) and b.uid == s.var.uid and _is_uniform_expr(a):
          return a, True
      return None, False

    def _match_clamp_unit_shift(
      val: ir.Expr, vdefs: dict[int, ir.Expr]
    ) -> tuple[ir.Expr, ir.Expr | None, ir.Expr] | None:
      """If ``val`` clamps ``raw = s.var + off`` into ``[0, N - 1]`` with uniform ``off`` and ``N``,
      return ``(raw_var_or_expr, off_expr, n_expr)``."""
      if not (isinstance(val, ir.Prim) and val.op == "select" and len(val.args) == 3):
        return None
      c0 = _inline_vlocal(val.args[0], vdefs)
      t0, f0 = val.args[1], val.args[2]
      if not (isinstance(c0, ir.Prim) and c0.op == "lt" and len(c0.args) == 2 and _is_zero_c(c0.args[1])):
        return None
      if not _is_zero_c(t0):
        return None
      if not (isinstance(f0, ir.Prim) and f0.op == "select" and len(f0.args) == 3):
        return None
      c1 = _inline_vlocal(f0.args[0], vdefs)
      t1, f1 = f0.args[1], f0.args[2]
      if not (isinstance(c1, ir.Prim) and c1.op == "ge" and len(c1.args) == 2):
        return None
      raw_in = c0.args[0]
      n_expr = c1.args[1]
      if not _is_uniform_expr(n_expr):
        return None
      if not _same_vexpr(c1.args[0], raw_in):
        return None
      if not _same_vexpr(_inline_vlocal(f1, vdefs), raw_in):
        return None
      # Check t1 is N - 1
      t1_in = _inline_vlocal(t1, vdefs)
      if not (
        isinstance(t1_in, ir.Prim)
        and t1_in.op == "sub"
        and len(t1_in.args) == 2
        and _same_vexpr(t1_in.args[0], n_expr)
        and isinstance(t1_in.args[1], ir.Const)
        and not isinstance(t1_in.args[1].value, bool)
        and t1_in.args[1].value == 1
      ):
        return None
      off, ok = _extract_unit_shift(raw_in)
      if not ok:
        return None
      return f1, off, n_expr

    def _emit_vloop(vstmts: list[ir.Stmt], cur_indent: int, clamp_repls: dict[int, ir.Expr] | None = None) -> None:
      cpad = "  " * cur_indent
      out.append(f"{cpad}#if defined(__clang__)")
      out.append(f"{cpad}#pragma clang loop vectorize(enable)")
      out.append(f"{cpad}#elif defined(__GNUC__)")
      if toolchain.supports_simd_pragmas():
        out.append(f"{cpad}#pragma omp simd")
      else:
        out.append(f"{cpad}#pragma GCC ivdep")
      out.append(f"{cpad}#endif")
      out.append(f"{cpad}for (int64_t {v_idx} = 0; {v_idx} < INT64_C({width}); ++{v_idx}) {{")
      saved_lane = self._lane_var_exprs
      saved_depth = self._simd_depth
      saved_ind = self._simd_ind_vars
      saved_defs = self._simd_body_defs
      try:
        lmap = dict(base_lane_map)
        self._lane_var_exprs = lmap
        self._simd_depth = 1
        self._simd_ind_vars = saved_ind | {s.var.uid}
        v_defs = {st.var.uid for st in vstmts if isinstance(st, ir.Assign)} - {s.var.uid}
        self._simd_body_defs = saved_defs | v_defs
        declared_local: set[int] = set()
        vpad = "  " * (cur_indent + 1)
        for st_i, vst in enumerate(vstmts):
          if isinstance(vst, ir.Assign):
            val_e = clamp_repls[st_i] if (clamp_repls is not None and st_i in clamp_repls) else vst.value
            hoisted = self._hoist_simd_select_math(val_e, out, vpad)
            saved_h = self._hoisted_exprs
            if hoisted:
              self._hoisted_exprs = {**saved_h, **hoisted} if saved_h else hoisted
            try:
              rhs = self.expr(val_e)
            finally:
              self._hoisted_exprs = saved_h
            uid = vst.var.uid
            if uid in lane_arr_uids:
              out.append(f"{vpad}{vst.var.name}_v[{v_idx}] = {rhs};")
            elif uid not in declared_local:
              declared_local.add(uid)
              lname = f"{vst.var.name}_l"
              out.append(f"{vpad}{self.ctype(vst.var.type)} {lname} = {rhs};")
              lmap[uid] = lname
            else:
              out.append(f"{vpad}{lmap[uid]} = {rhs};")
          elif isinstance(vst, ir.Store):
            self.store(vst, out, vpad)
      finally:
        self._lane_var_exprs = saved_lane
        self._simd_depth = saved_depth
        self._simd_ind_vars = saved_ind
        self._simd_body_defs = saved_defs
      out.append(f"{cpad}}}")

    def _emit_items(items: list[tuple], cur_indent: int) -> None:
      cpad = "  " * cur_indent
      for it in items:
        kind = it[0]
        if kind == "u":
          self.assign(it[1], out, cpad)
        elif kind == "for":
          r: ir.ForRange = it[1]
          rn = r.var.name
          rs, re, rst = self.expr(r.start), self.expr(r.stop), self.expr(r.step)
          if r.step.value > 0:
            cond = f"{rn} < {re}"
            inc = f"++{rn}" if r.step.value == 1 else f"{rn} += {rst}"
          else:
            cond = f"{rn} > {re}"
            inc = f"--{rn}" if r.step.value == -1 else f"{rn} += {rst}"
          out.append(f"{cpad}for ({rn} = {rs}; {cond}; {inc}) {{")
          _emit_items(it[2], cur_indent + 1)
          out.append(f"{cpad}}}")
        else:
          vstmts: list[ir.Stmt] = it[1]
          # Detect clamped unit-stride indices so interior strips emit direct contiguous vector loads.
          vdefs: dict[int, ir.Expr] = {}
          clamps: list[tuple[int, ir.Expr, ir.Expr | None, ir.Expr]] = []
          for st_i, vst in enumerate(vstmts):
            if isinstance(vst, ir.Assign):
              m = _match_clamp_unit_shift(vst.value, vdefs)
              if m is not None:
                clamps.append((st_i, m[0], m[1], m[2]))
              vdefs[vst.var.uid] = vst.value
          if clamps and len(clamps) <= 2:
            conds: list[str] = []
            repls: dict[int, ir.Expr] = {}
            for st_i, raw_e, off_e, n_e in clamps:
              base_s = f"({x0} + ({self.expr(off_e)}))" if off_e is not None else x0
              n_s = self.expr(n_e)
              conds.append(f"(({base_s} >= INT64_C(0)) && ({base_s} < ({n_s} - INT64_C({width - 1}))))")
              repls[st_i] = raw_e
            out.append(f"{cpad}if ({' && '.join(conds)}) {{")
            _emit_vloop(vstmts, cur_indent + 1, repls)
            out.append(f"{cpad}}} else {{")
            _emit_vloop(vstmts, cur_indent + 1, None)
            out.append(f"{cpad}}}")
          else:
            _emit_vloop(vstmts, cur_indent, None)

    _emit_items(tree, indent + 3)
    out.append(f"{pad}    }}")
    out.append(f"{pad}  }}")
    out.append(f"{pad}  for ({s.var.name} = {x0}; {s.var.name} < {stop_v}; ++{s.var.name}) {{")
    self.for_range_body(s, out, indent + 2)
    out.append(f"{pad}  }}")
    out.append(f"{pad}}}")

  def _emit_bool_simd_reduction(self, s: ir.ForRange, out: list[str], indent: int) -> bool:
    """Emit a ``uint8_t`` bitwise accumulator loop for pure boolean ``or``/``and``
    reductions so GCC/Clang auto-vectorize them at full byte width (16-64 lanes)
    instead of bailing on C99 ``bool`` (``i1``) normalization cycles."""
    red = s.reduction
    if not s.simd or red is None or self._lane_var_exprs:
      return False
    op, acc_raw = red
    if op not in ("or", "and"):
      return False
    if not (isinstance(s.step, ir.Const) and not isinstance(s.step.value, bool) and s.step.value == 1):
      return False
    accs = list(acc_raw) if isinstance(acc_raw, (list, tuple)) else [acc_raw]
    if not accs or any(a.type.kind != "b" for a in accs):
      return False
    acc_uids = {a.uid for a in accs}
    updates: dict[int, ir.Expr] = {}
    other_stmts: list[ir.Stmt] = []
    for st in s.body:
      if isinstance(st, ir.Comment) or (isinstance(st, ir.ReleaseScope) and not st.scope.owned):
        continue
      if not isinstance(st, ir.Assign):
        return False
      if st.var.uid in acc_uids:
        if st.var.uid in updates:
          return False
        v = st.value
        if not (isinstance(v, ir.Prim) and v.op == op and len(v.args) == 2 and v.type.kind == "b"):
          return False
        lhs, rhs = v.args
        if isinstance(lhs, ir.Var) and lhs.uid == st.var.uid:
          rhs_e = rhs
        elif isinstance(rhs, ir.Var) and rhs.uid == st.var.uid:
          rhs_e = lhs
        else:
          return False
        if any(isinstance(x, ir.Var) and x.uid in acc_uids for x in ir.walk_expr(rhs_e)):
          return False
        updates[st.var.uid] = rhs_e
      else:
        if any(isinstance(x, ir.Var) and x.uid in acc_uids for x in ir.walk_expr(st.value)):
          return False
        other_stmts.append(st)
    if len(updates) != len(accs):
      return False

    saved_depth = self._simd_depth
    saved_ind = self._simd_ind_vars
    saved_defs = self._simd_body_defs
    saved_reds = self._simd_red_accs
    saved_u8 = self._bool_u8_mode
    try:
      self._simd_ind_vars = saved_ind | {s.var.uid}
      self._simd_depth = saved_depth + 1
      body_defs = set(defined_vars(s.body, into_parloops=False))
      self._simd_body_defs = (saved_defs | body_defs) - self._simd_ind_vars
      self._simd_red_accs = saved_reds | acc_uids
      for a in accs:
        if not self._can_bitwise_simd_bool(a, updates[a.uid]):
          return False
      pad = "  " * indent
      ipad = "  " * (indent + 1)
      bpad = "  " * (indent + 2)
      i_name = s.var.name
      start, stop = self.expr(s.start), self.expr(s.stop)
      bit_op = "|=" if op == "or" else "&="
      out.append(f"{pad}{{")
      for a in accs:
        out.append(f"{ipad}uint8_t {a.name}_u = (uint8_t)({a.name});")
      out.append(f"{ipad}for ({i_name} = {start}; {i_name} < {stop}; ++{i_name}) {{")
      self._bool_u8_mode = True
      for st in other_stmts:
        self.stmt(st, out, indent + 2)
      for a in accs:
        rhs_c = self.expr(updates[a.uid])
        out.append(f"{bpad}{a.name}_u {bit_op} (uint8_t)({rhs_c});")
      out.append(f"{ipad}}}")
      for a in accs:
        out.append(f"{ipad}{a.name} = ({a.name}_u != 0);")
      out.append(f"{pad}}}")
      return True
    finally:
      self._simd_depth = saved_depth
      self._simd_ind_vars = saved_ind
      self._simd_body_defs = saved_defs
      self._simd_red_accs = saved_reds
      self._bool_u8_mode = saved_u8

  def for_range(self, s: ir.ForRange, out: list[str], indent: int) -> None:
    if self._emit_bool_simd_reduction(s, out, indent):
      return
    if (
      not self._lane_var_exprs
      and s.simd
      and s.reduction is None
      and isinstance(s.step, ir.Const)
      and not isinstance(s.step.value, bool)
      and s.step.value == 1
    ):
      plan = self._analyze_outer_vector_strip(s)
      if plan is not None:
        self._emit_outer_vector_strip(s, plan, out, indent)
        return
    super().for_range(s, out, indent)

  def for_range_body(self, s: ir.ForRange, out: list[str], indent: int) -> None:
    saved_depth = self._simd_depth
    saved_ind = self._simd_ind_vars
    saved_defs = self._simd_body_defs
    saved_reds = self._simd_red_accs
    try:
      self._simd_ind_vars = saved_ind | {s.var.uid}
      if s.simd:
        self._simd_depth = saved_depth + 1
        body_defs = set(defined_vars(s.body, into_parloops=False))
        # Active loop induction variables (including nested loops) are never body-local defs.
        self._simd_body_defs = (saved_defs | body_defs) - self._simd_ind_vars
        if s.reduction is not None:
          accs = s.reduction[1] if isinstance(s.reduction[1], (list, tuple)) else [s.reduction[1]]
          self._simd_red_accs = saved_reds | {a.uid for a in accs}
      else:
        self._simd_depth = 0
        self._simd_red_accs = set()
      super().for_range_body(s, out, indent)
    finally:
      self._simd_depth = saved_depth
      self._simd_ind_vars = saved_ind
      self._simd_body_defs = saved_defs
      self._simd_red_accs = saved_reds

  # ---- statements ----------------------------------------------------------

  def check(self, s: ir.Check, out: list[str], pad: str) -> None:
    if s.err.children or len(s.args) > 4:
      # Relocate child error descriptors contiguously into this module's error table
      # so compiled call boundaries preserve exact exception types, dynamic arguments,
      # source locations, and allocation failures.
      err_base = len(self.errors)
      self.errors.extend(s.err.children)
      err_count = len(s.err.children)
      fallback_eid = self.error_id(s.err)
      raw_args = [self.expr(a) for a in s.args[:5]]
      raw_args += ["0"] * (5 - len(raw_args))
      self.label_used = True
      out.append(f"{pad}if (PARAKEET_UNLIKELY(!({self.expr(s.cond)}))) {{")
      out.append(f"{pad}  int64_t parakeet_ceid = (int64_t)({raw_args[0]});")
      out.append(f"{pad}  int64_t parakeet_ca0 = (int64_t)({raw_args[1]});")
      out.append(f"{pad}  int64_t parakeet_ca1 = (int64_t)({raw_args[2]});")
      out.append(f"{pad}  int64_t parakeet_ca2 = (int64_t)({raw_args[3]});")
      out.append(f"{pad}  int64_t parakeet_ca3 = (int64_t)({raw_args[4]});")
      out.append(f"{pad}  if (parakeet_ceid == PARAKEET_ERR_MEMORY) {{")
      out.append(f"{pad}    parakeet_fail(rt, PARAKEET_ERR_MEMORY, parakeet_ca0, parakeet_ca1, 0, 0);")
      if err_count > 0:
        out.append(f"{pad}  }} else if (parakeet_ceid >= 0 && parakeet_ceid < {err_count}) {{")
        out.append(
          f"{pad}    parakeet_fail(rt, (int32_t)({err_base} + parakeet_ceid), "
          f"parakeet_ca0, parakeet_ca1, parakeet_ca2, parakeet_ca3);"
        )
      out.append(f"{pad}  }} else {{")
      out.append(
        f"{pad}    parakeet_fail(rt, {fallback_eid}, parakeet_ceid, parakeet_ca0, parakeet_ca1, parakeet_ca2);"
      )
      out.append(f"{pad}  }}")
      out.append(f"{pad}  goto {self.fail_label};")
      out.append(f"{pad}}}")
      return
    eid = self.error_id(s.err)
    args = [self.expr(a) for a in s.args[:4]]
    args += ["0"] * (4 - len(args))
    args = [f"(int64_t)({a})" for a in args]
    self.label_used = True
    out.append(
      f"{pad}if (PARAKEET_UNLIKELY(!({self.expr(s.cond)}))) "
      f"{{ parakeet_fail(rt, {eid}, {', '.join(args)}); goto {self.fail_label}; }}"
    )

  def assign(self, s: ir.Assign, out: list[str], pad: str) -> None:
    v = s.value
    if isinstance(v, ir.RtCall) and v.name == "num_chunks":
      heavy, on_device, work_expr = self.loop_info.get(s.var.uid, (False, False, None))
      if heavy and work_expr is not None:
        w = self.expr(work_expr)
        cost_c = f"-((({w}) > INT64_C(0)) ? ({w}) : INT64_C(1))"
      elif heavy:
        cost_c = "INT64_C(0)"
      elif isinstance(work_expr, ir.Const) and work_expr.value > 1:
        cost_c = self.expr(work_expr)
      else:
        cost_c = "INT64_C(1)"
      out.append(
        f"{pad}{s.var.name} = parakeet_num_chunks(rt, {self.expr(v.args[0])}, "
        f"{int(bool(v.args[1].value))}, {cost_c}, {int(on_device)});"
      )
      return
    if self._simd_depth > 0 and not isinstance(s.var.type, BufType):
      hoisted = self._hoist_simd_select_math(s.value, out, pad)
      if hoisted:
        saved_h = self._hoisted_exprs
        self._hoisted_exprs = {**saved_h, **hoisted} if saved_h else hoisted
        try:
          super().assign(s, out, pad)
        finally:
          self._hoisted_exprs = saved_h
        return
    super().assign(s, out, pad)

  def buf_ctype(self, t: ScalarType) -> str:
    """Use ``uint8_t*`` for host ``Bool`` buffers (ABI-identical to NumPy ``bool_``
    with 1-byte 0/1 elements, avoiding C99 ``_Bool*`` GCC auto-vectorization stalls)."""
    return "uint8_t" if t is Bool else self.ctype(t)

  def _needs_d(self, uid: int) -> bool:
    return self.nesting > 0 or self._need_data_ptr is None or uid in self._need_data_ptr

  def data(self, buf: ir.Var) -> str:
    if self._needs_d(buf.uid):
      return f"{buf.name}_d"
    ct = self.buf_ctype(buf.type.elt)
    return f"(({ct}*)({buf.name} ? {buf.name}->data : NULL))"

  def _compute_need_data_ptr(self, stmts: list[ir.Stmt]) -> set[int]:
    """Return buffer UIDs that actually use a local ``<buf>_d`` data pointer in host C.

    Buffers passed exclusively to device-offloaded ``ParLoop``s, ``CallSub``s, or
    ``parakeet_export`` never dereference ``<buf>_d`` on the host; omitting unused
    ``_d`` locals eliminates hundreds of dead pointer variables and ternary updates.
    """
    need: set[int] = set(self.stack_bufs)
    copy_edges: dict[int, set[int]] = {}

    def _scan(block: list[ir.Stmt]) -> None:
      for st in block:
        if isinstance(st, ir.ParLoop):
          if self.device is None or not self.device.eligible(st):
            local_allocs = {sub.var.uid for sub in ir.walk_stmts(st.body) if isinstance(sub, ir.Alloc)}
            for sub in ir.walk_stmts(st.body):
              if isinstance(sub, ir.Store) and sub.buf.uid not in local_allocs:
                need.add(sub.buf.uid)
              for e in ir.stmt_exprs(sub):
                for x in ir.walk_expr(e):
                  if isinstance(x, ir.Var) and isinstance(x.type, BufType) and x.uid not in local_allocs:
                    need.add(x.uid)
          for e in (st.total, st.nchunks, *(() if st.work is None else (st.work,))):
            for x in ir.walk_expr(e):
              if isinstance(x, ir.Load):
                need.add(x.buf.uid)
          continue
        if isinstance(st, ir.Store):
          need.add(st.buf.uid)
        elif isinstance(st, ir.Assign) and isinstance(st.var.type, BufType):
          if isinstance(st.value, ir.Var) and isinstance(st.value.type, BufType):
            copy_edges.setdefault(st.var.uid, set()).add(st.value.uid)
        for e in ir.stmt_exprs(st):
          for x in ir.walk_expr(e):
            if isinstance(x, ir.Load):
              need.add(x.buf.uid)
            elif isinstance(x, ir.RtCall) and x.name in ("block_max_f32", "block_max_f64"):
              if x.args and isinstance(x.args[0], ir.Var):
                need.add(x.args[0].uid)
            elif isinstance(x, ir.RtCall) and x.name in _LINALG_RTCALLS:
              for a in x.args:
                if isinstance(a, ir.Var) and isinstance(a.type, BufType):
                  need.add(a.uid)
        for sub_blk in ir.sub_blocks(st):
          _scan(sub_blk)

    _scan(stmts)
    if copy_edges and need:
      work = list(need)
      while work:
        u = work.pop()
        for src_u in copy_edges.get(u, ()):
          if src_u not in need:
            need.add(src_u)
            work.append(src_u)
    return need

  def assign_buf(self, s: ir.Assign, out: list[str], pad: str) -> None:
    name = s.var.name
    need_d = self._needs_d(s.var.uid)
    if isinstance(s.value, ir.Null):
      out.append(f"{pad}{name} = NULL; {name}_d = NULL;" if need_d else f"{pad}{name} = NULL;")
    elif isinstance(s.value, ir.RtCall):
      ct = self.buf_ctype(s.var.type.elt)
      out.append(f"{pad}{name} = {self.expr(s.value)};")
      if need_d:
        out.append(f"{pad}{name}_d = ({ct}*)({name} ? {name}->data : NULL);")
    else:
      src = s.value.name  # type: ignore[attr-defined]
      out.append(f"{pad}{name} = {src}; {name}_d = {src}_d;" if need_d else f"{pad}{name} = {src};")

  def alloc(self, s: ir.Alloc, out: list[str], pad: str) -> None:
    name = s.var.name
    ct = self.buf_ctype(s.var.type.elt)
    need_d = self._needs_d(s.var.uid)
    hoist = self._hoisted_scratch.get(s.var.uid)
    if hoist is not None:
      _, cnt_c = hoist
      if s.zero:
        out.append(f"{pad}if (({cnt_c}) > 0) memset({name}_d, 0, (size_t)({cnt_c}) * sizeof({ct}));")
      return
    if s.stack and isinstance(s.count, ir.Const):
      if s.zero:
        out.append(f"{pad}memset({name}_d, 0, sizeof({name}_d));")
      return
    self.label_used = True
    slot_id = self.dev_only_bufs.get(s.var.uid)
    if slot_id is not None and not self.nesting:
      allow_dev = "parakeet_slot_base >= 0" if self._in_subfunction else "1"
      slot_expr = f"parakeet_slot_base + {slot_id}" if self._in_subfunction else str(slot_id)
      out.append(
        f"{pad}{name} = parakeet_alloc_dev_slot(rt, &{name}_s, {self.expr(s.count)}, sizeof({ct}), {int(s.zero)}, {slot_expr}, {allow_dev});"
      )
      out.append(f"{pad}if (PARAKEET_UNLIKELY(!{name})) goto {self.fail_label};")
      if need_d:
        out.append(f"{pad}{name}_d = ({name}->flags & PARAKEET_DEV_ONLY) ? NULL : ({ct}*){name}->data;")
      return
    hslot_id = self.dev_heap_bufs.get(s.var.uid)
    if hslot_id is not None and not self.nesting:
      allow_dev = "parakeet_slot_base >= 0" if self._in_subfunction else "1"
      slot_expr = f"parakeet_slot_base + {hslot_id}" if self._in_subfunction else str(hslot_id)
      out.append(
        f"{pad}{name} = parakeet_alloc_dev_heap(rt, {self.expr(s.count)}, sizeof({ct}), {int(s.zero)}, {slot_expr}, {allow_dev});"
      )
      out.append(f"{pad}if (PARAKEET_UNLIKELY(!{name})) goto {self.fail_label};")
      if need_d:
        out.append(f"{pad}{name}_d = ({name}->flags & PARAKEET_DEV_ONLY) ? NULL : ({ct}*){name}->data;")
      return
    if s.var.uid in self.dev_out_bufs and not self.nesting and not self._in_subfunction:
      out.append(f"{pad}{name} = parakeet_alloc_dev_out(rt, {self.expr(s.count)}, sizeof({ct}), {int(s.zero)});")
      out.append(f"{pad}if (PARAKEET_UNLIKELY(!{name})) goto {self.fail_label};")
      if need_d:
        out.append(f"{pad}{name}_d = ({name}->flags & PARAKEET_DEV_ONLY) ? NULL : ({ct}*){name}->data;")
      return
    out.append(f"{pad}{name} = parakeet_alloc(rt, {self.expr(s.count)}, sizeof({ct}), {int(s.zero)});")
    out.append(f"{pad}if (PARAKEET_UNLIKELY(!{name})) goto {self.fail_label};")
    if need_d:
      out.append(f"{pad}{name}_d = ({ct}*){name}->data;")

  def store(self, s: ir.Store, out: list[str], pad: str) -> None:
    if self._simd_depth > 0:
      hoisted = self._hoist_simd_select_math(s.value, out, pad)
      saved_h = self._hoisted_exprs
      saved_u8 = self._bool_u8_mode
      if hoisted:
        self._hoisted_exprs = {**saved_h, **hoisted} if saved_h else hoisted
      if s.buf.type.elt is Bool and s.atomic is None:
        self._bool_u8_mode = True
      try:
        super().store(s, out, pad)
      finally:
        self._hoisted_exprs = saved_h
        self._bool_u8_mode = saved_u8
      return
    super().store(s, out, pad)

  def atomic_store(self, s: ir.Store, ct: str, value: str, out: list[str], pad: str) -> None:
    from .kernel_lower_collectives import emit_host_atomic_store

    if emit_host_atomic_store(self, s, ct, value, out, pad):
      return
    super().atomic_store(s, ct, value, out, pad)

  def incref(self, s: ir.Incref, out: list[str], pad: str) -> None:
    out.append(f"{pad}parakeet_incref({self.expr(s.buf)});")

  def release(self, v: ir.Var, out: list[str], pad: str) -> None:
    if v.uid in self._hoisted_scratch:
      return
    if self.device is not None and not self.nesting:
      out.append(f"{pad}parakeet_dev_release(rt, &{v.name});")
    else:
      out.append(f"{pad}parakeet_release(&{v.name});")

  def release_many(self, vars_list: list[ir.Var], out: list[str], pad: str) -> None:
    active = [v for v in vars_list if v.uid not in self._hoisted_scratch]
    if not active:
      return
    if len(active) < 6:
      for v in active:
        self.release(v, out, pad)
      return
    ptrs = ", ".join(f"&{v.name}" for v in active)
    if self.device is not None and not self.nesting:
      out.append(
        f"{pad}{{ parakeet_buf** parakeet_r[] = {{ {ptrs} }}; parakeet_dev_release_n(rt, parakeet_r, {len(active)}); }}"
      )
    else:
      out.append(
        f"{pad}{{ parakeet_buf** parakeet_r[] = {{ {ptrs} }}; parakeet_release_n(parakeet_r, {len(active)}); }}"
      )

  def _emit_host_sync(self, stmts: list[ir.Stmt], out: list[str], pad: str, local_defs: set[int]) -> bool:
    """Emit per-buffer ``PARAKEET_DEV_SYNC_READ`` / ``PARAKEET_DEV_SYNC_WRITE`` for outer
    buffers touched by ``stmts``.  Returns True if handled (or no sync needed)."""
    writes: dict[int, ir.Var] = {}
    reads: dict[int, ir.Var] = {}
    for st in stmts:
      if isinstance(st, ir.Store) and st.buf.uid not in local_defs:
        writes[st.buf.uid] = st.buf
      for e in ir.stmt_exprs(st):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Load) and x.buf.uid not in local_defs:
            reads[x.buf.uid] = x.buf
          elif isinstance(x, ir.RtCall) and not x.pure:
            if x.name == "argsort":
              self.has_argsort = True
              continue
            if x.name == "core_op_pack_buf" and len(x.args) >= 3:
              ia_arg, src_arg = x.args[0], x.args[2]
              if isinstance(ia_arg, ir.Var) and isinstance(ia_arg.type, BufType) and ia_arg.uid not in local_defs:
                writes[ia_arg.uid] = ia_arg
              if isinstance(src_arg, ir.Var) and isinstance(src_arg.type, BufType) and src_arg.uid not in local_defs:
                reads[src_arg.uid] = src_arg
              continue
            # An opaque host operation can read or modify its buffer arguments.
            # A full flush can discard unrelated device-only temporaries.
            for arg in x.args:
              if isinstance(arg, ir.Var) and isinstance(arg.type, BufType) and arg.uid not in local_defs:
                writes[arg.uid] = arg
    for uid, b in reads.items():
      if uid not in writes:
        out.append(f"{pad}PARAKEET_DEV_SYNC_READ(rt, {b.name});")
        if self._needs_d(uid):
          ct = self.buf_ctype(b.type.elt)
          out.append(f"{pad}if ({b.name}) {b.name}_d = ({ct}*){b.name}->data;")
    for b in writes.values():
      out.append(f"{pad}PARAKEET_DEV_SYNC_WRITE(rt, {b.name});")
      out.append(f"{pad}{b.name}->flags &= ~PARAKEET_UNTOUCHED;")
      if self._needs_d(b.uid):
        ct = self.buf_ctype(b.type.elt)
        out.append(f"{pad}if ({b.name}) {b.name}_d = ({ct}*){b.name}->data;")
    return True

  def _try_emit_scalar_dev_reads(self, s: ir.Stmt, out: list[str], indent: int) -> bool:
    """For a top-level host scalar read outside loops (e.g. ``x = buf[idx]`` or
    ``check(buf[0] == 0)``), read only the single element via ``parakeet_dev_read_elem``
    (with automatic full-buffer fallback) instead of syncing the entire GPU tensor.

    Soundness: never hoists loads out of short-circuit / conditional expressions
    (``select``, ``and``, ``or``), skips stack-allocated buffers (no ``parakeet_buf*``),
    and reads fresh ``buf->data`` on the fallback path in case ``parakeet_ensure_host``
    materialized a ``PARAKEET_DEV_ONLY`` buffer.
    """
    if not isinstance(s, (ir.Assign, ir.Check)):
      return False
    if isinstance(s, ir.Check) and (s.err.children or len(s.args) > 4):
      return False
    if isinstance(s, ir.Assign) and isinstance(s.var.type, BufType):
      return False
    loads: list[ir.Load] = []
    unsafe = False

    def _collect(e: ir.Expr, conditional: bool) -> None:
      nonlocal unsafe
      if unsafe:
        return
      if isinstance(e, ir.RtCall):
        if not e.pure:
          unsafe = True
          return
        for a in e.args:
          _collect(a, conditional)
      elif isinstance(e, ir.Load):
        if conditional:
          unsafe = True
          return
        # Require index itself to contain no nested Load or impure call
        for y in ir.walk_expr(e.index):
          if isinstance(y, ir.Load) or (isinstance(y, ir.RtCall) and not y.pure):
            unsafe = True
            return
        if e.buf.uid not in self.stack_bufs:
          loads.append(e)
      elif isinstance(e, ir.Prim):
        if e.op == "select" and len(e.args) == 3:
          _collect(e.args[0], conditional)
          _collect(e.args[1], True)
          _collect(e.args[2], True)
        elif e.op in ("and", "or") and len(e.args) == 2:
          _collect(e.args[0], conditional)
          _collect(e.args[1], True)
        else:
          for a in e.args:
            _collect(a, conditional)
      elif isinstance(e, ir.Cast):
        _collect(e.arg, conditional)

    for e in ir.stmt_exprs(s):
      _collect(e, False)
      if unsafe:
        return False
    if not loads or len(loads) > 2:
      return False
    pad = "  " * indent
    hoisted: dict[int, str] = {}
    for ld in loads:
      if id(ld) in hoisted:
        continue
      elt_ct = self.ctype(ld.buf.type.elt)
      idx_c = self.expr(ld.index)
      cid = self._hoist_counter
      self._hoist_counter += 1
      idx_v = f"_rei_{cid}"
      val_v = f"_re_{cid}"
      out.append(f"{pad}int64_t {idx_v} = (int64_t)({idx_c});")
      out.append(f"{pad}{elt_ct} {val_v};")
      out.append(
        f"{pad}if (PARAKEET_UNLIKELY(parakeet_dev_read_elem(rt, {ld.buf.name}, "
        f"{idx_v} * (int64_t)sizeof({elt_ct}), &{val_v}, (int64_t)sizeof({elt_ct})) != 0)) {{"
      )
      out.append(f"{pad}  PARAKEET_DEV_SYNC_READ(rt, {ld.buf.name});")
      out.append(f"{pad}  {val_v} = (({elt_ct}*)({ld.buf.name}->data))[{idx_v}];")
      out.append(f"{pad}}}")
      hoisted[id(ld)] = val_v
    saved_h = self._hoisted_exprs
    self._hoisted_exprs = {**saved_h, **hoisted} if saved_h else hoisted
    try:
      super().stmt(s, out, indent)
    finally:
      self._hoisted_exprs = saved_h
    return True

  def stmt(self, s: ir.Stmt, out: list[str], indent: int) -> None:
    # Arrays may be on the device: host code that touches array memory itself
    # syncs only the specific buffers it reads/writes (keeping all other live
    # tensors resident on the GPU).
    if (
      self.device is not None
      and not self.nesting
      and not self._host_sync_suppressed
      and not isinstance(s, (ir.ParLoop, ir.CallSub))
    ):
      pad = "  " * indent
      if isinstance(s, (ir.ForRange, ir.While)):
        inner = list(ir.walk_stmts([s]))
        if not any(isinstance(t, ir.ParLoop) for t in inner) and not any(
          isinstance(t, ir.Assign) and isinstance(t.var.type, BufType) for t in inner
        ):
          local_bufs = {t.var.uid for t in inner if isinstance(t, ir.Alloc)}
          self._emit_host_sync(inner, out, pad, local_bufs)
          self._host_sync_suppressed = True
          try:
            super().stmt(s, out, indent)
          finally:
            self._host_sync_suppressed = False
          return
      else:
        if self._try_emit_scalar_dev_reads(s, out, indent):
          return
        self._emit_host_sync([s], out, pad, set())
    if isinstance(s, ir.ReleaseScope):
      self.release_many(s.scope.owned, out, "  " * indent)
      return
    super().stmt(s, out, indent)

  def loop_pragma(self, s: ir.ForRange) -> str | None:
    # a floating point fold may only be vectorised if the compiler is told
    # that reordering it is fine (integers need no permission)
    red = s.reduction
    if red is None or not toolchain.supports_simd_pragmas():
      return None
    op, acc = red
    accs = acc if isinstance(acc, (list, tuple)) else [acc]
    simple = all(
      isinstance(b, (ir.Assign, ir.Comment)) or (isinstance(b, ir.ReleaseScope) and not b.scope.owned) for b in s.body
    )
    if any(a.type.kind != "f" for a in accs) or not simple:
      return None
    sym = {"add": "+", "mul": "*", "max": "max", "min": "min"}.get(op)
    if sym is None:
      return None
    return f"#pragma omp simd reduction({sym}:{', '.join(a.name for a in accs)})"

  _PARAKEET_RTCALLS = frozenset({"gemm_acc", "micro_gemm_acc", "mat_all_finite"})

  def rtcall(self, e: ir.RtCall) -> str:
    if e.name == "argsort":
      self.has_argsort = True
    if e.name in ("gemm", "gemm_acc", "micro_gemm_acc"):
      self.uses_gemm = True
    if e.name in _LINALG_RTCALLS:
      self.uses_linalg = True
      largs = ", ".join(
        self.data(a) if isinstance(a, ir.Var) and isinstance(a.type, BufType) else self.expr(a) for a in e.args
      )
      return f"parakeet_{e.name}({largs})"
    if e.name in ("block_max_f32", "block_max_f64"):
      return f"parakeet_{e.name}({self.data(e.args[0])}, {self.expr(e.args[1])})"
    args = ", ".join(self.expr(a) for a in e.args)
    if e.name == "rng_key":
      return "parakeet_rng_key(rt)"
    prefix = "parakeet_" if e.name in self._PARAKEET_RTCALLS else "parakeet_"
    if e.pure:
      return f"{prefix}{e.name}({args})"
    return f"{prefix}{e.name}(rt{', ' if args else ''}{args})"

  # ---- declarations --------------------------------------------------------

  def declare(self, v: ir.Var, out: list[str], pad: str = "  ") -> None:
    t = v.type
    if isinstance(t, BufType):
      need_d = self._needs_d(v.uid)
      bct = self.buf_ctype(t.elt)
      if v.uid in self.stack_bufs:
        out.append(f"{pad}{bct} {v.name}_d[{self.stack_bufs[v.uid]}];")
      elif v.uid in self.dev_only_bufs and not self.nesting:
        if need_d:
          out.append(f"{pad}parakeet_buf {v.name}_s; parakeet_buf* {v.name} = NULL; {bct}* {v.name}_d = NULL;")
        else:
          out.append(f"{pad}parakeet_buf {v.name}_s; parakeet_buf* {v.name} = NULL;")
      else:
        if need_d:
          out.append(f"{pad}parakeet_buf* {v.name} = NULL; {bct}* {v.name}_d = NULL;")
        else:
          out.append(f"{pad}parakeet_buf* {v.name} = NULL;")
    elif t.kind == "b":
      out.append(f"{pad}bool {v.name} = false;")
    else:
      out.append(f"{pad}{self.ctype(t)} {v.name} = 0;")

  # ---- parallel loops ------------------------------------------------------

  def loop_signature(self, s: ir.ParLoop, defined: dict[int, ir.Var]) -> tuple[tuple, list[ir.Var]]:
    """Return ``(signature_key, free_vars)`` for structural body deduplication.

    ``signature_key`` is a hashable tuple representing ``s.body`` up to
    alpha-renaming of local and free variables (preserving scalar/buffer types,
    constants, ops, checks, and owned buffers).  ``free_vars`` lists the
    captured outer variables in their order of first appearance in ``s.body``,
    so any two ``ParLoop``s with equal ``signature_key`` share one compiled C
    context struct and ``parakeet_body_k`` function without re-emitting C text."""
    free: list[ir.Var] = []
    free_index: dict[int, int] = {}
    local_index: dict[int, int] = {s.chunk.uid: -1, s.start.uid: -2, s.stop.uid: -3}

    def var_key(v: ir.Var) -> tuple:
      if v.uid in defined:
        slot = local_index.get(v.uid)
        if slot is None:
          slot = local_index[v.uid] = len(local_index)
        return ("local", slot, v.type)
      slot = free_index.get(v.uid)
      if slot is None:
        slot = free_index[v.uid] = len(free)
        free.append(v)
      return ("free", slot, v.type)

    def expr_key(e: ir.Expr) -> tuple:
      if isinstance(e, ir.Var):
        return var_key(e)
      if isinstance(e, ir.Const):
        val = e.value
        if isinstance(val, float):
          # Distinguish NaN and signed zero (-0.0 vs +0.0) in float constants
          tag = ("nan",) if math.isnan(val) else (val, math.copysign(1.0, val))
          return ("const", e.type, tag)
        return ("const", e.type, type(val), val)
      if isinstance(e, ir.Prim):
        return ("prim", e.op, e.type, tuple(expr_key(a) for a in e.args))
      if isinstance(e, ir.Cast):
        return ("cast", e.type, expr_key(e.arg))
      if isinstance(e, ir.Load):
        return ("load", var_key(e.buf), expr_key(e.index))
      if isinstance(e, ir.RtCall):
        return ("rtcall", e.name, e.pure, e.type, tuple(expr_key(a) for a in e.args))
      if isinstance(e, ir.Null):
        return ("null", e.type)
      return ("other", id(e))

    def block_key(stmts: list[ir.Stmt]) -> tuple:
      items = []
      for t in stmts:
        if isinstance(t, ir.Comment):
          continue
        if isinstance(t, ir.Assign):
          if isinstance(t.value, ir.RtCall) and t.value.name == "num_chunks":
            c_heavy, c_dev, c_work = self.loop_info.get(t.var.uid, (False, False, None))
            chunk_hint = (c_heavy, c_dev, expr_key(c_work) if c_work is not None else None)
          else:
            chunk_hint = None
          items.append(("assign", var_key(t.var), expr_key(t.value), chunk_hint))
        elif isinstance(t, ir.Store):
          af_key = None
          if t.atomic_fold is not None:
            af = t.atomic_fold
            saved_af = set(defined)
            try:
              defined[af.a.uid] = af.a
              defined[af.b.uid] = af.b
              for v_uid, v in defined_vars(af.combine, into_parloops=True).items():
                defined[v_uid] = v
              af_key = (block_key(af.combine), expr_key(af.combined))
            finally:
              for u in list(defined):
                if u not in saved_af:
                  defined.pop(u, None)
          items.append(("store", var_key(t.buf), expr_key(t.index), expr_key(t.value), t.atomic, af_key))
        elif isinstance(t, ir.If):
          items.append(("if", expr_key(t.cond), block_key(t.then), block_key(t.orelse)))
        elif isinstance(t, ir.ForRange):
          reduction = t.reduction
          if reduction is not None:
            accs = reduction[1] if isinstance(reduction[1], (list, tuple)) else [reduction[1]]
            reduction = (reduction[0], tuple(var_key(a) for a in accs))
          items.append(
            (
              "for",
              var_key(t.var),
              expr_key(t.start),
              expr_key(t.stop),
              expr_key(t.step),
              t.simd,
              reduction,
              block_key(t.body),
            )
          )
        elif isinstance(t, ir.While):
          items.append(("while", block_key(t.body)))
        elif isinstance(t, ir.Break):
          items.append(("break",))
        elif isinstance(t, ir.Continue):
          items.append(("continue",))
        elif isinstance(t, ir.Alloc):
          items.append(("alloc", var_key(t.var), expr_key(t.count), t.zero, t.stack))
        elif isinstance(t, ir.Incref):
          items.append(("incref", expr_key(t.buf)))
        elif isinstance(t, ir.Release):
          items.append(("release", var_key(t.var)))
        elif isinstance(t, ir.ReleaseScope):
          if t.scope.owned:
            items.append(("release_scope", tuple(var_key(v) for v in t.scope.owned)))
        elif isinstance(t, ir.Check):
          items.append(
            (
              "check",
              (
                t.err.exc,
                t.err.fmt,
                t.err.loc,
                t.err.context_locs,
                tuple((c.exc, c.fmt, c.loc, c.context_locs) for c in t.err.children),
              ),
              expr_key(t.cond),
              tuple(expr_key(a) for a in t.args[:5]),
            )
          )
        elif isinstance(t, ir.ParLoop):
          items.append(
            (
              "parloop",
              t.kind,
              expr_key(t.total),
              expr_key(t.nchunks),
              var_key(t.chunk),
              var_key(t.start),
              var_key(t.stop),
              block_key(t.body),
            )
          )
        else:
          items.append((type(t).__name__, id(t)))
      return tuple(items)

    body_key = block_key(s.body)
    owned_key = tuple(var_key(v) for v in owned_vars(s.body, s.scope))
    shared_key = None
    if s.shared_tile is not None:
      shared_key = (
        tuple(expr_key(d) for d in s.shared_tile.shape),
        tuple(expr_key(d) for d in s.shared_tile.reduce.shape),
        tuple(
          (chk.err.exc, chk.err.fmt, chk.err.loc, expr_key(chk.cond), tuple(expr_key(a) for a in chk.args[:4]))
          for chk in s.shared_tile.pre_checks
        ),
        s.shared_tile.dim_hints,
        s.shared_tile.stage_align4,
      )
    monoid_key = None
    if s.monoidal_tile is not None:
      mp = s.monoidal_tile
      saved_def = set(defined)
      for v in mp.batch_index:
        defined[v.uid] = v
      if mp.mask_index_vars is not None:
        for v in mp.mask_index_vars:
          defined[v.uid] = v
      if mp.tile_origin_vars is not None:
        for v in mp.tile_origin_vars:
          defined[v.uid] = v

      def _stage_key(st: ir.TileStage) -> tuple:
        st_defs = defined_vars(st.body, into_parloops=True)
        for v in st.index:
          st_defs[v.uid] = v
        added = [u for u in st_defs if u not in defined]
        defined.update(st_defs)
        try:
          return (block_key(st.body), expr_key(st.value))
        finally:
          for u in added:
            defined.pop(u, None)

      try:
        monoid_key = (
          mp.kind,
          mp.elt,
          mp.score_op,
          mp.split_k,
          tuple(expr_key(d) for d in mp.batch_shape),
          expr_key(mp.m_dim),
          expr_key(mp.n_dim),
          expr_key(mp.k_dim),
          None if mp.d_dim is None else expr_key(mp.d_dim),
          None if mp.score_scale is None else expr_key(mp.score_scale),
          None if mp.mask_cond is None else expr_key(mp.mask_cond),
          None if mp.mask_buf is None else var_key(mp.mask_buf),
          None if mp.mask_index is None else expr_key(mp.mask_index),
          None if mp.mask_fill is None else expr_key(mp.mask_fill),
          None if mp.tile_false_guard is None else expr_key(mp.tile_false_guard),
          None if mp.tile_true_guard is None else expr_key(mp.tile_true_guard),
          tuple((k, var_key(b)) for k, b in sorted(mp.out_bufs.items())),
          tuple((k, expr_key(e)) for k, e in sorted(mp.aux_exprs.items())),
          tuple((k, _stage_key(st)) for k, st in sorted(mp.stages.items())),
        )
      finally:
        for u in list(defined):
          if u not in saved_def:
            defined.pop(u, None)
    warp_key = None
    if s.warp_reduce is not None:
      warp_key = (
        tuple(expr_key(d) for d in s.warp_reduce.shape),
        expr_key(s.warp_reduce.k_dim),
        len(s.warp_reduce.stages),
        s.warp_reduce.epilogue is not None,
        s.warp_reduce.dim_hints,
      )
    column_key = None
    if s.column_reduce is not None:
      cp = s.column_reduce
      column_key = expr_key(cp.columns), tuple(expr_key(d) for d in cp.reduce.shape)
    br_key = None
    if s.block_resident is not None:
      br = s.block_resident
      saved_def = set(defined)
      try:
        defined[br.lane_var.uid] = br.lane_var
        for bv, _cnt, _z in br.allocs:
          defined[bv.uid] = bv
        for v_uid, v in defined_vars(br.body, into_parloops=True).items():
          defined[v_uid] = v
        br_key = (
          expr_key(br.n_lanes),
          br.threads,
          br.smem_budget,
          tuple((var_key(bv), expr_key(cnt), z) for bv, cnt, z in br.allocs),
          tuple((elt, expr_key(cnt)) for elt, cnt in br.wavefront_extra_bufs),
          block_key(br.body),
        )
      finally:
        for u in list(defined):
          if u not in saved_def:
            defined.pop(u, None)
    chained_key = None
    if s.chained_scan is not None:
      cs = s.chained_scan
      saved_def = set(defined)
      try:
        for v in (
          cs.index,
          cs.fold.a,
          cs.fold.b,
          cs.fold.result,
          *(v for cy in cs.fold.carries for v in (cy.a, cy.b, cy.result)),
        ):
          defined[v.uid] = v
        for blk in (cs.body, cs.fold.combine, cs.emit):
          for v_uid, v in defined_vars(blk, into_parloops=True).items():
            defined[v_uid] = v
        chained_key = (
          expr_key(cs.n),
          cs.tile_items,
          cs.threads,
          var_key(cs.status_buf),
          tuple(var_key(b) for b in cs.agg_bufs),
          tuple(var_key(b) for b in cs.prefix_bufs),
          block_key(cs.body),
          expr_key(cs.fold.value),
          None if cs.fold.init is None else expr_key(cs.fold.init),
          block_key(cs.fold.combine),
          expr_key(cs.fold.combined),
          tuple(
            (expr_key(cy.value), None if cy.init is None else expr_key(cy.init), expr_key(cy.combined))
            for cy in cs.fold.carries
          ),
          block_key(cs.emit),
        )
      finally:
        for u in list(defined):
          if u not in saved_def:
            defined.pop(u, None)
    block_reduce_key = None
    if s.block_reduce is not None:
      bred = s.block_reduce
      saved_def = set(defined)
      try:
        for v in bred.index:
          defined[v.uid] = v
        for f in bred.folds:
          for v in (f.a, f.b, f.result, *(cv for cy in f.carries for cv in (cy.a, cy.b, cy.result))):
            defined[v.uid] = v
        for blk in (bred.pre, bred.body, *(f.combine for f in bred.folds)):
          for v_uid, v in defined_vars(blk, into_parloops=True).items():
            defined[v_uid] = v
        block_reduce_key = (
          tuple(expr_key(d) for d in bred.shape),
          expr_key(bred.total),
          expr_key(bred.nblocks),
          bred.threads,
          block_key(bred.pre),
          None if bred.where is None else expr_key(bred.where),
          block_key(bred.body),
          tuple(
            (
              f.op,
              expr_key(f.value),
              None if f.init is None else expr_key(f.init),
              block_key(f.combine),
              expr_key(f.combined),
              tuple(
                (expr_key(cy.value), None if cy.init is None else expr_key(cy.init), expr_key(cy.combined))
                for cy in f.carries
              ),
            )
            for f in bred.folds
          ),
          tuple(var_key(b) for b in bred.partials),
          tuple(tuple(var_key(pb) for pb in pbs) for pbs in bred.p_partials),
          None if bred.has_partials is None else var_key(bred.has_partials),
        )
      finally:
        for u in list(defined):
          if u not in saved_def:
            defined.pop(u, None)
    block_filter_key = None
    if s.block_filter is not None:
      bflt = s.block_filter
      saved_def = set(defined)
      try:
        defined[bflt.index.uid] = bflt.index
        for v_uid, v in defined_vars(bflt.body, into_parloops=True).items():
          defined[v_uid] = v
        block_filter_key = (
          bflt.mode,
          expr_key(bflt.n),
          bflt.tile_items,
          bflt.threads,
          block_key(bflt.body),
          expr_key(bflt.keep),
          var_key(bflt.starts),
          None if bflt.out is None else var_key(bflt.out),
        )
      finally:
        for u in list(defined):
          if u not in saved_def:
            defined.pop(u, None)
    block_scatter_key = None
    if s.block_scatter is not None:
      bsc = s.block_scatter
      saved_def = set(defined)
      try:
        for v in bsc.index:
          defined[v.uid] = v
        for v_uid, v in defined_vars(bsc.body, into_parloops=True).items():
          defined[v_uid] = v
        for u in bsc.updates:
          if u.fold is not None:
            for fv in (u.fold.a, u.fold.b, u.fold.result):
              defined[fv.uid] = fv
            for v_uid, v in defined_vars(u.fold.combine, into_parloops=True).items():
              defined[v_uid] = v
        block_scatter_key = (
          tuple(expr_key(d) for d in bsc.shape),
          expr_key(bsc.total),
          expr_key(bsc.nblocks),
          expr_key(bsc.dest_size),
          bsc.smem_bytes,
          bsc.max_bins,
          bsc.threads,
          block_key(bsc.body),
          None if bsc.where is None else expr_key(bsc.where),
          expr_key(bsc.target),
          tuple(
            (
              var_key(u.buf),
              u.op,
              expr_key(u.value),
              None if u.target is None else expr_key(u.target),
              expr_key(ident),
              None
              if u.fold is None
              else (
                u.fold.op,
                expr_key(u.fold.value),
                None if u.fold.init is None else expr_key(u.fold.init),
                block_key(u.fold.combine),
                expr_key(u.fold.combined),
              ),
            )
            for u, ident in zip(bsc.updates, bsc.identities, strict=True)
          ),
        )
      finally:
        for u in list(defined):
          if u not in saved_def:
            defined.pop(u, None)
    free_types = tuple(v.type for v in free)
    return (
      s.kind,
      free_types,
      body_key,
      owned_key,
      shared_key,
      monoid_key,
      warp_key,
      column_key,
      br_key,
      chained_key,
      block_reduce_key,
      block_filter_key,
      block_scatter_key,
    ), free

  def _analyze_parloop_scratch_hoist(
    self, s: ir.ParLoop, free: list[ir.Var]
  ) -> list[tuple[tuple[str, ...], ir.Alloc, str]]:
    """Find loop-invariant heap ``Alloc``s inside a CPU ``ParLoop`` chunk loop that can be
    allocated once per chunk before ``for (i = start; i < stop; ++i)`` and released once after."""
    non_empty = [st for st in s.body if not (isinstance(st, ir.ReleaseScope) and not st.scope.owned)]
    if len(non_empty) != 1 or not isinstance(non_empty[0], ir.ForRange):
      return []
    fl = non_empty[0]
    if (
      not isinstance(fl.start, ir.Var)
      or fl.start.uid != s.start.uid
      or not isinstance(fl.stop, ir.Var)
      or fl.stop.uid != s.stop.uid
      or not (isinstance(fl.step, ir.Const) and not isinstance(fl.step.value, bool) and fl.step.value == 1)
      or fl.reduction is not None
      or not fl.body
      or not isinstance(fl.body[-1], ir.ReleaseScope)
    ):
      return []
    end_scope = fl.body[-1].scope
    end_owned = {v.uid for v in end_scope.owned}
    if not end_owned:
      return []
    if any(isinstance(st, ir.ParLoop) for st in ir.walk_stmts(fl.body)):
      return []

    # Reject if any Break/Continue directly targets fl (outside nested loops).
    def _has_direct_jump(stmts: list[ir.Stmt]) -> bool:
      for st in stmts:
        if isinstance(st, (ir.Break, ir.Continue)):
          return True
        if isinstance(st, ir.If) and (_has_direct_jump(st.then) or _has_direct_jump(st.orelse)):
          return True
      return False

    if _has_direct_jump(fl.body):
      return []

    free_uids = {v.uid for v in free}
    scalar_def_counts: dict[int, int] = {}
    buf_alloc_counts: dict[int, int] = {}
    buf_assign_targets: set[int] = set()
    early_released_uids: set[int] = set()
    rtcall_buf_uids: set[int] = set()
    buf_edges: dict[int, set[int]] = {}
    buf_upward_reads: set[int] = set()

    # Collect per-statement buffer usage, aliasing, and release sites across fl.body[:-1].
    body_main = fl.body[:-1]
    for st in ir.walk_stmts(body_main):
      for v in ir.stmt_defs(st):
        if not isinstance(v.type, BufType):
          scalar_def_counts[v.uid] = scalar_def_counts.get(v.uid, 0) + 1
      if isinstance(st, ir.Alloc):
        buf_alloc_counts[st.var.uid] = buf_alloc_counts.get(st.var.uid, 0) + 1
      elif isinstance(st, ir.Assign) and isinstance(st.var.type, BufType):
        buf_assign_targets.add(st.var.uid)
        if isinstance(st.value, ir.Var):
          buf_edges.setdefault(st.value.uid, set()).add(st.var.uid)
      elif isinstance(st, ir.Release):
        early_released_uids.add(st.var.uid)
      elif isinstance(st, ir.ReleaseScope):
        for v in st.scope.owned:
          early_released_uids.add(v.uid)
      for e in ir.stmt_exprs(st):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.RtCall) and x.name not in _LINALG_RTCALLS:
            for arg in x.args:
              if isinstance(arg, ir.Var) and isinstance(arg.type, BufType):
                rtcall_buf_uids.add(arg.uid)

    # Identify safe `keep_*` owning vars: released inside body_main ONLY in a matched
    # `Release(u); Assign(u, rhs)` pair backed by an earlier unmatched `Incref(rhs)` in the
    # same straight-line block (either interleaved or batched), and released in end_scope.
    safe_keep_uids: set[int] = set()
    if early_released_uids:
      matched_rel_ids: set[int] = set()
      matched_assign_ids: set[int] = set()
      all_rel_by_uid: dict[int, list[int]] = {}
      all_assign_by_uid: dict[int, list[int]] = {}

      def _scan_keeps(stmts: list[ir.Stmt]) -> None:
        pending_increfs: dict[int, int] = {}
        for idx, st in enumerate(stmts):
          if isinstance(st, ir.Release):
            all_rel_by_uid.setdefault(st.var.uid, []).append(id(st))
            continue
          if isinstance(st, ir.Incref):
            if isinstance(st.buf, ir.Var):
              pending_increfs[st.buf.uid] = pending_increfs.get(st.buf.uid, 0) + 1
            continue
          if isinstance(st, ir.Assign) and isinstance(st.var.type, BufType):
            all_assign_by_uid.setdefault(st.var.uid, []).append(id(st))
            if (
              idx >= 1
              and isinstance(st.value, ir.Var)
              and isinstance(stmts[idx - 1], ir.Release)
              and stmts[idx - 1].var.uid == st.var.uid
              and pending_increfs.get(st.value.uid, 0) > 0
            ):
              pending_increfs[st.value.uid] -= 1
              matched_rel_ids.add(id(stmts[idx - 1]))
              matched_assign_ids.add(id(st))
            pending_increfs.pop(st.var.uid, None)
            continue
          if isinstance(st, (ir.If, ir.ForRange, ir.While, ir.Check, ir.Break, ir.Continue)):
            pending_increfs.clear()
          for sb in ir.sub_blocks(st):
            _scan_keeps(sb)

      _scan_keeps(body_main)
      for u in early_released_uids:
        rels = all_rel_by_uid.get(u, [])
        asgs = all_assign_by_uid.get(u, [])
        if (
          u in end_owned
          and rels
          and asgs
          and all(rid in matched_rel_ids for rid in rels)
          and all(aid in matched_assign_ids for aid in asgs)
        ):
          safe_keep_uids.add(u)

    unsafe_rel_uids = early_released_uids - safe_keep_uids

    # Check upward-exposed buffer reads in body_main (excluding free_uids & safe_keep_uids).
    def _collect_buf_upward(stmts: list[ir.Stmt], defd: set[int]) -> set[int]:
      reads: set[int] = set()
      d = set(defd)
      for st in stmts:
        if isinstance(st, ir.Assign) and isinstance(st.var.type, BufType):
          if isinstance(st.value, ir.Var) and st.value.uid not in d:
            reads.add(st.value.uid)
          d.add(st.var.uid)
          continue
        if isinstance(st, ir.Alloc):
          d.add(st.var.uid)
          continue
        if isinstance(st, ir.Store) and st.buf.uid not in d:
          reads.add(st.buf.uid)
        for e in ir.stmt_exprs(st):
          for x in ir.walk_expr(e):
            if isinstance(x, ir.Var) and isinstance(x.type, BufType) and x.uid not in d:
              reads.add(x.uid)
        if isinstance(st, ir.If):
          reads |= _collect_buf_upward(st.then, d)
          reads |= _collect_buf_upward(st.orelse, d)
        else:
          for sb in ir.sub_blocks(st):
            reads |= _collect_buf_upward(sb, d)
      return reads

    buf_upward_reads = _collect_buf_upward(body_main, set(free_uids))

    def _is_pure_inv_expr(e: ir.Expr, allowed_uids: set[int]) -> bool:
      for x in ir.walk_expr(e):
        if isinstance(x, (ir.Load, ir.Null)):
          return False
        if isinstance(x, ir.RtCall) and not x.pure:
          return False
        if isinstance(x, ir.Var):
          if isinstance(x.type, BufType) or x.uid not in allowed_uids:
            return False
      return True

    def _can_hoist_var(v: ir.Var) -> bool:
      u = v.uid
      if (
        u not in end_owned
        or u in self.stack_bufs
        or u in early_released_uids
        or u in buf_assign_targets
        or buf_alloc_counts.get(u, 0) != 1
      ):
        return False
      # BFS over all buffer vars that may alias v.
      seen: set[int] = {u}
      stack = [u]
      while stack:
        cur = stack.pop()
        if cur in rtcall_buf_uids or cur in unsafe_rel_uids or cur in free_uids:
          return False
        if cur != u and cur not in safe_keep_uids and cur in buf_upward_reads:
          return False
        for nxt in buf_edges.get(cur, ()):
          if nxt not in seen:
            seen.add(nxt)
            stack.append(nxt)
      return True

    hoisted: list[tuple[tuple[str, ...], ir.Alloc, str]] = []

    def _walk(stmts: list[ir.Stmt], guards: tuple[str, ...], inv_defs: dict[int, ir.Expr], seen_check: bool) -> bool:
      allowed = free_uids | set(inv_defs)
      for st in stmts:
        if isinstance(st, ir.Assign) and not isinstance(st.var.type, BufType):
          if scalar_def_counts.get(st.var.uid, 0) == 1 and _is_pure_inv_expr(st.value, allowed):
            inv_defs[st.var.uid] = subst_expr(st.value, inv_defs) if inv_defs else st.value
            allowed.add(st.var.uid)
          continue
        if isinstance(st, ir.Alloc):
          if not seen_check and not st.stack and _can_hoist_var(st.var) and _is_pure_inv_expr(st.count, allowed):
            cnt_inv = subst_expr(st.count, inv_defs) if inv_defs else st.count
            hoisted.append((guards, st, self.expr(cnt_inv)))
          continue
        if isinstance(st, ir.If):
          if not seen_check and _is_pure_inv_expr(st.cond, allowed):
            cond_inv = subst_expr(st.cond, inv_defs) if inv_defs else st.cond
            cond_c = self.expr(cond_inv)
            _walk(st.then, (*guards, f"({cond_c})"), dict(inv_defs), seen_check)
            _walk(st.orelse, (*guards, f"!({cond_c})"), dict(inv_defs), seen_check)
          if any(isinstance(x, ir.Check) for x in ir.walk_stmts([st])):
            seen_check = True
          continue
        if isinstance(st, ir.Check) or any(isinstance(x, ir.Check) for x in ir.walk_stmts([st])):
          seen_check = True
      return seen_check

    _walk(body_main, (), {}, False)
    return hoisted

  def par_loop(self, s: ir.ParLoop, out: list[str], indent: int) -> None:
    pad = "  " * indent
    k = len(self.kernels)
    defined = defined_vars(s.body, into_parloops=True)
    for v in (s.chunk, s.start, s.stop):
      defined[v.uid] = v
    ir_key, free = self.loop_signature(s, defined)
    info = KernelInfo(k, s, free)
    self.kernels.append(info)
    info.fields = [("rt", "ptr", None), ("total", "scalar", None), ("csize", "scalar", None)]
    for v in free:
      if isinstance(v.type, BufType):
        info.fields.append((v.name, "buf", v.type.elt))
      else:
        info.fields.append((v.name, "scalar", v.type))

    # Determine which free buffer pointers can soundly be marked PARAKEET_RESTRICT
    # under C99 §6.7.3.1: every written buffer must be proven disjoint from every
    # other free buffer; every read-only buffer must be proven disjoint from every
    # written buffer (read-only buffers may legally alias each other). Exclude any
    # buffer passed via its parakeet_buf* handle to an RtCall or CallSub.
    free_bufs = [v for v in free if isinstance(v.type, BufType)]
    restrict_uids: set[int] = set()
    if free_bufs:
      written_bufs: set[int] = set()
      rtcall_bufs: set[int] = set()
      for st in ir.walk_stmts(s.body):
        if isinstance(st, ir.Store):
          written_bufs.add(st.buf.uid)
        elif isinstance(st, ir.CallSub):
          for a in st.args:
            if isinstance(a, ir.Var) and isinstance(a.type, BufType):
              rtcall_bufs.add(a.uid)
          for o in st.outs:
            if isinstance(o.type, BufType):
              rtcall_bufs.add(o.uid)
        for e in ir.stmt_exprs(st):
          for x in ir.walk_expr(e):
            if isinstance(x, ir.RtCall):
              for a in x.args:
                if isinstance(a, ir.Var) and isinstance(a.type, BufType):
                  rtcall_bufs.add(a.uid)
                  if not x.pure:
                    written_bufs.add(a.uid)
      written_free = {v.uid for v in free_bufs if v.uid in written_bufs}
      distinct = self._parloop_distinct.get(id(s), frozenset())
      fresh = self.fresh_bufs
      tracked_aliased = self._tracked_aliased_bufs

      def _bufs_disjoint(u: int, w: int) -> bool:
        if u in fresh or w in fresh:
          return True
        mu = u if u in tracked_aliased else _EXT_BUF_SENTINEL
        mw = w if w in tracked_aliased else _EXT_BUF_SENTINEL
        if mu == mw:
          return False
        return ((mu, mw) if mu < mw else (mw, mu)) in distinct

      for v in free_bufs:
        uid = v.uid
        if uid in rtcall_bufs:
          continue
        if uid in written_free:
          if all(_bufs_disjoint(uid, b.uid) for b in free_bufs if b.uid != uid):
            restrict_uids.add(uid)
        else:
          if all(_bufs_disjoint(uid, w) for w in written_free):
            restrict_uids.add(uid)
    restrict_mask = tuple(v.uid in restrict_uids for v in free)
    cpu_ir_key = (*ir_key, restrict_mask)
    if self.nesting > 0:
      self._has_nested_parloop = True

    # device kernel (shared across structurally identical loops so repeated
    # transformer layers compile one GPU kernel instead of L copies!)
    on_device = False
    dev_shared = k
    if self.device is not None and not self.nesting:
      dev_shared = self.device_bodies.setdefault(ir_key, k)
      if dev_shared == k:
        on_device = self.device.add_kernel(info, self)
      else:
        info.device = self.kernels[dev_shared].device
        on_device = info.device is not None

    needs_st_blas = s.single_thread_blas or any(
      isinstance(e, ir.RtCall) and e.name in ("gemm", "gemm_acc")
      for st in ir.walk_stmts(s.body)
      for e in ir.stmt_exprs(st)
    )

    # Loops with the same IR structure and restrict provenance share one compiled body
    # (no C-text canonicalization or duplicate codegen). For GPU-eligible loops, defer
    # CPU fallback body emission and compilation until (and unless) runtime fallback fires.
    shared = self.bodies.setdefault(cpu_ir_key, k)
    if shared == k:
      ctx_lines = ["typedef struct {", "  parakeet_call* rt;", "  int64_t total;", "  int64_t csize;"]
      for v in free:
        if isinstance(v.type, BufType):
          ctx_lines.append(f"  parakeet_buf* {v.name}; {self.buf_ctype(v.type.elt)}* {v.name}_d;")
        else:
          ctx_lines.append(f"  {self.ctype(v.type)} {v.name};")
      ctx_lines.append(f"}} parakeet_ctx_{k};")
      ctx_lines.append("")
      context = "\n".join(ctx_lines)
      if on_device:
        self.functions.append(context)
        self.lazy_fallbacks[k] = (s, list(free), set(restrict_uids), context, needs_st_blas)
      else:
        signature, definition = self._emit_cpu_worker_body(k, s, free, defined, restrict_uids)
        self._emitted_cpu_bodies.add(k)
        self.worker_parts.append((k, context, signature, definition))
        self.functions.append(f"{context}\nstatic {signature} {definition}")
    elif not on_device and shared not in self._emitted_cpu_bodies:
      # Shared struct was originally created for a GPU-eligible loop; emit CPU body now.
      orig_s, orig_free, orig_restrict, orig_ctx, _ = self.lazy_fallbacks[shared]
      orig_def = defined_vars(orig_s.body, into_parloops=True)
      for v in (orig_s.chunk, orig_s.start, orig_s.stop):
        orig_def[v.uid] = v
      signature, definition = self._emit_cpu_worker_body(shared, orig_s, orig_free, orig_def, orig_restrict)
      self._emitted_cpu_bodies.add(shared)
      self.worker_parts.append((shared, orig_ctx, signature, definition))
      self.functions.append(f"static {signature} {definition}")
    fields = [v.name for v in self.kernels[shared].free]

    # launch site
    total, nchunks = self.expr(s.total), self.expr(s.nchunks)
    out.append(f"{pad}{{")
    out.append(f"{pad}  parakeet_ctx_{shared} c;")
    out.append(f"{pad}  c.rt = rt; c.total = {total};")
    out.append(f"{pad}  c.csize = ({nchunks}) > 0 ? (c.total + ({nchunks}) - 1) / ({nchunks}) : 0;")
    for name, v in zip(fields, free):
      if isinstance(v.type, BufType):
        if on_device:
          out.append(f"{pad}  c.{name} = {v.name};")
        elif self._needs_d(v.uid):
          out.append(f"{pad}  c.{name} = {v.name}; c.{name}_d = {v.name}_d;")
        else:
          ct = self.buf_ctype(v.type.elt)
          out.append(f"{pad}  c.{name} = {v.name}; c.{name}_d = ({ct}*)({v.name} ? {v.name}->data : NULL);")
      else:
        out.append(f"{pad}  c.{name} = {v.name};")
    if on_device:
      coop_gpu = (
        s.shared_tile is not None
        or s.monoidal_tile is not None
        or s.warp_reduce is not None
        or s.column_reduce is not None
        or s.block_resident is not None
        or s.chained_scan is not None
        or s.block_reduce is not None
        or s.block_filter is not None
        or s.block_scatter is not None
      )
      min_fn = "parakeet_device_min_coop" if coop_gpu else "parakeet_device_min"
      out.append(
        f"{pad}  if (rt->device && c.total >= {min_fn}(rt, {self.expr(s.work) if s.work is not None else 1}) && "
        f"((parakeet_device_fn)rt->device)({dev_shared}, &c, c.total, {nchunks}) == 0) rt->dev_live = 1;"
      )
      out.append(f"{pad}  else if (rt->device) {{ ((parakeet_device_fn)rt->device)(-9, &c, {shared}, {nchunks}); }}")
      out.append(f"{pad}  else {{ parakeet_fail(rt, -2, 0, 0, 0, 0); }}")
    else:
      launch = f"parakeet_parallel_for(rt, parakeet_body_{shared}, &c, {nchunks});"
      if needs_st_blas:
        launch = (
          f"int parakeet_st_blas = (({nchunks}) > 1 && rt->nthreads > 1 && rt->parfor); "
          f"if (parakeet_st_blas) parakeet_blas_single_thread_enter(rt); "
          f"{launch} "
          f"if (parakeet_st_blas) parakeet_blas_single_thread_exit(rt);"
        )
      sync = ""
      if self.device is not None and not self.nesting:
        # run on the CPU: sync only the specific buffers this loop touches
        inner_stmts = list(ir.walk_stmts(s.body))
        local_defs = set(defined_vars(s.body, into_parloops=True)) - {v.uid for v in free}
        prep = []
        self._emit_host_sync(inner_stmts, prep, "", local_defs)
        sync = " ".join(prep)
      elif not self.nesting:
        # Materialize any lazy-zero buffers before worker threads access them concurrently.
        lazy_prep = [
          f"if (PARAKEET_UNLIKELY({v.name} && ({v.name}->flags & PARAKEET_LAZY_ZERO))) parakeet_ensure_zero({v.name});"
          for v in free
          if isinstance(v.type, BufType)
        ]
        if lazy_prep:
          sync = " ".join(lazy_prep) + " "
      out.append(f"{pad}  {sync}{launch}")
    out.append(f"{pad}}}")
    self.label_used = True
    out.append(f"{pad}if (PARAKEET_UNLIKELY(rt->err_code)) goto {self.fail_label};")

  def _emit_cpu_worker_body(
    self,
    k: int,
    s: ir.ParLoop,
    free: list[ir.Var],
    defined: dict[int, ir.Var],
    restrict_uids: set[int],
  ) -> tuple[str, str]:
    signature = f"void parakeet_body_{k}(void* ctx_, int64_t {s.chunk.name})"
    lines = ["{"]
    lines.append(f"  parakeet_ctx_{k}* ctx = (parakeet_ctx_{k}*)ctx_;")
    lines.append("  parakeet_call* rt = ctx->rt;")
    for v in free:
      if isinstance(v.type, BufType):
        ct = self.buf_ctype(v.type.elt)
        rq = " PARAKEET_RESTRICT" if v.uid in restrict_uids else ""
        lines.append(f"  parakeet_buf* const {v.name} = ctx->{v.name}; {ct}*{rq} const {v.name}_d = ctx->{v.name}_d;")
      else:
        lines.append(f"  const {self.ctype(v.type)} {v.name} = ctx->{v.name};")
    saved_need_d = self._need_data_ptr
    self._need_data_ptr = None
    for _uid, v in sorted(defined.items()):
      if v is not s.chunk:
        self.declare(v, lines)
    saved = (self.fail_label, self.label_used)
    self.n_labels += 1
    self.fail_label, self.label_used = f"parakeet_fail_{self.n_labels}", False
    lines.append("  if (rt->err_code) return;")
    lines.append(f"  {s.start.name} = {s.chunk.name} * ctx->csize;")
    lines.append(f"  {s.stop.name} = {s.start.name} + ctx->csize;")
    lines.append(f"  if ({s.stop.name} > ctx->total) {s.stop.name} = ctx->total;")
    self.nesting += 1
    hoisted_scratch = self._analyze_parloop_scratch_hoist(s, free)
    try:
      if hoisted_scratch:
        self.label_used = True
        lines.append(f"  if ({s.start.name} < {s.stop.name}) {{")
        idx_h = 0
        while idx_h < len(hoisted_scratch):
          g_conds = hoisted_scratch[idx_h][0]
          group: list[tuple[ir.Alloc, str]] = []
          while idx_h < len(hoisted_scratch) and hoisted_scratch[idx_h][0] == g_conds:
            group.append((hoisted_scratch[idx_h][1], hoisted_scratch[idx_h][2]))
            idx_h += 1
          hpad = "      " if g_conds else "    "
          if g_conds:
            lines.append(f"    if ({' && '.join(g_conds)}) {{")
          for a_st, cnt_c in group:
            aname = a_st.var.name
            act = self.buf_ctype(a_st.var.type.elt)
            lines.append(f"{hpad}{aname} = parakeet_alloc(rt, {cnt_c}, sizeof({act}), 0);")
            lines.append(f"{hpad}if (PARAKEET_UNLIKELY(!{aname})) goto {self.fail_label};")
            lines.append(f"{hpad}{aname}_d = ({act}*){aname}->data;")
          if g_conds:
            lines.append("    }")
        saved_hoist = self._hoisted_scratch
        self._hoisted_scratch = {a_st.var.uid: (a_st, cnt_c) for _, a_st, cnt_c in hoisted_scratch}
        try:
          self.block(s.body, lines, 2)
        finally:
          self._hoisted_scratch = saved_hoist
        for _, a_st, _ in hoisted_scratch:
          lines.append(f"    parakeet_release(&{a_st.var.name});")
        lines.append("  }")
      else:
        self.block(s.body, lines, 1)
    finally:
      self.nesting -= 1
      self._need_data_ptr = saved_need_d
    lines.append("  return;")
    if self.label_used:
      lines.append(f"{self.fail_label}:")
      for v in owned_vars(s.body, s.scope):
        lines.append(f"  parakeet_release(&{v.name});")
      lines.append("  return;")
    lines.append("}")
    lines.append("")
    self.fail_label, self.label_used = saved
    return signature, "\n".join(lines)

  # ---- whole module --------------------------------------------------------

  def _analyze_device_temps(self) -> None:
    """Identify top-level non-escaping CUDA temporaries eligible for stack-allocated
    ``PARAKEET_DEV_ONLY`` slots (zero host ``posix_memalign``/``free``) and check whether
    the function's ``ParLoop`` sequence is statically graph-safe.

    Distinguishes truly memory-dependent control flow (``ir.Load`` / impure
    ``ir.RtCall`` / ``ir.While`` -> ``graph_safe = False``) from scalar/offset
    input parameter control flow (``ctrl_ia_slots`` / ``ctrl_fa_slots`` hashed
    into the CUDA Graph & arena ``call_key`` so graph capture remains 100% sound
    without disabling graphs when constant control scalars like ``n_heads`` are
    passed)."""
    fn = self.fn
    # Map each scalar input parameter and ArrayParam.offset to its ABI slot in ia/fa.
    i_pos, f_pos = HEADER_SLOTS, 0
    param_taint: dict[int, set[tuple[str, int]]] = {}
    for p in fn.params:
      if isinstance(p, ir.ArrayParam):
        param_taint[p.offset.uid] = {("i", i_pos + 2)}
        i_pos += 3 + len(p.shape) + (len(p.strides) if p.strides is not None else 0)
      elif isinstance(p, ir.Var) and not isinstance(p.type, BufType):
        if p.type.kind == "f":
          param_taint[p.uid] = {("f", f_pos)}
          f_pos += 1
        else:
          param_taint[p.uid] = {("i", i_pos)}
          i_pos += 1

    mem_dep_vars: set[int] = set()
    expr_cache: dict[int, tuple[bool, tuple[int, ...]]] = {}

    def _expr_scan(expr: ir.Expr) -> tuple[bool, tuple[int, ...]]:
      eid = id(expr)
      hit = expr_cache.get(eid)
      if hit is not None:
        return hit
      has_mem = False
      uids: list[int] = []
      for x in ir.walk_expr(expr):
        t = type(x)
        if t is ir.Var:
          uids.append(x.uid)  # type: ignore[union-attr]
        elif t is ir.Load:
          has_mem = True
        elif t is ir.RtCall and not x.pure and x.name != "num_chunks":  # type: ignore[union-attr]
          has_mem = True
      res = (has_mem, tuple(uids))
      expr_cache[eid] = res
      return res

    def _is_mem_dep(expr: ir.Expr) -> bool:
      has_mem, uids = _expr_scan(expr)
      return has_mem or any(u in mem_dep_vars for u in uids)

    def _param_deps(expr: ir.Expr) -> set[tuple[str, int]]:
      _, uids = _expr_scan(expr)
      out: set[tuple[str, int]] = set()
      for u in uids:
        t = param_taint.get(u)
        if t:
          out.update(t)
      return out

    def _add_taint(uid: int, is_mem: bool, pdeps: set[tuple[str, int]] | frozenset[tuple[str, int]]) -> bool:
      dirty = False
      if is_mem and uid not in mem_dep_vars:
        mem_dep_vars.add(uid)
        dirty = True
      if pdeps:
        cur = param_taint.get(uid)
        if cur is None:
          param_taint[uid] = set(pdeps)
          dirty = True
        elif not pdeps.issubset(cur):
          cur.update(pdeps)
          dirty = True
      return dirty

    def _prop_stmts(stmts: list[ir.Stmt], ctx_mem: bool, ctx_params: frozenset[tuple[str, int]]) -> bool:
      dirty = False
      for st in stmts:
        if isinstance(st, ir.ParLoop):
          continue
        if isinstance(st, ir.Assign):
          m = ctx_mem or _is_mem_dep(st.value)
          vp = _param_deps(st.value)
          p = (ctx_params | vp) if (ctx_params and vp) else (vp or ctx_params)
          if _add_taint(st.var.uid, m, p):
            dirty = True
        elif isinstance(st, ir.CallSub):
          sub = fn.subfunctions[st.sub_idx]
          for a, sp in zip(st.args, sub.params):
            if isinstance(sp, ir.Var):
              m = ctx_mem or _is_mem_dep(a)
              ap = _param_deps(a)
              p = (ctx_params | ap) if (ctx_params and ap) else (ap or ctx_params)
              if _add_taint(sp.uid, m, p):
                dirty = True
          for out_v, sr in zip(st.outs, sub.results):
            if isinstance(sr, ir.Var):
              m = ctx_mem or (sr.uid in mem_dep_vars)
              sr_p = param_taint.get(sr.uid)
              p = (ctx_params | sr_p) if (ctx_params and sr_p) else (sr_p or ctx_params)
              if _add_taint(out_v.uid, m, p):
                dirty = True
        elif isinstance(st, ir.If):
          c_mem = ctx_mem or _is_mem_dep(st.cond)
          c_p = _param_deps(st.cond)
          c_params = (ctx_params | c_p) if c_p else ctx_params
          if _prop_stmts(st.then, c_mem, c_params):
            dirty = True
          if _prop_stmts(st.orelse, c_mem, c_params):
            dirty = True
        elif isinstance(st, ir.ForRange):
          l_mem = ctx_mem or _is_mem_dep(st.start) or _is_mem_dep(st.stop) or _is_mem_dep(st.step)
          l_p = _param_deps(st.start) | _param_deps(st.stop) | _param_deps(st.step)
          l_params = (ctx_params | l_p) if l_p else ctx_params
          if _add_taint(st.var.uid, l_mem, l_params):
            dirty = True
          if _prop_stmts(st.body, l_mem, l_params):
            dirty = True
        elif isinstance(st, ir.While):
          if _prop_stmts(st.body, True, ctx_params):
            dirty = True
      return dirty

    all_bodies = [fn.body, *(sub.body for sub in fn.subfunctions)]
    changed = True
    while changed:
      changed = False
      for blk in all_bodies:
        if _prop_stmts(blk, False, frozenset()):
          changed = True

    def _stmt_has_dev_effect(st: ir.Stmt) -> bool:
      if isinstance(st, (ir.ParLoop, ir.Alloc, ir.Store)):
        return True
      for e in ir.stmt_exprs(st):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Load):
            return True
      return False

    sub_has_effect = [any(_stmt_has_dev_effect(s) for s in ir.walk_stmts(sub.body)) for sub in fn.subfunctions]
    eff_changed = True
    while eff_changed:
      eff_changed = False
      for idx, sub in enumerate(fn.subfunctions):
        if sub_has_effect[idx]:
          continue
        for s in ir.walk_stmts(sub.body):
          if isinstance(s, ir.CallSub) and sub_has_effect[s.sub_idx]:
            sub_has_effect[idx] = True
            eff_changed = True
            break

    def _has_dev_effect(stmts: list[ir.Stmt], *, count_loop_ctrl: bool = False) -> bool:
      for sub_s in ir.walk_stmts(stmts):
        if _stmt_has_dev_effect(sub_s):
          return True
        if count_loop_ctrl and isinstance(sub_s, (ir.Break, ir.Continue)):
          return True
        if isinstance(sub_s, ir.CallSub) and sub_has_effect[sub_s.sub_idx]:
          return True
      return False

    ctrl_slots: set[tuple[str, int]] = set()

    def _check_ctrl(stmts: list[ir.Stmt], *, in_dev_loop: bool = False) -> bool:
      for st in stmts:
        if isinstance(st, ir.While):
          if _has_dev_effect(st.body):
            return True
        elif isinstance(st, ir.ForRange):
          body_has_eff = _has_dev_effect(st.body)
          if body_has_eff:
            if _is_mem_dep(st.start) or _is_mem_dep(st.stop) or _is_mem_dep(st.step):
              return True
            ctrl_slots.update(_param_deps(st.start))
            ctrl_slots.update(_param_deps(st.stop))
            ctrl_slots.update(_param_deps(st.step))
          if _check_ctrl(st.body, in_dev_loop=in_dev_loop or body_has_eff):
            return True
        elif isinstance(st, ir.If):
          if _has_dev_effect(st.then + st.orelse, count_loop_ctrl=in_dev_loop):
            if _is_mem_dep(st.cond):
              return True
            ctrl_slots.update(_param_deps(st.cond))
          if _check_ctrl(st.then, in_dev_loop=in_dev_loop) or _check_ctrl(st.orelse, in_dev_loop=in_dev_loop):
            return True
        elif isinstance(st, ir.ParLoop):
          ctrl_slots.update(_param_deps(st.total))
          if st.work is not None:
            ctrl_slots.update(_param_deps(st.work))
        elif isinstance(st, ir.Alloc):
          ctrl_slots.update(_param_deps(st.count))
      return False

    unsafe = _check_ctrl(fn.body) or any(_check_ctrl(sub.body) for sub in fn.subfunctions)
    self.graph_safe = not unsafe
    if self.graph_safe:
      self.ctrl_ia_slots = tuple(sorted(slot for kind, slot in ctrl_slots if kind == "i"))
      self.ctrl_fa_slots = tuple(sorted(slot for kind, slot in ctrl_slots if kind == "f"))
    else:
      self.ctrl_ia_slots = ()
      self.ctrl_fa_slots = ()

    dev_name = getattr(getattr(self.device, "device", None), "name", None) or getattr(self.device, "name", None)
    if self.device is None or dev_name != "cuda":
      return

    def _collect_excluded(target_fn: ir.Function, *, exclude_results: bool = True) -> set[int]:
      excl: set[int] = set()
      res_uids: set[int] = set()
      for r in target_fn.results:
        if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
          res_uids.add(r.buf.uid)
        elif isinstance(r, ir.Var) and isinstance(r.type, BufType):
          res_uids.add(r.uid)
      if exclude_results:
        excl.update(res_uids)
      for s in ir.walk_stmts(target_fn.body):
        if isinstance(s, ir.Incref) and isinstance(s.buf, ir.Var):
          if exclude_results or s.buf.uid not in res_uids:
            excl.add(s.buf.uid)
        elif isinstance(s, ir.Assign) and isinstance(s.var.type, BufType):
          excl.add(s.var.uid)
          if isinstance(s.value, ir.Var):
            excl.add(s.value.uid)

      def _mark_host_touches(stmts: list[ir.Stmt]) -> None:
        for st in stmts:
          if isinstance(st, ir.ParLoop):
            if not self.device.eligible(st):
              for sub_s in ir.walk_stmts(st.body):
                if isinstance(sub_s, ir.Store):
                  excl.add(sub_s.buf.uid)
                for e in ir.stmt_exprs(sub_s):
                  for x in ir.walk_expr(e):
                    if isinstance(x, ir.Load):
                      excl.add(x.buf.uid)
                    elif isinstance(x, ir.Var) and isinstance(x.type, BufType):
                      excl.add(x.uid)
            continue
          if isinstance(st, ir.CallSub):
            continue
          if isinstance(st, ir.Store):
            excl.add(st.buf.uid)
          for e in ir.stmt_exprs(st):
            for x in ir.walk_expr(e):
              if isinstance(x, ir.Load):
                excl.add(x.buf.uid)
              elif isinstance(x, ir.RtCall) and not x.pure:
                if x.name == "argsort":
                  self.has_argsort = True
                  if self.device is not None and getattr(self.device, "supports_device_argsort", False):
                    continue
                for a in x.args:
                  if isinstance(a, ir.Var) and isinstance(a.type, BufType):
                    excl.add(a.uid)
          if isinstance(st, ir.If):
            _mark_host_touches(st.then)
            _mark_host_touches(st.orelse)
          elif isinstance(st, (ir.ForRange, ir.While)):
            _mark_host_touches(st.body)

      _mark_host_touches(target_fn.body)
      return excl

    # Analyze each subfunction's host-touched params first, then caller exclusions, so
    # subfunction-returned buffers that never escape or touch host in the caller can use
    # heap-header PARAKEET_DEV_ONLY slots (eliminating host posix_memalign/mmap/munmap!).
    sub_param_host_touched: list[set[int]] = []
    sub_nonres_excl: list[set[int]] = []
    sub_host_excl: list[set[int]] = []
    for sub in fn.subfunctions:
      s_excl = _collect_excluded(sub, exclude_results=True)
      h_excl = _collect_excluded(sub, exclude_results=False)
      sub_nonres_excl.append(s_excl)
      sub_host_excl.append(h_excl)
      touched_idx = {i for i, p in enumerate(sub.params) if isinstance(p, ir.Var) and p.uid in h_excl}
      sub_param_host_touched.append(touched_idx)

    # Exclude caller buffers that escape, are host-touched directly, or passed to a host-touched subfunction param
    excluded = _collect_excluded(fn, exclude_results=True)
    host_only_excluded = _collect_excluded(fn, exclude_results=False)
    for s in ir.walk_stmts(fn.body):
      if isinstance(s, ir.CallSub):
        touched = sub_param_host_touched[s.sub_idx]
        for i, a in enumerate(s.args):
          if i in touched and isinstance(a, ir.Var) and isinstance(a.type, BufType):
            excluded.add(a.uid)
            host_only_excluded.add(a.uid)

    # Record which external ArrayParams may be touched on the host so lazy DeviceArray
    # inputs materialize host memory before entry when needed.
    for pi, p in enumerate(fn.params):
      if isinstance(p, ir.ArrayParam) and p.buf.uid in host_only_excluded:
        self.host_param_indices.add(pi)

    # Identify top-level escaping output allocations written by a GPU-eligible
    # ParLoop and never touched on the host — eligible for zero-host-alloc parakeet_alloc_dev_out.
    res_buf_counts: dict[int, int] = {}
    res_buf_ok: set[int] = set()
    for r in fn.results:
      if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
        uid = r.buf.uid
        res_buf_counts[uid] = res_buf_counts.get(uid, 0) + 1
        if isinstance(r.offset, ir.Const) and int(r.offset.value) == 0:
          res_buf_ok.add(uid)
        else:
          res_buf_ok.discard(uid)
      elif isinstance(r, ir.Var) and isinstance(r.type, BufType):
        uid = r.uid
        res_buf_counts[uid] = res_buf_counts.get(uid, 0) + 1
    res_buf_uids = {uid for uid in res_buf_ok if res_buf_counts.get(uid, 0) == 1}
    dev_argsort = self.device is not None and getattr(self.device, "supports_device_argsort", False)
    gpu_written_uids: set[int] = set()
    for s in ir.walk_stmts(fn.body):
      if isinstance(s, ir.ParLoop) and self.device.eligible(s):
        for inner in ir.walk_stmts(s.body):
          if isinstance(inner, ir.Store):
            gpu_written_uids.add(inner.buf.uid)
        if s.monoidal_tile is not None:
          for ob in s.monoidal_tile.out_bufs.values():
            gpu_written_uids.add(ob.uid)
      elif dev_argsort:
        for e in ir.stmt_exprs(s):
          for x in ir.walk_expr(e):
            if isinstance(x, ir.RtCall) and x.name == "argsort" and len(x.args) >= 6:
              out_arg = x.args[5]
              if isinstance(out_arg, ir.Var) and isinstance(out_arg.type, BufType):
                gpu_written_uids.add(out_arg.uid)

    # Determine which subfunction result indices remain device-only across every CallSub site in fn
    sub_res_excluded: list[set[int]] = [set() for _ in fn.subfunctions]
    for s in ir.walk_stmts(fn.body):
      if isinstance(s, ir.CallSub):
        for k, ov in enumerate(s.outs):
          if isinstance(ov.type, BufType) and ov.uid in excluded:
            sub_res_excluded[s.sub_idx].add(k)

    self._sub_dev_slots = []
    self._sub_dev_heap_slots = []
    for sub_idx, sub in enumerate(fn.subfunctions):
      sub_excl = sub_nonres_excl[sub_idx]
      h_excl = sub_host_excl[sub_idx]
      res_idx_by_uid: dict[int, list[int]] = {}
      for k, r in enumerate(sub.results):
        if isinstance(r, ir.Var) and isinstance(r.type, BufType):
          res_idx_by_uid.setdefault(r.uid, []).append(k)
      sub_seen: dict[int, int] = {}
      for s in ir.walk_stmts(sub.body):
        if isinstance(s, ir.Alloc):
          sub_seen[s.var.uid] = sub_seen.get(s.var.uid, 0) + 1
      local_slots: dict[int, int] = {}
      heap_slots: dict[int, int] = {}
      lslot = 0
      for st in sub.body:
        if not (isinstance(st, ir.Alloc) and not st.stack and sub_seen.get(st.var.uid, 0) == 1):
          continue
        uid = st.var.uid
        if uid not in sub_excl:
          local_slots[uid] = lslot
          lslot += 1
        elif uid not in h_excl and uid in res_idx_by_uid:
          if all(k not in sub_res_excluded[sub_idx] for k in res_idx_by_uid[uid]):
            heap_slots[uid] = lslot
            lslot += 1
      self._sub_dev_slots.append(local_slots)
      self._sub_dev_heap_slots.append(heap_slots)

    # Assign contiguous slot IDs (0..N-1) to eligible single-execution Alloc statements and CallSub sites
    slot = 0
    seen_alloc: dict[int, int] = {}
    for s in ir.walk_stmts(fn.body):
      if isinstance(s, ir.Alloc):
        seen_alloc[s.var.uid] = seen_alloc.get(s.var.uid, 0) + 1

    # Track buffers copied/aliased into another buffer variable or incref'd so loop-local
    # stack headers (&v_s) can never outlive a single ForRange iteration.
    buf_aliased: set[int] = set()
    for s in ir.walk_stmts(fn.body):
      if isinstance(s, ir.Assign) and isinstance(s.var.type, BufType) and isinstance(s.value, ir.Var):
        buf_aliased.add(s.value.uid)
        buf_aliased.add(s.var.uid)
      elif isinstance(s, ir.Incref) and isinstance(s.buf, ir.Var):
        buf_aliased.add(s.buf.uid)

    def _collect_loop_owned(loop: ir.ForRange) -> set[int]:
      owned: set[int] = {v.uid for v in loop.scope.owned}
      for sub in ir.walk_stmts(loop.body):
        sc = getattr(sub, "scope", None)
        if isinstance(sc, ir.Scope):
          owned.update(v.uid for v in sc.owned)
      return owned

    def _has_host_loop_exit(stmts: list[ir.Stmt]) -> bool:
      for sub in stmts:
        if isinstance(sub, (ir.Break, ir.Continue)):
          return True
        if isinstance(sub, ir.If):
          if _has_host_loop_exit(sub.then) or _has_host_loop_exit(sub.orelse):
            return True
      return False

    def _collect_dev_allocs(stmts: list[ir.Stmt], *, loop_local: set[int] | None = None) -> None:
      nonlocal slot
      for st in stmts:
        if isinstance(st, ir.Alloc):
          in_loop_ok = loop_local is None or (st.var.uid in loop_local and st.var.uid not in buf_aliased)
          if (
            in_loop_ok
            and not st.stack
            and st.var.uid not in excluded
            and seen_alloc.get(st.var.uid, 0) == 1
            and slot < 2048
          ):
            if loop_local is not None and st.zero:
              # Give each zero-filled loop temporary its own allocation site
              # during graph replay. Reusing a single packed arena address
              # forces independent iterations to share the same workspace.
              self.dev_only_bufs[st.var.uid] = -1
            else:
              self.dev_only_bufs[st.var.uid] = slot
              slot += 1
          elif (
            not st.stack
            and st.var.uid in res_buf_uids
            and st.var.uid not in host_only_excluded
            and st.var.uid in gpu_written_uids
            and seen_alloc.get(st.var.uid, 0) == 1
          ):
            self.dev_out_bufs.add(st.var.uid)
        elif isinstance(st, ir.CallSub):
          if loop_local is not None:
            st.slot_base = -1
            continue
          n_local = len(self._sub_dev_slots[st.sub_idx]) + len(self._sub_dev_heap_slots[st.sub_idx])
          if n_local > 0 and slot + n_local <= 2048:
            st.slot_base = slot
            slot += n_local
          else:
            st.slot_base = -1
        elif isinstance(st, ir.If):
          if self.graph_safe and not _is_mem_dep(st.cond):
            _collect_dev_allocs(st.then, loop_local=loop_local)
            _collect_dev_allocs(st.orelse, loop_local=loop_local)
        elif isinstance(st, ir.ForRange):
          if (
            self.graph_safe
            and not _is_mem_dep(st.start)
            and not _is_mem_dep(st.stop)
            and not _is_mem_dep(st.step)
            and not _has_host_loop_exit(st.body)
          ):
            inner_owned = _collect_loop_owned(st)
            if loop_local is not None:
              inner_owned &= loop_local
            _collect_dev_allocs(st.body, loop_local=inner_owned)

    _collect_dev_allocs(fn.body)
    self._total_dev_slots = slot

  def call_sub(self, s: ir.CallSub, out: list[str], pad: str) -> None:
    self.label_used = True
    args = ["rt", str(s.slot_base)]
    for a in s.args:
      args.append(self.expr(a))
    for v in s.outs:
      args.append(f"&{v.name}")
    out.append(f"{pad}if (PARAKEET_UNLIKELY(parakeet_sub_{s.sub_idx}({', '.join(args)}))) goto {self.fail_label};")
    for v in s.outs:
      if isinstance(v.type, BufType) and self._needs_d(v.uid):
        ct = self.buf_ctype(v.type.elt)
        out.append(f"{pad}{v.name}_d = ({ct}*)({v.name} ? {v.name}->data : NULL);")

  def _emit_subfunction(self, sub_idx: int, sub: ir.Function) -> None:
    saved_fail = self.fail_label
    saved_in_sub = self._in_subfunction
    saved_dev = self.dev_only_bufs
    saved_dev_heap = self.dev_heap_bufs
    saved_need_d = self._need_data_ptr
    self.fail_label = f"parakeet_fail_sub_{sub_idx}"
    self._in_subfunction = True
    self.dev_only_bufs = self._sub_dev_slots[sub_idx] if sub_idx < len(self._sub_dev_slots) else {}
    self.dev_heap_bufs = self._sub_dev_heap_slots[sub_idx] if sub_idx < len(self._sub_dev_heap_slots) else {}
    self._need_data_ptr = self._compute_need_data_ptr(sub.body)
    try:
      sig_params = ["parakeet_call* rt", "int32_t parakeet_slot_base"]
      param_uids: set[int] = set()
      head: list[str] = []
      for p in sub.params:
        assert isinstance(p, ir.Var)
        param_uids.add(p.uid)
        if isinstance(p.type, BufType):
          ct = self.buf_ctype(p.type.elt)
          sig_params.append(f"parakeet_buf* {p.name}")
          if self._needs_d(p.uid):
            head.append(f"  {ct}* {p.name}_d = ({ct}*)({p.name} ? {p.name}->data : NULL);")
        else:
          sig_params.append(f"{self.ctype(p.type)} {p.name}")
      for k, r in enumerate(sub.results):
        assert isinstance(r, ir.Var)
        if isinstance(r.type, BufType):
          sig_params.append(f"parakeet_buf** parakeet_out_{k}")
        else:
          sig_params.append(f"{self.ctype(r.type)}* parakeet_out_{k}")

      for uid, v in sorted(defined_vars(sub.body).items()):
        if uid not in param_uids:
          self.declare(v, head)

      body: list[str] = []
      self.block(sub.body, body, 1)

      tail: list[str] = []
      tail.append(f"  if (PARAKEET_UNLIKELY(rt->err_code)) goto {self.fail_label};")
      local_alloc_uids: set[int] = set()
      for st in ir.walk_stmts(sub.body):
        if isinstance(st, ir.Alloc) and not st.stack:
          local_alloc_uids.add(st.var.uid)
        elif isinstance(st, ir.CallSub):
          for ov in st.outs:
            if isinstance(ov.type, BufType):
              local_alloc_uids.add(ov.uid)
      owned_uids = {v.uid for v in sub.scope.owned}
      transferred_uids: set[int] = set()
      for k, r in enumerate(sub.results):
        assert isinstance(r, ir.Var)
        if isinstance(r.type, BufType):
          if r.uid in local_alloc_uids and r.uid not in owned_uids and r.uid not in transferred_uids:
            transferred_uids.add(r.uid)
          else:
            tail.append(f"  if ({r.name}) parakeet_incref({r.name});")
        tail.append(f"  *parakeet_out_{k} = {r.name};")
      self.release_many(sub.scope.owned, tail, "  ")
      tail.append("  return 0;")
      tail.append(f"{self.fail_label}:")
      fail_owned = list(owned_vars(sub.body, sub.scope))
      released_uids = {v.uid for v in fail_owned}
      # Release locally allocated escaping BufType results on error (caller never receives them).
      for r in sub.results:
        if (
          isinstance(r, ir.Var)
          and isinstance(r.type, BufType)
          and r.uid in local_alloc_uids
          and r.uid not in released_uids
        ):
          fail_owned.append(r)
          released_uids.add(r.uid)
      self.release_many(fail_owned, tail, "  ")
      tail.append("  return 1;")

      fn_sig = f"static int32_t parakeet_sub_{sub_idx}({', '.join(sig_params)})"
      fn_src = [
        f"{fn_sig} {{",
        "  (void)parakeet_slot_base;",
        *head,
        *body,
        *tail,
        "}",
      ]
      self.sub_decls.append(f"{fn_sig};")
      self.sub_functions.append("\n".join(fn_src))
    finally:
      self.fail_label = saved_fail
      self._in_subfunction = saved_in_sub
      self.dev_only_bufs = saved_dev
      self.dev_heap_bufs = saved_dev_heap
      self._need_data_ptr = saved_need_d

  def _split_deferred_scalar_postlude(self, fn: ir.Function):
    """Split a pure host-scalar tail postlude (e.g. summing tiny GPU partial-reduction
    buffers for a scalar loss output) into ``parakeet_finish`` so ``parakeet_entry`` can
    launch GPU work asynchronously and overlap Python output decoding behind the GPU."""
    if self.device is None:
      return fn.body, [], [], []
    arr_res = [r for r in fn.results if isinstance(r, ir.ArrayResult)]
    sc_res = [r for r in fn.results if not isinstance(r, ir.ArrayResult)]
    if len(arr_res) < 2 or not sc_res:
      return fn.body, [], [], []

    bad_types = (
      ir.ParLoop,
      ir.CallSub,
      ir.Alloc,
      ir.Store,
      ir.IndexScatter,
      ir.Incref,
      ir.Check,
      ir.ReleaseScope,
      ir.While,
      ir.RtCall,
    )

    def _stmt_ok(st: ir.Stmt) -> bool:
      return not any(isinstance(sub, bad_types) for sub in ir.walk_stmts([st]))

    # Trailing Increfs on exported array results stay in parakeet_entry while the
    # pure host-scalar tail immediately preceding them moves into parakeet_finish.
    end_core = len(fn.body)
    while end_core > 0 and isinstance(fn.body[end_core - 1], ir.Incref):
      end_core -= 1
    trailing_increfs = fn.body[end_core:]
    incref_uids = {st.buf.uid for st in trailing_increfs}

    cut = end_core
    while cut > 0 and _stmt_ok(fn.body[cut - 1]):
      cut -= 1
    post = fn.body[cut:end_core]
    if not post:
      return fn.body, [], [], []
    # Only split if post actually reads a buffer (which triggers PARAKEET_DEV_SYNC_READ)
    has_load = any(
      isinstance(x, ir.Load) for st in ir.walk_stmts(post) for e in ir.stmt_exprs(st) for x in ir.walk_expr(e)
    )
    if not has_load:
      return fn.body, [], [], []

    post_defs = {st.var.uid for st in ir.walk_stmts(post) if isinstance(st, (ir.Assign, ir.ForRange))}
    post_released = {st.var.uid for st in ir.walk_stmts(post) if isinstance(st, ir.Release)}
    # No ArrayResult or trailing Incref may depend on anything defined or released in post
    arr_used: set[int] = set(incref_uids)
    for r in arr_res:
      for e in (r.buf, r.offset, *r.shape, *r.strides):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var):
            arr_used.add(x.uid)
    if (post_defs | post_released) & arr_used:
      return fn.body, [], [], []

    # Collect all vars used in post or in scalar results that depend on post_defs
    deferred_sc_used: set[int] = set()
    for r in sc_res:
      r_uids = {x.uid for x in ir.walk_expr(r) if isinstance(x, ir.Var)}
      if r_uids & post_defs:
        deferred_sc_used |= r_uids
    if not deferred_sc_used:
      return fn.body, [], [], []

    used_in_post: dict[int, ir.Var] = {}
    for st in ir.walk_stmts(post):
      if isinstance(st, ir.Release):
        used_in_post[st.var.uid] = st.var
      for e in ir.stmt_exprs(st):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var):
            used_in_post[x.uid] = x
    for r in sc_res:
      r_vars = [x for x in ir.walk_expr(r) if isinstance(x, ir.Var)]
      if any(x.uid in post_defs for x in r_vars):
        for x in r_vars:
          used_in_post[x.uid] = x

    ext_buf_uids = {p.buf.uid for p in fn.params if isinstance(p, ir.ArrayParam)}

    free_vars: list[ir.Var] = []
    for uid, v in sorted(used_in_post.items()):
      if uid in post_defs:
        continue
      if isinstance(v.type, BufType):
        # External array headers and stack buffers live on parakeet_entry's stack; decline if post reads one.
        if uid in ext_buf_uids or uid in self.stack_bufs:
          return fn.body, [], [], []
      free_vars.append(v)

    post_owned = [v for v in fn.scope.owned if v.uid in used_in_post]
    return fn.body[:cut] + trailing_increfs, post, free_vars, post_owned

  def module(self) -> str:
    fn = self.fn
    self._var_read_counts = {}
    for fobj in (fn, *fn.subfunctions):
      self._count_stmt_var_reads(fobj.body, self._var_read_counts)
      for r in fobj.results:
        rexprs = (r.buf, r.offset, *r.shape, *r.strides) if isinstance(r, ir.ArrayResult) else (r,)
        for e in rexprs:
          for x in ir.walk_expr(e):
            if isinstance(x, ir.Var):
              self._var_read_counts[x.uid] = self._var_read_counts.get(x.uid, 0) + 1
    self._analyze_device_temps()
    # which nchunks variables belong to which loop (for heavy / work / device hints)
    for blk in (fn.body, *(sub.body for sub in fn.subfunctions)):
      for s in ir.walk_stmts(blk):
        if isinstance(s, ir.ParLoop) and isinstance(s.nchunks, ir.Var):
          on_device = self.device is not None and self.device.eligible(s)
          self.loop_info[s.nchunks.uid] = (s.heavy, on_device, s.work)

    for sub_idx, sub in enumerate(fn.subfunctions):
      self._emit_subfunction(sub_idx, sub)

    main_body, post_stmts, post_free_vars, post_owned = self._split_deferred_scalar_postlude(fn)
    self.has_finish = bool(post_stmts)
    post_defs = (
      {st.var.uid for st in ir.walk_stmts(post_stmts) if isinstance(st, (ir.Assign, ir.ForRange))}
      if post_stmts
      else set()
    )
    post_owned_uids = {v.uid for v in post_owned}

    self._need_data_ptr = self._compute_need_data_ptr(main_body)
    body: list[str] = []
    self.fail_label = "parakeet_fail_0"
    self.block(main_body, body, 1)

    head: list[str] = []
    # Wide parameter-unpacking or huge dispatch wrappers trigger expensive -O3
    # register allocation/GVN in the C compiler; skip optimizing parakeet_entry
    # itself when it has no direct CPU inner loops (all heavy loops live in GPU
    # kernels, outlined parakeet_sub_* functions, or separate parakeet_body_* workers).
    main_has_loops = _entry_has_cpu_loops(fn.body, self.loop_info)
    entry_noopt = (
      config.opt_level > 0
      and ((len(fn.subfunctions) > 0 and len(fn.params) > 48) or len(body) > 500)
      and not main_has_loops
    )
    if entry_noopt:
      head.append("#if defined(__clang__)")
      head.append("#pragma clang optimize off")
      head.append("#elif defined(__GNUC__)")
      head.append('__attribute__((optimize("O0")))')
      head.append("#endif")
    head.append(
      "PARAKEET_EXPORT int32_t parakeet_entry(const int64_t* ia, const double* fa, int64_t* io, double* fo, int64_t* eo) {"
    )
    head.append("  parakeet_call rt_; parakeet_call* rt = &rt_;")
    head.append("  memset(rt, 0, sizeof(parakeet_call));")
    head.append("  rt->nthreads = ia[0]; rt->grain = ia[1];")
    head.append("  rt->parfor = (void*)(intptr_t)ia[2]; rt->device = (void*)(intptr_t)ia[3];")
    head.append("  rt->gpu_min = ia[4]; rt->rng_key = (uint64_t)ia[5]; rt->device_chunks = ia[6];")
    head.append("  rt->blas = ia[7]; rt->gemm[0] = (void*)(intptr_t)ia[8]; rt->gemm[1] = (void*)(intptr_t)ia[9];")
    # Loops and mixed workloads benefit from one BLAS scope for the entire
    # entry. Straight-line products can reuse an already matching BLAS pool.
    entry_st_blas = self.device is None and any(
      (isinstance(st, ir.ParLoop) and st.single_thread_blas)
      or any(isinstance(ex, ir.RtCall) and ex.name == "gemm" for e in ir.stmt_exprs(st) for ex in ir.walk_expr(e))
      for blk in (fn.body, *(sub.body for sub in fn.subfunctions))
      for st in ir.walk_stmts(blk)
    )
    if entry_st_blas and not fn.subfunctions:
      entry_st_blas = any(isinstance(st, (ir.ParLoop, ir.While, ir.ForRange)) for st in ir.walk_stmts(fn.body))
    head.append(
      "  rt->dev_live = ia[10] & 1; rt->dev_out_ok = (ia[10] & 2) ? 1 : 0; rt->blas_ctrl = (void*)(intptr_t)ia[11];"
    )
    if entry_st_blas:
      head.append("  int parakeet_st_blas = (rt->nthreads > 1 && rt->parfor != NULL && rt->blas_ctrl != NULL);")
      head.append("  if (parakeet_st_blas) parakeet_blas_single_thread_enter(rt);")
    i_pos, f_pos = HEADER_SLOTS, 0
    ext: list[str] = []
    param_uids: set[int] = set()
    self.params_plan: list[tuple] = []
    for p in fn.params:
      if isinstance(p, ir.ArrayParam):
        elt = p.buf.type.elt
        ct = self.buf_ctype(elt)
        name = p.buf.name
        head.append(
          f"  parakeet_buf {name}_ext = {{ (void*)(intptr_t)ia[{i_pos}], ia[{i_pos + 1}], 1, PARAKEET_EXTERNAL }};"
        )
        if self._needs_d(p.buf.uid):
          head.append(f"  parakeet_buf* {name} = &{name}_ext; {ct}* {name}_d = ({ct}*){name}_ext.data;")
        else:
          head.append(f"  parakeet_buf* {name} = &{name}_ext;")
        head.append(f"  int64_t {p.offset.name} = ia[{i_pos + 2}];")
        i_pos += 3
        for v in p.shape:
          head.append(f"  int64_t {v.name} = ia[{i_pos}];")
          i_pos += 1
        if p.strides is not None:
          for v in p.strides:
            head.append(f"  int64_t {v.name} = ia[{i_pos}];")
            i_pos += 1
        ext.append(f"&{name}_ext")
        for v in (p.buf, p.offset, *p.shape, *(p.strides or ())):
          param_uids.add(v.uid)
        self.params_plan.append(("a", elt, len(p.shape), p.stride_axes, p))
      else:
        t = p.type
        ct = self.ctype(t)
        if t.kind == "f":
          head.append(f"  {ct} {p.name} = ({ct}){self.pack(f'fa[{f_pos}]', t)};")
          f_pos += 1
        elif t.kind == "b":
          head.append(f"  bool {p.name} = ia[{i_pos}] != 0;")
          i_pos += 1
        else:
          head.append(f"  {ct} {p.name} = ({ct})ia[{i_pos}];")
          i_pos += 1
        param_uids.add(p.uid)
        self.params_plan.append(("s", t))
    self.n_ia, self.n_fa = i_pos, f_pos
    head.append(f"  parakeet_buf* parakeet_exts[{max(len(ext), 1)}] = {{ {', '.join(ext) if ext else 'NULL'} }};")
    for uid, v in sorted(defined_vars(main_body).items()):
      if uid not in param_uids:
        self.declare(v, head)

    tail: list[str] = []
    o_pos, fo_pos = 0, 0
    self.results_plan: list[tuple] = []
    deferred_sc_emits: list[tuple[ir.Expr, ScalarType, int]] = []
    for r in fn.results:
      if isinstance(r, ir.ArrayResult):
        rank = len(r.shape)
        tail.append(f"  parakeet_export(rt, {self.expr(r.buf)}, parakeet_exts, {len(ext)}, io + {o_pos});")
        tail.append(f"  io[{o_pos + 3}] = {self.expr(r.offset)};")
        for j, d in enumerate(r.shape):
          tail.append(f"  io[{o_pos + 4 + j}] = {self.expr(d)};")
        for j, d in enumerate(r.strides):
          tail.append(f"  io[{o_pos + 4 + rank + j}] = {self.expr(d)};")
        self.results_plan.append(("a", r.elt, rank, o_pos))
        o_pos += 4 + 2 * rank
      else:
        t: ScalarType = r.type  # type: ignore[assignment]
        is_def_sc = bool(post_defs) and any(x.uid in post_defs for x in ir.walk_expr(r) if isinstance(x, ir.Var))
        if t.kind == "f":
          if is_def_sc:
            deferred_sc_emits.append((r, t, fo_pos))
          else:
            tail.append(f"  fo[{fo_pos}] = (double)({self.unpack(self.expr(r), t)});")
          self.results_plan.append(("s", t, fo_pos))
          fo_pos += 1
        else:
          if is_def_sc:
            deferred_sc_emits.append((r, t, o_pos))
          else:
            tail.append(f"  io[{o_pos}] = (int64_t)({self.expr(r)});")
          self.results_plan.append(("s", t, o_pos))
          o_pos += 1

    post_save_slots: list[tuple[ir.Var, str, int]] = []
    dev_live_slot = -1
    if self.has_finish:
      dev_live_slot = o_pos
      tail.append(f"  io[{dev_live_slot}] = rt->dev_live;")
      o_pos += 1
      for v in post_free_vars:
        if isinstance(v.type, BufType):
          tail.append(f"  io[{o_pos}] = (int64_t)(intptr_t){v.name};")
          post_save_slots.append((v, "i", o_pos))
          o_pos += 1
        elif v.type.kind == "f":
          tail.append(f"  fo[{fo_pos}] = (double)({self.unpack(v.name, v.type)});")
          post_save_slots.append((v, "f", fo_pos))
          fo_pos += 1
        else:
          tail.append(f"  io[{o_pos}] = (int64_t)({v.name});")
          post_save_slots.append((v, "i", o_pos))
          o_pos += 1

    self.n_io, self.n_fo = o_pos, fo_pos
    tail.append("  if (PARAKEET_UNLIKELY(rt->err_code)) goto parakeet_fail_0;")
    self.release_many([v for v in fn.scope.owned if v.uid not in post_owned_uids], tail, "  ")
    if self.device is not None:
      tail.append("  if (PARAKEET_UNLIKELY(rt->dev_live)) parakeet_dev_submit(rt);")
    if entry_st_blas:
      tail.append("  if (parakeet_st_blas) parakeet_blas_single_thread_exit(rt);")
    tail.append("  return 0;")
    tail.append("parakeet_fail_0:")
    self.release_many(owned_vars(fn.body, fn.scope), tail, "  ")
    if entry_st_blas:
      tail.append("  if (parakeet_st_blas) parakeet_blas_single_thread_exit(rt);")
    tail.append("  eo[0] = rt->err_id;")
    tail.append("  eo[1] = rt->err_args[0]; eo[2] = rt->err_args[1]; eo[3] = rt->err_args[2]; eo[4] = rt->err_args[3];")
    tail.append("  return 1;")
    tail.append("}")
    if entry_noopt:
      tail.append("#if defined(__clang__)")
      tail.append("#pragma clang optimize on")
      tail.append("#endif")

    self._need_data_ptr = None
    finish_fn: list[str] = []
    if self.has_finish:
      finish_fn.append("PARAKEET_EXPORT int32_t parakeet_finish(const int64_t* ia, int64_t* io, double* fo) {")
      finish_fn.append("  parakeet_call rt_; parakeet_call* rt = &rt_;")
      finish_fn.append("  memset(rt, 0, sizeof(parakeet_call));")
      finish_fn.append("  rt->nthreads = ia[0]; rt->grain = ia[1];")
      finish_fn.append("  rt->parfor = (void*)(intptr_t)ia[2]; rt->device = (void*)(intptr_t)ia[3];")
      finish_fn.append("  rt->gpu_min = ia[4]; rt->rng_key = (uint64_t)ia[5]; rt->device_chunks = ia[6];")
      finish_fn.append(f"  rt->dev_live = (int)io[{dev_live_slot}]; rt->blas_ctrl = (void*)(intptr_t)ia[11];")
      for v, kind, slot in post_save_slots:
        if isinstance(v.type, BufType):
          ct = self.buf_ctype(v.type.elt)
          finish_fn.append(f"  parakeet_buf* {v.name} = (parakeet_buf*)(intptr_t)io[{slot}];")
          finish_fn.append(f"  {ct}* {v.name}_d = {v.name} ? ({ct}*){v.name}->data : NULL;")
        elif kind == "f":
          ct = self.ctype(v.type)
          finish_fn.append(f"  {ct} {v.name} = ({ct}){self.pack(f'fo[{slot}]', v.type)};")
        elif v.type.kind == "b":
          finish_fn.append(f"  bool {v.name} = io[{slot}] != 0;")
        else:
          ct = self.ctype(v.type)
          finish_fn.append(f"  {ct} {v.name} = ({ct})io[{slot}];")
      free_uids_fin = {v.uid for v, _, _ in post_save_slots}
      for uid, v in sorted(defined_vars(post_stmts).items()):
        if uid not in free_uids_fin:
          self.declare(v, finish_fn)
      self.block(post_stmts, finish_fn, 1)
      for r, t, slot in deferred_sc_emits:
        if t.kind == "f":
          finish_fn.append(f"  fo[{slot}] = (double)({self.unpack(self.expr(r), t)});")
        else:
          finish_fn.append(f"  io[{slot}] = (int64_t)({self.expr(r)});")
      for v in post_owned:
        self.release(v, finish_fn, "  ")
      finish_fn.append("  return rt->err_code;")
      finish_fn.append("}")

    loc = fn.loc.short() if fn.loc else fn.name
    entry = [*self.sub_decls, *self.sub_functions, *head, *body, *tail, *finish_fn, ""]
    entry_has_loops = main_has_loops or any(_entry_has_cpu_loops(sub.body, self.loop_info) for sub in fn.subfunctions)
    self.has_host_loops = entry_has_loops or any(k.device is None for k in self.kernels)
    # Split CPU modules into a cold (-O0) or hot (-O3) entry/subfunction unit plus
    # alpha-canonical, content-addressed per-worker .o objects compiled in parallel
    # at full -O3 -march=native whenever separating entry orchestration, parallelizing
    # non-trivial multi-worker -O3 codegen, or reusing already-cached worker objects
    # pays back the single link step.
    entry_bytes = sum(len(x) for x in body) + sum(len(s) for s in self.sub_functions)
    self.entry_bytes = entry_bytes
    total_worker_bytes = sum(len(defn) for _, _, _, defn in self.worker_parts)
    cold_large_entry = not entry_has_loops and len(self.worker_parts) >= 1 and entry_bytes >= 8 * 1024
    single_cached_candidate = not entry_has_loops and len(self.worker_parts) == 1 and total_worker_bytes >= 4 * 1024
    if (
      self.device is None
      and not self._has_nested_parloop
      and config.opt_level > 0
      and config.num_threads > 1
      and (cold_large_entry or single_cached_candidate or len(self.worker_parts) >= 2)
    ):
      entry_decls: list[str] = []
      worker_specs: list[tuple[str, str]] = []
      for wk, context, signature, definition in self.worker_parts:
        sym, wsrc = _canonicalize_cpu_worker(wk, context, signature, definition)
        entry_decls.append(context)
        entry_decls.append(f'extern void {sym}(void*, int64_t) __attribute__((visibility("hidden")));')
        entry_decls.append(f"#define parakeet_body_{wk} {sym}")
        worker_specs.append((sym, wsrc))
      has_cached = toolchain.has_cached_worker([sym for sym, _ in worker_specs], uses_gemm=self.uses_gemm)
      if cold_large_entry or has_cached or (len(self.worker_parts) >= 2 and total_worker_bytes >= 4 * 1024):
        self.entry_unit = "\n".join([*entry_decls, *entry])
        self.worker_specs = worker_specs
        self.entry_opt_level = 0 if (not entry_has_loops and config.opt_level > 0) else None
    parts = [f"/* Generated by Parakeet from {loc} */", PRELUDE, *self.functions, *entry]
    return "\n".join(parts)


def _compile_lazy_cpu_fallback_worker(
  shared_idx: int,
  recipe: tuple[ir.ParLoop, list[ir.Var], set[int], str, bool],
  errors_list: list,
  stack_bufs: dict[int, int],
) -> tuple[ctypes.CDLL, object, int]:
  """Compile a single deferred CPU fallback worker for GPU-eligible loop ``shared_idx``
  at full host optimization (only invoked if runtime actually falls back to CPU)."""
  s, free, restrict_uids, context, needs_st_blas = recipe
  dummy_fn = ir.Function(f"fallback_{shared_idx}", [], [], [], ir.Scope("function"))
  em = HostEmitter(dummy_fn, device=None)
  em.errors = errors_list  # append any ir.Check error IDs directly into the parent CModule's error table
  em.stack_bufs = dict(stack_bufs)
  em._var_read_counts = {}
  em._count_stmt_var_reads(s.body, em._var_read_counts)
  defined = defined_vars(s.body, into_parloops=True)
  for v in (s.chunk, s.start, s.stop):
    defined[v.uid] = v
  signature, definition = em._emit_cpu_worker_body(shared_idx, s, free, defined, restrict_uids)

  # Build host_prep (materialize PARAKEET_DEV_ONLY + refresh _d pointers from buf->data) + per-buffer sync
  inner_stmts = list(ir.walk_stmts(s.body))
  local_defs = set(defined) - {v.uid for v in free}
  writes: dict[int, ir.Var] = {}
  reads: dict[int, ir.Var] = {}
  for st in inner_stmts:
    if isinstance(st, ir.Store) and st.buf.uid not in local_defs:
      writes[st.buf.uid] = st.buf
    for e in ir.stmt_exprs(st):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and x.buf.uid not in local_defs:
          reads[x.buf.uid] = x.buf
        elif isinstance(x, ir.RtCall) and not x.pure and x.name != "argsort":
          for arg in x.args:
            if isinstance(arg, ir.Var) and isinstance(arg.type, BufType) and arg.uid not in local_defs:
              writes[arg.uid] = arg

  exec_lines = [
    "PARAKEET_EXPORT int32_t parakeet_fallback_exec(void* ctx_, int64_t nchunks) {",
    f"  parakeet_ctx_{shared_idx}* c = (parakeet_ctx_{shared_idx}*)ctx_;",
    "  parakeet_call* rt = c->rt;",
  ]
  for v in free:
    if isinstance(v.type, BufType):
      ct = em.buf_ctype(v.type.elt)
      exec_lines.append(
        f"  if (c->{v.name}) {{ "
        f"if (PARAKEET_UNLIKELY(c->{v.name}->flags & PARAKEET_DEV_ONLY)) parakeet_ensure_host(rt, c->{v.name}); "
        f"c->{v.name}_d = ({ct}*)c->{v.name}->data; }}"
      )
  for uid, b in reads.items():
    if uid not in writes:
      exec_lines.append(f"  PARAKEET_DEV_SYNC_READ(rt, c->{b.name});")
  for b in writes.values():
    exec_lines.append(f"  PARAKEET_DEV_SYNC_WRITE(rt, c->{b.name});")
    exec_lines.append(f"  if (c->{b.name}) c->{b.name}->flags &= ~PARAKEET_UNTOUCHED;")
  for v in free:
    if isinstance(v.type, BufType):
      ct = em.buf_ctype(v.type.elt)
      exec_lines.append(f"  if (c->{v.name}) c->{v.name}_d = ({ct}*)c->{v.name}->data;")
  if needs_st_blas:
    exec_lines.append("  int parakeet_st_blas = (nchunks > 1 && rt->nthreads > 1 && rt->parfor);")
    exec_lines.append("  if (parakeet_st_blas) parakeet_blas_single_thread_enter(rt);")
  exec_lines.append(f"  parakeet_parallel_for(rt, parakeet_body_{shared_idx}, c, nchunks);")
  if needs_st_blas:
    exec_lines.append("  if (parakeet_st_blas) parakeet_blas_single_thread_exit(rt);")
  exec_lines.append("  return rt->err_code ? 1 : 0;")
  exec_lines.append("}")
  src = "\n".join([PRELUDE, context, f"static {signature} {definition}", *exec_lines, ""])
  path = toolchain.compile_shared(src, tag="fb", prelude=PRELUDE, uses_gemm=em.uses_gemm, uses_linalg=em.uses_linalg)
  lib = toolchain.load(path)
  fn = lib.parakeet_fallback_exec
  fn.restype = ctypes.c_int32
  fn.argtypes = [ctypes.c_void_p, ctypes.c_int64]
  fn_addr = ctypes.cast(fn, ctypes.c_void_p).value or 0
  return lib, fn, fn_addr


class CModule:
  """A compiled specialization: native entry point plus calling metadata."""

  def __init__(
    self,
    fn: ir.Function,
    device=None,
    *,
    namespace: str = "user",
    output_path=None,
    meta_builder=None,
  ):
    emitter = HostEmitter(fn, device)
    raw_source = emitter.module()
    self._source: str | None = raw_source
    self._lazy_source_fn = None
    self._lazy_fallback_loader = None
    if config.print_code:
      print(raw_source)
    compile_source = raw_source
    compile_entry_unit = emitter.entry_unit
    effective_output_path = output_path
    self.embedded_meta_written = False
    if meta_builder is not None:
      meta_bytes = meta_builder(emitter)
      if meta_bytes:
        from .spec_cache import format_embedded_meta_c

        meta_c = format_embedded_meta_c(meta_bytes)
        compile_source = raw_source + meta_c
        if compile_entry_unit is not None:
          compile_entry_unit = compile_entry_unit + meta_c
        self.embedded_meta_written = True
      else:
        effective_output_path = None
    if (
      config.opt_level > 0
      and not emitter.has_host_loops
      and (
        device is not None
        or emitter.uses_gemm
        or emitter.has_argsort
        or emitter.uses_linalg
        or emitter.entry_bytes >= 8 * 1024
      )
    ):
      # Preserve full host optimization when real CPU loops execute on the host (#601);
      # loop-free GPU host wrappers and pure BLAS/GEMV/argsort/linalg/large dispatch
      # CPU wrappers only unpack ABI slots and invoke -O3 runtime/device kernels, so
      # compiling them at -O0 shares one single -O0 PCH across all dispatch wrappers.
      gpu_opt = 0
    else:
      gpu_opt = None
    self.path = toolchain.compile_shared(
      compile_source,
      opt_level=gpu_opt,
      prelude=PRELUDE,
      units=emitter.build_units,
      uses_gemm=emitter.uses_gemm,
      uses_linalg=emitter.uses_linalg,
      entry_unit=compile_entry_unit,
      worker_specs=emitter.worker_specs,
      entry_opt_level=emitter.entry_opt_level,
      namespace=namespace,
      output_path=effective_output_path,
    )
    self.lib = toolchain.load(self.path)
    self.entry = self.lib.parakeet_entry
    self.entry.restype = ctypes.c_int32
    self.entry.argtypes = [ctypes.c_void_p] * 5
    if emitter.has_finish:
      self.finish = self.lib.parakeet_finish
      self.finish.restype = ctypes.c_int32
      self.finish.argtypes = [ctypes.c_void_p] * 3
    else:
      self.finish = None
    self.decref = self.lib.parakeet_decref
    self.decref.restype = None
    self.decref.argtypes = [ctypes.c_void_p]
    self.errors = emitter.errors
    self.params_plan = emitter.params_plan
    self.results_plan = emitter.results_plan
    self.n_ia, self.n_fa = emitter.n_ia, emitter.n_fa
    self.n_io, self.n_fo = max(emitter.n_io, 1), max(emitter.n_fo, 1)
    self.kernels = emitter.kernels
    self.device = device
    self.graph_safe = emitter.graph_safe
    self.has_argsort = emitter.has_argsort
    self.ctrl_ia_slots = emitter.ctrl_ia_slots
    self.ctrl_fa_slots = emitter.ctrl_fa_slots
    self.n_dev_slots = emitter._total_dev_slots or len(emitter.dev_only_bufs)
    self.host_param_indices = frozenset(emitter.host_param_indices)
    self._lazy_fallbacks = emitter.lazy_fallbacks
    self._lazy_stack_bufs = emitter.stack_bufs
    self._lazy_fallback_lock = threading.Lock()
    self._lazy_fallback_libs: list[ctypes.CDLL] = []
    self._lazy_fallback_fns: dict[int, object] = {}
    self._lazy_fallback_ptrs: dict[int, int] = {}

  @classmethod
  def from_cached_library(
    cls,
    path,
    lib: ctypes.CDLL,
    *,
    params_plan: list[tuple],
    results_plan: list[tuple],
    n_ia: int,
    n_fa: int,
    n_io: int,
    n_fo: int,
    has_finish: bool,
    errors: list,
    kernels: list,
    device=None,
    graph_safe: bool = False,
    has_argsort: bool = False,
    ctrl_ia_slots: tuple[int, ...] = (),
    ctrl_fa_slots: tuple[int, ...] = (),
    n_dev_slots: int = 0,
    host_param_indices: frozenset[int] = frozenset(),
    lazy_source_fn=None,
    lazy_fallback_loader=None,
  ) -> CModule:
    """Reconstruct a ``CModule`` directly from a disk-cached compiled library."""
    mod = object.__new__(cls)
    mod._source = None
    mod._lazy_source_fn = lazy_source_fn
    mod._lazy_fallback_loader = lazy_fallback_loader
    mod.path = path
    mod.lib = lib
    mod.entry = lib.parakeet_entry
    mod.entry.restype = ctypes.c_int32
    mod.entry.argtypes = [ctypes.c_void_p] * 5
    if has_finish:
      mod.finish = lib.parakeet_finish
      mod.finish.restype = ctypes.c_int32
      mod.finish.argtypes = [ctypes.c_void_p] * 3
    else:
      mod.finish = None
    mod.decref = lib.parakeet_decref
    mod.decref.restype = None
    mod.decref.argtypes = [ctypes.c_void_p]
    mod.errors = errors
    mod.params_plan = params_plan
    mod.results_plan = results_plan
    mod.n_ia, mod.n_fa = n_ia, n_fa
    mod.n_io, mod.n_fo = max(n_io, 1), max(n_fo, 1)
    mod.kernels = kernels
    mod.device = device
    mod.graph_safe = graph_safe
    mod.has_argsort = has_argsort
    mod.ctrl_ia_slots = ctrl_ia_slots
    mod.ctrl_fa_slots = ctrl_fa_slots
    mod.n_dev_slots = n_dev_slots
    mod.host_param_indices = host_param_indices
    mod._lazy_fallbacks = {}
    mod._lazy_stack_bufs = {}
    mod._lazy_fallback_lock = threading.Lock()
    mod._lazy_fallback_libs = []
    mod._lazy_fallback_fns = {}
    mod._lazy_fallback_ptrs = {}
    return mod

  @property
  def source(self) -> str:
    if self._source is None:
      fn = self._lazy_source_fn
      if fn is not None:
        self._source = fn()
        self._lazy_source_fn = None
      else:
        self._source = ""
    return self._source

  @source.setter
  def source(self, value: str) -> None:
    self._source = value
    self._lazy_source_fn = None

  def get_lazy_fallback(self, shared_idx: int):
    fn = self._lazy_fallback_fns.get(shared_idx)
    if fn is not None:
      return fn
    with self._lazy_fallback_lock:
      fn = self._lazy_fallback_fns.get(shared_idx)
      if fn is not None:
        return fn
      recipe = self._lazy_fallbacks.get(shared_idx)
      if recipe is None and self._lazy_fallback_loader is not None:
        loaded = self._lazy_fallback_loader()
        if loaded is not None:
          self._lazy_fallbacks, self._lazy_stack_bufs = loaded
          self._lazy_fallback_loader = None
          recipe = self._lazy_fallbacks.get(shared_idx)
      if recipe is None:
        return None
      lib, fn, fn_addr = _compile_lazy_cpu_fallback_worker(shared_idx, recipe, self.errors, self._lazy_stack_bufs)
      self._lazy_fallback_libs.append(lib)
      self._lazy_fallback_fns[shared_idx] = fn
      self._lazy_fallback_ptrs[shared_idx] = fn_addr
      return fn
