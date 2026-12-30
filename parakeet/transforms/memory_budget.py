"""Unified memory-hierarchy footprint estimation & out-of-core chunked streaming (#214).

Estimates peak live buffer bytes over operator/lowered IR (both input tensors
and materialized intermediates) and uses proven algebraic properties from
:mod:`parakeet.transforms.algebraic_properties` and
:mod:`parakeet.transforms.algebraic_graph` to automatically strip-mine large
maps, associative reductions, and associative prefix scans into chunks that
stay within ``parakeet.config.vram_budget_bytes``.
"""

from __future__ import annotations

import math
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, is_dataclass
from dataclasses import fields as dc_fields
from typing import Any

import numpy as np

from ..config import config
from ..ndtypes import BufType
from ..syntax import ir

_stream_state = threading.local()


def is_streaming_active() -> bool:
  """Return True while an out-of-core chunked streaming call is active on this thread."""
  return bool(getattr(_stream_state, "active", False))


@dataclass(frozen=True)
class BufferFootprint:
  name: str
  nbytes: int
  kind: str  # "input" | "intermediate"
  first_stmt: int
  last_stmt: int


@dataclass(frozen=True)
class FootprintReport:
  """Peak device/host memory footprint report computed from a specialization's IR and argument shapes."""

  peak_bytes: int
  input_bytes: int
  peak_temp_bytes: int
  buffers: tuple[BufferFootprint, ...]
  unknown_allocs: tuple[str, ...] = ()
  resident_input_bytes: int = 0

  @property
  def additional_peak_bytes(self) -> int:
    """Peak additional device bytes required beyond already-resident CUDA inputs."""
    return max(0, self.peak_bytes - self.resident_input_bytes)

  def top_buffers(self, k: int = 5) -> tuple[BufferFootprint, ...]:
    return tuple(sorted(self.buffers, key=lambda b: -b.nbytes)[:k])

  def format(self) -> str:
    mb = 1024 * 1024
    lines = [
      f"FootprintReport(peak={self.peak_bytes / mb:.2f} MiB, "
      f"inputs={self.input_bytes / mb:.2f} MiB, peak_temps={self.peak_temp_bytes / mb:.2f} MiB)"
    ]
    for b in self.top_buffers(6):
      lines.append(f"  {b.kind:12s} {b.name}: {b.nbytes / mb:.2f} MiB ({b.nbytes:,} bytes)")
    if self.unknown_allocs:
      lines.append(f"  unknown_allocs: {', '.join(self.unknown_allocs)}")
    return "\n".join(lines)


def _wrap_int(val: int, tp) -> int | None:
  """Apply exact fixed-width integer/boolean wrap semantics for IR ``ScalarType`` ``tp``."""
  strong = getattr(tp, "strong", tp)
  kind = getattr(strong, "kind", "")
  if kind == "b":
    return 1 if val else 0
  if kind not in ("i", "u"):
    return None
  bits = int(getattr(strong, "itemsize", 0)) * 8
  if bits <= 0:
    return None
  mask = (1 << bits) - 1
  wrapped = val & mask
  if kind == "u":
    return wrapped
  sign_bit = 1 << (bits - 1)
  return wrapped - (1 << bits) if (wrapped & sign_bit) else wrapped


def _int_bitwidth(tp) -> int | None:
  strong = getattr(tp, "strong", tp)
  if getattr(strong, "kind", "") not in ("i", "u"):
    return None
  bits = int(getattr(strong, "itemsize", 0)) * 8
  return bits if bits > 0 else None


def _eval_int_expr(e: ir.Expr, env: dict[int, int]) -> int | None:
  """Evaluate a scalar integer/boolean expression using fixed-width IR semantics."""
  if isinstance(e, ir.Const):
    if isinstance(e.value, (bool, np.bool_)):
      return _wrap_int(1 if e.value else 0, e.type)
    if isinstance(e.value, (int, np.integer)):
      return _wrap_int(int(e.value), e.type)
    return None
  if isinstance(e, ir.Var):
    return env.get(e.uid)
  if isinstance(e, ir.Cast):
    if (
      isinstance(e.arg, ir.Prim)
      and e.arg.op == "sqrt"
      and len(e.arg.args) == 1
      and isinstance(e.arg.args[0], ir.Cast)
      and getattr(getattr(e.type, "strong", e.type), "kind", "") in ("i", "u")
    ):
      v_sq = _eval_int_expr(e.arg.args[0].arg, env)
      if v_sq is not None and v_sq >= 0:
        return _wrap_int(math.isqrt(v_sq), e.type)
    v = _eval_int_expr(e.arg, env)
    if v is None:
      return None
    return _wrap_int(v, e.type)
  if isinstance(e, ir.Prim):
    op = e.op
    if op == "select" and len(e.args) == 3:
      cond = _eval_int_expr(e.args[0], env)
      if cond is None:
        return None
      chosen = _eval_int_expr(e.args[1] if cond else e.args[2], env)
      return None if chosen is None else _wrap_int(chosen, e.type)
    if op == "and" and len(e.args) == 2:
      lhs = _eval_int_expr(e.args[0], env)
      if lhs == 0:
        return 0
      rhs = _eval_int_expr(e.args[1], env)
      if rhs == 0:
        return 0
      if lhs is None or rhs is None:
        return None
      return 1
    if op == "or" and len(e.args) == 2:
      lhs = _eval_int_expr(e.args[0], env)
      if lhs is not None and lhs != 0:
        return 1
      rhs = _eval_int_expr(e.args[1], env)
      if rhs is not None and rhs != 0:
        return 1
      if lhs is None or rhs is None:
        return None
      return 0
    vals = [_eval_int_expr(a, env) for a in e.args]
    if any(v is None for v in vals):
      return None
    if len(vals) == 1:
      a = vals[0]
      assert a is not None
      if op == "neg":
        return _wrap_int(-a, e.type)
      if op == "pos":
        return _wrap_int(+a, e.type)
      if op == "abs":
        return _wrap_int(abs(a), e.type)
      if op == "not":
        return 0 if a else 1
      if op in ("invert", "bitnot"):
        return _wrap_int(~a, e.type)
      return None
    if len(vals) == 2:
      a, b = vals[0], vals[1]
      assert a is not None and b is not None
      if op == "add":
        return _wrap_int(a + b, e.type)
      if op == "sub":
        return _wrap_int(a - b, e.type)
      if op == "mul":
        return _wrap_int(a * b, e.type)
      if op == "floordiv":
        return _wrap_int(a // b, e.type) if b != 0 else None
      if op == "div":
        if b == 0:
          return None
        q = abs(a) // abs(b)
        return _wrap_int(-q if (a < 0) != (b < 0) else q, e.type)
      if op == "mod":
        return _wrap_int(a % b, e.type) if b != 0 else None
      if op in ("rem", "fmod"):
        if b == 0:
          return None
        q = abs(a) // abs(b)
        if (a < 0) != (b < 0):
          q = -q
        return _wrap_int(a - q * b, e.type)
      if op == "pow":
        if 0 <= b <= 62 and abs(a) <= (1 << 32):
          return _wrap_int(a**b, e.type)
        return None
      if op == "max":
        return _wrap_int(max(a, b), e.type)
      if op == "min":
        return _wrap_int(min(a, b), e.type)
      if op == "lshift":
        bits = _int_bitwidth(e.type)
        if bits is not None and 0 <= b < bits:
          return _wrap_int(a << b, e.type)
        return None
      if op == "rshift":
        bits = _int_bitwidth(e.type)
        if bits is not None and 0 <= b < bits:
          return _wrap_int(a >> b, e.type)
        return None
      if op == "bitand":
        return _wrap_int(a & b, e.type)
      if op == "bitor":
        return _wrap_int(a | b, e.type)
      if op == "bitxor":
        return _wrap_int(a ^ b, e.type)
      if op == "eq":
        return 1 if a == b else 0
      if op == "ne":
        return 1 if a != b else 0
      if op == "lt":
        return 1 if a < b else 0
      if op == "le":
        return 1 if a <= b else 0
      if op == "gt":
        return 1 if a > b else 0
      if op == "ge":
        return 1 if a >= b else 0
      if op == "xor":
        return 1 if (bool(a) ^ bool(b)) else 0
  return None


def _eval_alloc_count_upper_bound(e: ir.Expr, env: dict[int, int], chunk_upper: dict[int, int]) -> int | None:
  """Evaluate a sound upper bound for an ``Alloc.count`` expression involving
  exact scalars in ``env`` and/or ``@num_chunks`` runtime upper bounds in ``chunk_upper``."""
  exact = _eval_int_expr(e, env)
  if exact is not None:
    return exact
  if isinstance(e, ir.Var):
    return chunk_upper.get(e.uid) if chunk_upper else None
  if isinstance(e, ir.Cast):
    v = _eval_alloc_count_upper_bound(e.arg, env, chunk_upper)
    if v is None or v < 0:
      return None
    strong = getattr(e.type, "strong", e.type)
    if getattr(strong, "kind", "") not in ("i", "u"):
      return None
    bits = int(getattr(strong, "itemsize", 0)) * 8
    max_val = ((1 << bits) - 1) if strong.kind == "u" else ((1 << (bits - 1)) - 1)
    return v if v <= max_val else None
  if isinstance(e, ir.Prim) and len(e.args) == 2 and e.op == "min":
    a = _eval_alloc_count_upper_bound(e.args[0], env, chunk_upper)
    b = _eval_alloc_count_upper_bound(e.args[1], env, chunk_upper)
    cands = [x for x in (a, b) if x is not None and x >= 0]
    return min(cands) if cands else None
  if isinstance(e, ir.Prim) and len(e.args) == 2 and e.op in ("mul", "add", "max"):
    a = _eval_alloc_count_upper_bound(e.args[0], env, chunk_upper)
    b = _eval_alloc_count_upper_bound(e.args[1], env, chunk_upper)
    if a is None or b is None or a < 0 or b < 0:
      return None
    res = a * b if e.op == "mul" else (a + b if e.op == "add" else max(a, b))
    strong = getattr(e.type, "strong", e.type)
    if getattr(strong, "kind", "") not in ("i", "u"):
      return None
    bits = int(getattr(strong, "itemsize", 0)) * 8
    max_val = ((1 << bits) - 1) if strong.kind == "u" else ((1 << (bits - 1)) - 1)
    return res if res <= max_val else None
  if isinstance(e, ir.Prim) and len(e.args) == 3 and e.op == "select":
    a = _eval_alloc_count_upper_bound(e.args[1], env, chunk_upper)
    b = _eval_alloc_count_upper_bound(e.args[2], env, chunk_upper)
    if a is not None and b is not None and a >= 0 and b >= 0:
      return max(a, b)
    return None
  return None


def _num_chunks_upper_bound(total: int, max_device_chunks: int | None) -> int:
  """Conservative upper bound matching ``parakeet_num_chunks`` in ``runtime_c.py``."""
  if total <= 0:
    return 0
  cpu_cap = max(1, int(config.num_threads) * 4)
  if max_device_chunks is not None:
    cap = max(cpu_cap, int(max_device_chunks)) if total >= int(config.device_threshold) else cpu_cap
  elif total >= int(config.device_threshold):
    cap = max(cpu_cap, int(config.device_reduce_chunks), 4096)
  else:
    cap = cpu_cap
  return min(total, cap)


def _eval_buf_expr_targets(e: ir.Expr, env: dict[int, int], buf_aliases: dict[int, set[int]]) -> set[int]:
  """Resolve a ``BufType`` expression to the underlying allocation/buffer UIDs it may alias."""
  if isinstance(e, ir.Var):
    return set(buf_aliases.get(e.uid, {e.uid}))
  if isinstance(e, ir.Prim) and e.op == "select" and len(e.args) == 3:
    cond = _eval_int_expr(e.args[0], env)
    if cond is not None:
      return _eval_buf_expr_targets(e.args[1] if cond else e.args[2], env, buf_aliases)
    return _eval_buf_expr_targets(e.args[1], env, buf_aliases) | _eval_buf_expr_targets(e.args[2], env, buf_aliases)
  targets: set[int] = set()
  for x in ir.walk_expr(e):
    if isinstance(x, ir.Var) and isinstance(x.type, BufType):
      targets.update(buf_aliases.get(x.uid, {x.uid}))
  return targets


def _collect_buf_reads_in_stmt(s: ir.Stmt) -> set[int]:
  """Collect all ``BufType`` ``Var.uid``s read, stored, incref'd, or released anywhere in ``s``."""
  uids: set[int] = set()
  for sub_s in ir.walk_stmts([s]):
    if isinstance(sub_s, ir.Release):
      uids.add(sub_s.var.uid)
    elif isinstance(sub_s, ir.Store):
      uids.add(sub_s.buf.uid)
    for e in ir.stmt_exprs(sub_s):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Var) and isinstance(x.type, BufType):
          uids.add(x.uid)
  return uids


def _collect_buf_uids_in_results(results: list) -> set[int]:
  uids: set[int] = set()
  for r in results:
    if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
      uids.add(r.buf.uid)
    elif isinstance(r, ir.Var) and isinstance(r.type, BufType):
      uids.add(r.uid)
  return uids


def _is_bool_unit_inc(val: ir.Expr, target_uid: int) -> bool:
  """Return True if ``val`` is ``target + Cast(Bool -> int)`` or ``target + Const(1)``."""
  if not isinstance(val, ir.Prim) or val.op != "add" or len(val.args) != 2:
    return False
  a, b = val.args
  if isinstance(a, ir.Var) and a.uid == target_uid:
    inc = b
  elif isinstance(b, ir.Var) and b.uid == target_uid:
    inc = a
  else:
    return False
  if (
    isinstance(inc, ir.Const) and isinstance(inc.value, (int, np.integer, bool, np.bool_)) and int(inc.value) in (0, 1)
  ):
    return True
  if isinstance(inc, ir.Cast):
    src_t = getattr(inc.arg, "type", None)
    if getattr(getattr(src_t, "strong", src_t), "kind", "") == "b":
      return True
  return False


def _find_bool_counter_uids(loop: ir.ForRange, init_zero_uids: set[int]) -> set[int]:
  """Return scalar UIDs initialized to 0 that increment by at most 1 per outer iteration.

  Any assignment to a candidate UID inside a nested looping construct (ForRange, While,
  ParLoop, Index* op) or CallSub conservatively disqualifies that UID.
  """
  if not init_zero_uids:
    return set()
  bad: set[int] = set()

  def _disqualify_nested(stmts: list[ir.Stmt]) -> None:
    for sub in ir.walk_stmts(stmts):
      if isinstance(sub, ir.Assign) and not isinstance(sub.var.type, BufType):
        if sub.var.uid in init_zero_uids:
          bad.add(sub.var.uid)
      elif isinstance(sub, ir.CallSub):
        for out_v in sub.outs:
          if not isinstance(out_v.type, BufType) and out_v.uid in init_zero_uids:
            bad.add(out_v.uid)

  def _max_incs(stmts: list[ir.Stmt]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for st in stmts:
      if isinstance(st, ir.Assign) and not isinstance(st.var.type, BufType):
        uid = st.var.uid
        if uid in init_zero_uids:
          if _is_bool_unit_inc(st.value, uid):
            counts[uid] = counts.get(uid, 0) + 1
          else:
            bad.add(uid)
      elif isinstance(st, ir.If):
        c_then = _max_incs(st.then)
        c_else = _max_incs(st.orelse)
        for uid in c_then.keys() | c_else.keys():
          counts[uid] = counts.get(uid, 0) + max(c_then.get(uid, 0), c_else.get(uid, 0))
      elif isinstance(st, ir.CallSub):
        for out_v in st.outs:
          if not isinstance(out_v.type, BufType) and out_v.uid in init_zero_uids:
            bad.add(out_v.uid)
      elif isinstance(
        st,
        (
          ir.ForRange,
          ir.While,
          ir.ParLoop,
          ir.IndexMap,
          ir.IndexReduce,
          ir.IndexScan,
          ir.IndexFilter,
          ir.IndexExpand,
          ir.IndexScatter,
          ir.IndexTile,
          ir.IndexWavefront,
        ),
      ):
        _disqualify_nested([st])
    return counts

  max_per_iter = _max_incs(loop.body)
  return {uid for uid, cnt in max_per_iter.items() if uid not in bad and cnt == 1}


def _prove_parloop_filter_count_buf(s: ir.ParLoop, env: dict[int, int]) -> tuple[int, int, int] | None:
  """Detect parallel ``IndexFilter`` count pass: ``ParLoop(total=n)`` storing per-chunk
  0/1 survivor counts into ``starts[chunk]`` -> proves ``sum(starts) <= max(n, 0)``.

  Validates the reaching definition at the exact ``Store`` site and rejects any extra
  stores or nested control flow.
  """
  if not isinstance(s.nchunks, ir.Var):
    return None
  tot_val = _eval_int_expr(s.total, env)
  if tot_val is None:
    return None
  if s.block_filter is not None and s.block_filter.mode == "count":
    return s.block_filter.starts.uid, s.nchunks.uid, max(tot_val, 0)
  zero_uids: set[int] = set()
  bounded_counts: set[int] = set()
  proven_store_buf: int | None = None
  for st in s.body:
    if isinstance(st, ir.Assign) and not isinstance(st.var.type, BufType):
      uid = st.var.uid
      bounded_counts.discard(uid)
      if isinstance(st.value, ir.Const) and isinstance(st.value.value, (int, np.integer)) and int(st.value.value) == 0:
        zero_uids.add(uid)
      else:
        zero_uids.discard(uid)
    elif isinstance(st, ir.ForRange):
      written_in_loop = {
        sub.var.uid
        for sub in ir.walk_stmts(st.body)
        if isinstance(sub, ir.Assign) and not isinstance(sub.var.type, BufType)
      }
      if any(isinstance(sub, ir.Store) for sub in ir.walk_stmts(st.body)):
        return None
      if (
        isinstance(st.start, ir.Var)
        and st.start.uid == s.start.uid
        and isinstance(st.stop, ir.Var)
        and st.stop.uid == s.stop.uid
        and isinstance(st.step, ir.Const)
        and int(st.step.value) == 1
      ):
        newly_bounded = _find_bool_counter_uids(st, zero_uids)
        bounded_counts -= written_in_loop
        bounded_counts |= newly_bounded
      else:
        bounded_counts -= written_in_loop
      zero_uids -= written_in_loop
    elif isinstance(st, ir.Store):
      # Must be the single store in the ParLoop body, and its value must be proven
      # at THIS exact reaching-definition point (not merely by the end of the loop).
      if proven_store_buf is not None:
        return None
      if (
        isinstance(st.buf, ir.Var)
        and isinstance(st.index, ir.Var)
        and st.index.uid == s.chunk.uid
        and isinstance(st.value, ir.Var)
        and st.value.uid in bounded_counts
      ):
        proven_store_buf = st.buf.uid
      else:
        return None
    elif isinstance(st, (ir.Comment, ir.Check, ir.ReleaseScope)):
      continue
    else:
      return None
  if proven_store_buf is None:
    return None
  return proven_store_buf, s.nchunks.uid, max(tot_val, 0)


def _prove_prefix_sum_loop_upper(
  loop: ir.ForRange, pre_env: dict[int, int], buf_sum_upper: dict[int, tuple[int, int]]
) -> dict[int, int]:
  """Detect ``ForRange(c, 0, nchunks, 1)`` summing a ``buf_sum_upper`` count buffer into ``running``.

  Tracks reaching definitions sequentially through ``loop.body`` so intervening
  reassignments (e.g. ``t = 1024`` between ``t = counts[c]`` and ``running += t``) or
  stores that modify the read element before loading conservatively invalidate the proof.
  """
  if not buf_sum_upper or not (isinstance(loop.step, ir.Const) and int(loop.step.value) == 1):
    return {}
  st_v = _eval_int_expr(loop.start, pre_env)
  if st_v != 0 or not isinstance(loop.stop, ir.Var):
    return {}
  stop_uid = loop.stop.uid
  loaded_from: dict[int, int] = {}
  written_bufs: set[int] = set()
  bad_bufs: set[int] = set()
  acc_buf: dict[int, int] = {}
  bad_acc: set[int] = set()
  for st in loop.body:
    if isinstance(st, ir.Assign) and not isinstance(st.var.type, BufType):
      uid = st.var.uid
      if (
        isinstance(st.value, ir.Load)
        and isinstance(st.value.buf, ir.Var)
        and isinstance(st.value.index, ir.Var)
        and st.value.index.uid == loop.var.uid
        and st.value.buf.uid in buf_sum_upper
        and st.value.buf.uid not in written_bufs
        and st.value.buf.uid not in bad_bufs
      ):
        loaded_from[uid] = st.value.buf.uid
        bad_acc.add(uid)
        acc_buf.pop(uid, None)
      else:
        matched_buf: int | None = None
        e = st.value
        if (
          uid not in bad_acc
          and uid not in acc_buf
          and pre_env.get(uid) == 0
          and isinstance(e, ir.Prim)
          and e.op == "add"
          and len(e.args) == 2
        ):
          a, b = e.args
          if isinstance(a, ir.Var) and a.uid == uid and isinstance(b, ir.Var) and b.uid in loaded_from:
            matched_buf = loaded_from[b.uid]
          elif isinstance(b, ir.Var) and b.uid == uid and isinstance(a, ir.Var) and a.uid in loaded_from:
            matched_buf = loaded_from[a.uid]
        if matched_buf is not None and matched_buf not in bad_bufs:
          acc_buf[uid] = matched_buf
        else:
          bad_acc.add(uid)
          acc_buf.pop(uid, None)
        # Reassignment kills any previous load provenance on `uid`
        loaded_from.pop(uid, None)
    elif isinstance(st, ir.Store) and isinstance(st.buf, ir.Var):
      b_uid = st.buf.uid
      if b_uid in buf_sum_upper:
        if isinstance(st.index, ir.Var) and st.index.uid == loop.var.uid:
          # In-place exclusive prefix-sum write-back (`starts[c] = running`) is valid only
          # after `starts[c]` has already been read in this iteration.
          written_bufs.add(b_uid)
        else:
          bad_bufs.add(b_uid)
    elif isinstance(st, (ir.Comment, ir.Check, ir.ReleaseScope)):
      continue
    else:
      return {}
  out: dict[int, int] = {}
  for uid, b_uid in acc_buf.items():
    if uid in bad_acc or b_uid in bad_bufs:
      continue
    nc_uid, max_tot = buf_sum_upper[b_uid]
    if nc_uid == stop_uid:
      out[uid] = max_tot
  return out


def _analyze_body_footprint(
  body: list[ir.Stmt],
  results: list,
  env: dict[int, int],
  subfunctions: list[ir.Function],
  prefix: str = "",
  *,
  max_device_chunks: int | None = None,
  chunk_upper: dict[int, int] | None = None,
  buf_aliases: dict[int, set[int]] | None = None,
  outer_live_after: set[int] | None = None,
  synth_counter: list[int] | None = None,
) -> tuple[int, list[BufferFootprint], list[int], list[int | None], list[str], dict[int, tuple[str, int]]]:
  """Analyze peak temp bytes, buffer footprints, escaping output sizes/values, unknown allocs,
  and live-at-exit allocations (mutating ``env``, ``chunk_upper``, and ``buf_aliases`` in place)."""
  n_stmts = max(len(body), 1)
  alloc_bytes: dict[int, tuple[str, int, int]] = {}  # uid -> (name, nbytes, alloc_stmt_idx)
  last_use: dict[int, int] = {}
  released_uids: set[int] = set()
  extra_events: list[tuple[int, int]] = []
  sub_local_bufs: list[BufferFootprint] = []
  unknown_allocs: list[str] = []
  c_upper: dict[int, int] = {} if chunk_upper is None else chunk_upper
  buf_sum_upper: dict[int, tuple[int, int]] = {}
  aliases: dict[int, set[int]] = {} if buf_aliases is None else buf_aliases
  synth = [-1] if synth_counter is None else synth_counter

  # Backward liveness over BufType variable UIDs so allocations escaping branches/loops
  # (including across arbitrarily nested If/ForRange/While blocks) are promoted cleanly.
  after_set: set[int] = _collect_buf_uids_in_results(results)
  if outer_live_after:
    after_set |= outer_live_after
  live_after: list[set[int]] = [set() for _ in range(len(body))]
  for idx in range(len(body) - 1, -1, -1):
    live_after[idx] = set(after_set)
    st = body[idx]
    reads = _collect_buf_reads_in_stmt(st)
    if isinstance(st, ir.Assign) and isinstance(st.var.type, BufType):
      after_set = (after_set - {st.var.uid}) | reads
    elif isinstance(st, ir.Alloc):
      after_set = (after_set - {st.var.uid}) | reads
    else:
      after_set = after_set | reads

  def _resolve_alloc_targets(uid: int) -> set[int]:
    tgts: set[int] = set()
    if uid in alloc_bytes:
      tgts.add(uid)
    for t in aliases.get(uid, ()):
      if t in alloc_bytes:
        tgts.add(t)
    return tgts

  def _mark_buf_use(uid: int, stmt_idx: int) -> None:
    for t_uid in _resolve_alloc_targets(uid):
      if stmt_idx > last_use.get(t_uid, -1):
        last_use[t_uid] = stmt_idx

  def _invalidate_buf_sum(uid: int) -> None:
    if not buf_sum_upper:
      return
    buf_sum_upper.pop(uid, None)
    for t_uid in _resolve_alloc_targets(uid):
      buf_sum_upper.pop(t_uid, None)

  def _invalidate_nc_sum(scalar_uid: int) -> None:
    if not buf_sum_upper:
      return
    stale = [b for b, (nc_u, _) in buf_sum_upper.items() if nc_u == scalar_uid]
    for b in stale:
      buf_sum_upper.pop(b, None)

  def _append_non_escaped_bufs(
    bufs: list[BufferFootprint], suppressed: Counter[tuple[str, int]], stmt_idx: int
  ) -> None:
    rem = Counter(suppressed)
    for sb in bufs:
      if sb.nbytes <= 0:
        continue
      key = (sb.name, sb.nbytes)
      if rem[key] > 0:
        rem[key] -= 1
        continue
      sub_local_bufs.append(BufferFootprint(sb.name, sb.nbytes, "intermediate", stmt_idx, stmt_idx))

  for st_idx, s in enumerate(body):
    taken_branch: list[ir.Stmt] | None = None
    if isinstance(s, ir.Assign) and not isinstance(s.var.type, BufType):
      _invalidate_nc_sum(s.var.uid)
      v = _eval_int_expr(s.value, env)
      if v is not None:
        env[s.var.uid] = v
        c_upper.pop(s.var.uid, None)
      else:
        env.pop(s.var.uid, None)
        if isinstance(s.value, ir.RtCall) and s.value.name == "num_chunks" and s.value.args:
          tot = _eval_alloc_count_upper_bound(s.value.args[0], env, c_upper)
          if tot is not None:
            ub = _num_chunks_upper_bound(tot, max_device_chunks)
            if ub == 0:
              env[s.var.uid] = 0
              c_upper.pop(s.var.uid, None)
            else:
              c_upper[s.var.uid] = ub
          else:
            c_upper.pop(s.var.uid, None)
        else:
          ub_val = _eval_alloc_count_upper_bound(s.value, env, c_upper)
          if ub_val is not None and ub_val >= 0:
            c_upper[s.var.uid] = ub_val
          else:
            c_upper.pop(s.var.uid, None)
    elif isinstance(s, ir.Assign) and isinstance(s.var.type, BufType):
      # Mark read of RHS buffer(s) before updating alias target of LHS
      for x in ir.walk_expr(s.value):
        if isinstance(x, ir.Var) and isinstance(x.type, BufType):
          _mark_buf_use(x.uid, st_idx)
      targets = _eval_buf_expr_targets(s.value, env, aliases)
      _invalidate_buf_sum(s.var.uid)
      for t_uid in targets:
        _invalidate_buf_sum(t_uid)
      if targets and targets != {s.var.uid}:
        aliases[s.var.uid] = targets
      else:
        aliases.pop(s.var.uid, None)
    elif isinstance(s, ir.Alloc) and not s.stack:
      _invalidate_buf_sum(s.var.uid)
      cnt = _eval_alloc_count_upper_bound(s.count, env, c_upper)
      bname = f"{prefix}{s.var.name}"
      if cnt is None:
        unknown_allocs.append(bname)
        nbytes = 0
      else:
        nbytes = max(int(cnt), 0) * s.var.type.elt.itemsize
      alloc_bytes[s.var.uid] = (bname, nbytes, st_idx)
      last_use[s.var.uid] = st_idx
      released_uids.discard(s.var.uid)
      aliases.pop(s.var.uid, None)
    elif isinstance(s, ir.Release):
      _invalidate_buf_sum(s.var.uid)
      tgts = _resolve_alloc_targets(s.var.uid)
      for t_uid in tgts:
        last_use[t_uid] = max(last_use.get(t_uid, -1), st_idx)
      if s.var.uid in alloc_bytes:
        released_uids.add(s.var.uid)
      elif len(tgts) == 1:
        released_uids.add(next(iter(tgts)))
    elif isinstance(s, ir.If):
      buf_sum_upper.clear()
      cond_val = _eval_int_expr(s.cond, env)
      if cond_val is not None:
        branch = s.then if cond_val else s.orelse
        taken_branch = branch
        if branch:
          br_env = dict(env)
          br_cu = dict(c_upper)
          br_aliases = {k: set(v) for k, v in aliases.items()}
          br_peak, br_bufs, _, _, br_unk, br_live_allocs = _analyze_body_footprint(
            branch,
            [],
            br_env,
            subfunctions,
            prefix=prefix,
            max_device_chunks=max_device_chunks,
            chunk_upper=br_cu,
            buf_aliases=br_aliases,
            outer_live_after=live_after[st_idx],
            synth_counter=synth,
          )
          # Propagate full post-branch scalar state including invalidations/deletions
          env.clear()
          env.update(br_env)
          c_upper.clear()
          c_upper.update(br_cu)
          unknown_allocs.extend(br_unk)

          # Preserve live allocations that escape the taken branch via outer vars/aliases
          escaped_uids: set[int] = set()
          for v_uid in live_after[st_idx]:
            if v_uid in br_live_allocs:
              escaped_uids.add(v_uid)
            for tgt in br_aliases.get(v_uid, ()):
              if tgt in br_live_allocs:
                escaped_uids.add(tgt)

          escaping_bytes = 0
          suppressed: Counter[tuple[str, int]] = Counter()
          for uid in escaped_uids:
            bname, nbytes = br_live_allocs[uid]
            tgt_uid = uid
            if tgt_uid in alloc_bytes:
              tgt_uid = synth[0]
              synth[0] -= 1
              for vset in br_aliases.values():
                if uid in vset:
                  vset.discard(uid)
                  vset.add(tgt_uid)
              br_aliases[uid] = {tgt_uid}
            alloc_bytes[tgt_uid] = (bname, nbytes, st_idx)
            last_use[tgt_uid] = st_idx
            released_uids.discard(tgt_uid)
            escaping_bytes += nbytes
            if nbytes > 0:
              suppressed[(bname, nbytes)] += 1

          aliases.clear()
          aliases.update(br_aliases)

          extra_transient = max(br_peak - escaping_bytes, 0)
          if extra_transient > 0:
            extra_events.append((st_idx, extra_transient))
            extra_events.append((st_idx + 1, -extra_transient))
          _append_non_escaped_bufs(br_bufs, suppressed, st_idx)
      else:
        t_env = dict(env)
        t_cu = dict(c_upper)
        t_aliases = {k: set(v) for k, v in aliases.items()}
        if s.then:
          t_peak, t_bufs, _, _, t_unk, t_live_allocs = _analyze_body_footprint(
            s.then,
            [],
            t_env,
            subfunctions,
            prefix=prefix,
            max_device_chunks=max_device_chunks,
            chunk_upper=t_cu,
            buf_aliases=t_aliases,
            outer_live_after=live_after[st_idx],
            synth_counter=synth,
          )
        else:
          t_peak, t_bufs, t_unk, t_live_allocs = 0, [], [], {}

        e_env = dict(env)
        e_cu = dict(c_upper)
        e_aliases = {k: set(v) for k, v in aliases.items()}
        if s.orelse:
          e_peak, e_bufs, _, _, e_unk, e_live_allocs = _analyze_body_footprint(
            s.orelse,
            [],
            e_env,
            subfunctions,
            prefix=prefix,
            max_device_chunks=max_device_chunks,
            chunk_upper=e_cu,
            buf_aliases=e_aliases,
            outer_live_after=live_after[st_idx],
            synth_counter=synth,
          )
        else:
          e_peak, e_bufs, e_unk, e_live_allocs = 0, [], [], {}

        unknown_allocs.extend(t_unk)
        unknown_allocs.extend(e_unk)

        # Conservative meet of scalar environments: keep exact values only when both branches agree
        merged_env: dict[int, int] = {}
        for uid, tv in t_env.items():
          if uid in e_env and e_env[uid] == tv:
            merged_env[uid] = tv
        merged_cu: dict[int, int] = {}
        for uid in t_cu.keys() | e_cu.keys():
          if uid in merged_env:
            continue
          tb = t_cu.get(uid, t_env.get(uid))
          eb = e_cu.get(uid, e_env.get(uid))
          if tb is not None and eb is not None and tb >= 0 and eb >= 0:
            merged_cu[uid] = max(tb, eb)
        env.clear()
        env.update(merged_env)
        c_upper.clear()
        c_upper.update(merged_cu)

        # Merge escaping branch allocations conservatively: max(s_then, s_else) per escaping group
        merged_groups: dict[tuple[frozenset[int], frozenset[int]], int] = {}
        promoted_bytes = 0
        suppressed_t: Counter[tuple[str, int]] = Counter()
        suppressed_e: Counter[tuple[str, int]] = Counter()
        merged_aliases: dict[int, set[int]] = {}

        candidate_vars = live_after[st_idx] | t_aliases.keys() | e_aliases.keys()
        for v_uid in candidate_vars:
          t_tgts = t_aliases.get(v_uid, {v_uid})
          e_tgts = e_aliases.get(v_uid, {v_uid})
          t_local = t_tgts & t_live_allocs.keys()
          e_local = e_tgts & e_live_allocs.keys()
          t_outer = t_tgts - t_live_allocs.keys()
          e_outer = e_tgts - e_live_allocs.keys()

          if v_uid in live_after[st_idx] and (t_local or e_local):
            key = (frozenset(t_local), frozenset(e_local))
            m_uid = merged_groups.get(key)
            if m_uid is None:
              s_then = sum(t_live_allocs[u][1] for u in t_local)
              s_else = sum(e_live_allocs[u][1] for u in e_local)
              m_bytes = max(s_then, s_else)
              use_then = (s_then >= s_else and bool(t_local)) or not e_local
              rep_uids = t_local if use_then else e_local
              rep_src = t_live_allocs if use_then else e_live_allocs
              rep_name = "/".join(rep_src[u][0] for u in sorted(rep_uids))
              m_uid = synth[0]
              synth[0] -= 1
              merged_groups[key] = m_uid
              alloc_bytes[m_uid] = (rep_name, m_bytes, st_idx)
              last_use[m_uid] = st_idx
              promoted_bytes += m_bytes
              for u in t_local:
                bn, nb = t_live_allocs[u]
                if nb > 0:
                  suppressed_t[(bn, nb)] += 1
              for u in e_local:
                bn, nb = e_live_allocs[u]
                if nb > 0:
                  suppressed_e[(bn, nb)] += 1
            new_tgts = {m_uid} | (t_outer - {v_uid}) | (e_outer - {v_uid})
            if v_uid in alloc_bytes and (v_uid in t_outer or v_uid in e_outer):
              new_tgts.add(v_uid)
            merged_aliases[v_uid] = new_tgts
          elif v_uid in t_aliases or v_uid in e_aliases:
            outer_union = t_outer | e_outer
            if outer_union and outer_union != {v_uid}:
              merged_aliases[v_uid] = outer_union

        aliases.clear()
        aliases.update(merged_aliases)

        br_peak = max(t_peak, e_peak)
        extra_transient = max(br_peak - promoted_bytes, 0)
        if extra_transient > 0:
          extra_events.append((st_idx, extra_transient))
          extra_events.append((st_idx + 1, -extra_transient))
        if t_peak >= e_peak:
          _append_non_escaped_bufs(t_bufs, suppressed_t, st_idx)
        else:
          _append_non_escaped_bufs(e_bufs, suppressed_e, st_idx)
    elif isinstance(s, ir.ParLoop):
      filt_info = _prove_parloop_filter_count_buf(s, env)
      if filt_info is not None:
        buf_uid, nc_uid, max_tot = filt_info
        is_aliased = buf_uid in aliases or any(buf_uid in tgts for tgts in aliases.values())
        if not is_aliased:
          buf_sum_upper[buf_uid] = (nc_uid, max_tot)
        else:
          _invalidate_buf_sum(buf_uid)
      else:
        for sub_s in ir.walk_stmts(s.body):
          if isinstance(sub_s, ir.Store) and isinstance(sub_s.buf, ir.Var):
            _invalidate_buf_sum(sub_s.buf.uid)
          elif isinstance(sub_s, ir.CallSub):
            buf_sum_upper.clear()
    elif isinstance(s, (ir.ForRange, ir.While)):
      pre_loop_env = dict(env)
      loop_env = dict(env)
      loop_cu = dict(c_upper)
      for_derived_upper: dict[int, int] = {}
      if isinstance(s, ir.ForRange):
        if isinstance(s.step, ir.Const) and int(s.step.value) == 1:
          st_v = _eval_int_expr(s.start, pre_loop_env)
          sp_v = _eval_int_expr(s.stop, pre_loop_env)
          if st_v is not None and sp_v is not None:
            zero_uids = {uid for uid, val in pre_loop_env.items() if val == 0}
            for cnt_uid in _find_bool_counter_uids(s, zero_uids):
              for_derived_upper[cnt_uid] = max(sp_v - st_v, 0)
        for_derived_upper.update(_prove_prefix_sum_loop_upper(s, pre_loop_env, buf_sum_upper))
        loop_env.pop(s.var.uid, None)
        loop_cu.pop(s.var.uid, None)

      # Detect loop-invariant scalar swaps (e.g. ping-pong array shape vars swapped at loop end
      # whose values remain equal to pre_loop_env across every iteration).
      top_level_assigns = [st for st in s.body if isinstance(st, ir.Assign) and not isinstance(st.var.type, BufType)]
      top_assign_ids = {id(st) for st in top_level_assigns}
      non_top_mutated: set[int] = set()
      if isinstance(s, ir.ForRange):
        non_top_mutated.add(s.var.uid)
      for sub_s in ir.walk_stmts(s.body):
        if isinstance(sub_s, ir.Assign) and not isinstance(sub_s.var.type, BufType):
          if id(sub_s) not in top_assign_ids:
            non_top_mutated.add(sub_s.var.uid)
        elif isinstance(sub_s, ir.CallSub):
          for out_v in sub_s.outs:
            if not isinstance(out_v.type, BufType):
              non_top_mutated.add(out_v.uid)
      # Only Break/Continue targeting *this* loop (not nested ForRange/While/ParLoop) affect loop-entry invariance.
      has_early_flow = False
      flow_work = list(s.body)
      while flow_work:
        fst = flow_work.pop()
        if isinstance(fst, (ir.Break, ir.Continue)):
          has_early_flow = True
          break
        if isinstance(fst, ir.If):
          flow_work.extend(fst.then)
          flow_work.extend(fst.orelse)

      invariant_mutated: dict[int, int] = {}
      top_mutated = {st.var.uid for st in top_level_assigns} - non_top_mutated
      if top_mutated and not has_early_flow:
        inv_env = {uid: val for uid, val in pre_loop_env.items() if uid not in non_top_mutated}
        for _ in range(len(top_mutated) + 1):
          sim = dict(inv_env)
          for st in top_level_assigns:
            val = _eval_int_expr(st.value, sim)
            if val is not None:
              sim[st.var.uid] = val
            else:
              sim.pop(st.var.uid, None)
          dropped = False
          for uid in list(top_mutated):
            if uid in inv_env and sim.get(uid) != inv_env[uid]:
              inv_env.pop(uid, None)
              dropped = True
          if not dropped:
            break
        for uid in top_mutated:
          if uid in inv_env:
            invariant_mutated[uid] = inv_env[uid]

      for sub_s in ir.walk_stmts(s.body):
        if isinstance(sub_s, ir.Assign) and not isinstance(sub_s.var.type, BufType):
          if sub_s.var.uid in invariant_mutated:
            loop_env[sub_s.var.uid] = invariant_mutated[sub_s.var.uid]
            env[sub_s.var.uid] = invariant_mutated[sub_s.var.uid]
          else:
            loop_env.pop(sub_s.var.uid, None)
            loop_cu.pop(sub_s.var.uid, None)
            env.pop(sub_s.var.uid, None)
            c_upper.pop(sub_s.var.uid, None)
            _invalidate_nc_sum(sub_s.var.uid)
        elif isinstance(sub_s, ir.CallSub):
          buf_sum_upper.clear()
          for out_v in sub_s.outs:
            if not isinstance(out_v.type, BufType):
              loop_env.pop(out_v.uid, None)
              loop_cu.pop(out_v.uid, None)
              env.pop(out_v.uid, None)
              c_upper.pop(out_v.uid, None)
              _invalidate_nc_sum(out_v.uid)
        elif isinstance(sub_s, ir.Store) and isinstance(sub_s.buf, ir.Var):
          _invalidate_buf_sum(sub_s.buf.uid)
      c_upper.update(for_derived_upper)
      lp_aliases = {k: set(v) for k, v in aliases.items()}
      lp_peak, lp_bufs, _, _, lp_unk, lp_live_allocs = _analyze_body_footprint(
        s.body,
        [],
        loop_env,
        subfunctions,
        prefix=prefix,
        max_device_chunks=max_device_chunks,
        chunk_upper=loop_cu,
        buf_aliases=lp_aliases,
        outer_live_after=live_after[st_idx],
        synth_counter=synth,
      )
      unknown_allocs.extend(lp_unk)
      escaped_uids_lp: set[int] = set()
      for v_uid in live_after[st_idx]:
        if v_uid in lp_live_allocs:
          escaped_uids_lp.add(v_uid)
        for tgt in lp_aliases.get(v_uid, ()):
          if tgt in lp_live_allocs:
            escaped_uids_lp.add(tgt)
      escaping_bytes_lp = 0
      suppressed_lp: Counter[tuple[str, int]] = Counter()
      for uid in escaped_uids_lp:
        bname, nbytes = lp_live_allocs[uid]
        tgt_uid = uid
        if tgt_uid in alloc_bytes:
          tgt_uid = synth[0]
          synth[0] -= 1
          for vset in lp_aliases.values():
            if uid in vset:
              vset.discard(uid)
              vset.add(tgt_uid)
          lp_aliases[uid] = {tgt_uid}
        alloc_bytes[tgt_uid] = (bname, nbytes, st_idx)
        last_use[tgt_uid] = st_idx
        released_uids.discard(tgt_uid)
        escaping_bytes_lp += nbytes
        if nbytes > 0:
          suppressed_lp[(bname, nbytes)] += 1
      for v_uid, tgts in lp_aliases.items():
        if v_uid in aliases:
          aliases[v_uid] |= tgts
        else:
          aliases[v_uid] = set(tgts)
      extra_transient = max(lp_peak - escaping_bytes_lp, 0)
      if extra_transient > 0:
        extra_events.append((st_idx, extra_transient))
        extra_events.append((st_idx + 1, -extra_transient))
      _append_non_escaped_bufs(lp_bufs, suppressed_lp, st_idx)
    elif isinstance(s, ir.CallSub) and 0 <= s.sub_idx < len(subfunctions):
      buf_sum_upper.clear()
      sub = subfunctions[s.sub_idx]
      sub_env: dict[int, int] = dict(sub.dim_samples)
      param_buf_arg_targets: dict[int, set[int]] = {}
      for a, sp in zip(s.args, sub.params):
        if isinstance(sp, ir.Var) and not isinstance(sp.type, BufType):
          val = _eval_int_expr(a, env)
          if val is not None:
            sub_env[sp.uid] = val
        elif isinstance(sp, ir.Var) and isinstance(sp.type, BufType):
          param_buf_arg_targets[sp.uid] = _eval_buf_expr_targets(a, env, aliases)
      sub_aliases: dict[int, set[int]] = {}
      sub_peak, sub_bufs, out_sizes, out_vals, sub_unk, _ = _analyze_body_footprint(
        sub.body,
        sub.results,
        sub_env,
        subfunctions,
        prefix=f"{prefix}sub{s.sub_idx}.",
        max_device_chunks=max_device_chunks,
        buf_aliases=sub_aliases,
        synth_counter=synth,
      )
      unknown_allocs.extend(sub_unk)
      escaping_bytes = 0
      for out_v, sub_r, r_size, r_val in zip(s.outs, sub.results, out_sizes, out_vals):
        if isinstance(out_v.type, BufType) and r_size > 0:
          alloc_bytes[out_v.uid] = (f"{prefix}{out_v.name}", r_size, st_idx)
          last_use[out_v.uid] = st_idx
          released_uids.discard(out_v.uid)
          aliases.pop(out_v.uid, None)
          escaping_bytes += r_size
        elif isinstance(out_v.type, BufType):
          # Handle pass-through of caller buffer arguments returned by subfunction
          r_uid = (
            sub_r.buf.uid
            if isinstance(sub_r, ir.ArrayResult) and isinstance(sub_r.buf, ir.Var)
            else (sub_r.uid if isinstance(sub_r, ir.Var) else None)
          )
          if r_uid is not None:
            pt_tgts: set[int] = set()
            for t in sub_aliases.get(r_uid, {r_uid}):
              pt_tgts.update(param_buf_arg_targets.get(t, ()))
            if pt_tgts and pt_tgts != {out_v.uid}:
              aliases[out_v.uid] = pt_tgts
            else:
              aliases.pop(out_v.uid, None)
        elif not isinstance(out_v.type, BufType):
          if r_val is not None:
            env[out_v.uid] = r_val
          else:
            env.pop(out_v.uid, None)
          c_upper.pop(out_v.uid, None)
      extra_transient = max(sub_peak - escaping_bytes, 0)
      if extra_transient > 0:
        extra_events.append((st_idx, extra_transient))
        extra_events.append((st_idx + 1, -extra_transient))
      sub_out_names = {f"{prefix}sub{s.sub_idx}.{r.name}" for r in sub.results if isinstance(r, ir.Var)}
      for sb in sub_bufs:
        if sb.name not in sub_out_names and sb.nbytes > 0:
          sub_local_bufs.append(BufferFootprint(sb.name, sb.nbytes, "intermediate", st_idx, st_idx))
    elif isinstance(s, ir.Store) and isinstance(s.buf, ir.Var):
      _invalidate_buf_sum(s.buf.uid)
    elif not isinstance(s, (ir.Comment, ir.Check, ir.ReleaseScope, ir.Incref)):
      buf_sum_upper.clear()

    # Record buffer reads/writes/releases to bound live intervals (skip untaken known-If branch)
    if isinstance(s, ir.If) and taken_branch is not None:
      for x in ir.walk_expr(s.cond):
        if isinstance(x, ir.Var) and isinstance(x.type, BufType):
          _mark_buf_use(x.uid, st_idx)
      walk_list = list(ir.walk_stmts(taken_branch))
    elif isinstance(s, ir.Assign) and isinstance(s.var.type, BufType):
      walk_list = []
    else:
      walk_list = list(ir.walk_stmts([s]))

    for sub_s in walk_list:
      if isinstance(sub_s, ir.Release):
        _mark_buf_use(sub_s.var.uid, st_idx)
      elif isinstance(sub_s, ir.Store):
        _mark_buf_use(sub_s.buf.uid, st_idx)
      for e in ir.stmt_exprs(sub_s):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var):
            _mark_buf_use(x.uid, st_idx)

  # Escaping results stay live until function/subfunction exit
  out_sizes_res: list[int] = []
  out_vals_res: list[int | None] = []
  for r in results:
    if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
      tgts = _resolve_alloc_targets(r.buf.uid)
      if tgts:
        for t_uid in tgts:
          last_use[t_uid] = n_stmts
        out_sizes_res.append(max(alloc_bytes[t_uid][1] for t_uid in tgts))
      else:
        out_sizes_res.append(0)
      out_vals_res.append(None)
    elif isinstance(r, ir.Var):
      if isinstance(r.type, BufType):
        tgts = _resolve_alloc_targets(r.uid)
        if tgts:
          for t_uid in tgts:
            last_use[t_uid] = n_stmts
          out_sizes_res.append(max(alloc_bytes[t_uid][1] for t_uid in tgts))
        else:
          out_sizes_res.append(0)
        out_vals_res.append(None)
      else:
        out_sizes_res.append(0)
        out_vals_res.append(_eval_int_expr(r, env))
    else:
      out_sizes_res.append(0)
      out_vals_res.append(_eval_int_expr(r, env) if isinstance(r, ir.Expr) else None)

  # Buffers that escape this block into an enclosing scope remain live through block exit
  if outer_live_after:
    for v_uid in outer_live_after:
      for t_uid in _resolve_alloc_targets(v_uid):
        last_use[t_uid] = n_stmts

  temp_bufs = [
    BufferFootprint(name, nbytes, "intermediate", start, last_use.get(uid, start))
    for uid, (name, nbytes, start) in alloc_bytes.items()
  ]

  # Sweep-line exact peak live bytes across statement timeline
  events: list[tuple[int, int]] = list(extra_events)
  for b in temp_bufs:
    if b.nbytes > 0:
      events.append((b.first_stmt, b.nbytes))
      events.append((b.last_stmt + 1, -b.nbytes))
  events.sort(key=lambda item: (item[0], item[1]))
  cur_temp = 0
  peak_temp = 0
  for _, delta in events:
    cur_temp += delta
    if cur_temp > peak_temp:
      peak_temp = cur_temp

  live_allocs = {uid: (name, nbytes) for uid, (name, nbytes, _) in alloc_bytes.items() if uid not in released_uids}
  return peak_temp, [*temp_bufs, *sub_local_bufs], out_sizes_res, out_vals_res, unknown_allocs, live_allocs


def _is_resident_cuda_leaf(lv: Any) -> bool:
  """Return True if ``lv`` is already resident in CUDA VRAM (already reflected in cuMemGetInfo free)."""
  if getattr(lv, "__parakeet_device_array__", False):
    return getattr(lv, "device", None) == "cuda" and bool(getattr(lv, "on_device", False))
  if getattr(lv, "__parakeet_cuda_buffer__", False):
    return True
  if getattr(lv, "__cuda_array_interface__", None) is not None:
    return True
  dev = getattr(lv, "device", None)
  return getattr(dev, "type", None) == "cuda"


def estimate_peak_footprint(
  fn: ir.Function, leaves: list | None = None, *, max_device_chunks: int | None = None, _specialization=None
) -> FootprintReport:
  """Estimate peak live buffer bytes (inputs + intermediates) for ``fn``.

  Uses exact runtime shapes when ``leaves`` are provided, falling back to
  ``fn.dim_samples`` for offline inspection.
  """
  env: dict[int, int] = dict(fn.dim_samples)
  input_bufs: list[BufferFootprint] = []
  resident_input_total = 0
  n_stmts = max(len(fn.body), 1)

  # Bind parameter shapes & compute input bytes
  for idx, p in enumerate(fn.params):
    if isinstance(p, ir.ArrayParam):
      elt_bytes = p.buf.type.elt.itemsize
      if leaves is not None and idx < len(leaves):
        lv = leaves[idx]
        shape = getattr(lv, "shape", ())
        for v, dim in zip(p.shape, shape):
          env[v.uid] = int(dim)
        nbytes = int(np.prod(shape, dtype=np.int64)) * elt_bytes if shape else elt_bytes
        if _is_resident_cuda_leaf(lv):
          resident_input_total += max(nbytes, 0)
      else:
        dims = [env.get(v.uid) for v in p.shape]
        if all(d is not None for d in dims):
          nbytes = int(np.prod(dims, dtype=np.int64)) * elt_bytes if dims else elt_bytes
        else:
          nbytes = 0
      input_bufs.append(BufferFootprint(p.buf.name, max(nbytes, 0), "input", 0, n_stmts))
    elif isinstance(p, ir.Var) and leaves is not None and idx < len(leaves):
      lv = leaves[idx]
      if isinstance(lv, (int, np.integer, bool, np.bool_)):
        w = _wrap_int(int(lv), p.type)
        if w is not None:
          env[p.uid] = w

  # A compiled body is fixed. Its symbolic analysis only sees the bound
  # integer environment and chunk limits, never input data or device residency.
  # Keep just the last analysis, including any unknowns, as one immutable entry.
  # A partial estimate must never qualify for the known-peak fast path.
  cached = None
  if _specialization is not None:
    key = (
      tuple(env.items()),
      max_device_chunks,
      config.num_threads,
      config.device_threshold,
      config.device_reduce_chunks,
    )
    cached = getattr(_specialization, "_last_body_footprint", None)
  if cached is not None and cached[0] == key:
    _, peak_temp, temp_bufs, unknown_allocs = cached
  else:
    peak_temp, temp_bufs, _, _, unknown_allocs, _ = _analyze_body_footprint(
      fn.body, fn.results, env, fn.subfunctions, max_device_chunks=max_device_chunks
    )
    if _specialization is not None and unknown_allocs:
      _specialization._last_body_footprint = (key, peak_temp, tuple(temp_bufs), tuple(unknown_allocs))
  input_total = sum(b.nbytes for b in input_bufs)

  return FootprintReport(
    peak_bytes=input_total + peak_temp,
    input_bytes=input_total,
    peak_temp_bytes=peak_temp,
    buffers=tuple([*input_bufs, *temp_bufs]),
    unknown_allocs=tuple(unknown_allocs),
    resident_input_bytes=resident_input_total,
  )


def _spec_max_device_chunks(spec) -> int:
  dev = getattr(getattr(spec, "backend", None), "_device", None)
  if dev is None:
    return 0
  prof = getattr(dev, "profile", None)
  if prof is not None and hasattr(prof, "reduce_chunks"):
    return int(prof.reduce_chunks(config.device_reduce_chunks))
  return int(config.device_reduce_chunks)


def estimate_memory_footprint(fn, *args, backend: str | None = None) -> FootprintReport:
  """Compile ``fn`` (without executing) for ``args`` and report its estimated peak live memory footprint."""
  from ..api import jit

  jfn = fn if isinstance(fn, jit) else jit(fn)
  spec, leaves, _ = jfn._prepare(args, {}, backend or jfn.backend or config.backend)
  return estimate_peak_footprint(spec.function, leaves, max_device_chunks=_spec_max_device_chunks(spec))


_SUMMARY_CACHE: dict[tuple, Any] = {}
_COMBINER_COMPILE_CACHE: dict[object, tuple[Callable, bool, int] | None] = {}

_NP_UNARY_OPS: dict[str, Callable] = {
  "neg": np.negative,
  "pos": np.positive,
  "abs": np.abs,
  "exp": np.exp,
  "exp2": np.exp2,
  "log": np.log,
  "log2": np.log2,
  "log1p": np.log1p,
  "expm1": np.expm1,
  "sqrt": np.sqrt,
  "sin": np.sin,
  "cos": np.cos,
  "tan": np.tan,
  "tanh": np.tanh,
  "floor": np.floor,
  "ceil": np.ceil,
  "not": np.logical_not,
  "bitnot": np.bitwise_not,
  "isnan": np.isnan,
  "isinf": np.isinf,
  "isfinite": np.isfinite,
}

_NP_BINARY_OPS: dict[str, Callable] = {
  "add": np.add,
  "sub": np.subtract,
  "mul": np.multiply,
  "div": np.divide,
  "floordiv": np.floor_divide,
  "mod": np.remainder,
  "pow": np.power,
  "max": np.maximum,
  "min": np.minimum,
  "logaddexp": np.logaddexp,
  "logaddexp2": np.logaddexp2,
  "bitand": np.bitwise_and,
  "bitor": np.bitwise_or,
  "bitxor": np.bitwise_xor,
  "and": np.logical_and,
  "or": np.logical_or,
  "xor": np.logical_xor,
  "eq": np.equal,
  "ne": np.not_equal,
  "lt": np.less,
  "le": np.less_equal,
  "gt": np.greater,
  "ge": np.greater_equal,
}


def _np_dtype_for(tp) -> np.dtype:
  return np.dtype(tp.strong.name)


def _eval_ir_expr_numpy(e: ir.Expr, env: dict[int, Any]) -> Any:
  if isinstance(e, ir.Var):
    return env[e.uid]
  if isinstance(e, ir.Const):
    dt = _np_dtype_for(e.type)
    return dt.type(e.value)
  if isinstance(e, ir.Cast):
    v = _eval_ir_expr_numpy(e.arg, env)
    dt = _np_dtype_for(e.type)
    return v.astype(dt) if isinstance(v, np.ndarray) else dt.type(v)
  if isinstance(e, ir.Prim):
    op = e.op
    if op == "select":
      cond = _eval_ir_expr_numpy(e.args[0], env)
      tv = _eval_ir_expr_numpy(e.args[1], env)
      fv = _eval_ir_expr_numpy(e.args[2], env)
      res = np.where(cond, tv, fv)
      return (
        res.item() if (res.ndim == 0 and not isinstance(tv, np.ndarray) and not isinstance(fv, np.ndarray)) else res
      )
    if len(e.args) == 1 and op in _NP_UNARY_OPS:
      return _NP_UNARY_OPS[op](_eval_ir_expr_numpy(e.args[0], env))
    if len(e.args) == 2 and op in _NP_BINARY_OPS:
      return _NP_BINARY_OPS[op](_eval_ir_expr_numpy(e.args[0], env), _eval_ir_expr_numpy(e.args[1], env))
  raise ValueError(f"unsupported IR expr in NumPy combiner: {e!r}")


def _eval_ir_block_numpy(block: list[ir.Stmt], env: dict[int, Any], out_exprs: list[ir.Expr]) -> list[Any]:
  def _run(stmts: list[ir.Stmt], state: dict[int, Any]) -> dict[int, Any]:
    cur = dict(state)
    for st in stmts:
      if isinstance(st, ir.Assign):
        cur[st.var.uid] = _eval_ir_expr_numpy(st.value, cur)
      elif isinstance(st, ir.If):
        cond = _eval_ir_expr_numpy(st.cond, cur)
        t_st = _run(st.then, cur)
        e_st = _run(st.orelse, cur)
        merged = dict(cur)
        for uid in t_st.keys() | e_st.keys():
          if uid in t_st and uid in e_st:
            tv, ev = t_st[uid], e_st[uid]
            if tv is ev:
              merged[uid] = tv
            else:
              res = np.where(cond, tv, ev)
              merged[uid] = (
                res.item()
                if (res.ndim == 0 and not isinstance(tv, np.ndarray) and not isinstance(ev, np.ndarray))
                else res
              )
          elif uid in t_st:
            merged[uid] = t_st[uid]
          else:
            merged[uid] = e_st[uid]
        cur = merged
      elif isinstance(st, (ir.Comment, ir.ReleaseScope)):
        continue
      else:
        raise ValueError(f"unsupported IR stmt in NumPy combiner: {type(st).__name__}")
    return cur

  with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
    final_state = _run(block, env)
    return [_eval_ir_expr_numpy(ex, final_state) for ex in out_exprs]


def _const_matches_identity(expr: ir.Expr | None, ident_val: Any, op_hint: str | None) -> bool:
  """True iff ``expr`` is None (unseeded) or a constant equal to the proven identity."""
  if expr is None:
    return True
  if not isinstance(expr, ir.Const):
    return False
  v = expr.value
  if ident_val is not None:
    if isinstance(v, (bool, np.bool_)) or isinstance(ident_val, (bool, np.bool_)):
      return bool(v) is bool(ident_val) and isinstance(v, (bool, np.bool_)) and isinstance(ident_val, (bool, np.bool_))
    if isinstance(v, (float, np.floating)) or isinstance(ident_val, (float, np.floating)):
      if isinstance(v, (int, float, np.integer, np.floating)) and isinstance(
        ident_val, (int, float, np.integer, np.floating)
      ):
        if math.isnan(float(v)) or math.isnan(float(ident_val)):
          return False
        return float(v) == float(ident_val)
      return False
    if isinstance(v, (int, np.integer)) and isinstance(ident_val, (int, np.integer)):
      if int(v) == int(ident_val):
        return True
      # Handle unsigned -1 mask (e.g. bitand identity)
      t = expr.type.strong
      if t.kind == "u" and int(ident_val) == -1:
        return int(v) == (1 << (t.itemsize * 8)) - 1
    return False
  # Integer min/max bounds when symbolic prover leaves identity None
  if op_hint in ("min", "max") and isinstance(v, (int, np.integer)) and not isinstance(v, bool):
    t = expr.type.strong
    if t.kind in ("i", "u"):
      info = np.iinfo(t.name)
      return int(v) == int(info.max if op_hint == "min" else info.min)
  return False


def _compile_fold_combiner(fold: ir.Fold) -> tuple[Callable, bool, int] | None:
  """Prove associativity of ``fold`` via ``analyze_combiner_ir`` and compile a vectorized
  NumPy chunk-merge callable ``merge(left, right) -> merged``.

  Returns ``(merge_fn, is_exact_identity, arity)`` or ``None`` if not proven associative
  or not compilable.
  """
  from .algebraic_properties import analyze_combiner_ir

  left_vars = [fold.a, *(c.a for c in fold.carries)]
  right_vars = [fold.b, *(c.b for c in fold.carries)]
  out_exprs = [fold.combined, *(c.combined for c in fold.carries)]
  inits = [fold.init, *(c.init for c in fold.carries)]
  arity = len(left_vars)

  laws = analyze_combiner_ir(fold.combine, left_vars, right_vars, out_exprs)
  if not laws or not all(law.associative for law in laws):
    return None

  # Map each leaf path to its proven identity and canonical op
  path_to_id: dict[str, tuple[Any, str | None]] = {}
  for law in laws:
    for idx_p, lp in enumerate(law.leaf_paths):
      id_v = law.identity[idx_p] if (law.identity is not None and idx_p < len(law.identity)) else None
      path_to_id[lp] = (id_v, law.canonical_op)

  exact_id = True
  for lv, init_e in zip(left_vars, inits, strict=True):
    id_v, op_h = path_to_id.get(lv.name, (None, fold.op))
    if not _const_matches_identity(init_e, id_v, op_h):
      exact_id = False
      break

  # Validate that all IR ops in the combiner are supported by the NumPy evaluator
  try:
    test_env: dict[int, Any] = {}
    for v in (*left_vars, *right_vars):
      dt = _np_dtype_for(v.type)
      test_env[v.uid] = dt.type(True) if dt == np.bool_ else dt.type(1)
    _eval_ir_block_numpy(fold.combine, test_env, out_exprs)
  except Exception:  # noqa: BLE001
    return None

  # Fast path for single primitive binary op (zero interpreter overhead)
  if arity == 1 and not fold.combine and len(laws) == 1 and laws[0].canonical_op in _NP_BINARY_OPS:
    ufunc = _NP_BINARY_OPS[laws[0].canonical_op]
    out_dt = _np_dtype_for(left_vars[0].type)

    def _merge_prim(lhs, rhs):
      res = ufunc(lhs, rhs)
      if isinstance(res, np.ndarray):
        return res.astype(out_dt, copy=False)
      return out_dt.type(res)

    return _merge_prim, exact_id, 1

  comb_block = fold.combine
  out_dts = tuple(_np_dtype_for(v.type) for v in left_vars)

  if arity == 1:
    la_uid, rb_uid = left_vars[0].uid, right_vars[0].uid

    def _merge_single(lhs, rhs):
      res = _eval_ir_block_numpy(comb_block, {la_uid: lhs, rb_uid: rhs}, out_exprs)[0]
      return res.astype(out_dts[0], copy=False) if isinstance(res, np.ndarray) else out_dts[0].type(res)

    return _merge_single, exact_id, 1

  l_uids = tuple(v.uid for v in left_vars)
  r_uids = tuple(v.uid for v in right_vars)

  def _merge_coupled(lhs_tup, rhs_tup):
    env = {u: v for u, v in zip(l_uids, lhs_tup, strict=True)}
    env.update({u: v for u, v in zip(r_uids, rhs_tup, strict=True)})
    outs = _eval_ir_block_numpy(comb_block, env, out_exprs)
    return tuple(
      r.astype(dt, copy=False) if isinstance(r, np.ndarray) else dt.type(r) for r, dt in zip(outs, out_dts, strict=True)
    )

  return _merge_coupled, exact_id, arity


def _expr_uses_tainted_value(e: ir.Expr, tainted: set[int]) -> bool:
  """True if ``e`` uses any uid in ``tainted`` as a data value (ignoring ``Load.index``)."""
  stack = [e]
  while stack:
    cur = stack.pop()
    if isinstance(cur, ir.Var):
      if cur.uid in tainted:
        return True
    elif isinstance(cur, ir.Load):
      # The address computation in cur.index is structural indexing, not a data value.
      continue
    elif isinstance(cur, (ir.Prim, ir.RtCall)):
      stack.extend(cur.args)
    elif isinstance(cur, ir.Cast):
      stack.append(cur.arg)
  return False


def _normalize_slice_axes(slice_spec: list[bool] | list[int | None], axis: int = 0) -> list[int | None]:
  """Convert either a legacy ``list[bool]`` mask (+ shared ``axis``) or per-arg ``list[int | None]``."""
  return [(axis if v else None) if isinstance(v, bool) else v for v in slice_spec]


def _uses_axis_extent_or_coord_as_value(
  fn: ir.Function, slice_spec: list[bool] | list[int | None], axis: int = 0
) -> bool:
  """True if the sliced axis extent ``N`` or axis coordinate flows into any data value or branch.

  Prevents chunked streaming from silently altering functions like ``x + x.shape[axis]``,
  ``x.mean(axis=axis)``, or ``x + np.arange(x.shape[axis])`` that depend on full ``N`` or global index.
  """
  slice_axes = _normalize_slice_axes(slice_spec, axis)
  tainted: set[int] = set()
  n_uids: set[int] = set()
  for idx, p in enumerate(fn.params):
    ax = slice_axes[idx] if idx < len(slice_axes) else None
    if ax is not None and isinstance(p, ir.ArrayParam) and len(p.shape) > ax:
      tainted.add(p.shape[ax].uid)
      n_uids.add(p.shape[ax].uid)
  if not tainted:
    return False

  def _is_nonempty_axis_guard(cond: ir.Expr, cur_n_uids: set[int]) -> bool:
    """Allow compiler-generated ``N > 0`` emptiness guards (e.g. from ``loop_lift``)."""
    return (
      isinstance(cond, ir.Prim)
      and cond.op == "gt"
      and len(cond.args) == 2
      and isinstance(cond.args[0], ir.Var)
      and cond.args[0].uid in cur_n_uids
      and isinstance(cond.args[1], ir.Const)
      and int(cond.args[1].value) == 0
    )

  def _scan_block(stmts: list[ir.Stmt], cur_tainted: set[int]) -> bool:
    for s in stmts:
      if isinstance(s, ir.Assign):
        if _expr_uses_tainted_value(s.value, cur_tainted):
          cur_tainted.add(s.var.uid)
          if isinstance(s.value, ir.Var) and s.value.uid in n_uids:
            n_uids.add(s.var.uid)
      elif isinstance(s, ir.Store):
        if _expr_uses_tainted_value(s.value, cur_tainted):
          return True
      elif isinstance(s, ir.If):
        if not _is_nonempty_axis_guard(s.cond, n_uids) and _expr_uses_tainted_value(s.cond, cur_tainted):
          return True
        then_t = set(cur_tainted)
        else_t = set(cur_tainted)
        if _scan_block(s.then, then_t) or _scan_block(s.orelse, else_t):
          return True
        cur_tainted |= then_t | else_t
      elif isinstance(s, ir.IndexMap):
        inner_tainted = set(cur_tainted)
        for d, v in zip(s.shape, s.index):
          if _expr_uses_tainted_value(d, cur_tainted):
            inner_tainted.add(v.uid)
        if _scan_block(s.body, inner_tainted):
          return True
      elif isinstance(s, ir.IndexReduce):
        inner_tainted = set(cur_tainted)
        for d, v in zip(s.shape, s.index):
          if _expr_uses_tainted_value(d, cur_tainted):
            inner_tainted.add(v.uid)
        if _scan_block(s.pre, inner_tainted):
          return True
        if s.where is not None and _expr_uses_tainted_value(s.where, inner_tainted):
          return True
        if _scan_block(s.body, inner_tainted):
          return True
        for f in s.folds:
          for e in (f.value, f.init, f.combined):
            if e is not None and _expr_uses_tainted_value(e, inner_tainted):
              return True
          if _scan_block(f.combine, inner_tainted):
            return True
          for c in f.carries:
            for e in (c.value, c.init, c.combined):
              if e is not None and _expr_uses_tainted_value(e, inner_tainted):
                return True
      elif isinstance(s, ir.IndexScan):
        inner_tainted = set(cur_tainted)
        if _expr_uses_tainted_value(s.n, cur_tainted):
          inner_tainted.add(s.index.uid)
        if _scan_block(s.body, inner_tainted):
          return True
        f = s.fold
        for e in (f.value, f.init, f.combined):
          if e is not None and _expr_uses_tainted_value(e, inner_tainted):
            return True
        if _scan_block(f.combine, inner_tainted) or _scan_block(s.emit, inner_tainted):
          return True
      elif isinstance(s, ir.IndexScatter):
        if _expr_uses_tainted_value(s.dest_size, cur_tainted):
          return True
        inner_tainted = set(cur_tainted)
        for d, v in zip(s.shape, s.index):
          if _expr_uses_tainted_value(d, cur_tainted):
            inner_tainted.add(v.uid)
        if _scan_block(s.body, inner_tainted):
          return True
        if s.where is not None and _expr_uses_tainted_value(s.where, inner_tainted):
          return True
        if _expr_uses_tainted_value(s.target, inner_tainted):
          return True
        for u in s.updates:
          if _expr_uses_tainted_value(u.value, inner_tainted):
            return True
          if u.target is not None and _expr_uses_tainted_value(u.target, inner_tainted):
            return True
      elif isinstance(s, ir.IndexFilter):
        inner_tainted = set(cur_tainted)
        if _expr_uses_tainted_value(s.n, cur_tainted):
          inner_tainted.add(s.index.uid)
        if _scan_block(s.body, inner_tainted) or _expr_uses_tainted_value(s.keep, inner_tainted):
          return True
      elif isinstance(s, ir.IndexExpand):
        inner_tainted = set(cur_tainted)
        if _expr_uses_tainted_value(s.n, cur_tainted):
          inner_tainted.add(s.index.uid)
        if _scan_block(s.count_body, inner_tainted) or _expr_uses_tainted_value(s.count, inner_tainted):
          return True
        if _scan_block(s.emit_body, inner_tainted):
          return True
        for _, val in s.values:
          if _expr_uses_tainted_value(val, inner_tainted):
            return True
      elif isinstance(s, ir.ForRange):
        loop_t = set(cur_tainted)
        if (
          _expr_uses_tainted_value(s.start, cur_tainted)
          or _expr_uses_tainted_value(s.stop, cur_tainted)
          or _expr_uses_tainted_value(s.step, cur_tainted)
        ):
          loop_t.add(s.var.uid)
          for st in ir.walk_stmts(s.body):
            for v in ir.stmt_defs(st):
              loop_t.add(v.uid)
        while True:
          before = len(loop_t)
          if _scan_block(s.body, loop_t):
            return True
          if len(loop_t) == before:
            break
        cur_tainted |= loop_t - {s.var.uid}
      elif isinstance(s, ir.While):
        loop_t = set(cur_tainted)
        while True:
          before = len(loop_t)
          if _expr_uses_tainted_value(s.cond, loop_t):
            return True
          if _scan_block(s.body, loop_t):
            return True
          if len(loop_t) == before:
            break
        cur_tainted |= loop_t
      elif isinstance(s, ir.IndexTile):
        if s.stages:
          return True
        inner_tainted = set(cur_tainted)
        for d, o, ext in zip(s.shape, s.origin, s.extent):
          if _expr_uses_tainted_value(d, cur_tainted):
            inner_tainted.add(o.uid)
            inner_tainted.add(ext.uid)
        if _scan_block(s.body, inner_tainted):
          return True
      elif isinstance(s, ir.ParLoop):
        inner_tainted = set(cur_tainted)
        if _expr_uses_tainted_value(s.total, cur_tainted):
          inner_tainted.update((s.chunk.uid, s.start.uid, s.stop.uid))
        if _scan_block(s.body, inner_tainted):
          return True
      elif isinstance(s, (ir.IndexWavefront, ir.CallSub)):
        return True
    return False

  if _scan_block(fn.body, tainted):
    return True
  for r in fn.results:
    if isinstance(r, ir.Expr) and _expr_uses_tainted_value(r, tainted):
      return True
  return False


def _strip_int_cast(e: ir.Expr) -> ir.Expr:
  while isinstance(e, ir.Cast) and getattr(e.type, "kind", "") in ("i", "u"):
    e = e.arg
  return e


def _expr_key(e: ir.Expr) -> tuple:
  e = _strip_int_cast(e)
  if isinstance(e, ir.Const):
    v = e.value
    if isinstance(v, bool):
      return ("b", v)
    if isinstance(v, (int, np.integer)):
      return ("i", int(v))
    if isinstance(v, (float, np.floating)):
      fv = float(v)
      return ("f", "nan") if math.isnan(fv) else ("f", fv)
    return ("c", repr(v))
  if isinstance(e, ir.Var):
    return ("v", e.uid)
  if isinstance(e, ir.Prim):
    args = tuple(_expr_key(a) for a in e.args)
    if e.op in ("add", "mul", "min", "max", "and", "or", "bitand", "bitor", "bitxor", "eq", "ne"):
      args = tuple(sorted(args))
    return ("p", e.op, args)
  if isinstance(e, ir.Cast):
    return ("cast", str(e.type), _expr_key(e.arg))
  return ("other", id(e))


def _mul_factors(e: ir.Expr) -> tuple[tuple, ...]:
  """Flatten nested multiplications into a sorted multiset of canonical factor keys (dropping *1)."""
  e = _strip_int_cast(e)
  if isinstance(e, ir.Prim) and e.op == "mul":
    return tuple(sorted(_mul_factors(e.args[0]) + _mul_factors(e.args[1])))
  if isinstance(e, ir.Const) and isinstance(e.value, (int, np.integer)) and not isinstance(e.value, bool):
    if int(e.value) == 1:
      return ()
  return (_expr_key(e),)


def _flatten_add_terms(e: ir.Expr, depth: int = 0) -> list[ir.Expr]:
  """Flatten additive terms, distributing top-level products over sums for Horner ND indices."""
  e = _strip_int_cast(e)
  if depth > 12:
    return [e]
  if isinstance(e, ir.Prim) and e.op == "add":
    return _flatten_add_terms(e.args[0], depth + 1) + _flatten_add_terms(e.args[1], depth + 1)
  if isinstance(e, ir.Prim) and e.op == "mul":
    lhs = _strip_int_cast(e.args[0])
    rhs = _strip_int_cast(e.args[1])
    if isinstance(lhs, ir.Prim) and lhs.op == "add":
      return _flatten_add_terms(ir.Prim("mul", (lhs.args[0], rhs), e.type), depth + 1) + _flatten_add_terms(
        ir.Prim("mul", (lhs.args[1], rhs), e.type), depth + 1
      )
    if isinstance(rhs, ir.Prim) and rhs.op == "add":
      return _flatten_add_terms(ir.Prim("mul", (lhs, rhs.args[0]), e.type), depth + 1) + _flatten_add_terms(
        ir.Prim("mul", (lhs, rhs.args[1]), e.type), depth + 1
      )
  return [e]


def _multiset_contains(haystack: tuple[tuple, ...], needle: tuple[tuple, ...]) -> bool:
  if not needle:
    return False
  rem = list(haystack)
  for item in needle:
    try:
      rem.remove(item)
    except ValueError:
      return False
  return True


def _expr_mentions_any(e: ir.Expr, uids: set[int]) -> bool:
  return any(isinstance(x, ir.Var) and x.uid in uids for x in ir.walk_expr(e))


def _expr_has_load(e: ir.Expr) -> bool:
  return any(isinstance(x, ir.Load) for x in ir.walk_expr(e))


def _shape_axis_stride_factors(
  shape: tuple[ir.Expr, ...], axis: int, scalar_defs: dict[int, ir.Expr]
) -> tuple[tuple, ...]:
  """Canonical multiplicative factors of the C-contiguous stride along ``axis``: ``prod(shape[axis+1:])``."""
  if axis + 1 >= len(shape):
    return ()
  factors: list[tuple] = []
  for d in shape[axis + 1 :]:
    factors.extend(_mul_factors(_resolve_scalar_expr(d, scalar_defs)))
  return tuple(sorted(factors))


def _normalize_mul_factors(factors: tuple[tuple, ...]) -> tuple[tuple, ...]:
  """Fold integer constant factors so e.g. ``(3, 4)`` and ``(12,)`` compare equal."""
  const_prod = 1
  non_const: list[tuple] = []
  for f in factors:
    if len(f) == 2 and f[0] == "i":
      const_prod *= f[1]
    else:
      non_const.append(f)
  if const_prod == 0:
    return (("i", 0),)
  if const_prod != 1:
    non_const.append(("i", const_prod))
  return tuple(sorted(non_const))


def _is_c_contiguous_strides(
  shape: tuple[ir.Expr, ...],
  strides: tuple[ir.Expr, ...],
  scalar_defs: dict[int, ir.Expr],
) -> bool:
  if len(strides) != len(shape):
    return False
  for k in range(len(shape)):
    actual = _normalize_mul_factors(_mul_factors(_resolve_scalar_expr(strides[k], scalar_defs)))
    expected = _normalize_mul_factors(_shape_axis_stride_factors(shape, k, scalar_defs))
    if actual != expected:
      return False
  return True


def _is_full_c_contiguous_result(
  r: ir.ArrayResult,
  scalar_defs: dict[int, ir.Expr],
  *,
  expected_shape: tuple[ir.Expr, ...] | None = None,
) -> bool:
  """Return True iff ``r`` has zero offset, standard positive C-contiguous
  strides matching ``r.shape``, and (when given) exact ``expected_shape``."""
  if _expr_key(_resolve_scalar_expr(r.offset, scalar_defs)) != ("i", 0):
    return False
  if expected_shape is not None:
    if len(r.shape) != len(expected_shape):
      return False
    for a, b in zip(r.shape, expected_shape, strict=True):
      if _expr_key(_resolve_scalar_expr(a, scalar_defs)) != _expr_key(_resolve_scalar_expr(b, scalar_defs)):
        return False
  return _is_c_contiguous_strides(r.shape, r.strides, scalar_defs)


def _is_full_contiguous_or_fortran_result(
  r: ir.ArrayResult,
  scalar_defs: dict[int, ir.Expr],
) -> bool:
  """Return True iff ``r`` has zero offset and exact C-contiguous or
  Fortran-contiguous (e.g. transposed 2D VJP gradient) positive strides."""
  if _expr_key(_resolve_scalar_expr(r.offset, scalar_defs)) != ("i", 0):
    return False
  if len(r.strides) != len(r.shape):
    return False
  if _is_c_contiguous_strides(r.shape, r.strides, scalar_defs):
    return True
  return len(r.shape) >= 2 and _is_c_contiguous_strides(r.shape[::-1], r.strides[::-1], scalar_defs)


def _is_exact_param_view_result(
  r: ir.ArrayResult,
  param: ir.ArrayParam,
  scalar_defs: dict[int, ir.Expr],
) -> bool:
  """Return True iff ``r`` is the exact full, identity-layout view of ``param``."""
  if not (isinstance(r.buf, ir.Var) and r.buf.uid == param.buf.uid):
    return False
  if _expr_key(_resolve_scalar_expr(r.offset, scalar_defs)) != _expr_key(
    _resolve_scalar_expr(param.offset, scalar_defs)
  ):
    return False
  if len(r.shape) != len(param.shape) or len(r.strides) != len(param.shape):
    return False
  for a, b in zip(r.shape, param.shape, strict=True):
    if _expr_key(_resolve_scalar_expr(a, scalar_defs)) != _expr_key(_resolve_scalar_expr(b, scalar_defs)):
      return False
  if param.strides is not None:
    if len(r.strides) != len(param.strides):
      return False
    for a, b in zip(r.strides, param.strides, strict=True):
      if _expr_key(_resolve_scalar_expr(a, scalar_defs)) != _expr_key(_resolve_scalar_expr(b, scalar_defs)):
        return False
    return True
  return _is_c_contiguous_strides(r.shape, r.strides, scalar_defs)


def _collect_single_def_scalars(stmts: list[ir.Stmt]) -> dict[int, ir.Expr]:
  counts: dict[int, int] = {}
  defs: dict[int, ir.Expr] = {}
  for s in ir.walk_stmts(stmts):
    if isinstance(s, ir.Assign) and not isinstance(s.var.type, BufType):
      uid = s.var.uid
      counts[uid] = counts.get(uid, 0) + 1
      defs[uid] = s.value
  return {uid: expr for uid, expr in defs.items() if counts[uid] == 1}


def _resolve_scalar_expr(e: ir.Expr, scalar_defs: dict[int, ir.Expr]) -> ir.Expr:
  from ..syntax.clone import subst_expr

  cur = e
  for _ in range(12):
    nxt = subst_expr(cur, scalar_defs)
    if nxt is cur:
      break
    cur = nxt
  return cur


@dataclass(frozen=True)
class _AlignedBufInfo:
  rank: int
  axis: int
  base_offset_uid: int | None  # ArrayParam.offset.uid, or None for 0-based Alloc
  axis_stride_factors: tuple[tuple, ...]  # canonical mul factors of stride along `axis`
  outer_stride_factors: tuple[tuple[tuple, ...], ...] = ()  # strides for axes 0..axis-1


def _is_exact_axis_index(
  index_expr: ir.Expr,
  info: _AlignedBufInfo,
  iax_uid: int,
  nax_uids: set[int],
  scalar_defs: dict[int, ir.Expr],
  *,
  outer_idx_uids: set[int] = frozenset(),
) -> bool:
  """Strictly verify ``index_expr`` addresses exact coordinate ``iax_uid`` along ``info.axis``
  (no reversal/shift/stride/wrap)."""
  resolved = _resolve_scalar_expr(index_expr, scalar_defs)
  terms = _flatten_add_terms(resolved)

  # Strip zero constants
  nonzero_terms: list[ir.Expr] = []
  for t in terms:
    st = _strip_int_cast(t)
    if isinstance(st, ir.Const) and isinstance(st.value, (int, np.integer)) and not isinstance(st.value, bool):
      if int(st.value) == 0:
        continue
    nonzero_terms.append(t)

  # Require exact ArrayParam base offset if present
  if info.base_offset_uid is not None:
    off_idx = -1
    for k, t in enumerate(nonzero_terms):
      st = _strip_int_cast(t)
      if isinstance(st, ir.Var) and st.uid == info.base_offset_uid:
        off_idx = k
        break
    if off_idx < 0:
      return False
    nonzero_terms.pop(off_idx)

  # Exactly one additive term may mention iax_uid, and it must equal iax * axis_stride
  iax_set = {iax_uid}
  iax_terms = [t for t in nonzero_terms if _expr_mentions_any(t, iax_set)]
  if len(iax_terms) != 1:
    return False
  expected_factors = tuple(sorted((("v", iax_uid), *info.axis_stride_factors)))
  if _mul_factors(iax_terms[0]) != expected_factors:
    return False

  # Remaining terms must be independent of iax and Loads.
  # For axis == 0: no term may mention nax_uids or shift by axis_stride.
  # For axis > 0: outer-axis terms `i_r * outer_stride[r]` (r < axis) naturally carry factor `nax`
  # in their row-major stride; reject any other use of `nax_uids` or shifts by `axis_stride`.
  other_terms = [t for t in nonzero_terms if not _expr_mentions_any(t, iax_set)]
  if info.rank == 1:
    return len(other_terms) == 0

  for t in other_terms:
    if _expr_has_load(t):
      return False
    tfac = _mul_factors(t)
    if info.axis == 0:
      if _expr_mentions_any(t, nax_uids):
        return False
      if not info.axis_stride_factors:
        # Unit-stride axis 0 (e.g. Fortran/transposed 2D array): only allow non-shift
        # outer-index terms, never constants or scalar shifts like `i + k`.
        if not (outer_idx_uids and _expr_mentions_any(t, outer_idx_uids)):
          return False
      if info.axis_stride_factors:
        if _multiset_contains(tfac, info.axis_stride_factors):
          return False
        # When axis_stride is a positive integer constant K (e.g. shape (N, K)), reject
        # constant offsets outside [0, K - 1] (such as folded `2 * K = 8` or `-K`).
        st_t = _strip_int_cast(t)
        if (
          len(info.axis_stride_factors) == 1
          and len(info.axis_stride_factors[0]) == 2
          and info.axis_stride_factors[0][0] == "i"
          and isinstance(st_t, ir.Const)
          and isinstance(st_t.value, (int, np.integer))
          and not isinstance(st_t.value, bool)
        ):
          k_stride = int(info.axis_stride_factors[0][1])
          if int(st_t.value) < 0 or int(st_t.value) >= k_stride:
            return False
    else:
      # Check if `t` is an exact outer-axis stride term `outer_idx * outer_stride_factors[r]`
      is_outer_stride = False
      if info.outer_stride_factors and _expr_mentions_any(t, outer_idx_uids):
        for osf in info.outer_stride_factors:
          if osf and _multiset_contains(tfac, osf):
            # Remaining factor after removing outer_stride_factors must be a single outer index var
            rem = list(tfac)
            for item in osf:
              rem.remove(item)
            if len(rem) == 1 and rem[0][0] == "v" and rem[0][1] in outer_idx_uids:
              is_outer_stride = True
              break
      if is_outer_stride:
        continue
      if not info.axis_stride_factors:
        return False
      if _expr_mentions_any(t, nax_uids):
        return False
      if _multiset_contains(tfac, info.axis_stride_factors):
        return False
  return True


def _init_axis_context(
  fn: ir.Function, slice_spec: list[bool] | list[int | None], axis: int = 0
) -> tuple[dict[int, _AlignedBufInfo], set[int], dict[int, ir.Expr]]:
  slice_axes = _normalize_slice_axes(slice_spec, axis)
  scalar_defs = _collect_single_def_scalars(fn.body)
  aligned: dict[int, _AlignedBufInfo] = {}
  nax_uids: set[int] = set()
  for idx, p in enumerate(fn.params):
    ax = slice_axes[idx] if idx < len(slice_axes) else None
    if ax is not None and isinstance(p, ir.ArrayParam) and len(p.shape) > ax:
      if p.strides is None:
        stride_factors = _shape_axis_stride_factors(p.shape, ax, scalar_defs)
        outer_strides = tuple(_shape_axis_stride_factors(p.shape, r, scalar_defs) for r in range(ax))
      elif p.stride_axes is not None and len(p.stride_axes) == len(p.strides):
        by_ax = dict(zip(p.stride_axes, p.strides))
        sax = by_ax.get(ax)
        stride_factors = () if sax is None else _mul_factors(_resolve_scalar_expr(sax, scalar_defs))
        outer_strides = tuple(
          () if by_ax.get(r) is None else _mul_factors(_resolve_scalar_expr(by_ax[r], scalar_defs)) for r in range(ax)
        )
      elif len(p.strides) > ax:
        stride_factors = _mul_factors(_resolve_scalar_expr(p.strides[ax], scalar_defs))
        outer_strides = tuple(_mul_factors(_resolve_scalar_expr(p.strides[r], scalar_defs)) for r in range(ax))
      else:
        continue
      aligned[p.buf.uid] = _AlignedBufInfo(
        rank=len(p.shape),
        axis=ax,
        base_offset_uid=p.offset.uid,
        axis_stride_factors=stride_factors,
        outer_stride_factors=outer_strides,
      )
      nax_uids.add(p.shape[ax].uid)
  return aligned, nax_uids, scalar_defs


def _stmt_touches_aligned(s: ir.Stmt, aligned: dict[int, _AlignedBufInfo]) -> bool:
  for sub in ir.walk_stmts([s]):
    if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var) and sub.buf.uid in aligned:
      return True
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Var) and x.uid in aligned:
          return True
  return False


def _is_aligned_buf_alias_assign(s: ir.Assign, aligned: dict[int, _AlignedBufInfo]) -> bool:
  """True iff ``s`` is a pure ``BufType`` variable alias of a buffer in ``aligned``."""
  return isinstance(s.var.type, BufType) and isinstance(s.value, ir.Var) and s.value.uid in aligned


def _check_axis_map_stmt(
  s: ir.IndexMap,
  aligned: dict[int, _AlignedBufInfo],
  nax_uids: set[int],
  scalar_defs: dict[int, ir.Expr],
  axis: int = 0,
  *,
  allow_any_axis: bool = False,
) -> bool:
  """Verify ``s`` is strictly independent along ``axis`` (or any single axis matching
  ``nax_uids`` when ``allow_any_axis=True``), registering any written aligned bufs."""
  if s.ordered:
    return not _stmt_touches_aligned(s, aligned)
  if allow_any_axis:
    matches = [k for k, d in enumerate(s.shape) if isinstance(d, ir.Var) and d.uid in nax_uids]
    if not matches:
      return not _stmt_touches_aligned(s, aligned)
    if len(matches) != 1:
      return False
    map_ax = matches[0]
  else:
    if len(s.shape) <= axis or not (isinstance(s.shape[axis], ir.Var) and s.shape[axis].uid in nax_uids):
      return not _stmt_touches_aligned(s, aligned)
    map_ax = axis

  if any(_expr_mentions_any(d, nax_uids) for k, d in enumerate(s.shape) if k != map_ax):
    return False

  iax_uid = s.index[map_ax].uid
  load_outer_uids = {s.index[r].uid for r in range(len(s.shape)) if r != map_ax}
  store_outer_uids = {s.index[r].uid for r in range(map_ax)}
  local_defs = dict(scalar_defs)
  local_defs.update(_collect_single_def_scalars(s.body))
  out_info = _AlignedBufInfo(
    rank=len(s.shape),
    axis=map_ax,
    base_offset_uid=None,
    axis_stride_factors=_shape_axis_stride_factors(s.shape, map_ax, local_defs),
    outer_stride_factors=tuple(_shape_axis_stride_factors(s.shape, r, local_defs) for r in range(map_ax)),
  )

  for sub in ir.walk_stmts(s.body):
    if isinstance(
      sub,
      (
        ir.IndexScatter,
        ir.IndexFilter,
        ir.IndexExpand,
        ir.IndexScan,
        ir.IndexTile,
        ir.IndexWavefront,
        ir.ParLoop,
        ir.CallSub,
      ),
    ):
      return False
    if isinstance(sub, ir.IndexReduce) and any(_expr_mentions_any(d, nax_uids) for d in sub.shape):
      return False
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
          if not _is_exact_axis_index(
            x.index, aligned[x.buf.uid], iax_uid, nax_uids, local_defs, outer_idx_uids=load_outer_uids
          ):
            return False
    if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
      if not _is_exact_axis_index(sub.index, out_info, iax_uid, nax_uids, local_defs, outer_idx_uids=store_outer_uids):
        return False
      aligned[sub.buf.uid] = out_info
  return True


def _find_independent_output_axis(
  fn: ir.Function, slice_spec: list[bool] | list[int | None], axis: int = 0
) -> int | None:
  """Sound static check: every output is strictly independent along a unique output axis ``out_ax``
  whose extent matches the sliced input axis ``nax_uids``. Returns ``out_ax`` or ``None``."""
  aligned, nax_uids, scalar_defs = _init_axis_context(fn, slice_spec, axis=axis)
  if not aligned:
    return None

  for s in fn.body:
    if isinstance(s, (ir.Assign, ir.Alloc, ir.Check, ir.Comment, ir.Release, ir.ReleaseScope, ir.Incref)):
      if isinstance(s, ir.Assign):
        if _is_aligned_buf_alias_assign(s, aligned):
          assert isinstance(s.value, ir.Var)
          aligned[s.var.uid] = aligned[s.value.uid]
        elif _stmt_touches_aligned(s, aligned):
          return None
        elif isinstance(s.value, ir.Var) and s.value.uid in nax_uids:
          nax_uids.add(s.var.uid)
      elif isinstance(s, (ir.Alloc, ir.Check)) and _stmt_touches_aligned(s, aligned):
        return None
      continue
    if not isinstance(s, ir.IndexMap):
      return None
    if not _check_axis_map_stmt(s, aligned, nax_uids, scalar_defs, axis=axis, allow_any_axis=True):
      return None

  if not fn.results:
    return None
  param_by_buf: dict[int, ir.ArrayParam] = {p.buf.uid: p for p in fn.params if isinstance(p, ir.ArrayParam)}
  out_ax: int | None = None
  for r in fn.results:
    if not isinstance(r, ir.ArrayResult):
      return None
    if not (isinstance(r.buf, ir.Var) and r.buf.uid in aligned):
      return None
    p = param_by_buf.get(r.buf.uid)
    if p is not None:
      if not _is_exact_param_view_result(r, p, scalar_defs):
        return None
    elif not _is_full_c_contiguous_result(r, scalar_defs):
      return None
    matches = [k for k, d in enumerate(r.shape) if isinstance(d, ir.Var) and d.uid in nax_uids]
    if len(matches) != 1:
      return None
    r_ax = matches[0]
    if aligned[r.buf.uid].axis != r_ax:
      return None
    if out_ax is None:
      out_ax = r_ax
    elif out_ax != r_ax:
      return None
  return out_ax


def _is_axis0_row_independent(fn: ir.Function, slice_spec: list[bool] | list[int | None]) -> bool:
  """Sound static check: output row ``i`` depends exclusively on sliced inputs' row ``i``."""
  return _find_independent_output_axis(fn, slice_spec, axis=0) == 0


@dataclass(frozen=True)
class _ReduceGroupPlan:
  result_indices: tuple[int, ...]
  merge_fn: Callable
  weighted_mean: bool = False


@dataclass(frozen=True)
class _ReduceStreamPlan:
  groups: tuple[_ReduceGroupPlan, ...]
  n_results: int


@dataclass(frozen=True)
class _ScanStreamPlan:
  merge_fn: Callable
  arity: int
  result_indices: tuple[int, ...]


# Strict homogeneity degree lattice in sliced axis extent `N` for sound `(sum, count)` mean merging:
#   _DEG_ZERO : literal numeric 0 / 0.0 (compatible with both degree 0 and degree -1)
#   _DEG_0    : independent of `N` and global coordinate `i_ax`
#   _DEG_POS1 : positive linear multiple `c * N` (e.g. `N`, `float(N)`, `N * D`)
#   _DEG_NEG1 : strictly homogeneous `v / N` (linear in `1 / N`, e.g. `mean` or `grad(mean)`)
#   _DEG_BAD  : nonlinear / non-homogeneous use of `N` or global coordinate `i_ax`
_DEG_ZERO = "zero"
_DEG_0 = 0
_DEG_POS1 = 1
_DEG_NEG1 = -1
_DEG_BAD = None


def _is_float_scalar_type(tp) -> bool:
  strong = getattr(tp, "strong", tp)
  return getattr(strong, "kind", "") == "f"


def _is_lossless_add_cast(src_tp, dst_tp) -> bool:
  """True iff ``cast(a) + cast(b) == cast(a + b)`` (identity or lossless widening;
  rejects float->int, narrowing, and widening from narrow wrapping integer types)."""
  s = getattr(src_tp, "strong", src_tp)
  d = getattr(dst_tp, "strong", dst_tp)
  if s == d:
    return True
  sk = getattr(s, "kind", "")
  dk = getattr(d, "kind", "")
  ss = int(getattr(s, "itemsize", 0))
  ds = int(getattr(d, "itemsize", 0))
  if sk == "f" and dk == "f":
    return ds >= ss
  if sk == "i" and ss >= 8 and dk == "f":
    return True
  return False


def _merge_add_deg(d0: Any, d1: Any) -> Any:
  if d0 is _DEG_BAD or d1 is _DEG_BAD:
    return _DEG_BAD
  if d0 == _DEG_ZERO:
    return d1 if d1 in (_DEG_ZERO, _DEG_0, _DEG_NEG1) else _DEG_BAD
  if d1 == _DEG_ZERO:
    return d0 if d0 in (_DEG_ZERO, _DEG_0, _DEG_NEG1) else _DEG_BAD
  if d0 == _DEG_0 and d1 == _DEG_0:
    return _DEG_0
  if d0 == _DEG_NEG1 and d1 == _DEG_NEG1:
    return _DEG_NEG1
  return _DEG_BAD


def _merge_branch_deg(d0: Any, d1: Any) -> Any:
  if d0 == d1:
    return d0
  return _merge_add_deg(d0, d1)


def _merge_deg_maps(pre: dict[int, Any], d1: dict[int, Any], d2: dict[int, Any]) -> dict[int, Any]:
  merged: dict[int, Any] = {}
  for uid in pre.keys() | d1.keys() | d2.keys():
    v1 = d1[uid] if uid in d1 else pre.get(uid, _DEG_BAD)
    v2 = d2[uid] if uid in d2 else pre.get(uid, _DEG_BAD)
    merged[uid] = _merge_branch_deg(v1, v2)
  return merged


def _eval_n_degree(
  e: ir.Expr,
  var_deg: dict[int, Any],
  buf_deg: dict[int, Any],
  nax_uids: set[int],
  *,
  aligned: dict[int, _AlignedBufInfo] | None = None,
) -> Any:
  """Evaluate strict homogeneity degree in ``N`` for ``e`` under ``(var_deg, buf_deg)``."""
  if isinstance(e, ir.Const):
    v = e.value
    if not isinstance(v, (bool, np.bool_)) and isinstance(v, (int, float, np.integer, np.floating)):
      if float(v) == 0.0:
        return _DEG_ZERO
    return _DEG_0
  if isinstance(e, ir.Var):
    if e.uid in nax_uids:
      return _DEG_POS1
    return var_deg.get(e.uid, _DEG_0)
  if isinstance(e, ir.Load):
    if not isinstance(e.buf, ir.Var):
      return _DEG_BAD
    buid = e.buf.uid
    # Structural indexing into aligned buffers is verified by _is_exact_axis_index;
    # non-aligned buffer indices must not depend on N or i_ax.
    if aligned is None or buid not in aligned:
      idx_d = _eval_n_degree(e.index, var_deg, buf_deg, nax_uids, aligned=aligned)
      if idx_d not in (_DEG_ZERO, _DEG_0):
        return _DEG_BAD
    return buf_deg.get(buid, _DEG_0)
  if isinstance(e, ir.Cast):
    d = _eval_n_degree(e.arg, var_deg, buf_deg, nax_uids, aligned=aligned)
    if d in (_DEG_ZERO, _DEG_0):
      return d
    if d == _DEG_POS1:
      if _is_float_scalar_type(e.type):
        return _DEG_POS1
      strong = getattr(e.type, "strong", e.type)
      if getattr(strong, "kind", "") in ("i", "u") and int(getattr(strong, "itemsize", 0)) >= 8:
        return _DEG_POS1
      return _DEG_BAD
    if d == _DEG_NEG1:
      return _DEG_NEG1 if _is_float_scalar_type(e.type) else _DEG_BAD
    return _DEG_BAD
  if isinstance(e, ir.Prim):
    op = e.op
    if (
      op == "max"
      and len(e.args) == 2
      and (
        (isinstance(e.args[0], ir.Var) and e.args[0].uid in nax_uids and _is_const_int(e.args[1], 0))
        or (isinstance(e.args[1], ir.Var) and e.args[1].uid in nax_uids and _is_const_int(e.args[0], 0))
      )
    ):
      return _DEG_POS1
    args_d = [_eval_n_degree(a, var_deg, buf_deg, nax_uids, aligned=aligned) for a in e.args]
    if any(d is _DEG_BAD for d in args_d):
      return _DEG_BAD
    if len(args_d) == 1:
      d0 = args_d[0]
      if d0 == _DEG_ZERO:
        return _DEG_ZERO if op in ("neg", "pos", "abs") else _DEG_0
      if d0 == _DEG_0:
        return _DEG_0
      if d0 == _DEG_NEG1 and op in ("neg", "pos"):
        return _DEG_NEG1
      return _DEG_BAD
    if len(args_d) == 2:
      d0, d1 = args_d
      if op in ("add", "sub"):
        return _merge_add_deg(d0, d1)
      if op == "mul":
        if d0 == _DEG_ZERO or d1 == _DEG_ZERO:
          return _DEG_ZERO
        if d0 == _DEG_0 and d1 == _DEG_0:
          return _DEG_0
        if (d0 == _DEG_0 and d1 == _DEG_POS1) or (d0 == _DEG_POS1 and d1 == _DEG_0):
          return _DEG_POS1
        if (d0 == _DEG_0 and d1 == _DEG_NEG1) or (d0 == _DEG_NEG1 and d1 == _DEG_0):
          return _DEG_NEG1
        return _DEG_BAD
      if op == "div":
        if not _is_float_scalar_type(e.type):
          return _DEG_0 if (d0 in (_DEG_ZERO, _DEG_0) and d1 == _DEG_0) else _DEG_BAD
        if d0 == _DEG_ZERO and d1 in (_DEG_0, _DEG_POS1):
          return _DEG_ZERO
        if d0 == _DEG_0 and d1 == _DEG_0:
          return _DEG_0
        if d0 == _DEG_0 and d1 == _DEG_POS1:
          return _DEG_NEG1
        if d0 == _DEG_NEG1 and d1 == _DEG_0:
          return _DEG_NEG1
        return _DEG_BAD
      if d0 in (_DEG_ZERO, _DEG_0) and d1 in (_DEG_ZERO, _DEG_0):
        return _DEG_0
      return _DEG_BAD
    if op == "select" and len(args_d) == 3:
      dc, dt, df = args_d
      if dc not in (_DEG_ZERO, _DEG_0):
        return _DEG_BAD
      return _merge_add_deg(dt, df)
    return _DEG_BAD
  if isinstance(e, ir.RtCall):
    if not e.pure:
      return _DEG_BAD
    for a in e.args:
      if _eval_n_degree(a, var_deg, buf_deg, nax_uids, aligned=aligned) not in (_DEG_ZERO, _DEG_0):
        return _DEG_BAD
    return _DEG_0
  return _DEG_BAD


def _match_linear_scaled_reduce_expr(
  e: ir.Expr,
  red_uids: set[int],
  pure_add_red_uids: set[int],
  var_deg: dict[int, Any],
  buf_deg: dict[int, Any],
  nax_uids: set[int],
  *,
  forbidden_uids: set[int] | None = None,
) -> tuple[int, bool] | None:
  """Match ``e`` as either a direct (or identity-cast) reference to a reduced var ``r in red_uids``,
  OR a linear scalar scaling (with only lossless widening casts) of a single ``pure_add`` reduced
  var (optionally divided once by a degree ``+1`` expression like ``float(N)`` or multiplied once
  by ``1 / float(N)``).

  Returns ``(red_uid, divided_by_n)`` or ``None`` if nonlinear / lossy / invalid.
  """
  if isinstance(e, ir.Var) and e.uid in red_uids:
    return e.uid, False
  if (
    isinstance(e, ir.Cast)
    and isinstance(e.arg, ir.Var)
    and e.arg.uid in red_uids
    and getattr(e.type, "strong", e.type) == getattr(e.arg.type, "strong", e.arg.type)
  ):
    return e.arg.uid, False

  bad_uids = red_uids if forbidden_uids is None else (red_uids | forbidden_uids)

  def _walk_linear(cur: ir.Expr) -> tuple[int, bool] | None:
    if isinstance(cur, ir.Var) and cur.uid in pure_add_red_uids:
      return cur.uid, False
    if isinstance(cur, ir.Cast):
      if not _is_lossless_add_cast(cur.arg.type, cur.type):
        return None
      return _walk_linear(cur.arg)
    if isinstance(cur, ir.Prim):
      if len(cur.args) == 1 and cur.op in ("neg", "pos"):
        return _walk_linear(cur.args[0])
      if len(cur.args) == 2 and cur.op == "div":
        if not _is_float_scalar_type(cur.type):
          return None
        lhs, rhs = cur.args
        if _expr_mentions_any(rhs, bad_uids):
          return None
        hit = _walk_linear(lhs)
        if hit is None:
          return None
        r_uid, div_n = hit
        rd = _eval_n_degree(rhs, var_deg, buf_deg, nax_uids)
        if rd == _DEG_0:
          return r_uid, div_n
        if rd == _DEG_POS1 and not div_n:
          return r_uid, True
        return None
      if len(cur.args) == 2 and cur.op == "mul":
        a0, a1 = cur.args
        m0 = _expr_mentions_any(a0, bad_uids)
        m1 = _expr_mentions_any(a1, bad_uids)
        if m0 and m1:
          return None
        if not m0 and not m1:
          return None
        lin_arg, sc_arg = (a0, a1) if m0 else (a1, a0)
        hit = _walk_linear(lin_arg)
        if hit is None:
          return None
        r_uid, div_n = hit
        sd = _eval_n_degree(sc_arg, var_deg, buf_deg, nax_uids)
        if sd == _DEG_0:
          return r_uid, div_n
        if sd == _DEG_NEG1 and not div_n:
          return r_uid, True
        return None
    return None

  return _walk_linear(e)


def _check_axis_map_degrees(
  s: ir.IndexMap,
  aligned: dict[int, _AlignedBufInfo],
  nax_uids: set[int],
  var_deg: dict[int, Any],
  buf_deg: dict[int, Any],
  *,
  map_ax: int | None,
) -> bool:
  """Verify homogeneity degrees in ``N`` for an ``IndexMap`` and update ``buf_deg`` for written bufs."""
  local_deg = dict(var_deg)
  if map_ax is not None:
    local_deg[s.index[map_ax].uid] = _DEG_BAD
  written_deg: dict[int, Any] = {}

  def _walk(stmts: list[ir.Stmt], cur_deg: dict[int, Any]) -> dict[int, Any] | None:
    d_map = dict(cur_deg)
    for st in stmts:
      if isinstance(st, (ir.Comment, ir.Release, ir.ReleaseScope, ir.Check)):
        continue
      if isinstance(st, ir.Assign):
        if isinstance(st.var.type, BufType):
          return None
        d_map[st.var.uid] = _eval_n_degree(st.value, d_map, buf_deg, nax_uids, aligned=aligned)
      elif isinstance(st, ir.If):
        if _eval_n_degree(st.cond, d_map, buf_deg, nax_uids, aligned=aligned) not in (_DEG_ZERO, _DEG_0):
          return None
        td = _walk(st.then, d_map)
        ed = _walk(st.orelse, d_map)
        if td is None or ed is None:
          return None
        d_map = _merge_deg_maps(d_map, td, ed)
      elif isinstance(st, ir.ForRange):
        for bnd in (st.start, st.stop, st.step):
          if _eval_n_degree(bnd, d_map, buf_deg, nax_uids, aligned=aligned) not in (_DEG_ZERO, _DEG_0):
            return None
        pre_map = dict(d_map)
        iv_uid = st.var.uid
        body_in1 = dict(pre_map)
        body_in1[iv_uid] = _DEG_0
        after1 = _walk(st.body, body_in1)
        if after1 is None:
          return None
        if iv_uid not in pre_map:
          after1.pop(iv_uid, None)
        joined1 = _merge_deg_maps(pre_map, pre_map, after1)
        if joined1 == pre_map:
          d_map = joined1
        else:
          body_in2 = dict(joined1)
          body_in2[iv_uid] = _DEG_0
          after2 = _walk(st.body, body_in2)
          if after2 is None:
            return None
          if iv_uid not in pre_map:
            after2.pop(iv_uid, None)
          joined2 = _merge_deg_maps(pre_map, pre_map, after2)
          if joined2 != joined1:
            return None
          d_map = joined2
      elif isinstance(st, ir.IndexReduce):
        if any(
          _eval_n_degree(d, d_map, buf_deg, nax_uids, aligned=aligned) not in (_DEG_ZERO, _DEG_0) for d in st.shape
        ):
          return None
        rd_map = _walk(st.pre, d_map)
        if rd_map is None:
          return None
        if st.where is not None:
          if _eval_n_degree(st.where, rd_map, buf_deg, nax_uids, aligned=aligned) not in (_DEG_ZERO, _DEG_0):
            return None
        rd_map = _walk(st.body, rd_map)
        if rd_map is None:
          return None
        for f in st.folds:
          vd = _eval_n_degree(f.value, rd_map, buf_deg, nax_uids, aligned=aligned)
          if vd in (_DEG_ZERO, _DEG_0):
            if f.init is not None and _eval_n_degree(f.init, d_map, buf_deg, nax_uids, aligned=aligned) not in (
              _DEG_ZERO,
              _DEG_0,
            ):
              return None
            comb_map = dict(d_map)
            comb_map[f.a.uid] = _DEG_0
            comb_map[f.b.uid] = _DEG_0
            for c in f.carries:
              comb_map[c.a.uid] = _DEG_0
              comb_map[c.b.uid] = _DEG_0
            if f.combine:
              comb_map = _walk(f.combine, comb_map)
              if comb_map is None:
                return None
            if f.combined is not None and _eval_n_degree(
              f.combined, comb_map, buf_deg, nax_uids, aligned=aligned
            ) not in (_DEG_ZERO, _DEG_0):
              return None
            d_map[f.result.uid] = _DEG_0
            for c in f.carries:
              cd = _eval_n_degree(c.value, rd_map, buf_deg, nax_uids, aligned=aligned)
              if cd not in (_DEG_ZERO, _DEG_0):
                return None
              if c.init is not None and _eval_n_degree(c.init, d_map, buf_deg, nax_uids, aligned=aligned) not in (
                _DEG_ZERO,
                _DEG_0,
              ):
                return None
              if c.combined is not None and _eval_n_degree(
                c.combined, comb_map, buf_deg, nax_uids, aligned=aligned
              ) not in (_DEG_ZERO, _DEG_0):
                return None
              d_map[c.result.uid] = _DEG_0
          elif vd == _DEG_NEG1 and f.op == "add" and not f.carries and not f.combine:
            if not (_const_matches_identity(f.init, 0.0, "add") or _const_matches_identity(f.init, 0, "add")):
              return None
            d_map[f.result.uid] = _DEG_NEG1
          else:
            return None
      elif isinstance(st, ir.Store):
        if not isinstance(st.buf, ir.Var):
          return None
        vd = _eval_n_degree(st.value, d_map, buf_deg, nax_uids, aligned=aligned)
        if vd not in (_DEG_ZERO, _DEG_0, _DEG_NEG1):
          return None
        prev = written_deg.get(st.buf.uid, _DEG_ZERO)
        comb = _merge_add_deg(prev, vd)
        if comb is _DEG_BAD:
          return None
        written_deg[st.buf.uid] = comb
      else:
        return None
    return d_map

  if _walk(s.body, local_deg) is None:
    return False
  for buid, wd in written_deg.items():
    buf_deg[buid] = _DEG_0 if wd == _DEG_ZERO else wd
  return True


def _make_add_merge(elt_type) -> Callable:
  out_dt = _np_dtype_for(elt_type)

  def _merge_add(lhs, rhs):
    res = np.add(lhs, rhs)
    return res.astype(out_dt, copy=False) if isinstance(res, np.ndarray) else out_dt.type(res)

  return _merge_add


def _is_const_int(e: ir.Expr, target: int) -> bool:
  e = _strip_int_cast(e)
  return (
    isinstance(e, ir.Const)
    and isinstance(e.value, (int, np.integer))
    and not isinstance(e.value, bool)
    and int(e.value) == target
  )


def _stmt_reads_reduced(s: ir.Stmt, scalar_uids: set[int], buf_uids: set[int]) -> bool:
  if not scalar_uids and not buf_uids:
    return False
  for sub in ir.walk_stmts([s]):
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if scalar_uids and isinstance(x, ir.Var) and x.uid in scalar_uids:
          return True
        if buf_uids and isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in buf_uids:
          return True
  return False


def _verify_batch_loop_body(
  loop: ir.ForRange,
  aligned: dict[int, _AlignedBufInfo],
  nax_uids: set[int],
  local_defs: dict[int, ir.Expr],
  zeroed_allocs: dict[int, Any],
  outer_idx_uids: set[int],
  outer_assigned: set[int],
  forbidden_scalars: set[int],
  forbidden_bufs: set[int],
  *,
  track_n_degree: bool = False,
  var_deg: dict[int, Any] | None = None,
  buf_deg: dict[int, Any] | None = None,
) -> dict[int, tuple[Any, bool]] | None:
  """Verify a batch ``ForRange(0, N, 1)`` accumulates purely additively into zeroed output buffer(s)
  with zero cross-row dependencies or loop-carried scalar state.

  Returns ``{buf_uid: (elt_type, is_weighted_mean)}`` or ``None``.
  """
  iax_uid = loop.var.uid
  batch_assigned: set[int] = set()
  accum_bufs: dict[int, Any] = {}

  for sub in ir.walk_stmts(loop.body):
    if not isinstance(sub, (ir.Assign, ir.Store, ir.ForRange, ir.If, ir.Comment, ir.ReleaseScope)):
      return None
    if isinstance(sub, ir.Assign):
      if isinstance(sub.var.type, BufType):
        return None
      batch_assigned.add(sub.var.uid)
    elif isinstance(sub, ir.Store):
      if not isinstance(sub.buf, ir.Var):
        return None
      buid = sub.buf.uid
      if buid not in zeroed_allocs or buid in aligned or buid in forbidden_bufs:
        return None
      accum_bufs[buid] = zeroed_allocs[buid]

  if not accum_bufs:
    return None
  # Zero mutation of any scalar variable declared outside the batch loop
  if batch_assigned & outer_assigned:
    return None

  accum_uids = set(accum_bufs)
  b_deg_map: dict[int, Any] = {} if buf_deg is None else buf_deg
  accum_deg: dict[int, Any] = {buid: _DEG_ZERO for buid in accum_bufs}

  def _check_expr(e: ir.Expr, defined: set[int], inner_loops: set[int], iax_tainted: set[int]) -> bool:
    stack = [e]
    while stack:
      cur = stack.pop()
      if isinstance(cur, ir.Var):
        if cur.uid in forbidden_scalars:
          return False
        if cur.uid in batch_assigned and cur.uid not in defined:
          return False
      elif isinstance(cur, ir.Load):
        if not isinstance(cur.buf, ir.Var):
          return False
        buid = cur.buf.uid
        if buid in forbidden_bufs or buid in accum_uids:
          return False
        if buid in aligned:
          if not _is_exact_axis_index(
            cur.index, aligned[buid], iax_uid, nax_uids, local_defs, outer_idx_uids=outer_idx_uids | inner_loops
          ):
            return False
          # Still verify every Var in cur.index is definitely assigned and not forbidden
          for ix in ir.walk_expr(cur.index):
            if isinstance(ix, ir.Var):
              if ix.uid in forbidden_scalars:
                return False
              if ix.uid in batch_assigned and ix.uid not in defined:
                return False
            elif isinstance(ix, ir.Load):
              return False
        else:
          if _expr_mentions_any(cur.index, iax_tainted):
            return False
          stack.append(cur.index)
      elif isinstance(cur, ir.Prim):
        stack.extend(cur.args)
      elif isinstance(cur, ir.RtCall):
        if not cur.pure:
          return False
        stack.extend(cur.args)
      elif isinstance(cur, ir.Cast):
        stack.append(cur.arg)
    return True

  def _check_stmts(
    stmts: list[ir.Stmt],
    defined: set[int],
    inner_loops: set[int],
    iax_tainted: set[int],
    cur_deg: dict[int, Any],
  ) -> tuple[set[int], set[int], dict[int, Any]] | None:
    cur_def = set(defined)
    cur_taint = set(iax_tainted)
    d_map = dict(cur_deg)
    for st in stmts:
      if isinstance(st, (ir.Comment, ir.ReleaseScope)):
        continue
      if isinstance(st, ir.Assign):
        if not _check_expr(st.value, cur_def, inner_loops, cur_taint):
          return None
        cur_def.add(st.var.uid)
        if _expr_mentions_any(st.value, cur_taint):
          cur_taint.add(st.var.uid)
        if track_n_degree:
          d_map[st.var.uid] = _eval_n_degree(st.value, d_map, b_deg_map, nax_uids, aligned=aligned)
      elif isinstance(st, ir.ForRange):
        for bnd in (st.start, st.stop, st.step):
          if _expr_mentions_any(bnd, cur_taint) or not _check_expr(bnd, cur_def, inner_loops, cur_taint):
            return None
          if track_n_degree and _eval_n_degree(bnd, d_map, b_deg_map, nax_uids, aligned=aligned) not in (
            _DEG_ZERO,
            _DEG_0,
          ):
            return None
        pre_map = dict(d_map)
        iv_uid = st.var.uid
        body_deg1 = dict(pre_map)
        if track_n_degree:
          body_deg1[iv_uid] = _DEG_0
        inner_res = _check_stmts(st.body, cur_def | {iv_uid}, inner_loops | {iv_uid}, cur_taint, body_deg1)
        if inner_res is None:
          return None
        cur_taint |= inner_res[1]
        if track_n_degree:
          after1 = dict(inner_res[2])
          if iv_uid not in pre_map:
            after1.pop(iv_uid, None)
          joined1 = _merge_deg_maps(pre_map, pre_map, after1)
          if joined1 == pre_map:
            d_map = joined1
          else:
            # Second pass reaches degree fixed point for inner accumulators (e.g. 0.0 -> -1)
            body_deg2 = dict(joined1)
            body_deg2[iv_uid] = _DEG_0
            inner_res2 = _check_stmts(st.body, cur_def | {iv_uid}, inner_loops | {iv_uid}, cur_taint, body_deg2)
            if inner_res2 is None:
              return None
            cur_taint |= inner_res2[1]
            after2 = dict(inner_res2[2])
            if iv_uid not in pre_map:
              after2.pop(iv_uid, None)
            joined2 = _merge_deg_maps(pre_map, pre_map, after2)
            if joined2 != joined1:
              return None
            d_map = joined2
      elif isinstance(st, ir.If):
        if not _check_expr(st.cond, cur_def, inner_loops, cur_taint):
          return None
        if track_n_degree and _eval_n_degree(st.cond, d_map, b_deg_map, nax_uids, aligned=aligned) not in (
          _DEG_ZERO,
          _DEG_0,
        ):
          return None
        t_res = _check_stmts(st.then, cur_def, inner_loops, cur_taint, d_map)
        e_res = _check_stmts(st.orelse, cur_def, inner_loops, cur_taint, d_map)
        if t_res is None or e_res is None:
          return None
        cur_def = t_res[0] & e_res[0]
        cur_taint = t_res[1] | e_res[1]
        if track_n_degree:
          d_map = _merge_deg_maps(d_map, t_res[2], e_res[2])
      elif isinstance(st, ir.Store):
        if not isinstance(st.buf, ir.Var) or st.buf.uid not in accum_uids:
          return None
        res_idx = _resolve_scalar_expr(st.index, local_defs)
        if (
          _expr_mentions_any(st.index, cur_taint) or _expr_mentions_any(res_idx, cur_taint) or _expr_has_load(st.index)
        ):
          return None
        if not _check_expr(st.index, cur_def, inner_loops, cur_taint):
          return None
        if track_n_degree and _eval_n_degree(st.index, d_map, b_deg_map, nax_uids, aligned=aligned) not in (
          _DEG_ZERO,
          _DEG_0,
        ):
          return None
        if st.atomic == "add":
          if not _check_expr(st.value, cur_def, inner_loops, cur_taint):
            return None
          rhs = st.value
        elif st.atomic is None and isinstance(st.value, ir.Prim) and st.value.op == "add" and len(st.value.args) == 2:
          a0, a1 = st.value.args
          idx_key = _expr_key(res_idx)
          if (
            isinstance(a0, ir.Load)
            and isinstance(a0.buf, ir.Var)
            and a0.buf.uid == st.buf.uid
            and _expr_key(_resolve_scalar_expr(a0.index, local_defs)) == idx_key
          ):
            rhs = a1
          elif (
            isinstance(a1, ir.Load)
            and isinstance(a1.buf, ir.Var)
            and a1.buf.uid == st.buf.uid
            and _expr_key(_resolve_scalar_expr(a1.index, local_defs)) == idx_key
          ):
            rhs = a0
          else:
            return None
          if not _check_expr(rhs, cur_def, inner_loops, cur_taint):
            return None
        else:
          return None
        if track_n_degree:
          rd = _eval_n_degree(rhs, d_map, b_deg_map, nax_uids, aligned=aligned)
          if rd not in (_DEG_ZERO, _DEG_0, _DEG_NEG1):
            return None
          comb = _merge_add_deg(accum_deg[st.buf.uid], rd)
          if comb is _DEG_BAD:
            return None
          accum_deg[st.buf.uid] = comb
      else:
        return None
    return cur_def, cur_taint, d_map

  init_deg: dict[int, Any] = dict(var_deg) if var_deg is not None else {}
  init_deg[iax_uid] = _DEG_BAD
  if _check_stmts(loop.body, {iax_uid}, set(), {iax_uid} | nax_uids, init_deg) is None:
    return None
  return {buid: (elt, accum_deg[buid] == _DEG_NEG1) for buid, elt in accum_bufs.items()}


def _verify_batch_accum_tile(
  stmt: ir.IndexTile | ir.ForRange,
  aligned: dict[int, _AlignedBufInfo],
  nax_uids: set[int],
  scalar_defs: dict[int, ir.Expr],
  zeroed_allocs: dict[int, Any],
  outer_scalar_uids: set[int],
  forbidden_scalars: set[int],
  forbidden_bufs: set[int],
  *,
  track_n_degree: bool = False,
  var_deg: dict[int, Any] | None = None,
  buf_deg: dict[int, Any] | None = None,
) -> dict[int, tuple[Any, bool]] | None:
  """Verify an ``IndexTile`` (or top-level ``ForRange``) accumulates purely additively over
  the sliced axis ``nax_uids`` into zeroed output buffer(s) (e.g. fused MLP VJP ``ep_dk``/``ep_dv``)."""
  local_defs = dict(scalar_defs)
  if isinstance(stmt, ir.IndexTile):
    if stmt.stages or any(_expr_mentions_any(d, nax_uids) for d in stmt.shape):
      return None
    local_defs.update(_collect_single_def_scalars(stmt.body))
    outer_vars = {v.uid for v in (*stmt.origin, *stmt.extent)}
    root_stmts = stmt.body
  else:
    local_defs.update(_collect_single_def_scalars([stmt]))
    outer_vars = set()
    root_stmts = [stmt]

  accum_out: dict[int, tuple[Any, bool]] = {}
  found_batch_loop = False
  b_deg_map: dict[int, Any] = {} if buf_deg is None else buf_deg
  outer_deg: dict[int, Any] = dict(var_deg) if var_deg is not None else {}

  def _walk_outer(stmts: list[ir.Stmt], outer_idx: set[int], outer_assigned: set[int]) -> bool:
    nonlocal found_batch_loop
    for s in stmts:
      if isinstance(s, (ir.Comment, ir.ReleaseScope)):
        continue
      if isinstance(s, ir.Assign):
        if isinstance(s.var.type, BufType):
          return False
        if _expr_mentions_any(s.value, forbidden_scalars):
          return False
        if not track_n_degree and _expr_mentions_any(s.value, nax_uids):
          return False
        for x in ir.walk_expr(s.value):
          if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var):
            if x.buf.uid in aligned or x.buf.uid in forbidden_bufs or x.buf.uid in zeroed_allocs:
              return False
        if track_n_degree:
          d = _eval_n_degree(s.value, outer_deg, b_deg_map, nax_uids, aligned=aligned)
          if d not in (_DEG_ZERO, _DEG_0, _DEG_NEG1):
            return False
          outer_deg[s.var.uid] = d
        outer_assigned.add(s.var.uid)
        continue
      if isinstance(s, ir.ForRange):
        if (
          _is_const_int(s.start, 0)
          and isinstance(s.stop, ir.Var)
          and s.stop.uid in nax_uids
          and _is_const_int(s.step, 1)
        ):
          res = _verify_batch_loop_body(
            s,
            aligned,
            nax_uids,
            local_defs,
            zeroed_allocs,
            outer_idx,
            outer_assigned,
            forbidden_scalars,
            forbidden_bufs,
            track_n_degree=track_n_degree,
            var_deg=outer_deg,
            buf_deg=b_deg_map,
          )
          if res is None:
            return False
          found_batch_loop = True
          for buid, (elt, is_w) in res.items():
            if buid in accum_out and accum_out[buid][1] != is_w:
              return False
            accum_out[buid] = (elt, is_w)
          continue
        for bnd in (s.start, s.stop, s.step):
          if _expr_mentions_any(bnd, nax_uids | forbidden_scalars) or _expr_has_load(bnd):
            return False
        if not _walk_outer(s.body, outer_idx | {s.var.uid}, outer_assigned | {s.var.uid}):
          return False
        continue
      return False
    return True

  if not _walk_outer(root_stmts, outer_vars, set(outer_vars) | set(outer_scalar_uids)):
    return None
  if not found_batch_loop or not accum_out:
    return None
  return accum_out


def _try_propagate_linear_add_map(
  s: ir.IndexMap,
  aligned: dict[int, _AlignedBufInfo],
  nax_uids: set[int],
  buf_out_map: dict[int, tuple[int, int]],
  pure_add_groups: set[int],
  weighted_groups: set[int],
  scalar_out_map: dict[int, tuple[int, int]],
) -> list[tuple[int, Any, bool]] | None:
  """Recognize a pure linear copy or unscaled sum-reduction of a single additive reduced buffer
  (e.g. ``for i: arr[i] = sum(dep_ext[i, k] for k in range(1))`` emitted by bias-grad unbroadcast)."""
  if s.ordered or any(_expr_mentions_any(d, nax_uids) for d in s.shape):
    return None
  if _stmt_touches_aligned(s, aligned):
    return None
  if scalar_out_map and _stmt_reads_reduced(s, set(scalar_out_map), set()):
    return None

  # Allow either direct Store(dst, idx, Load(src, ...)) or single IndexReduce(add, init=0) over non-nax axes
  reds: list[ir.IndexReduce] = []
  stores: list[ir.Store] = []
  for sub in s.body:
    if isinstance(sub, (ir.Comment, ir.Release, ir.ReleaseScope)):
      continue
    if isinstance(sub, ir.IndexReduce):
      reds.append(sub)
    elif isinstance(sub, ir.Store):
      stores.append(sub)
    else:
      return None

  if len(stores) != 1 or not isinstance(stores[0].buf, ir.Var):
    return None
  dst_var = stores[0].buf
  if dst_var.uid in buf_out_map or dst_var.uid in aligned:
    return None

  if not reds:
    val = stores[0].value
    if not (isinstance(val, ir.Load) and isinstance(val.buf, ir.Var) and val.buf.uid in buf_out_map):
      return None
    gid, _ = buf_out_map[val.buf.uid]
    if gid not in pure_add_groups:
      return None
    return [(dst_var.uid, dst_var.type.elt, gid in weighted_groups)]

  if len(reds) != 1:
    return None
  red = reds[0]
  if red.where is not None or red.pre or len(red.folds) != 1:
    return None
  if any(_expr_mentions_any(d, nax_uids) for d in red.shape):
    return None
  fold = red.folds[0]
  if fold.op != "add" or fold.carries or not _const_matches_identity(fold.init, 0.0, "add"):
    if not _const_matches_identity(fold.init, 0, "add"):
      return None
  # Red body may only assign a single Load from a pure-add reduced buffer
  load_src: ir.Load | None = None
  if isinstance(fold.value, ir.Load):
    if red.body:
      return None
    load_src = fold.value
  elif isinstance(fold.value, ir.Var) and len(red.body) == 1 and isinstance(red.body[0], ir.Assign):
    ast = red.body[0]
    if ast.var.uid != fold.value.uid or not isinstance(ast.value, ir.Load):
      return None
    load_src = ast.value
  else:
    return None
  if not (isinstance(load_src.buf, ir.Var) and load_src.buf.uid in buf_out_map):
    return None
  gid, _ = buf_out_map[load_src.buf.uid]
  if gid not in pure_add_groups:
    return None
  st_val = stores[0].value
  if not (isinstance(st_val, ir.Var) and st_val.uid == fold.result.uid):
    return None
  return [(dst_var.uid, dst_var.type.elt, gid in weighted_groups)]


def _verify_reduce_stmt_general(
  red: ir.IndexReduce,
  aligned: dict[int, _AlignedBufInfo],
  nax_uids: set[int],
  scalar_defs: dict[int, ir.Expr],
  *,
  outer_idx_uids: set[int] = frozenset(),
  track_n_degree: bool = False,
  var_deg: dict[int, Any] | None = None,
  buf_deg: dict[int, Any] | None = None,
) -> list[tuple[list[ir.Var], Callable, bool, bool]] | None:
  """Verify ``red`` is a sound unmasked, exact-identity associative reduction along ``nax_uids``.

  Returns ``[(result_vars_for_fold, merge_fn, is_pure_add, is_weighted_mean), ...]`` or ``None``.
  """
  if red.where is not None or red.pre or not red.folds or not red.shape:
    return None
  # Find the unique reduction axis matching nax_uids
  matches = [k for k, d in enumerate(red.shape) if isinstance(d, ir.Var) and d.uid in nax_uids]
  if len(matches) != 1:
    return None
  ax_pos = matches[0]
  if any(_expr_mentions_any(d, nax_uids) for k, d in enumerate(red.shape) if k != ax_pos):
    return None
  iax_uid = red.index[ax_pos].uid
  all_outer = outer_idx_uids | {v.uid for k, v in enumerate(red.index) if k != ax_pos}
  local_defs = dict(scalar_defs)
  local_defs.update(_collect_single_def_scalars(red.body))

  for sub in ir.walk_stmts(red.body):
    if isinstance(
      sub,
      (
        ir.IndexReduce,
        ir.IndexScan,
        ir.IndexScatter,
        ir.IndexFilter,
        ir.IndexExpand,
        ir.IndexTile,
        ir.ParLoop,
        ir.CallSub,
      ),
    ):
      return None
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
          if not _is_exact_axis_index(
            x.index, aligned[x.buf.uid], iax_uid, nax_uids, local_defs, outer_idx_uids=all_outer
          ):
            return None

  local_deg: dict[int, Any] = dict(var_deg) if var_deg is not None else {}
  b_deg_map: dict[int, Any] = {} if buf_deg is None else buf_deg
  if track_n_degree:
    local_deg[iax_uid] = _DEG_BAD
    for sub in red.body:
      if isinstance(sub, (ir.Comment, ir.Release, ir.ReleaseScope, ir.Check)):
        continue
      if isinstance(sub, ir.Assign) and not isinstance(sub.var.type, BufType):
        local_deg[sub.var.uid] = _eval_n_degree(sub.value, local_deg, b_deg_map, nax_uids, aligned=aligned)
      else:
        return None

  out_groups: list[tuple[list[ir.Var], Callable, bool, bool]] = []
  for fold in red.folds:
    for e in (fold.value, *(c.value for c in fold.carries)):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
          if not _is_exact_axis_index(
            x.index, aligned[x.buf.uid], iax_uid, nax_uids, local_defs, outer_idx_uids=all_outer
          ):
            return None
    compiled = _compile_fold_combiner(fold)
    if compiled is None:
      return None
    merge_fn, is_exact_id, arity = compiled
    if not is_exact_id:
      return None
    res_vars = [fold.result, *(c.result for c in fold.carries)]
    is_pure_add = arity == 1 and fold.op == "add" and not fold.combine
    is_weighted = False
    if track_n_degree:
      vd = _eval_n_degree(fold.value, local_deg, b_deg_map, nax_uids, aligned=aligned)
      if vd in (_DEG_ZERO, _DEG_0):
        for c in fold.carries:
          if _eval_n_degree(c.value, local_deg, b_deg_map, nax_uids, aligned=aligned) not in (_DEG_ZERO, _DEG_0):
            return None
      elif vd == _DEG_NEG1 and is_pure_add:
        is_weighted = True
      else:
        return None
    out_groups.append((res_vars, merge_fn, is_pure_add, is_weighted))
  return out_groups


def _analyze_streamable_reduce(
  fn: ir.Function,
  slice_spec: list[bool] | list[int | None],
  axis: int = 0,
  *,
  track_n_degree: bool = False,
) -> _ReduceStreamPlan | None:
  """Verify ``fn`` is strictly independent along ``axis`` upstream of 1+ associative
  reductions or zeroed batch accumulations (scalar or coupled ``Fold``+``Carry``,
  ``IndexMap(IndexReduce)``, fused ``IndexTile`` VJP accumulations like ``ep_dk``/``ep_dv``,
  ``mean`` / ``par.grad(mean)`` weighted-mean reductions, single or multi-output tuple,
  axis 0, non-0 axis like vocab ``V``, or cross-axis K-contractions)."""
  aligned, nax_uids, scalar_defs = _init_axis_context(fn, slice_spec, axis=axis)
  if not aligned or not fn.results:
    return None

  # Track registered reduction outputs: var_or_buf_uid -> (group_id, field_idx)
  groups_meta: list[tuple[Callable, int, tuple[Any, ...]]] = []  # (merge_fn, arity, elt_types)
  pure_add_groups: set[int] = set()
  weighted_groups: set[int] = set()
  scalar_out_map: dict[int, tuple[int, int]] = {}
  buf_out_map: dict[int, tuple[int, int]] = {}
  zeroed_allocs: dict[int, Any] = {}
  var_deg: dict[int, Any] = {}
  buf_deg: dict[int, Any] = {}
  outer_scalar_uids: set[int] = set()
  for p in fn.params:
    if isinstance(p, ir.ArrayParam):
      outer_scalar_uids.add(p.offset.uid)
      outer_scalar_uids.update(v.uid for v in p.shape)
      if p.strides is not None:
        outer_scalar_uids.update(v.uid for v in p.strides)
    elif isinstance(p, ir.Var) and not isinstance(p.type, BufType):
      outer_scalar_uids.add(p.uid)
  has_reduction = False

  def _register_groups(
    groups: list[tuple[list[ir.Var], Callable, bool, bool]],
    *,
    store_map: dict[int, tuple[int, bool]] | None = None,
  ) -> None:
    nonlocal has_reduction
    has_reduction = True
    for rvars, mfn, is_add, is_w in groups:
      gid = len(groups_meta)
      extra_w = False
      if store_map is not None:
        for rv in rvars:
          if rv.uid in store_map and store_map[rv.uid][1]:
            extra_w = True
      groups_meta.append((mfn, len(rvars), tuple(rv.type for rv in rvars)))
      if is_add:
        pure_add_groups.add(gid)
      if is_w or extra_w:
        weighted_groups.add(gid)
      for fi, rv in enumerate(rvars):
        if store_map is not None and rv.uid in store_map:
          buid = store_map[rv.uid][0]
          buf_out_map[buid] = (gid, fi)
          zeroed_allocs.pop(buid, None)
        else:
          scalar_out_map[rv.uid] = (gid, fi)

  def _register_add_buf(buid: int, elt_type, *, weighted: bool = False) -> None:
    nonlocal has_reduction
    has_reduction = True
    gid = len(groups_meta)
    groups_meta.append((_make_add_merge(elt_type), 1, (elt_type,)))
    pure_add_groups.add(gid)
    if weighted:
      weighted_groups.add(gid)
    buf_out_map[buid] = (gid, 0)
    zeroed_allocs.pop(buid, None)

  for s in fn.body:
    if isinstance(s, (ir.Assign, ir.Alloc, ir.Check, ir.Comment, ir.Release, ir.ReleaseScope, ir.Incref)):
      if isinstance(s, ir.Alloc):
        if _stmt_touches_aligned(s, aligned) or _stmt_reads_reduced(s, set(), set(buf_out_map)):
          return None
        if s.zero and not s.stack:
          zeroed_allocs[s.var.uid] = s.var.type.elt
      elif isinstance(s, ir.Check):
        if _stmt_touches_aligned(s, aligned) or _stmt_reads_reduced(s, set(), set(buf_out_map)):
          return None
      elif isinstance(s, ir.Assign):
        if _is_aligned_buf_alias_assign(s, aligned):
          assert isinstance(s.value, ir.Var)
          aligned[s.var.uid] = aligned[s.value.uid]
          if s.value.uid in buf_deg:
            buf_deg[s.var.uid] = buf_deg[s.value.uid]
          continue
        if _stmt_touches_aligned(s, aligned) or _stmt_reads_reduced(s, set(), set(buf_out_map)):
          return None
        if not isinstance(s.var.type, BufType):
          outer_scalar_uids.add(s.var.uid)
        if scalar_out_map and _expr_mentions_any(s.value, set(scalar_out_map)):
          pure_add_uids = {uid for uid, (g, _) in scalar_out_map.items() if g in pure_add_groups}
          hit = _match_linear_scaled_reduce_expr(
            s.value, set(scalar_out_map), pure_add_uids, var_deg, buf_deg, nax_uids
          )
          if hit is None:
            return None
          src_uid, div_n = hit
          src_gid, src_fi = scalar_out_map[src_uid]
          src_mfn, src_arity, src_elts = groups_meta[src_gid]
          src_elt = src_elts[src_fi]
          same_dtype = getattr(s.var.type, "strong", s.var.type) == getattr(src_elt, "strong", src_elt)
          if div_n:
            if src_gid not in pure_add_groups or src_gid in weighted_groups:
              return None
            if not same_dtype and not _is_lossless_add_cast(src_elt, s.var.type):
              return None
            new_gid = len(groups_meta)
            groups_meta.append((_make_add_merge(s.var.type), 1, (s.var.type,)))
            pure_add_groups.add(new_gid)
            weighted_groups.add(new_gid)
            scalar_out_map[s.var.uid] = (new_gid, 0)
            var_deg[s.var.uid] = _DEG_NEG1
          elif src_arity == 1:
            if not same_dtype:
              if src_gid not in pure_add_groups or not _is_lossless_add_cast(src_elt, s.var.type):
                return None
              new_mfn = _make_add_merge(s.var.type)
            else:
              new_mfn = src_mfn
            new_gid = len(groups_meta)
            groups_meta.append((new_mfn, 1, (s.var.type,)))
            if src_gid in pure_add_groups:
              pure_add_groups.add(new_gid)
            if src_gid in weighted_groups:
              weighted_groups.add(new_gid)
              var_deg[s.var.uid] = _DEG_NEG1
            scalar_out_map[s.var.uid] = (new_gid, 0)
          else:
            if not same_dtype:
              return None
            scalar_out_map[s.var.uid] = (src_gid, src_fi)
            if src_gid in weighted_groups:
              var_deg[s.var.uid] = _DEG_NEG1
        elif isinstance(s.value, ir.Var):
          if s.value.uid in nax_uids:
            nax_uids.add(s.var.uid)
          elif track_n_degree and not isinstance(s.var.type, BufType):
            var_deg[s.var.uid] = _eval_n_degree(s.value, var_deg, buf_deg, nax_uids, aligned=aligned)
        elif (
          isinstance(s.value, ir.Prim)
          and s.value.op == "max"
          and len(s.value.args) == 2
          and (
            (
              isinstance(s.value.args[0], ir.Var)
              and s.value.args[0].uid in nax_uids
              and _is_const_int(s.value.args[1], 0)
            )
            or (
              isinstance(s.value.args[1], ir.Var)
              and s.value.args[1].uid in nax_uids
              and _is_const_int(s.value.args[0], 0)
            )
          )
        ):
          nax_uids.add(s.var.uid)
        elif track_n_degree and not isinstance(s.var.type, BufType):
          var_deg[s.var.uid] = _eval_n_degree(s.value, var_deg, buf_deg, nax_uids, aligned=aligned)
      continue

    # Unwrap `if N > 0: [IndexReduce, Assign(outer, res)...]` emitted by loop_lift for coupled folds (e.g. Welford)
    if (
      isinstance(s, ir.If)
      and not s.orelse
      and isinstance(s.cond, ir.Prim)
      and s.cond.op == "gt"
      and len(s.cond.args) == 2
      and isinstance(s.cond.args[0], ir.Var)
      and s.cond.args[0].uid in nax_uids
      and isinstance(s.cond.args[1], ir.Const)
      and int(s.cond.args[1].value) == 0
    ):
      if _stmt_reads_reduced(s, set(scalar_out_map), set(buf_out_map)):
        return None
      reds_in_if = [st for st in s.then if isinstance(st, ir.IndexReduce)]
      assigns_in_if = [st for st in s.then if isinstance(st, ir.Assign)]
      if len(reds_in_if) == 1 and len(reds_in_if) + len(assigns_in_if) == len(s.then):
        grps = _verify_reduce_stmt_general(
          reds_in_if[0], aligned, nax_uids, scalar_defs, track_n_degree=track_n_degree, var_deg=var_deg, buf_deg=buf_deg
        )
        if grps is None:
          return None
        _register_groups(grps)
        for ast in assigns_in_if:
          if isinstance(ast.value, ir.Var) and ast.value.uid in scalar_out_map:
            scalar_out_map[ast.var.uid] = scalar_out_map[ast.value.uid]
          elif (
            isinstance(ast.value, ir.Cast) and isinstance(ast.value.arg, ir.Var) and ast.value.arg.uid in scalar_out_map
          ):
            src_gid, src_fi = scalar_out_map[ast.value.arg.uid]
            if getattr(ast.value.type, "strong", ast.value.type) == getattr(
              ast.value.arg.type, "strong", ast.value.arg.type
            ):
              scalar_out_map[ast.var.uid] = (src_gid, src_fi)
            elif src_gid in pure_add_groups and _is_lossless_add_cast(ast.value.arg.type, ast.value.type):
              new_gid = len(groups_meta)
              groups_meta.append((_make_add_merge(ast.var.type), 1, (ast.var.type,)))
              pure_add_groups.add(new_gid)
              if src_gid in weighted_groups:
                weighted_groups.add(new_gid)
              scalar_out_map[ast.var.uid] = (new_gid, 0)
            else:
              return None
          else:
            return None
        continue
      return None

    if isinstance(s, ir.IndexReduce):
      if _stmt_reads_reduced(s, set(scalar_out_map), set(buf_out_map)):
        return None
      grps = _verify_reduce_stmt_general(
        s, aligned, nax_uids, scalar_defs, track_n_degree=track_n_degree, var_deg=var_deg, buf_deg=buf_deg
      )
      if grps is None:
        return None
      _register_groups(grps)
      continue

    if isinstance(s, ir.IndexMap):
      if _stmt_reads_reduced(s, set(scalar_out_map), set()):
        return None
      if buf_out_map and _stmt_reads_reduced(s, set(), set(buf_out_map)):
        prop = _try_propagate_linear_add_map(
          s, aligned, nax_uids, buf_out_map, pure_add_groups, weighted_groups, scalar_out_map
        )
        if prop is None:
          return None
        for dst_uid, dst_elt, dst_w in prop:
          _register_add_buf(dst_uid, dst_elt, weighted=dst_w)
        continue
      # Case A: Upstream axis-independent map along any single axis matching `nax_uids`
      # (supports both standard row-aligned maps and transposes like `X.T @ Y`!)
      nax_matches = [k for k, d in enumerate(s.shape) if isinstance(d, ir.Var) and d.uid in nax_uids]
      if not s.ordered and len(nax_matches) == 1:
        if not _check_axis_map_stmt(s, aligned, nax_uids, scalar_defs, axis=axis, allow_any_axis=True):
          return None
        if track_n_degree and not _check_axis_map_degrees(
          s, aligned, nax_uids, var_deg, buf_deg, map_ax=nax_matches[0]
        ):
          return None
        for sub in ir.walk_stmts(s.body):
          if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
            zeroed_allocs.pop(sub.buf.uid, None)
        continue
      # Case B: Kept-axis IndexMap wrapping 1+ associative IndexReduce(s) along `nax_uids`
      has_inner_nax_reduce = any(
        isinstance(sub, ir.IndexReduce) and any(isinstance(d, ir.Var) and d.uid in nax_uids for d in sub.shape)
        for sub in s.body
      )
      if not has_inner_nax_reduce and not _stmt_touches_aligned(s, aligned):
        if any(_expr_mentions_any(d, nax_uids) for d in s.shape):
          return None
        if track_n_degree and not _check_axis_map_degrees(s, aligned, nax_uids, var_deg, buf_deg, map_ax=None):
          return None
        for sub in ir.walk_stmts(s.body):
          if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
            if sub.buf.uid in buf_out_map:
              return None
            zeroed_allocs.pop(sub.buf.uid, None)
        continue
      if s.ordered or any(_expr_mentions_any(d, nax_uids) for d in s.shape):
        return None
      local_defs = dict(scalar_defs)
      local_defs.update(_collect_single_def_scalars(s.body))
      local_var_deg = dict(var_deg)
      outer_uids = {v.uid for v in s.index}
      all_grps: list[tuple[list[ir.Var], Callable, bool, bool]] = []
      red_tainted: set[int] = set()
      red_var_set: set[int] = set()
      pure_add_red_vars: set[int] = set()
      already_weighted_vars: set[int] = set()
      red_origin: dict[int, tuple[int, bool]] = {}
      inner_store_entries: list[tuple[int, int, Any, bool]] = []
      seen_store_bufs: set[int] = set()

      for sub in s.body:
        if isinstance(sub, (ir.Comment, ir.Release, ir.ReleaseScope)):
          continue
        if isinstance(sub, ir.Assign):
          if isinstance(sub.var.type, BufType) or _stmt_touches_aligned(sub, aligned):
            return None
          if _stmt_reads_reduced(sub, set(), seen_store_bufs | set(buf_out_map)):
            return None
          if _expr_mentions_any(sub.value, red_tainted):
            hit = _match_linear_scaled_reduce_expr(
              sub.value,
              red_var_set,
              pure_add_red_vars,
              local_var_deg,
              buf_deg,
              nax_uids,
              forbidden_uids=red_tainted,
            )
            red_var_set.discard(sub.var.uid)
            pure_add_red_vars.discard(sub.var.uid)
            already_weighted_vars.discard(sub.var.uid)
            red_origin.pop(sub.var.uid, None)
            red_tainted.add(sub.var.uid)
            local_var_deg[sub.var.uid] = _DEG_BAD
            if hit is not None:
              src_u, div_n = hit
              orig_u, prev_div_n = red_origin[src_u]
              if not (div_n and (prev_div_n or orig_u in already_weighted_vars or src_u not in pure_add_red_vars)):
                red_var_set.add(sub.var.uid)
                red_origin[sub.var.uid] = (orig_u, prev_div_n or div_n)
                if src_u in pure_add_red_vars:
                  pure_add_red_vars.add(sub.var.uid)
                if prev_div_n or div_n or orig_u in already_weighted_vars:
                  already_weighted_vars.add(sub.var.uid)
          else:
            red_tainted.discard(sub.var.uid)
            red_var_set.discard(sub.var.uid)
            pure_add_red_vars.discard(sub.var.uid)
            already_weighted_vars.discard(sub.var.uid)
            red_origin.pop(sub.var.uid, None)
            local_var_deg[sub.var.uid] = _eval_n_degree(sub.value, local_var_deg, buf_deg, nax_uids, aligned=aligned)
        elif isinstance(sub, ir.IndexReduce):
          if _stmt_reads_reduced(sub, red_tainted, seen_store_bufs | set(buf_out_map)):
            return None
          grps = _verify_reduce_stmt_general(
            sub,
            aligned,
            nax_uids,
            local_defs,
            outer_idx_uids=outer_uids,
            track_n_degree=track_n_degree,
            var_deg=local_var_deg,
            buf_deg=buf_deg,
          )
          if grps is None:
            return None
          all_grps.extend(grps)
          for rvars, _, is_add, is_w in grps:
            for rv in rvars:
              red_tainted.add(rv.uid)
              red_var_set.add(rv.uid)
              red_origin[rv.uid] = (rv.uid, False)
              local_var_deg[rv.uid] = _DEG_BAD
              if is_add:
                pure_add_red_vars.add(rv.uid)
              if is_w:
                already_weighted_vars.add(rv.uid)
        elif isinstance(sub, ir.Store):
          if (
            not isinstance(sub.buf, ir.Var)
            or sub.buf.uid in buf_out_map
            or sub.buf.uid in seen_store_bufs
            or sub.buf.uid in aligned
            or _stmt_touches_aligned(sub, aligned)
          ):
            return None
          if _expr_mentions_any(sub.index, red_tainted) or _stmt_reads_reduced(
            sub, set(), seen_store_bufs | set(buf_out_map)
          ):
            return None
          hit = _match_linear_scaled_reduce_expr(
            sub.value,
            red_var_set,
            pure_add_red_vars,
            local_var_deg,
            buf_deg,
            nax_uids,
            forbidden_uids=red_tainted,
          )
          if hit is None:
            return None
          src_u, div_n = hit
          orig_u, prev_div_n = red_origin[src_u]
          if div_n and (prev_div_n or orig_u in already_weighted_vars):
            return None
          seen_store_bufs.add(sub.buf.uid)
          inner_store_entries.append((orig_u, sub.buf.uid, sub.buf.type.elt, prev_div_n or div_n))
        else:
          return None

      if not all_grps or not inner_store_entries:
        return None
      for rvars, mfn, is_add, is_w in all_grps:
        if len(rvars) == 1:
          rv = rvars[0]
          matches = [(buid, b_elt, div_n) for ou, buid, b_elt, div_n in inner_store_entries if ou == rv.uid]
          if not matches:
            return None
          for buid, b_elt, div_n in matches:
            same_dt = getattr(b_elt, "strong", b_elt) == getattr(rv.type, "strong", rv.type)
            if not same_dt or div_n:
              if not is_add or (not same_dt and not _is_lossless_add_cast(rv.type, b_elt)):
                return None
              use_mfn = _make_add_merge(b_elt)
            else:
              use_mfn = mfn
            has_reduction = True
            gid = len(groups_meta)
            groups_meta.append((use_mfn, 1, (b_elt,)))
            if is_add:
              pure_add_groups.add(gid)
            if is_w or div_n:
              weighted_groups.add(gid)
            buf_out_map[buid] = (gid, 0)
            zeroed_allocs.pop(buid, None)
        else:
          field_bufs: list[int] = []
          for rv in rvars:
            matches = [(buid, b_elt, div_n) for ou, buid, b_elt, div_n in inner_store_entries if ou == rv.uid]
            if len(matches) != 1:
              return None
            buid, b_elt, div_n = matches[0]
            if div_n or getattr(b_elt, "strong", b_elt) != getattr(rv.type, "strong", rv.type):
              return None
            field_bufs.append(buid)
          has_reduction = True
          gid = len(groups_meta)
          groups_meta.append((mfn, len(rvars), tuple(rv.type for rv in rvars)))
          if is_w:
            weighted_groups.add(gid)
          for fi, buid in enumerate(field_bufs):
            buf_out_map[buid] = (gid, fi)
            zeroed_allocs.pop(buid, None)
      continue

    if isinstance(s, (ir.IndexTile, ir.ForRange)):
      if _stmt_reads_reduced(s, set(scalar_out_map), set(buf_out_map)):
        return None
      accum = _verify_batch_accum_tile(
        s,
        aligned,
        nax_uids,
        scalar_defs,
        zeroed_allocs,
        outer_scalar_uids,
        set(scalar_out_map),
        set(buf_out_map),
        track_n_degree=track_n_degree,
        var_deg=var_deg,
        buf_deg=buf_deg,
      )
      if accum is None:
        return None
      for buid, (elt_type, is_w) in accum.items():
        _register_add_buf(buid, elt_type, weighted=is_w)
      continue

    return None

  if not has_reduction:
    return None

  # Map fn.results to registered groups and verify every used coupled group has all fields present
  group_slots: dict[int, dict[int, list[int]]] = {}
  for res_idx, r in enumerate(fn.results):
    hit: tuple[int, int] | None = None
    if isinstance(r, ir.Var):
      hit = scalar_out_map.get(r.uid)
    elif isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
      if not _is_full_contiguous_or_fortran_result(r, scalar_defs):
        return None
      hit = buf_out_map.get(r.buf.uid)
    if hit is None:
      return None
    gid, fi = hit
    group_slots.setdefault(gid, {}).setdefault(fi, []).append(res_idx)

  plan_groups: list[_ReduceGroupPlan] = []
  for gid, slot_map in group_slots.items():
    mfn, arity, _ = groups_meta[gid]
    if arity == 1:
      if 0 not in slot_map:
        return None
      for ri in slot_map[0]:
        plan_groups.append(_ReduceGroupPlan((ri,), mfn, weighted_mean=(gid in weighted_groups)))
    else:
      if len(slot_map) != arity or any(fi not in slot_map for fi in range(arity)):
        return None
      occ_cnt = len(slot_map[0])
      if any(len(slot_map[fi]) != occ_cnt for fi in range(arity)):
        return None
      for occ in range(occ_cnt):
        plan_groups.append(
          _ReduceGroupPlan(tuple(slot_map[fi][occ] for fi in range(arity)), mfn, weighted_mean=(gid in weighted_groups))
        )

  return _ReduceStreamPlan(tuple(plan_groups), len(fn.results))


def _verify_scan_stmt_general(
  sc: ir.IndexScan,
  aligned: dict[int, _AlignedBufInfo],
  nax_uids: set[int],
  scalar_defs: dict[int, ir.Expr],
  *,
  out_rank: int,
  out_axis: int,
  out_shape: tuple[ir.Expr, ...],
  outer_idx_uids: set[int] = frozenset(),
) -> tuple[list[int], Callable] | None:
  """Verify ``sc`` is an associative prefix scan along ``nax_uids`` (1D or batched ND, scalar or coupled)."""
  if not (isinstance(sc.n, ir.Var) and sc.n.uid in nax_uids):
    return None
  fold = sc.fold
  compiled = _compile_fold_combiner(fold)
  if compiled is None:
    return None
  merge_fn, is_exact_id, arity = compiled
  if not is_exact_id:
    return None

  iax_uid = sc.index.uid
  local_defs = dict(scalar_defs)
  local_defs.update(_collect_single_def_scalars(sc.body))
  for sub in ir.walk_stmts(sc.body):
    if isinstance(sub, (ir.IndexReduce, ir.IndexScan, ir.IndexScatter, ir.IndexFilter, ir.IndexExpand, ir.CallSub)):
      return None
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
          if not _is_exact_axis_index(
            x.index, aligned[x.buf.uid], iax_uid, nax_uids, local_defs, outer_idx_uids=outer_idx_uids
          ):
            return None
  for e in (fold.value, *(c.value for c in fold.carries)):
    for x in ir.walk_expr(e):
      if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
        if not _is_exact_axis_index(
          x.index, aligned[x.buf.uid], iax_uid, nax_uids, local_defs, outer_idx_uids=outer_idx_uids
        ):
          return None

  # Emit must directly store each fold/carry result at exact row-major index into distinct output buffers
  stores = [st for st in sc.emit if isinstance(st, ir.Store)]
  other_emit = [st for st in sc.emit if not isinstance(st, (ir.Store, ir.Comment, ir.Release, ir.ReleaseScope))]
  if len(stores) != arity or other_emit:
    return None

  expected_res = [fold.result, *(c.result for c in fold.carries)]
  res_uid_to_field = {rv.uid: fi for fi, rv in enumerate(expected_res)}
  out_info = _AlignedBufInfo(
    rank=out_rank,
    axis=out_axis,
    base_offset_uid=None,
    axis_stride_factors=_shape_axis_stride_factors(out_shape, out_axis, local_defs),
    outer_stride_factors=tuple(_shape_axis_stride_factors(out_shape, r, local_defs) for r in range(out_axis)),
  )
  out_bufs: list[int | None] = [None] * arity
  for st in stores:
    if not (isinstance(st.buf, ir.Var) and isinstance(st.value, ir.Var) and st.value.uid in res_uid_to_field):
      return None
    if not _is_exact_axis_index(st.index, out_info, iax_uid, nax_uids, local_defs, outer_idx_uids=outer_idx_uids):
      return None
    fi = res_uid_to_field[st.value.uid]
    if out_bufs[fi] is not None:
      return None
    out_bufs[fi] = st.buf.uid

  if any(b is None for b in out_bufs):
    return None
  return [b for b in out_bufs if b is not None], merge_fn


def _analyze_streamable_scan(
  fn: ir.Function, slice_spec: list[bool] | list[int | None], axis: int = 0
) -> _ScanStreamPlan | None:
  """Verify ``fn`` is strictly independent along ``axis`` upstream of a single associative
  1D or batched 2D/ND prefix scan (scalar or coupled ``Fold``+``Carry``)."""
  slice_axes = _normalize_slice_axes(slice_spec, axis)
  if any(ax is not None and ax != axis for ax in slice_axes):
    return None
  aligned, nax_uids, scalar_defs = _init_axis_context(fn, slice_axes, axis=axis)
  if not aligned or not fn.results:
    return None

  scan_out_bufs: list[int] | None = None
  scan_merge_fn: Callable | None = None

  for s in fn.body:
    if isinstance(s, (ir.Assign, ir.Alloc, ir.Check, ir.Comment, ir.Release, ir.ReleaseScope, ir.Incref)):
      if isinstance(s, ir.Assign):
        if _is_aligned_buf_alias_assign(s, aligned):
          assert isinstance(s.value, ir.Var)
          aligned[s.var.uid] = aligned[s.value.uid]
        elif _stmt_touches_aligned(s, aligned):
          return None
        elif isinstance(s.value, ir.Var) and s.value.uid in nax_uids:
          nax_uids.add(s.var.uid)
      elif isinstance(s, (ir.Alloc, ir.Check)) and _stmt_touches_aligned(s, aligned):
        return None
      continue

    if scan_out_bufs is not None:
      return None

    if isinstance(s, ir.IndexScan):
      if axis != 0:
        return None
      hit = _verify_scan_stmt_general(s, aligned, nax_uids, scalar_defs, out_rank=1, out_axis=0, out_shape=(s.n,))
      if hit is None:
        return None
      scan_out_bufs, scan_merge_fn = hit
      continue

    if isinstance(s, ir.IndexMap):
      # Check if this IndexMap wraps a batched IndexScan along `axis` (e.g. `cumsum(X, axis=0)` on `(T, D)`)
      inner_scans = [sub for sub in s.body if isinstance(sub, ir.IndexScan)]
      if inner_scans:
        if s.ordered or len(inner_scans) != 1 or any(isinstance(d, ir.Var) and d.uid in nax_uids for d in s.shape):
          return None
        other_sub = [
          sub
          for sub in s.body
          if not isinstance(sub, (ir.IndexScan, ir.Assign, ir.Comment, ir.Release, ir.ReleaseScope))
        ]
        if other_sub:
          return None
        local_aligned = dict(aligned)
        for sub in s.body:
          if isinstance(sub, ir.Assign):
            if _is_aligned_buf_alias_assign(sub, local_aligned):
              assert isinstance(sub.value, ir.Var)
              local_aligned[sub.var.uid] = local_aligned[sub.value.uid]
            elif _stmt_touches_aligned(sub, local_aligned):
              return None
        sc = inner_scans[0]
        local_defs = dict(scalar_defs)
        local_defs.update(_collect_single_def_scalars(s.body))
        # Reconstruct full output shape by inserting `sc.n` at `axis` into kept-axis shape `s.shape`
        if axis > len(s.shape):
          return None
        full_out_shape = (*s.shape[:axis], sc.n, *s.shape[axis:])
        hit = _verify_scan_stmt_general(
          sc,
          local_aligned,
          nax_uids,
          local_defs,
          out_rank=len(full_out_shape),
          out_axis=axis,
          out_shape=full_out_shape,
          outer_idx_uids={v.uid for v in s.index[:axis]},
        )
        if hit is None:
          return None
        scan_out_bufs, scan_merge_fn = hit
        continue
      # Upstream pure map (reject upstream reductions before scans!)
      if any(isinstance(sub, ir.IndexReduce) for sub in ir.walk_stmts(s.body)):
        return None
      if not _check_axis_map_stmt(s, aligned, nax_uids, scalar_defs, axis=axis):
        return None
      continue

    return None

  if scan_out_bufs is None or scan_merge_fn is None or len(fn.results) != len(scan_out_bufs):
    return None

  buf_to_field = {buid: fi for fi, buid in enumerate(scan_out_bufs)}
  slot_map: dict[int, int] = {}
  for res_idx, r in enumerate(fn.results):
    if not (
      isinstance(r, ir.ArrayResult)
      and isinstance(r.buf, ir.Var)
      and r.buf.uid in buf_to_field
      and _is_full_c_contiguous_result(r, scalar_defs)
      and len(r.shape) > axis
      and isinstance(r.shape[axis], ir.Var)
      and r.shape[axis].uid in nax_uids
    ):
      return None
    slot_map[buf_to_field[r.buf.uid]] = res_idx

  if len(slot_map) != len(scan_out_bufs):
    return None
  return _ScanStreamPlan(
    merge_fn=scan_merge_fn,
    arity=len(scan_out_bufs),
    result_indices=tuple(slot_map[fi] for fi in range(len(scan_out_bufs))),
  )


_SCATTER_MERGE_OPS: dict[str, Callable] = {
  "add": np.add,
  "mul": np.multiply,
  "min": np.minimum,
  "max": np.maximum,
  "bitand": np.bitwise_and,
  "bitor": np.bitwise_or,
  "bitxor": np.bitwise_xor,
}


def _make_binop_merge(op: str, elt_type) -> Callable:
  ufunc = _SCATTER_MERGE_OPS[op]
  out_dt = _np_dtype_for(elt_type)

  def _merge_op(lhs, rhs):
    res = ufunc(lhs, rhs)
    return res.astype(out_dt, copy=False) if isinstance(res, np.ndarray) else out_dt.type(res)

  return _merge_op


def _scatter_identity_matches(init_expr: ir.Expr | None, op: str) -> bool:
  """True iff ``init_expr`` (``None`` for ``Alloc(zero=True)``) is the exact identity of ``op``."""
  if op in ("add", "bitor", "bitxor"):
    if init_expr is None:
      return True
    return _const_matches_identity(init_expr, 0, op) or _const_matches_identity(init_expr, 0.0, op)
  if init_expr is None:
    return False
  if op == "mul":
    return _const_matches_identity(init_expr, 1, "mul") or _const_matches_identity(init_expr, 1.0, "mul")
  if op == "max":
    return _const_matches_identity(init_expr, float("-inf"), "max") or _const_matches_identity(init_expr, None, "max")
  if op == "min":
    return _const_matches_identity(init_expr, float("inf"), "min") or _const_matches_identity(init_expr, None, "min")
  if op == "bitand":
    return _const_matches_identity(init_expr, -1, "bitand")
  return False


def _compile_scatter_fold_combiner(
  fold: ir.Fold,
  buf_init_exprs: list[ir.Expr | None],
  buf_elts: list[Any],
) -> tuple[Callable, int] | None:
  """Analyze a custom ``IndexScatter`` ``ir.Fold`` combiner via ``analyze_combiner_ir``.

  Returns ``(merge_fn, arity)`` iff the combiner is proven associative and commutative,
  every fresh buffer's initialization matches its proven two-sided identity, and the
  combiner compiles cleanly to a vectorized NumPy chunk-merge callable.
  """
  from .algebraic_properties import analyze_combiner_ir

  left_vars = [fold.a, *(c.a for c in fold.carries)]
  right_vars = [fold.b, *(c.b for c in fold.carries)]
  out_exprs = [fold.combined, *(c.combined for c in fold.carries)]
  arity = len(left_vars)
  if len(buf_init_exprs) != arity or len(buf_elts) != arity:
    return None

  laws = analyze_combiner_ir(fold.combine, left_vars, right_vars, out_exprs)
  if not laws or not all(law.associative and law.commutative for law in laws):
    return None

  path_to_id: dict[str, tuple[Any, str | None]] = {}
  for law in laws:
    for idx_p, lp in enumerate(law.leaf_paths):
      id_v = law.identity[idx_p] if (law.identity is not None and idx_p < len(law.identity)) else None
      path_to_id[lp] = (id_v, law.canonical_op)

  for lv, raw_init, elt in zip(left_vars, buf_init_exprs, buf_elts, strict=True):
    id_v, op_h = path_to_id.get(lv.name, (None, fold.op))
    if raw_init is None:
      zero_v: Any = False if elt.kind == "b" else (0.0 if elt.kind == "f" else 0)
      buf_init_const: ir.Expr = ir.Const(zero_v, elt)
    else:
      buf_init_const = raw_init
    if not _const_matches_identity(buf_init_const, id_v, op_h):
      return None

  compiled = _compile_fold_combiner(fold)
  if compiled is None:
    return None
  merge_fn, _, comp_arity = compiled
  if comp_arity != arity:
    return None
  return merge_fn, arity


@dataclass(frozen=True)
class _ScatterTargetPlan:
  result_idx: int
  mode: str  # "fresh_merge" | "copy_chain" | "inplace"
  merge_fn: Callable | None
  target_arg_idx: int | None
  result_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class _ScatterStreamPlan:
  targets: tuple[_ScatterTargetPlan, ...]
  n_results: int
  inplace_arg_indices: tuple[int, ...] = ()


def _match_const_fill_map(s: ir.IndexMap) -> tuple[int, ir.Expr] | None:
  """Match ``IndexMap(shape=..., body=[Store(dst, flat_idx, Const(v))])``."""
  if s.ordered:
    return None
  stores = [sub for sub in s.body if isinstance(sub, ir.Store)]
  others = [sub for sub in s.body if not isinstance(sub, (ir.Store, ir.Comment, ir.Release, ir.ReleaseScope))]
  if len(stores) != 1 or others:
    return None
  st = stores[0]
  if not isinstance(st.buf, ir.Var) or st.atomic is not None:
    return None
  val = st.value
  if isinstance(val, ir.Cast) and isinstance(val.arg, ir.Const):
    val = ir.Const(val.arg.value, val.type)
  if not isinstance(val, ir.Const):
    return None
  return st.buf.uid, val


def _match_full_copy_map(
  s: ir.IndexMap, param_info: dict[int, tuple[int, ir.ArrayParam]], scalar_defs: dict[int, ir.Expr]
) -> tuple[int, int] | None:
  """Match ``IndexMap`` copying an entire un-sliced ``ArrayParam`` into freshly allocated ``dst``."""
  if s.ordered:
    return None
  stores = [sub for sub in s.body if isinstance(sub, ir.Store)]
  others = [sub for sub in s.body if not isinstance(sub, (ir.Store, ir.Comment, ir.Release, ir.ReleaseScope))]
  if len(stores) != 1 or others:
    return None
  st = stores[0]
  if not isinstance(st.buf, ir.Var) or st.atomic is not None:
    return None
  ld = st.value
  if not (isinstance(ld, ir.Load) and isinstance(ld.buf, ir.Var) and ld.buf.uid in param_info):
    return None
  arg_idx, param = param_info[ld.buf.uid]
  if param.writes or len(param.shape) != len(s.shape):
    return None
  for d_map, d_param in zip(s.shape, param.shape, strict=True):
    if _expr_key(_resolve_scalar_expr(d_map, scalar_defs)) != _expr_key(_resolve_scalar_expr(d_param, scalar_defs)):
      return None
  # Verify same element coordinate (load index equals store index + param.offset)
  st_idx_res = _resolve_scalar_expr(st.index, scalar_defs)
  ld_idx_res = _resolve_scalar_expr(ld.index, scalar_defs)
  expected_ld = ir.Prim("add", (param.offset, st_idx_res), ld_idx_res.type)
  if _expr_key(ld_idx_res) != _expr_key(expected_ld) and _expr_key(ld_idx_res) != _expr_key(st_idx_res):
    return None
  return st.buf.uid, arg_idx


def _analyze_streamable_scatter(
  fn: ir.Function, slice_spec: list[bool] | list[int | None], axis: int = 0
) -> _ScatterStreamPlan | None:
  """Verify ``fn`` computes output(s) via ``IndexScatter`` over an independent sliced input axis.

  Supports:
  - Fresh identity-initialized targets (``np.zeros`` / ``par.scatter_add`` / ``scatter_reduce``
    with ``add``, ``mul``, ``min``, ``max``, ``bitand``, ``bitor``, ``bitxor``) merged via
    the exact associative+commutative combiner.
  - Passed-target copy-and-scatter (``out = h.copy(); np.add.at(out, idx, vals); return out``)
    or in-place scatter (``np.add.at(h, idx, vals); return h``), including ``assign``, by
    chaining chunks sequentially so the initial target is applied exactly once.
  - Strictly rejects non-identity fresh initializations and global-index/extent dependencies.
  """
  slice_axes = _normalize_slice_axes(slice_spec, axis)
  aligned, nax_uids, scalar_defs = _init_axis_context(fn, slice_axes, axis=axis)
  if not aligned:
    return None

  param_info: dict[int, tuple[int, ir.ArrayParam]] = {}
  for idx, p in enumerate(fn.params):
    ax = slice_axes[idx] if idx < len(slice_axes) else None
    if ax is None and isinstance(p, ir.ArrayParam):
      param_info[p.buf.uid] = (idx, p)

  fresh_init: dict[int, tuple[Any, ir.Expr | None, bool]] = {}  # uid -> (elt, const_expr_or_None, initialized)
  copy_init: dict[int, tuple[int, Any]] = {}  # uid -> (arg_idx, elt)
  scattered_bufs: dict[int, tuple[str, Any, int | None, Any, int | None]] = {}
  # uid -> (mode, op_or_merge_fn, target_arg_idx, elt, group_id)
  fold_groups: dict[int, tuple[Callable, tuple[int, ...]]] = {}
  read_non_copy_params: set[int] = set()
  written_non_scatter_params: set[int] = set()

  def _record_param_reads(stmt: ir.Stmt) -> None:
    for sub in ir.walk_stmts([stmt]):
      for e in ir.stmt_exprs(sub):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in param_info:
            read_non_copy_params.add(param_info[x.buf.uid][0])

  def _record_param_writes(stmt: ir.Stmt) -> None:
    for sub in ir.walk_stmts([stmt]):
      if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var) and sub.buf.uid in param_info:
        written_non_scatter_params.add(param_info[sub.buf.uid][0])

  def _stmt_reads_any_buf(stmt: ir.Stmt, bufs: set[int]) -> bool:
    if not bufs:
      return False
    for sub in ir.walk_stmts([stmt]):
      for e in ir.stmt_exprs(sub):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in bufs:
            return True
    return False

  for s in fn.body:
    if isinstance(s, (ir.Assign, ir.Alloc, ir.Check, ir.Comment, ir.Release, ir.ReleaseScope, ir.Incref)):
      if isinstance(s, ir.Alloc):
        if _stmt_touches_aligned(s, aligned):
          return None
        if not s.stack and not _expr_mentions_any(s.count, nax_uids):
          fresh_init[s.var.uid] = (s.var.type.elt, None, bool(s.zero))
      elif isinstance(s, ir.Check):
        if _stmt_touches_aligned(s, aligned):
          return None
      elif isinstance(s, ir.Assign):
        if _is_aligned_buf_alias_assign(s, aligned):
          assert isinstance(s.value, ir.Var)
          aligned[s.var.uid] = aligned[s.value.uid]
          continue
        if _stmt_touches_aligned(s, aligned):
          return None
        if _stmt_reads_any_buf(s, set(scattered_bufs)):
          return None
        _record_param_reads(s)
        if isinstance(s.value, ir.Var):
          if isinstance(s.var.type, BufType) and s.value.uid in param_info:
            param_info[s.var.uid] = param_info[s.value.uid]
          elif s.value.uid in nax_uids:
            nax_uids.add(s.var.uid)
        elif isinstance(s.var.type, BufType) and any(
          isinstance(x, ir.Var) and x.uid in param_info for x in ir.walk_expr(s.value)
        ):
          return None
      continue

    if isinstance(s, ir.IndexMap):
      if _stmt_reads_any_buf(s, set(scattered_bufs)):
        return None
      nax_matches = [k for k, d in enumerate(s.shape) if isinstance(d, ir.Var) and d.uid in nax_uids]
      if not s.ordered and len(nax_matches) == 1:
        if not _check_axis_map_stmt(s, aligned, nax_uids, scalar_defs, axis=axis, allow_any_axis=True):
          return None
        _record_param_reads(s)
        _record_param_writes(s)
        for sub in ir.walk_stmts(s.body):
          if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
            if sub.buf.uid in scattered_bufs:
              return None
            fresh_init.pop(sub.buf.uid, None)
            copy_init.pop(sub.buf.uid, None)
        continue
      if _stmt_touches_aligned(s, aligned) or any(_expr_mentions_any(d, nax_uids) for d in s.shape):
        return None
      cf = _match_const_fill_map(s)
      if cf is not None and cf[0] in fresh_init and not fresh_init[cf[0]][2] and cf[0] not in scattered_bufs:
        elt, _, _ = fresh_init[cf[0]]
        fresh_init[cf[0]] = (elt, cf[1], True)
        continue
      cp = _match_full_copy_map(s, param_info, scalar_defs)
      if cp is not None and cp[0] in fresh_init and not fresh_init[cp[0]][2] and cp[0] not in scattered_bufs:
        elt, _, _ = fresh_init[cp[0]]
        fresh_init.pop(cp[0], None)
        copy_init[cp[0]] = (cp[1], elt)
        continue
      _record_param_reads(s)
      _record_param_writes(s)
      for sub in ir.walk_stmts(s.body):
        if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
          if sub.buf.uid in scattered_bufs:
            return None
          fresh_init.pop(sub.buf.uid, None)
          copy_init.pop(sub.buf.uid, None)
      continue

    if isinstance(s, ir.IndexScatter):
      if _expr_mentions_any(s.dest_size, nax_uids) or not s.updates or not s.shape:
        return None
      matches = [k for k, d in enumerate(s.shape) if isinstance(d, ir.Var) and d.uid in nax_uids]
      if len(matches) != 1:
        return None
      ax_pos = matches[0]
      if any(_expr_mentions_any(d, nax_uids) for k, d in enumerate(s.shape) if k != ax_pos):
        return None
      iax_uid = s.index[ax_pos].uid
      all_outer = {v.uid for k, v in enumerate(s.index) if k != ax_pos}
      local_defs = dict(scalar_defs)
      local_defs.update(_collect_single_def_scalars(s.body))
      upd_bufs = {u.buf.uid for u in s.updates if isinstance(u.buf, ir.Var)}
      forbidden_read_bufs = set(scattered_bufs) | upd_bufs

      for sub in ir.walk_stmts(s.body):
        if isinstance(
          sub,
          (
            ir.IndexReduce,
            ir.IndexScan,
            ir.IndexScatter,
            ir.IndexFilter,
            ir.IndexExpand,
            ir.IndexTile,
            ir.ParLoop,
            ir.CallSub,
            ir.Store,
          ),
        ):
          return None
        for e in ir.stmt_exprs(sub):
          for x in ir.walk_expr(e):
            if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var):
              if x.buf.uid in forbidden_read_bufs:
                return None
              if x.buf.uid in aligned:
                if not _is_exact_axis_index(
                  x.index, aligned[x.buf.uid], iax_uid, nax_uids, local_defs, outer_idx_uids=all_outer
                ):
                  return None
              elif x.buf.uid in param_info:
                read_non_copy_params.add(param_info[x.buf.uid][0])
      for e in (
        s.target,
        s.where,
        *(u.value for u in s.updates),
        *(u.target for u in s.updates if u.target is not None),
      ):
        if e is None:
          continue
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var):
            if x.buf.uid in forbidden_read_bufs:
              return None
            if x.buf.uid in aligned:
              if not _is_exact_axis_index(
                x.index, aligned[x.buf.uid], iax_uid, nax_uids, local_defs, outer_idx_uids=all_outer
              ):
                return None
            elif x.buf.uid in param_info:
              read_non_copy_params.add(param_info[x.buf.uid][0])
      for u in s.updates:
        if u.fold is not None:
          fold_exprs = [u.fold.combined, *(c.combined for c in u.fold.carries)]
          for sub in ir.walk_stmts(u.fold.combine):
            fold_exprs.extend(ir.stmt_exprs(sub))
          for e in fold_exprs:
            for x in ir.walk_expr(e):
              if isinstance(x, ir.Load):
                return None

      u_idx = 0
      while u_idx < len(s.updates):
        u = s.updates[u_idx]
        if not isinstance(u.buf, ir.Var):
          return None
        buid = u.buf.uid
        op = u.op
        if op == "fold":
          if u.fold is None:
            return None
          n_carries = len(u.fold.carries)
          if u_idx + 1 + n_carries > len(s.updates):
            return None
          grp_u = s.updates[u_idx : u_idx + 1 + n_carries]
          if any(not isinstance(uk.buf, ir.Var) for uk in grp_u):
            return None
          grp_uids = tuple(uk.buf.uid for uk in grp_u)
          if any(g_uid in scattered_bufs for g_uid in grp_uids):
            return None
          if all(g_uid in fresh_init and fresh_init[g_uid][2] for g_uid in grp_uids):
            buf_inits = [fresh_init[g_uid][1] for g_uid in grp_uids]
            buf_elts = [fresh_init[g_uid][0] for g_uid in grp_uids]
            compiled = _compile_scatter_fold_combiner(u.fold, buf_inits, buf_elts)
            if compiled is None:
              return None
            mfn, arity = compiled
            gid = len(fold_groups) if arity > 1 else None
            if gid is not None:
              fold_groups[gid] = (mfn, grp_uids)
            for g_uid, elt in zip(grp_uids, buf_elts, strict=True):
              scattered_bufs[g_uid] = ("fresh_merge", mfn, None, elt, gid)
              fresh_init.pop(g_uid, None)
          elif all(g_uid in copy_init for g_uid in grp_uids):
            for g_uid in grp_uids:
              arg_idx, elt = copy_init[g_uid]
              scattered_bufs[g_uid] = ("copy_chain", "fold", arg_idx, elt, None)
              copy_init.pop(g_uid, None)
          elif all(g_uid in param_info and param_info[g_uid][1].writes for g_uid in grp_uids):
            for g_uid in grp_uids:
              arg_idx, param = param_info[g_uid]
              scattered_bufs[g_uid] = ("inplace", "fold", arg_idx, param.buf.type.elt, None)
          else:
            return None
          u_idx += 1 + n_carries
          continue

        if buid in scattered_bufs:
          prev_mode, prev_op, _, _, prev_gid = scattered_bufs[buid]
          if prev_mode == "fresh_merge" and prev_gid is None and prev_op == op and op in _SCATTER_MERGE_OPS:
            u_idx += 1
            continue
          return None
        if buid in fresh_init:
          elt, const_expr, is_init = fresh_init[buid]
          if not is_init or op not in _SCATTER_MERGE_OPS or not _scatter_identity_matches(const_expr, op):
            return None
          scattered_bufs[buid] = ("fresh_merge", op, None, elt, None)
          fresh_init.pop(buid, None)
        elif buid in copy_init:
          arg_idx, elt = copy_init[buid]
          if op not in _SCATTER_MERGE_OPS and op != "assign":
            return None
          scattered_bufs[buid] = ("copy_chain", op, arg_idx, elt, None)
          copy_init.pop(buid, None)
        elif buid in param_info and param_info[buid][1].writes:
          arg_idx, param = param_info[buid]
          if op not in _SCATTER_MERGE_OPS and op != "assign":
            return None
          scattered_bufs[buid] = ("inplace", op, arg_idx, param.buf.type.elt, None)
        else:
          return None
        u_idx += 1
      continue

    return None

  if not scattered_bufs:
    return None

  # Ensure copy_chain and inplace target params are never read/written elsewhere or aliased across outputs
  used_chain_args: set[int] = set()
  inplace_args: list[int] = []
  for mode, _, t_arg, _, _ in scattered_bufs.values():
    if mode == "copy_chain":
      assert t_arg is not None
      if t_arg in read_non_copy_params or t_arg in written_non_scatter_params or t_arg in used_chain_args:
        return None
      used_chain_args.add(t_arg)
    elif mode == "inplace":
      assert t_arg is not None
      if t_arg in read_non_copy_params or t_arg in written_non_scatter_params or t_arg in used_chain_args:
        return None
      used_chain_args.add(t_arg)
      inplace_args.append(t_arg)

  if not fn.results:
    if all(mode == "inplace" for mode, _, _, _, _ in scattered_bufs.values()):
      return _ScatterStreamPlan(targets=(), n_results=0, inplace_arg_indices=tuple(sorted(set(inplace_args))))
    return None

  targets: list[_ScatterTargetPlan] = []
  seen_chain_bufs: set[int] = set()
  res_uid_to_idx: dict[int, int] = {}
  for res_idx, r in enumerate(fn.results):
    if not (isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var) and r.buf.uid in scattered_bufs):
      return None
    res_uid_to_idx[r.buf.uid] = res_idx

  emitted_groups: set[int] = set()
  for res_idx, r in enumerate(fn.results):
    assert isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var)
    mode, op_or_fn, t_arg, elt, gid = scattered_bufs[r.buf.uid]
    if mode == "inplace":
      assert t_arg is not None
      target_param = fn.params[t_arg]
      if not isinstance(target_param, ir.ArrayParam) or not _is_exact_param_view_result(r, target_param, scalar_defs):
        return None
      if r.buf.uid in seen_chain_bufs:
        return None
      seen_chain_bufs.add(r.buf.uid)
    elif mode == "copy_chain":
      assert t_arg is not None
      target_param = fn.params[t_arg]
      if not isinstance(target_param, ir.ArrayParam) or not _is_full_c_contiguous_result(
        r, scalar_defs, expected_shape=target_param.shape
      ):
        return None
      if r.buf.uid in seen_chain_bufs:
        return None
      seen_chain_bufs.add(r.buf.uid)
    else:
      if not _is_full_c_contiguous_result(r, scalar_defs):
        return None
    if gid is not None:
      if gid in emitted_groups:
        continue
      grp_mfn, grp_uids = fold_groups[gid]
      if not all(g_uid in res_uid_to_idx for g_uid in grp_uids):
        return None
      grp_res_indices = tuple(res_uid_to_idx[g_uid] for g_uid in grp_uids)
      emitted_groups.add(gid)
      targets.append(
        _ScatterTargetPlan(
          result_idx=grp_res_indices[0],
          mode="fresh_merge",
          merge_fn=grp_mfn,
          target_arg_idx=None,
          result_indices=grp_res_indices,
        )
      )
      continue
    if mode == "fresh_merge":
      mfn = op_or_fn if callable(op_or_fn) else _make_binop_merge(op_or_fn, elt)
    else:
      mfn = None
    targets.append(_ScatterTargetPlan(result_idx=res_idx, mode=mode, merge_fn=mfn, target_arg_idx=t_arg))

  return _ScatterStreamPlan(
    targets=tuple(targets), n_results=len(fn.results), inplace_arg_indices=tuple(sorted(set(inplace_args)))
  )


@dataclass(frozen=True)
class _ConcatStreamPlan:
  kind: str  # "filter" | "expand" | "repeat"
  result_kinds: tuple[str, ...]  # per result leaf: "concat" | "ragged_offsets"
  unknown_val_buf_names: frozenset[str] = frozenset()
  unknown_val_itemsize_sum: int = 0
  per_elem_upper_fn: Callable[[tuple], int | None] | None = None


def _analyze_streamable_filter(
  fn: ir.Function, slice_spec: list[bool] | list[int | None], axis: int = 0
) -> _ConcatStreamPlan | None:
  """Verify ``fn`` performs an axis-0 ``IndexFilter`` followed by value gather(s) along axis 0.

  Strictly rejects returning raw filter indices (e.g. ``np.nonzero``) since chunk-local
  indices would be shifted without an offset.
  """
  if axis != 0:
    return None
  slice_axes = _normalize_slice_axes(slice_spec, axis)
  if any(ax is not None and ax != 0 for ax in slice_axes):
    return None
  aligned, n0_uids, scalar_defs = _init_axis_context(fn, slice_axes, axis=0)
  if not aligned or not fn.results:
    return None

  filter_idx_uid: int | None = None
  filter_cnt_uid: int | None = None
  filtered_out_bufs: set[int] = set()

  for s in fn.body:
    if isinstance(s, (ir.Assign, ir.Alloc, ir.Check, ir.Comment, ir.Release, ir.ReleaseScope, ir.Incref)):
      if isinstance(s, ir.Assign):
        if _is_aligned_buf_alias_assign(s, aligned):
          assert isinstance(s.value, ir.Var)
          aligned[s.var.uid] = aligned[s.value.uid]
          continue
        if _stmt_touches_aligned(s, aligned):
          return None
        if filter_idx_uid is not None and _expr_mentions_any(s.value, {filter_idx_uid}):
          return None
        if isinstance(s.value, ir.Var) and s.value.uid in n0_uids:
          n0_uids.add(s.var.uid)
      elif isinstance(s, (ir.Alloc, ir.Check)) and _stmt_touches_aligned(s, aligned):
        return None
      continue

    if isinstance(s, ir.IndexFilter):
      if filter_idx_uid is not None:
        return None
      if not (isinstance(s.n, ir.Var) and s.n.uid in n0_uids):
        return None
      iax_uid = s.index.uid
      local_defs = dict(scalar_defs)
      local_defs.update(_collect_single_def_scalars(s.body))
      for sub in ir.walk_stmts(s.body):
        if isinstance(
          sub,
          (
            ir.IndexReduce,
            ir.IndexScan,
            ir.IndexScatter,
            ir.IndexFilter,
            ir.IndexExpand,
            ir.IndexTile,
            ir.ParLoop,
            ir.CallSub,
            ir.Store,
          ),
        ):
          return None
        for e in ir.stmt_exprs(sub):
          for x in ir.walk_expr(e):
            if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
              if not _is_exact_axis_index(x.index, aligned[x.buf.uid], iax_uid, n0_uids, local_defs):
                return None
      for x in ir.walk_expr(s.keep):
        if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
          if not _is_exact_axis_index(x.index, aligned[x.buf.uid], iax_uid, n0_uids, local_defs):
            return None
      filter_idx_uid = s.out.uid
      filter_cnt_uid = s.count.uid
      continue

    if isinstance(s, ir.IndexMap):
      if filter_idx_uid is None:
        if not _check_axis_map_stmt(s, aligned, n0_uids, scalar_defs, axis=0):
          return None
        continue
      # Downstream gather map over shape (nnz, *tail)
      assert filter_cnt_uid is not None
      if s.ordered or not s.shape:
        return None
      if not (isinstance(s.shape[0], ir.Var) and s.shape[0].uid == filter_cnt_uid):
        return None
      if any(_expr_mentions_any(d, n0_uids | {filter_cnt_uid}) for d in s.shape[1:]):
        return None
      i_out = s.index[0].uid
      tail_idx = {v.uid for v in s.index[1:]}
      local_defs = dict(scalar_defs)
      local_defs.update(_collect_single_def_scalars(s.body))
      out_info = _AlignedBufInfo(
        rank=len(s.shape),
        axis=0,
        base_offset_uid=None,
        axis_stride_factors=_shape_axis_stride_factors(s.shape, 0, local_defs),
      )
      pos_uids: set[int] = set()
      for sub in s.body:
        if isinstance(sub, (ir.Comment, ir.Release, ir.ReleaseScope, ir.Check)):
          continue
        if isinstance(sub, ir.Assign):
          val_u = _strip_int_cast(sub.value)
          if (
            isinstance(val_u, ir.Load)
            and isinstance(val_u.buf, ir.Var)
            and val_u.buf.uid == filter_idx_uid
            and isinstance(_strip_int_cast(val_u.index), ir.Var)
            and _strip_int_cast(val_u.index).uid == i_out
          ):
            pos_uids.add(sub.var.uid)
            continue
          # Allow compiler-emitted negative-index wrap: select(lt(p, 0), add(p, N), p)
          if isinstance(sub.value, ir.Prim) and sub.value.op == "select" and len(sub.value.args) == 3:
            c_e = sub.value.args[0]
            t_e = _strip_int_cast(sub.value.args[1])
            f_e = _strip_int_cast(sub.value.args[2])
            if (
              isinstance(f_e, ir.Var)
              and f_e.uid in pos_uids
              and isinstance(c_e, ir.Prim)
              and c_e.op == "lt"
              and len(c_e.args) == 2
              and isinstance(_strip_int_cast(c_e.args[0]), ir.Var)
              and _strip_int_cast(c_e.args[0]).uid == f_e.uid
              and _is_const_int(c_e.args[1], 0)
              and isinstance(t_e, ir.Prim)
              and t_e.op == "add"
              and len(t_e.args) == 2
            ):
              ta0 = _strip_int_cast(t_e.args[0])
              ta1 = _strip_int_cast(t_e.args[1])
              if (
                isinstance(ta0, ir.Var) and ta0.uid == f_e.uid and isinstance(ta1, ir.Var) and ta1.uid in n0_uids
              ) or (isinstance(ta1, ir.Var) and ta1.uid == f_e.uid and isinstance(ta0, ir.Var) and ta0.uid in n0_uids):
                pos_uids.add(sub.var.uid)
                continue
          if _expr_uses_tainted_value(sub.value, pos_uids | {filter_idx_uid, i_out}):
            return None
          for x in ir.walk_expr(sub.value):
            if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var):
              if x.buf.uid == filter_idx_uid:
                return None
              if x.buf.uid in aligned:
                pos_local_defs = {k: v for k, v in local_defs.items() if k not in pos_uids}
                if not any(
                  _is_exact_axis_index(
                    x.index, aligned[x.buf.uid], puid, n0_uids, pos_local_defs, outer_idx_uids=tail_idx
                  )
                  for puid in pos_uids
                ):
                  return None
        elif isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
          if sub.buf.uid == filter_idx_uid or sub.buf.uid in aligned:
            return None
          if not _is_exact_axis_index(sub.index, out_info, i_out, {filter_cnt_uid}, local_defs):
            return None
          if _expr_uses_tainted_value(sub.value, pos_uids | {filter_idx_uid, i_out}):
            return None
          for x in ir.walk_expr(sub.value):
            if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var):
              if x.buf.uid == filter_idx_uid:
                return None
              if x.buf.uid in aligned:
                pos_local_defs = {k: v for k, v in local_defs.items() if k not in pos_uids}
                if not any(
                  _is_exact_axis_index(
                    x.index, aligned[x.buf.uid], puid, n0_uids, pos_local_defs, outer_idx_uids=tail_idx
                  )
                  for puid in pos_uids
                ):
                  return None
          filtered_out_bufs.add(sub.buf.uid)
        else:
          return None
      continue

    return None

  if filter_idx_uid is None or filter_cnt_uid is None or not filtered_out_bufs:
    return None

  for r in fn.results:
    if not (
      isinstance(r, ir.ArrayResult)
      and isinstance(r.buf, ir.Var)
      and r.buf.uid in filtered_out_bufs
      and _is_full_c_contiguous_result(r, scalar_defs)
      and r.shape
      and isinstance(r.shape[0], ir.Var)
      and r.shape[0].uid == filter_cnt_uid
    ):
      return None

  return _ConcatStreamPlan(kind="filter", result_kinds=("concat",) * len(fn.results))


def _derive_expand_per_elem_upper(
  s: ir.IndexExpand,
  fn: ir.Function,
  aligned: dict[int, _AlignedBufInfo],
  n0_uids: set[int],
  scalar_defs: dict[int, ir.Expr],
  buf_to_arg_idx: dict[int, int],
) -> Callable[[tuple], int | None] | None:
  """Derive a sound per-input-element upper bound callable ``upper_fn(args) -> int | None``
  for ``IndexExpand.count`` so chunk memory stays strictly within budget."""
  count_defs = dict(scalar_defs)
  count_defs.update(_collect_single_def_scalars(s.count_body))
  resolved = _strip_int_cast(_resolve_scalar_expr(s.count, count_defs))
  if (
    isinstance(resolved, ir.Const)
    and isinstance(resolved.value, (int, np.integer))
    and not isinstance(resolved.value, bool)
  ):
    k = int(resolved.value)
    if k >= 0:
      return lambda _call_args, _k=k: _k
    return None
  if isinstance(resolved, ir.Var):
    for p_idx, p in enumerate(fn.params):
      if isinstance(p, ir.Var) and not isinstance(p.type, BufType) and p.uid == resolved.uid:
        return lambda call_args, _pi=p_idx: max(int(call_args[_pi]), 0) if _pi < len(call_args) else None
  if isinstance(resolved, ir.Load) and isinstance(resolved.buf, ir.Var) and resolved.buf.uid in buf_to_arg_idx:
    buid = resolved.buf.uid
    if buid in aligned and _is_exact_axis_index(resolved.index, aligned[buid], s.index.uid, n0_uids, count_defs):
      arg_idx = buf_to_arg_idx[buid]

      def _max_from_arg(call_args: tuple, _ai: int = arg_idx) -> int:
        arr = call_args[_ai]
        return max(int(np.max(arr)), 0) if arr.size > 0 else 0

      return _max_from_arg
  if isinstance(resolved, ir.Prim) and resolved.op == "select" and len(resolved.args) == 3:
    a1 = _strip_int_cast(resolved.args[1])
    a2 = _strip_int_cast(resolved.args[2])
    if (
      isinstance(a1, ir.Const)
      and isinstance(a2, ir.Const)
      and isinstance(a1.value, (int, np.integer))
      and isinstance(a2.value, (int, np.integer))
      and not isinstance(a1.value, bool)
      and not isinstance(a2.value, bool)
    ):
      ub = max(int(a1.value), int(a2.value), 0)
      return lambda _call_args, _ub=ub: _ub
  return None


def _analyze_streamable_expand(
  fn: ir.Function, slice_spec: list[bool] | list[int | None], axis: int = 0
) -> _ConcatStreamPlan | None:
  """Verify ``fn`` performs an axis-0 ``IndexExpand`` (e.g. ``par.flatmap``) with bounded per-element
  emission count and no global coordinate / extent dependence."""
  if axis != 0:
    return None
  slice_axes = _normalize_slice_axes(slice_spec, axis)
  if any(ax is not None and ax != 0 for ax in slice_axes):
    return None
  aligned, n0_uids, scalar_defs = _init_axis_context(fn, slice_axes, axis=0)
  if not aligned or not fn.results:
    return None

  buf_to_arg_idx: dict[int, int] = {}
  for idx, p in enumerate(fn.params):
    if idx < len(slice_axes) and slice_axes[idx] == 0 and isinstance(p, ir.ArrayParam):
      buf_to_arg_idx[p.buf.uid] = idx

  exp_stmt: ir.IndexExpand | None = None
  upper_fn: Callable[[tuple], int | None] | None = None
  val_bufs: dict[int, ir.Var] = {}
  off_uid: int | None = None
  tot_uid: int | None = None
  alloc_counts: dict[int, ir.Expr] = {}

  for s in fn.body:
    if isinstance(s, (ir.Assign, ir.Alloc, ir.Check, ir.Comment, ir.Release, ir.ReleaseScope, ir.Incref)):
      if isinstance(s, ir.Assign):
        if _is_aligned_buf_alias_assign(s, aligned):
          assert isinstance(s.value, ir.Var)
          aligned[s.var.uid] = aligned[s.value.uid]
        elif _stmt_touches_aligned(s, aligned):
          return None
        elif isinstance(s.value, ir.Var) and s.value.uid in n0_uids:
          n0_uids.add(s.var.uid)
      elif isinstance(s, ir.Alloc):
        if _stmt_touches_aligned(s, aligned):
          return None
        alloc_counts[s.var.uid] = s.count
      elif isinstance(s, ir.Check) and _stmt_touches_aligned(s, aligned):
        return None
      continue

    if isinstance(s, ir.IndexExpand):
      if exp_stmt is not None:
        return None
      if not (isinstance(s.n, ir.Var) and s.n.uid in n0_uids):
        return None
      iax_uid = s.index.uid
      local_defs = dict(scalar_defs)
      local_defs.update(_collect_single_def_scalars(s.count_body))
      local_defs.update(_collect_single_def_scalars(s.emit_body))
      for blk in (s.count_body, s.emit_body):
        for sub in ir.walk_stmts(blk):
          if isinstance(
            sub,
            (
              ir.IndexReduce,
              ir.IndexScan,
              ir.IndexScatter,
              ir.IndexFilter,
              ir.IndexExpand,
              ir.IndexTile,
              ir.ParLoop,
              ir.CallSub,
              ir.Store,
            ),
          ):
            return None
          for e in ir.stmt_exprs(sub):
            for x in ir.walk_expr(e):
              if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
                if not _is_exact_axis_index(x.index, aligned[x.buf.uid], iax_uid, n0_uids, local_defs):
                  return None
      for e in (s.count, *(v for _, v in s.values)):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
            if not _is_exact_axis_index(x.index, aligned[x.buf.uid], iax_uid, n0_uids, local_defs):
              return None
      upper_fn = _derive_expand_per_elem_upper(s, fn, aligned, n0_uids, scalar_defs, buf_to_arg_idx)
      if upper_fn is None:
        return None
      exp_stmt = s
      val_bufs = {vbuf.uid: vbuf for vbuf, _ in s.values}
      off_uid = s.offsets.uid
      tot_uid = s.total.uid
      continue

    if isinstance(s, ir.IndexMap) and exp_stmt is None:
      if not _check_axis_map_stmt(s, aligned, n0_uids, scalar_defs, axis=0):
        return None
      continue

    return None

  if exp_stmt is None or upper_fn is None or off_uid is None or tot_uid is None:
    return None

  rkinds: list[str] = []
  expected_off_len = ir.Prim("add", (exp_stmt.n, ir.Const(1, exp_stmt.n.type)), exp_stmt.n.type)
  expected_off_key = _expr_key(_resolve_scalar_expr(expected_off_len, scalar_defs))
  off_alloc = alloc_counts.get(off_uid)
  off_alloc_key = _expr_key(_resolve_scalar_expr(off_alloc, scalar_defs)) if off_alloc is not None else None
  for r in fn.results:
    if not (isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var)):
      return None
    if not _is_full_c_contiguous_result(r, scalar_defs):
      return None
    if r.buf.uid in val_bufs and r.shape and isinstance(r.shape[0], ir.Var) and r.shape[0].uid == tot_uid:
      rkinds.append("concat")
    elif r.buf.uid == off_uid and len(r.shape) == 1:
      r0_key = _expr_key(_resolve_scalar_expr(r.shape[0], scalar_defs))
      if r0_key != expected_off_key and (off_alloc_key is None or r0_key != off_alloc_key):
        return None
      rkinds.append("ragged_offsets")
    else:
      return None

  return _ConcatStreamPlan(
    kind="expand",
    result_kinds=tuple(rkinds),
    unknown_val_buf_names=frozenset(vb.name for vb in val_bufs.values()),
    unknown_val_itemsize_sum=sum(vb.type.elt.itemsize for vb in val_bufs.values()),
    per_elem_upper_fn=upper_fn,
  )


def _replace_floordiv_by_k(e: ir.Expr, i_out_uid: int, k_key: tuple, synth_var: ir.Var) -> ir.Expr:
  """Replace ``floordiv(i_out, k)`` subexpressions with ``synth_var`` for repeat-index verification."""
  if (
    isinstance(e, ir.Prim)
    and e.op == "floordiv"
    and len(e.args) == 2
    and isinstance(_strip_int_cast(e.args[0]), ir.Var)
    and _strip_int_cast(e.args[0]).uid == i_out_uid
    and _expr_key(e.args[1]) == k_key
  ):
    return synth_var
  if isinstance(e, ir.Cast):
    inner = _replace_floordiv_by_k(e.arg, i_out_uid, k_key, synth_var)
    return e if inner is e.arg else ir.Cast(inner, e.type)
  if isinstance(e, ir.Prim):
    new_args = tuple(_replace_floordiv_by_k(a, i_out_uid, k_key, synth_var) for a in e.args)
    if all(na is oa for na, oa in zip(new_args, e.args, strict=True)):
      return e
    return ir.Prim(e.op, new_args, e.type)
  return e


def _analyze_streamable_repeat(
  fn: ir.Function, slice_spec: list[bool] | list[int | None], axis: int = 0
) -> _ConcatStreamPlan | None:
  """Verify ``fn`` performs fixed-factor axis-0 expansion (e.g. ``np.repeat(x, k)`` or
  ``np.repeat(x, k, axis=0)``) whose output has shape ``(N * k, *tail)``."""
  if axis != 0:
    return None
  slice_axes = _normalize_slice_axes(slice_spec, axis)
  if any(ax is not None and ax != 0 for ax in slice_axes):
    return None
  aligned, n0_uids, scalar_defs = _init_axis_context(fn, slice_axes, axis=0)
  if not aligned or not fn.results:
    return None

  # Track vars equal to `N * k` (uid -> k_expr)
  scaled_n0: dict[int, ir.Expr] = {}
  repeat_out_bufs: dict[int, int] = {}  # buf_uid -> scaled_n0_uid

  for s in fn.body:
    if isinstance(s, (ir.Assign, ir.Alloc, ir.Check, ir.Comment, ir.Release, ir.ReleaseScope, ir.Incref)):
      if isinstance(s, ir.Assign):
        if _is_aligned_buf_alias_assign(s, aligned):
          assert isinstance(s.value, ir.Var)
          aligned[s.var.uid] = aligned[s.value.uid]
        elif _stmt_touches_aligned(s, aligned):
          return None
        elif isinstance(s.value, ir.Var):
          if s.value.uid in n0_uids:
            n0_uids.add(s.var.uid)
          elif s.value.uid in scaled_n0:
            scaled_n0[s.var.uid] = scaled_n0[s.value.uid]
        elif isinstance(s.value, ir.Prim) and s.value.op == "mul" and len(s.value.args) == 2:
          a0, a1 = _strip_int_cast(s.value.args[0]), _strip_int_cast(s.value.args[1])
          if isinstance(a0, ir.Var) and a0.uid in n0_uids and not _expr_mentions_any(a1, n0_uids):
            scaled_n0[s.var.uid] = a1
          elif isinstance(a1, ir.Var) and a1.uid in n0_uids and not _expr_mentions_any(a0, n0_uids):
            scaled_n0[s.var.uid] = a0
      elif isinstance(s, (ir.Alloc, ir.Check)) and _stmt_touches_aligned(s, aligned):
        return None
      continue

    if isinstance(s, ir.IndexMap):
      if s.ordered or not s.shape:
        return None
      d0 = s.shape[0]
      if isinstance(d0, ir.Var) and d0.uid in n0_uids:
        if not _check_axis_map_stmt(s, aligned, n0_uids, scalar_defs, axis=0):
          return None
        continue
      if isinstance(d0, ir.Var) and d0.uid in scaled_n0:
        if any(_expr_mentions_any(d, n0_uids | set(scaled_n0)) for d in s.shape[1:]):
          return None
        k_expr = _resolve_scalar_expr(scaled_n0[d0.uid], scalar_defs)
        k_key = _expr_key(k_expr)
        i_out = s.index[0]
        local_defs = dict(scalar_defs)
        local_defs.update(_collect_single_def_scalars(s.body))
        synth_iax = ir.Var("_rep_iax", i_out.type)
        out_info = _AlignedBufInfo(
          rank=len(s.shape),
          axis=0,
          base_offset_uid=None,
          axis_stride_factors=_shape_axis_stride_factors(s.shape, 0, local_defs),
        )
        coord_tainted: set[int] = {i_out.uid}
        for sub in ir.walk_stmts(s.body):
          if isinstance(
            sub,
            (
              ir.IndexReduce,
              ir.IndexScan,
              ir.IndexScatter,
              ir.IndexFilter,
              ir.IndexExpand,
              ir.IndexTile,
              ir.ParLoop,
              ir.CallSub,
            ),
          ):
            return None
          if isinstance(sub, ir.Assign):
            if _expr_uses_tainted_value(sub.value, coord_tainted):
              coord_tainted.add(sub.var.uid)
          elif isinstance(sub, ir.If):
            if _expr_uses_tainted_value(sub.cond, coord_tainted):
              return None
          elif isinstance(sub, ir.ForRange):
            if any(_expr_uses_tainted_value(bnd, coord_tainted) for bnd in (sub.start, sub.stop, sub.step)):
              return None
          for e in ir.stmt_exprs(sub):
            for x in ir.walk_expr(e):
              if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var):
                if x.buf.uid in aligned:
                  res_idx = _resolve_scalar_expr(x.index, local_defs)
                  rewritten = _replace_floordiv_by_k(res_idx, i_out.uid, k_key, synth_iax)
                  if _expr_mentions_any(rewritten, {i_out.uid}):
                    return None
                  if not _is_exact_axis_index(rewritten, aligned[x.buf.uid], synth_iax.uid, n0_uids, local_defs):
                    return None
                elif _expr_mentions_any(x.index, coord_tainted):
                  return None
          if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
            if sub.buf.uid in aligned:
              return None
            if _expr_uses_tainted_value(sub.value, coord_tainted):
              return None
            if not _is_exact_axis_index(sub.index, out_info, i_out.uid, {d0.uid}, local_defs):
              return None
            repeat_out_bufs[sub.buf.uid] = d0.uid
        continue
      return None

    return None

  if not repeat_out_bufs:
    return None
  for r in fn.results:
    if not (
      isinstance(r, ir.ArrayResult)
      and isinstance(r.buf, ir.Var)
      and r.buf.uid in repeat_out_bufs
      and _is_full_c_contiguous_result(r, scalar_defs)
      and r.shape
      and isinstance(r.shape[0], ir.Var)
      and r.shape[0].uid == repeat_out_bufs[r.buf.uid]
    ):
      return None

  return _ConcatStreamPlan(kind="repeat", result_kinds=("concat",) * len(fn.results))


def _scalar_cache_key(a: Any) -> tuple:
  val = a.item() if isinstance(a, np.generic) else a
  if isinstance(val, bool):
    return (type(a).__name__, str(getattr(a, "dtype", None)), "bool", val)
  if isinstance(val, int):
    return (type(a).__name__, str(getattr(a, "dtype", None)), "int", val)
  if isinstance(val, float):
    if math.isnan(val):
      return (type(a).__name__, str(getattr(a, "dtype", None)), "nan")
    return (type(a).__name__, str(getattr(a, "dtype", None)), "float", val, math.copysign(1.0, val))
  return (type(a).__name__, str(getattr(a, "dtype", None)), "other", val)


def _cached_algebraic_summary(fn, args: tuple, slice_spec: list[bool] | list[int | None], axis: int = 0):
  from .algebraic_properties import _elaborate_no_jit, inspect_algebraic_properties
  from .loop_lift import lift_loops

  slice_axes = _normalize_slice_axes(slice_spec, axis)
  has_closure = bool(getattr(fn, "__closure__", None))
  sig_key = None
  if not has_closure:
    sig_key = (
      fn.__code__,
      tuple(slice_axes),
      tuple(
        (
          "ndarray",
          a.ndim,
          str(a.dtype),
          (*a.shape[:ax], *a.shape[ax + 1 :]) if (ax is not None and a.ndim > ax) else a.shape,
        )
        if isinstance(a, np.ndarray)
        else _scalar_cache_key(a)
        for a, ax in zip(args, slice_axes, strict=True)
      ),
    )
    cached = _SUMMARY_CACHE.get(sig_key)
    if cached is not None:
      return cached
  # Shrink only each argument's sliced axis so contraction/reshape dimensions stay exact
  tiny_args = []
  for a, ax in zip(args, slice_axes, strict=True):
    if isinstance(a, np.ndarray) and ax is not None and a.ndim > ax:
      tiny_shape = (*a.shape[:ax], min(int(a.shape[ax]), 4), *a.shape[ax + 1 :])
      tiny_args.append(np.zeros(tiny_shape, dtype=a.dtype))
    elif isinstance(a, np.ndarray):
      tiny_args.append(np.zeros(a.shape, dtype=a.dtype))
    else:
      tiny_args.append(a)
  try:
    summary = inspect_algebraic_properties(fn, *tiny_args)
    el, _, _ = _elaborate_no_jit(fn, tuple(tiny_args), {})
    if any(isinstance(s, ir.ForRange) for s in ir.walk_stmts(el.function.body)):
      lift_loops(el.function)
    result = (summary, el.function)
  except Exception:  # noqa: BLE001 - fall back to non-streamable diagnostic on opaque inputs
    result = (None, None)
  if sig_key is not None:
    _SUMMARY_CACHE[sig_key] = result
  return result


def _cached_elaborate_2d(
  fn, args: tuple, slice_axes_0: list[int | None], slice_axes_1: list[int | None]
) -> ir.Function | None:
  from .algebraic_properties import _elaborate_no_jit
  from .loop_lift import lift_loops

  tiny_args = []
  for a, ax0, ax1 in zip(args, slice_axes_0, slice_axes_1, strict=True):
    if isinstance(a, np.ndarray):
      shp = list(a.shape)
      if ax0 is not None and a.ndim > ax0:
        shp[ax0] = min(int(shp[ax0]), 4)
      if ax1 is not None and a.ndim > ax1:
        shp[ax1] = min(int(shp[ax1]), 5)
      tiny_args.append(np.zeros(tuple(shp), dtype=a.dtype))
    else:
      tiny_args.append(a)
  try:
    el, _, _ = _elaborate_no_jit(fn, tuple(tiny_args), {})
    if any(isinstance(s, ir.ForRange) for s in ir.walk_stmts(el.function.body)):
      lift_loops(el.function)
    return el.function
  except Exception:  # noqa: BLE001
    return None


def _fmt_bytes(n: int) -> str:
  if n >= 1024**3:
    return f"{n / 1024**3:.2f} GiB"
  if n >= 1024**2:
    return f"{n / 1024**2:.2f} MiB"
  if n >= 1024:
    return f"{n / 1024:.1f} KiB"
  return f"{n} B"


def _budget_error(fn_name: str, report: FootprintReport, budget: int, reason: str) -> MemoryError:
  top = ", ".join(f"{b.name} ({b.kind}, {_fmt_bytes(b.nbytes)})" for b in report.top_buffers(4) if b.nbytes > 0)
  return MemoryError(
    f"{fn_name}() estimated peak live memory {_fmt_bytes(report.peak_bytes)} exceeds "
    f"vram_budget_bytes={_fmt_bytes(budget)} ({reason}). "
    f"Largest live buffers: {top or 'none'}."
  )


def _identify_stream_candidates(args: tuple) -> list[tuple[int, int, list[int | None]]]:
  """Return candidate ``(axis, extent, slice_axes)`` tuples across the largest input array.

  - Always puts ``axis == 0`` first (when ``shape[0] > 1``), followed by non-0 axes
    ordered by descending extent (e.g. vocab axis ``V`` in ``(B, V)`` or contraction axis ``K``).
  - Supports per-argument ``slice_axes: list[int | None]`` so cross-axis contractions like
    ``A(M, K) @ B(K, N)`` propose ``[1, 0]`` (slicing ``A`` on axis 1 and ``B`` on axis 0).
  - Also proposes single-array slices when multiple inputs coincidentally share an extent
    (e.g. pairwise ``Q(N, D)`` and ``R(N, D)``).
  """
  arr_entries = [(i, a) for i, a in enumerate(args) if isinstance(a, np.ndarray) and a.ndim >= 1]
  if not arr_entries:
    return []
  largest_idx, largest = max(arr_entries, key=lambda item: item[1].nbytes)
  candidates: list[tuple[int, int, list[int | None]]] = []
  seen: set[tuple[int | None, ...]] = set()

  def _add(primary_ax: int, extent: int, sa: list[int | None]) -> None:
    key = tuple(sa)
    if key not in seen:
      seen.add(key)
      candidates.append((primary_ax, extent, sa))

  axes_order: list[int] = []
  if largest.shape[0] > 1:
    axes_order.append(0)
  non0 = [ax for ax in range(1, largest.ndim) if largest.shape[ax] > 1]
  non0.sort(key=lambda ax: -largest.shape[ax])
  axes_order.extend(non0)

  for ax in axes_order:
    n_ax = int(largest.shape[ax])
    # 1. Same-axis pairing across all args matching n_ax at `ax`
    same_axes: list[int | None] = [
      ax if (isinstance(a, np.ndarray) and a.ndim > ax and int(a.shape[ax]) == n_ax) else None for a in args
    ]
    _add(ax, n_ax, same_axes)

    # 2. Cross-axis pairing (e.g. A(M, K) @ B(K, N) -> [1, 0])
    cross_axes = list(same_axes)
    alt_axes = list(same_axes)
    has_cross = False
    has_alt = False
    for j, a in enumerate(args):
      if j == largest_idx or not isinstance(a, np.ndarray):
        continue
      other_matches = [k for k in range(a.ndim) if k != ax and int(a.shape[k]) == n_ax]
      if not other_matches:
        continue
      if cross_axes[j] is None:
        cross_axes[j] = other_matches[0]
        alt_axes[j] = other_matches[0]
        has_cross = True
      else:
        # Square/equal-dim arg matching both `ax` and `other_matches[0]` (e.g. A(M, K) @ B(K, K))
        alt_axes[j] = other_matches[0]
        has_alt = True
    if has_cross:
      _add(ax, n_ax, cross_axes)
    if has_alt:
      _add(ax, n_ax, alt_axes)

    # 3. Single-array slice when multiple args happened to share n_ax on `ax`
    if sum(x is not None for x in same_axes) > 1:
      single_axes: list[int | None] = [ax if j == largest_idx else None for j in range(len(args))]
      _add(ax, n_ax, single_axes)

  return candidates


def _slice_args_axes(args: tuple, slice_axes: list[int | None], start: int, stop: int) -> tuple:
  out = []
  for a, ax in zip(args, slice_axes, strict=True):
    if ax is not None and hasattr(a, "ndim") and hasattr(a, "__getitem__") and a.ndim > ax:
      sl = (slice(None),) * ax + (slice(start, stop),)
      out.append(a[sl])
    else:
      out.append(a)
  return tuple(out)


def _slice_args_axis(args: tuple, slice_spec: list[bool] | list[int | None], axis: int, start: int, stop: int) -> tuple:
  return _slice_args_axes(args, _normalize_slice_axes(slice_spec, axis), start, stop)


def _slice_args_2d(
  args: tuple,
  slice_axes_0: list[int | None],
  start0: int,
  stop0: int,
  slice_axes_1: list[int | None],
  start1: int,
  stop1: int,
) -> tuple:
  out = []
  for a, ax0, ax1 in zip(args, slice_axes_0, slice_axes_1, strict=True):
    if not isinstance(a, np.ndarray) or (ax0 is None and ax1 is None):
      out.append(a)
      continue
    sl: list[slice] = [slice(None)] * a.ndim
    if ax0 is not None and a.ndim > ax0:
      sl[ax0] = slice(start0, stop0)
    if ax1 is not None and a.ndim > ax1:
      sl[ax1] = slice(start1, stop1)
    out.append(a[tuple(sl)])
  return tuple(out)


def _unknown_allocs_allowed(unknown_allocs: tuple[str, ...], allowed_prefixes: frozenset[str], max_count: int) -> bool:
  if not unknown_allocs:
    return True
  if not allowed_prefixes or len(unknown_allocs) > max_count:
    return False
  return all(u.rsplit("_", 1)[0] in allowed_prefixes for u in unknown_allocs)


def _choose_chunk_size(
  spec_fn: ir.Function,
  args: tuple,
  slice_spec: list[bool] | list[int | None],
  axis: int,
  extent: int,
  budget: int,
  full_peak: int,
  *,
  max_device_chunks: int | None = None,
  extra_per_elem_bytes: int = 0,
  allowed_unknown_prefixes: frozenset[str] = frozenset(),
  allowed_unknown_count: int = 0,
) -> int | None:
  """Select the largest chunk size along ``slice_spec`` whose estimated peak live bytes stay within
  ``budget`` with zero unbounded/unknown allocations."""
  slice_axes = _normalize_slice_axes(slice_spec, axis)
  if full_peak <= 0:
    sample_args = _slice_args_axes(args, slice_axes, 0, extent)
    rep = estimate_peak_footprint(spec_fn, list(sample_args), max_device_chunks=max_device_chunks)
    ok_unk = _unknown_allocs_allowed(rep.unknown_allocs, allowed_unknown_prefixes, allowed_unknown_count)
    return extent if (rep.peak_bytes + extent * extra_per_elem_bytes <= budget and ok_unk) else None
  est = max(1, int(extent * (budget / full_peak) * 0.85))
  chunk = min(extent - 1, est)
  while chunk >= 1:
    sample_args = _slice_args_axes(args, slice_axes, 0, chunk)
    sample_leaves = list(sample_args)
    rep = estimate_peak_footprint(spec_fn, sample_leaves, max_device_chunks=max_device_chunks)
    ok_unk = _unknown_allocs_allowed(rep.unknown_allocs, allowed_unknown_prefixes, allowed_unknown_count)
    if rep.peak_bytes + chunk * extra_per_elem_bytes <= budget and ok_unk:
      return chunk
    if chunk == 1:
      return None
    chunk = max(1, chunk // 2)
  return None


@dataclass(frozen=True)
class _Map2DStreamPlan:
  out_ax0: int
  extent0: int
  slice_axes_0: list[int | None]
  chunk0: int
  out_ax1: int
  extent1: int
  slice_axes_1: list[int | None]
  chunk1: int


def _choose_chunk_size_2d(
  spec_fn: ir.Function,
  args: tuple,
  slice_axes_0: list[int | None],
  extent0: int,
  slice_axes_1: list[int | None],
  extent1: int,
  budget: int,
  full_peak: int,
  *,
  max_device_chunks: int | None = None,
) -> tuple[int, int] | None:
  """Select balanced 2D tile extents ``(chunk0, chunk1)`` keeping peak working set <= ``budget``."""
  if full_peak > budget > 0:
    scale = math.sqrt((budget / full_peak) * 0.85)
    c0 = max(1, min(extent0, int(extent0 * scale)))
    c1 = max(1, min(extent1, int(extent1 * scale)))
    if c0 == extent0 and c1 == extent1:
      if c0 >= c1 and c0 > 1:
        c0 = max(1, c0 // 2)
      elif c1 > 1:
        c1 = max(1, c1 // 2)
  else:
    c0, c1 = max(1, extent0 // 2), max(1, extent1 // 2)

  while True:
    sample = _slice_args_2d(args, slice_axes_0, 0, c0, slice_axes_1, 0, c1)
    rep = estimate_peak_footprint(spec_fn, list(sample), max_device_chunks=max_device_chunks)
    if rep.peak_bytes <= budget and not rep.unknown_allocs:
      return c0, c1
    if c0 == 1 and c1 == 1:
      return None
    if c0 >= c1 and c0 > 1:
      c0 = max(1, c0 // 2)
    else:
      c1 = max(1, c1 // 2)


def _find_2d_map_plan(
  jfn,
  spec_fn: ir.Function,
  args: tuple,
  budget: int,
  full_peak: int,
  max_dev_chunks: int | None,
) -> _Map2DStreamPlan | None:
  """Find two independent output axes ``(out_ax0, out_ax1)`` and balanced 2D tile sizes
  ``(chunk0, chunk1)`` that keep peak live memory strictly within ``budget``."""
  single_cands: list[tuple[int, list[int | None]]] = []
  seen_sa: set[tuple[int | None, ...]] = set()
  for i, a in enumerate(args):
    if not isinstance(a, np.ndarray) or a.ndim < 1:
      continue
    for ax in range(a.ndim):
      n_ax = int(a.shape[ax])
      if n_ax <= 1:
        continue
      single: list[int | None] = [ax if j == i else None for j in range(len(args))]
      matched: list[int | None] = [
        ax if (isinstance(b, np.ndarray) and b.ndim > ax and int(b.shape[ax]) == n_ax) else None for b in args
      ]
      for sa in (matched, single):
        key = tuple(sa)
        if key not in seen_sa:
          seen_sa.add(key)
          single_cands.append((n_ax, sa))

  verified_1d: list[tuple[int, int, list[int | None]]] = []
  for extent, sa in single_cands:
    _, elab_fn = _cached_algebraic_summary(jfn.fn, args, sa)
    if elab_fn is None or _uses_axis_extent_or_coord_as_value(elab_fn, sa):
      continue
    out_ax = _find_independent_output_axis(elab_fn, sa)
    if out_ax is not None:
      verified_1d.append((out_ax, extent, sa))

  if len(verified_1d) < 2:
    return None

  # Try distinct output-axis pairs, prioritizing largest 2D area first
  pairs: list[tuple[int, int, list[int | None], int, int, list[int | None]]] = []
  for idx_a in range(len(verified_1d)):
    out_a, ext_a, sa_a = verified_1d[idx_a]
    for idx_b in range(idx_a + 1, len(verified_1d)):
      out_b, ext_b, sa_b = verified_1d[idx_b]
      if out_a == out_b:
        continue
      if any(a0 is not None and a1 is not None and a0 == a1 for a0, a1 in zip(sa_a, sa_b, strict=True)):
        continue
      if out_a < out_b:
        pairs.append((out_a, ext_a, sa_a, out_b, ext_b, sa_b))
      else:
        pairs.append((out_b, ext_b, sa_b, out_a, ext_a, sa_a))
  pairs.sort(key=lambda item: -(item[1] * item[4]))

  for out_ax0, ext0, sa0, out_ax1, ext1, sa1 in pairs:
    joint_fn = _cached_elaborate_2d(jfn.fn, args, sa0, sa1)
    if joint_fn is None:
      continue
    if _uses_axis_extent_or_coord_as_value(joint_fn, sa0) or _uses_axis_extent_or_coord_as_value(joint_fn, sa1):
      continue
    _, n0_uids, _ = _init_axis_context(joint_fn, sa0)
    _, n1_uids, _ = _init_axis_context(joint_fn, sa1)
    if not n0_uids or not n1_uids or (n0_uids & n1_uids):
      continue
    if _find_independent_output_axis(joint_fn, sa0) != out_ax0:
      continue
    if _find_independent_output_axis(joint_fn, sa1) != out_ax1:
      continue
    chunks = _choose_chunk_size_2d(
      spec_fn, args, sa0, ext0, sa1, ext1, budget, full_peak, max_device_chunks=max_dev_chunks
    )
    if chunks is not None:
      return _Map2DStreamPlan(
        out_ax0=out_ax0,
        extent0=ext0,
        slice_axes_0=sa0,
        chunk0=chunks[0],
        out_ax1=out_ax1,
        extent1=ext1,
        slice_axes_1=sa1,
        chunk1=chunks[1],
      )
  return None


_LEAF_SLOT = object()


def _is_static_record_leaf(val: Any) -> bool:
  """True for static dataclass metadata fields (e.g. ``str`` or ``None``) that carry zero runtime array leaves."""
  return val is None or isinstance(val, str)


def _flatten_runtime_result(val: Any) -> list[Any]:
  if isinstance(val, tuple):
    out: list[Any] = []
    for item in val:
      out.extend(_flatten_runtime_result(item))
    return out
  if is_dataclass(val) and not isinstance(val, type):
    out = []
    for f in dc_fields(val):
      fv = getattr(val, f.name)
      if _is_static_record_leaf(fv):
        continue
      out.extend(_flatten_runtime_result(fv))
    return out
  return [val]


def _structure_template(val: Any) -> Any:
  """Return a container skeleton (tuples/dataclasses) with runtime leaves replaced by ``_LEAF_SLOT``
  so retaining a template across streaming chunks never pins DeviceArray / GPU allocations while
  preserving static metadata fields (like ``RaggedArray.arrow_format``)."""
  if isinstance(val, tuple):
    return tuple(_structure_template(item) for item in val)
  if is_dataclass(val) and not isinstance(val, type):
    return type(val)(
      *(
        fv if _is_static_record_leaf(fv) else _structure_template(fv)
        for fv in (getattr(val, f.name) for f in dc_fields(val))
      )
    )
  return _LEAF_SLOT


def _materialize_host_leaf(val: Any) -> Any:
  """Convert DeviceArray leaves to host NumPy arrays so chunk GPU allocations are released immediately."""
  from ..backends.device import DeviceArray

  if isinstance(val, DeviceArray):
    return np.asarray(val)
  return val


def _unflatten_runtime_result(template: Any, leaves: list[Any]) -> Any:
  it = iter(leaves)

  def _rebuild(node: Any) -> Any:
    if node is _LEAF_SLOT:
      return next(it)
    if isinstance(node, tuple):
      return tuple(_rebuild(item) for item in node)
    if is_dataclass(node) and not isinstance(node, type):
      return type(node)(*(_rebuild(getattr(node, f.name)) for f in dc_fields(node)))
    return node

  return _rebuild(template)


def _run_chunk_direct(jfn, chunk_args: tuple, backend_name: str):
  from ..api import _PYTHON_FALLBACK

  prev = getattr(_stream_state, "active", False)
  _stream_state.active = True
  try:
    spec, leaves, fixups = jfn._prepare(chunk_args, {}, backend_name, allow_fallback=True)
    if fixups is _PYTHON_FALLBACK:
      return jfn.fn(*chunk_args)
    res = spec._run(leaves)
    for original, converted in fixups:
      if original.flags.writeable:
        np.copyto(original, converted, casting="unsafe")
    return res
  finally:
    _stream_state.active = prev


def _maybe_release_cuda_arenas(backend_name: str) -> int:
  if backend_name == "cuda":
    from ..backends.cuda import release_cached_cuda_arenas

    return int(release_cached_cuda_arenas() or 0)
  return 0


class _TwoStreamPressureAbort(Exception):
  """Internal control-flow signal when mid-stream VRAM pressure downgrades 2-stream to 1-stream."""

  def __init__(self, next_start: int, updated_plan: Any, new_chunk_sz: int, new_budget: int) -> None:
    super().__init__("two-stream live-VRAM pressure fallback")
    self.next_start = next_start
    self.updated_plan = updated_plan
    self.new_chunk_sz = new_chunk_sz
    self.new_budget = new_budget


def _infer_chunk_output_specs(
  fn: ir.Function,
  chunk_args: tuple,
) -> list[tuple[tuple[int, ...], np.dtype, bool]] | None:
  """Infer exact ``(shape, dtype, is_scalar)`` output specs for ``fn`` on ``chunk_args``."""
  if not fn.results:
    return None
  env: dict[int, int] = dict(getattr(fn, "dim_samples", {}) or {})
  for idx, p in enumerate(fn.params):
    if idx >= len(chunk_args):
      break
    lv = chunk_args[idx]
    if isinstance(p, ir.ArrayParam):
      shp = getattr(lv, "shape", ())
      for v, d in zip(p.shape, shp):
        env[v.uid] = int(d)
    elif isinstance(p, ir.Var) and isinstance(lv, (int, np.integer, bool, np.bool_)):
      w = _wrap_int(int(lv), p.type)
      if w is not None:
        env[p.uid] = w

  for stmt in fn.body:
    if isinstance(stmt, ir.Assign) and not isinstance(stmt.var.type, BufType):
      v = _eval_int_expr(stmt.value, env)
      if v is not None:
        env[stmt.var.uid] = v

  specs: list[tuple[tuple[int, ...], np.dtype, bool]] = []
  for res in fn.results:
    if isinstance(res, ir.ArrayResult):
      dims: list[int] = []
      for d_expr in res.shape:
        dv = _eval_int_expr(d_expr, env)
        if dv is None or dv < 0:
          return None
        dims.append(int(dv))
      specs.append((tuple(dims), _np_dtype_for(res.elt), False))
    elif isinstance(res, ir.Var) and not isinstance(res.type, BufType):
      specs.append(((1,), _np_dtype_for(res.type), True))
    else:
      return None
  return specs


def _estimate_chunk_staging_bytes(
  spec_fn: ir.Function,
  sample_args: tuple,
  slice_axes: list[int | None],
  chunk_rep: FootprintReport,
) -> int:
  """Estimate per-slot H2D/D2H staging bytes for one double-buffered CUDA chunk."""
  in_bytes = sum(
    int(a.nbytes) for a, ax in zip(sample_args, slice_axes) if ax is not None and isinstance(a, np.ndarray)
  )
  out_specs = _infer_chunk_output_specs(spec_fn, sample_args)
  if out_specs is not None:
    out_bytes = sum(int(np.prod(shp, dtype=np.int64)) * dt.itemsize for shp, dt, _ in out_specs)
  else:
    out_bytes = int(chunk_rep.peak_temp_bytes)
  return in_bytes + out_bytes


def _write_leaf_to_staging_dptr(
  pipe: Any,
  leaf: Any,
  dst_dptr: int,
  out_dtype: np.dtype,
  nbytes: int,
  stream: int,
  keepalive: list[np.ndarray],
) -> None:
  """Copy a computed chunk output leaf into ``dst_dptr`` on ``stream`` for async D2H."""
  if nbytes <= 0 or dst_dptr == 0:
    return
  dev = getattr(pipe, "_device", None)
  cp = (
    getattr(getattr(dev, "driver", None), "cp", None)
    if (dev is not None and not getattr(dev, "simulated", True))
    else None
  )
  if cp is not None and getattr(leaf, "__parakeet_device_array__", False) and getattr(leaf, "on_device", False):
    dev_buf = getattr(leaf, "_dev_buf", None)
    src_dptr = getattr(dev_buf, "ptr", None)
    if src_dptr is None:
      src_dptr = getattr(getattr(dev_buf, "data", None), "ptr", None)
    if src_dptr:
      cp.cuda.runtime.memcpyAsync(
        int(dst_dptr),
        int(src_dptr),
        int(nbytes),
        cp.cuda.runtime.memcpyDeviceToDevice,
        int(stream),
      )
      return

  host_val = _materialize_host_leaf(leaf)
  arr = np.ascontiguousarray(np.asarray(host_val, dtype=out_dtype))
  keepalive.append(arr)
  pipe._rt.htod_async(int(dst_dptr), int(arr.ctypes.data), int(nbytes), int(stream))


def _run_map_two_stream(
  jfn: Any,
  spec: Any,
  args: tuple,
  backend_name: str,
  slice_axes: list[int | None],
  out_ax: int,
  extent: int,
  chunk_sz: int,
  budget: int,
  exec_plan: Any,
  engine: Any,
  *,
  auto_mode: bool,
  chunk_peak_bytes: int,
  chunk_staging_bytes: int,
  adapt_chunk_sz_fn: Callable[..., tuple[int, int]],
  estimate_chunk_peak_fn: Callable[[int], int] | None = None,
) -> tuple[bool, Any]:
  """Execute an independent chunked CUDA ``map`` through :class:`TwoStreamChunkPipeline`.

  Returns ``(True, result)`` when executed through the pipeline, or ``(False, None)``
  to fall back cleanly to the 1-stream sequential loop.
  """
  from ..backends import cuda as _cuda_backend
  from ..runtime.engine import PressureStep

  sliced_indices = [
    idx for idx, (a, ax) in enumerate(zip(args, slice_axes)) if ax is not None and isinstance(a, np.ndarray)
  ]
  if not sliced_indices:
    return False, None

  starts = list(range(0, extent, chunk_sz))
  stops = [min(s + chunk_sz, extent) for s in starts]
  n_chunks = len(starts)
  if n_chunks < 2:
    return False, None

  all_specs: list[list[tuple[tuple[int, ...], np.dtype, bool]]] = []
  for s0, s1 in zip(starts, stops):
    sp = _infer_chunk_output_specs(spec.function, _slice_args_axes(args, slice_axes, s0, s1))
    if sp is None:
      return False, None
    all_specs.append(sp)

  pipe = _cuda_backend.create_two_stream_pipeline()
  if pipe is None:
    return False, None

  out_arr: np.ndarray | None = None
  out_tuple: list[np.ndarray] | None = None
  is_tuple_out: list[bool | None] = [None]
  slot_keepalive: list[list[np.ndarray]] = [[], []]
  cur_plan = exec_plan
  cur_chunk_sz = chunk_sz
  cur_budget = budget
  delivered_stop = 0
  use_dev_inputs = (
    pipe._device is not None
    and not getattr(pipe._device, "simulated", True)
    and getattr(pipe._device, "_native", None) is not None
  )

  def _get_inputs(i: int):
    c_args = _slice_args_axes(args, slice_axes, starts[i], stops[i])
    arrs = tuple(np.ascontiguousarray(c_args[idx]) for idx in sliced_indices)
    return arrs[0] if len(arrs) == 1 else arrs

  def _get_output_specs(i: int):
    sp = all_specs[i]
    if len(sp) == 1:
      return (sp[0][0], sp[0][1])
    return [(shp, dt) for shp, dt, _ in sp]

  def _compute_fn(i: int, slot) -> None:
    slot_keepalive[slot.slot_idx].clear()
    c_args = list(_slice_args_axes(args, slice_axes, starts[i], stops[i]))
    if use_dev_inputs and slot.input_device_arrays:
      for k, arg_idx in enumerate(sliced_indices):
        c_args[arg_idx] = slot.input_device_arrays[k]
    else:
      for k, arg_idx in enumerate(sliced_indices):
        c_args[arg_idx] = slot.input_pinned[k]
    part = _run_chunk_direct(jfn, tuple(c_args), backend_name)
    if is_tuple_out[0] is None:
      is_tuple_out[0] = isinstance(part, tuple)
    part_leaves = list(part) if isinstance(part, tuple) else [part]
    for k, (leaf, (_shp, dt, _is_sc)) in enumerate(zip(part_leaves, all_specs[i])):
      _write_leaf_to_staging_dptr(
        pipe,
        leaf,
        slot.output_dptrs[k],
        dt,
        slot.output_nbytes[k],
        slot.compute_stream,
        slot_keepalive[slot.slot_idx],
      )
    del part_leaves, part

  def _on_output_ready(i: int, host_out: Any) -> None:
    nonlocal out_arr, out_tuple, delivered_stop, cur_plan, cur_chunk_sz, cur_budget
    s0, s1 = starts[i], stops[i]
    sl_write = (slice(None),) * out_ax + (slice(s0, s1),)
    sp = all_specs[i]
    host_leaves = [host_out] if len(sp) == 1 else list(host_out)
    if is_tuple_out[0]:
      if out_tuple is None:
        out_tuple = [
          np.empty((*hl.shape[:out_ax], extent, *hl.shape[out_ax + 1 :]), dtype=hl.dtype) for hl in host_leaves
        ]
      for dst, hl in zip(out_tuple, host_leaves, strict=True):
        dst[sl_write] = hl
    else:
      hl0 = host_leaves[0]
      if out_arr is None:
        out_arr = np.empty((*hl0.shape[:out_ax], extent, *hl0.shape[out_ax + 1 :]), dtype=hl0.dtype)
      out_arr[sl_write] = hl0
    delivered_stop = s1

    if auto_mode and delivered_stop < extent:
      live = _live_cuda_budget()
      if live is not None:
        updated, step = engine.adapt_under_pressure(
          cur_plan,
          live_free_bytes=live[1],
          chunk_peak_bytes=chunk_peak_bytes,
          chunk_staging_bytes=chunk_staging_bytes,
          current_chunk_size=cur_chunk_sz,
          evict_fn=lambda: int(_maybe_release_cuda_arenas(backend_name) or 0),
          requery_free_fn=lambda: (_live_cuda_budget() or (None, None, None))[1],
          estimate_chunk_peak_fn=estimate_chunk_peak_fn,
        )
        cur_plan = updated
        cur_budget = updated.budget_bytes
        if step in (PressureStep.DROP_TO_1STREAM, PressureStep.SHRINK_CHUNK):
          raise _TwoStreamPressureAbort(
            delivered_stop,
            updated,
            int(updated.chunk_size or cur_chunk_sz),
            updated.budget_bytes,
          )

  def _live_budget_for_pipe() -> int | None:
    if auto_mode:
      live = _live_cuda_budget()
      if live is not None:
        return max(1, live[0] - cur_plan.vendor_workspace_bytes)
    return cur_plan.effective_budget_bytes

  # Account for the live computed chunk output alongside both staging slots
  extra_working = max(0, int(chunk_peak_bytes))
  abort: _TwoStreamPressureAbort | None = None
  with pipe:
    try:
      stats = pipe.run(
        n_chunks,
        get_inputs=_get_inputs,
        get_output_specs=_get_output_specs,
        compute_fn=_compute_fn,
        on_output_ready=_on_output_ready,
        live_budget_fn=_live_budget_for_pipe,
        extra_working_bytes=extra_working,
      )
      engine.record_overlap_stats(stats)
    except _TwoStreamPressureAbort as exc:
      abort = exc
    finally:
      slot_keepalive[0].clear()
      slot_keepalive[1].clear()

  if abort is not None:
    rem_start = abort.next_start
    rem_chunk_sz = abort.new_chunk_sz
    rem_budget = abort.new_budget
    if rem_start < extent:
      rem_chunk_sz, rem_budget = adapt_chunk_sz_fn(rem_chunk_sz, rem_budget, plan_override=abort.updated_plan)
    while rem_start < extent:
      rem_stop = min(rem_start + rem_chunk_sz, extent)
      part = _run_chunk_direct(jfn, _slice_args_axes(args, slice_axes, rem_start, rem_stop), backend_name)
      sl_write = (slice(None),) * out_ax + (slice(rem_start, rem_stop),)
      if isinstance(part, tuple):
        leaves_part = [np.asarray(p) for p in part]
        if out_tuple is None:
          out_tuple = [
            np.empty((*lp.shape[:out_ax], extent, *lp.shape[out_ax + 1 :]), dtype=lp.dtype) for lp in leaves_part
          ]
        for dst, lp in zip(out_tuple, leaves_part, strict=True):
          dst[sl_write] = lp
        del leaves_part
      else:
        part_np = np.asarray(part)
        if out_arr is None:
          out_arr = np.empty((*part_np.shape[:out_ax], extent, *part_np.shape[out_ax + 1 :]), dtype=part_np.dtype)
        out_arr[sl_write] = part_np
        del part_np
      del part
      _maybe_release_cuda_arenas(backend_name)
      rem_start = rem_stop
      if rem_start < extent:
        rem_chunk_sz, rem_budget = adapt_chunk_sz_fn(rem_chunk_sz, rem_budget)

  return True, (tuple(out_tuple) if out_tuple is not None else out_arr)


def _run_reduce_two_stream(
  jfn: Any,
  spec: Any,
  args: tuple,
  backend_name: str,
  slice_axes: list[int | None],
  red_plan: _ReduceStreamPlan,
  extent: int,
  chunk_sz: int,
  budget: int,
  exec_plan: Any,
  engine: Any,
  *,
  auto_mode: bool,
  chunk_peak_bytes: int,
  chunk_staging_bytes: int,
  adapt_chunk_sz_fn: Callable[..., tuple[int, int]],
  estimate_chunk_peak_fn: Callable[[int], int] | None = None,
) -> tuple[bool, Any]:
  """Execute an independent chunked CUDA ``reduce`` through :class:`TwoStreamChunkPipeline`.

  Returns ``(True, result)`` when executed through the pipeline, or ``(False, None)``
  to fall back cleanly to the 1-stream sequential loop.
  """
  from ..backends import cuda as _cuda_backend
  from ..runtime.engine import PressureStep

  sliced_indices = [
    idx for idx, (a, ax) in enumerate(zip(args, slice_axes)) if ax is not None and isinstance(a, np.ndarray)
  ]
  if not sliced_indices:
    return False, None

  starts = list(range(0, extent, chunk_sz))
  stops = [min(s + chunk_sz, extent) for s in starts]
  n_chunks = len(starts)
  if n_chunks < 2:
    return False, None

  all_specs: list[list[tuple[tuple[int, ...], np.dtype, bool]]] = []
  for s0, s1 in zip(starts, stops):
    sp = _infer_chunk_output_specs(spec.function, _slice_args_axes(args, slice_axes, s0, s1))
    if sp is None:
      return False, None
    all_specs.append(sp)

  pipe = _cuda_backend.create_two_stream_pipeline()
  if pipe is None:
    return False, None

  acc_leaves: list[Any] | None = None
  weighted_orig_meta: dict[int, tuple[bool, Any]] = {}
  template_box: list[Any] = [None]
  leaf_meta_box: list[list[tuple[bool, Any]] | None] = [None]
  slot_keepalive: list[list[np.ndarray]] = [[], []]
  cur_plan = exec_plan
  cur_chunk_sz = chunk_sz
  cur_budget = budget
  delivered_stop = 0
  use_dev_inputs = (
    pipe._device is not None
    and not getattr(pipe._device, "simulated", True)
    and getattr(pipe._device, "_native", None) is not None
  )

  def _merge_chunk_leaves(p_leaves: list[Any], chunk_len: int) -> None:
    nonlocal acc_leaves
    if acc_leaves is None:
      acc_leaves = list(p_leaves)
      for grp in red_plan.groups:
        if grp.weighted_mean:
          ri = grp.result_indices[0]
          leaf = acc_leaves[ri]
          if isinstance(leaf, np.ndarray):
            weighted_orig_meta[ri] = (True, leaf.dtype)
          else:
            weighted_orig_meta[ri] = (False, type(leaf))
          acc_leaves[ri] = np.asarray(leaf, dtype=np.float64) * float(chunk_len)
    else:
      for grp in red_plan.groups:
        if grp.weighted_mean:
          ri = grp.result_indices[0]
          acc_leaves[ri] = acc_leaves[ri] + np.asarray(p_leaves[ri], dtype=np.float64) * float(chunk_len)
        elif len(grp.result_indices) == 1:
          ri = grp.result_indices[0]
          acc_leaves[ri] = grp.merge_fn(acc_leaves[ri], p_leaves[ri])
        else:
          lhs_t = tuple(acc_leaves[ri] for ri in grp.result_indices)
          rhs_t = tuple(p_leaves[ri] for ri in grp.result_indices)
          merged = grp.merge_fn(lhs_t, rhs_t)
          for ri, mv in zip(grp.result_indices, merged, strict=True):
            acc_leaves[ri] = mv

  def _get_inputs(i: int):
    c_args = _slice_args_axes(args, slice_axes, starts[i], stops[i])
    arrs = tuple(np.ascontiguousarray(c_args[idx]) for idx in sliced_indices)
    return arrs[0] if len(arrs) == 1 else arrs

  def _get_output_specs(i: int):
    sp = all_specs[i]
    if len(sp) == 1:
      return (sp[0][0], sp[0][1])
    return [(shp, dt) for shp, dt, _ in sp]

  def _compute_fn(i: int, slot) -> None:
    slot_keepalive[slot.slot_idx].clear()
    c_args = list(_slice_args_axes(args, slice_axes, starts[i], stops[i]))
    if use_dev_inputs and slot.input_device_arrays:
      for k, arg_idx in enumerate(sliced_indices):
        c_args[arg_idx] = slot.input_device_arrays[k]
    else:
      for k, arg_idx in enumerate(sliced_indices):
        c_args[arg_idx] = slot.input_pinned[k]
    part = _run_chunk_direct(jfn, tuple(c_args), backend_name)
    raw_leaves = _flatten_runtime_result(part)
    if template_box[0] is None:
      template_box[0] = _structure_template(part)
      leaf_meta_box[0] = [
        (isinstance(_materialize_host_leaf(x), np.ndarray), type(_materialize_host_leaf(x))) for x in raw_leaves
      ]
    for k, (leaf, (_shp, dt, _is_sc)) in enumerate(zip(raw_leaves, all_specs[i])):
      _write_leaf_to_staging_dptr(
        pipe,
        leaf,
        slot.output_dptrs[k],
        dt,
        slot.output_nbytes[k],
        slot.compute_stream,
        slot_keepalive[slot.slot_idx],
      )
    del raw_leaves, part

  def _on_output_ready(i: int, host_out: Any) -> None:
    nonlocal delivered_stop, cur_plan, cur_chunk_sz, cur_budget
    s0, s1 = starts[i], stops[i]
    sp = all_specs[i]
    host_leaves = [host_out] if len(sp) == 1 else list(host_out)
    meta = leaf_meta_box[0]
    p_leaves: list[Any] = []
    for k, (hl, (_shp, _dt, is_sc)) in enumerate(zip(host_leaves, sp)):
      if is_sc:
        val = hl.reshape(()).item()
        if meta is not None and not meta[k][0]:
          try:
            val = meta[k][1](val)
          except (TypeError, ValueError):
            pass
        p_leaves.append(val)
      else:
        # Copy out of reusable pinned staging buffer before slot is overwritten
        p_leaves.append(np.array(hl, copy=True))
    _merge_chunk_leaves(p_leaves, s1 - s0)
    delivered_stop = s1

    if auto_mode and delivered_stop < extent:
      live = _live_cuda_budget()
      if live is not None:
        updated, step = engine.adapt_under_pressure(
          cur_plan,
          live_free_bytes=live[1],
          chunk_peak_bytes=chunk_peak_bytes,
          chunk_staging_bytes=chunk_staging_bytes,
          current_chunk_size=cur_chunk_sz,
          evict_fn=lambda: int(_maybe_release_cuda_arenas(backend_name) or 0),
          requery_free_fn=lambda: (_live_cuda_budget() or (None, None, None))[1],
          estimate_chunk_peak_fn=estimate_chunk_peak_fn,
        )
        cur_plan = updated
        cur_budget = updated.budget_bytes
        if step in (PressureStep.DROP_TO_1STREAM, PressureStep.SHRINK_CHUNK):
          raise _TwoStreamPressureAbort(
            delivered_stop,
            updated,
            int(updated.chunk_size or cur_chunk_sz),
            updated.budget_bytes,
          )

  def _live_budget_for_pipe() -> int | None:
    if auto_mode:
      live = _live_cuda_budget()
      if live is not None:
        return max(1, live[0] - cur_plan.vendor_workspace_bytes)
    return cur_plan.effective_budget_bytes

  # Account for the live computed chunk output alongside both staging slots
  extra_working = max(0, int(chunk_peak_bytes))
  abort: _TwoStreamPressureAbort | None = None
  with pipe:
    try:
      stats = pipe.run(
        n_chunks,
        get_inputs=_get_inputs,
        get_output_specs=_get_output_specs,
        compute_fn=_compute_fn,
        on_output_ready=_on_output_ready,
        live_budget_fn=_live_budget_for_pipe,
        extra_working_bytes=extra_working,
      )
      engine.record_overlap_stats(stats)
    except _TwoStreamPressureAbort as exc:
      abort = exc
    finally:
      slot_keepalive[0].clear()
      slot_keepalive[1].clear()

  if abort is not None:
    rem_start = abort.next_start
    rem_chunk_sz = abort.new_chunk_sz
    rem_budget = abort.new_budget
    if rem_start < extent:
      rem_chunk_sz, rem_budget = adapt_chunk_sz_fn(rem_chunk_sz, rem_budget, plan_override=abort.updated_plan)
    while rem_start < extent:
      rem_stop = min(rem_start + rem_chunk_sz, extent)
      part = _run_chunk_direct(jfn, _slice_args_axes(args, slice_axes, rem_start, rem_stop), backend_name)
      p_leaves = [_materialize_host_leaf(x) for x in _flatten_runtime_result(part)]
      if template_box[0] is None:
        template_box[0] = _structure_template(part)
      _merge_chunk_leaves(p_leaves, rem_stop - rem_start)
      del p_leaves, part
      _maybe_release_cuda_arenas(backend_name)
      rem_start = rem_stop
      if rem_start < extent:
        rem_chunk_sz, rem_budget = adapt_chunk_sz_fn(rem_chunk_sz, rem_budget)

  assert acc_leaves is not None
  for ri, (is_arr, orig_meta) in weighted_orig_meta.items():
    avg = acc_leaves[ri] / float(extent)
    if is_arr:
      acc_leaves[ri] = avg.astype(orig_meta, copy=False)
    else:
      acc_leaves[ri] = orig_meta(avg.item())
  return True, _unflatten_runtime_result(template_box[0], acc_leaves)


def _alloc_relevant_scalar_indices(spec: Any) -> frozenset[int] | None:
  """Return parameter indices of scalar ``int``/``bool`` args that can affect memory footprint.

  Computed once and cached on ``spec._alloc_relevant_scalar_indices``. Returns ``None`` if
  the specialization has no IR function to inspect (callers conservatively key on all
  ``int``/``bool`` args).
  """
  cached = getattr(spec, "_alloc_relevant_scalar_indices", None)
  if cached is not None:
    return cached
  fn = getattr(spec, "function", None)
  if fn is None or not isinstance(fn, ir.Function):
    return None

  all_fns = [fn, *fn.subfunctions]
  # Map scalar var uid -> set of scalar var uids it depends on (through Assign / CallSub).
  deps: dict[int, set[int]] = {}
  # Seed set of scalar var uids whose runtime values can influence peak footprint or vendor workspace.
  relevant: set[int] = set()

  def _expr_scalar_uids(expr: ir.Expr) -> set[int]:
    uids: set[int] = set()
    for x in ir.walk_expr(expr):
      if isinstance(x, ir.Var) and not isinstance(x.type, BufType):
        uids.add(x.uid)
    return uids

  def _block_has_footprint_effect(stmts: list[ir.Stmt]) -> bool:
    for st in ir.walk_stmts(stmts):
      if isinstance(st, (ir.Alloc, ir.Release, ir.CallSub, ir.ParLoop)):
        return True
      if isinstance(st, ir.Assign) and isinstance(st.var.type, BufType):
        return True
    return False

  # Collect control-flow guards and CallSub connections so backward closure reaches all relevant params.
  if_guards: list[tuple[set[int], set[int]]] = []  # (cond_uids, scalar_vars_written_in_branches)
  call_edges: list[tuple[ir.CallSub, ir.Function]] = []

  for f in all_fns:
    for st in ir.walk_stmts(f.body):
      if isinstance(st, ir.Alloc):
        relevant.update(_expr_scalar_uids(st.count))
      elif isinstance(st, ir.Assign):
        rhs_uids = _expr_scalar_uids(st.value)
        if isinstance(st.var.type, BufType):
          # Scalar condition inside Select choosing between buffers affects buffer aliasing/lifetime.
          relevant.update(rhs_uids)
        elif rhs_uids:
          deps.setdefault(st.var.uid, set()).update(rhs_uids)
      elif isinstance(st, ir.If):
        cond_uids = _expr_scalar_uids(st.cond)
        if cond_uids:
          if _block_has_footprint_effect(st.then) or _block_has_footprint_effect(st.orelse):
            relevant.update(cond_uids)
          else:
            written: set[int] = set()
            for sub_st in ir.walk_stmts(st.then):
              if isinstance(sub_st, ir.Assign) and not isinstance(sub_st.var.type, BufType):
                written.add(sub_st.var.uid)
            for sub_st in ir.walk_stmts(st.orelse):
              if isinstance(sub_st, ir.Assign) and not isinstance(sub_st.var.type, BufType):
                written.add(sub_st.var.uid)
            if written:
              if_guards.append((cond_uids, written))
      elif isinstance(st, ir.ParLoop):
        relevant.update(_expr_scalar_uids(st.total))
      elif isinstance(st, ir.ForRange):
        bound_uids = _expr_scalar_uids(st.start) | _expr_scalar_uids(st.stop) | _expr_scalar_uids(st.step)
        if bound_uids:
          if _block_has_footprint_effect(st.body):
            relevant.update(bound_uids)
          else:
            written = {
              sub_st.var.uid
              for sub_st in ir.walk_stmts(st.body)
              if isinstance(sub_st, ir.Assign) and not isinstance(sub_st.var.type, BufType)
            }
            if written:
              if_guards.append((bound_uids, written))
      elif isinstance(st, ir.IndexTile):
        for d in st.shape:
          relevant.update(_expr_scalar_uids(d))
        for td in st.tile_shape:
          if td is not None:
            relevant.update(_expr_scalar_uids(td))
        if st.monoidal_tile is not None:
          for d in (st.monoidal_tile.m_dim, st.monoidal_tile.n_dim, st.monoidal_tile.k_dim):
            if d is not None:
              relevant.update(_expr_scalar_uids(d))
      elif isinstance(
        st,
        (ir.IndexMap, ir.IndexReduce, ir.IndexScan, ir.IndexFilter, ir.IndexExpand, ir.IndexScatter, ir.IndexWavefront),
      ):
        for d in st.shape:
          relevant.update(_expr_scalar_uids(d))
      elif isinstance(st, ir.CallSub) and 0 <= st.sub_idx < len(fn.subfunctions):
        sub = fn.subfunctions[st.sub_idx]
        call_edges.append((st, sub))
        for out_v, sub_r in zip(st.outs, sub.results):
          if not isinstance(out_v.type, BufType) and isinstance(sub_r, ir.Expr):
            r_uids = _expr_scalar_uids(sub_r)
            if r_uids:
              deps.setdefault(out_v.uid, set()).update(r_uids)

  # Backward fixed-point closure through scalar Assigns, control guards, and CallSub params.
  changed = True
  while changed:
    changed = False
    for uid in tuple(relevant):
      for dep in deps.get(uid, ()):
        if dep not in relevant:
          relevant.add(dep)
          changed = True
    for cond_uids, written in if_guards:
      if written & relevant:
        before = len(relevant)
        relevant.update(cond_uids)
        if len(relevant) > before:
          changed = True
    for call_st, sub in call_edges:
      for a_expr, sp in zip(call_st.args, sub.params):
        if isinstance(sp, ir.Var) and not isinstance(sp.type, BufType) and sp.uid in relevant:
          before = len(relevant)
          relevant.update(_expr_scalar_uids(a_expr))
          if len(relevant) > before:
            changed = True

  rel_indices = frozenset(
    idx
    for idx, p in enumerate(fn.params)
    if isinstance(p, ir.Var) and not isinstance(p.type, BufType) and p.uid in relevant
  )
  spec._alloc_relevant_scalar_indices = rel_indices
  return rel_indices


def auto_footprint_cache_key(args: tuple, spec: Any = None) -> tuple | None:
  """Build a sound cache key capturing all array shapes/dtypes, residency, and alloc-relevant scalars.

  Scalar ``int``/``bool`` arguments proven by :func:`_alloc_relevant_scalar_indices` not to
  influence any allocation size, branch-guarded allocation, loop bound affecting allocations,
  or vendor workspace dimension (e.g., an Adam step counter) are keyed only by type so warm
  training loops do not suffer per-step footprint cache misses.

  Returns ``None`` if any argument is an unguarded container (list, dict, dataclass, etc.)
  whose inner dimensions could vary across calls.
  """
  rel_indices: frozenset[int] | None = None
  if spec is not None:
    fn = getattr(spec, "function", None)
    if fn is not None and len(args) == len(fn.params):
      rel_indices = _alloc_relevant_scalar_indices(spec)

  parts: list[Any] = []
  for idx, a in enumerate(args):
    if isinstance(a, np.ndarray):
      parts.append(("arr", a.shape, a.dtype))
    elif _is_resident_cuda_leaf(a):
      parts.append(("dev_cuda", getattr(a, "shape", ()), getattr(a, "dtype", None)))
    elif getattr(a, "__parakeet_device_array__", False):
      parts.append(("dev_staged", getattr(a, "device", None), getattr(a, "shape", ()), getattr(a, "dtype", None)))
    elif isinstance(a, (bool, np.bool_)):
      if rel_indices is None or idx in rel_indices:
        parts.append(("bool", bool(a)))
      else:
        parts.append(("bool_ign",))
    elif isinstance(a, (int, np.integer)):
      if rel_indices is None or idx in rel_indices:
        parts.append(("int", int(a)))
      else:
        parts.append(("int_ign",))
    elif isinstance(a, (float, np.floating, complex, np.complexfloating)):
      parts.append(("float", type(a)))
    elif a is None:
      parts.append(("none",))
    else:
      return None
  return tuple(parts)


def _record_auto_peak(spec, args: tuple, peak_bytes: int, plan: Any = None) -> None:
  cache_key = auto_footprint_cache_key(args, spec=spec)
  if cache_key is None:
    return
  cache = getattr(spec, "_auto_peak_cache", None)
  plan_cache = getattr(spec, "_auto_plan_cache", None)
  if cache is None:
    cache = {}
    spec._auto_peak_cache = cache
  if plan_cache is None:
    plan_cache = {}
    spec._auto_plan_cache = plan_cache
  if len(cache) >= 64:
    cache.clear()
    plan_cache.clear()
  cache[cache_key] = peak_bytes
  if plan is not None:
    plan_cache[cache_key] = plan


_DIRECT_PLAN_DEPS = None


def _record_cached_direct_plan(
  spec: Any,
  leaf_key: tuple | None,
  backend_name: str,
  cached_peak: int,
  budget: int,
  free_vram: int,
  total_vram: int,
) -> None:
  """Refresh ``ExecutionEngine.last_plan`` in O(1) on a warm direct cache hit."""
  global _DIRECT_PLAN_DEPS
  deps = _DIRECT_PLAN_DEPS
  if deps is None:
    from dataclasses import replace as _dc_replace

    from ..runtime.engine import ExecutionMode, ExecutionPlan, get_execution_engine, normalize_vendor_backend

    deps = _DIRECT_PLAN_DEPS = (
      _dc_replace,
      ExecutionMode,
      ExecutionPlan,
      get_execution_engine,
      normalize_vendor_backend,
    )
  _dc_replace, ExecutionMode, ExecutionPlan, get_execution_engine, normalize_vendor_backend = deps

  engine = get_execution_engine()
  engine.record_overlap_stats(None)
  plan_cache = getattr(spec, "_auto_plan_cache", None)
  cached_plan = None if (plan_cache is None or leaf_key is None) else plan_cache.get(leaf_key)
  if cached_plan is not None:
    engine.record_plan(
      _dc_replace(
        cached_plan,
        budget_bytes=budget,
        free_vram_bytes=max(0, int(free_vram)),
        total_vram_bytes=max(0, int(total_vram)),
        effective_budget_bytes=max(1, budget - cached_plan.vendor_workspace_bytes),
      )
    )
  else:
    engine.record_plan(
      ExecutionPlan(
        mode=ExecutionMode.DIRECT,
        backend=normalize_vendor_backend(backend_name),
        budget_bytes=budget,
        free_vram_bytes=max(0, int(free_vram)),
        total_vram_bytes=max(0, int(total_vram)),
        estimated_peak_bytes=int(cached_peak),
        vendor_workspace_bytes=0,
        effective_budget_bytes=max(1, budget),
        chunk_size=None,
        num_chunks=1,
        overlap_enabled=False,
        overlap_reason="fits_in_budget",
        chunk_vendor_decisions=(),
        pressure_history=(),
        chunk_shape=None,
      )
    )


def _live_cuda_budget(safety_ratio: float = 0.80) -> tuple[int, int, int] | None:
  """Return ``(budget_bytes, free_bytes, total_bytes)`` from live ``cuMemGetInfo``, or None."""
  from ..backends.cuda import query_cuda_mem_info

  info = query_cuda_mem_info()
  if info is None:
    return None
  free_b, total_b = info
  if total_b <= 0:
    return None
  return max(1, int(free_b * safety_ratio)), free_b, total_b


def _bind_kwargs_to_positional(fn, args: tuple, kwargs: dict) -> tuple | None:
  """Bind ``(args, kwargs)`` to positional ``args`` if all parameters are positional-bindable."""
  if not kwargs:
    return args
  import inspect

  try:
    bound = inspect.signature(fn).bind(*args, **kwargs)
    bound.apply_defaults()
  except (TypeError, ValueError):
    return None
  if bound.kwargs:
    return None
  return tuple(bound.args)


def run_with_vram_budget(
  jfn,
  args: tuple,
  backend_name: str,
  *,
  kwargs: dict | None = None,
  budget_override: int | None = None,
  auto_mode: bool = False,
  mem_info: tuple[int, int] | None = None,
):
  """Execute ``jfn(*args, **kwargs)`` honoring ``config.memory_budget`` / ``config.vram_budget_bytes``.

  - Fits within budget: executes directly with zero chunking overhead (and zero
    arena eviction in ``auto_mode`` so CUDA Graphs and warm arenas stay hot).
  - Exceeds budget & algebraically streamable (1D/2D independent maps, associative
    reductions & weighted-mean ``mean``/``grad(mean)`` reductions along axis 0, non-0
    axes, or cross-axis ``K`` contractions, associative 1D/ND prefix scans,
    ``IndexScatter``, ``IndexFilter``, ``IndexExpand``/``repeat``): automatically
    streams chunks keeping peak working set within budget, re-checking live
    ``cuMemGetInfo`` between chunks in ``auto_mode`` to adapt to external VRAM pressure.
  - Exceeds budget & unstreamable: raises a clear diagnostic :class:`MemoryError`.
  """
  from ..api import _PYTHON_FALLBACK

  call_kwargs = dict(kwargs) if kwargs else {}
  if getattr(_stream_state, "active", False):
    if not call_kwargs:
      return _run_chunk_direct(jfn, args, backend_name)
    spec, leaves, fixups = jfn._prepare(args, call_kwargs, backend_name, allow_fallback=True)
    if fixups is _PYTHON_FALLBACK:
      return jfn.fn(*args, **call_kwargs)
    res = spec._run(leaves)
    for original, converted in fixups:
      if original.flags.writeable:
        np.copyto(original, converted, casting="unsafe")
    return res

  free_vram = 0
  total_vram = 0
  if auto_mode:
    spec, leaves, fixups = jfn._prepare(args, call_kwargs, backend_name, allow_fallback=True)
    if fixups is _PYTHON_FALLBACK:
      return jfn.fn(*args, **call_kwargs)
    leaf_key = auto_footprint_cache_key(tuple(leaves), spec=spec)
    peak_cache = getattr(spec, "_auto_peak_cache", None)
    cached_peak = None if (peak_cache is None or leaf_key is None) else peak_cache.get(leaf_key)
    info = mem_info
    if info is None:
      if cached_peak is not None:
        from ..backends.cuda import query_cuda_mem_info_fast

        info = query_cuda_mem_info_fast(cached_peak)
        if info is not None and info[1] > 0:
          free_vram, total_vram = int(info[0]), int(info[1])
          budget = max(1, int(free_vram * 0.80))
          if cached_peak <= budget:
            _record_cached_direct_plan(spec, leaf_key, backend_name, cached_peak, budget, free_vram, total_vram)
            res = spec._run(leaves)
            for original, converted in fixups:
              if original.flags.writeable:
                np.copyto(original, converted, casting="unsafe")
            return res
      live = _live_cuda_budget()
      if live is None:
        res = spec._run(leaves)
        for original, converted in fixups:
          if original.flags.writeable:
            np.copyto(original, converted, casting="unsafe")
        return res
      budget, free_vram, total_vram = live
    else:
      free_vram, total_vram = int(info[0]), int(info[1])
      if total_vram <= 0:
        res = spec._run(leaves)
        for original, converted in fixups:
          if original.flags.writeable:
            np.copyto(original, converted, casting="unsafe")
        return res
      budget = max(1, int(free_vram * 0.80))
    if cached_peak is not None and cached_peak <= budget:
      _record_cached_direct_plan(spec, leaf_key, backend_name, cached_peak, budget, free_vram, total_vram)
      res = spec._run(leaves)
      for original, converted in fixups:
        if original.flags.writeable:
          np.copyto(original, converted, casting="unsafe")
      return res
  else:
    # Explicit strict budget: evict any idle CUDA arenas/freelist blocks before budgeting.
    _maybe_release_cuda_arenas(backend_name)
    if budget_override is not None:
      budget = int(budget_override)
    elif config.vram_budget_bytes > 0:
      budget = int(config.vram_budget_bytes)
    elif isinstance(config.memory_budget, int) and config.memory_budget > 0:
      budget = int(config.memory_budget)
    else:
      spec, leaves, fixups = jfn._prepare(args, call_kwargs, backend_name, allow_fallback=True)
      if fixups is _PYTHON_FALLBACK:
        return jfn.fn(*args, **call_kwargs)
      res = spec._run(leaves)
      for original, converted in fixups:
        if original.flags.writeable:
          np.copyto(original, converted, casting="unsafe")
      return res
    spec, leaves, fixups = jfn._prepare(args, call_kwargs, backend_name, allow_fallback=True)
    if fixups is _PYTHON_FALLBACK:
      return jfn.fn(*args, **call_kwargs)
  max_dev_chunks = _spec_max_device_chunks(spec)
  report = estimate_peak_footprint(
    spec.function, leaves, max_device_chunks=max_dev_chunks, _specialization=spec if auto_mode else None
  )

  from ..backends import cuda as _cuda_backend
  from ..runtime.engine import (
    DEFAULT_MIN_OVERLAP_BYTES,
    ExecutionMode,
    PressureStep,
    build_shape_env,
    get_execution_engine,
  )

  engine = get_execution_engine()
  engine.record_overlap_stats(None)
  shape_env = build_shape_env(spec.function, leaves)
  vendor_ws_est = engine.estimate_vendor_workspace(spec, backend_name, shape_env)
  full_vendor_ws = vendor_ws_est.workspace_bytes

  # Check if unknown_allocs are strictly accounted for by a bounded IndexExpand (e.g. par.flatmap)
  expand_override: tuple[int, list[int | None], _ConcatStreamPlan, int, frozenset[str], int] | None = None
  expand_args = _bind_kwargs_to_positional(jfn.fn, args, call_kwargs) if call_kwargs else args
  if (
    report.unknown_allocs
    and expand_args is not None
    and all(isinstance(a, (np.ndarray, int, float, bool, np.generic)) for a in expand_args)
  ):
    for cand_ax, cand_ext, cand_sa in _identify_stream_candidates(expand_args):
      if cand_ax != 0:
        continue
      _, cand_elab = _cached_algebraic_summary(jfn.fn, expand_args, cand_sa, axis=0)
      if cand_elab is None or _uses_axis_extent_or_coord_as_value(cand_elab, cand_sa, axis=0):
        continue
      exp_plan = _analyze_streamable_expand(cand_elab, cand_sa, axis=0)
      if exp_plan is None or exp_plan.per_elem_upper_fn is None:
        continue
      prefixes = frozenset(n.rsplit("_", 1)[0] for n in exp_plan.unknown_val_buf_names)
      max_cnt = len(exp_plan.unknown_val_buf_names)
      if not _unknown_allocs_allowed(report.unknown_allocs, prefixes, max_cnt):
        continue
      max_c = exp_plan.per_elem_upper_fn(expand_args)
      if max_c is None:
        continue
      extra_pe = int(max_c) * exp_plan.unknown_val_itemsize_sum
      expand_override = (cand_ext, cand_sa, exp_plan, extra_pe, prefixes, max_cnt)
      break

  if expand_override is not None:
    exp_ext, _, _, exp_extra_pe, _, _ = expand_override
    base_bytes = report.additional_peak_bytes if auto_mode else report.peak_bytes
    eff_full_peak = base_bytes + exp_ext * exp_extra_pe + full_vendor_ws
    if eff_full_peak <= budget:
      engine.plan(
        spec,
        report,
        backend_name,
        budget_bytes=budget,
        free_vram_bytes=free_vram,
        total_vram_bytes=total_vram,
        shape_env=shape_env,
        use_additional_peak=auto_mode,
      )
      try:
        res = spec._run(leaves)
        for original, converted in fixups:
          if original.flags.writeable:
            np.copyto(original, converted, casting="unsafe")
        return res
      finally:
        if not auto_mode:
          _maybe_release_cuda_arenas(backend_name)
    if auto_mode:
      _maybe_release_cuda_arenas(backend_name)
      live2 = _live_cuda_budget()
      if live2 is not None:
        budget, free_vram, total_vram = live2
        if eff_full_peak <= budget:
          engine.plan(
            spec,
            report,
            backend_name,
            budget_bytes=budget,
            free_vram_bytes=free_vram,
            total_vram_bytes=total_vram,
            shape_env=shape_env,
            use_additional_peak=True,
            pressure_history=(PressureStep.EVICT_IDLE_ARENAS,),
          )
          res = spec._run(leaves)
          for original, converted in fixups:
            if original.flags.writeable:
              np.copyto(original, converted, casting="unsafe")
          return res
  elif auto_mode:
    needed_bytes = report.additional_peak_bytes
    if needed_bytes + full_vendor_ws <= budget:
      direct_plan = engine.plan(
        spec,
        report,
        backend_name,
        budget_bytes=budget,
        free_vram_bytes=free_vram,
        total_vram_bytes=total_vram,
        shape_env=shape_env,
        use_additional_peak=True,
      )
      if not report.unknown_allocs:
        _record_auto_peak(spec, tuple(leaves), needed_bytes + full_vendor_ws, direct_plan)
      res = spec._run(leaves)
      for original, converted in fixups:
        if original.flags.writeable:
          np.copyto(original, converted, casting="unsafe")
      return res
    # Exceeds current free VRAM: first evict idle arenas & re-query cuMemGetInfo!
    _maybe_release_cuda_arenas(backend_name)
    live2 = _live_cuda_budget()
    if live2 is not None:
      budget, free_vram, total_vram = live2
      if needed_bytes + full_vendor_ws <= budget:
        direct_plan = engine.plan(
          spec,
          report,
          backend_name,
          budget_bytes=budget,
          free_vram_bytes=free_vram,
          total_vram_bytes=total_vram,
          shape_env=shape_env,
          use_additional_peak=True,
          pressure_history=(PressureStep.EVICT_IDLE_ARENAS,),
        )
        if not report.unknown_allocs:
          _record_auto_peak(spec, tuple(leaves), needed_bytes + full_vendor_ws, direct_plan)
        res = spec._run(leaves)
        for original, converted in fixups:
          if original.flags.writeable:
            np.copyto(original, converted, casting="unsafe")
        return res
    if report.unknown_allocs:
      raise _budget_error(
        jfn.fn.__name__,
        report,
        budget,
        f"cannot prove memory within live VRAM budget due to dynamic/unknown allocation(s): {', '.join(report.unknown_allocs)}",
      )
  else:
    if report.unknown_allocs:
      raise _budget_error(
        jfn.fn.__name__,
        report,
        budget,
        f"cannot prove memory within budget due to dynamic/unknown allocation(s): {', '.join(report.unknown_allocs)}",
      )
    if report.peak_bytes + full_vendor_ws <= budget:
      engine.plan(
        spec,
        report,
        backend_name,
        budget_bytes=budget,
        free_vram_bytes=free_vram,
        total_vram_bytes=total_vram,
        shape_env=shape_env,
      )
      try:
        res = spec._run(leaves)
        for original, converted in fixups:
          if original.flags.writeable:
            np.copyto(original, converted, casting="unsafe")
        return res
      finally:
        _maybe_release_cuda_arenas(backend_name)

  # Bind keyword arguments into positional args before chunk-streaming admission.
  if call_kwargs:
    bound_args = _bind_kwargs_to_positional(jfn.fn, args, call_kwargs)
    if bound_args is None:
      raise _budget_error(
        jfn.fn.__name__,
        report,
        budget,
        "keyword-only or variadic keyword arguments cannot be chunk-streamed",
      )
    args = bound_args

  # Only pure ndarray/scalar positional calls are auto-streamed
  if not all(isinstance(a, (np.ndarray, int, float, bool, np.generic)) for a in args):
    raise _budget_error(jfn.fn.__name__, report, budget, "non-array container arguments cannot be chunk-streamed")

  candidates = _identify_stream_candidates(args)
  if not candidates:
    raise _budget_error(jfn.fn.__name__, report, budget, "no streamable axis found")

  chunk_budget = budget - full_vendor_ws
  if full_vendor_ws > 0 and chunk_budget <= 0:
    raise _budget_error(
      jfn.fn.__name__,
      report,
      budget,
      f"vendor library workspace ({_fmt_bytes(full_vendor_ws)}) exceeds memory budget",
    )

  from .algebraic_properties import PrimarySummary

  chosen: tuple[str, int, int, list[int | None], int, Any, int, frozenset[str], int] | None = None
  chosen_2d: _Map2DStreamPlan | None = None
  first_reason: str | None = None

  if expand_override is not None:
    exp_ext, exp_sa, exp_plan, exp_extra_pe, exp_prefixes, exp_max_cnt = expand_override
    eff_full = report.peak_bytes + exp_ext * exp_extra_pe
    chunk_sz = _choose_chunk_size(
      spec.function,
      args,
      exp_sa,
      0,
      exp_ext,
      chunk_budget,
      eff_full,
      max_device_chunks=max_dev_chunks,
      extra_per_elem_bytes=exp_extra_pe,
      allowed_unknown_prefixes=exp_prefixes,
      allowed_unknown_count=exp_max_cnt,
    )
    if chunk_sz is not None:
      chosen = ("concat", 0, exp_ext, exp_sa, chunk_sz, exp_plan, exp_extra_pe, exp_prefixes, exp_max_cnt)
    else:
      first_reason = "even a 1-row expand chunk exceeds vram_budget_bytes"
  else:
    for axis, extent, slice_axes in candidates:
      summary, elab_fn = _cached_algebraic_summary(jfn.fn, args, slice_axes, axis=axis)
      if summary is None or elab_fn is None:
        if first_reason is None:
          first_reason = "algebraic streamability could not be proven"
        continue

      uses_n_or_coord = _uses_axis_extent_or_coord_as_value(elab_fn, slice_axes, axis=axis)
      mode: str | None = None
      plan: Any = None

      if uses_n_or_coord:
        # Only strictly proven weighted-mean reductions (`mean` / `grad(mean)`) may use `N`!
        red_plan = _analyze_streamable_reduce(elab_fn, slice_axes, axis=axis, track_n_degree=True)
        if red_plan is not None:
          mode = "reduce"
          plan = red_plan
        else:
          if first_reason is None:
            first_reason = (
              "computation depends on the full leading extent or global row index and cannot be chunk-streamed"
            )
          continue
      else:
        # Mode 1: Pointwise / independent map along any single output axis
        out_ax = _find_independent_output_axis(elab_fn, slice_axes, axis=axis)
        if out_ax is not None:
          has_pointwise_ax = isinstance(summary.output, PrimarySummary) and any(
            r.axis == out_ax for r in summary.output.pointwise_axes
          )
          if out_ax != 0 or not isinstance(summary.output, PrimarySummary) or has_pointwise_ax:
            mode = "map"
            plan = out_ax

        # Mode 2: Single- or multi-output associative reduction along `slice_axes`
        # (axis 0, non-0 axis like vocab V, or cross-axis K-contraction like A[:, k] @ B[k, :])
        if mode is None:
          red_plan = _analyze_streamable_reduce(elab_fn, slice_axes, axis=axis)
          if red_plan is not None:
            mode = "reduce"
            plan = red_plan

        # Mode 3: 1D or batched ND associative prefix scan along `axis`
        if mode is None:
          scan_plan = _analyze_streamable_scan(elab_fn, slice_axes, axis=axis)
          if scan_plan is not None:
            mode = "scan"
            plan = scan_plan

        # Mode 4: IndexScatter (fresh identity merge, copy-chained target, or in-place target)
        if mode is None:
          sc_plan = _analyze_streamable_scatter(elab_fn, slice_axes, axis=axis)
          if sc_plan is not None:
            mode = "scatter"
            plan = sc_plan

        # Mode 5: IndexFilter (`x[x > thresh]`, `x[mask]`, `par.filter`) & fixed `np.repeat(x, k)`
        if mode is None and axis == 0:
          filt_plan = _analyze_streamable_filter(elab_fn, slice_axes, axis=0)
          if filt_plan is not None:
            mode = "concat"
            plan = filt_plan
        if mode is None and axis == 0:
          rep_plan = _analyze_streamable_repeat(elab_fn, slice_axes, axis=0)
          if rep_plan is not None:
            mode = "concat"
            plan = rep_plan

      if mode is None:
        if first_reason is None:
          first_reason = (
            "operation is neither an independent map/filter/expand nor a proven associative reduction/scan/scatter"
          )
        continue

      chunk_sz = _choose_chunk_size(
        spec.function, args, slice_axes, axis, extent, chunk_budget, report.peak_bytes, max_device_chunks=max_dev_chunks
      )
      if chunk_sz is None:
        if first_reason is None:
          first_reason = "even a 1-row chunk exceeds vram_budget_bytes (fixed weights or intermediates too large)"
        continue

      chosen = (mode, axis, extent, slice_axes, chunk_sz, plan, 0, frozenset(), 0)
      break

    # Fallback when 1D chunking fails: try 2D nested output chunking (e.g. huge (M, N) matmul or pairwise)
    if chosen is None:
      chosen_2d = _find_2d_map_plan(jfn, spec.function, args, chunk_budget, report.peak_bytes, max_dev_chunks)

  if chosen is None and chosen_2d is None:
    raise _budget_error(
      jfn.fn.__name__,
      report,
      budget,
      first_reason
      or "operation is neither an independent map/filter/expand nor a proven associative reduction/scan/scatter",
    )

  try:
    if chosen_2d is not None:
      from dataclasses import replace as _dc_replace

      p2 = chosen_2d
      c0, c1 = p2.chunk0, p2.chunk1
      tile_sample = _slice_args_2d(
        args, p2.slice_axes_0, 0, min(c0, p2.extent0), p2.slice_axes_1, 0, min(c1, p2.extent1)
      )
      tile_rep = estimate_peak_footprint(spec.function, list(tile_sample), max_device_chunks=max_dev_chunks)
      total_tiles_2d = math.ceil(p2.extent0 / c0) * math.ceil(p2.extent1 / c1)
      exec_plan_2d = engine.plan(
        spec,
        report,
        backend_name,
        budget_bytes=budget,
        free_vram_bytes=free_vram,
        total_vram_bytes=total_vram,
        stream_mode="map_2d",
        chunk_size=c0,
        chunk_shape=(c0, c1),
        num_chunks=total_tiles_2d,
        extent=p2.extent0,
        chunk_peak_bytes=tile_rep.peak_bytes,
        overlap_available=False,
        shape_env=shape_env,
        chunk_shape_env=build_shape_env(spec.function, list(tile_sample)),
        use_additional_peak=auto_mode,
      )
      ws_2d = exec_plan_2d.vendor_workspace_bytes
      if ws_2d > 0 and tile_rep.peak_bytes + ws_2d > budget:
        raise _budget_error(
          jfn.fn.__name__,
          report,
          budget,
          f"vendor library workspace ({_fmt_bytes(ws_2d)}) plus 2D tile exceeds memory budget",
        )
      out_leaves_2d: list[np.ndarray] | None = None
      template_2d = None
      tiles_executed_2d = 0
      pressure_hist_2d: list[PressureStep] = list(exec_plan_2d.pressure_history)
      cur_tile_peak_2d = tile_rep.peak_bytes
      pending_rects: list[tuple[int, int, int, int]] = [(0, p2.extent0, 0, p2.extent1)]
      while pending_rects:
        rect_r0, rect_r1, rect_c0, rect_c1 = pending_rects.pop()
        start0 = rect_r0
        while start0 < rect_r1:
          stop0 = min(start0 + c0, rect_r1)
          start1 = rect_c0
          shrunk_mid_row = False
          while start1 < rect_c1:
            stop1 = min(start1 + c1, rect_c1)
            tile_args = _slice_args_2d(args, p2.slice_axes_0, start0, stop0, p2.slice_axes_1, start1, stop1)
            part = _run_chunk_direct(jfn, tile_args, backend_name)
            tiles_executed_2d += 1
            p_leaves = [np.asarray(x) for x in _flatten_runtime_result(part)]
            if out_leaves_2d is None:
              template_2d = _structure_template(part)
              out_leaves_2d = []
              for lp in p_leaves:
                full_shp = list(lp.shape)
                full_shp[p2.out_ax0] = p2.extent0
                full_shp[p2.out_ax1] = p2.extent1
                out_leaves_2d.append(np.empty(tuple(full_shp), dtype=lp.dtype))
            for dst, lp in zip(out_leaves_2d, p_leaves, strict=True):
              sl_w: list[slice] = [slice(None)] * dst.ndim
              sl_w[p2.out_ax0] = slice(start0, stop0)
              sl_w[p2.out_ax1] = slice(start1, stop1)
              dst[tuple(sl_w)] = lp
            del p_leaves, part
            _maybe_release_cuda_arenas(backend_name)
            start1 = stop1
            has_more = start1 < rect_c1 or stop0 < rect_r1 or bool(pending_rects)
            if auto_mode and has_more:
              live = _live_cuda_budget()
              if live is not None and live[0] < budget:
                eff_live_2d = live[0] - ws_2d
                if eff_live_2d <= 0:
                  raise _budget_error(
                    jfn.fn.__name__,
                    report,
                    live[0],
                    f"live free VRAM dropped below vendor library workspace ({_fmt_bytes(ws_2d)}) during 2D streaming",
                  )
                new_2d = _choose_chunk_size_2d(
                  spec.function,
                  args,
                  p2.slice_axes_0,
                  p2.extent0,
                  p2.slice_axes_1,
                  p2.extent1,
                  eff_live_2d,
                  report.peak_bytes,
                  max_device_chunks=max_dev_chunks,
                )
                if new_2d is None:
                  raise _budget_error(
                    jfn.fn.__name__,
                    report,
                    live[0],
                    "live free VRAM dropped below 1x1 tile minimum during 2D streaming",
                  )
                c0, c1 = min(c0, new_2d[0]), min(c1, new_2d[1])
                budget, free_vram, total_vram = live
                new_tile_sample = _slice_args_2d(
                  args, p2.slice_axes_0, 0, min(c0, p2.extent0), p2.slice_axes_1, 0, min(c1, p2.extent1)
                )
                cur_tile_peak_2d = estimate_peak_footprint(
                  spec.function, list(new_tile_sample), max_device_chunks=max_dev_chunks
                ).peak_bytes
                pressure_hist_2d.append(PressureStep.SHRINK_CHUNK)
                exec_plan_2d = engine.record_plan(
                  _dc_replace(
                    exec_plan_2d,
                    budget_bytes=budget,
                    free_vram_bytes=free_vram,
                    total_vram_bytes=total_vram,
                    effective_budget_bytes=max(1, eff_live_2d),
                    chunk_size=c0,
                    chunk_shape=(c0, c1),
                    estimated_peak_bytes=cur_tile_peak_2d,
                    num_chunks=max(tiles_executed_2d, math.ceil(p2.extent0 / c0) * math.ceil(p2.extent1 / c1)),
                    pressure_history=tuple(pressure_hist_2d),
                  )
                )
                if start1 < rect_c1 and (stop0 - start0) > c0:
                  # Split unfinished remainder of the current row strip into sub-rows of height `c0`
                  if stop0 < rect_r1:
                    pending_rects.append((stop0, rect_r1, rect_c0, rect_c1))
                  pending_rects.append((start0, stop0, start1, rect_c1))
                  shrunk_mid_row = True
                  break
          if shrunk_mid_row:
            break
          start0 = stop0
      exec_plan_2d = engine.record_plan(
        _dc_replace(
          exec_plan_2d,
          budget_bytes=budget,
          free_vram_bytes=free_vram,
          total_vram_bytes=total_vram,
          effective_budget_bytes=max(1, budget - ws_2d),
          chunk_size=c0,
          chunk_shape=(c0, c1),
          estimated_peak_bytes=cur_tile_peak_2d,
          num_chunks=tiles_executed_2d,
          pressure_history=tuple(pressure_hist_2d),
        )
      )
      assert out_leaves_2d is not None
      return _unflatten_runtime_result(template_2d, out_leaves_2d)

    assert chosen is not None
    mode, axis, extent, slice_axes, chunk_sz, plan, extra_pe_b, unk_prefixes, unk_max_cnt = chosen
    eff_full_peak = report.peak_bytes + extent * extra_pe_b

    has_seq_dep = mode == "scan" or (
      mode == "scatter" and isinstance(plan, _ScatterStreamPlan) and any(t.mode != "fresh_merge" for t in plan.targets)
    )
    exec_stream_mode = "scatter_copy_chain" if (mode == "scatter" and has_seq_dep) else mode
    overlap_avail = (backend_name == "cuda") and _cuda_backend.cuda_overlap_available()

    def _measure_chunk(c_sz: int) -> tuple[int, int]:
      c_len = min(c_sz, extent)
      s_args = _slice_args_axes(args, slice_axes, 0, c_len)
      c_rep = estimate_peak_footprint(spec.function, list(s_args), max_device_chunks=max_dev_chunks)
      c_peak = c_rep.peak_bytes + c_len * extra_pe_b
      c_stage = _estimate_chunk_staging_bytes(spec.function, s_args, slice_axes, c_rep)
      return c_peak, c_stage

    def _chunk_shape_env(c_sz: int) -> dict[int, int]:
      c_len = min(c_sz, extent)
      return build_shape_env(spec.function, list(_slice_args_axes(args, slice_axes, 0, c_len)))

    chunk_peak_b, chunk_staging_b = _measure_chunk(chunk_sz)

    # When CUDA 2-stream overlap is available for an independent map/reduce, try a
    # double-buffered chunk size fitting 2 staging slots + live computed output.
    if (
      overlap_avail
      and not has_seq_dep
      and mode in ("map", "reduce")
      and (chunk_peak_b + 2 * chunk_staging_b + full_vendor_ws > budget or chunk_sz >= extent)
      and budget > full_vendor_ws
      and (budget - full_vendor_ws) >= 3
    ):
      cand_2s = _choose_chunk_size(
        spec.function,
        args,
        slice_axes,
        axis,
        extent,
        max(1, (budget - full_vendor_ws) // 3),
        eff_full_peak,
        max_device_chunks=max_dev_chunks,
        extra_per_elem_bytes=extra_pe_b,
        allowed_unknown_prefixes=unk_prefixes,
        allowed_unknown_count=unk_max_cnt,
      )
      if cand_2s is not None and cand_2s < extent:
        peak_2s, stage_2s = _measure_chunk(cand_2s)
        if stage_2s >= DEFAULT_MIN_OVERLAP_BYTES and peak_2s + 2 * stage_2s + full_vendor_ws <= budget:
          chunk_sz = cand_2s
          chunk_peak_b, chunk_staging_b = peak_2s, stage_2s

    exec_plan = engine.plan(
      spec,
      report,
      backend_name,
      budget_bytes=budget,
      free_vram_bytes=free_vram,
      total_vram_bytes=total_vram,
      stream_mode=exec_stream_mode,
      chunk_size=chunk_sz,
      extent=extent,
      chunk_peak_bytes=chunk_peak_b,
      chunk_staging_bytes=chunk_staging_b,
      overlap_available=overlap_avail,
      has_sequential_chunk_dep=has_seq_dep,
      shape_env=shape_env,
      chunk_shape_env=_chunk_shape_env(chunk_sz),
      use_additional_peak=auto_mode,
    )

    if exec_plan.vendor_workspace_bytes > 0 and chunk_peak_b + exec_plan.vendor_workspace_bytes > budget:
      if budget <= exec_plan.vendor_workspace_bytes:
        raise _budget_error(
          jfn.fn.__name__,
          report,
          budget,
          f"vendor library workspace ({_fmt_bytes(exec_plan.vendor_workspace_bytes)}) exceeds memory budget",
        )
      refined = _choose_chunk_size(
        spec.function,
        args,
        slice_axes,
        axis,
        extent,
        exec_plan.effective_budget_bytes,
        eff_full_peak,
        max_device_chunks=max_dev_chunks,
        extra_per_elem_bytes=extra_pe_b,
        allowed_unknown_prefixes=unk_prefixes,
        allowed_unknown_count=unk_max_cnt,
      )
      if refined is None:
        raise _budget_error(
          jfn.fn.__name__,
          report,
          budget,
          f"even a 1-row chunk plus vendor library workspace ({_fmt_bytes(exec_plan.vendor_workspace_bytes)}) exceeds memory budget",
        )
      chunk_sz = refined
      chunk_peak_b, chunk_staging_b = _measure_chunk(chunk_sz)
      exec_plan = engine.plan(
        spec,
        report,
        backend_name,
        budget_bytes=budget,
        free_vram_bytes=free_vram,
        total_vram_bytes=total_vram,
        stream_mode=exec_stream_mode,
        chunk_size=chunk_sz,
        extent=extent,
        chunk_peak_bytes=chunk_peak_b,
        chunk_staging_bytes=chunk_staging_b,
        overlap_available=overlap_avail,
        has_sequential_chunk_dep=has_seq_dep,
        shape_env=shape_env,
        chunk_shape_env=_chunk_shape_env(chunk_sz),
        use_additional_peak=auto_mode,
      )

    def _adapt_chunk_sz(cur_chunk_sz: int, cur_budget: int, *, plan_override: Any = None) -> tuple[int, int]:
      nonlocal exec_plan, chunk_peak_b, chunk_staging_b
      if plan_override is not None:
        exec_plan = plan_override
        chunk_peak_b, chunk_staging_b = _measure_chunk(cur_chunk_sz)
      elif exec_plan.chunk_size is not None and cur_chunk_sz != int(exec_plan.chunk_size):
        chunk_peak_b, chunk_staging_b = _measure_chunk(cur_chunk_sz)
      if not auto_mode:
        return cur_chunk_sz, cur_budget
      live = _live_cuda_budget()
      if live is None:
        return cur_chunk_sz, cur_budget
      live_budget = live[0]
      ws_b = exec_plan.vendor_workspace_bytes
      if live_budget < cur_budget or (chunk_peak_b + ws_b > live_budget):
        eff_live_budget = live_budget - ws_b
        if eff_live_budget <= 0:
          raise _budget_error(
            jfn.fn.__name__,
            report,
            live_budget,
            f"live free VRAM dropped below vendor library workspace ({_fmt_bytes(ws_b)}) during streaming",
          )
        updated_plan, _step = engine.adapt_under_pressure(
          exec_plan,
          live_free_bytes=live[1],
          chunk_peak_bytes=chunk_peak_b,
          chunk_staging_bytes=chunk_staging_b,
          current_chunk_size=cur_chunk_sz,
          estimate_chunk_peak_fn=lambda sz: _measure_chunk(sz)[0],
        )
        exec_plan = updated_plan
        chosen_sz = cur_chunk_sz if updated_plan.chunk_size is None else min(cur_chunk_sz, int(updated_plan.chunk_size))
        chosen_peak, chosen_stage = _measure_chunk(chosen_sz)
        while chosen_peak > eff_live_budget and chosen_sz > 1:
          chosen_sz = max(1, chosen_sz // 2)
          chosen_peak, chosen_stage = _measure_chunk(chosen_sz)
        if chosen_peak > eff_live_budget:
          raise _budget_error(
            jfn.fn.__name__, report, live_budget, "live free VRAM dropped below 1-row minimum during streaming"
          )
        chunk_peak_b, chunk_staging_b = chosen_peak, chosen_stage
        if exec_plan.chunk_size != chosen_sz or exec_plan.estimated_peak_bytes != chosen_peak:
          from dataclasses import replace as _dc_replace

          exec_plan = engine.record_plan(
            _dc_replace(
              exec_plan,
              chunk_size=chosen_sz,
              chunk_shape=(chosen_sz,),
              estimated_peak_bytes=chosen_peak,
              budget_bytes=live_budget,
              effective_budget_bytes=max(1, eff_live_budget),
            )
          )
        return chosen_sz, live_budget
      return cur_chunk_sz, cur_budget

    if mode == "map":
      out_ax = int(plan)
      if exec_plan.mode is ExecutionMode.CHUNKED_2STREAM:
        used_2s, res_2s = _run_map_two_stream(
          jfn,
          spec,
          args,
          backend_name,
          slice_axes,
          out_ax,
          extent,
          chunk_sz,
          budget,
          exec_plan,
          engine,
          auto_mode=auto_mode,
          chunk_peak_bytes=chunk_peak_b,
          chunk_staging_bytes=chunk_staging_b,
          adapt_chunk_sz_fn=_adapt_chunk_sz,
          estimate_chunk_peak_fn=lambda sz: _measure_chunk(sz)[0],
        )
        if used_2s:
          return res_2s
      out_arr = None
      out_tuple: list[np.ndarray] | None = None
      start = 0
      while start < extent:
        stop = min(start + chunk_sz, extent)
        part = _run_chunk_direct(jfn, _slice_args_axes(args, slice_axes, start, stop), backend_name)
        sl_write = (slice(None),) * out_ax + (slice(start, stop),)
        if isinstance(part, tuple):
          leaves_part = [np.asarray(p) for p in part]
          if out_tuple is None:
            out_tuple = [
              np.empty((*lp.shape[:out_ax], extent, *lp.shape[out_ax + 1 :]), dtype=lp.dtype) for lp in leaves_part
            ]
          for dst, lp in zip(out_tuple, leaves_part, strict=True):
            dst[sl_write] = lp
          del leaves_part
        else:
          part_np = np.asarray(part)
          if out_arr is None:
            out_arr = np.empty((*part_np.shape[:out_ax], extent, *part_np.shape[out_ax + 1 :]), dtype=part_np.dtype)
          out_arr[sl_write] = part_np
          del part_np
        del part
        _maybe_release_cuda_arenas(backend_name)
        start = stop
        if start < extent:
          chunk_sz, budget = _adapt_chunk_sz(chunk_sz, budget)
      return tuple(out_tuple) if out_tuple is not None else out_arr

    if mode == "reduce":
      assert isinstance(plan, _ReduceStreamPlan)
      if exec_plan.mode is ExecutionMode.CHUNKED_2STREAM:
        used_2s, res_2s = _run_reduce_two_stream(
          jfn,
          spec,
          args,
          backend_name,
          slice_axes,
          plan,
          extent,
          chunk_sz,
          budget,
          exec_plan,
          engine,
          auto_mode=auto_mode,
          chunk_peak_bytes=chunk_peak_b,
          chunk_staging_bytes=chunk_staging_b,
          adapt_chunk_sz_fn=_adapt_chunk_sz,
          estimate_chunk_peak_fn=lambda sz: _measure_chunk(sz)[0],
        )
        if used_2s:
          return res_2s
      acc_leaves: list[Any] | None = None
      weighted_orig_meta: dict[int, tuple[bool, Any]] = {}
      template = None
      start = 0
      while start < extent:
        stop = min(start + chunk_sz, extent)
        chunk_len = stop - start
        part = _run_chunk_direct(jfn, _slice_args_axes(args, slice_axes, start, stop), backend_name)
        p_leaves = [_materialize_host_leaf(x) for x in _flatten_runtime_result(part)]
        if acc_leaves is None:
          template = _structure_template(part)
          acc_leaves = list(p_leaves)
          for grp in plan.groups:
            if grp.weighted_mean:
              ri = grp.result_indices[0]
              leaf = acc_leaves[ri]
              if isinstance(leaf, np.ndarray):
                weighted_orig_meta[ri] = (True, leaf.dtype)
              else:
                weighted_orig_meta[ri] = (False, type(leaf))
              acc_leaves[ri] = np.asarray(leaf, dtype=np.float64) * float(chunk_len)
        else:
          for grp in plan.groups:
            if grp.weighted_mean:
              ri = grp.result_indices[0]
              acc_leaves[ri] = acc_leaves[ri] + np.asarray(p_leaves[ri], dtype=np.float64) * float(chunk_len)
            elif len(grp.result_indices) == 1:
              ri = grp.result_indices[0]
              acc_leaves[ri] = grp.merge_fn(acc_leaves[ri], p_leaves[ri])
            else:
              lhs_t = tuple(acc_leaves[ri] for ri in grp.result_indices)
              rhs_t = tuple(p_leaves[ri] for ri in grp.result_indices)
              merged = grp.merge_fn(lhs_t, rhs_t)
              for ri, mv in zip(grp.result_indices, merged, strict=True):
                acc_leaves[ri] = mv
        del p_leaves, part
        _maybe_release_cuda_arenas(backend_name)
        start = stop
        if start < extent:
          chunk_sz, budget = _adapt_chunk_sz(chunk_sz, budget)
      assert acc_leaves is not None
      for ri, (is_arr, orig_meta) in weighted_orig_meta.items():
        avg = acc_leaves[ri] / float(extent)
        if is_arr:
          acc_leaves[ri] = avg.astype(orig_meta, copy=False)
        else:
          acc_leaves[ri] = orig_meta(avg.item())
      return _unflatten_runtime_result(template, acc_leaves)

    if mode == "scatter":
      assert isinstance(plan, _ScatterStreamPlan)
      acc_leaves_sc: list[Any] | None = None
      template_sc = None
      cur_args = list(args)
      start = 0
      while start < extent:
        stop = min(start + chunk_sz, extent)
        chunk_args = _slice_args_axes(tuple(cur_args), slice_axes, start, stop)
        part = _run_chunk_direct(jfn, chunk_args, backend_name)
        if plan.n_results == 0:
          del part
        else:
          p_leaves = [_materialize_host_leaf(x) for x in _flatten_runtime_result(part)]
          if acc_leaves_sc is None:
            template_sc = _structure_template(part)
            acc_leaves_sc = list(p_leaves)
          else:
            for tgt in plan.targets:
              ri = tgt.result_idx
              if tgt.mode == "fresh_merge":
                assert tgt.merge_fn is not None
                if len(tgt.result_indices) > 1:
                  merged_tup = tgt.merge_fn(
                    tuple(acc_leaves_sc[i] for i in tgt.result_indices),
                    tuple(p_leaves[i] for i in tgt.result_indices),
                  )
                  for i, mv in zip(tgt.result_indices, merged_tup, strict=True):
                    acc_leaves_sc[i] = mv
                else:
                  acc_leaves_sc[ri] = tgt.merge_fn(acc_leaves_sc[ri], p_leaves[ri])
              else:
                # copy_chain or inplace: latest chunk already folded prior state
                acc_leaves_sc[ri] = p_leaves[ri]
          # Feed updated target array into the next chunk for copy_chain / inplace
          for tgt in plan.targets:
            if tgt.target_arg_idx is not None:
              ri = tgt.result_idx
              if tgt.mode == "copy_chain":
                cur_args[tgt.target_arg_idx] = acc_leaves_sc[ri]
              elif tgt.mode == "inplace":
                orig_arr = args[tgt.target_arg_idx]
                if isinstance(orig_arr, np.ndarray) and orig_arr.flags.writeable and acc_leaves_sc[ri] is not orig_arr:
                  np.copyto(orig_arr, np.asarray(acc_leaves_sc[ri]))
                  acc_leaves_sc[ri] = orig_arr
          del p_leaves, part
        _maybe_release_cuda_arenas(backend_name)
        start = stop
        if start < extent:
          chunk_sz, budget = _adapt_chunk_sz(chunk_sz, budget)
      if plan.n_results == 0:
        return None
      assert acc_leaves_sc is not None
      return _unflatten_runtime_result(template_sc, acc_leaves_sc)

    if mode == "concat":
      assert isinstance(plan, _ConcatStreamPlan)
      collected: list[list[np.ndarray]] | None = None
      template_c = None
      start = 0
      while start < extent:
        stop = min(start + chunk_sz, extent)
        part = _run_chunk_direct(jfn, _slice_args_axes(args, slice_axes, start, stop), backend_name)
        p_leaves = [np.asarray(_materialize_host_leaf(x)) for x in _flatten_runtime_result(part)]
        if collected is None:
          template_c = _structure_template(part)
          collected = [[] for _ in p_leaves]
        for dst_list, lp in zip(collected, p_leaves, strict=True):
          dst_list.append(lp)
        del p_leaves, part
        _maybe_release_cuda_arenas(backend_name)
        start = stop
        if start < extent:
          chunk_sz, budget = _adapt_chunk_sz(chunk_sz, budget)
      assert collected is not None
      stitched: list[np.ndarray] = []
      for rk, chunks_list in zip(plan.result_kinds, collected, strict=True):
        if rk == "ragged_offsets":
          dt = chunks_list[0].dtype
          off_parts = [np.zeros((1,), dtype=dt)]
          running = 0
          for co in chunks_list:
            if co.shape[0] > 1:
              off_parts.append(co[1:] + running)
              running += int(co[-1])
          stitched.append(np.concatenate(off_parts, axis=0))
        else:
          stitched.append(np.concatenate(chunks_list, axis=0))
      return _unflatten_runtime_result(template_c, stitched)

    # mode == "scan"
    assert isinstance(plan, _ScanStreamPlan)
    out_leaves: list[np.ndarray] | None = None
    carry: Any = None
    template = None
    start = 0
    while start < extent:
      stop = min(start + chunk_sz, extent)
      part = _run_chunk_direct(jfn, _slice_args_axes(args, slice_axes, start, stop), backend_name)
      p_leaves = [np.asarray(x) for x in _flatten_runtime_result(part)]
      if out_leaves is None:
        template = _structure_template(part)
        out_leaves = [np.empty((*lp.shape[:axis], extent, *lp.shape[axis + 1 :]), dtype=lp.dtype) for lp in p_leaves]
      ordered_parts = [p_leaves[ri] for ri in plan.result_indices]
      if carry is not None:
        if plan.arity == 1:
          ordered_parts = [plan.merge_fn(carry, ordered_parts[0])]
        else:
          ordered_parts = list(plan.merge_fn(carry, tuple(ordered_parts)))
      sl_write = (slice(None),) * axis + (slice(start, stop),)
      sl_last = (slice(None),) * axis + (slice(-1, None),)
      for ri, op_arr in zip(plan.result_indices, ordered_parts, strict=True):
        out_leaves[ri][sl_write] = op_arr
      carry = ordered_parts[0][sl_last] if plan.arity == 1 else tuple(op_arr[sl_last] for op_arr in ordered_parts)
      del ordered_parts, p_leaves, part
      _maybe_release_cuda_arenas(backend_name)
      start = stop
      if start < extent:
        chunk_sz, budget = _adapt_chunk_sz(chunk_sz, budget)
    assert out_leaves is not None
    return _unflatten_runtime_result(template, out_leaves)
  finally:
    _maybe_release_cuda_arenas(backend_name)
