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
  if not chunk_upper:
    return None
  if isinstance(e, ir.Var):
    return chunk_upper.get(e.uid)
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
  return None


def _num_chunks_upper_bound(total: int, max_device_chunks: int | None) -> int:
  """Conservative upper bound matching ``pk_num_chunks`` in ``runtime_c.py``."""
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
          tot = _eval_int_expr(s.value.args[0], env)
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
          if ub_val is not None:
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
      for sub_s in ir.walk_stmts(s.body):
        if isinstance(sub_s, ir.Assign) and not isinstance(sub_s.var.type, BufType):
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
  fn: ir.Function, leaves: list | None = None, *, max_device_chunks: int | None = None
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

  peak_temp, temp_bufs, _, _, unknown_allocs, _ = _analyze_body_footprint(
    fn.body, fn.results, env, fn.subfunctions, max_device_chunks=max_device_chunks
  )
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
    if isinstance(v, (float, np.floating)) and isinstance(ident_val, (float, np.floating)):
      if math.isnan(float(v)) or math.isnan(float(ident_val)):
        return False
      return float(v) == float(ident_val)
    if isinstance(v, (bool, np.bool_)) or isinstance(ident_val, (bool, np.bool_)):
      return bool(v) is bool(ident_val) and type(v) is type(ident_val)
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


def _uses_axis_extent_or_coord_as_value(fn: ir.Function, slice_mask: list[bool], axis: int = 0) -> bool:
  """True if the sliced axis extent ``N`` or axis coordinate flows into any data value or branch.

  Prevents chunked streaming from silently altering functions like ``x + x.shape[axis]``,
  ``x.mean(axis=axis)``, or ``x + np.arange(x.shape[axis])`` that depend on full ``N`` or global index.
  """
  tainted: set[int] = set()
  n_uids: set[int] = set()
  for idx, p in enumerate(fn.params):
    if idx < len(slice_mask) and slice_mask[idx] and isinstance(p, ir.ArrayParam) and len(p.shape) > axis:
      tainted.add(p.shape[axis].uid)
      n_uids.add(p.shape[axis].uid)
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
        if _scan_block(s.then, set(cur_tainted)) or _scan_block(s.orelse, set(cur_tainted)):
          return True
      elif isinstance(s, ir.IndexMap):
        inner_tainted = set(cur_tainted)
        for d, v in zip(s.shape, s.index):
          if isinstance(d, ir.Var) and d.uid in n_uids:
            inner_tainted.add(v.uid)
        if _scan_block(s.body, inner_tainted):
          return True
      elif isinstance(s, ir.IndexReduce):
        inner_tainted = set(cur_tainted)
        for d, v in zip(s.shape, s.index):
          if isinstance(d, ir.Var) and d.uid in n_uids:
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
        if isinstance(s.n, ir.Var) and s.n.uid in n_uids:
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
        if _scan_block(s.body, set(cur_tainted)):
          return True
        if s.where is not None and _expr_uses_tainted_value(s.where, cur_tainted):
          return True
        for u in s.updates:
          if _expr_uses_tainted_value(u.value, cur_tainted):
            return True
      elif isinstance(s, ir.IndexFilter):
        if _scan_block(s.body, set(cur_tainted)) or _expr_uses_tainted_value(s.keep, cur_tainted):
          return True
      elif isinstance(s, ir.IndexExpand):
        if _scan_block(s.count_body, set(cur_tainted)) or _expr_uses_tainted_value(s.count, cur_tainted):
          return True
        if _scan_block(s.emit_body, set(cur_tainted)):
          return True
        for _, val in s.values:
          if _expr_uses_tainted_value(val, cur_tainted):
            return True
      elif isinstance(s, ir.ForRange):
        inner_tainted = set(cur_tainted)
        if (
          _expr_uses_tainted_value(s.start, cur_tainted)
          or _expr_uses_tainted_value(s.stop, cur_tainted)
          or _expr_uses_tainted_value(s.step, cur_tainted)
        ):
          inner_tainted.add(s.var.uid)
        if _scan_block(s.body, inner_tainted):
          return True
      elif isinstance(s, ir.While):
        if _scan_block(s.body, set(cur_tainted)):
          return True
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
      if info.axis_stride_factors and _multiset_contains(tfac, info.axis_stride_factors):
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
      if _expr_mentions_any(t, nax_uids):
        return False
      if info.axis_stride_factors and _multiset_contains(tfac, info.axis_stride_factors):
        return False
  return True


def _init_axis_context(
  fn: ir.Function, slice_mask: list[bool], axis: int = 0
) -> tuple[dict[int, _AlignedBufInfo], set[int], dict[int, ir.Expr]]:
  scalar_defs = _collect_single_def_scalars(fn.body)
  aligned: dict[int, _AlignedBufInfo] = {}
  nax_uids: set[int] = set()
  for idx, p in enumerate(fn.params):
    if idx < len(slice_mask) and slice_mask[idx] and isinstance(p, ir.ArrayParam) and len(p.shape) > axis:
      if p.strides is None:
        stride_factors = _shape_axis_stride_factors(p.shape, axis, scalar_defs)
        outer_strides = tuple(_shape_axis_stride_factors(p.shape, r, scalar_defs) for r in range(axis))
      elif p.stride_axes is not None and len(p.stride_axes) == len(p.strides):
        by_ax = dict(zip(p.stride_axes, p.strides))
        sax = by_ax.get(axis)
        stride_factors = () if sax is None else _mul_factors(_resolve_scalar_expr(sax, scalar_defs))
        outer_strides = tuple(
          () if by_ax.get(r) is None else _mul_factors(_resolve_scalar_expr(by_ax[r], scalar_defs)) for r in range(axis)
        )
      elif len(p.strides) > axis:
        stride_factors = _mul_factors(_resolve_scalar_expr(p.strides[axis], scalar_defs))
        outer_strides = tuple(_mul_factors(_resolve_scalar_expr(p.strides[r], scalar_defs)) for r in range(axis))
      else:
        continue
      aligned[p.buf.uid] = _AlignedBufInfo(
        rank=len(p.shape),
        axis=axis,
        base_offset_uid=p.offset.uid,
        axis_stride_factors=stride_factors,
        outer_stride_factors=outer_strides,
      )
      nax_uids.add(p.shape[axis].uid)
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


def _is_axis0_row_independent(fn: ir.Function, slice_mask: list[bool]) -> bool:
  """Sound static check: output row ``i`` depends exclusively on sliced inputs' row ``i``."""
  aligned, n0_uids, scalar_defs = _init_axis_context(fn, slice_mask, axis=0)
  if not aligned:
    return False

  for s in fn.body:
    if isinstance(s, (ir.Assign, ir.Alloc, ir.Check, ir.Comment, ir.Release, ir.ReleaseScope, ir.Incref)):
      if isinstance(s, ir.Assign) and isinstance(s.value, ir.Var):
        if isinstance(s.var.type, BufType) and s.value.uid in aligned:
          aligned[s.var.uid] = aligned[s.value.uid]
        elif s.value.uid in n0_uids:
          n0_uids.add(s.var.uid)
      continue
    if not isinstance(s, ir.IndexMap):
      return False
    if not _check_axis_map_stmt(s, aligned, n0_uids, scalar_defs, axis=0):
      return False

  if not fn.results:
    return False
  for r in fn.results:
    if not isinstance(r, ir.ArrayResult):
      return False
    if not (isinstance(r.buf, ir.Var) and r.buf.uid in aligned):
      return False
    if not (r.shape and isinstance(r.shape[0], ir.Var) and r.shape[0].uid in n0_uids):
      return False
  return True


@dataclass(frozen=True)
class _ReduceGroupPlan:
  result_indices: tuple[int, ...]
  merge_fn: Callable


@dataclass(frozen=True)
class _ReduceStreamPlan:
  groups: tuple[_ReduceGroupPlan, ...]
  n_results: int


@dataclass(frozen=True)
class _ScanStreamPlan:
  merge_fn: Callable
  arity: int
  result_indices: tuple[int, ...]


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
) -> dict[int, Any] | None:
  """Verify a batch ``ForRange(0, N, 1)`` accumulates purely additively into zeroed output buffer(s)
  with zero cross-row dependencies or loop-carried scalar state."""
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
    stmts: list[ir.Stmt], defined: set[int], inner_loops: set[int], iax_tainted: set[int]
  ) -> tuple[set[int], set[int]] | None:
    cur_def = set(defined)
    cur_taint = set(iax_tainted)
    for st in stmts:
      if isinstance(st, (ir.Comment, ir.ReleaseScope)):
        continue
      if isinstance(st, ir.Assign):
        if not _check_expr(st.value, cur_def, inner_loops, cur_taint):
          return None
        cur_def.add(st.var.uid)
        if _expr_mentions_any(st.value, cur_taint):
          cur_taint.add(st.var.uid)
      elif isinstance(st, ir.ForRange):
        for bnd in (st.start, st.stop, st.step):
          if _expr_mentions_any(bnd, cur_taint) or not _check_expr(bnd, cur_def, inner_loops, cur_taint):
            return None
        inner_res = _check_stmts(st.body, cur_def | {st.var.uid}, inner_loops | {st.var.uid}, cur_taint)
        if inner_res is None:
          return None
        cur_taint |= inner_res[1]
      elif isinstance(st, ir.If):
        if not _check_expr(st.cond, cur_def, inner_loops, cur_taint):
          return None
        t_res = _check_stmts(st.then, cur_def, inner_loops, cur_taint)
        e_res = _check_stmts(st.orelse, cur_def, inner_loops, cur_taint)
        if t_res is None or e_res is None:
          return None
        cur_def = t_res[0] & e_res[0]
        cur_taint = t_res[1] | e_res[1]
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
        if st.atomic == "add":
          if not _check_expr(st.value, cur_def, inner_loops, cur_taint):
            return None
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
      else:
        return None
    return cur_def, cur_taint

  if _check_stmts(loop.body, {iax_uid}, set(), {iax_uid} | nax_uids) is None:
    return None
  return accum_bufs


def _verify_batch_accum_tile(
  stmt: ir.IndexTile | ir.ForRange,
  aligned: dict[int, _AlignedBufInfo],
  nax_uids: set[int],
  scalar_defs: dict[int, ir.Expr],
  zeroed_allocs: dict[int, Any],
  outer_scalar_uids: set[int],
  forbidden_scalars: set[int],
  forbidden_bufs: set[int],
) -> dict[int, Any] | None:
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

  accum_out: dict[int, Any] = {}
  found_batch_loop = False

  def _walk_outer(stmts: list[ir.Stmt], outer_idx: set[int], outer_assigned: set[int]) -> bool:
    nonlocal found_batch_loop
    for s in stmts:
      if isinstance(s, (ir.Comment, ir.ReleaseScope)):
        continue
      if isinstance(s, ir.Assign):
        if isinstance(s.var.type, BufType):
          return False
        if _expr_mentions_any(s.value, nax_uids | forbidden_scalars):
          return False
        for x in ir.walk_expr(s.value):
          if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var):
            if x.buf.uid in aligned or x.buf.uid in forbidden_bufs or x.buf.uid in zeroed_allocs:
              return False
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
          )
          if res is None:
            return False
          found_batch_loop = True
          accum_out.update(res)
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
  scalar_out_map: dict[int, tuple[int, int]],
) -> list[tuple[int, Any]] | None:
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
    return [(dst_var.uid, dst_var.type.elt)]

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
  return [(dst_var.uid, dst_var.type.elt)]


def _verify_reduce_stmt_general(
  red: ir.IndexReduce,
  aligned: dict[int, _AlignedBufInfo],
  nax_uids: set[int],
  scalar_defs: dict[int, ir.Expr],
  *,
  outer_idx_uids: set[int] = frozenset(),
) -> list[tuple[list[ir.Var], Callable, bool]] | None:
  """Verify ``red`` is a sound unmasked, exact-identity associative reduction along ``nax_uids``.

  Returns ``[(result_vars_for_fold, merge_fn, is_pure_add), ...]`` or ``None``.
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

  out_groups: list[tuple[list[ir.Var], Callable, bool]] = []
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
    out_groups.append((res_vars, merge_fn, is_pure_add))
  return out_groups


def _analyze_streamable_reduce(fn: ir.Function, slice_mask: list[bool], axis: int = 0) -> _ReduceStreamPlan | None:
  """Verify ``fn`` is strictly independent along ``axis`` upstream of 1+ associative
  reductions or zeroed batch accumulations (scalar or coupled ``Fold``+``Carry``,
  ``IndexMap(IndexReduce)``, fused ``IndexTile`` VJP accumulations like ``ep_dk``/``ep_dv``,
  single or multi-output tuple, axis 0 or non-0 axis like vocab ``V``)."""
  aligned, nax_uids, scalar_defs = _init_axis_context(fn, slice_mask, axis=axis)
  if not aligned or not fn.results:
    return None

  # Track registered reduction outputs: var_or_buf_uid -> (group_id, field_idx)
  groups_meta: list[tuple[Callable, int]] = []  # (merge_fn, arity)
  pure_add_groups: set[int] = set()
  scalar_out_map: dict[int, tuple[int, int]] = {}
  buf_out_map: dict[int, tuple[int, int]] = {}
  zeroed_allocs: dict[int, Any] = {}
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
    groups: list[tuple[list[ir.Var], Callable, bool]], *, store_map: dict[int, int] | None = None
  ) -> None:
    nonlocal has_reduction
    has_reduction = True
    for rvars, mfn, is_add in groups:
      gid = len(groups_meta)
      groups_meta.append((mfn, len(rvars)))
      if is_add:
        pure_add_groups.add(gid)
      for fi, rv in enumerate(rvars):
        if store_map is not None and rv.uid in store_map:
          buid = store_map[rv.uid]
          buf_out_map[buid] = (gid, fi)
          zeroed_allocs.pop(buid, None)
        else:
          scalar_out_map[rv.uid] = (gid, fi)

  def _register_add_buf(buid: int, elt_type) -> None:
    nonlocal has_reduction
    has_reduction = True
    gid = len(groups_meta)
    groups_meta.append((_make_add_merge(elt_type), 1))
    pure_add_groups.add(gid)
    buf_out_map[buid] = (gid, 0)
    zeroed_allocs.pop(buid, None)

  for s in fn.body:
    if isinstance(s, (ir.Assign, ir.Alloc, ir.Check, ir.Comment, ir.Release, ir.ReleaseScope, ir.Incref)):
      if isinstance(s, ir.Alloc) and s.zero and not s.stack:
        zeroed_allocs[s.var.uid] = s.var.type.elt
      elif isinstance(s, ir.Assign):
        if not isinstance(s.var.type, BufType):
          outer_scalar_uids.add(s.var.uid)
        if scalar_out_map and _expr_mentions_any(s.value, set(scalar_out_map)):
          # Allow pure alias/cast propagation; reject post-reduction arithmetic
          v_src = s.value.arg if isinstance(s.value, ir.Cast) else s.value
          if isinstance(v_src, ir.Var) and v_src.uid in scalar_out_map:
            scalar_out_map[s.var.uid] = scalar_out_map[v_src.uid]
          else:
            return None
        elif isinstance(s.value, ir.Var):
          if isinstance(s.var.type, BufType) and s.value.uid in aligned:
            aligned[s.var.uid] = aligned[s.value.uid]
          elif s.value.uid in nax_uids:
            nax_uids.add(s.var.uid)
        elif (
          isinstance(s.value, ir.Prim)
          and s.value.op == "max"
          and len(s.value.args) == 2
          and (
            (
              isinstance(s.value.args[0], ir.Var)
              and s.value.args[0].uid in nax_uids
              and isinstance(s.value.args[1], ir.Const)
              and int(s.value.args[1].value) == 0
            )
            or (
              isinstance(s.value.args[1], ir.Var)
              and s.value.args[1].uid in nax_uids
              and isinstance(s.value.args[0], ir.Const)
              and int(s.value.args[0].value) == 0
            )
          )
        ):
          nax_uids.add(s.var.uid)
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
        grps = _verify_reduce_stmt_general(reds_in_if[0], aligned, nax_uids, scalar_defs)
        if grps is None:
          return None
        _register_groups(grps)
        for ast in assigns_in_if:
          v_src = ast.value.arg if isinstance(ast.value, ir.Cast) else ast.value
          if isinstance(v_src, ir.Var) and v_src.uid in scalar_out_map:
            scalar_out_map[ast.var.uid] = scalar_out_map[v_src.uid]
          else:
            return None
        continue
      return None

    if isinstance(s, ir.IndexReduce):
      if _stmt_reads_reduced(s, set(scalar_out_map), set(buf_out_map)):
        return None
      grps = _verify_reduce_stmt_general(s, aligned, nax_uids, scalar_defs)
      if grps is None:
        return None
      _register_groups(grps)
      continue

    if isinstance(s, ir.IndexMap):
      if _stmt_reads_reduced(s, set(scalar_out_map), set()):
        return None
      if buf_out_map and _stmt_reads_reduced(s, set(), set(buf_out_map)):
        prop = _try_propagate_linear_add_map(s, aligned, nax_uids, buf_out_map, pure_add_groups, scalar_out_map)
        if prop is None:
          return None
        for dst_uid, dst_elt in prop:
          _register_add_buf(dst_uid, dst_elt)
        continue
      # Case A: Upstream axis-independent map along any single axis matching `nax_uids`
      # (supports both standard row-aligned maps and transposes like `X.T @ Y`!)
      nax_matches = [k for k, d in enumerate(s.shape) if isinstance(d, ir.Var) and d.uid in nax_uids]
      if not s.ordered and len(nax_matches) == 1:
        if not _check_axis_map_stmt(s, aligned, nax_uids, scalar_defs, axis=axis, allow_any_axis=True):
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
      inner_reds: list[ir.IndexReduce] = []
      inner_stores: list[ir.Store] = []
      for sub in s.body:
        if isinstance(sub, (ir.Assign, ir.Comment, ir.Release, ir.ReleaseScope)):
          for e in ir.stmt_exprs(sub):
            for x in ir.walk_expr(e):
              if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var) and x.buf.uid in aligned:
                return None
        elif isinstance(sub, ir.IndexReduce):
          inner_reds.append(sub)
        elif isinstance(sub, ir.Store):
          inner_stores.append(sub)
        else:
          return None
      if not inner_reds or not inner_stores:
        return None
      outer_uids = {v.uid for v in s.index}
      all_grps: list[tuple[list[ir.Var], Callable, bool]] = []
      for ired in inner_reds:
        grps = _verify_reduce_stmt_general(ired, aligned, nax_uids, local_defs, outer_idx_uids=outer_uids)
        if grps is None:
          return None
        all_grps.extend(grps)
      res_to_buf: dict[int, int] = {}
      for st in inner_stores:
        v_src = st.value.arg if isinstance(st.value, ir.Cast) else st.value
        if not (isinstance(v_src, ir.Var) and isinstance(st.buf, ir.Var)):
          return None
        if st.buf.uid in buf_out_map:
          return None
        res_to_buf[v_src.uid] = st.buf.uid
      if not all(rv.uid in res_to_buf for rvars, _, _ in all_grps for rv in rvars):
        return None
      _register_groups(all_grps, store_map=res_to_buf)
      continue

    if isinstance(s, (ir.IndexTile, ir.ForRange)):
      if _stmt_reads_reduced(s, set(scalar_out_map), set(buf_out_map)):
        return None
      accum = _verify_batch_accum_tile(
        s, aligned, nax_uids, scalar_defs, zeroed_allocs, outer_scalar_uids, set(scalar_out_map), set(buf_out_map)
      )
      if accum is None:
        return None
      for buid, elt_type in accum.items():
        _register_add_buf(buid, elt_type)
      continue

    return None

  if not has_reduction:
    return None

  # Map fn.results to registered groups and verify every used coupled group has all fields present
  group_slots: dict[int, dict[int, int]] = {}
  for res_idx, r in enumerate(fn.results):
    hit: tuple[int, int] | None = None
    if isinstance(r, ir.Var):
      hit = scalar_out_map.get(r.uid)
    elif isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
      hit = buf_out_map.get(r.buf.uid)
    if hit is None:
      return None
    gid, fi = hit
    group_slots.setdefault(gid, {})[fi] = res_idx

  plan_groups: list[_ReduceGroupPlan] = []
  for gid, slot_map in group_slots.items():
    mfn, arity = groups_meta[gid]
    if len(slot_map) != arity or any(fi not in slot_map for fi in range(arity)):
      return None
    plan_groups.append(_ReduceGroupPlan(tuple(slot_map[fi] for fi in range(arity)), mfn))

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


def _analyze_streamable_scan(fn: ir.Function, slice_mask: list[bool], axis: int = 0) -> _ScanStreamPlan | None:
  """Verify ``fn`` is strictly independent along ``axis`` upstream of a single associative
  1D or batched 2D/ND prefix scan (scalar or coupled ``Fold``+``Carry``)."""
  aligned, nax_uids, scalar_defs = _init_axis_context(fn, slice_mask, axis=axis)
  if not aligned or not fn.results:
    return None

  scan_out_bufs: list[int] | None = None
  scan_merge_fn: Callable | None = None

  for s in fn.body:
    if isinstance(s, (ir.Assign, ir.Alloc, ir.Check, ir.Comment, ir.Release, ir.ReleaseScope, ir.Incref)):
      if isinstance(s, ir.Assign) and isinstance(s.value, ir.Var):
        if isinstance(s.var.type, BufType) and s.value.uid in aligned:
          aligned[s.var.uid] = aligned[s.value.uid]
        elif s.value.uid in nax_uids:
          nax_uids.add(s.var.uid)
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
        sc = inner_scans[0]
        local_defs = dict(scalar_defs)
        local_defs.update(_collect_single_def_scalars(s.body))
        # Reconstruct full output shape by inserting `sc.n` at `axis` into kept-axis shape `s.shape`
        if axis > len(s.shape):
          return None
        full_out_shape = (*s.shape[:axis], sc.n, *s.shape[axis:])
        hit = _verify_scan_stmt_general(
          sc,
          aligned,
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


def _cached_algebraic_summary(fn, args: tuple, slice_mask: list[bool], axis: int = 0):
  from .algebraic_properties import _elaborate_no_jit, inspect_algebraic_properties
  from .loop_lift import lift_loops

  has_closure = bool(getattr(fn, "__closure__", None))
  sig_key = None
  if not has_closure:
    sig_key = (
      fn.__code__,
      axis,
      tuple(slice_mask),
      tuple(
        (
          "ndarray",
          a.ndim,
          str(a.dtype),
          (*a.shape[:axis], *a.shape[axis + 1 :]) if m else a.shape,
        )
        if isinstance(a, np.ndarray)
        else _scalar_cache_key(a)
        for a, m in zip(args, slice_mask, strict=True)
      ),
    )
    cached = _SUMMARY_CACHE.get(sig_key)
    if cached is not None:
      return cached
  # Shrink only sliced `axis` so other contraction/reshape dimensions stay exact
  tiny_args = []
  for a, do_slice in zip(args, slice_mask, strict=True):
    if isinstance(a, np.ndarray) and do_slice and a.ndim > axis:
      tiny_shape = (*a.shape[:axis], min(int(a.shape[axis]), 4), *a.shape[axis + 1 :])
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


def _identify_stream_candidates(args: tuple) -> list[tuple[int, int, list[bool]]]:
  """Return candidate ``(axis, extent, slice_mask)`` tuples across the largest input array.

  Always puts ``axis == 0`` first (when ``shape[0] > 1``), followed by non-0 axes
  ordered by descending extent (e.g. vocab axis ``V`` in ``(B, V)``).
  """
  arr_entries = [(i, a) for i, a in enumerate(args) if isinstance(a, np.ndarray) and a.ndim >= 1]
  if not arr_entries:
    return []
  _, largest = max(arr_entries, key=lambda item: item[1].nbytes)
  candidates: list[tuple[int, int, list[bool]]] = []
  axes_order: list[int] = []
  if largest.shape[0] > 1:
    axes_order.append(0)
  non0 = [ax for ax in range(1, largest.ndim) if largest.shape[ax] > 1]
  non0.sort(key=lambda ax: -largest.shape[ax])
  axes_order.extend(non0)
  for ax in axes_order:
    n_ax = int(largest.shape[ax])
    mask = [isinstance(a, np.ndarray) and a.ndim > ax and int(a.shape[ax]) == n_ax for a in args]
    candidates.append((ax, n_ax, mask))
  return candidates


def _slice_args_axis(args: tuple, slice_mask: list[bool], axis: int, start: int, stop: int) -> tuple:
  sl = (slice(None),) * axis + (slice(start, stop),)
  return tuple(a[sl] if do_slice else a for a, do_slice in zip(args, slice_mask, strict=True))


def _choose_chunk_size(
  spec_fn: ir.Function,
  args: tuple,
  slice_mask: list[bool],
  axis: int,
  extent: int,
  budget: int,
  full_peak: int,
  *,
  max_device_chunks: int | None = None,
) -> int | None:
  """Select the largest chunk size along ``axis`` whose estimated peak live bytes stay within ``budget``
  with zero unbounded/unknown allocations."""
  if full_peak <= 0:
    sample_args = _slice_args_axis(args, slice_mask, axis, 0, extent)
    rep = estimate_peak_footprint(spec_fn, list(sample_args), max_device_chunks=max_device_chunks)
    return extent if (rep.peak_bytes <= budget and not rep.unknown_allocs) else None
  est = max(1, int(extent * (budget / full_peak) * 0.85))
  chunk = min(extent - 1, est)
  while chunk >= 1:
    sample_args = _slice_args_axis(args, slice_mask, axis, 0, chunk)
    sample_leaves = list(sample_args)
    rep = estimate_peak_footprint(spec_fn, sample_leaves, max_device_chunks=max_device_chunks)
    if rep.peak_bytes <= budget and not rep.unknown_allocs:
      return chunk
    if chunk == 1:
      return None
    chunk = max(1, chunk // 2)
  return None


def _flatten_runtime_result(val: Any) -> list[Any]:
  if isinstance(val, tuple):
    out: list[Any] = []
    for item in val:
      out.extend(_flatten_runtime_result(item))
    return out
  if is_dataclass(val) and not isinstance(val, type):
    out = []
    for f in dc_fields(val):
      out.extend(_flatten_runtime_result(getattr(val, f.name)))
    return out
  return [val]


def _structure_template(val: Any) -> Any:
  """Return a container skeleton (tuples/dataclasses) with leaves replaced by None so
  retaining a template across streaming chunks never pins DeviceArray / GPU allocations."""
  if isinstance(val, tuple):
    return tuple(_structure_template(item) for item in val)
  if is_dataclass(val) and not isinstance(val, type):
    return type(val)(*(_structure_template(getattr(val, f.name)) for f in dc_fields(val)))
  return None


def _materialize_host_leaf(val: Any) -> Any:
  """Convert DeviceArray leaves to host NumPy arrays so chunk GPU allocations are released immediately."""
  from ..backends.device import DeviceArray

  if isinstance(val, DeviceArray):
    return np.asarray(val)
  return val


def _unflatten_runtime_result(template: Any, leaves: list[Any]) -> Any:
  it = iter(leaves)

  def _rebuild(node: Any) -> Any:
    if isinstance(node, tuple):
      return tuple(_rebuild(item) for item in node)
    if is_dataclass(node) and not isinstance(node, type):
      return type(node)(*(_rebuild(getattr(node, f.name)) for f in dc_fields(node)))
    return next(it)

  return _rebuild(template)


def _run_chunk_direct(jfn, chunk_args: tuple, backend_name: str):
  prev = getattr(_stream_state, "active", False)
  _stream_state.active = True
  try:
    spec, leaves, fixups = jfn._prepare(chunk_args, {}, backend_name)
    res = spec._run(leaves)
    for original, converted in fixups:
      if original.flags.writeable:
        np.copyto(original, converted, casting="unsafe")
    return res
  finally:
    _stream_state.active = prev


def _maybe_release_cuda_arenas(backend_name: str) -> None:
  if backend_name == "cuda":
    from ..backends.cuda import release_cached_cuda_arenas

    release_cached_cuda_arenas()


def auto_footprint_cache_key(args: tuple) -> tuple | None:
  """Build a sound cache key capturing all array shapes/dtypes, residency, and scalar extents.

  Returns ``None`` if any argument is an unguarded container (list, dict, dataclass, etc.)
  whose inner dimensions could vary across calls.
  """
  parts: list[Any] = []
  for a in args:
    if isinstance(a, np.ndarray):
      parts.append(("arr", a.shape, a.dtype))
    elif _is_resident_cuda_leaf(a):
      parts.append(("dev_cuda", getattr(a, "shape", ()), getattr(a, "dtype", None)))
    elif getattr(a, "__parakeet_device_array__", False):
      parts.append(("dev_staged", getattr(a, "device", None), getattr(a, "shape", ()), getattr(a, "dtype", None)))
    elif isinstance(a, (bool, np.bool_)):
      parts.append(("bool", bool(a)))
    elif isinstance(a, (int, np.integer)):
      parts.append(("int", int(a)))
    elif isinstance(a, (float, np.floating)):
      parts.append(("float", type(a)))
    else:
      return None
  return tuple(parts)


def _record_auto_peak(spec, args: tuple, peak_bytes: int) -> None:
  cache_key = auto_footprint_cache_key(args)
  if cache_key is None:
    return
  cache = getattr(spec, "_auto_peak_cache", None)
  if cache is None:
    cache = {}
    spec._auto_peak_cache = cache
  if len(cache) >= 64:
    cache.clear()
  cache[cache_key] = peak_bytes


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
  - Exceeds budget & algebraically streamable (pointwise axis-0 map, associative
    single/multi-output reduction or batch accumulation along axis 0 or non-0 reduction
    axis, or associative 1D/ND prefix scan): automatically streams chunks keeping peak
    working set within budget, re-checking live ``cuMemGetInfo`` between chunks in
    ``auto_mode`` to adapt to external VRAM pressure.
  - Exceeds budget & unstreamable: raises a clear diagnostic :class:`MemoryError`.
  """
  call_kwargs = dict(kwargs) if kwargs else {}
  if getattr(_stream_state, "active", False):
    if not call_kwargs:
      return _run_chunk_direct(jfn, args, backend_name)
    spec, leaves, fixups = jfn._prepare(args, call_kwargs, backend_name)
    res = spec._run(leaves)
    for original, converted in fixups:
      if original.flags.writeable:
        np.copyto(original, converted, casting="unsafe")
    return res

  free_vram = 0
  total_vram = 0
  if auto_mode:
    info = mem_info if mem_info is not None else None
    if info is None:
      live = _live_cuda_budget()
      if live is None:
        spec, leaves, fixups = jfn._prepare(args, call_kwargs, backend_name)
        res = spec._run(leaves)
        for original, converted in fixups:
          if original.flags.writeable:
            np.copyto(original, converted, casting="unsafe")
        return res
      budget, free_vram, total_vram = live
    else:
      free_vram, total_vram = info
      if total_vram <= 0:
        spec, leaves, fixups = jfn._prepare(args, call_kwargs, backend_name)
        res = spec._run(leaves)
        for original, converted in fixups:
          if original.flags.writeable:
            np.copyto(original, converted, casting="unsafe")
        return res
      budget = max(1, int(free_vram * 0.80))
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
      spec, leaves, fixups = jfn._prepare(args, call_kwargs, backend_name)
      res = spec._run(leaves)
      for original, converted in fixups:
        if original.flags.writeable:
          np.copyto(original, converted, casting="unsafe")
      return res

  spec, leaves, fixups = jfn._prepare(args, call_kwargs, backend_name)
  max_dev_chunks = _spec_max_device_chunks(spec)
  report = estimate_peak_footprint(spec.function, leaves, max_device_chunks=max_dev_chunks)

  if auto_mode:
    if report.unknown_allocs:
      raise _budget_error(
        jfn.fn.__name__,
        report,
        budget,
        f"cannot prove memory within live VRAM budget due to dynamic/unknown allocation(s): {', '.join(report.unknown_allocs)}",
      )
    needed_bytes = report.additional_peak_bytes
    if needed_bytes <= budget:
      if not call_kwargs:
        _record_auto_peak(spec, args, needed_bytes)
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
      if needed_bytes <= budget:
        if not call_kwargs:
          _record_auto_peak(spec, args, needed_bytes)
        res = spec._run(leaves)
        for original, converted in fixups:
          if original.flags.writeable:
            np.copyto(original, converted, casting="unsafe")
        return res
  else:
    if report.unknown_allocs:
      raise _budget_error(
        jfn.fn.__name__,
        report,
        budget,
        f"cannot prove memory within budget due to dynamic/unknown allocation(s): {', '.join(report.unknown_allocs)}",
      )
    if report.peak_bytes <= budget:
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

  from .algebraic_properties import PrimarySummary

  chosen: tuple[str, int, int, list[bool], int, Any] | None = None
  first_reason: str | None = None

  for axis, extent, slice_mask in candidates:
    summary, elab_fn = _cached_algebraic_summary(jfn.fn, args, slice_mask, axis=axis)
    if summary is None or elab_fn is None:
      if first_reason is None:
        first_reason = "algebraic streamability could not be proven"
      continue

    if _uses_axis_extent_or_coord_as_value(elab_fn, slice_mask, axis=axis):
      if first_reason is None:
        first_reason = "computation depends on the full leading extent or global row index and cannot be chunk-streamed"
      continue

    mode: str | None = None
    plan: Any = None

    # Mode 1: Pointwise / row-independent map along axis 0
    if axis == 0:
      has_pointwise_axis0 = isinstance(summary.output, PrimarySummary) and any(
        r.axis == 0 for r in summary.output.pointwise_axes
      )
      if _is_axis0_row_independent(elab_fn, slice_mask) and (
        not isinstance(summary.output, PrimarySummary) or has_pointwise_axis0
      ):
        mode = "map"

    # Mode 2: Single- or multi-output associative reduction along `axis` (axis 0 OR non-0 axis like vocab V)
    if mode is None:
      red_plan = _analyze_streamable_reduce(elab_fn, slice_mask, axis=axis)
      if red_plan is not None:
        mode = "reduce"
        plan = red_plan

    # Mode 3: 1D or batched ND associative prefix scan along `axis`
    if mode is None:
      scan_plan = _analyze_streamable_scan(elab_fn, slice_mask, axis=axis)
      if scan_plan is not None:
        mode = "scan"
        plan = scan_plan

    if mode is None:
      if first_reason is None:
        first_reason = "operation is neither pointwise along axis 0 nor a proven associative reduction/scan"
      continue

    chunk_sz = _choose_chunk_size(
      spec.function, args, slice_mask, axis, extent, budget, report.peak_bytes, max_device_chunks=max_dev_chunks
    )
    if chunk_sz is None:
      if first_reason is None:
        first_reason = "even a 1-row chunk exceeds vram_budget_bytes (fixed weights or intermediates too large)"
      continue

    chosen = (mode, axis, extent, slice_mask, chunk_sz, plan)
    break

  if chosen is None:
    raise _budget_error(
      jfn.fn.__name__,
      report,
      budget,
      first_reason or "operation is neither pointwise along axis 0 nor a proven associative reduction/scan",
    )

  mode, axis, extent, slice_mask, chunk_sz, plan = chosen

  def _adapt_chunk_sz(cur_chunk_sz: int, cur_budget: int) -> tuple[int, int]:
    if not auto_mode:
      return cur_chunk_sz, cur_budget
    live = _live_cuda_budget()
    if live is None:
      return cur_chunk_sz, cur_budget
    live_budget = live[0]
    if live_budget < cur_budget:
      new_sz = _choose_chunk_size(
        spec.function, args, slice_mask, axis, extent, live_budget, report.peak_bytes, max_device_chunks=max_dev_chunks
      )
      if new_sz is None:
        raise _budget_error(
          jfn.fn.__name__, report, live_budget, "live free VRAM dropped below 1-row minimum during streaming"
        )
      return min(cur_chunk_sz, new_sz), live_budget
    return cur_chunk_sz, cur_budget

  try:
    if mode == "map":
      out_arr = None
      out_tuple: list[np.ndarray] | None = None
      start = 0
      while start < extent:
        stop = min(start + chunk_sz, extent)
        part = _run_chunk_direct(jfn, _slice_args_axis(args, slice_mask, axis, start, stop), backend_name)
        if isinstance(part, tuple):
          leaves_part = [np.asarray(p) for p in part]
          if out_tuple is None:
            out_tuple = [np.empty((extent, *lp.shape[1:]), dtype=lp.dtype) for lp in leaves_part]
          for dst, lp in zip(out_tuple, leaves_part, strict=True):
            dst[start:stop] = lp
          del leaves_part
        else:
          part_np = np.asarray(part)
          if out_arr is None:
            out_arr = np.empty((extent, *part_np.shape[1:]), dtype=part_np.dtype)
          out_arr[start:stop] = part_np
          del part_np
        del part
        _maybe_release_cuda_arenas(backend_name)
        start = stop
        if start < extent:
          chunk_sz, budget = _adapt_chunk_sz(chunk_sz, budget)
      return tuple(out_tuple) if out_tuple is not None else out_arr

    if mode == "reduce":
      assert isinstance(plan, _ReduceStreamPlan)
      acc_leaves: list[Any] | None = None
      template = None
      start = 0
      while start < extent:
        stop = min(start + chunk_sz, extent)
        part = _run_chunk_direct(jfn, _slice_args_axis(args, slice_mask, axis, start, stop), backend_name)
        p_leaves = [_materialize_host_leaf(x) for x in _flatten_runtime_result(part)]
        if acc_leaves is None:
          template = _structure_template(part)
          acc_leaves = list(p_leaves)
        else:
          for grp in plan.groups:
            if len(grp.result_indices) == 1:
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
      return _unflatten_runtime_result(template, acc_leaves)

    # mode == "scan"
    assert isinstance(plan, _ScanStreamPlan)
    out_leaves: list[np.ndarray] | None = None
    carry: Any = None
    template = None
    start = 0
    while start < extent:
      stop = min(start + chunk_sz, extent)
      part = _run_chunk_direct(jfn, _slice_args_axis(args, slice_mask, axis, start, stop), backend_name)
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
