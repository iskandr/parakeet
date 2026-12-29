"""Unified inter-procedural ``LiveFields`` analysis for bufferized Parakeet IR.

Computes, for any :class:`~parakeet.syntax.ir.Function` (pre- or post-lowering,
and inter-procedurally across :class:`~parakeet.syntax.ir.CallSub` subfunctions),
the exact set of parameter leaf buffers that are:

* **read** (buffer memory loaded, returned, or consumed by a subfunction/runtime call),
* **written** (buffer memory mutated by stores, scatters, plans, or impure calls),
* **shape-only** (only shape/stride/offset metadata read, never buffer memory), or
* **dead** (buffer memory neither read nor written).

Used by:

1. :func:`~parakeet.transforms.algebraic_graph.compute_boundary_profile` to
   populate ``BoundaryProfile.live_fields`` across modular subfunction boundaries.
2. :class:`~parakeet.api.Specialization` to skip deinterleaving/copying dead
   fields of external NumPy structured AoS arrays and to restrict post-call
   ``fixups`` writeback strictly to mutated fields.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from typing import Any

from ..ndtypes import BufType
from ..syntax import ir


@dataclass(frozen=True)
class LiveFieldsInfo:
  """Inter-procedural parameter liveness and mutation summary for an ``ir.Function``."""

  param_count: int
  all_buf_params: frozenset[int]
  read_params: frozenset[int]
  written_params: frozenset[int]
  shape_only_params: frozenset[int]
  live_params: frozenset[int]
  dead_params: frozenset[int]
  read_buf_params: frozenset[int]
  written_buf_params: frozenset[int]
  live_buf_params: frozenset[int]
  dead_buf_params: frozenset[int]
  # For each result index k, the set of formal param indices whose buffer it may alias.
  result_param_aliases: tuple[frozenset[int], ...] = ()

  def is_param_live(self, idx: int) -> bool:
    return idx in self.live_params

  def is_buf_live(self, idx: int) -> bool:
    return idx in self.live_buf_params

  def is_buf_written(self, idx: int) -> bool:
    return idx in self.written_buf_params

  def param_live_map(self) -> dict[int, frozenset[int]]:
    """Map each formal parameter index to ``frozenset({0})`` if live else ``frozenset()``."""
    return {i: (frozenset({0}) if i in self.live_params else frozenset()) for i in range(self.param_count)}


def _collect_plan_buf_vars(obj: Any, out_read: set[int], out_write: set[int], *, _seen: set[int] | None = None) -> None:
  """Recursively collect buffer ``Var`` UIDs referenced inside a backend lowering plan."""
  if obj is None or isinstance(obj, (int, float, bool, str, bytes)):
    return
  oid = id(obj)
  if _seen is None:
    _seen = set()
  if oid in _seen:
    return
  _seen.add(oid)

  if isinstance(obj, ir.Var):
    if isinstance(obj.type, BufType):
      out_read.add(obj.uid)
    return
  if isinstance(obj, ir.Expr):
    for node in ir.walk_expr(obj):
      if isinstance(node, ir.Var) and isinstance(node.type, BufType):
        out_read.add(node.uid)
    return
  if isinstance(obj, ir.Stmt):
    return
  if isinstance(obj, dict):
    for k, v in obj.items():
      _collect_plan_buf_vars(k, out_read, out_write, _seen=_seen)
      _collect_plan_buf_vars(v, out_read, out_write, _seen=_seen)
    return
  if isinstance(obj, (list, tuple, set, frozenset)):
    for item in obj:
      _collect_plan_buf_vars(item, out_read, out_write, _seen=_seen)
    return
  if is_dataclass(obj) and not isinstance(obj, type):
    for f in fields(obj):
      fname = f.name
      val = getattr(obj, fname, None)
      if val is None:
        continue
      if fname in ("out", "out_buf", "out_bufs", "dst", "dst_buf", "dst_bufs", "updates"):
        sub_r: set[int] = set()
        _collect_plan_buf_vars(val, sub_r, out_write, _seen=_seen)
        out_write.update(sub_r)
        out_read.update(sub_r)
      else:
        _collect_plan_buf_vars(val, out_read, out_write, _seen=_seen)


def _expr_var_uids(e: Any) -> set[int]:
  out: set[int] = set()
  if isinstance(e, ir.Expr):
    for node in ir.walk_expr(e):
      if isinstance(node, ir.Var):
        out.add(node.uid)
  elif isinstance(e, (tuple, list)):
    for item in e:
      out.update(_expr_var_uids(item))
  return out


def _result_exprs(r: Any) -> list[ir.Expr]:
  if isinstance(r, ir.Expr):
    return [r]
  if isinstance(r, ir.ArrayResult):
    return [r.buf, r.offset, *r.shape, *r.strides]
  out: list[ir.Expr] = []
  if is_dataclass(r):
    for f in fields(r):
      v = getattr(r, f.name)
      if isinstance(v, ir.Expr):
        out.append(v)
      elif isinstance(v, (tuple, list)):
        out.extend(x for x in v if isinstance(x, ir.Expr))
  return out


def _iter_callsub_param_args(
  args: tuple[ir.Expr, ...],
  sub_params: list[ir.Var | ir.ArrayParam],
):
  """Yield ``(sub_param_idx, sub_param, primary_arg, meta_args)`` for both flat-Var and ArrayParam CallSub ABIs."""
  if len(args) == len(sub_params):
    for sp_idx, (a, sp) in enumerate(zip(args, sub_params)):
      yield sp_idx, sp, a, ()
    return
  pos = 0
  for sp_idx, sp in enumerate(sub_params):
    if pos >= len(args):
      break
    if isinstance(sp, ir.ArrayParam):
      buf_a = args[pos]
      pos += 1
      n_meta = 1 + len(sp.shape) + (len(sp.strides) if sp.strides is not None else 0)
      meta = args[pos : pos + n_meta]
      pos += n_meta
      yield sp_idx, sp, buf_a, meta
    else:
      yield sp_idx, sp, args[pos], ()
      pos += 1


def _analyze_function(fn: ir.Function, memo: dict[int, LiveFieldsInfo], active: set[int]) -> LiveFieldsInfo:
  fid = id(fn)
  cached = memo.get(fid)
  if cached is not None:
    return cached
  if fid in active:
    # Conservative fallback on any cyclic subfunction graph.
    all_p = frozenset(range(len(fn.params)))
    buf_p = frozenset(i for i, p in enumerate(fn.params) if isinstance(p, ir.ArrayParam))
    return LiveFieldsInfo(
      param_count=len(fn.params),
      all_buf_params=buf_p,
      read_params=all_p,
      written_params=buf_p,
      shape_only_params=frozenset(),
      live_params=all_p,
      dead_params=frozenset(),
      read_buf_params=buf_p,
      written_buf_params=buf_p,
      live_buf_params=buf_p,
      dead_buf_params=frozenset(),
      result_param_aliases=tuple(buf_p for _ in fn.results),
    )

  active.add(fid)
  try:
    all_buf_params: set[int] = set()
    scalar_uid_to_param: dict[int, int] = {}
    meta_uid_to_param: dict[int, int] = {}
    buf_aliases: dict[int, set[int]] = {}
    param_writes_flag: dict[int, bool] = {}

    for idx, p in enumerate(fn.params):
      if isinstance(p, ir.ArrayParam):
        all_buf_params.add(idx)
        buf_aliases[p.buf.uid] = {idx}
        param_writes_flag[idx] = bool(p.writes)
        if isinstance(p.offset, ir.Var):
          meta_uid_to_param[p.offset.uid] = idx
        for d in p.shape:
          if isinstance(d, ir.Var):
            meta_uid_to_param[d.uid] = idx
        if p.strides is not None:
          for st in p.strides:
            if isinstance(st, ir.Var):
              meta_uid_to_param[st.uid] = idx
      elif isinstance(p, ir.Var):
        if isinstance(p.type, BufType):
          all_buf_params.add(idx)
          buf_aliases[p.uid] = {idx}
          param_writes_flag[idx] = True
        else:
          scalar_uid_to_param[p.uid] = idx

    # Pre-analyze called subfunctions inter-procedurally so CallSub output aliases propagate too.
    sub_infos: dict[int, LiveFieldsInfo] = {}
    for s in ir.walk_stmts(fn.body):
      if isinstance(s, ir.CallSub) and 0 <= s.sub_idx < len(fn.subfunctions):
        if s.sub_idx not in sub_infos:
          sub_infos[s.sub_idx] = _analyze_function(fn.subfunctions[s.sub_idx], memo, active)

    # Fixed-point buffer alias propagation (Assign of BufType vars & CallSub returning aliased buffers).
    all_stmts = list(ir.walk_stmts(fn.body))
    changed = True
    while changed:
      changed = False
      for s in all_stmts:
        if isinstance(s, ir.Assign) and isinstance(s.var.type, BufType):
          src_params: set[int] = set()
          for u in _expr_var_uids(s.value):
            if u in buf_aliases:
              src_params.update(buf_aliases[u])
          if src_params:
            cur = buf_aliases.setdefault(s.var.uid, set())
            before = len(cur)
            cur.update(src_params)
            if len(cur) != before:
              changed = True
        elif isinstance(s, ir.CallSub) and s.sub_idx in sub_infos:
          sub_fn = fn.subfunctions[s.sub_idx]
          sub_info = sub_infos[s.sub_idx]
          arg_to_caller_params: dict[int, set[int]] = {}
          for p_idx, sub_p, arg_e, _meta in _iter_callsub_param_args(s.args, sub_fn.params):
            if isinstance(sub_p, ir.ArrayParam) or (isinstance(sub_p, ir.Var) and isinstance(sub_p.type, BufType)):
              ap: set[int] = set()
              for u in _expr_var_uids(arg_e):
                if u in buf_aliases:
                  ap.update(buf_aliases[u])
              if ap:
                arg_to_caller_params[p_idx] = ap
          out_pos = 0
          for res_item, res_aliases in zip(sub_fn.results, sub_info.result_param_aliases):
            if out_pos >= len(s.outs):
              break
            out_v = s.outs[out_pos]
            if isinstance(res_item, ir.ArrayResult):
              out_pos += 1 + 1 + len(res_item.shape) + len(res_item.strides)
            else:
              out_pos += 1
            if not isinstance(out_v.type, BufType) or not res_aliases:
              continue
            mapped: set[int] = set()
            for sp_idx in res_aliases:
              mapped.update(arg_to_caller_params.get(sp_idx, ()))
            if mapped:
              cur = buf_aliases.setdefault(out_v.uid, set())
              before = len(cur)
              cur.update(mapped)
              if len(cur) != before:
                changed = True

    read_buf: set[int] = set()
    written_buf: set[int] = set()
    read_scalars: set[int] = set()
    meta_read_buf: set[int] = set()

    def _note_expr_reads(e: Any, *, ignore_buf_only: bool = False) -> None:
      if isinstance(e, ir.Expr):
        for node in ir.walk_expr(e):
          if isinstance(node, ir.Load):
            if isinstance(node.buf, ir.Var) and node.buf.uid in buf_aliases:
              read_buf.update(buf_aliases[node.buf.uid])
          elif isinstance(node, ir.RtCall):
            for a in node.args:
              for u in _expr_var_uids(a):
                if u in buf_aliases:
                  read_buf.update(buf_aliases[u])
                  if not node.pure:
                    written_buf.update(buf_aliases[u])
                  else:
                    for pidx in buf_aliases[u]:
                      if param_writes_flag.get(pidx, False):
                        written_buf.add(pidx)
          elif isinstance(node, ir.Var):
            u = node.uid
            if u in scalar_uid_to_param:
              read_scalars.add(scalar_uid_to_param[u])
            if u in meta_uid_to_param:
              meta_read_buf.add(meta_uid_to_param[u])
            if not ignore_buf_only and u in buf_aliases:
              read_buf.update(buf_aliases[u])
      elif isinstance(e, (tuple, list)):
        for item in e:
          _note_expr_reads(item, ignore_buf_only=ignore_buf_only)

    for s in all_stmts:
      if isinstance(s, (ir.Comment, ir.Release, ir.ReleaseScope)):
        continue
      if isinstance(s, ir.Incref):
        # Incref on an input buffer only matters if it escapes in results or a call; handled there.
        continue
      if isinstance(s, ir.Store):
        if isinstance(s.buf, ir.Var) and s.buf.uid in buf_aliases:
          written_buf.update(buf_aliases[s.buf.uid])
          if s.atomic is not None or s.atomic_fold is not None:
            read_buf.update(buf_aliases[s.buf.uid])
        _note_expr_reads(s.index)
        _note_expr_reads(s.value)
        if isinstance(s.atomic_fold, ir.Fold):
          _note_expr_reads(s.atomic_fold.combined)
          if s.atomic_fold.init is not None:
            _note_expr_reads(s.atomic_fold.init)
          for c in s.atomic_fold.carries:
            _note_expr_reads(c.combined)
            if c.init is not None:
              _note_expr_reads(c.init)
      elif isinstance(s, ir.Assign):
        if isinstance(s.var.type, BufType):
          # Aliasing a buffer to a local var does not itself read memory unless the alias is used;
          # still track scalar/meta vars and any RtCall/Load inside s.value.
          _note_expr_reads(s.value, ignore_buf_only=True)
        else:
          _note_expr_reads(s.value)
      elif isinstance(s, ir.IndexScatter):
        for u in s.updates:
          if isinstance(u.buf, ir.Var) and u.buf.uid in buf_aliases:
            written_buf.update(buf_aliases[u.buf.uid])
            if u.op != "assign":
              read_buf.update(buf_aliases[u.buf.uid])
          _note_expr_reads(u.value)
          if u.target is not None:
            _note_expr_reads(u.target)
          if u.fold is not None:
            _note_expr_reads(u.fold.combined)
            if u.fold.init is not None:
              _note_expr_reads(u.fold.init)
            for c in u.fold.carries:
              _note_expr_reads(c.combined)
              if c.init is not None:
                _note_expr_reads(c.init)
        _note_expr_reads(s.shape)
        _note_expr_reads(s.dest_size)
        _note_expr_reads(s.target)
        if s.where is not None:
          _note_expr_reads(s.where)
      elif isinstance(s, ir.IndexFilter):
        if s.out.uid in buf_aliases:
          written_buf.update(buf_aliases[s.out.uid])
        _note_expr_reads(s.n)
        _note_expr_reads(s.keep)
      elif isinstance(s, ir.IndexExpand):
        if s.offsets.uid in buf_aliases:
          written_buf.update(buf_aliases[s.offsets.uid])
        for buf, val in s.values:
          if buf.uid in buf_aliases:
            written_buf.update(buf_aliases[buf.uid])
          _note_expr_reads(val)
        _note_expr_reads(s.n)
        _note_expr_reads(s.count)
      elif isinstance(s, ir.CallSub):
        if s.sub_idx in sub_infos:
          sub_fn = fn.subfunctions[s.sub_idx]
          sub_info = sub_infos[s.sub_idx]
          for sp_idx, sub_p, arg_e, meta_args in _iter_callsub_param_args(s.args, sub_fn.params):
            if isinstance(sub_p, ir.ArrayParam) or (isinstance(sub_p, ir.Var) and isinstance(sub_p.type, BufType)):
              if sp_idx in sub_info.read_buf_params:
                for u in _expr_var_uids(arg_e):
                  if u in buf_aliases:
                    read_buf.update(buf_aliases[u])
              if sp_idx in sub_info.written_buf_params:
                for u in _expr_var_uids(arg_e):
                  if u in buf_aliases:
                    written_buf.update(buf_aliases[u])
              # Any scalar/meta vars inside the arg expression are read if sub_p is live or shape-only.
              if sp_idx in sub_info.live_params or sp_idx in sub_info.shape_only_params:
                _note_expr_reads(arg_e, ignore_buf_only=True)
                for ma in meta_args:
                  _note_expr_reads(ma)
            else:
              if sp_idx in sub_info.live_params:
                _note_expr_reads(arg_e)
        else:
          # Unknown subfunction: conservatively mark all buffer args read (and written if param.writes).
          for arg_e in s.args:
            _note_expr_reads(arg_e)
            for u in _expr_var_uids(arg_e):
              if u in buf_aliases:
                for pidx in buf_aliases[u]:
                  if param_writes_flag.get(pidx, False):
                    written_buf.add(pidx)
      elif isinstance(s, (ir.ParLoop, ir.IndexTile)):
        for e in ir.stmt_exprs(s):
          _note_expr_reads(e)
        plan_attrs = (
          (
            "shared_tile",
            "monoidal_tile",
            "warp_reduce",
            "column_reduce",
            "block_resident",
            "chained_scan",
            "block_reduce",
            "block_filter",
            "block_scatter",
          )
          if isinstance(s, ir.ParLoop)
          else ("shared_tile", "monoidal_tile")
        )
        pr: set[int] = set()
        pw: set[int] = set()
        for attr in plan_attrs:
          plan = getattr(s, attr, None)
          if plan is not None:
            _collect_plan_buf_vars(plan, pr, pw)
        if isinstance(s, ir.IndexTile):
          for stg in s.stages:
            _note_expr_reads(stg.shape)
            _note_expr_reads(stg.value)
        for u in pr:
          if u in buf_aliases:
            read_buf.update(buf_aliases[u])
        for u in pw:
          if u in buf_aliases:
            written_buf.update(buf_aliases[u])
      else:
        for e in ir.stmt_exprs(s):
          _note_expr_reads(e)

    # Check function results: any returned buffer param is live/read and recorded in result_param_aliases.
    res_aliases_list: list[frozenset[int]] = []
    for r in fn.results:
      r_alias: set[int] = set()
      if isinstance(r, ir.ArrayResult):
        for u in _expr_var_uids(r.buf):
          if u in buf_aliases:
            read_buf.update(buf_aliases[u])
            r_alias.update(buf_aliases[u])
        _note_expr_reads(r.offset)
        _note_expr_reads(r.shape)
        _note_expr_reads(r.strides)
      else:
        for ex in _result_exprs(r):
          _note_expr_reads(ex)
          for u in _expr_var_uids(ex):
            if u in buf_aliases:
              r_alias.update(buf_aliases[u])
      res_aliases_list.append(frozenset(r_alias))

    live_buf = frozenset(read_buf | written_buf)
    dead_buf = frozenset(all_buf_params - live_buf)
    shape_only = frozenset(meta_read_buf - live_buf)
    read_params = frozenset(read_scalars | read_buf)
    written_params = frozenset(written_buf)
    live_params = frozenset(read_params | written_params)
    dead_params = frozenset(set(range(len(fn.params))) - live_params)

    info = LiveFieldsInfo(
      param_count=len(fn.params),
      all_buf_params=frozenset(all_buf_params),
      read_params=read_params,
      written_params=written_params,
      shape_only_params=shape_only,
      live_params=live_params,
      dead_params=dead_params,
      read_buf_params=frozenset(read_buf),
      written_buf_params=frozenset(written_buf),
      live_buf_params=live_buf,
      dead_buf_params=dead_buf,
      result_param_aliases=tuple(res_aliases_list),
    )
    memo[fid] = info
    return info
  finally:
    active.discard(fid)


def analyze_live_fields(fn: ir.Function) -> LiveFieldsInfo:
  """Analyze ``fn`` (and all transitively called subfunctions) and return its :class:`LiveFieldsInfo`."""
  return _analyze_function(fn, {}, set())


__all__ = ["LiveFieldsInfo", "analyze_live_fields"]
