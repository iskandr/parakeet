"""Copies of IR blocks with fresh variables.

A pass that needs the body of an operator more than once (the first element
of a fold, the neighbouring elements of a tile) instantiates it: variables
the block defines get new names, variables named in ``subst`` are replaced
by the given expressions, everything else is shared.
"""

from __future__ import annotations

from . import ir
from .ir import Cast, Const, Expr, Load, Null, Prim, RtCall, Var


def subst_expr(e: Expr, m: dict[int, Expr]) -> Expr:
  """``e`` with variables replaced according to ``m`` (uid -> expression)."""
  if not m:
    return e
  t = type(e)
  if t is Var:
    return m.get(e.uid, e)  # type: ignore[union-attr]
  if t is Const or t is Null:
    return e
  if t is Prim:
    old = e.args  # type: ignore[union-attr]
    n = len(old)
    if n == 2:
      a0 = subst_expr(old[0], m)
      a1 = subst_expr(old[1], m)
      return e if (a0 is old[0] and a1 is old[1]) else Prim(e.op, (a0, a1), e.type)  # type: ignore[union-attr]
    if n == 1:
      a0 = subst_expr(old[0], m)
      return e if a0 is old[0] else Prim(e.op, (a0,), e.type)  # type: ignore[union-attr]
    args = tuple(subst_expr(a, m) for a in old)
    return e if all(x is y for x, y in zip(args, old)) else Prim(e.op, args, e.type)  # type: ignore[union-attr]
  if t is Cast:
    arg = subst_expr(e.arg, m)  # type: ignore[union-attr]
    return e if arg is e.arg else Cast(arg, e.type)  # type: ignore[union-attr]
  if t is Load:
    buf = subst_expr(e.buf, m)  # type: ignore[union-attr]
    index = subst_expr(e.index, m)  # type: ignore[union-attr]
    return e if buf is e.buf and index is e.index else Load(buf, index)  # type: ignore[arg-type,union-attr]
  if t is RtCall:
    old = e.args  # type: ignore[union-attr]
    args = tuple(subst_expr(a, m) for a in old)
    return e if all(x is y for x, y in zip(args, old)) else RtCall(e.name, args, e.type, e.pure)  # type: ignore[union-attr]
  if isinstance(e, Var):
    return m.get(e.uid, e)
  if isinstance(e, (Const, Null)):
    return e
  if isinstance(e, Prim):
    args = tuple(subst_expr(a, m) for a in e.args)
    return e if all(x is y for x, y in zip(args, e.args)) else Prim(e.op, args, e.type)
  if isinstance(e, Cast):
    arg = subst_expr(e.arg, m)
    return e if arg is e.arg else Cast(arg, e.type)
  if isinstance(e, Load):
    buf, index = subst_expr(e.buf, m), subst_expr(e.index, m)
    return e if buf is e.buf and index is e.index else Load(buf, index)  # type: ignore[arg-type]
  if isinstance(e, RtCall):
    args = tuple(subst_expr(a, m) for a in e.args)
    return e if all(x is y for x, y in zip(args, e.args)) else RtCall(e.name, args, e.type, e.pure)
  return e


def defined(block: list[ir.Stmt]) -> dict[int, Var]:
  """Every variable a block (and the blocks inside it) assigns or binds."""
  out: dict[int, Var] = {}
  for s in ir.walk_stmts(block):
    for v in ir.stmt_defs(s):
      out[v.uid] = v
  return out


class Cloner:
  def __init__(self, subst: dict[int, Expr] | None = None, home: ir.Scope | None = None):
    self.m: dict[int, Expr] = dict(subst or {})
    self.scopes: dict[int, ir.Scope] = {}
    self.home = home

  def var(self, v: Var) -> Var:
    """The copy of a variable the block defines."""
    hit = self.m.get(v.uid)
    if hit is None:
      hit = self.m[v.uid] = Var(v.name.rsplit("_", 1)[0], v.type)
    return hit  # type: ignore[return-value]

  def expr(self, e: Expr) -> Expr:
    return subst_expr(e, self.m)

  def scope(self, sc: ir.Scope) -> ir.Scope:
    hit = self.scopes.get(id(sc))
    if hit is None:
      parent = self.scopes.get(id(sc.parent), sc.parent) if sc.parent is not None else None
      hit = self.scopes[id(sc)] = ir.Scope(sc.kind, parent)
      hit.owned = [self.var(v) for v in sc.owned]
    return hit

  def block(self, block: list[ir.Stmt]) -> list[ir.Stmt]:
    for v in defined(block).values():
      self.var(v)
    return [self.stmt(s) for s in block]

  def fold(self, f: ir.Fold) -> ir.Fold:
    result, a, b = self.var(f.result), self.var(f.a), self.var(f.b)
    bindings = [(self.var(c.result), self.var(c.a), self.var(c.b)) for c in f.carries]
    combine = self.block(f.combine)
    carries = [
      ir.Carry(r, self.expr(c.value), ca, cb, self.expr(c.combined), None if c.init is None else self.expr(c.init))
      for c, (r, ca, cb) in zip(f.carries, bindings)
    ]
    return ir.Fold(
      result,
      self.expr(f.value),
      a,
      b,
      combine,
      self.expr(f.combined),
      None if f.init is None else self.expr(f.init),
      f.op,
      f.empty,
      carries,
    )

  def tile_stage(self, st: ir.TileStage) -> ir.TileStage:
    return ir.TileStage(
      self.var(st.buf),
      tuple(self.expr(d) for d in st.shape),
      tuple(self.var(v) for v in st.index),
      [self.stmt(t) for t in st.body],
      self.expr(st.value),
      self.scope(st.scope),
    )

  def monoidal_tile_plan(self, mp: ir.MonoidalTilePlan) -> ir.MonoidalTilePlan:
    x = self.expr
    return ir.MonoidalTilePlan(
      kind=mp.kind,
      elt=mp.elt,
      batch_shape=tuple(x(d) for d in mp.batch_shape),
      batch_index=tuple(self.var(v) for v in mp.batch_index),
      m_dim=x(mp.m_dim),
      n_dim=x(mp.n_dim),
      k_dim=x(mp.k_dim),
      d_dim=None if mp.d_dim is None else x(mp.d_dim),
      stages={k: self.tile_stage(st) for k, st in mp.stages.items()},
      score_op=mp.score_op,
      score_scale=None if mp.score_scale is None else x(mp.score_scale),
      mask_cond=None if mp.mask_cond is None else x(mp.mask_cond),
      mask_index_vars=None
      if mp.mask_index_vars is None
      else (self.var(mp.mask_index_vars[0]), self.var(mp.mask_index_vars[1])),
      mask_buf=None if mp.mask_buf is None else x(mp.mask_buf),  # type: ignore[arg-type]
      mask_index=None if mp.mask_index is None else x(mp.mask_index),
      mask_fill=None if mp.mask_fill is None else x(mp.mask_fill),
      tile_false_guard=None if mp.tile_false_guard is None else x(mp.tile_false_guard),
      tile_true_guard=None if mp.tile_true_guard is None else x(mp.tile_true_guard),
      tile_origin_vars=None
      if mp.tile_origin_vars is None
      else (self.var(mp.tile_origin_vars[0]), self.var(mp.tile_origin_vars[1])),
      out_bufs={k: x(v) for k, v in mp.out_bufs.items()},  # type: ignore[misc]
      aux_exprs={k: x(e) for k, e in mp.aux_exprs.items()},
      split_k=mp.split_k,
    )

  def stmt(self, s: ir.Stmt) -> ir.Stmt:
    x, b = self.expr, lambda blk: [self.stmt(t) for t in blk]
    if isinstance(s, ir.Assign):
      return ir.Assign(self.var(s.var), x(s.value))
    if isinstance(s, ir.Store):
      af = None if s.atomic_fold is None else self.fold(s.atomic_fold)
      return ir.Store(x(s.buf), x(s.index), x(s.value), s.atomic, af)  # type: ignore[arg-type]
    if isinstance(s, ir.If):
      return ir.If(x(s.cond), b(s.then), b(s.orelse))
    if isinstance(s, ir.ForRange):
      red = s.reduction
      if red is not None:
        accs = red[1] if isinstance(red[1], (list, tuple)) else [red[1]]
        red = (red[0], [x(a) for a in accs])
      sc = self.scope(s.scope)
      return ir.ForRange(self.var(s.var), x(s.start), x(s.stop), x(s.step), b(s.body), sc, s.simd, red)
    if isinstance(s, ir.While):
      sc = self.scope(s.scope)
      return ir.While(b(s.body), sc)
    if isinstance(s, (ir.Break, ir.Continue, ir.Comment)):
      return s
    if isinstance(s, ir.Alloc):
      return ir.Alloc(self.var(s.var), x(s.count), s.zero, s.stack)
    if isinstance(s, ir.Incref):
      return ir.Incref(x(s.buf))
    if isinstance(s, ir.Release):
      return ir.Release(x(s.var))  # type: ignore[arg-type]
    if isinstance(s, ir.ReleaseScope):
      return ir.ReleaseScope(self.scope(s.scope))
    if isinstance(s, ir.Check):
      return ir.Check(x(s.cond), s.err, tuple(x(a) for a in s.args))
    if isinstance(s, ir.CallSub):
      return ir.CallSub(s.sub_idx, tuple(x(a) for a in s.args), tuple(self.var(v) for v in s.outs), s.slot_base)
    if isinstance(s, ir.ParLoop):
      sc = self.scope(s.scope)
      return ir.ParLoop(
        x(s.total), x(s.nchunks), self.var(s.chunk), self.var(s.start), self.var(s.stop), b(s.body),
        sc, s.kind, s.loc, s.heavy, None if s.work is None else x(s.work),
        monoidal_tile=None if s.monoidal_tile is None else self.monoidal_tile_plan(s.monoidal_tile),
        single_thread_blas=s.single_thread_blas, split_slice_rows=s.split_slice_rows,
      )  # fmt: skip
    if isinstance(s, ir.IndexMap):
      sc = self.scope(s.scope)
      return ir.IndexMap(
        tuple(x(d) for d in s.shape), tuple(self.var(v) for v in s.index), b(s.body), sc,
        s.ordered, s.parallel, s.loc, schedule=s.schedule, schedule_hint=s.schedule_hint,
        split_slice_rows=s.split_slice_rows,
      )  # fmt: skip
    if isinstance(s, ir.IndexTile):
      sc = self.scope(s.scope)
      return ir.IndexTile(
        tuple(x(d) for d in s.shape),
        tuple(None if d is None else x(d) for d in s.tile_shape),
        tuple(self.var(v) for v in s.origin),
        tuple(self.var(v) for v in s.extent),
        [self.tile_stage(st) for st in s.stages],
        b(s.body),
        sc,
        s.level,
        s.parallel,
        s.loc,
        monoidal_tile=None if s.monoidal_tile is None else self.monoidal_tile_plan(s.monoidal_tile),
        schedule=s.schedule,
      )
    if isinstance(s, ir.IndexReduce):
      sc = self.scope(s.scope)
      home = self.scopes.get(id(s.home)) or self.home or s.home
      return ir.IndexReduce(
        tuple(x(d) for d in s.shape), tuple(self.var(v) for v in s.index), b(s.body), [self.fold(f) for f in s.folds],
        sc, home, s.parallel, s.loc, b(s.pre), None if s.where is None else x(s.where),
        schedule=s.schedule, schedule_hint=s.schedule_hint,
      )  # fmt: skip
    if isinstance(s, ir.IndexScan):
      sc = self.scope(s.scope)
      return ir.IndexScan(
        x(s.n),
        self.var(s.index),
        b(s.body),
        self.fold(s.fold),
        b(s.emit),
        sc,
        s.parallel,
        s.loc,
        schedule=s.schedule,
        schedule_hint=s.schedule_hint,
      )
    if isinstance(s, ir.IndexWavefront):
      sc = self.scope(s.scope)
      return ir.IndexWavefront(
        tuple(x(e) for e in s.shape),
        tuple(self.var(v) for v in s.coords),
        s.offsets,
        tuple(tuple(self.var(v) for v in fields) for fields in s.predecessors),
        tuple(tuple(x(e) for e in fields) for fields in s.boundaries),
        tuple(x(e) for e in s.initial),
        b(s.body),
        tuple(x(e) for e in s.next_vals),
        tuple(self.var(v) for v in s.results),
        sc,
        s.normal,
        s.legacy_edges,
        None if s.band is None else x(s.band),
        s.track_max,
        None if s.max_val is None else self.var(s.max_val),
        None if s.best_i is None else self.var(s.best_i),
        None if s.best_j is None else self.var(s.best_j),
        s.loc,
        schedule=s.schedule,
        schedule_hint=s.schedule_hint,
      )
    if isinstance(s, ir.IndexFilter):
      sc = self.scope(s.scope)
      return ir.IndexFilter(
        x(s.n), self.var(s.index), b(s.body), x(s.keep), self.var(s.out), self.var(s.count), sc,
        s.parallel, s.loc, schedule=s.schedule, schedule_hint=s.schedule_hint,
      )  # fmt: skip
    if isinstance(s, ir.IndexExpand):
      csc = self.scope(s.count_scope)
      esc = self.scope(s.emit_scope)
      return ir.IndexExpand(
        x(s.n),
        self.var(s.index),
        b(s.count_body),
        x(s.count),
        self.var(s.emit_index),
        b(s.emit_body),
        [(self.var(buf), x(val)) for buf, val in s.values],
        self.var(s.offsets),
        self.var(s.total),
        csc,
        esc,
        s.parallel,
        s.loc,
        schedule=s.schedule,
        schedule_hint=s.schedule_hint,
      )
    if isinstance(s, ir.IndexScatter):
      sc = self.scope(s.scope)
      return ir.IndexScatter(
        tuple(x(d) for d in s.shape),
        tuple(self.var(v) for v in s.index),
        b(s.body),
        x(s.dest_size),
        x(s.target),
        [
          ir.ScatterUpdate(
            x(u.buf),
            x(u.value),
            u.op,
            None if u.fold is None else self.fold(u.fold),
            u.associative,
            u.commutative,
            None if u.target is None else x(u.target),
          )
          for u in s.updates
        ],
        sc,
        s.parallel,
        s.loc,
        None if s.where is None else x(s.where),
        schedule=s.schedule,
        schedule_hint=s.schedule_hint,
      )
    raise TypeError(f"cannot clone {type(s).__name__}")


def clone_block(block: list[ir.Stmt], subst: dict[int, Expr] | None = None) -> tuple[list[ir.Stmt], Cloner]:
  """A copy of ``block`` with fresh names for what it defines."""
  c = Cloner(subst)
  return c.block(block), c


__all__ = ["Cloner", "clone_block", "defined", "subst_expr"]
