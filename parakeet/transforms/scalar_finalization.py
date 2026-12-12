"""Schedule scalar tensor writes and their final reductions on CUDA."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..ndtypes import BufType
from ..syntax import ir
from ..syntax.ops import ONE, ZERO
from .algebraic_properties import infer_fold_identity, is_associative_fold
from .tiling import analyze_fold_monoid


class _FinalBody(list):
  """Kernel body list for :class:`Finalization` that routes top-level
  ``ir.Release`` statements (e.g. carried-partial scratch buffers) into
  ``Finalization.releases`` so they execute on the host after the 1-thread
  finalization kernel."""

  def __init__(self, releases: list, items=()) -> None:
    super().__init__()
    self._releases = releases
    self.extend(items)

  def append(self, item) -> None:
    if isinstance(item, ir.Release):
      self._releases.append(item)
    else:
      super().append(item)

  def extend(self, items) -> None:
    for item in items:
      self.append(item)


@dataclass
class Finalization:
  body: list = field(default_factory=list)
  releases: list = field(default_factory=list)

  def __post_init__(self) -> None:
    if not isinstance(self.body, _FinalBody):
      self.body = _FinalBody(self.releases, self.body)


def _is_pure_scalar_expr(expr: ir.Expr) -> bool:
  return all(
    isinstance(x, (ir.Const, ir.Var, ir.Cast, ir.Prim)) and not isinstance(x.type, BufType) for x in ir.walk_expr(expr)
  )


def _is_finalizable_reduce(s: ir.IndexReduce, definitions: Counter) -> bool:
  """True when ``s`` is a parallel associative reduction whose partial-combine
  finalization can run entirely inside a 1-thread CUDA kernel without host syncs."""
  if not s.parallel or not s.folds:
    return False
  if not all(is_associative_fold(f, s.body)[0] for f in s.folds):
    return False
  if s.where is not None and not all(
    not f.carries and is_associative_fold(f, s.body)[0] and infer_fold_identity(f, s.body) is not None for f in s.folds
  ):
    return False
  seeded = s.folds[0].init is not None
  if seeded:
    for f in s.folds:
      if f.init is None or f.carries or not _is_pure_scalar_expr(f.init):
        return False
      if any(definitions[v.uid] > 1 for v in ir.walk_expr(f.init) if isinstance(v, ir.Var)):
        return False
  else:
    if s.where is not None:
      return False
    if any(f.init is not None for f in s.folds):
      return False
    if not any(f.empty is not None for f in s.folds):
      return False
  for f in s.folds:
    info = analyze_fold_monoid(f)
    if not info.associative:
      return False
    if f.combine or f.carries:
      for st in ir.walk_stmts(f.combine):
        if not isinstance(st, (ir.Assign, ir.If, ir.Comment)):
          return False
        if isinstance(st, ir.Assign) and isinstance(st.var.type, BufType):
          return False
        if not all(_is_pure_scalar_expr(e) for e in ir.stmt_exprs(st)):
          return False
      if not _is_pure_scalar_expr(f.combined):
        return False
      if any(not _is_pure_scalar_expr(cy.combined) for cy in f.carries):
        return False
  return True


_PROMOTABLE_SCALARS = frozenset(
  {
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
  }
)


def _subst_var_expr(expr: ir.Expr, target_uid: int, replacement: ir.Expr) -> ir.Expr:
  if isinstance(expr, ir.Var):
    return replacement if expr.uid == target_uid else expr
  if isinstance(expr, ir.Prim):
    args = tuple(_subst_var_expr(a, target_uid, replacement) for a in expr.args)
    return expr if all(a is b for a, b in zip(args, expr.args)) else ir.Prim(expr.op, args, expr.type)
  if isinstance(expr, ir.Cast):
    arg = _subst_var_expr(expr.arg, target_uid, replacement)
    return expr if arg is expr.arg else ir.Cast(arg, expr.type)
  if isinstance(expr, ir.Load):
    idx = _subst_var_expr(expr.index, target_uid, replacement)
    return expr if idx is expr.index else ir.Load(expr.buf, idx)
  if isinstance(expr, ir.RtCall):
    args = tuple(_subst_var_expr(a, target_uid, replacement) for a in expr.args)
    return expr if all(a is b for a, b in zip(args, expr.args)) else ir.RtCall(expr.name, args, expr.type, expr.pure)
  return expr


def _subst_var_stmts(stmts: list, target_uid: int, replacement: ir.Expr) -> None:
  for idx, s in enumerate(stmts):
    if isinstance(s, ir.Assign):
      stmts[idx] = ir.Assign(s.var, _subst_var_expr(s.value, target_uid, replacement))
    elif isinstance(s, ir.Store):
      stmts[idx] = ir.Store(
        s.buf,
        _subst_var_expr(s.index, target_uid, replacement),
        _subst_var_expr(s.value, target_uid, replacement),
        s.atomic,
      )
    elif isinstance(s, ir.Check):
      stmts[idx] = ir.Check(
        _subst_var_expr(s.cond, target_uid, replacement),
        s.err,
        tuple(_subst_var_expr(a, target_uid, replacement) for a in s.args),
      )
    elif isinstance(s, ir.If):
      s.cond = _subst_var_expr(s.cond, target_uid, replacement)
      _subst_var_stmts(s.then, target_uid, replacement)
      _subst_var_stmts(s.orelse, target_uid, replacement)
    elif isinstance(s, ir.ForRange):
      s.start = _subst_var_expr(s.start, target_uid, replacement)
      s.stop = _subst_var_expr(s.stop, target_uid, replacement)
      s.step = _subst_var_expr(s.step, target_uid, replacement)
      _subst_var_stmts(s.body, target_uid, replacement)
    elif isinstance(s, ir.While):
      _subst_var_stmts(s.body, target_uid, replacement)
    elif isinstance(s, ir.IndexMap):
      _subst_var_stmts(s.body, target_uid, replacement)
      if s.warp_reduce is not None:
        for stg in s.warp_reduce.stages:
          _subst_var_stmts(stg.before, target_uid, replacement)
          _subst_var_stmts(stg.after, target_uid, replacement)
        if s.warp_reduce.epilogue is not None:
          _subst_var_stmts(s.warp_reduce.epilogue.body, target_uid, replacement)
    elif isinstance(s, ir.IndexReduce):
      _subst_var_stmts(s.pre, target_uid, replacement)
      if s.where is not None:
        s.where = _subst_var_expr(s.where, target_uid, replacement)
      _subst_var_stmts(s.body, target_uid, replacement)
      for f in s.folds:
        f.value = _subst_var_expr(f.value, target_uid, replacement)
        if f.init is not None:
          f.init = _subst_var_expr(f.init, target_uid, replacement)
        _subst_var_stmts(f.combine, target_uid, replacement)
        f.combined = _subst_var_expr(f.combined, target_uid, replacement)
        for cy in f.carries:
          cy.value = _subst_var_expr(cy.value, target_uid, replacement)
          if cy.init is not None:
            cy.init = _subst_var_expr(cy.init, target_uid, replacement)
          cy.combined = _subst_var_expr(cy.combined, target_uid, replacement)
    elif isinstance(s, ir.IndexScan):
      _subst_var_stmts(s.body, target_uid, replacement)
      _subst_var_stmts(s.emit, target_uid, replacement)
      f = s.fold
      f.value = _subst_var_expr(f.value, target_uid, replacement)
      if f.init is not None:
        f.init = _subst_var_expr(f.init, target_uid, replacement)
      _subst_var_stmts(f.combine, target_uid, replacement)
      f.combined = _subst_var_expr(f.combined, target_uid, replacement)
      for cy in f.carries:
        cy.value = _subst_var_expr(cy.value, target_uid, replacement)
        if cy.init is not None:
          cy.init = _subst_var_expr(cy.init, target_uid, replacement)
        cy.combined = _subst_var_expr(cy.combined, target_uid, replacement)
    elif isinstance(s, ir.IndexScatter):
      _subst_var_stmts(s.body, target_uid, replacement)
      if s.where is not None:
        s.where = _subst_var_expr(s.where, target_uid, replacement)
      s.target = _subst_var_expr(s.target, target_uid, replacement)
      for u in s.updates:
        u.value = _subst_var_expr(u.value, target_uid, replacement)
        if u.fold is not None:
          f = u.fold
          f.value = _subst_var_expr(f.value, target_uid, replacement)
          if f.init is not None:
            f.init = _subst_var_expr(f.init, target_uid, replacement)
          _subst_var_stmts(f.combine, target_uid, replacement)
          f.combined = _subst_var_expr(f.combined, target_uid, replacement)
          for cy in f.carries:
            cy.value = _subst_var_expr(cy.value, target_uid, replacement)
            if cy.init is not None:
              cy.init = _subst_var_expr(cy.init, target_uid, replacement)
            cy.combined = _subst_var_expr(cy.combined, target_uid, replacement)
    elif isinstance(s, ir.IndexFilter):
      _subst_var_stmts(s.body, target_uid, replacement)
      s.keep = _subst_var_expr(s.keep, target_uid, replacement)


def _stmts_use_uid(stmts: list, uid: int) -> bool:
  for s in ir.walk_stmts(stmts):
    for e in ir.stmt_exprs(s):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Var) and x.uid == uid:
          return True
  return False


def _expr_uses_uid(expr: ir.Expr, uid: int) -> bool:
  return any(isinstance(x, ir.Var) and x.uid == uid for x in ir.walk_expr(expr))


def promote_gpu_loop_scalars(fn: ir.Function) -> bool:
  """Promote loop-carried scalars updated by associative GPU ``IndexReduce``s
  inside top-level ``ForRange`` loops into 1-element device-resident buffers.

  When a loop body runs parallel GPU kernels and updates a loop-carried scalar
  (such as bias ``b = b - lr * np.sum(diff)`` in iterative gradient descent or
  any user-defined scalar fold carry) without reading that scalar on the host
  inside the loop, promoting the scalar to a 1-element device buffer lets
  :func:`plan_scalar_results` lower the reduction finalization and scalar update
  into a 1-thread GPU kernel—eliminating per-iteration host syncs so the entire
  loop captures as a single CUDA Graph."""
  changed = False
  definitions = Counter()
  for s in ir.walk_stmts(fn.body):
    definitions.update(v.uid for v in ir.stmt_defs(s))

  outer_defined: dict[int, ir.Var] = {
    p.uid: p
    for p in fn.params
    if isinstance(p, ir.Var) and not isinstance(p.type, BufType) and p.type.name in _PROMOTABLE_SCALARS
  }
  new_body: list = []
  for body_idx, stmt in enumerate(fn.body):
    if (
      isinstance(stmt, ir.Assign)
      and not isinstance(stmt.var.type, BufType)
      and stmt.var.type.name in _PROMOTABLE_SCALARS
    ):
      outer_defined[stmt.var.uid] = stmt.var
      new_body.append(stmt)
      continue
    if not isinstance(stmt, ir.ForRange):
      new_body.append(stmt)
      continue
    loop = stmt
    if any(isinstance(x, (ir.Break, ir.Continue)) for x in ir.walk_stmts(loop.body)):
      new_body.append(loop)
      continue

    # Collect top-level finalizable reductions inside this loop
    reduce_outs: dict[int, tuple[int, ir.IndexReduce]] = {}
    for li, ls in enumerate(loop.body):
      if isinstance(ls, ir.IndexReduce) and _is_finalizable_reduce(ls, definitions):
        for f in ls.folds:
          reduce_outs[f.result.uid] = (li, ls)
          for cy in f.carries:
            reduce_outs[cy.result.uid] = (li, ls)
    if not reduce_outs:
      new_body.append(loop)
      continue

    # Count definitions and consumers inside the loop and across the rest of the function
    loop_defs = Counter()
    loop_consumers: dict[int, set[int]] = defaultdict(set)
    for ls in ir.walk_stmts(loop.body):
      loop_defs.update(v.uid for v in ir.stmt_defs(ls))
      for e in ir.stmt_exprs(ls):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var):
            loop_consumers[x.uid].add(id(ls))

    outside_uses: set[int] = set()
    for after_s in ir.walk_stmts(fn.body[body_idx + 1 :]):
      for e in ir.stmt_exprs(after_s):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var):
            outside_uses.add(x.uid)
    for r in fn.results:
      rexprs = (r.buf, r.offset, *r.shape, *r.strides) if isinstance(r, ir.ArrayResult) else (r,)
      for e in rexprs:
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var):
            outside_uses.add(x.uid)

    # Pure top-level scalar assignments inside loop.body
    pure_assigns: dict[int, tuple[int, ir.Assign]] = {}
    for li, ls in enumerate(loop.body):
      if (
        isinstance(ls, ir.Assign)
        and not isinstance(ls.var.type, BufType)
        and _is_pure_scalar_expr(ls.value)
        and loop_defs[ls.var.uid] == 1
        and ls.var.uid not in outer_defined
      ):
        pure_assigns[ls.var.uid] = (li, ls)

    # Identify candidate loop-carried scalars
    promoted: list[tuple[ir.Var, int, set[int]]] = []
    claimed_stmts: set[int] = set()
    for li, ls in enumerate(loop.body):
      if not (isinstance(ls, ir.Assign) and ls.var.uid in outer_defined):
        continue
      v = ls.var
      if v.uid == loop.var.uid or loop_defs[v.uid] != 1 or not _is_pure_scalar_expr(ls.value):
        continue
      # Trace scalar dependency chain backwards from ls.value
      chain_idxs: set[int] = {li}
      chain_stmt_ids: set[int] = {id(ls)}
      chain_vars: set[int] = set()
      used_red_uids: set[int] = set()
      work = [ls.value]
      ok = True
      while work and ok:
        expr = work.pop()
        if not _is_pure_scalar_expr(expr):
          ok = False
          break
        for x in ir.walk_expr(expr):
          if not isinstance(x, ir.Var):
            continue
          uid = x.uid
          if uid == v.uid:
            continue
          if uid in reduce_outs:
            r_idx, r_stmt = reduce_outs[uid]
            if r_idx >= li:
              ok = False
              break
            used_red_uids.add(uid)
            for f in r_stmt.folds:
              used_red_uids.add(f.result.uid)
              for cy in f.carries:
                used_red_uids.add(cy.result.uid)
          elif uid in pure_assigns:
            a_idx, a_stmt = pure_assigns[uid]
            if a_idx >= li:
              ok = False
              break
            if uid not in chain_vars:
              chain_vars.add(uid)
              chain_idxs.add(a_idx)
              chain_stmt_ids.add(id(a_stmt))
              work.append(a_stmt.value)
          elif loop_defs[uid] > 0:
            ok = False
            break
      if not ok or not used_red_uids:
        continue
      # Ensure no intermediate chain var or reduction output escapes this chain
      if any(uid in outside_uses or not (loop_consumers[uid] <= chain_stmt_ids) for uid in chain_vars | used_red_uids):
        continue
      if chain_stmt_ids & claimed_stmts:
        continue
      # Check every use of v in loop.body: must be either in chain_idxs or inside a parallel GPU op before li
      v_ok = True
      for ti, ts in enumerate(loop.body):
        if ti in chain_idxs:
          continue
        if not _stmts_use_uid([ts], v.uid):
          continue
        if ti > li:
          v_ok = False
          break
        if not (
          isinstance(ts, (ir.IndexMap, ir.IndexReduce, ir.IndexScan, ir.IndexScatter, ir.IndexFilter))
          and ts.parallel
          and getattr(ts, "shared_tile", None) is None
          and getattr(ts, "monoidal_tile", None) is None
          and getattr(ts, "column_reduce", None) is None
        ):
          v_ok = False
          break
        op_dims = ts.shape if hasattr(ts, "shape") else (ts.n,)
        if any(_expr_uses_uid(d, v.uid) for d in op_dims):
          v_ok = False
          break
        if isinstance(ts, ir.IndexScatter) and _expr_uses_uid(ts.dest_size, v.uid):
          v_ok = False
          break
        # For WarpRowReducePlan, verify v is not used in k_dim
        wr = getattr(ts, "warp_reduce", None)
        if wr is not None and _expr_uses_uid(wr.k_dim, v.uid):
          v_ok = False
          break
      if not v_ok:
        continue
      claimed_stmts |= chain_stmt_ids
      promoted.append((v, li, chain_idxs))

    if not promoted:
      new_body.append(loop)
      continue

    pre_stmts: list = []
    post_stmts: list = []
    for v, upd_idx, chain_idxs in promoted:
      v_buf = ir.Var(f"{v.name}_dev", BufType(v.type))
      fn.scope.owned.append(v_buf)
      pre_stmts.append(ir.Alloc(v_buf, ONE, zero=False))
      pre_stmts.append(ir.Store(v_buf, ZERO, v))
      load_v = ir.Load(v_buf, ZERO)
      for ti, ts in enumerate(loop.body):
        if ti == upd_idx:
          assert isinstance(ts, ir.Assign)
          loop.body[ti] = ir.Store(v_buf, ZERO, _subst_var_expr(ts.value, v.uid, load_v))
        elif ti in chain_idxs or ti < upd_idx:
          _subst_var_stmts([ts], v.uid, load_v)
          # Note: top-level Assign in chain_idxs needs in-place replacement in loop.body
          if isinstance(ts, ir.Assign):
            loop.body[ti] = ir.Assign(ts.var, _subst_var_expr(ts.value, v.uid, load_v))
      if v.uid in outside_uses:
        post_stmts.append(ir.Assign(v, ir.Load(v_buf, ZERO)))
      post_stmts.append(ir.Release(v_buf))
      changed = True

    new_body.extend(pre_stmts)
    new_body.append(loop)
    new_body.extend(post_stmts)

  if changed:
    fn.body[:] = new_body
  return changed


def _is_scalar_or_singleton_load(expr: ir.Expr, outputs: set[int]) -> bool:
  for x in ir.walk_expr(expr):
    if isinstance(x, ir.Load):
      if not (
        isinstance(x.buf, ir.Var) and x.buf.uid in outputs and isinstance(x.index, ir.Const) and x.index.value == 0
      ):
        return False
    elif isinstance(x, (ir.Const, ir.Var, ir.Cast, ir.Prim)):
      if isinstance(x.type, BufType):
        continue
    else:
      return False
  return True


def _block_writes_buf(stmts: list, buf_uid: int) -> bool:
  for s in ir.walk_stmts(stmts):
    if isinstance(s, ir.Store) and s.buf.uid == buf_uid:
      return True
    if isinstance(s, ir.IndexScatter) and any(u.buf.uid == buf_uid for u in s.updates):
      return True
  return False


def plan_scalar_results(fn):
  """Find device-backed scalar expressions that feed a singleton array store."""
  outputs = {
    r.buf.uid for r in fn.results if isinstance(r, ir.ArrayResult) and not r.shape and isinstance(r.buf, ir.Var)
  }
  # The scalar adjoint of a tensor operation or promoted loop scalar may live in
  # an internal singleton rather than a function result. Its producer and consumers
  # share device storage.
  outputs.update(
    s.var.uid
    for s in ir.walk_stmts(fn.body)
    if isinstance(s, ir.Alloc) and isinstance(s.count, ir.Const) and s.count.value == 1
  )
  if not outputs:
    return {}
  definitions = Counter()
  consumers = defaultdict(set)

  def record_uses(expressions, consumer):
    for e in expressions:
      for v in ir.walk_expr(e):
        if isinstance(v, ir.Var):
          consumers[v.uid].add(id(consumer))

  for s in ir.walk_stmts(fn.body):
    definitions.update(v.uid for v in ir.stmt_defs(s))
    record_uses(ir.stmt_exprs(s), s)
  for r in fn.results:
    record_uses((r.buf, r.offset, *r.shape, *r.strides) if isinstance(r, ir.ArrayResult) else (r,), r)

  locations = {}

  def _plan_block(block: list) -> None:
    sources: dict[int, tuple[int, ir.Stmt]] = {}
    for b_idx, s in enumerate(block):
      if isinstance(s, ir.ForRange):
        _plan_block(s.body)
        continue
      if isinstance(s, ir.Assign) and not isinstance(s.var.type, BufType):
        if _is_scalar_or_singleton_load(s.value, outputs):
          sources[s.var.uid] = (b_idx, s)
      elif isinstance(s, ir.IndexReduce) and _is_finalizable_reduce(s, definitions):
        for f in s.folds:
          sources[f.result.uid] = (b_idx, s)
          for cy in f.carries:
            sources[cy.result.uid] = (b_idx, s)
      elif (
        isinstance(s, ir.Store)
        and not s.atomic
        and s.buf.uid in outputs
        and isinstance(s.index, ir.Const)
        and s.index.value == 0
      ):
        producers: dict[int, ir.Stmt] = {}
        min_prod_idx = b_idx
        loaded_bufs: set[int] = set()
        work = [s.value]
        has_fold = False
        while work:
          value = work.pop()
          if not _is_scalar_or_singleton_load(value, outputs):
            break
          for node in ir.walk_expr(value):
            if isinstance(node, ir.Load) and isinstance(node.buf, ir.Var):
              loaded_bufs.add(node.buf.uid)
          refs = [v.uid for v in ir.walk_expr(value) if isinstance(v, ir.Var) and not isinstance(v.type, BufType)]
          if any(definitions[uid] > 1 for uid in refs):
            break
          for uid in refs:
            if uid not in producers and uid in sources:
              p_idx, source = sources[uid]
              producers[uid] = source
              if p_idx < min_prod_idx:
                min_prod_idx = p_idx
              if isinstance(source, ir.Assign):
                work.append(source.value)
              else:
                for f in source.folds:
                  producers[f.result.uid] = source
                  for cy in f.carries:
                    producers[cy.result.uid] = source
                has_fold = True
        else:
          selected = {id(s), *(id(p) for p in producers.values())}
          readers = {id(s), *(id(p) for p in producers.values() if isinstance(p, ir.Assign))}
          loads_safe = all(not _block_writes_buf(block[min_prod_idx + 1 : b_idx], buid) for buid in loaded_bufs)
          if (
            has_fold
            and loads_safe
            and all(consumers[uid] <= readers for uid in producers)
            and selected.isdisjoint(locations)
          ):
            final = Finalization()
            locations.update(dict.fromkeys(selected, final))
            continue
        if any(isinstance(node, ir.Load) for node in ir.walk_expr(s.value)) and all(
          isinstance(node, (ir.Const, ir.Var, ir.Load, ir.Cast, ir.Prim)) for node in ir.walk_expr(s.value)
        ):
          locations[id(s)] = Finalization()

  _plan_block(fn.body)
  return locations
