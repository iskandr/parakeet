"""Linearize a causal scalar recurrence over the same hyperplanes as its primal."""

from dataclasses import replace

from ..errors import UnsupportedError
from ..syntax import ir
from .derivatives import pushforward


def linearize(el, wf, ctx):
  fields = [i for i, r in enumerate(wf.results) if r.type.kind == "f"]
  if not fields:
    return wf
  if wf.track_max:
    raise el.error(UnsupportedError, "differentiating a wavefront with tracked maximum is unsupported")
  local = {}

  def pair(var):
    d = local.get(var.uid)
    if d is None:
      d = local[var.uid] = ir.Var("d_" + var.name, var.type)
    return d

  def tangent(x):
    def lookup(v):
      return local[v.uid] if v.uid in local else ctx.tangent_var(el, v)

    dx = pushforward(el, x, lookup, lambda ld: ctx.tangent_load(el, ld))
    return dx if dx is not None else ir.Const(0.0, x.type)

  def extend(values, deriv):
    return (*values, *(deriv(values[i]) for i in fields))

  def step(block, out):
    with el.in_block(out, wf.scope, loop=True):
      for stmt in block:
        if isinstance(stmt, ir.Assign) and stmt.var.type.kind == "f":
          # Compute d(rhs) while both the primal and tangent still hold the old
          # value. Branches may assign the same target more than once.
          d = el.copy_scalar(tangent(stmt.value), "d_next")
          out.extend((stmt, ir.Assign(pair(stmt.var), d)))
        elif isinstance(stmt, ir.If):
          yes, no = [], []
          step(stmt.then, yes)
          step(stmt.orelse, no)
          out.append(ir.If(stmt.cond, yes, no))
        elif isinstance(stmt, (ir.Assign, ir.Check, ir.Comment, ir.ReleaseScope)):
          out.append(stmt)
        else:
          raise el.error(
            UnsupportedError, f"wavefront differentiation requires a scalar step, got {type(stmt).__name__}"
          )

  with ctx.computing(el):
    boundaries = tuple(extend(v, tangent) for v in wf.boundaries)
    initial = extend(wf.initial, tangent)
    predecessors = tuple(extend(v, pair) for v in wf.predecessors)
    body = []
    step(wf.body, body)
    with el.in_block(body, wf.scope, loop=True):
      values = extend(wf.next_vals, tangent)
    results = extend(wf.results, pair)
  for i in fields:
    ctx.scalar_t[wf.results[i].uid] = pair(wf.results[i])
  return replace(
    wf, boundaries=boundaries, initial=initial, predecessors=predecessors, body=body, next_vals=values, results=results
  )


def record(el, wf):
  """Register the final state and the external operands used by a pure recurrence."""
  from ..ndtypes import BufType
  from ..syntax.clone import defined
  from .ad_loops import _register_output_tree
  from .autodiff import Node

  tape = el.tape
  local = set(defined(wf.body)) | {v.uid for group in wf.predecessors for v in group}
  expressions = [e for s in ir.walk_stmts(wf.body) for e in ir.stmt_exprs(s)]
  external = {
    v.uid: v
    for e in (*expressions, *wf.next_vals)
    for v in ir.walk_expr(e)
    if isinstance(v, ir.Var) and v.uid not in local
  }
  roots = {uid: r for uid, v in external.items() if isinstance(v.type, BufType) and (r := tape.find_root(uid))}
  scalars = {uid: v for uid, v in external.items() if not isinstance(v.type, BufType) and tape.is_active(el, v)}
  if not roots and not scalars and not tape.is_active(el, wf.initial):
    return
  tape.first_order(el, "a checkpointed wavefront pullback")
  node = Node("wavefront", (*wf.initial, *scalars.values(), *(r.arr for r in roots.values())))
  tape.record(el, node)
  holders, _, _ = _register_output_tree(el, tape, node, wf.results)
  node.info = wf, holders, roots, scalars


def reverse(tape, el, node, unused_seed):
  from ..ndtypes import Bool
  from ..syntax import ops
  from ..syntax.clone import Cloner
  from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, idiv, imax, imin, imod, imul, isub
  from .ad_loops import _isqrt_ir
  from .lowering import row_major_index
  from .scalar_pullback import pullback

  wf, holders, roots, scalars = node.info
  seeds = [h.total(el) if h is not None else None for h in holders]
  if all(g is None for g in seeds):
    return
  tape.stale(el, node)
  shape, h = wf.shape, wf.normal
  pivot = min((i for i, n in enumerate(h) if n), key=lambda i: abs(h[i]))
  axes = tuple(i for i in range(len(shape)) if i != pivot)
  tail = tuple(shape[i] for i in axes)
  width = el.tmp(ops.iprod(tail), "plane_width")
  lo = end = corner = ZERO
  nonempty = ir.Const(True, Bool)
  for n, w in zip(shape, h, strict=True):
    nonempty = ops.land(nonempty, cmp("gt", n, ZERO))
    term = imul(ir.Const(w, I), isub(n, ONE))
    corner = iadd(corner, term)
    if w < 0:
      lo = iadd(lo, term)
    else:
      end = iadd(end, term)
  lo = el.tmp(lo, "first_plane")
  count = el.tmp(ops.select(nonempty, iadd(isub(end, lo), ONE), ZERO), "plane_count")
  corner = el.tmp(isub(corner, lo), "corner_plane")
  lags = tuple(sum(n * d for n, d in zip(h, delta, strict=True)) for delta in wf.offsets)
  depth = el.tmp(imin(ir.Const(1 + max(lags), I), imax(ONE, count)), "ring_depth")
  stride = _isqrt_ir(el, count)
  blocks = el.tmp(idiv(iadd(count, isub(stride, ONE)), stride), "checkpoint_count")
  ring_size = el.tmp(imul(width, depth), "ring_size")

  def buffers(size, label, zero=False):
    return [el.alloc_array(v.type, (size,), label=label, zero=zero).buf for v in wf.results]

  rings = buffers(ring_size, "wf_state", True)
  checkpoints = buffers(imul(blocks, ring_size), "wf_checkpoint")
  window = buffers(imul(iadd(depth, stride), width), "wf_replay")
  adjoints = buffers(ring_size, "wf_adjoint", True)
  boundary_adj = [
    el.alloc_array(v.type, (ONE,), zero=True, label="boundary_adj").buf if tape.is_active(el, v) else None
    for v in wf.initial
  ]
  scalar_adj = {uid: el.alloc_array(v.type, (ONE,), zero=True, label="capture_adj").buf for uid, v in scalars.items()}
  targets = {}
  for uid, root in roots.items():
    if tape.dry and root.tape is not tape:
      root.needs_buffer = True
      tape.touched.add(root)
    else:
      targets[uid] = root.target(el)

  def when(condition, emit):
    block = []
    with el.in_block(block):
      emit()
    el.emit(ir.If(condition, block, []))

  def grid(plane, fn):
    def cells(indices):
      lane = el.tmp(row_major_index(indices, tail), "lane")
      s = iadd(plane, lo)
      for axis, coord in zip(axes, indices, strict=True):
        s = isub(s, imul(ir.Const(h[axis], I), coord))
      c = el.tmp(idiv(s, ir.Const(h[pivot], I)), "coord")
      valid = ops.land(cmp("ge", c, ZERO), cmp("lt", c, shape[pivot]))
      if abs(h[pivot]) != 1:
        valid = ops.land(valid, cmp("eq", s, imul(c, ir.Const(h[pivot], I))))
      coords = (*indices[:pivot], c, *indices[pivot:])
      when(valid, lambda: fn(coords, lane))

    el.index_map(tail, cells)

  def address(slot, lane):
    return iadd(imul(slot, width), lane)

  def cell(plane, coords, lane, storage, slot, read_slot, backwards):
    env = {v.uid: p for v, p in zip(wf.coords, coords, strict=True)}
    routes = {}
    for delta, lag, fields in zip(wf.offsets, lags, wf.predecessors, strict=True):
      inside = ir.Const(True, Bool)
      for d, c, n in zip(delta, coords, shape, strict=True):
        if d > 0:
          inside = ops.land(inside, cmp("ge", c, ir.Const(d, I)))
        if d < 0:
          inside = ops.land(inside, cmp("lt", c, iadd(n, ir.Const(d, I))))
      inside = el.tmp(inside, "inside")
      offset = row_major_index(tuple(ir.Const(delta[i], I) for i in axes), tail)
      dst = isub(lane, offset)
      at = address(read_slot(lag), dst)
      for j, v in enumerate(fields):
        pred = el.tmp(ops.select(inside, ir.Load(storage[j], at), wf.initial[j]), "predecessor")
        env[v.uid] = pred
        if backwards and isinstance(pred, ir.Var):
          routes[pred.uid] = j, lag, dst, inside
    if not backwards:
      clone = Cloner(env)
      el.block.extend(clone.block(wf.body))
      for buf, e in zip(storage, wf.next_vals, strict=True):
        el.emit(ir.Store(buf, address(slot, lane), clone.expr(e)))
      return

    go = []
    at = address(imod(plane, depth), lane)
    terminal = ops.land(cmp("eq", plane, corner), cmp("eq", lane, isub(width, ONE)))
    for v, buf, seed in zip(wf.results, adjoints, seeds, strict=True):
      if v.type.kind != "f":
        go.append(None)
        continue
      value = ir.Load(buf, at)
      zero = ir.Const(0, v.type)
      if seed is not None:
        value = ops.prim("add", (value, ops.select(terminal, cast(seed, v.type), zero)), v.type)
      # Read before clearing the reused slot.
      go.append(el.copy_scalar(value, "wave_cotangent"))
      el.emit(ir.Store(buf, at, zero))

    def on_scalar(v, g):
      if v.uid in routes:
        field, lag, dst, inside = routes[v.uid]
        dest = address(imod(isub(plane, ir.Const(lag, I)), depth), dst)
        yes = [ir.Store(adjoints[field], dest, g, atomic="add")]
        b = boundary_adj[field]
        el.emit(ir.If(inside, yes, [] if b is None else [ir.Store(b, ZERO, g, atomic="add")]))
      elif v.uid in scalar_adj:
        el.emit(ir.Store(scalar_adj[v.uid], ZERO, g, atomic="add"))

    def on_load(load, g):
      if load.buf.uid in targets:
        root, target = roots[load.buf.uid], targets[load.buf.uid]
        pos = iadd(target.offset, isub(load.index, root.arr.offset))
        el.emit(ir.Store(target.buf, pos, g, atomic="add"))

    # Outside the corner's dependency cone the state cannot contribute, even
    # if a local derivative there is singular. Skip its replay and scatters.
    active = ir.Const(False, Bool)
    for seed in go:
      if seed is not None:
        active = ops.lor(active, cmp("ne", seed, ir.Const(0, seed.type)))
    when(active, lambda: pullback(el, wf.body, wf.next_vals, go, env, on_scalar, on_load))

  def save(plane):
    chunk = idiv(plane, stride)

    def copy(i):
      at = iadd(imul(chunk, ring_size), i[0])
      for ck, ring in zip(checkpoints, rings, strict=True):
        el.emit(ir.Store(ck, at, ir.Load(ring, i[0])))

    when(cmp("eq", imod(plane, stride), ZERO), lambda: el.index_map((ring_size,), copy))
    slot = imod(plane, depth)
    grid(
      plane,
      lambda coords, lane: cell(
        plane, coords, lane, rings, slot, lambda lag: imod(isub(plane, ir.Const(lag, I)), depth), False
      ),
    )

  el.for_range(ZERO, count, save, name="wf_checkpoint_plane")

  def reverse_chunk(rev):
    chunk = el.tmp(isub(isub(blocks, ONE), rev), "chunk")
    start = el.tmp(imul(chunk, stride), "chunk_start")
    n = el.tmp(imin(stride, isub(count, start)), "chunk_length")

    def restore(i):
      # Convert the circular checkpoint to chronological slots preceding the block.
      slot = idiv(i[0], imax(width, ONE))
      lane = imod(i[0], imax(width, ONE))
      src = iadd(imul(chunk, ring_size), address(imod(iadd(start, slot), depth), lane))
      for w, ck in zip(window, checkpoints, strict=True):
        el.emit(ir.Store(w, i[0], ir.Load(ck, src)))

    el.index_map((ring_size,), restore)

    def visit(t, back):
      plane = el.tmp(iadd(start, t), "plane")
      slot = el.tmp(iadd(depth, t), "replay_slot")
      grid(
        plane,
        lambda coords, lane: cell(plane, coords, lane, window, slot, lambda lag: isub(slot, ir.Const(lag, I)), back),
      )

    el.for_range(ZERO, n, lambda t: visit(t, False), name="wf_recompute")
    el.for_range(ZERO, n, lambda r: visit(isub(isub(n, ONE), r), True), name="wf_reverse")

  el.for_range(ZERO, blocks, reverse_chunk, name="wf_reverse_chunk")
  for value, buf, seed in zip(wf.initial, boundary_adj, seeds, strict=True):
    if buf is not None:
      grad = ir.Load(buf, ZERO)
      if seed is not None:
        grad = ops.select(nonempty, grad, cast(seed, value.type))
      tape.add(el, value, grad)
  for uid, buf in scalar_adj.items():
    tape.add(el, scalars[uid], ir.Load(buf, ZERO))
