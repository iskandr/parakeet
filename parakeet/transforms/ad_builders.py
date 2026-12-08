"""Shared AD building blocks: pytree flattening and reusable attention-backward IR helpers."""

from __future__ import annotations

from typing import Any

from ..ndtypes import ScalarType
from ..ragged import RaggedArray
from ..syntax import ops
from ..syntax.ir import Assign, Const, Expr, ForRange, Load, Scope, Stmt, Store, Var
from ..syntax.ops import ONE, ZERO, I, iadd, imul
from ..syntax.records import record_type
from ..syntax.values import ArrayVal
from .derivatives import is_float

# ---------------------------------------------------------------------------
# 1. Shared pytree / Record / RaggedArray leaf helpers
# ---------------------------------------------------------------------------


def flatten_tree(v) -> tuple[list[Any], Any]:
  """Flatten a nested value (tuples, records, ``RaggedArray``) into ``(leaves, spec)``."""
  if isinstance(v, RaggedArray):
    v_leaves, v_spec = flatten_tree(v.values)
    o_leaves, o_spec = flatten_tree(v.offsets)
    return v_leaves + o_leaves, ("ragged", len(v_leaves), v_spec, o_spec)
  if record := record_type(v):
    leaves, spec = flatten_tree(record.values(v))
    return leaves, ("rec", record, spec)
  if isinstance(v, tuple):
    all_leaves: list[Any] = []
    sub_specs = []
    counts = []
    for x in v:
      ls, sp = flatten_tree(x)
      all_leaves.extend(ls)
      sub_specs.append(sp)
      counts.append(len(ls))
    return all_leaves, ("tuple", tuple(counts), tuple(sub_specs))
  return [v], ("leaf",)


def unflatten_tree(leaves: list[Any], spec: Any):
  """Reconstruct a nested value from ``(leaves, spec)``."""
  tag = spec[0]
  if tag == "leaf":
    return leaves[0]
  if tag == "tuple":
    _, counts, sub_specs = spec
    out = []
    pos = 0
    for c, sp in zip(counts, sub_specs):
      out.append(unflatten_tree(leaves[pos : pos + c], sp))
      pos += c
    return tuple(out)
  if tag == "rec":
    _, record, sub_spec = spec
    return record.build(unflatten_tree(leaves, sub_spec))
  if tag == "ragged":
    _, n_val, v_spec, o_spec = spec
    return RaggedArray(unflatten_tree(leaves[:n_val], v_spec), unflatten_tree(leaves[n_val:], o_spec))
  raise AssertionError(f"unknown tree spec {tag!r}")


def is_float_leaf(v) -> bool:
  """Return ``True`` when leaf ``v`` is a floating-point scalar ``Expr`` or ``ArrayVal``."""
  if isinstance(v, Expr):
    return is_float(v)
  if isinstance(v, ArrayVal):
    return v.elt.kind == "f"
  return False


def zero_like_leaf(el, v):
  """Allocate a zero cotangent/tangent matching floating-point leaf ``v``, passing discrete leaves through."""
  if isinstance(v, Expr):
    if is_float(v):
      return Const(0.0, v.type.strong)
    return v
  if isinstance(v, ArrayVal):
    if v.elt.kind == "f":
      return el.alloc_array(v.elt, v.shape, zero=True, label="zero")
    return v
  return v


def zero_like_tree(el, v):
  """Map :func:`zero_like_leaf` over every leaf of a nested value tree."""
  leaves, spec = flatten_tree(v)
  return unflatten_tree([zero_like_leaf(el, x) for x in leaves], spec)


# ---------------------------------------------------------------------------
# 2. Shared FlashAttention / Attention backward IR building blocks
# ---------------------------------------------------------------------------


def emit_row_dot(el, a: ArrayVal, b: ArrayVal) -> ArrayVal:
  """Compute ``D = sum(a * b, axis=-1)`` as a concrete array via ``IndexReduce``."""
  from ..lib.numpy_lib import UF
  from ..lib.numpy_lib import _reduce_prim as reduce_plain

  return el.as_concrete(
    reduce_plain(el, "add", el.apply_ufunc(UF["mul"], [a, b]), Const(a.rank - 1, I), Const(0, a.elt), "sum", False)
  )


def emit_dot_loop(el, dim: Expr, load_a, load_b, elt: ScalarType, name: str = "dot") -> Var:
  """Emit ``acc = sum_{k=0..dim-1} load_a(k) * load_b(k)`` into the active block."""
  acc = Var(name, elt)
  el.mutables.add(acc.uid)
  el.emit(Assign(acc, Const(0.0, elt)))
  k = Var(f"{name}_k", I)
  el.nonneg.add(k.uid)
  sc = el.new_scope("loop")
  body: list[Stmt] = []
  with el.in_block(body, sc, loop=True):
    el.emit(Assign(acc, ops.prim("add", (acc, ops.prim("mul", (load_a(k), load_b(k)), elt)), elt)))
  el.emit(ForRange(k, ZERO, dim, ONE, body, sc))
  return acc


def emit_axpy_loop(el, dim: Expr, dest: ArrayVal, coord_fn, coeff: Expr, load_x, elt: ScalarType, name: str = "k"):
  """Emit ``for k in 0..dim: dest[coord_fn(k)] += coeff * load_x(k)`` into the active block."""
  k = Var(name, I)
  el.nonneg.add(k.uid)
  sc = el.new_scope("loop")
  body: list[Stmt] = []
  with el.in_block(body, sc, loop=True):
    pos = el.index_expr(dest, coord_fn(k))
    el.emit(Store(dest.buf, pos, ops.prim("add", (Load(dest.buf, pos), ops.prim("mul", (coeff, load_x(k)), elt)), elt)))
  el.emit(ForRange(k, ZERO, dim, ONE, body, sc))


def emit_flash_dq_pair(
  el,
  q3: ArrayVal,
  k3: ArrayVal,
  v3: ArrayVal,
  g: ArrayVal,
  dq: ArrayVal,
  q_prefix: tuple[Expr, ...],
  kv_prefix: tuple[Expr, ...],
  lse_i: Expr,
  d_i: Expr,
  sc: Expr,
  k_dim: Expr,
  d_dim: Expr,
  elt: ScalarType,
) -> None:
  """Inner FlashAttention ``dQ`` recomputation step for a single ``(q_row, kv_row)`` pair."""
  dot = emit_dot_loop(
    el, k_dim, lambda c: el.elem(q3, (*q_prefix, c)), lambda c: el.elem(k3, (*kv_prefix, c)), elt, "dot"
  )
  p_ij = el.tmp(ops.prim("exp", (ops.prim("sub", (ops.prim("mul", (dot, sc), elt), lse_i), elt),), elt), "p")
  dp = emit_dot_loop(el, d_dim, lambda d: el.elem(g, (*q_prefix, d)), lambda d: el.elem(v3, (*kv_prefix, d)), elt, "dp")
  ds = el.tmp(ops.prim("mul", (ops.prim("mul", (p_ij, ops.prim("sub", (dp, d_i), elt)), elt), sc), elt), "ds")
  emit_axpy_loop(el, k_dim, dq, lambda c: (*q_prefix, c), ds, lambda c: el.elem(k3, (*kv_prefix, c)), elt, "c2")


def emit_flash_dkv_pair(
  el,
  q3: ArrayVal,
  k3: ArrayVal,
  v3: ArrayVal,
  g: ArrayVal,
  lse: ArrayVal,
  d_vec: ArrayVal,
  dk: ArrayVal | None,
  dv: ArrayVal | None,
  q_prefix: tuple[Expr, ...],
  kv_prefix: tuple[Expr, ...],
  sc: Expr,
  k_dim: Expr,
  d_dim: Expr,
  elt: ScalarType,
) -> None:
  """Inner FlashAttention ``dK`` & ``dV`` recomputation step for a single ``(q_row, kv_row)`` pair."""
  dot = emit_dot_loop(
    el, k_dim, lambda c: el.elem(q3, (*q_prefix, c)), lambda c: el.elem(k3, (*kv_prefix, c)), elt, "dot"
  )
  lse_i = el.elem(lse, q_prefix)
  p_ij = el.tmp(ops.prim("exp", (ops.prim("sub", (ops.prim("mul", (dot, sc), elt), lse_i), elt),), elt), "p")
  if dv is not None:
    emit_axpy_loop(el, d_dim, dv, lambda d: (*kv_prefix, d), p_ij, lambda d: el.elem(g, (*q_prefix, d)), elt, "d")
  if dk is not None:
    dp = emit_dot_loop(
      el, d_dim, lambda d: el.elem(g, (*q_prefix, d)), lambda d: el.elem(v3, (*kv_prefix, d)), elt, "dp"
    )
    d_i = el.elem(d_vec, q_prefix)
    ds = el.tmp(ops.prim("mul", (ops.prim("mul", (p_ij, ops.prim("sub", (dp, d_i), elt)), elt), sc), elt), "ds")
    emit_axpy_loop(el, k_dim, dk, lambda c: (*kv_prefix, c), ds, lambda c: el.elem(q3, (*q_prefix, c)), elt, "c2")


def emit_stage_dot(
  blk: list[Stmt],
  dim: Expr,
  stage_a,
  row_a: Expr,
  stage_b,
  row_b: Expr,
  elt: ScalarType,
  prefix: str,
  inline_stage,
) -> Var:
  """Emit a SIMD-marked ``ForRange`` dot product between two 2D ``TileStage`` rows into ``blk``."""
  acc = Var(f"{prefix}_acc", elt)
  blk.append(Assign(acc, Const(0.0, elt)))
  k = Var(f"{prefix}_k", I)
  k_blk: list[Stmt] = []
  av = inline_stage(stage_a, (row_a, k), k_blk)
  bv = inline_stage(stage_b, (row_b, k), k_blk)
  k_blk.append(Assign(acc, ops.prim("add", (acc, ops.prim("mul", (av, bv), elt)), elt)))
  blk.append(ForRange(k, ZERO, dim, ONE, k_blk, Scope("loop"), simd=True, reduction=("add", [acc])))
  return acc


def emit_stage_axpy(
  blk: list[Stmt],
  dim: Expr,
  dest_arr: ArrayVal,
  dest_row: Expr,
  src_st,
  src_row: Expr,
  coeff: Expr,
  elt: ScalarType,
  prefix: str,
  inline_stage,
) -> None:
  """Emit ``dest[dest_row, d] += coeff * src_st[src_row, d]`` as a SIMD ``ForRange`` into ``blk``."""
  base = Var(f"{prefix}_b", I)
  blk.append(Assign(base, imul(dest_row, dim)))
  d = Var(f"{prefix}_d", I)
  d_blk: list[Stmt] = []
  sv = inline_stage(src_st, (src_row, d), d_blk)
  pos = iadd(base, d)
  d_blk.append(
    Store(dest_arr.buf, pos, ops.prim("add", (Load(dest_arr.buf, pos), ops.prim("mul", (coeff, sv), elt)), elt))
  )
  blk.append(ForRange(d, ZERO, dim, ONE, d_blk, Scope("loop"), simd=True))


def emit_stage_axpy_pair(
  blk: list[Stmt],
  dim: Expr,
  dq_arr: ArrayVal,
  row_i: Expr,
  dk_arr: ArrayVal,
  row_j: Expr,
  q_st,
  i_lp: Expr,
  k_st,
  j_lp: Expr,
  coeff: Expr,
  elt: ScalarType,
  prefix: str,
  act_q: bool,
  act_k: bool,
  inline_stage,
) -> None:
  """Emit paired ``dK[j, k] += coeff * Q[i, k]`` and ``dQ[i, k] += coeff * K[j, k]`` in one SIMD loop."""
  dk_base = Var(f"{prefix}_dkb", I)
  dq_base = Var(f"{prefix}_dqb", I)
  blk.append(Assign(dk_base, imul(row_j, dim)))
  blk.append(Assign(dq_base, imul(row_i, dim)))
  k = Var(f"{prefix}_k", I)
  k_blk: list[Stmt] = []
  if act_k:
    qv = inline_stage(q_st, (i_lp, k), k_blk)
    dk_pos = iadd(dk_base, k)
    k_blk.append(
      Store(dk_arr.buf, dk_pos, ops.prim("add", (Load(dk_arr.buf, dk_pos), ops.prim("mul", (coeff, qv), elt)), elt))
    )
  if act_q:
    kv = inline_stage(k_st, (j_lp, k), k_blk)
    dq_pos = iadd(dq_base, k)
    k_blk.append(
      Store(dq_arr.buf, dq_pos, ops.prim("add", (Load(dq_arr.buf, dq_pos), ops.prim("mul", (coeff, kv), elt)), elt))
    )
  blk.append(ForRange(k, ZERO, dim, ONE, k_blk, Scope("loop"), simd=True))


def build_stage(
  e: Expr,
  idx_vars: tuple[Var, ...],
  shape: tuple[Expr, ...],
  local_assigns: dict[int, Assign],
  order_map: dict[int, int],
  name_prefix: str,
):
  """Package pure expression ``e`` (with any needed local assigns) into a ``TileStage``."""
  from ..ndtypes import BufType
  from ..syntax import ir
  from ..syntax.clone import Cloner
  from ..syntax.ir import TileStage

  dep_uids: set[int] = set()
  stack: list[Expr] = [e]
  while stack:
    cur = stack.pop()
    for node in ir.walk_expr(cur):
      if isinstance(node, Var) and node.uid in local_assigns and node.uid not in dep_uids:
        dep_uids.add(node.uid)
        stack.append(local_assigns[node.uid].value)
  dep_stmts = [local_assigns[u] for u in sorted(dep_uids, key=lambda u: order_map[u])]
  new_idx = tuple(Var(f"{name_prefix}_{k}", I) for k in range(len(idx_vars)))
  cl = Cloner({v.uid: nv for v, nv in zip(idx_vars, new_idx)})
  for st in dep_stmts:
    cl.var(st.var)
  body = [cl.stmt(st) for st in dep_stmts]
  val = cl.expr(e)
  sbuf = Var(f"st_{name_prefix}", BufType(e.type.strong))
  return TileStage(sbuf, shape, new_idx, body, val, Scope("stage"))


def rebind_stage_batch(st, old_batch: tuple[Var, ...], new_batch: tuple[Var, ...]):
  """Rebind batch index variables inside ``st`` to ``new_batch`` with fresh local/index vars."""
  from ..syntax.clone import Cloner, defined
  from ..syntax.ir import TileStage

  if not old_batch or all(a is b for a, b in zip(old_batch, new_batch)):
    return st
  cl = Cloner({a.uid: b for a, b in zip(old_batch, new_batch)})
  new_idx = tuple(cl.var(v) for v in st.index)
  for v in defined(st.body).values():
    cl.var(v)
  return TileStage(st.buf, st.shape, new_idx, [cl.stmt(t) for t in st.body], cl.expr(st.value), Scope("stage"))


def inline_stage(st, coords: tuple[Expr, ...], out_stmts: list[Stmt]) -> Expr:
  """Clone a ``TileStage`` body at ``coords`` into ``out_stmts`` and return its scalar value."""
  from ..syntax.clone import Cloner, defined

  cl = Cloner({v.uid: c for v, c in zip(st.index, coords)})
  for v in defined(st.body).values():
    cl.var(v)
  out_stmts.extend(cl.stmt(t) for t in st.body)
  return cl.expr(st.value)


def stage_from_array(el, arr: ArrayVal, batch_vars: tuple[Var, ...], prefix: str, transposed_last2: bool = False):
  """Build a 2D ``TileStage`` reading ``arr`` at ``(*batch_vars, r, c)`` (or transposed)."""
  from ..ndtypes import BufType
  from ..syntax.ir import TileStage

  r_var = Var(f"{prefix}_r", I)
  c_var = Var(f"{prefix}_c", I)
  coords = (*batch_vars, c_var, r_var) if transposed_last2 else (*batch_vars, r_var, c_var)
  shape = (arr.shape[-1], arr.shape[-2]) if transposed_last2 else (arr.shape[-2], arr.shape[-1])
  st_body: list[Stmt] = []
  st_scope = Scope("stage")
  with el.in_block(st_body, st_scope, loop=True):
    val = el.elem(arr, coords)
  return TileStage(Var(f"st_{prefix}", BufType(arr.elt)), shape, (r_var, c_var), st_body, val, st_scope)


def stage_from_broadcast_array(
  el, arr: ArrayVal, batch_vars: tuple[Var, ...], batch_shape: tuple[Expr, ...], prefix: str
):
  """Build a 2D ``TileStage`` indexed by ``(r, c)`` over ``arr`` supporting static and runtime size-1 broadcast dims."""
  from ..ndtypes import BufType
  from ..syntax.ir import TileStage
  from ..syntax.ops import cmp

  r_var = Var(f"{prefix}_r", I)
  c_var = Var(f"{prefix}_c", I)
  lead_n = arr.rank - 2
  b_use = batch_vars[-lead_n:] if lead_n > 0 else ()
  b_coords: list[Expr] = []
  for ax_idx, bv in enumerate(b_use):
    dim = arr.shape[ax_idx]
    if isinstance(dim, Const) and int(dim.value) == 1:
      b_coords.append(ZERO)
    elif isinstance(dim, Const) and int(dim.value) > 1:
      b_coords.append(bv)
    else:
      b_coords.append(ops.select(cmp("eq", dim, ONE), ZERO, bv))
  r_dim = arr.shape[-2]
  c_dim = arr.shape[-1]
  if isinstance(r_dim, Const) and int(r_dim.value) == 1:
    r_coord: Expr = ZERO
  elif isinstance(r_dim, Const) and int(r_dim.value) > 1:
    r_coord = r_var
  else:
    r_coord = ops.select(cmp("eq", r_dim, ONE), ZERO, r_var)
  if isinstance(c_dim, Const) and int(c_dim.value) == 1:
    c_coord: Expr = ZERO
  elif isinstance(c_dim, Const) and int(c_dim.value) > 1:
    c_coord = c_var
  else:
    c_coord = ops.select(cmp("eq", c_dim, ONE), ZERO, c_var)
  st_body: list[Stmt] = []
  st_scope = Scope("stage")
  with el.in_block(st_body, st_scope, loop=True):
    val = el.elem(arr, (*b_coords, r_coord, c_coord))
  return TileStage(
    Var(f"st_{prefix}", BufType(arr.elt)), (arr.shape[-2], arr.shape[-1]), (r_var, c_var), st_body, val, st_scope
  )


def reduce_broadcast_grad(el, full_grad: ArrayVal, target: ArrayVal) -> ArrayVal:
  """Reduce ``full_grad`` over any leading or size-1 broadcast axes to match ``target.shape``."""
  from ..lib.numpy_lib import _reduce_prim as reduce_plain

  g = full_grad
  while g.rank > target.rank:
    g = el.as_concrete(reduce_plain(el, "add", g, ZERO, Const(0, g.elt), "sum", False))
  for ax, (gd, td) in enumerate(zip(g.shape, target.shape)):
    if isinstance(td, Const) and int(td.value) == 1 and not (isinstance(gd, Const) and int(gd.value) == 1):
      g = el.as_concrete(reduce_plain(el, "add", g, Const(ax, I), Const(0, g.elt), "sum", True))
  return g
