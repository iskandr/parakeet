"""Shared AD building blocks: pytree flattening, dry-run tape probes, and
reusable attention-backward IR helpers.

Centralizes helpers previously duplicated across ``autodiff.py``,
``ad_loops.py``, ``algebraic_vjp.py``, ``ragged_lib.py``, and ``spatial_lib.py``.
"""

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
# 2. Shared dry-run tape probe (marks outer adjoints needing mutable cells)
# ---------------------------------------------------------------------------


def dry_probe_tape(tape, el, key, probe_fn, *, in_loop: bool = True) -> Any:
  """Run ``probe_fn(child_tape)`` inside ``el.trial()`` with a dry child ``Tape``.

  Returns the dry child tape (with ``child.touched`` populated) while guaranteeing
  ``el.tape`` and ``el.loop_depth`` are always restored.
  """
  from .autodiff import Tape

  if in_loop:
    el.loop_depth += 1
  try:
    with el.trial():
      child = Tape(el, tape, dry=True, key=key)
      probe_fn(child)
      return child
  finally:
    el.tape = tape
    if in_loop:
      el.loop_depth -= 1


# ---------------------------------------------------------------------------
# 3. Shared FlashAttention / Attention backward IR building blocks
# ---------------------------------------------------------------------------


def emit_row_dot(el, a: ArrayVal, b: ArrayVal) -> ArrayVal:
  """Compute ``D = sum(a * b, axis=-1)`` as a concrete array via ``IndexReduce``."""
  from ..lib.numpy_lib import _reduce_prim as reduce_plain
  from .autodiff import UF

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
