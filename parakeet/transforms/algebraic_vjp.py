"""Law 2: Algebraic Rematerialization & Compact VJPs on the AD Tape.

Replaces naive multi-node reverse-mode differentiation of frontier algebraic
compositions with exact O(N)-memory rematerialized VJPs:

1. **FlashAttention Rematerialized VJP** (``O = softmax(score_mod(Q @ K^T, mask)) @ V``):
   Drops all backward references to ``S`` and ``P`` (so Law 1
   :mod:`~parakeet.transforms.monoid_tile` eliminates ``O(B*H*T^2)`` HBM in
   the forward pass too!), computes ``D_i = sum_d dO_{id} O_{id}`` and
   ``lse_i = m_i + log(l_i)``, and emits ONE ``IndexTile`` carrying
   :class:`~parakeet.syntax.ir.MonoidalTilePlan` (``kind="flash_monoid_bwd"``)
   that recomputes ``S_{ij}, P_{ij}`` on-chip in SRAM with Law 5 tile-interval
   mask pruning.

2. **Cut Cross-Entropy Rematerialized VJP** (``logits = H @ W``,
   ``picked - log(sum(exp(logits - max(logits))))``):
   Drops all backward references to ``logits`` and ``z`` (so Law 1 eliminates
   ``O(BT * V)`` HBM in forward too!) and emits ONE ``IndexTile`` carrying
   ``MonoidalTilePlan(kind="cce_bwd")`` that recomputes ``p_{iv}`` in SRAM
   tiles and accumulates ``dH`` and ``dW``.

3. **Algebraic Softmax & LogSumExp VJPs**:
   For standalone ``softmax(x)`` and ``logsumexp(x)`` not fused into
   FlashAttention/CCE, eliminates the shift-invariant ``max`` backward
   (``hit/count/share``) and emits ``p * (g - sum(g * p))`` or ``g * exp(x - lse)``.

4. **1-Pass LayerNorm / RMSNorm VJP**:
   Collapses the 9-node mean/variance/rsqrt backward chain into the exact
   closed-form ``inv_std * (g - mean(g) - x_hat * mean(g * x_hat))``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..ndtypes import Bool, BufType, ScalarType
from ..syntax import ir, ops
from ..syntax.clone import Cloner, defined
from ..syntax.ir import (
  Assign,
  Const,
  Expr,
  ForRange,
  IndexTile,
  Load,
  MonoidalTilePlan,
  Prim,
  ReleaseScope,
  Scope,
  Stmt,
  Store,
  TileStage,
  Var,
)
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, imul, iprod
from ..syntax.values import CHEAP_COST, ArrayVal
from .ad_builders import emit_row_dot, emit_stage_axpy, emit_stage_axpy_pair, emit_stage_dot
from .analysis import IndexFacts, TileInterval, tile_predicate_guards
from .derivatives import backprop as sym_backprop
from .lowering import row_major_index

# ---------------------------------------------------------------------------
# Elementwise function prober (zero heuristics: exact IR inspection)
# ---------------------------------------------------------------------------


def _probe_ew(el, node) -> tuple[str | None, Expr | None, list[Var]]:
  """Probe a tape ``elementwise`` node's scalar function with dummy variables.
  Returns ``(op_kind, result_expr, probes)`` where ``op_kind`` is one of
  ``"add"``, ``"sub"``, ``"mul"``, ``"div"``, ``"exp"``, ``"log"``, ``"sqrt"``,
  ``"rsqrt"``, ``"pow2"``, ``"pow_neg_half"``, ``"select"``, or ``None``."""
  if node.kind != "elementwise":
    return None, None, []
  _active, fn, _elt, _cost = node.info
  probes = [Var("p", x.elt if isinstance(x, ArrayVal) else x.type) for x in node.inputs]
  try:
    with el.trial():
      res = fn(*probes)
  except Exception:  # noqa: BLE001
    return None, None, []
  if not isinstance(res, Prim):
    return None, res, probes
  op = res.op
  if op in ("add", "sub", "mul", "div", "exp", "log", "sqrt", "rsqrt", "select"):
    return op, res, probes
  if op == "pow" and len(res.args) == 2:
    exp_arg = res.args[1]
    inp_exp = node.inputs[1] if len(node.inputs) == 2 else None
    for cand in (exp_arg, inp_exp):
      if isinstance(cand, Const):
        v = float(cand.value)
        if v == 2.0:
          return "pow2", res, probes
        if v == -0.5:
          return "pow_neg_half", res, probes
  return None, res, probes


def _unwrap_alias(node_idx: int, nodes: list, prod_by_id: dict[int, int]) -> int:
  """Follow backward through ``alias`` nodes to the producing operator node."""
  cur = node_idx
  seen: set[int] = set()
  while cur not in seen and nodes[cur].kind == "alias":
    seen.add(cur)
    inp = nodes[cur].inputs[0]
    nxt = prod_by_id.get(id(inp))
    if nxt is None:
      break
    cur = nxt
  return cur


def _same_val(a, b) -> bool:
  """Return ``True`` if ``a`` and ``b`` are identical values or identical views of the same buffer."""
  if a is b:
    return True
  if isinstance(a, ArrayVal) and isinstance(b, ArrayVal):
    if a.buf is not None and b.buf is not None and a.buf is b.buf:
      return a.shape == b.shape and ir.same(a.offset, b.offset) and a.strides == b.strides
  return False


def _axis_int(el, axis, rank: int) -> int | None:
  """Normalize a static integer (or 1-tuple) axis into ``[0, rank)``, or return ``None``."""
  if isinstance(axis, Const):
    a = int(axis.value)
    return a + rank if a < 0 else a
  if isinstance(axis, tuple) and len(axis) == 1 and isinstance(axis[0], Const):
    a = int(axis[0].value)
    return a + rank if a < 0 else a
  return None


def _axes_tuple(axis, rank: int) -> tuple[int, ...] | None:
  """Normalize a static integer or tuple of static integer axes into sorted unique ``[0, rank)``."""
  if isinstance(axis, Const):
    a = int(axis.value)
    a = a + rank if a < 0 else a
    return (a,) if 0 <= a < rank else None
  if isinstance(axis, tuple) and axis and all(isinstance(x, Const) for x in axis):
    out: list[int] = []
    for x in axis:
      a = int(x.value)
      a = a + rank if a < 0 else a
      if not (0 <= a < rank) or a in out:
        return None
      out.append(a)
    return tuple(sorted(out))
  return None


def _stage_from_array(
  el, arr: ArrayVal, batch_vars: tuple[Var, ...], prefix: str, transposed_last2: bool = False
) -> TileStage:
  """Build a 2D ``TileStage`` reading ``arr`` at ``(*batch_vars, r, c)`` (or transposed)."""
  r_var = Var(f"{prefix}_r", I)
  c_var = Var(f"{prefix}_c", I)
  coords = (*batch_vars, c_var, r_var) if transposed_last2 else (*batch_vars, r_var, c_var)
  shape = (arr.shape[-1], arr.shape[-2]) if transposed_last2 else (arr.shape[-2], arr.shape[-1])
  st_body: list[Stmt] = []
  st_scope = Scope("stage")
  with el.in_block(st_body, st_scope, loop=True):
    val = el.elem(arr, coords)
  return TileStage(Var(f"st_{prefix}", BufType(arr.elt)), shape, (r_var, c_var), st_body, val, st_scope)


def _inline_stage(st: TileStage, coords: tuple[Expr, ...], out_stmts: list[Stmt]) -> Expr:
  """Clone a ``TileStage`` body at ``coords`` into ``out_stmts`` and return its scalar value."""
  cl = Cloner({v.uid: c for v, c in zip(st.index, coords)})
  for v in defined(st.body).values():
    cl.var(v)
  out_stmts.extend(cl.stmt(t) for t in st.body)
  return cl.expr(st.value)


# ---------------------------------------------------------------------------
# Subgraph matchers
# ---------------------------------------------------------------------------


def _match_softmax_chain(el, nodes, prod_by_id, end_idx: int):
  """Match ``m = max(X, ax, kd=True) -> z = X - m -> e = exp(z) -> l = sum(e, ax, kd=True) -> p = e / l``
  (with optional trailing ``alias`` at ``end_idx``).
  Returns ``(x_val, m_node, l_node, p_out, ax, all_node_indices)`` or ``None``."""
  div_idx = _unwrap_alias(end_idx, nodes, prod_by_id)
  alias_idxs = [end_idx] if end_idx != div_idx else []
  n_div = nodes[div_idx]
  op_div, _, _ = _probe_ew(el, n_div)
  if op_div != "div" or len(n_div.inputs) != 2:
    return None
  e_val, l_val = n_div.inputs
  e_idx = prod_by_id.get(id(e_val))
  l_idx = prod_by_id.get(id(l_val))
  if e_idx is None or l_idx is None:
    return None
  n_sum = nodes[l_idx]
  if n_sum.kind != "reduce":
    return None
  r_op, r_ax, r_kd, r_act_a, r_act_i = n_sum.info
  if r_op != "add" or not r_kd or not r_act_a or r_act_i:
    return None
  if n_sum.inputs[0] is not e_val:
    return None

  n_exp = nodes[e_idx]
  op_exp, _, _ = _probe_ew(el, n_exp)
  if op_exp != "exp" or len(n_exp.inputs) != 1:
    return None
  z_val = n_exp.inputs[0]
  z_idx = prod_by_id.get(id(z_val))
  if z_idx is None:
    return None
  n_sub = nodes[z_idx]
  op_sub, _, _ = _probe_ew(el, n_sub)
  if op_sub != "sub" or len(n_sub.inputs) != 2:
    return None
  x_val, m_val = n_sub.inputs
  m_idx = prod_by_id.get(id(m_val))
  if m_idx is None:
    return None
  n_max = nodes[m_idx]
  if n_max.kind != "reduce":
    return None
  m_op, m_ax, m_kd, m_act_a, m_act_i = n_max.info
  if m_op != "max" or not m_kd or not m_act_a or m_act_i:
    return None
  if not _same_val(n_max.inputs[0], x_val):
    return None
  if not isinstance(x_val, ArrayVal):
    return None
  ax_m = _axis_int(el, m_ax, x_val.rank)
  ax_r = _axis_int(el, r_ax, x_val.rank)
  if ax_m is None or ax_m != ax_r:
    return None
  idxs = [m_idx, z_idx, e_idx, l_idx, div_idx, *alias_idxs]
  return x_val, n_max, n_sum, nodes[end_idx].out, ax_m, idxs


def _match_batched_matmul(el, nodes, prod_by_id, red_idx: int):
  """Match either 2D ``matmul(A, B)`` or N-D batched matmul ``reduce("add", (rank,), elementwise(mul, A, B))``.
  Returns ``(A_val, B_val, node_indices)`` or ``None``."""
  n = nodes[red_idx]
  if n.kind == "matmul":
    a, b = n.inputs
    if isinstance(a, ArrayVal) and isinstance(b, ArrayVal) and a.rank == 2 and b.rank == 2:
      return a, b, [red_idx]
    return None
  if n.kind == "reduce":
    r_op, r_ax, r_kd, r_act_a, r_act_i = n.info
    if r_op != "add" or r_kd or not r_act_a or r_act_i:
      return None
    mul_val = n.inputs[0]
    mul_idx = prod_by_id.get(id(mul_val))
    if mul_idx is None:
      return None
    n_mul = nodes[mul_idx]
    op_mul, _, _ = _probe_ew(el, n_mul)
    if op_mul != "mul" or len(n_mul.inputs) != 2:
      return None
    a, b = n_mul.inputs
    if not (isinstance(a, ArrayVal) and isinstance(b, ArrayVal)):
      return None
    # Batched matmul broadcasts (..., M, 1, K) * (..., 1, N, K) -> (..., M, N, K) then sums axis=-1
    if a.rank != b.rank or a.rank < 3:
      return None
    ax = _axis_int(el, r_ax, a.rank)
    if ax != a.rank - 1:
      return None
    # Recover un-expanded A (..., M, K) and B (..., K, N) from their expanded views!
    # In numpy_lib.matmul_plain, A was expanded at axis -2 (stride 0 on -2) and B was transposed + expanded at -3 (stride 0 on -3).
    if a.buf is None or b.buf is None or a.strides is None or b.strides is None:
      return None
    # Build views: A_2d = drop axis -2 (which has shape 1), B_kt = drop axis -3 (which has shape 1) -> shape (..., N, K)
    if not (isinstance(a.shape[-2], Const) and a.shape[-2].value == 1):
      return None
    if not (isinstance(b.shape[-3], Const) and b.shape[-3].value == 1):
      return None
    a_view = ArrayVal(
      a.elt,
      (*a.shape[:-2], a.shape[-1]),
      buf=a.buf,
      offset=a.offset,
      strides=(*a.strides[:-2], a.strides[-1]),
      roots=a.roots,
      contig=False,
    )
    a_view.inj = a.inj
    b_kt_view = ArrayVal(
      b.elt,
      (*b.shape[:-3], b.shape[-2], b.shape[-1]),
      buf=b.buf,
      offset=b.offset,
      strides=(*b.strides[:-3], b.strides[-2], b.strides[-1]),
      roots=b.roots,
      contig=False,
    )
    b_kt_view.inj = b.inj
    # B in matmul(A, B) has shape (..., K, N), so b_kt_view is B^T (..., N, K)
    b_view = ArrayVal(
      b.elt,
      (*b.shape[:-3], b.shape[-1], b.shape[-2]),
      buf=b.buf,
      offset=b.offset,
      strides=(*b.strides[:-3], b.strides[-1], b.strides[-2]),
      roots=b.roots,
      contig=False,
    )
    b_view.inj = b.inj
    return a_view, b_view, [mul_idx, red_idx]
  return None


# ---------------------------------------------------------------------------
# Backward handlers
# ---------------------------------------------------------------------------


def _bwd_softmax(tape, el, node, g: ArrayVal) -> None:
  """Closed-form shift-invariant softmax VJP: ``p * (g - sum(g * p, axis=ax, keepdims=True))``."""
  from ..lib.numpy_lib import _reduce_prim as reduce_plain
  from .autodiff import UF

  (x_val,) = node.inputs
  p_out, ax = node.info[1]
  tape.stale(el, node, p_out)
  if g.buf is None:
    g = el.as_concrete(g)
  gp = el.apply_ufunc(UF["mul"], [g, p_out])
  dot = reduce_plain(el, "add", gp, Const(ax, I), Const(0, p_out.elt), "sum", True)
  dx = el.apply_ufunc(UF["mul"], [p_out, el.apply_ufunc(UF["sub"], [g, dot])])
  tape.add(el, x_val, dx)


def _bwd_norm(tape, el, node, g: ArrayVal) -> None:
  """Invariance-driven single-pass closed-form normalization VJP (LayerNorm,
  RMSNorm, GroupNorm, InstanceNorm, and rsqrt-based norms) over arbitrary axes."""
  from ..lib.numpy_lib import _reduce_prim as reduce_plain
  from .autodiff import UF

  (x_val,) = node.inputs
  info_tup = node.info[1]
  if len(info_tup) == 4:
    scale_val, x_hat, ax_spec, is_layernorm = info_tup
    is_inv_std = False
  else:
    scale_val, x_hat, ax_spec, is_layernorm, is_inv_std = info_tup
  axes: tuple[int, ...] = (ax_spec,) if isinstance(ax_spec, int) else tuple(ax_spec)
  tape.stale(el, node, scale_val)
  tape.stale(el, node, x_hat)
  elt = x_val.elt
  if g.buf is None and g.cost > CHEAP_COST:
    g = el.as_concrete(g)
  if x_hat.buf is None:
    x_hat = el.as_concrete(x_hat)
  n_elems = iprod(tuple(x_val.shape[a] for a in axes))
  inv_n = el.tmp(ops.prim("div", (Const(1.0, elt), cast(n_elems, elt)), elt), "inv_n")
  inv_std = scale_val if is_inv_std else el.apply_ufunc(UF["div"], [Const(1.0, elt), scale_val])
  ax_arg = Const(axes[0], I) if len(axes) == 1 else tuple(Const(a, I) for a in axes)
  gx = el.apply_ufunc(UF["mul"], [g, x_hat])
  gx_sum = reduce_plain(el, "add", gx, ax_arg, Const(0, elt), "sum", True)
  if isinstance(gx_sum, ArrayVal) and gx_sum.buf is None:
    gx_sum = el.as_concrete(gx_sum)
  gx_mean = el.apply_ufunc(UF["mul"], [gx_sum, inv_n])
  if is_layernorm:
    g_sum = reduce_plain(el, "add", g, ax_arg, Const(0, elt), "sum", True)
    if isinstance(g_sum, ArrayVal) and g_sum.buf is None:
      g_sum = el.as_concrete(g_sum)
    g_mean = el.apply_ufunc(UF["mul"], [g_sum, inv_n])
    inner = el.apply_ufunc(
      UF["sub"], [el.apply_ufunc(UF["sub"], [g, g_mean]), el.apply_ufunc(UF["mul"], [x_hat, gx_mean])]
    )
  else:
    inner = el.apply_ufunc(UF["sub"], [g, el.apply_ufunc(UF["mul"], [x_hat, gx_mean])])
  dx = el.apply_ufunc(UF["mul"], [inv_std, inner])
  tape.add(el, x_val, dx)


def _reduce_broadcast_grad(el, full_grad: ArrayVal, target: ArrayVal) -> ArrayVal:
  """Reduce ``full_grad`` over any leading or size-1 broadcast axes to match ``target.shape``."""
  from .autodiff import unbroadcast

  return unbroadcast(el, full_grad, target)


def _stage_from_broadcast_array(
  el, arr: ArrayVal, batch_vars: tuple[Var, ...], batch_shape: tuple[Expr, ...], prefix: str
) -> TileStage:
  """Build a 2D ``TileStage`` indexed by ``(r, c)`` over ``arr`` supporting static and runtime size-1 broadcast dims."""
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
  coords = (*b_coords, r_coord, c_coord)
  st_body: list[Stmt] = []
  st_scope = Scope("stage")
  with el.in_block(st_body, st_scope, loop=True):
    val = el.elem(arr, coords)
  return TileStage(
    Var(f"st_{prefix}", BufType(arr.elt)), (arr.shape[-2], arr.shape[-1]), (r_var, c_var), st_body, val, st_scope
  )


def _bwd_flash_attn(tape, el, node, g: ArrayVal) -> None:
  """Law 2 FlashAttention rematerialized backward (D_i form):
  reads only (Q, K, V[, B], O, m, l, dO) with zero N x N tensors saved."""
  from .autodiff import UF

  (
    q_view,
    k_view,
    v_view,
    o_out,
    m_out,
    l_out,
    scale_expr,
    mask_arr,
    mask_fill,
    active_q,
    active_k,
    active_v,
    bias_arr,
    bias_sign,
    active_b,
  ) = node.info[1]
  for arr in (q_view, k_view, v_view, o_out, m_out, l_out, mask_arr, bias_arr):
    if arr is not None:
      tape.stale(el, node, arr)

  elt: ScalarType = q_view.elt
  if g.buf is None or not g.contig:
    g = el.as_concrete(g)
  if o_out.buf is None:
    o_out = el.as_concrete(o_out)

  batch_shape = q_view.shape[:-2]
  m_dim = q_view.shape[-2]
  k_dim = q_view.shape[-1]
  n_dim = k_view.shape[-2]
  d_dim = v_view.shape[-1]

  # 1. O(B*H*T) pre-pass: D = sum(dO * O, axis=-1).
  # Only materialize lse = m + log(l) when HVP (JVP-over-VJP) needs it; otherwise
  # flash_monoid_bwd reads m and l directly and computes m + log(l) inline per row.
  has_jvp = el.jvp is not None and not el.jvp.muted
  lse_arr: ArrayVal | None = None
  if has_jvp:
    with el.jvp.computing(el):  # type: ignore[union-attr]
      lse_arr = el.as_concrete(el.apply_ufunc(UF["add"], [m_out, el.apply_ufunc(UF["log"], [l_out])]))
  else:
    if m_out.buf is None or not m_out.contig:
      m_out = el.as_concrete(m_out)
    if l_out.buf is None or not l_out.contig:
      l_out = el.as_concrete(l_out)
  d_arr = emit_row_dot(el, g, o_out)

  # Allocate dense zero-initialized gradients dQ, dK, dV (and optional dB)
  dq_arr = el.alloc_array(elt, (*batch_shape, m_dim, k_dim), zero=True, label="dq")
  dk_arr = el.alloc_array(elt, (*batch_shape, n_dim, k_dim), zero=True, label="dk")
  dv_arr = el.alloc_array(elt, (*batch_shape, n_dim, d_dim), zero=True, label="dv")
  db_arr = el.alloc_array(elt, (*batch_shape, m_dim, n_dim), zero=True, label="db") if active_b else None

  # Build IndexTile parallel over (*batch_shape,) on CPU (zero data races!),
  # with MonoidalTilePlan(kind="flash_monoid_bwd") for SRAM-tiled GPU execution!
  tile_shape_all = (*batch_shape, n_dim) if batch_shape else (n_dim,)
  t_shape: tuple[Expr | None, ...] = (*(ONE,) * len(batch_shape), None) if batch_shape else (n_dim,)
  origin = tuple(Var("fbo", I) for _ in tile_shape_all)
  extent = tuple(Var("fbe", I) for _ in tile_shape_all)
  b_vars = origin[:-1] if batch_shape else ()

  q_st = _stage_from_array(el, q_view, b_vars, "bq")
  k_st = _stage_from_array(el, k_view, b_vars, "bk")
  v_st = _stage_from_array(el, v_view, b_vars, "bv")
  do_st = _stage_from_array(el, g, b_vars, "bdo")
  bias_st = _stage_from_broadcast_array(el, bias_arr, b_vars, batch_shape, "bbias") if bias_arr is not None else None

  # Extract mask buffer/index (or symbolic predicate if mask_arr is delayed!),
  # clamping any size-1 broadcast dimensions (e.g. causal mask of shape (1, 1, T, T)) to 0.
  i_m, j_m = Var("bmi", I), Var("bmj", I)
  mask_buf: Var | None = None
  mask_index: Expr | None = None
  mask_cond: Expr | None = None
  if mask_arr is not None:
    raw_mask_coords = (*b_vars, i_m, j_m)[-mask_arr.rank :]
    bcast_mask_coords: list[Expr] = []
    for dim, coord in zip(mask_arr.shape, raw_mask_coords):
      if isinstance(dim, Const) and int(dim.value) == 1:
        bcast_mask_coords.append(ZERO)
      elif isinstance(dim, Const) and int(dim.value) > 1:
        bcast_mask_coords.append(coord)
      else:
        bcast_mask_coords.append(ops.select(cmp("eq", dim, ONE), ZERO, coord))
    mask_coords = tuple(bcast_mask_coords)
    if mask_arr.buf is not None:
      mask_buf = mask_arr.buf
      mask_index = el.index_expr(mask_arr, mask_coords)
    else:
      with el.trial():
        mc = el.elem(mask_arr, mask_coords)
      if not any(isinstance(x, Load) for x in ir.walk_expr(mc)):
        mask_cond = mc
      else:
        mc_mat = el.as_concrete(mask_arr)
        mask_buf = mc_mat.buf
        mask_index = el.index_expr(mc_mat, mask_coords)

  tile_false_g = None
  tile_true_g = None
  tile_ov = None
  if mask_cond is not None:
    i0_v, j0_v = Var("pk_ti0", I), Var("pk_tj0", I)
    iv_map = {
      i_m.uid: TileInterval(i0_v, iadd(i0_v, Const(31, I))),
      j_m.uid: TileInterval(j0_v, iadd(j0_v, Const(31, I))),
    }
    af, at = tile_predicate_guards(mask_cond, iv_map, IndexFacts())
    tile_false_g = None if (isinstance(af, Const) and not af.value) else af
    tile_true_g = None if (isinstance(at, Const) and not at.value) else at
    if tile_false_g is not None or tile_true_g is not None:
      tile_ov = (i0_v, j0_v)

  # --- CPU fallback body: outer j in [0, N), inner i in [0, M) (zero races per (b,h)!) ---
  body: list[Stmt] = []
  scope = Scope("loop")
  zero_c = Const(0.0, elt)
  scale_c = cast(scale_expr, elt) if scale_expr is not None else None
  bias_sign_c = Const(float(bias_sign), elt)

  j_lp = Var("fbj", I)
  j_blk: list[Stmt] = []
  i_lp = Var("fbi", I)
  i_blk: list[Stmt] = []

  s_acc = emit_stage_dot(i_blk, k_dim, q_st, i_lp, k_st, j_lp, elt, "fbs", _inline_stage)
  s_scaled: Expr = ops.prim("mul", (s_acc, scale_c), elt) if scale_c is not None else s_acc
  if bias_st is not None:
    bv = cast(_inline_stage(bias_st, (i_lp, j_lp), i_blk), elt)
    s_scaled = ops.prim("add", (s_scaled, bv if bias_sign > 0 else ops.prim("neg", (bv,), elt)), elt)
  cond_v: Var | None = None
  if mask_fill is not None and (mask_buf is not None or mask_cond is not None):
    c_cl = Cloner({i_m.uid: i_lp, j_m.uid: j_lp})
    cond_e: Expr = (
      Load(mask_buf, c_cl.expr(mask_index))
      if (mask_buf is not None and mask_index is not None)
      else c_cl.expr(mask_cond)
    )  # type: ignore[arg-type]
    cond_v = Var("fbm", Bool)
    i_blk.append(Assign(cond_v, cond_e))
    s_eff: Expr = ops.select(cond_v, s_scaled, cast(mask_fill, elt))
  else:
    s_eff = s_scaled

  row_i = row_major_index((*b_vars, i_lp), (*batch_shape, m_dim))
  row_j = row_major_index((*b_vars, j_lp), (*batch_shape, n_dim))
  d_i = Load(d_arr.buf, iadd(d_arr.offset, row_i))
  p_ij = Var("fbp", elt)
  if lse_arr is not None:
    lse_i: Expr = Load(lse_arr.buf, iadd(lse_arr.offset, row_i))
    p_expr: Expr = ops.prim("exp", (ops.prim("sub", (s_eff, lse_i), elt),), elt)
  else:
    # Compute exp(s - m) / l directly instead of exp(s - (m + log(l))) so large-magnitude
    # row maxima (e.g. -1e9 on all-masked float32 rows) never absorb log(l) into m's ULP.
    m_i = Load(m_out.buf, iadd(m_out.offset, row_i))
    l_i = Load(l_out.buf, iadd(l_out.offset, row_i))
    p_expr = ops.prim("div", (ops.prim("exp", (ops.prim("sub", (s_eff, m_i), elt),), elt), l_i), elt)
  i_blk.append(Assign(p_ij, p_expr))

  dp_acc = emit_stage_dot(i_blk, d_dim, do_st, i_lp, v_st, j_lp, elt, "fbdp", _inline_stage)
  ds_unscaled: Expr = ops.prim("mul", (p_ij, ops.prim("sub", (dp_acc, d_i), elt)), elt)
  if cond_v is not None:
    ds_unscaled = ops.select(cond_v, ds_unscaled, zero_c)
  ds_unscaled_v = Var("fbds_u", elt)
  i_blk.append(Assign(ds_unscaled_v, ds_unscaled))
  if db_arr is not None:
    db_pos = iadd(imul(row_i, n_dim), j_lp)
    db_val = ds_unscaled_v if bias_sign > 0 else ops.prim("neg", (ds_unscaled_v,), elt)
    i_blk.append(Store(db_arr.buf, db_pos, db_val))
  ds_raw: Expr = ops.prim("mul", (ds_unscaled_v, scale_c), elt) if scale_c is not None else ds_unscaled_v
  ds_ij = Var("fbds", elt)
  i_blk.append(Assign(ds_ij, ds_raw))

  if active_v:
    emit_stage_axpy(i_blk, d_dim, dv_arr, row_j, do_st, i_lp, p_ij, elt, "dv", _inline_stage)
  if active_k or active_q:
    emit_stage_axpy_pair(
      i_blk,
      k_dim,
      dq_arr,
      row_i,
      dk_arr,
      row_j,
      q_st,
      i_lp,
      k_st,
      j_lp,
      ds_ij,
      elt,
      "dk",
      active_q,
      active_k,
      _inline_stage,
    )

  j_blk.append(ForRange(i_lp, ZERO, m_dim, ONE, i_blk, Scope("loop")))
  body.append(ForRange(j_lp, ZERO, n_dim, ONE, j_blk, Scope("loop")))
  body.append(ReleaseScope(scope))

  out_bufs: dict[str, Var] = {}
  if active_q:
    out_bufs["dq"] = dq_arr.buf
  if active_k:
    out_bufs["dk"] = dk_arr.buf
  if active_v:
    out_bufs["dv"] = dv_arr.buf
  if db_arr is not None:
    out_bufs["db"] = db_arr.buf
  stages: dict[str, TileStage] = {"q": q_st, "k": k_st, "v": v_st, "do": do_st}
  if bias_st is not None:
    stages["bias"] = bias_st
  aux_exprs: dict[str, Expr] = {
    "d_buf": d_arr.buf,
    "d_offset": d_arr.offset,
    "active_q": Const(1 if active_q else 0, I),
    "active_k": Const(1 if active_k else 0, I),
    "active_v": Const(1 if active_v else 0, I),
    "active_b": Const(1 if active_b else 0, I),
    "bias_sign": bias_sign_c,
  }
  if lse_arr is not None:
    aux_exprs["lse_buf"] = lse_arr.buf
    aux_exprs["lse_offset"] = lse_arr.offset
  else:
    aux_exprs["m_buf"] = m_out.buf
    aux_exprs["m_offset"] = m_out.offset
    aux_exprs["l_buf"] = l_out.buf
    aux_exprs["l_offset"] = l_out.offset
  plan = MonoidalTilePlan(
    kind="flash_monoid_bwd",
    elt=elt,
    batch_shape=batch_shape,
    batch_index=b_vars,
    m_dim=m_dim,
    n_dim=n_dim,
    k_dim=k_dim,
    d_dim=d_dim,
    stages=stages,
    score_op="dot",
    score_scale=scale_c,
    mask_cond=mask_cond,
    mask_index_vars=(i_m, j_m),
    mask_buf=mask_buf,
    mask_index=mask_index,
    mask_fill=None if mask_fill is None else cast(mask_fill, elt),
    tile_false_guard=tile_false_g,
    tile_true_guard=tile_true_g,
    tile_origin_vars=tile_ov,
    out_bufs=out_bufs,
    aux_exprs=aux_exprs,
  )
  el.emit(
    IndexTile(
      shape=tile_shape_all,
      tile_shape=t_shape,
      origin=origin,
      extent=extent,
      stages=[],
      body=body,
      scope=scope,
      level="shared",
      parallel=True,
      loc=el.loc(),
      monoidal_tile=plan,
    )
  )
  el.record_store(dq_arr)
  el.record_store(dk_arr)
  el.record_store(dv_arr)
  if db_arr is not None:
    el.record_store(db_arr)

  # --- Zero-O(T^2) Forward-over-Reverse HVP tangent pass when el.jvp is active ---
  # Run BEFORE tape.add() so transposed/accumulated views (like k_view^T) inherit ddk_arr!
  jvp = el.jvp
  if jvp is not None and not jvp.muted and bias_st is None:
    tq_v = jvp.tangent_array(el, q_view)
    tk_v = jvp.tangent_array(el, k_view)
    tv_v = jvp.tangent_array(el, v_view)
    tdo_v = jvp.tangent_array(el, g)
    td_v = jvp.tangent_array(el, d_arr)
    if any(x is not None for x in (tq_v, tk_v, tv_v, tdo_v, td_v)):
      with jvp.computing(el):
        _emit_flash_attn_hvp_tangent(
          el,
          jvp,
          q_view=q_view,
          k_view=k_view,
          v_view=v_view,
          g_arr=g,
          lse_arr=lse_arr,
          d_arr=d_arr,
          dq_arr=dq_arr,
          dk_arr=dk_arr,
          dv_arr=dv_arr,
          tq_v=tq_v,
          tk_v=tk_v,
          tv_v=tv_v,
          tdo_v=tdo_v,
          td_v=td_v,
          scale_c=scale_c,
          mask_cond=mask_cond,
          mask_index_vars=(i_m, j_m),
          mask_buf=mask_buf,
          mask_index=mask_index,
          mask_fill=mask_fill,
          batch_shape=batch_shape,
          m_dim=m_dim,
          n_dim=n_dim,
          k_dim=k_dim,
          d_dim=d_dim,
          elt=elt,
          active_q=active_q,
          active_k=active_k,
          active_v=active_v,
        )

  if active_q:
    tape.add(el, q_view, dq_arr)
  if active_k:
    perm = tuple(range(len(batch_shape))) + (len(batch_shape) + 1, len(batch_shape))
    tape.add(el, el.transpose(k_view, perm), el.transpose(dk_arr, perm))
  if active_v:
    tape.add(el, v_view, dv_arr)
  if active_b and db_arr is not None and bias_arr is not None:
    tape.add(el, bias_arr, _reduce_broadcast_grad(el, db_arr, bias_arr))


def _emit_flash_attn_hvp_tangent(
  el,
  jvp,
  *,
  q_view: ArrayVal,
  k_view: ArrayVal,
  v_view: ArrayVal,
  g_arr: ArrayVal,
  lse_arr: ArrayVal,
  d_arr: ArrayVal,
  dq_arr: ArrayVal,
  dk_arr: ArrayVal,
  dv_arr: ArrayVal,
  tq_v: ArrayVal | None,
  tk_v: ArrayVal | None,
  tv_v: ArrayVal | None,
  tdo_v: ArrayVal | None,
  td_v: ArrayVal | None,
  scale_c: Expr | None,
  mask_cond: Expr | None,
  mask_index_vars: tuple[Var, Var],
  mask_buf: Var | None,
  mask_index: Expr | None,
  mask_fill: Expr | None,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  k_dim: Expr,
  d_dim: Expr,
  elt: ScalarType,
  active_q: bool,
  active_k: bool,
  active_v: bool,
) -> None:
  """Zero-O(T^2) data-parallel HVP tangent pass for rematerialized FlashAttention backward."""
  zero_c = Const(0.0, elt)
  i_m, j_m = mask_index_vars
  q_c = el.as_concrete(q_view) if q_view.buf is None else q_view
  k_c = el.as_concrete(k_view) if k_view.buf is None else k_view
  v_c = el.as_concrete(v_view) if v_view.buf is None else v_view
  g_c = el.as_concrete(g_arr) if g_arr.buf is None else g_arr
  tq_c = el.as_concrete(el.cast_array(tq_v, elt)) if tq_v is not None else None
  tk_c = el.as_concrete(el.cast_array(tk_v, elt)) if tk_v is not None else None
  tv_c = el.as_concrete(el.cast_array(tv_v, elt)) if tv_v is not None else None
  tdo_c = el.as_concrete(el.cast_array(tdo_v, elt)) if tdo_v is not None else None
  td_c = el.as_concrete(el.cast_array(td_v, elt)) if td_v is not None else None

  def _dual_dot(dim: Expr, a: ArrayVal, ta: ArrayVal | None, b: ArrayVal, tb: ArrayVal | None, idx_a, idx_b, pfx: str):
    acc = Var(f"{pfx}", elt)
    tacc = Var(f"d{pfx}", elt)
    el.mutables.update((acc.uid, tacc.uid))
    el.emit(Assign(acc, zero_c))
    el.emit(Assign(tacc, zero_c))

    def step(k: Expr) -> None:
      av = el.tmp(el.elem(a, idx_a(k)), f"{pfx}a")
      bv = el.tmp(el.elem(b, idx_b(k)), f"{pfx}b")
      el.emit(Assign(acc, ops.prim("add", (acc, ops.prim("mul", (av, bv), elt)), elt)))
      t_sum: Expr | None = None
      if ta is not None:
        t_sum = ops.prim("mul", (el.tmp(el.elem(ta, idx_a(k)), f"{pfx}ta"), bv), elt)
      if tb is not None:
        term = ops.prim("mul", (av, el.tmp(el.elem(tb, idx_b(k)), f"{pfx}tb")), elt)
        t_sum = term if t_sum is None else ops.prim("add", (t_sum, term), elt)
      if t_sum is not None:
        el.emit(Assign(tacc, ops.prim("add", (tacc, t_sum), elt)))

    el.for_range(ZERO, dim, step, name=f"{pfx}k")
    return acc, tacc

  def _score_and_dscore(b_idx, i_e, j_e):
    s_acc, ds_acc = _dual_dot(k_dim, q_c, tq_c, k_c, tk_c, lambda k: (*b_idx, i_e, k), lambda k: (*b_idx, j_e, k), "hs")
    s_val: Expr = ops.prim("mul", (s_acc, scale_c), elt) if scale_c is not None else s_acc
    ds_val: Expr = ops.prim("mul", (ds_acc, scale_c), elt) if scale_c is not None else ds_acc
    cond_v: Expr | None = None
    if mask_fill is not None and (mask_buf is not None or mask_cond is not None):
      c_cl = Cloner({i_m.uid: i_e, j_m.uid: j_e})
      cond_v = el.tmp(
        Load(mask_buf, c_cl.expr(mask_index))
        if (mask_buf is not None and mask_index is not None)
        else c_cl.expr(mask_cond),  # type: ignore[arg-type]
        "hm",
      )
      s_val = ops.select(cond_v, s_val, cast(mask_fill, elt))
      ds_val = ops.select(cond_v, ds_val, zero_c)
    return el.tmp(s_val, "hs_v"), el.tmp(ds_val, "hds_v"), cond_v

  def _ds_and_dds(b_idx, i_e, j_e, p_ij, dp_t, d_i, td_i, cond_v):
    dp_ij, ddp_ij = _dual_dot(
      d_dim, g_c, tdo_c, v_c, tv_c, lambda d: (*b_idx, i_e, d), lambda d: (*b_idx, j_e, d), "hdp"
    )
    diff = el.tmp(ops.prim("sub", (dp_ij, d_i), elt), "hdiff")
    ddiff = el.tmp(ops.prim("sub", (ddp_ij, td_i), elt), "hddiff")
    ds_u = el.tmp(ops.prim("mul", (p_ij, diff), elt), "hdsu")
    dds_u = el.tmp(
      ops.prim("add", (ops.prim("mul", (dp_t, diff), elt), ops.prim("mul", (p_ij, ddiff), elt)), elt),
      "hddsu",
    )
    if cond_v is not None:
      ds_u = el.tmp(ops.select(cond_v, ds_u, zero_c), "hdsu")
      dds_u = el.tmp(ops.select(cond_v, dds_u, zero_c), "hddsu")
    ds_sc = el.tmp(ops.prim("mul", (ds_u, scale_c), elt), "hdss") if scale_c is not None else ds_u
    dds_sc = el.tmp(ops.prim("mul", (dds_u, scale_c), elt), "hddss") if scale_c is not None else dds_u
    return ds_sc, dds_sc

  # 1. O(T) row-wise dlse[b, i] = sum_j P_{ij} * dS_{ij}
  dlse_arr = el.alloc_array(elt, (*batch_shape, m_dim), zero=False, label="fhvp_dlse")

  def dlse_body(idx):
    b_idx, i_e = idx[:-1], idx[-1]
    lse_i = el.tmp(el.elem(lse_arr, (*b_idx, i_e)), "lsei")
    acc = Var("hdlse", elt)
    el.mutables.add(acc.uid)
    el.emit(Assign(acc, zero_c))

    def j_step(jv: Expr) -> None:
      s_v, ds_v, _ = _score_and_dscore(b_idx, i_e, jv)
      p_ij = el.tmp(ops.prim("exp", (ops.prim("sub", (s_v, lse_i), elt),), elt), "hp")
      el.emit(Assign(acc, ops.prim("add", (acc, ops.prim("mul", (p_ij, ds_v), elt)), elt)))

    el.for_range(ZERO, n_dim, j_step, name="hj")
    el.emit(Store(dlse_arr.buf, el.index_expr(dlse_arr, idx), acc))

  el.index_map((*batch_shape, m_dim), dlse_body, ordered=False)
  el.record_store(dlse_arr)

  # 2. Race-free parallel ddQ[b, i, k] over (*batch, M)
  if active_q:
    ddq_arr = el.alloc_array(elt, (*batch_shape, m_dim, k_dim), zero=True, label="fhvp_ddq")

    def ddq_body(idx):
      b_idx, i_e = idx[:-1], idx[-1]
      lse_i = el.tmp(el.elem(lse_arr, (*b_idx, i_e)), "lsei")
      dlse_i = el.tmp(el.elem(dlse_arr, (*b_idx, i_e)), "dlsei")
      d_i = el.tmp(el.elem(d_arr, (*b_idx, i_e)), "di")
      td_i = el.tmp(el.elem(td_c, (*b_idx, i_e)), "tdi") if td_c is not None else zero_c

      def j_step(jv: Expr) -> None:
        s_v, ds_v, cond_v = _score_and_dscore(b_idx, i_e, jv)
        p_ij = el.tmp(ops.prim("exp", (ops.prim("sub", (s_v, lse_i), elt),), elt), "hp")
        dp_t = el.tmp(ops.prim("mul", (p_ij, ops.prim("sub", (ds_v, dlse_i), elt)), elt), "hdpt")
        if cond_v is not None:
          dp_t = el.tmp(ops.select(cond_v, dp_t, zero_c), "hdpt")
        ds_sc, dds_sc = _ds_and_dds(b_idx, i_e, jv, p_ij, dp_t, d_i, td_i, cond_v)

        def k_acc(kv: Expr) -> None:
          pos = el.tmp(el.index_expr(ddq_arr, (*b_idx, i_e, kv)), "qpos")
          kkv = el.tmp(el.elem(k_c, (*b_idx, jv, kv)), "hk")
          inc = ops.prim("mul", (dds_sc, kkv), elt)
          if tk_c is not None:
            tkv = el.tmp(el.elem(tk_c, (*b_idx, jv, kv)), "htk")
            inc = ops.prim("add", (inc, ops.prim("mul", (ds_sc, tkv), elt)), elt)
          el.emit(Store(ddq_arr.buf, pos, ops.prim("add", (Load(ddq_arr.buf, pos), inc), elt)))

        el.for_range(ZERO, k_dim, k_acc, name="hqk")

      el.for_range(ZERO, n_dim, j_step, name="hqj")

    el.index_map((*batch_shape, m_dim), ddq_body, ordered=False)
    el.record_store(ddq_arr)
    jvp.bind_array(el, dq_arr, ddq_arr)

  # 3. Race-free parallel ddK[b, j, k] and ddV[b, j, d] over (*batch, N)
  if active_k or active_v:
    ddk_arr = el.alloc_array(elt, (*batch_shape, n_dim, k_dim), zero=True, label="fhvp_ddk") if active_k else None
    ddv_arr = el.alloc_array(elt, (*batch_shape, n_dim, d_dim), zero=True, label="fhvp_ddv") if active_v else None

    def ddkv_body(idx):
      b_idx, j_e = idx[:-1], idx[-1]

      def i_step(iv: Expr) -> None:
        lse_i = el.tmp(el.elem(lse_arr, (*b_idx, iv)), "lsei")
        dlse_i = el.tmp(el.elem(dlse_arr, (*b_idx, iv)), "dlsei")
        d_i = el.tmp(el.elem(d_arr, (*b_idx, iv)), "di")
        td_i = el.tmp(el.elem(td_c, (*b_idx, iv)), "tdi") if td_c is not None else zero_c
        s_v, ds_v, cond_v = _score_and_dscore(b_idx, iv, j_e)
        p_ij = el.tmp(ops.prim("exp", (ops.prim("sub", (s_v, lse_i), elt),), elt), "hp")
        dp_t = el.tmp(ops.prim("mul", (p_ij, ops.prim("sub", (ds_v, dlse_i), elt)), elt), "hdpt")
        if cond_v is not None:
          dp_t = el.tmp(ops.select(cond_v, dp_t, zero_c), "hdpt")

        if ddv_arr is not None:

          def d_acc(dv: Expr) -> None:
            pos = el.tmp(el.index_expr(ddv_arr, (*b_idx, j_e, dv)), "vpos")
            dov = el.tmp(el.elem(g_c, (*b_idx, iv, dv)), "hdo")
            inc = ops.prim("mul", (dp_t, dov), elt)
            if tdo_c is not None:
              tdov = el.tmp(el.elem(tdo_c, (*b_idx, iv, dv)), "htdo")
              inc = ops.prim("add", (inc, ops.prim("mul", (p_ij, tdov), elt)), elt)
            el.emit(Store(ddv_arr.buf, pos, ops.prim("add", (Load(ddv_arr.buf, pos), inc), elt)))

          el.for_range(ZERO, d_dim, d_acc, name="hvd")

        if ddk_arr is not None:
          ds_sc, dds_sc = _ds_and_dds(b_idx, iv, j_e, p_ij, dp_t, d_i, td_i, cond_v)

          def k_acc(kv: Expr) -> None:
            pos = el.tmp(el.index_expr(ddk_arr, (*b_idx, j_e, kv)), "kpos")
            qv = el.tmp(el.elem(q_c, (*b_idx, iv, kv)), "hq")
            inc = ops.prim("mul", (dds_sc, qv), elt)
            if tq_c is not None:
              tqv = el.tmp(el.elem(tq_c, (*b_idx, iv, kv)), "htq")
              inc = ops.prim("add", (inc, ops.prim("mul", (ds_sc, tqv), elt)), elt)
            el.emit(Store(ddk_arr.buf, pos, ops.prim("add", (Load(ddk_arr.buf, pos), inc), elt)))

          el.for_range(ZERO, k_dim, k_acc, name="hkk")

      el.for_range(ZERO, m_dim, i_step, name="hki")

    el.index_map((*batch_shape, n_dim), ddkv_body, ordered=False)
    if ddk_arr is not None:
      el.record_store(ddk_arr)
      jvp.bind_array(el, dk_arr, ddk_arr)
    if ddv_arr is not None:
      el.record_store(ddv_arr)
      jvp.bind_array(el, dv_arr, ddv_arr)


def _bwd_ipa_attn(tape, el, node, g: ArrayVal) -> None:
  """Law 2 D_i-recomputed backward for 3D distance-biased IPA attention (ZERO N x N saved)."""
  (
    q_orig,
    k_orig,
    v_orig,
    xq_orig,
    xk_orig,
    b_orig,
    q_c,
    k_c,
    v_c,
    xq_c,
    xk_c,
    b_c,
    o_out,
    lse_arr,
    scale_c,
    gamma_c,
    act_q,
    act_k,
    act_v,
    act_xq,
    act_xk,
    act_b,
  ) = node.info[1]
  for arr in (q_c, k_c, v_c, xq_c, xk_c, o_out, lse_arr, b_c):
    if arr is not None:
      tape.stale(el, node, arr)

  elt: ScalarType = q_c.elt
  if g.buf is None or not g.contig:
    g = el.as_concrete(g)
  batch_shape = q_c.shape[:-2]
  m_dim, k_dim = q_c.shape[-2], q_c.shape[-1]
  n_dim, d_dim = k_c.shape[-2], v_c.shape[-1]
  c_dim = xq_c.shape[-1]

  d_arr = emit_row_dot(el, g, o_out)

  dq_arr = el.alloc_array(elt, (*batch_shape, m_dim, k_dim), zero=True, label="ipa_dq")
  dk_arr = el.alloc_array(elt, (*batch_shape, n_dim, k_dim), zero=True, label="ipa_dk")
  dv_arr = el.alloc_array(elt, (*batch_shape, n_dim, d_dim), zero=True, label="ipa_dv")
  dxq_arr = el.alloc_array(elt, (*batch_shape, m_dim, c_dim), zero=True, label="ipa_dxq") if act_xq else None
  dxk_arr = el.alloc_array(elt, (*batch_shape, n_dim, c_dim), zero=True, label="ipa_dxk") if act_xk else None
  db_arr = el.alloc_array(elt, (*batch_shape, m_dim, n_dim), zero=True, label="ipa_db") if act_b else None

  tile_shape_all = (*batch_shape, n_dim) if batch_shape else (n_dim,)
  t_shape: tuple[Expr | None, ...] = (*(ONE,) * len(batch_shape), None) if batch_shape else (n_dim,)
  origin = tuple(Var("ibo", I) for _ in tile_shape_all)
  extent = tuple(Var("ibe", I) for _ in tile_shape_all)
  b_vars = origin[:-1] if batch_shape else ()

  q_st = _stage_from_array(el, q_c, b_vars, "ibq")
  k_st = _stage_from_array(el, k_c, b_vars, "ibk")
  v_st = _stage_from_array(el, v_c, b_vars, "ibv")
  do_st = _stage_from_array(el, g, b_vars, "ibdo")
  xq_st = _stage_from_broadcast_array(el, xq_c, b_vars, batch_shape, "ibxq")
  xk_st = _stage_from_broadcast_array(el, xk_c, b_vars, batch_shape, "ibxk")
  bias_st = _stage_from_broadcast_array(el, b_c, b_vars, batch_shape, "ibbias") if b_c is not None else None

  body: list[Stmt] = []
  scope = Scope("loop")
  zero_c = Const(0.0, elt)
  neg2_gamma = ops.prim("mul", (Const(-2.0, elt), gamma_c), elt)

  j_lp = Var("ibj", I)
  j_blk: list[Stmt] = []
  i_lp = Var("ibi", I)
  i_blk: list[Stmt] = []

  s_acc = emit_stage_dot(i_blk, k_dim, q_st, i_lp, k_st, j_lp, elt, "ibs", _inline_stage)

  c_lp = Var("ibc", I)
  sq_acc = Var("ibsq", elt)
  i_blk.append(Assign(sq_acc, zero_c))
  c_blk: list[Stmt] = []
  xqv = _inline_stage(xq_st, (i_lp, c_lp), c_blk)
  xkv = _inline_stage(xk_st, (j_lp, c_lp), c_blk)
  cdf = Var("ibcdf", elt)
  c_blk.append(Assign(cdf, ops.prim("sub", (xqv, xkv), elt)))
  c_blk.append(Assign(sq_acc, ops.prim("add", (sq_acc, ops.prim("mul", (cdf, cdf), elt)), elt)))
  i_blk.append(ForRange(c_lp, ZERO, c_dim, ONE, c_blk, Scope("loop"), simd=True, reduction=("add", [sq_acc])))

  s_eff: Expr = ops.prim("sub", (ops.prim("mul", (s_acc, scale_c), elt), ops.prim("mul", (gamma_c, sq_acc), elt)), elt)
  if bias_st is not None:
    s_eff = ops.prim("add", (s_eff, cast(_inline_stage(bias_st, (i_lp, j_lp), i_blk), elt)), elt)

  row_i = row_major_index((*b_vars, i_lp), (*batch_shape, m_dim))
  row_j = row_major_index((*b_vars, j_lp), (*batch_shape, n_dim))
  lse_i = Load(lse_arr.buf, iadd(lse_arr.offset, row_i))
  d_i = Load(d_arr.buf, iadd(d_arr.offset, row_i))
  p_ij = Var("ibp", elt)
  i_blk.append(Assign(p_ij, ops.prim("exp", (ops.prim("sub", (s_eff, lse_i), elt),), elt)))

  dp_acc = emit_stage_dot(i_blk, d_dim, do_st, i_lp, v_st, j_lp, elt, "ibdp", _inline_stage)

  ds_u = Var("ibds_u", elt)
  i_blk.append(Assign(ds_u, ops.prim("mul", (p_ij, ops.prim("sub", (dp_acc, d_i), elt)), elt)))
  if db_arr is not None:
    i_blk.append(Store(db_arr.buf, iadd(imul(row_i, n_dim), j_lp), ds_u))
  ds_ij = Var("ibds", elt)
  i_blk.append(Assign(ds_ij, ops.prim("mul", (ds_u, scale_c), elt)))

  if act_v:
    emit_stage_axpy(i_blk, d_dim, dv_arr, row_j, do_st, i_lp, p_ij, elt, "idv", _inline_stage)
  if act_k or act_q:
    emit_stage_axpy_pair(
      i_blk, k_dim, dq_arr, row_i, dk_arr, row_j, q_st, i_lp, k_st, j_lp, ds_ij, elt, "idk", act_q, act_k, _inline_stage
    )

  if act_xq or act_xk:
    dc_coef = Var("idc_coef", elt)
    i_blk.append(Assign(dc_coef, ops.prim("mul", (neg2_gamma, ds_u), elt)))
    dxq_base = Var("idxq_b", I)
    dxk_base = Var("idxk_b", I)
    i_blk.append(Assign(dxq_base, imul(row_i, c_dim)))
    i_blk.append(Assign(dxk_base, imul(row_j, c_dim)))
    dc_c = Var("idcc", I)
    dc_blk: list[Stmt] = []
    xqv2 = _inline_stage(xq_st, (i_lp, dc_c), dc_blk)
    xkv2 = _inline_stage(xk_st, (j_lp, dc_c), dc_blk)
    gc = Var("ibgc", elt)
    dc_blk.append(Assign(gc, ops.prim("mul", (dc_coef, ops.prim("sub", (xqv2, xkv2), elt)), elt)))
    if dxq_arr is not None:
      pos_q = iadd(dxq_base, dc_c)
      dc_blk.append(Store(dxq_arr.buf, pos_q, ops.prim("add", (Load(dxq_arr.buf, pos_q), gc), elt)))
    if dxk_arr is not None:
      pos_k = iadd(dxk_base, dc_c)
      dc_blk.append(Store(dxk_arr.buf, pos_k, ops.prim("sub", (Load(dxk_arr.buf, pos_k), gc), elt)))
    i_blk.append(ForRange(dc_c, ZERO, c_dim, ONE, dc_blk, Scope("loop"), simd=True))

  j_blk.append(ForRange(i_lp, ZERO, m_dim, ONE, i_blk, Scope("loop")))
  body.append(ForRange(j_lp, ZERO, n_dim, ONE, j_blk, Scope("loop")))
  body.append(ReleaseScope(scope))

  out_bufs: dict[str, Var] = {"dq": dq_arr.buf, "dk": dk_arr.buf, "dv": dv_arr.buf}
  if dxq_arr is not None:
    out_bufs["dxq"] = dxq_arr.buf
  if dxk_arr is not None:
    out_bufs["dxk"] = dxk_arr.buf
  if db_arr is not None:
    out_bufs["db"] = db_arr.buf
  stages: dict[str, TileStage] = {"q": q_st, "k": k_st, "v": v_st, "do": do_st, "xq": xq_st, "xk": xk_st}
  if bias_st is not None:
    stages["bias"] = bias_st
  aux_exprs: dict[str, Expr] = {
    "lse_buf": lse_arr.buf,
    "lse_offset": lse_arr.offset,
    "d_buf": d_arr.buf,
    "d_offset": d_arr.offset,
    "active_q": Const(1 if act_q else 0, I),
    "active_k": Const(1 if act_k else 0, I),
    "active_v": Const(1 if act_v else 0, I),
    "active_b": Const(1 if act_b else 0, I),
    "bias_sign": Const(1.0, elt),
    "ipa_gamma": gamma_c,
    "ipa_c_dim": c_dim,
    "active_xq": Const(1 if act_xq else 0, I),
    "active_xk": Const(1 if act_xk else 0, I),
  }
  plan = MonoidalTilePlan(
    kind="flash_monoid_bwd",
    elt=elt,
    batch_shape=batch_shape,
    batch_index=b_vars,
    m_dim=m_dim,
    n_dim=n_dim,
    k_dim=k_dim,
    d_dim=d_dim,
    stages=stages,
    score_op="dot",
    score_scale=scale_c,
    out_bufs=out_bufs,
    aux_exprs=aux_exprs,
  )
  el.emit(
    IndexTile(
      shape=tile_shape_all,
      tile_shape=t_shape,
      origin=origin,
      extent=extent,
      stages=[],
      body=body,
      scope=scope,
      level="shared",
      parallel=True,
      loc=el.loc(),
      monoidal_tile=plan,
    )
  )
  for arr in (dq_arr, dk_arr, dv_arr, dxq_arr, dxk_arr, db_arr):
    if arr is not None:
      el.record_store(arr)

  if act_q:
    tape.add(el, q_orig, dq_arr)
  if act_k:
    tape.add(el, k_orig, dk_arr)
  if act_v:
    tape.add(el, v_orig, dv_arr)
  if act_xq and dxq_arr is not None:
    tape.add(el, xq_orig, _reduce_broadcast_grad(el, dxq_arr, xq_orig))
  if act_xk and dxk_arr is not None:
    tape.add(el, xk_orig, _reduce_broadcast_grad(el, dxk_arr, xk_orig))
  if act_b and db_arr is not None and b_orig is not None:
    tape.add(el, b_orig, _reduce_broadcast_grad(el, db_arr, b_orig))


def _bwd_cce(tape, el, node, g: ArrayVal) -> None:
  """Law 2 Cut Cross-Entropy rematerialized backward:
  reads only (H, W, targets, m, s, g_diff) with zero M x V logits saved."""
  h_arr, w_arr = node.inputs
  m_out, s_out, target_arr, active_h, active_w = node.info[1]
  tape.stale(el, node, h_arr)
  tape.stale(el, node, w_arr)
  tape.stale(el, node, m_out)
  tape.stale(el, node, s_out)
  tape.stale(el, node, target_arr)

  elt: ScalarType = h_arr.elt
  m_dim, k_dim = h_arr.shape
  n_dim = w_arr.shape[1]
  if isinstance(g, ArrayVal):
    if g.buf is None or not g.contig:
      g = el.as_concrete(g)
  else:
    g = el.as_concrete(el.broadcast_to(el.as_array(g), (m_dim,)))
  if target_arr.buf is None or not target_arr.contig:
    target_arr = el.as_concrete(target_arr)

  # Read m and s directly inside cce_bwd (m + log(s)) without a standalone lse kernel
  m_1d = el.reshape(m_out, (m_dim,), checked=False)
  if m_1d.buf is None or not m_1d.contig:
    m_1d = el.as_concrete(m_1d)
  if s_out.buf is None or not s_out.contig:
    s_out = el.as_concrete(s_out)

  dh_arr = el.alloc_array(elt, (m_dim, k_dim), zero=True, label="dh")
  dw_arr = el.alloc_array(elt, (k_dim, n_dim), zero=True, label="dw")

  h_st = _stage_from_array(el, h_arr, (), "ch")
  w_st = _stage_from_array(el, w_arr, (), "cw", transposed_last2=True)  # indexed as (v, k) -> W[k, v]

  # CPU fallback: IndexTile over (n_dim,) sequential on outer so dH has zero races,
  # while GPU runs MonoidalTilePlan(kind="cce_bwd") with parallel vocab tiles + atomicAdd(dH)!
  origin = (Var("cbo", I),)
  extent = (Var("cbe", I),)
  body: list[Stmt] = []
  scope = Scope("loop")
  zero_c = Const(0.0, elt)
  one_c = Const(1.0, elt)

  v_lp = Var("cbv", I)
  v_blk: list[Stmt] = []
  i_lp = Var("cbi", I)
  i_blk: list[Stmt] = []

  # logit = dot(H[i], W[:, v])
  dot_acc = emit_stage_dot(i_blk, k_dim, h_st, i_lp, w_st, v_lp, elt, "cbdot", _inline_stage)

  m_i = Load(m_1d.buf, iadd(m_1d.offset, i_lp))
  s_i = Load(s_out.buf, iadd(s_out.offset, i_lp))
  p_iv = Var("cbp", elt)
  i_blk.append(Assign(p_iv, ops.prim("div", (ops.prim("exp", (ops.prim("sub", (dot_acc, m_i), elt),), elt), s_i), elt)))

  # target_i (handle negative index wraparound!)
  t_raw = Var("cbt_r", I)
  i_blk.append(Assign(t_raw, cast(Load(target_arr.buf, iadd(target_arr.offset, i_lp)), I)))
  t_i = Var("cbt", I)
  i_blk.append(Assign(t_i, ops.select(cmp("lt", t_raw, ZERO), iadd(t_raw, n_dim), t_raw)))
  is_tgt = cmp("eq", v_lp, t_i)
  g_i = Load(g.buf, iadd(g.offset, i_lp))
  # d/d(logit) of (picked - lse) = g_i * (1_{v == y_i} - p_iv)
  dlog = Var("cbdlog", elt)
  i_blk.append(
    Assign(dlog, ops.prim("mul", (g_i, ops.prim("sub", (ops.select(is_tgt, one_c, zero_c), p_iv), elt)), elt))
  )

  k2 = Var("cbk2", I)
  k2_blk: list[Stmt] = []
  if active_w:
    hv2 = _inline_stage(h_st, (i_lp, k2), k2_blk)
    dw_pos = iadd(imul(k2, n_dim), v_lp)
    k2_blk.append(
      Store(dw_arr.buf, dw_pos, ops.prim("add", (Load(dw_arr.buf, dw_pos), ops.prim("mul", (dlog, hv2), elt)), elt))
    )
  if active_h:
    wv2 = _inline_stage(w_st, (v_lp, k2), k2_blk)
    dh_pos = iadd(imul(i_lp, k_dim), k2)
    k2_blk.append(
      Store(dh_arr.buf, dh_pos, ops.prim("add", (Load(dh_arr.buf, dh_pos), ops.prim("mul", (dlog, wv2), elt)), elt))
    )
  i_blk.append(ForRange(k2, ZERO, k_dim, ONE, k2_blk, Scope("loop"), simd=True))

  v_blk.append(ForRange(i_lp, ZERO, m_dim, ONE, i_blk, Scope("loop")))
  body.append(ForRange(v_lp, ZERO, n_dim, ONE, v_blk, Scope("loop")))
  body.append(ReleaseScope(scope))

  out_bufs: dict[str, Var] = {}
  if active_h:
    out_bufs["dh"] = dh_arr.buf
  if active_w:
    out_bufs["dw"] = dw_arr.buf
  plan = MonoidalTilePlan(
    kind="cce_bwd",
    elt=elt,
    batch_shape=(),
    batch_index=(),
    m_dim=m_dim,
    n_dim=n_dim,
    k_dim=k_dim,
    stages={"h": h_st, "w": w_st},
    out_bufs=out_bufs,
    aux_exprs={
      "m_buf": m_1d.buf,
      "m_offset": m_1d.offset,
      "l_buf": s_out.buf,
      "l_offset": s_out.offset,
      "g_buf": g.buf,
      "g_offset": g.offset,
      "target_buf": target_arr.buf,
      "target_offset": target_arr.offset,
      "active_h": Const(1 if active_h else 0, I),
      "active_w": Const(1 if active_w else 0, I),
    },
  )
  el.emit(
    IndexTile(
      shape=(n_dim,),
      tile_shape=(n_dim,),
      origin=origin,
      extent=extent,
      stages=[],
      body=body,
      scope=scope,
      level="shared",
      parallel=True,
      loc=el.loc(),
      monoidal_tile=plan,
    )
  )
  el.record_store(dh_arr)
  el.record_store(dw_arr)
  if active_h:
    tape.add(el, h_arr, dh_arr)
  if active_w:
    tape.add(el, w_arr, dw_arr)


# ---------------------------------------------------------------------------
# General Ephemeral-Pairwise Rematerialized VJP (Law 2 Generalization)
# ---------------------------------------------------------------------------


def _stage_from_any_broadcast(
  el, arr: ArrayVal, batch_vars: tuple[Var, ...], batch_shape: tuple[Expr, ...], prefix: str
) -> TileStage:
  """Build a 2D ``TileStage`` indexed by ``(r, c)`` over any broadcastable array of rank ``0..len(batch)+2``."""
  if arr.rank >= 2:
    return _stage_from_broadcast_array(el, arr, batch_vars, batch_shape, prefix)
  r_var = Var(f"{prefix}_r", I)
  c_var = Var(f"{prefix}_c", I)
  if arr.rank == 1:
    dim = arr.shape[0]
    if isinstance(dim, Const) and int(dim.value) == 1:
      c_coord: Expr = ZERO
    elif isinstance(dim, Const) and int(dim.value) > 1:
      c_coord = c_var
    else:
      c_coord = ops.select(cmp("eq", dim, ONE), ZERO, c_var)
    coords: tuple[Expr, ...] = (c_coord,)
    st_shape: tuple[Expr, ...] = (ONE, arr.shape[0])
  else:
    coords = ()
    st_shape = (ONE, ONE)
  st_body: list[Stmt] = []
  st_scope = Scope("stage")
  with el.in_block(st_body, st_scope, loop=True):
    val = el.elem(arr, coords)
  return TileStage(Var(f"st_{prefix}", BufType(arr.elt)), st_shape, (r_var, c_var), st_body, val, st_scope)


@dataclass
class _PairwiseScoreSpec:
  """Matched pairwise score producer ``S_0(*batch, M, N) = reduce_k phi(Q[b.., i, k], K[b.., j, k])``."""

  kind: str  # "dot" | "pairwise_reduce"
  q_view: ArrayVal  # (*batch, M, K)
  k_view: ArrayVal  # (*batch, N, K)
  q_orig: ArrayVal
  k_orig: ArrayVal
  k_transposed: bool
  s0_val: ArrayVal  # (*batch, M, N)
  node_idxs: list[int]
  feature_ew_nodes: list  # ordered elementwise nodes computing phi(q_k, k_k) for "pairwise_reduce"
  q_exp_val: ArrayVal | None = None
  k_exp_val: ArrayVal | None = None


def _is_pure_scalar_ew_node(el, nd) -> bool:
  """Return True if tape ``elementwise`` node ``nd`` has a pure scalar function."""
  if nd.kind != "elementwise":
    return False
  _active, fn, _elt, _cost = nd.info
  probes = [Var("ep", x.elt if isinstance(x, ArrayVal) else x.type) for x in nd.inputs]
  try:
    with el.trial():
      res = fn(*probes)
    return isinstance(res, Expr) and not isinstance(res.type, BufType)
  except Exception:  # noqa: BLE001
    return False


def _match_pairwise_score_producer(el, nodes, prod_by_id, prod_by_buf, idx: int) -> _PairwiseScoreSpec | None:
  """Match either 2D/batched matmul OR general pairwise feature reduction
  ``reduce('add', axis=-1, phi(Q_exp(*batch, M, 1, K), K_exp(*batch, 1, N, K)))``."""
  mm = _match_batched_matmul(el, nodes, prod_by_id, idx)
  if mm is not None:
    q_view, kt_view, mm_idxs = mm
    mm_first = nodes[mm_idxs[0]]
    q_orig, kt_orig = mm_first.inputs[0], mm_first.inputs[1]
    if not (isinstance(q_orig, ArrayVal) and isinstance(kt_orig, ArrayVal)):
      return None
    perm = tuple(range(kt_view.rank - 2)) + (kt_view.rank - 1, kt_view.rank - 2)
    k_view = el.transpose(kt_view, perm)
    if q_view.rank != k_view.rank or q_view.rank < 2:
      return None
    return _PairwiseScoreSpec(
      kind="dot",
      q_view=q_view,
      k_view=k_view,
      q_orig=q_orig,
      k_orig=kt_orig,
      k_transposed=True,
      s0_val=nodes[idx].out,
      node_idxs=mm_idxs,
      feature_ew_nodes=[],
    )

  nd = nodes[idx]
  if nd.kind != "reduce":
    return None
  r_op, r_ax, r_kd, r_act_a, r_act_i = nd.info
  if r_op != "add" or r_kd or not r_act_a or r_act_i:
    return None
  feat_val = nd.inputs[0]
  if not isinstance(feat_val, ArrayVal) or feat_val.rank < 3:
    return None
  ax = _axis_int(el, r_ax, feat_val.rank)
  if ax != feat_val.rank - 1:
    return None

  # Walk backward through pure elementwise DAG on shape (*batch, M, N, K) to locate (q_exp, k_exp)
  feat_idx = prod_by_id.get(id(feat_val))
  if feat_idx is None:
    return None
  ew_set: set[int] = set()
  q_exp: ArrayVal | None = None
  k_exp: ArrayVal | None = None
  stack = [feat_idx]
  while stack:
    ci = stack.pop()
    if ci in ew_set:
      continue
    cnd = nodes[ci]
    if not _is_pure_scalar_ew_node(el, cnd):
      return None
    if not isinstance(cnd.out, ArrayVal) or cnd.out.rank != feat_val.rank:
      return None
    ew_set.add(ci)
    for inp in cnd.inputs:
      if isinstance(inp, ArrayVal):
        pi = prod_by_id.get(id(inp))
        if (
          pi is not None
          and nodes[pi].kind == "elementwise"
          and isinstance(nodes[pi].out, ArrayVal)
          and nodes[pi].out.rank == feat_val.rank
        ):
          stack.append(pi)
          continue
        # Leaf array: must be either q_exp (shape[-2]==1) or k_exp (shape[-3]==1)
        if inp.rank != feat_val.rank or inp.buf is None or inp.strides is None:
          return None
        is_q = isinstance(inp.shape[-2], Const) and int(inp.shape[-2].value) == 1
        is_k = isinstance(inp.shape[-3], Const) and int(inp.shape[-3].value) == 1
        if is_q and not is_k:
          if q_exp is not None and not _same_val(q_exp, inp):
            return None
          q_exp = inp
        elif is_k and not is_q:
          if k_exp is not None and not _same_val(k_exp, inp):
            return None
          k_exp = inp
        else:
          return None
      elif not isinstance(inp, Expr):
        return None
  if q_exp is None or k_exp is None or len(ew_set) > 12:
    return None

  q_view = ArrayVal(
    q_exp.elt,
    (*q_exp.shape[:-2], q_exp.shape[-1]),
    buf=q_exp.buf,
    offset=q_exp.offset,
    strides=(*q_exp.strides[:-2], q_exp.strides[-1]),
    roots=q_exp.roots,
    contig=False,
  )
  q_view.inj = q_exp.inj
  k_view = ArrayVal(
    k_exp.elt,
    (*k_exp.shape[:-3], k_exp.shape[-2], k_exp.shape[-1]),
    buf=k_exp.buf,
    offset=k_exp.offset,
    strides=(*k_exp.strides[:-3], k_exp.strides[-2], k_exp.strides[-1]),
    roots=k_exp.roots,
    contig=False,
  )
  k_view.inj = k_exp.inj
  ordered_ew = sorted(ew_set)
  return _PairwiseScoreSpec(
    kind="pairwise_reduce",
    q_view=q_view,
    k_view=k_view,
    q_orig=q_exp,
    k_orig=k_exp,
    k_transposed=False,
    s0_val=nd.out,
    node_idxs=[*ordered_ew, idx],
    feature_ew_nodes=[nodes[i] for i in ordered_ew],
    q_exp_val=q_exp,
    k_exp_val=k_exp,
  )


def _trace_score_ew_dag(
  el,
  nodes,
  prod_by_id,
  prod_by_buf,
  end_val: ArrayVal,
) -> tuple[_PairwiseScoreSpec, list[int], list, list] | None:
  """Trace backwards from ``end_val`` (*batch, M, N) through 0+ pure scalar ``elementwise`` /
  ``alias`` nodes to a unique :class:`_PairwiseScoreSpec` producer ``S_0``.
  Returns ``(spec, ew_node_idxs, ew_nodes_topo, ext_inputs)`` or ``None``."""
  start_idx = prod_by_id.get(id(end_val))
  if start_idx is None and end_val.buf is not None:
    start_idx = prod_by_buf.get(end_val.buf.uid)
  if start_idx is None:
    return None
  real_start = _unwrap_alias(start_idx, nodes, prod_by_id)
  alias_trail: list[int] = [start_idx] if start_idx != real_start else []

  # Fast check: end_val is S_0 directly
  direct = _match_pairwise_score_producer(el, nodes, prod_by_id, prod_by_buf, real_start)
  if direct is not None:
    return direct, alias_trail, [], []

  # Walk backward through pure elementwise DAG of rank == end_val.rank
  rank = end_val.rank
  visited: set[int] = set()
  ew_idxs: set[int] = set()
  ext_inputs: list = []
  ext_seen: set[int] = set()
  found_spec: _PairwiseScoreSpec | None = None
  found_s0_idx: int | None = None

  def _add_ext(obj) -> None:
    if id(obj) not in ext_seen:
      ext_seen.add(id(obj))
      ext_inputs.append(obj)

  stack = [real_start]
  while stack:
    ci = stack.pop()
    if ci in visited:
      continue
    visited.add(ci)
    cnd = nodes[ci]
    if cnd.kind == "alias":
      ew_idxs.add(ci)
      inp = cnd.inputs[0]
      pi = prod_by_id.get(id(inp))
      if pi is None and isinstance(inp, ArrayVal) and inp.buf is not None:
        pi = prod_by_buf.get(inp.buf.uid)
      if pi is None:
        return None
      stack.append(pi)
      continue
    if not _is_pure_scalar_ew_node(el, cnd):
      return None
    if not isinstance(cnd.out, ArrayVal) or cnd.out.rank != rank:
      return None
    ew_idxs.add(ci)
    for inp in cnd.inputs:
      if isinstance(inp, ArrayVal):
        pi = prod_by_id.get(id(inp))
        if pi is None and inp.buf is not None:
          pi = prod_by_buf.get(inp.buf.uid)
        if pi is not None:
          pi_real = _unwrap_alias(pi, nodes, prod_by_id)
          if found_s0_idx is not None and pi_real == found_s0_idx:
            if pi != pi_real:
              ew_idxs.add(pi)
            continue
          cand_spec = _match_pairwise_score_producer(el, nodes, prod_by_id, prod_by_buf, pi_real)
          if cand_spec is not None:
            if found_spec is not None and found_s0_idx != pi_real:
              return None
            found_spec = cand_spec
            found_s0_idx = pi_real
            if pi != pi_real:
              ew_idxs.add(pi)
            continue
          if (
            nodes[pi_real].kind == "elementwise"
            and isinstance(nodes[pi_real].out, ArrayVal)
            and nodes[pi_real].out.rank == rank
            and not (isinstance(nodes[pi_real].out.shape[-1], Const) and int(nodes[pi_real].out.shape[-1].value) == 1)
          ):
            stack.append(pi)
            continue
        # External broadcastable ArrayVal input (e.g. mask, ALiBi bias, norm_q, norm_k)
        if inp.rank > rank:
          return None
        _add_ext(inp)
      elif isinstance(inp, Expr):
        _add_ext(inp)
      else:
        return None

  if found_spec is None or len(ew_idxs) > 24:
    return None
  all_ew_idxs = sorted(ew_idxs | set(alias_trail))
  ew_nodes_topo = [nodes[i] for i in all_ew_idxs if nodes[i].kind == "elementwise"]
  return found_spec, all_ew_idxs, ew_nodes_topo, ext_inputs


def _replay_and_backprop_scalar_dag(
  el,
  ew_nodes: list,
  seed_env: dict[int, Var],  # id(val) -> scalar leaf Var
  seed_vals: list[tuple[Any, Var]],  # (val_obj, leaf Var) for _same_val fallback
  leaf_tags: dict[int, str],  # leaf_var.uid -> tag key
  dst_blk: list[Stmt],
  scope: Scope,
  elt: ScalarType,
  seed_cotangent_fn: Callable[[Expr], Expr],
) -> tuple[Expr, dict[str, Expr]]:
  """Replay a topological list of pure scalar ``elementwise`` tape nodes in ``dst_blk``
  and differentiate backwards to every tagged leaf via Parakeet's own :func:`derivatives.backprop`."""
  env: dict[int, Expr] = dict(seed_env)
  local_defs: dict[int, Expr] = {}

  def _lookup(inp):
    if id(inp) in env:
      return env[id(inp)]
    for obj, lv in seed_vals:
      if _same_val(obj, inp):
        return lv
    return inp

  with el.in_block(dst_blk, scope, loop=True):
    last_v: Expr | None = None
    for nd in ew_nodes:
      _act, fn, _elt, _cost = nd.info
      args = [_lookup(inp) for inp in nd.inputs]
      n_before = len(dst_blk)
      res_e = fn(*args)
      for st in dst_blk[n_before:]:
        if isinstance(st, Assign):
          local_defs[st.var.uid] = st.value
      out_v = Var("ep_v", res_e.type)
      dst_blk.append(Assign(out_v, res_e))
      local_defs[out_v.uid] = res_e
      env[id(nd.out)] = out_v
      last_v = out_v

    if last_v is None:
      # Empty chain: first seed var is the final value
      last_v = next(iter(seed_env.values()))

    cot = seed_cotangent_fn(last_v)
    tag_parts: dict[str, list[Expr]] = {tag: [] for tag in leaf_tags.values()}

    def _on_var(v: Var, adj: Expr):
      tag = leaf_tags.get(v.uid)
      if tag is not None:
        tag_parts[tag].append(adj)
        return None
      return local_defs.get(v.uid)

    sym_backprop(el, last_v, cot, _on_var, lambda _ld, _adj: None)

  adjs: dict[str, Expr] = {}
  for tag, parts in tag_parts.items():
    if not parts:
      adjs[tag] = Const(0.0, elt)
    else:
      acc = cast(parts[0], elt)
      for p in parts[1:]:
        acc = ops.prim("add", (acc, cast(p, elt)), elt)
      adjs[tag] = acc
  return last_v, adjs


def _emit_pairwise_score_fwd_and_bwd(
  el,
  spec: _PairwiseScoreSpec,
  q_st: TileStage,
  k_st: TileStage,
  i_lp: Var,
  j_lp: Var,
  k_dim: Expr,
  elt: ScalarType,
  i_blk: list[Stmt],
  scope: Scope,
) -> Var:
  """Emit the forward scalar score ``s_0(i, j)`` into ``i_blk``."""
  if spec.kind == "dot":
    return emit_stage_dot(i_blk, k_dim, q_st, i_lp, k_st, j_lp, elt, "eps", _inline_stage)
  zero_c = Const(0.0, elt)
  s_acc = Var("eps", elt)
  el.mutables.add(s_acc.uid)
  i_blk.append(Assign(s_acc, zero_c))
  k_lp = Var("epk", I)
  k_blk: list[Stmt] = []
  qv = _inline_stage(q_st, (i_lp, k_lp), k_blk)
  kv = _inline_stage(k_st, (j_lp, k_lp), k_blk)
  ql = Var("epql", qv.type)
  kl = Var("epkl", kv.type)
  k_blk.append(Assign(ql, qv))
  k_blk.append(Assign(kl, kv))
  assert spec.q_exp_val is not None and spec.k_exp_val is not None
  env: dict[int, Expr] = {id(spec.q_exp_val): ql, id(spec.k_exp_val): kl}
  with el.in_block(k_blk, scope, loop=True):
    last_e: Expr = zero_c
    for nd in spec.feature_ew_nodes:
      _act, fn, _elt, _cost = nd.info
      args = []
      for inp in nd.inputs:
        if id(inp) in env:
          args.append(env[id(inp)])
        elif _same_val(inp, spec.q_exp_val):
          args.append(ql)
        elif _same_val(inp, spec.k_exp_val):
          args.append(kl)
        else:
          args.append(inp)
      r = fn(*args)
      rv = Var("epft", r.type)
      k_blk.append(Assign(rv, r))
      env[id(nd.out)] = rv
      last_e = rv
  k_blk.append(Assign(s_acc, ops.prim("add", (s_acc, cast(last_e, elt)), elt)))
  i_blk.append(ForRange(k_lp, ZERO, k_dim, ONE, k_blk, Scope("loop"), simd=True, reduction=("add", [s_acc])))
  return s_acc


_EPHEMERAL_TILE_M = 32
_EPHEMERAL_TILE_N = 32


def _emit_pairwise_score_grad_accum(
  el,
  spec: _PairwiseScoreSpec,
  q_st: TileStage,
  k_st: TileStage,
  dq_arr: ArrayVal | None,
  dk_arr: ArrayVal | None,
  row_i: Expr,
  row_j: Expr,
  i_lp: Var,
  j_lp: Var,
  k_dim: Expr,
  ds0: Var,
  elt: ScalarType,
  active_q: bool,
  active_k: bool,
  i_blk: list[Stmt],
  scope: Scope,
) -> None:
  """Accumulate ``dS_0`` back into ``dq_arr[row_i, :]`` and/or ``dk_arr[row_j, :]``
  using Parakeet's own :func:`derivatives.backprop` on the pairwise feature kernel."""
  if not (active_q or active_k):
    return
  if spec.kind == "dot":
    if active_q and active_k:
      assert dq_arr is not None and dk_arr is not None
      emit_stage_axpy_pair(
        i_blk,
        k_dim,
        dq_arr,
        row_i,
        dk_arr,
        row_j,
        q_st,
        i_lp,
        k_st,
        j_lp,
        ds0,
        elt,
        "epdk",
        True,
        True,
        _inline_stage,
      )
    elif active_q:
      assert dq_arr is not None
      emit_stage_axpy(i_blk, k_dim, dq_arr, row_i, k_st, j_lp, ds0, elt, "epdq", _inline_stage)
    else:
      assert dk_arr is not None
      emit_stage_axpy(i_blk, k_dim, dk_arr, row_j, q_st, i_lp, ds0, elt, "epdk", _inline_stage)
    return
  assert spec.q_exp_val is not None and spec.k_exp_val is not None
  dq_base = Var("epdq_b", I)
  dk_base = Var("epdk_b", I)
  if active_q:
    i_blk.append(Assign(dq_base, imul(row_i, k_dim)))
  if active_k:
    i_blk.append(Assign(dk_base, imul(row_j, k_dim)))
  k_lp = Var("epbk", I)
  k_blk: list[Stmt] = []
  qv = _inline_stage(q_st, (i_lp, k_lp), k_blk)
  kv = _inline_stage(k_st, (j_lp, k_lp), k_blk)
  ql = Var("epbql", qv.type)
  kl = Var("epbkl", kv.type)
  k_blk.append(Assign(ql, qv))
  k_blk.append(Assign(kl, kv))
  _, fadjs = _replay_and_backprop_scalar_dag(
    el,
    spec.feature_ew_nodes,
    {id(spec.q_exp_val): ql, id(spec.k_exp_val): kl},
    [(spec.q_exp_val, ql), (spec.k_exp_val, kl)],
    {ql.uid: "q", kl.uid: "k"},
    k_blk,
    scope,
    elt,
    lambda _last: ds0,
  )
  if active_q and dq_arr is not None:
    qpos = iadd(dq_base, k_lp)
    k_blk.append(Store(dq_arr.buf, qpos, ops.prim("add", (Load(dq_arr.buf, qpos), cast(fadjs["q"], elt)), elt)))
  if active_k and dk_arr is not None:
    kpos = iadd(dk_base, k_lp)
    k_blk.append(Store(dk_arr.buf, kpos, ops.prim("add", (Load(dk_arr.buf, kpos), cast(fadjs["k"], elt)), elt)))
  i_blk.append(ForRange(k_lp, ZERO, k_dim, ONE, k_blk, Scope("loop"), simd=True))


def _alloc_ext_grad_targets(
  el, ext_inputs: list, ext_active: list[bool], batch_shape: tuple[Expr, ...], m_dim: Expr, n_dim: Expr, elt: ScalarType
):
  """Allocate race-free gradient accumulators for active external inputs in ``ew_nodes``.

  Each entry is ``(kind, owner, buf_arr, bcast_m, bcast_n)`` where ``owner`` is:
  - ``"q"``: accumulated during the query-tiled pass (disjoint per query tile ``i_lp``).
    Scalars and ``(1, 1)`` arrays allocate ``m_dim`` slots (``O(B * M)`` memory, zero atomics)
    which :func:`_push_ext_grads_to_tape` reduces back to the target shape.
  - ``"k"``: accumulated during the key-tiled pass for column-only ``(1, N)`` arrays
    (disjoint per key tile ``j_lp``).
  - ``"none"``: inactive input.
  """
  targets: list[tuple[str, str, ArrayVal | None, bool, bool]] = []
  for ext, act in zip(ext_inputs, ext_active):
    if not act:
      targets.append(("none", "none", None, False, False))
    elif isinstance(ext, ArrayVal):
      bcast_m = ext.rank < 2 or (isinstance(ext.shape[-2], Const) and int(ext.shape[-2].value) == 1)
      bcast_n = ext.rank < 1 or (isinstance(ext.shape[-1], Const) and int(ext.shape[-1].value) == 1)
      if bcast_m and not bcast_n:
        arr = el.alloc_array(elt, (*batch_shape, ONE, n_dim), zero=True, label="dep_ext")
        targets.append(("arr", "k", arr, True, False))
      else:
        en = ONE if bcast_n else n_dim
        arr = el.alloc_array(elt, (*batch_shape, m_dim, en), zero=True, label="dep_ext")
        targets.append(("arr", "q", arr, False, bcast_n))
    else:
      arr = el.alloc_array(elt, (*batch_shape, m_dim), zero=True, label="dep_sc")
      targets.append(("scalar", "q", arr, False, True))
  return targets


def _accum_ext_grads_in_loop(
  i_blk: list[Stmt],
  ext_targets: list[tuple[str, str, ArrayVal | None, bool, bool]],
  adjs: dict[str, Expr],
  b_vars: tuple[Var, ...],
  batch_shape: tuple[Expr, ...],
  i_lp: Var,
  j_lp: Var,
  m_dim: Expr,
  n_dim: Expr,
  elt: ScalarType,
  pass_owner: str,
) -> None:
  for idx_e, (kind, owner, arr, bcast_m, bcast_n) in enumerate(ext_targets):
    if kind == "none" or arr is None or owner != pass_owner:
      continue
    adj_e = cast(adjs.get(f"ext_{idx_e}", Const(0.0, elt)), elt)
    if kind == "arr":
      em = ONE if bcast_m else m_dim
      en = ONE if bcast_n else n_dim
      r_c: Expr = ZERO if bcast_m else i_lp
      c_c: Expr = ZERO if bcast_n else j_lp
      pos = row_major_index((*b_vars, r_c, c_c), (*batch_shape, em, en))
      i_blk.append(Store(arr.buf, pos, ops.prim("add", (Load(arr.buf, pos), adj_e), elt)))
    else:
      pos = row_major_index((*b_vars, i_lp), (*batch_shape, m_dim))
      i_blk.append(Store(arr.buf, pos, ops.prim("add", (Load(arr.buf, pos), adj_e), elt)))


def _push_ext_grads_to_tape(
  tape, el, ext_inputs: list, ext_targets: list[tuple[str, str, ArrayVal | None, bool, bool]]
) -> None:
  from ..lib.numpy_lib import _reduce_prim as reduce_plain

  for ext, (kind, _owner, arr, _bm, _bn) in zip(ext_inputs, ext_targets):
    if kind == "none" or arr is None:
      continue
    el.record_store(arr)
    if kind == "arr":
      tape.add(el, ext, _reduce_broadcast_grad(el, arr, ext))
    else:
      tot = reduce_plain(el, "add", arr, None, Const(0, arr.elt), "sum", False)
      tape.add(el, ext, tot)


def _bwd_ephemeral_pairwise_attn(tape, el, node, g: ArrayVal) -> None:
  """General ephemeral-pairwise tile-rematerialized VJP for attention / kernel smoothing
  (softcap, sigmoid, RBF, L1, cosine, Cauchy, ALiBi, arbitrary masks): saves ZERO ``O(M*N)``
  forward tensors, differentiates the score transform & feature kernel via Parakeet's AD,
  and partitions backward across parallel query tiles (``dQ`` + query/scalar external grads)
  and parallel key tiles (``dK`` / ``dV`` + key-only external grads) with zero races."""
  (
    spec,
    ew_nodes,
    ext_inputs,
    ext_active,
    v_view,
    o_out,
    m_flat,
    l_flat,
    is_softmax,
    active_q,
    active_k,
    active_v,
  ) = node.info[1]
  stale_arrs = (spec.q_view, spec.k_view, v_view) + ((o_out, m_flat, l_flat) if is_softmax else ())
  for arr in stale_arrs:
    if arr is not None:
      tape.stale(el, node, arr)
  for ext in ext_inputs:
    if isinstance(ext, ArrayVal):
      tape.stale(el, node, ext)

  elt: ScalarType = spec.q_view.elt
  if g.buf is None or not g.contig:
    g = el.as_concrete(g)
  if is_softmax:
    if o_out.buf is None:
      o_out = el.as_concrete(o_out)
    if m_flat.buf is None or not m_flat.contig:
      m_flat = el.as_concrete(m_flat)
    if l_flat.buf is None or not l_flat.contig:
      l_flat = el.as_concrete(l_flat)

  batch_shape = spec.q_view.shape[:-2]
  m_dim, k_dim = spec.q_view.shape[-2], spec.q_view.shape[-1]
  n_dim, d_dim = spec.k_view.shape[-2], v_view.shape[-1]

  d_arr = emit_row_dot(el, g, o_out) if is_softmax else None
  dq_arr = el.alloc_array(elt, (*batch_shape, m_dim, k_dim), zero=True, label="ep_dq") if active_q else None
  dk_arr = el.alloc_array(elt, (*batch_shape, n_dim, k_dim), zero=True, label="ep_dk") if active_k else None
  dv_arr = el.alloc_array(elt, (*batch_shape, n_dim, d_dim), zero=True, label="ep_dv") if active_v else None
  ext_targets = _alloc_ext_grad_targets(el, ext_inputs, ext_active, batch_shape, m_dim, n_dim, elt)

  need_q_pass = active_q or any(owner == "q" for _k, owner, _a, _bm, _bn in ext_targets)
  need_k_pass = active_k or active_v or any(owner == "k" for _k, owner, _a, _bm, _bn in ext_targets)

  def _emit_attn_pass(pass_owner: str) -> None:
    is_q_pass = pass_owner == "q"
    outer_dim = m_dim if is_q_pass else n_dim
    tile_sz = Const(_EPHEMERAL_TILE_M if is_q_pass else _EPHEMERAL_TILE_N, I)
    tile_shape_all = (*batch_shape, outer_dim)
    t_shape: tuple[Expr | None, ...] = (*(ONE,) * len(batch_shape), tile_sz)
    pfx = "epq" if is_q_pass else "epk"
    origin = tuple(Var(f"{pfx}o", I) for _ in tile_shape_all)
    extent = tuple(Var(f"{pfx}e", I) for _ in tile_shape_all)
    b_vars = origin[:-1]
    t_base = origin[-1]
    t_ext = extent[-1]

    q_st = _stage_from_array(el, spec.q_view, b_vars, f"{pfx}_q")
    k_st = _stage_from_array(el, spec.k_view, b_vars, f"{pfx}_k")
    v_st = _stage_from_array(el, v_view, b_vars, f"{pfx}_v")
    do_st = _stage_from_array(el, g, b_vars, f"{pfx}_do")
    ext_stages: list[TileStage | None] = [
      _stage_from_any_broadcast(el, ext, b_vars, batch_shape, f"{pfx}_x{idx_e}") if isinstance(ext, ArrayVal) else None
      for idx_e, ext in enumerate(ext_inputs)
    ]

    body: list[Stmt] = []
    scope = Scope("loop")
    i_lp = Var(f"{pfx}_i", I)
    j_lp = Var(f"{pfx}_j", I)
    outer_blk: list[Stmt] = []
    inner_blk: list[Stmt] = []

    s0_acc = _emit_pairwise_score_fwd_and_bwd(el, spec, q_st, k_st, i_lp, j_lp, k_dim, elt, inner_blk, scope)
    s0_leaf = Var(f"{pfx}_s0", elt)
    inner_blk.append(Assign(s0_leaf, s0_acc))

    seed_env: dict[int, Var] = {id(spec.s0_val): s0_leaf}
    seed_vals: list[tuple[Any, Var]] = [(spec.s0_val, s0_leaf)]
    leaf_tags: dict[int, str] = {s0_leaf.uid: "s0"}
    for idx_e, (ext, st_e) in enumerate(zip(ext_inputs, ext_stages)):
      if st_e is not None:
        ev = _inline_stage(st_e, (i_lp, j_lp), inner_blk)
        lv = Var(f"{pfx}_xl{idx_e}", ev.type)
        inner_blk.append(Assign(lv, ev))
      else:
        lv = Var(f"{pfx}_xl{idx_e}", ext.type)
        inner_blk.append(Assign(lv, ext))
      seed_env[id(ext)] = lv
      seed_vals.append((ext, lv))
      leaf_tags[lv.uid] = f"ext_{idx_e}"

    row_i = row_major_index((*b_vars, i_lp), (*batch_shape, m_dim))
    row_j = row_major_index((*b_vars, j_lp), (*batch_shape, n_dim))
    dp_acc = emit_stage_dot(inner_blk, d_dim, do_st, i_lp, v_st, j_lp, elt, f"{pfx}_dp", _inline_stage)
    p_box: list[Var] = []

    def _seed_cot(s_eff: Expr) -> Expr:
      if is_softmax:
        assert d_arr is not None
        m_i = Load(m_flat.buf, iadd(m_flat.offset, row_i))
        l_i = Load(l_flat.buf, iadd(l_flat.offset, row_i))
        d_i = Load(d_arr.buf, iadd(d_arr.offset, row_i))
        p_v = Var(f"{pfx}_p", elt)
        inner_blk.append(
          Assign(
            p_v, ops.prim("div", (ops.prim("exp", (ops.prim("sub", (cast(s_eff, elt), m_i), elt),), elt), l_i), elt)
          )
        )
        p_box.append(p_v)
        return ops.prim("mul", (p_v, ops.prim("sub", (dp_acc, d_i), elt)), elt)
      p_v = Var(f"{pfx}_p", elt)
      inner_blk.append(Assign(p_v, cast(s_eff, elt)))
      p_box.append(p_v)
      return dp_acc

    _, adjs = _replay_and_backprop_scalar_dag(
      el, ew_nodes, seed_env, seed_vals, leaf_tags, inner_blk, scope, elt, _seed_cot
    )
    p_ij = p_box[0]
    ds0_v = Var(f"{pfx}_ds0", elt)
    inner_blk.append(Assign(ds0_v, cast(adjs["s0"], elt)))

    if not is_q_pass and active_v:
      assert dv_arr is not None
      emit_stage_axpy(inner_blk, d_dim, dv_arr, row_j, do_st, i_lp, p_ij, elt, f"{pfx}_dv", _inline_stage)
    _emit_pairwise_score_grad_accum(
      el,
      spec,
      q_st,
      k_st,
      dq_arr if is_q_pass else None,
      dk_arr if not is_q_pass else None,
      row_i,
      row_j,
      i_lp,
      j_lp,
      k_dim,
      ds0_v,
      elt,
      active_q if is_q_pass else False,
      active_k if not is_q_pass else False,
      inner_blk,
      scope,
    )
    _accum_ext_grads_in_loop(
      inner_blk, ext_targets, adjs, b_vars, batch_shape, i_lp, j_lp, m_dim, n_dim, elt, pass_owner
    )

    if is_q_pass:
      outer_blk.append(ForRange(j_lp, ZERO, n_dim, ONE, inner_blk, Scope("loop")))
      body.append(ForRange(i_lp, t_base, iadd(t_base, t_ext), ONE, outer_blk, Scope("loop")))
    else:
      outer_blk.append(ForRange(i_lp, ZERO, m_dim, ONE, inner_blk, Scope("loop")))
      body.append(ForRange(j_lp, t_base, iadd(t_base, t_ext), ONE, outer_blk, Scope("loop")))
    body.append(ReleaseScope(scope))

    el.emit(
      IndexTile(
        shape=tile_shape_all,
        tile_shape=t_shape,
        origin=origin,
        extent=extent,
        stages=[],
        body=body,
        scope=scope,
        level="shared",
        parallel=True,
        loc=el.loc(),
        monoidal_tile=None,
      )
    )

  if need_q_pass:
    _emit_attn_pass("q")
  if need_k_pass:
    _emit_attn_pass("k")

  if dq_arr is not None:
    el.record_store(dq_arr)
    tape.add(el, spec.q_view, _reduce_broadcast_grad(el, dq_arr, spec.q_view))
  if dk_arr is not None:
    el.record_store(dk_arr)
    if spec.k_transposed:
      perm = tuple(range(len(batch_shape))) + (len(batch_shape) + 1, len(batch_shape))
      tape.add(el, el.transpose(spec.k_view, perm), el.transpose(dk_arr, perm))
    else:
      tape.add(el, spec.k_view, _reduce_broadcast_grad(el, dk_arr, spec.k_view))
  if dv_arr is not None:
    el.record_store(dv_arr)
    tape.add(el, v_view, dv_arr)
  _push_ext_grads_to_tape(tape, el, ext_inputs, ext_targets)


class _EphemeralRowSummaryGroup:
  """Shared coordinator for multi-summary ephemeral pairwise row-reduction VJPs
  (e.g. z-loss CCE ``lse + picked``, label-smoothed CCE ``lse + picked + row_sum``,
  general LSE / weighted LSE)."""

  def __init__(
    self,
    *,
    spec: _PairwiseScoreSpec,
    ew_nodes: list,
    ext_inputs: list,
    ext_active: list[bool],
    m_out: ArrayVal | None,
    s_out: ArrayVal | None,
    target_arr: ArrayVal | None,
    active_q: bool,
    active_k: bool,
    flush_role: str,
  ) -> None:
    self.spec = spec
    self.ew_nodes = ew_nodes
    self.ext_inputs = ext_inputs
    self.ext_active = ext_active
    self.m_out = m_out
    self.s_out = s_out
    self.target_arr = target_arr
    self.active_q = active_q
    self.active_k = active_k
    self.flush_role = flush_role
    self.grads: dict[str, ArrayVal] = {}
    self.flushed = False


def _bwd_ephemeral_row_summary_member(tape, el, node, g: ArrayVal) -> None:
  """Stash cotangent for one ``O(M)`` summary output; on the earliest live boundary node,
  run race-free multi-tile parallel rematerialized passes partitioned across ``M`` (for ``dQ``
  and query/scalar external grads) and ``N`` (for ``dK`` and column-only external grads)."""
  group: _EphemeralRowSummaryGroup
  role: str
  group, role = node.info[1]
  if isinstance(g, ArrayVal):
    if g.buf is None or not g.contig:
      g = el.as_concrete(g)
  else:
    g = el.as_concrete(el.broadcast_to(el.as_array(g), (*group.spec.q_view.shape[:-1],)))
  if role in group.grads:
    from .autodiff import UF

    group.grads[role] = el.as_concrete(el.apply_ufunc(UF["add"], [group.grads[role], g]))
  else:
    group.grads[role] = g
  if role != group.flush_role or group.flushed:
    return
  group.flushed = True

  spec = group.spec
  for arr in (spec.q_view, spec.k_view, group.m_out, group.s_out, group.target_arr):
    if arr is not None:
      tape.stale(el, node, arr)
  for ext in group.ext_inputs:
    if isinstance(ext, ArrayVal):
      tape.stale(el, node, ext)

  elt: ScalarType = spec.q_view.elt
  batch_shape = spec.q_view.shape[:-2]
  m_dim, k_dim = spec.q_view.shape[-2], spec.q_view.shape[-1]
  n_dim = spec.k_view.shape[-2]

  m_flat: ArrayVal | None = None
  s_flat: ArrayVal | None = None
  if "lse" in group.grads:
    assert group.m_out is not None and group.s_out is not None
    m_flat = el.reshape(group.m_out, (*batch_shape, m_dim), checked=False)
    if m_flat.buf is None or not m_flat.contig:
      m_flat = el.as_concrete(m_flat)
    s_flat = el.reshape(group.s_out, (*batch_shape, m_dim), checked=False)
    if s_flat.buf is None or not s_flat.contig:
      s_flat = el.as_concrete(s_flat)
  tgt_arr = group.target_arr
  if "picked" in group.grads and tgt_arr is not None:
    if tgt_arr.buf is None or not tgt_arr.contig:
      tgt_arr = el.as_concrete(tgt_arr)

  g_lse = group.grads.get("lse")
  g_picked = group.grads.get("picked")
  g_row_sum = group.grads.get("row_sum")
  if g_lse is not None:
    g_lse = el.reshape(g_lse, (*batch_shape, m_dim), checked=False)
    if g_lse.buf is None or not g_lse.contig:
      g_lse = el.as_concrete(g_lse)
  if g_picked is not None:
    g_picked = el.reshape(g_picked, (*batch_shape, m_dim), checked=False)
    if g_picked.buf is None or not g_picked.contig:
      g_picked = el.as_concrete(g_picked)
  if g_row_sum is not None:
    g_row_sum = el.reshape(g_row_sum, (*batch_shape, m_dim), checked=False)
    if g_row_sum.buf is None or not g_row_sum.contig:
      g_row_sum = el.as_concrete(g_row_sum)

  dq_arr = el.alloc_array(elt, (*batch_shape, m_dim, k_dim), zero=True, label="er_dq") if group.active_q else None
  dk_arr = el.alloc_array(elt, (*batch_shape, n_dim, k_dim), zero=True, label="er_dk") if group.active_k else None
  ext_targets = _alloc_ext_grad_targets(el, group.ext_inputs, group.ext_active, batch_shape, m_dim, n_dim, elt)

  need_q_pass = group.active_q or any(owner == "q" for _k, owner, _a, _bm, _bn in ext_targets)
  need_k_pass = group.active_k or any(owner == "k" for _k, owner, _a, _bm, _bn in ext_targets)

  def _emit_summary_pass(pass_owner: str) -> None:
    is_q_pass = pass_owner == "q"
    outer_dim = m_dim if is_q_pass else n_dim
    tile_sz = Const(_EPHEMERAL_TILE_M if is_q_pass else _EPHEMERAL_TILE_N, I)
    tile_shape_all = (*batch_shape, outer_dim)
    t_shape: tuple[Expr | None, ...] = (*(ONE,) * len(batch_shape), tile_sz)
    pfx = "erq" if is_q_pass else "erk"
    origin = tuple(Var(f"{pfx}o", I) for _ in tile_shape_all)
    extent = tuple(Var(f"{pfx}e", I) for _ in tile_shape_all)
    b_vars = origin[:-1]
    t_base = origin[-1]
    t_ext = extent[-1]

    q_st = _stage_from_array(el, spec.q_view, b_vars, f"{pfx}_q")
    k_st = _stage_from_array(el, spec.k_view, b_vars, f"{pfx}_k")
    ext_stages: list[TileStage | None] = [
      _stage_from_any_broadcast(el, ext, b_vars, batch_shape, f"{pfx}_x{idx_e}") if isinstance(ext, ArrayVal) else None
      for idx_e, ext in enumerate(group.ext_inputs)
    ]

    body: list[Stmt] = []
    scope = Scope("loop")
    zero_c = Const(0.0, elt)
    i_lp = Var(f"{pfx}_i", I)
    j_lp = Var(f"{pfx}_j", I)
    outer_blk: list[Stmt] = []
    inner_blk: list[Stmt] = []

    s0_acc = _emit_pairwise_score_fwd_and_bwd(el, spec, q_st, k_st, i_lp, j_lp, k_dim, elt, inner_blk, scope)
    s0_leaf = Var(f"{pfx}_s0", elt)
    inner_blk.append(Assign(s0_leaf, s0_acc))

    seed_env: dict[int, Var] = {id(spec.s0_val): s0_leaf}
    seed_vals: list[tuple[Any, Var]] = [(spec.s0_val, s0_leaf)]
    leaf_tags: dict[int, str] = {s0_leaf.uid: "s0"}
    for idx_e, (ext, st_e) in enumerate(zip(group.ext_inputs, ext_stages)):
      if st_e is not None:
        ev = _inline_stage(st_e, (i_lp, j_lp), inner_blk)
        lv = Var(f"{pfx}_xl{idx_e}", ev.type)
        inner_blk.append(Assign(lv, ev))
      else:
        lv = Var(f"{pfx}_xl{idx_e}", ext.type)
        inner_blk.append(Assign(lv, ext))
      seed_env[id(ext)] = lv
      seed_vals.append((ext, lv))
      leaf_tags[lv.uid] = f"ext_{idx_e}"

    row_i = row_major_index((*b_vars, i_lp), (*batch_shape, m_dim))
    row_j = row_major_index((*b_vars, j_lp), (*batch_shape, n_dim))

    def _seed_cot(s_eff: Expr) -> Expr:
      ds_tot: Expr | None = None
      if g_lse is not None and m_flat is not None and s_flat is not None:
        m_i = Load(m_flat.buf, iadd(m_flat.offset, row_i))
        s_i = Load(s_flat.buf, iadd(s_flat.offset, row_i))
        p_ij = ops.prim("div", (ops.prim("exp", (ops.prim("sub", (cast(s_eff, elt), m_i), elt),), elt), s_i), elt)
        gl_i = Load(g_lse.buf, iadd(g_lse.offset, row_i))
        ds_tot = ops.prim("mul", (gl_i, p_ij), elt)
      if g_picked is not None and tgt_arr is not None:
        t_raw = Var(f"{pfx}_tr", I)
        inner_blk.append(Assign(t_raw, cast(Load(tgt_arr.buf, iadd(tgt_arr.offset, row_i)), I)))
        t_i = Var(f"{pfx}_t", I)
        inner_blk.append(Assign(t_i, ops.select(cmp("lt", t_raw, ZERO), iadd(t_raw, n_dim), t_raw)))
        gp_i = Load(g_picked.buf, iadd(g_picked.offset, row_i))
        pk_term = ops.select(cmp("eq", j_lp, t_i), gp_i, zero_c)
        ds_tot = pk_term if ds_tot is None else ops.prim("add", (ds_tot, pk_term), elt)
      if g_row_sum is not None:
        gr_i = Load(g_row_sum.buf, iadd(g_row_sum.offset, row_i))
        ds_tot = gr_i if ds_tot is None else ops.prim("add", (ds_tot, gr_i), elt)
      return zero_c if ds_tot is None else ds_tot

    _, adjs = _replay_and_backprop_scalar_dag(
      el, group.ew_nodes, seed_env, seed_vals, leaf_tags, inner_blk, scope, elt, _seed_cot
    )
    ds0_v = Var(f"{pfx}_ds0", elt)
    inner_blk.append(Assign(ds0_v, cast(adjs["s0"], elt)))

    _emit_pairwise_score_grad_accum(
      el,
      spec,
      q_st,
      k_st,
      dq_arr if is_q_pass else None,
      dk_arr if not is_q_pass else None,
      row_i,
      row_j,
      i_lp,
      j_lp,
      k_dim,
      ds0_v,
      elt,
      group.active_q if is_q_pass else False,
      group.active_k if not is_q_pass else False,
      inner_blk,
      scope,
    )
    _accum_ext_grads_in_loop(
      inner_blk, ext_targets, adjs, b_vars, batch_shape, i_lp, j_lp, m_dim, n_dim, elt, pass_owner
    )

    if is_q_pass:
      outer_blk.append(ForRange(j_lp, ZERO, n_dim, ONE, inner_blk, Scope("loop")))
      body.append(ForRange(i_lp, t_base, iadd(t_base, t_ext), ONE, outer_blk, Scope("loop")))
    else:
      outer_blk.append(ForRange(i_lp, ZERO, m_dim, ONE, inner_blk, Scope("loop")))
      body.append(ForRange(j_lp, t_base, iadd(t_base, t_ext), ONE, outer_blk, Scope("loop")))
    body.append(ReleaseScope(scope))

    el.emit(
      IndexTile(
        shape=tile_shape_all,
        tile_shape=t_shape,
        origin=origin,
        extent=extent,
        stages=[],
        body=body,
        scope=scope,
        level="shared",
        parallel=True,
        loc=el.loc(),
        monoidal_tile=None,
      )
    )

  if need_q_pass:
    _emit_summary_pass("q")
  if need_k_pass:
    _emit_summary_pass("k")

  if dq_arr is not None:
    el.record_store(dq_arr)
    tape.add(el, spec.q_view, _reduce_broadcast_grad(el, dq_arr, spec.q_view))
  if dk_arr is not None:
    el.record_store(dk_arr)
    if spec.k_transposed:
      perm = tuple(range(len(batch_shape))) + (len(batch_shape) + 1, len(batch_shape))
      tape.add(el, el.transpose(spec.k_view, perm), el.transpose(dk_arr, perm))
    else:
      tape.add(el, spec.k_view, _reduce_broadcast_grad(el, dk_arr, spec.k_view))
  _push_ext_grads_to_tape(tape, el, group.ext_inputs, ext_targets)


def _match_identity_row_gather(el, gather_node, m_dim: Expr) -> ArrayVal | None:
  """Return the 1D column-index ``ArrayVal`` iff ``gather_node`` is provably
  a per-row gather ``src[i, target[i]]`` for ``i = 0 .. m_dim - 1``.

  Rejects arbitrary 2-array gathers ``src[rows, cols]`` (e.g. repeated or
  permuted row indices), scalar-row gathers ``src[0, cols]``, non-identity
  expressions such as ``arange(1, M + 1)``, and length mismatches.
  """
  if gather_node.kind != "gather":
    return None
  g_shape, src_index, idx_arrays = gather_node.info
  if len(g_shape) != 1 or len(idx_arrays) != 2:
    return None
  row_arr, col_arr = idx_arrays
  if not (isinstance(row_arr, ArrayVal) and isinstance(col_arr, ArrayVal)):
    return None
  if row_arr.rank != 1 or col_arr.rank != 1:
    return None

  bdefs: dict[int, Expr] = dict(el.defs)
  for st in el.block:
    if isinstance(st, Assign):
      bdefs[st.var.uid] = st.value

  def _expand_dim(e: Expr, depth: int = 0) -> Expr:
    if depth > 12:
      return e
    if isinstance(e, Var) and e.uid in bdefs:
      return _expand_dim(bdefs[e.uid], depth + 1)
    if isinstance(e, Prim):
      if e.op == "select" and len(e.args) == 3:
        t_ex = _expand_dim(e.args[1], depth + 1)
        f_ex = _expand_dim(e.args[2], depth + 1)
        if el.dim_equal(t_ex, f_ex) or ir.same(t_ex, f_ex):
          return t_ex
      new_args = tuple(_expand_dim(a, depth + 1) for a in e.args)
      return Prim(e.op, new_args, e.type)
    return e

  def _same_dim_expr(a: Expr, b: Expr) -> bool:
    if el.dim_equal(a, b):
      return True
    ea = _expand_dim(a)
    eb = _expand_dim(b)
    return el.dim_equal(ea, eb) or ir.same(ea, eb)

  if not (_same_dim_expr(g_shape[0], m_dim) and _same_dim_expr(row_arr.shape[0], m_dim)):
    return None
  # Reject a statically broadcast length-1 column index unless m_dim is also 1
  if (
    not _same_dim_expr(col_arr.shape[0], m_dim)
    and isinstance(col_arr.shape[0], Const)
    and int(col_arr.shape[0].value) == 1
  ):
    return None
  with el.trial():
    n0 = len(el.block)
    iv = Var("gid_probe", I)
    coords = src_index((iv,))
    stmts = list(el.block[n0:])
  if len(coords) != 2:
    return None
  local_defs: dict[int, Expr] = dict(bdefs)
  for st in stmts:
    if isinstance(st, Assign):
      local_defs[st.var.uid] = st.value

  def _is_unit_or_bcast_stride(e: Expr, depth: int = 0) -> bool:
    """Return True if ``e`` is ``1`` or ``select(eq(m_dim, 1), 0, 1)`` (which equals
    identity on ``iv`` whenever ``0 <= iv < m_dim``)."""
    if depth > 8:
      return False
    if isinstance(e, Const) and int(e.value) == 1:
      return True
    if isinstance(e, Var) and e.uid in local_defs:
      return _is_unit_or_bcast_stride(local_defs[e.uid], depth + 1)
    if isinstance(e, Prim) and e.op == "select" and len(e.args) == 3:
      cond, t_br, f_br = e.args
      if (
        isinstance(cond, Prim)
        and cond.op == "eq"
        and len(cond.args) == 2
        and isinstance(t_br, Const)
        and int(t_br.value) == 0
        and isinstance(f_br, Const)
        and int(f_br.value) == 1
      ):
        c0, c1 = cond.args
        if (_same_dim_expr(c0, m_dim) and isinstance(c1, Const) and int(c1.value) == 1) or (
          _same_dim_expr(c1, m_dim) and isinstance(c0, Const) and int(c0.value) == 1
        ):
          return True
    return False

  def _resolves_to_iv(e: Expr, depth: int = 0) -> bool:
    if depth > 16:
      return False
    while True:
      if isinstance(e, Var):
        if e.uid == iv.uid:
          return True
        if e.uid in local_defs:
          e = local_defs[e.uid]
          depth += 1
          if depth > 16:
            return False
          continue
        return False
      if isinstance(e, ir.Cast):
        e = e.arg
        continue
      if isinstance(e, Prim) and e.op == "add" and len(e.args) == 2:
        a0, a1 = e.args
        if isinstance(a0, Const) and int(a0.value) == 0:
          e = a1
          continue
        if isinstance(a1, Const) and int(a1.value) == 0:
          e = a0
          continue
        return False
      if isinstance(e, Prim) and e.op == "mul" and len(e.args) == 2:
        a0, a1 = e.args
        if _is_unit_or_bcast_stride(a0):
          e = a1
          continue
        if _is_unit_or_bcast_stride(a1):
          e = a0
          continue
        return False
      if isinstance(e, Prim) and e.op == "select" and len(e.args) == 3:
        cond, t_br, f_br = e.args
        if (
          isinstance(cond, Prim)
          and cond.op == "lt"
          and len(cond.args) == 2
          and isinstance(cond.args[1], Const)
          and int(cond.args[1].value) == 0
          and _resolves_to_iv(cond.args[0], depth + 1)
          and _resolves_to_iv(f_br, depth + 1)
        ):
          if isinstance(t_br, Prim) and t_br.op == "add" and len(t_br.args) == 2:
            a0, a1 = t_br.args
            if (_resolves_to_iv(a0, depth + 1) and _same_dim_expr(a1, m_dim)) or (
              _resolves_to_iv(a1, depth + 1) and _same_dim_expr(a0, m_dim)
            ):
              return True
        return False
      return False

  if not _resolves_to_iv(coords[0]):
    return None
  return col_arr


def _match_invariant_norm(el, nodes, prod_by_id, end_idx: int):
  """Invariance-driven normalization matcher covering LayerNorm, RMSNorm, GroupNorm,
  InstanceNorm, and ``rsqrt`` / ``1 / sqrt`` / ``pow(-0.5)`` variants over arbitrary axes.

  Returns ``(x_val, scale_val, x_hat, axes, is_shift_invariant, is_inv_std, sub_idxs, start_tick)`` or ``None``."""
  nd = nodes[end_idx]
  op_out, _, _ = _probe_ew(el, nd)
  if op_out not in ("div", "mul") or len(nd.inputs) != 2:
    return None

  def _extract_v_eps_from_scale(scale_val, expect_inv: bool):
    """Given ``std = sqrt(v_eps)`` (expect_inv=False) or ``inv_std = rsqrt(v_eps) | 1/sqrt(v_eps) | v_eps**-0.5``
    (expect_inv=True), return ``(v_eps_val, extra_scale_idxs)`` or ``None``."""
    if not isinstance(scale_val, ArrayVal):
      return None
    s_idx = prod_by_id.get(id(scale_val))
    if s_idx is None:
      return None
    op_s, _, _ = _probe_ew(el, nodes[s_idx])
    if not expect_inv:
      if op_s == "sqrt" and len(nodes[s_idx].inputs) == 1:
        return nodes[s_idx].inputs[0], [s_idx]
      return None
    # expect_inv == True: rsqrt(v_eps) | pow(v_eps, -0.5) | div(1.0, sqrt(v_eps))
    if op_s == "rsqrt" and len(nodes[s_idx].inputs) == 1:
      return nodes[s_idx].inputs[0], [s_idx]
    if op_s == "pow_neg_half" and len(nodes[s_idx].inputs) == 2:
      return nodes[s_idx].inputs[0], [s_idx]
    if op_s == "div" and len(nodes[s_idx].inputs) == 2:
      c_one, denom_v = nodes[s_idx].inputs
      if isinstance(c_one, Const) and float(c_one.value) == 1.0 and isinstance(denom_v, ArrayVal):
        sq_i = prod_by_id.get(id(denom_v))
        if sq_i is not None:
          op_sq, _, _ = _probe_ew(el, nodes[sq_i])
          if op_sq == "sqrt" and len(nodes[sq_i].inputs) == 1:
            return nodes[sq_i].inputs[0], [sq_i, s_idx]
    return None

  num_val = None
  scale_val = None
  is_inv_std = False
  v_eps_val = None
  scale_idxs: list[int] = []
  if op_out == "div":
    a, b = nd.inputs
    got = _extract_v_eps_from_scale(b, expect_inv=False)
    if got is None:
      return None
    num_val, scale_val, is_inv_std = a, b, False
    v_eps_val, scale_idxs = got
  else:
    # mul: either num * inv_std or inv_std * num
    a, b = nd.inputs
    got_b = _extract_v_eps_from_scale(b, expect_inv=True)
    if got_b is not None:
      num_val, scale_val, is_inv_std = a, b, True
      v_eps_val, scale_idxs = got_b
    else:
      got_a = _extract_v_eps_from_scale(a, expect_inv=True)
      if got_a is None:
        return None
      num_val, scale_val, is_inv_std = b, a, True
      v_eps_val, scale_idxs = got_a

  add_eps_idx = prod_by_id.get(id(v_eps_val))
  if add_eps_idx is None:
    return None
  op_ae, _, _ = _probe_ew(el, nodes[add_eps_idx])
  if op_ae != "add" or len(nodes[add_eps_idx].inputs) != 2:
    return None
  ae0, ae1 = nodes[add_eps_idx].inputs
  if isinstance(ae0, ArrayVal) and isinstance(ae1, Expr) and not isinstance(ae1, ArrayVal):
    var_val = ae0
  elif isinstance(ae1, ArrayVal) and isinstance(ae0, Expr) and not isinstance(ae0, ArrayVal):
    var_val = ae1
  else:
    return None

  var_idx = prod_by_id.get(id(var_val))
  if var_idx is None:
    return None
  op_vd, _, _ = _probe_ew(el, nodes[var_idx])
  if op_vd not in ("div", "mul") or len(nodes[var_idx].inputs) != 2:
    return None
  v0, v1 = nodes[var_idx].inputs
  if isinstance(v0, ArrayVal) and not isinstance(v1, ArrayVal):
    vsum_val = v0
  elif op_vd == "mul" and isinstance(v1, ArrayVal) and not isinstance(v0, ArrayVal):
    vsum_val = v1
  else:
    return None
  vsum_idx = prod_by_id.get(id(vsum_val))
  if vsum_idx is None or nodes[vsum_idx].kind != "reduce":
    return None
  vs_op, vs_ax, vs_kd, vs_act_a, vs_act_i = nodes[vsum_idx].info
  if vs_op != "add" or not vs_kd or not vs_act_a or vs_act_i:
    return None

  sq_val = nodes[vsum_idx].inputs[0]
  sq_idx = prod_by_id.get(id(sq_val))
  if sq_idx is None:
    return None
  op_p2, _, _ = _probe_ew(el, nodes[sq_idx])
  if op_p2 == "pow2":
    base_val = nodes[sq_idx].inputs[0]
  elif (
    op_p2 == "mul" and len(nodes[sq_idx].inputs) == 2 and _same_val(nodes[sq_idx].inputs[0], nodes[sq_idx].inputs[1])
  ):
    base_val = nodes[sq_idx].inputs[0]
  else:
    return None

  # Case A: Scale-only invariant (RMSNorm, GroupRMSNorm, rsqrt RMSNorm)
  if _same_val(base_val, num_val) and isinstance(num_val, ArrayVal):
    axes = _axes_tuple(vs_ax, num_val.rank)
    if axes is None:
      return None
    sub = list({sq_idx, vsum_idx, var_idx, add_eps_idx, *scale_idxs, end_idx})
    return num_val, scale_val, nd.out, axes, False, is_inv_std, sub, nodes[sq_idx].tick

  # Case B: Shift + Scale invariant (LayerNorm, GroupNorm, InstanceNorm, rsqrt LayerNorm)
  num_idx = prod_by_id.get(id(num_val))
  base_idx = prod_by_id.get(id(base_val))
  if num_idx is None or base_idx is None:
    return None
  op_n, _, _ = _probe_ew(el, nodes[num_idx])
  op_b, _, _ = _probe_ew(el, nodes[base_idx])
  if op_n != "sub" or op_b != "sub":
    return None
  x1, mu1 = nodes[num_idx].inputs
  x2, mu2 = nodes[base_idx].inputs
  if not (_same_val(x1, x2) and _same_val(mu1, mu2) and isinstance(x1, ArrayVal)):
    return None
  mu_idx = prod_by_id.get(id(mu1))
  if mu_idx is None:
    return None
  op_md, _, _ = _probe_ew(el, nodes[mu_idx])
  if op_md not in ("div", "mul") or len(nodes[mu_idx].inputs) != 2:
    return None
  m0, m1 = nodes[mu_idx].inputs
  if isinstance(m0, ArrayVal) and not isinstance(m1, ArrayVal):
    msum_val = m0
  elif op_md == "mul" and isinstance(m1, ArrayVal) and not isinstance(m0, ArrayVal):
    msum_val = m1
  else:
    return None
  msum_idx = prod_by_id.get(id(msum_val))
  if msum_idx is None or nodes[msum_idx].kind != "reduce":
    return None
  ms_op, ms_ax, ms_kd, ms_act_a, ms_act_i = nodes[msum_idx].info
  if ms_op != "add" or not ms_kd or not ms_act_a or ms_act_i or not _same_val(nodes[msum_idx].inputs[0], x1):
    return None
  axes = _axes_tuple(vs_ax, x1.rank)
  if axes is None or _axes_tuple(ms_ax, x1.rank) != axes:
    return None
  sub = list({msum_idx, mu_idx, base_idx, num_idx, sq_idx, vsum_idx, var_idx, add_eps_idx, *scale_idxs, end_idx})
  return x1, scale_val, nd.out, axes, True, is_inv_std, sub, nodes[msum_idx].tick


def run_algebraic_vjp(tape, el, node, g) -> None:
  """Dispatch an ``algebraic_vjp`` tape node to its attached Law 2 backward handler."""
  handler = node.info[0]
  handler(tape, el, node, g)


# ---------------------------------------------------------------------------
# Tape optimizer: matches & replaces algebraic subgraphs on Tape.nodes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AlgebraicADRule:
  """Declarative descriptor for a Law 2 algebraic AD rematerialization rule."""

  name: str
  description: str
  vjp_handler: Callable | None = None
  jvp_supported: bool = False
  hvp_supported: bool = False


ALGEBRAIC_AD_RULES: tuple[AlgebraicADRule, ...] = (
  AlgebraicADRule(
    name="flash_attention",
    description="Zero-O(T^2) SRAM-rematerialized attention VJP, JVP, and HVP",
    vjp_handler=_bwd_flash_attn,
    jvp_supported=True,
    hvp_supported=True,
  ),
  AlgebraicADRule(
    name="cut_cross_entropy",
    description="Zero-O(M*V) SRAM-rematerialized linear cross-entropy VJP",
    vjp_handler=_bwd_cce,
    jvp_supported=False,
    hvp_supported=False,
  ),
  AlgebraicADRule(
    name="softmax",
    description="Shift-invariant closed-form softmax VJP and JVP",
    vjp_handler=_bwd_softmax,
    jvp_supported=True,
    hvp_supported=True,
  ),
  AlgebraicADRule(
    name="layernorm_rmsnorm",
    description="Invariance-driven single-pass normalization VJP (LayerNorm, RMSNorm, GroupNorm, InstanceNorm, rsqrt)",
    vjp_handler=_bwd_norm,
    jvp_supported=True,
    hvp_supported=True,
  ),
  AlgebraicADRule(
    name="ephemeral_pairwise_attention",
    description="General zero-O(M*N) tile-rematerialized VJP for arbitrary score transforms & pairwise kernels",
    vjp_handler=_bwd_ephemeral_pairwise_attn,
    jvp_supported=False,
    hvp_supported=False,
  ),
  AlgebraicADRule(
    name="ephemeral_pairwise_row_summaries",
    description="General zero-O(M*N) tile-rematerialized VJP for multi-summary row reductions (z-loss / label-smoothed CCE, LSE)",
    vjp_handler=_bwd_ephemeral_row_summary_member,
    jvp_supported=False,
    hvp_supported=False,
  ),
)


def optimize_tape(tape, el, out) -> None:
  """Rewrite recognized algebraic subgraphs on ``tape.nodes`` into compact
  rematerialized VJPs before reverse-mode traversal (Law 2).

  Supports both top-level straight-line tapes and checkpointed loop-body child
  tapes, as well as multi-output trees.
  """
  from .ad_loops import flatten_tree
  from .autodiff import Node

  if tape.dry or el.tape is not None or not tape.nodes:
    return

  nodes = tape.nodes
  n = len(nodes)
  prod_by_id: dict[int, int] = {}
  prod_by_buf: dict[int, int] = {}
  for idx, nd in enumerate(nodes):
    if nd.out is not None:
      prod_by_id[id(nd.out)] = idx
      if isinstance(nd.out, ArrayVal) and nd.out.buf is not None:
        prod_by_buf[nd.out.buf.uid] = idx

  # Build consumer map (which node indices use each producer's output)
  consumers: dict[int, set[int]] = {i: set() for i in range(n)}
  for idx, nd in enumerate(nodes):
    for inp in nd.inputs:
      p = prod_by_id.get(id(inp))
      if p is None and isinstance(inp, ArrayVal) and inp.buf is not None:
        p = prod_by_buf.get(inp.buf.uid)
      if p is not None and p < idx:
        consumers[p].add(idx)

  out_leaves, _ = flatten_tree(out)
  out_idxs: set[int] = set()
  for ol in out_leaves:
    oi = prod_by_id.get(id(ol))
    if oi is None and isinstance(ol, ArrayVal) and ol.buf is not None:
      oi = prod_by_buf.get(ol.buf.uid)
    if oi is not None:
      out_idxs.add(oi)
  replaced: set[int] = set()
  replacements: dict[int, Node] = {}  # end_idx -> replacement Node

  def _internal_ok(sub_idxs: list[int], end_idx: int) -> bool:
    sub_set = set(sub_idxs)
    if sub_set & replaced:
      return False
    for u in sub_set:
      if u == end_idx:
        continue
      if u in out_idxs:
        return False
      if not (consumers[u] <= sub_set):
        return False
    return True

  # --- Pass 1: FlashAttention Rematerialized VJP (Q @ K^T -> [scale] -> [mask] -> softmax -> @ V) ---
  for idx in range(n):
    if idx in replaced:
      continue
    pv = _match_batched_matmul(el, nodes, prod_by_id, idx)
    if pv is None:
      continue
    p_cand, v_view, pv_idxs = pv
    p_node_idx = prod_by_id.get(id(p_cand))
    if p_node_idx is None and p_cand.buf is not None:
      p_node_idx = prod_by_buf.get(p_cand.buf.uid)
    if p_node_idx is None:
      continue
    sm = _match_softmax_chain(el, nodes, prod_by_id, p_node_idx)
    if sm is None:
      continue
    s_in, n_max, n_sum, _p_out, sm_ax, sm_idxs = sm
    if sm_ax != s_in.rank - 1:
      continue

    # Walk optional mask (where), optional pair bias (+ B / - B), and optional scale (mul) backwards from s_in to Q @ K^T
    cur_val = s_in
    cur_idx = prod_by_id.get(id(cur_val))
    extra_idxs: list[int] = []
    mask_arr: ArrayVal | None = None
    mask_fill: Expr | None = None
    bias_arr: ArrayVal | None = None
    bias_sign: int = 1
    scale_expr: Expr | None = None

    if cur_idx is not None and nodes[cur_idx].kind == "elementwise":
      op_m, _, _ = _probe_ew(el, nodes[cur_idx])
      if op_m == "select" and len(nodes[cur_idx].inputs) == 3:
        m_cond, m_then, m_else = nodes[cur_idx].inputs
        if (
          isinstance(m_cond, ArrayVal)
          and m_cond.elt is Bool
          and isinstance(m_else, Expr)
          and not isinstance(m_else, ArrayVal)
        ):
          mask_arr = m_cond
          mask_fill = m_else
          extra_idxs.append(cur_idx)
          cur_val = m_then
          cur_idx = prod_by_id.get(id(cur_val))
          if cur_idx is None and isinstance(cur_val, ArrayVal) and cur_val.buf is not None:
            cur_idx = prod_by_buf.get(cur_val.buf.uid)

    if cur_idx is not None and nodes[cur_idx].kind == "elementwise":
      op_b, _, _ = _probe_ew(el, nodes[cur_idx])
      if op_b in ("add", "sub") and len(nodes[cur_idx].inputs) == 2:
        b0, b1 = nodes[cur_idx].inputs
        if isinstance(b0, ArrayVal) and isinstance(b1, ArrayVal) and b0.rank >= 2 and b1.rank >= 2:
          # Pick whichever side traces back to (mul? ->) batched_matmul
          def _resolves_to_qk(cand: ArrayVal) -> bool:
            ci = prod_by_id.get(id(cand))
            if ci is None and cand.buf is not None:
              ci = prod_by_buf.get(cand.buf.uid)
            if ci is None:
              return False
            if _match_batched_matmul(el, nodes, prod_by_id, ci) is not None:
              return True
            if nodes[ci].kind == "elementwise":
              op_s, _, _ = _probe_ew(el, nodes[ci])
              if op_s == "mul" and len(nodes[ci].inputs) == 2:
                s0, s1 = nodes[ci].inputs
                inner = (
                  s0
                  if isinstance(s0, ArrayVal) and isinstance(s1, Expr)
                  else (s1 if isinstance(s1, ArrayVal) and isinstance(s0, Expr) else None)
                )
                if inner is not None:
                  ii = prod_by_id.get(id(inner))
                  if ii is None and inner.buf is not None:
                    ii = prod_by_buf.get(inner.buf.uid)
                  return ii is not None and _match_batched_matmul(el, nodes, prod_by_id, ii) is not None
            return False

          if _resolves_to_qk(b0):
            bias_arr = b1
            bias_sign = 1 if op_b == "add" else -1
            extra_idxs.append(cur_idx)
            cur_val = b0
            cur_idx = prod_by_id.get(id(cur_val))
            if cur_idx is None and cur_val.buf is not None:
              cur_idx = prod_by_buf.get(cur_val.buf.uid)
          elif op_b == "add" and _resolves_to_qk(b1):
            bias_arr = b0
            bias_sign = 1
            extra_idxs.append(cur_idx)
            cur_val = b1
            cur_idx = prod_by_id.get(id(cur_val))
            if cur_idx is None and cur_val.buf is not None:
              cur_idx = prod_by_buf.get(cur_val.buf.uid)

    if cur_idx is not None and nodes[cur_idx].kind == "elementwise":
      op_sc, _, _ = _probe_ew(el, nodes[cur_idx])
      if op_sc == "mul" and len(nodes[cur_idx].inputs) == 2:
        a0, a1 = nodes[cur_idx].inputs
        if isinstance(a0, ArrayVal) and isinstance(a1, Expr):
          scale_expr = a1
          extra_idxs.append(cur_idx)
          cur_val = a0
          cur_idx = prod_by_id.get(id(cur_val))
          if cur_idx is None and cur_val.buf is not None:
            cur_idx = prod_by_buf.get(cur_val.buf.uid)
        elif isinstance(a1, ArrayVal) and isinstance(a0, Expr):
          scale_expr = a0
          extra_idxs.append(cur_idx)
          cur_val = a1
          cur_idx = prod_by_id.get(id(cur_val))
          if cur_idx is None and cur_val.buf is not None:
            cur_idx = prod_by_buf.get(cur_val.buf.uid)

    if cur_idx is None:
      continue
    qk = _match_batched_matmul(el, nodes, prod_by_id, cur_idx)
    if qk is None:
      continue
    q_view, kt_view, qk_idxs = qk
    qk_first = nodes[qk_idxs[0]]
    pv_first = nodes[pv_idxs[0]]
    q_orig, kt_orig = qk_first.inputs[0], qk_first.inputs[1]
    v_orig = pv_first.inputs[1]
    if not (isinstance(q_orig, ArrayVal) and isinstance(kt_orig, ArrayVal) and isinstance(v_orig, ArrayVal)):
      continue
    perm = tuple(range(kt_view.rank - 2)) + (kt_view.rank - 1, kt_view.rank - 2)
    k_view = el.transpose(kt_view, perm)

    all_idxs = qk_idxs + extra_idxs + sm_idxs + pv_idxs
    if not _internal_ok(all_idxs, idx):
      continue
    if q_view.rank != k_view.rank or q_view.rank != v_view.rank:
      continue
    if bias_arr is not None and bias_arr.rank > q_view.rank:
      continue
    act_q = tape.is_active(el, q_orig)
    act_k = tape.is_active(el, kt_orig)
    act_v = tape.is_active(el, v_orig)
    act_b = bias_arr is not None and tape.is_active(el, bias_arr)
    if not (act_q or act_k or act_v or act_b):
      continue

    o_node = nodes[idx]
    m_out = n_max.out
    l_out = n_sum.out
    m_flat = el.reshape(m_out, m_out.shape[:-1], checked=False)
    l_flat = el.reshape(l_out, l_out.shape[:-1], checked=False)

    rep_inps = (q_orig, kt_orig, v_orig) + ((bias_arr,) if bias_arr is not None else ())
    rep = Node(
      "algebraic_vjp",
      rep_inps,
      (
        _bwd_flash_attn,
        (
          q_view,
          k_view,
          v_view,
          o_node.out,
          m_flat,
          l_flat,
          scale_expr,
          mask_arr,
          mask_fill,
          act_q,
          act_k,
          act_v,
          bias_arr,
          bias_sign,
          act_b,
        ),
      ),
    )
    rep.out = o_node.out
    rep.holder = o_node.holder
    rep.tick = o_node.tick
    rep.origin = o_node.origin
    replaced.update(all_idxs)
    replacements[idx] = rep

  # --- Pass 2: Cut Cross-Entropy Rematerialized VJP (H @ W -> max -> z=logits-m -> exp -> sum -> log; z[arange, y] - log_s) ---
  for idx in range(n):
    if idx in replaced:
      continue
    nd = nodes[idx]
    op_sub, _, _ = _probe_ew(el, nd)
    if op_sub != "sub" or len(nd.inputs) != 2:
      continue
    picked_val, log_s_val = nd.inputs
    # Match log_s = log(sum(exp(z), axis=1, keepdims=False))
    log_idx = prod_by_id.get(id(log_s_val))
    pick_idx = prod_by_id.get(id(picked_val))
    if log_idx is None or pick_idx is None:
      continue
    pick_real = _unwrap_alias(pick_idx, nodes, prod_by_id)
    if nodes[pick_real].kind != "gather":
      continue
    op_log, _, _ = _probe_ew(el, nodes[log_idx])
    if op_log != "log" or len(nodes[log_idx].inputs) != 1:
      continue
    s_val = nodes[log_idx].inputs[0]
    s_idx = prod_by_id.get(id(s_val))
    if s_idx is None or nodes[s_idx].kind != "reduce":
      continue
    s_op, s_ax, s_kd, s_act_a, s_act_i = nodes[s_idx].info
    if s_op != "add" or s_kd or not s_act_a or s_act_i:
      continue
    e_val = nodes[s_idx].inputs[0]
    e_idx = prod_by_id.get(id(e_val))
    if e_idx is None:
      continue
    op_e, _, _ = _probe_ew(el, nodes[e_idx])
    if op_e != "exp" or len(nodes[e_idx].inputs) != 1:
      continue
    z_val = nodes[e_idx].inputs[0]
    z_idx = prod_by_id.get(id(z_val))
    if z_idx is None:
      continue
    op_z, _, _ = _probe_ew(el, nodes[z_idx])
    if op_z != "sub" or len(nodes[z_idx].inputs) != 2:
      continue
    logits_val, m_val = nodes[z_idx].inputs
    m_idx = prod_by_id.get(id(m_val))
    if m_idx is None or nodes[m_idx].kind != "reduce":
      continue
    m_op, m_ax, m_kd, m_act_a, m_act_i = nodes[m_idx].info
    if m_op != "max" or not m_kd or not m_act_a or m_act_i or not _same_val(nodes[m_idx].inputs[0], logits_val):
      continue
    if not isinstance(logits_val, ArrayVal) or logits_val.rank != 2:
      continue
    if _axis_int(el, m_ax, 2) != 1 or _axis_int(el, s_ax, 2) != 1:
      continue
    # Check gather reads z_val (possibly through an alias!) with (arange, targets)
    g_base = nodes[pick_real].inputs[0]
    g_base_idx = prod_by_id.get(id(g_base))
    if g_base_idx is None and isinstance(g_base, ArrayVal) and g_base.buf is not None:
      g_base_idx = prod_by_buf.get(g_base.buf.uid)
    if g_base_idx is None:
      continue
    if _unwrap_alias(g_base_idx, nodes, prod_by_id) != z_idx:
      continue
    target_arr = _match_identity_row_gather(el, nodes[pick_real], logits_val.shape[0])
    if target_arr is None:
      continue
    # Check logits_val comes from 2D matmul(H, W)
    mm_idx = prod_by_id.get(id(logits_val))
    if mm_idx is None and logits_val.buf is not None:
      mm_idx = prod_by_buf.get(logits_val.buf.uid)
    if mm_idx is None or nodes[mm_idx].kind != "matmul":
      continue
    h_arr, w_arr = nodes[mm_idx].inputs
    if not (isinstance(h_arr, ArrayVal) and isinstance(w_arr, ArrayVal) and h_arr.rank == 2 and w_arr.rank == 2):
      continue
    act_h, act_w = nodes[mm_idx].info
    if not (act_h or act_w):
      continue
    all_idxs = list({mm_idx, m_idx, z_idx, e_idx, s_idx, log_idx, g_base_idx, pick_real, pick_idx, idx})
    if not _internal_ok(all_idxs, idx):
      continue
    rep = Node(
      "algebraic_vjp",
      (h_arr, w_arr),
      (_bwd_cce, (nodes[m_idx].out, nodes[s_idx].out, target_arr, act_h, act_w)),
    )
    rep.out = nd.out
    rep.holder = nd.holder
    rep.tick = nodes[mm_idx].tick
    rep.origin = nd.origin
    replaced.update(all_idxs)
    replacements[idx] = rep

  # --- Pass 2B: General Ephemeral-Pairwise Attention VJP (Softcap, Sigmoid, RBF, L1, Cosine, Cauchy) ---
  has_active_jvp = el.jvp is not None and not el.jvp.muted
  if not has_active_jvp:
    for idx in range(n):
      if idx in replaced:
        continue
      pv = _match_batched_matmul(el, nodes, prod_by_id, idx)
      if pv is None:
        continue
      p_cand, v_view, pv_idxs = pv
      p_node_idx = prod_by_id.get(id(p_cand))
      if p_node_idx is None and p_cand.buf is not None:
        p_node_idx = prod_by_buf.get(p_cand.buf.uid)
      if p_node_idx is None or p_node_idx in replaced:
        continue

      is_softmax = False
      m_flat = None
      l_flat = None
      sm_idxs: list[int] = []
      sm = _match_softmax_chain(el, nodes, prod_by_id, p_node_idx)
      if sm is not None:
        s_in, n_max, n_sum, _p_out, sm_ax, sm_idxs = sm
        if sm_ax != s_in.rank - 1:
          continue
        traced = _trace_score_ew_dag(el, nodes, prod_by_id, prod_by_buf, s_in)
        if traced is None:
          continue
        is_softmax = True
        m_out, l_out = n_max.out, n_sum.out
        m_flat = el.reshape(m_out, m_out.shape[:-1], checked=False)
        l_flat = el.reshape(l_out, l_out.shape[:-1], checked=False)
      else:
        # Direct weight attention: P = f_ew(S_0) -> P @ V (e.g. sigmoid(Q@K^T) @ V, exp(-gamma*d2) @ V)
        traced = _trace_score_ew_dag(el, nodes, prod_by_id, prod_by_buf, p_cand)
        if traced is None or not traced[2]:
          continue

      spec, ew_idxs, ew_nodes_topo, ext_inputs = traced
      if spec.q_view.rank != v_view.rank:
        continue
      pv_first = nodes[pv_idxs[0]]
      v_orig = pv_first.inputs[1]
      if not isinstance(v_orig, ArrayVal):
        continue
      all_idxs = list(set(spec.node_idxs) | set(ew_idxs) | set(sm_idxs) | set(pv_idxs))
      if not _internal_ok(all_idxs, idx):
        continue
      act_q = tape.is_active(el, spec.q_orig)
      act_k = tape.is_active(el, spec.k_orig)
      act_v = tape.is_active(el, v_orig)
      ext_active = [tape.is_active(el, ext) for ext in ext_inputs]
      if not (act_q or act_k or act_v or any(ext_active)):
        continue

      o_node = nodes[idx]
      rep_inps = (spec.q_orig, spec.k_orig, v_orig, *(ext for ext, a in zip(ext_inputs, ext_active) if a))
      rep = Node(
        "algebraic_vjp",
        rep_inps,
        (
          _bwd_ephemeral_pairwise_attn,
          (
            spec,
            ew_nodes_topo,
            ext_inputs,
            ext_active,
            v_view,
            o_node.out,
            m_flat,
            l_flat,
            is_softmax,
            act_q,
            act_k,
            act_v,
          ),
        ),
      )
      rep.out = o_node.out
      rep.holder = o_node.holder
      rep.tick = o_node.tick
      rep.origin = o_node.origin
      replaced.update(all_idxs)
      replacements[idx] = rep

  # --- Pass 2C: General Ephemeral-Pairwise Multi-Summary Row-Reduction VJP (Z-loss / Label-Smoothed CCE, LSE) ---
  if not has_active_jvp:
    # Compute nodes reachable backward from out_leaves (including through scalar el.defs such as np.mean)
    prod_by_var_uid: dict[int, int] = {nd.out.uid: i for i, nd in enumerate(nodes) if isinstance(nd.out, Var)}
    live_to_out: set[int] = set(out_idxs)
    seen_sc: set[int] = set()
    sc_stack: list[Expr] = [ol for ol in out_leaves if isinstance(ol, Expr)]
    while sc_stack:
      e_cur = sc_stack.pop()
      for x in ir.walk_expr(e_cur):
        if isinstance(x, Var) and x.uid not in seen_sc:
          seen_sc.add(x.uid)
          if x.uid in prod_by_var_uid:
            live_to_out.add(prod_by_var_uid[x.uid])
          if x.uid in el.defs:
            sc_stack.append(el.defs[x.uid])
    bfs = list(live_to_out)
    while bfs:
      cur = bfs.pop()
      for inp in nodes[cur].inputs:
        p = prod_by_id.get(id(inp))
        if p is None and isinstance(inp, ArrayVal) and inp.buf is not None:
          p = prod_by_buf.get(inp.buf.uid)
        elif p is None and isinstance(inp, Var):
          p = prod_by_var_uid.get(inp.uid)
        if p is not None and p < cur and p not in live_to_out:
          live_to_out.add(p)
          bfs.append(p)

    for s0_idx in range(n):
      if s0_idx in replaced:
        continue
      spec = _match_pairwise_score_producer(el, nodes, prod_by_id, prod_by_buf, s0_idx)
      if spec is None:
        continue
      if s0_idx in out_idxs or any(u in replaced for u in spec.node_idxs):
        continue

      # Walk forward along any single-consumer pure pointwise (*batch, M, N) chain from s0_idx
      s_cur_idx = s0_idx
      ew_idxs: list[int] = []
      ew_nodes_topo: list = []
      ext_inputs: list = []
      ext_seen: set[int] = set()
      while len(consumers[s_cur_idx]) == 1 and s_cur_idx not in out_idxs:
        nxt_i = next(iter(consumers[s_cur_idx]))
        if nxt_i in replaced:
          break
        nxt_nd = nodes[nxt_i]
        if nxt_nd.kind == "alias":
          ew_idxs.append(nxt_i)
          s_cur_idx = nxt_i
          continue
        if (
          _is_pure_scalar_ew_node(el, nxt_nd)
          and isinstance(nxt_nd.out, ArrayVal)
          and nxt_nd.out.rank == spec.s0_val.rank
          and not (isinstance(nxt_nd.out.shape[-1], Const) and int(nxt_nd.out.shape[-1].value) == 1)
        ):
          # Ensure no other input is a different O(M*N) computed tensor we don't own
          ok_ext = True
          cur_out = nodes[s_cur_idx].out
          for inp in nxt_nd.inputs:
            if _same_val(inp, cur_out):
              continue
            if isinstance(inp, ArrayVal):
              if inp.rank > spec.s0_val.rank:
                ok_ext = False
                break
            elif not isinstance(inp, Expr):
              ok_ext = False
              break
          if not ok_ext:
            break
          for inp in nxt_nd.inputs:
            if not _same_val(inp, cur_out) and id(inp) not in ext_seen:
              ext_seen.add(id(inp))
              ext_inputs.append(inp)
          ew_idxs.append(nxt_i)
          ew_nodes_topo.append(nxt_nd)
          s_cur_idx = nxt_i
          continue
        break

      if s_cur_idx in out_idxs or not consumers[s_cur_idx]:
        continue
      s_final_val = nodes[s_cur_idx].out
      if not isinstance(s_final_val, ArrayVal):
        continue
      s_rank = s_final_val.rank

      # Classify EVERY consumer of s_cur_idx into row summaries: LSE chain, target gather, or row sum!
      s_cons = sorted(consumers[s_cur_idx])
      cluster_internal: set[int] = set(spec.node_idxs) | set(ew_idxs)
      boundaries: list[tuple[int, str]] = []
      m_out_arr: ArrayVal | None = None
      s_out_arr: ArrayVal | None = None
      target_arr: ArrayVal | None = None
      used_cons: set[int] = set()

      # 1. Try to find LSE chain consuming s_cur_idx: m=max -> z=S-m -> e=exp(z) -> s=sum(e) -> log_s=log(s) -> lse=m+log_s
      lse_m_idx: int | None = None
      lse_z_idx: int | None = None
      for ci in s_cons:
        if ci in replaced:
          continue
        cnd = nodes[ci]
        if cnd.kind == "reduce":
          op, ax, kd, act_a, act_i = cnd.info
          if op == "max" and kd and act_a and not act_i and _axis_int(el, ax, s_rank) == s_rank - 1:
            lse_m_idx = ci
            break
      if lse_m_idx is not None:
        # Find z = S_final - m
        for ci in s_cons:
          if ci == lse_m_idx or ci in replaced:
            continue
          op_z, _, _ = _probe_ew(el, nodes[ci])
          if op_z == "sub" and len(nodes[ci].inputs) == 2:
            z0, z1 = nodes[ci].inputs
            p1 = prod_by_id.get(id(z1))
            if p1 is None and isinstance(z1, ArrayVal) and z1.buf is not None:
              p1 = prod_by_buf.get(z1.buf.uid)
            if _same_val(z0, s_final_val) and p1 == lse_m_idx:
              lse_z_idx = ci
              break
        if lse_z_idx is not None and len(consumers[lse_z_idx]) == 1:
          e_i = next(iter(consumers[lse_z_idx]))
          op_e, _, _ = _probe_ew(el, nodes[e_i])
          if op_e == "exp" and len(nodes[e_i].inputs) == 1 and len(consumers[e_i]) == 1:
            s_i = next(iter(consumers[e_i]))
            if nodes[s_i].kind == "reduce":
              sop, sax, _skd, sact_a, sact_i = nodes[s_i].info
              if (
                sop == "add"
                and sact_a
                and not sact_i
                and _axis_int(el, sax, s_rank) == s_rank - 1
                and len(consumers[s_i]) == 1
              ):
                log_i = next(iter(consumers[s_i]))
                op_lg, _, _ = _probe_ew(el, nodes[log_i])
                if op_lg == "log" and len(nodes[log_i].inputs) == 1 and len(consumers[log_i]) == 1:
                  add_i = next(iter(consumers[log_i]))
                  op_ad, _, _ = _probe_ew(el, nodes[add_i])
                  if op_ad == "add" and len(nodes[add_i].inputs) == 2:
                    a0, a1 = nodes[add_i].inputs
                    pa0 = prod_by_id.get(id(a0))
                    if pa0 is None and isinstance(a0, ArrayVal) and a0.buf is not None:
                      pa0 = prod_by_buf.get(a0.buf.uid)
                    pa1 = prod_by_id.get(id(a1))
                    if pa1 is None and isinstance(a1, ArrayVal) and a1.buf is not None:
                      pa1 = prod_by_buf.get(a1.buf.uid)
                    if {pa0, pa1} == {lse_m_idx, log_i}:
                      lse_nodes = {lse_m_idx, lse_z_idx, e_i, s_i, log_i, add_i}
                      if not (lse_nodes & replaced) and consumers[lse_m_idx] == {lse_z_idx, add_i}:
                        cluster_internal.update(lse_nodes - {add_i})
                        boundaries.append((add_i, "lse"))
                        m_out_arr = nodes[lse_m_idx].out
                        s_out_arr = nodes[s_i].out
                        used_cons.update({lse_m_idx, lse_z_idx})

      # 2. Match remaining consumers of s_cur_idx: target gather and/or row_sum
      all_cons_matched = True
      for ci in s_cons:
        if ci in used_cons:
          continue
        if ci in replaced:
          all_cons_matched = False
          break
        cnd = nodes[ci]
        if cnd.kind == "gather" and s_rank == 2 and target_arr is None:
          cand_target = _match_identity_row_gather(el, cnd, s_final_val.shape[0])
          if cand_target is not None:
            # Follow optional single trailing alias on gather output
            pk_out = ci
            if len(consumers[ci]) == 1:
              al_i = next(iter(consumers[ci]))
              if nodes[al_i].kind == "alias" and al_i not in replaced and ci not in out_idxs:
                cluster_internal.add(ci)
                pk_out = al_i
            boundaries.append((pk_out, "picked"))
            target_arr = cand_target
            used_cons.add(ci)
            continue
        if cnd.kind == "reduce":
          rop, rax, _rkd, ract_a, ract_i = cnd.info
          if rop == "add" and ract_a and not ract_i and _axis_int(el, rax, s_rank) == s_rank - 1:
            boundaries.append((ci, "row_sum"))
            used_cons.add(ci)
            continue
        all_cons_matched = False
        break

      if not all_cons_matched or not boundaries:
        continue
      # Only fire if we actually eliminate a nontrivial O(M*N) summary (LSE or multi-summary or ew_nodes)
      roles = {r for _, r in boundaries}
      if "lse" not in roles and len(boundaries) < 2 and not ew_nodes_topo:
        continue

      boundary_idxs = {b_idx for b_idx, _ in boundaries}
      cluster_all = cluster_internal | boundary_idxs
      if cluster_all & replaced:
        continue
      # Verify NO internal node escapes cluster_all or is a graph output
      internal_ok = True
      for u in cluster_internal:
        if u in out_idxs or not (consumers[u] <= cluster_all):
          internal_ok = False
          break
      if not internal_ok:
        continue

      live_b = [(b_idx, role) for b_idx, role in boundaries if b_idx in live_to_out]
      if not live_b:
        continue
      act_q = tape.is_active(el, spec.q_orig)
      act_k = tape.is_active(el, spec.k_orig)
      ext_active = [tape.is_active(el, ext) for ext in ext_inputs]
      if not (act_q or act_k or any(ext_active)):
        continue

      flush_idx, flush_role = min(live_b, key=lambda pair: pair[0])
      group = _EphemeralRowSummaryGroup(
        spec=spec,
        ew_nodes=ew_nodes_topo,
        ext_inputs=ext_inputs,
        ext_active=ext_active,
        m_out=m_out_arr,
        s_out=s_out_arr,
        target_arr=target_arr,
        active_q=act_q,
        active_k=act_k,
        flush_role=flush_role,
      )
      rep_inps = (spec.q_orig, spec.k_orig, *(ext for ext, a in zip(ext_inputs, ext_active) if a))
      for b_idx, role in boundaries:
        bnd = nodes[b_idx]
        rep = Node("algebraic_vjp", rep_inps, (_bwd_ephemeral_row_summary_member, (group, role)))
        rep.out = bnd.out
        rep.holder = bnd.holder
        rep.tick = bnd.tick
        rep.origin = bnd.origin
        replacements[b_idx] = rep
      replaced.update(cluster_all)

  # --- Pass 3: Standalone Softmax VJP ---
  for idx in range(n):
    if idx in replaced:
      continue
    sm = _match_softmax_chain(el, nodes, prod_by_id, idx)
    if sm is None:
      continue
    x_val, _n_max, _n_sum, p_out, ax, sm_idxs = sm
    if not _internal_ok(sm_idxs, idx):
      continue
    nd = nodes[idx]
    rep = Node("algebraic_vjp", (x_val,), (_bwd_softmax, (p_out, ax)))
    rep.out = nd.out
    rep.holder = nd.holder
    rep.tick = nodes[sm_idxs[0]].tick
    rep.origin = nd.origin
    replaced.update(sm_idxs)
    replacements[idx] = rep

  # --- Pass 4: Invariance-Driven Normalization VJP (LayerNorm, RMSNorm, GroupNorm, InstanceNorm, rsqrt) ---
  for idx in range(n):
    if idx in replaced:
      continue
    nm = _match_invariant_norm(el, nodes, prod_by_id, idx)
    if nm is None:
      continue
    x_val, scale_val, x_hat, axes, is_shift_inv, is_inv_std, sub, start_tick = nm
    if not _internal_ok(sub, idx):
      continue
    nd = nodes[idx]
    rep = Node("algebraic_vjp", (x_val,), (_bwd_norm, (scale_val, x_hat, axes, is_shift_inv, is_inv_std)))
    rep.out = nd.out
    rep.holder = nd.holder
    rep.tick = start_tick
    rep.origin = nd.origin
    replaced.update(sub)
    replacements[idx] = rep

  if not replacements:
    return

  new_nodes: list[Node] = []
  for idx, nd in enumerate(nodes):
    if idx in replacements:
      rep = replacements[idx]
      new_nodes.append(rep)
      if rep.out is not None and id(rep.out) in tape.delayed:
        tape.delayed[id(rep.out)] = rep
    elif idx not in replaced:
      new_nodes.append(nd)
  tape.nodes[:] = new_nodes


__all__ = ["ALGEBRAIC_AD_RULES", "AlgebraicADRule", "optimize_tape", "run_algebraic_vjp"]
