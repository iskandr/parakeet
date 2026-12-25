"""Backward Monoidal Tile Fusion (Law 2): fuses post-AD ``IndexMap`` chains into
zero-``O(T^2)`` / zero-``O(M*V)`` SRAM-tiled ``IndexTile`` operators:

* ``fuse_flash_bwd``: FlashAttention backward (``MonoidalTilePlan(kind="flash_monoid_bwd")``),
  supporting 2D/3D/4D batched attention, causal/arbitrary masks (with Law 5 affine
  tile-interval pruning), scale, pair bias (full or broadcast), and 3D IPA coordinates.
* ``fuse_cce_bwd``: Cut Cross-Entropy / LogSumExp backward
  (``MonoidalTilePlan(kind="cce_bwd")`` when ``dW`` is ``(K, V)`` and ``tgt`` is
  present, or a general zero-``O(M*V)`` tiled loop for ``(V, K)`` / pure-LSE forms).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..ndtypes import Bool, BufType, ScalarType
from ..syntax import ir, ops
from ..syntax.clone import Cloner
from ..syntax.ir import (
  Alloc,
  Assign,
  Cast,
  Check,
  Const,
  Expr,
  ForRange,
  IndexMap,
  IndexReduce,
  IndexScatter,
  IndexTile,
  Load,
  MonoidalTilePlan,
  Prim,
  Release,
  ReleaseScope,
  ScatterUpdate,
  Scope,
  Stmt,
  Store,
  TileStage,
  Var,
)
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, imul
from .ad_builders import (
  build_stage as _build_stage,
)
from .ad_builders import (
  inline_stage as _inline_stage,
)
from .ad_builders import (
  rebind_stage_batch as _rebind_stage_batch,
)
from .analysis import BufferInfo, IndexFacts
from .lowering import row_major_index


def _resolve_local(e: Expr, vals: dict[int, Expr], budget: int = 16) -> Expr:
  cur = e
  for _ in range(budget):
    if isinstance(cur, Var) and cur.uid in vals:
      cur = vals[cur.uid]
    else:
      break
  return cur


def _expr_uses_uids(e: Expr, uids: set[int]) -> bool:
  for n in ir.walk_expr(e):
    if isinstance(n, Var) and n.uid in uids:
      return True
  return False


def _stmt_reads_any_buf(s: Stmt, bufs: set[int]) -> bool:
  for sub in ir.walk_stmts([s]):
    for e in ir.stmt_exprs(sub):
      for n in ir.walk_expr(e):
        if isinstance(n, Load) and n.buf.uid in bufs:
          return True
  return False


def _stmt_writes_any_buf(s: Stmt, bufs: set[int]) -> bool:
  for sub in ir.walk_stmts([s]):
    if isinstance(sub, Store) and sub.buf.uid in bufs:
      return True
  return False


def _buf_read_counts(stmts: list[Stmt], uids: set[int]) -> dict[int, int]:
  counts = {u: 0 for u in uids}
  for st in stmts:
    for sub in ir.walk_stmts([st]):
      for e in ir.stmt_exprs(sub):
        for n in ir.walk_expr(e):
          if isinstance(n, Load) and n.buf.uid in counts:
            counts[n.buf.uid] += 1
  return counts


def _emit_dot_stage(
  blk: list[Stmt],
  dim: Expr,
  stage_a: TileStage,
  row_a: Expr,
  stage_b: TileStage,
  row_b: Expr,
  elt: ScalarType,
  prefix: str,
) -> Var:
  acc = Var(f"{prefix}_acc", elt)
  blk.append(Assign(acc, Const(0.0, elt)))
  k = Var(f"{prefix}_k", I)
  k_blk: list[Stmt] = []
  av = _inline_stage(stage_a, (row_a, k), k_blk)
  bv = _inline_stage(stage_b, (row_b, k), k_blk)
  k_blk.append(Assign(acc, ops.prim("add", (acc, ops.prim("mul", (av, bv), elt)), elt)))
  blk.append(ForRange(k, ZERO, dim, ONE, k_blk, Scope("loop"), simd=True, reduction=("add", [acc])))
  return acc


def _emit_axpy_buf(
  blk: list[Stmt],
  dim: Expr,
  dest_buf: Var,
  dest_row_base: Expr,
  src_st: TileStage,
  src_row: Expr,
  coeff: Expr,
  elt: ScalarType,
  prefix: str,
  col_stride: Expr = ONE,
) -> None:
  base = Var(f"{prefix}_b", I)
  blk.append(Assign(base, dest_row_base))
  d = Var(f"{prefix}_d", I)
  d_blk: list[Stmt] = []
  sv = _inline_stage(src_st, (src_row, d), d_blk)
  unit_stride = isinstance(col_stride, Const) and col_stride.value == 1
  pos = iadd(base, d) if unit_stride else iadd(base, imul(d, col_stride))
  d_blk.append(Store(dest_buf, pos, ops.prim("add", (Load(dest_buf, pos), ops.prim("mul", (coeff, sv), elt)), elt)))
  blk.append(ForRange(d, ZERO, dim, ONE, d_blk, Scope("loop"), simd=unit_stride))


def _emit_axpy_pair_buf(
  blk: list[Stmt],
  dim: Expr,
  dq_buf: Var | None,
  dq_row_base: Expr,
  dk_buf: Var | None,
  dk_row_base: Expr,
  q_st: TileStage,
  i_lp: Expr,
  k_st: TileStage,
  j_lp: Expr,
  coeff: Expr,
  elt: ScalarType,
  prefix: str,
  dq_col_stride: Expr = ONE,
  dk_col_stride: Expr = ONE,
) -> None:
  dk_base = Var(f"{prefix}_dkb", I)
  dq_base = Var(f"{prefix}_dqb", I)
  if dk_buf is not None:
    blk.append(Assign(dk_base, dk_row_base))
  if dq_buf is not None:
    blk.append(Assign(dq_base, dq_row_base))
  k = Var(f"{prefix}_k", I)
  k_blk: list[Stmt] = []
  dq_unit = isinstance(dq_col_stride, Const) and dq_col_stride.value == 1
  dk_unit = isinstance(dk_col_stride, Const) and dk_col_stride.value == 1
  if dk_buf is not None:
    qv = _inline_stage(q_st, (i_lp, k), k_blk)
    dk_pos = iadd(dk_base, k) if dk_unit else iadd(dk_base, imul(k, dk_col_stride))
    k_blk.append(Store(dk_buf, dk_pos, ops.prim("add", (Load(dk_buf, dk_pos), ops.prim("mul", (coeff, qv), elt)), elt)))
  if dq_buf is not None:
    kv = _inline_stage(k_st, (j_lp, k), k_blk)
    dq_pos = iadd(dq_base, k) if dq_unit else iadd(dq_base, imul(k, dq_col_stride))
    k_blk.append(Store(dq_buf, dq_pos, ops.prim("add", (Load(dq_buf, dq_pos), ops.prim("mul", (coeff, kv), elt)), elt)))
  simd_ok = (dk_buf is None or dk_unit) and (dq_buf is None or dq_unit)
  blk.append(ForRange(k, ZERO, dim, ONE, k_blk, Scope("loop"), simd=simd_ok))


def _unwrap_score_expr(
  s_expr: Expr,
  dot_var: Var,
  sq_var: Var | None,
  s_map: IndexMap,
  i_var: Var,
  j_var: Var,
  elt: ScalarType,
  assign_map: dict[int, Assign],
  order_map: dict[int, int],
  vals: dict[int, Expr],
  facts: IndexFacts,
) -> (
  tuple[
    Expr | None,  # score_scale
    TileStage | None,  # bias_stage
    int,  # bias_sign (+1 or -1)
    Expr | None,  # ipa_gamma
    Expr | None,  # mask_cond
    Var | None,  # mask_buf
    Expr | None,  # mask_index
    Expr | None,  # mask_fill
  ]
  | None
):
  """Parse ``select(mask, ((dot * scale) [- gamma * sq] [+/- bias]), fill)`` from an attention score expr."""
  from .monoid_tile import _parse_scaled_var

  m_dim, n_dim = s_map.shape[-2], s_map.shape[-1]
  inner_uids = {v.uid for v in s_map.index} | set(vals)
  cur = _resolve_local(s_expr, vals)

  mask_cond: Expr | None = None
  mask_buf: Var | None = None
  mask_index: Expr | None = None
  mask_fill: Expr | None = None

  # 1. Optional outer select(mask, score, fill)
  if isinstance(cur, Prim) and cur.op == "select" and len(cur.args) == 3:
    c_e, t_e, f_e = cur.args
    t_r, f_r = _resolve_local(t_e, vals), _resolve_local(f_e, vals)
    c_r = _resolve_local(c_e, vals)
    if not _expr_uses_uids(f_r, inner_uids):
      if isinstance(c_r, Load) and c_r.buf.type.elt is Bool:
        mask_buf = c_r.buf
        mask_index = c_r.index
      elif not any(isinstance(x, Load) for x in ir.walk_expr(c_r)):
        mask_cond = c_r
      else:
        return None
      mask_fill = f_r
      cur = t_r
    elif not _expr_uses_uids(t_r, inner_uids):
      if not any(isinstance(x, Load) for x in ir.walk_expr(c_r)):
        mask_cond = ops.prim("not", (c_r,), Bool)
      else:
        return None
      mask_fill = t_r
      cur = f_r
    else:
      return None

  # Helper: does expr reference dot_var / sq_var?
  def _has_var(ex: Expr, target: Var | None) -> bool:
    if target is None:
      return False
    return _expr_uses_uids(ex, {target.uid})

  # 2. Optional additive/subtractive pair bias (and/or IPA - gamma * sq_var)
  bias_stage: TileStage | None = None
  bias_sign: int = 1
  ipa_gamma: Expr | None = None

  def _parse_ipa_term(ex: Expr) -> Expr | None:
    if sq_var is None:
      return None
    ok, sc = _parse_scaled_var(_resolve_local(ex, vals), sq_var, inner_uids, elt)
    if not ok:
      return None
    return Const(1.0, elt) if sc is None else sc

  # Peel up to 2 additive/subtractive layers (e.g. (dot * scale - gamma * sq) + bias)
  for _ in range(2):
    if isinstance(cur, Prim) and cur.op in ("add", "sub") and len(cur.args) == 2:
      a0, a1 = _resolve_local(cur.args[0], vals), _resolve_local(cur.args[1], vals)
      d0 = _has_var(a0, dot_var)
      d1 = _has_var(a1, dot_var)
      if d0 and not d1:
        # Check if a1 is IPA gamma * sq_var (only valid under sub, or add with negative gamma)
        if ipa_gamma is None and sq_var is not None and _has_var(a1, sq_var):
          g = _parse_ipa_term(a1)
          if g is None:
            return None
          ipa_gamma = g if cur.op == "sub" else ops.prim("neg", (g,), elt)
          cur = a0
          continue
        if bias_stage is None and not _has_var(a1, sq_var):
          bias_stage = _build_stage(a1, (i_var, j_var), (m_dim, n_dim), assign_map, order_map, "bbias")
          bias_sign = 1 if cur.op == "add" else -1
          cur = a0
          continue
      elif d1 and not d0 and cur.op == "add":
        if ipa_gamma is None and sq_var is not None and _has_var(a0, sq_var):
          g = _parse_ipa_term(a0)
          if g is None:
            return None
          ipa_gamma = ops.prim("neg", (g,), elt)
          cur = a1
          continue
        if bias_stage is None and not _has_var(a0, sq_var):
          bias_stage = _build_stage(a0, (i_var, j_var), (m_dim, n_dim), assign_map, order_map, "bbias")
          bias_sign = 1
          cur = a1
          continue
    break

  if sq_var is not None and ipa_gamma is None:
    return None

  # 3. Match dot_var [* scale]
  ok, scale_e = _parse_scaled_var(cur, dot_var, inner_uids, elt)
  if not ok:
    return None
  return scale_e, bias_stage, bias_sign, ipa_gamma, mask_cond, mask_buf, mask_index, mask_fill


@dataclass
class _FlashBwdSeed:
  """Parsed score+probability recomputation (either standalone ``P_remat`` or fused into ``dS``)."""

  stmt_idx: int
  stmt: IndexMap
  batch_shape: tuple[Expr, ...]
  batch_index: tuple[Var, ...]
  m_dim: Expr
  n_dim: Expr
  k_dim: Expr
  elt: ScalarType
  i_var: Var
  j_var: Var
  q_stage: TileStage
  k_stage: TileStage
  scale: Expr | None
  bias_stage: TileStage | None
  bias_sign: int
  ipa_xq_stage: TileStage | None
  ipa_xk_stage: TileStage | None
  ipa_c_dim: Expr | None
  ipa_gamma: Expr | None
  mask_cond: Expr | None
  mask_buf: Var | None
  mask_index: Expr | None
  mask_fill: Expr | None
  m_buf: Var
  l_buf: Var
  # Either standalone P_remat (ds_buf is None) OR fused dS (p_buf is None, ds_buf/d_buf/do_stage/v_stage set)
  p_buf: Var | None
  ds_buf: Var | None
  d_buf: Var | None
  d_dim: Expr | None
  do_stage: TileStage | None
  v_stage: TileStage | None


def _match_flash_bwd_seed(s: Stmt, idx: int, facts: IndexFacts) -> _FlashBwdSeed | None:
  """Match either:
  * Shape A: ``P_remat[*B, i, j] = exp(score(Q@K^T) - m[*B, i]) / l[*B, i]``
  * Shape B: ``dS[*B, i, j] = (exp(score(Q@K^T) - m[*B, i]) / l[*B, i]) * (dot(dO, V) - D[*B, i])``
  """
  from .monoid_tile import _analyze_red_contraction

  if not isinstance(s, IndexMap) or s.ordered or len(s.shape) < 2 or s.scope.owned:
    return None
  body = [t for t in s.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  if any(not isinstance(t, (Assign, IndexReduce, Store, Check)) for t in body):
    return None
  stores = [t for t in body if isinstance(t, Store)]
  if len(stores) != 1 or stores[0].atomic is not None:
    return None
  store = stores[0]

  batch_shape = s.shape[:-2]
  batch_index = s.index[:-2]
  m_dim, n_dim = s.shape[-2], s.shape[-1]
  i_var, j_var = s.index[-2], s.index[-1]
  s_index_uids = {v.uid for v in s.index}

  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  assign_map: dict[int, Assign] = {}
  order_map: dict[int, int] = {}
  for pos, t in enumerate(body):
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
      assign_map[t.var.uid] = t
      order_map[t.var.uid] = pos

  full_idx = row_major_index(s.index, (*batch_shape, m_dim, n_dim))
  row_idx = row_major_index(s.index[:-1], (*batch_shape, m_dim))
  if not f_facts.same_expr(store.index, full_idx):
    return None

  reds = [(pos, t) for pos, t in enumerate(body) if isinstance(t, IndexReduce)]
  if not (1 <= len(reds) <= 3):
    return None

  base_assigns = [t for t in body if isinstance(t, Assign)]

  # Analyze each IndexReduce as a dot or sqdist contraction between (i_var, j_var)
  dot_reds: list[tuple[int, Expr, TileStage, TileStage, Var, ScalarType]] = []
  sq_reds: list[tuple[int, Expr, TileStage, TileStage, Var, ScalarType]] = []
  for pos, red in reds:
    an = _analyze_red_contraction(
      red, i_var, j_var, s_index_uids, [a for a in base_assigns if order_map[a.var.uid] < pos]
    )
    if an is None:
      return None
    op_kind, rdim, st_a, st_b, rvar, _, _ = an
    elt_r = rvar.type.strong
    if op_kind == "dot":
      dot_reds.append((pos, rdim, st_a, st_b, rvar, elt_r))
    elif op_kind == "sqdist":
      sq_reds.append((pos, rdim, st_a, st_b, rvar, elt_r))
    else:
      return None

  if not dot_reds or len(sq_reds) > 1 or len(dot_reds) > 2:
    return None

  elt = store.buf.type.elt
  if any(r[5] is not elt for r in dot_reds) or any(r[5] is not elt for r in sq_reds):
    return None

  def _match_prob_expr(pe: Expr) -> tuple[Expr, Var, Var] | None:
    p_r = _resolve_local(pe, vals)
    if not (isinstance(p_r, Prim) and p_r.op == "div" and len(p_r.args) == 2):
      return None
    num, den = _resolve_local(p_r.args[0], vals), _resolve_local(p_r.args[1], vals)
    if not (isinstance(den, Load) and f_facts.same_expr(den.index, row_idx)):
      return None
    if not (isinstance(num, Prim) and num.op == "exp" and len(num.args) == 1):
      return None
    sub_e = _resolve_local(num.args[0], vals)
    if not (isinstance(sub_e, Prim) and sub_e.op == "sub" and len(sub_e.args) == 2):
      return None
    lhs, rhs = _resolve_local(sub_e.args[0], vals), _resolve_local(sub_e.args[1], vals)
    if not (isinstance(rhs, Load) and f_facts.same_expr(rhs.index, row_idx)):
      return None
    return lhs, rhs.buf, den.buf

  sv = _resolve_local(store.value, vals)

  # --- Case 1: Shape A (standalone P_remat) ---
  if len(dot_reds) == 1:
    prob_m = _match_prob_expr(sv)
    if prob_m is None:
      return None
    score_e, m_buf, l_buf = prob_m
    _, k_dim, q_st, k_st, qk_var, _ = dot_reds[0]
    sq_var = sq_reds[0][4] if sq_reds else None
    parsed = _unwrap_score_expr(score_e, qk_var, sq_var, s, i_var, j_var, elt, assign_map, order_map, vals, f_facts)
    if parsed is None:
      return None
    scale_e, bias_st, bias_sign, ipa_gamma, m_cond, m_b, m_idx, m_fill = parsed
    return _FlashBwdSeed(
      stmt_idx=idx,
      stmt=s,
      batch_shape=batch_shape,
      batch_index=batch_index,
      m_dim=m_dim,
      n_dim=n_dim,
      k_dim=k_dim,
      elt=elt,
      i_var=i_var,
      j_var=j_var,
      q_stage=q_st,
      k_stage=k_st,
      scale=scale_e,
      bias_stage=bias_st,
      bias_sign=bias_sign,
      ipa_xq_stage=sq_reds[0][2] if sq_reds else None,
      ipa_xk_stage=sq_reds[0][3] if sq_reds else None,
      ipa_c_dim=sq_reds[0][1] if sq_reds else None,
      ipa_gamma=ipa_gamma,
      mask_cond=m_cond,
      mask_buf=m_b,
      mask_index=m_idx,
      mask_fill=m_fill,
      m_buf=m_buf,
      l_buf=l_buf,
      p_buf=store.buf,
      ds_buf=None,
      d_buf=None,
      d_dim=None,
      do_stage=None,
      v_stage=None,
    )

  # --- Case 2: Shape B (fused P_remat * (dP - D) -> dS) ---
  if not (isinstance(sv, Prim) and sv.op == "mul" and len(sv.args) == 2):
    return None
  a0, a1 = _resolve_local(sv.args[0], vals), _resolve_local(sv.args[1], vals)
  prob_m = _match_prob_expr(a0)
  diff_e = a1
  if prob_m is None:
    prob_m = _match_prob_expr(a1)
    diff_e = a0
  if prob_m is None:
    return None
  score_e, m_buf, l_buf = prob_m
  if not (isinstance(diff_e, Prim) and diff_e.op == "sub" and len(diff_e.args) == 2):
    return None
  dp_e, d_e = _resolve_local(diff_e.args[0], vals), _resolve_local(diff_e.args[1], vals)
  if not (isinstance(d_e, Load) and f_facts.same_expr(d_e.index, row_idx)):
    return None
  if not isinstance(dp_e, Var):
    return None
  # Identify which dot_red is dP (matches dp_e) and which is Q @ K^T
  if dot_reds[0][4].uid == dp_e.uid:
    dp_red, qk_red = dot_reds[0], dot_reds[1]
  elif dot_reds[1][4].uid == dp_e.uid:
    qk_red, dp_red = dot_reds[0], dot_reds[1]
  else:
    return None

  _, k_dim, q_st, k_st, qk_var, _ = qk_red
  _, d_dim, do_st, v_st, _, _ = dp_red
  sq_var = sq_reds[0][4] if sq_reds else None
  parsed = _unwrap_score_expr(score_e, qk_var, sq_var, s, i_var, j_var, elt, assign_map, order_map, vals, f_facts)
  if parsed is None:
    return None
  scale_e, bias_st, bias_sign, ipa_gamma, m_cond, m_b, m_idx, m_fill = parsed
  return _FlashBwdSeed(
    stmt_idx=idx,
    stmt=s,
    batch_shape=batch_shape,
    batch_index=batch_index,
    m_dim=m_dim,
    n_dim=n_dim,
    k_dim=k_dim,
    elt=elt,
    i_var=i_var,
    j_var=j_var,
    q_stage=q_st,
    k_stage=k_st,
    scale=scale_e,
    bias_stage=bias_st,
    bias_sign=bias_sign,
    ipa_xq_stage=sq_reds[0][2] if sq_reds else None,
    ipa_xk_stage=sq_reds[0][3] if sq_reds else None,
    ipa_c_dim=sq_reds[0][1] if sq_reds else None,
    ipa_gamma=ipa_gamma,
    mask_cond=m_cond,
    mask_buf=m_b,
    mask_index=m_idx,
    mask_fill=m_fill,
    m_buf=m_buf,
    l_buf=l_buf,
    p_buf=None,
    ds_buf=store.buf,
    d_buf=d_e.buf,
    d_dim=d_dim,
    do_stage=do_st,
    v_stage=v_st,
  )


def _match_ds_map_from_p(
  s: IndexMap,
  p_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  elt: ScalarType,
  facts: IndexFacts,
) -> tuple[Var, Var, Expr, TileStage, TileStage, tuple[Var, ...], Var | None] | None:
  """Match ``dS[*B, i, j] = P_remat[*B, i, j] * (dot(dO, V) - D[*B, i])``
  (optionally with a sibling-fused ``dBias[*B, i, j] = dS`` / ``-dS`` store)."""
  from .monoid_tile import _analyze_red_contraction

  if s.ordered or len(s.shape) != len(batch_shape) + 2 or s.scope.owned:
    return None
  if not facts.same_shape(s.shape, (*batch_shape, m_dim, n_dim)):
    return None
  body = [t for t in s.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  if any(not isinstance(t, (Assign, IndexReduce, Store)) for t in body):
    return None
  reds = [(pos, t) for pos, t in enumerate(body) if isinstance(t, IndexReduce)]
  stores = [t for t in body if isinstance(t, Store)]
  if len(reds) != 1 or not (1 <= len(stores) <= 2) or any(st.atomic is not None for st in stores):
    return None
  r_pos, red = reds[0]
  store = stores[0]
  if store.buf.type.elt is not elt:
    return None

  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value

  full_idx = row_major_index(s.index, (*batch_shape, m_dim, n_dim))
  row_idx = row_major_index(s.index[:-1], (*batch_shape, m_dim))
  if not f_facts.same_expr(store.index, full_idx):
    return None

  an = _analyze_red_contraction(
    red, s.index[-2], s.index[-1], {v.uid for v in s.index}, [t for t in body[:r_pos] if isinstance(t, Assign)]
  )
  if an is None or an[0] != "dot":
    return None
  _, d_dim, do_st, v_st, dp_var, _, _ = an
  if dp_var.type.strong is not elt:
    return None

  def _is_ds_expr(sv_e: Expr) -> Var | None:
    sv = _resolve_local(sv_e, vals)
    if not (isinstance(sv, Prim) and sv.op == "mul" and len(sv.args) == 2):
      return None
    a0, a1 = _resolve_local(sv.args[0], vals), _resolve_local(sv.args[1], vals)
    is_p0 = isinstance(a0, Load) and a0.buf is p_buf and f_facts.same_expr(a0.index, full_idx)
    is_p1 = isinstance(a1, Load) and a1.buf is p_buf and f_facts.same_expr(a1.index, full_idx)
    if not (is_p0 or is_p1):
      return None
    diff_e = a1 if is_p0 else a0
    if not (isinstance(diff_e, Prim) and diff_e.op == "sub" and len(diff_e.args) == 2):
      return None
    lhs, rhs = _resolve_local(diff_e.args[0], vals), _resolve_local(diff_e.args[1], vals)
    if not (isinstance(lhs, Var) and lhs.uid == dp_var.uid):
      return None
    if not (isinstance(rhs, Load) and f_facts.same_expr(rhs.index, row_idx)):
      return None
    return rhs.buf

  d_buf_res = _is_ds_expr(store.value)
  if d_buf_res is None:
    return None
  db_buf: Var | None = None
  if len(stores) == 2:
    st2 = stores[1]
    if st2.buf.type.elt is not elt or not f_facts.same_expr(st2.index, full_idx):
      return None
    sv2 = _resolve_local(st2.value, vals)
    # Match identical dS, -dS, or select(mask, dS, 0)
    if (
      _is_ds_expr(sv2) is not None
      or (isinstance(sv2, Prim) and sv2.op == "neg" and len(sv2.args) == 1 and _is_ds_expr(sv2.args[0]) is not None)
      or (
        isinstance(sv2, Prim)
        and sv2.op == "select"
        and len(sv2.args) == 3
        and isinstance(_resolve_local(sv2.args[2], vals), Const)
        and float(_resolve_local(sv2.args[2], vals).value) == 0.0  # type: ignore[union-attr]
        and _is_ds_expr(sv2.args[1]) is not None
      )
    ):
      db_buf = st2.buf
    else:
      return None
  return store.buf, d_buf_res, d_dim, do_st, v_st, s.index[:-2], db_buf


def _match_bwd_grad_contraction(
  s: IndexMap,
  target_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  elt: ScalarType,
  facts: IndexFacts,
  *,
  reduce_axis: str,  # "m" (reduces over i in M -> out is (*B, N, D/K)) or "n" (reduces over j in N -> out is (*B, M, K))
) -> tuple[Var, Expr, TileStage, tuple[Var, ...]] | None:
  """Match a gradient contraction ``out[*B, out_r, out_c] = sum_{red} (mod(target_buf[*B, i, j]) * other[*B, red, out_c])``."""
  if s.ordered or len(s.shape) != len(batch_shape) + 2 or s.scope.owned:
    return None
  out_r_dim = n_dim if reduce_axis == "m" else m_dim
  red_dim_exp = m_dim if reduce_axis == "m" else n_dim
  if not facts.same_shape(s.shape[:-1], (*batch_shape, out_r_dim)):
    return None
  body = [t for t in s.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  if any(not isinstance(t, (Assign, IndexReduce, Store)) for t in body):
    return None
  reds = [(pos, t) for pos, t in enumerate(body) if isinstance(t, IndexReduce)]
  stores = [t for t in body if isinstance(t, Store)]
  if len(reds) != 1 or len(stores) != 1 or stores[0].atomic is not None:
    return None
  r_pos, red = reds[0]
  store = stores[0]
  if store.buf.type.elt is not elt:
    return None
  if (
    len(red.shape) != 1
    or not facts.same_expr(red.shape[0], red_dim_exp)
    or len(red.folds) != 1
    or red.where is not None
  ):
    return None
  f = red.folds[0]
  if f.op != "add" or f.carries or f.combine or not (isinstance(f.init, Const) and float(f.init.value) == 0.0):
    return None

  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  assign_map: dict[int, Assign] = {}
  order_map: dict[int, int] = {}
  for pos, t in enumerate((*body[:r_pos], *red.body, *body[r_pos + 1 :])):
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
      assign_map[t.var.uid] = t
      order_map[t.var.uid] = pos

  out_c_dim = s.shape[-1]
  expected_out_idx = row_major_index(s.index, (*batch_shape, out_r_dim, out_c_dim))
  if not f_facts.same_expr(store.index, expected_out_idx):
    return None
  if _resolve_local(store.value, vals) is not f.result:
    return None

  fv = _resolve_local(f.value, vals)
  if not (isinstance(fv, Prim) and fv.op == "mul" and len(fv.args) == 2):
    return None

  b_idx = s.index[:-2]
  out_r = s.index[-2]
  out_c = s.index[-1]
  r_var = red.index[0]
  if reduce_axis == "m":
    expected_tgt_idx = row_major_index((*b_idx, r_var, out_r), (*batch_shape, m_dim, n_dim))
  else:
    expected_tgt_idx = row_major_index((*b_idx, out_r, r_var), (*batch_shape, m_dim, n_dim))

  def _uses_target_buf_clean(ex: Expr) -> bool:
    found = False
    stack: list[Expr] = [ex]
    seen_vars: set[int] = set()
    while stack:
      cur = stack.pop()
      for n in ir.walk_expr(cur):
        if isinstance(n, Var) and n.uid in vals and n.uid not in seen_vars:
          seen_vars.add(n.uid)
          stack.append(vals[n.uid])
        elif isinstance(n, Load) and n.buf is target_buf:
          if not f_facts.same_expr(n.index, expected_tgt_idx):
            return False
          found = True
    return found

  a0, a1 = _resolve_local(fv.args[0], vals), _resolve_local(fv.args[1], vals)
  t0, t1 = _uses_target_buf_clean(a0), _uses_target_buf_clean(a1)
  if t0 == t1:
    return None
  other_e = a1 if t0 else a0
  if _expr_uses_uids(other_e, {out_r.uid}):
    return None
  other_st = _build_stage(other_e, (r_var, out_c), (red_dim_exp, out_c_dim), assign_map, order_map, "bgrad")
  return store.buf, out_c_dim, other_st, b_idx


def _match_db_map(
  s: IndexMap,
  ds_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  elt: ScalarType,
  facts: IndexFacts,
) -> tuple[Var, tuple[bool, ...]] | None:
  """Match ``dBias`` consumer of ``dS`` (either full ``(*B, M, N)`` copy or broadcast-reduced over leading batch dims)."""
  if s.ordered or s.scope.owned:
    return None
  body = [t for t in s.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  stores = [t for t in body if isinstance(t, Store)]
  if len(stores) != 1 or stores[0].atomic is not None or stores[0].buf.type.elt is not elt:
    return None
  store = stores[0]
  # Full (*B, M, N) pointwise copy: dBias[*B, i, j] = [select(mask, dS, 0)] or -dS
  if len(s.shape) == len(batch_shape) + 2 and facts.same_shape(s.shape, (*batch_shape, m_dim, n_dim)):
    if any(not isinstance(t, (Assign, Store)) for t in body):
      return None
    f_facts = facts.fork()
    vals: dict[int, Expr] = {}
    for t in body:
      f_facts.record_stmt(t)
      if isinstance(t, Assign):
        vals[t.var.uid] = t.value
    full_idx = row_major_index(s.index, (*batch_shape, m_dim, n_dim))
    if not f_facts.same_expr(store.index, full_idx):
      return None
    sv = _resolve_local(store.value, vals)
    ds_loads: list[Load] = []
    stack: list[Expr] = [sv]
    seen_v: set[int] = set()
    while stack:
      cur = stack.pop()
      for n in ir.walk_expr(cur):
        if isinstance(n, Var) and n.uid in vals and n.uid not in seen_v:
          seen_v.add(n.uid)
          stack.append(vals[n.uid])
        elif isinstance(n, Load) and n.buf is ds_buf:
          ds_loads.append(n)
    if len(ds_loads) == 1 and f_facts.same_expr(ds_loads[0].index, full_idx):
      return store.buf, (False,) * len(batch_shape)
  return None


def _match_ipa_coord_grad(
  s: IndexMap,
  ds_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  c_dim: Expr,
  elt: ScalarType,
  facts: IndexFacts,
  *,
  side: str,  # "xq" (shape (*B, M, C), red N) or "xk" (shape (*B, N, C), red M)
) -> Var | None:
  """Match IPA coordinate gradient ``dXq[*B, i, c] = sum_j (-2*gamma*dS[*B,i,j]*(Xq[*B,i,c] - Xk[*B,j,c]))``
  (or ``dXk[*B, j, c] = sum_i (+2*gamma*dS[*B,i,j]*(Xq[*B,i,c] - Xk[*B,j,c]))``)."""
  out_r_dim = m_dim if side == "xq" else n_dim
  red_dim_exp = n_dim if side == "xq" else m_dim
  if s.ordered or len(s.shape) != len(batch_shape) + 2 or s.scope.owned:
    return None
  if not facts.same_shape(s.shape, (*batch_shape, out_r_dim, c_dim)):
    return None
  body = [t for t in s.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  reds = [(pos, t) for pos, t in enumerate(body) if isinstance(t, IndexReduce)]
  stores = [t for t in body if isinstance(t, Store)]
  if len(reds) != 1 or len(stores) != 1 or stores[0].atomic is not None:
    return None
  r_pos, red = reds[0]
  store = stores[0]
  if store.buf.type.elt is not elt:
    return None
  if (
    len(red.shape) != 1
    or not facts.same_expr(red.shape[0], red_dim_exp)
    or len(red.folds) != 1
    or red.where is not None
  ):
    return None
  f = red.folds[0]
  if f.op != "add" or f.carries or f.combine or not (isinstance(f.init, Const) and float(f.init.value) == 0.0):
    return None

  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in (*body[:r_pos], *red.body, *body[r_pos + 1 :]):
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  if not f_facts.same_expr(store.index, row_major_index(s.index, (*batch_shape, out_r_dim, c_dim))):
    return None
  if _resolve_local(store.value, vals) is not f.result:
    return None
  fv = _resolve_local(f.value, vals)
  b_idx, out_r, r_var = s.index[:-2], s.index[-2], red.index[0]
  expected_ds = (
    row_major_index((*b_idx, out_r, r_var), (*batch_shape, m_dim, n_dim))
    if side == "xq"
    else row_major_index((*b_idx, r_var, out_r), (*batch_shape, m_dim, n_dim))
  )
  ds_loads: list[Load] = []
  stack_i: list[Expr] = [fv]
  seen_i: set[int] = set()
  while stack_i:
    cur = stack_i.pop()
    for n in ir.walk_expr(cur):
      if isinstance(n, Var) and n.uid in vals and n.uid not in seen_i:
        seen_i.add(n.uid)
        stack_i.append(vals[n.uid])
      elif isinstance(n, Load) and n.buf is ds_buf:
        ds_loads.append(n)
  if len(ds_loads) == 1 and f_facts.same_expr(ds_loads[0].index, expected_ds):
    return store.buf
  return None


def _extract_bijective_affine_strides(
  pos_e: Expr,
  cvars: tuple[Var, ...],
  shp: tuple[Expr, ...],
  wf: IndexFacts,
) -> tuple[tuple[Expr, ...], Expr, Expr, Expr] | None:
  """If ``pos_e`` is an injective mixed-radix affine layout over ``cvars = (*batch, row, col)``,
  return ``(batch_strides, row_stride, col_stride, base_offset)``; otherwise ``None``."""
  if len(cvars) < 2 or len(cvars) != len(shp):
    return None
  nv_pos = {nv.uid: ci for ci, nv in enumerate(cvars)}
  nv_uids = set(nv_pos)
  add_terms: list[Expr] = []
  stack_t: list[Expr] = [pos_e]
  while stack_t:
    cur_t = stack_t.pop()
    if isinstance(cur_t, Prim) and cur_t.op == "add" and len(cur_t.args) == 2:
      stack_t.append(cur_t.args[1])
      stack_t.append(cur_t.args[0])
    elif not (isinstance(cur_t, Const) and cur_t.value == 0):
      add_terms.append(cur_t)

  strides_by_pos: dict[int, Expr] = {}
  matched_terms: list[tuple[Var, Expr, Expr]] = []
  offset_terms: list[Expr] = []
  for term in add_terms:
    if not any(isinstance(n, Var) and n.uid in nv_uids for n in ir.walk_expr(term)):
      offset_terms.append(term)
      continue
    if isinstance(term, Var) and term.uid in nv_pos:
      iv_m, st_m = term, ONE
    else:
      mul_fs: list[Expr] = []
      mstack: list[Expr] = [term]
      while mstack:
        mf = mstack.pop()
        if isinstance(mf, Prim) and mf.op == "mul" and len(mf.args) == 2:
          mstack.append(mf.args[1])
          mstack.append(mf.args[0])
        else:
          mul_fs.append(mf)
      iv_m = None
      others_m: list[Expr] = []
      for mf in mul_fs:
        if isinstance(mf, Var) and mf.uid in nv_pos and iv_m is None:
          iv_m = mf
        elif any(isinstance(n, Var) and n.uid in nv_uids for n in ir.walk_expr(mf)):
          return None
        else:
          others_m.append(mf)
      if iv_m is None:
        return None
      st_m = ONE
      for om in others_m:
        st_m = om if st_m is ONE else imul(st_m, om)
    ci = nv_pos[iv_m.uid]
    if ci in strides_by_pos:
      return None
    strides_by_pos[ci] = st_m
    matched_terms.append((iv_m, shp[ci], st_m))

  if len(matched_terms) != len(cvars):
    return None
  rem_t = list(matched_terms)
  exp_s: Expr = ONE
  while rem_t:
    pick = next((ri for ri, (_, _, st_e) in enumerate(rem_t) if wf.same_expr(st_e, exp_s)), -1)
    if pick < 0:
      return None
    _, dim_e, _ = rem_t.pop(pick)
    exp_s = dim_e if exp_s is ONE else imul(exp_s, dim_e)

  base_off: Expr = ZERO
  for ot in offset_terms:
    base_off = ot if base_off is ZERO else iadd(base_off, ot)
  b_strides = tuple(strides_by_pos[ci] for ci in range(len(cvars) - 2))
  return b_strides, strides_by_pos[len(cvars) - 2], strides_by_pos[len(cvars) - 1], base_off


def _build_flash_bwd_tile(
  seed: _FlashBwdSeed,
  d_buf: Var,
  d_dim: Expr,
  do_stage: TileStage,
  v_stage: TileStage,
  dq_buf: Var | None,
  dk_buf: Var | None,
  dv_buf: Var | None,
  db_buf: Var | None,
  dxq_buf: Var | None,
  dxk_buf: Var | None,
  facts: IndexFacts,
  out_layouts: dict[str, tuple[tuple[Expr, ...], Expr, Expr, Expr, int]] | None = None,
  *,
  cpu_blas: bool = False,
  cpu_tiled: bool = False,
) -> IndexTile:
  """Build ``IndexTile`` with CPU SIMD fallback AND ``MonoidalTilePlan(kind='flash_monoid_bwd')``."""
  from .monoid_tile import _derive_law5_guards, _extract_dense_batched_blas

  elt = seed.elt
  batch_shape = seed.batch_shape
  m_dim, n_dim, k_dim = seed.m_dim, seed.n_dim, seed.k_dim

  tile_shape_all = (*batch_shape, n_dim) if batch_shape else (n_dim,)
  t_shape: tuple[Expr | None, ...] = (*(ONE,) * len(batch_shape), None) if batch_shape else (n_dim,)
  origin = tuple(Var("fbo", I) for _ in tile_shape_all)
  extent = tuple(Var("fbe", I) for _ in tile_shape_all)
  b_vars = origin[:-1] if batch_shape else ()

  q_st = _rebind_stage_batch(seed.q_stage, seed.batch_index, b_vars)
  k_st = _rebind_stage_batch(seed.k_stage, seed.batch_index, b_vars)
  v_st = _rebind_stage_batch(v_stage, seed.batch_index, b_vars)
  do_st = _rebind_stage_batch(do_stage, seed.batch_index, b_vars)
  bias_st = None if seed.bias_stage is None else _rebind_stage_batch(seed.bias_stage, seed.batch_index, b_vars)
  xq_st = None if seed.ipa_xq_stage is None else _rebind_stage_batch(seed.ipa_xq_stage, seed.batch_index, b_vars)
  xk_st = None if seed.ipa_xk_stage is None else _rebind_stage_batch(seed.ipa_xk_stage, seed.batch_index, b_vars)

  # Rebind mask_cond / mask_index onto fresh (i_m, j_m) and b_vars
  i_m, j_m = Var("bmi", I), Var("bmj", I)
  m_subst = {a.uid: b for a, b in zip(seed.batch_index, b_vars)}
  m_subst[seed.i_var.uid] = i_m
  m_subst[seed.j_var.uid] = j_m
  m_cl = Cloner(m_subst)
  mask_cond = None if seed.mask_cond is None else m_cl.expr(seed.mask_cond)
  mask_index = None if seed.mask_index is None else m_cl.expr(seed.mask_index)
  tile_false_g, tile_true_g, tile_ov = _derive_law5_guards(mask_cond, i_m, j_m, facts)

  body: list[Stmt] = []
  scope = Scope("loop")
  zero_c = Const(0.0, elt)
  scale_c = None if seed.scale is None else cast(seed.scale, elt)
  bias_sign_c = Const(float(seed.bias_sign), elt)

  j_lp = Var("fbj", I)
  j_blk: list[Stmt] = []
  i_lp = Var("fbi", I)
  i_blk: list[Stmt] = []

  s_acc = _emit_dot_stage(i_blk, k_dim, q_st, i_lp, k_st, j_lp, elt, "fbs")
  s_scaled: Expr = ops.prim("mul", (s_acc, scale_c), elt) if scale_c is not None else s_acc
  if xq_st is not None and xk_st is not None and seed.ipa_c_dim is not None and seed.ipa_gamma is not None:
    c_lp = Var("fbc", I)
    sq_acc = Var("fbsq_acc", elt)
    i_blk.append(Assign(sq_acc, zero_c))
    c_blk: list[Stmt] = []
    xqv = _inline_stage(xq_st, (i_lp, c_lp), c_blk)
    xkv = _inline_stage(xk_st, (j_lp, c_lp), c_blk)
    cdf = Var("fbcdf", elt)
    c_blk.append(Assign(cdf, ops.prim("sub", (xqv, xkv), elt)))
    c_blk.append(Assign(sq_acc, ops.prim("add", (sq_acc, ops.prim("mul", (cdf, cdf), elt)), elt)))
    i_blk.append(
      ForRange(c_lp, ZERO, seed.ipa_c_dim, ONE, c_blk, Scope("loop"), simd=True, reduction=("add", [sq_acc]))
    )
    s_scaled = ops.prim("sub", (s_scaled, ops.prim("mul", (cast(seed.ipa_gamma, elt), sq_acc), elt)), elt)
  if bias_st is not None:
    bv = cast(_inline_stage(bias_st, (i_lp, j_lp), i_blk), elt)
    s_scaled = ops.prim("add", (s_scaled, bv if seed.bias_sign > 0 else ops.prim("neg", (bv,), elt)), elt)

  cond_v: Var | None = None
  if seed.mask_fill is not None and (seed.mask_buf is not None or mask_cond is not None):
    c_cl = Cloner({i_m.uid: i_lp, j_m.uid: j_lp})
    cond_e: Expr = (
      Load(seed.mask_buf, c_cl.expr(mask_index))
      if (seed.mask_buf is not None and mask_index is not None)
      else c_cl.expr(mask_cond)
    )  # type: ignore[arg-type]
    cond_v = Var("fbm", Bool)
    i_blk.append(Assign(cond_v, cond_e))
    s_eff: Expr = ops.select(cond_v, s_scaled, cast(seed.mask_fill, elt))
  else:
    s_eff = s_scaled

  row_i = row_major_index((*b_vars, i_lp), (*batch_shape, m_dim))
  row_j = row_major_index((*b_vars, j_lp), (*batch_shape, n_dim))
  m_i = Load(seed.m_buf, row_i)
  l_i = Load(seed.l_buf, row_i)
  d_i = Load(d_buf, row_i)
  p_ij = Var("fbp", elt)
  i_blk.append(Assign(p_ij, ops.prim("div", (ops.prim("exp", (ops.prim("sub", (s_eff, m_i), elt),), elt), l_i), elt)))

  dp_acc = _emit_dot_stage(i_blk, d_dim, do_st, i_lp, v_st, j_lp, elt, "fbdp")
  ds_unscaled: Expr = ops.prim("mul", (p_ij, ops.prim("sub", (dp_acc, d_i), elt)), elt)
  if cond_v is not None:
    ds_unscaled = ops.select(cond_v, ds_unscaled, zero_c)
  ds_u = Var("fbds_u", elt)
  i_blk.append(Assign(ds_u, ds_unscaled))

  if db_buf is not None:
    db_pos = iadd(imul(row_i, n_dim), j_lp)
    db_val = ds_u if seed.bias_sign > 0 else ops.prim("neg", (ds_u,), elt)
    i_blk.append(Store(db_buf, db_pos, db_val))

  ds_raw: Expr = ops.prim("mul", (ds_u, scale_c), elt) if scale_c is not None else ds_u
  ds_ij = Var("fbds", elt)
  i_blk.append(Assign(ds_ij, ds_raw))

  layouts = out_layouts or {}

  def _layout_row_base(kind: str, default_row: Expr, default_dim: Expr, row_lp: Expr) -> tuple[Expr, Expr]:
    lay = layouts.get(kind)
    if lay is None:
      return imul(default_row, default_dim), ONE
    b_strides, r_stride, c_stride, off_e, _ = lay
    base: Expr = off_e
    for bv, bs in zip(b_vars, b_strides):
      term = imul(bv, bs)
      base = term if (isinstance(base, Const) and base.value == 0) else iadd(base, term)
    r_term = imul(row_lp, r_stride)
    row_base = r_term if (isinstance(base, Const) and base.value == 0) else iadd(base, r_term)
    return row_base, c_stride

  if dv_buf is not None:
    dv_rbase, dv_cs = _layout_row_base("dv", row_j, d_dim, j_lp)
    _emit_axpy_buf(i_blk, d_dim, dv_buf, dv_rbase, do_st, i_lp, p_ij, elt, "dv", col_stride=dv_cs)
  if dq_buf is not None or dk_buf is not None:
    dq_rbase, dq_cs = _layout_row_base("dq", row_i, k_dim, i_lp) if dq_buf is not None else (ZERO, ONE)
    dk_rbase, dk_cs = _layout_row_base("dk", row_j, k_dim, j_lp) if dk_buf is not None else (ZERO, ONE)
    _emit_axpy_pair_buf(
      i_blk,
      k_dim,
      dq_buf,
      dq_rbase,
      dk_buf,
      dk_rbase,
      q_st,
      i_lp,
      k_st,
      j_lp,
      ds_ij,
      elt,
      "dk",
      dq_col_stride=dq_cs,
      dk_col_stride=dk_cs,
    )

  if (
    (dxq_buf is not None or dxk_buf is not None)
    and xq_st is not None
    and xk_st is not None
    and seed.ipa_c_dim is not None
    and seed.ipa_gamma is not None
  ):
    neg2_gamma = ops.prim("mul", (Const(-2.0, elt), cast(seed.ipa_gamma, elt)), elt)
    dc_coef = Var("idc_coef", elt)
    i_blk.append(Assign(dc_coef, ops.prim("mul", (neg2_gamma, ds_u), elt)))
    dxq_base = Var("idxq_b", I)
    dxk_base = Var("idxk_b", I)
    if dxq_buf is not None:
      i_blk.append(Assign(dxq_base, imul(row_i, seed.ipa_c_dim)))
    if dxk_buf is not None:
      i_blk.append(Assign(dxk_base, imul(row_j, seed.ipa_c_dim)))
    dc_c = Var("idcc", I)
    dc_blk: list[Stmt] = []
    xqv2 = _inline_stage(xq_st, (i_lp, dc_c), dc_blk)
    xkv2 = _inline_stage(xk_st, (j_lp, dc_c), dc_blk)
    gc = Var("ibgc", elt)
    dc_blk.append(Assign(gc, ops.prim("mul", (dc_coef, ops.prim("sub", (xqv2, xkv2), elt)), elt)))
    if dxq_buf is not None:
      pos_q = iadd(dxq_base, dc_c)
      dc_blk.append(Store(dxq_buf, pos_q, ops.prim("add", (Load(dxq_buf, pos_q), gc), elt)))
    if dxk_buf is not None:
      pos_k = iadd(dxk_base, dc_c)
      dc_blk.append(Store(dxk_buf, pos_k, ops.prim("sub", (Load(dxk_buf, pos_k), gc), elt)))
    i_blk.append(ForRange(dc_c, ZERO, seed.ipa_c_dim, ONE, dc_blk, Scope("loop"), simd=True))

  for _zkind, _zbuf, _zdim in (("dv", dv_buf, d_dim), ("dk", dk_buf, k_dim)):
    _zlay = layouts.get(_zkind)
    if _zbuf is not None and (_zlay is None or _zlay[4] == 0):
      _zrbase, _zcs = _layout_row_base(_zkind, row_j, _zdim, j_lp)
      _zc = Var(f"fbz_{_zkind}", I)
      _zpos = iadd(_zrbase, _zc if (isinstance(_zcs, Const) and _zcs.value == 1) else imul(_zc, _zcs))
      j_blk.append(ForRange(_zc, ZERO, _zdim, ONE, [Store(_zbuf, _zpos, zero_c)], Scope("loop"), simd=True))

  j_blk.append(ForRange(i_lp, ZERO, m_dim, ONE, i_blk, Scope("loop")))
  body.append(ForRange(j_lp, ZERO, n_dim, ONE, j_blk, Scope("loop")))
  body.append(ReleaseScope(scope))

  out_bufs: dict[str, Var] = {}
  if dq_buf is not None:
    out_bufs["dq"] = dq_buf
  if dk_buf is not None:
    out_bufs["dk"] = dk_buf
  if dv_buf is not None:
    out_bufs["dv"] = dv_buf
  if db_buf is not None:
    out_bufs["db"] = db_buf
  if dxq_buf is not None:
    out_bufs["dxq"] = dxq_buf
  if dxk_buf is not None:
    out_bufs["dxk"] = dxk_buf

  stages: dict[str, TileStage] = {"q": q_st, "k": k_st, "v": v_st, "do": do_st}
  if bias_st is not None:
    stages["bias"] = bias_st
  if xq_st is not None and xk_st is not None:
    stages["xq"] = xq_st
    stages["xk"] = xk_st

  aux_exprs: dict[str, Expr] = {
    "d_buf": d_buf,
    "d_offset": ZERO,
    "active_q": Const(1 if dq_buf is not None else 0, I),
    "active_k": Const(1 if dk_buf is not None else 0, I),
    "active_v": Const(1 if dv_buf is not None else 0, I),
    "active_b": Const(1 if db_buf is not None else 0, I),
    "bias_sign": bias_sign_c,
    "m_buf": seed.m_buf,
    "m_offset": ZERO,
    "l_buf": seed.l_buf,
    "l_offset": ZERO,
  }
  if xq_st is not None and xk_st is not None and seed.ipa_c_dim is not None and seed.ipa_gamma is not None:
    aux_exprs["ipa_gamma"] = cast(seed.ipa_gamma, elt)
    aux_exprs["ipa_c_dim"] = seed.ipa_c_dim
    aux_exprs["active_xq"] = Const(1 if dxq_buf is not None else 0, I)
    aux_exprs["active_xk"] = Const(1 if dxk_buf is not None else 0, I)
  for lkind, (b_strides, r_stride, c_stride, off_e, accum) in layouts.items():
    aux_exprs[f"{lkind}_out_off"] = off_e
    for bi, bs in enumerate(b_strides):
      aux_exprs[f"{lkind}_out_bs_{bi}"] = bs
    aux_exprs[f"{lkind}_out_rs"] = r_stride
    aux_exprs[f"{lkind}_out_cs"] = c_stride
    aux_exprs[f"{lkind}_out_accum"] = Const(accum, I)

  if (
    (cpu_tiled or cpu_blas)
    and elt.name in ("float32", "float64")
    and bias_st is None
    and xq_st is None
    and db_buf is None
    and dxq_buf is None
    and dxk_buf is None
    and all(isinstance(cs, Const) and cs.value == 1 for _, _, cs, _, _ in layouts.values())
  ):
    qb = _extract_dense_batched_blas(q_st, b_vars, facts, transpose_semantic=False)
    kb = _extract_dense_batched_blas(k_st, b_vars, facts, transpose_semantic=False)
    vb = _extract_dense_batched_blas(v_st, b_vars, facts, transpose_semantic=False)
    dob = _extract_dense_batched_blas(do_st, b_vars, facts, transpose_semantic=False)
    if qb is not None and kb is not None and vb is not None and dob is not None:
      aux_exprs["_cpu_tiled"] = Const(1, I)
      if cpu_blas:
        aux_exprs["_cpu_blas"] = Const(1, I)
      for pfx, desc in (("q", qb), ("k", kb), ("v", vb), ("do", dob)):
        dbuf, doff, dbs, dld, dt = desc
        aux_exprs[f"_{pfx}_buf"] = dbuf
        aux_exprs[f"_{pfx}_off"] = doff
        aux_exprs[f"_{pfx}_ld"] = dld
        aux_exprs[f"_{pfx}_t"] = Const(dt, I)
        for bi, bs in enumerate(dbs):
          aux_exprs[f"_{pfx}_bs_{bi}"] = bs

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
    mask_buf=seed.mask_buf,
    mask_index=mask_index,
    mask_fill=None if seed.mask_fill is None else cast(seed.mask_fill, elt),
    tile_false_guard=tile_false_g,
    tile_true_guard=tile_true_g,
    tile_origin_vars=tile_ov,
    out_bufs=out_bufs,
    aux_exprs=aux_exprs,
  )
  return IndexTile(
    shape=tile_shape_all,
    tile_shape=t_shape,
    origin=origin,
    extent=extent,
    stages=[],
    body=body,
    scope=scope,
    level="shared",
    parallel=True,
    loc=seed.stmt.loc,
    monoidal_tile=plan,
  )


def _zero_allocs_in(stmts: list[Stmt], zero_uids: set[int]) -> list[Stmt]:
  if not zero_uids:
    return stmts
  out: list[Stmt] = []
  for st in stmts:
    if isinstance(st, Alloc) and st.var.uid in zero_uids and not st.zero:
      out.append(replace(st, zero=True))
    else:
      out.append(st)
  return out


def _match_bwd_scatter_consumer(
  s: IndexScatter,
  target_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  k_or_d_dim: Expr,
  elt: ScalarType,
  facts: IndexFacts,
  *,
  reduce_axis: str,  # "m" (dK / dV -> out (*B, N, K/D)) or "n" (dQ -> out (*B, M, K))
) -> tuple[Var, Expr, tuple[Var, ...], Expr] | None:
  """Match a 5D/N-D ``IndexScatter(add)`` over ``(*B, M, N, K/D)`` or ``(*B, M, K/D, N)``
  accumulating ``mod(target_buf[*B, i, j]) * other`` into a reshaped/transposed 2D buffer ``g_buf[pos]``.

  Returns ``(g_buf, pos_expr, (b..., out_r, out_c), dest_size)`` so ``flash_monoid_bwd`` can
  accumulate into a contiguous 4D buffer and scatter back in ``O(B*T*C)``!
  """
  if len(s.updates) != 1 or s.where is not None or s.scope.owned:
    return None
  upd = s.updates[0]
  if upd.op != "add" or upd.buf.type.elt is not elt:
    return None
  if len(s.shape) != len(batch_shape) + 3:
    return None

  b_idx = s.index[:-3]
  if facts.same_shape(s.shape, (*batch_shape, m_dim, n_dim, k_or_d_dim)):
    i_var, j_var, c_var = s.index[-3], s.index[-2], s.index[-1]
  elif facts.same_shape(s.shape, (*batch_shape, m_dim, k_or_d_dim, n_dim)):
    i_var, c_var, j_var = s.index[-3], s.index[-2], s.index[-1]
  else:
    return None

  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in s.body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value

  expected_tgt = row_major_index((*b_idx, i_var, j_var), (*batch_shape, m_dim, n_dim))

  # Verify s.target depends ONLY on (*b_idx, out_r, c_var) — NOT on the reduced axis!
  red_var = i_var if reduce_axis == "m" else j_var
  out_r_var = j_var if reduce_axis == "m" else i_var
  pos_e = _resolve_local(s.target, vals)
  if _expr_uses_uids(pos_e, {red_var.uid}):
    return None

  # Verify upd.value reads target_buf at (*b_idx, i_var, j_var)
  val_e = _resolve_local(upd.value, vals)
  found_tgt = False
  stack: list[Expr] = [val_e]
  seen_v: set[int] = set()
  while stack:
    cur = stack.pop()
    for n in ir.walk_expr(cur):
      if isinstance(n, Var) and n.uid in vals and n.uid not in seen_v:
        seen_v.add(n.uid)
        stack.append(vals[n.uid])
      elif isinstance(n, Load) and n.buf is target_buf:
        if not f_facts.same_expr(n.index, expected_tgt):
          return None
        found_tgt = True
  if not found_tgt:
    return None

  # Inline any local Assigns needed by pos_e so pos_e only references (*b_idx, out_r_var, c_var) and outer vars
  def _inline_pos(e: Expr, depth: int = 0) -> Expr:
    if depth > 10:
      return e
    if isinstance(e, Var) and e.uid in vals:
      return _inline_pos(vals[e.uid], depth + 1)
    if isinstance(e, Prim):
      return Prim(e.op, tuple(_inline_pos(a, depth + 1) for a in e.args), e.type)
    if isinstance(e, Cast):
      return Cast(_inline_pos(e.arg, depth + 1), e.type)
    return e

  pos_inlined = _inline_pos(pos_e)
  if _expr_uses_uids(pos_inlined, {red_var.uid}):
    return None
  return upd.buf, pos_inlined, (*b_idx, out_r_var, c_var), s.dest_size


def fuse_flash_bwd(
  block: list[Stmt],
  facts: IndexFacts,
  binfo: BufferInfo,
  gone: set[int],
  owner: Scope,
  *,
  cpu_blas: bool = False,
  cpu_tiled: bool = False,
  _zero_out_uids_parent: set[int] | None = None,
) -> tuple[list[Stmt], bool]:
  """Fuse post-AD FlashAttention backward chains into ``MonoidalTilePlan(kind='flash_monoid_bwd')``."""
  out: list[Stmt] = []
  n = len(block)
  k = 0
  changed = False
  walk_facts = facts.fork()
  zero_out_uids: set[int] = set()

  while k < n:
    s = block[k]
    seed = _match_flash_bwd_seed(s, k, walk_facts)
    if seed is not None:
      seed_buf = seed.p_buf if seed.p_buf is not None else seed.ds_buf
      assert seed_buf is not None
      if seed_buf.uid in binfo.local_allocs and seed_buf.uid not in binfo.escapes:
        # Scan forward to collect all consumers of P_remat and dS
        hoist: list[Stmt] = []
        chain: list[Stmt] = [s]
        wf = walk_facts.fork()
        wf.record_stmt(s)

        p_buf = seed.p_buf
        ds_buf = seed.ds_buf
        d_buf = seed.d_buf
        d_dim = seed.d_dim
        do_st = seed.do_stage
        v_st = seed.v_stage

        dv_buf: Var | None = None
        dk_buf: Var | None = None
        dq_buf: Var | None = None
        db_buf: Var | None = None
        dxq_buf: Var | None = None
        dxk_buf: Var | None = None
        # Optional post-tile scatter-back copies for reshaped/transposed 2D Q/K/V grad targets:
        # list of (contig_4d_buf, dst_buf, pos_expr, coord_vars, shape_4d, dest_size)
        scatter_backs: list[tuple[Var, Var, Expr, tuple[Var, ...], tuple[Expr, ...], Expr]] = []

        dead_uids: set[int] = {seed_buf.uid}
        end_idx = k
        idx = k + 1
        failed = False

        while idx < n and idx - k <= 64:
          # Stop early once every reader of dead_uids has been consumed!
          cur_reads = _buf_read_counts(chain, dead_uids)
          if all(binfo.readers.get(u, 0) == cur_reads[u] for u in dead_uids) and (
            ds_buf is not None or dv_buf is not None
          ):
            break
          st = block[idx]
          if isinstance(st, (Alloc, Release, Assign, Check, ir.Comment)):
            wf.record_stmt(st)
            hoist.append(st)
            end_idx = idx
            idx += 1
            continue
          reads_dead = _stmt_reads_any_buf(st, dead_uids)
          out_written = {b.uid for b in (dq_buf, dk_buf, dv_buf, db_buf, dxq_buf, dxk_buf) if b is not None} | {
            dst_b.uid for _, _, dst_b, *_ in scatter_backs
          }
          if not reads_dead and not _stmt_writes_any_buf(st, dead_uids):
            if out_written and (_stmt_reads_any_buf(st, out_written) or _stmt_writes_any_buf(st, out_written)):
              failed = True
              break
            # Independent stmt (e.g. D = sum(dO * O)) — safe to hoist before tile!
            wf.record_stmt(st)
            hoist.append(st)
            end_idx = idx
            idx += 1
            continue

          matched = False
          if isinstance(st, IndexScatter):
            # Match 5D IndexScatter for reshaped/transposed Q, K, or V (e.g. nanoGPT!)
            if p_buf is not None and _stmt_reads_any_buf(st, {p_buf.uid}) and dv_buf is None:
              # Infer d_dim from st.shape[-2] (when shape is (*B, M, D, N)) or st.shape[-1] ((*B, M, N, D))
              if d_dim is not None:
                cand_d_dim = d_dim
              elif len(st.shape) >= 2 and wf.same_expr(st.shape[-1], seed.n_dim):
                cand_d_dim = st.shape[-2]
              else:
                cand_d_dim = st.shape[-1]
              sc_dv = _match_bwd_scatter_consumer(
                st, p_buf, seed.batch_shape, seed.m_dim, seed.n_dim, cand_d_dim, seed.elt, wf, reduce_axis="m"
              )
              if sc_dv is not None:
                dst_b, pos_e, cvars, dsize = sc_dv
                if d_dim is None:
                  d_dim = cand_d_dim
                tmp_dv = Var("fb_dv", BufType(seed.elt))
                dv_buf = tmp_dv
                scatter_backs.append(
                  ("dv", tmp_dv, dst_b, pos_e, cvars, (*seed.batch_shape, seed.n_dim, cand_d_dim), dsize)
                )
                chain.append(st)
                end_idx = idx
                matched = True
            if not matched and ds_buf is not None and _stmt_reads_any_buf(st, {ds_buf.uid}):
              if dk_buf is None:
                sc_dk = _match_bwd_scatter_consumer(
                  st, ds_buf, seed.batch_shape, seed.m_dim, seed.n_dim, seed.k_dim, seed.elt, wf, reduce_axis="m"
                )
                if sc_dk is not None:
                  dst_b, pos_e, cvars, dsize = sc_dk
                  tmp_dk = Var("fb_dk", BufType(seed.elt))
                  dk_buf = tmp_dk
                  scatter_backs.append(
                    ("dk", tmp_dk, dst_b, pos_e, cvars, (*seed.batch_shape, seed.n_dim, seed.k_dim), dsize)
                  )
                  chain.append(st)
                  end_idx = idx
                  matched = True
              if not matched and dq_buf is None:
                sc_dq = _match_bwd_scatter_consumer(
                  st, ds_buf, seed.batch_shape, seed.m_dim, seed.n_dim, seed.k_dim, seed.elt, wf, reduce_axis="n"
                )
                if sc_dq is not None:
                  dst_b, pos_e, cvars, dsize = sc_dq
                  tmp_dq = Var("fb_dq", BufType(seed.elt))
                  dq_buf = tmp_dq
                  scatter_backs.append(
                    ("dq", tmp_dq, dst_b, pos_e, cvars, (*seed.batch_shape, seed.m_dim, seed.k_dim), dsize)
                  )
                  chain.append(st)
                  end_idx = idx
                  matched = True
          elif isinstance(st, IndexMap):
            # 1. Consumer of P_remat: dV or dS
            if p_buf is not None and _stmt_reads_any_buf(st, {p_buf.uid}):
              if dv_buf is None:
                m_dv = _match_bwd_grad_contraction(
                  st, p_buf, seed.batch_shape, seed.m_dim, seed.n_dim, seed.elt, wf, reduce_axis="m"
                )
                if m_dv is not None:
                  dv_buf, dv_d_dim, dv_do_st, dv_b = m_dv
                  if d_dim is None:
                    d_dim = dv_d_dim
                  if do_st is None:
                    do_st = _rebind_stage_batch(dv_do_st, dv_b, seed.batch_index)
                  chain.append(st)
                  end_idx = idx
                  matched = True
              if not matched and ds_buf is None:
                m_ds = _match_ds_map_from_p(st, p_buf, seed.batch_shape, seed.m_dim, seed.n_dim, seed.elt, wf)
                if m_ds is not None:
                  cand_ds, cand_d, cand_ddim, cand_do, cand_v, cand_b, cand_db = m_ds
                  if cand_ds.uid in binfo.local_allocs and cand_ds.uid not in binfo.escapes:
                    ds_buf = cand_ds
                    d_buf = cand_d
                    d_dim = cand_ddim
                    do_st = _rebind_stage_batch(cand_do, cand_b, seed.batch_index)
                    v_st = _rebind_stage_batch(cand_v, cand_b, seed.batch_index)
                    if cand_db is not None and db_buf is None and seed.bias_stage is not None:
                      db_buf = cand_db
                    dead_uids.add(ds_buf.uid)
                    chain.append(st)
                    end_idx = idx
                    matched = True

            # 2. Consumer of dS: dK, dQ, dBias, dXq, dXk
            if not matched and ds_buf is not None and _stmt_reads_any_buf(st, {ds_buf.uid}):
              if dk_buf is None:
                m_dk = _match_bwd_grad_contraction(
                  st, ds_buf, seed.batch_shape, seed.m_dim, seed.n_dim, seed.elt, wf, reduce_axis="m"
                )
                if m_dk is not None and wf.same_expr(m_dk[1], seed.k_dim):
                  dk_buf = m_dk[0]
                  chain.append(st)
                  end_idx = idx
                  matched = True
              if not matched and dq_buf is None:
                m_dq = _match_bwd_grad_contraction(
                  st, ds_buf, seed.batch_shape, seed.m_dim, seed.n_dim, seed.elt, wf, reduce_axis="n"
                )
                if m_dq is not None and wf.same_expr(m_dq[1], seed.k_dim):
                  dq_buf = m_dq[0]
                  chain.append(st)
                  end_idx = idx
                  matched = True
              if not matched and db_buf is None and seed.bias_stage is not None:
                m_db = _match_db_map(st, ds_buf, seed.batch_shape, seed.m_dim, seed.n_dim, seed.elt, wf)
                if m_db is not None:
                  db_buf = m_db[0]
                  chain.append(st)
                  end_idx = idx
                  matched = True
              if not matched and seed.ipa_c_dim is not None:
                if dxq_buf is None:
                  m_xq = _match_ipa_coord_grad(
                    st, ds_buf, seed.batch_shape, seed.m_dim, seed.n_dim, seed.ipa_c_dim, seed.elt, wf, side="xq"
                  )
                  if m_xq is not None:
                    dxq_buf = m_xq
                    chain.append(st)
                    end_idx = idx
                    matched = True
                if not matched and dxk_buf is None:
                  m_xk = _match_ipa_coord_grad(
                    st, ds_buf, seed.batch_shape, seed.m_dim, seed.n_dim, seed.ipa_c_dim, seed.elt, wf, side="xk"
                  )
                  if m_xk is not None:
                    dxk_buf = m_xk
                    chain.append(st)
                    end_idx = idx
                    matched = True

          if not matched:
            failed = True
            break
          wf.record_stmt(st)
          idx += 1

        if (
          not failed
          and d_buf is not None
          and d_dim is not None
          and do_st is not None
          and v_st is not None
          and any(b is not None for b in (dq_buf, dk_buf, dv_buf, db_buf, dxq_buf, dxk_buf))
        ):
          in_chain = _buf_read_counts(chain, dead_uids)
          if all(binfo.readers.get(u, 0) == in_chain[u] for u in dead_uids):
            # Try to promote bijective affine scatter-backs (e.g. (B, H, T, D) -> (B, T, H, D))
            # directly into strided flash_monoid_bwd outputs, avoiding temporary fb_* allocations,
            # memsets, and post-tile transpose-add kernels while guarding against any output/input aliasing.
            input_uids: set[int] = {seed.m_buf.uid, seed.l_buf.uid, d_buf.uid}
            if seed.mask_buf is not None:
              input_uids.add(seed.mask_buf.uid)
            for stg in (
              seed.q_stage,
              seed.k_stage,
              v_st,
              do_st,
              seed.bias_stage,
              seed.ipa_xq_stage,
              seed.ipa_xk_stage,
            ):
              if stg is not None:
                for x in ir.walk_expr(stg.value):
                  if isinstance(x, Load):
                    input_uids.add(x.buf.uid)
                for st_s in ir.walk_stmts(stg.body):
                  for e_s in ir.stmt_exprs(st_s):
                    for x in ir.walk_expr(e_s):
                      if isinstance(x, Load):
                        input_uids.add(x.buf.uid)

            direct_out_layouts: dict[str, tuple[tuple[Expr, ...], Expr, Expr, Expr, int]] = {}
            remaining_scatter_backs = []
            # Collect candidate target buffers to detect cross-output aliasing (e.g. attn(x, x, x))
            tmp_uids_all = {tb.uid for _, tb, *_ in scatter_backs}
            other_out_uids: list[int] = [
              b.uid
              for b in (dq_buf, dk_buf, dv_buf, db_buf, dxq_buf, dxk_buf)
              if b is not None and b.uid not in tmp_uids_all
            ]
            promoted_dst_uids: list[int] = []
            sc_dst_counts: dict[int, int] = {}
            for _, _, dst_b, *_ in scatter_backs:
              sc_dst_counts[dst_b.uid] = sc_dst_counts.get(dst_b.uid, 0) + 1

            for sb_entry in scatter_backs:
              sb_kind, tb, dst_b, pos_e, cvars, shp4, dsize = sb_entry
              extracted = _extract_bijective_affine_strides(pos_e, cvars, shp4, wf)
              conflict_uids = set(other_out_uids) | set(promoted_dst_uids)
              can_direct = (
                extracted is not None
                and sc_dst_counts.get(dst_b.uid, 0) == 1
                and not binfo.may_alias({dst_b.uid}, input_uids)
                and not binfo.may_alias({dst_b.uid}, conflict_uids)
              )
              if can_direct:
                assert extracted is not None
                b_strides, r_stride, c_stride, off_e = extracted
                fresh_sole = dst_b.uid in binfo.local_allocs and binfo.store_counts.get(dst_b.uid, 0) == 1
                accum = 0 if fresh_sole else 1
                direct_out_layouts[sb_kind] = (b_strides, r_stride, c_stride, off_e, accum)
                promoted_dst_uids.append(dst_b.uid)
                if sb_kind == "dv":
                  dv_buf = dst_b
                elif sb_kind == "dk":
                  dk_buf = dst_b
                elif sb_kind == "dq":
                  dq_buf = dst_b
              else:
                remaining_scatter_backs.append((sb_kind, tb, dst_b, pos_e, cvars, shp4, dsize, extracted is not None))

            # Hoist non-dead statements (marking freshly-owned output Allocs as zero=True!)
            rem_tmp_uids = {tb.uid for _, tb, *_ in remaining_scatter_backs}
            accum_direct_uids = {
              b.uid
              for k_n, b in (("dq", dq_buf), ("dk", dk_buf), ("dv", dv_buf))
              if b is not None and k_n in direct_out_layouts and direct_out_layouts[k_n][4] == 1
            }
            out_buf_uids = {
              b.uid
              for b in (dq_buf, dk_buf, dv_buf, db_buf, dxq_buf, dxk_buf)
              if b is not None and b.uid not in rem_tmp_uids and b.uid not in accum_direct_uids
            }
            zero_out_uids.update(out_buf_uids)
            for h_st in hoist:
              if isinstance(h_st, Alloc) and h_st.var.uid in dead_uids:
                continue
              if isinstance(h_st, Alloc) and h_st.var.uid in out_buf_uids and not h_st.zero:
                out.append(replace(h_st, zero=True))
              else:
                out.append(h_st)
            # Allocate zeroed contiguous 4D buffers only for non-promoted scatter-backs
            for _, tb, _, _, _, shp4, _, _ in remaining_scatter_backs:
              cnt = shp4[0]
              for dm in shp4[1:]:
                cnt = imul(cnt, dm)
              out.append(Alloc(tb, cnt, zero=True))
              owner.owned.append(tb)
            tile = _build_flash_bwd_tile(
              seed,
              d_buf,
              d_dim,
              do_st,
              v_st,
              dq_buf,
              dk_buf,
              dv_buf,
              db_buf,
              dxq_buf,
              dxk_buf,
              wf,
              out_layouts=direct_out_layouts or None,
              cpu_blas=cpu_blas,
              cpu_tiled=cpu_tiled,
            )
            out.append(tile)
            # Emit compact O(B*T*C) write-back for any remaining (aliased/non-bijective) scatter-backs
            for _, tb, dst_b, pos_e, cvars, shp4, dsize, bijective in remaining_scatter_backs:
              new_cv = tuple(Var(f"fb_sb{ci}", I) for ci in range(len(cvars)))
              cl_p = Cloner({ov.uid: nv for ov, nv in zip(cvars, new_cv)})
              pos_c = cl_p.expr(pos_e)
              src_idx = row_major_index(new_cv, shp4)
              if bijective:
                sb_sc = Scope("map")
                out.append(
                  IndexMap(
                    shp4,
                    new_cv,
                    [
                      Store(dst_b, pos_c, Prim("add", (Load(dst_b, pos_c), Load(tb, src_idx)), seed.elt)),
                      ReleaseScope(sb_sc),
                    ],
                    sb_sc,
                    ordered=False,
                    parallel=True,
                  )
                )
              else:
                sb_sc = Scope("scatter")
                out.append(
                  IndexScatter(
                    shp4,
                    new_cv,
                    [],
                    dsize,
                    pos_c,
                    [ScatterUpdate(dst_b, Load(tb, src_idx), "add")],
                    sb_sc,
                    parallel=True,
                  )
                )
              out.append(Release(tb))
            gone.update(dead_uids)
            walk_facts = wf
            k = end_idx + 1
            changed = True
            continue

    if isinstance(s, ir.If):
      new_then, ch_t = fuse_flash_bwd(
        s.then,
        walk_facts.fork(),
        binfo,
        gone,
        owner,
        cpu_blas=cpu_blas,
        cpu_tiled=cpu_tiled,
        _zero_out_uids_parent=zero_out_uids,
      )
      new_else, ch_e = fuse_flash_bwd(
        s.orelse,
        walk_facts.fork(),
        binfo,
        gone,
        owner,
        cpu_blas=cpu_blas,
        cpu_tiled=cpu_tiled,
        _zero_out_uids_parent=zero_out_uids,
      )
      if ch_t or ch_e:
        s = ir.If(s.cond, new_then, new_else)
        changed = True
    elif isinstance(s, ForRange):
      new_body, ch_b = fuse_flash_bwd(
        s.body,
        walk_facts.fork(),
        binfo,
        gone,
        owner,
        cpu_blas=cpu_blas,
        cpu_tiled=cpu_tiled,
        _zero_out_uids_parent=zero_out_uids,
      )
      if ch_b:
        s = replace(s, body=new_body)
        changed = True
    elif isinstance(s, ir.While):
      new_body, ch_b = fuse_flash_bwd(
        s.body,
        walk_facts.fork(),
        binfo,
        gone,
        owner,
        cpu_blas=cpu_blas,
        cpu_tiled=cpu_tiled,
        _zero_out_uids_parent=zero_out_uids,
      )
      if ch_b:
        s = replace(s, body=new_body)
        changed = True

    walk_facts.record_stmt(s)
    out.append(s)
    k += 1

  if _zero_out_uids_parent is not None and zero_out_uids:
    _zero_out_uids_parent.update(zero_out_uids)
  if changed and zero_out_uids:
    out = _zero_allocs_in(out, zero_out_uids)
  return out, changed


# ---------------------------------------------------------------------------
# Cut Cross-Entropy / LogSumExp Backward Fusion (`cce_bwd`)
# ---------------------------------------------------------------------------


@dataclass
class _CCEBwdSeed:
  stmt_idx: int
  stmt: IndexMap
  m_dim: Expr
  n_dim: Expr
  k_dim: Expr
  elt: ScalarType
  h_stage: TileStage
  w_stage: TileStage
  m_buf: Var
  l_buf: Var
  dlog_buf: Var
  g_expr: Expr  # scalar expr OR Load(g_buf, offset + i)
  g_buf: Var | None
  g_offset: Expr | None
  tgt_buf: Var | None
  tgt_offset: Expr | None
  sign: int  # +1 for (1_{v==tgt} - p), -1 for (p - 1_{v==tgt}), 0 for pure (+p)
  g_row_ivar: Var | None = None
  g_row_expr: Expr | None = None


def _match_cce_bwd_seed(s: Stmt, idx: int, facts: IndexFacts) -> _CCEBwdSeed | None:
  """Match 2D ``dLogits[i, v] = g[i] * (select(v == t_wrap, 1, 0) - exp(dot(H[i], W[v]) - m[i]) / l[i])``
  (or negated ``p - select(...)``, or pure LSE ``g[i] * exp(dot - m[i]) / l[i]``)."""
  from .monoid_tile import _analyze_red_contraction

  if not isinstance(s, IndexMap) or s.ordered or len(s.shape) != 2 or s.scope.owned:
    return None
  body = [t for t in s.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  if any(not isinstance(t, (Assign, IndexReduce, Store, Check)) for t in body):
    return None
  reds = [(pos, t) for pos, t in enumerate(body) if isinstance(t, IndexReduce)]
  stores = [t for t in body if isinstance(t, Store)]
  if len(reds) != 1 or len(stores) != 1 or stores[0].atomic is not None:
    return None
  r_pos, red = reds[0]
  store = stores[0]
  elt = store.buf.type.elt
  m_dim, n_dim = s.shape
  i_var, v_var = s.index

  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value

  full_idx = row_major_index((i_var, v_var), (m_dim, n_dim))
  if not f_facts.same_expr(store.index, full_idx):
    return None

  an = _analyze_red_contraction(
    red, i_var, v_var, {i_var.uid, v_var.uid}, [t for t in body[:r_pos] if isinstance(t, Assign)]
  )
  if an is None or an[0] != "dot":
    return None
  _, k_dim, h_st, w_st, dot_var, _, _ = an
  if dot_var.type.strong is not elt:
    return None

  sv = _resolve_local(store.value, vals)
  if not (isinstance(sv, Prim) and sv.op == "mul" and len(sv.args) == 2):
    return None
  ma0, ma1 = _resolve_local(sv.args[0], vals), _resolve_local(sv.args[1], vals)

  def _is_prob(e: Expr) -> tuple[Var, Var] | None:
    r = _resolve_local(e, vals)
    if not (isinstance(r, Prim) and r.op == "div" and len(r.args) == 2):
      return None
    num, den = _resolve_local(r.args[0], vals), _resolve_local(r.args[1], vals)
    if not (isinstance(den, Load) and f_facts.same_expr(den.index, i_var)):
      return None
    if not (isinstance(num, Prim) and num.op == "exp" and len(num.args) == 1):
      return None
    sub_e = _resolve_local(num.args[0], vals)
    if not (isinstance(sub_e, Prim) and sub_e.op == "sub" and len(sub_e.args) == 2):
      return None
    la, lb = _resolve_local(sub_e.args[0], vals), _resolve_local(sub_e.args[1], vals)
    if not (isinstance(la, Var) and la.uid == dot_var.uid):
      return None
    if not (isinstance(lb, Load) and f_facts.same_expr(lb.index, i_var)):
      return None
    return lb.buf, den.buf

  def _parse_tgt_ind(e: Expr) -> tuple[Var, Expr] | None:
    r = _resolve_local(e, vals)
    if not (isinstance(r, Prim) and r.op == "select" and len(r.args) == 3):
      return None
    cond, tv, fv = _resolve_local(r.args[0], vals), _resolve_local(r.args[1], vals), _resolve_local(r.args[2], vals)
    if not (isinstance(tv, Const) and float(tv.value) == 1.0 and isinstance(fv, Const) and float(fv.value) == 0.0):
      return None
    if not (isinstance(cond, Prim) and cond.op == "eq" and len(cond.args) == 2):
      return None
    c0, c1 = _resolve_local(cond.args[0], vals), _resolve_local(cond.args[1], vals)
    t_e = (
      c1
      if (isinstance(c0, Var) and c0.uid == v_var.uid)
      else (c0 if isinstance(c1, Var) and c1.uid == v_var.uid else None)
    )
    if t_e is None:
      return None
    # Unwrap negative wraparound: select(t_raw < 0, t_raw + n_dim, t_raw) -> t_raw -> cast(Load(t_buf, off + i))
    if isinstance(t_e, Prim) and t_e.op == "select" and len(t_e.args) == 3:
      t_e = _resolve_local(t_e.args[2], vals)
    while isinstance(t_e, Cast):
      t_e = _resolve_local(t_e.arg, vals)
    if not isinstance(t_e, Load):
      return None

    # Extract base offset from Load(tgt_buf, off + i_var) or Load(tgt_buf, off + i_var * bmul...)
    def _unwrap_bmul_i(ex: Expr) -> Expr:
      cur = _resolve_local(ex, vals)
      for _ in range(8):
        if isinstance(cur, Prim) and cur.op == "mul" and len(cur.args) == 2:
          a0, a1 = _resolve_local(cur.args[0], vals), _resolve_local(cur.args[1], vals)
          if not _expr_uses_uids(a1, {i_var.uid, v_var.uid}):
            cur = a0
            continue
          if not _expr_uses_uids(a0, {i_var.uid, v_var.uid}):
            cur = a1
            continue
        break
      return cur

    t_idx = _resolve_local(t_e.index, vals)
    if (
      isinstance(t_idx, Prim)
      and t_idx.op == "add"
      and len(t_idx.args) == 2
      and isinstance(t_idx.args[0], Const)
      and t_idx.args[0].value == 0
    ):
      t_idx = _resolve_local(t_idx.args[1], vals)
    t_idx_u = _unwrap_bmul_i(t_idx)
    if isinstance(t_idx_u, Var) and t_idx_u.uid == i_var.uid:
      return t_e.buf, ZERO
    if isinstance(t_idx, Prim) and t_idx.op == "add" and len(t_idx.args) == 2:
      ia, ib = _resolve_local(t_idx.args[0], vals), _resolve_local(t_idx.args[1], vals)
      ibu = _unwrap_bmul_i(ib)
      iau = _unwrap_bmul_i(ia)
      if isinstance(ibu, Var) and ibu.uid == i_var.uid and not _expr_uses_uids(ia, {i_var.uid, v_var.uid}):
        return t_e.buf, ia
      if isinstance(iau, Var) and iau.uid == i_var.uid and not _expr_uses_uids(ib, {i_var.uid, v_var.uid}):
        return t_e.buf, ib
    return None

  def _parse_rhs(e: Expr) -> tuple[Var, Var, Var | None, Expr | None, int] | None:
    # Pure LSE: p_iv
    pm = _is_prob(e)
    if pm is not None:
      return pm[0], pm[1], None, None, 0
    if isinstance(e, Prim) and e.op == "sub" and len(e.args) == 2:
      la, lb = _resolve_local(e.args[0], vals), _resolve_local(e.args[1], vals)
      # picked_minus_lse: select(v == tgt, 1, 0) - p_iv
      tm = _parse_tgt_ind(la)
      pm2 = _is_prob(lb)
      if tm is not None and pm2 is not None:
        return pm2[0], pm2[1], tm[0], tm[1], 1
      # lse_minus_picked: p_iv - select(v == tgt, 1, 0)
      pm3 = _is_prob(la)
      tm3 = _parse_tgt_ind(lb)
      if pm3 is not None and tm3 is not None:
        return pm3[0], pm3[1], tm3[0], tm3[1], -1
    return None

  rhs_m = _parse_rhs(ma1)
  g_e = ma0
  if rhs_m is None:
    rhs_m = _parse_rhs(ma0)
    g_e = ma1
  if rhs_m is None:
    return None
  if _expr_uses_uids(g_e, {v_var.uid, dot_var.uid}):
    return None

  m_buf, l_buf, tgt_buf, tgt_off, sign = rhs_m
  g_buf: Var | None = None
  g_off: Expr | None = None
  g_row_ivar: Var | None = None
  g_row_expr: Expr | None = None
  if isinstance(g_e, Load):
    gi = _resolve_local(g_e.index, vals)
    if isinstance(gi, Var) and gi.uid == i_var.uid:
      g_buf, g_off = g_e.buf, ZERO
    elif isinstance(gi, Prim) and gi.op == "add" and len(gi.args) == 2:
      ga, gb = _resolve_local(gi.args[0], vals), _resolve_local(gi.args[1], vals)
      if isinstance(gb, Var) and gb.uid == i_var.uid and not _expr_uses_uids(ga, {i_var.uid, v_var.uid}):
        g_buf, g_off = g_e.buf, ga
      elif isinstance(ga, Var) and ga.uid == i_var.uid and not _expr_uses_uids(gb, {i_var.uid, v_var.uid}):
        g_buf, g_off = g_e.buf, gb
  if g_buf is None and _expr_uses_uids(g_e, {i_var.uid}):
    # Support arbitrary v_var-independent per-row weights/masks (e.g. ignore_index masking)
    # by materializing a compact O(M) row-weight buffer before the CCE tile.
    def _inline_row_locals(ex: Expr, depth: int = 0) -> Expr:
      if depth > 16:
        return ex
      if isinstance(ex, Var) and ex.uid in vals:
        return _inline_row_locals(vals[ex.uid], depth + 1)
      if isinstance(ex, Prim):
        return Prim(ex.op, tuple(_inline_row_locals(a, depth + 1) for a in ex.args), ex.type)
      if isinstance(ex, Cast):
        return Cast(_inline_row_locals(ex.arg, depth + 1), ex.type)
      if isinstance(ex, Load):
        return Load(ex.buf, _inline_row_locals(ex.index, depth + 1))
      return ex

    g_inlined = _inline_row_locals(g_e)
    if _expr_uses_uids(g_inlined, {v_var.uid, dot_var.uid, store.buf.uid}) or any(
      isinstance(n, ir.RtCall) for n in ir.walk_expr(g_inlined)
    ):
      return None
    g_row_ivar = i_var
    g_row_expr = g_inlined

  return _CCEBwdSeed(
    stmt_idx=idx,
    stmt=s,
    m_dim=m_dim,
    n_dim=n_dim,
    k_dim=k_dim,
    elt=elt,
    h_stage=h_st,
    w_stage=w_st,
    m_buf=m_buf,
    l_buf=l_buf,
    dlog_buf=store.buf,
    g_expr=g_e,
    g_buf=g_buf,
    g_offset=g_off,
    tgt_buf=tgt_buf,
    tgt_offset=tgt_off,
    sign=sign,
    g_row_ivar=g_row_ivar,
    g_row_expr=g_row_expr,
  )


def _match_cce_grad_consumer(
  s: IndexMap,
  dlog_buf: Var,
  m_dim: Expr,
  n_dim: Expr,
  k_dim: Expr,
  elt: ScalarType,
  facts: IndexFacts,
) -> tuple[str, Var, Var | None] | None:
  """Match ``dH: (M, K)`` (reduces over V), ``dW_kv: (K, V)`` (reduces over M), or ``dW_vk: (V, K)`` (reduces over M),
  optionally adding onto an existing partial gradient buffer ``prev_buf``."""
  if s.ordered or len(s.shape) != 2 or s.scope.owned:
    return None
  body = [t for t in s.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  if any(not isinstance(t, (Assign, IndexReduce, Store)) for t in body):
    return None
  reds = [(pos, t) for pos, t in enumerate(body) if isinstance(t, IndexReduce)]
  stores = [t for t in body if isinstance(t, Store)]
  if len(reds) != 1 or len(stores) != 1 or stores[0].atomic is not None:
    return None
  r_pos, red = reds[0]
  store = stores[0]
  if store.buf.type.elt is not elt or len(red.shape) != 1 or len(red.folds) != 1 or red.where is not None:
    return None
  f = red.folds[0]
  if f.op != "add" or f.carries or f.combine or not (isinstance(f.init, Const) and float(f.init.value) == 0.0):
    return None

  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in (*body[:r_pos], *red.body, *body[r_pos + 1 :]):
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  out_idx = row_major_index(s.index, s.shape)
  if not f_facts.same_expr(store.index, out_idx):
    return None
  sv = _resolve_local(store.value, vals)
  prev_buf: Var | None = None
  if sv is not f.result:
    if isinstance(sv, Prim) and sv.op == "add" and len(sv.args) == 2:
      sa, sb = _resolve_local(sv.args[0], vals), _resolve_local(sv.args[1], vals)
      if sb is f.result and isinstance(sa, Load) and f_facts.same_expr(sa.index, out_idx):
        prev_buf = sa.buf
      elif sa is f.result and isinstance(sb, Load) and f_facts.same_expr(sb.index, out_idx):
        prev_buf = sb.buf
      else:
        return None
    else:
      return None

  fv = _resolve_local(f.value, vals)
  if not (isinstance(fv, Prim) and fv.op == "mul" and len(fv.args) == 2):
    return None
  a0, a1 = _resolve_local(fv.args[0], vals), _resolve_local(fv.args[1], vals)
  dl_load = (
    a0
    if (isinstance(a0, Load) and a0.buf is dlog_buf)
    else (a1 if isinstance(a1, Load) and a1.buf is dlog_buf else None)
  )
  if dl_load is None:
    return None

  r_var = red.index[0]
  i0, i1 = s.index
  # Case 1: dH: (M, K), reduce v over V, dLogits[i0, r_var]
  if (
    f_facts.same_shape(s.shape, (m_dim, k_dim))
    and f_facts.same_expr(red.shape[0], n_dim)
    and f_facts.same_expr(dl_load.index, row_major_index((i0, r_var), (m_dim, n_dim)))
  ):
    return "dh", store.buf, prev_buf
  # Case 2: dW_kv: (K, V), reduce i over M, dLogits[r_var, i1]
  if (
    f_facts.same_shape(s.shape, (k_dim, n_dim))
    and f_facts.same_expr(red.shape[0], m_dim)
    and f_facts.same_expr(dl_load.index, row_major_index((r_var, i1), (m_dim, n_dim)))
  ):
    return "dw_kv", store.buf, prev_buf
  # Case 3: dW_vk: (V, K), reduce i over M, dLogits[r_var, i0]
  if (
    f_facts.same_shape(s.shape, (n_dim, k_dim))
    and f_facts.same_expr(red.shape[0], m_dim)
    and f_facts.same_expr(dl_load.index, row_major_index((r_var, i0), (m_dim, n_dim)))
  ):
    return "dw_vk", store.buf, prev_buf
  return None


def _build_cce_bwd_stmts(
  seed: _CCEBwdSeed,
  dh_buf: Var | None,
  dw_buf: Var | None,
  dw_transposed: bool,  # True when dw_buf has shape (V, K), False when (K, V)
  owner: Scope,
  facts: IndexFacts | None = None,
  *,
  cpu_blas: bool = False,
) -> list[Stmt]:
  """Build zero-``O(M*V)`` CCE/LSE backward tile (attaching ``MonoidalTilePlan(kind='cce_bwd')``
  whenever ``tgt_buf`` is present and ``dw_buf`` is ``(K, V)`` row-major)."""
  elt = seed.elt
  m_dim, n_dim, k_dim = seed.m_dim, seed.n_dim, seed.k_dim
  pre: list[Stmt] = []
  post: list[Stmt] = []

  # Ensure we have a 1D g_buf for MonoidalTilePlan(kind="cce_bwd") (and negate when sign == -1)
  use_cce_plan = seed.tgt_buf is not None and not dw_transposed
  g_buf = seed.g_buf
  g_off = seed.g_offset if seed.g_offset is not None else ZERO
  if use_cce_plan and (g_buf is None or seed.sign < 0):
    g_tmp = Var("cce_g", BufType(elt))
    pre.append(Alloc(g_tmp, m_dim))
    owner.owned.append(g_tmp)
    gi = Var("cgi", I)
    g_val: Expr = Load(g_buf, iadd(g_off, gi)) if g_buf is not None else seed.g_expr
    if seed.sign < 0:
      g_val = ops.prim("neg", (g_val,), elt)
    g_sc = Scope("map")
    pre.append(IndexMap((m_dim,), (gi,), [Store(g_tmp, gi, g_val), ReleaseScope(g_sc)], g_sc))
    g_buf = g_tmp
    g_off = ZERO
    post.append(Release(g_tmp))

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

  dot_acc = _emit_dot_stage(i_blk, k_dim, seed.h_stage, i_lp, seed.w_stage, v_lp, elt, "cbdot")
  m_i = Load(seed.m_buf, i_lp)
  l_i = Load(seed.l_buf, i_lp)
  p_iv = Var("cbp", elt)
  i_blk.append(Assign(p_iv, ops.prim("div", (ops.prim("exp", (ops.prim("sub", (dot_acc, m_i), elt),), elt), l_i), elt)))

  g_i: Expr = Load(g_buf, iadd(g_off, i_lp)) if g_buf is not None else seed.g_expr
  dlog = Var("cbdlog", elt)
  if seed.tgt_buf is not None:
    t_raw = Var("cbt_r", I)
    t_off = seed.tgt_offset if seed.tgt_offset is not None else ZERO
    i_blk.append(Assign(t_raw, cast(Load(seed.tgt_buf, iadd(t_off, i_lp)), I)))
    t_i = Var("cbt", I)
    i_blk.append(Assign(t_i, ops.select(cmp("lt", t_raw, ZERO), iadd(t_raw, n_dim), t_raw)))
    ind = ops.select(cmp("eq", v_lp, t_i), one_c, zero_c)
    if use_cce_plan or seed.sign > 0:
      # When use_cce_plan and seed.sign < 0, g_buf already holds -g_i!
      diff_e = ops.prim("sub", (ind, p_iv), elt)
    else:
      diff_e = ops.prim("sub", (p_iv, ind), elt)
    i_blk.append(Assign(dlog, ops.prim("mul", (g_i, diff_e), elt)))
  else:
    i_blk.append(Assign(dlog, ops.prim("mul", (g_i, p_iv), elt)))

  k2 = Var("cbk2", I)
  k2_blk: list[Stmt] = []
  if dw_buf is not None:
    hv2 = _inline_stage(seed.h_stage, (i_lp, k2), k2_blk)
    dw_pos = iadd(imul(v_lp, k_dim), k2) if dw_transposed else iadd(imul(k2, n_dim), v_lp)
    k2_blk.append(
      Store(dw_buf, dw_pos, ops.prim("add", (Load(dw_buf, dw_pos), ops.prim("mul", (dlog, hv2), elt)), elt))
    )
  if dh_buf is not None:
    wv2 = _inline_stage(seed.w_stage, (v_lp, k2), k2_blk)
    dh_pos = iadd(imul(i_lp, k_dim), k2)
    k2_blk.append(
      Store(dh_buf, dh_pos, ops.prim("add", (Load(dh_buf, dh_pos), ops.prim("mul", (dlog, wv2), elt)), elt))
    )
  i_blk.append(ForRange(k2, ZERO, k_dim, ONE, k2_blk, Scope("loop"), simd=True))

  v_blk.append(ForRange(i_lp, ZERO, m_dim, ONE, i_blk, Scope("loop")))
  body.append(ForRange(v_lp, ZERO, n_dim, ONE, v_blk, Scope("loop")))
  body.append(ReleaseScope(scope))

  plan: MonoidalTilePlan | None = None
  if use_cce_plan:
    assert g_buf is not None and seed.tgt_buf is not None
    out_bufs: dict[str, Var] = {}
    if dh_buf is not None:
      out_bufs["dh"] = dh_buf
    if dw_buf is not None:
      out_bufs["dw"] = dw_buf
    aux_exprs: dict[str, Expr] = {
      "m_buf": seed.m_buf,
      "m_offset": ZERO,
      "l_buf": seed.l_buf,
      "l_offset": ZERO,
      "g_buf": g_buf,
      "g_offset": g_off,
      "target_buf": seed.tgt_buf,
      "target_offset": seed.tgt_offset if seed.tgt_offset is not None else ZERO,
      "active_h": Const(1 if dh_buf is not None else 0, I),
      "active_w": Const(1 if dw_buf is not None else 0, I),
    }
    if cpu_blas and facts is not None and elt.name in ("float32", "float64"):
      from .monoid_tile import _extract_dense_2d_blas

      ha = _extract_dense_2d_blas(seed.h_stage, facts, transpose_semantic=False)
      wb = _extract_dense_2d_blas(seed.w_stage, facts, transpose_semantic=True)
      if ha is not None and wb is not None:
        a_buf, a_off, lda, ta = ha
        b_buf, b_off, ldb, tb = wb
        aux_exprs["_cpu_blas"] = Const(1, I)
        aux_exprs["_a_buf"] = a_buf
        aux_exprs["_a_off"] = a_off
        aux_exprs["_lda"] = lda
        aux_exprs["_ta"] = Const(ta, I)
        aux_exprs["_b_buf"] = b_buf
        aux_exprs["_b_off"] = b_off
        aux_exprs["_ldb"] = ldb
        aux_exprs["_tb"] = Const(tb, I)
    plan = MonoidalTilePlan(
      kind="cce_bwd",
      elt=elt,
      batch_shape=(),
      batch_index=(),
      m_dim=m_dim,
      n_dim=n_dim,
      k_dim=k_dim,
      stages={"h": seed.h_stage, "w": seed.w_stage},
      out_bufs=out_bufs,
      aux_exprs=aux_exprs,
    )

  tile = IndexTile(
    shape=(n_dim,),
    tile_shape=(n_dim,),
    origin=origin,
    extent=extent,
    stages=[],
    body=body,
    scope=scope,
    level="shared",
    parallel=True,
    loc=seed.stmt.loc,
    monoidal_tile=plan,
  )
  return [*pre, tile, *post]


def _match_cce_grad_scatter(
  s: IndexScatter,
  dlog_buf: Var,
  m_dim: Expr,
  n_dim: Expr,
  k_dim: Expr,
  elt: ScalarType,
  facts: IndexFacts,
) -> tuple[str, Var, Var | None] | None:
  """Match 3D ``IndexScatter(add)`` over ``(M, V, K)`` accumulating ``dLogits[i, v] * W[k, v]``
  directly into row-major ``(M, K)`` buffer ``dh_buf[i * K + k]`` (e.g. reshaped 3D hidden state)."""
  if len(s.updates) != 1 or s.where is not None or s.scope.owned or len(s.shape) != 3:
    return None
  upd = s.updates[0]
  if upd.op != "add" or upd.buf.type.elt is not elt:
    return None
  if not facts.same_shape(s.shape, (m_dim, n_dim, k_dim)):
    return None
  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in s.body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  si0, si1, si2 = s.index
  if not f_facts.same_expr(_resolve_local(s.target, vals), row_major_index((si0, si2), (m_dim, k_dim))):
    return None
  fv = _resolve_local(upd.value, vals)
  if not (isinstance(fv, Prim) and fv.op == "mul" and len(fv.args) == 2):
    return None
  a0, a1 = _resolve_local(fv.args[0], vals), _resolve_local(fv.args[1], vals)
  dl_load = (
    a0
    if (isinstance(a0, Load) and a0.buf is dlog_buf)
    else (a1 if isinstance(a1, Load) and a1.buf is dlog_buf else None)
  )
  if dl_load is None:
    return None
  if not f_facts.same_expr(dl_load.index, row_major_index((si0, si1), (m_dim, n_dim))):
    return None
  return "dh", upd.buf, None


def _find_materialized_dot_buf(
  out: list[Stmt],
  seed: _CCEBwdSeed,
  facts: IndexFacts,
) -> Var | None:
  """Return an already-materialized ``(M, N)`` buffer in ``out`` holding the exact same
  ``dot(H[i], W[v])`` as ``seed``, provided neither the buffer nor ``H``/``W`` was
  overwritten afterwards.

  When the forward logits matrix ``logits = H @ W`` is still materialized in memory
  (not eliminated by ``flash_lse``), recomputing ``H @ W`` inside ``cce_bwd`` saves zero
  peak memory while replacing two fast GEMMs with an atomic-heavy recomputation kernel.
  Reusing ``logits`` turns ``dLogits`` into a cheap elementwise kernel and keeps ``dW`` /
  ``dH`` as pure GEMMs (fast on both vendor BLAS and compiled tiled GEMM).
  """
  from .monoid_tile import _analyze_red_contraction

  def _stage_buf_uids(st: TileStage) -> set[int]:
    uids: set[int] = set()
    for x in ir.walk_expr(st.value):
      if isinstance(x, Load):
        uids.add(x.buf.uid)
    for b_st in ir.walk_stmts(st.body):
      for e_s in ir.stmt_exprs(b_st):
        for x in ir.walk_expr(e_s):
          if isinstance(x, Load):
            uids.add(x.buf.uid)
    return uids

  def _same_stage(a: TileStage, b: TileStage) -> bool:
    if len(a.index) != len(b.index) or a.body or b.body:
      return False
    sub = {bv.uid: av for av, bv in zip(a.index, b.index)}
    b_val = Cloner(sub).expr(b.value)
    return facts.same_expr(a.value, b_val)

  hw_uids = _stage_buf_uids(seed.h_stage) | _stage_buf_uids(seed.w_stage)
  clobbered: set[int] = set()
  for st in reversed(out):
    if isinstance(st, IndexMap) and not st.ordered and len(st.shape) == 2 and not st.scope.owned:
      if facts.same_expr(st.shape[0], seed.m_dim) and facts.same_expr(st.shape[1], seed.n_dim):
        body = [t for t in st.body if not isinstance(t, (ir.Comment, ReleaseScope))]
        reds = [(pos, t) for pos, t in enumerate(body) if isinstance(t, IndexReduce)]
        stores = [t for t in body if isinstance(t, Store)]
        if len(reds) == 1 and len(stores) == 1 and stores[0].atomic is None:
          r_pos, red = reds[0]
          store = stores[0]
          if (
            store.buf.type.elt is seed.elt
            and store.buf.uid not in clobbered
            and not (hw_uids & clobbered)
            and facts.same_expr(store.index, row_major_index(st.index, st.shape))
          ):
            i_v, v_v = st.index
            an = _analyze_red_contraction(
              red, i_v, v_v, {i_v.uid, v_v.uid}, [t for t in body[:r_pos] if isinstance(t, Assign)]
            )
            if an is not None and an[0] == "dot":
              _, k_d, h_st, w_st, dot_v, _, _ = an
              if (
                facts.same_expr(k_d, seed.k_dim)
                and isinstance(store.value, Var)
                and store.value.uid == dot_v.uid
                and (
                  (_same_stage(seed.h_stage, h_st) and _same_stage(seed.w_stage, w_st))
                  or (_same_stage(seed.h_stage, w_st) and _same_stage(seed.w_stage, h_st))
                )
              ):
                return store.buf
    for wr in ir.walk_stmts([st]):
      if isinstance(wr, Store):
        clobbered.add(wr.buf.uid)
  return None


def fuse_cce_bwd(
  block: list[Stmt],
  facts: IndexFacts,
  binfo: BufferInfo,
  gone: set[int],
  owner: Scope,
  *,
  cpu_blas: bool = False,
  _zero_out_uids_parent: set[int] | None = None,
) -> tuple[list[Stmt], bool]:
  """Fuse post-AD Cut Cross-Entropy / LogSumExp backward chains into zero-``O(M*V)`` ``cce_bwd`` tiles."""
  out: list[Stmt] = []
  n = len(block)
  k = 0
  changed = False
  walk_facts = facts.fork()
  zero_out_uids: set[int] = set()

  while k < n:
    s = block[k]
    seed = _match_cce_bwd_seed(s, k, walk_facts)
    if seed is not None and seed.dlog_buf.uid in binfo.local_allocs and seed.dlog_buf.uid not in binfo.escapes:
      # If the forward logits matrix `H @ W` is already materialized in `out`, reuse it directly
      # inside `s` (turning `dLogits` into an elementwise map and keeping `dW`/`dH` as pure GEMMs).
      mat_logits = _find_materialized_dot_buf(out, seed, walk_facts)
      if mat_logits is not None and isinstance(s, IndexMap):
        i_v, v_v = s.index
        logits_load = Load(mat_logits, row_major_index((i_v, v_v), s.shape))
        new_body: list[Stmt] = []
        replaced_dot = False
        for t in s.body:
          if isinstance(t, IndexReduce) and len(t.folds) == 1:
            new_body.append(Assign(t.folds[0].result, logits_load))
            replaced_dot = True
          else:
            new_body.append(t)
        if replaced_dot:
          new_s = replace(s, body=new_body)
          out.append(new_s)
          walk_facts.record_stmt(new_s)
          k += 1
          changed = True
          continue
      hoist: list[Stmt] = []
      chain: list[Stmt] = [s]
      wf = walk_facts.fork()
      wf.record_stmt(s)
      dead_uids = {seed.dlog_buf.uid}

      dh_buf: Var | None = None
      dh_prev: Var | None = None
      dw_buf: Var | None = None
      dw_prev: Var | None = None
      dw_transposed = False
      end_idx = k
      idx = k + 1
      failed = False

      while idx < n and idx - k <= 32:
        cur_reads = _buf_read_counts(chain, dead_uids)
        if binfo.readers.get(seed.dlog_buf.uid, 0) == cur_reads[seed.dlog_buf.uid] and (
          dh_buf is not None or dw_buf is not None
        ):
          break
        st = block[idx]
        out_written = {b.uid for b in (dh_buf, dw_buf) if b is not None}
        if isinstance(st, (Alloc, Release, Assign, Check, ir.Comment)):
          if isinstance(st, (Assign, Check)) and (
            _stmt_reads_any_buf(st, dead_uids) or (out_written and _stmt_reads_any_buf(st, out_written))
          ):
            failed = True
            break
          if isinstance(st, Release) and st.var.uid in out_written:
            failed = True
            break
          wf.record_stmt(st)
          hoist.append(st)
          end_idx = idx
          idx += 1
          continue
        if out_written and (_stmt_reads_any_buf(st, out_written) or _stmt_writes_any_buf(st, out_written)):
          failed = True
          break
        if not _stmt_reads_any_buf(st, dead_uids) and not _stmt_writes_any_buf(st, dead_uids):
          wf.record_stmt(st)
          hoist.append(st)
          end_idx = idx
          idx += 1
          continue
        if isinstance(st, IndexScatter):
          cm = _match_cce_grad_scatter(st, seed.dlog_buf, seed.m_dim, seed.n_dim, seed.k_dim, seed.elt, wf)
        elif isinstance(st, IndexMap):
          cm = _match_cce_grad_consumer(st, seed.dlog_buf, seed.m_dim, seed.n_dim, seed.k_dim, seed.elt, wf)
        else:
          break
        if cm is None:
          failed = True
          break
        ckind, cbuf, cprev = cm
        if ckind == "dh" and dh_buf is None:
          dh_buf, dh_prev = cbuf, cprev
        elif ckind == "dw_kv" and dw_buf is None:
          dw_buf, dw_prev = cbuf, cprev
          dw_transposed = False
        elif ckind == "dw_vk" and dw_buf is None:
          dw_buf, dw_prev = cbuf, cprev
          dw_transposed = True
        else:
          failed = True
          break
        chain.append(st)
        end_idx = idx
        wf.record_stmt(st)
        idx += 1

      if not failed and (dh_buf is not None or dw_buf is not None):
        in_chain = _buf_read_counts(chain, dead_uids)
        if binfo.readers.get(seed.dlog_buf.uid, 0) == in_chain[seed.dlog_buf.uid]:
          out_buf_uids = {b.uid for b, p in ((dh_buf, dh_prev), (dw_buf, dw_prev)) if b is not None and p is None}
          zero_out_uids.update(out_buf_uids)
          for h_st in hoist:
            if isinstance(h_st, Alloc) and h_st.var.uid in dead_uids:
              continue
            if isinstance(h_st, Alloc) and h_st.var.uid in out_buf_uids and not h_st.zero:
              out.append(replace(h_st, zero=True))
            else:
              out.append(h_st)
          # Initialize dst = prev_buf when accumulating onto an earlier partial gradient (e.g. split CCE)
          for dst_b, prev_b, shp in (
            (dh_buf, dh_prev, (seed.m_dim, seed.k_dim)),
            (dw_buf, dw_prev, (seed.n_dim, seed.k_dim) if dw_transposed else (seed.k_dim, seed.n_dim)),
          ):
            if dst_b is not None and prev_b is not None:
              ci0, ci1 = Var("cp0", I), Var("cp1", I)
              cidx = row_major_index((ci0, ci1), shp)
              csc = Scope("map")
              out.append(IndexMap(shp, (ci0, ci1), [Store(dst_b, cidx, Load(prev_b, cidx)), ReleaseScope(csc)], csc))
          seed_eff = seed
          g_tmp_buf: Var | None = None
          if seed.g_row_expr is not None and seed.g_row_ivar is not None:
            g_tmp_buf = Var("cce_grow", BufType(seed.elt))
            owner.owned.append(g_tmp_buf)
            out.append(Alloc(g_tmp_buf, seed.m_dim, zero=False))
            gi_v = Var("cce_gi", I)
            g_sc = Scope("map")
            cl_g = Cloner({seed.g_row_ivar.uid: gi_v})
            out.append(
              IndexMap(
                (seed.m_dim,),
                (gi_v,),
                [Store(g_tmp_buf, gi_v, cl_g.expr(seed.g_row_expr)), ReleaseScope(g_sc)],
                g_sc,
              )
            )
            seed_eff = replace(
              seed,
              g_buf=g_tmp_buf,
              g_offset=ZERO,
              g_expr=Load(g_tmp_buf, gi_v),
              g_row_ivar=None,
              g_row_expr=None,
            )
          out.extend(_build_cce_bwd_stmts(seed_eff, dh_buf, dw_buf, dw_transposed, owner, wf, cpu_blas=cpu_blas))
          if g_tmp_buf is not None:
            out.append(Release(g_tmp_buf))
          gone.update(dead_uids)
          walk_facts = wf
          k = end_idx + 1
          changed = True
          continue

    if isinstance(s, ir.If):
      new_then, ch_t = fuse_cce_bwd(
        s.then, walk_facts.fork(), binfo, gone, owner, cpu_blas=cpu_blas, _zero_out_uids_parent=zero_out_uids
      )
      new_else, ch_e = fuse_cce_bwd(
        s.orelse, walk_facts.fork(), binfo, gone, owner, cpu_blas=cpu_blas, _zero_out_uids_parent=zero_out_uids
      )
      if ch_t or ch_e:
        s = ir.If(s.cond, new_then, new_else)
        changed = True
    elif isinstance(s, ForRange):
      new_body, ch_b = fuse_cce_bwd(
        s.body, walk_facts.fork(), binfo, gone, owner, cpu_blas=cpu_blas, _zero_out_uids_parent=zero_out_uids
      )
      if ch_b:
        s = replace(s, body=new_body)
        changed = True
    elif isinstance(s, ir.While):
      new_body, ch_b = fuse_cce_bwd(
        s.body, walk_facts.fork(), binfo, gone, owner, cpu_blas=cpu_blas, _zero_out_uids_parent=zero_out_uids
      )
      if ch_b:
        s = replace(s, body=new_body)
        changed = True

    walk_facts.record_stmt(s)
    out.append(s)
    k += 1

  if _zero_out_uids_parent is not None and zero_out_uids:
    _zero_out_uids_parent.update(zero_out_uids)
  if changed and zero_out_uids:
    out = _zero_allocs_in(out, zero_out_uids)
  return out, changed


# ---------------------------------------------------------------------------
# General Ephemeral-Pairwise Backward Tiling (Zero-O(M*N) Multi-Tile Fusion)
# ---------------------------------------------------------------------------


@dataclass
class _EphNode:
  buf: Var
  stmt: IndexMap
  pre_stmts: list[Stmt]
  val_expr: Expr
  index: tuple[Var, ...]
  elt: ScalarType


@dataclass
class _EphConsumer:
  kind: str  # "m_map", "n_map", "m_map_atomic", "n_map_atomic", "mn_map", "m_scatter", "n_scatter", "scalar_reduce"
  stmt: Stmt
  out_buf: Var | None
  prev_buf: Var | None
  out_shape: tuple[Expr, ...]
  b_vars: tuple[Var, ...]
  i_var: Var
  j_var: Var
  c_vars: tuple[Var, ...]
  c_shape: tuple[Expr, ...]
  pre_stmts: list[Stmt]
  val_expr: Expr
  store_idx: Expr | None
  atomic: bool
  elt: ScalarType
  scalar_result: Var | None = None
  read_eph_uids: frozenset[int] = frozenset()


def _replace_eph_loads_expr(e: Expr, eph_val_map: dict[int, Expr]) -> Expr:
  if isinstance(e, Load):
    repl = eph_val_map.get(e.buf.uid)
    if repl is not None:
      return repl
    ni = _replace_eph_loads_expr(e.index, eph_val_map)
    return e if ni is e.index else Load(e.buf, ni)
  if isinstance(e, Prim):
    na = tuple(_replace_eph_loads_expr(a, eph_val_map) for a in e.args)
    return e if all(a is b for a, b in zip(na, e.args)) else Prim(e.op, na, e.type)
  if isinstance(e, Cast):
    na = _replace_eph_loads_expr(e.arg, eph_val_map)
    return e if na is e.arg else Cast(na, e.type)
  return e


def _replace_eph_loads_stmt(st: Stmt, eph_val_map: dict[int, Expr]) -> Stmt:
  if isinstance(st, Assign):
    nv = _replace_eph_loads_expr(st.value, eph_val_map)
    return st if nv is st.value else Assign(st.var, nv)
  if isinstance(st, Check):
    nc = _replace_eph_loads_expr(st.cond, eph_val_map)
    na = tuple(_replace_eph_loads_expr(a, eph_val_map) for a in st.args)
    return replace(st, cond=nc, args=na)
  if isinstance(st, IndexReduce):
    nb = [_replace_eph_loads_stmt(t, eph_val_map) for t in st.body]
    nf = [
      replace(
        f,
        value=_replace_eph_loads_expr(f.value, eph_val_map),
        combined=_replace_eph_loads_expr(f.combined, eph_val_map),
        combine=[_replace_eph_loads_stmt(ct, eph_val_map) for ct in f.combine],
      )
      for f in st.folds
    ]
    return replace(st, body=nb, folds=nf, parallel=False)
  return st


def _match_row_major_vars(
  idx_e: Expr,
  full_shape: tuple[Expr, ...],
  cand_vars: tuple[Var, ...],
  cand_dims: tuple[Expr, ...],
  vals: dict[int, Expr],
  facts: IndexFacts,
) -> tuple[Var, ...] | None:
  """Peel a row-major index expression over ``full_shape`` (either flat-stride
  ``b*(H*M*N) + h*(M*N) + i*N + j`` or Horner-nested ``((b*H + h)*M + i)*N + j``)
  to recover the exact tuple of distinct loop variables from ``cand_vars``."""
  r = len(full_shape)
  if len(cand_vars) < r:
    return None
  dim_by_uid = {v.uid: d for v, d in zip(cand_vars, cand_dims)}
  var_by_uid = {v.uid: v for v in cand_vars}

  # Method 1: Flat-stride additive decomposition: sum_k (v_k * stride_k)
  strides: list[Expr] = [ONE] * r
  acc: Expr = ONE
  for ax in range(r - 1, -1, -1):
    strides[ax] = acc
    if ax > 0:
      acc = imul(acc, full_shape[ax]) if not (isinstance(acc, Const) and int(acc.value) == 1) else full_shape[ax]

  def _collect_adds(e: Expr, out_t: list[Expr]) -> None:
    er = facts.resolve(_resolve_local(e, vals))
    if isinstance(er, Const) and int(er.value) == 0:
      return
    if isinstance(er, Prim) and er.op == "add" and len(er.args) == 2:
      _collect_adds(er.args[0], out_t)
      _collect_adds(er.args[1], out_t)
    else:
      out_t.append(er)

  terms: list[Expr] = []
  _collect_adds(idx_e, terms)
  if len(terms) == r:
    matched: list[Var | None] = [None] * r
    used_u: set[int] = set()
    used_t: set[int] = set()
    # Match from largest stride (ax=0) down to unit stride (ax=r-1)
    for ax in range(r):
      st_e = strides[ax]
      dim_e = full_shape[ax]
      is_unit = isinstance(st_e, Const) and int(st_e.value) == 1
      for ti, tm in enumerate(terms):
        if ti in used_t:
          continue
        cand_v: Var | None = None
        if is_unit and isinstance(tm, Var) and tm.uid in var_by_uid and tm.uid not in used_u:
          if facts.same_expr(dim_by_uid[tm.uid], dim_e):
            cand_v = tm
        elif isinstance(tm, Prim) and tm.op == "mul" and len(tm.args) == 2:
          a0, a1 = _resolve_local(tm.args[0], vals), _resolve_local(tm.args[1], vals)
          if (
            isinstance(a0, Var)
            and a0.uid in var_by_uid
            and a0.uid not in used_u
            and facts.same_expr(dim_by_uid[a0.uid], dim_e)
            and facts.same_expr(a1, st_e)
          ):
            cand_v = a0
          elif (
            isinstance(a1, Var)
            and a1.uid in var_by_uid
            and a1.uid not in used_u
            and facts.same_expr(dim_by_uid[a1.uid], dim_e)
            and facts.same_expr(a0, st_e)
          ):
            cand_v = a1
        if cand_v is not None:
          matched[ax] = cand_v
          used_u.add(cand_v.uid)
          used_t.add(ti)
          break
    if all(v is not None for v in matched):
      res = tuple(v for v in matched if v is not None)
      if facts.same_expr(idx_e, row_major_index(res, full_shape)):
        return res

  # Method 2: Horner-nested ((v0 * D1 + v1) * D2 + v2)...
  def _is_mul_by(e: Expr, dim: Expr) -> Expr | None:
    er = _resolve_local(e, vals)
    if isinstance(er, Prim) and er.op == "mul" and len(er.args) == 2:
      if facts.same_expr(er.args[1], dim):
        return er.args[0]
      if facts.same_expr(er.args[0], dim):
        return er.args[1]
    if isinstance(dim, Const) and int(dim.value) == 1:
      return er
    return None

  matched_rev: list[Var] = []
  used_uids: set[int] = set()
  cur = _resolve_local(idx_e, vals)
  for ax in range(r - 1, 0, -1):
    dim = full_shape[ax]
    if isinstance(cur, Prim) and cur.op == "add" and len(cur.args) == 2:
      a0, a1 = _resolve_local(cur.args[0], vals), _resolve_local(cur.args[1], vals)
      hit_v: Var | None = None
      rest: Expr | None = None
      if (
        isinstance(a1, Var)
        and a1.uid in var_by_uid
        and a1.uid not in used_uids
        and facts.same_expr(dim_by_uid[a1.uid], dim)
      ):
        cand_rest = _is_mul_by(a0, dim)
        if cand_rest is not None:
          hit_v, rest = a1, cand_rest
      if (
        hit_v is None
        and isinstance(a0, Var)
        and a0.uid in var_by_uid
        and a0.uid not in used_uids
        and facts.same_expr(dim_by_uid[a0.uid], dim)
      ):
        cand_rest = _is_mul_by(a1, dim)
        if cand_rest is not None:
          hit_v, rest = a0, cand_rest
      if hit_v is None or rest is None:
        return None
      matched_rev.append(hit_v)
      used_uids.add(hit_v.uid)
      cur = _resolve_local(rest, vals)
    else:
      return None

  if (
    isinstance(cur, Var)
    and cur.uid in var_by_uid
    and cur.uid not in used_uids
    and facts.same_expr(dim_by_uid[cur.uid], full_shape[0])
  ):
    matched_rev.append(cur)
    res = tuple(reversed(matched_rev))
    if facts.same_expr(idx_e, row_major_index(res, full_shape)):
      return res
  return None


def _match_ephemeral_map(
  s: Stmt,
  expected_shape: tuple[Expr, ...] | None,
  facts: IndexFacts,
  binfo: BufferInfo,
  allowed_eph_uids: set[int],
) -> _EphNode | None:
  """Match a pure local non-escaping ``(*B, M, N)`` ``IndexMap`` writing a single buffer
  at ``row_major_index(s.index, s.shape)``, reading any earlier ephemeral buffers only at
  the exact same coordinate ``(*b, i, j)``."""
  if not isinstance(s, IndexMap) or s.ordered or len(s.shape) < 2 or s.scope.owned:
    return None
  if expected_shape is not None and not facts.same_shape(s.shape, expected_shape):
    return None
  body = [t for t in s.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  if not body or not isinstance(body[-1], Store):
    return None
  store = body[-1]
  if store.atomic is not None:
    return None
  buf = store.buf
  if buf.uid not in binfo.local_allocs or buf.uid in binfo.escapes or binfo.readers.get(buf.uid, 0) < 1:
    return None
  pre = body[:-1]
  for t in pre:
    if isinstance(t, (Assign, Check)):
      continue
    if isinstance(t, IndexReduce):
      if t.scope.owned or t.where is not None or t.pre:
        return None
      continue
    return None

  f_facts = facts.fork()
  for t in pre:
    f_facts.record_stmt(t)
  expected_idx = row_major_index(s.index, s.shape)
  if not f_facts.same_expr(store.index, expected_idx):
    return None

  # Verify any reads of earlier ephemeral buffers are at the exact same (*b, i, j) point!
  if allowed_eph_uids:
    for st_ in (*pre, store):
      for ex in ir.stmt_exprs(st_):
        for n in ir.walk_expr(ex):
          if isinstance(n, Load) and n.buf.uid in allowed_eph_uids:
            if not f_facts.same_expr(n.index, expected_idx):
              return None
      if isinstance(st_, IndexReduce):
        for r_st in st_.body:
          for ex in ir.stmt_exprs(r_st):
            for n in ir.walk_expr(ex):
              if isinstance(n, Load) and n.buf.uid in allowed_eph_uids:
                if not f_facts.same_expr(n.index, expected_idx):
                  return None
        for fl in st_.folds:
          for ex in (fl.value, fl.combined):
            for n in ir.walk_expr(ex):
              if isinstance(n, Load) and n.buf.uid in allowed_eph_uids:
                if not f_facts.same_expr(n.index, expected_idx):
                  return None

  return _EphNode(buf=buf, stmt=s, pre_stmts=pre, val_expr=store.value, index=s.index, elt=buf.type.elt)


def _all_eph_loads_in(stmts: list[Stmt], eph_uids: set[int]) -> list[Load]:
  out: list[Load] = []
  for st in stmts:
    for ex in ir.stmt_exprs(st):
      for n in ir.walk_expr(ex):
        if isinstance(n, Load) and n.buf.uid in eph_uids:
          out.append(n)
    if isinstance(st, IndexReduce):
      out.extend(_all_eph_loads_in(st.body, eph_uids))
      for fl in st.folds:
        for ex in (fl.value, fl.combined):
          for n in ir.walk_expr(ex):
            if isinstance(n, Load) and n.buf.uid in eph_uids:
              out.append(n)
    elif isinstance(st, IndexScatter):
      out.extend(_all_eph_loads_in(st.body, eph_uids))
      for u in st.updates:
        for n in ir.walk_expr(u.value):
          if isinstance(n, Load) and n.buf.uid in eph_uids:
            out.append(n)
  return out


def _match_eph_consumer(
  st: Stmt,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  eph_uids: set[int],
  facts: IndexFacts,
) -> _EphConsumer | None:
  """Classify a statement reading ephemeral ``(*B, M, N)`` buffer(s) into a fusible tiled consumer."""
  full_shape = (*batch_shape, m_dim, n_dim)
  nb = len(batch_shape)

  # Case 1: Top-level scalar IndexReduce(*B, M, N) (e.g. dTemp)
  if isinstance(st, IndexReduce):
    if st.where is not None or st.pre or st.scope.owned or len(st.folds) != 1:
      return None
    f = st.folds[0]
    if f.op != "add" or f.carries or f.combine or not (isinstance(f.init, Const) and float(f.init.value) == 0.0):
      return None
    if not facts.same_shape(st.shape, full_shape):
      return None
    f_facts = facts.fork()
    for t in st.body:
      if not isinstance(t, (Assign, Check, ir.Comment, ReleaseScope)):
        return None
      f_facts.record_stmt(t)
    expected_idx = row_major_index(st.index, full_shape)
    loads = _all_eph_loads_in([st], eph_uids)
    if not loads or any(not f_facts.same_expr(ld.index, expected_idx) for ld in loads):
      return None
    pre = [t for t in st.body if not isinstance(t, (ir.Comment, ReleaseScope))]
    return _EphConsumer(
      kind="scalar_reduce",
      stmt=st,
      out_buf=None,
      prev_buf=None,
      out_shape=(),
      b_vars=st.index[:nb],
      i_var=st.index[nb],
      j_var=st.index[nb + 1],
      c_vars=(),
      c_shape=(),
      pre_stmts=pre,
      val_expr=f.value,
      store_idx=None,
      atomic=True,
      elt=f.result.type,
      scalar_result=f.result,
      read_eph_uids=frozenset(ld.buf.uid for ld in loads),
    )

  # Case 2: IndexScatter(*B, M, N) (e.g. dColBias (1, N), dAlibi (1, H, M, N))
  if isinstance(st, IndexScatter):
    if len(st.updates) != 1 or st.where is not None or st.scope.owned:
      return None
    upd = st.updates[0]
    if upd.op != "add":
      return None
    if not facts.same_shape(st.shape, full_shape):
      return None
    f_facts = facts.fork()
    vals: dict[int, Expr] = {}
    for t in st.body:
      if not isinstance(t, (Assign, Check, ir.Comment, ReleaseScope)):
        return None
      f_facts.record_stmt(t)
      if isinstance(t, Assign):
        vals[t.var.uid] = t.value
    expected_idx = row_major_index(st.index, full_shape)
    loads = _all_eph_loads_in([st], eph_uids)
    if not loads or any(not f_facts.same_expr(ld.index, expected_idx) for ld in loads):
      return None
    b_vs, i_v, j_v = st.index[:nb], st.index[nb], st.index[nb + 1]
    pre = [t for t in st.body if not isinstance(t, (ir.Comment, ReleaseScope))]
    # Check whether target depends on i_v (inlining local assigns for dependency check)
    tgt_e = _resolve_local(st.target, vals)
    used_uids: set[int] = set()
    stk = [tgt_e]
    seen_u: set[int] = set()
    while stk:
      cur = stk.pop()
      for n in ir.walk_expr(cur):
        if isinstance(n, Var):
          used_uids.add(n.uid)
          if n.uid in vals and n.uid not in seen_u:
            seen_u.add(n.uid)
            stk.append(vals[n.uid])
    uses_i = i_v.uid in used_uids
    uses_j = j_v.uid in used_uids
    if not uses_i and uses_j:
      exact_n = f_facts.same_expr(st.target, row_major_index((*b_vs, j_v), (*batch_shape, n_dim)))
      return _EphConsumer(
        kind="n_scatter",
        stmt=st,
        out_buf=upd.buf,
        prev_buf=None,
        out_shape=(),
        b_vars=b_vs,
        i_var=i_v,
        j_var=j_v,
        c_vars=(),
        c_shape=(),
        pre_stmts=pre,
        val_expr=upd.value,
        store_idx=st.target,
        atomic=not exact_n,
        elt=upd.buf.type.elt,
        read_eph_uids=frozenset(ld.buf.uid for ld in loads),
      )
    exact_mn = f_facts.same_expr(st.target, expected_idx)
    return _EphConsumer(
      kind="m_scatter",
      stmt=st,
      out_buf=upd.buf,
      prev_buf=None,
      out_shape=(),
      b_vars=b_vs,
      i_var=i_v,
      j_var=j_v,
      c_vars=(),
      c_shape=(),
      pre_stmts=pre,
      val_expr=upd.value,
      store_idx=st.target,
      atomic=not exact_mn,
      elt=upd.buf.type.elt,
      read_eph_uids=frozenset(ld.buf.uid for ld in loads),
    )

  # Case 3: IndexMap consumer (pointwise or single-IndexReduce contraction)
  if not isinstance(st, IndexMap) or st.ordered or st.scope.owned:
    return None
  body = [t for t in st.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  if not body or not isinstance(body[-1], Store):
    return None
  store = body[-1]
  if store.atomic is not None:
    return None
  reds = [(pos, t) for pos, t in enumerate(body[:-1]) if isinstance(t, IndexReduce)]

  # Case 3a: Pointwise (*B, M, N) IndexMap writing an escaping / non-ephemeral output
  if not reds:
    if not facts.same_shape(st.shape, full_shape):
      return None
    pre = body[:-1]
    if any(not isinstance(t, (Assign, Check)) for t in pre):
      return None
    f_facts = facts.fork()
    for t in pre:
      f_facts.record_stmt(t)
    expected_idx = row_major_index(st.index, full_shape)
    if not f_facts.same_expr(store.index, expected_idx):
      return None
    loads = _all_eph_loads_in([*pre, store], eph_uids)
    if not loads or any(not f_facts.same_expr(ld.index, expected_idx) for ld in loads):
      return None
    return _EphConsumer(
      kind="mn_map",
      stmt=st,
      out_buf=store.buf,
      prev_buf=None,
      out_shape=st.shape,
      b_vars=st.index[:nb],
      i_var=st.index[nb],
      j_var=st.index[nb + 1],
      c_vars=(),
      c_shape=(),
      pre_stmts=pre,
      val_expr=store.value,
      store_idx=store.index,
      atomic=False,
      elt=store.buf.type.elt,
      read_eph_uids=frozenset(ld.buf.uid for ld in loads),
    )

  # Case 3b: IndexMap with a single add-IndexReduce over M or N (dQ, dK, dV, dX, dY, dH, dW, ...)
  if len(reds) != 1:
    return None
  r_pos, red = reds[0]
  if red.scope.owned or red.where is not None or red.pre or len(red.folds) != 1:
    return None
  f = red.folds[0]
  if f.op != "add" or f.carries or f.combine or not (isinstance(f.init, Const) and float(f.init.value) == 0.0):
    return None
  if any(not isinstance(t, (Assign, Check)) for t in (*body[:r_pos], *body[r_pos + 1 : -1])):
    return None
  if any(not isinstance(t, (Assign, Check, ir.Comment, ReleaseScope)) for t in red.body):
    return None

  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in (*body[:r_pos], *red.body, *body[r_pos + 1 : -1]):
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value

  out_idx = row_major_index(st.index, st.shape)
  if not f_facts.same_expr(store.index, out_idx):
    return None
  sv = _resolve_local(store.value, vals)
  prev_buf: Var | None = None
  if sv is not f.result:
    if isinstance(sv, Prim) and sv.op == "add" and len(sv.args) == 2:
      sa, sb = _resolve_local(sv.args[0], vals), _resolve_local(sv.args[1], vals)
      if sb is f.result and isinstance(sa, Load) and f_facts.same_expr(sa.index, out_idx):
        prev_buf = sa.buf
      elif sa is f.result and isinstance(sb, Load) and f_facts.same_expr(sb.index, out_idx):
        prev_buf = sb.buf
      else:
        return None
    else:
      return None

  # Require no post-reduce transforms on f.result (otherwise we can't accumulate pointwise)
  if body[r_pos + 1 : -1]:
    for t in body[r_pos + 1 : -1]:
      if isinstance(t, Assign) and _expr_uses_uids(t.value, {f.result.uid}):
        return None

  loads = _all_eph_loads_in([red], eph_uids)
  if not loads:
    return None
  # Ensure no ephemeral loads outside the reduction
  if _all_eph_loads_in([*body[:r_pos], *body[r_pos + 1 :]], eph_uids):
    return None

  all_vars = (*st.index, *red.index)
  all_dims = (*st.shape, *red.shape)
  matched_vars = _match_row_major_vars(loads[0].index, full_shape, all_vars, all_dims, vals, f_facts)
  if matched_vars is None:
    return None
  expected_eph_idx = row_major_index(matched_vars, full_shape)
  if any(not f_facts.same_expr(ld.index, expected_eph_idx) for ld in loads):
    return None

  b_vs, i_v, j_v = matched_vars[:nb], matched_vars[nb], matched_vars[nb + 1]
  out_uids = {v.uid for v in st.index}
  red_uids = {v.uid for v in red.index}
  eph_var_uids = {v.uid for v in matched_vars}

  # All red_vars must be drawn from matched_vars (no extra unmapped inner reduction axes)
  if not red_uids.issubset(eph_var_uids):
    return None

  c_pairs = [(v, d) for v, d in zip(st.index, st.shape) if v.uid not in eph_var_uids]
  c_vars = tuple(p[0] for p in c_pairs)
  c_shape = tuple(p[1] for p in c_pairs)
  pre_all = [t for t in (*body[:r_pos], *red.body) if not isinstance(t, (ir.Comment, ReleaseScope))]

  all_b_in_out = all(bv.uid in out_uids for bv in b_vs)
  if i_v.uid in out_uids and j_v.uid in red_uids:
    kind = "m_map" if all_b_in_out else "m_map_atomic"
    atomic = not all_b_in_out
  elif j_v.uid in out_uids and i_v.uid in red_uids:
    kind = "n_map" if all_b_in_out else "n_map_atomic"
    atomic = not all_b_in_out
  else:
    return None

  return _EphConsumer(
    kind=kind,
    stmt=st,
    out_buf=store.buf,
    prev_buf=prev_buf,
    out_shape=st.shape,
    b_vars=b_vs,
    i_var=i_v,
    j_var=j_v,
    c_vars=c_vars,
    c_shape=c_shape,
    pre_stmts=pre_all,
    val_expr=f.value,
    store_idx=out_idx,
    atomic=atomic,
    elt=store.buf.type.elt,
    read_eph_uids=frozenset(ld.buf.uid for ld in loads),
  )


def _emit_eph_pass_tile(
  *,
  side: str,  # "m" or "n"
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  eph_nodes: list[_EphNode],
  consumers: list[_EphConsumer],
  scalar_bufs: dict[int, Var],
  loc,
) -> IndexTile:
  """Build one parallel multi-tile ``IndexTile(level='shared', parallel=True)`` over
  ``(*batch_shape, M)`` (``side='m'``, origin ``epqo``) or ``(*batch_shape, N)``
  (``side='n'``, origin ``epko``), computing the ephemeral DAG in registers."""
  tile_dim = m_dim if side == "m" else n_dim
  inner_dim = n_dim if side == "m" else m_dim
  outer_shape = (*batch_shape, tile_dim)
  tile_shape = (*(ONE for _ in batch_shape), Const(32, I))
  origin = tuple(Var(f"ep{side}b{bi}", I) for bi in range(len(batch_shape))) + (
    Var("epqo" if side == "m" else "epko", I),
  )
  extent = tuple(Var(f"ep{side}be{bi}", I) for bi in range(len(batch_shape))) + (
    Var("epqe" if side == "m" else "epke", I),
  )
  b_vars = origin[:-1]
  t_origin = origin[-1]
  t_extent = extent[-1]

  # Compute minimal topological subset of eph_nodes needed by `consumers`
  needed: set[int] = set()
  for c in consumers:
    needed.update(c.read_eph_uids)
  # Propagate backwards through eph_nodes
  all_eph_uids = {nd.buf.uid for nd in eph_nodes}
  for nd in reversed(eph_nodes):
    if nd.buf.uid in needed:
      for ld in _all_eph_loads_in([*nd.pre_stmts, Assign(Var("_", nd.elt), nd.val_expr)], all_eph_uids):
        needed.add(ld.buf.uid)
  active_nodes = [nd for nd in eph_nodes if nd.buf.uid in needed]

  tile_body: list[Stmt] = []
  tile_scope = Scope("loop")

  # Per-tile register accumulators for any scalar_reduce consumers
  sc_accs: dict[int, Var] = {}
  for c in consumers:
    if c.kind == "scalar_reduce" and c.scalar_result is not None:
      acc_v = Var("ep_sc_acc", c.elt)
      sc_accs[c.scalar_result.uid] = acc_v
      tile_body.append(Assign(acc_v, Const(0.0, c.elt)))

  outer_off = Var("ep_off", I)
  outer_coord = Var("ep_i" if side == "m" else "ep_j", I)
  inner_coord = Var("ep_j" if side == "m" else "ep_i", I)
  i_coord = outer_coord if side == "m" else inner_coord
  j_coord = inner_coord if side == "m" else outer_coord

  inner_body: list[Stmt] = []
  inner_scope = Scope("loop")

  # 1. Evaluate all needed ephemeral nodes at (*b_vars, i_coord, j_coord) into register Vars
  eph_val_map: dict[int, Expr] = {}
  for ni, nd in enumerate(active_nodes):
    subst = {ov.uid: nv for ov, nv in zip(nd.index, (*b_vars, i_coord, j_coord))}
    cl = Cloner(subst)
    for st_ in nd.pre_stmts:
      cloned = cl.stmt(st_)
      if eph_val_map:
        cloned = _replace_eph_loads_stmt(cloned, eph_val_map)
      if isinstance(cloned, IndexReduce):
        cloned = replace(cloned, parallel=False)
      inner_body.append(cloned)
    ve = cl.expr(nd.val_expr)
    if eph_val_map:
      ve = _replace_eph_loads_expr(ve, eph_val_map)
    ev = Var(f"ep_v{ni}", nd.elt)
    inner_body.append(Assign(ev, ve))
    eph_val_map[nd.buf.uid] = ev

  # 2. Emit each consumer's accumulation at (*b_vars, i_coord, j_coord)
  for c in consumers:
    base_subst: dict[int, Expr] = {ov.uid: nv for ov, nv in zip(c.b_vars, b_vars)}
    base_subst[c.i_var.uid] = i_coord
    base_subst[c.j_var.uid] = j_coord

    if not c.c_vars:
      cl = Cloner(base_subst)
      for st_ in c.pre_stmts:
        cloned = _replace_eph_loads_stmt(cl.stmt(st_), eph_val_map)
        inner_body.append(cloned)
      ve = _replace_eph_loads_expr(cl.expr(c.val_expr), eph_val_map)
      if c.kind == "scalar_reduce" and c.scalar_result is not None:
        acc_v = sc_accs[c.scalar_result.uid]
        inner_body.append(Assign(acc_v, ops.prim("add", (acc_v, ve), c.elt)))
      elif c.kind == "mn_map":
        assert c.out_buf is not None and c.store_idx is not None
        sidx = cl.expr(c.store_idx)
        inner_body.append(Store(c.out_buf, sidx, ve))
      else:
        assert c.out_buf is not None and c.store_idx is not None
        sidx = cl.expr(c.store_idx)
        if c.atomic:
          inner_body.append(Store(c.out_buf, sidx, ve, atomic="add"))
        else:
          inner_body.append(Store(c.out_buf, sidx, ops.prim("add", (Load(c.out_buf, sidx), ve), c.elt)))
    else:
      # Nested ForRange loops over extra channel axes c_vars (typically 1 axis: K or D)
      new_cv = tuple(Var(f"ep_c{ci}", I) for ci in range(len(c.c_vars)))
      c_subst = dict(base_subst)
      for ov, nv in zip(c.c_vars, new_cv):
        c_subst[ov.uid] = nv
      cl = Cloner(c_subst)
      leaf_body: list[Stmt] = []
      for st_ in c.pre_stmts:
        leaf_body.append(_replace_eph_loads_stmt(cl.stmt(st_), eph_val_map))
      ve = _replace_eph_loads_expr(cl.expr(c.val_expr), eph_val_map)
      assert c.out_buf is not None and c.store_idx is not None
      sidx = cl.expr(c.store_idx)
      if c.atomic:
        leaf_body.append(Store(c.out_buf, sidx, ve, atomic="add"))
      else:
        leaf_body.append(Store(c.out_buf, sidx, ops.prim("add", (Load(c.out_buf, sidx), ve), c.elt)))
      wrapped = leaf_body
      for ci_rev, (cv, cd) in enumerate(reversed(list(zip(new_cv, c.c_shape)))):
        csc = Scope("loop")
        wrapped.append(ReleaseScope(csc))
        wrapped = [ForRange(cv, ZERO, cd, ONE, wrapped, csc, simd=(ci_rev == 0 and not c.atomic))]
      inner_body.extend(wrapped)

  inner_body.append(ReleaseScope(inner_scope))
  outer_loop_scope = Scope("loop")
  outer_loop_body: list[Stmt] = [
    Assign(outer_coord, iadd(t_origin, outer_off)),
    ForRange(inner_coord, ZERO, inner_dim, ONE, inner_body, inner_scope, simd=False),
    ReleaseScope(outer_loop_scope),
  ]
  tile_body.append(ForRange(outer_off, ZERO, t_extent, ONE, outer_loop_body, outer_loop_scope, simd=False))

  # Flush tile-local scalar_reduce accumulators once per tile with atomic="add"
  for c in consumers:
    if c.kind == "scalar_reduce" and c.scalar_result is not None:
      sc_buf = scalar_bufs[c.scalar_result.uid]
      tile_body.append(Store(sc_buf, ZERO, sc_accs[c.scalar_result.uid], atomic="add"))

  tile_body.append(ReleaseScope(tile_scope))
  return IndexTile(
    shape=outer_shape,
    tile_shape=tile_shape,
    origin=origin,
    extent=extent,
    stages=[],
    body=tile_body,
    scope=tile_scope,
    level="shared",
    parallel=True,
    loc=loc,
    monoidal_tile=None,
  )


def fuse_ephemeral_pairwise_bwd(
  block: list[Stmt],
  facts: IndexFacts,
  binfo: BufferInfo,
  gone: set[int],
  owner: Scope,
  *,
  cpu_blas: bool = False,
) -> tuple[list[Stmt], bool]:
  """Fuse general ephemeral ``(*B, M, N)`` backward DAGs (softcap/ALiBi/RBF/L1/sigmoid
  attention, pairwise LSE, z-loss / label-smoothed CCE, MLP hidden backward) into 1 or 2
  race-free parallel ``IndexTile(level='shared', parallel=True)`` passes with zero
  ``O(M*N)`` scratch allocations."""
  out: list[Stmt] = []
  n = len(block)
  k = 0
  changed = False
  walk_facts = facts.fork()
  zero_out_uids: set[int] = set()

  while k < n:
    s = block[k]
    node0 = _match_ephemeral_map(s, None, walk_facts, binfo, set())
    if node0 is not None:
      full_shape = node0.stmt.shape
      batch_shape = full_shape[:-2]
      m_dim, n_dim = full_shape[-2], full_shape[-1]

      eph_nodes: list[_EphNode] = [node0]
      # Speculative independent (*B, M, N) nodes (e.g. mat_red = Q@K^T for softcap dtanh)
      # kept alongside hoist until we confirm whether they are consumed exclusively here.
      cand_nodes: dict[int, tuple[_EphNode, int]] = {}  # buf.uid -> (node, hoist_idx)
      dead_uids: set[int] = {node0.buf.uid}
      consumers: list[_EphConsumer] = []
      hoist: list[Stmt] = []
      chain: list[Stmt] = [s]
      wf = walk_facts.fork()
      wf.record_stmt(s)

      end_idx = k
      idx = k + 1
      failed = False

      while idx < n and idx - k <= 64:
        cur_reads = _buf_read_counts(chain, dead_uids)
        if consumers and all(binfo.readers.get(u, 0) == cur_reads[u] for u in dead_uids):
          break
        st = block[idx]
        cons_out_uids = {c.out_buf.uid for c in consumers if c.out_buf is not None}
        cons_sc_uids = {c.scalar_result.uid for c in consumers if c.scalar_result is not None}
        if isinstance(st, (Alloc, Release, Assign, Check, ir.Comment)):
          if isinstance(st, (Assign, Check)) and (
            _stmt_reads_any_buf(st, dead_uids) or (cons_out_uids and _stmt_reads_any_buf(st, cons_out_uids))
          ):
            failed = True
            break
          if isinstance(st, Release) and st.var.uid in cons_out_uids:
            failed = True
            break
          wf.record_stmt(st)
          hoist.append(st)
          end_idx = idx
          idx += 1
          continue

        known_eph_uids = dead_uids | set(cand_nodes)
        reads_dead = _stmt_reads_any_buf(st, dead_uids)
        reads_cand = _stmt_reads_any_buf(st, set(cand_nodes))
        touches_cons_out = (
          bool(cons_out_uids) and (_stmt_reads_any_buf(st, cons_out_uids) or _stmt_writes_any_buf(st, cons_out_uids))
        ) or (
          bool(cons_sc_uids)
          and any(
            isinstance(n, Var) and n.uid in cons_sc_uids
            for sub in ir.walk_stmts([st])
            for ex in ir.stmt_exprs(sub)
            for n in ir.walk_expr(ex)
          )
        )

        if touches_cons_out:
          # Statement reads or writes an output produced by an earlier matched
          # consumer (e.g. a row-reduction consumer read by a subsequent (*B, M, N)
          # map): neither hoisting above the tile nor fusing into the same inner
          # loop preserves the dependency on the completed consumer output.
          failed = True
          break

        if not reads_dead and not reads_cand and not _stmt_writes_any_buf(st, known_eph_uids):
          # Check if this independent stmt is itself a (*B, M, N) candidate ephemeral map (e.g. mat_red)
          cand = _match_ephemeral_map(st, full_shape, wf, binfo, set())
          if cand is not None:
            cand_nodes[cand.buf.uid] = (cand, len(hoist))
          wf.record_stmt(st)
          hoist.append(st)
          end_idx = idx
          idx += 1
          continue

        # 1. Another ephemeral (*B, M, N) map in the same DAG (e.g. dS reading P_remat)
        next_eph = _match_ephemeral_map(st, full_shape, wf, binfo, known_eph_uids)
        if next_eph is not None:
          # Promote any cand_nodes read by next_eph into eph_nodes/dead_uids
          for ld in _all_eph_loads_in(
            [*next_eph.pre_stmts, Assign(Var("_", next_eph.elt), next_eph.val_expr)], set(cand_nodes)
          ):
            if ld.buf.uid in cand_nodes:
              c_nd, h_pos = cand_nodes.pop(ld.buf.uid)
              hoist[h_pos] = ir.Comment("promoted_eph")
              eph_nodes.append(c_nd)
              dead_uids.add(c_nd.buf.uid)
              chain.append(c_nd.stmt)
          eph_nodes.append(next_eph)
          dead_uids.add(next_eph.buf.uid)
          chain.append(st)
          wf.record_stmt(st)
          end_idx = idx
          idx += 1
          continue

        # 2. A consumer (IndexMap / IndexScatter / IndexReduce) reading ephemeral buffer(s)
        cons = _match_eph_consumer(st, batch_shape, m_dim, n_dim, known_eph_uids, wf)
        if cons is not None:
          # Promote any cand_nodes read by this consumer!
          for cu in list(cons.read_eph_uids):
            if cu in cand_nodes:
              c_nd, h_pos = cand_nodes.pop(cu)
              hoist[h_pos] = ir.Comment("promoted_eph")
              eph_nodes.append(c_nd)
              dead_uids.add(c_nd.buf.uid)
              chain.append(c_nd.stmt)
          consumers.append(cons)
          chain.append(st)
          wf.record_stmt(st)
          end_idx = idx
          idx += 1
          continue

        # Unrecognized reader of dead_uids -> cannot safely fuse this chain
        if reads_dead:
          failed = True
          break
        # Unrecognized reader of a speculative cand_node -> drop that cand_node (leave it in hoist)
        for cu in list(cand_nodes):
          if _stmt_reads_any_buf(st, {cu}):
            cand_nodes.pop(cu, None)
        wf.record_stmt(st)
        hoist.append(st)
        end_idx = idx
        idx += 1

      # Only trigger on backward/rematerialized ephemeral (*B, M, N) DAGs with at least one
      # reduction consumer (m_map / n_map) — never hijack forward matmul+epilogue or forward einsum!
      has_inner_red = any(isinstance(t, IndexReduce) for nd in eph_nodes for t in nd.pre_stmts)
      has_red_cons = any(c.kind in ("m_map", "n_map", "m_map_atomic", "n_map_atomic") for c in consumers)
      has_m_red = any(c.kind in ("m_map", "m_map_atomic") for c in consumers)
      has_n_red = any(c.kind in ("n_map", "n_map_atomic") for c in consumers)
      is_bwd_dag = (has_m_red and has_n_red) or any(
        any(tok in nd.buf.name for tok in ("_remat", "dS_", "dLogits_", "g_")) for nd in eph_nodes
      )
      _KERNEL_OPS = ("exp", "tanh", "log", "div", "abs", "sqrt", "pow", "sin", "cos")
      has_kernel_op = (
        len(full_shape) >= 3
        or any(
          isinstance(ex, Prim) and ex.op in _KERNEL_OPS
          for nd in eph_nodes
          for root_e in (nd.val_expr, *(e for st_ in nd.pre_stmts for e in ir.stmt_exprs(st_)))
          for ex in ir.walk_expr(root_e)
        )
        or any(
          isinstance(ex, Prim) and ex.op in (*_KERNEL_OPS, "sub")
          for c in consumers
          for root_e in (c.val_expr, *(e for st_ in c.pre_stmts for e in ir.stmt_exprs(st_)))
          for ex in ir.walk_expr(root_e)
        )
      )
      # If any node already reads a materialized external float (*B, M, N) tensor
      # (e.g. MLP hidden activation `fc1[i, j]` in `d_fc1 = (dY @ W2^T) * dtanh(fc1)`),
      # O(M*N) memory is already paid — do NOT hijack BLAS/TensorCore GEMMs!
      reads_ext_mn_float = False
      if len(full_shape) == 2:
        for nd in eph_nodes:
          i_uid = nd.index[-2].uid
          j_uid = nd.index[-1].uid
          local_deps: dict[int, set[int]] = {i_uid: {i_uid}, j_uid: {j_uid}}
          for st_ in nd.pre_stmts:
            if isinstance(st_, Assign):
              deps: set[int] = set()
              for ex in ir.walk_expr(st_.value):
                if isinstance(ex, Var) and ex.uid in local_deps:
                  deps.update(local_deps[ex.uid])
              if deps:
                local_deps[st_.var.uid] = deps
          for root_e in (nd.val_expr, *(e for st_ in nd.pre_stmts for e in ir.stmt_exprs(st_))):
            for ex in ir.walk_expr(root_e):
              if isinstance(ex, Load) and ex.buf.uid not in dead_uids and ex.buf.type.elt.kind == "f":
                ld_deps: set[int] = set()
                for nx in ir.walk_expr(ex.index):
                  if isinstance(nx, Var) and nx.uid in local_deps:
                    ld_deps.update(local_deps[nx.uid])
                if i_uid in ld_deps and j_uid in ld_deps:
                  reads_ext_mn_float = True
                  break
            if reads_ext_mn_float:
              break
          if reads_ext_mn_float:
            break
      if (
        not failed
        and consumers
        and has_inner_red
        and has_red_cons
        and is_bwd_dag
        and not reads_ext_mn_float
        and (not cpu_blas or has_kernel_op)
      ):
        in_chain = _buf_read_counts(chain, dead_uids)
        if all(binfo.readers.get(u, 0) == in_chain[u] for u in dead_uids):
          # Partition consumers into M-side pass and N-side pass
          m_cons = [c for c in consumers if c.kind in ("m_map", "m_map_atomic", "mn_map", "m_scatter")]
          n_cons = [c for c in consumers if c.kind in ("n_map", "n_map_atomic", "n_scatter")]
          sc_cons = [c for c in consumers if c.kind == "scalar_reduce"]
          if sc_cons:
            if m_cons or not n_cons:
              m_cons.extend(sc_cons)
            else:
              n_cons.extend(sc_cons)

          # Partition hoist statements into those independent of scalar_reduce
          # outputs (emitted before the tile) and those depending on them
          # (emitted after the scalar_reduce results are materialized). If any
          # fused node or consumer depends on a deferred scalar_reduce output,
          # skip fusing this chain.
          sc_dep_uids: set[int] = {c.scalar_result.uid for c in sc_cons if c.scalar_result is not None}
          pre_hoist: list[Stmt] = []
          post_hoist: list[Stmt] = []
          if sc_dep_uids:
            for h_st in hoist:
              used_h = {ex.uid for e in ir.stmt_exprs(h_st) for ex in ir.walk_expr(e) if isinstance(ex, Var)}
              if used_h & sc_dep_uids:
                post_hoist.append(h_st)
                if isinstance(h_st, Assign):
                  sc_dep_uids.add(h_st.var.uid)
                elif isinstance(h_st, Alloc):
                  sc_dep_uids.add(h_st.var.uid)
              else:
                pre_hoist.append(h_st)
          else:
            pre_hoist = list(hoist)

          tile_uses_sc = False
          if sc_dep_uids:
            for nd in eph_nodes:
              if any(
                isinstance(ex, Var) and ex.uid in sc_dep_uids
                for root_e in (nd.val_expr, *(e for st_ in nd.pre_stmts for e in ir.stmt_exprs(st_)))
                for ex in ir.walk_expr(root_e)
              ):
                tile_uses_sc = True
                break
            if not tile_uses_sc:
              for c in consumers:
                if any(
                  isinstance(ex, Var) and ex.uid in sc_dep_uids
                  for root_e in (c.val_expr, *(e for st_ in c.pre_stmts for e in ir.stmt_exprs(st_)))
                  for ex in ir.walk_expr(root_e)
                ):
                  tile_uses_sc = True
                  break
          if tile_uses_sc:
            walk_facts.record_stmt(s)
            out.append(s)
            k += 1
            continue

          # Mark output Allocs of accumulating IndexMap consumers as zero=True
          out_buf_uids = {
            c.out_buf.uid
            for c in consumers
            if c.out_buf is not None
            and c.prev_buf is None
            and c.kind in ("m_map", "n_map", "m_map_atomic", "n_map_atomic")
          }
          zero_out_uids.update(out_buf_uids)

          for h_st in pre_hoist:
            if isinstance(h_st, ir.Comment) and h_st.text == "promoted_eph":
              continue
            if isinstance(h_st, Alloc) and h_st.var.uid in dead_uids:
              continue
            if isinstance(h_st, Alloc) and h_st.var.uid in out_buf_uids and not h_st.zero:
              out.append(replace(h_st, zero=True))
            else:
              out.append(h_st)

          # Copy prev_buf -> out_buf for any consumers accumulating onto an earlier partial gradient
          for c in consumers:
            if c.out_buf is not None and c.prev_buf is not None and c.out_shape:
              cp_vars = tuple(Var(f"ep_cp{ci}", I) for ci in range(len(c.out_shape)))
              cp_idx = row_major_index(cp_vars, c.out_shape)
              cp_sc = Scope("map")
              out.append(
                IndexMap(
                  c.out_shape,
                  cp_vars,
                  [Store(c.out_buf, cp_idx, Load(c.prev_buf, cp_idx)), ReleaseScope(cp_sc)],
                  cp_sc,
                )
              )

          # Allocate 1-element zeroed buffers for any scalar_reduce consumers
          scalar_bufs: dict[int, Var] = {}
          for c in sc_cons:
            assert c.scalar_result is not None
            sb = Var("ep_sc", BufType(c.elt))
            owner.owned.append(sb)
            scalar_bufs[c.scalar_result.uid] = sb
            out.append(Alloc(sb, ONE, zero=True))

          if m_cons:
            out.append(
              _emit_eph_pass_tile(
                side="m",
                batch_shape=batch_shape,
                m_dim=m_dim,
                n_dim=n_dim,
                eph_nodes=eph_nodes,
                consumers=m_cons,
                scalar_bufs=scalar_bufs,
                loc=node0.stmt.loc,
              )
            )
          if n_cons:
            out.append(
              _emit_eph_pass_tile(
                side="n",
                batch_shape=batch_shape,
                m_dim=m_dim,
                n_dim=n_dim,
                eph_nodes=eph_nodes,
                consumers=n_cons,
                scalar_bufs=scalar_bufs,
                loc=node0.stmt.loc,
              )
            )

          for c in sc_cons:
            assert c.scalar_result is not None
            sb = scalar_bufs[c.scalar_result.uid]
            out.append(Assign(c.scalar_result, Load(sb, ZERO)))
            out.append(Release(sb))

          for h_st in post_hoist:
            if isinstance(h_st, ir.Comment) and h_st.text == "promoted_eph":
              continue
            if isinstance(h_st, Alloc) and h_st.var.uid in dead_uids:
              continue
            out.append(h_st)

          gone.update(dead_uids)
          walk_facts = wf
          k = end_idx + 1
          changed = True
          continue

    if isinstance(s, ir.If):
      new_then, ch_t = fuse_ephemeral_pairwise_bwd(s.then, walk_facts.fork(), binfo, gone, owner, cpu_blas=cpu_blas)
      new_else, ch_e = fuse_ephemeral_pairwise_bwd(s.orelse, walk_facts.fork(), binfo, gone, owner, cpu_blas=cpu_blas)
      if ch_t or ch_e:
        s = ir.If(s.cond, new_then, new_else)
        changed = True
    elif isinstance(s, ForRange):
      new_body, ch_b = fuse_ephemeral_pairwise_bwd(s.body, walk_facts.fork(), binfo, gone, owner, cpu_blas=cpu_blas)
      if ch_b:
        s = replace(s, body=new_body)
        changed = True
    elif isinstance(s, ir.While):
      new_body, ch_b = fuse_ephemeral_pairwise_bwd(s.body, walk_facts.fork(), binfo, gone, owner, cpu_blas=cpu_blas)
      if ch_b:
        s = replace(s, body=new_body)
        changed = True

    walk_facts.record_stmt(s)
    out.append(s)
    k += 1

  if changed and zero_out_uids:
    out = _zero_allocs_in(out, zero_out_uids)
  return out, changed


def _decompose_row_major_index(idx: Expr, shape: tuple[Expr, ...], facts: IndexFacts) -> tuple[Expr, ...] | None:
  """Decompose a flat index expression into coordinates ``(c_0, ..., c_{r-1})`` for row-major ``shape``."""
  r = len(shape)
  if r == 0:
    return None
  if r == 1:
    return (idx,)

  # 1. Try Horner form: (((c0 * D1 + c1) * D2 + c2) * ... + c_{r-1})
  def _peel_horner(e: Expr, k: int) -> list[Expr] | None:
    if k == 0:
      return [e]
    if isinstance(e, Prim) and e.op == "add":
      for lhs, rhs in ((e.args[0], e.args[1]), (e.args[1], e.args[0])):
        if isinstance(lhs, Prim) and lhs.op == "mul":
          for ma, mb in ((lhs.args[0], lhs.args[1]), (lhs.args[1], lhs.args[0])):
            if facts.same_expr(mb, shape[k]):
              rest = _peel_horner(ma, k - 1)
              if rest is not None:
                return [*rest, rhs]
    return None

  horner = _peel_horner(idx, r - 1)
  if horner is not None:
    return tuple(horner)

  # 2. Try expanded additive form: sum_k (c_k * prod(shape[k+1:])) + c_{r-1}
  terms: list[Expr] = []

  def _flat_add(e: Expr) -> None:
    if isinstance(e, Prim) and e.op == "add":
      _flat_add(e.args[0])
      _flat_add(e.args[1])
    else:
      terms.append(e)

  _flat_add(idx)
  if len(terms) != r:
    return None

  # Compute expected strides for axes 0..r-2
  strides: list[Expr] = []
  acc: Expr = shape[-1]
  strides.append(acc)
  for k in range(r - 2, 0, -1):
    acc = imul(shape[k], acc)
    strides.append(acc)
  strides.reverse()  # strides[k] = prod(shape[k+1:]) for k in 0..r-2

  used = [False] * len(terms)
  coords: list[Expr | None] = [None] * r
  for k in range(r - 1):
    st_k = strides[k]
    found = False
    for ti, t in enumerate(terms):
      if used[ti]:
        continue
      if isinstance(t, Prim) and t.op == "mul":
        for ca, cb in ((t.args[0], t.args[1]), (t.args[1], t.args[0])):
          if facts.same_expr(cb, st_k):
            coords[k] = ca
            used[ti] = True
            found = True
            break
      if found:
        break
    if not found:
      return None
  rem = [terms[ti] for ti in range(len(terms)) if not used[ti]]
  if len(rem) != 1:
    return None
  coords[-1] = rem[0]
  return tuple(c for c in coords if c is not None)


def _rewrite_loads_in_expr(
  e: Expr,
  old_buf: Var,
  new_buf: Var,
  src_shape: tuple[Expr, ...],
  map_coords,
  facts: IndexFacts,
  failed: list[bool],
) -> Expr:
  if isinstance(e, Load):
    new_idx = _rewrite_loads_in_expr(e.index, old_buf, new_buf, src_shape, map_coords, facts, failed)
    if e.buf.uid == old_buf.uid:
      coords = _decompose_row_major_index(new_idx, src_shape, facts)
      if coords is None:
        failed[0] = True
        return e
      mapped = map_coords(coords)
      if mapped is None:
        failed[0] = True
        return e
      return Load(new_buf, mapped)
    return Load(e.buf, new_idx) if new_idx is not e.index else e
  if isinstance(e, Prim):
    args = tuple(_rewrite_loads_in_expr(a, old_buf, new_buf, src_shape, map_coords, facts, failed) for a in e.args)
    return Prim(e.op, args, e.type)
  if isinstance(e, Cast):
    return Cast(_rewrite_loads_in_expr(e.arg, old_buf, new_buf, src_shape, map_coords, facts, failed), e.type)
  return e


def _rewrite_loads_in_stmts(
  stmts: list[Stmt],
  old_buf: Var,
  new_buf: Var,
  src_shape: tuple[Expr, ...],
  map_coords,
  facts: IndexFacts,
  failed: list[bool],
) -> list[Stmt]:
  out: list[Stmt] = []
  for s in stmts:
    if isinstance(s, Assign):
      out.append(Assign(s.var, _rewrite_loads_in_expr(s.value, old_buf, new_buf, src_shape, map_coords, facts, failed)))
    elif isinstance(s, Store):
      if s.buf.uid == old_buf.uid:
        failed[0] = True
        out.append(s)
      else:
        out.append(
          replace(
            s,
            index=_rewrite_loads_in_expr(s.index, old_buf, new_buf, src_shape, map_coords, facts, failed),
            value=_rewrite_loads_in_expr(s.value, old_buf, new_buf, src_shape, map_coords, facts, failed),
          )
        )
    elif isinstance(s, ForRange):
      out.append(
        replace(
          s,
          body=_rewrite_loads_in_stmts(s.body, old_buf, new_buf, src_shape, map_coords, facts, failed),
        )
      )
    elif isinstance(s, ir.If):
      out.append(
        replace(
          s,
          cond=_rewrite_loads_in_expr(s.cond, old_buf, new_buf, src_shape, map_coords, facts, failed),
          then=_rewrite_loads_in_stmts(s.then, old_buf, new_buf, src_shape, map_coords, facts, failed),
          orelse=_rewrite_loads_in_stmts(s.orelse, old_buf, new_buf, src_shape, map_coords, facts, failed),
        )
      )
    elif isinstance(s, IndexMap):
      out.append(
        replace(
          s,
          body=_rewrite_loads_in_stmts(s.body, old_buf, new_buf, src_shape, map_coords, facts, failed),
        )
      )
    elif isinstance(s, IndexReduce):
      new_folds = [
        replace(
          f,
          value=_rewrite_loads_in_expr(f.value, old_buf, new_buf, src_shape, map_coords, facts, failed),
          carries=[
            replace(c, value=_rewrite_loads_in_expr(c.value, old_buf, new_buf, src_shape, map_coords, facts, failed))
            for c in f.carries
          ],
        )
        for f in s.folds
      ]
      out.append(
        replace(
          s,
          body=_rewrite_loads_in_stmts(s.body, old_buf, new_buf, src_shape, map_coords, facts, failed),
          folds=new_folds,
        )
      )
    elif isinstance(s, IndexTile):
      new_body = _rewrite_loads_in_stmts(s.body, old_buf, new_buf, src_shape, map_coords, facts, failed)
      new_stages = [
        replace(
          st,
          body=_rewrite_loads_in_stmts(st.body, old_buf, new_buf, src_shape, map_coords, facts, failed),
          value=_rewrite_loads_in_expr(st.value, old_buf, new_buf, src_shape, map_coords, facts, failed),
        )
        for st in s.stages
      ]
      new_mt = s.monoidal_tile
      if new_mt is not None:
        mt_stages = {
          k: replace(
            st,
            body=_rewrite_loads_in_stmts(st.body, old_buf, new_buf, src_shape, map_coords, facts, failed),
            value=_rewrite_loads_in_expr(st.value, old_buf, new_buf, src_shape, map_coords, facts, failed),
          )
          for k, st in new_mt.stages.items()
        }
        new_aux = dict(new_mt.aux_exprs)
        for pfx in ("q", "k", "v", "do"):
          abuf = new_aux.get(f"_{pfx}_buf")
          if isinstance(abuf, Var) and abuf.uid == old_buf.uid and pfx in mt_stages:
            from .monoid_tile import _extract_dense_batched_blas

            is_fwd_kv = new_mt.kind == "flash_monoid" and pfx in ("q", "k", "v")
            desc = _extract_dense_batched_blas(
              mt_stages[pfx],
              new_mt.batch_index,
              facts,
              transpose_semantic=(new_mt.kind == "flash_monoid" and pfx == "k"),
            )
            if desc is None:
              failed[0] = True
            else:
              dbuf, doff, dbs, dld, dt = desc
              new_aux[f"_{pfx}_buf"] = dbuf
              new_aux[f"_{pfx}_off"] = doff
              new_aux[f"_{pfx}_ld"] = dld
              if f"_{pfx}_t" in new_aux:
                new_aux[f"_{pfx}_t"] = Const(dt, I)
              if is_fwd_kv and f"_{pfx}_ta" in new_aux:
                new_aux[f"_{pfx}_ta"] = Const(dt, I)
              if is_fwd_kv and f"_{pfx}_tb" in new_aux:
                new_aux[f"_{pfx}_tb"] = Const(dt, I)
              for bi, bs in enumerate(dbs):
                new_aux[f"_{pfx}_bs_{bi}"] = bs
        if any(isinstance(x, Var) and x.uid == old_buf.uid for e in new_aux.values() for x in ir.walk_expr(e)):
          failed[0] = True
        new_mt = replace(new_mt, stages=mt_stages, aux_exprs=new_aux)
      out.append(replace(s, body=new_body, stages=new_stages, monoidal_tile=new_mt))
    else:
      if _stmt_reads_any_buf(s, {old_buf.uid}) or any(
        isinstance(x, Var) and x.uid == old_buf.uid for e in ir.stmt_exprs(s) for x in ir.walk_expr(e)
      ):
        failed[0] = True
      out.append(s)
  return out


def _match_mixed_radix_o_transpose(
  s: IndexMap,
  o_buf: Var,
  src_shape: tuple[Expr, ...],
  facts: IndexFacts,
) -> tuple[Var, tuple[Expr, ...]] | None:
  """Match a pure flat-to-permuted copy ``dst[flat] = o_buf[row_major(perm(digits(flat)), src_shape)]``.

  Returns ``(dst_buf, dst_strides_for_src_shape)`` when ``dst_strides[-1] == 1`` (unit inner stride).
  """
  if s.scope.owned:
    return None
  stmts = [st for st in s.body if not isinstance(st, (ir.Comment, ReleaseScope))]
  if not stmts or any(not isinstance(st, (Assign, Store)) for st in stmts):
    return None
  stores = [st for st in stmts if isinstance(st, Store)]
  if len(stores) != 1 or stores[0] is not stmts[-1]:
    return None
  st_out = stores[0]
  if st_out.atomic is not None or not isinstance(st_out.value, Load) or st_out.value.buf.uid != o_buf.uid:
    return None
  dst_buf = st_out.buf
  if dst_buf.uid == o_buf.uid or dst_buf.type.elt is not o_buf.type.elt:
    return None
  dst_idx = row_major_index(s.index, s.shape)
  if not facts.same_expr(st_out.index, dst_idx):
    return None

  assigns: dict[int, Expr] = {}
  flat_equivs: set[int] = set()
  div_info: dict[int, tuple[int, Expr]] = {}
  rem_info: dict[int, tuple[int, Expr]] = {}

  def _is_flat_equiv(e: Expr) -> bool:
    if isinstance(e, Var) and e.uid in flat_equivs:
      return True
    return facts.same_expr(e, dst_idx)

  for st in stmts[:-1]:
    assert isinstance(st, Assign)
    assigns[st.var.uid] = st.value
    v = st.value
    if _is_flat_equiv(v):
      flat_equivs.add(st.var.uid)
      continue
    if isinstance(v, Prim) and v.op == "floordiv" and isinstance(v.args[0], Var):
      div_info[st.var.uid] = (v.args[0].uid, v.args[1])
      continue
    if isinstance(v, Prim) and v.op == "mod" and isinstance(v.args[0], Var):
      rem_info[st.var.uid] = (v.args[0].uid, v.args[1])
      continue
    if isinstance(v, Prim) and v.op == "sub" and isinstance(v.args[0], Var):
      if isinstance(v.args[1], Prim) and v.args[1].op == "mul":
        p_uid = v.args[0].uid
        for ca, cb in ((v.args[1].args[0], v.args[1].args[1]), (v.args[1].args[1], v.args[1].args[0])):
          if isinstance(ca, Var) and div_info.get(ca.uid) is not None:
            dp_uid, d_div = div_info[ca.uid]
            if dp_uid == p_uid and facts.same_expr(cb, d_div):
              rem_info[st.var.uid] = (p_uid, d_div)
              break
      continue
    terms: list[Expr] = []

    def _collect_add(e: Expr) -> None:
      if isinstance(e, Prim) and e.op == "add":
        _collect_add(e.args[0])
        _collect_add(e.args[1])
      else:
        terms.append(e)

    _collect_add(v)
    if len(terms) >= 2:
      weighted: list[tuple[int, Expr]] = []
      ok_w = True
      for t in terms:
        if isinstance(t, Var):
          weighted.append((t.uid, ONE))
        elif isinstance(t, Prim) and t.op == "mul" and isinstance(t.args[0], Var):
          weighted.append((t.args[0].uid, t.args[1]))
        elif isinstance(t, Prim) and t.op == "mul" and isinstance(t.args[1], Var):
          weighted.append((t.args[1].uid, t.args[0]))
        else:
          ok_w = False
          break
      if ok_w:
        changed_w = True
        while changed_w and len(weighted) > 1:
          changed_w = False
          for i_r, (r_uid, r_w) in enumerate(weighted):
            ri = rem_info.get(r_uid)
            if ri is None:
              continue
            par_uid, div_e = ri
            want_q_w = div_e if (isinstance(r_w, Const) and r_w.value == 1) else imul(r_w, div_e)
            for i_q, (q_uid, q_w) in enumerate(weighted):
              if i_q == i_r:
                continue
              qi = div_info.get(q_uid)
              if (
                qi is not None and qi[0] == par_uid and facts.same_expr(qi[1], div_e) and facts.same_expr(q_w, want_q_w)
              ):
                new_w = [w for idx_w, w in enumerate(weighted) if idx_w not in (i_r, i_q)]
                new_w.append((par_uid, r_w))
                weighted = new_w
                changed_w = True
                break
            if changed_w:
              break
        if len(weighted) == 1 and weighted[0][0] in flat_equivs and facts.same_expr(weighted[0][1], ONE):
          flat_equivs.add(st.var.uid)

  src_coords = _decompose_row_major_index(st_out.value.index, src_shape, facts)
  if src_coords is None or any(not isinstance(c, Var) for c in src_coords):
    return None
  src_uids = [c.uid for c in src_coords if isinstance(c, Var)]
  if len(set(src_uids)) != len(src_shape):
    return None

  by_parent_div: dict[int, list[tuple[int, Expr]]] = {}
  by_parent_rem: dict[int, list[tuple[int, Expr]]] = {}
  for q_u, (p_u, d_e) in div_info.items():
    by_parent_div.setdefault(p_u, []).append((q_u, d_e))
  for r_u, (p_u, d_e) in rem_info.items():
    by_parent_rem.setdefault(p_u, []).append((r_u, d_e))

  src_uid_set = set(src_uids)
  for root in flat_equivs:
    cur = root
    digit_strides: dict[int, Expr] = {}
    cur_stride: Expr = ONE
    ok_chain = True
    for step in range(len(src_shape) - 1):
      divs = by_parent_div.get(cur, [])
      rems = by_parent_rem.get(cur, [])
      matched_step = False
      for q_u, d_e in divs:
        for r_u, rd_e in rems:
          if facts.same_expr(d_e, rd_e) and r_u in src_uid_set and r_u not in digit_strides:
            digit_strides[r_u] = cur_stride
            cur_stride = d_e if step == 0 else imul(cur_stride, d_e)
            cur = q_u
            matched_step = True
            break
        if matched_step:
          break
      if not matched_step:
        ok_chain = False
        break
    if ok_chain and cur in src_uid_set and cur not in digit_strides:
      digit_strides[cur] = cur_stride
      if set(digit_strides.keys()) == src_uid_set:
        dst_strides = tuple(digit_strides[u] for u in src_uids)
        if isinstance(dst_strides[-1], Const) and dst_strides[-1].value == 1:
          return dst_buf, dst_strides
  return None


def elide_flash_transpose_copies(
  block: list[Stmt],
  facts: IndexFacts,
  binfo: BufferInfo,
  gone: set[int],
  owner: Scope,
) -> tuple[list[Stmt], bool]:
  """Eliminate pure layout-transpose copies feeding or fed by FlashAttention tiles."""
  cur = list(block)
  changed = False

  wf_rec = facts.fork()
  for ri, st_r in enumerate(cur):
    if isinstance(st_r, ir.If):
      nt, cht = elide_flash_transpose_copies(st_r.then, wf_rec.fork(), binfo, gone, owner)
      ne, che = elide_flash_transpose_copies(st_r.orelse, wf_rec.fork(), binfo, gone, owner)
      if cht or che:
        cur[ri] = ir.If(st_r.cond, nt, ne)
        changed = True
    elif isinstance(st_r, ForRange):
      nb, chb = elide_flash_transpose_copies(st_r.body, wf_rec.fork(), binfo, gone, owner)
      if chb:
        cur[ri] = replace(st_r, body=nb)
        changed = True
    elif isinstance(st_r, ir.While):
      nb, chb = elide_flash_transpose_copies(st_r.body, wf_rec.fork(), binfo, gone, owner)
      if chb:
        cur[ri] = replace(st_r, body=nb)
        changed = True
    wf_rec.record_stmt(cur[ri])

  # --- Pass 1: Direct strided O output on flash_monoid ---
  wf = facts.fork()
  k = 0
  while k < len(cur):
    s = cur[k]
    wf.record_stmt(s)
    if (
      isinstance(s, IndexTile)
      and s.monoidal_tile is not None
      and s.monoidal_tile.kind == "flash_monoid"
      and "o" in s.monoidal_tile.out_bufs
      and "o_out_rs" not in s.monoidal_tile.aux_exprs
      and s.monoidal_tile.d_dim is not None
    ):
      plan = s.monoidal_tile
      o_buf = plan.out_bufs["o"]
      if (
        o_buf.uid in binfo.local_allocs
        and o_buf.uid not in binfo.escapes
        and not any(_stmt_writes_any_buf(other, {o_buf.uid}) for idx_o, other in enumerate(cur) if idx_o != k)
      ):
        src_shape = (*plan.batch_shape, plan.m_dim, plan.d_dim)
        wf_scan = wf.fork()
        copy_idx = -1
        matched_o: tuple[Var, tuple[Expr, ...]] | None = None
        for j in range(k + 1, min(len(cur), k + 16)):
          sj = cur[j]
          if isinstance(sj, (Assign, Check, Alloc, ir.Comment)):
            wf_scan.record_stmt(sj)
            continue
          if isinstance(sj, IndexMap):
            m_res = _match_mixed_radix_o_transpose(sj, o_buf, src_shape, wf_scan)
            if m_res is not None:
              copy_idx = j
              matched_o = m_res
          break
        if matched_o is not None and copy_idx > k:
          dst_buf, dst_strides = matched_o
          if (
            dst_buf.uid in binfo.local_allocs
            and binfo.store_counts.get(dst_buf.uid, 0) == 1
            and not _stmt_reads_any_buf(s, {dst_buf.uid})
          ):
            o_size = src_shape[0]
            for d_s in src_shape[1:]:
              o_size = imul(o_size, d_s)
            m_stmt = cur[copy_idx]
            assert isinstance(m_stmt, IndexMap)
            dst_size = m_stmt.shape[0]
            for d_s in m_stmt.shape[1:]:
              dst_size = imul(dst_size, d_s)

            def _mul_factors(e: Expr, f: IndexFacts, depth: int = 0) -> list[Expr]:
              if depth > 8:
                return [e]
              if isinstance(e, Var) and e.uid in f.values:
                return _mul_factors(f.values[e.uid], f, depth + 1)
              if isinstance(e, Prim) and e.op == "mul":
                return [*_mul_factors(e.args[0], f, depth + 1), *_mul_factors(e.args[1], f, depth + 1)]
              return [e]

            def _same_product(e0: Expr, e1: Expr, f: IndexFacts) -> bool:
              if f.same_expr(e0, e1):
                return True
              f0 = _mul_factors(e0, f)
              f1 = _mul_factors(e1, f)
              if len(f0) != len(f1):
                return False
              used_f = [False] * len(f1)
              for x0 in f0:
                matched_f = False
                for idx_f, x1 in enumerate(f1):
                  if not used_f[idx_f] and f.same_expr(x0, x1):
                    used_f[idx_f] = True
                    matched_f = True
                    break
                if not matched_f:
                  return False
              return True

            size_ok = _same_product(dst_size, o_size, wf_scan)
            if not size_ok:
              for chk_s in cur[k + 1 : copy_idx]:
                if isinstance(chk_s, Check) and isinstance(chk_s.cond, Prim) and chk_s.cond.op == "eq":
                  a0, a1 = chk_s.cond.args
                  if (_same_product(a0, dst_size, wf_scan) and _same_product(a1, o_size, wf_scan)) or (
                    _same_product(a1, dst_size, wf_scan) and _same_product(a0, o_size, wf_scan)
                  ):
                    size_ok = True
                    break

            def _stmt_uses_buf(st_u: Stmt, buid: int) -> bool:
              if _stmt_reads_any_buf(st_u, {buid}):
                return True
              return any(isinstance(x, Var) and x.uid == buid for e in ir.stmt_exprs(st_u) for x in ir.walk_expr(e))

            between = cur[k + 1 : copy_idx]
            if size_ok and not any(_stmt_uses_buf(b_st, o_buf.uid) for b_st in between):

              def _map_o_coords(coords: tuple[Expr, ...], _ds=dst_strides) -> Expr:
                acc_e: Expr = coords[-1]
                for c_e, s_e in zip(coords[:-1], _ds[:-1]):
                  acc_e = iadd(imul(c_e, s_e), acc_e)
                return acc_e

              failed_rw = [False]
              tail_rw = _rewrite_loads_in_stmts(
                cur[copy_idx + 1 :], o_buf, dst_buf, src_shape, _map_o_coords, wf_scan, failed_rw
              )
              if not failed_rw[0] and not any(_stmt_uses_buf(pre_s, o_buf.uid) for pre_s in cur[:k]):
                new_aux = dict(plan.aux_exprs)
                new_aux["o_out_off"] = ZERO
                for bi, bs in enumerate(dst_strides[:-2]):
                  new_aux[f"o_out_bs_{bi}"] = bs
                new_aux["o_out_rs"] = dst_strides[-2]
                new_out_bufs = dict(plan.out_bufs)
                new_out_bufs["o"] = dst_buf
                new_plan = replace(plan, out_bufs=new_out_bufs, aux_exprs=new_aux)

                b_origins = s.origin[:-1]
                i_origin = s.origin[-1]
                new_o_base: Expr = imul(i_origin, dst_strides[-2])
                for bo, bs in zip(b_origins, dst_strides[:-2]):
                  new_o_base = iadd(imul(bo, bs), new_o_base)

                def _swap_buf_in_expr(e: Expr) -> Expr:
                  if isinstance(e, Load):
                    nb = dst_buf if e.buf.uid == o_buf.uid else e.buf
                    return Load(nb, _swap_buf_in_expr(e.index))
                  if isinstance(e, Prim):
                    return Prim(e.op, tuple(_swap_buf_in_expr(a) for a in e.args), e.type)
                  if isinstance(e, Cast):
                    return Cast(_swap_buf_in_expr(e.arg), e.type)
                  return e

                def _swap_o_in_body(bstmts: list[Stmt]) -> list[Stmt]:
                  res: list[Stmt] = []
                  for bs_i, bs_st in enumerate(bstmts):
                    if bs_i == 0 and isinstance(bs_st, Assign) and bs_st.var.name.startswith("o_base_"):
                      res.append(Assign(bs_st.var, new_o_base))
                    elif isinstance(bs_st, Store):
                      nb = dst_buf if bs_st.buf.uid == o_buf.uid else bs_st.buf
                      res.append(replace(bs_st, buf=nb, value=_swap_buf_in_expr(bs_st.value)))
                    elif isinstance(bs_st, Assign):
                      res.append(Assign(bs_st.var, _swap_buf_in_expr(bs_st.value)))
                    elif isinstance(bs_st, ForRange):
                      res.append(replace(bs_st, body=_swap_o_in_body(bs_st.body)))
                    elif isinstance(bs_st, ir.If):
                      res.append(
                        replace(
                          bs_st,
                          cond=_swap_buf_in_expr(bs_st.cond),
                          then=_swap_o_in_body(bs_st.then),
                          orelse=_swap_o_in_body(bs_st.orelse),
                        )
                      )
                    else:
                      res.append(bs_st)
                  return res

                if s.body and isinstance(s.body[0], Assign) and s.body[0].var.name.startswith("o_base_"):
                  new_tile = replace(s, body=_swap_o_in_body(s.body), monoidal_tile=new_plan)
                  cur = [*cur[:k], *between, new_tile, *tail_rw]
                  gone.add(o_buf.uid)
                  changed = True
                  k += len(between) + 1
                  wf = facts.fork()
                  for pre_s in cur[:k]:
                    wf.record_stmt(pre_s)
                  continue
    k += 1

  # --- Pass 2: Inline pure unit-inner-stride permutation IndexMaps (e.g. dO transpose) into sm_D + flash_monoid_bwd ---
  wf2 = facts.fork()
  k = 0
  while k < len(cur):
    s = cur[k]
    wf2.record_stmt(s)
    if isinstance(s, IndexMap) and len(s.shape) >= 2 and not s.scope.owned:
      stmts = [st for st in s.body if not isinstance(st, (ir.Comment, ReleaseScope))]
      if len(stmts) == 1 and isinstance(stmts[0], Store):
        st_out = stmts[0]
        if (
          st_out.atomic is None
          and isinstance(st_out.value, Load)
          and st_out.buf.uid != st_out.value.buf.uid
          and st_out.buf.type.elt is st_out.value.buf.type.elt
          and st_out.buf.uid in binfo.local_allocs
          and st_out.buf.uid not in binfo.escapes
          and binfo.store_counts.get(st_out.buf.uid, 0) == 1
        ):
          dst_b = st_out.buf
          src_b = st_out.value.buf
          dst_rm = row_major_index(s.index, s.shape)
          if wf2.same_expr(st_out.index, dst_rm):
            inner_v = s.index[-1]
            src_idx_e = st_out.value.index
            unit_inner = (
              isinstance(src_idx_e, Prim)
              and src_idx_e.op == "add"
              and (
                (isinstance(src_idx_e.args[1], Var) and src_idx_e.args[1].uid == inner_v.uid)
                or (isinstance(src_idx_e.args[0], Var) and src_idx_e.args[0].uid == inner_v.uid)
              )
            )
            if unit_inner:

              def _uses_dst(st_u: Stmt, buid: int) -> bool:
                if _stmt_reads_any_buf(st_u, {buid}):
                  return True
                return any(isinstance(x, Var) and x.uid == buid for e in ir.stmt_exprs(st_u) for x in ir.walk_expr(e))

              has_pre = any(_uses_dst(ps, dst_b.uid) for ps in cur[:k])
              reader_indices = [ri for ri in range(k + 1, len(cur)) if _uses_dst(cur[ri], dst_b.uid)]
              if not has_pre and reader_indices:
                last_r = reader_indices[-1]
                src_clobbered = any(_stmt_writes_any_buf(cur[mi], {src_b.uid}) for mi in range(k + 1, last_r + 1))
                all_ok_kind = all(isinstance(cur[ri], (IndexMap, IndexTile)) for ri in reader_indices)
                has_monoid_reader = any(
                  isinstance(cur[ri], IndexTile) and cur[ri].monoidal_tile is not None for ri in reader_indices
                )
                if not src_clobbered and all_ok_kind and has_monoid_reader:
                  idx_vars = s.index

                  def _subst_perm(coords: tuple[Expr, ...], _iv=idx_vars, _se=src_idx_e) -> Expr:
                    env = {v.uid: c for v, c in zip(_iv, coords)}

                    def _sub(e: Expr) -> Expr:
                      if isinstance(e, Var) and e.uid in env:
                        return env[e.uid]
                      if isinstance(e, Prim):
                        return Prim(e.op, tuple(_sub(a) for a in e.args), e.type)
                      if isinstance(e, Cast):
                        return Cast(_sub(e.arg), e.type)
                      return e

                    return _sub(_se)

                  failed_p = [False]
                  tail_p = _rewrite_loads_in_stmts(cur[k + 1 :], dst_b, src_b, s.shape, _subst_perm, wf2, failed_p)
                  if not failed_p[0]:
                    cur = [*cur[:k], *tail_p]
                    gone.add(dst_b.uid)
                    changed = True
                    continue
    k += 1

  return cur, changed


__all__ = ["elide_flash_transpose_copies", "fuse_cce_bwd", "fuse_ephemeral_pairwise_bwd", "fuse_flash_bwd"]
