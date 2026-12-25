"""Law 1 + Law 5: 2-Level Rescaled Semiring Monoid Tile Fusion.

Eliminates ``O(N^2)`` and ``O(N * V)`` HBM materialization by fusing tiled
contractions (dot products or pairwise distances) directly into associative
rescaled-monoid reductions over tiles:

* **FlashAttention & FlashDecoding & Pairwise Kernel Smoothing**
  (``kind="flash_monoid"``)::

      S = score_mod(contract_k(Q, K), mask)      # O(B * H * M * N)  -- eliminated!
      P = softmax(S, axis=-1)                    # O(B * H * M * N)  -- eliminated!
      O = contract_j(P, V)                       # O(B * H * M * D)

  Fused into a single ``IndexTile`` carrying the online rescaled monoid
  ``(m, l, O)`` with Law 5 affine tile-interval mask pruning (causal, sliding
  window, spatial cutoff, or boolean-mask ballot skip) and automatic Split-K
  FlashDecoding when the query grid is small relative to device SMs.

* **Cut Cross-Entropy & Pairwise LogSumExp** (``kind="monoid_lse"``)::

      S = contract_k(H, W)                       # O(M * V)  -- eliminated!
      lse = logsumexp(S, axis=-1)                # O(M)
      picked = S[arange(M), targets]             # optional O(M) target gather

  Fused into a single ``IndexTile`` carrying the online ``(m, l)`` monoid and
  target dot product without materializing the ``M x V`` score matrix.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..ndtypes import Bool, BufType, ScalarType
from ..syntax import ir, ops
from ..syntax.clone import Cloner, defined, subst_expr
from ..syntax.ir import (
  Assign,
  Check,
  Const,
  Expr,
  ForRange,
  If,
  IndexMap,
  IndexReduce,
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
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, idiv, imax, imin, imod, imul, iprod
from ..target import choose_tile_config
from . import lowering, normalize, tiling
from .ad_builders import (
  build_stage as _build_stage,
)
from .ad_builders import (
  inline_stage as _inline_stage,
)
from .ad_builders import (
  rebind_stage_batch as _rebind_stage_batch,
)
from .algebraic_properties import is_associative_fold
from .analysis import BufferInfo, IndexFacts, TileInterval, buffer_accesses, is_pure_expr, tile_predicate_guards
from .fusion import InlineBufferLoad, _is_weight_overflow_safe, count_reads_in, match_single_output_map
from .lowering import row_major_index
from .simplify import drop_buffers
from .tiling import UNROLL_I, UNROLL_J

ROWS = 16
COLUMNS = 128
# On 32 N2 cores, direct differences beat two norms plus BLAS through
# 128 features. BLAS wins at 256 and 512. The compiled microkernel
# still loses to the vectorized direct reduction at both widths.
CPU_DISTANCE_BLAS_MIN_K = 256


@dataclass
class _ScoreContraction:
  """Extracted contraction ``S[batch..., i, j] = score_mod(reduce_k f(Q[i,k], K[j,k]))``."""

  stmt_idx: int
  stmt: IndexMap
  out_buf: Var
  elt: ScalarType
  batch_shape: tuple[Expr, ...]
  batch_index: tuple[Var, ...]
  m_dim: Expr
  n_dim: Expr
  k_dim: Expr
  i_var: Var
  j_var: Var
  q_stage: TileStage
  k_stage: TileStage
  score_op: str  # "dot" | "sqdist"
  score_scale: Expr | None
  mask_cond: Expr | None
  mask_buf: Var | None
  mask_index: Expr | None
  mask_fill: Expr | None
  pre_checks: list[Check]
  bias_stage: TileStage | None = None
  ipa_xq_stage: TileStage | None = None
  ipa_xk_stage: TileStage | None = None
  ipa_c_dim: Expr | None = None
  ipa_gamma: Expr | None = None


def _expr_uses_uids(e: Expr, uids: set[int]) -> bool:
  return any(isinstance(x, Var) and x.uid in uids for x in ir.walk_expr(e))


def _resolve_local(e: Expr, locals_map: dict[int, Expr], budget: int = 16) -> Expr:
  if budget <= 0:
    return e
  if isinstance(e, Var) and e.uid in locals_map:
    return _resolve_local(locals_map[e.uid], locals_map, budget - 1)
  if isinstance(e, Prim):
    return Prim(e.op, tuple(_resolve_local(a, locals_map, budget - 1) for a in e.args), e.type)
  if isinstance(e, ir.Cast):
    return ir.Cast(_resolve_local(e.arg, locals_map, budget - 1), e.type)
  if isinstance(e, Load):
    return Load(e.buf, _resolve_local(e.index, locals_map, budget - 1))
  if isinstance(e, ir.RtCall):
    return ir.RtCall(e.name, tuple(_resolve_local(a, locals_map, budget - 1) for a in e.args), e.type, e.pure)
  return e


def _parse_scaled_var(e: Expr, target: Var, inner_uids: set[int], elt: ScalarType) -> tuple[bool, Expr | None]:
  """Match ``target``, ``target * s``, ``s * target``, ``target / s``, or ``-target``."""
  if e is target:
    return True, None
  bad_uids = inner_uids | {target.uid}
  if isinstance(e, Prim) and e.op == "mul" and len(e.args) == 2:
    if e.args[0] is target and not _expr_uses_uids(e.args[1], bad_uids):
      return True, e.args[1]
    if e.args[1] is target and not _expr_uses_uids(e.args[0], bad_uids):
      return True, e.args[0]
  if isinstance(e, Prim) and e.op == "div" and len(e.args) == 2:
    if e.args[0] is target and not _expr_uses_uids(e.args[1], bad_uids):
      return True, ops.prim("div", (Const(1.0, elt), e.args[1]), elt)
  if isinstance(e, Prim) and e.op == "neg" and len(e.args) == 1 and e.args[0] is target:
    return True, Const(-1.0, elt)
  return False, None


def _analyze_red_contraction(
  red: IndexReduce,
  i_var: Var,
  j_var: Var,
  s_index_uids: set[int],
  base_assigns: list[Assign],
) -> tuple[str, Expr, TileStage, TileStage, Var, dict[int, Assign], dict[int, int]] | None:
  """Extract ``(score_op, k_dim, q_stage, k_stage, result_var, assign_map, order_map)``
  from a 1D float add-reduction computing a dot product or squared distance."""
  if len(red.shape) != 1 or len(red.folds) != 1 or red.where is not None or red.scope.owned:
    return None
  fold = red.folds[0]
  if fold.op != "add" or fold.combine or fold.carries or fold.a.type.kind != "f":
    return None
  if not (isinstance(fold.init, Const) and float(fold.init.value) == 0.0):
    return None
  if any(not isinstance(t, (Assign, ir.Comment)) for t in red.body):
    return None
  k_var = red.index[0]
  k_dim = red.shape[0]
  if _expr_uses_uids(k_dim, s_index_uids):
    return None

  all_assigns = [*base_assigns, *(t for t in red.body if isinstance(t, Assign))]
  assign_map = {t.var.uid: t for t in all_assigns}
  order_map = {t.var.uid: k for k, t in enumerate(all_assigns)}
  val_map = {t.var.uid: t.value for t in all_assigns}

  fv = _resolve_local(fold.value, val_map)
  score_op = ""
  lhs_e: Expr | None = None
  rhs_e: Expr | None = None
  if isinstance(fv, Prim) and fv.op == "mul" and len(fv.args) == 2:
    a, b = fv.args
    if (
      isinstance(a, Prim)
      and a.op == "sub"
      and len(a.args) == 2
      and isinstance(b, Prim)
      and b.op == "sub"
      and len(b.args) == 2
      and ir.same(a.args[0], b.args[0])
      and ir.same(a.args[1], b.args[1])
    ):
      score_op = "sqdist"
      lhs_e, rhs_e = a.args
    else:
      score_op = "dot"
      lhs_e, rhs_e = a, b
  elif (
    isinstance(fv, Prim)
    and fv.op == "pow"
    and len(fv.args) == 2
    and isinstance(fv.args[1], Const)
    and float(fv.args[1].value) == 2.0
    and isinstance(fv.args[0], Prim)
    and fv.args[0].op == "sub"
    and len(fv.args[0].args) == 2
  ):
    score_op = "sqdist"
    lhs_e, rhs_e = fv.args[0].args
  if not score_op or lhs_e is None or rhs_e is None:
    return None

  def classify(e: Expr) -> str | None:
    if not is_pure_expr(e) or not any(isinstance(x, Load) for x in ir.walk_expr(e)):
      return None
    ui = _expr_uses_uids(e, {i_var.uid})
    uj = _expr_uses_uids(e, {j_var.uid})
    uk = _expr_uses_uids(e, {k_var.uid})
    if not uk:
      return None
    if ui and not uj:
      return "row"
    if uj and not ui:
      return "col"
    return None

  c1, c2 = classify(lhs_e), classify(rhs_e)
  if (c1, c2) == ("row", "col"):
    q_expr, k_expr = lhs_e, rhs_e
  elif (c1, c2) == ("col", "row"):
    q_expr, k_expr = rhs_e, lhs_e
  else:
    return None

  q_stage = _build_stage(q_expr, (i_var, k_var), (Const(0, I), k_dim), assign_map, order_map, "q")
  k_stage = _build_stage(k_expr, (j_var, k_var), (Const(0, I), k_dim), assign_map, order_map, "k")
  return score_op, k_dim, q_stage, k_stage, fold.result, assign_map, order_map


def _match_gemm_score_contraction(s: Stmt, idx: int) -> _ScoreContraction | None:
  """Recognize an eager CPU BLAS ``@gemm`` call as a 2D score contraction so downstream
  Cut Cross-Entropy / LogSumExp chains fuse into bounded-memory BLAS-tiled monoids
  instead of materializing an ``M x N`` logits matrix."""
  if not (isinstance(s, Assign) and isinstance(s.value, ir.RtCall) and s.value.name == "gemm"):
    return None
  args = s.value.args
  if len(args) != 14:
    return None
  _dbl, out_buf, out_off, a_buf, a_off, lda, ta_e, b_buf, b_off, ldb, tb_e, m_dim, n_dim, k_dim = args
  if not (
    isinstance(out_buf, Var)
    and isinstance(out_buf.type, BufType)
    and isinstance(a_buf, Var)
    and isinstance(a_buf.type, BufType)
    and isinstance(b_buf, Var)
    and isinstance(b_buf.type, BufType)
    and isinstance(out_off, Const)
    and int(out_off.value) == 0
    and isinstance(ta_e, Const)
    and int(ta_e.value) in (0, 1)
    and isinstance(tb_e, Const)
    and int(tb_e.value) in (0, 1)
  ):
    return None
  elt = out_buf.type.elt
  if a_buf.type.elt is not elt or b_buf.type.elt is not elt or elt.name not in ("float32", "float64"):
    return None
  i_v, j_v, k_v = Var("gi", I), Var("gj", I), Var("gk", I)
  a_idx = ops.iadd(a_off, ops.iadd(ops.imul(k_v, lda), i_v) if int(ta_e.value) else ops.iadd(ops.imul(i_v, lda), k_v))
  b_idx = ops.iadd(b_off, ops.iadd(ops.imul(j_v, ldb), k_v) if int(tb_e.value) else ops.iadd(ops.imul(k_v, ldb), j_v))
  q_stage = TileStage(Var("st_q", BufType(elt)), (m_dim, k_dim), (i_v, k_v), [], Load(a_buf, a_idx), Scope("stage"))
  k_stage = TileStage(Var("st_k", BufType(elt)), (n_dim, k_dim), (j_v, k_v), [], Load(b_buf, b_idx), Scope("stage"))
  stub_map = IndexMap((m_dim, n_dim), (i_v, j_v), [], Scope("map"), ordered=False, parallel=True, loc=None)
  return _ScoreContraction(
    stmt=stub_map,
    stmt_idx=idx,
    out_buf=out_buf,
    batch_shape=(),
    batch_index=(),
    m_dim=m_dim,
    n_dim=n_dim,
    k_dim=k_dim,
    i_var=i_v,
    j_var=j_v,
    elt=elt,
    score_op="dot",
    q_stage=q_stage,
    k_stage=k_stage,
    score_scale=None,
    bias_stage=None,
    mask_cond=None,
    mask_buf=None,
    mask_index=None,
    mask_fill=None,
    pre_checks=[],
  )


def _match_score_contraction(s: Stmt, idx: int, facts: IndexFacts) -> _ScoreContraction | None:
  """Recognize an ``IndexMap`` over ``(*batch, M, N)`` computing a 1D contraction
  (dot product or squared distance), optional 3D IPA squared-distance bias,
  optional additive pair bias ``B(i, j)``, optional scale, and optional mask."""
  gemm_sc = _match_gemm_score_contraction(s, idx)
  if gemm_sc is not None:
    return gemm_sc
  if not isinstance(s, IndexMap) or s.ordered or len(s.shape) < 2 or s.scope.owned:
    return None
  body = [
    t for t in s.body if not (isinstance(t, ReleaseScope) and t.scope is s.scope) and not isinstance(t, ir.Comment)
  ]
  reds = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  if len(reds) not in (1, 2):
    return None

  first_r = reds[0]
  last_r = reds[-1]
  before = body[:first_r]
  between = body[first_r + 1 : last_r] if len(reds) == 2 else []
  after = body[last_r + 1 :]
  if any(not isinstance(t, (Assign, Check, ir.Comment)) for t in before):
    return None
  if any(not isinstance(t, (Assign, Check, ir.Comment)) for t in between):
    return None
  stores = [t for t in after if isinstance(t, Store)]
  if len(stores) != 1 or any(not isinstance(t, (Assign, Store, ir.Comment)) for t in after):
    return None
  store = stores[0]
  if store.atomic is not None:
    return None

  expected_idx = row_major_index(s.index, s.shape)
  local_facts = facts.fork()
  for t in before + between + after:
    local_facts.record_stmt(t)
  if not local_facts.same_expr(store.index, expected_idx):
    return None

  batch_shape = s.shape[:-2]
  batch_index = s.index[:-2]
  m_dim, n_dim = s.shape[-2], s.shape[-1]
  i_var, j_var = s.index[-2], s.index[-1]
  s_index_uids = {v.uid for v in s.index}

  base_assigns_1 = [t for t in before if isinstance(t, Assign)]
  red1 = body[reds[0]]
  assert isinstance(red1, IndexReduce)
  c1 = _analyze_red_contraction(red1, i_var, j_var, s_index_uids, base_assigns_1)
  if c1 is None:
    return None
  elt = red1.folds[0].a.type
  if store.buf.type.elt is not elt:
    return None

  ipa_xq_stage: TileStage | None = None
  ipa_xk_stage: TileStage | None = None
  ipa_c_dim: Expr | None = None
  ipa_gamma: Expr | None = None
  sq_result: Var | None = None

  if len(reds) == 1:
    score_op, k_dim, q_stage, k_stage, dot_result, assign_map, order_map = c1
    k_uids = {red1.index[0].uid}
  else:
    base_assigns_2 = [t for t in before + between if isinstance(t, Assign)]
    red2 = body[reds[1]]
    assert isinstance(red2, IndexReduce)
    c2 = _analyze_red_contraction(red2, i_var, j_var, s_index_uids, base_assigns_2)
    if c2 is None or red2.folds[0].a.type is not elt:
      return None
    if c1[0] == "dot" and c2[0] == "sqdist":
      score_op, k_dim, q_stage, k_stage, dot_result, assign_map, order_map = c1
      _, ipa_c_dim, ipa_xq_stage, ipa_xk_stage, sq_result, _, _ = c2
    elif c2[0] == "dot" and c1[0] == "sqdist":
      score_op, k_dim, q_stage, k_stage, dot_result, assign_map, order_map = c2
      _, ipa_c_dim, ipa_xq_stage, ipa_xk_stage, sq_result, _, _ = c1
    else:
      return None
    k_uids = {red1.index[0].uid, red2.index[0].uid}
    ipa_xq_stage = TileStage(
      Var("st_xq", ipa_xq_stage.buf.type),
      (m_dim, ipa_c_dim),
      ipa_xq_stage.index,
      ipa_xq_stage.body,
      ipa_xq_stage.value,
      Scope("stage"),
    )
    ipa_xk_stage = TileStage(
      Var("st_xk", ipa_xk_stage.buf.type),
      (n_dim, ipa_c_dim),
      ipa_xk_stage.index,
      ipa_xk_stage.body,
      ipa_xk_stage.value,
      Scope("stage"),
    )

  # Fix stage shapes with actual m_dim / n_dim
  q_stage = TileStage(q_stage.buf, (m_dim, k_dim), q_stage.index, q_stage.body, q_stage.value, Scope("stage"))
  k_stage = TileStage(k_stage.buf, (n_dim, k_dim), k_stage.index, k_stage.body, k_stage.value, Scope("stage"))

  # Parse epilogue: store.value == [select(mask, core, fill)]
  outer_assigns = [t for t in before + between + after if isinstance(t, Assign)]
  outer_assign_map = {t.var.uid: t for t in outer_assigns}
  outer_order_map = {t.var.uid: idx_o for idx_o, t in enumerate(outer_assigns)}
  after_vals = {t.var.uid: t.value for t in outer_assigns}
  sv = _resolve_local(store.value, after_vals)
  mask_cond: Expr | None = None
  mask_buf: Var | None = None
  mask_index: Expr | None = None
  mask_fill: Expr | None = None
  core = sv
  if isinstance(sv, Prim) and sv.op == "select" and len(sv.args) == 3:
    cond_e, then_e, else_e = sv.args
    if _expr_uses_uids(then_e, {dot_result.uid}) and not _expr_uses_uids(else_e, {dot_result.uid}):
      core = then_e
      mask_fill = else_e
      if isinstance(cond_e, Load) and cond_e.buf.type.elt is Bool:
        mask_buf = cond_e.buf
        mask_index = cond_e.index
      elif is_pure_expr(cond_e) and not any(isinstance(x, Load) for x in ir.walk_expr(cond_e)):
        mask_cond = cond_e
      else:
        return None
    else:
      return None

  inner_uids = {i_var.uid, j_var.uid, *k_uids, *(v.uid for v in batch_index)} | set(assign_map)
  bias_expr: Expr | None = None

  # Peel optional additive/subtractive bias and/or IPA sqdist term around dot_result
  if sq_result is not None:
    # Expect core == dot_part - gamma * sq_part  (or dot_part + (-gamma) * sq_part), plus optional bias_expr
    terms: list[tuple[int, Expr]] = []

    def _collect_add_terms(ex: Expr, sign: int) -> None:
      if isinstance(ex, Prim) and ex.op == "add" and len(ex.args) == 2:
        _collect_add_terms(ex.args[0], sign)
        _collect_add_terms(ex.args[1], sign)
      elif isinstance(ex, Prim) and ex.op == "sub" and len(ex.args) == 2:
        _collect_add_terms(ex.args[0], sign)
        _collect_add_terms(ex.args[1], -sign)
      else:
        terms.append((sign, ex))

    _collect_add_terms(core, 1)
    dot_term: tuple[int, Expr] | None = None
    sq_term: tuple[int, Expr] | None = None
    extra_bias: list[tuple[int, Expr]] = []
    for sgn, tm in terms:
      u_dot = _expr_uses_uids(tm, {dot_result.uid})
      u_sq = _expr_uses_uids(tm, {sq_result.uid})
      if u_dot and not u_sq and dot_term is None:
        dot_term = (sgn, tm)
      elif u_sq and not u_dot and sq_term is None:
        sq_term = (sgn, tm)
      elif not u_dot and not u_sq and is_pure_expr(tm) and not _expr_uses_uids(tm, k_uids):
        extra_bias.append((sgn, tm))
      else:
        return None
    if dot_term is None or sq_term is None:
      return None
    ok_d, sc_d = _parse_scaled_var(dot_term[1], dot_result, inner_uids, elt)
    ok_s, sc_s = _parse_scaled_var(sq_term[1], sq_result, inner_uids, elt)
    if not ok_d or not ok_s:
      return None
    if dot_term[0] < 0:
      sc_d = Const(-1.0, elt) if sc_d is None else ops.prim("neg", (sc_d,), elt)
    score_scale = sc_d
    # Score formula uses: dot * score_scale - ipa_gamma * sqdist
    raw_sq = Const(1.0, elt) if sc_s is None else sc_s
    ipa_gamma = raw_sq if sq_term[0] < 0 else ops.prim("neg", (raw_sq,), elt)
    for sgn, tm in extra_bias:
      piece = tm if sgn > 0 else ops.prim("neg", (tm,), elt)
      bias_expr = piece if bias_expr is None else ops.prim("add", (bias_expr, piece), elt)
  else:
    # Single contraction: peel optional + bias / - bias
    if isinstance(core, Prim) and core.op in ("add", "sub") and len(core.args) == 2:
      op_ab = core.op
      a, b = core.args
      ua = _expr_uses_uids(a, {dot_result.uid})
      ub = _expr_uses_uids(b, {dot_result.uid})
      if ua and not ub and is_pure_expr(b) and not _expr_uses_uids(b, k_uids):
        core = a
        bias_expr = b if b.type is elt else cast(b, elt)
        if op_ab == "sub":
          bias_expr = ops.prim("neg", (bias_expr,), elt)
      elif op_ab == "add" and ub and not ua and is_pure_expr(a) and not _expr_uses_uids(a, k_uids):
        core = b
        bias_expr = a if a.type is elt else cast(a, elt)
    ok_d, score_scale = _parse_scaled_var(core, dot_result, inner_uids, elt)
    if not ok_d:
      return None

  if mask_fill is not None and _expr_uses_uids(mask_fill, inner_uids):
    return None

  pre_checks = [t for t in before + between if isinstance(t, Check)]
  for chk in pre_checks:
    if any(_expr_uses_uids(e, inner_uids) for e in (chk.cond, *chk.args)):
      return None

  bias_stage: TileStage | None = None
  if bias_expr is not None:
    if _expr_uses_uids(bias_expr, {dot_result.uid} | k_uids | ({sq_result.uid} if sq_result is not None else set())):
      return None
    bias_stage = _build_stage(bias_expr, (i_var, j_var), (m_dim, n_dim), outer_assign_map, outer_order_map, "bias")

  return _ScoreContraction(
    stmt_idx=idx,
    stmt=s,
    out_buf=store.buf,
    elt=elt,
    batch_shape=batch_shape,
    batch_index=batch_index,
    m_dim=m_dim,
    n_dim=n_dim,
    k_dim=k_dim,
    i_var=i_var,
    j_var=j_var,
    q_stage=q_stage,
    k_stage=k_stage,
    score_op=score_op,
    score_scale=score_scale,
    mask_cond=mask_cond,
    mask_buf=mask_buf,
    mask_index=mask_index,
    mask_fill=mask_fill,
    pre_checks=pre_checks,
    bias_stage=bias_stage,
    ipa_xq_stage=ipa_xq_stage,
    ipa_xk_stage=ipa_xk_stage,
    ipa_c_dim=ipa_c_dim,
    ipa_gamma=ipa_gamma,
  )


def _unwrap_nonempty_if(stmts: list[Stmt], n_dim: Expr, facts: IndexFacts) -> list[Stmt]:
  """Unwrap ``if (N > 0): body`` wrapper emitted by ``max``/``exp`` fusion."""
  clean = [t for t in stmts if not isinstance(t, (ir.Comment, ReleaseScope))]
  if len(clean) == 1 and isinstance(clean[0], If) and not clean[0].orelse:
    c = clean[0].cond
    if (
      isinstance(c, Prim)
      and c.op == "gt"
      and len(c.args) == 2
      and facts.same_expr(c.args[0], n_dim)
      and isinstance(c.args[1], Const)
      and c.args[1].value == 0
    ):
      return [t for t in clean[0].then if not isinstance(t, (ir.Comment, ReleaseScope))]
  return clean


def _match_row_max_transform_map(
  s: Stmt,
  in_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
  want_exp: bool,
) -> tuple[Var, Var | None, Check | None] | None:
  """Match ``IndexMap(*batch, M)`` doing:
  ``m = reduce(max, in_buf[b.., i, j]); [m_buf[b..,i] = m]; map j: out_buf[b..,i,j] = exp(in_buf - m)``
  (when ``want_exp=True``) or ``out_buf[b..,i,j] = in_buf - m`` (when ``want_exp=False``).
  Returns ``(out_buf, m_buf_or_None, max_check_or_None)``."""
  if not isinstance(s, IndexMap) or s.ordered or len(s.shape) != len(batch_shape) + 1 or s.scope.owned:
    return None
  if not facts.same_shape(s.shape, (*batch_shape, m_dim)):
    return None
  body = _unwrap_nonempty_if(s.body, n_dim, facts)
  reds = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  maps = [k for k, t in enumerate(body) if isinstance(t, IndexMap)]
  if len(reds) != 1 or len(maps) != 1 or reds[0] >= maps[0]:
    return None
  red = body[reds[0]]
  inner_map = body[maps[0]]
  assert isinstance(red, IndexReduce) and isinstance(inner_map, IndexMap)
  if len(red.shape) != 1 or not facts.same_expr(red.shape[0], n_dim) or len(red.folds) != 1:
    return None
  f = red.folds[0]
  if f.op != "max" or f.init is not None or f.combine or f.carries:
    return None
  if len(inner_map.shape) != 1 or not facts.same_expr(inner_map.shape[0], n_dim):
    return None

  # Verify red reads in_buf[b.., i, j]
  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body[: reds[0]] + red.body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  fv = _resolve_local(f.value, vals)
  expected_r = row_major_index((*s.index, red.index[0]), (*batch_shape, m_dim, n_dim))
  if not (isinstance(fv, Load) and fv.buf is in_buf and f_facts.same_expr(fv.index, expected_r)):
    return None

  # Optional store of m_buf between red and inner_map (or after inner_map)
  m_buf: Var | None = None
  m_idx = row_major_index(s.index, (*batch_shape, m_dim))
  for t in body:
    if t is red or t is inner_map or isinstance(t, (Assign, Check, ir.Comment)):
      continue
    if isinstance(t, Store) and t.atomic is None and t.value is f.result and f_facts.same_expr(t.index, m_idx):
      if m_buf is not None:
        return None
      m_buf = t.buf
    else:
      return None

  # Verify inner_map stores out_buf[b.., i, j] = exp(in_buf - m) or (in_buf - m)
  im_body = [t for t in inner_map.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  im_stores = [t for t in im_body if isinstance(t, Store)]
  if len(im_stores) != 1 or any(not isinstance(t, (Assign, Store)) for t in im_body):
    return None
  im_st = im_stores[0]
  if im_st.atomic is not None:
    return None
  im_facts = f_facts.fork()
  im_vals = dict(vals)
  for t in im_body:
    im_facts.record_stmt(t)
    if isinstance(t, Assign):
      im_vals[t.var.uid] = t.value
  expected_m = row_major_index((*s.index, inner_map.index[0]), (*batch_shape, m_dim, n_dim))
  if not im_facts.same_expr(im_st.index, expected_m):
    return None
  sv = _resolve_local(im_st.value, im_vals)
  if want_exp:
    if not (isinstance(sv, Prim) and sv.op == "exp" and len(sv.args) == 1):
      return None
    sub_e = sv.args[0]
  else:
    sub_e = sv
  if not (isinstance(sub_e, Prim) and sub_e.op == "sub" and len(sub_e.args) == 2):
    return None
  ld, rhs = sub_e.args
  if rhs is not f.result or not (
    isinstance(ld, Load) and ld.buf is in_buf and im_facts.same_expr(ld.index, expected_m)
  ):
    return None
  max_chk = next((t for t in body if isinstance(t, Check)), None)
  return im_st.buf, m_buf, max_chk


def _match_row_sum_div_map(
  s: Stmt,
  e_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
) -> tuple[Var, Var | None] | None:
  """Match ``IndexMap(*batch, M)`` doing:
  ``l = reduce(add, e_buf[b.., i, j]); [l_buf[b..,i] = l]; map j: p_buf[b..,i,j] = e_buf / l``."""
  if not isinstance(s, IndexMap) or s.ordered or len(s.shape) != len(batch_shape) + 1 or s.scope.owned:
    return None
  if not facts.same_shape(s.shape, (*batch_shape, m_dim)):
    return None
  body = _unwrap_nonempty_if(s.body, n_dim, facts)
  reds = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  maps = [k for k, t in enumerate(body) if isinstance(t, IndexMap)]
  if len(reds) != 1 or len(maps) != 1 or reds[0] >= maps[0]:
    return None
  red = body[reds[0]]
  inner_map = body[maps[0]]
  assert isinstance(red, IndexReduce) and isinstance(inner_map, IndexMap)
  if len(red.shape) != 1 or not facts.same_expr(red.shape[0], n_dim) or len(red.folds) != 1:
    return None
  f = red.folds[0]
  if f.op != "add" or f.combine or f.carries or not (isinstance(f.init, Const) and float(f.init.value) == 0.0):
    return None
  if len(inner_map.shape) != 1 or not facts.same_expr(inner_map.shape[0], n_dim):
    return None

  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body[: reds[0]] + red.body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  fv = _resolve_local(f.value, vals)
  expected_r = row_major_index((*s.index, red.index[0]), (*batch_shape, m_dim, n_dim))
  if not (isinstance(fv, Load) and fv.buf is e_buf and f_facts.same_expr(fv.index, expected_r)):
    return None

  l_buf: Var | None = None
  l_idx = row_major_index(s.index, (*batch_shape, m_dim))
  for t in body:
    if t is red or t is inner_map or isinstance(t, (Assign, ir.Comment)):
      continue
    if isinstance(t, Store) and t.atomic is None and t.value is f.result and f_facts.same_expr(t.index, l_idx):
      if l_buf is not None:
        return None
      l_buf = t.buf
    else:
      return None

  im_body = [t for t in inner_map.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  im_stores = [t for t in im_body if isinstance(t, Store)]
  if len(im_stores) != 1 or any(not isinstance(t, (Assign, Store)) for t in im_body):
    return None
  im_st = im_stores[0]
  if im_st.atomic is not None:
    return None
  im_facts = f_facts.fork()
  im_vals = dict(vals)
  for t in im_body:
    im_facts.record_stmt(t)
    if isinstance(t, Assign):
      im_vals[t.var.uid] = t.value
  expected_m = row_major_index((*s.index, inner_map.index[0]), (*batch_shape, m_dim, n_dim))
  if not im_facts.same_expr(im_st.index, expected_m):
    return None
  sv = _resolve_local(im_st.value, im_vals)
  if not (isinstance(sv, Prim) and sv.op == "div" and len(sv.args) == 2):
    return None
  ld, rhs = sv.args
  if rhs is not f.result or not (isinstance(ld, Load) and ld.buf is e_buf and im_facts.same_expr(ld.index, expected_m)):
    return None
  return im_st.buf, l_buf


def _extract_buf_score_mod(
  e: Expr,
  in_buf: Var,
  expected_idx: Expr,
  facts: IndexFacts,
  inner_uids: set[int],
) -> tuple[bool, Expr | None, Expr | None, Var | None, Expr | None, Expr | None, Expr | None]:
  """Match ``e == [select(mask, ] in_buf[expected_idx] [* scale | / denom | neg] [+ bias | - bias] [, fill)]``.
  Returns ``(ok, scale, mask_cond, mask_buf, mask_index, mask_fill, bias_expr)``."""
  mask_cond: Expr | None = None
  mask_buf: Var | None = None
  mask_index: Expr | None = None
  mask_fill: Expr | None = None
  bias_expr: Expr | None = None
  core = e
  if isinstance(e, Prim) and e.op == "select" and len(e.args) == 3:
    cond_e, then_e, else_e = e.args
    if not _expr_uses_uids(else_e, inner_uids):
      core = then_e
      mask_fill = else_e
      if isinstance(cond_e, Load) and cond_e.buf.type.elt is Bool:
        mask_buf = cond_e.buf
        mask_index = cond_e.index
      elif is_pure_expr(cond_e) and not any(isinstance(x, Load) for x in ir.walk_expr(cond_e)):
        mask_cond = cond_e
      else:
        return (False, None, None, None, None, None, None)
    else:
      return (False, None, None, None, None, None, None)

  # Optional additive/subtractive pair bias around the contraction load
  if isinstance(core, Prim) and core.op in ("add", "sub") and len(core.args) == 2:
    op_ab = core.op
    a, b = core.args
    ua = _expr_uses_uids(a, {in_buf.uid})
    ub = _expr_uses_uids(b, {in_buf.uid})
    if ua and not ub and is_pure_expr(b):
      core = a
      bias_expr = b if op_ab == "add" else ops.prim("neg", (b,), core.type)
    elif op_ab == "add" and ub and not ua and is_pure_expr(a):
      core = b
      bias_expr = a

  scale: Expr | None = None
  if isinstance(core, Load) and core.buf is in_buf and facts.same_expr(core.index, expected_idx):
    return (True, None, mask_cond, mask_buf, mask_index, mask_fill, bias_expr)
  if isinstance(core, Prim) and core.op == "mul" and len(core.args) == 2:
    a, b = core.args
    if (
      isinstance(a, Load)
      and a.buf is in_buf
      and facts.same_expr(a.index, expected_idx)
      and not _expr_uses_uids(b, inner_uids)
    ):
      scale = b
      return (True, scale, mask_cond, mask_buf, mask_index, mask_fill, bias_expr)
    if (
      isinstance(b, Load)
      and b.buf is in_buf
      and facts.same_expr(b.index, expected_idx)
      and not _expr_uses_uids(a, inner_uids)
    ):
      scale = a
      return (True, scale, mask_cond, mask_buf, mask_index, mask_fill, bias_expr)
  if isinstance(core, Prim) and core.op == "div" and len(core.args) == 2:
    a, b = core.args
    if (
      isinstance(a, Load)
      and a.buf is in_buf
      and facts.same_expr(a.index, expected_idx)
      and not _expr_uses_uids(b, inner_uids)
    ):
      scale = ops.prim("div", (Const(1.0, core.type), b), core.type)
      return (True, scale, mask_cond, mask_buf, mask_index, mask_fill, bias_expr)
  if isinstance(core, Prim) and core.op == "neg" and len(core.args) == 1:
    a = core.args[0]
    if isinstance(a, Load) and a.buf is in_buf and facts.same_expr(a.index, expected_idx):
      scale = Const(-1.0, core.type)
      return (True, scale, mask_cond, mask_buf, mask_index, mask_fill, bias_expr)
  return (False, None, None, None, None, None, None)


def _match_row_max_score_mod_map(
  s: Stmt,
  in_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
):
  """Match ``m_buf[b.., i] = reduce_j(max, score_mod(in_buf[b.., i, j]))`` (training form
  where ``scale`` + ``where(mask, ...)`` fused into the ``max`` reduction rather than ``S_map``).
  Returns ``(m_buf, scale, mask_cond, mask_buf, mask_index, mask_fill, row_idx, j_var)`` or ``None``."""
  if not isinstance(s, IndexMap) or s.ordered or s.scope.owned:
    return None
  if facts.same_shape(s.shape, (*batch_shape, m_dim)):
    row_idx = s.index
  elif (
    len(s.shape) == len(batch_shape) + 2
    and facts.same_shape(s.shape[:-1], (*batch_shape, m_dim))
    and isinstance(s.shape[-1], Const)
    and s.shape[-1].value == 1
  ):
    row_idx = s.index[:-1]
  else:
    return None
  body = _unwrap_nonempty_if(s.body, n_dim, facts)
  reds = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  stores = [t for t in body if isinstance(t, Store)]
  if len(reds) != 1 or len(stores) != 1:
    return None
  red = body[reds[0]]
  st = stores[0]
  assert isinstance(red, IndexReduce)
  if len(red.shape) != 1 or not facts.same_expr(red.shape[0], n_dim) or len(red.folds) != 1 or st.atomic is not None:
    return None
  f = red.folds[0]
  if f.op != "max" or f.init is not None or f.combine or f.carries:
    return None
  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body + red.body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  fv = _resolve_local(f.value, vals)
  expected_r = row_major_index((*row_idx, red.index[0]), (*batch_shape, m_dim, n_dim))
  inner_uids = {v.uid for v in (*s.index, *red.index)} | set(vals)
  ok, scale, mc, mb, mi, mf, bias_e = _extract_buf_score_mod(fv, in_buf, expected_r, f_facts, inner_uids)
  if not ok:
    return None
  row_flat = row_major_index(row_idx, (*batch_shape, m_dim))
  if _resolve_local(st.value, vals) is not f.result or not f_facts.same_expr(st.index, row_flat):
    return None
  return st.buf, scale, mc, mb, mi, mf, bias_e, row_idx, red.index[0]


def _match_row_sum_exp_score_mod_map(
  s: Stmt,
  in_buf: Var,
  m_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
  *,
  plain_only: bool = False,
) -> Var | None:
  """Match ``l_buf[b.., i] = reduce_j(add, exp(score_mod(in_buf[b.., i, j]) - m_buf[b.., i]))``."""
  if not isinstance(s, IndexMap) or s.ordered or s.scope.owned:
    return None
  if facts.same_shape(s.shape, (*batch_shape, m_dim)):
    row_idx = s.index
  elif (
    len(s.shape) == len(batch_shape) + 2
    and facts.same_shape(s.shape[:-1], (*batch_shape, m_dim))
    and isinstance(s.shape[-1], Const)
    and s.shape[-1].value == 1
  ):
    row_idx = s.index[:-1]
  else:
    return None
  body = _unwrap_nonempty_if(s.body, n_dim, facts)
  reds = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  stores = [t for t in body if isinstance(t, Store)]
  if len(reds) != 1 or len(stores) != 1:
    return None
  red = body[reds[0]]
  st = stores[0]
  assert isinstance(red, IndexReduce)
  if len(red.shape) != 1 or not facts.same_expr(red.shape[0], n_dim) or len(red.folds) != 1 or st.atomic is not None:
    return None
  f = red.folds[0]
  if f.op != "add" or f.combine or f.carries or not (isinstance(f.init, Const) and float(f.init.value) == 0.0):
    return None
  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body + red.body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  fv = _resolve_local(f.value, vals)
  if not (isinstance(fv, Prim) and fv.op == "exp" and len(fv.args) == 1):
    return None
  sub_e = fv.args[0]
  if not (isinstance(sub_e, Prim) and sub_e.op == "sub" and len(sub_e.args) == 2):
    return None
  lhs, rhs = sub_e.args
  row_flat = row_major_index(row_idx, (*batch_shape, m_dim))
  if not (isinstance(rhs, Load) and rhs.buf is m_buf and f_facts.same_expr(rhs.index, row_flat)):
    return None
  expected_r = row_major_index((*row_idx, red.index[0]), (*batch_shape, m_dim, n_dim))
  inner_uids = {v.uid for v in (*s.index, *red.index)} | set(vals)
  if plain_only and not isinstance(lhs, Load):
    return None
  ok, *_ = _extract_buf_score_mod(lhs, in_buf, expected_r, f_facts, inner_uids)
  if not ok:
    return None
  if _resolve_local(st.value, vals) is not f.result or not f_facts.same_expr(st.index, row_flat):
    return None
  return st.buf


def _match_ew_softmax_prob_map(
  s: Stmt,
  in_buf: Var,
  m_buf: Var,
  l_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
  *,
  plain_only: bool = False,
) -> Var | None:
  """Match ``p_buf[b.., i, j] = exp(score_mod(in_buf[b.., i, j]) - m_buf[b.., i]) / l_buf[b.., i]``."""
  if not isinstance(s, IndexMap) or s.ordered or s.scope.owned:
    return None
  if not facts.same_shape(s.shape, (*batch_shape, m_dim, n_dim)):
    return None
  body = [t for t in s.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  stores = [t for t in body if isinstance(t, Store)]
  if len(stores) != 1 or any(not isinstance(t, (Assign, Store)) for t in body):
    return None
  st = stores[0]
  if st.atomic is not None:
    return None
  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  full_idx = row_major_index(s.index, (*batch_shape, m_dim, n_dim))
  row_idx = row_major_index(s.index[:-1], (*batch_shape, m_dim))
  if not f_facts.same_expr(st.index, full_idx):
    return None
  sv = _resolve_local(st.value, vals)
  if not (isinstance(sv, Prim) and sv.op == "div" and len(sv.args) == 2):
    return None
  num, den = sv.args
  if not (isinstance(den, Load) and den.buf is l_buf and f_facts.same_expr(den.index, row_idx)):
    return None
  if not (isinstance(num, Prim) and num.op == "exp" and len(num.args) == 1):
    return None
  sub_e = num.args[0]
  if not (isinstance(sub_e, Prim) and sub_e.op == "sub" and len(sub_e.args) == 2):
    return None
  lhs, rhs = sub_e.args
  if not (isinstance(rhs, Load) and rhs.buf is m_buf and f_facts.same_expr(rhs.index, row_idx)):
    return None
  inner_uids = {v.uid for v in s.index} | set(vals)
  if plain_only and not isinstance(lhs, Load):
    return None
  ok, *_ = _extract_buf_score_mod(lhs, in_buf, full_idx, f_facts, inner_uids)
  return st.buf if ok else None


def _match_online_lse_map(
  s: Stmt,
  in_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
) -> tuple[Var | None, Var | None, Var | None] | None:
  """Match a 1-pass ``online_lse`` ``IndexMap`` over ``(*batch, M)`` reducing ``in_buf`` over ``N``,
  optionally with a vertically-fused nested ``IndexMap`` computing ``p_buf = exp(in_buf - m) / l``.

  Returns ``(m_buf, l_buf, p_buf)`` (any of which may be ``None`` if not stored)."""
  if not isinstance(s, IndexMap) or s.ordered or len(s.shape) != len(batch_shape) + 1 or s.scope.owned:
    return None
  if not facts.same_shape(s.shape, (*batch_shape, m_dim)):
    return None
  body = _unwrap_nonempty_if(s.body, n_dim, facts)
  reds = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  if len(reds) != 1:
    return None
  r_pos = reds[0]
  red = body[r_pos]
  assert isinstance(red, IndexReduce)
  if len(red.shape) != 1 or not facts.same_expr(red.shape[0], n_dim) or len(red.folds) != 1 or red.where is not None:
    return None
  f = red.folds[0]
  from ..ssa.autodiff import _is_online_lse_fold

  if not _is_online_lse_fold(f):
    return None
  carry = f.carries[0]
  if not (isinstance(carry.value, Const) and float(carry.value.value) == 1.0):
    return None

  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body[:r_pos] + red.body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  fv = _resolve_local(f.value, vals)
  expected_r = row_major_index((*s.index, red.index[0]), (*batch_shape, m_dim, n_dim))
  if not (isinstance(fv, Load) and fv.buf is in_buf and f_facts.same_expr(fv.index, expected_r)):
    return None

  row_idx = row_major_index(s.index, (*batch_shape, m_dim))
  m_var = f.result
  l_var = carry.result
  after = body[r_pos + 1 :]
  m_buf: Var | None = None
  l_buf: Var | None = None
  p_buf: Var | None = None
  nested_maps: list[IndexMap] = []
  for t in after:
    if isinstance(t, Assign):
      f_facts.record_stmt(t)
      vals[t.var.uid] = t.value
    elif isinstance(t, Store):
      if t.atomic is not None or not f_facts.same_expr(t.index, row_idx):
        return None
      sv = _resolve_local(t.value, vals)
      if sv is m_var and m_buf is None:
        m_buf = t.buf
      elif sv is l_var and l_buf is None:
        l_buf = t.buf
      else:
        return None
    elif isinstance(t, IndexMap):
      nested_maps.append(t)
    elif isinstance(t, (ir.Comment, ReleaseScope)):
      continue
    else:
      return None

  if len(nested_maps) > 1:
    return None
  if len(nested_maps) == 1:
    nm = nested_maps[0]
    if nm.ordered or len(nm.shape) != 1 or not f_facts.same_expr(nm.shape[0], n_dim) or nm.scope.owned:
      return None
    nbody = [t for t in nm.body if not isinstance(t, (ir.Comment, ReleaseScope))]
    nstores = [t for t in nbody if isinstance(t, Store)]
    if len(nstores) != 1 or any(not isinstance(t, (Assign, Store)) for t in nbody):
      return None
    nst = nstores[0]
    if nst.atomic is not None:
      return None
    nfacts = f_facts.fork()
    nvals = dict(vals)
    for t in nbody:
      nfacts.record_stmt(t)
      if isinstance(t, Assign):
        nvals[t.var.uid] = t.value
    full_idx = row_major_index((*s.index, nm.index[0]), (*batch_shape, m_dim, n_dim))
    if not nfacts.same_expr(nst.index, full_idx):
      return None
    sv = _resolve_local(nst.value, nvals)
    if not (isinstance(sv, Prim) and sv.op == "div" and len(sv.args) == 2):
      return None
    num, den = sv.args
    den_r = _resolve_local(den, nvals)
    if not (
      den_r is l_var
      or (
        l_buf is not None and isinstance(den_r, Load) and den_r.buf is l_buf and nfacts.same_expr(den_r.index, row_idx)
      )
    ):
      return None
    if not (isinstance(num, Prim) and num.op == "exp" and len(num.args) == 1):
      return None
    sub_e = _resolve_local(num.args[0], nvals)
    if not (isinstance(sub_e, Prim) and sub_e.op == "sub" and len(sub_e.args) == 2):
      return None
    lhs, rhs = _resolve_local(sub_e.args[0], nvals), _resolve_local(sub_e.args[1], nvals)
    if not (isinstance(lhs, Load) and lhs.buf is in_buf and nfacts.same_expr(lhs.index, full_idx)):
      return None
    if not (
      rhs is m_var
      or (m_buf is not None and isinstance(rhs, Load) and rhs.buf is m_buf and nfacts.same_expr(rhs.index, row_idx))
    ):
      return None
    p_buf = nst.buf
  if m_buf is None and l_buf is None and p_buf is None:
    return None
  return m_buf, l_buf, p_buf


def _match_row_reduce_map(
  s: Stmt,
  in_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
  want_op: str,
  want_exp_input: bool = False,
) -> Var | None:
  """Match a standalone row reduction ``IndexMap(*batch, M)`` (or with trailing 1-dim
  ``keepdims=True``) storing ``out_buf[b.., i] = reduce(want_op, [exp(]in_buf[b.., i, j][)])``."""
  if not isinstance(s, IndexMap) or s.ordered or s.scope.owned:
    return None
  # Allow keepdims trailing 1-axis (squeezed or unsqueezed)
  if facts.same_shape(s.shape, (*batch_shape, m_dim)):
    row_idx = s.index
  elif (
    len(s.shape) == len(batch_shape) + 2
    and facts.same_shape(s.shape[:-1], (*batch_shape, m_dim))
    and isinstance(s.shape[-1], Const)
    and s.shape[-1].value == 1
  ):
    row_idx = s.index[:-1]
  else:
    return None
  body = _unwrap_nonempty_if(s.body, n_dim, facts)
  reds = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  stores = [t for t in body if isinstance(t, Store)]
  if len(reds) != 1 or len(stores) != 1:
    return None
  red = body[reds[0]]
  st = stores[0]
  assert isinstance(red, IndexReduce)
  if len(red.shape) != 1 or not facts.same_expr(red.shape[0], n_dim) or len(red.folds) != 1 or st.atomic is not None:
    return None
  f = red.folds[0]
  if f.op != want_op or f.combine or f.carries:
    return None
  if want_op == "max" and f.init is not None:
    return None
  if want_op == "add" and not (isinstance(f.init, Const) and float(f.init.value) == 0.0):
    return None
  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body + red.body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  fv = _resolve_local(f.value, vals)
  expected_r = row_major_index((*row_idx, red.index[0]), (*batch_shape, m_dim, n_dim))
  if want_exp_input:
    if not (isinstance(fv, Prim) and fv.op == "exp" and len(fv.args) == 1):
      return None
    fv = fv.args[0]
  if not (isinstance(fv, Load) and fv.buf is in_buf and f_facts.same_expr(fv.index, expected_r)):
    return None
  row_flat = row_major_index(row_idx, (*batch_shape, m_dim))
  if _resolve_local(st.value, vals) is not f.result or not f_facts.same_expr(st.index, row_flat):
    return None
  return st.buf


def _match_ew_row_transform_map(
  s: Stmt,
  in_buf: Var,
  stat_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
  kind: str,  # "exp_sub" | "sub" | "div"
) -> Var | None:
  """Match ``IndexMap(*batch, M, N)`` storing ``out[b..,i,j] = exp(in - stat)`` / ``in - stat`` / ``in / stat``."""
  if not isinstance(s, IndexMap) or s.ordered or s.scope.owned:
    return None
  if not facts.same_shape(s.shape, (*batch_shape, m_dim, n_dim)):
    return None
  body = [t for t in s.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  stores = [t for t in body if isinstance(t, Store)]
  if len(stores) != 1 or any(not isinstance(t, (Assign, Store)) for t in body):
    return None
  st = stores[0]
  if st.atomic is not None:
    return None
  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  full_idx = row_major_index(s.index, (*batch_shape, m_dim, n_dim))
  row_idx = row_major_index(s.index[:-1], (*batch_shape, m_dim))
  if not f_facts.same_expr(st.index, full_idx):
    return None
  sv = _resolve_local(st.value, vals)
  if kind == "exp_sub":
    if not (isinstance(sv, Prim) and sv.op == "exp" and len(sv.args) == 1):
      return None
    sv = sv.args[0]
    want_bin = "sub"
  elif kind == "sub":
    want_bin = "sub"
  else:
    want_bin = "div"
  if not (isinstance(sv, Prim) and sv.op == want_bin and len(sv.args) == 2):
    return None
  a, b = sv.args
  if not (isinstance(a, Load) and a.buf is in_buf and f_facts.same_expr(a.index, full_idx)):
    return None
  if not (isinstance(b, Load) and b.buf is stat_buf and f_facts.same_expr(b.index, row_idx)):
    return None
  return st.buf


def _is_identity_row_index(
  expr: Expr,
  row_var: Var,
  m_dim: Expr,
  vals: dict[int, Expr],
  facts: IndexFacts,
  _depth: int = 0,
) -> bool:
  """Return True iff ``expr`` is provably identical to ``row_var`` (for ``0 <= row_var < m_dim``).

  Allows ``Cast``, trivial ``+ 0`` / ``* 1``, and negative-index wraparound
  ``select(lt(x, 0), add(x, m_dim), x)`` when ``x`` itself resolves to ``row_var``.
  Explicitly rejects any memory ``Load`` (e.g. ``rows[i]``), offsets, or permutations.
  """
  if _depth > 16:
    return False
  cur = _resolve_local(expr, vals)
  while True:
    if facts.same_expr(cur, row_var):
      return True
    if isinstance(cur, ir.Cast):
      cur = _resolve_local(cur.arg, vals)
      continue
    if isinstance(cur, Prim) and cur.op == "add" and len(cur.args) == 2:
      a0, a1 = cur.args
      if isinstance(a0, Const) and int(a0.value) == 0:
        cur = _resolve_local(a1, vals)
        continue
      if isinstance(a1, Const) and int(a1.value) == 0:
        cur = _resolve_local(a0, vals)
        continue
      return False
    if isinstance(cur, Prim) and cur.op == "mul" and len(cur.args) == 2:
      a0, a1 = cur.args

      def _is_unit_bmul(ex: Expr) -> bool:
        r = facts.resolve(_resolve_local(ex, vals))
        if isinstance(r, Const) and int(r.value) == 1:
          return True
        if isinstance(r, Prim) and r.op == "select" and len(r.args) == 3:
          c, t_b, f_b = r.args
          if (
            isinstance(t_b, Const)
            and int(t_b.value) == 0
            and isinstance(f_b, Const)
            and int(f_b.value) == 1
            and isinstance(c, Prim)
            and c.op == "eq"
            and len(c.args) == 2
          ):
            ca, cb = c.args
            if isinstance(cb, Const) and int(cb.value) == 1 and facts.same_expr(ca, m_dim):
              return True
            if isinstance(ca, Const) and int(ca.value) == 1 and facts.same_expr(cb, m_dim):
              return True
        return False

      if _is_unit_bmul(a0):
        cur = _resolve_local(a1, vals)
        continue
      if _is_unit_bmul(a1):
        cur = _resolve_local(a0, vals)
        continue
      return False
    if isinstance(cur, Prim) and cur.op == "select" and len(cur.args) == 3:
      cond, t_br, f_br = cur.args
      cond_r = _resolve_local(cond, vals)
      if (
        isinstance(cond_r, Prim)
        and cond_r.op == "lt"
        and len(cond_r.args) == 2
        and isinstance(cond_r.args[1], Const)
        and int(cond_r.args[1].value) == 0
        and _is_identity_row_index(cond_r.args[0], row_var, m_dim, vals, facts, _depth + 1)
        and _is_identity_row_index(f_br, row_var, m_dim, vals, facts, _depth + 1)
      ):
        t_r = _resolve_local(t_br, vals)
        if isinstance(t_r, Prim) and t_r.op == "add" and len(t_r.args) == 2:
          ta0, ta1 = t_r.args
          if (_is_identity_row_index(ta0, row_var, m_dim, vals, facts, _depth + 1) and facts.same_expr(ta1, m_dim)) or (
            _is_identity_row_index(ta1, row_var, m_dim, vals, facts, _depth + 1) and facts.same_expr(ta0, m_dim)
          ):
            return True
      return False
    return False


def _match_cce_picked_map(
  s: Stmt,
  z_buf: Var,
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
  allow_dim_eq_check: bool = False,
) -> tuple[Var, list[Stmt], Expr] | None:
  """Match ``IndexMap(M,)`` doing ``picked_buf[i] = z_buf[i, idx_j]``."""
  if not isinstance(s, IndexMap) or s.ordered or len(s.shape) != 1 or s.scope.owned:
    return None
  if not allow_dim_eq_check and not facts.same_shape(s.shape, (m_dim,)):
    return None
  body = [t for t in s.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  stores = [t for t in body if isinstance(t, Store)]
  if len(stores) != 1 or any(not isinstance(t, (Assign, Store, Check)) for t in body):
    return None
  st = stores[0]
  if st.atomic is not None:
    return None
  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  if not f_facts.same_expr(st.index, s.index[0]):
    return None
  ov = _resolve_local(st.value, vals)
  if not (isinstance(ov, Load) and ov.buf is z_buf):
    return None
  if isinstance(ov.index, Prim) and ov.index.op == "add" and len(ov.index.args) == 2:
    p0, p1 = ov.index.args
    if isinstance(p0, Prim) and p0.op == "mul" and len(p0.args) == 2 and f_facts.same_expr(p0.args[1], n_dim):
      if _is_identity_row_index(p0.args[0], s.index[0], m_dim, vals, f_facts):
        prefix = [t for t in body if isinstance(t, (Assign, Check))]
        return st.buf, prefix, p1
  return None


def _replace_buf_load(e: Expr, target_buf: Var, repl: Expr) -> Expr:
  if isinstance(e, Load) and e.buf is target_buf:
    return repl
  if isinstance(e, Prim):
    new_args = tuple(_replace_buf_load(a, target_buf, repl) for a in e.args)
    return e if all(a is b for a, b in zip(new_args, e.args)) else Prim(e.op, new_args, e.type)
  if isinstance(e, ir.Cast):
    na = _replace_buf_load(e.arg, target_buf, repl)
    return e if na is e.arg else ir.Cast(na, e.type)
  return e


def _match_cce_picked_reduce(
  s: Stmt,
  z_buf: Var,
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
  forbidden_bufs: set[int],
) -> tuple[int, Var, list[Stmt], Expr] | None:
  """Match ``IndexReduce(M,)`` whose body contains a single ``z_buf[i, idx_j]``
  load (produced when vertical fusion merges ``picked = z[arange(M), tgt]`` into
  a downstream reduction such as ``sum(picked - log(s_exp))``)."""
  if not isinstance(s, IndexReduce) or len(s.shape) != 1 or s.where is not None or s.pre or s.scope.owned:
    return None
  if not facts.same_shape(s.shape, (m_dim,)):
    return None
  if _buf_read_counts([s], {z_buf.uid})[z_buf.uid] != 1:
    return None
  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  load_pos: int | None = None
  load_var: Var | None = None
  load_expr: Load | None = None
  for idx, t in enumerate(s.body):
    if isinstance(t, (ir.Comment, ReleaseScope)):
      continue
    if not isinstance(t, (Assign, Check)):
      return None
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      hit = next((n for n in ir.walk_expr(t.value) if isinstance(n, Load) and n.buf is z_buf), None)
      if hit is not None:
        load_pos = idx
        load_var = t.var
        load_expr = hit
        break
      vals[t.var.uid] = t.value
  if load_pos is None or load_var is None or load_expr is None:
    return None
  if not (isinstance(load_expr.index, Prim) and load_expr.index.op == "add" and len(load_expr.index.args) == 2):
    return None
  p0, p1 = load_expr.index.args
  if not (isinstance(p0, Prim) and p0.op == "mul" and len(p0.args) == 2 and f_facts.same_expr(p0.args[1], n_dim)):
    return None
  if not _is_identity_row_index(p0.args[0], s.index[0], m_dim, vals, f_facts):
    return None
  need_uids: set[int] = {v.uid for v in ir.walk_expr(p0.args[0]) if isinstance(v, Var)} | {
    v.uid for v in ir.walk_expr(p1) if isinstance(v, Var)
  }
  rev_prefix: list[Stmt] = []
  for t in reversed(s.body[:load_pos]):
    if isinstance(t, Assign) and t.var.uid in need_uids:
      rev_prefix.append(t)
      need_uids.update(v.uid for v in ir.walk_expr(t.value) if isinstance(v, Var))
    elif isinstance(t, Check):
      c_uids = {v.uid for e in ir.stmt_exprs(t) for v in ir.walk_expr(e) if isinstance(v, Var)}
      if c_uids & need_uids:
        rev_prefix.append(t)
        need_uids.update(c_uids)
  prefix = list(reversed(rev_prefix))
  if any(v > 0 for v in _buf_read_counts(prefix, forbidden_bufs).values()):
    return None
  return load_pos, load_var, prefix, p1


def _match_cce_gather_only_out_map(
  s: Stmt,
  z_buf: Var,
  s_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
) -> tuple[Var, list[Stmt], Expr] | None:
  """Match ``IndexMap(M,)`` doing ``out[i] = z_buf[i, idx_j] - log(s_buf[i])``
  when ``s_buf = sum(exp(z_buf))`` was kept in a separate buffer for AD backward."""
  if len(batch_shape) != 0 or not isinstance(s, IndexMap) or s.ordered or len(s.shape) != 1 or s.scope.owned:
    return None
  if not facts.same_shape(s.shape, (m_dim,)):
    return None
  body = [t for t in s.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  stores = [t for t in body if isinstance(t, Store)]
  if len(stores) != 1 or any(not isinstance(t, (Assign, Store, Check)) for t in body):
    return None
  st = stores[0]
  if st.atomic is not None:
    return None
  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  if not f_facts.same_expr(st.index, s.index[0]):
    return None
  ov = _resolve_local(st.value, vals)
  if not (isinstance(ov, Prim) and ov.op == "sub" and len(ov.args) == 2):
    return None
  lhs, rhs = ov.args
  if not (
    isinstance(rhs, Prim)
    and rhs.op == "log"
    and len(rhs.args) == 1
    and isinstance(rhs.args[0], Load)
    and rhs.args[0].buf is s_buf
    and f_facts.same_expr(rhs.args[0].index, s.index[0])
  ):
    return None
  if not (isinstance(lhs, Load) and lhs.buf is z_buf):
    return None
  if isinstance(lhs.index, Prim) and lhs.index.op == "add" and len(lhs.index.args) == 2:
    p0, p1 = lhs.index.args
    if isinstance(p0, Prim) and p0.op == "mul" and len(p0.args) == 2 and f_facts.same_expr(p0.args[1], n_dim):
      if _is_identity_row_index(p0.args[0], s.index[0], m_dim, vals, f_facts):
        prefix = [t for t in body if isinstance(t, (Assign, Check))]
        return st.buf, prefix, p1
  return None


def _match_value_contraction(
  s: Stmt,
  p_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  elt: ScalarType,
  facts: IndexFacts,
) -> tuple[Var, Expr, TileStage, tuple[Var, ...]] | None:
  """Match ``IndexMap(*batch, M, D)`` doing ``O[b.., i, d] = reduce_j P[b.., i, j] * V[b.., j, d]``.
  Returns ``(out_buf, d_dim, v_stage, o_batch_index)``."""
  if not isinstance(s, IndexMap) or s.ordered or len(s.shape) != len(batch_shape) + 2 or s.scope.owned:
    return None
  if not facts.same_shape(s.shape[:-1], (*batch_shape, m_dim)):
    return None
  body = [t for t in s.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  reds = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  if len(reds) != 1:
    return None
  r_pos = reds[0]
  red = body[r_pos]
  assert isinstance(red, IndexReduce)
  if len(red.shape) != 1 or not facts.same_expr(red.shape[0], n_dim) or len(red.folds) != 1 or red.where is not None:
    return None
  fold = red.folds[0]
  if (
    fold.op != "add"
    or fold.combine
    or fold.carries
    or fold.a.type is not elt
    or not (isinstance(fold.init, Const) and float(fold.init.value) == 0.0)
  ):
    return None
  before = body[:r_pos]
  after = body[r_pos + 1 :]
  if any(not isinstance(t, (Assign, ir.Comment)) for t in before + red.body):
    return None
  stores = [t for t in after if isinstance(t, Store)]
  if len(stores) != 1 or any(not isinstance(t, (Assign, Store, ir.Comment)) for t in after):
    return None
  st = stores[0]
  if st.atomic is not None or st.buf.type.elt is not elt:
    return None

  local_facts = facts.fork()
  all_assigns = [t for t in before + red.body + after if isinstance(t, Assign)]
  assign_map = {t.var.uid: t for t in all_assigns}
  order_map = {t.var.uid: k for k, t in enumerate(all_assigns)}
  vals = {t.var.uid: t.value for t in all_assigns}
  for t in all_assigns:
    local_facts.record_stmt(t)
  expected_o = row_major_index(s.index, s.shape)
  if not local_facts.same_expr(st.index, expected_o) or _resolve_local(st.value, vals) is not fold.result:
    return None

  fv = _resolve_local(fold.value, vals)
  if not (isinstance(fv, Prim) and fv.op == "mul" and len(fv.args) == 2):
    return None
  i_var, d_var = s.index[-2], s.index[-1]
  j_var = red.index[0]
  expected_p = row_major_index((*s.index[:-1], j_var), (*batch_shape, m_dim, n_dim))
  a, b = fv.args
  if isinstance(a, Load) and a.buf is p_buf and local_facts.same_expr(a.index, expected_p):
    v_expr = b
  elif isinstance(b, Load) and b.buf is p_buf and local_facts.same_expr(b.index, expected_p):
    v_expr = a
  else:
    return None

  if not is_pure_expr(v_expr) or _expr_uses_uids(v_expr, {i_var.uid}):
    return None
  d_dim = s.shape[-1]
  v_stage = _build_stage(v_expr, (j_var, d_var), (n_dim, d_dim), assign_map, order_map, "v")
  return st.buf, d_dim, v_stage, s.index[:-2]


def _derive_law5_guards(
  mask_cond: Expr | None,
  i_var: Var,
  j_var: Var,
  facts: IndexFacts,
  bm: int = 32,
  bn: int = 32,
) -> tuple[Expr | None, Expr | None, tuple[Var, Var] | None]:
  """Run Law 5 affine tile-interval analysis on symbolic ``mask_cond(i, j)``."""
  if mask_cond is None:
    return None, None, None
  i0 = Var("parakeet_ti0", I)
  j0 = Var("parakeet_tj0", I)
  iv_map = {
    i_var.uid: TileInterval(i0, iadd(i0, Const(bm - 1, I))),
    j_var.uid: TileInterval(j0, iadd(j0, Const(bn - 1, I))),
  }
  af, at = tile_predicate_guards(mask_cond, iv_map, facts)
  af_out = None if (isinstance(af, Const) and not af.value) else af
  at_out = None if (isinstance(at, Const) and not at.value) else at
  if af_out is None and at_out is None:
    return None, None, None
  return af_out, at_out, (i0, j0)


def _stage_uses_var(st: TileStage, uid: int) -> bool:
  for s in ir.walk_stmts(st.body):
    for e in ir.stmt_exprs(s):
      if _expr_uses_uids(e, {uid}):
        return True
  return _expr_uses_uids(st.value, {uid})


def _maybe_fold_gqa_group(
  sc: _ScoreContraction,
  v_stage: TileStage,
  v_batch: tuple[Var, ...],
) -> tuple[_ScoreContraction, TileStage, tuple[Var, ...], list[Stmt]]:
  """Law 3 (GQA / Shared-KV Head-Group Tiling):

  When the trailing batch axis ``g`` of ``Q`` (extent ``G``) does not appear in
  ``K`` or ``V`` (e.g. Grouped-Query Attention ``Q: (B, H_kv, G, T_q, D)``,
  ``K, V: (B, H_kv, 1, T_kv, D)``), fold ``g`` into the query row axis::

      i_eff = g * M + i    (extent G * M)

  so a single SRAM load of ``K`` and ``V`` serves all ``G`` query heads
  simultaneously (cutting KV cache HBM traffic by ``G``).  Row-major layouts of
  ``O``, ``m``, and ``l`` are bit-for-bit unchanged.
  """
  if not sc.batch_shape or len(v_batch) != len(sc.batch_index):
    return sc, v_stage, v_batch, []
  if sc.bias_stage is not None or sc.ipa_xq_stage is not None:
    return sc, v_stage, v_batch, []
  # Keep Law 5 causal/sliding-window interval pruning intact when masked with symbolic M > 1
  if sc.mask_cond is not None or sc.mask_buf is not None:
    if not (isinstance(sc.m_dim, Const) and int(sc.m_dim.value) == 1):
      return sc, v_stage, v_batch, []
  g_var = sc.batch_index[-1]
  g_dim = sc.batch_shape[-1]
  vg_var = v_batch[-1]
  if not _stage_uses_var(sc.q_stage, g_var.uid):
    return sc, v_stage, v_batch, []
  if _stage_uses_var(sc.k_stage, g_var.uid) or _stage_uses_var(v_stage, vg_var.uid):
    return sc, v_stage, v_batch, []
  if sc.mask_cond is not None and _expr_uses_uids(sc.mask_cond, {g_var.uid}):
    return sc, v_stage, v_batch, []
  if sc.mask_index is not None and _expr_uses_uids(sc.mask_index, {g_var.uid}):
    return sc, v_stage, v_batch, []

  m_eff_v = Var("gqa_meff", I)
  prelude: list[Stmt] = [Assign(m_eff_v, imul(g_dim, sc.m_dim))]
  i_eff = Var("gqa_ieff", I)
  k_new = Var("gqa_k", I)
  g_loc = Var("gqa_g", I)
  i_loc = Var("gqa_i", I)
  q_cl = Cloner({g_var.uid: g_loc, sc.q_stage.index[0].uid: i_loc, sc.q_stage.index[1].uid: k_new})
  q_body: list[Stmt] = [
    Assign(g_loc, idiv(i_eff, sc.m_dim)),
    Assign(i_loc, imod(i_eff, sc.m_dim)),
    *(q_cl.stmt(t) for t in sc.q_stage.body),
  ]
  q_folded = TileStage(
    buf=Var("gqa_qbuf", sc.q_stage.buf.type),
    shape=(m_eff_v, sc.k_dim),
    index=(i_eff, k_new),
    body=q_body,
    value=q_cl.expr(sc.q_stage.value),
    scope=Scope("stage"),
  )
  # Mask uses i = 0 when M == 1
  mask_cond = sc.mask_cond
  mask_index = sc.mask_index
  if mask_cond is not None:
    mask_cond = Cloner({sc.i_var.uid: ZERO}).expr(mask_cond)
  if mask_index is not None:
    mask_index = Cloner({sc.i_var.uid: ZERO}).expr(mask_index)

  sc_folded = _ScoreContraction(
    stmt_idx=sc.stmt_idx,
    stmt=sc.stmt,
    out_buf=sc.out_buf,
    elt=sc.elt,
    batch_shape=sc.batch_shape[:-1],
    batch_index=sc.batch_index[:-1],
    m_dim=m_eff_v,
    n_dim=sc.n_dim,
    k_dim=sc.k_dim,
    i_var=sc.i_var,
    j_var=sc.j_var,
    q_stage=q_folded,
    k_stage=sc.k_stage,
    score_op=sc.score_op,
    score_scale=sc.score_scale,
    mask_cond=mask_cond,
    mask_buf=sc.mask_buf,
    mask_index=mask_index,
    mask_fill=sc.mask_fill,
    pre_checks=sc.pre_checks,
  )
  return sc_folded, v_stage, v_batch[:-1], prelude


def _unwrap_copy_stage(
  stage: TileStage,
  batch_vars: tuple[Var, ...],
  hoist_stmts: list[Stmt],
  binfo: BufferInfo,
  facts: IndexFacts,
) -> tuple[TileStage, int | None, Stmt | None]:
  """If ``stage`` reads from a single-use local buffer produced by a pure copy/transpose
  ``IndexMap`` in ``hoist_stmts`` (e.g. a 2D matmul ``bt`` transpose copy inside ``par.map``),
  inline the source load directly into ``stage`` so the copy buffer and kernel can be eliminated."""
  if len(stage.index) != 2:
    return stage, None, None
  if any(not isinstance(t, (Assign, ir.Comment)) for t in stage.body):
    return stage, None, None
  vals = {t.var.uid: t.value for t in stage.body if isinstance(t, Assign)}
  val = _resolve_local(stage.value, vals)
  if not isinstance(val, Load):
    return stage, None, None
  buf = val.buf
  if buf.uid not in binfo.local_allocs or buf.uid in binfo.escapes or binfo.readers.get(buf.uid, 0) != 1:
    return stage, None, None
  idx_expr = _resolve_local(val.index, vals)
  if _buf_reads_any(idx_expr, {buf.uid}):
    return stage, None, None

  sf = facts.fork()
  for t in stage.body:
    sf.record_stmt(t)

  for st in hoist_stmts:
    if not isinstance(st, IndexMap) or st.ordered or st.scope.owned:
      continue
    if len(st.shape) != len(batch_vars) + 2:
      continue
    body = [t for t in st.body if not isinstance(t, (ir.Comment, ReleaseScope))]
    stores = [t for t in body if isinstance(t, Store)]
    if len(stores) != 1 or any(not isinstance(t, (Assign, Store)) for t in body):
      continue
    cp_st = stores[0]
    if cp_st.buf.uid != buf.uid or cp_st.atomic is not None:
      continue
    cp_assigns = [t for t in body if isinstance(t, Assign)]
    cp_vals = {t.var.uid: t.value for t in cp_assigns}
    cp_facts = sf.fork()
    for t in cp_assigns:
      cp_facts.record_stmt(t)
    cp_store_idx = _resolve_local(cp_st.index, cp_vals)
    if not cp_facts.same_expr(cp_store_idx, row_major_index(st.index, st.shape)):
      continue
    if not is_pure_expr(cp_st.value):
      continue
    if any(not is_pure_expr(t.value) for t in cp_assigns):
      continue
    # Match idx_expr against identity (*batch, r, c) or last-2-axis transpose (*batch, c, r)
    r_v, c_v = stage.index
    matched_coords: tuple[Expr, ...] | None = None
    for cand in ((*batch_vars, r_v, c_v), (*batch_vars, c_v, r_v)):
      if sf.same_expr(idx_expr, row_major_index(cand, st.shape)):
        matched_coords = cand
        break
    if matched_coords is None:
      continue
    cl = Cloner({v.uid: c for v, c in zip(st.index, matched_coords)})
    for v in defined(cp_assigns).values():
      cl.var(v)
    new_body = [cl.stmt(t) for t in cp_assigns]
    new_val = cl.expr(cp_st.value)
    new_stage = TileStage(stage.buf, stage.shape, stage.index, new_body, new_val, Scope("stage"))
    return new_stage, buf.uid, st
  return stage, None, None


def _buf_reads_any(e: Expr, uids: set[int]) -> bool:
  if isinstance(e, Load):
    if e.buf.uid in uids:
      return True
    return _buf_reads_any(e.index, uids)
  for child in ir.children(e):
    if isinstance(child, Expr) and _buf_reads_any(child, uids):
      return True
  return False


def _extract_dense_batched_blas(
  stage: TileStage,
  batch_vars: tuple[Var, ...],
  facts: IndexFacts,
  *,
  transpose_semantic: bool,
) -> tuple[Var, Expr, tuple[Expr, ...], Expr, int] | None:
  """Extract ``(buf, base_off, batch_strides, ld, trans)`` for a pure dense batched 2D matrix load stage."""
  if len(stage.index) != 2:
    return None
  if any(not isinstance(t, (Assign, ir.Comment)) for t in stage.body):
    return None
  vals = {t.var.uid: t.value for t in stage.body if isinstance(t, Assign)}
  val = _resolve_local(stage.value, vals)
  if not isinstance(val, Load) or val.buf.type.elt.name not in ("float32", "float64"):
    return None
  r_v, c_v = stage.index
  all_idx = (*batch_vars, r_v, c_v)
  idx_uids = {v.uid for v in all_idx}
  sf = facts.fork()
  for t in stage.body:
    sf.record_stmt(t)
  idx = _resolve_local(val.index, vals)
  sr_e = _symbolic_linear_coeff(idx, r_v, sf)
  sc_e = _symbolic_linear_coeff(idx, c_v, sf)
  if sr_e is None or sc_e is None or sr_e is ZERO or sc_e is ZERO:
    return None
  if _expr_uses_uids(sr_e, idx_uids) or _expr_uses_uids(sc_e, idx_uids):
    return None
  b_strides: list[Expr] = []
  for bv in batch_vars:
    bs = _symbolic_linear_coeff(idx, bv, sf)
    if bs is None or _expr_uses_uids(bs, idx_uids):
      return None
    b_strides.append(bs)
  base = Cloner({v.uid: ZERO for v in all_idx}).expr(idx)
  if _expr_uses_uids(base, idx_uids):
    return None
  recon: Expr = base
  for bv, bs in zip(batch_vars, b_strides):
    if not (isinstance(bs, Const) and bs.value == 0):
      recon = ops.iadd(recon, ops.imul(bv, bs))
  recon = ops.iadd(recon, ops.iadd(ops.imul(r_v, sr_e), ops.imul(c_v, sc_e)))
  if not sf.same_expr(idx, recon):
    return None
  r_unit = sf.same_expr(sr_e, ONE)
  c_unit = sf.same_expr(sc_e, ONE)
  if not transpose_semantic:
    if c_unit:
      return val.buf, base, tuple(b_strides), sr_e, 0
    if r_unit:
      return val.buf, base, tuple(b_strides), sc_e, 1
  else:
    if r_unit:
      return val.buf, base, tuple(b_strides), sc_e, 0
    if c_unit:
      return val.buf, base, tuple(b_strides), sr_e, 1
  return None


def _ld_is_valid_static(ld: Expr, min_cols: Expr, facts: IndexFacts) -> bool:
  """Return True when ``ld`` is statically known to be a non-negative stride ``>= min_cols``."""
  if facts.same_expr(ld, min_cols):
    return True
  if isinstance(ld, Const) and isinstance(ld.value, int) and ld.value > 0:
    if isinstance(min_cols, Const) and isinstance(min_cols.value, int):
      return ld.value >= min_cols.value
  if isinstance(ld, Prim) and ld.op == "mul" and len(ld.args) == 2:
    a, b = ld.args
    if facts.same_expr(a, min_cols) and isinstance(b, Const) and isinstance(b.value, int) and b.value >= 1:
      return True
    if facts.same_expr(b, min_cols) and isinstance(a, Const) and isinstance(a.value, int) and a.value >= 1:
      return True
  return False


def _attach_cpu_flash_dense_aux(
  aux_exprs: dict[str, Expr],
  q_st: TileStage,
  k_st: TileStage,
  v_st: TileStage,
  b_vars: tuple[Var, ...],
  elt: ScalarType,
  facts: IndexFacts,
  *,
  cpu_blas: bool,
) -> bool:
  """Extract dense batched 2D matrix descriptors for CPU tiled ``flash_monoid`` lowering."""
  qb = _extract_dense_batched_blas(q_st, b_vars, facts, transpose_semantic=False)
  kb = _extract_dense_batched_blas(k_st, b_vars, facts, transpose_semantic=True)
  vb = _extract_dense_batched_blas(v_st, b_vars, facts, transpose_semantic=False)
  if qb is None or kb is None or vb is None:
    return False
  q_buf, q_off, q_bs, q_ld, q_ta = qb
  k_buf, k_off, k_bs, k_ld, k_tb = kb
  v_buf, v_off, v_bs, v_ld, v_tb = vb
  if q_buf.type.elt is not elt or k_buf.type.elt is not elt or v_buf.type.elt is not elt:
    return False
  aux_exprs["_cpu_tiled"] = Const(1, I)
  if cpu_blas:
    aux_exprs["_cpu_blas"] = Const(1, I)
  aux_exprs["_q_buf"] = q_buf
  aux_exprs["_q_off"] = q_off
  aux_exprs["_q_ld"] = q_ld
  aux_exprs["_q_ta"] = Const(q_ta, I)
  aux_exprs["_k_buf"] = k_buf
  aux_exprs["_k_off"] = k_off
  aux_exprs["_k_ld"] = k_ld
  aux_exprs["_k_tb"] = Const(k_tb, I)
  aux_exprs["_v_buf"] = v_buf
  aux_exprs["_v_off"] = v_off
  aux_exprs["_v_ld"] = v_ld
  aux_exprs["_v_tb"] = Const(v_tb, I)
  for bi, (qs, ks, vs) in enumerate(zip(q_bs, k_bs, v_bs)):
    aux_exprs[f"_q_bs_{bi}"] = qs
    aux_exprs[f"_k_bs_{bi}"] = ks
    aux_exprs[f"_v_bs_{bi}"] = vs
  return True


def _attach_cpu_lse_dense_aux(
  aux_exprs: dict[str, Expr],
  h_st: TileStage,
  w_st: TileStage,
  elt: ScalarType,
  facts: IndexFacts,
  *,
  cpu_blas: bool,
) -> bool:
  """Extract dense 2D matrix descriptors for CPU tiled ``monoid_lse`` lowering."""
  ha = _extract_dense_2d_blas(h_st, facts, transpose_semantic=False)
  wb = _extract_dense_2d_blas(w_st, facts, transpose_semantic=True)
  if ha is None or wb is None:
    return False
  a_buf, a_off, lda, ta = ha
  b_buf, b_off, ldb, tb = wb
  if a_buf.type.elt is not elt or b_buf.type.elt is not elt:
    return False
  aux_exprs["_cpu_tiled"] = Const(1, I)
  if cpu_blas:
    aux_exprs["_cpu_blas"] = Const(1, I)
  aux_exprs["_a_buf"] = a_buf
  aux_exprs["_a_off"] = a_off
  aux_exprs["_lda"] = lda
  aux_exprs["_ta"] = Const(ta, I)
  aux_exprs["_b_buf"] = b_buf
  aux_exprs["_b_off"] = b_off
  aux_exprs["_ldb"] = ldb
  aux_exprs["_tb"] = Const(tb, I)
  return True


def _build_flash_monoid_tile(
  sc: _ScoreContraction,
  o_buf: Var,
  d_dim: Expr,
  v_stage: TileStage,
  v_batch: tuple[Var, ...],
  m_buf: Var | None,
  l_buf: Var | None,
  lse_buf: Var | None,
  facts: IndexFacts,
  *,
  cpu_blas: bool = False,
  cpu_tiled: bool = False,
) -> IndexTile:
  """Build ONE :class:`IndexTile` with 1-pass rescaled ``(m, l, O)`` monoid
  CPU fallback AND :class:`MonoidalTilePlan` (``kind="flash_monoid"``) for GPU."""
  elt = sc.elt
  shape = (*sc.batch_shape, sc.m_dim)
  tile_shape: tuple[Expr | None, ...] = (ONE,) * len(shape)
  origin = tuple(Var("fo", I) for _ in shape)
  extent = tuple(Var("fe", I) for _ in shape)
  b_vars = origin[:-1]
  i_var = origin[-1]

  # Rebind q, k, v stages (and optional bias / IPA stages + mask expr) onto origin batch vars
  q_st = _rebind_stage_batch(sc.q_stage, sc.batch_index, b_vars)
  k_st = _rebind_stage_batch(sc.k_stage, sc.batch_index, b_vars)
  v_st = _rebind_stage_batch(v_stage, v_batch, b_vars)
  bias_st = None if sc.bias_stage is None else _rebind_stage_batch(sc.bias_stage, sc.batch_index, b_vars)
  xq_st = None if sc.ipa_xq_stage is None else _rebind_stage_batch(sc.ipa_xq_stage, sc.batch_index, b_vars)
  xk_st = None if sc.ipa_xk_stage is None else _rebind_stage_batch(sc.ipa_xk_stage, sc.batch_index, b_vars)

  # Rebind mask_cond / mask_index to fresh (i_m, j_m) and b_vars
  i_m, j_m = Var("mi", I), Var("mj", I)
  m_subst = {a.uid: b for a, b in zip(sc.batch_index, b_vars)}
  m_subst[sc.i_var.uid] = i_m
  m_subst[sc.j_var.uid] = j_m
  m_cl = Cloner(m_subst)
  mask_cond = None if sc.mask_cond is None else m_cl.expr(sc.mask_cond)
  mask_index = None if sc.mask_index is None else m_cl.expr(sc.mask_index)

  tile_false_g, tile_true_g, tile_ov = _derive_law5_guards(mask_cond, i_m, j_m, facts)

  # --- CPU fallback body: 1-pass O(D) rescaled monoid over j in [0, N) ---
  body: list[Stmt] = []
  scope = Scope("loop")
  row_flat = row_major_index((*b_vars, i_var), (*sc.batch_shape, sc.m_dim))
  o_row_base = Var("o_base", I)
  body.append(Assign(o_row_base, imul(row_flat, d_dim)))

  # Zero-init O row
  d0 = Var("d0", I)
  zero_c = Const(0.0, elt)
  one_c = Const(1.0, elt)
  body.append(ForRange(d0, ZERO, d_dim, ONE, [Store(o_buf, iadd(o_row_base, d0), zero_c)], Scope("loop"), simd=True))

  m_acc = Var("fm_acc", elt)
  l_acc = Var("fl_acc", elt)
  body.append(Assign(m_acc, Const(float("-inf"), elt)))
  body.append(Assign(l_acc, zero_c))

  # Loop over j in [0, N)
  j_lp = Var("fj", I)
  j_blk: list[Stmt] = []
  # Optional mask short-circuit on CPU when mask_fill is -inf? No, preserve exact fill semantics (e.g. -1e9)!
  k_lp = Var("fk", I)
  s_acc = Var("fs_acc", elt)
  j_blk.append(Assign(s_acc, zero_c))
  k_blk: list[Stmt] = []
  qv = _inline_stage(q_st, (i_var, k_lp), k_blk)
  kv = _inline_stage(k_st, (j_lp, k_lp), k_blk)
  if sc.score_op == "sqdist":
    diff = Var("fdiff", elt)
    k_blk.append(Assign(diff, ops.prim("sub", (qv, kv), elt)))
    term: Expr = ops.prim("mul", (diff, diff), elt)
  else:
    term = ops.prim("mul", (qv, kv), elt)
  k_blk.append(Assign(s_acc, ops.prim("add", (s_acc, term), elt)))
  j_blk.append(ForRange(k_lp, ZERO, sc.k_dim, ONE, k_blk, Scope("loop"), simd=True, reduction=("add", [s_acc])))

  s_val: Expr = s_acc
  if sc.score_scale is not None:
    s_val = ops.prim("mul", (s_val, cast(sc.score_scale, elt)), elt)
  if xq_st is not None and xk_st is not None and sc.ipa_c_dim is not None and sc.ipa_gamma is not None:
    c_lp = Var("fc", I)
    sq_acc = Var("fsq_acc", elt)
    j_blk.append(Assign(sq_acc, zero_c))
    c_blk: list[Stmt] = []
    xqv = _inline_stage(xq_st, (i_var, c_lp), c_blk)
    xkv = _inline_stage(xk_st, (j_lp, c_lp), c_blk)
    cdf = Var("fcdf", elt)
    c_blk.append(Assign(cdf, ops.prim("sub", (xqv, xkv), elt)))
    c_blk.append(Assign(sq_acc, ops.prim("add", (sq_acc, ops.prim("mul", (cdf, cdf), elt)), elt)))
    j_blk.append(ForRange(c_lp, ZERO, sc.ipa_c_dim, ONE, c_blk, Scope("loop"), simd=True, reduction=("add", [sq_acc])))
    s_val = ops.prim("sub", (s_val, ops.prim("mul", (cast(sc.ipa_gamma, elt), sq_acc), elt)), elt)
  if bias_st is not None:
    bv = _inline_stage(bias_st, (i_var, j_lp), j_blk)
    s_val = ops.prim("add", (s_val, cast(bv, elt)), elt)
  if sc.mask_fill is not None and (mask_cond is not None or sc.mask_buf is not None):
    c_cl = Cloner({i_m.uid: i_var, j_m.uid: j_lp})
    if sc.mask_buf is not None and mask_index is not None:
      cond_at: Expr = Load(sc.mask_buf, c_cl.expr(mask_index))
    else:
      assert mask_cond is not None
      cond_at = c_cl.expr(mask_cond)
    s_val = ops.select(cond_at, s_val, cast(sc.mask_fill, elt))
  s_cur = Var("fs_cur", elt)
  j_blk.append(Assign(s_cur, s_val))

  # Online rescaled monoid update: (m, l, O) (+) (s_cur, 1, V[j])
  m_new = Var("fm_new", elt)
  alpha = Var("falpha", elt)
  beta = Var("fbeta", elt)
  is_first = cmp("eq", j_lp, ZERO)
  j_blk.append(Assign(m_new, ops.select(is_first, s_cur, ops.prim("max", (m_acc, s_cur), elt))))
  j_blk.append(
    Assign(alpha, ops.select(is_first, zero_c, ops.prim("exp", (ops.prim("sub", (m_acc, m_new), elt),), elt)))
  )
  j_blk.append(Assign(beta, ops.select(is_first, one_c, ops.prim("exp", (ops.prim("sub", (s_cur, m_new), elt),), elt))))
  j_blk.append(Assign(l_acc, ops.prim("add", (ops.prim("mul", (l_acc, alpha), elt), beta), elt)))
  j_blk.append(Assign(m_acc, m_new))

  d_lp = Var("fd", I)
  d_blk: list[Stmt] = []
  vv = _inline_stage(v_st, (j_lp, d_lp), d_blk)
  o_pos = iadd(o_row_base, d_lp)
  d_blk.append(
    Store(
      o_buf,
      o_pos,
      ops.prim("add", (ops.prim("mul", (Load(o_buf, o_pos), alpha), elt), ops.prim("mul", (beta, vv), elt)), elt),
    )
  )
  j_blk.append(ForRange(d_lp, ZERO, d_dim, ONE, d_blk, Scope("loop"), simd=True))
  body.append(ForRange(j_lp, ZERO, sc.n_dim, ONE, j_blk, Scope("loop")))

  # Final normalize: O /= l_acc, and optionally store m / l / lse
  inv_l = Var("finv_l", elt)
  body.append(Assign(inv_l, ops.prim("div", (one_c, l_acc), elt)))
  d_end = Var("fd_end", I)
  end_pos = iadd(o_row_base, d_end)
  body.append(
    ForRange(
      d_end,
      ZERO,
      d_dim,
      ONE,
      [Store(o_buf, end_pos, ops.prim("mul", (Load(o_buf, end_pos), inv_l), elt))],
      Scope("loop"),
      simd=True,
    )
  )
  out_bufs: dict[str, Var] = {"o": o_buf}
  if m_buf is not None:
    body.append(Store(m_buf, row_flat, m_acc))
    out_bufs["m"] = m_buf
  if l_buf is not None:
    body.append(Store(l_buf, row_flat, l_acc))
    out_bufs["l"] = l_buf
  if lse_buf is not None:
    body.append(Store(lse_buf, row_flat, ops.prim("add", (m_acc, ops.prim("log", (l_acc,), elt)), elt)))
    out_bufs["lse"] = lse_buf
  body.append(ReleaseScope(scope))

  stages: dict[str, TileStage] = {"q": q_st, "k": k_st, "v": v_st}
  aux_exprs: dict[str, Expr] = {}
  if bias_st is not None:
    stages["bias"] = bias_st
  if xq_st is not None and xk_st is not None and sc.ipa_c_dim is not None and sc.ipa_gamma is not None:
    stages["xq"] = xq_st
    stages["xk"] = xk_st
    aux_exprs["ipa_gamma"] = cast(sc.ipa_gamma, elt)
    aux_exprs["ipa_c_dim"] = sc.ipa_c_dim
  if (
    (cpu_blas or cpu_tiled)
    and elt.name in ("float32", "float64")
    and sc.score_op in ("dot", "sqdist")
    and xq_st is None
  ):
    _attach_cpu_flash_dense_aux(aux_exprs, q_st, k_st, v_st, b_vars, elt, facts, cpu_blas=cpu_blas)

  plan = MonoidalTilePlan(
    kind="flash_monoid",
    elt=elt,
    batch_shape=sc.batch_shape,
    batch_index=b_vars,
    m_dim=sc.m_dim,
    n_dim=sc.n_dim,
    k_dim=sc.k_dim,
    d_dim=d_dim,
    stages=stages,
    score_op=sc.score_op,
    score_scale=sc.score_scale,
    mask_cond=mask_cond,
    mask_index_vars=(i_m, j_m),
    mask_buf=sc.mask_buf,
    mask_index=mask_index,
    mask_fill=sc.mask_fill,
    tile_false_guard=tile_false_g,
    tile_true_guard=tile_true_g,
    tile_origin_vars=tile_ov,
    out_bufs=out_bufs,
    aux_exprs=aux_exprs,
    split_k=True,
  )
  return IndexTile(
    shape=shape,
    tile_shape=tile_shape,
    origin=origin,
    extent=extent,
    stages=[],
    body=body,
    scope=scope,
    level="shared",
    parallel=sc.stmt.parallel,
    loc=sc.stmt.loc,
    monoidal_tile=plan,
  )


def _maybe_wrap_flash_decoding(
  sc: _ScoreContraction,
  o_buf: Var,
  d_dim: Expr,
  v_stage: TileStage,
  v_batch: tuple[Var, ...],
  m_buf: Var | None,
  l_buf: Var | None,
  single_tile: IndexTile,
  facts: IndexFacts,
  owner: Scope,
  target,
) -> list[Stmt]:
  """FlashDecoding (Law 1 associativity): when ``target`` is a GPU and the query
  grid is small (e.g. autoregressive decode ``M <= 16``, ``N >= 128``), split
  ``N`` across ``S`` parallel blocks computing partial ``(m_p, l_p, O_p)`` and
  combine them via the exact same rescaled monoid ``(+)``."""
  if target is None or not target.is_gpu or sc.bias_stage is not None or sc.ipa_xq_stage is not None:
    return [single_tile]
  sm_count = max(int(getattr(target, "num_compute_units", 0)), 4)
  elt = sc.elt
  zero_c = Const(0.0, elt)
  one_c = Const(1.0, elt)

  # Guard: M > 0 and M <= 16 and N >= 128 and batch * ceil(M/32) < sm_count
  batch_prod = iprod(sc.batch_shape) if sc.batch_shape else ONE
  cond = ops.prim(
    "and",
    (
      ops.prim(
        "and",
        (cmp("gt", sc.m_dim, ZERO), cmp("le", sc.m_dim, Const(16, I))),
        Bool,
      ),
      ops.prim(
        "and",
        (cmp("ge", sc.n_dim, Const(128, I)), cmp("lt", batch_prod, Const(sm_count, I))),
        Bool,
      ),
    ),
    Bool,
  )

  then_blk: list[Stmt] = []
  sk = Var("fd_sk", I)
  want_sk = idiv(Const(sm_count * 2, I), imax(batch_prod, ONE))
  sk_expr = imin(Const(16, I), imin(idiv(sc.n_dim, Const(32, I)), imax(want_sk, Const(2, I))))
  then_blk.append(Assign(sk, sk_expr))

  # Allocate partial buffers: m_part, l_part (batch * sk * M), o_part (batch * sk * M * D)
  part_rows = Var("fd_prows", I)
  then_blk.append(Assign(part_rows, imul(imul(batch_prod, sk), sc.m_dim)))
  m_part = Var("fd_mp", BufType(elt))
  l_part = Var("fd_lp", BufType(elt))
  o_part = Var("fd_op", BufType(elt))
  owner.owned.extend([m_part, l_part, o_part])
  then_blk.append(ir.Alloc(m_part, part_rows, zero=False))
  then_blk.append(ir.Alloc(l_part, part_rows, zero=False))
  then_blk.append(ir.Alloc(o_part, imul(part_rows, d_dim), zero=False))

  # Pass 1: IndexTile over (*batch, sk, M) with j in [p*N/sk, (p+1)*N/sk)
  p1_shape = (*sc.batch_shape, sk, sc.m_dim)
  p1_origin = tuple(Var("fdo", I) for _ in p1_shape)
  p1_extent = tuple(Var("fde", I) for _ in p1_shape)
  b_vars = p1_origin[:-2]
  p_var = p1_origin[-2]
  i_var = p1_origin[-1]
  j_start_e = idiv(imul(p_var, sc.n_dim), sk)
  j_end_e = idiv(imul(iadd(p_var, ONE), sc.n_dim), sk)

  q_st = _rebind_stage_batch(sc.q_stage, sc.batch_index, b_vars)
  k_st = _rebind_stage_batch(sc.k_stage, sc.batch_index, b_vars)
  v_st = _rebind_stage_batch(v_stage, v_batch, b_vars)
  bias_st = None if sc.bias_stage is None else _rebind_stage_batch(sc.bias_stage, sc.batch_index, b_vars)
  xq_st = None if sc.ipa_xq_stage is None else _rebind_stage_batch(sc.ipa_xq_stage, sc.batch_index, b_vars)
  xk_st = None if sc.ipa_xk_stage is None else _rebind_stage_batch(sc.ipa_xk_stage, sc.batch_index, b_vars)

  i_m, j_m = Var("fdmi", I), Var("fdmj", I)
  m_subst = {a.uid: b for a, b in zip(sc.batch_index, b_vars)}
  m_subst[sc.i_var.uid] = i_m
  m_subst[sc.j_var.uid] = j_m
  m_cl = Cloner(m_subst)
  mask_cond = None if sc.mask_cond is None else m_cl.expr(sc.mask_cond)
  mask_index = None if sc.mask_index is None else m_cl.expr(sc.mask_index)
  tile_false_g, tile_true_g, tile_ov = _derive_law5_guards(mask_cond, i_m, j_m, facts)

  # Pass 1 CPU fallback body (unnormalized partial (m_p, l_p, O_p) over [j_start, j_end))
  p1_body: list[Stmt] = []
  p1_scope = Scope("loop")
  row_flat = row_major_index((*b_vars, p_var, i_var), p1_shape)
  o_row_base = Var("fdo_b", I)
  p1_body.append(Assign(o_row_base, imul(row_flat, d_dim)))
  d0 = Var("fdd0", I)
  p1_body.append(
    ForRange(d0, ZERO, d_dim, ONE, [Store(o_part, iadd(o_row_base, d0), zero_c)], Scope("loop"), simd=True)
  )
  m_acc = Var("fdm_a", elt)
  l_acc = Var("fdl_a", elt)
  p1_body.append(Assign(m_acc, Const(float("-inf"), elt)))
  p1_body.append(Assign(l_acc, zero_c))
  js_v = Var("fd_js", I)
  je_v = Var("fd_je", I)
  p1_body.append(Assign(js_v, j_start_e))
  p1_body.append(Assign(je_v, j_end_e))

  j_lp = Var("fdj", I)
  j_blk: list[Stmt] = []
  k_lp = Var("fdk", I)
  s_acc = Var("fds_a", elt)
  j_blk.append(Assign(s_acc, zero_c))
  k_blk: list[Stmt] = []
  qv = _inline_stage(q_st, (i_var, k_lp), k_blk)
  kv = _inline_stage(k_st, (j_lp, k_lp), k_blk)
  if sc.score_op == "sqdist":
    df = Var("fddf", elt)
    k_blk.append(Assign(df, ops.prim("sub", (qv, kv), elt)))
    term: Expr = ops.prim("mul", (df, df), elt)
  else:
    term = ops.prim("mul", (qv, kv), elt)
  k_blk.append(Assign(s_acc, ops.prim("add", (s_acc, term), elt)))
  j_blk.append(ForRange(k_lp, ZERO, sc.k_dim, ONE, k_blk, Scope("loop"), simd=True, reduction=("add", [s_acc])))
  s_val: Expr = s_acc
  if sc.score_scale is not None:
    s_val = ops.prim("mul", (s_val, cast(sc.score_scale, elt)), elt)
  if xq_st is not None and xk_st is not None and sc.ipa_c_dim is not None and sc.ipa_gamma is not None:
    c_lp = Var("fc", I)
    sq_acc = Var("fsq_acc", elt)
    j_blk.append(Assign(sq_acc, zero_c))
    c_blk: list[Stmt] = []
    xqv = _inline_stage(xq_st, (i_var, c_lp), c_blk)
    xkv = _inline_stage(xk_st, (j_lp, c_lp), c_blk)
    cdf = Var("fcdf", elt)
    c_blk.append(Assign(cdf, ops.prim("sub", (xqv, xkv), elt)))
    c_blk.append(Assign(sq_acc, ops.prim("add", (sq_acc, ops.prim("mul", (cdf, cdf), elt)), elt)))
    j_blk.append(ForRange(c_lp, ZERO, sc.ipa_c_dim, ONE, c_blk, Scope("loop"), simd=True, reduction=("add", [sq_acc])))
    s_val = ops.prim("sub", (s_val, ops.prim("mul", (cast(sc.ipa_gamma, elt), sq_acc), elt)), elt)
  if bias_st is not None:
    bv = _inline_stage(bias_st, (i_var, j_lp), j_blk)
    s_val = ops.prim("add", (s_val, cast(bv, elt)), elt)
  if sc.mask_fill is not None and (mask_cond is not None or sc.mask_buf is not None):
    c_cl = Cloner({i_m.uid: i_var, j_m.uid: j_lp})
    cond_at: Expr = (
      Load(sc.mask_buf, c_cl.expr(mask_index))
      if (sc.mask_buf is not None and mask_index is not None)
      else c_cl.expr(mask_cond)
    )  # type: ignore[arg-type]
    s_val = ops.select(cond_at, s_val, cast(sc.mask_fill, elt))
  s_cur = Var("fds_c", elt)
  j_blk.append(Assign(s_cur, s_val))
  m_new = Var("fdm_n", elt)
  alpha = Var("fdal", elt)
  beta = Var("fdbe", elt)
  is_first = cmp("eq", j_lp, js_v)
  j_blk.append(Assign(m_new, ops.select(is_first, s_cur, ops.prim("max", (m_acc, s_cur), elt))))
  j_blk.append(
    Assign(alpha, ops.select(is_first, zero_c, ops.prim("exp", (ops.prim("sub", (m_acc, m_new), elt),), elt)))
  )
  j_blk.append(Assign(beta, ops.select(is_first, one_c, ops.prim("exp", (ops.prim("sub", (s_cur, m_new), elt),), elt))))
  j_blk.append(Assign(l_acc, ops.prim("add", (ops.prim("mul", (l_acc, alpha), elt), beta), elt)))
  j_blk.append(Assign(m_acc, m_new))
  d_lp = Var("fdd", I)
  d_blk: list[Stmt] = []
  vv = _inline_stage(v_st, (j_lp, d_lp), d_blk)
  op_pos = iadd(o_row_base, d_lp)
  d_blk.append(
    Store(
      o_part,
      op_pos,
      ops.prim("add", (ops.prim("mul", (Load(o_part, op_pos), alpha), elt), ops.prim("mul", (beta, vv), elt)), elt),
    )
  )
  j_blk.append(ForRange(d_lp, ZERO, d_dim, ONE, d_blk, Scope("loop"), simd=True))
  p1_body.append(ForRange(j_lp, js_v, je_v, ONE, j_blk, Scope("loop")))
  p1_body.append(Store(m_part, row_flat, m_acc))
  p1_body.append(Store(l_part, row_flat, l_acc))
  p1_body.append(ReleaseScope(p1_scope))

  p1_plan = MonoidalTilePlan(
    kind="flash_monoid",
    elt=elt,
    batch_shape=(*sc.batch_shape, sk),
    batch_index=(*b_vars, p_var),
    m_dim=sc.m_dim,
    n_dim=sc.n_dim,
    k_dim=sc.k_dim,
    d_dim=d_dim,
    stages={"q": q_st, "k": k_st, "v": v_st},
    score_op=sc.score_op,
    score_scale=sc.score_scale,
    mask_cond=mask_cond,
    mask_index_vars=(i_m, j_m),
    mask_buf=sc.mask_buf,
    mask_index=mask_index,
    mask_fill=sc.mask_fill,
    tile_false_guard=tile_false_g,
    tile_true_guard=tile_true_g,
    tile_origin_vars=tile_ov,
    out_bufs={"o": o_part, "m": m_part, "l": l_part},
    aux_exprs={"j_start": j_start_e, "j_end": j_end_e, "unnormalized": Const(1, I)},
    split_k=True,
  )
  then_blk.append(
    IndexTile(
      shape=p1_shape,
      tile_shape=(ONE,) * len(p1_shape),
      origin=p1_origin,
      extent=p1_extent,
      stages=[],
      body=p1_body,
      scope=p1_scope,
      level="shared",
      parallel=True,
      loc=sc.stmt.loc,
      monoidal_tile=p1_plan,
    )
  )

  # Pass 2: combine S partial (m_p, l_p, O_p) via the exact same associative rescaled monoid (+)
  c_shape = (*sc.batch_shape, sc.m_dim)
  c_idx = tuple(Var("fdc", I) for _ in c_shape)
  c_body: list[Stmt] = []
  c_scope = Scope("loop")
  cb_vars, ci_var = c_idx[:-1], c_idx[-1]
  out_row = row_major_index(c_idx, c_shape)
  out_base = Var("fdob", I)
  c_body.append(Assign(out_base, imul(out_row, d_dim)))

  # First compute global m_tot = max_p m_p and l_tot = sum_p l_p * exp(m_p - m_tot)
  m_tot = Var("fd_mt", elt)
  l_tot = Var("fd_lt", elt)
  p0_row = row_major_index((*cb_vars, ZERO, ci_var), p1_shape)
  c_body.append(Assign(m_tot, Load(m_part, p0_row)))
  p_lp1 = Var("fdp1", I)
  c_body.append(
    ForRange(
      p_lp1,
      ONE,
      sk,
      ONE,
      [
        Assign(m_tot, ops.prim("max", (m_tot, Load(m_part, row_major_index((*cb_vars, p_lp1, ci_var), p1_shape))), elt))
      ],
      Scope("loop"),
    )
  )
  c_body.append(Assign(l_tot, zero_c))
  p_lp2 = Var("fdp2", I)
  pr2 = row_major_index((*cb_vars, p_lp2, ci_var), p1_shape)
  c_body.append(
    ForRange(
      p_lp2,
      ZERO,
      sk,
      ONE,
      [
        Assign(
          l_tot,
          ops.prim(
            "add",
            (
              l_tot,
              ops.prim(
                "mul",
                (Load(l_part, pr2), ops.prim("exp", (ops.prim("sub", (Load(m_part, pr2), m_tot), elt),), elt)),
                elt,
              ),
            ),
            elt,
          ),
        )
      ],
      Scope("loop"),
    )
  )
  inv_lt = Var("fd_invl", elt)
  c_body.append(Assign(inv_lt, ops.prim("div", (one_c, l_tot), elt)))

  # Combine O[d] = (sum_p O_p[d] * exp(m_p - m_tot)) / l_tot
  cd_lp = Var("fdcd", I)
  cd_blk: list[Stmt] = []
  o_sum = Var("fdos", elt)
  cd_blk.append(Assign(o_sum, zero_c))
  p_lp3 = Var("fdp3", I)
  pr3 = row_major_index((*cb_vars, p_lp3, ci_var), p1_shape)
  w_p = ops.prim("exp", (ops.prim("sub", (Load(m_part, pr3), m_tot), elt),), elt)
  cd_blk.append(
    ForRange(
      p_lp3,
      ZERO,
      sk,
      ONE,
      [
        Assign(
          o_sum, ops.prim("add", (o_sum, ops.prim("mul", (Load(o_part, iadd(imul(pr3, d_dim), cd_lp)), w_p), elt)), elt)
        )
      ],
      Scope("loop"),
    )
  )
  cd_blk.append(Store(o_buf, iadd(out_base, cd_lp), ops.prim("mul", (o_sum, inv_lt), elt)))
  c_body.append(ForRange(cd_lp, ZERO, d_dim, ONE, cd_blk, Scope("loop"), simd=True))
  if m_buf is not None:
    c_body.append(Store(m_buf, out_row, m_tot))
  if l_buf is not None:
    c_body.append(Store(l_buf, out_row, l_tot))
  c_body.append(ReleaseScope(c_scope))
  then_blk.append(IndexMap(c_shape, c_idx, c_body, c_scope, False, True, sc.stmt.loc))
  then_blk.append(ir.Release(m_part))
  then_blk.append(ir.Release(l_part))
  then_blk.append(ir.Release(o_part))
  return [If(cond, then_blk, [single_tile])]


def _match_cce_out_map(
  s: Stmt,
  z_buf: Var,
  m_buf: Var | None,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  elt: ScalarType,
  facts: IndexFacts,
  *,
  fused_sub_m: bool = False,
) -> tuple[Var, Var | None, list[Stmt], Expr | None, str] | None:
  """Match the final Cut Cross-Entropy / LogSumExp consumer ``IndexMap(*batch, M)``:

  * ``sum_exp = reduce(add, exp(z_buf[b.., i, j]))`` (or ``exp(S[b.., i, j] - m_buf[b.., i])``
    when ``fused_sub_m=True``)
  * ``out[b.., i] = picked - log(sum_exp)`` (mode ``"picked_minus_lse"``),
    ``out[b.., i] = log(sum_exp) - picked`` (mode ``"lse_minus_picked"``),
    OR ``out[b.., i] = log(sum_exp) + m_buf[b.., i]`` (mode ``"lse"``).

  Returns ``(out_buf, s_buf, idx_prefix_stmts, idx_j_expr, mode)``."""
  if not isinstance(s, IndexMap) or s.ordered or len(s.shape) != len(batch_shape) + 1 or s.scope.owned:
    return None
  if not facts.same_shape(s.shape, (*batch_shape, m_dim)):
    return None
  body = _unwrap_nonempty_if(s.body, n_dim, facts)
  reds = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  if len(reds) != 1:
    return None
  r_pos = reds[0]
  red = body[r_pos]
  assert isinstance(red, IndexReduce)
  if len(red.shape) != 1 or not facts.same_expr(red.shape[0], n_dim) or len(red.folds) != 1:
    return None
  f = red.folds[0]
  if (
    f.op != "add"
    or f.combine
    or f.carries
    or f.a.type is not elt
    or not (isinstance(f.init, Const) and float(f.init.value) == 0.0)
  ):
    return None

  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body[:r_pos] + red.body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  fv = _resolve_local(f.value, vals)
  expected_r = row_major_index((*s.index, red.index[0]), (*batch_shape, m_dim, n_dim))
  row_flat = row_major_index(s.index, (*batch_shape, m_dim))

  def _is_m_load(ex: Expr, vmap: dict[int, Expr] | None = None) -> bool:
    if m_buf is None or not isinstance(ex, Load) or ex.buf is not m_buf:
      return False
    if f_facts.same_expr(ex.index, row_flat):
      return True
    if len(batch_shape) == 0:
      return _is_identity_row_index(ex.index, s.index[0], m_dim, vals if vmap is None else vmap, f_facts)
    return False

  def _unwrap_shifted(ex: Expr, vmap: dict[int, Expr] | None = None) -> Load | None:
    if fused_sub_m:
      if (
        isinstance(ex, Prim)
        and ex.op == "sub"
        and len(ex.args) == 2
        and isinstance(ex.args[0], Load)
        and ex.args[0].buf is z_buf
        and _is_m_load(ex.args[1], vmap)
      ):
        return ex.args[0]
      return None
    if isinstance(ex, Load) and ex.buf is z_buf:
      return ex
    return None

  def _is_expected_r(idx_e: Expr) -> bool:
    if f_facts.same_expr(idx_e, expected_r):
      return True
    if len(batch_shape) == 0 and isinstance(idx_e, Prim) and idx_e.op == "add" and len(idx_e.args) == 2:
      p0, p1 = idx_e.args
      if f_facts.same_expr(p1, red.index[0]) and isinstance(p0, Prim) and p0.op == "mul" and len(p0.args) == 2:
        if f_facts.same_expr(p0.args[1], n_dim) and _is_identity_row_index(
          p0.args[0], s.index[0], m_dim, vals, f_facts
        ):
          return True
    return False

  if not (isinstance(fv, Prim) and fv.op == "exp" and len(fv.args) == 1):
    return None
  exp_load = _unwrap_shifted(fv.args[0])
  if exp_load is None or not _is_expected_r(exp_load.index):
    return None

  after = body[r_pos + 1 :]
  stores = [t for t in after if isinstance(t, Store)]
  if not (1 <= len(stores) <= 2) or any(not isinstance(t, (Assign, Store, Check, ir.Comment)) for t in after):
    return None
  s_buf: Var | None = None
  out_st: Store | None = None
  for st in stores:
    if st.atomic is not None or not f_facts.same_expr(st.index, row_flat):
      return None
    if st.value is f.result:
      s_buf = st.buf
    else:
      if out_st is not None:
        return None
      out_st = st
  if out_st is None:
    return None

  a_vals = dict(vals)
  for t in after:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      a_vals[t.var.uid] = t.value
  ov = _resolve_local(out_st.value, a_vals)

  def _is_log_sum(ex: Expr) -> bool:
    return isinstance(ex, Prim) and ex.op == "log" and len(ex.args) == 1 and ex.args[0] is f.result

  def _is_lse_sum(ex: Expr) -> bool:
    if m_buf is None or not (isinstance(ex, Prim) and ex.op == "add" and len(ex.args) == 2):
      return False
    a, b = ex.args
    return (_is_log_sum(a) and _is_m_load(b, a_vals)) or (_is_log_sum(b) and _is_m_load(a, a_vals))

  def _match_picked_load(ex: Expr, *, unshifted: bool = False) -> Expr | None:
    ld = ex if (unshifted and isinstance(ex, Load) and ex.buf is z_buf) else _unwrap_shifted(ex, a_vals)
    if ld is None or len(batch_shape) != 0:
      return None
    if isinstance(ld.index, Prim) and ld.index.op == "add" and len(ld.index.args) == 2:
      p0, p1 = ld.index.args
      if isinstance(p0, Prim) and p0.op == "mul" and len(p0.args) == 2 and f_facts.same_expr(p0.args[1], n_dim):
        if _is_identity_row_index(p0.args[0], s.index[0], m_dim, a_vals, f_facts) and not _expr_uses_uids(
          p1, {red.index[0].uid}
        ):
          return p1
    return None

  def _clean_prefix() -> list[Stmt]:
    dropped: set[int] = {z_buf.uid}
    if m_buf is not None:
      dropped.add(m_buf.uid)
    kept: list[Stmt] = []
    for t in body[:r_pos]:
      if isinstance(t, Assign):
        if _expr_uses_uids(t.value, dropped):
          dropped.add(t.var.uid)
          continue
        kept.append(t)
      elif isinstance(t, Check):
        if _expr_uses_uids(t.cond, dropped):
          continue
        kept.append(t)
    return kept

  # Mode 1: picked - log(f.result)  OR  log(f.result) - picked
  # (and unshifted equivalent: logits[i, j] - (m + log(sum)) / (m + log(sum)) - logits[i, j])
  if isinstance(ov, Prim) and ov.op == "sub" and len(ov.args) == 2:
    lhs, rhs = ov.args
    if _is_log_sum(rhs) and (idx_j := _match_picked_load(lhs)) is not None:
      return out_st.buf, s_buf, _clean_prefix(), idx_j, "picked_minus_lse"
    if _is_log_sum(lhs) and (idx_j := _match_picked_load(rhs)) is not None:
      return out_st.buf, s_buf, _clean_prefix(), idx_j, "lse_minus_picked"
    if fused_sub_m and _is_lse_sum(rhs) and (idx_j := _match_picked_load(lhs, unshifted=True)) is not None:
      return out_st.buf, s_buf, _clean_prefix(), idx_j, "picked_minus_lse"
    if fused_sub_m and _is_lse_sum(lhs) and (idx_j := _match_picked_load(rhs, unshifted=True)) is not None:
      return out_st.buf, s_buf, _clean_prefix(), idx_j, "lse_minus_picked"

  # Mode 2: log(f.result) + m_buf[row_flat] (or m_buf + log(f.result))
  if _is_lse_sum(ov):
    return out_st.buf, s_buf, [], None, "lse"

  return None


def _symbolic_linear_coeff(e: Expr, target: Var, facts: IndexFacts) -> Expr | None:
  """Return symbolic coefficient ``c`` of ``target`` in ``e`` if ``e`` is affine in ``target``, else ``None``."""
  if not _expr_uses_uids(e, {target.uid}):
    return ZERO
  if isinstance(e, Var):
    return ONE if e.uid == target.uid else ZERO
  if isinstance(e, Prim) and e.op == "add" and len(e.args) == 2:
    c0 = _symbolic_linear_coeff(e.args[0], target, facts)
    c1 = _symbolic_linear_coeff(e.args[1], target, facts)
    if c0 is None or c1 is None:
      return None
    if c0 is ZERO:
      return c1
    if c1 is ZERO:
      return c0
    return ops.iadd(c0, c1)
  if isinstance(e, Prim) and e.op == "sub" and len(e.args) == 2:
    c0 = _symbolic_linear_coeff(e.args[0], target, facts)
    c1 = _symbolic_linear_coeff(e.args[1], target, facts)
    if c0 is None or c1 is None:
      return None
    if c1 is ZERO:
      return c0
    return ops.isub(c0, c1)
  if isinstance(e, Prim) and e.op == "mul" and len(e.args) == 2:
    a, b = e.args
    ua = _expr_uses_uids(a, {target.uid})
    ub = _expr_uses_uids(b, {target.uid})
    if ua and ub:
      return None
    if ua:
      ca = _symbolic_linear_coeff(a, target, facts)
      return None if ca is None else (b if ca is ONE else ops.imul(ca, b))
    cb = _symbolic_linear_coeff(b, target, facts)
    return None if cb is None else (a if cb is ONE else ops.imul(a, cb))
  return None


def _extract_dense_2d_blas(
  stage: TileStage,
  facts: IndexFacts,
  *,
  transpose_semantic: bool,
) -> tuple[Var, Expr, Expr, int] | None:
  """Extract ``(buf, base_off, ld, trans)`` for a pure dense 2D matrix load stage."""
  if len(stage.index) != 2:
    return None
  if any(not isinstance(t, (Assign, ir.Comment)) for t in stage.body):
    return None
  vals = {t.var.uid: t.value for t in stage.body if isinstance(t, Assign)}
  val = _resolve_local(stage.value, vals)
  if not isinstance(val, Load) or val.buf.type.elt.name not in ("float32", "float64"):
    return None
  r_v, c_v = stage.index
  idx_uids = {r_v.uid, c_v.uid}
  sf = facts.fork()
  for t in stage.body:
    sf.record_stmt(t)
  idx = _resolve_local(val.index, vals)
  sr_e = _symbolic_linear_coeff(idx, r_v, sf)
  sc_e = _symbolic_linear_coeff(idx, c_v, sf)
  if sr_e is None or sc_e is None or sr_e is ZERO or sc_e is ZERO:
    return None
  if _expr_uses_uids(sr_e, idx_uids) or _expr_uses_uids(sc_e, idx_uids):
    return None
  # Compute base = idx with r_v=0, c_v=0
  base = Cloner({r_v.uid: ZERO, c_v.uid: ZERO}).expr(idx)
  if _expr_uses_uids(base, idx_uids):
    return None
  recon = ops.iadd(base, ops.iadd(ops.imul(r_v, sr_e), ops.imul(c_v, sc_e)))
  if not sf.same_expr(idx, recon):
    return None
  r_unit = sf.same_expr(sr_e, ONE)
  c_unit = sf.same_expr(sc_e, ONE)
  if not transpose_semantic:
    # H(i, k): ta=0 => row-major (M, K) with stride_k==1, lda=stride_i; ta=1 => (K, M) with stride_i==1, lda=stride_k
    if c_unit:
      return val.buf, base, sr_e, 0
    if r_unit:
      return val.buf, base, sc_e, 1
  else:
    # W(j, k) representing B[k, j]: tb=0 => row-major (K, N) with stride_j==1, ldb=stride_k; tb=1 => (N, K) with stride_k==1, ldb=stride_j
    if r_unit:
      return val.buf, base, sc_e, 0
    if c_unit:
      return val.buf, base, sr_e, 1
  return None


def _build_monoid_lse_tile(
  sc: _ScoreContraction,
  out_buf: Var,
  m_buf: Var | None,
  s_buf: Var | None,
  out_index: tuple[Var, ...],
  idx_prefix: list[Stmt],
  idx_j: Expr | None,
  mode: str,
  facts: IndexFacts,
  *,
  cpu_blas: bool = False,
  cpu_tiled: bool = False,
) -> IndexTile:
  """Build ONE :class:`IndexTile` with 1-pass online ``(m, l)`` (+ optional
  target dot product ``picked``) CPU fallback AND :class:`MonoidalTilePlan`
  (``kind="monoid_lse"``) for GPU."""
  elt = sc.elt
  shape = (*sc.batch_shape, sc.m_dim)
  tile_shape: tuple[Expr | None, ...] = (ONE,) * len(shape)
  origin = tuple(Var("lo", I) for _ in shape)
  extent = tuple(Var("le", I) for _ in shape)
  b_vars = origin[:-1]
  i_var = origin[-1]

  h_st = _rebind_stage_batch(sc.q_stage, sc.batch_index, b_vars)
  w_st = _rebind_stage_batch(sc.k_stage, sc.batch_index, b_vars)
  bias_st = None if sc.bias_stage is None else _rebind_stage_batch(sc.bias_stage, sc.batch_index, b_vars)
  xq_st = None if sc.ipa_xq_stage is None else _rebind_stage_batch(sc.ipa_xq_stage, sc.batch_index, b_vars)
  xk_st = None if sc.ipa_xk_stage is None else _rebind_stage_batch(sc.ipa_xk_stage, sc.batch_index, b_vars)

  i_m, j_m = Var("lmi", I), Var("lmj", I)
  m_subst = {a.uid: b for a, b in zip(sc.batch_index, b_vars)}
  m_subst[sc.i_var.uid] = i_m
  m_subst[sc.j_var.uid] = j_m
  m_cl = Cloner(m_subst)
  mask_cond = None if sc.mask_cond is None else m_cl.expr(sc.mask_cond)
  mask_index = None if sc.mask_index is None else m_cl.expr(sc.mask_index)
  tile_false_g, tile_true_g, tile_ov = _derive_law5_guards(mask_cond, i_m, j_m, facts)

  body: list[Stmt] = []
  scope = Scope("loop")
  row_flat = row_major_index((*b_vars, i_var), shape)
  zero_c = Const(0.0, elt)
  one_c = Const(1.0, elt)

  # Clone target index computation (and bounds checks) onto origin
  tgt_var: Var | None = None
  aux_exprs: dict[str, Expr] = {}
  if idx_j is not None:
    p_cl = Cloner({v.uid: o for v, o in zip(out_index, origin)})
    for v in defined(idx_prefix).values():
      p_cl.var(v)
    for st in idx_prefix:
      body.append(p_cl.stmt(st))
    tgt_var = Var("ltgt", I)
    body.append(Assign(tgt_var, p_cl.expr(idx_j)))
    # Also try to extract simple target load for GPU kernel (Load(tbuf, offset + i))
    t_vals = {t.var.uid: t.value for t in idx_prefix if isinstance(t, Assign)}
    res_j = _resolve_local(idx_j, t_vals)
    t_load: Load | None = None
    for x in ir.walk_expr(res_j):
      if isinstance(x, Load):
        t_load = x
        break
    if t_load is not None:
      aux_exprs["target_buf"] = t_load.buf
      t_cl = Cloner({v.uid: o for v, o in zip(out_index, origin)})
      aux_exprs["target_index"] = t_cl.expr(t_load.index)

  m_acc = Var("lm_acc", elt)
  l_acc = Var("ll_acc", elt)
  picked_acc = Var("lpick_acc", elt)
  body.append(Assign(m_acc, Const(float("-inf"), elt)))
  body.append(Assign(l_acc, zero_c))
  if tgt_var is not None:
    body.append(Assign(picked_acc, zero_c))

  j_lp = Var("lj", I)
  j_blk: list[Stmt] = []
  k_lp = Var("lk", I)
  s_acc = Var("ls_acc", elt)

  # Check if w_st is contiguous along j (dim 0) rather than k (dim 1), e.g. W[k, j]
  # in cross_entropy_par. In that case, walking j outer / k inner causes 100% cache misses
  # and kills SIMD. Interchanging to a 32-element stack-tiled j0 -> k -> jj loop gives
  # unit-stride SIMD loads of W[k, j0 + jj] with 32x reuse of H[i, k] in 128 bytes of stack!
  def _w_unit_j_not_k() -> bool:
    if sc.score_op != "dot" or len(w_st.index) != 2:
      return False
    w_facts = facts.fork()
    for t in w_st.body:
      w_facts.record_stmt(t)
    loads = [
      x
      for e in (w_st.value, *(ex for t in w_st.body for ex in ir.stmt_exprs(t)))
      for x in ir.walk_expr(e)
      if isinstance(x, Load)
    ]
    if not loads:
      return False
    unit_j = any(w_facts.axis_stride(ld.index, w_st.index[0]) == 1 for ld in loads)
    unit_k = any(w_facts.axis_stride(ld.index, w_st.index[1]) == 1 for ld in loads)
    return unit_j and not unit_k

  def _emit_post_score(s_val_in: Expr, j_coord: Expr, dst_blk: list[Stmt]) -> None:
    s_val: Expr = s_val_in
    if sc.score_scale is not None:
      s_val = ops.prim("mul", (s_val, cast(sc.score_scale, elt)), elt)
    if xq_st is not None and xk_st is not None and sc.ipa_c_dim is not None and sc.ipa_gamma is not None:
      c_lp = Var("fc", I)
      sq_acc = Var("fsq_acc", elt)
      dst_blk.append(Assign(sq_acc, zero_c))
      c_blk: list[Stmt] = []
      xqv = _inline_stage(xq_st, (i_var, c_lp), c_blk)
      xkv = _inline_stage(xk_st, (j_coord, c_lp), c_blk)
      cdf = Var("fcdf", elt)
      c_blk.append(Assign(cdf, ops.prim("sub", (xqv, xkv), elt)))
      c_blk.append(Assign(sq_acc, ops.prim("add", (sq_acc, ops.prim("mul", (cdf, cdf), elt)), elt)))
      dst_blk.append(
        ForRange(c_lp, ZERO, sc.ipa_c_dim, ONE, c_blk, Scope("loop"), simd=True, reduction=("add", [sq_acc]))
      )
      s_val = ops.prim("sub", (s_val, ops.prim("mul", (cast(sc.ipa_gamma, elt), sq_acc), elt)), elt)
    if bias_st is not None:
      bv = _inline_stage(bias_st, (i_var, j_coord), dst_blk)
      s_val = ops.prim("add", (s_val, cast(bv, elt)), elt)
    if sc.mask_fill is not None and (mask_cond is not None or sc.mask_buf is not None):
      c_cl = Cloner({i_m.uid: i_var, j_m.uid: j_coord})
      if sc.mask_buf is not None and mask_index is not None:
        cond_at: Expr = Load(sc.mask_buf, c_cl.expr(mask_index))
      else:
        assert mask_cond is not None
        cond_at = c_cl.expr(mask_cond)
      s_val = ops.select(cond_at, s_val, cast(sc.mask_fill, elt))
    s_cur = Var("ls_cur", elt)
    dst_blk.append(Assign(s_cur, s_val))

    m_new = Var("lm_new", elt)
    is_first = cmp("eq", j_coord, ZERO)
    dst_blk.append(Assign(m_new, ops.select(is_first, s_cur, ops.prim("max", (m_acc, s_cur), elt))))
    dst_blk.append(
      Assign(
        l_acc,
        ops.select(
          is_first,
          one_c,
          ops.prim(
            "add",
            (
              ops.prim("mul", (l_acc, ops.prim("exp", (ops.prim("sub", (m_acc, m_new), elt),), elt)), elt),
              ops.prim("exp", (ops.prim("sub", (s_cur, m_new), elt),), elt),
            ),
            elt,
          ),
        ),
      )
    )
    dst_blk.append(Assign(m_acc, m_new))
    if tgt_var is not None:
      dst_blk.append(Assign(picked_acc, ops.select(cmp("eq", j_coord, tgt_var), s_cur, picked_acc)))

  if _w_unit_j_not_k():
    bj = 64
    bj_c = Const(bj, I)
    s_tile = Var("ls_tile", BufType(elt))
    body.append(ir.Alloc(s_tile, bj_c, zero=False, stack=True))
    j0 = Var("lj0", I)
    jlen = Var("ljlen", I)
    jj_z = Var("ljjz", I)
    jj_k = Var("ljjk", I)
    jj_u = Var("ljju", I)
    tile_blk: list[Stmt] = [Assign(jlen, ops.imin(bj_c, ops.isub(sc.n_dim, j0)))]
    tile_blk.append(ForRange(jj_z, ZERO, jlen, ONE, [Store(s_tile, jj_z, zero_c)], Scope("loop"), simd=True))
    k_outer_blk: list[Stmt] = []
    hv_val = _inline_stage(h_st, (i_var, k_lp), k_outer_blk)
    h_reg = Var("lh_reg", elt)
    k_outer_blk.append(Assign(h_reg, hv_val))
    jj_blk: list[Stmt] = []
    j_cur_k = ops.iadd(j0, jj_k)
    wv_val = _inline_stage(w_st, (j_cur_k, k_lp), jj_blk)
    jj_blk.append(
      Store(s_tile, jj_k, ops.prim("add", (Load(s_tile, jj_k), ops.prim("mul", (h_reg, wv_val), elt)), elt))
    )
    k_outer_blk.append(ForRange(jj_k, ZERO, jlen, ONE, jj_blk, Scope("loop"), simd=True))
    tile_blk.append(ForRange(k_lp, ZERO, sc.k_dim, ONE, k_outer_blk, Scope("loop")))
    upd_blk: list[Stmt] = []
    j_cur_u = Var("lj_u", I)
    upd_blk.append(Assign(j_cur_u, ops.iadd(j0, jj_u)))
    _emit_post_score(Load(s_tile, jj_u), j_cur_u, upd_blk)
    tile_blk.append(ForRange(jj_u, ZERO, jlen, ONE, upd_blk, Scope("loop")))
    body.append(ForRange(j0, ZERO, sc.n_dim, bj_c, tile_blk, Scope("loop")))
  else:
    j_blk.append(Assign(s_acc, zero_c))
    k_blk: list[Stmt] = []
    hv = _inline_stage(h_st, (i_var, k_lp), k_blk)
    wv = _inline_stage(w_st, (j_lp, k_lp), k_blk)
    if sc.score_op == "sqdist":
      diff = Var("ldiff", elt)
      k_blk.append(Assign(diff, ops.prim("sub", (hv, wv), elt)))
      term: Expr = ops.prim("mul", (diff, diff), elt)
    else:
      term = ops.prim("mul", (hv, wv), elt)
    k_blk.append(Assign(s_acc, ops.prim("add", (s_acc, term), elt)))
    j_blk.append(ForRange(k_lp, ZERO, sc.k_dim, ONE, k_blk, Scope("loop"), simd=True, reduction=("add", [s_acc])))
    _emit_post_score(s_acc, j_lp, j_blk)
    body.append(ForRange(j_lp, ZERO, sc.n_dim, ONE, j_blk, Scope("loop")))

  lse_expr = ops.prim("add", (m_acc, ops.prim("log", (l_acc,), elt)), elt)
  out_bufs: dict[str, Var] = {}
  if m_buf is not None:
    body.append(Store(m_buf, row_flat, m_acc))
    out_bufs["m"] = m_buf
  if s_buf is not None:
    body.append(Store(s_buf, row_flat, l_acc))
    out_bufs["l"] = s_buf
  if mode == "picked_minus_lse" and tgt_var is not None:
    # (picked - m) - log(l) == picked - (m + log(l))
    body.append(Store(out_buf, row_flat, ops.prim("sub", (picked_acc, lse_expr), elt)))
    out_bufs["out"] = out_buf
  elif mode == "lse_minus_picked" and tgt_var is not None:
    # log(l) - (picked - m) == (m + log(l)) - picked
    body.append(Store(out_buf, row_flat, ops.prim("sub", (lse_expr, picked_acc), elt)))
    out_bufs["lse_sub_picked"] = out_buf
  elif mode == "picked_minus_m" and tgt_var is not None:
    # Training form where picked = z[i, y_i] = logit[i, y_i] - m_i is stored alongside m_i and l_i!
    body.append(Store(out_buf, row_flat, ops.prim("sub", (picked_acc, m_acc), elt)))
    out_bufs["picked_sub_m"] = out_buf
  else:
    body.append(Store(out_buf, row_flat, lse_expr))
    out_bufs["lse"] = out_buf
  body.append(ReleaseScope(scope))

  # Only attach GPU monoidal_tile if no target checks or target_buf was extracted cleanly
  gpu_plan: MonoidalTilePlan | None = None
  if mode == "lse" or "target_buf" in aux_exprs:
    lse_stages: dict[str, TileStage] = {"h": h_st, "w": w_st}
    if bias_st is not None:
      lse_stages["bias"] = bias_st
    if xq_st is not None and xk_st is not None and sc.ipa_c_dim is not None and sc.ipa_gamma is not None:
      lse_stages["xq"] = xq_st
      lse_stages["xk"] = xk_st
      aux_exprs["ipa_gamma"] = cast(sc.ipa_gamma, elt)
      aux_exprs["ipa_c_dim"] = sc.ipa_c_dim
    if (
      (cpu_blas or cpu_tiled)
      and elt.name in ("float32", "float64")
      and sc.score_op in ("dot", "sqdist")
      and not sc.batch_shape
      and mask_cond is None
      and sc.mask_buf is None
      and xq_st is None
    ):
      _attach_cpu_lse_dense_aux(aux_exprs, h_st, w_st, elt, facts, cpu_blas=cpu_blas)
    gpu_plan = MonoidalTilePlan(
      kind="monoid_lse",
      elt=elt,
      batch_shape=sc.batch_shape,
      batch_index=b_vars,
      m_dim=sc.m_dim,
      n_dim=sc.n_dim,
      k_dim=sc.k_dim,
      stages=lse_stages,
      score_op=sc.score_op,
      score_scale=sc.score_scale,
      mask_cond=mask_cond,
      mask_index_vars=(i_m, j_m),
      mask_buf=sc.mask_buf,
      mask_index=mask_index,
      mask_fill=sc.mask_fill,
      tile_false_guard=tile_false_g,
      tile_true_guard=tile_true_g,
      tile_origin_vars=tile_ov,
      out_bufs=out_bufs,
      aux_exprs=aux_exprs,
    )
  return IndexTile(
    shape=shape,
    tile_shape=tile_shape,
    origin=origin,
    extent=extent,
    stages=[],
    body=body,
    scope=scope,
    level="shared",
    parallel=sc.stmt.parallel,
    loc=sc.stmt.loc,
    monoidal_tile=gpu_plan,
  )


def _buf_read_counts(stmts: list[Stmt], uids: set[int]) -> dict[int, int]:
  counts = {u: 0 for u in uids}
  for s in ir.walk_stmts(stmts):
    exprs = (s.index, s.value) if isinstance(s, Store) else ir.stmt_exprs(s)
    for e in exprs:
      for x in ir.walk_expr(e):
        if isinstance(x, Var) and x.uid in counts:
          counts[x.uid] += 1
  return counts


# ---------------------------------------------------------------------------
# Tier 2: Generalized Pairwise Score Producer + Streaming Associative Monoids
# ---------------------------------------------------------------------------


def _replace_buf_loads_expr(e: Expr, target_buf: Var, repl: Expr) -> Expr:
  if isinstance(e, Load):
    if e.buf.uid == target_buf.uid:
      return repl
    return Load(e.buf, _replace_buf_loads_expr(e.index, target_buf, repl))
  if isinstance(e, Prim):
    return Prim(e.op, tuple(_replace_buf_loads_expr(a, target_buf, repl) for a in e.args), e.type)
  if isinstance(e, ir.Cast):
    return ir.Cast(_replace_buf_loads_expr(e.arg, target_buf, repl), e.type)
  if isinstance(e, ir.RtCall):
    return ir.RtCall(e.name, tuple(_replace_buf_loads_expr(a, target_buf, repl) for a in e.args), e.type, e.pure)
  return e


def _replace_buf_loads_stmt(s: Stmt, target_buf: Var, repl: Expr) -> Stmt:
  if isinstance(s, Assign):
    return Assign(s.var, _replace_buf_loads_expr(s.value, target_buf, repl))
  if isinstance(s, Store):
    return Store(
      s.buf,
      _replace_buf_loads_expr(s.index, target_buf, repl),
      _replace_buf_loads_expr(s.value, target_buf, repl),
      s.atomic,
    )
  if isinstance(s, Check):
    return Check(
      _replace_buf_loads_expr(s.cond, target_buf, repl),
      s.err,
      tuple(_replace_buf_loads_expr(a, target_buf, repl) for a in s.args),
    )
  if isinstance(s, If):
    return If(
      _replace_buf_loads_expr(s.cond, target_buf, repl),
      [_replace_buf_loads_stmt(t, target_buf, repl) for t in s.then],
      [_replace_buf_loads_stmt(t, target_buf, repl) for t in s.orelse],
    )
  if isinstance(s, ForRange):
    return replace(
      s,
      start=_replace_buf_loads_expr(s.start, target_buf, repl),
      stop=_replace_buf_loads_expr(s.stop, target_buf, repl),
      step=_replace_buf_loads_expr(s.step, target_buf, repl),
      body=[_replace_buf_loads_stmt(t, target_buf, repl) for t in s.body],
    )
  if isinstance(s, IndexReduce):
    new_folds: list[ir.Fold] = []
    for f in s.folds:
      new_carries = [
        ir.Carry(
          c.result,
          _replace_buf_loads_expr(c.value, target_buf, repl),
          c.a,
          c.b,
          _replace_buf_loads_expr(c.combined, target_buf, repl),
          None if c.init is None else _replace_buf_loads_expr(c.init, target_buf, repl),
        )
        for c in f.carries
      ]
      new_folds.append(
        ir.Fold(
          f.result,
          _replace_buf_loads_expr(f.value, target_buf, repl),
          f.a,
          f.b,
          [_replace_buf_loads_stmt(t, target_buf, repl) for t in f.combine],
          _replace_buf_loads_expr(f.combined, target_buf, repl),
          None if f.init is None else _replace_buf_loads_expr(f.init, target_buf, repl),
          f.op,
          f.empty,
          new_carries,
        )
      )
    return replace(
      s,
      body=[_replace_buf_loads_stmt(t, target_buf, repl) for t in s.body],
      pre=[_replace_buf_loads_stmt(t, target_buf, repl) for t in s.pre],
      where=None if s.where is None else _replace_buf_loads_expr(s.where, target_buf, repl),
      folds=new_folds,
    )
  return s


def _all_buf_loads_at(stmts: list[Stmt], target_buf: Var, expected_idx: Expr, facts: IndexFacts) -> bool:
  """Return True if ``stmts`` reads ``target_buf`` at least once and EVERY load uses ``expected_idx``."""
  saw = False
  f = facts.fork()
  vals: dict[int, Expr] = {}
  for s in ir.walk_stmts(stmts):
    f.record_stmt(s)
    if isinstance(s, Assign):
      vals[s.var.uid] = s.value
    for e in ir.stmt_exprs(s):
      for x in ir.walk_expr(e):
        if isinstance(x, Load) and x.buf.uid == target_buf.uid:
          saw = True
          if not f.same_expr(_resolve_local(x.index, vals), expected_idx):
            return False
  return saw


@dataclass
class _GeneralScoreProducer:
  """Arbitrary pure pairwise score producer ``S[b..., i, j]`` composed from a
  feature-contraction ``IndexMap`` (or ``@gemm``) plus 0+ chained pointwise
  ``(*batch, M, N)`` transforms (softcap, bias, mask, sigmoid, RBF, L1, cosine, Cauchy)."""

  out_buf: Var
  elt: ScalarType
  batch_shape: tuple[Expr, ...]
  batch_index: tuple[Var, ...]
  m_dim: Expr
  n_dim: Expr
  i_var: Var
  j_var: Var
  body_stmts: list[Stmt]
  value_expr: Expr
  pre_checks: list[Check]
  matched_stmts: list[Stmt]
  dead_uids: set[int]
  parallel: bool
  loc: object
  is_dot_contraction: bool = False

  def emit_score(
    self,
    b_vars: tuple[Expr, ...],
    i_expr: Expr,
    j_expr: Expr,
    dst_blk: list[Stmt],
    home_scope: Scope,
  ) -> Expr:
    subst: dict[int, Expr] = {a.uid: b for a, b in zip(self.batch_index, b_vars)}
    subst[self.i_var.uid] = i_expr
    subst[self.j_var.uid] = j_expr
    cl = Cloner(subst, home=home_scope)
    dst_blk.extend(cl.block(self.body_stmts))
    return cl.expr(self.value_expr)


def _is_pure_general_score_body(stmts: list[Stmt], index_uids: set[int]) -> bool:
  """Verify ``stmts`` contains only pure scalar code and pure feature ``IndexReduce``s."""
  for s in stmts:
    if isinstance(s, (ir.Comment, ReleaseScope)):
      continue
    if isinstance(s, Assign):
      if isinstance(s.var.type, BufType) or not is_pure_expr(s.value):
        return False
    elif isinstance(s, Check):
      if any(_expr_uses_uids(e, index_uids) for e in (s.cond, *s.args)):
        return False
      if any(isinstance(v, (Load, ir.RtCall)) for e in (s.cond, *s.args) for v in ir.walk_expr(e)):
        return False
    elif isinstance(s, If):
      if not is_pure_expr(s.cond):
        return False
      if not _is_pure_general_score_body(s.then, index_uids) or not _is_pure_general_score_body(s.orelse, index_uids):
        return False
    elif isinstance(s, IndexReduce):
      if s.scope.owned or s.where is not None or s.pre:
        return False
      if any(_expr_uses_uids(d, index_uids) for d in s.shape):
        return False
      if any(f.combine or f.carries or not f.op for f in s.folds):
        return False
      if not _is_pure_general_score_body(s.body, index_uids | {v.uid for v in s.index}):
        return False
      if not all(is_pure_expr(f.value) and (f.init is None or is_pure_expr(f.init)) for f in s.folds):
        return False
    else:
      return False
  return True


def _has_dot_contraction_reduce(body: list[Stmt], i_var: Var, j_var: Var) -> bool:
  """Return True if ``body`` contains an inner bilinear dot-product contraction
  ``sum_k A(i, k) * B(j, k)`` (eligible for BLAS / 2D shared-factor GEMM tiling)."""
  vals: dict[int, Expr] = {}
  for t in body:
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
    elif isinstance(t, IndexReduce) and len(t.shape) == 1 and len(t.folds) == 1:
      f = t.folds[0]
      if f.op != "add" or f.combine or f.carries:
        continue
      r_vals = dict(vals)
      for rt in t.body:
        if isinstance(rt, Assign):
          r_vals[rt.var.uid] = rt.value
      fv = _resolve_local(f.value, r_vals)
      if isinstance(fv, Prim) and fv.op == "mul" and len(fv.args) == 2:
        k_uid = t.index[0].uid
        u0 = {v.uid for v in ir.walk_expr(fv.args[0]) if isinstance(v, Var)}
        u1 = {v.uid for v in ir.walk_expr(fv.args[1]) if isinstance(v, Var)}
        for u_set in (u0, u1):
          work = list(u_set)
          while work:
            u = work.pop()
            if u in r_vals:
              for nv in ir.walk_expr(r_vals[u]):
                if isinstance(nv, Var) and nv.uid not in u_set:
                  u_set.add(nv.uid)
                  work.append(nv.uid)
        if k_uid in u0 and k_uid in u1:
          if (i_var.uid in u0 and j_var.uid not in u0 and j_var.uid in u1 and i_var.uid not in u1) or (
            j_var.uid in u0 and i_var.uid not in u0 and i_var.uid in u1 and j_var.uid not in u1
          ):
            return True
  return False


def _match_general_score_producer(
  block: list[Stmt],
  k: int,
  facts: IndexFacts,
  binfo: BufferInfo,
) -> tuple[_GeneralScoreProducer, int, list[Stmt], IndexFacts] | None:
  """Match a general pairwise score producer ``(*batch, M, N)`` and compose any
  single-consumer pointwise ``(*batch, M, N)`` transform chain onto it."""
  s = block[k]
  gsc: _GeneralScoreProducer | None = None
  gemm_sc = _match_gemm_score_contraction(s, k)
  if gemm_sc is not None and gemm_sc.out_buf.uid in binfo.local_allocs and gemm_sc.out_buf.uid not in binfo.escapes:
    i_v, j_v = gemm_sc.i_var, gemm_sc.j_var
    k_v = Var("gsk", I)
    acc_a, acc_b, res_v = Var("gsa", gemm_sc.elt), Var("gsb", gemm_sc.elt), Var("gsr", gemm_sc.elt)
    r_body: list[Stmt] = []
    qa = _inline_stage(gemm_sc.q_stage, (i_v, k_v), r_body)
    kb = _inline_stage(gemm_sc.k_stage, (j_v, k_v), r_body)
    prod = Var("gsp", gemm_sc.elt)
    r_body.append(Assign(prod, ops.prim("mul", (qa, kb), gemm_sc.elt)))
    red = IndexReduce(
      (gemm_sc.k_dim,),
      (k_v,),
      r_body,
      [
        ir.Fold(
          res_v,
          prod,
          acc_a,
          acc_b,
          [],
          ops.prim("add", (acc_a, acc_b), gemm_sc.elt),
          Const(0.0, gemm_sc.elt),
          "add",
          None,
          [],
        )
      ],
      Scope("loop"),
      Scope("loop"),
    )
    gsc = _GeneralScoreProducer(
      out_buf=gemm_sc.out_buf,
      elt=gemm_sc.elt,
      batch_shape=(),
      batch_index=(),
      m_dim=gemm_sc.m_dim,
      n_dim=gemm_sc.n_dim,
      i_var=i_v,
      j_var=j_v,
      body_stmts=[red],
      value_expr=res_v,
      pre_checks=[],
      matched_stmts=[s],
      dead_uids={gemm_sc.out_buf.uid},
      parallel=True,
      loc=None,
      is_dot_contraction=True,
    )
  elif isinstance(s, IndexMap) and not s.ordered and len(s.shape) >= 2 and not s.scope.owned:
    body = [
      t for t in s.body if not (isinstance(t, ReleaseScope) and t.scope is s.scope) and not isinstance(t, ir.Comment)
    ]
    stores = [t for t in body if isinstance(t, Store)]
    if len(stores) == 1 and stores[0] is body[-1] and stores[0].atomic is None:
      st = stores[0]
      if st.buf.uid in binfo.local_allocs and st.buf.uid not in binfo.escapes and st.buf.type.elt.kind == "f":
        # Require at least one inner IndexReduce so we only tile genuine pairwise contractions.
        has_red = any(isinstance(t, IndexReduce) for t in body[:-1])
        idx_uids = {v.uid for v in s.index}
        if has_red and _is_pure_general_score_body(body[:-1], idx_uids) and is_pure_expr(st.value):
          lf = facts.fork()
          for t in body[:-1]:
            lf.record_stmt(t)
          if lf.same_expr(st.index, row_major_index(s.index, s.shape)):
            pre_checks = [t for t in body[:-1] if isinstance(t, Check)]
            pure_body = [t for t in body[:-1] if not isinstance(t, Check)]
            is_dot = _has_dot_contraction_reduce(pure_body, s.index[-2], s.index[-1])
            gsc = _GeneralScoreProducer(
              out_buf=st.buf,
              elt=st.buf.type.elt,
              batch_shape=s.shape[:-2],
              batch_index=s.index[:-2],
              m_dim=s.shape[-2],
              n_dim=s.shape[-1],
              i_var=s.index[-2],
              j_var=s.index[-1],
              body_stmts=pure_body,
              value_expr=st.value,
              pre_checks=pre_checks,
              matched_stmts=[s],
              dead_uids={st.buf.uid},
              parallel=s.parallel,
              loc=s.loc,
              is_dot_contraction=is_dot,
            )
  if gsc is None:
    return None

  # Chain any subsequent single-consumer pure pointwise (*batch, M, N) maps onto gsc
  step_facts = facts.fork()
  hoisted: list[Stmt] = []
  pos = k + 1
  n = len(block)
  full_shape = (*gsc.batch_shape, gsc.m_dim, gsc.n_dim)
  while pos < n:
    cand_facts = step_facts.fork()
    cand_hoist: list[Stmt] = []
    scan = pos
    while scan < n:
      t = block[scan]
      if isinstance(t, (ir.Comment, ir.Alloc, Check)):
        cand_facts.record_stmt(t)
        cand_hoist.append(t)
        scan += 1
        continue
      if isinstance(t, Assign) and not isinstance(t.var.type, BufType) and is_pure_expr(t.value):
        cand_facts.record_stmt(t)
        cand_hoist.append(t)
        scan += 1
        continue
      break
    if scan >= n or not isinstance(block[scan], IndexMap):
      break
    nxt = block[scan]
    assert isinstance(nxt, IndexMap)
    if nxt.ordered or nxt.scope.owned or not cand_facts.same_shape(nxt.shape, full_shape):
      break
    nbody = [
      t
      for t in nxt.body
      if not (isinstance(t, ReleaseScope) and t.scope is nxt.scope) and not isinstance(t, ir.Comment)
    ]
    nstores = [t for t in nbody if isinstance(t, Store)]
    if len(nstores) != 1 or nstores[0] is not nbody[-1] or nstores[0].atomic is not None:
      break
    nst = nstores[0]
    if nst.buf.uid not in binfo.local_allocs or nst.buf.uid in binfo.escapes or nst.buf.type.elt.kind != "f":
      break
    if any(isinstance(t, IndexReduce) for t in nbody[:-1]):
      break
    n_idx_uids = {v.uid for v in nxt.index}
    if not _is_pure_general_score_body(nbody[:-1], n_idx_uids) or not is_pure_expr(nst.value):
      break
    # Verify nxt reads gsc.out_buf exclusively at row_major_index and no other statement reads gsc.out_buf
    exp_idx = row_major_index(nxt.index, nxt.shape)
    nf = cand_facts.fork()
    for t in nbody[:-1]:
      nf.record_stmt(t)
    if not nf.same_expr(nst.index, exp_idx):
      break
    if not _all_buf_loads_at(nbody, gsc.out_buf, exp_idx, cand_facts):
      break
    if binfo.readers.get(gsc.out_buf.uid, 0) != _buf_read_counts([nxt], {gsc.out_buf.uid})[gsc.out_buf.uid]:
      break
    # Also ensure cand_hoist doesn't read gsc.out_buf
    if _buf_read_counts(cand_hoist, {gsc.out_buf.uid})[gsc.out_buf.uid] != 0:
      break

    # Compose nxt onto gsc!
    prev_val_var = Var("gsc_s", gsc.elt)
    sub_map: dict[int, Expr] = {a.uid: b for a, b in zip(nxt.index[:-2], gsc.batch_index)}
    sub_map[nxt.index[-2].uid] = gsc.i_var
    sub_map[nxt.index[-1].uid] = gsc.j_var
    cl_n = Cloner(sub_map)
    n_pre_checks = [t for t in nbody[:-1] if isinstance(t, Check)]
    n_pure = [t for t in nbody[:-1] if not isinstance(t, Check)]
    rewritten_stmts = [_replace_buf_loads_stmt(cl_n.stmt(t), gsc.out_buf, prev_val_var) for t in n_pure]
    rewritten_val = _replace_buf_loads_expr(cl_n.expr(nst.value), gsc.out_buf, prev_val_var)
    gsc = _GeneralScoreProducer(
      out_buf=nst.buf,
      elt=nst.buf.type.elt,
      batch_shape=gsc.batch_shape,
      batch_index=gsc.batch_index,
      m_dim=gsc.m_dim,
      n_dim=gsc.n_dim,
      i_var=gsc.i_var,
      j_var=gsc.j_var,
      body_stmts=[*gsc.body_stmts, Assign(prev_val_var, gsc.value_expr), *rewritten_stmts],
      value_expr=rewritten_val,
      pre_checks=[*gsc.pre_checks, *n_pre_checks],
      matched_stmts=[*gsc.matched_stmts, nxt],
      dead_uids=gsc.dead_uids | {nst.buf.uid},
      parallel=gsc.parallel or nxt.parallel,
      loc=gsc.loc or nxt.loc,
    )
    hoisted.extend(cand_hoist)
    step_facts = cand_facts
    pos = scan + 1

  return gsc, pos, hoisted, step_facts


_SCORE_RED_OP_CODES = {"add": 0, "max": 1, "min": 2, "mul": 3}


def _lower_pure_reduce_stmts_to_for_range(stmts: list[Stmt]) -> list[Stmt] | None:
  """Lower pure primitive ``IndexReduce`` statements into scalar ``ForRange`` loops
  so an arbitrary score body can live inside a GPU ``TileStage``."""
  out: list[Stmt] = []
  for s in stmts:
    if isinstance(s, (ir.Comment, ReleaseScope)):
      continue
    if isinstance(s, Assign):
      if isinstance(s.var.type, BufType):
        return None
      out.append(s)
    elif isinstance(s, If):
      th = _lower_pure_reduce_stmts_to_for_range(s.then)
      el = _lower_pure_reduce_stmts_to_for_range(s.orelse)
      if th is None or el is None:
        return None
      out.append(If(s.cond, th, el))
    elif isinstance(s, IndexReduce):
      if s.pre or s.where is not None or s.scope.owned or len(s.folds) != 1:
        return None
      f = s.folds[0]
      if f.combine or f.carries or f.op not in _SCORE_RED_OP_CODES:
        return None
      inner = _lower_pure_reduce_stmts_to_for_range(s.body)
      if inner is None:
        return None
      elt = f.result.type.strong
      if f.init is not None:
        init_e = cast(f.init, elt)
      elif f.op == "add":
        init_e = Const(0.0 if elt.kind == "f" else 0, elt)
      elif f.op == "mul":
        init_e = Const(1.0 if elt.kind == "f" else 1, elt)
      elif f.op == "max" and elt.kind == "f":
        init_e = Const(float("-inf"), elt)
      elif f.op == "min" and elt.kind == "f":
        init_e = Const(float("inf"), elt)
      else:
        return None
      out.append(Assign(f.result, init_e))
      upd = Assign(f.result, ops.prim(f.op, (f.result, cast(f.value, elt)), elt))
      loop_body: list[Stmt] = [*inner, upd]
      for dim, idx_v in zip(reversed(s.shape), reversed(s.index)):
        loop_body = [ForRange(idx_v, ZERO, dim, ONE, loop_body, Scope("loop"))]
      out.extend(loop_body)
    else:
      return None
  return out


def _extract_general_gpu_score_stages(
  gsc: _GeneralScoreProducer,
  b_vars: tuple[Var, ...],
  *,
  q_key: str = "q",
  k_key: str = "k",
) -> tuple[str, Expr, dict[str, TileStage], dict[str, Expr]] | None:
  """Extract GPU SRAM-tiled :class:`MonoidalTilePlan` score stages from ``gsc``.

  1. When ``gsc`` factors into a 1D feature reduction over ``(Q[i, k], K[j, k])``
     (e.g. dot, sqdist, L1 ``|q - k|``, weighted dot, cosine, Cauchy, softcap,
     or any custom pairwise feature combiner + post-score transform), stages
     ``q`` and ``k`` into cooperative shared memory and attaches optional
     ``score_elem`` and ``score_post`` stages.
  2. Otherwise, lowers the entire pure score body into a ``TileStage`` under
     ``stages["score"]`` so GPU kernels still run cooperative SMEM tiling over
     ``V`` and warp/block online-monoid reductions with zero ``O(M*N)`` HBM.
  """
  elt = gsc.elt
  gi_v = Var("gsc_gi", I)
  gj_v = Var("gsc_gj", I)
  sub_b: dict[int, Expr] = {a.uid: b for a, b in zip(gsc.batch_index, b_vars)}
  sub_b[gsc.i_var.uid] = gi_v
  sub_b[gsc.j_var.uid] = gj_v
  cl = Cloner(sub_b)
  c_body = cl.block(gsc.body_stmts)
  c_val = cl.expr(gsc.value_expr)

  # Try factored (Q[i, k], K[j, k]) extraction when there is a unique 1D feature reduction
  red_idxs = [idx for idx, st in enumerate(c_body) if isinstance(st, IndexReduce)]
  if len(red_idxs) == 1:
    r_pos = red_idxs[0]
    pre_stmts = c_body[:r_pos]
    red = c_body[r_pos]
    post_stmts = c_body[r_pos + 1 :]
    assert isinstance(red, IndexReduce)
    if (
      len(red.shape) == 1
      and len(red.folds) == 1
      and red.where is None
      and not red.pre
      and not red.scope.owned
      and all(isinstance(t, (Assign, ir.Comment)) for t in pre_stmts)
      and all(isinstance(t, (Assign, ir.Comment)) for t in red.body)
      and all(isinstance(t, (Assign, If, ir.Comment)) for t in post_stmts)
    ):
      fold = red.folds[0]
      k_var = red.index[0]
      k_dim = red.shape[0]
      if (
        not fold.combine
        and not fold.carries
        and fold.op in _SCORE_RED_OP_CODES
        and fold.a.type.strong == elt
        and not _expr_uses_uids(k_dim, {gi_v.uid, gj_v.uid})
      ):
        all_assigns = [t for t in (*pre_stmts, *red.body) if isinstance(t, Assign)]
        assign_map = {t.var.uid: t for t in all_assigns}
        order_map = {t.var.uid: idx for idx, t in enumerate(all_assigns)}
        val_map = {t.var.uid: t.value for t in all_assigns}
        resolved_fv = _resolve_local(fold.value, val_map)

        row_leaves: list[Expr] = []
        col_leaves: list[Expr] = []

        def _collect_leaves(ex: Expr) -> None:
          has_ld = any(isinstance(x, Load) for x in ir.walk_expr(ex))
          ui = _expr_uses_uids(ex, {gi_v.uid})
          uj = _expr_uses_uids(ex, {gj_v.uid})
          uk = _expr_uses_uids(ex, {k_var.uid})
          if has_ld and uk and ui and not uj and is_pure_expr(ex):
            if not any(ir.same(ex, prev) for prev in row_leaves):
              row_leaves.append(ex)
            return
          if has_ld and uk and uj and not ui and is_pure_expr(ex):
            if not any(ir.same(ex, prev) for prev in col_leaves):
              col_leaves.append(ex)
            return
          if isinstance(ex, Prim):
            for a in ex.args:
              _collect_leaves(a)
          elif isinstance(ex, ir.Cast):
            _collect_leaves(ex.arg)
          elif isinstance(ex, ir.RtCall):
            for a in ex.args:
              _collect_leaves(a)

        _collect_leaves(resolved_fv)

        if len(row_leaves) == 1 and len(col_leaves) == 1:
          r_leaf, c_leaf = row_leaves[0], col_leaves[0]
          if r_leaf.type.kind == "f" and c_leaf.type.kind == "f":
            qa_v = Var("gse_a", elt)
            kb_v = Var("gse_b", elt)
            k_elem_v = Var("gse_k", I)

            def _subst_leaves(ex: Expr) -> Expr:
              if ir.same(ex, r_leaf):
                return qa_v if r_leaf.type.strong == elt else cast(qa_v, r_leaf.type.strong)
              if ir.same(ex, c_leaf):
                return kb_v if c_leaf.type.strong == elt else cast(kb_v, c_leaf.type.strong)
              if isinstance(ex, Var) and ex.uid == k_var.uid:
                return k_elem_v
              if isinstance(ex, Prim):
                return Prim(ex.op, tuple(_subst_leaves(a) for a in ex.args), ex.type)
              if isinstance(ex, ir.Cast):
                return ir.Cast(_subst_leaves(ex.arg), ex.type)
              if isinstance(ex, Load):
                return Load(ex.buf, _subst_leaves(ex.index))
              if isinstance(ex, ir.RtCall):
                return ir.RtCall(ex.name, tuple(_subst_leaves(a) for a in ex.args), ex.type, ex.pure)
              return ex

            elem_expr = _subst_leaves(resolved_fv)
            if not _expr_uses_uids(elem_expr, {gi_v.uid, gj_v.uid}) and is_pure_expr(elem_expr):
              q_st = _build_stage(cast(r_leaf, elt), (gi_v, k_var), (gsc.m_dim, k_dim), assign_map, order_map, q_key)
              k_st = _build_stage(cast(c_leaf, elt), (gj_v, k_var), (gsc.n_dim, k_dim), assign_map, order_map, k_key)
              stages: dict[str, TileStage] = {q_key: q_st, k_key: k_st}
              aux: dict[str, Expr] = {}

              # Recognize plain dot / sqdist contractions to keep hardware fast paths intact
              is_zero_init = isinstance(fold.init, Const) and float(fold.init.value) == 0.0
              score_op = "general"
              if fold.op == "add" and is_zero_init:
                if (
                  isinstance(elem_expr, Prim)
                  and elem_expr.op == "mul"
                  and len(elem_expr.args) == 2
                  and (
                    (elem_expr.args[0] is qa_v and elem_expr.args[1] is kb_v)
                    or (elem_expr.args[0] is kb_v and elem_expr.args[1] is qa_v)
                  )
                ):
                  score_op = "dot"
                elif (
                  isinstance(elem_expr, Prim)
                  and elem_expr.op == "mul"
                  and len(elem_expr.args) == 2
                  and isinstance(elem_expr.args[0], Prim)
                  and elem_expr.args[0].op == "sub"
                  and ir.same(elem_expr.args[0], elem_expr.args[1])
                  and (
                    (elem_expr.args[0].args[0] is qa_v and elem_expr.args[0].args[1] is kb_v)
                    or (elem_expr.args[0].args[0] is kb_v and elem_expr.args[0].args[1] is qa_v)
                  )
                ):
                  score_op = "sqdist"
                elif (
                  isinstance(elem_expr, Prim)
                  and elem_expr.op == "pow"
                  and len(elem_expr.args) == 2
                  and isinstance(elem_expr.args[1], Const)
                  and float(elem_expr.args[1].value) == 2.0
                  and isinstance(elem_expr.args[0], Prim)
                  and elem_expr.args[0].op == "sub"
                  and (
                    (elem_expr.args[0].args[0] is qa_v and elem_expr.args[0].args[1] is kb_v)
                    or (elem_expr.args[0].args[0] is kb_v and elem_expr.args[0].args[1] is qa_v)
                  )
                ):
                  score_op = "sqdist"

              if score_op == "general":
                stages["score_elem"] = TileStage(
                  Var("st_score_elem", BufType(elt)),
                  (ONE, ONE, k_dim),
                  (qa_v, kb_v, k_elem_v),
                  [],
                  cast(elem_expr, elt),
                  Scope("stage"),
                )
                if fold.op != "add":
                  aux["score_reduce_op"] = Const(_SCORE_RED_OP_CODES[fold.op], I)
                if fold.init is not None:
                  if not (fold.op == "add" and is_zero_init):
                    aux["score_reduce_init"] = cast(fold.init, elt)
                elif fold.op == "max":
                  aux["score_reduce_init"] = Const(float("-inf"), elt)
                elif fold.op == "min":
                  aux["score_reduce_init"] = Const(float("inf"), elt)
                elif fold.op == "mul":
                  aux["score_reduce_init"] = Const(1.0, elt)

              # Package any post-reduction score transform into stages["score_post"]
              if post_stmts or c_val is not fold.result:
                raw_v = Var("gsp_s", elt)
                pi_v = Var("gsp_i", I)
                pj_v = Var("gsp_j", I)
                p_cl = Cloner({fold.result.uid: raw_v, gi_v.uid: pi_v, gj_v.uid: pj_v})
                # Include any pre_stmts referenced by post_stmts or c_val
                post_used: set[int] = set()
                for st_p in post_stmts:
                  for sub_p in ir.walk_stmts([st_p]):
                    for ex_p in ir.stmt_exprs(sub_p):
                      for nd_p in ir.walk_expr(ex_p):
                        if isinstance(nd_p, Var):
                          post_used.add(nd_p.uid)
                for nd_p in ir.walk_expr(c_val):
                  if isinstance(nd_p, Var):
                    post_used.add(nd_p.uid)
                needed_pre: list[Stmt] = []
                for ps in reversed(pre_stmts):
                  if isinstance(ps, Assign) and ps.var.uid in post_used:
                    needed_pre.append(ps)
                    for nd_p in ir.walk_expr(ps.value):
                      if isinstance(nd_p, Var):
                        post_used.add(nd_p.uid)
                needed_pre.reverse()
                all_post_in = [*needed_pre, *[t for t in post_stmts if not isinstance(t, ir.Comment)]]
                for v_d in defined(all_post_in).values():
                  p_cl.var(v_d)
                p_body = [p_cl.stmt(t) for t in all_post_in]
                p_val = cast(p_cl.expr(c_val), elt)
                stages["score_post"] = TileStage(
                  Var("st_score_post", BufType(elt)),
                  (ONE, gsc.m_dim, gsc.n_dim),
                  (raw_v, pi_v, pj_v),
                  p_body,
                  p_val,
                  Scope("stage"),
                )
              return score_op, k_dim, stages, aux

  # General unfactored fallback: lower pure score body into stages["score"]
  lowered_body = _lower_pure_reduce_stmts_to_for_range(c_body)
  if lowered_body is None:
    return None
  score_st = TileStage(
    Var("st_score", BufType(elt)),
    (gsc.m_dim, gsc.n_dim),
    (gi_v, gj_v),
    lowered_body,
    cast(c_val, elt),
    Scope("stage"),
  )
  return "general", ONE, {"score": score_st}, {}


def _build_general_softmax_attn_tile(
  gsc: _GeneralScoreProducer,
  o_buf: Var,
  d_dim: Expr,
  v_stage: TileStage,
  v_batch: tuple[Var, ...],
  m_buf: Var | None,
  l_buf: Var | None,
  *,
  facts: IndexFacts | None = None,
  cpu_blas: bool = False,
  cpu_tiled: bool = False,
) -> IndexTile:
  """Build a portable CPU streaming + GPU SRAM-tiled 1-pass online ``(m, l, O)``
  ``IndexTile`` for arbitrary pairwise score producers & post-score transforms."""
  elt = gsc.elt
  shape = (*gsc.batch_shape, gsc.m_dim)
  tile_shape: tuple[Expr | None, ...] = (ONE,) * len(shape)
  origin = tuple(Var("gfo", I) for _ in shape)
  extent = tuple(Var("gfe", I) for _ in shape)
  b_vars = origin[:-1]
  i_var = origin[-1]
  v_st = _rebind_stage_batch(v_stage, v_batch, b_vars)

  body: list[Stmt] = []
  scope = Scope("loop")
  row_flat = row_major_index((*b_vars, i_var), shape)
  o_row_base = Var("gfo_base", I)
  body.append(Assign(o_row_base, imul(row_flat, d_dim)))

  zero_c = Const(0.0, elt)
  one_c = Const(1.0, elt)
  d0 = Var("gfd0", I)
  body.append(ForRange(d0, ZERO, d_dim, ONE, [Store(o_buf, iadd(o_row_base, d0), zero_c)], Scope("loop"), simd=True))

  m_acc = Var("gfm_acc", elt)
  l_acc = Var("gfl_acc", elt)
  body.append(Assign(m_acc, Const(float("-inf"), elt)))
  body.append(Assign(l_acc, zero_c))

  j_lp = Var("gfj", I)
  j_blk: list[Stmt] = []
  s_val = gsc.emit_score(b_vars, i_var, j_lp, j_blk, scope)
  s_cur = Var("gfs_cur", elt)
  j_blk.append(Assign(s_cur, s_val))

  m_new = Var("gfm_new", elt)
  alpha = Var("gfalpha", elt)
  beta = Var("gfbeta", elt)
  is_first = cmp("eq", j_lp, ZERO)
  j_blk.append(Assign(m_new, ops.select(is_first, s_cur, ops.prim("max", (m_acc, s_cur), elt))))
  j_blk.append(
    Assign(alpha, ops.select(is_first, zero_c, ops.prim("exp", (ops.prim("sub", (m_acc, m_new), elt),), elt)))
  )
  j_blk.append(Assign(beta, ops.select(is_first, one_c, ops.prim("exp", (ops.prim("sub", (s_cur, m_new), elt),), elt))))
  j_blk.append(Assign(l_acc, ops.prim("add", (ops.prim("mul", (l_acc, alpha), elt), beta), elt)))
  j_blk.append(Assign(m_acc, m_new))

  d_lp = Var("gfd", I)
  d_blk: list[Stmt] = []
  vv = _inline_stage(v_st, (j_lp, d_lp), d_blk)
  o_pos = iadd(o_row_base, d_lp)
  d_blk.append(
    Store(
      o_buf,
      o_pos,
      ops.prim("add", (ops.prim("mul", (Load(o_buf, o_pos), alpha), elt), ops.prim("mul", (beta, vv), elt)), elt),
    )
  )
  j_blk.append(ForRange(d_lp, ZERO, d_dim, ONE, d_blk, Scope("loop"), simd=True))
  body.append(ForRange(j_lp, ZERO, gsc.n_dim, ONE, j_blk, Scope("loop")))

  inv_l = Var("gfinv_l", elt)
  body.append(Assign(inv_l, ops.prim("div", (one_c, l_acc), elt)))
  d_end = Var("gfd_end", I)
  end_pos = iadd(o_row_base, d_end)
  body.append(
    ForRange(
      d_end,
      ZERO,
      d_dim,
      ONE,
      [Store(o_buf, end_pos, ops.prim("mul", (Load(o_buf, end_pos), inv_l), elt))],
      Scope("loop"),
      simd=True,
    )
  )
  if m_buf is not None:
    body.append(Store(m_buf, row_flat, m_acc))
  if l_buf is not None:
    body.append(Store(l_buf, row_flat, l_acc))
  body.append(ReleaseScope(scope))

  gpu_plan: MonoidalTilePlan | None = None
  extracted = _extract_general_gpu_score_stages(gsc, b_vars, q_key="q", k_key="k")
  if extracted is not None:
    sc_op, k_dim_g, sc_stages, sc_aux = extracted
    sc_stages["v"] = v_st
    if (
      (cpu_blas or cpu_tiled)
      and facts is not None
      and elt.name in ("float32", "float64")
      and sc_op in ("dot", "sqdist")
      and "q" in sc_stages
      and "k" in sc_stages
    ):
      _attach_cpu_flash_dense_aux(sc_aux, sc_stages["q"], sc_stages["k"], v_st, b_vars, elt, facts, cpu_blas=cpu_blas)
    out_bufs: dict[str, Var] = {"o": o_buf}
    if m_buf is not None:
      out_bufs["m"] = m_buf
    if l_buf is not None:
      out_bufs["l"] = l_buf
    gpu_plan = MonoidalTilePlan(
      kind="flash_monoid",
      elt=elt,
      batch_shape=gsc.batch_shape,
      batch_index=b_vars,
      m_dim=gsc.m_dim,
      n_dim=gsc.n_dim,
      k_dim=k_dim_g,
      d_dim=d_dim,
      stages=sc_stages,
      score_op=sc_op,
      out_bufs=out_bufs,
      aux_exprs=sc_aux,
    )

  return IndexTile(
    shape=shape,
    tile_shape=tile_shape,
    origin=origin,
    extent=extent,
    stages=[],
    body=body,
    scope=scope,
    level="shared",
    parallel=gsc.parallel,
    loc=gsc.loc,
    monoidal_tile=gpu_plan,
  )


def _build_general_direct_attn_tile(
  gsc: _GeneralScoreProducer,
  o_buf: Var,
  d_dim: Expr,
  v_stage: TileStage,
  v_batch: tuple[Var, ...],
) -> IndexTile:
  """Build a portable CPU streaming + GPU SRAM-tiled ``O[b.., i, d] = sum_j W(i, j) * V[b.., j, d]``
  ``IndexTile`` (e.g. sigmoid attention, unnormalized RBF / Cauchy kernel smoothing) with zero ``O(M*N)`` HBM."""
  elt = gsc.elt
  shape = (*gsc.batch_shape, gsc.m_dim)
  tile_shape: tuple[Expr | None, ...] = (ONE,) * len(shape)
  origin = tuple(Var("gdo", I) for _ in shape)
  extent = tuple(Var("gde", I) for _ in shape)
  b_vars = origin[:-1]
  i_var = origin[-1]
  v_st = _rebind_stage_batch(v_stage, v_batch, b_vars)

  body: list[Stmt] = []
  scope = Scope("loop")
  row_flat = row_major_index((*b_vars, i_var), shape)
  o_row_base = Var("gdo_base", I)
  body.append(Assign(o_row_base, imul(row_flat, d_dim)))

  zero_c = Const(0.0, elt)
  d0 = Var("gdd0", I)
  body.append(ForRange(d0, ZERO, d_dim, ONE, [Store(o_buf, iadd(o_row_base, d0), zero_c)], Scope("loop"), simd=True))

  j_lp = Var("gdj", I)
  j_blk: list[Stmt] = []
  w_val = gsc.emit_score(b_vars, i_var, j_lp, j_blk, scope)
  w_cur = Var("gdw_cur", elt)
  j_blk.append(Assign(w_cur, w_val))

  d_lp = Var("gdd", I)
  d_blk: list[Stmt] = []
  vv = _inline_stage(v_st, (j_lp, d_lp), d_blk)
  o_pos = iadd(o_row_base, d_lp)
  d_blk.append(Store(o_buf, o_pos, ops.prim("add", (Load(o_buf, o_pos), ops.prim("mul", (w_cur, vv), elt)), elt)))
  j_blk.append(ForRange(d_lp, ZERO, d_dim, ONE, d_blk, Scope("loop"), simd=True))
  body.append(ForRange(j_lp, ZERO, gsc.n_dim, ONE, j_blk, Scope("loop")))
  body.append(ReleaseScope(scope))

  gpu_plan: MonoidalTilePlan | None = None
  extracted = _extract_general_gpu_score_stages(gsc, b_vars, q_key="q", k_key="k")
  if extracted is not None:
    sc_op, k_dim_g, sc_stages, sc_aux = extracted
    sc_stages["v"] = v_st
    sc_aux["direct_weight"] = Const(1, I)
    gpu_plan = MonoidalTilePlan(
      kind="flash_monoid",
      elt=elt,
      batch_shape=gsc.batch_shape,
      batch_index=b_vars,
      m_dim=gsc.m_dim,
      n_dim=gsc.n_dim,
      k_dim=k_dim_g,
      d_dim=d_dim,
      stages=sc_stages,
      score_op=sc_op,
      out_bufs={"o": o_buf},
      aux_exprs=sc_aux,
    )

  return IndexTile(
    shape=shape,
    tile_shape=tile_shape,
    origin=origin,
    extent=extent,
    stages=[],
    body=body,
    scope=scope,
    level="shared",
    parallel=gsc.parallel,
    loc=gsc.loc,
    monoidal_tile=gpu_plan,
  )


def _is_lse_nan_fix_assign(st: Stmt, m_uids: set[int], s_uids: set[int]) -> bool:
  """Recognize the ``nan_fix`` select ``s_var = select(isinf(m) or (m != m), nan, s_raw)`` emitted by online LSE."""
  if not isinstance(st, Assign) or not isinstance(st.value, Prim) or st.value.op != "select" or len(st.value.args) != 3:
    return False
  cond, t_br, f_br = st.value.args
  if not (isinstance(f_br, Var) and f_br.uid in s_uids):
    return False
  if not (isinstance(t_br, Const) and isinstance(t_br.value, float) and t_br.value != t_br.value):
    return False
  return _expr_uses_uids(cond, m_uids)


def _match_single_map_lse(
  s: Stmt,
  in_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
  *,
  fast_math: bool = False,
) -> tuple[Var, list[Stmt], Expr | None, tuple[Var, ...], Var] | None:
  """Match a single vertically-fused ``IndexMap(*batch, M)`` doing either:
  * 2-pass: ``m = reduce_j(max, S[b.., i, j]); l = reduce_j(add, [w *] exp(S[b.., i, j] - m)); out[b.., i] = m + log(l)``, OR
  * 1-pass: ``(m, l) = reduce_j(online_lse, (S[b.., i, j], [w])); out[b.., i] = m + log(l)``."""
  if not isinstance(s, IndexMap) or s.ordered or s.scope.owned:
    return None
  if facts.same_shape(s.shape, (*batch_shape, m_dim)):
    row_idx = s.index
  elif (
    len(s.shape) == len(batch_shape) + 2
    and facts.same_shape(s.shape[:-1], (*batch_shape, m_dim))
    and isinstance(s.shape[-1], Const)
    and s.shape[-1].value == 1
  ):
    row_idx = s.index[:-1]
  else:
    return None
  body = _unwrap_nonempty_if(s.body, n_dim, facts)
  reds = [i for i, t in enumerate(body) if isinstance(t, IndexReduce)]
  stores = [t for t in body if isinstance(t, Store)]
  if len(stores) != 1 or any(not isinstance(t, (Assign, IndexReduce, Store, Check, ir.Comment)) for t in body):
    return None
  st = stores[0]
  if st.atomic is not None:
    return None

  # --- 1-pass online_lse form ---
  if len(reds) == 1:
    r1 = body[reds[0]]
    assert isinstance(r1, IndexReduce)
    if len(r1.shape) != 1 or not facts.same_expr(r1.shape[0], n_dim) or len(r1.folds) != 1 or r1.where is not None:
      return None
    f1 = r1.folds[0]
    from ..ssa.autodiff import _is_online_lse_fold

    if not _is_online_lse_fold(f1):
      return None
    carry = f1.carries[0]
    f_facts = facts.fork()
    vals: dict[int, Expr] = {}
    for t in body[: reds[0]] + r1.body:
      f_facts.record_stmt(t)
      if isinstance(t, Assign):
        vals[t.var.uid] = t.value
    expected_r1 = row_major_index((*row_idx, r1.index[0]), (*batch_shape, m_dim, n_dim))
    row_flat = row_major_index(row_idx, (*batch_shape, m_dim))
    v1 = _resolve_local(f1.value, vals)
    if not (isinstance(v1, Load) and v1.buf is in_buf and f_facts.same_expr(v1.index, expected_r1)):
      return None
    w_raw = _resolve_local(carry.value, vals)
    if isinstance(w_raw, Const) and float(w_raw.value) == 1.0:
      w_expr: Expr | None = None
    elif (
      is_pure_expr(w_raw) and not _expr_uses_uids(w_raw, {in_buf.uid}) and _is_weight_overflow_safe(w_raw, fast_math)
    ):
      w_expr = w_raw
    else:
      return None
    m_uids: set[int] = {f1.result.uid}
    s_uids: set[int] = {carry.result.uid}
    after_vals = dict(vals)
    for t in body[reds[0] + 1 :]:
      f_facts.record_stmt(t)
      if isinstance(t, Assign):
        if isinstance(t.value, Var) and t.value.uid in m_uids:
          m_uids.add(t.var.uid)
        elif (isinstance(t.value, Var) and t.value.uid in s_uids) or _is_lse_nan_fix_assign(t, m_uids, s_uids):
          s_uids.add(t.var.uid)
        else:
          after_vals[t.var.uid] = t.value
    if not f_facts.same_expr(st.index, row_flat):
      return None
    ov = _resolve_local(st.value, after_vals)
    if not (isinstance(ov, Prim) and ov.op == "add" and len(ov.args) == 2):
      return None
    oa, ob = ov.args
    is_lse = (
      isinstance(oa, Var)
      and oa.uid in m_uids
      and isinstance(ob, Prim)
      and ob.op == "log"
      and len(ob.args) == 1
      and isinstance(ob.args[0], Var)
      and ob.args[0].uid in s_uids
    ) or (
      isinstance(ob, Var)
      and ob.uid in m_uids
      and isinstance(oa, Prim)
      and oa.op == "log"
      and len(oa.args) == 1
      and isinstance(oa.args[0], Var)
      and oa.args[0].uid in s_uids
    )
    if not is_lse:
      return None
    w_prefix: list[Stmt] = []
    if w_expr is not None:
      for t in body[: reds[0]] + r1.body:
        if isinstance(t, Assign) and not _expr_uses_uids(t.value, {in_buf.uid, f1.result.uid}):
          w_prefix.append(t)
    return st.buf, w_prefix, w_expr, row_idx, r1.index[0]

  if len(reds) != 2:
    return None
  r1, r2 = body[reds[0]], body[reds[1]]
  assert isinstance(r1, IndexReduce) and isinstance(r2, IndexReduce)
  if (
    len(r1.shape) != 1
    or len(r2.shape) != 1
    or not facts.same_expr(r1.shape[0], n_dim)
    or not facts.same_expr(r2.shape[0], n_dim)
    or len(r1.folds) != 1
    or len(r2.folds) != 1
  ):
    return None
  f1, f2 = r1.folds[0], r2.folds[0]
  if f1.op != "max" or f1.init is not None or f1.combine or f1.carries:
    return None
  if f2.op != "add" or f2.combine or f2.carries or not (isinstance(f2.init, Const) and float(f2.init.value) == 0.0):
    return None

  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body + r1.body + r2.body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  expected_r1 = row_major_index((*row_idx, r1.index[0]), (*batch_shape, m_dim, n_dim))
  expected_r2 = row_major_index((*row_idx, r2.index[0]), (*batch_shape, m_dim, n_dim))
  row_flat = row_major_index(row_idx, (*batch_shape, m_dim))

  v1 = _resolve_local(f1.value, vals)
  if not (isinstance(v1, Load) and v1.buf is in_buf and f_facts.same_expr(v1.index, expected_r1)):
    return None

  def _is_exp_sub_m(ex: Expr) -> bool:
    if not (isinstance(ex, Prim) and ex.op == "exp" and len(ex.args) == 1):
      return False
    sub_e = ex.args[0]
    if not (isinstance(sub_e, Prim) and sub_e.op == "sub" and len(sub_e.args) == 2):
      return False
    ld, rhs = sub_e.args
    return rhs is f1.result and isinstance(ld, Load) and ld.buf is in_buf and f_facts.same_expr(ld.index, expected_r2)

  v2 = _resolve_local(f2.value, vals)
  w_expr: Expr | None = None
  if _is_exp_sub_m(v2):
    w_expr = None
  elif isinstance(v2, Prim) and v2.op == "mul" and len(v2.args) == 2:
    a, b = v2.args
    if (
      _is_exp_sub_m(a)
      and is_pure_expr(b)
      and not _expr_uses_uids(b, {in_buf.uid})
      and _is_weight_overflow_safe(b, fast_math)
    ):
      w_expr = b
    elif (
      _is_exp_sub_m(b)
      and is_pure_expr(a)
      and not _expr_uses_uids(a, {in_buf.uid})
      and _is_weight_overflow_safe(a, fast_math)
    ):
      w_expr = a
    else:
      return None
  else:
    return None

  if not f_facts.same_expr(st.index, row_flat):
    return None
  ov = _resolve_local(st.value, vals)
  if not (isinstance(ov, Prim) and ov.op == "add" and len(ov.args) == 2):
    return None
  oa, ob = ov.args
  is_lse = (oa is f1.result and isinstance(ob, Prim) and ob.op == "log" and ob.args == (f2.result,)) or (
    ob is f1.result and isinstance(oa, Prim) and oa.op == "log" and oa.args == (f2.result,)
  )
  if not is_lse:
    return None
  w_prefix: list[Stmt] = []
  if w_expr is not None:
    for t in body[: reds[1]] + r2.body:
      if isinstance(t, Assign) and not _expr_uses_uids(t.value, {in_buf.uid, f1.result.uid}):
        w_prefix.append(t)
  return st.buf, w_prefix, w_expr, row_idx, r2.index[0]


def _match_row_weighted_sum_exp_map(
  s: Stmt,
  in_buf: Var,
  m_buf: Var | None,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
  *,
  fused_sub_m: bool,
  fast_math: bool = False,
) -> tuple[Var, Var | None, list[Stmt], Expr | None, tuple[Var, ...], Var] | None:
  """Match ``out[b.., i] = [m + log(] reduce_j(add, [w_expr *] exp(in_buf[b..,i,j] [- m_buf[b..,i]])) [)]``.
  Returns ``(out_buf, s_buf_or_None, weight_prefix_stmts, weight_expr_or_None, row_idx, j_var)`` or ``None``."""
  if not isinstance(s, IndexMap) or s.ordered or s.scope.owned:
    return None
  if facts.same_shape(s.shape, (*batch_shape, m_dim)):
    row_idx = s.index
  elif (
    len(s.shape) == len(batch_shape) + 2
    and facts.same_shape(s.shape[:-1], (*batch_shape, m_dim))
    and isinstance(s.shape[-1], Const)
    and s.shape[-1].value == 1
  ):
    row_idx = s.index[:-1]
  else:
    return None
  body = _unwrap_nonempty_if(s.body, n_dim, facts)
  reds = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  if len(reds) != 1:
    return None
  r_pos = reds[0]
  red = body[r_pos]
  assert isinstance(red, IndexReduce)
  if len(red.shape) != 1 or not facts.same_expr(red.shape[0], n_dim) or len(red.folds) != 1:
    return None
  f = red.folds[0]
  if f.op != "add" or f.combine or f.carries or not (isinstance(f.init, Const) and float(f.init.value) == 0.0):
    return None

  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body[:r_pos] + red.body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  fv = _resolve_local(f.value, vals)
  expected_r = row_major_index((*row_idx, red.index[0]), (*batch_shape, m_dim, n_dim))
  row_flat = row_major_index(row_idx, (*batch_shape, m_dim))

  def _is_exp_score(ex: Expr) -> bool:
    if not (isinstance(ex, Prim) and ex.op == "exp" and len(ex.args) == 1):
      return False
    inner = ex.args[0]
    if fused_sub_m:
      if not (isinstance(inner, Prim) and inner.op == "sub" and len(inner.args) == 2):
        return False
      ld, ml = inner.args
      return (
        isinstance(ld, Load)
        and ld.buf is in_buf
        and f_facts.same_expr(ld.index, expected_r)
        and m_buf is not None
        and isinstance(ml, Load)
        and ml.buf is m_buf
        and f_facts.same_expr(ml.index, row_flat)
      )
    return isinstance(inner, Load) and inner.buf is in_buf and f_facts.same_expr(inner.index, expected_r)

  weight_expr: Expr | None = None
  if _is_exp_score(fv):
    weight_expr = None
  elif isinstance(fv, Prim) and fv.op == "mul" and len(fv.args) == 2:
    a, b = fv.args
    if (
      _is_exp_score(a)
      and is_pure_expr(b)
      and not _expr_uses_uids(b, {in_buf.uid})
      and _is_weight_overflow_safe(b, fast_math)
    ):
      weight_expr = b
    elif (
      _is_exp_score(b)
      and is_pure_expr(a)
      and not _expr_uses_uids(a, {in_buf.uid})
      and _is_weight_overflow_safe(a, fast_math)
    ):
      weight_expr = a
    else:
      return None
  else:
    return None

  after = body[r_pos + 1 :]
  stores = [t for t in after if isinstance(t, Store)]
  if not (1 <= len(stores) <= 2) or any(not isinstance(t, (Assign, Store, ir.Comment)) for t in after):
    return None
  s_buf: Var | None = None
  lse_buf: Var | None = None
  a_vals = dict(vals)
  for t in after:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      a_vals[t.var.uid] = t.value
  for st in stores:
    if st.atomic is not None or not f_facts.same_expr(st.index, row_flat):
      return None
    ov = _resolve_local(st.value, a_vals)
    if ov is f.result:
      s_buf = st.buf
    elif (
      m_buf is not None
      and isinstance(ov, Prim)
      and ov.op == "add"
      and len(ov.args) == 2
      and (
        (
          isinstance(ov.args[0], Prim)
          and ov.args[0].op == "log"
          and ov.args[0].args == (f.result,)
          and isinstance(ov.args[1], Load)
          and ov.args[1].buf is m_buf
          and f_facts.same_expr(ov.args[1].index, row_flat)
        )
        or (
          isinstance(ov.args[1], Prim)
          and ov.args[1].op == "log"
          and ov.args[1].args == (f.result,)
          and isinstance(ov.args[0], Load)
          and ov.args[0].buf is m_buf
          and f_facts.same_expr(ov.args[0].index, row_flat)
        )
      )
    ):
      lse_buf = st.buf
    else:
      return None
  if s_buf is None and lse_buf is None:
    return None
  # Collect pure prefix assigns needed for weight_expr (excluding in_buf / m_buf loads)
  w_prefix: list[Stmt] = []
  if weight_expr is not None:
    for t in body[:r_pos] + red.body:
      if isinstance(t, Assign) and not _expr_uses_uids(t.value, {in_buf.uid} | ({m_buf.uid} if m_buf else set())):
        w_prefix.append(t)
  return (
    lse_buf if lse_buf is not None else s_buf,
    (s_buf if lse_buf is not None else None),
    w_prefix,
    weight_expr,
    row_idx,
    red.index[0],
  )


def _build_general_lse_cluster_tile(
  gsc: _GeneralScoreProducer,
  *,
  m_buf: Var | None,
  s_buf: Var | None,
  lse_buf: Var | None,
  picked_buf: Var | None,
  picked_shifted: bool,
  picked_out_index: tuple[Var, ...] | None,
  picked_prefix: list[Stmt],
  picked_idx_j: Expr | None,
  row_sum_buf: Var | None,
  row_sum_scale: Expr | None,
  weight_prefix: list[Stmt],
  weight_expr: Expr | None,
  weight_row_idx: tuple[Var, ...] | None,
  weight_j_var: Var | None,
  facts: IndexFacts | None = None,
  cpu_blas: bool = False,
  cpu_tiled: bool = False,
) -> IndexTile:
  """Build ONE portable streaming ``IndexTile`` computing any subset of online LSE
  (optionally weighted), ``m``, ``l = sum(w * exp(S - m))``, target gather ``picked``,
  and ``row_sum / row_mean`` in a single pass over ``j in [0, N)`` with zero ``O(M*N)`` HBM."""
  elt = gsc.elt
  shape = (*gsc.batch_shape, gsc.m_dim)
  tile_shape: tuple[Expr | None, ...] = (ONE,) * len(shape)
  origin = tuple(Var("glo", I) for _ in shape)
  extent = tuple(Var("gle", I) for _ in shape)
  b_vars = origin[:-1]
  i_var = origin[-1]

  body: list[Stmt] = []
  scope = Scope("loop")
  row_flat = row_major_index((*b_vars, i_var), shape)
  zero_c = Const(0.0, elt)
  one_c = Const(1.0, elt)

  tgt_var: Var | None = None
  if picked_buf is not None and picked_idx_j is not None and picked_out_index is not None:
    p_cl = Cloner({v.uid: o for v, o in zip(picked_out_index, origin)})
    for v in defined(picked_prefix).values():
      p_cl.var(v)
    for st in picked_prefix:
      body.append(p_cl.stmt(st))
    tgt_var = Var("gltgt", I)
    body.append(Assign(tgt_var, p_cl.expr(picked_idx_j)))

  need_lse = any(x is not None for x in (m_buf, s_buf, lse_buf)) or (picked_buf is not None and picked_shifted)
  m_acc = Var("glm_acc", elt)
  l_acc = Var("gll_acc", elt)
  picked_acc = Var("glpick_acc", elt)
  sum_acc = Var("glsum_acc", elt)
  if need_lse:
    body.append(Assign(m_acc, Const(float("-inf"), elt)))
    body.append(Assign(l_acc, zero_c))
  if tgt_var is not None:
    body.append(Assign(picked_acc, zero_c))
  if row_sum_buf is not None:
    body.append(Assign(sum_acc, zero_c))

  j_lp = Var("glj", I)
  j_blk: list[Stmt] = []
  s_val = gsc.emit_score(b_vars, i_var, j_lp, j_blk, scope)
  s_cur = Var("gls_cur", elt)
  j_blk.append(Assign(s_cur, s_val))

  if need_lse:
    if weight_expr is not None and weight_row_idx is not None and weight_j_var is not None:
      w_sub = {v.uid: o for v, o in zip(weight_row_idx, origin)}
      w_sub[weight_j_var.uid] = j_lp
      w_cl = Cloner(w_sub)
      for v in defined(weight_prefix).values():
        w_cl.var(v)
      j_blk.extend(w_cl.stmt(t) for t in weight_prefix)
      w_cur: Expr = cast(w_cl.expr(weight_expr), elt)
    else:
      w_cur = one_c
    m_new = Var("glm_new", elt)
    is_first = cmp("eq", j_lp, ZERO)
    j_blk.append(Assign(m_new, ops.select(is_first, s_cur, ops.prim("max", (m_acc, s_cur), elt))))
    j_blk.append(
      Assign(
        l_acc,
        ops.select(
          is_first,
          w_cur,
          ops.prim(
            "add",
            (
              ops.prim("mul", (l_acc, ops.prim("exp", (ops.prim("sub", (m_acc, m_new), elt),), elt)), elt),
              ops.prim("mul", (w_cur, ops.prim("exp", (ops.prim("sub", (s_cur, m_new), elt),), elt)), elt),
            ),
            elt,
          ),
        ),
      )
    )
    j_blk.append(Assign(m_acc, m_new))

  if tgt_var is not None:
    j_blk.append(Assign(picked_acc, ops.select(cmp("eq", j_lp, tgt_var), s_cur, picked_acc)))
  if row_sum_buf is not None:
    j_blk.append(Assign(sum_acc, ops.prim("add", (sum_acc, s_cur), elt)))

  body.append(ForRange(j_lp, ZERO, gsc.n_dim, ONE, j_blk, Scope("loop")))

  if m_buf is not None:
    body.append(Store(m_buf, row_flat, m_acc))
  if s_buf is not None:
    body.append(Store(s_buf, row_flat, l_acc))
  if lse_buf is not None:
    body.append(Store(lse_buf, row_flat, ops.prim("add", (m_acc, ops.prim("log", (l_acc,), elt)), elt)))
  if picked_buf is not None and tgt_var is not None:
    pv = ops.prim("sub", (picked_acc, m_acc), elt) if picked_shifted else picked_acc
    body.append(Store(picked_buf, row_flat, pv))
  if row_sum_buf is not None:
    sv = ops.prim("mul", (sum_acc, cast(row_sum_scale, elt)), elt) if row_sum_scale is not None else sum_acc
    body.append(Store(row_sum_buf, row_flat, sv))
  body.append(ReleaseScope(scope))

  gpu_plan: MonoidalTilePlan | None = None
  if need_lse:
    # Attach GPU MonoidalTilePlan(kind="monoid_lse") when target gather is absent
    # or is a pure check-free target buffer load.
    can_gpu = True
    lse_aux: dict[str, Expr] = {}
    if picked_buf is not None:
      can_gpu = False
      if (
        picked_idx_j is not None
        and picked_out_index is not None
        and not any(isinstance(t, Check) for t in ir.walk_stmts(picked_prefix))
      ):
        p_vals = {t.var.uid: t.value for t in picked_prefix if isinstance(t, Assign)}
        raw_t = _resolve_local(picked_idx_j, p_vals)
        if isinstance(raw_t, ir.Cast):
          raw_t = raw_t.arg
        if isinstance(raw_t, Load):
          p_cl2 = Cloner({v.uid: o for v, o in zip(picked_out_index, origin)})
          lse_aux["target_buf"] = raw_t.buf
          lse_aux["target_index"] = p_cl2.expr(raw_t.index)
          can_gpu = True
    if can_gpu:
      extracted = _extract_general_gpu_score_stages(gsc, b_vars, q_key="h", k_key="w")
      if extracted is not None:
        sc_op, k_dim_g, sc_stages, sc_aux = extracted
        lse_aux.update(sc_aux)
        if weight_expr is not None and weight_row_idx is not None and weight_j_var is not None:
          wi_v = Var("glw_i", I)
          wj_v = Var("glw_j", I)
          w_sub2: dict[int, Expr] = {a.uid: b for a, b in zip(weight_row_idx[:-1], b_vars)}
          w_sub2[weight_row_idx[-1].uid] = wi_v
          w_sub2[weight_j_var.uid] = wj_v
          w_cl2 = Cloner(w_sub2)
          for v_w in defined(weight_prefix).values():
            w_cl2.var(v_w)
          w_st_body = [w_cl2.stmt(t) for t in weight_prefix]
          sc_stages["weight"] = TileStage(
            Var("st_weight", BufType(elt)),
            (gsc.m_dim, gsc.n_dim),
            (wi_v, wj_v),
            w_st_body,
            cast(w_cl2.expr(weight_expr), elt),
            Scope("stage"),
          )
        out_bufs: dict[str, Var] = {}
        if m_buf is not None:
          out_bufs["m"] = m_buf
        if s_buf is not None:
          out_bufs["l"] = s_buf
        if lse_buf is not None:
          out_bufs["lse"] = lse_buf
        if picked_buf is not None:
          out_bufs["picked_sub_m" if picked_shifted else "picked"] = picked_buf
        if row_sum_buf is not None:
          out_bufs["row_sum"] = row_sum_buf
          if row_sum_scale is not None:
            lse_aux["row_sum_scale"] = cast(row_sum_scale, elt)
        if (
          (cpu_blas or cpu_tiled)
          and facts is not None
          and elt.name in ("float32", "float64")
          and sc_op in ("dot", "sqdist")
          and not gsc.batch_shape
          and "h" in sc_stages
          and "w" in sc_stages
          and "weight" not in sc_stages
          and picked_buf is None
          and row_sum_buf is None
        ):
          _attach_cpu_lse_dense_aux(lse_aux, sc_stages["h"], sc_stages["w"], elt, facts, cpu_blas=cpu_blas)
        gpu_plan = MonoidalTilePlan(
          kind="monoid_lse",
          elt=elt,
          batch_shape=gsc.batch_shape,
          batch_index=b_vars,
          m_dim=gsc.m_dim,
          n_dim=gsc.n_dim,
          k_dim=k_dim_g,
          stages=sc_stages,
          score_op=sc_op,
          out_bufs=out_bufs,
          aux_exprs=lse_aux,
        )

  return IndexTile(
    shape=shape,
    tile_shape=tile_shape,
    origin=origin,
    extent=extent,
    stages=[],
    body=body,
    scope=scope,
    level="shared",
    parallel=gsc.parallel,
    loc=gsc.loc,
    monoidal_tile=gpu_plan,
  )


def _try_fuse_general_row_monoid(
  gsc: _GeneralScoreProducer,
  consumer: Stmt,
  facts: IndexFacts,
  binfo: BufferInfo,
) -> Stmt | None:
  """Fuse ``gsc`` into a general associative row reduction ``IndexMap(*batch, M)``
  (or ``If(N > 0, [IndexMap(*batch, M)], [empty_map])`` from ``dsl.fold``) proven
  associative by :func:`analyze_combiner_ir`."""
  if isinstance(consumer, If) and len(consumer.then) == 1 and isinstance(consumer.then[0], IndexMap):
    inner = _try_fuse_general_row_monoid(gsc, consumer.then[0], facts, binfo)
    if inner is not None and _buf_read_counts(consumer.orelse, {gsc.out_buf.uid})[gsc.out_buf.uid] == 0:
      return If(consumer.cond, [inner], consumer.orelse)
    return None
  if not isinstance(consumer, IndexMap) or consumer.ordered or consumer.scope.owned:
    return None
  row_shape = (*gsc.batch_shape, gsc.m_dim)
  if facts.same_shape(consumer.shape, row_shape):
    row_idx = consumer.index
  elif (
    len(consumer.shape) == len(row_shape) + 1
    and facts.same_shape(consumer.shape[:-1], row_shape)
    and isinstance(consumer.shape[-1], Const)
    and consumer.shape[-1].value == 1
  ):
    row_idx = consumer.index[:-1]
  else:
    return None
  # Check that ALL readers of gsc.out_buf live inside consumer
  if binfo.readers.get(gsc.out_buf.uid, 0) != _buf_read_counts([consumer], {gsc.out_buf.uid})[gsc.out_buf.uid]:
    return None
  body = [
    t
    for t in consumer.body
    if not (isinstance(t, ReleaseScope) and t.scope is consumer.scope) and not isinstance(t, ir.Comment)
  ]
  unwrapped_if: If | None = None
  if len(body) == 1 and isinstance(body[0], If) and not body[0].orelse:
    unwrapped_if = body[0]
    inner_body = [t for t in unwrapped_if.then if not isinstance(t, (ir.Comment, ReleaseScope))]
  else:
    inner_body = body
  reds = [i for i, t in enumerate(inner_body) if isinstance(t, IndexReduce)]
  if len(reds) != 1:
    return None
  r_pos = reds[0]
  red = inner_body[r_pos]
  assert isinstance(red, IndexReduce)
  if (
    len(red.shape) != 1
    or not facts.same_expr(red.shape[0], gsc.n_dim)
    or red.where is not None
    or red.pre
    or red.scope.owned
  ):
    return None
  if not red.folds:
    return None
  # Do not inline a dot-product GEMM contraction (X @ W^T) into a plain scalar
  # row sum/mean: downstream BLAS @gemm (CPU) and 2D shared-factor GEMM tiling (CUDA)
  # are strictly superior to serial per-row recomputation of the contraction.
  if (
    gsc.is_dot_contraction
    and len(red.folds) == 1
    and red.folds[0].op == "add"
    and not red.folds[0].combine
    and not red.folds[0].carries
  ):
    return None
  for fld in red.folds:
    ok_assoc, _ = is_associative_fold(fld, red.body)
    if not ok_assoc:
      return None
  # Verify gsc.out_buf is ONLY loaded inside red at row_major_index((*row_idx, red.index[0]), (*row_shape, n_dim))
  outside_red = inner_body[:r_pos] + inner_body[r_pos + 1 :]
  if _buf_read_counts(outside_red, {gsc.out_buf.uid})[gsc.out_buf.uid] != 0:
    return None
  exp_idx = row_major_index((*row_idx, red.index[0]), (*row_shape, gsc.n_dim))
  f_check = facts.fork()
  for t in inner_body[:r_pos]:
    f_check.record_stmt(t)
  if not _all_buf_loads_at([red], gsc.out_buf, exp_idx, f_check):
    return None

  # Build a clean fused IndexMap(*batch, M) with gsc inlined inside red so the
  # unified rectangular (ROWS=16, COLUMNS=128) CPU/GPU pairwise fold tiler can
  # register-jam / SRAM-tile it instead of being blocked by an untiled tile_shape=(1,).
  fused_idx = tuple(Var("gmr", I) for _ in row_shape)
  b_vars = fused_idx[:-1]
  i_var = fused_idx[-1]
  scope = Scope("loop")

  sub_c: dict[int, Expr] = {a.uid: b for a, b in zip(row_idx, fused_idx)}
  if len(consumer.index) == len(row_idx) + 1:
    sub_c[consumer.index[-1].uid] = ZERO
  cl = Cloner(sub_c, home=scope)

  def _rewrite_stmts(stmts_in: list[Stmt]) -> list[Stmt]:
    res: list[Stmt] = []
    for t in stmts_in:
      if t is red:
        new_j = cl.var(red.index[0])
        score_stmts: list[Stmt] = []
        s_val = gsc.emit_score(b_vars, i_var, new_j, score_stmts, scope)
        s_var = Var("gms_cur", gsc.elt)
        score_stmts.append(Assign(s_var, s_val))
        cloned_red = cl.stmt(red)
        assert isinstance(cloned_red, IndexReduce)
        rewritten_red = _replace_buf_loads_stmt(cloned_red, gsc.out_buf, s_var)
        assert isinstance(rewritten_red, IndexReduce)
        rewritten_red = replace(rewritten_red, body=[*score_stmts, *rewritten_red.body], home=scope)
        res.append(rewritten_red)
      else:
        res.append(cl.stmt(t))
    return res

  can_hoist_if = unwrapped_if is not None and not _expr_uses_uids(unwrapped_if.cond, {v.uid for v in consumer.index})
  rewritten_inner = _rewrite_stmts(inner_body)
  if unwrapped_if is None or can_hoist_if:
    fused_map = IndexMap(
      shape=row_shape,
      index=fused_idx,
      body=[*rewritten_inner, ReleaseScope(scope)],
      scope=scope,
      ordered=False,
      parallel=consumer.parallel or gsc.parallel,
      loc=consumer.loc or gsc.loc,
    )
    if _match_pairwise_fold(fused_map, binfo) is not None:
      if can_hoist_if and unwrapped_if is not None:
        return If(unwrapped_if.cond, [fused_map], [])
      return fused_map

  # Fallback when the fused reduction cannot use rectangular pairwise tiling
  # (e.g. multiple sibling folds or row-dependent inner guard): emit a portable
  # zero-O(M*N) streaming IndexTile.
  tile_shape: tuple[Expr | None, ...] = (ONE,) * len(row_shape)
  extent = tuple(Var("gme", I) for _ in row_shape)
  if unwrapped_if is not None:
    tile_body: list[Stmt] = [If(cl.expr(unwrapped_if.cond), rewritten_inner, []), ReleaseScope(scope)]
  else:
    tile_body = [*rewritten_inner, ReleaseScope(scope)]
  return IndexTile(
    shape=row_shape,
    tile_shape=tile_shape,
    origin=fused_idx,
    extent=extent,
    stages=[],
    body=tile_body,
    scope=scope,
    level="shared",
    parallel=consumer.parallel or gsc.parallel,
    loc=consumer.loc or gsc.loc,
    monoidal_tile=None,
  )


def _compose_score_expr_onto_gsc(
  gsc: _GeneralScoreProducer,
  expr: Expr,
  prefix_stmts: list[Stmt],
  src_row_idx: tuple[Var, ...],
  src_j_var: Var,
) -> _GeneralScoreProducer:
  """Compose a pure scalar transform ``expr`` (reading ``gsc.out_buf`` at ``(src_row_idx, src_j_var)``)
  onto ``gsc``, returning an updated :class:`_GeneralScoreProducer`."""
  prev_v = Var("gsc_m", gsc.elt)
  sub: dict[int, Expr] = {a.uid: b for a, b in zip(src_row_idx[:-1], gsc.batch_index)}
  sub[src_row_idx[-1].uid] = gsc.i_var
  sub[src_j_var.uid] = gsc.j_var
  cl = Cloner(sub)
  rewritten_stmts = [_replace_buf_loads_stmt(cl.stmt(t), gsc.out_buf, prev_v) for t in prefix_stmts]
  rewritten_val = _replace_buf_loads_expr(cl.expr(expr), gsc.out_buf, prev_v)
  return replace(
    gsc,
    elt=rewritten_val.type,
    body_stmts=[*gsc.body_stmts, Assign(prev_v, gsc.value_expr), *rewritten_stmts],
    value_expr=rewritten_val,
  )


def _match_general_row_max_mod(
  s: Stmt,
  in_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
) -> tuple[Var, Expr, list[Stmt], tuple[Var, ...], Var] | None:
  """Match ``m_buf[b.., i] = reduce_j(max, F(in_buf[b.., i, j]))`` (or
  homomorphism-rewritten ``-reduce_j(min, G(in_buf[b.., i, j]))`` as ``F = -G``)
  for ANY pure scalar ``F``."""
  if not isinstance(s, IndexMap) or s.ordered or s.scope.owned:
    return None
  if facts.same_shape(s.shape, (*batch_shape, m_dim)):
    row_idx = s.index
  elif (
    len(s.shape) == len(batch_shape) + 2
    and facts.same_shape(s.shape[:-1], (*batch_shape, m_dim))
    and isinstance(s.shape[-1], Const)
    and s.shape[-1].value == 1
  ):
    row_idx = s.index[:-1]
  else:
    return None
  body = _unwrap_nonempty_if(s.body, n_dim, facts)
  reds = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  stores = [t for t in body if isinstance(t, Store)]
  if (
    len(reds) != 1
    or len(stores) != 1
    or any(not isinstance(t, (Assign, IndexReduce, Store, Check, ir.Comment)) for t in body)
  ):
    return None
  red = body[reds[0]]
  st = stores[0]
  assert isinstance(red, IndexReduce)
  if len(red.shape) != 1 or not facts.same_expr(red.shape[0], n_dim) or len(red.folds) != 1 or st.atomic is not None:
    return None
  f = red.folds[0]
  if f.init is not None or f.combine or f.carries or f.op not in ("max", "min"):
    return None
  expected_r = row_major_index((*row_idx, red.index[0]), (*batch_shape, m_dim, n_dim))
  row_flat = row_major_index(row_idx, (*batch_shape, m_dim))
  if not _all_buf_loads_at(body[: reds[0]] + [red], in_buf, expected_r, facts):
    return None
  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body + red.body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  if not f_facts.same_expr(st.index, row_flat):
    return None
  sv = _resolve_local(st.value, vals)
  fv = _resolve_local(f.value, vals)
  if f.op == "max":
    if sv is not f.result:
      return None
    mod_expr = fv
  else:
    if not (isinstance(sv, Prim) and sv.op == "neg" and sv.args == (f.result,)):
      return None
    mod_expr = Prim("neg", (fv,), fv.type)
  if not is_pure_expr(mod_expr):
    return None
  return st.buf, mod_expr, [], row_idx, red.index[0]


def _match_general_row_sum_exp_mod(
  s: Stmt,
  in_buf: Var,
  m_buf: Var,
  ref_mod_expr: Expr,
  ref_row_idx: tuple[Var, ...],
  ref_j_var: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
) -> Var | None:
  """Match ``l_buf[b.., i] = reduce_j(add, exp(F(in_buf[b.., i, j]) - m_buf[b.., i]))``
  verifying ``F`` matches ``ref_mod_expr``."""
  if not isinstance(s, IndexMap) or s.ordered or s.scope.owned:
    return None
  if facts.same_shape(s.shape, (*batch_shape, m_dim)):
    row_idx = s.index
  elif (
    len(s.shape) == len(batch_shape) + 2
    and facts.same_shape(s.shape[:-1], (*batch_shape, m_dim))
    and isinstance(s.shape[-1], Const)
    and s.shape[-1].value == 1
  ):
    row_idx = s.index[:-1]
  else:
    return None
  body = _unwrap_nonempty_if(s.body, n_dim, facts)
  reds = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  stores = [t for t in body if isinstance(t, Store)]
  if len(reds) != 1 or len(stores) != 1:
    return None
  red = body[reds[0]]
  st = stores[0]
  assert isinstance(red, IndexReduce)
  if len(red.shape) != 1 or not facts.same_expr(red.shape[0], n_dim) or len(red.folds) != 1 or st.atomic is not None:
    return None
  f = red.folds[0]
  if f.op != "add" or f.combine or f.carries or not (isinstance(f.init, Const) and float(f.init.value) == 0.0):
    return None
  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body + red.body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  fv = _resolve_local(f.value, vals)
  if not (isinstance(fv, Prim) and fv.op == "exp" and len(fv.args) == 1):
    return None
  sub_e = fv.args[0]
  if not (isinstance(sub_e, Prim) and sub_e.op == "sub" and len(sub_e.args) == 2):
    return None
  lhs, rhs = sub_e.args
  row_flat = row_major_index(row_idx, (*batch_shape, m_dim))
  if not (isinstance(rhs, Load) and rhs.buf is m_buf and f_facts.same_expr(rhs.index, row_flat)):
    return None
  if _resolve_local(st.value, vals) is not f.result or not f_facts.same_expr(st.index, row_flat):
    return None
  expected_r = row_major_index((*row_idx, red.index[0]), (*batch_shape, m_dim, n_dim))
  if not _all_buf_loads_at(body[: reds[0]] + [red], in_buf, expected_r, facts):
    return None
  # Check lhs matches ref_mod_expr under index renaming (with in_buf loads canonicalized)
  sentinel = Var("s_canon", in_buf.type.elt)
  cl_ref = Cloner({a.uid: b for a, b in zip(ref_row_idx, row_idx)} | {ref_j_var.uid: red.index[0]})
  lhs_c = _replace_buf_loads_expr(lhs, in_buf, sentinel)
  ref_c = _replace_buf_loads_expr(cl_ref.expr(ref_mod_expr), in_buf, sentinel)
  if not ir.same(lhs_c, ref_c):
    return None
  return st.buf


def _match_general_ew_softmax_prob_mod(
  s: Stmt,
  in_buf: Var,
  m_buf: Var,
  l_buf: Var,
  ref_mod_expr: Expr,
  ref_row_idx: tuple[Var, ...],
  ref_j_var: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
) -> Var | None:
  """Match ``p_buf[b.., i, j] = exp(F(in_buf[b.., i, j]) - m_buf[b.., i]) / l_buf[b.., i]``."""
  if not isinstance(s, IndexMap) or s.ordered or s.scope.owned:
    return None
  if not facts.same_shape(s.shape, (*batch_shape, m_dim, n_dim)):
    return None
  body = [t for t in s.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  stores = [t for t in body if isinstance(t, Store)]
  if len(stores) != 1 or any(not isinstance(t, (Assign, Store)) for t in body):
    return None
  st = stores[0]
  if st.atomic is not None:
    return None
  f_facts = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body:
    f_facts.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  full_idx = row_major_index(s.index, (*batch_shape, m_dim, n_dim))
  row_idx = row_major_index(s.index[:-1], (*batch_shape, m_dim))
  if not f_facts.same_expr(st.index, full_idx):
    return None
  sv = _resolve_local(st.value, vals)
  if not (isinstance(sv, Prim) and sv.op == "div" and len(sv.args) == 2):
    return None
  num, den = sv.args
  if not (isinstance(den, Load) and den.buf is l_buf and f_facts.same_expr(den.index, row_idx)):
    return None
  if not (isinstance(num, Prim) and num.op == "exp" and len(num.args) == 1):
    return None
  sub_e = num.args[0]
  if not (isinstance(sub_e, Prim) and sub_e.op == "sub" and len(sub_e.args) == 2):
    return None
  lhs, rhs = sub_e.args
  if not (isinstance(rhs, Load) and rhs.buf is m_buf and f_facts.same_expr(rhs.index, row_idx)):
    return None
  if not _all_buf_loads_at(body, in_buf, full_idx, facts):
    return None
  sentinel = Var("s_canon", in_buf.type.elt)
  cl_ref = Cloner({a.uid: b for a, b in zip(ref_row_idx, s.index[:-1])} | {ref_j_var.uid: s.index[-1]})
  lhs_c = _replace_buf_loads_expr(lhs, in_buf, sentinel)
  ref_c = _replace_buf_loads_expr(cl_ref.expr(ref_mod_expr), in_buf, sentinel)
  if not ir.same(lhs_c, ref_c):
    return None
  return st.buf


def _match_general_value_contraction(
  s: Stmt,
  in_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  elt: ScalarType,
  facts: IndexFacts,
) -> tuple[Var, Expr, TileStage, tuple[Var, ...], Expr | None, tuple[Var, ...], Var] | None:
  """Match ``O[b.., i, d] = reduce_j(add, F(in_buf[b.., i, j]) * V[b.., j, d])`` where ``F``
  is any pure scalar transform (e.g. sigmoid, exp, Cauchy) independent of ``d``."""
  if not isinstance(s, IndexMap) or s.ordered or len(s.shape) != len(batch_shape) + 2 or s.scope.owned:
    return None
  if not facts.same_shape(s.shape[:-1], (*batch_shape, m_dim)):
    return None
  body = [t for t in s.body if not isinstance(t, (ir.Comment, ReleaseScope))]
  reds = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  if len(reds) != 1:
    return None
  r_pos = reds[0]
  red = body[r_pos]
  assert isinstance(red, IndexReduce)
  if len(red.shape) != 1 or not facts.same_expr(red.shape[0], n_dim) or len(red.folds) != 1 or red.where is not None:
    return None
  fold = red.folds[0]
  if (
    fold.op != "add"
    or fold.combine
    or fold.carries
    or fold.a.type is not elt
    or not (isinstance(fold.init, Const) and float(fold.init.value) == 0.0)
  ):
    return None
  before = body[:r_pos]
  after = body[r_pos + 1 :]
  if any(not isinstance(t, (Assign, ir.Comment)) for t in before + red.body):
    return None
  stores = [t for t in after if isinstance(t, Store)]
  if len(stores) != 1 or any(not isinstance(t, (Assign, Store, ir.Comment)) for t in after):
    return None
  st = stores[0]
  if st.atomic is not None or st.buf.type.elt is not elt:
    return None
  local_facts = facts.fork()
  all_assigns = [t for t in before + red.body + after if isinstance(t, Assign)]
  assign_map = {t.var.uid: t for t in all_assigns}
  order_map = {t.var.uid: k for k, t in enumerate(all_assigns)}
  vals = {t.var.uid: t.value for t in all_assigns}
  for t in all_assigns:
    local_facts.record_stmt(t)
  expected_o = row_major_index(s.index, s.shape)
  if not local_facts.same_expr(st.index, expected_o) or _resolve_local(st.value, vals) is not fold.result:
    return None
  fv = _resolve_local(fold.value, vals)
  if not (isinstance(fv, Prim) and fv.op == "mul" and len(fv.args) == 2):
    return None
  i_var, d_var = s.index[-2], s.index[-1]
  j_var = red.index[0]
  expected_p = row_major_index((*s.index[:-1], j_var), (*batch_shape, m_dim, n_dim))
  if not _all_buf_loads_at(before + [red], in_buf, expected_p, facts):
    return None
  a, b = fv.args
  ua = _expr_uses_uids(a, {in_buf.uid})
  ub = _expr_uses_uids(b, {in_buf.uid})
  if ua and not ub:
    w_expr, v_expr = a, b
  elif ub and not ua:
    w_expr, v_expr = b, a
  else:
    return None
  if not is_pure_expr(w_expr) or _expr_uses_uids(w_expr, {d_var.uid}):
    return None
  if not is_pure_expr(v_expr) or _expr_uses_uids(v_expr, {i_var.uid}):
    return None
  d_dim = s.shape[-1]
  v_stage = _build_stage(v_expr, (j_var, d_var), (n_dim, d_dim), assign_map, order_map, "v")
  is_plain = isinstance(w_expr, Load) and w_expr.buf is in_buf
  return st.buf, d_dim, v_stage, s.index[:-2], (None if is_plain else w_expr), s.index[:-1], j_var


def _try_fuse_general_chain(
  block: list[Stmt],
  k: int,
  walk_facts: IndexFacts,
  binfo: BufferInfo,
  owner: Scope,
  *,
  fast_math: bool = False,
  cpu_blas: bool = False,
  cpu_tiled: bool = False,
) -> tuple[list[Stmt], set[int], int, IndexFacts] | None:
  """Tier 2 generalized monoidal tiling for non-dot/non-sqdist score producers,
  arbitrary pointwise post-score transforms (softcap, bias, mask, sigmoid, L1,
  cosine, Cauchy, RBF), weighted LSE, multi-summary CCE clusters, and general
  associative row monoids verified by :func:`analyze_combiner_ir`."""
  prod = _match_general_score_producer(block, k, walk_facts, binfo)
  if prod is None:
    return None
  gsc, pos, hoist_prod, facts0 = prod
  n = len(block)

  def _scan_next(p: int, f: IndexFacts, hoist: list[Stmt], skip_indep: set[int] | None = None) -> int | None:
    while p < n:
      t = block[p]
      if isinstance(t, (ir.Comment, ir.Alloc, Check)):
        f.record_stmt(t)
        hoist.append(t)
        p += 1
        continue
      if isinstance(t, Assign) and not isinstance(t.var.type, BufType) and is_pure_expr(t.value):
        f.record_stmt(t)
        hoist.append(t)
        p += 1
        continue
      if isinstance(t, IndexMap):
        if skip_indep is not None and all(v == 0 for v in _buf_read_counts([t], skip_indep).values()):
          hoist.append(t)
          p += 1
          continue
        return p
      if isinstance(t, If):
        return p
      return None
    return None

  def _emit_clean_hoist(hoists: list[Stmt], dead: set[int]) -> list[Stmt]:
    res: list[Stmt] = []
    for h_st in hoists:
      if isinstance(h_st, (ir.Alloc, ir.Release)) and h_st.var.uid in dead:
        continue
      res.append(h_st)
    res.extend(gsc.pre_checks)
    return res

  # --- Consumer 1: General Softmax @ V Attention ---
  f1 = facts0.fork()
  h1: list[Stmt] = []
  p1 = _scan_next(pos, f1, h1)
  if p1 is not None and isinstance(block[p1], IndexMap):
    m_buf: Var | None = None
    e_buf: Var | None = None
    e_pos: int | None = None
    hm: list[Stmt] = []
    f_ae = f1.fork()
    c_stmts = list(gsc.matched_stmts)

    m_exp = _match_row_max_transform_map(
      block[p1], gsc.out_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, f1, want_exp=True
    )
    if m_exp is not None:
      e_buf, m_buf, _ = m_exp
      e_pos = p1
      c_stmts.append(block[p1])
    else:
      m_only = _match_row_reduce_map(block[p1], gsc.out_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, f1, want_op="max")
      if m_only is not None:
        m_buf = m_only
        c_stmts.append(block[p1])
        p1b = _scan_next(p1 + 1, f_ae, hm)
        if p1b is not None and isinstance(block[p1b], IndexMap):
          eb = _match_ew_row_transform_map(
            block[p1b], gsc.out_buf, m_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, f_ae, "exp_sub"
          )
          if eb is not None:
            e_buf = eb
            e_pos = p1b
            c_stmts.append(block[p1b])

    if e_buf is not None and e_pos is not None and e_buf.uid in binfo.local_allocs and e_buf.uid not in binfo.escapes:
      h2: list[Stmt] = []
      f2 = f_ae.fork()
      p2 = _scan_next(e_pos + 1, f2, h2)
      l_buf: Var | None = None
      p_buf: Var | None = None
      p_pos: int | None = None
      hl: list[Stmt] = []
      f_ap = f2.fork()
      if p2 is not None and isinstance(block[p2], IndexMap):
        m_div = _match_row_sum_div_map(block[p2], e_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, f2)
        if m_div is not None:
          p_buf, l_buf = m_div
          p_pos = p2
          c_stmts.append(block[p2])
        else:
          l_only = _match_row_reduce_map(block[p2], e_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, f2, want_op="add")
          if l_only is not None:
            l_buf = l_only
            c_stmts.append(block[p2])
            p2b = _scan_next(p2 + 1, f_ap, hl)
            if p2b is not None and isinstance(block[p2b], IndexMap):
              pb = _match_ew_row_transform_map(
                block[p2b], e_buf, l_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, f_ap, "div"
              )
              if pb is not None:
                p_buf = pb
                p_pos = p2b
                c_stmts.append(block[p2b])

      if p_buf is not None and p_pos is not None and p_buf.uid in binfo.local_allocs and p_buf.uid not in binfo.escapes:
        h3: list[Stmt] = []
        f3 = f_ap.fork()
        p3 = _scan_next(p_pos + 1, f3, h3, skip_indep={gsc.out_buf.uid, e_buf.uid, p_buf.uid})
        if p3 is not None and isinstance(block[p3], IndexMap):
          m_val = _match_value_contraction(block[p3], p_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, gsc.elt, f3)
          if m_val is not None:
            o_buf, d_dim, v_stage, v_batch = m_val
            c_stmts.append(block[p3])
            dead = gsc.dead_uids | {e_buf.uid, p_buf.uid}
            in_chain = _buf_read_counts(c_stmts, dead)
            if all(binfo.readers.get(u, 0) == in_chain[u] for u in dead):
              # Drop m_buf / l_buf if dead too
              m_keep = m_buf
              if m_buf is not None and m_buf.uid in binfo.local_allocs and m_buf.uid not in binfo.escapes:
                if binfo.readers.get(m_buf.uid, 0) == _buf_read_counts(c_stmts, {m_buf.uid})[m_buf.uid]:
                  dead.add(m_buf.uid)
                  m_keep = None
              l_keep = l_buf
              if l_buf is not None and l_buf.uid in binfo.local_allocs and l_buf.uid not in binfo.escapes:
                if binfo.readers.get(l_buf.uid, 0) == _buf_read_counts(c_stmts, {l_buf.uid})[l_buf.uid]:
                  dead.add(l_buf.uid)
                  l_keep = None
              emitted = _emit_clean_hoist(hoist_prod + h1 + hm + h2 + hl + h3, dead)
              emitted.append(
                _build_general_softmax_attn_tile(
                  gsc, o_buf, d_dim, v_stage, v_batch, m_keep, l_keep, facts=f3, cpu_blas=cpu_blas, cpu_tiled=cpu_tiled
                )
              )
              return emitted, dead, p3 + 1, f3

    # Also check 1-pass online_lse form: S -> (M, L[, P])=online_lse(S) [-> P=exp(S-M)/L] -> O=P@V
    if e_buf is None:
      olse_g = _match_online_lse_map(block[p1], gsc.out_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, f1)
      if olse_g is not None:
        om_buf, ol_buf, op_buf = olse_g
        o_stmts_g = [*gsc.matched_stmts, block[p1]]
        oh2_g: list[Stmt] = []
        of2_g = f1.fork()
        op_pos_g: int | None = p1 if op_buf is not None else None
        if op_buf is None and om_buf is not None and ol_buf is not None:
          op2_g = _scan_next(p1 + 1, of2_g, oh2_g)
          if op2_g is not None and isinstance(block[op2_g], IndexMap):
            op_cand_g = _match_ew_softmax_prob_map(
              block[op2_g], gsc.out_buf, om_buf, ol_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, of2_g, plain_only=True
            )
            if op_cand_g is not None:
              op_buf = op_cand_g
              op_pos_g = op2_g
              o_stmts_g.append(block[op2_g])
        if (
          op_buf is not None
          and op_pos_g is not None
          and op_buf.uid in binfo.local_allocs
          and op_buf.uid not in binfo.escapes
        ):
          oh3_g: list[Stmt] = []
          of3_g = of2_g.fork()
          op3_g = _scan_next(op_pos_g + 1, of3_g, oh3_g, skip_indep={gsc.out_buf.uid, op_buf.uid})
          if op3_g is not None and isinstance(block[op3_g], IndexMap):
            m_val_g = _match_value_contraction(
              block[op3_g], op_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, gsc.elt, of3_g
            )
            if m_val_g is not None:
              o_buf, d_dim, v_stage, v_batch = m_val_g
              o_stmts_g.append(block[op3_g])
              dead = gsc.dead_uids | {op_buf.uid}
              in_chain = _buf_read_counts(o_stmts_g, dead)
              if all(binfo.readers.get(u, 0) == in_chain[u] for u in dead):
                m_keep = om_buf
                if om_buf is not None and om_buf.uid in binfo.local_allocs and om_buf.uid not in binfo.escapes:
                  if binfo.readers.get(om_buf.uid, 0) == _buf_read_counts(o_stmts_g, {om_buf.uid})[om_buf.uid]:
                    dead.add(om_buf.uid)
                    m_keep = None
                l_keep = ol_buf
                if ol_buf is not None and ol_buf.uid in binfo.local_allocs and ol_buf.uid not in binfo.escapes:
                  if binfo.readers.get(ol_buf.uid, 0) == _buf_read_counts(o_stmts_g, {ol_buf.uid})[ol_buf.uid]:
                    dead.add(ol_buf.uid)
                    l_keep = None
                emitted = _emit_clean_hoist(hoist_prod + h1 + oh2_g + oh3_g, dead)
                emitted.append(
                  _build_general_softmax_attn_tile(
                    gsc,
                    o_buf,
                    d_dim,
                    v_stage,
                    v_batch,
                    m_keep,
                    l_keep,
                    facts=of3_g,
                    cpu_blas=cpu_blas,
                    cpu_tiled=cpu_tiled,
                  )
                )
                return emitted, dead, op3_g + 1, of3_g

    # Also check training form with arbitrary fused score transform F(S):
    # S -> M=max(F(S)) -> L=sum(exp(F(S)-M)) -> P=exp(F(S)-M)/L -> O=P@V
    if e_buf is None:
      g_max = _match_general_row_max_mod(block[p1], gsc.out_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, f1)
      if g_max is not None:
        m_buf_t, mod_expr, mod_pre, mod_ridx, mod_jvar = g_max
        ft2 = f1.fork()
        ht2: list[Stmt] = []
        tp2 = _scan_next(p1 + 1, ft2, ht2)
        if tp2 is not None and isinstance(block[tp2], IndexMap):
          l_buf_t = _match_general_row_sum_exp_mod(
            block[tp2], gsc.out_buf, m_buf_t, mod_expr, mod_ridx, mod_jvar, gsc.batch_shape, gsc.m_dim, gsc.n_dim, ft2
          )
          if l_buf_t is not None:
            ft3 = ft2.fork()
            ht3: list[Stmt] = []
            tp3 = _scan_next(tp2 + 1, ft3, ht3)
            if tp3 is not None and isinstance(block[tp3], IndexMap):
              p_buf_t = _match_general_ew_softmax_prob_mod(
                block[tp3],
                gsc.out_buf,
                m_buf_t,
                l_buf_t,
                mod_expr,
                mod_ridx,
                mod_jvar,
                gsc.batch_shape,
                gsc.m_dim,
                gsc.n_dim,
                ft3,
              )
              if p_buf_t is not None and p_buf_t.uid in binfo.local_allocs and p_buf_t.uid not in binfo.escapes:
                ft4 = ft3.fork()
                ht4: list[Stmt] = []
                tp4 = _scan_next(tp3 + 1, ft4, ht4, skip_indep={gsc.out_buf.uid, p_buf_t.uid})
                if tp4 is not None and isinstance(block[tp4], IndexMap):
                  m_val = _match_value_contraction(
                    block[tp4], p_buf_t, gsc.batch_shape, gsc.m_dim, gsc.n_dim, p_buf_t.type.elt, ft4
                  )
                  if m_val is not None:
                    o_buf, d_dim, v_stage, v_batch = m_val
                    t_stmts = [*gsc.matched_stmts, block[p1], block[tp2], block[tp3], block[tp4]]
                    dead = gsc.dead_uids | {p_buf_t.uid}
                    in_chain = _buf_read_counts(t_stmts, dead)
                    if all(binfo.readers.get(u, 0) == in_chain[u] for u in dead):
                      gsc_eff = (
                        gsc
                        if isinstance(mod_expr, Load) and mod_expr.buf is gsc.out_buf
                        else _compose_score_expr_onto_gsc(gsc, mod_expr, mod_pre, mod_ridx, mod_jvar)
                      )
                      emitted = _emit_clean_hoist(hoist_prod + h1 + ht2 + ht3 + ht4, dead)
                      emitted.append(
                        _build_general_softmax_attn_tile(
                          gsc_eff,
                          o_buf,
                          d_dim,
                          v_stage,
                          v_batch,
                          m_buf_t,
                          l_buf_t,
                          facts=ft4,
                          cpu_blas=cpu_blas,
                          cpu_tiled=cpu_tiled,
                        )
                      )
                      return emitted, dead, tp4 + 1, ft4

  # --- Consumer 2: Direct Weight @ V (e.g. sigmoid(Q@K^T) @ V, exp(-gamma*d2) @ V, cauchy @ V) ---
  f_dir = facts0.fork()
  h_dir: list[Stmt] = []
  p_dir = _scan_next(pos, f_dir, h_dir, skip_indep={gsc.out_buf.uid})
  if p_dir is not None and isinstance(block[p_dir], IndexMap):
    m_val_g = _match_general_value_contraction(
      block[p_dir], gsc.out_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, gsc.elt, f_dir
    )
    if m_val_g is not None:
      o_buf, d_dim, v_stage, v_batch, w_mod_expr, w_ridx, w_jvar = m_val_g
      c_stmts = [*gsc.matched_stmts, block[p_dir]]
      dead = set(gsc.dead_uids)
      in_chain = _buf_read_counts(c_stmts, dead)
      if all(binfo.readers.get(u, 0) == in_chain[u] for u in dead):
        gsc_eff = gsc if w_mod_expr is None else _compose_score_expr_onto_gsc(gsc, w_mod_expr, [], w_ridx, w_jvar)
        emitted = _emit_clean_hoist(hoist_prod + h_dir, dead)
        emitted.append(_build_general_direct_attn_tile(gsc_eff, o_buf, d_dim, v_stage, v_batch))
        return emitted, dead, p_dir + 1, f_dir

  # --- Consumer 3: General Online LSE / Weighted LSE / Multi-Summary Row Cluster ---
  # Collect a contiguous window of row summaries reading gsc.out_buf (and optional dead Z = S - M).
  fl = facts0.fork()
  hl_all: list[Stmt] = []
  cl_stmts = list(gsc.matched_stmts)
  m_buf_c: Var | None = None
  z_buf_c: Var | None = None
  s_buf_c: Var | None = None
  lse_buf_c: Var | None = None
  picked_buf_c: Var | None = None
  picked_shifted_c = False
  picked_idx_vars: tuple[Var, ...] | None = None
  picked_prefix_c: list[Stmt] = []
  picked_j_c: Expr | None = None
  picked_red_patch: tuple[IndexReduce, int, Var] | None = None
  row_sum_buf_c: Var | None = None
  row_sum_scale_c: Expr | None = None
  w_prefix_c: list[Stmt] = []
  w_expr_c: Expr | None = None
  w_row_idx_c: tuple[Var, ...] | None = None
  w_j_var_c: Var | None = None
  mod_info_c: tuple[Expr, list[Stmt], tuple[Var, ...], Var] | None = None

  cur_p = pos
  last_matched_p: int | None = None
  seen_any_lse = False
  post_hoist_pending: list[Stmt] = []
  post_after_tile: list[Stmt] = []
  while cur_p < n and cur_p - pos <= 48:
    t = block[cur_p]
    if isinstance(t, (ir.Comment, ir.Alloc, Check)):
      fl.record_stmt(t)
      post_hoist_pending.append(t)
      cur_p += 1
      continue
    if isinstance(t, Assign) and not isinstance(t.var.type, BufType) and is_pure_expr(t.value):
      fl.record_stmt(t)
      post_hoist_pending.append(t)
      cur_p += 1
      continue
    if isinstance(t, IndexReduce):
      # Vertical fusion may merge picked = S[arange(M), tgt] directly into a trailing 1D loss IndexReduce!
      if seen_any_lse and picked_buf_c is None and len(gsc.batch_shape) == 0:
        forb = {gsc.out_buf.uid} | {b.uid for b in (m_buf_c, s_buf_c, z_buf_c, lse_buf_c) if b is not None}
        pick_src_r = None
        pick_r = _match_cce_picked_reduce(t, gsc.out_buf, gsc.m_dim, gsc.n_dim, fl, forb)
        if pick_r is not None:
          pick_src_r = False
        elif z_buf_c is not None:
          pick_r = _match_cce_picked_reduce(t, z_buf_c, gsc.m_dim, gsc.n_dim, fl, forb)
          if pick_r is not None:
            pick_src_r = True
        if pick_r is not None and pick_src_r is not None:
          load_pos_r, load_var_r, idx_pref_r, idx_j_r = pick_r
          pick_buf_new = Var("gl_pk", BufType(gsc.elt))
          picked_buf_c = pick_buf_new
          picked_shifted_c = pick_src_r
          picked_idx_vars = t.index
          picked_prefix_c = idx_pref_r
          picked_j_c = idx_j_r
          picked_red_patch = (t, load_pos_r, load_var_r)
          hl_all.extend(post_hoist_pending)
          post_hoist_pending = []
          cl_stmts.append(t)
          last_matched_p = cur_p
          cur_p += 1
          dead_try = set(gsc.dead_uids) | ({z_buf_c.uid} if z_buf_c is not None else set())
          if all(binfo.readers.get(u, 0) == _buf_read_counts(cl_stmts, dead_try)[u] for u in dead_try):
            owner.owned.append(pick_buf_new)
            m_keep_c = m_buf_c
            if m_buf_c is not None and m_buf_c.uid in binfo.local_allocs and m_buf_c.uid not in binfo.escapes:
              if binfo.readers.get(m_buf_c.uid, 0) == _buf_read_counts(cl_stmts, {m_buf_c.uid})[m_buf_c.uid]:
                dead_try.add(m_buf_c.uid)
                m_keep_c = None
            emitted = _emit_clean_hoist(hoist_prod + hl_all, dead_try)
            emitted.append(ir.Alloc(pick_buf_new, gsc.m_dim, zero=False))
            emitted.append(
              _build_general_lse_cluster_tile(
                gsc,
                m_buf=m_keep_c,
                s_buf=s_buf_c,
                lse_buf=lse_buf_c,
                picked_buf=picked_buf_c,
                picked_shifted=picked_shifted_c,
                picked_out_index=picked_idx_vars,
                picked_prefix=picked_prefix_c,
                picked_idx_j=picked_j_c,
                row_sum_buf=row_sum_buf_c,
                row_sum_scale=row_sum_scale_c,
                weight_prefix=w_prefix_c,
                weight_expr=w_expr_c,
                weight_row_idx=w_row_idx_c,
                weight_j_var=w_j_var_c,
                facts=fl,
                cpu_blas=cpu_blas,
                cpu_tiled=cpu_tiled,
              )
            )
            emitted.extend(post_after_tile)
            red_orig, lp_r, lv_r = picked_red_patch
            new_rbody = list(red_orig.body)
            orig_st = new_rbody[lp_r]
            target_pick_buf = z_buf_c if (picked_shifted_c and z_buf_c is not None) else gsc.out_buf
            if isinstance(orig_st, Assign):
              new_rbody[lp_r] = Assign(
                lv_r, _replace_buf_load(orig_st.value, target_pick_buf, Load(pick_buf_new, red_orig.index[0]))
              )
            else:
              new_rbody[lp_r] = Assign(lv_r, Load(pick_buf_new, red_orig.index[0]))
            emitted.append(replace(red_orig, body=new_rbody))
            return emitted, dead_try, last_matched_p + 1, fl
      break
    if not isinstance(t, IndexMap):
      break
    watch_uids = {gsc.out_buf.uid} | ({z_buf_c.uid} if z_buf_c is not None else set())
    if all(v == 0 for v in _buf_read_counts([t], watch_uids).values()):
      # Independent map: hoist before tile if it doesn't depend on tile outputs, else defer after tile!
      written_so_far = {b.uid for b in (m_buf_c, s_buf_c, lse_buf_c, picked_buf_c, row_sum_buf_c) if b is not None}
      if all(v == 0 for v in _buf_read_counts([t], written_so_far).values()):
        post_hoist_pending.append(t)
      else:
        post_after_tile.append(t)
      cur_p += 1
      continue

    matched_here = False
    # 3-single: Vertically-fused 1-map LSE (max + sum([w *] exp(S - m)) + m + log(l))
    if m_buf_c is None and z_buf_c is None and s_buf_c is None and lse_buf_c is None:
      sm1 = _match_single_map_lse(t, gsc.out_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, fl, fast_math=fast_math)
      if sm1 is not None:
        lse_buf_c, w_prefix_c, w_expr_c, w_row_idx_c, w_j_var_c = sm1
        seen_any_lse = True
        matched_here = True
    # 3a. M + Z = S - M (fused) or standalone M = max(S)
    if not matched_here and m_buf_c is None and z_buf_c is None:
      m_sub = _match_row_max_transform_map(t, gsc.out_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, fl, want_exp=False)
      if m_sub is not None:
        z_buf_c, m_buf_c, _ = m_sub
        seen_any_lse = True
        matched_here = True
      else:
        m_only = _match_row_reduce_map(t, gsc.out_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, fl, want_op="max")
        if m_only is not None:
          m_buf_c = m_only
          seen_any_lse = True
          matched_here = True
        else:
          g_max = _match_general_row_max_mod(t, gsc.out_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, fl)
          if g_max is not None:
            m_buf_c = g_max[0]
            mod_info_c = (g_max[1], g_max[2], g_max[3], g_max[4])
            seen_any_lse = True
            matched_here = True
    # 3b. Z = S - M (unfused)
    if not matched_here and mod_info_c is None and m_buf_c is not None and z_buf_c is None:
      zb = _match_ew_row_transform_map(t, gsc.out_buf, m_buf_c, gsc.batch_shape, gsc.m_dim, gsc.n_dim, fl, "sub")
      if zb is not None and zb.uid in binfo.local_allocs and zb.uid not in binfo.escapes:
        z_buf_c = zb
        matched_here = True
    # 3c. Weighted or unweighted sum(exp(S - M)) / lse = M + log(sum(w * exp(S - M)))
    if not matched_here and s_buf_c is None and lse_buf_c is None:
      if mod_info_c is not None and m_buf_c is not None:
        s_mod = _match_general_row_sum_exp_mod(
          t,
          gsc.out_buf,
          m_buf_c,
          mod_info_c[0],
          mod_info_c[2],
          mod_info_c[3],
          gsc.batch_shape,
          gsc.m_dim,
          gsc.n_dim,
          fl,
        )
        if s_mod is not None:
          s_buf_c = s_mod
          seen_any_lse = True
          matched_here = True
      else:
        if z_buf_c is not None:
          wm = _match_row_weighted_sum_exp_map(
            t, z_buf_c, m_buf_c, gsc.batch_shape, gsc.m_dim, gsc.n_dim, fl, fused_sub_m=False, fast_math=fast_math
          )
        elif m_buf_c is not None:
          wm = _match_row_weighted_sum_exp_map(
            t, gsc.out_buf, m_buf_c, gsc.batch_shape, gsc.m_dim, gsc.n_dim, fl, fused_sub_m=True, fast_math=fast_math
          )
        else:
          wm = None
        if wm is not None:
          out_b, opt_sb, wp, we, wri, wjv = wm
          if opt_sb is not None:
            lse_buf_c, s_buf_c = out_b, opt_sb
          elif m_buf_c is not None and _buf_read_counts([t], {m_buf_c.uid})[m_buf_c.uid] > (
            1 if z_buf_c is None else 0
          ):
            lse_buf_c = out_b
          else:
            # Check if out_b stored log(sum)+m vs sum
            has_log = any(
              isinstance(ex, Prim) and ex.op == "log"
              for st_ in ir.walk_stmts([t])
              for root_e in ir.stmt_exprs(st_)
              for ex in ir.walk_expr(root_e)
            )
            if has_log:
              lse_buf_c = out_b
            else:
              s_buf_c = out_b
          w_prefix_c, w_expr_c, w_row_idx_c, w_j_var_c = wp, we, wri, wjv
          seen_any_lse = True
          matched_here = True
    # 3d. Picked target gather S[i, tgt[i]] or Z[i, tgt[i]]
    if not matched_here and mod_info_c is None and picked_buf_c is None and len(gsc.batch_shape) == 0:
      pick_src = None
      pick_m = _match_cce_picked_map(t, gsc.out_buf, gsc.m_dim, gsc.n_dim, fl)
      if pick_m is not None:
        pick_src = False
      elif z_buf_c is not None:
        pick_m = _match_cce_picked_map(t, z_buf_c, gsc.m_dim, gsc.n_dim, fl)
        if pick_m is not None:
          pick_src = True
      if pick_m is not None and pick_src is not None:
        picked_buf_c, picked_prefix_c, picked_j_c = pick_m
        picked_shifted_c = pick_src
        picked_idx_vars = t.index
        matched_here = True
    # 3e. Row sum of S (e.g. label-smoothed CCE `mean(logits, axis=1)`)
    if not matched_here and mod_info_c is None and row_sum_buf_c is None:
      rs_only = _match_row_reduce_map(t, gsc.out_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, fl, want_op="add")
      if rs_only is not None:
        row_sum_buf_c = rs_only
        row_sum_scale_c = None
        matched_here = True
    # 3f. Vertically-fused 1D IndexMap combining row_sum(S) AND picked S[i, tgt[i]] (e.g. label-smoothed CCE)
    if (
      not matched_here
      and mod_info_c is None
      and seen_any_lse
      and row_sum_buf_c is None
      and picked_buf_c is None
      and len(gsc.batch_shape) == 0
      and not t.ordered
      and not t.scope.owned
      and len(t.shape) == 1
      and fl.same_shape(t.shape, (gsc.m_dim,))
    ):
      tb_clean = [st_ for st_ in t.body if not isinstance(st_, (ir.Comment, ReleaseScope))]
      reds_t = [(ri, st_) for ri, st_ in enumerate(tb_clean) if isinstance(st_, IndexReduce)]
      stores_t = [st_ for st_ in tb_clean if isinstance(st_, Store)]
      if len(reds_t) == 1 and len(stores_t) == 1 and stores_t[0].atomic is None:
        r_idx_t, red_t = reds_t[0]
        if (
          len(red_t.shape) == 1
          and fl.same_expr(red_t.shape[0], gsc.n_dim)
          and len(red_t.folds) == 1
          and red_t.where is None
          and not red_t.pre
          and not red_t.scope.owned
        ):
          rf = red_t.folds[0]
          if (
            rf.op == "add"
            and not rf.carries
            and not rf.combine
            and isinstance(rf.init, Const)
            and float(rf.init.value) == 0.0
          ):
            rf_facts = fl.fork()
            rf_vals: dict[int, Expr] = {}
            for st_ in (*tb_clean[:r_idx_t], *red_t.body):
              rf_facts.record_stmt(st_)
              if isinstance(st_, Assign):
                rf_vals[st_.var.uid] = st_.value
            rfv = _resolve_local(rf.value, rf_vals)
            exp_rs_idx = row_major_index((t.index[0], red_t.index[0]), (gsc.m_dim, gsc.n_dim))
            if isinstance(rfv, Load) and rfv.buf is gsc.out_buf and rf_facts.same_expr(rfv.index, exp_rs_idx):
              # Check the single remaining Load(gsc.out_buf, ...) in the trailing Store/Assigns
              post_t = tb_clean[r_idx_t + 1 :]
              if _buf_read_counts(post_t, {gsc.out_buf.uid})[gsc.out_buf.uid] == 1:
                pick_ld = next(
                  (
                    n
                    for st_ in post_t
                    for ex in ir.stmt_exprs(st_)
                    for n in ir.walk_expr(ex)
                    if isinstance(n, Load) and n.buf is gsc.out_buf
                  ),
                  None,
                )
                if (
                  pick_ld is not None
                  and isinstance(pick_ld.index, Prim)
                  and pick_ld.index.op == "add"
                  and len(pick_ld.index.args) == 2
                ):
                  p0, p1 = pick_ld.index.args
                  if (
                    isinstance(p0, Prim)
                    and p0.op == "mul"
                    and len(p0.args) == 2
                    and rf_facts.same_expr(p0.args[1], gsc.n_dim)
                    and _is_identity_row_index(p0.args[0], t.index[0], gsc.m_dim, rf_vals, rf_facts)
                  ):
                    forb_3f = set(gsc.dead_uids) | {
                      b.uid for b in (m_buf_c, s_buf_c, lse_buf_c, z_buf_c) if b is not None
                    }
                    pref_3f = list(tb_clean[:r_idx_t])
                    if all(v == 0 for v in _buf_read_counts(pref_3f, forb_3f).values()):
                      pk_b = Var("gl_pk", BufType(gsc.elt))
                      rs_b = Var("gl_rs", BufType(gsc.elt))
                      owner.owned.extend([pk_b, rs_b])
                      hl_all.append(ir.Alloc(pk_b, gsc.m_dim, zero=False))
                      hl_all.append(ir.Alloc(rs_b, gsc.m_dim, zero=False))
                      picked_buf_c = pk_b
                      picked_shifted_c = False
                      picked_idx_vars = t.index
                      picked_prefix_c = pref_3f
                      picked_j_c = p1
                      row_sum_buf_c = rs_b
                      row_sum_scale_c = None
                      # Emit patched post-tile map computing arr_87 from gl_pk and gl_rs
                      new_tbody: list[Stmt] = [
                        Assign(rf.result, Load(rs_b, t.index[0])),
                      ]
                      for st_ in post_t:
                        if isinstance(st_, Store):
                          new_tbody.append(
                            replace(
                              st_,
                              value=_replace_buf_load(st_.value, gsc.out_buf, Load(pk_b, t.index[0])),
                            )
                          )
                        elif isinstance(st_, Assign):
                          new_tbody.append(
                            Assign(st_.var, _replace_buf_load(st_.value, gsc.out_buf, Load(pk_b, t.index[0])))
                          )
                        else:
                          new_tbody.append(st_)
                      post_after_tile.append(replace(t, body=new_tbody))
                      matched_here = True

    if not matched_here:
      break
    hl_all.extend(post_hoist_pending)
    post_hoist_pending = []
    cl_stmts.append(t)
    last_matched_p = cur_p
    cur_p += 1
    # Check if all dead buffers (gsc.out_buf and z_buf_c) are now completely consumed!
    dead_try = set(gsc.dead_uids) | ({z_buf_c.uid} if z_buf_c is not None else set())
    if seen_any_lse and all(binfo.readers.get(u, 0) == _buf_read_counts(cl_stmts, dead_try)[u] for u in dead_try):
      # Check if m_buf_c is also dead (only read inside cl_stmts)
      m_keep_c = m_buf_c
      if m_buf_c is not None and m_buf_c.uid in binfo.local_allocs and m_buf_c.uid not in binfo.escapes:
        if binfo.readers.get(m_buf_c.uid, 0) == _buf_read_counts(cl_stmts, {m_buf_c.uid})[m_buf_c.uid]:
          dead_try.add(m_buf_c.uid)
          m_keep_c = None
      gsc_eff = (
        gsc
        if mod_info_c is None
        else _compose_score_expr_onto_gsc(gsc, mod_info_c[0], mod_info_c[1], mod_info_c[2], mod_info_c[3])
      )
      emitted = _emit_clean_hoist(hoist_prod + hl_all, dead_try)
      emitted.append(
        _build_general_lse_cluster_tile(
          gsc_eff,
          m_buf=m_keep_c,
          s_buf=s_buf_c,
          lse_buf=lse_buf_c,
          picked_buf=picked_buf_c,
          picked_shifted=picked_shifted_c,
          picked_out_index=picked_idx_vars,
          picked_prefix=picked_prefix_c,
          picked_idx_j=picked_j_c,
          row_sum_buf=row_sum_buf_c,
          row_sum_scale=row_sum_scale_c,
          weight_prefix=w_prefix_c,
          weight_expr=w_expr_c,
          weight_row_idx=w_row_idx_c,
          weight_j_var=w_j_var_c,
          facts=fl,
          cpu_blas=cpu_blas,
          cpu_tiled=cpu_tiled,
        )
      )
      emitted.extend(post_after_tile)
      return emitted, dead_try, last_matched_p + 1, fl

  # --- Consumer 4: General Associative Row Monoid (sum, max, min, logaddexp, Welford, argmin) ---
  f_rm = facts0.fork()
  h_rm: list[Stmt] = []
  p_rm = _scan_next(pos, f_rm, h_rm)
  if p_rm is not None:
    fused_rm = _try_fuse_general_row_monoid(gsc, block[p_rm], f_rm, binfo)
    if fused_rm is not None:
      dead = set(gsc.dead_uids)
      emitted = _emit_clean_hoist(hoist_prod + h_rm, dead)
      emitted.append(fused_rm)
      return emitted, dead, p_rm + 1, f_rm

  return None


def _fuse_block(
  block: list[Stmt],
  facts: IndexFacts,
  binfo: BufferInfo,
  gone: set[int],
  owner: Scope,
  target=None,
  cpu_blas: bool = False,
  *,
  fast_math: bool = False,
) -> tuple[list[Stmt], bool]:
  """Walk ``block`` looking for 2-level FlashAttention / pairwise-monoid and
  Cut Cross-Entropy / pairwise-LogSumExp chains."""
  changed = False
  for s in block:
    sub_facts = facts.fork()
    if isinstance(s, (IndexMap, IndexReduce)):
      sub_facts.activate_nonempty(s.shape)
    sub_owner = s.scope if hasattr(s, "scope") and isinstance(s.scope, Scope) else owner
    for b in ir.sub_blocks(s):
      b[:], c = _fuse_block(b, sub_facts, binfo, gone, sub_owner, target, cpu_blas=cpu_blas, fast_math=fast_math)
      changed |= c

  # Collect top-level IndexMap positions and scan for chains
  out: list[Stmt] = []
  walk_facts = facts.fork()
  k = 0
  n = len(block)
  while k < n:
    s = block[k]
    walk_facts.record_stmt(s)
    sc = _match_score_contraction(s, k, walk_facts)
    if sc is not None and sc.out_buf.uid in binfo.local_allocs and sc.out_buf.uid not in binfo.escapes:
      # Scan forward through harmless glue (Alloc, Assign, Check, Comment, Release) to find consumers
      # of sc.out_buf
      step_facts = walk_facts.fork()
      hoist_before: list[Stmt] = []
      j = k + 1

      def _scan_to_next_map(
        pos: int, f: IndexFacts, hoist: list[Stmt], skip_independent_of: set[int] | None = None
      ) -> int | None:
        while pos < n:
          t = block[pos]
          if isinstance(t, (ir.Comment, ir.Alloc, Check)):
            f.record_stmt(t)
            hoist.append(t)
            pos += 1
            continue
          if isinstance(t, Assign) and not isinstance(t.var.type, BufType) and is_pure_expr(t.value):
            f.record_stmt(t)
            hoist.append(t)
            pos += 1
            continue
          if isinstance(t, IndexMap):
            if skip_independent_of is not None:
              # Allow hoisting an independent transpose/copy map (e.g. bt = V.T.copy() before P @ V)
              if all(v == 0 for v in _buf_read_counts([t], skip_independent_of).values()):
                hoist.append(t)
                pos += 1
                continue
            return pos
          return None
        return None

      # --- Try Pattern 1A: FlashAttention (S -> [M ->] E=exp(S-m) -> [L ->] P=E/l -> O=P@V) ---
      p1 = _scan_to_next_map(j, step_facts, hoist_before)
      fused_done = False
      if p1 is not None:
        m_buf: Var | None = None
        e_buf: Var | None = None
        e_pos: int | None = None
        hoist_m: list[Stmt] = []
        f_after_e = step_facts.fork()
        matched_stmts: list[Stmt] = [block[k]]

        m_exp = _match_row_max_transform_map(
          block[p1], sc.out_buf, sc.batch_shape, sc.m_dim, sc.n_dim, step_facts, want_exp=True
        )
        if m_exp is not None:
          e_buf, m_buf, _ = m_exp
          e_pos = p1
          matched_stmts.append(block[p1])
        else:
          # Unfused form (when m_buf is also read by AD backward!): M_map followed by E_map
          m_only = _match_row_reduce_map(
            block[p1], sc.out_buf, sc.batch_shape, sc.m_dim, sc.n_dim, step_facts, want_op="max"
          )
          if m_only is not None:
            m_buf = m_only
            matched_stmts.append(block[p1])
            p1b = _scan_to_next_map(p1 + 1, f_after_e, hoist_m)
            if p1b is not None:
              eb = _match_ew_row_transform_map(
                block[p1b], sc.out_buf, m_buf, sc.batch_shape, sc.m_dim, sc.n_dim, f_after_e, "exp_sub"
              )
              if eb is not None:
                e_buf = eb
                e_pos = p1b
                matched_stmts.append(block[p1b])

        if (
          e_buf is not None and e_pos is not None and e_buf.uid in binfo.local_allocs and e_buf.uid not in binfo.escapes
        ):
          hoist2: list[Stmt] = []
          f2 = f_after_e.fork()
          p2 = _scan_to_next_map(e_pos + 1, f2, hoist2)
          l_buf: Var | None = None
          p_buf: Var | None = None
          p_pos: int | None = None
          hoist_l: list[Stmt] = []
          f_after_p = f2.fork()
          if p2 is not None:
            m_div = _match_row_sum_div_map(block[p2], e_buf, sc.batch_shape, sc.m_dim, sc.n_dim, f2)
            if m_div is not None:
              p_buf, l_buf = m_div
              p_pos = p2
              matched_stmts.append(block[p2])
            else:
              # Unfused form (when l_buf is also read by AD backward!): L_map followed by P_map
              l_only = _match_row_reduce_map(block[p2], e_buf, sc.batch_shape, sc.m_dim, sc.n_dim, f2, want_op="add")
              if l_only is not None:
                l_buf = l_only
                matched_stmts.append(block[p2])
                p2b = _scan_to_next_map(p2 + 1, f_after_p, hoist_l)
                if p2b is not None:
                  pb = _match_ew_row_transform_map(
                    block[p2b], e_buf, l_buf, sc.batch_shape, sc.m_dim, sc.n_dim, f_after_p, "div"
                  )
                  if pb is not None:
                    p_buf = pb
                    p_pos = p2b
                    matched_stmts.append(block[p2b])

          if (
            p_buf is not None
            and p_pos is not None
            and p_buf.uid in binfo.local_allocs
            and p_buf.uid not in binfo.escapes
          ):
            hoist3: list[Stmt] = []
            f3 = f_after_p.fork()
            p3 = _scan_to_next_map(p_pos + 1, f3, hoist3, skip_independent_of={sc.out_buf.uid, e_buf.uid, p_buf.uid})
            if p3 is not None:
              m_val = _match_value_contraction(block[p3], p_buf, sc.batch_shape, sc.m_dim, sc.n_dim, sc.elt, f3)
              if m_val is not None:
                o_buf, d_dim, v_stage, v_batch = m_val
                matched_stmts.append(block[p3])
                dead_uids = {sc.out_buf.uid, e_buf.uid, p_buf.uid}
                in_chain = _buf_read_counts(matched_stmts, dead_uids)
                if all(binfo.readers.get(u, 0) == in_chain[u] for u in dead_uids):
                  all_hoist = hoist_before + hoist_m + hoist2 + hoist_l + hoist3
                  v_stage, uw_uid, uw_stmt = _unwrap_copy_stage(v_stage, v_batch, all_hoist, binfo, f3)
                  if uw_uid is not None:
                    dead_uids.add(uw_uid)
                  for h_st in all_hoist:
                    if h_st is uw_stmt or (isinstance(h_st, ir.Alloc) and h_st.var.uid in dead_uids):
                      continue
                    out.append(h_st)
                  for chk in sc.pre_checks:
                    out.append(chk)
                  sc_f, v_st_f, v_b_f, gqa_pre = _maybe_fold_gqa_group(sc, v_stage, v_batch)
                  out.extend(gqa_pre)
                  tile = _build_flash_monoid_tile(
                    sc_f,
                    o_buf,
                    d_dim,
                    v_st_f,
                    v_b_f,
                    m_buf,
                    l_buf,
                    None,
                    f3,
                    cpu_blas=cpu_blas,
                    cpu_tiled=not (target is not None and target.is_gpu),
                  )
                  ml_uids = {b.uid for b in (m_buf, l_buf) if b is not None}
                  ml_chain = _buf_read_counts(matched_stmts, ml_uids) if ml_uids else {}
                  ml_live_out = any(binfo.readers.get(u, 0) > ml_chain.get(u, 0) for u in ml_uids)
                  if ml_live_out:
                    out.append(tile)
                  else:
                    out.extend(
                      _maybe_wrap_flash_decoding(
                        sc_f, o_buf, d_dim, v_st_f, v_b_f, m_buf, l_buf, tile, f3, owner, target
                      )
                    )
                  gone.update(dead_uids)
                  walk_facts = f3
                  k = p3 + 1
                  changed = True
                  fused_done = True

      # --- Try Pattern 1A-train: S -> M=max(score_mod(S)) -> L=sum(exp(score_mod(S)-M)) -> P=exp(..)/L -> O=P@V ---
      if not fused_done:
        tf = walk_facts.fork()
        th1: list[Stmt] = []
        tp1 = _scan_to_next_map(j, tf, th1)
        if tp1 is not None:
          ms = _match_row_max_score_mod_map(block[tp1], sc.out_buf, sc.batch_shape, sc.m_dim, sc.n_dim, tf)
          modified = sc.score_scale is not None or sc.mask_fill is not None or sc.bias_stage is not None
          if ms is not None and (not modified or all(x is None for x in ms[1:7])):
            m_buf_t, t_scale, t_mc, t_mb, t_mi, t_mf, t_bias_e, t_ridx, t_jvar = ms
            th2: list[Stmt] = []
            tf2 = tf.fork()
            tp2 = _scan_to_next_map(tp1 + 1, tf2, th2)
            if tp2 is not None:
              l_buf_t = _match_row_sum_exp_score_mod_map(
                block[tp2], sc.out_buf, m_buf_t, sc.batch_shape, sc.m_dim, sc.n_dim, tf2, plain_only=modified
              )
              if l_buf_t is not None:
                th3: list[Stmt] = []
                tf3 = tf2.fork()
                tp3 = _scan_to_next_map(tp2 + 1, tf3, th3)
                if tp3 is not None:
                  p_buf_t = _match_ew_softmax_prob_map(
                    block[tp3],
                    sc.out_buf,
                    m_buf_t,
                    l_buf_t,
                    sc.batch_shape,
                    sc.m_dim,
                    sc.n_dim,
                    tf3,
                    plain_only=modified,
                  )
                  if p_buf_t is not None and p_buf_t.uid in binfo.local_allocs and p_buf_t.uid not in binfo.escapes:
                    th4: list[Stmt] = []
                    tf4 = tf3.fork()
                    tp4 = _scan_to_next_map(tp3 + 1, tf4, th4, skip_independent_of={sc.out_buf.uid, p_buf_t.uid})
                    if tp4 is not None:
                      m_val = _match_value_contraction(
                        block[tp4], p_buf_t, sc.batch_shape, sc.m_dim, sc.n_dim, sc.elt, tf4
                      )
                      if m_val is not None:
                        o_buf, d_dim, v_stage, v_batch = m_val
                        dead_uids = {sc.out_buf.uid, p_buf_t.uid}
                        t_stmts = [block[k], block[tp1], block[tp2], block[tp3], block[tp4]]
                        in_chain = _buf_read_counts(t_stmts, dead_uids)
                        if all(binfo.readers.get(u, 0) == in_chain[u] for u in dead_uids):
                          # Rebind t_mc / t_mi / t_bias_e from (t_ridx, t_jvar) onto (sc.batch_index, sc.i_var, sc.j_var)
                          r_sub = {a.uid: b for a, b in zip(t_ridx[:-1], sc.batch_index)}
                          r_sub[t_ridx[-1].uid] = sc.i_var
                          r_sub[t_jvar.uid] = sc.j_var
                          r_cl = Cloner(r_sub)
                          t_bias_st: TileStage | None = None
                          if t_bias_e is not None:
                            t_bias_st = _build_stage(
                              r_cl.expr(t_bias_e), (sc.i_var, sc.j_var), (sc.m_dim, sc.n_dim), {}, {}, "bias"
                            )
                          sc_mod = (
                            sc
                            if modified
                            else replace(
                              sc,
                              score_scale=t_scale,
                              mask_cond=None if t_mc is None else r_cl.expr(t_mc),
                              mask_buf=t_mb,
                              mask_index=None if t_mi is None else r_cl.expr(t_mi),
                              mask_fill=t_mf,
                              pre_checks=sc.pre_checks,
                              bias_stage=t_bias_st,
                            )
                          )
                          all_th = th1 + th2 + th3 + th4
                          v_stage, uw_uid, uw_stmt = _unwrap_copy_stage(v_stage, v_batch, all_th, binfo, tf4)
                          if uw_uid is not None:
                            dead_uids.add(uw_uid)
                          for h_st in all_th:
                            if h_st is uw_stmt or (isinstance(h_st, ir.Alloc) and h_st.var.uid in dead_uids):
                              continue
                            out.append(h_st)
                          for chk in sc.pre_checks:
                            out.append(chk)
                          tile = _build_flash_monoid_tile(
                            sc_mod,
                            o_buf,
                            d_dim,
                            v_stage,
                            v_batch,
                            m_buf_t,
                            l_buf_t,
                            None,
                            tf4,
                            cpu_blas=cpu_blas,
                            cpu_tiled=not (target is not None and target.is_gpu),
                          )
                          out.append(tile)
                          gone.update(dead_uids)
                          walk_facts = tf4
                          k = tp4 + 1
                          changed = True
                          fused_done = True

      # --- Try Pattern 1A-online_lse: S -> (M, L[, P])=online_lse(S) [-> P=exp(S-M)/L] -> O=P@V ---
      if not fused_done:
        of1 = walk_facts.fork()
        oh1: list[Stmt] = []
        op1 = _scan_to_next_map(j, of1, oh1)
        if op1 is not None:
          olse = _match_online_lse_map(block[op1], sc.out_buf, sc.batch_shape, sc.m_dim, sc.n_dim, of1)
          if olse is not None:
            om_buf, ol_buf, op_buf = olse
            o_stmts: list[Stmt] = [block[k], block[op1]]
            oh2: list[Stmt] = []
            of2 = of1.fork()
            op_pos: int | None = op1 if op_buf is not None else None
            if op_buf is None and om_buf is not None and ol_buf is not None:
              op2 = _scan_to_next_map(op1 + 1, of2, oh2)
              if op2 is not None:
                op_cand = _match_ew_softmax_prob_map(
                  block[op2], sc.out_buf, om_buf, ol_buf, sc.batch_shape, sc.m_dim, sc.n_dim, of2, plain_only=True
                )
                if op_cand is not None:
                  op_buf = op_cand
                  op_pos = op2
                  o_stmts.append(block[op2])
            if (
              op_buf is not None
              and op_pos is not None
              and op_buf.uid in binfo.local_allocs
              and op_buf.uid not in binfo.escapes
            ):
              oh3: list[Stmt] = []
              of3 = of2.fork()
              op3 = _scan_to_next_map(op_pos + 1, of3, oh3, skip_independent_of={sc.out_buf.uid, op_buf.uid})
              if op3 is not None:
                m_val = _match_value_contraction(block[op3], op_buf, sc.batch_shape, sc.m_dim, sc.n_dim, sc.elt, of3)
                if m_val is not None:
                  o_buf, d_dim, v_stage, v_batch = m_val
                  o_stmts.append(block[op3])
                  dead_uids = {sc.out_buf.uid, op_buf.uid}
                  in_chain = _buf_read_counts(o_stmts, dead_uids)
                  if all(binfo.readers.get(u, 0) == in_chain[u] for u in dead_uids):
                    m_keep = om_buf
                    if om_buf is not None and om_buf.uid in binfo.local_allocs and om_buf.uid not in binfo.escapes:
                      if binfo.readers.get(om_buf.uid, 0) == _buf_read_counts(o_stmts, {om_buf.uid})[om_buf.uid]:
                        dead_uids.add(om_buf.uid)
                        m_keep = None
                    l_keep = ol_buf
                    if ol_buf is not None and ol_buf.uid in binfo.local_allocs and ol_buf.uid not in binfo.escapes:
                      if binfo.readers.get(ol_buf.uid, 0) == _buf_read_counts(o_stmts, {ol_buf.uid})[ol_buf.uid]:
                        dead_uids.add(ol_buf.uid)
                        l_keep = None
                    all_oh = oh1 + oh2 + oh3
                    v_stage, uw_uid, uw_stmt = _unwrap_copy_stage(v_stage, v_batch, all_oh, binfo, of3)
                    if uw_uid is not None:
                      dead_uids.add(uw_uid)
                    for h_st in all_oh:
                      if h_st is uw_stmt or (isinstance(h_st, ir.Alloc) and h_st.var.uid in dead_uids):
                        continue
                      out.append(h_st)
                    for chk in sc.pre_checks:
                      out.append(chk)
                    sc_f, v_st_f, v_b_f, gqa_pre = _maybe_fold_gqa_group(sc, v_stage, v_batch)
                    out.extend(gqa_pre)
                    tile = _build_flash_monoid_tile(
                      sc_f,
                      o_buf,
                      d_dim,
                      v_st_f,
                      v_b_f,
                      m_keep,
                      l_keep,
                      None,
                      of3,
                      cpu_blas=cpu_blas,
                      cpu_tiled=not (target is not None and target.is_gpu),
                    )
                    if m_keep is None and l_keep is None:
                      out.extend(
                        _maybe_wrap_flash_decoding(
                          sc_f, o_buf, d_dim, v_st_f, v_b_f, m_keep, l_keep, tile, of3, owner, target
                        )
                      )
                    else:
                      out.append(tile)
                    gone.update(dead_uids)
                    walk_facts = of3
                    k = op3 + 1
                    changed = True
                    fused_done = True

      if fused_done:
        continue

      # --- Try Pattern 1B: Cut Cross-Entropy / LogSumExp (S -> [M ->] Z=S-m -> [S_exp ->] out=picked-log(s)) ---
      step_facts = walk_facts.fork()
      hoist_before = []
      p1 = _scan_to_next_map(j, step_facts, hoist_before)
      if p1 is not None:
        m_buf = None
        z_buf: Var | None = None
        z_pos: int | None = None
        hoist_m = []
        f_after_z = step_facts.fork()
        c_stmts: list[Stmt] = [block[k]]

        m_sub = _match_row_max_transform_map(
          block[p1], sc.out_buf, sc.batch_shape, sc.m_dim, sc.n_dim, step_facts, want_exp=False
        )
        if m_sub is not None:
          z_buf, m_buf, _ = m_sub
          z_pos = p1
          c_stmts.append(block[p1])
        else:
          m_only = _match_row_reduce_map(
            block[p1], sc.out_buf, sc.batch_shape, sc.m_dim, sc.n_dim, step_facts, want_op="max"
          )
          if m_only is not None:
            m_buf = m_only
            c_stmts.append(block[p1])
            p1b = _scan_to_next_map(p1 + 1, f_after_z, hoist_m, skip_independent_of={sc.out_buf.uid, m_buf.uid})
            if p1b is not None:
              zb = _match_ew_row_transform_map(
                block[p1b], sc.out_buf, m_buf, sc.batch_shape, sc.m_dim, sc.n_dim, f_after_z, "sub"
              )
              if zb is not None:
                z_buf = zb
                z_pos = p1b
                c_stmts.append(block[p1b])
              else:
                # Direct fused CCE form (e.g. par.map(row_loss, h, targets)):
                # S -> M -> out = log(sum(exp(S - M))) - (S[i, tgt[i]] - M[i]) (no 2D Z buffer!).
                m_direct = _match_cce_out_map(
                  block[p1b], sc.out_buf, m_buf, sc.batch_shape, sc.m_dim, sc.n_dim, sc.elt, f_after_z, fused_sub_m=True
                )
                if m_direct is not None:
                  out_buf, s_buf, idx_prefix, idx_j, mode = m_direct
                  c_stmts.append(block[p1b])
                  dead_uids = {sc.out_buf.uid}
                  in_chain = _buf_read_counts(c_stmts, dead_uids)
                  m_dead = (
                    m_buf.uid in binfo.local_allocs
                    and m_buf.uid not in binfo.escapes
                    and binfo.readers.get(m_buf.uid, 0) == _buf_read_counts(c_stmts, {m_buf.uid})[m_buf.uid]
                  )
                  if m_dead:
                    dead_uids.add(m_buf.uid)
                  if binfo.readers.get(sc.out_buf.uid, 0) == in_chain[sc.out_buf.uid]:
                    for h_st in hoist_before + hoist_m:
                      if isinstance(h_st, ir.Alloc) and h_st.var.uid in dead_uids:
                        continue
                      out.append(h_st)
                    for chk in sc.pre_checks:
                      out.append(chk)
                    out_map = block[p1b]
                    assert isinstance(out_map, IndexMap)
                    tile = _build_monoid_lse_tile(
                      sc,
                      out_buf,
                      None if m_dead else m_buf,
                      s_buf,
                      out_map.index,
                      idx_prefix,
                      idx_j,
                      mode,
                      f_after_z,
                      cpu_blas=cpu_blas,
                      cpu_tiled=not (target is not None and target.is_gpu),
                    )
                    out.append(tile)
                    gone.update(dead_uids)
                    walk_facts = f_after_z
                    k = p1b + 1
                    changed = True
                    continue
                # Training order: S -> M -> S_exp=sum(exp(S-M)) -> Z=S-M -> Picked=Z[i, tgt[i]]
                s_exp_buf = _match_row_sum_exp_score_mod_map(
                  block[p1b], sc.out_buf, m_buf, sc.batch_shape, sc.m_dim, sc.n_dim, f_after_z
                )
                if s_exp_buf is not None and len(sc.batch_shape) == 0:
                  hoist_z: list[Stmt] = []
                  f_z = f_after_z.fork()
                  p1c = _scan_to_next_map(p1b + 1, f_z, hoist_z)
                  if p1c is not None:
                    zb2 = _match_ew_row_transform_map(
                      block[p1c], sc.out_buf, m_buf, sc.batch_shape, sc.m_dim, sc.n_dim, f_z, "sub"
                    )
                    if zb2 is not None and zb2.uid in binfo.local_allocs and zb2.uid not in binfo.escapes:
                      hoist_pk: list[Stmt] = []
                      f_pk = f_z.fork()
                      p1d = _scan_to_next_map(p1c + 1, f_pk, hoist_pk)
                      if p1d is not None:
                        # Check if a shape-equality check ``dim == m_dim`` appears right after p1d (from picked - log_s)
                        post_chks: list[Stmt] = []
                        f_post = f_pk.fork()
                        p_after = p1d + 1
                        while p_after < n and isinstance(block[p_after], (Check, ir.Comment)):
                          f_post.record_stmt(block[p_after])
                          post_chks.append(block[p_after])
                          p_after += 1
                        pick_map_cand = block[p1d]
                        assert isinstance(pick_map_cand, IndexMap)
                        shape_ok = f_post.same_shape(pick_map_cand.shape, (sc.m_dim,))
                        pick_m = (
                          _match_cce_picked_map(
                            pick_map_cand, zb2, sc.m_dim, sc.n_dim, f_post, allow_dim_eq_check=shape_ok
                          )
                          if shape_ok
                          else None
                        )
                        if pick_m is not None:
                          pick_buf, idx_prefix, idx_j = pick_m
                          dead_uids = {sc.out_buf.uid, zb2.uid}
                          t_stmts = [block[k], block[p1], block[p1b], block[p1c], block[p1d]]
                          in_chain = _buf_read_counts(t_stmts, dead_uids)
                          if all(binfo.readers.get(u, 0) == in_chain[u] for u in dead_uids):
                            for h_st in hoist_before + hoist_m + hoist_z + hoist_pk + post_chks:
                              if isinstance(h_st, ir.Alloc) and h_st.var.uid in dead_uids:
                                continue
                              out.append(h_st)
                            for chk in sc.pre_checks:
                              out.append(chk)
                            tile = _build_monoid_lse_tile(
                              sc,
                              pick_buf,
                              m_buf,
                              s_exp_buf,
                              pick_map_cand.index,
                              idx_prefix,
                              idx_j,
                              "picked_minus_m",
                              f_post,
                              cpu_blas=cpu_blas,
                              cpu_tiled=not (target is not None and target.is_gpu),
                            )
                            out.append(tile)
                            gone.update(dead_uids)
                            walk_facts = f_post
                            k = p_after
                            changed = True
                            continue
                      else:
                        # Vertical fusion may have merged ``picked = Z[arange(M), tgt]``
                        # directly into the downstream 1D reduction ``sum(picked - log(s_exp))``.
                        hoist_red: list[Stmt] = []
                        f_red = f_z.fork()
                        p_red: int | None = None
                        pos_r = p1c + 1
                        while pos_r < n:
                          tr = block[pos_r]
                          if isinstance(tr, (ir.Comment, ir.Alloc, Check)) or (
                            isinstance(tr, Assign) and not isinstance(tr.var.type, BufType) and is_pure_expr(tr.value)
                          ):
                            f_red.record_stmt(tr)
                            hoist_red.append(tr)
                            pos_r += 1
                            continue
                          if isinstance(tr, IndexReduce):
                            p_red = pos_r
                          break
                        if p_red is not None:
                          red = block[p_red]
                          assert isinstance(red, IndexReduce)
                          pick_r = _match_cce_picked_reduce(
                            red,
                            zb2,
                            sc.m_dim,
                            sc.n_dim,
                            f_red,
                            {sc.out_buf.uid, m_buf.uid, s_exp_buf.uid, zb2.uid},
                          )
                          if pick_r is not None:
                            load_pos, load_var, idx_prefix, idx_j = pick_r
                            dead_uids = {sc.out_buf.uid, zb2.uid}
                            t_stmts = [block[k], block[p1], block[p1b], block[p1c], red]
                            in_chain = _buf_read_counts(t_stmts, dead_uids)
                            if _buf_read_counts([red], {sc.out_buf.uid})[sc.out_buf.uid] == 0 and all(
                              binfo.readers.get(u, 0) == in_chain[u] for u in dead_uids
                            ):
                              pick_buf = Var("cce_pk", BufType(sc.elt))
                              owner.owned.append(pick_buf)
                              for h_st in hoist_before + hoist_m + hoist_z + hoist_red:
                                if isinstance(h_st, ir.Alloc) and h_st.var.uid in dead_uids:
                                  continue
                                out.append(h_st)
                              for chk in sc.pre_checks:
                                out.append(chk)
                              out.append(ir.Alloc(pick_buf, sc.m_dim, zero=False))
                              tile = _build_monoid_lse_tile(
                                sc,
                                pick_buf,
                                m_buf,
                                s_exp_buf,
                                red.index,
                                idx_prefix,
                                idx_j,
                                "picked_minus_m",
                                f_red,
                                cpu_blas=cpu_blas,
                                cpu_tiled=not (target is not None and target.is_gpu),
                              )
                              out.append(tile)
                              new_body = list(red.body)
                              orig_st = new_body[load_pos]
                              if isinstance(orig_st, Assign):
                                new_body[load_pos] = Assign(
                                  load_var, _replace_buf_load(orig_st.value, zb2, Load(pick_buf, red.index[0]))
                                )
                              else:
                                new_body[load_pos] = Assign(load_var, Load(pick_buf, red.index[0]))
                              out.append(replace(red, body=new_body))
                              gone.update(dead_uids)
                              walk_facts = f_red
                              k = p_red + 1
                              changed = True
                              continue

        if (
          z_buf is not None and z_pos is not None and z_buf.uid in binfo.local_allocs and z_buf.uid not in binfo.escapes
        ):
          hoist2 = []
          f2 = f_after_z.fork()
          p2 = _scan_to_next_map(z_pos + 1, f2, hoist2)
          if p2 is not None:
            m_out = _match_cce_out_map(block[p2], z_buf, m_buf, sc.batch_shape, sc.m_dim, sc.n_dim, sc.elt, f2)
            if m_out is not None:
              out_buf, s_buf, idx_prefix, idx_j, mode = m_out
              c_stmts.append(block[p2])
              dead_uids = {sc.out_buf.uid, z_buf.uid}
              in_chain = _buf_read_counts(c_stmts, dead_uids)
              if all(binfo.readers.get(u, 0) == in_chain[u] for u in dead_uids):
                for h_st in hoist_before + hoist_m + hoist2:
                  if isinstance(h_st, ir.Alloc) and h_st.var.uid in dead_uids:
                    continue
                  out.append(h_st)
                for chk in sc.pre_checks:
                  out.append(chk)
                out_map = block[p2]
                assert isinstance(out_map, IndexMap)
                tile = _build_monoid_lse_tile(
                  sc,
                  out_buf,
                  m_buf,
                  s_buf,
                  out_map.index,
                  idx_prefix,
                  idx_j,
                  mode,
                  f2,
                  cpu_blas=cpu_blas,
                  cpu_tiled=not (target is not None and target.is_gpu),
                )
                out.append(tile)
                gone.update(dead_uids)
                walk_facts = f2
                k = p2 + 1
                changed = True
                continue
            else:
              # Unfused form (when s_buf = sum(exp(z)) is also read by AD backward!): S_map followed by Out_map
              s_only = _match_row_reduce_map(
                block[p2], z_buf, sc.batch_shape, sc.m_dim, sc.n_dim, f2, want_op="add", want_exp_input=True
              )
              if s_only is not None:
                c_stmts.append(block[p2])
                hoist_s: list[Stmt] = []
                f_after_s = f2.fork()
                p2b = _scan_to_next_map(p2 + 1, f_after_s, hoist_s)
                if p2b is not None:
                  g_out = _match_cce_gather_only_out_map(
                    block[p2b], z_buf, s_only, sc.batch_shape, sc.m_dim, sc.n_dim, f_after_s
                  )
                  if g_out is not None:
                    out_buf, idx_prefix, idx_j = g_out
                    c_stmts.append(block[p2b])
                    dead_uids = {sc.out_buf.uid, z_buf.uid}
                    in_chain = _buf_read_counts(c_stmts, dead_uids)
                    if all(binfo.readers.get(u, 0) == in_chain[u] for u in dead_uids):
                      for h_st in hoist_before + hoist_m + hoist2 + hoist_s:
                        if isinstance(h_st, ir.Alloc) and h_st.var.uid in dead_uids:
                          continue
                        out.append(h_st)
                      for chk in sc.pre_checks:
                        out.append(chk)
                      out_map = block[p2b]
                      assert isinstance(out_map, IndexMap)
                      tile = _build_monoid_lse_tile(
                        sc,
                        out_buf,
                        m_buf,
                        s_only,
                        out_map.index,
                        idx_prefix,
                        idx_j,
                        "picked_minus_lse",
                        f_after_s,
                        cpu_blas=cpu_blas,
                        cpu_tiled=not (target is not None and target.is_gpu),
                      )
                      out.append(tile)
                      gone.update(dead_uids)
                      walk_facts = f_after_s
                      k = p2b + 1
                      changed = True
                      continue

    # --- Tier 2: Generalized score-producer + streaming associative monoids ---
    gen = _try_fuse_general_chain(
      block,
      k,
      walk_facts,
      binfo,
      owner,
      fast_math=fast_math,
      cpu_blas=cpu_blas,
      cpu_tiled=not (target is not None and target.is_gpu),
    )
    if gen is not None:
      emitted_g, dead_g, next_k, next_facts = gen
      out.extend(emitted_g)
      gone.update(dead_g)
      walk_facts = next_facts
      k = next_k
      changed = True
      continue

    out.append(s)
    k += 1
  return out, changed


def _extract_linear_load_expr(e: Expr, locals_map: dict[int, Expr], budget: int = 8) -> Expr:
  return _resolve_local(e, locals_map, budget)


def _match_dual_score_map(s: ir.Stmt, facts: IndexFacts):
  """Match a dual primal+tangent Q@K^T score IndexMap produced by ``par.jvp`` / ``par.hvp``.

  Returns a dict with ``(batch_shape, batch_idx, m_dim, n_dim, k_dim, i_var, j_var, k_var,
  elt, s_buf, ds_buf, scale, s_val_expr, ds_val_expr, k_stmts)`` or ``None``.
  """
  if not isinstance(s, IndexMap) or len(s.shape) < 2 or s.ordered or s.scope.owned:
    return None
  body = [t for t in s.body if not (isinstance(t, ReleaseScope) and t.scope is s.scope)]
  stores = [t for t in body if isinstance(t, Store)]
  if len(stores) != 2:
    return None
  st_s, st_ds = stores[0], stores[1]
  s_buf, ds_buf = st_s.buf, st_ds.buf
  if s_buf.uid == ds_buf.uid or s_buf.type.elt is not ds_buf.type.elt:
    return None
  elt = s_buf.type.elt
  if elt.kind != "f":
    return None
  batch_shape = s.shape[:-2]
  batch_idx = s.index[:-2]
  m_dim, n_dim = s.shape[-2], s.shape[-1]
  i_var, j_var = s.index[-2], s.index[-1]
  expected_pos = row_major_index((*batch_idx, i_var, j_var), (*batch_shape, m_dim, n_dim))
  f_body = facts.fork()
  locals_map: dict[int, Expr] = {}
  reds: list[IndexReduce] = []
  for t in body:
    if isinstance(t, Assign):
      locals_map[t.var.uid] = t.value
      f_body.record_stmt(t)
    elif isinstance(t, IndexReduce):
      reds.append(t)
    elif isinstance(t, Store):
      continue
    else:
      return None
  if not (f_body.same_expr(st_s.index, expected_pos) and f_body.same_expr(st_ds.index, expected_pos)):
    return None
  # Collect add-folds across 1 or 2 IndexReduce statements with identical 1-D reduction shape (k_dim,)
  folds_info: list[tuple[IndexReduce, ir.Fold]] = []
  for red in reds:
    if len(red.shape) != 1 or red.where is not None or red.scope.owned:
      return None
    for f in red.folds:
      if f.op != "add" or f.combine or f.carries:
        return None
      folds_info.append((red, f))
  if len(folds_info) != 2:
    return None
  (red1, f1), (red2, f2) = folds_info
  if not f_body.same_expr(red1.shape[0], red2.shape[0]):
    return None
  k_dim = red1.shape[0]
  # Match s_val = red1.result (* scale) and ds_val = red2.result (* scale)
  sv = _resolve_local(st_s.value, locals_map)
  dsv = _resolve_local(st_ds.value, locals_map)

  def _unwrap_scale(e: Expr, target_uid: int) -> tuple[bool, Expr | None]:
    if isinstance(e, Var) and e.uid == target_uid:
      return True, None
    if isinstance(e, Prim) and e.op == "mul" and len(e.args) == 2:
      a0, a1 = _resolve_local(e.args[0], locals_map), _resolve_local(e.args[1], locals_map)
      if isinstance(a0, Var) and a0.uid == target_uid:
        return True, a1
      if isinstance(a1, Var) and a1.uid == target_uid:
        return True, a0
    return False, None

  ok_s, sc_s = _unwrap_scale(sv, f1.result.uid)
  ok_ds, sc_ds = _unwrap_scale(dsv, f2.result.uid)
  if not (ok_s and ok_ds):
    return None
  if (sc_s is None) != (sc_ds is None):
    return None
  if sc_s is not None and sc_ds is not None and not f_body.same_expr(sc_s, sc_ds):
    return None
  # Build a clean merged k-loop body that evaluates both s_term and ds_term given (batch_idx, i_var, j_var, k_var)
  k_var = Var("fjk", I)
  cl1 = Cloner({red1.index[0].uid: k_var})
  for v in defined(red1.body).values():
    cl1.var(v)
  k_stmts1 = [cl1.stmt(t) for t in red1.body]
  s_term = cl1.expr(f1.value)

  cl2 = Cloner({red2.index[0].uid: k_var})
  for v in defined(red2.body).values():
    cl2.var(v)
  k_stmts2 = [cl2.stmt(t) for t in red2.body]
  ds_term = cl2.expr(f2.value)

  # Capture outer locals referenced in k_stmts (e.g. off_q, off_k)
  outer_assigns = [t for t in body if isinstance(t, Assign) and t.var.uid not in {f1.result.uid, f2.result.uid}]
  # Exclude assigns that depend on f1.result or f2.result
  red_uids = {f1.result.uid, f2.result.uid}
  pre_assigns = [t for t in outer_assigns if not _expr_uses_uids(t.value, red_uids)]

  return {
    "batch_shape": batch_shape,
    "batch_idx": batch_idx,
    "m_dim": m_dim,
    "n_dim": n_dim,
    "k_dim": k_dim,
    "i_var": i_var,
    "j_var": j_var,
    "k_var": k_var,
    "elt": elt,
    "s_buf": s_buf,
    "ds_buf": ds_buf,
    "scale": sc_s,
    "pre_assigns": pre_assigns,
    "k_stmts": k_stmts1 + k_stmts2,
    "s_term": s_term,
    "ds_term": ds_term,
  }


def _match_dual_output_map(
  s: ir.Stmt, p_buf: Var, dp_buf: Var, batch_shape, m_dim, n_dim, elt: ScalarType, facts: IndexFacts
):
  """Match dual primal+tangent ``O = P @ V, dO = dP @ V + P @ dV`` IndexMap."""
  if not isinstance(s, IndexMap) or len(s.shape) != len(batch_shape) + 2 or s.ordered or s.scope.owned:
    return None
  if not facts.same_shape(s.shape[:-1], (*batch_shape, m_dim)):
    return None
  d_dim = s.shape[-1]
  body = [t for t in s.body if not (isinstance(t, ReleaseScope) and t.scope is s.scope)]
  stores = [t for t in body if isinstance(t, Store)]
  if len(stores) != 2:
    return None
  st_o, st_do = stores[0], stores[1]
  o_buf, do_buf = st_o.buf, st_do.buf
  if o_buf.uid == do_buf.uid or o_buf.type.elt is not elt or do_buf.type.elt is not elt:
    return None
  b_idx, i_var, d_var = s.index[:-2], s.index[-2], s.index[-1]
  exp_pos = row_major_index((*b_idx, i_var, d_var), (*batch_shape, m_dim, d_dim))
  f_body = facts.fork()
  locals_map: dict[int, Expr] = {}
  reds: list[IndexReduce] = []
  for t in body:
    if isinstance(t, Assign):
      locals_map[t.var.uid] = t.value
      f_body.record_stmt(t)
    elif isinstance(t, IndexReduce):
      reds.append(t)
    elif isinstance(t, Store):
      continue
    else:
      return None
  if not (f_body.same_expr(st_o.index, exp_pos) and f_body.same_expr(st_do.index, exp_pos)):
    return None
  folds_info: list[tuple[IndexReduce, ir.Fold]] = []
  for red in reds:
    if len(red.shape) != 1 or not f_body.same_expr(red.shape[0], n_dim) or red.where is not None or red.scope.owned:
      return None
    for f in red.folds:
      if f.op != "add" or f.combine or f.carries:
        return None
      folds_info.append((red, f))
  if len(folds_info) != 2:
    return None
  (red1, f1), (red2, f2) = folds_info
  ov = _resolve_local(st_o.value, locals_map)
  dov = _resolve_local(st_do.value, locals_map)
  if not (isinstance(ov, Var) and ov.uid == f1.result.uid and isinstance(dov, Var) and dov.uid == f2.result.uid):
    return None
  # Check that red1 reads p_buf and extracts v_expr, and red2 reads dp_buf and optionally p_buf (for dV)
  j_v = Var("fj_ov", I)
  cl1 = Cloner({red1.index[0].uid: j_v})
  for v in defined(red1.body).values():
    cl1.var(v)
  loc1 = dict(locals_map)
  for t in red1.body:
    if isinstance(t, Assign):
      loc1[t.var.uid] = t.value
  f1_expr = _resolve_local(f1.value, loc1)
  if not (isinstance(f1_expr, Prim) and f1_expr.op == "mul" and len(f1_expr.args) == 2):
    return None
  a0, a1 = _resolve_local(f1_expr.args[0], loc1), _resolve_local(f1_expr.args[1], loc1)
  if isinstance(a0, Load) and a0.buf.uid == p_buf.uid:
    v_load_raw = a1
  elif isinstance(a1, Load) and a1.buf.uid == p_buf.uid:
    v_load_raw = a0
  else:
    return None
  # Extract dv_load_raw (optional, may be None if V has zero tangent) from red2
  loc2 = dict(locals_map)
  for t in red2.body:
    if isinstance(t, Assign):
      loc2[t.var.uid] = t.value
  f2_expr = _resolve_local(f2.value, loc2)
  # Check red2 mentions dp_buf
  if not any(isinstance(x, Load) and x.buf.uid == dp_buf.uid for x in ir.walk_expr(f2_expr)):
    return None
  dv_load_raw: Expr | None = None
  # Typical form: (v_load * dp_load) + (p_load * dv_load) or just (v_load * dp_load)
  terms = [f2_expr]
  if isinstance(f2_expr, Prim) and f2_expr.op == "add":
    terms = [_resolve_local(f2_expr.args[0], loc2), _resolve_local(f2_expr.args[1], loc2)]
  for tm in terms:
    if isinstance(tm, Prim) and tm.op == "mul" and len(tm.args) == 2:
      t0, t1 = _resolve_local(tm.args[0], loc2), _resolve_local(tm.args[1], loc2)
      if isinstance(t0, Load) and t0.buf.uid == p_buf.uid:
        dv_load_raw = t1
      elif isinstance(t1, Load) and t1.buf.uid == p_buf.uid:
        dv_load_raw = t0
  # Clone v_load and dv_load with red1/red2 index vars mapped to j_v, retaining outer index vars (b_idx, d_var)
  v_expr = cl1.expr(v_load_raw)
  cl2 = Cloner({red2.index[0].uid: j_v})
  dv_expr = cl2.expr(dv_load_raw) if dv_load_raw is not None else None
  return {
    "o_buf": o_buf,
    "do_buf": do_buf,
    "d_dim": d_dim,
    "b_idx": b_idx,
    "i_var": i_var,
    "d_var": d_var,
    "j_var": j_v,
    "v_expr": v_expr,
    "dv_expr": dv_expr,
    "outer_assigns": [t for t in body if isinstance(t, Assign) and t.var.uid not in {f1.result.uid, f2.result.uid}],
  }


def _try_fuse_flash_jvp(block: list[Stmt], k: int, facts: IndexFacts, binfo: BufferInfo):
  """Fuse dual FlashAttention JVP chain ``(S, dS) -> softmax_jvp -> (O, dO)`` into a
  single zero-O(T^2) streaming parallel ``IndexMap`` over ``(*batch, M)``."""
  sc = _match_dual_score_map(block[k], facts)
  if sc is None:
    return None
  s_buf, ds_buf = sc["s_buf"], sc["ds_buf"]
  if s_buf.uid not in binfo.local_allocs or ds_buf.uid not in binfo.local_allocs:
    return None
  if s_buf.uid in binfo.escapes or ds_buf.uid in binfo.escapes:
    return None
  batch_shape, m_dim, n_dim, elt = sc["batch_shape"], sc["m_dim"], sc["n_dim"], sc["elt"]
  n = len(block)
  # Scan forward over softmax_jvp intermediate maps until we hit the dual O/dO output map
  walk_f = facts.fork()
  hoisted: list[Stmt] = []
  chain_stmts: list[Stmt] = [block[k]]
  mid_bufs: set[int] = {s_buf.uid, ds_buf.uid}
  m_buf_out: Var | None = None
  l_buf_out: Var | None = None
  p_buf: Var | None = None
  dp_buf: Var | None = None
  end_pos: int | None = None
  o_info = None

  idx = k + 1
  seen_softmax_pair = False
  while idx < n and idx - k <= 96:
    st = block[idx]
    if isinstance(st, (ir.Alloc, ir.Release, Assign, Check, ir.Comment)):
      walk_f.record_stmt(st)
      hoisted.append(st)
      idx += 1
      continue
    if not isinstance(st, IndexMap):
      break
    # Check if this is the dual O/dO map once we have (p_buf, dp_buf)
    if seen_softmax_pair and p_buf is not None and dp_buf is not None:
      cand_o = _match_dual_output_map(st, p_buf, dp_buf, batch_shape, m_dim, n_dim, elt, walk_f)
      if cand_o is not None:
        o_info = cand_o
        end_pos = idx
        chain_stmts.append(st)
        break
    # Check if this map is an independent transpose (bt / d_bt) of V / dV that doesn't read mid_bufs
    reads_mid = any(
      isinstance(e, Load) and e.buf.uid in mid_bufs
      for s_ in ir.walk_stmts([st])
      for root_e in ir.stmt_exprs(s_)
      for e in ir.walk_expr(root_e)
    )
    if not reads_mid:
      hoisted.append(st)
      idx += 1
      continue
    # Otherwise this map is part of the softmax_jvp chain: verify it writes local buffers only
    st_stores = [t for t in ir.walk_stmts([st]) if isinstance(t, Store)]
    if not st_stores:
      return None
    chain_stmts.append(st)
    # Identify m_buf (first 1-store max reduction of s_buf), l_buf (if stored), and (p_buf, dp_buf)
    if m_buf_out is None and len(st_stores) == 1:
      m_cand = _match_row_reduce_map(st, s_buf, batch_shape, m_dim, n_dim, walk_f, want_op="max")
      down_scale: Expr | None = None
      if m_cand is None:
        # Handle downstream scaling `max_j (s_buf[i, j] * scale)` when s_buf came from an unscaled matmul (e.g. blas=False)
        reds_m = [
          r for r in ir.walk_stmts([st]) if isinstance(r, IndexReduce) and len(r.folds) == 1 and r.folds[0].op == "max"
        ]
        if len(reds_m) == 1 and reds_m[0].where is None:
          rm = reds_m[0]
          loc_m = {t.var.uid: t.value for t in ir.walk_stmts([st]) if isinstance(t, Assign)}
          fv = _resolve_local(rm.folds[0].value, loc_m)
          loop_uids = {v.uid for v in (*st.index, *rm.index)}
          if isinstance(fv, Load) and fv.buf.uid == s_buf.uid:
            m_cand = st_stores[0].buf
          elif isinstance(fv, Prim) and fv.op == "mul" and len(fv.args) == 2:
            a0, a1 = _resolve_local(fv.args[0], loc_m), _resolve_local(fv.args[1], loc_m)
            if isinstance(a0, Load) and a0.buf.uid == s_buf.uid and not _expr_uses_uids(a1, loop_uids):
              m_cand, down_scale = st_stores[0].buf, a1
            elif isinstance(a1, Load) and a1.buf.uid == s_buf.uid and not _expr_uses_uids(a0, loop_uids):
              m_cand, down_scale = st_stores[0].buf, a0
      if m_cand is not None:
        if down_scale is not None:
          sc["scale"] = down_scale if sc["scale"] is None else ops.prim("mul", (sc["scale"], down_scale), elt)
        m_buf_out = m_cand
        mid_bufs.add(m_cand.uid)
        idx += 1
        continue
    for st_s in st_stores:
      mid_bufs.add(st_s.buf.uid)
    has_exp = any(
      isinstance(e, Prim) and e.op == "exp"
      for s_ in ir.walk_stmts([st])
      for root_e in ir.stmt_exprs(s_)
      for e in ir.walk_expr(root_e)
    )
    has_nested_n = any(
      isinstance(s_, IndexMap) and s_ is not st and len(s_.shape) == 1 and walk_f.same_expr(s_.shape[0], n_dim)
      for s_ in ir.walk_stmts([st])
    )
    is_mn_map = (
      len(st.shape) == len(batch_shape) + 2 and walk_f.same_shape(st.shape, (*batch_shape, m_dim, n_dim))
    ) or (len(st.shape) == len(batch_shape) + 1 and has_nested_n)
    is_row_map = len(st.shape) == len(batch_shape) + 1 and not has_nested_n
    if is_row_map and len(st_stores) == 4 and m_buf_out is None and l_buf_out is None:
      # SSA AD fused online LSE + JVP row map stores (m, l, dm, dl)
      m_buf_out = st_stores[0].buf
      l_buf_out = st_stores[1].buf
    elif is_row_map and (has_exp or l_buf_out is None and len(st_stores) == 2):
      l_buf_out = st_stores[0].buf
    elif is_mn_map and len(st_stores) >= 2 and (has_exp or l_buf_out is not None):
      p_cand, dp_cand = None, None
      for st_s in st_stores:
        if walk_f.same_expr(st_s.index, row_major_index((*st.index,), (*batch_shape, m_dim))) and l_buf_out is None:
          l_buf_out = st_s.buf
        elif p_cand is None:
          p_cand = st_s.buf
        elif dp_cand is None:
          dp_cand = st_s.buf
      if p_cand is not None and dp_cand is not None:
        p_buf, dp_buf = p_cand, dp_cand
        seen_softmax_pair = True
    idx += 1

  if o_info is None or end_pos is None or p_buf is None or dp_buf is None:
    return None

  # Determine which intermediate buffers are truly dead vs read externally (e.g. m_buf, l_buf in HVP)
  in_chain = _buf_read_counts(chain_stmts, mid_bufs)
  dead_uids: set[int] = set()
  keep_m = False
  keep_l = False
  for u in mid_bufs:
    ext_reads = binfo.readers.get(u, 0) - in_chain.get(u, 0)
    if ext_reads == 0 and u not in binfo.escapes:
      dead_uids.add(u)
    elif m_buf_out is not None and u == m_buf_out.uid:
      keep_m = True
    elif l_buf_out is not None and u == l_buf_out.uid:
      keep_l = True
    else:
      # An O(T^2) buffer escapes or is read externally — abort fusion safely
      return None
  # Must eliminate S, dS, P, dP
  if not ({s_buf.uid, ds_buf.uid, p_buf.uid, dp_buf.uid} <= dead_uids):
    return None

  # Build ONE zero-O(T^2) parallel IndexMap over (*batch, M) computing O, dO (and m, l if kept)
  zero_c = Const(0.0, elt)
  neg_inf = Const(float("-inf"), elt)
  b_vars = tuple(Var(f"fjb{bi}", I) for bi in range(len(batch_shape)))
  i_var = Var("fji", I)
  d_dim = o_info["d_dim"]
  o_buf, do_buf = o_info["o_buf"], o_info["do_buf"]
  row_i = row_major_index((*b_vars, i_var), (*batch_shape, m_dim))
  row_out_base = imul(row_i, d_dim)

  def _emit_score_pair(j_e: Expr, dst_blk: list[Stmt]) -> tuple[Var, Var]:
    sub = {sc["i_var"].uid: i_var, sc["j_var"].uid: j_e}
    for bv_old, bv_new in zip(sc["batch_idx"], b_vars):
      sub[bv_old.uid] = bv_new
    cl_pre = Cloner(sub)
    for t in sc["pre_assigns"]:
      cl_pre.var(t.var)
      dst_blk.append(cl_pre.stmt(t))
    s_acc = Var("fjs", elt)
    ds_acc = Var("fjds", elt)
    dst_blk.append(Assign(s_acc, zero_c))
    dst_blk.append(Assign(ds_acc, zero_c))
    k_lp = Var("fjk", I)
    cl_k = Cloner({**cl_pre.m, sc["k_var"].uid: k_lp})
    for v in defined(sc["k_stmts"]).values():
      cl_k.var(v)
    k_blk: list[Stmt] = [cl_k.stmt(t) for t in sc["k_stmts"]]
    k_blk.append(Assign(s_acc, ops.prim("add", (s_acc, cl_k.expr(sc["s_term"])), elt)))
    k_blk.append(Assign(ds_acc, ops.prim("add", (ds_acc, cl_k.expr(sc["ds_term"])), elt)))
    dst_blk.append(ForRange(k_lp, ZERO, sc["k_dim"], ONE, k_blk, Scope("loop"), simd=True))
    s_v = Var("fjs_v", elt)
    ds_v = Var("fjds_v", elt)
    if sc["scale"] is not None:
      sc_e = cl_pre.expr(sc["scale"])
      dst_blk.append(Assign(s_v, ops.prim("mul", (s_acc, sc_e), elt)))
      dst_blk.append(Assign(ds_v, ops.prim("mul", (ds_acc, sc_e), elt)))
    else:
      dst_blk.append(Assign(s_v, s_acc))
      dst_blk.append(Assign(ds_v, ds_acc))
    return s_v, ds_v

  map_scope = Scope("loop")
  map_body: list[Stmt] = []

  # Pass 1: m_i = max_j S_{ij}
  m_var = Var("fjm", elt)
  map_body.append(Assign(m_var, neg_inf))
  j1 = Var("fjj1", I)
  j1_blk: list[Stmt] = []
  s1, _ = _emit_score_pair(j1, j1_blk)
  j1_blk.append(Assign(m_var, ops.prim("max", (m_var, s1), elt)))
  map_body.append(ForRange(j1, ZERO, n_dim, ONE, j1_blk, Scope("loop")))

  # Pass 2: l_i = sum_j exp(S_{ij} - m_i), ds_num_i = sum_j exp(S_{ij} - m_i) * dS_{ij}
  l_var = Var("fjl", elt)
  ds_num = Var("fjdsn", elt)
  map_body.append(Assign(l_var, zero_c))
  map_body.append(Assign(ds_num, zero_c))
  j2 = Var("fjj2", I)
  j2_blk: list[Stmt] = []
  s2, ds2 = _emit_score_pair(j2, j2_blk)
  e2 = Var("fje2", elt)
  j2_blk.append(Assign(e2, ops.prim("exp", (ops.prim("sub", (s2, m_var), elt),), elt)))
  j2_blk.append(Assign(l_var, ops.prim("add", (l_var, e2), elt)))
  j2_blk.append(Assign(ds_num, ops.prim("add", (ds_num, ops.prim("mul", (e2, ds2), elt)), elt)))
  map_body.append(ForRange(j2, ZERO, n_dim, ONE, j2_blk, Scope("loop")))
  inv_l = Var("fjil", elt)
  mu_ds = Var("fjmuds", elt)
  map_body.append(Assign(inv_l, ops.prim("div", (Const(1.0, elt), l_var), elt)))
  map_body.append(Assign(mu_ds, ops.prim("mul", (ds_num, inv_l), elt)))
  if keep_m and m_buf_out is not None:
    map_body.append(Store(m_buf_out, row_i, m_var))
  if keep_l and l_buf_out is not None:
    map_body.append(Store(l_buf_out, row_i, l_var))

  # Pass 3: Zero O[i, :], dO[i, :], then stream over j in 0..N accumulating O & dO
  d0 = Var("fjd0", I)
  d0_blk: list[Stmt] = [
    Store(o_buf, iadd(row_out_base, d0), zero_c),
    Store(do_buf, iadd(row_out_base, d0), zero_c),
  ]
  map_body.append(ForRange(d0, ZERO, d_dim, ONE, d0_blk, Scope("loop"), simd=True))

  j3 = Var("fjj3", I)
  j3_blk: list[Stmt] = []
  s3, ds3 = _emit_score_pair(j3, j3_blk)
  p3 = Var("fjp3", elt)
  dp3 = Var("fjdp3", elt)
  j3_blk.append(Assign(p3, ops.prim("mul", (ops.prim("exp", (ops.prim("sub", (s3, m_var), elt),), elt), inv_l), elt)))
  j3_blk.append(Assign(dp3, ops.prim("mul", (p3, ops.prim("sub", (ds3, mu_ds), elt)), elt)))

  d3 = Var("fjd3", I)
  o_sub = {o_info["i_var"].uid: i_var, o_info["d_var"].uid: d3, o_info["j_var"].uid: j3}
  for bv_old, bv_new in zip(o_info["b_idx"], b_vars):
    o_sub[bv_old.uid] = bv_new
  cl_o = Cloner(o_sub)
  d3_blk: list[Stmt] = []
  for t in o_info["outer_assigns"]:
    cl_o.var(t.var)
    d3_blk.append(cl_o.stmt(t))
  v3 = Var("fjv3", elt)
  d3_blk.append(Assign(v3, cl_o.expr(o_info["v_expr"])))
  out_pos = iadd(row_out_base, d3)
  d3_blk.append(Store(o_buf, out_pos, ops.prim("add", (Load(o_buf, out_pos), ops.prim("mul", (p3, v3), elt)), elt)))
  do_inc: Expr = ops.prim("mul", (dp3, v3), elt)
  if o_info["dv_expr"] is not None:
    dv3 = Var("fjdv3", elt)
    d3_blk.append(Assign(dv3, cl_o.expr(o_info["dv_expr"])))
    do_inc = ops.prim("add", (do_inc, ops.prim("mul", (p3, dv3), elt)), elt)
  d3_blk.append(Store(do_buf, out_pos, ops.prim("add", (Load(do_buf, out_pos), do_inc), elt)))
  j3_blk.append(ForRange(d3, ZERO, d_dim, ONE, d3_blk, Scope("loop"), simd=True))
  map_body.append(ForRange(j3, ZERO, n_dim, ONE, j3_blk, Scope("loop")))
  map_body.append(ReleaseScope(map_scope))

  fused_map = IndexMap((*batch_shape, m_dim), (*b_vars, i_var), map_body, map_scope, False, True, block[k].loc)
  clean_hoisted = [h for h in hoisted if not (isinstance(h, (ir.Alloc, ir.Release)) and h.var.uid in dead_uids)]
  return clean_hoisted, fused_map, dead_uids, end_pos, walk_f


def _match_dual_p_remat(
  s: Stmt, s_buf: Var, ds_buf: Var, batch_shape, m_dim, n_dim, elt: ScalarType, facts: IndexFacts
):
  """Match dual rematerialized softmax ``(P, dP)`` from ``(S_remat, dS_remat, m, l, dm, dl)``."""
  if not isinstance(s, IndexMap) or len(s.shape) != len(batch_shape) + 2 or s.ordered or s.scope.owned:
    return None
  if not facts.same_shape(s.shape, (*batch_shape, m_dim, n_dim)):
    return None
  body = [t for t in s.body if not (isinstance(t, ReleaseScope) and t.scope is s.scope)]
  stores = [t for t in body if isinstance(t, Store)]
  if len(stores) != 2:
    return None
  st_p, st_dp = stores[0], stores[1]
  p_buf, dp_buf = st_p.buf, st_dp.buf
  if p_buf.uid == dp_buf.uid or p_buf.type.elt is not elt or dp_buf.type.elt is not elt:
    return None
  b_idx, i_var, j_var = s.index[:-2], s.index[-2], s.index[-1]
  exp_pos = row_major_index((*b_idx, i_var, j_var), (*batch_shape, m_dim, n_dim))
  exp_row = row_major_index((*b_idx, i_var), (*batch_shape, m_dim))
  f_body = facts.fork()
  locals_map: dict[int, Expr] = {}
  for t in body:
    if isinstance(t, Assign):
      locals_map[t.var.uid] = t.value
      f_body.record_stmt(t)
    elif not isinstance(t, Store):
      return None
  if not (f_body.same_expr(st_p.index, exp_pos) and f_body.same_expr(st_dp.index, exp_pos)):
    return None
  pv = _resolve_local(st_p.value, locals_map)
  if not (isinstance(pv, Prim) and pv.op == "div" and len(pv.args) == 2):
    return None
  num = _resolve_local(pv.args[0], locals_map)
  den = _resolve_local(pv.args[1], locals_map)
  if not (isinstance(den, Load) and f_body.same_expr(den.index, exp_row)):
    return None
  if not (isinstance(num, Prim) and num.op == "exp" and len(num.args) == 1):
    return None
  diff = _resolve_local(num.args[0], locals_map)
  if not (isinstance(diff, Prim) and diff.op == "sub" and len(diff.args) == 2):
    return None
  s_ld = _resolve_local(diff.args[0], locals_map)
  m_ld = _resolve_local(diff.args[1], locals_map)
  if not (isinstance(s_ld, Load) and s_ld.buf.uid == s_buf.uid and f_body.same_expr(s_ld.index, exp_pos)):
    return None
  if not (isinstance(m_ld, Load) and f_body.same_expr(m_ld.index, exp_row)):
    return None
  dpv = _resolve_local(st_dp.value, locals_map)
  if not any(isinstance(x, Load) and x.buf.uid == ds_buf.uid for x in ir.walk_expr(dpv)):
    return None
  return {"p_buf": p_buf, "dp_buf": dp_buf, "m_buf": m_ld.buf, "l_buf": den.buf}


def _match_dual_bwd_contraction(
  s: Stmt,
  a_buf: Var,
  da_buf: Var,
  red_dim: Expr,
  expected_batch,
  elt: ScalarType,
  facts: IndexFacts,
):
  """Match a dual primal+tangent contraction ``IndexMap`` reading ``(a_buf, da_buf)``.

  Handles ``(dV, ddV)``, ``(dP_cot, ddP_cot)``, ``(dK, ddK)``, and ``(dQ, ddQ)`` with
  optional constant scalar scale multiplying ``(a_buf, da_buf)``.
  """
  if not isinstance(s, IndexMap) or len(s.shape) != len(expected_batch) + 2 or s.ordered or s.scope.owned:
    return None
  if not facts.same_shape(s.shape[:-2], expected_batch):
    return None
  body = [t for t in s.body if not (isinstance(t, ReleaseScope) and t.scope is s.scope)]
  stores = [t for t in body if isinstance(t, Store)]
  if len(stores) != 2:
    return None
  st_o, st_do = stores[0], stores[1]
  out_buf, dout_buf = st_o.buf, st_do.buf
  if out_buf.uid == dout_buf.uid or out_buf.type.elt is not elt or dout_buf.type.elt is not elt:
    return None
  b_idx, r_var, c_var = s.index[:-2], s.index[-2], s.index[-1]
  exp_pos = row_major_index((*b_idx, r_var, c_var), s.shape)
  f_body = facts.fork()
  locals_map: dict[int, Expr] = {}
  reds: list[IndexReduce] = []
  for t in body:
    if isinstance(t, Assign):
      locals_map[t.var.uid] = t.value
      f_body.record_stmt(t)
    elif isinstance(t, IndexReduce):
      reds.append(t)
    elif not isinstance(t, Store):
      return None
  if not (f_body.same_expr(st_o.index, exp_pos) and f_body.same_expr(st_do.index, exp_pos)):
    return None
  folds_info: list[tuple[IndexReduce, ir.Fold]] = []
  for red in reds:
    if len(red.shape) != 1 or not f_body.same_expr(red.shape[0], red_dim) or red.where is not None or red.scope.owned:
      return None
    for f in red.folds:
      if f.op != "add" or f.combine or f.carries:
        return None
      folds_info.append((red, f))
  if len(folds_info) != 2:
    return None
  (red1, f1), (red2, f2) = folds_info
  ov = _resolve_local(st_o.value, locals_map)
  dov = _resolve_local(st_do.value, locals_map)
  if not (isinstance(ov, Var) and ov.uid == f1.result.uid and isinstance(dov, Var) and dov.uid == f2.result.uid):
    return None

  loc1 = dict(locals_map)
  for t in red1.body:
    if isinstance(t, Assign):
      loc1[t.var.uid] = t.value
  f1_expr = _resolve_local(f1.value, loc1)
  if not (isinstance(f1_expr, Prim) and f1_expr.op == "mul" and len(f1_expr.args) == 2):
    return None
  loop_uids1 = {v.uid for v in (*s.index, *red1.index)}

  def _unwrap_buf_or_scaled(
    e: Expr, buf_uid: int, lmap: dict[int, Expr], luids: set[int]
  ) -> tuple[Load | None, Expr | None]:
    r = _resolve_local(e, lmap)
    if isinstance(r, Load) and r.buf.uid == buf_uid:
      return r, None
    if isinstance(r, Prim) and r.op == "mul" and len(r.args) == 2:
      u0, u1 = _resolve_local(r.args[0], lmap), _resolve_local(r.args[1], lmap)
      if isinstance(u0, Load) and u0.buf.uid == buf_uid and not _expr_uses_uids(u1, luids):
        return u0, u1
      if isinstance(u1, Load) and u1.buf.uid == buf_uid and not _expr_uses_uids(u0, luids):
        return u1, u0
    return None, None

  a_ld, scale_e = _unwrap_buf_or_scaled(f1_expr.args[0], a_buf.uid, loc1, loop_uids1)
  if a_ld is not None:
    other_raw = _resolve_local(f1_expr.args[1], loc1)
  else:
    a_ld, scale_e = _unwrap_buf_or_scaled(f1_expr.args[1], a_buf.uid, loc1, loop_uids1)
    if a_ld is None:
      return None
    other_raw = _resolve_local(f1_expr.args[0], loc1)

  loc2 = dict(locals_map)
  for t in red2.body:
    if isinstance(t, Assign):
      loc2[t.var.uid] = t.value
  f2_expr = _resolve_local(f2.value, loc2)
  if not any(isinstance(x, Load) and x.buf.uid == da_buf.uid for x in ir.walk_expr(f2_expr)):
    return None
  loop_uids2 = {v.uid for v in (*s.index, *red2.index)}
  d_other_raw: Expr | None = None
  terms = [f2_expr]
  if isinstance(f2_expr, Prim) and f2_expr.op == "add":
    terms = [_resolve_local(f2_expr.args[0], loc2), _resolve_local(f2_expr.args[1], loc2)]
  for tm in terms:
    if isinstance(tm, Prim) and tm.op == "mul" and len(tm.args) == 2:
      ld0, _ = _unwrap_buf_or_scaled(tm.args[0], a_buf.uid, loc2, loop_uids2)
      ld1, _ = _unwrap_buf_or_scaled(tm.args[1], a_buf.uid, loc2, loop_uids2)
      if ld0 is not None:
        d_other_raw = _resolve_local(tm.args[1], loc2)
      elif ld1 is not None:
        d_other_raw = _resolve_local(tm.args[0], loc2)

  k_v = Var("fhk", I)
  cl1 = Cloner({red1.index[0].uid: k_v})
  other_expr = cl1.expr(other_raw)
  a_idx_expr = cl1.expr(a_ld.index)
  cl2 = Cloner({red2.index[0].uid: k_v})
  d_other_expr = cl2.expr(d_other_raw) if d_other_raw is not None else None
  return {
    "out_buf": out_buf,
    "dout_buf": dout_buf,
    "shape": s.shape,
    "b_idx": b_idx,
    "r_var": r_var,
    "c_var": c_var,
    "red_var": k_v,
    "other_expr": other_expr,
    "d_other_expr": d_other_expr,
    "scale_expr": scale_e,
    "a_idx": a_idx_expr,
  }


def _match_dual_ds_cot(
  s: Stmt,
  p_buf: Var,
  dp_buf: Var,
  dp_cot_buf: Var,
  ddp_cot_buf: Var,
  batch_shape,
  m_dim,
  n_dim,
  elt: ScalarType,
  facts: IndexFacts,
):
  """Match dual softmax backward ``dS_cot = P*(dP_cot - D)``, ``ddS_cot = dP*(dP_cot - D) + P*(ddP_cot - dD)``."""
  if not isinstance(s, IndexMap) or len(s.shape) != len(batch_shape) + 2 or s.ordered or s.scope.owned:
    return None
  if not facts.same_shape(s.shape, (*batch_shape, m_dim, n_dim)):
    return None
  body = [t for t in s.body if not (isinstance(t, ReleaseScope) and t.scope is s.scope)]
  stores = [t for t in body if isinstance(t, Store)]
  if len(stores) != 2:
    return None
  st_ds, st_dds = stores[0], stores[1]
  ds_buf, dds_buf = st_ds.buf, st_dds.buf
  if ds_buf.uid == dds_buf.uid or ds_buf.type.elt is not elt or dds_buf.type.elt is not elt:
    return None
  b_idx, i_var, j_var = s.index[:-2], s.index[-2], s.index[-1]
  exp_pos = row_major_index((*b_idx, i_var, j_var), (*batch_shape, m_dim, n_dim))
  exp_row = row_major_index((*b_idx, i_var), (*batch_shape, m_dim))
  f_body = facts.fork()
  locals_map: dict[int, Expr] = {}
  for t in body:
    if isinstance(t, Assign):
      locals_map[t.var.uid] = t.value
      f_body.record_stmt(t)
    elif not isinstance(t, Store):
      return None
  if not (f_body.same_expr(st_ds.index, exp_pos) and f_body.same_expr(st_dds.index, exp_pos)):
    return None
  dsv = _resolve_local(st_ds.value, locals_map)
  if not (isinstance(dsv, Prim) and dsv.op == "mul" and len(dsv.args) == 2):
    return None
  a0, a1 = _resolve_local(dsv.args[0], locals_map), _resolve_local(dsv.args[1], locals_map)
  if isinstance(a0, Load) and a0.buf.uid == p_buf.uid and f_body.same_expr(a0.index, exp_pos):
    diff_e = a1
  elif isinstance(a1, Load) and a1.buf.uid == p_buf.uid and f_body.same_expr(a1.index, exp_pos):
    diff_e = a0
  else:
    return None
  if not (isinstance(diff_e, Prim) and diff_e.op == "sub" and len(diff_e.args) == 2):
    return None
  dp_ld = _resolve_local(diff_e.args[0], locals_map)
  d_ld = _resolve_local(diff_e.args[1], locals_map)
  if not (isinstance(dp_ld, Load) and dp_ld.buf.uid == dp_cot_buf.uid and f_body.same_expr(dp_ld.index, exp_pos)):
    return None
  if not (isinstance(d_ld, Load) and f_body.same_expr(d_ld.index, exp_row)):
    return None
  ddsv = _resolve_local(st_dds.value, locals_map)
  loads_dds = [x for x in ir.walk_expr(ddsv) if isinstance(x, Load)]
  if not (any(x.buf.uid == dp_buf.uid for x in loads_dds) and any(x.buf.uid == ddp_cot_buf.uid for x in loads_dds)):
    return None
  dd_buf: Var | None = None
  known_uids = {p_buf.uid, dp_buf.uid, dp_cot_buf.uid, ddp_cot_buf.uid, d_ld.buf.uid}
  for x in loads_dds:
    if x.buf.uid not in known_uids and f_body.same_expr(x.index, exp_row):
      dd_buf = x.buf
      break
  return {"ds_cot_buf": ds_buf, "dds_cot_buf": dds_buf, "d_buf": d_ld.buf, "dd_buf": dd_buf}


def _try_fuse_flash_hvp(block: list[Stmt], k: int, facts: IndexFacts, binfo: BufferInfo, fn_scope: Scope):
  """Fuse dual FlashAttention HVP backward chain into zero-``O(T^2)`` streaming passes."""
  sc = _match_dual_score_map(block[k], facts)
  if sc is None:
    return None
  s_buf, ds_buf = sc["s_buf"], sc["ds_buf"]
  if s_buf.uid not in binfo.local_allocs or ds_buf.uid not in binfo.local_allocs:
    return None
  if s_buf.uid in binfo.escapes or ds_buf.uid in binfo.escapes:
    return None
  batch_shape, m_dim, n_dim, k_dim, elt = sc["batch_shape"], sc["m_dim"], sc["n_dim"], sc["k_dim"], sc["elt"]
  n = len(block)
  walk_f = facts.fork()
  hoisted: list[Stmt] = []
  chain_stmts: list[Stmt] = [block[k]]
  mid_bufs: set[int] = {s_buf.uid, ds_buf.uid}

  # 1. Match (P_remat, dP_remat) immediately after (S_remat, dS_remat)
  idx = k + 1
  p_info = None
  while idx < n and idx - k <= 16:
    st = block[idx]
    if isinstance(st, (ir.Alloc, ir.Release, Assign, Check, ir.Comment)):
      walk_f.record_stmt(st)
      hoisted.append(st)
      idx += 1
      continue
    if isinstance(st, IndexMap):
      p_info = _match_dual_p_remat(st, s_buf, ds_buf, batch_shape, m_dim, n_dim, elt, walk_f)
      if p_info is not None:
        chain_stmts.append(st)
        idx += 1
        break
    return None
  if p_info is None:
    return None

  p_buf, dp_buf = p_info["p_buf"], p_info["dp_buf"]
  m_buf, l_buf = p_info["m_buf"], p_info["l_buf"]
  mid_bufs.update((p_buf.uid, dp_buf.uid))

  # 2. Scan forward over (dV, ddV), (dP_cot, ddP_cot), (dS_cot, ddS_cot), (dK, ddK), (dQ, ddQ)
  dv_info = None
  dp_cot_info = None
  ds_cot_info = None
  dk_info = None
  dq_info = None
  do_buf: Var | None = None
  ddo_buf: Var | None = None
  d_dim: Expr | None = None
  last_matched_idx = idx - 1
  trailing_hoist: list[Stmt] = []
  dead_extra_bufs: set[int] = set()

  while idx < n and idx - k <= 96:
    st = block[idx]
    if isinstance(st, (ir.Alloc, ir.Release, Assign, Check, ir.Comment)):
      walk_f.record_stmt(st)
      trailing_hoist.append(st)
      idx += 1
      continue
    if not isinstance(st, IndexMap):
      break

    matched = False
    # Try (dV, ddV): reads (p_buf, dp_buf), reduces over m_dim, shape (*batch, n_dim, D)
    if dv_info is None and len(st.shape) == len(batch_shape) + 2 and walk_f.same_expr(st.shape[-2], n_dim):
      cand = _match_dual_bwd_contraction(st, p_buf, dp_buf, m_dim, batch_shape, elt, walk_f)
      if cand is not None:
        exp_p_idx = row_major_index((*cand["b_idx"], cand["red_var"], cand["r_var"]), (*batch_shape, m_dim, n_dim))
        if walk_f.same_expr(cand["a_idx"], exp_p_idx) and isinstance(cand["other_expr"], Load):
          dv_info = cand
          do_buf = cand["other_expr"].buf
          ddo_buf = cand["d_other_expr"].buf if isinstance(cand["d_other_expr"], Load) else None
          d_dim = st.shape[-1]
          matched = True

    # Try (dP_cot, ddP_cot): reads (do_buf, ddo_buf), reduces over d_dim, shape (*batch, m_dim, n_dim)
    if (
      not matched
      and dp_cot_info is None
      and len(st.shape) == len(batch_shape) + 2
      and walk_f.same_shape(st.shape, (*batch_shape, m_dim, n_dim))
    ):
      cand = None
      if do_buf is not None and ddo_buf is not None and d_dim is not None:
        cand = _match_dual_bwd_contraction(st, do_buf, ddo_buf, d_dim, batch_shape, elt, walk_f)
      if cand is not None:
        dp_cot_info = cand
        mid_bufs.update((cand["out_buf"].uid, cand["dout_buf"].uid))
        matched = True

    # Try (dS_cot, ddS_cot): reads (p_buf, dp_buf, dp_cot_buf, ddp_cot_buf)
    if not matched and dp_cot_info is not None and ds_cot_info is None:
      cand_ds = _match_dual_ds_cot(
        st, p_buf, dp_buf, dp_cot_info["out_buf"], dp_cot_info["dout_buf"], batch_shape, m_dim, n_dim, elt, walk_f
      )
      if cand_ds is not None:
        ds_cot_info = cand_ds
        mid_bufs.update((cand_ds["ds_cot_buf"].uid, cand_ds["dds_cot_buf"].uid))
        matched = True

    # Try (dK, ddK) or (dQ, ddQ): reads (ds_cot_buf, dds_cot_buf)
    if not matched and ds_cot_info is not None and len(st.shape) == len(batch_shape) + 2:
      if dk_info is None and walk_f.same_shape(st.shape[-2:], (n_dim, k_dim)):
        cand_k = _match_dual_bwd_contraction(
          st, ds_cot_info["ds_cot_buf"], ds_cot_info["dds_cot_buf"], m_dim, batch_shape, elt, walk_f
        )
        if cand_k is not None:
          exp_k_idx = row_major_index(
            (*cand_k["b_idx"], cand_k["red_var"], cand_k["r_var"]), (*batch_shape, m_dim, n_dim)
          )
          if walk_f.same_expr(cand_k["a_idx"], exp_k_idx):
            dk_info = cand_k
            matched = True
      if not matched and dq_info is None and walk_f.same_shape(st.shape[-2:], (m_dim, k_dim)):
        cand_q = _match_dual_bwd_contraction(
          st, ds_cot_info["ds_cot_buf"], ds_cot_info["dds_cot_buf"], n_dim, batch_shape, elt, walk_f
        )
        if cand_q is not None:
          exp_q_idx = row_major_index(
            (*cand_q["b_idx"], cand_q["r_var"], cand_q["red_var"]), (*batch_shape, m_dim, n_dim)
          )
          if walk_f.same_expr(cand_q["a_idx"], exp_q_idx):
            dq_info = cand_q
            matched = True

    if matched:
      hoisted.extend(trailing_hoist)
      trailing_hoist.clear()
      chain_stmts.append(st)
      last_matched_idx = idx
      idx += 1
      if dv_info is not None and dk_info is not None and dq_info is not None:
        break
      continue

    # Check if this map reads any mid_bufs; if not, hoist it (or drop if dead unused mat_red)
    reads_mid = any(
      isinstance(e, Load) and e.buf.uid in mid_bufs
      for s_ in ir.walk_stmts([st])
      for root_e in ir.stmt_exprs(s_)
      for e in ir.walk_expr(root_e)
    )
    if reads_mid:
      break
    st_stores = [t for t in ir.walk_stmts([st]) if isinstance(t, Store)]
    if st_stores and all(
      binfo.readers.get(ss.buf.uid, 0) == 0 and ss.buf.uid not in binfo.escapes and ss.buf.uid in binfo.local_allocs
      for ss in st_stores
    ):
      for ss in st_stores:
        dead_extra_bufs.add(ss.buf.uid)
      idx += 1
      continue
    trailing_hoist.append(st)
    idx += 1

  if (
    ds_cot_info is None
    or dp_cot_info is None
    or dv_info is None
    or d_dim is None
    or (dk_info is None and dq_info is None)
  ):
    return None

  # Verify EVERY intermediate quadratic buffer in mid_bufs has ZERO external readers and does not escape
  in_chain = _buf_read_counts(chain_stmts, mid_bufs)
  for u in mid_bufs:
    if binfo.readers.get(u, 0) - in_chain.get(u, 0) != 0 or u in binfo.escapes:
      return None

  dead_uids = set(mid_bufs) | dead_extra_bufs
  zero_c = Const(0.0, elt)
  scale_bwd = (dq_info or dk_info)["scale_expr"]
  d_buf, dd_buf = ds_cot_info["d_buf"], ds_cot_info["dd_buf"]

  def _emit_score_pair_at(b_vs, i_e: Expr, j_e: Expr, dst_blk: list[Stmt]) -> tuple[Var, Var]:
    sub = {sc["i_var"].uid: i_e, sc["j_var"].uid: j_e}
    for bv_old, bv_new in zip(sc["batch_idx"], b_vs):
      sub[bv_old.uid] = bv_new
    cl_pre = Cloner(sub)
    for t in sc["pre_assigns"]:
      cl_pre.var(t.var)
      dst_blk.append(cl_pre.stmt(t))
    s_acc = Var("fhs", elt)
    ds_acc = Var("fhds", elt)
    dst_blk.append(Assign(s_acc, zero_c))
    dst_blk.append(Assign(ds_acc, zero_c))
    k_lp = Var("fhk", I)
    cl_k = Cloner({**cl_pre.m, sc["k_var"].uid: k_lp})
    for v in defined(sc["k_stmts"]).values():
      cl_k.var(v)
    k_blk: list[Stmt] = [cl_k.stmt(t) for t in sc["k_stmts"]]
    k_blk.append(Assign(s_acc, ops.prim("add", (s_acc, cl_k.expr(sc["s_term"])), elt)))
    k_blk.append(Assign(ds_acc, ops.prim("add", (ds_acc, cl_k.expr(sc["ds_term"])), elt)))
    dst_blk.append(ForRange(k_lp, ZERO, sc["k_dim"], ONE, k_blk, Scope("loop"), simd=True))
    s_v = Var("fhs_v", elt)
    ds_v = Var("fhds_v", elt)
    if sc["scale"] is not None:
      sc_e = cl_pre.expr(sc["scale"])
      dst_blk.append(Assign(s_v, ops.prim("mul", (s_acc, sc_e), elt)))
      dst_blk.append(Assign(ds_v, ops.prim("mul", (ds_acc, sc_e), elt)))
    else:
      dst_blk.append(Assign(s_v, s_acc))
      dst_blk.append(Assign(ds_v, ds_acc))
    return s_v, ds_v

  def _emit_dp_ddp_at(b_vs, i_e: Expr, j_e: Expr, dst_blk: list[Stmt]) -> tuple[Var, Var]:
    dp_acc = Var("fhdp", elt)
    ddp_acc = Var("fhddp", elt)
    dst_blk.append(Assign(dp_acc, zero_c))
    dst_blk.append(Assign(ddp_acc, zero_c))
    d_lp = Var("fhd", I)
    sub_do = {dv_info["red_var"].uid: i_e, dv_info["c_var"].uid: d_lp}
    for bo, bn in zip(dv_info["b_idx"], b_vs):
      sub_do[bo.uid] = bn
    cl_do = Cloner(sub_do)
    sub_v = {dp_cot_info["r_var"].uid: i_e, dp_cot_info["c_var"].uid: j_e, dp_cot_info["red_var"].uid: d_lp}
    for bo, bn in zip(dp_cot_info["b_idx"], b_vs):
      sub_v[bo.uid] = bn
    cl_v = Cloner(sub_v)
    d_blk: list[Stmt] = []
    do_v = Var("fhdo", elt)
    v_v = Var("fhv", elt)
    d_blk.append(Assign(do_v, cl_do.expr(dv_info["other_expr"])))
    d_blk.append(Assign(v_v, cl_v.expr(dp_cot_info["other_expr"])))
    d_blk.append(Assign(dp_acc, ops.prim("add", (dp_acc, ops.prim("mul", (do_v, v_v), elt)), elt)))
    t_inc: Expr | None = None
    if dv_info["d_other_expr"] is not None:
      ddo_v = Var("fhddo", elt)
      d_blk.append(Assign(ddo_v, cl_do.expr(dv_info["d_other_expr"])))
      t_inc = ops.prim("mul", (ddo_v, v_v), elt)
    if dp_cot_info["d_other_expr"] is not None:
      dv_v = Var("fhdv", elt)
      d_blk.append(Assign(dv_v, cl_v.expr(dp_cot_info["d_other_expr"])))
      term = ops.prim("mul", (do_v, dv_v), elt)
      t_inc = term if t_inc is None else ops.prim("add", (t_inc, term), elt)
    if t_inc is not None:
      d_blk.append(Assign(ddp_acc, ops.prim("add", (ddp_acc, t_inc), elt)))
    dst_blk.append(ForRange(d_lp, ZERO, d_dim, ONE, d_blk, Scope("loop"), simd=True))
    return dp_acc, ddp_acc

  def _emit_ds_dds(
    b_vs, i_e: Expr, j_e: Expr, p_ij: Var, dp_t: Var, d_i: Expr, dd_i: Expr, dst_blk: list[Stmt]
  ) -> tuple[Var, Var]:
    dp_ij, ddp_ij = _emit_dp_ddp_at(b_vs, i_e, j_e, dst_blk)
    diff = Var("fhdiff", elt)
    ddiff = Var("fhddiff", elt)
    dst_blk.append(Assign(diff, ops.prim("sub", (dp_ij, d_i), elt)))
    dst_blk.append(Assign(ddiff, ops.prim("sub", (ddp_ij, dd_i), elt)))
    ds_u = Var("fhdsu", elt)
    dds_u = Var("fhddsu", elt)
    dst_blk.append(Assign(ds_u, ops.prim("mul", (p_ij, diff), elt)))
    dst_blk.append(
      Assign(dds_u, ops.prim("add", (ops.prim("mul", (dp_t, diff), elt), ops.prim("mul", (p_ij, ddiff), elt)), elt))
    )
    if scale_bwd is not None:
      ds_sc = Var("fhdss", elt)
      dds_sc = Var("fhddss", elt)
      dst_blk.append(Assign(ds_sc, ops.prim("mul", (ds_u, scale_bwd), elt)))
      dst_blk.append(Assign(dds_sc, ops.prim("mul", (dds_u, scale_bwd), elt)))
      return ds_sc, dds_sc
    return ds_u, dds_u

  emitted: list[Stmt] = []
  # 1. Allocate O(T) fhvp_dlse buffer and compute dlse[b, i] = sum_j P_{ij} * dS_{ij}
  dlse_count: Expr = m_dim
  for bd in batch_shape:
    dlse_count = imul(bd, dlse_count)
  dlse_buf = Var("fhvp_dlse", BufType(elt))
  fn_scope.owned.append(dlse_buf)
  emitted.append(ir.Alloc(dlse_buf, dlse_count, False, block[k].loc))

  i1 = Var("fhi1", I)
  b1 = tuple(Var(f"fhb1_{bi}", I) for bi in range(len(batch_shape)))
  row_i1 = row_major_index((*b1, i1), (*batch_shape, m_dim))
  m_i1 = Var("fhmi1", elt)
  l_i1 = Var("fhli1", elt)
  dlse_acc = Var("fhdlse", elt)
  dlse_body: list[Stmt] = [
    Assign(m_i1, Load(m_buf, row_i1)),
    Assign(l_i1, Load(l_buf, row_i1)),
    Assign(dlse_acc, zero_c),
  ]
  j1 = Var("fhj1", I)
  j1_blk: list[Stmt] = []
  s1, ds1 = _emit_score_pair_at(b1, i1, j1, j1_blk)
  p1 = Var("fhp1", elt)
  j1_blk.append(Assign(p1, ops.prim("div", (ops.prim("exp", (ops.prim("sub", (s1, m_i1), elt),), elt), l_i1), elt)))
  j1_blk.append(Assign(dlse_acc, ops.prim("add", (dlse_acc, ops.prim("mul", (p1, ds1), elt)), elt)))
  dlse_body.append(ForRange(j1, ZERO, n_dim, ONE, j1_blk, Scope("loop")))
  dlse_body.append(Store(dlse_buf, row_i1, dlse_acc))
  dlse_scope = Scope("loop")
  dlse_body.append(ReleaseScope(dlse_scope))
  emitted.append(IndexMap((*batch_shape, m_dim), (*b1, i1), dlse_body, dlse_scope, False, True, block[k].loc))

  # 2. Race-free parallel (dQ, ddQ) over (*batch, M)
  if dq_info is not None:
    iq = Var("fhiq", I)
    bq = tuple(Var(f"fhbq_{bi}", I) for bi in range(len(batch_shape)))
    row_iq = row_major_index((*bq, iq), (*batch_shape, m_dim))
    q_base = imul(row_iq, k_dim)
    dq_buf, ddq_buf = dq_info["out_buf"], dq_info["dout_buf"]
    mq_i = Var("fhmq", elt)
    lq_i = Var("fhlq", elt)
    dlseq_i = Var("fhdlseq", elt)
    dq_d_i = Var("fhdq", elt)
    dq_dd_i = Var("fhddq_d", elt)
    dq_body: list[Stmt] = [
      Assign(mq_i, Load(m_buf, row_iq)),
      Assign(lq_i, Load(l_buf, row_iq)),
      Assign(dlseq_i, Load(dlse_buf, row_iq)),
      Assign(dq_d_i, Load(d_buf, row_iq)),
      Assign(dq_dd_i, Load(dd_buf, row_iq) if dd_buf is not None else zero_c),
    ]
    k0 = Var("fhkq0", I)
    dq_body.append(
      ForRange(
        k0,
        ZERO,
        k_dim,
        ONE,
        [Store(dq_buf, iadd(q_base, k0), zero_c), Store(ddq_buf, iadd(q_base, k0), zero_c)],
        Scope("loop"),
        simd=True,
      )
    )
    jq = Var("fhjq", I)
    jq_blk: list[Stmt] = []
    sq, dsq = _emit_score_pair_at(bq, iq, jq, jq_blk)
    pq = Var("fhpq", elt)
    dpq = Var("fhdpq", elt)
    jq_blk.append(Assign(pq, ops.prim("div", (ops.prim("exp", (ops.prim("sub", (sq, mq_i), elt),), elt), lq_i), elt)))
    jq_blk.append(Assign(dpq, ops.prim("mul", (pq, ops.prim("sub", (dsq, dlseq_i), elt)), elt)))
    ds_q, dds_q = _emit_ds_dds(bq, iq, jq, pq, dpq, dq_d_i, dq_dd_i, jq_blk)
    kq = Var("fhkq", I)
    sub_kq = {dq_info["r_var"].uid: iq, dq_info["c_var"].uid: kq, dq_info["red_var"].uid: jq}
    for bo, bn in zip(dq_info["b_idx"], bq):
      sub_kq[bo.uid] = bn
    cl_kq = Cloner(sub_kq)
    kq_blk: list[Stmt] = []
    kv_e = Var("fhkv", elt)
    kq_blk.append(Assign(kv_e, cl_kq.expr(dq_info["other_expr"])))
    qpos = iadd(q_base, kq)
    kq_blk.append(Store(dq_buf, qpos, ops.prim("add", (Load(dq_buf, qpos), ops.prim("mul", (ds_q, kv_e), elt)), elt)))
    ddq_inc: Expr = ops.prim("mul", (dds_q, kv_e), elt)
    if dq_info["d_other_expr"] is not None:
      dkv_e = Var("fhdkv", elt)
      kq_blk.append(Assign(dkv_e, cl_kq.expr(dq_info["d_other_expr"])))
      ddq_inc = ops.prim("add", (ddq_inc, ops.prim("mul", (ds_q, dkv_e), elt)), elt)
    kq_blk.append(Store(ddq_buf, qpos, ops.prim("add", (Load(ddq_buf, qpos), ddq_inc), elt)))
    jq_blk.append(ForRange(kq, ZERO, k_dim, ONE, kq_blk, Scope("loop"), simd=True))
    dq_body.append(ForRange(jq, ZERO, n_dim, ONE, jq_blk, Scope("loop")))
    dq_scope = Scope("loop")
    dq_body.append(ReleaseScope(dq_scope))
    emitted.append(IndexMap((*batch_shape, m_dim), (*bq, iq), dq_body, dq_scope, False, True, block[k].loc))

  # 3. Race-free parallel (dK, ddK) and (dV, ddV) over (*batch, N)
  jk = Var("fhjk", I)
  bk = tuple(Var(f"fhbk_{bi}", I) for bi in range(len(batch_shape)))
  row_jk = row_major_index((*bk, jk), (*batch_shape, n_dim))
  v_base = imul(row_jk, d_dim)
  k_base = imul(row_jk, k_dim)
  dv_buf, ddv_buf = dv_info["out_buf"], dv_info["dout_buf"]
  dkv_body: list[Stmt] = []
  d0 = Var("fhd0", I)
  dkv_body.append(
    ForRange(
      d0,
      ZERO,
      d_dim,
      ONE,
      [Store(dv_buf, iadd(v_base, d0), zero_c), Store(ddv_buf, iadd(v_base, d0), zero_c)],
      Scope("loop"),
      simd=True,
    )
  )
  if dk_info is not None:
    dk_buf, ddk_buf = dk_info["out_buf"], dk_info["dout_buf"]
    kk0 = Var("fhkk0", I)
    dkv_body.append(
      ForRange(
        kk0,
        ZERO,
        k_dim,
        ONE,
        [Store(dk_buf, iadd(k_base, kk0), zero_c), Store(ddk_buf, iadd(k_base, kk0), zero_c)],
        Scope("loop"),
        simd=True,
      )
    )
  ik = Var("fhik", I)
  row_ik = row_major_index((*bk, ik), (*batch_shape, m_dim))
  ik_blk: list[Stmt] = []
  mk_i = Var("fhmk", elt)
  lk_i = Var("fhlk", elt)
  dlsek_i = Var("fhdlsek", elt)
  ik_blk.append(Assign(mk_i, Load(m_buf, row_ik)))
  ik_blk.append(Assign(lk_i, Load(l_buf, row_ik)))
  ik_blk.append(Assign(dlsek_i, Load(dlse_buf, row_ik)))
  sk, dsk = _emit_score_pair_at(bk, ik, jk, ik_blk)
  pk = Var("fhpk", elt)
  dpk = Var("fhdpk", elt)
  ik_blk.append(Assign(pk, ops.prim("div", (ops.prim("exp", (ops.prim("sub", (sk, mk_i), elt),), elt), lk_i), elt)))
  ik_blk.append(Assign(dpk, ops.prim("mul", (pk, ops.prim("sub", (dsk, dlsek_i), elt)), elt)))

  # Accumulate dV, ddV
  dv_d = Var("fhdvd", I)
  sub_dv = {dv_info["red_var"].uid: ik, dv_info["r_var"].uid: jk, dv_info["c_var"].uid: dv_d}
  for bo, bn in zip(dv_info["b_idx"], bk):
    sub_dv[bo.uid] = bn
  cl_dv = Cloner(sub_dv)
  dv_blk: list[Stmt] = []
  dov_e = Var("fhdove", elt)
  dv_blk.append(Assign(dov_e, cl_dv.expr(dv_info["other_expr"])))
  vpos = iadd(v_base, dv_d)
  dv_blk.append(Store(dv_buf, vpos, ops.prim("add", (Load(dv_buf, vpos), ops.prim("mul", (pk, dov_e), elt)), elt)))
  ddv_inc: Expr = ops.prim("mul", (dpk, dov_e), elt)
  if dv_info["d_other_expr"] is not None:
    ddov_e = Var("fhddove", elt)
    dv_blk.append(Assign(ddov_e, cl_dv.expr(dv_info["d_other_expr"])))
    ddv_inc = ops.prim("add", (ddv_inc, ops.prim("mul", (pk, ddov_e), elt)), elt)
  dv_blk.append(Store(ddv_buf, vpos, ops.prim("add", (Load(ddv_buf, vpos), ddv_inc), elt)))
  ik_blk.append(ForRange(dv_d, ZERO, d_dim, ONE, dv_blk, Scope("loop"), simd=True))

  # Accumulate dK, ddK
  if dk_info is not None:
    dk_d_i = Var("fhdk_d", elt)
    dk_dd_i = Var("fhddk_d", elt)
    ik_blk.append(Assign(dk_d_i, Load(d_buf, row_ik)))
    ik_blk.append(Assign(dk_dd_i, Load(dd_buf, row_ik) if dd_buf is not None else zero_c))
    ds_k, dds_k = _emit_ds_dds(bk, ik, jk, pk, dpk, dk_d_i, dk_dd_i, ik_blk)
    kk = Var("fhkk", I)
    sub_kk = {dk_info["red_var"].uid: ik, dk_info["r_var"].uid: jk, dk_info["c_var"].uid: kk}
    for bo, bn in zip(dk_info["b_idx"], bk):
      sub_kk[bo.uid] = bn
    cl_kk = Cloner(sub_kk)
    kk_blk: list[Stmt] = []
    qv_e = Var("fhqv", elt)
    kk_blk.append(Assign(qv_e, cl_kk.expr(dk_info["other_expr"])))
    kpos = iadd(k_base, kk)
    kk_blk.append(Store(dk_buf, kpos, ops.prim("add", (Load(dk_buf, kpos), ops.prim("mul", (ds_k, qv_e), elt)), elt)))
    ddk_inc: Expr = ops.prim("mul", (dds_k, qv_e), elt)
    if dk_info["d_other_expr"] is not None:
      dqv_e = Var("fhdqv", elt)
      kk_blk.append(Assign(dqv_e, cl_kk.expr(dk_info["d_other_expr"])))
      ddk_inc = ops.prim("add", (ddk_inc, ops.prim("mul", (ds_k, dqv_e), elt)), elt)
    kk_blk.append(Store(ddk_buf, kpos, ops.prim("add", (Load(ddk_buf, kpos), ddk_inc), elt)))
    ik_blk.append(ForRange(kk, ZERO, k_dim, ONE, kk_blk, Scope("loop"), simd=True))

  dkv_body.append(ForRange(ik, ZERO, m_dim, ONE, ik_blk, Scope("loop")))
  dkv_scope = Scope("loop")
  dkv_body.append(ReleaseScope(dkv_scope))
  emitted.append(IndexMap((*batch_shape, n_dim), (*bk, jk), dkv_body, dkv_scope, False, True, block[k].loc))

  clean_hoisted = [h for h in hoisted if not (isinstance(h, (ir.Alloc, ir.Release)) and h.var.uid in dead_uids)]
  return clean_hoisted, emitted, dead_uids, last_matched_idx, walk_f


class _InPlaceExprRewriter(Cloner):
  """Rewrite matching subexpressions inside a statement block while preserving
  all local variable identities and scopes."""

  def __init__(self, stmts: list[Stmt], rewrite_fn):
    super().__init__({v.uid: v for v in defined(stmts).values()})
    self._rewrite_fn = rewrite_fn

  def scope(self, sc: Scope) -> Scope:
    return sc

  def expr(self, e: Expr) -> Expr:
    hit = self._rewrite_fn(e)
    if hit is not None:
      return hit
    if isinstance(e, Var):
      return self.m.get(e.uid, e)
    if isinstance(e, (Const, ir.Null)):
      return e
    if isinstance(e, Prim):
      args = tuple(self.expr(a) for a in e.args)
      return e if all(x is y for x, y in zip(args, e.args)) else Prim(e.op, args, e.type)
    if isinstance(e, ir.Cast):
      arg = self.expr(e.arg)
      return e if arg is e.arg else ir.Cast(arg, e.type)
    if isinstance(e, Load):
      buf, idx = self.expr(e.buf), self.expr(e.index)
      return e if buf is e.buf and idx is e.index else Load(buf, idx)  # type: ignore[arg-type]
    if isinstance(e, ir.RtCall):
      args = tuple(self.expr(a) for a in e.args)
      return e if all(x is y for x, y in zip(args, e.args)) else ir.RtCall(e.name, args, e.type, e.pure)
    return e


def _stmts_use_uids(stmts: list[Stmt], uids: set[int]) -> bool:
  for s in ir.walk_stmts(stmts):
    for e in ir.stmt_exprs(s):
      if _expr_uses_uids(e, uids):
        return True
  return False


def _stmts_have_check_or_effect(stmts: list[Stmt]) -> bool:
  for s in ir.walk_stmts(stmts):
    if isinstance(s, (Check, Store, ir.IndexScatter)):
      return True
    for e in ir.stmt_exprs(s):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.RtCall) and not x.pure:
          return True
  return False


def _collect_pure_local_deps(
  body: list[Stmt],
  limit_idx: int,
  root_stmts: list[Stmt],
  allowed_extra_uids: set[int],
) -> list[int] | None:
  """Return sorted indices of pure ``Assign`` statements in ``body[:limit_idx]``
  transitively required by ``root_stmts``, or ``None`` if any dependency comes
  from a non-pure or non-``Assign`` statement in ``body[:limit_idx]``."""
  def_idx: dict[int, int] = {}
  for i in range(limit_idx):
    for v in ir.stmt_defs(body[i]):
      def_idx[v.uid] = i
  needed_indices: set[int] = set()
  work: list[Stmt] = list(root_stmts)
  seen_stmts: set[int] = set()
  while work:
    cur = work.pop()
    if id(cur) in seen_stmts:
      continue
    seen_stmts.add(id(cur))
    local_inner = set(defined([cur]))
    for sub in ir.walk_stmts([cur]):
      for e in ir.stmt_exprs(sub):
        for x in ir.walk_expr(e):
          if isinstance(x, Var) and x.uid in def_idx and x.uid not in local_inner and x.uid not in allowed_extra_uids:
            di = def_idx[x.uid]
            dst = body[di]
            if not (isinstance(dst, Assign) and not isinstance(dst.var.type, BufType) and is_pure_expr(dst.value)):
              return None
            if di not in needed_indices:
              needed_indices.add(di)
              work.append(dst)
  return sorted(needed_indices)


def _try_split_lse_from_consumer(
  consumer: IndexMap,
  score_buf: Var,
  m_buf: Var | None,
  m_map: IndexMap | None,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  elt: ScalarType,
  facts: IndexFacts,
  binfo: BufferInfo,
  owner: Scope,
  *,
  fast_math: bool = False,
) -> tuple[ir.Alloc, IndexMap, IndexMap] | None:
  """Fission a ``sum([w *] exp(S - m))`` (or ``max(S) + sum([w *] exp(S - m))``)
  reduction out of a mixed consumer ``IndexMap(*batch, M)`` that also performs
  independent reductions or post-processing (e.g. ``lse - correct`` in CCE
  forward, or ``lse + reg``) so monoidal tiling can eliminate the 2D score matrix."""
  if consumer.ordered or consumer.scope.owned:
    return None
  row_shape = (*batch_shape, m_dim)
  if facts.same_shape(consumer.shape, row_shape):
    row_idx = consumer.index
  elif (
    len(consumer.shape) == len(row_shape) + 1
    and facts.same_shape(consumer.shape[:-1], row_shape)
    and isinstance(consumer.shape[-1], Const)
    and consumer.shape[-1].value == 1
  ):
    row_idx = consumer.index[:-1]
  else:
    return None

  body = [t for t in consumer.body if not (isinstance(t, ReleaseScope) and t.scope is consumer.scope)]
  reds = [i for i, t in enumerate(body) if isinstance(t, IndexReduce)]
  if not reds:
    return None

  f_body = facts.fork()
  vals: dict[int, Expr] = {}
  for t in body:
    f_body.record_stmt(t)
    if isinstance(t, Assign):
      vals[t.var.uid] = t.value
  row_flat = row_major_index(row_idx, row_shape)
  _, consumer_writes = buffer_accesses(body)

  def _is_weighted_exp_sub(fv: Expr, expected_s_idx: Expr, m_matcher) -> bool:
    def _is_exp_sub(ex: Expr) -> bool:
      if not (isinstance(ex, Prim) and ex.op == "exp" and len(ex.args) == 1):
        return False
      sub_e = ex.args[0]
      if not (isinstance(sub_e, Prim) and sub_e.op == "sub" and len(sub_e.args) == 2):
        return False
      ld, rhs = sub_e.args
      return (
        isinstance(ld, Load) and ld.buf is score_buf and f_body.same_expr(ld.index, expected_s_idx) and m_matcher(rhs)
      )

    if _is_exp_sub(fv):
      return True
    if isinstance(fv, Prim) and fv.op == "mul" and len(fv.args) == 2:
      a, b = fv.args
      if (
        _is_exp_sub(a)
        and is_pure_expr(b)
        and not _expr_uses_uids(b, {score_buf.uid})
        and _is_weight_overflow_safe(b, fast_math)
      ):
        return True
      if (
        _is_exp_sub(b)
        and is_pure_expr(a)
        and not _expr_uses_uids(a, {score_buf.uid})
        and _is_weight_overflow_safe(a, fast_math)
      ):
        return True
    return False

  # --- Form A: External m_buf + r_sum inside mixed consumer ---
  if m_buf is not None and m_map is not None:
    if len(reds) == 1 and (
      _match_cce_out_map(consumer, score_buf, m_buf, batch_shape, m_dim, n_dim, elt, facts, fused_sub_m=True)
      is not None
      or _match_row_weighted_sum_exp_map(
        consumer, score_buf, m_buf, batch_shape, m_dim, n_dim, facts, fused_sub_m=True, fast_math=fast_math
      )
      is not None
    ):
      return None

    m_reads_map = _buf_read_counts([m_map], {score_buf.uid})[score_buf.uid]
    for r_idx in reds:
      r_sum = body[r_idx]
      assert isinstance(r_sum, IndexReduce)
      if (
        len(r_sum.shape) != 1
        or not facts.same_expr(r_sum.shape[0], n_dim)
        or r_sum.where is not None
        or r_sum.pre
        or r_sum.scope.owned
        or len(r_sum.folds) != 1
        or _stmts_have_check_or_effect(r_sum.body)
      ):
        continue
      fld = r_sum.folds[0]
      if (
        fld.op != "add"
        or fld.combine
        or fld.carries
        or not (isinstance(fld.init, Const) and float(fld.init.value) == 0.0)
      ):
        continue
      r_vals = dict(vals)
      for t in r_sum.body:
        f_body.record_stmt(t)
        if isinstance(t, Assign):
          r_vals[t.var.uid] = t.value
      expected_r = row_major_index((*row_idx, r_sum.index[0]), (*row_shape, n_dim))
      fv = _resolve_local(fld.value, r_vals)

      def _is_m_load(ex: Expr) -> bool:
        return isinstance(ex, Load) and ex.buf is m_buf and f_body.same_expr(ex.index, row_flat)

      if not _is_weighted_exp_sub(fv, expected_r, _is_m_load):
        continue
      r_score_reads = _buf_read_counts([r_sum], {score_buf.uid})[score_buf.uid]
      rem_body = [t for i, t in enumerate(body) if i != r_idx]
      if _buf_read_counts(rem_body, {score_buf.uid})[score_buf.uid] != 0:
        continue
      if binfo.readers.get(score_buf.uid, 0) != m_reads_map + r_score_reads:
        continue
      dep_idxs = _collect_pure_local_deps(body, r_idx, [r_sum], set())
      if dep_idxs is None:
        continue
      extracted = [body[i] for i in dep_idxs] + [r_sum]
      ext_reads, _ = buffer_accesses(extracted)
      if binfo.may_alias(ext_reads, consumer_writes):
        continue

      # Try emitting lse_split = m_buf[row] + log(r_sum) so m_buf also becomes dead!
      r_res = fld.result
      res_elt = r_res.type
      lse_buf = Var("lse_split", BufType(res_elt))

      def _rew_lse_a(e: Expr) -> Expr | None:
        if isinstance(e, Prim) and e.op == "add" and len(e.args) == 2:
          ea, eb = e.args
          if (_is_m_load(ea) and isinstance(eb, Prim) and eb.op == "log" and eb.args == (r_res,)) or (
            _is_m_load(eb) and isinstance(ea, Prim) and ea.op == "log" and ea.args == (r_res,)
          ):
            return Load(lse_buf, row_flat)
        return None

      rw_lse = _InPlaceExprRewriter(rem_body, _rew_lse_a)
      rem_lse = [rw_lse.stmt(t) for t in rem_body]
      use_lse = not _stmts_use_uids(rem_lse, {r_res.uid}) and _buf_read_counts(rem_lse, {m_buf.uid})[m_buf.uid] == 0

      split_scope = Scope("loop")
      new_row_idx = tuple(Var(v.name.rsplit("_", 1)[0], v.type) for v in row_idx)
      sub_map: dict[int, Expr] = {a.uid: b for a, b in zip(row_idx, new_row_idx)}
      if len(consumer.index) == len(row_idx) + 1:
        sub_map[consumer.index[-1].uid] = ZERO
      cl = Cloner(sub_map, home=split_scope)
      cloned_ext = cl.block(extracted)
      cloned_res = cl.expr(r_res)
      new_row_flat = row_major_index(new_row_idx, row_shape)

      if use_lse:
        out_buf = lse_buf
        store_val: Expr = Prim("add", (Load(m_buf, new_row_flat), Prim("log", (cloned_res,), res_elt)), res_elt)
        final_rem = rem_lse
      else:
        out_buf = Var("sum_split", BufType(res_elt))
        store_val = cloned_res
        rw_sum = _InPlaceExprRewriter(rem_body, lambda e: Load(out_buf, row_flat) if e is r_res else None)
        final_rem = [rw_sum.stmt(t) for t in rem_body]

      owner.owned.append(out_buf)
      alloc_st = ir.Alloc(out_buf, iprod(row_shape), zero=False)
      split_map = IndexMap(
        row_shape,
        new_row_idx,
        [*cloned_ext, Store(out_buf, new_row_flat, store_val), ReleaseScope(split_scope)],
        split_scope,
        False,
        consumer.parallel,
        consumer.loc,
      )
      new_consumer = replace(consumer, body=[*final_rem, ReleaseScope(consumer.scope)])
      return alloc_st, split_map, new_consumer
    return None

  # --- Form B/C: Already-fused single-pass online_lse or 2-pass (r_max, r_sum) inside mixed consumer ---
  if _match_single_map_lse(consumer, score_buf, batch_shape, m_dim, n_dim, facts, fast_math=fast_math) is not None:
    return None

  # Form C: Single 1-pass online_lse IndexReduce inside mixed consumer (e.g. lse + reg after fuse_two_pass_monoid)
  from ..ssa.autodiff import _is_online_lse_fold

  for r_idx in reds:
    r_lse = body[r_idx]
    assert isinstance(r_lse, IndexReduce)
    if (
      len(r_lse.shape) != 1
      or not facts.same_expr(r_lse.shape[0], n_dim)
      or r_lse.where is not None
      or r_lse.pre
      or r_lse.scope.owned
      or len(r_lse.folds) != 1
      or _stmts_have_check_or_effect(r_lse.body)
    ):
      continue
    fl = r_lse.folds[0]
    if not _is_online_lse_fold(fl):
      continue
    if fl.empty is not None and any(isinstance(x, Check) for x in ir.walk_stmts(body[:r_idx])):
      continue
    carry = fl.carries[0]
    rl_vals = dict(vals)
    for t in r_lse.body:
      f_body.record_stmt(t)
      if isinstance(t, Assign):
        rl_vals[t.var.uid] = t.value
    exp_rl = row_major_index((*row_idx, r_lse.index[0]), (*row_shape, n_dim))
    vl = _resolve_local(fl.value, rl_vals)
    if not (isinstance(vl, Load) and vl.buf is score_buf and f_body.same_expr(vl.index, exp_rl)):
      continue
    w_raw = _resolve_local(carry.value, rl_vals)
    if not (
      (isinstance(w_raw, Const) and float(w_raw.value) == 1.0)
      or (
        is_pure_expr(w_raw)
        and not _expr_uses_uids(w_raw, {score_buf.uid})
        and _is_weight_overflow_safe(w_raw, fast_math)
      )
    ):
      continue
    m_res = fl.result
    s_raw = carry.result
    m_aliases: set[int] = {m_res.uid}
    s_aliases: set[int] = {s_raw.uid}
    aux_idxs: set[int] = set()
    s_fix_idxs: list[int] = []
    s_final = s_raw
    for i in range(r_idx + 1, len(body)):
      st_i = body[i]
      if isinstance(st_i, Assign):
        if isinstance(st_i.value, Var) and st_i.value.uid in m_aliases:
          m_aliases.add(st_i.var.uid)
          aux_idxs.add(i)
        elif (isinstance(st_i.value, Var) and st_i.value.uid in s_aliases) or _is_lse_nan_fix_assign(
          st_i, m_aliases, s_aliases
        ):
          s_aliases.add(st_i.var.uid)
          aux_idxs.add(i)
          s_fix_idxs.append(i)
          s_final = st_i.var
    lse_reads = _buf_read_counts([r_lse], {score_buf.uid})[score_buf.uid]
    rem_idxs = [i for i in range(len(body)) if i != r_idx and i not in aux_idxs]
    rem_body = [body[i] for i in rem_idxs]
    if _buf_read_counts(rem_body, {score_buf.uid})[score_buf.uid] != 0:
      continue
    if binfo.readers.get(score_buf.uid, 0) != lse_reads:
      continue
    deps_l = _collect_pure_local_deps(body, r_idx, [r_lse], set())
    if deps_l is None:
      continue
    ext_indices = sorted(set(deps_l) | {r_idx} | set(s_fix_idxs))
    extracted = [body[i] for i in ext_indices]
    ext_reads, _ = buffer_accesses(extracted)
    if binfo.may_alias(ext_reads, consumer_writes):
      continue

    res_elt = s_final.type
    lse_buf = Var("lse_split", BufType(res_elt))

    def _rew_lse_c(e: Expr) -> Expr | None:
      if isinstance(e, Prim) and e.op == "add" and len(e.args) == 2:
        ea, eb = e.args
        if (
          isinstance(ea, Var)
          and ea.uid in m_aliases
          and isinstance(eb, Prim)
          and eb.op == "log"
          and len(eb.args) == 1
          and isinstance(eb.args[0], Var)
          and eb.args[0].uid in s_aliases
        ) or (
          isinstance(eb, Var)
          and eb.uid in m_aliases
          and isinstance(ea, Prim)
          and ea.op == "log"
          and len(ea.args) == 1
          and isinstance(ea.args[0], Var)
          and ea.args[0].uid in s_aliases
        ):
          return Load(lse_buf, row_flat)
      return None

    rw_lse_c = _InPlaceExprRewriter(rem_body, _rew_lse_c)
    rem_lse_c = [rw_lse_c.stmt(t) for t in rem_body]
    if _stmts_use_uids(rem_lse_c, m_aliases | s_aliases):
      continue

    split_scope = Scope("loop")
    new_row_idx = tuple(Var(v.name.rsplit("_", 1)[0], v.type) for v in row_idx)
    sub_map: dict[int, Expr] = {a.uid: b for a, b in zip(row_idx, new_row_idx)}
    if len(consumer.index) == len(row_idx) + 1:
      sub_map[consumer.index[-1].uid] = ZERO
    cl = Cloner(sub_map, home=split_scope)
    cloned_ext = cl.block(extracted)
    cloned_m = cl.expr(m_res)
    cloned_s = cl.expr(s_final)
    new_row_flat = row_major_index(new_row_idx, row_shape)

    owner.owned.append(lse_buf)
    alloc_st = ir.Alloc(lse_buf, iprod(row_shape), zero=False)
    split_map = IndexMap(
      row_shape,
      new_row_idx,
      [
        *cloned_ext,
        Store(lse_buf, new_row_flat, Prim("add", (cloned_m, Prim("log", (cloned_s,), res_elt)), res_elt)),
        ReleaseScope(split_scope),
      ],
      split_scope,
      False,
      consumer.parallel,
      consumer.loc,
    )
    new_consumer = replace(consumer, body=[*rem_lse_c, ReleaseScope(consumer.scope)])
    return alloc_st, split_map, new_consumer

  if len(reds) < 2:
    return None

  for pos1_i, r1_idx in enumerate(reds):
    r_max = body[r1_idx]
    assert isinstance(r_max, IndexReduce)
    if (
      len(r_max.shape) != 1
      or not facts.same_expr(r_max.shape[0], n_dim)
      or r_max.where is not None
      or r_max.pre
      or r_max.scope.owned
      or len(r_max.folds) != 1
      or _stmts_have_check_or_effect(r_max.body)
    ):
      continue
    f1 = r_max.folds[0]
    if f1.op != "max" or f1.init is not None or f1.combine or f1.carries:
      continue
    if f1.empty is not None and any(isinstance(x, Check) for x in ir.walk_stmts(body[:r1_idx])):
      continue
    r1_vals = dict(vals)
    for t in r_max.body:
      f_body.record_stmt(t)
      if isinstance(t, Assign):
        r1_vals[t.var.uid] = t.value
    exp_r1 = row_major_index((*row_idx, r_max.index[0]), (*row_shape, n_dim))
    v1 = _resolve_local(f1.value, r1_vals)
    if not (isinstance(v1, Load) and v1.buf is score_buf and f_body.same_expr(v1.index, exp_r1)):
      continue

    m_res = f1.result
    m_aliases: set[int] = {m_res.uid}
    m_alias_idxs: set[int] = set()
    for i in range(r1_idx + 1, len(body)):
      st_i = body[i]
      if isinstance(st_i, Assign) and isinstance(st_i.value, Var) and st_i.value.uid in m_aliases:
        m_aliases.add(st_i.var.uid)
        m_alias_idxs.add(i)

    for r2_idx in reds[pos1_i + 1 :]:
      r_sum = body[r2_idx]
      assert isinstance(r_sum, IndexReduce)
      if (
        len(r_sum.shape) != 1
        or not facts.same_expr(r_sum.shape[0], n_dim)
        or r_sum.where is not None
        or r_sum.pre
        or r_sum.scope.owned
        or len(r_sum.folds) != 1
        or _stmts_have_check_or_effect(r_sum.body)
      ):
        continue
      f2 = r_sum.folds[0]
      if f2.op != "add" or f2.combine or f2.carries or not (isinstance(f2.init, Const) and float(f2.init.value) == 0.0):
        continue
      r2_vals = dict(r1_vals)
      for t in r_sum.body:
        f_body.record_stmt(t)
        if isinstance(t, Assign):
          r2_vals[t.var.uid] = t.value
      exp_r2 = row_major_index((*row_idx, r_sum.index[0]), (*row_shape, n_dim))
      v2 = _resolve_local(f2.value, r2_vals)
      if not _is_weighted_exp_sub(v2, exp_r2, lambda ex: ex is m_res):
        continue
      pair_reads = _buf_read_counts([r_max, r_sum], {score_buf.uid})[score_buf.uid]
      rem_idxs = [i for i in range(len(body)) if i not in (r1_idx, r2_idx) and i not in m_alias_idxs]
      rem_body = [body[i] for i in rem_idxs]
      if _buf_read_counts(rem_body, {score_buf.uid})[score_buf.uid] != 0:
        continue
      if binfo.readers.get(score_buf.uid, 0) != pair_reads:
        continue
      deps1 = _collect_pure_local_deps(body, r1_idx, [r_max], set())
      deps2 = _collect_pure_local_deps(body, r2_idx, [r_sum], m_aliases)
      if deps1 is None or deps2 is None:
        continue
      ext_indices = sorted(set(deps1) | set(deps2) | {r1_idx, r2_idx} | {i for i in m_alias_idxs if i < r2_idx})
      extracted = [body[i] for i in ext_indices]
      ext_reads, _ = buffer_accesses(extracted)
      if binfo.may_alias(ext_reads, consumer_writes):
        continue

      s_res = f2.result
      res_elt = s_res.type
      lse_buf = Var("lse_split", BufType(res_elt))

      def _rew_lse_b(e: Expr) -> Expr | None:
        if isinstance(e, Prim) and e.op == "add" and len(e.args) == 2:
          ea, eb = e.args
          if (
            isinstance(ea, Var)
            and ea.uid in m_aliases
            and isinstance(eb, Prim)
            and eb.op == "log"
            and eb.args == (s_res,)
          ) or (
            isinstance(eb, Var)
            and eb.uid in m_aliases
            and isinstance(ea, Prim)
            and ea.op == "log"
            and ea.args == (s_res,)
          ):
            return Load(lse_buf, row_flat)
        return None

      rw_lse = _InPlaceExprRewriter(rem_body, _rew_lse_b)
      rem_lse = [rw_lse.stmt(t) for t in rem_body]
      if _stmts_use_uids(rem_lse, m_aliases | {s_res.uid}):
        continue

      split_scope = Scope("loop")
      new_row_idx = tuple(Var(v.name.rsplit("_", 1)[0], v.type) for v in row_idx)
      sub_map = {a.uid: b for a, b in zip(row_idx, new_row_idx)}
      if len(consumer.index) == len(row_idx) + 1:
        sub_map[consumer.index[-1].uid] = ZERO
      cl = Cloner(sub_map, home=split_scope)
      cloned_ext = cl.block(extracted)
      cloned_m = cl.expr(m_res)
      cloned_s = cl.expr(s_res)
      new_row_flat = row_major_index(new_row_idx, row_shape)

      owner.owned.append(lse_buf)
      alloc_st = ir.Alloc(lse_buf, iprod(row_shape), zero=False)
      split_map = IndexMap(
        row_shape,
        new_row_idx,
        [
          *cloned_ext,
          Store(lse_buf, new_row_flat, Prim("add", (cloned_m, Prim("log", (cloned_s,), res_elt)), res_elt)),
          ReleaseScope(split_scope),
        ],
        split_scope,
        False,
        consumer.parallel,
        consumer.loc,
      )
      new_consumer = replace(consumer, body=[*rem_lse, ReleaseScope(consumer.scope)])
      return alloc_st, split_map, new_consumer
  return None


def _split_mixed_lse_consumers(
  block: list[Stmt],
  facts: IndexFacts,
  binfo: BufferInfo,
  owner: Scope,
  *,
  fast_math: bool = False,
) -> tuple[list[Stmt], bool]:
  """Pre-pass before monoidal tiling that fissions LSE reductions out of mixed
  consumer maps (such as CCE ``lse - correct``) reading a local 2D score matrix."""
  changed = False
  for s in block:
    sub_facts = facts.fork()
    if isinstance(s, (IndexMap, IndexReduce)):
      sub_facts.activate_nonempty(s.shape)
    sub_owner = s.scope if hasattr(s, "scope") and isinstance(s.scope, Scope) else owner
    for b in ir.sub_blocks(s):
      b[:], c = _split_mixed_lse_consumers(b, sub_facts, binfo, sub_owner, fast_math=fast_math)
      changed |= c

  splits: dict[int, list[Stmt]] = {}
  walk_facts = facts.fork()
  n = len(block)
  for k in range(n):
    s = block[k]
    walk_facts.record_stmt(s)
    score_buf: Var | None = None
    batch_shape: tuple[Expr, ...] = ()
    m_dim: Expr | None = None
    n_dim: Expr | None = None
    elt: ScalarType | None = None
    start_p = k + 1

    sc = _match_score_contraction(s, k, walk_facts)
    if sc is not None and sc.out_buf.uid in binfo.local_allocs and sc.out_buf.uid not in binfo.escapes:
      score_buf, batch_shape, m_dim, n_dim, elt = sc.out_buf, sc.batch_shape, sc.m_dim, sc.n_dim, sc.elt
      start_p = k + 1
    else:
      prod = _match_general_score_producer(block, k, walk_facts, binfo)
      if prod is not None:
        gsc, pos_g, _, _ = prod
        if gsc.out_buf.uid in binfo.local_allocs and gsc.out_buf.uid not in binfo.escapes:
          score_buf, batch_shape, m_dim, n_dim, elt = gsc.out_buf, gsc.batch_shape, gsc.m_dim, gsc.n_dim, gsc.elt
          start_p = pos_g

    if score_buf is None or m_dim is None or n_dim is None or elt is None:
      continue

    f_scan = walk_facts.fork()
    m_buf: Var | None = None
    m_map: IndexMap | None = None
    p = start_p
    limit = min(n, start_p + 32)
    while p < limit:
      t = block[p]
      if isinstance(t, (ir.Comment, ir.Alloc, Check)):
        f_scan.record_stmt(t)
        p += 1
        continue
      if isinstance(t, Assign) and not isinstance(t.var.type, BufType) and is_pure_expr(t.value):
        f_scan.record_stmt(t)
        p += 1
        continue
      if isinstance(t, IndexMap):
        if _buf_read_counts([t], {score_buf.uid})[score_buf.uid] == 0:
          p += 1
          continue
        if m_buf is None:
          m_only = _match_row_reduce_map(t, score_buf, batch_shape, m_dim, n_dim, f_scan, want_op="max")
          if m_only is not None:
            m_buf = m_only
            m_map = t
            p += 1
            continue
        if p not in splits:
          sp = _try_split_lse_from_consumer(
            t, score_buf, m_buf, m_map, batch_shape, m_dim, n_dim, elt, f_scan, binfo, owner, fast_math=fast_math
          )
          if sp is not None:
            splits[p] = list(sp)
            changed = True
        break
      break

  if not splits:
    return block, changed
  out: list[Stmt] = []
  for i, s in enumerate(block):
    if i in splits:
      out.extend(splits[i])
    else:
      out.append(s)
  return out, True


# ---------------------------------------------------------------------------
# Unified Rectangular Pairwise-Fold Tiler (CPU register tiles & GPU SMEM tiles)
# ---------------------------------------------------------------------------


def _unravel_ref_exprs(
  flat: Expr, shape: tuple[Expr, ...], targets: tuple[Var, ...]
) -> tuple[dict[int, Expr], list[Stmt]]:
  """Map ``targets`` to row-major coordinates of ``flat`` within ``shape``."""
  if len(shape) == 1:
    return {targets[0].uid: flat}, []
  strides: list[Expr] = [ONE] * len(shape)
  for k in range(len(shape) - 2, -1, -1):
    strides[k] = imul(strides[k + 1], shape[k + 1])
  mapping: dict[int, Expr] = {}
  stmts: list[Stmt] = []
  rem: Expr = flat
  for k, (_dim, stride, tgt) in enumerate(zip(shape, strides, targets)):
    coord = Var(f"ref_c{k}", I)
    if k == len(shape) - 1:
      stmts.append(Assign(coord, rem))
    else:
      stmts.append(Assign(coord, idiv(rem, stride)))
      next_rem = Var(f"ref_rem{k}", I)
      stmts.append(Assign(next_rem, imod(rem, stride)))
      rem = next_rem
    mapping[tgt.uid] = coord
  return mapping, stmts


def _exprs_depend(exprs, ids: set[int]) -> bool:
  return any(isinstance(v, Var) and v.uid in ids for e in exprs for v in ir.walk_expr(e))


def _split_unique_stmt(block, kind):
  hits = [k for k, s in enumerate(block) if isinstance(s, kind)]
  if len(hits) == 1:
    k = hits[0]
    return block[:k], block[k], block[k + 1 :]
  return None


def _is_scalar_code(block) -> bool:
  return all(
    isinstance(s, ir.Comment)
    or (isinstance(s, Assign) and not isinstance(s.var.type, BufType) and is_pure_expr(s.value))
    for s in block
  )


def _is_pure_output_code(block) -> bool:
  """Allow pure scalar Assigns, pure scalar Ifs (e.g. seeded fold merge), and top-level Stores."""
  for s in block:
    if isinstance(s, (Store, ir.Comment)):
      continue
    if isinstance(s, If):
      if any(isinstance(t, Store) for t in ir.walk_stmts(s.then + s.orelse)):
        return False
      if not is_pure_expr(s.cond) or not _is_pure_output_code(s.then) or not _is_pure_output_code(s.orelse):
        return False
    elif not _is_scalar_code([s]):
      return False
  return True


@dataclass
class _ScoreProgram:
  """Pairwise score IR slice cached per ``(query, ref)`` tile, plus optional epilogue ``lift``."""

  body: list
  value: Expr
  lift: list | None

  def tile_fold(self, fold, cloner, tile_value):
    """Read the cached score and reconstruct all dependent state fields."""
    if self.lift is None:
      partial = cloner.fold(fold)
      partial.value = tile_value
      return [], partial
    cloner.m[self.value.uid] = tile_value
    body = cloner.block(self.lift)
    return body, cloner.fold(fold)


def _match_pairwise_fold(rows: IndexMap, info: BufferInfo, *, only_uncarried: bool = False):
  """Find a rectangular, single-use score and an associative row reduction."""
  if len(rows.shape) < 1 or rows.ordered or rows.scope.owned:
    return None
  parts = _split_unique_stmt(
    [
      s
      for s in rows.body
      if not (isinstance(s, ReleaseScope) and s.scope is rows.scope) and not isinstance(s, ir.Comment)
    ],
    IndexReduce,
  )
  if parts is None:
    return None
  before, refs, outputs = parts
  if len(refs.shape) < 1 or refs.pre or refs.where is not None or refs.scope.owned or len(refs.folds) != 1:
    return None
  fold = refs.folds[0]
  if only_uncarried and fold.carries:
    return None
  scalar_merge = all(isinstance(s, If) or _is_scalar_code([s]) for s in ir.walk_stmts(fold.combine))
  if not scalar_merge:
    return None
  is_assoc, _laws = is_associative_fold(fold, refs.body)
  if not is_assoc:
    return None
  fields = (fold, *fold.carries)
  seeded = fold.init is not None
  if seeded:
    if any(f.init is None for f in fields):
      return None
  else:
    if fold.empty is None or any(f.init is not None for f in fields):
      return None
  score = _split_unique_stmt(refs.body, IndexReduce)
  if score is None:
    return None
  pre, features, post = score
  if (
    features.pre
    or features.where is not None
    or features.scope.owned
    or not _is_scalar_code([*pre, *features.body, *post])
    or any(f.init is None or f.combine or f.carries or not f.op for f in features.folds)
  ):
    return None
  # Hoist only uniform shape checks. Keep row-offset definitions in the point program.
  row_defs = [s for s in before if isinstance(s, Assign)]
  checks = [s for s in before if not isinstance(s, Assign)]
  row_ids = {v.uid for v in rows.index} | set(defined(row_defs))
  ref_ids = {v.uid for v in refs.index}
  if (
    not _is_scalar_code(row_defs)
    or _exprs_depend(refs.shape, row_ids)
    or any(
      not isinstance(s, (If, Check))
      or _exprs_depend(ir.stmt_exprs(s), row_ids)
      or any(isinstance(v, (Load, ir.RtCall)) for e in ir.stmt_exprs(s) for v in ir.walk_expr(e))
      for s in ir.walk_stmts(checks)
    )
  ):
    return None
  stores = [s for s in outputs if isinstance(s, Store)]
  if not stores or any(s.atomic or s.buf.uid not in info.local_allocs for s in stores):
    return None
  if not _is_pure_output_code(outputs):
    return None
  writes = {s.buf.uid for s in stores}
  reads, _ = buffer_accesses(rows.body)
  if info.may_alias(reads, writes):
    return None
  points = set(defined(refs.body))
  if _exprs_depend(features.shape, row_ids | ref_ids | set(defined(pre))):
    return None
  merge_exprs = [e for stmt in ir.walk_stmts(fold.combine) for e in ir.stmt_exprs(stmt)] + [f.combined for f in fields]
  if _exprs_depend(merge_exprs, points | ref_ids):
    return None
  if seeded and _exprs_depend([f.init for f in fields], points | ref_ids):
    return None
  if not all(is_pure_expr(e) for s in ir.walk_stmts([refs, *outputs]) for e in ir.stmt_exprs(s)):
    return None

  if _exprs_depend([c.value for c in fold.carries], points):
    if len(features.folds) != 1:
      return None
    program = _ScoreProgram([*pre, features], features.folds[0].result, [*pre, *post])
  else:
    program = _ScoreProgram(refs.body, fold.value, None)
  return refs, fold, row_defs, checks, outputs, program


def _extract_pairwise_cpu_gemm_plan(
  rows: IndexMap,
  refs: IndexReduce,
  row_defs: list[Assign],
  checks: list[Stmt],
  program: _ScoreProgram,
  b_origins: tuple[Var, ...],
  scores: Var,
  facts: IndexFacts | None,
  *,
  cpu_blas: bool,
  bm: int,
  bn: int,
) -> MonoidalTilePlan | None:
  """Recognize a dense ``dot`` or ``sqdist`` pairwise contraction for CPU tiled GEMM lowering."""
  if facts is None or len(refs.shape) != 1 or program.lift is not None:
    return None
  red_pos = [idx for idx, st in enumerate(program.body) if isinstance(st, IndexReduce)]
  if len(red_pos) != 1:
    return None
  rp = red_pos[0]
  pre_stmts = program.body[:rp]
  score_red = program.body[rp]
  post_stmts = program.body[rp + 1 :]
  assert isinstance(score_red, IndexReduce)
  if any(not isinstance(st, (Assign, ir.Comment)) for st in pre_stmts):
    return None
  if any(not isinstance(st, (Assign, ir.Comment)) for st in post_stmts):
    return None
  if any(isinstance(st, Assign) and not is_pure_expr(st.value) for st in post_stmts):
    return None

  batch_shape = rows.shape[:-1]
  batch_idx = rows.index[:-1]
  row = rows.index[-1]
  col = refs.index[0]
  s_index_uids = {v.uid for v in (*rows.index, col)}
  base_assigns = [*row_defs, *(st for st in pre_stmts if isinstance(st, Assign))]
  analyzed = _analyze_red_contraction(score_red, row, col, s_index_uids, base_assigns)
  if analyzed is None:
    return None
  score_op, k_dim, q_st, k_st, red_res, _amap, _omap = analyzed
  elt = score_red.folds[0].a.type.strong
  if elt.name not in ("float32", "float64") or program.value.type.strong is not elt:
    return None

  local_f = facts.fork()
  for chk in checks:
    local_f.record_stmt(chk)
  qb = _extract_dense_batched_blas(q_st, batch_idx, local_f, transpose_semantic=False)
  kb = _extract_dense_batched_blas(k_st, batch_idx, local_f, transpose_semantic=True)
  if qb is None or kb is None:
    return None
  q_buf, q_off, q_bs, q_ld, q_ta = qb
  k_buf, k_off, k_bs, k_ld, k_tb = kb
  if q_buf.type.elt is not elt or k_buf.type.elt is not elt:
    return None
  q_cols = rows.shape[-1] if q_ta else k_dim
  k_cols = k_dim if k_tb else refs.shape[0]
  if not _ld_is_valid_static(q_ld, q_cols, local_f) or not _ld_is_valid_static(k_ld, k_cols, local_f):
    return None

  stages: dict[str, TileStage] = {}
  if post_stmts or program.value is not red_res:
    raw_v = Var("pwsp_s", elt)
    pi_v = Var("pwsp_i", I)
    pj_v = Var("pwsp_j", I)
    subst: dict[int, Expr] = {a.uid: b for a, b in zip(batch_idx, b_origins)}
    subst[row.uid] = pi_v
    subst[col.uid] = pj_v
    subst[red_res.uid] = raw_v
    p_cl = Cloner(subst)
    post_used = {
      nd.uid for st in post_stmts for ex in ir.stmt_exprs(st) for nd in ir.walk_expr(ex) if isinstance(nd, Var)
    } | {nd.uid for nd in ir.walk_expr(program.value) if isinstance(nd, Var)}
    needed_base = [st for st in base_assigns if st.var.uid in post_used]
    for st in needed_base:
      p_cl.var(st.var)
    for st in post_stmts:
      if isinstance(st, Assign):
        p_cl.var(st.var)
    post_body = [p_cl.stmt(st) for st in (*needed_base, *post_stmts)]
    stages["score_post"] = TileStage(
      Var("st_pw_score_post", BufType(elt)),
      (ONE, rows.shape[-1], refs.shape[0]),
      (raw_v, pi_v, pj_v),
      post_body,
      cast(p_cl.expr(program.value), elt),
      Scope("stage"),
    )

  aux_exprs: dict[str, Expr] = {
    "_cpu_tiled": Const(1, I),
    "_bm": Const(bm, I),
    "_bn": Const(bn, I),
    "_scores_buf": scores,
    "_q_buf": q_buf,
    "_q_off": q_off,
    "_q_ld": q_ld,
    "_q_ta": Const(q_ta, I),
    "_k_buf": k_buf,
    "_k_off": k_off,
    "_k_ld": k_ld,
    "_k_tb": Const(k_tb, I),
  }
  if cpu_blas:
    aux_exprs["_cpu_blas"] = Const(1, I)
  for bi, (qs, ks) in enumerate(zip(q_bs, k_bs)):
    aux_exprs[f"_q_bs_{bi}"] = qs
    aux_exprs[f"_k_bs_{bi}"] = ks

  return MonoidalTilePlan(
    kind="pairwise_gemm",
    elt=elt,
    batch_shape=batch_shape,
    batch_index=b_origins,
    m_dim=rows.shape[-1],
    n_dim=refs.shape[0],
    k_dim=k_dim,
    stages=stages,
    score_op=score_op,
    out_bufs={},
    aux_exprs=aux_exprs,
  )


def _tile_pairwise_cpu(
  rows: IndexMap,
  refs: IndexReduce,
  fold: ir.Fold,
  row_defs,
  checks,
  outputs,
  program: _ScoreProgram,
  *,
  facts: IndexFacts | None = None,
  cpu_blas: bool = False,
  cpu_tiled: bool = False,
  direct_rows: int | None = None,
):
  """Build CPU cache/register-tiled ``IndexTile`` over query strips and reference column blocks."""
  batch_shape = rows.shape[:-1]
  batch_idx = rows.index[:-1]
  row = rows.index[-1]
  b_origins = tuple(Var(f"batch_base_{k}", I) for k in range(len(batch_shape)))
  b_extents = tuple(Var(f"batch_count_{k}", I) for k in range(len(batch_shape)))
  batch_map = {bv.uid: bo for bv, bo in zip(batch_idx, b_origins)}
  base, height = Var("query_base", I), Var("query_count", I)
  scope = Scope("loop")
  fields = [fold, *fold.carries]
  seeded = fold.init is not None
  scores = Var("score_tile", BufType(program.value.type.strong))
  auto_rows = direct_rows is None
  if direct_rows is None:
    # A narrow score can still read wide inputs. Budget the strip for
    # the widest element in the score or its input streams.
    itemsize = scores.type.elt.itemsize
    for stmt in ir.walk_stmts(program.body):
      for expr in ir.stmt_exprs(stmt):
        for node in ir.walk_expr(expr):
          if isinstance(node, Load):
            itemsize = max(itemsize, node.type.strong.itemsize)
    direct_rows = max(1, min(ROWS, (8 * 1024) // (COLUMNS * itemsize)))
  states = [Var("row_summary", BufType(f.result.type.strong)) for f in fields]
  scope.owned.extend([scores, *states])

  pw_plan = (
    _extract_pairwise_cpu_gemm_plan(
      rows, refs, row_defs, checks, program, b_origins, scores, facts, cpu_blas=cpu_blas, bm=32, bn=64
    )
    if cpu_tiled
    else None
  )
  choose_direct = None
  if pw_plan is not None and pw_plan.score_op == "sqdist" and not pw_plan.stages:
    direct_rows = ROWS
    if not cpu_blas:
      pw_plan = None
    else:
      assert facts is not None
      info, deps = facts.dim_info(pw_plan.k_dim)
      if info.hi is not None and info.hi < CPU_DISTANCE_BLAS_MIN_K:
        facts.commit_dim_guards(deps)
        pw_plan = None
      elif info.lo >= CPU_DISTANCE_BLAS_MIN_K:
        facts.commit_dim_guards(deps)
      else:
        # One specialization can serve both 128 and 512 features. Choose
        # once outside the parallel loops when the interval spans both.
        choose_direct = cmp("lt", pw_plan.k_dim, Const(CPU_DISTANCE_BLAS_MIN_K, I))
  bm_rows = 32 if pw_plan is not None else direct_rows
  bn_cols = 64 if pw_plan is not None else COLUMNS

  body = list(checks)
  if len(refs.shape) == 1:
    total_refs: Expr = refs.shape[0]
  else:
    total_refs = Var("ref_total", I)
    body.append(Assign(total_refs, iprod(refs.shape)))
  if not seeded:
    body.append(Check(cmp("gt", total_refs, ZERO), fold.empty))
  body += [
    ir.Alloc(scores, Const(bm_rows * bn_cols, I), zero=False),
    *(ir.Alloc(s, Const(bm_rows, I), zero=False) for s in states),
  ]

  if seeded:
    r_init = Var("r_init", I)
    init_cl = Cloner({**batch_map, row.uid: iadd(base, r_init)})
    init_body = init_cl.block(row_defs)
    for buf, f in zip(states, fields):
      init_body.append(Store(buf, r_init, cast(init_cl.expr(f.init), f.result.type.strong)))
    body.append(IndexMap((height,), (r_init,), init_body, Scope("loop"), parallel=False))

  tile = Var("ref_tile", I)
  offset, width = Var("ref_base", I), Var("ref_count", I)
  ref_body = [
    Assign(offset, imul(tile, bn_cols)),
    Assign(width, imin(bn_cols, ops.isub(total_refs, offset))),
  ]
  axes = (height, width)
  origin = tuple(Var("micro_base", I) for _ in axes)
  extent = tuple(Var("micro_count", I) for _ in axes)
  index = tuple(Var("point", I) for _ in axes)
  r, j = (iadd(o, i) for o, i in zip(origin, index))
  ref_map_pt, ref_stmts_pt = _unravel_ref_exprs(iadd(offset, j), refs.shape, refs.index)
  cl = Cloner({**batch_map, row.uid: iadd(base, r), **ref_map_pt}, home=scope)
  point = [*ref_stmts_pt, *cl.block([*row_defs, *program.body])]
  point.append(Store(scores, iadd(imul(r, bn_cols), j), cl.expr(program.value)))
  point_map = IndexMap(extent, index, point, Scope("loop"), parallel=False)
  ref_body.append(
    IndexTile(
      axes,
      (Const(UNROLL_I, I), Const(UNROLL_J, I)),
      origin,
      extent,
      [],
      [point_map],
      Scope("loop"),
      level="register",
      parallel=False,
    )
  )

  r, j = Var("r", I), Var("j", I)
  ref_map_row, ref_stmts_row = _unravel_ref_exprs(iadd(offset, j), refs.shape, refs.index)
  row_cl = Cloner({**batch_map, row.uid: iadd(base, r), **ref_map_row})
  update = row_cl.block(row_defs)
  lift, partial = program.tile_fold(fold, row_cl, Load(scores, iadd(imul(r, bn_cols), j)))
  partial.init = None
  partial.empty = None
  for cy in partial.carries:
    cy.init = None
  if ref_stmts_row and (
    program.lift is not None
    or _exprs_depend(
      [partial.value, *(c.value for c in partial.carries)],
      {v.uid for v in ref_map_row.values() if isinstance(v, Var)},
    )
  ):
    lift = [*ref_stmts_row, *lift]
  update.append(IndexReduce((width,), (j,), lift, [partial], Scope("loop"), scope))
  pieces = [p.result for p in (partial, *partial.carries)]
  previous = [Var("previous", f.a.type) for f in fields]
  merge = [Assign(v, Load(buf, r)) for v, buf in zip(previous, states)]
  bindings = dict(row_cl.m)
  for f, a, b in zip(fields, previous, pieces):
    bindings.update({f.a.uid: a, f.b.uid: b})
  combine = Cloner(bindings)
  merge.extend(combine.block(fold.combine))
  merge.extend(Store(buf, r, cast(combine.expr(f.combined), f.result.type.strong)) for buf, f in zip(states, fields))
  if seeded:
    update.extend(merge)
  else:
    first = [Store(buf, r, cast(v, f.result.type.strong)) for buf, f, v in zip(states, fields, pieces)]
    update.append(If(cmp("eq", tile, ZERO), first, merge))
  ref_body.append(IndexMap((height,), (r,), update, Scope("loop"), parallel=False))

  blocks = iadd(idiv(total_refs, bn_cols), cast(cmp("ne", imod(total_refs, bn_cols), ZERO), I))
  body.append(IndexMap((blocks,), (tile,), ref_body, Scope("loop"), ordered=True, parallel=False))
  r = Var("r", I)
  out = Cloner({**batch_map, row.uid: iadd(base, r), **{f.result.uid: Load(buf, r) for f, buf in zip(fields, states)}})
  body.append(IndexMap((height,), (r,), out.block([*row_defs, *outputs]), Scope("loop"), parallel=False))
  strip = Const(bm_rows, I)
  if auto_rows and pw_plan is None and bm_rows > 8 and rows.parallel:
    # Leave at least four strips per worker before widening the direct
    # tile. The same specialization can see different pool and batch sizes.
    threshold = imul(ir.RtCall("num_threads", (), I), 4 * bm_rows)
    strip = ops.select(cmp("lt", rows.shape[-1], threshold), Const(8, I), strip)
  tile_shape = (*(ONE,) * len(batch_shape), strip)
  tiled = IndexTile(
    rows.shape,
    tile_shape,
    (*b_origins, base),
    (*b_extents, height),
    [],
    body,
    scope,
    parallel=rows.parallel,
    loc=rows.loc,
    monoidal_tile=pw_plan,
  )
  if choose_direct is not None:
    direct = _tile_pairwise_cpu(rows, refs, fold, row_defs, checks, outputs, program, direct_rows=direct_rows)
    return If(choose_direct, [direct], [tiled])
  return tiled


def _tile_pairwise_gpu(
  rows: IndexMap,
  refs: IndexReduce,
  fold: ir.Fold,
  row_defs,
  checks,
  outputs,
  program: _ScoreProgram,
  owner: Scope,
  target,
):
  """Produce one structured partial per rectangular score tile, then reduce its rows in reference order."""
  if not rows.parallel or len(rows.shape) != 1 or len(refs.shape) != 1:
    return None
  seeded = fold.init is not None
  if seeded and fold.carries:
    return None
  row, col = rows.index[0], refs.index[0]
  prefix: list[Stmt] = []
  lp = lowering.Loops(prefix, {}, owner)
  shape = tuple(lp.tmp(d, "pair_extent") for d in (rows.shape[0], refs.shape[0]))
  point = IndexMap(shape, (row, col), [*row_defs, *program.body], Scope("loop"))
  match = tiling.match(point, {}, min_rank=1)
  if match is None:
    return None
  bound = set(defined(point.body)) | {row.uid, col.uid}
  if _exprs_depend([f.init for f in match.reduce.folds], bound):
    return None
  plan = tiling.extract_shared_tile_plan(point, match, shape, match.extent)
  if plan is None:
    return None
  scores = Var("score_tile", BufType(program.value.type.strong))
  cfg = choose_tile_config(plan, profile=target, score_bytes=scores.type.elt.itemsize)
  if cfg is None:
    return None
  bm, bn = cfg[:2]
  nq, nr = shape
  blocks = lp.tmp(iadd(idiv(nr, bn), cast(cmp("ne", imod(nr, bn), ZERO), I)), "ref_tiles")
  fields = (fold, *fold.carries)
  dtype_groups: dict = {}
  field_slots: list[tuple[Var, int, int]] = []
  for f in fields:
    t = f.result.type.strong
    dtype_groups.setdefault(t, []).append(f)
  states: list[Var] = []
  state_counts: list[Expr] = []
  buf_for_type: dict = {}
  direct_ok = (not seeded) and bool(outputs) and all(isinstance(st, (Assign, Store)) for st in outputs)
  single_tile = cmp("le", nr, Const(bn, I))
  raw_count = lp.tmp(imul(nq, blocks), "summary_count")
  count = lp.tmp(ops.prim("select", (single_tile, ONE, raw_count), I), "summary_count") if direct_ok else raw_count
  for t, grp in dtype_groups.items():
    buf = Var("tile_summary", BufType(t))
    states.append(buf)
    state_counts.append(count if len(grp) == 1 else lp.tmp(imul(count, len(grp)), "summary_count"))
    buf_for_type[t] = (buf, len(grp))
  slot_cursor: dict = {}
  for f in fields:
    t = f.result.type.strong
    buf, gsize = buf_for_type[t]
    slot = slot_cursor.get(t, 0)
    slot_cursor[t] = slot + 1
    field_slots.append((buf, gsize, slot))
  owner.owned.extend(states)
  if not seeded:
    prefix.append(If(cmp("gt", nq, ZERO), [*checks, Check(cmp("gt", nr, ZERO), fold.empty)], []))
  elif checks:
    prefix.append(If(cmp("gt", nq, ZERO), list(checks), []))
  prefix.extend(ir.Alloc(buf, cnt) for buf, cnt in zip(states, state_counts))

  q0, j0 = Var("query_base", I), Var("ref_base", I)
  height, width = Var("query_count", I), Var("ref_count", I)
  r, j = Var("r", I), Var("j", I)
  q, ref = iadd(q0, r), iadd(j0, j)
  tile_scope = Scope("loop")
  tile_scope.owned.append(scores)
  plan.after.append(Store(scores, iadd(imul(imod(row, bm), bn), imod(col, bn)), program.value))
  score_copy = Cloner({row.uid: q, col.uid: ref}, home=tile_scope)
  score_body = score_copy.block(point.body)
  score_body.append(Store(scores, iadd(imul(r, bn), j), score_copy.expr(program.value)))
  score_map = IndexMap((height, width), (r, j), score_body, Scope("loop"), parallel=False)

  row_copy = Cloner({row.uid: q, col.uid: ref}, home=tile_scope)
  row_body = row_copy.block(row_defs)
  lift, local = program.tile_fold(fold, row_copy, Load(scores, iadd(imul(r, bn), j)))
  local.init = None
  local.empty = None
  for cy in local.carries:
    cy.init = None
  row_body.append(IndexReduce((width,), (j,), lift, [local], Scope("loop"), tile_scope))
  dest = iadd(imul(q, blocks), idiv(j0, bn))
  summary_stores: list[Stmt] = []
  for (buf, gsize, slot), f in zip(field_slots, (local, *local.carries)):
    idx_e = dest if gsize == 1 else iadd(imul(dest, gsize), slot)
    summary_stores.append(Store(buf, idx_e, f.result))
  if direct_ok:
    direct_map = dict(row_copy.m)
    direct_map[fold.result.uid] = local.result
    for cy, lcy in zip(fold.carries, local.carries, strict=True):
      direct_map[cy.result.uid] = lcy.result
    direct_copy = Cloner(direct_map, home=tile_scope)
    direct_outputs = direct_copy.block(outputs)
    row_body.append(If(single_tile, direct_outputs, summary_stores))
  else:
    row_body.extend(summary_stores)
  partial_rows = IndexMap((height,), (r,), row_body, Scope("loop"), parallel=False)
  plan.row_fold = ir.TileRowFold(scores, (q0, j0), width, partial_rows, cfg)
  tile = IndexTile(
    shape,
    (Const(bm, I), Const(bn, I)),
    (q0, j0),
    (height, width),
    [],
    [ir.Alloc(scores, Const(bm * bn, I)), score_map, partial_rows],
    tile_scope,
    level="shared",
    loc=rows.loc,
    shared_tile=plan,
  )

  tile_id = Var("ref_tile", I)
  merge_copy = Cloner(home=rows.scope)
  merge_body = merge_copy.block(row_defs)
  final = merge_copy.fold(fold)
  at = iadd(imul(row, blocks), tile_id)
  for f, (buf, gsize, slot) in zip((final, *final.carries), field_slots):
    idx_e = at if gsize == 1 else iadd(imul(at, gsize), slot)
    f.value = Load(buf, idx_e)
  final.empty = None
  merge_body.append(IndexReduce((blocks,), (tile_id,), [], [final], Scope("loop"), rows.scope))
  merge_body.extend(merge_copy.block(outputs))
  merge = IndexMap((nq,), (row,), merge_body, rows.scope, loc=rows.loc)
  merge_stmt: Stmt = If(cmp("gt", nr, Const(bn, I)), [merge], []) if direct_ok else merge
  return [*prefix, tile, merge_stmt, *(ir.Release(buf) for buf in states)]


def _try_fuse_pairwise_producer(
  out: list[Stmt],
  s: IndexMap,
  info: BufferInfo,
  local_f: IndexFacts,
  owner: Scope,
  options,
  *,
  cpu_blas: bool,
  cpu_tiled: bool,
  only_uncarried: bool,
) -> tuple[list[int], list[int], list[Stmt]] | None:
  """Fuse an upstream chain of single-consumer ``IndexMap``s (ending in a contraction
  ``IndexMap``) into a pairwise row-fold ``IndexMap`` when the fused form tiles via
  ``_match_pairwise_fold``.

  Handles multiple reads of a score/epilogue buffer at the same ``(*rows.index, *refs.index)``
  coordinate (e.g. ``denom = pop_q + pop_l - inter; sim = where(denom > 0, inter / denom, 0)``)
  by evaluating each producer once per pair inside ``refs.body`` and eliminating the
  ``O(N * M)`` intermediate matrices altogether across CPU, CUDA, and Metal.
  """
  if len(s.shape) < 1 or s.ordered or s.scope.owned:
    return None
  parts0 = _split_unique_stmt(
    [t for t in s.body if not (isinstance(t, ReleaseScope) and t.scope is s.scope) and not isinstance(t, ir.Comment)],
    IndexReduce,
  )
  if parts0 is None:
    return None
  _before0, refs0, _outputs0 = parts0
  if len(refs0.shape) < 1 or refs0.pre or refs0.where is not None or refs0.scope.owned or len(refs0.folds) != 1:
    return None
  if any(isinstance(t, IndexReduce) for t in refs0.body):
    return None
  fold0 = refs0.folds[0]
  if only_uncarried and fold0.carries:
    return None

  _, cons_writes = buffer_accesses([s])
  s_cur: IndexMap = s
  absorbed_indices: list[int] = []
  absorbed_set: set[int] = set()
  absorbed_bufs: list[int] = []

  for _hop in range(4):
    parts = _split_unique_stmt(
      [
        t
        for t in s_cur.body
        if not (isinstance(t, ReleaseScope) and t.scope is s_cur.scope) and not isinstance(t, ir.Comment)
      ],
      IndexReduce,
    )
    if parts is None:
      return None
    before, refs, _outputs = parts
    fold = refs.folds[0]
    refs_reads, _ = buffer_accesses([refs])
    if not refs_reads:
      return None

    init_combine_exprs = [e for st in ir.walk_stmts(fold.combine) for e in ir.stmt_exprs(st)]
    for fld in (fold, *fold.carries):
      if fld.init is not None:
        init_combine_exprs.append(fld.init)
    init_combine_uids = {x.uid for e in init_combine_exprs for x in ir.walk_expr(e) if isinstance(x, Var)}

    c_facts = local_f.fork()
    for st in before:
      c_facts.record_stmt(st)
    for st in refs.body:
      c_facts.record_stmt(st)
    self_subst = {v.uid: v for v in defined([s_cur]).values()}
    combined_shape = (*s_cur.shape, *refs.shape)
    combined_index = (*s_cur.index, *refs.index)
    orig_cluster = [s, *(out[k] for k in absorbed_indices)]

    fused_hop = False
    for p_idx in range(len(out) - 1, -1, -1):
      if p_idx in absorbed_set:
        continue
      prod = out[p_idx]
      mm = match_single_output_map(prod, local_f, info.local_allocs, info.store_counts)
      if mm is None:
        continue
      assert isinstance(prod, IndexMap)
      prefix, buf, store_index, _index_key, value = mm
      if buf.uid not in refs_reads or buf.uid in info.escapes or buf.uid in init_combine_uids:
        continue
      if any(isinstance(t, (Check, ir.Alloc, Store)) for t in ir.walk_stmts(prefix)):
        continue
      if not local_f.same_shape(prod.shape, combined_shape):
        continue
      # Verify every read of `buf` in the whole function belongs to `s` or already-absorbed producers,
      # and every remaining read in `s_cur` occurs inside `refs`.
      total_reads = info.readers.get(buf.uid, 0)
      cluster_orig_reads = count_reads_in(orig_cluster, buf)
      c_reads = count_reads_in([s_cur], buf)
      r_reads = count_reads_in([refs], buf)
      if total_reads == 0 or total_reads != cluster_orig_reads or c_reads == 0 or c_reads != r_reads:
        continue
      prod_reads, _ = buffer_accesses([prod])
      mid_stmts = [out[k] for k in range(p_idx + 1, len(out)) if k not in absorbed_set]
      _, mid_writes = buffer_accesses(mid_stmts)
      if info.may_alias(prod_reads, mid_writes | cons_writes):
        continue

      expected_idx = subst_expr(
        store_index,
        {p_v.uid: c_v for p_v, c_v in zip(prod.index, combined_index, strict=True)},
      )
      expected_key = c_facts.expr_key(expected_idx)
      elem = Var("pair_v", buf.type.elt)
      rewriter = InlineBufferLoad(self_subst, buf, expected_key, elem, c_facts)
      s_cand = rewriter.stmt(s_cur)
      if not rewriter.ok or rewriter.replaced != r_reads or not isinstance(s_cand, IndexMap):
        continue
      s_cand.parallel = s_cur.parallel and prod.parallel
      parts_c = _split_unique_stmt(
        [
          t
          for t in s_cand.body
          if not (isinstance(t, ReleaseScope) and t.scope is s_cand.scope) and not isinstance(t, ir.Comment)
        ],
        IndexReduce,
      )
      if parts_c is None:
        continue
      _, refs_cand, _ = parts_c
      p_cl = Cloner(
        {p_v.uid: c_v for p_v, c_v in zip(prod.index, (*s_cand.index, *refs_cand.index), strict=True)},
        home=refs_cand.scope,
      )
      p_cl.scopes[id(prod.scope)] = refs_cand.scope
      inlined_prefix = p_cl.block(prefix)
      inlined_val = p_cl.expr(value)
      refs_cand.body[:] = [*inlined_prefix, Assign(elem, inlined_val), *refs_cand.body]

      s_cur = s_cand
      absorbed_indices.append(p_idx)
      absorbed_set.add(p_idx)
      absorbed_bufs.append(buf.uid)
      fused_hop = True

      if any(isinstance(t, IndexReduce) for t in refs_cand.body):
        match = _match_pairwise_fold(s_cur, info, only_uncarried=only_uncarried)
        if match is not None:
          if not s_cur.parallel:
            ref_info, ref_deps = local_f.dim_info(match[0].shape[0])
            if ref_info.hi is not None and ref_info.hi <= 8:
              if ref_deps:
                local_f.commit_dim_guards(ref_deps)
              return absorbed_indices, absorbed_bufs, [s_cur]
          if not options.target.is_gpu:
            return (
              absorbed_indices,
              absorbed_bufs,
              [_tile_pairwise_cpu(s_cur, *match, facts=local_f, cpu_blas=cpu_blas, cpu_tiled=cpu_tiled)],
            )
          gpu_tiles = _tile_pairwise_gpu(s_cur, *match, owner, options.target)
          if gpu_tiles is not None:
            return absorbed_indices, absorbed_bufs, gpu_tiles
        return None
      break

    if not fused_hop:
      return None
  return None


def tile_pairwise_folds(fn: ir.Function, options, *, only_uncarried: bool = False, ctx=None) -> None:
  """Rewrite pairwise query-vs-reference associative folds into rectangular tiled CPU or GPU schedules."""
  if not (options.tiling and options.fusion):
    return
  info = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
  base_facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
  cpu_tiled = not options.target.is_gpu
  cpu_blas = bool(options.blas and cpu_tiled)
  changed = False
  gone: set[int] = set()

  def visit(block, owner, f):
    nonlocal changed
    local_f = f.fork()
    out: list[Stmt] = []
    for s in block:
      local_f.record_stmt(s)
      match = _match_pairwise_fold(s, info, only_uncarried=only_uncarried) if isinstance(s, IndexMap) else None
      if match is not None and not s.parallel:
        ref_info, ref_deps = local_f.dim_info(match[0].shape[0])
        if ref_info.hi is not None and ref_info.hi <= 8:
          if ref_deps:
            local_f.commit_dim_guards(ref_deps)
          match = None
      if match is not None:
        if not options.target.is_gpu:
          out.append(_tile_pairwise_cpu(s, *match, facts=local_f, cpu_blas=cpu_blas, cpu_tiled=cpu_tiled))
          changed = True
          continue
        tiles = _tile_pairwise_gpu(s, *match, owner, options.target)
        if tiles is not None:
          out.extend(tiles)
          changed = True
          continue
      if isinstance(s, IndexMap):
        fused_pair = _try_fuse_pairwise_producer(
          out,
          s,
          info,
          local_f,
          owner,
          options,
          cpu_blas=cpu_blas,
          cpu_tiled=cpu_tiled,
          only_uncarried=only_uncarried,
        )
        if fused_pair is not None:
          p_idxs, buf_uids, tiled_stmts = fused_pair
          for p_idx in sorted(p_idxs, reverse=True):
            del out[p_idx]
          out.extend(tiled_stmts)
          gone.update(buf_uids)
          changed = True
          continue
      for child in ir.sub_blocks(s):
        visit(child, getattr(s, "scope", owner), local_f)
      out.append(s)
    block[:] = out

  visit(fn.body, fn.scope, base_facts)
  if gone:
    drop_buffers(fn, gone, drop_allocs=True)
  if (changed or gone) and ctx is not None:
    ctx.notify_block_changed()

  if only_uncarried:
    return

  facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
  unrolled = False

  def unroll_untiled(block, f):
    nonlocal unrolled
    local = f.fork()
    for s in block:
      local.record_stmt(s)
      if isinstance(s, IndexReduce) and any(fld.carries for fld in s.folds):
        if normalize.unroll_small_nested_reduce(s, local, allow_carried=True):
          unrolled = True
      for child in ir.sub_blocks(s):
        unroll_untiled(child, local)

  unroll_untiled(fn.body, facts)
  if unrolled and ctx is not None:
    ctx.notify_block_changed()


def fuse_monoidal_tiles(fn: ir.Function, options, ctx=None) -> None:
  """Fuse contraction + rescaled-monoid chains into 1-pass SRAM-tiled
  :class:`~parakeet.syntax.ir.IndexTile` operators (Laws 1 & 5)."""
  if not options.fusion or not options.tiling:
    return
  target = getattr(options, "target", None)
  cpu_blas = bool(getattr(options, "blas", False) and not (target is not None and target.is_gpu))
  fast_math = bool(getattr(options, "fast_math", False))
  binfo0 = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
  facts0 = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
  fn.body[:], split_changed = _split_mixed_lse_consumers(fn.body, facts0, binfo0, fn.scope, fast_math=fast_math)
  if split_changed and ctx is not None:
    ctx.notify_block_changed()
  for _ in range(4):
    gone: set[int] = set()
    binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
    facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
    fn.body[:], changed = _fuse_block(
      fn.body, facts, binfo, gone, fn.scope, target, cpu_blas=cpu_blas, fast_math=fast_math
    )
    had_gone = bool(gone)
    if gone:
      drop_buffers(fn, gone, drop_allocs=True)
    if (changed or had_gone) and ctx is not None:
      ctx.notify_block_changed()
    if not changed:
      break
  # Backward Law 2 sweep: fuse FlashAttention & CCE backward chains into zero-O(T^2)/O(M*V) SRAM tiles
  from . import monoid_bwd as _monoid_bwd

  for _bwd_pass in ("flash", "flash_transpose", "cce", "ephemeral"):
    gone_bwd: set[int] = set()
    binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
    facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
    if _bwd_pass == "flash":
      fn.body[:], bwd_changed = _monoid_bwd.fuse_flash_bwd(
        fn.body,
        facts,
        binfo,
        gone_bwd,
        fn.scope,
        cpu_blas=cpu_blas,
        cpu_tiled=not (target is not None and target.is_gpu),
      )
    elif _bwd_pass == "flash_transpose":
      fn.body[:], bwd_changed = _monoid_bwd.elide_flash_transpose_copies(fn.body, facts, binfo, gone_bwd, fn.scope)
    elif _bwd_pass == "cce":
      fn.body[:], bwd_changed = _monoid_bwd.fuse_cce_bwd(fn.body, facts, binfo, gone_bwd, fn.scope, cpu_blas=cpu_blas)
    else:
      fn.body[:], bwd_changed = _monoid_bwd.fuse_ephemeral_pairwise_bwd(
        fn.body, facts, binfo, gone_bwd, fn.scope, cpu_blas=cpu_blas
      )
    if gone_bwd:
      drop_buffers(fn, gone_bwd, drop_allocs=True)
    if (bwd_changed or gone_bwd) and ctx is not None:
      ctx.notify_block_changed()
  # Second sweep (a): fuse dual FlashAttention HVP backward chains FIRST so dm/dl become dead
  gone_hvp: set[int] = set()
  binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
  facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
  out_hvp: list[Stmt] = []
  k = 0
  n = len(fn.body)
  hvp_changed = False
  while k < n:
    res_h = _try_fuse_flash_hvp(fn.body, k, facts, binfo, fn.scope)
    if res_h is not None:
      hoisted_st, emitted_h, dead_uids, end_pos, walk_f = res_h
      out_hvp.extend(hoisted_st)
      out_hvp.extend(emitted_h)
      gone_hvp.update(dead_uids)
      facts = walk_f
      k = end_pos + 1
      hvp_changed = True
      continue
    facts.record_stmt(fn.body[k])
    out_hvp.append(fn.body[k])
    k += 1
  if hvp_changed:
    fn.body[:] = out_hvp
    if gone_hvp:
      drop_buffers(fn, gone_hvp, drop_allocs=True)
    if ctx is not None:
      ctx.notify_block_changed()
  # Second sweep (b): fuse dual FlashAttention JVP/HVP forward chains into zero-O(T^2) streaming passes
  gone_jvp: set[int] = set()
  binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
  facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
  out: list[Stmt] = []
  k = 0
  n = len(fn.body)
  jvp_changed = False
  while k < n:
    res = _try_fuse_flash_jvp(fn.body, k, facts, binfo)
    if res is not None:
      hoisted_st, fused_map, dead_uids, end_pos, walk_f = res
      out.extend(hoisted_st)
      out.append(fused_map)
      gone_jvp.update(dead_uids)
      facts = walk_f
      k = end_pos + 1
      jvp_changed = True
      continue
    facts.record_stmt(fn.body[k])
    out.append(fn.body[k])
    k += 1
  if jvp_changed:
    fn.body[:] = out
    if gone_jvp:
      drop_buffers(fn, gone_jvp, drop_allocs=True)
    if ctx is not None:
      ctx.notify_block_changed()
  # Third sweep: tile already-fused nested pairwise folds without carries
  # (e.g. pairwise logaddexp or scalar sum_j exp(-||x-y||^2)) that pipeline's
  # carry-only gate would otherwise skip.
  tile_pairwise_folds(fn, options, only_uncarried=True, ctx=ctx)


__all__ = ["COLUMNS", "ROWS", "fuse_monoidal_tiles", "tile_pairwise_folds"]
