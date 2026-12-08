"""Law 3: Bilinear Contraction Reassociation & MLA Weight Absorption.

Exploits associativity and distributivity of ``(+, *)`` over chained bilinear
tensor contractions::

    (U @ V^T) @ W^T  ==  U @ (V^T @ W^T)

Two general forms are rewritten using an exact FLOP-and-footprint cost model:

1. **General Bilinear Contraction Chains** (LoRA ``(X @ A) @ B`` vs
   ``X @ (A @ B)``, MLP projections, Kronecker chains):
   When producer contraction ``T = contract(U, V)`` feeds a single consumer
   contraction ``Y = contract(T, W)``, compare the cost of the original
   parenthesization against ``M = contract(W, V); Y = contract(M, U)``.
   Statically picks the winner when dimensions are constant, or emits a
   zero-overhead runtime guard ``if reassoc_cost < orig_cost`` so the same
   compiled kernel automatically picks the optimal order for both small-batch
   and large-batch calls.

2. **Latent-Space Attention Absorption (DeepSeek MLA / FlashMLA)**:
   When ``K = C_kv @ W_uk`` and/or ``V = C_kv @ W_uv`` feed an attention block
   ``S = score_mod(Q @ K^T) -> P = softmax(S) -> O = P @ V``, reassociating
   both contractions yields::

       Q_abs = Q @ W_uk^T
       S     = score_mod(Q_abs @ C_kv^T)
       P     = softmax(S)
       O_lat = P @ C_kv
       O     = O_lat @ W_uv

   Because this pass runs immediately before ``monoidal tiling`` (Law 1),
   ``monoidal tiling`` recurses into the absorbed branch and automatically
   fuses ``(Q_abs @ C_kv^T) -> softmax -> (P @ C_kv)`` into FlashAttention /
   FlashDecoding directly over the compressed latent ``C_kv`` — never
   decompressing ``K`` or ``V`` into HBM during autoregressive decode.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..ndtypes import BufType, ScalarType
from ..syntax import ir, ops
from ..syntax.clone import Cloner
from ..syntax.ir import (
  Alloc,
  Assign,
  Check,
  Const,
  Expr,
  Fold,
  If,
  IndexMap,
  IndexReduce,
  Load,
  Prim,
  Release,
  ReleaseScope,
  Scope,
  Stmt,
  Store,
  TileStage,
  Var,
)
from ..syntax.ops import I, cast, cmp, iadd, imul, iprod
from .algebraic_properties import (
  BinaryOpSpec,
  Exactness,
  SemiringLaw,
  _inline_pure_local_defs,
  binary_ops_equivalent_ir,
  combiner_canonical_key,
  extract_binary_combine_candidates_ir,
  folds_equivalent_ir,
  infer_semiring_ir,
  is_associative_primitive,
)
from .analysis import BufferInfo, IndexFacts, buffer_accesses, is_pure_expr
from .fusion import uses
from .lowering import row_major_index
from .monoid_tile import (
  _inline_stage,
  _match_ew_row_transform_map,
  _match_row_max_transform_map,
  _match_row_reduce_map,
  _match_row_sum_div_map,
  _match_score_contraction,
  _rebind_stage_batch,
  _resolve_local,
  _ScoreContraction,
)

_SEMIRING_CACHE: dict[object, SemiringLaw | None] = {}
_DOT_SEMIRING_F32 = SemiringLaw(
  add_op="add",
  mul_op="mul",
  add_identity=0.0,
  mul_identity=1.0,
  annihilator=0.0,
  left_distributive=True,
  right_distributive=True,
  exactness=Exactness.FP_REASSOC,
  proof_method="primitive",
)


def _infer_semiring_cached(
  fold: Fold,
  mul_op: str | None = None,
  elt: ScalarType | None = None,
  *,
  mul_spec: BinaryOpSpec | None = None,
) -> SemiringLaw | None:
  if elt is None:
    elt = fold.result.type
  if mul_spec is not None:
    if (
      mul_spec.prim_op is not None
      and not mul_spec.body_stmts
      and not fold.combine
      and not fold.carries
      and is_associative_primitive(fold.op, elt)
    ):
      key: object = ("prim", fold.op, mul_spec.prim_op, elt.strong.name)
      if key in _SEMIRING_CACHE:
        return _SEMIRING_CACHE[key]
      res = infer_semiring_ir(
        fold,
        elt=elt,
        combine_expr=mul_spec.expr,
        lhs_var=mul_spec.lhs_var,
        rhs_var=mul_spec.rhs_var,
        body_stmts=mul_spec.body_stmts,
      )
      _SEMIRING_CACHE[key] = res
      return res
    key = (
      "custom",
      combiner_canonical_key(fold.combine, [fold.a], [fold.b], [fold.combined]),
      combiner_canonical_key(list(mul_spec.body_stmts), [mul_spec.lhs_var], [mul_spec.rhs_var], [mul_spec.expr]),
      elt.strong.name,
    )
    if key in _SEMIRING_CACHE:
      return _SEMIRING_CACHE[key]
    res = infer_semiring_ir(
      fold,
      elt=elt,
      combine_expr=mul_spec.expr,
      lhs_var=mul_spec.lhs_var,
      rhs_var=mul_spec.rhs_var,
      body_stmts=mul_spec.body_stmts,
    )
    _SEMIRING_CACHE[key] = res
    return res

  if mul_op is None:
    return None
  if not fold.combine and not fold.carries and is_associative_primitive(fold.op, elt):
    key = ("prim", fold.op, mul_op, elt.strong.name)
    if key in _SEMIRING_CACHE:
      return _SEMIRING_CACHE[key]
    res = infer_semiring_ir(fold, mul_op, elt)
    _SEMIRING_CACHE[key] = res
    return res
  return infer_semiring_ir(fold, mul_op, elt)


@dataclass
class _BilinearContraction:
  """A dense row-major semiring contraction ``Y[batch..., r, c] = [scale *] (+) _k A(r, k) (*) B(c, k)``."""

  stmt_idx: int
  stmt: IndexMap
  out_buf: Var
  elt: ScalarType
  batch_shape: tuple[Expr, ...]
  batch_index: tuple[Var, ...]
  dim0: Expr
  dim1: Expr
  k_dim: Expr
  i0: Var
  i1: Var
  a_stage: TileStage  # indexed by (i0, k)
  b_stage: TileStage  # indexed by (i1, k)
  scale: Expr | None
  pre_checks: list[Check]
  semiring: SemiringLaw | None = None
  fold_template: Fold | None = None
  mul_spec: BinaryOpSpec | None = None


def _is_standard_dot(sr: SemiringLaw | None) -> bool:
  return sr is None or (sr.add_op == "add" and sr.mul_op == "mul")


def _semirings_compatible(
  prod: _BilinearContraction,
  cons_sr: SemiringLaw | None,
  cons_fold: Fold | None,
  cons_mul_spec: BinaryOpSpec | None = None,
) -> bool:
  if _is_standard_dot(prod.semiring) and _is_standard_dot(cons_sr):
    return True
  if prod.semiring is None or cons_sr is None:
    return False
  if not (
    prod.semiring.mul_associative
    and prod.semiring.mul_commutative
    and cons_sr.mul_associative
    and cons_sr.mul_commutative
  ):
    return False
  if prod.semiring.mul_op != cons_sr.mul_op or prod.semiring.add_op != cons_sr.add_op:
    return False
  if prod.mul_spec is not None or cons_mul_spec is not None:
    p_spec = prod.mul_spec or (
      BinaryOpSpec.from_prim(prod.semiring.mul_op, prod.elt) if prod.semiring.mul_op != "custom" else None
    )
    c_spec = cons_mul_spec or (BinaryOpSpec.from_prim(cons_sr.mul_op, prod.elt) if cons_sr.mul_op != "custom" else None)
    if p_spec is None or c_spec is None or not binary_ops_equivalent_ir(p_spec, c_spec, prod.elt):
      return False
  if prod.fold_template is not None and cons_fold is not None:
    if prod.fold_template.combine or cons_fold.combine:
      ok, _ = folds_equivalent_ir(prod.fold_template, cons_fold, prod.elt)
      return ok
  return True


def _live_slice_assigns(assigns: list[Assign], root: Expr) -> list[Stmt]:
  live: set[int] = {v.uid for v in ir.walk_expr(root) if isinstance(v, Var)}
  kept: list[Stmt] = []
  for st in reversed(assigns):
    if st.var.uid in live:
      kept.append(st)
      for v in ir.walk_expr(st.value):
        if isinstance(v, Var):
          live.add(v.uid)
  kept.reverse()
  return kept


def _extract_reduce_semiring_stages(
  s: IndexMap,
  red: IndexReduce,
  before_assigns: list[Assign],
) -> tuple[TileStage, TileStage, SemiringLaw, Fold, ScalarType, BinaryOpSpec] | None:
  """Extract separable ``(a_stage, b_stage, semiring, fold, elt, mul_spec)`` from a 1D ``IndexReduce``
  inside a rank >= 2 ``IndexMap`` using ``infer_semiring_ir`` on the complete pairwise expression."""
  if red.where is not None or red.scope.owned or len(red.shape) != 1 or len(red.folds) != 1:
    return None
  fold = red.folds[0]
  if fold.carries:
    return None
  if any(not isinstance(t, (Assign, ir.Comment)) for t in red.body):
    return None
  elt = fold.a.type
  red_assigns = [t for t in red.body if isinstance(t, Assign)]
  all_assigns = [*before_assigns, *red_assigns]
  val_map = {t.var.uid: t.value for t in all_assigns if is_pure_expr(t.value)}

  i_var, j_var = s.index[-2], s.index[-1]
  k_var = red.index[0]

  inlined = _inline_pure_local_defs(fold.value, val_map)
  if not is_pure_expr(inlined) or inlined.type is not elt:
    return None

  matched: tuple[Expr, Expr, SemiringLaw, BinaryOpSpec] | None = None
  for a_expr, b_expr, cand_spec in extract_binary_combine_candidates_ir(
    inlined,
    elt,
    lhs_coord=i_var,
    rhs_coord=j_var,
    forbid_in_combine={k_var.uid},
  ):
    if not (is_pure_expr(a_expr) and is_pure_expr(b_expr)):
      continue
    sr = _infer_semiring_cached(fold, elt=elt, mul_spec=cand_spec)
    if sr is not None and sr.left_distributive and sr.right_distributive and sr.mul_associative and sr.mul_commutative:
      matched = (a_expr, b_expr, sr, cand_spec)
      break

  if matched is None:
    return None
  a_expr, b_expr, sr, mul_spec = matched

  def _make_stage(expr: Expr, p_var: Var, p_dim: Expr, prefix: str) -> TileStage:
    # Rebuild self-contained stage body using fresh (p_new, k_new) coordinates
    pi, pk = Var(f"{prefix}_i", I), Var(f"{prefix}_k", I)
    sliced = _live_slice_assigns(all_assigns, expr)
    cl = Cloner({p_var.uid: pi, k_var.uid: pk})
    st_body = cl.block(sliced)
    st_val = cl.expr(expr)
    return TileStage(
      buf=Var(f"{prefix}_buf", BufType(elt)),
      shape=(p_dim, red.shape[0]),
      index=(pi, pk),
      body=st_body,
      value=st_val,
      scope=Scope("stage"),
    )

  a_stage = _make_stage(a_expr, i_var, s.shape[-2], "sra")
  b_stage = _make_stage(b_expr, j_var, s.shape[-1], "srb")
  return a_stage, b_stage, sr, fold, elt, mul_spec


def _extract_semiring_contraction(s: Stmt, idx: int, facts: IndexFacts) -> _BilinearContraction | None:
  """Extract any associative distributive semiring contraction from ``IndexMap`` ``s``."""
  if not isinstance(s, IndexMap) or s.ordered or len(s.shape) < 2 or s.scope.owned:
    return None
  body = [
    t for t in s.body if not (isinstance(t, ReleaseScope) and t.scope is s.scope) and not isinstance(t, ir.Comment)
  ]
  reds = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  if len(reds) != 1:
    return None
  r_pos = reds[0]
  before, red, after = body[:r_pos], body[r_pos], body[r_pos + 1 :]
  assert isinstance(red, IndexReduce)
  if any(not isinstance(t, (Assign, Check)) for t in before):
    return None
  stores = [t for t in after if isinstance(t, Store)]
  if len(stores) != 1 or any(not isinstance(t, (Assign, Store)) for t in after):
    return None
  store = stores[0]
  if store.atomic is not None:
    return None
  after_map = {t.var.uid: t.value for t in after if isinstance(t, Assign)}
  st_val = _resolve_local(store.value, after_map)
  if not (isinstance(st_val, Var) and st_val.uid == red.folds[0].result.uid):
    return None

  local_facts = facts.fork()
  for t in (*before, *after):
    local_facts.record_stmt(t)
  if not local_facts.same_expr(store.index, row_major_index(s.index, s.shape)):
    return None

  extracted = _extract_reduce_semiring_stages(s, red, [t for t in before if isinstance(t, Assign)])
  if extracted is None:
    return None
  a_stage, b_stage, sr, fold, elt, mul_spec = extracted
  if store.buf.type.elt is not elt:
    return None
  return _BilinearContraction(
    stmt_idx=idx,
    stmt=s,
    out_buf=store.buf,
    elt=elt,
    batch_shape=s.shape[:-2],
    batch_index=s.index[:-2],
    dim0=s.shape[-2],
    dim1=s.shape[-1],
    k_dim=red.shape[0],
    i0=s.index[-2],
    i1=s.index[-1],
    a_stage=a_stage,
    b_stage=b_stage,
    scale=None,
    pre_checks=[t for t in before if isinstance(t, Check)],
    semiring=sr,
    fold_template=fold,
    mul_spec=mul_spec,
  )


def _extract_bilinear(s: Stmt, idx: int, facts: IndexFacts) -> _BilinearContraction | None:
  """Extract a pure dot-product or general associative semiring contraction (no mask/bias)."""
  sc = _match_score_contraction(s, idx, facts)
  if sc is not None and sc.score_op == "dot":
    if (
      sc.mask_cond is None
      and sc.mask_buf is None
      and sc.mask_fill is None
      and sc.bias_stage is None
      and sc.ipa_xq_stage is None
    ):
      return _BilinearContraction(
        stmt_idx=sc.stmt_idx,
        stmt=sc.stmt,
        out_buf=sc.out_buf,
        elt=sc.elt,
        batch_shape=sc.batch_shape,
        batch_index=sc.batch_index,
        dim0=sc.m_dim,
        dim1=sc.n_dim,
        k_dim=sc.k_dim,
        i0=sc.i_var,
        i1=sc.j_var,
        a_stage=sc.q_stage,
        b_stage=sc.k_stage,
        scale=sc.score_scale,
        pre_checks=sc.pre_checks,
        semiring=_DOT_SEMIRING_F32,
        fold_template=None,
      )
    return None
  return _extract_semiring_contraction(s, idx, facts)


def _match_stage_direct_load(
  stage: TileStage,
  buf: Var,
  batch_vars: tuple[Var, ...],
  batch_shape: tuple[Expr, ...],
  dim0: Expr,
  dim1: Expr,
  facts: IndexFacts,
) -> tuple[bool, tuple[Var, ...]] | None:
  """Check if ``stage(p, k)`` is a direct load of dense row-major ``buf``.

  Returns ``(transposed, matched_batch)`` where:
  - ``transposed=False`` means ``buf[batch..., p, k]`` (``p`` is axis 0 of ``buf``, ``k`` is axis 1);
  - ``transposed=True`` means ``buf[batch..., k, p]`` (``k`` is axis 0 of ``buf``, ``p`` is axis 1).
  """
  val_map = {t.var.uid: t.value for t in stage.body if isinstance(t, Assign)}
  ev = _resolve_local(stage.value, val_map)
  if not isinstance(ev, Load) or ev.buf is not buf:
    return None
  p_var, k_var = stage.index
  f = facts.fork()
  for t in stage.body:
    f.record_stmt(t)
  shape_full = (*batch_shape, dim0, dim1)
  if len(batch_vars) == len(batch_shape):
    # Direct order: buf[batch..., p, k]
    idx_direct = row_major_index((*batch_vars, p_var, k_var), shape_full)
    if f.same_expr(ev.index, idx_direct):
      return False, batch_vars
    # Transposed order: buf[batch..., k, p]
    idx_trans = row_major_index((*batch_vars, k_var, p_var), shape_full)
    if f.same_expr(ev.index, idx_trans):
      return True, batch_vars
  # Also allow producer having fewer batch dims (broadcast across leading consumer batch dims)
  if len(batch_shape) == 0:
    idx_direct = row_major_index((p_var, k_var), (dim0, dim1))
    if f.same_expr(ev.index, idx_direct):
      return False, ()
    idx_trans = row_major_index((k_var, p_var), (dim0, dim1))
    if f.same_expr(ev.index, idx_trans):
      return True, ()
  return None


def _stage_uses_buf(stage: TileStage, buf_uid: int) -> bool:
  for s in stage.body:
    if isinstance(s, Assign) and any(isinstance(x, Load) and x.buf.uid == buf_uid for x in ir.walk_expr(s.value)):
      return True
  return any(isinstance(x, Load) and x.buf.uid == buf_uid for x in ir.walk_expr(stage.value))


def _expr_uses_buf(e: Expr | None, buf_uid: int) -> bool:
  if e is None:
    return False
  return any(isinstance(x, Load) and x.buf.uid == buf_uid for x in ir.walk_expr(e))


def _dims_equal(a: Expr, b: Expr, facts: IndexFacts) -> bool:
  return facts.same_expr(a, b)


def _eval_static_cost(expr: Expr) -> int | None:
  if isinstance(expr, Const):
    return int(expr.value)
  if isinstance(expr, Prim) and len(expr.args) == 2:
    a, b = _eval_static_cost(expr.args[0]), _eval_static_cost(expr.args[1])
    if a is None or b is None:
      return None
    if expr.op == "add":
      return a + b
    if expr.op == "mul":
      return a * b
  return None


def _clone_fold_for_semiring(
  prod_expr: Expr,
  elt: ScalarType,
  semiring: SemiringLaw | None,
  fold_template: Fold | None,
) -> tuple[Var, Fold]:
  res = Var("rred", elt)
  if fold_template is not None and not _is_standard_dot(semiring):
    a_v, b_v = Var("ra", elt), Var("rb_f", elt)
    cl = Cloner({fold_template.a.uid: a_v, fold_template.b.uid: b_v})
    comb_blk = cl.block(fold_template.combine)
    comb_e = cl.expr(fold_template.combined)
    init_e = cl.expr(fold_template.init) if fold_template.init is not None else None
    return res, Fold(
      result=res,
      value=prod_expr,
      a=a_v,
      b=b_v,
      combine=comb_blk,
      combined=comb_e,
      init=init_e,
      op=fold_template.op,
      empty=fold_template.empty,
    )
  a_v, b_v = Var("ra", elt), Var("rb_f", elt)
  zero_v: object = False if elt.kind == "b" else (0.0 if elt.kind == "f" else 0)
  return res, Fold(
    result=res,
    value=prod_expr,
    a=a_v,
    b=b_v,
    combine=[],
    combined=ops.prim("add", (a_v, b_v), elt),
    init=Const(zero_v, elt),
    op="add",
  )


def _emit_contraction_map(
  out_buf: Var,
  elt: ScalarType,
  batch_shape: tuple[Expr, ...],
  batch_index: tuple[Var, ...],
  dim0: Expr,
  dim1: Expr,
  k_dim: Expr,
  lhs_stage: TileStage,
  rhs_stage: TileStage,
  scale: Expr | None = None,
  mask_cond: Expr | None = None,
  mask_buf: Var | None = None,
  mask_index: Expr | None = None,
  mask_fill: Expr | None = None,
  mask_vars: tuple[Var, Var] | None = None,
  bias_stage: TileStage | None = None,
  semiring: SemiringLaw | None = None,
  fold_template: Fold | None = None,
  mul_spec: BinaryOpSpec | None = None,
  loc=None,
) -> IndexMap:
  """Build a clean ``IndexMap`` computing ``out[batch..., i, j] = [mod(](+)_k lhs(i,k) (*) rhs(j,k)[)]``."""
  b_vars = tuple(Var("rb", I) for _ in batch_shape)
  i_var = Var("ri", I)
  j_var = Var("rj", I)
  k_var = Var("rk", I)

  lhs_st = _rebind_stage_batch(lhs_stage, batch_index, b_vars)
  rhs_st = _rebind_stage_batch(rhs_stage, batch_index, b_vars)

  r_body: list[Stmt] = []
  lv = _inline_stage(lhs_st, (i_var, k_var), r_body)
  rv = _inline_stage(rhs_st, (j_var, k_var), r_body)
  if mul_spec is not None:
    prod_val = mul_spec.apply(lv, rv, elt, r_body)
  else:
    mul_op = semiring.mul_op if semiring is not None else "mul"
    prod_val = ops.prim(mul_op, (lv, rv), elt)
  prod = Var("rx", elt)
  r_body.append(Assign(prod, prod_val))
  res, fold = _clone_fold_for_semiring(prod, elt, semiring, fold_template)
  scope = Scope("loop")
  red = IndexReduce(
    shape=(k_dim,),
    index=(k_var,),
    body=r_body,
    folds=[fold],
    scope=Scope("loop"),
    home=scope,
    parallel=False,
    loc=loc,
  )
  m_body: list[Stmt] = [red]
  val: Expr = res
  if scale is not None:
    val = ops.prim("mul", (val, cast(scale, elt)), elt)
  if bias_stage is not None:
    bias_st = _rebind_stage_batch(bias_stage, batch_index, b_vars)
    bv = _inline_stage(bias_st, (i_var, j_var), m_body)
    val = ops.prim("add", (val, cast(bv, elt)), elt)
  if mask_fill is not None and (mask_cond is not None or mask_buf is not None):
    subst = {a.uid: b for a, b in zip(batch_index, b_vars)}
    if mask_vars is not None:
      subst[mask_vars[0].uid] = i_var
      subst[mask_vars[1].uid] = j_var
    m_cl = Cloner(subst)
    if mask_buf is not None and mask_index is not None:
      cond_e: Expr = Load(mask_buf, m_cl.expr(mask_index))
    else:
      assert mask_cond is not None
      cond_e = m_cl.expr(mask_cond)
    val = ops.select(cond_e, val, cast(mask_fill, elt))

  shape = (*batch_shape, dim0, dim1)
  idx = (*b_vars, i_var, j_var)
  out_pos = row_major_index(idx, shape)
  m_body.extend([Store(out_buf, out_pos, val), ReleaseScope(scope)])
  return IndexMap(shape=shape, index=idx, body=m_body, scope=scope, parallel=True, loc=loc)


def _clone_stmt_list(stmts: list[Stmt]) -> list[Stmt]:
  """Deep-clone statements so each branch of an ``If`` has fresh SSA vars/scopes."""
  cl = Cloner()
  return [cl.stmt(s) for s in stmts]


def _make_buf_stage(
  buf: Var,
  batch_shape: tuple[Expr, ...],
  batch_index: tuple[Var, ...],
  dim0: Expr,
  dim1: Expr,
  transposed: bool = False,
  prefix: str = "rs",
) -> TileStage:
  """Create a ``TileStage`` reading dense row-major ``buf`` at ``(i, k)`` or ``(k, i)``."""
  i_v = Var(f"{prefix}_i", I)
  k_v = Var(f"{prefix}_k", I)
  if transposed:
    idx = row_major_index((*batch_index, k_v, i_v), (*batch_shape, dim1, dim0))
    sh = (dim0, dim1)
  else:
    idx = row_major_index((*batch_index, i_v, k_v), (*batch_shape, dim0, dim1))
    sh = (dim0, dim1)
  val = Load(buf, idx)
  return TileStage(
    buf=Var(f"{prefix}_buf", BufType(buf.type.elt)),
    shape=sh,
    index=(i_v, k_v),
    body=[],
    value=val,
    scope=Scope("stage"),
  )


def _analyze_chain(
  prod: _BilinearContraction,
  cons_batch_shape: tuple[Expr, ...],
  cons_batch_index: tuple[Var, ...],
  cons_dim0: Expr,
  cons_dim1: Expr,
  cons_k_dim: Expr,
  cons_a_stage: TileStage,
  cons_b_stage: TileStage,
  facts: IndexFacts,
  *,
  cons_semiring: SemiringLaw | None = None,
  cons_fold_template: Fold | None = None,
  cons_mul_spec: BinaryOpSpec | None = None,
):
  """Analyze ``prod -> cons`` where ``cons`` reads ``prod.out_buf`` in one operand.

  Returns a dict describing the three operands ``(U, V, W)`` and exact sizes
  ``(U_dim, K_dim, R_dim, P_dim)`` so::

      Original:     T[u, k] = (+)_r U(u, r) (*) V(k, r)
                    Y[p, u] (or Y[u, p]) = (+)_k W(p, k) (*) T[u, k]
      Reassociated: M[p, r] = (+)_k W(p, k) (*) V(k, r)
                    Y[p, u] (or Y[u, p]) = (+)_r M[p, r] (*) U(u, r)

  Returns ``None`` if ``prod`` and ``cons`` do not form a valid semiring contraction chain.
  """
  t_buf = prod.out_buf
  if prod.elt is not cons_a_stage.buf.type.elt or prod.scale is not None:
    return None
  if not _semirings_compatible(prod, cons_semiring, cons_fold_template, cons_mul_spec):
    return None
  # Check which operand of cons reads t_buf (and the other must NOT)
  a_match = _match_stage_direct_load(
    cons_a_stage, t_buf, cons_batch_index, prod.batch_shape, prod.dim0, prod.dim1, facts
  )
  b_match = _match_stage_direct_load(
    cons_b_stage, t_buf, cons_batch_index, prod.batch_shape, prod.dim0, prod.dim1, facts
  )
  if a_match is not None and b_match is None and not _stage_uses_buf(cons_b_stage, t_buf.uid):
    t_is_lhs = True
    t_transposed, prod_batch_in_cons = a_match
    w_stage = cons_b_stage
    p_dim = cons_dim1
    u_dim = cons_dim0
  elif b_match is not None and a_match is None and not _stage_uses_buf(cons_a_stage, t_buf.uid):
    t_is_lhs = False
    t_transposed, prod_batch_in_cons = b_match
    w_stage = cons_a_stage
    p_dim = cons_dim0
    u_dim = cons_dim1
  else:
    return None

  # Rebind prod's stages to cons_batch_index (if prod had batch dims)
  if len(prod.batch_shape) > 0:
    if len(prod.batch_shape) != len(cons_batch_shape):
      return None
    if not all(_dims_equal(a, b, facts) for a, b in zip(prod.batch_shape, cons_batch_shape)):
      return None
    pa = _rebind_stage_batch(prod.a_stage, prod.batch_index, prod_batch_in_cons)
    pb = _rebind_stage_batch(prod.b_stage, prod.batch_index, prod_batch_in_cons)
  else:
    pa = prod.a_stage
    pb = prod.b_stage

  # Match contracted axis k_dim vs free axis u_dim of T
  if not t_transposed:
    # cons accesses T[u, k]: axis 0 is u (dim0), axis 1 is k (dim1)
    if not (_dims_equal(prod.dim0, u_dim, facts) and _dims_equal(prod.dim1, cons_k_dim, facts)):
      return None
    u_stage = pa  # (u, r)
    v_stage = pb  # (k, r)
  else:
    # cons accesses T[k, u]: axis 0 is k (dim0), axis 1 is u (dim1)
    if not (_dims_equal(prod.dim0, cons_k_dim, facts) and _dims_equal(prod.dim1, u_dim, facts)):
      return None
    u_stage = pb  # (u, r)
    v_stage = pa  # (k, r)

  # Verify W does not depend on prod's output buffer
  if _stage_uses_buf(w_stage, t_buf.uid):
    return None

  return {
    "t_is_lhs": t_is_lhs,
    "u_stage": u_stage,  # (u, r)
    "v_stage": v_stage,  # (k, r)
    "w_stage": w_stage,  # (p, k)
    "u_dim": u_dim,
    "k_dim": cons_k_dim,
    "r_dim": prod.k_dim,
    "p_dim": p_dim,
    "batch_shape": cons_batch_shape,
    "batch_index": cons_batch_index,
    "prod_batch_shape": prod.batch_shape,
    "elt": prod.elt,
    "semiring": prod.semiring,
    "fold_template": prod.fold_template if prod.fold_template is not None else cons_fold_template,
    "mul_spec": prod.mul_spec if prod.mul_spec is not None else cons_mul_spec,
  }


def _reassoc_cost_exprs(info: dict) -> tuple[Expr, Expr]:
  """Return ``(orig_cost, reassoc_cost)`` MAC counts for a single contraction chain."""
  b_p = iprod(info["prod_batch_shape"]) if info["prod_batch_shape"] else Const(1, I)
  b_c = iprod(info["batch_shape"]) if info["batch_shape"] else Const(1, I)
  # M[batch_c, p, r] = sum_k W(p, k) * V(k, r)
  u, k, r, p = info["u_dim"], info["k_dim"], info["r_dim"], info["p_dim"]
  orig = iadd(imul(imul(b_p, u), imul(k, r)), imul(imul(b_c, p), imul(u, k)))
  reassoc = iadd(imul(imul(b_c, p), imul(k, r)), imul(imul(b_c, p), imul(u, r)))
  return orig, reassoc


def _build_reassoc_pair(
  info: dict,
  y_buf: Var,
  cons_scale: Expr | None,
  cons_mask_cond: Expr | None,
  cons_mask_buf: Var | None,
  cons_mask_index: Expr | None,
  cons_mask_fill: Expr | None,
  cons_mask_vars: tuple[Var, Var] | None,
  owner: Scope | None,
  *,
  bias_stage: TileStage | None = None,
  loc=None,
) -> list[Stmt]:
  """Emit ``M = contract(W, V); Y = contract(M, U); release(M)``."""
  elt: ScalarType = info["elt"]
  b_shape: tuple[Expr, ...] = info["batch_shape"]
  b_idx: tuple[Var, ...] = info["batch_index"]
  p_dim, r_dim, u_dim, k_dim = info["p_dim"], info["r_dim"], info["u_dim"], info["k_dim"]
  semiring: SemiringLaw | None = info.get("semiring")
  fold_template: Fold | None = info.get("fold_template")
  mul_spec: BinaryOpSpec | None = info.get("mul_spec")

  m_buf = Var("reassoc_m", BufType(elt))
  if owner is not None:
    owner.owned.append(m_buf)
  m_count = iprod((*b_shape, p_dim, r_dim))
  m_alloc = Alloc(m_buf, m_count, zero=False)

  # Transpose V(k, r) -> V_t(r, k) so _emit_contraction_map contracts over k!
  v_st: TileStage = info["v_stage"]
  v_t = TileStage(
    buf=Var("rvt", BufType(elt)),
    shape=(r_dim, k_dim),
    index=(v_st.index[1], v_st.index[0]),
    body=v_st.body,
    value=v_st.value,
    scope=v_st.scope,
  )
  m_map = _emit_contraction_map(
    out_buf=m_buf,
    elt=elt,
    batch_shape=b_shape,
    batch_index=b_idx,
    dim0=p_dim,
    dim1=r_dim,
    k_dim=k_dim,
    lhs_stage=info["w_stage"],
    rhs_stage=v_t,
    semiring=semiring,
    fold_template=fold_template,
    mul_spec=mul_spec,
    loc=loc,
  )

  m_stage = _make_buf_stage(m_buf, b_shape, b_idx, p_dim, r_dim, transposed=False, prefix="rm")
  u_stage = info["u_stage"]
  if info["t_is_lhs"]:
    # Y[u, p] = (+)_r U(u, r) (*) M(p, r)
    y_map = _emit_contraction_map(
      out_buf=y_buf,
      elt=elt,
      batch_shape=b_shape,
      batch_index=b_idx,
      dim0=u_dim,
      dim1=p_dim,
      k_dim=r_dim,
      lhs_stage=u_stage,
      rhs_stage=m_stage,
      scale=cons_scale,
      mask_cond=cons_mask_cond,
      mask_buf=cons_mask_buf,
      mask_index=cons_mask_index,
      mask_fill=cons_mask_fill,
      mask_vars=cons_mask_vars,
      bias_stage=bias_stage,
      semiring=semiring,
      fold_template=fold_template,
      mul_spec=mul_spec,
      loc=loc,
    )
  else:
    # Y[p, u] = (+)_r M(p, r) (*) U(u, r)
    y_map = _emit_contraction_map(
      out_buf=y_buf,
      elt=elt,
      batch_shape=b_shape,
      batch_index=b_idx,
      dim0=p_dim,
      dim1=u_dim,
      k_dim=r_dim,
      lhs_stage=m_stage,
      rhs_stage=u_stage,
      scale=cons_scale,
      mask_cond=cons_mask_cond,
      mask_buf=cons_mask_buf,
      mask_index=cons_mask_index,
      mask_fill=cons_mask_fill,
      mask_vars=cons_mask_vars,
      bias_stage=bias_stage,
      semiring=semiring,
      fold_template=fold_template,
      mul_spec=mul_spec,
      loc=loc,
    )
  return [m_alloc, m_map, y_map, Release(m_buf)]


def _stmt_uses_uid(stmt: Stmt, uid: int) -> bool:
  for s in ir.walk_stmts([stmt]):
    if isinstance(s, Store) and s.buf.uid == uid:
      return True
    if isinstance(s, (ir.Incref, Release)):
      if isinstance(s, Release) and s.var.uid == uid:
        return True
      if isinstance(s, ir.Incref) and any(isinstance(x, Var) and x.uid == uid for x in ir.walk_expr(s.buf)):
        return True
    for e in ir.stmt_exprs(s):
      for x in ir.walk_expr(e):
        if isinstance(x, Var) and x.uid == uid:
          return True
  return False


def _buf_used_outside(stmts: list[Stmt], buf_uid: int, allowed: set[int]) -> bool:
  """Return True if ``buf_uid`` is referenced in any statement index outside ``allowed``."""
  for i, s in enumerate(stmts):
    if i in allowed:
      continue
    if isinstance(s, Alloc) and s.var.uid == buf_uid:
      continue
    if isinstance(s, Release) and s.var.uid == buf_uid:
      continue
    if _stmt_uses_uid(s, buf_uid):
      return True
  return False


def _buf_read_count_in_range(stmts: list[Stmt], buf_uid: int, indices: list[int]) -> bool:
  """Check ``buf_uid`` is not read in any statement outside ``indices`` (ignoring Alloc/Release)."""
  return _buf_used_outside(stmts, buf_uid, set(indices))


def _is_cheap_pure_prelude(s: Stmt) -> bool:
  return isinstance(s, (Assign, Alloc, Check, ir.Comment))


def _scan_next_map(stmts: list[Stmt], pos: int, f: IndexFacts) -> int | None:
  while pos < len(stmts):
    t = stmts[pos]
    if isinstance(t, (ir.Comment, Alloc, Check)):
      f.record_stmt(t)
      pos += 1
      continue
    if isinstance(t, Assign) and not isinstance(t.var.type, BufType) and is_pure_expr(t.value):
      f.record_stmt(t)
      pos += 1
      continue
    if isinstance(t, IndexMap):
      return pos
    return None
  return None


def _match_softmax_chain(
  stmts: list[Stmt], start: int, sc: _ScoreContraction, facts: IndexFacts
) -> tuple[Var, int] | None:
  """Match either fused 2-map or unfused 4-map softmax after score contraction ``sc``.

  Returns ``(p_buf, last_map_idx)`` or ``None``.
  """
  f1 = facts.fork()
  p1 = _scan_next_map(stmts, start, f1)
  if p1 is None:
    return None
  m_buf: Var | None = None
  e_buf: Var | None = None
  e_pos: int | None = None
  f_after_e = f1.fork()
  m_exp = _match_row_max_transform_map(stmts[p1], sc.out_buf, sc.batch_shape, sc.m_dim, sc.n_dim, f1, want_exp=True)
  if m_exp is not None:
    e_buf, m_buf, _ = m_exp
    e_pos = p1
  else:
    m_only = _match_row_reduce_map(stmts[p1], sc.out_buf, sc.batch_shape, sc.m_dim, sc.n_dim, f1, want_op="max")
    if m_only is not None:
      m_buf = m_only
      p1b = _scan_next_map(stmts, p1 + 1, f_after_e)
      if p1b is not None:
        eb = _match_ew_row_transform_map(
          stmts[p1b], sc.out_buf, m_buf, sc.batch_shape, sc.m_dim, sc.n_dim, f_after_e, "exp_sub"
        )
        if eb is not None:
          e_buf = eb
          e_pos = p1b
  if e_buf is None or e_pos is None:
    return None
  f2 = f_after_e.fork()
  p2 = _scan_next_map(stmts, e_pos + 1, f2)
  if p2 is None:
    return None
  m_div = _match_row_sum_div_map(stmts[p2], e_buf, sc.batch_shape, sc.m_dim, sc.n_dim, f2)
  if m_div is not None:
    return m_div[0], p2
  l_only = _match_row_reduce_map(stmts[p2], e_buf, sc.batch_shape, sc.m_dim, sc.n_dim, f2, want_op="add")
  if l_only is not None:
    f3 = f2.fork()
    p2b = _scan_next_map(stmts, p2 + 1, f3)
    if p2b is not None:
      pb = _match_ew_row_transform_map(stmts[p2b], e_buf, l_only, sc.batch_shape, sc.m_dim, sc.n_dim, f3, "div")
      if pb is not None:
        return pb, p2b
  return None


def _match_attention_chain_defuse(
  stmts: list[Stmt],
  s_idx: int,
  s_out_buf: Var,
  batch_shape: tuple[Expr, ...],
  m_dim: Expr,
  n_dim: Expr,
  facts: IndexFacts,
  *,
  forbidden_reads: set[int] = frozenset(),
) -> tuple[Var, int, list[_BilinearContraction], set[int]] | None:
  """Generalized def-use matcher from score buffer ``s_out_buf`` across arbitrary
  non-interfering elementwise/rowwise nonlinearities (softmax, sigmoid, ReLU^2,
  tanh softcap, ALiBi bias, RoPE sum, etc.) to a downstream contraction ``O = P @ V``.

  Returns ``(p_buf, o_idx, mid_contractions, chain_bufs)`` or ``None``.
  """
  score_shape = (*batch_shape, m_dim, n_dim)
  row_shape = (*batch_shape, m_dim)
  reachable: set[int] = {s_out_buf.uid}
  score_like: dict[int, Var] = {s_out_buf.uid: s_out_buf}
  mid_contractions: list[_BilinearContraction] = []
  f = facts.fork()
  limit = min(len(stmts), s_idx + 64)
  for j in range(s_idx + 1, limit):
    st = stmts[j]
    f.record_stmt(st)
    if isinstance(st, IndexMap):
      bc = _extract_bilinear(st, j, f)
      if bc is not None:
        # Check if this contraction consumes any score-shaped buffer in our def-use chain
        for p_uid, p_var in score_like.items():
          if _stage_uses_buf(bc.a_stage, p_uid) or _stage_uses_buf(bc.b_stage, p_uid):
            return p_var, j, mid_contractions, reachable
        # Independent contraction (e.g. V = C_kv @ W_uv or S_pe = Q_pe @ K_pe.T)
        mid_contractions.append(bc)
        continue
      if st.ordered or st.scope.owned:
        break
      st_reads, st_writes = buffer_accesses(st.body)
      if st_reads & reachable:
        if st_reads & forbidden_reads:
          return None
        # Must be pure elementwise or rowwise nonlinearity (no loops/scatters/filters/expands)
        if any(
          isinstance(sub, (ir.ForRange, ir.While, ir.IndexScatter, ir.IndexFilter, ir.IndexExpand, ir.IndexScan))
          for sub in ir.walk_stmts(st.body)
        ):
          return None
        is_score_sh = f.same_shape(st.shape, score_shape)
        is_row_sh = f.same_shape(st.shape, row_shape)
        if not (is_score_sh or is_row_sh):
          return None
        reachable |= st_writes
        if is_score_sh:
          for sub in ir.walk_stmts(st.body):
            if isinstance(sub, Store):
              score_like[sub.buf.uid] = sub.buf
      continue
    if not _is_cheap_pure_prelude(st):
      break
  return None


def _try_mla_absorb_at(
  stmts: list[Stmt],
  s_idx: int,
  sc: _ScoreContraction,
  facts: IndexFacts,
  binfo: BufferInfo,
  owner: Scope,
  contractions: dict[int, _BilinearContraction],
) -> tuple[int, int, list[Stmt]] | None:
  """Match MLA attention block ``[K = C@W_uk] -> S = Q@K^T -> nonlin(S) -> [V = C@W_uv] -> O = P@V``.

  Supports softmax MLA (fast path) as well as generalized non-interfering elementwise/rowwise
  nonlinearities (sigmoid, ReLU^2, tanh softcap, ALiBi, RoPE) via def-use analysis.
  Reassociates K-projection into Q (``Q_abs = Q @ W_uk^T; S = Q_abs @ C^T``)
  and/or V-projection after attention (``O_lat = P @ C; O = O_lat @ W_uv``)
  guarded by the exact FLOP cost model so Law 1 (``monoidal tiling``) fuses
  the absorbed branch directly into FlashAttention/FlashDecoding over ``C``.
  """
  if sc.score_op != "dot" or sc.ipa_xq_stage is not None:
    return None

  o_idx: int | None = None
  p_buf: Var | None = None
  mid_contractions: list[_BilinearContraction] = []
  chain_bufs: set[int] = {sc.out_buf.uid}

  # Fast path: standard softmax chain (preserves exact existing MLA speed & behavior)
  sm = _match_softmax_chain(stmts, s_idx + 1, sc, facts)
  if sm is not None:
    p_buf, sm_end_idx = sm
    chain_bufs.add(p_buf.uid)
    for j in range(sm_end_idx + 1, len(stmts)):
      st = stmts[j]
      if isinstance(st, IndexMap):
        bc = _extract_bilinear(st, j, facts)
        if bc is not None and (_stage_uses_buf(bc.a_stage, p_buf.uid) or _stage_uses_buf(bc.b_stage, p_buf.uid)):
          o_idx = j
          break
        if bc is not None:
          mid_contractions.append(bc)
          continue
        continue
      if not _is_cheap_pure_prelude(st):
        break
  else:
    # Generalized def-use path across arbitrary non-interfering elementwise/rowwise nonlinearities
    defuse = _match_attention_chain_defuse(stmts, s_idx, sc.out_buf, sc.batch_shape, sc.m_dim, sc.n_dim, facts)
    if defuse is not None:
      p_buf, o_idx, mid_contractions, chain_bufs = defuse

  if o_idx is None or p_buf is None:
    return None
  o_bc = _extract_bilinear(stmts[o_idx], o_idx, facts)
  if o_bc is None or not _is_standard_dot(o_bc.semiring):
    return None

  # Find K producer (before s_idx) if S reads a contraction output buffer
  k_prod: _BilinearContraction | None = None
  k_info: dict | None = None
  for p_uid, cand in contractions.items():
    if cand.stmt_idx >= s_idx or not _is_standard_dot(cand.semiring):
      continue
    if _stage_uses_buf(sc.q_stage, p_uid) or _stage_uses_buf(sc.k_stage, p_uid):
      info = _analyze_chain(
        cand,
        sc.batch_shape,
        sc.batch_index,
        sc.m_dim,
        sc.n_dim,
        sc.k_dim,
        sc.q_stage,
        sc.k_stage,
        facts,
      )
      if info is not None and not _buf_used_outside(stmts, p_uid, {cand.stmt_idx, s_idx}):
        k_prod = cand
        k_info = info
        break

  # Find V producer (before o_idx, could be before s_idx or between s_idx and o_idx!)
  v_info: dict | None = None
  cand_v_list = [*contractions.values(), *mid_contractions]
  v_prod_matched: _BilinearContraction | None = None
  for cand in cand_v_list:
    if cand.stmt_idx >= o_idx or cand.stmt_idx == s_idx or not _is_standard_dot(cand.semiring):
      continue
    if k_prod is not None and cand.stmt_idx == k_prod.stmt_idx:
      continue
    p_uid = cand.out_buf.uid
    if _stage_uses_buf(o_bc.a_stage, p_uid) or _stage_uses_buf(o_bc.b_stage, p_uid):
      info = _analyze_chain(
        cand,
        o_bc.batch_shape,
        o_bc.batch_index,
        o_bc.dim0,
        o_bc.dim1,
        o_bc.k_dim,
        o_bc.a_stage,
        o_bc.b_stage,
        facts,
      )
      if info is not None and not _buf_used_outside(stmts, p_uid, {cand.stmt_idx, o_idx}):
        v_prod_matched = cand
        v_info = info
        break

  if k_info is None and v_info is None:
    return None

  # Ensure S and P buffers are not escaped outside [start .. o_idx]
  start_idx = s_idx
  if k_prod is not None and k_prod.stmt_idx < start_idx:
    start_idx = k_prod.stmt_idx
  if v_prod_matched is not None and v_prod_matched.stmt_idx < start_idx:
    start_idx = v_prod_matched.stmt_idx
  span_set = set(range(start_idx, o_idx + 1))

  o_buf_uid = o_bc.out_buf.uid
  k_uid = k_prod.out_buf.uid if k_prod is not None else -1
  v_uid = v_prod_matched.out_buf.uid if v_prod_matched is not None else -1
  skip_in_abs = {s_idx, o_idx}
  if k_prod is not None:
    skip_in_abs.add(k_prod.stmt_idx)
  if v_prod_matched is not None:
    skip_in_abs.add(v_prod_matched.stmt_idx)

  hoisted_before: list[Stmt] = []
  inner_orig: list[Stmt] = []
  inner_abs: list[Stmt] = []
  protected_uids = {k_uid, v_uid, sc.out_buf.uid, p_buf.uid} | chain_bufs

  def _hoist_needed(idx_s: int, st: Stmt) -> bool:
    if isinstance(st, Alloc) and st.var.uid == o_buf_uid:
      return True
    if idx_s in skip_in_abs:
      return False
    if isinstance(st, (Assign, Check)):
      return True
    if isinstance(st, Alloc) and st.var.uid not in protected_uids:
      if _buf_used_outside(stmts, st.var.uid, span_set):
        return True
      for inf in (k_info, v_info):
        if inf is not None:
          if any(_stage_uses_buf(inf[key], st.var.uid) for key in ("u_stage", "v_stage", "w_stage")):
            return True
      if sc.bias_stage is not None and _stage_uses_buf(sc.bias_stage, st.var.uid):
        return True
    if isinstance(st, IndexMap):
      written = {t.buf.uid for t in ir.walk_stmts(st.body) if isinstance(t, Store)}
      if written & protected_uids:
        return False
      for w_uid in written:
        if _buf_used_outside(stmts, w_uid, span_set):
          return True
        for inf in (k_info, v_info):
          if inf is not None and any(_stage_uses_buf(inf[key], w_uid) for key in ("u_stage", "v_stage", "w_stage")):
            return True
        if sc.bias_stage is not None and _stage_uses_buf(sc.bias_stage, w_uid):
          return True
    return False

  hoisted_indices: set[int] = set()
  for idx_s in range(start_idx, o_idx + 1):
    if _hoist_needed(idx_s, stmts[idx_s]):
      hoisted_indices.add(idx_s)

  hoisted_bufs: set[int] = set()
  for idx_s in hoisted_indices:
    st = stmts[idx_s]
    if isinstance(st, IndexMap):
      for t in ir.walk_stmts(st.body):
        if isinstance(t, Store):
          hoisted_bufs.add(t.buf.uid)
  for idx_s in range(start_idx, o_idx + 1):
    if idx_s not in hoisted_indices:
      st = stmts[idx_s]
      if isinstance(st, Alloc) and st.var.uid in hoisted_bufs:
        hoisted_indices.add(idx_s)
  if not _hoist_preserves_deps(stmts, start_idx, o_idx, hoisted_indices, binfo):
    return None
  hoisted_before = [stmts[idx_s] for idx_s in range(start_idx, o_idx + 1) if idx_s in hoisted_indices]

  for idx_s in range(start_idx, o_idx + 1):
    if idx_s in hoisted_indices:
      continue
    st = stmts[idx_s]
    if isinstance(st, Alloc) and st.var.uid != o_buf_uid:
      if _buf_used_outside(stmts, st.var.uid, span_set):
        return None

  for idx_s in range(start_idx, o_idx + 1):
    if idx_s not in hoisted_indices:
      inner_orig.append(stmts[idx_s])

  deferred_releases: list[Stmt] = []
  for idx_s in range(start_idx, o_idx + 1):
    if idx_s in hoisted_indices:
      continue
    st = stmts[idx_s]
    if k_prod is not None and (idx_s == k_prod.stmt_idx or (isinstance(st, Alloc) and st.var.uid == k_uid)):
      continue
    if v_prod_matched is not None and (
      idx_s == v_prod_matched.stmt_idx or (isinstance(st, Alloc) and st.var.uid == v_uid)
    ):
      continue
    if idx_s == s_idx:
      if k_info is not None:
        pair_k = _build_reassoc_pair(
          k_info,
          sc.out_buf,
          sc.score_scale,
          sc.mask_cond,
          sc.mask_buf,
          sc.mask_index,
          sc.mask_fill,
          (sc.i_var, sc.j_var),
          None,
          bias_stage=sc.bias_stage,
          loc=sc.stmt.loc,
        )
        for ps in pair_k:
          if isinstance(ps, Release):
            deferred_releases.append(ps)
          else:
            inner_abs.append(ps)
      else:
        inner_abs.append(st)
      continue
    if idx_s == o_idx:
      if v_info is not None:
        pair_v = _build_reassoc_pair(
          v_info,
          o_bc.out_buf,
          o_bc.scale,
          None,
          None,
          None,
          None,
          None,
          None,
          loc=o_bc.stmt.loc,
        )
        for ps in pair_v:
          if isinstance(ps, Release):
            deferred_releases.append(ps)
          else:
            inner_abs.append(ps)
      else:
        inner_abs.append(st)
      continue
    inner_abs.append(st)
  inner_abs.extend(deferred_releases)

  orig_total: Expr | None = None
  abs_total: Expr | None = None
  for inf in (k_info, v_info):
    if inf is not None:
      oc, rc = _reassoc_cost_exprs(inf)
      orig_total = oc if orig_total is None else iadd(orig_total, oc)
      abs_total = rc if abs_total is None else iadd(abs_total, rc)
  assert orig_total is not None and abs_total is not None

  s_orig = _eval_static_cost(orig_total)
  s_abs = _eval_static_cost(abs_total)
  if s_orig is not None and s_abs is not None:
    if s_abs < s_orig:
      for s_c in inner_abs:
        if isinstance(s_c, Alloc) and s_c.var not in owner.owned:
          owner.owned.append(s_c.var)
      return start_idx, o_idx + 1, [*hoisted_before, *inner_abs]
    return None

  inner_abs_cloned = _clone_stmt_list(inner_abs)
  for s_c in inner_abs_cloned:
    if isinstance(s_c, Alloc) and s_c.var not in owner.owned:
      owner.owned.append(s_c.var)
  cond = cmp("lt", abs_total, orig_total)
  return start_idx, o_idx + 1, [*hoisted_before, If(cond, inner_abs_cloned, inner_orig)]


def _build_epilogue_reassoc_stmts(
  s_map: IndexMap,
  red_pos: int,
  k_info: dict,
  owner: Scope | None,
) -> list[Stmt]:
  """Reassociate a single ``IndexReduce`` inside ``s_map`` (preserving arbitrary epilogue
  and sibling reductions such as sigmoid, ReLU^2, tanh softcap, ALiBi, or RoPE ``Q_pe @ K_pe.T``)."""
  elt: ScalarType = k_info["elt"]
  b_shape: tuple[Expr, ...] = k_info["batch_shape"]
  b_idx: tuple[Var, ...] = k_info["batch_index"]
  p_dim, r_dim, k_dim = k_info["p_dim"], k_info["r_dim"], k_info["k_dim"]
  semiring: SemiringLaw | None = k_info.get("semiring")
  fold_template: Fold | None = k_info.get("fold_template")
  mul_spec: BinaryOpSpec | None = k_info.get("mul_spec")

  m_buf = Var("reassoc_m", BufType(elt))
  if owner is not None:
    owner.owned.append(m_buf)
  m_alloc = Alloc(m_buf, iprod((*b_shape, p_dim, r_dim)), zero=False)

  v_st: TileStage = k_info["v_stage"]
  v_t = TileStage(
    buf=Var("rvt", BufType(elt)),
    shape=(r_dim, k_dim),
    index=(v_st.index[1], v_st.index[0]),
    body=v_st.body,
    value=v_st.value,
    scope=v_st.scope,
  )
  m_map = _emit_contraction_map(
    out_buf=m_buf,
    elt=elt,
    batch_shape=b_shape,
    batch_index=b_idx,
    dim0=p_dim,
    dim1=r_dim,
    k_dim=k_dim,
    lhs_stage=k_info["w_stage"],
    rhs_stage=v_t,
    semiring=semiring,
    fold_template=fold_template,
    mul_spec=mul_spec,
    loc=s_map.loc,
  )

  # Clone s_map, replacing ONLY s_map.body[red_pos] with the reassociated IndexReduce over r_dim
  cl = Cloner()
  new_map = cl.stmt(s_map)
  assert isinstance(new_map, IndexMap)
  old_red = new_map.body[red_pos]
  assert isinstance(old_red, IndexReduce)
  new_b_vars = new_map.index[:-2]
  new_i_var = new_map.index[-2]
  new_j_var = new_map.index[-1]
  k_new = Var("rk_abs", I)

  m_stage = _make_buf_stage(m_buf, b_shape, b_idx, p_dim, r_dim, transposed=False, prefix="rm")
  m_st = _rebind_stage_batch(m_stage, b_idx, new_b_vars)
  u_st = _rebind_stage_batch(k_info["u_stage"], b_idx, new_b_vars)

  r_body: list[Stmt] = []
  if k_info["t_is_lhs"]:
    lv = _inline_stage(u_st, (new_i_var, k_new), r_body)
    rv = _inline_stage(m_st, (new_j_var, k_new), r_body)
  else:
    lv = _inline_stage(m_st, (new_i_var, k_new), r_body)
    rv = _inline_stage(u_st, (new_j_var, k_new), r_body)
  if mul_spec is not None:
    prod_val = mul_spec.apply(lv, rv, elt, r_body)
  else:
    mul_op = semiring.mul_op if semiring is not None else "mul"
    prod_val = ops.prim(mul_op, (lv, rv), elt)
  prod = Var("rx_abs", elt)
  r_body.append(Assign(prod, prod_val))
  _, new_fold = _clone_fold_for_semiring(prod, elt, semiring, fold_template)
  # Preserve exact result Var so the rest of new_map.body (epilogue / sibling reduce) uses it directly!
  new_fold.result = old_red.folds[0].result
  new_red = IndexReduce(
    shape=(r_dim,),
    index=(k_new,),
    body=r_body,
    folds=[new_fold],
    scope=Scope("loop"),
    home=new_map.scope,
    parallel=False,
    loc=old_red.loc,
  )
  new_map.body[red_pos] = new_red
  return [m_alloc, m_map, new_map, Release(m_buf)]


def _try_epilogue_mla_absorb_at(
  stmts: list[Stmt],
  s_idx: int,
  s_map: IndexMap,
  facts: IndexFacts,
  binfo: BufferInfo,
  owner: Scope,
  contractions: dict[int, _BilinearContraction],
) -> tuple[int, int, list[Stmt]] | None:
  """Absorb low-rank K-projection (and optional downstream V-projection) into an attention
  score ``IndexMap`` with fused elementwise/multi-reduce epilogues (sigmoid, ReLU^2,
  tanh softcap, ALiBi, or decoupled RoPE ``Q_nope @ K_nope.T + Q_pe @ K_pe.T``)."""
  if s_map.ordered or len(s_map.shape) < 2 or s_map.scope.owned:
    return None
  clean_body = [
    (pos, t)
    for pos, t in enumerate(s_map.body)
    if not (isinstance(t, ReleaseScope) and t.scope is s_map.scope) and not isinstance(t, ir.Comment)
  ]
  reds = [(pos, t) for pos, t in clean_body if isinstance(t, IndexReduce)]
  stores = [t for _, t in clean_body if isinstance(t, Store)]
  if not reds or len(stores) != 1 or stores[0].atomic is not None:
    return None
  s_out_buf = stores[0].buf

  # Reject if s_map contains nested loops/scatters/filters/expands
  if any(
    isinstance(sub, (ir.ForRange, ir.While, ir.IndexScatter, ir.IndexFilter, ir.IndexExpand, ir.IndexScan, IndexMap))
    for _, t in clean_body
    for sub in ir.walk_stmts([t])
  ):
    return None

  batch_shape = s_map.shape[:-2]
  batch_index = s_map.index[:-2]
  m_dim, n_dim = s_map.shape[-2], s_map.shape[-1]

  # Find a top-level IndexReduce consuming a single-use contraction K = C_kv @ W_uk
  matched_red_pos: int | None = None
  k_prod: _BilinearContraction | None = None
  k_info: dict | None = None

  for red_pos, red in reds:
    assert isinstance(red, IndexReduce)
    before_assigns = [t for pos, t in clean_body if pos < red_pos and isinstance(t, Assign)]
    extracted = _extract_reduce_semiring_stages(s_map, red, before_assigns)
    if extracted is None:
      continue
    a_st, b_st, sr, fold, elt, mul_spec = extracted
    for p_uid, cand in contractions.items():
      if cand.stmt_idx >= s_idx:
        continue
      if not (_stage_uses_buf(a_st, p_uid) or _stage_uses_buf(b_st, p_uid)):
        continue
      # Verify p_uid is not read by any other statement in s_map.body outside red
      other_stmts = [t for pos, t in clean_body if pos != red_pos]
      if any(_stmt_uses_uid(ot, p_uid) for ot in other_stmts):
        continue
      if _buf_used_outside(stmts, p_uid, {cand.stmt_idx, s_idx}):
        continue
      info = _analyze_chain(
        cand,
        batch_shape,
        batch_index,
        m_dim,
        n_dim,
        red.shape[0],
        a_st,
        b_st,
        facts,
        cons_semiring=sr,
        cons_fold_template=fold,
        cons_mul_spec=mul_spec,
      )
      if info is not None:
        matched_red_pos = red_pos
        k_prod = cand
        k_info = info
        break
    if k_info is not None:
      break

  if k_info is None or k_prod is None or matched_red_pos is None:
    return None

  # Also check if a downstream O = P @ V contraction has an unabsorbed V = C_kv @ W_uv
  v_prod_matched: _BilinearContraction | None = None
  v_info: dict | None = None
  o_idx: int | None = None
  o_bc: _BilinearContraction | None = None
  chain_bufs: set[int] = {s_out_buf.uid}

  defuse = _match_attention_chain_defuse(
    stmts, s_idx, s_out_buf, batch_shape, m_dim, n_dim, facts, forbidden_reads={k_prod.out_buf.uid}
  )
  if defuse is not None:
    _, cand_o_idx, mid_contractions, cbufs = defuse
    cand_o_bc = _extract_bilinear(stmts[cand_o_idx], cand_o_idx, facts)
    if cand_o_bc is not None and _is_standard_dot(cand_o_bc.semiring):
      for cand in [*contractions.values(), *mid_contractions]:
        if cand.stmt_idx >= cand_o_idx or cand.stmt_idx in (s_idx, k_prod.stmt_idx):
          continue
        if not _is_standard_dot(cand.semiring):
          continue
        p_uid = cand.out_buf.uid
        if _stage_uses_buf(cand_o_bc.a_stage, p_uid) or _stage_uses_buf(cand_o_bc.b_stage, p_uid):
          vinf = _analyze_chain(
            cand,
            cand_o_bc.batch_shape,
            cand_o_bc.batch_index,
            cand_o_bc.dim0,
            cand_o_bc.dim1,
            cand_o_bc.k_dim,
            cand_o_bc.a_stage,
            cand_o_bc.b_stage,
            facts,
          )
          if vinf is not None and not _buf_used_outside(stmts, p_uid, {cand.stmt_idx, cand_o_idx}):
            v_prod_matched = cand
            v_info = vinf
            o_idx = cand_o_idx
            o_bc = cand_o_bc
            chain_bufs = cbufs
            break

  end_stmt_idx = o_idx if (v_info is not None and o_idx is not None) else s_idx
  start_idx = k_prod.stmt_idx
  if v_prod_matched is not None and v_prod_matched.stmt_idx < start_idx:
    start_idx = v_prod_matched.stmt_idx
  span_set = set(range(start_idx, end_stmt_idx + 1))

  k_uid = k_prod.out_buf.uid
  v_uid = v_prod_matched.out_buf.uid if v_prod_matched is not None else -1
  out_buf_uid = o_bc.out_buf.uid if (v_info is not None and o_bc is not None) else s_out_buf.uid
  skip_in_abs = {k_prod.stmt_idx, s_idx}
  if v_prod_matched is not None and o_idx is not None:
    skip_in_abs.update((v_prod_matched.stmt_idx, o_idx))
  protected_uids = {k_uid, v_uid} | (chain_bufs if v_info is not None else set())

  hoisted_indices: set[int] = set()
  for idx_s in range(start_idx, end_stmt_idx + 1):
    st = stmts[idx_s]
    if isinstance(st, Alloc) and st.var.uid == out_buf_uid:
      hoisted_indices.add(idx_s)
      continue
    if idx_s in skip_in_abs:
      continue
    if isinstance(st, (Assign, Check)):
      hoisted_indices.add(idx_s)
      continue
    if isinstance(st, Alloc) and st.var.uid not in protected_uids:
      if _buf_used_outside(stmts, st.var.uid, span_set) or any(
        inf is not None and any(_stage_uses_buf(inf[key], st.var.uid) for key in ("u_stage", "v_stage", "w_stage"))
        for inf in (k_info, v_info)
      ):
        hoisted_indices.add(idx_s)
    elif isinstance(st, IndexMap):
      written = {t.buf.uid for t in ir.walk_stmts(st.body) if isinstance(t, Store)}
      if not (written & protected_uids):
        if any(
          _buf_used_outside(stmts, wu, span_set)
          or any(
            inf is not None and any(_stage_uses_buf(inf[key], wu) for key in ("u_stage", "v_stage", "w_stage"))
            for inf in (k_info, v_info)
          )
          for wu in written
        ):
          hoisted_indices.add(idx_s)

  hoisted_bufs: set[int] = set()
  for idx_s in hoisted_indices:
    st = stmts[idx_s]
    if isinstance(st, IndexMap):
      for t in ir.walk_stmts(st.body):
        if isinstance(t, Store):
          hoisted_bufs.add(t.buf.uid)
  for idx_s in range(start_idx, end_stmt_idx + 1):
    if idx_s not in hoisted_indices:
      st = stmts[idx_s]
      if isinstance(st, Alloc) and st.var.uid in hoisted_bufs:
        hoisted_indices.add(idx_s)

  # Ensure no non-hoisted Alloc in span escapes outside span_set
  for idx_s in range(start_idx, end_stmt_idx + 1):
    if idx_s in hoisted_indices:
      continue
    st = stmts[idx_s]
    if isinstance(st, Alloc) and st.var.uid != out_buf_uid and _buf_used_outside(stmts, st.var.uid, span_set):
      return None

  if not _hoist_preserves_deps(stmts, start_idx, end_stmt_idx, hoisted_indices, binfo):
    return None

  hoisted_before = [stmts[idx_s] for idx_s in range(start_idx, end_stmt_idx + 1) if idx_s in hoisted_indices]
  inner_orig = [stmts[idx_s] for idx_s in range(start_idx, end_stmt_idx + 1) if idx_s not in hoisted_indices]

  inner_abs: list[Stmt] = []
  deferred_releases: list[Stmt] = []
  for idx_s in range(start_idx, end_stmt_idx + 1):
    if idx_s in hoisted_indices:
      continue
    st = stmts[idx_s]
    if idx_s == k_prod.stmt_idx or (isinstance(st, Alloc) and st.var.uid == k_uid):
      continue
    if v_prod_matched is not None and (
      idx_s == v_prod_matched.stmt_idx or (isinstance(st, Alloc) and st.var.uid == v_uid)
    ):
      continue
    if idx_s == s_idx:
      for ps in _build_epilogue_reassoc_stmts(s_map, matched_red_pos, k_info, None):
        if isinstance(ps, Release):
          deferred_releases.append(ps)
        else:
          inner_abs.append(ps)
      continue
    if o_idx is not None and idx_s == o_idx and v_info is not None and o_bc is not None:
      for ps in _build_reassoc_pair(
        v_info, o_bc.out_buf, o_bc.scale, None, None, None, None, None, None, loc=o_bc.stmt.loc
      ):
        if isinstance(ps, Release):
          deferred_releases.append(ps)
        else:
          inner_abs.append(ps)
      continue
    inner_abs.append(st)
  inner_abs.extend(deferred_releases)

  orig_total, abs_total = _reassoc_cost_exprs(k_info)
  if v_info is not None:
    vo, vr = _reassoc_cost_exprs(v_info)
    orig_total = iadd(orig_total, vo)
    abs_total = iadd(abs_total, vr)

  s_orig = _eval_static_cost(orig_total)
  s_abs = _eval_static_cost(abs_total)
  if s_orig is not None and s_abs is not None:
    if s_abs < s_orig:
      for s_c in inner_abs:
        if isinstance(s_c, Alloc) and s_c.var not in owner.owned:
          owner.owned.append(s_c.var)
      return start_idx, end_stmt_idx + 1, [*hoisted_before, *inner_abs]
    return None

  inner_abs_cloned = _clone_stmt_list(inner_abs)
  for s_c in inner_abs_cloned:
    if isinstance(s_c, Alloc) and s_c.var not in owner.owned:
      owner.owned.append(s_c.var)
  cond = cmp("lt", abs_total, orig_total)
  return start_idx, end_stmt_idx + 1, [*hoisted_before, If(cond, inner_abs_cloned, inner_orig)]


def _try_3d_semiring_chain_at(
  stmts: list[Stmt],
  c_idx: int,
  cons_map: IndexMap,
  facts: IndexFacts,
  owner: Scope,
) -> tuple[int, int, list[Stmt]] | None:
  """Reassociate a vertically-fused 3D broadcast semiring chain:

      map(M, R) { [if N > 0:] red(K, A(i, k) (*) B(k, r)); map(N) { tmp[i, r, j] = red (*) C(r, j) } }
      map(M, N) { red(R, tmp[i, r, j]); out[i, j] = red2 }

  into ``M[j, k] = (+)_r C(r, j) (*) B(k, r); out[i, j] = (+)_k A(i, k) (*) M[j, k]``,
  eliminating the O(M * R * N) 3D temporary buffer.
  """
  if cons_map.ordered or len(cons_map.shape) != 2 or cons_map.scope.owned:
    return None
  c_body = [
    t
    for t in cons_map.body
    if not (isinstance(t, ReleaseScope) and t.scope is cons_map.scope) and not isinstance(t, ir.Comment)
  ]
  c_reds = [k for k, t in enumerate(c_body) if isinstance(t, IndexReduce)]
  if len(c_reds) != 1:
    return None
  c_red = c_body[c_reds[0]]
  assert isinstance(c_red, IndexReduce)
  c_before = c_body[: c_reds[0]]
  c_after = c_body[c_reds[0] + 1 :]
  c_stores = [t for t in c_after if isinstance(t, Store)]
  if len(c_stores) != 1 or c_stores[0].atomic is not None:
    return None
  if c_red.where is not None or c_red.scope.owned or len(c_red.shape) != 1 or len(c_red.folds) != 1:
    return None
  c_fold = c_red.folds[0]
  if c_fold.carries:
    return None
  c_after_map = {t.var.uid: t.value for t in c_after if isinstance(t, Assign)}
  if not (
    isinstance(_resolve_local(c_stores[0].value, c_after_map), Var)
    and _resolve_local(c_stores[0].value, c_after_map).uid == c_fold.result.uid
  ):
    return None

  c_defs = {t.var.uid: t.value for t in (*c_before, *c_red.body) if isinstance(t, Assign)}
  c_val = _resolve_local(c_fold.value, c_defs)
  if not isinstance(c_val, Load):
    return None
  tmp_buf = c_val.buf
  m_dim, n_dim = cons_map.shape
  r_dim = c_red.shape[0]
  ci, cj = cons_map.index
  cr = c_red.index[0]

  c_facts = facts.fork()
  for t in (*c_before, *c_red.body, *c_after):
    c_facts.record_stmt(t)
  if not c_facts.same_expr(c_stores[0].index, row_major_index((ci, cj), (m_dim, n_dim))):
    return None
  if not c_facts.same_expr(c_val.index, row_major_index((ci, cr, cj), (m_dim, r_dim, n_dim))):
    return None

  # Locate producer IndexMap writing tmp_buf
  p_idx: int | None = None
  for k in range(c_idx - 1, -1, -1):
    st = stmts[k]
    if isinstance(st, IndexMap) and any(
      isinstance(sub, Store) and sub.buf.uid == tmp_buf.uid for sub in ir.walk_stmts(st.body)
    ):
      p_idx = k
      break
  if p_idx is None or _buf_used_outside(stmts, tmp_buf.uid, {p_idx, c_idx}):
    return None
  prod_map = stmts[p_idx]
  assert isinstance(prod_map, IndexMap)
  if prod_map.ordered or len(prod_map.shape) != 2 or prod_map.scope.owned:
    return None
  if not (facts.same_expr(prod_map.shape[0], m_dim) and facts.same_expr(prod_map.shape[1], r_dim)):
    return None

  p_body = [
    t
    for t in prod_map.body
    if not (isinstance(t, ReleaseScope) and t.scope is prod_map.scope) and not isinstance(t, ir.Comment)
  ]
  # Unwrap optional `if (N > 0): ...` guard inserted by vertical fusion
  if len(p_body) == 1 and isinstance(p_body[0], If) and not p_body[0].orelse:
    p_body = [t for t in p_body[0].then if not isinstance(t, ir.Comment)]
  if len(p_body) < 2 or not isinstance(p_body[-1], IndexMap):
    return None
  inner_n_map = p_body[-1]
  p_reds = [k for k, t in enumerate(p_body[:-1]) if isinstance(t, IndexReduce)]
  if len(p_reds) != 1 or len(inner_n_map.shape) != 1 or not facts.same_expr(inner_n_map.shape[0], n_dim):
    return None
  p_red = p_body[p_reds[0]]
  assert isinstance(p_red, IndexReduce)
  p_before = [t for t in p_body[: p_reds[0]] if isinstance(t, Assign)]

  extracted = _extract_reduce_semiring_stages(prod_map, p_red, p_before)
  if extracted is None:
    return None
  u_stage, v_stage, sr, p_fold, elt, mul_spec = extracted
  # Verify consumer fold uses the exact same semiring
  c_sr = _infer_semiring_cached(c_fold, elt=elt, mul_spec=mul_spec)
  if c_sr is None or c_sr.add_op != sr.add_op or c_sr.mul_op != sr.mul_op:
    return None
  if p_fold.combine or c_fold.combine:
    ok, _ = folds_equivalent_ir(p_fold, c_fold, elt)
    if not ok:
      return None

  # Verify inner_n_map stores `p_red.result (*) C(r, j)` into `tmp_buf[i, r, j]`
  in_body = [
    t
    for t in inner_n_map.body
    if not (isinstance(t, ReleaseScope) and t.scope is inner_n_map.scope) and not isinstance(t, ir.Comment)
  ]
  in_stores = [t for t in in_body if isinstance(t, Store)]
  if len(in_stores) != 1 or in_stores[0].buf.uid != tmp_buf.uid or in_stores[0].atomic is not None:
    return None
  in_defs = {t.var.uid: t.value for t in in_body if isinstance(t, Assign) and is_pure_expr(t.value)}
  in_val = _inline_pure_local_defs(in_stores[0].value, in_defs)
  pi, pr = prod_map.index
  pj = inner_n_map.index[0]
  p_facts = facts.fork()
  for t in (*p_before, *in_body):
    p_facts.record_stmt(t)
  if not p_facts.same_expr(in_stores[0].index, row_major_index((pi, pr, pj), (m_dim, r_dim, n_dim))):
    return None

  c_expr: Expr | None = None
  for a_cand, b_cand, in_spec in extract_binary_combine_candidates_ir(
    in_val,
    elt,
    lhs_coord=p_fold.result,
    rhs_coord=pj,
    forbid_in_combine={pi.uid},
  ):
    if (
      isinstance(a_cand, Var)
      and a_cand.uid == p_fold.result.uid
      and is_pure_expr(b_cand)
      and not any(isinstance(v, Var) and v.uid == pi.uid for v in ir.walk_expr(b_cand))
      and binary_ops_equivalent_ir(mul_spec, in_spec, elt)
    ):
      c_expr = b_cand
      break
  if c_expr is None:
    return None

  # Build W stage indexed by (j, r)
  wj, wr = Var("sw_j", I), Var("sw_r", I)
  w_cl = Cloner({pj.uid: wj, pr.uid: wr})
  w_stage = TileStage(
    buf=Var("sw_buf", BufType(elt)),
    shape=(n_dim, r_dim),
    index=(wj, wr),
    body=[],
    value=w_cl.expr(c_expr),
    scope=Scope("stage"),
  )

  # Assemble chain info: Original T[m, r] = U(m, k) (*) V(r, k); Y[m, n] = T[m, r] (*) W(n, r)
  info = {
    "t_is_lhs": True,
    "u_stage": u_stage,  # (m, k)
    "v_stage": v_stage,  # (r, k)
    "w_stage": w_stage,  # (n, r)
    "u_dim": m_dim,
    "k_dim": r_dim,
    "r_dim": p_red.shape[0],
    "p_dim": n_dim,
    "batch_shape": (),
    "batch_index": (),
    "prod_batch_shape": (),
    "elt": elt,
    "semiring": sr,
    "fold_template": p_fold,
    "mul_spec": mul_spec,
  }
  orig_c, reassoc_c = _reassoc_cost_exprs(info)
  s_orig = _eval_static_cost(orig_c)
  s_reassoc = _eval_static_cost(reassoc_c)
  if s_orig is not None and s_reassoc is not None and s_reassoc >= s_orig:
    return None

  # Drop tmp_buf's Alloc (which precedes p_idx) if we statically reassociate, or move inside orig_body
  start_idx = p_idx
  alloc_idx = next(
    (k for k in range(p_idx - 1, -1, -1) if isinstance(stmts[k], Alloc) and stmts[k].var.uid == tmp_buf.uid),
    None,
  )
  if alloc_idx is not None:
    start_idx = alloc_idx
  end_idx = c_idx + 1
  hoisted: list[Stmt] = []
  orig_body: list[Stmt] = []
  for k in range(start_idx, end_idx):
    st = stmts[k]
    if k in (p_idx, c_idx) or (isinstance(st, Alloc) and st.var.uid == tmp_buf.uid):
      orig_body.append(st)
    else:
      hoisted.append(st)

  reassoc_body = _build_reassoc_pair(info, c_stores[0].buf, None, None, None, None, None, None, owner, loc=cons_map.loc)
  if s_orig is not None and s_reassoc is not None:
    if tmp_buf in owner.owned:
      owner.owned.remove(tmp_buf)
    return start_idx, end_idx, [*hoisted, *reassoc_body]
  cond = cmp("lt", reassoc_c, orig_c)
  return start_idx, end_idx, [*hoisted, If(cond, reassoc_body, orig_body)]


def _try_general_chain_at(
  stmts: list[Stmt],
  c_idx: int,
  cons: _BilinearContraction,
  facts: IndexFacts,
  owner: Scope,
  contractions: dict[int, _BilinearContraction],
) -> tuple[int, int, list[Stmt]] | None:
  """Rewrite a general 2-contraction semiring chain ``T = U (*) V^T; Y = W (*) T^T`` when cheaper."""
  for p_uid, prod in contractions.items():
    if prod.stmt_idx >= c_idx:
      continue
    # Do not double-wrap non-dot factor buffers already planned by index_network with OrderGuard
    if prod.out_buf.name.startswith("factor_") and not (
      prod.semiring.add_op == "add" and prod.semiring.mul_op == "mul"
    ):
      continue
    if not (_stage_uses_buf(cons.a_stage, p_uid) or _stage_uses_buf(cons.b_stage, p_uid)):
      continue
    info = _analyze_chain(
      prod,
      cons.batch_shape,
      cons.batch_index,
      cons.dim0,
      cons.dim1,
      cons.k_dim,
      cons.a_stage,
      cons.b_stage,
      facts,
      cons_semiring=cons.semiring,
      cons_fold_template=cons.fold_template,
      cons_mul_spec=cons.mul_spec,
    )
    if info is None:
      continue
    if _buf_used_outside(stmts, p_uid, {prod.stmt_idx, c_idx}):
      continue

    orig_c, reassoc_c = _reassoc_cost_exprs(info)
    s_orig = _eval_static_cost(orig_c)
    s_reassoc = _eval_static_cost(reassoc_c)
    if s_orig is not None and s_reassoc is not None and s_reassoc >= s_orig:
      continue

    start_idx = prod.stmt_idx
    end_idx = c_idx + 1
    hoisted: list[Stmt] = []
    orig_body: list[Stmt] = []
    for k in range(start_idx, end_idx):
      st = stmts[k]
      if k == prod.stmt_idx or k == c_idx:
        orig_body.append(st)
      elif isinstance(st, Alloc) and st.var.uid == p_uid:
        orig_body.append(st)
      else:
        hoisted.append(st)

    reassoc_body = _build_reassoc_pair(
      info,
      cons.out_buf,
      cons.scale,
      None,
      None,
      None,
      None,
      None,
      owner,
      loc=cons.stmt.loc,
    )
    if s_orig is not None and s_reassoc is not None:
      return start_idx, end_idx, [*hoisted, *reassoc_body]
    cond = cmp("lt", reassoc_c, orig_c)
    return start_idx, end_idx, [*hoisted, If(cond, reassoc_body, orig_body)]
  return None


def _hoist_preserves_deps(
  stmts: list[Stmt],
  start_idx: int,
  end_idx: int,
  hoisted_indices: set[int],
  binfo: BufferInfo,
) -> bool:
  """Return True iff hoisting ``hoisted_indices`` ahead of non-hoisted statements in
  ``[start_idx, end_idx]`` preserves all SSA variable definitions (via ``ir.stmt_defs``)
  and alias-aware buffer RAW/WAR/WAW dependencies (via ``BufferInfo.may_alias``)."""
  inner_defs: set[int] = set()
  inner_writes: set[int] = set()
  inner_reads: set[int] = set()
  for idx_s in range(start_idx, end_idx + 1):
    st = stmts[idx_s]
    if idx_s not in hoisted_indices:
      for t in ir.walk_stmts([st]):
        inner_defs.update(v.uid for v in ir.stmt_defs(t))
      r, w = buffer_accesses([st])
      inner_reads.update(r)
      inner_writes.update(w)
    elif inner_defs or inner_writes or inner_reads:
      h_reads, h_writes = buffer_accesses([st])
      if (
        (inner_defs and uses([st], inner_defs))
        or binfo.may_alias(h_reads, inner_writes)
        or binfo.may_alias(h_writes, inner_reads | inner_writes)
      ):
        return False
  return True


def _reassociate_block(
  stmts: list[Stmt],
  facts: IndexFacts,
  binfo: BufferInfo,
  owner: Scope,
  changed_flag: list[bool] | None = None,
  removed_out: list[Stmt] | None = None,
  added_out: list[Stmt] | None = None,
) -> list[Stmt]:
  # First recurse into nested control flow (mutate sub-blocks in place so outer If/ForRange IDs stay stable)
  out_stmts: list[Stmt] = []
  for s in stmts:
    if isinstance(s, If):
      sub_ch = [False]
      new_then = _reassociate_block(s.then, facts.fork(), binfo, owner, sub_ch, removed_out, added_out)
      new_else = _reassociate_block(s.orelse, facts.fork(), binfo, owner, sub_ch, removed_out, added_out)
      if sub_ch[0]:
        if changed_flag is not None:
          changed_flag[0] = True
        s.then[:] = new_then
        s.orelse[:] = new_else
      out_stmts.append(s)
    elif isinstance(s, ir.ForRange):
      sub_ch = [False]
      new_body = _reassociate_block(s.body, facts.fork(), binfo, owner, sub_ch, removed_out, added_out)
      if sub_ch[0]:
        if changed_flag is not None:
          changed_flag[0] = True
        s.body[:] = new_body
      out_stmts.append(s)
    else:
      out_stmts.append(s)

  # Scan block for MLA attention absorption first (so K+V absorb together), then general semiring chains
  work = out_stmts
  changed = True
  while changed:
    changed = False
    f = facts.fork()
    contractions: dict[int, _BilinearContraction] = {}
    for idx, s in enumerate(work):
      f.record_stmt(s)
      if not isinstance(s, IndexMap):
        continue
      # 1. Try MLA attention absorption anchored at score contraction S (softmax + def-use nonlinearities)
      sc = _match_score_contraction(s, idx, f)
      if sc is not None:
        mla = _try_mla_absorb_at(work, idx, sc, f, binfo, owner, contractions)
        if mla is not None:
          lo, hi, repl = mla
          if removed_out is not None:
            removed_out.extend(work[lo:hi])
          if added_out is not None:
            added_out.extend(repl)
          work = work[:lo] + repl + work[hi:]
          changed = True
          if changed_flag is not None:
            changed_flag[0] = True
          break
      # 2. Try general 2-contraction semiring chain (LoRA, MLP, tropical, boolean, log-semiring)
      bc = _extract_bilinear(s, idx, f)
      if bc is not None:
        feeds_attn = sc is not None and (
          _match_softmax_chain(work, idx + 1, sc, f) is not None
          or _match_attention_chain_defuse(work, idx, sc.out_buf, sc.batch_shape, sc.m_dim, sc.n_dim, f) is not None
        )
        if not feeds_attn:
          gen = _try_general_chain_at(work, idx, bc, f, owner, contractions)
          if gen is not None:
            lo, hi, repl = gen
            if removed_out is not None:
              removed_out.extend(work[lo:hi])
            if added_out is not None:
              added_out.extend(repl)
            work = work[:lo] + repl + work[hi:]
            changed = True
            if changed_flag is not None:
              changed_flag[0] = True
            break
        contractions[bc.out_buf.uid] = bc
        continue
      # 3. Try fused-epilogue / multi-reduce MLA absorption (sigmoid, ReLU^2, tanh softcap, ALiBi, RoPE)
      if contractions:
        ep_mla = _try_epilogue_mla_absorb_at(work, idx, s, f, binfo, owner, contractions)
        if ep_mla is not None:
          lo, hi, repl = ep_mla
          if removed_out is not None:
            removed_out.extend(work[lo:hi])
          if added_out is not None:
            added_out.extend(repl)
          work = work[:lo] + repl + work[hi:]
          changed = True
          if changed_flag is not None:
            changed_flag[0] = True
          break
      # 4. Try vertically-fused 3D broadcast semiring chain (tropical min/+, max/+, boolean or/and)
      sem3 = _try_3d_semiring_chain_at(work, idx, s, f, owner)
      if sem3 is not None:
        lo, hi, repl = sem3
        if removed_out is not None:
          removed_out.extend(work[lo:hi])
        if added_out is not None:
          added_out.extend(repl)
        work = work[:lo] + repl + work[hi:]
        changed = True
        if changed_flag is not None:
          changed_flag[0] = True
        break
  return work


def reassociate_contractions(fn: ir.Function, options, ctx=None) -> None:
  """Law 3 pass: cost-model-driven contraction reassociation & MLA weight absorption."""
  if not options.fusion:
    return
  facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
  binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
  changed_flag = [False]
  removed_stmts: list[Stmt] = []
  added_stmts: list[Stmt] = []
  fn.body = _reassociate_block(
    fn.body,
    facts,
    binfo,
    fn.scope,
    changed_flag,
    removed_stmts if ctx is not None else None,
    added_stmts if ctx is not None else None,
  )
  if changed_flag[0] and ctx is not None:
    if removed_stmts or added_stmts:
      ctx.notify_block_changed(removed=removed_stmts, added=added_stmts)
    else:
      ctx.notify_block_changed()


__all__ = ["reassociate_contractions"]
