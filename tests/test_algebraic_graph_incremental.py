"""Tests for true O(deg) incremental AlgebraicGraphState patching, CallNode,
BoundaryProfile, and sound classify_call_boundary (#762 Phase 2A)."""

from __future__ import annotations

import numpy as np

import parakeet as par
from parakeet.frontend.elab import Options
from parakeet.ndtypes import BufType, Float32, Float64, Int64
from parakeet.syntax import ir, ops
from parakeet.transforms import algebraic_rewrites, fusion, pipeline, simplify
from parakeet.transforms.algebraic_graph import (
  AlgebraicGraphState,
  BoundaryAction,
  BoundaryProfile,
  CallNode,
  EqualReduction,
  Extent,
  FrontierPort,
  MapExpr,
  Normalized,
  ReduceExpr,
  Separable,
  SharedInputs,
  classify_call_boundary,
  compute_boundary_profile,
  lift_algebraic_graph,
)
from parakeet.transforms.analysis_context import (
  AnalysisContext,
  _default_graph_io,
  _diff_algebraic_graph,
  snapshot_block,
)


# ---------------------------------------------------------------------------
# Helpers for synthetic IR graphs
# ---------------------------------------------------------------------------


def _make_map_stmt(
  out_buf: ir.Var,
  n: ir.Var,
  src_buf: ir.Var,
  fn_scope: ir.Scope,
  *,
  op: str = "add",
  const_val: float = 1.0,
  elt=Float32,
  unary_op: str | None = None,
) -> ir.IndexMap:
  i = ir.Var("i", Int64)
  xv = ir.Var("xv", elt)
  res = ir.Var("rv", elt)
  sc = ir.Scope("loop", fn_scope)
  if unary_op is not None:
    expr = ops.prim(unary_op, (xv,), elt)
  else:
    expr = ops.prim(op, (xv, ir.Const(const_val, elt)), elt)
  body = [
    ir.Assign(xv, ir.Load(src_buf, i)),
    ir.Assign(res, expr),
    ir.Store(out_buf, i, res),
    ir.ReleaseScope(sc),
  ]
  return ir.IndexMap((n,), (i,), body, sc, parallel=True)


def _make_scalar_reduce_stmt(
  res_var: ir.Var,
  n: ir.Var,
  src_buf: ir.Var,
  fn_scope: ir.Scope,
  *,
  op: str = "add",
  elt=Float32,
  custom_por: bool = False,
) -> ir.IndexReduce:
  i = ir.Var("ri", Int64)
  xv = ir.Var("rx", elt)
  a = ir.Var("ra", elt)
  b = ir.Var("rb", elt)
  sc = ir.Scope("loop", fn_scope)
  if custom_por:
    t1 = ir.Var("t1", elt)
    t2 = ir.Var("t2", elt)
    t3 = ir.Var("t3", elt)
    combine = [
      ir.Assign(t1, ops.prim("add", (a, b), elt)),
      ir.Assign(t2, ops.prim("mul", (a, b), elt)),
      ir.Assign(t3, ops.prim("add", (t1, t2), elt)),
    ]
    fold = ir.Fold(res_var, xv, a, b, combine, t3, ir.Const(0.0, elt), "structured", None)
  else:
    init_v = 0.0 if op == "add" else (1.0 if op == "mul" else float("-inf"))
    fold = ir.Fold(res_var, xv, a, b, [], ops.prim(op, (a, b), elt), ir.Const(init_v, elt), op, None)
  return ir.IndexReduce((n,), (i,), [ir.Assign(xv, ir.Load(src_buf, i))], [fold], sc, fn_scope, parallel=True)


def _make_two_branch_fn() -> tuple[ir.Function, dict[str, object]]:
  """Two independent pipelines A and B in one function for testing isolated O(deg) patching."""
  fn_scope = ir.Scope("function")
  n = ir.Var("n", Int64)
  m = ir.Var("m", Int64)
  x_buf = ir.Var("x", BufType(Float32))
  y_buf = ir.Var("y", BufType(Float32))
  x_off = ir.Var("x_off", Int64)
  y_off = ir.Var("y_off", Int64)

  t_a = ir.Var("t_a", BufType(Float32))
  out_a = ir.Var("out_a", BufType(Float32))
  out_b = ir.Var("out_b", BufType(Float32))
  fn_scope.owned.extend([t_a, out_a, out_b])

  alloc_ta = ir.Alloc(t_a, n, False)
  map_a1 = _make_map_stmt(t_a, n, x_buf, fn_scope, op="add", const_val=1.0)
  alloc_oa = ir.Alloc(out_a, n, False)
  map_a2 = _make_map_stmt(out_a, n, t_a, fn_scope, op="mul", const_val=2.0)

  alloc_ob = ir.Alloc(out_b, m, False)
  map_b = _make_map_stmt(out_b, m, y_buf, fn_scope, op="add", const_val=5.0)

  fn = ir.Function(
    name="two_branch",
    params=[
      ir.ArrayParam(x_buf, x_off, (n,), None),
      ir.ArrayParam(y_buf, y_off, (m,), None),
    ],
    body=[alloc_ta, map_a1, alloc_oa, map_a2, alloc_ob, map_b],
    results=[
      ir.ArrayResult(out_a, ops.ZERO, (n,), (ops.ONE,), Float32),
      ir.ArrayResult(out_b, ops.ZERO, (m,), (ops.ONE,), Float32),
    ],
    scope=fn_scope,
  )
  return fn, {
    "fn_scope": fn_scope,
    "n": n,
    "m": m,
    "x_buf": x_buf,
    "y_buf": y_buf,
    "t_a": t_a,
    "out_a": out_a,
    "out_b": out_b,
    "alloc_ta": alloc_ta,
    "map_a1": map_a1,
    "alloc_oa": alloc_oa,
    "map_a2": map_a2,
    "alloc_ob": alloc_ob,
    "map_b": map_b,
  }


# ---------------------------------------------------------------------------
# 1. Incremental statement insert, delete, replace, and fusion patching
# ---------------------------------------------------------------------------


def test_incremental_insert_delete_replace_and_fusion_patching():
  fn, refs = _make_two_branch_fn()
  ctx = AnalysisContext(fn)

  # Initial full build
  g0 = ctx.algebraic_graph
  assert ctx.stats["full_rebuilds"] == 1
  assert ctx.stats["incremental_patches"] == 0
  assert "out_0" in g0.nodes and "out_1" in g0.nodes
  node_b_orig = g0.nodes["out_1"]
  ctx.verify_against_fresh(fn, after_pass="initial")

  # 1. INSERT a new top-level reduction statement in branch A (does not touch branch B)
  r_extra = ir.Var("r_extra", Float32)
  red_stmt = _make_scalar_reduce_stmt(r_extra, refs["n"], refs["x_buf"], refs["fn_scope"], op="add")  # type: ignore[arg-type]
  fn.body.insert(2, red_stmt)
  ctx.notify_block_changed(added=[red_stmt])

  g1 = ctx.algebraic_graph
  assert ctx.stats["full_rebuilds"] == 1
  assert ctx.stats["incremental_patches"] == 1
  assert any(isinstance(n, ReduceExpr) for n in g1.nodes.values())
  # Untouched branch B kept its exact AlgExpr instance!
  assert g1.nodes["out_1"] is node_b_orig
  ctx.verify_against_fresh(fn, after_pass="insert")

  # 2. INSERT a second reduction sharing `x` -> incremental SharedInputs index fires!
  r_extra2 = ir.Var("r_extra2", Float32)
  red_stmt2 = _make_scalar_reduce_stmt(r_extra2, refs["n"], refs["x_buf"], refs["fn_scope"], op="mul")  # type: ignore[arg-type]
  fn.body.insert(3, red_stmt2)
  ctx.notify_block_changed(added=[red_stmt2])

  g2 = ctx.algebraic_graph
  assert ctx.stats["full_rebuilds"] == 1
  assert ctx.stats["incremental_patches"] == 2
  shared_rels = [r for r in g2.relations if isinstance(r, SharedInputs)]
  assert len(shared_rels) == 1
  assert g2.nodes["out_1"] is node_b_orig
  ctx.verify_against_fresh(fn, after_pass="insert_shared")

  # 3. DELETE the first extra reduction -> incremental SharedInputs index cleans up!
  fn.body.remove(red_stmt)
  ctx.notify_block_changed(removed=[red_stmt])

  g3 = ctx.algebraic_graph
  assert ctx.stats["full_rebuilds"] == 1
  assert ctx.stats["incremental_patches"] == 3
  assert not [r for r in g3.relations if isinstance(r, SharedInputs)]
  assert g3.nodes["out_1"] is node_b_orig
  ctx.verify_against_fresh(fn, after_pass="delete")

  # 4. REPLACE red_stmt2 with a fused statement (delete + insert in one delta)
  r_extra3 = ir.Var("r_extra3", Float32)
  red_stmt3 = _make_scalar_reduce_stmt(r_extra3, refs["n"], refs["x_buf"], refs["fn_scope"], custom_por=True)  # type: ignore[arg-type]
  pos = fn.body.index(red_stmt2)
  fn.body[pos] = red_stmt3
  ctx.notify_block_changed(removed=[red_stmt2], added=[red_stmt3])

  g4 = ctx.algebraic_graph
  assert ctx.stats["full_rebuilds"] == 1
  assert ctx.stats["incremental_patches"] == 4
  reds = [n for n in g4.nodes.values() if isinstance(n, ReduceExpr)]
  assert len(reds) == 1 and reds[0].law is not None and reds[0].law.associative and reds[0].law.commutative
  assert g4.nodes["out_1"] is node_b_orig
  ctx.verify_against_fresh(fn, after_pass="replace")

  # 5. FUSION: fuse map_a1 + map_a2 into a single fused map_a_fused and drop alloc_ta!
  fn.body.remove(red_stmt3)
  fused_a = _make_map_stmt(refs["out_a"], refs["n"], refs["x_buf"], refs["fn_scope"], op="mul", const_val=2.0)  # type: ignore[arg-type]
  old_a1, old_a2, old_alloc = refs["map_a1"], refs["map_a2"], refs["alloc_ta"]
  fn.body.remove(old_alloc)  # type: ignore[arg-type]
  fn.body.remove(old_a1)  # type: ignore[arg-type]
  idx_a2 = fn.body.index(old_a2)  # type: ignore[arg-type]
  fn.body[idx_a2] = fused_a
  ctx.notify_block_changed(removed=[red_stmt3, old_alloc, old_a1, old_a2], added=[fused_a])  # type: ignore[list-item]

  g5 = ctx.algebraic_graph
  assert ctx.stats["full_rebuilds"] == 1
  assert ctx.stats["incremental_patches"] == 5
  assert g5.nodes["out_1"] is node_b_orig
  assert len([n for n in g5.nodes.values() if isinstance(n, MapExpr)]) == 2
  ctx.verify_against_fresh(fn, after_pass="fusion")


def test_incremental_relations_equal_reduction_normalized_and_separable():
  """Verify incremental EqualReduction, Normalized, and Separable index updates match fresh builds."""
  from parakeet.transforms.algebraic_properties import _elaborate_no_jit

  def fn_norm_and_eq(X, u, v):
    a = X.sum(axis=0)
    b = X.sum(axis=1)
    p = X / b[:, None]
    outer = u[:, None] * v[None, :]
    return a.sum(), b.sum(), p, outer

  X = np.ones((6, 8), dtype=np.float64)
  u = np.ones(6, dtype=np.float64)
  v = np.ones(8, dtype=np.float64)
  el, _, _ = _elaborate_no_jit(fn_norm_and_eq, (X, u, v), {})
  ir_fn = el.function
  ctx = AnalysisContext(ir_fn)

  g0 = ctx.algebraic_graph
  assert any(isinstance(r, EqualReduction) for r in g0.relations)
  assert any(isinstance(r, Normalized) for r in g0.relations)
  assert any(isinstance(r, Separable) for r in g0.relations)
  ctx.verify_against_fresh(ir_fn, after_pass="initial_relations")

  # Delete a dead-style extra statement and run simplify + fusion + algebraic_rewrites incrementally
  snap = snapshot_block(ir_fn.body)
  extra_v = ir.Var("dead_tmp", Float64)
  extra_s = ir.Assign(extra_v, ir.Const(3.14, Float64))
  ir_fn.body.insert(0, extra_s)
  ctx.notify_block_diff(snap)
  _ = ctx.algebraic_graph
  assert ctx.stats["incremental_patches"] >= 1
  assert ctx.stats["full_rebuilds"] == 1
  ctx.verify_against_fresh(ir_fn, after_pass="after_extra_insert")

  simplify.dead_code(ir_fn, Options(), ctx=ctx)
  _ = ctx.algebraic_graph
  assert ctx.stats["incremental_patches"] >= 2
  assert ctx.stats["full_rebuilds"] == 1
  ctx.verify_against_fresh(ir_fn, after_pass="after_dead_code")


def test_multipass_pipeline_incremental_patching_with_verify_analysis(monkeypatch):
  """Multi-pass pipeline across simplify, algebraic_rewrites, and fusion uses incremental
  patches (incremental_patches > 0) and passes PARAKEET_VERIFY_ANALYSIS=1 with 0 diffs."""
  monkeypatch.setenv("PARAKEET_VERIFY_ANALYSIS", "1")
  rng = np.random.default_rng(762)
  A = rng.standard_normal((16, 8)).astype(np.float64)
  B = rng.standard_normal((8, 12)).astype(np.float64)

  @par.jit
  def fused_pipeline(a, b):
    t = a * 2.0 + 1.0
    y = t @ b
    r0 = y.sum(axis=0)
    r1 = y.sum(axis=1)
    return r0.sum() + r1.sum()

  captured: list[dict[str, int]] = []
  orig_run = pipeline.run

  def spy(ir_fn, options, trace=None):
    orig_run(ir_fn, options, trace=trace)
    st = getattr(ir_fn, "_analysis_stats", None)
    if st is not None:
      captured.append(dict(st))

  monkeypatch.setattr(pipeline, "run", spy)
  with par.options(backend="c", blas=False, skip_transforms=("ssa ir",)):
    got = fused_pipeline(A, B)

  ref = (((A * 2.0 + 1.0) @ B).sum(axis=0).sum()) + (((A * 2.0 + 1.0) @ B).sum(axis=1).sum())
  np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)
  assert captured
  stats = captured[-1]
  assert stats["verifications"] > 0
  assert stats["incremental_patches"] > 0


# ---------------------------------------------------------------------------
# 2. Hierarchical CallNode, BoundaryProfile, and classify_call_boundary
# ---------------------------------------------------------------------------


def _build_sub_and_caller(
  *,
  sub_kind: str,
  caller_before: str | None = None,
  caller_after: str | None = None,
) -> tuple[ir.Function, ir.Function, CallNode, BoundaryProfile]:
  """Construct a synthetic ``(caller_fn, sub_fn, call_node, boundary_profile)`` pair."""
  sub_scope = ir.Scope("sub")
  sn = ir.Var("sn", Int64)
  sx_buf = ir.Var("sx", BufType(Float32))
  sx_off = ir.Var("sx_off", Int64)
  sdead_buf = ir.Var("sdead", BufType(Float32))
  sdead_off = ir.Var("sdead_off", Int64)

  sub_params: list[ir.Var | ir.ArrayParam] = [
    ir.ArrayParam(sx_buf, sx_off, (sn,), None),
    ir.ArrayParam(sdead_buf, sdead_off, (sn,), None),
  ]
  sub_body: list[ir.Stmt] = []
  sub_results: list[ir.Var | ir.ArrayResult] = []
  out_is_scalar = False

  if sub_kind == "map_add":
    sout = ir.Var("sout", BufType(Float32))
    sub_scope.owned.append(sout)
    sub_body = [
      ir.Alloc(sout, sn, False),
      _make_map_stmt(sout, sn, sx_buf, sub_scope, op="add", const_val=1.0),
    ]
    sub_results = [ir.ArrayResult(sout, ops.ZERO, (sn,), (ops.ONE,), Float32)]
  elif sub_kind == "map_exp":
    sout = ir.Var("sout", BufType(Float32))
    sub_scope.owned.append(sout)
    sub_body = [
      ir.Alloc(sout, sn, False),
      _make_map_stmt(sout, sn, sx_buf, sub_scope, unary_op="exp"),
    ]
    sub_results = [ir.ArrayResult(sout, ops.ZERO, (sn,), (ops.ONE,), Float32)]
  elif sub_kind == "reduce_sum":
    sres = ir.Var("sres", Float32)
    sub_body = [_make_scalar_reduce_stmt(sres, sn, sx_buf, sub_scope, op="add")]
    sub_results = [sres]
    out_is_scalar = True
  elif sub_kind == "reduce_por":
    # 2D -> 1D row reduction with custom user-defined associative+commutative combiner a + b + a * b
    sm = ir.Var("sm", Int64)
    sub_params = [
      ir.ArrayParam(sx_buf, sx_off, (sn, sm), None),
      ir.ArrayParam(sdead_buf, sdead_off, (sn,), None),
    ]
    sout = ir.Var("sout", BufType(Float32))
    sub_scope.owned.append(sout)
    i_r, j_r = ir.Var("ir", Int64), ir.Var("jr", Int64)
    a_r, b_r, r_res = ir.Var("ar", Float32), ir.Var("br", Float32), ir.Var("rr", Float32)
    t1, t2, t3 = ir.Var("t1", Float32), ir.Var("t2", Float32), ir.Var("t3", Float32)
    sc_m = ir.Scope("loop", sub_scope)
    sc_r = ir.Scope("loop", sc_m)
    combine = [
      ir.Assign(t1, ops.prim("add", (a_r, b_r), Float32)),
      ir.Assign(t2, ops.prim("mul", (a_r, b_r), Float32)),
      ir.Assign(t3, ops.prim("add", (t1, t2), Float32)),
    ]
    red_in = ir.IndexReduce(
      (sm,),
      (j_r,),
      [],
      [
        ir.Fold(
          r_res,
          ir.Load(sx_buf, ops.iadd(ops.imul(i_r, sm), j_r)),
          a_r,
          b_r,
          combine,
          t3,
          ir.Const(0.0, Float32),
          "structured",
          None,
        )
      ],
      sc_r,
      sc_m,
    )
    map_r = ir.IndexMap((sn,), (i_r,), [red_in, ir.Store(sout, i_r, r_res), ir.ReleaseScope(sc_m)], sc_m)
    sub_body = [ir.Alloc(sout, sn, False), map_r]
    sub_results = [ir.ArrayResult(sout, ops.ZERO, (sn,), (ops.ONE,), Float32)]
  elif sub_kind == "mutating":
    sub_params[0] = ir.ArrayParam(sx_buf, sx_off, (sn,), None, writes=True)
    sub_body = [_make_map_stmt(sx_buf, sn, sx_buf, sub_scope, op="add", const_val=1.0)]
    sub_results = [ir.ArrayResult(sx_buf, ops.ZERO, (sn,), (ops.ONE,), Float32)]
  elif sub_kind == "normalized_2d":
    sm = ir.Var("sm", Int64)
    sub_params = [
      ir.ArrayParam(sx_buf, sx_off, (sn, sm), None),
      ir.ArrayParam(sdead_buf, sdead_off, (sn,), None),
    ]
    row_sum = ir.Var("row_sum", BufType(Float32))
    sout = ir.Var("sout", BufType(Float32))
    sub_scope.owned.extend([row_sum, sout])
    i_r, j_r = ir.Var("ir", Int64), ir.Var("jr", Int64)
    a_r, b_r, r_res = ir.Var("ar", Float32), ir.Var("br", Float32), ir.Var("rr", Float32)
    sc_m = ir.Scope("loop", sub_scope)
    sc_r = ir.Scope("loop", sc_m)
    red_in = ir.IndexReduce(
      (sm,),
      (j_r,),
      [],
      [
        ir.Fold(
          r_res,
          ir.Load(sx_buf, ops.iadd(ops.imul(i_r, sm), j_r)),
          a_r,
          b_r,
          [],
          ops.prim("add", (a_r, b_r), Float32),
          ir.Const(0.0, Float32),
          "add",
          None,
        )
      ],
      sc_r,
      sc_m,
    )
    map_r = ir.IndexMap((sn,), (i_r,), [red_in, ir.Store(row_sum, i_r, r_res), ir.ReleaseScope(sc_m)], sc_m)
    i_d, j_d = ir.Var("id", Int64), ir.Var("jd", Int64)
    sc_d = ir.Scope("loop", sub_scope)
    div_val = ops.prim(
      "div",
      (ir.Load(sx_buf, ops.iadd(ops.imul(i_d, sm), j_d)), ir.Load(row_sum, i_d)),
      Float32,
    )
    map_d = ir.IndexMap(
      (sn, sm),
      (i_d, j_d),
      [ir.Store(sout, ops.iadd(ops.imul(i_d, sm), j_d), div_val), ir.ReleaseScope(sc_d)],
      sc_d,
    )
    sub_body = [ir.Alloc(row_sum, sn, False), map_r, ir.Alloc(sout, ops.imul(sn, sm), False), map_d]
    sub_results = [ir.ArrayResult(sout, ops.ZERO, (sn, sm), (sm, ops.ONE), Float32)]
  else:
    raise ValueError(sub_kind)

  sub_fn = ir.Function(f"sub_{sub_kind}", sub_params, sub_body, sub_results, sub_scope)

  # Build caller calling sub_fn via CallSub
  c_scope = ir.Scope("function")
  cn = ir.Var("cn", Int64)
  cx = ir.Var("cx", BufType(Float32))
  cx_off = ir.Var("cx_off", Int64)
  cdead = ir.Var("cdead", BufType(Float32))
  cdead_off = ir.Var("cdead_off", Int64)
  c_body: list[ir.Stmt] = []

  call_in_buf = cx
  if caller_before == "map":
    pre_buf = ir.Var("pre", BufType(Float32))
    c_scope.owned.append(pre_buf)
    c_body.append(ir.Alloc(pre_buf, cn, False))
    c_body.append(_make_map_stmt(pre_buf, cn, cx, c_scope, op="mul", const_val=3.0))
    call_in_buf = pre_buf
  elif caller_before == "filter":
    filt_out = ir.Var("flt_out", BufType(Int64))
    filt_cnt = ir.Var("flt_cnt", Int64)
    fi = ir.Var("fi", Int64)
    fsc = ir.Scope("loop", c_scope)
    c_scope.owned.append(filt_out)
    c_body.append(
      ir.IndexFilter(
        cn,
        fi,
        [],
        ops.cmp("gt", ir.Load(cx, fi), ir.Const(0.0, Float32)),
        filt_out,
        filt_cnt,
        fsc,
      )
    )
    call_in_buf = filt_out

  if out_is_scalar:
    call_out = ir.Var("call_out", Float32)
  else:
    call_out = ir.Var("call_out", BufType(Float32))
    c_scope.owned.append(call_out)
  c_body.append(ir.CallSub(0, (call_in_buf, cdead), (call_out,)))

  if caller_after is None:
    c_res = [call_out] if out_is_scalar else [ir.ArrayResult(call_out, ops.ZERO, (cn,), (ops.ONE,), Float32)]
  elif caller_after == "map_scale":
    post_buf = ir.Var("post", BufType(Float32))
    c_scope.owned.append(post_buf)
    c_body.append(ir.Alloc(post_buf, cn, False))
    c_body.append(_make_map_stmt(post_buf, cn, call_out, c_scope, op="mul", const_val=2.0))
    c_res = [ir.ArrayResult(post_buf, ops.ZERO, (cn,), (ops.ONE,), Float32)]
  elif caller_after == "map_log":
    post_buf = ir.Var("post", BufType(Float32))
    c_scope.owned.append(post_buf)
    c_body.append(ir.Alloc(post_buf, cn, False))
    c_body.append(_make_map_stmt(post_buf, cn, call_out, c_scope, unary_op="log"))
    c_res = [ir.ArrayResult(post_buf, ops.ZERO, (cn,), (ops.ONE,), Float32)]
  elif caller_after == "reduce_sum":
    r_out = ir.Var("r_out", Float32)
    c_body.append(_make_scalar_reduce_stmt(r_out, cn, call_out, c_scope, op="add"))
    c_res = [r_out]
  elif caller_after == "reduce_mul":
    r_out = ir.Var("r_out", Float32)
    c_body.append(_make_scalar_reduce_stmt(r_out, cn, call_out, c_scope, op="mul"))
    c_res = [r_out]
  elif caller_after == "reduce_por":
    r_out = ir.Var("r_out", Float32)
    c_body.append(_make_scalar_reduce_stmt(r_out, cn, call_out, c_scope, custom_por=True))
    c_res = [r_out]
  else:
    raise ValueError(caller_after)

  caller_fn = ir.Function(
    f"caller_{sub_kind}",
    [ir.ArrayParam(cx, cx_off, (cn,), None), ir.ArrayParam(cdead, cdead_off, (cn,), None)],
    c_body,
    c_res,
    c_scope,
    subfunctions=[sub_fn],
  )
  leaves, out_paths = _default_graph_io(caller_fn)
  caller_graph = lift_algebraic_graph(caller_fn, leaves, out_paths)
  call_nodes = [n for n in caller_graph.nodes.values() if isinstance(n, CallNode)]
  assert len(call_nodes) == 1
  cnode = call_nodes[0]
  assert cnode.profile is not None
  return caller_fn, sub_fn, cnode, cnode.profile


def test_call_node_and_boundary_profile_structure():
  caller_fn, sub_fn, cnode, profile = _build_sub_and_caller(sub_kind="map_add")
  assert isinstance(cnode, CallNode)
  assert cnode.sub_idx == 0
  assert cnode.pure is True
  assert isinstance(profile, BoundaryProfile)

  # EntryFrontier: param 0 enters pure fusible Map; param 1 is unused with empty LiveFields
  assert len(profile.entry_frontier) == 2
  ep0, ep1 = profile.entry_frontier
  assert isinstance(ep0, FrontierPort) and ep0.direction == "entry"
  assert ep0.role == "map" and ep0.fusible and ep0.peelable and ep0.live
  assert ep1.role == "unused" and not ep1.live and ep1.live_fields == frozenset()
  assert profile.live_fields[0] and not profile.live_fields[1]
  assert profile.live_param_indices == frozenset({0})

  # ExitFrontier: return 0 is a single-use peelable Map
  assert len(profile.exit_frontier) == 1
  xp0 = profile.exit_frontier[0]
  assert xp0.direction == "exit" and xp0.role == "map" and xp0.single_use and xp0.peelable

  # AlgebraicSignature attached & pure
  assert profile.algebraic_signature.pure is True
  assert profile.algebraic_signature.mutates_inputs is False

  # Mutating subfunction reports mutated entry port & impure signature
  _, _, c_mut, p_mut = _build_sub_and_caller(sub_kind="mutating")
  assert c_mut.pure is False
  assert p_mut.entry_frontier[0].role == "mutated"
  assert p_mut.entry_frontier[0].mutated is True
  assert p_mut.entry_frontier[0].fusible is False
  assert p_mut.algebraic_signature.mutates_inputs is True

  # Normalized exit subfunction reports role="normalized" & is_normalized=True
  _, sub_norm, _, p_norm = _build_sub_and_caller(sub_kind="normalized_2d")
  assert p_norm.exit_frontier[0].is_normalized is True
  assert p_norm.exit_frontier[0].role == "normalized"
  assert compute_boundary_profile(sub_norm) == p_norm


def test_classify_call_boundary_all_four_actions():
  # 1. INERT: raw input -> CallNode -> direct return (no matching entry/exit rewrite rule)
  caller_inert, _, c_inert, p_inert = _build_sub_and_caller(sub_kind="map_add")
  leaves, outs = _default_graph_io(caller_inert)
  g_inert = lift_algebraic_graph(caller_inert, leaves, outs)
  assert classify_call_boundary(g_inert, c_inert, p_inert) == BoundaryAction.INERT
  assert classify_call_boundary(g_inert, c_inert, p_inert) == "inert"

  # Impure / mutating subfunction is always INERT even with surrounding maps
  caller_mut, _, c_mut, p_mut = _build_sub_and_caller(
    sub_kind="mutating", caller_before="map", caller_after="map_scale"
  )
  leaves_m, outs_m = _default_graph_io(caller_mut)
  g_mut = lift_algebraic_graph(caller_mut, leaves_m, outs_m)
  assert classify_call_boundary(g_mut, c_mut, p_mut) == BoundaryAction.INERT

  # 2. PEEL_ENTRY: caller Map -> fusible Map entry, and caller Filter -> Reduce entry
  caller_pe1, _, c_pe1, p_pe1 = _build_sub_and_caller(sub_kind="map_add", caller_before="map")
  l_pe1, o_pe1 = _default_graph_io(caller_pe1)
  assert classify_call_boundary(lift_algebraic_graph(caller_pe1, l_pe1, o_pe1), c_pe1, p_pe1) == "peel_entry"

  caller_pe2, _, c_pe2, p_pe2 = _build_sub_and_caller(sub_kind="reduce_sum", caller_before="filter")
  l_pe2, o_pe2 = _default_graph_io(caller_pe2)
  assert (
    classify_call_boundary(lift_algebraic_graph(caller_pe2, l_pe2, o_pe2), c_pe2, p_pe2) == BoundaryAction.PEEL_ENTRY
  )

  # 3. PEEL_EXIT: single-use peelable Map exit -> caller Map or Reduce consumer
  caller_px1, _, c_px1, p_px1 = _build_sub_and_caller(sub_kind="map_add", caller_after="map_scale")
  l_px1, o_px1 = _default_graph_io(caller_px1)
  assert classify_call_boundary(lift_algebraic_graph(caller_px1, l_px1, o_px1), c_px1, p_px1) == "peel_exit"

  caller_px2, _, c_px2, p_px2 = _build_sub_and_caller(sub_kind="map_add", caller_after="reduce_sum")
  l_px2, o_px2 = _default_graph_io(caller_px2)
  assert (
    classify_call_boundary(lift_algebraic_graph(caller_px2, l_px2, o_px2), c_px2, p_px2) == BoundaryAction.PEEL_EXIT
  )

  # 4. INLINE_CANCEL:
  # 4a. Dual inferred homomorphisms across boundary: exp (add -> mul) into log (mul -> add)
  caller_ic1, _, c_ic1, p_ic1 = _build_sub_and_caller(sub_kind="map_exp", caller_after="map_log")
  l_ic1, o_ic1 = _default_graph_io(caller_ic1)
  assert ("add", "mul") in p_ic1.exit_frontier[0].homomorphisms
  assert classify_call_boundary(lift_algebraic_graph(caller_ic1, l_ic1, o_ic1), c_ic1, p_ic1) == "inline_cancel"

  # 4b. Homomorphism pushdown: exp (add -> mul) into mul reduction (prod(exp(x)) == exp(sum(x)))
  caller_ic2, _, c_ic2, p_ic2 = _build_sub_and_caller(sub_kind="map_exp", caller_after="reduce_mul")
  l_ic2, o_ic2 = _default_graph_io(caller_ic2)
  assert (
    classify_call_boundary(lift_algebraic_graph(caller_ic2, l_ic2, o_ic2), c_ic2, p_ic2) == BoundaryAction.INLINE_CANCEL
  )

  # 4c. Normalized exit (row-normalized tensor) into Reduce or log consumer
  caller_ic3, _, c_ic3, p_ic3 = _build_sub_and_caller(sub_kind="normalized_2d", caller_after="reduce_sum")
  l_ic3, o_ic3 = _default_graph_io(caller_ic3)
  assert (
    classify_call_boundary(lift_algebraic_graph(caller_ic3, l_ic3, o_ic3), c_ic3, p_ic3) == BoundaryAction.INLINE_CANCEL
  )

  # 4d. Custom user-defined associative+commutative combiner (a + b + a * b, NO hardcoded op list!)
  caller_ic4, _, c_ic4, p_ic4 = _build_sub_and_caller(sub_kind="reduce_por", caller_after="reduce_por")
  l_ic4, o_ic4 = _default_graph_io(caller_ic4)
  assert p_ic4.exit_frontier[0].combiner_laws
  assert p_ic4.exit_frontier[0].combiner_laws[0].associative
  assert p_ic4.exit_frontier[0].combiner_laws[0].commutative
  assert (
    classify_call_boundary(lift_algebraic_graph(caller_ic4, l_ic4, o_ic4), c_ic4, p_ic4) == BoundaryAction.INLINE_CANCEL
  )


def test_state_patch_matches_fresh_on_call_node_edit():
  """Verify AlgebraicGraphState incremental patching works cleanly with CallNode present."""
  caller_fn, _, _, _ = _build_sub_and_caller(sub_kind="map_add", caller_after="map_scale")
  leaves, outs = _default_graph_io(caller_fn)
  state = AlgebraicGraphState.build(caller_fn, leaves, outs)
  g0 = state.to_graph()
  assert any(isinstance(n, CallNode) for n in g0.nodes.values())

  # Append an independent reduction and patch incrementally
  n_var = caller_fn.params[0].shape[0]  # type: ignore[union-attr]
  x_buf = caller_fn.params[0].buf  # type: ignore[union-attr]
  r_v = ir.Var("r_post", Float32)
  r_st = _make_scalar_reduce_stmt(r_v, n_var, x_buf, caller_fn.scope, op="add")
  caller_fn.body.append(r_st)
  ok, n_relifted = state.patch_stmts(added=[r_st])
  assert ok and n_relifted == 1
  g_inc = state.to_graph()
  g_fresh = lift_algebraic_graph(caller_fn, leaves, outs)
  assert _diff_algebraic_graph(g_inc, g_fresh) is None


def test_relift_changed_callee_refreshes_boundary_profile_and_multiple_callers():
  """#795: Callee edits invalidate cached BoundaryProfiles in both directions and across multiple callers."""
  fn, sub, _, _ = _build_sub_and_caller(sub_kind="map_exp")
  leaves, outs = _default_graph_io(fn)
  state = AlgebraicGraphState.build(fn, leaves, outs)
  call = next(s for s in fn.body if isinstance(s, ir.CallSub))
  p = sub.params[0]
  assert isinstance(p, ir.ArrayParam)

  # Forward edit: map_exp -> map_add (drops exp's ("add", "mul") homomorphism)
  sub.body[1] = _make_map_stmt(sub.results[0].buf, p.shape[0], p.buf, sub.scope, op="add", const_val=1.0)
  ok, n_relifted = state.patch_stmts(modified=[call])
  assert ok and n_relifted >= 1
  assert state.to_graph() == lift_algebraic_graph(fn, leaves, outs)

  # Reverse edit: map_add -> map_exp (restores ("add", "mul") homomorphism even without explicit `modified`)
  sub.body[1] = _make_map_stmt(sub.results[0].buf, p.shape[0], p.buf, sub.scope, op="exp")
  ok2, n_relifted2 = state.patch_stmts()
  assert ok2 and n_relifted2 >= 1
  assert state.to_graph() == lift_algebraic_graph(fn, leaves, outs)

  # Multiple callers of the same edited callee must both update even if only one caller is marked modified.
  n_var = fn.params[0].shape[0]  # type: ignore[union-attr]
  x_buf = fn.params[0].buf  # type: ignore[union-attr]
  y2 = ir.Var("y2", BufType(Float32))
  call2 = ir.CallSub(0, (x_buf, n_var), (y2,))
  fn.body.append(call2)
  assert state.patch_stmts(added=[call2])[0]
  assert state.to_graph() == lift_algebraic_graph(fn, leaves, outs)

  sub.body[1] = _make_map_stmt(sub.results[0].buf, p.shape[0], p.buf, sub.scope, op="add", const_val=2.0)
  ok3, n_relifted3 = state.patch_stmts(modified=[call])
  assert ok3 and n_relifted3 >= 2
  assert state.to_graph() == lift_algebraic_graph(fn, leaves, outs)


def test_shared_default_graph_io_and_result_uids_consolidation():
  """#805: Consolidated _default_graph_io and _collect_fn_result_uids share single definitions."""
  from parakeet.ssa import ir as ssa
  from parakeet.ssa import passes as ssa_passes
  from parakeet.ssa import simplify as ssa_simplify
  from parakeet.transforms import algebraic_graph as ag
  from parakeet.transforms import analysis_context as ac

  assert ac._default_graph_io is ag._default_graph_io
  assert ssa_simplify._collect_fn_result_uids is ssa_passes._collect_fn_result_uids

  # Exercise aliased ArrayResult, scalar result, and descriptor-only (offset/shape/stride) Val uses.
  buf = ssa.Val("b", ssa.TensorType(Float32, ()))
  off = ssa.Val("off", Int64)
  dim = ssa.Val("dim", Int64)
  st = ssa.Val("st", Int64)
  sc = ssa.Val("sc", Float32)
  fn = ssa.Function(
    "res_uids_check",
    [buf, off, dim, st, sc],
    [],
    [ir.ArrayResult(buf, off, (dim,), (st,), Float32), sc],
  )
  assert ssa_passes._collect_fn_result_uids(fn) == {buf.uid, off.uid, dim.uid, st.uid, sc.uid}
