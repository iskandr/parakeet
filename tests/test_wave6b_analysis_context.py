"""Wave 6 Phase 6B tests: Shared Incremental AnalysisContext & Verifier Mode (#253)."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import parakeet as par
from parakeet.errors import InternalError
from parakeet.frontend.elab import Options
from parakeet.ndtypes import BufType, Float32, Float64, Int64
from parakeet.syntax import ir, ops
from parakeet.transforms import pipeline
from parakeet.transforms.algebraic_properties import (
  analyze_combiner_ir,
  combiner_canonical_key,
  fold_canonical_key,
)
from parakeet.transforms.analysis_context import AnalysisContext, DefUseInfo

# ---------------------------------------------------------------------------
# Helpers to construct compact synthetic IR functions for unit tests
# ---------------------------------------------------------------------------


def _make_sample_fn() -> tuple[ir.Function, dict[str, object]]:
  """Build a small valid IR function with params, int/float assigns, Check, Alloc, IndexMap, Store."""
  n = ir.Var("n", Int64)
  m = ir.Var("m", Int64)
  x_buf = ir.Var("x", BufType(Float32))
  y_buf = ir.Var("y", BufType(Float32))
  x_off = ir.Var("x_off", Int64)
  y_off = ir.Var("y_off", Int64)
  s_a = ir.Var("a", Float32)
  s_b = ir.Var("b", Float32)

  params = [
    ir.ArrayParam(x_buf, x_off, (n,), None, writes=False),
    ir.ArrayParam(y_buf, y_off, (m,), None, writes=False),
    s_a,
    s_b,
  ]

  eq_check = ir.Check(ops.cmp("eq", n, m), ir.ErrorInfo("ValueError", "shape mismatch"), ())
  k_var = ir.Var("k", Int64)
  int_assign = ir.Assign(k_var, ops.iadd(n, ops.ONE))

  flt_var = ir.Var("flt", Float32)
  float_assign = ir.Assign(flt_var, ops.prim("add", (s_a, s_b), Float32))

  out_buf = ir.Var("out", BufType(Float32))
  alloc_stmt = ir.Alloc(out_buf, n, False)

  idx = ir.Var("i", Int64)
  xv = ir.Var("xv", Float32)
  yv = ir.Var("yv", Float32)
  sum_v = ir.Var("sum_v", Float32)
  map_scope = ir.Scope("loop")
  map_body = [
    ir.Assign(xv, ir.Load(x_buf, idx)),
    ir.Assign(yv, ir.Load(y_buf, idx)),
    ir.Assign(sum_v, ops.prim("add", (xv, yv), Float32)),
    ir.Store(out_buf, idx, ops.prim("add", (sum_v, flt_var), Float32)),
    ir.ReleaseScope(map_scope),
  ]
  imap = ir.IndexMap((n,), (idx,), map_body, map_scope, parallel=True)

  fn_scope = ir.Scope("fn", owned=[out_buf])
  fn = ir.Function(
    name="sample_fn",
    params=params,
    body=[eq_check, int_assign, float_assign, alloc_stmt, imap],
    results=[ir.ArrayResult(out_buf, ops.ZERO, (n,), (ops.ONE,), Float32)],
    scope=fn_scope,
  )
  refs = {
    "n": n,
    "m": m,
    "x_buf": x_buf,
    "y_buf": y_buf,
    "s_a": s_a,
    "s_b": s_b,
    "eq_check": eq_check,
    "k_var": k_var,
    "int_assign": int_assign,
    "flt_var": flt_var,
    "float_assign": float_assign,
    "out_buf": out_buf,
    "alloc_stmt": alloc_stmt,
    "imap": imap,
    "sum_v": sum_v,
  }
  return fn, refs


def _make_lse_fold(dtype=Float32) -> ir.Fold:
  """Build a coupled online logsumexp Fold (max + rescaled sum carry)."""
  ma, mb = ir.Var("ma", dtype), ir.Var("mb", dtype)
  sa, sb = ir.Var("sa", dtype), ir.Var("sb", dtype)
  mnew = ir.Var("mnew", dtype)
  snew = ops.prim(
    "add",
    (
      ops.prim("mul", (sa, ops.prim("exp", (ops.prim("sub", (ma, mnew), dtype),), dtype)), dtype),
      ops.prim("mul", (sb, ops.prim("exp", (ops.prim("sub", (mb, mnew), dtype),), dtype)), dtype),
    ),
    dtype,
  )
  comb = [ir.Assign(mnew, ops.prim("max", (ma, mb), dtype))]
  carry = ir.Carry(
    result=ir.Var("s_res", dtype),
    value=ir.Const(1.0, dtype),
    a=sa,
    b=sb,
    combined=snew,
  )
  return ir.Fold(
    result=ir.Var("m_res", dtype),
    value=ir.Const(0.0, dtype),
    a=ma,
    b=mb,
    combine=comb,
    combined=mnew,
    init=None,
    op="structured",
    carries=[carry],
  )


# ---------------------------------------------------------------------------
# 1. Unit tests: lazy caching & every invalidation path
# ---------------------------------------------------------------------------


def test_lazy_population_and_cache_hits():
  fn, _ = _make_sample_fn()
  ctx = AnalysisContext(fn)

  for name in ("def_use", "index_facts", "buffer_info", "algebraic_graph", "algebraic_laws"):
    assert not ctx.has_cached(name)

  du1 = ctx.def_use
  du2 = ctx.def_use
  assert du1 is du2
  assert ctx.stats["def_use_builds"] == 1
  assert ctx.stats["def_use_hits"] == 1

  if1 = ctx.index_facts
  if2 = ctx.index_facts
  assert if1 is if2
  assert ctx.stats["index_facts_builds"] == 1
  assert ctx.stats["index_facts_hits"] == 1

  bi1 = ctx.buffer_info
  bi2 = ctx.buffer_info
  assert bi1 is bi2
  assert ctx.stats["buffer_info_builds"] == 1
  assert ctx.stats["buffer_info_hits"] == 1

  ag1 = ctx.algebraic_graph
  ag2 = ctx.algebraic_graph
  assert ag1 is ag2
  assert ctx.stats["algebraic_graph_builds"] == 1
  assert ctx.stats["algebraic_graph_hits"] == 1

  ctx.verify_against_fresh(fn)
  assert ctx.stats["verifications"] == 1


def test_notify_expr_changed_float_preserves_index_facts_and_laws():
  fn, refs = _make_sample_fn()
  ctx = AnalysisContext(fn)

  # Populate all caches + structural law cache
  _ = ctx.def_use
  _ = ctx.index_facts
  _ = ctx.buffer_info
  _ = ctx.algebraic_graph
  fold = _make_lse_fold()
  laws = ctx.analyze_fold(fold)
  assert len(laws) == 1 and laws[0].associative

  # Replace expression inside a single float Assign: (a + b) -> (a * a)
  float_assign: ir.Assign = refs["float_assign"]  # type: ignore[assignment]
  s_a: ir.Var = refs["s_a"]  # type: ignore[assignment]
  s_b: ir.Var = refs["s_b"]  # type: ignore[assignment]
  assert ctx.def_use.use_count(s_b.uid) == 1

  float_assign.value = ops.prim("mul", (s_a, s_a), Float32)
  ctx.notify_expr_changed(float_assign)

  # DefUse and BufferInfo updated incrementally (no full rebuild)
  assert ctx.stats["def_use_incremental_updates"] == 1
  assert ctx.stats["def_use_builds"] == 1
  assert ctx.stats["buffer_info_incremental_updates"] == 1
  assert ctx.stats["buffer_info_builds"] == 1
  assert ctx.def_use.use_count(s_b.uid) == 0
  assert ctx.def_use.use_count(s_a.uid) == 2

  # IndexFacts & algebraic_laws preserved
  assert ctx.has_cached("index_facts")
  assert ctx.stats["index_facts_builds"] == 1
  assert ctx.has_cached("algebraic_laws")

  # AlgebraicGraph marked dirty, then rebuilds cleanly on access
  assert not ctx.has_cached("algebraic_graph")
  assert len(ctx.dirty_graph_nodes) > 0
  ctx.verify_against_fresh(fn)

  _ = ctx.algebraic_graph
  assert ctx.has_cached("algebraic_graph")
  assert len(ctx.dirty_graph_nodes) == 0
  ctx.verify_against_fresh(fn)


def test_notify_expr_changed_int_invalidates_index_facts():
  fn, refs = _make_sample_fn()
  ctx = AnalysisContext(fn)
  _ = ctx.def_use
  _ = ctx.index_facts
  _ = ctx.buffer_info
  _ = ctx.analyze_fold(_make_lse_fold())

  int_assign: ir.Assign = refs["int_assign"]  # type: ignore[assignment]
  n: ir.Var = refs["n"]  # type: ignore[assignment]
  int_assign.value = ops.iadd(n, ir.Const(2, Int64))
  ctx.notify_expr_changed(int_assign)

  assert not ctx.has_cached("index_facts")
  assert ctx.has_cached("def_use")
  assert ctx.has_cached("buffer_info")
  assert ctx.has_cached("algebraic_laws")
  ctx.verify_against_fresh(fn)

  # Re-populating index_facts picks up the updated definition
  k_var: ir.Var = refs["k_var"]  # type: ignore[assignment]
  assert ir.same(ctx.index_facts.defs[k_var.uid], int_assign.value)
  ctx.verify_against_fresh(fn)


def test_notify_block_changed_full_and_delta():
  fn, refs = _make_sample_fn()
  ctx = AnalysisContext(fn)
  _ = ctx.def_use
  _ = ctx.index_facts
  _ = ctx.buffer_info
  _ = ctx.algebraic_graph
  _ = ctx.analyze_fold(_make_lse_fold())

  # 1. Explicit delta with pure float stmt: keeps index_facts & algebraic_laws, incremental def_use
  extra_v = ir.Var("extra_f", Float32)
  extra_stmt = ir.Assign(extra_v, ops.prim("mul", (refs["s_a"], ir.Const(2.0, Float32)), Float32))  # type: ignore[arg-type]
  fn.body.insert(2, extra_stmt)
  ctx.notify_block_changed(added=[extra_stmt])

  assert ctx.has_cached("def_use")
  assert ctx.stats["def_use_builds"] == 1
  assert ctx.stats["def_use_incremental_updates"] == 1
  assert ctx.has_cached("index_facts")
  assert not ctx.has_cached("buffer_info")
  assert ctx.has_cached("algebraic_laws")
  assert ctx.def_use.def_count(extra_v.uid) == 1
  ctx.verify_against_fresh(fn)

  # 2. Explicit delta removing integer assign: invalidates index_facts, updates def_use incrementally
  int_assign: ir.Assign = refs["int_assign"]  # type: ignore[assignment]
  fn.body.remove(int_assign)
  ctx.notify_block_changed(removed=[int_assign])
  assert ctx.has_cached("def_use")
  assert not ctx.has_cached("index_facts")
  assert ctx.has_cached("algebraic_laws")
  ctx.verify_against_fresh(fn)

  # 3. Coarse notify_block_changed(fn.body): clears function-scoped caches, keeps algebraic_laws
  _ = ctx.index_facts
  _ = ctx.buffer_info
  _ = ctx.algebraic_graph
  fn.body.remove(extra_stmt)
  ctx.notify_block_changed(fn.body)
  assert not ctx.has_cached("def_use")
  assert not ctx.has_cached("index_facts")
  assert not ctx.has_cached("buffer_info")
  assert not ctx.has_cached("algebraic_graph")
  assert ctx.has_cached("algebraic_laws")

  # Re-populate everything and verify exact equivalence
  _ = ctx.def_use
  _ = ctx.index_facts
  _ = ctx.buffer_info
  _ = ctx.algebraic_graph
  ctx.verify_against_fresh(fn)


def test_notify_bounds_changed():
  fn, refs = _make_sample_fn()
  ctx = AnalysisContext(fn)
  _ = ctx.index_facts
  _ = ctx.algebraic_graph
  _ = ctx.analyze_fold(_make_lse_fold())

  # Drop the shape-equality Check
  eq_check: ir.Check = refs["eq_check"]  # type: ignore[assignment]
  fn.body.remove(eq_check)
  ctx.notify_bounds_changed()

  assert not ctx.has_cached("index_facts")
  assert not ctx.has_cached("algebraic_graph")
  assert ctx.has_cached("algebraic_laws")
  ctx.verify_against_fresh(fn)

  # Re-populate index_facts and verify n == m is no longer proven
  assert not ctx.index_facts.same_expr(refs["n"], refs["m"])  # type: ignore[arg-type]
  ctx.verify_against_fresh(fn)


def test_notify_bounds_changed_shape_edit_updates_def_use_and_buffer_info():
  """Regression test for Codex Finding 1: changing IndexMap.shape must not leave
  def_use use_counts or buffer_info readers stale under either notify_bounds_changed()
  or notify_bounds_changed(stmt)."""
  from parakeet.transforms.algebraic_graph import Extent

  # 1. No-argument notify_bounds_changed() invalidates index_facts, def_use, buffer_info
  fn1, refs1 = _make_sample_fn()
  ctx1 = AnalysisContext(fn1)
  n1: ir.Var = refs1["n"]  # type: ignore[assignment]
  m1: ir.Var = refs1["m"]  # type: ignore[assignment]
  imap1: ir.IndexMap = refs1["imap"]  # type: ignore[assignment]
  assert ctx1.def_use.use_count(n1.uid) == 5
  assert ctx1.def_use.use_count(m1.uid) == 1
  assert ctx1.buffer_info.readers[n1.uid] == 5
  assert ctx1.buffer_info.readers[m1.uid] == 1
  _ = ctx1.index_facts
  _ = ctx1.algebraic_graph
  _ = ctx1.analyze_fold(_make_lse_fold())

  imap1.shape = (m1,)
  ctx1.notify_bounds_changed()
  assert not ctx1.has_cached("index_facts")
  assert not ctx1.has_cached("def_use")
  assert not ctx1.has_cached("buffer_info")
  assert ctx1.has_cached("algebraic_laws")
  ctx1.verify_against_fresh(fn1, after_pass="bounds edit")

  assert ctx1.def_use.use_count(n1.uid) == 4
  assert ctx1.def_use.use_count(m1.uid) == 2
  assert ctx1.buffer_info.readers[n1.uid] == 4
  assert ctx1.buffer_info.readers[m1.uid] == 2
  ctx1.verify_against_fresh(fn1, after_pass="bounds edit")

  # 2. Targeted notify_bounds_changed(stmt) incrementally updates def_use & buffer_info
  fn2, refs2 = _make_sample_fn()
  ctx2 = AnalysisContext(fn2)
  n2: ir.Var = refs2["n"]  # type: ignore[assignment]
  m2: ir.Var = refs2["m"]  # type: ignore[assignment]
  imap2: ir.IndexMap = refs2["imap"]  # type: ignore[assignment]
  _ = ctx2.def_use
  _ = ctx2.buffer_info
  _ = ctx2.index_facts
  _ = ctx2.algebraic_graph
  _ = ctx2.analyze_fold(_make_lse_fold())

  imap2.shape = (m2,)
  ctx2.notify_bounds_changed(imap2)
  assert not ctx2.has_cached("index_facts")
  assert ctx2.has_cached("def_use")
  assert ctx2.has_cached("buffer_info")
  assert ctx2.has_cached("algebraic_laws")
  assert ctx2.stats["def_use_builds"] == 1
  assert ctx2.stats["def_use_incremental_updates"] == 1
  assert ctx2.stats["buffer_info_builds"] == 1
  assert ctx2.stats["buffer_info_incremental_updates"] == 1
  assert ctx2.def_use.use_count(n2.uid) == 4
  assert ctx2.def_use.use_count(m2.uid) == 2
  assert ctx2.buffer_info.readers[n2.uid] == 4
  assert ctx2.buffer_info.readers[m2.uid] == 2
  ctx2.verify_against_fresh(fn2, after_pass="bounds edit")

  # Re-lifting algebraic_graph after targeted bounds edit is incremental
  g2 = ctx2.algebraic_graph
  assert ctx2.stats["graph_full_rebuilds"] == 1
  assert ctx2.stats["graph_incremental_updates"] == 1
  assert g2.nodes["out_0"].axes == (Extent(m2.name),)
  ctx2.verify_against_fresh(fn2, after_pass="bounds edit")


def _make_two_component_fn() -> tuple[ir.Function, dict[str, object]]:
  """Build an IR function with two completely disconnected algebraic components."""
  n = ir.Var("n", Int64)
  m = ir.Var("m", Int64)
  x_buf = ir.Var("x", BufType(Float32))
  y_buf = ir.Var("y", BufType(Float32))
  x_off = ir.Var("x_off", Int64)
  y_off = ir.Var("y_off", Int64)
  out0 = ir.Var("out0", BufType(Float32))
  out1 = ir.Var("out1", BufType(Float32))

  # Component 1: out0[i] = x[i] + x[i]
  i = ir.Var("i", Int64)
  xv = ir.Var("xv", Float32)
  c1_val = ir.Var("c1_val", Float32)
  c1_assign = ir.Assign(c1_val, ops.prim("add", (xv, xv), Float32))
  sc1 = ir.Scope("loop")
  map1 = ir.IndexMap(
    (n,),
    (i,),
    [ir.Assign(xv, ir.Load(x_buf, i)), c1_assign, ir.Store(out0, i, c1_val), ir.ReleaseScope(sc1)],
    sc1,
    parallel=True,
  )

  # Component 2: out1[j] = y[j] * y[j]
  j = ir.Var("j", Int64)
  yv = ir.Var("yv", Float32)
  c2_val = ir.Var("c2_val", Float32)
  c2_assign = ir.Assign(c2_val, ops.prim("mul", (yv, yv), Float32))
  sc2 = ir.Scope("loop")
  map2 = ir.IndexMap(
    (m,),
    (j,),
    [ir.Assign(yv, ir.Load(y_buf, j)), c2_assign, ir.Store(out1, j, c2_val), ir.ReleaseScope(sc2)],
    sc2,
    parallel=True,
  )

  fn = ir.Function(
    name="two_component_fn",
    params=[
      ir.ArrayParam(x_buf, x_off, (n,), None, writes=False),
      ir.ArrayParam(y_buf, y_off, (m,), None, writes=False),
    ],
    body=[ir.Alloc(out0, n, False), map1, ir.Alloc(out1, m, False), map2],
    results=[
      ir.ArrayResult(out0, ops.ZERO, (n,), (ops.ONE,), Float32),
      ir.ArrayResult(out1, ops.ZERO, (m,), (ops.ONE,), Float32),
    ],
    scope=ir.Scope("fn", owned=[out0, out1]),
  )
  return fn, {
    "n": n,
    "m": m,
    "i": i,
    "xv": xv,
    "c1_assign": c1_assign,
    "c2_assign": c2_assign,
    "map1": map1,
    "map2": map2,
  }


def test_two_component_incremental_algebraic_graph_update():
  """Regression test for Codex Finding 2: editing one component only re-lifts
  that component and leaves disconnected clean components completely untouched."""
  fn, refs = _make_two_component_fn()
  ctx = AnalysisContext(fn)

  g1 = ctx.algebraic_graph
  assert ctx.stats["graph_full_rebuilds"] == 1
  assert ctx.stats["graph_incremental_updates"] == 0
  assert g1.nodes["out_0"].uses_coords is False
  assert g1.nodes["out_1"].uses_coords is False
  comp2_node_before = g1.nodes["out_1"]

  # Edit Component 1 only: out0[i] = x[i] + float32(i) (flips uses_coords -> True)
  c1_assign: ir.Assign = refs["c1_assign"]  # type: ignore[assignment]
  i_var: ir.Var = refs["i"]  # type: ignore[assignment]
  xv: ir.Var = refs["xv"]  # type: ignore[assignment]
  c1_assign.value = ops.prim("add", (xv, ir.Cast(i_var, Float32)), Float32)
  ctx.notify_expr_changed(c1_assign)

  # Only Component 1 nodes are flagged dirty; Component 2 is clean
  assert "out_0" in ctx.dirty_graph_nodes
  assert "out_1" not in ctx.dirty_graph_nodes

  g2 = ctx.algebraic_graph
  assert ctx.stats["graph_full_rebuilds"] == 1
  assert ctx.stats["graph_incremental_updates"] == 1
  assert ctx.stats["graph_stmts_relifted"] == 1
  assert g2.nodes["out_0"].uses_coords is True
  # Component 2's AlgExpr object is reused directly without re-lifting!
  assert g2.nodes["out_1"] is comp2_node_before
  ctx.verify_against_fresh(fn, after_pass="component1_expr_edit")


def test_notify_buffer_changed():
  fn, refs = _make_sample_fn()
  ctx = AnalysisContext(fn)
  _ = ctx.def_use
  _ = ctx.buffer_info
  _ = ctx.index_facts
  _ = ctx.algebraic_graph
  _ = ctx.analyze_fold(_make_lse_fold())

  tmp_buf = ir.Var("tmp_buf", BufType(Float32))
  fn.scope.owned.append(tmp_buf)
  fn.body.append(ir.Alloc(tmp_buf, refs["n"], False))  # type: ignore[arg-type]
  ctx.notify_buffer_changed()

  assert not ctx.has_cached("buffer_info")
  assert not ctx.has_cached("def_use")
  assert not ctx.has_cached("algebraic_graph")
  assert ctx.has_cached("index_facts")
  assert ctx.has_cached("algebraic_laws")
  ctx.verify_against_fresh(fn)

  assert tmp_buf.uid in ctx.buffer_info.local_allocs
  ctx.verify_against_fresh(fn)


def test_invalidate_all_vs_clear_all():
  fn, _ = _make_sample_fn()
  ctx = AnalysisContext(fn)
  _ = ctx.def_use
  _ = ctx.index_facts
  _ = ctx.buffer_info
  _ = ctx.algebraic_graph
  _ = ctx.analyze_fold(_make_lse_fold())

  ctx.invalidate_all()
  assert not ctx.has_cached("def_use")
  assert not ctx.has_cached("index_facts")
  assert not ctx.has_cached("buffer_info")
  assert not ctx.has_cached("algebraic_graph")
  assert ctx.has_cached("algebraic_laws")

  ctx.clear_all()
  assert not ctx.has_cached("algebraic_laws")


# ---------------------------------------------------------------------------
# 2. Negative staleness tests: prove verify_against_fresh catches real bugs!
# ---------------------------------------------------------------------------


def test_verifier_catches_stale_def_use():
  fn, refs = _make_sample_fn()
  ctx = AnalysisContext(fn)
  _ = ctx.def_use

  # Mutate expression WITHOUT notifying ctx
  float_assign: ir.Assign = refs["float_assign"]  # type: ignore[assignment]
  float_assign.value = ops.prim("mul", (refs["s_a"], refs["s_a"]), Float32)  # type: ignore[arg-type]

  with pytest.raises(InternalError, match=r"broken_expr_pass[\s\S]*def_use"):
    ctx.verify_against_fresh(fn, after_pass="broken_expr_pass")


def test_verifier_catches_stale_index_facts():
  fn, refs = _make_sample_fn()
  ctx = AnalysisContext(fn)
  _ = ctx.index_facts

  # Mutate integer Assign WITHOUT notifying ctx
  int_assign: ir.Assign = refs["int_assign"]  # type: ignore[assignment]
  int_assign.value = ops.iadd(refs["n"], ir.Const(7, Int64))  # type: ignore[arg-type]

  with pytest.raises(InternalError, match=r"broken_int_pass[\s\S]*index_facts"):
    ctx.verify_against_fresh(fn, after_pass="broken_int_pass")


def test_verifier_catches_stale_buffer_info():
  fn, refs = _make_sample_fn()
  ctx = AnalysisContext(fn)
  _ = ctx.buffer_info

  # Add a new Alloc WITHOUT notifying ctx
  extra_buf = ir.Var("leak_buf", BufType(Float32))
  fn.body.append(ir.Alloc(extra_buf, refs["n"], False))  # type: ignore[arg-type]

  with pytest.raises(InternalError, match=r"broken_buf_pass[\s\S]*buffer_info"):
    ctx.verify_against_fresh(fn, after_pass="broken_buf_pass")


def test_verifier_catches_stale_algebraic_graph():
  fn, refs = _make_sample_fn()
  ctx = AnalysisContext(fn)
  _ = ctx.algebraic_graph

  # Remove the IndexMap WITHOUT notifying ctx
  fn.body.remove(refs["imap"])  # type: ignore[arg-type]

  with pytest.raises(InternalError, match=r"broken_graph_pass[\s\S]*algebraic_graph"):
    ctx.verify_against_fresh(fn, after_pass="broken_graph_pass")


def test_pipeline_verifier_catches_unnotified_pass_mutation(monkeypatch):
  fn, refs = _make_sample_fn()

  def buggy_pass(ir_fn: ir.Function, options, ctx=None) -> None:
    # Populate ctx caches, then mutate IR without calling ctx.notify_*
    if ctx is not None:
      _ = ctx.def_use
      _ = ctx.index_facts
      _ = ctx.buffer_info
    extra_v = ir.Var("untracked", Int64)
    ir_fn.body.insert(0, ir.Assign(extra_v, ops.iadd(refs["n"], ir.Const(42, Int64))))  # type: ignore[arg-type]

  monkeypatch.setattr(pipeline, "PASSES", [("buggy pass", buggy_pass)])
  with pytest.raises(InternalError, match=r"buggy pass[\s\S]*(def_use|index_facts|buffer_info)"):
    pipeline.run(fn, Options(verify=True))


# ---------------------------------------------------------------------------
# 3. Structural algebraic_laws cache & canonical combiner IR key tests
# ---------------------------------------------------------------------------


def test_combiner_canonical_key_alpha_equivalence_and_distinctions():
  f1 = _make_lse_fold(Float32)
  f2 = _make_lse_fold(Float32)
  f3 = _make_lse_fold(Float64)

  # Distinct Var UIDs, identical structure -> exact same canonical key
  assert f1.a.uid != f2.a.uid
  assert fold_canonical_key(f1) == fold_canonical_key(f2)
  assert fold_canonical_key(f1) != fold_canonical_key(f3)

  # Distinct constants (+0.0 vs -0.0, 0 vs False)
  a_f, b_f = ir.Var("af", Float32), ir.Var("bf", Float32)
  k_pos0 = combiner_canonical_key([], [a_f], [b_f], [ops.prim("add", (a_f, ir.Const(0.0, Float32)), Float32)])
  k_neg0 = combiner_canonical_key([], [a_f], [b_f], [ops.prim("add", (a_f, ir.Const(-0.0, Float32)), Float32)])
  assert k_pos0 != k_neg0

  # AnalysisContext law cache hits across distinct Fold instances AND survives invalidate_all()
  fn, _ = _make_sample_fn()
  ctx = AnalysisContext(fn)
  laws1 = ctx.analyze_fold(f1)
  assert ctx.stats["law_cache_misses"] == 1
  assert ctx.stats["law_cache_hits"] == 0

  laws2 = ctx.analyze_fold(f2)
  assert ctx.stats["law_cache_misses"] == 1
  assert ctx.stats["law_cache_hits"] == 1
  assert laws1[0].associative and laws2[0].associative
  assert laws1[0].kind == laws2[0].kind

  # Survives invalidate_all()
  ctx.invalidate_all()
  _ = ctx.analyze_fold(f2)
  assert ctx.stats["law_cache_hits"] == 2

  # Active context hook intercepts direct analyze_combiner_ir calls
  with ctx.activate():
    direct = analyze_combiner_ir(
      f2.combine,
      [f2.a, f2.carries[0].a],
      [f2.b, f2.carries[0].b],
      [f2.combined, f2.carries[0].combined],
      leaf_paths=("max_x", "sum_x"),
    )
  assert ctx.stats["law_cache_hits"] == 3
  assert direct[0].leaf_paths == ("max_x", "sum_x")


def test_pipeline_run_signature_preserved():
  sig = inspect.signature(pipeline.run)
  params = list(sig.parameters.values())
  assert [p.name for p in params] == ["fn", "options", "trace"]
  assert params[2].default is None


# ---------------------------------------------------------------------------
# 4. End-to-end compilation tests with PARAKEET_VERIFY_ANALYSIS=1 & options.verify=True
# ---------------------------------------------------------------------------


def _run_verified(fn, *args, monkeypatch=None, backend="c"):
  """Compile & run ``fn(*args)`` with incremental-vs-fresh verification active, returning ``(out, stats)``."""
  captured_stats: list[dict[str, int]] = []
  orig_run = pipeline.run

  def spy(ir_fn, options, trace=None):
    orig_run(ir_fn, options, trace=trace)
    st = getattr(ir_fn, "_analysis_stats", None)
    if st is not None:
      captured_stats.append(dict(st))

  pipeline.run = spy
  try:
    if monkeypatch is not None:
      monkeypatch.setenv("PARAKEET_VERIFY_ANALYSIS", "1")
      with par.options(backend=backend):
        out = fn(*args)
    else:
      with par.options(backend=backend, verify_analysis=True):
        out = fn(*args)
  finally:
    pipeline.run = orig_run
  assert captured_stats, "pipeline.run was not invoked"
  assert any(s.get("verifications", 0) > 0 for s in captured_stats)
  return out, captured_stats[-1]


def test_e2e_verified_attention(monkeypatch):
  rng = np.random.default_rng(0)
  q = rng.standard_normal((16, 8)).astype(np.float32)
  k = rng.standard_normal((16, 8)).astype(np.float32)
  v = rng.standard_normal((16, 8)).astype(np.float32)

  @par.jit
  def attn(q, k, v):
    s = (q @ k.T) * np.float32(1.0 / np.sqrt(8.0))
    m = np.max(s, axis=1, keepdims=True)
    e = np.exp(s - m)
    p = e / np.sum(e, axis=1, keepdims=True)
    return p @ v

  out, stats = _run_verified(attn, q, k, v, monkeypatch=monkeypatch)
  s_ref = (q @ k.T) * np.float32(1.0 / np.sqrt(8.0))
  e_ref = np.exp(s_ref - np.max(s_ref, axis=1, keepdims=True))
  ref = (e_ref / np.sum(e_ref, axis=1, keepdims=True)) @ v
  np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)
  assert stats["verifications"] > 0


def test_e2e_verified_reductions_and_scans(monkeypatch):
  rng = np.random.default_rng(1)
  x = rng.standard_normal((12, 16)).astype(np.float32)

  @par.jit
  def red_and_scan(x):
    r_sum = np.sum(x, axis=1)
    r_max = np.max(x, axis=1)
    cs = np.cumsum(r_sum)
    return cs + r_max

  out, stats = _run_verified(red_and_scan, x, monkeypatch=monkeypatch)
  ref = np.cumsum(np.sum(x, axis=1)) + np.max(x, axis=1)
  np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)
  assert stats["verifications"] > 0


def test_e2e_verified_wavefront(monkeypatch):
  a = np.arange(1, 37, dtype=np.float32).reshape(6, 6)

  @par.jit
  def dp_wavefront(a):
    m, n = a.shape
    dp = np.zeros((m, n), dtype=np.float32)
    for i in range(m):
      for j in range(n):
        best = np.float32(0.0)
        if i > 0:
          best = max(best, dp[i - 1, j])
        if j > 0:
          best = max(best, dp[i, j - 1])
        dp[i, j] = a[i, j] + best
    return dp

  out, stats = _run_verified(dp_wavefront, a, monkeypatch=monkeypatch)
  ref = np.zeros_like(a)
  for i in range(6):
    for j in range(6):
      best = np.float32(0.0)
      if i > 0:
        best = max(best, ref[i - 1, j])
      if j > 0:
        best = max(best, ref[i, j - 1])
      ref[i, j] = a[i, j] + best
  np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)
  assert stats["verifications"] > 0


def test_e2e_verified_views_and_mutations(monkeypatch):
  x = np.arange(10, dtype=np.float32)

  @par.jit
  def view_mut(x):
    buf = x.copy()
    v = buf[2:7]
    before = np.sum(v)
    buf[3] = np.float32(100.0)
    after = np.sum(v)
    return before + after

  out, stats = _run_verified(view_mut, x, monkeypatch=monkeypatch)
  x_ref = x.copy()
  v_ref = x_ref[2:7]
  before_ref = np.sum(v_ref)
  x_ref[3] = np.float32(100.0)
  after_ref = np.sum(v_ref)
  np.testing.assert_allclose(out, before_ref + after_ref, rtol=1e-5, atol=1e-5)
  assert stats["verifications"] > 0


def test_e2e_verified_matmul_and_scatter(monkeypatch):
  rng = np.random.default_rng(2)
  x = rng.standard_normal((8, 12)).astype(np.float32)
  a = rng.standard_normal((12, 4)).astype(np.float32)
  b = rng.standard_normal((4, 10)).astype(np.float32)
  idx = np.array([0, 2, 1, 2, 0, 3, 1, 0], dtype=np.int64)

  @par.jit
  def matmul_and_scatter(x, a, b, idx):
    y = (x @ a) @ b
    row_s = np.sum(y, axis=1)
    bins = np.zeros(4, dtype=np.float32)
    for i in range(idx.shape[0]):
      bins[idx[i]] += row_s[i]
    return bins

  out, stats = _run_verified(matmul_and_scatter, x, a, b, idx, monkeypatch=monkeypatch)
  row_ref = np.sum((x @ a) @ b, axis=1)
  bins_ref = np.zeros(4, dtype=np.float32)
  for i in range(idx.shape[0]):
    bins_ref[idx[i]] += row_ref[i]
  np.testing.assert_allclose(out, bins_ref, rtol=1e-4, atol=1e-4)
  assert stats["verifications"] > 0


def test_e2e_verified_grad_and_value_and_grad():
  rng = np.random.default_rng(3)
  x = rng.standard_normal((8, 6)).astype(np.float32)
  w = rng.standard_normal((6, 4)).astype(np.float32)

  def loss(x, w):
    h = np.tanh(x @ w)
    return np.sum(h * h)

  g_fn = par.grad(loss, argnum=(0, 1))
  vg_fn = par.value_and_grad(loss, argnum=1)

  (gx, gw), stats_g = _run_verified(g_fn, x, w)
  (val, gw2), stats_vg = _run_verified(vg_fn, x, w)

  assert stats_g["verifications"] > 0
  assert stats_vg["verifications"] > 0
  np.testing.assert_allclose(gw, gw2, rtol=1e-4, atol=1e-4)
  h_ref = np.tanh(x @ w)
  np.testing.assert_allclose(val, np.sum(h_ref * h_ref), rtol=1e-4, atol=1e-4)
  dh = 2.0 * h_ref * (1.0 - h_ref * h_ref)
  np.testing.assert_allclose(gx, dh @ w.T, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(gw, x.T @ dh, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 5. Cache-hit & outlined multi-layer transformer block tests
# ---------------------------------------------------------------------------


def test_multilayer_outlined_model_verified_and_hits_caches(monkeypatch):
  rng = np.random.default_rng(42)
  x = rng.standard_normal((8, 16)).astype(np.float32)
  n_layers = 5
  ws1 = tuple(rng.standard_normal((16, 16)).astype(np.float32) * 0.2 for _ in range(n_layers))
  ws2 = tuple(rng.standard_normal((16, 16)).astype(np.float32) * 0.2 for _ in range(n_layers))

  @par.jit
  def deep_blocks(x, ws1, ws2):
    h = x
    for w1, w2 in zip(ws1, ws2):
      # Softmax-normalized residual MLP layer (repeated identical folds across layers)
      m = np.max(h, axis=1, keepdims=True)
      e = np.exp(h - m)
      norm = e / np.sum(e, axis=1, keepdims=True)
      h = h + np.maximum(norm @ w1, np.float32(0.0)) @ w2
    return np.sum(h)

  out, stats = _run_verified(deep_blocks, x, ws1, ws2, monkeypatch=monkeypatch)

  # Reference computation
  h_ref = x
  for i in range(5):
    m_r = np.max(h_ref, axis=1, keepdims=True)
    e_r = np.exp(h_ref - m_r)
    norm_r = e_r / np.sum(e_r, axis=1, keepdims=True)
    h_ref = h_ref + np.maximum(norm_r @ ws1[i], np.float32(0.0)) @ ws2[i]
  np.testing.assert_allclose(out, np.sum(h_ref), rtol=1e-4, atol=1e-4)

  # Verify cross-pass analysis reuse AND structural combiner law cache hits
  assert stats["verifications"] > 0
  assert stats["law_cache_hits"] > 0
  assert (stats["index_facts_hits"] + stats["buffer_info_hits"]) > 0


def test_direct_options_verify_flag_runs_verifier():
  fn, _ = _make_sample_fn()
  opts = Options(verify=True)
  pipeline.run(fn, opts)
  stats = getattr(fn, "_analysis_stats", {})
  assert stats.get("verifications", 0) > 0
  assert (stats.get("index_facts_hits", 0) + stats.get("buffer_info_hits", 0)) > 0
  assert isinstance(DefUseInfo.build(fn), DefUseInfo)


def test_buffer_info_may_alias_fast_path_differential_equivalence():
  """Exhaustively verify BufferInfo.may_alias and buffers_may_alias against the
  reference specification across local allocs, aliases, disjoint params, and external buffers."""
  import itertools

  from parakeet.transforms.analysis import BufferInfo
  from parakeet.transforms.fusion import buffers_may_alias

  def _ref_may_alias(info: BufferInfo, first: set[int], second: set[int]) -> bool:
    if not first or not second:
      return False
    r1 = {info.root_alloc.get(u, u) for u in first}
    r2 = {info.root_alloc.get(u, u) for u in second}
    if r1 & r2:
      return True
    ext1 = [u for u in r1 if u not in info.local_allocs]
    ext2 = [u for u in r2 if u not in info.local_allocs]
    return bool(ext1 and ext2) and any(u not in info.disjoint_params for u in (*ext1, *ext2))

  # Universe: 0,1 = local allocs; 2 = alias of 0; 3,4 = disjoint external params; 5 = non-disjoint param
  universe = (0, 1, 2, 3, 4, 5)
  subsets = [set(s) for r in range(len(universe) + 1) for s in itertools.combinations(universe, r)]
  configs = [
    BufferInfo(local_allocs={0, 1}, root_alloc={0: 0, 1: 1}, disjoint_params=set()),
    BufferInfo(local_allocs={0, 1}, root_alloc={0: 0, 1: 1}, disjoint_params={3, 4}),
    BufferInfo(local_allocs={0, 1}, root_alloc={0: 0, 1: 1, 2: 0}, disjoint_params=set()),
    BufferInfo(local_allocs={0, 1}, root_alloc={0: 0, 1: 1, 2: 0}, disjoint_params={3, 4}),
    BufferInfo(local_allocs={0, 1}, root_alloc={0: 0, 1: 1, 2: 0}, disjoint_params={3, 4, 5}),
  ]
  for info in configs:
    for a in subsets:
      for b in subsets:
        expected = _ref_may_alias(info, a, b)
        assert info.may_alias(a, b) is expected
        assert buffers_may_alias(a, b, info) is expected

  # Also check plain-set buffers_may_alias path
  local_set = {0, 1}
  for a in subsets:
    for b in subsets:
      expected_plain = bool(a and b) and (
        bool(a & b) or (any(u not in local_set for u in a) and any(u not in local_set for u in b))
      )
      assert buffers_may_alias(a, b, local_set) is expected_plain
