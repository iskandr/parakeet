"""Tests for promoting strictly injective mixed-radix ``IndexScatter``s to lock-free ``IndexMap``s."""

from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import pytest

import parakeet as par
from benchmarks.nanogpt_bench import DEFAULT_CONFIGS, init_gpt, step_batched_compiled
from parakeet.ndtypes import Float32, Int64
from parakeet.syntax import ir, ops
from parakeet.transforms.analysis import BufferInfo, IndexFacts
from parakeet.transforms.normalize import promote_bijective_scatter
from parakeet.transforms.verify import verify


def _make_transpose_scatter_fn(
  *, matching_dest_size: bool = True, extra_store: bool = False
) -> tuple[ir.Function, ir.IndexScatter]:
  """Build an IR function with a reshape+transpose divmod IndexScatter ``(B*T, H*D) -> (B, H, T, D)``."""
  i64, f32 = Int64, Float32
  b_d, t_d, h_d, d_d = ir.Var("B", i64), ir.Var("T", i64), ir.Var("H", i64), ir.Var("D", i64)
  bt = ir.Var("BT", i64)
  c_d = ir.Var("C", i64)
  dest_sz = ops.imul(ops.imul(ops.imul(b_d, h_d), t_d), d_d)
  alloc_sz = dest_sz if matching_dest_size else ops.iadd(dest_sz, ops.ONE)

  src = ir.Var("src", ir.BufType(f32))
  dst = ir.Var("dst", ir.BufType(f32))
  src_off = ir.Var("src_off", i64)

  si0, si1 = ir.Var("si0", i64), ir.Var("si1", i64)
  flat = ir.Var("flat", i64)
  q0, r0 = ir.Var("q0", i64), ir.Var("r0", i64)  # d
  q1, r1 = ir.Var("q1", i64), ir.Var("r1", i64)  # h
  q2, r2 = ir.Var("q2", i64), ir.Var("r2", i64)  # t, b=q2

  sc_scope = ir.Scope("scatter")
  sc_body: list[ir.Stmt] = [
    ir.Assign(flat, ops.iadd(ops.imul(si0, c_d), si1)),
    ir.Assign(q0, ir.Prim("floordiv", (flat, d_d), i64)),
    ir.Assign(r0, ir.Prim("sub", (flat, ops.imul(q0, d_d)), i64)),
    ir.Assign(q1, ir.Prim("floordiv", (q0, h_d), i64)),
    ir.Assign(r1, ir.Prim("sub", (q0, ops.imul(q1, h_d)), i64)),
    ir.Assign(q2, ir.Prim("floordiv", (q1, t_d), i64)),
    ir.Assign(r2, ir.Prim("sub", (q1, ops.imul(q2, t_d)), i64)),
    ir.ReleaseScope(sc_scope),
  ]
  target = ops.iadd(
    ops.iadd(
      ops.iadd(
        ops.imul(q2, ops.imul(ops.imul(d_d, t_d), h_d)),
        ops.imul(r1, ops.imul(d_d, t_d)),
      ),
      ops.imul(r2, d_d),
    ),
    r0,
  )
  scatter = ir.IndexScatter(
    shape=(bt, c_d),
    index=(si0, si1),
    body=sc_body,
    dest_size=alloc_sz,
    target=target,
    updates=[ir.ScatterUpdate(dst, ir.Load(src, ops.iadd(ops.imul(si0, c_d), si1)), "add")],
    scope=sc_scope,
    parallel=True,
  )

  fn_scope = ir.Scope("fn")
  body: list[ir.Stmt] = [
    ir.Check(ops.cmp("eq", ops.imul(bt, c_d), dest_sz), ir.ErrorInfo("ValueError", "reshape"), ()),
    ir.Alloc(dst, alloc_sz, zero=True),
  ]
  if extra_store:
    body.append(ir.Store(dst, ops.ZERO, ir.Const(5.0, f32)))
  body.append(scatter)
  body.append(ir.ReleaseScope(fn_scope))
  fn = ir.Function(
    name="test_scatter",
    params=[b_d, t_d, h_d, d_d, ir.ArrayParam(src, src_off, (bt, c_d), None, writes=False)],
    results=[ir.ArrayResult(dst, ops.ZERO, (alloc_sz,), (ops.ONE,), f32)],
    body=body,
    scope=fn_scope,
  )
  return fn, scatter


def test_promote_bijective_scatter_level2_coalesced_nd_map():
  fn, scatter = _make_transpose_scatter_fn(matching_dest_size=True, extra_store=False)
  facts = IndexFacts.from_function(fn)
  binfo = BufferInfo.analyze(fn)
  zero_allocs = {s.var.uid for s in fn.body if isinstance(s, ir.Alloc) and s.zero}
  promoted = promote_bijective_scatter(scatter, facts, binfo, zero_allocs)
  assert isinstance(promoted, ir.IndexMap)
  assert len(promoted.shape) == 4
  # Zero floordiv ops and direct Store (fresh zero-alloc sole writer)
  assert not any(
    isinstance(x, ir.Prim) and x.op == "floordiv"
    for st in ir.walk_stmts(promoted.body)
    for e in ir.stmt_exprs(st)
    for x in ir.walk_expr(e)
  )
  stores = [st for st in promoted.body if isinstance(st, ir.Store)]
  assert len(stores) == 1 and stores[0].atomic is None
  # Fresh zero-alloc sole writer: must never load from dst
  dst_uid = stores[0].buf.uid
  assert not any(
    isinstance(x, ir.Load) and x.buf.uid == dst_uid for e in ir.stmt_exprs(stores[0]) for x in ir.walk_expr(e)
  )
  fn.body[fn.body.index(scatter)] = promoted
  verify(fn, "after level 2 scatter promotion")


def test_promote_bijective_scatter_preserves_prior_values_when_not_sole_writer():
  fn, scatter = _make_transpose_scatter_fn(matching_dest_size=True, extra_store=True)
  facts = IndexFacts.from_function(fn)
  binfo = BufferInfo.analyze(fn)
  zero_allocs = {s.var.uid for s in fn.body if isinstance(s, ir.Alloc) and s.zero}
  promoted = promote_bijective_scatter(scatter, facts, binfo, zero_allocs)
  assert isinstance(promoted, ir.IndexMap)
  stores = [st for st in promoted.body if isinstance(st, ir.Store)]
  assert len(stores) == 1 and stores[0].atomic is None
  assert isinstance(stores[0].value, ir.Prim) and stores[0].value.op == "add"
  fn.body[fn.body.index(scatter)] = promoted
  verify(fn, "after level 2 accumulating scatter promotion")


def test_promote_bijective_scatter_level1_fallback_when_dest_larger():
  fn, scatter = _make_transpose_scatter_fn(matching_dest_size=False, extra_store=False)
  facts = IndexFacts.from_function(fn)
  binfo = BufferInfo.analyze(fn)
  zero_allocs = {s.var.uid for s in fn.body if isinstance(s, ir.Alloc) and s.zero}
  promoted = promote_bijective_scatter(scatter, facts, binfo, zero_allocs)
  assert isinstance(promoted, ir.IndexMap)
  # Falls back to 2D original shape while still eliminating atomics
  assert len(promoted.shape) == 2
  stores = [st for st in promoted.body if isinstance(st, ir.Store)]
  assert len(stores) == 1 and stores[0].atomic is None
  fn.body[fn.body.index(scatter)] = promoted
  verify(fn, "after level 1 scatter promotion")


def test_non_injective_histogram_scatter_is_not_promoted():
  i64, f32 = Int64, Float32
  n_d, k_d = ir.Var("N", i64), ir.Var("K", i64)
  src = ir.Var("src", ir.BufType(f32))
  dst = ir.Var("dst", ir.BufType(f32))
  src_off = ir.Var("src_off", i64)
  i_v = ir.Var("i", i64)
  q_v, r_v = ir.Var("q", i64), ir.Var("r", i64)
  sc_scope = ir.Scope("scatter")
  scatter = ir.IndexScatter(
    shape=(n_d,),
    index=(i_v,),
    body=[
      ir.Assign(q_v, ir.Prim("floordiv", (i_v, k_d), i64)),
      ir.Assign(r_v, ir.Prim("sub", (i_v, ops.imul(q_v, k_d)), i64)),
      ir.ReleaseScope(sc_scope),
    ],
    dest_size=k_d,
    target=r_v,  # many-to-one mod K -> NOT injective!
    updates=[ir.ScatterUpdate(dst, ir.Load(src, i_v), "add")],
    scope=sc_scope,
    parallel=True,
  )
  fn_scope = ir.Scope("fn")
  fn = ir.Function(
    name="test_hist",
    params=[n_d, k_d, ir.ArrayParam(src, src_off, (n_d,), None, writes=False)],
    results=[ir.ArrayResult(dst, ops.ZERO, (k_d,), (ops.ONE,), f32)],
    body=[ir.Alloc(dst, k_d, zero=True), scatter, ir.ReleaseScope(fn_scope)],
    scope=fn_scope,
  )
  facts = IndexFacts.from_function(fn)
  binfo = BufferInfo.analyze(fn)
  zero_allocs = {dst.uid}
  assert promote_bijective_scatter(scatter, facts, binfo, zero_allocs) is None


def test_promote_bijective_scatter_custom_fold_capturing_loop_index_verifies():
  """Regression test for #483: custom fold capturing outer scatter loop index verifies cleanly
  on both matching_dest_size=True (declines Level 2, uses Level 1) and False."""
  for matching in (True, False):
    fn, scatter = _make_transpose_scatter_fn(matching_dest_size=matching, extra_store=True)
    u = scatter.updates[0]
    u.op = "fold"
    ty = u.value.type
    a, b = ir.Var("a", ty), ir.Var("b", ty)
    v = ops.prim("add", (b, ir.Cast(scatter.index[1], ty)), ty)
    u.fold = ir.Fold(ir.Var("res", ty), u.value, a, b, [], ops.prim("add", (a, v), ty), ir.Const(0.0, ty))
    verify(fn, f"before custom fold capture match={matching}")
    promoted = promote_bijective_scatter(scatter, IndexFacts.from_function(fn), BufferInfo.analyze(fn), set())
    assert isinstance(promoted, ir.IndexMap)
    fn.body[fn.body.index(scatter)] = promoted
    verify(fn, f"after custom fold capture match={matching}")


def test_mini_nanogpt_parity_and_no_do_atomic_scatter(monkeypatch):
  cfg = replace(DEFAULT_CONFIGS["small"], batch=2, context=16, layers=2)
  rng = np.random.default_rng(0)
  model = init_gpt(cfg, rng)
  m, v = par.optim.adam_init(model)
  tokens = rng.integers(0, cfg.vocab, size=(cfg.batch, cfg.context), dtype=np.int64)
  targets = rng.integers(0, cfg.vocab, size=(cfg.batch, cfg.context), dtype=np.int64)
  causal = np.tril(np.ones((cfg.context, cfg.context), dtype=bool))
  with par.options(backend="c"):
    l1, _, _, _ = step_batched_compiled(model, m, v, 1, tokens, targets, causal, cfg.heads)
  with par.options(backend="c", fusion=False):
    l0, _, _, _ = step_batched_compiled(model, m, v, 1, tokens, targets, causal, cfg.heads)
  assert abs(float(l1) - float(l0)) < 1e-5

  if os.name == "posix":
    monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
    with par.options(backend="cuda", tensor_cores=True):
      spec = step_batched_compiled.specialize(model, m, v, 1, tokens, targets, causal, cfg.heads)
    # In outlined backward subfunctions, no atomic scatter-add should remain on 4D dO buffers
    for sf in getattr(spec.function, "subfunctions", ()) or ():
      for st in ir.walk_stmts(sf.body):
        if isinstance(st, ir.Store) and st.atomic is not None:
          assert not st.buf.name.startswith("g0_arr_"), f"Unexpected atomic Store on {st.buf.name}"
