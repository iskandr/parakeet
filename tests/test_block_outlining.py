"""Tests for homogeneous repeated-block outlining (#213)."""

from __future__ import annotations

import numpy as np
import parakeet as par
from examples.nanogpt_functional import init_params, loss


def test_deep_transformer_outlining_scales_o1_and_matches_gradients():
  rng = np.random.default_rng(7)
  tokens = rng.integers(0, 32, size=(2, 8), dtype=np.int64)
  targets = rng.integers(0, 32, size=(2, 8), dtype=np.int64)
  mask = np.tril(np.ones((8, 8), dtype=np.bool_))

  jloss = par.jit(loss)
  p6 = init_params(32, 8, 16, 6, rng)
  p12 = init_params(32, 8, 16, 12, rng)

  spec6 = jloss.specialize(p6, tokens, targets, mask)
  spec12 = jloss.specialize(p12, tokens, targets, mask)

  # Repeated Transformer layers outline into a single shared sub-function
  assert spec6.ir.count("def sub_") >= 1
  assert spec6.ir.count("call_sub[") >= 4
  assert spec12.ir.count("def sub_") == spec6.ir.count("def sub_")
  assert spec12.ir.count("call_sub[") >= 10

  # O(1) IR growth from L=6 to L=12 (only extra CallSub lines, not unrolled layer bodies)
  ir6_lines = spec6.ir.count("\n")
  ir12_lines = spec12.ir.count("\n")
  assert ir12_lines - ir6_lines < 200

  # Exact forward + VJP gradient parity against un-outlined execution
  v_out, g_out = par.value_and_grad(loss)(p6, tokens, targets, mask)
  with par.options(skip_transforms=("block outlining",)):
    v_ref, g_ref = par.value_and_grad(loss)(p6, tokens, targets, mask)
  np.testing.assert_allclose(v_out, v_ref, rtol=1e-5, atol=1e-5)
  for k in ("wte", "wpe", "gf", "bf", "head"):
    np.testing.assert_allclose(g_out[k], g_ref[k], rtol=1e-4, atol=1e-5)
  for i in range(6):
    for k in g_out["blocks"][i]:
      np.testing.assert_allclose(g_out["blocks"][i][k], g_ref["blocks"][i][k], rtol=1e-4, atol=1e-5)


def test_algebraic_graph_lifts_outlined_subfunctions():
  from parakeet.transforms.algebraic_graph import lift_algebraic_graph
  from parakeet.transforms.algebraic_properties import _elaborate_no_jit
  from parakeet.transforms.outline import outline_repeated_blocks

  rng = np.random.default_rng(11)
  tokens = rng.integers(0, 32, size=(2, 8), dtype=np.int64)
  targets = rng.integers(0, 32, size=(2, 8), dtype=np.int64)
  mask = np.tril(np.ones((8, 8), dtype=np.bool_))
  p6 = init_params(32, 8, 16, 6, rng)

  el, arg_names, arg_keys = _elaborate_no_jit(loss, (p6, tokens, targets, mask), {})
  assert outline_repeated_blocks(el.function)
  assert len(el.function.subfunctions) >= 1
  leaves = [(f"p_{i}", p, 0) for i, p in enumerate(el.function.params)]
  graph = lift_algebraic_graph(el.function, leaves, {})
  assert any(k.startswith("sub_") for k in graph.nodes)


def test_wavefront_distinct_boundaries_get_distinct_outlining_keys():
  from parakeet.ndtypes import Int64
  from parakeet.syntax import ir
  from parakeet.transforms.outline import _canonical_slice

  def _make_wf(boundary_const: int):
    sc = ir.Scope("loop")
    n = ir.Var("n", Int64)
    i, j = ir.Var("i", Int64), ir.Var("j", Int64)
    p0 = ir.Var("p0", Int64)
    res = ir.Var("res", Int64)
    wf = ir.IndexWavefront(
      shape=(n, n),
      coords=(i, j),
      offsets=((1, 0),),
      predecessors=((p0,),),
      boundaries=((ir.Const(boundary_const, Int64),),),
      initial=(ir.Const(0, Int64),),
      body=[],
      next_vals=(p0,),
      results=(res,),
      scope=sc,
    )
    return wf, {i.uid, j.uid, p0.uid, res.uid}, [res]

  wf0, defs0, esc0 = _make_wf(0)
  wf1, defs1, esc1 = _make_wf(1)
  k0, _ = _canonical_slice([wf0], defs0, esc0, [])
  k1, _ = _canonical_slice([wf1], defs1, esc1, [])
  assert k0 != k1


def test_index_network_plan_handles_outlined_subfunction_without_dim_facts():
  from parakeet.ndtypes import Int64
  from parakeet.syntax import ir
  from parakeet.transforms.index_network import _plan

  n = ir.Var("n", Int64)
  sub = ir.Function(name="sub_0", params=[], body=[], results=[], scope=ir.Scope("fn"))
  sub.dim_samples[n.uid] = 64
  # Outlined subfunctions carry dim_samples without dim_facts; _plan must decline
  # gracefully instead of raising KeyError.
  assert _plan(sub, [(0, 1), (1, 2), (2, 3)], [n, n, n, n], [0, 3], None) is None


def test_fact_undo_log_rollback_and_replay():
  from parakeet.frontend.elab import Elaborator, ElabState, Options

  def dummy(x):
    return x

  el = Elaborator(dummy, (("x",), (("s", "i64"),), ()), ElabState(), Options())
  el.facts[1] = 2
  el.nonneg.add(10)
  el.not_one.add(20)
  assert el._fact_depth == 0
  assert el.facts._log is None

  # Nested LIFO rollback via in_block
  with el.in_block([]):
    el.facts[1] = 3
    el.facts[4] = 5
    el.nonneg.add(11)
    el.not_one.update((20, 21))
    assert el.facts == {1: 3, 4: 5}
    assert el.nonneg == {10, 11}
    assert el.not_one == {20, 21}
    with el.in_block([]):
      el.facts[4] = 9
      el.nonneg.add(12)
      assert el.facts[4] == 9 and 12 in el.nonneg
    assert el.facts[4] == 5 and 12 not in el.nonneg
  assert el.facts == {1: 2}
  assert el.nonneg == {10}
  assert el.not_one == {20}
  assert el._fact_depth == 0
  assert el.facts._log is None

  # Branch delta capture & replay (as used by exec_If / _finish_branch)
  mark = el._push_fact_scope()
  el.facts[7] = 8
  el.nonneg.add(77)
  then_delta = el._fact_log[mark:]
  el._undo_facts_to(mark)
  assert 7 not in el.facts and 77 not in el.nonneg
  el.facts[9] = 10
  el._undo_facts_to(mark)
  el._replay_facts(then_delta)
  el._pop_fact_scope(mark, rollback=False)
  assert el.facts == {1: 2, 7: 8}
  assert el.nonneg == {10, 77}
  assert el._fact_depth == 0


def test_reduce_values_fast_path_known_associative_combiners():
  from parakeet import prims
  from parakeet.lib.core import _fast_associative_combiner
  from parakeet.ndtypes import Bool, Float32, Int64, WeakInt

  assert _fast_associative_combiner(prims.UFUNCS["add"], WeakInt, Float32) == (Float32, True, "add")
  assert _fast_associative_combiner(prims.UFUNCS["add"], Bool, Bool) == (Bool, True, "or")
  assert _fast_associative_combiner(prims.UFUNCS["mul"], Float32, Float32) == (Float32, True, "mul")
  assert _fast_associative_combiner(prims.UFUNCS["max"], Float32, Float32) == (Float32, True, "max")
  assert _fast_associative_combiner(prims.UFUNCS["min"], Int64, Int64) == (Int64, True, "min")
  assert _fast_associative_combiner(prims.UFUNCS["bitand"], Int64, Int64) == (Int64, True, "bitand")
  assert _fast_associative_combiner(prims.UFUNCS["bitor"], Int64, Int64) == (Int64, True, "bitor")
  assert _fast_associative_combiner(prims.UFUNCS["bitxor"], Int64, Int64) == (Int64, True, "bitxor")
  assert _fast_associative_combiner(prims.UFUNCS["logaddexp"], Float32, Float32) == (Float32, True, "structured")
  assert _fast_associative_combiner(prims.UFUNCS["sub"], Float32, Float32) is None


def test_lazy_specialization_operators_and_wide_pk_entry_pragma():
  @par.jit
  def fused_sum(x):
    return np.sum(x * 2.0 + 1.0)

  x = np.arange(8, dtype=np.float32)
  spec = fused_sum.specialize(x)
  # Operators IR is not formatted eagerly during compilation
  assert spec.elaborated.operators is None
  ops_text = spec.operators
  assert "reduce " in ops_text and "fold(add" in ops_text
  # Cached after first access
  assert spec.elaborated.operators is ops_text
  assert spec.elaborated._operators_thunk is None

  # Wide outlined forward NanoGPT has no direct CPU inner loops in pk_entry
  rng = np.random.default_rng(13)
  tokens = rng.integers(0, 32, size=(2, 8), dtype=np.int64)
  targets = rng.integers(0, 32, size=(2, 8), dtype=np.int64)
  mask = np.tril(np.ones((8, 8), dtype=np.bool_))
  p6 = init_params(32, 8, 16, 6, rng)
  spec6 = par.jit(loss).specialize(p6, tokens, targets, mask)
  assert len(spec6.function.subfunctions) >= 1
  assert len(spec6.function.params) > 48
  assert "#pragma clang optimize off" in spec6.source
  # Ensure pragma wraps only pk_entry (after all pk_sub_* definitions)
  assert spec6.source.index("pk_sub_0(") < spec6.source.index("#pragma clang optimize off")
  assert spec6.source.index("#pragma clang optimize off") < spec6.source.index("PK_EXPORT int32_t pk_entry(")
