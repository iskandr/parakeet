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
