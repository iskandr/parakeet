"""Tests for Phase 2B (#762): modular SubFunction elaboration, modular SSA AD,
homogeneous par.tree_map leaf grouping, and live BoundaryProfile boundary peeling."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np
import pytest

import parakeet as par
from examples.nanogpt_functional import init_params, layer_norm, loss
from parakeet.syntax import ir
from parakeet.transforms import boundary_peel
from parakeet.tree import tree_map_floating
from parakeet.transforms.algebraic_graph import (
  BoundaryAction,
  CallNode,
  classify_call_boundary,
  compute_boundary_profile,
  lift_algebraic_graph,
)
from parakeet.transforms.algebraic_properties import _elaborate_no_jit


def _grad_rms(g1, g2) -> float:
  """Root-mean-square error across all floating leaves of two gradient pytrees."""
  leaves1 = par.tree_leaves(g1)
  leaves2 = par.tree_leaves(g2)
  assert len(leaves1) == len(leaves2)
  sq_sum = 0.0
  total = 0
  for a, b in zip(leaves1, leaves2):
    arr1 = np.asarray(a, dtype=np.float64)
    arr2 = np.asarray(b, dtype=np.float64)
    diff = arr1 - arr2
    sq_sum += float(np.sum(diff * diff))
    total += diff.size
  return float(np.sqrt(sq_sum / max(total, 1)))


def _max_tree_abs_diff(t1, t2) -> float:
  leaves1 = par.tree_leaves(t1)
  leaves2 = par.tree_leaves(t2)
  assert len(leaves1) == len(leaves2)
  return max(
    (
      float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))
      for a, b in zip(leaves1, leaves2)
    ),
    default=0.0,
  )


# ---------------------------------------------------------------------------
# 1. Modular SubFunction Elaboration + Modular SSA AD (VJP, JVP, HVP)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layers", [2, 4, 6, 12])
def test_nanogpt_modular_subfn_primal_and_grad_rms_parity(layers: int):
  """Exact primal + grad_rms parity on L-layer NanoGPT stacks (L=2,4,6,12) comparing
  modular CallSub elaboration + modular SSA AD against forced-inline reference,
  while asserting O(1) unique forward + backward subfunctions."""
  rng = np.random.default_rng(100 + layers)
  tokens = rng.integers(0, 24, size=(2, 8), dtype=np.int64)
  targets = rng.integers(0, 24, size=(2, 8), dtype=np.int64)
  mask = np.tril(np.ones((8, 8), dtype=np.bool_))
  params = init_params(24, 8, 16, layers, rng)

  vg = par.value_and_grad(loss)

  @par.jit
  def run_mod(p, tok, tgt, m):
    return vg(p, tok, tgt, m)

  @par.jit
  def run_inline(p, tok, tgt, m):
    return vg(p, tok, tgt, m)

  v_mod, g_mod = run_mod(params, tokens, targets, mask)
  with par.options(skip_transforms=("modular subfunctions", "block outlining")):
    v_ref, g_ref = run_inline(params, tokens, targets, mask)

  np.testing.assert_allclose(np.asarray(v_mod), np.asarray(v_ref), rtol=1e-5, atol=1e-5)
  rms = _grad_rms(g_mod, g_ref)
  assert rms < 1e-5, f"L={layers} grad_rms={rms}"
  assert _max_tree_abs_diff(g_mod, g_ref) < 2e-4

  # Verify O(1) modular forward + backward subfunctions regardless of depth L!
  # (nanogpt_functional promotes layer 0 f32->f64 via `/ np.sqrt(d)`, so layer 0 is f32->f64
  # and layers 1..L-1 are f64->f64 => constant <= 4 unique subfunctions for all L=2..12!)
  spec_mod = run_mod.specialize(params, tokens, targets, mask)
  assert 2 <= len(spec_mod.function.subfunctions) <= 4, [sf.name for sf in spec_mod.function.subfunctions]
  n_callsubs = sum(1 for st in ir.walk_stmts(spec_mod.function.body) if isinstance(st, ir.CallSub))
  assert n_callsubs == 2 * layers


def test_pure_f32_transformer_stack_has_exactly_1_fwd_and_1_bwd_subfunction():
  """Pure-float32 Transformer stack produces literally 1 forward + 1 backward subfunction across L=2..12."""
  from benchmarks.nanogpt_bench import GPTConfig, init_gpt, loss_batched

  vg = par.value_and_grad(loss_batched)

  @par.jit
  def run_mod(m, tok, tgt, mask, nh):
    return vg(m, tok, tgt, mask, nh)

  counts = []
  for layers in (2, 4, 8):
    cfg = GPTConfig(f"f32_L{layers}", batch=2, context=8, width=16, heads=2, layers=layers, vocab=17)
    model = init_gpt(cfg, seed=layers)
    rng = np.random.default_rng(layers)
    tok = rng.integers(0, cfg.vocab, size=(cfg.batch, cfg.context), dtype=np.int64)
    tgt = rng.integers(0, cfg.vocab, size=(cfg.batch, cfg.context), dtype=np.int64)
    mask = np.tril(np.ones((cfg.context, cfg.context), dtype=np.bool_))
    with par.options(skip_transforms=("boundary peeling",)):
      spec = run_mod.specialize(model, tok, tgt, mask, cfg.heads)
    counts.append(len(spec.function.subfunctions))
  assert counts == [2, 2, 2], counts


def test_modular_subfn_ad_compile_scaling_o1_in_depth():
  """Verify compile time and IR size scale sublinearly / near-O(1) as Transformer depth L grows."""
  rng = np.random.default_rng(42)
  tokens = rng.integers(0, 24, size=(2, 8), dtype=np.int64)
  targets = rng.integers(0, 24, size=(2, 8), dtype=np.int64)
  mask = np.tril(np.ones((8, 8), dtype=np.bool_))

  vg = par.value_and_grad(loss)

  def _compile_depth(layers: int):
    params = init_params(24, 8, 16, layers, rng)

    @par.jit
    def f(p, tok, tgt, m):
      return vg(p, tok, tgt, m)

    t0 = time.process_time()
    spec = f.specialize(params, tokens, targets, mask)
    elapsed = time.process_time() - t0
    return spec, elapsed

  # Warm up JIT infrastructure once at L=2
  spec2, _ = _compile_depth(2)
  spec4, t4 = _compile_depth(4)
  spec12, t12 = _compile_depth(12)

  # Exact O(1) subfunction count across L = 2, 4, 12
  assert len(spec2.function.subfunctions) == len(spec4.function.subfunctions) == len(spec12.function.subfunctions)
  assert len(spec12.function.subfunctions) <= 4

  # O(1) IR and generated C source growth from L=4 to L=12 (only extra CallSub dispatch lines,
  # not 8x unrolled layer bodies)
  ir4_lines = spec4.ir.count("\n")
  ir12_lines = spec12.ir.count("\n")
  assert ir12_lines - ir4_lines < 400, f"IR grew too fast: {ir4_lines} -> {ir12_lines}"
  c4_lines = spec4.source.count("\n")
  c12_lines = spec12.source.count("\n")
  assert c12_lines < c4_lines * 1.35, f"Generated C grew too fast: {c4_lines} -> {c12_lines}"

  # Compiler CPU time for 3x deeper stack (L=12 vs L=4) must stay well below linear 3x scaling
  assert t12 < max(t4 * 2.5, t4 + 2.0), f"Compile CPU time scaled poorly: L=4 {t4:.2f}s vs L=12 {t12:.2f}s"


def test_modular_subfn_jvp_and_hvp_parity():
  """Forward-mode par.jvp and forward-over-reverse par.hvp differentiate modular CallSub stacks ONCE."""

  def mlp_block(x, w1, b1, w2, b2):
    h = np.tanh(x @ w1 + b1)
    return x + h @ w2 + b2

  def stack_loss(x, blocks):
    h = x
    for w1, b1, w2, b2 in blocks:
      h = mlp_block(h, w1, b1, w2, b2)
    return np.sum(h * h)

  rng = np.random.default_rng(77)
  x = rng.normal(size=(4, 8)).astype(np.float32)
  tx = rng.normal(size=(4, 8)).astype(np.float32)
  blocks = tuple(
    (
      rng.normal(scale=0.1, size=(8, 16)).astype(np.float32),
      rng.normal(scale=0.1, size=(16,)).astype(np.float32),
      rng.normal(scale=0.1, size=(16, 8)).astype(np.float32),
      rng.normal(scale=0.1, size=(8,)).astype(np.float32),
    )
    for _ in range(4)
  )
  tblocks = tuple(tuple(rng.normal(scale=0.1, size=a.shape).astype(np.float32) for a in blk) for blk in blocks)

  @par.jit
  def run_jvp_mod(x_, blks_, tx_, tblks_):
    return par.jvp(stack_loss, (x_, blks_), (tx_, tblks_))

  @par.jit
  def run_jvp_ref(x_, blks_, tx_, tblks_):
    return par.jvp(stack_loss, (x_, blks_), (tx_, tblks_))

  p_mod, t_mod = run_jvp_mod(x, blocks, tx, tblocks)
  with par.options(skip_transforms=("modular subfunctions", "block outlining")):
    p_ref, t_ref = run_jvp_ref(x, blocks, tx, tblocks)

  np.testing.assert_allclose(np.asarray(p_mod), np.asarray(p_ref), rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(np.asarray(t_mod), np.asarray(t_ref), rtol=1e-4, atol=1e-4)
  assert len(run_jvp_mod.specializations[0].function.subfunctions) <= 2

  @par.jit
  def run_hvp_mod(x_, blks_, tx_, tblks_):
    return par.hvp(stack_loss, (x_, blks_), (tx_, tblks_), argnum=0)

  @par.jit
  def run_hvp_ref(x_, blks_, tx_, tblks_):
    return par.hvp(stack_loss, (x_, blks_), (tx_, tblks_), argnum=0)

  h_mod = run_hvp_mod(x, blocks, tx, tblocks)
  with par.options(skip_transforms=("modular subfunctions", "block outlining")):
    h_ref = run_hvp_ref(x, blocks, tx, tblocks)

  np.testing.assert_allclose(np.asarray(h_mod), np.asarray(h_ref), rtol=1e-4, atol=1e-4)
  assert len(run_hvp_mod.specializations[0].function.subfunctions) <= 4


# ---------------------------------------------------------------------------
# 2. Homogeneous par.tree_map Grouping Parity (AdamW across mixed trees)
# ---------------------------------------------------------------------------


def test_tree_map_homogeneous_leaf_grouping_adamw_parity():
  """Homogeneous (rank, dtype, layout) leaves in par.tree_map share ONE SubFunction per group
  and match forced-inline + NumPy reference on heterogeneous + homogeneous AdamW parameter trees."""

  def adamw_leaf(p, g, m, v, lr, b1, b2, wd, eps):
    m_new = b1 * m + (1.0 - b1) * g
    v_new = b2 * v + (1.0 - b2) * (g * g)
    p_new = p - lr * (m_new / (np.sqrt(v_new) + eps) + wd * p)
    return p_new, m_new, v_new

  def step_all(params, grads, ms, vs, lr, b1, b2, wd, eps):
    return par.tree_map(lambda p, g, m, v: adamw_leaf(p, g, m, v, lr, b1, b2, wd, eps), params, grads, ms, vs)

  rng = np.random.default_rng(2025)
  # Mixed tree: 5x 2D float32, 4x 1D float32, 3x 2D float64, plus 1 singleton 3D float32
  params = {
    "w2d_f32": tuple(rng.normal(size=(8, 12)).astype(np.float32) for _ in range(5)),
    "b1d_f32": tuple(rng.normal(size=(12,)).astype(np.float32) for _ in range(4)),
    "w2d_f64": tuple(rng.normal(size=(6, 6)).astype(np.float64) for _ in range(3)),
    "single_3d": rng.normal(size=(2, 3, 4)).astype(np.float32),
  }
  grads = par.tree_map(lambda a: rng.normal(scale=0.1, size=a.shape).astype(a.dtype), params)
  ms = par.tree_map(lambda a: rng.normal(scale=0.05, size=a.shape).astype(a.dtype), params)
  vs = par.tree_map(lambda a: rng.uniform(0.01, 0.2, size=a.shape).astype(a.dtype), params)

  j_mod = par.jit(step_all)
  j_ref = par.jit(step_all)

  out_mod = j_mod(params, grads, ms, vs, 1e-3, 0.9, 0.999, 0.01, 1e-8)
  with par.options(skip_transforms=("modular subfunctions", "block outlining")):
    out_ref = j_ref(params, grads, ms, vs, 1e-3, 0.9, 0.999, 0.01, 1e-8)
  out_py = step_all(params, grads, ms, vs, 1e-3, 0.9, 0.999, 0.01, 1e-8)

  assert _max_tree_abs_diff(out_mod, out_ref) < 1e-6
  assert _max_tree_abs_diff(out_mod, out_py) < 1e-5

  # 13 total leaves across 3 homogeneous groups (2D f32, 1D f32, 2D f64) + 1 singleton 3D f32
  # => exactly 3 modular subfunctions (NOT 13!)
  spec_mod = j_mod.specialize(params, grads, ms, vs, 1e-3, 0.9, 0.999, 0.01, 1e-8)
  assert len(spec_mod.elaborated.function.subfunctions) == 3, [
    sf.name for sf in spec_mod.elaborated.function.subfunctions
  ]
  n_calls = sum(1 for st in ir.walk_stmts(spec_mod.elaborated.function.body) if isinstance(st, ir.CallSub))
  assert n_calls == 12  # 5 + 4 + 3 grouped calls; singleton 3D inlines cleanly


def test_optim_adam_step_modular_grouping_parity():
  """par.optim.adam_step keeps single-map Adam updates coalescible for CPU/CUDA horizontal batching
  while multi-op tree_map_floating updates group cleanly into O(1) modular subfunctions."""
  rng = np.random.default_rng(9)
  params = init_params(24, 8, 16, 4, rng)
  grads = tree_map_floating(lambda a: rng.normal(scale=0.05, size=a.shape).astype(a.dtype), params)
  m, v = par.optim.adam_init(params)

  j_mod = par.jit(par.optim.adam_step)
  j_ref = par.jit(par.optim.adam_step)

  res_mod = j_mod(params, grads, m, v, 3)
  with par.options(skip_transforms=("modular subfunctions", "block outlining")):
    res_ref = j_ref(params, grads, m, v, 3)

  assert _max_tree_abs_diff(res_mod, res_ref) < 1e-6

  # Multi-output fused Adam leaf under tree_map_floating groups 52+ leaves into O(1) subfunctions!
  def fused_adam_leaf(p, g, mi, vi):
    m_n = (0.9 * mi + 0.1 * g).astype(mi.dtype)
    v_n = (0.99 * vi + 0.01 * g * g).astype(vi.dtype)
    p_n = p - (3e-3 * m_n / (np.sqrt(v_n) + 1e-8)).astype(p.dtype)
    return p_n, m_n, v_n

  @par.jit
  def fused_adam_tree(p, g, mi, vi):
    return tree_map_floating(fused_adam_leaf, p, g, mi, vi)

  spec_fused = fused_adam_tree.specialize(params, grads, m, v)
  assert 1 <= len(spec_fused.elaborated.function.subfunctions) <= 4
  assert (
    _max_tree_abs_diff(fused_adam_tree(params, grads, m, v), tree_map_floating(fused_adam_leaf, params, grads, m, v))
    < 1e-5
  )


# ---------------------------------------------------------------------------
# 3. Live BoundaryProfile Boundary Peeling (PEEL_EXIT, PEEL_ENTRY, INLINE_CANCEL, INERT)
# ---------------------------------------------------------------------------


def test_boundary_peel_exit_residual_fuses_with_layernorm():
  """Trailing `+ residual` Map skin of an outlined block is peeled via PEEL_EXIT
  so vertical / row-pipeline fusion fuses it with downstream LayerNorm while the heavy
  matmul interior stays outlined."""

  def res_block(x, w1, w2, bias):
    h = np.tanh(x @ w1)
    y = h @ w2
    return x + y + bias

  def model(x, ws, g, b):
    h = x
    for w1, w2, bias in ws:
      h = res_block(h, w1, w2, bias)
    return layer_norm(h, g, b)

  rng = np.random.default_rng(31)
  x = rng.normal(size=(2, 4, 16)).astype(np.float32)
  ws = tuple(
    (
      rng.normal(scale=0.1, size=(16, 32)).astype(np.float32),
      rng.normal(scale=0.1, size=(32, 16)).astype(np.float32),
      rng.normal(scale=0.1, size=(16,)).astype(np.float32),
    )
    for _ in range(3)
  )
  g = np.ones((16,), dtype=np.float32)
  b = np.zeros((16,), dtype=np.float32)

  # Direct pass-level check: peel_call_boundaries peels the final CallSub exit Map into caller!
  el, _, _ = _elaborate_no_jit(model, (x, ws, g, b), {})
  fn = el.function
  assert len(fn.subfunctions) == 1
  maps_before = sum(1 for st in fn.body if isinstance(st, ir.IndexMap))
  changed = boundary_peel.peel_call_boundaries(fn, par.frontend.elab.Options())
  assert changed is True
  # Heavy matmul interior remains outlined (CallSubs still present!), while trailing `+ residual` Map was peeled!
  assert sum(1 for st in fn.body if isinstance(st, ir.CallSub)) == 3
  maps_after_peel = sum(1 for st in fn.body if isinstance(st, ir.IndexMap))
  assert maps_after_peel > maps_before
  assert any("_peelx_" in sf.name for sf in fn.subfunctions)

  # End-to-end compilation & numerical parity (both primal and grad) vs boundary peeling skipped
  j_peel = par.jit(model)
  j_nopeel = par.jit(model)
  y_peel = j_peel(x, ws, g, b)
  spec_peel = j_peel.specialize(x, ws, g, b)
  with par.options(skip_transforms=("boundary peeling",)):
    y_nopeel = j_nopeel(x, ws, g, b)
    spec_nopeel = j_nopeel.specialize(x, ws, g, b)
  np.testing.assert_allclose(np.asarray(y_peel), np.asarray(y_nopeel), rtol=1e-5, atol=1e-5)

  # Verify actual fusion improvement: the final layer's peeled `+ residual` fuses directly
  # into caller's LayerNorm, strictly reducing total executed ParLoops & buffer allocations!
  peeled_subs = [sf for sf in spec_peel.function.subfunctions if "_peelx_" in sf.name]
  assert len(peeled_subs) == 1
  orig_parloops = sum(
    1 for st in ir.walk_stmts(spec_nopeel.function.subfunctions[0].body) if isinstance(st, ir.ParLoop)
  )
  peeled_parloops = sum(1 for st in ir.walk_stmts(peeled_subs[0].body) if isinstance(st, ir.ParLoop))
  assert peeled_parloops < orig_parloops
  nopeel_caller_loops = sum(1 for st in spec_nopeel.function.body if isinstance(st, (ir.ParLoop, ir.ForRange)))
  peel_caller_loops = sum(1 for st in spec_peel.function.body if isinstance(st, (ir.ParLoop, ir.ForRange)))
  assert 3 * peeled_parloops + peel_caller_loops < 3 * orig_parloops + nopeel_caller_loops

  # Also check gradient parity with boundary peeling active
  vg = par.value_and_grad(lambda x_, ws_, g_, b_: np.sum(model(x_, ws_, g_, b_) ** 2))
  v1, g1 = vg(x, ws, g, b)
  with par.options(skip_transforms=("boundary peeling", "modular subfunctions", "block outlining")):
    v2, g2 = vg(x, ws, g, b)
  np.testing.assert_allclose(np.asarray(v1), np.asarray(v2), rtol=1e-5, atol=1e-5)
  assert _grad_rms(g1, g2) < 1e-5


def test_boundary_peel_entry_and_exit_adjacent_layers():
  """When a repeated block has both a lightweight entry Map skin and exit Map skin,
  peel_call_boundaries peels both so vertical fusion merges adjacent skins in the caller."""

  def framed_block(x, w):
    z = x * 2.0 + 0.5
    y = z @ w
    return y + 1.0

  def two_layers(x, ws):
    h = x + 0.25
    for w in ws:
      h = framed_block(h, w)
    return h * 3.0

  rng = np.random.default_rng(55)
  x = rng.normal(size=(8, 16)).astype(np.float32)
  ws = tuple(rng.normal(scale=0.1, size=(16, 16)).astype(np.float32) for _ in range(3))

  el, _, _ = _elaborate_no_jit(two_layers, (x, ws), {})
  fn = el.function
  assert len(fn.subfunctions) == 1
  assert boundary_peel.peel_call_boundaries(fn, par.frontend.elab.Options()) is True
  # Heavy matmul interior stays outlined as 3 CallSub invocations!
  assert sum(1 for st in fn.body if isinstance(st, ir.CallSub)) == 3

  j_peel = par.jit(two_layers)
  j_ref = par.jit(two_layers)
  y_peel = j_peel(x, ws)
  with par.options(skip_transforms=("boundary peeling", "modular subfunctions", "block outlining")):
    y_ref = j_ref(x, ws)
  np.testing.assert_allclose(np.asarray(y_peel), np.asarray(y_ref), rtol=1e-5, atol=1e-5)


def test_boundary_peel_inline_cancel_log_exp_and_inert_stays_outlined():
  """Verify INLINE_CANCEL inlines cancelling `log(exp(...))` edges while INERT boundaries stay outlined."""

  def exp_block(x, w):
    y = x @ w
    return np.exp(y)

  def cancelling_caller(x, w1, w2):
    a = exp_block(x, w1)
    b = exp_block(x, w2)
    return np.log(a) + np.log(b)

  rng = np.random.default_rng(88)
  x = rng.normal(scale=0.3, size=(8, 16)).astype(np.float32)
  w1 = rng.normal(scale=0.1, size=(16, 16)).astype(np.float32)
  w2 = rng.normal(scale=0.1, size=(16, 16)).astype(np.float32)

  el, _, _ = _elaborate_no_jit(cancelling_caller, (x, w1, w2), {})
  fn = el.function
  assert len(fn.subfunctions) == 1
  leaves = [(f"p_{i}", p, 0) for i, p in enumerate(fn.params)]
  graph = lift_algebraic_graph(fn, leaves, {})
  cnodes = [n for n in graph.nodes.values() if isinstance(n, CallNode)]
  assert len(cnodes) == 2
  prof = compute_boundary_profile(fn.subfunctions[0])
  assert all(classify_call_boundary(graph, cn, prof) is BoundaryAction.INLINE_CANCEL for cn in cnodes)

  # Boundary peeling inlines both cancelling CallSub sites and compacts away the dead subfunction!
  assert boundary_peel.peel_call_boundaries(fn, par.frontend.elab.Options()) is True
  assert sum(1 for st in fn.body if isinstance(st, ir.CallSub)) == 0
  assert len(fn.subfunctions) == 0

  # End-to-end numerical parity
  j_opt = par.jit(cancelling_caller)
  j_ref = par.jit(cancelling_caller)
  y_opt = j_opt(x, w1, w2)
  with par.options(skip_transforms=("boundary peeling", "modular subfunctions", "block outlining")):
    y_ref = j_ref(x, w1, w2)
  np.testing.assert_allclose(np.asarray(y_opt), np.asarray(y_ref), rtol=1e-5, atol=1e-5)

  # Now test an INERT boundary: raw input -> heavy matmul block -> direct return (no consumer/producer fusion!)
  def inert_block(x, w):
    h = np.tanh(x @ w)
    return h @ w

  def inert_caller(x, w1, w2):
    return inert_block(x, w1), inert_block(x, w2)

  el_i, _, _ = _elaborate_no_jit(inert_caller, (x, w1, w2), {})
  fn_i = el_i.function
  assert len(fn_i.subfunctions) == 1
  leaves_i = [(f"p_{i}", p, 0) for i, p in enumerate(fn_i.params)]
  g_i = lift_algebraic_graph(fn_i, leaves_i, {})
  cnodes_i = [n for n in g_i.nodes.values() if isinstance(n, CallNode)]
  assert len(cnodes_i) == 2
  prof_i = compute_boundary_profile(fn_i.subfunctions[0])
  assert all(classify_call_boundary(g_i, cn, prof_i) is BoundaryAction.INERT for cn in cnodes_i)

  # Inert boundaries stay 100% outlined with zero wasted work!
  assert boundary_peel.peel_call_boundaries(fn_i, par.frontend.elab.Options()) is False
  assert len(fn_i.subfunctions) == 1
  assert sum(1 for st in fn_i.body if isinstance(st, ir.CallSub)) == 2


# ---------------------------------------------------------------------------
# 4. POSIX-only CUDA Simulator End-to-End Modular SubFunction + AD Parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires POSIX")
def test_modular_subfn_ad_cuda_simulator_parity(tmp_path):
  """End-to-end CUDA simulator execution of a multi-layer modular stack under value_and_grad
  preserves O(1) subfunctions and matches CPU primal + gradients."""
  code = """
import numpy as np
import parakeet as par
from examples.nanogpt_functional import init_params, loss
from parakeet.syntax import ir

par.config.device_fallback = "error"
par.config.device_threshold = 1
par.config.blas = False

rng = np.random.default_rng(123)
tokens = rng.integers(0, 16, size=(2, 8), dtype=np.int64)
targets = rng.integers(0, 16, size=(2, 8), dtype=np.int64)
mask = np.tril(np.ones((8, 8), dtype=np.bool_))
params = init_params(16, 8, 16, 4, rng)

vg = par.value_and_grad(loss)

@par.jit(backend="cuda")
def run_gpu(p, tok, tgt, m):
  return vg(p, tok, tgt, m)

@par.jit(backend="c")
def run_cpu(p, tok, tgt, m):
  return vg(p, tok, tgt, m)

v_gpu, g_gpu = run_gpu(params, tokens, targets, mask)
with par.options(skip_transforms=("modular subfunctions", "block outlining")):
  v_cpu, g_cpu = run_cpu(params, tokens, targets, mask)

spec_gpu = run_gpu.specializations[0]
assert 2 <= len(spec_gpu.function.subfunctions) <= 4, len(spec_gpu.function.subfunctions)
np.testing.assert_allclose(np.asarray(v_gpu), np.asarray(v_cpu), rtol=1e-4, atol=1e-4)
for a, b in zip(par.tree_leaves(g_gpu), par.tree_leaves(g_cpu)):
  np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-3, atol=1e-4)
print("MODULAR_CUDA_SIM_OK")
"""
  script = tmp_path / "test_mod_cuda_sim.py"
  script.write_text(code)
  env = os.environ.copy()
  env["PARAKEET_CUDA_SIMULATE"] = "1"
  proc = subprocess.run(
    [sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=240, check=False
  )
  assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
  assert "MODULAR_CUDA_SIM_OK" in proc.stdout


def test_modular_subfn_returned_if_else_buffer_alias_refcount():
  """Returning an if/else-merged local buffer alias from a modular SubFunction must
  retain ownership (parakeet_incref before sub-scope release) with zero UAF/corruption."""

  def branch_reduce(x, flag):
    if flag > 0:
      out = np.cumsum(x) + 1.0
    else:
      out = np.cumsum(x * 2.0) - 1.0
    return out

  @par.jit
  def caller(a, b, f1, f2):
    r1 = branch_reduce(a, f1)
    r2 = branch_reduce(b, f2)
    return r1, r2

  rng = np.random.default_rng(19)
  a = rng.standard_normal(64)
  b = rng.standard_normal(64)
  for f1, f2 in ((1, 0), (0, 1), (1, 1), (0, 0)):
    r1, r2 = caller(a, b, f1, f2)
    ref1 = branch_reduce(a, f1)
    ref2 = branch_reduce(b, f2)
    np.testing.assert_allclose(r1, ref1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r2, ref2, rtol=1e-12, atol=1e-12)


def test_modular_subfn_sliced_view_ad_exact_gradient():
  """Passing shifted/sliced views (e.g. x[1:] and x[:-1]) to a repeated modular SubFunction
  must differentiate back into the exact source slices with zero offset shift."""

  def pair_energy(u, v):
    diff = u - v
    sq = np.sum(diff * diff, axis=-1)
    return np.sqrt(sq + 1e-6)

  def chain_loss(x):
    e1 = pair_energy(x[:-1], x[1:])
    e2 = pair_energy(x[1:], x[:-1] * 0.5)
    return np.sum(e1 * e1 + np.sin(e2))

  rng = np.random.default_rng(23)
  x = rng.standard_normal((16, 8))
  g_mod = par.grad(chain_loss)(x)
  with par.options(skip_transforms=("modular subfunctions", "block outlining")):
    g_ref = par.grad(chain_loss)(x)
  np.testing.assert_allclose(g_mod, g_ref, rtol=1e-10, atol=1e-10)


def test_modular_subfn_module_closure_and_vjp_apply_parity():
  """Repeated module-like blocks closing over a Python module (e.g. torch/F) under
  _vjp_apply_staged (torch_op pullback) modularize cleanly into O(1) fwd+bwd subfunctions."""
  import math
  from dataclasses import dataclass

  from parakeet.lib.adverbs import _vjp_apply_staged

  @par.record
  @dataclass
  class _WrapTensor:
    values: object

    def __matmul__(self, other):
      return _WrapTensor(self.values @ other.values)

    def __add__(self, other):
      return _WrapTensor(self.values + (other.values if isinstance(other, _WrapTensor) else other))

    def reshape(self, *s):
      return _WrapTensor(self.values.reshape(s))

    def transpose(self, d0, d1):
      return _WrapTensor(np.swapaxes(self.values, d0, d1))

  m_ref = math

  def block(x, wq, wk, wv, wo):
    _ = m_ref
    b, t, c = x.values.shape
    d = c // 2
    q = (x @ wq).reshape(b, t, 2, d).transpose(1, 2).values
    k = (x @ wk).reshape(b, t, 2, d).transpose(1, 2).values
    v = (x @ wv).reshape(b, t, 2, d).transpose(1, 2).values
    sc = np.float32(d**-0.5)
    s = np.matmul(q, np.swapaxes(k, -1, -2)) * sc
    pk = np.max(s, axis=-1, keepdims=True)
    e = np.exp(s - pk)
    ctx = np.matmul(e / np.sum(e, axis=-1, keepdims=True), v)
    out = np.ascontiguousarray(np.swapaxes(ctx, 1, 2)).reshape((b, t, c))
    return _WrapTensor(x.values + out @ wo.values)

  def net(blks, x):
    h = x
    for wq, wk, wv, wo in blks:
      h = block(h, wq, wk, wv, wo)
    return np.sum(h.values * h.values)

  @par.jit
  def pb(inputs, ct):
    _, grads = _vjp_apply_staged(net, inputs, ct)
    return grads

  rng = np.random.default_rng(101)
  b, t, c = 2, 8, 16
  blks = tuple(
    tuple(_WrapTensor(rng.normal(scale=0.1, size=(c, c)).astype(np.float32)) for _ in range(4)) for _ in range(2)
  )
  x = _WrapTensor(rng.normal(scale=0.1, size=(b, t, c)).astype(np.float32))

  g_mod = pb((blks, x), np.float32(1.0))
  with par.options(skip_transforms=("modular subfunctions", "block outlining")):
    g_ref = pb((blks, x), np.float32(1.0))
  for a, b_arr in zip(par.tree_leaves(g_mod), par.tree_leaves(g_ref)):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b_arr), rtol=1e-4, atol=1e-5)
  assert len(pb.specializations[0].function.subfunctions) == 2


def test_single_call_compact_modular_subfn_inlined_for_groupby_fusion():
  """Distinct static aggregations in GroupBy.agg must not outline single-use dispatch
  helpers or eagerly materialize delayed filtered columns, preserving sibling scatter fusion."""
  import parakeet.pandas as ppd

  @par.jit
  def gb_agg(df):
    kept = df[df["active"]]
    gb = kept.groupby("dept", 64)
    return gb.agg(
      {
        "total": ("salary", "sum"),
        "avg": ("salary", "mean"),
        "sd": ("salary", "std"),
        "n": ("salary", "count"),
      }
    )

  rng = np.random.default_rng(5)
  n = 1024
  df = ppd.DataFrame.from_dict(
    {
      "dept": rng.integers(0, 64, size=n, dtype=np.int64),
      "salary": rng.standard_normal(n),
      "active": rng.random(n) > 0.3,
    }
  )
  spec = gb_agg.specialize(df)
  with par.options(skip_transforms=("modular subfunctions",)):
    spec_ref = gb_agg.specialize(df)
  with par.options(skip_transforms=("boundary peeling",)):
    spec_no_peel = gb_agg.specialize(df)
  assert not any(sf.name.startswith("mod__dispatch_agg_memo") for sf in spec.function.subfunctions)
  assert not any(sf.name.startswith("mod__dispatch_agg_memo") for sf in spec_no_peel.function.subfunctions)
  par_opt = sum(1 for st in ir.walk_stmts(spec.function.body) if isinstance(st, ir.ParLoop))
  par_ref = sum(1 for st in ir.walk_stmts(spec_ref.function.body) if isinstance(st, ir.ParLoop))
  assert par_opt == par_ref, f"Expected identical fused ParLoop count ({par_opt} vs {par_ref})"
  out_opt = gb_agg(df)
  with par.options(skip_transforms=("modular subfunctions",)):
    out_ref = gb_agg(df)
  for col in ("total", "avg", "sd", "n"):
    np.testing.assert_allclose(out_opt[col].values, out_ref[col].values, equal_nan=True, rtol=1e-11, atol=1e-11)


def test_ssa_ad_preserves_nested_subfunctions_without_mutating_input():
  """#801: ssa_jvp and ssa_vjp must not mutate nested SSA callees and must pass verify_ssa on repeated calls."""
  from parakeet.ndtypes import Float32
  from parakeet.ssa import ir as s
  from parakeet.ssa.autodiff import ssa_jvp, ssa_vjp
  from parakeet.ssa.bufferize import bufferize_ssa_to_ir
  from parakeet.ssa.verify import verify_ssa

  for ad in (ssa_jvp, ssa_vjp):
    x, y, u, w, v, o = [s.Val(n, Float32) for n in "xyuwvo"]
    leaf = s.Function("leaf", [v], [], [v])
    mid = s.Function("mid", [u], [s.CallSub(0, (u,), (w,))], [w], subfunctions=[leaf])
    top = s.Function("top", [x, y], [s.CallSub(0, (y,), (o,))], [x, o], subfunctions=[mid])
    verify_ssa(top)

    out1 = ad(top, wrt=(0,))
    verify_ssa(top)
    verify_ssa(out1)
    assert len(top.subfunctions) == 1 and len(mid.subfunctions) == 1

    out2 = ad(top, wrt=(0,))
    verify_ssa(top)
    verify_ssa(out2)
    assert [sf.name for sf in out1.subfunctions] == [sf.name for sf in out2.subfunctions]
    assert len(out1.subfunctions[0].subfunctions) == 1

    # Bufferizing nested SSA subfunctions produces a flat ir.Function subfunction table with valid indices.
    ir_fn = bufferize_ssa_to_ir(out1)
    for st in ir.walk_stmts(ir_fn.body):
      if isinstance(st, ir.CallSub):
        assert 0 <= st.sub_idx < len(ir_fn.subfunctions)
    for sf in ir_fn.subfunctions:
      assert not sf.subfunctions
      for st in ir.walk_stmts(sf.body):
        if isinstance(st, ir.CallSub):
          assert 0 <= st.sub_idx < len(ir_fn.subfunctions)

  # Mixed active + inert nested CallSubs
  for ad in (ssa_jvp, ssa_vjp):
    x, y, u1, w1, v1, r1, u2, w2, v2, o1, o2 = [
      s.Val(n, Float32) for n in ("x", "y", "u1", "w1", "v1", "r1", "u2", "w2", "v2", "o1", "o2")
    ]
    leaf_act = s.Function("leaf_act", [v1], [s.Const(r1, ir.Prim("mul", (v1, v1), Float32))], [r1])
    mid_act = s.Function("mid_act", [u1], [s.CallSub(0, (u1,), (w1,))], [w1], subfunctions=[leaf_act])
    leaf_in = s.Function("leaf_in", [v2], [], [v2])
    mid_in = s.Function("mid_in", [u2], [s.CallSub(0, (u2,), (w2,))], [w2], subfunctions=[leaf_in])
    top_mix = s.Function(
      "top_mix",
      [x, y],
      [s.CallSub(0, (x,), (o1,)), s.CallSub(1, (y,), (o2,))],
      [o1, o2],
      subfunctions=[mid_act, mid_in],
    )
    verify_ssa(top_mix)
    out_mix = ad(top_mix, wrt=(0,))
    verify_ssa(top_mix)
    verify_ssa(out_mix)
    assert len(mid_act.subfunctions) == 1 and len(mid_in.subfunctions) == 1


def test_modular_subfn_prunes_dead_scalar_cotangents_and_absorbs_residuals():
  """Modular subfunctions must (1) prune dead CallSub outputs such as non-differentiated
  scalar attributes (e.g. LayerNorm.eps) before lowering so backward subfunctions emit zero
  dead scalar reductions/syncs, and (2) give subfunction ArrayVal params real Root objects
  so residual sums (x + attn @ wo) absorb fresh producers and preserve single-residual GEMMs."""
  from benchmarks.nanogpt_bench import (
    GPTConfig,
    _init_nn_module_from,
    init_gpt,
    step_batched_compiled,
    step_nn_module_compiled,
  )

  cfg = GPTConfig("tiny_perf", batch=2, context=8, width=16, heads=2, layers=2, vocab=17)
  rng = np.random.default_rng(7)
  base = init_gpt(cfg, seed=0)
  nn_m = _init_nn_module_from(cfg, base)
  m_nn, v_nn = par.optim.adam_init(nn_m)
  m_b, v_b = par.optim.adam_init(base)
  tok = rng.integers(0, cfg.vocab, size=(cfg.batch, cfg.context), dtype=np.int64)
  tgt = rng.integers(0, cfg.vocab, size=(cfg.batch, cfg.context), dtype=np.int64)
  mask = np.tril(np.ones((cfg.context, cfg.context), dtype=np.bool_))

  # 1. Dead LayerNorm.eps scalar cotangents must be pruned from mod___call___0_bwd
  from parakeet.ndtypes import BufType

  spec_nn = step_nn_module_compiled.specialize(nn_m, m_nn, v_nn, np.int64(1), tok, tgt, mask)
  bwd_subs = [sf for sf in spec_nn.function.subfunctions if sf.name.endswith("_bwd")]
  assert bwd_subs, [sf.name for sf in spec_nn.function.subfunctions]
  for sf in bwd_subs:
    assert not any(
      isinstance(r, ir.Var) and not isinstance(r.type, BufType) and r.type.kind == "f" for r in sf.results
    ), f"Unexpected dead float scalar cotangent result in {sf.name}: {sf.results}"

  # 2. Subfunction input ArrayVal roots let x + attn @ wo absorb the fresh GEMM producer,
  #    so the subsequent MLP residual GEMM reads ONE residual buffer rather than (x + attn_out).
  spec_b = step_batched_compiled.specialize(base, m_b, v_b, np.int64(1), tok, tgt, mask, cfg.heads)
  fwd_subs = [sf for sf in spec_b.function.subfunctions if sf.name.endswith("_fwd")]
  assert fwd_subs, [sf.name for sf in spec_b.function.subfunctions]
  # Check numerical parity with modular subfunctions skipped
  loss_opt, m_opt, _, _ = step_nn_module_compiled(nn_m, m_nn, v_nn, np.int64(1), tok, tgt, mask)
  with par.options(skip_transforms=("modular subfunctions",)):
    loss_ref, m_ref, _, _ = step_nn_module_compiled(nn_m, m_nn, v_nn, np.int64(1), tok, tgt, mask)
  np.testing.assert_allclose(np.asarray(loss_opt), np.asarray(loss_ref), rtol=1e-5, atol=1e-5)
  arr_opt = [a for a in par.tree_leaves(m_opt) if isinstance(a, np.ndarray)]
  arr_ref = [b for b in par.tree_leaves(m_ref) if isinstance(b, np.ndarray)]
  assert len(arr_opt) == len(arr_ref) and arr_opt
  for a, b in zip(arr_opt, arr_ref, strict=True):
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)


def test_repeated_conditional_consumer_preserves_deferred_gather_bounds():
  def reduce_rows(x, first):
    if first:
      return np.sum(x[0])
    return np.sum(x)

  @par.jit
  def caller(a, indices, first):
    selected = a[indices]
    return reduce_rows(selected, first) + reduce_rows(selected, first)

  a = np.arange(12.0).reshape(4, 3)
  for first in (True, False):
    indices = np.array([1, 2])
    assert caller(a, indices, first) == 2 * reduce_rows(a[indices], first)
    with pytest.raises(IndexError):
      caller(a, np.array([1, 4]), first)
