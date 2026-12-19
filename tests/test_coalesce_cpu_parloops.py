"""Tests for CPU horizontal chunk-range-clipped ParLoop coalescing."""

from __future__ import annotations

import numpy as np

import parakeet as par
from parakeet.ndtypes import BufType, Float32, Int64
from parakeet.syntax import ir
from parakeet.syntax.ops import ONE, ZERO
from parakeet.transforms.coalesce_cpu_parloops import coalesce_cpu_parloops


def test_coalesce_cpu_parloops_heterogeneous_multi_tensor_update():
  """Independent multi-tensor maps of heterogeneous shapes and ranks coalesce
  into a single CPU ParLoop while preserving exact results (including empty arrays)."""

  @par.jit(backend="multicore")
  def multi_update(a, b, c, d, lr):
    a2 = a - lr * np.tanh(a)
    b2 = b + lr * (b * b + np.float32(1.0))
    c2 = c * np.float32(0.9) - lr * np.sqrt(np.abs(c) + np.float32(1e-5))
    d2 = d + np.float32(2.0) * lr
    return a2, b2, c2, d2

  rng = np.random.default_rng(17)
  a = rng.standard_normal((19, 31)).astype(np.float32)
  b = rng.standard_normal((64,)).astype(np.float32)
  c = rng.standard_normal((4, 5, 13)).astype(np.float32)
  d = rng.standard_normal((1, 1)).astype(np.float32)
  lr = np.float32(0.05)

  with par.options(verify=True):
    ra, rb, rc, rd = multi_update(a, b, c, d, lr)
    np.testing.assert_allclose(ra, a - lr * np.tanh(a), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(rb, b + lr * (b * b + np.float32(1.0)), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
      rc, c * np.float32(0.9) - lr * np.sqrt(np.abs(c) + np.float32(1e-5)), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(rd, d + np.float32(2.0) * lr, rtol=1e-5, atol=1e-5)

    spec = multi_update.specialize(a, b, c, d, lr)
    pls = [s for s in spec.function.body if isinstance(s, ir.ParLoop)]
    assert len(pls) == 1, f"Expected 4 independent maps to coalesce into 1 ParLoop, got {len(pls)}"

    # Also test with an empty (0-element) array mixed among non-empty arrays.
    e0 = np.empty((0, 7), dtype=np.float32)
    ea, eb, ec, ed = multi_update(e0, b, c, d, lr)
    assert ea.shape == (0, 7)
    np.testing.assert_allclose(eb, b + lr * (b * b + np.float32(1.0)), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
      ec, c * np.float32(0.9) - lr * np.sqrt(np.abs(c) + np.float32(1e-5)), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(ed, d + np.float32(2.0) * lr, rtol=1e-5, atol=1e-5)


def test_coalesce_cpu_parloops_soundness_rejects_raw_alias_and_chunk_dep():
  """Soundness checks:
  1. Never coalesce two ParLoops with a read-after-write buffer dependency.
  2. Never coalesce ParLoops writing to non-disjoint external ArrayParams.
  3. Never coalesce a ParLoop that references its ``chunk`` variable."""
  n_v = ir.Var("n", Int64)
  off_a = ir.Var("off_a", Int64)
  off_b = ir.Var("off_b", Int64)
  a_buf = ir.Var("a", BufType(Float32))
  b_buf = ir.Var("b", BufType(Float32))
  tmp1 = ir.Var("tmp1", BufType(Float32))
  tmp2 = ir.Var("tmp2", BufType(Float32))

  def _make_pl(src_buf, dst_buf, *, use_chunk: bool = False) -> ir.ParLoop:
    nc = ir.Var("nc", Int64)
    ch = ir.Var("ch", Int64)
    st = ir.Var("st", Int64)
    sp = ir.Var("sp", Int64)
    iv = ir.Var("i", Int64)
    val = ir.Cast(ch, Float32) if use_chunk else ir.Load(src_buf, iv)
    scope = ir.Scope("par")
    return ir.ParLoop(
      total=n_v,
      nchunks=nc,
      chunk=ch,
      start=st,
      stop=sp,
      body=[
        ir.ForRange(iv, st, sp, ONE, [ir.Store(dst_buf, iv, val)], ir.Scope("loop")),
        ir.ReleaseScope(scope),
      ],
      scope=scope,
      kind="map",
    )

  # Case 1: RAW dependency (pl1 writes tmp1, pl2 reads tmp1)
  pl1 = _make_pl(a_buf, tmp1)
  pl2 = _make_pl(tmp1, tmp2)
  fn_raw = ir.Function(
    name="raw_dep",
    params=[ir.ArrayParam(a_buf, off_a, (n_v,), None, writes=False, disjoint=True)],
    body=[ir.Alloc(tmp1, n_v), ir.Alloc(tmp2, n_v), pl1, pl2],
    results=[ir.ArrayResult(tmp2, ZERO, (n_v,), (ONE,), Float32)],
    scope=ir.Scope("function"),
  )
  coalesce_cpu_parloops(fn_raw)
  assert sum(isinstance(s, ir.ParLoop) for s in fn_raw.body) == 2

  # Case 2: Non-disjoint external ArrayParams written by both ParLoops
  pl3 = _make_pl(a_buf, b_buf)
  pl4 = _make_pl(b_buf, a_buf)
  fn_alias = ir.Function(
    name="alias_writes",
    params=[
      ir.ArrayParam(a_buf, off_a, (n_v,), None, writes=True, disjoint=False),
      ir.ArrayParam(b_buf, off_b, (n_v,), None, writes=True, disjoint=False),
    ],
    body=[pl3, pl4],
    results=[],
    scope=ir.Scope("function"),
  )
  coalesce_cpu_parloops(fn_alias)
  assert sum(isinstance(s, ir.ParLoop) for s in fn_alias.body) == 2

  # Case 3: chunk-dependent ParLoop
  pl5 = _make_pl(a_buf, tmp1, use_chunk=True)
  pl6 = _make_pl(a_buf, tmp2, use_chunk=False)
  fn_chunk = ir.Function(
    name="chunk_dep",
    params=[ir.ArrayParam(a_buf, off_a, (n_v,), None, writes=False, disjoint=True)],
    body=[ir.Alloc(tmp1, n_v), ir.Alloc(tmp2, n_v), pl5, pl6],
    results=[ir.ArrayResult(tmp2, ZERO, (n_v,), (ONE,), Float32)],
    scope=ir.Scope("function"),
  )
  coalesce_cpu_parloops(fn_chunk)
  assert sum(isinstance(s, ir.ParLoop) for s in fn_chunk.body) == 2

  # Work estimates distinguish a nested map from a flat one. Equally
  # weighted neighbors can still share a parallel region.
  for left, right, count in ((True, False, 2), (False, True, 2), (False, False, 1), (True, True, 1)):
    x, y = _make_pl(a_buf, tmp1), _make_pl(a_buf, tmp2)
    x.heavy, y.heavy = left, right
    fn = ir.Function(
      name="work_balance",
      params=[ir.ArrayParam(a_buf, off_a, (n_v,), None, writes=False, disjoint=True)],
      body=[ir.Alloc(tmp1, n_v), ir.Alloc(tmp2, n_v), x, y],
      results=[ir.ArrayResult(tmp2, ZERO, (n_v,), (ONE,), Float32)],
      scope=ir.Scope("function"),
    )
    coalesce_cpu_parloops(fn)
    assert sum(isinstance(s, ir.ParLoop) for s in fn.body) == count

  # Equal weights survive a merge. A cheap sibling cannot dilute the
  # scheduling weight of a costly loop, in either order.
  for left, right in ((8, 8), (8, 1), (1, 8), (8, 4)):
    x, y = _make_pl(a_buf, tmp1), _make_pl(a_buf, tmp2)
    x.work = ir.Const(left, Int64) if left > 1 else None
    y.work = ir.Const(right, Int64) if right > 1 else None
    fn = ir.Function(
      name="flat_weights",
      params=[ir.ArrayParam(a_buf, off_a, (n_v,), None, writes=False, disjoint=True)],
      body=[ir.Alloc(tmp1, n_v), ir.Alloc(tmp2, n_v), x, y],
      results=[ir.ArrayResult(tmp2, ZERO, (n_v,), (ONE,), Float32)],
      scope=ir.Scope("function"),
    )
    coalesce_cpu_parloops(fn)
    weights = [s.work.value if s.work is not None else 1 for s in fn.body if isinstance(s, ir.ParLoop)]
    assert weights == ([left] if left == right else [left, right])


def test_coalesce_cpu_parloops_nanogpt_step_verifies_and_reduces_barriers():
  """Mini nanoGPT training step with Adam coalesces per-leaf optimizer ParLoops
  and produces finite, matching loss reduction under verify=True."""
  from benchmarks.nanogpt_bench import GPTConfig, _init_nn_module_from, init_gpt, step_nn_module_compiled

  cfg = GPTConfig(name="tiny", vocab=32, context=16, width=32, layers=2, heads=2, batch=4)
  initial = init_gpt(cfg, seed=0)
  model = _init_nn_module_from(cfg, initial)
  m = par.tree_map(lambda a: np.zeros_like(a) if isinstance(a, np.ndarray) else a, model)
  v = par.tree_map(lambda a: np.zeros_like(a) if isinstance(a, np.ndarray) else a, model)
  rng = np.random.default_rng(1)
  tokens = rng.integers(0, 32, size=(4, 16), dtype=np.int32)
  targets = rng.integers(0, 32, size=(4, 16), dtype=np.int32)
  causal = np.tril(np.ones((16, 16), dtype=np.bool_))

  step_fn = par.jit(step_nn_module_compiled, backend="multicore")
  with par.options(verify=True):
    spec = step_fn.specialize(model, m, v, np.int64(1), tokens, targets, causal)
    has_coalesced = any(
      isinstance(s, ir.ParLoop) and isinstance(s.total, ir.Var) and s.total.name.startswith("coal_off")
      for s in spec.function.body
    )
    assert has_coalesced, "Expected Adam parameter updates to coalesce into coal_off ParLoops"

    loss0, model1, m1, v1 = step_fn(model, m, v, np.int64(1), tokens, targets, causal)
    loss1, _, _, _ = step_fn(model1, m1, v1, np.int64(2), tokens, targets, causal)
    assert np.isfinite(float(loss0)) and np.isfinite(float(loss1))
    assert float(loss1) < float(loss0)


def test_expensive_flat_map_uses_smaller_grain_without_nested_loop_scheduling():
  from benchmarks.scientific_suite import black_scholes_numpy

  @par.jit
  def cheap(x):
    return x * x + 1

  rng = np.random.default_rng(42)
  with par.options(backend="multicore", num_threads=4, verify=True, parallel_grain=8192):
    for n in (0, 1, 32771):
      x = rng.uniform(0.1, 1.0, size=n)
      args = (x + 10, x + 9, x, 0.05, x + 0.1)
      np.testing.assert_allclose(black_scholes_numpy(*args), black_scholes_numpy.fn(*args), atol=1e-12)
      np.testing.assert_array_equal(cheap(x), cheap.fn(x))
    for fn, inputs, costly in ((black_scholes_numpy, args, True), (cheap, (x,), False)):
      spec = fn.specialize(*inputs)
      [loop] = [s for s in ir.walk_stmts(spec.function.body) if isinstance(s, ir.ParLoop)]
      assert not loop.heavy and loop.kind == "map"
      if costly:
        assert isinstance(loop.work, ir.Const) and loop.work.value > 1
      else:
        assert loop.work is None
