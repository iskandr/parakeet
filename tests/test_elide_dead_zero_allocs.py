"""Tests for dead zero-initialization elimination (``elide_dead_zero_allocs``)."""

from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import pytest

import parakeet as par
from benchmarks.nanogpt_bench import DEFAULT_CONFIGS, init_gpt, step_batched_compiled
from parakeet.ndtypes import BufType, Float32, Int64
from parakeet.syntax import ir, ops
from parakeet.transforms.simplify import elide_dead_zero_allocs
from parakeet.transforms.verify import verify


def test_elide_dead_zero_alloc_total_overwrite_map():
  """A fresh zero Alloc immediately overwritten by a total row-major IndexMap drops zero=True."""
  sc = ir.Scope("fn")
  n = ir.Var("n", Int64)
  src = ir.Var("src", BufType(Float32))
  dst = ir.Var("dst", BufType(Float32))
  i = ir.Var("i", Int64)
  m_sc = ir.Scope("map", sc)
  mp = ir.IndexMap((n,), (i,), [ir.Store(dst, i, ir.Load(src, i)), ir.ReleaseScope(m_sc)], m_sc)
  alloc = ir.Alloc(dst, n, zero=True)
  fn = ir.Function(
    name="total_ow",
    params=[ir.ArrayParam(src, ir.Var("off", Int64), (n,), None, writes=False)],
    results=[ir.ArrayResult(dst, ops.ZERO, (n,), (ops.ONE,), Float32)],
    body=[alloc, mp, ir.ReleaseScope(sc)],
    scope=sc,
  )
  verify(fn, "before")
  assert elide_dead_zero_allocs(fn) == 1
  assert alloc.zero is False
  verify(fn, "after")


def test_elide_dead_zero_alloc_preserves_zero_for_partial_or_accumulating_writes():
  """Must NEVER clear Alloc.zero when first use is an IndexScatter, atomic Store, read, or smaller Map."""
  sc = ir.Scope("fn")
  n = ir.Var("n", Int64)
  m = ir.Var("m", Int64)
  src = ir.Var("src", BufType(Float32))
  dst_scatter = ir.Var("dst_s", BufType(Float32))
  dst_read = ir.Var("dst_r", BufType(Float32))
  dst_small = ir.Var("dst_m", BufType(Float32))
  i1, i2, i3 = ir.Var("i1", Int64), ir.Var("i2", Int64), ir.Var("i3", Int64)

  s_sc = ir.Scope("sc", sc)
  sct = ir.IndexScatter(
    (n,), (i1,), [ir.ReleaseScope(s_sc)], n, i1, [ir.ScatterUpdate(dst_scatter, ir.Load(src, i1), "add")], s_sc
  )
  r_sc = ir.Scope("map", sc)
  read_map = ir.IndexMap(
    (n,),
    (i2,),
    [
      ir.Store(dst_read, i2, ops.prim("add", (ir.Load(dst_read, i2), ir.Load(src, i2)), Float32)),
      ir.ReleaseScope(r_sc),
    ],
    r_sc,
  )
  m_sc = ir.Scope("map", sc)
  small_map = ir.IndexMap((m,), (i3,), [ir.Store(dst_small, i3, ir.Load(src, i3)), ir.ReleaseScope(m_sc)], m_sc)

  a_s = ir.Alloc(dst_scatter, n, zero=True)
  a_r = ir.Alloc(dst_read, n, zero=True)
  a_m = ir.Alloc(dst_small, n, zero=True)
  fn = ir.Function(
    name="keep_zero",
    params=[m, ir.ArrayParam(src, ir.Var("off", Int64), (n,), None, writes=False)],
    results=[
      ir.ArrayResult(dst_scatter, ops.ZERO, (n,), (ops.ONE,), Float32),
      ir.ArrayResult(dst_read, ops.ZERO, (n,), (ops.ONE,), Float32),
      ir.ArrayResult(dst_small, ops.ZERO, (n,), (ops.ONE,), Float32),
    ],
    body=[a_s, sct, a_r, read_map, a_m, small_map, ir.ReleaseScope(sc)],
    scope=sc,
  )
  verify(fn, "before")
  assert elide_dead_zero_allocs(fn) == 0
  assert a_s.zero is True
  assert a_r.zero is True
  assert a_m.zero is True


def test_elide_dead_zero_allocs_mini_nanogpt_parity_and_elision(monkeypatch):
  """Mini-nanoGPT elides dead zero-init allocs inside outlined transformer blocks and keeps exact parity."""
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
    from parakeet.transforms import simplify

    elided_total = [0]
    orig = simplify.elide_dead_zero_allocs

    def _spy(fn):
      n_el = orig(fn)
      elided_total[0] += n_el
      return n_el

    monkeypatch.setattr(simplify, "elide_dead_zero_allocs", _spy)
    par.api._tables.pop(step_batched_compiled.fn.__code__, None)
    step_batched_compiled._mru = None
    step_batched_compiled._variant_cache = None
    with par.options(backend="cuda", tensor_cores=True):
      l_cu, _, _, _ = step_batched_compiled(model, m, v, 1, tokens, targets, causal, cfg.heads)
    assert abs(float(l_cu) - float(l1)) < 1e-4
    assert elided_total[0] >= 1, f"Expected >= 1 elided dead zero alloc on nanoGPT, got {elided_total[0]}"


def test_preserves_zero_for_flash_bwd_dq_atomic_output():
  """``flash_monoid_bwd`` accumulates ``dq`` via atomicAdd across KV tiles even when
  ``dq_out_accum == 0``, so its zero-init must be preserved while ``dk``/``dv`` may elide."""
  sc = ir.Scope("fn")
  m = ir.Var("m", Int64)
  n = ir.Var("n", Int64)
  d = ir.Var("d", Int64)
  dq = ir.Var("dq", BufType(Float32))
  dk = ir.Var("dk", BufType(Float32))
  dv = ir.Var("dv", BufType(Float32))
  a_dq = ir.Alloc(dq, ops.iprod((m, d)), zero=True)
  a_dk = ir.Alloc(dk, ops.iprod((n, d)), zero=True)
  a_dv = ir.Alloc(dv, ops.iprod((n, d)), zero=True)
  mp = ir.MonoidalTilePlan(
    kind="flash_bwd",
    elt=Float32,
    batch_shape=(),
    batch_index=(),
    m_dim=m,
    n_dim=n,
    k_dim=d,
    d_dim=d,
    stages={},
    out_bufs={"dq": dq, "dk": dk, "dv": dv},
    aux_exprs={"dq_out_accum": ops.ZERO, "dk_out_accum": ops.ZERO, "dv_out_accum": ops.ZERO},
  )
  tile_sc = ir.Scope("tile", sc)
  tile = ir.IndexTile(
    shape=(n, d),
    tile_shape=(ir.Const(32, Int64), ir.Const(64, Int64)),
    origin=(ir.Var("o0", Int64), ir.Var("o1", Int64)),
    extent=(ir.Var("e0", Int64), ir.Var("e1", Int64)),
    stages=[],
    body=[ir.ReleaseScope(tile_sc)],
    scope=tile_sc,
    level="cache",
    monoidal_tile=mp,
  )
  fn = ir.Function(
    name="f",
    params=[m, n, d],
    body=[a_dq, a_dk, a_dv, tile, ir.ReleaseScope(sc)],
    results=[ir.ArrayResult(dq, ops.ZERO, (m, d), (d, ops.ONE), Float32)],
    scope=sc,
  )
  n_elided = elide_dead_zero_allocs(fn)
  assert n_elided == 2
  assert a_dq.zero is True
  assert a_dk.zero is False
  assert a_dv.zero is False


def test_preserves_zero_for_partitioned_column_reduce():
  """Partitioned ``ColumnReducePlan`` (``partitions > 1``) lowers its final Store to
  ``atomicAdd`` across blocks on GPU, so ``Alloc.zero = True`` MUST be preserved."""
  sc = ir.Scope("fn")
  rows = ir.Var("rows", Int64)
  cols = ir.Var("cols", Int64)
  src = ir.Var("src", BufType(Float32))
  dst = ir.Var("dst", BufType(Float32))
  c = ir.Var("c", Int64)
  r = ir.Var("r", Int64)
  acc = ir.Var("acc", Float32)
  a_v = ir.Var("a", Float32)
  b_v = ir.Var("b", Float32)
  m_sc = ir.Scope("map", sc)
  red_sc = ir.Scope("red", m_sc)
  fold = ir.Fold(
    result=acc,
    value=ir.Load(src, ops.iadd(ops.imul(r, cols), c)),
    a=a_v,
    b=b_v,
    combine=[],
    combined=ops.prim("add", (a_v, b_v), Float32),
    init=ir.Const(0.0, Float32),
    op="add",
  )
  red = ir.IndexReduce((rows,), (r,), [ir.ReleaseScope(red_sc)], [fold], red_sc, m_sc)
  st = ir.Store(dst, c, acc)
  plan = ir.ColumnReducePlan(cols, c, [], red, [st], partitions=8)
  mp = ir.IndexMap((cols,), (c,), [red, st, ir.ReleaseScope(m_sc)], m_sc, column_reduce=plan)
  alloc = ir.Alloc(dst, cols, zero=True)
  fn = ir.Function(
    name="part_col_red",
    params=[rows, cols, ir.ArrayParam(src, ir.Var("off", Int64), (rows, cols), None, writes=False)],
    results=[ir.ArrayResult(dst, ops.ZERO, (cols,), (ops.ONE,), Float32)],
    body=[alloc, mp, ir.ReleaseScope(sc)],
    scope=sc,
  )
  verify(fn, "before")
  assert elide_dead_zero_allocs(fn) == 0
  assert alloc.zero is True
  verify(fn, "after")
