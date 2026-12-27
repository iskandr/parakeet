"""Regression tests and positive controls for compiler soundness issues #711-#717.

Covers:
- #711: LICM load hoisting respects conditional and loop-backedge buffer aliases.
- #712: Vertical fusion and BufferInfo propagate fixed-point possible root sets.
- #713: CPU ParLoop coalescing preserves barriers across aliased storage dependences.
- #714: Euclidean divmod simplification preserves fixed-width integer wrapping.
- #715: LICM CSE keys distinguish +0.0 vs -0.0 and preserve float operand order under fast_math=False.
- #716: IndexFacts preserves mutable integer variables across replay and forks in zero elision.
- #717: Zero elision requires full nested coverage across cache -> register -> IndexMap extents.
"""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.ndtypes import BufType, Int64
from parakeet.syntax import ir, ops
from parakeet.transforms.analysis import BufferInfo
from parakeet.transforms.simplify import elide_dead_zero_allocs
from parakeet.transforms.verify import verify


# ---------------------------------------------------------------------------
# #711: LICM conditional & loop-backedge alias hoisting
# ---------------------------------------------------------------------------


@par.jit(backend="multicore")
def _loop_store_alias(n, flag):
  x = np.ones(4)
  y = np.full(4, 2.0)
  dst = x if flag else y
  for i in range(n):
    dst[0] = x[0] + 1.0
  return x[0], y[0]


@par.jit(backend="multicore")
def _loop_load_alias(n, flag):
  x = np.ones(4)
  y = np.full(4, 2.0)
  src = x if flag else y
  total = 0.0
  for i in range(n):
    total += src[0]
    x[0] = i + 3.0
  return total, x[0], y[0]


@par.jit(backend="multicore")
def _loop_independent_hoist_control(n, flag):
  x = np.ones(4)
  y = np.full(4, 2.0)
  z = np.full(4, 5.0)
  dst = x if flag else y
  for i in range(n):
    dst[0] = z[0] + 1.0
  return x[0], y[0], z[0]


@par.jit(backend="multicore")
def _loop_backedge_alias(n):
  x = np.ones(4)
  y = np.full(4, 2.0)
  dst = y
  for i in range(n):
    dst[0] = x[0] + 1.0
    dst = x
  return x[0], y[0]


@pytest.mark.parametrize("flag", [True, False])
def test_711_licm_checks_aliases_of_both_load_and_store(flag):
  with par.options(verify_contracts=True):
    for fn in (_loop_store_alias, _loop_load_alias, _loop_independent_hoist_control):
      for n in (5, 0):
        assert fn(n, flag) == fn.fn(n, flag)
    # Positive control: independent load z[0] stays eligible for hoisting with zero-trip guard
    spec = _loop_independent_hoist_control.specialize(5, flag)
    assert "licm" in spec.ir


def test_711_licm_checks_loop_backedge_alias():
  with par.options(verify_contracts=True):
    for n in (5, 1, 0):
      assert _loop_backedge_alias(n) == _loop_backedge_alias.fn(n)


# ---------------------------------------------------------------------------
# #712: Vertical fusion snapshot across conditional alias write
# ---------------------------------------------------------------------------


@par.jit(backend="multicore")
def _map_snapshot(n, flag):
  x = np.ones(n)
  y = np.full(n, 2.0)
  dst = x if flag else y
  snapshot = x + 7.0
  dst[0] = 3.0
  return snapshot + 10.0, x, y


@pytest.mark.parametrize("flag", [True, False])
def test_712_vertical_fusion_preserves_snapshot_before_aliased_store(flag):
  with par.options(verify_contracts=True):
    got = _map_snapshot(5, flag)
    want = _map_snapshot.fn(5, flag)
    for g, w in zip(got, want, strict=True):
      np.testing.assert_array_equal(g, w)


def test_712_buffer_info_keeps_fresh_branch_allocs_disjoint():
  """Selecting ``dst = x if flag else y`` makes dst alias both x and y,
  without making fresh allocations x and y alias one another."""
  fn_sc = ir.Scope("fn")
  x = ir.Var("x", BufType(Int64))
  y = ir.Var("y", BufType(Int64))
  dst = ir.Var("dst", BufType(Int64))
  flag = ir.Var("flag", par.ndtypes.Bool)
  four = ir.Const(4, Int64)
  fn = ir.Function(
    "branch_alias",
    [flag],
    [
      ir.Alloc(x, four, zero=True),
      ir.Alloc(y, four, zero=True),
      ir.If(flag, [ir.Assign(dst, x)], [ir.Assign(dst, y)]),
      ir.ReleaseScope(fn_sc),
    ],
    [ir.ArrayResult(dst, ops.ZERO, (four,), (ops.ONE,), Int64)],
    fn_sc,
  )
  binfo = BufferInfo.analyze(fn)
  assert binfo.may_alias({dst.uid}, {x.uid})
  assert binfo.may_alias({dst.uid}, {y.uid})
  assert not binfo.may_alias({x.uid}, {y.uid})


# ---------------------------------------------------------------------------
# #713: CPU ParLoop coalescing preserves barrier before aliased mutation
# ---------------------------------------------------------------------------


@par.jit(backend="multicore")
def _parallel_snapshot(n, flag):
  x = np.ones(n)
  y = np.full(n, 2.0)
  src = x if flag else y
  snapshot = src + 7.0
  x[:] = 3.0
  return snapshot, x, y


@par.jit(backend="multicore")
def _parallel_independent_control(n):
  a = np.ones(n)
  b = np.full(n, 2.0)
  return a + 3.0, b + 4.0


def test_713_cpu_coalescing_preserves_barrier_before_aliased_mutation():
  with par.options(verify_contracts=True):
    args = (200_000, True)
    fn = _parallel_snapshot.specialize(*args).function
    snapshot, x, _ = (r.buf.uid for r in fn.results)
    writers = [
      {st.buf.uid for st in ir.walk_stmts(pl.body) if isinstance(st, ir.Store)}
      for pl in fn.body
      if isinstance(pl, ir.ParLoop)
    ]
    assert any(snapshot in w for w in writers)
    assert all(not {snapshot, x} <= w for w in writers)
    for flag in (True, False):
      got = _parallel_snapshot(args[0], flag)
      want = _parallel_snapshot.fn(args[0], flag)
      for g, w in zip(got, want, strict=True):
        np.testing.assert_array_equal(g, w)

    # Positive control: genuinely independent loops still coalesce into one ParLoop
    ind_fn = _parallel_independent_control.specialize(200_000).function
    par_loops = [pl for pl in ind_fn.body if isinstance(pl, ir.ParLoop)]
    assert len(par_loops) == 1


# ---------------------------------------------------------------------------
# #714: Fixed-width integer wrapping preserved by Euclidean divmod pass
# ---------------------------------------------------------------------------


def _assigned_quotients(x):
  exact = np.empty_like(x)
  partial = np.empty_like(x)
  for i in range(len(x)):
    q = (x[i] * 2) // 2
    r = (x[i] * 3 + 2) // 3
    exact[i] = q
    partial[i] = r
  return exact, partial


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int32, np.int64, np.uint64])
def test_714_assigned_quotients_preserve_wrapping(dtype):
  info = np.iinfo(dtype)
  x = np.array([info.min, info.max, info.max // 3, 0, 1], dtype=dtype)
  with np.errstate(over="ignore"), par.options(backend="c", verify_contracts=True):
    exact, partial = par.jit(_assigned_quotients)(x)
    np.testing.assert_array_equal(exact, (x * 2) // 2)
    np.testing.assert_array_equal(partial, (x * 3 + 2) // 3)


# ---------------------------------------------------------------------------
# #715: LICM CSE distinguishes +0.0 vs -0.0 and preserves operand order
# ---------------------------------------------------------------------------


def _signed_zero(a, n):
  u = np.empty(n)
  v = np.empty(n)
  for i in range(n):
    u[i] = np.sqrt(a) * 0.0
    v[i] = np.sqrt(a) * (-0.0)
  return u, v


def _identical_hoist_control(a, n):
  u = np.empty(n)
  v = np.empty(n)
  for i in range(n):
    u[i] = np.sqrt(a) * (-0.0)
    v[i] = np.sqrt(a) * (-0.0)
  return u, v


def test_715_licm_distinguishes_signed_zero_literals():
  args = (np.float64(-0.0), 4)
  with par.options(backend="c", fast_math=False, verify_contracts=True):
    got = par.jit(_signed_zero)(*args)
  want = _signed_zero(*args)
  np.testing.assert_array_equal(np.signbit(got), np.signbit(want))

  # Positive control: genuinely identical signed-zero expressions are still shared
  with par.options(backend="c", fast_math=False, verify_contracts=True):
    fn_ctrl = par.jit(_identical_hoist_control)
    got_c = fn_ctrl(*args)
    spec_c = fn_ctrl.specialize(*args)
  np.testing.assert_array_equal(np.signbit(got_c), np.signbit(_identical_hoist_control(*args)))
  assert spec_c.ir.count("sqrt(") == 1


# ---------------------------------------------------------------------------
# #716: Zero elision respects integer extent reassignment
# ---------------------------------------------------------------------------


def test_716_partial_map_keeps_zero_after_extent_reassignment():
  two = ir.Const(2, Int64)
  n, i = ir.Var("n", Int64), ir.Var("i", Int64)
  dst = ir.Var("dst", BufType(Int64))
  scope = ir.Scope("fn")
  m = ir.Scope("map", scope)
  alloc = ir.Alloc(dst, two, zero=True)
  fill = ir.IndexMap((n,), (i,), [ir.Store(dst, i, ops.ONE), ir.ReleaseScope(m)], m)
  body = [ir.Assign(n, two), alloc, ir.Assign(n, ops.ONE), fill, ir.ReleaseScope(scope)]
  fn = ir.Function("partial", [], body, [ir.ArrayResult(dst, ops.ZERO, (two,), (ops.ONE,), Int64)], scope)
  verify(fn, "before")
  elide_dead_zero_allocs(fn)
  verify(fn, "after")
  assert alloc.zero

  # Positive control: single-assignment full-extent map still elides zero=True
  n2, i2 = ir.Var("n2", Int64), ir.Var("i2", Int64)
  dst2 = ir.Var("dst2", BufType(Int64))
  sc2 = ir.Scope("fn")
  m2 = ir.Scope("map", sc2)
  alloc2 = ir.Alloc(dst2, two, zero=True)
  fill2 = ir.IndexMap((n2,), (i2,), [ir.Store(dst2, i2, ops.ONE), ir.ReleaseScope(m2)], m2)
  fn2 = ir.Function(
    "full",
    [],
    [ir.Assign(n2, two), alloc2, fill2, ir.ReleaseScope(sc2)],
    [ir.ArrayResult(dst2, ops.ZERO, (two,), (ops.ONE,), Int64)],
    sc2,
  )
  verify(fn2, "before")
  elide_dead_zero_allocs(fn2)
  verify(fn2, "after")
  assert not alloc2.zero


# ---------------------------------------------------------------------------
# #717: Zero elision requires full nested coverage inside cache/register tiles
# ---------------------------------------------------------------------------


def test_717_partial_inner_tile_keeps_zero_and_full_tile_elides():
  def _build(inner_extent_is_full: bool):
    def axis(name):
      return (ir.Var(name, Int64),)

    two = ir.Const(2, Int64)
    dst = ir.Var("dst", BufType(Int64))
    fn_sc = ir.Scope("fn")
    c = ir.Scope("cache", fn_sc)
    r = ir.Scope("register", c)
    m = ir.Scope("map", r)
    co, ce, ro, re, i = map(axis, ["co", "ce", "ro", "re", "i"])
    offset = ops.iadd(ops.iadd(co[0], ro[0]), i[0])
    map_shape = re if inner_extent_is_full else (ops.ONE,)
    elem = ir.IndexMap(map_shape, i, [ir.Store(dst, offset, ops.ONE), ir.ReleaseScope(m)], m)
    reg = ir.IndexTile(ce, (two,), ro, re, [], [elem, ir.ReleaseScope(r)], r, level="register")
    tile = ir.IndexTile((two,), (two,), co, ce, [], [reg, ir.ReleaseScope(c)], c)
    alloc = ir.Alloc(dst, two, zero=True)
    result = ir.ArrayResult(dst, ops.ZERO, (two,), (ops.ONE,), Int64)
    f = ir.Function("tile_zero", [], [alloc, tile, ir.ReleaseScope(fn_sc)], [result], fn_sc)
    return f, alloc

  f_partial, alloc_partial = _build(inner_extent_is_full=False)
  verify(f_partial, "before")
  elide_dead_zero_allocs(f_partial)
  verify(f_partial, "after")
  assert alloc_partial.zero

  # Positive control: map iterates over the full register extent -> zero elided
  f_full, alloc_full = _build(inner_extent_is_full=True)
  verify(f_full, "before")
  elide_dead_zero_allocs(f_full)
  verify(f_full, "after")
  assert not alloc_full.zero
