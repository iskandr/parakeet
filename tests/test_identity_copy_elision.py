"""Tests for read-only flat identity-copy buffer elision in ``normalize``."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.ndtypes import Float32, Int64
from parakeet.syntax import ir, ops
from parakeet.transforms.analysis import BufferInfo, IndexFacts
from parakeet.transforms.normalize import elide_identity_copies
from parakeet.transforms.verify import verify


def _make_identity_copy_fn(
  *,
  zero_alloc: bool = False,
  partial_copy: bool = False,
  early_release_src: bool = False,
  mutate_src_after: bool = False,
  mutate_aliased_param_after: bool = False,
  algebraic_equiv_idx: bool = False,
) -> ir.Function:
  """Construct a minimal IR function with a multi-consumer identity copy."""
  i64 = Int64
  f32 = Float32
  b_dim = ir.Var("B", i64)
  t_dim = ir.Var("T", i64)
  c_dim = ir.Var("C", i64)
  src_off = ir.Var("src_off", i64)
  other_off = ir.Var("other_off", i64)
  n_tot = ops.imul(ops.imul(b_dim, t_dim), c_dim)

  src = ir.Var("src", ir.BufType(f32))
  other = ir.Var("other", ir.BufType(f32))
  dst = ir.Var("dst", ir.BufType(f32))
  out1 = ir.Var("out1", ir.BufType(f32))
  out2 = ir.Var("out2", ir.BufType(f32))

  fn_scope = ir.Scope("fn")
  body: list[ir.Stmt] = []

  if early_release_src:
    body.append(ir.Alloc(src, n_tot, zero=False))
    fn_scope.owned.append(src)
    s_init_sc = ir.Scope("map", fn_scope)
    k0 = ir.Var("k0", i64)
    body.append(
      ir.IndexMap(
        (n_tot,),
        (k0,),
        [ir.Store(src, k0, ir.Const(1.0, f32)), ir.ReleaseScope(s_init_sc)],
        s_init_sc,
      )
    )

  body.append(ir.Alloc(dst, n_tot, zero=zero_alloc))
  fn_scope.owned.append(dst)

  cp_sc = ir.Scope("map", fn_scope)
  if algebraic_equiv_idx:
    i_v, j_v, k_v = ir.Var("i", i64), ir.Var("j", i64), ir.Var("k", i64)
    dst_idx = ops.iadd(ops.imul(ops.iadd(ops.imul(i_v, t_dim), j_v), c_dim), k_v)
    src_idx = ops.iadd(ops.iadd(ops.imul(i_v, ops.imul(c_dim, t_dim)), ops.imul(j_v, c_dim)), k_v)
    tmp_v = ir.Var("tmp", f32)
    body.append(
      ir.IndexMap(
        (b_dim, t_dim, c_dim),
        (i_v, j_v, k_v),
        [ir.Assign(tmp_v, ir.Load(src, src_idx)), ir.Store(dst, dst_idx, tmp_v), ir.ReleaseScope(cp_sc)],
        cp_sc,
      )
    )
  else:
    k_v = ir.Var("k", i64)
    copy_len = t_dim if partial_copy else n_tot
    body.append(
      ir.IndexMap(
        (copy_len,),
        (k_v,),
        [ir.Store(dst, k_v, ir.Load(src, k_v)), ir.ReleaseScope(cp_sc)],
        cp_sc,
      )
    )

  if early_release_src:
    body.append(ir.Release(src))

  if mutate_src_after:
    body.append(ir.Store(src, ops.ZERO, ir.Const(99.0, f32)))
  if mutate_aliased_param_after:
    body.append(ir.Store(other, ops.ZERO, ir.Const(99.0, f32)))

  # Two independent consumers of dst
  body.append(ir.Alloc(out1, n_tot, zero=False))
  body.append(ir.Alloc(out2, n_tot, zero=False))
  for out_buf, scale in ((out1, 2.0), (out2, 3.0)):
    sc = ir.Scope("map", fn_scope)
    u = ir.Var("u", i64)
    body.append(
      ir.IndexMap(
        (n_tot,),
        (u,),
        [ir.Store(out_buf, u, ir.Prim("mul", (ir.Load(dst, u), ir.Const(scale, f32)), f32)), ir.ReleaseScope(sc)],
        sc,
      )
    )

  body.append(ir.ReleaseScope(fn_scope))
  params: list = [b_dim, t_dim, c_dim]
  if not early_release_src:
    params.append(ir.ArrayParam(src, src_off, (b_dim, t_dim, c_dim), None, writes=mutate_src_after))
  if mutate_aliased_param_after:
    params.append(ir.ArrayParam(other, other_off, (b_dim, t_dim, c_dim), None, writes=True))
  return ir.Function(
    name="test_copy",
    params=params,
    results=[
      ir.ArrayResult(out1, ops.ZERO, (n_tot,), (ops.ONE,), f32),
      ir.ArrayResult(out2, ops.ZERO, (n_tot,), (ops.ONE,), f32),
    ],
    body=body,
    scope=fn_scope,
  )


def test_elide_algebraic_equiv_multi_consumer_copy():
  fn = _make_identity_copy_fn(algebraic_equiv_idx=True)
  facts = IndexFacts.from_function(fn)
  binfo = BufferInfo.analyze(fn)
  assert elide_identity_copies(fn, facts, binfo) is True
  verify(fn, "after elide_identity_copies")
  # Copy IndexMap and Alloc(dst) should both be gone
  alloc_names = [s.var.name for s in fn.body if isinstance(s, ir.Alloc)]
  assert not any(n.startswith("dst") for n in alloc_names)
  maps = [s for s in fn.body if isinstance(s, ir.IndexMap)]
  assert len(maps) == 2


def test_elide_copy_relocates_early_src_release():
  fn = _make_identity_copy_fn(early_release_src=True)
  facts = IndexFacts.from_function(fn)
  binfo = BufferInfo.analyze(fn)
  assert elide_identity_copies(fn, facts, binfo) is True
  verify(fn, "after early release relocation")
  rel_indices = [i for i, s in enumerate(fn.body) if isinstance(s, ir.Release) and s.var.name.startswith("src")]
  last_map_idx = max(i for i, s in enumerate(fn.body) if isinstance(s, ir.IndexMap))
  assert len(rel_indices) == 1 and rel_indices[0] > last_map_idx


def test_no_elide_when_src_mutated_after_copy():
  fn = _make_identity_copy_fn(mutate_src_after=True)
  facts = IndexFacts.from_function(fn)
  binfo = BufferInfo.analyze(fn)
  assert elide_identity_copies(fn, facts, binfo) is False


def test_no_elide_when_potentially_aliased_param_mutated_after_copy():
  fn = _make_identity_copy_fn(mutate_aliased_param_after=True)
  facts = IndexFacts.from_function(fn)
  binfo = BufferInfo.analyze(fn)
  assert elide_identity_copies(fn, facts, binfo) is False


def test_no_elide_zero_alloc_partial_copy():
  fn = _make_identity_copy_fn(zero_alloc=True, partial_copy=True)
  facts = IndexFacts.from_function(fn)
  binfo = BufferInfo.analyze(fn)
  assert elide_identity_copies(fn, facts, binfo) is False


def test_elide_zero_alloc_full_copy():
  fn = _make_identity_copy_fn(zero_alloc=True, partial_copy=False)
  facts = IndexFacts.from_function(fn)
  binfo = BufferInfo.analyze(fn)
  assert elide_identity_copies(fn, facts, binfo) is True
  verify(fn, "after full zero-alloc copy elision")


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_end_to_end_copy_isolation_and_aliasing_guards(backend):
  @par.jit(backend=backend)
  def copy_and_return(x):
    return x.copy()

  @par.jit(backend=backend)
  def copy_mutate_src(a):
    tmp = a.copy()
    a[0] = 999.0
    return np.sum(tmp)

  @par.jit(backend=backend)
  def copy_reverse_inplace(a):
    tmp = a.copy()
    n = a.shape[0]
    for i in range(n):
      a[i] = tmp[n - 1 - i]
    return a

  x = np.arange(16, dtype=np.float32)
  y = copy_and_return(x)
  y[0] = 456.0
  assert float(x[0]) == 0.0

  z = np.arange(16, dtype=np.float32)
  s = copy_mutate_src(z)
  assert float(s) == float(np.arange(16, dtype=np.float32).sum())
  assert float(z[0]) == 999.0

  # Self-overwriting consumer reading reversed indices of copy must NOT elide tmp
  r = np.arange(16, dtype=np.float32)
  rev = copy_reverse_inplace(r)
  np.testing.assert_allclose(rev, np.arange(15, -1, -1, dtype=np.float32))


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_end_to_end_multi_consumer_reshape_copy_elided(backend):
  @par.jit(backend=backend)
  def multi_gemm_from_3d_copy(x, w1, w2):
    b, t, c = x.shape
    flat = x.copy().reshape(b * t, c)
    return flat @ w1, flat @ w2

  rng = np.random.default_rng(7)
  x = rng.standard_normal((4, 8, 16)).astype(np.float32)
  w1 = rng.standard_normal((16, 12)).astype(np.float32)
  w2 = rng.standard_normal((16, 10)).astype(np.float32)
  y1, y2 = multi_gemm_from_3d_copy(x, w1, w2)
  ref1 = x.reshape(32, 16) @ w1
  ref2 = x.reshape(32, 16) @ w2
  np.testing.assert_allclose(y1, ref1, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(y2, ref2, rtol=1e-5, atol=1e-5)
