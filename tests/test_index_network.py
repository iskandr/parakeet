"""Compile public array programs through the distributive index-network planner."""

import numpy as np
import pytest

import parakeet as par


@par.jit
def chain(m, n, x, y, v):
  return m @ n @ x @ y @ v


@par.jit
def three(a, b, c):
  return a @ b @ c


@par.jit
def network(a, b, c, v):
  return np.einsum("ij,jk,kl,l->i", a, b, c, v)


@par.jit
def weighted(a, b, c):
  return np.sum(np.exp(a[:, :, None]) * np.cos(b[None, :, :]) * c[None, None, :], axis=(1, 2))


@par.jit
def reachable(a, b, c):
  return np.any(a[:, :, None] & b[None, :, :] & c[None, None, :], axis=(1, 2))


@par.jit
def bottleneck(a, b, c):
  return np.min(np.maximum(np.maximum(a[:, :, None], b[None, :, :]), c[None, None, :]), axis=(1, 2))


@par.jit
def shared(a, b, c, v):
  ab = a @ b
  return ab, ab @ c @ v


def decisions(fn, args):
  spec = fn.specialize(*args)
  return [g.chosen for g in spec.function.order_guards]


@pytest.mark.parametrize("blas", [True, False])
def test_chain_and_shared_inputs(blas):
  rng = np.random.default_rng(23)
  matrices = [rng.normal(size=(13, 13)).astype("f") for _ in range(4)]
  v = rng.normal(size=13).astype("f")
  args = (*matrices, v)
  with par.options(backend="c", blas=blas, verify=True):
    assert (0, (1, (2, (3, 4)))) in decisions(chain, args)
    np.testing.assert_allclose(chain(*args), chain.fn(*args), atol=1e-3, rtol=1e-4)
    args = (*matrices[:3], v)
    assert decisions(network, args)
    np.testing.assert_allclose(network(*args), network.fn(*args), atol=2e-4, rtol=1e-4)
    expected = shared.fn(*args)
    for a, b in zip(shared(*args), expected, strict=True):
      np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError):
      chain(*matrices, v[:3])


def test_shape_changes_select_new_tree_and_reuse_previous():
  def args(a, b, c, d):
    return tuple(np.ones(s, dtype="f") for s in ((a, b), (b, c), (c, d)))

  with par.options(backend="c", blas=True):
    left = args(16, 48, 4, 32)
    right = args(32, 4, 48, 16)
    first = three.specialize(*left)
    np.testing.assert_equal(three(*left), three.fn(*left))
    assert first is not three.specialize(*right)
    np.testing.assert_equal(three(*right), three.fn(*right))
    assert three.specialize(*left) is first


@pytest.mark.parametrize("fn,dtype", [(weighted, "f"), (reachable, "?"), (bottleneck, "i")])
def test_distributive_folds_and_empty_domains(fn, dtype):
  rng = np.random.default_rng(97)
  with par.options(backend="c", verify=True):
    args = [rng.integers(-2, 3, size=s).astype(dtype) for s in ((5, 7), (7, 11), 11)]
    assert any(decisions(fn, args))
    np.testing.assert_allclose(fn(*args), fn.fn(*args), rtol=1e-5, atol=1e-5)
    args = [args[0], args[1][:, :0], args[2][:0]]
    if fn is bottleneck:
      with pytest.raises(ValueError):
        fn(*args)
    else:
      np.testing.assert_array_equal(fn(*args), fn.fn(*args))


@par.jit
def accumulate(a, b, c):
  return np.sum(a[:, :, None] * b[None, :, :] * c[None, None, :], axis=(1, 2), initial=2.0)


def test_nonidentity_initial_is_a_barrier():
  args = [np.ones(s, dtype="f") for s in ((4, 6), (6, 9), 9)]
  with par.options(backend="c", verify=True):
    assert not decisions(accumulate, args)
    np.testing.assert_equal(accumulate(*args), accumulate.fn(*args))


def test_nonadjacent_factors():
  from parakeet.transforms.index_network import Network, choose_tree

  # The middle factor uses two independent labels. Pairing outer leaves first
  # eliminates the expensive shared dimension before visiting those labels.
  graph = Network(tuple(map(frozenset, ((0, 1), (2, 3), (1,)))), frozenset((0, 2)))
  tree = choose_tree(graph, (8, 1024, 4, 3), None)
  assert tree == ((0, 2), 1)


@par.jit
def tropical_min_plus(a, b, c):
  return np.min(a[:, :, None] + b[None, :, :] + c[None, None, :], axis=(1, 2))


@par.jit
def tropical_max_plus_4tensor(a, b, c, d):
  return np.max(
    a[:, :, None, None] + b[None, :, :, None] + c[None, None, :, :] + d[None, None, None, :], axis=(1, 2, 3)
  )


@par.jit
def nonlinear_payload_network(a, b, c, mask, d):
  # Multi-step nonlinear factor payloads across 5 tensors of varying ranks (2D, 2D, 2D, 2D, 1D).
  f1 = np.exp(-0.5 * a * a)
  f2 = np.tanh(b)
  f3 = np.where(mask, c, np.float32(0.0))
  return np.sum(
    f1[:, :, None, None] * f2[None, :, :, None] * f3[None, None, :, :] * d[None, None, None, :],
    axis=(1, 2, 3),
  )


@par.jit
def higher_rank_varying_shapes(t4, t3, t2, t1):
  # 4D(b,i,j,k) * 3D(b,j,l) * 2D(k,m) * 1D(l) -> 2D(b,i) via m,k,j,l
  return np.einsum("bijk,bjl,km,l->bi", t4, t3, t2, t1)


@par.jit
def structured_semimodule_fields(a, b, px, py, pz):
  # Structured 3-field payload (px, py, pz) sharing a nonlinear 2-factor scalar network.
  w = np.exp(-a[:, :, None]) * np.tanh(b[None, :, :])
  return (
    np.sum(w * px[None, None, :], axis=(1, 2)),
    np.sum(w * py[None, None, :], axis=(1, 2)),
    np.sum(w * pz[None, None, :], axis=(1, 2)),
  )


@par.jit
def bitwise_xor_and(a, b, c):
  return par.reduce(np.bitwise_xor, a[:, :, None] & b[None, :, :] & c[None, None, :], axis=(1, 2))


def test_tropical_min_and_max_plus_float_networks():
  rng = np.random.default_rng(101)
  a = rng.normal(size=(7, 11)).astype("f")
  b = rng.normal(size=(11, 13)).astype("f")
  c = rng.normal(size=(13,)).astype("f")
  with par.options(backend="c", verify=True):
    assert any(decisions(tropical_min_plus, (a, b, c)))
    np.testing.assert_allclose(tropical_min_plus(a, b, c), tropical_min_plus.fn(a, b, c), atol=1e-5, rtol=1e-5)

  a4 = rng.normal(size=(5, 7)).astype("f")
  b4 = rng.normal(size=(7, 9)).astype("f")
  c4 = rng.normal(size=(9, 11)).astype("f")
  d4 = rng.normal(size=(11,)).astype("f")
  with par.options(backend="c", verify=True):
    assert any(decisions(tropical_max_plus_4tensor, (a4, b4, c4, d4)))
    np.testing.assert_allclose(
      tropical_max_plus_4tensor(a4, b4, c4, d4),
      tropical_max_plus_4tensor.fn(a4, b4, c4, d4),
      atol=1e-5,
      rtol=1e-5,
    )


def test_nonlinear_opaque_payloads_and_higher_rank_varying_shapes():
  rng = np.random.default_rng(202)
  a = rng.normal(size=(6, 8)).astype("f")
  b = rng.normal(size=(8, 10)).astype("f")
  c = rng.normal(size=(10, 12)).astype("f")
  mask = rng.random((10, 12)) > 0.3
  d = rng.normal(size=(12,)).astype("f")
  with par.options(backend="c", verify=True):
    assert any(decisions(nonlinear_payload_network, (a, b, c, mask, d)))
    np.testing.assert_allclose(
      nonlinear_payload_network(a, b, c, mask, d),
      nonlinear_payload_network.fn(a, b, c, mask, d),
      atol=1e-4,
      rtol=1e-4,
    )

  t4 = rng.normal(size=(3, 5, 7, 9)).astype("f")
  t3 = rng.normal(size=(3, 7, 11)).astype("f")
  t2 = rng.normal(size=(9, 13)).astype("f")
  t1 = rng.normal(size=(11,)).astype("f")
  with par.options(backend="c", verify=True):
    assert any(decisions(higher_rank_varying_shapes, (t4, t3, t2, t1)))
    np.testing.assert_allclose(
      higher_rank_varying_shapes(t4, t3, t2, t1),
      higher_rank_varying_shapes.fn(t4, t3, t2, t1),
      atol=1e-4,
      rtol=1e-4,
    )


def test_structured_semimodule_multi_field_and_payload_width_cost():
  from parakeet.transforms.index_network import Network, choose_tree

  rng = np.random.default_rng(303)
  a = rng.normal(size=(9, 13)).astype("f")
  b = rng.normal(size=(13, 17)).astype("f")
  px = rng.normal(size=(17,)).astype("f")
  py = rng.normal(size=(17,)).astype("f")
  pz = rng.normal(size=(17,)).astype("f")
  with par.options(backend="c", verify=True):
    spec = structured_semimodule_fields.specialize(a, b, px, py, pz)
    # Single unified OrderGuard with width=3 for the structured payload hyperedge!
    assert len(spec.function.order_guards) == 1
    assert 3 in spec.function.order_guards[0].network.widths
    got = structured_semimodule_fields(a, b, px, py, pz)
    expected = structured_semimodule_fields.fn(a, b, px, py, pz)
    for g, e in zip(got, expected, strict=True):
      np.testing.assert_allclose(g, e, atol=1e-4, rtol=1e-4)

  # Verify payload-width roofline cost switches order when structured payload is wide:
  # Chain A(i,j) * B(j,k) * P(k,l) with i=16, j=16, k=16, l=16 -> symmetric for width=1,
  # but when P carries 32 fields (width=32), contracting scalar A*B first avoids
  # dragging a 32-field intermediate across (j, l)!
  axes = (frozenset((0, 1)), frozenset((1, 2)), frozenset((2, 3)))
  wide = Network(axes, frozenset((0, 3)), widths=(1, 1, 32))
  assert choose_tree(wide, (16, 16, 16, 16), None) == ((0, 1), 2)


def test_carried_witness_tropical_pre_elimination():
  # Verify carried-witness GVE on an IR IndexMap(IndexReduce(min, carry=j))
  # over A[i,j] + B[j,k] + C[k]: non-witness axis k is pre-eliminated into
  # T[j] = min_k(B[j,k] + C[k]) before the carried reduction over j!
  from parakeet.ndtypes import Bool, BufType, Float32, Int64
  from parakeet.syntax import ir, ops
  from parakeet.transforms import index_network, verify
  from parakeet.transforms.lowering import row_major_index

  fn_scope = ir.Scope("fn")
  n_i, n_j, n_k = ir.Var("ni", ops.I), ir.Var("nj", ops.I), ir.Var("nk", ops.I)
  a_buf = ir.Var("a", BufType(Float32))
  b_buf = ir.Var("b", BufType(Float32))
  c_buf = ir.Var("c", BufType(Float32))
  out_v = ir.Var("out_v", BufType(Float32))
  out_j = ir.Var("out_j", BufType(Int64))
  fn_scope.owned.extend([out_v, out_j])

  m_scope = ir.Scope("loop", fn_scope)
  r_scope = ir.Scope("loop", m_scope)
  vi, vj, vk = ir.Var("i", ops.I), ir.Var("j", ops.I), ir.Var("k", ops.I)
  la = ir.Load(a_buf, row_major_index((vi, vj), (n_i, n_j)))
  lb = ir.Load(b_buf, row_major_index((vj, vk), (n_j, n_k)))
  lc = ir.Load(c_buf, vk)
  score = ops.prim("add", (ops.prim("add", (la, lb), Float32), lc), Float32)

  fa, fb, fres = ir.Var("fa", Float32), ir.Var("fb", Float32), ir.Var("fres", Float32)
  ca, cb, cres = ir.Var("ca", Int64), ir.Var("cb", Int64), ir.Var("cres", Int64)
  cond = ops.lor(
    ops.prim("isnan", (fa,), Bool),
    ops.land(ops.lnot(ops.prim("isnan", (fb,), Bool)), ops.prim("le", (fa, fb), Bool)),
  )
  carry = ir.Carry(cres, vj, ca, cb, ops.prim("select", (cond, ca, cb), Int64))
  fold = ir.Fold(fres, score, fa, fb, [], ops.prim("min", (fa, fb), Float32), None, "min", None, carries=[carry])
  red = ir.IndexReduce((n_j, n_k), (vj, vk), [], [fold], r_scope, m_scope)
  m = ir.IndexMap(
    (n_i,),
    (vi,),
    [red, ir.Store(out_v, vi, fres), ir.Store(out_j, vi, cres), ir.ReleaseScope(m_scope)],
    m_scope,
  )
  fn = ir.Function(
    "carried_tropical",
    [
      ir.ArrayParam(a_buf, ir.Var("ao", ops.I), (n_i, n_j), None),
      ir.ArrayParam(b_buf, ir.Var("bo", ops.I), (n_j, n_k), None),
      ir.ArrayParam(c_buf, ir.Var("co", ops.I), (n_k,), None),
    ],
    [ir.Alloc(out_v, n_i), ir.Alloc(out_j, n_i), m, ir.Incref(out_v), ir.Incref(out_j)],
    [
      ir.ArrayResult(out_v, ops.ZERO, (n_i,), (ops.ONE,), Float32),
      ir.ArrayResult(out_j, ops.ZERO, (n_i,), (ops.ONE,), Int64),
    ],
    fn_scope,
    dim_samples={n_i.uid: 64, n_j.uid: 64, n_k.uid: 128},
  )
  verify.verify(fn, "before")
  index_network.plan_index_networks(fn, par.config)
  verify.verify(fn, "after")
  maps = [s for s in fn.body if isinstance(s, ir.IndexMap)]
  # Must split into 2 maps: T[j] = min_k(B[j,k] + C[k]) then carried min_j(A[i,j] + T[j])!
  assert len(maps) == 2
  assert len(maps[0].shape) == 1 and maps[0].shape[0] is n_j
  fin_reds = [s for s in maps[1].body if isinstance(s, ir.IndexReduce)]
  assert len(fin_reds) == 1 and len(fin_reds[0].shape) == 1 and fin_reds[0].shape[0] is n_j
  assert len(fin_reds[0].folds[0].carries) == 1


def test_large_unordered_hypergraph_greedy_and_bitwise_gf2():
  from parakeet.transforms.index_network import Network, choose_tree

  # 12-factor unordered chain triggers greedy hypergraph contraction (>10 factors).
  n_factors = 12
  factors = tuple(frozenset((i, i + 1)) for i in range(n_factors - 1)) + (frozenset((n_factors - 1,)),)
  net = Network(factors, frozenset((0,)))
  sizes = tuple([64] * n_factors)
  tree = choose_tree(net, sizes, None)
  assert tree is not None

  # Bitwise (xor, and) GF(2) semiring
  rng = np.random.default_rng(505)
  a = rng.integers(0, 255, size=(5, 7), dtype=np.int32)
  b = rng.integers(0, 255, size=(7, 9), dtype=np.int32)
  c = rng.integers(0, 255, size=(9,), dtype=np.int32)
  with par.options(backend="c", verify=True):
    assert any(decisions(bitwise_xor_and, (a, b, c)))
    ref = np.bitwise_xor.reduce(np.bitwise_xor.reduce(a[:, :, None] & b[None, :, :] & c[None, None, :], axis=2), axis=1)
    np.testing.assert_array_equal(bitwise_xor_and(a, b, c), ref)
