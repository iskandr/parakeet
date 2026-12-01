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
