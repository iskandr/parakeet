import numpy as np
import pytest

import parakeet.dsl as dsl


def test_source_free_program_reuses_nodes_and_checks_shapes():
  left = dsl.TensorSpec((4, 5))
  weight = dsl.TensorSpec((5, 3))
  builder = eval("lambda a, w: (a @ w + 1).tanh().sum(axis=0)")
  kernel = dsl.program(left, weight)(builder)
  a = np.arange(20, dtype="f").reshape(4, 5) / 10
  w = np.arange(15, dtype="f").reshape(5, 3) / 8
  expected = np.tanh(a @ w + 1).sum(axis=0)
  np.testing.assert_allclose(kernel(a, w), expected, rtol=1e-5)
  with pytest.raises(TypeError, match="signature"):
    kernel(a[:2], w)
  with pytest.raises(ValueError, match="contraction"):
    dsl.program(weight, left)(builder)
  pytest.importorskip("jax")
  dot = next(line for line in kernel.stablehlo().splitlines() if "stablehlo.dot_general" in line)
  assert "precision = [HIGHEST, HIGHEST]" in dot


def test_views_predication_and_export():
  spec = dsl.TensorSpec((2, 3))

  @dsl.program(spec)
  def kernel(x):
    y = x.transpose().reshape((3, 2))
    z = (y > 0).select(y, 0)
    return z, z.sum(axis=1, keepdims=True).broadcast_to((3, 2))

  x = np.array([[1.0, -2.0, 3.0], [-3.0, 2.0, 0.0]], dtype="f")
  z = np.maximum(x.T, 0.0)
  expected = z, np.broadcast_to(z.sum(axis=1, keepdims=True), (3, 2))
  for got, ref in zip(kernel(x), expected, strict=True):
    np.testing.assert_array_equal(got, ref)
  pytest.importorskip("jax")
  for got, ref in zip(kernel(x, backend="stablehlo"), expected, strict=True):
    np.testing.assert_array_equal(got, ref)
  text = kernel.stablehlo()
  assert "stablehlo.reduce" in text and "stablehlo.transpose" in text


def test_native_composition_and_gradient():
  import parakeet as par

  @dsl.program(dsl.TensorSpec((7,)))
  def square(x):
    return x * x

  @par.jit
  def loss(x):
    return np.sum(square(x))

  x = np.arange(7, dtype=np.float32)
  np.testing.assert_array_equal(par.grad(loss)(x), 2 * x)


def test_dynamic_closed_loop_and_empty_domain():
  @dsl.program(dsl.TensorSpec((), np.int32), dsl.TensorSpec((5,)), dsl.TensorSpec((5,)))
  def advance(n, x, velocity):
    return dsl.for_loop(n, lambda i, state, v: (state + v).tanh(), x, velocity)

  x = np.arange(5, dtype="f") / 7
  v = np.ones(5, dtype="f") / 4
  for count in (0, 4):
    ref = x.copy()
    for _ in range(count):
      ref = np.tanh(ref + v)
    args = np.array(count, dtype="i"), x, v
    np.testing.assert_allclose(advance(*args), ref, rtol=1e-5)
    pytest.importorskip("jax")
    np.testing.assert_allclose(advance(*args, backend="stablehlo"), ref, rtol=1e-5)
  assert "stablehlo.while" in advance.stablehlo()
