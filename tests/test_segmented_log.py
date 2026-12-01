import numpy as np
import pytest

import parakeet as par


def normalize(r, beta):
  return par.segmented_logsumexp(r, beta, return_weights=True), par.segmented_log_softmax(r)


def weighted_sum(r):
  lse, w = par.segmented_logsumexp(r, 1.7, return_weights=True)
  return np.sum(lse) + np.sum(w.values**2) + 0.3 * np.sum(par.segmented_log_softmax(r).values ** 2)


def nested(values, inner, outer):
  return np.sum(par.nested_segmented_logsumexp(values, inner, outer))


def test_log_reductions_and_weights():
  offsets = np.array([0, 0, 2, 3, 6])
  values = np.array([[1000.0, -400.0], [1.0, 300.0], [5.0, 11.0], [1.0, 10.0], [3.0, 1.0], [2.0, 11.0]])
  r = par.RaggedArray(values, offsets)
  for beta in (1.0, -0.3):
    (out, p), logp = par.jit(normalize)(r, beta)
    for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
      x = values[lo:hi]
      expected = np.logaddexp.reduce(beta * x, axis=0) / beta
      np.testing.assert_allclose(out[i], expected, rtol=1e-12)
      np.testing.assert_allclose(p.values[lo:hi], np.exp(beta * x - expected * beta), atol=1e-13)
      np.testing.assert_allclose(logp.values[lo:hi], x - np.logaddexp.reduce(x, axis=0), atol=1e-12)
  with pytest.raises(ValueError, match="nonzero beta"):
    par.jit(normalize)(r, 0.0)


def test_vjp_and_nested_offsets():
  values = np.array([0.2, 1.1, -0.7, 2.0, 3.3])
  inner = np.array([0, 2, 2, 5], dtype="q")
  outer = np.array([0, 2, 3], dtype="q")
  actual = par.nested_segmented_logsumexp(values, inner, outer)
  np.testing.assert_allclose(actual, [np.logaddexp.reduce(values[:2]), np.logaddexp.reduce(values[2:])])
  np.testing.assert_allclose(par.grad(nested)(values, inner, outer), np.exp(values - np.repeat(actual, [2, 3])))
  offs = np.array([0, 2, 5], dtype="q")

  def loss(v):
    return par.jit(weighted_sum)(par.RaggedArray(v, offs))

  delta = np.eye(5) * 1e-5
  expected = np.array([(loss(values + d) - loss(values - d)) / (2e-5) for d in delta])
  np.testing.assert_allclose(
    par.grad(weighted_sum)(par.RaggedArray(values, offs)).values, expected, rtol=1e-6, atol=1e-8
  )


def logp_sum(values, offsets):
  return np.sum(par.segmented_log_softmax(par.RaggedArray(values, offsets)).values)


def test_strided_and_masked_segments():
  scores = np.array([-np.inf, 8.0, -np.inf, 8.0, 1.0, 8.0, -np.inf, 8.0, 2.0, 8.0])[::2]
  offsets = np.array([0, 2, 2, 5], dtype="q")
  (lse, weights), logp = par.jit(normalize)(par.RaggedArray(scores, offsets), 1.0)
  z = np.logaddexp(1.0, 2.0)
  np.testing.assert_allclose(lse, [-np.inf, -np.inf, z])
  np.testing.assert_allclose(weights.values, [0, 0, np.exp(1 - z), 0, np.exp(2 - z)])
  np.testing.assert_allclose(logp.values, [-np.inf, -np.inf, 1 - z, -np.inf, 2 - z])
  np.testing.assert_allclose(
    par.grad(logp_sum)(scores, offsets), [0, 0, 1 - 2 * np.exp(1 - z), 0, 1 - 2 * np.exp(2 - z)]
  )


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_input_accumulates_in_float32(dtype):
  typ = np.float16 if dtype == "float16" else pytest.importorskip("ml_dtypes").bfloat16
  scores = np.linspace(-8, 8, 1024).astype(typ)
  offsets = np.array([0, len(scores)], dtype="q")
  ragged = par.RaggedArray(scores, offsets)
  result = par.segmented_logsumexp(ragged)
  assert result.dtype == np.float32
  np.testing.assert_allclose(result, np.logaddexp.reduce(scores.astype("d")), rtol=1e-6)
