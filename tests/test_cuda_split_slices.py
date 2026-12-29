"""Warp scheduling of independent split reductions with vector outputs."""

import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.kernel_lower_coop import _shuffle_combiner
from parakeet.ndtypes import Float64, Int64
from parakeet.syntax import ir


@par.jit
def _weighted_rows(x, weights):
  n, d = x.shape
  vectors = np.empty((2, d))
  scores = np.empty(2)
  count = (n + 1) // 2

  def run(c):
    lo = c * count
    hi = lo + count
    if hi > n:
      hi = n
    total = 0.0
    for j in range(d):
      vectors[c, j] = 0.0
    for i in range(lo, hi):
      score = 0.0
      for j in range(d):
        score += x[i, j] * weights[j]
      value = np.tanh(score)
      total += value
      for j in range(d):
        vectors[c, j] += x[i, j] * value
    scores[c] = total

  par.parfor(run, 2)
  return scores, vectors


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX")
def test_split_slice_nonlinear_payload_and_empty_subranges(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(271)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    for n, d in [(5, 13), (131, 65)]:
      x = rng.normal(size=(n, d))
      w = rng.normal(size=d)
      spec = _weighted_rows.specialize(x, w)
      assert any(k.device and k.device.extra.get("tiled", {}).get("warp_slices") for k in spec.module.kernels)
      totals, vectors = _weighted_rows(x, w)
      for i, part in enumerate(np.array_split(x, 2)):
        values = np.tanh(part @ w)
        np.testing.assert_allclose(totals[i], values.sum(), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(vectors[i], values @ part, rtol=1e-10, atol=1e-10)


def test_shuffle_needs_a_neutral_seed_and_reorderable_combiner():
  acc = ir.Var("acc", Float64)
  v = ir.Var("v", Float64)
  loop = ir.ForRange(
    ir.Var("i", Int64),
    ir.Const(0, Int64),
    ir.Const(33, Int64),
    ir.Const(1, Int64),
    [],
    ir.Scope("loop"),
    True,
    ("mul", [acc]),
  )
  loop.body = [ir.Assign(acc, ir.Prim("mul", (acc, v), Float64))]
  seed = ir.Assign(acc, ir.Const(1.0, Float64))
  assert _shuffle_combiner(loop, seed) is not None
  assert _shuffle_combiner(loop, ir.Assign(acc, ir.Const(2.0, Float64))) is None
  loop.body = [ir.Assign(acc, ir.Prim("sub", (acc, v), Float64))]
  assert _shuffle_combiner(loop, ir.Assign(acc, ir.Const(0.0, Float64))) is None


def test_shuffle_cannot_discard_another_carried_field():
  acc = ir.Var("acc", Float64)
  carried = ir.Var("carried", Float64)
  value = ir.Var("value", Float64)
  seed = ir.Assign(acc, ir.Const(0.0, Float64))
  loop = ir.ForRange(
    ir.Var("i", Int64),
    ir.Const(0, Int64),
    ir.Const(33, Int64),
    ir.Const(1, Int64),
    [
      ir.Assign(carried, ir.Prim("add", (carried, value), Float64)),
      ir.Assign(acc, ir.Prim("add", (acc, carried), Float64)),
    ],
    ir.Scope("loop"),
    True,
    ("add", [carried, acc]),
  )
  assert _shuffle_combiner(loop, seed) is None
