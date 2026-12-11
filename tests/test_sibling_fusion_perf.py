"""Regression tests for cached canonical shape keys and sibling-fusion lookahead."""

from __future__ import annotations

import numpy as np

import parakeet as par
from parakeet.syntax import ir, ops
from parakeet.transforms import fusion
from parakeet.transforms.analysis import IndexFacts

I64 = ops.I


def test_index_facts_canon_key_transitive_expr_eqs():
  """``IndexFacts.canon_key`` matches ``same_expr`` across transitive ``expr_eqs`` chains."""
  a = ir.Var("a", I64)
  b = ir.Var("b", I64)
  c = ir.Var("c", I64)
  d = ir.Var("d", I64)
  ab = ops.imul(a, b)
  cd = ops.imul(c, d)
  e = ir.Var("e", I64)
  f = ir.Var("f", I64)
  ef = ops.imul(e, f)

  facts = IndexFacts()
  facts.record_equality(ab, cd)
  facts.record_equality(cd, ef)

  assert facts.same_expr(ab, ef)
  assert facts.canon_key(ab) == facts.canon_key(ef)
  assert facts.canon_key(ab) == facts.canon_key(cd)

  # Forked child stays isolated when recording additional equalities
  child = facts.fork()
  g = ir.Var("g", I64)
  h = ir.Var("h", I64)
  gh = ops.imul(g, h)
  child.record_equality(ef, gh)
  assert child.same_expr(ab, gh)
  assert child.canon_key(ab) == child.canon_key(gh)
  assert not facts.same_expr(ab, gh)
  assert facts.canon_key(ab) != facts.canon_key(gh)


def test_index_facts_fresh_assign_preserves_poly_cache():
  """Recording a fresh SSA integer assignment preserves unrelated ``_poly_cache`` entries."""
  x = ir.Var("x", I64)
  y = ir.Var("y", I64)
  z = ir.Var("z", I64)
  facts = IndexFacts()
  facts.record_stmt(ir.Assign(y, ops.iadd(x, ops.ONE)))
  _ = facts.affine(y)
  assert y.uid in facts._poly_cache

  # Fresh unseen variable z must not clear y's cached polynomial
  facts.record_stmt(ir.Assign(z, ops.imul(x, ir.Const(2, I64))))
  assert y.uid in facts._poly_cache
  assert facts.same_expr(z, ops.iadd(x, x))


def test_sibling_fusion_bounded_calls_on_many_shapes(monkeypatch):
  """Sibling fusion over many heterogeneous maps avoids redundant ``same_iteration_shape`` /
  ``buffer_accesses`` rescans while fusing all same-shape groups identically."""
  calls = {"same_iter": 0, "buf_acc": 0}
  orig_same_iter = IndexFacts.same_iteration_shape
  orig_buf_acc = fusion.buffer_accesses

  def count_same_iter(self, a, b):
    calls["same_iter"] += 1
    return orig_same_iter(self, a, b)

  def count_buf_acc(*a, **kw):
    calls["buf_acc"] += 1
    return orig_buf_acc(*a, **kw)

  @par.jit
  def multi_update(a0, b0, a1, b1, a2, b2, a3, b3, a4, b4, a5, b5):
    return (
      a0 + b0 * np.float32(0.1),
      a1 + b1 * np.float32(0.2),
      a2 + b2 * np.float32(0.3),
      a3 + b3 * np.float32(0.4),
      a4 + b4 * np.float32(0.5),
      a5 + b5 * np.float32(0.6),
    )

  rng = np.random.default_rng(7)
  args = [
    rng.standard_normal(64).astype(np.float32),
    rng.standard_normal(64).astype(np.float32),
    rng.standard_normal((16, 16)).astype(np.float32),
    rng.standard_normal((16, 16)).astype(np.float32),
    rng.standard_normal(64).astype(np.float32),
    rng.standard_normal(64).astype(np.float32),
    rng.standard_normal((8, 32)).astype(np.float32),
    rng.standard_normal((8, 32)).astype(np.float32),
    rng.standard_normal((16, 16)).astype(np.float32),
    rng.standard_normal((16, 16)).astype(np.float32),
    rng.standard_normal((8, 32)).astype(np.float32),
    rng.standard_normal((8, 32)).astype(np.float32),
  ]

  monkeypatch.setattr(IndexFacts, "same_iteration_shape", count_same_iter)
  monkeypatch.setattr(fusion, "buffer_accesses", count_buf_acc)

  with par.options(backend="c", verify=True):
    outs = multi_update(*args)

  # Same-shape lookahead uses cached canonical keys rather than calling same_iteration_shape O(N^2) times.
  assert calls["same_iter"] <= 24, f"too many same_iteration_shape calls: {calls}"
  for i in range(6):
    expected = args[2 * i] + args[2 * i + 1] * np.float32(0.1 * (i + 1))
    np.testing.assert_allclose(np.asarray(outs[i]), expected, rtol=1e-5, atol=1e-5)
