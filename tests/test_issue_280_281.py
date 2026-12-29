"""Tests for GitHub issues #280 (nanoGPT per-specialization compile-phase attribution)
and #281 (complete einsum ellipses/diagonals, tensordot, einops & opt_einsum adapters)."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

import parakeet as par
from parakeet import einops as par_einops
from parakeet.errors import StaticValueError, TypeInferenceError
from parakeet.lib import core as lib_core

RNG = np.random.default_rng(280281)


def _numerical_grad(fn, args, wrt_idx: int, eps: float = 1e-6):
  x = np.asarray(args[wrt_idx], dtype=np.float64)
  grad = np.zeros_like(x)
  it = np.nditer(x, flags=["multi_index"])
  while not it.finished:
    idx = it.multi_index
    xp = x.copy()
    xm = x.copy()
    xp[idx] += eps
    xm[idx] -= eps
    ap = list(args)
    am = list(args)
    ap[wrt_idx] = xp
    am[wrt_idx] = xm
    grad[idx] = (float(fn(*ap)) - float(fn(*am))) / (2.0 * eps)
    it.iternext()
  return grad


# ===========================================================================
# Part A — Issue #280: Per-specialization compile-phase attribution
# ===========================================================================


def _make_nanogpt_case(name: str, layers: int, dtype):
  from benchmarks.nanogpt_bench import GPTConfig, init_gpt

  cfg = GPTConfig(name, batch=2, context=4, width=8, heads=2, layers=layers, vocab=16)
  rng = np.random.default_rng(100 + layers)
  initial = init_gpt(cfg, seed=layers)
  if dtype is not np.float32:
    initial = par.tree_map(lambda a: a.astype(dtype), initial)
  tokens = rng.integers(0, cfg.vocab, size=(cfg.batch, cfg.context), dtype=np.int64)
  targets = rng.integers(0, cfg.vocab, size=(cfg.batch, cfg.context), dtype=np.int64)
  causal = np.tril(np.ones((cfg.context, cfg.context), dtype=bool))
  return cfg, initial, tokens, targets, causal


def _clear_step_fn_cache(step_fn):
  par.api._tables.pop(step_fn.fn.__code__, None)
  step_fn._mru = None
  step_fn._variant_cache = None


def test_nanogpt_specialization_attribution_both_orders():
  """Running two distinct specializations in either order (A, B) or (B, A) must
  attribute each benchmark result to its exact executed Specialization and label
  cold compiles vs warm cache reuse explicitly."""
  from benchmarks.nanogpt_bench import bench_parakeet, step_batched_compiled

  case_a = _make_nanogpt_case("tiny_f32_L1", layers=1, dtype=np.float32)
  case_b = _make_nanogpt_case("tiny_f64_L2", layers=2, dtype=np.float64)

  for order_name, first, second in (("A_then_B", case_a, case_b), ("B_then_A", case_b, case_a)):
    _clear_step_fn_cache(step_batched_compiled)
    try:
      r1 = bench_parakeet(*first, variant="batched", backend="c", steps=2)
      r2 = bench_parakeet(*second, variant="batched", backend="c", steps=2)
      r1_warm = bench_parakeet(*first, variant="batched", backend="c", steps=2)

      specs_by_id = {id(s): s for s in step_batched_compiled.specializations}
      assert len(specs_by_id) >= 2, f"{order_name}: expected >=2 distinct specializations"

      assert r1["compile_cache_reused"] is False
      assert r1["warm_reuse"] is False
      assert r1["cold_compile_s"] == r1["compile_s"]

      assert r2["compile_cache_reused"] is False
      assert r2["warm_reuse"] is False
      assert r2["cold_compile_s"] == r2["compile_s"]

      assert r1["specialization_id"] != r2["specialization_id"]
      assert r1["specialization_key"] != r2["specialization_key"]
      assert r1["specialization_backend"] == "c"
      assert r2["specialization_backend"] == "c"

      spec1 = specs_by_id[r1["specialization_id"]]
      spec2 = specs_by_id[r2["specialization_id"]]
      assert r1["compile_phases_ms"] == spec1.compile_phases_ms
      assert r2["compile_phases_ms"] == spec2.compile_phases_ms
      # Distinct layer counts guarantee distinct IR sizes so r2 could never be mistaken for r1.
      assert r1["compile_phases_ms"]["ir_stmts_before"] != r2["compile_phases_ms"]["ir_stmts_before"]

      # Warm reuse of first specialization in the same process.
      assert r1_warm["compile_cache_reused"] is True
      assert r1_warm["warm_reuse"] is True
      assert r1_warm["cold_compile_s"] is None
      assert r1_warm["specialization_id"] == r1["specialization_id"]
      assert r1_warm["compile_phases_ms"] == spec1.compile_phases_ms
    finally:
      _clear_step_fn_cache(step_batched_compiled)


# ===========================================================================
# Part B1 — Complete np.einsum: ellipses & diagonals
# ===========================================================================


def test_einsum_ellipses_batch_dims_and_broadcasting():
  @par.jit
  def bmm_ell(a, b):
    return np.einsum("...ij,...jk->...ik", a, b)

  @par.jit
  def dot_ell(a, b):
    return np.einsum("...i,...i->...", a, b)

  @par.jit
  def transpose_ell(a):
    return np.einsum("...ij->...ji", a)

  @par.jit
  def implicit_bmm_ell(a, b):
    return np.einsum("...ij,...jk", a, b)

  @par.jit
  def implicit_trailing_ell(a, b):
    return np.einsum("i...,j...", a, b)

  @par.jit
  def middle_ell_contract(a, b):
    return np.einsum("i...j,j...k->i...k", a, b)

  @par.jit
  def trailing_ell_contract(a, b):
    return np.einsum("ij...,jk...->ik...", a, b)

  @par.jit
  def move_ell_to_middle(a):
    return np.einsum("...ij->i...j", a)

  @par.jit
  def move_ell_to_end(a):
    return np.einsum("...ij->ij...", a)

  @par.jit
  def ell_scale(a, s):
    return np.einsum("...,...->...", a, s)

  @par.jit
  def interleaved_ell(a, b):
    return np.einsum(a, [Ellipsis, 0, 1], b, [Ellipsis, 1, 2], [Ellipsis, 0, 2])

  # 0D, 1D, 2D, 3D batch dimensions
  for batch in ((), (3,), (2, 3), (2, 2, 3)):
    a = RNG.standard_normal((*batch, 4, 5))
    b = RNG.standard_normal((*batch, 5, 6))
    np.testing.assert_allclose(bmm_ell(a, b), np.einsum("...ij,...jk->...ik", a, b), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(implicit_bmm_ell(a, b), np.einsum("...ij,...jk", a, b), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(transpose_ell(a), np.einsum("...ij->...ji", a), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(move_ell_to_middle(a), np.einsum("...ij->i...j", a), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(move_ell_to_end(a), np.einsum("...ij->ij...", a), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
      interleaved_ell(a, b),
      np.einsum(a, [Ellipsis, 0, 1], b, [Ellipsis, 1, 2], [Ellipsis, 0, 2]),
      rtol=1e-12,
      atol=1e-12,
    )

  # 0D ellipsis dot product (scalar result) and batched dot products
  for batch in ((), (4,), (2, 3)):
    u = RNG.standard_normal((*batch, 5))
    v = RNG.standard_normal((*batch, 5))
    np.testing.assert_allclose(dot_ell(u, v), np.einsum("...i,...i->...", u, v), rtol=1e-12, atol=1e-12)

  # Multi-dimensional broadcast along '...' (different ranks & size-1 dims)
  a_bc = RNG.standard_normal((2, 1, 4, 5))
  b_bc = RNG.standard_normal((1, 3, 5, 6))
  np.testing.assert_allclose(bmm_ell(a_bc, b_bc), np.einsum("...ij,...jk->...ik", a_bc, b_bc), rtol=1e-12, atol=1e-12)

  a_4d = RNG.standard_normal((2, 3, 4, 5))
  b_2d = RNG.standard_normal((5, 6))
  np.testing.assert_allclose(bmm_ell(a_4d, b_2d), np.einsum("...ij,...jk->...ik", a_4d, b_2d), rtol=1e-12, atol=1e-12)
  a_2d = RNG.standard_normal((4, 5))
  b_4d = RNG.standard_normal((2, 3, 5, 6))
  np.testing.assert_allclose(bmm_ell(a_2d, b_4d), np.einsum("...ij,...jk->...ik", a_2d, b_4d), rtol=1e-12, atol=1e-12)

  # Implicit output with trailing ellipsis: '...' must come first in output
  t1 = RNG.standard_normal((2, 3, 1))
  t2 = RNG.standard_normal((4, 1, 5))
  np.testing.assert_allclose(implicit_trailing_ell(t1, t2), np.einsum("i...,j...", t1, t2), rtol=1e-12, atol=1e-12)

  # Middle & trailing ellipses with broadcasting
  m1 = RNG.standard_normal((2, 3, 1, 4))
  m2 = RNG.standard_normal((4, 1, 5, 6))
  np.testing.assert_allclose(
    middle_ell_contract(m1, m2), np.einsum("i...j,j...k->i...k", m1, m2), rtol=1e-12, atol=1e-12
  )
  tr1 = RNG.standard_normal((2, 4, 3, 1))
  tr2 = RNG.standard_normal((4, 5, 1, 6))
  np.testing.assert_allclose(
    trailing_ell_contract(tr1, tr2), np.einsum("ij...,jk...->ik...", tr1, tr2), rtol=1e-12, atol=1e-12
  )

  # Scalar broadcast with '...'
  np.testing.assert_allclose(ell_scale(a_2d, np.array(2.5)), np.einsum("...,...->...", a_2d, np.array(2.5)))

  # optimize= and dtype= kwargs
  @par.jit
  def einsum_kwargs(a, b):
    return np.einsum("...ij,...jk->...ik", a, b, optimize=True, dtype=np.float64)

  af = RNG.standard_normal((2, 3, 4)).astype(np.float32)
  bf = RNG.standard_normal((2, 4, 5)).astype(np.float32)
  res = einsum_kwargs(af, bf)
  assert res.dtype == np.float64
  np.testing.assert_allclose(res, np.einsum("...ij,...jk->...ik", af, bf, dtype=np.float64), rtol=1e-6, atol=1e-6)


def test_einsum_diagonals_and_traces():
  @par.jit
  def diag_2d(a):
    return np.einsum("ii->i", a)

  @par.jit
  def trace_2d(a):
    return np.einsum("ii->", a)

  @par.jit
  def trace_2d_implicit(a):
    return np.einsum("ii", a)

  @par.jit
  def diag_3way(a):
    return np.einsum("iii->i", a)

  @par.jit
  def batch_trace(a):
    return np.einsum("...ii->...", a)

  @par.jit
  def batch_trace_implicit(a):
    return np.einsum("...ii", a)

  @par.jit
  def batch_diag(a):
    return np.einsum("...ii->...i", a)

  @par.jit
  def partial_diag(a):
    return np.einsum("iji->ij", a)

  @par.jit
  def diag_contract(a, b):
    return np.einsum("iij,jk->ik", a, b)

  @par.jit
  def diag_pair(a, b):
    return np.einsum("ii,ii->i", a, b)

  @par.jit
  def diag_mul_mat(a, b):
    return np.einsum("ii,ij->j", a, b)

  @par.jit
  def fused_delayed_diag(a, b):
    return np.einsum("...ii->...", a * 2.0 + b)

  m = RNG.standard_normal((5, 5))
  m2 = RNG.standard_normal((5, 5))
  t3 = RNG.standard_normal((4, 4, 4))
  b1 = RNG.standard_normal((3, 5, 5))
  b2 = RNG.standard_normal((2, 3, 4, 4))
  iji = RNG.standard_normal((4, 6, 4))
  iij = RNG.standard_normal((4, 4, 5))
  jk = RNG.standard_normal((5, 3))

  np.testing.assert_allclose(diag_2d(m), np.einsum("ii->i", m))
  np.testing.assert_allclose(diag_2d(m.T), np.einsum("ii->i", m.T))
  np.testing.assert_allclose(trace_2d(m), np.einsum("ii->", m))
  np.testing.assert_allclose(trace_2d_implicit(m), np.einsum("ii", m))
  np.testing.assert_allclose(diag_3way(t3), np.einsum("iii->i", t3))
  np.testing.assert_allclose(batch_trace(b1), np.einsum("...ii->...", b1))
  np.testing.assert_allclose(batch_trace(b2), np.einsum("...ii->...", b2))
  np.testing.assert_allclose(batch_trace_implicit(b1), np.einsum("...ii", b1))
  np.testing.assert_allclose(batch_diag(b1), np.einsum("...ii->...i", b1))
  np.testing.assert_allclose(batch_diag(b2), np.einsum("...ii->...i", b2))
  np.testing.assert_allclose(partial_diag(iji), np.einsum("iji->ij", iji))
  np.testing.assert_allclose(diag_contract(iij, jk), np.einsum("iij,jk->ik", iij, jk), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(diag_pair(m, m2), np.einsum("ii,ii->i", m, m2))
  np.testing.assert_allclose(diag_mul_mat(m, m2), np.einsum("ii,ij->j", m, m2), rtol=1e-12, atol=1e-12)

  # Fused delayed diagonal: no intermediate 3D allocation for (a * 2 + b)
  b1_other = RNG.standard_normal((3, 5, 5))
  np.testing.assert_allclose(fused_delayed_diag(b1, b1_other), np.einsum("...ii->...", b1 * 2.0 + b1_other))
  ir_str = fused_delayed_diag.specialize(b1, b1_other).ir
  alloc_lines = [ln for ln in ir_str.splitlines() if "alloc(" in ln]
  assert len(alloc_lines) == 1, f"expected single fused output allocation, got:\n{ir_str}"


def test_einsum_validation_errors():
  @par.jit
  def missing_out_ell(a):
    return np.einsum("...ij->ij", a)

  with pytest.raises(StaticValueError, match="output subscripts must also include"):
    missing_out_ell(np.ones((2, 3, 4)))

  @par.jit
  def double_ell(a):
    return np.einsum("...i...->...i", a)

  with pytest.raises(StaticValueError, match="invalid subscripts"):
    double_ell(np.ones((2, 3, 4)))

  @par.jit
  def unknown_out(a):
    return np.einsum("ij->ik", a)

  with pytest.raises(StaticValueError, match="not present in inputs"):
    unknown_out(np.ones((2, 3)))

  @par.jit
  def too_few_dims(a):
    return np.einsum("...ijk->...i", a)

  with pytest.raises(TypeInferenceError, match="at least 3 dimensions"):
    too_few_dims(np.ones((2, 3)))

  # Intra-operand diagonal mismatch (including size-1 vs N: NO broadcasting on diagonals!)
  @par.jit
  def diag_bad(a):
    return np.einsum("ii->i", a)

  with pytest.raises((ValueError, TypeInferenceError)):
    diag_bad(np.ones((2, 3)))
  with pytest.raises((ValueError, TypeInferenceError)):
    diag_bad(np.ones((1, 3)))


def test_einsum_autodiff_ellipses_and_diagonals():
  def loss_ell_bmm(a, b):
    return np.sum(np.einsum("...ij,...jk->...ik", a, b) ** 2)

  def loss_batch_trace(a):
    return np.sum(np.einsum("...ii->...", a) ** 2)

  def loss_batch_diag(a):
    return np.sum(np.einsum("...ii->...i", a) ** 3)

  def loss_partial_diag(a):
    return np.sum(np.einsum("iji->ij", a) ** 2)

  def loss_diag_mat(a, b):
    return np.sum(np.einsum("ii,ij->j", a, b) ** 2)

  a_bc = RNG.standard_normal((2, 1, 3, 4))
  b_bc = RNG.standard_normal((1, 3, 4, 2))
  ga, gb = par.grad(loss_ell_bmm, wrt=(0, 1))(a_bc, b_bc)
  np.testing.assert_allclose(ga, _numerical_grad(loss_ell_bmm, (a_bc, b_bc), 0), rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(gb, _numerical_grad(loss_ell_bmm, (a_bc, b_bc), 1), rtol=1e-5, atol=1e-5)

  x3 = RNG.standard_normal((2, 4, 4))
  np.testing.assert_allclose(
    par.grad(loss_batch_trace)(x3), _numerical_grad(loss_batch_trace, (x3,), 0), rtol=1e-5, atol=1e-5
  )
  np.testing.assert_allclose(
    par.grad(loss_batch_diag)(x3), _numerical_grad(loss_batch_diag, (x3,), 0), rtol=1e-5, atol=1e-5
  )

  x_iji = RNG.standard_normal((3, 4, 3))
  np.testing.assert_allclose(
    par.grad(loss_partial_diag)(x_iji), _numerical_grad(loss_partial_diag, (x_iji,), 0), rtol=1e-5, atol=1e-5
  )

  m1 = RNG.standard_normal((4, 4))
  m2 = RNG.standard_normal((4, 3))
  gm1, gm2 = par.grad(loss_diag_mat, wrt=(0, 1))(m1, m2)
  np.testing.assert_allclose(gm1, _numerical_grad(loss_diag_mat, (m1, m2), 0), rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(gm2, _numerical_grad(loss_diag_mat, (m1, m2), 1), rtol=1e-5, atol=1e-5)

  # Forward-mode JVP check
  da = RNG.standard_normal(x3.shape)
  val, dval = par.jvp(loss_batch_trace, (x3,), (da,))
  np.testing.assert_allclose(val, loss_batch_trace(x3), rtol=1e-12, atol=1e-12)
  eps = 1e-6
  expected_dval = (loss_batch_trace(x3 + eps * da) - loss_batch_trace(x3 - eps * da)) / (2 * eps)
  np.testing.assert_allclose(dval, expected_dval, rtol=1e-5, atol=1e-5)


# ===========================================================================
# Part B2 — np.tensordot
# ===========================================================================


def test_tensordot_comprehensive():
  @par.jit
  def td_default(a, b):
    return np.tensordot(a, b)

  @par.jit
  def td_k0(a, b):
    return np.tensordot(a, b, axes=0)

  @par.jit
  def td_k1(a, b):
    return np.tensordot(a, b, axes=1)

  @par.jit
  def td_pair_ints(a, b):
    return np.tensordot(a, b, axes=(1, 0))

  @par.jit
  def td_neg_pair(a, b):
    return np.tensordot(a, b, axes=(-1, 0))

  @par.jit
  def td_seq_pair(a, b):
    return np.tensordot(a, b, axes=([0, 2], [1, 0]))

  @par.jit
  def td_neg_seq_pair(a, b):
    return np.tensordot(a, b, axes=([-3, -1], [-2, -3]))

  @par.jit
  def td_empty_seq(a, b):
    return np.tensordot(a, b, axes=([], []))

  a2 = RNG.standard_normal((3, 4))
  b2 = RNG.standard_normal((4, 5))
  a3 = RNG.standard_normal((2, 3, 4))
  b3 = RNG.standard_normal((4, 2, 5))

  # Default axes=2 producing 0-d scalar
  np.testing.assert_allclose(td_default(a2, a2), np.tensordot(a2, a2), rtol=1e-12, atol=1e-12)
  # axes=0 outer product and 0-d x 0-d
  np.testing.assert_allclose(td_k0(a2, b2), np.tensordot(a2, b2, axes=0), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(td_k0(np.array(2.5), np.array(-3.0)), np.tensordot(np.array(2.5), np.array(-3.0), axes=0))
  # axes=1 (2D matmul and 3D)
  np.testing.assert_allclose(td_k1(a2, b2), np.tensordot(a2, b2, axes=1), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(td_k1(a3, b3), np.tensordot(a3, b3, axes=1), rtol=1e-12, atol=1e-12)
  # Integer pair & negative axes
  np.testing.assert_allclose(td_pair_ints(a2, b2), np.tensordot(a2, b2, axes=(1, 0)), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(td_neg_pair(a2, b2), np.tensordot(a2, b2, axes=(-1, 0)), rtol=1e-12, atol=1e-12)
  # Sequence pairs (positive & negative) and empty sequences
  np.testing.assert_allclose(td_seq_pair(a3, b3), np.tensordot(a3, b3, axes=([0, 2], [1, 0])), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(
    td_neg_seq_pair(a3, b3), np.tensordot(a3, b3, axes=([-3, -1], [-2, -3])), rtol=1e-12, atol=1e-12
  )
  np.testing.assert_allclose(td_empty_seq(a2, b2), np.tensordot(a2, b2, axes=([], [])), rtol=1e-12, atol=1e-12)

  # Autodiff through tensordot
  def td_loss(x, y):
    return np.sum(np.tensordot(x, y, axes=([0, 2], [1, 0])) ** 2)

  gx, gy = par.grad(td_loss, wrt=(0, 1))(a3, b3)
  np.testing.assert_allclose(gx, _numerical_grad(td_loss, (a3, b3), 0), rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(gy, _numerical_grad(td_loss, (a3, b3), 1), rtol=1e-5, atol=1e-5)

  # Error validation
  @par.jit
  def td_bad_neg(a, b):
    return np.tensordot(a, b, axes=-1)

  with pytest.raises(StaticValueError, match="non-negative"):
    td_bad_neg(a2, b2)

  @par.jit
  def td_bad_dup(a, b):
    return np.tensordot(a, b, axes=([0, 0], [0, 1]))

  with pytest.raises(StaticValueError, match="duplicate axis"):
    td_bad_dup(a2, b2)

  @par.jit
  def td_bad_len(a, b):
    return np.tensordot(a, b, axes=([0, 1], [0]))

  with pytest.raises(TypeInferenceError, match="same length"):
    td_bad_len(a2, b2)


# ===========================================================================
# Part B3 — einops (par.einops + optional einops / opt_einsum hooks)
# ===========================================================================


def test_einops_rearrange_eager_and_jit():
  @par.jit
  def split_heads_static(x):
    return par_einops.rearrange(x, "b t (h d) -> b h t d", h=4)

  @par.jit
  def split_heads_dynamic(x, h):
    return par_einops.rearrange(x, "b t (h d) -> b h t d", h=h)

  @par.jit
  def merge_heads(x):
    return par_einops.rearrange(x, "b h t d -> b t (h d)")

  @par.jit
  def multi_split(x):
    return par_einops.rearrange(x, "(b1 b2) (h1 h2) -> (b1 h1) (b2 h2)", b1=2, h1=3)

  @par.jit
  def ell_lead(x):
    return par_einops.rearrange(x, "... h w -> ... (h w)")

  @par.jit
  def ell_mid(x):
    return par_einops.rearrange(x, "b ... c -> b c ...")

  @par.jit
  def ell_trail(x):
    return par_einops.rearrange(x, "c ... -> ... c")

  @par.jit
  def squeeze_unsqueeze(x):
    y = par_einops.rearrange(x, "b 1 h -> b h")
    return par_einops.rearrange(y, "b h -> b () h 1")

  @par.jit
  def fused_rearrange_add(x, y):
    return par_einops.rearrange(x, "b t (h d) -> b h t d", h=4) + y

  x = RNG.standard_normal((2, 5, 12))
  ref_split = x.reshape(2, 5, 4, 3).transpose(0, 2, 1, 3)
  np.testing.assert_allclose(par_einops.rearrange(x, "b t (h d) -> b h t d", h=4), ref_split)
  np.testing.assert_allclose(split_heads_static(x), ref_split)
  np.testing.assert_allclose(split_heads_dynamic(x, 4), ref_split)
  np.testing.assert_allclose(merge_heads(ref_split), x)
  np.testing.assert_allclose(par_einops.rearrange(ref_split, "b h t d -> b t (h d)"), x)

  # Multiple split groups inferring multiple unknown dimensions
  m = RNG.standard_normal((6, 12))
  ref_ms = m.reshape(2, 3, 3, 4).transpose(0, 2, 1, 3).reshape(6, 12)
  np.testing.assert_allclose(par_einops.rearrange(m, "(b1 b2) (h1 h2) -> (b1 h1) (b2 h2)", b1=2, h1=3), ref_ms)
  np.testing.assert_allclose(multi_split(m), ref_ms)

  # Ellipses (0D, 1D, 2D)
  for batch in ((), (3,), (2, 3)):
    t = RNG.standard_normal((*batch, 4, 5))
    np.testing.assert_allclose(ell_lead(t), par_einops.rearrange(t, "... h w -> ... (h w)"))
    np.testing.assert_allclose(ell_lead(t), t.reshape((*batch, 20)))

  t4 = RNG.standard_normal((2, 3, 4, 5))
  np.testing.assert_allclose(ell_mid(t4), par_einops.rearrange(t4, "b ... c -> b c ..."))
  np.testing.assert_allclose(ell_mid(t4), t4.transpose(0, 3, 1, 2))
  np.testing.assert_allclose(ell_trail(t4), par_einops.rearrange(t4, "c ... -> ... c"))
  np.testing.assert_allclose(ell_trail(t4), t4.transpose(1, 2, 3, 0))

  # Anonymous 1 and ()
  u = RNG.standard_normal((3, 1, 4))
  np.testing.assert_allclose(squeeze_unsqueeze(u), u.reshape(3, 1, 4, 1))
  np.testing.assert_allclose(
    par_einops.rearrange(par_einops.rearrange(u, "b 1 h -> b h"), "b h -> b () h 1"), u.reshape(3, 1, 4, 1)
  )

  # Zero-copy view fusion: fused_rearrange_add allocates only the single output array
  y = RNG.standard_normal((2, 4, 5, 3))
  np.testing.assert_allclose(fused_rearrange_add(x, y), ref_split + y)
  ir_str = fused_rearrange_add.specialize(x, y).ir
  assert len([ln for ln in ir_str.splitlines() if "alloc(" in ln]) == 1


def test_einops_repeat_eager_and_jit():
  @par.jit
  def rep_batch(x):
    return par_einops.repeat(x, "h w -> b h w", b=3)

  @par.jit
  def rep_batch_dynamic(x, b):
    return par_einops.repeat(x, "h w -> b h w", b=b)

  @par.jit
  def rep_upsample(x):
    return par_einops.repeat(x, "h w -> (h 2) (w 3)")

  @par.jit
  def rep_anon_tail(x):
    return par_einops.repeat(x, "h w -> h w 3")

  @par.jit
  def rep_ell(x):
    return par_einops.repeat(x, "... c -> ... c k", k=4)

  @par.jit
  def rep_fused(x, w):
    return np.sum(par_einops.repeat(x, "h w -> b h w", b=3) * w, axis=0)

  x = RNG.standard_normal((3, 4))
  ref_b = np.broadcast_to(x[None, :, :], (3, 3, 4))
  np.testing.assert_allclose(par_einops.repeat(x, "h w -> b h w", b=3), ref_b)
  np.testing.assert_allclose(rep_batch(x), ref_b)
  np.testing.assert_allclose(rep_batch_dynamic(x, 3), ref_b)

  ref_up = np.repeat(np.repeat(x, 2, axis=0), 3, axis=1)
  np.testing.assert_allclose(par_einops.repeat(x, "h w -> (h 2) (w 3)"), ref_up)
  np.testing.assert_allclose(rep_upsample(x), ref_up)

  ref_tail = np.broadcast_to(x[:, :, None], (3, 4, 3))
  np.testing.assert_allclose(par_einops.repeat(x, "h w -> h w 3"), ref_tail)
  np.testing.assert_allclose(rep_anon_tail(x), ref_tail)

  for batch in ((), (2,), (2, 3)):
    t = RNG.standard_normal((*batch, 5))
    np.testing.assert_allclose(rep_ell(t), par_einops.repeat(t, "... c -> ... c k", k=4))

  # Zero-copy broadcast fusion into a downstream reduction (no intermediate 3D array allocation)
  w = RNG.standard_normal((3, 3, 4))
  np.testing.assert_allclose(rep_fused(x, w), np.sum(ref_b * w, axis=0), rtol=1e-12, atol=1e-12)
  ir_str = rep_fused.specialize(x, w).ir
  data_allocs = [ln for ln in ir_str.splitlines() if "alloc(" in ln and "tile_acc" not in ln]
  assert len(data_allocs) == 1, f"expected single output allocation without broadcast materialization:\n{ir_str}"


def test_einops_reduce_eager_and_jit():
  def lse_combine(a, b):
    return np.logaddexp(a, b)

  def prob_or_combine(a, b):
    return a + b - a * b

  def sum_sq_axis(arr, axis):
    return np.sum(arr * arr, axis=axis)

  @par.jit
  def red_max_pool(x):
    return par_einops.reduce(x, "b c (h 2) (w 2) -> b c h w", "max")

  @par.jit
  def red_mean_keepdims(x):
    return par_einops.reduce(x, "b c h w -> b c 1 1", "mean")

  @par.jit
  def red_sum_drop_ell(x):
    return par_einops.reduce(x, "... c -> c", "sum")

  @par.jit
  def red_min_reorder(x):
    return par_einops.reduce(x, "b h w c -> c b", "min")

  @par.jit
  def red_prod_scalar(x):
    return par_einops.reduce(x, "h w ->", "prod")

  @par.jit
  def red_sum_to_unit(x):
    return par_einops.reduce(x, "h w -> 1 1", "sum")

  @par.jit
  def red_custom_lse(x):
    return par_einops.reduce(x, "b (h 2) w -> b h", lse_combine)

  @par.jit
  def red_custom_prob_or(x):
    return par_einops.reduce(x, "b c -> b", prob_or_combine)

  @par.jit
  def red_custom_axis_fn(x):
    return par_einops.reduce(x, "b h w -> b", sum_sq_axis)

  img = RNG.standard_normal((2, 3, 6, 8))
  ref_pool = img.reshape(2, 3, 3, 2, 4, 2).max(axis=(3, 5))
  np.testing.assert_allclose(par_einops.reduce(img, "b c (h 2) (w 2) -> b c h w", "max"), ref_pool)
  np.testing.assert_allclose(red_max_pool(img), ref_pool)

  ref_gap = img.mean(axis=(2, 3), keepdims=True)
  np.testing.assert_allclose(par_einops.reduce(img, "b c h w -> b c 1 1", "mean"), ref_gap)
  np.testing.assert_allclose(red_mean_keepdims(img), ref_gap, rtol=1e-12, atol=1e-12)

  for shape in ((5,), (3, 5), (2, 3, 5)):
    t = RNG.standard_normal(shape)
    np.testing.assert_allclose(red_sum_drop_ell(t), par_einops.reduce(t, "... c -> c", "sum"), rtol=1e-12, atol=1e-12)

  np.testing.assert_allclose(red_min_reorder(img), img.min(axis=(1, 2)).T)

  small = np.array([[1.5, 2.0], [0.5, 3.0]])
  np.testing.assert_allclose(red_prod_scalar(small), np.prod(small))
  np.testing.assert_allclose(red_sum_to_unit(small), np.sum(small).reshape(1, 1))

  # Custom user-defined binary combiners (general IndexReduce, no hardcoded operator allowlist!)
  z = RNG.standard_normal((2, 6, 4))
  ref_lse = par_einops.reduce(z, "b (h 2) w -> b h", lse_combine)
  np.testing.assert_allclose(red_custom_lse(z), ref_lse, rtol=1e-12, atol=1e-12)
  # Check exact mathematical log-sum-exp identity
  z_split = z.reshape(2, 3, 2, 4)
  expected_lse = np.log(np.sum(np.exp(z_split), axis=(2, 3)))
  np.testing.assert_allclose(red_custom_lse(z), expected_lse, rtol=1e-12, atol=1e-12)

  p = RNG.uniform(0.05, 0.4, size=(3, 5))
  ref_prob_or = par_einops.reduce(p, "b c -> b", prob_or_combine)
  np.testing.assert_allclose(red_custom_prob_or(p), ref_prob_or, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(red_custom_prob_or(p), 1.0 - np.prod(1.0 - p, axis=1), rtol=1e-12, atol=1e-12)

  # Custom axis-reduction callable
  np.testing.assert_allclose(red_custom_axis_fn(z), np.sum(z * z, axis=(1, 2)), rtol=1e-12, atol=1e-12)

  # Autodiff through rearrange + repeat + reduce
  def einops_loss(x):
    r = par_einops.rearrange(x, "b (h d) -> b h d", h=2)
    rep = par_einops.repeat(r, "b h d -> b h d k", k=2)
    out = par_einops.reduce(rep * rep, "b h d k -> b d", "mean")
    return np.sum(out)

  inp = RNG.standard_normal((3, 6))
  np.testing.assert_allclose(par.grad(einops_loss)(inp), _numerical_grad(einops_loss, (inp,), 0), rtol=1e-5, atol=1e-5)


def test_optional_einops_and_opt_einsum_hooks():
  """Verify lazy registration of third-party ``einops`` and ``opt_einsum`` modules
  when present in ``sys.modules``."""
  fake_einops = types.ModuleType("einops")
  fake_einops.rearrange = lambda x, pat, **kw: None  # type: ignore[attr-defined]
  fake_einops.repeat = lambda x, pat, **kw: None  # type: ignore[attr-defined]
  fake_einops.reduce = lambda x, pat, red, **kw: None  # type: ignore[attr-defined]

  fake_oe = types.ModuleType("opt_einsum")
  fake_oe.contract = lambda *args, **kw: None  # type: ignore[attr-defined]

  prev_einops = sys.modules.get("einops")
  prev_oe = sys.modules.get("opt_einsum")
  prev_einops_hooked = lib_core._einops_hooked
  prev_oe_hooked = lib_core._opt_einsum_hooked

  try:
    sys.modules["einops"] = fake_einops
    sys.modules["opt_einsum"] = fake_oe
    lib_core._einops_hooked = False
    lib_core._opt_einsum_hooked = False

    @par.jit
    def use_third_party_einops(x):
      y = fake_einops.rearrange(x, "b (h d) -> b h d", h=2)
      z = fake_einops.repeat(y, "b h d -> b h d 2")
      return fake_einops.reduce(z, "b h d k -> b d", "sum")

    @par.jit
    def use_opt_einsum_chain(a, b, c, v):
      return fake_oe.contract("ij,jk,kl,l->i", a, b, c, v, optimize="optimal")

    @par.jit
    def use_opt_einsum_ell_diag(a, b):
      return fake_oe.contract("...ii,...ij->...j", a, b, optimize="greedy")

    x = RNG.standard_normal((3, 6))
    got = use_third_party_einops(x)
    expected = par_einops.reduce(
      par_einops.repeat(par_einops.rearrange(x, "b (h d) -> b h d", h=2), "b h d -> b h d 2"),
      "b h d k -> b d",
      "sum",
    )
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)

    a = RNG.standard_normal((4, 5))
    b = RNG.standard_normal((5, 6))
    c = RNG.standard_normal((6, 3))
    v = RNG.standard_normal((3,))
    np.testing.assert_allclose(
      use_opt_einsum_chain(a, b, c, v), np.einsum("ij,jk,kl,l->i", a, b, c, v), rtol=1e-12, atol=1e-12
    )

    ea = RNG.standard_normal((2, 4, 4))
    eb = RNG.standard_normal((2, 4, 3))
    np.testing.assert_allclose(
      use_opt_einsum_ell_diag(ea, eb), np.einsum("...ii,...ij->...j", ea, eb), rtol=1e-12, atol=1e-12
    )
  finally:
    for fn in (fake_einops.rearrange, fake_einops.repeat, fake_einops.reduce, fake_oe.contract):
      lib_core.FUNCTIONS.pop(fn, None)
      lib_core.NAMES.pop(fn, None)
    if prev_einops is None:
      sys.modules.pop("einops", None)
    else:
      sys.modules["einops"] = prev_einops
    if prev_oe is None:
      sys.modules.pop("opt_einsum", None)
    else:
      sys.modules["opt_einsum"] = prev_oe
    lib_core._einops_hooked = prev_einops_hooked
    lib_core._opt_einsum_hooked = prev_oe_hooked


# ===========================================================================
# Part C — Issue #356: Eager einops.reduce scalar binary combiners
# ===========================================================================


def test_issue_356_einops_reduce_eager_scalar_combiners():
  """Eager ``einops.reduce`` must apply general Python binary combiners per
  retained output element (scalar-by-scalar), matching ``@par.jit`` semantics
  for branching, non-commutative, multi-axis, 0-D, empty/singleton, and
  multi-dtype reductions while preserving ufunc and string fast paths."""

  def max_branch(x, y):
    return x if x > y else y

  def custom_arith(x, y):
    return x + y + x * y

  def noncomm_sub(x, y):
    return x - y

  def row_max(a):
    return par_einops.reduce(a, "b k -> b", lambda x, y: x if x > y else y)

  def all_max(a):
    return par_einops.reduce(a, "b k ->", lambda x, y: x if x > y else y)

  def vec_max(a):
    return par_einops.reduce(a, "k ->", max_branch)

  def pool_max(a):
    return par_einops.reduce(a, "b (h k1) (w k2) -> b h w", max_branch, k1=2, k2=2)

  def spatial_max_4d(a):
    return par_einops.reduce(a, "b h w c -> b c", max_branch)

  def row_arith(a):
    return par_einops.reduce(a, "b k -> b", custom_arith)

  def row_noncomm(a):
    return par_einops.reduce(a, "b k -> b", noncomm_sub)

  def row_ufunc_add(a):
    return par_einops.reduce(a, "b k -> b", np.add)

  def row_ufunc_max(a):
    return par_einops.reduce(a, "b k -> b", np.maximum)

  jit_row_max = par.jit(row_max)
  jit_all_max = par.jit(all_max)
  jit_vec_max = par.jit(vec_max)
  jit_pool_max = par.jit(pool_max)
  jit_spatial_max_4d = par.jit(spatial_max_4d)
  jit_row_arith = par.jit(row_arith)
  jit_row_noncomm = par.jit(row_noncomm)
  jit_row_ufunc_add = par.jit(row_ufunc_add)
  jit_row_ufunc_max = par.jit(row_ufunc_max)

  # Exact reproducer from issue #356
  a_repro = np.arange(12.0).reshape(3, 4)
  eager_repro = row_max(a_repro)
  jit_repro = jit_row_max(a_repro)
  assert eager_repro.dtype == jit_repro.dtype == np.float64
  np.testing.assert_array_equal(eager_repro, jit_repro)
  np.testing.assert_array_equal(eager_repro, np.array([3.0, 7.0, 11.0]))

  # Parity across dtypes (float32, float64, int64, bool) and 1D/2D/3D/4D arrays
  for dt in (np.float32, np.float64, np.int64, np.bool_):
    v1 = np.array([0, 3, 1, 2], dtype=dt)
    ev1, jv1 = vec_max(v1), jit_vec_max(v1)
    assert np.asarray(ev1).dtype == np.asarray(jv1).dtype == np.dtype(dt)
    assert np.ndim(ev1) == 0 and np.ndim(jv1) == 0
    np.testing.assert_array_equal(ev1, jv1)

    m2 = np.arange(12).reshape(3, 4).astype(dt)
    em2, jm2 = row_max(m2), jit_row_max(m2)
    assert em2.dtype == jm2.dtype == np.dtype(dt)
    np.testing.assert_array_equal(em2, jm2)

    es2, js2 = all_max(m2), jit_all_max(m2)
    assert np.asarray(es2).dtype == np.asarray(js2).dtype == np.dtype(dt)
    assert np.ndim(es2) == 0 and np.ndim(js2) == 0
    np.testing.assert_array_equal(es2, js2)

    t3 = np.arange(2 * 4 * 6).reshape(2, 4, 6).astype(dt)
    et3, jt3 = pool_max(t3), jit_pool_max(t3)
    assert et3.dtype == jt3.dtype == np.dtype(dt)
    np.testing.assert_array_equal(et3, jt3)

    t4 = np.arange(2 * 3 * 2 * 4).reshape(2, 3, 2, 4).astype(dt)
    et4, jt4 = spatial_max_4d(t4), jit_spatial_max_4d(t4)
    assert et4.dtype == jt4.dtype == np.dtype(dt)
    np.testing.assert_array_equal(et4, jt4)

    # Custom arithmetic combiner (avoid bool overflow differences; test numeric + bool)
    ea2, ja2 = row_arith(m2), jit_row_arith(m2)
    assert ea2.dtype == ja2.dtype == np.dtype(dt)
    np.testing.assert_allclose(ea2, ja2, rtol=1e-6, atol=1e-6)

  # Non-commutative combiner (left-to-right fold order parity)
  for dt in (np.float32, np.float64, np.int64):
    m = np.arange(12).reshape(3, 4).astype(dt)
    enc, jnc = row_noncomm(m), jit_row_noncomm(m)
    assert enc.dtype == jnc.dtype == np.dtype(dt)
    np.testing.assert_array_equal(enc, jnc)

  # Stateful callable in eager mode
  calls = []

  def tracking_max(x, y):
    calls.append((float(x), float(y)))
    return x if x > y else y

  out_stateful = par_einops.reduce(a_repro, "b k -> b", tracking_max)
  np.testing.assert_array_equal(out_stateful, np.array([3.0, 7.0, 11.0]))
  assert len(calls) == 3 * 3  # 3 retained rows x (4 - 1) binary steps

  # Empty retained axis, singleton retained axis, singleton reduced axis, empty reduced axis
  empty_kept = np.zeros((0, 4), dtype=np.float32)
  ek_e, ek_j = row_max(empty_kept), jit_row_max(empty_kept)
  assert ek_e.shape == ek_j.shape == (0,)
  assert ek_e.dtype == ek_j.dtype == np.float32

  single_kept = np.array([[4.0, 2.0, 9.0, 1.0]], dtype=np.float32)
  sk_e, sk_j = row_max(single_kept), jit_row_max(single_kept)
  assert sk_e.shape == sk_j.shape == (1,)
  assert sk_e.dtype == sk_j.dtype == np.float32
  np.testing.assert_array_equal(sk_e, sk_j)

  single_red = np.array([[1.0], [5.0], [3.0]], dtype=np.float32)
  sr_e, sr_j = row_max(single_red), jit_row_max(single_red)
  assert sr_e.shape == sr_j.shape == (3,)
  assert sr_e.dtype == sr_j.dtype == np.float32
  np.testing.assert_array_equal(sr_e, sr_j)

  empty_red = np.zeros((3, 0), dtype=np.float32)
  with pytest.raises(ValueError, match="zero-size"):
    row_max(empty_red)
  with pytest.raises(ValueError, match="zero-size"):
    jit_row_max(empty_red)

  # Ufunc fast paths (np.add, np.maximum)
  f32 = np.arange(12, dtype=np.float32).reshape(3, 4)
  np.testing.assert_allclose(row_ufunc_add(f32), jit_row_ufunc_add(f32), rtol=1e-6)
  np.testing.assert_array_equal(row_ufunc_max(f32), jit_row_ufunc_max(f32))

  # Built-in string reductions
  b_arr = np.array([[True, False, True], [True, True, True], [False, False, False]])
  for op in ("sum", "mean", "max", "min", "prod"):
    fn_e = lambda x, _op=op: par_einops.reduce(x, "b k -> b", _op)  # noqa: E731
    assert np.allclose(fn_e(a_repro), getattr(np, op)(a_repro, axis=1))
  for op in ("any", "all"):
    np.testing.assert_array_equal(par_einops.reduce(b_arr, "b k -> b", op), getattr(np, op)(b_arr, axis=1))


# ===========================================================================
# Part D — Issue #357: Compiled np.einsum casting policy enforcement
# ===========================================================================


def test_issue_357_einsum_casting_policy():
  """Compiled ``np.einsum`` must validate ``casting`` and enforce NumPy's
  casting rules (defaulting to ``'safe'``) rather than silently narrowing."""

  @par.jit
  def trace_int8_default(a):
    return np.einsum("ii->", a, dtype=np.int8)

  @par.jit
  def trace_int8_safe(a):
    return np.einsum("ii->", a, dtype=np.int8, casting="safe")

  @par.jit
  def trace_int8_same_kind(a):
    return np.einsum("ii->", a, dtype=np.int8, casting="same_kind")

  @par.jit
  def trace_f32_same_kind(a):
    return np.einsum("ii->", a, dtype=np.float32, casting="same_kind")

  @par.jit
  def trace_f64_no(a):
    return np.einsum("ii->", a, dtype=np.float64, casting="no")

  @par.jit
  def trace_f32_no(a):
    return np.einsum("ii->", a, dtype=np.float32, casting="no")

  @par.jit
  def trace_f64_equiv(a):
    return np.einsum("ii->", a, dtype=np.float64, casting="equiv")

  @par.jit
  def trace_int8_unsafe(a):
    return np.einsum("ii->", a, dtype=np.int8, casting="unsafe")

  @par.jit
  def matmul_no_dtype_casting_no(a, b):
    return np.einsum("ij,jk->ik", a, b, casting="no")

  @par.jit
  def matmul_no_dtype_casting_safe(a, b):
    return np.einsum("ij,jk->ik", a, b, casting="safe")

  @par.jit
  def trace_bad_casting(a):
    return np.einsum("ii->", a, casting="bogus")

  a_f64 = np.eye(3, dtype=np.float64) * 100.5
  a_f32 = np.eye(3, dtype=np.float32) * 2.0

  # Omitted casting defaults to 'safe': float64 -> int8 must raise TypeError
  with pytest.raises(TypeError, match="Cannot cast array data.*float64.*int8.*safe"):
    trace_int8_default(a_f64)

  # Explicit casting='safe': float64 -> int8 must raise TypeError
  with pytest.raises(TypeError, match="Cannot cast array data.*float64.*int8.*safe"):
    trace_int8_safe(a_f64)

  # casting='same_kind': rejects float64 -> int8, permits float64 -> float32
  with pytest.raises(TypeError, match="Cannot cast array data.*float64.*int8.*same_kind"):
    trace_int8_same_kind(a_f64)

  res_f32 = trace_f32_same_kind(a_f64)
  ref_f32 = np.einsum("ii->", a_f64, dtype=np.float32, casting="same_kind")
  assert res_f32.dtype == ref_f32.dtype == np.float32
  np.testing.assert_allclose(res_f32, ref_f32)

  # casting='no' and 'equiv': reject float32 -> float64, permit float32 -> float32
  with pytest.raises(TypeError, match="Cannot cast array data.*float32.*float64.*no"):
    trace_f64_no(a_f32)
  with pytest.raises(TypeError, match="Cannot cast array data.*float32.*float64.*equiv"):
    trace_f64_equiv(a_f32)

  res_f32_no = trace_f32_no(a_f32)
  assert res_f32_no.dtype == np.float32
  np.testing.assert_allclose(res_f32_no, np.einsum("ii->", a_f32, dtype=np.float32, casting="no"))

  # dtype=None with mixed operand dtypes obeys casting='no' vs casting='safe'
  with pytest.raises(TypeError, match="Cannot cast array data.*float32.*float64.*no"):
    matmul_no_dtype_casting_no(a_f32, a_f64)
  res_mixed = matmul_no_dtype_casting_safe(a_f32, a_f64)
  ref_mixed = np.einsum("ij,jk->ik", a_f32, a_f64, casting="safe")
  assert res_mixed.dtype == ref_mixed.dtype == np.float64
  np.testing.assert_allclose(res_mixed, ref_mixed)

  # Explicit casting='unsafe': permits float64 -> int8 and matches NumPy's exact value
  res_unsafe = trace_int8_unsafe(a_f64)
  ref_unsafe = np.einsum("ii->", a_f64, dtype=np.int8, casting="unsafe")
  assert res_unsafe.dtype == ref_unsafe.dtype == np.int8
  assert res_unsafe == ref_unsafe == np.int8(44)

  # Invalid casting mode raises ValueError
  with pytest.raises(ValueError, match="casting must be one of"):
    trace_bad_casting(a_f64)


@par.jit
def _einsum_unary_diagonal(a):
  return np.einsum("ii->i", a)


@par.jit
def _einsum_unary_diagonal_disallowed_dtype(a):
  return np.einsum("ii->i", a, dtype=np.int8)


@par.jit
def _einsum_unary_transpose(a):
  return np.einsum("ji->ij", a)


@par.jit
def _einsum_unary_transpose_upcast(a):
  return np.einsum("ji->ij", a, dtype=np.float64)


@par.jit
def _einsum_unary_transpose_unsafe_cast(a):
  return np.einsum("ji->ij", a, dtype=np.int8, casting="unsafe")


@pytest.mark.parametrize(
  ("compiled_fn", "ref_fn"),
  [
    (_einsum_unary_diagonal, lambda a: np.einsum("ii->i", a)),
    (_einsum_unary_diagonal_disallowed_dtype, lambda a: np.einsum("ii->i", a, dtype=np.int8)),
    (_einsum_unary_transpose, lambda a: np.einsum("ji->ij", a)),
    (_einsum_unary_transpose_upcast, lambda a: np.einsum("ji->ij", a, dtype=np.float64)),
    (_einsum_unary_transpose_unsafe_cast, lambda a: np.einsum("ji->ij", a, dtype=np.int8, casting="unsafe")),
  ],
)
def test_issue_369_unary_einsum_diagonal_and_transpose_views(compiled_fn, ref_fn):
  """Regression test for #369: unary non-contracting einsum diagonal and transpose match
  the installed NumPy's dtype, writability, and view-vs-copy semantics (NumPy < 2.6 always
  returns a view in the operand dtype; NumPy >= 2.6 honors castable ``dtype`` as a copy)."""
  a = np.arange(9, dtype=np.float32).reshape(3, 3)
  a_ref = a.copy()
  ref = ref_fn(a_ref)
  with par.options(backend="c", verify=True):
    got = compiled_fn(a)
  np.testing.assert_array_equal(got, ref)
  assert got.dtype == ref.dtype
  assert got.flags.writeable == ref.flags.writeable is True
  ref_shares = np.shares_memory(ref, a_ref)
  assert np.shares_memory(got, a) == ref_shares
  got.flat[0] = 123
  assert a[0, 0] == (123.0 if ref_shares else 0.0)


def test_issue_374_unary_einsum_view_of_computed_array():
  """Regression test for #374: unary non-contracting einsum on a computed array must
  materialize the base in place so mutations through the returned view update the base
  (both in-function and after return), while explicit `.copy()` stays independent."""

  @par.jit
  def diag_mutate_computed(x):
    b = x + 1.0
    d = np.einsum("ii->i", b)
    d[1] = 17.0
    return b, d

  @par.jit
  def transpose_mutate_computed(x):
    b = x + 1.0
    t = np.einsum("ij->ji", b)
    t[0, 1] = 17.0
    return b, t

  @par.jit
  def diag_copy_stays_independent(x):
    b = x + 1.0
    d = np.einsum("ii->i", b)
    c = d.copy()
    c[1] = -99.0
    return b, c

  x = np.arange(9, dtype=np.float64).reshape(3, 3)

  ref_b = x + 1.0
  ref_d = np.einsum("ii->i", ref_b)
  ref_d[1] = 17.0
  with par.options(backend="c", verify=True):
    got_b, got_d = diag_mutate_computed(x)
  np.testing.assert_array_equal(got_b, ref_b)
  np.testing.assert_array_equal(got_d, ref_d)
  assert got_b[1, 1] == 17.0
  assert got_d.strides == ref_d.strides
  assert got_d.flags.writeable is True
  assert np.shares_memory(got_b, got_d)
  got_d[0] = 99.0
  assert got_b[0, 0] == 99.0

  ref_tb = x + 1.0
  ref_t = np.einsum("ij->ji", ref_tb)
  ref_t[0, 1] = 17.0
  with par.options(backend="c", verify=True):
    got_tb, got_t = transpose_mutate_computed(x)
  np.testing.assert_array_equal(got_tb, ref_tb)
  np.testing.assert_array_equal(got_t, ref_t)
  assert got_tb[1, 0] == 17.0
  assert got_t.strides == ref_t.strides
  assert np.shares_memory(got_tb, got_t)
  got_t[2, 0] = 88.0
  assert got_tb[0, 2] == 88.0

  with par.options(backend="c", verify=True):
    cb, cc = diag_copy_stays_independent(x)
  assert cb[1, 1] == 5.0
  assert cc[1] == -99.0
  assert not np.shares_memory(cb, cc)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64])
def test_issue_375_rank_zero_einsum_returns_independent_scalar(dtype):
  """Regression test for #375: rank-zero unary einsum (`"->"` and interleaved `[], []`)
  returns an independent NumPy scalar matching NumPy, never a writable 0-D alias."""

  @par.jit
  def einsum_str_0d(x):
    return np.einsum("->", x)

  @par.jit
  def einsum_interleaved_0d(x):
    return np.einsum(x, [], [])

  @par.jit
  def einsum_computed_0d(x):
    return np.einsum("->", x + dtype(1))

  x = np.array(3, dtype=dtype)
  ref_s = np.einsum("->", x)
  ref_i = np.einsum(x, [], [])
  ref_c = np.einsum("->", x + dtype(1))
  with par.options(backend="c", verify=True):
    got_s = einsum_str_0d(x)
    got_i = einsum_interleaved_0d(x)
    got_c = einsum_computed_0d(x)

  for got, ref in ((got_s, ref_s), (got_i, ref_i), (got_c, ref_c)):
    assert type(got) is type(ref)
    assert not isinstance(got, np.ndarray)
    assert got.dtype == ref.dtype == np.dtype(dtype)
    assert got == ref
    assert not np.shares_memory(x, got)


def test_issue_376_interleaved_einsum_integer_label_bounds():
  """Regression test for #376: interleaved einsum integer labels must be in `[0, 52)`,
  matching NumPy (51 and Ellipsis succeed; -1, 52, and larger labels raise)."""

  @par.jit
  def valid_label_51(a):
    return np.einsum(a, [51, 1], [1, 51])

  @par.jit
  def valid_ellipsis_51(a):
    return np.einsum(a, [Ellipsis, 51, 1], [Ellipsis, 1, 51])

  a = np.arange(6, dtype=np.float64).reshape(2, 3)
  with par.options(backend="c", verify=True):
    np.testing.assert_array_equal(valid_label_51(a), np.einsum(a, [51, 1], [1, 51]))
    np.testing.assert_array_equal(valid_ellipsis_51(a), np.einsum(a, [Ellipsis, 51, 1], [Ellipsis, 1, 51]))

  for bad_label in (-1, 52, 100):

    @par.jit
    def bad_einsum(arr, lbl=bad_label):
      return np.einsum(arr, [lbl, 1], [1, lbl])

    with pytest.raises((ValueError, par.StaticValueError)):
      bad_einsum(a)
