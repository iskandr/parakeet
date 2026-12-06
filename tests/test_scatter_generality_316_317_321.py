"""Regression tests for scatter combiner generality (#316, #317, #321):

- #316: Multi-field (tuple / NamedTuple / dataclass / @par.record) coupled scatter
  combiners, duplicate destinations, untouched bins, ``where`` masks, ordered
  non-associative execution, thread-privatized associative+commutative multicore
  merge, and general ``dsl.scatter`` / ``dsl.iscatter`` aliases.
- #317: Forward-mode (``par.jvp``) and reverse-mode (``par.grad``) AD through
  arbitrary user-defined scalar and coupled multi-field ``Fold`` scatter combiners
  (smooth polynomials, ``logaddexp``, non-associative, coupled argmax & smooth
  tuples, repeated indices, ``where`` masks, differentiable ``init``, and closure
  parameters).
- #321: General out-of-core streaming/chunking in ``memory_budget.py`` for
  user-defined ``Fold`` scatters analyzed via ``analyze_combiner_ir`` (both
  scalar and coupled multi-field), plus strict rejection of non-identity fresh
  seeds and non-associative fresh combiners.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pytest

import parakeet as par
from parakeet import dsl


class _ScorePos(NamedTuple):
  score: float
  pos: int


@dataclass
class _ScorePosDC:
  score: float
  pos: int


@par.record
@dataclass
class _ScorePosRec:
  score: float
  pos: int


def _fd_grad(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
  g = np.zeros_like(x, dtype=np.float64)
  for i in range(len(x)):
    xp = x.copy()
    xm = x.copy()
    xp[i] += eps
    xm[i] -= eps
    g[i] = (float(fn(xp)) - float(fn(xm))) / (2.0 * eps)
  return g


# ---------------------------------------------------------------------------
# Issue #316: Multi-field coupled scatter combiners & general DSL aliases
# ---------------------------------------------------------------------------


def test_multi_field_coupled_argmax_tuple_and_records():
  """Coupled (score, idx) winner-take-all scatter across tuple, NamedTuple,
  @dataclass, and @par.record, with duplicate destinations, tie-breaking,
  untouched bins, and where masks."""

  @par.jit
  def argmax_tuple(idx, scores):
    return par.scatter_reduce(
      5,
      idx,
      (scores, np.arange(len(scores))),
      init=(-np.inf, -1),
      op=lambda a, b: a if a[0] >= b[0] else b,
    )

  @par.jit
  def argmax_namedtuple_masked(idx, scores, mask):
    return par.scatter_reduce(
      5,
      idx,
      _ScorePos(scores, np.arange(len(scores))),
      init=_ScorePos(-np.inf, -1),
      op=lambda a, b: a if a.score >= b.score else b,
      where=mask,
    )

  @par.jit
  def argmax_dataclass(idx, scores):
    return par.scatter_reduce(
      5,
      idx,
      _ScorePosDC(scores, np.arange(len(scores))),
      init=(-np.inf, -1),
      op=lambda a, b: a if a.score >= b.score else b,
    )

  @par.jit
  def argmax_par_record(idx, scores):
    return par.scatter_reduce(
      5,
      idx,
      _ScorePosRec(scores, np.arange(len(scores))),
      init=_ScorePosRec(-np.inf, -1),
      op=lambda a, b: a if a.score >= b.score else b,
    )

  # Bins 0 and 4 are untouched; bin 1 has a tie at indices 2 and 3 (left-wins -> 2);
  # bin 3 has winner at index 1.
  idx = np.array([1, 3, 1, 1, 3, 2], dtype=np.int64)
  scores = np.array([2.0, 5.0, 5.0, 5.0, 1.0, -3.5], dtype=np.float64)
  mask = np.array([True, True, False, True, True, False])

  exp_s = np.array([-np.inf, 5.0, -3.5, 5.0, -np.inf])
  exp_i = np.array([-1, 2, 5, 1, -1], dtype=np.int64)

  got_s, got_i = argmax_tuple(idx, scores)
  np.testing.assert_array_equal(got_s, exp_s)
  np.testing.assert_array_equal(got_i, exp_i)

  # Confirm coupled multi-field scatter lowers as ONE IndexScatter
  rep = par.show_rewrite(argmax_tuple, idx, scores)
  assert rep.after_scatters == 1

  # Direct Python call outside @par.jit
  py_s, py_i = par.scatter_reduce(
    5,
    idx,
    (scores, np.arange(len(scores))),
    init=(-np.inf, -1),
    op=lambda a, b: a if a[0] >= b[0] else b,
  )
  np.testing.assert_array_equal(py_s, exp_s)
  np.testing.assert_array_equal(py_i, exp_i)

  # NamedTuple with mask (index 2 masked out -> index 3 wins bin 1; index 5 masked out -> bin 2 untouched)
  res_nt = argmax_namedtuple_masked(idx, scores, mask)
  assert isinstance(res_nt, _ScorePos)
  np.testing.assert_array_equal(res_nt.score, np.array([-np.inf, 5.0, -np.inf, 5.0, -np.inf]))
  np.testing.assert_array_equal(res_nt.pos, np.array([-1, 3, -1, 1, -1], dtype=np.int64))

  res_dc = argmax_dataclass(idx, scores)
  assert isinstance(res_dc, _ScorePosDC)
  np.testing.assert_array_equal(res_dc.score, exp_s)
  np.testing.assert_array_equal(res_dc.pos, exp_i)

  res_rec = argmax_par_record(idx, scores)
  assert isinstance(res_rec, _ScorePosRec)
  np.testing.assert_array_equal(res_rec.score, exp_s)
  np.testing.assert_array_equal(res_rec.pos, exp_i)


def test_multi_field_nested_tuple_ordered_nonassoc_and_multicore():
  """Covers nested multi-field tuples, ordered non-associative multi-field updates
  on multicore (must keep parallel=False / exact source order), associative+commutative
  multicore thread-privatized merge, and empty inputs."""

  @par.jit
  def nested_winner(idx, scores, ids, weights):
    return par.scatter_reduce(
      4,
      idx,
      (scores, (ids, weights)),
      init=(-np.inf, (-1, 0.0)),
      op=lambda a, b: a if a[0] >= b[0] else b,
    )

  idx_s = np.array([2, 0, 2, 0], dtype=np.int64)
  sc_s = np.array([1.0, 4.0, 3.0, 2.0], dtype=np.float32)
  id_s = np.array([10, 20, 30, 40], dtype=np.int64)
  w_s = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
  out_sc, (out_id, out_w) = nested_winner(idx_s, sc_s, id_s, w_s)
  np.testing.assert_array_equal(out_sc, np.array([4.0, -np.inf, 3.0, -np.inf], dtype=np.float32))
  np.testing.assert_array_equal(out_id, np.array([20, -1, 30, -1], dtype=np.int64))
  np.testing.assert_allclose(out_w, np.array([0.2, 0.0, 0.3, 0.0]), rtol=1e-12)

  # Empty input preserves init; zero bins returns empty arrays
  e_sc, (e_id, e_w) = nested_winner(
    np.array([], dtype=np.int64),
    np.array([], dtype=np.float32),
    np.array([], dtype=np.int64),
    np.array([], dtype=np.float64),
  )
  np.testing.assert_array_equal(e_sc, np.full(4, -np.inf, dtype=np.float32))
  np.testing.assert_array_equal(e_id, np.full(4, -1, dtype=np.int64))
  np.testing.assert_array_equal(e_w, np.zeros(4, dtype=np.float64))

  # Large N (> PRIVATIZE_MIN_WORK=4096) on multicore:
  # 1) Non-associative coupled combiner MUST stay ordered and match sequential Python reference!
  rng = np.random.default_rng(17)
  N, M = 6000, 8
  big_idx = rng.integers(0, M, size=N, dtype=np.int64)
  big_x = rng.uniform(-1.0, 1.0, size=N)
  big_y = rng.uniform(0.1, 0.5, size=N)

  @par.jit
  def nonassoc_coupled(idx_, x_, y_):
    return par.scatter_reduce(
      8,
      idx_,
      (x_, y_),
      init=(0.0, 1.0),
      op=lambda a, b: (0.5 * a[0] + b[0], a[1] - 0.1 * b[1]),
    )

  # 2) Associative + commutative coupled combiner parallelizes via thread-privatized merge!
  @par.jit
  def assoc_coupled(idx_, x_, y_):
    return par.scatter_reduce(
      8,
      idx_,
      (x_, y_),
      init=(0.0, 0.0),
      op=lambda a, b: (a[0] + b[0] - a[0] * b[0], a[1] + b[1]),
    )

  ref_na0 = np.zeros(M, dtype=np.float64)
  ref_na1 = np.ones(M, dtype=np.float64)
  ref_ac0 = np.zeros(M, dtype=np.float64)
  ref_ac1 = np.zeros(M, dtype=np.float64)
  for k in range(N):
    b = int(big_idx[k])
    ref_na0[b] = 0.5 * ref_na0[b] + big_x[k]
    ref_na1[b] = ref_na1[b] - 0.1 * big_y[k]
    ref_ac0[b] = ref_ac0[b] + big_y[k] - ref_ac0[b] * big_y[k]
    ref_ac1[b] = ref_ac1[b] + big_x[k]

  with par.options(backend="multicore"):
    na0, na1 = nonassoc_coupled(big_idx, big_x, big_y)
    ac0, ac1 = assoc_coupled(big_idx, big_y, big_x)

  np.testing.assert_allclose(na0, ref_na0, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(na1, ref_na1, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(ac0, ref_ac0, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(ac1, ref_ac1, rtol=1e-12, atol=1e-12)


def test_dsl_scatter_aliases_general_and_backward_compat():
  """``dsl.scatter``, ``dsl.iscatter``, ``par.scatter``, and ``par.iscatter``
  point to ``scatter_reduce`` while preserving all existing ``scatter_add`` forms."""
  assert dsl.scatter is par.scatter is par.scatter_reduce
  assert dsl.iscatter is par.iscatter is par.scatter_reduce
  assert dsl.scatter_reduce is par.scatter_reduce

  @par.jit
  def legacy_add(idx, vals):
    return dsl.scatter(4, idx, vals), dsl.iscatter(4, idx, vals)

  @par.jit
  def legacy_gen(idx, vals):
    return dsl.scatter(4, ((idx[i], vals[i]) for i in range(len(idx))))

  @par.jit
  def custom_via_dsl(idx, vals):
    return dsl.scatter(1, idx, vals, op=lambda a, b: a + b - a * b, init=0.0)

  @par.jit
  def tuple_via_iscatter(idx, scores):
    return dsl.iscatter(
      4,
      idx,
      (scores, np.arange(len(scores))),
      init=(-np.inf, -1),
      op=lambda a, b: a if a[0] >= b[0] else b,
    )

  idx = np.array([1, 3, 1, 0], dtype=np.int64)
  vals = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
  a1, a2 = legacy_add(idx, vals)
  np.testing.assert_allclose(a1, np.array([4.0, 4.0, 0.0, 2.0]))
  np.testing.assert_allclose(a2, np.array([4.0, 4.0, 0.0, 2.0]))
  np.testing.assert_allclose(legacy_gen(idx, vals), np.array([4.0, 4.0, 0.0, 2.0]))
  np.testing.assert_allclose(
    dsl.scatter(4, ((idx[i], vals[i]) for i in range(len(idx)))), np.array([4.0, 4.0, 0.0, 2.0])
  )
  np.testing.assert_allclose(
    custom_via_dsl(np.zeros(2, dtype=np.int64), np.array([0.1, 0.2])), np.array([0.28]), rtol=1e-12
  )
  ts, ti = tuple_via_iscatter(idx, vals)
  np.testing.assert_array_equal(ts, np.array([4.0, 3.0, -np.inf, 2.0]))
  np.testing.assert_array_equal(ti, np.array([3, 2, -1, 1], dtype=np.int64))


# ---------------------------------------------------------------------------
# Issue #317: Differentiate arbitrary user-defined Fold scatter updates
# ---------------------------------------------------------------------------


def test_custom_fold_scatter_ad_codex_reproducer():
  """Codex exact reproducer for #317: smooth polynomial combiner a + b - a*b
  in both reverse-mode (par.grad) and forward-mode (par.jvp)."""

  @par.jit
  def loss(v):
    return np.sum(par.scatter_reduce(1, np.zeros(len(v), dtype=np.int64), v, op=lambda a, b: a + b - a * b, init=0.0))

  v = np.array([0.002, 0.002], dtype=np.float64)
  dv = np.array([1.0, 2.0], dtype=np.float64)

  primal = loss(v)
  grad_v = par.grad(loss)(v)
  p_jvp, df = par.jvp(loss, (v,), (dv,))
  fd = _fd_grad(loss, v)

  np.testing.assert_allclose(primal, 0.003996, rtol=1e-12)
  np.testing.assert_allclose(p_jvp, 0.003996, rtol=1e-12)
  np.testing.assert_allclose(grad_v, np.array([0.998, 0.998]), rtol=1e-12)
  np.testing.assert_allclose(grad_v, fd, rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(df, float(np.dot(grad_v, dv)), rtol=1e-12)


def test_custom_fold_scatter_ad_masked_init_logaddexp_and_closure():
  """Covers repeated indices, where mask, untouched bins, differentiable init,
  nonlinear logaddexp, non-associative combiner, closure parameter, and empty input."""
  idx = np.array([1, 0, 1, 2, 1, 0], dtype=np.int64)
  mask = np.array([True, True, False, True, True, True])
  weights = np.array([1.5, -2.0, 0.7, 3.0], dtype=np.float64)
  v = np.array([0.1, 0.2, 0.9, 0.3, 0.4, 0.25], dtype=np.float64)
  dv = np.array([0.3, -0.5, 1.1, 0.2, -0.4, 0.8], dtype=np.float64)

  # 1. Repeated indices + where mask + untouched bin 3 + differentiable init
  @par.jit
  def loss_masked_init(v_, seed_):
    out = par.scatter_reduce(4, idx, v_, op=lambda a, b: a + b - a * b, where=mask, init=seed_)
    return np.sum(out * weights)

  seed = 0.05
  dseed = 0.7
  g_v, g_seed = par.grad(loss_masked_init, wrt=(0, 1))(v, seed)
  fd_v = _fd_grad(lambda x: loss_masked_init(x, seed), v)
  fd_s = (float(loss_masked_init(v, seed + 1e-6)) - float(loss_masked_init(v, seed - 1e-6))) / 2e-6
  _, df_mi = par.jvp(loss_masked_init, (v, seed), (dv, dseed))
  assert g_v[2] == 0.0  # masked out
  np.testing.assert_allclose(g_v, fd_v, rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(g_seed, fd_s, rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(df_mi, float(np.dot(g_v, dv) + g_seed * dseed), rtol=1e-10)

  # 2. logaddexp with untouched -inf bin (must produce exact per-bin softmax grads with no NaNs)
  @par.jit
  def loss_lse(v_):
    out = par.scatter_reduce(4, np.array([0, 2, 0, 2, 0, 2], dtype=np.int64), v_, op=np.logaddexp)
    return 1.5 * out[0] + 2.5 * out[2]

  g_lse = par.grad(loss_lse)(v)
  fd_lse = _fd_grad(loss_lse, v)
  _, df_lse = par.jvp(loss_lse, (v,), (dv,))
  np.testing.assert_allclose(g_lse, fd_lse, rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(df_lse, float(np.dot(g_lse, dv)), rtol=1e-10)

  # 3. Non-associative combiner (EMA-style 0.5 * a + b)
  @par.jit
  def loss_nonassoc(v_):
    out = par.scatter_reduce(3, idx, v_, op=lambda a, b: 0.5 * a + b, init=0.1)
    return np.sum(out * np.array([1.0, 2.0, -0.5]))

  g_na = par.grad(loss_nonassoc)(v)
  fd_na = _fd_grad(loss_nonassoc, v)
  _, df_na = par.jvp(loss_nonassoc, (v,), (dv,))
  np.testing.assert_allclose(g_na, fd_na, rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(df_na, float(np.dot(g_na, dv)), rtol=1e-10)

  # 4. Captured closure parameter inside combiner (alpha * a + b)
  @par.jit
  def loss_closure(v_, alpha_):
    out = par.scatter_reduce(3, idx, v_, op=lambda a, b: alpha_ * a + b, init=0.2)
    return np.sum(out * np.array([1.0, -1.5, 2.0]))

  alpha = 0.65
  dalpha = 0.4
  g_vc, g_ac = par.grad(loss_closure, wrt=(0, 1))(v, alpha)
  fd_vc = _fd_grad(lambda x: loss_closure(x, alpha), v)
  fd_ac = (float(loss_closure(v, alpha + 1e-6)) - float(loss_closure(v, alpha - 1e-6))) / 2e-6
  _, df_cl = par.jvp(loss_closure, (v, alpha), (dv, dalpha))
  np.testing.assert_allclose(g_vc, fd_vc, rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(g_ac, fd_ac, rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(df_cl, float(np.dot(g_vc, dv) + g_ac * dalpha), rtol=1e-10)

  # 5. Empty input passes gradient straight through to differentiable init
  @par.jit
  def loss_empty(seed_):
    e_idx = np.array([], dtype=np.int64)
    e_val = np.array([], dtype=np.float64)
    out = par.scatter_reduce(3, e_idx, e_val, op=lambda a, b: a + b - a * b, init=seed_)
    return np.sum(out * np.array([1.0, 2.0, 3.0]))

  np.testing.assert_allclose(par.grad(loss_empty)(0.25), 6.0, rtol=1e-12)
  _, df_emp = par.jvp(loss_empty, (0.25,), (0.5,))
  np.testing.assert_allclose(df_emp, 3.0, rtol=1e-12)


def test_custom_fold_scatter_ad_coupled_multi_field():
  """Forward and reverse AD through coupled multi-field tuple scatters:
  both piecewise winner-take-all (float64 + int64 carry) and smooth 2-field combiners."""
  idx = np.array([1, 0, 1, 2, 1, 0], dtype=np.int64)
  scores = np.array([1.0, 2.5, 4.0, 0.5, 3.0, 1.5], dtype=np.float64)
  y = np.array([0.4, -0.3, 0.7, 0.2, -0.6, 0.5], dtype=np.float64)
  dx = np.array([0.3, -0.5, 1.1, 0.2, -0.4, 0.8], dtype=np.float64)
  dy = np.array([-0.2, 0.6, -0.1, 0.4, 0.3, -0.7], dtype=np.float64)

  @par.jit
  def loss_argmax_tuple(sc_):
    best_s, _ = par.scatter_reduce(
      3,
      idx,
      (sc_, np.arange(len(sc_))),
      init=(-1e9, -1),
      op=lambda a, b: a if a[0] >= b[0] else b,
    )
    return np.sum(best_s * np.array([1.0, 2.0, 3.0]))

  g_sc = par.grad(loss_argmax_tuple)(scores)
  fd_sc = _fd_grad(loss_argmax_tuple, scores)
  _, df_sc = par.jvp(loss_argmax_tuple, (scores,), (dx,))
  np.testing.assert_allclose(g_sc, np.array([0.0, 1.0, 2.0, 3.0, 0.0, 0.0]), rtol=1e-12)
  np.testing.assert_allclose(g_sc, fd_sc, rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(df_sc, float(np.dot(g_sc, dx)), rtol=1e-12)

  @par.jit
  def loss_coupled_smooth(x_, y_):
    o0, o1 = par.scatter_reduce(
      3,
      idx,
      (x_, y_),
      init=(0.0, 0.0),
      op=lambda a, b: (a[0] + b[0], a[1] + a[0] * b[1] + b[1]),
    )
    return np.sum(o0 * 0.5 + o1 * 1.5)

  gx, gy = par.grad(loss_coupled_smooth, wrt=(0, 1))(scores, y)
  fd_x = _fd_grad(lambda z: loss_coupled_smooth(z, y), scores)
  fd_y = _fd_grad(lambda z: loss_coupled_smooth(scores, z), y)
  _, df_cs = par.jvp(loss_coupled_smooth, (scores, y), (dx, dy))
  np.testing.assert_allclose(gx, fd_x, rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(gy, fd_y, rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(df_cs, float(np.dot(gx, dx) + np.dot(gy, dy)), rtol=1e-10)


def test_custom_fold_scatter_ad_captured_array_reads():
  """Forward (JVP) and reverse (VJP) AD through custom scatter combiners that
  read captured outer arrays — constant-index, multi-element, dynamic-index,
  and coupled multi-field combiners."""

  # 1. Exact Codex reproducer: captured scale[0] read in scalar combiner
  @par.jit
  def f_codex(v, scale):
    bins = np.zeros(len(v), dtype=np.int64)
    return np.sum(par.scatter_reduce(1, bins, v, op=lambda a, b: a + b * scale[0], init=0.0))

  v = np.array([2.0, 3.0], dtype=np.float64)
  scale = np.array([4.0], dtype=np.float64)
  assert f_codex(v, scale) == pytest.approx(20.0, rel=1e-12)
  gv, gs = par.grad(f_codex, wrt=(0, 1))(v, scale)
  np.testing.assert_allclose(gv, np.array([4.0, 4.0]), rtol=1e-12)
  np.testing.assert_allclose(gs, np.array([5.0]), rtol=1e-12)
  p_jvp, t_jvp = par.jvp(f_codex, (v, scale), (np.zeros_like(v), np.ones_like(scale)))
  np.testing.assert_allclose(p_jvp, 20.0, rtol=1e-12)
  np.testing.assert_allclose(t_jvp, 5.0, rtol=1e-12)

  # 2. Multiple reads of the same captured array + repeated indices + where mask
  idx = np.array([0, 1, 0, 1, 0], dtype=np.int64)
  mask = np.array([True, True, False, True, True])
  x = np.array([1.2, -0.5, 9.9, 0.8, 2.1], dtype=np.float64)
  coeffs = np.array([0.6, 1.5], dtype=np.float64)
  dx = np.array([0.3, -0.4, 1.0, 0.2, -0.5], dtype=np.float64)
  dc = np.array([0.7, -0.2], dtype=np.float64)

  @par.jit
  def f_multi_read(x_, c_):
    out = par.scatter_reduce(2, idx, x_, op=lambda a, b: a * c_[0] + b * c_[1], where=mask, init=0.25)
    return 1.5 * out[0] - 2.0 * out[1]

  gx, gc = par.grad(f_multi_read, wrt=(0, 1))(x, coeffs)
  fd_x = _fd_grad(lambda z: f_multi_read(z, coeffs), x)
  fd_c = _fd_grad(lambda z: f_multi_read(x, z), coeffs)
  _, df_mr = par.jvp(f_multi_read, (x, coeffs), (dx, dc))
  assert gx[2] == 0.0
  np.testing.assert_allclose(gx, fd_x, rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(gc, fd_c, rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(df_mr, float(np.dot(gx, dx) + np.dot(gc, dc)), rtol=1e-10)

  # 3. Coupled multi-field combiner reading captured array + dynamic-indexed captured weights
  sel = np.array([2, 0, 1, 2, 0], dtype=np.int64)
  y = np.array([0.5, 1.0, -0.3, 0.7, 0.4], dtype=np.float64)
  dy = np.array([-0.1, 0.4, 0.2, -0.6, 0.3], dtype=np.float64)
  w = np.array([1.1, 2.2, 3.3], dtype=np.float64)
  dw = np.array([0.2, -0.3, 0.5], dtype=np.float64)

  @par.jit
  def f_coupled_captured(x_, y_, w_):
    o0, o1, _ = par.scatter_reduce(
      2,
      idx,
      (x_, y_, sel),
      init=(0.0, 0.0, 0),
      op=lambda a, b: (a[0] + b[0] * w_[b[2]], a[1] + a[0] * b[1] * w_[0], b[2]),
    )
    return np.sum(o0 * 0.8 + o1 * 1.3)

  gx2, gy2, gw2 = par.grad(f_coupled_captured, wrt=(0, 1, 2))(x, y, w)
  fd_x2 = _fd_grad(lambda z: f_coupled_captured(z, y, w), x)
  fd_y2 = _fd_grad(lambda z: f_coupled_captured(x, z, w), y)
  fd_w2 = _fd_grad(lambda z: f_coupled_captured(x, y, z), w)
  _, df_cc = par.jvp(f_coupled_captured, (x, y, w), (dx, dy, dw))
  np.testing.assert_allclose(gx2, fd_x2, rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(gy2, fd_y2, rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(gw2, fd_w2, rtol=1e-6, atol=1e-8)
  np.testing.assert_allclose(df_cc, float(np.dot(gx2, dx) + np.dot(gy2, dy) + np.dot(gw2, dw)), rtol=1e-10)


# ---------------------------------------------------------------------------
# Issue #321: General out-of-core chunking for user-defined Fold scatters
# ---------------------------------------------------------------------------


def test_memory_budget_custom_fold_scatter_codex_reproducer_and_multi_field():
  """Codex exact reproducer for #321: 4,003-element custom scatter with
  ``op=lambda a, b: a + b - a*b, init=0.0`` under ``vram_budget_bytes=8192``
  (uneven final chunk + duplicate indices across chunks), alongside built-in
  ``add``, ``logaddexp``, and coupled multi-field associative+commutative scatter."""

  @par.jit
  def sc_prob_or(idx, vals):
    return par.scatter_reduce(32, idx, vals, op=lambda a, b: a + b - a * b, init=0.0)

  @par.jit
  def sc_add(idx, vals):
    return par.scatter_reduce(32, idx, vals, op="add")

  @par.jit
  def sc_logaddexp(idx, vals):
    return par.scatter_reduce(32, idx, vals, op=np.logaddexp)

  @par.jit
  def sc_multi_assoc(idx, x, y):
    return par.scatter_reduce(
      32,
      idx,
      (x, y),
      op=lambda a, b: (a[0] + b[0] - a[0] * b[0], a[1] + b[1]),
      init=(0.0, 0.0),
    )

  n = 4003
  idx = np.arange(n, dtype=np.int64) % 32
  vals = np.full(n, 0.002, dtype=np.float64)
  rng = np.random.default_rng(99)
  lse_vals = rng.uniform(-2.0, 2.0, size=n).astype(np.float64)

  ref_prob = sc_prob_or(idx, vals)
  ref_add = sc_add(idx, vals)
  ref_lse = sc_logaddexp(idx, lse_vals)
  ref_m0, ref_m1 = sc_multi_assoc(idx, vals, lse_vals)

  counts = np.bincount(idx, minlength=32)
  analytical = 1.0 - (1.0 - 0.002) ** counts
  np.testing.assert_allclose(ref_prob, analytical, rtol=1e-12, atol=1e-12)

  with par.options(backend="c", vram_budget_bytes=8192):
    got_prob = sc_prob_or(idx, vals)
    got_add = sc_add(idx, vals)
    got_lse = sc_logaddexp(idx, lse_vals)
    got_m0, got_m1 = sc_multi_assoc(idx, vals, lse_vals)

  np.testing.assert_allclose(got_prob, ref_prob, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(got_prob, analytical, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(got_add, ref_add, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(got_lse, ref_lse, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(got_m0, ref_m0, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(got_m1, ref_m1, rtol=1e-12, atol=1e-12)


def test_memory_budget_custom_fold_scatter_strict_safety_checks():
  """Fresh custom scatters with a non-identity seed or unproven/non-associative
  combiner MUST be rejected under a tight memory budget (never silently merge
  with a duplicated seed or broken associativity)."""

  @par.jit
  def sc_non_identity_init(idx, vals):
    return par.scatter_reduce(32, idx, vals, op=lambda a, b: a + b - a * b, init=0.5)

  @par.jit
  def sc_non_assoc(idx, vals):
    return par.scatter_reduce(32, idx, vals, op=lambda a, b: 0.5 * a + b, init=0.0)

  n = 4003
  idx = np.arange(n, dtype=np.int64) % 32
  vals = np.full(n, 0.002, dtype=np.float64)

  with par.options(backend="c", vram_budget_bytes=8192):
    with pytest.raises(MemoryError):
      sc_non_identity_init(idx, vals)
    with pytest.raises(MemoryError):
      sc_non_assoc(idx, vals)
