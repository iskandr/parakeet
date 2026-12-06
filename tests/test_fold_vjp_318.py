"""Regression tests for #318 (general Fold+Carry VJP in maps & multi-axis domains) + A6/A7."""

from __future__ import annotations

import numpy as np

import parakeet as par
from parakeet.ndtypes import Float64, Int64
from parakeet.ssa import ir as ssa
from parakeet.ssa.autodiff import ssa_vjp
from parakeet.ssa.verify import verify_ssa
from parakeet.syntax import ir, ops


def _finite_diff(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
  grad = np.zeros_like(x, dtype=np.float64)
  it = np.nditer(x, flags=["multi_index"])
  while not it.finished:
    idx = it.multi_index
    xp = x.copy()
    xm = x.copy()
    xp[idx] += eps
    xm[idx] -= eps
    grad[idx] = (float(fn(xp)) - float(fn(xm))) / (2.0 * eps)
    it.iternext()
  return grad


def test_318_rowwise_custom_fold_vjp_and_jvp():
  @par.jit
  def f(x):
    return np.sum(
      par.fold(
        lambda v: (v, v),
        lambda a, b: (a[0] + b[0], a[1] + b[1] + a[1] * b[1]),
        x,
        axis=1,
        emit=lambda s: s[1],
      )
    )

  x = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float64)
  expected_g = np.array([[1.2, 1.1], [1.4, 1.3]], dtype=np.float64)
  np.testing.assert_allclose(float(f(x)), 1.14, rtol=1e-12)
  np.testing.assert_allclose(par.grad(f)(x), expected_g, rtol=1e-6, atol=1e-6)
  p, j = par.jvp(f, (x,), (np.ones_like(x),))
  np.testing.assert_allclose(p, 1.14, rtol=1e-12)
  np.testing.assert_allclose(j, 5.0, rtol=1e-6)


def test_318_order_sensitive_axis_fold_vjp_axis0_and_axis1():
  # Order-sensitive affine composition (a, b) o (c, d) = (c*a, c*b + d)
  @par.jit
  def fold_axis1(x):
    return np.sum(
      par.fold(
        lambda v: (1.0 + 0.1 * v, v * v),
        lambda a, b: (b[0] * a[0], b[0] * a[1] + b[1]),
        x,
        axis=1,
        emit=lambda s: s[1],
      )
    )

  @par.jit
  def fold_axis0(x):
    return np.sum(
      par.fold(
        lambda v: (1.0 + 0.1 * v, v * v),
        lambda a, b: (b[0] * a[0], b[0] * a[1] + b[1]),
        x,
        axis=0,
        emit=lambda s: s[1],
      )
    )

  x = np.array([[0.2, -0.3, 0.5], [0.4, 0.1, -0.2]], dtype=np.float64)
  for fn in (fold_axis1, fold_axis0):
    fd = _finite_diff(fn, x)
    got = par.grad(fn)(x)
    np.testing.assert_allclose(got, fd, rtol=1e-5, atol=1e-5)
    v = np.array([[1.0, -0.5, 0.25], [0.3, 0.7, -0.4]], dtype=np.float64)
    _, j = par.jvp(fn, (x,), (v,))
    np.testing.assert_allclose(j, float(np.sum(fd * v)), rtol=1e-5, atol=1e-5)


def test_318_seeded_rowwise_custom_fold_vjp():
  @par.jit
  def seeded(x, seed):
    return np.sum(
      par.fold(
        lambda v: (v, v * v),
        lambda a, b: (a[0] + b[0], a[1] + b[1] + 0.5 * a[0] * b[1]),
        x,
        (seed, 0.25 * seed),
        axis=1,
        emit=lambda s: s[1],
      )
    )

  x = np.array([[0.2, 0.4, -0.1], [0.5, -0.2, 0.3]], dtype=np.float64)
  seed = 1.5
  gx, gs = par.grad(seeded, argnum=(0, 1))(x, seed)
  np.testing.assert_allclose(gx, _finite_diff(lambda a: seeded(a, seed), x), rtol=1e-5, atol=1e-5)
  eps = 1e-6
  fd_s = (float(seeded(x, seed + eps)) - float(seeded(x, seed - eps))) / (2 * eps)
  np.testing.assert_allclose(float(gs), fd_s, rtol=1e-5, atol=1e-5)


def test_318_multiaxis_custom_fold_vjp():
  # Direct 2D multi-axis ssa.Reduce with custom Fold+Carry -> ssa_vjp + verify_ssa + execute
  m_v, n_v = ir.Var("M", Int64), ir.Var("N", Int64)
  x_t = ssa.Val("x", ssa.TensorType(Float64, (m_v, n_v)))
  i_v, j_v = ir.Var("i", Int64), ir.Var("j", Int64)
  a0, b0 = ir.Var("a0", Float64), ir.Var("b0", Float64)
  a1, b1 = ir.Var("a1", Float64), ir.Var("b1", Float64)
  xv = ssa.Val("xv", Float64)
  fold = ir.Fold(
    result=ir.Var("r0", Float64),
    value=xv,
    a=a0,
    b=b0,
    combine=[],
    combined=ops.prim("add", (a0, b0), Float64),
    init=None,
    op=None,
    carries=[
      ir.Carry(
        result=ir.Var("r1", Float64),
        value=xv,
        a=a1,
        b=b1,
        combined=ops.prim("add", (ops.prim("add", (a1, b1), Float64), ops.prim("mul", (a0, b1), Float64)), Float64),
        init=None,
      )
    ],
  )
  r0, r1 = ssa.Val("res0", Float64), ssa.Val("res1", Float64)
  red = ssa.Reduce(
    shape=(m_v, n_v),
    indices=(i_v, j_v),
    folds=(fold,),
    body=[ssa.Const(xv, ssa.TensorGet(x_t, (i_v, j_v)))],
    results=(r0, r1),
  )
  fn = ssa.Function("multiaxis_fold", [x_t, m_v, n_v], [red], [r1])
  verify_ssa(fn, "multiaxis_primal")
  vjp_fn = ssa_vjp(fn, wrt=(0,))
  verify_ssa(vjp_fn, "multiaxis_vjp")

  from tests.test_wave6c_ssa_autodiff import _compile_ssa

  x = np.array([[0.2, 0.3], [0.4, 0.5]], dtype=np.float64)
  run_primal = _compile_ssa(fn, "c")
  run_vjp = _compile_ssa(vjp_fn, "c")
  primal_out, got_gx = run_vjp(x, np.int64(2), np.int64(2), np.float64(1.0))
  # Verify exact numerical agreement with finite differences over all 2x2 elements!
  fd = _finite_diff(lambda a: float(run_primal(a, np.int64(2), np.int64(2))), x)
  np.testing.assert_allclose(got_gx, fd, rtol=1e-5, atol=1e-5)

  # Also test 3D tensor with 2D outer_shape=(2, 2) and inner custom fold over axis=2
  @par.jit
  def f_3d(arr):
    return np.sum(
      par.fold(
        lambda v: (v, v),
        lambda a, b: (a[0] + b[0], a[1] + b[1] + a[0] * b[1]),
        arr,
        axis=2,
        emit=lambda s: s[1],
      )
    )

  x3 = np.array([[[0.1, 0.2, 0.3], [0.4, -0.1, 0.2]], [[0.3, 0.5, -0.2], [0.2, 0.1, 0.4]]], dtype=np.float64)
  np.testing.assert_allclose(par.grad(f_3d)(x3), _finite_diff(f_3d, x3), rtol=1e-5, atol=1e-5)


def test_a6_if_in_fold_combine_jvp_and_vjp():
  @par.jit
  def branched_fold(x):
    def merge(a, b):
      if a[0] > b[0]:
        return (a[0] + 0.1 * b[0], a[1] + 0.5 * b[1])
      else:
        return (b[0] + 0.2 * a[0], b[1] + 0.3 * a[1])

    return par.fold(lambda v: (v, v * v), merge, x, emit=lambda s: s[0] + s[1])

  x = np.array([0.4, 0.9, 0.2, 1.3], dtype=np.float64)
  fd = _finite_diff(branched_fold, x)
  np.testing.assert_allclose(par.grad(branched_fold)(x), fd, rtol=1e-5, atol=1e-5)
  v = np.array([1.0, -0.5, 0.25, 0.75], dtype=np.float64)
  _, j = par.jvp(branched_fold, (x,), (v,))
  np.testing.assert_allclose(j, float(np.dot(fd, v)), rtol=1e-5, atol=1e-5)


def test_a7_unseeded_filtered_custom_fold_vjp():
  # Filtered unseeded reduction where index 0 is masked out (where = i >= 1):
  # First active element (i=1) MUST seed directly instead of combining against 0.0!
  # Combiner: (a0 * b0, a1 + b1) -> on [x1, x2] = [2.0, 3.0], product MUST be 6.0 (NOT 0.0*2.0*3.0 = 0.0!),
  # and grad w.r.t. x MUST be [0.0, 3.0, 2.0]!
  n_v = ir.Var("N", Int64)
  x_t = ssa.Val("x", ssa.TensorType(Float64, (n_v,)))
  i_v = ir.Var("i", Int64)
  a0, b0 = ir.Var("a0", Float64), ir.Var("b0", Float64)
  a1, b1 = ir.Var("a1", Float64), ir.Var("b1", Float64)
  xv = ssa.Val("xv", Float64)
  fold = ir.Fold(
    result=ir.Var("r0", Float64),
    value=xv,
    a=a0,
    b=b0,
    combine=[],
    combined=ops.prim("mul", (a0, b0), Float64),
    init=None,
    op=None,
    carries=[
      ir.Carry(
        result=ir.Var("r1", Float64),
        value=xv,
        a=a1,
        b=b1,
        combined=ops.prim("add", (a1, b1), Float64),
        init=None,
      )
    ],
  )
  r0, r1 = ssa.Val("res0", Float64), ssa.Val("res1", Float64)
  # Issue #337: inactive lanes (i < 1) must NEVER execute body checks, loads, or combiner ops
  # in either primal or VJP (forward grid, reverse sweep, or parallel pullback).
  red = ssa.Reduce(
    shape=(n_v,),
    indices=(i_v,),
    folds=(fold,),
    body=[
      ssa.Check(ops.cmp("ge", i_v, ops.ONE), ir.ErrorInfo("ValueError", "inactive lane executed")),
      ssa.Const(xv, ssa.TensorGet(x_t, (i_v,))),
    ],
    results=(r0, r1),
    where=ops.cmp("ge", i_v, ops.ONE),
  )
  fn = ssa.Function("filtered_unseeded", [x_t, n_v], [red], [r0])
  verify_ssa(fn, "filtered_primal")
  vjp_fn = ssa_vjp(fn, wrt=(0,))
  verify_ssa(vjp_fn, "filtered_vjp")

  # Lower and execute the VJP function to verify numerical exactness [0.0, 3.0, 2.0]!
  from tests.test_wave6c_ssa_autodiff import _compile_ssa

  x = np.array([10.0, 2.0, 3.0], dtype=np.float64)
  primal_out, got_gx = _compile_ssa(vjp_fn, "c")(x, np.int64(3), np.float64(1.0))
  np.testing.assert_allclose(float(primal_out), 6.0, rtol=1e-6)
  np.testing.assert_allclose(got_gx, [0.0, 3.0, 2.0], rtol=1e-6, atol=1e-6)
