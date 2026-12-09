"""Regression tests for #396, #397, #398, #399, #400, and #419."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.transforms.algebraic_properties import analyze_combiner_ir


# ---------------------------------------------------------------------------
# #396: Float32 underflow in exp(t) -> log(exp(t)) == -inf must reject
#       false associativity / commutativity proofs.
# ---------------------------------------------------------------------------


def _underflow_combine(a, b):
  t = np.minimum(np.float32(0), np.abs(a - np.float32(1234)) - np.float32(110))
  if np.isinf(np.log(np.exp(t))):
    return np.float32(2) * b
  return np.maximum(a, b)


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_396_float32_exp_underflow_scan_and_reduce(backend):
  @par.jit(backend=backend)
  def prefixes(x):
    return par.scan(_underflow_combine, x)

  @par.jit(backend=backend)
  def reduced(x):
    return par.reduce(_underflow_combine, x)

  # Confirm IR analyzer rejects associativity on this combiner directly.
  from parakeet.syntax import ir
  from parakeet.transforms import algebraic_properties as ap

  f = ap.Float32
  a, b = ir.Var("a", f), ir.Var("b", f)
  c = lambda v: ir.Const(float(v), f)  # noqa: E731
  t_expr = ir.Prim(
    "min", (c(0.0), ir.Prim("sub", (ir.Prim("abs", (ir.Prim("sub", (a, c(1234.0)), f),), f), c(110.0)), f)), f
  )
  cond = ir.Prim("isinf", (ir.Prim("log", (ir.Prim("exp", (t_expr,), f),), f),), ap.Bool)
  out = ir.Prim("select", (cond, ir.Prim("mul", (c(2.0), b), f), ir.Prim("max", (a, b), f)), f)
  (law,) = analyze_combiner_ir([], [a], [b], [out], use_cache=False)
  assert not law.associative, "float32 exp(-110) underflow branch is reachable; combiner is NOT associative"

  # 4,096-element scan check: every prefix must match sequential left fold.
  x = np.full(4096, 3, dtype=np.float32)
  x[2047:2049] = [1234, 2]
  expected = x.copy()
  with np.errstate(divide="ignore", under="ignore"):
    for i in range(1, x.size):
      expected[i] = _underflow_combine(expected[i - 1], x[i])
  got = prefixes(x)
  np.testing.assert_array_equal(got, expected)

  # 65,536-element reduction check (exercises parallel chunking on multicore).
  x_big = np.full(65536, 3, dtype=np.float32)
  x_big[32767:32769] = [1234, 2]
  got_red = float(reduced(x_big))
  assert got_red == 4.0


# ---------------------------------------------------------------------------
# #397: np.median NaN propagation, integer overflow avoidance, and matrices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_397_median_nan_int_overflow_and_matrix(backend):
  @par.jit(backend=backend)
  def compiled_median(x):
    return np.median(x)

  # 1. NaN propagation
  x_nan = np.array([1.0, 2.0, np.nan], dtype=np.float64)
  assert np.isnan(compiled_median(x_nan))
  x_nan32 = np.array([np.nan, 1.0, 2.0, 3.0], dtype=np.float32)
  assert np.isnan(compiled_median(x_nan32))

  # 2. Integer pair average without int16 overflow
  x_i16 = np.array([32000, 32000], dtype=np.int16)
  assert compiled_median(x_i16) == pytest.approx(float(np.median(x_i16)))

  # 3. 2D matrix flattened reduction
  x_mat = np.array([[1.0, 5.0, 3.0], [4.0, 2.0, 0.0]], dtype=np.float64)
  assert compiled_median(x_mat) == pytest.approx(float(np.median(x_mat)))


# ---------------------------------------------------------------------------
# #398 & #419: np.var / np.std and torch.Tensor.var with ddof >= n
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_398_var_std_excess_ddof_and_scalar(backend):
  @par.jit(backend=backend)
  def compiled_var(x):
    return np.var(x, ddof=3)

  @par.jit(backend=backend)
  def compiled_std(x):
    return np.std(x, ddof=3)

  @par.jit(backend=backend)
  def compiled_var0(x):
    return np.var(x, ddof=0)

  x_vec = np.array([1.0, 3.0], dtype=np.float64)
  assert np.isposinf(compiled_var(x_vec))
  assert np.isposinf(compiled_std(x_vec))

  x_const = np.array([2.0, 2.0], dtype=np.float64)
  assert np.isnan(compiled_var(x_const))

  x_scalar = np.array(1.0, dtype=np.float64)
  assert np.isnan(compiled_var(x_scalar))
  assert np.isnan(compiled_std(x_scalar))
  assert compiled_var0(x_scalar) == 0.0


def test_issue_419_torch_tensor_var_excess_correction():
  torch = pytest.importorskip("torch")

  def torch_var(x):
    return x.var(correction=3)

  x = torch.tensor([1.0, 3.0])
  got = par.jit(torch_var, backend="c")(x)
  assert np.isposinf(float(got.item()))


# ---------------------------------------------------------------------------
# #399: np.argmax / np.argmin with keepdims=True and axis=None
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_399_argmax_argmin_keepdims_axis_none(backend):
  @par.jit(backend=backend)
  def extrema(x):
    return np.argmax(x, keepdims=True), np.argmin(x, keepdims=True)

  x = np.array([[1.0, 3.0], [7.0, 2.0]], dtype=np.float64)
  hi, lo = extrema(x)
  exp_hi = np.argmax(x, keepdims=True)
  exp_lo = np.argmin(x, keepdims=True)
  assert hi.shape == exp_hi.shape == (1, 1)
  assert lo.shape == exp_lo.shape == (1, 1)
  np.testing.assert_array_equal(hi, exp_hi)
  np.testing.assert_array_equal(lo, exp_lo)


# ---------------------------------------------------------------------------
# #400: np.diff rejects negative order n with ValueError
# ---------------------------------------------------------------------------


def test_issue_400_diff_negative_order_raises_value_error():
  @par.jit(backend="c")
  def bad_diff(x):
    return np.diff(x, n=-1)

  @par.jit(backend="c")
  def zero_diff(x):
    return np.diff(x, n=0)

  x = np.arange(3)
  with pytest.raises(ValueError):
    bad_diff(x)
  np.testing.assert_array_equal(zero_diff(x), np.diff(x, n=0))
