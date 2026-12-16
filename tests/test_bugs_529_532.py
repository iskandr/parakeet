"""Regression tests for P0 silent miscompilations (#529-#532).

Covers:
  - #529: Fusion lets a later mutation of a computed array change an earlier
    elementwise result.
  - #530: Writes through a slice/view of a computed array disappear from the
    base array under fusion (and returned base/view pairs must share memory).
  - #531: Complex in-place multiplication / assignment reads the newly written
    real part when computing the imaginary part.
  - #532: Fused integer-array indexing skips bounds checks for elements the
    consumer does not read.
"""

from __future__ import annotations

import numpy as np
import pytest

import parakeet


def _count_par_maps(fn, *args) -> int:
  spec = fn.specialize(*args)
  return spec.ir.count("parallel[map]")


# ===================================================================== #529


def test_issue_529_mutation_after_delayed_use():
  def fn(x):
    y = x * 2
    saved = y + 1
    y[0] = 100
    return saved

  x = np.array([1.0, 2.0, 3.0, 4.0])
  expected = fn(x.copy())
  for fusion in (True, False):
    got = parakeet.jit(fusion=fusion)(fn)(x.copy())
    np.testing.assert_array_equal(got, expected)


def test_issue_529_multihop_delayed_chain():
  def fn(x):
    z = x * 2
    y = z + 1
    saved = y * 3
    z[0] = 100
    return saved

  x = np.array([1.0, 2.0, 3.0, 4.0])
  expected = fn(x.copy())
  got = parakeet.jit(fn)(x.copy())
  np.testing.assert_array_equal(got, expected)


def test_issue_529_augassign_after_delayed_use():
  def fn(x):
    y = x * 2
    saved = y + 1
    y += 10
    return saved, y

  x = np.array([1.0, 2.0, 3.0, 4.0])
  exp_saved, exp_y = fn(x.copy())
  got_saved, got_y = parakeet.jit(fn)(x.copy())
  np.testing.assert_array_equal(got_saved, exp_saved)
  np.testing.assert_array_equal(got_y, exp_y)


def test_issue_529_augassign_delayed_cross_index_alias():
  def fn(x):
    y = x * 2
    y += y[::-1]
    return y

  x = np.array([1.0, 2.0, 3.0, 4.0])
  expected = fn(x.copy())
  got = parakeet.jit(fn)(x.copy())
  np.testing.assert_array_equal(got, expected)


def test_issue_529_param_mutated_before_downstream_ssa_use():
  def fn(x):
    a = x * 2.0
    x[:] = 0.0
    return a + 1.0

  x = np.array([1.0, 2.0, 3.0, 4.0])
  expected = fn(x.copy())
  got = parakeet.jit(fn)(x.copy())
  np.testing.assert_array_equal(got, expected)


def test_issue_529_readonly_chain_remains_fused():
  @parakeet.jit
  def fn(x):
    y = x * 2
    return y + 1

  x = np.array([1.0, 2.0, 3.0, 4.0])
  assert _count_par_maps(fn, x) == 1
  np.testing.assert_array_equal(fn(x), x * 2 + 1)


# ===================================================================== #530


def test_issue_530_write_through_slice_view_of_computed_array():
  def fn(x):
    base = x * 2
    view = base[1:]
    view[0] = 0
    return base

  x = np.array([1.0, 2.0, 3.0, 4.0])
  expected = fn(x.copy())
  for fusion in (True, False):
    got = parakeet.jit(fusion=fusion)(fn)(x.copy())
    np.testing.assert_array_equal(got, expected)


def test_issue_530_chained_views_and_transpose_and_reshape():
  def fn_chain(x):
    base = x * 2
    v1 = base[1:]
    v2 = v1[1:]
    v2[0] = 99
    return base

  def fn_transpose(x):
    base = x * 2
    vt = base.T
    vt[0, 1] = -5
    return base

  def fn_reshape_view(x):
    base = x * 2
    vr = base.reshape((6,))
    vr[2] = -7
    return base

  def fn_reshape_copy(x):
    base = x * 2
    vc = base.T.reshape((6,))
    vc[0] = 99
    return base

  def fn_mutate_base_observe_view(x):
    base = x * 2
    view = base[1:]
    base[1] = 99
    return view

  x1 = np.array([1.0, 2.0, 3.0, 4.0])
  x2 = np.arange(6, dtype=np.float64).reshape(2, 3)

  np.testing.assert_array_equal(parakeet.jit(fn_chain)(x1.copy()), fn_chain(x1.copy()))
  np.testing.assert_array_equal(parakeet.jit(fn_transpose)(x2.copy()), fn_transpose(x2.copy()))
  np.testing.assert_array_equal(parakeet.jit(fn_reshape_view)(x2.copy()), fn_reshape_view(x2.copy()))
  np.testing.assert_array_equal(parakeet.jit(fn_reshape_copy)(x2.copy()), fn_reshape_copy(x2.copy()))
  np.testing.assert_array_equal(
    parakeet.jit(fn_mutate_base_observe_view)(x1.copy()), fn_mutate_base_observe_view(x1.copy())
  )


def test_issue_530_returned_base_and_view_share_memory():
  @parakeet.jit
  def fn(x):
    base = x * 2
    view = base[1:]
    return base, view

  x = np.array([1.0, 2.0, 3.0, 4.0])
  base, view = fn(x)
  assert np.shares_memory(base, view)
  view[0] = -123.0
  assert base[1] == -123.0


def test_issue_530_readonly_view_remains_fused():
  @parakeet.jit
  def fn(x):
    base = x * 2
    return base[1:] + 1

  x = np.array([1.0, 2.0, 3.0, 4.0])
  assert _count_par_maps(fn, x) == 1
  np.testing.assert_array_equal(fn(x), (x * 2)[1:] + 1)


# ===================================================================== #531


def test_issue_531_complex_inplace_mul_imag():
  def fn(a, b):
    z = a + 1j * b
    z *= 1j
    return z

  a = np.array([1.0, 2.0])
  b = np.array([3.0, 4.0])
  expected = fn(a, b)
  for fusion in (True, False):
    got = parakeet.jit(fusion=fusion)(fn)(a, b)
    np.testing.assert_allclose(got, expected)


def test_issue_531_complex_inplace_variants():
  def fn_square(a, b):
    z = a + 1j * b
    z *= z
    return z

  def fn_slice_assign(a, b):
    z = a + 1j * b
    z[:] = z * 1j
    return z

  def fn_subslice_mul(a, b):
    z = a + 1j * b
    z[1:] *= 1j
    return z

  def fn_scalar_mul(a, b):
    z = a + 1j * b
    z[1] *= 1j
    return z

  def fn_fancy_mul(a, b, idx):
    z = a + 1j * b
    z[idx] *= 1j
    return z

  def fn_reverse_alias(a, b):
    z = a + 1j * b
    z *= z[::-1]
    return z

  def fn_overlap_slice(a, b):
    z = a + 1j * b
    z[1:] = z[:-1] * 1j
    return z

  def fn_param_inplace(z):
    z *= 1j
    return z

  a = np.array([1.0, 2.0, 3.0, 4.0])
  b = np.array([5.0, 6.0, 7.0, 8.0])
  idx = np.array([0, 2], dtype=np.int64)

  np.testing.assert_allclose(parakeet.jit(fn_square)(a, b), fn_square(a, b))
  np.testing.assert_allclose(parakeet.jit(fn_slice_assign)(a, b), fn_slice_assign(a, b))
  np.testing.assert_allclose(parakeet.jit(fn_subslice_mul)(a, b), fn_subslice_mul(a, b))
  np.testing.assert_allclose(parakeet.jit(fn_scalar_mul)(a, b), fn_scalar_mul(a, b))
  np.testing.assert_allclose(parakeet.jit(fn_fancy_mul)(a, b, idx), fn_fancy_mul(a, b, idx))
  np.testing.assert_allclose(parakeet.jit(fn_reverse_alias)(a, b), fn_reverse_alias(a, b))
  np.testing.assert_allclose(parakeet.jit(fn_overlap_slice)(a, b), fn_overlap_slice(a, b))

  z_in = (a + 1j * b).copy()
  np.testing.assert_allclose(parakeet.jit(fn_param_inplace)(z_in.copy()), fn_param_inplace(z_in.copy()))


def test_issue_531_complex_inplace_single_fused_loop():
  @parakeet.jit
  def fn(a, b):
    z = a + 1j * b
    z *= 1j
    return z

  a = np.array([1.0, 2.0, 3.0, 4.0])
  b = np.array([5.0, 6.0, 7.0, 8.0])
  # Fused into a single parallel[map] computing both real & imag parts.
  assert _count_par_maps(fn, a, b) == 1


# ===================================================================== #532


def test_issue_532_fused_gather_bounds_check_partial_reads():
  @parakeet.jit
  def fn_scalar(x, indices):
    selected = x[indices]
    return selected[0]

  @parakeet.jit
  def fn_slice(x, indices):
    selected = x[indices]
    return selected[:1]

  @parakeet.jit
  def fn_unused(x, indices):
    selected = x[indices]
    return selected.shape[0]

  @parakeet.jit
  def fn_empty_slice(x, indices):
    selected = x[indices]
    return selected[0:0]

  @parakeet.jit
  def fn_mutated_indices(x, indices):
    selected = x[indices]
    indices[1] = 0
    return selected[0]

  x = np.array([10.0, 20.0, 30.0, 40.0])
  bad = np.array([1, 10], dtype=np.int64)
  good = np.array([1, -1], dtype=np.int64)

  for fn in (fn_scalar, fn_slice, fn_unused, fn_empty_slice, fn_mutated_indices):
    with pytest.raises(IndexError):
      fn(x, bad.copy())

  assert fn_scalar(x, good.copy()) == 20.0
  np.testing.assert_array_equal(fn_slice(x, good.copy()), np.array([20.0]))
  assert fn_unused(x, good.copy()) == 2
  assert fn_empty_slice(x, good.copy()).shape == (0,)
  assert fn_mutated_indices(x, good.copy()) == 20.0


def test_issue_532_early_return_and_zero_sized_dims():
  @parakeet.jit
  def fn_early_return(x, indices, flag):
    selected = x[indices]
    if flag:
      return 0.0
    return np.sum(selected)

  @parakeet.jit
  def fn_zero_trailing(x, indices):
    return x[indices]

  x = np.array([10.0, 20.0, 30.0, 40.0])
  bad = np.array([1, 10], dtype=np.int64)
  good = np.array([1, 2], dtype=np.int64)

  with pytest.raises(IndexError):
    fn_early_return(x, bad, True)
  with pytest.raises(IndexError):
    fn_early_return(x, bad, False)
  assert fn_early_return(x, good, True) == 0.0
  assert fn_early_return(x, good, False) == 50.0

  x_zero = np.zeros((4, 0), dtype=np.float64)
  with pytest.raises(IndexError):
    fn_zero_trailing(x_zero, bad)

  empty_idx = np.array([], dtype=np.int64)
  assert fn_zero_trailing(x, empty_idx).shape == (0,)


def test_issue_532_bounds_check_false_skips_check():
  @parakeet.jit(bounds_check=False)
  def fn(x, indices):
    selected = x[indices]
    return selected[0]

  x = np.array([10.0, 20.0, 30.0, 40.0])
  bad = np.array([1, 10], dtype=np.int64)
  assert fn(x, bad) == 20.0


def test_issue_532_full_domain_gather_stays_fused():
  @parakeet.jit
  def fn_1d(x, indices):
    return x[indices] + 1.0

  @parakeet.jit
  def fn_embed(wte, tokens):
    return wte[tokens] + 1.0

  x = np.array([10.0, 20.0, 30.0, 40.0])
  idx = np.array([1, 2, 0], dtype=np.int64)
  # Full-domain 1-D gather+add emits 1 fused parallel[map] and 0 fallback check loops.
  assert _count_par_maps(fn_1d, x, idx) == 1
  np.testing.assert_array_equal(fn_1d(x, idx), x[idx] + 1.0)

  wte = np.arange(20, dtype=np.float64).reshape(5, 4)
  tokens = np.array([[0, 2], [4, 1]], dtype=np.int64)
  np.testing.assert_array_equal(fn_embed(wte, tokens), wte[tokens] + 1.0)
