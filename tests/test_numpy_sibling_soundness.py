"""Regression tests for NumPy array constructor, view, order, var/std dtype, and sort-arg soundness."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.errors import StaticValueError, UnsupportedError


@pytest.mark.parametrize("backend", ["c", "multicore"])
@pytest.mark.parametrize("fusion", [True, False])
class TestArrayCopyNdminOrder:
  def test_np_array_defaults_to_copy_no_input_mutation(self, backend, fusion):
    @par.jit(backend=backend, fusion=fusion)
    def fn(x):
      y = np.array(x)
      y[0] = 99.0
      return y

    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    y = fn(x)
    np.testing.assert_array_equal(x, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(y, [99.0, 2.0, 3.0])

  def test_np_array_complex_defaults_to_copy(self, backend, fusion):
    @par.jit(backend=backend, fusion=fusion)
    def fn(z):
      y = np.array(z)
      y[0] = 99.0 + 5.0j
      return y

    z = np.array([1.0 + 2.0j, 3.0 + 4.0j], dtype=np.complex128)
    y = fn(z)
    np.testing.assert_array_equal(z, [1.0 + 2.0j, 3.0 + 4.0j])
    np.testing.assert_array_equal(y, [99.0 + 5.0j, 3.0 + 4.0j])

  def test_np_array_copy_false_aliases_same_dtype(self, backend, fusion):
    @par.jit(backend=backend, fusion=fusion)
    def fn(x):
      y = np.array(x, copy=False)
      y[0] = 42.0
      return x[0]

    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    out = fn(x)
    assert out == 42.0
    assert x[0] == 42.0

  def test_np_array_copy_false_rejects_required_copy(self, backend, fusion):
    @par.jit(backend=backend, fusion=fusion)
    def cast_copy_false(x):
      return np.array(x, dtype=np.float32, copy=False)

    @par.jit(backend=backend, fusion=fusion)
    def tuple_copy_false():
      return np.array((1, 2, 3), copy=False)

    with pytest.raises((StaticValueError, ValueError)):
      cast_copy_false(np.array([1.0, 2.0], dtype=np.float64))
    with pytest.raises((StaticValueError, ValueError)):
      tuple_copy_false()

  def test_np_asarray_does_not_copy_matching_array(self, backend, fusion):
    @par.jit(backend=backend, fusion=fusion)
    def fn(x):
      y = np.asarray(x)
      y[0] = 77.0
      return x[0]

    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    out = fn(x)
    assert out == 77.0
    assert x[0] == 77.0

  def test_np_array_ndmin(self, backend, fusion):
    @par.jit(backend=backend, fusion=fusion)
    def fn(x):
      a = np.array(x, ndmin=3)
      b = np.array([1.0, 2.0], ndmin=2)
      c = np.array(5.0, ndmin=2)
      d = np.array(x, ndmin=-1)
      return a, b, c, d

    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    a, b, c, d = fn(x)
    assert a.shape == (1, 1, 3)
    assert b.shape == (1, 2)
    assert c.shape == (1, 1)
    assert d.shape == (3,)
    np.testing.assert_array_equal(a, np.array(x, ndmin=3))
    np.testing.assert_array_equal(b, np.array([1.0, 2.0], ndmin=2))
    np.testing.assert_array_equal(c, np.array(5.0, ndmin=2))
    np.testing.assert_array_equal(d, np.array(x, ndmin=-1))

  def test_astype_copy_false_aliases_same_dtype(self, backend, fusion):
    @par.jit(backend=backend, fusion=fusion)
    def fn_no_copy(x):
      y = x.astype(np.float64, copy=False)
      y[1] = 88.0
      return x[1]

    @par.jit(backend=backend, fusion=fusion)
    def fn_copy(x):
      y = x.astype(np.float64, copy=True)
      y[1] = 88.0
      return x[1], y[1]

    x1 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    assert fn_no_copy(x1) == 88.0
    assert x1[1] == 88.0

    x2 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    orig, copied = fn_copy(x2)
    assert orig == 2.0
    assert copied == 88.0
    assert x2[1] == 2.0


@pytest.mark.parametrize("backend", ["c", "multicore"])
@pytest.mark.parametrize("fusion", [True, False])
class TestFortranOrderAndValidation:
  def test_reshape_order_f(self, backend, fusion):
    @par.jit(backend=backend, fusion=fusion)
    def fn(x, y, z):
      a = np.reshape(x, (2, 3), order="F")
      b = y.reshape((3, 2), order="F")
      c = np.reshape(y, (-1, 2), order="F")
      d = np.reshape(z, (4, 3, 2), order="F")
      return a, b, c, d

    x = np.arange(6, dtype=np.int64)
    y = np.arange(6, dtype=np.int64).reshape(2, 3)
    z = np.arange(24, dtype=np.int64).reshape(2, 3, 4)
    a, b, c, d = fn(x, y, z)
    np.testing.assert_array_equal(a, np.reshape(x, (2, 3), order="F"))
    np.testing.assert_array_equal(b, y.reshape((3, 2), order="F"))
    np.testing.assert_array_equal(c, np.reshape(y, (-1, 2), order="F"))
    np.testing.assert_array_equal(d, np.reshape(z, (4, 3, 2), order="F"))

  def test_ravel_and_flatten_order_f(self, backend, fusion):
    @par.jit(backend=backend, fusion=fusion)
    def fn(m, t):
      r2 = np.ravel(m, order="F")
      f2 = m.flatten(order="F")
      r3 = t.ravel(order="F")
      f3 = t.flatten(order="F")
      return r2, f2, r3, f3

    m = np.arange(6, dtype=np.int64).reshape(2, 3)
    t = np.arange(24, dtype=np.int64).reshape(2, 3, 4)
    r2, f2, r3, f3 = fn(m, t)
    np.testing.assert_array_equal(r2, np.ravel(m, order="F"))
    np.testing.assert_array_equal(f2, m.flatten(order="F"))
    np.testing.assert_array_equal(r3, t.ravel(order="F"))
    np.testing.assert_array_equal(f3, t.flatten(order="F"))

  def test_order_validation_errors(self, backend, fusion):
    @par.jit(backend=backend, fusion=fusion)
    def zeros_f():
      return np.zeros((2, 3), order="F")

    @par.jit(backend=backend, fusion=fusion)
    def zeros_bad():
      return np.zeros((2, 3), order="A")

    @par.jit(backend=backend, fusion=fusion)
    def reshape_a(x):
      return np.reshape(x, (3, 2), order="A")

    @par.jit(backend=backend, fusion=fusion)
    def ravel_bad(x):
      return np.ravel(x, order="Z")

    with pytest.raises(UnsupportedError):
      zeros_f()
    with pytest.raises(StaticValueError):
      zeros_bad()
    with pytest.raises(UnsupportedError):
      reshape_a(np.arange(6, dtype=np.int64).reshape(2, 3))
    with pytest.raises(StaticValueError):
      ravel_bad(np.arange(6, dtype=np.int64).reshape(2, 3))


@pytest.mark.parametrize("backend", ["c", "multicore"])
class TestDiagReadonlyVarStdDtypeSortArgs:
  def test_diag_and_diagonal_are_readonly(self, backend):
    @par.jit(backend=backend)
    def return_diag(m):
      return np.diag(m)

    @par.jit(backend=backend)
    def return_diagonal(m):
      return m.diagonal()

    @par.jit(backend=backend)
    def mutate_diag(m):
      d = np.diag(m)
      d[0] = 99.0
      return m

    @par.jit(backend=backend)
    def mutate_diagonal(m):
      d = np.diagonal(m, offset=1)
      d[0] = 99.0
      return m

    m = np.arange(9, dtype=np.float64).reshape(3, 3)
    d1 = return_diag(m)
    d2 = return_diagonal(m)
    np.testing.assert_array_equal(d1, np.diag(m))
    np.testing.assert_array_equal(d2, m.diagonal())
    assert not d1.flags.writeable
    assert not d2.flags.writeable

    with pytest.raises(ValueError, match="read-only"):
      mutate_diag(m.copy())
    with pytest.raises(ValueError, match="read-only"):
      mutate_diagonal(m.copy())

  def test_var_and_std_integer_dtype(self, backend):
    @par.jit(backend=backend)
    def fn(a, b, s):
      return (
        np.var(a, dtype=np.int64),
        np.std(a, dtype=np.int64),
        np.var(b, axis=1, dtype=np.int64),
        np.var(s, dtype=np.int64),
        np.std(s, dtype=np.int64),
      )

    @par.jit(backend=backend)
    def std_axis_int(b):
      return np.std(b, axis=1, dtype=np.int64)

    a = np.array([0, 0, 2], dtype=np.int64)
    b = np.array([[0, 0, 2], [0, 0, 5], [1, 2, 10]], dtype=np.int64)
    s = np.array(5, dtype=np.int64)
    va, sa, vb, vs, ss = fn(a, b, s)
    assert type(va) is np.int64 and va == np.var(a, dtype=np.int64)
    assert type(sa) is np.int64 and sa == np.std(a, dtype=np.int64)
    assert vb.dtype == np.int64
    np.testing.assert_array_equal(vb, np.var(b, axis=1, dtype=np.int64))
    assert type(vs) is np.int64 and vs == np.var(s, dtype=np.int64)
    assert type(ss) is np.int64 and ss == np.std(s, dtype=np.int64)
    with pytest.raises((TypeError, par.TypeInferenceError)):
      std_axis_int(b)

  def test_sort_and_argsort_kind_and_stable_validation(self, backend):
    @par.jit(backend=backend)
    def valid_sort(x):
      return np.sort(x, kind="stable"), np.argsort(x, stable=True)

    @par.jit(backend=backend)
    def both_kind_and_stable(x):
      return np.sort(x, kind="quicksort", stable=True)

    @par.jit(backend=backend)
    def invalid_kind(x):
      return np.argsort(x, kind="bogus")

    x = np.array([3, 1, 2, 1], dtype=np.int64)
    s, idx = valid_sort(x)
    np.testing.assert_array_equal(s, np.sort(x, kind="stable"))
    np.testing.assert_array_equal(idx, np.argsort(x, stable=True))

    with pytest.raises(StaticValueError):
      both_kind_and_stable(x)
    with pytest.raises(StaticValueError):
      invalid_kind(x)
