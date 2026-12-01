import numpy as np
import pytest

import parakeet as par


@par.jit
def overwrite(a, b):
  a[:] = b[::-1]
  b[:] = a + 2
  return b


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_overlapping_and_disjoint_calls_in_either_order(backend):
  for offset in (2, 8, 1, 9):
    x = np.arange(24, dtype="f")
    expected = x.copy()
    overwrite.fn(expected[:8], expected[offset : offset + 8])
    a, b = x[:8], x[offset : offset + 8]
    spec = overwrite.specialize(a, b, _backend=backend)
    assert bool(spec.function.disjoint_params) == (offset >= 8)
    overwrite(a, b, _backend=backend)
    np.testing.assert_array_equal(x, expected)
    if offset >= 8:
      with pytest.raises(ValueError, match="disjoint"):
        spec.run([a, a])


def test_implicit_array_can_alias_an_argument():
  global CAPTURED
  CAPTURED = np.arange(8, dtype=np.float32)

  @par.jit
  def update(a, b):
    a[:] = CAPTURED[::-1]
    b[:] = a * 2

  b = np.zeros_like(CAPTURED)
  update(CAPTURED, b)
  np.testing.assert_array_equal(b, np.arange(7, -1, -1) * 2)


def test_read_only_function_reuses_code_across_alias_patterns():
  @par.jit
  def total(a, b):
    return a + b

  a = np.arange(5)
  assert total.specialize(a, a) is total.specialize(a, a.copy())
