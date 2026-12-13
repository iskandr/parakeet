import warnings

import numpy as np
import pytest

import parakeet as par
from parakeet.errors import FallbackWarning


def _compare(a, b):
  return np.isclose(a, b), np.allclose(a, b)


@pytest.mark.parametrize("backend", ["c", "multicore"])
@pytest.mark.parametrize("broadcast", [False, True], ids=["infinite-reference", "broadcast"])
def test_compiled_isclose_with_infinity(backend, broadcast):
  if broadcast:
    a = np.array([[np.inf], [-np.inf]])
    b = np.array([[np.inf, -np.inf, 1.0]])
  else:
    a = np.array([1.0, np.inf, np.inf])
    b = np.array([np.inf, -np.inf, np.inf])
  expected_mask, expected_all = _compare(a, b)
  with warnings.catch_warnings():
    warnings.simplefilter("error", FallbackWarning)
    mask, all_close = par.jit(_compare)(a, b, _backend=backend)
  np.testing.assert_array_equal(mask, expected_mask)
  assert all_close == expected_all
