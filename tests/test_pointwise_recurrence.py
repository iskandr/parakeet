import numpy as np
import pytest

import parakeet as par
from examples.diverse_algorithms import lorenz_rk4_numpy
from parakeet.syntax import ir


@par.jit
def coupled(pair, steps):
  x, y = pair[:, 0], pair[:, 1]
  for i in range(steps):
    x, y = 0.5 * (x + y), 0.25 * (y - x) + i
  return x, y


@par.jit
def nonlocal_read(x, steps):
  for _ in range(steps):
    x = x + x[::-1]
  return x


def interchanged(fn, args):
  loops = []

  def trace(stage, lowered):
    if stage == "pointwise recurrence interchange":
      for s in ir.walk_stmts(lowered.body):
        if isinstance(s, ir.IndexMap) and any(isinstance(t, ir.ForRange) for t in s.body):
          loops.append(s)

  fn.trace_passes(*args, _backend="c", _trace=trace)
  return loops


@pytest.mark.parametrize("steps", [-1, 0, 1, 4])
def test_simultaneous_rebinding_and_strided_views(steps):
  data = np.arange(78, dtype="d").reshape(26, 3)[::2]
  before = data.copy()
  with par.options(backend="c", verify=True):
    for fn, args in [(coupled, (data, steps)), (lorenz_rk4_numpy, (data / 50, 0.01, steps))]:
      loops = interchanged(fn, args)
      assert len(loops) == 1
      assert not any(isinstance(s, ir.Alloc) for s in ir.walk_stmts(loops[0].body))
      np.testing.assert_allclose(fn(*args), fn.fn(*args), atol=1e-12)
  np.testing.assert_equal(before, data)


def test_cross_lane_dependence_and_empty_lanes():
  with par.options(backend="c", verify=True):
    x = np.arange(17, dtype="d")
    assert not interchanged(nonlocal_read, (x, 3))
    np.testing.assert_equal(nonlocal_read(x, 3), nonlocal_read.fn(x, 3))
    data = np.zeros((0, 3))
    assert lorenz_rk4_numpy(data, 0.01, 5).shape == (0, 3)
