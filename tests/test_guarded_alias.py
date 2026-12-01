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


@par.jit
def _two_updates(a, m, v, g, a2, m2, v2, g2):
  a[:] = a - m / (1 + v)
  m[:] = m + g
  v[:] = v + g * g
  a2[:] = a2 - m2 / (1 + v2)
  m2[:] = m2 + g2
  v2[:] = v2 + g2 * g2


def _check_versioned_updates():
  from parakeet.syntax import ir

  versions = []

  def inspect(stage, fn):
    if stage == "sibling fusion":
      versions.extend(
        s
        for s in fn.body
        if isinstance(s, ir.If)
        and sum(isinstance(t, ir.IndexMap) for t in s.then) == 1
        and sum(isinstance(t, ir.IndexMap) for t in s.orelse) > 1
      )

  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    for last_size in (9, 5):
      actual = [np.arange(n, dtype="f") + i * 0.125 for i, n in enumerate((7, 7, 7, 7, 9, 9, 9, last_size))]
      expected = [v.copy() for v in actual]
      if last_size == 9:
        _two_updates.trace_passes(*actual, _trace=inspect)
        assert versions
        _two_updates(*actual)
        _two_updates.fn(*expected)
      else:
        with pytest.raises(ValueError):
          _two_updates(*actual)
        with pytest.raises(ValueError):
          _two_updates.fn(*expected)
      for got, want in zip(actual, expected):
        np.testing.assert_allclose(got, want, rtol=1e-5)


def test_gpu_map_batch_fast_path_and_failure_state():
  import os
  import subprocess
  import sys

  if sys.platform == "win32":
    pytest.skip("CUDA simulator uses a POSIX compiler")
  subprocess.run(
    [sys.executable, "-c", "from tests.test_guarded_alias import _check_versioned_updates; _check_versioned_updates()"],
    env=dict(os.environ, PARAKEET_CUDA_SIMULATE="1"),
    check=True,
  )
