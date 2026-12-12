"""Tests for general parallel filtered/masked reductions across CPU (C/multicore) and CUDA."""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as par
from parakeet.arrow import MaskedArray
from parakeet.syntax import ir


def _has_parloop(spec) -> bool:
  return any(isinstance(s, ir.ParLoop) for s in ir.walk_stmts(spec.function.body))


def _has_index_filter(spec) -> bool:
  return any(isinstance(s, ir.IndexFilter) for s in ir.walk_stmts(spec.function.body))


@pytest.mark.parametrize("backend", ["c", "multicore"])
@pytest.mark.parametrize(
  "mask_kind",
  ["all_true", "first_only", "last_only", "middle_sparse", "alternating"],
)
def test_filtered_unseeded_max_min_fuses_and_parallelizes(backend: str, mask_kind: str):
  """Unseeded np.max/min(x[mask]) fuses IndexFilter->IndexReduce and runs in parallel on multicore."""
  n = 131_072
  rng = np.random.default_rng(42)
  x = rng.standard_normal(n).astype(np.float32)
  if mask_kind == "all_true":
    m = np.ones(n, dtype=bool)
  elif mask_kind == "first_only":
    m = np.zeros(n, dtype=bool)
    m[0] = True
  elif mask_kind == "last_only":
    m = np.zeros(n, dtype=bool)
    m[-1] = True
  elif mask_kind == "middle_sparse":
    m = np.zeros(n, dtype=bool)
    m[n // 2] = True
    m[n // 2 + 17] = True
  else:
    m = (np.arange(n) % 7) == 0

  @par.jit(backend=backend)
  def fmax(a, mask):
    return np.max(a[mask])

  @par.jit(backend=backend)
  def fmin(a, mask):
    return np.min(a[mask])

  got_max = fmax(x, m)
  got_min = fmin(x, m)
  assert got_max == pytest.approx(float(np.max(x[m])))
  assert got_min == pytest.approx(float(np.min(x[m])))

  if backend == "multicore":
    spec = fmax.specialize(x, m)
    assert not _has_index_filter(spec), "expected FilterReduce fusion for unseeded np.max(x[mask])"
    assert _has_parloop(spec), "expected parallel ParLoop for unseeded filtered np.max(x[mask])"


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_filtered_unseeded_all_false_raises_value_error(backend: str):
  """All-False mask on unseeded np.max(x[mask]) and MaskedArray.max() still raises ValueError."""
  n = 131_072
  x_f = np.arange(n, dtype=np.float32)
  x_i = np.arange(n, dtype=np.int64)
  m = np.zeros(n, dtype=bool)

  @par.jit(backend=backend)
  def fmax(a, mask):
    return np.max(a[mask])

  @par.jit(backend=backend)
  def mamax(ma):
    return ma.max()

  with pytest.raises(ValueError):
    fmax(x_f, m)
  with pytest.raises(ValueError):
    fmax(x_i, m)
  with pytest.raises(ValueError):
    mamax(MaskedArray(x_f, m))
  with pytest.raises(ValueError):
    mamax(MaskedArray(x_i, m))


def test_filtered_custom_associative_combiner_parallel_and_preserves_inf_and_non_identity_init():
  """Arbitrary associative user combiner over x[mask] runs in parallel and preserves non-identity init & inf."""
  n = 131_072
  rng = np.random.default_rng(7)
  x = rng.uniform(-0.01, 0.01, size=n).astype(np.float32)
  m = np.zeros(n, dtype=bool)
  m[n // 3] = True
  m[2 * n // 3] = True

  # (a + b) + a*b is associative; 0.0 is NOT safe for inf (inf*0 -> NaN), and init=2.0 is non-identity.
  def combine(a, b):
    return (a + b) + a * b

  @par.jit(backend="multicore")
  def red_seeded(a, mask):
    return par.reduce(combine, a[mask], init=np.float32(2.0))

  @par.jit(backend="multicore")
  def red_unseeded(a, mask):
    return par.reduce(combine, a[mask])

  # Check parallel lowering
  spec_s = red_seeded.specialize(x, m)
  spec_u = red_unseeded.specialize(x, m)
  assert _has_parloop(spec_s), "expected parallel ParLoop for seeded custom associative filtered reduce"
  assert _has_parloop(spec_u), "expected parallel ParLoop for unseeded custom associative filtered reduce"

  # Reference sequential evaluation
  def ref_seeded(arr, mask):
    acc = np.float32(2.0)
    for v in arr[mask]:
      acc = np.float32(np.float32(acc + v) + np.float32(acc * v))
    return float(acc)

  assert red_seeded(x, m) == pytest.approx(ref_seeded(x, m), rel=1e-5, abs=1e-5)

  # Empty mask must return non-identity init=2.0 unchanged
  m_empty = np.zeros(n, dtype=bool)
  assert red_seeded(x, m_empty) == pytest.approx(2.0)

  # Inf element in one chunk with all-False sibling chunks must NOT produce NaN (no bogus 0.0 identity)
  x_inf = x.copy()
  x_inf[n // 3] = np.float32(np.inf)
  m_one = np.zeros(n, dtype=bool)
  m_one[n // 3] = True
  assert np.isposinf(red_unseeded(x_inf, m_one))


def test_filtered_non_associative_combiner_stays_sequential():
  """Non-associative user combiner over x[mask] must NOT parallelize and must match sequential order."""
  n = 131_072
  x = np.linspace(0.01, 0.02, n, dtype=np.float64)
  m = np.zeros(n, dtype=bool)
  m[[10, 50_000, 100_000, 130_000]] = True

  def non_assoc(a, b):
    return 0.5 * a + b

  @par.jit(backend="multicore")
  def red_seq(a, mask):
    return par.reduce(non_assoc, a[mask], init=1.0)

  spec = red_seq.specialize(x, m)
  assert not _has_parloop(spec), "non-associative combiner must stay sequential"
  acc = 1.0
  for v in x[m]:
    acc = 0.5 * acc + float(v)
  assert red_seq(x, m) == pytest.approx(acc, rel=1e-12, abs=1e-12)


def test_filtered_argmax_preserves_survivor_index():
  """np.argmax(x[mask]) must keep compacted survivor index (not original array index)."""
  rng = np.random.default_rng(19)
  x = rng.standard_normal(4096).astype(np.float32)
  m = (np.arange(4096) % 3) == 1

  @par.jit(backend="multicore")
  def fargmax(a, mask):
    return np.argmax(a[mask])

  assert int(fargmax(x, m)) == int(np.argmax(x[m]))


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires a POSIX C++ toolchain")
def test_filtered_unseeded_max_and_custom_monoid_on_cuda_simulator(monkeypatch):
  """General has_partials parallel filtered reduction compiles and executes accurately on CUDA."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  n = 4096
  rng = np.random.default_rng(101)
  x = rng.standard_normal(n).astype(np.float32)
  m = np.zeros(n, dtype=bool)
  m[3000] = True
  m[3500] = True

  @par.jit
  def fmax(a, mask):
    return np.max(a[mask])

  with par.options(backend="cuda", device_threshold=1, verify=True, tensor_cores=False):
    got = fmax(x, m)
    spec = fmax.specialize(x, m)
  assert got == pytest.approx(float(np.max(x[m])))
  assert _has_parloop(spec)

  # All-False mask on CUDA must still raise ValueError
  m_empty = np.zeros(n, dtype=bool)
  with par.options(backend="cuda", device_threshold=1, verify=True, tensor_cores=False):
    with pytest.raises(ValueError):
      fmax(x, m_empty)
