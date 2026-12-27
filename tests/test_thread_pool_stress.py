"""Stress tests for the persistent POSIX thread pool runtime (sleep bitmask,
varying thread counts, sleep/wake transitions, and numerical parity)."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

import parakeet as par


@par.jit
def _pool_map_reduce(x):
  y = np.exp(-x * x) + np.tanh(x)
  return y, np.sum(y)


@pytest.mark.skipif(os.name == "nt", reason="POSIX threads backend is non-Windows only")
def test_threads_pool_varying_workers_and_sleep_wake_transitions():
  rng = np.random.default_rng(91)
  x = rng.standard_normal(65536).astype(np.float64)
  with par.options(backend="c"):
    ref_y, ref_s = _pool_map_reduce(x)

  # Exercise high -> sleep -> low -> high -> odd -> single -> high worker counts
  # to verify the active-worker sleep bitmask never loses a wakeup or deadlocks.
  for nt in (8, 4, 2, 1, 6, 3, 8):
    with par.options(backend="threads", num_threads=nt):
      for _ in range(4):
        got_y, got_s = _pool_map_reduce(x)
        np.testing.assert_allclose(np.asarray(got_y), np.asarray(ref_y), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(float(got_s), float(ref_s), rtol=1e-11, atol=1e-11)
    # Pause briefly so idle workers transition through spin -> pthread_cond_wait
    time.sleep(0.015)
