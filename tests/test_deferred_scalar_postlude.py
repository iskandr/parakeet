"""Tests for deferred GPU scalar postlude (``parakeet_finish``) and early pending graph submit."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pytest

import parakeet as par


@dataclass
class _Pair:
  a: object
  b: object


def _cuda_sim_available() -> bool:
  return os.name == "posix"


def test_deferred_scalar_postlude_host_and_device_inputs(monkeypatch):
  """A GPU function returning a scalar reduction plus multiple arrays splits the host
  scalar tail into ``parakeet_finish`` and matches CPU for both host and device inputs."""
  if not _cuda_sim_available():
    pytest.skip("CUDA simulator requires POSIX")
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def step(x, y):
    a = x @ y
    b = a.T + 1.0
    loss = float(np.sum(b * b))
    return a, b, loss

  rng = np.random.default_rng(7)
  x = rng.standard_normal((64, 64)).astype(np.float32)
  y = rng.standard_normal((64, 64)).astype(np.float32)

  with par.options(backend="c"):
    ref_a, ref_b, ref_loss = step(x, y)
    spec_c = step.specialize(x, y)
    assert spec_c.module.finish is None

  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    spec_cu = step.specialize(x, y)
    assert spec_cu.module.finish is not None
    assert "parakeet_dev_submit(rt);" in spec_cu.module.source
    assert "parakeet_finish(" in spec_cu.module.source

    # 1. Host NumPy inputs (pinned=[] -> dev_live must propagate from entry to finish)
    h_a, h_b, h_loss = step(x, y)
    np.testing.assert_allclose(float(h_loss), float(ref_loss), rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(h_a, ref_a, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(h_b, ref_b, rtol=1e-4, atol=1e-4)

    # 2. Pinned DeviceArray inputs (array decoding overlaps before parakeet_finish)
    dx = par.to_device(x, backend="cuda")
    dy = par.to_device(y, backend="cuda")
    d_a, d_b, d_loss = step(dx, dy)
    np.testing.assert_allclose(float(d_loss), float(ref_loss), rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(np.asarray(d_a), ref_a, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(d_b), ref_b, rtol=1e-4, atol=1e-4)


def test_deferred_scalar_postlude_dataclass_and_custom_combiner(monkeypatch):
  """Works with nested dataclass results and arbitrary user-defined reduction combiners."""
  if not _cuda_sim_available():
    pytest.skip("CUDA simulator requires POSIX")
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  def combine(a, b):
    return a + b + 0.0001 * a * b

  @par.jit
  def step(x, y):
    u = x @ y
    v = u.T - 0.5
    s = par.reduce(combine, np.tanh(v), init=np.float32(0.0))
    return _Pair(u, v), s

  rng = np.random.default_rng(11)
  x = (rng.standard_normal((32, 32)) * 0.1).astype(np.float32)
  y = (rng.standard_normal((32, 32)) * 0.1).astype(np.float32)

  with par.options(backend="c"):
    ref_p, ref_s = step(x, y)

  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    spec_cu = step.specialize(x, y)
    assert spec_cu.module.finish is not None
    dx = par.to_device(x, backend="cuda")
    dy = par.to_device(y, backend="cuda")
    got_p, got_s = step(dx, dy)
    np.testing.assert_allclose(float(got_s), float(ref_s), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(got_p.a), ref_p.a, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(got_p.b), ref_p.b, rtol=1e-4, atol=1e-4)


def test_deferred_scalar_postlude_declines_external_buf_read(monkeypatch):
  """If the scalar postlude reads an external input buffer directly, it safely declines
  splitting so parakeet_finish never touches parakeet_entry's stack-allocated headers."""
  if not _cuda_sim_available():
    pytest.skip("CUDA simulator requires POSIX")
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def step(x, y):
    a = x + 1.0
    b = y + 2.0
    s = float(x[0] + y[0])
    return s, a, b

  x = np.arange(128, dtype=np.float32)
  y = np.arange(128, dtype=np.float32) * 2.0

  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    dx = par.to_device(x, backend="cuda")
    dy = par.to_device(y, backend="cuda")
    s, a, b = step(dx, dy)
    assert float(s) == 0.0
    np.testing.assert_allclose(np.asarray(a), x + 1.0)
    np.testing.assert_allclose(np.asarray(b), y + 2.0)
