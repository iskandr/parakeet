"""Tests for zero-host-alloc GPU outputs (parakeet_alloc_dev_out) and lazy DeviceArray."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.device import DeviceArray

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX C++")


def test_zero_host_alloc_dev_outputs_and_repeated_chain(monkeypatch):
  """Device-resident outputs avoid host allocation until sync_host(), and chain cleanly across calls."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def step(x, y):
    a = x * np.float32(1.5) + y
    b = y * np.float32(0.5) - x
    return a, b

  x0 = np.arange(1, 65, dtype=np.float32).reshape(8, 8)
  y0 = np.linspace(-2.0, 2.0, 64, dtype=np.float32).reshape(8, 8)

  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    dx, dy = par.to_device((x0, y0), backend="cuda")
    a1, b1 = step(dx, dy)
    assert isinstance(a1, DeviceArray) and isinstance(b1, DeviceArray)
    assert a1._host_buf is None
    assert b1._host_buf is None
    assert a1.shape == (8, 8) and a1.dtype == np.float32 and a1.nbytes == 256
    assert b1.shape == (8, 8) and b1.dtype == np.float32 and b1.strides == (32, 4)

    # Chain lazy DeviceArray outputs directly into subsequent steps (exercises Python/cache handoff too)
    a2, b2 = step(a1, b1)
    assert isinstance(a2, DeviceArray) and a2._host_buf is None
    assert isinstance(b2, DeviceArray) and b2._host_buf is None

    # Verify emitted C uses parakeet_alloc_dev_out for GPU-written outputs
    spec = step.specializations[0]
    assert "parakeet_alloc_dev_out(" in spec.module.source
    assert spec.module.host_param_indices == frozenset()

    # Now materialize on host and verify exact numerical match
    ref_a1 = x0 * np.float32(1.5) + y0
    ref_b1 = y0 * np.float32(0.5) - x0
    ref_a2 = ref_a1 * np.float32(1.5) + ref_b1
    ref_b2 = ref_b1 * np.float32(0.5) - ref_a1
    np.testing.assert_allclose(np.asarray(a1), ref_a1, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(b1), ref_b1, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(a2), ref_a2, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(b2), ref_b2, rtol=1e-6, atol=1e-6)
    assert a1._host_buf is not None
    assert a2._host_buf is not None


def test_host_touched_input_materializes_lazy_device_array(monkeypatch):
  """When a kernel touches an input array on the host, lazy DeviceArray inputs sync before entry."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def make_dev(x):
    return x + np.float32(3.0)

  @par.jit
  def read_scalar_on_host(x):
    # Scalar indexing on host forces x into host_param_indices
    s = x[0] + x[1]
    return x * s

  x0 = np.arange(1, 33, dtype=np.float32)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    dx = par.to_device(x0, backend="cuda")
    lazy = make_dev(dx)
    assert isinstance(lazy, DeviceArray) and lazy._host_buf is None
    out = read_scalar_on_host(lazy)
    spec = read_scalar_on_host.specializations[0]
    assert 0 in spec.module.host_param_indices
    expected_in = x0 + np.float32(3.0)
    expected = expected_in * (expected_in[0] + expected_in[1])
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-5, atol=1e-5)


def test_host_caller_still_gets_normal_numpy_array(monkeypatch):
  """When called with host NumPy inputs (not DeviceArray), dev_out_ok=0 and outputs are normal ndarrays."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def double_it(x):
    return x * np.float32(2.0)

  x = np.arange(16, dtype=np.float32)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    out = double_it(x)
  assert type(out) is np.ndarray
  np.testing.assert_allclose(out, x * 2.0)


def test_empty_and_zero_initialized_dev_outputs(monkeypatch):
  """Empty and zero-initialized GPU outputs work without uninitialized host memory."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def mk(x):
    return x * np.float32(0.0) + np.float32(1.0)

  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    d_empty = par.to_device(np.zeros((0, 4), dtype=np.float32), backend="cuda")
    out = mk(d_empty)
    assert out.shape == (0, 4)
    assert np.asarray(out).shape == (0, 4)


def test_duplicate_returned_output_stays_exact(monkeypatch):
  """Returning the same computed buffer twice must not lose the second output."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def dup(x):
    y = x * np.float32(3.0) + np.float32(1.0)
    return y, y

  x0 = np.arange(1, 33, dtype=np.float32)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    dx = par.to_device(x0, backend="cuda")
    y1, y2 = dup(dx)
    expected = x0 * np.float32(3.0) + np.float32(1.0)
    np.testing.assert_allclose(np.asarray(y1), expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(y2), expected, rtol=1e-6, atol=1e-6)
