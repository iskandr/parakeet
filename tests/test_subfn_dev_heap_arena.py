"""Tests for heap-header PARAKEET_DEV_ONLY arena slots on subfunction-returned buffers."""

from __future__ import annotations

import os
import re

import numpy as np
import pytest

import parakeet as par

pytestmark = pytest.mark.skipif(os.name == "nt", reason="CUDA simulator is POSIX-only")


def _repeated_block_step(x, w1, w2, w3, w4):
  # Repeated identical matmul+tanh blocks trigger block outlining so subfunction-returned
  # intermediates are consumed inside the caller and released before return.
  h1 = np.tanh(x @ w1)
  h2 = np.tanh(h1 @ w2)
  h3 = np.tanh(h2 @ w3)
  h4 = np.tanh(h3 @ w4)
  return np.sum(h4 * h4)


def test_subfn_returned_intermediates_use_dev_heap_slots_and_match_numpy(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(0)
  x = rng.normal(0.0, 0.2, (8, 16)).astype(np.float32)
  ws = [rng.normal(0.0, 0.2, (16, 16)).astype(np.float32) for _ in range(4)]

  vg = par.value_and_grad(_repeated_block_step)

  @par.jit
  def step(x_, w1_, w2_, w3_, w4_):
    return vg(x_, w1_, w2_, w3_, w4_)

  with par.options(backend="cuda", device_threshold=1, verify=False):
    spec = step.specialize(x, *ws)
    src = spec.source
    # Verify outlined subfunction(s) emit parakeet_alloc_dev_heap when subfunctions exist.
    if spec.function.subfunctions:
      assert "parakeet_alloc_dev_heap(" in src
      for m in re.finditer(r"static int32_t (parakeet_sub_\d+)\([^)]*\)\s*\{", src):
        start = m.start()
        end = src.find("\n}\n", start)
        sub_body = src[start:end]
        lines = sub_body.splitlines()
        uncond = [
          ln
          for idx, ln in enumerate(lines)
          if "parakeet_alloc(" in ln and "parakeet_alloc_dev_" not in "\n".join(lines[max(0, idx - 4) : idx])
        ]
        assert not uncond, f"{m.group(1)} still had unconditional parakeet_alloc: {uncond}"

    loss_sim, grad_sim = step(x, *ws)

  with par.options(backend="c", verify=False):
    loss_cpu, grad_cpu = step(x, *ws)

  np.testing.assert_allclose(float(loss_sim), float(loss_cpu), rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(np.asarray(grad_sim), np.asarray(grad_cpu), rtol=1e-5, atol=1e-5)


def test_subfn_dev_heap_fallback_ensure_host(monkeypatch):
  """When a kernel falls back to CPU at runtime, parakeet_ensure_host materializes dev_heap buffers."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(1)
  x = rng.normal(0.0, 0.2, (8, 16)).astype(np.float32)
  ws = [rng.normal(0.0, 0.2, (16, 16)).astype(np.float32) for _ in range(4)]

  vg = par.value_and_grad(_repeated_block_step)

  @par.jit
  def step(x_, w1_, w2_, w3_, w4_):
    return vg(x_, w1_, w2_, w3_, w4_)

  # High device_threshold forces CPU fallback at runtime even on a CUDA-compiled module.
  with par.options(backend="cuda", device_threshold=10**9, verify=False):
    loss_fb, grad_fb = step(x, *ws)
  with par.options(backend="c", verify=False):
    loss_cpu, grad_cpu = step(x, *ws)

  np.testing.assert_allclose(float(loss_fb), float(loss_cpu), rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(np.asarray(grad_fb), np.asarray(grad_cpu), rtol=1e-5, atol=1e-5)
