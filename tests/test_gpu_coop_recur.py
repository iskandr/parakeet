"""Tests for GPU cooperative block-resident SMEM lowering and rolling-row wavefront DP."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from examples.diverse_algorithms import dtw_batch_loop, dtw_batch_par, viterbi_batch_par
from parakeet.backends.cuda import CudaDevice


@pytest.fixture(autouse=True)
def _enable_cuda_sim(monkeypatch):
  if sys.platform == "win32":
    pytest.skip("CUDA simulator requires a POSIX C++ toolchain")
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")


def test_gpu_coop_dtw_wavefront_smem():
  rng = np.random.default_rng(7)
  xs = rng.standard_normal((12, 32))
  ys = rng.standard_normal((12, 32))
  with par.options(backend="c"):
    ref = np.asarray(dtw_batch_loop(xs, ys))

  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    dev = CudaDevice.get()
    spec, _, _ = dtw_batch_par._prepare((xs, ys), {}, "cuda")
    assert any("PARAKEET_EXTERN_SMEM" in k and "parakeet_wf_d" in k for k in spec.kernels)
    b0 = dev.launches
    got = np.asarray(dtw_batch_par(xs, ys))
    assert dev.launches - b0 == 1
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_gpu_coop_viterbi_smem():
  rng = np.random.default_rng(19)
  log_init = rng.standard_normal(16)
  log_trans = rng.standard_normal((16, 16))
  log_emit = rng.standard_normal((8, 24, 16))
  with par.options(backend="c"):
    ref_paths, ref_scores = (np.asarray(a) for a in viterbi_batch_par(log_init, log_trans, log_emit))

  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    dev = CudaDevice.get()
    spec, _, _ = viterbi_batch_par._prepare((log_init, log_trans, log_emit), {}, "cuda")
    assert any("PARAKEET_EXTERN_SMEM" in k for k in spec.kernels)
    b0 = dev.launches
    got_paths, got_scores = (np.asarray(a) for a in viterbi_batch_par(log_init, log_trans, log_emit))
    assert dev.launches - b0 == 1
    np.testing.assert_array_equal(got_paths, ref_paths)
    np.testing.assert_allclose(got_scores, ref_scores, rtol=1e-12, atol=1e-12)


def test_gpu_coop_custom_weighted_edit_dp_wavefront():
  """General non-DTW 2-row rolling DP with row-dependent left boundary ``curr[0] = i * gap``."""

  @par.jit
  def batch_nw(a, b, gap):
    bsz = a.shape[0]
    m = a.shape[1]
    n = b.shape[1]
    out = np.empty(bsz, dtype=np.float32)

    def _one(k):
      prev = np.empty(n + 1, dtype=np.float32)
      curr = np.empty(n + 1, dtype=np.float32)
      for j in range(n + 1):
        prev[j] = np.float32(j) * gap
      for i in range(1, m + 1):
        ai = a[k, i - 1]
        curr[0] = np.float32(i) * gap
        for j in range(1, n + 1):
          match = prev[j - 1] + (np.float32(2.0) if ai == b[k, j - 1] else np.float32(-1.0))
          up = prev[j] + gap
          left = curr[j - 1] + gap
          best = match if match > up else up
          curr[j] = best if best > left else left
        for j in range(n + 1):
          prev[j] = curr[j]
      out[k] = prev[n]

    par.parfor(_one, bsz)
    return out

  rng = np.random.default_rng(31)
  a = rng.integers(0, 4, size=(6, 18), dtype=np.int32)
  b = rng.integers(0, 4, size=(6, 22), dtype=np.int32)
  gap = np.float32(-1.5)
  with par.options(backend="c"):
    ref = np.asarray(batch_nw(a, b, gap))

  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    dev = CudaDevice.get()
    spec, _, _ = batch_nw._prepare((a, b, gap), {}, "cuda")
    assert any("PARAKEET_EXTERN_SMEM" in k and "parakeet_wf_d" in k for k in spec.kernels)
    b0 = dev.launches
    got = np.asarray(batch_nw(a, b, gap))
    assert dev.launches - b0 == 1
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_gpu_coop_zero_init_state_machine_and_smem_overflow_fallback():
  """Verify zero-initialized SMEM state machines AND runtime fallback when working state > 32 KiB."""

  @par.jit
  def batch_hist_step(x, bins):
    bsz = x.shape[0]
    t_len = x.shape[1]
    out = np.empty((bsz, bins), dtype=np.float64)

    def _one(b):
      state = np.zeros(bins, dtype=np.float64)
      for t in range(t_len):
        k = x[b, t]
        state[k] = state[k] + np.float64(1.0)
      for j in range(bins):
        out[b, j] = state[j]

    par.parfor(_one, bsz)
    return out

  rng = np.random.default_rng(5)
  # Small state (16 * 8B = 128 B <= 32 KiB) -> SMEM block-resident path
  x_small = rng.integers(0, 16, size=(4, 40), dtype=np.int64)
  # Large state (5000 * 8B = 40 KiB > 32 KiB) -> runtime fallback to global private_workspace
  x_large = rng.integers(0, 5000, size=(2, 20), dtype=np.int64)

  with par.options(backend="c"):
    ref_small = np.asarray(batch_hist_step(x_small, 16))
    ref_large = np.asarray(batch_hist_step(x_large, 5000))

  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    spec, _, _ = batch_hist_step._prepare((x_small, 16), {}, "cuda")
    assert any("PARAKEET_EXTERN_SMEM" in k for k in spec.kernels)
    np.testing.assert_array_equal(np.asarray(batch_hist_step(x_small, 16)), ref_small)
    np.testing.assert_array_equal(np.asarray(batch_hist_step(x_large, 5000)), ref_large)
