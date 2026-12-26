"""Tests for Bool uint8_t* SIMD codegen, strided-block & dominating bounds proofs,
nested mixed-radix Euclidean divmod simplification, -fno-trapping-math IEEE-754
exactness, and adaptive spin-wait pthread / OpenMP thread-pool dispatch."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.xarray import DataArray


# ---------------------------------------------------------------------------
# 1. Host Bool buffer uint8_t* codegen & semantics
# ---------------------------------------------------------------------------


@par.jit
def _bool_and_eq(codes, valid, target):
  return (codes == target) & valid


@par.jit
def _bool_ops_2d(a, b, c):
  x = (a & b) | (~c)
  y = (a ^ b) & (x == c)
  return x, y, np.any(y, axis=1), np.all(x, axis=1)


def test_bool_buffer_uses_uint8_host_pointers_and_matches_numpy():
  rng = np.random.default_rng(101)
  codes = rng.integers(-1, 5, size=8192, dtype=np.int8)
  valid = codes >= 0
  sp = _bool_and_eq.specialize(codes, valid, np.int8(2))
  body_start = sp.source.find("parakeet_body_0")
  assert body_start != -1
  worker_src = sp.source[body_start : body_start + 1500]
  assert "uint8_t*" in worker_src
  assert "bool* PARAKEET_RESTRICT" not in worker_src

  got = _bool_and_eq(codes, valid, np.int8(2))
  expected = (codes == np.int8(2)) & valid
  assert got.dtype == np.bool_
  np.testing.assert_array_equal(got, expected)

  # Sliced non-zero offset views and empty arrays
  got_slice = _bool_and_eq(codes[7:500], valid[7:500], np.int8(1))
  np.testing.assert_array_equal(got_slice, (codes[7:500] == np.int8(1)) & valid[7:500])
  got_empty = _bool_and_eq(codes[:0], valid[:0], np.int8(1))
  assert got_empty.shape == (0,) and got_empty.dtype == np.bool_


def test_bool_2d_logic_and_reductions():
  rng = np.random.default_rng(102)
  a = rng.integers(0, 2, size=(64, 96), dtype=np.bool_)
  b = rng.integers(0, 2, size=(64, 96), dtype=np.bool_)
  c = rng.integers(0, 2, size=(64, 96), dtype=np.bool_)
  gx, gy, gany, gall = _bool_ops_2d(a, b, c)
  ex = (a & b) | (~c)
  ey = (a ^ b) & (ex == c)
  np.testing.assert_array_equal(gx, ex)
  np.testing.assert_array_equal(gy, ey)
  np.testing.assert_array_equal(gany, np.any(ey, axis=1))
  np.testing.assert_array_equal(gall, np.all(ex, axis=1))


# ---------------------------------------------------------------------------
# 2. Strided-block bounds proof, check hoisting, and dominating positive dims
# ---------------------------------------------------------------------------


@par.jit
def _strided_block_nanmean(temperature, lo_t, hi_t):
  sub = temperature[lo_t:hi_t]
  nt = hi_t - lo_t
  ola = sub.shape[1] // 4
  olo = sub.shape[2] // 3

  def block_mean(ti, la, lo):
    acc = np.float32(0.0)
    cnt = np.int32(0)
    for dla in range(4):
      for dlo in range(3):
        v = sub[ti, la * 4 + dla, lo * 3 + dlo]
        if v == v:
          acc += v
          cnt += np.int32(1)
    return acc / np.float32(cnt) if cnt > np.int32(0) else np.float32(np.nan)

  return par.imap(block_mean, (nt, ola, olo))


@par.jit
def _strided_block_oob_bad_offset(x):
  n = x.shape[0] // 4

  def step(i):
    return x[i * 4 + 4]

  return par.imap(step, n)


@par.jit
def _strided_block_oob_neg_offset(x):
  n = x.shape[0] // 4

  def step(i):
    acc = np.float32(0.0)
    for k in range(5):
      acc += x[i * 4 + k]
    return acc

  return par.imap(step, n)


@par.jit
def _bottleneck_min_max(a, b, terminal):
  return np.min(np.maximum(np.maximum(a[:, :, None], b[None, :, :]), terminal[None, None, :]), axis=(1, 2))


def test_strided_block_bounds_eliminated_and_hoisted():
  rng = np.random.default_rng(149)
  x = rng.normal(size=(24, 35, 29)).astype(np.float32)
  x[::3, ::5, ::2] = np.nan
  sp = _strided_block_nanmean.specialize(x, 4, 18)
  ir_text = str(sp.ir)
  par_idx = ir_text.find("parallel[map]")
  assert par_idx != -1
  # All inner bounds checks must be eliminated or hoisted before the ParLoop.
  assert "check " not in ir_text[par_idx:]

  got = _strided_block_nanmean(x, 4, 18)
  sub = x[4:18]
  ola, olo = sub.shape[1] // 4, sub.shape[2] // 3
  ref = np.nanmean(sub[:, : ola * 4, : olo * 3].reshape(14, ola, 4, olo, 3), axis=(2, 4))
  np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5, equal_nan=True)

  # Empty coarsened output (dim < stride)
  small = rng.normal(size=(6, 3, 2)).astype(np.float32)
  got_small = _strided_block_nanmean(small, 1, 4)
  assert got_small.shape == (3, 0, 0)

  # Out-of-bounds outer slice must still raise IndexError (hoisted check preserved!)
  with pytest.raises(IndexError):
    _strided_block_nanmean(x, 4, 30)


def test_strided_block_oob_checks_not_falsely_eliminated():
  x = np.arange(16, dtype=np.float32)
  with pytest.raises(IndexError):
    _strided_block_oob_bad_offset(x)
  with pytest.raises(IndexError):
    _strided_block_oob_neg_offset(x)


def test_dominating_positive_dim_eliminates_inner_empty_reduce_checks():
  rng = np.random.default_rng(173)
  a = rng.integers(-100, 100, size=(64, 32), dtype=np.int32)
  b = rng.integers(-100, 100, size=(32, 48), dtype=np.int32)
  z = rng.integers(-100, 100, size=(48,), dtype=np.int32)

  sp = _bottleneck_min_max.specialize(a, b, z)
  ir_text = str(sp.ir)
  par_idx = ir_text.find("parallel[map]")
  assert par_idx != -1
  assert "check " not in ir_text[par_idx:]

  got = _bottleneck_min_max(a, b, z)
  ref = np.min(np.maximum(a, np.min(np.maximum(b, z[None, :]), axis=1)[None, :]), axis=1)
  np.testing.assert_array_equal(got, ref)

  # Zero-size reduction axis must still raise ValueError from the dominating check
  with pytest.raises(ValueError, match="zero-size array"):
    _bottleneck_min_max(a[:, :0], b[:0, :], z)
  with pytest.raises(ValueError, match="zero-size array"):
    _bottleneck_min_max(a, b[:, :0], z[:0])


# ---------------------------------------------------------------------------
# 3. Nested mixed-radix Euclidean divmod simplification & xarray coarsen
# ---------------------------------------------------------------------------


@par.jit
def _coarsen_exact_da(x):
  da = DataArray(x, ("time", "lat", "lon"), {}, None, ())
  return da.coarsen(lat=4, lon=3).mean().data


@par.jit
def _coarsen_trim_da(x):
  da = DataArray(x, ("time", "lat", "lon"), {}, None, ())
  return da.coarsen(lat=4, lon=3, boundary="trim").mean().data


def test_nested_mixed_radix_divmod_eliminated_in_coarsen():
  rng = np.random.default_rng(155)
  x = rng.normal(size=(12, 32, 24)).astype(np.float32)
  x[::2, ::5, ::3] = np.nan

  for fn in (_coarsen_exact_da, _coarsen_trim_da):
    sp = fn.specialize(x)
    ir_text = str(sp.ir)
    # Inside the inner reduction loop (after `for i_` of the innermost dim), zero floordiv!
    inner_pos = ir_text.find("for ")
    inner_pos = ir_text.find("for ", inner_pos + 1)
    assert inner_pos != -1
    assert " // " not in ir_text[inner_pos:]

    got = fn(x)
    ref = np.nanmean(x.reshape(12, 8, 4, 8, 3), axis=(2, 4))
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5, equal_nan=True)

  # Non-divisible shape: trim succeeds, exact raises ValueError
  x_odd = rng.normal(size=(8, 19, 17)).astype(np.float32)
  x_odd[0, 0, 0] = np.nan
  got_trim = _coarsen_trim_da(x_odd)
  ref_trim = np.nanmean(x_odd[:, :16, :15].reshape(8, 4, 4, 5, 3), axis=(2, 4))
  np.testing.assert_allclose(got_trim, ref_trim, rtol=1e-5, atol=1e-5, equal_nan=True)

  with pytest.raises(ValueError, match="not divisible"):
    _coarsen_exact_da(x_odd)

  # Tiny shape with trim -> 0 blocks
  x_tiny = rng.normal(size=(4, 2, 2)).astype(np.float32)
  assert _coarsen_trim_da(x_tiny).shape == (4, 0, 0)


# ---------------------------------------------------------------------------
# 4. IEEE-754 non-trapping-math bit-exactness
# ---------------------------------------------------------------------------


@par.jit
def _ieee754_edge_cases(a, b):
  q = a / b
  sel = np.where(b != 0.0, a / b, np.nan)
  return q, sel


def test_fno_trapping_math_preserves_ieee754_semantics():
  a = np.array([0.0, 1.0, -1.0, np.nan, np.inf, -0.0], dtype=np.float64)
  b = np.array([0.0, 0.0, 0.0, 2.0, 0.0, 1.0], dtype=np.float64)
  gq, gsel = _ieee754_edge_cases(a, b)
  with np.errstate(divide="ignore", invalid="ignore"):
    eq = a / b
    esel = np.where(b != 0.0, a / b, np.nan)
  np.testing.assert_array_equal(np.isnan(gq), np.isnan(eq))
  np.testing.assert_array_equal(gq[~np.isnan(eq)], eq[~np.isnan(eq)])
  np.testing.assert_array_equal(np.signbit(gq[5]), np.signbit(eq[5]))
  np.testing.assert_array_equal(np.isnan(gsel), np.isnan(esel))
  np.testing.assert_array_equal(gsel[~np.isnan(esel)], esel[~np.isnan(esel)])


# ---------------------------------------------------------------------------
# 5. Thread-pool stress tests (varying num_threads, back-to-back stages, fork)
# ---------------------------------------------------------------------------


def test_thread_pool_varying_threads_and_multistage_stress():
  rng = np.random.default_rng(2026)
  a = rng.integers(-500, 500, size=(256, 128), dtype=np.int32)
  b = rng.integers(-500, 500, size=(128, 192), dtype=np.int32)
  z = rng.integers(-500, 500, size=(192,), dtype=np.int32)
  ref = np.min(np.maximum(a, np.min(np.maximum(b, z[None, :]), axis=1)[None, :]), axis=1)

  for nt in (1, 2, 4, 8, 3, 6, 1, 4, 8, 2):
    with par.options(num_threads=nt):
      for _ in range(15):
        got = _bottleneck_min_max(a, b, z)
        np.testing.assert_array_equal(got, ref)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_cuda_simulate_bool_strided_and_coarsen(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(303)
  codes = rng.integers(-1, 4, size=512, dtype=np.int8)
  valid = codes >= 0
  x = rng.normal(size=(8, 16, 12)).astype(np.float32)
  x[::2, ::3, ::2] = np.nan

  with par.options(backend="cuda", device_threshold=1):
    got_b = _bool_and_eq(codes, valid, np.int8(1))
    got_s = _strided_block_nanmean(x, 1, 6)
    got_c = _coarsen_exact_da(x)

  np.testing.assert_array_equal(got_b, (codes == np.int8(1)) & valid)
  np.testing.assert_allclose(
    got_s, np.nanmean(x[1:6].reshape(5, 4, 4, 4, 3), axis=(2, 4)), rtol=1e-5, atol=1e-6, equal_nan=True
  )
  np.testing.assert_allclose(
    got_c, np.nanmean(x.reshape(8, 4, 4, 4, 3), axis=(2, 4)), rtol=1e-5, atol=1e-6, equal_nan=True
  )


@pytest.mark.skipif(sys.platform == "win32", reason="os.fork is POSIX-only")
def test_pthread_pool_after_fork_child():
  # Run in a fresh subprocess so os.fork() tests our pthread_atfork handler cleanly.
  script = (
    "import os, numpy as np, parakeet as par\n"
    "from tests.test_bool_simd_strided_bounds_and_threadpool import _bottleneck_min_max\n"
    "rng = np.random.default_rng(404)\n"
    "a = rng.integers(-100, 100, size=(128, 64), dtype=np.int32)\n"
    "b = rng.integers(-100, 100, size=(64, 96), dtype=np.int32)\n"
    "z = rng.integers(-100, 100, size=(96,), dtype=np.int32)\n"
    "ref = np.min(np.maximum(a, np.min(np.maximum(b, z[None, :]), axis=1)[None, :]), axis=1)\n"
    "with par.options(num_threads=4):\n"
    "  assert np.array_equal(_bottleneck_min_max(a, b, z), ref)\n"
    "pid = os.fork()\n"
    "if pid == 0:\n"
    "  with par.options(num_threads=4):\n"
    "    got = _bottleneck_min_max(a, b, z)\n"
    "  os._exit(0 if np.array_equal(got, ref) else 2)\n"
    "_, st = os.waitpid(pid, 0)\n"
    "assert os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0\n"
  )
  proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
  assert proc.returncode == 0, proc.stderr
