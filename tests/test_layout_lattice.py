"""Tests for the 4-state LayoutKey lattice (Issue #154):
- Packed(order) (C, F/A.T, dense 4D permutations with 0 runtime strides)
- UnitAxis(k) (pitched slices, reversed/broadcast outer axes with static stride[k]=1)
- Strided (fully discontiguous)
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.frontend.signature import classify_layout, describe_layout
from parakeet.syntax import ir


def test_classify_layout_lattice_states():
  # 0D / 1D / ND C-contiguous -> Packed((0, ..., r-1))
  assert classify_layout(np.array(3.0, dtype=np.float32)) == ("P", ())
  assert classify_layout(np.arange(8, dtype=np.float32)) == ("P", (0,))
  a2 = np.arange(24, dtype=np.float32).reshape(4, 6)
  assert classify_layout(a2) == ("P", (0, 1))
  assert describe_layout(classify_layout(a2), 2) == ""

  # Fortran / A.T -> Packed((r-1, ..., 0))
  assert classify_layout(a2.T) == ("P", (1, 0))
  assert classify_layout(np.asfortranarray(a2)) == ("P", (1, 0))
  assert describe_layout(classify_layout(a2.T), 2) == ", F"

  # Dense 4D permuted attention view (B, T, H, D) -> (B, H, T, D)
  q = np.arange(2 * 5 * 3 * 4, dtype=np.float32).reshape(2, 5, 3, 4).transpose(0, 2, 1, 3)
  assert classify_layout(q) == ("P", (0, 2, 1, 3))
  assert describe_layout(classify_layout(q), 4) == ", packed(0, 2, 1, 3)"

  # Pitched slices -> UnitAxis
  assert classify_layout(a2[:, :4]) == ("U", 1)
  assert describe_layout(classify_layout(a2[:, :4]), 2) == ", unit_axis=1"
  assert classify_layout(a2.T[:4, :]) == ("U", 0)
  assert describe_layout(classify_layout(a2.T[:4, :]), 2) == ", unit_axis=0"

  # Reversed outer axis & broadcast view with contiguous inner axis -> UnitAxis(1)
  assert classify_layout(a2[::-1, :]) == ("U", 1)
  bcast = np.broadcast_to(np.arange(6, dtype=np.float32), (4, 6))
  assert classify_layout(bcast) == ("U", 1)

  # Fully strided / reversed 1D -> Strided
  assert classify_layout(a2[::2, ::2]) == ("S",)
  assert classify_layout(np.arange(8, dtype=np.float32)[::2]) == ("S",)
  assert classify_layout(np.arange(8, dtype=np.float32)[::-1]) == ("S",)
  assert describe_layout(("S",), 2) == ", strided"

  # Size-1 axes & empty arrays stay canonical
  assert classify_layout(np.ones((1, 4), dtype=np.float32)) == ("P", (0, 1))
  assert classify_layout(np.ones((4, 1), dtype=np.float32).T) == ("P", (0, 1))
  assert classify_layout(np.zeros((0, 4), dtype=np.float32)) == ("P", (0, 1))
  assert classify_layout(np.zeros((4, 4), dtype=np.float32)[0:0, ::2]) == ("P", (0, 1))

  # High-rank (>4D) non-C/F permutation widens cleanly to UnitAxis instead of exploding cache keys
  a5 = np.arange(2 * 3 * 2 * 3 * 2, dtype=np.float32).reshape(2, 3, 2, 3, 2).transpose(0, 2, 1, 3, 4)
  assert classify_layout(a5) == ("U", 4)


def test_packed_transpose_and_permuted_zero_runtime_strides():
  @par.jit(backend="c")
  def mm(a, b):
    return a @ b

  rng = np.random.default_rng(42)
  a_raw = rng.standard_normal((16, 24)).astype(np.float32)
  b_raw = rng.standard_normal((20, 16)).astype(np.float32)
  # Pass A.T (24, 16) and B.T (16, 20) directly without copying
  got = mm(a_raw.T, b_raw.T)
  np.testing.assert_allclose(got, a_raw.T @ b_raw.T, rtol=1e-5, atol=1e-5)

  spec = mm.specializations[-1]
  arr_params = [p for p in spec.function.params if isinstance(p, ir.ArrayParam)]
  assert len(arr_params) == 2
  # Both Packed((1, 0)) inputs pass ZERO runtime strides!
  assert arr_params[0].strides is None and arr_params[0].stride_axes is None
  assert arr_params[1].strides is None and arr_params[1].stride_axes is None
  # Calling again with a different shape A2.T, B2.T reuses the exact same specialization!
  n_specs = len(mm.specializations)
  a2 = rng.standard_normal((10, 12)).astype(np.float32)
  b2 = rng.standard_normal((14, 10)).astype(np.float32)
  np.testing.assert_allclose(mm(a2.T, b2.T), a2.T @ b2.T, rtol=1e-5, atol=1e-5)
  assert len(mm.specializations) == n_specs

  # 4D dense permuted attention view (B, H, T, D)
  @par.jit(backend="c")
  def attn_scores(q, k):
    return np.einsum("bhtd,bhsd->bhts", q, k)

  q_base = rng.standard_normal((2, 8, 3, 16)).astype(np.float32)
  k_base = rng.standard_normal((2, 8, 3, 16)).astype(np.float32)
  q_view = q_base.transpose(0, 2, 1, 3)
  k_view = k_base.transpose(0, 2, 1, 3)
  got_s = attn_scores(q_view, k_view)
  np.testing.assert_allclose(got_s, np.einsum("bhtd,bhsd->bhts", q_view, k_view), rtol=1e-5, atol=1e-5)
  spec4 = attn_scores.specializations[-1]
  for p in spec4.function.params:
    if isinstance(p, ir.ArrayParam):
      assert p.strides is None and p.stride_axes is None


def test_unit_axis_pitched_reversed_broadcast_and_mutation():
  @par.jit(backend="c")
  def row_sum(x):
    return np.sum(x, axis=1)

  rng = np.random.default_rng(11)
  big = rng.standard_normal((12, 20)).astype(np.float32)
  sl = big[:, 3:15]  # UnitAxis(1)
  np.testing.assert_allclose(row_sum(sl), np.sum(sl, axis=1), rtol=1e-5, atol=1e-5)

  spec = row_sum.specializations[-1]
  p = next(p for p in spec.function.params if isinstance(p, ir.ArrayParam))
  assert p.stride_axes == (0,)
  assert p.strides is not None and len(p.strides) == 1

  # Reversed outer axis & broadcast view share the EXACT same UnitAxis(1) specialization!
  n_specs = len(row_sum.specializations)
  rev = big[::-1, :]
  bcast = np.broadcast_to(rng.standard_normal(20).astype(np.float32), (12, 20))
  np.testing.assert_allclose(row_sum(rev), np.sum(rev, axis=1), rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(row_sum(bcast), np.sum(bcast, axis=1), rtol=1e-5, atol=1e-5)
  assert len(row_sum.specializations) == n_specs

  # Column-major pitched slice (UnitAxis(0))
  sl_col = big.T[2:14, :]
  np.testing.assert_allclose(row_sum(sl_col), np.sum(sl_col, axis=1), rtol=1e-5, atol=1e-5)
  p0 = next(p for p in row_sum.specializations[-1].function.params if isinstance(p, ir.ArrayParam))
  assert p0.stride_axes == (1,)

  # In-place mutation on Fortran/Packed((1, 0)) and UnitAxis(1) views
  @par.jit(backend="c")
  def scale_inplace(x, s):
    x *= s

  f_arr = np.asfortranarray(big.copy())
  f_ref = f_arr.copy()
  scale_inplace(f_arr, np.float32(2.5))
  np.testing.assert_allclose(f_arr, f_ref * 2.5, rtol=1e-6, atol=1e-6)

  buf = big.copy()
  ref_buf = big.copy()
  scale_inplace(buf[:, 4:12], np.float32(3.0))
  ref_buf[:, 4:12] *= 3.0
  np.testing.assert_allclose(buf, ref_buf, rtol=1e-6, atol=1e-6)


def test_autodiff_and_view_return_with_layout_lattice():
  @par.jit(backend="c")
  def grad_mm(a, b):
    return par.grad(lambda x, y: np.sum((x @ y) ** 2))(a, b)

  rng = np.random.default_rng(99)
  a = rng.standard_normal((12, 8)).astype(np.float32)
  b = rng.standard_normal((10, 12)).astype(np.float32)
  ga_f = grad_mm(a.T, b.T)
  ga_c = grad_mm(np.ascontiguousarray(a.T), np.ascontiguousarray(b.T))
  np.testing.assert_allclose(ga_f, ga_c, rtol=1e-4, atol=1e-4)

  # Pitched slice input into grad
  sl = rng.standard_normal((10, 16)).astype(np.float32)[:, :12]
  ga_u = grad_mm(sl, b.T)
  ga_uc = grad_mm(np.ascontiguousarray(sl), np.ascontiguousarray(b.T))
  np.testing.assert_allclose(ga_u, ga_uc, rtol=1e-4, atol=1e-4)

  # Returning views of Packed((1, 0)) and UnitAxis(1) inputs
  @par.jit(backend="c")
  def ident(x):
    return x

  np.testing.assert_array_equal(ident(a.T), a.T)
  np.testing.assert_array_equal(ident(sl), sl)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX C++ toolchain")
def test_cuda_simulator_with_packed_transpose_and_unit_axis(tmp_path):
  code = """
import numpy as np
import parakeet as par

par.config.device_threshold = 1
par.config.device_fallback = "error"

@par.jit(backend="cuda")
def mm(a, b):
  return a @ b

@par.jit(backend="cuda")
def row_sum(x):
  return np.sum(x, axis=1)

rng = np.random.default_rng(5)
a = rng.standard_normal((32, 48)).astype(np.float32)
b = rng.standard_normal((40, 32)).astype(np.float32)
np.testing.assert_allclose(np.asarray(mm(a.T, b.T)), a.T @ b.T, rtol=1e-4, atol=1e-4)

big = rng.standard_normal((32, 64)).astype(np.float32)
sl = big[:, 8:40]
np.testing.assert_allclose(np.asarray(row_sum(sl)), np.sum(sl, axis=1), rtol=1e-4, atol=1e-4)
print("OK")
"""
  script = tmp_path / "sim_layout.py"
  script.write_text(code)
  env = os.environ.copy()
  env["PARAKEET_CUDA_SIMULATE"] = "1"
  proc = subprocess.run(
    [sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=300, check=False
  )
  assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
  assert "OK" in proc.stdout
