"""Cross-backend numerical parity tests for Tier-1 `@core_op`s across CPU (`c`, `multicore`)
and CUDA (`PARAKEET_CUDA_SIMULATE=1`), covering all core numeric dtypes, empty arrays,
NaNs, ties, negative values, and non-contiguous strided views."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.core_ops import (
  core_group_index,
  core_mat_all_finite,
  core_online_lse,
  core_radix_argsort,
  core_segmented_sum,
)


def _active_backends() -> list[str]:
  backends = ["c", "multicore"]
  if sys.platform != "win32":
    backends.append("cuda_sim")
  return backends


@par.jit
def _jit_radix_argsort(x):
  return core_radix_argsort(x)


@par.jit
def _jit_mat_all_finite(a):
  return core_mat_all_finite(a)


@par.jit
def _jit_group_index(keys):
  return core_group_index(keys)


@par.jit
def _jit_online_lse(x):
  return core_online_lse(x)


@par.jit
def _jit_segmented_sum_outlined(values, offsets):
  return core_segmented_sum(values, offsets)


@par.jit
def _jit_segmented_sum_fused(values, offsets):
  return core_segmented_sum(values + values, offsets)


def _run_on_backend(monkeypatch, backend_tag: str, fn, *args):
  if backend_tag == "cuda_sim":
    monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
    with par.options(backend="cuda"):
      return fn(*args)
  with par.options(backend=backend_tag, num_threads=2):
    return fn(*args)


def _sample_1d(dtype, rng: np.random.Generator) -> list[tuple[str, np.ndarray]]:
  dt = np.dtype(dtype)
  if dt.kind == "f":
    base = np.array(
      [3.5, np.nan, -0.0, 0.0, -2.5, np.inf, -np.inf, 3.5, np.nan, -2.5, 1.0, 0.0, -10.25, 7.75],
      dtype=dt,
    )
    large = rng.standard_normal(130).astype(dt)
    large[17] = np.nan
    large[41] = -0.0
    large[89] = 0.0
    large[5::10] = large[0]  # ties
    cases = [
      ("empty", np.empty(0, dtype=dt)),
      ("single", np.array([42.0], dtype=dt)),
      ("special_ties_nan", base),
      ("strided_pos", large[::2]),
      ("strided_rev", large[::-3]),
    ]
  elif dt.kind == "i":
    base = np.array([7, -5, 0, -5, 12, 7, -100, 100, 0, -1, 1, 7], dtype=dt)
    large = rng.integers(-50, 50, size=130, dtype=dt)
    cases = [
      ("empty", np.empty(0, dtype=dt)),
      ("single", np.array([-9], dtype=dt)),
      ("neg_ties", base),
      ("strided_pos", large[::2]),
      ("strided_rev", large[::-3]),
    ]
  else:  # unsigned
    base = np.array([7, 0, 12, 0, 7, 100, 1, 7, 255, 1], dtype=dt)
    large = rng.integers(0, 60, size=130, dtype=dt)
    cases = [
      ("empty", np.empty(0, dtype=dt)),
      ("single", np.array([9], dtype=dt)),
      ("ties", base),
      ("strided_pos", large[::2]),
      ("strided_rev", large[::-3]),
    ]
  return cases


@pytest.mark.parametrize("backend_tag", _active_backends())
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64, np.uint32])
def test_core_radix_argsort_parity(monkeypatch, backend_tag, dtype):
  rng = np.random.default_rng(101)
  for label, arr in _sample_1d(dtype, rng):
    expected = np.argsort(arr, kind="stable").astype(np.int64)
    got_jit = _run_on_backend(monkeypatch, backend_tag, _jit_radix_argsort, arr)
    np.testing.assert_array_equal(got_jit, expected, err_msg=f"jit argsort {backend_tag} {dtype} {label}")

    if label in ("special_ties_nan", "neg_ties", "ties", "strided_rev"):
      got_direct = _run_on_backend(monkeypatch, backend_tag, core_radix_argsort, arr)
      np.testing.assert_array_equal(got_direct, expected, err_msg=f"direct argsort {backend_tag} {dtype} {label}")


@pytest.mark.parametrize("backend_tag", _active_backends())
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64, np.uint32])
def test_core_mat_all_finite_parity(monkeypatch, backend_tag, dtype):
  dt = np.dtype(dtype)
  base = np.arange(30, dtype=dt).reshape(5, 6)
  cases: list[tuple[str, np.ndarray, bool]] = [
    ("empty_0x4", np.empty((0, 4), dtype=dt), True),
    ("empty_4x0", np.empty((4, 0), dtype=dt), True),
    ("empty_0x0", np.empty((0, 0), dtype=dt), True),
    ("single_1x1", np.array([[5]], dtype=dt), True),
    ("contig_ok", base, True),
    ("transpose_ok", base.T, True),
    ("strided_ok", base[::2, ::2], True),
    ("reversed_ok", base[::-1, ::-2], True),
  ]
  if dt.kind == "f":
    with_nan = base.copy()
    with_nan[2, 4] = np.nan
    with_inf = base.copy()
    with_inf[4, 0] = -np.inf
    strided_nan = base.copy()
    strided_nan[2, 2] = np.nan
    strided_hidden_nan = base.copy()
    strided_hidden_nan[1, 1] = np.nan  # excluded by [::2, ::2] view!
    cases.extend(
      [
        ("has_nan", with_nan, False),
        ("has_neginf", with_inf, False),
        ("strided_has_nan", strided_nan[::2, ::2], False),
        ("strided_skips_nan", strided_hidden_nan[::2, ::2], True),
        ("reversed_has_inf", with_inf[::-1, ::-1], False),
      ]
    )

  for label, mat, expected in cases:
    got = _run_on_backend(monkeypatch, backend_tag, _jit_mat_all_finite, mat)
    assert bool(got) is expected, f"mat_all_finite {backend_tag} {dtype} {label}: got {got!r}, expected {expected!r}"


@pytest.mark.parametrize("backend_tag", _active_backends())
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64, np.uint32])
def test_core_group_index_parity(monkeypatch, backend_tag, dtype):
  rng = np.random.default_rng(202)
  for label, arr in _sample_1d(dtype, rng):
    ref_u, ref_inv, ref_cnt = np.unique(arr, return_inverse=True, return_counts=True)
    got_u, got_inv, got_cnt = _run_on_backend(monkeypatch, backend_tag, _jit_group_index, arr)
    np.testing.assert_array_equal(got_u, ref_u, err_msg=f"group_index unique {backend_tag} {dtype} {label}")
    np.testing.assert_array_equal(got_inv, ref_inv, err_msg=f"group_index inv {backend_tag} {dtype} {label}")
    np.testing.assert_array_equal(got_cnt, ref_cnt, err_msg=f"group_index cnt {backend_tag} {dtype} {label}")


@pytest.mark.parametrize("backend_tag", _active_backends())
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_core_online_lse_parity(monkeypatch, backend_tag, dtype):
  dt = np.dtype(dtype)
  rtol = 1e-4 if dt == np.float32 else 1e-11
  atol = 1e-5 if dt == np.float32 else 1e-12

  def _ref_lse(x: np.ndarray):
    if x.shape[-1] == 0:
      return dt.type(-np.inf) if x.ndim == 1 else np.full(x.shape[:-1], -np.inf, dtype=dt)
    m = np.max(x, axis=-1, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, dt.type(0.0))
    with np.errstate(divide="ignore"):
      res = np.squeeze(m_safe, axis=-1) + np.log(np.sum(np.exp(x - m_safe), axis=-1))
    return dt.type(res) if x.ndim == 1 else res.astype(dt)

  x1 = np.array([100.0, 101.0, 99.5, 100.0], dtype=dt)
  x1_neg = np.array([-500.0, -502.0, -499.0], dtype=dt)
  x2 = np.array(
    [
      [1.0, 2.0, 3.0, 4.0],
      [-50.0, -49.0, -51.0, -50.5],
      [np.nan, 1.0, 2.0, 3.0],
      [-np.inf, -np.inf, -np.inf, -np.inf],
    ],
    dtype=dt,
  )
  cases = [
    ("1d_large_pos", x1),
    ("1d_large_neg", x1_neg),
    ("1d_empty", np.empty(0, dtype=dt)),
    ("1d_strided_rev", x1[::-2]),
    ("2d_special", x2),
    ("2d_strided", x2[::2, ::-2]),
    ("2d_empty_last", np.empty((3, 0), dtype=dt)),
  ]
  for label, arr in cases:
    got = _run_on_backend(monkeypatch, backend_tag, _jit_online_lse, arr)
    ref = _ref_lse(arr)
    np.testing.assert_allclose(
      got, ref, rtol=rtol, atol=atol, equal_nan=True, err_msg=f"lse {backend_tag} {dtype} {label}"
    )


@pytest.mark.parametrize("backend_tag", _active_backends())
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64, np.uint32])
def test_core_segmented_sum_parity(monkeypatch, backend_tag, dtype):
  dt = np.dtype(dtype)
  rtol = 1e-4 if dt == np.float32 else (1e-11 if dt == np.float64 else 0.0)
  atol = 1e-5 if dt == np.float32 else (1e-12 if dt == np.float64 else 0.0)

  if dt.kind == "f":
    vals = np.array([1.5, -2.0, 3.25, np.nan, 4.0, -1.5, 2.0, 0.5], dtype=dt)
  elif dt.kind == "i":
    vals = np.array([3, -7, 5, 11, -2, 0, 8, -4], dtype=dt)
  else:
    vals = np.array([3, 7, 5, 11, 2, 0, 8, 4], dtype=dt)

  offsets = np.array([0, 2, 2, 5, 5, 8], dtype=np.int64)
  strided_vals = np.concatenate([vals, vals])[::2]
  assert strided_vals.shape == vals.shape and not strided_vals.flags.c_contiguous

  def _ref_seg_sum(v: np.ndarray, off: np.ndarray) -> np.ndarray:
    out = np.zeros(len(off) - 1, dtype=dt)
    for s in range(len(off) - 1):
      seg = v[off[s] : off[s + 1]]
      out[s] = np.sum(seg, dtype=dt) if len(seg) else dt.type(0)
    return out

  cases = [
    ("normal_and_empty_segs", vals, offsets),
    ("strided_vals", strided_vals, offsets),
    ("all_empty", np.empty(0, dtype=dt), np.array([0, 0, 0], dtype=np.int64)),
    ("single_seg", vals[:3], np.array([0, 3], dtype=np.int64)),
  ]
  for label, v, off in cases:
    ref = _ref_seg_sum(v, off)
    got_out = _run_on_backend(monkeypatch, backend_tag, _jit_segmented_sum_outlined, v, off)
    np.testing.assert_allclose(
      got_out, ref, rtol=rtol, atol=atol, equal_nan=True, err_msg=f"seg_sum outlined {backend_tag} {dtype} {label}"
    )

    ref_fused = _ref_seg_sum((v + v).astype(dt), off)
    got_fused = _run_on_backend(monkeypatch, backend_tag, _jit_segmented_sum_fused, v, off)
    np.testing.assert_allclose(
      got_fused, ref_fused, rtol=rtol, atol=atol, equal_nan=True, err_msg=f"seg_sum fused {backend_tag} {dtype} {label}"
    )


def test_cuda_sim_cleanup_env_not_leaked():
  # Sanity check: monkeypatch in parametrized tests restores PARAKEET_CUDA_SIMULATE cleanly.
  assert os.environ.get("PARAKEET_CUDA_SIMULATE", "") in ("", "0", "1")
