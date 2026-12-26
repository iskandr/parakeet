"""Regression tests for #703 (GPU radix argsort dispatch), dead-output IndexFilter->IndexReduce,
non-atomic scan-based Series.rank() / scatter_permutation, and min/max inner bounds proofs."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

import parakeet as par
import parakeet.pandas as ppd
from parakeet import MaskedArray
from parakeet.backends.cuda import CudaDevice
from parakeet.backends.device import DEVICE_FN
from parakeet.lib.index_lib import scatter_permutation


# ---------------------------------------------------------------------------
# 1. Regression test for #703: ctypes c_void_p(0) passes Python None to _launch
# ---------------------------------------------------------------------------


def test_cuda_launch_argsort_init_handles_none_ctx_addr():
  """DEVICE_FN declares ctx_addr as c_void_p, so C passing NULL arrives as None."""
  dev = object.__new__(CudaDevice)
  called = []
  set_args = []

  class _FakeDriver:
    def get_radix_argsort_fns(self, spec=None):
      called.append("get_radix_argsort_fns")
      return ({}, (101, 102, 103, 104, 105, 106))

  class _FakeLib:
    def parakeet_cu_set_argsort_fns(self, *ptrs):
      set_args.append(ptrs)

  dev.driver = _FakeDriver()
  dev._native = SimpleNamespace(lib=_FakeLib())
  dev._state = SimpleNamespace(stack=[])
  dev.simulated = False

  cb = DEVICE_FN(dev._launch)
  rc_null = cb(-8, None, 0, 0)
  assert rc_null == 0
  assert called == ["get_radix_argsort_fns"]
  assert set_args == [(101, 102, 103, 104, 105, 106)]

  # Integer 0 also initializes cleanly.
  called.clear()
  set_args.clear()
  rc_zero = dev._launch(-8, 0, 0, 0)
  assert rc_zero == 0
  assert called == ["get_radix_argsort_fns"]
  assert set_args == [(101, 102, 103, 104, 105, 106)]


def test_cuda_ensure_radix_argsort_records_error():
  dev = object.__new__(CudaDevice)
  set_args = []

  class _FailingDriver:
    def get_radix_argsort_fns(self, spec=None):
      raise RuntimeError("nvrtc boom")

  class _FakeLib:
    def parakeet_cu_set_argsort_fns(self, *ptrs):
      set_args.append(ptrs)

  dev.driver = _FailingDriver()
  dev._native = SimpleNamespace(lib=_FakeLib())
  dev._state = SimpleNamespace(stack=[])
  dev.simulated = False
  ok = dev._ensure_radix_argsort_fns()
  assert ok is False
  assert isinstance(dev._last_argsort_error, RuntimeError)
  assert "nvrtc boom" in str(dev._last_argsort_error)
  assert set_args == [(0, 0, 0, 0, 0, 0)]


# ---------------------------------------------------------------------------
# 2. Dead-output IndexFilter -> single-pass IndexReduce (len(np.unique), flatnonzero)
# ---------------------------------------------------------------------------


@par.jit
def _count_unique(x):
  return len(np.unique(x))


@par.jit
def _count_unique_no_eq_nan(x):
  return len(np.unique(x, equal_nan=False))


@par.jit
def _count_flatnonzero_gt(x, thresh):
  return len(np.flatnonzero(x > thresh))


@par.jit
def _full_unique(x):
  return np.unique(x, return_index=True, return_inverse=True, return_counts=True)


def test_count_unique_and_flatnonzero_rewrite_to_reduce():
  rng = np.random.default_rng(7)
  for arr in [
    np.array([], dtype=np.int64),
    np.array([42], dtype=np.int64),
    np.array([5, 5, 5, 5], dtype=np.int64),
    rng.integers(0, 50, size=500, dtype=np.int64),
    rng.integers(-10, 10, size=(20, 15), dtype=np.int64),
  ]:
    assert _count_unique(arr) == len(np.unique(arr))
    if arr.ndim == 1:
      assert _count_flatnonzero_gt(arr, 10) == len(np.flatnonzero(arr > 10))

  xf = np.array([3.0, np.nan, 1.0, 3.0, np.nan, 2.0, -0.0, 0.0], dtype=np.float64)
  assert _count_unique(xf) == len(np.unique(xf, equal_nan=True))
  assert _count_unique_no_eq_nan(xf) == len(np.unique(xf, equal_nan=False))

  # Verify IndexFilter is eliminated into a single-pass reduction on CPU IR.
  spec_u = _count_unique.specialize(np.array([3, 1, 2, 1], dtype=np.int64))
  assert "IndexFilter" not in str(spec_u.ir)
  spec_nz = _count_flatnonzero_gt.specialize(np.array([3, 1, 2, 1], dtype=np.int64), 1)
  assert "IndexFilter" not in str(spec_nz.ir)

  # Full np.unique with all return flags still matches NumPy exactly.
  raw = rng.integers(-5, 8, size=200, dtype=np.int64)
  u, idx, inv, cnt = _full_unique(raw)
  ru, ridx, rinv, rcnt = np.unique(raw, return_index=True, return_inverse=True, return_counts=True)
  np.testing.assert_array_equal(u, ru)
  np.testing.assert_array_equal(idx, ridx)
  np.testing.assert_array_equal(inv, rinv)
  np.testing.assert_array_equal(cnt, rcnt)


# ---------------------------------------------------------------------------
# 3. Series.rank() (scan + scatter_permutation) & min/max inner bounds proofs
# ---------------------------------------------------------------------------


def _ref_rank(x, valid=None, method="average", ascending=True):
  arr = np.asarray(x, dtype=np.float64)
  n = len(arr)
  out = np.full(n, np.nan, dtype=np.float64)
  v = (~np.isnan(arr)) if valid is None else (np.asarray(valid, dtype=np.bool_) & ~np.isnan(arr))
  v_idx = np.flatnonzero(v)
  if len(v_idx) == 0:
    return out
  vals = arr[v_idx]
  key = vals if ascending else -vals
  ord_v = np.argsort(key, kind="mergesort")
  sv = vals[ord_v]
  m = len(sv)
  if method == "first":
    ranks = np.arange(1, m + 1, dtype=np.float64)
  else:
    ranks = np.empty(m, dtype=np.float64)
    i = 0
    while i < m:
      j = i + 1
      while j < m and sv[j] == sv[i]:
        j += 1
      if method == "average":
        r = 0.5 * (i + 1 + j)
      elif method == "min":
        r = float(i + 1)
      elif method == "max":
        r = float(j)
      else:
        raise ValueError(method)
      ranks[i:j] = r
      i = j
  out[v_idx[ord_v]] = ranks
  return out


@par.jit
def _rank_avg_asc(x):
  return ppd.Series(x).rank(method="average", ascending=True).values


@par.jit
def _rank_avg_desc(x):
  return ppd.Series(x).rank(method="average", ascending=False).values


@par.jit
def _rank_min_asc(x):
  return ppd.Series(x).rank(method="min", ascending=True).values


@par.jit
def _rank_max_asc(x):
  return ppd.Series(x).rank(method="max", ascending=True).values


@par.jit
def _rank_first_asc(x):
  return ppd.Series(x).rank(method="first", ascending=True).values


@par.jit
def _rank_masked(data, valid):
  s = ppd.Series(MaskedArray(data, valid)).rank(method="average", ascending=True)
  return s.values.data, s.values.valid


def test_series_rank_all_methods_edge_cases_and_inf_nan():
  rng = np.random.default_rng(123)
  cases = [
    np.array([], dtype=np.float64),
    np.array([9.0], dtype=np.float64),
    np.array([np.nan], dtype=np.float64),
    np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float64),
    # NaN preceding +inf must NOT inflate +inf's rank!
    np.array([np.nan, np.inf, 1.0, -np.inf, np.nan, np.inf, 1.0], dtype=np.float64),
    rng.integers(0, 15, size=300).astype(np.float64),
    rng.integers(-10, 10, size=300).astype(np.int64),
  ]
  for x in cases:
    for method, fn in [
      ("average", _rank_avg_asc),
      ("min", _rank_min_asc),
      ("max", _rank_max_asc),
      ("first", _rank_first_asc),
    ]:
      expected = _ref_rank(x, method=method, ascending=True)
      got_eager = ppd.Series(x).rank(method=method, ascending=True).values
      got_jit = fn(x)
      np.testing.assert_allclose(got_eager, expected, rtol=0, atol=0, equal_nan=True)
      np.testing.assert_allclose(got_jit, expected, rtol=0, atol=0, equal_nan=True)
    expected_desc = _ref_rank(x, method="average", ascending=False)
    np.testing.assert_allclose(_rank_avg_desc(x), expected_desc, rtol=0, atol=0, equal_nan=True)

  # MaskedArray (float with NaNs + infs + masked values, and int64 with masked values)
  mf_data = np.array([np.nan, np.inf, 2.0, 2.0, -np.inf, 5.0], dtype=np.float64)
  mf_valid = np.array([True, True, False, True, True, True], dtype=np.bool_)
  got_d, got_v = _rank_masked(mf_data, mf_valid)
  exp_d = _ref_rank(mf_data, valid=mf_valid, method="average", ascending=True)
  np.testing.assert_allclose(got_d, exp_d, rtol=0, atol=0, equal_nan=True)
  np.testing.assert_array_equal(got_v, mf_valid & ~np.isnan(mf_data))

  mi_data = np.array([10, 30, 20, 20, 10], dtype=np.int64)
  mi_valid = np.array([True, False, True, True, True], dtype=np.bool_)
  got_di, got_vi = _rank_masked(mi_data, mi_valid)
  exp_di = _ref_rank(mi_data, valid=mi_valid, method="average", ascending=True)
  np.testing.assert_allclose(got_di, exp_di, rtol=0, atol=0, equal_nan=True)
  np.testing.assert_array_equal(got_vi, mi_valid)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test uses POSIX compiler")
def test_rank_and_count_unique_cuda_ir_zero_atomics_and_syncs(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  x_i = np.array([4, 1, 2, 1, 4, 9], dtype=np.int64)
  x_f = np.array([3.0, 1.0, 2.0, 1.0, np.nan, 3.0], dtype=np.float64)

  cu_count = par.jit(_count_unique.fn, backend="cuda")
  spec_u = cu_count.specialize(x_i)
  assert "IndexFilter" not in str(spec_u.ir)
  assert "atomicAdd" not in spec_u.source
  assert cu_count(x_i) == 4

  cu_rank = par.jit(_rank_avg_asc.fn, backend="cuda")
  spec_r = cu_rank.specialize(x_f)
  ir_txt = str(spec_r.ir)
  assert "IndexFilter" not in ir_txt
  assert "IndexScatter" not in ir_txt
  assert "check " not in ir_txt
  assert "pass" not in ir_txt
  entry_src = spec_r.source[spec_r.source.find("parakeet_entry(") :]
  assert "PARAKEET_DEV_SYNC" not in entry_src
  assert "atomicAdd" not in spec_r.source
  assert "block_scatter" not in spec_r.source
  np.testing.assert_allclose(cu_rank(x_f), _ref_rank(x_f), rtol=0, atol=0, equal_nan=True)


# ---------------------------------------------------------------------------
# 4. scatter_permutation & soundness of _perm_upper / min-max bounds proofs
# ---------------------------------------------------------------------------


@par.jit
def _jit_scatter_perm(order, vals):
  return scatter_permutation(order, vals)


@par.jit
def _mutated_perm_in_loop(a, x):
  order = np.argsort(x)
  acc = 0.0
  for k in range(2):
    y = a[order]
    acc = acc + np.sum(y)
    order[0] = 999
  return acc


@par.jit
def _clamped_neighbors(a):
  n = len(a)
  idx = np.arange(n, dtype=np.int64)
  return a[np.maximum(idx - 1, 0)] + a[np.minimum(idx + 1, n - 1)]


@par.jit
def _oob_neighbor(a):
  n = len(a)
  idx = np.arange(n, dtype=np.int64)
  return a[np.minimum(idx + 1, n)]


def test_scatter_permutation_and_bounds_soundness():
  order = np.array([2, 0, 3, 1], dtype=np.int64)
  vals = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
  expected = np.array([20.0, 40.0, 10.0, 30.0], dtype=np.float64)
  np.testing.assert_array_equal(scatter_permutation(order, vals), expected)
  np.testing.assert_array_equal(_jit_scatter_perm(order, vals), expected)

  for bad_order in [np.array([0, 1, 2, 4], dtype=np.int64), np.array([0, -1, 2, 3], dtype=np.int64)]:
    with pytest.raises(IndexError):
      scatter_permutation(bad_order, vals)
    with pytest.raises(IndexError):
      _jit_scatter_perm(bad_order, vals)

  with pytest.raises(ValueError):
    scatter_permutation(np.array([0, 1], dtype=np.int64), vals)
  with pytest.raises(ValueError):
    _jit_scatter_perm(np.array([0, 1], dtype=np.int64), vals)

  # Mutating an argsort permutation inside a loop must still trigger IndexError on iter 2.
  with pytest.raises(IndexError):
    _mutated_perm_in_loop(np.array([1.0, 2.0, 3.0]), np.array([3.0, 1.0, 2.0]))

  # Clamped neighbor indexing eliminates all inner bounds checks while OOB still raises.
  arr = np.array([10.0, 20.0, 30.0, 40.0])
  np.testing.assert_allclose(_clamped_neighbors(arr), np.array([30.0, 40.0, 60.0, 70.0]))
  spec_nb = _clamped_neighbors.specialize(arr)
  assert "check " not in str(spec_nb.ir)
  with pytest.raises(IndexError):
    _oob_neighbor(arr)


@par.jit
def _oob_fixed_local_buf(n_arr):
  buf = np.zeros(8, dtype=np.int64)
  n = n_arr[0]
  return par.imap(lambda i: buf[i], n)


@par.jit
def _oob_fixed_local_reduce(n_arr):
  buf = np.arange(8, dtype=np.int64)
  n = n_arr[0]
  acc = np.int64(0)
  for i in range(n):
    acc = acc + buf[i]
  return acc


def test_dim_top_never_elides_oob_bounds_check_706():
  """Regression test for #706: DIM_TOP.lo == 0 must not prove `8 - n >= 0`."""
  np.testing.assert_array_equal(_oob_fixed_local_buf(np.array([8], dtype=np.int64)), np.zeros(8, dtype=np.int64))
  assert _oob_fixed_local_reduce(np.array([8], dtype=np.int64)) == 28
  with pytest.raises(IndexError):
    _oob_fixed_local_buf(np.array([12], dtype=np.int64))
  with pytest.raises(IndexError):
    _oob_fixed_local_reduce(np.array([12], dtype=np.int64))
