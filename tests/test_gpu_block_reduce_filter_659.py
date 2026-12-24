"""Tests for GPU BlockReducePlan, BlockFilterPlan, and unsigned LUT bounds-check elimination (#659)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
import parakeet.pandas as ppd

_SKIP_WIN32_SIM = pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires a POSIX C++ toolchain")


def _cuda_opts():
  return par.options(backend="cuda", device_threshold=1, device_fallback="error")


@pytest.fixture(autouse=True)
def _enable_cuda_sim(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")


def _all_cuda_kernels(jfn):
  kernels = []
  for spec in jfn.specializations:
    for k in spec.module.kernels:
      if k.device is not None:
        kernels.append(k.device)
  return kernels


# ---------------------------------------------------------------------------
# 1. BlockReducePlan tests
# ---------------------------------------------------------------------------


@par.jit
def _sum_1d(x):
  return np.sum(x)


@par.jit
def _prod_1d(x):
  return np.prod(x)


@par.jit
def _min_1d(x):
  return np.min(x)


@par.jit
def _max_1d(x):
  return np.max(x)


@par.jit
def _any_1d(x):
  return np.any(x)


@par.jit
def _all_1d(x):
  return np.all(x)


@par.jit
def _argmin_1d(x):
  return np.argmin(x)


@par.jit
def _argmax_1d(x):
  return np.argmax(x)


@par.jit
def _multi_fold_sum_max(a, b):
  return float(np.sum(a * b)), float(np.max(a - b))


@par.jit
def _sum_2d(x):
  return np.sum(x)


@par.jit
def _filtered_sum(x, thresh):
  total = 0.0
  for i in range(len(x)):
    if x[i] > thresh:
      total += x[i]
  return total


@par.jit
def _filtered_min(x, thresh):
  return np.min(x[x > thresh])


@par.jit
def _affine_reduce(a, b):
  def combine(left, right):
    la, lb = left
    ra, rb = right
    return (ra * la, ra * lb + rb)

  return par.fold(lambda i: (a[i], b[i]), combine, np.arange(len(a)))


@par.jit
def _welford_reduce(x):
  def combine(left, right):
    c1, m1, s1 = left
    c2, m2, s2 = right
    c = c1 + c2
    delta = m2 - m1
    m = m1 + delta * (c2 / c)
    s = s1 + s2 + delta * delta * (c1 * c2 / c)
    return (c, m, s)

  return par.fold(lambda xi: (1.0, xi, 0.0), combine, x)


@par.jit
def _custom_xor_reduce(x):
  return par.reduce(lambda a, b: a ^ b, x)


@par.jit
def _first_elem_reduce(x):
  return par.reduce(lambda a, b: a, x)


@par.jit
def _last_elem_reduce(x):
  return par.reduce(lambda a, b: b, x)


@par.jit
def _checked_gather_sum(data, idx):
  total = 0.0
  for i in range(len(idx)):
    total += data[idx[i]]
  return total


@_SKIP_WIN32_SIM
@pytest.mark.parametrize("n", [0, 1, 17, 255, 256, 257, 1025])
def test_block_reduce_builtins_sizes(n):
  rng = np.random.default_rng(100 + n)
  x = rng.uniform(-2.0, 2.0, size=n).astype(np.float64)
  with _cuda_opts():
    assert np.isclose(float(_sum_1d(x)), float(np.sum(x)), rtol=1e-12, atol=1e-12)
    if n > 0:
      if n > 1:
        assert any(k.loop.block_reduce is not None for k in _all_cuda_kernels(_sum_1d))
      assert np.isclose(float(_min_1d(x)), float(np.min(x)))
      assert np.isclose(float(_max_1d(x)), float(np.max(x)))
      if n > 1:
        assert any(k.loop.block_reduce is not None for k in _all_cuda_kernels(_min_1d))
    else:
      with pytest.raises(ValueError):
        _min_1d(x)
      with pytest.raises(ValueError):
        _max_1d(x)

  x_small = rng.uniform(0.95, 1.05, size=min(n, 64)).astype(np.float64)
  with _cuda_opts():
    assert np.isclose(float(_prod_1d(x_small)), float(np.prod(x_small)), rtol=1e-11, atol=1e-12)

  b = rng.integers(0, 2, size=n).astype(np.bool_)
  with _cuda_opts():
    assert bool(_any_1d(b)) == bool(np.any(b))
    assert bool(_all_1d(b)) == bool(np.all(b))


@_SKIP_WIN32_SIM
@pytest.mark.parametrize(
  "dtype",
  [
    np.bool_,
    np.int8,
    np.uint8,
    np.int16,
    np.uint16,
    np.int32,
    np.uint32,
    np.int64,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
  ],
)
def test_block_reduce_all_dtypes(dtype):
  n = 300
  if dtype is np.bool_:
    arr = np.zeros(n, dtype=np.bool_)
    arr[257] = True
  elif np.issubdtype(dtype, np.integer):
    arr = np.ones(n, dtype=dtype)
  else:
    arr = np.full(n, 0.25, dtype=dtype)
  with _cuda_opts():
    if dtype is np.bool_:
      assert bool(_any_1d(arr)) is True
      assert bool(_all_1d(arr)) is False
      assert int(_sum_1d(arr)) == 1
    else:
      got = _sum_1d(arr)
      exp = np.sum(arr)
      if np.issubdtype(dtype, np.floating):
        assert np.isclose(float(got), float(exp), rtol=1e-3, atol=1e-3)
      else:
        assert int(got) == int(exp)


@_SKIP_WIN32_SIM
def test_block_reduce_argmin_argmax_ties_and_nans():
  x = np.full(2049, 5.0, dtype=np.float64)
  # Ties across distinct blocks and lanes: earliest index MUST win!
  x[256] = 1.0
  x[1024] = 1.0
  x[2048] = 1.0
  x[300] = 9.0
  x[1500] = 9.0
  with _cuda_opts():
    assert int(_argmin_1d(x)) == 256
    assert int(_argmax_1d(x)) == 300
    assert any(k.loop.block_reduce is not None for k in _all_cuda_kernels(_argmin_1d))

  # First NaN must win for float argmin/argmax (matching NumPy)
  x_nan = x.copy()
  x_nan[513] = np.nan
  x_nan[1200] = np.nan
  with _cuda_opts():
    assert int(_argmin_1d(x_nan)) == 513
    assert int(_argmax_1d(x_nan)) == 513


@_SKIP_WIN32_SIM
def test_block_reduce_multi_fold_and_2d():
  rng = np.random.default_rng(7)
  a = rng.standard_normal(1025)
  b = rng.standard_normal(1025)
  mat = rng.standard_normal((37, 41))
  with _cuda_opts():
    s, m = _multi_fold_sum_max(a, b)
    assert np.isclose(s, float(np.sum(a * b)), rtol=1e-12)
    assert np.isclose(m, float(np.max(a - b)), rtol=1e-12)
    assert any(k.loop.block_reduce is not None for k in _all_cuda_kernels(_multi_fold_sum_max))

    s2 = float(_sum_2d(mat))
    assert np.isclose(s2, float(np.sum(mat)), rtol=1e-12)
    assert any(k.loop.block_reduce is not None for k in _all_cuda_kernels(_sum_2d))


@_SKIP_WIN32_SIM
def test_block_reduce_custom_commutative_and_noncommutative_monoids():
  rng = np.random.default_rng(19)
  # Commutative multi-field Welford monoid
  x = rng.standard_normal(600)
  with _cuda_opts():
    c, m, s = _welford_reduce(x)
    assert np.isclose(c, 600.0)
    assert np.isclose(m, float(np.mean(x)), rtol=1e-12)
    assert np.isclose(s, float(np.sum((x - np.mean(x)) ** 2)), rtol=1e-10)
    assert any(k.loop.block_reduce is not None for k in _all_cuda_kernels(_welford_reduce))

  # Non-commutative associative affine composition: f_n(...(f_1(0)))
  for n in (1, 17, 256, 257, 600):
    a = rng.uniform(0.98, 1.02, size=n)
    b = rng.uniform(-0.5, 0.5, size=n)
    ref_a, ref_b = float(a[0]), float(b[0])
    for i in range(1, n):
      ref_a, ref_b = float(a[i]) * ref_a, float(a[i]) * ref_b + float(b[i])
    with _cuda_opts():
      ga, gb = _affine_reduce(a, b)
      assert np.isclose(ga, ref_a, rtol=1e-10, atol=1e-12)
      assert np.isclose(gb, ref_b, rtol=1e-10, atol=1e-12)
      if n > 1:
        assert any(k.loop.block_reduce is not None for k in _all_cuda_kernels(_affine_reduce))

  # Scalar custom commutative (XOR) and non-commutative (first / last) associative semigroups
  ints = rng.integers(1, 100_000, size=600, dtype=np.int64)
  with _cuda_opts():
    assert int(_custom_xor_reduce(ints)) == int(np.bitwise_xor.reduce(ints))
    assert any(k.loop.block_reduce is not None for k in _all_cuda_kernels(_custom_xor_reduce))
    assert int(_first_elem_reduce(ints)) == int(ints[0])
    assert int(_last_elem_reduce(ints)) == int(ints[-1])
    assert any(k.loop.block_reduce is not None for k in _all_cuda_kernels(_first_elem_reduce))
    assert any(k.loop.block_reduce is not None for k in _all_cuda_kernels(_last_elem_reduce))


@_SKIP_WIN32_SIM
def test_block_reduce_filtered_and_deadlock_free_check():
  rng = np.random.default_rng(23)
  x = rng.standard_normal(1025)
  with _cuda_opts():
    # Normal filtered sum & min
    assert np.isclose(float(_filtered_sum(x, 0.5)), float(np.sum(x[x > 0.5])), rtol=1e-12)
    assert np.isclose(float(_filtered_min(x, 0.5)), float(np.min(x[x > 0.5])), rtol=1e-12)
    # Sparse single match in last element only (earlier blocks all-false)
    sparse = np.full(1025, -5.0)
    sparse[-1] = 42.0
    assert np.isclose(float(_filtered_sum(sparse, 0.0)), 42.0)
    assert np.isclose(float(_filtered_min(sparse, 0.0)), 42.0)
    # All-false match: sum returns 0.0, unseeded min raises ValueError
    assert np.isclose(float(_filtered_sum(x, 999.0)), 0.0)
    with pytest.raises(ValueError):
      _filtered_min(x, 999.0)

  # Deadlock-free ir.Check failure inside BlockReducePlan
  data = np.arange(16, dtype=np.float64)
  good_idx = np.arange(300, dtype=np.int64) % 16
  bad_idx = good_idx.copy()
  bad_idx[257] = 99
  with _cuda_opts():
    assert np.isclose(float(_checked_gather_sum(data, good_idx)), float(np.sum(data[good_idx])))
    assert any(k.loop.block_reduce is not None for k in _all_cuda_kernels(_checked_gather_sum))
    with pytest.raises(IndexError):
      _checked_gather_sum(data, bad_idx)


# ---------------------------------------------------------------------------
# 2. BlockFilterPlan tests
# ---------------------------------------------------------------------------


@par.jit
def _nonzero_1d(mask):
  return np.nonzero(mask)[0]


@par.jit
def _filter_values(x, thresh):
  return x[x > thresh]


@par.jit
def _checked_filter(data, idx, thresh):
  return np.nonzero(data[idx] > thresh)[0]


@par.jit
def _series_rank(s):
  return s.rank()


@_SKIP_WIN32_SIM
@pytest.mark.parametrize("n", [0, 1, 17, 255, 256, 257, 2047, 2048, 2049, 4500])
def test_block_filter_sizes_and_densities(n):
  rng = np.random.default_rng(300 + n)
  for mode in ("empty", "all", "boundary", "random"):
    if mode == "empty":
      mask = np.zeros(n, dtype=np.bool_)
    elif mode == "all":
      mask = np.ones(n, dtype=np.bool_)
    elif mode == "boundary":
      mask = np.zeros(n, dtype=np.bool_)
      for pos in (0, 31, 32, 255, 256, 2047, 2048, n - 1):
        if 0 <= pos < n:
          mask[pos] = True
    else:
      mask = rng.integers(0, 2, size=n).astype(np.bool_)

    expected = np.nonzero(mask)[0]
    with _cuda_opts():
      got = np.asarray(_nonzero_1d(mask))
      np.testing.assert_array_equal(got, expected)

  if n > 1:
    kernels = _all_cuda_kernels(_nonzero_1d)
    assert any(k.loop.block_filter is not None and k.loop.block_filter.mode == "count" for k in kernels)
    assert any(k.loop.block_filter is not None and k.loop.block_filter.mode == "write" for k in kernels)


@_SKIP_WIN32_SIM
def test_block_filter_values_rank_and_deadlock_free_check():
  rng = np.random.default_rng(42)
  x = rng.standard_normal(4500)
  with _cuda_opts():
    got = np.asarray(_filter_values(x, 0.25))
    np.testing.assert_allclose(got, x[x > 0.25])

    # Series.rank uses IndexFilter internally (tie-group boundary compaction)
    vals = np.round(rng.uniform(-2.0, 2.0, size=3000), 1)
    s = ppd.Series(vals)
    r_cuda = np.asarray(_series_rank(s).values)
  with par.options(backend="c"):
    r_cpu = np.asarray(_series_rank(s).values)
  np.testing.assert_allclose(r_cuda, r_cpu)

  # Deadlock-free ir.Check failure inside BlockFilterPlan
  data = np.arange(16, dtype=np.float64)
  good_idx = np.arange(2500, dtype=np.int64) % 16
  bad_idx = good_idx.copy()
  bad_idx[2049] = 99
  with _cuda_opts():
    np.testing.assert_array_equal(np.asarray(_checked_filter(data, good_idx, 5.0)), np.nonzero(data[good_idx] > 5.0)[0])
    with pytest.raises(IndexError):
      _checked_filter(data, bad_idx, 5.0)


# ---------------------------------------------------------------------------
# 3. Unsigned LUT bounds-check elimination & soundness tests
# ---------------------------------------------------------------------------

_RO_ALPHA = par.Alphabet.mask("GC")
_DYNAMIC_GLOBAL_LUT = np.arange(256, dtype=np.uint8)
_DYNAMIC_GLOBAL_LUT.flags.writeable = False


@par.jit
def _gc_set(seq):
  return np.mean(np.array([ch in {"G", "C"} for ch in seq]).astype(np.float64))


@par.jit
def _gc_alpha(seq):
  return np.mean(_RO_ALPHA[seq].astype(np.float64))


@par.jit
def _use_global_lut(seq):
  return int(np.sum(_DYNAMIC_GLOBAL_LUT[seq].astype(np.int64)))


@par.jit
def _index_with_u8(lut, idx):
  return int(np.sum(lut[idx].astype(np.int64)))


@par.jit
def _index_with_i8(lut, idx):
  return int(np.sum(lut[idx].astype(np.int64)))


def test_unsigned_lut_bounds_check_elimination_cpu_and_cuda():
  seq = np.frombuffer(b"ACGTGCAT" * 512, dtype=np.uint8).copy()
  # Verify CPU has zero bounds checks and zero negative wraps in the inner loop
  for jfn in (_gc_set, _gc_alpha):
    with par.options(backend="c"):
      got_cpu = float(jfn(seq))
    assert np.isclose(got_cpu, 0.5)
    for spec in jfn.specializations:
      src = spec.module.source
      idx = src.find("/* ---- generated")
      if idx < 0:
        idx = src.rfind("int parakeet_fn_")
      if idx < 0:
        idx = src.rfind("#pragma omp simd")
      assert idx >= 0
      fn_part = src[idx:]
      assert "< 0 ? " not in fn_part and "< INT64_C(0)" not in fn_part
      assert "parakeet_fail(" not in fn_part
      assert "#pragma omp simd" in fn_part

    if sys.platform != "win32":
      with _cuda_opts():
        got_cuda = float(jfn(seq))
      assert np.isclose(got_cuda, 0.5)
      kernels = _all_cuda_kernels(jfn)
      assert any(k.loop.block_reduce is not None for k in kernels)
      for k in kernels:
        if k.loop.block_reduce is not None:
          assert "parakeet_blk_fail" not in k.source
          assert "< 0LL ?" not in k.source


def test_unsigned_lut_soundness_dynamic_and_rebind():
  global _DYNAMIC_GLOBAL_LUT
  # 1. User array smaller than 256 indexed by uint8 MUST still raise IndexError
  small_lut = np.arange(100, dtype=np.int64)
  u8_ok = np.arange(100, dtype=np.uint8)
  u8_oob = np.array([0, 50, 200], dtype=np.uint8)
  with par.options(backend="c"):
    assert _index_with_u8(small_lut, u8_ok) == int(np.sum(small_lut))
    with pytest.raises(IndexError):
      _index_with_u8(small_lut, u8_oob)

  # 2. Signed int8 indexing a 256-entry LUT MUST still wrap negatives (-1 -> 255)
  lut256 = np.arange(256, dtype=np.int64)
  i8_neg = np.array([-1, -2, 0, 5], dtype=np.int8)
  with par.options(backend="c"):
    assert _index_with_i8(lut256, i8_neg) == 255 + 254 + 0 + 5

  # 3. Rebinding a read-only global LUT from len 256 to len 10 MUST re-specialize and raise IndexError
  orig = _DYNAMIC_GLOBAL_LUT
  try:
    seq_hi = np.array([0, 5, 250], dtype=np.uint8)
    with par.options(backend="c"):
      assert _use_global_lut(seq_hi) == 0 + 5 + 250
    shrunk = np.arange(10, dtype=np.uint8)
    shrunk.flags.writeable = False
    _DYNAMIC_GLOBAL_LUT = shrunk
    with par.options(backend="c"):
      assert _use_global_lut(np.array([0, 5, 9], dtype=np.uint8)) == 14
      with pytest.raises(IndexError):
        _use_global_lut(seq_hi)
  finally:
    _DYNAMIC_GLOBAL_LUT = orig


@_SKIP_WIN32_SIM
def test_block_reduce_direct_ptx_and_fallback():
  from parakeet.backends.ptx import emit_ptx_kernel, verify_ptx

  @par.jit
  def ptx_sum(v):
    return np.sum(v)

  @par.jit
  def ptx_min(v):
    return np.min(v)

  @par.jit
  def ptx_argmin(v):
    return np.argmin(v)

  @par.jit
  def ptx_multi(u, v):
    return float(np.sum(u * v)), float(np.max(u - v))

  @par.jit
  def ptx_sum2d(m):
    return np.sum(m)

  @par.jit
  def ptx_welford(v):
    def combine(left, right):
      c1, m1, s1 = left
      c2, m2, s2 = right
      c = c1 + c2
      delta = m2 - m1
      m = m1 + delta * (c2 / c)
      s = s1 + s2 + delta * delta * (c1 * c2 / c)
      return (c, m, s)

    return par.fold(lambda xi: (1.0, xi, 0.0), combine, v)

  @par.jit
  def ptx_filtered(v, thr):
    total = 0.0
    for i in range(len(v)):
      if v[i] > thr:
        total += v[i]
    return total

  rng = np.random.default_rng(77)
  x = rng.standard_normal(512)
  a = rng.standard_normal(512)
  b = rng.standard_normal(512)
  mat = rng.standard_normal((16, 32))
  seq = np.frombuffer(b"ACGT" * 128, dtype=np.uint8).copy()

  with _cuda_opts():
    ptx_sum(x)
    ptx_min(x)
    ptx_argmin(x)
    ptx_multi(a, b)
    ptx_sum2d(mat)
    ptx_welford(x)
    ptx_filtered(x, 0.2)
    _gc_set(seq)
    _gc_alpha(seq)
    _affine_reduce(a, b)
    _checked_gather_sum(np.arange(16, dtype=np.float64), np.arange(300, dtype=np.int64) % 16)

  for jfn in (ptx_sum, ptx_min, ptx_argmin, ptx_multi, ptx_sum2d, ptx_welford, ptx_filtered):
    br_plans = [k for k in _all_cuda_kernels(jfn) if k.loop.block_reduce is not None]
    assert br_plans, f"expected BlockReducePlan for {jfn.fn.__name__}"
    for p in br_plans:
      ptx = emit_ptx_kernel(p, arch="sm_80")
      assert ptx is not None, f"expected Direct PTX for {jfn.fn.__name__}"
      verify_ptx(ptx)

  # Non-commutative associative monoids, checked kernels, and uint8 buffers cleanly defer to NVRTC
  for jfn in (_affine_reduce, _checked_gather_sum, _gc_set, _gc_alpha):
    br_plans = [k for k in _all_cuda_kernels(jfn) if k.loop.block_reduce is not None]
    assert br_plans
    assert all(emit_ptx_kernel(p, arch="sm_80") is None for p in br_plans)

  # Direct PTX for BlockFilterPlan (both count and write modes), with NVRTC fallback on checks
  @par.jit
  def ptx_nonzero(m):
    return np.nonzero(m)[0]

  mask = rng.integers(0, 2, size=5000).astype(np.bool_)
  with _cuda_opts():
    ptx_nonzero(mask)
    _checked_filter(np.arange(16, dtype=np.float64), np.arange(2500, dtype=np.int64) % 16, 5.0)
  bf_plans = [k for k in _all_cuda_kernels(ptx_nonzero) if k.loop.block_filter is not None]
  assert len(bf_plans) == 2
  for p in bf_plans:
    ptx = emit_ptx_kernel(p, arch="sm_80")
    assert ptx is not None
    verify_ptx(ptx)
  chk_bf = [k for k in _all_cuda_kernels(_checked_filter) if k.loop.block_filter is not None]
  assert chk_bf
  assert all(emit_ptx_kernel(p, arch="sm_80") is None for p in chk_bf)
