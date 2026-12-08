"""Regression tests for v1.52.1 triage issues (#344-#348)."""

from __future__ import annotations

import os
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

import parakeet as par


# ---- #344: signed int64 multiplication overflow in index_simplify -------------------------


def test_344_int64_mul_floordiv_overflow_not_folded():
  """(x * 3) // 3 must not fold to x when signed int64 multiplication wraps."""

  @par.jit
  def mul_div_arr(x):
    return (x * 3) // 3

  @par.jit
  def mul_div_rem_arr(x, y):
    return (x * 3 + (y % 3)) // 3

  x = np.array([1, 2**62, -(2**62), 2**61 + 7, -(2**61) - 7], dtype=np.int64)
  y = np.array([0, 1, 2, 1, 2], dtype=np.int64)

  with np.errstate(over="ignore"):
    expected_plain = (x * np.int64(3)) // np.int64(3)
    expected_rem = (x * np.int64(3) + (y % np.int64(3))) // np.int64(3)

  got_plain = mul_div_arr(x)
  got_rem = mul_div_rem_arr(x, y)
  np.testing.assert_array_equal(got_plain, expected_plain)
  np.testing.assert_array_equal(got_rem, expected_rem)
  # Ensure wrapping actually happened on 2**62 so the test is non-vacuous
  assert int(got_plain[1]) != int(x[1])

  # Negative divisor modulo: r = x % d is negative when d < 0, so q = r // 3 is negative
  # and q * 3 can wrap below INT64_MIN (Codex PR #350 review reproducer).
  @par.jit
  def mod_neg_div_scalar(a, divisor):
    r = a % divisor
    q = r // 3
    return (q * 3) // 3

  @par.jit
  def mod_neg_div_map(a, divisor):
    return par.map(lambda v: (((v % divisor) // 3) * 3) // 3, a)

  sx = np.int64(-(2**63) + 1)
  sd = np.int64(-(2**63))
  with np.errstate(over="ignore"):
    exp_neg = int(((((np.array([sx]) % sd) // np.int64(3)) * np.int64(3)) // np.int64(3))[0])
  assert int(mod_neg_div_scalar(sx, sd)) == exp_neg
  np.testing.assert_array_equal(
    mod_neg_div_map(np.array([sx], dtype=np.int64), sd), np.array([exp_neg], dtype=np.int64)
  )


# ---- #345: signed integer abs(INT_MIN) stays negative -------------------------------------


def test_345_signed_int_abs_int_min_weighted_mean_scan():
  """abs(int8(-128)) == -128 < 0; multicore weighted-mean scan must not assume nonneg."""

  def combine(a, b):
    wa = a[1]
    wb = b[1]
    w = wa + wb
    m = a[0] if w == 0.0 else (a[0] * wa + b[0] * wb) / w
    return (m, w)

  @par.jit
  def run_scan(vals, raw_weights):
    w = np.abs(raw_weights).astype(np.float64)
    return par.scan(combine, (vals, w))

  n = 129
  vals = np.linspace(1.0, 10.0, n, dtype=np.float64)
  raw_w = np.ones(n, dtype=np.int8)
  raw_w[17] = np.int8(-128)
  raw_w[64] = np.int8(-128)
  raw_w[97] = np.int8(64)

  got_m, got_w = run_scan(vals, raw_w)

  # Exact sequential reference using int8 wraparound semantics of np.abs(int8(-128)) == -128
  w_ref = np.abs(raw_w).astype(np.float64)
  assert w_ref[17] == -128.0
  cur_m, cur_w = float(vals[0]), float(w_ref[0])
  exp_m = [cur_m]
  exp_w = [cur_w]
  for i in range(1, n):
    nw = cur_w + float(w_ref[i])
    nm = cur_m if nw == 0.0 else (cur_m * cur_w + float(vals[i]) * float(w_ref[i])) / nw
    cur_m, cur_w = nm, nw
    exp_m.append(cur_m)
    exp_w.append(cur_w)

  np.testing.assert_allclose(got_w, exp_w, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(got_m, exp_m, rtol=1e-10, atol=1e-10)

  # All observations == 1.0 with every prefix weight strictly positive:
  # every prefix weighted mean must equal exactly 1.0.
  ones = np.ones(n, dtype=np.float64)
  pos_prefix_w = np.full(n, 2, dtype=np.int8)
  pos_prefix_w[0] = np.int8(127)
  pos_prefix_w[1] = np.int8(127)
  pos_prefix_w[70] = np.int8(-128)
  got_m_ones, _ = run_scan(ones, pos_prefix_w)
  np.testing.assert_allclose(got_m_ones, np.ones(n, dtype=np.float64), rtol=1e-12, atol=1e-12)


def test_345_widened_signed_abs_and_float_abs_still_proven_nonneg():
  """abs(float64) and abs(int32(int8)) cannot hit INT_MIN and remain proven nonneg."""
  from parakeet.ndtypes import Float64, Int8, Int32
  from parakeet.syntax import ir
  from parakeet.transforms.algebraic_properties import infer_expr_sign

  v_i8 = ir.Var("x_i8", Int8)
  v_i32 = ir.Var("x_i32", Int32)
  v_f64 = ir.Var("x_f64", Float64)

  # Unproven signed int8/int32 abs -> None (may hit INT_MIN)
  assert infer_expr_sign(ir.Prim("abs", (v_i8,), Int8), {}) is None
  assert infer_expr_sign(ir.Prim("abs", (v_i32,), Int32), {}) is None
  # Widened int8 -> int32 cannot hit INT32_MIN -> "nonneg"
  assert infer_expr_sign(ir.Prim("abs", (ir.Cast(v_i8, Int32),), Int32), {}) == "nonneg"
  # Float64 abs -> "nonneg"
  assert infer_expr_sign(ir.Prim("abs", (v_f64,), Float64), {}) == "nonneg"
  # Constant > INT8_MIN -> "nonneg", constant == INT8_MIN -> None
  assert infer_expr_sign(ir.Prim("abs", (ir.Const(-127, Int8),), Int8), {}) == "nonneg"
  assert infer_expr_sign(ir.Prim("abs", (ir.Const(-128, Int8),), Int8), {}) is None


# ---- #346: structured scatter_reduce & fold dict field-order alignment --------------------


def test_346_scatter_reduce_dict_different_insertion_order():
  """Dict init and combiner with swapped key insertion orders must align by key name."""

  def combine(a, b):
    # Return keys in reverse insertion order relative to values={"a": ..., "b": ...}
    return {"b": a["b"] + b["b"] * 2.0, "a": a["a"] + b["a"]}

  @par.jit
  def run(idx, va, vb):
    return par.scatter_reduce(
      4,
      idx,
      {"a": va, "b": vb},
      combine,
      init={"b": 100.0, "a": 1.0},
    )

  idx = np.array([0, 2, 0, 1], dtype=np.int64)
  va = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
  vb = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

  # Bin 3 is untouched and must receive its key-aligned seed (a=1.0, b=100.0)
  out = run(idx, va, vb)
  np.testing.assert_allclose(out["a"], [1.0 + 10.0 + 30.0, 1.0 + 40.0, 1.0 + 20.0, 1.0])
  np.testing.assert_allclose(out["b"], [100.0 + 2.0 + 6.0, 100.0 + 8.0, 100.0 + 4.0, 100.0])


def test_346_scatter_reduce_dict_mismatched_keys_raises():
  """Dict init or combiner with different key names must raise TypeInferenceError."""

  @par.jit
  def bad_init(idx, va, vb):
    return par.scatter_reduce(
      3,
      idx,
      {"a": va, "b": vb},
      lambda a, b: {"a": a["a"] + b["a"], "b": a["b"] + b["b"]},
      init={"a": 0.0, "c": 0.0},
    )

  @par.jit
  def bad_ret(idx, va, vb):
    return par.scatter_reduce(
      3,
      idx,
      {"a": va, "b": vb},
      lambda a, b: {"a": a["a"] + b["a"], "c": a["b"] + b["b"]},
      init={"a": 0.0, "b": 0.0},
    )

  idx = np.array([0, 1], dtype=np.int64)
  va = np.array([1.0, 2.0], dtype=np.float64)
  vb = np.array([3.0, 4.0], dtype=np.float64)

  with pytest.raises(par.TypeInferenceError):
    bad_init(idx, va, vb)
  with pytest.raises(par.TypeInferenceError):
    bad_ret(idx, va, vb)


def test_346_reduce_dict_different_insertion_order():
  """par.reduce with dict init and combiner in opposite key order aligns by key name."""

  @par.jit
  def run(x):
    return par.reduce(
      lambda s, v: {"count": s["count"] + 1.0, "total": s["total"] + v},
      x,
      init={"total": 10.0, "count": 0.0},
    )

  out = run(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64))
  assert out["total"] == pytest.approx(20.0)
  assert out["count"] == pytest.approx(4.0)


def test_346_scan_nested_dict_order_and_mismatch_validation():
  """Nested dicts inside tuples in par.scan align valid reordered keys and reject mismatched keys."""

  @par.jit
  def ok_reordered(x):
    def add(a, b):
      return ({"y": a[0]["y"] + b[0]["y"], "x": a[0]["x"] + b[0]["x"]},)

    return par.scan(add, ({"x": x, "y": 10.0 * x},), init=({"y": 100.0, "x": 1.0},))

  @par.jit
  def bad_nested_init(x):
    def add(a, b):
      return ({"x": a[0]["x"] + b[0]["x"], "y": a[0]["y"] + b[0]["y"]},)

    return par.scan(add, ({"x": x, "y": 10.0 * x},), init=({"wrong": 100.0, "x": 1.0},))

  @par.jit
  def bad_nested_ret(x):
    def add(a, b):
      return ({"wrong": a[0]["y"] + b[0]["y"], "x": a[0]["x"] + b[0]["x"]},)

    return par.scan(add, ({"x": x, "y": 10.0 * x},), init=({"x": 1.0, "y": 100.0},))

  arr = np.array([2.0, 3.0], dtype=np.float64)
  (res,) = ok_reordered(arr)
  np.testing.assert_allclose(res["x"], [3.0, 6.0])
  np.testing.assert_allclose(res["y"], [120.0, 150.0])

  with pytest.raises(par.TypeInferenceError):
    bad_nested_init(arr)
  with pytest.raises(par.TypeInferenceError):
    bad_nested_ret(arr)


# ---- #347: polymorphic warm JIT dispatch without MRU exec() thrashing ---------------------


def test_347_alternating_warm_specializations_no_mru_thrash():
  """Alternating two warm specializations must hit the MRU ring without re-installing guards."""

  @par.jit
  def inc(x):
    return x + 1

  x32 = np.arange(16, dtype=np.float32)
  x64 = np.arange(16, dtype=np.float64)
  x32_i = np.arange(16, dtype=np.int32)
  x64_i = np.arange(16, dtype=np.int64)

  # Warm up all four specializations
  np.testing.assert_allclose(inc(x32), x32 + 1)
  np.testing.assert_allclose(inc(x64), x64 + 1)
  np.testing.assert_array_equal(inc(x32_i), x32_i + 1)
  np.testing.assert_array_equal(inc(x64_i), x64_i + 1)

  # Steady-state alternating calls must never invoke _install_mru or _prepare
  with (
    patch.object(inc, "_install_mru", wraps=inc._install_mru) as mock_install,
    patch.object(inc, "_prepare", wraps=inc._prepare) as mock_prepare,
  ):
    for _ in range(50):
      np.testing.assert_allclose(inc(x32), x32 + 1)
      np.testing.assert_allclose(inc(x64), x64 + 1)
      np.testing.assert_array_equal(inc(x32_i), x32_i + 1)
      np.testing.assert_array_equal(inc(x64_i), x64_i + 1)
    assert mock_install.call_count == 0
    assert mock_prepare.call_count == 0


# ---- #348: Jacobi ownership leak + Jacobi/Kabsch footprint unknown_allocs -----------------


def test_348_jacobi_and_kabsch_footprint_unknown_allocs():
  """Jacobi and Kabsch must have zero unknown_allocs and Jacobi must retain loop-released
  ping-pong ownership slots in fn.scope.owned on all platforms (including Windows)."""
  from benchmarks.scientific_suite import jacobi_numpy, jacobi_par
  from examples.bio_algorithms import batched_kabsch_rmsd
  from parakeet.ndtypes import BufType
  from parakeet.syntax import ir
  from parakeet.transforms.memory_budget import estimate_peak_footprint

  grid = np.zeros((64, 64), dtype=np.float32)
  grid[0, :] = 1.0
  ref_u = grid.copy()
  ref_nxt = grid.copy()
  for _ in range(5):
    ref_nxt[1:-1, 1:-1] = 0.25 * (ref_u[:-2, 1:-1] + ref_u[2:, 1:-1] + ref_u[1:-1, :-2] + ref_u[1:-1, 2:])
    ref_u, ref_nxt = ref_nxt, ref_u
  for fn in (jacobi_numpy, jacobi_par):
    np.testing.assert_allclose(fn(grid, 5), ref_u, rtol=1e-6, atol=1e-6)
    spec, leaves, _ = fn._prepare((grid, 5), {}, "c")
    fp = estimate_peak_footprint(spec.function, leaves)
    assert fp.unknown_allocs == (), f"{fn.__name__} unknown_allocs={fp.unknown_allocs}"
    owned_uids = {v.uid for v in spec.function.scope.owned}
    released_in_loop = [
      st.var.uid
      for st in ir.walk_stmts(spec.function.body)
      if isinstance(st, ir.Release) and st.var.name.startswith("keep")
    ]
    assert set(released_in_loop) <= owned_uids, f"{fn.__name__} dropped keep_* ownership from fn.scope.owned"
    # Ping-pong loop must either swap buffer pointers O(1) (0 loop allocs) or release owned keep_* slots.
    has_buf_swap = any(
      isinstance(st, ir.Assign) and isinstance(st.var.type, BufType) for st in ir.walk_stmts(spec.function.body)
    )
    assert released_in_loop or has_buf_swap, f"{fn.__name__} expected ping-pong buffer swap or keep_* ownership"

  rng = np.random.default_rng(0)
  p_batch = rng.standard_normal((64, 16, 3)).astype(np.float64)
  q_ref = rng.standard_normal((16, 3)).astype(np.float64)
  spec_k, leaves_k, _ = batched_kabsch_rmsd._prepare((p_batch, q_ref), {}, "c")
  fp_k = estimate_peak_footprint(spec_k.function, leaves_k)
  assert fp_k.unknown_allocs == (), f"kabsch unknown_allocs={fp_k.unknown_allocs}"


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires POSIX toolchain")
def test_348_jacobi_and_kabsch_footprint_and_ownership_cuda_sim(tmp_path):
  """In CUDA simulation, Jacobi must not leak ping-pong buffers (0 DtoH downloads) and both
  Jacobi and Kabsch must have zero unknown_allocs so auto-CUDA peak cache hits every call."""
  script = """
import numpy as np
import parakeet as par
from benchmarks.scientific_suite import jacobi_numpy, jacobi_par
from examples.bio_algorithms import batched_kabsch_rmsd
from parakeet.transforms.memory_budget import estimate_peak_footprint

par.config.backend = "cuda"

# 1. Jacobi: 0 unknown_allocs and 0 DtoH downloads on warm calls
grid = np.zeros((128, 128), dtype=np.float32)
grid[0, :] = 1.0
g_dev = par.to_device(grid)
dev = g_dev._device

for fn in (jacobi_numpy, jacobi_par):
  out = fn(g_dev, 10)
  spec, leaves, _ = fn._prepare((g_dev, 10), {}, "cuda")
  fp = estimate_peak_footprint(spec.function, leaves)
  assert fp.unknown_allocs == (), f"{fn.__name__} unknown_allocs={fp.unknown_allocs}"
  d0 = dev.downloads
  out2 = fn(g_dev, 10)
  dn = dev.downloads - d0
  assert dn == 0, f"{fn.__name__} leaked buffer caused {dn} DtoH downloads!"
  _ = out2

# 2. Kabsch: 0 unknown_allocs
rng = np.random.default_rng(0)
P = par.to_device(rng.standard_normal((128, 32, 3)).astype(np.float64))
Q = par.to_device(rng.standard_normal((32, 3)).astype(np.float64))
out_k = batched_kabsch_rmsd(P, Q)
spec_k, leaves_k, _ = batched_kabsch_rmsd._prepare((P, Q), {}, "cuda")
fp_k = estimate_peak_footprint(spec_k.function, leaves_k)
assert fp_k.unknown_allocs == (), f"kabsch unknown_allocs={fp_k.unknown_allocs}"
print("OK")
"""
  env = dict(os.environ)
  env["PARAKEET_CUDA_SIMULATE"] = "1"
  env["PARAKEET_CACHE_DIR"] = str(tmp_path / "cache")
  res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
  assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
  assert "OK" in res.stdout
