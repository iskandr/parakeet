"""Regression & soundness tests for Issue #272 (out-of-core GPU OOM fixes) and #274 harness.

Covers:
1. Complete ``_eval_int_expr`` ops, ``unknown_allocs`` tracking, stale ``env`` invalidation on
   reassigned-to-unknown scalars, and ``ir.If`` branch-local ``Alloc`` accounting.
2. Exact ``estimate_peak_footprint`` and ``_choose_chunk_size`` on CUDA ``pairwise_1nn_large``
   for both multiples (``R = 512``) and non-multiples of 64 (``R = 65, 129, 513``).
3. Out-of-core streaming of 2-stage MLP VJP ``par.grad`` wrt ``(W1, W2)`` (including short/unequal
   final microbatches, ``value_and_grad``, and bias grads), ``X.T @ Y``, and ``np.sum(X, axis=0)``
   verified against independent pure-NumPy references.
4. Negative soundness tests: ``np.mean(X, axis=0)``, ``grad(mean(MLP))``, batch-normalized /
   batch-coupled operations, and nonlinear post-reduction ``grad(sum(X @ W) ** 2)`` MUST decline
   cleanly (never silently return wrong ``num_chunks * result``).
5. Native CUDA runtime allocator counters (``parakeet_arena_bytes``, ``parakeet_freelist_bytes``, etc.),
   ``release_cached_arenas()``, CUDA Graph invalidation & re-capture, and automatic OOM retry.
6. Local deterministic execution of the full 8-case ``tools/modal_oom_stress.py`` validation suite.
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.ndtypes import Bool, BufType, Float32, Int8, Int32, Int64, UInt8, UInt16
from parakeet.syntax import ir
from parakeet.transforms.memory_budget import (
  _choose_chunk_size,
  _eval_int_expr,
  estimate_memory_footprint,
  estimate_peak_footprint,
)

# ---------------------------------------------------------------------------
# Top-level workload definitions (Parakeet reads Python source from module)
# ---------------------------------------------------------------------------


def _pairwise_1nn(q, r):
  d2 = np.sum((q[:, None, :] - r[None, :, :]) ** 2, axis=-1)
  return np.argmin(d2, axis=-1)


def _mlp_sum_loss(x, w1, w2):
  h = np.maximum(x @ w1, np.float32(0.0))
  return np.sum(h @ w2)


def _mlp_mean_loss(x, w1, w2):
  h = np.maximum(x @ w1, np.float32(0.0))
  return np.mean(h @ w2)


def _mlp_bias_sum_loss(x, w1, b1, w2, b2):
  h = np.maximum(x @ w1 + b1, np.float32(0.0))
  return np.sum(h @ w2 + b2)


def _sq_sum_loss(x, w):
  s = np.sum(x @ w)
  return s * s


_mlp_sum_grad_fn = par.grad(_mlp_sum_loss, argnum=(1, 2))
_mlp_mean_grad_fn = par.grad(_mlp_mean_loss, argnum=(1, 2))
_mlp_sum_vg_fn = par.value_and_grad(_mlp_sum_loss, argnum=(1, 2))
_mlp_bias_grad_fn = par.grad(_mlp_bias_sum_loss, argnum=(1, 2, 3, 4))
_sq_sum_grad_fn = par.grad(_sq_sum_loss, argnum=1)


@par.jit
def _j_mlp_grad(x, w1, w2):
  return _mlp_sum_grad_fn(x, w1, w2)


@par.jit
def _j_mlp_mean_grad(x, w1, w2):
  return _mlp_mean_grad_fn(x, w1, w2)


@par.jit
def _j_mlp_vg(x, w1, w2):
  return _mlp_sum_vg_fn(x, w1, w2)


@par.jit
def _j_mlp_bias_grad(x, w1, b1, w2, b2):
  return _mlp_bias_grad_fn(x, w1, b1, w2, b2)


@par.jit
def _j_sq_sum_grad(x, w):
  return _sq_sum_grad_fn(x, w)


@par.jit
def _j_xty(x, y):
  return x.T @ y


@par.jit
def _j_sum_axis0(x):
  return np.sum(x, axis=0)


@par.jit
def _j_max_axis0(x):
  return np.max(x, axis=0)


@par.jit
def _j_mean_axis0(x):
  return np.mean(x, axis=0)


@par.jit
def _j_batch_norm(x):
  m = np.mean(x, axis=0, keepdims=True)
  v = np.mean((x - m) ** 2, axis=0, keepdims=True)
  return (x - m) / np.sqrt(v + np.float32(1e-5))


@par.jit
def _j_centered_sum_sq(x):
  m = np.mean(x, axis=0, keepdims=True)
  return np.sum((x - m) ** 2, axis=0)


@par.jit
def _j_dynamic_ones(x):
  return np.ones(x[0], dtype=np.float32)


@par.jit
def _j_uint16_cast_ones(n):
  return np.ones(np.int64(np.uint16(n)), dtype=np.float32)


@par.jit
def _j_branch_alloc_escape(n, flag):
  if flag:
    a = np.ones(n, dtype=np.float32)
  else:
    a = np.zeros(n + 1, dtype=np.float32)
  c = np.full(n, np.float32(3.0))
  return a, c


@par.jit
def _j_dyn_branch_alloc_escape(n, flag_arr):
  if flag_arr[0] > 0:
    a = np.ones(n, dtype=np.float32)
  else:
    a = np.zeros(n + 1, dtype=np.float32)
  c = np.full(n, np.float32(3.0))
  return a, c


def _numpy_mlp_grad_ref(x: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Independent float64 NumPy reference for grad(sum(relu(X @ W1) @ W2)) wrt (W1, W2)."""
  x64 = x.astype(np.float64)
  w1_64 = w1.astype(np.float64)
  w2_64 = w2.astype(np.float64)
  z = x64 @ w1_64
  h = np.maximum(z, 0.0)
  ones = np.ones((x.shape[0], w2.shape[1]), dtype=np.float64)
  dw2 = h.T @ ones
  dh = ones @ w2_64.T
  dz = dh * (z >= 0.0)
  dw1 = x64.T @ dz
  return dw1.astype(np.float32), dw2.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. _eval_int_expr, unknown_allocs, stale env invalidation, and If branches
# ---------------------------------------------------------------------------


def test_eval_int_expr_all_ops_and_unknown_allocs_stale_env():
  """Verify complete integer/boolean/select IR op evaluation, stale-env invalidation,
  and explicit ``unknown_allocs`` reporting."""
  v_a = ir.Var("a", Int64)
  v_b = ir.Var("b", Int64)
  v_unk = ir.Var("unk", Int64)
  env = {v_a.uid: 513, v_b.uid: 64}

  c = lambda val: ir.Const(val, Int64)  # noqa: E731
  p = lambda op, *args, tp=Int64: ir.Prim(op, args, tp)  # noqa: E731

  # Exact pairwise_fold tile-count expression: (R // 64) + int64((R % 64) != 0)
  tile_expr = p("add", p("floordiv", v_a, v_b), ir.Cast(p("ne", p("mod", v_a, v_b), c(0), tp=Bool), Int64))
  assert _eval_int_expr(tile_expr, env) == 9
  assert _eval_int_expr(tile_expr, {v_a.uid: 512, v_b.uid: 64}) == 8

  # Bitwise, shifts, div/rem, comparisons, boolean, select, unary
  assert _eval_int_expr(p("rem", c(-7), c(4)), {}) == -3
  assert _eval_int_expr(p("div", c(-7), c(4)), {}) == -1
  assert _eval_int_expr(p("lshift", c(3), c(4)), {}) == 48
  assert _eval_int_expr(p("rshift", c(48), c(4)), {}) == 3
  assert _eval_int_expr(p("bitand", c(0b1101), c(0b1011)), {}) == 0b1001
  assert _eval_int_expr(p("bitor", c(0b1100), c(0b0011)), {}) == 0b1111
  assert _eval_int_expr(p("bitxor", c(0b1101), c(0b1011)), {}) == 0b0110
  assert _eval_int_expr(p("invert", c(5)), {}) == ~5
  assert _eval_int_expr(p("eq", c(5), c(5), tp=Bool), {}) == 1
  assert _eval_int_expr(p("lt", c(4), c(5), tp=Bool), {}) == 1
  assert _eval_int_expr(p("le", c(5), c(5), tp=Bool), {}) == 1
  assert _eval_int_expr(p("gt", c(6), c(5), tp=Bool), {}) == 1
  assert _eval_int_expr(p("ge", c(5), c(5), tp=Bool), {}) == 1
  assert _eval_int_expr(p("and", c(1), c(0), tp=Bool), {}) == 0
  assert _eval_int_expr(p("and", c(0), v_unk, tp=Bool), {}) == 0  # short-circuit
  assert _eval_int_expr(p("or", c(1), v_unk, tp=Bool), {}) == 1  # short-circuit
  assert _eval_int_expr(p("not", c(0), tp=Bool), {}) == 1
  assert _eval_int_expr(p("select", p("gt", v_a, c(100), tp=Bool), c(42), v_unk), env) == 42
  assert _eval_int_expr(p("floordiv", c(10), c(0)), {}) is None
  assert _eval_int_expr(p("mod", c(10), c(0)), {}) is None

  # Fixed-width integer casts & wrapping arithmetic (PR #276 review)
  assert _eval_int_expr(ir.Cast(c(128), Int8), {}) == -128
  assert _eval_int_expr(ir.Cast(c(-1), UInt8), {}) == 255
  assert _eval_int_expr(ir.Cast(c(-1), UInt16), {}) == 65535
  assert _eval_int_expr(ir.Cast(ir.Cast(c(-1), UInt16), Int64), {}) == 65535
  assert _eval_int_expr(ir.Prim("mul", (ir.Const(65536, Int32), ir.Const(65536, Int32)), Int32), {}) == 0
  assert _eval_int_expr(ir.Prim("mul", (ir.Const(65536, Int32), ir.Const(32768, Int32)), Int32), {}) == -2147483648

  # Reassigning a previously-known scalar to an unknown expression MUST evict it from `env`
  # and record the downstream Alloc in `report.unknown_allocs` (never reuse stale 1000!).
  v_n = ir.Var("n", Int64)
  v_dyn = ir.Var("dyn_in", Int64)
  b_stale = ir.Var("stale_buf", BufType(Float32))
  b_then = ir.Var("then_buf", BufType(Float32))
  b_else = ir.Var("else_buf", BufType(Float32))
  fn = ir.Function(
    name="stale_env_test",
    params=[v_dyn],
    body=[
      ir.Assign(v_n, ir.Const(1000, Int64)),
      ir.Assign(v_n, ir.Prim("add", (v_dyn, ir.Const(1, Int64)), Int64)),  # unknown!
      ir.Alloc(b_stale, v_n),
      ir.If(
        ir.Prim("gt", (v_dyn, ir.Const(0, Int64)), Bool),  # unknown branch -> max(then, orelse)
        then=[ir.Alloc(b_then, ir.Const(256, Int64)), ir.Release(b_then)],
        orelse=[ir.Alloc(b_else, ir.Const(1024, Int64)), ir.Release(b_else)],
      ),
      ir.Release(b_stale),
    ],
    results=[],
    scope=ir.Scope("fn"),
  )
  rep = estimate_peak_footprint(fn)
  assert b_stale.name in rep.unknown_allocs
  # Stale 1000 * 4 = 4000 must NOT be counted; unknown If takes max(256*4, 1024*4) = 4096
  assert rep.peak_temp_bytes == 1024 * 4
  assert "unknown_allocs:" in rep.format()


def test_unknown_alloc_and_fixed_width_cast_enforced_under_budget(tmp_path):
  """PR #276 review regressions:
  1. Data-dependent dynamic allocations (unknown_allocs != ()) MUST be rejected under vram_budget_bytes
     on both C and simulated CUDA rather than bypassing the direct fit check.
  2. Fixed-width integer casts (e.g. int64(uint16(-1)) == 65535 -> 262,140 bytes) MUST be evaluated
     with exact IR width/signedness and rejected under a 1,024-byte budget on both C and simulated CUDA.
  """
  x_dyn = np.array([8192], dtype=np.int64)
  rep_dyn = estimate_memory_footprint(_j_dynamic_ones, x_dyn, backend="c")
  assert len(rep_dyn.unknown_allocs) >= 1
  with par.options(vram_budget_bytes=1024, backend="c"):
    with pytest.raises(MemoryError, match=r"dynamic/unknown allocation"):
      _j_dynamic_ones(x_dyn)

  n_neg = np.int64(-1)
  rep_cast = estimate_memory_footprint(_j_uint16_cast_ones, n_neg, backend="c")
  assert rep_cast.unknown_allocs == ()
  assert rep_cast.peak_bytes == 65535 * 4
  with par.options(vram_budget_bytes=1024, backend="c"):
    with pytest.raises(MemoryError):
      _j_uint16_cast_ones(n_neg)

  if sys.platform != "win32":
    code = """
import numpy as np
import parakeet as par
from parakeet.transforms.memory_budget import estimate_memory_footprint

@par.jit(backend="cuda")
def dyn_ones(x):
  return np.ones(x[0], dtype=np.float32)

@par.jit(backend="cuda")
def u16_ones(n):
  return np.ones(np.int64(np.uint16(n)), dtype=np.float32)

x_dyn = np.array([8192], dtype=np.int64)
rep_dyn = estimate_memory_footprint(dyn_ones, x_dyn, backend="cuda")
assert len(rep_dyn.unknown_allocs) >= 1
try:
  with par.options(vram_budget_bytes=1024, backend="cuda"):
    dyn_ones(x_dyn)
  raise AssertionError("dyn_ones bypassed budget on simulated CUDA!")
except MemoryError:
  pass

n_neg = np.int64(-1)
rep_cast = estimate_memory_footprint(u16_ones, n_neg, backend="cuda")
assert rep_cast.unknown_allocs == ()
assert rep_cast.peak_bytes == 65535 * 4
try:
  with par.options(vram_budget_bytes=1024, backend="cuda"):
    u16_ones(n_neg)
  raise AssertionError("u16_ones bypassed budget on simulated CUDA!")
except MemoryError:
  pass
print("OK")
"""
    script = tmp_path / "sim_codex_p1.py"
    script.write_text(code)
    env = os.environ.copy()
    env["PARAKEET_CUDA_SIMULATE"] = "1"
    proc = subprocess.run(
      [sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=180, check=False
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "OK" in proc.stdout


def test_branch_escaping_alloc_and_known_branch_invalidation(tmp_path):
  """PR #276 review regressions:
  1. Live allocations that escape an ``ir.If`` branch via aliases MUST stay live across the
     enclosing live interval (both known and unknown branches), so returning ``(a, c)`` with
     ``n=160`` reports >= 1,280 bytes (1,284 for ``flag=False``) and is rejected under a
     1,024-byte budget on both C and simulated CUDA.
  2. Scalar invalidations inside a statically known branch (``n = 4; if True: n = u; alloc(n)``)
     MUST propagate deletions out of the branch so downstream allocs are reported as unknown.
  """
  # --- Finding 1: escaping branch allocations (known True, known False, and unknown cond) ---
  n = np.int64(160)
  rep_true = estimate_memory_footprint(_j_branch_alloc_escape, n, True, backend="c")
  assert rep_true.unknown_allocs == ()
  assert rep_true.peak_bytes >= 1280
  assert rep_true.peak_bytes == 1280

  rep_false = estimate_memory_footprint(_j_branch_alloc_escape, n, False, backend="c")
  assert rep_false.unknown_allocs == ()
  assert rep_false.peak_bytes >= 1284
  assert rep_false.peak_bytes == 1284

  with par.options(vram_budget_bytes=1024, backend="c"):
    with pytest.raises(MemoryError):
      _j_branch_alloc_escape(n, True)
    with pytest.raises(MemoryError):
      _j_branch_alloc_escape(n, False)

  # Sufficient budget admits the call and returns two distinct arrays with exact values
  with par.options(vram_budget_bytes=2048, backend="c"):
    got_a, got_c = _j_branch_alloc_escape(n, True)
  np.testing.assert_array_equal(got_a, np.ones(160, dtype=np.float32))
  np.testing.assert_array_equal(got_c, np.full(160, np.float32(3.0)))

  # Unknown branch condition: conservatively carries max(s_then, s_else) = 644 through outer interval
  flag_arr = np.array([1], dtype=np.int64)
  rep_dyn = estimate_memory_footprint(_j_dyn_branch_alloc_escape, n, flag_arr, backend="c")
  assert rep_dyn.unknown_allocs == ()
  assert rep_dyn.peak_temp_bytes >= 1284
  assert rep_dyn.peak_bytes >= 1284 + flag_arr.nbytes
  with par.options(vram_budget_bytes=1024, backend="c"):
    with pytest.raises(MemoryError):
      _j_dyn_branch_alloc_escape(n, flag_arr)

  if sys.platform != "win32":
    code = """
import numpy as np
import parakeet as par
from parakeet.transforms.memory_budget import estimate_memory_footprint

@par.jit(backend="cuda")
def branch_escape(n, flag):
  if flag:
    a = np.ones(n, dtype=np.float32)
  else:
    a = np.zeros(n + 1, dtype=np.float32)
  c = np.full(n, np.float32(3.0))
  return a, c

n = np.int64(160)
for flag, min_bytes in ((True, 1280), (False, 1284)):
  rep = estimate_memory_footprint(branch_escape, n, flag, backend="cuda")
  assert rep.unknown_allocs == (), f"unexpected unknowns: {rep.unknown_allocs}"
  assert rep.peak_bytes >= min_bytes, f"flag={flag}: expected >= {min_bytes}, got {rep.peak_bytes}"
  try:
    with par.options(vram_budget_bytes=1024, backend="cuda"):
      branch_escape(n, flag)
    raise AssertionError(f"branch_escape(160, {flag}) bypassed 1024-byte budget on simulated CUDA!")
  except MemoryError:
    pass
print("OK")
"""
    script = tmp_path / "sim_codex_branch_escape.py"
    script.write_text(code)
    env = os.environ.copy()
    env["PARAKEET_CUDA_SIMULATE"] = "1"
    proc = subprocess.run(
      [sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=180, check=False
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "OK" in proc.stdout

  # --- Finding 2: propagate scalar deletions out of a statically known branch ---
  v_n = ir.Var("n", Int64)
  v_u = ir.Var("u", Int64)
  b_out = ir.Var("out_buf", BufType(Float32))
  fn_known_true = ir.Function(
    name="known_true_inval",
    params=[v_u],
    body=[
      ir.Assign(v_n, ir.Const(4, Int64)),
      ir.If(ir.Const(True, Bool), then=[ir.Assign(v_n, v_u)], orelse=[]),
      ir.Alloc(b_out, v_n),
      ir.Release(b_out),
    ],
    results=[],
    scope=ir.Scope("fn"),
  )
  rep_known_true = estimate_peak_footprint(fn_known_true)
  assert b_out.name in rep_known_true.unknown_allocs

  # Unknown branch: equal constants agree, mismatched/unknown invalidates
  v_flag = ir.Var("flag", Bool)
  v_n2 = ir.Var("n2", Int64)
  b_eq = ir.Var("eq_buf", BufType(Float32))
  fn_unk_agree = ir.Function(
    name="unk_agree",
    params=[v_flag],
    body=[
      ir.If(v_flag, then=[ir.Assign(v_n2, ir.Const(8, Int64))], orelse=[ir.Assign(v_n2, ir.Const(8, Int64))]),
      ir.Alloc(b_eq, v_n2),
      ir.Release(b_eq),
    ],
    results=[],
    scope=ir.Scope("fn"),
  )
  rep_agree = estimate_peak_footprint(fn_unk_agree)
  assert rep_agree.unknown_allocs == ()
  assert rep_agree.peak_temp_bytes == 32

  v_n3 = ir.Var("n3", Int64)
  b_disagree = ir.Var("disagree_buf", BufType(Float32))
  fn_unk_disagree = ir.Function(
    name="unk_disagree",
    params=[v_flag, v_u],
    body=[
      ir.Assign(v_n3, ir.Const(4, Int64)),
      ir.If(v_flag, then=[ir.Assign(v_n3, ir.Const(4, Int64))], orelse=[ir.Assign(v_n3, v_u)]),
      ir.Alloc(b_disagree, v_n3),
      ir.Release(b_disagree),
    ],
    results=[],
    scope=ir.Scope("fn"),
  )
  rep_disagree = estimate_peak_footprint(fn_unk_disagree)
  assert b_disagree.name in rep_disagree.unknown_allocs


def test_vram_peak_monitor_enforces_physical_cap_and_telemetry():
  """PR #276 review regression: _VramPeakMonitor & _verify_physical_vram_cap MUST fail on
  missing/errored telemetry (UNVERIFIED) or observed peak delta exceeding budget + overhead,
  and record polling interval + allocator high-water marks when passing."""
  import time

  from tools.modal_oom_stress import _verify_physical_vram_cap, _VramPeakMonitor

  # 1. Monitor error / missing telemetry -> UNVERIFIED (never silently PASS!)
  def _boom():
    raise RuntimeError("driver query failed")

  with _VramPeakMonitor(enabled=True, interval_s=0.002, mem_info_fn=_boom) as mon_err:
    pass
  assert mon_err.sample_count == 0
  assert len(mon_err.errors) >= 1
  with pytest.raises(RuntimeError, match="UNVERIFIED"):
    _verify_physical_vram_cap("err_case", mon_err, budget_bytes=1024**3, permitted_overhead_bytes=0)

  # 2. Over-budget physical VRAM delta -> FAIL (AssertionError)
  total = 16 * 1024**3
  seq = iter([total - 1 * 1024**3, total - 5 * 1024**3, total - 2 * 1024**3])
  last = [total - 2 * 1024**3]

  def _mem_over():
    try:
      last[0] = next(seq)
    except StopIteration:
      pass
    return last[0], total

  def _alloc_stats():
    return {
      "parakeet_arena_bytes": 256 * 1024**2,
      "parakeet_freelist_bytes": 64 * 1024**2,
      "parakeet_splitk_ws_bytes": 0,
      "cupy_used_bytes": 128 * 1024**2,
      "cupy_total_bytes": 512 * 1024**2,
    }

  with _VramPeakMonitor(enabled=True, interval_s=0.002, mem_info_fn=_mem_over, alloc_stats_fn=_alloc_stats) as mon_over:
    time.sleep(0.02)
  assert mon_over.sample_count >= 2
  assert mon_over.peak_delta_bytes == 4 * 1024**3
  assert mon_over.allocator_peak["parakeet_arena_bytes"] == 256 * 1024**2
  assert mon_over.allocator_peak["cupy_total_bytes"] == 512 * 1024**2
  with pytest.raises(AssertionError, match="exceeds cap"):
    _verify_physical_vram_cap("over_case", mon_over, budget_bytes=3 * 1024**3, permitted_overhead_bytes=512 * 1024**2)

  # 3. Within cap -> PASS
  assert (
    _verify_physical_vram_cap("ok_case", mon_over, budget_bytes=4 * 1024**3, permitted_overhead_bytes=512 * 1024**2)
    == "PASS"
  )


# ---------------------------------------------------------------------------
# 2. CUDA pairwise_1nn_large footprint accuracy (R=65, 129, 512, 513) & chunking
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX")
@pytest.mark.parametrize("n_r", [65, 129, 512, 513])
def test_pairwise_1nn_cuda_footprint_exact_and_chunk_within_budget(n_r, monkeypatch):
  """Verify tile_summary_65 & tile_summary_66 are exact (N * ceil(R / 64) * itemsize)
  for multiples & non-multiples of 64, with zero unknown_allocs and strictly safe chunking."""
  import parakeet.api as par_api
  from parakeet.backends.cuda import CudaDevice

  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  par_api._backends.pop("cuda", None)
  CudaDevice._instance = None
  try:

    class _ShapeOnlyArray:
      """Zero-allocation shape stub so CI runners with <=16 GiB RAM can test 18+ GiB footprints."""

      def __init__(self, shape: tuple[int, ...], dtype):
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.ndim = len(self.shape)

      def __getitem__(self, key):
        if isinstance(key, slice):
          start, stop, step = key.indices(self.shape[0])
          return _ShapeOnlyArray((len(range(start, stop, step)), *self.shape[1:]), self.dtype)
        if isinstance(key, tuple):
          new_shape = list(self.shape)
          for ax, k in enumerate(key):
            if isinstance(k, slice):
              start, stop, step = k.indices(self.shape[ax])
              new_shape[ax] = len(range(start, stop, step))
          return _ShapeOnlyArray(tuple(new_shape), self.dtype)
        raise TypeError(f"unsupported key {key!r}")

    n_q = 140_625_000 if n_r == 512 else 1_000_000
    d = 32
    q_spec = np.empty((256, d), dtype=np.float32)
    q = _ShapeOnlyArray((n_q, d), np.float32)
    r = np.empty((n_r, d), dtype=np.float32)

    j_1nn = par.jit(_pairwise_1nn, backend="cuda")
    spec = j_1nn.specialize(q_spec, r)
    rep = estimate_peak_footprint(spec.function, [q, r])

    assert rep.unknown_allocs == (), f"unexpected unknown_allocs={rep.unknown_allocs}"

    ref_tiles = math.ceil(n_r / 64)
    expected_f32 = n_q * ref_tiles * 4
    expected_i64 = n_q * ref_tiles * 8
    expected_out = n_q * 8

    by_size = sorted((b.nbytes for b in rep.buffers if b.kind == "intermediate" and b.name.startswith("tile_summary")))
    assert by_size == [expected_f32, expected_i64], f"R={n_r}: expected {[expected_f32, expected_i64]}, got {by_size}"
    assert rep.peak_temp_bytes == expected_f32 + expected_i64 + expected_out

    # Verify _choose_chunk_size keeps TRUE peak bytes strictly within budget
    budget = 4 * 1024**3 if n_r == 512 else 32 * 1024**2
    chunk_sz = _choose_chunk_size(spec.function, (q, r), [True, False], 0, n_q, budget, rep.peak_bytes)
    assert chunk_sz is not None and 1 <= chunk_sz < n_q
    chunk_rep = estimate_peak_footprint(spec.function, [q[:chunk_sz], r])
    assert chunk_rep.unknown_allocs == ()
    assert chunk_rep.peak_bytes <= budget

    # Also verify conditional gpart/gcpart branch inside ir.If when Q is small enough to split and ref_tiles >= 1024
    if n_r == 512:
      q_small = np.empty((64, d), dtype=np.float32)
      r_big = np.empty((65536, d), dtype=np.float32)
      rep_br = estimate_peak_footprint(spec.function, [q_small, r_big])
      assert rep_br.unknown_allocs == ()
      br_names = {b.name for b in rep_br.buffers}
      assert any(name.startswith("gpart") for name in br_names)
      assert any(name.startswith("gcpart") for name in br_names)
  finally:
    par_api._backends.pop("cuda", None)
    CudaDevice._instance = None


# ---------------------------------------------------------------------------
# 3. Out-of-core streaming: MLP VJP (incl. uneven tail), X.T @ Y, sum(X, axis=0)
# ---------------------------------------------------------------------------


def test_vram_budget_streams_mlp_grad_xty_and_sum_axis0():
  """Stream 2-stage MLP VJP par.grad wrt (W1, W2), value_and_grad, bias grads,
  X.T @ Y, and np.sum(X, axis=0) under 1 MiB budget on 8 MiB input."""
  rng = np.random.default_rng(272)
  n, d_in, d_hid, d_out = 32768, 64, 32, 16  # X is 8 MiB
  x = rng.normal(size=(n, d_in)).astype(np.float32)
  y = rng.normal(size=(n, d_hid)).astype(np.float32)  # 4 MiB
  w1 = (rng.normal(size=(d_in, d_hid)) * 0.1).astype(np.float32)
  b1 = (rng.normal(size=(d_hid,)) * 0.1).astype(np.float32)
  w2 = (rng.normal(size=(d_hid, d_out)) * 0.1).astype(np.float32)
  b2 = (rng.normal(size=(d_out,)) * 0.1).astype(np.float32)

  ref_dw1, ref_dw2 = _numpy_mlp_grad_ref(x, w1, w2)
  ref_loss = float(np.sum(np.maximum(x.astype(np.float64) @ w1.astype(np.float64), 0.0) @ w2.astype(np.float64)))
  ref_bias = _j_mlp_bias_grad(x, w1, b1, w2, b2)
  ref_xty = (x.astype(np.float64).T @ y.astype(np.float64)).astype(np.float32)
  ref_sum0 = np.sum(x.astype(np.float64), axis=0).astype(np.float32)
  ref_max0 = np.max(x, axis=0)

  budget = 1 * 1024 * 1024  # 1 MiB on 8 MiB input -> >= 8 chunks
  with par.options(vram_budget_bytes=budget):
    got_dw1, got_dw2 = _j_mlp_grad(x, w1, w2)
    got_loss, (got_vg_dw1, got_vg_dw2) = _j_mlp_vg(x, w1, w2)
    got_bias = _j_mlp_bias_grad(x, w1, b1, w2, b2)
    got_xty = _j_xty(x, y)
    got_sum0 = _j_sum_axis0(x)
    got_max0 = _j_max_axis0(x)

  np.testing.assert_allclose(got_dw1, ref_dw1, rtol=1e-3, atol=1e-2)
  np.testing.assert_allclose(got_dw2, ref_dw2, rtol=1e-3, atol=1e-2)
  np.testing.assert_allclose(float(got_loss), ref_loss, rtol=1e-3, atol=1e-2)
  np.testing.assert_allclose(got_vg_dw1, ref_dw1, rtol=1e-3, atol=1e-2)
  np.testing.assert_allclose(got_vg_dw2, ref_dw2, rtol=1e-3, atol=1e-2)
  for got_g, ref_g in zip(got_bias, ref_bias, strict=True):
    np.testing.assert_allclose(got_g, ref_g, rtol=1e-3, atol=1e-2)
  np.testing.assert_allclose(got_xty, ref_xty, rtol=1e-3, atol=1e-2)
  np.testing.assert_allclose(got_sum0, ref_sum0, rtol=1e-3, atol=1e-2)
  np.testing.assert_array_equal(got_max0, ref_max0)


def test_mlp_grad_short_unequal_final_microbatch():
  """Explicitly verify MLP VJP streaming when N is NOT divisible by chunk_sz
  (e.g. N=100 split into uneven microbatches with a short final tail chunk),
  checking BOTH gradient arrays against an independent pure-NumPy reference."""
  rng = np.random.default_rng(27200)
  n, d_in, d_hid, d_out = 100, 32, 16, 8
  # Make final tail rows have 10x larger magnitude so dropping or mis-weighting the tail fails loudly!
  x = rng.normal(size=(n, d_in)).astype(np.float32)
  x[90:] *= np.float32(10.0)
  w1 = (rng.normal(size=(d_in, d_hid)) * 0.2).astype(np.float32)
  w2 = (rng.normal(size=(d_hid, d_out)) * 0.2).astype(np.float32)

  spec = _j_mlp_grad.specialize(x, w1, w2)
  full_rep = estimate_peak_footprint(spec.function, [x, w1, w2])
  # Pick a budget that forces ~3-4 uneven chunks with a non-empty short final chunk (100 % chunk_sz != 0)
  budget = int(full_rep.peak_bytes * 0.42)
  chunk_sz = _choose_chunk_size(spec.function, (x, w1, w2), [True, False, False], 0, n, budget, full_rep.peak_bytes)
  assert chunk_sz is not None and 1 <= chunk_sz < n
  assert n % chunk_sz != 0, f"expected uneven final microbatch, got n={n}, chunk_sz={chunk_sz}"

  ref_dw1, ref_dw2 = _numpy_mlp_grad_ref(x, w1, w2)
  with par.options(vram_budget_bytes=budget):
    got_dw1, got_dw2 = _j_mlp_grad(x, w1, w2)

  np.testing.assert_allclose(got_dw1, ref_dw1, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_dw2, ref_dw2, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 4. Negative soundness tests (globally normalized mean & batch-coupled ops)
# ---------------------------------------------------------------------------


def test_vram_budget_rejects_mean_and_batch_coupled_ops_with_unequal_chunks():
  """Weighted-mean ops (mean, grad(mean)) stream accurately via (sum, count) merging even
  on prime/unequal chunks, while batch-coupled ops and nonlinear post-reductions MUST still
  cleanly raise MemoryError."""
  rng = np.random.default_rng(27201)
  n, d_in, d_hid, d_out = 1003, 32, 16, 8  # prime N guarantees unequal chunk sizes
  x = rng.normal(size=(n, d_in)).astype(np.float32)
  x[-50:] *= np.float32(8.0)  # emphasize uneven tail
  w1 = (rng.normal(size=(d_in, d_hid)) * 0.1).astype(np.float32)
  w2 = (rng.normal(size=(d_hid, d_out)) * 0.1).astype(np.float32)

  ref_mean0 = np.mean(x.astype(np.float64), axis=0).astype(np.float32)
  ref_dw1, ref_dw2 = _numpy_mlp_grad_ref(x, w1, w2)
  denom = float(n * d_out)

  budget = 32 * 1024  # 32 KiB on 125 KiB X -> forces ~5 unequal chunks
  with par.options(vram_budget_bytes=budget):
    got_mean0 = _j_mean_axis0(x)
    got_dw1, got_dw2 = _j_mlp_mean_grad(x, w1, w2)
    with pytest.raises(MemoryError):
      _j_batch_norm(x)
    with pytest.raises(MemoryError):
      _j_centered_sum_sq(x)
    with pytest.raises(MemoryError):
      _j_sq_sum_grad(x, w1)

  np.testing.assert_allclose(got_mean0, ref_mean0, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_dw1, (ref_dw1.astype(np.float64) / denom).astype(np.float32), rtol=1e-3, atol=1e-4)
  np.testing.assert_allclose(got_dw2, (ref_dw2.astype(np.float64) / denom).astype(np.float32), rtol=1e-3, atol=1e-4)


# ---------------------------------------------------------------------------
# 5. Native CUDA runtime allocator counters, eviction, OOM retry & Graph safety
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_native_cuda_rt_allocator_stats_eviction_oom_retry_and_graph_recapture():
  """Verify allocator-level counters, idle arena/freelist eviction, CUDA Graph invalidation
  & clean re-capture after eviction, and automatic OOM retry on cuMemAlloc failure."""
  from parakeet.backends.cuda_rt import NativeCudaRuntime, ParakeetCuKDesc

  class Buf(ctypes.Structure):
    _fields_ = [
      ("data", ctypes.c_void_p),
      ("nbytes", ctypes.c_int64),
      ("refcount", ctypes.c_int64),
      ("flags", ctypes.c_int64),
    ]

  class Ctx(ctypes.Structure):
    _fields_ = [("b0", ctypes.c_void_p), ("b1", ctypes.c_void_p)]

  class KernelNodeParams(ctypes.Structure):
    _fields_ = [
      ("func", ctypes.c_void_p),
      ("gridDimX", ctypes.c_uint32),
      ("gridDimY", ctypes.c_uint32),
      ("gridDimZ", ctypes.c_uint32),
      ("blockDimX", ctypes.c_uint32),
      ("blockDimY", ctypes.c_uint32),
      ("blockDimZ", ctypes.c_uint32),
      ("sharedMemBytes", ctypes.c_uint32),
      ("kernelParams", ctypes.POINTER(ctypes.c_void_p)),
      ("extra", ctypes.c_void_p),
      ("kern", ctypes.c_void_p),
      ("ctx", ctypes.c_void_p),
    ]

  class MemsetNodeParams(ctypes.Structure):
    _fields_ = [
      ("dst", ctypes.c_uint64),
      ("pitch", ctypes.c_size_t),
      ("value", ctypes.c_uint32),
      ("elementSize", ctypes.c_uint32),
      ("width", ctypes.c_size_t),
      ("height", ctypes.c_size_t),
    ]

  rt = NativeCudaRuntime(init_driver=False)
  lib = rt.lib
  dispatch = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)(
    rt.dispatch_address
  )

  next_dptr = [0x10000000]
  next_handle = [500]
  live_dptrs: dict[int, int] = {}
  fail_next_alloc = [False]
  stats = {"frees": [], "g_destroy": 0, "g_exec_destroy": 0, "g_launch": 0, "alloc_fails": 0}

  LAUNCH_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
  )
  ALLOC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
  FREE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64)
  MEMSET_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_size_t, ctypes.c_void_p)
  HTOD_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
  DTOH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
  SYNC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_CREATE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32)
  G_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_ADD_K_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.POINTER(KernelNodeParams),
  )
  G_ADD_M_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.POINTER(MemsetNodeParams),
    ctypes.c_void_p,
  )
  G_INST_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint64)
  G_EXEC_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_LAUNCH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)
  G_SET_K_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(KernelNodeParams))
  G_SET_M_T = ctypes.CFUNCTYPE(
    ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(MemsetNodeParams), ctypes.c_void_p
  )
  FB_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)

  @LAUNCH_T
  def mock_launch(*_a):
    return 0

  @ALLOC_T
  def mock_alloc(out_p, nbytes):
    if fail_next_alloc[0]:
      fail_next_alloc[0] = False
      stats["alloc_fails"] += 1
      return 2  # CUDA_ERROR_OUT_OF_MEMORY
    dptr = next_dptr[0]
    next_dptr[0] += ((nbytes + 0xFFFF) // 0x10000) * 0x10000 + 0x10000
    live_dptrs[dptr] = nbytes
    out_p[0] = dptr
    return 0

  @FREE_T
  def mock_free(dptr):
    live_dptrs.pop(dptr, None)
    stats["frees"].append(dptr)
    return 0

  @MEMSET_T
  def mock_memset(*_a):
    return 0

  @HTOD_T
  def mock_htod(*_a):
    return 0

  @DTOH_T
  def mock_dtoh(*_a):
    return 0

  @SYNC_T
  def mock_sync(_s):
    return 0

  @G_CREATE_T
  def mock_g_create(out_g, _fl):
    h = next_handle[0]
    next_handle[0] += 1
    out_g[0] = h
    return 0

  @G_DESTROY_T
  def mock_g_destroy(_g):
    stats["g_destroy"] += 1
    return 0

  @G_ADD_K_T
  def mock_g_add_k(out_n, *_a):
    h = next_handle[0]
    next_handle[0] += 1
    out_n[0] = h
    return 0

  @G_ADD_M_T
  def mock_g_add_m(out_n, *_a):
    h = next_handle[0]
    next_handle[0] += 1
    out_n[0] = h
    return 0

  @G_INST_T
  def mock_g_inst(out_e, *_a):
    h = next_handle[0]
    next_handle[0] += 1
    out_e[0] = h
    return 0

  @G_EXEC_DESTROY_T
  def mock_g_exec_destroy(_e):
    stats["g_exec_destroy"] += 1
    return 0

  @G_LAUNCH_T
  def mock_g_launch(*_a):
    stats["g_launch"] += 1
    return 0

  @G_SET_K_T
  def mock_g_set_k(*_a):
    return 0

  @G_SET_M_T
  def mock_g_set_m(*_a):
    return 0

  @FB_T
  def mock_fb(k, *_a):
    raise AssertionError(f"unexpected python fallback kernel={k}")

  lib.parakeet_cu_init_custom(
    ctypes.cast(mock_launch, ctypes.c_void_p),
    ctypes.cast(mock_alloc, ctypes.c_void_p),
    ctypes.cast(mock_free, ctypes.c_void_p),
    ctypes.cast(mock_memset, ctypes.c_void_p),
    ctypes.cast(mock_htod, ctypes.c_void_p),
    ctypes.cast(mock_dtoh, ctypes.c_void_p),
    ctypes.cast(mock_sync, ctypes.c_void_p),
  )
  lib.parakeet_cu_init_graph_custom(
    ctypes.cast(mock_g_create, ctypes.c_void_p),
    ctypes.cast(mock_g_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_add_k, ctypes.c_void_p),
    ctypes.cast(mock_g_add_m, ctypes.c_void_p),
    ctypes.cast(mock_g_inst, ctypes.c_void_p),
    ctypes.cast(mock_g_exec_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_launch, ctypes.c_void_p),
    ctypes.cast(mock_g_set_k, ctypes.c_void_p),
    ctypes.cast(mock_g_set_m, ctypes.c_void_p),
  )

  descs = (ParakeetCuKDesc * 2)()
  for i in range(2):
    descs[i].cu_fn = 0x5000 + i * 0x10
    descs[i].is_map = 1
    descs[i].block_threads = 256
    descs[i].n_bufs = 2
    descs[i].buf_offsets[0] = Ctx.b0.offset
    descs[i].buf_offsets[1] = Ctx.b1.offset
    descs[i].buf_written[0] = 0
    descs[i].buf_written[1] = 1

  SYNTH_BASE = 0xD000000000000000
  host_in = (ctypes.c_uint8 * 4096)()
  host_out = (ctypes.c_uint8 * 4096)()
  host_extra = (ctypes.c_uint8 * 16384)()

  def run_step(call_key: int, extra_size: int = 0):
    lib.parakeet_cu_begin_call(
      0xDEAD, 40, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 2, 0x100, 0x200, 0x300, 0x400, 16
    )
    lib.parakeet_cu_begin_call_ex(call_key, 1, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_in), 0x20000000, 4096, 0, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_out), 0x30000000, 4096, 1, 0)
    b_in = Buf(ctypes.addressof(host_in), 4096, 1, 0)
    b_out = Buf(ctypes.addressof(host_out), 4096, 1, 0)
    b_dev = Buf(SYNTH_BASE | (0 << 24) | 1, 65536, 1, 16 | 32 | 2)

    if extra_size > 0:
      b_ex = Buf(ctypes.addressof(host_extra), extra_size, 1, 2)
      c0 = Ctx(ctypes.addressof(b_in), ctypes.addressof(b_ex))
      assert dispatch(0, ctypes.addressof(c0), 1024, 4) == 0
    else:
      c0 = Ctx(ctypes.addressof(b_in), ctypes.addressof(b_dev))
      assert dispatch(0, ctypes.addressof(c0), 1024, 4) == 0
      c1 = Ctx(ctypes.addressof(b_dev), ctypes.addressof(b_out))
      assert dispatch(1, ctypes.addressof(c1), 1024, 4) == 0
      assert dispatch(-2, b_dev.data, 0, 0) == 0

    out_d, out_i = (ctypes.c_int32 * 2)(), (ctypes.c_int32 * 2)()
    out_s = (ctypes.c_int64 * 7)()
    out_en, out_ek = ctypes.c_int32(0), (ctypes.c_int32 * 16)()
    lib.parakeet_cu_end_call(out_d, out_i, 2, out_s, ctypes.byref(out_en), out_ek)
    p1 = (ctypes.c_int64 * 4)()
    lib.parakeet_cu_get_phase1_stats(p1)
    return tuple(p1), tuple(out_s)

  # Steps 1-3: warm up arena + CUDA Graph capture + replay
  key_a = 0x27200001
  p1_1, st_1 = run_step(key_a)
  assert st_1[4] == 0
  ps_after_1 = rt.pool_stats()
  assert ps_after_1["parakeet_arena_bytes"] >= 65536
  assert ps_after_1["parakeet_freelist_bytes"] >= 65536  # Step 1 dev-only alloc returned to freelist

  p1_2, st_2 = run_step(key_a)
  assert st_2[4] == 0 and p1_2[0] == 1 and p1_2[1] == 1  # arena hit + graph recorded & launched
  p1_3, st_3 = run_step(key_a)
  assert st_3[4] == 0 and p1_3[0] == 1 and p1_3[1] == 1  # graph replayed

  # Evict idle cached arenas & freelist blocks
  freed = rt.release_cached_arenas()
  assert freed >= 131072
  ps_evicted = rt.pool_stats()
  assert ps_evicted["parakeet_arena_bytes"] == 0
  assert ps_evicted["parakeet_freelist_bytes"] == 0
  assert ps_evicted["parakeet_eviction_count"] == 1
  assert ps_evicted["parakeet_evicted_bytes_total"] == freed
  assert stats["g_destroy"] >= 1 and stats["g_exec_destroy"] >= 1
  assert len(live_dptrs) == 0

  # Subsequent calls MUST cleanly re-pack arena, re-capture graph, and replay with ZERO fallback!
  p1_r1, st_r1 = run_step(key_a)
  p1_r2, st_r2 = run_step(key_a)
  p1_r3, st_r3 = run_step(key_a)
  assert st_r1[4] == 0 and st_r2[4] == 0 and st_r3[4] == 0
  assert p1_r2[0] == 1 and p1_r2[1] == 1
  assert p1_r3[0] == 1 and p1_r3[1] == 1

  # Simulate CUDA_ERROR_OUT_OF_MEMORY on a brand-new bucket size while arena+freelist are idle:
  # parakeet_pool_alloc MUST automatically evict idle cached blocks and retry cleanly!
  fail_next_alloc[0] = True
  _, st_oom = run_step(0x27200002, extra_size=16384)
  assert st_oom[4] == 0, f"OOM retry should have succeeded without fallback, got {st_oom}"
  assert stats["alloc_fails"] == 1
  assert rt.pool_stats()["parakeet_eviction_count"] >= 2

  # Clean up mock pool allocations
  rt.release_cached_arenas()
  assert len(live_dptrs) == 0

  # Verify budget-mode exact allocation (parakeet_cu_set_exact_alloc(1)): allocates exact byte size
  # (zero power-of-2 bucket rounding) and frees immediately at end_call with zero freelist retention!
  alloc_sizes: list[int] = []
  orig_alloc = mock_alloc

  @ALLOC_T
  def mock_alloc_track(out_p, nbytes):
    alloc_sizes.append(int(nbytes))
    return orig_alloc(out_p, nbytes)

  lib.parakeet_cu_init_custom(
    ctypes.cast(mock_launch, ctypes.c_void_p),
    ctypes.cast(mock_alloc_track, ctypes.c_void_p),
    ctypes.cast(mock_free, ctypes.c_void_p),
    ctypes.cast(mock_memset, ctypes.c_void_p),
    ctypes.cast(mock_htod, ctypes.c_void_p),
    ctypes.cast(mock_dtoh, ctypes.c_void_p),
    ctypes.cast(mock_sync, ctypes.c_void_p),
  )
  lib.parakeet_cu_begin_call(
    0xDEAD, 40, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 2, 0x100, 0x200, 0x300, 0x400, 16
  )
  lib.parakeet_cu_begin_call_ex(0x27200003, 0, 0)
  lib.parakeet_cu_set_exact_alloc(1)
  b_in_ex = Buf(ctypes.addressof(host_in), 4096, 1, 0)
  b_odd = Buf(ctypes.addressof(host_extra), 5000, 1, 2)  # non-bucket size (bucket would round to 6144!)
  c_ex = Ctx(ctypes.addressof(b_in_ex), ctypes.addressof(b_odd))
  assert dispatch(0, ctypes.addressof(c_ex), 1024, 4) == 0
  out_d, out_i = (ctypes.c_int32 * 2)(), (ctypes.c_int32 * 2)()
  out_s = (ctypes.c_int64 * 7)()
  out_en, out_ek = ctypes.c_int32(0), (ctypes.c_int32 * 16)()
  lib.parakeet_cu_end_call(out_d, out_i, 0, out_s, ctypes.byref(out_en), out_ek)
  assert out_s[4] == 0
  assert 5000 in alloc_sizes, f"expected exact 5000-byte alloc, got {alloc_sizes}"
  assert len(live_dptrs) == 0, "exact_alloc buffers must be freed immediately at end_call"
  assert rt.pool_stats()["parakeet_freelist_bytes"] == 0
  assert rt.pool_stats()["parakeet_arena_bytes"] == 0


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX C++ toolchain")
def test_cuda_simulator_release_cached_arenas_and_budget_streaming(tmp_path):
  """Verify release_cached_cuda_arenas() & cuda_allocator_stats() work cleanly on simulated CUDA
  and do not break normal execution or out-of-core streaming."""
  code = """
import numpy as np
import parakeet as par
from parakeet.backends.cuda import cuda_allocator_stats, release_cached_cuda_arenas

@par.jit(backend="cuda")
def add_one(x):
  return x + np.float32(1.0)

x = np.arange(4096, dtype=np.float32)
got1 = np.asarray(add_one(x))
np.testing.assert_allclose(got1, x + 1.0)

stats = cuda_allocator_stats()
assert isinstance(stats, dict) and "parakeet_arena_bytes" in stats and "cupy_total_bytes" in stats
assert release_cached_cuda_arenas() >= 0

with par.options(vram_budget_bytes=8192):
  got2 = np.asarray(add_one(x))
np.testing.assert_allclose(got2, x + 1.0)
print("OK")
"""
  script = tmp_path / "sim_issue_272.py"
  script.write_text(code)
  env = os.environ.copy()
  env["PARAKEET_CUDA_SIMULATE"] = "1"
  proc = subprocess.run(
    [sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=180, check=False
  )
  assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
  assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# 6. Local small deterministic execution of the #274 out-of-core stress harness
# ---------------------------------------------------------------------------


def test_modal_oom_stress_harness_local_deterministic_fixture():
  """Run the exact assertion suite in tools/modal_oom_stress.py locally on its small
  deterministic fixture (including uneven final chunks, exact periodic int32 scan carries,
  non-uniform MLP gradients against NumPy, negative mean checks, and warm + cold 1-NN)."""
  from tools.modal_oom_stress import run_oom_stress_suite

  records = run_oom_stress_suite(scale="small", backend="c", run_cold_1nn=True)
  names = [r.name for r in records]
  assert names == [
    "case1_affine_relu_map",
    "case2_sum_sq_reduce",
    "case3_xty_reduce",
    "case4_periodic_int32_scan",
    "case5_softmax_2d",
    "case6_negative_soundness",
    "case7_mlp_vjp_grad",
    "case7b_mean_axis0",
    "case7c_mlp_mean_vjp_grad",
    "case8a_1nn_warm",
    "case8b_1nn_cold",
    "case9_scatter_add_hist",
    "case10_filter_gt_thresh",
  ]
  for r in records:
    expected_status = "EXPECTED_REFUSAL" if r.name == "case6_negative_soundness" else "PASS"
    assert r.status == expected_status
    assert r.unknown_allocs == ()
    assert r.host_input_bytes > 0
    if r.name != "case6_negative_soundness":
      assert r.num_chunks >= 2
      assert r.predicted_chunk_bytes <= r.budget_bytes
      assert r.tail_chunk != r.chunk_sz, (
        f"{r.name}: expected uneven final chunk (extent={r.extent}, chunk={r.chunk_sz})"
      )

  from tools.modal_oom_stress import _format_records

  summary = _format_records(records)
  assert "12 passed, 1 expected_refusal, 0 failed" in summary
  assert "[EXPECTED_REFUSAL] case6_negative_soundness" in summary
  assert "host_in=" in summary and "pred_unchunked=" in summary
  assert "budget=" in summary and "cap=" in summary and "dev_total=" in summary
  assert "gpu(launches=" in summary


def test_modal_oom_stress_cuda_dispatch_trace_and_default_threshold_cooperative_gpu(monkeypatch):
  """Verify #274 follow-ups under simulated CUDA with DEFAULT device_threshold=32768:
  1. Cooperative GPU plans (shared_tile X.T @ Y / X @ W, column_reduce mean(axis=0),
     warp_reduce softmax) dispatch to the GPU instead of silently falling back to CPU
     when c.total < 1024 (the bug behind case3_xty_reduce's 0.00 GiB VRAM delta on T4).
  2. Tiny 8x8 matmuls whose total work < device_threshold still stay on CPU.
  3. CaseRecord captures non-zero launches and transferred H2D/D2H bytes on CUDA,
     case6_negative_soundness is classified EXPECTED_REFUSAL with 0 launches, and
     _verify_cuda_dispatch rejects silent 0-launch CPU fallbacks.
  """
  import os
  import sys

  if sys.platform == "win32":
    pytest.skip("CUDA simulator requires POSIX")
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  assert os.environ["PARAKEET_CUDA_SIMULATE"] == "1"

  from parakeet.backends.cuda import CudaDevice
  from tools.modal_oom_stress import (
    _verify_cuda_dispatch,
    _xty_reduce,
    run_oom_stress_suite,
  )

  # 1. Tiny 8x8 matmul stays on CPU under default device_threshold=32768
  j_tiny = par.jit(_xty_reduce, backend="cuda")
  a_tiny = np.ones((8, 8), dtype=np.float32)
  b_tiny = np.ones((8, 8), dtype=np.float32)
  with par.options(backend="cuda", blas=False, device_threshold=32768):
    dev0 = CudaDevice._instance
    l0 = dev0.launches if dev0 is not None else 0
    np.testing.assert_allclose(j_tiny(a_tiny, b_tiny), a_tiny.T @ b_tiny, rtol=1e-5, atol=1e-5)
    dev1 = CudaDevice._instance
    assert (dev1.launches if dev1 is not None else 0) == l0

  # 2. Full small OOM stress suite on simulated CUDA with default device_threshold=32768
  #    (blas=False so the 512 KiB local budget is not exceeded by a 32 MiB cuBLASLt workspace)
  with par.options(backend="cuda", blas=False, device_threshold=32768):
    records = run_oom_stress_suite(scale="small", backend="cuda", run_cold_1nn=False)

  by_name = {r.name: r for r in records}
  assert by_name["case6_negative_soundness"].status == "EXPECTED_REFUSAL"
  assert by_name["case6_negative_soundness"].cuda_launches == 0
  assert by_name["case6_negative_soundness"].cuda_vendor_calls == 0

  # Previously-falling-back cooperative cases MUST record real GPU launches + transfer bytes
  for name in ("case1_affine_relu_map", "case3_xty_reduce", "case5_softmax_2d", "case7b_mean_axis0", "case8a_1nn_warm"):
    rec = by_name[name]
    assert rec.status == "PASS"
    assert rec.cuda_launches + rec.cuda_vendor_calls > 0, f"{name} had 0 GPU dispatches"
    assert rec.cuda_uploads > 0 and rec.cuda_upload_bytes > 0, f"{name} missing H2D transfer trace"
    assert rec.cuda_downloads > 0 and rec.cuda_download_bytes > 0, f"{name} missing D2H transfer trace"

  # 3. _verify_cuda_dispatch MUST raise on silent 0-launch CPU fallback under backend="cuda"
  with pytest.raises(AssertionError, match="silent CPU fallback"):
    _verify_cuda_dispatch(
      "case3_xty_reduce",
      "cuda",
      {"launches": 0, "vendor_calls": 0, "uploads": 0, "downloads": 0, "upload_bytes": 0, "download_bytes": 0},
    )


def test_modal_oom_stress_cli_exits_nonzero_on_failure(monkeypatch):
  """_cli() must exit non-zero if any record has a status outside (PASS, EXPECTED_REFUSAL)."""
  import sys

  from tools import modal_oom_stress as mod

  bad_rec = mod.CaseRecord(
    name="case_bad",
    status="FAIL",
    elapsed_s=0.01,
    extent=10,
    chunk_sz=5,
    num_chunks=2,
    tail_chunk=5,
    predicted_full_bytes=100,
    predicted_chunk_bytes=50,
    budget_bytes=64,
    permitted_overhead_bytes=0,
    unknown_allocs=(),
    allocator_before={},
    allocator_peak={},
    allocator_after={},
    baseline_device_used_bytes=0,
    vram_peak_bytes=0,
    peak_delta_bytes=0,
    vram_total_bytes=0,
    poll_interval_s=0.0,
    sample_count=0,
    monitor_errors=(),
  )
  monkeypatch.setattr(mod, "run_oom_stress_suite", lambda **_kw: [bad_rec])
  monkeypatch.setattr(sys, "argv", ["modal_oom_stress.py", "--local"])
  assert mod._cli() == 1
