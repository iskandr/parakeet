"""Tests for the Precompiled C Host Plan Executor (libparakeet_exec.so in core/) (#763)."""

from __future__ import annotations

import ctypes
import gc
import math
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from parakeet.backends import host_plan_exec as hpe
from parakeet.backends import toolchain
from parakeet.ndtypes import (
  BFloat16,
  Bool,
  BufType,
  Float16,
  Float32,
  Float64,
  Int8,
  Int16,
  Int32,
  Int64,
  UInt8,
  UInt16,
  UInt32,
  UInt64,
)
from parakeet.syntax import ir
from parakeet.syntax.ops import I


def test_host_plan_executor_builds_in_core_and_runs_zero_gcc(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
  import parakeet as par

  isolated_cache = tmp_path / "cache"
  monkeypatch.setenv("PARAKEET_CACHE_DIR", str(isolated_cache))
  monkeypatch.setattr(par.config, "cache_dir", str(isolated_cache))
  hpe._reset_host_plan_executor_cache()
  try:
    lib, so_path = hpe.load_host_plan_executor(force_rebuild=True)
    assert so_path.exists()
    assert so_path.parent == toolchain.core_cache_dir()
    assert so_path.parent == isolated_cache / "core"
    assert lib.parakeet_exec_abi_version() == 1
    assert lib.parakeet_exec_op_sizeof() == ctypes.sizeof(hpe.ParakeetExecOp)

    # Default par.clear_cache() clears user/ while preserving libparakeet_exec in core/
    par.clear_cache()
    assert so_path.exists()

    # Once libparakeet_exec is cached in core/, compiling & running brand-new HostPlans
    # must invoke 0 C compiler calls (0 ms host gcc build time).
    def _forbid_gcc(*_args, **_kwargs):
      raise AssertionError("toolchain.compile_shared must not be called for cached HostPlan execution")

    monkeypatch.setattr(toolchain, "compile_shared", _forbid_gcc)

    a = ir.Var("a", I)
    b = ir.Var("b", I)
    xf = ir.Var("xf", Float64)
    c = ir.Var("c", I)
    d = ir.Var("d", I)
    yf = ir.Var("yf", Float64)
    fn = ir.Function(
      name="scalar_math_plan",
      params=[a, b, xf],
      body=[
        ir.Assign(c, ir.Prim("add", (ir.Prim("mul", (a, b), I), ir.Const(7, I)), I)),
        ir.Assign(
          d,
          ir.Prim(
            "select",
            (ir.Prim("gt", (a, b), ir.Bool), ir.Prim("floordiv", (c, b), I), ir.Prim("mod", (c, b), I)),
            I,
          ),
        ),
        ir.Assign(
          yf, ir.Prim("add", (ir.Cast(d, Float64), ir.Prim("mul", (xf, ir.Const(2.5, Float64)), Float64)), Float64)
        ),
      ],
      results=[c, d, yf],
      scope=ir.Scope("scalar_math"),
    )
    plan = hpe.compile_host_plan(fn)
    assert plan is not None
    assert plan.run((10, 3, 1.5)) == (37, 12, pytest.approx(12.0 + 3.75))
    assert plan.run((2, 5, -4.0)) == (17, 2, pytest.approx(2.0 - 10.0))
  finally:
    hpe._reset_host_plan_executor_cache()


def test_host_plan_bounds_check_exception_parity_and_cleanup() -> None:
  n = ir.Var("n", I)
  idx = ir.Var("idx", I)
  tmp_buf = ir.Var("tmp_buf", BufType(Float32))
  ok_cond = ir.Var("ok_cond", ir.Bool)
  fn = ir.Function(
    name="bounds_check_plan",
    params=[n, idx],
    body=[
      # Allocate an owned buffer BEFORE the failing Check to exercise leak-free cleanup
      ir.Alloc(tmp_buf, n, zero=True),
      ir.Assign(
        ok_cond,
        ir.Prim("and", (ir.Prim("ge", (idx, ir.Const(0, I)), ir.Bool), ir.Prim("lt", (idx, n), ir.Bool)), ir.Bool),
      ),
      ir.Check(
        ok_cond,
        ir.ErrorInfo("IndexError", "index {0} is out of bounds for axis 0 with size {1}"),
        args=(idx, n),
      ),
      ir.Release(tmp_buf),
    ],
    results=[idx],
    scope=ir.Scope("bounds"),
  )
  plan = hpe.compile_host_plan(fn)
  assert plan is not None
  assert plan.run((10, 4)) == (4,)
  with pytest.raises(IndexError, match="index 12 is out of bounds for axis 0 with size 10"):
    plan.run((10, 12))
  with pytest.raises(IndexError, match="index -1 is out of bounds for axis 0 with size 10"):
    plan.run((10, -1))


def test_host_plan_parloop_worker_and_cuda_graph_symbolic_chunk() -> None:
  n_c = ir.Var("n_c", I)
  x_buf = ir.Var("x", BufType(Float32))
  y_buf = ir.Var("y", BufType(Float32))
  c_v, s_v, e_v, i_v = ir.Var("c", I), ir.Var("s", I), ir.Var("e", I), ir.Var("i", I)
  loop = ir.ParLoop(
    n_c,
    ir.Const(1, I),
    c_v,
    s_v,
    e_v,
    [
      ir.ForRange(
        i_v,
        s_v,
        e_v,
        ir.Const(1, I),
        [ir.Store(y_buf, i_v, ir.Prim("mul", (ir.Load(x_buf, i_v), ir.Const(3.0, Float32)), Float32))],
        ir.Scope("fl"),
      )
    ],
    ir.Scope("pl"),
  )
  off_v = ir.Var("x_off", I)
  fn = ir.Function(
    name="chunk_scale",
    params=[ir.ArrayParam(x_buf, off_v, (n_c,), None)],
    body=[
      ir.Alloc(y_buf, n_c, zero=False),
      loop,
    ],
    results=[ir.ArrayResult(y_buf, ir.Const(0, I), (n_c,), (ir.Const(1, I),), Float32)],
    scope=ir.Scope("chunk_scale"),
  )

  # 1. Worker dispatch with varying runtime symbolic chunk_len n_c (no recompilation)
  worker_plan = hpe.compile_host_plan(fn, kernel_dispatch="worker")
  assert worker_plan is not None

  def _run_worker(wid: int, ptrs: list[int]) -> int:
    assert wid == 0 and len(ptrs) == 3
    n_val = ctypes.c_int64.from_address(ptrs[0]).value
    src_a = np.ctypeslib.as_array((ctypes.c_float * n_val).from_address(ptrs[1]))
    dst_a = np.ctypeslib.as_array((ctypes.c_float * n_val).from_address(ptrs[2]))
    dst_a[:] = src_a * 3.0
    return 0

  for nc in (17, 256, 1029):
    inp = np.arange(nc, dtype=np.float32)
    (out,) = worker_plan.run((inp, 0, 0), worker_cb=_run_worker, chunk_len=nc)
    np.testing.assert_allclose(out, inp * 3.0, rtol=0.0, atol=0.0)

  # 2. CUDA launch callback parity (compatible with CUDA Graph capture/replay)
  cuda_plan = hpe.compile_host_plan(fn, kernel_dispatch="cuda")
  assert cuda_plan is not None
  recorded: list[tuple[int, int, int, int, int]] = []

  def _cuda_cb(kid: int, grid: int, blk: int, smem: int, ptrs: list[int]) -> int:
    recorded.append((kid, grid, blk, smem, len(ptrs)))
    n_val = ctypes.c_int64.from_address(ptrs[0]).value
    src_a = np.ctypeslib.as_array((ctypes.c_float * n_val).from_address(ptrs[1]))
    dst_a = np.ctypeslib.as_array((ctypes.c_float * n_val).from_address(ptrs[2]))
    dst_a[:] = src_a + 1.0
    return 0

  inp2 = np.linspace(0.0, 5.0, 300, dtype=np.float32)
  (out2,) = cuda_plan.run((inp2, 0, 300), cuda_launch_cb=_cuda_cb)
  np.testing.assert_allclose(out2, inp2 + 1.0, rtol=0.0, atol=0.0)
  assert recorded == [(0, 2, 256, 0, 3)]


def test_host_plan_nested_callsub_scalar_and_buffer_outputs() -> None:
  # Subplan allocates an output buffer AND an extra trailing temp buffer to verify OP_MOV_BUF tail placement
  sn = ir.Var("sn", I)
  s_out_buf = ir.Var("s_out_buf", BufType(Float32))
  s_tmp_buf = ir.Var("s_tmp_buf", BufType(Float32))
  s_doubled = ir.Var("s_doubled", I)
  sub_fn = ir.Function(
    name="sub_alloc",
    params=[sn],
    body=[
      ir.Alloc(s_out_buf, sn, zero=True),
      ir.Alloc(s_tmp_buf, sn, zero=True),
      ir.Release(s_tmp_buf),
      ir.Assign(s_doubled, ir.Prim("mul", (sn, ir.Const(2, I)), I)),
    ],
    results=[s_doubled, s_out_buf],
    scope=ir.Scope("sub"),
  )

  n = ir.Var("n", I)
  out_n = ir.Var("out_n", I)
  out_b = ir.Var("out_b", BufType(Float32))
  top_fn = ir.Function(
    name="top_caller",
    params=[n],
    body=[ir.CallSub(0, (n,), (out_n, out_b))],
    results=[out_n, out_b],
    scope=ir.Scope("top"),
    subfunctions=[sub_fn],
  )
  plan = hpe.compile_host_plan(top_fn)
  assert plan is not None
  got_n, got_buf = plan.run((16,))
  assert got_n == 32
  assert got_buf.shape == (16,)
  assert got_buf.dtype == np.float32
  np.testing.assert_array_equal(got_buf, np.zeros(16, dtype=np.float32))


def test_host_plan_returns_none_for_host_loops() -> None:
  n = ir.Var("n", I)
  i = ir.Var("i", I)
  acc = ir.Var("acc", I)
  fn = ir.Function(
    name="has_host_loop",
    params=[n],
    body=[
      ir.Assign(acc, ir.Const(0, I)),
      ir.ForRange(
        i,
        ir.Const(0, I),
        n,
        ir.Const(1, I),
        [ir.Assign(acc, ir.Prim("add", (acc, i), I))],
        ir.Scope("loop"),
      ),
    ],
    results=[acc],
    scope=ir.Scope("has_host_loop"),
  )
  assert hpe.compile_host_plan(fn) is None


def test_host_plan_parity_against_compiled_c_host_and_orchestrator() -> None:
  import parakeet as par
  from parakeet.runtime.engine import get_execution_engine

  @par.jit(backend="c")
  def _ref_scalar(a, b, x):
    c = a * b + 7
    d = c // b if a > b else c % b
    return c, d, float(d) + x * 2.5

  a = ir.Var("a", I)
  b = ir.Var("b", I)
  xf = ir.Var("xf", Float64)
  c = ir.Var("c", I)
  d = ir.Var("d", I)
  yf = ir.Var("yf", Float64)
  fn = ir.Function(
    name="parity_scalar_plan",
    params=[a, b, xf],
    body=[
      ir.Assign(c, ir.Prim("add", (ir.Prim("mul", (a, b), I), ir.Const(7, I)), I)),
      ir.Assign(
        d,
        ir.Prim(
          "select",
          (ir.Prim("gt", (a, b), ir.Bool), ir.Prim("floordiv", (c, b), I), ir.Prim("mod", (c, b), I)),
          I,
        ),
      ),
      ir.Assign(
        yf, ir.Prim("add", (ir.Cast(d, Float64), ir.Prim("mul", (xf, ir.Const(2.5, Float64)), Float64)), Float64)
      ),
    ],
    results=[c, d, yf],
    scope=ir.Scope("parity_scalar"),
  )
  plan = hpe.compile_host_plan(fn)
  assert plan is not None
  for case in ((11, 4, 2.25), (3, 8, -1.5), (9, 9, 0.0)):
    ref = _ref_scalar(*case)
    got = plan.run(case)
    assert got[0] == int(ref[0])
    assert got[1] == int(ref[1])
    assert got[2] == pytest.approx(float(ref[2]))

  # Exercise ExecutionEngine.run_host_plan_chunked with variable runtime n_c chunks
  n_c = ir.Var("n_c", I)
  scale_out = ir.Var("scale_out", I)
  chunk_fn = ir.Function(
    name="chunk_len_echo",
    params=[n_c],
    body=[ir.Assign(scale_out, ir.Prim("mul", (n_c, ir.Const(4, I)), I))],
    results=[scale_out],
    scope=ir.Scope("chunk_echo"),
  )
  chunk_plan = hpe.compile_host_plan(chunk_fn)
  assert chunk_plan is not None
  eng = get_execution_engine()
  out_chunks = eng.run_host_plan_chunked(chunk_plan, [((0,), 13), ((0,), 64), ((0,), 512)])
  assert out_chunks == [(52,), (256,), (2048,)]


def test_host_plan_callsub_result_slots_and_nested_calls() -> None:
  # Exact #783 reproducer: later result needs temporaries interleaved with earlier outputs
  x, a, b = [ir.Var(n, I) for n in ("x", "a", "b")]
  sub = ir.Function("sub", [x], [], [x, ir.Prim("add", (x, ir.Const(1, I)), I)], ir.Scope("sub"))
  top = ir.Function(
    "top",
    [x],
    [ir.CallSub(0, (x,), (a, b))],
    [a, b],
    ir.Scope("top"),
    subfunctions=[sub],
  )
  assert hpe.compile_host_plan(sub).run((257,)) == (257, 258)
  assert hpe.compile_host_plan(top).run((257,)) == (257, 258)

  # Multiple same-kind results, mixed scalar types, constants, and nested CallSub (top -> mid -> leaf)
  lx = ir.Var("lx", I)
  lf = ir.Var("lf", Float64)
  leaf = ir.Function(
    "leaf",
    [lx, lf],
    [],
    [
      lx,
      ir.Prim("add", (lx, ir.Const(10, I)), I),
      ir.Const(99, I),
      lf,
      ir.Prim("mul", (lf, ir.Const(2.5, Float64)), Float64),
      ir.Prim("gt", (lx, ir.Const(0, I)), Bool),
      ir.Cast(lx, Int8),
      ir.Cast(lx, Float32),
    ],
    ir.Scope("leaf"),
  )

  mx = ir.Var("mx", I)
  mf = ir.Var("mf", Float64)
  m0, m1, m2 = [ir.Var(n, I) for n in ("m0", "m1", "m2")]
  m3, m4 = [ir.Var(n, Float64) for n in ("m3", "m4")]
  m5 = ir.Var("m5", Bool)
  m6 = ir.Var("m6", Int8)
  m7 = ir.Var("m7", Float32)
  m_buf = ir.Var("m_buf", BufType(Float32))
  mid = ir.Function(
    "mid",
    [mx, mf],
    [
      ir.CallSub(0, (mx, mf), (m0, m1, m2, m3, m4, m5, m6, m7)),
      ir.Alloc(m_buf, ir.Const(4, I), zero=True),
    ],
    [
      m0,
      ir.Prim("add", (m1, m2), I),
      m3,
      ir.Prim("add", (m4, ir.Const(1.25, Float64)), Float64),
      m5,
      m6,
      m7,
      m_buf,
    ],
    ir.Scope("mid"),
    subfunctions=[leaf],
  )

  tx = ir.Var("tx", I)
  tf = ir.Var("tf", Float64)
  t0, t1 = ir.Var("t0", I), ir.Var("t1", I)
  t2, t3 = ir.Var("t2", Float64), ir.Var("t3", Float64)
  t4 = ir.Var("t4", Bool)
  t5 = ir.Var("t5", Int8)
  t6 = ir.Var("t6", Float32)
  t7 = ir.Var("t7", BufType(Float32))
  outer = ir.Function(
    "outer",
    [tx, tf],
    [ir.CallSub(0, (tx, tf), (t0, t1, t2, t3, t4, t5, t6, t7))],
    [t0, t1, t2, t3, t4, t5, t6, t7],
    ir.Scope("outer"),
    subfunctions=[mid],
  )
  plan_nested = hpe.compile_host_plan(outer)
  assert plan_nested is not None
  o0, o1, o2, o3, o4, o5, o6, o7 = plan_nested.run((16777217, 3.0))
  assert o0 == 16777217
  assert o1 == 16777217 + 10 + 99
  assert o2 == pytest.approx(3.0)
  assert o3 == pytest.approx(3.0 * 2.5 + 1.25)
  assert o4 == 1
  assert o5 == 1  # (int8)16777217 == 1
  assert o6 == 16777216.0  # (float32)16777217 == 16777216.0
  np.testing.assert_array_equal(o7, np.zeros(4, dtype=np.float32))

  # Check failure inside CallSub propagates exact ErrorInfo and frees caller's owned buffers
  cx = ir.Var("cx", I)
  c_out = ir.Var("c_out", I)
  c_buf = ir.Var("c_buf", BufType(Float32))
  chk_sub = ir.Function(
    "chk_sub",
    [cx],
    [
      ir.Check(
        ir.Prim("ge", (cx, ir.Const(0, I)), Bool),
        ir.ErrorInfo("ValueError", "negative value {0}"),
        args=(cx,),
      )
    ],
    [cx],
    ir.Scope("chk_sub"),
  )
  chk_top = ir.Function(
    "chk_top",
    [cx],
    [
      ir.Alloc(c_buf, ir.Const(8, I), zero=True),
      ir.CallSub(0, (cx,), (c_out,)),
      ir.Release(c_buf),
    ],
    [c_out],
    ir.Scope("chk_top"),
    subfunctions=[chk_sub],
  )
  chk_plan = hpe.compile_host_plan(chk_top)
  assert chk_plan is not None
  assert chk_plan.run((5,)) == (5,)
  with pytest.raises(ValueError, match="negative value -7"):
    chk_plan.run((-7,))


def test_host_plan_scalar_casts_and_arithmetic_semantics() -> None:
  def _run_unary(v: ir.Var, expr: ir.Expr, val):
    fn = ir.Function("f", [v], [], [expr], ir.Scope("f"))
    plan = hpe.compile_host_plan(fn)
    assert plan is not None
    return plan.run((val,))

  # Exact #784 reproducer
  x = ir.Var("x", I)
  assert _run_unary(x, ir.Cast(x, Int8), 257) == (1,)
  assert _run_unary(x, ir.Cast(x, Float32), 16777217) == (16777216.0,)

  # Width / signedness cast matrix
  assert _run_unary(x, ir.Cast(x, Int8), 128) == (-128,)
  assert _run_unary(x, ir.Cast(x, Int8), -129) == (127,)
  assert _run_unary(x, ir.Cast(x, UInt8), -1) == (255,)
  assert _run_unary(x, ir.Cast(x, UInt8), 256) == (0,)
  assert _run_unary(x, ir.Cast(x, Int16), 32768) == (-32768,)
  assert _run_unary(x, ir.Cast(x, UInt16), -1) == (65535,)
  assert _run_unary(x, ir.Cast(x, Int32), 2**31) == (-(2**31),)
  assert _run_unary(x, ir.Cast(x, UInt32), -1) == (2**32 - 1,)
  assert _run_unary(x, ir.Cast(x, Bool), 42) == (1,)
  assert _run_unary(x, ir.Cast(x, Bool), 0) == (0,)

  yf = ir.Var("yf", Float64)
  assert _run_unary(yf, ir.Cast(yf, Bool), 0.5) == (1,)
  assert _run_unary(yf, ir.Cast(yf, Bool), 0.0) == (0,)
  assert _run_unary(yf, ir.Cast(yf, Bool), float("nan")) == (1,)
  assert _run_unary(yf, ir.Cast(yf, Float32), 1.0 + 2.0**-24) == (1.0,)
  assert _run_unary(yf, ir.Cast(yf, Int8), 257.9) == (1,)
  assert _run_unary(yf, ir.Cast(yf, Int64), -3.7) == (-3,)
  assert _run_unary(yf, ir.Cast(yf, Int64), float("nan")) == (-(2**63),)

  # Float64 and Float32 floordiv & mod including negative operands & signed zero
  for ft, np_t in ((Float64, np.float64), (Float32, np.float32)):
    va, vb = ir.Var("a", ft), ir.Var("b", ft)
    p_fd = hpe.compile_host_plan(ir.Function("fd", [va, vb], [], [ir.Prim("floordiv", (va, vb), ft)], ir.Scope("fd")))
    p_md = hpe.compile_host_plan(ir.Function("md", [va, vb], [], [ir.Prim("mod", (va, vb), ft)], ir.Scope("md")))
    assert p_fd is not None and p_md is not None
    for av, bv in (
      (5.0, 2.0),
      (-5.0, 2.0),
      (5.0, -2.0),
      (-5.0, -2.0),
      (-6.0, 2.0),
      (6.0, -2.0),
      (1.0, 2.0),
      (-1.0, 2.0),
      (1.0, -2.0),
      (-1.0, -2.0),
      (7.5, -2.5),
    ):
      (got_fd,) = p_fd.run((av, bv))
      (got_md,) = p_md.run((av, bv))
      exp_fd = float(np_t(av) // np_t(bv))
      exp_md = float(np_t(av) % np_t(bv))
      assert got_fd == exp_fd
      assert got_md == exp_md
      if exp_md == 0.0:
        assert math.copysign(1.0, got_md) == math.copysign(1.0, exp_md)

  # Float32 arithmetic preserves 32-bit rounding
  f32_a, f32_b = ir.Var("a", Float32), ir.Var("b", Float32)
  p_f32_add = hpe.compile_host_plan(
    ir.Function("f32_add", [f32_a, f32_b], [], [ir.Prim("add", (f32_a, f32_b), Float32)], ir.Scope("f"))
  )
  assert p_f32_add is not None
  assert p_f32_add.run((16777216.0, 1.0)) == (16777216.0,)

  # Int64 floordiv & mod on negative operands, INT64_MIN // -1, and div-by-0 safety
  ia, ib = ir.Var("a", I), ir.Var("b", I)
  p_ifd = hpe.compile_host_plan(ir.Function("ifd", [ia, ib], [], [ir.Prim("floordiv", (ia, ib), I)], ir.Scope("ifd")))
  p_imd = hpe.compile_host_plan(ir.Function("imd", [ia, ib], [], [ir.Prim("mod", (ia, ib), I)], ir.Scope("imd")))
  assert p_ifd is not None and p_imd is not None
  for av, bv in ((7, 2), (-7, 2), (7, -2), (-7, -2), (-6, 2), (6, -2), (0, 3), (0, -3)):
    assert p_ifd.run((av, bv)) == (av // bv,)
    assert p_imd.run((av, bv)) == (av % bv,)
  assert p_ifd.run((-(2**63), -1)) == (-(2**63),)
  assert p_imd.run((-(2**63), -1)) == (0,)
  assert p_ifd.run((5, 0)) == (0,)
  assert p_imd.run((5, 0)) == (0,)

  # Narrow Int8 wrap-around arithmetic matches NumPy int8
  i8a, i8b = ir.Var("a", Int8), ir.Var("b", Int8)
  p_i8_add = hpe.compile_host_plan(
    ir.Function("i8_add", [i8a, i8b], [], [ir.Prim("add", (i8a, i8b), Int8)], ir.Scope("f"))
  )
  assert p_i8_add is not None
  assert p_i8_add.run((100, 100)) == (-56,)

  # Unsupported scalar types (UInt64, Float16, BFloat16) and narrow shifts cleanly decline
  assert hpe.compile_host_plan(ir.Function("u64", [x], [], [ir.Cast(x, UInt64)], ir.Scope("f"))) is None
  assert hpe.compile_host_plan(ir.Function("f16", [yf], [], [ir.Cast(yf, Float16)], ir.Scope("f"))) is None
  assert hpe.compile_host_plan(ir.Function("bf16", [yf], [], [ir.Cast(yf, BFloat16)], ir.Scope("f"))) is None
  assert (
    hpe.compile_host_plan(ir.Function("i8shl", [i8a, i8b], [], [ir.Prim("lshift", (i8a, i8b), Int8)], ir.Scope("f")))
    is None
  )


def test_host_plan_array_result_descriptors_and_views() -> None:
  # Exact #785 reproducer: nonzero offset + step=2 slice
  b = ir.Var("b", BufType(Float32))
  one, two = ir.Const(1, I), ir.Const(2, I)
  fn_step = ir.Function("view_step", [b], [], [ir.ArrayResult(b, one, (two,), (two,), Float32)], ir.Scope("f"))
  (got_step,) = hpe.compile_host_plan(fn_step).run((np.arange(6, dtype=np.float32),))
  np.testing.assert_array_equal(got_step, np.array([1.0, 3.0], dtype=np.float32))

  # Transpose (2, 3) -> (3, 2) with strides (1, 3)
  fn_tr = ir.Function(
    "view_tr",
    [b],
    [],
    [ir.ArrayResult(b, ir.Const(0, I), (ir.Const(3, I), ir.Const(2, I)), (ir.Const(1, I), ir.Const(3, I)), Float32)],
    ir.Scope("f"),
  )
  (got_tr,) = hpe.compile_host_plan(fn_tr).run((np.arange(6, dtype=np.float32),))
  np.testing.assert_array_equal(got_tr, np.arange(6, dtype=np.float32).reshape(2, 3).T)

  # Negative strides: 1D reverse, 1D step=-2, and 2D reverse-both
  fn_neg = ir.Function(
    "view_neg",
    [b],
    [],
    [
      ir.ArrayResult(b, ir.Const(5, I), (ir.Const(6, I),), (ir.Const(-1, I),), Float32),
      ir.ArrayResult(b, ir.Const(5, I), (ir.Const(3, I),), (ir.Const(-2, I),), Float32),
      ir.ArrayResult(
        b,
        ir.Const(5, I),
        (ir.Const(2, I), ir.Const(3, I)),
        (ir.Const(-3, I), ir.Const(-1, I)),
        Float32,
      ),
    ],
    ir.Scope("f"),
  )
  r1, r2, r3 = hpe.compile_host_plan(fn_neg).run((np.arange(6, dtype=np.float32),))
  np.testing.assert_array_equal(r1, np.array([5, 4, 3, 2, 1, 0], dtype=np.float32))
  np.testing.assert_array_equal(r2, np.array([5, 3, 1], dtype=np.float32))
  np.testing.assert_array_equal(r3, np.arange(6, dtype=np.float32).reshape(2, 3)[::-1, ::-1])

  # Empty views (including negative offset on empty reverse), 0-D view, and broadcast stride=0 view
  fn_special = ir.Function(
    "view_special",
    [b],
    [],
    [
      ir.ArrayResult(b, ir.Const(-1, I), (ir.Const(0, I),), (ir.Const(-1, I),), Float32),
      ir.ArrayResult(b, ir.Const(0, I), (ir.Const(0, I), ir.Const(3, I)), (ir.Const(3, I), ir.Const(1, I)), Float32),
      ir.ArrayResult(b, ir.Const(3, I), (), (), Float32),
      ir.ArrayResult(b, ir.Const(2, I), (ir.Const(4, I),), (ir.Const(0, I),), Float32),
    ],
    ir.Scope("f"),
  )
  e1, e2, v0d, vbcast = hpe.compile_host_plan(fn_special).run((np.arange(6, dtype=np.float32),))
  assert e1.shape == (0,) and e1.dtype == np.float32
  assert e2.shape == (0, 3) and e2.dtype == np.float32
  assert v0d.shape == () and v0d.dtype == np.float32 and float(v0d) == 3.0
  np.testing.assert_array_equal(vbcast, np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32))

  # Owned temporary Alloc buffer returned as strided view (reconstructed before storage is freed)
  tmp = ir.Var("tmp", BufType(Float32))
  n_v, c_v, s_v, e_v = [ir.Var(s, I) for s in ("n", "c", "s", "e")]
  fill_loop = ir.ParLoop(
    n_v, ir.Const(1, I), c_v, s_v, e_v, [ir.Store(tmp, s_v, ir.Const(0.0, Float32))], ir.Scope("p")
  )
  fn_owned = ir.Function(
    "owned_view",
    [n_v],
    [ir.Alloc(tmp, n_v, zero=False), fill_loop],
    [ir.ArrayResult(tmp, ir.Const(1, I), (ir.Const(2, I),), (ir.Const(2, I),), Float32)],
    ir.Scope("f"),
  )
  plan_owned = hpe.compile_host_plan(fn_owned, kernel_dispatch="worker")
  assert plan_owned is not None

  def _fill_cb(_wid: int, ptrs: list[int]) -> int:
    nv = ctypes.c_int64.from_address(ptrs[0]).value
    dst = np.ctypeslib.as_array((ctypes.c_float * nv).from_address(ptrs[1]))
    dst[:] = np.arange(nv, dtype=np.float32) * 10.0
    return 0

  (got_owned,) = plan_owned.run((6,), worker_cb=_fill_cb)
  np.testing.assert_array_equal(got_owned, np.array([10.0, 30.0], dtype=np.float32))


def test_host_plan_parloop_mixed_scalar_slot_collision_and_permutations() -> None:
  # Exact #796 reproducer under both parameter permutations [i, alpha, n, y] and [alpha, n, i, y]
  for perm_name in ("i_alpha_n_y", "alpha_n_i_y"):
    n, iv, chunk, start, stop = [ir.Var(s, I) for s in ("n", "i", "chunk", "start", "stop")]
    y = ir.Var("y", BufType(Float64))
    alpha = ir.Var("alpha", Float64)
    val = ir.Prim("add", (ir.Cast(iv, Float64), alpha), Float64)
    loop = ir.ParLoop(n, ir.Const(1, I), chunk, start, stop, [ir.Store(y, start, val)], ir.Scope("pl"))
    params = [iv, alpha, n, y] if perm_name == "i_alpha_n_y" else [alpha, n, iv, y]
    fn = ir.Function(f"f_{perm_name}", params, [loop], [], ir.Scope("f"))

    for dispatch in ("worker", "cuda"):
      plan = hpe.compile_host_plan(fn, kernel_dispatch=dispatch)
      assert plan is not None
      assert plan.kernel_specs[0]["n_args"] == 4
      assert plan.arg_kinds == [hpe.ARG_I64, hpe.ARG_I64, hpe.ARG_F64, hpe.ARG_BUF]

      out_arr = np.zeros(4, dtype=np.float64)
      call_args = (7, 0.25, 4, out_arr) if perm_name == "i_alpha_n_y" else (0.25, 4, 7, out_arr)
      seen: list[tuple[int, int, float]] = []

      def _exec_ptrs(ptrs: list[int]) -> int:
        assert len(ptrs) == 4
        n_val = ctypes.c_int64.from_address(ptrs[0]).value
        i_val = ctypes.c_int64.from_address(ptrs[1]).value
        a_val = ctypes.c_double.from_address(ptrs[2]).value
        dst = np.ctypeslib.as_array((ctypes.c_double * n_val).from_address(ptrs[3]))
        seen.append((n_val, i_val, a_val))
        dst[:] = float(i_val) + a_val
        return 0

      if dispatch == "worker":
        plan.run(call_args, worker_cb=lambda _wid, ptrs: _exec_ptrs(ptrs))
      else:
        plan.run(call_args, cuda_launch_cb=lambda _kid, _g, _b, _s, ptrs: _exec_ptrs(ptrs))
      assert seen == [(4, 7, 0.25)]
      np.testing.assert_allclose(out_arr, np.full(4, 7.25, dtype=np.float64), rtol=0.0, atol=0.0)


def test_host_plan_executor_single_core_artifact_clear_cache_and_root_switch(tmp_path) -> None:
  import parakeet as par

  dir_a = tmp_path / "a"
  dir_b = tmp_path / "b"
  try:
    with par.options(cache_dir=str(dir_a)):
      _, path_a = hpe.load_host_plan_executor()
      core_files = [p.name for p in path_a.parent.iterdir() if p.is_file()]
      assert len(core_files) == 1
      assert path_a.parent == toolchain.core_cache_dir()
      assert path_a.name.startswith("parakeet_host_plan_exec_")

      # Ordinary clear_cache (include_core=False) preserves the core executor binary
      par.clear_cache()
      assert path_a.exists()

      # Explicit include_core=True deletes the binary and resets the in-process handle cache
      toolchain.clear_cache(include_core=True)
      assert not path_a.exists()

    # Switching cache_dir compiles & loads from the new core_cache_dir()
    with par.options(cache_dir=str(dir_b)):
      _, path_b = hpe.load_host_plan_executor()
      assert path_b.exists()
      assert path_b.parent == toolchain.core_cache_dir()
      assert path_b.parent == dir_b / "core"

    # Switching back to dir_a creates/uses dir_a/core rather than leaking dir_b/core
    with par.options(cache_dir=str(dir_a)):
      _, path_a2 = hpe.load_host_plan_executor()
      assert path_a2.exists()
      assert path_a2.parent == toolchain.core_cache_dir()
      assert path_a2.parent == dir_a / "core"
  finally:
    hpe._reset_host_plan_executor_cache()


def test_host_plan_jit_automatic_cpu_dispatch_and_fallback(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
  import parakeet as par
  from parakeet.api import get_backend
  from parakeet.backends.c import CModule

  isolated_cache = tmp_path / "jit_cache"
  with par.options(cache_dir=str(isolated_cache)):
    # Warm the single core executor binary and default CPU backend runtime once
    hpe.load_host_plan_executor()
    get_backend("auto").runtime()

    # After warming core/, eligible loop-free @par.jit CPU specializations must do 0 gcc builds
    def _forbid_gcc(*_args, **_kwargs):
      raise AssertionError("toolchain.compile_shared must not be called for eligible loop-free CPU specializations")

    @par.jit(backend="c")
    def plus_one(n):
      return n + 1

    @par.jit(backend="c")
    def scalar_casts_and_divmod(x, y):
      return np.int8(x), np.float32(x), y // 2.0, y % 2.0, x > 0

    @par.jit(backend="c")
    def view_ops(arr):
      return arr[1::2], arr[::-1]

    @par.jit(backend="c")
    def transpose_op(mat):
      return mat.T

    @par.jit(backend="c")
    def empty_view_op(arr):
      return arr[5:2]

    @par.jit(backend="c")
    def row_checked(mat, idx):
      return mat[idx]

    @par.jit(backend="c")
    def alloc_dual_views():
      a = np.zeros((2, 3), dtype=np.float32)
      return a, a.T

    @par.jit(backend="c")
    def alloc_then_checked_row(idx):
      a = np.zeros((4, 3), dtype=np.float32)
      return a[idx]

    @par.jit(backend="c")
    def checked_idiv(a, b):
      return a // b

    @par.jit(backend="auto")
    def auto_plus_two(n):
      return n + 2

    with monkeypatch.context() as mp:
      mp.setattr(toolchain, "compile_shared", _forbid_gcc)

      with patch.object(hpe, "compile_host_plan", wraps=hpe.compile_host_plan) as builder:
        assert plus_one(3) == 4
        spec = plus_one.specializations[0]
        assert type(spec.module) is hpe.HostPlanModule
        assert builder.call_count == 1
        assert "HostPlan" in spec.source
        assert hpe.compile_host_plan(spec.function).run((3,)) == (4,)

      assert auto_plus_two(5) == 7
      assert type(auto_plus_two.specializations[0].module) is hpe.HostPlanModule

      i8v, f32v, fd_v, md_v, b_v = scalar_casts_and_divmod(16777217, -5.0)
      assert type(scalar_casts_and_divmod.specializations[0].module) is hpe.HostPlanModule
      assert i8v == np.int8(1) and isinstance(i8v, np.int8)
      assert f32v == np.float32(16777216.0) and isinstance(f32v, np.float32)
      assert fd_v == -3.0 and md_v == 1.0
      assert b_v is True

      # Array view results: step=2, negative stride, transpose, empty view, strided input, read-only input
      arr = np.arange(6, dtype=np.float32)
      v_step, v_rev = view_ops(arr)
      assert type(view_ops.specializations[0].module) is hpe.HostPlanModule
      np.testing.assert_array_equal(v_step, arr[1::2])
      np.testing.assert_array_equal(v_rev, arr[::-1])

      # Strided (non-contiguous) input view
      strided_in = np.arange(12, dtype=np.float32)[::2]
      vs2, vr2 = view_ops(strided_in)
      np.testing.assert_array_equal(vs2, strided_in[1::2])
      np.testing.assert_array_equal(vr2, strided_in[::-1])

      # Read-only input preserves read-only view flag
      ro_arr = np.arange(6, dtype=np.float32)
      ro_arr.flags.writeable = False
      vro_step, _ = view_ops(ro_arr)
      assert not vro_step.flags.writeable

      mat = np.arange(6, dtype=np.float32).reshape(2, 3)
      mt = transpose_op(mat)
      assert type(transpose_op.specializations[0].module) is hpe.HostPlanModule
      np.testing.assert_array_equal(mt, mat.T)

      ev = empty_view_op(arr)
      assert type(empty_view_op.specializations[0].module) is hpe.HostPlanModule
      assert ev.shape == (0,) and ev.dtype == np.float32

      # Bounds-check IndexError and ZeroDivisionError parity on HostPlanModule
      np.testing.assert_array_equal(row_checked(mat, 1), mat[1])
      assert type(row_checked.specializations[0].module) is hpe.HostPlanModule
      with pytest.raises(IndexError, match="index 5 is out of bounds for axis 0 with size 2"):
        row_checked(mat, 5)
      with pytest.raises(IndexError, match="index -3 is out of bounds for axis 0 with size 2"):
        row_checked(mat, -3)

      assert checked_idiv(-7, 2) == -4
      assert type(checked_idiv.specializations[0].module) is hpe.HostPlanModule
      with pytest.raises(ZeroDivisionError):
        checked_idiv(5, 0)

      # Owned Heap-allocated dual views share live buffer and decref cleanly on GC
      da, dat = alloc_dual_views()
      assert type(alloc_dual_views.specializations[0].module) is hpe.HostPlanModule
      da[0, 1] = 42.0
      assert float(dat[1, 0]) == 42.0
      del da, dat
      gc.collect()

      # Owned allocation before failing bounds check frees cleanly and raises IndexError
      np.testing.assert_array_equal(alloc_then_checked_row(2), np.zeros(3, dtype=np.float32))
      assert type(alloc_then_checked_row.specializations[0].module) is hpe.HostPlanModule
      with pytest.raises(IndexError, match="index 9 is out of bounds for axis 0 with size 4"):
        alloc_then_checked_row(9)

    # Dynamic fallback to CModule on host loops, ParLoops, and unsupported scalar types (UInt64)
    @par.jit(backend="c")
    def loop_sum(n):
      acc = 0
      for i in range(n):
        acc += i
      return acc

    @par.jit(backend="c")
    def parloop_add(x):
      return x + 1.0

    @par.jit(backend="c")
    def u64_add(x):
      return x + np.uint64(1)

    assert loop_sum(10) == 45
    assert type(loop_sum.specializations[0].module) is CModule

    arr_f = np.arange(8, dtype=np.float32)
    np.testing.assert_array_equal(parloop_add(arr_f), arr_f + 1.0)
    assert type(parloop_add.specializations[0].module) is CModule

    assert u64_add(np.uint64(5)) == np.uint64(6)
    assert type(u64_add.specializations[0].module) is CModule


def _make_simple_parloop_fn(name: str = "sub") -> tuple[ir.Function, ir.ParLoop]:
  n, c, i, j = [ir.Var(k, I) for k in ("n", "c", "i", "j")]
  dst = ir.Var("dst", BufType(Float64))
  loop = ir.ParLoop(n, ir.Const(1, I), c, i, j, [ir.Store(dst, i, ir.Const(1.0, Float64))], ir.Scope("loop"))
  return ir.Function(name, [n, dst], [loop], [], ir.Scope(f"{name}_s")), loop


@pytest.mark.parametrize("mode", ["worker", "cuda"])
@pytest.mark.parametrize("nested", [False, True])
def test_host_plan_kernel_descriptor_binding_direct_vs_callsub(mode: str, nested: bool) -> None:
  """Regression for #829: identical ParLoop gets identical descriptor & pointers directly or behind CallSub."""
  fn, _ = _make_simple_parloop_fn("sub")
  if nested:
    params = fn.params
    fn = ir.Function("parent", params, [ir.CallSub(0, tuple(params), ())], [], ir.Scope("p"), subfunctions=[fn])
  plan = hpe.compile_host_plan(fn, kernel_dispatch=mode)
  assert plan is not None
  assert plan.has_kernels
  seen: list[tuple[int, list[int], int | None]] = []

  def capture(kid, *args):
    ptrs = list(args[-1])
    n_val = ctypes.c_int64.from_address(ptrs[0]).value if ptrs else None
    seen.append((kid, ptrs, n_val))
    return 0

  out = np.zeros(3, dtype=np.float64)
  plan.run((3, out), worker_cb=capture, cuda_launch_cb=capture)
  assert len(seen) == 1
  kid, pointers, n_val = seen[0]
  assert len(pointers) == 2
  assert out.ctypes.data in pointers
  assert 0 <= kid < len(plan.kernel_specs)
  assert plan.kernel_specs[kid]["n_args"] == len(pointers)
  assert n_val == 3


@pytest.mark.parametrize("mode", ["worker", "cuda"])
def test_host_plan_call_tree_unique_kernel_ids_and_reused_subplan(mode: str) -> None:
  """Regression for #829: root + two distinct children + grandchild + reused subplan share one kernel table."""
  # Grandchild (2 args: n, dst)
  gn, gc_v, gi, gj = [ir.Var(k, I) for k in ("gn", "gc", "gi", "gj")]
  g_dst = ir.Var("g_dst", BufType(Float64))
  g_loop = ir.ParLoop(gn, ir.Const(1, I), gc_v, gi, gj, [ir.Store(g_dst, gi, ir.Const(5.0, Float64))], ir.Scope("gl"))
  grandchild = ir.Function("grandchild", [gn, g_dst], [g_loop], [], ir.Scope("gs"))

  # Child A (3 args: n, scale: float64, dst) + calls grandchild
  an, ac, ai, aj = [ir.Var(k, I) for k in ("an", "ac", "ai", "aj")]
  a_scale = ir.Var("a_scale", Float64)
  a_dst = ir.Var("a_dst", BufType(Float64))
  a_loop = ir.ParLoop(an, ir.Const(1, I), ac, ai, aj, [ir.Store(a_dst, ai, a_scale)], ir.Scope("al"))
  child_a = ir.Function(
    "child_a",
    [an, a_scale, a_dst],
    [ir.CallSub(0, (an, a_dst), ()), a_loop],
    [],
    ir.Scope("as"),
    subfunctions=[grandchild],
  )

  # Child B (4 args: n, bias: int64, src, dst) — reused twice by root with different arguments
  bn, b_bias, bc, bi, bj = [ir.Var(k, I) for k in ("bn", "b_bias", "bc", "bi", "bj")]
  b_src = ir.Var("b_src", BufType(Float64))
  b_dst = ir.Var("b_dst", BufType(Float64))
  b_val = ir.Prim("add", (ir.Load(b_src, bi), ir.Cast(b_bias, Float64)), Float64)
  b_loop = ir.ParLoop(bn, ir.Const(1, I), bc, bi, bj, [ir.Store(b_dst, bi, b_val)], ir.Scope("bl"))
  child_b = ir.Function("child_b", [bn, b_bias, b_src, b_dst], [b_loop], [], ir.Scope("bs"))

  # Kernel-free helper child (verifies subplan.has_kernels stays False even with shared root table)
  hn = ir.Var("hn", I)
  child_pure = ir.Function("child_pure", [hn], [], [ir.Prim("add", (hn, ir.Const(1, I)), I)], ir.Scope("hs"))

  # Root (3 args: n, src, dst) + calls child_pure, child_a, child_b twice, and runs its own ParLoop
  rn, rc, ri, rj = [ir.Var(k, I) for k in ("rn", "rc", "ri", "rj")]
  r_src = ir.Var("r_src", BufType(Float64))
  r_dst = ir.Var("r_dst", BufType(Float64))
  r_out2 = ir.Var("r_out2", BufType(Float64))
  r_plus = ir.Var("r_plus", I)
  r_loop = ir.ParLoop(rn, ir.Const(1, I), rc, ri, rj, [ir.Store(r_dst, ri, ir.Load(r_src, ri))], ir.Scope("rl"))
  root = ir.Function(
    "root",
    [rn, r_src, r_dst, r_out2],
    [
      ir.CallSub(2, (rn,), (r_plus,)),
      r_loop,
      ir.CallSub(0, (rn, ir.Const(2.5, Float64), r_dst), ()),
      ir.CallSub(1, (rn, ir.Const(10, I), r_dst, r_out2), ()),
      ir.CallSub(1, (rn, ir.Const(100, I), r_out2, r_dst), ()),
    ],
    [r_plus],
    ir.Scope("rs"),
    subfunctions=[child_a, child_b, child_pure],
  )

  plan = hpe.compile_host_plan(root, kernel_dispatch=mode)
  assert plan is not None
  assert plan.has_kernels
  assert plan.subplans[0].has_kernels
  assert plan.subplans[1].has_kernels
  assert not plan.subplans[2].has_kernels

  # All 4 distinct loops (grandchild, child_a, child_b, root) have unique IDs in root.kernel_specs
  assert len(plan.kernel_specs) == 4
  assert [s["id"] for s in plan.kernel_specs] == [0, 1, 2, 3]
  loop_to_kid = {id(s["loop"]): s["id"] for s in plan.kernel_specs}
  assert len(loop_to_kid) == 4
  kid_g = loop_to_kid[id(g_loop)]
  kid_a = loop_to_kid[id(a_loop)]
  kid_b = loop_to_kid[id(b_loop)]
  kid_r = loop_to_kid[id(r_loop)]
  assert plan.kernel_specs[kid_g]["n_args"] == 2
  assert plan.kernel_specs[kid_a]["n_args"] == 3
  assert plan.kernel_specs[kid_b]["n_args"] == 4
  assert plan.kernel_specs[kid_r]["n_args"] == 3

  events: list[tuple[int, int, tuple[Any, ...]]] = []

  def dispatch(kid: int, *rest: Any) -> int:
    ptrs: list[int] = rest[-1]
    n_val = ctypes.c_int64.from_address(ptrs[0]).value
    if kid == kid_r:
      src = np.ctypeslib.as_array((ctypes.c_double * n_val).from_address(ptrs[1]))
      dst = np.ctypeslib.as_array((ctypes.c_double * n_val).from_address(ptrs[2]))
      dst[:] = src
      events.append((kid, len(ptrs), (n_val,)))
    elif kid == kid_g:
      dst = np.ctypeslib.as_array((ctypes.c_double * n_val).from_address(ptrs[1]))
      dst[:] += 5.0
      events.append((kid, len(ptrs), (n_val,)))
    elif kid == kid_a:
      scale = ctypes.c_double.from_address(ptrs[1]).value
      dst = np.ctypeslib.as_array((ctypes.c_double * n_val).from_address(ptrs[2]))
      dst[:] *= scale
      events.append((kid, len(ptrs), (n_val, scale)))
    elif kid == kid_b:
      bias = ctypes.c_int64.from_address(ptrs[1]).value
      src = np.ctypeslib.as_array((ctypes.c_double * n_val).from_address(ptrs[2]))
      dst = np.ctypeslib.as_array((ctypes.c_double * n_val).from_address(ptrs[3]))
      dst[:] = src + float(bias)
      events.append((kid, len(ptrs), (n_val, bias)))
    else:
      return -99
    return 0

  src_arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
  dst_arr = np.zeros(4, dtype=np.float64)
  out2_arr = np.zeros(4, dtype=np.float64)
  (got_plus,) = plan.run((4, src_arr, dst_arr, out2_arr), worker_cb=dispatch, cuda_launch_cb=dispatch)
  assert got_plus == 5
  assert events == [
    (kid_r, 3, (4,)),
    (kid_g, 2, (4,)),
    (kid_a, 3, (4, 2.5)),
    (kid_b, 4, (4, 10)),
    (kid_b, 4, (4, 100)),
  ]
  # Check exact dataflow across every stage: (src + 5) * 2.5 -> +10 in out2 -> +100 in dst
  expected_out2 = (src_arr + 5.0) * 2.5 + 10.0
  np.testing.assert_allclose(out2_arr, expected_out2, rtol=0.0, atol=0.0)
  np.testing.assert_allclose(dst_arr, expected_out2 + 100.0, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("mode", ["worker", "cuda"])
def test_host_plan_rejects_unknown_kernel_id_and_mismatched_descriptor(mode: str) -> None:
  """Regression for #829: unknown kernel IDs and descriptor mismatches raise ValueError before execution."""
  fn, _ = _make_simple_parloop_fn("bad_id_fn")
  plan = hpe.compile_host_plan(fn, kernel_dispatch=mode)
  assert plan is not None
  called = 0

  def cb(*_args):
    nonlocal called
    called += 1
    return 0

  # Unknown kernel ID before materialization
  bad_id_plan = hpe.compile_host_plan(fn, kernel_dispatch=mode)
  assert bad_id_plan is not None
  for op in bad_id_plan.ops:
    if op.opcode in (hpe.OP_CALL_WORKER, hpe.OP_LAUNCH_CUDA):
      op.aux = 7
  with pytest.raises(ValueError, match="unknown kernel id 7"):
    bad_id_plan.run((3, np.zeros(3)), worker_cb=cb, cuda_launch_cb=cb)
  assert called == 0

  # Mismatched descriptor n_args before materialization
  bad_nargs_plan = hpe.compile_host_plan(fn, kernel_dispatch=mode)
  assert bad_nargs_plan is not None
  bad_nargs_plan.kernel_specs[0]["n_args"] = 5
  with pytest.raises(ValueError, match="arg count mismatch"):
    bad_nargs_plan.run((3, np.zeros(3)), worker_cb=cb, cuda_launch_cb=cb)
  assert called == 0

  # Valid run succeeds, then clearing kernel_specs after materialization is still rejected pre-execution
  assert plan.run((3, np.zeros(3)), worker_cb=cb, cuda_launch_cb=cb) == ()
  assert called == 1
  plan.kernel_specs.clear()
  with pytest.raises(ValueError, match="unknown kernel id 0"):
    plan.run((3, np.zeros(3)), worker_cb=cb, cuda_launch_cb=cb)
  assert called == 1


def _make_two_stage_parloop_fn(nested: bool = False) -> ir.Function:
  """Function allocating an owned temp buffer and running two sequential ParLoops (to verify abort)."""
  n, c1, i1, j1, c2, i2, j2 = [ir.Var(k, I) for k in ("n", "c1", "i1", "j1", "c2", "i2", "j2")]
  tmp = ir.Var("tmp", BufType(Float64))
  dst1 = ir.Var("dst1", BufType(Float64))
  dst2 = ir.Var("dst2", BufType(Float64))
  loop1 = ir.ParLoop(n, ir.Const(1, I), c1, i1, j1, [ir.Store(dst1, i1, ir.Const(1.0, Float64))], ir.Scope("l1"))
  loop2 = ir.ParLoop(n, ir.Const(1, I), c2, i2, j2, [ir.Store(dst2, i2, ir.Const(2.0, Float64))], ir.Scope("l2"))
  if not nested:
    return ir.Function("two_stage", [n, dst1, dst2], [ir.Alloc(tmp, n, zero=True), loop1, loop2], [], ir.Scope("f"))
  sub = ir.Function("stage_sub", [n, dst1], [ir.Alloc(tmp, n, zero=True), loop1], [], ir.Scope("sub"))
  parent_tmp = ir.Var("parent_tmp", BufType(Float64))
  return ir.Function(
    "two_stage_nested",
    [n, dst1, dst2],
    [ir.Alloc(parent_tmp, n, zero=True), ir.CallSub(0, (n, dst1), ()), loop2],
    [],
    ir.Scope("top"),
    subfunctions=[sub],
  )


def _make_two_stage_blas_plan() -> hpe.HostPlan:
  """Hand-constructed HostPlan with owned allocation + two OP_CALL_BLAS ops to test the BLAS exception boundary."""
  ops = [
    hpe.ParakeetExecOp(opcode=hpe.OP_ALLOC_BUF, subop=1, dst=2, a=0, imm_i64=8),
    hpe.ParakeetExecOp(opcode=hpe.OP_CALL_BLAS, aux=0, arg_offset=0, n_args=2),
    hpe.ParakeetExecOp(opcode=hpe.OP_CALL_BLAS, aux=1, arg_offset=2, n_args=2),
    hpe.ParakeetExecOp(opcode=hpe.OP_RETURN),
  ]
  return hpe.HostPlan(
    name="two_stage_blas",
    ops=ops,
    arg_pool=[0, 0, 0, 1],
    arg_kinds=[hpe.ARG_I64, hpe.ARG_BUF, hpe.ARG_I64, hpe.ARG_BUF],
    n_i_slots=1,
    n_f_slots=0,
    n_b_slots=3,
    param_slots=[("n", hpe.ARG_I64, 0, I), ("dst1", hpe.ARG_BUF, 0, Float64), ("dst2", hpe.ARG_BUF, 1, Float64)],
    result_slots=[],
    errors=[],
  )


@pytest.mark.parametrize("kind", ["worker", "cuda", "worker_nested", "blas"])
def test_host_plan_callback_exception_boundary_and_recovery(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
  """Regression for #846: unified exception boundary for worker, CUDA, and BLAS callbacks."""
  lost: list[Any] = []
  monkeypatch.setattr("sys.unraisablehook", lambda event: lost.append(event.exc_type))

  if kind == "blas":
    plan = _make_two_stage_blas_plan()
  elif kind == "worker_nested":
    plan = hpe.compile_host_plan(_make_two_stage_parloop_fn(nested=True), kernel_dispatch="worker")
  else:
    plan = hpe.compile_host_plan(_make_two_stage_parloop_fn(nested=False), kernel_dispatch=kind)
  assert plan is not None

  def _run(cb):
    dst1 = np.zeros(4, dtype=np.float64)
    dst2 = np.zeros(4, dtype=np.float64)
    res = plan.run((4, dst1, dst2), worker_cb=cb, cuda_launch_cb=cb, blas_cb=cb)
    return res, dst1, dst2

  # 1. Exact exception identity + traceback + no subsequent op + zero unraisablehook
  err = LookupError("bad callback")
  invoked: list[int] = []

  def fail_first(cid, *rest):
    invoked.append(cid)
    if len(invoked) == 1:
      raise err
    return 0

  with pytest.raises(LookupError) as got:
    _run(fail_first)
  assert got.value is err
  assert got.value.__traceback__ is not None
  assert len(invoked) == 1
  assert lost == []

  # 2. Failed status conversion (non-integer, float, overflow, and throwing __index__)
  bad_index_err = KeyError("bad status index")

  class _BadStatus:
    def __index__(self) -> int:
      raise bad_index_err

  for bad_val, expected_exc in (
    ("not-an-int", TypeError),
    (None, TypeError),
    (0.5, TypeError),
    (1 << 40, OverflowError),
    (_BadStatus(), KeyError),
  ):
    calls: list[int] = []

    def bad_status_cb(cid, *rest, _v=bad_val, _calls=calls):
      _calls.append(cid)
      return _v

    with pytest.raises(expected_exc) as got_bad:
      _run(bad_status_cb)
    if expected_exc is KeyError:
      assert got_bad.value is bad_index_err
    assert len(calls) == 1
    assert lost == []

  # 3. Ordinary nonzero return status aborts immediately and raises RuntimeError with exact rc
  nz_calls: list[int] = []

  def nonzero_cb(cid, *rest):
    nz_calls.append(cid)
    return 7

  with pytest.raises(RuntimeError, match="rc=7"):
    _run(nonzero_cb)
  assert len(nz_calls) == 1
  assert lost == []

  # 4. Subsequent clean invocation succeeds with no stale exception state and runs both stages
  ok_calls: list[int] = []

  def ok_cb(cid, *rest):
    ok_calls.append(cid)
    ptrs = rest[-1]
    n_val = ctypes.c_int64.from_address(ptrs[0]).value
    dst = np.ctypeslib.as_array((ctypes.c_double * n_val).from_address(ptrs[1]))
    dst[:] = float(len(ok_calls))
    return 0

  res, dst1, dst2 = _run(ok_cb)
  assert res == ()
  assert len(ok_calls) == 2
  np.testing.assert_array_equal(dst1, np.full(4, 1.0))
  np.testing.assert_array_equal(dst2, np.full(4, 2.0))
  assert lost == []
