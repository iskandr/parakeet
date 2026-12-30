"""Tests for the Precompiled C Host Plan Executor (libparakeet_exec.so in core/) (#763)."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from parakeet.backends import host_plan_exec as hpe
from parakeet.backends import toolchain
from parakeet.ndtypes import BufType, Float32, Float64, Int64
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
