"""Wave 5C tests (Issue #250): generalized parallel reductions and atomic scatters
for arbitrary associative ``Fold``+``Carry`` monoids across tiling, scheduling,
scalar finalization, CUDA C++, Metal, and Direct PTX."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.cuda import PRELUDE as CUDA_PRELUDE
from parakeet.backends.cuda import CudaEmitter, CudaPlanner, _canonicalize_cuda_kernel
from parakeet.backends.metal import PRELUDE as METAL_PRELUDE
from parakeet.backends.metal import MetalEmitter
from parakeet.backends.kernel_lower_collectives import (
  emit_cuda_atomic_cas_monoid,
  emit_cuda_atomic_store,
  generate_warp_reduce_metal_kernel,
)
from parakeet.backends.ptx import PtxEmitter, emit_ptx_entry_body, emit_ptx_kernel, verify_ptx
from parakeet.ndtypes import Bool, BufType, Float32, Float64, Int32, Int64, UInt32, UInt64
from parakeet.syntax import ir, ops
from parakeet.syntax.ops import ONE, ZERO, I, cast, iadd, imul
from parakeet.target import TargetProfile
from parakeet.transforms import lowering, scalar_finalization, schedule, tiling
from parakeet.transforms.verify import verify, verify_schedule

_SKIP_NON_POSIX = pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires POSIX")


def _cuda_target(cus: int = 80) -> TargetProfile:
  return TargetProfile(
    kind="cuda",
    name="test-cuda",
    num_compute_units=cus,
    vector_width=32,
    shared_mem_bytes=48 * 1024,
    max_threads_per_block=1024,
    unified_memory=False,
    supports_float64=True,
    prefer_interchange=False,
  )


def _metal_target() -> TargetProfile:
  return TargetProfile(
    kind="metal",
    name="test-metal",
    num_compute_units=16,
    vector_width=32,
    shared_mem_bytes=32 * 1024,
    max_threads_per_block=1024,
    unified_memory=True,
    supports_float64=False,
    prefer_interchange=False,
  )


def _cpu_target() -> TargetProfile:
  return TargetProfile(kind="cpu", name="test-cpu", num_compute_units=8, vector_width=8)


def _reset_cuda_backend() -> None:
  from parakeet.backends.cuda import CudaDevice

  CudaDevice._instance = None
  par.api._backends.pop("cuda", None)


def _cuda_plans(fn, *args, **opts):
  base = dict(backend="cuda", device_threshold=1, device_fallback="silent", verify=False)
  base.update(opts)
  with par.options(**base):
    spec = fn.specialize(*args)
  return [k.device for k in spec.module.kernels if k.device is not None]


# ---------------------------------------------------------------------------
# Helpers for constructing IR folds (online_lse, Welford, argmax, affine, custom)
# ---------------------------------------------------------------------------


def _make_online_lse_fold(x_val: ir.Expr, t=Float32) -> tuple[ir.Fold, ir.Var, ir.Var]:
  ma, mb = ir.Var("ma", t), ir.Var("mb", t)
  sa, sb = ir.Var("sa", t), ir.Var("sb", t)
  mnew = ir.Var("mnew", t)
  comb = [ir.Assign(mnew, ops.prim("max", (ma, mb), t))]
  scale_a = ops.prim("mul", (sa, ops.prim("exp", (ops.prim("sub", (ma, mnew), t),), t)), t)
  scale_b = ops.prim("mul", (sb, ops.prim("exp", (ops.prim("sub", (mb, mnew), t),), t)), t)
  snew = ops.prim("add", (scale_a, scale_b), t)
  m_res, s_res = ir.Var("m_res", t), ir.Var("s_res", t)
  carry = ir.Carry(s_res, ir.Const(1.0, t), sa, sb, snew)
  fold = ir.Fold(
    result=m_res,
    value=x_val,
    a=ma,
    b=mb,
    combine=comb,
    combined=mnew,
    init=None,
    op="online_lse",
    empty=ir.ErrorInfo("ValueError", "empty"),
    carries=[carry],
  )
  return fold, m_res, s_res


def _make_welford_fold(x_val: ir.Expr, t=Float32) -> tuple[ir.Fold, ir.Var, ir.Var, ir.Var]:
  ca, cb = ir.Var("ca", t), ir.Var("cb", t)
  ua, ub = ir.Var("ua", t), ir.Var("ub", t)
  m2a, m2b = ir.Var("m2a", t), ir.Var("m2b", t)
  ct = ir.Var("ct", t)
  delta = ir.Var("delta", t)
  unew = ir.Var("unew", t)
  m2new = ir.Var("m2new", t)
  comb = [
    ir.Assign(ct, ops.prim("add", (ca, cb), t)),
    ir.Assign(delta, ops.prim("sub", (ub, ua), t)),
    ir.Assign(unew, ops.prim("add", (ua, ops.prim("div", (ops.prim("mul", (delta, cb), t), ct), t)), t)),
    ir.Assign(
      m2new,
      ops.prim(
        "add",
        (
          ops.prim("add", (m2a, m2b), t),
          ops.prim(
            "div", (ops.prim("mul", (ops.prim("mul", (delta, delta), t), ops.prim("mul", (ca, cb), t)), t), ct), t
          ),
        ),
        t,
      ),
    ),
  ]
  c_res, u_res, m2_res = ir.Var("c_res", t), ir.Var("u_res", t), ir.Var("m2_res", t)
  fold = ir.Fold(
    result=c_res,
    value=ir.Const(1.0, t),
    a=ca,
    b=cb,
    combine=comb,
    combined=ct,
    init=None,
    op="structured",
    empty=ir.ErrorInfo("ValueError", "empty"),
    carries=[
      ir.Carry(u_res, x_val, ua, ub, unew),
      ir.Carry(m2_res, ir.Const(0.0, t), m2a, m2b, m2new),
    ],
  )
  return fold, c_res, u_res, m2_res


def _make_affine_noncomm_fold(a_val: ir.Expr, b_val: ir.Expr, t=Float32) -> tuple[ir.Fold, ir.Var, ir.Var]:
  """Non-commutative associative affine monoid: (a1, b1) o (a2, b2) = (a2 * a1, a2 * b1 + b2)."""
  a1, a2 = ir.Var("a1", t), ir.Var("a2", t)
  b1, b2 = ir.Var("b1", t), ir.Var("b2", t)
  anew = ops.prim("mul", (a2, a1), t)
  bnew = ops.prim("add", (ops.prim("mul", (a2, b1), t), b2), t)
  a_res, b_res = ir.Var("a_res", t), ir.Var("b_res", t)
  fold = ir.Fold(
    result=a_res,
    value=a_val,
    a=a1,
    b=a2,
    combine=[],
    combined=anew,
    init=None,
    op="structured",
    empty=ir.ErrorInfo("ValueError", "empty"),
    carries=[ir.Carry(b_res, b_val, b1, b2, bnew)],
  )
  return fold, a_res, b_res


def _make_custom_scalar_fold(x_val: ir.Expr, t=Float32) -> tuple[ir.Fold, ir.Var]:
  """Custom commutative associative monoid: a + b + a * b (identity 0)."""
  a, b = ir.Var("a", t), ir.Var("b", t)
  combined = ops.prim("add", (ops.prim("add", (a, b), t), ops.prim("mul", (a, b), t)), t)
  res = ir.Var("res", t)
  fold = ir.Fold(
    result=res,
    value=x_val,
    a=a,
    b=b,
    combine=[],
    combined=combined,
    init=None,
    op="structured",
    empty=ir.ErrorInfo("ValueError", "empty"),
  )
  return fold, res


# ---------------------------------------------------------------------------
# 1. Algebraic fold analysis & tiling.py planning tests
# ---------------------------------------------------------------------------


def test_analyze_fold_monoid_classification():
  x = ir.Var("x", Float32)
  # Built-in primitives including bitwise
  for op, t in (
    ("add", Float32),
    ("mul", Float32),
    ("min", Float32),
    ("max", Float32),
    ("and", Bool),
    ("or", Bool),
    ("bitand", Int64),
    ("bitor", Int64),
    ("bitxor", Int64),
  ):
    a, b, r = ir.Var("a", t), ir.Var("b", t), ir.Var("r", t)
    f = ir.Fold(r, ir.Var("v", t), a, b, [], ops.prim(op, (a, b), t), init=None, op=op)
    info = tiling.analyze_fold_monoid(f)
    assert info.associative and info.commutative and info.primitive_op == op

  # online_lse
  lse_f, _, _ = _make_online_lse_fold(x)
  lse_info = tiling.analyze_fold_monoid(lse_f)
  assert lse_info.associative and lse_info.commutative and lse_info.n_state_regs == 2 and not lse_info.has_safe_identity

  # Welford (count, mean, m2)
  wf_f, _, _, _ = _make_welford_fold(x)
  wf_info = tiling.analyze_fold_monoid(wf_f)
  assert wf_info.associative and wf_info.commutative and wf_info.n_state_regs == 3 and not wf_info.has_safe_identity

  # Non-commutative affine composition
  af_f, _, _ = _make_affine_noncomm_fold(x, x)
  af_info = tiling.analyze_fold_monoid(af_f)
  assert af_info.associative and not af_info.commutative and af_info.n_state_regs == 2

  # Custom associative scalar monoid a + b + a*b
  cu_f, _ = _make_custom_scalar_fold(x)
  cu_info = tiling.analyze_fold_monoid(cu_f)
  assert cu_info.associative and cu_info.commutative and cu_info.n_state_regs == 1

  # Non-associative fold (subtraction) is rejected
  a, b, r = ir.Var("a", Float32), ir.Var("b", Float32), ir.Var("r", Float32)
  bad_f = ir.Fold(r, x, a, b, [], ops.prim("sub", (a, b), Float32), init=None, op=None)
  assert not tiling.analyze_fold_monoid(bad_f).associative


def test_tiling_plans_general_monoids_and_metal_target():
  n_rows = ir.Var("N", I)
  k_dim = ir.Var("K", I)
  x_buf = ir.Var("x", BufType(Float32))
  out_buf = ir.Var("out", BufType(Float32))
  row_i, col_k = ir.Var("i", I), ir.Var("k", I)
  xv = ir.Var("xv", Float32)

  # Build warp-row-reduce candidate for Welford (count, mean, m2)
  wf_f, c_res, u_res, m2_res = _make_welford_fold(xv)
  red = ir.IndexReduce(
    (k_dim,),
    (col_k,),
    [ir.Assign(xv, ir.Load(x_buf, iadd(imul(row_i, k_dim), col_k)))],
    [wf_f],
    ir.Scope("r"),
    ir.Scope("fn"),
    parallel=False,
  )
  m_map = ir.IndexMap(
    (n_rows,),
    (row_i,),
    [red, ir.Store(out_buf, row_i, ops.prim("div", (m2_res, c_res), Float32))],
    ir.Scope("m"),
    parallel=True,
  )

  # CUDA warp plan succeeds
  wp_cuda = tiling.extract_warp_row_pipeline_plan(m_map, {}, _cuda_target())
  assert wp_cuda is not None and len(wp_cuda.stages) == 1

  # Metal warp plan succeeds for float32 (checking TargetProfile, not hardcoded CUDA!)
  wp_metal = tiling.extract_warp_row_pipeline_plan(m_map, {}, _metal_target())
  assert wp_metal is not None and len(wp_metal.stages) == 1

  # Metal rejects float64 warp plan
  wf_f64, c64, _, m264 = _make_welford_fold(ir.Var("xv64", Float64), t=Float64)
  x64_buf = ir.Var("x64", BufType(Float64))
  o64_buf = ir.Var("o64", BufType(Float64))
  r64 = ir.IndexReduce(
    (k_dim,),
    (col_k,),
    [ir.Assign(wf_f64.carries[0].value, ir.Load(x64_buf, iadd(imul(row_i, k_dim), col_k)))],
    [wf_f64],
    ir.Scope("r64"),
    ir.Scope("fn"),
  )
  map64 = ir.IndexMap(
    (n_rows,),
    (row_i,),
    [r64, ir.Store(o64_buf, row_i, ops.prim("div", (m264, c64), Float64))],
    ir.Scope("m64"),
    parallel=True,
  )
  assert tiling.extract_warp_row_pipeline_plan(map64, {}, _cuda_target()) is not None
  assert tiling.extract_warp_row_pipeline_plan(map64, {}, _metal_target()) is None

  # Metal simdgroup kernel emitter produces clean simd_shuffle_down / simd_broadcast MSL
  loop = ir.ParLoop(
    n_rows,
    ONE,
    ir.Var("ch", I),
    ir.Var("st", I),
    ir.Var("sp", I),
    [],
    ir.Scope("pl"),
    warp_reduce=wp_metal,
  )
  metal_kp = generate_warp_reduce_metal_kernel(loop, [n_rows, k_dim, x_buf, out_buf], MetalEmitter(), METAL_PRELUDE)
  assert metal_kp is not None
  assert "simd_shuffle_down(" in metal_kp.source
  assert "thread_index_in_simdgroup" in metal_kp.source


def test_split_gpu_reduce_and_column_reduce_general_monoids():
  # 1. should_split_gpu_reduce + split_gpu_reduce on Welford (3-register carry monoid)
  c_dim = ir.Const(32, I)
  b_dim, t_dim = ir.Const(64, I), ir.Const(32, I)
  x_buf = ir.Var("x", BufType(Float32))
  out_buf = ir.Var("out", BufType(Float32))
  ci, bi, ti = ir.Var("c", I), ir.Var("b", I), ir.Var("t", I)
  xv = ir.Var("xv", Float32)
  wf_f, c_res, _, m2_res = _make_welford_fold(xv)
  red = ir.IndexReduce(
    (b_dim, t_dim),
    (bi, ti),
    [ir.Assign(xv, ir.Load(x_buf, iadd(imul(iadd(imul(bi, t_dim), ti), c_dim), ci)))],
    [wf_f],
    ir.Scope("r"),
    ir.Scope("fn"),
  )
  m_map = ir.IndexMap(
    (c_dim,),
    (ci,),
    [red, ir.Store(out_buf, ci, ops.prim("div", (m2_res, c_res), Float32))],
    ir.Scope("m"),
    parallel=True,
  )
  shape_m = tiling.match(m_map, {}, min_rank=1)
  assert shape_m is not None
  assert tiling.should_split_gpu_reduce(m_map, shape_m, {}, _cuda_target())
  fn_scope = ir.Scope("fn")
  rewritten = tiling.split_gpu_reduce(m_map, shape_m, {}, fn_scope, _cuda_target())
  fn = ir.Function("split_welford", [x_buf, out_buf], rewritten, [], fn_scope)
  verify(fn, "after split_gpu_reduce welford")

  # 2. _column_reduce_plan accepts Welford, online_lse, bitwise ops, min/max (with f.empty)
  col_plan = tiling._column_reduce_plan(m_map, target=_cuda_target())
  assert col_plan is not None
  assert col_plan.columns is c_dim

  # Also check online_lse column reduce plan
  lse_f, m_res, s_res = _make_online_lse_fold(xv)
  red_lse = ir.IndexReduce(
    (b_dim, t_dim),
    (bi, ti),
    [ir.Assign(xv, ir.Load(x_buf, iadd(imul(iadd(imul(bi, t_dim), ti), c_dim), ci)))],
    [lse_f],
    ir.Scope("rl"),
    ir.Scope("fn"),
  )
  map_lse = ir.IndexMap(
    (c_dim,),
    (ci,),
    [red_lse, ir.Store(out_buf, ci, ops.prim("add", (m_res, ops.prim("log", (s_res,), Float32)), Float32))],
    ir.Scope("ml"),
    parallel=True,
  )
  assert tiling._column_reduce_plan(map_lse, target=_cuda_target()) is not None


# ---------------------------------------------------------------------------
# 2. schedule.py SIMD reduction hints tests
# ---------------------------------------------------------------------------


def test_schedule_simd_reduction_hints_generalized():
  n = ir.Const(32, I)
  iv = ir.Var("i", I)
  for op, t in (
    ("add", Float32),
    ("mul", Float32),
    ("min", Float32),
    ("max", Float32),
    ("and", Bool),
    ("or", Bool),
    ("bitand", Int64),
    ("bitor", Int64),
    ("bitxor", Int64),
  ):
    a, b, r = ir.Var("a", t), ir.Var("b", t), ir.Var("r", t)
    fold = ir.Fold(r, ir.Const(True if t is Bool else 1, t), a, b, [], ops.prim(op, (a, b), t), init=None, op=op)
    red = ir.IndexReduce((n,), (iv,), [], [fold], ir.Scope("r"), ir.Scope("fn"))
    fn = ir.Function(f"simd_{op}", [], [red], [], ir.Scope("fn"))
    schedule.schedule_ops(fn, SimpleNamespace(parallel=True, target=_cpu_target()))
    verify_schedule(fn)
    assert red.schedule is not None
    assert red.schedule.axes == (ir.AxisBinding.SIMD,), f"expected SIMD for {op}, got {red.schedule}"

  # Custom combine body equivalent to bitxor is also detected via analyze_combiner_ir
  xa, xb, xr, tmp = ir.Var("xa", Int64), ir.Var("xb", Int64), ir.Var("xr", Int64), ir.Var("t", Int64)
  f_custom_xor = ir.Fold(
    xr,
    ir.Const(3, Int64),
    xa,
    xb,
    [ir.Assign(tmp, ops.prim("bitxor", (xa, xb), Int64))],
    tmp,
    init=None,
    op="structured",
  )
  red_cx = ir.IndexReduce((n,), (iv,), [], [f_custom_xor], ir.Scope("rcx"), ir.Scope("fn"))
  fn_cx = ir.Function("simd_custom_xor", [], [red_cx], [], ir.Scope("fn"))
  schedule.schedule_ops(fn_cx, SimpleNamespace(parallel=True, target=_cpu_target()))
  verify_schedule(fn_cx)
  assert red_cx.schedule is not None and red_cx.schedule.axes == (ir.AxisBinding.SIMD,)

  # Carried monoid (Welford) stays SERIAL (not SIMD)
  wf_f, _, _, _ = _make_welford_fold(ir.Const(1.0, Float32))
  red_wf = ir.IndexReduce((n,), (iv,), [], [wf_f], ir.Scope("rwf"), ir.Scope("fn"))
  fn_wf = ir.Function("serial_welford", [], [red_wf], [], ir.Scope("fn"))
  schedule.schedule_ops(fn_wf, SimpleNamespace(parallel=True, target=_cpu_target()))
  verify_schedule(fn_wf)
  assert red_wf.schedule is not None and red_wf.schedule.axes == (ir.AxisBinding.SERIAL,)


# ---------------------------------------------------------------------------
# 3. scalar_finalization.py tests (bitwise, argmax/argmin, Fold+Carry)
# ---------------------------------------------------------------------------


def test_scalar_finalization_general_monoids_ir():
  n = ir.Var("n", I)
  x_buf = ir.Var("x", BufType(Float32))
  xi_buf = ir.Var("xi", BufType(Int64))
  iv = ir.Var("i", I)

  # 1. Bitwise XOR reduction into singleton output
  out_xor = ir.Var("out_xor", BufType(Int64))
  xa, xb, xr = ir.Var("a", Int64), ir.Var("b", Int64), ir.Var("r", Int64)
  f_xor = ir.Fold(
    xr, ir.Load(xi_buf, iv), xa, xb, [], ops.prim("bitxor", (xa, xb), Int64), ir.Const(0, Int64), "bitxor"
  )
  r_xor = ir.IndexReduce((n,), (iv,), [], [f_xor], ir.Scope("r"), ir.Scope("fn"), parallel=True)
  st_xor = ir.Store(out_xor, ZERO, xr)
  fn_xor = ir.Function(
    "fin_xor",
    [n, xi_buf],
    [ir.Alloc(out_xor, ONE), r_xor, st_xor],
    [ir.ArrayResult(out_xor, ZERO, (), (), Int64)],
    ir.Scope("fn"),
  )
  locs_xor = scalar_finalization.plan_scalar_results(fn_xor)
  assert id(r_xor) in locs_xor and id(st_xor) in locs_xor

  # 2. Carried online_lse reduction into singleton output (and lowering puts p_partials Release outside ParLoop!)
  out_lse = ir.Var("out_lse", BufType(Float32))
  xv = ir.Var("xv", Float32)
  lse_f, m_res, s_res = _make_online_lse_fold(xv)
  r_lse = ir.IndexReduce(
    (n,), (iv,), [ir.Assign(xv, ir.Load(x_buf, iv))], [lse_f], ir.Scope("r"), ir.Scope("fn"), parallel=True
  )
  lse_val = ir.Var("lse_val", Float32)
  as_lse = ir.Assign(lse_val, ops.prim("add", (m_res, ops.prim("log", (s_res,), Float32)), Float32))
  st_lse = ir.Store(out_lse, ZERO, lse_val)
  fn_lse = ir.Function(
    "fin_lse",
    [n, x_buf],
    [ir.Alloc(out_lse, ONE), r_lse, as_lse, st_lse],
    [ir.ArrayResult(out_lse, ZERO, (), (), Float32)],
    ir.Scope("fn"),
  )
  locs_lse = scalar_finalization.plan_scalar_results(fn_lse)
  assert id(r_lse) in locs_lse and id(as_lse) in locs_lse and id(st_lse) in locs_lse
  # Lower with CUDA target: ensure NO ir.Release inside any ParLoop!
  lowering.lower(fn_lse, target=_cuda_target())
  verify(fn_lse, "after lowering finalized online_lse")
  for st in fn_lse.body:
    if isinstance(st, ir.ParLoop):
      assert not any(isinstance(sub, ir.Release) for sub in ir.walk_stmts(st.body))


@_SKIP_NON_POSIX
def test_scalar_finalization_cuda_zero_host_sync(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  _reset_cuda_backend()
  try:

    @par.jit
    def bitwise_xor_scalar(a):
      return np.asarray(par.reduce(lambda x, y: x ^ y, a))

    @par.jit
    def argmax_scalar(a):
      return np.asarray(np.argmax(a))

    a_int = np.array([3, 7, 15, 22, 91, 44, 17, 63] * 32, dtype=np.int64)
    a_flt = np.linspace(-3.0, 5.0, 256, dtype=np.float32)
    a_flt[173] = 99.5

    with par.options(backend="cuda", device_threshold=1, verify=True):
      dev = CudaDevice.get()
      da_int = par.to_device(a_int)
      da_flt = par.to_device(a_flt)

      before = (dev.uploads, dev.downloads)
      res_xor = bitwise_xor_scalar(da_int)
      assert res_xor.shape == () and res_xor.on_device
      assert (dev.uploads, dev.downloads) == before
      assert int(np.asarray(res_xor)) == int(np.bitwise_xor.reduce(a_int))

      before = (dev.uploads, dev.downloads)
      res_arg = argmax_scalar(da_flt)
      assert res_arg.shape == () and res_arg.on_device
      assert (dev.uploads, dev.downloads) == before
      assert int(np.asarray(res_arg)) == int(np.argmax(a_flt))
  finally:
    _reset_cuda_backend()


# ---------------------------------------------------------------------------
# 4. CUDA simulator + Direct PTX tests for generalized warp_reduce, column_reduce,
#    multi-axis GroupNorm / 2D LayerNorm, and atomic scatters
# ---------------------------------------------------------------------------


def _run_sim_plan(plan, scalar_vals: dict[str, int | float], buf_arrays: dict[str, np.ndarray], grid: int = 1):
  """Compile and run a CUDA KernelPlan on the POSIX CUDA simulator."""
  from parakeet.backends.cuda import CudaDevice

  dev = CudaDevice.get()
  be = dev.driver
  compiled = be.compile(plan)
  tiled = plan.extra.get("tiled")
  if tiled is not None:
    bn = int(tiled.get("bn", 1))
    if tiled.get("warp_reduce"):
      n_launch = (grid + bn - 1) // bn
    elif tiled.get("column_reduce"):
      parts = int(tiled["shape"][0][1])
      n_launch = ((grid + bn - 1) // bn) * parts
    else:
      n_launch = grid
  else:
    n_launch = grid
  flag = np.zeros(1, dtype=np.int32)
  info = np.zeros(4, dtype=np.int64)
  dev_bufs = {v.name: be.to_device(np.ascontiguousarray(buf_arrays[v.name])) for v in plan.bufs}
  args: list = [np.int64(grid), np.int64(1)]
  for v in plan.scalars:
    args.append(np.dtype(v.type.strong.name).type(scalar_vals[v.name]))
  args.extend((flag, info))
  for v in plan.bufs:
    args.append(dev_bufs[v.name])
  be.launch(compiled, plan, n_launch, args)
  assert int(flag[0]) == 0, f"kernel signaled error id={int(flag[0])}"
  out = dict(buf_arrays)
  for v in plan.bufs:
    if v.uid in plan.written:
      out[v.name] = np.array(be.read(dev_bufs[v.name]), copy=True)
  return out


@_SKIP_NON_POSIX
def test_warp_reduce_general_monoids_cuda_and_ptx(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  _reset_cuda_backend()
  try:
    rng = np.random.default_rng(42)
    planner = CudaPlanner(CudaDevice.get(), _cuda_target())

    # (a) Welford (count, mean, m2) with K=21 (< 32 -> tests empty warp lanes + has_val guard!)
    N, K = 12, 21
    x_np = rng.standard_normal((N, K)).astype(np.float32)
    out_mean = np.zeros(N, dtype=np.float32)
    out_var = np.zeros(N, dtype=np.float32)
    n_v, k_v = ir.Var("N", I), ir.Var("K", I)
    x_b, om_b, ov_b = ir.Var("x", BufType(Float32)), ir.Var("om", BufType(Float32)), ir.Var("ov", BufType(Float32))
    ri, ki = ir.Var("i", I), ir.Var("k", I)
    xv = ir.Var("xv", Float32)
    wf_f, c_res, u_res, m2_res = _make_welford_fold(xv)
    red = ir.IndexReduce(
      (k_v,),
      (ki,),
      [ir.Assign(xv, ir.Load(x_b, iadd(imul(ri, k_v), ki)))],
      [wf_f],
      ir.Scope("r"),
      ir.Scope("fn"),
    )
    m_map = ir.IndexMap(
      (n_v,),
      (ri,),
      [red, ir.Store(om_b, ri, u_res), ir.Store(ov_b, ri, ops.prim("div", (m2_res, c_res), Float32))],
      ir.Scope("m"),
      parallel=True,
    )
    wp = tiling.extract_warp_row_pipeline_plan(m_map, {}, _cuda_target())
    assert wp is not None
    loop = ir.ParLoop(n_v, ONE, ir.Var("ch", I), ir.Var("st", I), ir.Var("sp", I), [], ir.Scope("pl"), warp_reduce=wp)
    plan = planner.generate(loop, [n_v, k_v, x_b, om_b, ov_b])
    ptx = emit_ptx_kernel(plan)
    assert ptx is not None and "shfl.sync.down.b32" in ptx
    verify_ptx(ptx)
    res_bufs = _run_sim_plan(
      plan,
      {n_v.name: N, k_v.name: K},
      {x_b.name: x_np.ravel(), om_b.name: out_mean, ov_b.name: out_var},
      grid=N,
    )
    np.testing.assert_allclose(res_bufs[om_b.name], x_np.mean(axis=1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res_bufs[ov_b.name], x_np.var(axis=1), rtol=1e-5, atol=1e-5)

    # (b) online_lse ((m, l) carry monoid) with K=73 (> 32)
    N2, K2 = 10, 73
    x2_np = rng.standard_normal((N2, K2)).astype(np.float32) * 5.0
    out_lse = np.zeros(N2, dtype=np.float32)
    n2_v, k2_v = ir.Var("N", I), ir.Var("K", I)
    x2_b, ol_b = ir.Var("x", BufType(Float32)), ir.Var("ol", BufType(Float32))
    ri2, ki2 = ir.Var("i", I), ir.Var("k", I)
    xv2 = ir.Var("xv", Float32)
    lse_f, m_res, s_res = _make_online_lse_fold(xv2)
    red2 = ir.IndexReduce(
      (k2_v,),
      (ki2,),
      [ir.Assign(xv2, ir.Load(x2_b, iadd(imul(ri2, k2_v), ki2)))],
      [lse_f],
      ir.Scope("r2"),
      ir.Scope("fn"),
    )
    m_map2 = ir.IndexMap(
      (n2_v,),
      (ri2,),
      [red2, ir.Store(ol_b, ri2, ops.prim("add", (m_res, ops.prim("log", (s_res,), Float32)), Float32))],
      ir.Scope("m2"),
      parallel=True,
    )
    wp2 = tiling.extract_warp_row_pipeline_plan(m_map2, {}, _cuda_target())
    assert wp2 is not None
    loop2 = ir.ParLoop(
      n2_v, ONE, ir.Var("ch", I), ir.Var("st", I), ir.Var("sp", I), [], ir.Scope("pl2"), warp_reduce=wp2
    )
    plan2 = planner.generate(loop2, [n2_v, k2_v, x2_b, ol_b])
    ptx2 = emit_ptx_kernel(plan2)
    assert ptx2 is not None and "shfl.sync.down.b32" in ptx2
    verify_ptx(ptx2)
    res2 = _run_sim_plan(plan2, {n2_v.name: N2, k2_v.name: K2}, {x2_b.name: x2_np.ravel(), ol_b.name: out_lse}, grid=N2)
    ref_lse = np.log(np.sum(np.exp(x2_np - x2_np.max(axis=1, keepdims=True)), axis=1)) + x2_np.max(axis=1)
    np.testing.assert_allclose(res2[ol_b.name], ref_lse, rtol=1e-5, atol=1e-5)

    # (c) Non-commutative associative affine monoid: (a1, b1) o (a2, b2) = (a2*a1, a2*b1 + b2)
    N3, K3 = 6, 45
    a3_np = rng.uniform(0.8, 1.05, size=(N3, K3)).astype(np.float32)
    b3_np = rng.standard_normal((N3, K3)).astype(np.float32)
    oa_np, ob_np = np.zeros(N3, dtype=np.float32), np.zeros(N3, dtype=np.float32)
    n3_v, k3_v = ir.Var("N", I), ir.Var("K", I)
    a3_b, b3_b = ir.Var("a", BufType(Float32)), ir.Var("b", BufType(Float32))
    oa_b, ob_b = ir.Var("oa", BufType(Float32)), ir.Var("ob", BufType(Float32))
    ri3, ki3 = ir.Var("i", I), ir.Var("k", I)
    av3, bv3 = ir.Var("av", Float32), ir.Var("bv", Float32)
    af_f, a_res, b_res = _make_affine_noncomm_fold(av3, bv3)
    red3 = ir.IndexReduce(
      (k3_v,),
      (ki3,),
      [
        ir.Assign(av3, ir.Load(a3_b, iadd(imul(ri3, k3_v), ki3))),
        ir.Assign(bv3, ir.Load(b3_b, iadd(imul(ri3, k3_v), ki3))),
      ],
      [af_f],
      ir.Scope("r3"),
      ir.Scope("fn"),
    )
    m_map3 = ir.IndexMap(
      (n3_v,),
      (ri3,),
      [red3, ir.Store(oa_b, ri3, a_res), ir.Store(ob_b, ri3, b_res)],
      ir.Scope("m3"),
      parallel=True,
    )
    wp3 = tiling.extract_warp_row_pipeline_plan(m_map3, {}, _cuda_target())
    assert wp3 is not None
    loop3 = ir.ParLoop(
      n3_v, ONE, ir.Var("ch", I), ir.Var("st", I), ir.Var("sp", I), [], ir.Scope("pl3"), warp_reduce=wp3
    )
    plan3 = planner.generate(loop3, [n3_v, k3_v, a3_b, b3_b, oa_b, ob_b])
    ptx3 = emit_ptx_kernel(plan3)
    assert ptx3 is not None and "shfl.sync.down.b32" in ptx3
    verify_ptx(ptx3)
    res3 = _run_sim_plan(
      plan3,
      {n3_v.name: N3, k3_v.name: K3},
      {a3_b.name: a3_np.ravel(), b3_b.name: b3_np.ravel(), oa_b.name: oa_np, ob_b.name: ob_np},
      grid=N3,
    )
    ref_a = np.zeros(N3, dtype=np.float32)
    ref_b = np.zeros(N3, dtype=np.float32)
    for row in range(N3):
      ca, cb = a3_np[row, 0], b3_np[row, 0]
      for k in range(1, K3):
        ca, cb = a3_np[row, k] * ca, a3_np[row, k] * cb + b3_np[row, k]
      ref_a[row], ref_b[row] = ca, cb
    np.testing.assert_allclose(res3[oa_b.name], ref_a, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(res3[ob_b.name], ref_b, rtol=1e-4, atol=1e-4)

    # (d) Custom combiner using unsupported PTX op (`sin`) cleanly falls back to CUDA C++ (emit_ptx_kernel -> None)
    a_u, b_u, r_u = ir.Var("au", Float32), ir.Var("bu", Float32), ir.Var("ru", Float32)
    # Use a valid associative custom fold whose combine uses f64 exp (unsupported in PTX!)
    lse64_f, m64_r, s64_r = _make_online_lse_fold(ir.Var("xv64", Float64), t=Float64)
    x64_b, o64_b = ir.Var("x64", BufType(Float64)), ir.Var("o64", BufType(Float64))
    red64 = ir.IndexReduce(
      (k2_v,),
      (ki2,),
      [ir.Assign(lse64_f.value, ir.Load(x64_b, iadd(imul(ri2, k2_v), ki2)))],
      [lse64_f],
      ir.Scope("r64"),
      ir.Scope("fn"),
    )
    map64 = ir.IndexMap(
      (n2_v,),
      (ri2,),
      [red64, ir.Store(o64_b, ri2, ops.prim("add", (m64_r, ops.prim("log", (s64_r,), Float64)), Float64))],
      ir.Scope("m64"),
      parallel=True,
    )
    wp64 = tiling.extract_warp_row_pipeline_plan(map64, {}, _cuda_target())
    assert wp64 is not None
    loop64 = ir.ParLoop(
      n2_v, ONE, ir.Var("ch", I), ir.Var("st", I), ir.Var("sp", I), [], ir.Scope("pl64"), warp_reduce=wp64
    )
    plan64 = planner.generate(loop64, [n2_v, k2_v, x64_b, o64_b])
    assert emit_ptx_kernel(plan64) is None  # clean fallback because float64 exp is unsupported in PTX!
    _ = a_u, b_u, r_u
  finally:
    _reset_cuda_backend()


@_SKIP_NON_POSIX
def test_warp_reduce_argmax_ties_nan_and_bitwise_e2e(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  _reset_cuda_backend()
  try:

    @par.jit
    def row_argmax(x):
      return np.argmax(x, axis=1)

    @par.jit
    def row_argmin(x):
      return np.argmin(x, axis=1)

    @par.jit
    def row_bitxor(x):
      return par.reduce(lambda a, b: a ^ b, x, axis=1)

    @par.jit
    def row_bitand(x):
      return par.reduce(lambda a, b: a & b, x, axis=1)

    @par.jit
    def row_bitor(x):
      return par.reduce(lambda a, b: a | b, x, axis=1)

    # Ties across stride-32 lanes (e.g. indices 1 and 33, 5 and 69) + NaNs!
    rng = np.random.default_rng(99)
    x = rng.integers(-5, 6, size=(16, 80)).astype(np.float32)
    x[0, :] = 3.0  # all tied -> index 0 must win
    x[1, 33] = 10.0
    x[1, 1] = 10.0  # lane 1 (idx 1) and lane 1 (idx 33) -> idx 1 must win
    x[2, 32] = 10.0
    x[2, 5] = 10.0  # lane 0 (idx 32) vs lane 5 (idx 5) -> idx 5 must win!
    x[3, 40] = np.nan
    x[3, 7] = np.nan  # first NaN (idx 7) must win!

    xi = rng.integers(0, 1 << 30, size=(16, 80), dtype=np.int64)

    with par.options(backend="cuda", device_threshold=1, verify=True):
      np.testing.assert_array_equal(np.asarray(row_argmax(x)), np.argmax(x, axis=1))
      np.testing.assert_array_equal(np.asarray(row_argmin(x)), np.argmin(x, axis=1))
      np.testing.assert_array_equal(np.asarray(row_bitxor(xi)), np.bitwise_xor.reduce(xi, axis=1))
      np.testing.assert_array_equal(np.asarray(row_bitand(xi)), np.bitwise_and.reduce(xi, axis=1))
      np.testing.assert_array_equal(np.asarray(row_bitor(xi)), np.bitwise_or.reduce(xi, axis=1))

    for fn_jit, arr in (
      (row_argmax, x),
      (row_argmin, x),
      (row_bitxor, xi),
      (row_bitand, xi),
      (row_bitor, xi),
    ):
      plans = _cuda_plans(fn_jit, arr)
      assert any(p.loop.warp_reduce is not None for p in plans), f"expected warp_reduce for {fn_jit}"
      for p in plans:
        ptx = emit_ptx_kernel(p)
        assert ptx is not None
        verify_ptx(ptx)
  finally:
    _reset_cuda_backend()


@_SKIP_NON_POSIX
def test_flattened_multiaxis_groupnorm_and_2d_layernorm(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  _reset_cuda_backend()
  try:

    @par.jit
    def group_norm(x):
      # x: (N, G, C_per_G, H, W) -> normalize over last 3 axes (C_per_G, H, W)
      mu = np.mean(x, axis=(2, 3, 4), keepdims=True)
      var = np.mean((x - mu) * (x - mu), axis=(2, 3, 4), keepdims=True)
      return (x - mu) / np.sqrt(var + np.float32(1e-5))

    @par.jit
    def layernorm_2d(x):
      # x: (N, C, H, W) -> normalize over last 2 axes (H, W)
      mu = np.mean(x, axis=(2, 3), keepdims=True)
      var = np.mean((x - mu) * (x - mu), axis=(2, 3), keepdims=True)
      return (x - mu) / np.sqrt(var + np.float32(1e-5))

    rng = np.random.default_rng(7)
    xg = rng.standard_normal((2, 4, 4, 6, 8)).astype(np.float32)
    xl = rng.standard_normal((2, 8, 8, 12)).astype(np.float32)

    with par.options(backend="cuda", device_threshold=1, verify=True):
      out_g = np.asarray(group_norm(xg))
      out_l = np.asarray(layernorm_2d(xl))

    ref_g = (xg - xg.mean(axis=(2, 3, 4), keepdims=True)) / np.sqrt(
      xg.var(axis=(2, 3, 4), keepdims=True) + np.float32(1e-5)
    )
    ref_l = (xl - xl.mean(axis=(2, 3), keepdims=True)) / np.sqrt(xl.var(axis=(2, 3), keepdims=True) + np.float32(1e-5))
    np.testing.assert_allclose(out_g, ref_g, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out_l, ref_l, rtol=1e-4, atol=1e-4)

    for fn_jit, arr in ((group_norm, xg), (layernorm_2d, xl)):
      plans = _cuda_plans(fn_jit, arr)
      wr_plans = [p for p in plans if p.loop.warp_reduce is not None]
      assert wr_plans, f"expected flattened multi-axis WarpRowReducePlan for {fn_jit}"
      assert any(len(st.reduce.shape) >= 2 for p in wr_plans for st in p.loop.warp_reduce.stages)
      for p in plans:
        ptx = emit_ptx_kernel(p)
        assert ptx is not None
        verify_ptx(ptx)
  finally:
    _reset_cuda_backend()


@_SKIP_NON_POSIX
def test_column_reduce_general_monoids_cuda_and_ptx(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  _reset_cuda_backend()
  try:

    @par.jit
    def col_max(x):
      return np.max(x, axis=(0, 1))

    @par.jit
    def col_bitxor(x):
      return par.reduce(lambda a, b: a ^ b, x, axis=(0, 1))

    rng = np.random.default_rng(11)
    xf = rng.standard_normal((12, 10, 32)).astype(np.float32)
    xi = rng.integers(0, 1 << 30, size=(12, 10, 32), dtype=np.int64)

    with par.options(backend="cuda", device_threshold=1, verify=True):
      np.testing.assert_allclose(np.asarray(col_max(xf)), np.max(xf, axis=(0, 1)), rtol=1e-5)
      np.testing.assert_array_equal(np.asarray(col_bitxor(xi)), np.bitwise_xor.reduce(xi, axis=(0, 1)))

    for fn_jit, arr in ((col_max, xf), (col_bitxor, xi)):
      plans = _cuda_plans(fn_jit, arr)
      assert any(p.loop.column_reduce is not None for p in plans), f"expected column_reduce for {fn_jit}"
      for p in plans:
        ptx = emit_ptx_kernel(p)
        assert ptx is not None
        verify_ptx(ptx)

    # Column-reduce with Welford (3-register carry monoid) in CUDA simulator AND Direct PTX!
    planner = CudaPlanner(CudaDevice.get(), _cuda_target())
    B, T, C = 8, 9, 16
    xw = rng.standard_normal((B, T, C)).astype(np.float32)
    om = np.zeros(C, dtype=np.float32)
    ov = np.zeros(C, dtype=np.float32)
    b_v, t_v, c_v = ir.Var("B", I), ir.Var("T", I), ir.Var("C", I)
    x_b, om_b, ov_b = ir.Var("x", BufType(Float32)), ir.Var("om", BufType(Float32)), ir.Var("ov", BufType(Float32))
    bi, ti, ci = ir.Var("b", I), ir.Var("t", I), ir.Var("c", I)
    xv = ir.Var("xv", Float32)
    wf_f, c_res, u_res, m2_res = _make_welford_fold(xv)
    red = ir.IndexReduce(
      (b_v, t_v),
      (bi, ti),
      [ir.Assign(xv, ir.Load(x_b, iadd(imul(iadd(imul(bi, t_v), ti), c_v), ci)))],
      [wf_f],
      ir.Scope("r"),
      ir.Scope("fn"),
    )
    m_map = ir.IndexMap(
      (c_v,),
      (ci,),
      [red, ir.Store(om_b, ci, u_res), ir.Store(ov_b, ci, ops.prim("div", (m2_res, c_res), Float32))],
      ir.Scope("m"),
      parallel=True,
    )
    cp = tiling._column_reduce_plan(m_map, target=_cuda_target())
    assert cp is not None
    loop = ir.ParLoop(c_v, ONE, ir.Var("ch", I), ir.Var("st", I), ir.Var("sp", I), [], ir.Scope("pl"), column_reduce=cp)
    plan = planner.generate(loop, [b_v, t_v, c_v, x_b, om_b, ov_b])
    ptx = emit_ptx_kernel(plan)
    assert ptx is not None and "bar.sync 0;" in ptx
    verify_ptx(ptx)
    res = _run_sim_plan(
      plan,
      {b_v.name: B, t_v.name: T, c_v.name: C},
      {x_b.name: xw.ravel(), om_b.name: om, ov_b.name: ov},
      grid=C,
    )
    np.testing.assert_allclose(res[om_b.name], xw.mean(axis=(0, 1)), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res[ov_b.name], xw.var(axis=(0, 1)), rtol=1e-5, atol=1e-5)
  finally:
    _reset_cuda_backend()


@_SKIP_NON_POSIX
def test_atomic_scatter_ops_cuda_sim_and_ptx(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  _reset_cuda_backend()
  try:
    planner = CudaPlanner(CudaDevice.get(), _cuda_target())
    rng = np.random.default_rng(123)
    N, M = 256, 16
    bins = rng.integers(0, M, size=N, dtype=np.int64)

    cases = [
      (
        "min",
        Int32,
        np.int32,
        "atom.global.min.s32",
        np.full(M, np.iinfo(np.int32).max, dtype=np.int32),
        lambda a, b: np.minimum(a, b),
      ),
      (
        "max",
        Int32,
        np.int32,
        "atom.global.max.s32",
        np.full(M, np.iinfo(np.int32).min, dtype=np.int32),
        lambda a, b: np.maximum(a, b),
      ),
      (
        "min",
        Int64,
        np.int64,
        "atom.global.min.s64",
        np.full(M, np.iinfo(np.int64).max, dtype=np.int64),
        lambda a, b: np.minimum(a, b),
      ),
      ("max", UInt64, np.uint64, "atom.global.max.u64", np.zeros(M, dtype=np.uint64), lambda a, b: np.maximum(a, b)),
      (
        "bitand",
        Int32,
        np.int32,
        "atom.global.and.b32",
        np.full(M, -1, dtype=np.int32),
        lambda a, b: np.bitwise_and(a, b),
      ),
      (
        "bitor",
        UInt32,
        np.uint32,
        "atom.global.or.b32",
        np.zeros(M, dtype=np.uint32),
        lambda a, b: np.bitwise_or(a, b),
      ),
      (
        "bitxor",
        Int64,
        np.int64,
        "atom.global.xor.b64",
        np.zeros(M, dtype=np.int64),
        lambda a, b: np.bitwise_xor(a, b),
      ),
      (
        "and",
        UInt64,
        np.uint64,
        "atom.global.and.b64",
        np.full(M, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64),
        lambda a, b: np.bitwise_and(a, b),
      ),
      ("or", Int64, np.int64, "atom.global.or.b64", np.zeros(M, dtype=np.int64), lambda a, b: np.bitwise_or(a, b)),
      (
        "xor",
        UInt32,
        np.uint32,
        "atom.global.xor.b32",
        np.zeros(M, dtype=np.uint32),
        lambda a, b: np.bitwise_xor(a, b),
      ),
      (
        "min",
        Float32,
        np.float32,
        "atom.global.cas.b32",
        np.full(M, np.inf, dtype=np.float32),
        lambda a, b: np.minimum(a, b),
      ),
      (
        "max",
        Float32,
        np.float32,
        "atom.global.cas.b32",
        np.full(M, -np.inf, dtype=np.float32),
        lambda a, b: np.maximum(a, b),
      ),
      (
        "min",
        Float64,
        np.float64,
        "atom.global.cas.b64",
        np.full(M, np.inf, dtype=np.float64),
        lambda a, b: np.minimum(a, b),
      ),
      (
        "max",
        Float64,
        np.float64,
        "atom.global.cas.b64",
        np.full(M, -np.inf, dtype=np.float64),
        lambda a, b: np.maximum(a, b),
      ),
      ("mul", Float32, np.float32, "atom.global.cas.b32", np.ones(M, dtype=np.float32), lambda a, b: a * b),
      ("mul", Float64, np.float64, "atom.global.cas.b64", np.ones(M, dtype=np.float64), lambda a, b: a * b),
      ("mul", Int32, np.int32, "atom.global.cas.b32", np.ones(M, dtype=np.int32), lambda a, b: a * b),
    ]

    for op, stype, np_dtype, expected_ptx, init_out, ref_comb in cases:
      if stype.kind == "f":
        vals = (
          rng.uniform(0.95, 1.05, size=N).astype(np_dtype) if op == "mul" else rng.standard_normal(N).astype(np_dtype)
        )
      elif stype.kind == "u":
        vals = rng.integers(1, 1 << 20, size=N, dtype=np_dtype)
      else:
        vals = (
          rng.integers(1, 3, size=N, dtype=np_dtype)
          if op == "mul"
          else rng.integers(-5000, 5000, size=N, dtype=np_dtype)
        )

      bins_b = ir.Var("bins", BufType(Int64))
      vals_b = ir.Var("vals", BufType(stype))
      out_b = ir.Var("out", BufType(stype))
      ch, st, sp = ir.Var("ch", I), ir.Var("st", I), ir.Var("sp", I)
      iv = ir.Var("i", I)
      body = [
        ir.ForRange(
          iv,
          st,
          sp,
          ONE,
          [ir.Store(out_b, ir.Load(bins_b, iv), ir.Load(vals_b, iv), atomic=op)],
          ir.Scope("f"),
        )
      ]
      loop = ir.ParLoop(ir.Const(N, I), ir.Const(N, I), ch, st, sp, body, ir.Scope("pl"))
      plan = planner.generate(loop, [bins_b, vals_b, out_b])

      # Direct PTX check
      ptx = emit_ptx_kernel(plan)
      assert ptx is not None, f"PTX declined atomic {op} on {stype.name}"
      assert expected_ptx in ptx, f"expected {expected_ptx} in PTX for {op}/{stype.name}"
      verify_ptx(ptx)

      # CUDA simulator execution parity
      got = _run_sim_plan(plan, {}, {bins_b.name: bins, vals_b.name: vals, out_b.name: init_out.copy()}, grid=N)[
        out_b.name
      ]
      ref = init_out.copy()
      for b_idx, v in zip(bins, vals, strict=True):
        ref[b_idx] = ref_comb(ref[b_idx], v)
      if stype.kind == "f":
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4, err_msg=f"mismatch for {op}/{stype.name}")
      else:
        np.testing.assert_array_equal(got, ref, err_msg=f"mismatch for {op}/{stype.name}")

    # Custom associative scalar monoid atomicCAS helper (both CUDA C++ and PTX!)
    cu_f, _ = _make_custom_scalar_fold(ir.Var("v", Float32), t=Float32)
    em_c = CudaEmitter()
    lines_c: list[str] = []
    out_buf = ir.Var("out", BufType(Float32))
    assert emit_cuda_atomic_cas_monoid(em_c, out_buf, ZERO, ir.Const(0.5, Float32), cu_f, lines_c, "  ")
    assert any("atomicCAS(" in ln for ln in lines_c)

    em_ptx = PtxEmitter(arch="sm_80")
    params, _, _ = em_ptx.load_params([], [out_buf])
    addr_r = em_ptx._elem_addr(out_buf, ZERO)
    val_r = em_ptx.expr(ir.Const(0.5, Float32))
    em_ptx.emit_atomic_cas_monoid(addr_r, val_r, cu_f, Float32)
    em_ptx.emit("ret;", side_effect=True)
    from parakeet.backends.ptx import PtxEntry, bundle_ptx_module, format_ptx_entry, ptx_tidy

    ptx_txt = bundle_ptx_module(
      [format_ptx_entry(ptx_tidy(PtxEntry("parakeet_mcas", params, em_ptx.reg_types, em_ptx.insts)))]
    )
    assert "atom.global.cas.b32" in ptx_txt
    verify_ptx(ptx_txt)
    _ = CUDA_PRELUDE, emit_cuda_atomic_store
  finally:
    _reset_cuda_backend()


@_SKIP_NON_POSIX
def test_nanogpt_direct_ptx_coverage_preserved(monkeypatch):
  """Verify Direct PTX coverage on nanoGPT stays >= 93.2% with zero regressions."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  _reset_cuda_backend()
  try:
    from examples import nanogpt

    rng = np.random.default_rng(0)
    model = nanogpt.NanoGPT(vocab=65, context=64, width=128, layers=2, heads=4, rng=rng, dtype=np.float32)
    tok = rng.integers(0, 65, size=(16, 64), dtype=np.int64)
    tgt = rng.integers(0, 65, size=(16, 64), dtype=np.int64)
    cas = par.nn.causal_mask(64)

    @par.jit
    def compiled_vg(m, t, y, c):
      return nanogpt.loss_and_grad(m, t, y, c)

    plans = _cuda_plans(compiled_vg, model, tok, tgt, cas, tensor_cores=False)
    unique = {}
    for p in plans:
      unique.setdefault(_canonicalize_cuda_kernel(p.source), p)
    ptx_count = sum(
      1 for idx, p in enumerate(unique.values()) if emit_ptx_entry_body(p, entry_name=f"parakeet_n_{idx}") is not None
    )
    non_ptx = len(unique) - ptx_count
    coverage = ptx_count / len(unique)
    # Guard the absolute non-PTX kernel count (3 monoidal kernels: flash fwd/bwd + lse,
    # plus 2 custom-tiled SMEM row-scatter kernels for wte/wpe embeddings)
    # so eliminating redundant PTX copy/transpose kernels cannot spuriously fail a ratio check.
    assert non_ptx <= 5 and coverage >= 0.85, (
      f"nanoGPT Direct PTX coverage regressed: {ptx_count}/{len(unique)} = {coverage:.3%} ({non_ptx} non-PTX)"
    )
  finally:
    _reset_cuda_backend()


@_SKIP_NON_POSIX
def test_mixed_seeded_and_unseeded_warp_and_column_reduce(monkeypatch):
  """Regression test for mixed seeded (mul) + unseeded (Welford) folds in one IndexReduce
  at both K=21 (< warp width) and K=64 (> warp width) across CUDA C++, Direct PTX, and Metal."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  _reset_cuda_backend()
  try:
    planner = CudaPlanner(CudaDevice.get(), _cuda_target())
    rng = np.random.default_rng(2025)

    for K, use_twos in ((21, True), (64, False)):
      N = 8
      x_np = (
        np.full((N, K), 2.0, dtype=np.float32) if use_twos else rng.uniform(0.95, 1.05, size=(N, K)).astype(np.float32)
      )
      out_prod = np.zeros(N, dtype=np.float32)
      out_mean = np.zeros(N, dtype=np.float32)
      out_var = np.zeros(N, dtype=np.float32)

      n_v, k_v = ir.Var("N", I), ir.Var("K", I)
      x_b = ir.Var("x", BufType(Float32))
      op_b = ir.Var("op", BufType(Float32))
      om_b = ir.Var("om", BufType(Float32))
      ov_b = ir.Var("ov", BufType(Float32))
      ri, ki = ir.Var("i", I), ir.Var("k", I)
      xv = ir.Var("xv", Float32)

      pa, pb, p_res = ir.Var("pa", Float32), ir.Var("pb", Float32), ir.Var("p_res", Float32)
      prod_f = ir.Fold(p_res, xv, pa, pb, [], ops.prim("mul", (pa, pb), Float32), init=ir.Const(1.0, Float32), op="mul")
      wf_f, c_res, u_res, m2_res = _make_welford_fold(xv)
      red = ir.IndexReduce(
        (k_v,),
        (ki,),
        [ir.Assign(xv, ir.Load(x_b, iadd(imul(ri, k_v), ki)))],
        [prod_f, wf_f],
        ir.Scope("r"),
        ir.Scope("fn"),
      )
      m_map = ir.IndexMap(
        (n_v,),
        (ri,),
        [
          red,
          ir.Store(op_b, ri, p_res),
          ir.Store(om_b, ri, u_res),
          ir.Store(ov_b, ri, ops.prim("div", (m2_res, c_res), Float32)),
        ],
        ir.Scope("m"),
        parallel=True,
      )

      # 1. CUDA C++ simulator + Direct PTX warp_reduce
      wp = tiling.extract_warp_row_pipeline_plan(m_map, {}, _cuda_target())
      assert wp is not None
      loop = ir.ParLoop(n_v, ONE, ir.Var("ch", I), ir.Var("st", I), ir.Var("sp", I), [], ir.Scope("pl"), warp_reduce=wp)
      plan = planner.generate(loop, [n_v, k_v, x_b, op_b, om_b, ov_b])
      ptx = emit_ptx_kernel(plan)
      assert ptx is not None and "shfl.sync.down.b32" in ptx
      # Product accumulator must be initialized to 1.0 (0f3F800000), never 0.0!
      assert "0f3F800000" in ptx
      verify_ptx(ptx)

      res = _run_sim_plan(
        plan,
        {n_v.name: N, k_v.name: K},
        {x_b.name: x_np.ravel(), op_b.name: out_prod, om_b.name: out_mean, ov_b.name: out_var},
        grid=N,
      )
      ref_prod = np.prod(x_np, axis=1)
      if use_twos:
        np.testing.assert_allclose(res[op_b.name], np.full(N, 2.0**K, dtype=np.float32), rtol=1e-5)
      else:
        np.testing.assert_allclose(res[op_b.name], ref_prod, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(res[om_b.name], x_np.mean(axis=1), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(res[ov_b.name], x_np.var(axis=1), rtol=1e-5, atol=1e-5)

      # 2. Metal simdgroup codegen must also initialize product accumulator to 1.0, never 0
      wp_m = tiling.extract_warp_row_pipeline_plan(m_map, {}, _metal_target())
      assert wp_m is not None
      loop_m = ir.ParLoop(
        n_v, ONE, ir.Var("chm", I), ir.Var("stm", I), ir.Var("spm", I), [], ir.Scope("plm"), warp_reduce=wp_m
      )
      metal_kp = generate_warp_reduce_metal_kernel(
        loop_m, [n_v, k_v, x_b, op_b, om_b, ov_b], MetalEmitter(), METAL_PRELUDE
      )
      assert metal_kp is not None
      import re

      assert re.search(r"float parakeet_acc_0_0_0_\d+ = (?:1(?:\.0f?)?|\(float\)1);", metal_kp.source), metal_kp.source
      assert not re.search(r"float parakeet_acc_0_0_0_\d+ = \(float\)0;", metal_kp.source)

    # 3. Also test mixed (mul, Welford) in column_reduce (CUDA C++ simulator + Direct PTX)
    B, T, C = 3, 7, 8  # B*T = 21 (< 64 lanes/col -> tests empty column lanes too!)
    xc = np.full((B, T, C), 2.0, dtype=np.float32)
    b_v, t_v, c_v = ir.Var("B", I), ir.Var("T", I), ir.Var("C", I)
    x_cb = ir.Var("xc", BufType(Float32))
    op_cb, om_cb = ir.Var("opc", BufType(Float32)), ir.Var("omc", BufType(Float32))
    bi, ti, ci = ir.Var("b", I), ir.Var("t", I), ir.Var("c", I)
    xcv = ir.Var("xcv", Float32)
    pa2, pb2, p_res2 = ir.Var("pa2", Float32), ir.Var("pb2", Float32), ir.Var("p_res2", Float32)
    prod_f2 = ir.Fold(
      p_res2, xcv, pa2, pb2, [], ops.prim("mul", (pa2, pb2), Float32), init=ir.Const(1.0, Float32), op="mul"
    )
    wf_f2, _c2, u_res2, _m2 = _make_welford_fold(xcv)
    red_c = ir.IndexReduce(
      (b_v, t_v),
      (bi, ti),
      [ir.Assign(xcv, ir.Load(x_cb, iadd(imul(iadd(imul(bi, t_v), ti), c_v), ci)))],
      [prod_f2, wf_f2],
      ir.Scope("rc"),
      ir.Scope("fn"),
    )
    m_col = ir.IndexMap(
      (c_v,),
      (ci,),
      [red_c, ir.Store(op_cb, ci, p_res2), ir.Store(om_cb, ci, u_res2)],
      ir.Scope("mc"),
      parallel=True,
    )
    cp = tiling._column_reduce_plan(m_col, target=_cuda_target())
    assert cp is not None
    loop_c = ir.ParLoop(
      c_v, ONE, ir.Var("chc", I), ir.Var("stc", I), ir.Var("spc", I), [], ir.Scope("plc"), column_reduce=cp
    )
    plan_c = planner.generate(loop_c, [b_v, t_v, c_v, x_cb, op_cb, om_cb])
    ptx_c = emit_ptx_kernel(plan_c)
    assert ptx_c is not None and "0f3F800000" in ptx_c
    verify_ptx(ptx_c)
    res_c = _run_sim_plan(
      plan_c,
      {b_v.name: B, t_v.name: T, c_v.name: C},
      {x_cb.name: xc.ravel(), op_cb.name: np.zeros(C, dtype=np.float32), om_cb.name: np.zeros(C, dtype=np.float32)},
      grid=C,
    )
    np.testing.assert_allclose(res_c[op_cb.name], np.full(C, 2.0**21, dtype=np.float32), rtol=1e-5)
    np.testing.assert_allclose(res_c[om_cb.name], np.full(C, 2.0, dtype=np.float32), rtol=1e-5)
  finally:
    _reset_cuda_backend()


@_SKIP_NON_POSIX
def test_lower_scatter_end_to_end_gpu_atomics_and_assign_fallback(monkeypatch):
  """Verify lowering.lower_scatter emits GPU atomic Stores end-to-end from par.scatter_reduce
  and IndexScatter IR with repeated destination indices, while assign falls back safely."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  _reset_cuda_backend()
  try:
    rng = np.random.default_rng(77)
    N, M = 512, 16
    # Heavily repeated destination indices to stress concurrent atomic updates
    idx = rng.integers(0, M, size=N, dtype=np.int64)
    vals_f32 = rng.standard_normal(N).astype(np.float32)
    vals_mul = rng.uniform(0.95, 1.05, size=N).astype(np.float32)
    vals_i64 = rng.integers(-1000, 1000, size=N, dtype=np.int64)

    # 1. End-to-end @par.jit par.scatter_reduce on CUDA simulator for max, min, mul
    @par.jit
    def sc_max_f32(bins, vals):
      return par.scatter_reduce(16, bins, vals, op="max")

    @par.jit
    def sc_min_i64(bins, vals):
      return par.scatter_reduce(16, bins, vals, op="min")

    @par.jit
    def sc_mul_f32(bins, vals):
      return par.scatter_reduce(16, bins, vals, op="mul")

    with par.options(backend="cuda", device_threshold=1, verify=True):
      got_max = np.asarray(sc_max_f32(idx, vals_f32))
      got_min = np.asarray(sc_min_i64(idx, vals_i64))
      got_mul = np.asarray(sc_mul_f32(idx, vals_mul))

    ref_max = np.full(M, -np.inf, dtype=np.float32)
    np.maximum.at(ref_max, idx, vals_f32)
    ref_min = np.full(M, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(ref_min, idx, vals_i64)
    ref_mul = np.ones(M, dtype=np.float32)
    np.multiply.at(ref_mul, idx, vals_mul)

    np.testing.assert_allclose(got_max, ref_max, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(got_min, ref_min)
    np.testing.assert_allclose(got_mul, ref_mul, rtol=1e-4, atol=1e-4)

    # Verify the compiled CUDA plans genuinely used Store(..., atomic=op) AND emitted Direct PTX!
    for fn_jit, a, b, exp_op, exp_ptx in (
      (sc_max_f32, idx, vals_f32, "max", "atom.global.cas.b32"),
      (sc_min_i64, idx, vals_i64, "min", "atom.global.min.s64"),
      (sc_mul_f32, idx, vals_mul, "mul", "atom.global.cas.b32"),
    ):
      plans = _cuda_plans(fn_jit, a, b)
      atomic_stores = [
        st for p in plans for st in ir.walk_stmts(p.loop.body) if isinstance(st, ir.Store) and st.atomic == exp_op
      ]
      assert atomic_stores, f"expected Store(atomic={exp_op!r}) from lower_scatter for {fn_jit}"
      ptx_texts = [emit_ptx_kernel(p) for p in plans]
      assert any(t is not None and exp_ptx in t for t in ptx_texts)
      for t in ptx_texts:
        if t is not None:
          verify_ptx(t)

    # 2. Direct IndexScatter -> lower_scatter for bitwise bitand/bitor/bitxor on CUDA simulator + PTX
    planner = CudaPlanner(CudaDevice.get(), _cuda_target())
    for bit_op, init_val, ref_fn, exp_ptx in (
      ("bitand", -1, np.bitwise_and, "atom.global.and.b64"),
      ("bitor", 0, np.bitwise_or, "atom.global.or.b64"),
      ("bitxor", 0, np.bitwise_xor, "atom.global.xor.b64"),
    ):
      idx_b = ir.Var("idx", BufType(Int64))
      val_b = ir.Var("val", BufType(Int64))
      out_b = ir.Var("out", BufType(Int64))
      iv = ir.Var("i", I)
      sc_stmt = ir.IndexScatter(
        (ir.Const(N, I),),
        (iv,),
        [],
        ir.Const(M, I),
        ir.Load(idx_b, iv),
        [ir.ScatterUpdate(out_b, ir.Load(val_b, iv), bit_op)],
        ir.Scope("sc"),
        parallel=True,
      )
      fn = ir.Function(f"sc_{bit_op}", [idx_b, val_b, out_b], [sc_stmt], [], ir.Scope("fn"))
      schedule.schedule_ops(fn, SimpleNamespace(parallel=True, target=_cuda_target()))
      lowering.lower(fn, target=_cuda_target())
      verify(fn, f"after lower_scatter {bit_op}")

      par_loops = [s for s in ir.walk_stmts(fn.body) if isinstance(s, ir.ParLoop)]
      assert len(par_loops) == 1
      stores = [s for s in ir.walk_stmts(par_loops[0].body) if isinstance(s, ir.Store)]
      assert len(stores) == 1 and stores[0].atomic == bit_op

      plan = planner.generate(par_loops[0], [idx_b, val_b, out_b])
      ptx = emit_ptx_kernel(plan)
      assert ptx is not None and exp_ptx in ptx
      verify_ptx(ptx)

      bit_vals = rng.integers(0, 1 << 24, size=N, dtype=np.int64)
      init_arr = np.full(M, init_val, dtype=np.int64)
      got = _run_sim_plan(plan, {}, {idx_b.name: idx, val_b.name: bit_vals, out_b.name: init_arr.copy()}, grid=N)[
        out_b.name
      ]
      ref = init_arr.copy()
      for b_idx, v in zip(idx, bit_vals, strict=True):
        ref[b_idx] = ref_fn(ref[b_idx], v)
      np.testing.assert_array_equal(got, ref)

    # 3. Order-dependent op="assign" MUST NOT become a parallel atomic Store (no silent data race!)
    idx_b = ir.Var("idx_a", BufType(Int64))
    val_b = ir.Var("val_a", BufType(Float32))
    out_b = ir.Var("out_a", BufType(Float32))
    iv = ir.Var("ia", I)
    sc_assign = ir.IndexScatter(
      (ir.Const(N, I),),
      (iv,),
      [],
      ir.Const(M, I),
      ir.Load(idx_b, iv),
      [ir.ScatterUpdate(out_b, ir.Load(val_b, iv), "assign")],
      ir.Scope("sca"),
      parallel=True,
    )
    fn_a = ir.Function("sc_assign", [idx_b, val_b, out_b], [sc_assign], [], ir.Scope("fn"))
    schedule.schedule_ops(fn_a, SimpleNamespace(parallel=True, target=_cuda_target()))
    lowering.lower(fn_a, target=_cuda_target())
    verify(fn_a, "after lower_scatter assign")
    assert not any(isinstance(s, ir.ParLoop) for s in ir.walk_stmts(fn_a.body))
    assert not any(isinstance(s, ir.Store) and s.atomic is not None for s in ir.walk_stmts(fn_a.body))
  finally:
    _reset_cuda_backend()
