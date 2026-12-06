"""Regression tests for compiler soundness fixes #313, #314, #315, and #325."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.cuda import CudaDevice, CudaPlanner
from parakeet.backends.ptx import emit_ptx_kernel, verify_ptx
from parakeet.ndtypes import Bool, BufType, Float32, Float64, Int32, Int64
from parakeet.syntax import ir, ops
from parakeet.syntax.ops import I, ONE, iadd, imul
from parakeet.target import TargetProfile
from parakeet.transforms import tiling
from parakeet.transforms.loop_lift import _infer_witness_op_name

_SKIP_NON_POSIX = pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator is POSIX-only")


def _cuda_target() -> TargetProfile:
  return TargetProfile(
    kind="cuda",
    name="test-cuda",
    num_compute_units=80,
    vector_width=32,
    shared_mem_bytes=48 * 1024,
    max_threads_per_block=1024,
    unified_memory=False,
    supports_float64=True,
    prefer_interchange=False,
  )


def _reset_cuda_backend():
  CudaDevice._instance = None


def _run_sim_plan(plan, scalar_vals: dict[str, int | float], buf_arrays: dict[str, np.ndarray], grid: int = 1):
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


# ---------------------------------------------------------------------------
# #313: Require associativity proof before pairwise tiling / parallel chunking
# ---------------------------------------------------------------------------


def test_313_non_associative_pairwise_fold_preserves_order():
  @par.jit
  def non_assoc_pairwise(x, y):
    d = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    return par.fold(
      lambda v: (v, v),
      lambda a, b: (a[0] - b[0], a[1] + b[1]),
      d,
      axis=1,
      emit=lambda s: s[0],
    )

  x, y = np.zeros((2, 1)), np.ones((257, 1))
  res = non_assoc_pairwise(x, y, _backend="c")
  np.testing.assert_allclose(res, [-255.0, -255.0])


def test_313_non_associative_1d_fold_no_parallel_regrouping():
  @par.jit
  def non_assoc_1d(x):
    return par.fold(
      lambda v: (v, 1.0),
      lambda a, b: (0.5 * a[0] + b[0], a[1] + b[1]),
      x,
      emit=lambda s: s[0],
    )

  rng = np.random.default_rng(7)
  x = rng.standard_normal(5000).astype(np.float64)
  expected = float(x[0])
  for v in x[1:]:
    expected = 0.5 * expected + float(v)
  got = float(non_assoc_1d(x, _backend="c"))
  np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


def test_313_proven_associative_pairwise_fold_still_tiles():
  @par.jit
  def assoc_pairwise(x, y):
    d = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    return par.fold(
      lambda v: (v, 1.0),
      lambda a, b: (a[0] + b[0], a[1] + b[1]),
      d,
      axis=1,
      emit=lambda s: s[0] / s[1],
    )

  x, y = np.zeros((2, 1)), np.ones((257, 1))
  res = assoc_pairwise(x, y, _backend="c")
  np.testing.assert_allclose(res, [1.0, 1.0])


# ---------------------------------------------------------------------------
# #314: Exact symbolic online_lse guard in SSA AD
# ---------------------------------------------------------------------------


def test_314_scaled_lse_fold_grad_and_jvp():
  @par.jit
  def scaled_lse(x):
    def merge(a, b):
      m = np.maximum(a[0], b[0])
      return (m, a[1] * np.exp(2.0 * (a[0] - m)) + b[1] * np.exp(2.0 * (b[0] - m)))

    return par.fold(lambda v: (v, 1.0), merge, x)[1]

  x = np.array([0.1, 0.2], dtype=np.float64)
  # f(x) = 1 + exp(2*(x[0]-x[1])) when x[1] > x[0]
  expected_g = np.array([2.0 * np.exp(2.0 * (x[0] - x[1])), -2.0 * np.exp(2.0 * (x[0] - x[1]))])
  got_g = par.grad(scaled_lse)(x)
  np.testing.assert_allclose(got_g, expected_g, rtol=1e-6, atol=1e-6)

  primal, tangent = par.jvp(scaled_lse, (x,), (np.array([1.0, 0.0]),))
  np.testing.assert_allclose(primal, 1.0 + np.exp(-0.2), rtol=1e-6)
  np.testing.assert_allclose(tangent, expected_g[0], rtol=1e-6)


def test_314_unit_lse_fold_still_matches_and_differentiates():
  @par.jit
  def unit_lse(x):
    def merge(a, b):
      m = np.maximum(a[0], b[0])
      return (m, a[1] * np.exp(a[0] - m) + b[1] * np.exp(b[0] - m))

    m, l = par.fold(lambda v: (v, 1.0), merge, x)
    return m + np.log(l)

  x = np.array([0.1, 0.5, -0.3], dtype=np.float64)
  ex = np.exp(x - np.max(x))
  expected_g = ex / np.sum(ex)
  np.testing.assert_allclose(par.grad(unit_lse)(x), expected_g, rtol=1e-6)
  v = np.array([1.0, -0.5, 0.25], dtype=np.float64)
  _, j = par.jvp(unit_lse, (x,), (v,))
  np.testing.assert_allclose(j, float(np.dot(expected_g, v)), rtol=1e-6)


def test_314_softmin_loop_not_mistagged_as_online_lse():
  @par.jit
  def softmin_sum(x):
    m = x[0]
    s = 1.0
    for i in range(1, len(x)):
      xi = x[i]
      mn = np.minimum(m, xi)
      s = s * np.exp(mn - m) + np.exp(mn - xi)
      m = mn
    return s

  x = np.array([0.5, 0.1, 0.8], dtype=np.float64)
  # m = 0.1, s = exp(-0.4) + 1 + exp(-0.7)
  eps = 1e-6
  fd = np.zeros_like(x)
  for i in range(len(x)):
    xp, xm = x.copy(), x.copy()
    xp[i] += eps
    xm[i] -= eps
    fd[i] = (float(softmin_sum(xp)) - float(softmin_sum(xm))) / (2 * eps)
  np.testing.assert_allclose(par.grad(softmin_sum)(x), fd, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# #315: Zero-safe product scatter JVP and VJP
# ---------------------------------------------------------------------------


def test_315_product_scatter_single_zero_grad_and_jvp():
  @par.jit
  def f(x):
    return np.sum(par.scatter_reduce(1, np.zeros(len(x), dtype=np.int64), x, op="mul"))

  x = np.array([0.0, 3.0], dtype=np.float64)
  np.testing.assert_allclose(par.grad(f)(x), [3.0, 0.0], rtol=1e-6, atol=1e-6)
  primal, tangent = par.jvp(f, (x,), (np.ones(2, dtype=np.float64),))
  np.testing.assert_allclose(primal, 0.0, atol=1e-12)
  np.testing.assert_allclose(tangent, 3.0, rtol=1e-6, atol=1e-6)


def test_315_product_scatter_zero_one_two_zeros_and_mask():
  @par.jit
  def multi_bin(x, mask):
    idx = np.array([0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int64)
    return np.sum(par.scatter_reduce(3, idx, x, op="mul", where=mask))

  # bin 0: [2, 3] (0 zeros) -> grad [3, 2]
  # bin 1: [0, 4, 5] (1 zero) -> grad [20, 0, 0]
  # bin 2: [0, 0, 7] (2 zeros) -> grad [0, 0, 0]
  x = np.array([2.0, 3.0, 0.0, 4.0, 5.0, 0.0, 0.0, 7.0], dtype=np.float64)
  mask = np.ones(8, dtype=np.bool_)
  expected = np.array([3.0, 2.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
  np.testing.assert_allclose(par.grad(multi_bin, argnum=0)(x, mask), expected, rtol=1e-6, atol=1e-6)
  v = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float64)
  _, j = par.jvp(lambda a: multi_bin(a, mask), (x,), (v,))
  np.testing.assert_allclose(j, float(np.dot(expected, v)), rtol=1e-6, atol=1e-6)

  # Mask out the first zero in bin 2 -> now bin 2 has only 1 active zero (index 6) with factor 7!
  mask2 = np.array([True, True, True, True, True, False, True, True], dtype=np.bool_)
  expected2 = np.array([3.0, 2.0, 20.0, 0.0, 0.0, 0.0, 7.0, 0.0], dtype=np.float64)
  np.testing.assert_allclose(par.grad(multi_bin, argnum=0)(x, mask2), expected2, rtol=1e-6, atol=1e-6)
  _, j2 = par.jvp(lambda a: multi_bin(a, mask2), (x,), (v,))
  np.testing.assert_allclose(j2, float(np.dot(expected2, v)), rtol=1e-6, atol=1e-6)


def test_315_product_scatter_differentiable_zero_init():
  @par.jit
  def with_init(init_arr, x):
    out = init_arr.copy()
    idx = np.array([0, 0], dtype=np.int64)
    np.multiply.at(out, idx, x)
    return np.sum(out)

  init_arr = np.array([0.0], dtype=np.float64)
  x = np.array([3.0, 4.0], dtype=np.float64)
  g_init, g_x = par.grad(with_init, argnum=(0, 1))(init_arr, x)
  np.testing.assert_allclose(g_init, [12.0], rtol=1e-6)
  np.testing.assert_allclose(g_x, [0.0, 0.0], atol=1e-12)
  _, j = par.jvp(with_init, (init_arr, x), (np.array([2.0]), np.array([1.0, 1.0])))
  np.testing.assert_allclose(j, 24.0, rtol=1e-6)


# ---------------------------------------------------------------------------
# #325: GPU argmin/argmax must preserve user tie-break & witness semantics
# ---------------------------------------------------------------------------


def test_325_infer_witness_op_name_rejects_le_ge_and_nan_ignoring_float():
  av_i, bv_i = ir.Var("av", Int32), ir.Var("bv", Int32)
  ai, bi = ir.Var("ai", Int64), ir.Var("bi", Int64)
  w = ir.Var("w", Bool)
  assert _infer_witness_op_name([ir.Assign(w, ops.cmp("le", bv_i, av_i))], [av_i, ai], [bv_i, bi]) == "structured"
  assert _infer_witness_op_name([ir.Assign(w, ops.cmp("ge", bv_i, av_i))], [av_i, ai], [bv_i, bi]) == "structured"
  assert _infer_witness_op_name([ir.Assign(w, ops.cmp("lt", bv_i, av_i))], [av_i, ai], [bv_i, bi]) == "argmin"

  av_f, bv_f = ir.Var("avf", Float32), ir.Var("bvf", Float32)
  # Float strict lt WITHOUT isnan guard must stay "structured"
  assert _infer_witness_op_name([ir.Assign(w, ops.cmp("lt", bv_f, av_f))], [av_f, ai], [bv_f, bi]) == "structured"


@_SKIP_NON_POSIX
def test_325_gpu_witnessed_fold_tie_rules_and_custom_witness(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  _reset_cuda_backend()
  try:
    planner = CudaPlanner(CudaDevice.get(), _cuda_target())
    N, K = 1, 32

    def _run_witnessed(cmp_op: str, scores_np: np.ndarray, ids_np: np.ndarray | None = None, op_tag: str = "argmin"):
      n_v, k_v = ir.Var("N", I), ir.Var("K", I)
      x_b = ir.Var("x", BufType(Int32))
      ids_b = ir.Var("ids", BufType(Int64)) if ids_np is not None else None
      out_b = ir.Var("out", BufType(Int64))
      ri, ki = ir.Var("i", I), ir.Var("k", I)
      xv = ir.Var("xv", Int32)
      av, bv = ir.Var("av", Int32), ir.Var("bv", Int32)
      ai, bi = ir.Var("ai", Int64), ir.Var("bi", Int64)
      wins = ir.Var("wins", Bool)
      best_res, arg_res = ir.Var("best", Int32), ir.Var("arg", Int64)
      body = [ir.Assign(xv, ir.Load(x_b, iadd(imul(ri, k_v), ki)))]
      if ids_b is not None:
        idv = ir.Var("idv", Int64)
        body.append(ir.Assign(idv, ir.Load(ids_b, iadd(imul(ri, k_v), ki))))
        carry_val: ir.Expr = idv
      else:
        carry_val = ir.Cast(ki, Int64)
      fold = ir.Fold(
        result=best_res,
        value=xv,
        a=av,
        b=bv,
        combine=[ir.Assign(wins, ops.cmp(cmp_op, bv, av))],
        combined=ops.select(wins, bv, av),
        init=None,
        op=op_tag,
        carries=[ir.Carry(arg_res, carry_val, ai, bi, ops.select(wins, bi, ai))],
      )
      red = ir.IndexReduce((k_v,), (ki,), body, [fold], ir.Scope("r"), ir.Scope("fn"))
      m_map = ir.IndexMap((n_v,), (ri,), [red, ir.Store(out_b, ri, arg_res)], ir.Scope("m"), parallel=True)
      wp = tiling.extract_warp_row_pipeline_plan(m_map, {}, _cuda_target())
      assert wp is not None
      loop = ir.ParLoop(n_v, ONE, ir.Var("ch", I), ir.Var("st", I), ir.Var("sp", I), [], ir.Scope("pl"), warp_reduce=wp)
      free_vars = [n_v, k_v, x_b, out_b] if ids_b is None else [n_v, k_v, x_b, ids_b, out_b]
      plan = planner.generate(loop, free_vars)
      # Verify Direct PTX emission succeeds and passes PTX verifier too
      ptx = emit_ptx_kernel(plan)
      assert ptx is not None and ".entry" in ptx
      verify_ptx(ptx)
      bufs = {x_b.name: scores_np, out_b.name: np.full(N, -1, dtype=np.int64)}
      if ids_np is not None and ids_b is not None:
        bufs[ids_b.name] = ids_np
      res = _run_sim_plan(plan, {n_v.name: N, k_v.name: K}, bufs, grid=N)
      return int(res[out_b.name][0]), tiling.analyze_fold_monoid(
        fold, red_indices=red.index, red_shape=red.shape, red_body=red.body
      )

    # 1. Rightmost-wins (le) on 32 equal int32 ones -> MUST return 31 (even if fold.op was tagged "argmin"!)
    ones = np.ones(K, dtype=np.int32)
    got_right, info_right = _run_witnessed("le", ones, op_tag="argmin")
    assert not info_right.is_witnessed_arg
    assert got_right == 31

    # 2. Leftmost-wins (lt) on 32 equal int32 ones with source index -> canonical witnessed arg -> returns 0
    got_left, info_left = _run_witnessed("lt", ones, op_tag="argmin")
    assert info_left.is_witnessed_arg
    assert got_left == 0

    # 3. Leftmost-wins (lt) with non-monotonic custom integer witness IDs -> MUST preserve first element's ID (100), not min ID (5)!
    custom_ids = np.array([100, 5, 200, *range(10, 39)], dtype=np.int64)
    got_custom, info_custom = _run_witnessed("lt", ones, ids_np=custom_ids, op_tag="argmin")
    assert not info_custom.is_witnessed_arg
    assert got_custom == 100
  finally:
    _reset_cuda_backend()
