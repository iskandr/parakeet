"""Wave 6 Phase 6C tests (`#133` + `#253`): SSA IR-Level Autodiff (JVP, VJP, HVP)
directly on the 5-op Value-Level SSA IR with general rematerialization policy and
strict ``<Jv, w> == <v, J^T w>`` dot-product verification."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

import parakeet as par
from parakeet.api import _Memory, get_backend
from parakeet.frontend.elab import Options
from parakeet.ndtypes import Bool, Float64, Int64
from parakeet.ssa import ir as ssa
from parakeet.ssa import (
  RecurInitRegion,
  SetItem,
  SetSlice,
  SliceView,
  TensorGet,
  TensorType,
  bufferize_ssa_to_ir,
  make_online_lse_fold,
  select_rematerializable_maps,
  ssa_hvp,
  ssa_jvp,
  ssa_vjp,
  verify_ssa,
  walk_ssa_stmts,
)
from parakeet.syntax import ir, ops
from parakeet.target import TargetProfile
from parakeet.transforms import pipeline
from parakeet.transforms.verify import verify as verify_ir

# ---------------------------------------------------------------------------
# End-to-End SSA Compile & Execute Harness (verify_ssa -> bufferize -> verify_ir -> C/Multicore)
# ---------------------------------------------------------------------------


def _compile_ssa(ssa_fn: ssa.Function, backend_name: str = "c"):
  """Verify ``ssa_fn``, bufferize to ``ir.Function``, verify IR, run pipeline, and compile."""
  verify_ssa(ssa_fn, f"pre-bufferize ({ssa_fn.name})")
  ir_fn = verify_ir(bufferize_ssa_to_ir(ssa_fn), f"post-bufferize ({ssa_fn.name})")
  backend = get_backend(backend_name)
  is_par = backend_name == "multicore"
  opts = Options(parallel=is_par, fusion=True, tiling=False, target=TargetProfile(kind="cpu"))
  pipeline.run(ir_fn, opts)
  mod = backend.build(ir_fn, opts.target)

  def _call(*args):
    ia = list(backend.header())
    fa: list[float] = []
    arrays: list[np.ndarray] = []
    assert len(args) == len(mod.params_plan), f"{ssa_fn.name}: expected {len(mod.params_plan)} args, got {len(args)}"
    for arg, entry in zip(args, mod.params_plan):
      if entry[0] == "a":
        _, elt, rank, _, _ = entry
        arr = np.ascontiguousarray(arg, dtype=elt.dtype)
        assert arr.ndim == rank, f"expected rank {rank}, got {arr.ndim}"
        arrays.append(arr)
        ia.extend([arr.ctypes.data, arr.nbytes, 0, *arr.shape])
      else:
        _, t = entry
        if t.kind == "f":
          fa.append(float(arg))
        elif t.kind == "b":
          ia.append(1 if bool(arg) else 0)
        else:
          ia.append(int(arg))

    ia_c = (ctypes.c_int64 * len(ia))(*ia)
    fa_c = (ctypes.c_double * max(len(fa), 1))(*fa)
    io = (ctypes.c_int64 * max(mod.n_io, 1))()
    fo = (ctypes.c_double * max(mod.n_fo, 1))()
    eo = (ctypes.c_int64 * 5)()
    status = mod.entry(ia_c, fa_c, io, fo, eo)
    assert status == 0, f"{ssa_fn.name} native execution failed with status={status}, eo={list(eo)}"

    out = []
    for entry in mod.results_plan:
      if entry[0] == "s":
        _, t, pos = entry
        if t.kind == "f":
          out.append(float(fo[pos]))
        elif t.kind == "b":
          out.append(bool(io[pos]))
        else:
          out.append(int(io[pos]))
      else:
        _, elt, rank, pos = entry
        kind, ref, data, offset = io[pos], io[pos + 1], io[pos + 2], io[pos + 3]
        shape = tuple(int(io[pos + 4 + k]) for k in range(rank))
        itemsize = elt.itemsize
        strides = tuple(int(io[pos + 4 + rank + k]) * itemsize for k in range(rank))
        addr = data + offset * itemsize
        keep = arrays[ref] if kind == 1 else None
        mem = _Memory(
          {"data": (addr, False), "shape": shape, "strides": strides, "typestr": elt.dtype.str, "version": 3},
          keep,
        )
        # Copy into a NumPy-owned array and let _Memory release any native buffer cleanly
        out.append(np.array(np.asarray(mem), copy=True))
    return tuple(out) if len(out) != 1 else out[0]

  return _call


def _dot_tree(xs, ys) -> float:
  if not isinstance(xs, tuple):
    xs = (xs,)
  if not isinstance(ys, tuple):
    ys = (ys,)
  total = 0.0
  for a, b in zip(xs, ys):
    total += float(np.sum(np.asarray(a, dtype=np.float64) * np.asarray(b, dtype=np.float64)))
  return total


def _make_fold(op: str, val: ir.Expr, dtype=Float64, init: ir.Expr | None = None) -> ir.Fold:
  a = ir.Var(f"{op}_a", dtype)
  b = ir.Var(f"{op}_b", dtype)
  r = ir.Var(f"{op}_r", dtype)
  if init is None:
    if op == "add":
      init = ir.Const(0.0, dtype)
    elif op == "mul":
      init = ir.Const(1.0, dtype)
    elif op == "max":
      init = ir.Const(float("-inf"), dtype)
    elif op == "min":
      init = ir.Const(float("inf"), dtype)
  return ir.Fold(r, val, a, b, [], ops.prim(op, (a, b), dtype), init=init, op=op)


def _check_dot_product_and_fd(
  ssa_fn: ssa.Function,
  primal_args: list,
  wrt_indices: list[int],
  *,
  backends: tuple[str, ...] = ("c", "multicore"),
  seed: int = 42,
  eps: float = 1e-6,
  rtol: float = 1e-5,
  atol: float = 1e-6,
  check_fd: bool = True,
  rematerialize: bool = True,
) -> tuple[ssa.Function, ssa.Function]:
  """Verify strict ``<Jv, w> == <v, J^T w>`` AND finite-diff JVP parity across backends!"""
  rng = np.random.default_rng(seed)
  jvp_fn = verify_ssa(ssa_jvp(ssa_fn, wrt=wrt_indices), "jvp")
  vjp_fn = verify_ssa(ssa_vjp(ssa_fn, wrt=wrt_indices, rematerialize=rematerialize), "vjp")

  # Random tangent vectors v matching wrt args
  v_args = []
  for idx in wrt_indices:
    a = primal_args[idx]
    if isinstance(a, np.ndarray):
      v_args.append(rng.standard_normal(a.shape).astype(np.float64))
    else:
      v_args.append(float(rng.standard_normal()))

  n_outs = len(ssa_fn.results)

  for bk in backends:
    f_run = _compile_ssa(ssa_fn, bk)
    jvp_run = _compile_ssa(jvp_fn, bk)
    vjp_run = _compile_ssa(vjp_fn, bk)

    jvp_out = jvp_run(*primal_args, *v_args)
    if not isinstance(jvp_out, tuple):
      jvp_out = (jvp_out,)
    primals_jvp = jvp_out[:n_outs]
    jv = jvp_out[n_outs:]

    # Random cotangent vectors w matching outputs
    w_args = []
    for po in primals_jvp:
      if isinstance(po, np.ndarray):
        w_args.append(rng.standard_normal(po.shape).astype(np.float64))
      else:
        w_args.append(float(rng.standard_normal()))

    vjp_out = vjp_run(*primal_args, *w_args)
    if not isinstance(vjp_out, tuple):
      vjp_out = (vjp_out,)
    primals_vjp = vjp_out[:n_outs]
    jtw = vjp_out[n_outs:]

    # 1. Primal parity between JVP and VJP
    for p1, p2 in zip(primals_jvp, primals_vjp):
      np.testing.assert_allclose(p1, p2, rtol=1e-11, atol=1e-11)

    # 2. Strict <Jv, w> == <v, J^T w> dot-product identity gate!
    lhs = _dot_tree(jv, tuple(w_args))
    rhs = _dot_tree(tuple(v_args), jtw)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-10, atol=1e-10)

    # 3. Finite-difference check on directional derivative Jv (on first backend)
    if check_fd and bk == backends[0]:
      plus_args = list(primal_args)
      minus_args = list(primal_args)
      for idx, v in zip(wrt_indices, v_args):
        plus_args[idx] = primal_args[idx] + eps * v
        minus_args[idx] = primal_args[idx] - eps * v
      y_plus = f_run(*plus_args)
      y_minus = f_run(*minus_args)
      if not isinstance(y_plus, tuple):
        y_plus = (y_plus,)
        y_minus = (y_minus,)
      for jv_i, yp, ym in zip(jv, y_plus, y_minus):
        fd_i = (np.asarray(yp, dtype=np.float64) - np.asarray(ym, dtype=np.float64)) / (2.0 * eps)
        np.testing.assert_allclose(jv_i, fd_i, rtol=rtol, atol=atol)

  return jvp_fn, vjp_fn


# ---------------------------------------------------------------------------
# 1. ssa.Map: Elementwise, Matmul, Broadcast, Transpose, Repeated Gather, Partial Slice
# ---------------------------------------------------------------------------


def test_ssa_ad_map_elementwise_and_zero_nan_guards():
  """Elementwise nonlinear ops + zero-NaN singular guard (select(x > 0, sqrt(x), 0.0) at x = 0)."""
  n = ir.Var("N", Int64)
  x = ssa.Val("x", TensorType(Float64, (n,)))
  y = ssa.Val("y", TensorType(Float64, (n,)))
  i = ir.Var("i", Int64)
  xv = TensorGet(x, (i,))
  yv = TensorGet(y, (i,))
  # Mix of sin, cos, exp, tanh, log(abs+1), div, pow, max, select(x>0, sqrt(x), 0)
  z0 = ssa.Val("z0", Float64)
  z1 = ssa.Val("z1", Float64)
  out = ssa.Val("out", TensorType(Float64, (n,)))
  safe_sqrt = ops.select(
    ops.cmp("gt", xv, ir.Const(0.0, Float64)),
    ops.prim("sqrt", (xv,), Float64),
    ir.Const(0.0, Float64),
  )
  body = [
    ssa.Const(z0, ops.prim("add", (ops.prim("sin", (xv,), Float64), ops.prim("tanh", (yv,), Float64)), Float64)),
    ssa.Const(
      z1,
      ops.prim(
        "div",
        (
          ops.prim("exp", (ops.prim("mul", (xv, ir.Const(0.3, Float64)), Float64),), Float64),
          ops.prim("add", (ops.prim("abs", (yv,), Float64), ir.Const(1.5, Float64)), Float64),
        ),
        Float64,
      ),
    ),
  ]
  yield_e = ops.prim(
    "add",
    (
      ops.prim("add", (ops.prim("mul", (z0, z1), Float64), safe_sqrt), Float64),
      ops.prim(
        "log",
        (ops.prim("add", (ops.prim("pow", (yv, ir.Const(2.0, Float64)), Float64), ir.Const(1.0, Float64)), Float64),),
        Float64,
      ),
    ),
    Float64,
  )
  fn = ssa.Function("map_elem", [n, x, y], [ssa.Map((n,), (i,), body, (out,), (yield_e,))], [out])

  # Test smooth interior points for dot-product + FD
  rng = np.random.default_rng(1)
  xv_arr = np.array([0.5, 1.2, 2.3, 0.8, -0.7, -1.5, 3.1, 0.4], dtype=np.float64)
  yv_arr = rng.standard_normal(8)
  _check_dot_product_and_fd(fn, [8, xv_arr, yv_arr], wrt_indices=[1, 2])

  # Test exact zero-NaN guard at x = 0.0 (where sqrt'(0) = inf, inactive branch!)
  xv_zero = np.array([0.0, 0.0, 1.0, -2.0], dtype=np.float64)
  yv_zero = np.array([0.5, -0.5, 1.0, 0.3], dtype=np.float64)
  vjp_fn = verify_ssa(ssa_vjp(fn, wrt=[1, 2]))
  jvp_fn = verify_ssa(ssa_jvp(fn, wrt=[1, 2]))
  _, dx, dy = _compile_ssa(vjp_fn, "c")(4, xv_zero, yv_zero, np.ones(4))
  _, tx = _compile_ssa(jvp_fn, "c")(4, xv_zero, yv_zero, np.ones(4), np.ones(4))
  assert np.all(np.isfinite(dx)) and np.all(np.isfinite(dy)) and np.all(np.isfinite(tx))


def test_ssa_ad_map_matmul_broadcast_and_transpose():
  """Matmul contraction + broadcast + transpose."""
  m, k, n = ir.Var("M", Int64), ir.Var("K", Int64), ir.Var("N", Int64)
  a = ssa.Val("A", TensorType(Float64, (m, k)))
  b = ssa.Val("B", TensorType(Float64, (k, n)))
  bias = ssa.Val("bias", TensorType(Float64, (n,)))

  i, j, kk = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("kk", Int64)
  acc = ssa.Val("acc", Float64)
  c = ssa.Val("C", TensorType(Float64, (m, n)))
  mm = ssa.Map(
    (m, n),
    (i, j),
    [
      ssa.Reduce(
        (k,),
        (kk,),
        (_make_fold("add", ops.prim("mul", (TensorGet(a, (i, kk)), TensorGet(b, (kk, j))), Float64)),),
        [],
        (acc,),
      )
    ],
    (c,),
    (ops.prim("add", (acc, TensorGet(bias, (j,))), Float64),),
  )
  # Transpose C -> CT: (N, M)
  ti, tj = ir.Var("ti", Int64), ir.Var("tj", Int64)
  ct = ssa.Val("CT", TensorType(Float64, (n, m)))
  tr = ssa.Map((n, m), (ti, tj), [], (ct,), (TensorGet(c, (tj, ti)),))

  fn = ssa.Function("mm_bcast_tr", [m, k, n, a, b, bias], [mm, tr], [ct])
  rng = np.random.default_rng(2)
  A = rng.standard_normal((5, 4))
  B = rng.standard_normal((4, 6))
  bias_v = rng.standard_normal(6)
  _check_dot_product_and_fd(fn, [5, 4, 6, A, B, bias_v], wrt_indices=[3, 4, 5])


def test_ssa_ad_repeated_gather_and_partial_injective_slice():
  """Tricky cases from spec: repeated gather idx=[0, 0, 2, 0] + partial injective slice x[1:6:2]."""
  n = ir.Var("N", Int64)
  m = ir.Var("M", Int64)
  x = ssa.Val("X", TensorType(Float64, (n,)))
  idx_t = ssa.Val("idx", TensorType(Int64, (m,)))
  i = ir.Var("i", Int64)
  y = ssa.Val("Y", TensorType(Float64, (m,)))
  gather_map = ssa.Map(
    (m,), (i,), [], (y,), (ops.prim("pow", (TensorGet(x, (TensorGet(idx_t, (i,)),)), ir.Const(2.0, Float64)), Float64),)
  )
  fn_gather = ssa.Function("repeated_gather", [n, m, x, idx_t], [gather_map], [y])

  xv = np.array([1.5, -2.0, 3.0, 0.5, -1.0, 2.5], dtype=np.float64)
  idx_arr = np.array([0, 0, 2, 0], dtype=np.int64)
  _, vjp_gather = _check_dot_product_and_fd(fn_gather, [6, 4, xv, idx_arr], wrt_indices=[2])
  # Verify exact duplicate accumulation via ssa.Scatter(add)!
  assert any(isinstance(s, ssa.Scatter) for s in walk_ssa_stmts(vjp_gather.body))
  _, dx = _compile_ssa(vjp_gather, "c")(6, 4, xv, idx_arr, np.array([1.0, 2.0, 3.0, 4.0]))
  # d/dx[0] = (1+2+4) * 2 * 1.5 = 21.0; d/dx[2] = 3 * 2 * 3.0 = 18.0; others = 0.0
  np.testing.assert_allclose(dx, [21.0, 0.0, 18.0, 0.0, 0.0, 0.0], rtol=1e-12, atol=1e-12)

  # Partial injective slice via ssa.Map: Y[k] = X[1 + 2*k] for k in 0..3 -> indices 1, 3, 5
  s_len = ir.Var("S", Int64)
  k = ir.Var("k", Int64)
  ys = ssa.Val("Ys", TensorType(Float64, (s_len,)))
  slice_map = ssa.Map(
    (s_len,),
    (k,),
    [],
    (ys,),
    (TensorGet(x, (ops.iadd(ops.ONE, ops.imul(k, ir.Const(2, Int64))),)),),
  )
  fn_slice = ssa.Function("partial_slice_map", [n, s_len, x], [slice_map], [ys])
  _, vjp_slice = _check_dot_product_and_fd(fn_slice, [7, 3, np.arange(7, dtype=np.float64)], wrt_indices=[2])
  _, dxs = _compile_ssa(vjp_slice, "c")(7, 3, np.arange(7, dtype=np.float64), np.array([10.0, 20.0, 30.0]))
  np.testing.assert_allclose(dxs, [0.0, 10.0, 0.0, 20.0, 0.0, 30.0, 0.0], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. ssa.Reduce: add, max/min (with ties!), mul (with 0/1/2+ zeros!), online_lse, custom Fold+Carry
# ---------------------------------------------------------------------------


def test_ssa_ad_reduce_add_max_min_mul_and_online_lse():
  n = ir.Var("N", Int64)
  x = ssa.Val("x", TensorType(Float64, (n,)))
  i = ir.Var("i", Int64)

  # 1. add (with where guard)
  s_add = ssa.Val("s_add", Float64)
  fn_add = ssa.Function(
    "red_add",
    [n, x],
    [
      ssa.Reduce(
        (n,),
        (i,),
        (_make_fold("add", ops.prim("pow", (TensorGet(x, (i,)), ir.Const(2.0, Float64)), Float64)),),
        [],
        (s_add,),
        where=ops.cmp("gt", TensorGet(x, (i,)), ir.Const(-0.5, Float64)),
      )
    ],
    [s_add],
  )
  rng = np.random.default_rng(3)
  xa = np.array([1.2, -1.0, 0.4, 2.1, -0.8, 0.9], dtype=np.float64)
  jvp_add, _ = _check_dot_product_and_fd(fn_add, [6, xa], wrt_indices=[1])
  # Ensure JVP of add emits a parallel ssa.Reduce (never sequential loop)
  assert any(isinstance(s, ssa.Reduce) for s in walk_ssa_stmts(jvp_add.body))

  # 2. max & min (both distinct AND tied extrema!)
  for op_name in ("max", "min"):
    ii = ir.Var("i", Int64)
    r_mm = ssa.Val(f"r_{op_name}", Float64)
    fn_mm = ssa.Function(
      f"red_{op_name}",
      [n, x],
      [ssa.Reduce((n,), (ii,), (_make_fold(op_name, TensorGet(x, (ii,))),), [], (r_mm,))],
      [r_mm],
    )
    # Distinct extrema (FD valid!)
    _check_dot_product_and_fd(fn_mm, [6, xa], wrt_indices=[1])
    # Tied extrema: dot-product <Jv, w> == <v, J^T w> MUST hold identically & split ties 1/k!
    tied = np.array([3.0, 1.0, 3.0, -2.0, 3.0, -2.0], dtype=np.float64)
    _, vjp_mm = _check_dot_product_and_fd(fn_mm, [6, tied], wrt_indices=[1], check_fd=False)
    _, grad_tied = _compile_ssa(vjp_mm, "c")(6, tied, 1.0)
    if op_name == "max":
      np.testing.assert_allclose(grad_tied, [1 / 3, 0.0, 1 / 3, 0.0, 1 / 3, 0.0], rtol=1e-12, atol=1e-12)
    else:
      np.testing.assert_allclose(grad_tied, [0.0, 0.0, 0.0, 0.5, 0.0, 0.5], rtol=1e-12, atol=1e-12)

  # 3. mul (0 zeros, 1 zero, 2+ zeros — zero NaNs!)
  im = ir.Var("i", Int64)
  r_mul = ssa.Val("r_mul", Float64)
  fn_mul = ssa.Function(
    "red_mul", [n, x], [ssa.Reduce((n,), (im,), (_make_fold("mul", TensorGet(x, (im,))),), [], (r_mul,))], [r_mul]
  )
  for arr in (
    np.array([1.5, -2.0, 3.0, 0.5], dtype=np.float64),  # 0 zeros
    np.array([1.5, 0.0, 3.0, -2.0], dtype=np.float64),  # 1 zero -> grad at zero is 1.5*3*(-2)=-9
    np.array([1.5, 0.0, 3.0, 0.0], dtype=np.float64),  # 2 zeros -> grad is all 0, no NaN
  ):
    _, vjp_mul = _check_dot_product_and_fd(fn_mul, [4, arr], wrt_indices=[1])
    _, g_mul = _compile_ssa(vjp_mul, "c")(4, arr, 1.0)
    assert np.all(np.isfinite(g_mul))
  _, g_one_zero = _compile_ssa(vjp_mul, "c")(4, np.array([1.5, 0.0, 3.0, -2.0]), 1.0)
  np.testing.assert_allclose(g_one_zero, [0.0, -9.0, 0.0, 0.0], rtol=1e-12, atol=1e-12)

  # 4. online_lse (standalone m, l and smooth logsumexp = m + log(l))
  il = ir.Var("i", Int64)
  rm = ssa.Val("m", Float64)
  rl = ssa.Val("l", Float64)
  lse = ssa.Val("lse", Float64)
  fn_lse = ssa.Function(
    "red_online_lse",
    [n, x],
    [
      ssa.Reduce((n,), (il,), (make_online_lse_fold(TensorGet(x, (il,)), Float64),), [], (rm, rl)),
      ssa.Const(lse, ops.prim("add", (rm, ops.prim("log", (rl,), Float64)), Float64)),
    ],
    [lse],
  )
  _check_dot_product_and_fd(fn_lse, [6, rng.standard_normal(6)], wrt_indices=[1])
  # Even with tied maxima, lse = m + log(l) is smooth and matches FD!
  _check_dot_product_and_fd(fn_lse, [4, np.array([2.0, 2.0, 0.5, -1.0])], wrt_indices=[1])


def test_ssa_ad_reduce_custom_fold_carry():
  """Custom general Fold + Carry (sum of x and sum of x^2 with coupled nonlinear combiner)."""
  n = ir.Var("N", Int64)
  x = ssa.Val("x", TensorType(Float64, (n,)))
  i = ir.Var("i", Int64)
  # Coupled 2-field associative monoid: (s1, s2) where s1 = sum(x), s2 = sum(x^2)
  # Combine: s1_new = a + b, s2_new = ca + cb + 0.1 * a * b (custom nonlinear combiner!)
  a, b, r = ir.Var("a", Float64), ir.Var("b", Float64), ir.Var("r", Float64)
  ca, cb, cr = ir.Var("ca", Float64), ir.Var("cb", Float64), ir.Var("cr", Float64)
  xv = TensorGet(x, (i,))
  carry = ir.Carry(
    cr,
    ops.prim("mul", (xv, xv), Float64),
    ca,
    cb,
    ops.prim(
      "add",
      (
        ops.prim("add", (ca, cb), Float64),
        ops.prim("mul", (ir.Const(0.1, Float64), ops.prim("mul", (a, b), Float64)), Float64),
      ),
      Float64,
    ),
    init=ir.Const(0.0, Float64),
  )
  fold = ir.Fold(
    r, xv, a, b, [], ops.prim("add", (a, b), Float64), init=ir.Const(0.0, Float64), op=None, carries=[carry]
  )
  r1, r2 = ssa.Val("r1", Float64), ssa.Val("r2", Float64)
  out = ssa.Val("out", Float64)
  fn = ssa.Function(
    "custom_fold_carry",
    [n, x],
    [
      ssa.Reduce((n,), (i,), (fold,), [], (r1, r2), parallel=False),
      ssa.Const(out, ops.prim("add", (r1, r2), Float64)),
    ],
    [out],
  )
  xv_arr = np.array([0.4, -0.7, 1.3, 0.9, -0.2], dtype=np.float64)
  _check_dot_product_and_fd(fn, [5, xv_arr], wrt_indices=[1], backends=("c",))


# ---------------------------------------------------------------------------
# 3. ssa.Recur: 1D scan, 1D affine EMA, coupled 2-state recurrence, 2D wavefront DP with band
# ---------------------------------------------------------------------------


def test_ssa_ad_recur_1d_scan_ema_and_coupled_two_state():
  """1D nonlinear scan, 1D affine EMA with active init, and coupled 2-state recurrence."""
  t_dim = ir.Var("T", Int64)
  x = ssa.Val("x", TensorType(Float64, (t_dim,)))
  init_s = ssa.Val("h0", Float64)

  # 1. 1D affine EMA with active boundary init_s
  i = ir.Var("t", Int64)
  prev = ir.Var("prev", Float64)
  y_ema = ssa.Val("y_ema", TensorType(Float64, (t_dim,)))
  ema_recur = ssa.Recur(
    shape=(t_dim,),
    indices=(i,),
    offsets=((-1,),),
    fields=(Float64,),
    init_regions=(RecurInitRegion((init_s,)),),
    step_body=[],
    results=(y_ema,),
    predecessors=((prev,),),
    next_vals=(
      ops.prim(
        "add",
        (
          ops.prim("mul", (ir.Const(0.85, Float64), prev), Float64),
          ops.prim("mul", (ir.Const(0.15, Float64), TensorGet(x, (i,))), Float64),
        ),
        Float64,
      ),
    ),
    initial=(init_s,),
  )
  fn_ema = ssa.Function("recur_ema", [t_dim, x, init_s], [ema_recur], [y_ema])
  rng = np.random.default_rng(4)
  xv = rng.standard_normal(10)
  _, vjp_ema = _check_dot_product_and_fd(fn_ema, [10, xv, 0.75], wrt_indices=[1, 2])
  # Verify VJP emitted a reversed-cone ssa.Recur with offset ((1,),) and normal (-1,)!
  rev_recurs = [s for s in walk_ssa_stmts(vjp_ema.body) if isinstance(s, ssa.Recur) and s.offsets == ((1,),)]
  assert rev_recurs and rev_recurs[0].normal == (-1,)

  # 2. Coupled 2-state nonlinear recurrence: h[t] = tanh(0.6*h[t-1] + 0.3*c[t-1] + x[t]), c[t] = 0.5*c[t-1] + h[t-1]*x[t]
  i2 = ir.Var("t", Int64)
  ph, pc = ir.Var("ph", Float64), ir.Var("pc", Float64)
  yh = ssa.Val("yh", TensorType(Float64, (t_dim,)))
  yc = ssa.Val("yc", TensorType(Float64, (t_dim,)))
  xt = TensorGet(x, (i2,))
  h_next = ops.prim(
    "tanh",
    (
      ops.prim(
        "add",
        (
          ops.prim(
            "add",
            (
              ops.prim("mul", (ir.Const(0.6, Float64), ph), Float64),
              ops.prim("mul", (ir.Const(0.3, Float64), pc), Float64),
            ),
            Float64,
          ),
          xt,
        ),
        Float64,
      ),
    ),
    Float64,
  )
  c_next = ops.prim(
    "add",
    (ops.prim("mul", (ir.Const(0.5, Float64), pc), Float64), ops.prim("mul", (ph, xt), Float64)),
    Float64,
  )
  coupled_recur = ssa.Recur(
    shape=(t_dim,),
    indices=(i2,),
    offsets=((-1,),),
    fields=(Float64, Float64),
    init_regions=(RecurInitRegion((init_s, ir.Const(0.2, Float64))),),
    step_body=[],
    results=(yh, yc),
    predecessors=((ph, pc),),
    next_vals=(h_next, c_next),
    initial=(init_s, ir.Const(0.2, Float64)),
  )
  fn_coupled = ssa.Function("recur_2state", [t_dim, x, init_s], [coupled_recur], [yh, yc])
  _check_dot_product_and_fd(fn_coupled, [8, rng.standard_normal(8), -0.4], wrt_indices=[1, 2])


def test_ssa_ad_recur_2d_wavefront_dp_and_band():
  """2D wavefront DP with 3 offsets, boundary init_regions, nonlinear step, and diagonal band."""
  m, n = ir.Var("M", Int64), ir.Var("N", Int64)
  score = ssa.Val("score", TensorType(Float64, (m, n)))
  b_top = ssa.Val("b_top", Float64)
  b_left = ssa.Val("b_left", Float64)

  wi, wj = ir.Var("i", Int64), ir.Var("j", Int64)
  pt, pl, pd = ir.Var("pt", Float64), ir.Var("pl", Float64), ir.Var("pd", Float64)
  res = ssa.Val("dp_out", Float64)
  # Smooth soft-DP step: 0.3*top + 0.3*left + 0.4*tanh(diag) + score[i, j]
  nv = ops.prim(
    "add",
    (
      ops.prim(
        "add",
        (
          ops.prim("mul", (ir.Const(0.3, Float64), pt), Float64),
          ops.prim("mul", (ir.Const(0.3, Float64), pl), Float64),
        ),
        Float64,
      ),
      ops.prim(
        "add",
        (
          ops.prim("mul", (ir.Const(0.4, Float64), ops.prim("tanh", (pd,), Float64)), Float64),
          TensorGet(score, (wi, wj)),
        ),
        Float64,
      ),
    ),
    Float64,
  )
  # 1. Unbanded 2D wavefront DP
  wf = ssa.Recur(
    shape=(m, n),
    indices=(wi, wj),
    offsets=((-1, 0), (0, -1), (-1, -1)),
    fields=(Float64,),
    init_regions=(
      RecurInitRegion((b_top,)),
      RecurInitRegion((b_left,)),
      RecurInitRegion((ir.Const(0.1, Float64),)),
    ),
    step_body=[],
    results=(res,),
    predecessors=((pt,), (pl,), (pd,)),
    next_vals=(nv,),
    initial=(ir.Const(0.0, Float64),),
  )
  fn_wf = ssa.Function("wf_2d", [m, n, score, b_top, b_left], [wf], [res])
  rng = np.random.default_rng(5)
  sc_arr = rng.standard_normal((5, 6))
  _, vjp_wf = _check_dot_product_and_fd(fn_wf, [5, 6, sc_arr, 0.25, -0.5], wrt_indices=[2, 3, 4])

  # Check reversed offset cone and checkpointing policy metadata!
  ckpts = vjp_wf._ssa_ad_meta["recur_checkpoints"]
  assert len(ckpts) == 1
  info = next(iter(ckpts.values()))
  assert info.reversed_offsets == ((1, 0), (0, 1), (1, 1))
  assert info.reversed_normal == (-1, -1)
  assert info.policy == "sqrt_hyperplane"

  # 2. Banded 2D wavefront DP (band = 2)
  wi2, wj2 = ir.Var("i", Int64), ir.Var("j", Int64)
  pt2, pl2, pd2 = ir.Var("pt", Float64), ir.Var("pl", Float64), ir.Var("pd", Float64)
  res2 = ssa.Val("dp_band", Float64)
  nv2 = ops.prim(
    "add",
    (
      ops.prim(
        "max",
        (
          ops.prim("add", (pt2, ir.Const(-0.5, Float64)), Float64),
          ops.prim("add", (pl2, ir.Const(-0.5, Float64)), Float64),
        ),
        Float64,
      ),
      ops.prim("add", (ops.prim("mul", (ir.Const(0.5, Float64), pd2), Float64), TensorGet(score, (wi2, wj2))), Float64),
    ),
    Float64,
  )
  wf_band = ssa.Recur(
    shape=(m, n),
    indices=(wi2, wj2),
    offsets=((-1, 0), (0, -1), (-1, -1)),
    fields=(Float64,),
    init_regions=(
      RecurInitRegion((b_top,)),
      RecurInitRegion((b_left,)),
      RecurInitRegion((ir.Const(0.0, Float64),)),
    ),
    step_body=[],
    results=(res2,),
    band=ir.Const(2, Int64),
    predecessors=((pt2,), (pl2,), (pd2,)),
    next_vals=(nv2,),
    initial=(ir.Const(0.0, Float64),),
  )
  fn_wf_band = ssa.Function("wf_2d_band", [m, n, score, b_top, b_left], [wf_band], [res2])
  _check_dot_product_and_fd(fn_wf_band, [5, 5, rng.standard_normal((5, 5)), 0.3, -0.2], wrt_indices=[2, 3, 4])


# ---------------------------------------------------------------------------
# 4. ssa.Expand: 0/1 Filter + 1-to-K Ragged Expand
# ---------------------------------------------------------------------------


def test_ssa_ad_expand_filter_and_ragged():
  n = ir.Var("N", Int64)
  x = ssa.Val("x", TensorType(Float64, (n,)))

  # 1. 0/1 boolean filter: sum(x[x > 0.2]^2)
  fi = ir.Var("fi", Int64)
  nnz = ssa.Val("nnz", Int64)
  f_idx = ssa.Val("f_idx", TensorType(Int64, (nnz,)))
  filt = ssa.Expand(
    shape=(n,),
    indices=(fi,),
    count_body=[],
    emit_body=[],
    flat_result=f_idx,
    offsets_result=None,
    total_result=nnz,
    is_filter=True,
    keep_expr=ops.cmp("gt", TensorGet(x, (fi,)), ir.Const(0.2, Float64)),
  )
  k = ir.Var("k", Int64)
  vals = ssa.Val("vals", TensorType(Float64, (nnz,)))
  gather = ssa.Map(
    (nnz,),
    (k,),
    [],
    (vals,),
    (ops.prim("pow", (TensorGet(x, (TensorGet(f_idx, (k,)),)), ir.Const(2.0, Float64)), Float64),),
  )
  rk = ir.Var("rk", Int64)
  s_out = ssa.Val("s_out", Float64)
  red = ssa.Reduce((nnz,), (rk,), (_make_fold("add", TensorGet(vals, (rk,))),), [], (s_out,))
  fn_filt = ssa.Function("expand_filter", [n, x], [filt, gather, red], [s_out])
  xf = np.array([-0.5, 1.2, 0.0, 2.3, -1.1, 0.8], dtype=np.float64)
  _check_dot_product_and_fd(fn_filt, [6, xf], wrt_indices=[1])

  # 2. 1-to-K ragged expand: emit(i, k) = x[i] * (k + 1) + sin(x[i]) -> sum(flat^2)
  counts = ssa.Val("counts", TensorType(Int64, (n,)))
  ei = ir.Var("ei", Int64)
  ek = ir.Var("ek", Int64)
  tot = ssa.Val("tot", Int64)
  offs = ssa.Val("offs", TensorType(Int64, (ops.iadd(n, ops.ONE),)))
  flat = ssa.Val("flat", TensorType(Float64, (tot,)))
  xi = TensorGet(x, (ei,))
  kf = ir.Cast(ops.iadd(ek, ops.ONE), Float64)
  emit_e = ops.prim("add", (ops.prim("mul", (xi, kf), Float64), ops.prim("sin", (xi,), Float64)), Float64)
  exp = ssa.Expand(
    shape=(n,),
    indices=(ei,),
    count_body=[],
    emit_body=[],
    flat_result=flat,
    offsets_result=offs,
    total_result=tot,
    count_expr=TensorGet(counts, (ei,)),
    emit_index=ek,
    emit_exprs=(emit_e,),
    is_filter=False,
  )
  rp = ir.Var("rp", Int64)
  rag_sum = ssa.Val("rag_sum", Float64)
  red2 = ssa.Reduce(
    (tot,),
    (rp,),
    (_make_fold("add", ops.prim("pow", (TensorGet(flat, (rp,)), ir.Const(2.0, Float64)), Float64)),),
    [],
    (rag_sum,),
  )
  fn_rag = ssa.Function("expand_ragged", [n, x, counts], [exp, red2], [rag_sum])
  xr = np.array([0.6, -1.2, 0.9, 1.5, -0.4], dtype=np.float64)
  cnts = np.array([2, 0, 3, 1, 2], dtype=np.int64)
  _check_dot_product_and_fd(fn_rag, [5, xr, cnts], wrt_indices=[1])


# ---------------------------------------------------------------------------
# 5. ssa.Scatter: Fold(add) with duplicate dests + ordered=True assign scatter
# ---------------------------------------------------------------------------


def test_ssa_ad_scatter_add_and_ordered_assign():
  n, m = ir.Var("N", Int64), ir.Var("M", Int64)
  init_t = ssa.Val("init_t", TensorType(Float64, (m,)))
  upd_x = ssa.Val("upd_x", TensorType(Float64, (n,)))
  dests = ssa.Val("dests", TensorType(Int64, (n,)))
  mask = ssa.Val("mask", TensorType(Int64, (n,)))

  # 1. Additive scatter with duplicate destinations & where mask
  i = ir.Var("i", Int64)
  out_add = ssa.Val("out_add", TensorType(Float64, (m,)))
  sc_add = ssa.Scatter(
    shape=(n,),
    indices=(i,),
    updates=(ssa.ScatterUpdate(ops.prim("mul", (TensorGet(upd_x, (i,)), ir.Const(2.5, Float64)), Float64), "add"),),
    dests=(TensorGet(dests, (i,)),),
    init_tensor=init_t,
    result=out_add,
    where=ops.cmp("gt", TensorGet(mask, (i,)), ops.ZERO),
    ordered=False,
    dest_size=m,
  )
  fn_sc_add = ssa.Function("scatter_add", [n, m, init_t, upd_x, dests, mask], [sc_add], [out_add])
  rng = np.random.default_rng(6)
  init_v = rng.standard_normal(4)
  upd_v = rng.standard_normal(6)
  dst_v = np.array([1, 1, 0, 3, 1, 2], dtype=np.int64)
  msk_v = np.array([1, 1, 1, 0, 1, 1], dtype=np.int64)
  _check_dot_product_and_fd(fn_sc_add, [6, 4, init_v, upd_v, dst_v, msk_v], wrt_indices=[2, 3])

  # 2. Ordered=True assign scatter with duplicate destinations (last write wins!)
  i2 = ir.Var("i", Int64)
  out_asg = ssa.Val("out_asg", TensorType(Float64, (m,)))
  sc_asg = ssa.Scatter(
    shape=(n,),
    indices=(i2,),
    updates=(ssa.ScatterUpdate(ops.prim("pow", (TensorGet(upd_x, (i2,)), ir.Const(2.0, Float64)), Float64), "assign"),),
    dests=(TensorGet(dests, (i2,)),),
    init_tensor=init_t,
    result=out_asg,
    where=ops.cmp("gt", TensorGet(mask, (i2,)), ops.ZERO),
    ordered=True,
    dest_size=m,
  )
  fn_sc_asg = ssa.Function("scatter_assign", [n, m, init_t, upd_x, dests, mask], [sc_asg], [out_asg])
  _, vjp_asg = _check_dot_product_and_fd(fn_sc_asg, [6, 4, init_v, upd_v, dst_v, msk_v], wrt_indices=[2, 3])
  # Verify exact last-write-wins:
  # active writes: i=0->dst 1, i=1->dst 1, i=2->dst 0, (i=3 masked), i=4->dst 1 (WINS!), i=5->dst 2
  # dst 3 untouched (init_t[3] survives!), dst 0,1,2 overwritten (init_t[0..2] get 0!)
  w_cot = np.array([10.0, 20.0, 30.0, 40.0])
  _, d_init, d_upd = _compile_ssa(vjp_asg, "c")(6, 4, init_v, upd_v, dst_v, msk_v, w_cot)
  np.testing.assert_allclose(d_init, [0.0, 0.0, 0.0, 40.0], rtol=1e-12, atol=1e-12)
  expected_d_upd = [0.0, 0.0, 2.0 * upd_v[2] * 10.0, 0.0, 2.0 * upd_v[4] * 20.0, 2.0 * upd_v[5] * 30.0]
  np.testing.assert_allclose(d_upd, expected_d_upd, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 6. SliceView, SetItem, SetSlice (Including View-Read-Across-Mutation!)
# ---------------------------------------------------------------------------


def test_ssa_ad_views_setitem_setslice_and_view_across_mutation():
  """Exact worked example from Section 3 of wave6_ssa_ad_spec.md + SetSlice!"""
  n = ir.Var("N", Int64)
  x0 = ssa.Val("x0", TensorType(Float64, (n,)))
  s_val = ssa.Val("s_val", Float64)
  patch = ssa.Val("patch", TensorType(Float64, (ir.Const(2, Int64),)))

  # v0 = x0[1:5]; a = sum(v0)
  v0 = ssa.Val("v0", TensorType(Float64, (ir.Const(4, Int64),)))
  i0 = ir.Var("i0", Int64)
  a = ssa.Val("a", Float64)
  # x1 = SetItem(x0, 2, s_val)
  x1 = ssa.Val("x1", TensorType(Float64, (n,)))
  # v1 = x1[1:5]; b = sum(v1)
  v1 = ssa.Val("v1", TensorType(Float64, (ir.Const(4, Int64),)))
  i1 = ir.Var("i1", Int64)
  b = ssa.Val("b", Float64)
  # x2 = SetSlice(x1, 3:7:2, patch) -> overwrites indices 3 and 5
  x2 = ssa.Val("x2", TensorType(Float64, (n,)))
  i2 = ir.Var("i2", Int64)
  c = ssa.Val("c", Float64)
  out = ssa.Val("out", Float64)

  body = [
    SliceView(v0, x0, (ir.Const(1, Int64),), (ir.Const(5, Int64),), (ir.Const(1, Int64),), view_of=x0),
    ssa.Reduce((ir.Const(4, Int64),), (i0,), (_make_fold("add", TensorGet(v0, (i0,))),), [], (a,)),
    SetItem(x1, x0, (ir.Const(2, Int64),), s_val),
    SliceView(v1, x1, (ir.Const(1, Int64),), (ir.Const(5, Int64),), (ir.Const(1, Int64),), view_of=x1),
    ssa.Reduce((ir.Const(4, Int64),), (i1,), (_make_fold("add", TensorGet(v1, (i1,))),), [], (b,)),
    SetSlice(x2, x1, (ir.Const(3, Int64),), (ir.Const(7, Int64),), (ir.Const(2, Int64),), patch),
    ssa.Reduce((n,), (i2,), (_make_fold("add", TensorGet(x2, (i2,))),), [], (c,)),
    ssa.Const(out, ops.prim("add", (ops.prim("add", (a, b), Float64), c), Float64)),
  ]
  fn = ssa.Function("view_across_mutation", [n, x0, s_val, patch], body, [out])
  xv = np.arange(8, dtype=np.float64) * 0.5 + 1.0
  pv = np.array([3.5, -2.5], dtype=np.float64)
  _, vjp_fn = _check_dot_product_and_fd(fn, [8, xv, 99.0, pv], wrt_indices=[1, 2, 3])
  # Hand-verified exact gradients:
  # a = x[1] + x[2] + x[3] + x[4]
  # b = x[1] + s_val + x[3] + x[4]
  # c = x[0] + x[1] + s_val + patch[0] + x[4] + patch[1] + x[6] + x[7]
  # a+b+c = x[0] + 3*x[1] + x[2] + 2*x[3] + 3*x[4] + 0*x[5] + x[6] + x[7] + 2*s_val + patch[0] + patch[1]
  _, dx0, ds, dp = _compile_ssa(vjp_fn, "c")(8, xv, 99.0, pv, 1.0)
  np.testing.assert_allclose(dx0, [1.0, 3.0, 1.0, 2.0, 3.0, 0.0, 1.0, 1.0], rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(ds, 2.0, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(dp, [1.0, 1.0], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 7. Worked Attention / Softcap / ALiBi / RBF / Pairwise LSE Rematerialization Proof
# ---------------------------------------------------------------------------


def _build_attention_ssa(variant: str = "softmax") -> ssa.Function:
  """Build a pure 5-op SSA graph for Attention (standard softmax, softcap, or ALiBi)."""
  m, n, d = ir.Var("M", Int64), ir.Var("N", Int64), ir.Var("D", Int64)
  q = ssa.Val("Q", TensorType(Float64, (m, d)))
  k = ssa.Val("K", TensorType(Float64, (n, d)))
  v = ssa.Val("V", TensorType(Float64, (n, d)))
  scale = ir.Const(0.5, Float64)

  # S = Map((M, N), (i, j) -> score_mod(Reduce((D,), add, dd -> Q[i, dd] * K[j, dd]) * scale))
  i, j, dd = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("dd", Int64)
  dot = ssa.Val("dot", Float64)
  s_mat = ssa.Val("S", TensorType(Float64, (m, n)))
  scaled = ops.prim("mul", (dot, scale), Float64)
  if variant == "softmax":
    s_yield: ir.Expr = scaled
  elif variant == "softcap":
    cap = ir.Const(5.0, Float64)
    s_yield = ops.prim("mul", (cap, ops.prim("tanh", (ops.prim("div", (scaled, cap), Float64),), Float64)), Float64)
  elif variant == "alibi":
    slope = ir.Const(0.125, Float64)
    diff_ij = ir.Cast(ops.isub(j, i), Float64)
    s_yield = ops.prim("add", (scaled, ops.prim("mul", (slope, diff_ij), Float64)), Float64)
  else:
    raise ValueError(variant)

  s_map = ssa.Map(
    (m, n),
    (i, j),
    [
      ssa.Reduce(
        (d,),
        (dd,),
        (_make_fold("add", ops.prim("mul", (TensorGet(q, (i, dd)), TensorGet(k, (j, dd))), Float64)),),
        [],
        (dot,),
      )
    ],
    (s_mat,),
    (s_yield,),
  )

  # m_vec, l_vec = Map((M,), i -> Reduce((N,), online_lse, j -> S[i, j]))
  mi, mj = ir.Var("mi", Int64), ir.Var("mj", Int64)
  m_s, l_s = ssa.Val("ms", Float64), ssa.Val("ls", Float64)
  m_vec = ssa.Val("m", TensorType(Float64, (m,)))
  l_vec = ssa.Val("l", TensorType(Float64, (m,)))
  ml_map = ssa.Map(
    (m,),
    (mi,),
    [ssa.Reduce((n,), (mj,), (make_online_lse_fold(TensorGet(s_mat, (mi, mj)), Float64),), [], (m_s, l_s))],
    (m_vec, l_vec),
    (m_s, l_s),
  )

  # O = Map((M, D), (i, d) -> Reduce((N,), add, j -> exp(S[i, j] - m[i]) / l[i] * V[j, d]))
  oi, od, oj = ir.Var("oi", Int64), ir.Var("od", Int64), ir.Var("oj", Int64)
  o_acc = ssa.Val("o_acc", Float64)
  o_mat = ssa.Val("O", TensorType(Float64, (m, d)))
  p_ij = ops.prim(
    "div",
    (
      ops.prim("exp", (ops.prim("sub", (TensorGet(s_mat, (oi, oj)), TensorGet(m_vec, (oi,))), Float64),), Float64),
      TensorGet(l_vec, (oi,)),
    ),
    Float64,
  )
  o_map = ssa.Map(
    (m, d),
    (oi, od),
    [
      ssa.Reduce(
        (n,), (oj,), (_make_fold("add", ops.prim("mul", (p_ij, TensorGet(v, (oj, od))), Float64)),), [], (o_acc,)
      )
    ],
    (o_mat,),
    (o_acc,),
  )

  return ssa.Function(f"attn_{variant}", [m, n, d, q, k, v], [s_map, ml_map, o_map], [o_mat])


@pytest.mark.parametrize("variant", ["softmax", "softcap", "alibi"])
def test_ssa_ad_attention_variants_general_rematerialization_and_parity(variant):
  """Zero bespoke attention VJP matcher: general rematerialization eliminates O(M*N)
  saved residual across softmax, softcap, AND ALiBi attention with exact dQ, dK, dV!"""
  fn = _build_attention_ssa(variant)

  # 1. Verify general rematerialization policy marks S: (M, N) rematerializable, NOT m/l/O!
  remat = select_rematerializable_maps(fn, wrt=[3, 4, 5])
  s_val = next(s.results[0] for s in fn.body if isinstance(s, ssa.Map) and s.results[0].name == "S")
  ml_vals = next(s.results for s in fn.body if isinstance(s, ssa.Map) and s.results[0].name == "m")
  assert s_val.uid in remat
  assert all(v.uid not in remat for v in ml_vals)

  # 2. Verify VJP saves ZERO O(M*N) forward residual tensor!
  rng = np.random.default_rng(10 + hash(variant) % 100)
  M, N, D = 6, 8, 4
  Q = rng.standard_normal((M, D))
  K = rng.standard_normal((N, D))
  V = rng.standard_normal((N, D))
  _, vjp_fn = _check_dot_product_and_fd(fn, [M, N, D, Q, K, V], wrt_indices=[3, 4, 5], rematerialize=True)

  meta = vjp_fn._ssa_ad_meta
  assert "S" in meta["rematerialized_names"]
  assert "S" not in meta["saved_intermediate_names"]
  assert "S" not in meta["saved_residual_names"]
  # Every saved intermediate has rank <= 1 (strictly O(M) summary m, l — ZERO O(M*N)!)
  for name, shp in meta["saved_intermediate_shapes"].items():
    assert len(shp) <= 1, f"unexpected O(M*N) saved intermediate {name} with shape {shp}"

  # 3. Verify exact numerical parity against NumPy analytical reference!
  dO = rng.standard_normal((M, D))
  O_ssa, dQ_ssa, dK_ssa, dV_ssa = _compile_ssa(vjp_fn, "c")(M, N, D, Q, K, V, dO)

  S_raw = (Q @ K.T) * 0.5
  if variant == "softmax":
    S_ref = S_raw
    d_mod = np.ones_like(S_raw)
  elif variant == "softcap":
    t = np.tanh(S_raw / 5.0)
    S_ref = 5.0 * t
    d_mod = 1.0 - t * t
  else:
    ii, jj = np.meshgrid(np.arange(M), np.arange(N), indexing="ij")
    S_ref = S_raw + 0.125 * (jj - ii)
    d_mod = np.ones_like(S_raw)
  m_ref = S_ref.max(axis=1, keepdims=True)
  e_ref = np.exp(S_ref - m_ref)
  P_ref = e_ref / e_ref.sum(axis=1, keepdims=True)
  O_ref = P_ref @ V
  dV_ref = P_ref.T @ dO
  dP_ref = dO @ V.T
  D_ref = np.sum(dO * O_ref, axis=1, keepdims=True)
  dS_ref = P_ref * (dP_ref - D_ref) * d_mod * 0.5
  dQ_ref = dS_ref @ K
  dK_ref = dS_ref.T @ Q

  np.testing.assert_allclose(O_ssa, O_ref, rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(dQ_ssa, dQ_ref, rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(dK_ssa, dK_ref, rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(dV_ssa, dV_ref, rtol=1e-11, atol=1e-11)


def test_ssa_ad_rbf_kernel_and_pairwise_lse_rematerialization():
  """Same general rematerialization policy eliminates O(N*M) residuals on RBF kernel & Pairwise LSE!"""
  n, m, d = ir.Var("N", Int64), ir.Var("M", Int64), ir.Var("D", Int64)
  x = ssa.Val("X", TensorType(Float64, (n, d)))
  y = ssa.Val("Y", TensorType(Float64, (m, d)))
  v = ssa.Val("V", TensorType(Float64, (m, d)))

  # 1. RBF kernel: C[i, j] = exp(-0.5 * sum_k (X[i, k] - Y[j, k])^2), O = C @ V
  i, j, k = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("k", Int64)
  sq = ssa.Val("sq", Float64)
  c_mat = ssa.Val("C", TensorType(Float64, (n, m)))
  diff = ops.prim("sub", (TensorGet(x, (i, k)), TensorGet(y, (j, k))), Float64)
  c_map = ssa.Map(
    (n, m),
    (i, j),
    [ssa.Reduce((d,), (k,), (_make_fold("add", ops.prim("mul", (diff, diff), Float64)),), [], (sq,))],
    (c_mat,),
    (ops.prim("exp", (ops.prim("mul", (ir.Const(-0.5, Float64), sq), Float64),), Float64),),
  )
  oi, od, oj = ir.Var("oi", Int64), ir.Var("od", Int64), ir.Var("oj", Int64)
  o_acc = ssa.Val("o_acc", Float64)
  o_mat = ssa.Val("O", TensorType(Float64, (n, d)))
  o_map = ssa.Map(
    (n, d),
    (oi, od),
    [
      ssa.Reduce(
        (m,),
        (oj,),
        (_make_fold("add", ops.prim("mul", (TensorGet(c_mat, (oi, oj)), TensorGet(v, (oj, od))), Float64)),),
        [],
        (o_acc,),
      )
    ],
    (o_mat,),
    (o_acc,),
  )
  fn_rbf = ssa.Function("rbf_kernel", [n, m, d, x, y, v], [c_map, o_map], [o_mat])

  rng = np.random.default_rng(20)
  X = rng.standard_normal((5, 3))
  Y = rng.standard_normal((7, 3))
  V = rng.standard_normal((7, 3))
  _, vjp_rbf = _check_dot_product_and_fd(fn_rbf, [5, 7, 3, X, Y, V], wrt_indices=[3, 4, 5], rematerialize=True)
  assert "C" in vjp_rbf._ssa_ad_meta["rematerialized_names"]
  assert "C" not in vjp_rbf._ssa_ad_meta["saved_intermediate_names"]
  assert len(vjp_rbf._ssa_ad_meta["saved_intermediate_shapes"]) == 0  # ZERO O(N*M) saved intermediate!

  # 2. Pairwise LSE: S[i, j] = -0.5 * ||X_i - Y_j||^2, lse[i] = m[i] + log(l[i])
  i2, j2, k2 = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("k", Int64)
  sq2 = ssa.Val("sq2", Float64)
  s_pw = ssa.Val("S_pw", TensorType(Float64, (n, m)))
  d2 = ops.prim("sub", (TensorGet(x, (i2, k2)), TensorGet(y, (j2, k2))), Float64)
  s_pw_map = ssa.Map(
    (n, m),
    (i2, j2),
    [ssa.Reduce((d,), (k2,), (_make_fold("add", ops.prim("mul", (d2, d2), Float64)),), [], (sq2,))],
    (s_pw,),
    (ops.prim("mul", (ir.Const(-0.5, Float64), sq2), Float64),),
  )
  li, lj = ir.Var("li", Int64), ir.Var("lj", Int64)
  ms, ls = ssa.Val("ms", Float64), ssa.Val("ls", Float64)
  m_v = ssa.Val("m", TensorType(Float64, (n,)))
  l_v = ssa.Val("l", TensorType(Float64, (n,)))
  ml_pw = ssa.Map(
    (n,),
    (li,),
    [ssa.Reduce((m,), (lj,), (make_online_lse_fold(TensorGet(s_pw, (li, lj)), Float64),), [], (ms, ls))],
    (m_v, l_v),
    (ms, ls),
  )
  oi2 = ir.Var("oi2", Int64)
  lse_v = ssa.Val("lse", TensorType(Float64, (n,)))
  lse_map = ssa.Map(
    (n,),
    (oi2,),
    [],
    (lse_v,),
    (ops.prim("add", (TensorGet(m_v, (oi2,)), ops.prim("log", (TensorGet(l_v, (oi2,)),), Float64)), Float64),),
  )
  fn_pw = ssa.Function("pairwise_lse", [n, m, d, x, y], [s_pw_map, ml_pw, lse_map], [lse_v])
  _, vjp_pw = _check_dot_product_and_fd(fn_pw, [5, 7, 3, X, Y], wrt_indices=[3, 4], rematerialize=True)
  assert "S_pw" in vjp_pw._ssa_ad_meta["rematerialized_names"]
  assert "S_pw" not in vjp_pw._ssa_ad_meta["saved_intermediate_names"]
  for name, shp in vjp_pw._ssa_ad_meta["saved_intermediate_shapes"].items():
    assert len(shp) <= 1, f"unexpected O(N*M) saved intermediate {name} with shape {shp}"


# ---------------------------------------------------------------------------
# 8. Higher-Order HVP Parity (ssa_hvp = ssa_jvp(ssa_vjp(fn))) + Shift-Invariant Softmax!
# ---------------------------------------------------------------------------


def test_ssa_ad_hvp_nonlinear_and_recurrence():
  """Verify ssa_hvp = JVP-over-VJP against float64 central finite differences of VJP."""
  n = ir.Var("N", Int64)
  x = ssa.Val("x", TensorType(Float64, (n,)))
  i = ir.Var("i", Int64)
  loss = ssa.Val("loss", Float64)
  xv = TensorGet(x, (i,))
  # f(x) = sum(tanh(x)^2 + exp(0.4 * x) * sin(x))
  term = ops.prim(
    "add",
    (
      ops.prim("pow", (ops.prim("tanh", (xv,), Float64), ir.Const(2.0, Float64)), Float64),
      ops.prim(
        "mul",
        (
          ops.prim("exp", (ops.prim("mul", (ir.Const(0.4, Float64), xv), Float64),), Float64),
          ops.prim("sin", (xv,), Float64),
        ),
        Float64,
      ),
    ),
    Float64,
  )
  fn = ssa.Function("hvp_elem", [n, x], [ssa.Reduce((n,), (i,), (_make_fold("add", term),), [], (loss,))], [loss])

  vjp_fn = verify_ssa(ssa_vjp(fn, wrt=[1], return_primals=False))
  hvp_fn = verify_ssa(ssa_hvp(fn, wrt=[1]))
  vjp_run = _compile_ssa(vjp_fn, "c")
  hvp_run = _compile_ssa(hvp_fn, "c")

  rng = np.random.default_rng(30)
  x0 = rng.standard_normal(8)
  v0 = rng.standard_normal(8)
  grad_hvp, hv = hvp_run(8, x0, 1.0, v0)
  eps = 1e-6
  g_plus = vjp_run(8, x0 + eps * v0, 1.0)
  g_minus = vjp_run(8, x0 - eps * v0, 1.0)
  hv_fd = (g_plus - g_minus) / (2.0 * eps)
  np.testing.assert_allclose(grad_hvp, vjp_run(8, x0, 1.0), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(hv, hv_fd, rtol=1e-5, atol=1e-6)

  # Also test HVP through a 1D nonlinear recurrence!
  t_dim = ir.Var("T", Int64)
  rx = ssa.Val("rx", TensorType(Float64, (t_dim,)))
  ti = ir.Var("t", Int64)
  prev = ir.Var("prev", Float64)
  yh = ssa.Val("yh", TensorType(Float64, (t_dim,)))
  rec = ssa.Recur(
    shape=(t_dim,),
    indices=(ti,),
    offsets=((-1,),),
    fields=(Float64,),
    init_regions=(RecurInitRegion((ir.Const(0.1, Float64),)),),
    step_body=[],
    results=(yh,),
    predecessors=((prev,),),
    next_vals=(
      ops.prim(
        "tanh",
        (ops.prim("add", (ops.prim("mul", (ir.Const(0.7, Float64), prev), Float64), TensorGet(rx, (ti,))), Float64),),
        Float64,
      ),
    ),
    initial=(ir.Const(0.1, Float64),),
  )
  ri = ir.Var("ri", Int64)
  rloss = ssa.Val("rloss", Float64)
  rred = ssa.Reduce(
    (t_dim,),
    (ri,),
    (_make_fold("add", ops.prim("pow", (TensorGet(yh, (ri,)), ir.Const(2.0, Float64)), Float64)),),
    [],
    (rloss,),
  )
  fn_rec = ssa.Function("hvp_recur", [t_dim, rx], [rec, rred], [rloss])

  vjp_rec = _compile_ssa(verify_ssa(ssa_vjp(fn_rec, wrt=[1], return_primals=False)), "c")
  hvp_rec = _compile_ssa(verify_ssa(ssa_hvp(fn_rec, wrt=[1])), "c")
  x_r = rng.standard_normal(6)
  v_r = rng.standard_normal(6)
  g_r, hv_r = hvp_rec(6, x_r, 1.0, v_r)
  hv_r_fd = (vjp_rec(6, x_r + eps * v_r, 1.0) - vjp_rec(6, x_r - eps * v_r, 1.0)) / (2.0 * eps)
  np.testing.assert_allclose(g_r, vjp_rec(6, x_r, 1.0), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(hv_r, hv_r_fd, rtol=1e-5, atol=1e-6)


def test_ssa_ad_hvp_shift_invariant_softmax_attention():
  """Shift-invariant softmax attention HVP: c = 0.0 vs c = -1e9 MUST produce identical
  gradients AND identical HVPs matching finite differences with zero NaNs!"""
  m, n, d = ir.Var("M", Int64), ir.Var("N", Int64), ir.Var("D", Int64)
  q = ssa.Val("Q", TensorType(Float64, (m, d)))
  k = ssa.Val("K", TensorType(Float64, (n, d)))
  v = ssa.Val("V", TensorType(Float64, (n, d)))
  shift = ssa.Val("shift", Float64)

  i, j, dd = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("dd", Int64)
  dot = ssa.Val("dot", Float64)
  s_mat = ssa.Val("S", TensorType(Float64, (m, n)))
  s_map = ssa.Map(
    (m, n),
    (i, j),
    [
      ssa.Reduce(
        (d,),
        (dd,),
        (_make_fold("add", ops.prim("mul", (TensorGet(q, (i, dd)), TensorGet(k, (j, dd))), Float64)),),
        [],
        (dot,),
      )
    ],
    (s_mat,),
    (ops.prim("add", (ops.prim("mul", (dot, ir.Const(0.5, Float64)), Float64), shift), Float64),),
  )
  mi, mj = ir.Var("mi", Int64), ir.Var("mj", Int64)
  ms, ls = ssa.Val("ms", Float64), ssa.Val("ls", Float64)
  m_vec = ssa.Val("m", TensorType(Float64, (m,)))
  l_vec = ssa.Val("l", TensorType(Float64, (m,)))
  ml_map = ssa.Map(
    (m,),
    (mi,),
    [ssa.Reduce((n,), (mj,), (make_online_lse_fold(TensorGet(s_mat, (mi, mj)), Float64),), [], (ms, ls))],
    (m_vec, l_vec),
    (ms, ls),
  )
  oi, od, oj = ir.Var("oi", Int64), ir.Var("od", Int64), ir.Var("oj", Int64)
  o_acc = ssa.Val("o_acc", Float64)
  o_mat = ssa.Val("O", TensorType(Float64, (m, d)))
  p_ij = ops.prim(
    "div",
    (
      ops.prim("exp", (ops.prim("sub", (TensorGet(s_mat, (oi, oj)), TensorGet(m_vec, (oi,))), Float64),), Float64),
      TensorGet(l_vec, (oi,)),
    ),
    Float64,
  )
  o_map = ssa.Map(
    (m, d),
    (oi, od),
    [
      ssa.Reduce(
        (n,), (oj,), (_make_fold("add", ops.prim("mul", (p_ij, TensorGet(v, (oj, od))), Float64)),), [], (o_acc,)
      )
    ],
    (o_mat,),
    (o_acc,),
  )
  # Scalar loss = 0.5 * sum(O^2)
  li, ld = ir.Var("li", Int64), ir.Var("ld", Int64)
  loss = ssa.Val("loss", Float64)
  loss_red = ssa.Reduce(
    (m, d),
    (li, ld),
    (
      _make_fold(
        "add",
        ops.prim(
          "mul",
          (ir.Const(0.5, Float64), ops.prim("pow", (TensorGet(o_mat, (li, ld)), ir.Const(2.0, Float64)), Float64)),
          Float64,
        ),
      ),
    ),
    [],
    (loss,),
  )
  fn = ssa.Function("shift_attn", [m, n, d, q, k, v, shift], [s_map, ml_map, o_map, loss_red], [loss])

  vjp_fn = verify_ssa(ssa_vjp(fn, wrt=[3, 4, 5], rematerialize=True, return_primals=False))
  hvp_fn = verify_ssa(ssa_hvp(fn, wrt=[3, 4, 5], rematerialize=True))
  vjp_run = _compile_ssa(vjp_fn, "c")
  hvp_run = _compile_ssa(hvp_fn, "c")

  rng = np.random.default_rng(40)
  M, N, D = 4, 5, 3
  Q = rng.standard_normal((M, D))
  K = rng.standard_normal((N, D))
  V = rng.standard_normal((N, D))
  vQ = rng.standard_normal((M, D))
  vK = rng.standard_normal((N, D))
  vV = rng.standard_normal((N, D))

  gQ0, gK0, gV0, hQ0, hK0, hV0 = hvp_run(M, N, D, Q, K, V, 0.0, 1.0, vQ, vK, vV)
  gQ9, gK9, gV9, hQ9, hK9, hV9 = hvp_run(M, N, D, Q, K, V, -1e9, 1.0, vQ, vK, vV)

  # Shift invariance: c = 0.0 vs c = -1e9 MUST match identically with zero NaNs!
  for a0, a9 in ((gQ0, gQ9), (gK0, gK9), (gV0, gV9), (hQ0, hQ9), (hK0, hK9), (hV0, hV9)):
    assert np.all(np.isfinite(a0)) and np.all(np.isfinite(a9))
    np.testing.assert_allclose(a0, a9, rtol=1e-7, atol=1e-7)

  # Finite-diff HVP check at c = 0.0!
  eps = 1e-6
  gpQ, gpK, gpV = vjp_run(M, N, D, Q + eps * vQ, K + eps * vK, V + eps * vV, 0.0, 1.0)
  gmQ, gmK, gmV = vjp_run(M, N, D, Q - eps * vQ, K - eps * vK, V - eps * vV, 0.0, 1.0)
  np.testing.assert_allclose(hQ0, (gpQ - gmQ) / (2.0 * eps), rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(hK0, (gpK - gmK) / (2.0 * eps), rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(hV0, (gpV - gmV) / (2.0 * eps), rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 9. Direct Python Function -> DirectSSAEmitter -> ssa_jvp / ssa_vjp / ssa_hvp
# ---------------------------------------------------------------------------


def test_ssa_ad_on_lifted_python_function():
  """Verify direct SSA emission -> ssa_jvp / ssa_vjp / ssa_hvp -> verify_ssa -> bufferize -> verify_ir."""

  def poly_sum(x):
    return np.sum(np.sin(x) * x + x * x * 0.5)

  captured: list[ir.Function] = []

  class _Stop(Exception):
    pass

  def _on_trace(name: str, f: ir.Function) -> None:
    if name == "before passes" and not captured:
      captured.append(f)
      raise _Stop()

  x0 = np.array([0.4, -1.1, 0.7, 1.8, -0.3], dtype=np.float64)
  try:
    par.jit(poly_sum, backend="c").trace_passes(x0, _backend="c", _trace=_on_trace)
  except _Stop:
    pass
  direct_ssa = getattr(captured[0], "_ssa_function", None)
  assert direct_ssa is not None
  ssa_fn = verify_ssa(direct_ssa, allow_legacy=False)
  jvp_fn = verify_ssa(ssa_jvp(ssa_fn))
  vjp_fn = verify_ssa(ssa_vjp(ssa_fn))
  hvp_fn = verify_ssa(ssa_hvp(ssa_fn))
  verify_ir(bufferize_ssa_to_ir(jvp_fn))
  verify_ir(bufferize_ssa_to_ir(vjp_fn))
  verify_ir(bufferize_ssa_to_ir(hvp_fn))

  v0 = np.array([1.0, -0.5, 0.25, 0.75, -1.2], dtype=np.float64)
  val, dv = _compile_ssa(jvp_fn, "c")(x0, v0)
  val2, gx = _compile_ssa(vjp_fn, "c")(x0, 1.0)
  gx2, hv = _compile_ssa(hvp_fn, "c")(x0, 1.0, v0)

  ref_g = np.sin(x0) + x0 * np.cos(x0) + x0
  ref_h = (2.0 * np.cos(x0) - x0 * np.sin(x0) + 1.0) * v0
  np.testing.assert_allclose(val, val2, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(dv, float(np.dot(ref_g, v0)), rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(gx, ref_g, rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(gx2, ref_g, rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(hv, ref_h, rtol=1e-11, atol=1e-11)


# ---------------------------------------------------------------------------
# 10. Codex Issue #133 Gates: Remat vs Saved Parity & Byte Scaling + Independent HVP Oracle & Predicate Boundaries
# ---------------------------------------------------------------------------


def _eval_saved_residual_bytes(vjp_fn: ssa.Function, dim_values: dict[str, int]) -> tuple[int, int]:
  """Evaluate ``(total_saved_residual_bytes, saved_intermediate_bytes)`` for ``vjp_fn``
  at concrete dimension sizes ``dim_values``."""
  meta = vjp_fn._ssa_ad_meta

  def _eval_dim(d: ir.Expr) -> int:
    if isinstance(d, ir.Const):
      return int(d.value)
    if isinstance(d, ir.Var):
      # Match base name before any _uid suffix
      for k, v in dim_values.items():
        if d.name == k or d.name.startswith(f"{k}_"):
          return v
    raise AssertionError(f"cannot evaluate symbolic dim {d!r} with {dim_values}")

  def _tensor_bytes(shape: tuple[ir.Expr, ...], itemsize: int) -> int:
    n = 1
    for d in shape:
      n *= _eval_dim(d)
    return n * itemsize

  dtypes = meta["saved_residual_dtypes"]
  total_res_bytes = sum(
    _tensor_bytes(shp, dtypes[name].itemsize) for name, shp in meta["saved_residual_shapes"].items()
  )
  inter_bytes = sum(
    _tensor_bytes(shp, dtypes[name].itemsize) for name, shp in meta["saved_intermediate_shapes"].items()
  )
  return total_res_bytes, inter_bytes


def test_ssa_ad_rematerialize_vs_saved_parity_and_byte_scaling():
  """General rematerialization proof across BOTH attention AND structurally different
  pairwise reductions (RBF kernel + Pairwise LSE):
  1. Exact primal, tangent (HVP), and adjoint (VJP) parity between rematerialize=True and False.
  2. Saved residual bytes scale as O(M*D + N*D + M) (4x for 4x M,N growth) under rematerialize=True
     vs O(M*N) (16x intermediate growth) under rematerialize=False!"""
  rng = np.random.default_rng(77)

  # --- Workload A: Softmax Attention ---
  attn_fn = _build_attention_ssa("softmax")
  vjp_remat = verify_ssa(ssa_vjp(attn_fn, wrt=[3, 4, 5], rematerialize=True))
  vjp_saved = verify_ssa(ssa_vjp(attn_fn, wrt=[3, 4, 5], rematerialize=False))
  hvp_remat = verify_ssa(ssa_hvp(attn_fn, wrt=[3, 4, 5], rematerialize=True))
  hvp_saved = verify_ssa(ssa_hvp(attn_fn, wrt=[3, 4, 5], rematerialize=False))

  M, N, D = 6, 8, 4
  Q, K, V = rng.standard_normal((M, D)), rng.standard_normal((N, D)), rng.standard_normal((N, D))
  dO = rng.standard_normal((M, D))
  vQ, vK, vV = rng.standard_normal((M, D)), rng.standard_normal((N, D)), rng.standard_normal((N, D))

  res_r = _compile_ssa(vjp_remat, "c")(M, N, D, Q, K, V, dO)
  res_s = _compile_ssa(vjp_saved, "c")(M, N, D, Q, K, V, dO)
  for a, b in zip(res_r, res_s):
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)

  h_r = _compile_ssa(hvp_remat, "c")(M, N, D, Q, K, V, dO, vQ, vK, vV)
  h_s = _compile_ssa(hvp_saved, "c")(M, N, D, Q, K, V, dO, vQ, vK, vV)
  for a, b in zip(h_r, h_s):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11)

  # Byte scaling across 4x spatial growth: (16, 16, 4) -> (64, 64, 4)
  remat_b16, remat_i16 = _eval_saved_residual_bytes(vjp_remat, {"M": 16, "N": 16, "D": 4})
  remat_b64, remat_i64 = _eval_saved_residual_bytes(vjp_remat, {"M": 64, "N": 64, "D": 4})
  saved_b16, saved_i16 = _eval_saved_residual_bytes(vjp_saved, {"M": 16, "N": 16, "D": 4})
  saved_b64, saved_i64 = _eval_saved_residual_bytes(vjp_saved, {"M": 64, "N": 64, "D": 4})

  # Rematerialized residual bytes scale strictly linearly (4.0x for 4x M,N growth)!
  assert remat_b64 / remat_b16 == pytest.approx(4.0)
  assert remat_i64 / remat_i16 == pytest.approx(4.0)
  # Saved mode includes S: (M, N) -> intermediate bytes grow ~16x (16x on S + 4x on m,l)!
  assert saved_b64 > 4 * remat_b64
  assert saved_i64 / saved_i16 > 12.0

  # --- Workload B: Structurally Different Pairwise Reduction (RBF Kernel O = exp(-0.5*||X-Y||^2) @ V) ---
  n_v, m_v, d_v = ir.Var("N", Int64), ir.Var("M", Int64), ir.Var("D", Int64)
  x = ssa.Val("X", TensorType(Float64, (n_v, d_v)))
  y = ssa.Val("Y", TensorType(Float64, (m_v, d_v)))
  v_t = ssa.Val("V", TensorType(Float64, (m_v, d_v)))
  i, j, k = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("k", Int64)
  sq = ssa.Val("sq", Float64)
  c_mat = ssa.Val("C", TensorType(Float64, (n_v, m_v)))
  diff = ops.prim("sub", (TensorGet(x, (i, k)), TensorGet(y, (j, k))), Float64)
  c_map = ssa.Map(
    (n_v, m_v),
    (i, j),
    [ssa.Reduce((d_v,), (k,), (_make_fold("add", ops.prim("mul", (diff, diff), Float64)),), [], (sq,))],
    (c_mat,),
    (ops.prim("exp", (ops.prim("mul", (ir.Const(-0.5, Float64), sq), Float64),), Float64),),
  )
  oi, od, oj = ir.Var("oi", Int64), ir.Var("od", Int64), ir.Var("oj", Int64)
  o_acc = ssa.Val("o_acc", Float64)
  o_mat = ssa.Val("O", TensorType(Float64, (n_v, d_v)))
  o_map = ssa.Map(
    (n_v, d_v),
    (oi, od),
    [
      ssa.Reduce(
        (m_v,),
        (oj,),
        (_make_fold("add", ops.prim("mul", (TensorGet(c_mat, (oi, oj)), TensorGet(v_t, (oj, od))), Float64)),),
        [],
        (o_acc,),
      )
    ],
    (o_mat,),
    (o_acc,),
  )
  rbf_fn = ssa.Function("rbf_scale", [n_v, m_v, d_v, x, y, v_t], [c_map, o_map], [o_mat])

  rbf_vjp_r = verify_ssa(ssa_vjp(rbf_fn, wrt=[3, 4, 5], rematerialize=True))
  rbf_vjp_s = verify_ssa(ssa_vjp(rbf_fn, wrt=[3, 4, 5], rematerialize=False))
  rbf_hvp_r = verify_ssa(ssa_hvp(rbf_fn, wrt=[3, 4, 5], rematerialize=True))
  rbf_hvp_s = verify_ssa(ssa_hvp(rbf_fn, wrt=[3, 4, 5], rematerialize=False))

  X, Y, Vr = rng.standard_normal((5, 3)), rng.standard_normal((7, 3)), rng.standard_normal((7, 3))
  dOr = rng.standard_normal((5, 3))
  vX, vY, vVr = rng.standard_normal((5, 3)), rng.standard_normal((7, 3)), rng.standard_normal((7, 3))

  for a, b in zip(
    _compile_ssa(rbf_vjp_r, "c")(5, 7, 3, X, Y, Vr, dOr), _compile_ssa(rbf_vjp_s, "c")(5, 7, 3, X, Y, Vr, dOr)
  ):
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
  for a, b in zip(
    _compile_ssa(rbf_hvp_r, "c")(5, 7, 3, X, Y, Vr, dOr, vX, vY, vVr),
    _compile_ssa(rbf_hvp_s, "c")(5, 7, 3, X, Y, Vr, dOr, vX, vY, vVr),
  ):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11)

  # RBF byte scaling across 4x spatial growth: (16, 16, 4) -> (64, 64, 4)
  rb_r16, ri_r16 = _eval_saved_residual_bytes(rbf_vjp_r, {"N": 16, "M": 16, "D": 4})
  rb_r64, ri_r64 = _eval_saved_residual_bytes(rbf_vjp_r, {"N": 64, "M": 64, "D": 4})
  rb_s16, ri_s16 = _eval_saved_residual_bytes(rbf_vjp_s, {"N": 16, "M": 16, "D": 4})
  rb_s64, ri_s64 = _eval_saved_residual_bytes(rbf_vjp_s, {"N": 64, "M": 64, "D": 4})
  assert ri_r16 == 0 and ri_r64 == 0  # Zero O(N*M) saved intermediate!
  assert rb_r64 / rb_r16 == pytest.approx(4.0)  # Strictly linear O(N*D + M*D)
  assert ri_s64 / ri_s16 == pytest.approx(16.0)  # Saved C: (N, M) grows 16x!
  assert rb_s64 > 4 * rb_r64


def test_ssa_ad_independent_oracle_hvp_and_predicate_boundaries():
  """Independent NumPy analytical-gradient FD oracle for HVP + exact discrete predicate boundary tests."""
  # 1. Independent NumPy gradient oracle for softmax attention HVP
  attn_fn = _build_attention_ssa("softmax")
  hvp_fn = verify_ssa(ssa_hvp(attn_fn, wrt=[3, 4, 5], rematerialize=True))
  hvp_run = _compile_ssa(hvp_fn, "c")

  def _np_attn_grad(Q, K, V, dO):
    S = (Q @ K.T) * 0.5
    m = S.max(axis=1, keepdims=True)
    e = np.exp(S - m)
    P = e / e.sum(axis=1, keepdims=True)
    O = P @ V
    dV = P.T @ dO
    dP = dO @ V.T
    D_row = np.sum(dO * O, axis=1, keepdims=True)
    dS = P * (dP - D_row) * 0.5
    return dS @ K, dS.T @ Q, dV

  rng = np.random.default_rng(88)
  M, N, D = 5, 6, 3
  Q, K, V = rng.standard_normal((M, D)), rng.standard_normal((N, D)), rng.standard_normal((N, D))
  dO = rng.standard_normal((M, D))
  vQ, vK, vV = rng.standard_normal((M, D)), rng.standard_normal((N, D)), rng.standard_normal((N, D))

  gQ, gK, gV, hQ, hK, hV = hvp_run(M, N, D, Q, K, V, dO, vQ, vK, vV)
  ref_gQ, ref_gK, ref_gV = _np_attn_grad(Q, K, V, dO)
  np.testing.assert_allclose(gQ, ref_gQ, rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(gK, ref_gK, rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(gV, ref_gV, rtol=1e-11, atol=1e-11)

  # Finite difference of the INDEPENDENT NumPy analytical gradient!
  eps = 1e-6
  gpQ, gpK, gpV = _np_attn_grad(Q + eps * vQ, K + eps * vK, V + eps * vV, dO)
  gmQ, gmK, gmV = _np_attn_grad(Q - eps * vQ, K - eps * vK, V - eps * vV, dO)
  np.testing.assert_allclose(hQ, (gpQ - gmQ) / (2.0 * eps), rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(hK, (gpK - gmK) / (2.0 * eps), rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(hV, (gpV - gmV) / (2.0 * eps), rtol=1e-5, atol=1e-6)

  # 2. Discrete predicate boundaries: select(x >= 0, 2*x, -3*x), binary max(a, b) tie, and where(x > 0) at x == 0
  n = ir.Var("N", Int64)
  x = ssa.Val("x", TensorType(Float64, (n,)))
  y = ssa.Val("y", TensorType(Float64, (n,)))
  i = ir.Var("i", Int64)
  xv, yv = TensorGet(x, (i,)), TensorGet(y, (i,))
  # At x == 0: x >= 0 is True -> slope is +2.0; binary max(a, b) at a == b picks first operand (a)!
  branch_e = ops.select(
    ops.cmp("ge", xv, ir.Const(0.0, Float64)),
    ops.prim("mul", (ir.Const(2.0, Float64), xv), Float64),
    ops.prim("mul", (ir.Const(-3.0, Float64), xv), Float64),
  )
  tie_e = ops.prim("max", (xv, yv), Float64)
  out = ssa.Val("out", TensorType(Float64, (n,)))
  fn_disc = ssa.Function(
    "predicate_boundaries",
    [n, x, y],
    [ssa.Map((n,), (i,), [], (out,), (ops.prim("add", (branch_e, tie_e), Float64),))],
    [out],
  )
  # Exact boundary points: x[0]=0.0, y[0]=0.0 (both predicates on boundary!); x[1]=-1.0, y[1]=-1.0 (tie!)
  xb = np.array([0.0, -1.0, 2.0, -0.5], dtype=np.float64)
  yb = np.array([0.0, -1.0, 1.0, 0.5], dtype=np.float64)
  _, vjp_disc = _check_dot_product_and_fd(fn_disc, [4, xb, yb], wrt_indices=[1, 2], check_fd=False)
  _, gx, gy = _compile_ssa(vjp_disc, "c")(4, xb, yb, np.ones(4))
  # Declared semantics:
  # branch slopes: [2.0, -3.0, 2.0, -3.0]
  # binary max first_wins: i=0 (0>=0 -> x), i=1 (-1>=-1 -> x), i=2 (2>=1 -> x), i=3 (-0.5<0.5 -> y)
  np.testing.assert_allclose(gx, [3.0, -2.0, 3.0, -3.0], rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(gy, [0.0, 0.0, 0.0, 1.0], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 11. Codex PR #275 Review Regressions (Fold Init TensorGet + ssa.Reduce.pre)
# ---------------------------------------------------------------------------


def test_ssa_ad_reduce_init_tensor_get_aliasing_input():
  """Codex P1 #1: top-level and nested ssa.Reduce fold initializers containing TensorGet
  that aliases the reduced input must accumulate into the tensor adjoint."""
  # 1. Exact Codex top-level case: ssa.Reduce(add, value=x[i], init=TensorGet(x, (0,))) at x=[2., 3.]
  n = ir.Var("N", Int64)
  x = ssa.Val("x", TensorType(Float64, (n,)))
  i = ir.Var("i", Int64)
  s_out = ssa.Val("s_out", Float64)
  fold = _make_fold("add", TensorGet(x, (i,)), Float64, init=TensorGet(x, (ops.ZERO,)))
  fn_top = ssa.Function("reduce_init_alias", [n, x], [ssa.Reduce((n,), (i,), (fold,), [], (s_out,))], [s_out])

  xv = np.array([2.0, 3.0], dtype=np.float64)
  jvp_fn, vjp_fn = _check_dot_product_and_fd(fn_top, [2, xv], wrt_indices=[1], backends=("c", "multicore"))
  for bk in ("c", "multicore"):
    p_j, dv = _compile_ssa(jvp_fn, bk)(2, xv, np.array([1.0, 1.0]))
    p_v, gx = _compile_ssa(vjp_fn, bk)(2, xv, 1.0)
    np.testing.assert_allclose(p_j, 7.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p_v, 7.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dv, 3.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gx, [2.0, 1.0], rtol=1e-12, atol=1e-12)

  # 2. Nested ssa.Map(ssa.Reduce) with TensorGet seed aliasing the reduced 2D input:
  #    out[r] = x[0, 0] + sum_c x[r, c]
  m, k = ir.Var("M", Int64), ir.Var("K", Int64)
  mat = ssa.Val("mat", TensorType(Float64, (m, k)))
  r, c = ir.Var("r", Int64), ir.Var("c", Int64)
  row_sum = ssa.Val("row_sum", Float64)
  out_vec = ssa.Val("out_vec", TensorType(Float64, (m,)))
  nested_fold = _make_fold("add", TensorGet(mat, (r, c)), Float64, init=TensorGet(mat, (ops.ZERO, ops.ZERO)))
  fn_nested = ssa.Function(
    "nested_reduce_init_alias",
    [m, k, mat],
    [ssa.Map((m,), (r,), [ssa.Reduce((k,), (c,), (nested_fold,), [], (row_sum,))], (out_vec,), (row_sum,))],
    [out_vec],
  )
  mat_v = np.array([[2.0, 3.0, 4.0], [5.0, -1.0, 2.0]], dtype=np.float64)
  _, vjp_nested = _check_dot_product_and_fd(fn_nested, [2, 3, mat_v], wrt_indices=[2], backends=("c", "multicore"))
  _, gmat = _compile_ssa(vjp_nested, "c")(2, 3, mat_v, np.array([1.0, 2.0]))
  # d/dmat[0, 0] = 1 (row 0 body) + 1 (row 0 init) + 2 (row 1 init) = 4.0
  np.testing.assert_allclose(gmat, [[4.0, 1.0, 1.0], [2.0, 2.0, 2.0]], rtol=1e-12, atol=1e-12)


def test_ssa_ad_reduce_pre_block_active_and_masked():
  """Codex P1 #2: active values defined in ssa.Reduce.pre must propagate through both JVP
  and VJP, while respecting the ``where`` predicate mask."""
  # 1. Exact Codex case: pre=[ssa.Const(t, x[i]*x[i])], where=(t > 0), fold=add(t, init=0) at x=[2., 3.]
  n = ir.Var("N", Int64)
  x = ssa.Val("x", TensorType(Float64, (n,)))
  i = ir.Var("i", Int64)
  t_val = ssa.Val("t", Float64)
  s_out = ssa.Val("s_out", Float64)
  xv_e = TensorGet(x, (i,))
  red_all = ssa.Reduce(
    shape=(n,),
    indices=(i,),
    folds=(_make_fold("add", t_val, Float64, init=ir.Const(0.0, Float64)),),
    body=[],
    results=(s_out,),
    where=ops.cmp("gt", t_val, ir.Const(0.0, Float64)),
    pre=[ssa.Const(t_val, ops.prim("mul", (xv_e, xv_e), Float64))],
  )
  fn_all = ssa.Function("reduce_pre_all", [n, x], [red_all], [s_out])
  xv = np.array([2.0, 3.0], dtype=np.float64)
  jvp_all, vjp_all = _check_dot_product_and_fd(fn_all, [2, xv], wrt_indices=[1], backends=("c", "multicore"))
  for bk in ("c", "multicore"):
    p_j, dv = _compile_ssa(jvp_all, bk)(2, xv, np.array([1.0, 1.0]))
    p_v, gx = _compile_ssa(vjp_all, bk)(2, xv, 1.0)
    np.testing.assert_allclose(p_j, 13.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p_v, 13.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dv, 10.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gx, [4.0, 6.0], rtol=1e-12, atol=1e-12)

  # 2. Partially-masked pre-block: pre=[ssa.Const(t, x[i]*x[i] - 5.0)], where=(t > 0), fold=add(t, init=0)
  #    At x=[2., 3.]: lane 0 has t=-1 <= 0 (masked out -> grad 0), lane 1 has t=4 > 0 (active -> grad 6)!
  i2 = ir.Var("i", Int64)
  t2 = ssa.Val("t2", Float64)
  s_out2 = ssa.Val("s_out2", Float64)
  xv2 = TensorGet(x, (i2,))
  red_part = ssa.Reduce(
    shape=(n,),
    indices=(i2,),
    folds=(_make_fold("add", t2, Float64, init=ir.Const(0.0, Float64)),),
    body=[],
    results=(s_out2,),
    where=ops.cmp("gt", t2, ir.Const(0.0, Float64)),
    pre=[ssa.Const(t2, ops.prim("sub", (ops.prim("mul", (xv2, xv2), Float64), ir.Const(5.0, Float64)), Float64))],
  )
  fn_part = ssa.Function("reduce_pre_masked", [n, x], [red_part], [s_out2])
  jvp_part, vjp_part = _check_dot_product_and_fd(fn_part, [2, xv], wrt_indices=[1], backends=("c", "multicore"))
  for bk in ("c", "multicore"):
    p_j, dv = _compile_ssa(jvp_part, bk)(2, xv, np.array([1.0, 1.0]))
    p_v, gx = _compile_ssa(vjp_part, bk)(2, xv, 1.0)
    np.testing.assert_allclose(p_j, 4.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p_v, 4.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dv, 6.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gx, [0.0, 6.0], rtol=1e-12, atol=1e-12)


def test_ssa_ad_if_branch_vjp_jvp_and_fd():
  """Codex P1 #3: _vjp_if must propagate cotangents backward through statements inside the
  taken branch under the branch condition, matching JVP and float64 FD on both branches."""
  # 1. Exact Codex regression:
  #    if x > 0: a = x * x; else: b = 3 * x; y = phi(a, b); return y
  x = ssa.Val("x", Float64)
  a = ssa.Val("a", Float64)
  b = ssa.Val("b", Float64)
  y = ssa.Val("y", Float64)
  fn_codex = ssa.Function(
    "ssa_if_codex_scalar",
    [x],
    [
      ssa.If(
        ops.cmp("gt", x, ir.Const(0.0, Float64)),
        then=[ssa.Const(a, ops.prim("mul", (x, x), Float64))],
        orelse=[ssa.Const(b, ops.prim("mul", (ir.Const(3.0, Float64), x), Float64))],
        phis=(ssa.Phi(y, a, b),),
      )
    ],
    [y],
  )
  jvp_fn = verify_ssa(ssa_jvp(fn_codex, wrt=[0]))
  vjp_fn = verify_ssa(ssa_vjp(fn_codex, wrt=[0]))
  hvp_fn = verify_ssa(ssa_hvp(fn_codex, wrt=[0]))
  for x_val, exp_p, exp_g, exp_h in ((2.0, 4.0, 4.0, 2.0), (-2.0, -6.0, 3.0, 0.0)):
    _check_dot_product_and_fd(fn_codex, [x_val], wrt_indices=[0], backends=("c", "multicore"))
    # Independent float64 central finite-difference oracle
    eps = 1e-6
    primal_run = _compile_ssa(fn_codex, "c")
    fd_grad = (primal_run(x_val + eps) - primal_run(x_val - eps)) / (2.0 * eps)
    np.testing.assert_allclose(fd_grad, exp_g, rtol=1e-7, atol=1e-7)
    for bk in ("c", "multicore"):
      p_j, dj = _compile_ssa(jvp_fn, bk)(x_val, 1.0)
      p_v, gv = _compile_ssa(vjp_fn, bk)(x_val, 1.0)
      gh, hv = _compile_ssa(hvp_fn, bk)(x_val, 1.0, 1.0)
      np.testing.assert_allclose(p_j, exp_p, rtol=1e-12, atol=1e-12)
      np.testing.assert_allclose(p_v, exp_p, rtol=1e-12, atol=1e-12)
      np.testing.assert_allclose(dj, exp_g, rtol=1e-12, atol=1e-12)
      np.testing.assert_allclose(gv, exp_g, rtol=1e-12, atol=1e-12)
      np.testing.assert_allclose(gh, exp_g, rtol=1e-12, atol=1e-12)
      np.testing.assert_allclose(hv, exp_h, rtol=1e-12, atol=1e-12)

  # 2. Multi-statement branch-local vs direct outer variable + nested ssa.If:
  #    if x > 0:
  #      t = x * x
  #      if x > 3: a1 = 2 * t
  #      else:     a2 = t + 2 * x
  #      m = phi(a1, a2)
  #    else:
  #      pass (direct outer x!)
  #    y = phi(m, x)
  x2 = ssa.Val("x", Float64)
  t2 = ssa.Val("t", Float64)
  a1 = ssa.Val("a1", Float64)
  a2 = ssa.Val("a2", Float64)
  m2 = ssa.Val("m", Float64)
  y2 = ssa.Val("y", Float64)
  fn_nested = ssa.Function(
    "ssa_if_nested_and_direct",
    [x2],
    [
      ssa.If(
        ops.cmp("gt", x2, ir.Const(0.0, Float64)),
        then=[
          ssa.Const(t2, ops.prim("mul", (x2, x2), Float64)),
          ssa.If(
            ops.cmp("gt", x2, ir.Const(3.0, Float64)),
            then=[ssa.Const(a1, ops.prim("mul", (ir.Const(2.0, Float64), t2), Float64))],
            orelse=[
              ssa.Const(
                a2,
                ops.prim("add", (t2, ops.prim("mul", (ir.Const(2.0, Float64), x2), Float64)), Float64),
              )
            ],
            phis=(ssa.Phi(m2, a1, a2),),
          ),
        ],
        orelse=[],
        phis=(ssa.Phi(y2, m2, x2),),
      )
    ],
    [y2],
  )
  for x_val, exp_g in ((4.0, 16.0), (2.0, 6.0), (-2.0, 1.0)):
    _, vjp_n = _check_dot_product_and_fd(fn_nested, [x_val], wrt_indices=[0], backends=("c", "multicore"))
    for bk in ("c", "multicore"):
      _, gv = _compile_ssa(vjp_n, bk)(x_val, 1.0)
      np.testing.assert_allclose(gv, exp_g, rtol=1e-12, atol=1e-12)


def test_ssa_ad_if_multi_stmt_tensor_reading_and_tensor_valued_branches():
  """Multi-statement tensor-reading ssa.If branches (both scalar-returning with TensorGet +
  ssa.Reduce and tensor-returning with ssa.Map + tensor ssa.Phi) plus ssa.If inside ssa.Map."""
  # 1. Multi-statement tensor-reading ssa.If returning a scalar:
  #    if flag > 0:
  #      t0 = X[0] * X[0]
  #      s  = sum_i(X[i] * X[i])
  #      a  = t0 + 2 * X[1] + s
  #    else:
  #      b  = 3 * X[2]
  #    y = phi(a, b)
  #    out = y + 0.5 * X[0]  (tests merging with pre-existing outer tensor adjoint!)
  n = ir.Var("N", Int64)
  flag = ssa.Val("flag", Float64)
  x = ssa.Val("X", TensorType(Float64, (n,)))
  i = ir.Var("i", Int64)
  t0 = ssa.Val("t0", Float64)
  s_red = ssa.Val("s_red", Float64)
  a = ssa.Val("a", Float64)
  b = ssa.Val("b", Float64)
  y = ssa.Val("y", Float64)
  out = ssa.Val("out", Float64)
  x0_e = TensorGet(x, (ops.ZERO,))
  x1_e = TensorGet(x, (ops.ONE,))
  x2_e = TensorGet(x, (ir.Const(2, Int64),))
  xi_e = TensorGet(x, (i,))
  fn_tread = ssa.Function(
    "ssa_if_tensor_read",
    [n, flag, x],
    [
      ssa.If(
        ops.cmp("gt", flag, ir.Const(0.0, Float64)),
        then=[
          ssa.Const(t0, ops.prim("mul", (x0_e, x0_e), Float64)),
          ssa.Reduce((n,), (i,), (_make_fold("add", ops.prim("mul", (xi_e, xi_e), Float64)),), [], (s_red,)),
          ssa.Const(
            a,
            ops.prim(
              "add",
              (ops.prim("add", (t0, ops.prim("mul", (ir.Const(2.0, Float64), x1_e), Float64)), Float64), s_red),
              Float64,
            ),
          ),
        ],
        orelse=[ssa.Const(b, ops.prim("mul", (ir.Const(3.0, Float64), x2_e), Float64))],
        phis=(ssa.Phi(y, a, b),),
      ),
      ssa.Const(out, ops.prim("add", (y, ops.prim("mul", (ir.Const(0.5, Float64), x0_e), Float64)), Float64)),
    ],
    [out],
  )
  xv = np.array([2.0, -1.5, 3.0, 0.5], dtype=np.float64)
  # flag > 0: out = X[0]^2 + 2*X[1] + sum(X^2) + 0.5*X[0] -> grad = [4*X[0]+0.5, 2*X[1]+2, 2*X[2], 2*X[3]]
  # flag < 0: out = 3*X[2] + 0.5*X[0]                     -> grad = [0.5, 0.0, 3.0, 0.0]
  exp_pos = np.array([4.0 * xv[0] + 0.5, 2.0 * xv[1] + 2.0, 2.0 * xv[2], 2.0 * xv[3]], dtype=np.float64)
  exp_neg = np.array([0.5, 0.0, 3.0, 0.0], dtype=np.float64)
  for flg, exp_g in ((1.0, exp_pos), (-1.0, exp_neg)):
    _, vjp_tr = _check_dot_product_and_fd(fn_tread, [4, flg, xv], wrt_indices=[2], backends=("c", "multicore"))
    for bk in ("c", "multicore"):
      _, gx = _compile_ssa(vjp_tr, bk)(4, flg, xv, 1.0)
      np.testing.assert_allclose(gx, exp_g, rtol=1e-12, atol=1e-12)

  # 2. Tensor-valued ssa.If branches (ssa.Map inside then & orelse, merged via tensor ssa.Phi):
  #    if flag > 0:
  #      tmp = Map(i -> X[i] * X[i])
  #      t_out = Map(i -> tmp[i] + 2 * X[i])
  #    else:
  #      e_out = Map(i -> 3 * X[i])
  #    Y = ssa.Phi(Y, t_out, e_out)
  n2 = ir.Var("N", Int64)
  flag2 = ssa.Val("flag", Float64)
  x_t = ssa.Val("X", TensorType(Float64, (n2,)))
  i1, i2, i3 = ir.Var("i1", Int64), ir.Var("i2", Int64), ir.Var("i3", Int64)
  tmp = ssa.Val("tmp", TensorType(Float64, (n2,)))
  t_out = ssa.Val("t_out", TensorType(Float64, (n2,)))
  e_out = ssa.Val("e_out", TensorType(Float64, (n2,)))
  y_t = ssa.Val("Y", TensorType(Float64, (n2,)))
  fn_tval = ssa.Function(
    "ssa_if_tensor_valued",
    [n2, flag2, x_t],
    [
      ssa.If(
        ops.cmp("gt", flag2, ir.Const(0.0, Float64)),
        then=[
          ssa.Map(
            (n2,), (i1,), [], (tmp,), (ops.prim("mul", (TensorGet(x_t, (i1,)), TensorGet(x_t, (i1,))), Float64),)
          ),
          ssa.Map(
            (n2,),
            (i2,),
            [],
            (t_out,),
            (
              ops.prim(
                "add",
                (TensorGet(tmp, (i2,)), ops.prim("mul", (ir.Const(2.0, Float64), TensorGet(x_t, (i2,))), Float64)),
                Float64,
              ),
            ),
          ),
        ],
        orelse=[
          ssa.Map(
            (n2,), (i3,), [], (e_out,), (ops.prim("mul", (ir.Const(3.0, Float64), TensorGet(x_t, (i3,))), Float64),)
          )
        ],
        phis=(ssa.Phi(y_t, t_out, e_out),),
      )
    ],
    [y_t],
  )
  cot_y = np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float64)
  for flg, exp_g in ((1.0, cot_y * (2.0 * xv + 2.0)), (-1.0, cot_y * 3.0)):
    _, vjp_tv = _check_dot_product_and_fd(fn_tval, [4, flg, xv], wrt_indices=[2], backends=("c", "multicore"))
    for bk in ("c", "multicore"):
      _, gx = _compile_ssa(vjp_tv, bk)(4, flg, xv, cot_y)
      np.testing.assert_allclose(gx, exp_g, rtol=1e-12, atol=1e-12)

  # 3. Multi-statement ssa.If nested inside ssa.Map (per-element branch taken):
  #    Y[i] = (X[i]^2 + 1) if X[i] > 0 else (3 * X[i])
  n3 = ir.Var("N", Int64)
  x_m = ssa.Val("X", TensorType(Float64, (n3,)))
  im = ir.Var("i", Int64)
  t_m = ssa.Val("t", Float64)
  a_m = ssa.Val("a", Float64)
  b_m = ssa.Val("b", Float64)
  p_m = ssa.Val("p", Float64)
  y_m = ssa.Val("Y", TensorType(Float64, (n3,)))
  xm_i = TensorGet(x_m, (im,))
  fn_map_if = ssa.Function(
    "ssa_map_with_if",
    [n3, x_m],
    [
      ssa.Map(
        (n3,),
        (im,),
        [
          ssa.If(
            ops.cmp("gt", xm_i, ir.Const(0.0, Float64)),
            then=[
              ssa.Const(t_m, ops.prim("mul", (xm_i, xm_i), Float64)),
              ssa.Const(a_m, ops.prim("add", (t_m, ir.Const(1.0, Float64)), Float64)),
            ],
            orelse=[ssa.Const(b_m, ops.prim("mul", (ir.Const(3.0, Float64), xm_i), Float64))],
            phis=(ssa.Phi(p_m, a_m, b_m),),
          )
        ],
        (y_m,),
        (p_m,),
      )
    ],
    [y_m],
  )
  xm_v = np.array([2.0, -2.0, 3.0, -0.5], dtype=np.float64)
  _, vjp_mi = _check_dot_product_and_fd(fn_map_if, [4, xm_v], wrt_indices=[1], backends=("c", "multicore"))
  for bk in ("c", "multicore"):
    _, gx = _compile_ssa(vjp_mi, bk)(4, xm_v, np.ones(4))
    np.testing.assert_allclose(gx, [4.0, 3.0, 6.0, 3.0], rtol=1e-12, atol=1e-12)


def test_ssa_bufferize_branch_local_view_phi_cow_liveness():
  """Codex P1 #4: branch-local SliceViews merged through tensor ssa.Phi must propagate
  transitive view ancestry to _compute_liveness so subsequent SetItem on the base tensor
  forces copy-on-write instead of clobbering the live phi-merged view."""
  six = ir.Const(6, Int64)
  vec_ty = TensorType(Float64, (six,))

  # 1. Exact Codex regression:
  #    x = [1, 2, 3, 4, 5, 6] (writable)
  #    if flag > 0: v1 = SliceView(x, 0:6:1) else: v2 = SliceView(x, 0:6:1)
  #    p = ssa.Phi(v1, v2)
  #    u = SetItem(x, 0, 99.0)
  #    return p[0] + u[0]   (must be 1.0 + 99.0 == 100.0, NOT 198.0!)
  flag = ssa.Val("flag", Float64)
  i = ir.Var("i", Int64)
  x = ssa.Val("x", vec_ty)
  v1 = ssa.Val("v1", vec_ty)
  v2 = ssa.Val("v2", vec_ty)
  p = ssa.Val("p", vec_ty)
  u = ssa.Val("u", vec_ty)
  out = ssa.Val("out", Float64)
  fn = ssa.Function(
    "phi_view_cow_liveness",
    [flag],
    [
      ssa.Map((six,), (i,), [], (x,), (ir.Cast(ops.iadd(i, ops.ONE), Float64),)),
      ssa.If(
        ops.cmp("gt", flag, ir.Const(0.0, Float64)),
        then=[SliceView(v1, x, (ops.ZERO,), (six,), (ops.ONE,), view_of=x)],
        orelse=[SliceView(v2, x, (ops.ZERO,), (six,), (ops.ONE,), view_of=x)],
        phis=(ssa.Phi(p, v1, v2),),
      ),
      SetItem(u, x, (ops.ZERO,), ir.Const(99.0, Float64)),
      ssa.Const(out, ops.prim("add", (TensorGet(p, (ops.ZERO,)), TensorGet(u, (ops.ZERO,))), Float64)),
    ],
    [out],
  )
  verify_ssa(fn)
  ir_fn = verify_ir(bufferize_ssa_to_ir(fn))
  assert ir_fn._ssa_bufferize_stats["cow_allocs"] >= 1
  assert ir_fn._ssa_bufferize_stats["inplace_reuses"] == 0
  for bk in ("c", "multicore"):
    run = _compile_ssa(fn, bk)
    np.testing.assert_allclose(run(1.0), 100.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(run(-1.0), 100.0, rtol=1e-12, atol=1e-12)

  # 2. Two-level nested ssa.If with branch-local SliceViews merged through inner + outer ssa.Phi:
  f1 = ssa.Val("f1", Float64)
  f2 = ssa.Val("f2", Float64)
  i2 = ir.Var("i", Int64)
  x2 = ssa.Val("x", vec_ty)
  va = ssa.Val("va", vec_ty)
  vb = ssa.Val("vb", vec_ty)
  vc = ssa.Val("vc", vec_ty)
  p_in = ssa.Val("p_in", vec_ty)
  p_out = ssa.Val("p_out", vec_ty)
  u2 = ssa.Val("u", vec_ty)
  out2 = ssa.Val("out", Float64)
  fn_nested = ssa.Function(
    "nested_phi_view_cow_liveness",
    [f1, f2],
    [
      ssa.Map((six,), (i2,), [], (x2,), (ir.Cast(ops.iadd(i2, ops.ONE), Float64),)),
      ssa.If(
        ops.cmp("gt", f1, ir.Const(0.0, Float64)),
        then=[
          ssa.If(
            ops.cmp("gt", f2, ir.Const(0.0, Float64)),
            then=[SliceView(va, x2, (ops.ZERO,), (six,), (ops.ONE,), view_of=x2)],
            orelse=[SliceView(vb, x2, (ops.ZERO,), (six,), (ops.ONE,), view_of=x2)],
            phis=(ssa.Phi(p_in, va, vb),),
          )
        ],
        orelse=[SliceView(vc, x2, (ops.ZERO,), (six,), (ops.ONE,), view_of=x2)],
        phis=(ssa.Phi(p_out, p_in, vc),),
      ),
      SetItem(u2, x2, (ops.ZERO,), ir.Const(99.0, Float64)),
      ssa.Const(out2, ops.prim("add", (TensorGet(p_out, (ops.ZERO,)), TensorGet(u2, (ops.ZERO,))), Float64)),
    ],
    [out2],
  )
  verify_ssa(fn_nested)
  ir_fn2 = verify_ir(bufferize_ssa_to_ir(fn_nested))
  assert ir_fn2._ssa_bufferize_stats["cow_allocs"] >= 1
  assert ir_fn2._ssa_bufferize_stats["inplace_reuses"] == 0
  for bk in ("c", "multicore"):
    run2 = _compile_ssa(fn_nested, bk)
    for args in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0)):
      np.testing.assert_allclose(run2(*args), 100.0, rtol=1e-12, atol=1e-12)
