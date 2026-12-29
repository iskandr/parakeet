"""Tests for outlined SVD/eigh linalg helpers, trimmed worker PCH, and lowered split-entry threshold."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from examples.bio_algorithms import (
  batched_kabsch_rmsd,
  batched_kabsch_rmsd_comp,
  batched_kabsch_rmsd_loop,
)
from parakeet.backends import c as c_backend
from parakeet.backends import cuda as cuda_backend
from parakeet.backends import toolchain


def _fd_grad(fn, x, eps=1e-6):
  g = np.zeros_like(x, dtype=np.float64)
  for idx in np.ndindex(x.shape):
    xp = x.copy()
    xm = x.copy()
    xp[idx] += eps
    xm[idx] -= eps
    g[idx] = (fn(xp) - fn(xm)) / (2.0 * eps)
  return g


@par.jit
def _svd_full(a):
  return np.linalg.svd(a, full_matrices=True, compute_uv=True)


@par.jit
def _svd_thin(a):
  return np.linalg.svd(a, full_matrices=False, compute_uv=True)


@par.jit
def _svd_vals(a):
  return np.linalg.svd(a, full_matrices=False, compute_uv=False)


@par.jit
def _eigh_lower(a):
  return np.linalg.eigh(a, UPLO="L")


@par.jit
def _eigh_upper(a):
  return np.linalg.eigh(a, UPLO="U")


@par.jit
def _eigvalsh_fn(a):
  return np.linalg.eigvalsh(a)


@par.jit
def _simple_add(x, y):
  return x + y


@par.jit
def _all_math_ops(x, y):
  return (
    np.sqrt(np.abs(x) + 1.0)
    + np.exp(np.tanh(x * 0.1))
    + np.exp2(x * 0.1)
    + np.expm1(x * 0.1)
    + np.log(np.abs(x) + 1.5)
    + np.log10(np.abs(x) + 1.5)
    + np.log2(np.abs(x) + 1.5)
    + np.log1p(np.abs(x) * 0.5)
    + np.sin(x)
    + np.cos(x)
    + np.tan(x * 0.2)
    + np.arcsin(np.tanh(x * 0.2))
    + np.arccos(np.tanh(x * 0.2))
    + np.arctan(x)
    + np.sinh(x * 0.2)
    + np.cosh(x * 0.2)
    + np.arcsinh(x)
    + np.arccosh(np.abs(x) + 1.5)
    + np.arctanh(np.tanh(x * 0.2))
    + np.floor(x)
    + np.ceil(x)
    + np.trunc(x)
    + np.rint(x)
    + np.cbrt(x)
    + np.arctan2(x, y + 2.0)
    + np.hypot(x, y)
    + np.copysign(x, y)
    + np.power(np.abs(x) + 1.1, 1.5)
    + np.fmod(x, np.abs(y) + 1.0)
  )


@par.jit
def _math_predicates(x):
  return np.isnan(x), np.isinf(x), np.isfinite(x), np.signbit(x)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(3, 3), (5, 3), (3, 5), (4, 5, 3), (4, 3, 5)])
def test_outlined_svd_2d_and_batched_3d(dtype, shape):
  rng = np.random.default_rng(123)
  A = rng.standard_normal(shape).astype(dtype)
  tol = 1e-4 if dtype == np.float32 else 1e-9

  for fn, full in [(_svd_full, True), (_svd_thin, False)]:
    U, S, Vt = fn(A)
    U_ref, S_ref, Vt_ref = np.linalg.svd(A, full_matrices=full)
    assert U.shape == U_ref.shape and Vt.shape == Vt_ref.shape
    np.testing.assert_allclose(S, S_ref, rtol=tol, atol=tol)
    if A.ndim == 2:
      k = S.shape[0]
      recon = (U[:, :k] * S[None, :]) @ Vt[:k, :]
      np.testing.assert_allclose(U.T @ U, np.eye(U.shape[1], dtype=dtype), rtol=tol, atol=tol)
      np.testing.assert_allclose(Vt @ Vt.T, np.eye(Vt.shape[0], dtype=dtype), rtol=tol, atol=tol)
    else:
      k = S.shape[1]
      recon = np.einsum("bik,bk,bkj->bij", U[:, :, :k], S, Vt[:, :k, :])
    np.testing.assert_allclose(recon, A, rtol=tol, atol=tol)

  S_only = _svd_vals(A)
  np.testing.assert_allclose(S_only, np.linalg.svd(A, compute_uv=False), rtol=tol, atol=tol)


def test_outlined_svd_rank_deficient_and_zero():
  A_zero = np.zeros((4, 3), dtype=np.float64)
  U, S, Vt = _svd_full(A_zero)
  np.testing.assert_allclose(S, np.zeros(3), atol=1e-12)
  np.testing.assert_allclose(U.T @ U, np.eye(4), atol=1e-10)
  np.testing.assert_allclose(Vt @ Vt.T, np.eye(3), atol=1e-10)

  v = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
  A_r1 = v.T @ v
  U1, S1, Vt1 = _svd_full(A_r1)
  np.testing.assert_allclose((U1 * S1[None, :]) @ Vt1, A_r1, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(U1.T @ U1, np.eye(3), atol=1e-10)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(4, 4), (3, 4, 4)])
def test_outlined_eigh_2d_and_batched_3d(dtype, shape):
  rng = np.random.default_rng(77)
  M = rng.standard_normal(shape).astype(dtype)
  sym = (0.5 * (M + np.swapaxes(M, -1, -2))).astype(dtype)
  tol = 1e-4 if dtype == np.float32 else 1e-9

  for fn, uplo in [(_eigh_lower, "L"), (_eigh_upper, "U")]:
    w, V = fn(sym)
    w_ref, _ = np.linalg.eigh(sym, UPLO=uplo)
    np.testing.assert_allclose(w, w_ref, rtol=tol, atol=tol)
    if sym.ndim == 2:
      recon = (V * w[None, :]) @ V.T
      np.testing.assert_allclose(V.T @ V, np.eye(sym.shape[0], dtype=dtype), rtol=tol, atol=tol)
    else:
      recon = np.einsum("bik,bk,bjk->bij", V, w, V)
    np.testing.assert_allclose(recon, sym, rtol=tol, atol=tol)

  w_only = _eigvalsh_fn(sym)
  np.testing.assert_allclose(w_only, np.linalg.eigvalsh(sym), rtol=tol, atol=tol)


def test_svd_and_eigh_jvp_and_vjp():
  rng = np.random.default_rng(2026)

  # eigh JVP & VJP
  M = rng.standard_normal((4, 4))
  dM = rng.standard_normal((4, 4))
  W_val = np.array([1.0, -2.0, 0.5, 3.0])
  Q = rng.standard_normal((4, 4))

  def f_eigh(X):
    w, V = np.linalg.eigh(0.5 * (X + X.T))
    return np.sum(W_val * w) + np.sum(Q * (V * V))

  val, dval = par.jvp(f_eigh, (M,), (dM,))
  eps = 1e-6
  fd_dir = (f_eigh(M + eps * dM) - f_eigh(M - eps * dM)) / (2.0 * eps)
  np.testing.assert_allclose(val, f_eigh(M), rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(dval, fd_dir, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(par.grad(f_eigh)(M), _fd_grad(f_eigh, M), rtol=1e-5, atol=1e-5)

  # svd JVP & VJP across square, tall, wide, full_matrices, and compute_uv=False
  for shape in [(3, 3), (5, 3), (3, 5)]:
    A = rng.standard_normal(shape)
    dA = rng.standard_normal(shape)
    k = min(shape)
    Ws = rng.standard_normal((k,))
    Wuv = rng.standard_normal(shape)

    for full in (False, True):

      def f_svd(X, _full=full, _k=k):
        U, S, Vt = np.linalg.svd(X, full_matrices=_full)
        recon = (U[:, :_k] * S[None, :]) @ Vt[:_k, :]
        return np.sum(Ws * S) + np.sum(Wuv * (recon * recon))

      v_s, dv_s = par.jvp(f_svd, (A,), (dA,))
      fd_s = (f_svd(A + eps * dA) - f_svd(A - eps * dA)) / (2.0 * eps)
      np.testing.assert_allclose(v_s, f_svd(A), rtol=1e-9, atol=1e-9)
      np.testing.assert_allclose(dv_s, fd_s, rtol=1e-5, atol=1e-5)

    def f_s_only(X):
      return np.sum(Ws * np.linalg.svd(X, compute_uv=False))

    v_so, dv_so = par.jvp(f_s_only, (A,), (dA,))
    fd_so = (f_s_only(A + eps * dA) - f_s_only(A - eps * dA)) / (2.0 * eps)
    np.testing.assert_allclose(v_so, f_s_only(A), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(dv_so, fd_so, rtol=1e-5, atol=1e-5)


def test_kabsch_compact_ir_and_incremental_linalg_object(tmp_path):
  rng = np.random.default_rng(5)
  P = rng.standard_normal((16, 64, 3))
  Q = rng.standard_normal((64, 3))
  x = rng.standard_normal(64)
  y = rng.standard_normal(64)

  core_dir = tmp_path / "core"
  with par.options(cache_dir=str(tmp_path), backend="multicore", num_threads=2):
    # Non-linalg function must NOT build parakeet_linalg_*.o
    np.testing.assert_allclose(_simple_add(x, y), x + y)
    assert list(core_dir.glob("parakeet_linalg_*.o")) == []

    # Kabsch uses outlined svd_tall_f64: compact IR + single cached parakeet_linalg_*.o
    sp = batched_kabsch_rmsd.specialize(P, Q)
    assert len(sp.ir.splitlines()) < 350
    out_par = batched_kabsch_rmsd(P, Q)
    out_comp = batched_kabsch_rmsd_comp(P, Q)
    out_loop = batched_kabsch_rmsd_loop(P, Q, _backend="c")
    np.testing.assert_allclose(out_par, out_comp, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(out_par, out_loop, rtol=1e-10, atol=1e-10)

    if sys.platform != "win32" and toolchain.get_toolchain().kind in ("gcc", "clang"):
      assert len(list(core_dir.glob("parakeet_linalg_*.o"))) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulate C compilation uses POSIX headers")
def test_cuda_simulate_outlined_svd_eigh_and_kabsch(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(19)
  P = rng.standard_normal((8, 32, 3))
  Q = rng.standard_normal((32, 3))
  spec = batched_kabsch_rmsd.specialize(P, Q, _backend="cuda")
  out_cu = batched_kabsch_rmsd(P, Q, _backend="cuda")
  out_cpu = batched_kabsch_rmsd(P, Q, _backend="multicore")
  np.testing.assert_allclose(out_cu, out_cpu, rtol=1e-10, atol=1e-10)

  # Trimmed CUDA kernel includes the svd_tall_f64 definition (not just its call site)
  # only for the Kabsch kernel, not non-linalg kernels.
  for sym in (
    "parakeet_svd_tall_f32",
    "parakeet_svd_tall_f64",
    "parakeet_eigh_jacobi_f32",
    "parakeet_eigh_jacobi_f64",
  ):
    assert sym in cuda_backend._DEF_TO_SECTIONS
  trimmed_k0 = cuda_backend._trim_cuda_prelude(spec.kernels[0])
  trimmed_k1 = cuda_backend._trim_cuda_prelude(spec.kernels[1])
  assert "parakeet_svd_tall_f64" not in trimmed_k0
  assert "PARAKEET_LINALG_FN int64_t parakeet_svd_tall_f64(" in trimmed_k1
  assert trimmed_k1.count("parakeet_svd_tall_f64") >= 2
  assert "parakeet_eigh_jacobi_f64" not in trimmed_k1
  assert len(trimmed_k1.splitlines()) < len(spec.kernels[1].splitlines())
  assert len(trimmed_k1.splitlines()) < 800

  # Batched 3-D SVD & eigh on simulated CUDA (both f32 and f64)
  for dt in (np.float32, np.float64):
    tol = 1e-4 if dt == np.float32 else 1e-9
    A3 = rng.standard_normal((3, 5, 3)).astype(dt)
    U, S, Vt = _svd_thin(A3, _backend="cuda")
    np.testing.assert_allclose(S, np.linalg.svd(A3, compute_uv=False), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.einsum("bik,bk,bkj->bij", U, S, Vt), A3, rtol=tol, atol=tol)

    M3 = rng.standard_normal((3, 4, 4)).astype(dt)
    M3 = (0.5 * (M3 + np.swapaxes(M3, -1, -2))).astype(dt)
    w, V = _eigh_lower(M3, _backend="cuda")
    np.testing.assert_allclose(w, np.linalg.eigvalsh(M3), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.einsum("bik,bk,bjk->bij", V, w, V), M3, rtol=tol, atol=tol)


def test_trimmed_worker_pch_math_and_predicates():
  rng = np.random.default_rng(31)
  for dt in (np.float32, np.float64):
    tol = 1e-4 if dt == np.float32 else 1e-10
    x = rng.standard_normal(128).astype(dt)
    y = rng.standard_normal(128).astype(dt)
    got = _all_math_ops(x, y, _backend="multicore")
    expected = _all_math_ops(x, y, _backend="python")
    np.testing.assert_allclose(got, expected, rtol=tol, atol=tol)

    special = np.array([-0.0, 0.0, 1.0, -2.5, np.nan, np.inf, -np.inf], dtype=dt)
    g_nan, g_inf, g_fin, g_sb = _math_predicates(special, _backend="multicore")
    np.testing.assert_array_equal(g_nan, np.isnan(special))
    np.testing.assert_array_equal(g_inf, np.isinf(special))
    np.testing.assert_array_equal(g_fin, np.isfinite(special))
    np.testing.assert_array_equal(g_sb, np.signbit(special))


def test_lowered_split_entry_threshold_and_single_cached_worker(tmp_path):
  if sys.platform == "win32" or toolchain.get_toolchain().kind not in ("gcc", "clang"):
    pytest.skip("split worker compilation is POSIX gcc/clang only")
  from parakeet.ndtypes import Float64
  from parakeet.syntax import ir

  # Verify a loop-free module with 1 worker and entry_bytes >= 8 KiB splits with entry_opt_level=0
  x_buf = ir.Var("x_buf", ir.BufType(Float64))
  x_off = ir.Var("x_off", ir.Int64)
  x_n = ir.Var("x_n", ir.Int64)
  p = ir.ArrayParam(x_buf, x_off, (x_n,), None)
  out_buf = ir.Var("out_buf", ir.BufType(Float64))
  body: list[ir.Stmt] = [ir.Alloc(out_buf, x_n)]
  # Pad loop-free entry above 8 KiB (~10 KiB of straight-line scalar arithmetic)
  acc: ir.Expr = x_n
  for i in range(260):
    v = ir.Var(f"pad_{i}", ir.Int64)
    body.append(ir.Assign(v, ir.Prim("add", (acc, ir.Const(i + 1, ir.Int64)), ir.Int64)))
    acc = v
  chunk = ir.Var("chunk", ir.Int64)
  start = ir.Var("start", ir.Int64)
  stop = ir.Var("stop", ir.Int64)
  iv = ir.Var("iv", ir.Int64)
  lp_sc = ir.Scope("loop")
  pl = ir.ParLoop(
    total=x_n,
    nchunks=ir.Const(1, ir.Int64),
    chunk=chunk,
    start=start,
    stop=stop,
    body=[
      ir.ForRange(
        iv,
        start,
        stop,
        ir.Const(1, ir.Int64),
        [ir.Store(out_buf, iv, ir.Load(x_buf, ir.Prim("add", (x_off, iv), ir.Int64)))],
        lp_sc,
      )
    ],
    scope=ir.Scope("par"),
    kind="map",
  )
  body.append(pl)
  fn = ir.Function(
    "large_loopfree_entry",
    [p],
    body,
    [ir.ArrayResult(out_buf, ir.Const(0, ir.Int64), (x_n,), (ir.Const(1, ir.Int64),), Float64)],
    ir.Scope("function", owned=[out_buf]),
  )
  with par.options(cache_dir=str(tmp_path), num_threads=2, opt_level=3):
    em = c_backend.HostEmitter(fn, device=None)
    em.module()
    assert em.entry_bytes >= 8 * 1024
    assert em.entry_unit is not None
    assert em.worker_specs is not None and len(em.worker_specs) == 1
    assert em.entry_opt_level == 0
