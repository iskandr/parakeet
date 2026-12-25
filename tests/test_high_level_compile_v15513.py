"""Unit tests for v1.55.13 high-level compilation optimizations and fixes."""

from __future__ import annotations

import gc
import threading
import types

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import cuda as cuda_mod
from parakeet.backends.cfamily import defined_vars, owned_vars
from parakeet.backends.device import KernelPlan
from parakeet.ndtypes import BufType, Float32, Int64
from parakeet.syntax import ir, ops
from parakeet.transforms import algebraic_properties, fusion, index_simplify, outline


def test_single_body_svd_2d_and_batched_3d():
  @par.jit
  def svd_full(a):
    return np.linalg.svd(a, full_matrices=True, compute_uv=True)

  @par.jit
  def svd_thin(a):
    return np.linalg.svd(a, full_matrices=False, compute_uv=True)

  @par.jit
  def svd_vals(a):
    return np.linalg.svd(a, full_matrices=False, compute_uv=False)

  rng = np.random.default_rng(7)
  for shape in [(3, 3), (6, 3), (3, 6), (4, 5, 3), (4, 3, 5)]:
    A = rng.standard_normal(shape)
    for fn, full in [(svd_full, True), (svd_thin, False)]:
      U, S, Vt = fn(A)
      U_ref, S_ref, Vt_ref = np.linalg.svd(A, full_matrices=full)
      np.testing.assert_allclose(S, S_ref, rtol=1e-6, atol=1e-6)
      assert U.shape == U_ref.shape
      assert Vt.shape == Vt_ref.shape
      if A.ndim == 2:
        k = S.shape[0]
        recon = (U[:, :k] * S[None, :]) @ Vt[:k, :]
      else:
        k = S.shape[1]
        recon = np.einsum("bik,bk,bkj->bij", U[:, :, :k], S, Vt[:, :k, :])
      np.testing.assert_allclose(recon, A, rtol=1e-6, atol=1e-6)
    S_only = svd_vals(A)
    S_ref = np.linalg.svd(A, compute_uv=False)
    np.testing.assert_allclose(S_only, S_ref, rtol=1e-6, atol=1e-6)


def test_svd_grad_and_compact_kabsch_ir():
  rng = np.random.default_rng(11)
  for shape in [(3, 3), (5, 3), (3, 5)]:
    A = rng.standard_normal(shape)
    Ws = rng.standard_normal((min(shape),))

    def loss(X):
      U, S, Vt = np.linalg.svd(X, full_matrices=False)
      recon = (U * S[None, :]) @ Vt
      return np.sum(Ws * S) + 0.5 * np.sum(recon * recon)

    g = par.grad(loss)(A)
    eps = 1e-6
    fd = np.zeros_like(A)
    for idx in np.ndindex(shape):
      Ap = A.copy()
      Am = A.copy()
      Ap[idx] += eps
      Am[idx] -= eps
      fd[idx] = (loss(Ap) - loss(Am)) / (2.0 * eps)
    np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-5)

  from examples.bio_algorithms import batched_kabsch_rmsd

  P = rng.standard_normal((16, 64, 3))
  Q = rng.standard_normal((64, 3))
  with par.options(backend="multicore", num_threads=2, blas=False):
    sp = batched_kabsch_rmsd.specialize(P, Q)
    # Single-body _svd_2d + tiny-axis tiling/pairwise guards keep kabsch IR compact
    assert "score_tile" not in sp.module.source
    assert len(sp.ir.splitlines()) < 650


def test_large_matmul_inside_par_map_still_tiles_on_cpu():
  @par.jit
  def batched_large_gemm(A, B):
    return par.map(lambda a, b: a @ b, A, B)

  rng = np.random.default_rng(13)
  A = rng.standard_normal((2, 32, 32)).astype(np.float32)
  B = rng.standard_normal((2, 32, 32)).astype(np.float32)
  with par.options(backend="multicore", num_threads=2, blas=False):
    out = batched_large_gemm(A, B)
    np.testing.assert_allclose(out, A @ B, rtol=1e-4, atol=1e-4)
    sp = batched_large_gemm.specialize(A, B)
    # Larger 32x32 inner contractions still get CPU cache/register tiling
    assert "parakeet_min_int64(INT64_C(32)" in sp.module.source


def test_sink_exported_increfs_and_short_leaf_outlining():
  # Build a synthetic function with 8 identical 1-D leaf updates separated by exported Increfs
  scope = ir.Scope("function")
  n_var = ir.Var("n", Int64)
  params: list[ir.Param] = [n_var]
  body: list[ir.Stmt] = []
  results: list[ir.ArrayResult] = []
  for k in range(8):
    in_buf = ir.Var(f"x_{k}", BufType(Float32))
    in_off = ir.Var(f"x_{k}_off", Int64)
    params.append(ir.ArrayParam(in_buf, in_off, (n_var,), None, writes=False))
    out_buf = ir.Var(f"y_{k}", BufType(Float32))
    scope.owned.append(out_buf)
    idx = ir.Var(f"i_{k}", Int64)
    m_sc = ir.Scope("loop", scope)
    val = ops.prim("add", (ir.Load(in_buf, idx), ir.Const(1.0, Float32)), Float32)
    mp = ir.IndexMap((n_var,), (idx,), [ir.Store(out_buf, idx, val), ir.ReleaseScope(m_sc)], m_sc, False, True)
    body.extend([ir.Alloc(out_buf, n_var), mp, ir.Incref(out_buf)])
    results.append(ir.ArrayResult(out_buf, ir.Const(0, Int64), (n_var,), (ir.Const(1, Int64),), Float32))

  # Pad to >= 80 stmts via harmless scalar assigns so outline_repeated_blocks runs
  pad_stmts = [ir.Assign(ir.Var(f"p_{j}", Int64), ir.Const(j, Int64)) for j in range(60)]
  fn = ir.Function("leaf_updates", params, pad_stmts + body, results, scope)

  assert outline.outline_repeated_blocks(fn)
  assert len(fn.subfunctions) == 1
  call_count = sum(1 for st in fn.body if isinstance(st, ir.CallSub) and st.sub_idx == 0)
  assert call_count == 8
  # All 8 exported Increfs must still be present at the tail of fn.body
  assert sum(1 for st in fn.body if isinstance(st, ir.Incref)) == 8


def test_predict_winning_variant_and_parallel_compile_module():
  # Build a fake multi-variant non-cuBLASLt plan + a fake cuBLASLt plan + two heavy kernels
  def _make_source(tag: str, pad_bytes: int = 0) -> str:
    pad = "/* " + ("x" * pad_bytes) + " */\n" if pad_bytes else ""
    return (
      cuda_mod.PRELUDE
      + f'\nextern "C" __global__ void parakeet_kernel(long long n) {{\n  {pad}int v = {tag};\n  (void)v;\n}}\n'
    )

  materialized: list[int] = []

  def _make_lazy_var(idx: int, bm: int, bn: int, bk: int):
    def _src_fn():
      materialized.append(idx)
      return _make_source(str(100 + idx), pad_bytes=12000)

    return {
      "bm": bm,
      "bn": bn,
      "bk": bk,
      "threads": 256,
      "dynamic_smem_bytes": 0,
      "source": _make_source(str(100 + idx), pad_bytes=12000) if idx == 0 else None,
      "source_fn": None if idx == 0 else _src_fn,
      "compiled": None,
    }

  # For M=64, N=64 on 108 SMs, 64x64 (idx=1) has higher pad_eff/sm_eff than 128x128 (idx=0)
  variants = [_make_lazy_var(0, 128, 128, 16), _make_lazy_var(1, 64, 64, 32), _make_lazy_var(2, 128, 64, 16)]
  dummy_loop = types.SimpleNamespace(kind="map")
  plan_mv = KernelPlan(
    loop=dummy_loop,
    source=variants[0]["source"],
    scalars=(),
    bufs=(),
    errors=(),
    written=set(),
    extra={
      "tiled": {
        "bm": 128,
        "bn": 128,
        "bk": 16,
        "shape": [("v", "m_dim"), ("v", "n_dim")],
        "variants": variants,
      }
    },
  )
  best = cuda_mod._predict_winning_variant(plan_mv, {"m_dim": 64, "n_dim": 64}, sm_count=108)
  assert best == 1

  # Also create a cuBLASLt-eligible plan that must remain untouched when defer_cublas=True
  cublas_materialized = []
  cublas_vars = [
    {"bm": 128, "bn": 128, "bk": 16, "threads": 256, "source": _make_source("200"), "compiled": None},
    {
      "bm": 64,
      "bn": 64,
      "bk": 32,
      "threads": 256,
      "source": None,
      "source_fn": lambda: (cublas_materialized.append(1), _make_source("201"))[1],
      "compiled": None,
    },
  ]
  plan_cublas = KernelPlan(
    loop=dummy_loop,
    source=cublas_vars[0]["source"],
    scalars=(),
    bufs=(),
    errors=(),
    written=set(),
    extra={
      "tiled": {
        "bm": 128,
        "bn": 128,
        "bk": 16,
        "gemm_storage": "float32",
        "shape": [("v", "m_dim"), ("v", "n_dim")],
        "variants": cublas_vars,
      }
    },
  )

  # Two heavy regular kernels + two light regular kernels
  plan_heavy = KernelPlan(
    loop=dummy_loop,
    source=_make_source("300", pad_bytes=12000),
    scalars=(),
    bufs=(),
    errors=(),
    written=set(),
    extra={},
  )
  plan_light1 = KernelPlan(
    loop=dummy_loop, source=_make_source("301", pad_bytes=100), scalars=(), bufs=(), errors=(), written=set(), extra={}
  )
  plan_light2 = KernelPlan(
    loop=dummy_loop, source=_make_source("302", pad_bytes=100), scalars=(), bufs=(), errors=(), written=set(), extra={}
  )

  # Stub CuPyDriver to observe exact compiled chunks without requiring a physical GPU
  compiled_chunks: list[str] = []

  class _FakeMod:
    def __init__(self, code: str):
      self.code = code

    def get_function(self, name: str):
      return (name, len(self.code))

  class _FakeDeviceCtx:
    def __init__(self, _dev_id):
      pass

    def __enter__(self):
      return self

    def __exit__(self, *args):
      return False

  drv = object.__new__(cuda_mod.CuPyDriver)
  drv._compiled_cache = {}
  drv._cache_lock = threading.Lock()
  drv.ptx_compiled_count = 0
  drv.nvcc_compiled_count = 0
  drv.nvrtc_compiled_count = 0
  drv._ptx_arch = "sm_80"
  drv._effective_compiler = lambda: "nvrtc"
  drv._compile_nvrtc_binary = lambda code, approx_math=False: (compiled_chunks.append(code), code.encode())[1]
  drv._load_binary_module = lambda b: _FakeMod(b.decode())
  drv.cp = types.SimpleNamespace(
    cuda=types.SimpleNamespace(
      runtime=types.SimpleNamespace(getDevice=lambda: 0),
      Device=_FakeDeviceCtx,
    )
  )

  drv.compile_module(
    [plan_mv, plan_cublas, plan_heavy, plan_light1, plan_light2],
    defer_cublas=True,
    defer_variants=True,
    shape_hints={"m_dim": 64, "n_dim": 64},
    sm_count=108,
  )

  # Only winning variant 1 materialized and compiled; variants 0 & 2 stayed untouched
  assert materialized == [1]
  assert variants[1]["compiled"] is not None
  assert variants[0]["compiled"] is None
  assert variants[2]["compiled"] is None
  # cuBLASLt plan stayed completely deferred
  assert cublas_materialized == []
  assert plan_cublas.compiled is None
  # Regular plans compiled; heavy kernels got isolated single-kernel chunks (`parakeet_kernel`),
  # while the 2 light kernels batched together (`parakeet_k0`, `parakeet_k1`)
  assert plan_heavy.compiled is not None
  assert plan_light1.compiled is not None
  assert plan_light2.compiled is not None
  assert len(compiled_chunks) == 3  # [plan_mv best_v, plan_heavy, batched(light1+light2)]
  assert sum("parakeet_kernel(" in c for c in compiled_chunks) == 2
  assert sum("parakeet_k0(" in c and "parakeet_k1(" in c for c in compiled_chunks) == 1


def test_lifted_compiler_helpers_create_zero_gc_cycles():
  a = ir.Var("a", Float32)
  b = ir.Var("b", Float32)
  t = ir.Var("t", Float32)
  blk = [ir.Assign(t, ops.prim("add", (a, b), Float32))]
  sc = ir.Scope("function")

  gc.collect()
  gc.set_debug(gc.DEBUG_SAVEALL)
  gc.garbage.clear()
  try:
    for _ in range(20):
      algebraic_properties.combiner_canonical_key(blk, [a], [b], [t])
      fusion._combiner_struct_key(blk, [a], [b], [t])
      index_simplify._dce_stmt_list(list(blk))
      defined_vars(blk)
      owned_vars(blk, sc)
    gc.collect()
    assert len(gc.garbage) == 0
  finally:
    gc.set_debug(0)
    gc.garbage.clear()
    gc.collect()
