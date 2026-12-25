"""Tests for PTX v4.f32 column-reduce / If-tree / transpose vectorization, warp-reduce SMEM row cache, PTX CSE, and tiling int64 checks."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.ptx import (
  PtxEmitter,
  bundle_ptx_module,
  emit_ptx_entry_body,
  verify_ptx,
)
from parakeet.syntax import ir, ops
from parakeet.ndtypes import BufType, ScalarType
from parakeet.transforms.tiling import _address_polynomial, _is_i64_type, tile_projected_reductions

pytestmark = pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires a POSIX C++ toolchain")


def _emit_and_verify_all_ptx(spec, *, arch: str = "sm_80") -> list[tuple[ir.ParLoop, str]]:
  planner = par.api.get_backend("cuda").device().planner()
  planner.fresh_bufs = frozenset(s.var.uid for s in ir.walk_stmts(spec.function.body) if isinstance(s, ir.Alloc))
  out: list[tuple[ir.ParLoop, str]] = []
  for idx, ki in enumerate(spec.module.kernels):
    kp = planner.generate(ki.loop, ki.free)
    body = emit_ptx_entry_body(kp, f"k_{idx}", arch=arch)
    if body is not None:
      verify_ptx(bundle_ptx_module([body], arch=arch))
      out.append((ki.loop, body))
  return out


def test_3d_column_reduce_flattens_axes_and_emits_v4_ptx(monkeypatch):
  """Multi-axis (B, T, C) -> (C,) column reduction flattens row-major axes and emits v4.f32 PTX."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(11)
  x = rng.standard_normal((16, 32, 128)).astype(np.float32)

  @par.jit
  def col_sum_3d(a):
    return np.sum(a, axis=(0, 1))

  with par.options(backend="cuda", device_threshold=1, verify=True, tensor_cores=False):
    spec = col_sum_3d.specialize(x)
    got = col_sum_3d(x)

  np.testing.assert_allclose(got, np.sum(x, axis=(0, 1)), rtol=1e-4, atol=1e-4)
  ptx_entries = _emit_and_verify_all_ptx(spec)
  col_entries = [body for loop, body in ptx_entries if loop.column_reduce is not None]
  assert col_entries, "expected ColumnReducePlan PTX kernel"
  col_ptx = col_entries[0]
  assert "ld.global.nc.v4.f32" in col_ptx or "ld.global.v4.f32" in col_ptx
  assert "st.shared.v4.f32" in col_ptx
  assert "shfl.sync.down.b32" in col_ptx
  assert "L_col_v4_uh" in col_ptx


def test_column_reduce_v4_supports_custom_monoid_fold(monkeypatch):
  """v4.f32 column_reduce fast path generalizes to arbitrary user-defined folds with safe identity."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(17)
  x = (rng.uniform(-0.02, 0.02, size=(64, 128))).astype(np.float32)

  def combine(a, b):
    return a + b

  @par.jit
  def custom_col_red(a):
    return par.reduce(combine, a, axis=0, init=np.float32(0.0))

  with par.options(backend="cuda", device_threshold=1, verify=True, tensor_cores=False):
    spec = custom_col_red.specialize(x)
    got = custom_col_red(x)

  np.testing.assert_allclose(got, np.sum(x, axis=0), rtol=1e-4, atol=1e-4)
  ptx_entries = _emit_and_verify_all_ptx(spec)
  col_entries = [body for loop, body in ptx_entries if loop.column_reduce is not None]
  assert col_entries, "expected ColumnReducePlan PTX kernel for custom fold"
  assert "v4.f32" in col_entries[0]


def test_column_reduce_non_multiple_of_4_verifies_ptx(monkeypatch):
  """Unaligned column counts (C % 4 != 0) keep scalar fallback intact and pass PTX verification."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(23)
  x = rng.standard_normal((16, 17, 37)).astype(np.float32)

  @par.jit
  def col_sum_odd(a):
    return np.sum(a, axis=(0, 1))

  with par.options(backend="cuda", device_threshold=1, verify=True, tensor_cores=False):
    spec = col_sum_odd.specialize(x)
    got = col_sum_odd(x)

  np.testing.assert_allclose(got, np.sum(x, axis=(0, 1)), rtol=1e-4, atol=1e-4)
  ptx_entries = _emit_and_verify_all_ptx(spec)
  col_entries = [body for loop, body in ptx_entries if loop.column_reduce is not None]
  assert col_entries
  assert "L_col_scalar" in col_entries[0]


def test_ptx_vec4_handles_4d_transpose_floordiv_and_if_tree(monkeypatch):
  """4-D transpose with trailing multiple-of-4 dimension and multi-output batched map emit valid v4.f32 PTX."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(29)
  x = rng.standard_normal((4, 8, 16, 32)).astype(np.float32)

  @par.jit
  def transpose_4d(a):
    return np.transpose(a, (0, 2, 1, 3)) + np.float32(1.0)

  with par.options(backend="cuda", device_threshold=1, verify=True, tensor_cores=False):
    spec = transpose_4d.specialize(x)
    got = transpose_4d(x)

  np.testing.assert_allclose(got, np.transpose(x, (0, 2, 1, 3)) + np.float32(1.0), rtol=1e-5, atol=1e-5)
  ptx_entries = _emit_and_verify_all_ptx(spec)
  assert any("v4.f32" in body for _, body in ptx_entries), "expected v4.f32 vectorization for 4-D transpose"

  # Multi-tensor elementwise update (fused into flat If-tree on GPU)
  a1 = rng.standard_normal((128,)).astype(np.float32)
  a2 = rng.standard_normal((256,)).astype(np.float32)
  b1 = rng.standard_normal((128,)).astype(np.float32)
  b2 = rng.standard_normal((256,)).astype(np.float32)

  @par.jit
  def multi_upd(x1, y1, x2, y2):
    return x1 + np.float32(0.5) * y1, x2 + np.float32(0.5) * y2

  with par.options(backend="cuda", device_threshold=1, verify=True, tensor_cores=False):
    spec_m = multi_upd.specialize(a1, b1, a2, b2)
    o1, o2 = multi_upd(a1, b1, a2, b2)

  np.testing.assert_allclose(o1, a1 + np.float32(0.5) * b1, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(o2, a2 + np.float32(0.5) * b2, rtol=1e-5, atol=1e-5)
  ptx_m = _emit_and_verify_all_ptx(spec_m)
  assert any("v4.f32" in body for _, body in ptx_m), "expected v4.f32 vectorization for multi-tensor map"


@pytest.mark.parametrize("k_dim", [64, 600])
def test_warp_reduce_smem_row_cache_and_hoist_in_ptx(monkeypatch, k_dim):
  """Multi-stage warp reduction (LayerNorm) emits shared-memory row cache in PTX and matches CPU for K<=512 and K>512."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(31 + k_dim)
  x = rng.standard_normal((16, k_dim)).astype(np.float32)
  g = rng.standard_normal((k_dim,)).astype(np.float32)
  b = rng.standard_normal((k_dim,)).astype(np.float32)

  @par.jit
  def layernorm(a, gamma, beta):
    mu = np.mean(a, axis=-1, keepdims=True)
    xc = a - mu
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    return xc / np.sqrt(var + np.float32(1e-5)) * gamma + beta

  with par.options(backend="c"):
    ref = layernorm(x, g, b)
  with par.options(backend="cuda", device_threshold=1, verify=True, tensor_cores=False):
    spec = layernorm.specialize(x, g, b)
    got = layernorm(x, g, b)

  np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)
  ptx_entries = _emit_and_verify_all_ptx(spec)
  warp_entries = [body for loop, body in ptx_entries if loop.warp_reduce is not None]
  assert warp_entries, "expected WarpRowReducePlan PTX kernel"
  wptx = warp_entries[0]
  assert "rc_row_0" in wptx
  assert "st.shared.f32" in wptx
  assert "ld.shared.f32" in wptx


def test_ptx_cse_deduplicates_const_cmp_select_neg_and_invalidates_on_redef():
  """PtxEmitter deduplicates repeated Const/cmp/select/neg in a block and invalidates stale CSE on redef."""
  em = PtxEmitter(arch="sm_80")
  f32 = ScalarType("float32")
  x = ir.Var("x", f32)
  y = ir.Var("y", f32)
  xr = em.ensure_var_reg(x)
  yr = em.ensure_var_reg(y)
  em.emit(f"mov.f32 {xr}, 0f3f800000;", defs=(xr,))
  em.emit(f"mov.f32 {yr}, 0f40000000;", defs=(yr,))

  c1 = em.expr(ir.Const(2.5, f32))
  c2 = em.expr(ir.Const(2.5, f32))
  assert c1 == c2

  cmp1 = em.expr(ir.Prim("lt", (x, y), ScalarType("bool")))
  cmp2 = em.expr(ir.Prim("lt", (x, y), ScalarType("bool")))
  assert cmp1 == cmp2

  sel1 = em.expr(ir.Prim("select", (ir.Prim("lt", (x, y), ScalarType("bool")), x, y), f32))
  sel2 = em.expr(ir.Prim("select", (ir.Prim("lt", (x, y), ScalarType("bool")), x, y), f32))
  assert sel1 == sel2

  neg1 = em.expr(ir.Prim("neg", (x,), f32))
  neg2 = em.expr(ir.Prim("neg", (x,), f32))
  assert neg1 == neg2

  # Redefining xr must invalidate cached expressions depending on xr
  em.emit(f"mov.f32 {xr}, 0f40400000;", defs=(xr,))
  neg3 = em.expr(ir.Prim("neg", (x,), f32))
  assert neg3 != neg1


def test_tiling_is_i64_type_and_sm_proportional_partitions():
  """_is_i64_type accepts distinct ScalarType('int64') instances and rejects BufType; partitions scale with SM count."""
  fresh_i64 = ScalarType("int64")
  assert _is_i64_type(fresh_i64)
  assert _is_i64_type(ops.I)
  assert not _is_i64_type(ScalarType("int32"))
  assert not _is_i64_type(ScalarType("float32"))
  assert not _is_i64_type(BufType(ScalarType("int64")))

  v = ir.Var("idx", fresh_i64)
  poly = ir.Prim("add", (ir.Prim("mul", (v, ir.Const(4, fresh_i64)), fresh_i64), ir.Const(1, fresh_i64)), fresh_i64)
  assert _address_polynomial(poly, set())

  @dataclass
  class _FakeTarget:
    kind: str = "cuda"
    num_compute_units: int = 108

  @dataclass
  class _FakeOpts:
    tiling: bool = True
    skip: tuple[str, ...] = ()
    target: _FakeTarget = None  # type: ignore[assignment]

  for sm_count, expected_parts in ((108, 64), (32, 16), (8, 8)):
    f32 = ScalarType("float32")
    n_rows = ir.Var("M", ops.I)
    n_cols = ir.Var("N", ops.I)
    x_buf = ir.Var("x", BufType(f32))
    out_buf = ir.Var("out", BufType(f32))
    col_i = ir.Var("c", ops.I)
    row_i = ir.Var("r", ops.I)
    acc_v = ir.Var("acc", f32)
    a_v = ir.Var("a", f32)
    b_v = ir.Var("b", f32)
    idx_e = ops.iadd(ops.imul(row_i, n_cols), col_i)
    fold = ir.Fold(
      result=acc_v,
      value=ir.Load(x_buf, idx_e),
      a=a_v,
      b=b_v,
      combine=[],
      combined=ir.Prim("add", (a_v, b_v), f32),
      init=ir.Const(0.0, f32),
      op="add",
    )
    fn_scope = ir.Scope("function", owned=[out_buf])
    map_scope = ir.Scope("map", parent=fn_scope)
    red_scope = ir.Scope("reduce", parent=map_scope)
    red = ir.IndexReduce((n_rows,), (row_i,), [], [fold], scope=red_scope, home=map_scope)
    imap = ir.IndexMap(
      (n_cols,),
      (col_i,),
      [red, ir.Store(out_buf, col_i, acc_v)],
      scope=map_scope,
    )
    fn = ir.Function(
      name="dyn_col_sum",
      params=[n_rows, n_cols, x_buf],
      body=[ir.Alloc(out_buf, n_cols, zero=False), imap],
      results=[out_buf],
      scope=fn_scope,
    )
    tile_projected_reductions(fn, _FakeOpts(target=_FakeTarget(num_compute_units=sm_count)))
    assert imap.column_reduce is not None
    assert imap.column_reduce.partitions == expected_parts
