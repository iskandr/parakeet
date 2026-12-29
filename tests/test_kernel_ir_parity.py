"""End-to-end CUDA simulator & codegen parity tests for KernelIR Step 1A (#761)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import cuda as cuda_mod
from parakeet.backends.kernel_emit_cuda import emit_cuda_kernel
from parakeet.backends.kernel_ir import (
  BufferArg,
  ErrorFlagArg,
  ForLoop,
  IRStmtBlock,
  KernelFn,
  LaunchContract,
  PackedNullUnpack,
  ScalarArg,
  ScalarDecl,
  WarpReduce,
)
from parakeet.ndtypes import Bool, Float32, Int32, Int64, UInt8
from parakeet.syntax import ir
from parakeet.target import TargetProfile


@par.jit
def _rolling_edit_distance(a, b):
  """Batched 2-row rolling-row Levenshtein DP exercising block-resident anti-diagonal wavefront."""
  n_pairs, m = a.shape
  n = b.shape[1]
  out = np.empty(n_pairs, dtype=np.int64)

  def _one_pair(p):
    prev = np.empty(n + 1, dtype=np.int64)
    curr = np.empty(n + 1, dtype=np.int64)
    for j in range(n + 1):
      prev[j] = j
    for i in range(1, m + 1):
      curr[0] = i
      for j in range(1, n + 1):
        sub_cost = 0 if a[p, i - 1] == b[p, j - 1] else 1
        d1 = prev[j] + 1
        d2 = curr[j - 1] + 1
        d3 = prev[j - 1] + sub_cost
        best = d1 if d1 < d2 else d2
        curr[j] = d3 if d3 < best else best
      for j in range(n + 1):
        prev[j] = curr[j]
    out[p] = prev[n]

  par.parfor(_one_pair, n_pairs)
  return out


@par.jit
def _block_resident_coop_maps(x):
  """Batched 1-CTA-per-lane block-resident kernel with inner cooperative IndexMaps."""
  n, m = x.shape
  out = np.empty(n, dtype=np.float32)

  def _row(r):
    tmp = np.empty(m, dtype=np.float32)
    for j in range(m):
      tmp[j] = x[r, j] * np.float32(2.0) + np.float32(1.0)
    acc = np.float32(0.0)
    for j in range(m):
      acc += tmp[j] * tmp[j]
    out[r] = acc

  par.parfor(_row, n)
  return out


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX")
def test_block_resident_wavefront_kernel_ir_sim_parity(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(761)
  a = rng.integers(0, 4, size=(6, 11), dtype=np.int64)
  b = rng.integers(0, 4, size=(6, 13), dtype=np.int64)

  with par.options(backend="c", verify=True):
    ref = _rolling_edit_distance(a, b)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    spec = _rolling_edit_distance.specialize(a, b)
    got = _rolling_edit_distance(a, b)
  np.testing.assert_array_equal(got, ref)
  assert any(k.device is not None and "parakeet_wf_d" in k.device.source for k in spec.module.kernels)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX")
def test_block_resident_coop_index_map_kernel_ir_sim_parity(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(762)
  x = rng.standard_normal((8, 37)).astype(np.float32)

  with par.options(backend="c", verify=True):
    ref = _block_resident_coop_maps(x)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    got = _block_resident_coop_maps(x)
  np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_kernel_ir_packed_null_and_custom_warp_reduce_emission():
  """Emit a verified KernelFn using PackedNullUnpack + custom user WarpReduce (non-allowlist combiner)."""
  n_var = ir.Var("n", Int64)
  x_buf = ir.Var("x", ir.BufType(Float32))
  out_buf = ir.Var("out", ir.BufType(Float32))
  acc = ir.Var("acc", Float32)
  peer = ir.Var("peer", Float32)
  j = ir.Var("j", Int64)
  is_valid = ir.Var("is_valid", Bool)
  # Custom associative/commutative combiner: max(acc, peer)
  combine = ir.Prim("max", (acc, peer), Float32)
  params = (
    ScalarArg("parakeet_total", Int64, is_runtime_extent=True),
    ScalarArg("parakeet_csize", Int64, is_runtime_extent=True),
    ScalarArg(n_var.name, Int64, var=n_var),
    ErrorFlagArg("parakeet_error", flag_name="parakeet_flag", info_name="parakeet_info"),
    BufferArg(x_buf.name, Float32, var=x_buf, restrict=True, const=True),
    BufferArg("nulls", UInt8, is_packed_bitmap=True, restrict=True, const=True),
    BufferArg(out_buf.name, Float32, var=out_buf, written=True, restrict=True),
  )
  lc = LaunchContract.from_params(params, threads_per_block=128)
  fn = KernelFn(
    name="parakeet_kernel",
    params=params,
    body=(
      ScalarDecl("parakeet_lane", scalar_type=Int32, const=True, raw_c_init="threadIdx.x & 31"),
      ScalarDecl(acc, init_expr=ir.Const(-1e30, Float32)),
      ForLoop(
        var=j,
        start="parakeet_lane",
        stop=n_var,
        step="32",
        declare_var=True,
        var_type=Int64,
        body=(
          PackedNullUnpack("nulls", j, is_valid.name),
          IRStmtBlock(
            (
              ir.Assign(
                acc,
                ir.Prim(
                  "select",
                  (is_valid, ir.Prim("max", (acc, ir.Load(x_buf, j)), Float32), acc),
                  Float32,
                ),
              ),
            )
          ),
        ),
      ),
      WarpReduce((acc,), (peer,), (combine,), broadcast_lane0=True, subgroup_size=32),
    ),
    launch_contract=lc,
    target=TargetProfile.for_cuda_arch((8, 0)),
  )
  src = emit_cuda_kernel(fn, cuda_mod.CudaEmitter(), cuda_mod.PRELUDE, verify=True)
  assert (
    f"const bool {is_valid.name} = (((nulls_d[(({j.name}) + (0)) >> 3] >> ((({j.name}) + (0)) & 7)) & 1u) != 0u);"
    in src
  )
  assert f"parakeet_shfl_down({acc.name}, delta);" in src
  assert f"parakeet_shfl_bcast({acc.name}, 0);" in src
