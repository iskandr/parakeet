"""Tests for Direct PTX emission directly from verified KernelIR (#763)."""

from __future__ import annotations

import pytest

from parakeet.backends import cuda as cuda_mod
from parakeet.backends.device import KernelPlan
from parakeet.backends.gpu_layout import MmaAtom
from parakeet.backends.kernel_emit_ptx import (
  emit_ptx_from_kernel_fn,
  try_emit_ptx_entry_from_plan,
)
from parakeet.backends.kernel_ir import (
  BufferArg,
  ClcQueryCancel,
  ClcTryCancel,
  CpAsyncCommit,
  CpAsyncCopy,
  CpAsyncWait,
  GridStrideLoop,
  IRStmtBlock,
  IssueScope,
  KernelFn,
  LaunchContract,
  MbarrierArrive,
  MbarrierChannel,
  MbarrierWait,
  PackedNullUnpack,
  RingPipeline,
  ScalarArg,
  ScalarDecl,
  ScopeGuard,
  SharedStage,
  SyncThreads,
  TensorMapArg,
  TileContract,
  TmaLoad,
  TmaPrefetch,
  TmaReduce,
  TmaStore,
  TmemAlloc,
  TmemDealloc,
  TmemLoad,
  TmemSlice,
  TmemStore,
  WarpBallotStep,
  WarpReduce,
  WarpRole,
  WarpSpecialize,
)
from parakeet.backends.kernel_lower_megakernel import (
  lower_iterative_megakernel_ir,
  lower_task_tape_megakernel_ir,
)
from parakeet.backends.ptx import PtxUnsupported, emit_ptx_kernel, verify_ptx
from parakeet.ndtypes import BufType, Float16, Float32, Int64, UInt8
from parakeet.syntax import ir
from parakeet.syntax.ops import I
from parakeet.target import TargetProfile


def _mk_copy_parloop(n: ir.Var, src_b: ir.Var, dst_b: ir.Var, tag: str) -> ir.ParLoop:
  c_v = ir.Var(f"c_{tag}", I)
  s_v = ir.Var(f"s_{tag}", I)
  e_v = ir.Var(f"e_{tag}", I)
  i_v = ir.Var(f"i_{tag}", I)
  body = [
    ir.ForRange(
      i_v,
      s_v,
      e_v,
      ir.Const(1, I),
      [ir.Store(dst_b, i_v, ir.Prim("add", (ir.Load(src_b, i_v), ir.Const(1.0, Float32)), Float32))],
      ir.Scope(f"fl_{tag}"),
    )
  ]
  return ir.ParLoop(n, ir.Const(1, I), c_v, s_v, e_v, body, ir.Scope(f"pl_{tag}"))


@pytest.mark.parametrize("arch", ["sm_80", "sm_90a", "sm_100a"])
def test_stage3a_grid_stride_packed_null_and_warp_reduce(arch: str) -> None:
  cc = (8, 0) if arch == "sm_80" else ((9, 0) if arch == "sm_90a" else (10, 0))
  prof = TargetProfile.for_cuda_arch(cc, tensor_cores=True)
  n = ir.Var("n", I)
  bmp = ir.Var("bitmap", BufType(UInt8))
  src = ir.Var("src", BufType(Float32))
  dst = ir.Var("dst", BufType(Float32))
  iv = ir.Var("idx", I)
  acc = ir.Var("acc", Float32)
  peer = ir.Var("peer", Float32)
  acc64 = ir.Var("acc64", Int64)
  peer64 = ir.Var("peer64", Int64)

  params = (
    ScalarArg("n", I, var=n),
    BufferArg("bitmap", UInt8, var=bmp, written=False),
    BufferArg("src", Float32, var=src, written=False),
    BufferArg("dst", Float32, var=dst, written=True),
  )
  kfn = KernelFn(
    name="parakeet_stage3a_test",
    params=params,
    body=(
      ScalarDecl(acc, init_expr=ir.Const(0.0, Float32)),
      ScalarDecl(acc64, init_expr=ir.Const(0, Int64)),
      GridStrideLoop(
        kind="flat",
        iv=iv,
        total_expr=n,
        body=(
          PackedNullUnpack("bitmap", iv, "is_valid", 0),
          WarpBallotStep("1", "lane_off", "sh_wcnt", "step_tot", 4),
          IRStmtBlock((ir.Store(dst, iv, ir.Load(src, iv)),)),
        ),
      ),
      WarpReduce(
        acc_vars=(acc, acc64),
        peer_vars=(peer, peer64),
        combiner_exprs=(
          ir.Prim("add", (acc, peer), Float32),
          ir.Prim("add", (acc64, peer64), Int64),
        ),
      ),
    ),
    launch_contract=LaunchContract.from_params(params, threads_per_block=128),
    target=prof,
  )
  ptx = emit_ptx_from_kernel_fn(kfn, arch=arch)
  verify_ptx(ptx)
  assert f".target {arch}" in ptx
  assert "ld.global.nc.u8" in ptx
  assert "vote.sync.ballot.b32" in ptx
  assert "popc.b32" in ptx
  assert "shfl.sync.down.b32" in ptx


@pytest.mark.parametrize("arch", ["sm_80", "sm_90a", "sm_100a"])
def test_stage3b_cp_async_and_mma_sync_all_dtypes(arch: str) -> None:
  cc = (8, 0) if arch == "sm_80" else ((9, 0) if arch == "sm_90a" else (10, 0))
  prof = TargetProfile.for_cuda_arch(cc, tensor_cores=True)
  a = ir.Var("a_buf", BufType(Float32))
  b = ir.Var("b_buf", BufType(Float32))
  params = (
    BufferArg("a_buf", Float32, var=a, written=False),
    BufferArg("b_buf", Float32, var=b, written=False),
  )
  kfn = KernelFn(
    name="parakeet_stage3b_mma",
    params=params,
    shared_stages=(SharedStage("sh_a", byte_budget=4096, align_bytes=128, dynamic=False),),
    body=(
      RingPipeline(
        stages=2,
        sync="cp_async",
        bk=16,
        k_start="0",
        k_end="64",
        threads=128,
        load_body=(
          CpAsyncCopy("sh_a", "a_buf", 16),
          CpAsyncCopy("sh_a", "b_buf", 8),
          CpAsyncCommit(),
          CpAsyncWait(0),
        ),
        compute_body=(
          TileContract(atom_kind="mma_sync", mma_atom=MmaAtom("mma_sync", 16, 8, 16, "float16", "float16")),
          TileContract(atom_kind="mma_sync", mma_atom=MmaAtom("mma_sync", 16, 8, 16, "bfloat16", "bfloat16")),
          TileContract(
            atom_kind="mma_sync", mma_atom=MmaAtom("mma_sync", 16, 8, 8, "tf32", "tf32"), tf32_rounding="rtne"
          ),
        ),
      ),
    ),
    launch_contract=LaunchContract.from_params(params, threads_per_block=128, static_smem_bytes=4096),
    target=prof,
  )
  ptx = emit_ptx_from_kernel_fn(kfn, arch=arch)
  verify_ptx(ptx)
  assert "cp.async.cg.shared.global" in ptx
  assert "cp.async.ca.shared.global" in ptx
  assert "cp.async.commit_group;" in ptx
  assert "cp.async.wait_group 0;" in ptx
  assert "cvt.rna.tf32.f32" in ptx
  assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in ptx
  assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in ptx
  assert "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32" in ptx


def test_stage3c_hopper_tma_wgmma_warp_specialize() -> None:
  prof = TargetProfile.for_cuda_arch((9, 0), tensor_cores=True)
  params = (TensorMapArg("tmap_a", "a_buf", Float16), TensorMapArg("tmap_c", "c_buf", Float32))
  kfn = KernelFn(
    name="parakeet_stage3c_hopper",
    params=params,
    shared_stages=(SharedStage("sh_dyn", byte_budget=4096, align_bytes=1024, dynamic=True),),
    mbarrier_channels=(MbarrierChannel("mb_full", stages=1, expected_tx_bytes=4096, arrive_count=1),),
    body=(
      ScopeGuard(
        IssueScope.ELECTED_LEADER,
        body=(
          TmaPrefetch("tmap_a", ("0", "0")),
          MbarrierArrive("mb_full", tx_bytes=4096),
          TmaLoad("tmap_a", "sh_dyn", "0", ("0", "0"), "mb_full", 4096),
        ),
      ),
      SyncThreads(),
      MbarrierWait("mb_full", phase_expr="0u"),
      WarpSpecialize(
        roles=(
          WarpRole(
            "producer",
            (0, 4),
            40,
            body=(
              TmaStore("tmap_c", "sh_dyn", ("0", "0")),
              TmaReduce("tmap_c", "sh_dyn", ("0", "0"), reduce_op="add"),
              MbarrierArrive("mb_full"),
            ),
          ),
          WarpRole(
            "consumer",
            (4, 8),
            168,
            body=(
              TileContract(atom_kind="wgmma", mma_atom=MmaAtom("wgmma", 64, 64, 16, "float16", "float16", threads=128)),
              TileContract(atom_kind="wgmma", mma_atom=MmaAtom("wgmma", 64, 64, 8, "tf32", "tf32", threads=128)),
            ),
          ),
        )
      ),
    ),
    launch_contract=LaunchContract.from_params(params, threads_per_block=256, dynamic_smem_bytes=4096),
    target=prof,
    uses_dynamic_smem=True,
  )
  ptx = emit_ptx_from_kernel_fn(kfn, arch="sm_90a")
  verify_ptx(ptx)
  assert ".extern .shared .align 1024 .b8 parakeet_dyn_smem[];" in ptx
  assert "prefetch.tensormap" in ptx
  assert "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes" in ptx
  assert "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group" in ptx
  assert "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group" in ptx
  assert "setmaxnreg.dec.sync.aligned.u32 40;" in ptx
  assert "setmaxnreg.inc.sync.aligned.u32 168;" in ptx
  assert "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16" in ptx
  assert "wgmma.mma_async.sync.aligned.m64n64k8.f32.tf32.tf32" in ptx

  with pytest.raises(PtxUnsupported):
    emit_ptx_from_kernel_fn(kfn, arch="sm_80", verify=False)
  with pytest.raises(PtxUnsupported):
    emit_ptx_from_kernel_fn(kfn, arch="sm_100a", verify=False)


def test_stage3c_blackwell_tcgen05_tmem_clc() -> None:
  prof = TargetProfile.for_cuda_arch((10, 0), tensor_cores=True)
  params = (TensorMapArg("tmap_a", "a_buf", Float16),)
  tslice = TmemSlice("acc", 0, 128)
  kfn = KernelFn(
    name="parakeet_stage3c_blackwell",
    params=params,
    shared_stages=(SharedStage("sh_a", byte_budget=4096, align_bytes=128, dynamic=False),),
    mbarrier_channels=(
      MbarrierChannel("mb_tma", stages=1, expected_tx_bytes=4096, arrive_count=1),
      MbarrierChannel("mb_clc", stages=1, expected_tx_bytes=16, arrive_count=1),
    ),
    body=(
      ScopeGuard(
        IssueScope.ELECTED_LEADER,
        body=(
          MbarrierArrive("mb_tma", tx_bytes=4096),
          TmaLoad("tmap_a", "sh_a", "0", ("0", "0"), "mb_tma", 4096),
          ClcTryCancel("0", "mb_clc", multicast_all=False, clc_stages=2),
        ),
      ),
      ClcQueryCancel("0", "clc_ok", "clc_m", "clc_n"),
      TmemAlloc("acc", cols=128, acc_stages=2, cta_group=1),
      TileContract(
        atom_kind="tcgen05",
        mma_atom=MmaAtom("tcgen05", 128, 128, 16, "float16", "float16", threads=128, uses_tmem=True),
      ),
      TmemLoad("acc_regs", tslice),
      TmemStore(tslice, "acc_regs"),
      TmemDealloc("acc", cta_group=1),
    ),
    launch_contract=LaunchContract.from_params(params, threads_per_block=128, static_smem_bytes=4096, tmem_columns=256),
    target=prof,
  )
  ptx = emit_ptx_from_kernel_fn(kfn, arch="sm_100a")
  verify_ptx(ptx)
  assert "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32" in ptx
  assert "tcgen05.mma.cta_group::1.kind::f16" in ptx
  assert "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64" in ptx
  assert "tcgen05.ld.sync.aligned.16x256b.x8.b32" in ptx
  assert "tcgen05.st.sync.aligned.16x256b.x8.b32" in ptx
  assert "tcgen05.dealloc.cta_group::1.sync.aligned.b32" in ptx
  assert "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128" in ptx
  assert "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128" in ptx

  with pytest.raises(PtxUnsupported):
    emit_ptx_from_kernel_fn(kfn, arch="sm_90a", verify=False)


@pytest.mark.parametrize("arch", ["sm_80", "sm_90a", "sm_100a"])
def test_stage3c_megakernel_epoch_and_task_tape_ptx(arch: str) -> None:
  cc = (8, 0) if arch == "sm_80" else ((9, 0) if arch == "sm_90a" else (10, 0))
  prof = TargetProfile.for_cuda_arch(cc, tensor_cores=True)
  n = ir.Var("n", I)
  it = ir.Var("it", I)
  b0 = ir.Var("buf0", BufType(Float32))
  b1 = ir.Var("buf1", BufType(Float32))
  b2 = ir.Var("buf2", BufType(Float32))

  st0 = _mk_copy_parloop(n, b0, b1, "s0")
  st1 = _mk_copy_parloop(n, b1, b0, "s1")
  for_mk = ir.ForRange(it, ir.Const(0, I), ir.Const(8, I), ir.Const(1, I), [st0, st1], ir.Scope("mk_for"))
  mk_iter = lower_iterative_megakernel_ir(
    for_mk, [n, b0, b1], cuda_mod.CudaEmitter(), cuda_mod.PRELUDE, profile=prof, allow_megakernel=True
  )
  assert mk_iter is not None
  ptx_iter = emit_ptx_from_kernel_fn(mk_iter.kernel_fn, arch=arch)
  verify_ptx(ptx_iter)
  assert "fence.acq_rel.gpu;" in ptx_iter
  assert "atom.global.add.u32" in ptx_iter
  assert "ld.global.acquire.gpu.b32" in ptx_iter

  st2 = _mk_copy_parloop(n, b1, b2, "s2")
  mk_tape = lower_task_tape_megakernel_ir(
    [st0, st2],
    [n, b0, b1, b2],
    cuda_mod.CudaEmitter(),
    cuda_mod.PRELUDE,
    profile=prof,
    allow_megakernel=True,
    resident_scratch_bytes=1024,
  )
  assert mk_tape is not None
  ptx_tape = emit_ptx_from_kernel_fn(mk_tape.kernel_fn, arch=arch)
  verify_ptx(ptx_tape)
  assert "prefetch.global.L2" in ptx_tape
  assert "parakeet_sh_scratch_" in ptx_tape
  assert "atom.global.add.u32" in ptx_tape
  assert "ld.global.acquire.gpu.b32" in ptx_tape


def test_ptx_plan_dispatch_routes_verified_kernel_fn() -> None:
  prof = TargetProfile.for_cuda_arch((8, 0), tensor_cores=True)
  n = ir.Var("n", I)
  b0 = ir.Var("src", BufType(Float32))
  b1 = ir.Var("mid", BufType(Float32))
  b2 = ir.Var("dst", BufType(Float32))
  loop0 = _mk_copy_parloop(n, b0, b1, "plan0")
  loop1 = _mk_copy_parloop(n, b1, b2, "plan1")
  mk_tape = lower_task_tape_megakernel_ir(
    [loop0, loop1],
    [n, b0, b1, b2],
    cuda_mod.CudaEmitter(),
    cuda_mod.PRELUDE,
    profile=prof,
    allow_megakernel=True,
  )
  assert mk_tape is not None
  plan = KernelPlan(
    loop=loop0,
    source=mk_tape.source,
    scalars=[n],
    bufs=[b0, b1, b2],
    written={b1.uid, b2.uid},
    errors=[],
    extra={"tiled": {"dummy": True}, "kernel_fn": mk_tape.kernel_fn},
  )
  entry_ptx = try_emit_ptx_entry_from_plan(plan, entry_name="parakeet_mk_entry", arch="sm_80")
  assert entry_ptx is not None and ".visible .entry parakeet_mk_entry" in entry_ptx
  full_ptx = emit_ptx_kernel(plan, entry_name="parakeet_mk_entry", arch="sm_80")
  assert full_ptx is not None
  verify_ptx(full_ptx)
