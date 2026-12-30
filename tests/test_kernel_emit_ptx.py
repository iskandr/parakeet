"""Tests for Direct PTX emission directly from verified KernelIR (#763)."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import struct

import numpy as np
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
from parakeet.ndtypes import BufType, Float16, Float32, Int64, UInt8, UInt32
from parakeet.syntax import ir
from parakeet.syntax.ops import I
from parakeet.target import TargetProfile
from tests.test_ptx_backend import _parse_ptx_entry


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
def test_stage3b_contract_cp_async_and_mma_sync_all_dtypes(arch: str) -> None:
  """Contract-only Stage 3B fixture exercising cp.async and FP16/BF16/TF32 mma.sync emission."""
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
  assert "atom.acq_rel.gpu.global.add.u32" in ptx_iter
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
  assert "atom.acq_rel.gpu.global.add.u32" in ptx_tape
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


def _run_ptx_cta_collectives(
  ptx_source: str,
  raw_args: list,
  *,
  block: int = 32,
  grid: int = 1,
  max_steps: int = 200_000,
) -> tuple[bytearray, dict[str, int]]:
  """Execute a single-CTA (or multi-CTA) PTX kernel with full warp-collective semantics:
  ``shfl.sync.{down,idx,up}.b32``, ``vote.sync.ballot.b32``, ``popc.b32``, ``bar.sync``,
  ``cp.async`` staging/commit/wait_group, and 64-bit register pack/unpack."""
  params, reg_types, shared_sizes, labels, insts = _parse_ptx_entry(ptx_source)
  assert len(params) == len(raw_args), (len(params), len(raw_args))

  param_vals: dict[str, object] = {}
  buf_views: list[memoryview] = []
  for (pty, pname), val in zip(params, raw_args, strict=True):
    if isinstance(val, np.ndarray):
      buf_id = len(buf_views)
      buf_views.append(memoryview(val.view(np.uint8).ravel()))
      param_vals[pname] = (buf_id + 1) << 40
    elif pty == ".f32":
      param_vals[pname] = float(np.float32(val))
    else:
      param_vals[pname] = int(val)

  shared_bases: dict[str, int] = {}
  total_smem = 0
  for sym, sz in shared_sizes.items():
    assert sz >= 0, f"unexpected .extern .shared {sym}"
    shared_bases[sym] = total_smem
    total_smem = (total_smem + sz + 15) & ~15

  def _s64(v: int) -> int:
    v &= 0xFFFFFFFFFFFFFFFF
    return v - 0x10000000000000000 if v >= 0x8000000000000000 else v

  def _s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v >= 0x80000000 else v

  def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(np.float32(x))))[0]

  def _bits_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", int(u) & 0xFFFFFFFF))[0]

  def _parse_imm(tok: str):
    if tok.startswith("0f"):
      return _bits_f32(int(tok[2:], 16))
    if tok.startswith(("0x", "0X")):
      return int(tok, 16)
    return int(tok)

  def _g_read(addr: int, nb: int) -> bytes:
    bid = (addr >> 40) - 1
    off = addr & ((1 << 40) - 1)
    mv = buf_views[bid]
    assert 0 <= off and off + nb <= len(mv), f"OOB global read {off}+{nb} > {len(mv)}"
    return mv[off : off + nb].tobytes()

  def _g_write(addr: int, data: bytes) -> None:
    bid = (addr >> 40) - 1
    off = addr & ((1 << 40) - 1)
    mv = buf_views[bid]
    assert 0 <= off and off + len(data) <= len(mv), f"OOB global write {off}+{len(data)} > {len(mv)}"
    mv[off : off + len(data)] = data

  def _val(regs: dict[str, object], tok: str):
    return regs[tok] if tok.startswith("%") else _parse_imm(tok)

  def _as_u32(v) -> int:
    return _f32_bits(v) if isinstance(v, float) else (int(v) & 0xFFFFFFFF)

  def _mem(regs: dict[str, object], tok: str) -> int:
    inner = tok[1:-1].strip()
    if "+" in inner:
      b, o = inner.split("+", 1)
      return int(regs[b.strip()]) + int(o.strip())
    return int(regs[inner])

  ty_sz = {"u8": 1, "u16": 2, "s32": 4, "u32": 4, "f32": 4, "s64": 8, "u64": 8}
  ty_fmt = {"u8": "<B", "u16": "<H", "s32": "<i", "u32": "<I", "f32": "<f", "s64": "<q", "u64": "<Q"}

  last_smem = bytearray(total_smem)
  for cta in range(grid):
    smem = bytearray(total_smem)
    pcs = [0] * block
    done = [False] * block
    states: list[dict[str, object]] = [
      {"%ctaid.x": cta, "%nctaid.x": grid, "%ntid.x": block, "%tid.x": tid, "%laneid": tid & 31} for tid in range(block)
    ]
    pending_cp: list[list[tuple[int, bytes]]] = [[] for _ in range(block)]
    committed_cp: list[deque[list[tuple[int, bytes]]]] = [deque() for _ in range(block)]

    def _run_until_sync(tids: list[int], stop_on_warp_sync: bool) -> str:
      """Advance ``tids`` until every thread hits ``bar.sync``, ``ret``, or a warp-collective op."""
      hit_kinds: set[str] = set()
      for tid in tids:
        if done[tid]:
          hit_kinds.add("ret")
          continue
        regs = states[tid]
        pc = pcs[tid]
        steps = 0
        while True:
          steps += 1
          assert steps <= max_steps, f"PTX interpreter exceeded instruction budget ({max_steps}) at pc={pc}"
          pred, op, args = insts[pc]
          if op == "bar.sync":
            pcs[tid] = pc
            hit_kinds.add("bar")
            break
          if stop_on_warp_sync and op in (
            "shfl.sync.down.b32",
            "shfl.sync.idx.b32",
            "shfl.sync.up.b32",
            "vote.sync.ballot.b32",
          ):
            pcs[tid] = pc
            hit_kinds.add("warp")
            break
          pc += 1
          if pred is not None:
            pn, neg = pred
            c = bool(regs[pn])
            if neg:
              c = not c
            if not c:
              continue
          if op == "ret":
            done[tid] = True
            pcs[tid] = pc
            hit_kinds.add("ret")
            break
          if op == "bra":
            pc = labels[args[0]]
            continue
          if op.startswith("ld.param."):
            regs[args[0]] = param_vals[args[1][1:-1].strip()]
          elif op == "mov.b64" and args[0].startswith("{"):
            lo_r = args[0].lstrip("{").strip()
            hi_r = args[1].rstrip("}").strip()
            v64 = int(_val(regs, args[2])) & 0xFFFFFFFFFFFFFFFF
            regs[lo_r] = v64 & 0xFFFFFFFF
            regs[hi_r] = (v64 >> 32) & 0xFFFFFFFF
          elif op == "mov.b64" and len(args) == 3 and args[1].startswith("{"):
            lo_r = args[1].lstrip("{").strip()
            hi_r = args[2].rstrip("}").strip()
            v64 = ((int(regs[hi_r]) & 0xFFFFFFFF) << 32) | (int(regs[lo_r]) & 0xFFFFFFFF)
            regs[args[0]] = _s64(v64)
          elif op.startswith("mov."):
            dst, src = args[0], args[1]
            if src in shared_bases:
              regs[dst] = shared_bases[src]
            elif op == "mov.b32":
              sv = _val(regs, src)
              if reg_types.get(dst) == ".f32" and not isinstance(sv, float):
                regs[dst] = _bits_f32(sv)
              elif reg_types.get(dst) != ".f32" and isinstance(sv, float):
                regs[dst] = _f32_bits(sv)
              else:
                regs[dst] = sv
            else:
              regs[dst] = _val(regs, src)
          elif op.startswith("ld.global."):
            ty = op.split(".")[-1]
            regs[args[0]] = struct.unpack(ty_fmt[ty], _g_read(_mem(regs, args[1]), ty_sz[ty]))[0]
          elif op.startswith("st.global."):
            ty = op.split(".")[-1]
            v = _val(regs, args[1])
            v = (
              float(v)
              if ty == "f32"
              else (
                _s64(int(v))
                if ty == "s64"
                else (_s32(int(v)) if ty == "s32" else int(v) & ((1 << (8 * ty_sz[ty])) - 1))
              )
            )
            _g_write(_mem(regs, args[0]), struct.pack(ty_fmt[ty], v))
          elif op.startswith("ld.shared."):
            ty = op.split(".")[-1]
            addr = _mem(regs, args[1])
            regs[args[0]] = struct.unpack(ty_fmt[ty], bytes(smem[addr : addr + ty_sz[ty]]))[0]
          elif op.startswith("st.shared."):
            ty = op.split(".")[-1]
            addr = _mem(regs, args[0])
            v = _val(regs, args[1])
            v = float(v) if ty == "f32" else (int(v) & ((1 << (8 * ty_sz[ty])) - 1))
            smem[addr : addr + ty_sz[ty]] = struct.pack(ty_fmt[ty], v)
          elif op in ("cp.async.cg.shared.global", "cp.async.ca.shared.global"):
            sh_a = _mem(regs, args[0])
            g_a = _mem(regs, args[1])
            nb = int(_val(regs, args[2]))
            pending_cp[tid].append((sh_a, _g_read(g_a, nb)))
          elif op == "cp.async.commit_group":
            committed_cp[tid].append(pending_cp[tid])
            pending_cp[tid] = []
          elif op == "cp.async.wait_group":
            keep = int(_val(regs, args[0]))
            while len(committed_cp[tid]) > keep:
              for sh_a, raw_b in committed_cp[tid].popleft():
                smem[sh_a : sh_a + len(raw_b)] = raw_b
          elif op == "cvta.to.shared.u64":
            regs[args[0]] = int(_val(regs, args[1])) & 0xFFFFFFFFFFFFFFFF
          elif op == "cvt.u32.u64":
            regs[args[0]] = int(_val(regs, args[1])) & 0xFFFFFFFF
          elif op in ("cvt.u64.u32", "cvt.s64.u32"):
            regs[args[0]] = int(_val(regs, args[1])) & 0xFFFFFFFF
          elif op == "cvt.s64.s32":
            regs[args[0]] = _s32(int(_val(regs, args[1])))
          elif op == "mul.wide.u32":
            regs[args[0]] = (int(_val(regs, args[1])) & 0xFFFFFFFF) * (int(_val(regs, args[2])) & 0xFFFFFFFF)
          elif op == "mul.lo.u32":
            regs[args[0]] = (int(_val(regs, args[1])) * int(_val(regs, args[2]))) & 0xFFFFFFFF
          elif op == "mul.lo.s64":
            regs[args[0]] = _s64(int(_val(regs, args[1])) * int(_val(regs, args[2])))
          elif op == "mul.f32":
            regs[args[0]] = float(np.float32(np.float32(_val(regs, args[1])) * np.float32(_val(regs, args[2]))))
          elif op == "fma.rn.f32":
            regs[args[0]] = float(
              np.float32(
                np.float64(_val(regs, args[1])) * np.float64(_val(regs, args[2])) + np.float64(_val(regs, args[3]))
              )
            )
          elif op.startswith("add."):
            ty = op.split(".")[1]
            a, b = _val(regs, args[1]), _val(regs, args[2])
            if ty == "f32":
              regs[args[0]] = float(np.float32(np.float32(a) + np.float32(b)))
            elif ty == "u32":
              regs[args[0]] = (int(a) + int(b)) & 0xFFFFFFFF
            elif ty == "s64":
              regs[args[0]] = _s64(int(a) + int(b))
            elif ty == "u64":
              regs[args[0]] = (int(a) + int(b)) & 0xFFFFFFFFFFFFFFFF
            else:
              raise AssertionError(op)
          elif op.startswith("sub."):
            ty = op.split(".")[1]
            a, b = _val(regs, args[1]), _val(regs, args[2])
            if ty == "u32":
              regs[args[0]] = (int(a) - int(b)) & 0xFFFFFFFF
            elif ty == "s64":
              regs[args[0]] = _s64(int(a) - int(b))
            else:
              raise AssertionError(op)
          elif op == "div.s64":
            a, b = _s64(int(_val(regs, args[1]))), _s64(int(_val(regs, args[2])))
            q = abs(a) // abs(b)
            regs[args[0]] = _s64(-q if (a < 0) ^ (b < 0) else q)
          elif op == "div.u64":
            a = int(_val(regs, args[1])) & 0xFFFFFFFFFFFFFFFF
            b = int(_val(regs, args[2])) & 0xFFFFFFFFFFFFFFFF
            regs[args[0]] = (a // b) & 0xFFFFFFFFFFFFFFFF
          elif op == "div.s32":
            a, b = _s32(int(_val(regs, args[1]))), _s32(int(_val(regs, args[2])))
            q = abs(a) // abs(b)
            regs[args[0]] = _s32(-q if (a < 0) ^ (b < 0) else q) & 0xFFFFFFFF
          elif op == "div.u32":
            a = int(_val(regs, args[1])) & 0xFFFFFFFF
            b = int(_val(regs, args[2])) & 0xFFFFFFFF
            regs[args[0]] = (a // b) & 0xFFFFFFFF
          elif op == "rem.s64":
            a, b = _s64(int(_val(regs, args[1]))), _s64(int(_val(regs, args[2])))
            q = abs(a) // abs(b)
            q = -q if (a < 0) ^ (b < 0) else q
            regs[args[0]] = _s64(a - q * b)
          elif op == "rem.u64":
            a = int(_val(regs, args[1])) & 0xFFFFFFFFFFFFFFFF
            b = int(_val(regs, args[2])) & 0xFFFFFFFFFFFFFFFF
            regs[args[0]] = (a % b) & 0xFFFFFFFFFFFFFFFF
          elif op == "rem.s32":
            a, b = _s32(int(_val(regs, args[1]))), _s32(int(_val(regs, args[2])))
            q = abs(a) // abs(b)
            q = -q if (a < 0) ^ (b < 0) else q
            regs[args[0]] = _s32(a - q * b) & 0xFFFFFFFF
          elif op == "rem.u32":
            a = int(_val(regs, args[1])) & 0xFFFFFFFF
            b = int(_val(regs, args[2])) & 0xFFFFFFFF
            regs[args[0]] = (a % b) & 0xFFFFFFFF
          elif op == "min.s64":
            regs[args[0]] = min(_s64(int(_val(regs, args[1]))), _s64(int(_val(regs, args[2]))))
          elif op == "shl.b32":
            regs[args[0]] = (int(_val(regs, args[1])) << (int(_val(regs, args[2])) & 31)) & 0xFFFFFFFF
          elif op == "shl.b64":
            regs[args[0]] = (int(_val(regs, args[1])) << (int(_val(regs, args[2])) & 63)) & 0xFFFFFFFFFFFFFFFF
          elif op == "shr.u32":
            regs[args[0]] = (int(_val(regs, args[1])) & 0xFFFFFFFF) >> (int(_val(regs, args[2])) & 31)
          elif op == "shr.s32":
            regs[args[0]] = (_s32(int(_val(regs, args[1]))) >> (int(_val(regs, args[2])) & 31)) & 0xFFFFFFFF
          elif op == "shr.u64":
            regs[args[0]] = (int(_val(regs, args[1])) & 0xFFFFFFFFFFFFFFFF) >> (int(_val(regs, args[2])) & 63)
          elif op == "shr.s64":
            regs[args[0]] = _s64(_s64(int(_val(regs, args[1]))) >> (int(_val(regs, args[2])) & 63))
          elif op == "and.b32":
            regs[args[0]] = (int(_val(regs, args[1])) & int(_val(regs, args[2]))) & 0xFFFFFFFF
          elif op == "or.b32":
            regs[args[0]] = (int(_val(regs, args[1])) | int(_val(regs, args[2]))) & 0xFFFFFFFF
          elif op == "xor.b32":
            regs[args[0]] = (int(_val(regs, args[1])) ^ int(_val(regs, args[2]))) & 0xFFFFFFFF
          elif op == "and.b64":
            regs[args[0]] = (int(_val(regs, args[1])) & int(_val(regs, args[2]))) & 0xFFFFFFFFFFFFFFFF
          elif op == "or.b64":
            regs[args[0]] = (int(_val(regs, args[1])) | int(_val(regs, args[2]))) & 0xFFFFFFFFFFFFFFFF
          elif op == "xor.b64":
            regs[args[0]] = (int(_val(regs, args[1])) ^ int(_val(regs, args[2]))) & 0xFFFFFFFFFFFFFFFF
          elif op == "popc.b32":
            regs[args[0]] = (int(_val(regs, args[1])) & 0xFFFFFFFF).bit_count()
          elif op == "selp.u32":
            regs[args[0]] = (
              int(_val(regs, args[1])) & 0xFFFFFFFF if bool(regs[args[3]]) else int(_val(regs, args[2])) & 0xFFFFFFFF
            )
          elif op == "not.pred":
            regs[args[0]] = not bool(regs[args[1]])
          elif op == "and.pred":
            regs[args[0]] = bool(regs[args[1]]) and bool(regs[args[2]])
          elif op == "or.pred":
            regs[args[0]] = bool(regs[args[1]]) or bool(regs[args[2]])
          elif op.startswith("setp."):
            _, cmp_op, ty = op.split(".")
            a, b = _val(regs, args[1]), _val(regs, args[2])
            ia = (
              _s64(int(a))
              if ty == "s64"
              else (
                _s32(int(a)) if ty == "s32" else (int(a) & 0xFFFFFFFF if ty == "u32" else int(a) & 0xFFFFFFFFFFFFFFFF)
              )
            )
            ib = (
              _s64(int(b))
              if ty == "s64"
              else (
                _s32(int(b)) if ty == "s32" else (int(b) & 0xFFFFFFFF if ty == "u32" else int(b) & 0xFFFFFFFFFFFFFFFF)
              )
            )
            regs[args[0]] = {
              "eq": ia == ib,
              "ne": ia != ib,
              "lt": ia < ib,
              "le": ia <= ib,
              "gt": ia > ib,
              "ge": ia >= ib,
            }[cmp_op]
          else:
            raise AssertionError(f"unsupported PTX instruction in collective sim: {op} {args}")
      assert len(hit_kinds) == 1, f"divergent sync across warp/CTA: {hit_kinds}"
      return next(iter(hit_kinds))

    num_warps = (block + 31) // 32
    while not all(done):
      warp_stops: set[str] = set()
      for w in range(num_warps):
        w_tids = list(range(w * 32, min(block, (w + 1) * 32)))
        while True:
          kind = _run_until_sync(w_tids, stop_on_warp_sync=True)
          if kind != "warp":
            warp_stops.add(kind)
            break
          # All 32 lanes of warp w are paused at the exact same warp-collective instruction.
          pc0 = pcs[w_tids[0]]
          assert all(pcs[t] == pc0 for t in w_tids), f"divergent warp collective PC in warp {w}"
          _, op, args = insts[pc0]
          if op == "vote.sync.ballot.b32":
            mask = 0
            for lane, t in enumerate(w_tids):
              if bool(states[t][args[1]]):
                mask |= 1 << lane
            for t in w_tids:
              states[t][args[0]] = mask
              pcs[t] = pc0 + 1
          elif op == "shfl.sync.down.b32":
            delta = int(_parse_imm(args[2]))
            clamp = int(_parse_imm(args[3]))
            vals = [_as_u32(states[t][args[1]]) for t in w_tids]
            for lane, t in enumerate(w_tids):
              src_lane = lane + delta if lane + delta <= clamp else lane
              states[t][args[0]] = vals[src_lane]
              pcs[t] = pc0 + 1
          elif op == "shfl.sync.idx.b32":
            src_lane = int(_parse_imm(args[2]))
            vals = [_as_u32(states[t][args[1]]) for t in w_tids]
            for t in w_tids:
              states[t][args[0]] = vals[src_lane]
              pcs[t] = pc0 + 1
          elif op == "shfl.sync.up.b32":
            delta = int(_parse_imm(args[2]))
            vals = [_as_u32(states[t][args[1]]) for t in w_tids]
            for lane, t in enumerate(w_tids):
              src_lane = lane - delta if lane >= delta else lane
              states[t][args[0]] = vals[src_lane]
              pcs[t] = pc0 + 1
          else:
            raise AssertionError(op)
      if warp_stops == {"ret"}:
        break
      assert warp_stops == {"bar"}, f"CTA deadlock: warps stopped at {warp_stops}"
      for tid in range(block):
        pcs[tid] += 1
    last_smem = smem
  return last_smem, shared_bases


def test_direct_ptx_warp_reduce_broadcast_lane0_semantics() -> None:
  """#793: WarpReduce must honor broadcast_lane0=True (shfl.sync.idx.b32) vs False across all 32 lanes."""
  prof = TargetProfile.for_cuda_arch((8, 0), tensor_cores=True)
  n = ir.Var("n", I)
  src_f = ir.Var("src_f", BufType(Float32))
  src_i = ir.Var("src_i", BufType(Int64))
  dst_f = ir.Var("dst_f", BufType(Float32))
  dst_i = ir.Var("dst_i", BufType(Int64))
  iv = ir.Var("idx", I)
  acc_f = ir.Var("acc_f", Float32)
  peer_f = ir.Var("peer_f", Float32)
  acc_i = ir.Var("acc_i", Int64)
  peer_i = ir.Var("peer_i", Int64)

  params = (
    ScalarArg("n", I, var=n),
    BufferArg("src_f", Float32, var=src_f, written=False),
    BufferArg("src_i", Int64, var=src_i, written=False),
    BufferArg("dst_f", Float32, var=dst_f, written=True),
    BufferArg("dst_i", Int64, var=dst_i, written=True),
  )

  def _make_fn(broadcast_lane0: bool) -> KernelFn:
    return KernelFn(
      name=f"parakeet_wr_bcast_{int(broadcast_lane0)}",
      params=params,
      body=(
        ScalarDecl(acc_f, init_expr=ir.Const(0.0, Float32)),
        ScalarDecl(acc_i, init_expr=ir.Const(0, Int64)),
        GridStrideLoop(
          kind="flat",
          iv=iv,
          total_expr=n,
          body=(
            IRStmtBlock(
              (
                ir.Assign(acc_f, ir.Load(src_f, iv)),
                ir.Assign(acc_i, ir.Load(src_i, iv)),
              )
            ),
            WarpReduce(
              acc_vars=(acc_f, acc_i),
              peer_vars=(peer_f, peer_i),
              combiner_exprs=(
                ir.Prim("add", (acc_f, peer_f), Float32),
                ir.Prim("add", (acc_i, peer_i), Int64),
              ),
              broadcast_lane0=broadcast_lane0,
              subgroup_size=32,
            ),
            IRStmtBlock(
              (
                ir.Store(dst_f, iv, acc_f),
                ir.Store(dst_i, iv, acc_i),
              )
            ),
          ),
        ),
      ),
      launch_contract=LaunchContract.from_params(params, threads_per_block=32),
      target=prof,
    )

  ptx_bcast = emit_ptx_from_kernel_fn(_make_fn(True), arch="sm_80")
  ptx_nobcast = emit_ptx_from_kernel_fn(_make_fn(False), arch="sm_80")
  verify_ptx(ptx_bcast)
  verify_ptx(ptx_nobcast)
  assert ptx_bcast != ptx_nobcast
  assert "shfl.sync.idx.b32" in ptx_bcast
  assert "shfl.sync.idx.b32" not in ptx_nobcast

  xf = np.arange(1, 33, dtype=np.float32)
  xi = np.arange(1, 33, dtype=np.int64) * 1_000_000_007
  out_f_t, out_i_t = np.zeros(32, dtype=np.float32), np.zeros(32, dtype=np.int64)
  _run_ptx_cta_collectives(ptx_bcast, [32, xf, xi, out_f_t, out_i_t], block=32)
  # With broadcast_lane0=True, EVERY lane (0..31) receives the exact full warp sum.
  np.testing.assert_allclose(out_f_t, np.full(32, float(xf.sum()), dtype=np.float32), rtol=1e-6)
  np.testing.assert_array_equal(out_i_t, np.full(32, int(xi.sum()), dtype=np.int64))

  out_f_f, out_i_f = np.zeros(32, dtype=np.float32), np.zeros(32, dtype=np.int64)
  _run_ptx_cta_collectives(ptx_nobcast, [32, xf, xi, out_f_f, out_i_f], block=32)
  # With broadcast_lane0=False, lane 0 has the full sum, while lane 31 clamps to itself across 5 shfl.down steps (32 * x[31] != sum).
  assert out_f_f[0] == float(xf.sum()) and out_i_f[0] == int(xi.sum())
  assert out_f_f[31] == float(xf[31]) * 32.0 and out_f_f[31] != float(xf.sum())
  assert out_i_f[31] == int(xi[31]) * 32 and out_i_f[31] != int(xi.sum())


def test_direct_ptx_warp_ballot_step_multiwarp_compaction_with_empty_warp() -> None:
  """#793: WarpBallotStep must emit block barriers, cross-warp exclusive scan, and step total across warps (including empty warps)."""
  prof = TargetProfile.for_cuda_arch((8, 0), tensor_cores=True)
  n = ir.Var("n", I)
  bmp = ir.Var("bitmap", BufType(UInt8))
  dst_loff = ir.Var("dst_loff", BufType(UInt32))
  iv = ir.Var("idx", I)
  loff_v = ir.Var("loff_out", UInt32)
  params = (
    ScalarArg("n", I, var=n),
    BufferArg("bitmap", UInt8, var=bmp, written=False),
    BufferArg("dst_loff", UInt32, var=dst_loff, written=True),
  )
  kfn = KernelFn(
    name="parakeet_wb_multiwarp",
    params=params,
    body=(
      GridStrideLoop(
        kind="flat",
        iv=iv,
        total_expr=n,
        body=(
          PackedNullUnpack("bitmap", iv, "is_valid", 0),
          WarpBallotStep("is_valid", "lane_off", "sh_wcnt", "step_tot", 4),
          ScalarDecl(loff_v, scalar_type=UInt32, raw_c_init="lane_off"),
          IRStmtBlock((ir.Store(dst_loff, iv, loff_v),)),
        ),
      ),
    ),
    launch_contract=LaunchContract.from_params(params, threads_per_block=128),
    target=prof,
  )
  ptx = emit_ptx_from_kernel_fn(kfn, arch="sm_80")
  verify_ptx(ptx)
  assert ptx.count("bar.sync 0;") >= 2
  assert "shfl.sync.up.b32" in ptx
  assert "parakeet_sh_step_tot" in ptx

  # 4 warps x 32 lanes = 128 threads; warp 1 is completely empty (all False)!
  rng = np.random.default_rng(793)
  keep = rng.integers(0, 2, size=128, dtype=np.uint8)
  keep[32:64] = 0  # empty warp 1
  keep[0] = 1
  keep[65] = 1
  keep[127] = 1
  bitmap = np.packbits(keep, bitorder="little")
  out_loff = np.zeros(128, dtype=np.uint32)

  smem, shared_bases = _run_ptx_cta_collectives(ptx, [128, bitmap, out_loff], block=128)
  wcnt_base = shared_bases["parakeet_sh_sh_wcnt"]
  stot_base = shared_bases["parakeet_sh_step_tot"]
  warp_offsets = list(struct.unpack("<4I", bytes(smem[wcnt_base : wcnt_base + 16])))
  step_tot = struct.unpack("<I", bytes(smem[stot_base : stot_base + 4]))[0]

  c0, c1, c2, c3 = (int(keep[w * 32 : (w + 1) * 32].sum()) for w in range(4))
  assert c1 == 0
  assert warp_offsets == [0, c0, c0 + c1, c0 + c1 + c2]
  assert step_tot == c0 + c1 + c2 + c3

  # Every kept thread across all 4 warps gets a unique, contiguous compaction index in [0, step_tot).
  compacted_positions = [warp_offsets[tid // 32] + int(out_loff[tid]) for tid in range(128) if keep[tid]]
  assert compacted_positions == list(range(step_tot))

  # Out-of-range num_warps must decline direct PTX emission cleanly.
  bad_wb = replace(
    kfn,
    body=(
      GridStrideLoop(
        kind="flat",
        iv=iv,
        total_expr=n,
        body=(WarpBallotStep("1", "lane_off", "sh_wcnt", "step_tot", 64),),
      ),
    ),
  )
  with pytest.raises(PtxUnsupported):
    emit_ptx_from_kernel_fn(bad_wb, arch="sm_80")


def test_direct_ptx_ring_pipeline_bounds_predicates_and_tail_drain() -> None:
  """#794: Direct PTX RingPipeline/CpAsyncCopy must honor k_start/k_end/bk, stage progression, tail draining, and pred_expr."""
  prof = TargetProfile.for_cuda_arch((8, 0), tensor_cores=True)
  a = ir.Var("a_buf", BufType(Float32))
  b = ir.Var("b_buf", BufType(Float32))
  params_c = (
    BufferArg("a_buf", Float32, var=a, written=False),
    BufferArg("b_buf", Float32, var=b, written=False),
  )
  ring = RingPipeline(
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
    compute_body=(TileContract(atom_kind="mma_sync", mma_atom=MmaAtom("mma_sync", 16, 8, 16, "float16", "float16")),),
  )
  kfn_c = KernelFn(
    name="parakeet_ring_contract",
    params=params_c,
    shared_stages=(SharedStage("sh_a", byte_budget=4096, align_bytes=128, dynamic=False),),
    body=(ring,),
    launch_contract=LaunchContract.from_params(params_c, threads_per_block=128, static_smem_bytes=4096),
    target=prof,
  )

  def _emit(r: RingPipeline) -> str:
    return emit_ptx_from_kernel_fn(replace(kfn_c, body=(r,)), arch="sm_80")

  ptx_4tiles = _emit(ring)
  ptx_0tiles = _emit(replace(ring, k_end="0"))
  assert ptx_4tiles != ptx_0tiles
  assert "cp.async." not in ptx_0tiles
  assert "mma.sync." not in ptx_0tiles

  copy0, *rest = ring.load_body
  ptx_never = _emit(replace(ring, load_body=(replace(copy0, pred_expr="0"), *rest)))
  assert ptx_4tiles != ptx_never
  assert "cp.async.cg.shared.global" in ptx_4tiles
  assert "cp.async.cg.shared.global" not in ptx_never
  assert "cp.async.ca.shared.global" in ptx_never

  with pytest.raises(PtxUnsupported):
    _emit(replace(ring, k_end="unknown_k"))
  with pytest.raises(PtxUnsupported):
    _emit(replace(ring, load_body=(replace(copy0, pred_expr="unknown_p"), *rest)))

  # Executable multi-stage cp.async RingPipeline (stages=2, no explicit CpAsyncWait in load_body):
  # tests prologue priming, wait_group(1) steady-state, wait_group(0) tail drain, zero-trip, short-K, and dynamic pred_expr.
  k_end_v = ir.Var("k_end", I)
  do_cp_v = ir.Var("do_cp", UInt32)
  src_v = ir.Var("src", BufType(Float32))
  cnt_v = ir.Var("cnt", BufType(Int64))
  acc_v = ir.Var("acc", Int64)
  params_e = (
    ScalarArg("k_end", I, var=k_end_v),
    ScalarArg("do_cp", UInt32, var=do_cp_v),
    BufferArg("src", Float32, var=src_v, written=False),
    BufferArg("cnt", Int64, var=cnt_v, written=True),
  )
  kfn_e = KernelFn(
    name="parakeet_ring_exec",
    params=params_e,
    shared_stages=(SharedStage("sh_stage", byte_budget=256, align_bytes=16, dynamic=False),),
    body=(
      ScalarDecl(acc_v, init_expr=ir.Const(0, Int64)),
      RingPipeline(
        stages=2,
        sync="cp_async",
        bk=16,
        k_start="0",
        k_end=k_end_v,
        threads=32,
        load_body=(
          CpAsyncCopy("sh_stage", "src", 16),
          CpAsyncCopy("sh_stage", "src", 16, pred_expr="do_cp"),
          CpAsyncCommit(),
        ),
        compute_body=(IRStmtBlock((ir.Assign(acc_v, ir.Prim("add", (acc_v, ir.Const(1, Int64)), Int64)),)),),
      ),
      ScopeGuard(
        IssueScope.LANE,
        body=(IRStmtBlock((ir.Store(cnt_v, ir.Const(0, I), acc_v),)),),
        lane_id=0,
      ),
    ),
    launch_contract=LaunchContract.from_params(params_e, threads_per_block=32, static_smem_bytes=256),
    target=prof,
  )
  ptx_exec = emit_ptx_from_kernel_fn(kfn_e, arch="sm_80")
  verify_ptx(ptx_exec)
  assert "cp.async.wait_group 1;" in ptx_exec
  assert "cp.async.wait_group 0;" in ptx_exec

  src_arr = np.array([1.25, 2.5, 3.75, 5.0], dtype=np.float32)
  for k_end_val, want_tiles in ((0, 0), (16, 1), (48, 3), (64, 4)):
    cnt_arr = np.full(1, -1, dtype=np.int64)
    smem, sb = _run_ptx_cta_collectives(ptx_exec, [k_end_val, 1, src_arr, cnt_arr], block=32)
    assert int(cnt_arr[0]) == want_tiles
    sh_vals = np.frombuffer(bytes(smem[sb["parakeet_sh_sh_stage"] : sb["parakeet_sh_sh_stage"] + 16]), dtype=np.float32)
    if want_tiles == 0:
      np.testing.assert_array_equal(sh_vals, np.zeros(4, dtype=np.float32))
    else:
      np.testing.assert_array_equal(sh_vals, src_arr)


def test_direct_ptx_scope_guard_predicates_and_tma_coordinates() -> None:
  """#810: Direct PTX must honor ScopeGuard.pred_expr and evaluate/reject TMA coordinate expressions faithfully."""
  prof = TargetProfile.for_cuda_arch((9, 0), tensor_cores=True)
  params = (TensorMapArg("tmap_a", "a_buf", Float16), TensorMapArg("tmap_c", "c_buf", Float32))
  guard = ScopeGuard(
    IssueScope.ELECTED_LEADER,
    body=(
      TmaPrefetch("tmap_a", ("0", "0")),
      MbarrierArrive("mb_full", tx_bytes=4096),
      TmaLoad("tmap_a", "sh_dyn", "0", ("0", "0"), "mb_full", 4096),
    ),
  )
  kfn = KernelFn(
    name="parakeet_tma_810",
    params=params,
    shared_stages=(SharedStage("sh_dyn", byte_budget=4096, align_bytes=1024, dynamic=True),),
    mbarrier_channels=(MbarrierChannel("mb_full", stages=1, expected_tx_bytes=4096, arrive_count=1),),
    body=(guard, SyncThreads(), MbarrierWait("mb_full", phase_expr="0u")),
    launch_contract=LaunchContract.from_params(params, threads_per_block=256, dynamic_smem_bytes=4096),
    target=prof,
    uses_dynamic_smem=True,
  )
  guard0, *rest = kfn.body
  *prefix, load = guard0.body

  def _emit_g(g: ScopeGuard) -> str:
    return emit_ptx_from_kernel_fn(replace(kfn, body=(g, *rest)), arch="sm_90a")

  def _at(expr: str) -> str:
    return _emit_g(replace(guard0, body=(*prefix, replace(load, coords=(expr, "0")))))

  ptx_default = _emit_g(guard0)
  ptx_pred0 = _emit_g(replace(guard0, pred_expr="0"))
  assert ptx_default != ptx_pred0
  assert "elect.sync" in ptx_default
  assert "elect.sync" not in ptx_pred0

  ptx_0 = _at("0")
  ptx_1p1 = _at("1 + 1")
  ptx_2 = _at("2")
  assert ptx_1p1 != ptx_0
  assert ptx_2 != ptx_0
  assert ptx_1p1 == ptx_2

  ptx_dyn = _at("blockIdx.x * 64 + 2")
  verify_ptx(ptx_dyn)
  assert "%ctaid.x" in ptx_dyn
  assert "mul.lo.u32" in ptx_dyn

  with pytest.raises(PtxUnsupported):
    _at("unknown")
  with pytest.raises(PtxUnsupported):
    _emit_g(replace(guard0, pred_expr="unknown"))

  # Executable ScopeGuard control-flow check for pred_expr="0", "1", and dynamic scalar flag.
  p80 = TargetProfile.for_cuda_arch((8, 0), tensor_cores=True)
  flag_v = ir.Var("flag", UInt32)
  out_v = ir.Var("out", BufType(Int64))
  eparams = (ScalarArg("flag", UInt32, var=flag_v), BufferArg("out", Int64, var=out_v, written=True))
  for pred_s, run_flag, expected in (("0", 1, 0), ("1", 0, 77), ("flag", 0, 0), ("flag", 1, 77)):
    kf_sg = KernelFn(
      name="parakeet_sg_exec",
      params=eparams,
      body=(
        ScopeGuard(
          IssueScope.LANE,
          body=(IRStmtBlock((ir.Store(out_v, ir.Const(0, I), ir.Const(77, Int64)),)),),
          pred_expr=pred_s,
        ),
      ),
      launch_contract=LaunchContract.from_params(eparams, threads_per_block=32),
      target=p80,
    )
    ptx_sg = emit_ptx_from_kernel_fn(kf_sg, arch="sm_80")
    verify_ptx(ptx_sg)
    out_arr = np.zeros(1, dtype=np.int64)
    _run_ptx_cta_collectives(ptx_sg, [run_flag, out_arr], block=32)
    assert int(out_arr[0]) == expected
