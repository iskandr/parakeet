"""Verified ``KernelIR`` persistent megakernel lowerer (#761 Step 1E, #752 Phases 2–3).

Lowers eligible device-resident iterative loops (Phase 2: ``ForRange`` of ``ParLoop``
stages coordinated by dual-bank ``EpochBarrier``) and acyclic producer-consumer chains
of small launch-bound GPU kernels (Phase 3: ``MegakernelTaskTape`` coordinated by
``PageCounterBarrier``, ``ResidentScratch``, and ``L2PinHint``) directly into
statically verified :class:`~parakeet.backends.kernel_ir.KernelFn` trees emitted via
:func:`~parakeet.backends.kernel_emit_cuda.emit_cuda_kernel`.

Design invariants
-----------------
* **Operator-agnostic**: never checks operator allowlists; uses buffer read/write
  sets and :func:`~parakeet.backends.gpu_megakernel.partition_megakernel_dag`
  parameterized purely by :class:`~parakeet.target.TargetProfile`.
* **Deadlock-free by static verification**: every emitted megakernel passes
  :func:`~parakeet.backends.kernel_verify.verify_kernel_ir`, certifying persistent
  residency bounds, uniform dual-bank ``EpochBarrier`` placement, acyclic
  ``PageCounterBarrier`` task-tape dependencies, and mandatory runtime separate-launch
  fallback (``has_runtime_separate_fallback=True``).
"""

from __future__ import annotations

import ctypes
import hashlib
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..ndtypes import BufType, Int64, UInt8, UInt32
from ..syntax import ir
from ..target import TargetProfile
from .cfamily import CFamilyEmitter
from .gpu_megakernel import (
  MAX_MEGAKERNEL_NODES,
  MegakernelEdge,
  MegakernelNode,
  MegakernelRegion,
  cuda_megakernel_mode,
  partition_megakernel_dag,
)
from .kernel_emit_cuda import emit_cuda_kernel
from .kernel_ir import (
  AssignStmt,
  BufferArg,
  EpochBarrier,
  EpochBarrierArg,
  ErrorFlagArg,
  ForLoop,
  IRStmtBlock,
  KernelFn,
  KernelParam,
  KernelStmt,
  L2PinHint,
  LaunchContract,
  LocalDeclsForIR,
  MegakernelStage,
  MegakernelTask,
  MegakernelTaskTape,
  PageCounterArg,
  PageCounterBarrier,
  ResidentScratch,
  ReturnGuard,
  ScalarArg,
  ScalarDecl,
)
from .kernel_verify import verify_kernel_ir


@dataclass(frozen=True)
class MegakernelIRPlan:
  """Verified persistent megakernel lowered from ``ir.ForRange`` (Phase 2) or ``ParLoop`` DAG (Phase 3)."""

  kind: str  # "iterative_epoch" | "task_tape"
  kernel_fn: KernelFn
  source: str
  region: MegakernelRegion
  scalars: tuple[ir.Var, ...]
  bufs: tuple[ir.Var, ...]
  written: frozenset[int]
  resident_ctas: int
  threads_per_block: int
  smem_bytes: int
  barrier_words: int  # 4 for dual-bank epoch barrier (arrive[2] + gen[2]); num_pages for task_tape
  num_stages: int
  has_runtime_separate_fallback: bool = True


def _parloop_rw_bufs(loop: ir.ParLoop) -> tuple[frozenset[int], frozenset[int], bool, bool]:
  """Return ``(read_uids, write_uids, has_impure_rtcall, has_alloc)`` for a ``ParLoop``."""
  reads: set[int] = set()
  writes: set[int] = set()
  impure = False
  has_alloc = False
  for st in ir.walk_stmts(loop.body):
    if isinstance(st, ir.Store):
      writes.add(st.buf.uid)
    elif isinstance(st, ir.Alloc) and not st.stack:
      has_alloc = True
    elif isinstance(st, ir.CallSub):
      impure = True
    for e in ir.stmt_exprs(st):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and isinstance(x.buf, ir.Var):
          reads.add(x.buf.uid)
        elif isinstance(x, ir.RtCall):
          if not x.pure:
            impure = True
          for a in x.args:
            if isinstance(a, ir.Var) and isinstance(a.type, BufType):
              reads.add(a.uid)
              if not x.pure:
                writes.add(a.uid)
  return frozenset(reads), frozenset(writes), impure, has_alloc


def _is_plain_grid_parloop(loop: ir.ParLoop) -> bool:
  """Return True when ``loop`` is a plain grid-parallel ``ParLoop`` eligible for persistent megakernel staging."""
  return (
    loop.shared_tile is None
    and loop.monoidal_tile is None
    and loop.column_reduce is None
    and loop.block_resident is None
    and loop.chained_scan is None
    and loop.block_reduce is None
    and loop.block_filter is None
    and loop.block_scatter is None
    and loop.warp_reduce is None
    and not loop.split_slice_rows
  )


def _stage_grid_stride_body(
  loop: ir.ParLoop,
  stage_idx: int,
  *,
  match_grid_stride_map,
  em: CFamilyEmitter,
) -> tuple[KernelStmt, ...]:
  """Lower one ``ParLoop`` stage into a persistent CTA-clamped grid-stride ``KernelStmt`` sequence."""
  gs = match_grid_stride_map(loop)
  tot_var = f"parakeet_st_tot_{stage_idx}"
  stmts: list[KernelStmt] = [
    AssignStmt(tot_var, f"(long long)({em.expr(loop.total)})", decl_type="long long", const=True)
  ]
  if gs is not None:
    gs_kind, gs_iv, gs_row, gs_w, gs_inner = gs
    skip_uids = {loop.chunk.uid, loop.start.uid, loop.stop.uid, gs_iv.uid}
    if gs_row is not None:
      skip_uids.add(gs_row.uid)
    inner_body: list[KernelStmt] = [LocalDeclsForIR(tuple(gs_inner), frozenset(skip_uids))]
    if gs_kind == "flat":
      inner_body.append(IRStmtBlock(tuple(gs_inner)))
      stmts.append(
        ForLoop(
          var=gs_iv,
          start="parakeet_tid0",
          stop=tot_var,
          step="parakeet_gstride",
          body=tuple(inner_body),
          declare_var=True,
        )
      )
    else:
      assert gs_row is not None and gs_w is not None
      w_c = em.expr(gs_w)
      flat_v = f"parakeet_flat_{stage_idx}"
      inner_body = [
        AssignStmt(gs_row.name, f"parakeet_cuda_floordiv({flat_v}, {w_c})", decl_type="long long", const=True),
        AssignStmt(gs_iv.name, f"{flat_v} - {gs_row.name} * ({w_c})", decl_type="long long", const=True),
        LocalDeclsForIR(tuple(gs_inner), frozenset(skip_uids)),
        IRStmtBlock(tuple(gs_inner)),
      ]
      stmts.append(
        ForLoop(
          var=flat_v,
          start="parakeet_tid0",
          stop=tot_var,
          step="parakeet_gstride",
          body=tuple(inner_body),
          declare_var=True,
        )
      )
    return tuple(stmts)

  # General chunk-per-thread ParLoop with csize=1 across persistent grid stride
  skip_uids = {loop.chunk.uid, loop.start.uid, loop.stop.uid}
  inner_body = [
    AssignStmt(loop.start.name, loop.chunk.name, decl_type="long long", const=True),
    AssignStmt(loop.stop.name, f"{loop.chunk.name} + 1LL", decl_type="long long", const=True),
    LocalDeclsForIR(tuple(loop.body), frozenset(skip_uids)),
    IRStmtBlock(tuple(loop.body)),
  ]
  stmts.append(
    ForLoop(
      var=loop.chunk,
      start="parakeet_tid0",
      stop=tot_var,
      step="parakeet_gstride",
      body=tuple(inner_body),
      declare_var=True,
    )
  )
  return tuple(stmts)


def _est_stage_ctas(loop: ir.ParLoop, threads: int) -> int:
  if isinstance(loop.total, ir.Const):
    tot = max(1, int(loop.total.value))
    return max(1, (tot + threads - 1) // threads)
  return 64


def lower_iterative_megakernel_ir(
  for_loop: ir.ForRange,
  free: Sequence[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  *,
  profile: TargetProfile | None,
  allow_megakernel: bool | None = None,
  threads_per_block: int = 256,
  kernel_name: str = "parakeet_kernel",
) -> MegakernelIRPlan | None:
  """Lower an eligible device-resident ``ir.ForRange`` of ``ParLoop`` stages into a
  statically verified Phase 2 persistent iterative megakernel using dual-bank ``EpochBarrier``."""
  if cuda_megakernel_mode(allow_megakernel) == "off":
    return None
  if not isinstance(for_loop.step, ir.Const) or int(for_loop.step.value) != 1:
    return None
  stages = [st for st in for_loop.body if not isinstance(st, (ir.Comment, ir.ReleaseScope))]
  if not stages or len(stages) > MAX_MEGAKERNEL_NODES:
    return None
  if not all(isinstance(st, ir.ParLoop) and _is_plain_grid_parloop(st) for st in stages):
    return None
  par_stages: list[ir.ParLoop] = stages  # type: ignore[assignment]

  trip = (
    max(1, int(for_loop.stop.value) - int(for_loop.start.value))
    if (isinstance(for_loop.start, ir.Const) and isinstance(for_loop.stop, ir.Const))
    else 8
  )
  if trip < 2 and len(par_stages) < 2:
    return None

  nodes: list[MegakernelNode] = []
  edges: list[MegakernelEdge] = []
  stage_writes: list[frozenset[int]] = []
  all_written: set[int] = set()
  for idx, lp in enumerate(par_stages):
    r_uids, w_uids, impure, has_alloc = _parloop_rw_bufs(lp)
    if impure or has_alloc:
      return None
    all_written.update(w_uids)
    stage_writes.append(w_uids)
    est_ctas = _est_stage_ctas(lp, threads_per_block)
    op_cnt = max(1, sum(1 for _ in ir.walk_stmts(lp.body)))
    nodes.append(
      MegakernelNode(
        node_id=idx,
        name=f"stage_{idx}",
        est_ctas=est_ctas,
        threads_per_block=threads_per_block,
        smem_bytes=0,
        regs_per_thread=40,
        est_duration_us=12.0,
        loop_trip_count=trip,
        op_count=op_cnt,
        reads=frozenset(str(u) for u in r_uids),
        writes=frozenset(str(u) for u in w_uids),
      )
    )
    if idx > 0:
      edges.append(MegakernelEdge(src=idx - 1, dst=idx, intermediate_bytes=64 * 1024, dependency_kind="epoch"))

  plan = partition_megakernel_dag(nodes, edges, profile, allow_megakernel=allow_megakernel)
  if len(plan.regions) != 1 or not plan.regions[0].is_megakernel or plan.regions[0].resident_ctas <= 0:
    return None
  region = plan.regions[0]
  resident_ctas = int(region.resident_ctas)

  from .cuda import match_grid_stride_map

  scalars = tuple(v for v in free if not isinstance(v.type, BufType))
  bufs = tuple(v for v in free if isinstance(v.type, BufType))
  written_set = frozenset(v.uid for v in bufs if v.uid in all_written)

  params: list[KernelParam] = [
    ScalarArg("parakeet_total", Int64, is_runtime_extent=True),
    ScalarArg("parakeet_csize", Int64, is_runtime_extent=True),
    *(ScalarArg(v.name, v.type, var=v) for v in scalars),
    ErrorFlagArg("parakeet_error", flag_name="parakeet_flag", info_name="parakeet_info"),
    *(BufferArg(v.name, v.type.elt, var=v, written=(v.uid in written_set)) for v in bufs),
    EpochBarrierArg(
      "parakeet_ep",
      arrive_ctr_name="parakeet_arrive_ctr",
      epoch_gen_name="parakeet_epoch_gen",
      dual_bank=True,
    ),
  ]
  params_t = tuple(params)

  mk_stages: list[KernelStmt] = []
  for idx, lp in enumerate(par_stages):
    st_body = _stage_grid_stride_body(lp, idx, match_grid_stride_map=match_grid_stride_map, em=em)
    mk_stages.append(
      MegakernelStage(
        stage_id=idx,
        name=f"iter_stage_{idx}",
        body=st_body,
        barrier_after=EpochBarrier(
          barrier_param="parakeet_ep",
          n_ctas_expr="parakeet_n_ctas",
          local_epoch_var="parakeet_local_epoch",
          scope="gpu",
        ),
      )
    )

  body: list[KernelStmt] = [
    AssignStmt(
      "parakeet_n_ctas",
      f"(gridDim.x <= {resident_ctas}u ? gridDim.x : {resident_ctas}u)",
      decl_type="unsigned int",
      const=True,
    ),
    ReturnGuard("blockIdx.x >= parakeet_n_ctas"),
    AssignStmt(
      "parakeet_tid0",
      "(long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x",
      decl_type="long long",
      const=True,
    ),
    AssignStmt(
      "parakeet_gstride",
      "(long long)parakeet_n_ctas * (long long)blockDim.x",
      decl_type="long long",
      const=True,
    ),
    ScalarDecl("parakeet_local_epoch", scalar_type=UInt32, raw_c_init="0u"),
    ForLoop(
      var=for_loop.var,
      start=for_loop.start,
      stop=for_loop.stop,
      step=for_loop.step,
      body=tuple(mk_stages),
      declare_var=True,
    ),
  ]

  lc = LaunchContract.from_params(
    params_t,
    threads_per_block=threads_per_block,
    persistent_grid_ctas=resident_ctas,
    has_runtime_separate_fallback=True,
    max_regs_per_thread=min(255, region.max_regs_per_thread),
    extra_meta={"megakernel_kind": "iterative_epoch", "resident_ctas": resident_ctas},
  )
  fn = KernelFn(
    name=kernel_name,
    params=params_t,
    body=tuple(body),
    launch_contract=lc,
    target=profile,
    zero_trip_guarded=True,
  )
  verify_kernel_ir(fn)
  src = emit_cuda_kernel(fn, em, prelude, verify=False)
  return MegakernelIRPlan(
    kind="iterative_epoch",
    kernel_fn=fn,
    source=src,
    region=region,
    scalars=scalars,
    bufs=bufs,
    written=written_set,
    resident_ctas=resident_ctas,
    threads_per_block=threads_per_block,
    smem_bytes=0,
    barrier_words=4,
    num_stages=len(par_stages),
  )


def lower_task_tape_megakernel_ir(
  stages: Sequence[ir.ParLoop],
  free: Sequence[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  *,
  profile: TargetProfile | None,
  allow_megakernel: bool | None = None,
  threads_per_block: int = 256,
  resident_scratch_bytes: int = 0,
  kernel_name: str = "parakeet_kernel",
) -> MegakernelIRPlan | None:
  """Lower an eligible acyclic DAG/chain of small ``ParLoop`` stages into a statically
  verified Phase 3 ``MegakernelTaskTape`` coordinated by ``PageCounterBarrier``,
  optional ``ResidentScratch``, and ``L2PinHint``."""
  if cuda_megakernel_mode(allow_megakernel) == "off":
    return None
  if len(stages) < 2 or len(stages) > MAX_MEGAKERNEL_NODES:
    return None
  if not all(_is_plain_grid_parloop(lp) for lp in stages):
    return None

  nodes: list[MegakernelNode] = []
  edges: list[MegakernelEdge] = []
  last_writer: dict[int, int] = {}
  all_written: set[int] = set()
  shared_buf_uids: set[int] = set()
  edge_pairs: list[tuple[int, int]] = []

  for idx, lp in enumerate(stages):
    r_uids, w_uids, impure, has_alloc = _parloop_rw_bufs(lp)
    if impure or has_alloc:
      return None
    all_written.update(w_uids)
    est_ctas = _est_stage_ctas(lp, threads_per_block)
    op_cnt = max(1, sum(1 for _ in ir.walk_stmts(lp.body)))
    nodes.append(
      MegakernelNode(
        node_id=idx,
        name=f"task_{idx}",
        est_ctas=est_ctas,
        threads_per_block=threads_per_block,
        smem_bytes=resident_scratch_bytes,
        regs_per_thread=40,
        est_duration_us=12.0,
        loop_trip_count=1,
        op_count=op_cnt,
        reads=frozenset(str(u) for u in r_uids),
        writes=frozenset(str(u) for u in w_uids),
      )
    )
    preds: set[int] = set()
    for uid in r_uids | w_uids:
      pw = last_writer.get(uid)
      if pw is not None and pw < idx:
        preds.add(pw)
        shared_buf_uids.add(uid)
    for pw in sorted(preds):
      edge_pairs.append((pw, idx))
      edges.append(MegakernelEdge(src=pw, dst=idx, intermediate_bytes=64 * 1024, dependency_kind="row_group"))
    for uid in w_uids:
      last_writer[uid] = idx

  if not edges:
    return None
  plan = partition_megakernel_dag(nodes, edges, profile, allow_megakernel=allow_megakernel)
  if len(plan.regions) != 1 or not plan.regions[0].is_megakernel or plan.regions[0].resident_ctas <= 0:
    return None
  region = plan.regions[0]
  resident_ctas = int(region.resident_ctas)

  from .cuda import match_grid_stride_map

  scalars = tuple(v for v in free if not isinstance(v.type, BufType))
  bufs = tuple(v for v in free if isinstance(v.type, BufType))
  written_set = frozenset(v.uid for v in bufs if v.uid in all_written)
  num_pages = max(1, len(edge_pairs))

  params: list[KernelParam] = [
    ScalarArg("parakeet_total", Int64, is_runtime_extent=True),
    ScalarArg("parakeet_csize", Int64, is_runtime_extent=True),
    *(ScalarArg(v.name, v.type, var=v) for v in scalars),
    ErrorFlagArg("parakeet_error", flag_name="parakeet_flag", info_name="parakeet_info"),
    *(BufferArg(v.name, v.type.elt, var=v, written=(v.uid in written_set)) for v in bufs),
    PageCounterArg("parakeet_pages", num_pages=num_pages, scope="gpu"),
  ]
  params_t = tuple(params)

  # Map each DAG edge (src -> dst) to a distinct monotonically signaled page counter
  waits_by_task: dict[int, list[PageCounterBarrier]] = {i: [] for i in range(len(stages))}
  signals_by_task: dict[int, list[PageCounterBarrier]] = {i: [] for i in range(len(stages))}
  for page_id, (src_t, dst_t) in enumerate(edge_pairs):
    signals_by_task[src_t].append(
      PageCounterBarrier(
        counter_param="parakeet_pages",
        page_id=page_id,
        expected_val="1u",
        op="signal",
        scope="gpu",
      )
    )
    waits_by_task[dst_t].append(
      PageCounterBarrier(
        counter_param="parakeet_pages",
        page_id=page_id,
        expected_val="parakeet_n_ctas",
        op="wait",
        scope="gpu",
      )
    )

  tasks: list[MegakernelTask] = []
  for idx, lp in enumerate(stages):
    st_body = _stage_grid_stride_body(lp, idx, match_grid_stride_map=match_grid_stride_map, em=em)
    tasks.append(
      MegakernelTask(
        task_id=f"task_{idx}",
        wait_deps=tuple(waits_by_task[idx]),
        signal_deps=tuple(signals_by_task[idx]),
        body=st_body,
      )
    )

  scratch = (
    (ResidentScratch(name="stage_tmp", elt_type=UInt8, count=resident_scratch_bytes, space="smem"),)
    if resident_scratch_bytes > 0
    else ()
  )
  l2_pins = tuple(
    L2PinHint(buf_name=v.name, bytes_hint=4096, persistence=1.0) for v in bufs if v.uid in shared_buf_uids
  )
  tape = MegakernelTaskTape(tasks=tuple(tasks), resident_ctas=resident_ctas, scratch=scratch, l2_pins=l2_pins)

  body: list[KernelStmt] = [
    AssignStmt(
      "parakeet_n_ctas",
      f"(gridDim.x <= {resident_ctas}u ? gridDim.x : {resident_ctas}u)",
      decl_type="unsigned int",
      const=True,
    ),
    ReturnGuard("blockIdx.x >= parakeet_n_ctas"),
    AssignStmt(
      "parakeet_tid0",
      "(long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x",
      decl_type="long long",
      const=True,
    ),
    AssignStmt(
      "parakeet_gstride",
      "(long long)parakeet_n_ctas * (long long)blockDim.x",
      decl_type="long long",
      const=True,
    ),
    tape,
  ]

  lc = LaunchContract.from_params(
    params_t,
    threads_per_block=threads_per_block,
    static_smem_bytes=resident_scratch_bytes,
    persistent_grid_ctas=resident_ctas,
    has_runtime_separate_fallback=True,
    max_regs_per_thread=min(255, region.max_regs_per_thread),
    extra_meta={"megakernel_kind": "task_tape", "resident_ctas": resident_ctas, "num_pages": num_pages},
  )
  fn = KernelFn(
    name=kernel_name,
    params=params_t,
    body=tuple(body),
    launch_contract=lc,
    target=profile,
    zero_trip_guarded=True,
  )
  verify_kernel_ir(fn)
  src = emit_cuda_kernel(fn, em, prelude, verify=False)
  return MegakernelIRPlan(
    kind="task_tape",
    kernel_fn=fn,
    source=src,
    region=region,
    scalars=scalars,
    bufs=bufs,
    written=written_set,
    resident_ctas=resident_ctas,
    threads_per_block=threads_per_block,
    smem_bytes=resident_scratch_bytes,
    barrier_words=num_pages,
    num_stages=len(stages),
  )


def execute_megakernel_ir_sim(
  mk_plan: MegakernelIRPlan,
  scalar_vals: dict[str, object],
  buf_arrays: dict[str, np.ndarray],
  *,
  n_ctas: int = 4,
  threads_per_cta: int = 16,
  tmp_dir: Path | None = None,
) -> int:
  """Compile and run a verified :class:`MegakernelIRPlan` across real concurrent multi-CTA
  multi-thread C++17 threads (``PARAKEET_CUDA_SIMULATE=1``), returning the kernel error flag."""
  cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
  if cxx is None:
    raise RuntimeError("No C++17 compiler available for persistent megakernel simulation")

  from .cuda import SIM_SHIM_TILED

  casts: list[str] = ["*(long long*)a[0]", "*(long long*)a[1]"]
  k = 2
  for v in mk_plan.scalars:
    ct = CFamilyEmitter().ctype(v.type)
    casts.append(f"*({ct}*)a[{k}]")
    k += 1
  casts += [f"(int*)a[{k}]", f"(long long*)a[{k + 1}]"]
  k += 2
  for v in mk_plan.bufs:
    ct = CFamilyEmitter().ctype(v.type.elt)
    casts.append(f"({ct}*)a[{k}]")
    k += 1
  if mk_plan.kind == "iterative_epoch":
    casts += [f"(unsigned int*)a[{k}]", f"(unsigned int*)a[{k + 1}]"]
  else:
    casts.append(f"(unsigned int*)a[{k}]")

  multi_cta_shim = (
    "#include <thread>\n"
    "#include <mutex>\n"
    "#include <condition_variable>\n"
    "#include <vector>\n"
    "#include <memory>\n"
    "struct ParakeetMkCtaBarrier {\n"
    "  std::mutex mtx; std::condition_variable cv;\n"
    "  long long total = 1, waiting = 0, gen = 0;\n"
    "  explicit ParakeetMkCtaBarrier(long long n) : total(n > 0 ? n : 1) {}\n"
    "  void wait() {\n"
    "    std::unique_lock<std::mutex> lk(mtx);\n"
    "    long long g = gen;\n"
    "    if (++waiting >= total) { waiting = 0; ++gen; cv.notify_all(); }\n"
    "    else { cv.wait(lk, [&]() { return gen != g; }); }\n"
    "  }\n"
    "};\n"
    "static thread_local ParakeetMkCtaBarrier* parakeet_tls_cta_bar = nullptr;\n"
    "#define PARAKEET_SIM_CTA_SYNC() do { if (parakeet_tls_cta_bar) parakeet_tls_cta_bar->wait(); } while (0)\n"
  )
  sim_hdr = SIM_SHIM_TILED.replace(
    "static inline void __syncthreads() { parakeet_sim_barrier.wait(); }",
    "static inline void __syncthreads() { PARAKEET_SIM_CTA_SYNC(); }",
  ).replace(
    "static parakeet_dim3 gridDim, blockIdx, blockDim;",
    "static thread_local parakeet_dim3 gridDim, blockIdx, blockDim;",
  )
  trampoline = (
    '\nextern "C" __attribute__((visibility("default"))) '
    "void parakeet_mk_sim_launch(long long grid, long long block, void** a) {\n"
    "  if (grid <= 0 || block <= 0) return;\n"
    "  std::vector<std::unique_ptr<ParakeetMkCtaBarrier>> bars;\n"
    "  bars.reserve((size_t)grid);\n"
    "  for (long long b = 0; b < grid; ++b) bars.push_back(std::make_unique<ParakeetMkCtaBarrier>(block));\n"
    "  std::vector<std::thread> ths;\n"
    "  ths.reserve((size_t)(grid * block));\n"
    "  for (long long b = 0; b < grid; ++b) {\n"
    "    for (long long t = 0; t < block; ++t) {\n"
    "      ths.emplace_back([&, b, t]() {\n"
    "        parakeet_tls_cta_bar = bars[(size_t)b].get();\n"
    "        gridDim = {(unsigned int)grid, 1u, 1u};\n"
    "        blockIdx = {(unsigned int)b, 0u, 0u};\n"
    "        blockDim = {(unsigned int)block, 1u, 1u};\n"
    "        threadIdx = {(unsigned int)t, 0u, 0u};\n"
    f"        {mk_plan.kernel_fn.name}({', '.join(casts)});\n"
    "      });\n"
    "    }\n"
    "  }\n"
    "  for (auto& th : ths) th.join();\n"
    "}\n"
  )
  full_src = multi_cta_shim + sim_hdr + mk_plan.source + trampoline
  digest = hashlib.sha256(full_src.encode()).hexdigest()[:16]
  work_dir = tmp_dir if tmp_dir is not None else Path(tempfile.gettempdir())
  cpp_path = work_dir / f"parakeet_mk_sim_{digest}.cpp"
  so_path = work_dir / f"parakeet_mk_sim_{digest}.so"
  if not so_path.exists():
    cpp_path.write_text(full_src, encoding="utf-8")
    subprocess.run(
      [cxx, "-O2", "-std=c++17", "-shared", "-fPIC", "-pthread", str(cpp_path), "-o", str(so_path)],
      check=True,
    )

  lib = ctypes.CDLL(str(so_path))
  lib.parakeet_mk_sim_launch.restype = None
  lib.parakeet_mk_sim_launch.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]

  keep: list[object] = []
  ptrs: list[int] = []

  def _add_scalar(val: object, stype) -> None:
    ct_map = {
      "int64": ctypes.c_int64,
      "int32": ctypes.c_int32,
      "uint32": ctypes.c_uint32,
      "float32": ctypes.c_float,
      "float64": ctypes.c_double,
      "bool": ctypes.c_bool,
    }
    box = ct_map.get(stype.name, ctypes.c_int64)(val)
    keep.append(box)
    ptrs.append(ctypes.addressof(box))

  _add_scalar(1, Int64)
  _add_scalar(1, Int64)
  for v in mk_plan.scalars:
    skey = v.name if v.name in scalar_vals else v.name.rsplit("_", 1)[0]
    _add_scalar(scalar_vals[skey], v.type)
  flag = ctypes.c_int32(0)
  info = (ctypes.c_int64 * 4)(0, 0, 0, 0)
  keep.extend((flag, info))
  ptrs.extend((ctypes.addressof(flag), ctypes.addressof(info)))
  for v in mk_plan.bufs:
    bkey = v.name if v.name in buf_arrays else v.name.rsplit("_", 1)[0]
    arr = np.ascontiguousarray(buf_arrays[bkey])
    buf_arrays[bkey] = arr
    keep.append(arr)
    ptrs.append(arr.ctypes.data)
  if mk_plan.kind == "iterative_epoch":
    arrive = (ctypes.c_uint32 * 2)(0, 0)
    gen = (ctypes.c_uint32 * 2)(0, 0)
    keep.extend((arrive, gen))
    ptrs.extend((ctypes.addressof(arrive), ctypes.addressof(gen)))
  else:
    pages = (ctypes.c_uint32 * max(1, mk_plan.barrier_words))()
    keep.append(pages)
    ptrs.append(ctypes.addressof(pages))

  argv = (ctypes.c_void_p * len(ptrs))(*ptrs)
  lib.parakeet_mk_sim_launch(
    min(int(n_ctas), mk_plan.resident_ctas), int(threads_per_cta), ctypes.cast(argv, ctypes.c_void_p)
  )
  return int(flag.value)


__all__ = [
  "MegakernelIRPlan",
  "execute_megakernel_ir_sim",
  "lower_iterative_megakernel_ir",
  "lower_task_tape_megakernel_ir",
]
