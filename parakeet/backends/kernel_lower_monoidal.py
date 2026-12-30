"""Verified ``KernelIR`` GPU SRAM-tiled lowerer for :class:`~parakeet.syntax.ir.MonoidalTilePlan`.

Lowers all four Law 1 / Law 2 / Law 5 rescaled-monoid plans onto statically
verified :class:`~parakeet.backends.kernel_ir.KernelFn` contracts (via
:func:`~parakeet.backends.kernel_verify.verify_kernel_ir`):

* ``"flash_monoid"``: 1-pass FlashAttention / pairwise kernel smoothing with
  online ``(m, l, O)`` monoid, Law 5 tile-interval / boolean-ballot mask
  pruning, direct 128B-swizzled Hopper ``wgmma`` & Blackwell ``tcgen05`` +
  2-stage TMEM staging (zero per-step ``cm_*`` scratch copies), and SM90+/SM100+
  warp-specialized TMA KV-streaming with verified non-cluster fallback.
* ``"flash_monoid_bwd"``: ``D_i``-recomputed FlashAttention backward (outer KV
  tiles keep ``dK`` and ``dV`` atomic-free in registers; ``dQ`` uses
  ``atomicAdd``) with Law 5 tile pruning.
* ``"monoid_lse"``: 1-pass Cut Cross-Entropy / pairwise LogSumExp forward with
  online ``(m, l)`` monoid, optional target gather, and multi-stage ``cp.async``
  / WS-TMA streaming (zero ``M x V`` HBM).
* ``"cce_bwd"``: SRAM-recomputed Cut Cross-Entropy backward (outer vocab tiles
  keep ``dW`` atomic-free in registers; ``dH`` uses ``atomicAdd``).

All generated kernels attach a verified ``extra["kernel_fn"]`` (including
recursively verified ``fallback_variant`` when clustered/WS-TMA) alongside
``extra["tiled"]`` metadata compatible with ``CudaDevice`` / ``NativeCudaRuntime``
and ``MetalDevice``.
"""

from __future__ import annotations

from dataclasses import replace

from ..ndtypes import BufType, Float32, ScalarType
from ..syntax import ir, ops
from ..syntax.ir import MonoidalTilePlan, ParLoop, TileStage, Var
from ..target import STATIC_CUDA_SHARED_LIMIT, TargetProfile, choose_pipeline_budget
from ..transforms.analysis import IndexFacts, TileInterval, tile_predicate_guards
from .cfamily import CFamilyEmitter, Unsupported, defined_vars
from .device import KernelPlan
from .gpu_layout import StageLayout, SwizzleSpec, select_mma_atom
from .gpu_pipeline import RingBufferPlan, emit_ring_buffer_decls, emit_ring_buffer_loop
from .gpu_schedule import (
  choose_l2_swizzle_group,
  choose_tile_scheduler,
  emit_c_clc_persistent_scaffold,
  emit_c_dynamic_atomic_loop_begin,
  emit_c_dynamic_atomic_loop_end,
  emit_c_snake_tile_coords,
)
from .gpu_tma import (
  ClusterPlan,
  TmaStageOperand,
  WarpRolePlan,
  choose_cluster_plan,
  choose_warp_role_plan,
  emit_warp_specialized_tma_decls,
  emit_warp_specialized_tma_pipeline,
  extract_tma_2d_operand_meta,
  stage_supports_tma,
  tma_swizzle_for_bytes,
)
from .kernel_ir import (
  BufferArg,
  CpAsyncCommit,
  CpAsyncCopy,
  ErrorFlagArg,
  KernelFn,
  KernelParam,
  KernelStmt,
  LaunchContract,
  MbarrierChannel,
  ReturnGuard,
  RingPipeline,
  ScalarArg,
  SharedStage,
  TensorMapArg,
  TileContract,
  TmaLoad,
  TmemAlloc,
  TmemDealloc,
  TmemLoad,
  TmemSlice,
  WarpRole,
  WarpSpecialize,
  WorkQueueArg,
)
from .kernel_lower_tiled import (
  _emit_cuda_wmma_stage_load,
  _extract_unit_stride_load,
  encode_tcgen05_inst_desc,
  select_cuda_matrix_unit_backend,
)
from .kernel_verify import verify_kernel_ir

_FLASH_V_SWIZZLE = SwizzleSpec(
  bits=2,
  base=3,
  shift=3,
  bank_count=32,
  bank_width_bytes=4,
  elem_bytes=4,
  row_stride_elts=64,
  mode_tag="K_SW_V",
)


# ---------------------------------------------------------------------------
# Unified KernelIR Verification Gate & FlashAttention-4 Direct-Staged Helpers
# ---------------------------------------------------------------------------


def _verify_monoidal_kernel_fn(
  plan: MonoidalTilePlan,
  kp: KernelPlan,
  profile: TargetProfile | None,
  *,
  fallback_fn: KernelFn | None = None,
) -> KernelFn:
  """Construct and statically verify the typed :class:`KernelFn` for a monoidal GPU kernel."""
  tm = kp.extra["tiled"]
  threads = int(tm.get("threads", MONOID_THREADS))
  bk = max(1, int(tm.get("bk", MONOID_BK)))
  in_stages = max(1, int(tm.get("in_stages", 1)))
  acc_stages = max(1, int(tm.get("acc_stages", 1)))
  static_smem = max(0, int(tm.get("static_smem_bytes", 0)))
  dynamic_smem = max(0, int(tm.get("dynamic_smem_bytes", 0)))
  regs_per_thread = max(0, int(tm.get("regs_per_thread", 0)))
  tmem_total_cols = max(0, int(tm.get("tmem_columns_used", 0)))
  use_ws_tma = bool(tm.get("uses_tma", False))
  ws_roles: WarpRolePlan | None = tm.get("warp_roles")
  has_work_counter = bool(tm.get("has_work_counter", False))
  cluster_shape = tuple(int(x) for x in tm["launch_cluster"]) if "launch_cluster" in tm else (1, 1, 1)
  tma_param_names: tuple[str, ...] = tuple(tm.get("tma_descriptor_params", ()))
  tma_ops_meta: tuple[dict, ...] = tuple(tm.get("tma_operands", ()))
  barrier_kind = str(tm.get("barrier_kind", "bar_sync"))

  mu_str = tm.get("matrix_unit")
  mma_dtype = str(tm.get("mma_dtype") or plan.elt.name)
  cta_group = max(1, int(tm.get("cta_group", 1)))
  if mu_str == "tcgen05":
    atom_kind = "tcgen05"
    tc_sh = tm.get("tcgen05_shape")
    tc_shape = (
      (int(tc_sh[0]), int(tc_sh[1]), int(tc_sh[2])) if isinstance(tc_sh, (tuple, list)) and len(tc_sh) == 3 else None
    )
    mma_atom = select_mma_atom("tcgen05_2cta" if cta_group == 2 else "tcgen05_1cta", mma_dtype, shape=tc_shape)
    smem_align = 1024
  elif mu_str == "wgmma":
    atom_kind = "wgmma"
    wg_sh = tm.get("wgmma_shape")
    wg_shape = (
      (int(wg_sh[0]), int(wg_sh[1]), int(wg_sh[2])) if isinstance(wg_sh, (tuple, list)) and len(wg_sh) == 3 else None
    )
    mma_atom = select_mma_atom("wgmma", mma_dtype, shape=wg_shape)
    smem_align = 1024
  elif mu_str in ("wmma", "mma_sync"):
    atom_kind = "mma_sync"
    mma_atom = select_mma_atom("mma_sync", mma_dtype)
    smem_align = 16
  elif mu_str in ("simdgroup_matrix", "simdgroup_mma"):
    atom_kind = "simdgroup_mma"
    mma_atom = select_mma_atom("simdgroup_matrix", mma_dtype)
    smem_align = 16
  else:
    atom_kind = "simt"
    mma_atom = None
    smem_align = 128 if use_ws_tma else 16

  params: list[KernelParam] = [
    ScalarArg(name="parakeet_total", scalar_type=ops.I, is_runtime_extent=True),
    ScalarArg(name="parakeet_csize", scalar_type=ops.I, is_runtime_extent=True),
  ]
  for v in kp.scalars:
    params.append(ScalarArg(name=v.name, scalar_type=v.type, var=v))
  params.append(ErrorFlagArg("parakeet_error", flag_name="parakeet_flag", info_name="parakeet_info"))
  for v in kp.bufs:
    params.append(BufferArg(name=v.name, elt_type=v.type.elt, var=v, written=(v.uid in kp.written)))
  if has_work_counter:
    params.append(WorkQueueArg(name="parakeet_work_ctr_arg", counter_bits=32, wraparound_guarded=True))
  for idx_t, tname in enumerate(tma_param_names):
    swiz_raw = "none"
    box_sh: tuple[int, ...] = (16, 16)
    bname = tname
    if idx_t < len(tma_ops_meta):
      op_m = tma_ops_meta[idx_t]
      swiz_raw = str(op_m.get("swizzle", op_m.get("swizzle_mode", "none"))).lower()
      if "box0" in op_m and "box1" in op_m:
        box_sh = (int(op_m["box0"]), int(op_m["box1"]))
      elif "box_dims" in op_m:
        box_sh = tuple(int(x) for x in op_m["box_dims"])
      if "buf_idx" in op_m and 0 <= int(op_m["buf_idx"]) < len(kp.bufs):
        bname = kp.bufs[int(op_m["buf_idx"])].name
    swiz_atom = (
      "128B_32B"
      if "32b" in swiz_raw and "128" in swiz_raw
      else ("128B" if "128" in swiz_raw else ("64B" if "64" in swiz_raw else ("32B" if "32" in swiz_raw else "NONE")))
    )
    params.append(
      TensorMapArg(
        name=tname,
        buf_name=bname,
        elem_type=plan.elt,
        box_shape=box_sh,
        swizzle=swiz_atom,  # type: ignore[arg-type]
      )
    )
  params_t = tuple(params)

  total_smem = static_smem + dynamic_smem
  shared_stages: tuple[SharedStage, ...] = (
    (
      SharedStage(
        name="parakeet_monoid_smem",
        stages=in_stages,
        align_bytes=max(16, smem_align),
        dynamic=(dynamic_smem > 0),
        byte_budget=total_smem,
      ),
    )
    if total_smem > 0
    else ()
  )

  mbar_channels: list[MbarrierChannel] = []
  body: list[KernelStmt] = [ReturnGuard(chk.cond) for chk in getattr(plan, "checks", ())]

  tmem_alloc_cols = (tmem_total_cols // acc_stages) if (tmem_total_cols > 0 and acc_stages > 0) else tmem_total_cols
  if tmem_total_cols > 0:
    body.append(
      TmemAlloc(alloc_name="parakeet_flash_tmem", cols=tmem_alloc_cols, acc_stages=acc_stages, cta_group=cta_group)
    )
    mbar_channels.append(
      MbarrierChannel(
        name="parakeet_flash_acc_mbar",
        producer_role="compute",
        consumer_role="epilogue",
        stages=acc_stages,
        scope="cta",
      )
    )

  inner_body: list[KernelStmt] = []
  if use_ws_tma and ws_roles is not None and ws_roles.is_specialized and tma_param_names:
    is_clustered = (cluster_shape[0] * cluster_shape[1] * cluster_shape[2]) > 1
    tx_list: list[int] = []
    for idx_t, _tname in enumerate(tma_param_names):
      if idx_t < len(tma_ops_meta):
        op_m = tma_ops_meta[idx_t]
        if "box0" in op_m and "box1" in op_m:
          b0, b1 = int(op_m["box0"]), int(op_m["box1"])
        else:
          box = op_m.get("box_dims", (16, 16))
          b0, b1 = int(box[0]), int(box[1])
        eb = int(op_m.get("elem_bytes", max(1, plan.elt.itemsize)))
        tx_i = max(16, b0 * b1 * eb)
      else:
        tx_i = max(16, (dynamic_smem // max(1, in_stages)) // len(tma_param_names))
      tx_list.append(tx_i)
    stage_tx = sum(tx_list)
    ab_chan = MbarrierChannel(
      name="ab_full_mbar",
      producer_role="producer",
      consumer_role="compute",
      stages=max(2, in_stages),
      expected_tx_bytes=stage_tx,
      scope="cluster" if is_clustered else "cta",
    )
    mbar_channels.append(ab_chan)
    tma_loads = tuple(
      TmaLoad(
        tmap_param=tname,
        dst_smem="parakeet_monoid_smem",
        stage_expr="parakeet_prod_stage",
        coords=("0", "parakeet_j0"),
        mbar_name="ab_full_mbar",
        tx_bytes=tx_list[idx_t],
        multicast_mask=1 if is_clustered else 0,
      )
      for idx_t, tname in enumerate(tma_param_names)
    )
    roles: list[WarpRole] = []
    if ws_roles.epilogue_warps > 0:
      roles.append(
        WarpRole(
          name="epilogue",
          warp_range=ws_roles.epilogue_warp_range,
          reg_budget=min(255, max(24, ws_roles.consumer_regs)) if ws_roles.uses_tmem else 0,
          body=(),
        )
      )
    if ws_roles.producer_warps > 0:
      roles.append(
        WarpRole(
          name="producer",
          warp_range=ws_roles.producer_warp_range,
          reg_budget=min(255, max(24, ws_roles.producer_regs)),
          body=tma_loads,
        )
      )
    if ws_roles.compute_warps > 0:
      roles.append(
        WarpRole(
          name="compute",
          warp_range=ws_roles.compute_warp_range,
          reg_budget=min(255, max(24, ws_roles.producer_regs if ws_roles.uses_tmem else ws_roles.consumer_regs)),
          body=(),
        )
      )
    if ws_roles.scheduler_warps > 0:
      roles.append(
        WarpRole(
          name="scheduler",
          warp_range=ws_roles.scheduler_warp_range,
          reg_budget=min(255, max(24, ws_roles.producer_regs)),
          body=(),
        )
      )
    inner_body.append(WarpSpecialize(roles=tuple(roles), channels=(ab_chan,)))
  else:
    ring_sync = "cp_async" if (barrier_kind == "cp_async_group" and in_stages >= 2) else "bar_sync"
    load_stmts: tuple[KernelStmt, ...] = (
      (
        CpAsyncCopy(dst_smem="parakeet_monoid_smem", src_global="gmem_tile", nbytes=16),
        CpAsyncCommit(non_empty_proven=True),
      )
      if ring_sync == "cp_async"
      else ()
    )
    inner_body.append(
      RingPipeline(
        stages=in_stages,
        sync=ring_sync,
        bk=bk,
        k_start="parakeet_j_start",
        k_end="parakeet_j_end",
        load_body=load_stmts,
        compute_body=(),
        threads=threads,
        drain_tail=True,
        short_k_guarded=True,
        split_k_guarded=True,
      )
    )
    if tmem_total_cols > 0:
      inner_body.append(
        TmemLoad(
          dst_regs="parakeet_tmem_r",
          tmem_slice=TmemSlice("parakeet_flash_tmem", 0, tmem_alloc_cols),
        )
      )

  body.append(
    TileContract(
      atom_kind=atom_kind,  # type: ignore[arg-type]
      mma_atom=mma_atom,
      prologue_ir=tuple(s for st in plan.stages.values() for s in st.body),
      combiner_ir=(),
      epilogue_ir=(),
      tf32_rounding="rtne",
      odd_tail_guarded=True,
      zero_trip_guarded=True,
      vec_width=1,
      body=tuple(inner_body),
    )
  )
  if tmem_total_cols > 0:
    body.append(TmemDealloc(alloc_name="parakeet_flash_tmem", cta_group=cta_group))

  lc_regs = 0 if (use_ws_tma and ws_roles is not None and ws_roles.is_specialized) else min(255, regs_per_thread)
  eff_fallback = fallback_fn if (cluster_shape != (1, 1, 1) or cta_group > 1) else None
  contract = LaunchContract.from_params(
    params_t,
    threads_per_block=threads,
    cluster_shape=cluster_shape,
    cta_group=cta_group,
    static_smem_bytes=static_smem,
    dynamic_smem_bytes=dynamic_smem,
    optin_smem_required=dynamic_smem > 48 * 1024,
    max_dynamic_smem_bytes=dynamic_smem if dynamic_smem > 48 * 1024 else 0,
    tmem_columns=tmem_total_cols,
    max_regs_per_thread=lc_regs,
    extra_meta=tm,
  )
  fn = KernelFn(
    name="parakeet_kernel",
    params=params_t,
    body=tuple(body),
    launch_contract=contract,
    target=profile,
    shared_stages=shared_stages,
    mbarrier_channels=tuple(mbar_channels),
    fallback_variant=eff_fallback,
    zero_trip_guarded=True,
    uses_dynamic_smem=dynamic_smem > 0,
  )
  verify_kernel_ir(fn)
  kp.extra["kernel_fn"] = fn
  return fn


def _attach_monoidal_fallback(
  primary_kp: KernelPlan,
  fb_kp: KernelPlan,
  plan: MonoidalTilePlan,
  profile: TargetProfile | None,
  *,
  default_bk: int,
) -> KernelPlan:
  """Verify ``fb_kp``, attach ``non_cluster_fallback``, and verify ``primary_kp`` recursively."""
  fb_fn = fb_kp.extra.get("kernel_fn")
  if fb_fn is None:
    fb_fn = _verify_monoidal_kernel_fn(plan, fb_kp, profile)
  fb_tiled = fb_kp.extra["tiled"]
  primary_kp.extra["tiled"]["non_cluster_fallback"] = {
    "source": fb_kp.source,
    "compiled": None,
    "threads": int(fb_tiled["threads"]),
    "dynamic_smem_bytes": int(fb_tiled.get("dynamic_smem_bytes", 0)),
    "bm": int(fb_tiled["bm"]),
    "bn": int(fb_tiled["bn"]),
    "bk": int(fb_tiled.get("bk", default_bk)),
    "arch_accelerated": bool(fb_kp.extra.get("arch_accelerated", False)),
  }
  _verify_monoidal_kernel_fn(plan, primary_kp, profile, fallback_fn=fb_fn)
  return primary_kp


def _emit_flash_store_p_swiz128_helper() -> str:
  """Emit inline CUDA helper storing softmax ``P`` fragments directly into 2-slab 128B-swizzled SMEM
  with hardware RTNE TF32 pre-rounding (zero intermediate unswizzled buffer or ``cm_p`` copy)."""
  return """__device__ __forceinline__ void parakeet_flash_store_p_swiz128(
    float* sh_p,
    const float s_frag[4][8],
    int sgid,
    int lane) {
  const int grp = lane >> 2;
  const int col = (lane & 3) * 2;
  const int r0 = sgid * 16 + grp;
  const int r1 = r0 + 8;
  const int sw0 = (r0 & 7) << 2;
  const int sw1 = (r1 & 7) << 2;
  #pragma unroll
  for (int rk = 0; rk < 4; ++rk) {
    const int sl_off = (rk >> 1) * 2048;
    const int c0 = ((rk & 1) << 4) + col;
    const int c8 = c0 + 8;
    sh_p[sl_off + r0 * 32 + (c0 ^ sw0)] = parakeet_round_tf32_f32(s_frag[rk][0]);
    sh_p[sl_off + r0 * 32 + ((c0 + 1) ^ sw0)] = parakeet_round_tf32_f32(s_frag[rk][1]);
    sh_p[sl_off + r1 * 32 + (c0 ^ sw1)] = parakeet_round_tf32_f32(s_frag[rk][2]);
    sh_p[sl_off + r1 * 32 + ((c0 + 1) ^ sw1)] = parakeet_round_tf32_f32(s_frag[rk][3]);
    sh_p[sl_off + r0 * 32 + (c8 ^ sw0)] = parakeet_round_tf32_f32(s_frag[rk][4]);
    sh_p[sl_off + r0 * 32 + ((c8 + 1) ^ sw0)] = parakeet_round_tf32_f32(s_frag[rk][5]);
    sh_p[sl_off + r1 * 32 + (c8 ^ sw1)] = parakeet_round_tf32_f32(s_frag[rk][6]);
    sh_p[sl_off + r1 * 32 + ((c8 + 1) ^ sw1)] = parakeet_round_tf32_f32(s_frag[rk][7]);
  }
}"""


def emit_wgmma_monoidal_qk_pv_helpers(
  mma_dtype: str = "float32",
  *,
  qk_n: int = 64,
  pv_n: int = 64,
) -> str:
  """Build direct-staged Hopper SM90a ``wgmma`` device helpers for FlashAttention ``Q @ K^T`` and ``P @ V``.

  Reads 1024B-aligned 2-slab 128B-swizzled SMEM tiles directly (zero ``cm_q`` / ``cm_k`` /
  ``cm_p`` / ``cm_vt`` per-step scratch SMEM copies and zero inner ``__syncthreads()``).
  """
  if mma_dtype != "float32":
    raise ValueError(f"wgmma monoidal QK/PV helpers only support mma_dtype='float32' (TF32), got {mma_dtype!r}")
  if qk_n != 64 or pv_n != 64:
    raise ValueError(f"wgmma monoidal QK/PV helpers require qk_n == 64 and pv_n == 64, got ({qk_n}, {pv_n})")
  wgmma_k, ptx_ty = 8, "tf32"

  def _make_reg_list(frag_var: str, n_cols: int) -> tuple[str, str]:
    ops_l = [f'"+f"({frag_var}[{rk}][{e}])' for rk in range(n_cols // 16) for e in range(8)]
    return ", ".join(f"%{i}" for i in range(len(ops_l))), ", ".join(ops_l)

  qk_tiles, pv_tiles = qk_n // 16, pv_n // 16
  qk_phs, qk_ops = _make_reg_list("s_frag", qk_n)
  pv_phs, pv_ops = _make_reg_list("o_frag", pv_n)
  qk_nregs, pv_nregs = qk_tiles * 8, pv_tiles * 8

  return (
    _emit_flash_store_p_swiz128_helper()
    + "\n"
    + f"""__device__ __forceinline__ void parakeet_wgmma_flash_qk_64x{qk_n}(
    float s_frag[{qk_tiles}][8],
    const float* sh_q,
    const float* sh_k,
    int k_len) {{
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
  if (k_len <= 0) return;
  asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");
  asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");
  #pragma unroll
  for (int tk = 0; tk < 64; tk += 32) {{
    if (tk < k_len) {{
      const int sl_off = (tk >> 5) * 2048;
      #pragma unroll
      for (int sk = 0; sk < 32; sk += {wgmma_k}) {{
        if (tk + sk < k_len) {{
          const unsigned long long desc_q = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&sh_q[sl_off + sk]), 16u, 1024u, 1u, 0u);
          const unsigned long long desc_k = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&sh_k[sl_off + sk]), 16u, 1024u, 1u, 0u);
          asm volatile(
            "wgmma.mma_async.sync.aligned.m64n{qk_n}k{wgmma_k}.f32.{ptx_ty}.{ptx_ty} {{{qk_phs}}}, %{qk_nregs}, %{qk_nregs + 1}, 1, 1, 1;\\n"
            : {qk_ops}
            : "l"(desc_q), "l"(desc_k));
        }}
      }}
    }}
  }}
  asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");
#else
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31u);
  const int grp = lane >> 2;
  const int col = (lane & 3) * 2;
  const int r0 = warp * 16 + grp;
  const int r1 = r0 + 8;
  const int sw_r0 = (r0 & 7) << 2;
  const int sw_r1 = (r1 & 7) << 2;
  for (int kk = 0; kk < k_len; ++kk) {{
    const int sl_off = (kk >> 5) * 2048;
    const int lc = kk & 31;
    const float q0 = sh_q[sl_off + r0 * 32 + (lc ^ sw_r0)];
    const float q1 = sh_q[sl_off + r1 * 32 + (lc ^ sw_r1)];
    #pragma unroll
    for (int rk = 0; rk < {qk_tiles}; ++rk) {{
      const int c0 = rk * 16 + col;
      const int c8 = c0 + 8;
      const float k0 = sh_k[sl_off + c0 * 32 + (lc ^ ((c0 & 7) << 2))];
      const float k1 = sh_k[sl_off + (c0 + 1) * 32 + (lc ^ (((c0 + 1) & 7) << 2))];
      const float k2 = sh_k[sl_off + c8 * 32 + (lc ^ ((c8 & 7) << 2))];
      const float k3 = sh_k[sl_off + (c8 + 1) * 32 + (lc ^ (((c8 + 1) & 7) << 2))];
      s_frag[rk][0] += q0 * k0;
      s_frag[rk][1] += q0 * k1;
      s_frag[rk][2] += q1 * k0;
      s_frag[rk][3] += q1 * k1;
      s_frag[rk][4] += q0 * k2;
      s_frag[rk][5] += q0 * k3;
      s_frag[rk][6] += q1 * k2;
      s_frag[rk][7] += q1 * k3;
    }}
  }}
#endif
}}

__device__ __forceinline__ void parakeet_wgmma_flash_pv_64x{pv_n}(
    float o_frag[{pv_tiles}][8],
    const float* sh_p,
    const float* sh_vt,
    int n_len) {{
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
  if (n_len <= 0) return;
  asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");
  asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");
  #pragma unroll
  for (int tk = 0; tk < 64; tk += 32) {{
    if (tk < n_len) {{
      const int sl_off = (tk >> 5) * 2048;
      #pragma unroll
      for (int sk = 0; sk < 32; sk += {wgmma_k}) {{
        if (tk + sk < n_len) {{
          const unsigned long long desc_p = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&sh_p[sl_off + sk]), 16u, 1024u, 1u, 0u);
          const unsigned long long desc_v = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&sh_vt[sl_off + sk]), 16u, 1024u, 1u, 0u);
          asm volatile(
            "wgmma.mma_async.sync.aligned.m64n{pv_n}k{wgmma_k}.f32.{ptx_ty}.{ptx_ty} {{{pv_phs}}}, %{pv_nregs}, %{pv_nregs + 1}, 1, 1, 1;\\n"
            : {pv_ops}
            : "l"(desc_p), "l"(desc_v));
        }}
      }}
    }}
  }}
  asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");
#else
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31u);
  const int grp = lane >> 2;
  const int col = (lane & 3) * 2;
  const int r0 = warp * 16 + grp;
  const int r1 = r0 + 8;
  const int sw_r0 = (r0 & 7) << 2;
  const int sw_r1 = (r1 & 7) << 2;
  for (int kk = 0; kk < n_len; ++kk) {{
    const int sl_off = (kk >> 5) * 2048;
    const int lc = kk & 31;
    const float p0 = sh_p[sl_off + r0 * 32 + (lc ^ sw_r0)];
    const float p1 = sh_p[sl_off + r1 * 32 + (lc ^ sw_r1)];
    #pragma unroll
    for (int rn = 0; rn < {pv_tiles}; ++rn) {{
      const int c0 = rn * 16 + col;
      const int c8 = c0 + 8;
      const float v0 = sh_vt[sl_off + c0 * 32 + (lc ^ ((c0 & 7) << 2))];
      const float v1 = sh_vt[sl_off + (c0 + 1) * 32 + (lc ^ (((c0 + 1) & 7) << 2))];
      const float v2 = sh_vt[sl_off + c8 * 32 + (lc ^ ((c8 & 7) << 2))];
      const float v3 = sh_vt[sl_off + (c8 + 1) * 32 + (lc ^ (((c8 + 1) & 7) << 2))];
      o_frag[rn][0] += p0 * v0;
      o_frag[rn][1] += p0 * v1;
      o_frag[rn][2] += p1 * v0;
      o_frag[rn][3] += p1 * v1;
      o_frag[rn][4] += p0 * v2;
      o_frag[rn][5] += p0 * v3;
      o_frag[rn][6] += p1 * v2;
      o_frag[rn][7] += p1 * v3;
    }}
  }}
#endif
}}"""
  )


def emit_tcgen05_monoidal_qk_pv_helpers(
  mma_dtype: str = "float32",
  *,
  qk_n: int = 64,
  pv_n: int = 64,
) -> str:
  """Build direct-staged Blackwell SM100a ``tcgen05`` + 2-stage TMEM helpers for FlashAttention.

  Eliminates all per-step ``cm_q`` / ``cm_k`` / ``cm_p`` / ``cm_vt`` scratch SMEM copies and
  per-step ``step_mbar`` init/inval/wait stalls: issues all 128B-swizzled subtiles in one
  async ``tcgen05.mma`` burst directly into dedicated QK (slot 0) and PV (slot 1) TMEM buffers.
  """
  if mma_dtype != "float32":
    raise ValueError(f"tcgen05 monoidal QK/PV helpers only support mma_dtype='float32' (TF32), got {mma_dtype!r}")
  if qk_n != 64 or pv_n != 64:
    raise ValueError(f"tcgen05 monoidal QK/PV helpers require qk_n == 64 and pv_n == 64, got ({qk_n}, {pv_n})")
  tc_k, tc_kind = 8, "tf32"
  qk_tiles, pv_tiles = qk_n // 16, pv_n // 16
  idesc_qk = encode_tcgen05_inst_desc(64, qk_n, mma_dtype, a_major=0, b_major=0)
  idesc_pv = encode_tcgen05_inst_desc(64, pv_n, mma_dtype, a_major=0, b_major=0)
  ld_phs = ", ".join(f"%{i}" for i in range(32))
  ld_ops = ", ".join(f'"=f"(r[{i}])' for i in range(32))

  return (
    _emit_flash_store_p_swiz128_helper()
    + "\n"
    + f"""__device__ __forceinline__ void parakeet_tcgen05_flash_qk_64x{qk_n}(
    float s_frag[{qk_tiles}][8],
    const float* sh_q,
    const float* sh_k,
    int k_len,
    unsigned int tmem_addr,
    unsigned long long* acc_mbar,
    unsigned int acc_phase) {{
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
  const int warp = (int)(threadIdx.x >> 5);
  if (k_len <= 0) {{
    if (warp == 0 && parakeet_elect_one_sync()) parakeet_mbarrier_arrive(acc_mbar);
    parakeet_mbarrier_wait(acc_mbar, acc_phase);
    return;
  }}
  asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");
  if (warp == 0 && parakeet_elect_one_sync()) {{
    #pragma unroll
    for (int tk = 0; tk < 64; tk += 32) {{
      if (tk < k_len) {{
        const int sl_off = (tk >> 5) * 2048;
        #pragma unroll
        for (int sk = 0; sk < 32; sk += {tc_k}) {{
          if (tk + sk < k_len) {{
            const unsigned long long desc_q = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&sh_q[sl_off + sk]), 16u, 1024u, 1u, 1u);
            const unsigned long long desc_k = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&sh_k[sl_off + sk]), 16u, 1024u, 1u, 1u);
            const unsigned int en_d = (tk == 0 && sk == 0) ? 0u : 1u;
            asm volatile(
              "{{\\n .reg .pred p;\\n setp.ne.u32 p, %4, 0;\\n "
              "tcgen05.mma.cta_group::1.kind::{tc_kind} [%0], %1, %2, %3, p;\\n}}\\n"
              :: "r"(tmem_addr), "l"(desc_q), "l"(desc_k), "r"({idesc_qk}u), "r"(en_d) : "memory");
          }}
        }}
      }}
    }}
    const unsigned int cm_s = parakeet_smem_ptr_to_u32(acc_mbar);
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" :: "r"(cm_s) : "memory");
  }}
  parakeet_mbarrier_wait(acc_mbar, acc_phase);
  asm volatile("tcgen05.fence::after_thread_sync;\\n" ::: "memory");
  float r[32];
  const unsigned int ld_addr = tmem_addr + (((unsigned int)(warp * 32)) << 16);
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x8.b32 {{{ld_phs}}}, [%32];\\n" : {ld_ops} : "r"(ld_addr) : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;\\n" ::: "memory");
  #pragma unroll
  for (int rk = 0; rk < {qk_tiles}; ++rk) {{
    #pragma unroll
    for (int e = 0; e < 8; ++e) s_frag[rk][e] += r[rk * 8 + e];
  }}
#else
  (void)tmem_addr; (void)acc_mbar; (void)acc_phase;
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31u);
  const int grp = lane >> 2;
  const int col = (lane & 3) * 2;
  const int r0 = warp * 16 + grp;
  const int r1 = r0 + 8;
  const int sw_r0 = (r0 & 7) << 2;
  const int sw_r1 = (r1 & 7) << 2;
  for (int kk = 0; kk < k_len; ++kk) {{
    const int sl_off = (kk >> 5) * 2048;
    const int lc = kk & 31;
    const float q0 = sh_q[sl_off + r0 * 32 + (lc ^ sw_r0)];
    const float q1 = sh_q[sl_off + r1 * 32 + (lc ^ sw_r1)];
    #pragma unroll
    for (int rk = 0; rk < {qk_tiles}; ++rk) {{
      const int c0 = rk * 16 + col;
      const int c8 = c0 + 8;
      const float k0 = sh_k[sl_off + c0 * 32 + (lc ^ ((c0 & 7) << 2))];
      const float k1 = sh_k[sl_off + (c0 + 1) * 32 + (lc ^ (((c0 + 1) & 7) << 2))];
      const float k2 = sh_k[sl_off + c8 * 32 + (lc ^ ((c8 & 7) << 2))];
      const float k3 = sh_k[sl_off + (c8 + 1) * 32 + (lc ^ (((c8 + 1) & 7) << 2))];
      s_frag[rk][0] += q0 * k0;
      s_frag[rk][1] += q0 * k1;
      s_frag[rk][2] += q1 * k0;
      s_frag[rk][3] += q1 * k1;
      s_frag[rk][4] += q0 * k2;
      s_frag[rk][5] += q0 * k3;
      s_frag[rk][6] += q1 * k2;
      s_frag[rk][7] += q1 * k3;
    }}
  }}
#endif
}}

__device__ __forceinline__ void parakeet_tcgen05_flash_pv_64x{pv_n}(
    float o_frag[{pv_tiles}][8],
    const float* sh_p,
    const float* sh_vt,
    int n_len,
    unsigned int tmem_addr,
    unsigned long long* acc_mbar,
    unsigned int acc_phase) {{
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
  const int warp = (int)(threadIdx.x >> 5);
  if (n_len <= 0) {{
    if (warp == 0 && parakeet_elect_one_sync()) parakeet_mbarrier_arrive(acc_mbar);
    parakeet_mbarrier_wait(acc_mbar, acc_phase);
    return;
  }}
  asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");
  if (warp == 0 && parakeet_elect_one_sync()) {{
    #pragma unroll
    for (int tk = 0; tk < 64; tk += 32) {{
      if (tk < n_len) {{
        const int sl_off = (tk >> 5) * 2048;
        #pragma unroll
        for (int sk = 0; sk < 32; sk += {tc_k}) {{
          if (tk + sk < n_len) {{
            const unsigned long long desc_p = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&sh_p[sl_off + sk]), 16u, 1024u, 1u, 1u);
            const unsigned long long desc_v = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&sh_vt[sl_off + sk]), 16u, 1024u, 1u, 1u);
            const unsigned int en_d = (tk == 0 && sk == 0) ? 0u : 1u;
            asm volatile(
              "{{\\n .reg .pred p;\\n setp.ne.u32 p, %4, 0;\\n "
              "tcgen05.mma.cta_group::1.kind::{tc_kind} [%0], %1, %2, %3, p;\\n}}\\n"
              :: "r"(tmem_addr), "l"(desc_p), "l"(desc_v), "r"({idesc_pv}u), "r"(en_d) : "memory");
          }}
        }}
      }}
    }}
    const unsigned int cm_s = parakeet_smem_ptr_to_u32(acc_mbar);
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" :: "r"(cm_s) : "memory");
  }}
  parakeet_mbarrier_wait(acc_mbar, acc_phase);
  asm volatile("tcgen05.fence::after_thread_sync;\\n" ::: "memory");
  float r[32];
  const unsigned int ld_addr = tmem_addr + (((unsigned int)(warp * 32)) << 16);
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x8.b32 {{{ld_phs}}}, [%32];\\n" : {ld_ops} : "r"(ld_addr) : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;\\n" ::: "memory");
  #pragma unroll
  for (int rn = 0; rn < {pv_tiles}; ++rn) {{
    #pragma unroll
    for (int e = 0; e < 8; ++e) o_frag[rn][e] += r[rn * 8 + e];
  }}
#else
  (void)tmem_addr; (void)acc_mbar; (void)acc_phase;
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31u);
  const int grp = lane >> 2;
  const int col = (lane & 3) * 2;
  const int r0 = warp * 16 + grp;
  const int r1 = r0 + 8;
  const int sw_r0 = (r0 & 7) << 2;
  const int sw_r1 = (r1 & 7) << 2;
  for (int kk = 0; kk < n_len; ++kk) {{
    const int sl_off = (kk >> 5) * 2048;
    const int lc = kk & 31;
    const float p0 = sh_p[sl_off + r0 * 32 + (lc ^ sw_r0)];
    const float p1 = sh_p[sl_off + r1 * 32 + (lc ^ sw_r1)];
    #pragma unroll
    for (int rn = 0; rn < {pv_tiles}; ++rn) {{
      const int c0 = rn * 16 + col;
      const int c8 = c0 + 8;
      const float v0 = sh_vt[sl_off + c0 * 32 + (lc ^ ((c0 & 7) << 2))];
      const float v1 = sh_vt[sl_off + (c0 + 1) * 32 + (lc ^ (((c0 + 1) & 7) << 2))];
      const float v2 = sh_vt[sl_off + c8 * 32 + (lc ^ ((c8 & 7) << 2))];
      const float v3 = sh_vt[sl_off + (c8 + 1) * 32 + (lc ^ (((c8 + 1) & 7) << 2))];
      o_frag[rn][0] += p0 * v0;
      o_frag[rn][1] += p0 * v1;
      o_frag[rn][2] += p1 * v0;
      o_frag[rn][3] += p1 * v1;
      o_frag[rn][4] += p0 * v2;
      o_frag[rn][5] += p0 * v3;
      o_frag[rn][6] += p1 * v2;
      o_frag[rn][7] += p1 * v3;
    }}
  }}
#endif
}}"""
  )


MONOID_BM = 32
MONOID_BN = 32
MONOID_BK = 32
MONOID_THREADS = 128  # 32 rows x 4 threads/row (4 warps / SIMD-groups)
MAX_REG_D = 128  # 32 floats/thread * 4 threads/row = 128 columns in registers (clean fallback for larger D!)

# Hardware matrix-unit geometry (4 warps / SIMD-groups, 128 threads):
# - Metal simdgroup_matrix (8x8x8): BM=32, BN=32 (8 rows/SIMD-group, 4 lanes/row, 22 KiB SMEM, Q hoisted for K<=64!)
# - CUDA wmma TF32 (16x16x8):       BM=64, BN=32 (16 rows/warp, 2 lanes/row, 37 KiB SMEM, Q hoisted for K<=64!)
MM_BM = 64
MM_BN = 32
MM_BK = 32
MM_THREADS = 128
MM_METAL_BM = 32
MM_METAL_BN = 32
MM_METAL_BK = 32


def _emit_decl_locals(em: CFamilyEmitter, stmts: list[ir.Stmt], skip_uids: set[int], out: list[str], pad: str) -> None:
  defs = defined_vars(stmts, into_parloops=True)
  for uid, v in sorted(defs.items()):
    if uid in skip_uids:
      continue
    if isinstance(v.type, BufType):
      raise Unsupported("monoidal GPU tile allocates a buffer inside a stage")
    init = "false" if v.type.kind == "b" else "0"
    out.append(f"{pad}{em.ctype(v.type)} {v.name} = {init};")


def _stage_prefers_dim0_fast(st: TileStage) -> bool:
  """True when staging ``st`` loads memory with unit stride along dim 0 rather
  than dim 1 (e.g., C-contiguous ``W[k, j]`` where ``index = (j, k)``)."""
  if len(st.index) != 2:
    return False
  idx0_uid = st.index[0].uid
  idx1_uid = st.index[1].uid
  local_defs = {t.var.uid: t.value for t in st.body if isinstance(t, ir.Assign)}

  def has_unit(e: ir.Expr, target_uid: int, depth: int = 8) -> bool:
    if depth <= 0:
      return False
    if isinstance(e, Var):
      if e.uid == target_uid:
        return True
      if e.uid in local_defs:
        return has_unit(local_defs[e.uid], target_uid, depth - 1)
      return False
    if isinstance(e, ir.Prim):
      if e.op in ("add", "sub"):
        return any(has_unit(a, target_uid, depth - 1) for a in e.args)
      if e.op == "mul" and len(e.args) == 2:
        a, b = e.args
        if isinstance(a, ir.Const) and a.value == 1:
          return has_unit(b, target_uid, depth - 1)
        if isinstance(b, ir.Const) and b.value == 1:
          return has_unit(a, target_uid, depth - 1)
    return False

  d0_unit = False
  d1_unit = False
  for expr in (st.value, *(e for s in st.body for e in ir.stmt_exprs(s))):
    for x in ir.walk_expr(expr):
      if isinstance(x, ir.Load):
        if has_unit(x.index, idx0_uid):
          d0_unit = True
        if has_unit(x.index, idx1_uid):
          d1_unit = True
  return d0_unit and not d1_unit


def _emit_stage_load_2d(
  em: CFamilyEmitter,
  st: TileStage,
  sh_name: str,
  r_size: int,
  c_size: int,
  c_stride: int,
  r0_expr: str,
  c0_expr: str,
  r_lim: str,
  c_lim: str,
  ct: str,
  idx_t: str,
  lines: list[str],
  pad: str,
  zero_lit: str,
) -> None:
  """Cooperatively load a ``r_size x c_size`` tile of ``st`` into ``sh_name[r * c_stride + c]``."""
  r_shift = r_size.bit_length() - 1
  c_shift = c_size.bit_length() - 1
  d0_fast = _stage_prefers_dim0_fast(st)
  lines.append(
    f"{pad}for ({idx_t} parakeet_l = parakeet_tid; parakeet_l < {r_size * c_size}; parakeet_l += {MONOID_THREADS}) {{"
  )
  if d0_fast:
    lines.append(f"{pad}  const {idx_t} parakeet_lc = parakeet_l >> {r_shift};")
    lines.append(f"{pad}  const {idx_t} parakeet_lr = parakeet_l & {r_size - 1};")
  else:
    lines.append(f"{pad}  const {idx_t} parakeet_lr = parakeet_l >> {c_shift};")
    lines.append(f"{pad}  const {idx_t} parakeet_lc = parakeet_l & {c_size - 1};")
  lines.append(f"{pad}  const {idx_t} {st.index[0].name} = {r0_expr} + parakeet_lr;")
  lines.append(f"{pad}  const {idx_t} {st.index[1].name} = {c0_expr} + parakeet_lc;")
  lines.append(f"{pad}  if ({st.index[0].name} < {r_lim} && {st.index[1].name} < {c_lim}) {{")
  _emit_decl_locals(em, st.body, {st.index[0].uid, st.index[1].uid}, lines, pad + "    ")
  em.block(st.body, lines, (len(pad) + 4) // 2)
  lines.append(f"{pad}    {sh_name}[parakeet_lr * {c_stride} + parakeet_lc] = ({ct})({em.expr(st.value)});")
  lines.append(f"{pad}  }} else {{")
  lines.append(f"{pad}    {sh_name}[parakeet_lr * {c_stride} + parakeet_lc] = {zero_lit};")
  lines.append(f"{pad}  }}")
  lines.append(f"{pad}}}")


def _prepare_kernel_args(
  free: list[Var],
  target: str,
  em: CFamilyEmitter,
  max_buffers: int | None,
) -> tuple[list[Var], list[Var]]:
  """Split ``free`` into ``(scalars, bufs)``, validate backend buffer limits and types,
  and sort Metal struct scalars by descending alignment."""
  is_cuda = target == "cuda"
  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  if max_buffers is not None and len(bufs) > max_buffers:
    raise Unsupported(f"it uses {len(bufs)} arrays ({target} kernels are limited to {max_buffers})")
  for v in free:
    em.ctype(v.type.elt if isinstance(v.type, BufType) else v.type)
  if not is_cuda:
    scalars = sorted(scalars, key=lambda v: -v.type.itemsize)
  return scalars, bufs


def _emit_inline_stage_args(
  em: CFamilyEmitter,
  st: TileStage,
  arg_exprs: tuple[str, ...],
  target_var: str,
  ct: str,
  lines: list[str],
  pad: str,
  *,
  declare_target: bool = True,
) -> None:
  """Evaluate an N-argument ``TileStage`` inline at ``arg_exprs`` into ``target_var``."""
  if declare_target:
    lines.append(f"{pad}{ct} {target_var};")
  lines.append(f"{pad}{{")
  for idx_v, arg_e in zip(st.index, arg_exprs, strict=True):
    lines.append(f"{pad}  const {em.ctype(idx_v.type)} {idx_v.name} = ({em.ctype(idx_v.type)})({arg_e});")
  _emit_decl_locals(em, st.body, {v.uid for v in st.index}, lines, pad + "  ")
  em.block(st.body, lines, (len(pad) + 2) // 2)
  lines.append(f"{pad}  {target_var} = ({ct})({em.expr(st.value)});")
  lines.append(f"{pad}}}")


def _emit_inline_stage_2d(
  em: CFamilyEmitter,
  st: TileStage,
  r_expr: str,
  c_expr: str,
  target_var: str,
  ct: str,
  idx_t: str,
  lines: list[str],
  pad: str,
) -> None:
  """Evaluate 2D ``TileStage`` ``st`` inline at ``(r_expr, c_expr)`` into ``target_var``."""
  _emit_inline_stage_args(em, st, (r_expr, c_expr), target_var, ct, lines, pad)


def _emit_header(
  em: CFamilyEmitter,
  target: str,
  prelude: str,
  scalars: list[Var],
  bufs: list[Var],
  need_atomic_f32: bool = False,
  *,
  emit_blk: bool = True,
  extra_prelude: str = "",
  has_work_counter: bool = False,
) -> tuple[list[str], str, str, str, str]:
  is_cuda = target == "cuda"
  idx_t = "long long" if is_cuda else "long"
  sh_qual = "__shared__" if is_cuda else "threadgroup"
  barrier = "__syncthreads();" if is_cuda else "threadgroup_barrier(mem_flags::mem_threadgroup);"
  lines: list[str] = [prelude + extra_prelude]
  if not is_cuda and need_atomic_f32:
    lines.append(
      """static inline void parakeet_atomic_add_f32(device float* addr, float val) {
  device atomic_uint* uaddr = (device atomic_uint*)addr;
  uint old_u = atomic_load_explicit(uaddr, memory_order_relaxed);
  while (true) {
    uint new_u = as_type<uint>(as_type<float>(old_u) + val);
    if (atomic_compare_exchange_weak_explicit(uaddr, &old_u, new_u, memory_order_relaxed, memory_order_relaxed)) break;
  }
}"""
    )
  if is_cuda:
    params = ["long long parakeet_total", "long long parakeet_csize"]
    params += [f"{em.ctype(v.type)} {v.name}" for v in scalars]
    params += ["int* parakeet_flag", "long long* parakeet_info"]
    params += [f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs]
    if has_work_counter:
      params.append("unsigned int* parakeet_work_ctr_arg")
    lines.append('extern "C" __global__ void parakeet_kernel(' + ",\n    ".join(params) + ") {")
    if emit_blk:
      lines.append(f"  const {idx_t} parakeet_blk = ({idx_t})blockIdx.x;")
    lines.append(f"  const {idx_t} parakeet_tid = ({idx_t})threadIdx.x;")
  else:
    lines += ["struct parakeet_args {", "  long total;", "  long csize;"]
    for v in scalars:
      lines.append(f"  {em.ctype(v.type)} {v.name};")
    lines.append("};")
    params = [
      "constant parakeet_args& parakeet_a [[buffer(0)]]",
      "device atomic_int* parakeet_flag [[buffer(1)]]",
      "device long* parakeet_info [[buffer(2)]]",
    ]
    for k, v in enumerate(bufs):
      params.append(f"device {em.ctype(v.type.elt)}* {v.name}_d [[buffer({k + 3})]]")
    params.append("uint3 parakeet_bid [[threadgroup_position_in_grid]]")
    params.append("uint3 parakeet_ltid [[thread_position_in_threadgroup]]")
    lines.append("kernel void parakeet_kernel(" + ",\n    ".join(params) + ") {")
    for v in scalars:
      lines.append(f"  const {em.ctype(v.type)} {v.name} = parakeet_a.{v.name};")
    if emit_blk:
      lines.append(f"  const {idx_t} parakeet_blk = ({idx_t})parakeet_bid.x;")
    lines.append(f"  const {idx_t} parakeet_tid = ({idx_t})parakeet_ltid.x;")
  lines.append(f"  const {idx_t} parakeet_r = parakeet_tid >> 2;")  # row in [0, 32)
  lines.append(f"  const {idx_t} parakeet_t = parakeet_tid & 3;")  # 4 lanes per row
  return lines, idx_t, sh_qual, barrier, "0LL" if is_cuda else "0L"


def _has_irregular_monoidal_work(plan: MonoidalTilePlan) -> bool:
  """Return True when Law 5 mask pruning or sparse boolean masks create uneven per-tile work."""
  return (
    plan.mask_cond is not None
    or plan.tile_false_guard is not None
    or (plan.mask_buf is not None and plan.mask_index is not None)
  )


def _has_monoidal_checks(plan: MonoidalTilePlan) -> bool:
  return any(isinstance(s, ir.Check) for st in plan.stages.values() for s in ir.walk_stmts(st.body))


def _monoidal_num_tiles_expr(em: CFamilyEmitter, plan: MonoidalTilePlan, row_dim_var: str, bm: int, idx_t: str) -> str:
  nb_r = f"(({row_dim_var} + {bm - 1}) / {bm})"
  if not plan.batch_shape:
    return nb_r
  terms = [f"({idx_t})({em.expr(d)})" for d in plan.batch_shape]
  return f"({' * '.join(terms)}) * {nb_r}"


def _emit_batch_unravel(
  em: CFamilyEmitter,
  plan: MonoidalTilePlan,
  row_dim_var: str,
  bm: int,
  idx_t: str,
  lines: list[str],
) -> None:
  """Unravel ``parakeet_blk`` into ``plan.batch_index`` and ``parakeet_blk_r`` (tile index along ``row_dim_var``)."""
  lines.append(f"  const {idx_t} parakeet_nb_r = ({row_dim_var} + {bm - 1}) / {bm};")
  lines.append(f"  const {idx_t} parakeet_blk_r = parakeet_blk % parakeet_nb_r;")
  if plan.batch_shape:
    lines.append(f"  {idx_t} parakeet_bflat = parakeet_blk / parakeet_nb_r;")
    for b_idx in range(len(plan.batch_shape) - 1, 0, -1):
      d_e = em.expr(plan.batch_shape[b_idx])
      bv = plan.batch_index[b_idx]
      lines.append(f"  const {idx_t} {bv.name} = parakeet_bflat % ({idx_t})({d_e});")
      lines.append(f"  parakeet_bflat = parakeet_bflat / ({idx_t})({d_e});")
    lines.append(f"  const {idx_t} {plan.batch_index[0].name} = parakeet_bflat;")
    # Flat batch index
    lines.append(f"  const {idx_t} parakeet_batch_id = parakeet_blk / parakeet_nb_r;")
  else:
    lines.append(f"  const {idx_t} parakeet_batch_id = 0;")


def _emit_atomic_add(is_cuda: bool, ptr_expr: str, val_expr: str, elt: ScalarType, lines: list[str], pad: str) -> None:
  if is_cuda:
    lines.append(f"{pad}atomicAdd({ptr_expr}, {val_expr});")
  else:
    if elt.name != "float32":
      raise Unsupported("Metal monoidal backward atomics require float32")
    lines.append(f"{pad}parakeet_atomic_add_f32({ptr_expr}, {val_expr});")


def _lit(val: float, elt: ScalarType, is_cuda: bool) -> str:
  if val == float("-inf"):
    return "(-INFINITY)" if not is_cuda else ("(-1e38f)" if elt.name == "float32" else "(-1e300)")
  if val == float("inf"):
    return "(INFINITY)" if not is_cuda else ("(1e38f)" if elt.name == "float32" else "(1e300)")
  s = repr(float(val))
  return s + "f" if (elt.name == "float32" and is_cuda) else s


def _exp_fn(elt: ScalarType, is_cuda: bool) -> str:
  return "expf" if (elt.name == "float32" and is_cuda) else "exp"


def _log_fn(elt: ScalarType, is_cuda: bool) -> str:
  return "logf" if (elt.name == "float32" and is_cuda) else "log"


def _max_fn(elt: ScalarType, is_cuda: bool) -> str:
  return "fmaxf" if (elt.name == "float32" and is_cuda) else "fmax"


def _min_fn(elt: ScalarType, is_cuda: bool) -> str:
  return "fminf" if (elt.name == "float32" and is_cuda) else "fmin"


def _make_monoidal_kernel_plan(
  loop: ParLoop,
  lines: list[str],
  scalars: list[Var],
  bufs: list[Var],
  em: CFamilyEmitter,
  out_bufs: dict[str, Var],
  batch_shape: tuple[ir.Expr, ...],
  row_dim: ir.Expr,
  bm: int = MONOID_BM,
  bk: int = MONOID_BK,
  threads: int = MONOID_THREADS,
  extra_tiled: dict | None = None,
) -> KernelPlan:
  """Package generated GPU source and grid metadata into a :class:`KernelPlan`."""
  written = {b.uid for b in out_bufs.values()}
  grid_shape = [*batch_shape, row_dim, ir.Const(1, ops.I)]
  shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in grid_shape]
  tiled_meta: dict = {
    "bm": bm,
    "bn": 1,
    "bk": bk,
    "tm": 1,
    "tn": 1,
    "threads": threads,
    "shape": shape_meta,
  }
  if extra_tiled:
    tiled_meta.update(extra_tiled)
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": tiled_meta},
  )


def _emit_mask_cls_lookup(
  em: CFamilyEmitter,
  plan: MonoidalTilePlan,
  bm: int,
  bn: int,
  idx_t: str,
  lines: list[str],
  pad: str = "    ",
) -> None:
  """Combine 32x32 2-bit bitwise-OR monoid mask-tile classes into ``parakeet_mcls``
  for tile ``[parakeet_i0, parakeet_i0+bm) x [parakeet_j0, parakeet_j0+bn)``.
  Bit 0 = has_true, bit 1 = has_false: (mcls & 1)==0 -> all-false, (mcls & 2)==0 -> all-true."""
  cls_buf = plan.aux_exprs["mask_tile_cls_buf"]
  ntm_e = plan.aux_exprs["mask_tile_cls_ntm"]
  ntn_e = plan.aux_exprs["mask_tile_cls_ntn"]
  assert isinstance(cls_buf, Var)
  ptr = em.data(cls_buf)
  lines.append(f"{pad}const {idx_t} parakeet_mcls_ntm = ({idx_t})({em.expr(ntm_e)});")
  lines.append(f"{pad}const {idx_t} parakeet_mcls_ntn = ({idx_t})({em.expr(ntn_e)});")
  lines.append(f"{pad}const {idx_t} parakeet_mti = parakeet_i0 >> 5;")
  lines.append(f"{pad}const {idx_t} parakeet_mtj = parakeet_j0 >> 5;")
  lines.append(f"{pad}int parakeet_mcls = {ptr}[parakeet_mti * parakeet_mcls_ntn + parakeet_mtj];")
  if bn == 64:
    lines.append(
      f"{pad}if (parakeet_mtj + 1 < parakeet_mcls_ntn) parakeet_mcls |= {ptr}[parakeet_mti * parakeet_mcls_ntn + (parakeet_mtj + 1)];"
    )
  if bm == 64:
    lines.append(f"{pad}if (parakeet_mti + 1 < parakeet_mcls_ntm) {{")
    lines.append(f"{pad}  parakeet_mcls |= {ptr}[(parakeet_mti + 1) * parakeet_mcls_ntn + parakeet_mtj];")
    if bn == 64:
      lines.append(
        f"{pad}  if (parakeet_mtj + 1 < parakeet_mcls_ntn) parakeet_mcls |= {ptr}[(parakeet_mti + 1) * parakeet_mcls_ntn + (parakeet_mtj + 1)];"
      )
    lines.append(f"{pad}}}")


def _emit_law5_tile_guards(
  em: CFamilyEmitter,
  plan: MonoidalTilePlan,
  idx_t: str,
  zero_lit: str,
  skip_eps: str,
  is_neg_inf_fill: bool,
  has_mask_buf: bool,
  barrier: str,
  lines: list[str],
) -> None:
  """Emit Law 5 symbolic tile-interval guards and boolean-mask ballot tile skips."""
  has_mask_cls = has_mask_buf and "mask_tile_cls_buf" in plan.aux_exprs
  if plan.tile_false_guard is not None and plan.tile_origin_vars is not None:
    i0_v, j0_v = plan.tile_origin_vars
    lines.append(f"    const {idx_t} {i0_v.name} = parakeet_i0;")
    lines.append(f"    const {idx_t} {j0_v.name} = parakeet_j0;")
    if is_neg_inf_fill:
      lines.append(f"    if ({em.expr(plan.tile_false_guard)}) continue;")
    else:
      lines.append(f"    if ({em.expr(plan.tile_false_guard)}) {{")
      lines.append("      int parakeet_can_skip = 1;")
      lines.append(f"      for ({idx_t} parakeet_ri = 0; parakeet_ri < {MONOID_BM}; ++parakeet_ri) {{")
      lines.append(
        f"        if (parakeet_i0 + parakeet_ri < parakeet_M && !(parakeet_sh_l[parakeet_ri] > {zero_lit} && parakeet_sh_m[parakeet_ri] > parakeet_mfill + {skip_eps})) {{ parakeet_can_skip = 0; break; }}"
      )
      lines.append("      }")
      lines.append("      if (parakeet_can_skip) continue;")
      lines.append("    }")
  if has_mask_cls:
    _emit_mask_cls_lookup(em, plan, MONOID_BM, MONOID_BN, idx_t, lines)
    lines.append("    const bool parakeet_tile_all_true = ((parakeet_mcls & 2u) == 0u);")
  elif plan.tile_true_guard is not None and plan.tile_origin_vars is not None:
    i0_v, j0_v = plan.tile_origin_vars
    if plan.tile_false_guard is None:
      lines.append(f"    const {idx_t} {i0_v.name} = parakeet_i0;")
      lines.append(f"    const {idx_t} {j0_v.name} = parakeet_j0;")
    lines.append(f"    const bool parakeet_tile_all_true = ({em.expr(plan.tile_true_guard)});")
  else:
    lines.append("    const bool parakeet_tile_all_true = false;")

  if has_mask_buf:
    assert plan.mask_index_vars is not None and plan.mask_buf is not None and plan.mask_index is not None
    mi_v, mj_v = plan.mask_index_vars
    if has_mask_cls:
      lines.append("    if ((parakeet_mcls & 1u) == 0u) {")
      if is_neg_inf_fill:
        lines.append("      if (parakeet_all_valid) continue;")
      else:
        lines.append("      if (parakeet_all_valid) {")
        lines.append("        int parakeet_can_skip = 1;")
        lines.append(f"        for ({idx_t} parakeet_ri = 0; parakeet_ri < {MONOID_BM}; ++parakeet_ri) {{")
        lines.append(
          f"          if (parakeet_i0 + parakeet_ri < parakeet_M && !(parakeet_sh_l[parakeet_ri] > {zero_lit} && parakeet_sh_m[parakeet_ri] > parakeet_mfill + {skip_eps})) {{ parakeet_can_skip = 0; break; }}"
        )
        lines.append("        }")
        lines.append("        if (parakeet_can_skip) continue;")
        lines.append("      }")
      lines.append(
        f"      for ({idx_t} parakeet_ml = parakeet_tid; parakeet_ml < {MONOID_BM * MONOID_BN}; parakeet_ml += {MONOID_THREADS}) parakeet_sh_mask[parakeet_ml] = 0;"
      )
      lines.append(f"      {barrier}")
      lines.append("    } else if (parakeet_tile_all_true) {")
      lines.append("      if (parakeet_tid == 0 && !parakeet_all_valid) parakeet_all_valid = 1;")
      lines.append("    } else {")
    lines.append("    if (parakeet_tid == 0) parakeet_any_mask = 0;")
    lines.append(f"    {barrier}")
    lines.append(
      f"    for ({idx_t} parakeet_ml = parakeet_tid; parakeet_ml < {MONOID_BM * MONOID_BN}; parakeet_ml += {MONOID_THREADS}) {{"
    )
    lines.append(f"      const {idx_t} parakeet_mr = parakeet_ml >> 5;")
    lines.append(f"      const {idx_t} parakeet_mc = parakeet_ml & 31;")
    lines.append(f"      const {idx_t} {mi_v.name} = parakeet_i0 + parakeet_mr;")
    lines.append(f"      const {idx_t} {mj_v.name} = parakeet_j0 + parakeet_mc;")
    lines.append("      unsigned char parakeet_mv = 0;")
    lines.append(f"      if ({mi_v.name} < parakeet_M && {mj_v.name} < parakeet_N) {{")
    lines.append(f"        parakeet_mv = {em.data(plan.mask_buf)}[{em.expr(plan.mask_index)}] ? 1 : 0;")
    lines.append("        if (parakeet_mv) { parakeet_any_mask = 1; parakeet_row_valid[parakeet_mr] = 1; }")
    lines.append("      }")
    lines.append("      parakeet_sh_mask[parakeet_ml] = parakeet_mv;")
    lines.append("    }")
    lines.append(f"    {barrier}")
    if is_neg_inf_fill:
      lines.append("    if (parakeet_any_mask == 0 && parakeet_all_valid) continue;")
    else:
      lines.append("    if (parakeet_any_mask == 0 && parakeet_all_valid) {")
      lines.append("      int parakeet_can_skip = 1;")
      lines.append(f"      for ({idx_t} parakeet_ri = 0; parakeet_ri < {MONOID_BM}; ++parakeet_ri) {{")
      lines.append(
        f"        if (parakeet_i0 + parakeet_ri < parakeet_M && !(parakeet_sh_l[parakeet_ri] > {zero_lit} && parakeet_sh_m[parakeet_ri] > parakeet_mfill + {skip_eps})) {{ parakeet_can_skip = 0; break; }}"
      )
      lines.append("      }")
      lines.append("      if (parakeet_can_skip) continue;")
      lines.append("    }")
    lines.append("    if (parakeet_tid == 0 && !parakeet_all_valid) {")
    lines.append("      int parakeet_av = 1;")
    lines.append(f"      for ({idx_t} parakeet_ri = 0; parakeet_ri < {MONOID_BM}; ++parakeet_ri) {{")
    lines.append(
      "        if (parakeet_i0 + parakeet_ri < parakeet_M && !parakeet_row_valid[parakeet_ri]) { parakeet_av = 0; break; }"
    )
    lines.append("      }")
    lines.append("      parakeet_all_valid = parakeet_av;")
    lines.append("    }")
    if has_mask_cls:
      lines.append("    }")


def _emit_score_inner_step(
  em: CFamilyEmitter,
  plan: MonoidalTilePlan,
  stride: int,
  k_global_expr: str,
  ct: str,
  fmax: str,
  fmin: str,
  lines: list[str],
  pad: str,
) -> None:
  """Emit one K-step accumulation into ``parakeet_dot`` from ``parakeet_sh_a`` and ``parakeet_sh_b``."""
  if plan.score_op == "sqdist":
    lines.append(
      f"{pad}{ct} parakeet_df = parakeet_sh_a[parakeet_r * {stride} + parakeet_kk] - parakeet_sh_b[parakeet_jc * {stride} + parakeet_kk];"
    )
    lines.append(f"{pad}parakeet_dot += parakeet_df * parakeet_df;")
  elif plan.score_op == "dot":
    lines.append(
      f"{pad}parakeet_dot += parakeet_sh_a[parakeet_r * {stride} + parakeet_kk] * parakeet_sh_b[parakeet_jc * {stride} + parakeet_kk];"
    )
  else:
    elem_st = plan.stages["score_elem"]
    _emit_inline_stage_args(
      em,
      elem_st,
      (
        f"parakeet_sh_a[parakeet_r * {stride} + parakeet_kk]",
        f"parakeet_sh_b[parakeet_jc * {stride} + parakeet_kk]",
        k_global_expr,
      ),
      "parakeet_ev",
      ct,
      lines,
      pad,
    )
    op_c = plan.aux_exprs.get("score_reduce_op")
    op_code = int(op_c.value) if isinstance(op_c, ir.Const) else 0
    if op_code == 1:
      lines.append(f"{pad}parakeet_dot = {fmax}(parakeet_dot, parakeet_ev);")
    elif op_code == 2:
      lines.append(f"{pad}parakeet_dot = {fmin}(parakeet_dot, parakeet_ev);")
    elif op_code == 3:
      lines.append(f"{pad}parakeet_dot *= parakeet_ev;")
    else:
      lines.append(f"{pad}parakeet_dot += parakeet_ev;")


def _emit_score_tile_eval(
  em: CFamilyEmitter,
  plan: MonoidalTilePlan,
  q_key: str,
  k_key: str,
  j_lim: str,
  ct: str,
  idx_t: str,
  zero_lit: str,
  fmax: str,
  fmin: str,
  barrier: str,
  k_pad: int,
  q_fast_pad: int,
  has_hoisted_q: bool,
  lines: list[str],
) -> None:
  """Compute the ``32 x 32`` tile scores into each thread's 8-element ``parakeet_s_acc`` array.

  Supports:
  * Factored SMEM-tiled contractions (``"dot"``, ``"sqdist"``, and general
    ``"score_elem"`` with ``add``/``max``/``min``/``mul`` feature reductions).
  * Arbitrary unfactored pairwise score stages (``stages["score"]``).
  """
  init_e = plan.aux_exprs.get("score_reduce_init")
  acc_init = f"({ct})({em.expr(init_e)})" if init_e is not None else zero_lit
  lines.append(f"    {ct} parakeet_s_acc[8];")
  if "score" in plan.stages and q_key not in plan.stages:
    # General unfactored pairwise score stage evaluated inline per (gi, gj)
    score_st = plan.stages["score"]
    lines.append("    for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
    lines.append(f"      const {idx_t} parakeet_jc = parakeet_c * 4 + parakeet_t;")
    lines.append(f"      const {idx_t} parakeet_gj = parakeet_j0 + parakeet_jc;")
    lines.append(f"      {ct} parakeet_sv_in = {zero_lit};")
    lines.append(f"      if (parakeet_gi < parakeet_M && parakeet_gj < {j_lim}) {{")
    _emit_inline_stage_args(
      em, score_st, ("parakeet_gi", "parakeet_gj"), "parakeet_sv_in", ct, lines, "        ", declare_target=False
    )
    lines.append("      }")
    lines.append("      parakeet_s_acc[parakeet_c] = parakeet_sv_in;")
    lines.append("    }")
    return

  guard_general = plan.score_op == "general"
  lines.append(f"    for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) parakeet_s_acc[parakeet_c] = {acc_init};")
  if has_hoisted_q:
    lines.append("    if (parakeet_q_hoisted) {")
    _emit_stage_load_2d(
      em,
      plan.stages[k_key],
      "parakeet_sh_b",
      MONOID_BN,
      64,
      q_fast_pad,
      "parakeet_j0",
      "0",
      j_lim,
      "parakeet_K",
      ct,
      idx_t,
      lines,
      "      ",
      zero_lit,
    )
    lines.append(f"      {barrier}")
    # Keep all eight independent scores live. Each feature of this query
    # is shared by the eight updates, in the original order for each score.
    lines.append(f"      for ({idx_t} parakeet_kk = 0; parakeet_kk < parakeet_K; ++parakeet_kk) {{")
    lines.append("        #pragma unroll")
    lines.append("        for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
    lines.append(f"          const {idx_t} parakeet_jc = parakeet_c * 4 + parakeet_t;")
    if guard_general:
      lines.append(f"          if (parakeet_gi < parakeet_M && (parakeet_j0 + parakeet_jc) < {j_lim}) {{")
    lines.append(f"          {ct} parakeet_dot = parakeet_s_acc[parakeet_c];")
    _emit_score_inner_step(em, plan, q_fast_pad, "parakeet_kk", ct, fmax, fmin, lines, "          ")
    lines.append("          parakeet_s_acc[parakeet_c] = parakeet_dot;")
    if guard_general:
      lines.append("          }")
    lines.append("        }")
    lines.append("      }")
    lines.append(f"      {barrier}")
    lines.append("    } else {")
    pad_k = "      "
  else:
    pad_k = "    "

  lines.append(f"{pad_k}for ({idx_t} parakeet_k0 = 0; parakeet_k0 < parakeet_K; parakeet_k0 += {MONOID_BK}) {{")
  _emit_stage_load_2d(
    em,
    plan.stages[q_key],
    "parakeet_sh_a",
    MONOID_BM,
    MONOID_BK,
    k_pad,
    "parakeet_i0",
    "parakeet_k0",
    "parakeet_M",
    "parakeet_K",
    ct,
    idx_t,
    lines,
    pad_k + "  ",
    zero_lit,
  )
  _emit_stage_load_2d(
    em,
    plan.stages[k_key],
    "parakeet_sh_b",
    MONOID_BN,
    MONOID_BK,
    k_pad,
    "parakeet_j0",
    "parakeet_k0",
    j_lim,
    "parakeet_K",
    ct,
    idx_t,
    lines,
    pad_k + "  ",
    zero_lit,
  )
  lines.append(f"{pad_k}  {barrier}")
  lines.append(
    f"{pad_k}  const {idx_t} parakeet_klen = parakeet_K - parakeet_k0 < {MONOID_BK} ? parakeet_K - parakeet_k0 : {MONOID_BK};"
  )
  lines.append(f"{pad_k}  for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {{")
  lines.append(f"{pad_k}    const {idx_t} parakeet_jc = parakeet_c * 4 + parakeet_t;")
  if guard_general:
    lines.append(f"{pad_k}    if (parakeet_gi < parakeet_M && (parakeet_j0 + parakeet_jc) < {j_lim}) {{")
    lines.append(f"{pad_k}      {ct} parakeet_dot = parakeet_s_acc[parakeet_c];")
    lines.append(f"{pad_k}      for ({idx_t} parakeet_kk = 0; parakeet_kk < parakeet_klen; ++parakeet_kk) {{")
    _emit_score_inner_step(em, plan, k_pad, "parakeet_k0 + parakeet_kk", ct, fmax, fmin, lines, pad_k + "        ")
    lines.append(f"{pad_k}      }}")
    lines.append(f"{pad_k}      parakeet_s_acc[parakeet_c] = parakeet_dot;")
    lines.append(f"{pad_k}    }}")
  else:
    lines.append(f"{pad_k}    {ct} parakeet_dot = parakeet_s_acc[parakeet_c];")
    lines.append(f"{pad_k}    for ({idx_t} parakeet_kk = 0; parakeet_kk < parakeet_klen; ++parakeet_kk) {{")
    _emit_score_inner_step(em, plan, k_pad, "parakeet_k0 + parakeet_kk", ct, fmax, fmin, lines, pad_k + "      ")
    lines.append(f"{pad_k}    }}")
    lines.append(f"{pad_k}    parakeet_s_acc[parakeet_c] = parakeet_dot;")
  lines.append(f"{pad_k}  }}")
  lines.append(f"{pad_k}  {barrier}")
  lines.append(f"{pad_k}}}")
  if has_hoisted_q:
    lines.append("    }")


def _emit_score_post_and_mask(
  em: CFamilyEmitter,
  plan: MonoidalTilePlan,
  ct: str,
  idx_t: str,
  zero_lit: str,
  has_ipa: bool,
  has_bias: bool,
  has_mask_buf: bool,
  has_mask_cond: bool,
  lines: list[str],
  pad: str,
) -> None:
  """Apply ``score_scale``, ``score_post``, IPA 3D distance bias, additive ``bias``, and masks to ``parakeet_sv``."""
  if plan.score_scale is not None:
    lines.append(f"{pad}parakeet_sv *= parakeet_scale;")
  if "score_post" in plan.stages:
    _emit_inline_stage_args(
      em,
      plan.stages["score_post"],
      ("parakeet_sv", "parakeet_gi", "parakeet_gj"),
      "parakeet_sv",
      ct,
      lines,
      pad,
      declare_target=False,
    )
  if has_ipa:
    lines.append(f"{pad}{ct} parakeet_sq = {zero_lit};")
    lines.append(f"{pad}for ({idx_t} parakeet_cc = 0; parakeet_cc < parakeet_C; ++parakeet_cc) {{")
    _emit_inline_stage_2d(
      em, plan.stages["xq"], "parakeet_gi", "parakeet_cc", "parakeet_xqv", ct, idx_t, lines, pad + "  "
    )
    _emit_inline_stage_2d(
      em, plan.stages["xk"], "parakeet_gj", "parakeet_cc", "parakeet_xkv", ct, idx_t, lines, pad + "  "
    )
    lines.append(f"{pad}  const {ct} parakeet_df = parakeet_xqv - parakeet_xkv;")
    lines.append(f"{pad}  parakeet_sq += parakeet_df * parakeet_df;")
    lines.append(f"{pad}}}")
    lines.append(f"{pad}parakeet_sv -= parakeet_ipa_gamma * parakeet_sq;")
  if has_bias:
    _emit_inline_stage_2d(em, plan.stages["bias"], "parakeet_gi", "parakeet_gj", "parakeet_bv", ct, idx_t, lines, pad)
    lines.append(f"{pad}parakeet_sv += parakeet_bv;")
  if has_mask_buf:
    lines.append(
      f"{pad}if (!parakeet_tile_all_true && !parakeet_sh_mask[parakeet_r * 32 + parakeet_jc]) parakeet_sv = parakeet_mfill;"
    )
  elif has_mask_cond:
    assert plan.mask_index_vars is not None and plan.mask_cond is not None
    mi_v, mj_v = plan.mask_index_vars
    lines.append(f"{pad}if (!parakeet_tile_all_true) {{")
    lines.append(f"{pad}  const {idx_t} {mi_v.name} = parakeet_gi;")
    lines.append(f"{pad}  const {idx_t} {mj_v.name} = parakeet_gj;")
    lines.append(f"{pad}  if (!({em.expr(plan.mask_cond)})) parakeet_sv = parakeet_mfill;")
    lines.append(f"{pad}}}")


def _emit_online_row_monoid_update(
  em: CFamilyEmitter,
  plan: MonoidalTilePlan,
  ct: str,
  idx_t: str,
  zero_lit: str,
  expf: str,
  fmax: str,
  s_pad: int,
  j_start_expr: str,
  j_lim: str,
  barrier: str,
  lines: list[str],
  *,
  store_p_to_sh_s: bool,
  emit_alpha: bool,
) -> None:
  """Reduce the 4-lane/row local max into ``parakeet_sh_m``, update ``parakeet_sh_l``
  (optionally weighted via ``stages["weight"]``), and optionally materialize ``P_tile``
  and ``parakeet_sh_alpha`` for ``O = alpha * O + P_tile @ V_tile``."""
  lines.append("    parakeet_sh_red[parakeet_r * 4 + parakeet_t] = parakeet_lmax;")
  lines.append(f"    {barrier}")
  lines.append("    if (parakeet_t == 0 && parakeet_gi < parakeet_M) {")
  lines.append(
    f"      {ct} parakeet_tm = {fmax}({fmax}(parakeet_sh_red[parakeet_r*4], parakeet_sh_red[parakeet_r*4+1]), {fmax}(parakeet_sh_red[parakeet_r*4+2], parakeet_sh_red[parakeet_r*4+3]));"
  )
  lines.append(f"      if (parakeet_j0 == {j_start_expr}) {{")
  lines.append("        parakeet_sh_m[parakeet_r] = parakeet_tm;")
  if emit_alpha:
    lines.append(f"        parakeet_sh_alpha[parakeet_r] = {zero_lit};")
  lines.append("      } else {")
  lines.append(f"        {ct} parakeet_mold = parakeet_sh_m[parakeet_r];")
  lines.append(f"        {ct} parakeet_mnew = {fmax}(parakeet_mold, parakeet_tm);")
  lines.append("        parakeet_sh_m[parakeet_r] = parakeet_mnew;")
  if emit_alpha:
    lines.append(f"        parakeet_sh_alpha[parakeet_r] = {expf}(parakeet_mold - parakeet_mnew);")
  else:
    lines.append(f"        parakeet_sh_l[parakeet_r] *= {expf}(parakeet_mold - parakeet_mnew);")
  lines.append("      }")
  lines.append("    }")
  lines.append(f"    {barrier}")

  lines.append(f"    const {ct} parakeet_mcur = parakeet_sh_m[parakeet_r];")
  if emit_alpha:
    lines.append(f"    const {ct} parakeet_al = parakeet_sh_alpha[parakeet_r];")
  lines.append(f"    {ct} parakeet_lsum = {zero_lit};")
  has_weight = "weight" in plan.stages
  lines.append("    for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
  lines.append(f"      const {idx_t} parakeet_jc = parakeet_c * 4 + parakeet_t;")
  lines.append(f"      const {idx_t} parakeet_gj = parakeet_j0 + parakeet_jc;")
  if store_p_to_sh_s:
    lines.append(f"      {ct} parakeet_pv = {zero_lit};")
  lines.append(f"      if (parakeet_gi < parakeet_M && parakeet_gj < {j_lim}) {{")
  exp_expr = f"{expf}(parakeet_sh_s[parakeet_r * {s_pad} + parakeet_jc] - parakeet_mcur)"
  if has_weight:
    _emit_inline_stage_2d(
      em, plan.stages["weight"], "parakeet_gi", "parakeet_gj", "parakeet_wv", ct, idx_t, lines, "        "
    )
    if store_p_to_sh_s:
      lines.append(f"        parakeet_pv = parakeet_wv * {exp_expr};")
      lines.append("        parakeet_lsum += parakeet_pv;")
    else:
      lines.append(f"        parakeet_lsum += parakeet_wv * {exp_expr};")
  else:
    if store_p_to_sh_s:
      lines.append(f"        parakeet_pv = {exp_expr};")
      lines.append("        parakeet_lsum += parakeet_pv;")
    else:
      lines.append(f"        parakeet_lsum += {exp_expr};")
  lines.append("      }")
  if store_p_to_sh_s:
    lines.append(f"      parakeet_sh_s[parakeet_r * {s_pad} + parakeet_jc] = parakeet_pv;")
  lines.append("    }")
  lines.append("    parakeet_sh_red[parakeet_r * 4 + parakeet_t] = parakeet_lsum;")
  lines.append(f"    {barrier}")
  lines.append("    if (parakeet_t == 0 && parakeet_gi < parakeet_M) {")
  sum4 = "(parakeet_sh_red[parakeet_r*4] + parakeet_sh_red[parakeet_r*4+1] + parakeet_sh_red[parakeet_r*4+2] + parakeet_sh_red[parakeet_r*4+3])"
  if emit_alpha:
    lines.append(f"      parakeet_sh_l[parakeet_r] = parakeet_sh_l[parakeet_r] * parakeet_al + {sum4};")
  else:
    lines.append(f"      parakeet_sh_l[parakeet_r] += {sum4};")
  lines.append("    }")


def _plan_tma_cluster_for_monoidal(
  plan: MonoidalTilePlan,
  profile: TargetProfile | None,
  bm: int,
  threads: int,
  stage_checks: list[tuple[TileStage, tuple[Var, list[ir.Stmt], ir.Expr] | None, int, int, int]],
) -> tuple[ClusterPlan, WarpRolePlan, bool] | None:
  """Derive ``(ClusterPlan, WarpRolePlan, uses_tma)`` for SM90+/SM100+ monoidal GPU kernels.

  Returns ``None`` on pre-Hopper / Metal / CPU targets so SM80 behavior is
  untouched. On TMA targets, clusters query CTAs along M (``(2, 1)``) so K/V or
  vocab W tiles are TMA-multicast across paired query blocks, falling back
  cleanly when any stage has a fused prologue.
  """
  if profile is None or profile.kind != "cuda" or profile.async_copy_kind != "tma":
    return None
  tiles_m = max(1, (int(plan.m_dim.value) + bm - 1) // bm) if isinstance(plan.m_dim, ir.Const) else None
  tma_ok = bool(stage_checks) and all(
    stage_supports_tma(
      st,
      uload,
      tma_swizzle_for_bytes(fdim * ebytes),
      box_shape=(fdim, sdim),
      smem_elem_bytes=ebytes,
    )
    for st, uload, fdim, sdim, ebytes in stage_checks
  )
  if not tma_ok:
    return ClusterPlan(1, 1), choose_warp_role_plan(None, default_threads=threads), False
  cplan = choose_cluster_plan(profile, tiles_m=tiles_m, tiles_n=1, allow_2d=False)
  wroles = choose_warp_role_plan(
    profile,
    default_threads=threads,
    compute_warpgroups=max(1, (int(threads) // 32) // 4),
    allow_tmem=False,
  )
  return cplan, wroles, True


def _emit_flash_ws_tma_kv_kernel(
  loop: ParLoop,
  plan: MonoidalTilePlan,
  free: list[Var],
  em: CFamilyEmitter,
  prelude: str,
  max_buffers: int | None,
  profile: TargetProfile,
  bm: int,
  bn: int,
  bk: int,
  cplan: ClusterPlan,
  wroles: WarpRolePlan,
  k_unit: tuple[Var, list[ir.Stmt], ir.Expr],
  v_unit: tuple[Var, list[ir.Stmt], ir.Expr],
) -> KernelPlan | None:
  """Emit an SM90+/SM100+ warp-specialized TMA KV-streaming FlashAttention kernel.

  Supports full arbitrary ``K`` and ``D`` without truncation: the leading
  ``bk_tma`` columns of ``K`` and ``bd_tma`` columns of ``V`` stream through
  TMA shared memory across all ``j0`` tiles, while any dynamic tail ``k >= bk_tma``
  or ``d >= bd_tma`` is evaluated accurately inline so outputs are never truncated.
  """
  if (
    plan.elt != Float32
    or plan.score_op != "dot"
    or plan.batch_shape
    or plan.split_k
    or plan.mask_buf is not None
    or plan.mask_cond is not None
    or "o" not in plan.out_bufs
    or not set(plan.out_bufs.keys()).issubset({"o", "m", "l"})
    or not set(plan.aux_exprs.keys()).issubset({"causal", "j_start", "j_end"})
    or wroles.uses_tmem
  ):
    return None

  comp_base = wroles.compute_warp_range[0] * 32
  comp_threads = wroles.compute_warps * 32
  if comp_threads < bm:
    return None
  d_per_row = max(1, comp_threads // bm)
  d_cap = min(64, max(16, d_per_row * 32))
  k_box = min(64, max(16, bk))
  d_box = min(64, max(16, d_cap))

  scalars, bufs = _prepare_kernel_args(free, "cuda", em, max_buffers)
  k_d0_fast = _stage_prefers_dim0_fast(plan.stages["k"])
  v_d0_fast = _stage_prefers_dim0_fast(plan.stages["v"])
  k_tma_op = extract_tma_2d_operand_meta(
    plan.stages["k"],
    k_unit,
    bufs,
    scalars,
    param_name="parakeet_tmap_k",
    box_fast=bn if k_d0_fast else k_box,
    box_slow=k_box if k_d0_fast else bn,
    elem_dtype=plan.elt,
    swizzle_mode="none",
    d0_fast=k_d0_fast,
  )
  v_tma_op = extract_tma_2d_operand_meta(
    plan.stages["v"],
    v_unit,
    bufs,
    scalars,
    param_name="parakeet_tmap_v",
    box_fast=bn if v_d0_fast else d_box,
    box_slow=d_box if v_d0_fast else bn,
    elem_dtype=plan.elt,
    swizzle_mode="none",
    d0_fast=v_d0_fast,
  )
  if k_tma_op is None or v_tma_op is None:
    return None
  elem_bytes = (plan.elt.bits + 7) // 8
  k_tile_elems = bn * k_box
  v_tile_elems = bn * d_box
  in_stage_bytes = (k_tile_elems + v_tile_elems) * elem_bytes
  budget = choose_pipeline_budget(
    profile,
    in_stage_bytes,
    meta_bytes=2048,
    target_ctas_per_sm=1,
    allow_dynamic_smem=True,
  )
  n_stages = max(2, budget.in_stages)
  dynamic_smem_bytes = n_stages * (k_tile_elems + v_tile_elems) * elem_bytes
  d_iters = (d_box + d_per_row - 1) // d_per_row

  ct = em.ctype(plan.elt)
  zero_lit = "0.0f"
  neg_inf = "((float)(-INFINITY))"
  idx_t = "long long"
  params = ["long long parakeet_total", "long long parakeet_csize"]
  params += [f"{em.ctype(v.type)} {v.name}" for v in scalars]
  params += ["int* parakeet_flag", "long long* parakeet_info"]
  params += [f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs]
  params += ["const void* parakeet_tmap_k", "const void* parakeet_tmap_v"]

  lines: list[str] = [prelude, 'extern "C" __global__ void parakeet_kernel(' + ",\n    ".join(params) + ") {"]
  lines.append(
    f"  const {idx_t} parakeet_blk = ((({idx_t})blockIdx.z * ({idx_t})gridDim.y + ({idx_t})blockIdx.y) * ({idx_t})gridDim.x) + ({idx_t})blockIdx.x;"
  )
  lines.append(f"  const {idx_t} parakeet_tid = ({idx_t})threadIdx.x;")
  lines.append(f"  const {idx_t} parakeet_M = ({idx_t})({em.expr(plan.m_dim)});")
  lines.append(f"  const {idx_t} parakeet_N = ({idx_t})({em.expr(plan.n_dim)});")
  lines.append(f"  const {idx_t} parakeet_K = ({idx_t})({em.expr(plan.k_dim)});")
  assert plan.d_dim is not None
  lines.append(f"  const {idx_t} parakeet_D = ({idx_t})({em.expr(plan.d_dim)});")
  _emit_batch_unravel(em, plan, "parakeet_M", bm, idx_t, lines)
  lines.append(f"  const {idx_t} parakeet_i0 = parakeet_blk_r * {bm};")
  if "j_start" in plan.aux_exprs and "j_end" in plan.aux_exprs:
    lines.append(f"  const {idx_t} parakeet_j_start = ({idx_t})({em.expr(plan.aux_exprs['j_start'])});")
    lines.append(f"  const {idx_t} parakeet_j_end = ({idx_t})({em.expr(plan.aux_exprs['j_end'])});")
  else:
    lines.append(f"  const {idx_t} parakeet_j_start = 0;")
    lines.append(f"  const {idx_t} parakeet_j_end = parakeet_N;")
  if plan.score_scale is not None:
    lines.append(f"  const {ct} parakeet_scale = ({ct})({em.expr(plan.score_scale)});")

  lines.append("  PARAKEET_EXTERN_SMEM_ALIGNED(parakeet_dyn_smem, 128);")
  lines.append(f"  {ct}* parakeet_sh_k = ({ct}*)parakeet_dyn_smem;")
  lines.append(f"  {ct}* parakeet_sh_v = parakeet_sh_k + {n_stages * k_tile_elems};")
  # Per-thread register-resident online softmax accumulators covering ALL d in [0, D)
  lines.append(f"  const {idx_t} parakeet_ctid = (parakeet_tid >= {comp_base}) ? (parakeet_tid - {comp_base}) : 0;")
  lines.append(f"  const {idx_t} parakeet_row_local = parakeet_ctid / {d_per_row};")
  lines.append(f"  const {idx_t} parakeet_d_lane = parakeet_ctid % {d_per_row};")
  lines.append(f"  const {idx_t} parakeet_gi = parakeet_i0 + parakeet_row_local;")
  lines.append(f"  {ct} parakeet_reg_m = {neg_inf};")
  lines.append(f"  {ct} parakeet_reg_l = {zero_lit};")
  lines.append(f"  {ct} parakeet_reg_o[{d_iters}];")
  lines.append("  #pragma unroll")
  lines.append(
    f"  for (int parakeet_di = 0; parakeet_di < {d_iters}; ++parakeet_di) parakeet_reg_o[parakeet_di] = {zero_lit};"
  )

  kv_operands = (
    TmaStageOperand(
      name="k",
      tmap_param="parakeet_tmap_k",
      smem_stage_expr=lambda stg: f"(void*)&parakeet_sh_k[({stg}) * {k_tile_elems}]",
      coord0_expr=(lambda j: j) if k_d0_fast else (lambda _j: "0"),
      coord1_expr=(lambda _j: "0") if k_d0_fast else (lambda j: j),
      stage_bytes=k_tile_elems * elem_bytes,
      side="col",
    ),
    TmaStageOperand(
      name="v",
      tmap_param="parakeet_tmap_v",
      smem_stage_expr=lambda stg: f"(void*)&parakeet_sh_v[({stg}) * {v_tile_elems}]",
      coord0_expr=(lambda j: j) if v_d0_fast else (lambda _j: "0"),
      coord1_expr=(lambda _j: "0") if v_d0_fast else (lambda j: j),
      stage_bytes=v_tile_elems * elem_bytes,
      side="col",
    ),
  )

  o_buf = plan.out_bufs["o"]
  q_st = plan.stages["q"]
  k_st = plan.stages["k"]
  v_st = plan.stages["v"]
  is_causal = bool(plan.aux_exprs.get("causal", False))

  def _emit_kv_compute(stg_var: str, j_var: str, pad_c: str) -> None:
    lines.append(f"{pad_c}const {ct}* parakeet_k_tile = &parakeet_sh_k[({stg_var}) * {k_tile_elems}];")
    lines.append(f"{pad_c}const {ct}* parakeet_v_tile = &parakeet_sh_v[({stg_var}) * {v_tile_elems}];")
    lines.append(f"{pad_c}if (parakeet_row_local < {bm} && parakeet_gi < parakeet_M) {{")
    lines.append(f"{pad_c}  const {idx_t} parakeet_klen = (parakeet_K < {k_box}) ? parakeet_K : {k_box};")
    lines.append(
      f"{pad_c}  const {idx_t} parakeet_jlen = (({j_var} + {bn}) <= parakeet_j_end) ? {bn} : (parakeet_j_end - {j_var});"
    )
    lines.append(f"{pad_c}  for ({idx_t} parakeet_jj = 0; parakeet_jj < parakeet_jlen; ++parakeet_jj) {{")
    lines.append(f"{pad_c}    const {idx_t} parakeet_gj = {j_var} + parakeet_jj;")
    if is_causal:
      lines.append(f"{pad_c}    if (parakeet_gj > parakeet_gi) continue;")
    lines.append(f"{pad_c}    {ct} parakeet_score = {zero_lit};")
    lines.append(f"{pad_c}    for ({idx_t} parakeet_kk = 0; parakeet_kk < parakeet_klen; ++parakeet_kk) {{")
    _emit_inline_stage_2d(em, q_st, "parakeet_gi", "parakeet_kk", "parakeet_qv", ct, idx_t, lines, pad_c + "      ")
    k_idx_expr = f"parakeet_kk * {bn} + parakeet_jj" if k_d0_fast else f"parakeet_jj * {k_box} + parakeet_kk"
    lines.append(f"{pad_c}      parakeet_score += parakeet_qv * parakeet_k_tile[{k_idx_expr}];")
    lines.append(f"{pad_c}    }}")
    # Tail K > k_box evaluated inline so K is never silently truncated
    lines.append(f"{pad_c}    for ({idx_t} parakeet_kk = {k_box}; parakeet_kk < parakeet_K; ++parakeet_kk) {{")
    _emit_inline_stage_2d(em, q_st, "parakeet_gi", "parakeet_kk", "parakeet_qv", ct, idx_t, lines, pad_c + "      ")
    _emit_inline_stage_2d(em, k_st, "parakeet_gj", "parakeet_kk", "parakeet_kv", ct, idx_t, lines, pad_c + "      ")
    lines.append(f"{pad_c}      parakeet_score += parakeet_qv * parakeet_kv;")
    lines.append(f"{pad_c}    }}")
    if plan.score_scale is not None:
      lines.append(f"{pad_c}    parakeet_score *= parakeet_scale;")
    lines.append(f"{pad_c}    const {ct} parakeet_m_new = fmaxf(parakeet_reg_m, parakeet_score);")
    lines.append(
      f"{pad_c}    const {ct} parakeet_alpha = (parakeet_reg_m == {neg_inf}) ? {zero_lit} : expf(parakeet_reg_m - parakeet_m_new);"
    )
    lines.append(f"{pad_c}    const {ct} parakeet_p = expf(parakeet_score - parakeet_m_new);")
    lines.append(f"{pad_c}    #pragma unroll")
    lines.append(f"{pad_c}    for (int parakeet_di = 0; parakeet_di < {d_iters}; ++parakeet_di) {{")
    lines.append(f"{pad_c}      const {idx_t} parakeet_dd = parakeet_d_lane + ({idx_t})parakeet_di * {d_per_row};")
    lines.append(f"{pad_c}      if (parakeet_dd < parakeet_D && parakeet_dd < {d_box}) {{")
    v_idx_expr = f"parakeet_dd * {bn} + parakeet_jj" if v_d0_fast else f"parakeet_jj * {d_box} + parakeet_dd"
    lines.append(
      f"{pad_c}        parakeet_reg_o[parakeet_di] = parakeet_reg_o[parakeet_di] * parakeet_alpha + parakeet_p * parakeet_v_tile[{v_idx_expr}];"
    )
    lines.append(f"{pad_c}      }}")
    lines.append(f"{pad_c}    }}")
    lines.append(f"{pad_c}    parakeet_reg_l = parakeet_reg_l * parakeet_alpha + parakeet_p;")
    lines.append(f"{pad_c}    parakeet_reg_m = parakeet_m_new;")
    lines.append(f"{pad_c}  }}")
    lines.append(f"{pad_c}}}")

  def _emit_kv_epilogue(pad_e: str) -> None:
    lines.append(f"{pad_e}if (parakeet_row_local < {bm} && parakeet_gi < parakeet_M) {{")
    lines.append(f"{pad_e}  const {idx_t} parakeet_rf = parakeet_batch_id * parakeet_M + parakeet_gi;")
    lines.append(
      f"{pad_e}  const {ct} parakeet_inv_l = (parakeet_reg_l > {zero_lit}) ? (1.0f / parakeet_reg_l) : {zero_lit};"
    )
    lines.append(f"{pad_e}  #pragma unroll")
    lines.append(f"{pad_e}  for (int parakeet_di = 0; parakeet_di < {d_iters}; ++parakeet_di) {{")
    lines.append(f"{pad_e}    const {idx_t} parakeet_dd = parakeet_d_lane + ({idx_t})parakeet_di * {d_per_row};")
    lines.append(f"{pad_e}    if (parakeet_dd < parakeet_D && parakeet_dd < {d_box}) {{")
    lines.append(
      f"{pad_e}      {em.data(o_buf)}[parakeet_rf * parakeet_D + parakeet_dd] = parakeet_reg_o[parakeet_di] * parakeet_inv_l;"
    )
    lines.append(f"{pad_e}    }}")
    lines.append(f"{pad_e}  }}")
    # Tail D > d_box evaluated using converged (reg_m, inv_l) so no output column is ever dropped
    lines.append(f"{pad_e}  if (parakeet_D > {d_box}) {{")
    lines.append(
      f"{pad_e}    for ({idx_t} parakeet_dd = {d_box} + parakeet_d_lane; parakeet_dd < parakeet_D; parakeet_dd += {d_per_row}) {{"
    )
    lines.append(f"{pad_e}      {ct} parakeet_tail_o = {zero_lit};")
    lines.append(
      f"{pad_e}      for ({idx_t} parakeet_gj = parakeet_j_start; parakeet_gj < parakeet_j_end; ++parakeet_gj) {{"
    )
    if is_causal:
      lines.append(f"{pad_e}        if (parakeet_gj > parakeet_gi) continue;")
    lines.append(f"{pad_e}        {ct} parakeet_score = {zero_lit};")
    lines.append(f"{pad_e}        for ({idx_t} parakeet_kk = 0; parakeet_kk < parakeet_K; ++parakeet_kk) {{")
    _emit_inline_stage_2d(em, q_st, "parakeet_gi", "parakeet_kk", "parakeet_qv", ct, idx_t, lines, pad_e + "          ")
    _emit_inline_stage_2d(em, k_st, "parakeet_gj", "parakeet_kk", "parakeet_kv", ct, idx_t, lines, pad_e + "          ")
    lines.append(f"{pad_e}          parakeet_score += parakeet_qv * parakeet_kv;")
    lines.append(f"{pad_e}        }}")
    if plan.score_scale is not None:
      lines.append(f"{pad_e}        parakeet_score *= parakeet_scale;")
    lines.append(f"{pad_e}        const {ct} parakeet_p = expf(parakeet_score - parakeet_reg_m);")
    _emit_inline_stage_2d(em, v_st, "parakeet_gj", "parakeet_dd", "parakeet_vv", ct, idx_t, lines, pad_e + "        ")
    lines.append(f"{pad_e}        parakeet_tail_o += parakeet_p * parakeet_vv;")
    lines.append(f"{pad_e}      }}")
    lines.append(
      f"{pad_e}      {em.data(o_buf)}[parakeet_rf * parakeet_D + parakeet_dd] = parakeet_tail_o * parakeet_inv_l;"
    )
    lines.append(f"{pad_e}    }}")
    lines.append(f"{pad_e}  }}")
    if "m" in plan.out_bufs:
      lines.append(f"{pad_e}  if (parakeet_d_lane == 0) {em.data(plan.out_bufs['m'])}[parakeet_rf] = parakeet_reg_m;")
    if "l" in plan.out_bufs:
      lines.append(f"{pad_e}  if (parakeet_d_lane == 0) {em.data(plan.out_bufs['l'])}[parakeet_rf] = parakeet_reg_l;")
    lines.append(f"{pad_e}}}")

  emit_warp_specialized_tma_pipeline(
    n_stages,
    bn,
    wroles,
    cplan,
    kv_operands,
    _emit_kv_compute,
    lines,
    emit_epilogue=_emit_kv_epilogue,
    acc_stages=budget.acc_stages,
    k_start_expr="parakeet_j_start",
    k_end_expr="parakeet_j_end",
    k_var="parakeet_j0",
    idx_t=idx_t,
    mbar_prefix="ab",
    pad="  ",
  )
  lines.append("}")

  written = {b.uid for b in plan.out_bufs.values()}
  grid_shape = [*plan.batch_shape, plan.m_dim, ir.Const(1, ops.I)]
  shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in grid_shape]
  tiled_meta: dict = {
    "bm": bm,
    "bn": 1,
    "bk": bk,
    "tm": 1,
    "tn": 1,
    "threads": wroles.total_threads,
    "dynamic_smem_bytes": dynamic_smem_bytes,
    "in_stages": n_stages,
    "epi_stages": budget.epi_stages,
    "acc_stages": budget.acc_stages,
    "barrier_kind": "mbarrier",
    "ctas_per_sm": budget.ctas_per_sm,
    "cluster_shape": cplan.cluster_shape,
    "warp_roles": wroles,
    "uses_tma": True,
    "warp_specialized": True,
    "tma_descriptor_params": ("parakeet_tmap_k", "parakeet_tmap_v"),
    "tma_operands": (k_tma_op, v_tma_op),
    "shape": shape_meta,
  }
  if cplan.is_clustered:
    tiled_meta["launch_cluster"] = cplan.cluster_dim
  extra: dict = {"tiled": tiled_meta}
  if profile.supports_arch_accelerated():
    extra["arch_accelerated"] = True
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra=extra,
  )


def _generate_flash_monoid(
  loop: ParLoop,
  plan: MonoidalTilePlan,
  free: list[Var],
  target: str,
  em: CFamilyEmitter,
  prelude: str,
  max_buffers: int | None,
  profile: TargetProfile | None = None,
  warp_specialized: bool = False,
  allow_persistent: bool = True,
) -> KernelPlan:
  """Generate 1-pass SRAM-tiled FlashAttention / pairwise kernel smoothing GPU kernel.

  Supports plain ``"dot"`` and ``"sqdist"`` contractions as well as general
  user-defined pairwise scores (``stages["score_elem"]``, ``stages["score_post"]``,
  ``stages["score"]``) and direct weight contractions (``aux_exprs["direct_weight"]``).
  """
  is_cuda = target == "cuda"
  elt = plan.elt
  ct = em.ctype(elt)
  zero_lit = _lit(0.0, elt, is_cuda)
  one_lit = _lit(1.0, elt, is_cuda)
  neg_inf = _lit(float("-inf"), elt, is_cuda)
  expf = _exp_fn(elt, is_cuda)
  logf = _log_fn(elt, is_cuda)
  fmax = _max_fn(elt, is_cuda)
  fmin = _min_fn(elt, is_cuda)

  has_irregular = _has_irregular_monoidal_work(plan)
  sched = choose_tile_scheduler(
    profile,
    has_irregular_work=has_irregular,
    allow_persistent=is_cuda and allow_persistent and has_irregular and not _has_monoidal_checks(plan),
    allow_split_k=False,
  )
  use_dyn_persistent = is_cuda and has_irregular and sched.kind == "dynamic_atomic_persistent"
  extra_pre = emit_c_clc_persistent_scaffold(sched.clc_stages) if (is_cuda and sched.clc_scaffold) else ""

  scalars, bufs = _prepare_kernel_args(free, target, em, max_buffers)
  lines, idx_t, sh_qual, barrier, _ = _emit_header(
    em,
    target,
    prelude,
    scalars,
    bufs,
    emit_blk=not use_dyn_persistent,
    extra_prelude=extra_pre,
    has_work_counter=use_dyn_persistent,
  )
  lines.append(f"  const {idx_t} parakeet_M = ({idx_t})({em.expr(plan.m_dim)});")
  lines.append(f"  const {idx_t} parakeet_N = ({idx_t})({em.expr(plan.n_dim)});")
  lines.append(f"  const {idx_t} parakeet_K = ({idx_t})({em.expr(plan.k_dim)});")
  assert plan.d_dim is not None
  lines.append(f"  const {idx_t} parakeet_D = ({idx_t})({em.expr(plan.d_dim)});")
  if plan.score_scale is not None:
    lines.append(f"  const {ct} parakeet_scale = ({ct})({em.expr(plan.score_scale)});")
  has_ipa = (
    "xq" in plan.stages and "xk" in plan.stages and "ipa_gamma" in plan.aux_exprs and "ipa_c_dim" in plan.aux_exprs
  )
  if has_ipa:
    lines.append(f"  const {ct} parakeet_ipa_gamma = ({ct})({em.expr(plan.aux_exprs['ipa_gamma'])});")
    lines.append(f"  const {idx_t} parakeet_C = ({idx_t})({em.expr(plan.aux_exprs['ipa_c_dim'])});")
  has_bias = "bias" in plan.stages
  if plan.mask_fill is not None:
    lines.append(f"  const {ct} parakeet_mfill = ({ct})({em.expr(plan.mask_fill)});")

  has_factored_qk = "q" in plan.stages and "k" in plan.stages
  direct_weight = "direct_weight" in plan.aux_exprs
  s_pad = MONOID_BN + 1
  k_pad = MONOID_BK + 1
  q_fast_pad = 65
  if has_factored_qk:
    lines.append(f"  {sh_qual} {ct} parakeet_sh_a[{MONOID_BM * q_fast_pad}];")
  lines.append(f"  {sh_qual} {ct} parakeet_sh_b[{MONOID_BN * (q_fast_pad if has_factored_qk else k_pad)}];")
  lines.append(f"  {sh_qual} {ct} parakeet_sh_s[{MONOID_BM * s_pad}];")
  if not direct_weight:
    lines.append(f"  {sh_qual} {ct} parakeet_sh_m[{MONOID_BM}];")
    lines.append(f"  {sh_qual} {ct} parakeet_sh_l[{MONOID_BM}];")
    lines.append(f"  {sh_qual} {ct} parakeet_sh_alpha[{MONOID_BM}];")
    lines.append(f"  {sh_qual} {ct} parakeet_sh_red[{MONOID_BM * 4}];")
  has_mask_buf = plan.mask_buf is not None and plan.mask_index is not None and plan.mask_fill is not None
  has_mask_cond = plan.mask_cond is not None and plan.mask_fill is not None
  if has_mask_buf:
    lines.append(f"  {sh_qual} unsigned char parakeet_sh_mask[{MONOID_BM * MONOID_BN}];")
    lines.append(f"  {sh_qual} int parakeet_any_mask;")
    lines.append(f"  {sh_qual} int parakeet_row_valid[{MONOID_BM}];")
    lines.append(f"  {sh_qual} int parakeet_all_valid;")

  if use_dyn_persistent:
    emit_c_dynamic_atomic_loop_begin(
      _monoidal_num_tiles_expr(em, plan, "parakeet_M", MONOID_BM, idx_t),
      "parakeet_work_ctr_arg",
      idx_t,
      lines,
      barrier=barrier,
    )

  _emit_batch_unravel(em, plan, "parakeet_M", MONOID_BM, idx_t, lines)
  if use_dyn_persistent:
    lines.append(f"  const {idx_t} parakeet_i0 = (parakeet_nb_r - 1 - parakeet_blk_r) * {MONOID_BM};")
  else:
    lines.append(f"  const {idx_t} parakeet_i0 = parakeet_blk_r * {MONOID_BM};")
  lines.append(f"  const {idx_t} parakeet_gi = parakeet_i0 + parakeet_r;")
  lines.append(f"  const {idx_t} parakeet_row_flat = parakeet_batch_id * parakeet_M + parakeet_gi;")
  if has_mask_buf:
    lines.append("  if (parakeet_tid < 32) parakeet_row_valid[parakeet_tid] = 0;")
    lines.append("  if (parakeet_tid == 0) parakeet_all_valid = 0;")

  o_buf = plan.out_bufs["o"]
  if "o_out_rs" in plan.aux_exprs:
    o_b_parts = [f"({idx_t})({em.expr(plan.aux_exprs['o_out_off'])})"]
    for bi, bv in enumerate(plan.batch_index):
      o_b_parts.append(f"({bv.name} * ({idx_t})({em.expr(plan.aux_exprs[f'o_out_bs_{bi}'])}))")
    lines.append(f"  const {idx_t} parakeet_o_b_base = {' + '.join(o_b_parts)};")
    lines.append(f"  const {idx_t} parakeet_o_r_stride = ({idx_t})({em.expr(plan.aux_exprs['o_out_rs'])});")
    lines.append(f"  const {idx_t} parakeet_o_row_base = parakeet_o_b_base + parakeet_gi * parakeet_o_r_stride;")
  else:
    lines.append(f"  const {idx_t} parakeet_o_row_base = parakeet_row_flat * parakeet_D;")
  if not direct_weight:
    lines.append("  if (parakeet_t == 0) {")
    lines.append(f"    parakeet_sh_m[parakeet_r] = {neg_inf};")
    lines.append(f"    parakeet_sh_l[parakeet_r] = {zero_lit};")
    lines.append("  }")
  lines.append(f"  {ct} parakeet_o_reg[{MAX_REG_D // 4}];")
  lines.append(
    f"  for (int parakeet_u = 0; parakeet_u < {MAX_REG_D // 4}; ++parakeet_u) parakeet_o_reg[parakeet_u] = {zero_lit};"
  )
  lines.append(f"  if (parakeet_gi < parakeet_M && parakeet_D > {MAX_REG_D}) {{")
  lines.append(f"    for ({idx_t} parakeet_d = parakeet_t + {MAX_REG_D}; parakeet_d < parakeet_D; parakeet_d += 4) {{")
  lines.append(f"      {em.data(o_buf)}[parakeet_o_row_base + parakeet_d] = {zero_lit};")
  lines.append("    }")
  lines.append("  }")
  if has_factored_qk:
    lines.append("  const bool parakeet_q_hoisted = (parakeet_K <= 64);")
    lines.append("  if (parakeet_q_hoisted) {")
    _emit_stage_load_2d(
      em,
      plan.stages["q"],
      "parakeet_sh_a",
      MONOID_BM,
      64,
      q_fast_pad,
      "parakeet_i0",
      "0",
      "parakeet_M",
      "parakeet_K",
      ct,
      idx_t,
      lines,
      "    ",
      zero_lit,
    )
    lines.append("  }")
  lines.append(f"  {barrier}")

  if "j_start" in plan.aux_exprs and "j_end" in plan.aux_exprs:
    lines.append(f"  const {idx_t} parakeet_j_start = ({idx_t})({em.expr(plan.aux_exprs['j_start'])});")
    lines.append(f"  const {idx_t} parakeet_j_end = ({idx_t})({em.expr(plan.aux_exprs['j_end'])});")
  else:
    lines.append(f"  const {idx_t} parakeet_j_start = 0;")
    lines.append(f"  const {idx_t} parakeet_j_end = parakeet_N;")
  is_neg_inf_fill = isinstance(plan.mask_fill, ir.Const) and float(plan.mask_fill.value) == float("-inf")
  skip_eps = _lit(105.0 if elt.bits <= 32 else 750.0, elt, is_cuda)

  lines.append(
    f"  for ({idx_t} parakeet_j0 = parakeet_j_start; parakeet_j0 < parakeet_j_end; parakeet_j0 += {MONOID_BN}) {{"
  )
  _emit_law5_tile_guards(em, plan, idx_t, zero_lit, skip_eps, is_neg_inf_fill, has_mask_buf, barrier, lines)
  _emit_score_tile_eval(
    em,
    plan,
    "q",
    "k",
    "parakeet_j_end",
    ct,
    idx_t,
    zero_lit,
    fmax,
    fmin,
    barrier,
    k_pad,
    q_fast_pad,
    has_factored_qk,
    lines,
  )

  # Apply scale + post-score + mask (and compute local row max for online softmax)
  if not direct_weight:
    lines.append(f"    {ct} parakeet_lmax = {neg_inf};")
  lines.append("    for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
  lines.append(f"      const {idx_t} parakeet_jc = parakeet_c * 4 + parakeet_t;")
  lines.append(f"      const {idx_t} parakeet_gj = parakeet_j0 + parakeet_jc;")
  lines.append(f"      {ct} parakeet_sv = {zero_lit if direct_weight else neg_inf};")
  lines.append("      if (parakeet_gi < parakeet_M && parakeet_gj < parakeet_j_end) {")
  lines.append("        parakeet_sv = parakeet_s_acc[parakeet_c];")
  _emit_score_post_and_mask(
    em, plan, ct, idx_t, zero_lit, has_ipa, has_bias, has_mask_buf, has_mask_cond, lines, "        "
  )
  if not direct_weight:
    lines.append(f"        parakeet_lmax = {fmax}(parakeet_lmax, parakeet_sv);")
  lines.append("      }")
  lines.append(f"      parakeet_sh_s[parakeet_r * {s_pad} + parakeet_jc] = parakeet_sv;")
  lines.append("    }")

  if direct_weight:
    lines.append(f"    const {ct} parakeet_al = {one_lit};")
    lines.append(f"    {barrier}")
  else:
    _emit_online_row_monoid_update(
      em,
      plan,
      ct,
      idx_t,
      zero_lit,
      expf,
      fmax,
      s_pad,
      "parakeet_j_start",
      "parakeet_j_end",
      barrier,
      lines,
      store_p_to_sh_s=True,
      emit_alpha=True,
    )

  # Accumulate O = alpha * O + P_tile @ V_tile (in chunks of BD=32; first 128 cols in registers!)
  lines.append(
    f"    const {idx_t} parakeet_jlen = parakeet_j_end - parakeet_j0 < {MONOID_BN} ? parakeet_j_end - parakeet_j0 : {MONOID_BN};"
  )
  lines.append(f"    for ({idx_t} parakeet_d0 = 0; parakeet_d0 < parakeet_D; parakeet_d0 += {MONOID_BK}) {{")
  _emit_stage_load_2d(
    em,
    plan.stages["v"],
    "parakeet_sh_b",
    MONOID_BN,
    MONOID_BK,
    k_pad,
    "parakeet_j0",
    "parakeet_d0",
    "parakeet_j_end",
    "parakeet_D",
    ct,
    idx_t,
    lines,
    "      ",
    zero_lit,
  )
  lines.append(f"      {barrier}")
  # Each thread consumes the same weight for all eight output columns.
  # The stage loader zero-fills the final partial value tile.
  lines.append(f"      {ct} parakeet_pv[8] = {{}};")
  lines.append("      if (parakeet_gi < parakeet_M) {")
  lines.append(f"        for ({idx_t} parakeet_jj = 0; parakeet_jj < parakeet_jlen; ++parakeet_jj) {{")
  lines.append(f"          const {ct} parakeet_weight = parakeet_sh_s[parakeet_r * {s_pad} + parakeet_jj];")
  lines.append("          #pragma unroll")
  lines.append("          for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
  lines.append(
    f"            parakeet_pv[parakeet_c] += parakeet_weight * parakeet_sh_b[parakeet_jj * {k_pad} + parakeet_c * 4 + parakeet_t];"
  )
  lines.append("          }")
  lines.append("        }")
  lines.append("      }")
  lines.append("      #pragma unroll")
  lines.append("      for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
  lines.append(f"        const {idx_t} parakeet_dc = parakeet_c * 4 + parakeet_t;")
  lines.append(f"        const {idx_t} parakeet_gd = parakeet_d0 + parakeet_dc;")
  lines.append("        if (parakeet_gi < parakeet_M && parakeet_gd < parakeet_D) {")
  lines.append(f"          const {ct} parakeet_pv_sum = parakeet_pv[parakeet_c];")
  lines.append(f"          if (parakeet_d0 < {MAX_REG_D}) {{")
  lines.append("            const int parakeet_slot = (int)((parakeet_d0 >> 2) + parakeet_c);")
  lines.append(
    "            parakeet_o_reg[parakeet_slot] = parakeet_o_reg[parakeet_slot] * parakeet_al + parakeet_pv_sum;"
  )
  lines.append("          } else {")
  lines.append(
    f"            {em.data(o_buf)}[parakeet_o_row_base + parakeet_gd] = {em.data(o_buf)}[parakeet_o_row_base + parakeet_gd] * parakeet_al + parakeet_pv_sum;"
  )
  lines.append("          }")
  lines.append("        }")
  lines.append("      }")
  lines.append(f"      {barrier}")
  lines.append("    }")
  lines.append("  }")  # end j0 loop

  # Final normalize O /= l (or keep unnormalized for FlashDecoding Split-K / direct_weight pass)
  unnorm = direct_weight or ("unnormalized" in plan.aux_exprs)
  lines.append("  if (parakeet_gi < parakeet_M) {")
  if unnorm:
    lines.append(f"    const {ct} parakeet_inv_l = {one_lit};")
  else:
    lines.append(f"    const {ct} parakeet_inv_l = {one_lit} / parakeet_sh_l[parakeet_r];")
  lines.append(f"    for (int parakeet_u = 0; parakeet_u < {MAX_REG_D // 4}; ++parakeet_u) {{")
  lines.append(f"      const {idx_t} parakeet_gd = parakeet_u * 4 + parakeet_t;")
  lines.append("      if (parakeet_gd < parakeet_D) {")
  lines.append(
    f"        {em.data(o_buf)}[parakeet_o_row_base + parakeet_gd] = parakeet_o_reg[parakeet_u] * parakeet_inv_l;"
  )
  lines.append("      }")
  lines.append("    }")
  lines.append(f"    for ({idx_t} parakeet_d = parakeet_t + {MAX_REG_D}; parakeet_d < parakeet_D; parakeet_d += 4) {{")
  lines.append(f"      {em.data(o_buf)}[parakeet_o_row_base + parakeet_d] *= parakeet_inv_l;")
  lines.append("    }")
  if not direct_weight:
    lines.append("    if (parakeet_t == 0) {")
    if "m" in plan.out_bufs:
      lines.append(f"      {em.data(plan.out_bufs['m'])}[parakeet_row_flat] = parakeet_sh_m[parakeet_r];")
    if "l" in plan.out_bufs:
      lines.append(f"      {em.data(plan.out_bufs['l'])}[parakeet_row_flat] = parakeet_sh_l[parakeet_r];")
    if "lse" in plan.out_bufs:
      lines.append(
        f"      {em.data(plan.out_bufs['lse'])}[parakeet_row_flat] = parakeet_sh_m[parakeet_r] + {logf}(parakeet_sh_l[parakeet_r]);"
      )
    lines.append("    }")
  lines.append("  }")
  if use_dyn_persistent:
    emit_c_dynamic_atomic_loop_end(lines, idx_t=idx_t, barrier=barrier)
  lines.append("}")
  static_smem = (
    (MONOID_BM * q_fast_pad if has_factored_qk else 0)
    + MONOID_BN * (q_fast_pad if has_factored_qk else k_pad)
    + MONOID_BM * s_pad
    + (0 if direct_weight else MONOID_BM * 7)
  ) * elt.itemsize + (MONOID_BM * MONOID_BN if has_mask_buf else 0)
  extra_tiled: dict = {
    "static_smem_bytes": static_smem,
    "regs_per_thread": 96,
    "elem_bytes": elt.itemsize,
    "persistent_mode": 2 if use_dyn_persistent else 0,
    "has_work_counter": use_dyn_persistent,
    "scheduler": "dynamic_atomic_persistent" if use_dyn_persistent else "direct_grid",
    "clc_scaffold": bool(is_cuda and sched.clc_scaffold),
  }
  tma_plan = None
  if (
    target == "cuda"
    and profile is not None
    and profile.async_copy_kind == "tma"
    and "k" in plan.stages
    and "v" in plan.stages
  ):
    k_st, v_st = plan.stages["k"], plan.stages["v"]
    k_d0 = _stage_prefers_dim0_fast(k_st)
    v_d0 = _stage_prefers_dim0_fast(v_st)
    k_unit = _extract_unit_stride_load(k_st, k_st.index[0] if k_d0 else k_st.index[1])
    v_unit = _extract_unit_stride_load(v_st, v_st.index[0] if v_d0 else v_st.index[1])
    eb = max(1, plan.elt.itemsize)
    tma_plan = _plan_tma_cluster_for_monoidal(
      plan,
      profile,
      MONOID_BM,
      MONOID_THREADS,
      [
        (k_st, k_unit, MONOID_BN if k_d0 else MONOID_BK, MONOID_BK if k_d0 else MONOID_BN, eb),
        (v_st, v_unit, MONOID_BN if v_d0 else MONOID_BK, MONOID_BK if v_d0 else MONOID_BN, eb),
      ],
    )
    if (
      warp_specialized
      and not plan.batch_shape
      and tma_plan is not None
      and tma_plan[2]
      and tma_plan[1].is_specialized
      and k_unit is not None
      and v_unit is not None
    ):
      ws_kp = _emit_flash_ws_tma_kv_kernel(
        loop,
        plan,
        free,
        em,
        prelude,
        max_buffers,
        profile,
        MONOID_BM,
        MONOID_BN,
        MONOID_BK,
        tma_plan[0],
        tma_plan[1],
        k_unit,
        v_unit,
      )
      if ws_kp is not None:
        if use_dyn_persistent:
          fb_kp = _generate_flash_monoid(
            loop,
            plan,
            free,
            target,
            type(em)(),
            prelude,
            max_buffers,
            profile=profile,
            warp_specialized=False,
            allow_persistent=False,
          )
        else:
          fb_kp = _make_monoidal_kernel_plan(
            loop, lines, scalars, bufs, em, plan.out_bufs, plan.batch_shape, plan.m_dim, extra_tiled=None
          )
        return _attach_monoidal_fallback(ws_kp, fb_kp, plan, profile, default_bk=MONOID_BK)
    if tma_plan is not None:
      extra_tiled["cluster_shape"] = tma_plan[0].cluster_shape
      extra_tiled["warp_roles"] = tma_plan[1]
      extra_tiled["tma_eligible"] = tma_plan[2]
      extra_tiled["uses_tma"] = False
  return _make_monoidal_kernel_plan(
    loop, lines, scalars, bufs, em, plan.out_bufs, plan.batch_shape, plan.m_dim, extra_tiled=extra_tiled
  )


def _emit_flash_bwd_out_layout(
  em: CFamilyEmitter,
  plan: MonoidalTilePlan,
  kind: str,
  default_row_dim: str,
  default_col_dim: str,
  idx_t: str,
  lines: list[str],
):
  """Emit optional strided output base/stride locals for ``dq``/``dk``/``dv`` and return
  ``(idx_fn(row_c, col_c), store_op)`` where ``store_op`` is ``'+='`` or ``'='``."""
  aux = plan.aux_exprs
  if f"{kind}_out_rs" not in aux:
    return (
      lambda row_c, col_c: f"(parakeet_batch_id * {default_row_dim} + ({row_c})) * {default_col_dim} + ({col_c})",
      "=",
    )
  off_e = aux.get(f"{kind}_out_off", ir.Const(0, ops.I))
  terms: list[str] = []
  if not (isinstance(off_e, ir.Const) and off_e.value == 0):
    terms.append(f"({idx_t})({em.expr(off_e)})")
  for bi, bv in enumerate(plan.batch_index):
    bs = aux.get(f"{kind}_out_bs_{bi}")
    if bs is not None:
      terms.append(f"({bv.name} * ({idx_t})({em.expr(bs)}))")
  base_expr_s = " + ".join(terms) if terms else "0"
  rs_e = aux[f"{kind}_out_rs"]
  cs_e = aux[f"{kind}_out_cs"]
  lines.append(f"  const {idx_t} parakeet_{kind}_base = {base_expr_s};")
  lines.append(f"  const {idx_t} parakeet_{kind}_rs = ({idx_t})({em.expr(rs_e)});")
  unit_cs = isinstance(cs_e, ir.Const) and cs_e.value == 1
  if not unit_cs:
    lines.append(f"  const {idx_t} parakeet_{kind}_cs = ({idx_t})({em.expr(cs_e)});")
  accum_e = aux.get(f"{kind}_out_accum")
  store_op = "+=" if (isinstance(accum_e, ir.Const) and int(accum_e.value) != 0) else "="
  if unit_cs:
    return (lambda row_c, col_c: f"(parakeet_{kind}_base + ({row_c}) * parakeet_{kind}_rs + ({col_c}))", store_op)
  return (
    lambda row_c, col_c: f"(parakeet_{kind}_base + ({row_c}) * parakeet_{kind}_rs + ({col_c}) * parakeet_{kind}_cs)",
    store_op,
  )


def _generate_flash_monoid_bwd(
  loop: ParLoop,
  plan: MonoidalTilePlan,
  free: list[Var],
  target: str,
  em: CFamilyEmitter,
  prelude: str,
  max_buffers: int | None,
  profile: TargetProfile | None = None,
) -> KernelPlan:
  """Generate D_i-recomputed FlashAttention backward GPU kernel (outer KV tiles)."""
  is_cuda = target == "cuda"
  elt = plan.elt
  ct = em.ctype(elt)
  zero_lit = _lit(0.0, elt, is_cuda)
  expf = _exp_fn(elt, is_cuda)

  has_irregular = _has_irregular_monoidal_work(plan)
  sched = choose_tile_scheduler(
    profile,
    has_irregular_work=has_irregular,
    allow_persistent=is_cuda and has_irregular and not _has_monoidal_checks(plan),
    allow_split_k=False,
  )
  use_dyn_persistent = is_cuda and has_irregular and sched.kind == "dynamic_atomic_persistent"
  extra_pre = emit_c_clc_persistent_scaffold(sched.clc_stages) if (is_cuda and sched.clc_scaffold) else ""

  scalars, bufs = _prepare_kernel_args(free, target, em, max_buffers)

  lines, idx_t, sh_qual, barrier, _ = _emit_header(
    em,
    target,
    prelude,
    scalars,
    bufs,
    need_atomic_f32=True,
    emit_blk=not use_dyn_persistent,
    extra_prelude=extra_pre,
    has_work_counter=use_dyn_persistent,
  )
  lines.append(f"  const {idx_t} parakeet_M = ({idx_t})({em.expr(plan.m_dim)});")
  lines.append(f"  const {idx_t} parakeet_N = ({idx_t})({em.expr(plan.n_dim)});")
  lines.append(f"  const {idx_t} parakeet_K = ({idx_t})({em.expr(plan.k_dim)});")
  assert plan.d_dim is not None
  lines.append(f"  const {idx_t} parakeet_D = ({idx_t})({em.expr(plan.d_dim)});")
  if plan.score_scale is not None:
    lines.append(f"  const {ct} parakeet_scale = ({ct})({em.expr(plan.score_scale)});")
  has_ipa = (
    "xq" in plan.stages and "xk" in plan.stages and "ipa_gamma" in plan.aux_exprs and "ipa_c_dim" in plan.aux_exprs
  )
  if has_ipa:
    lines.append(f"  const {ct} parakeet_ipa_gamma = ({ct})({em.expr(plan.aux_exprs['ipa_gamma'])});")
    lines.append(f"  const {idx_t} parakeet_C = ({idx_t})({em.expr(plan.aux_exprs['ipa_c_dim'])});")
  has_bias = "bias" in plan.stages
  if plan.mask_fill is not None:
    lines.append(f"  const {ct} parakeet_mfill = ({ct})({em.expr(plan.mask_fill)});")

  dq_buf = plan.out_bufs.get("dq")
  dk_buf = plan.out_bufs.get("dk")
  dv_buf = plan.out_bufs.get("dv")
  lse_buf = plan.aux_exprs.get("lse_buf")
  lse_off = plan.aux_exprs.get("lse_offset")
  m_buf = plan.aux_exprs.get("m_buf")
  m_off = plan.aux_exprs.get("m_offset")
  l_buf = plan.aux_exprs.get("l_buf")
  l_off = plan.aux_exprs.get("l_offset")
  d_buf = plan.aux_exprs["d_buf"]
  d_off = plan.aux_exprs["d_offset"]
  assert isinstance(d_buf, Var) and (isinstance(lse_buf, Var) or (isinstance(m_buf, Var) and isinstance(l_buf, Var)))
  act_q = int(plan.aux_exprs["active_q"].value) if isinstance(plan.aux_exprs.get("active_q"), ir.Const) else 1
  act_k = int(plan.aux_exprs["active_k"].value) if isinstance(plan.aux_exprs.get("active_k"), ir.Const) else 1
  act_v = int(plan.aux_exprs["active_v"].value) if isinstance(plan.aux_exprs.get("active_v"), ir.Const) else 1
  act_b = int(plan.aux_exprs["active_b"].value) if isinstance(plan.aux_exprs.get("active_b"), ir.Const) else 0
  act_xq = int(plan.aux_exprs["active_xq"].value) if isinstance(plan.aux_exprs.get("active_xq"), ir.Const) else 0
  act_xk = int(plan.aux_exprs["active_xk"].value) if isinstance(plan.aux_exprs.get("active_xk"), ir.Const) else 0
  db_buf = plan.out_bufs.get("db")
  dxq_buf = plan.out_bufs.get("dxq")
  dxk_buf = plan.out_bufs.get("dxk")
  if has_bias:
    bs_expr = plan.aux_exprs.get("bias_sign", ir.Const(1.0, elt))
    lines.append(f"  const {ct} parakeet_bsign = ({ct})({em.expr(bs_expr)});")

  s_pad = MONOID_BM + 1
  k_pad = MONOID_BK + 1
  kv_fast_pad = 65
  use_separate_sh_q = is_cuda and elt.itemsize <= 4
  lines.append(f"  {sh_qual} {ct} parakeet_sh_a[{MONOID_BM * kv_fast_pad}];")
  if use_separate_sh_q:
    lines.append(f"  {sh_qual} {ct} parakeet_sh_q[{MONOID_BM * kv_fast_pad}];")
  lines.append(f"  {sh_qual} {ct} parakeet_sh_b[{MONOID_BN * kv_fast_pad}];")
  lines.append(f"  {sh_qual} {ct} parakeet_sh_v[{MONOID_BN * kv_fast_pad}];")
  use_lse = isinstance(lse_buf, Var) and lse_off is not None
  lines.append(f"  {sh_qual} {ct} parakeet_sh_p[{MONOID_BN * s_pad}];")  # P[j, i], reused for dS[j, i] in step 5
  if use_lse:
    lines.append(f"  {sh_qual} {ct} parakeet_sh_lse[{MONOID_BM}];")
  else:
    lines.append(f"  {sh_qual} {ct} parakeet_sh_m[{MONOID_BM}];")
    lines.append(f"  {sh_qual} {ct} parakeet_sh_l[{MONOID_BM}];")
  lines.append(f"  {sh_qual} {ct} parakeet_sh_d[{MONOID_BM}];")
  has_mask_buf = plan.mask_buf is not None and plan.mask_index is not None and plan.mask_fill is not None
  has_mask_cond = plan.mask_cond is not None and plan.mask_fill is not None
  if has_mask_buf:
    lines.append(f"  {sh_qual} unsigned char parakeet_sh_mask[{MONOID_BN * MONOID_BM}];")
    lines.append(f"  {sh_qual} int parakeet_any_mask;")

  if use_dyn_persistent:
    emit_c_dynamic_atomic_loop_begin(
      _monoidal_num_tiles_expr(em, plan, "parakeet_N", MONOID_BN, idx_t),
      "parakeet_work_ctr_arg",
      idx_t,
      lines,
      barrier=barrier,
    )

  _emit_batch_unravel(em, plan, "parakeet_N", MONOID_BN, idx_t, lines)
  lines.append(f"  const {idx_t} parakeet_j0 = parakeet_blk_r * {MONOID_BN};")
  lines.append(f"  const {idx_t} parakeet_gj = parakeet_j0 + parakeet_r;")
  lines.append(f"  const {idx_t} parakeet_jrow_flat = parakeet_batch_id * parakeet_N + parakeet_gj;")
  dq_idx, _ = _emit_flash_bwd_out_layout(em, plan, "dq", "parakeet_M", "parakeet_K", idx_t, lines)
  dk_idx, dk_store_op = _emit_flash_bwd_out_layout(em, plan, "dk", "parakeet_N", "parakeet_K", idx_t, lines)
  dv_idx, dv_store_op = _emit_flash_bwd_out_layout(em, plan, "dv", "parakeet_N", "parakeet_D", idx_t, lines)

  # Hoist K_tile[32 x K] into parakeet_sh_b and V_tile[32 x D] into parakeet_sh_v ONCE when K,D <= 64!
  lines.append("  const bool parakeet_kv_hoisted = (parakeet_K <= 64 && parakeet_D <= 64);")
  lines.append("  if (parakeet_kv_hoisted) {")
  _emit_stage_load_2d(
    em,
    plan.stages["k"],
    "parakeet_sh_b",
    MONOID_BN,
    64,
    kv_fast_pad,
    "parakeet_j0",
    "0",
    "parakeet_N",
    "parakeet_K",
    ct,
    idx_t,
    lines,
    "    ",
    zero_lit,
  )
  _emit_stage_load_2d(
    em,
    plan.stages["v"],
    "parakeet_sh_v",
    MONOID_BN,
    64,
    kv_fast_pad,
    "parakeet_j0",
    "0",
    "parakeet_N",
    "parakeet_D",
    ct,
    idx_t,
    lines,
    "    ",
    zero_lit,
  )
  lines.append("  }")

  # Register accumulators for dK[32 x K] and dV[32 x D] (first 128 cols in registers -> zero atomics!)
  lines.append(f"  {ct} parakeet_dk_reg[{MAX_REG_D // 4}];")
  lines.append(f"  {ct} parakeet_dv_reg[{MAX_REG_D // 4}];")
  lines.append(
    f"  for (int parakeet_u = 0; parakeet_u < {MAX_REG_D // 4}; ++parakeet_u) {{ parakeet_dk_reg[parakeet_u] = {zero_lit}; parakeet_dv_reg[parakeet_u] = {zero_lit}; }}"
  )
  lines.append(f"  {barrier}")

  is_neg_inf_fill = isinstance(plan.mask_fill, ir.Const) and float(plan.mask_fill.value) == float("-inf")
  skip_eps = _lit(105.0 if elt.bits <= 32 else 750.0, elt, is_cuda)

  has_mask_cls = has_mask_buf and "mask_tile_cls_buf" in plan.aux_exprs
  # Inner loop over Q tiles i0 = 0, 32, ... < M
  lines.append(f"  for ({idx_t} parakeet_i0 = 0; parakeet_i0 < parakeet_M; parakeet_i0 += {MONOID_BM}) {{")
  if has_mask_cls:
    _emit_mask_cls_lookup(em, plan, MONOID_BM, MONOID_BN, idx_t, lines)
    if is_neg_inf_fill:
      lines.append("    if ((parakeet_mcls & 1u) == 0u) continue;")
    lines.append("    const bool parakeet_tile_all_true = ((parakeet_mcls & 2u) == 0u);")
  else:
    lines.append("    const bool parakeet_tile_all_true = false;")
  if plan.tile_false_guard is not None and plan.tile_origin_vars is not None and is_neg_inf_fill:
    i0_v, j0_v = plan.tile_origin_vars
    lines.append(f"    const {idx_t} {i0_v.name} = parakeet_i0;")
    lines.append(f"    const {idx_t} {j0_v.name} = parakeet_j0;")
    lines.append(f"    if ({em.expr(plan.tile_false_guard)}) continue;")

  # Load lse_tile[32] (or m_tile[32] + l_tile[32]) and D_tile[32]
  lines.append(f"    if (parakeet_tid < {MONOID_BM}) {{")
  lines.append("      const " + idx_t + " parakeet_qi = parakeet_i0 + parakeet_tid;")
  lines.append("      if (parakeet_qi < parakeet_M) {")
  lines.append(f"        const {idx_t} parakeet_qflat = parakeet_batch_id * parakeet_M + parakeet_qi;")
  if use_lse:
    assert isinstance(lse_buf, Var) and lse_off is not None
    lines.append(
      f"        parakeet_sh_lse[parakeet_tid] = {em.data(lse_buf)}[({idx_t})({em.expr(lse_off)}) + parakeet_qflat];"
    )
  else:
    assert isinstance(m_buf, Var) and m_off is not None and isinstance(l_buf, Var) and l_off is not None
    lines.append(
      f"        parakeet_sh_m[parakeet_tid] = {em.data(m_buf)}[({idx_t})({em.expr(m_off)}) + parakeet_qflat];"
    )
    lines.append(
      f"        parakeet_sh_l[parakeet_tid] = {em.data(l_buf)}[({idx_t})({em.expr(l_off)}) + parakeet_qflat];"
    )
  lines.append(f"        parakeet_sh_d[parakeet_tid] = {em.data(d_buf)}[({idx_t})({em.expr(d_off)}) + parakeet_qflat];")
  lines.append("      } else {")
  if use_lse:
    lines.append(f"        parakeet_sh_lse[parakeet_tid] = {zero_lit}; parakeet_sh_d[parakeet_tid] = {zero_lit};")
  else:
    lines.append(
      f"        parakeet_sh_m[parakeet_tid] = {zero_lit}; parakeet_sh_l[parakeet_tid] = {_lit(1.0, elt, is_cuda)}; parakeet_sh_d[parakeet_tid] = {zero_lit};"
    )
  lines.append("      }")
  lines.append("    }")

  row_bound_arr = "parakeet_sh_lse" if use_lse else "parakeet_sh_m"
  if has_mask_buf:
    assert plan.mask_index_vars is not None and plan.mask_buf is not None and plan.mask_index is not None
    mi_v, mj_v = plan.mask_index_vars
    if has_mask_cls:
      lines.append("    if ((parakeet_mcls & 1u) == 0u) {")
      lines.append(f"      {barrier}")
      if not is_neg_inf_fill:
        lines.append("      int parakeet_can_skip = 1;")
        lines.append(f"      for ({idx_t} parakeet_qi = 0; parakeet_qi < {MONOID_BM}; ++parakeet_qi) {{")
        lines.append(
          f"        if (parakeet_i0 + parakeet_qi < parakeet_M && !({row_bound_arr}[parakeet_qi] > parakeet_mfill + {skip_eps})) {{ parakeet_can_skip = 0; break; }}"
        )
        lines.append("      }")
        lines.append("      if (parakeet_can_skip) continue;")
      lines.append(
        f"      for ({idx_t} parakeet_ml = parakeet_tid; parakeet_ml < {MONOID_BN * MONOID_BM}; parakeet_ml += {MONOID_THREADS}) parakeet_sh_mask[parakeet_ml] = 0;"
      )
      lines.append(f"      {barrier}")
      lines.append("    } else if (parakeet_tile_all_true) {")
      lines.append(f"      {barrier}")
      lines.append("    } else {")
    lines.append("    if (parakeet_tid == 0) parakeet_any_mask = 0;")
    lines.append(f"    {barrier}")
    lines.append(
      f"    for ({idx_t} parakeet_ml = parakeet_tid; parakeet_ml < {MONOID_BN * MONOID_BM}; parakeet_ml += {MONOID_THREADS}) {{"
    )
    lines.append("      const " + idx_t + " parakeet_mj = parakeet_ml >> 5;")
    lines.append("      const " + idx_t + " parakeet_mi = parakeet_ml & 31;")
    lines.append(f"      const {idx_t} {mi_v.name} = parakeet_i0 + parakeet_mi;")
    lines.append(f"      const {idx_t} {mj_v.name} = parakeet_j0 + parakeet_mj;")
    lines.append("      unsigned char parakeet_mv = 0;")
    lines.append(f"      if ({mi_v.name} < parakeet_M && {mj_v.name} < parakeet_N) {{")
    lines.append(f"        parakeet_mv = {em.data(plan.mask_buf)}[{em.expr(plan.mask_index)}] ? 1 : 0;")
    lines.append("        if (parakeet_mv) parakeet_any_mask = 1;")
    lines.append("      }")
    lines.append("      parakeet_sh_mask[parakeet_ml] = parakeet_mv;")
    lines.append("    }")
    lines.append(f"    {barrier}")
    # Exact skip when mask is all-false AND every row's lse/m >> mask_fill (exp(fill - m) == 0!)
    lines.append("    if (parakeet_any_mask == 0) {")
    if is_neg_inf_fill:
      lines.append("      continue;")
    else:
      lines.append("      int parakeet_can_skip = 1;")
      lines.append(f"      for ({idx_t} parakeet_qi = 0; parakeet_qi < {MONOID_BM}; ++parakeet_qi) {{")
      lines.append(
        f"        if (parakeet_i0 + parakeet_qi < parakeet_M && !({row_bound_arr}[parakeet_qi] > parakeet_mfill + {skip_eps})) {{ parakeet_can_skip = 0; break; }}"
      )
      lines.append("      }")
      lines.append("      if (parakeet_can_skip) continue;")
    lines.append("    }")
    if has_mask_cls:
      lines.append("    }")
  else:
    lines.append(f"    {barrier}")
    if plan.tile_false_guard is not None and plan.tile_origin_vars is not None and not is_neg_inf_fill:
      i0_v, j0_v = plan.tile_origin_vars
      lines.append(f"    const {idx_t} {i0_v.name} = parakeet_i0;")
      lines.append(f"    const {idx_t} {j0_v.name} = parakeet_j0;")
      lines.append(f"    if ({em.expr(plan.tile_false_guard)}) {{")
      lines.append("      int parakeet_can_skip = 1;")
      lines.append(f"      for ({idx_t} parakeet_qi = 0; parakeet_qi < {MONOID_BM}; ++parakeet_qi) {{")
      lines.append(
        f"        if (parakeet_i0 + parakeet_qi < parakeet_M && !({row_bound_arr}[parakeet_qi] > parakeet_mfill + {skip_eps})) {{ parakeet_can_skip = 0; break; }}"
      )
      lines.append("      }")
      lines.append("      if (parakeet_can_skip) continue;")
      lines.append("    }")

  # 1. Recompute S[j, i] = Q[i] . K[j] and dP[j, i] = dO[i] . V[j]
  # Fast hoisted-KV path (K, D <= 64): K & V never reloaded, dO loaded once and reused for dV!
  lines.append(f"    {ct} parakeet_s_acc[8];")
  lines.append(f"    {ct} parakeet_dp_acc[8];")
  lines.append(
    f"    for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {{ parakeet_s_acc[parakeet_c] = {zero_lit}; parakeet_dp_acc[parakeet_c] = {zero_lit}; }}"
  )
  lines.append("    if (parakeet_kv_hoisted) {")
  q_sh_name = "parakeet_sh_q" if use_separate_sh_q else "parakeet_sh_a"
  _emit_stage_load_2d(
    em,
    plan.stages["q"],
    q_sh_name,
    MONOID_BM,
    64,
    kv_fast_pad,
    "parakeet_i0",
    "0",
    "parakeet_M",
    "parakeet_K",
    ct,
    idx_t,
    lines,
    "      ",
    zero_lit,
  )
  if use_separate_sh_q:
    _emit_stage_load_2d(
      em,
      plan.stages["do"],
      "parakeet_sh_a",
      MONOID_BM,
      64,
      kv_fast_pad,
      "parakeet_i0",
      "0",
      "parakeet_M",
      "parakeet_D",
      ct,
      idx_t,
      lines,
      "      ",
      zero_lit,
    )
  lines.append(f"      {barrier}")
  lines.append(f"      for ({idx_t} parakeet_kk = 0; parakeet_kk < parakeet_K; ++parakeet_kk) {{")
  lines.append(f"        const {ct} parakeet_kv = parakeet_sh_b[parakeet_r * {kv_fast_pad} + parakeet_kk];")
  lines.append("        #pragma unroll")
  lines.append("        for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
  lines.append(
    f"          parakeet_s_acc[parakeet_c] += {q_sh_name}[(parakeet_c * 4 + parakeet_t) * {kv_fast_pad} + parakeet_kk] * parakeet_kv;"
  )
  lines.append("        }")
  lines.append("      }")
  if not use_separate_sh_q:
    lines.append(f"      {barrier}")
    _emit_stage_load_2d(
      em,
      plan.stages["do"],
      "parakeet_sh_a",
      MONOID_BM,
      64,
      kv_fast_pad,
      "parakeet_i0",
      "0",
      "parakeet_M",
      "parakeet_D",
      ct,
      idx_t,
      lines,
      "      ",
      zero_lit,
    )
    lines.append(f"      {barrier}")
  lines.append(f"      for ({idx_t} parakeet_dd = 0; parakeet_dd < parakeet_D; ++parakeet_dd) {{")
  lines.append(f"        const {ct} parakeet_vv = parakeet_sh_v[parakeet_r * {kv_fast_pad} + parakeet_dd];")
  lines.append("        #pragma unroll")
  lines.append("        for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
  lines.append(
    f"          parakeet_dp_acc[parakeet_c] += parakeet_sh_a[(parakeet_c * 4 + parakeet_t) * {kv_fast_pad} + parakeet_dd] * parakeet_vv;"
  )
  lines.append("        }")
  lines.append("      }")
  lines.append("    } else {")
  lines.append(f"      for ({idx_t} parakeet_k0 = 0; parakeet_k0 < parakeet_K; parakeet_k0 += {MONOID_BK}) {{")
  _emit_stage_load_2d(
    em,
    plan.stages["q"],
    "parakeet_sh_a",
    MONOID_BM,
    MONOID_BK,
    k_pad,
    "parakeet_i0",
    "parakeet_k0",
    "parakeet_M",
    "parakeet_K",
    ct,
    idx_t,
    lines,
    "        ",
    zero_lit,
  )
  _emit_stage_load_2d(
    em,
    plan.stages["k"],
    "parakeet_sh_b",
    MONOID_BN,
    MONOID_BK,
    k_pad,
    "parakeet_j0",
    "parakeet_k0",
    "parakeet_N",
    "parakeet_K",
    ct,
    idx_t,
    lines,
    "        ",
    zero_lit,
  )
  lines.append(f"        {barrier}")
  lines.append(
    f"        const {idx_t} parakeet_klen = parakeet_K - parakeet_k0 < {MONOID_BK} ? parakeet_K - parakeet_k0 : {MONOID_BK};"
  )
  lines.append("        for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
  lines.append("          const " + idx_t + " parakeet_ic = parakeet_c * 4 + parakeet_t;")
  lines.append(f"          {ct} parakeet_dot = parakeet_s_acc[parakeet_c];")
  lines.append(f"          for ({idx_t} parakeet_kk = 0; parakeet_kk < parakeet_klen; ++parakeet_kk) {{")
  lines.append(
    f"            parakeet_dot += parakeet_sh_a[parakeet_ic * {k_pad} + parakeet_kk] * parakeet_sh_b[parakeet_r * {k_pad} + parakeet_kk];"
  )
  lines.append("          }")
  lines.append("          parakeet_s_acc[parakeet_c] = parakeet_dot;")
  lines.append("        }")
  lines.append(f"        {barrier}")
  lines.append("      }")
  lines.append(f"      for ({idx_t} parakeet_d0 = 0; parakeet_d0 < parakeet_D; parakeet_d0 += {MONOID_BK}) {{")
  _emit_stage_load_2d(
    em,
    plan.stages["do"],
    "parakeet_sh_a",
    MONOID_BM,
    MONOID_BK,
    k_pad,
    "parakeet_i0",
    "parakeet_d0",
    "parakeet_M",
    "parakeet_D",
    ct,
    idx_t,
    lines,
    "        ",
    zero_lit,
  )
  _emit_stage_load_2d(
    em,
    plan.stages["v"],
    "parakeet_sh_b",
    MONOID_BN,
    MONOID_BK,
    k_pad,
    "parakeet_j0",
    "parakeet_d0",
    "parakeet_N",
    "parakeet_D",
    ct,
    idx_t,
    lines,
    "        ",
    zero_lit,
  )
  lines.append(f"        {barrier}")
  lines.append(
    f"        const {idx_t} parakeet_dlen = parakeet_D - parakeet_d0 < {MONOID_BK} ? parakeet_D - parakeet_d0 : {MONOID_BK};"
  )
  lines.append("        for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
  lines.append("          const " + idx_t + " parakeet_ic = parakeet_c * 4 + parakeet_t;")
  lines.append(f"          {ct} parakeet_dot = parakeet_dp_acc[parakeet_c];")
  lines.append(f"          for ({idx_t} parakeet_dd = 0; parakeet_dd < parakeet_dlen; ++parakeet_dd) {{")
  lines.append(
    f"            parakeet_dot += parakeet_sh_a[parakeet_ic * {k_pad} + parakeet_dd] * parakeet_sh_b[parakeet_r * {k_pad} + parakeet_dd];"
  )
  lines.append("          }")
  lines.append("          parakeet_dp_acc[parakeet_c] = parakeet_dot;")
  lines.append("        }")
  lines.append(f"        {barrier}")
  lines.append("      }")
  lines.append("    }")

  # 3. Compute P[j, i] (in parakeet_sh_p) and dS[j, i] (in registers parakeet_ds_reg[8], staged to parakeet_sh_p after dV)
  lines.append(f"    {ct} parakeet_ds_reg[8];")
  lines.append("    for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
  lines.append("      const " + idx_t + " parakeet_ic = parakeet_c * 4 + parakeet_t;")
  lines.append("      const " + idx_t + " parakeet_gi = parakeet_i0 + parakeet_ic;")
  lines.append(f"      {ct} parakeet_pv = {zero_lit};")
  lines.append(f"      {ct} parakeet_dsv = {zero_lit};")
  lines.append("      if (parakeet_gi < parakeet_M && parakeet_gj < parakeet_N) {")
  lines.append("        " + ct + " parakeet_sv = parakeet_s_acc[parakeet_c];")
  if plan.score_scale is not None:
    lines.append("        parakeet_sv *= parakeet_scale;")
  if has_ipa:
    lines.append(f"        {ct} parakeet_sq = {zero_lit};")
    lines.append(f"        for ({idx_t} parakeet_cc = 0; parakeet_cc < parakeet_C; ++parakeet_cc) {{")
    _emit_inline_stage_2d(
      em, plan.stages["xq"], "parakeet_gi", "parakeet_cc", "parakeet_xqv", ct, idx_t, lines, "          "
    )
    _emit_inline_stage_2d(
      em, plan.stages["xk"], "parakeet_gj", "parakeet_cc", "parakeet_xkv", ct, idx_t, lines, "          "
    )
    lines.append(f"          const {ct} parakeet_df = parakeet_xqv - parakeet_xkv;")
    lines.append("          parakeet_sq += parakeet_df * parakeet_df;")
    lines.append("        }")
    lines.append("        parakeet_sv -= parakeet_ipa_gamma * parakeet_sq;")
  if has_bias:
    _emit_inline_stage_2d(
      em, plan.stages["bias"], "parakeet_gi", "parakeet_gj", "parakeet_bv", ct, idx_t, lines, "        "
    )
    lines.append("        parakeet_sv += parakeet_bsign * parakeet_bv;")
  lines.append("        bool parakeet_keep = true;")
  if has_mask_buf:
    lines.append("        if (!parakeet_tile_all_true) {")
    lines.append("          parakeet_keep = (parakeet_sh_mask[parakeet_r * 32 + parakeet_ic] != 0);")
    lines.append("          if (!parakeet_keep) parakeet_sv = parakeet_mfill;")
    lines.append("        }")
  elif has_mask_cond:
    assert plan.mask_index_vars is not None and plan.mask_cond is not None
    mi_v, mj_v = plan.mask_index_vars
    lines.append(f"        const {idx_t} {mi_v.name} = parakeet_gi;")
    lines.append(f"        const {idx_t} {mj_v.name} = parakeet_gj;")
    lines.append(f"        parakeet_keep = ({em.expr(plan.mask_cond)});")
    lines.append("        if (!parakeet_keep) parakeet_sv = parakeet_mfill;")
  if use_lse:
    lines.append(f"        parakeet_pv = {expf}(parakeet_sv - parakeet_sh_lse[parakeet_ic]);")
  else:
    lines.append(
      f"        parakeet_pv = {expf}(parakeet_sv - parakeet_sh_m[parakeet_ic]) / parakeet_sh_l[parakeet_ic];"
    )
  lines.append("        if (parakeet_keep) {")
  lines.append(
    f"          const {ct} parakeet_dsu = parakeet_pv * (parakeet_dp_acc[parakeet_c] - parakeet_sh_d[parakeet_ic]);"
  )
  if act_b and db_buf is not None:
    lines.append(
      f"          {em.data(db_buf)}[(parakeet_batch_id * parakeet_M + parakeet_gi) * parakeet_N + parakeet_gj] = parakeet_bsign * parakeet_dsu;"
    )
  if has_ipa and ((act_xq and dxq_buf is not None) or (act_xk and dxk_buf is not None)):
    lines.append(
      f"          const {ct} parakeet_dc_coef = ({_lit(-2.0, elt, is_cuda)} * parakeet_ipa_gamma) * parakeet_dsu;"
    )
    lines.append(f"          for ({idx_t} parakeet_cc = 0; parakeet_cc < parakeet_C; ++parakeet_cc) {{")
    _emit_inline_stage_2d(
      em, plan.stages["xq"], "parakeet_gi", "parakeet_cc", "parakeet_xqv2", ct, idx_t, lines, "            "
    )
    _emit_inline_stage_2d(
      em, plan.stages["xk"], "parakeet_gj", "parakeet_cc", "parakeet_xkv2", ct, idx_t, lines, "            "
    )
    lines.append(f"            const {ct} parakeet_gc = parakeet_dc_coef * (parakeet_xqv2 - parakeet_xkv2);")
    if act_xq and dxq_buf is not None:
      _emit_atomic_add(
        is_cuda,
        f"&{em.data(dxq_buf)}[(parakeet_batch_id * parakeet_M + parakeet_gi) * parakeet_C + parakeet_cc]",
        "parakeet_gc",
        elt,
        lines,
        "            ",
      )
    if act_xk and dxk_buf is not None:
      _emit_atomic_add(
        is_cuda,
        f"&{em.data(dxk_buf)}[(parakeet_batch_id * parakeet_N + parakeet_gj) * parakeet_C + parakeet_cc]",
        "-parakeet_gc",
        elt,
        lines,
        "            ",
      )
    lines.append("          }")
  lines.append("          parakeet_dsv = parakeet_dsu;")
  if plan.score_scale is not None:
    lines.append("          parakeet_dsv *= parakeet_scale;")
  lines.append("        }")
  lines.append("      }")
  lines.append(f"      parakeet_sh_p[parakeet_r * {s_pad} + parakeet_ic] = parakeet_pv;")
  lines.append("      parakeet_ds_reg[parakeet_c] = parakeet_dsv;")
  lines.append("    }")
  lines.append(f"    {barrier}")
  lines.append(
    f"    const {idx_t} parakeet_ilen = parakeet_M - parakeet_i0 < {MONOID_BM} ? parakeet_M - parakeet_i0 : {MONOID_BM};"
  )
  lines.append(
    f"    const {idx_t} parakeet_jlen = parakeet_N - parakeet_j0 < {MONOID_BN} ? parakeet_N - parakeet_j0 : {MONOID_BN};"
  )

  # 4. Accumulate dV[j, d] += sum_i P[j, i] * dO[i, d] (reuses parakeet_sh_a = dO when parakeet_kv_hoisted!)
  if act_v:
    lines.append("    if (parakeet_kv_hoisted) {")
    lines.append("      if (parakeet_gj < parakeet_N) {")
    lines.append(f"        for ({idx_t} parakeet_ii = 0; parakeet_ii < parakeet_ilen; ++parakeet_ii) {{")
    lines.append(f"          const {ct} parakeet_pv_i = parakeet_sh_p[parakeet_r * {s_pad} + parakeet_ii];")
    lines.append("          #pragma unroll")
    lines.append("          for (int parakeet_u = 0; parakeet_u < 16; ++parakeet_u) {")
    lines.append(
      f"            parakeet_dv_reg[parakeet_u] += parakeet_pv_i * parakeet_sh_a[parakeet_ii * {kv_fast_pad} + parakeet_u * 4 + parakeet_t];"
    )
    lines.append("          }")
    lines.append("        }")
    lines.append("      }")
    lines.append(f"      {barrier}")
    lines.append("    } else {")
    lines.append(f"      for ({idx_t} parakeet_d0 = 0; parakeet_d0 < parakeet_D; parakeet_d0 += {MONOID_BK}) {{")
    _emit_stage_load_2d(
      em,
      plan.stages["do"],
      "parakeet_sh_a",
      MONOID_BM,
      MONOID_BK,
      k_pad,
      "parakeet_i0",
      "parakeet_d0",
      "parakeet_M",
      "parakeet_D",
      ct,
      idx_t,
      lines,
      "        ",
      zero_lit,
    )
    lines.append(f"        {barrier}")
    lines.append("        for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
    lines.append("          const " + idx_t + " parakeet_dc = parakeet_c * 4 + parakeet_t;")
    lines.append("          const " + idx_t + " parakeet_gd = parakeet_d0 + parakeet_dc;")
    lines.append("          if (parakeet_gj < parakeet_N && parakeet_gd < parakeet_D) {")
    lines.append(f"            {ct} parakeet_acc = {zero_lit};")
    lines.append(f"            for ({idx_t} parakeet_ii = 0; parakeet_ii < parakeet_ilen; ++parakeet_ii) {{")
    lines.append(
      f"              parakeet_acc += parakeet_sh_p[parakeet_r * {s_pad} + parakeet_ii] * parakeet_sh_a[parakeet_ii * {k_pad} + parakeet_dc];"
    )
    lines.append("            }")
    lines.append(f"            if (parakeet_d0 < {MAX_REG_D}) {{")
    lines.append("              parakeet_dv_reg[(int)((parakeet_d0 >> 2) + parakeet_c)] += parakeet_acc;")
    lines.append("            } else {")
    lines.append(f"              {em.data(dv_buf)}[{dv_idx('parakeet_gj', 'parakeet_gd')}] += parakeet_acc;")
    lines.append("            }")
    lines.append("          }")
    lines.append("        }")
    lines.append(f"        {barrier}")
    lines.append("      }")
    lines.append("    }")

  # 5. Accumulate dK[j, k] += sum_i dS[j, i] * Q[i, k]  AND  dQ[i, k] += atomicAdd(sum_j dS[j, i] * K[j, k])
  # Stage dS[j, i] from registers into parakeet_sh_p (P is no longer needed!)
  if act_k or act_q:
    lines.append("    for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
    lines.append(
      f"      parakeet_sh_p[parakeet_r * {s_pad} + (parakeet_c * 4 + parakeet_t)] = parakeet_ds_reg[parakeet_c];"
    )
    lines.append("    }")
    lines.append(f"    {barrier}")
    lines.append("    if (parakeet_kv_hoisted) {")
    if act_k:
      if not use_separate_sh_q:
        _emit_stage_load_2d(
          em,
          plan.stages["q"],
          "parakeet_sh_a",
          MONOID_BM,
          64,
          kv_fast_pad,
          "parakeet_i0",
          "0",
          "parakeet_M",
          "parakeet_K",
          ct,
          idx_t,
          lines,
          "      ",
          zero_lit,
        )
        lines.append(f"      {barrier}")
      lines.append("      if (parakeet_gj < parakeet_N) {")
      lines.append(f"        for ({idx_t} parakeet_ii = 0; parakeet_ii < parakeet_ilen; ++parakeet_ii) {{")
      lines.append(f"          const {ct} parakeet_dsv_i = parakeet_sh_p[parakeet_r * {s_pad} + parakeet_ii];")
      lines.append("          #pragma unroll")
      lines.append("          for (int parakeet_u = 0; parakeet_u < 16; ++parakeet_u) {")
      lines.append(
        f"            parakeet_dk_reg[parakeet_u] += parakeet_dsv_i * {q_sh_name}[parakeet_ii * {kv_fast_pad} + parakeet_u * 4 + parakeet_t];"
      )
      lines.append("          }")
      lines.append("        }")
      lines.append("      }")
    if act_q:
      lines.append("      {")
      lines.append("        const " + idx_t + " parakeet_qi = parakeet_i0 + parakeet_r;")
      lines.append("        if (parakeet_qi < parakeet_M) {")
      lines.append("          const " + idx_t + " parakeet_qrow_flat = parakeet_batch_id * parakeet_M + parakeet_qi;")
      lines.append(f"          {ct} parakeet_dq_reg[16];")
      lines.append("          #pragma unroll")
      lines.append(
        f"          for (int parakeet_u = 0; parakeet_u < 16; ++parakeet_u) parakeet_dq_reg[parakeet_u] = {zero_lit};"
      )
      lines.append(f"          for ({idx_t} parakeet_jj = 0; parakeet_jj < parakeet_jlen; ++parakeet_jj) {{")
      lines.append(f"            const {ct} parakeet_dsv_j = parakeet_sh_p[parakeet_jj * {s_pad} + parakeet_r];")
      lines.append("            #pragma unroll")
      lines.append("            for (int parakeet_u = 0; parakeet_u < 16; ++parakeet_u) {")
      lines.append(
        f"              parakeet_dq_reg[parakeet_u] += parakeet_dsv_j * parakeet_sh_b[parakeet_jj * {kv_fast_pad} + parakeet_u * 4 + parakeet_t];"
      )
      lines.append("            }")
      lines.append("          }")
      lines.append("          #pragma unroll")
      lines.append("          for (int parakeet_u = 0; parakeet_u < 16; ++parakeet_u) {")
      lines.append("            const " + idx_t + " parakeet_gk = parakeet_u * 4 + parakeet_t;")
      lines.append("            if (parakeet_gk < parakeet_K) {")
      _emit_atomic_add(
        is_cuda,
        f"&{em.data(dq_buf)}[{dq_idx('parakeet_qi', 'parakeet_gk')}]",
        "parakeet_dq_reg[parakeet_u]",
        elt,
        lines,
        "              ",
      )
      lines.append("            }")
      lines.append("          }")
      lines.append("        }")
      lines.append("      }")
    lines.append(f"      {barrier}")
    lines.append("    } else {")
    lines.append(f"      for ({idx_t} parakeet_k0 = 0; parakeet_k0 < parakeet_K; parakeet_k0 += {MONOID_BK}) {{")
    if act_k:
      _emit_stage_load_2d(
        em,
        plan.stages["q"],
        "parakeet_sh_a",
        MONOID_BM,
        MONOID_BK,
        k_pad,
        "parakeet_i0",
        "parakeet_k0",
        "parakeet_M",
        "parakeet_K",
        ct,
        idx_t,
        lines,
        "        ",
        zero_lit,
      )
    if act_q:
      _emit_stage_load_2d(
        em,
        plan.stages["k"],
        "parakeet_sh_b",
        MONOID_BN,
        MONOID_BK,
        k_pad,
        "parakeet_j0",
        "parakeet_k0",
        "parakeet_N",
        "parakeet_K",
        ct,
        idx_t,
        lines,
        "        ",
        zero_lit,
      )
    lines.append(f"        {barrier}")
    if act_k:
      lines.append("        for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
      lines.append("          const " + idx_t + " parakeet_kc = parakeet_c * 4 + parakeet_t;")
      lines.append("          const " + idx_t + " parakeet_gk = parakeet_k0 + parakeet_kc;")
      lines.append("          if (parakeet_gj < parakeet_N && parakeet_gk < parakeet_K) {")
      lines.append(f"            {ct} parakeet_acc = {zero_lit};")
      lines.append(f"            for ({idx_t} parakeet_ii = 0; parakeet_ii < parakeet_ilen; ++parakeet_ii) {{")
      lines.append(
        f"              parakeet_acc += parakeet_sh_p[parakeet_r * {s_pad} + parakeet_ii] * parakeet_sh_a[parakeet_ii * {k_pad} + parakeet_kc];"
      )
      lines.append("            }")
      lines.append(f"            if (parakeet_k0 < {MAX_REG_D}) {{")
      lines.append("              parakeet_dk_reg[(int)((parakeet_k0 >> 2) + parakeet_c)] += parakeet_acc;")
      lines.append("            } else {")
      lines.append(f"              {em.data(dk_buf)}[{dk_idx('parakeet_gj', 'parakeet_gk')}] += parakeet_acc;")
      lines.append("            }")
      lines.append("          }")
      lines.append("        }")
    if act_q:
      lines.append("        {")
      lines.append("          const " + idx_t + " parakeet_qi = parakeet_i0 + parakeet_r;")
      lines.append("          if (parakeet_qi < parakeet_M) {")
      lines.append("            const " + idx_t + " parakeet_qrow_flat = parakeet_batch_id * parakeet_M + parakeet_qi;")
      lines.append("            for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
      lines.append("              const " + idx_t + " parakeet_kc = parakeet_c * 4 + parakeet_t;")
      lines.append("              const " + idx_t + " parakeet_gk = parakeet_k0 + parakeet_kc;")
      lines.append("              if (parakeet_gk < parakeet_K) {")
      lines.append(f"                {ct} parakeet_dqv = {zero_lit};")
      lines.append(f"                for ({idx_t} parakeet_jj = 0; parakeet_jj < parakeet_jlen; ++parakeet_jj) {{")
      lines.append(
        f"                  parakeet_dqv += parakeet_sh_p[parakeet_jj * {s_pad} + parakeet_r] * parakeet_sh_b[parakeet_jj * {k_pad} + parakeet_kc];"
      )
      lines.append("                }")
      _emit_atomic_add(
        is_cuda,
        f"&{em.data(dq_buf)}[{dq_idx('parakeet_qi', 'parakeet_gk')}]",
        "parakeet_dqv",
        elt,
        lines,
        "                ",
      )
      lines.append("              }")
      lines.append("            }")
      lines.append("          }")
      lines.append("        }")
    lines.append(f"        {barrier}")
    lines.append("      }")
    lines.append("    }")

  lines.append("  }")  # end i0 loop

  # Store register-accumulated dK and dV once to HBM!
  lines.append("  if (parakeet_gj < parakeet_N) {")
  if act_k:
    lines.append(f"    for (int parakeet_u = 0; parakeet_u < {MAX_REG_D // 4}; ++parakeet_u) {{")
    lines.append("      const " + idx_t + " parakeet_gk = parakeet_u * 4 + parakeet_t;")
    lines.append("      if (parakeet_gk < parakeet_K) {")
    lines.append(
      f"        {em.data(dk_buf)}[{dk_idx('parakeet_gj', 'parakeet_gk')}] {dk_store_op} parakeet_dk_reg[parakeet_u];"
    )
    lines.append("      }")
    lines.append("    }")
  if act_v:
    lines.append(f"    for (int parakeet_u = 0; parakeet_u < {MAX_REG_D // 4}; ++parakeet_u) {{")
    lines.append("      const " + idx_t + " parakeet_gd = parakeet_u * 4 + parakeet_t;")
    lines.append("      if (parakeet_gd < parakeet_D) {")
    lines.append(
      f"        {em.data(dv_buf)}[{dv_idx('parakeet_gj', 'parakeet_gd')}] {dv_store_op} parakeet_dv_reg[parakeet_u];"
    )
    lines.append("      }")
    lines.append("    }")
  lines.append("  }")
  if use_dyn_persistent:
    emit_c_dynamic_atomic_loop_end(lines, idx_t=idx_t, barrier=barrier)
  lines.append("}")

  bwd_static_smem = (
    (MONOID_BM * kv_fast_pad * (2 if use_separate_sh_q else 1))
    + MONOID_BN * kv_fast_pad * 2
    + MONOID_BN * s_pad
    + MONOID_BM * (2 if use_lse else 3)
  ) * elt.itemsize + (MONOID_BN * MONOID_BM if has_mask_buf else 0)
  written = {b.uid for b in plan.out_bufs.values()}
  grid_shape = [*plan.batch_shape, plan.n_dim, ir.Const(1, ops.I)]
  shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in grid_shape]
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={
      "tiled": {
        "bm": MONOID_BN,
        "bn": 1,
        "bk": MONOID_BK,
        "tm": 1,
        "tn": 1,
        "threads": MONOID_THREADS,
        "static_smem_bytes": bwd_static_smem,
        "regs_per_thread": 112,
        "elem_bytes": elt.itemsize,
        "persistent_mode": 2 if use_dyn_persistent else 0,
        "has_work_counter": use_dyn_persistent,
        "scheduler": "dynamic_atomic_persistent" if use_dyn_persistent else "direct_grid",
        "clc_scaffold": bool(is_cuda and sched.clc_scaffold),
        "shape": shape_meta,
      }
    },
  )


def _generate_monoid_lse(
  loop: ParLoop,
  plan: MonoidalTilePlan,
  free: list[Var],
  target: str,
  em: CFamilyEmitter,
  prelude: str,
  max_buffers: int | None,
) -> KernelPlan:
  """Generate 1-pass Cut Cross-Entropy / pairwise LogSumExp forward GPU kernel.

  Supports plain ``"dot"`` and ``"sqdist"`` contractions as well as general
  user-defined pairwise scores (``stages["score_elem"]``, ``stages["score_post"]``,
  ``stages["score"]``), weighted LSE (``stages["weight"]``), target gather,
  and fused ``row_sum`` outputs.
  """
  is_cuda = target == "cuda"
  elt = plan.elt
  ct = em.ctype(elt)
  zero_lit = _lit(0.0, elt, is_cuda)
  neg_inf = _lit(float("-inf"), elt, is_cuda)
  expf = _exp_fn(elt, is_cuda)
  logf = _log_fn(elt, is_cuda)
  fmax = _max_fn(elt, is_cuda)
  fmin = _min_fn(elt, is_cuda)

  scalars, bufs = _prepare_kernel_args(free, target, em, max_buffers)
  lines, idx_t, sh_qual, barrier, _ = _emit_header(em, target, prelude, scalars, bufs)
  lines.append(f"  const {idx_t} parakeet_M = ({idx_t})({em.expr(plan.m_dim)});")
  lines.append(f"  const {idx_t} parakeet_N = ({idx_t})({em.expr(plan.n_dim)});")
  lines.append(f"  const {idx_t} parakeet_K = ({idx_t})({em.expr(plan.k_dim)});")
  _emit_batch_unravel(em, plan, "parakeet_M", MONOID_BM, idx_t, lines)
  lines.append(f"  const {idx_t} parakeet_i0 = parakeet_blk_r * {MONOID_BM};")
  lines.append(f"  const {idx_t} parakeet_gi = parakeet_i0 + parakeet_r;")
  lines.append(f"  const {idx_t} parakeet_row_flat = parakeet_batch_id * parakeet_M + parakeet_gi;")
  if plan.score_scale is not None:
    lines.append(f"  const {ct} parakeet_scale = ({ct})({em.expr(plan.score_scale)});")
  has_ipa = (
    "xq" in plan.stages and "xk" in plan.stages and "ipa_gamma" in plan.aux_exprs and "ipa_c_dim" in plan.aux_exprs
  )
  if has_ipa:
    lines.append(f"  const {ct} parakeet_ipa_gamma = ({ct})({em.expr(plan.aux_exprs['ipa_gamma'])});")
    lines.append(f"  const {idx_t} parakeet_C = ({idx_t})({em.expr(plan.aux_exprs['ipa_c_dim'])});")
  has_bias = "bias" in plan.stages
  has_factored_hw = "h" in plan.stages and "w" in plan.stages
  has_row_sum = "row_sum" in plan.out_bufs

  k_pad = MONOID_BK + 1
  s_pad = MONOID_BN + 1
  if has_factored_hw:
    lines.append(f"  {sh_qual} {ct} parakeet_sh_a[{MONOID_BM * k_pad}];")
    lines.append(f"  {sh_qual} {ct} parakeet_sh_b[{MONOID_BN * k_pad}];")
  lines.append(f"  {sh_qual} {ct} parakeet_sh_s[{MONOID_BM * s_pad}];")
  lines.append(f"  {sh_qual} {ct} parakeet_sh_m[{MONOID_BM}];")
  lines.append(f"  {sh_qual} {ct} parakeet_sh_l[{MONOID_BM}];")
  lines.append(f"  {sh_qual} {ct} parakeet_sh_red[{MONOID_BM * 4}];")
  if has_row_sum:
    lines.append(f"  {sh_qual} {ct} parakeet_sh_rsum[{MONOID_BM}];")

  has_target = "target_buf" in plan.aux_exprs and "target_index" in plan.aux_exprs
  if has_target:
    tbuf = plan.aux_exprs["target_buf"]
    tidx = plan.aux_exprs["target_index"]
    assert isinstance(tbuf, Var)
    lines.append(f"  {sh_qual} {idx_t} parakeet_sh_tgt[{MONOID_BM}];")
    lines.append(f"  {sh_qual} {ct} parakeet_sh_pick[{MONOID_BM}];")
    lines.append("  if (parakeet_t == 0) {")
    lines.append(f"    parakeet_sh_pick[parakeet_r] = {zero_lit};")
    lines.append("    if (parakeet_gi < parakeet_M) {")
    t_orig = next(
      (x for x in ir.walk_expr(tidx) if isinstance(x, Var) and x.name.startswith(("lo_", "glo_"))),
      None,
    )
    if t_orig is not None:
      lines.append(f"      const {idx_t} {t_orig.name} = parakeet_gi;")
    lines.append(f"      {idx_t} parakeet_tv = ({idx_t}){em.data(tbuf)}[{em.expr(tidx)}];")
    lines.append("      if (parakeet_tv < 0) parakeet_tv += parakeet_N;")
    lines.append("      parakeet_sh_tgt[parakeet_r] = parakeet_tv;")
    lines.append("    } else {")
    lines.append("      parakeet_sh_tgt[parakeet_r] = -1;")
    lines.append("    }")
    lines.append("  }")

  lines.append("  if (parakeet_t == 0) {")
  lines.append(f"    parakeet_sh_m[parakeet_r] = {neg_inf};")
  lines.append(f"    parakeet_sh_l[parakeet_r] = {zero_lit};")
  if has_row_sum:
    lines.append(f"    parakeet_sh_rsum[parakeet_r] = {zero_lit};")
  lines.append("  }")
  lines.append(f"  {barrier}")

  lines.append(f"  for ({idx_t} parakeet_j0 = 0; parakeet_j0 < parakeet_N; parakeet_j0 += {MONOID_BN}) {{")
  _emit_score_tile_eval(
    em,
    plan,
    "h",
    "w",
    "parakeet_N",
    ct,
    idx_t,
    zero_lit,
    fmax,
    fmin,
    barrier,
    k_pad,
    65,
    False,
    lines,
  )

  lines.append(f"    {ct} parakeet_lmax = {neg_inf};")
  if has_row_sum:
    lines.append(f"    {ct} parakeet_lrsum = {zero_lit};")
  lines.append("    for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
  lines.append(f"      const {idx_t} parakeet_jc = parakeet_c * 4 + parakeet_t;")
  lines.append(f"      const {idx_t} parakeet_gj = parakeet_j0 + parakeet_jc;")
  lines.append(f"      {ct} parakeet_sv = {neg_inf};")
  lines.append("      if (parakeet_gi < parakeet_M && parakeet_gj < parakeet_N) {")
  lines.append("        parakeet_sv = parakeet_s_acc[parakeet_c];")
  _emit_score_post_and_mask(em, plan, ct, idx_t, zero_lit, has_ipa, has_bias, False, False, lines, "        ")
  if has_target:
    lines.append("        if (parakeet_gj == parakeet_sh_tgt[parakeet_r]) parakeet_sh_pick[parakeet_r] = parakeet_sv;")
  if has_row_sum:
    lines.append("        parakeet_lrsum += parakeet_sv;")
  lines.append(f"        parakeet_lmax = {fmax}(parakeet_lmax, parakeet_sv);")
  lines.append("      }")
  lines.append(f"      parakeet_sh_s[parakeet_r * {s_pad} + parakeet_jc] = parakeet_sv;")
  lines.append("    }")

  _emit_online_row_monoid_update(
    em,
    plan,
    ct,
    idx_t,
    zero_lit,
    expf,
    fmax,
    s_pad,
    "0",
    "parakeet_N",
    barrier,
    lines,
    store_p_to_sh_s=False,
    emit_alpha=False,
  )
  lines.append(f"    {barrier}")
  if has_row_sum:
    lines.append("    parakeet_sh_red[parakeet_r * 4 + parakeet_t] = parakeet_lrsum;")
    lines.append(f"    {barrier}")
    lines.append("    if (parakeet_t == 0 && parakeet_gi < parakeet_M) {")
    lines.append(
      "      parakeet_sh_rsum[parakeet_r] += (parakeet_sh_red[parakeet_r*4] + parakeet_sh_red[parakeet_r*4+1] + parakeet_sh_red[parakeet_r*4+2] + parakeet_sh_red[parakeet_r*4+3]);"
    )
    lines.append("    }")
    lines.append(f"    {barrier}")
  lines.append("  }")

  lines.append("  if (parakeet_t == 0 && parakeet_gi < parakeet_M) {")
  lines.append(f"    const {ct} parakeet_lse = parakeet_sh_m[parakeet_r] + {logf}(parakeet_sh_l[parakeet_r]);")
  if "m" in plan.out_bufs:
    lines.append(f"    {em.data(plan.out_bufs['m'])}[parakeet_row_flat] = parakeet_sh_m[parakeet_r];")
  if "l" in plan.out_bufs:
    lines.append(f"    {em.data(plan.out_bufs['l'])}[parakeet_row_flat] = parakeet_sh_l[parakeet_r];")
  if "out" in plan.out_bufs and has_target:
    lines.append(
      f"    {em.data(plan.out_bufs['out'])}[parakeet_row_flat] = parakeet_sh_pick[parakeet_r] - parakeet_lse;"
    )
  if "lse_sub_picked" in plan.out_bufs and has_target:
    lines.append(
      f"    {em.data(plan.out_bufs['lse_sub_picked'])}[parakeet_row_flat] = parakeet_lse - parakeet_sh_pick[parakeet_r];"
    )
  if "picked_sub_m" in plan.out_bufs and has_target:
    lines.append(
      f"    {em.data(plan.out_bufs['picked_sub_m'])}[parakeet_row_flat] = parakeet_sh_pick[parakeet_r] - parakeet_sh_m[parakeet_r];"
    )
  if "picked" in plan.out_bufs and has_target:
    lines.append(f"    {em.data(plan.out_bufs['picked'])}[parakeet_row_flat] = parakeet_sh_pick[parakeet_r];")
  if "lse" in plan.out_bufs:
    lines.append(f"    {em.data(plan.out_bufs['lse'])}[parakeet_row_flat] = parakeet_lse;")
  if has_row_sum:
    rscale = plan.aux_exprs.get("row_sum_scale")
    if rscale is not None:
      lines.append(
        f"    {em.data(plan.out_bufs['row_sum'])}[parakeet_row_flat] = parakeet_sh_rsum[parakeet_r] * ({ct})({em.expr(rscale)});"
      )
    else:
      lines.append(f"    {em.data(plan.out_bufs['row_sum'])}[parakeet_row_flat] = parakeet_sh_rsum[parakeet_r];")
  lines.append("  }")
  lines.append("}")
  lse_static_smem = (
    ((MONOID_BM + MONOID_BN) * k_pad if has_factored_hw else 0)
    + MONOID_BM * s_pad
    + MONOID_BM * (6 + (1 if has_row_sum else 0) + (1 if has_target else 0))
  ) * elt.itemsize + (MONOID_BM * 8 if has_target else 0)
  return _make_monoidal_kernel_plan(
    loop,
    lines,
    scalars,
    bufs,
    em,
    plan.out_bufs,
    plan.batch_shape,
    plan.m_dim,
    extra_tiled={
      "static_smem_bytes": lse_static_smem,
      "regs_per_thread": 80,
      "elem_bytes": elt.itemsize,
    },
  )


def _generate_cce_bwd(
  loop: ParLoop,
  plan: MonoidalTilePlan,
  free: list[Var],
  target: str,
  em: CFamilyEmitter,
  prelude: str,
  max_buffers: int | None,
  profile: TargetProfile | None = None,
) -> KernelPlan:
  """Generate SRAM-recomputed Cut Cross-Entropy backward GPU kernel (outer vocab tiles)."""
  is_cuda = target == "cuda"
  elt = plan.elt
  ct = em.ctype(elt)
  zero_lit = _lit(0.0, elt, is_cuda)
  one_lit = _lit(1.0, elt, is_cuda)
  expf = _exp_fn(elt, is_cuda)

  scalars, bufs = _prepare_kernel_args(free, target, em, max_buffers)

  # 2D grid over (ceil(M / 128), ceil(N / 32)): saturates SMs even when V is small (e.g. V=65)!
  cce_m_chunk = 128
  cce_elem_bytes = max(elt.bits // 8, 1)
  cce_k_hint = int(plan.k_dim.value) if isinstance(plan.k_dim, ir.Const) else None
  swizzle_group = choose_l2_swizzle_group(profile, cce_m_chunk, MONOID_BN, cce_elem_bytes, k_hint=cce_k_hint)
  lines, idx_t, sh_qual, barrier, _ = _emit_header(em, target, prelude, scalars, bufs, need_atomic_f32=True)
  lines.append(f"  const {idx_t} parakeet_M = ({idx_t})({em.expr(plan.m_dim)});")
  lines.append(f"  const {idx_t} parakeet_N = ({idx_t})({em.expr(plan.n_dim)});")
  lines.append(f"  const {idx_t} parakeet_K = ({idx_t})({em.expr(plan.k_dim)});")
  lines.append(f"  const {idx_t} parakeet_nb_n = (parakeet_N + {MONOID_BN - 1}) / {MONOID_BN};")
  lines.append(f"  const {idx_t} parakeet_nb_m = (parakeet_M + {cce_m_chunk - 1}) / {cce_m_chunk};")
  emit_c_snake_tile_coords("parakeet_blk", "parakeet_nb_m", "parakeet_nb_n", idx_t, swizzle_group, lines)
  lines.append(f"  const {idx_t} parakeet_j0 = parakeet_blk_n * {MONOID_BN};")
  lines.append(f"  const {idx_t} parakeet_m_start = parakeet_blk_m * {cce_m_chunk};")
  lines.append(
    f"  const {idx_t} parakeet_m_end = parakeet_m_start + {cce_m_chunk} < parakeet_M ? parakeet_m_start + {cce_m_chunk} : parakeet_M;"
  )
  lines.append(f"  const {idx_t} parakeet_gv = parakeet_j0 + parakeet_r;")

  dh_buf = plan.out_bufs.get("dh")
  dw_buf = plan.out_bufs.get("dw")
  lse_buf = plan.aux_exprs.get("lse_buf")
  lse_off = plan.aux_exprs.get("lse_offset")
  m_buf = plan.aux_exprs.get("m_buf")
  m_off = plan.aux_exprs.get("m_offset")
  l_buf = plan.aux_exprs.get("l_buf")
  l_off = plan.aux_exprs.get("l_offset")
  g_buf = plan.aux_exprs["g_buf"]
  g_off = plan.aux_exprs["g_offset"]
  t_buf = plan.aux_exprs["target_buf"]
  t_off = plan.aux_exprs["target_offset"]
  assert (
    isinstance(g_buf, Var)
    and isinstance(t_buf, Var)
    and (isinstance(lse_buf, Var) or (isinstance(m_buf, Var) and isinstance(l_buf, Var)))
  )
  act_h = int(plan.aux_exprs["active_h"].value) if isinstance(plan.aux_exprs.get("active_h"), ir.Const) else 1
  act_w = int(plan.aux_exprs["active_w"].value) if isinstance(plan.aux_exprs.get("active_w"), ir.Const) else 1

  s_pad = MONOID_BM + 1
  k_pad = MONOID_BK + 1
  lines.append(f"  {sh_qual} {ct} parakeet_sh_a[{MONOID_BM * k_pad}];")
  lines.append(f"  {sh_qual} {ct} parakeet_sh_b[{MONOID_BN * k_pad}];")
  use_lse = isinstance(lse_buf, Var) and lse_off is not None
  lines.append(f"  {sh_qual} {ct} parakeet_sh_dl[{MONOID_BN * s_pad}];")  # dlog[v, i]
  if use_lse:
    lines.append(f"  {sh_qual} {ct} parakeet_sh_lse[{MONOID_BM}];")
  else:
    lines.append(f"  {sh_qual} {ct} parakeet_sh_m[{MONOID_BM}];")
    lines.append(f"  {sh_qual} {ct} parakeet_sh_l[{MONOID_BM}];")
  lines.append(f"  {sh_qual} {ct} parakeet_sh_g[{MONOID_BM}];")
  lines.append(f"  {sh_qual} {idx_t} parakeet_sh_tgt[{MONOID_BM}];")

  lines.append(f"  {ct} parakeet_dw_reg[{MAX_REG_D // 4}];")
  lines.append(
    f"  for (int parakeet_u = 0; parakeet_u < {MAX_REG_D // 4}; ++parakeet_u) parakeet_dw_reg[parakeet_u] = {zero_lit};"
  )

  lines.append(
    f"  for ({idx_t} parakeet_i0 = parakeet_m_start; parakeet_i0 < parakeet_m_end; parakeet_i0 += {MONOID_BM}) {{"
  )
  lines.append(f"    if (parakeet_tid < {MONOID_BM}) {{")
  lines.append("      const " + idx_t + " parakeet_qi = parakeet_i0 + parakeet_tid;")
  lines.append("      if (parakeet_qi < parakeet_m_end) {")
  if use_lse:
    assert isinstance(lse_buf, Var) and lse_off is not None
    lines.append(
      f"        parakeet_sh_lse[parakeet_tid] = {em.data(lse_buf)}[({idx_t})({em.expr(lse_off)}) + parakeet_qi];"
    )
  else:
    assert isinstance(m_buf, Var) and m_off is not None and isinstance(l_buf, Var) and l_off is not None
    lines.append(f"        parakeet_sh_m[parakeet_tid] = {em.data(m_buf)}[({idx_t})({em.expr(m_off)}) + parakeet_qi];")
    lines.append(f"        parakeet_sh_l[parakeet_tid] = {em.data(l_buf)}[({idx_t})({em.expr(l_off)}) + parakeet_qi];")
  lines.append(f"        parakeet_sh_g[parakeet_tid] = {em.data(g_buf)}[({idx_t})({em.expr(g_off)}) + parakeet_qi];")
  lines.append(f"        {idx_t} parakeet_tv = ({idx_t}){em.data(t_buf)}[({idx_t})({em.expr(t_off)}) + parakeet_qi];")
  lines.append("        if (parakeet_tv < 0) parakeet_tv += parakeet_N;")
  lines.append("        parakeet_sh_tgt[parakeet_tid] = parakeet_tv;")
  lines.append("      } else {")
  if use_lse:
    lines.append(
      f"        parakeet_sh_lse[parakeet_tid] = {zero_lit}; parakeet_sh_g[parakeet_tid] = {zero_lit}; parakeet_sh_tgt[parakeet_tid] = -1;"
    )
  else:
    lines.append(
      f"        parakeet_sh_m[parakeet_tid] = {zero_lit}; parakeet_sh_l[parakeet_tid] = {one_lit}; parakeet_sh_g[parakeet_tid] = {zero_lit}; parakeet_sh_tgt[parakeet_tid] = -1;"
    )
  lines.append("      }")
  lines.append("    }")
  lines.append(f"    {barrier}")

  # 1. Recompute S[v, i] = H[i] . W[:, v]
  lines.append(f"    {ct} parakeet_s_acc[8];")
  lines.append(f"    for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) parakeet_s_acc[parakeet_c] = {zero_lit};")
  lines.append(f"    for ({idx_t} parakeet_k0 = 0; parakeet_k0 < parakeet_K; parakeet_k0 += {MONOID_BK}) {{")
  _emit_stage_load_2d(
    em,
    plan.stages["h"],
    "parakeet_sh_a",
    MONOID_BM,
    MONOID_BK,
    k_pad,
    "parakeet_i0",
    "parakeet_k0",
    "parakeet_m_end",
    "parakeet_K",
    ct,
    idx_t,
    lines,
    "      ",
    zero_lit,
  )
  _emit_stage_load_2d(
    em,
    plan.stages["w"],
    "parakeet_sh_b",
    MONOID_BN,
    MONOID_BK,
    k_pad,
    "parakeet_j0",
    "parakeet_k0",
    "parakeet_N",
    "parakeet_K",
    ct,
    idx_t,
    lines,
    "      ",
    zero_lit,
  )
  lines.append(f"      {barrier}")
  lines.append(
    f"      const {idx_t} parakeet_klen = parakeet_K - parakeet_k0 < {MONOID_BK} ? parakeet_K - parakeet_k0 : {MONOID_BK};"
  )
  lines.append("      for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
  lines.append("        const " + idx_t + " parakeet_ic = parakeet_c * 4 + parakeet_t;")
  lines.append(f"        {ct} parakeet_dot = parakeet_s_acc[parakeet_c];")
  lines.append(f"        for ({idx_t} parakeet_kk = 0; parakeet_kk < parakeet_klen; ++parakeet_kk) {{")
  lines.append(
    f"          parakeet_dot += parakeet_sh_a[parakeet_ic * {k_pad} + parakeet_kk] * parakeet_sh_b[parakeet_r * {k_pad} + parakeet_kk];"
  )
  lines.append("        }")
  lines.append("        parakeet_s_acc[parakeet_c] = parakeet_dot;")
  lines.append("      }")
  lines.append(f"      {barrier}")
  lines.append("    }")

  # 2. dlog[v, i] = g[i] * ((v == tgt[i] ? 1 : 0) - exp(S[v, i] - lse[i]))
  lines.append("    for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
  lines.append("      const " + idx_t + " parakeet_ic = parakeet_c * 4 + parakeet_t;")
  lines.append("      const " + idx_t + " parakeet_gi = parakeet_i0 + parakeet_ic;")
  lines.append(f"      {ct} parakeet_dl = {zero_lit};")
  lines.append("      if (parakeet_gi < parakeet_m_end && parakeet_gv < parakeet_N) {")
  if use_lse:
    lines.append(f"        const {ct} parakeet_pv = {expf}(parakeet_s_acc[parakeet_c] - parakeet_sh_lse[parakeet_ic]);")
  else:
    lines.append(
      f"        const {ct} parakeet_pv = {expf}(parakeet_s_acc[parakeet_c] - parakeet_sh_m[parakeet_ic]) / parakeet_sh_l[parakeet_ic];"
    )
  lines.append(
    f"        parakeet_dl = parakeet_sh_g[parakeet_ic] * ((parakeet_gv == parakeet_sh_tgt[parakeet_ic] ? {one_lit} : {zero_lit}) - parakeet_pv);"
  )
  lines.append("      }")
  lines.append(f"      parakeet_sh_dl[parakeet_r * {s_pad} + parakeet_ic] = parakeet_dl;")
  lines.append("    }")
  lines.append(f"    {barrier}")
  lines.append(
    f"    const {idx_t} parakeet_ilen = parakeet_m_end - parakeet_i0 < {MONOID_BM} ? parakeet_m_end - parakeet_i0 : {MONOID_BM};"
  )
  lines.append(
    f"    const {idx_t} parakeet_jlen = parakeet_N - parakeet_j0 < {MONOID_BN} ? parakeet_N - parakeet_j0 : {MONOID_BN};"
  )

  # 3. Accumulate dW[k, v] += sum_i dlog[v, i] * H[i, k] AND dH[i, k] += atomicAdd(sum_v dlog[v, i] * W[k, v])
  lines.append(f"    for ({idx_t} parakeet_k0 = 0; parakeet_k0 < parakeet_K; parakeet_k0 += {MONOID_BK}) {{")
  if act_w:
    _emit_stage_load_2d(
      em,
      plan.stages["h"],
      "parakeet_sh_a",
      MONOID_BM,
      MONOID_BK,
      k_pad,
      "parakeet_i0",
      "parakeet_k0",
      "parakeet_m_end",
      "parakeet_K",
      ct,
      idx_t,
      lines,
      "      ",
      zero_lit,
    )
  if act_h:
    _emit_stage_load_2d(
      em,
      plan.stages["w"],
      "parakeet_sh_b",
      MONOID_BN,
      MONOID_BK,
      k_pad,
      "parakeet_j0",
      "parakeet_k0",
      "parakeet_N",
      "parakeet_K",
      ct,
      idx_t,
      lines,
      "      ",
      zero_lit,
    )
  lines.append(f"      {barrier}")
  if act_w:
    lines.append("      for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
    lines.append("        const " + idx_t + " parakeet_kc = parakeet_c * 4 + parakeet_t;")
    lines.append("        const " + idx_t + " parakeet_gk = parakeet_k0 + parakeet_kc;")
    lines.append("        if (parakeet_gv < parakeet_N && parakeet_gk < parakeet_K) {")
    lines.append(f"          {ct} parakeet_acc = {zero_lit};")
    lines.append(f"          for ({idx_t} parakeet_ii = 0; parakeet_ii < parakeet_ilen; ++parakeet_ii) {{")
    lines.append(
      f"            parakeet_acc += parakeet_sh_dl[parakeet_r * {s_pad} + parakeet_ii] * parakeet_sh_a[parakeet_ii * {k_pad} + parakeet_kc];"
    )
    lines.append("          }")
    lines.append(f"          if (parakeet_k0 < {MAX_REG_D}) {{")
    lines.append("            parakeet_dw_reg[(int)((parakeet_k0 >> 2) + parakeet_c)] += parakeet_acc;")
    lines.append("          } else {")
    _emit_atomic_add(
      is_cuda, f"&{em.data(dw_buf)}[parakeet_gk * parakeet_N + parakeet_gv]", "parakeet_acc", elt, lines, "            "
    )
    lines.append("          }")
    lines.append("        }")
    lines.append("      }")
  if act_h:
    lines.append("      {")
    lines.append("        const " + idx_t + " parakeet_qi = parakeet_i0 + parakeet_r;")
    lines.append("        if (parakeet_qi < parakeet_m_end) {")
    lines.append("          for (int parakeet_c = 0; parakeet_c < 8; ++parakeet_c) {")
    lines.append("            const " + idx_t + " parakeet_kc = parakeet_c * 4 + parakeet_t;")
    lines.append("            const " + idx_t + " parakeet_gk = parakeet_k0 + parakeet_kc;")
    lines.append("            if (parakeet_gk < parakeet_K) {")
    lines.append(f"              {ct} parakeet_dhv = {zero_lit};")
    lines.append(f"              for ({idx_t} parakeet_jj = 0; parakeet_jj < parakeet_jlen; ++parakeet_jj) {{")
    lines.append(
      f"                parakeet_dhv += parakeet_sh_dl[parakeet_jj * {s_pad} + parakeet_r] * parakeet_sh_b[parakeet_jj * {k_pad} + parakeet_kc];"
    )
    lines.append("              }")
    _emit_atomic_add(
      is_cuda,
      f"&{em.data(dh_buf)}[parakeet_qi * parakeet_K + parakeet_gk]",
      "parakeet_dhv",
      elt,
      lines,
      "              ",
    )
    lines.append("            }")
    lines.append("          }")
    lines.append("        }")
    lines.append("      }")
  lines.append(f"      {barrier}")
  lines.append("    }")
  lines.append("  }")  # end i0 loop

  if act_w:
    lines.append("  if (parakeet_gv < parakeet_N) {")
    lines.append(f"    for (int parakeet_u = 0; parakeet_u < {MAX_REG_D // 4}; ++parakeet_u) {{")
    lines.append("      const " + idx_t + " parakeet_gk = parakeet_u * 4 + parakeet_t;")
    lines.append("      if (parakeet_gk < parakeet_K) {")
    _emit_atomic_add(
      is_cuda,
      f"&{em.data(dw_buf)}[parakeet_gk * parakeet_N + parakeet_gv]",
      "parakeet_dw_reg[parakeet_u]",
      elt,
      lines,
      "        ",
    )
    lines.append("      }")
    lines.append("    }")
    lines.append("  }")
  lines.append("}")

  cce_bwd_static_smem = (
    (MONOID_BM + MONOID_BN) * k_pad + MONOID_BN * s_pad + MONOID_BM * (2 if use_lse else 3)
  ) * elt.itemsize + MONOID_BM * 8
  written = {b.uid for b in plan.out_bufs.values()}
  grid_shape = [plan.m_dim, plan.n_dim]
  shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in grid_shape]
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={
      "tiled": {
        "bm": cce_m_chunk,
        "bn": MONOID_BN,
        "bk": MONOID_BK,
        "tm": 1,
        "tn": 1,
        "threads": MONOID_THREADS,
        "static_smem_bytes": cce_bwd_static_smem,
        "regs_per_thread": 112,
        "elem_bytes": elt.itemsize,
        "swizzle_group": swizzle_group,
        "shape": shape_meta,
      }
    },
  )


def _use_monoidal_matrix_unit(plan: MonoidalTilePlan, target: str, profile: TargetProfile | None) -> bool:
  """True when ``plan`` can use hardware matrix units (Metal ``32x32x32``
  ``simdgroup_matrix`` or CUDA ``64x32x32`` / ``64x64`` Tensor Cores)."""
  if profile is None or (profile.matrix_unit is None and not profile.matrix_units):
    return False
  if plan.elt != Float32 or plan.score_op != "dot":
    return False
  if any(k in plan.stages for k in ("score_elem", "score_post", "score", "weight")):
    return False
  if "direct_weight" in plan.aux_exprs or "row_sum" in plan.out_bufs or "picked" in plan.out_bufs:
    return False
  if target == "metal":
    return profile.matrix_unit is not None and profile.matrix_unit.kind == "simdgroup_matrix"
  if target == "cuda":
    cc = profile.compute_capability
    has_wmma = profile.matrix_unit is not None and profile.matrix_unit.kind == "wmma" and (cc == (0, 0) or cc >= (8, 0))
    has_modern = any(u.kind in ("wgmma", "tcgen05") for u in profile.matrix_units) and cc >= (9, 0)
    return (has_wmma or has_modern) and profile.tensor_cores
  return False


def _derive_mm_law5_guards(
  plan: MonoidalTilePlan,
  bm: int = MM_BM,
  bn: int = MM_BN,
) -> tuple[ir.Expr | None, ir.Expr | None, tuple[Var, Var] | None]:
  """Re-derive Law 5 tile-interval guards for ``(bm, bn)`` from ``plan.mask_cond``."""
  if plan.mask_cond is None or plan.mask_index_vars is None:
    return None, None, None
  mi_v, mj_v = plan.mask_index_vars
  i0, j0 = (
    plan.tile_origin_vars
    if plan.tile_origin_vars is not None
    else (Var("parakeet_ti0", ops.I), Var("parakeet_tj0", ops.I))
  )
  iv_map = {
    mi_v.uid: TileInterval(i0, ops.iadd(i0, ir.Const(bm - 1, ops.I))),
    mj_v.uid: TileInterval(j0, ops.iadd(j0, ir.Const(bn - 1, ops.I))),
  }
  af, at = tile_predicate_guards(plan.mask_cond, iv_map, IndexFacts())
  af_out = None if (isinstance(af, ir.Const) and not af.value) else af
  at_out = None if (isinstance(at, ir.Const) and not at.value) else at
  if af_out is None and at_out is None:
    return None, None, None
  return af_out, at_out, (i0, j0)


def _emit_mm_stage_load_2d(
  em: CFamilyEmitter,
  st: TileStage,
  sh_name: str,
  r_size: int,
  c_size: int,
  out_stride: int,
  r0_expr: str,
  c0_expr: str,
  r_lim: str,
  c_lim: str,
  idx_t: str,
  lines: list[str],
  pad: str,
  zero_lit: str,
  transpose: bool = False,
  is_cuda: bool = False,
  to_tf32: bool = False,
  cp_async: bool = False,
  swizzle_v: bool = False,
  swiz128: bool = False,
  round_tf32: bool = False,
) -> None:
  """Cooperatively load ``r_size x c_size`` tile of ``st`` into shared memory
  (optionally transposed as ``sh[c * out_stride + r]``). Uses 128-bit ``float4``
  or ``cp.async.cg`` DMA loads on CUDA whenever the stage is row-major contiguous.
  When ``to_tf32=True`` (CUDA only), converts each float to TF32 bits in-flight before
  storing into shared memory so inner MMA loops need zero ``cvt.rna.tf32.f32``.
  When ``swizzle_v=True`` (CUDA only), applies ``parakeet_lc ^ ((parakeet_lr & 3) << 3)``
  via :data:`_FLASH_V_SWIZZLE` for bank-conflict-free transposed V reads.
  When ``swiz128=True`` (CUDA SM90a/SM100a direct FlashAttention-4 staging), loads
  directly into 1024B-aligned 2-slab 128B-swizzled ``64x32`` SMEM (optionally
  transposed for ``V^T``) with optional hardware RTNE ``parakeet_round_tf32_f32``."""
  if is_cuda and swiz128:
    assert c_size in (32, 64) and r_size == 64
    unit = _extract_unit_stride_load(st, st.index[1])
    if unit is not None and c_size % 4 == 0:
      u_buf, u_prep, u_idx = unit
      chunks_per_row = c_size // 4
      chunks_shift = chunks_per_row.bit_length() - 1
      total_chunks = r_size * chunks_per_row
      b_ptr = em.data(u_buf)
      lines.append(
        f"{pad}for ({idx_t} parakeet_l = parakeet_tid; parakeet_l < {total_chunks}; parakeet_l += {MM_THREADS}) {{"
      )
      lines.append(f"{pad}  const {idx_t} parakeet_lr = parakeet_l >> {chunks_shift};")
      lines.append(f"{pad}  const {idx_t} parakeet_lc = (parakeet_l & {chunks_per_row - 1}) << 2;")
      lines.append(f"{pad}  const {idx_t} {st.index[0].name} = {r0_expr} + parakeet_lr;")
      lines.append(f"{pad}  const {idx_t} {st.index[1].name} = {c0_expr} + parakeet_lc;")
      if not transpose:
        lines.append(
          f"{pad}  const {idx_t} parakeet_sl = (parakeet_lc >> 5) * 2048 + parakeet_lr * 32 + ((parakeet_lc & 31) ^ ((parakeet_lr & 7) << 2));"
        )
        lines.append(f"{pad}  float* parakeet_sp = &{sh_name}[parakeet_sl];")
        lines.append(f"{pad}  if ({st.index[0].name} < {r_lim}) {{")
        _emit_decl_locals(em, u_prep, {st.index[0].uid, st.index[1].uid}, lines, pad + "    ")
        em.block(u_prep, lines, (len(pad) + 4) // 2)
        lines.append(f"{pad}    const {idx_t} parakeet_goff = ({idx_t})({em.expr(u_idx)});")
        lines.append(f"{pad}    if ({st.index[1].name} + 3 < {c_lim}) {{")
        lines.append(f"{pad}      const float* parakeet_gp = &{b_ptr}[parakeet_goff];")
        lines.append(f"{pad}      float4 parakeet_v4;")
        lines.append(f"{pad}      if ((((unsigned long long)parakeet_gp) & 15ULL) == 0ULL) {{")
        lines.append(f"{pad}        parakeet_v4 = *(const float4*)parakeet_gp;")
        lines.append(f"{pad}      }} else {{")
        lines.append(
          f"{pad}        parakeet_v4 = make_float4(parakeet_gp[0], parakeet_gp[1], parakeet_gp[2], parakeet_gp[3]);"
        )
        lines.append(f"{pad}      }}")
        if round_tf32:
          lines.append(
            f"{pad}      *(float4*)parakeet_sp = make_float4(parakeet_round_tf32_f32(parakeet_v4.x), "
            "parakeet_round_tf32_f32(parakeet_v4.y), parakeet_round_tf32_f32(parakeet_v4.z), parakeet_round_tf32_f32(parakeet_v4.w));"
          )
        else:
          lines.append(f"{pad}      *(float4*)parakeet_sp = parakeet_v4;")
        lines.append(f"{pad}    }} else {{")
        lines.append(f"{pad}      #pragma unroll")
        lines.append(f"{pad}      for (int parakeet_v = 0; parakeet_v < 4; ++parakeet_v) {{")
        raw_e = f"{b_ptr}[parakeet_goff + parakeet_v]"
        val_e = f"parakeet_round_tf32_f32({raw_e})" if round_tf32 else raw_e
        lines.append(
          f"{pad}        parakeet_sp[parakeet_v] = (({st.index[1].name} + parakeet_v) < {c_lim}) ? {val_e} : 0.0f;"
        )
        lines.append(f"{pad}      }}")
        lines.append(f"{pad}    }}")
        lines.append(f"{pad}  }} else {{")
        lines.append(f"{pad}    *(float4*)parakeet_sp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);")
        lines.append(f"{pad}  }}")
      else:
        lines.append(f"{pad}  const {idx_t} parakeet_tsl = (parakeet_lr >> 5) * 2048;")
        lines.append(f"{pad}  const {idx_t} parakeet_tlj = parakeet_lr & 31;")
        lines.append(
          f"{pad}  float parakeet_tv0 = 0.0f, parakeet_tv1 = 0.0f, parakeet_tv2 = 0.0f, parakeet_tv3 = 0.0f;"
        )
        lines.append(f"{pad}  if ({st.index[0].name} < {r_lim}) {{")
        _emit_decl_locals(em, u_prep, {st.index[0].uid, st.index[1].uid}, lines, pad + "    ")
        em.block(u_prep, lines, (len(pad) + 4) // 2)
        lines.append(f"{pad}    const {idx_t} parakeet_goff = ({idx_t})({em.expr(u_idx)});")
        lines.append(f"{pad}    if ({st.index[1].name} + 3 < {c_lim}) {{")
        lines.append(f"{pad}      const float* parakeet_gp = &{b_ptr}[parakeet_goff];")
        lines.append(f"{pad}      if ((((unsigned long long)parakeet_gp) & 15ULL) == 0ULL) {{")
        lines.append(f"{pad}        const float4 parakeet_v4 = *(const float4*)parakeet_gp;")
        if round_tf32:
          lines.append(
            f"{pad}        parakeet_tv0 = parakeet_round_tf32_f32(parakeet_v4.x); parakeet_tv1 = parakeet_round_tf32_f32(parakeet_v4.y);"
          )
          lines.append(
            f"{pad}        parakeet_tv2 = parakeet_round_tf32_f32(parakeet_v4.z); parakeet_tv3 = parakeet_round_tf32_f32(parakeet_v4.w);"
          )
        else:
          lines.append(
            f"{pad}        parakeet_tv0 = parakeet_v4.x; parakeet_tv1 = parakeet_v4.y; parakeet_tv2 = parakeet_v4.z; parakeet_tv3 = parakeet_v4.w;"
          )
        lines.append(f"{pad}      }} else {{")
        if round_tf32:
          lines.append(
            f"{pad}        parakeet_tv0 = parakeet_round_tf32_f32(parakeet_gp[0]); parakeet_tv1 = parakeet_round_tf32_f32(parakeet_gp[1]);"
          )
          lines.append(
            f"{pad}        parakeet_tv2 = parakeet_round_tf32_f32(parakeet_gp[2]); parakeet_tv3 = parakeet_round_tf32_f32(parakeet_gp[3]);"
          )
        else:
          lines.append(
            f"{pad}        parakeet_tv0 = parakeet_gp[0]; parakeet_tv1 = parakeet_gp[1]; parakeet_tv2 = parakeet_gp[2]; parakeet_tv3 = parakeet_gp[3];"
          )
        lines.append(f"{pad}      }}")
        lines.append(f"{pad}    }} else {{")
        for vi in range(4):
          raw_i = f"{b_ptr}[parakeet_goff + {vi}]"
          val_i = f"parakeet_round_tf32_f32({raw_i})" if round_tf32 else raw_i
          lines.append(f"{pad}      if (({st.index[1].name} + {vi}) < {c_lim}) parakeet_tv{vi} = {val_i};")
        lines.append(f"{pad}    }}")
        lines.append(f"{pad}  }}")
        for vi in range(4):
          lines.append(
            f"{pad}  {sh_name}[parakeet_tsl + (parakeet_lc + {vi}) * 32 + (parakeet_tlj ^ (((parakeet_lc + {vi}) & 7) << 2))] = parakeet_tv{vi};"
          )
      lines.append(f"{pad}}}")
      return

    r_shift = r_size.bit_length() - 1
    c_shift = c_size.bit_length() - 1
    d0_fast = _stage_prefers_dim0_fast(st)
    lines.append(
      f"{pad}for ({idx_t} parakeet_l = parakeet_tid; parakeet_l < {r_size * c_size}; parakeet_l += {MM_THREADS}) {{"
    )
    if d0_fast:
      lines.append(f"{pad}  const {idx_t} parakeet_lc = parakeet_l >> {r_shift};")
      lines.append(f"{pad}  const {idx_t} parakeet_lr = parakeet_l & {r_size - 1};")
    else:
      lines.append(f"{pad}  const {idx_t} parakeet_lr = parakeet_l >> {c_shift};")
      lines.append(f"{pad}  const {idx_t} parakeet_lc = parakeet_l & {c_size - 1};")
    lines.append(f"{pad}  const {idx_t} {st.index[0].name} = {r0_expr} + parakeet_lr;")
    lines.append(f"{pad}  const {idx_t} {st.index[1].name} = {c0_expr} + parakeet_lc;")
    if transpose:
      sh_idx_s = "(parakeet_lr >> 5) * 2048 + parakeet_lc * 32 + ((parakeet_lr & 31) ^ ((parakeet_lc & 7) << 2))"
    else:
      sh_idx_s = "(parakeet_lc >> 5) * 2048 + parakeet_lr * 32 + ((parakeet_lc & 31) ^ ((parakeet_lr & 7) << 2))"
    lines.append(f"{pad}  if ({st.index[0].name} < {r_lim} && {st.index[1].name} < {c_lim}) {{")
    _emit_decl_locals(em, st.body, {st.index[0].uid, st.index[1].uid}, lines, pad + "    ")
    em.block(st.body, lines, (len(pad) + 4) // 2)
    raw_sv = f"(float)({em.expr(st.value)})"
    sv_expr = f"parakeet_round_tf32_f32({raw_sv})" if round_tf32 else raw_sv
    lines.append(f"{pad}    {sh_name}[{sh_idx_s}] = {sv_expr};")
    lines.append(f"{pad}  }} else {{")
    lines.append(f"{pad}    {sh_name}[{sh_idx_s}] = 0.0f;")
    lines.append(f"{pad}  }}")
    lines.append(f"{pad}}}")
    return

  if is_cuda and not transpose and c_size % 4 == 0 and out_stride % 4 == 0:
    unit = _extract_unit_stride_load(st, st.index[1])
    if unit is not None:
      u_buf, u_prep, u_idx = unit
      chunks_per_row = c_size // 4
      chunks_shift = chunks_per_row.bit_length() - 1
      total_chunks = r_size * chunks_per_row
      b_ptr = em.data(u_buf)
      lines.append(
        f"{pad}for ({idx_t} parakeet_l = parakeet_tid; parakeet_l < {total_chunks}; parakeet_l += {MM_THREADS}) {{"
      )
      lines.append(f"{pad}  const {idx_t} parakeet_lr = parakeet_l >> {chunks_shift};")
      lines.append(f"{pad}  const {idx_t} parakeet_lc = (parakeet_l & {chunks_per_row - 1}) << 2;")
      lines.append(f"{pad}  const {idx_t} {st.index[0].name} = {r0_expr} + parakeet_lr;")
      lines.append(f"{pad}  const {idx_t} {st.index[1].name} = {c0_expr} + parakeet_lc;")
      lc_dst = _FLASH_V_SWIZZLE.c_col_expr("parakeet_lr", "parakeet_lc") if swizzle_v else "parakeet_lc"
      if to_tf32:
        lines.append(
          f"{pad}  unsigned int* parakeet_sp = &((unsigned int*){sh_name})[parakeet_lr * {out_stride} + {lc_dst}];"
        )
      else:
        lines.append(f"{pad}  float* parakeet_sp = &{sh_name}[parakeet_lr * {out_stride} + {lc_dst}];")
      lines.append(f"{pad}  if ({st.index[0].name} < {r_lim}) {{")
      _emit_decl_locals(em, u_prep, {st.index[0].uid, st.index[1].uid}, lines, pad + "    ")
      em.block(u_prep, lines, (len(pad) + 4) // 2)
      lines.append(f"{pad}    const {idx_t} parakeet_goff = ({idx_t})({em.expr(u_idx)});")
      lines.append(f"{pad}    if ({st.index[1].name} + 3 < {c_lim}) {{")
      lines.append(f"{pad}      const float* parakeet_gp = &{b_ptr}[parakeet_goff];")
      lines.append(f"{pad}      if ((((unsigned long long)parakeet_gp) & 15ULL) == 0ULL) {{")
      if to_tf32:
        lines.append(f"{pad}        const float4 parakeet_v4 = *(const float4*)parakeet_gp;")
        lines.append(
          f"{pad}        const uint4 parakeet_u4 = {{ parakeet_f32_to_tf32(parakeet_v4.x), "
          "parakeet_f32_to_tf32(parakeet_v4.y), parakeet_f32_to_tf32(parakeet_v4.z), parakeet_f32_to_tf32(parakeet_v4.w) };"
        )
        lines.append(f"{pad}        *(uint4*)parakeet_sp = parakeet_u4;")
      elif cp_async:
        lines.append(f"{pad}        parakeet_cp_async_16(parakeet_sp, parakeet_gp);")
      else:
        lines.append(f"{pad}        *(float4*)parakeet_sp = *(const float4*)parakeet_gp;")
      lines.append(f"{pad}      }} else {{")
      if to_tf32:
        lines.append(
          f"{pad}        parakeet_sp[0] = parakeet_f32_to_tf32(parakeet_gp[0]); parakeet_sp[1] = parakeet_f32_to_tf32(parakeet_gp[1]); "
          "parakeet_sp[2] = parakeet_f32_to_tf32(parakeet_gp[2]); parakeet_sp[3] = parakeet_f32_to_tf32(parakeet_gp[3]);"
        )
      else:
        lines.append(
          f"{pad}        parakeet_sp[0] = parakeet_gp[0]; parakeet_sp[1] = parakeet_gp[1]; parakeet_sp[2] = parakeet_gp[2]; parakeet_sp[3] = parakeet_gp[3];"
        )
      lines.append(f"{pad}      }}")
      lines.append(f"{pad}    }} else {{")
      lines.append(f"{pad}      #pragma unroll")
      lines.append(f"{pad}      for (int parakeet_v = 0; parakeet_v < 4; ++parakeet_v)")
      if to_tf32:
        lines.append(
          f"{pad}        parakeet_sp[parakeet_v] = (({st.index[1].name} + parakeet_v) < {c_lim}) ? parakeet_f32_to_tf32({b_ptr}[parakeet_goff + parakeet_v]) : 0u;"
        )
      else:
        lines.append(
          f"{pad}        parakeet_sp[parakeet_v] = (({st.index[1].name} + parakeet_v) < {c_lim}) ? {b_ptr}[parakeet_goff + parakeet_v] : {zero_lit};"
        )
      lines.append(f"{pad}    }}")
      lines.append(f"{pad}  }} else {{")
      if to_tf32:
        lines.append(f"{pad}    const uint4 parakeet_z4 = {{ 0u, 0u, 0u, 0u }}; *(uint4*)parakeet_sp = parakeet_z4;")
      else:
        lines.append(
          f"{pad}    parakeet_sp[0] = {zero_lit}; parakeet_sp[1] = {zero_lit}; parakeet_sp[2] = {zero_lit}; parakeet_sp[3] = {zero_lit};"
        )
      lines.append(f"{pad}  }}")
      lines.append(f"{pad}}}")
      return

  r_shift = r_size.bit_length() - 1
  c_shift = c_size.bit_length() - 1
  d0_fast = _stage_prefers_dim0_fast(st)
  lines.append(
    f"{pad}for ({idx_t} parakeet_l = parakeet_tid; parakeet_l < {r_size * c_size}; parakeet_l += {MM_THREADS}) {{"
  )
  if d0_fast:
    lines.append(f"{pad}  const {idx_t} parakeet_lc = parakeet_l >> {r_shift};")
    lines.append(f"{pad}  const {idx_t} parakeet_lr = parakeet_l & {r_size - 1};")
  else:
    lines.append(f"{pad}  const {idx_t} parakeet_lr = parakeet_l >> {c_shift};")
    lines.append(f"{pad}  const {idx_t} parakeet_lc = parakeet_l & {c_size - 1};")
  lines.append(f"{pad}  const {idx_t} {st.index[0].name} = {r0_expr} + parakeet_lr;")
  lines.append(f"{pad}  const {idx_t} {st.index[1].name} = {c0_expr} + parakeet_lc;")
  lc_fb = _FLASH_V_SWIZZLE.c_col_expr("parakeet_lr", "parakeet_lc") if swizzle_v else "parakeet_lc"
  sh_idx = f"{lc_fb} * {out_stride} + parakeet_lr" if transpose else f"parakeet_lr * {out_stride} + {lc_fb}"
  lines.append(f"{pad}  if ({st.index[0].name} < {r_lim} && {st.index[1].name} < {c_lim}) {{")
  _emit_decl_locals(em, st.body, {st.index[0].uid, st.index[1].uid}, lines, pad + "    ")
  em.block(st.body, lines, (len(pad) + 4) // 2)
  if to_tf32:
    lines.append(f"{pad}    ((unsigned int*){sh_name})[{sh_idx}] = parakeet_f32_to_tf32((float)({em.expr(st.value)}));")
    lines.append(f"{pad}  }} else {{")
    lines.append(f"{pad}    ((unsigned int*){sh_name})[{sh_idx}] = 0u;")
  else:
    lines.append(f"{pad}    {sh_name}[{sh_idx}] = (float)({em.expr(st.value)});")
    lines.append(f"{pad}  }} else {{")
    lines.append(f"{pad}    {sh_name}[{sh_idx}] = {zero_lit};")
  lines.append(f"{pad}  }}")
  lines.append(f"{pad}}}")


def _emit_mm_header(
  em: CFamilyEmitter,
  target: str,
  prelude: str,
  scalars: list[Var],
  bufs: list[Var],
  extra_cuda_params: tuple[str, ...] = (),
  *,
  emit_blk: bool = True,
  extra_prelude: str = "",
  has_work_counter: bool = False,
) -> tuple[list[str], str, str, str, str]:
  """Emit kernel header for hardware matrix-unit monoidal kernels."""
  is_cuda = target == "cuda"
  idx_t = "long long" if is_cuda else "long"
  sh_qual = "__shared__" if is_cuda else "threadgroup"
  barrier = "__syncthreads();" if is_cuda else "threadgroup_barrier(mem_flags::mem_threadgroup);"
  warp_barrier = "__syncwarp();" if is_cuda else "simdgroup_barrier(mem_flags::mem_threadgroup);"
  if is_cuda:
    hdr = prelude + extra_prelude
  else:
    hdr = prelude.replace("#include <metal_stdlib>", "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>", 1)
  lines: list[str] = [hdr]
  if is_cuda:
    params = ["long long parakeet_total", "long long parakeet_csize"]
    params += [f"{em.ctype(v.type)} {v.name}" for v in scalars]
    params += ["int* parakeet_flag", "long long* parakeet_info"]
    params += [f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs]
    if has_work_counter:
      params.append("unsigned int* parakeet_work_ctr_arg")
    params += list(extra_cuda_params)
    lines.append('extern "C" __global__ void parakeet_kernel(' + ",\n    ".join(params) + ") {")
    if emit_blk:
      lines.append(f"  const {idx_t} parakeet_blk = ({idx_t})blockIdx.x;")
    lines.append(f"  const {idx_t} parakeet_tid = ({idx_t})threadIdx.x;")
    lines.append(f"  const {idx_t} parakeet_sgid = parakeet_tid >> 5;")
    lines.append(f"  const {idx_t} parakeet_lane = parakeet_tid & 31;")
    lines.append(f"  const {idx_t} parakeet_lr = parakeet_lane >> 1;")
    lines.append(f"  const {idx_t} parakeet_lt = parakeet_lane & 1;")
    lines.append(f"  const {idx_t} parakeet_r = parakeet_sgid * 16 + parakeet_lr;")
  else:
    lines += ["struct parakeet_args {", "  long total;", "  long csize;"]
    for v in scalars:
      lines.append(f"  {em.ctype(v.type)} {v.name};")
    lines.append("};")
    params = [
      "constant parakeet_args& parakeet_a [[buffer(0)]]",
      "device atomic_int* parakeet_flag [[buffer(1)]]",
      "device long* parakeet_info [[buffer(2)]]",
    ]
    for k, v in enumerate(bufs):
      params.append(f"device {em.ctype(v.type.elt)}* {v.name}_d [[buffer({k + 3})]]")
    params.append("uint3 parakeet_bid [[threadgroup_position_in_grid]]")
    params.append("uint3 parakeet_ltid [[thread_position_in_threadgroup]]")
    params.append("uint parakeet_sgid_u [[simdgroup_index_in_threadgroup]]")
    params.append("uint parakeet_lane_u [[thread_index_in_simdgroup]]")
    lines.append("kernel void parakeet_kernel(" + ",\n    ".join(params) + ") {")
    for v in scalars:
      lines.append(f"  const {em.ctype(v.type)} {v.name} = parakeet_a.{v.name};")
    if emit_blk:
      lines.append(f"  const {idx_t} parakeet_blk = ({idx_t})parakeet_bid.x;")
    lines.append(f"  const {idx_t} parakeet_tid = ({idx_t})parakeet_ltid.x;")
    lines.append(f"  const {idx_t} parakeet_sgid = ({idx_t})parakeet_sgid_u;")
    lines.append(f"  const {idx_t} parakeet_lane = ({idx_t})parakeet_lane_u;")
    lines.append(f"  const {idx_t} parakeet_lr = parakeet_lane >> 2;")
    lines.append(f"  const {idx_t} parakeet_lt = parakeet_lane & 3;")
    lines.append(f"  const {idx_t} parakeet_r = parakeet_sgid * 8 + parakeet_lr;")
  return lines, idx_t, sh_qual, barrier, warp_barrier


def _generate_flash_monoid_matrix_unit(
  loop: ParLoop,
  plan: MonoidalTilePlan,
  free: list[Var],
  target: str,
  em: CFamilyEmitter,
  prelude: str,
  max_buffers: int | None,
  max_shared_mem_bytes: int = 48 * 1024,
  profile: TargetProfile | None = None,
  warp_specialized: bool = False,
  allow_modern_mma: bool | None = None,
  allow_persistent: bool = True,
) -> KernelPlan:
  """Generate low-register, hoisted-Q hardware matrix-unit FlashAttention kernel
  (Metal ``32x32`` ``simdgroup_matrix`` / CUDA ``64x64`` dynamic-SMEM ``mma.sync`` TF32)."""
  is_cuda = target == "cuda"
  use_bn64 = is_cuda and max_shared_mem_bytes >= 76 * 1024
  modern_kind = (
    select_cuda_matrix_unit_backend(
      profile,
      "float32",
      allow_modern_mma=allow_modern_mma,
      workload="flash",
    )
    if (is_cuda and use_bn64)
    else None
  )
  bm = MM_BM if is_cuda else MM_METAL_BM
  bn = 64 if use_bn64 else (MM_BN if is_cuda else MM_METAL_BN)
  bk = MM_BK if is_cuda else MM_METAL_BK
  flash_tma_plan = None
  if is_cuda and profile is not None and profile.async_copy_kind == "tma" and "k" in plan.stages and "v" in plan.stages:
    k_st, v_st = plan.stages["k"], plan.stages["v"]
    k_d0 = _stage_prefers_dim0_fast(k_st)
    v_d0 = _stage_prefers_dim0_fast(v_st)
    k_unit = _extract_unit_stride_load(k_st, k_st.index[0] if k_d0 else k_st.index[1])
    v_unit = _extract_unit_stride_load(v_st, v_st.index[0] if v_d0 else v_st.index[1])
    eb = max(1, plan.elt.itemsize)
    flash_tma_plan = _plan_tma_cluster_for_monoidal(
      plan,
      profile,
      bm,
      MM_THREADS,
      [
        (k_st, k_unit, bn if k_d0 else bk, bk if k_d0 else bn, eb),
        (v_st, v_unit, bn if v_d0 else bk, bk if v_d0 else bn, eb),
      ],
    )
    if (
      warp_specialized
      and not plan.batch_shape
      and flash_tma_plan is not None
      and flash_tma_plan[2]
      and flash_tma_plan[1].is_specialized
      and k_unit is not None
      and v_unit is not None
    ):
      ws_kp = _emit_flash_ws_tma_kv_kernel(
        loop,
        plan,
        free,
        em,
        prelude,
        max_buffers,
        profile,
        bm,
        bn,
        bk,
        flash_tma_plan[0],
        flash_tma_plan[1],
        k_unit,
        v_unit,
      )
      if ws_kp is not None:
        fb_kp = _generate_flash_monoid_matrix_unit(
          loop,
          plan,
          free,
          target,
          type(em)(),
          prelude,
          max_buffers,
          max_shared_mem_bytes=max_shared_mem_bytes,
          profile=profile,
          warp_specialized=False,
          allow_modern_mma=allow_modern_mma,
          allow_persistent=False,
        )
        return _attach_monoidal_fallback(ws_kp, fb_kp, plan, profile, default_bk=bk)
  n_k_tiles = bn // 16
  lanes_per_row = 2 if is_cuda else 4
  cols_per_lane = bn // lanes_per_row
  q_hoist_stride = 68  # 16-byte aligned for float4 loads + low bank conflicts
  k_stride = bk + 4
  s_stride = bn + 4
  b_kt_stride = bn + 4
  a_elems = bm * q_hoist_stride
  b_elems = bn * q_hoist_stride if is_cuda else max(64 * b_kt_stride, bn * q_hoist_stride)
  v_elems = bn * q_hoist_stride
  s_elems = bm * s_stride
  # On CUDA, Q (K <= 64) is loaded once into per-warp registers (parakeet_qreg[8][4]) so
  # parakeet_sh_b aliases parakeet_sh_a after prologue (and for K > 64, sh_a/sh_b each need
  # only bm*k_stride = 1280 floats, fitting well inside b_elems = 4352). Aliasing parakeet_sh_s
  # onto parakeet_sh_v brings dynamic SMEM down to 34.8 KB (4 blocks/SM on A100!).
  # On SM90a/SM100a modern matrix-unit paths, stage sh_a (Q), sh_b (K), sh_v (V^T),
  # and sh_s (P) directly in 1024B-aligned 2-slab 128B-swizzled dynamic SMEM (~72 KiB
  # total, 0 KiB static cm_* scratch copies!) so wgmma / tcgen05 QK and PV read SMEM directly.
  modern_slab_elems = 4608  # 18 KiB (18 * 1024B aligned), fits both 2x64x32 swiz128 & 64x68 D>64 fallback
  if modern_kind is not None:
    dynamic_smem_bytes = (4 * modern_slab_elems) * 4
  else:
    dynamic_smem_bytes = (b_elems + max(v_elems, s_elems)) * 4 if use_bn64 else 0
  ep_per_warp = 256 if is_cuda else 64

  zero_lit = "0.0f" if is_cuda else "0.0"
  one_lit = "1.0f" if is_cuda else "1.0"
  neg_inf = "((float)(-INFINITY))" if is_cuda else "(-INFINITY)"
  expf = "expf" if is_cuda else "exp"
  logf = "logf" if is_cuda else "log"
  fmax = "fmaxf" if is_cuda else "fmax"

  has_irregular = _has_irregular_monoidal_work(plan)
  sched = choose_tile_scheduler(
    profile,
    has_irregular_work=has_irregular,
    allow_persistent=is_cuda and allow_persistent and has_irregular and not _has_monoidal_checks(plan),
    allow_split_k=False,
  )
  use_dyn_persistent = is_cuda and has_irregular and sched.kind == "dynamic_atomic_persistent"
  extra_pre = emit_c_clc_persistent_scaffold(sched.clc_stages) if (is_cuda and sched.clc_scaffold) else ""

  scalars, bufs = _prepare_kernel_args(free, target, em, max_buffers)

  eff_prelude = prelude
  if modern_kind == "wgmma":
    eff_prelude = prelude + "\n" + emit_wgmma_monoidal_qk_pv_helpers("float32", qk_n=64, pv_n=64) + "\n"
  elif modern_kind == "tcgen05":
    eff_prelude = prelude + "\n" + emit_tcgen05_monoidal_qk_pv_helpers("float32", qk_n=64, pv_n=64) + "\n"

  lines, idx_t, sh_qual, barrier, warp_barrier = _emit_mm_header(
    em,
    target,
    eff_prelude,
    scalars,
    bufs,
    emit_blk=not use_dyn_persistent,
    extra_prelude=extra_pre,
    has_work_counter=use_dyn_persistent,
  )
  lines.append(f"  const {idx_t} parakeet_M = ({idx_t})({em.expr(plan.m_dim)});")
  lines.append(f"  const {idx_t} parakeet_N = ({idx_t})({em.expr(plan.n_dim)});")
  lines.append(f"  const {idx_t} parakeet_K = ({idx_t})({em.expr(plan.k_dim)});")
  assert plan.d_dim is not None
  lines.append(f"  const {idx_t} parakeet_D = ({idx_t})({em.expr(plan.d_dim)});")
  if plan.score_scale is not None:
    lines.append(f"  const float parakeet_scale = (float)({em.expr(plan.score_scale)});")
  if plan.mask_fill is not None:
    lines.append(f"  const float parakeet_mfill = (float)({em.expr(plan.mask_fill)});")

  if use_bn64:
    if modern_kind is not None:
      lines.append("  PARAKEET_EXTERN_SMEM_ALIGNED(parakeet_dyn_smem, 1024);")
      lines.append("  float* parakeet_sh_a = (float*)parakeet_dyn_smem;")
      lines.append(f"  float* parakeet_sh_b = parakeet_sh_a + {modern_slab_elems};")
      lines.append("  float* parakeet_sh_b_k = parakeet_sh_b;")
      lines.append(f"  float* parakeet_sh_v = parakeet_sh_b + {modern_slab_elems};")
      lines.append(f"  float* parakeet_sh_s = parakeet_sh_v + {modern_slab_elems};")
    else:
      lines.append("  PARAKEET_EXTERN_SMEM(parakeet_dyn_smem);")
      lines.append("  float* parakeet_sh_a = parakeet_dyn_smem;")
      lines.append("  float* parakeet_sh_b = parakeet_dyn_smem;")
      lines.append(f"  float* parakeet_sh_b_k = parakeet_dyn_smem + {bm * k_stride};")
      lines.append(f"  float* parakeet_sh_v = parakeet_dyn_smem + {b_elems};")
      lines.append("  float* parakeet_sh_s = parakeet_sh_v;")
  else:
    align_q = "alignas(16) " if is_cuda else ""
    lines.append(f"  {align_q}{sh_qual} float parakeet_sh_a[{a_elems}];")
    lines.append(f"  {align_q}{sh_qual} float parakeet_sh_b[{b_elems}];")
    lines.append(f"  {'' if is_cuda else 'threadgroup '}float* parakeet_sh_b_k = parakeet_sh_b;")
    if is_cuda:
      lines.append(f"  {align_q}{sh_qual} float parakeet_sh_v[{max(v_elems, s_elems)}];")
      lines.append("  float* parakeet_sh_s = parakeet_sh_v;")
    else:
      lines.append(f"  {align_q}{sh_qual} float parakeet_sh_s[{s_elems}];")
  if not is_cuda:
    lines.append(f"  {sh_qual} float parakeet_sh_ep[{4 * ep_per_warp}];")
  lines.append(f"  {sh_qual} float parakeet_sh_m[{bm}];")
  lines.append(f"  {sh_qual} float parakeet_sh_l[{bm}];")
  lines.append(f"  {sh_qual} float parakeet_sh_alpha[{bm}];")
  lines.append(f"  {sh_qual} float parakeet_sh_red[{bm * lanes_per_row}];")
  if modern_kind == "tcgen05":
    lines.append("  __shared__ unsigned int parakeet_flash_tmem_addr;")
    lines.append("  __shared__ unsigned long long parakeet_flash_acc_mbar[2];")
    lines.append("  if (parakeet_tid == 0) {")
    lines.append("    parakeet_mbarrier_init(&parakeet_flash_acc_mbar[0], 1u);")
    lines.append("    parakeet_mbarrier_init(&parakeet_flash_acc_mbar[1], 1u);")
    lines.append("  }")
    lines.append("  if (parakeet_sgid == 0) {")
    lines.append(
      "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
    )
    lines.append("    unsigned int parakeet_ft_s = parakeet_smem_ptr_to_u32(&parakeet_flash_tmem_addr);")
    lines.append(
      '    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;\\n" :: "r"(parakeet_ft_s) : "memory");'
    )
    lines.append('    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\\n" ::: "memory");')
    lines.append("#else")
    lines.append("    if (parakeet_tid == 0) parakeet_flash_tmem_addr = 0u;")
    lines.append("#endif")
    lines.append("  }")
    lines.append("  __syncthreads();")
    lines.append("  const unsigned int parakeet_flash_tmem_base = parakeet_flash_tmem_addr;")
    lines.append("  unsigned int parakeet_flash_qk_phase = 0u;")
    lines.append("  unsigned int parakeet_flash_pv_phase = 0u;")

  has_mask_buf = plan.mask_buf is not None and plan.mask_index is not None and plan.mask_fill is not None
  has_mask_cond = plan.mask_cond is not None and plan.mask_fill is not None
  mask_t = "unsigned long long" if is_cuda else "unsigned int"
  mask_zero = "0ULL" if is_cuda else "0u"
  mask_one = "1ULL" if is_cuda else "1u"
  if has_mask_buf:
    lines.append(f"  {sh_qual} {mask_t} parakeet_sh_mask[{bm}];")
    lines.append(f"  {sh_qual} int parakeet_any_mask;")
    lines.append(f"  {sh_qual} int parakeet_row_valid[{bm}];")
    lines.append(f"  {sh_qual} int parakeet_all_valid;")

  if use_dyn_persistent:
    emit_c_dynamic_atomic_loop_begin(
      _monoidal_num_tiles_expr(em, plan, "parakeet_M", bm, idx_t),
      "parakeet_work_ctr_arg",
      idx_t,
      lines,
      barrier=barrier,
    )

  _emit_batch_unravel(em, plan, "parakeet_M", bm, idx_t, lines)
  if is_cuda and (
    (plan.mask_buf is not None and plan.mask_index is not None and plan.mask_fill is not None)
    or (plan.mask_cond is not None and plan.mask_fill is not None)
  ):
    lines.append("  const long long parakeet_i0 = (parakeet_nb_r - 1 - parakeet_blk_r) * " + str(bm) + ";")
  else:
    lines.append(f"  const {idx_t} parakeet_i0 = parakeet_blk_r * {bm};")
  lines.append(f"  const {idx_t} parakeet_gi = parakeet_i0 + parakeet_r;")
  lines.append(f"  const {idx_t} parakeet_row_flat = parakeet_batch_id * parakeet_M + parakeet_gi;")
  if has_mask_buf:
    lines.append(f"  if (parakeet_tid < {bm}) parakeet_row_valid[parakeet_tid] = 0;")
    lines.append("  if (parakeet_tid == 0) parakeet_all_valid = 0;")

  o_buf = plan.out_bufs["o"]
  has_o_layout = "o_out_rs" in plan.aux_exprs
  if has_o_layout:
    o_b_parts = [f"({idx_t})({em.expr(plan.aux_exprs['o_out_off'])})"]
    for bi, bv in enumerate(plan.batch_index):
      o_b_parts.append(f"({bv.name} * ({idx_t})({em.expr(plan.aux_exprs[f'o_out_bs_{bi}'])}))")
    lines.append(f"  const {idx_t} parakeet_o_b_base = {' + '.join(o_b_parts)};")
    lines.append(f"  const {idx_t} parakeet_o_r_stride = ({idx_t})({em.expr(plan.aux_exprs['o_out_rs'])});")
    lines.append(f"  const {idx_t} parakeet_o_row_base = parakeet_o_b_base + parakeet_gi * parakeet_o_r_stride;")
  else:
    lines.append(f"  const {idx_t} parakeet_o_row_base = parakeet_row_flat * parakeet_D;")
  lines.append("  if (parakeet_lt == 0) {")
  lines.append(f"    parakeet_sh_m[parakeet_r] = {neg_inf};")
  lines.append(f"    parakeet_sh_l[parakeet_r] = {zero_lit};")
  lines.append("  }")
  reg_d_lim = 64 if is_cuda else MAX_REG_D
  o_reg_cnt = reg_d_lim // lanes_per_row
  if is_cuda:
    # Fast path for D <= 64 keeps all 4 16x16 MMA output accumulators directly in
    # Tensor Core registers (zero parakeet_sh_ep bounce, zero local-memory spill!).
    # Alias parakeet_o_reg onto parakeet_o_frag so D <= 64 never reserves 64 dead registers.
    lines.append("  const bool parakeet_d_mma_reg = (parakeet_D <= 64);")
    lines.append("  const int parakeet_mma_grp = (int)(parakeet_lane >> 2);")
    lines.append("  const int parakeet_mma_col = (int)((parakeet_lane & 3) * 2);")
    lines.append("  float parakeet_o_frag[4][8] = {{0.0f}, {0.0f}, {0.0f}, {0.0f}};")
    lines.append("  float* parakeet_o_reg = &parakeet_o_frag[0][0];")
  else:
    lines.append(f"  float parakeet_o_reg[{o_reg_cnt}];")
    lines.append(
      f"  for (int parakeet_u = 0; parakeet_u < {o_reg_cnt}; ++parakeet_u) parakeet_o_reg[parakeet_u] = {zero_lit};"
    )
  lines.append(f"  if (parakeet_gi < parakeet_M && parakeet_D > {reg_d_lim}) {{")
  lines.append(
    f"    for ({idx_t} parakeet_d = parakeet_lt + {reg_d_lim}; parakeet_d < parakeet_D; parakeet_d += {lanes_per_row}) {{"
  )
  lines.append(f"      {em.data(o_buf)}[parakeet_o_row_base + parakeet_d] = {zero_lit};")
  lines.append("    }")
  lines.append("  }")

  lines.append("  const bool parakeet_q_hoisted = (parakeet_K <= 64);")
  if is_cuda and modern_kind is None:
    lines.append("  unsigned int parakeet_qreg[8][4];")
  lines.append("  if (parakeet_q_hoisted) {")
  _emit_mm_stage_load_2d(
    em,
    plan.stages["q"],
    "parakeet_sh_a",
    bm,
    64,
    q_hoist_stride,
    "parakeet_i0",
    "0",
    "parakeet_M",
    "parakeet_K",
    idx_t,
    lines,
    "    ",
    zero_lit,
    is_cuda=is_cuda,
    to_tf32=(is_cuda and modern_kind is None),
    swiz128=(is_cuda and modern_kind is not None),
    round_tf32=(is_cuda and modern_kind is not None),
  )
  lines.append("  }")
  lines.append(f"  {barrier}")
  if is_cuda and modern_kind is None:
    lines.append("  if (parakeet_q_hoisted) {")
    lines.append("    const int parakeet_qr = parakeet_sgid * 16 + parakeet_mma_grp;")
    lines.append("    const int parakeet_qt4 = (int)(parakeet_lane & 3);")
    lines.append("    #pragma unroll")
    lines.append("    for (int parakeet_kt = 0; parakeet_kt < 8; ++parakeet_kt) {")
    lines.append("      const int parakeet_tk = parakeet_kt * 8;")
    lines.append(
      f"      parakeet_qreg[parakeet_kt][0] = ((const unsigned int*)parakeet_sh_a)[parakeet_qr * {q_hoist_stride} + parakeet_tk + parakeet_qt4];"
    )
    lines.append(
      f"      parakeet_qreg[parakeet_kt][1] = ((const unsigned int*)parakeet_sh_a)[(parakeet_qr + 8) * {q_hoist_stride} + parakeet_tk + parakeet_qt4];"
    )
    lines.append(
      f"      parakeet_qreg[parakeet_kt][2] = ((const unsigned int*)parakeet_sh_a)[parakeet_qr * {q_hoist_stride} + parakeet_tk + parakeet_qt4 + 4];"
    )
    lines.append(
      f"      parakeet_qreg[parakeet_kt][3] = ((const unsigned int*)parakeet_sh_a)[(parakeet_qr + 8) * {q_hoist_stride} + parakeet_tk + parakeet_qt4 + 4];"
    )
    lines.append("    }")
    lines.append("  }")
    lines.append(f"  {barrier}")

  if "j_start" in plan.aux_exprs and "j_end" in plan.aux_exprs:
    lines.append(f"  const {idx_t} parakeet_j_start = ({idx_t})({em.expr(plan.aux_exprs['j_start'])});")
    lines.append(f"  const {idx_t} parakeet_j_end = ({idx_t})({em.expr(plan.aux_exprs['j_end'])});")
  else:
    lines.append(f"  const {idx_t} parakeet_j_start = 0;")
    lines.append(f"  const {idx_t} parakeet_j_end = parakeet_N;")
  is_neg_inf_fill = isinstance(plan.mask_fill, ir.Const) and float(plan.mask_fill.value) == float("-inf")
  skip_eps = "105.0f" if is_cuda else "105.0"
  tile_false_g, tile_true_g, origin_vars = _derive_mm_law5_guards(plan, bm, bn)

  has_mask_cls = has_mask_buf and "mask_tile_cls_buf" in plan.aux_exprs
  lines.append(f"  for ({idx_t} parakeet_j0 = parakeet_j_start; parakeet_j0 < parakeet_j_end; parakeet_j0 += {bn}) {{")
  if tile_false_g is not None and origin_vars is not None:
    i0_v, j0_v = origin_vars
    lines.append(f"    const {idx_t} {i0_v.name} = parakeet_i0;")
    lines.append(f"    const {idx_t} {j0_v.name} = parakeet_j0;")
    if is_neg_inf_fill:
      lines.append(f"    if ({em.expr(tile_false_g)}) continue;")
    else:
      lines.append(f"    if ({em.expr(tile_false_g)}) {{")
      lines.append("      int parakeet_can_skip = 1;")
      lines.append(f"      for ({idx_t} parakeet_ri = 0; parakeet_ri < {bm}; ++parakeet_ri) {{")
      lines.append(
        f"        if (parakeet_i0 + parakeet_ri < parakeet_M && !(parakeet_sh_l[parakeet_ri] > {zero_lit} && parakeet_sh_m[parakeet_ri] > parakeet_mfill + {skip_eps})) {{ parakeet_can_skip = 0; break; }}"
      )
      lines.append("      }")
      lines.append("      if (parakeet_can_skip) continue;")
      lines.append("    }")
  if has_mask_cls:
    _emit_mask_cls_lookup(em, plan, bm, bn, idx_t, lines)
    lines.append("    const bool parakeet_tile_all_true = ((parakeet_mcls & 2u) == 0u);")
  elif tile_true_g is not None and origin_vars is not None:
    i0_v, j0_v = origin_vars
    if tile_false_g is None:
      lines.append(f"    const {idx_t} {i0_v.name} = parakeet_i0;")
      lines.append(f"    const {idx_t} {j0_v.name} = parakeet_j0;")
    lines.append(f"    const bool parakeet_tile_all_true = ({em.expr(tile_true_g)});")
  else:
    lines.append("    const bool parakeet_tile_all_true = false;")

  if has_mask_buf:
    assert plan.mask_index_vars is not None and plan.mask_buf is not None and plan.mask_index is not None
    mi_v, mj_v = plan.mask_index_vars
    if is_cuda:
      if has_mask_cls:
        lines.append("    if ((parakeet_mcls & 1u) == 0u) {")
        if is_neg_inf_fill:
          lines.append("      if (parakeet_all_valid) continue;")
        else:
          lines.append("      if (parakeet_all_valid) {")
          lines.append(
            f"        const int parakeet_row_ok = (parakeet_tid >= {bm} || parakeet_i0 + parakeet_tid >= parakeet_M) ? 1 : (parakeet_sh_l[parakeet_tid] > {zero_lit} && parakeet_sh_m[parakeet_tid] > parakeet_mfill + {skip_eps});"
          )
          lines.append("        if (parakeet_syncthreads_and(parakeet_row_ok)) continue;")
          lines.append("      }")
        lines.append(f"      if (parakeet_tid < {bm}) parakeet_sh_mask[parakeet_tid] = 0ULL;")
        lines.append(f"      {barrier}")
        lines.append("    } else if (parakeet_tile_all_true) {")
        lines.append("      if (parakeet_tid == 0 && !parakeet_all_valid) parakeet_all_valid = 1;")
        lines.append("    } else {")
      # Coalesced warp-ballot mask load: all 4 warps cooperatively read 16 rows each,
      # 32 consecutive columns per warp (100% coalesced) and pack 64-bit row bitmasks
      # via hardware __ballot_sync without shared-memory races.
      lines.append("    int parakeet_local_any = 0;")
      lines.append("    for (int parakeet_mr = 0; parakeet_mr < 16; ++parakeet_mr) {")
      lines.append("      const int parakeet_row_m = (int)(parakeet_sgid * 16 + parakeet_mr);")
      lines.append(f"      const {idx_t} {mi_v.name} = parakeet_i0 + parakeet_row_m;")
      lines.append("      int parakeet_mv0 = 0;")
      lines.append(f"      if ({mi_v.name} < parakeet_M) {{")
      lines.append(f"        const {idx_t} {mj_v.name} = parakeet_j0 + parakeet_lane;")
      lines.append(
        f"        if ({mj_v.name} < parakeet_j_end && {em.data(plan.mask_buf)}[{em.expr(plan.mask_index)}]) parakeet_mv0 = 1;"
      )
      lines.append("      }")
      lines.append("      unsigned int parakeet_lo_m = parakeet_ballot_sync(parakeet_mv0);")
      if bn == 64:
        lines.append("      int parakeet_mv1 = 0;")
        lines.append(f"      if ({mi_v.name} < parakeet_M) {{")
        lines.append(f"        const {idx_t} {mj_v.name} = parakeet_j0 + 32 + parakeet_lane;")
        lines.append(
          f"        if ({mj_v.name} < parakeet_j_end && {em.data(plan.mask_buf)}[{em.expr(plan.mask_index)}]) parakeet_mv1 = 1;"
        )
        lines.append("      }")
        lines.append("      unsigned int parakeet_hi_m = parakeet_ballot_sync(parakeet_mv1);")
        lines.append(
          "      unsigned long long parakeet_bits = ((unsigned long long)parakeet_hi_m << 32) | (unsigned long long)parakeet_lo_m;"
        )
      else:
        lines.append("      unsigned long long parakeet_bits = (unsigned long long)parakeet_lo_m;")
      lines.append("      if (parakeet_lane == 0) {")
      lines.append("        parakeet_sh_mask[parakeet_row_m] = parakeet_bits;")
      lines.append(
        "        if (parakeet_bits != 0ULL) { parakeet_local_any = 1; parakeet_row_valid[parakeet_row_m] = 1; }"
      )
      lines.append("      }")
      lines.append("    }")
      lines.append("    const int parakeet_has_any = parakeet_syncthreads_or(parakeet_local_any);")
      if is_neg_inf_fill:
        lines.append("    if (parakeet_has_any == 0 && parakeet_all_valid) continue;")
      else:
        lines.append("    if (parakeet_has_any == 0 && parakeet_all_valid) {")
        lines.append(
          f"      const int parakeet_row_ok = (parakeet_tid >= {bm} || parakeet_i0 + parakeet_tid >= parakeet_M) ? 1 : (parakeet_sh_l[parakeet_tid] > {zero_lit} && parakeet_sh_m[parakeet_tid] > parakeet_mfill + {skip_eps});"
        )
        lines.append("      if (parakeet_syncthreads_and(parakeet_row_ok)) continue;")
        lines.append("    }")
      lines.append("    if (!parakeet_all_valid) {")
      lines.append(
        f"      const int parakeet_rv_ok = (parakeet_tid >= {bm} || parakeet_i0 + parakeet_tid >= parakeet_M) ? 1 : parakeet_row_valid[parakeet_tid];"
      )
      lines.append("      const int parakeet_av_now = parakeet_syncthreads_and(parakeet_rv_ok);")
      lines.append("      if (parakeet_tid == 0) parakeet_all_valid = parakeet_av_now;")
      lines.append("    }")
      if has_mask_cls:
        lines.append("    }")
    else:
      if has_mask_cls:
        lines.append("    if ((parakeet_mcls & 1u) == 0u) {")
        if is_neg_inf_fill:
          lines.append("      if (parakeet_all_valid) continue;")
        else:
          lines.append("      if (parakeet_all_valid) {")
          lines.append("        int parakeet_can_skip = 1;")
          lines.append(f"        for ({idx_t} parakeet_ri = 0; parakeet_ri < {bm}; ++parakeet_ri) {{")
          lines.append(
            f"          if (parakeet_i0 + parakeet_ri < parakeet_M && !(parakeet_sh_l[parakeet_ri] > {zero_lit} && parakeet_sh_m[parakeet_ri] > parakeet_mfill + {skip_eps})) {{ parakeet_can_skip = 0; break; }}"
          )
          lines.append("        }")
          lines.append("        if (parakeet_can_skip) continue;")
          lines.append("      }")
        lines.append(f"      if (parakeet_tid < {bm}) parakeet_sh_mask[parakeet_tid] = {mask_zero};")
        lines.append(f"      {barrier}")
        lines.append("    } else if (parakeet_tile_all_true) {")
        lines.append("      if (parakeet_tid == 0 && !parakeet_all_valid) parakeet_all_valid = 1;")
        lines.append("    } else {")
      lines.append("    if (parakeet_tid == 0) parakeet_any_mask = 0;")
      lines.append(f"    {barrier}")
      lines.append(f"    if (parakeet_tid < {bm}) {{")
      lines.append(f"      const {idx_t} {mi_v.name} = parakeet_i0 + parakeet_tid;")
      lines.append(f"      {mask_t} parakeet_bits = {mask_zero};")
      lines.append(f"      if ({mi_v.name} < parakeet_M) {{")
      lines.append(f"        for (int parakeet_b = 0; parakeet_b < {bn}; ++parakeet_b) {{")
      lines.append(f"          const {idx_t} {mj_v.name} = parakeet_j0 + parakeet_b;")
      lines.append(
        f"          if ({mj_v.name} < parakeet_j_end && {em.data(plan.mask_buf)}[{em.expr(plan.mask_index)}]) {{"
      )
      lines.append(f"            parakeet_bits |= ({mask_one} << parakeet_b);")
      lines.append("          }")
      lines.append("        }")
      lines.append(
        f"        if (parakeet_bits != {mask_zero}) {{ parakeet_any_mask = 1; parakeet_row_valid[parakeet_tid] = 1; }}"
      )
      lines.append("      }")
      lines.append("      parakeet_sh_mask[parakeet_tid] = parakeet_bits;")
      lines.append("    }")
      lines.append(f"    {barrier}")
      if is_neg_inf_fill:
        lines.append("    if (parakeet_any_mask == 0 && parakeet_all_valid) continue;")
      else:
        lines.append("    if (parakeet_any_mask == 0 && parakeet_all_valid) {")
        lines.append("      int parakeet_can_skip = 1;")
        lines.append(f"      for ({idx_t} parakeet_ri = 0; parakeet_ri < {bm}; ++parakeet_ri) {{")
        lines.append(
          f"        if (parakeet_i0 + parakeet_ri < parakeet_M && !(parakeet_sh_l[parakeet_ri] > {zero_lit} && parakeet_sh_m[parakeet_ri] > parakeet_mfill + {skip_eps})) {{ parakeet_can_skip = 0; break; }}"
        )
        lines.append("      }")
        lines.append("      if (parakeet_can_skip) continue;")
        lines.append("    }")
      lines.append("    if (parakeet_tid == 0 && !parakeet_all_valid) {")
      lines.append("      int parakeet_av = 1;")
      lines.append(f"      for ({idx_t} parakeet_ri = 0; parakeet_ri < {bm}; ++parakeet_ri) {{")
      lines.append(
        "        if (parakeet_i0 + parakeet_ri < parakeet_M && !parakeet_row_valid[parakeet_ri]) { parakeet_av = 0; break; }"
      )
      lines.append("      }")
      lines.append("      parakeet_all_valid = parakeet_av;")
      lines.append("    }")
      if has_mask_cls:
        lines.append("    }")

  if is_cuda:
    init_zeros = ", ".join("{0.0f}" for _ in range(n_k_tiles))
    lines.append(f"    float parakeet_s_frag[{n_k_tiles}][8] = {{{init_zeros}}};")
  else:
    lines.append("    simdgroup_float8x8 parakeet_s_frag[4];")
    for rn in range(4):
      lines.append(f"    parakeet_s_frag[{rn}] = make_filled_simdgroup_matrix<float, 8, 8>(0.0);")

  lines.append("    if (parakeet_q_hoisted) {")
  if is_cuda and modern_kind is not None:
    _emit_mm_stage_load_2d(
      em,
      plan.stages["k"],
      "parakeet_sh_b",
      bn,
      64,
      64,
      "parakeet_j0",
      "0",
      "parakeet_j_end",
      "parakeet_K",
      idx_t,
      lines,
      "      ",
      zero_lit,
      transpose=False,
      is_cuda=True,
      swiz128=True,
      round_tf32=True,
    )
    lines.append("      if (parakeet_d_mma_reg) {")
    _emit_mm_stage_load_2d(
      em,
      plan.stages["v"],
      "parakeet_sh_v",
      bn,
      64,
      64,
      "parakeet_j0",
      "0",
      "parakeet_j_end",
      "parakeet_D",
      idx_t,
      lines,
      "        ",
      zero_lit,
      transpose=True,
      is_cuda=True,
      swiz128=True,
      round_tf32=True,
    )
    lines.append("      }")
  else:
    _emit_mm_stage_load_2d(
      em,
      plan.stages["k"],
      "parakeet_sh_b",
      bn,
      64,
      q_hoist_stride,
      "parakeet_j0",
      "0",
      "parakeet_j_end",
      "parakeet_K",
      idx_t,
      lines,
      "      ",
      zero_lit,
      transpose=False,
      is_cuda=is_cuda,
      cp_async=is_cuda,
    )
    if is_cuda:
      lines.append("      parakeet_cp_async_commit();")
      lines.append("      if (parakeet_d_mma_reg) {")
      _emit_mm_stage_load_2d(
        em,
        plan.stages["v"],
        "parakeet_sh_v",
        bn,
        64,
        64,
        "parakeet_j0",
        "0",
        "parakeet_j_end",
        "parakeet_D",
        idx_t,
        lines,
        "        ",
        zero_lit,
        transpose=False,
        is_cuda=True,
        cp_async=True,
        swizzle_v=True,
      )
      lines.append("        parakeet_cp_async_commit();")
      lines.append("        parakeet_cp_async_wait_1();")
      lines.append("      } else {")
      lines.append("        parakeet_cp_async_wait();")
      lines.append("      }")
  lines.append(f"      {barrier}")
  if is_cuda and modern_kind == "wgmma":
    lines.append("      parakeet_wgmma_flash_qk_64x64(parakeet_s_frag, parakeet_sh_a, parakeet_sh_b, (int)parakeet_K);")
  elif is_cuda and modern_kind == "tcgen05":
    lines.append(
      "      parakeet_tcgen05_flash_qk_64x64(parakeet_s_frag, parakeet_sh_a, parakeet_sh_b, (int)parakeet_K, parakeet_flash_tmem_base, &parakeet_flash_acc_mbar[0], parakeet_flash_qk_phase);"
    )
    lines.append("      parakeet_flash_qk_phase ^= 1u;")
  elif is_cuda:
    lines.append("      const int parakeet_qt4 = (int)(parakeet_lane & 3);")
    lines.append("      #pragma unroll")
    lines.append("      for (int parakeet_kt = 0; parakeet_kt < 8; ++parakeet_kt) {")
    lines.append("        const int parakeet_tk = parakeet_kt * 8;")
    lines.append("        if (parakeet_tk >= parakeet_K) break;")
    lines.append("        const unsigned int parakeet_qa0 = parakeet_qreg[parakeet_kt][0];")
    lines.append("        const unsigned int parakeet_qa1 = parakeet_qreg[parakeet_kt][1];")
    lines.append("        const unsigned int parakeet_qa2 = parakeet_qreg[parakeet_kt][2];")
    lines.append("        const unsigned int parakeet_qa3 = parakeet_qreg[parakeet_kt][3];")
    lines.append("        #pragma unroll")
    lines.append(f"        for (int parakeet_rk = 0; parakeet_rk < {n_k_tiles}; ++parakeet_rk) {{")
    lines.append("          const int parakeet_kr = parakeet_rk * 16 + parakeet_mma_grp;")
    lines.append(
      f"          const unsigned int parakeet_kb00 = parakeet_f32_to_tf32(parakeet_sh_b[parakeet_kr * {q_hoist_stride} + parakeet_tk + parakeet_qt4]);"
    )
    lines.append(
      f"          const unsigned int parakeet_kb01 = parakeet_f32_to_tf32(parakeet_sh_b[parakeet_kr * {q_hoist_stride} + parakeet_tk + parakeet_qt4 + 4]);"
    )
    lines.append(
      f"          const unsigned int parakeet_kb10 = parakeet_f32_to_tf32(parakeet_sh_b[(parakeet_kr + 8) * {q_hoist_stride} + parakeet_tk + parakeet_qt4]);"
    )
    lines.append(
      f"          const unsigned int parakeet_kb11 = parakeet_f32_to_tf32(parakeet_sh_b[(parakeet_kr + 8) * {q_hoist_stride} + parakeet_tk + parakeet_qt4 + 4]);"
    )
    lines.append(
      "          parakeet_mma_m16n8k8_tf32(parakeet_s_frag[parakeet_rk][0], parakeet_s_frag[parakeet_rk][1], parakeet_s_frag[parakeet_rk][2], parakeet_s_frag[parakeet_rk][3], "
      "parakeet_qa0, parakeet_qa1, parakeet_qa2, parakeet_qa3, parakeet_kb00, parakeet_kb01, "
      "parakeet_s_frag[parakeet_rk][0], parakeet_s_frag[parakeet_rk][1], parakeet_s_frag[parakeet_rk][2], parakeet_s_frag[parakeet_rk][3]);"
    )
    lines.append(
      "          parakeet_mma_m16n8k8_tf32(parakeet_s_frag[parakeet_rk][4], parakeet_s_frag[parakeet_rk][5], parakeet_s_frag[parakeet_rk][6], parakeet_s_frag[parakeet_rk][7], "
      "parakeet_qa0, parakeet_qa1, parakeet_qa2, parakeet_qa3, parakeet_kb10, parakeet_kb11, "
      "parakeet_s_frag[parakeet_rk][4], parakeet_s_frag[parakeet_rk][5], parakeet_s_frag[parakeet_rk][6], parakeet_s_frag[parakeet_rk][7]);"
    )
    lines.append("        }")
    lines.append("      }")
  else:
    lines.append(f"      for ({idx_t} parakeet_tk = 0; parakeet_tk < parakeet_K; parakeet_tk += 8) {{")
    lines.append("        simdgroup_float8x8 parakeet_fa;")
    lines.append(
      f"        simdgroup_load(parakeet_fa, &parakeet_sh_a[(parakeet_sgid * 8) * {q_hoist_stride} + parakeet_tk], {q_hoist_stride});"
    )
    for rn in range(4):
      lines.append("        { simdgroup_float8x8 parakeet_fb;")
      lines.append(
        f"          simdgroup_load(parakeet_fb, &parakeet_sh_b[({rn * 8}) * {q_hoist_stride} + parakeet_tk], {q_hoist_stride}, ulong2(0, 0), true);"
      )
      lines.append(
        f"          simdgroup_multiply_accumulate(parakeet_s_frag[{rn}], parakeet_fa, parakeet_fb, parakeet_s_frag[{rn}]); }}"
      )
    lines.append("      }")
  lines.append("    } else {")
  lines.append(f"      for ({idx_t} parakeet_k0 = 0; parakeet_k0 < parakeet_K; parakeet_k0 += {bk}) {{")
  _emit_mm_stage_load_2d(
    em,
    plan.stages["q"],
    "parakeet_sh_a",
    bm,
    bk,
    k_stride,
    "parakeet_i0",
    "parakeet_k0",
    "parakeet_M",
    "parakeet_K",
    idx_t,
    lines,
    "        ",
    zero_lit,
    is_cuda=is_cuda,
    swiz128=(is_cuda and modern_kind is not None),
    round_tf32=(is_cuda and modern_kind is not None),
  )
  _emit_mm_stage_load_2d(
    em,
    plan.stages["k"],
    "parakeet_sh_b_k",
    bn,
    bk,
    k_stride,
    "parakeet_j0",
    "parakeet_k0",
    "parakeet_j_end",
    "parakeet_K",
    idx_t,
    lines,
    "        ",
    zero_lit,
    transpose=False,
    is_cuda=is_cuda,
    swiz128=(is_cuda and modern_kind is not None),
    round_tf32=(is_cuda and modern_kind is not None),
  )
  lines.append(f"        {barrier}")
  lines.append(
    f"        const {idx_t} parakeet_klen = parakeet_K - parakeet_k0 < {bk} ? parakeet_K - parakeet_k0 : {bk};"
  )
  if is_cuda and modern_kind == "wgmma":
    lines.append(
      "        parakeet_wgmma_flash_qk_64x64(parakeet_s_frag, parakeet_sh_a, parakeet_sh_b_k, (int)parakeet_klen);"
    )
    lines.append(f"        {barrier}")
    lines.append("      }")
    lines.append("    }")
  elif is_cuda and modern_kind == "tcgen05":
    lines.append(
      "        parakeet_tcgen05_flash_qk_64x64(parakeet_s_frag, parakeet_sh_a, parakeet_sh_b_k, (int)parakeet_klen, parakeet_flash_tmem_base, &parakeet_flash_acc_mbar[0], parakeet_flash_qk_phase);"
    )
    lines.append("        parakeet_flash_qk_phase ^= 1u;")
    lines.append(f"        {barrier}")
    lines.append("      }")
    lines.append("    }")
  else:
    lines.append(f"        for ({idx_t} parakeet_tk = 0; parakeet_tk < parakeet_klen; parakeet_tk += 8) {{")
    if is_cuda:
      lines.append("          const int parakeet_qr = parakeet_sgid * 16 + parakeet_mma_grp;")
      lines.append("          const int parakeet_qt4 = (int)(parakeet_lane & 3);")
      lines.append(
        f"          const unsigned int parakeet_qa0 = parakeet_f32_to_tf32(parakeet_sh_a[parakeet_qr * {k_stride} + parakeet_tk + parakeet_qt4]);"
      )
      lines.append(
        f"          const unsigned int parakeet_qa1 = parakeet_f32_to_tf32(parakeet_sh_a[(parakeet_qr + 8) * {k_stride} + parakeet_tk + parakeet_qt4]);"
      )
      lines.append(
        f"          const unsigned int parakeet_qa2 = parakeet_f32_to_tf32(parakeet_sh_a[parakeet_qr * {k_stride} + parakeet_tk + parakeet_qt4 + 4]);"
      )
      lines.append(
        f"          const unsigned int parakeet_qa3 = parakeet_f32_to_tf32(parakeet_sh_a[(parakeet_qr + 8) * {k_stride} + parakeet_tk + parakeet_qt4 + 4]);"
      )
      lines.append("          #pragma unroll")
      lines.append(f"          for (int parakeet_rk = 0; parakeet_rk < {n_k_tiles}; ++parakeet_rk) {{")
      lines.append("            const int parakeet_kr = parakeet_rk * 16 + parakeet_mma_grp;")
      lines.append(
        f"            const unsigned int parakeet_kb00 = parakeet_f32_to_tf32(parakeet_sh_b_k[parakeet_kr * {k_stride} + parakeet_tk + parakeet_qt4]);"
      )
      lines.append(
        f"            const unsigned int parakeet_kb01 = parakeet_f32_to_tf32(parakeet_sh_b_k[parakeet_kr * {k_stride} + parakeet_tk + parakeet_qt4 + 4]);"
      )
      lines.append(
        f"            const unsigned int parakeet_kb10 = parakeet_f32_to_tf32(parakeet_sh_b_k[(parakeet_kr + 8) * {k_stride} + parakeet_tk + parakeet_qt4]);"
      )
      lines.append(
        f"            const unsigned int parakeet_kb11 = parakeet_f32_to_tf32(parakeet_sh_b_k[(parakeet_kr + 8) * {k_stride} + parakeet_tk + parakeet_qt4 + 4]);"
      )
      lines.append(
        "            parakeet_mma_m16n8k8_tf32(parakeet_s_frag[parakeet_rk][0], parakeet_s_frag[parakeet_rk][1], parakeet_s_frag[parakeet_rk][2], parakeet_s_frag[parakeet_rk][3], "
        "parakeet_qa0, parakeet_qa1, parakeet_qa2, parakeet_qa3, parakeet_kb00, parakeet_kb01, "
        "parakeet_s_frag[parakeet_rk][0], parakeet_s_frag[parakeet_rk][1], parakeet_s_frag[parakeet_rk][2], parakeet_s_frag[parakeet_rk][3]);"
      )
      lines.append(
        "            parakeet_mma_m16n8k8_tf32(parakeet_s_frag[parakeet_rk][4], parakeet_s_frag[parakeet_rk][5], parakeet_s_frag[parakeet_rk][6], parakeet_s_frag[parakeet_rk][7], "
        "parakeet_qa0, parakeet_qa1, parakeet_qa2, parakeet_qa3, parakeet_kb10, parakeet_kb11, "
        "parakeet_s_frag[parakeet_rk][4], parakeet_s_frag[parakeet_rk][5], parakeet_s_frag[parakeet_rk][6], parakeet_s_frag[parakeet_rk][7]);"
      )
      lines.append("          }")
    else:
      lines.append("          simdgroup_float8x8 parakeet_fa;")
      lines.append(
        f"          simdgroup_load(parakeet_fa, &parakeet_sh_a[(parakeet_sgid * 8) * {k_stride} + parakeet_tk], {k_stride});"
      )
      for rn in range(4):
        lines.append("          { simdgroup_float8x8 parakeet_fb;")
        lines.append(
          f"            simdgroup_load(parakeet_fb, &parakeet_sh_b[({rn * 8}) * {k_stride} + parakeet_tk], {k_stride}, ulong2(0, 0), true);"
        )
        lines.append(
          f"            simdgroup_multiply_accumulate(parakeet_s_frag[{rn}], parakeet_fa, parakeet_fb, parakeet_s_frag[{rn}]); }}"
        )
    lines.append("        }")
    lines.append(f"        {barrier}")
    lines.append("      }")
    lines.append("    }")

  if is_cuda:
    # Fast register-direct online softmax + hoisted-P P@V for D <= 64 (2 barriers/tile!)
    lines.append("    if (parakeet_d_mma_reg) {")
    lines.append("      const int parakeet_sr0 = parakeet_sgid * 16 + parakeet_mma_grp;")
    lines.append("      const int parakeet_sr1 = parakeet_sr0 + 8;")
    lines.append(f"      const {idx_t} parakeet_sg0 = parakeet_i0 + parakeet_sr0;")
    lines.append(f"      const {idx_t} parakeet_sg1 = parakeet_i0 + parakeet_sr1;")
    lines.append(f"      float parakeet_lm0 = {neg_inf};")
    lines.append(f"      float parakeet_lm1 = {neg_inf};")
    if has_mask_buf:
      lines.append(
        "      const unsigned long long parakeet_rm0 = parakeet_tile_all_true ? ~0ULL : parakeet_sh_mask[parakeet_sr0];"
      )
      lines.append(
        "      const unsigned long long parakeet_rm1 = parakeet_tile_all_true ? ~0ULL : parakeet_sh_mask[parakeet_sr1];"
      )
    lines.append("      #pragma unroll")
    lines.append(f"      for (int parakeet_rn = 0; parakeet_rn < {n_k_tiles}; ++parakeet_rn) {{")
    lines.append("        const int parakeet_jc0 = parakeet_rn * 16 + parakeet_mma_col;")
    lines.append("        const int parakeet_jc8 = parakeet_jc0 + 8;")
    for reg_i, c_expr, r_tag in (
      (0, "parakeet_jc0", "0"),
      (1, "parakeet_jc0 + 1", "0"),
      (4, "parakeet_jc8", "0"),
      (5, "parakeet_jc8 + 1", "0"),
      (2, "parakeet_jc0", "1"),
      (3, "parakeet_jc0 + 1", "1"),
      (6, "parakeet_jc8", "1"),
      (7, "parakeet_jc8 + 1", "1"),
    ):
      lines.append(f"        {{ float parakeet_sv = {neg_inf};")
      lines.append(f"          const {idx_t} parakeet_gj = parakeet_j0 + ({c_expr});")
      lines.append(f"          if (parakeet_sg{r_tag} < parakeet_M && parakeet_gj < parakeet_j_end) {{")
      lines.append(f"            parakeet_sv = parakeet_s_frag[parakeet_rn][{reg_i}];")
      if plan.score_scale is not None:
        lines.append("            parakeet_sv *= parakeet_scale;")
      if has_mask_buf:
        lines.append(
          f"            if (!parakeet_tile_all_true && !((parakeet_rm{r_tag} >> ({c_expr})) & 1ULL)) parakeet_sv = parakeet_mfill;"
        )
      elif has_mask_cond:
        assert plan.mask_index_vars is not None and plan.mask_cond is not None
        mi_v, mj_v = plan.mask_index_vars
        lines.append("            if (!parakeet_tile_all_true) {")
        lines.append(f"              const {idx_t} {mi_v.name} = parakeet_sg{r_tag};")
        lines.append(f"              const {idx_t} {mj_v.name} = parakeet_gj;")
        lines.append(f"              if (!({em.expr(plan.mask_cond)})) parakeet_sv = parakeet_mfill;")
        lines.append("            }")
      lines.append(f"            parakeet_lm{r_tag} = fmaxf(parakeet_lm{r_tag}, parakeet_sv);")
      lines.append("          }")
      lines.append(f"          parakeet_s_frag[parakeet_rn][{reg_i}] = parakeet_sv; }}")
    lines.append("      }")
    lines.append("      parakeet_lm0 = fmaxf(parakeet_lm0, parakeet_shfl_xor(parakeet_lm0, 1));")
    lines.append("      parakeet_lm0 = fmaxf(parakeet_lm0, parakeet_shfl_xor(parakeet_lm0, 2));")
    lines.append("      parakeet_lm1 = fmaxf(parakeet_lm1, parakeet_shfl_xor(parakeet_lm1, 1));")
    lines.append("      parakeet_lm1 = fmaxf(parakeet_lm1, parakeet_shfl_xor(parakeet_lm1, 2));")
    lines.append("      const float parakeet_mo0 = parakeet_sh_m[parakeet_sr0];")
    lines.append("      const float parakeet_mo1 = parakeet_sh_m[parakeet_sr1];")
    lines.append("      float parakeet_mc0 = parakeet_lm0, parakeet_a0 = 0.0f;")
    lines.append(
      f"      if (parakeet_sg0 < parakeet_M && !(parakeet_j0 == parakeet_j_start || parakeet_mo0 == {neg_inf})) {{"
    )
    lines.append("        parakeet_mc0 = fmaxf(parakeet_mo0, parakeet_lm0);")
    lines.append("        parakeet_a0 = parakeet_exp2_approx_f32((parakeet_mo0 - parakeet_mc0) * 1.4426950408889634f);")
    lines.append("      }")
    lines.append("      float parakeet_mc1 = parakeet_lm1, parakeet_a1 = 0.0f;")
    lines.append(
      f"      if (parakeet_sg1 < parakeet_M && !(parakeet_j0 == parakeet_j_start || parakeet_mo1 == {neg_inf})) {{"
    )
    lines.append("        parakeet_mc1 = fmaxf(parakeet_mo1, parakeet_lm1);")
    lines.append("        parakeet_a1 = parakeet_exp2_approx_f32((parakeet_mo1 - parakeet_mc1) * 1.4426950408889634f);")
    lines.append("      }")
    lines.append("      float parakeet_ls0 = 0.0f, parakeet_ls1 = 0.0f;")
    lines.append("      const float parakeet_mc0_2 = parakeet_mc0 * 1.4426950408889634f;")
    lines.append("      const float parakeet_mc1_2 = parakeet_mc1 * 1.4426950408889634f;")
    lines.append("      #pragma unroll")
    lines.append(f"      for (int parakeet_rn = 0; parakeet_rn < {n_k_tiles}; ++parakeet_rn) {{")
    lines.append("        const int parakeet_jc0 = parakeet_rn * 16 + parakeet_mma_col;")
    lines.append("        const int parakeet_jc8 = parakeet_jc0 + 8;")
    for reg_i, c_expr, r_tag in (
      (0, "parakeet_jc0", "0"),
      (1, "parakeet_jc0 + 1", "0"),
      (4, "parakeet_jc8", "0"),
      (5, "parakeet_jc8 + 1", "0"),
      (2, "parakeet_jc0", "1"),
      (3, "parakeet_jc0 + 1", "1"),
      (6, "parakeet_jc8", "1"),
      (7, "parakeet_jc8 + 1", "1"),
    ):
      lines.append("        { float parakeet_pv = 0.0f;")
      lines.append(f"          const {idx_t} parakeet_gj = parakeet_j0 + ({c_expr});")
      lines.append(f"          if (parakeet_sg{r_tag} < parakeet_M && parakeet_gj < parakeet_j_end) {{")
      lines.append(f"            const float parakeet_sv2 = parakeet_s_frag[parakeet_rn][{reg_i}];")
      if is_neg_inf_fill:
        lines.append(
          f"            parakeet_pv = (parakeet_sv2 > {neg_inf}) ? parakeet_exp2_approx_f32(fmaf(parakeet_sv2, 1.4426950408889634f, -parakeet_mc{r_tag}_2)) : 0.0f;"
        )
      else:
        lines.append(
          f"            parakeet_pv = parakeet_exp2_approx_f32(fmaf(parakeet_sv2, 1.4426950408889634f, -parakeet_mc{r_tag}_2));"
        )
      lines.append(f"            parakeet_ls{r_tag} += parakeet_pv;")
      lines.append("          }")
      lines.append(f"          parakeet_s_frag[parakeet_rn][{reg_i}] = parakeet_pv; }}")
    lines.append("      }")
    lines.append("      parakeet_ls0 += parakeet_shfl_xor(parakeet_ls0, 1);")
    lines.append("      parakeet_ls0 += parakeet_shfl_xor(parakeet_ls0, 2);")
    lines.append("      parakeet_ls1 += parakeet_shfl_xor(parakeet_ls1, 1);")
    lines.append("      parakeet_ls1 += parakeet_shfl_xor(parakeet_ls1, 2);")
    lines.append("      if ((parakeet_lane & 3) == 0) {")
    lines.append(
      "        if (parakeet_sg0 < parakeet_M) { parakeet_sh_m[parakeet_sr0] = parakeet_mc0; parakeet_sh_l[parakeet_sr0] = parakeet_sh_l[parakeet_sr0] * parakeet_a0 + parakeet_ls0; }"
    )
    lines.append(
      "        if (parakeet_sg1 < parakeet_M) { parakeet_sh_m[parakeet_sr1] = parakeet_mc1; parakeet_sh_l[parakeet_sr1] = parakeet_sh_l[parakeet_sr1] * parakeet_a1 + parakeet_ls1; }"
    )
    lines.append("      }")
    if modern_kind is not None:
      lines.append("      if (!parakeet_q_hoisted) {")
      _emit_mm_stage_load_2d(
        em,
        plan.stages["v"],
        "parakeet_sh_v",
        bn,
        64,
        64,
        "parakeet_j0",
        "0",
        "parakeet_j_end",
        "parakeet_D",
        idx_t,
        lines,
        "        ",
        zero_lit,
        transpose=True,
        is_cuda=True,
        swiz128=True,
        round_tf32=True,
      )
      lines.append("      }")
    else:
      lines.append("      if (parakeet_q_hoisted) {")
      lines.append("        parakeet_cp_async_wait();")
      lines.append(f"        {barrier}")
      lines.append("      } else {")
      _emit_mm_stage_load_2d(
        em,
        plan.stages["v"],
        "parakeet_sh_v",
        bn,
        64,
        64,
        "parakeet_j0",
        "0",
        "parakeet_j_end",
        "parakeet_D",
        idx_t,
        lines,
        "        ",
        zero_lit,
        transpose=False,
        is_cuda=True,
        cp_async=True,
        swizzle_v=True,
      )
      lines.append("        parakeet_cp_async_commit();")
      lines.append("        parakeet_cp_async_wait();")
      lines.append(f"        {barrier}")
      lines.append("      }")
    lines.append("      #pragma unroll")
    lines.append("      for (int parakeet_rn = 0; parakeet_rn < 4; ++parakeet_rn) {")
    lines.append(
      "        parakeet_o_frag[parakeet_rn][0] *= parakeet_a0; parakeet_o_frag[parakeet_rn][1] *= parakeet_a0;"
    )
    lines.append(
      "        parakeet_o_frag[parakeet_rn][2] *= parakeet_a1; parakeet_o_frag[parakeet_rn][3] *= parakeet_a1;"
    )
    lines.append(
      "        parakeet_o_frag[parakeet_rn][4] *= parakeet_a0; parakeet_o_frag[parakeet_rn][5] *= parakeet_a0;"
    )
    lines.append(
      "        parakeet_o_frag[parakeet_rn][6] *= parakeet_a1; parakeet_o_frag[parakeet_rn][7] *= parakeet_a1;"
    )
    lines.append("      }")
    if modern_kind == "wgmma":
      lines.append(
        "      parakeet_flash_store_p_swiz128(parakeet_sh_s, parakeet_s_frag, (int)parakeet_sgid, (int)parakeet_lane);"
      )
      lines.append(f"      {barrier}")
      lines.append(f"      parakeet_wgmma_flash_pv_64x64(parakeet_o_frag, parakeet_sh_s, parakeet_sh_v, {bn});")
      lines.append(f"      {barrier}")
    elif modern_kind == "tcgen05":
      lines.append(
        "      parakeet_flash_store_p_swiz128(parakeet_sh_s, parakeet_s_frag, (int)parakeet_sgid, (int)parakeet_lane);"
      )
      lines.append(f"      {barrier}")
      lines.append(
        f"      parakeet_tcgen05_flash_pv_64x64(parakeet_o_frag, parakeet_sh_s, parakeet_sh_v, {bn}, parakeet_flash_tmem_base + 64u, &parakeet_flash_acc_mbar[1], parakeet_flash_pv_phase);"
      )
      lines.append("      parakeet_flash_pv_phase ^= 1u;")
      lines.append(f"      {barrier}")
    else:
      lines.append("      const int parakeet_pt4 = (int)(parakeet_lane & 3);")
      lines.append("      const int parakeet_src_lo = (parakeet_mma_grp << 2) | (parakeet_pt4 >> 1);")
      lines.append("      const int parakeet_src_hi = (parakeet_mma_grp << 2) | 2 | (parakeet_pt4 >> 1);")
      lines.append("      const int parakeet_podd = parakeet_pt4 & 1;")
      lines.append("      #pragma unroll")
      lines.append(f"      for (int parakeet_rk = 0; parakeet_rk < {n_k_tiles}; ++parakeet_rk) {{")
      for base_reg, k_off in ((0, 0), (4, 8)):
        lines.append("        {")
        lines.append(f"          const int parakeet_tk = parakeet_rk * 16 + {k_off};")
        lines.append(
          f"          const float parakeet_lo0 = parakeet_shfl_bcast(parakeet_s_frag[parakeet_rk][{base_reg + 0}], parakeet_src_lo);"
        )
        lines.append(
          f"          const float parakeet_lo1 = parakeet_shfl_bcast(parakeet_s_frag[parakeet_rk][{base_reg + 1}], parakeet_src_lo);"
        )
        lines.append(
          f"          const float parakeet_lo2 = parakeet_shfl_bcast(parakeet_s_frag[parakeet_rk][{base_reg + 2}], parakeet_src_lo);"
        )
        lines.append(
          f"          const float parakeet_lo3 = parakeet_shfl_bcast(parakeet_s_frag[parakeet_rk][{base_reg + 3}], parakeet_src_lo);"
        )
        lines.append(
          f"          const float parakeet_hi0 = parakeet_shfl_bcast(parakeet_s_frag[parakeet_rk][{base_reg + 0}], parakeet_src_hi);"
        )
        lines.append(
          f"          const float parakeet_hi1 = parakeet_shfl_bcast(parakeet_s_frag[parakeet_rk][{base_reg + 1}], parakeet_src_hi);"
        )
        lines.append(
          f"          const float parakeet_hi2 = parakeet_shfl_bcast(parakeet_s_frag[parakeet_rk][{base_reg + 2}], parakeet_src_hi);"
        )
        lines.append(
          f"          const float parakeet_hi3 = parakeet_shfl_bcast(parakeet_s_frag[parakeet_rk][{base_reg + 3}], parakeet_src_hi);"
        )
        lines.append(
          "          const unsigned int parakeet_pa0 = parakeet_f32_to_tf32(parakeet_podd ? parakeet_lo1 : parakeet_lo0);"
        )
        lines.append(
          "          const unsigned int parakeet_pa1 = parakeet_f32_to_tf32(parakeet_podd ? parakeet_lo3 : parakeet_lo2);"
        )
        lines.append(
          "          const unsigned int parakeet_pa2 = parakeet_f32_to_tf32(parakeet_podd ? parakeet_hi1 : parakeet_hi0);"
        )
        lines.append(
          "          const unsigned int parakeet_pa3 = parakeet_f32_to_tf32(parakeet_podd ? parakeet_hi3 : parakeet_hi2);"
        )
        lines.append("          #pragma unroll")
        lines.append("          for (int parakeet_rn = 0; parakeet_rn < 4; ++parakeet_rn) {")
        lines.append("            const int parakeet_vc = parakeet_rn * 16 + parakeet_mma_grp;")
        vc0_sw_expr = _FLASH_V_SWIZZLE.c_col_expr("parakeet_pt4", "parakeet_vc")
        vc8_sw_expr = _FLASH_V_SWIZZLE.c_col_expr("parakeet_pt4", "parakeet_vc + 8")
        lines.append(f"            const int parakeet_vc0_sw = {vc0_sw_expr};")
        lines.append(f"            const int parakeet_vc8_sw = {vc8_sw_expr};")
        lines.append(
          "            const unsigned int parakeet_vb00 = parakeet_f32_to_tf32(parakeet_sh_v[(parakeet_tk + parakeet_pt4) * 64 + parakeet_vc0_sw]);"
        )
        lines.append(
          "            const unsigned int parakeet_vb01 = parakeet_f32_to_tf32(parakeet_sh_v[(parakeet_tk + parakeet_pt4 + 4) * 64 + parakeet_vc0_sw]);"
        )
        lines.append(
          "            const unsigned int parakeet_vb10 = parakeet_f32_to_tf32(parakeet_sh_v[(parakeet_tk + parakeet_pt4) * 64 + parakeet_vc8_sw]);"
        )
        lines.append(
          "            const unsigned int parakeet_vb11 = parakeet_f32_to_tf32(parakeet_sh_v[(parakeet_tk + parakeet_pt4 + 4) * 64 + parakeet_vc8_sw]);"
        )
        lines.append(
          "            parakeet_mma_m16n8k8_tf32(parakeet_o_frag[parakeet_rn][0], parakeet_o_frag[parakeet_rn][1], parakeet_o_frag[parakeet_rn][2], parakeet_o_frag[parakeet_rn][3], "
          "parakeet_pa0, parakeet_pa1, parakeet_pa2, parakeet_pa3, parakeet_vb00, parakeet_vb01, "
          "parakeet_o_frag[parakeet_rn][0], parakeet_o_frag[parakeet_rn][1], parakeet_o_frag[parakeet_rn][2], parakeet_o_frag[parakeet_rn][3]);"
        )
        lines.append(
          "            parakeet_mma_m16n8k8_tf32(parakeet_o_frag[parakeet_rn][4], parakeet_o_frag[parakeet_rn][5], parakeet_o_frag[parakeet_rn][6], parakeet_o_frag[parakeet_rn][7], "
          "parakeet_pa0, parakeet_pa1, parakeet_pa2, parakeet_pa3, parakeet_vb10, parakeet_vb11, "
          "parakeet_o_frag[parakeet_rn][4], parakeet_o_frag[parakeet_rn][5], parakeet_o_frag[parakeet_rn][6], parakeet_o_frag[parakeet_rn][7]);"
        )
        lines.append("          }")
        lines.append("        }")
      lines.append("      }")
      lines.append(f"      {barrier}")
    lines.append("    } else {")
    for rk_s in range(n_k_tiles):
      lines.append(
        f"      parakeet_mma_16x16x8_store(&parakeet_sh_s[(parakeet_sgid * 16) * {s_stride} + {rk_s * 16}], parakeet_s_frag[{rk_s}], {s_stride});"
      )
    lines.append(f"      {warp_barrier}")
    lines.append(f"      float parakeet_lmax = {neg_inf};")
    lines.append(f"      float parakeet_sc[{cols_per_lane}];")
    lines.append("      #pragma unroll")
    lines.append(f"      for (int parakeet_c = 0; parakeet_c < {cols_per_lane}; ++parakeet_c) {{")
    lines.append(f"        const {idx_t} parakeet_jc = parakeet_c * {lanes_per_row} + parakeet_lt;")
    lines.append(f"        const {idx_t} parakeet_gj = parakeet_j0 + parakeet_jc;")
    lines.append(f"        float parakeet_sv = {neg_inf};")
    lines.append("        if (parakeet_gi < parakeet_M && parakeet_gj < parakeet_j_end) {")
    lines.append(f"          parakeet_sv = parakeet_sh_s[parakeet_r * {s_stride} + parakeet_jc];")
    if plan.score_scale is not None:
      lines.append("          parakeet_sv *= parakeet_scale;")
    if has_mask_buf:
      lines.append(
        "          if (!parakeet_tile_all_true && !((parakeet_sh_mask[parakeet_r] >> parakeet_jc) & 1ULL)) parakeet_sv = parakeet_mfill;"
      )
    elif has_mask_cond:
      assert plan.mask_index_vars is not None and plan.mask_cond is not None
      mi_v, mj_v = plan.mask_index_vars
      lines.append("          if (!parakeet_tile_all_true) {")
      lines.append(f"            const {idx_t} {mi_v.name} = parakeet_gi;")
      lines.append(f"            const {idx_t} {mj_v.name} = parakeet_gj;")
      lines.append(f"            if (!({em.expr(plan.mask_cond)})) parakeet_sv = parakeet_mfill;")
      lines.append("          }")
    lines.append(f"          parakeet_lmax = {fmax}(parakeet_lmax, parakeet_sv);")
    lines.append("        }")
    lines.append("        parakeet_sc[parakeet_c] = parakeet_sv;")
    lines.append("      }")
    lines.append("      const float parakeet_mold = parakeet_sh_m[parakeet_r];")
    lines.append(f"      {warp_barrier}")
    lines.append("      float parakeet_tm = fmaxf(parakeet_lmax, parakeet_shfl_xor(parakeet_lmax, 1));")
    lines.append("      float parakeet_mcur = parakeet_tm;")
    lines.append("      float parakeet_al = 0.0f;")
    lines.append("      if (parakeet_gi < parakeet_M) {")
    lines.append(f"        if (parakeet_j0 == parakeet_j_start || parakeet_mold == {neg_inf}) {{")
    lines.append("          parakeet_mcur = parakeet_tm;")
    lines.append("          parakeet_al = 0.0f;")
    lines.append("        } else {")
    lines.append("          parakeet_mcur = fmaxf(parakeet_mold, parakeet_tm);")
    lines.append(
      "          parakeet_al = parakeet_exp2_approx_f32((parakeet_mold - parakeet_mcur) * 1.4426950408889634f);"
    )
    lines.append("        }")
    lines.append(
      "        if (parakeet_lt == 0) { parakeet_sh_m[parakeet_r] = parakeet_mcur; parakeet_sh_alpha[parakeet_r] = parakeet_al; }"
    )
    lines.append("      } else if (parakeet_lt == 0) { parakeet_sh_alpha[parakeet_r] = 0.0f; }")
    lines.append(f"      float parakeet_lsum = {zero_lit};")
    lines.append("      #pragma unroll")
    lines.append(f"      for (int parakeet_c = 0; parakeet_c < {cols_per_lane}; ++parakeet_c) {{")
    lines.append(f"        const {idx_t} parakeet_jc = parakeet_c * {lanes_per_row} + parakeet_lt;")
    lines.append(f"        const {idx_t} parakeet_gj = parakeet_j0 + parakeet_jc;")
    lines.append(f"        float parakeet_pv = {zero_lit};")
    lines.append("        if (parakeet_gi < parakeet_M && parakeet_gj < parakeet_j_end) {")
    lines.append("          float parakeet_sv2 = parakeet_sc[parakeet_c];")
    if is_neg_inf_fill:
      lines.append(
        f"          parakeet_pv = (parakeet_sv2 > {neg_inf}) ? parakeet_exp2_approx_f32((parakeet_sv2 - parakeet_mcur) * 1.4426950408889634f) : {zero_lit};"
      )
    else:
      lines.append(
        "          parakeet_pv = parakeet_exp2_approx_f32((parakeet_sv2 - parakeet_mcur) * 1.4426950408889634f);"
      )
    lines.append("          parakeet_lsum += parakeet_pv;")
    lines.append("        }")
    lines.append(f"        parakeet_sh_s[parakeet_r * {s_stride} + parakeet_jc] = parakeet_pv;")
    lines.append("      }")
    lines.append("      float parakeet_rsum = parakeet_lsum + parakeet_shfl_xor(parakeet_lsum, 1);")
    lines.append("      if (parakeet_lt == 0 && parakeet_gi < parakeet_M) {")
    lines.append("        parakeet_sh_l[parakeet_r] = parakeet_sh_l[parakeet_r] * parakeet_al + parakeet_rsum;")
    lines.append("      }")
    lines.append(f"      {barrier}")
    lines.append(f"      for ({idx_t} parakeet_d0 = 0; parakeet_d0 < parakeet_D; parakeet_d0 += 64) {{")
    _emit_mm_stage_load_2d(
      em,
      plan.stages["v"],
      "parakeet_sh_b",
      bn,
      64,
      q_hoist_stride,
      "parakeet_j0",
      "parakeet_d0",
      "parakeet_j_end",
      "parakeet_D",
      idx_t,
      lines,
      "        ",
      zero_lit,
      transpose=False,
      is_cuda=True,
    )
    lines.append(f"        {barrier}")
    lines.append("        for (int parakeet_rn = 0; parakeet_rn < 4; ++parakeet_rn) {")
    lines.append("          if (parakeet_d0 + parakeet_rn * 16 >= parakeet_D) break;")
    lines.append("          float parakeet_pv[8] = {0.0f};")
    lines.append("          #pragma unroll")
    lines.append(f"          for (int parakeet_tk = 0; parakeet_tk < {bn}; parakeet_tk += 8) {{")
    lines.append(
      f"            parakeet_mma_16x16x8_row_row(parakeet_pv, &parakeet_sh_s[(parakeet_sgid * 16) * {s_stride} + parakeet_tk], {s_stride}, &parakeet_sh_b[parakeet_tk * {q_hoist_stride} + parakeet_rn * 16], {q_hoist_stride});"
    )
    lines.append("          }")
    lines.append("          const int parakeet_ep_hi = (int)(parakeet_lr >= 8);")
    lines.append("          const int parakeet_ep_row = (int)(parakeet_lr & 7);")
    lines.append("          for (int parakeet_u = 0; parakeet_u < 8; ++parakeet_u) {")
    lines.append("            const int parakeet_ep_src = (parakeet_ep_row << 2) | (parakeet_u & 3);")
    lines.append(
      "            const float parakeet_sh0 = parakeet_shfl_bcast(parakeet_u < 4 ? parakeet_pv[0] : parakeet_pv[4], parakeet_ep_src);"
    )
    lines.append(
      "            const float parakeet_sh1 = parakeet_shfl_bcast(parakeet_u < 4 ? parakeet_pv[1] : parakeet_pv[5], parakeet_ep_src);"
    )
    lines.append(
      "            const float parakeet_sh2 = parakeet_shfl_bcast(parakeet_u < 4 ? parakeet_pv[2] : parakeet_pv[6], parakeet_ep_src);"
    )
    lines.append(
      "            const float parakeet_sh3 = parakeet_shfl_bcast(parakeet_u < 4 ? parakeet_pv[3] : parakeet_pv[7], parakeet_ep_src);"
    )
    lines.append(f"            const {idx_t} parakeet_col16 = parakeet_u * 2 + parakeet_lt;")
    lines.append(f"            const {idx_t} parakeet_gd = parakeet_d0 + parakeet_rn * 16 + parakeet_col16;")
    lines.append("            if (parakeet_gi < parakeet_M && parakeet_gd < parakeet_D) {")
    lines.append(
      "              const float parakeet_pv_sum = parakeet_ep_hi ? (parakeet_lt ? parakeet_sh3 : parakeet_sh2) : (parakeet_lt ? parakeet_sh1 : parakeet_sh0);"
    )
    lines.append(f"              if (parakeet_d0 < {reg_d_lim}) {{")
    lines.append("                const int parakeet_slot = (int)((parakeet_d0 >> 1) + parakeet_rn * 8 + parakeet_u);")
    lines.append(
      "                parakeet_o_reg[parakeet_slot] = parakeet_o_reg[parakeet_slot] * parakeet_al + parakeet_pv_sum;"
    )
    lines.append("              } else {")
    lines.append(
      f"                {em.data(o_buf)}[parakeet_o_row_base + parakeet_gd] = {em.data(o_buf)}[parakeet_o_row_base + parakeet_gd] * parakeet_al + parakeet_pv_sum;"
    )
    lines.append("              }")
    lines.append("            }")
    lines.append("          }")
    lines.append("        }")
    lines.append(f"        {barrier}")
    lines.append("      }")
    lines.append("    }")
  else:
    for rn in range(4):
      lines.append(
        f"    simdgroup_store(parakeet_s_frag[{rn}], &parakeet_sh_s[(parakeet_sgid * 8) * {s_stride} + {rn * 8}], {s_stride});"
      )
    lines.append(f"    {warp_barrier}")
    lines.append(f"    float parakeet_lmax = {neg_inf};")
    lines.append(f"    for (int parakeet_c = 0; parakeet_c < {cols_per_lane}; ++parakeet_c) {{")
    lines.append(f"      const {idx_t} parakeet_jc = parakeet_c * {lanes_per_row} + parakeet_lt;")
    lines.append(f"      const {idx_t} parakeet_gj = parakeet_j0 + parakeet_jc;")
    lines.append(f"      float parakeet_sv = {neg_inf};")
    lines.append("      if (parakeet_gi < parakeet_M && parakeet_gj < parakeet_j_end) {")
    lines.append(f"        parakeet_sv = parakeet_sh_s[parakeet_r * {s_stride} + parakeet_jc];")
    if plan.score_scale is not None:
      lines.append("        parakeet_sv *= parakeet_scale;")
    if has_mask_buf:
      lines.append(
        "        if (!parakeet_tile_all_true && !((parakeet_sh_mask[parakeet_r] >> parakeet_jc) & 1u)) parakeet_sv = parakeet_mfill;"
      )
    elif has_mask_cond:
      assert plan.mask_index_vars is not None and plan.mask_cond is not None
      mi_v, mj_v = plan.mask_index_vars
      lines.append("        if (!parakeet_tile_all_true) {")
      lines.append(f"          const {idx_t} {mi_v.name} = parakeet_gi;")
      lines.append(f"          const {idx_t} {mj_v.name} = parakeet_gj;")
      lines.append(f"          if (!({em.expr(plan.mask_cond)})) parakeet_sv = parakeet_mfill;")
      lines.append("        }")
    lines.append(f"        parakeet_lmax = {fmax}(parakeet_lmax, parakeet_sv);")
    lines.append("      }")
    lines.append(f"      parakeet_sh_s[parakeet_r * {s_stride} + parakeet_jc] = parakeet_sv;")
    lines.append("    }")
    lines.append(f"    parakeet_sh_red[parakeet_r * {lanes_per_row} + parakeet_lt] = parakeet_lmax;")
    lines.append(f"    {warp_barrier}")
    lines.append("    if (parakeet_lt == 0 && parakeet_gi < parakeet_M) {")
    lines.append(
      f"      float parakeet_tm = {fmax}({fmax}(parakeet_sh_red[parakeet_r * 4], parakeet_sh_red[parakeet_r * 4 + 1]), {fmax}(parakeet_sh_red[parakeet_r * 4 + 2], parakeet_sh_red[parakeet_r * 4 + 3]));"
    )
    lines.append("      float parakeet_mold = parakeet_sh_m[parakeet_r];")
    lines.append(f"      if (parakeet_j0 == parakeet_j_start || parakeet_mold == {neg_inf}) {{")
    lines.append("        parakeet_sh_m[parakeet_r] = parakeet_tm;")
    lines.append(f"        parakeet_sh_alpha[parakeet_r] = {zero_lit};")
    lines.append("      } else {")
    lines.append(f"        float parakeet_mnew = {fmax}(parakeet_mold, parakeet_tm);")
    lines.append("        parakeet_sh_m[parakeet_r] = parakeet_mnew;")
    lines.append(f"        parakeet_sh_alpha[parakeet_r] = {expf}(parakeet_mold - parakeet_mnew);")
    lines.append("      }")
    lines.append(f"    }} else if (parakeet_lt == 0) {{ parakeet_sh_alpha[parakeet_r] = {zero_lit}; }}")
    lines.append(f"    {warp_barrier}")
    lines.append("    const float parakeet_mcur = parakeet_sh_m[parakeet_r];")
    lines.append("    const float parakeet_al = parakeet_sh_alpha[parakeet_r];")
    lines.append(f"    float parakeet_lsum = {zero_lit};")
    lines.append(f"    for (int parakeet_c = 0; parakeet_c < {cols_per_lane}; ++parakeet_c) {{")
    lines.append(f"      const {idx_t} parakeet_jc = parakeet_c * {lanes_per_row} + parakeet_lt;")
    lines.append(f"      const {idx_t} parakeet_gj = parakeet_j0 + parakeet_jc;")
    lines.append(f"      float parakeet_pv = {zero_lit};")
    lines.append("      if (parakeet_gi < parakeet_M && parakeet_gj < parakeet_j_end) {")
    lines.append(f"        float parakeet_sv2 = parakeet_sh_s[parakeet_r * {s_stride} + parakeet_jc];")
    if is_neg_inf_fill:
      lines.append(
        f"        parakeet_pv = (parakeet_sv2 > {neg_inf}) ? {expf}(parakeet_sv2 - parakeet_mcur) : {zero_lit};"
      )
    else:
      lines.append(f"        parakeet_pv = {expf}(parakeet_sv2 - parakeet_mcur);")
    lines.append("        parakeet_lsum += parakeet_pv;")
    lines.append("      }")
    lines.append(f"      parakeet_sh_s[parakeet_r * {s_stride} + parakeet_jc] = parakeet_pv;")
    lines.append("    }")
    lines.append(f"    parakeet_sh_red[parakeet_r * {lanes_per_row} + parakeet_lt] = parakeet_lsum;")
    lines.append(f"    {warp_barrier}")
    lines.append("    if (parakeet_lt == 0 && parakeet_gi < parakeet_M) {")
    lines.append(
      "      parakeet_sh_l[parakeet_r] = parakeet_sh_l[parakeet_r] * parakeet_al + (parakeet_sh_red[parakeet_r * 4] + parakeet_sh_red[parakeet_r * 4 + 1] + parakeet_sh_red[parakeet_r * 4 + 2] + parakeet_sh_red[parakeet_r * 4 + 3]);"
    )
    lines.append("    }")
    lines.append(f"    {barrier}")
    lines.append(f"    threadgroup float* parakeet_ep = &parakeet_sh_ep[parakeet_sgid * {ep_per_warp}];")
    lines.append(f"    for ({idx_t} parakeet_d0 = 0; parakeet_d0 < parakeet_D; parakeet_d0 += 64) {{")
    _emit_mm_stage_load_2d(
      em,
      plan.stages["v"],
      "parakeet_sh_b",
      bn,
      64,
      q_hoist_stride,
      "parakeet_j0",
      "parakeet_d0",
      "parakeet_j_end",
      "parakeet_D",
      idx_t,
      lines,
      "      ",
      zero_lit,
      transpose=False,
    )
    lines.append(f"      {barrier}")
    lines.append("      for (int parakeet_rn = 0; parakeet_rn < 8; ++parakeet_rn) {")
    lines.append("        if (parakeet_d0 + parakeet_rn * 8 >= parakeet_D) break;")
    lines.append("        simdgroup_float8x8 parakeet_pv = make_filled_simdgroup_matrix<float, 8, 8>(0.0);")
    lines.append("        #pragma unroll")
    lines.append(f"        for (int parakeet_tk = 0; parakeet_tk < {bn}; parakeet_tk += 8) {{")
    lines.append("          simdgroup_float8x8 parakeet_fp, parakeet_fv;")
    lines.append(
      f"          simdgroup_load(parakeet_fp, &parakeet_sh_s[(parakeet_sgid * 8) * {s_stride} + parakeet_tk], {s_stride});"
    )
    lines.append(
      f"          simdgroup_load(parakeet_fv, &parakeet_sh_b[parakeet_tk * {q_hoist_stride} + parakeet_rn * 8], {q_hoist_stride});"
    )
    lines.append("          simdgroup_multiply_accumulate(parakeet_pv, parakeet_fp, parakeet_fv, parakeet_pv);")
    lines.append("        }")
    lines.append("        simdgroup_store(parakeet_pv, parakeet_ep, 8);")
    lines.append(f"        {warp_barrier}")
    lines.append("        for (int parakeet_u = 0; parakeet_u < 2; ++parakeet_u) {")
    lines.append(f"          const {idx_t} parakeet_col8 = parakeet_u * 4 + parakeet_lt;")
    lines.append(f"          const {idx_t} parakeet_gd = parakeet_d0 + parakeet_rn * 8 + parakeet_col8;")
    lines.append("          if (parakeet_gi < parakeet_M && parakeet_gd < parakeet_D) {")
    lines.append("            const float parakeet_pv_sum = parakeet_ep[parakeet_lr * 8 + parakeet_col8];")
    lines.append(f"            if (parakeet_d0 < {MAX_REG_D}) {{")
    lines.append("              const int parakeet_slot = (int)((parakeet_d0 >> 2) + parakeet_rn * 2 + parakeet_u);")
    lines.append(
      "              parakeet_o_reg[parakeet_slot] = parakeet_o_reg[parakeet_slot] * parakeet_al + parakeet_pv_sum;"
    )
    lines.append("            } else {")
    lines.append(
      f"              {em.data(o_buf)}[parakeet_o_row_base + parakeet_gd] = {em.data(o_buf)}[parakeet_o_row_base + parakeet_gd] * parakeet_al + parakeet_pv_sum;"
    )
    lines.append("            }")
    lines.append("          }")
    lines.append("        }")
    lines.append(f"        {warp_barrier}")
    lines.append("      }")
    lines.append(f"      {barrier}")
    lines.append("    }")
  lines.append("  }")

  unnorm = "unnormalized" in plan.aux_exprs
  if is_cuda:
    lines.append("  if (parakeet_d_mma_reg) {")
    lines.append(f"    const {idx_t} parakeet_r0 = parakeet_sgid * 16 + parakeet_mma_grp;")
    lines.append(f"    const {idx_t} parakeet_r1 = parakeet_r0 + 8;")
    lines.append(f"    const {idx_t} parakeet_g0 = parakeet_i0 + parakeet_r0;")
    lines.append(f"    const {idx_t} parakeet_g1 = parakeet_i0 + parakeet_r1;")
    if unnorm:
      lines.append(f"    const float parakeet_il0 = {one_lit};")
      lines.append(f"    const float parakeet_il1 = {one_lit};")
    else:
      lines.append(
        f"    const float parakeet_il0 = (parakeet_g0 < parakeet_M) ? ({one_lit} / parakeet_sh_l[parakeet_r0]) : {zero_lit};"
      )
      lines.append(
        f"    const float parakeet_il1 = (parakeet_g1 < parakeet_M) ? ({one_lit} / parakeet_sh_l[parakeet_r1]) : {zero_lit};"
      )
    if has_o_layout:
      lines.append(f"    const {idx_t} parakeet_base0 = parakeet_o_b_base + parakeet_g0 * parakeet_o_r_stride;")
      lines.append(f"    const {idx_t} parakeet_base1 = parakeet_o_b_base + parakeet_g1 * parakeet_o_r_stride;")
    else:
      lines.append(f"    const {idx_t} parakeet_base0 = (parakeet_batch_id * parakeet_M + parakeet_g0) * parakeet_D;")
      lines.append(f"    const {idx_t} parakeet_base1 = (parakeet_batch_id * parakeet_M + parakeet_g1) * parakeet_D;")
    lines.append("    #pragma unroll")
    lines.append("    for (int parakeet_rn = 0; parakeet_rn < 4; ++parakeet_rn) {")
    lines.append(f"      const {idx_t} parakeet_c0 = parakeet_rn * 16 + parakeet_mma_col;")
    lines.append(f"      const {idx_t} parakeet_c8 = parakeet_c0 + 8;")
    lines.append("      if (parakeet_g0 < parakeet_M) {")
    lines.append(
      f"        if (parakeet_c0 < parakeet_D) {em.data(o_buf)}[parakeet_base0 + parakeet_c0] = parakeet_o_frag[parakeet_rn][0] * parakeet_il0;"
    )
    lines.append(
      f"        if (parakeet_c0 + 1 < parakeet_D) {em.data(o_buf)}[parakeet_base0 + parakeet_c0 + 1] = parakeet_o_frag[parakeet_rn][1] * parakeet_il0;"
    )
    lines.append(
      f"        if (parakeet_c8 < parakeet_D) {em.data(o_buf)}[parakeet_base0 + parakeet_c8] = parakeet_o_frag[parakeet_rn][4] * parakeet_il0;"
    )
    lines.append(
      f"        if (parakeet_c8 + 1 < parakeet_D) {em.data(o_buf)}[parakeet_base0 + parakeet_c8 + 1] = parakeet_o_frag[parakeet_rn][5] * parakeet_il0;"
    )
    lines.append("      }")
    lines.append("      if (parakeet_g1 < parakeet_M) {")
    lines.append(
      f"        if (parakeet_c0 < parakeet_D) {em.data(o_buf)}[parakeet_base1 + parakeet_c0] = parakeet_o_frag[parakeet_rn][2] * parakeet_il1;"
    )
    lines.append(
      f"        if (parakeet_c0 + 1 < parakeet_D) {em.data(o_buf)}[parakeet_base1 + parakeet_c0 + 1] = parakeet_o_frag[parakeet_rn][3] * parakeet_il1;"
    )
    lines.append(
      f"        if (parakeet_c8 < parakeet_D) {em.data(o_buf)}[parakeet_base1 + parakeet_c8] = parakeet_o_frag[parakeet_rn][6] * parakeet_il1;"
    )
    lines.append(
      f"        if (parakeet_c8 + 1 < parakeet_D) {em.data(o_buf)}[parakeet_base1 + parakeet_c8 + 1] = parakeet_o_frag[parakeet_rn][7] * parakeet_il1;"
    )
    lines.append("      }")
    lines.append("    }")
    lines.append("  } else if (parakeet_gi < parakeet_M) {")
  else:
    lines.append("  if (parakeet_gi < parakeet_M) {")
  if unnorm:
    lines.append(f"    const float parakeet_inv_l = {one_lit};")
  else:
    lines.append(f"    const float parakeet_inv_l = {one_lit} / parakeet_sh_l[parakeet_r];")
  lines.append(f"    for (int parakeet_u = 0; parakeet_u < {o_reg_cnt}; ++parakeet_u) {{")
  lines.append(f"      const {idx_t} parakeet_gd = parakeet_u * {lanes_per_row} + parakeet_lt;")
  lines.append("      if (parakeet_gd < parakeet_D) {")
  lines.append(
    f"        {em.data(o_buf)}[parakeet_o_row_base + parakeet_gd] = parakeet_o_reg[parakeet_u] * parakeet_inv_l;"
  )
  lines.append("      }")
  lines.append("    }")
  lines.append(
    f"    for ({idx_t} parakeet_d = parakeet_lt + {reg_d_lim}; parakeet_d < parakeet_D; parakeet_d += {lanes_per_row}) {{"
  )
  lines.append(f"      {em.data(o_buf)}[parakeet_o_row_base + parakeet_d] *= parakeet_inv_l;")
  lines.append("    }")
  lines.append("  }")
  lines.append("  if (parakeet_gi < parakeet_M && parakeet_lt == 0) {")
  if "m" in plan.out_bufs:
    lines.append(f"    {em.data(plan.out_bufs['m'])}[parakeet_row_flat] = parakeet_sh_m[parakeet_r];")
  if "l" in plan.out_bufs:
    lines.append(f"    {em.data(plan.out_bufs['l'])}[parakeet_row_flat] = parakeet_sh_l[parakeet_r];")
  if "lse" in plan.out_bufs:
    lines.append(
      f"    {em.data(plan.out_bufs['lse'])}[parakeet_row_flat] = parakeet_sh_m[parakeet_r] + {logf}(parakeet_sh_l[parakeet_r]);"
    )
  lines.append("  }")
  if use_dyn_persistent:
    emit_c_dynamic_atomic_loop_end(lines, idx_t=idx_t, barrier=barrier)
  if modern_kind == "tcgen05":
    lines.append("  __syncthreads();")
    lines.append("  if (parakeet_sgid == 0) {")
    lines.append(
      "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
    )
    lines.append(
      '    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 128;\\n" :: "r"(parakeet_flash_tmem_base) : "memory");'
    )
    lines.append("#endif")
    lines.append("  }")
  lines.append("}")

  mm_static_smem = (
    ((bm * 3 + bm * lanes_per_row) * 4 + (bm * 12 if has_mask_buf else 0))
    if use_bn64
    else (
      (a_elems + b_elems + max(v_elems, s_elems) + bm * 3 + bm * lanes_per_row) * 4 + (bm * 12 if has_mask_buf else 0)
    )
  )
  written = {b.uid for b in plan.out_bufs.values()}
  grid_shape = [*plan.batch_shape, plan.m_dim, ir.Const(1, ops.I)]
  shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in grid_shape]
  flash_tiled_meta: dict = {
    "bm": bm,
    "bn": 1,
    "bk": bk,
    "tm": 1,
    "tn": 1,
    "threads": MM_THREADS,
    "dynamic_smem_bytes": dynamic_smem_bytes,
    "static_smem_bytes": mm_static_smem,
    "regs_per_thread": 128,
    "elem_bytes": 4,
    "persistent_mode": 2 if use_dyn_persistent else 0,
    "has_work_counter": use_dyn_persistent,
    "scheduler": "dynamic_atomic_persistent" if use_dyn_persistent else "direct_grid",
    "clc_scaffold": bool(is_cuda and sched.clc_scaffold),
    "matrix_unit": modern_kind if modern_kind is not None else ("wmma" if is_cuda else "simdgroup_matrix"),
    "shape": shape_meta,
  }
  flash_extra: dict = {"tiled": flash_tiled_meta}
  if modern_kind is not None:
    flash_tiled_meta["arch_accelerated"] = True
    flash_extra["arch_accelerated"] = True
    if modern_kind == "tcgen05":
      flash_tiled_meta["tmem_columns_used"] = 128
      flash_tiled_meta["acc_stages"] = 2
      flash_tiled_meta["cta_group"] = 1
      flash_tiled_meta["tcgen05_shape"] = (64, 64, 8)
    elif modern_kind == "wgmma":
      flash_tiled_meta["wgmma_shape"] = (64, 64, 8)
  if flash_tma_plan is not None:
    flash_tiled_meta["cluster_shape"] = flash_tma_plan[0].cluster_shape
    flash_tiled_meta["warp_roles"] = flash_tma_plan[1]
    flash_tiled_meta["tma_eligible"] = flash_tma_plan[2]
    flash_tiled_meta["uses_tma"] = False
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra=flash_extra,
  )


def _generate_monoid_lse_matrix_unit(
  loop: ParLoop,
  plan: MonoidalTilePlan,
  free: list[Var],
  target: str,
  em: CFamilyEmitter,
  prelude: str,
  max_buffers: int | None,
  max_shared_mem_bytes: int = 48 * 1024,
  profile: TargetProfile | None = None,
  warp_specialized: bool = False,
) -> KernelPlan:
  """Generate low-register hardware matrix-unit Cut Cross-Entropy / LogSumExp kernel
  (Metal ``32x32x32`` ``simdgroup_matrix`` / CUDA ``64x128x32`` XOR-swizzled register-direct TF32 MMA)."""
  is_cuda = target == "cuda"
  if is_cuda:
    # CUDA 64x128x{32,16} (4x2 warp grid, 8 warps = 256 threads, 4x 16x16 MMA/warp)
    # with analytic multi-stage circular-buffer cp.async.cg / mbarrier DMA + 0-way XOR-swizzled SMEM.
    mma_atom = select_mma_atom("wmma", "float32")
    if profile is None:
      smem = max(int(max_shared_mem_bytes), STATIC_CUDA_SHARED_LIMIT)
      eff_prof = replace(TargetProfile.for_cuda_arch((8, 0), shared_mem_bytes=smem), optin_shared_mem_bytes=smem)
    else:
      eff_smem = profile.effective_shared_mem_bytes(optin=True)
      if max_shared_mem_bytes > 0 and (eff_smem <= 0 or max_shared_mem_bytes < eff_smem):
        eff_prof = replace(
          profile,
          shared_mem_bytes=min(profile.shared_mem_bytes, max_shared_mem_bytes)
          if profile.shared_mem_bytes > 0
          else max_shared_mem_bytes,
          optin_shared_mem_bytes=min(profile.optin_shared_mem_bytes, max_shared_mem_bytes)
          if profile.optin_shared_mem_bytes > 0
          else max_shared_mem_bytes,
        )
      else:
        eff_prof = profile
    eff_total_smem = eff_prof.effective_shared_mem_bytes(optin=True)
    if eff_total_smem <= 0:
      eff_total_smem = max(max_shared_mem_bytes, STATIC_CUDA_SHARED_LIMIT)

    bm, bn, bk, threads = 64, 128, 32, 256
    a_d0_fast = _stage_prefers_dim0_fast(plan.stages["h"])
    b_d0_fast = _stage_prefers_dim0_fast(plan.stages["w"])
    a_col_major = a_d0_fast
    b_col_major = not b_d0_fast
    a_unit = _extract_unit_stride_load(
      plan.stages["h"], plan.stages["h"].index[0] if a_col_major else plan.stages["h"].index[1]
    )
    b_unit = _extract_unit_stride_load(
      plan.stages["w"], plan.stages["w"].index[1] if b_col_major else plan.stages["w"].index[0]
    )
    meta_bytes = 2048  # sh_m, sh_l, sh_red, optional sh_tgt/sh_pick, optional mbarrier

    def _lse_stage_geom(
      cur_bk: int,
    ) -> tuple[int, int, int, int, StageLayout, StageLayout, int, int, int, int, int]:
      a_s, a_f = (cur_bk, bm) if a_col_major else (bm, cur_bk)
      b_s, b_f = (bn, cur_bk) if b_col_major else (cur_bk, bn)
      a_stg = StageLayout.for_operand(
        a_s,
        a_f,
        4,
        col_major=a_col_major,
        copy_kind="cp_async_16" if a_unit is not None else "elementwise",
      )
      b_stg = StageLayout.for_operand(
        b_s,
        b_f,
        4,
        col_major=b_col_major,
        copy_kind="cp_async_16" if b_unit is not None else "elementwise",
      )
      return (
        a_s,
        a_f,
        b_s,
        b_f,
        a_stg,
        b_stg,
        a_stg.stride,
        b_stg.stride,
        a_stg.stage_elts,
        b_stg.stage_elts,
        a_stg.stage_bytes + b_stg.stage_bytes,
      )

    a_slow, a_fast, b_slow, b_fast, a_stage, b_stage, a_stride, b_stride, a_size, b_size, in_stage_bytes = (
      _lse_stage_geom(bk)
    )
    if eff_total_smem < meta_bytes + 2 * in_stage_bytes:
      bk = 16
      a_slow, a_fast, b_slow, b_fast, a_stage, b_stage, a_stride, b_stride, a_size, b_size, in_stage_bytes = (
        _lse_stage_geom(bk)
      )

    k_const = int(plan.k_dim.value) if isinstance(plan.k_dim, ir.Const) else None
    k_tiles_hint = max(1, (k_const + bk - 1) // bk) if (k_const is not None and k_const > 0) else None
    lse_budget = choose_pipeline_budget(
      eff_prof,
      in_stage_bytes,
      meta_bytes=meta_bytes,
      k_tiles_hint=k_tiles_hint,
      target_ctas_per_sm=2,
      allow_dynamic_smem=True,
    )
    n_stages = lse_budget.in_stages
    barrier_kind = lse_budget.barrier_kind
    use_dyn_smem = lse_budget.use_dynamic_smem
    dynamic_smem_bytes = (n_stages * in_stage_bytes) if use_dyn_smem else 0

    lse_tma_plan = _plan_tma_cluster_for_monoidal(
      plan,
      profile,
      bm,
      threads,
      [
        (plan.stages["h"], a_unit, a_fast, a_slow, 4),
        (plan.stages["w"], b_unit, b_fast, b_slow, 4),
      ],
    )
    zero_lit = "0.0f"
    neg_inf = "((float)(-INFINITY))"
    scalars, bufs = _prepare_kernel_args(free, target, em, max_buffers)

    lse_tma_ops: tuple[dict, ...] = ()
    use_lse_ws_tma = False
    if (
      warp_specialized
      and not plan.batch_shape
      and lse_tma_plan is not None
      and lse_tma_plan[2]
      and lse_tma_plan[1].is_specialized
      and not lse_tma_plan[1].uses_tmem
      and lse_tma_plan[1].compute_warps == 8
      and a_unit is not None
      and b_unit is not None
    ):
      op_h = extract_tma_2d_operand_meta(
        plan.stages["h"],
        a_unit,
        bufs,
        scalars,
        param_name="parakeet_tmap_a",
        box_fast=a_fast,
        box_slow=a_slow,
        elem_dtype="float32",
        swizzle_mode="none",
        d0_fast=a_col_major,
      )
      op_w = extract_tma_2d_operand_meta(
        plan.stages["w"],
        b_unit,
        bufs,
        scalars,
        param_name="parakeet_tmap_b",
        box_fast=b_fast,
        box_slow=b_slow,
        elem_dtype="float32",
        swizzle_mode="none",
        d0_fast=not b_col_major,
      )
      if op_h is not None and op_w is not None:
        use_lse_ws_tma = True
        lse_tma_ops = (op_h, op_w)
        a_stage = StageLayout(
          slow_dim=a_slow,
          fast_dim=a_fast,
          stride=a_fast,
          elem_bytes=4,
          swizzle=SwizzleSpec.identity(elem_bytes=4, fast_dim=a_fast),
          col_major=a_col_major,
          copy_kind="cp_async_16",
        )
        b_stage = StageLayout(
          slow_dim=b_slow,
          fast_dim=b_fast,
          stride=b_fast,
          elem_bytes=4,
          swizzle=SwizzleSpec.identity(elem_bytes=4, fast_dim=b_fast),
          col_major=b_col_major,
          copy_kind="cp_async_16",
        )
        a_stride = a_stage.stride
        b_stride = b_stage.stride
        a_size = a_stage.stage_elts
        b_size = b_stage.stage_elts
        in_stage_bytes = a_stage.stage_bytes + b_stage.stage_bytes
        if use_dyn_smem:
          dynamic_smem_bytes = n_stages * in_stage_bytes

    lse_tma_params = ("const void* parakeet_tmap_a", "const void* parakeet_tmap_b") if use_lse_ws_tma else ()
    lines, idx_t, sh_qual, barrier, _ = _emit_mm_header(em, target, prelude, scalars, bufs, lse_tma_params)
    lines.append(f"  const {idx_t} parakeet_M = ({idx_t})({em.expr(plan.m_dim)});")
    lines.append(f"  const {idx_t} parakeet_N = ({idx_t})({em.expr(plan.n_dim)});")
    lines.append(f"  const {idx_t} parakeet_K = ({idx_t})({em.expr(plan.k_dim)});")
    _emit_batch_unravel(em, plan, "parakeet_M", bm, idx_t, lines)
    lines.append(f"  const {idx_t} parakeet_i0 = parakeet_blk_r * {bm};")
    if use_lse_ws_tma:
      assert lse_tma_plan is not None
      lse_comp_lo = lse_tma_plan[1].compute_warp_range[0]
      lse_comp_base_tid = lse_comp_lo * 32
      lines.append(
        f"  const int parakeet_comp_sgid = ((int)parakeet_sgid >= {lse_comp_lo}) ? ((int)parakeet_sgid - {lse_comp_lo}) : 0;"
      )
      lines.append(
        f"  const {idx_t} parakeet_comp_tid = (parakeet_tid >= {lse_comp_base_tid}) ? (parakeet_tid - {lse_comp_base_tid}) : 0;"
      )
      lines.append("  const int parakeet_wm = parakeet_comp_sgid >> 1;")
      lines.append("  const int parakeet_wn = parakeet_comp_sgid & 1;")
    else:
      lines.append("  const int parakeet_wm = (int)(parakeet_sgid >> 1);")
      lines.append("  const int parakeet_wn = (int)(parakeet_sgid & 1);")
    lines.append("  const int parakeet_grp = (int)(parakeet_lane >> 2);")
    lines.append("  const int parakeet_t4 = (int)(parakeet_lane & 3);")
    lines.append("  const int parakeet_r0 = parakeet_wm * 16 + parakeet_grp;")
    lines.append("  const int parakeet_r1 = parakeet_r0 + 8;")
    lines.append(f"  const {idx_t} parakeet_g0 = parakeet_i0 + parakeet_r0;")
    lines.append(f"  const {idx_t} parakeet_g1 = parakeet_i0 + parakeet_r1;")
    if plan.score_scale is not None:
      lines.append(f"  const float parakeet_scale = (float)({em.expr(plan.score_scale)});")

    lse_rb_plan = RingBufferPlan(
      in_stages=n_stages,
      bk=bk,
      barrier_kind=barrier_kind,
      threads=threads,
      k_start_expr="0",
      k_end_expr="parakeet_K",
      idx_t=idx_t,
      barrier_stmt=barrier,
      drain_after_loop=True,
    )
    if use_dyn_smem:
      if use_lse_ws_tma:
        lines.append("  PARAKEET_EXTERN_SMEM_ALIGNED(parakeet_dyn_smem, 128);")
      else:
        lines.append("  PARAKEET_EXTERN_SMEM(parakeet_dyn_smem);")
      lines.append("  float* parakeet_sh_a = parakeet_dyn_smem;")
      lines.append(f"  float* parakeet_sh_b = parakeet_dyn_smem + {n_stages * a_size};")
    else:
      lse_align = 128 if use_lse_ws_tma else 16
      lines.append(f"  alignas({lse_align}) {sh_qual} float parakeet_sh_a[{n_stages}][{a_size}];")
      lines.append(f"  alignas({lse_align}) {sh_qual} float parakeet_sh_b[{n_stages}][{b_size}];")
    if use_lse_ws_tma:
      assert lse_tma_plan is not None
      emit_warp_specialized_tma_decls(
        n_stages, lse_tma_plan[1], lines, acc_stages=lse_budget.acc_stages, mbar_prefix="ab", pad="  "
      )
    else:
      emit_ring_buffer_decls(lse_rb_plan, lines, "  ")
    lines.append(f"  {sh_qual} float parakeet_sh_m[{bm}];")
    lines.append(f"  {sh_qual} float parakeet_sh_l[{bm}];")
    lines.append(f"  {sh_qual} float parakeet_sh_red[{bm * 2}];")

    has_target = "target_buf" in plan.aux_exprs and "target_index" in plan.aux_exprs
    if has_target:
      tbuf = plan.aux_exprs["target_buf"]
      tidx = plan.aux_exprs["target_index"]
      assert isinstance(tbuf, Var)
      lines.append(f"  {sh_qual} {idx_t} parakeet_sh_tgt[{bm}];")
      lines.append(f"  {sh_qual} float parakeet_sh_pick[{bm}];")
      lines.append(f"  if (parakeet_tid < {bm}) {{")
      lines.append("    parakeet_sh_pick[parakeet_tid] = 0.0f;")
      lines.append(f"    const {idx_t} parakeet_ti = parakeet_i0 + parakeet_tid;")
      lines.append("    if (parakeet_ti < parakeet_M) {")
      t_orig = next((x for x in ir.walk_expr(tidx) if isinstance(x, Var) and x.name.startswith("lo_")), None)
      if t_orig is not None:
        lines.append(f"      const {idx_t} {t_orig.name} = parakeet_ti;")
      lines.append(f"      {idx_t} parakeet_tv = ({idx_t}){em.data(tbuf)}[{em.expr(tidx)}];")
      lines.append("      if (parakeet_tv < 0) parakeet_tv += parakeet_N;")
      lines.append("      parakeet_sh_tgt[parakeet_tid] = parakeet_tv;")
      lines.append("    } else {")
      lines.append("      parakeet_sh_tgt[parakeet_tid] = -1;")
      lines.append("    }")
      lines.append("  }")

    lines.append(f"  if (parakeet_tid < {bm}) {{")
    lines.append(f"    parakeet_sh_m[parakeet_tid] = {neg_inf};")
    lines.append("    parakeet_sh_l[parakeet_tid] = 0.0f;")
    lines.append("  }")
    lines.append(f"  {barrier}")
    if has_target:
      lines.append(f"  const {idx_t} parakeet_tgt0 = parakeet_sh_tgt[parakeet_r0];")
      lines.append(f"  const {idx_t} parakeet_tgt1 = parakeet_sh_tgt[parakeet_r1];")

    a_flat_sz = a_size if use_dyn_smem else None
    b_flat_sz = b_size if use_dyn_smem else None

    def _emit_lse_loads(buf_expr: str | None, k_expr: str, pad_s: str) -> None:
      buf_s = buf_expr if buf_expr is not None else "0"
      st_h = plan.stages["h"]
      st_w = plan.stages["w"]
      h_svar, h_fvar = (st_h.index[1], st_h.index[0]) if a_col_major else (st_h.index[0], st_h.index[1])
      h_sbase, h_fbase = (k_expr, "parakeet_i0") if a_col_major else ("parakeet_i0", k_expr)
      h_slim, h_flim = ("parakeet_K", "parakeet_M") if a_col_major else ("parakeet_M", "parakeet_K")
      _emit_cuda_wmma_stage_load(
        em,
        st_h,
        "parakeet_sh_a",
        buf_s,
        a_slow,
        a_fast,
        a_stride,
        h_svar,
        h_fvar,
        h_sbase,
        h_fbase,
        h_slim,
        h_flim,
        threads,
        a_unit,
        lines,
        pad_s,
        swiz_mode=a_stage.swizzle,
        flat_tile_size=a_flat_sz,
      )
      w_svar, w_fvar = (st_w.index[0], st_w.index[1]) if b_col_major else (st_w.index[1], st_w.index[0])
      w_sbase, w_fbase = ("parakeet_j0", k_expr) if b_col_major else (k_expr, "parakeet_j0")
      w_slim, w_flim = ("parakeet_N", "parakeet_K") if b_col_major else ("parakeet_K", "parakeet_N")
      _emit_cuda_wmma_stage_load(
        em,
        st_w,
        "parakeet_sh_b",
        buf_s,
        b_slow,
        b_fast,
        b_stride,
        w_svar,
        w_fvar,
        w_sbase,
        w_fbase,
        w_slim,
        w_flim,
        threads,
        b_unit,
        lines,
        pad_s,
        swiz_mode=b_stage.swizzle,
        flat_tile_size=b_flat_sz,
      )

    def _a_smem(stage_e: str, r_e: str, k_e: str) -> str:
      if a_col_major:
        return a_stage.smem_offset_expr("parakeet_sh_a", stage_e, k_e, r_e, flat_tile_size=a_flat_sz)
      return a_stage.smem_offset_expr("parakeet_sh_a", stage_e, r_e, k_e, flat_tile_size=a_flat_sz)

    def _b_smem(stage_e: str, c_e: str, k_e: str) -> str:
      if b_col_major:
        return b_stage.smem_offset_expr("parakeet_sh_b", stage_e, c_e, k_e, flat_tile_size=b_flat_sz)
      return b_stage.smem_offset_expr("parakeet_sh_b", stage_e, k_e, c_e, flat_tile_size=b_flat_sz)

    def _emit_lse_compute(stg_expr: str | None, pad_c: str) -> None:
      stg_s = stg_expr if stg_expr is not None else "0"
      lines.append(f"{pad_c}#pragma unroll")
      lines.append(f"{pad_c}for (int parakeet_tk = 0; parakeet_tk < {bk}; parakeet_tk += {mma_atom.k}) {{")
      lines.append(f"{pad_c}  const int parakeet_ar = parakeet_wm * {mma_atom.m} + parakeet_grp;")
      lines.append(
        f"{pad_c}  const unsigned int parakeet_a0 = parakeet_f32_to_tf32({_a_smem(stg_s, 'parakeet_ar', 'parakeet_tk + parakeet_t4')});"
      )
      lines.append(
        f"{pad_c}  const unsigned int parakeet_a1 = parakeet_f32_to_tf32({_a_smem(stg_s, 'parakeet_ar + 8', 'parakeet_tk + parakeet_t4')});"
      )
      lines.append(
        f"{pad_c}  const unsigned int parakeet_a2 = parakeet_f32_to_tf32({_a_smem(stg_s, 'parakeet_ar', 'parakeet_tk + parakeet_t4 + 4')});"
      )
      lines.append(
        f"{pad_c}  const unsigned int parakeet_a3 = parakeet_f32_to_tf32({_a_smem(stg_s, 'parakeet_ar + 8', 'parakeet_tk + parakeet_t4 + 4')});"
      )
      lines.append(f"{pad_c}  #pragma unroll")
      lines.append(f"{pad_c}  for (int parakeet_rn = 0; parakeet_rn < 4; ++parakeet_rn) {{")
      lines.append(f"{pad_c}    const int parakeet_bc = parakeet_wn * 64 + parakeet_rn * 16 + parakeet_grp;")
      lines.append(
        f"{pad_c}    const unsigned int parakeet_b00 = parakeet_f32_to_tf32({_b_smem(stg_s, 'parakeet_bc', 'parakeet_tk + parakeet_t4')});"
      )
      lines.append(
        f"{pad_c}    const unsigned int parakeet_b01 = parakeet_f32_to_tf32({_b_smem(stg_s, 'parakeet_bc', 'parakeet_tk + parakeet_t4 + 4')});"
      )
      lines.append(
        f"{pad_c}    const unsigned int parakeet_b10 = parakeet_f32_to_tf32({_b_smem(stg_s, 'parakeet_bc + 8', 'parakeet_tk + parakeet_t4')});"
      )
      lines.append(
        f"{pad_c}    const unsigned int parakeet_b11 = parakeet_f32_to_tf32({_b_smem(stg_s, 'parakeet_bc + 8', 'parakeet_tk + parakeet_t4 + 4')});"
      )
      lines.append(
        f"{pad_c}    parakeet_mma_m16n8k8_tf32(parakeet_s_frag[parakeet_rn][0], parakeet_s_frag[parakeet_rn][1], parakeet_s_frag[parakeet_rn][2], parakeet_s_frag[parakeet_rn][3], "
        "parakeet_a0, parakeet_a1, parakeet_a2, parakeet_a3, parakeet_b00, parakeet_b01, "
        "parakeet_s_frag[parakeet_rn][0], parakeet_s_frag[parakeet_rn][1], parakeet_s_frag[parakeet_rn][2], parakeet_s_frag[parakeet_rn][3]);"
      )
      lines.append(
        f"{pad_c}    parakeet_mma_m16n8k8_tf32(parakeet_s_frag[parakeet_rn][4], parakeet_s_frag[parakeet_rn][5], parakeet_s_frag[parakeet_rn][6], parakeet_s_frag[parakeet_rn][7], "
        "parakeet_a0, parakeet_a1, parakeet_a2, parakeet_a3, parakeet_b10, parakeet_b11, "
        "parakeet_s_frag[parakeet_rn][4], parakeet_s_frag[parakeet_rn][5], parakeet_s_frag[parakeet_rn][6], parakeet_s_frag[parakeet_rn][7]);"
      )
      lines.append(f"{pad_c}  }}")
      lines.append(f"{pad_c}}}")

    def _emit_lse_j_softmax_update(pad_j: str, red_tid: str, red_barrier: str) -> None:
      # Register-direct row max + optional target gather across the 4 MMA tiles (64 cols/warp)
      lines.append(f"{pad_j}float parakeet_lm0 = {neg_inf};")
      lines.append(f"{pad_j}float parakeet_lm1 = {neg_inf};")
      lines.append(f"{pad_j}const {idx_t} parakeet_jbase = parakeet_j0 + parakeet_wn * 64 + parakeet_t4 * 2;")
      lines.append(f"{pad_j}#pragma unroll")
      lines.append(f"{pad_j}for (int parakeet_rn = 0; parakeet_rn < 4; ++parakeet_rn) {{")
      lines.append(f"{pad_j}  const {idx_t} parakeet_c0 = parakeet_jbase + parakeet_rn * 16;")
      lines.append(f"{pad_j}  const {idx_t} parakeet_c8 = parakeet_c0 + 8;")
      scale_mul = " * parakeet_scale" if plan.score_scale is not None else ""
      for reg_i, c_expr, row_tag in (
        (0, "parakeet_c0", "0"),
        (1, "parakeet_c0 + 1", "0"),
        (4, "parakeet_c8", "0"),
        (5, "parakeet_c8 + 1", "0"),
        (2, "parakeet_c0", "1"),
        (3, "parakeet_c0 + 1", "1"),
        (6, "parakeet_c8", "1"),
        (7, "parakeet_c8 + 1", "1"),
      ):
        lines.append(f"{pad_j}  if (parakeet_g{row_tag} < parakeet_M && {c_expr} < parakeet_N) {{")
        lines.append(f"{pad_j}    float parakeet_v = parakeet_s_frag[parakeet_rn][{reg_i}]{scale_mul};")
        lines.append(f"{pad_j}    parakeet_s_frag[parakeet_rn][{reg_i}] = parakeet_v;")
        if has_target:
          lines.append(
            f"{pad_j}    if ({c_expr} == parakeet_tgt{row_tag}) parakeet_sh_pick[parakeet_r{row_tag}] = parakeet_v;"
          )
        lines.append(f"{pad_j}    parakeet_lm{row_tag} = fmaxf(parakeet_lm{row_tag}, parakeet_v);")
        lines.append(f"{pad_j}  }} else {{")
        lines.append(f"{pad_j}    parakeet_s_frag[parakeet_rn][{reg_i}] = {neg_inf};")
        lines.append(f"{pad_j}  }}")
      lines.append(f"{pad_j}}}")
      lines.append(f"{pad_j}parakeet_lm0 = fmaxf(parakeet_lm0, parakeet_shfl_xor(parakeet_lm0, 1));")
      lines.append(f"{pad_j}parakeet_lm0 = fmaxf(parakeet_lm0, parakeet_shfl_xor(parakeet_lm0, 2));")
      lines.append(f"{pad_j}parakeet_lm1 = fmaxf(parakeet_lm1, parakeet_shfl_xor(parakeet_lm1, 1));")
      lines.append(f"{pad_j}parakeet_lm1 = fmaxf(parakeet_lm1, parakeet_shfl_xor(parakeet_lm1, 2));")
      lines.append(f"{pad_j}if (parakeet_t4 == 0) {{")
      lines.append(f"{pad_j}  parakeet_sh_red[parakeet_r0 * 2 + parakeet_wn] = parakeet_lm0;")
      lines.append(f"{pad_j}  parakeet_sh_red[parakeet_r1 * 2 + parakeet_wn] = parakeet_lm1;")
      lines.append(f"{pad_j}}}")
      lines.append(f"{pad_j}{red_barrier}")
      lines.append(f"{pad_j}if ({red_tid} < {bm}) {{")
      lines.append(f"{pad_j}  if (parakeet_i0 + {red_tid} < parakeet_M) {{")
      lines.append(
        f"{pad_j}    float parakeet_tm = fmaxf(parakeet_sh_red[{red_tid} * 2], parakeet_sh_red[{red_tid} * 2 + 1]);"
      )
      lines.append(f"{pad_j}    if (parakeet_j0 == 0) {{")
      lines.append(f"{pad_j}      parakeet_sh_m[{red_tid}] = parakeet_tm;")
      lines.append(f"{pad_j}    }} else {{")
      lines.append(f"{pad_j}      float parakeet_mold = parakeet_sh_m[{red_tid}];")
      lines.append(f"{pad_j}      float parakeet_mnew = fmaxf(parakeet_mold, parakeet_tm);")
      lines.append(f"{pad_j}      parakeet_sh_m[{red_tid}] = parakeet_mnew;")
      lines.append(
        f"{pad_j}      parakeet_sh_l[{red_tid}] *= parakeet_exp2_approx_f32((parakeet_mold - parakeet_mnew) * 1.4426950408889634f);"
      )
      lines.append(f"{pad_j}    }}")
      lines.append(f"{pad_j}  }}")
      lines.append(f"{pad_j}}}")
      lines.append(f"{pad_j}{red_barrier}")
      lines.append(f"{pad_j}const float parakeet_mc0 = parakeet_sh_m[parakeet_r0];")
      lines.append(f"{pad_j}const float parakeet_mc1 = parakeet_sh_m[parakeet_r1];")
      lines.append(f"{pad_j}float parakeet_ls0 = 0.0f;")
      lines.append(f"{pad_j}float parakeet_ls1 = 0.0f;")
      lines.append(f"{pad_j}#pragma unroll")
      lines.append(f"{pad_j}for (int parakeet_rn = 0; parakeet_rn < 4; ++parakeet_rn) {{")
      for reg_i, row_tag in ((0, "0"), (1, "0"), (4, "0"), (5, "0"), (2, "1"), (3, "1"), (6, "1"), (7, "1")):
        lines.append(
          f"{pad_j}  if (parakeet_s_frag[parakeet_rn][{reg_i}] > {neg_inf}) parakeet_ls{row_tag} += parakeet_exp2_approx_f32((parakeet_s_frag[parakeet_rn][{reg_i}] - parakeet_mc{row_tag}) * 1.4426950408889634f);"
        )
      lines.append(f"{pad_j}}}")
      lines.append(f"{pad_j}parakeet_ls0 += parakeet_shfl_xor(parakeet_ls0, 1);")
      lines.append(f"{pad_j}parakeet_ls0 += parakeet_shfl_xor(parakeet_ls0, 2);")
      lines.append(f"{pad_j}parakeet_ls1 += parakeet_shfl_xor(parakeet_ls1, 1);")
      lines.append(f"{pad_j}parakeet_ls1 += parakeet_shfl_xor(parakeet_ls1, 2);")
      lines.append(f"{pad_j}if (parakeet_t4 == 0) {{")
      lines.append(f"{pad_j}  parakeet_sh_red[parakeet_r0 * 2 + parakeet_wn] = parakeet_ls0;")
      lines.append(f"{pad_j}  parakeet_sh_red[parakeet_r1 * 2 + parakeet_wn] = parakeet_ls1;")
      lines.append(f"{pad_j}}}")
      lines.append(f"{pad_j}{red_barrier}")
      lines.append(f"{pad_j}if ({red_tid} < {bm} && parakeet_i0 + {red_tid} < parakeet_M) {{")
      lines.append(
        f"{pad_j}  parakeet_sh_l[{red_tid}] += (parakeet_sh_red[{red_tid} * 2] + parakeet_sh_red[{red_tid} * 2 + 1]);"
      )
      lines.append(f"{pad_j}}}")
      lines.append(f"{pad_j}{red_barrier}")

    def _emit_lse_epilogue_store(pad_e: str, out_tid: str) -> None:
      lines.append(f"{pad_e}if ({out_tid} < {bm}) {{")
      lines.append(f"{pad_e}  const {idx_t} parakeet_gi_out = parakeet_i0 + {out_tid};")
      lines.append(f"{pad_e}  if (parakeet_gi_out < parakeet_M) {{")
      lines.append(f"{pad_e}    const {idx_t} parakeet_rf = parakeet_batch_id * parakeet_M + parakeet_gi_out;")
      lines.append(f"{pad_e}    const float parakeet_lse = parakeet_sh_m[{out_tid}] + logf(parakeet_sh_l[{out_tid}]);")
      if "m" in plan.out_bufs:
        lines.append(f"{pad_e}    {em.data(plan.out_bufs['m'])}[parakeet_rf] = parakeet_sh_m[{out_tid}];")
      if "l" in plan.out_bufs:
        lines.append(f"{pad_e}    {em.data(plan.out_bufs['l'])}[parakeet_rf] = parakeet_sh_l[{out_tid}];")
      if "out" in plan.out_bufs and has_target:
        lines.append(
          f"{pad_e}    {em.data(plan.out_bufs['out'])}[parakeet_rf] = parakeet_sh_pick[{out_tid}] - parakeet_lse;"
        )
      if "lse_sub_picked" in plan.out_bufs and has_target:
        lines.append(
          f"{pad_e}    {em.data(plan.out_bufs['lse_sub_picked'])}[parakeet_rf] = parakeet_lse - parakeet_sh_pick[{out_tid}];"
        )
      if "picked_sub_m" in plan.out_bufs and has_target:
        lines.append(
          f"{pad_e}    {em.data(plan.out_bufs['picked_sub_m'])}[parakeet_rf] = parakeet_sh_pick[{out_tid}] - parakeet_sh_m[{out_tid}];"
        )
      if "lse" in plan.out_bufs:
        lines.append(f"{pad_e}    {em.data(plan.out_bufs['lse'])}[parakeet_rf] = parakeet_lse;")
      lines.append(f"{pad_e}  }}")
      lines.append(f"{pad_e}}}")

    if use_lse_ws_tma:
      # Hoist mbarrier init + setmaxnreg ONCE outside the outer j0 loop; run a single
      # continuous producer/consumer circular ring across all (j0, k0) tiles with compute-only
      # named barriers (bar.sync 1, comp_threads) for the softmax reduction.
      assert lse_tma_plan is not None and a_unit is not None and b_unit is not None
      ws_cluster, ws_roles, _ = lse_tma_plan
      s_in = max(2, int(n_stages))
      comp_warps = ws_roles.compute_warps
      comp_threads_ws = comp_warps * 32
      prod_lo, prod_hi = ws_roles.producer_warp_range
      comp_lo, comp_hi = ws_roles.compute_warp_range
      has_mcast_row = ws_cluster.uses_multicast_a
      has_mcast_col = ws_cluster.uses_multicast_b
      any_mcast = has_mcast_row or has_mcast_col
      tx_bytes = ws_cluster.tma_expected_tx_bytes(a_slow * a_fast * 4, b_slow * b_fast * 4)

      lines.append("  const int parakeet_warp_id = (int)(parakeet_tid >> 5);")
      if ws_cluster.is_clustered:
        lines.append("  const unsigned int parakeet_cta_rank = parakeet_cluster_rank();")
        lines.append(f"  const unsigned int parakeet_cta_m = parakeet_cta_rank % {ws_cluster.cluster_m}u;")
        lines.append(f"  const unsigned int parakeet_cta_n = parakeet_cta_rank / {ws_cluster.cluster_m}u;")
      lines.append("  if (parakeet_tid == 0) {")
      lines.append("    parakeet_tma_prefetch_desc(parakeet_tmap_a);")
      lines.append("    parakeet_tma_prefetch_desc(parakeet_tmap_b);")
      lines.append(f"    unsigned int parakeet_empty_cnt = {comp_warps}u;")
      if has_mcast_row:
        lines.append(f"    if (parakeet_cta_n == 0u) parakeet_empty_cnt += {(ws_cluster.cluster_n - 1) * comp_warps}u;")
      if has_mcast_col:
        lines.append(f"    if (parakeet_cta_m == 0u) parakeet_empty_cnt += {(ws_cluster.cluster_m - 1) * comp_warps}u;")
      lines.append("    #pragma unroll")
      lines.append(f"    for (int parakeet_ms = 0; parakeet_ms < {s_in}; ++parakeet_ms) {{")
      lines.append("      parakeet_mbarrier_init(&ab_full_mbar[parakeet_ms], 1u);")
      lines.append("      parakeet_mbarrier_init(&ab_empty_mbar[parakeet_ms], parakeet_empty_cnt);")
      lines.append("    }")
      lines.append("  }")
      if ws_cluster.is_clustered:
        lines.append("  parakeet_fence_mbarrier_init_cluster();")
        lines.append("  parakeet_cluster_sync();")
      else:
        lines.append("  __syncthreads();")

      a_dst_expr = (
        f"(void*)&parakeet_sh_a[(parakeet_prod_stage) * {a_size}]"
        if use_dyn_smem
        else "(void*)parakeet_sh_a[parakeet_prod_stage]"
      )
      b_dst_expr = (
        f"(void*)&parakeet_sh_b[(parakeet_prod_stage) * {b_size}]"
        if use_dyn_smem
        else "(void*)parakeet_sh_b[parakeet_prod_stage]"
      )
      a_c0, a_c1 = ("parakeet_i0", "parakeet_k0") if a_col_major else ("parakeet_k0", "parakeet_i0")
      b_c0, b_c1 = ("parakeet_k0", "parakeet_j0") if b_col_major else ("parakeet_j0", "parakeet_k0")
      base_mask_a = sum(1 << (n_i * ws_cluster.cluster_m) for n_i in range(ws_cluster.cluster_n))
      base_mask_b = (1 << ws_cluster.cluster_m) - 1

      lines.append(f"  if (parakeet_warp_id >= {prod_lo} && parakeet_warp_id < {prod_hi}) {{")
      if ws_roles.uses_setmaxnreg:
        lines.append(f"    parakeet_setmaxnreg_dec<{ws_roles.producer_regs}>();")
      lines.append(f"    if (parakeet_warp_id == {prod_lo} && parakeet_elect_one_sync()) {{")
      lines.append("      int parakeet_prod_stage = 0;")
      lines.append("      unsigned int parakeet_prod_phase = 0u;")
      lines.append("      int parakeet_prod_iter = 0;")
      if has_mcast_row:
        lines.append(
          f"      const unsigned short parakeet_mcast_row = (unsigned short)({base_mask_a}u << parakeet_cta_m);"
        )
      if has_mcast_col:
        lines.append(
          f"      const unsigned short parakeet_mcast_col = (unsigned short)({base_mask_b}u << (parakeet_cta_n * {ws_cluster.cluster_m}u));"
        )
      lines.append(f"      for ({idx_t} parakeet_j0 = 0; parakeet_j0 < parakeet_N; parakeet_j0 += {bn}) {{")
      lines.append(f"        for ({idx_t} parakeet_k0 = 0; parakeet_k0 < parakeet_K; parakeet_k0 += {bk}) {{")
      lines.append(f"          if (parakeet_prod_iter >= {s_in}) {{")
      lines.append("            parakeet_mbarrier_wait(&ab_empty_mbar[parakeet_prod_stage], parakeet_prod_phase);")
      lines.append("          }")
      lines.append(f"          parakeet_mbarrier_expect_tx(&ab_full_mbar[parakeet_prod_stage], {tx_bytes}u);")
      if has_mcast_row:
        lines.append("          if (parakeet_cta_n == 0u) {")
        lines.append(
          f"            parakeet_tma_load_2d_mcast({a_dst_expr}, parakeet_tmap_a, (int)({a_c0}), (int)({a_c1}), &ab_full_mbar[parakeet_prod_stage], parakeet_mcast_row);"
        )
        lines.append("          }")
      else:
        lines.append(
          f"          parakeet_tma_load_2d({a_dst_expr}, parakeet_tmap_a, (int)({a_c0}), (int)({a_c1}), &ab_full_mbar[parakeet_prod_stage]);"
        )
      if has_mcast_col:
        lines.append("          if (parakeet_cta_m == 0u) {")
        lines.append(
          f"            parakeet_tma_load_2d_mcast({b_dst_expr}, parakeet_tmap_b, (int)({b_c0}), (int)({b_c1}), &ab_full_mbar[parakeet_prod_stage], parakeet_mcast_col);"
        )
        lines.append("          }")
      else:
        lines.append(
          f"          parakeet_tma_load_2d({b_dst_expr}, parakeet_tmap_b, (int)({b_c0}), (int)({b_c1}), &ab_full_mbar[parakeet_prod_stage]);"
        )
      lines.append("          ++parakeet_prod_iter;")
      lines.append(f"          if (++parakeet_prod_stage == {s_in}) {{")
      lines.append("            parakeet_prod_stage = 0;")
      lines.append(f"            if (parakeet_prod_iter > {s_in}) parakeet_prod_phase ^= 1u;")
      lines.append("          }")
      lines.append("        }")
      lines.append("      }")
      lines.append("    }")
      lines.append(f"  }} else if (parakeet_warp_id >= {comp_lo} && parakeet_warp_id < {comp_hi}) {{")
      if ws_roles.uses_setmaxnreg:
        lines.append(f"    parakeet_setmaxnreg_inc<{ws_roles.consumer_regs}>();")
      lines.append("    int parakeet_cons_stage = 0;")
      lines.append("    unsigned int parakeet_cons_phase = 0u;")
      lines.append(f"    for ({idx_t} parakeet_j0 = 0; parakeet_j0 < parakeet_N; parakeet_j0 += {bn}) {{")
      lines.append("      float parakeet_s_frag[4][8] = {{0.0f}, {0.0f}, {0.0f}, {0.0f}};")
      lines.append(f"      for ({idx_t} parakeet_k0 = 0; parakeet_k0 < parakeet_K; parakeet_k0 += {bk}) {{")
      lines.append("        parakeet_mbarrier_wait(&ab_full_mbar[parakeet_cons_stage], parakeet_cons_phase);")
      _emit_lse_compute("parakeet_cons_stage", "        ")
      lines.append("        __syncwarp();")
      lines.append("        if (parakeet_elect_one_sync()) {")
      lines.append("          parakeet_mbarrier_arrive(&ab_empty_mbar[parakeet_cons_stage]);")
      if has_mcast_row:
        lines.append(
          "          if (parakeet_cta_n != 0u) parakeet_mbarrier_arrive_cluster(&ab_empty_mbar[parakeet_cons_stage], parakeet_cta_m);"
        )
      if has_mcast_col:
        lines.append(
          f"          if (parakeet_cta_m != 0u) parakeet_mbarrier_arrive_cluster(&ab_empty_mbar[parakeet_cons_stage], parakeet_cta_n * {ws_cluster.cluster_m}u);"
        )
      lines.append("        }")
      lines.append(f"        if (++parakeet_cons_stage == {s_in}) {{")
      lines.append("          parakeet_cons_stage = 0;")
      lines.append("          parakeet_cons_phase ^= 1u;")
      lines.append("        }")
      lines.append("      }")
      _emit_lse_j_softmax_update("      ", "parakeet_comp_tid", f"parakeet_bar_sync(1, {comp_threads_ws});")
      lines.append("    }")
      _emit_lse_epilogue_store("    ", "parakeet_comp_tid")
      lines.append("  }")
      if ws_cluster.is_clustered and any_mcast:
        lines.append("  parakeet_cluster_sync();")
    else:
      lines.append(f"  for ({idx_t} parakeet_j0 = 0; parakeet_j0 < parakeet_N; parakeet_j0 += {bn}) {{")
      lines.append("    float parakeet_s_frag[4][8] = {{0.0f}, {0.0f}, {0.0f}, {0.0f}};")
      emit_ring_buffer_loop(
        lse_rb_plan,
        _emit_lse_loads,
        _emit_lse_compute,
        lines,
        pad="    ",
        has_async_stage=(a_unit is not None or b_unit is not None),
        single_stage_indexed=True,
      )
      _emit_lse_j_softmax_update("    ", "parakeet_tid", barrier)
      lines.append("  }")
      _emit_lse_epilogue_store("  ", "parakeet_tid")
    lines.append("}")

    lse_mm_static_smem = (
      (0 if use_dyn_smem else n_stages * (a_size + b_size) * 4) + bm * 4 * 4 + (bm * 12 if has_target else 0)
    )
    written = {b.uid for b in plan.out_bufs.values()}
    grid_shape = [*plan.batch_shape, plan.m_dim, ir.Const(1, ops.I)]
    shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in grid_shape]
    lse_tiled_meta: dict = {
      "bm": bm,
      "bn": 1,
      "bk": bk,
      "tm": 1,
      "tn": 1,
      "threads": threads,
      "dynamic_smem_bytes": dynamic_smem_bytes,
      "static_smem_bytes": lse_mm_static_smem,
      "regs_per_thread": 112,
      "elem_bytes": 4,
      "in_stages": n_stages,
      "epi_stages": lse_budget.epi_stages,
      "acc_stages": lse_budget.acc_stages,
      "barrier_kind": barrier_kind,
      "ctas_per_sm": lse_budget.ctas_per_sm,
      "matrix_unit": "wmma",
      "shape": shape_meta,
    }
    if n_stages >= 2:
      lse_tiled_meta["cp_async_stages"] = n_stages
    lse_extra: dict = {"tiled": lse_tiled_meta}
    if lse_tma_plan is not None:
      lse_tiled_meta["cluster_shape"] = lse_tma_plan[0].cluster_shape
      lse_tiled_meta["warp_roles"] = lse_tma_plan[1]
      lse_tiled_meta["tma_eligible"] = lse_tma_plan[2]
      lse_tiled_meta["uses_tma"] = bool(use_lse_ws_tma)
      if use_lse_ws_tma:
        lse_tiled_meta["threads"] = lse_tma_plan[1].total_threads
        lse_tiled_meta["warp_specialized"] = True
        lse_tiled_meta["tma_descriptor_params"] = ("parakeet_tmap_a", "parakeet_tmap_b")
        lse_tiled_meta["tma_operands"] = lse_tma_ops
        if lse_tma_plan[0].is_clustered:
          lse_tiled_meta["launch_cluster"] = lse_tma_plan[0].cluster_dim
        if profile is not None and profile.supports_arch_accelerated():
          lse_extra["arch_accelerated"] = True
    lse_kp = KernelPlan(
      loop=loop,
      source="\n".join(lines),
      scalars=scalars,
      bufs=bufs,
      errors=em.errors,
      written={v.uid for v in bufs if v.uid in written},
      extra=lse_extra,
    )
    if lse_tma_plan is not None and use_lse_ws_tma:
      fb_lse = _generate_monoid_lse_matrix_unit(
        loop,
        plan,
        free,
        target,
        type(em)(),
        prelude,
        max_buffers,
        max_shared_mem_bytes=max_shared_mem_bytes,
        profile=profile,
        warp_specialized=False,
      )
      return _attach_monoidal_fallback(lse_kp, fb_lse, plan, profile, default_bk=bk)
    return lse_kp

  bm = MM_METAL_BM
  bn = MM_METAL_BN
  bk = MM_METAL_BK
  lanes_per_row = 2 if is_cuda else 4
  cols_per_lane = bn // lanes_per_row
  k_stride = bk + 4
  s_stride = bn + 4
  b_kt_stride = bn + 4

  zero_lit = "0.0f" if is_cuda else "0.0"
  neg_inf = "((float)(-INFINITY))" if is_cuda else "(-INFINITY)"
  expf = "expf" if is_cuda else "exp"
  logf = "logf" if is_cuda else "log"
  fmax = "fmaxf" if is_cuda else "fmax"

  scalars, bufs = _prepare_kernel_args(free, target, em, max_buffers)

  lines, idx_t, sh_qual, barrier, warp_barrier = _emit_mm_header(em, target, prelude, scalars, bufs)
  lines.append(f"  const {idx_t} parakeet_M = ({idx_t})({em.expr(plan.m_dim)});")
  lines.append(f"  const {idx_t} parakeet_N = ({idx_t})({em.expr(plan.n_dim)});")
  lines.append(f"  const {idx_t} parakeet_K = ({idx_t})({em.expr(plan.k_dim)});")
  _emit_batch_unravel(em, plan, "parakeet_M", bm, idx_t, lines)
  if is_cuda and (
    (plan.mask_buf is not None and plan.mask_index is not None and plan.mask_fill is not None)
    or (plan.mask_cond is not None and plan.mask_fill is not None)
  ):
    lines.append("  const long long parakeet_i0 = (parakeet_nb_r - 1 - parakeet_blk_r) * " + str(bm) + ";")
  else:
    lines.append(f"  const {idx_t} parakeet_i0 = parakeet_blk_r * {bm};")
  lines.append(f"  const {idx_t} parakeet_gi = parakeet_i0 + parakeet_r;")
  lines.append(f"  const {idx_t} parakeet_row_flat = parakeet_batch_id * parakeet_M + parakeet_gi;")
  if plan.score_scale is not None:
    lines.append(f"  const float parakeet_scale = (float)({em.expr(plan.score_scale)});")

  lines.append(f"  {sh_qual} float parakeet_sh_a[{bm * k_stride}];")
  lines.append(f"  {sh_qual} float parakeet_sh_b[{bk * b_kt_stride if is_cuda else bn * k_stride}];")
  lines.append(f"  {sh_qual} float parakeet_sh_s[{bm * s_stride}];")
  lines.append(f"  {sh_qual} float parakeet_sh_m[{bm}];")
  lines.append(f"  {sh_qual} float parakeet_sh_l[{bm}];")
  lines.append(f"  {sh_qual} float parakeet_sh_red[{bm * lanes_per_row}];")

  has_target = "target_buf" in plan.aux_exprs and "target_index" in plan.aux_exprs
  if has_target:
    tbuf = plan.aux_exprs["target_buf"]
    tidx = plan.aux_exprs["target_index"]
    assert isinstance(tbuf, Var)
    lines.append(f"  {sh_qual} {idx_t} parakeet_sh_tgt[{bm}];")
    lines.append(f"  {sh_qual} float parakeet_sh_pick[{bm}];")
    lines.append("  if (parakeet_lt == 0) {")
    lines.append(f"    parakeet_sh_pick[parakeet_r] = {zero_lit};")
    lines.append("    if (parakeet_gi < parakeet_M) {")
    t_orig = next((x for x in ir.walk_expr(tidx) if isinstance(x, Var) and x.name.startswith("lo_")), None)
    if t_orig is not None:
      lines.append(f"      const {idx_t} {t_orig.name} = parakeet_gi;")
    lines.append(f"      {idx_t} parakeet_tv = ({idx_t}){em.data(tbuf)}[{em.expr(tidx)}];")
    lines.append("      if (parakeet_tv < 0) parakeet_tv += parakeet_N;")
    lines.append("      parakeet_sh_tgt[parakeet_r] = parakeet_tv;")
    lines.append("    } else {")
    lines.append("      parakeet_sh_tgt[parakeet_r] = -1;")
    lines.append("    }")
    lines.append("  }")

  lines.append("  if (parakeet_lt == 0) {")
  lines.append(f"    parakeet_sh_m[parakeet_r] = {neg_inf};")
  lines.append(f"    parakeet_sh_l[parakeet_r] = {zero_lit};")
  lines.append("  }")
  lines.append(f"  {barrier}")

  lines.append(f"  for ({idx_t} parakeet_j0 = 0; parakeet_j0 < parakeet_N; parakeet_j0 += {bn}) {{")
  if is_cuda:
    lines.append("    float parakeet_s_frag[2][8] = {{0.0f}, {0.0f}};")
  else:
    lines.append("    simdgroup_float8x8 parakeet_s_frag[4];")
    for rn in range(4):
      lines.append(f"    parakeet_s_frag[{rn}] = make_filled_simdgroup_matrix<float, 8, 8>(0.0);")

  lines.append(f"    for ({idx_t} parakeet_k0 = 0; parakeet_k0 < parakeet_K; parakeet_k0 += {bk}) {{")
  _emit_mm_stage_load_2d(
    em,
    plan.stages["h"],
    "parakeet_sh_a",
    bm,
    bk,
    k_stride,
    "parakeet_i0",
    "parakeet_k0",
    "parakeet_M",
    "parakeet_K",
    idx_t,
    lines,
    "      ",
    zero_lit,
  )
  _emit_mm_stage_load_2d(
    em,
    plan.stages["w"],
    "parakeet_sh_b",
    bn,
    bk,
    b_kt_stride if is_cuda else k_stride,
    "parakeet_j0",
    "parakeet_k0",
    "parakeet_N",
    "parakeet_K",
    idx_t,
    lines,
    "      ",
    zero_lit,
    transpose=is_cuda,
  )
  lines.append(f"      {barrier}")
  lines.append(
    f"      const {idx_t} parakeet_klen = parakeet_K - parakeet_k0 < {bk} ? parakeet_K - parakeet_k0 : {bk};"
  )
  lines.append(f"      for ({idx_t} parakeet_tk = 0; parakeet_tk < parakeet_klen; parakeet_tk += 8) {{")
  if is_cuda:
    lines.append(
      f"        parakeet_mma_16x16x8_row_row(parakeet_s_frag[0], &parakeet_sh_a[(parakeet_sgid * 16) * {k_stride} + parakeet_tk], {k_stride}, &parakeet_sh_b[parakeet_tk * {b_kt_stride}], {b_kt_stride});"
    )
    lines.append(
      f"        parakeet_mma_16x16x8_row_row(parakeet_s_frag[1], &parakeet_sh_a[(parakeet_sgid * 16) * {k_stride} + parakeet_tk], {k_stride}, &parakeet_sh_b[parakeet_tk * {b_kt_stride} + 16], {b_kt_stride});"
    )
  else:
    lines.append("        simdgroup_float8x8 parakeet_fa;")
    lines.append(
      f"        simdgroup_load(parakeet_fa, &parakeet_sh_a[(parakeet_sgid * 8) * {k_stride} + parakeet_tk], {k_stride});"
    )
    for rn in range(4):
      lines.append("        { simdgroup_float8x8 parakeet_fb;")
      lines.append(
        f"          simdgroup_load(parakeet_fb, &parakeet_sh_b[({rn * 8}) * {k_stride} + parakeet_tk], {k_stride}, ulong2(0, 0), true);"
      )
      lines.append(
        f"          simdgroup_multiply_accumulate(parakeet_s_frag[{rn}], parakeet_fa, parakeet_fb, parakeet_s_frag[{rn}]); }}"
      )
  lines.append("      }")
  lines.append(f"      {barrier}")
  lines.append("    }")

  if is_cuda:
    lines.append(
      f"    parakeet_mma_16x16x8_store(&parakeet_sh_s[(parakeet_sgid * 16) * {s_stride}], parakeet_s_frag[0], {s_stride});"
    )
    lines.append(
      f"    parakeet_mma_16x16x8_store(&parakeet_sh_s[(parakeet_sgid * 16) * {s_stride} + 16], parakeet_s_frag[1], {s_stride});"
    )
  else:
    for rn in range(4):
      lines.append(
        f"    simdgroup_store(parakeet_s_frag[{rn}], &parakeet_sh_s[(parakeet_sgid * 8) * {s_stride} + {rn * 8}], {s_stride});"
      )
  lines.append(f"    {warp_barrier}")

  lines.append(f"    float parakeet_lmax = {neg_inf};")
  lines.append(f"    for (int parakeet_c = 0; parakeet_c < {cols_per_lane}; ++parakeet_c) {{")
  lines.append(f"      const {idx_t} parakeet_jc = parakeet_c * {lanes_per_row} + parakeet_lt;")
  lines.append(f"      const {idx_t} parakeet_gj = parakeet_j0 + parakeet_jc;")
  lines.append(f"      float parakeet_sv = {neg_inf};")
  lines.append("      if (parakeet_gi < parakeet_M && parakeet_gj < parakeet_N) {")
  lines.append(f"        parakeet_sv = parakeet_sh_s[parakeet_r * {s_stride} + parakeet_jc];")
  if plan.score_scale is not None:
    lines.append("        parakeet_sv *= parakeet_scale;")
  if has_target:
    lines.append("        if (parakeet_gj == parakeet_sh_tgt[parakeet_r]) parakeet_sh_pick[parakeet_r] = parakeet_sv;")
  lines.append(f"        parakeet_lmax = {fmax}(parakeet_lmax, parakeet_sv);")
  lines.append("      }")
  lines.append(f"      parakeet_sh_s[parakeet_r * {s_stride} + parakeet_jc] = parakeet_sv;")
  lines.append("    }")
  lines.append(f"    parakeet_sh_red[parakeet_r * {lanes_per_row} + parakeet_lt] = parakeet_lmax;")
  lines.append(f"    {warp_barrier}")

  lines.append("    if (parakeet_lt == 0 && parakeet_gi < parakeet_M) {")
  if lanes_per_row == 2:
    lines.append(
      f"      float parakeet_tm = {fmax}(parakeet_sh_red[parakeet_r * 2], parakeet_sh_red[parakeet_r * 2 + 1]);"
    )
  else:
    lines.append(
      f"      float parakeet_tm = {fmax}({fmax}(parakeet_sh_red[parakeet_r * 4], parakeet_sh_red[parakeet_r * 4 + 1]), {fmax}(parakeet_sh_red[parakeet_r * 4 + 2], parakeet_sh_red[parakeet_r * 4 + 3]));"
    )
  lines.append("      if (parakeet_j0 == 0) {")
  lines.append("        parakeet_sh_m[parakeet_r] = parakeet_tm;")
  lines.append("      } else {")
  lines.append("        float parakeet_mold = parakeet_sh_m[parakeet_r];")
  lines.append(f"        float parakeet_mnew = {fmax}(parakeet_mold, parakeet_tm);")
  lines.append("        parakeet_sh_m[parakeet_r] = parakeet_mnew;")
  lines.append(f"        parakeet_sh_l[parakeet_r] *= {expf}(parakeet_mold - parakeet_mnew);")
  lines.append("      }")
  lines.append("    }")
  lines.append(f"    {warp_barrier}")

  lines.append("    const float parakeet_mcur = parakeet_sh_m[parakeet_r];")
  lines.append(f"    float parakeet_lsum = {zero_lit};")
  lines.append(f"    for (int parakeet_c = 0; parakeet_c < {cols_per_lane}; ++parakeet_c) {{")
  lines.append(f"      const {idx_t} parakeet_jc = parakeet_c * {lanes_per_row} + parakeet_lt;")
  lines.append(f"      const {idx_t} parakeet_gj = parakeet_j0 + parakeet_jc;")
  lines.append("      if (parakeet_gi < parakeet_M && parakeet_gj < parakeet_N) {")
  lines.append(
    f"        parakeet_lsum += {expf}(parakeet_sh_s[parakeet_r * {s_stride} + parakeet_jc] - parakeet_mcur);"
  )
  lines.append("      }")
  lines.append("    }")
  lines.append(f"    parakeet_sh_red[parakeet_r * {lanes_per_row} + parakeet_lt] = parakeet_lsum;")
  lines.append(f"    {warp_barrier}")
  lines.append("    if (parakeet_lt == 0 && parakeet_gi < parakeet_M) {")
  if lanes_per_row == 2:
    lines.append(
      "      parakeet_sh_l[parakeet_r] += (parakeet_sh_red[parakeet_r * 2] + parakeet_sh_red[parakeet_r * 2 + 1]);"
    )
  else:
    lines.append(
      "      parakeet_sh_l[parakeet_r] += (parakeet_sh_red[parakeet_r * 4] + parakeet_sh_red[parakeet_r * 4 + 1] + parakeet_sh_red[parakeet_r * 4 + 2] + parakeet_sh_red[parakeet_r * 4 + 3]);"
    )
  lines.append("    }")
  lines.append(f"    {barrier}")
  lines.append("  }")

  lines.append("  if (parakeet_lt == 0 && parakeet_gi < parakeet_M) {")
  lines.append(f"    const float parakeet_lse = parakeet_sh_m[parakeet_r] + {logf}(parakeet_sh_l[parakeet_r]);")
  if "m" in plan.out_bufs:
    lines.append(f"    {em.data(plan.out_bufs['m'])}[parakeet_row_flat] = parakeet_sh_m[parakeet_r];")
  if "l" in plan.out_bufs:
    lines.append(f"    {em.data(plan.out_bufs['l'])}[parakeet_row_flat] = parakeet_sh_l[parakeet_r];")
  if "out" in plan.out_bufs and has_target:
    lines.append(
      f"    {em.data(plan.out_bufs['out'])}[parakeet_row_flat] = parakeet_sh_pick[parakeet_r] - parakeet_lse;"
    )
  if "lse_sub_picked" in plan.out_bufs and has_target:
    lines.append(
      f"    {em.data(plan.out_bufs['lse_sub_picked'])}[parakeet_row_flat] = parakeet_lse - parakeet_sh_pick[parakeet_r];"
    )
  if "picked_sub_m" in plan.out_bufs and has_target:
    lines.append(
      f"    {em.data(plan.out_bufs['picked_sub_m'])}[parakeet_row_flat] = parakeet_sh_pick[parakeet_r] - parakeet_sh_m[parakeet_r];"
    )
  if "lse" in plan.out_bufs:
    lines.append(f"    {em.data(plan.out_bufs['lse'])}[parakeet_row_flat] = parakeet_lse;")
  lines.append("  }")
  lines.append("}")

  lse_fb_static_smem = (
    bm * k_stride + (bk * b_kt_stride if is_cuda else bn * k_stride) + bm * s_stride + bm * (2 + lanes_per_row)
  ) * 4 + (bm * 12 if has_target else 0)
  written = {b.uid for b in plan.out_bufs.values()}
  grid_shape = [*plan.batch_shape, plan.m_dim, ir.Const(1, ops.I)]
  shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in grid_shape]
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={
      "tiled": {
        "bm": bm,
        "bn": 1,
        "bk": bk,
        "tm": 1,
        "tn": 1,
        "threads": MM_THREADS,
        "static_smem_bytes": lse_fb_static_smem,
        "regs_per_thread": 96,
        "elem_bytes": 4,
        "matrix_unit": "wmma" if is_cuda else "simdgroup_matrix",
        "shape": shape_meta,
      }
    },
  )


def _generate_flash_monoid_bwd_matrix_unit(
  loop: ParLoop,
  plan: MonoidalTilePlan,
  free: list[Var],
  target: str,
  em: CFamilyEmitter,
  prelude: str,
  max_buffers: int | None,
  profile: TargetProfile | None = None,
) -> KernelPlan:
  """Generate CUDA TF32 ``mma.sync`` FlashAttention backward kernel (bn=64, bm=32, 4 warps).

  Computes all five tile GEMMs (``S = K Q^T``, ``dP = V dO^T``, ``dV += P dO``,
  ``dK += dS Q``, ``dQ += dS^T K``) on Tensor Cores. Each of the 4 warps owns
  a 16x32 stripe of ``P`` and ``dS`` in 16 registers (avoiding spills) and feeds
  ``dV`` and ``dK`` directly via warp shuffles (zero ``sh_p`` SMEM), aliasing
  ``sh_ds`` onto dead ``sh_do`` for ``dQ += dS^T K`` (52.2 KiB dynamic SMEM ->
  3 blocks/SM on A100 while still cutting Q/dO loads and dQ atomics by 2x).
  """
  bm, bn, threads = 32, 64, 128
  kd_stride = 68  # 16-byte aligned for float4 coalesced loads
  s_stride = 33  # bank-conflict-free stride for transposed dS^T loads
  k_elems = bn * kd_stride
  v_elems = bn * kd_stride
  q_elems = bm * kd_stride
  do_elems = max(bm * kd_stride, bn * s_stride)
  dynamic_smem_bytes = (k_elems + v_elems + q_elems + do_elems) * 4
  zero_lit = "0.0f"

  has_irregular = _has_irregular_monoidal_work(plan)
  sched = choose_tile_scheduler(
    profile,
    has_irregular_work=has_irregular,
    allow_persistent=has_irregular and not _has_monoidal_checks(plan),
    allow_split_k=False,
  )
  use_dyn_persistent = has_irregular and sched.kind == "dynamic_atomic_persistent"
  extra_pre = emit_c_clc_persistent_scaffold(sched.clc_stages) if sched.clc_scaffold else ""

  scalars, bufs = _prepare_kernel_args(free, target, em, max_buffers)

  lines, idx_t, sh_qual, barrier, _ = _emit_header(
    em,
    target,
    prelude,
    scalars,
    bufs,
    need_atomic_f32=True,
    emit_blk=not use_dyn_persistent,
    extra_prelude=extra_pre,
    has_work_counter=use_dyn_persistent,
  )
  lines.append(f"  const {idx_t} parakeet_M = ({idx_t})({em.expr(plan.m_dim)});")
  lines.append(f"  const {idx_t} parakeet_N = ({idx_t})({em.expr(plan.n_dim)});")
  lines.append(f"  const {idx_t} parakeet_K = ({idx_t})({em.expr(plan.k_dim)});")
  assert plan.d_dim is not None
  lines.append(f"  const {idx_t} parakeet_D = ({idx_t})({em.expr(plan.d_dim)});")
  lines.append("  const int parakeet_sgid = (int)(parakeet_tid >> 5);")
  lines.append("  const int parakeet_lane = (int)(parakeet_tid & 31);")
  lines.append("  const int parakeet_wm = parakeet_sgid;")
  lines.append("  const int parakeet_dq_wm = parakeet_sgid >> 1;")
  lines.append("  const int parakeet_dq_wn = parakeet_sgid & 1;")
  lines.append("  const int parakeet_grp = parakeet_lane >> 2;")
  lines.append("  const int parakeet_t4 = parakeet_lane & 3;")
  lines.append("  const int parakeet_src_lo = (parakeet_grp << 2) | (parakeet_t4 >> 1);")
  lines.append("  const int parakeet_src_hi = (parakeet_grp << 2) | 2 | (parakeet_t4 >> 1);")
  lines.append("  const int parakeet_podd = parakeet_t4 & 1;")
  if plan.score_scale is not None:
    lines.append(f"  const float parakeet_scale = (float)({em.expr(plan.score_scale)});")
  if plan.mask_fill is not None:
    lines.append(f"  const float parakeet_mfill = (float)({em.expr(plan.mask_fill)});")

  dq_buf = plan.out_bufs.get("dq")
  dk_buf = plan.out_bufs.get("dk")
  dv_buf = plan.out_bufs.get("dv")
  lse_buf = plan.aux_exprs.get("lse_buf")
  lse_off = plan.aux_exprs.get("lse_offset")
  m_buf = plan.aux_exprs.get("m_buf")
  m_off = plan.aux_exprs.get("m_offset")
  l_buf = plan.aux_exprs.get("l_buf")
  l_off = plan.aux_exprs.get("l_offset")
  d_buf = plan.aux_exprs["d_buf"]
  d_off = plan.aux_exprs["d_offset"]
  assert isinstance(d_buf, Var) and (isinstance(lse_buf, Var) or (isinstance(m_buf, Var) and isinstance(l_buf, Var)))
  act_q = int(plan.aux_exprs["active_q"].value) if isinstance(plan.aux_exprs.get("active_q"), ir.Const) else 1
  act_k = int(plan.aux_exprs["active_k"].value) if isinstance(plan.aux_exprs.get("active_k"), ir.Const) else 1
  act_v = int(plan.aux_exprs["active_v"].value) if isinstance(plan.aux_exprs.get("active_v"), ir.Const) else 1

  lines.append("  PARAKEET_EXTERN_SMEM(parakeet_dyn_smem);")
  lines.append("  float* parakeet_sh_k = parakeet_dyn_smem;")
  lines.append(f"  float* parakeet_sh_v = parakeet_dyn_smem + {k_elems};")
  lines.append(f"  float* parakeet_sh_q = parakeet_dyn_smem + {k_elems + v_elems};")
  lines.append(f"  float* parakeet_sh_do = parakeet_dyn_smem + {k_elems + v_elems + q_elems};")
  lines.append("  float* parakeet_sh_ds = parakeet_sh_do;")
  use_lse = isinstance(lse_buf, Var) and lse_off is not None
  lines.append(f"  {sh_qual} float parakeet_sh_lse2[{bm}];")
  if use_lse:
    lines.append(f"  {sh_qual} float parakeet_sh_lse[{bm}];")
  else:
    lines.append(f"  {sh_qual} float parakeet_sh_m[{bm}];")
  lines.append(f"  {sh_qual} float parakeet_sh_d[{bm}];")
  has_mask_buf = plan.mask_buf is not None and plan.mask_index is not None and plan.mask_fill is not None
  has_mask_cond = plan.mask_cond is not None and plan.mask_fill is not None
  if has_mask_buf:
    lines.append(f"  {sh_qual} unsigned char parakeet_sh_mask[{bn * bm}];")

  if use_dyn_persistent:
    emit_c_dynamic_atomic_loop_begin(
      _monoidal_num_tiles_expr(em, plan, "parakeet_N", bn, idx_t),
      "parakeet_work_ctr_arg",
      idx_t,
      lines,
      barrier=barrier,
    )

  _emit_batch_unravel(em, plan, "parakeet_N", bn, idx_t, lines)
  lines.append(f"  const {idx_t} parakeet_j0 = parakeet_blk_r * {bn};")
  dq_idx, _ = _emit_flash_bwd_out_layout(em, plan, "dq", "parakeet_M", "parakeet_K", idx_t, lines)
  dk_idx, dk_store_op = _emit_flash_bwd_out_layout(em, plan, "dk", "parakeet_N", "parakeet_K", idx_t, lines)
  dv_idx, dv_store_op = _emit_flash_bwd_out_layout(em, plan, "dv", "parakeet_N", "parakeet_D", idx_t, lines)

  lines.append("  const bool parakeet_kv_hoisted = (parakeet_K <= 64 && parakeet_D <= 64);")
  lines.append("  float parakeet_dk_frag[4][8] = {{0.0f}, {0.0f}, {0.0f}, {0.0f}};")
  lines.append("  float parakeet_dv_frag[4][8] = {{0.0f}, {0.0f}, {0.0f}, {0.0f}};")
  lines.append("  if (parakeet_kv_hoisted) {")
  _emit_mm_stage_load_2d(
    em,
    plan.stages["k"],
    "parakeet_sh_k",
    bn,
    64,
    kd_stride,
    "parakeet_j0",
    "0",
    "parakeet_N",
    "parakeet_K",
    idx_t,
    lines,
    "    ",
    zero_lit,
    is_cuda=True,
    to_tf32=True,
  )
  _emit_mm_stage_load_2d(
    em,
    plan.stages["v"],
    "parakeet_sh_v",
    bn,
    64,
    kd_stride,
    "parakeet_j0",
    "0",
    "parakeet_N",
    "parakeet_D",
    idx_t,
    lines,
    "    ",
    zero_lit,
    is_cuda=True,
    to_tf32=True,
  )
  lines.append("  } else {")
  if act_k and dk_buf is not None and dk_store_op == "=":
    lines.append(
      f"    for ({idx_t} parakeet_zi = parakeet_tid; parakeet_zi < {bn} * parakeet_K; parakeet_zi += {threads}) {{"
    )
    lines.append(f"      const {idx_t} parakeet_zr = parakeet_j0 + parakeet_zi / parakeet_K;")
    lines.append(f"      const {idx_t} parakeet_zc = parakeet_zi % parakeet_K;")
    lines.append(
      f"      if (parakeet_zr < parakeet_N) {em.data(dk_buf)}[{dk_idx('parakeet_zr', 'parakeet_zc')}] = {zero_lit};"
    )
    lines.append("    }")
  if act_v and dv_buf is not None and dv_store_op == "=":
    lines.append(
      f"    for ({idx_t} parakeet_zi = parakeet_tid; parakeet_zi < {bn} * parakeet_D; parakeet_zi += {threads}) {{"
    )
    lines.append(f"      const {idx_t} parakeet_zr = parakeet_j0 + parakeet_zi / parakeet_D;")
    lines.append(f"      const {idx_t} parakeet_zc = parakeet_zi % parakeet_D;")
    lines.append(
      f"      if (parakeet_zr < parakeet_N) {em.data(dv_buf)}[{dv_idx('parakeet_zr', 'parakeet_zc')}] = {zero_lit};"
    )
    lines.append("    }")
  lines.append("  }")
  lines.append(f"  {barrier}")

  is_neg_inf_fill = isinstance(plan.mask_fill, ir.Const) and float(plan.mask_fill.value) == float("-inf")
  skip_eps = "105.0f"
  frag_coords = (
    (0, 0, 0),
    (1, 0, 1),
    (2, 8, 0),
    (3, 8, 1),
    (4, 0, 8),
    (5, 0, 9),
    (6, 8, 8),
    (7, 8, 9),
  )
  tile_false_g, tile_true_g, origin_vars = _derive_mm_law5_guards(plan, bm, bn)

  def _emit_dot_64(
    sh_a: str, sh_b: str, acc: str, lim_expr: str, ind: str, *, pre_tf32_a: bool = True, pre_tf32_b: bool = True
  ) -> None:
    lines.append(f"{ind}for (long long parakeet_tk = 0; parakeet_tk < {lim_expr}; parakeet_tk += 8) {{")
    lines.append(f"{ind}  const int parakeet_ar = parakeet_wm * 16 + parakeet_grp;")
    if pre_tf32_a:
      lines.append(
        f"{ind}  const unsigned int parakeet_a0 = ((const unsigned int*){sh_a})[parakeet_ar * {kd_stride} + parakeet_tk + parakeet_t4];"
      )
      lines.append(
        f"{ind}  const unsigned int parakeet_a1 = ((const unsigned int*){sh_a})[(parakeet_ar + 8) * {kd_stride} + parakeet_tk + parakeet_t4];"
      )
      lines.append(
        f"{ind}  const unsigned int parakeet_a2 = ((const unsigned int*){sh_a})[parakeet_ar * {kd_stride} + parakeet_tk + parakeet_t4 + 4];"
      )
      lines.append(
        f"{ind}  const unsigned int parakeet_a3 = ((const unsigned int*){sh_a})[(parakeet_ar + 8) * {kd_stride} + parakeet_tk + parakeet_t4 + 4];"
      )
    else:
      lines.append(
        f"{ind}  const unsigned int parakeet_a0 = parakeet_f32_to_tf32({sh_a}[parakeet_ar * {kd_stride} + parakeet_tk + parakeet_t4]);"
      )
      lines.append(
        f"{ind}  const unsigned int parakeet_a1 = parakeet_f32_to_tf32({sh_a}[(parakeet_ar + 8) * {kd_stride} + parakeet_tk + parakeet_t4]);"
      )
      lines.append(
        f"{ind}  const unsigned int parakeet_a2 = parakeet_f32_to_tf32({sh_a}[parakeet_ar * {kd_stride} + parakeet_tk + parakeet_t4 + 4]);"
      )
      lines.append(
        f"{ind}  const unsigned int parakeet_a3 = parakeet_f32_to_tf32({sh_a}[(parakeet_ar + 8) * {kd_stride} + parakeet_tk + parakeet_t4 + 4]);"
      )
    lines.append(f"{ind}  #pragma unroll")
    lines.append(f"{ind}  for (int parakeet_rn = 0; parakeet_rn < 2; ++parakeet_rn) {{")
    lines.append(f"{ind}    const int parakeet_bc = parakeet_rn * 16 + parakeet_grp;")
    if pre_tf32_b:
      lines.append(
        f"{ind}    const unsigned int parakeet_b00 = ((const unsigned int*){sh_b})[parakeet_bc * {kd_stride} + parakeet_tk + parakeet_t4];"
      )
      lines.append(
        f"{ind}    const unsigned int parakeet_b01 = ((const unsigned int*){sh_b})[parakeet_bc * {kd_stride} + parakeet_tk + parakeet_t4 + 4];"
      )
      lines.append(
        f"{ind}    const unsigned int parakeet_b10 = ((const unsigned int*){sh_b})[(parakeet_bc + 8) * {kd_stride} + parakeet_tk + parakeet_t4];"
      )
      lines.append(
        f"{ind}    const unsigned int parakeet_b11 = ((const unsigned int*){sh_b})[(parakeet_bc + 8) * {kd_stride} + parakeet_tk + parakeet_t4 + 4];"
      )
    else:
      lines.append(
        f"{ind}    const unsigned int parakeet_b00 = parakeet_f32_to_tf32({sh_b}[parakeet_bc * {kd_stride} + parakeet_tk + parakeet_t4]);"
      )
      lines.append(
        f"{ind}    const unsigned int parakeet_b01 = parakeet_f32_to_tf32({sh_b}[parakeet_bc * {kd_stride} + parakeet_tk + parakeet_t4 + 4]);"
      )
      lines.append(
        f"{ind}    const unsigned int parakeet_b10 = parakeet_f32_to_tf32({sh_b}[(parakeet_bc + 8) * {kd_stride} + parakeet_tk + parakeet_t4]);"
      )
      lines.append(
        f"{ind}    const unsigned int parakeet_b11 = parakeet_f32_to_tf32({sh_b}[(parakeet_bc + 8) * {kd_stride} + parakeet_tk + parakeet_t4 + 4]);"
      )
    lines.append(
      f"{ind}    parakeet_mma_m16n8k8_tf32({acc}[parakeet_rn][0], {acc}[parakeet_rn][1], {acc}[parakeet_rn][2], {acc}[parakeet_rn][3], "
      f"parakeet_a0, parakeet_a1, parakeet_a2, parakeet_a3, parakeet_b00, parakeet_b01, "
      f"{acc}[parakeet_rn][0], {acc}[parakeet_rn][1], {acc}[parakeet_rn][2], {acc}[parakeet_rn][3]);"
    )
    lines.append(
      f"{ind}    parakeet_mma_m16n8k8_tf32({acc}[parakeet_rn][4], {acc}[parakeet_rn][5], {acc}[parakeet_rn][6], {acc}[parakeet_rn][7], "
      f"parakeet_a0, parakeet_a1, parakeet_a2, parakeet_a3, parakeet_b10, parakeet_b11, "
      f"{acc}[parakeet_rn][4], {acc}[parakeet_rn][5], {acc}[parakeet_rn][6], {acc}[parakeet_rn][7]);"
    )
    lines.append(f"{ind}  }}")
    lines.append(f"{ind}}}")

  def _emit_reg_mma_64(frag_a: str, sh_b: str, acc: str, ind: str, *, pre_tf32_b: bool = True) -> None:
    lines.append(f"{ind}#pragma unroll")
    lines.append(f"{ind}for (int parakeet_rk = 0; parakeet_rk < 2; ++parakeet_rk) {{")
    for base_reg, k_off in ((0, 0), (4, 8)):
      lines.append(f"{ind}  {{")
      lines.append(f"{ind}    const int parakeet_ti = parakeet_rk * 16 + {k_off};")
      lines.append(
        f"{ind}    const float parakeet_lo0 = parakeet_shfl_bcast({frag_a}[parakeet_rk][{base_reg + 0}], parakeet_src_lo);"
      )
      lines.append(
        f"{ind}    const float parakeet_lo1 = parakeet_shfl_bcast({frag_a}[parakeet_rk][{base_reg + 1}], parakeet_src_lo);"
      )
      lines.append(
        f"{ind}    const float parakeet_lo2 = parakeet_shfl_bcast({frag_a}[parakeet_rk][{base_reg + 2}], parakeet_src_lo);"
      )
      lines.append(
        f"{ind}    const float parakeet_lo3 = parakeet_shfl_bcast({frag_a}[parakeet_rk][{base_reg + 3}], parakeet_src_lo);"
      )
      lines.append(
        f"{ind}    const float parakeet_hi0 = parakeet_shfl_bcast({frag_a}[parakeet_rk][{base_reg + 0}], parakeet_src_hi);"
      )
      lines.append(
        f"{ind}    const float parakeet_hi1 = parakeet_shfl_bcast({frag_a}[parakeet_rk][{base_reg + 1}], parakeet_src_hi);"
      )
      lines.append(
        f"{ind}    const float parakeet_hi2 = parakeet_shfl_bcast({frag_a}[parakeet_rk][{base_reg + 2}], parakeet_src_hi);"
      )
      lines.append(
        f"{ind}    const float parakeet_hi3 = parakeet_shfl_bcast({frag_a}[parakeet_rk][{base_reg + 3}], parakeet_src_hi);"
      )
      lines.append(
        f"{ind}    const unsigned int parakeet_a0 = parakeet_f32_to_tf32(parakeet_podd ? parakeet_lo1 : parakeet_lo0);"
      )
      lines.append(
        f"{ind}    const unsigned int parakeet_a1 = parakeet_f32_to_tf32(parakeet_podd ? parakeet_lo3 : parakeet_lo2);"
      )
      lines.append(
        f"{ind}    const unsigned int parakeet_a2 = parakeet_f32_to_tf32(parakeet_podd ? parakeet_hi1 : parakeet_hi0);"
      )
      lines.append(
        f"{ind}    const unsigned int parakeet_a3 = parakeet_f32_to_tf32(parakeet_podd ? parakeet_hi3 : parakeet_hi2);"
      )
      lines.append(f"{ind}    #pragma unroll")
      lines.append(f"{ind}    for (int parakeet_rn = 0; parakeet_rn < 4; ++parakeet_rn) {{")
      lines.append(f"{ind}      const int parakeet_bc = parakeet_rn * 16 + parakeet_grp;")
      if pre_tf32_b:
        lines.append(
          f"{ind}      const unsigned int parakeet_b00 = ((const unsigned int*){sh_b})[(parakeet_ti + parakeet_t4) * {kd_stride} + parakeet_bc];"
        )
        lines.append(
          f"{ind}      const unsigned int parakeet_b01 = ((const unsigned int*){sh_b})[(parakeet_ti + parakeet_t4 + 4) * {kd_stride} + parakeet_bc];"
        )
        lines.append(
          f"{ind}      const unsigned int parakeet_b10 = ((const unsigned int*){sh_b})[(parakeet_ti + parakeet_t4) * {kd_stride} + parakeet_bc + 8];"
        )
        lines.append(
          f"{ind}      const unsigned int parakeet_b11 = ((const unsigned int*){sh_b})[(parakeet_ti + parakeet_t4 + 4) * {kd_stride} + parakeet_bc + 8];"
        )
      else:
        lines.append(
          f"{ind}      const unsigned int parakeet_b00 = parakeet_f32_to_tf32({sh_b}[(parakeet_ti + parakeet_t4) * {kd_stride} + parakeet_bc]);"
        )
        lines.append(
          f"{ind}      const unsigned int parakeet_b01 = parakeet_f32_to_tf32({sh_b}[(parakeet_ti + parakeet_t4 + 4) * {kd_stride} + parakeet_bc]);"
        )
        lines.append(
          f"{ind}      const unsigned int parakeet_b10 = parakeet_f32_to_tf32({sh_b}[(parakeet_ti + parakeet_t4) * {kd_stride} + parakeet_bc + 8]);"
        )
        lines.append(
          f"{ind}      const unsigned int parakeet_b11 = parakeet_f32_to_tf32({sh_b}[(parakeet_ti + parakeet_t4 + 4) * {kd_stride} + parakeet_bc + 8]);"
        )
      lines.append(
        f"{ind}      parakeet_mma_m16n8k8_tf32({acc}[parakeet_rn][0], {acc}[parakeet_rn][1], {acc}[parakeet_rn][2], {acc}[parakeet_rn][3], "
        f"parakeet_a0, parakeet_a1, parakeet_a2, parakeet_a3, parakeet_b00, parakeet_b01, "
        f"{acc}[parakeet_rn][0], {acc}[parakeet_rn][1], {acc}[parakeet_rn][2], {acc}[parakeet_rn][3]);"
      )
      lines.append(
        f"{ind}      parakeet_mma_m16n8k8_tf32({acc}[parakeet_rn][4], {acc}[parakeet_rn][5], {acc}[parakeet_rn][6], {acc}[parakeet_rn][7], "
        f"parakeet_a0, parakeet_a1, parakeet_a2, parakeet_a3, parakeet_b10, parakeet_b11, "
        f"{acc}[parakeet_rn][4], {acc}[parakeet_rn][5], {acc}[parakeet_rn][6], {acc}[parakeet_rn][7]);"
      )
      lines.append(f"{ind}    }}")
      lines.append(f"{ind}  }}")
    lines.append(f"{ind}}}")

  def _emit_store_ds_to_smem(ind: str) -> None:
    lines.append(f"{ind}#pragma unroll")
    lines.append(f"{ind}for (int parakeet_rn = 0; parakeet_rn < 2; ++parakeet_rn) {{")
    for reg_i, r_off, c_off in frag_coords:
      lines.append(
        f"{ind}  ((unsigned int*)parakeet_sh_ds)[(parakeet_wm * 16 + parakeet_grp + {r_off}) * {s_stride} + parakeet_rn * 16 + parakeet_t4 * 2 + {c_off}] = parakeet_f32_to_tf32(parakeet_dp_frag[parakeet_rn][{reg_i}]);"
      )
    lines.append(f"{ind}}}")

  def _emit_dq_mma_64(acc: str, ind: str, *, pre_tf32_k: bool = True) -> None:
    lines.append(f"{ind}#pragma unroll")
    lines.append(f"{ind}for (int parakeet_tj = 0; parakeet_tj < 64; parakeet_tj += 8) {{")
    lines.append(f"{ind}  const int parakeet_ai = parakeet_dq_wm * 16 + parakeet_grp;")
    lines.append(
      f"{ind}  const unsigned int parakeet_a0 = ((const unsigned int*)parakeet_sh_ds)[(parakeet_tj + parakeet_t4) * {s_stride} + parakeet_ai];"
    )
    lines.append(
      f"{ind}  const unsigned int parakeet_a1 = ((const unsigned int*)parakeet_sh_ds)[(parakeet_tj + parakeet_t4) * {s_stride} + parakeet_ai + 8];"
    )
    lines.append(
      f"{ind}  const unsigned int parakeet_a2 = ((const unsigned int*)parakeet_sh_ds)[(parakeet_tj + parakeet_t4 + 4) * {s_stride} + parakeet_ai];"
    )
    lines.append(
      f"{ind}  const unsigned int parakeet_a3 = ((const unsigned int*)parakeet_sh_ds)[(parakeet_tj + parakeet_t4 + 4) * {s_stride} + parakeet_ai + 8];"
    )
    lines.append(f"{ind}  #pragma unroll")
    lines.append(f"{ind}  for (int parakeet_rn = 0; parakeet_rn < 2; ++parakeet_rn) {{")
    lines.append(f"{ind}    const int parakeet_kc = parakeet_dq_wn * 32 + parakeet_rn * 16 + parakeet_grp;")
    if pre_tf32_k:
      lines.append(
        f"{ind}    const unsigned int parakeet_b00 = ((const unsigned int*)parakeet_sh_k)[(parakeet_tj + parakeet_t4) * {kd_stride} + parakeet_kc];"
      )
      lines.append(
        f"{ind}    const unsigned int parakeet_b01 = ((const unsigned int*)parakeet_sh_k)[(parakeet_tj + parakeet_t4 + 4) * {kd_stride} + parakeet_kc];"
      )
      lines.append(
        f"{ind}    const unsigned int parakeet_b10 = ((const unsigned int*)parakeet_sh_k)[(parakeet_tj + parakeet_t4) * {kd_stride} + parakeet_kc + 8];"
      )
      lines.append(
        f"{ind}    const unsigned int parakeet_b11 = ((const unsigned int*)parakeet_sh_k)[(parakeet_tj + parakeet_t4 + 4) * {kd_stride} + parakeet_kc + 8];"
      )
    else:
      lines.append(
        f"{ind}    const unsigned int parakeet_b00 = parakeet_f32_to_tf32(parakeet_sh_k[(parakeet_tj + parakeet_t4) * {kd_stride} + parakeet_kc]);"
      )
      lines.append(
        f"{ind}    const unsigned int parakeet_b01 = parakeet_f32_to_tf32(parakeet_sh_k[(parakeet_tj + parakeet_t4 + 4) * {kd_stride} + parakeet_kc]);"
      )
      lines.append(
        f"{ind}    const unsigned int parakeet_b10 = parakeet_f32_to_tf32(parakeet_sh_k[(parakeet_tj + parakeet_t4) * {kd_stride} + parakeet_kc + 8]);"
      )
      lines.append(
        f"{ind}    const unsigned int parakeet_b11 = parakeet_f32_to_tf32(parakeet_sh_k[(parakeet_tj + parakeet_t4 + 4) * {kd_stride} + parakeet_kc + 8]);"
      )
    lines.append(
      f"{ind}    parakeet_mma_m16n8k8_tf32({acc}[parakeet_rn][0], {acc}[parakeet_rn][1], {acc}[parakeet_rn][2], {acc}[parakeet_rn][3], "
      f"parakeet_a0, parakeet_a1, parakeet_a2, parakeet_a3, parakeet_b00, parakeet_b01, "
      f"{acc}[parakeet_rn][0], {acc}[parakeet_rn][1], {acc}[parakeet_rn][2], {acc}[parakeet_rn][3]);"
    )
    lines.append(
      f"{ind}    parakeet_mma_m16n8k8_tf32({acc}[parakeet_rn][4], {acc}[parakeet_rn][5], {acc}[parakeet_rn][6], {acc}[parakeet_rn][7], "
      f"parakeet_a0, parakeet_a1, parakeet_a2, parakeet_a3, parakeet_b10, parakeet_b11, "
      f"{acc}[parakeet_rn][4], {acc}[parakeet_rn][5], {acc}[parakeet_rn][6], {acc}[parakeet_rn][7]);"
    )
    lines.append(f"{ind}  }}")
    lines.append(f"{ind}}}")

  has_mask_cls = has_mask_buf and "mask_tile_cls_buf" in plan.aux_exprs
  lines.append(f"  for ({idx_t} parakeet_i0 = 0; parakeet_i0 < parakeet_M; parakeet_i0 += {bm}) {{")
  if has_mask_cls:
    _emit_mask_cls_lookup(em, plan, bm, bn, idx_t, lines)
    if is_neg_inf_fill:
      lines.append("    if ((parakeet_mcls & 1u) == 0u) continue;")
  if tile_false_g is not None and origin_vars is not None and is_neg_inf_fill:
    i0_v, j0_v = origin_vars
    lines.append(f"    const {idx_t} {i0_v.name} = parakeet_i0;")
    lines.append(f"    const {idx_t} {j0_v.name} = parakeet_j0;")
    lines.append(f"    if ({em.expr(tile_false_g)}) continue;")
  if has_mask_cls:
    lines.append("    const bool parakeet_tile_all_true = ((parakeet_mcls & 2u) == 0u);")
  elif tile_true_g is not None and origin_vars is not None:
    i0_v, j0_v = origin_vars
    if tile_false_g is None or not is_neg_inf_fill:
      lines.append(f"    const {idx_t} {i0_v.name} = parakeet_i0;")
      lines.append(f"    const {idx_t} {j0_v.name} = parakeet_j0;")
    lines.append(f"    const bool parakeet_tile_all_true = ({em.expr(tile_true_g)});")
  else:
    lines.append("    const bool parakeet_tile_all_true = false;")

  lines.append(f"    if (parakeet_tid < {bm}) {{")
  lines.append(f"      const {idx_t} parakeet_qi = parakeet_i0 + parakeet_tid;")
  lines.append("      if (parakeet_qi < parakeet_M) {")
  lines.append(f"        const {idx_t} parakeet_qflat = parakeet_batch_id * parakeet_M + parakeet_qi;")
  if use_lse:
    assert isinstance(lse_buf, Var) and lse_off is not None
    lines.append(
      f"        const float parakeet_lsev = {em.data(lse_buf)}[({idx_t})({em.expr(lse_off)}) + parakeet_qflat];"
    )
    lines.append("        parakeet_sh_lse[parakeet_tid] = parakeet_lsev;")
    lines.append("        parakeet_sh_lse2[parakeet_tid] = parakeet_lsev * 1.4426950408889634f;")
  else:
    assert isinstance(m_buf, Var) and m_off is not None and isinstance(l_buf, Var) and l_off is not None
    lines.append(f"        const float parakeet_mv = {em.data(m_buf)}[({idx_t})({em.expr(m_off)}) + parakeet_qflat];")
    lines.append(f"        const float parakeet_lv = {em.data(l_buf)}[({idx_t})({em.expr(l_off)}) + parakeet_qflat];")
    lines.append("        parakeet_sh_m[parakeet_tid] = parakeet_mv;")
    lines.append(
      "        parakeet_sh_lse2[parakeet_tid] = (parakeet_lv > 0.0f) ? ((parakeet_mv + logf(parakeet_lv)) * 1.4426950408889634f) : 1.0e30f;"
    )
  lines.append(f"        parakeet_sh_d[parakeet_tid] = {em.data(d_buf)}[({idx_t})({em.expr(d_off)}) + parakeet_qflat];")
  lines.append("      } else {")
  if use_lse:
    lines.append(
      "        parakeet_sh_lse[parakeet_tid] = 0.0f; parakeet_sh_lse2[parakeet_tid] = 0.0f; parakeet_sh_d[parakeet_tid] = 0.0f;"
    )
  else:
    lines.append(
      "        parakeet_sh_m[parakeet_tid] = 0.0f; parakeet_sh_lse2[parakeet_tid] = 0.0f; parakeet_sh_d[parakeet_tid] = 0.0f;"
    )
  lines.append("      }")
  lines.append("    }")

  row_bound_arr = "parakeet_sh_lse" if use_lse else "parakeet_sh_m"
  if has_mask_buf:
    assert plan.mask_index_vars is not None and plan.mask_buf is not None and plan.mask_index is not None
    mi_v, mj_v = plan.mask_index_vars
    if has_mask_cls:
      lines.append("    if ((parakeet_mcls & 1u) == 0u) {")
      if not is_neg_inf_fill:
        lines.append(
          f"      const int parakeet_qi_ok = (parakeet_tid >= {bm} || parakeet_i0 + parakeet_tid >= parakeet_M) ? 1 : ({row_bound_arr}[parakeet_tid] > parakeet_mfill + {skip_eps});"
        )
        lines.append(f"      if (parakeet_syncthreads_and(parakeet_qi_ok)) {{ {barrier} continue; }}")
      lines.append(
        f"      for ({idx_t} parakeet_ml = parakeet_tid; parakeet_ml < {bn * bm}; parakeet_ml += {threads}) parakeet_sh_mask[parakeet_ml] = 0;"
      )
      lines.append(f"      {barrier}")
      lines.append("    } else if (parakeet_tile_all_true) {")
      lines.append(f"      {barrier}")
      lines.append("    } else {")
    lines.append("    int parakeet_local_any = 0;")
    lines.append(f"    for ({idx_t} parakeet_ml = parakeet_tid; parakeet_ml < {bn * bm}; parakeet_ml += {threads}) {{")
    lines.append("      const long long parakeet_mi = parakeet_ml >> 6;")
    lines.append("      const long long parakeet_mj = parakeet_ml & 63;")
    lines.append(f"      const {idx_t} {mi_v.name} = parakeet_i0 + parakeet_mi;")
    lines.append(f"      const {idx_t} {mj_v.name} = parakeet_j0 + parakeet_mj;")
    lines.append("      unsigned char parakeet_mv = 0;")
    lines.append(f"      if ({mi_v.name} < parakeet_M && {mj_v.name} < parakeet_N) {{")
    lines.append(f"        parakeet_mv = {em.data(plan.mask_buf)}[{em.expr(plan.mask_index)}] ? 1 : 0;")
    lines.append("        if (parakeet_mv) parakeet_local_any = 1;")
    lines.append("      }")
    lines.append("      parakeet_sh_mask[parakeet_mj * 32 + parakeet_mi] = parakeet_mv;")
    lines.append("    }")
    lines.append("    const int parakeet_has_any = parakeet_syncthreads_or(parakeet_local_any);")
    lines.append("    if (parakeet_has_any == 0) {")
    if is_neg_inf_fill:
      lines.append(f"      {barrier}")
      lines.append("      continue;")
    else:
      lines.append(
        f"      const int parakeet_qi_ok = (parakeet_tid >= {bm} || parakeet_i0 + parakeet_tid >= parakeet_M) ? 1 : ({row_bound_arr}[parakeet_tid] > parakeet_mfill + {skip_eps});"
      )
      lines.append(f"      if (parakeet_syncthreads_and(parakeet_qi_ok)) {{ {barrier} continue; }}")
    lines.append("    }")
    if has_mask_cls:
      lines.append("    }")
  else:
    lines.append(f"    {barrier}")
    if tile_false_g is not None and origin_vars is not None and not is_neg_inf_fill:
      i0_v, j0_v = origin_vars
      if tile_true_g is None:
        lines.append(f"    const {idx_t} {i0_v.name} = parakeet_i0;")
        lines.append(f"    const {idx_t} {j0_v.name} = parakeet_j0;")
      lines.append(f"    if ({em.expr(tile_false_g)}) {{")
      lines.append("      int parakeet_can_skip = 1;")
      lines.append(f"      for ({idx_t} parakeet_qi = 0; parakeet_qi < {bm}; ++parakeet_qi) {{")
      lines.append(
        f"        if (parakeet_i0 + parakeet_qi < parakeet_M && !({row_bound_arr}[parakeet_qi] > parakeet_mfill + {skip_eps})) {{ parakeet_can_skip = 0; break; }}"
      )
      lines.append("      }")
      lines.append(f"      if (parakeet_can_skip) {{ {barrier} continue; }}")
      lines.append("    }")

  # 1. Recompute S[j, i] = K[j] . Q[i] and dP[j, i] = V[j] . dO[i] on TF32 Tensor Cores
  lines.append("    float parakeet_s_frag[2][8] = {{0.0f}, {0.0f}};")
  lines.append("    float parakeet_dp_frag[2][8] = {{0.0f}, {0.0f}};")
  lines.append("    if (parakeet_kv_hoisted) {")
  _emit_mm_stage_load_2d(
    em,
    plan.stages["q"],
    "parakeet_sh_q",
    bm,
    64,
    kd_stride,
    "parakeet_i0",
    "0",
    "parakeet_M",
    "parakeet_K",
    idx_t,
    lines,
    "      ",
    zero_lit,
    is_cuda=True,
    cp_async=True,
  )
  lines.append("      parakeet_cp_async_commit();")
  _emit_mm_stage_load_2d(
    em,
    plan.stages["do"],
    "parakeet_sh_do",
    bm,
    64,
    kd_stride,
    "parakeet_i0",
    "0",
    "parakeet_M",
    "parakeet_D",
    idx_t,
    lines,
    "      ",
    zero_lit,
    is_cuda=True,
    cp_async=True,
  )
  lines.append("      parakeet_cp_async_commit();")
  lines.append("      parakeet_cp_async_wait_1();")
  lines.append(f"      {barrier}")
  _emit_dot_64(
    "parakeet_sh_k", "parakeet_sh_q", "parakeet_s_frag", "parakeet_K", "      ", pre_tf32_a=True, pre_tf32_b=False
  )
  lines.append("      parakeet_cp_async_wait();")
  lines.append(f"      {barrier}")
  _emit_dot_64(
    "parakeet_sh_v", "parakeet_sh_do", "parakeet_dp_frag", "parakeet_D", "      ", pre_tf32_a=True, pre_tf32_b=False
  )
  lines.append("    } else {")
  lines.append("      for (long long parakeet_k0 = 0; parakeet_k0 < parakeet_K; parakeet_k0 += 64) {")
  _emit_mm_stage_load_2d(
    em,
    plan.stages["q"],
    "parakeet_sh_q",
    bm,
    64,
    kd_stride,
    "parakeet_i0",
    "parakeet_k0",
    "parakeet_M",
    "parakeet_K",
    idx_t,
    lines,
    "        ",
    zero_lit,
    is_cuda=True,
    to_tf32=True,
  )
  _emit_mm_stage_load_2d(
    em,
    plan.stages["k"],
    "parakeet_sh_k",
    bn,
    64,
    kd_stride,
    "parakeet_j0",
    "parakeet_k0",
    "parakeet_N",
    "parakeet_K",
    idx_t,
    lines,
    "        ",
    zero_lit,
    is_cuda=True,
    to_tf32=True,
  )
  lines.append(f"        {barrier}")
  lines.append("        const long long parakeet_klen = parakeet_K - parakeet_k0 < 64 ? parakeet_K - parakeet_k0 : 64;")
  _emit_dot_64("parakeet_sh_k", "parakeet_sh_q", "parakeet_s_frag", "parakeet_klen", "        ")
  lines.append(f"        {barrier}")
  lines.append("      }")
  lines.append("      for (long long parakeet_d0 = 0; parakeet_d0 < parakeet_D; parakeet_d0 += 64) {")
  _emit_mm_stage_load_2d(
    em,
    plan.stages["do"],
    "parakeet_sh_do",
    bm,
    64,
    kd_stride,
    "parakeet_i0",
    "parakeet_d0",
    "parakeet_M",
    "parakeet_D",
    idx_t,
    lines,
    "        ",
    zero_lit,
    is_cuda=True,
    to_tf32=True,
  )
  _emit_mm_stage_load_2d(
    em,
    plan.stages["v"],
    "parakeet_sh_v",
    bn,
    64,
    kd_stride,
    "parakeet_j0",
    "parakeet_d0",
    "parakeet_N",
    "parakeet_D",
    idx_t,
    lines,
    "        ",
    zero_lit,
    is_cuda=True,
    to_tf32=True,
  )
  lines.append(f"        {barrier}")
  lines.append("        const long long parakeet_dlen = parakeet_D - parakeet_d0 < 64 ? parakeet_D - parakeet_d0 : 64;")
  _emit_dot_64("parakeet_sh_v", "parakeet_sh_do", "parakeet_dp_frag", "parakeet_dlen", "        ")
  lines.append(f"        {barrier}")
  lines.append("      }")
  lines.append("    }")

  # 2. Convert S -> P and dP -> dS in-place in registers (zero SMEM roundtrip for P, zero barrier!)
  lines.append("    #pragma unroll")
  lines.append("    for (int parakeet_rn = 0; parakeet_rn < 2; ++parakeet_rn) {")
  for reg_i, r_off, c_off in frag_coords:
    lines.append("      {")
    lines.append(f"        const int parakeet_lj = parakeet_wm * 16 + parakeet_grp + {r_off};")
    lines.append(f"        const int parakeet_li = parakeet_rn * 16 + parakeet_t4 * 2 + {c_off};")
    lines.append(f"        const {idx_t} parakeet_gj = parakeet_j0 + parakeet_lj;")
    lines.append(f"        const {idx_t} parakeet_gi = parakeet_i0 + parakeet_li;")
    lines.append("        float parakeet_pv = 0.0f;")
    lines.append("        float parakeet_dsv = 0.0f;")
    lines.append("        if (parakeet_gi < parakeet_M && parakeet_gj < parakeet_N) {")
    lines.append(f"          float parakeet_sv = parakeet_s_frag[parakeet_rn][{reg_i}];")
    if plan.score_scale is not None:
      lines.append("          parakeet_sv *= parakeet_scale;")
    lines.append("          bool parakeet_keep = true;")
    if has_mask_buf:
      lines.append("          if (!parakeet_tile_all_true) {")
      lines.append("            parakeet_keep = (parakeet_sh_mask[parakeet_lj * 32 + parakeet_li] != 0);")
      lines.append("            if (!parakeet_keep) parakeet_sv = parakeet_mfill;")
      lines.append("          }")
    elif has_mask_cond:
      assert plan.mask_index_vars is not None and plan.mask_cond is not None
      mi_v, mj_v = plan.mask_index_vars
      lines.append("          if (!parakeet_tile_all_true) {")
      lines.append(f"            const {idx_t} {mi_v.name} = parakeet_gi;")
      lines.append(f"            const {idx_t} {mj_v.name} = parakeet_gj;")
      lines.append(f"            parakeet_keep = ({em.expr(plan.mask_cond)});")
      lines.append("            if (!parakeet_keep) parakeet_sv = parakeet_mfill;")
      lines.append("          }")
    p_expr_s = "parakeet_exp2_approx_f32(fmaf(parakeet_sv, 1.4426950408889634f, -parakeet_sh_lse2[parakeet_li]))"
    if is_neg_inf_fill:
      lines.append(f"          parakeet_pv = parakeet_keep ? {p_expr_s} : 0.0f;")
    else:
      lines.append(f"          parakeet_pv = {p_expr_s};")
    lines.append("          if (parakeet_keep) {")
    lines.append(
      f"            parakeet_dsv = parakeet_pv * (parakeet_dp_frag[parakeet_rn][{reg_i}] - parakeet_sh_d[parakeet_li]);"
    )
    if plan.score_scale is not None:
      lines.append("            parakeet_dsv *= parakeet_scale;")
    lines.append("          }")
    lines.append("        }")
    lines.append(f"        parakeet_s_frag[parakeet_rn][{reg_i}] = parakeet_pv;")
    lines.append(f"        parakeet_dp_frag[parakeet_rn][{reg_i}] = parakeet_dsv;")
    lines.append("      }")
  lines.append("    }")

  # 3. Accumulate dV, dK (register-direct via warp shuffles!) and dQ (via aliased sh_ds) on TF32 Tensor Cores
  lines.append("    if (parakeet_kv_hoisted) {")
  if act_v:
    _emit_reg_mma_64("parakeet_s_frag", "parakeet_sh_do", "parakeet_dv_frag", "      ", pre_tf32_b=False)
  if act_k:
    _emit_reg_mma_64("parakeet_dp_frag", "parakeet_sh_q", "parakeet_dk_frag", "      ", pre_tf32_b=False)
  if act_q:
    lines.append(f"      {barrier}")
    _emit_store_ds_to_smem("      ")
    lines.append(f"      {barrier}")
    lines.append("      float parakeet_dq_frag[2][8] = {{0.0f}, {0.0f}};")
    _emit_dq_mma_64("parakeet_dq_frag", "      ", pre_tf32_k=True)
    lines.append("      #pragma unroll")
    lines.append("      for (int parakeet_rn = 0; parakeet_rn < 2; ++parakeet_rn) {")
    for reg_i, r_off, c_off in frag_coords:
      lines.append("        {")
      lines.append(f"          const {idx_t} parakeet_qi = parakeet_i0 + parakeet_dq_wm * 16 + parakeet_grp + {r_off};")
      lines.append(
        f"          const {idx_t} parakeet_gk = parakeet_dq_wn * 32 + parakeet_rn * 16 + parakeet_t4 * 2 + {c_off};"
      )
      lines.append("          if (parakeet_qi < parakeet_M && parakeet_gk < parakeet_K) {")
      lines.append(
        f"            atomicAdd(&{em.data(dq_buf)}[{dq_idx('parakeet_qi', 'parakeet_gk')}], parakeet_dq_frag[parakeet_rn][{reg_i}]);"
      )
      lines.append("          }")
      lines.append("        }")
    lines.append("      }")
  lines.append(f"      {barrier}")
  lines.append("    } else {")
  # Tiled MMA fallback for K > 64 or D > 64 (still register-direct for dV & dK!)
  if act_v:
    lines.append("      for (long long parakeet_d0 = 0; parakeet_d0 < parakeet_D; parakeet_d0 += 64) {")
    _emit_mm_stage_load_2d(
      em,
      plan.stages["do"],
      "parakeet_sh_do",
      bm,
      64,
      kd_stride,
      "parakeet_i0",
      "parakeet_d0",
      "parakeet_M",
      "parakeet_D",
      idx_t,
      lines,
      "        ",
      zero_lit,
      is_cuda=True,
      to_tf32=True,
    )
    lines.append(f"        {barrier}")
    lines.append("        float parakeet_dvt[4][8] = {{0.0f}, {0.0f}, {0.0f}, {0.0f}};")
    _emit_reg_mma_64("parakeet_s_frag", "parakeet_sh_do", "parakeet_dvt", "        ")
    lines.append("        #pragma unroll")
    lines.append("        for (int parakeet_rn = 0; parakeet_rn < 4; ++parakeet_rn) {")
    for reg_i, r_off, c_off in frag_coords:
      lines.append("          {")
      lines.append(f"            const {idx_t} parakeet_gj = parakeet_j0 + parakeet_wm * 16 + parakeet_grp + {r_off};")
      lines.append(
        f"            const {idx_t} parakeet_gd = parakeet_d0 + parakeet_rn * 16 + parakeet_t4 * 2 + {c_off};"
      )
      lines.append("            if (parakeet_gj < parakeet_N && parakeet_gd < parakeet_D) {")
      lines.append(
        f"              {em.data(dv_buf)}[{dv_idx('parakeet_gj', 'parakeet_gd')}] += parakeet_dvt[parakeet_rn][{reg_i}];"
      )
      lines.append("            }")
      lines.append("          }")
    lines.append("        }")
    lines.append(f"        {barrier}")
    lines.append("      }")
  if act_q:
    _emit_store_ds_to_smem("      ")
    lines.append(f"      {barrier}")
  if act_k or act_q:
    lines.append("      for (long long parakeet_k0 = 0; parakeet_k0 < parakeet_K; parakeet_k0 += 64) {")
    if act_k:
      _emit_mm_stage_load_2d(
        em,
        plan.stages["q"],
        "parakeet_sh_q",
        bm,
        64,
        kd_stride,
        "parakeet_i0",
        "parakeet_k0",
        "parakeet_M",
        "parakeet_K",
        idx_t,
        lines,
        "        ",
        zero_lit,
        is_cuda=True,
        to_tf32=True,
      )
    if act_q:
      _emit_mm_stage_load_2d(
        em,
        plan.stages["k"],
        "parakeet_sh_k",
        bn,
        64,
        kd_stride,
        "parakeet_j0",
        "parakeet_k0",
        "parakeet_N",
        "parakeet_K",
        idx_t,
        lines,
        "        ",
        zero_lit,
        is_cuda=True,
        to_tf32=True,
      )
    lines.append(f"        {barrier}")
    if act_k:
      lines.append("        float parakeet_dkt[4][8] = {{0.0f}, {0.0f}, {0.0f}, {0.0f}};")
      _emit_reg_mma_64("parakeet_dp_frag", "parakeet_sh_q", "parakeet_dkt", "        ")
      lines.append("        #pragma unroll")
      lines.append("        for (int parakeet_rn = 0; parakeet_rn < 4; ++parakeet_rn) {")
      for reg_i, r_off, c_off in frag_coords:
        lines.append("          {")
        lines.append(
          f"            const {idx_t} parakeet_gj = parakeet_j0 + parakeet_wm * 16 + parakeet_grp + {r_off};"
        )
        lines.append(
          f"            const {idx_t} parakeet_gk = parakeet_k0 + parakeet_rn * 16 + parakeet_t4 * 2 + {c_off};"
        )
        lines.append("            if (parakeet_gj < parakeet_N && parakeet_gk < parakeet_K) {")
        lines.append(
          f"              {em.data(dk_buf)}[{dk_idx('parakeet_gj', 'parakeet_gk')}] += parakeet_dkt[parakeet_rn][{reg_i}];"
        )
        lines.append("            }")
        lines.append("          }")
      lines.append("        }")
    if act_q:
      lines.append("        float parakeet_dqt[2][8] = {{0.0f}, {0.0f}};")
      _emit_dq_mma_64("parakeet_dqt", "        ")
      lines.append("        #pragma unroll")
      lines.append("        for (int parakeet_rn = 0; parakeet_rn < 2; ++parakeet_rn) {")
      for reg_i, r_off, c_off in frag_coords:
        lines.append("          {")
        lines.append(
          f"            const {idx_t} parakeet_qi = parakeet_i0 + parakeet_dq_wm * 16 + parakeet_grp + {r_off};"
        )
        lines.append(
          f"            const {idx_t} parakeet_gk = parakeet_k0 + parakeet_dq_wn * 32 + parakeet_rn * 16 + parakeet_t4 * 2 + {c_off};"
        )
        lines.append("            if (parakeet_qi < parakeet_M && parakeet_gk < parakeet_K) {")
        lines.append(
          f"              atomicAdd(&{em.data(dq_buf)}[{dq_idx('parakeet_qi', 'parakeet_gk')}], parakeet_dqt[parakeet_rn][{reg_i}]);"
        )
        lines.append("            }")
        lines.append("          }")
      lines.append("        }")
    lines.append(f"        {barrier}")
    lines.append("      }")
  lines.append("    }")
  lines.append("  }")  # end i0 loop

  # Store hoisted register-accumulated dK and dV once to HBM (zero atomics!)
  lines.append("  if (parakeet_kv_hoisted) {")
  lines.append("    #pragma unroll")
  lines.append("    for (int parakeet_rn = 0; parakeet_rn < 4; ++parakeet_rn) {")
  for reg_i, r_off, c_off in frag_coords:
    lines.append("      {")
    lines.append(f"        const {idx_t} parakeet_gj = parakeet_j0 + parakeet_wm * 16 + parakeet_grp + {r_off};")
    lines.append(f"        const {idx_t} parakeet_gc = parakeet_rn * 16 + parakeet_t4 * 2 + {c_off};")
    if act_k:
      lines.append("        if (parakeet_gj < parakeet_N && parakeet_gc < parakeet_K) {")
      lines.append(
        f"          {em.data(dk_buf)}[{dk_idx('parakeet_gj', 'parakeet_gc')}] {dk_store_op} parakeet_dk_frag[parakeet_rn][{reg_i}];"
      )
      lines.append("        }")
    if act_v:
      lines.append("        if (parakeet_gj < parakeet_N && parakeet_gc < parakeet_D) {")
      lines.append(
        f"          {em.data(dv_buf)}[{dv_idx('parakeet_gj', 'parakeet_gc')}] {dv_store_op} parakeet_dv_frag[parakeet_rn][{reg_i}];"
      )
      lines.append("        }")
    lines.append("      }")
  lines.append("    }")
  lines.append("  }")
  if use_dyn_persistent:
    emit_c_dynamic_atomic_loop_end(lines, idx_t=idx_t, barrier=barrier)
  lines.append("}")

  bwd_mm_static_smem = bm * 3 * 4 + (bn * bm if has_mask_buf else 0)
  written = {b.uid for b in plan.out_bufs.values()}
  grid_shape = [*plan.batch_shape, plan.n_dim, ir.Const(1, ops.I)]
  shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in grid_shape]
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={
      "tiled": {
        "bm": bn,
        "bn": 1,
        "bk": 64,
        "tm": 1,
        "tn": 1,
        "threads": threads,
        "dynamic_smem_bytes": dynamic_smem_bytes,
        "static_smem_bytes": bwd_mm_static_smem,
        "regs_per_thread": 128,
        "elem_bytes": 4,
        "persistent_mode": 2 if use_dyn_persistent else 0,
        "has_work_counter": use_dyn_persistent,
        "scheduler": "dynamic_atomic_persistent" if use_dyn_persistent else "direct_grid",
        "clc_scaffold": bool(sched.clc_scaffold),
        "matrix_unit": "wmma",
        "shape": shape_meta,
      }
    },
  )


def _generate_cce_bwd_matrix_unit(
  loop: ParLoop,
  plan: MonoidalTilePlan,
  free: list[Var],
  target: str,
  em: CFamilyEmitter,
  prelude: str,
  max_buffers: int | None,
  profile: TargetProfile | None = None,
) -> KernelPlan:
  """Generate CUDA TF32 ``mma.sync`` Cut Cross-Entropy backward kernel (32x32, 4 warps)."""
  bm, bn, bk, threads = 32, 32, 32, 128
  cce_m_chunk = 128
  k_stride = bk + 4  # 16-byte aligned for float4 coalesced loads
  s_stride = bm + 1
  zero_lit = "0.0f"

  scalars, bufs = _prepare_kernel_args(free, target, em, max_buffers)

  cce_k_hint = int(plan.k_dim.value) if isinstance(plan.k_dim, ir.Const) else None
  swizzle_group = choose_l2_swizzle_group(profile, cce_m_chunk, bn, 4, k_hint=cce_k_hint)
  lines, idx_t, sh_qual, barrier, _ = _emit_header(em, target, prelude, scalars, bufs, need_atomic_f32=True)
  lines.append(f"  const {idx_t} parakeet_M = ({idx_t})({em.expr(plan.m_dim)});")
  lines.append(f"  const {idx_t} parakeet_N = ({idx_t})({em.expr(plan.n_dim)});")
  lines.append(f"  const {idx_t} parakeet_K = ({idx_t})({em.expr(plan.k_dim)});")
  lines.append(f"  const {idx_t} parakeet_nb_n = (parakeet_N + {bn - 1}) / {bn};")
  lines.append(f"  const {idx_t} parakeet_nb_m = (parakeet_M + {cce_m_chunk - 1}) / {cce_m_chunk};")
  emit_c_snake_tile_coords("parakeet_blk", "parakeet_nb_m", "parakeet_nb_n", idx_t, swizzle_group, lines)
  lines.append(f"  const {idx_t} parakeet_j0 = parakeet_blk_n * {bn};")
  lines.append(f"  const {idx_t} parakeet_m_start = parakeet_blk_m * {cce_m_chunk};")
  lines.append(
    f"  const {idx_t} parakeet_m_end = parakeet_m_start + {cce_m_chunk} < parakeet_M ? parakeet_m_start + {cce_m_chunk} : parakeet_M;"
  )
  lines.append("  const int parakeet_sgid = (int)(parakeet_tid >> 5);")
  lines.append("  const int parakeet_lane = (int)(parakeet_tid & 31);")
  lines.append("  const int parakeet_wm = parakeet_sgid >> 1;")
  lines.append("  const int parakeet_wn = parakeet_sgid & 1;")
  lines.append("  const int parakeet_grp = parakeet_lane >> 2;")
  lines.append("  const int parakeet_t4 = parakeet_lane & 3;")

  dh_buf = plan.out_bufs.get("dh")
  dw_buf = plan.out_bufs.get("dw")
  lse_buf = plan.aux_exprs.get("lse_buf")
  lse_off = plan.aux_exprs.get("lse_offset")
  m_buf = plan.aux_exprs.get("m_buf")
  m_off = plan.aux_exprs.get("m_offset")
  l_buf = plan.aux_exprs.get("l_buf")
  l_off = plan.aux_exprs.get("l_offset")
  g_buf = plan.aux_exprs["g_buf"]
  g_off = plan.aux_exprs["g_offset"]
  t_buf = plan.aux_exprs["target_buf"]
  t_off = plan.aux_exprs["target_offset"]
  assert (
    isinstance(g_buf, Var)
    and isinstance(t_buf, Var)
    and (isinstance(lse_buf, Var) or (isinstance(m_buf, Var) and isinstance(l_buf, Var)))
  )
  act_h = int(plan.aux_exprs["active_h"].value) if isinstance(plan.aux_exprs.get("active_h"), ir.Const) else 1
  act_w = int(plan.aux_exprs["active_w"].value) if isinstance(plan.aux_exprs.get("active_w"), ir.Const) else 1

  lines.append(f"  alignas(16) {sh_qual} float parakeet_sh_a[{bm * k_stride}];")
  lines.append(f"  alignas(16) {sh_qual} float parakeet_sh_b[{bn * k_stride}];")
  use_lse = isinstance(lse_buf, Var) and lse_off is not None
  lines.append(f"  {sh_qual} float parakeet_sh_dl[{bn * s_stride}];")
  lines.append(f"  {sh_qual} float parakeet_sh_lse2[{bm}];")
  lines.append(f"  {sh_qual} float parakeet_sh_g[{bm}];")
  lines.append(f"  {sh_qual} {idx_t} parakeet_sh_tgt[{bm}];")

  frag_coords = (
    (0, 0, 0),
    (1, 0, 1),
    (2, 8, 0),
    (3, 8, 1),
    (4, 0, 8),
    (5, 0, 9),
    (6, 8, 8),
    (7, 8, 9),
  )

  lines.append(f"  for ({idx_t} parakeet_i0 = parakeet_m_start; parakeet_i0 < parakeet_m_end; parakeet_i0 += {bm}) {{")
  lines.append(f"    if (parakeet_tid < {bm}) {{")
  lines.append(f"      const {idx_t} parakeet_qi = parakeet_i0 + parakeet_tid;")
  lines.append("      if (parakeet_qi < parakeet_m_end) {")
  if use_lse:
    assert isinstance(lse_buf, Var) and lse_off is not None
    lines.append(
      f"        parakeet_sh_lse2[parakeet_tid] = {em.data(lse_buf)}[({idx_t})({em.expr(lse_off)}) + parakeet_qi] * 1.4426950408889634f;"
    )
  else:
    assert isinstance(m_buf, Var) and m_off is not None and isinstance(l_buf, Var) and l_off is not None
    lines.append(f"        const float parakeet_mv = {em.data(m_buf)}[({idx_t})({em.expr(m_off)}) + parakeet_qi];")
    lines.append(f"        const float parakeet_lv = {em.data(l_buf)}[({idx_t})({em.expr(l_off)}) + parakeet_qi];")
    lines.append(
      "        parakeet_sh_lse2[parakeet_tid] = (parakeet_lv > 0.0f) ? ((parakeet_mv + logf(parakeet_lv)) * 1.4426950408889634f) : 1.0e30f;"
    )
  lines.append(f"        parakeet_sh_g[parakeet_tid] = {em.data(g_buf)}[({idx_t})({em.expr(g_off)}) + parakeet_qi];")
  lines.append(f"        {idx_t} parakeet_tv = ({idx_t}){em.data(t_buf)}[({idx_t})({em.expr(t_off)}) + parakeet_qi];")
  lines.append("        if (parakeet_tv < 0) parakeet_tv += parakeet_N;")
  lines.append("        parakeet_sh_tgt[parakeet_tid] = parakeet_tv;")
  lines.append("      } else {")
  lines.append(
    "        parakeet_sh_lse2[parakeet_tid] = 0.0f; parakeet_sh_g[parakeet_tid] = 0.0f; parakeet_sh_tgt[parakeet_tid] = -1;"
  )
  lines.append("      }")
  lines.append("    }")
  lines.append(f"    {barrier}")

  # 1. Recompute S[v, i] = W[:, v] . H[i, :] via TF32 MMA
  lines.append("    float parakeet_s_frag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};")
  lines.append(f"    for ({idx_t} parakeet_k0 = 0; parakeet_k0 < parakeet_K; parakeet_k0 += {bk}) {{")
  _emit_mm_stage_load_2d(
    em,
    plan.stages["h"],
    "parakeet_sh_a",
    bm,
    bk,
    k_stride,
    "parakeet_i0",
    "parakeet_k0",
    "parakeet_m_end",
    "parakeet_K",
    idx_t,
    lines,
    "      ",
    zero_lit,
    is_cuda=True,
  )
  _emit_mm_stage_load_2d(
    em,
    plan.stages["w"],
    "parakeet_sh_b",
    bn,
    bk,
    k_stride,
    "parakeet_j0",
    "parakeet_k0",
    "parakeet_N",
    "parakeet_K",
    idx_t,
    lines,
    "      ",
    zero_lit,
    is_cuda=True,
  )
  lines.append(f"      {barrier}")
  lines.append("      #pragma unroll")
  lines.append(f"      for (int parakeet_tk = 0; parakeet_tk < {bk}; parakeet_tk += 8) {{")
  lines.append("        const int parakeet_ar = parakeet_wm * 16 + parakeet_grp;")
  lines.append("        const int parakeet_bc = parakeet_wn * 16 + parakeet_grp;")
  lines.append(
    f"        const unsigned int parakeet_a0 = parakeet_f32_to_tf32(parakeet_sh_b[parakeet_ar * {k_stride} + parakeet_tk + parakeet_t4]);"
  )
  lines.append(
    f"        const unsigned int parakeet_a1 = parakeet_f32_to_tf32(parakeet_sh_b[(parakeet_ar + 8) * {k_stride} + parakeet_tk + parakeet_t4]);"
  )
  lines.append(
    f"        const unsigned int parakeet_a2 = parakeet_f32_to_tf32(parakeet_sh_b[parakeet_ar * {k_stride} + parakeet_tk + parakeet_t4 + 4]);"
  )
  lines.append(
    f"        const unsigned int parakeet_a3 = parakeet_f32_to_tf32(parakeet_sh_b[(parakeet_ar + 8) * {k_stride} + parakeet_tk + parakeet_t4 + 4]);"
  )
  lines.append(
    f"        const unsigned int parakeet_b00 = parakeet_f32_to_tf32(parakeet_sh_a[parakeet_bc * {k_stride} + parakeet_tk + parakeet_t4]);"
  )
  lines.append(
    f"        const unsigned int parakeet_b01 = parakeet_f32_to_tf32(parakeet_sh_a[parakeet_bc * {k_stride} + parakeet_tk + parakeet_t4 + 4]);"
  )
  lines.append(
    f"        const unsigned int parakeet_b10 = parakeet_f32_to_tf32(parakeet_sh_a[(parakeet_bc + 8) * {k_stride} + parakeet_tk + parakeet_t4]);"
  )
  lines.append(
    f"        const unsigned int parakeet_b11 = parakeet_f32_to_tf32(parakeet_sh_a[(parakeet_bc + 8) * {k_stride} + parakeet_tk + parakeet_t4 + 4]);"
  )
  lines.append(
    "        parakeet_mma_m16n8k8_tf32(parakeet_s_frag[0], parakeet_s_frag[1], parakeet_s_frag[2], parakeet_s_frag[3], "
    "parakeet_a0, parakeet_a1, parakeet_a2, parakeet_a3, parakeet_b00, parakeet_b01, parakeet_s_frag[0], parakeet_s_frag[1], parakeet_s_frag[2], parakeet_s_frag[3]);"
  )
  lines.append(
    "        parakeet_mma_m16n8k8_tf32(parakeet_s_frag[4], parakeet_s_frag[5], parakeet_s_frag[6], parakeet_s_frag[7], "
    "parakeet_a0, parakeet_a1, parakeet_a2, parakeet_a3, parakeet_b10, parakeet_b11, parakeet_s_frag[4], parakeet_s_frag[5], parakeet_s_frag[6], parakeet_s_frag[7]);"
  )
  lines.append("      }")
  lines.append(f"      {barrier}")
  lines.append("    }")

  # 2. Compute dlog[v, i] directly from parakeet_s_frag -> parakeet_sh_dl
  for reg_i, r_off, c_off in frag_coords:
    lines.append("    {")
    lines.append(f"      const int parakeet_lv = parakeet_wm * 16 + parakeet_grp + {r_off};")
    lines.append(f"      const int parakeet_li = parakeet_wn * 16 + parakeet_t4 * 2 + {c_off};")
    lines.append(f"      const {idx_t} parakeet_gv = parakeet_j0 + parakeet_lv;")
    lines.append(f"      const {idx_t} parakeet_gi = parakeet_i0 + parakeet_li;")
    lines.append("      float parakeet_dl = 0.0f;")
    lines.append("      if (parakeet_gi < parakeet_m_end && parakeet_gv < parakeet_N) {")
    lines.append(
      f"        const float parakeet_pv = parakeet_exp2_approx_f32(fmaf(parakeet_s_frag[{reg_i}], 1.4426950408889634f, -parakeet_sh_lse2[parakeet_li]));"
    )
    lines.append(
      "        parakeet_dl = parakeet_sh_g[parakeet_li] * ((parakeet_gv == parakeet_sh_tgt[parakeet_li] ? 1.0f : 0.0f) - parakeet_pv);"
    )
    lines.append("      }")
    lines.append(f"      parakeet_sh_dl[parakeet_lv * {s_stride} + parakeet_li] = parakeet_dl;")
    lines.append("    }")
  lines.append(f"    {barrier}")

  # 3. Accumulate dW[k, v] += dlog[v, i] @ H[i, k] AND dH[i, k] += dlog^T[i, v] @ W[v, k]
  lines.append(f"    for ({idx_t} parakeet_k0 = 0; parakeet_k0 < parakeet_K; parakeet_k0 += {bk}) {{")
  if act_w:
    _emit_mm_stage_load_2d(
      em,
      plan.stages["h"],
      "parakeet_sh_a",
      bm,
      bk,
      k_stride,
      "parakeet_i0",
      "parakeet_k0",
      "parakeet_m_end",
      "parakeet_K",
      idx_t,
      lines,
      "      ",
      zero_lit,
      is_cuda=True,
    )
  if act_h:
    _emit_mm_stage_load_2d(
      em,
      plan.stages["w"],
      "parakeet_sh_b",
      bn,
      bk,
      k_stride,
      "parakeet_j0",
      "parakeet_k0",
      "parakeet_N",
      "parakeet_K",
      idx_t,
      lines,
      "      ",
      zero_lit,
      is_cuda=True,
    )
  lines.append(f"      {barrier}")
  if act_w:
    lines.append("      float parakeet_dw_frag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};")
    lines.append("      #pragma unroll")
    lines.append("      for (int parakeet_ti = 0; parakeet_ti < 32; parakeet_ti += 8) {")
    lines.append("        const int parakeet_ar = parakeet_wm * 16 + parakeet_grp;")
    lines.append("        const int parakeet_kc = parakeet_wn * 16 + parakeet_grp;")
    lines.append(
      f"        const unsigned int parakeet_a0 = parakeet_f32_to_tf32(parakeet_sh_dl[parakeet_ar * {s_stride} + parakeet_ti + parakeet_t4]);"
    )
    lines.append(
      f"        const unsigned int parakeet_a1 = parakeet_f32_to_tf32(parakeet_sh_dl[(parakeet_ar + 8) * {s_stride} + parakeet_ti + parakeet_t4]);"
    )
    lines.append(
      f"        const unsigned int parakeet_a2 = parakeet_f32_to_tf32(parakeet_sh_dl[parakeet_ar * {s_stride} + parakeet_ti + parakeet_t4 + 4]);"
    )
    lines.append(
      f"        const unsigned int parakeet_a3 = parakeet_f32_to_tf32(parakeet_sh_dl[(parakeet_ar + 8) * {s_stride} + parakeet_ti + parakeet_t4 + 4]);"
    )
    lines.append(
      f"        const unsigned int parakeet_b00 = parakeet_f32_to_tf32(parakeet_sh_a[(parakeet_ti + parakeet_t4) * {k_stride} + parakeet_kc]);"
    )
    lines.append(
      f"        const unsigned int parakeet_b01 = parakeet_f32_to_tf32(parakeet_sh_a[(parakeet_ti + parakeet_t4 + 4) * {k_stride} + parakeet_kc]);"
    )
    lines.append(
      f"        const unsigned int parakeet_b10 = parakeet_f32_to_tf32(parakeet_sh_a[(parakeet_ti + parakeet_t4) * {k_stride} + parakeet_kc + 8]);"
    )
    lines.append(
      f"        const unsigned int parakeet_b11 = parakeet_f32_to_tf32(parakeet_sh_a[(parakeet_ti + parakeet_t4 + 4) * {k_stride} + parakeet_kc + 8]);"
    )
    lines.append(
      "        parakeet_mma_m16n8k8_tf32(parakeet_dw_frag[0], parakeet_dw_frag[1], parakeet_dw_frag[2], parakeet_dw_frag[3], "
      "parakeet_a0, parakeet_a1, parakeet_a2, parakeet_a3, parakeet_b00, parakeet_b01, parakeet_dw_frag[0], parakeet_dw_frag[1], parakeet_dw_frag[2], parakeet_dw_frag[3]);"
    )
    lines.append(
      "        parakeet_mma_m16n8k8_tf32(parakeet_dw_frag[4], parakeet_dw_frag[5], parakeet_dw_frag[6], parakeet_dw_frag[7], "
      "parakeet_a0, parakeet_a1, parakeet_a2, parakeet_a3, parakeet_b10, parakeet_b11, parakeet_dw_frag[4], parakeet_dw_frag[5], parakeet_dw_frag[6], parakeet_dw_frag[7]);"
    )
    lines.append("      }")
    for reg_i, r_off, c_off in frag_coords:
      lines.append("      {")
      lines.append(f"        const {idx_t} parakeet_gv = parakeet_j0 + parakeet_wm * 16 + parakeet_grp + {r_off};")
      lines.append(f"        const {idx_t} parakeet_gk = parakeet_k0 + parakeet_wn * 16 + parakeet_t4 * 2 + {c_off};")
      lines.append("        if (parakeet_gv < parakeet_N && parakeet_gk < parakeet_K) {")
      lines.append(
        f"          atomicAdd(&{em.data(dw_buf)}[parakeet_gk * parakeet_N + parakeet_gv], parakeet_dw_frag[{reg_i}]);"
      )
      lines.append("        }")
      lines.append("      }")
  if act_h:
    lines.append("      float parakeet_dh_frag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};")
    lines.append("      #pragma unroll")
    lines.append("      for (int parakeet_tj = 0; parakeet_tj < 32; parakeet_tj += 8) {")
    lines.append("        const int parakeet_ai = parakeet_wm * 16 + parakeet_grp;")
    lines.append("        const int parakeet_kc = parakeet_wn * 16 + parakeet_grp;")
    lines.append(
      f"        const unsigned int parakeet_a0 = parakeet_f32_to_tf32(parakeet_sh_dl[(parakeet_tj + parakeet_t4) * {s_stride} + parakeet_ai]);"
    )
    lines.append(
      f"        const unsigned int parakeet_a1 = parakeet_f32_to_tf32(parakeet_sh_dl[(parakeet_tj + parakeet_t4) * {s_stride} + parakeet_ai + 8]);"
    )
    lines.append(
      f"        const unsigned int parakeet_a2 = parakeet_f32_to_tf32(parakeet_sh_dl[(parakeet_tj + parakeet_t4 + 4) * {s_stride} + parakeet_ai]);"
    )
    lines.append(
      f"        const unsigned int parakeet_a3 = parakeet_f32_to_tf32(parakeet_sh_dl[(parakeet_tj + parakeet_t4 + 4) * {s_stride} + parakeet_ai + 8]);"
    )
    lines.append(
      f"        const unsigned int parakeet_b00 = parakeet_f32_to_tf32(parakeet_sh_b[(parakeet_tj + parakeet_t4) * {k_stride} + parakeet_kc]);"
    )
    lines.append(
      f"        const unsigned int parakeet_b01 = parakeet_f32_to_tf32(parakeet_sh_b[(parakeet_tj + parakeet_t4 + 4) * {k_stride} + parakeet_kc]);"
    )
    lines.append(
      f"        const unsigned int parakeet_b10 = parakeet_f32_to_tf32(parakeet_sh_b[(parakeet_tj + parakeet_t4) * {k_stride} + parakeet_kc + 8]);"
    )
    lines.append(
      f"        const unsigned int parakeet_b11 = parakeet_f32_to_tf32(parakeet_sh_b[(parakeet_tj + parakeet_t4 + 4) * {k_stride} + parakeet_kc + 8]);"
    )
    lines.append(
      "        parakeet_mma_m16n8k8_tf32(parakeet_dh_frag[0], parakeet_dh_frag[1], parakeet_dh_frag[2], parakeet_dh_frag[3], "
      "parakeet_a0, parakeet_a1, parakeet_a2, parakeet_a3, parakeet_b00, parakeet_b01, parakeet_dh_frag[0], parakeet_dh_frag[1], parakeet_dh_frag[2], parakeet_dh_frag[3]);"
    )
    lines.append(
      "        parakeet_mma_m16n8k8_tf32(parakeet_dh_frag[4], parakeet_dh_frag[5], parakeet_dh_frag[6], parakeet_dh_frag[7], "
      "parakeet_a0, parakeet_a1, parakeet_a2, parakeet_a3, parakeet_b10, parakeet_b11, parakeet_dh_frag[4], parakeet_dh_frag[5], parakeet_dh_frag[6], parakeet_dh_frag[7]);"
    )
    lines.append("      }")
    for reg_i, r_off, c_off in frag_coords:
      lines.append("      {")
      lines.append(f"        const {idx_t} parakeet_qi = parakeet_i0 + parakeet_wm * 16 + parakeet_grp + {r_off};")
      lines.append(f"        const {idx_t} parakeet_gk = parakeet_k0 + parakeet_wn * 16 + parakeet_t4 * 2 + {c_off};")
      lines.append("        if (parakeet_qi < parakeet_m_end && parakeet_gk < parakeet_K) {")
      lines.append(
        f"          atomicAdd(&{em.data(dh_buf)}[parakeet_qi * parakeet_K + parakeet_gk], parakeet_dh_frag[{reg_i}]);"
      )
      lines.append("        }")
      lines.append("      }")
  lines.append(f"      {barrier}")
  lines.append("    }")
  lines.append("  }")
  lines.append("}")

  cce_mm_static_smem = ((bm + bn) * k_stride + bn * s_stride + bm * 2) * 4 + bm * 8
  written = {b.uid for b in plan.out_bufs.values()}
  grid_shape = [plan.m_dim, plan.n_dim]
  shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in grid_shape]
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={
      "tiled": {
        "bm": cce_m_chunk,
        "bn": bn,
        "bk": bk,
        "tm": 1,
        "tn": 1,
        "threads": threads,
        "static_smem_bytes": cce_mm_static_smem,
        "regs_per_thread": 128,
        "elem_bytes": 4,
        "matrix_unit": "wmma",
        "swizzle_group": swizzle_group,
        "shape": shape_meta,
      }
    },
  )


def generate_monoidal_gpu_kernel(
  loop: ParLoop,
  free: list[Var],
  target: str,
  em: CFamilyEmitter,
  prelude: str,
  max_buffers: int | None = None,
  profile: TargetProfile | None = None,
  warp_specialized: bool = False,
  allow_modern_mma: bool | None = None,
) -> KernelPlan | None:
  """Generate a statically verified cooperative SRAM-tiled CUDA or Metal kernel for ``loop.monoidal_tile``."""
  plan = loop.monoidal_tile
  if plan is None:
    return None
  use_mm = _use_monoidal_matrix_unit(plan, target, profile)
  has_extra = "bias" in plan.stages or ("xq" in plan.stages and "xk" in plan.stages)
  kp: KernelPlan | None = None
  if plan.kind == "flash_monoid":
    if use_mm and not has_extra:
      eff_smem = profile.effective_shared_mem_bytes(optin=True) if profile is not None else 0
      max_smem = int(eff_smem) if eff_smem > 0 else STATIC_CUDA_SHARED_LIMIT
      kp = _generate_flash_monoid_matrix_unit(
        loop,
        plan,
        free,
        target,
        em,
        prelude,
        max_buffers,
        max_shared_mem_bytes=max_smem,
        profile=profile,
        warp_specialized=warp_specialized,
        allow_modern_mma=allow_modern_mma,
      )
    else:
      kp = _generate_flash_monoid(
        loop,
        plan,
        free,
        target,
        em,
        prelude,
        max_buffers,
        profile=profile,
        warp_specialized=warp_specialized,
      )
  elif plan.kind == "flash_monoid_bwd":
    if use_mm and target == "cuda" and not has_extra:
      kp = _generate_flash_monoid_bwd_matrix_unit(loop, plan, free, target, em, prelude, max_buffers, profile=profile)
    else:
      kp = _generate_flash_monoid_bwd(loop, plan, free, target, em, prelude, max_buffers, profile=profile)
  elif plan.kind == "monoid_lse":
    if use_mm and not has_extra:
      eff_smem = profile.effective_shared_mem_bytes(optin=True) if profile is not None else 0
      max_smem = int(eff_smem) if eff_smem > 0 else STATIC_CUDA_SHARED_LIMIT
      kp = _generate_monoid_lse_matrix_unit(
        loop,
        plan,
        free,
        target,
        em,
        prelude,
        max_buffers,
        max_shared_mem_bytes=max_smem,
        profile=profile,
        warp_specialized=warp_specialized,
      )
    else:
      kp = _generate_monoid_lse(loop, plan, free, target, em, prelude, max_buffers)
  elif plan.kind == "cce_bwd":
    if use_mm and target == "cuda":
      kp = _generate_cce_bwd_matrix_unit(loop, plan, free, target, em, prelude, max_buffers, profile=profile)
    else:
      kp = _generate_cce_bwd(loop, plan, free, target, em, prelude, max_buffers, profile=profile)
  if kp is not None and "kernel_fn" not in kp.extra:
    _verify_monoidal_kernel_fn(plan, kp, profile)
  return kp


__all__ = [
  "MM_BK",
  "MM_BM",
  "MM_BN",
  "MM_THREADS",
  "MONOID_BK",
  "MONOID_BM",
  "MONOID_BN",
  "MONOID_THREADS",
  "emit_tcgen05_monoidal_qk_pv_helpers",
  "emit_wgmma_monoidal_qk_pv_helpers",
  "generate_monoidal_gpu_kernel",
]
