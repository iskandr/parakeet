#!/usr/bin/env python3
"""Offline real-NVIDIA NVRTC + ptxas verification across sm_80, sm_90a, and sm_100a.

Runs on CPU-only Linux CI runners (no GPU required) when NVIDIA's standalone
``nvidia-cuda-nvrtc-cu12`` and ``nvidia-cuda-nvcc-cu12`` wheels are installed.
Compiles:
  1. Parakeet's full headerless CUDA ``PRELUDE`` + smoke kernel via real NVRTC -> ptxas
     for ``sm_80`` (Ampere), ``sm_90a`` (Hopper), and ``sm_100a`` (Blackwell).
  2. Real generated Parakeet CUDA C++ kernels (GEMM, fused elementwise, reduction, scan,
     and online-LSE / FlashAttention-shaped workload) via NVRTC -> ptxas across all
     supported targets.
  3. Direct-PTX modules emitted by ``emit_ptx_kernel`` assembled directly via ``ptxas``
     for ``sm_80``, ``sm_90a``, and ``sm_100a``.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))


def _find_ptxas() -> str | None:
  found = shutil.which("ptxas")
  if found:
    return found
  spec = importlib.util.find_spec("nvidia.cuda_nvcc")
  if spec and spec.submodule_search_locations:
    for loc in spec.submodule_search_locations:
      cand = Path(loc) / "bin" / "ptxas"
      if cand.is_file():
        return str(cand)
  return None


def _load_nvrtc() -> ctypes.CDLL | None:
  search_dirs: list[Path] = []
  spec = importlib.util.find_spec("nvidia.cuda_nvrtc")
  if spec and spec.submodule_search_locations:
    for loc in spec.submodule_search_locations:
      lib_dir = Path(loc) / "lib"
      if lib_dir.is_dir():
        search_dirs.append(lib_dir)

  # Preload libnvrtc-builtins with RTLD_GLOBAL so libnvrtc can resolve it without LD_LIBRARY_PATH
  for d in search_dirs:
    for p in sorted(d.glob("libnvrtc-builtins.so*")):
      try:
        ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL)
        break
      except OSError:
        continue

  for d in search_dirs:
    for name in ("libnvrtc.so.12", "libnvrtc.so"):
      cand = d / name
      if cand.is_file():
        return ctypes.CDLL(str(cand))
    for p in sorted(d.glob("libnvrtc.so.*")):
      if "builtins" not in p.name:
        return ctypes.CDLL(str(p))

  for name in ("libnvrtc.so.12", "libnvrtc.so"):
    try:
      return ctypes.CDLL(name)
    except OSError:
      continue
  return None


def _nvrtc_version(lib: ctypes.CDLL) -> tuple[int, int]:
  maj, minor = ctypes.c_int(0), ctypes.c_int(0)
  rc = lib.nvrtcVersion(ctypes.byref(maj), ctypes.byref(minor))
  if rc != 0:
    return (0, 0)
  return (maj.value, minor.value)


def _nvrtc_compile_to_ptx(lib: ctypes.CDLL, src: str, compute_arch: str) -> tuple[bool, str]:
  prog = ctypes.c_void_p()
  src_b = src.encode("utf-8")
  name_b = b"parakeet_kernel.cu"
  rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src_b, name_b, 0, None, None)
  if rc != 0:
    return False, f"nvrtcCreateProgram failed rc={rc}"
  try:
    opt = f"--gpu-architecture={compute_arch}".encode()
    opts_arr = (ctypes.c_char_p * 1)(opt)
    rc = lib.nvrtcCompileProgram(prog, 1, opts_arr)
    log_sz = ctypes.c_size_t(0)
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    log_txt = ""
    if log_sz.value > 1:
      buf = ctypes.create_string_buffer(log_sz.value)
      lib.nvrtcGetProgramLog(prog, buf)
      log_txt = buf.value.decode("utf-8", errors="replace")
    if rc != 0:
      return False, f"nvrtcCompileProgram({compute_arch}) failed rc={rc}:\n{log_txt[:1500]}"
    ptx_sz = ctypes.c_size_t(0)
    rc = lib.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    if rc != 0 or ptx_sz.value == 0:
      return False, f"nvrtcGetPTXSize failed rc={rc}"
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    rc = lib.nvrtcGetPTX(prog, ptx_buf)
    if rc != 0:
      return False, f"nvrtcGetPTX failed rc={rc}"
    return True, ptx_buf.value.decode("utf-8", errors="replace")
  finally:
    lib.nvrtcDestroyProgram(ctypes.byref(prog))


def _ptxas_assemble(ptxas_path: str, ptx_src: str, sm_arch: str) -> tuple[bool, str]:
  with tempfile.TemporaryDirectory(prefix="parakeet_ptxas_") as td:
    ptx_file = Path(td) / "kernel.ptx"
    cubin_file = Path(td) / "kernel.cubin"
    ptx_file.write_text(ptx_src, encoding="utf-8")
    proc = subprocess.run(
      [ptxas_path, f"-arch={sm_arch}", "-O3", str(ptx_file), "-o", str(cubin_file)],
      capture_output=True,
      text=True,
      timeout=120,
      check=False,
    )
    if proc.returncode != 0:
      msg = (proc.stderr or proc.stdout or f"ptxas exit {proc.returncode}")[:1500]
      return False, f"ptxas -arch={sm_arch} failed:\n{msg}"
    return True, ""


def _collect_sample_kernels(
  arches: list[str],
) -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[tuple[str, object]]]]:
  """Specialize representative workloads per target arch under PARAKEET_CUDA_SIMULATE=1."""
  import numpy as np

  os.environ["PARAKEET_CUDA_SIMULATE"] = "1"
  import parakeet as par
  from parakeet.api import _backends
  from parakeet.backends import cuda as cuda_mod
  from parakeet.target import TargetProfile

  def _cc_for_arch(arch: str) -> tuple[int, int]:
    num = "".join(ch for ch in arch.removeprefix("sm_") if ch.isdigit())
    if len(num) >= 2:
      return (int(num[:-1]), int(num[-1]))
    return (8, 0)

  rng = np.random.default_rng(726)
  a = rng.standard_normal((64, 64)).astype(np.float32)
  b = rng.standard_normal((64, 64)).astype(np.float32)
  x = rng.standard_normal((32, 64)).astype(np.float32)

  cuda_by_arch: dict[str, list[tuple[str, str]]] = {}
  ptx_by_arch: dict[str, list[tuple[str, object]]] = {}

  for arch in arches:
    cc = _cc_for_arch(arch)
    cuda_mod.CudaDevice._instance = None
    _backends.pop("cuda", None)
    dev = cuda_mod.CudaDevice.get()
    dev.profile = TargetProfile.for_cuda_arch(cc, tensor_cores=True)

    @par.jit(backend="cuda")
    def _gemm_relu(ma, mb):
      return np.maximum(ma @ mb, np.float32(0.0))

    @par.jit(backend="cuda")
    def _reduce_scan(mx):
      return np.sum(mx, axis=1), np.cumsum(mx, axis=1)

    @par.jit(backend="cuda")
    def _online_lse(q, k, v):
      s = q @ k.T
      m = np.max(s, axis=1, keepdims=True)
      e = np.exp(s - m)
      return (e / np.sum(e, axis=1, keepdims=True)) @ v

    @par.jit(backend="cuda")
    def _block_resident_wavefront(sa, sb):
      n_pairs, m_len = sa.shape
      n_len = sb.shape[1]
      out = np.empty(n_pairs, dtype=np.int64)

      def _pair(p):
        prev = np.empty(n_len + 1, dtype=np.int64)
        curr = np.empty(n_len + 1, dtype=np.int64)
        for j in range(n_len + 1):
          prev[j] = j
        for i in range(1, m_len + 1):
          curr[0] = i
          for j in range(1, n_len + 1):
            cost = 0 if sa[p, i - 1] == sb[p, j - 1] else 1
            d1 = prev[j] + 1
            d2 = curr[j - 1] + 1
            d3 = prev[j - 1] + cost
            best = d1 if d1 < d2 else d2
            curr[j] = d3 if d3 < best else best
          for j in range(n_len + 1):
            prev[j] = curr[j]
        out[p] = prev[n_len]

      par.parfor(_pair, n_pairs)
      return out

    @par.jit(backend="cuda")
    def _collectives_filter_scatter(xv, idx):
      s = par.reduce(lambda a, b: a + b, xv, init=np.float32(0.0))
      kept = xv[xv > np.float32(0.0)]
      bins = par.scatter_reduce(8, idx, xv, init=np.float32(0.0), op=lambda a, b: a + b)
      return s, kept, bins

    sa_i = np.zeros((4, 8), dtype=np.int64)
    sb_i = np.zeros((4, 8), dtype=np.int64)
    xv_1d = rng.standard_normal(512).astype(np.float32)
    idx_1d = rng.integers(0, 8, size=512, dtype=np.int64)

    cuda_sources: list[tuple[str, str]] = [
      (
        "prelude_full_smoke",
        cuda_mod.PRELUDE
        + '\nextern "C" __global__ void parakeet_kernel(float* x) { x[0] = parakeet_shfl_down(x[0], 1); }\n',
      ),
    ]
    ptx_plans: list[tuple[str, object]] = []
    with par.options(device_threshold=1, device_fallback="error", tensor_cores=True):
      for label, fn, args in (
        ("gemm_relu", _gemm_relu, (a, b)),
        ("reduce_scan", _reduce_scan, (x,)),
        ("online_lse", _online_lse, (a, b, a)),
        ("kernel_ir_block_resident_wf", _block_resident_wavefront, (sa_i, sb_i)),
        ("kernel_ir_collectives", _collectives_filter_scatter, (xv_1d, idx_1d)),
      ):
        spec = fn.specialize(*args)
        for idx, k in enumerate(spec.module.kernels):
          plan = k.device
          if plan is None:
            continue
          cuda_sources.append((f"{label}_k{idx}", plan.source))
          ptx_plans.append((f"{label}_k{idx}", plan))
          tiled = plan.extra.get("tiled")
          if isinstance(tiled, dict):
            for vi, v in enumerate(tiled.get("variants") or ()):
              vsrc = cuda_mod._materialize_variant_source(v)
              if vsrc and vsrc != plan.source:
                cuda_sources.append((f"{label}_k{idx}_v{vi}", vsrc))

      # Also exercise opt-in SM90a wgmma and SM100a tcgen05 + TMEM kernels (uniform, WS TMA,
      # 2-SM cta_group::2, and non_cluster_fallback) under real NVRTC + ptxas.
      if cc >= (9, 0):
        prev_mm = os.environ.get("PARAKEET_CUDA_MODERN_MMA")
        os.environ["PARAKEET_CUDA_MODERN_MMA"] = "1"
        try:

          @par.jit(backend="cuda")
          def _gemm_modern_f16(ma, mb):
            return ma @ mb

          @par.jit(backend="cuda")
          def _gemm_modern_nt_f16(ma, mb):
            return ma @ mb.T

          @par.jit(backend="cuda")
          def _flash_modern(q, k, v):
            s = q @ k.T
            m = np.max(s, axis=1, keepdims=True)
            e = np.exp(s - m)
            return (e / np.sum(e, axis=1, keepdims=True)) @ v

          a16 = a.astype(np.float16)
          b16 = b.astype(np.float16)
          for label, fn, args in (
            ("modern_gemm_f16", _gemm_modern_f16, (a16, b16)),
            ("modern_flash_f32", _flash_modern, (a, b, a)),
          ):
            spec = fn.specialize(*args)
            for idx, k in enumerate(spec.module.kernels):
              plan = k.device
              if plan is not None:
                cuda_sources.append((f"{label}_k{idx}", plan.source))
                tm = plan.extra.get("tiled")
                if isinstance(tm, dict):
                  fb = tm.get("non_cluster_fallback")
                  if isinstance(fb, dict) and fb.get("source"):
                    cuda_sources.append((f"{label}_k{idx}_fallback", fb["source"]))

          # Exercise warp-specialized TMA + clustered modern MMA paths (wgmma on sm_90a, tcgen05 on sm_100a)
          # and Blackwell 2-SM cta_group::2 (uniform + WS TMA + fallback) under real NVRTC + ptxas.
          from parakeet.backends.kernel_lower_tiled import (
            choose_tcgen05_config,
            emit_tcgen05_cuda_kernel,
            generate_tiled_gpu_kernel,
          )
          from parakeet.transforms.contraction_layout import match_matrix_unit_plan

          spec_ws = _gemm_modern_nt_f16.specialize(
            np.zeros((256, 128), dtype=np.float16), np.zeros((128, 128), dtype=np.float16)
          )
          for idx, k in enumerate(spec_ws.module.kernels):
            plan = k.device
            if plan is None or plan.loop.shared_tile is None:
              continue
            free_vars = list(plan.scalars) + list(plan.bufs)
            kp_ws = generate_tiled_gpu_kernel(
              plan.loop,
              free_vars,
              "cuda",
              cuda_mod.CudaEmitter(),
              cuda_mod.PRELUDE,
              profile=dev.profile,
              allow_blas=False,
              warp_specialized=True,
              allow_modern_mma=True,
            )
            if kp_ws is not None:
              cuda_sources.append((f"modern_ws_tma_f16_k{idx}", kp_ws.source))
              fb_ws = (kp_ws.extra.get("tiled") or {}).get("non_cluster_fallback")
              if isinstance(fb_ws, dict) and fb_ws.get("source"):
                cuda_sources.append((f"modern_ws_tma_f16_k{idx}_fallback", fb_ws["source"]))

            if cc == (10, 0):
              mm_2sm = match_matrix_unit_plan(plan.loop.shared_tile)
              if mm_2sm is None:
                continue
              cfg_2sm = choose_tcgen05_config(dev.profile, "float16", m_hi=256, n_hi=128, k_hi=128, force_cta_group=2)
              if cfg_2sm is None:
                continue
              for ws_flag, tag in ((False, "uniform"), (True, "ws_tma")):
                kp_2sm = emit_tcgen05_cuda_kernel(
                  plan.loop,
                  plan.loop.shared_tile,
                  free_vars,
                  cuda_mod.CudaEmitter(),
                  cuda_mod.PRELUDE,
                  *mm_2sm,
                  profile=dev.profile,
                  mma_dtype="float16",
                  allow_blas=False,
                  warp_specialized=ws_flag,
                  config=cfg_2sm,
                )
                cuda_sources.append((f"modern_tcgen05_2sm_{tag}_k{idx}", kp_2sm.source))
                fb_2sm = (kp_2sm.extra.get("tiled") or {}).get("non_cluster_fallback")
                if isinstance(fb_2sm, dict) and fb_2sm.get("source"):
                  cuda_sources.append((f"modern_tcgen05_2sm_{tag}_k{idx}_fallback", fb_2sm["source"]))
              kp_pp = emit_tcgen05_cuda_kernel(
                plan.loop,
                plan.loop.shared_tile,
                free_vars,
                cuda_mod.CudaEmitter(),
                cuda_mod.PRELUDE,
                *mm_2sm,
                profile=dev.profile,
                mma_dtype="float16",
                allow_blas=False,
                warp_specialized=True,
                persistent_tiles=True,
              )
              cuda_sources.append((f"modern_tcgen05_tmem_pingpong_k{idx}", kp_pp.source))
        finally:
          if prev_mm is None:
            os.environ.pop("PARAKEET_CUDA_MODERN_MMA", None)
          else:
            os.environ["PARAKEET_CUDA_MODERN_MMA"] = prev_mm

      # Exercise Phase 2 (dual-bank EpochBarrier iterative megakernel) & Phase 3 (PageCounterBarrier
      # MegakernelTaskTape + ResidentScratch + L2PinHint) verified KernelIR emitters under real NVRTC + ptxas.
      from parakeet.backends.kernel_lower_megakernel import (
        lower_iterative_megakernel_ir,
        lower_task_tape_megakernel_ir,
      )
      from parakeet.ndtypes import BufType, Float32
      from parakeet.syntax import ir as _ir
      from parakeet.syntax.ops import I as _I

      _n = _ir.Var("n", _I)
      _it = _ir.Var("it", _I)
      _b0 = _ir.Var("buf0", BufType(Float32))
      _b1 = _ir.Var("buf1", BufType(Float32))
      _b2 = _ir.Var("buf2", BufType(Float32))

      def _mk_copy_parloop(src_b: _ir.Var, dst_b: _ir.Var, tag: str) -> _ir.ParLoop:
        c_v = _ir.Var(f"c_{tag}", _I)
        s_v = _ir.Var(f"s_{tag}", _I)
        e_v = _ir.Var(f"e_{tag}", _I)
        i_v = _ir.Var(f"i_{tag}", _I)
        body = [
          _ir.ForRange(
            i_v,
            s_v,
            e_v,
            _ir.Const(1, _I),
            [_ir.Store(dst_b, i_v, _ir.Prim("add", (_ir.Load(src_b, i_v), _ir.Const(1.0, Float32)), Float32))],
            _ir.Scope(f"fl_{tag}"),
          )
        ]
        return _ir.ParLoop(_n, _ir.Const(1, _I), c_v, s_v, e_v, body, _ir.Scope(f"pl_{tag}"))

      _st0 = _mk_copy_parloop(_b0, _b1, "s0")
      _st1 = _mk_copy_parloop(_b1, _b0, "s1")
      _for_mk = _ir.ForRange(
        _it, _ir.Const(0, _I), _ir.Const(8, _I), _ir.Const(1, _I), [_st0, _st1], _ir.Scope("mk_for")
      )
      _mk_iter = lower_iterative_megakernel_ir(
        _for_mk, [_n, _b0, _b1], cuda_mod.CudaEmitter(), cuda_mod.PRELUDE, profile=dev.profile, allow_megakernel=True
      )
      if _mk_iter is not None:
        cuda_sources.append(("megakernel_iterative_epoch", _mk_iter.source))
        ptx_plans.append(("megakernel_iterative_epoch_kernel_ir", _mk_iter.kernel_fn))
      _st2 = _mk_copy_parloop(_b1, _b2, "s2")
      _mk_tape = lower_task_tape_megakernel_ir(
        [_st0, _st2],
        [_n, _b0, _b1, _b2],
        cuda_mod.CudaEmitter(),
        cuda_mod.PRELUDE,
        profile=dev.profile,
        allow_megakernel=True,
        resident_scratch_bytes=1024,
      )
      if _mk_tape is not None:
        cuda_sources.append(("megakernel_task_tape", _mk_tape.source))
        ptx_plans.append(("megakernel_task_tape_kernel_ir", _mk_tape.kernel_fn))

      # Exercise Direct PTX emission directly from verified KernelIR (#763 Stages 3A, 3B, 3C)
      from parakeet.backends.gpu_layout import MmaAtom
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
      from parakeet.ndtypes import Float16, UInt8

      _bmp = _ir.Var("bitmap", BufType(UInt8))
      _iv = _ir.Var("idx", _I)
      _acc_v = _ir.Var("acc", Float32)
      _peer_v = _ir.Var("peer", Float32)
      _p_3a = (
        ScalarArg("n", _I, var=_n),
        BufferArg("bitmap", UInt8, var=_bmp, written=False),
        BufferArg("src", Float32, var=_b0, written=False),
        BufferArg("dst", Float32, var=_b1, written=True),
      )
      _k_3a = KernelFn(
        name="parakeet_ptx_stage3a",
        params=_p_3a,
        body=(
          ScalarDecl(_acc_v, init_expr=_ir.Const(0.0, Float32)),
          GridStrideLoop(
            kind="flat",
            iv=_iv,
            total_expr=_n,
            body=(
              PackedNullUnpack("bitmap", _iv, "is_valid", 0),
              WarpBallotStep("1", "lane_off", "sh_wcnt", "step_tot", 4),
              IRStmtBlock((_ir.Store(_b1, _iv, _ir.Load(_b0, _iv)),)),
            ),
          ),
          WarpReduce(
            acc_vars=(_acc_v,),
            peer_vars=(_peer_v,),
            combiner_exprs=(_ir.Prim("add", (_acc_v, _peer_v), Float32),),
          ),
        ),
        launch_contract=LaunchContract.from_params(_p_3a, threads_per_block=128),
        target=dev.profile,
      )
      ptx_plans.append(("kernel_ir_ptx_stage3a", _k_3a))

      _p_3b = (
        BufferArg("a_buf", Float32, var=_b0, written=False),
        BufferArg("b_buf", Float32, var=_b1, written=False),
      )
      _k_3b = KernelFn(
        name="parakeet_ptx_stage3b_mma",
        params=_p_3b,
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
              CpAsyncCommit(),
              CpAsyncWait(0),
            ),
            compute_body=(
              TileContract(
                atom_kind="mma_sync",
                mma_atom=MmaAtom("mma_sync", 16, 8, 16, "float16", "float16"),
              ),
              TileContract(
                atom_kind="mma_sync",
                mma_atom=MmaAtom("mma_sync", 16, 8, 16, "bfloat16", "bfloat16"),
              ),
              TileContract(
                atom_kind="mma_sync",
                mma_atom=MmaAtom("mma_sync", 16, 8, 8, "tf32", "tf32"),
                tf32_rounding="rtne",
              ),
            ),
          ),
        ),
        launch_contract=LaunchContract.from_params(_p_3b, threads_per_block=128, static_smem_bytes=4096),
        target=dev.profile,
      )
      ptx_plans.append(("kernel_ir_ptx_stage3b_mma", _k_3b))

      if arch == "sm_90a":
        _p_3c_h = (TensorMapArg("tmap_a", "a_buf", Float16), TensorMapArg("tmap_c", "c_buf", Float32))
        _k_3c_hopper = KernelFn(
          name="parakeet_ptx_stage3c_hopper",
          params=_p_3c_h,
          shared_stages=(SharedStage("sh_tma", byte_budget=4096, align_bytes=128, dynamic=False),),
          mbarrier_channels=(MbarrierChannel("mb_full", stages=1, expected_tx_bytes=4096, arrive_count=1),),
          body=(
            ScopeGuard(
              IssueScope.ELECTED_LEADER,
              body=(
                TmaPrefetch("tmap_a", ("0", "0")),
                MbarrierArrive("mb_full", tx_bytes=4096),
                TmaLoad("tmap_a", "sh_tma", "0", ("0", "0"), "mb_full", 4096),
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
                    TmaStore("tmap_c", "sh_tma", ("0", "0")),
                    TmaReduce("tmap_c", "sh_tma", ("0", "0"), reduce_op="add"),
                    MbarrierArrive("mb_full"),
                  ),
                ),
                WarpRole(
                  "consumer",
                  (4, 8),
                  168,
                  body=(
                    TileContract(
                      atom_kind="wgmma",
                      mma_atom=MmaAtom("wgmma", 64, 64, 16, "float16", "float16", threads=128),
                    ),
                    TileContract(
                      atom_kind="wgmma",
                      mma_atom=MmaAtom("wgmma", 64, 64, 8, "tf32", "tf32", threads=128),
                    ),
                  ),
                ),
              )
            ),
          ),
          launch_contract=LaunchContract.from_params(_p_3c_h, threads_per_block=256, static_smem_bytes=4096),
          target=dev.profile,
        )
        ptx_plans.append(("kernel_ir_ptx_stage3c_hopper", _k_3c_hopper))

      if arch == "sm_100a":
        _p_3c_b = (TensorMapArg("tmap_a", "a_buf", Float16),)
        _tslice = TmemSlice("acc", 0, 128)
        _k_3c_bw = KernelFn(
          name="parakeet_ptx_stage3c_blackwell",
          params=_p_3c_b,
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
            TmemAlloc("acc", cols=128, acc_stages=1, cta_group=1),
            TileContract(
              atom_kind="tcgen05",
              mma_atom=MmaAtom("tcgen05", 128, 128, 16, "float16", "float16", threads=128, uses_tmem=True),
            ),
            TmemLoad("acc_regs", _tslice),
            TmemStore(_tslice, "acc_regs"),
            TmemDealloc("acc", cta_group=1),
          ),
          launch_contract=LaunchContract.from_params(
            _p_3c_b, threads_per_block=128, static_smem_bytes=4096, tmem_columns=128
          ),
          target=dev.profile,
        )
        ptx_plans.append(("kernel_ir_ptx_stage3c_blackwell", _k_3c_bw))
    cuda_by_arch[arch] = cuda_sources
    ptx_by_arch[arch] = ptx_plans

  cuda_mod.CudaDevice._instance = None
  _backends.pop("cuda", None)
  return cuda_by_arch, ptx_by_arch


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Offline NVRTC + ptxas check for sm_80, sm_90a, sm_100a.")
  parser.add_argument(
    "--arches",
    default="sm_80,sm_90a,sm_100a",
    help="Comma-separated target SM arches to compile & assemble (default: sm_80,sm_90a,sm_100a).",
  )
  parser.add_argument(
    "--require-tools",
    action="store_true",
    help="Fail (instead of skipping) if libnvrtc or ptxas is not installed.",
  )
  args = parser.parse_args(argv)

  ptxas_path = _find_ptxas()
  nvrtc_lib = _load_nvrtc()
  if not ptxas_path or nvrtc_lib is None:
    msg = f"offline CUDA toolchain unavailable (ptxas={ptxas_path}, libnvrtc={'found' if nvrtc_lib else None})"
    if args.require_tools:
      print(f"FAIL {msg}", file=sys.stderr)
      return 1
    print(f"SKIP {msg}")
    return 0

  nvrtc_ver = _nvrtc_version(nvrtc_lib)
  arches = [a.strip() for a in args.arches.split(",") if a.strip()]
  if nvrtc_ver < (12, 8):
    arches = [a for a in arches if not a.startswith("sm_100") and not a.startswith("sm_120")]
  print(f"INFO NVRTC {nvrtc_ver[0]}.{nvrtc_ver[1]}, ptxas={ptxas_path}, arches={arches}")

  from parakeet.backends.kernel_emit_ptx import emit_ptx_from_kernel_fn
  from parakeet.backends.kernel_ir import KernelFn
  from parakeet.backends.ptx import emit_ptx_kernel, verify_ptx

  cuda_by_arch, ptx_by_arch = _collect_sample_kernels(arches)
  errors: list[str] = []
  n_cuda_ok = 0
  n_ptx_ok = 0

  for arch in arches:
    compute_arch = arch.replace("sm_", "compute_", 1)
    for label, src in cuda_by_arch[arch]:
      ok, ptx_or_err = _nvrtc_compile_to_ptx(nvrtc_lib, src, compute_arch)
      if not ok:
        errors.append(f"[nvrtc:{arch}:{label}] {ptx_or_err}")
        continue
      ok2, err2 = _ptxas_assemble(ptxas_path, ptx_or_err, arch)
      if not ok2:
        errors.append(f"[ptxas-from-nvrtc:{arch}:{label}] {err2}")
        continue
      n_cuda_ok += 1

    for label, plan in ptx_by_arch[arch]:
      if isinstance(plan, KernelFn):
        try:
          ptx_txt = emit_ptx_from_kernel_fn(plan, arch=arch)
        except Exception as exc:  # noqa: BLE001
          errors.append(f"[kernel_emit_ptx:{arch}:{label}] {exc}")
          continue
      else:
        ptx_txt = emit_ptx_kernel(plan, arch=arch)
        if ptx_txt is None:
          continue
        try:
          verify_ptx(ptx_txt)
        except Exception as exc:  # noqa: BLE001
          errors.append(f"[verify_ptx:{arch}:{label}] {exc}")
          continue
      ok, err = _ptxas_assemble(ptxas_path, ptx_txt, arch)
      if not ok:
        errors.append(f"[ptxas-direct:{arch}:{label}] {err}")
        continue
      n_ptx_ok += 1

  if errors:
    print(f"FAIL offline NVRTC/ptxas check ({len(errors)} failures):", file=sys.stderr)
    for err in errors:
      print(f"  - {err}", file=sys.stderr)
    return 1

  print(
    f"PASS offline NVRTC+ptxas check: {n_cuda_ok} CUDA C++ builds + {n_ptx_ok} Direct-PTX assemblies across {arches}"
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
