"""High-level data-parallel ``@core_op`` library, Tier-1 cache, and ``prewarm_core()``."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np

from ..backends import runtime_c, toolchain
from ..config import config
from ..ndtypes import from_dtype
from ..target import TargetProfile
from .ops import (
  core_group_index,
  core_mat_all_finite,
  core_online_lse,
  core_radix_argsort,
  core_segmented_sum,
)
from .registry import (
  CORE_OP_ABI_VER,
  CompiledCoreOp,
  CoreOp,
  CoreOpCache,
  CoreOpImplicitSpec,
  CoreOpKey,
  CoreOpRegistry,
  PrewarmSpec,
  _normalize_prewarm_target,
  clear_core_op_memory_cache,
  core_op,
  get_core_op_cache,
  get_core_op_registry,
  get_core_op_stats,
  record_core_op_event,
  reset_core_op_stats,
)

_DEFAULT_PREWARM_DTYPES = (np.float32, np.float64, np.int64)


def _prepare_prewarm_target(raw_target: str):
  """Prepare target runtime/toolchain artifacts and return ``(canon_target, backend, target_profile)``."""
  from ..api import get_backend

  tgt = _normalize_prewarm_target(raw_target)
  if tgt == "cpu":
    tc = toolchain.get_toolchain()
    # 1. Threading runtime library (core/parakeet_rt_*).
    toolchain.best_thread_runtime()
    # 2. Unified PCH + -O3 support objects (pool.o, gemm.o, linalg.o).
    toolchain._module_support(tc, runtime_c.PRELUDE, uses_gemm=True, uses_linalg=True)
    if config.opt_level > 0 and tc.kind in ("gcc", "clang"):
      tc0 = toolchain._toolchain(config.cc, 0, config.fast_math, tuple(config.cflags), config.portable)
      toolchain._get_prelude_pch(tc0, "#define PARAKEET_WORKER_UNIT\n" + runtime_c.PRELUDE)
    backend = get_backend("multicore")
    prof = TargetProfile.for_device(None, config.tile_bytes)
    return tgt, backend, prof

  if tgt == "cuda":
    backend = get_backend("cuda")
    dev = backend.device()
    prof = TargetProfile.for_device(
      "cuda",
      config.tile_bytes,
      device=dev,
      tensor_cores=config.tensor_cores or config.fast_math,
    )
    sim = bool(getattr(dev, "simulated", False)) or (
      os.environ.get("PARAKEET_CUDA_SIMULATE", "").strip().lower() not in ("", "0", "false", "no")
    )
    if not sim:
      drv = getattr(dev, "driver", None)
      if drv is not None and hasattr(drv, "get_radix_argsort_fns"):
        drv.get_radix_argsort_fns()
      if drv is not None and hasattr(drv, "get_splitk_reduce_fn"):
        drv.get_splitk_reduce_fn()
    return tgt, backend, prof

  backend = get_backend("metal")
  dev = backend.device()
  prof = TargetProfile.for_device("metal", config.tile_bytes, device=dev)
  return tgt, backend, prof


def prewarm_core(
  targets: Sequence[str] = ("cpu",),
  *,
  dtypes: Sequence[type | np.dtype] = _DEFAULT_PREWARM_DTYPES,
) -> dict[str, object]:
  """Pre-populate ``PARAKEET_CACHE_DIR/core/`` with runtime support, PCH, and Tier-1 ``@core_op`` binaries.

  Useful during container or CI image builds so cold user processes hit cached
  core runtimes, precompiled headers, support objects, and outlined ``@core_op``
  binaries immediately. Every registered ``@core_op`` that declares
  ``prewarm_specs`` (both built-in and user-defined) is compiled through one
  shared recipe path for all eligible requested targets.

  Parameters
  ----------
  targets : sequence of str, default ``("cpu",)``
      Target families to prewarm (``"cpu"``, ``"cuda"``, ``"metal"``).
  dtypes : sequence of dtype, default ``(np.float32, np.float64, np.int64)``
      Element dtypes used to expand wildcard (``"*"``) ``prewarm_specs`` on
      registered Tier-1 ``@core_op``s.
  """
  core_dir = toolchain.core_cache_dir()
  warmed_targets: list[str] = []
  warmed_ops: list[str] = []
  cache = get_core_op_cache()
  registry = get_core_op_registry()
  norm_dtypes = [from_dtype(np.dtype(dt)) for dt in dtypes]

  for raw_target in targets:
    tgt, backend, prof = _prepare_prewarm_target(raw_target)
    for op in registry.all_ops():
      for recipe in op.iter_prewarm_recipes(target=tgt, dtypes=norm_dtypes):
        compiled = cache.get_or_compile(
          op,
          param_names=recipe.param_names,
          dtypes_key=recipe.dtypes_key,
          compile_arg_keys=recipe.compile_arg_keys,
          static_content_extra=recipe.static_content_extra,
          backend_kind=tgt,
          target_profile=prof,
          backend=backend,
          count_event=False,
          persist_disk=recipe.persist_disk,
        )
        if compiled is not None:
          warmed_ops.append(f"{op.op_id}:{recipe.label}:{tgt}")
    warmed_targets.append(tgt)

  artifact_count = sum(1 for p in core_dir.rglob("*") if p.is_file())
  return {
    "core_dir": str(core_dir),
    "targets": warmed_targets,
    "core_ops": warmed_ops,
    "artifacts": artifact_count,
  }


__all__ = [
  "CORE_OP_ABI_VER",
  "CompiledCoreOp",
  "CoreOp",
  "CoreOpCache",
  "CoreOpImplicitSpec",
  "CoreOpKey",
  "CoreOpRegistry",
  "PrewarmSpec",
  "clear_core_op_memory_cache",
  "core_group_index",
  "core_mat_all_finite",
  "core_online_lse",
  "core_op",
  "core_radix_argsort",
  "core_segmented_sum",
  "get_core_op_cache",
  "get_core_op_registry",
  "get_core_op_stats",
  "prewarm_core",
  "record_core_op_event",
  "reset_core_op_stats",
]
