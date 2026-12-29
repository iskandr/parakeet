"""High-level data-parallel ``@core_op`` library, Tier-1 cache, and ``prewarm_core()``."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np

from ..backends import runtime_c, toolchain
from ..config import config
from ..ndtypes import Int64, from_dtype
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
  CoreOpKey,
  CoreOpRegistry,
  clear_core_op_memory_cache,
  core_op,
  get_core_op_cache,
  get_core_op_registry,
  get_core_op_stats,
  record_core_op_event,
  reset_core_op_stats,
)

_DEFAULT_PREWARM_DTYPES = (np.float32, np.float64, np.int64)


def prewarm_core(
  targets: Sequence[str] = ("cpu",),
  *,
  dtypes: Sequence[type | np.dtype] = _DEFAULT_PREWARM_DTYPES,
) -> dict[str, object]:
  """Pre-populate ``PARAKEET_CACHE_DIR/core/`` with runtime support, PCH, and Tier-1 ``@core_op`` binaries.

  Useful during container or CI image builds so cold user processes hit cached
  core runtimes, precompiled headers, support objects, and outlined ``@core_op``
  binaries immediately.

  Parameters
  ----------
  targets : sequence of str, default ``("cpu",)``
      Target families to prewarm (``"cpu"``, ``"cuda"``, ``"metal"``).
  dtypes : sequence of dtype, default ``(np.float32, np.float64, np.int64)``
      Element dtypes to prewarm for the built-in Tier-1 outlined ``@core_op``s.
  """
  from ..api import get_backend
  from ..frontend import signature as sig
  from ..prims import add as prim_add

  core_dir = toolchain.core_cache_dir()
  warmed_targets: list[str] = []
  warmed_ops: list[str] = []
  cache = get_core_op_cache()
  norm_dtypes = [from_dtype(np.dtype(dt)) for dt in dtypes]

  for raw_target in targets:
    tgt = str(raw_target).strip().lower()
    if tgt in ("cpu", "c", "multicore", "threads", "openmp", "gcd"):
      tc = toolchain.get_toolchain()
      # 1. Threading runtime library (core/parakeet_rt_*).
      toolchain.best_thread_runtime()
      # 2. Unified PCH + -O3 support objects (pool.o, gemm.o, linalg.o).
      toolchain._module_support(tc, runtime_c.PRELUDE, uses_gemm=True, uses_linalg=True)
      if config.opt_level > 0 and tc.kind in ("gcc", "clang"):
        tc0 = toolchain._toolchain(config.cc, 0, config.fast_math, tuple(config.cflags))
        toolchain._get_prelude_pch(tc0, "#define PARAKEET_WORKER_UNIT\n" + runtime_c.PRELUDE)
      # 3. Tier-1 outlined @core_ops for CPU.
      backend = get_backend("multicore")
      prof = TargetProfile.for_device(None, config.tile_bytes)
      for elt in norm_dtypes:
        # core_radix_argsort (1-D)
        cache.get_or_compile(
          core_radix_argsort,
          param_names=("x",),
          dtypes_key=(("a", elt.name, 1),),
          compile_arg_keys=(("a", elt, 1, ("S",), (False,)),),
          static_content_extra="",
          backend_kind="cpu",
          target_profile=prof,
          backend=backend,
          count_event=False,
        )
        warmed_ops.append(f"radix_argsort:{elt.name}:cpu")
        # core_mat_all_finite (2-D)
        cache.get_or_compile(
          core_mat_all_finite,
          param_names=("a",),
          dtypes_key=(("a", elt.name, 2),),
          compile_arg_keys=(("a", elt, 2, ("S",), (False, False)),),
          static_content_extra="",
          backend_kind="cpu",
          target_profile=prof,
          backend=backend,
          count_event=False,
        )
        warmed_ops.append(f"mat_all_finite:{elt.name}:cpu")
        # core_group_index (1-D)
        cache.get_or_compile(
          core_group_index,
          param_names=("keys",),
          dtypes_key=(("a", elt.name, 1),),
          compile_arg_keys=(("a", elt, 1, ("S",), (False,)),),
          static_content_extra="",
          backend_kind="cpu",
          target_profile=prof,
          backend=backend,
          count_event=False,
        )
        warmed_ops.append(f"group_index:{elt.name}:cpu")
        # core_segmented_sum (1-D values + 1-D int64 offsets)
        from .registry import _callable_source_sha

        add_sha = _callable_source_sha(prim_add)
        cache.get_or_compile(
          core_segmented_sum,
          param_names=("values", "offsets", "op", "init"),
          dtypes_key=(("a", elt.name, 1), ("a", "int64", 1), ("fn", add_sha), ("none",)),
          compile_arg_keys=(
            ("a", elt, 1, ("S",), (False,)),
            ("a", Int64, 1, ("S",), (False,)),
            sig.classify(prim_add, []),
            ("n",),
          ),
          static_content_extra=f"fn:{add_sha}|none",
          backend_kind="cpu",
          target_profile=prof,
          backend=backend,
          count_event=False,
        )
        warmed_ops.append(f"segmented_sum:{elt.name}:cpu")
      warmed_targets.append("cpu")
    elif tgt == "cuda":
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
      for elt in norm_dtypes:
        cache.get_or_compile(
          core_radix_argsort,
          param_names=("x",),
          dtypes_key=(("a", elt.name, 1),),
          compile_arg_keys=(("a", elt, 1, ("S",), (False,)),),
          static_content_extra="",
          backend_kind="cuda",
          target_profile=prof,
          backend=backend,
          count_event=False,
        )
        warmed_ops.append(f"radix_argsort:{elt.name}:cuda")
        cache.get_or_compile(
          core_mat_all_finite,
          param_names=("a",),
          dtypes_key=(("a", elt.name, 2),),
          compile_arg_keys=(("a", elt, 2, ("S",), (False, False)),),
          static_content_extra="",
          backend_kind="cuda",
          target_profile=prof,
          backend=backend,
          count_event=False,
        )
        warmed_ops.append(f"mat_all_finite:{elt.name}:cuda")
      warmed_targets.append("cuda")
    elif tgt == "metal":
      backend = get_backend("metal")
      dev = backend.device()
      prof = TargetProfile.for_device("metal", config.tile_bytes, device=dev)
      for elt in norm_dtypes:
        cache.get_or_compile(
          core_mat_all_finite,
          param_names=("a",),
          dtypes_key=(("a", elt.name, 2),),
          compile_arg_keys=(("a", elt, 2, ("S",), (False, False)),),
          static_content_extra="",
          backend_kind="metal",
          target_profile=prof,
          backend=backend,
          count_event=False,
        )
        warmed_ops.append(f"mat_all_finite:{elt.name}:metal")
      warmed_targets.append("metal")
    else:
      raise ValueError(f"unsupported prewarm_core target {raw_target!r}; expected 'cpu', 'cuda', or 'metal'")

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
  "CoreOpKey",
  "CoreOpRegistry",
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
