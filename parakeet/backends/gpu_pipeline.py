"""Unified multi-stage circular-buffer GPU software-pipelining code generator.

Provides :class:`RingBufferPlan` and composable prologue / prefetch /
wait-and-advance emitters supporting arbitrary ``S_in >= 2`` stage depth
parameterized by target synchronization mechanism:

* ``"cp_async_group"`` (SM80/SM86/SM89): ``cp.async.commit_group`` +
  ``cp.async.wait_group (S_in - 2)`` (preserving ``parakeet_cp_async_wait()``
  for ``S_in == 2``, ``parakeet_cp_async_wait_1()`` for ``S_in == 3``, and
  ``parakeet_cp_async_wait_n<S_in - 2>()`` for ``S_in >= 4``).
* ``"mbarrier"`` (SM90/SM100 scaffolding): per-stage shared-memory phase
  barriers initialized to ``threads`` with ``cp.async.mbarrier.arrive`` and
  parity-flipping ``mbarrier.try_wait.parity`` (cleanly falling back to
  synchronous simulator semantics under ``PARAKEET_CUDA_SIMULATE=1``).
* ``"bar_sync"`` (SM70/SM75/Metal/fallback): single-stage synchronous loop.

Shared uniformly by CUDA Tensor Core MMA kernels, arbitrary user-defined SIMT
``SharedTilePlan`` contractions, and online-LSE / Cut Cross-Entropy kernels.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class RingBufferPlan:
  """Circular-buffer software pipeline schedule for a GPU reduction loop."""

  in_stages: int
  bk: int
  barrier_kind: str = "cp_async_group"  # "cp_async_group" | "mbarrier" | "bar_sync"
  threads: int = 256
  k_start_expr: str = "0LL"
  k_end_expr: str = "parakeet_K"
  idx_t: str = "long long"
  barrier_stmt: str = "__syncthreads();"
  stage_var: str = "parakeet_stage"
  k_var: str = "parakeet_k0"
  drain_after_loop: bool = False
  warp_specialized: bool = False

  @property
  def is_pipelined(self) -> bool:
    return self.in_stages >= 2 and self.barrier_kind in ("cp_async_group", "mbarrier")

  @property
  def is_warp_specialized(self) -> bool:
    return self.warp_specialized and self.in_stages >= 2 and self.barrier_kind == "mbarrier"

  @property
  def cp_async_wait_group(self) -> int:
    return max(0, self.in_stages - 2)


def mbarrier_smem_bytes(
  in_stages: int,
  *,
  warp_specialized: bool = False,
  acc_stages: int = 1,
  uses_tmem: bool = False,
) -> int:
  """Return 16-byte-aligned SMEM metadata bytes required for ``mbarrier`` arrays."""
  s_in = max(1, int(in_stages))
  n_mbars = (2 * s_in) if warp_specialized else s_in
  if warp_specialized and uses_tmem:
    n_mbars += 2 * max(1, int(acc_stages))
  raw = n_mbars * 8
  return (raw + 15) & ~15


def emit_cp_async_wait_call(wait_n: int) -> str:
  """Return the CUDA helper invocation for ``cp.async.wait_group <wait_n>``."""
  n = max(0, int(wait_n))
  if n == 0:
    return "parakeet_cp_async_wait();"
  if n == 1:
    return "parakeet_cp_async_wait_1();"
  return f"parakeet_cp_async_wait_n<{n}>();"


def emit_ring_buffer_decls(plan: RingBufferPlan, lines: list[str], pad: str = "  ") -> None:
  """Emit shared-memory barrier declarations required by ``plan`` (no-op unless ``mbarrier``)."""
  if plan.is_pipelined and plan.barrier_kind == "mbarrier":
    lines.append(f"{pad}__shared__ unsigned long long parakeet_mbar[{plan.in_stages}];")


def emit_ring_buffer_prologue(
  plan: RingBufferPlan,
  emit_load: Callable[[str, str, str], None],
  lines: list[str],
  pad: str = "    ",
) -> None:
  """Emit the circular-buffer prologue priming stages ``0 .. S_in - 2`` and
  waiting until stage ``0`` is ready for consumption.

  Safe for short reduction extents (``K < S_in * BK``): stages past ``k_end``
  skip memory loads while maintaining the exact commit/arrival count so
  ``wait_group (S_in - 2)`` and ``mbarrier`` parity invariants hold uniformly.
  """
  s_in = plan.in_stages
  bk = plan.bk
  idx_t = plan.idx_t
  if plan.barrier_kind == "mbarrier":
    lines.append(f"{pad}if (parakeet_tid == 0) {{")
    lines.append(f"{pad}  #pragma unroll")
    lines.append(f"{pad}  for (int parakeet_ms = 0; parakeet_ms < {s_in}; ++parakeet_ms) {{")
    lines.append(f"{pad}    parakeet_mbarrier_init(&parakeet_mbar[parakeet_ms], {plan.threads}u);")
    lines.append(f"{pad}  }}")
    lines.append(f"{pad}}}")
    lines.append(f"{pad}{plan.barrier_stmt}")
    lines.append(f"{pad}{{")
    emit_load("0", plan.k_start_expr, pad + "  ")
    lines.append(f"{pad}  parakeet_mbarrier_arrive_cp_async(&parakeet_mbar[0]);")
    for s in range(1, s_in - 1):
      lines.append(f"{pad}  const {idx_t} parakeet_k{s} = {plan.k_start_expr} + {s * bk};")
      lines.append(f"{pad}  if (parakeet_k{s} < {plan.k_end_expr}) {{")
      emit_load(str(s), f"parakeet_k{s}", pad + "    ")
      lines.append(f"{pad}  }}")
      lines.append(f"{pad}  parakeet_mbarrier_arrive_cp_async(&parakeet_mbar[{s}]);")
    lines.append(f"{pad}  parakeet_mbarrier_wait(&parakeet_mbar[0], 0u);")
    lines.append(f"{pad}  {plan.barrier_stmt}")
    lines.append(f"{pad}}}")
    lines.append(f"{pad}int {plan.stage_var} = 0;")
    lines.append(f"{pad}unsigned int parakeet_mbar_phase = 0u;")
    return

  # cp.async.commit_group / cp.async.wait_group (S_in - 2).
  # Hardware PTX rule: an empty cp.async.commit_group has 0 pending copies, so
  # committing empty groups and issuing wait_group (S_in - 2) when fewer than
  # (S_in - 1) full K-tiles exist lets wait_group return immediately before
  # Stage 0 completes. Only commit non-empty loads, and drain with wait_group 0
  # whenever the prologue has fewer than (S_in - 1) full tiles.
  wait_call = emit_cp_async_wait_call(plan.cp_async_wait_group)
  lines.append(f"{pad}{{")
  emit_load("0", plan.k_start_expr, pad + "  ")
  lines.append(f"{pad}  parakeet_cp_async_commit();")
  for s in range(1, s_in - 1):
    lines.append(f"{pad}  const {idx_t} parakeet_k{s} = {plan.k_start_expr} + {s * bk};")
    lines.append(f"{pad}  if (parakeet_k{s} < {plan.k_end_expr}) {{")
    emit_load(str(s), f"parakeet_k{s}", pad + "    ")
    lines.append(f"{pad}    parakeet_cp_async_commit();")
    lines.append(f"{pad}  }}")
  if s_in >= 3:
    lines.append(f"{pad}  if ({plan.k_start_expr} + {(s_in - 1) * bk} <= {plan.k_end_expr}) {{")
    lines.append(f"{pad}    {wait_call}")
    lines.append(f"{pad}  }} else {{")
    lines.append(f"{pad}    parakeet_cp_async_wait();")
    lines.append(f"{pad}  }}")
  else:
    lines.append(f"{pad}  {wait_call}")
  lines.append(f"{pad}  {plan.barrier_stmt}")
  lines.append(f"{pad}}}")
  lines.append(f"{pad}int {plan.stage_var} = 0;")


def emit_ring_buffer_prefetch(
  plan: RingBufferPlan,
  emit_load: Callable[[str, str, str], None],
  lines: list[str],
  pad: str = "      ",
) -> None:
  """Emit the in-loop asynchronous prefetch of tile ``k0 + (S_in - 1) * BK``
  into the circular-buffer slot freed at the previous barrier."""
  s_in = plan.in_stages
  bk = plan.bk
  idx_t = plan.idx_t
  lines.append(f"{pad}const {idx_t} parakeet_k_pref = {plan.k_var} + {(s_in - 1) * bk};")
  if s_in == 2:
    lines.append(f"{pad}const int parakeet_pref_stage = {plan.stage_var} ^ 1;")
  else:
    lines.append(f"{pad}const int parakeet_pref_stage = ({plan.stage_var} == 0) ? {s_in - 1} : ({plan.stage_var} - 1);")
  if plan.barrier_kind == "mbarrier":
    lines.append(f"{pad}if (parakeet_k_pref < {plan.k_end_expr}) {{")
    emit_load("parakeet_pref_stage", "parakeet_k_pref", pad + "  ")
    lines.append(f"{pad}}}")
    lines.append(f"{pad}parakeet_mbarrier_arrive_cp_async(&parakeet_mbar[parakeet_pref_stage]);")
  else:
    lines.append(f"{pad}if (parakeet_k_pref < {plan.k_end_expr}) {{")
    emit_load("parakeet_pref_stage", "parakeet_k_pref", pad + "  ")
    lines.append(f"{pad}  parakeet_cp_async_commit();")
    lines.append(f"{pad}}}")


def emit_ring_buffer_wait_advance(
  plan: RingBufferPlan,
  lines: list[str],
  pad: str = "      ",
) -> None:
  """Wait for the next circular-buffer stage to arrive and advance ``stage_var``."""
  s_in = plan.in_stages
  bk = plan.bk
  if plan.barrier_kind == "mbarrier":
    if s_in == 2:
      lines.append(f"{pad}const int parakeet_next_stage = {plan.stage_var} ^ 1;")
    else:
      lines.append(
        f"{pad}const int parakeet_next_stage = ({plan.stage_var} == {s_in - 1}) ? 0 : ({plan.stage_var} + 1);"
      )
    lines.append(f"{pad}if (parakeet_next_stage == 0) parakeet_mbar_phase ^= 1u;")
    lines.append(f"{pad}if ({plan.k_var} + {bk} < {plan.k_end_expr}) {{")
    lines.append(f"{pad}  parakeet_mbarrier_wait(&parakeet_mbar[parakeet_next_stage], parakeet_mbar_phase);")
    lines.append(f"{pad}  {plan.barrier_stmt}")
    lines.append(f"{pad}}}")
    lines.append(f"{pad}{plan.stage_var} = parakeet_next_stage;")
    return

  wait_call = emit_cp_async_wait_call(plan.cp_async_wait_group)
  lines.append(f"{pad}if ({plan.k_var} + {bk} < {plan.k_end_expr}) {{")
  if s_in >= 3:
    lines.append(f"{pad}  if ({plan.k_var} + {s_in * bk} <= {plan.k_end_expr}) {{")
    lines.append(f"{pad}    {wait_call}")
    lines.append(f"{pad}  }} else {{")
    lines.append(f"{pad}    parakeet_cp_async_wait();")
    lines.append(f"{pad}  }}")
  else:
    lines.append(f"{pad}  {wait_call}")
  lines.append(f"{pad}  {plan.barrier_stmt}")
  lines.append(f"{pad}}}")
  if s_in == 2:
    lines.append(f"{pad}{plan.stage_var} = parakeet_pref_stage;")
  else:
    lines.append(f"{pad}{plan.stage_var} = ({plan.stage_var} == {s_in - 1}) ? 0 : ({plan.stage_var} + 1);")


def emit_ring_buffer_loop(
  plan: RingBufferPlan,
  emit_load: Callable[[str | None, str, str], None],
  emit_compute: Callable[[str | None, str], None],
  lines: list[str],
  *,
  pad: str = "  ",
  has_async_stage: bool = False,
  single_stage_indexed: bool = False,
) -> None:
  """Emit the complete K-loop using either a multi-stage circular buffer
  (``plan.is_pipelined``) or a clean synchronous single-stage fallback."""
  idx_t = plan.idx_t
  bk = plan.bk
  if plan.is_pipelined:
    lines.append(f"{pad}if ({plan.k_start_expr} < {plan.k_end_expr}) {{")
    emit_ring_buffer_prologue(plan, emit_load, lines, pad + "  ")
    lines.append(
      f"{pad}  for ({idx_t} {plan.k_var} = {plan.k_start_expr}; {plan.k_var} < {plan.k_end_expr}; {plan.k_var} += {bk}) {{"
    )
    emit_ring_buffer_prefetch(plan, emit_load, lines, pad + "    ")
    emit_compute(plan.stage_var, pad + "    ")
    emit_ring_buffer_wait_advance(plan, lines, pad + "    ")
    lines.append(f"{pad}  }}")
    if plan.drain_after_loop:
      if plan.barrier_kind == "cp_async_group":
        if plan.in_stages >= 3:
          lines.append(f"{pad}  parakeet_cp_async_wait();")
        lines.append(f"{pad}  {plan.barrier_stmt}")
      elif plan.barrier_kind == "mbarrier":
        # Drain all (S_in - 1) remaining arrived stages in exact phase order before invalidating mbarriers
        s_in = plan.in_stages
        lines.append(f"{pad}  for (int parakeet_ds = 0; parakeet_ds < {s_in - 1}; ++parakeet_ds) {{")
        lines.append(f"{pad}    parakeet_mbarrier_wait(&parakeet_mbar[{plan.stage_var}], parakeet_mbar_phase);")
        if s_in == 2:
          lines.append(f"{pad}    {plan.stage_var} ^= 1;")
        else:
          lines.append(f"{pad}    {plan.stage_var} = ({plan.stage_var} == {s_in - 1}) ? 0 : ({plan.stage_var} + 1);")
        lines.append(f"{pad}    if ({plan.stage_var} == 0) parakeet_mbar_phase ^= 1u;")
        lines.append(f"{pad}  }}")
        lines.append(f"{pad}  {plan.barrier_stmt}")
        lines.append(f"{pad}  if (parakeet_tid == 0) {{")
        lines.append(f"{pad}    #pragma unroll")
        lines.append(f"{pad}    for (int parakeet_ms = 0; parakeet_ms < {s_in}; ++parakeet_ms) {{")
        lines.append(f"{pad}      parakeet_mbarrier_inval(&parakeet_mbar[parakeet_ms]);")
        lines.append(f"{pad}    }}")
        lines.append(f"{pad}  }}")
        lines.append(f"{pad}  {plan.barrier_stmt}")
    lines.append(f"{pad}}}")
    return

  stg_arg: str | None = "0" if single_stage_indexed else None
  lines.append(
    f"{pad}for ({idx_t} {plan.k_var} = {plan.k_start_expr}; {plan.k_var} < {plan.k_end_expr}; {plan.k_var} += {bk}) {{"
  )
  emit_load(stg_arg, plan.k_var, pad + "  ")
  if has_async_stage:
    lines.append(f"{pad}  parakeet_cp_async_commit();")
    lines.append(f"{pad}  parakeet_cp_async_wait();")
  lines.append(f"{pad}  {plan.barrier_stmt}")
  emit_compute(stg_arg, pad + "  ")
  lines.append(f"{pad}  {plan.barrier_stmt}")
  lines.append(f"{pad}}}")


__all__ = [
  "RingBufferPlan",
  "emit_cp_async_wait_call",
  "emit_ring_buffer_decls",
  "emit_ring_buffer_loop",
  "emit_ring_buffer_prefetch",
  "emit_ring_buffer_prologue",
  "emit_ring_buffer_wait_advance",
  "mbarrier_smem_bytes",
]
