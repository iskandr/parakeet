"""Thin stateless Apple Metal Shading Language emitter over verified :mod:`kernel_ir` (#761).

Reuses the shared C-family :func:`~parakeet.backends.kernel_emit_cuda.emit_cfamily_stmt`
printer under ``dialect="metal"`` so CUDA and Metal lowerings share one verified
:class:`~parakeet.backends.kernel_ir.KernelFn` representation.
"""

from __future__ import annotations

from ..syntax import ir
from .cfamily import CFamilyEmitter
from .device import KernelPlan
from .kernel_emit_cuda import emit_cfamily_stmt
from .kernel_ir import BufferArg, EpochBarrierArg, KernelFn, ScalarArg
from .kernel_verify import verify_kernel_ir


def emit_metal_kernel(
  fn: KernelFn,
  em: CFamilyEmitter,
  prelude: str,
  *,
  verify: bool = True,
) -> str:
  """Verify ``fn`` via :func:`verify_kernel_ir` and print Apple Metal Shading Language source."""
  if verify:
    verify_kernel_ir(fn)

  scalar_args = [
    p for p in fn.params if isinstance(p, ScalarArg) and p.name not in ("parakeet_total", "parakeet_csize")
  ]
  buf_args = [p for p in fn.params if isinstance(p, BufferArg)]
  epoch_params = {p.name: p for p in fn.params if isinstance(p, EpochBarrierArg)}

  lines: list[str] = [prelude, "struct parakeet_args {", "  long total;", "  long csize;"]
  for p in scalar_args:
    lines.append(f"  {em.ctype(p.scalar_type)} {p.name};")
  lines.append("};")

  params = [
    "constant parakeet_args& parakeet_a [[buffer(0)]]",
    "device atomic_int* parakeet_flag [[buffer(1)]]",
    "device long* parakeet_info [[buffer(2)]]",
  ]
  for k, b in enumerate(buf_args):
    params.append(f"device {em.ctype(b.elt_type)}* {b.emitted_name} [[buffer({k + 3})]]")
  params.extend(
    (
      "uint3 parakeet_tgp [[threadgroup_position_in_grid]]",
      "uint parakeet_lane [[thread_index_in_simdgroup]]",
      "uint parakeet_wid [[simdgroup_index_in_threadgroup]]",
    )
  )
  lines.append(f"kernel void {fn.name}(" + ",\n    ".join(params) + ") {")
  for p in scalar_args:
    lines.append(f"  const {em.ctype(p.scalar_type)} {p.name} = parakeet_a.{p.name};")

  for decl in fn.local_decls:
    emit_cfamily_stmt(decl, em, lines, 1, epoch_params, dialect="metal")

  for st in fn.body:
    emit_cfamily_stmt(st, em, lines, 1, epoch_params, dialect="metal")

  lines.append("}")
  return "\n".join(lines)


def emit_metal_kernel_plan(
  loop: ir.ParLoop,
  fn: KernelFn,
  em: CFamilyEmitter,
  prelude: str,
  *,
  scalars: list[ir.Var],
  bufs: list[ir.Var],
  written: set[int],
  extra: dict | None = None,
  verify: bool = True,
) -> KernelPlan:
  """Verify and emit ``fn`` into a Metal :class:`KernelPlan`."""
  source = emit_metal_kernel(fn, em, prelude, verify=verify)
  return KernelPlan(
    loop=loop,
    source=source,
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written=written,
    extra=dict(extra) if extra else {},
  )


__all__ = [
  "emit_metal_kernel",
  "emit_metal_kernel_plan",
]
