"""Capability-parameterized Hopper (SM90a ``wgmma``) and Blackwell (SM100a
``tcgen05`` + multi-stage TMEM accumulator ring) GPU matrix-unit lowering.

Matrix-unit lowering is strictly a hardware specialization on top of Parakeet's
general :class:`~parakeet.syntax.ir.SharedTilePlan` and
:class:`~parakeet.syntax.ir.MonoidalTilePlan` paths:

* Arbitrary fused prologues (``sin(a) @ cos(b)``, ``relu(a16) @ b16``),
  arbitrary fused epilogues (``tanh(a @ b + bias)``, ``gelu(a @ b) + res``),
  non-multiple-of-tile tail bounds, and arbitrary batch ranks compile cleanly.
* Non-MMA custom semirings and general reductions never enter this module and
  continue through Parakeet's general SIMT block-tiled path unchanged.
* Every emitted SM90a ``wgmma`` and SM100a ``tcgen05`` kernel carries exact
  lane-for-lane simulation fallbacks under ``PARAKEET_CUDA_SIMULATE=1`` /
  ``< sm_90`` / ``< sm_100`` so full end-to-end numerical parity is verified
  in ``SimulatorDriver`` without needing Hopper/Blackwell silicon.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

from ..ndtypes import BFloat16, BufType, Float16, Float32
from ..syntax import ir
from ..target import (
  STATIC_CUDA_SHARED_LIMIT,
  PipelineBudget,
  TargetProfile,
  choose_pipeline_budget,
  choose_tmem_tile_tradeoff,
)
from .cfamily import CFamilyEmitter, Unsupported
from .device import KernelPlan
from .gpu_pipeline import RingBufferPlan, emit_ring_buffer_decls, emit_ring_buffer_loop, mbarrier_smem_bytes
from .gpu_schedule import choose_l2_swizzle_group, emit_c_snake_tile_coords
from .gpu_tma import ClusterPlan, TmaStageOperand, emit_warp_specialized_tma_pipeline, extract_tma_2d_operand_meta

_DESC_SWIZ_TO_TMA = {
  0: "none",
  1: "128B",
  2: "64B",
  3: "32B",
  4: "128B_32B",
}

# ---------------------------------------------------------------------------
# Canonical 64-bit Hopper / Blackwell SMEM Matrix Descriptor Encoding
# (PTX ISA 8.4 / 8.7: bits [0..13] start_addr>>4, [16..29] lbo>>4,
#  [32..45] sbo>>4, [46..48] version, [49..51] base_offset,
#  [61..63] layout_type_: 0=none, 1=128B_32B, 2=128B, 4=64B, 6=32B)
# ---------------------------------------------------------------------------

SMEM_DESC_SWIZZLE_NONE = 0
SMEM_DESC_SWIZZLE_128B = 1
SMEM_DESC_SWIZZLE_64B = 2
SMEM_DESC_SWIZZLE_32B = 3
SMEM_DESC_SWIZZLE_128B_32B = 4

SMEM_DESC_SWIZZLE_MAP: dict[str | int, int] = {
  0: SMEM_DESC_SWIZZLE_NONE,
  1: SMEM_DESC_SWIZZLE_128B,
  2: SMEM_DESC_SWIZZLE_64B,
  3: SMEM_DESC_SWIZZLE_32B,
  4: SMEM_DESC_SWIZZLE_128B_32B,
  "none": SMEM_DESC_SWIZZLE_NONE,
  "NONE": SMEM_DESC_SWIZZLE_NONE,
  "128b": SMEM_DESC_SWIZZLE_128B,
  "128B": SMEM_DESC_SWIZZLE_128B,
  "128b_32b": SMEM_DESC_SWIZZLE_128B_32B,
  "128B_32B": SMEM_DESC_SWIZZLE_128B_32B,
  "64b": SMEM_DESC_SWIZZLE_64B,
  "64B": SMEM_DESC_SWIZZLE_64B,
  "32b": SMEM_DESC_SWIZZLE_32B,
  "32B": SMEM_DESC_SWIZZLE_32B,
}

# Blackwell tcgen05 32-bit instruction descriptor format codes (PTX ISA 8.7)
TCGEN05_DTYPE_F16 = 0
TCGEN05_DTYPE_BF16 = 1
TCGEN05_DTYPE_TF32 = 2
TCGEN05_ACC_F32 = 1

_TCGEN05_DTYPE_CODE: dict[str, int] = {
  "float16": TCGEN05_DTYPE_F16,
  "bfloat16": TCGEN05_DTYPE_BF16,
  "float32": TCGEN05_DTYPE_TF32,
}


def _normalize_smem_desc_swizzle(swizzle_mode: int | str) -> int:
  key = swizzle_mode.strip() if isinstance(swizzle_mode, str) else swizzle_mode
  if key not in SMEM_DESC_SWIZZLE_MAP:
    raise ValueError(f"Unsupported SMEM descriptor swizzle mode: {swizzle_mode!r}")
  return SMEM_DESC_SWIZZLE_MAP[key]


def smem_desc_swizzle_for_tile(fast_bytes: int) -> int:
  """Select the canonical SMEM matrix descriptor swizzle mode for ``fast_bytes``."""
  w = int(fast_bytes)
  if w >= 128 and w % 128 == 0:
    return SMEM_DESC_SWIZZLE_128B
  if w == 64:
    return SMEM_DESC_SWIZZLE_64B
  if w == 32:
    return SMEM_DESC_SWIZZLE_32B
  return SMEM_DESC_SWIZZLE_NONE


def encode_smem_matrix_desc(
  base_addr: int,
  lbo_bytes: int,
  sbo_bytes: int,
  swizzle_mode: int | str = SMEM_DESC_SWIZZLE_NONE,
  *,
  base_offset: int = 0,
  version: int = 0,
) -> int:
  """Encode a canonical 64-bit Hopper/Blackwell SMEM matrix descriptor.

  Bit layout (PTX ISA 8.4 / 8.7):
  * ``[0..13]``:  ``(base_addr >> 4) & 0x3FFF`` (16-byte aligned SMEM address)
  * ``[16..29]``: ``(lbo_bytes >> 4) & 0x3FFF`` (leading-dimension byte offset)
  * ``[32..45]``: ``(sbo_bytes >> 4) & 0x3FFF`` (stride-dimension byte offset)
  * ``[46..48]``: ``version & 0x7`` (0 for Hopper ``wgmma``, 1 for Blackwell ``tcgen05``)
  * ``[49..51]``: ``base_offset & 0x7`` (matrix base offset for swizzled layouts)
  * ``[62..63]``: ``swizzle_mode & 0x3`` (``0=none``, ``1=128B``, ``2=64B``, ``3=32B``)
  """
  addr = int(base_addr)
  lbo = int(lbo_bytes)
  sbo = int(sbo_bytes)
  boff = int(base_offset)
  ver = int(version)
  if addr < 0 or (addr & 15) != 0:
    raise ValueError(f"base_addr must be a non-negative multiple of 16, got {base_addr}")
  if lbo < 0 or (lbo & 15) != 0:
    raise ValueError(f"lbo_bytes must be a non-negative multiple of 16, got {lbo_bytes}")
  if sbo < 0 or (sbo & 15) != 0:
    raise ValueError(f"sbo_bytes must be a non-negative multiple of 16, got {sbo_bytes}")
  if not (0 <= boff <= 7):
    raise ValueError(f"base_offset must be in [0, 7], got {base_offset}")
  if not (0 <= ver <= 7):
    raise ValueError(f"version must be in [0, 7], got {version}")
  swiz = _normalize_smem_desc_swizzle(swizzle_mode)
  swiz_bits = (1 << 61) if swiz == SMEM_DESC_SWIZZLE_128B_32B else ((swiz & 0x3) << 62)
  return (
    ((addr >> 4) & 0x3FFF)
    | (((lbo >> 4) & 0x3FFF) << 16)
    | (((sbo >> 4) & 0x3FFF) << 32)
    | ((ver & 0x7) << 46)
    | ((boff & 0x7) << 49)
    | swiz_bits
  )


@dataclass(frozen=True)
class WgmmaSmemDesc:
  """Canonical 64-bit Hopper/Blackwell SMEM matrix descriptor specification."""

  base_addr: int
  lbo_bytes: int
  sbo_bytes: int
  swizzle_mode: int = SMEM_DESC_SWIZZLE_NONE
  base_offset: int = 0
  version: int = 0

  def encode(self) -> int:
    return encode_smem_matrix_desc(
      self.base_addr,
      self.lbo_bytes,
      self.sbo_bytes,
      self.swizzle_mode,
      base_offset=self.base_offset,
      version=self.version,
    )

  @classmethod
  def decode(cls, desc: int) -> WgmmaSmemDesc:
    d = int(desc)
    lt = (d >> 61) & 0x7
    swiz = SMEM_DESC_SWIZZLE_128B_32B if lt == 1 else ((d >> 62) & 0x3)
    return cls(
      base_addr=(d & 0x3FFF) << 4,
      lbo_bytes=((d >> 16) & 0x3FFF) << 4,
      sbo_bytes=((d >> 32) & 0x3FFF) << 4,
      swizzle_mode=swiz,
      base_offset=(d >> 49) & 0x7,
      version=(d >> 46) & 0x7,
    )


def emit_wgmma_smem_desc_helper() -> str:
  """Return inline CUDA C++ device helpers for 64-bit SMEM matrix descriptors."""
  return r"""__device__ __forceinline__ unsigned int parakeet_smem_ptr_to_u32(const void* ptr) {
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  unsigned int s;
  asm("{\n .reg .u64 smem64;\n cvta.to.shared.u64 smem64, %1;\n cvt.u32.u64 %0, smem64;\n}\n"
      : "=r"(s) : "l"(ptr));
  return s;
#else
  return (unsigned int)((unsigned long long)ptr & 0x3FFFFULL);
#endif
}
__device__ __forceinline__ unsigned long long parakeet_make_smem_desc(
    unsigned int smem_addr,
    unsigned int lbo_bytes,
    unsigned int sbo_bytes,
    unsigned int swizzle_mode,
    unsigned int version = 0u,
    unsigned int base_offset = 0u) {
  unsigned long long d = 0ULL;
  d |= (unsigned long long)((smem_addr >> 4) & 0x3FFFu);
  d |= (unsigned long long)((lbo_bytes >> 4) & 0x3FFFu) << 16;
  d |= (unsigned long long)((sbo_bytes >> 4) & 0x3FFFu) << 32;
  d |= (unsigned long long)(version & 0x7u) << 46;
  d |= (unsigned long long)(base_offset & 0x7u) << 49;
  if (swizzle_mode == 4u) {
    d |= (1ULL << 61);
  } else {
    d |= (unsigned long long)(swizzle_mode & 0x3u) << 62;
  }
  return d;
}"""


def encode_tcgen05_inst_desc(
  m: int,
  n: int,
  mma_dtype: str,
  *,
  a_major: int = 0,
  b_major: int = 0,
) -> int:
  """Encode a Blackwell SM100a 32-bit ``tcgen05.mma`` instruction descriptor.

  Bit fields (PTX ISA 8.7):
  * ``[4..5]``:   D accumulator format (``1 = f32``)
  * ``[7..9]``:   A matrix format (``0 = f16``, ``1 = bf16``, ``2 = tf32``)
  * ``[10..12]``: B matrix format (``0 = f16``, ``1 = bf16``, ``2 = tf32``)
  * ``[15]``:     A majorness (``0 = K-major``, ``1 = MN-major``)
  * ``[16]``:     B majorness (``0 = K-major``, ``1 = MN-major``)
  * ``[17..22]``: ``(N >> 3) & 0x3F``
  * ``[24..28]``: ``(M >> 4) & 0x1F``
  """
  if mma_dtype not in _TCGEN05_DTYPE_CODE:
    raise ValueError(f"Unsupported tcgen05 dtype: {mma_dtype!r}")
  if m <= 0 or m % 16 != 0 or n <= 0 or n % 8 != 0:
    raise ValueError(f"Invalid tcgen05 MMA shape ({m}, {n})")
  dt = _TCGEN05_DTYPE_CODE[mma_dtype]
  return (
    (TCGEN05_ACC_F32 << 4)
    | (dt << 7)
    | (dt << 10)
    | ((int(a_major) & 1) << 15)
    | ((int(b_major) & 1) << 16)
    | (((n >> 3) & 0x3F) << 17)
    | (((m >> 4) & 0x1F) << 24)
  )


# ---------------------------------------------------------------------------
# Architecture Dispatch Predicate
# ---------------------------------------------------------------------------


def cuda_modern_mma_mode(allow_modern_mma: bool | None = None) -> str:
  """Return the active CUDA matrix-unit policy: ``"on"``, ``"off"``, or ``"auto"``.

  * Explicit ``allow_modern_mma=True/False`` or ``PARAKEET_CUDA_MODERN_MMA=1/0``
    overrides the hardware-driven selector for targeted testing/benchmarking.
  * Default ``"auto"`` delegates to :func:`select_cuda_matrix_unit_backend`,
    which uses :class:`TargetProfile` capabilities and problem geometry so user
    code never needs architecture-specific flags.
  """
  if allow_modern_mma is True:
    return "on"
  if allow_modern_mma is False:
    return "off"
  raw = os.environ.get("PARAKEET_CUDA_MODERN_MMA", "").strip().lower()
  if raw in ("1", "true", "yes", "on"):
    return "on"
  if raw in ("0", "false", "no", "off"):
    return "off"
  return "auto"


def modern_mma_enabled(allow_modern_mma: bool | None = None) -> bool:
  """Return whether Hopper ``wgmma`` / Blackwell ``tcgen05`` is explicitly forced."""
  return cuda_modern_mma_mode(allow_modern_mma) == "on"


def select_modern_mma_kind(profile: TargetProfile | None, mma_dtype: str) -> str | None:
  """Return ``"tcgen05"`` (SM100a), ``"wgmma"`` (SM90a), or ``None`` for ``profile``."""
  if profile is None or profile.kind != "cuda":
    return None
  if profile.compute_capability < (9, 0) or not profile.supports_arch_accelerated():
    return None
  if not profile.matrix_units:
    return None
  if profile.tmem_columns > 0 and any(
    mu.kind == "tcgen05" and mma_dtype in mu.input_dtypes for mu in profile.matrix_units
  ):
    return "tcgen05"
  if any(mu.kind == "wgmma" and mma_dtype in mu.input_dtypes for mu in profile.matrix_units):
    return "wgmma"
  return None


def select_cuda_matrix_unit_backend(
  profile: TargetProfile | None,
  mma_dtype: str,
  *,
  m_hi: int | None = None,
  n_hi: int | None = None,
  k_hi: int | None = None,
  batch_hi: int = 1,
  allow_modern_mma: bool | None = None,
  workload: str = "gemm",
) -> str | None:
  """Unified hardware-parameterized selector returning ``"tcgen05"``, ``"wgmma"``,
  or ``None`` (use the ``TargetProfile``-parameterized ``mma.sync``/``wmma``
  pipeline with analytic ring buffers, Split-K, L2 swizzle, persistent CTA,
  and ``stmatrix``/TMA epilogues).

  Real-silicon B200 (``sm_100a``) and H100 (``sm_90a``) measurements established
  that our warp-specialized TMA + multi-slab 128B (16B-atomic FP16/BF16 and
  32B-atomic SM100a TF32 ``SWIZZLE_128B_BASE32B``) + Lock-Free Split-K + hardware
  RTNE TF32 pipelines match cuBLASLt/``mma.sync`` TF32 rounding parity to 3
  significant digits (``6.61e-5`` vs ``6.61e-5``/``6.62e-5`` at ``K=8192``) while
  delivering 1.66x-4.52x speedups on B200 ``tcgen05`` and 1.33x-2.47x speedups on
  H100 ``wgmma`` whenever WS-TMA is active (FP16/BF16 NN/NT/TN and TF32 NT/Split-K).

  * In ``"auto"`` mode, both Blackwell SM100a (``tcgen05``) and Hopper SM90a
    (``wgmma``) automatically dispatch GEMM contractions (``workload == "gemm"``)
    with tile-friendly bounds (``m >= 64, n >= 64, k >= 32`` or dynamic);
    ``tiled_gpu`` additionally requires ``uses_tma=True`` in ``"auto"`` mode so
    Hopper TF32 NN/TN (which lack MN-major SMEM support in hardware) and non-TMA
    prologues fall through cleanly to ``mma.sync``.
  * FlashAttention (``workload == "flash"``) and tiny shapes stay on ``mma.sync``.
  """
  mode = cuda_modern_mma_mode(allow_modern_mma)
  if mode == "off":
    return None
  kind = select_modern_mma_kind(profile, mma_dtype)
  if kind is None:
    return None
  if mode == "on":
    return kind
  # Auto policy: promote verified Hopper wgmma and Blackwell tcgen05 on GEMMs
  # (gated on uses_tma=True in tiled_gpu); keep FlashAttention and tiny shapes on mma.sync.
  _ = batch_hi
  if kind in ("tcgen05", "wgmma") and workload == "gemm":
    if (m_hi is None or m_hi >= 64) and (n_hi is None or n_hi >= 64) and (k_hi is None or k_hi >= 32):
      return kind
  return None


def _plan_dim_bounds(plan: ir.SharedTilePlan) -> tuple[int | None, int | None, int | None]:
  m_hi = int(plan.shape[-2].value) if isinstance(plan.shape[-2], ir.Const) else None
  n_hi = int(plan.shape[-1].value) if isinstance(plan.shape[-1], ir.Const) else None
  k_hi = int(plan.reduce.shape[0].value) if isinstance(plan.reduce.shape[0], ir.Const) else None
  if plan.dim_hints is not None:
    mh, nh, kh = plan.dim_hints
    if m_hi is None and mh.hi is not None:
      m_hi = mh.hi
    if n_hi is None and nh.hi is not None:
      n_hi = nh.hi
    if k_hi is None and kh.hi is not None:
      k_hi = kh.hi
  return m_hi, n_hi, k_hi


def _modern_mma_smem_swiz(fast_dim: int, elem_bytes: int) -> tuple[int, int, int, int, int]:
  """Single source of truth mapping ``(fast_dim, elem_bytes)`` to
  ``(swiz_col_mode, stride_elems, lbo_bytes, sbo_bytes, swiz_desc_mode)``.

  Guarantees that the CUDA SMEM writer's XOR formula (``_swizzle_col_expr``)
  and the 64-bit Hopper/Blackwell SMEM matrix descriptor encode the exact same
  CuTe ``Swizzle<B, 4, 3>`` layout (32B, 64B, or 128B slabs).
  """
  fast_bytes = int(fast_dim) * int(elem_bytes)
  is_half = int(elem_bytes) == 2
  if fast_bytes == 128:
    return (64 if is_half else 128), int(fast_dim), 16, 8 * 128, SMEM_DESC_SWIZZLE_128B
  if fast_bytes == 64:
    return (32 if is_half else 644), int(fast_dim), 16, 8 * 64, SMEM_DESC_SWIZZLE_64B
  if fast_bytes == 32:
    return (322 if is_half else 324), int(fast_dim), 16, 8 * 32, SMEM_DESC_SWIZZLE_32B
  raise ValueError(
    f"Modern MMA SMEM tile fast dimension must be 32, 64, or 128 bytes (got {fast_dim} x {elem_bytes}B = {fast_bytes}B)"
  )


def _modern_mma_smem_layout(
  slow_dim: int,
  fast_dim: int,
  elem_bytes: int,
  *,
  atom_32b: bool = False,
) -> tuple[int, int, int, int, int, int, int]:
  """Map ``(slow_dim, fast_dim, elem_bytes)`` to canonical single- or multi-slab
  Hopper/Blackwell SMEM swizzle parameters:
  ``(swiz_col_mode, slab_fast, n_slabs, slab_elems, lbo_bytes, sbo_bytes, swiz_desc_mode)``.

  * Single-slab tiles (``fast_dim * elem_bytes in (32, 64, 128)``) return ``n_slabs == 1``
    with ``lbo_bytes == 16``.
  * Wide MN-major tiles (``fast_dim * elem_bytes > 128`` and a multiple of ``128`` bytes,
    e.g. ``BN=128`` FP16/BF16 = 2 slabs of 64 elements or ``BN=128`` TF32 = 4 slabs of 32
    elements) decompose into ``n_slabs`` contiguous 128B-swizzled slabs of
    ``(slow_dim, 128 // elem_bytes)`` with ``lbo_bytes = slow_dim * 128`` and
    ``sbo_bytes = 8 * 128 = 1024``, matching TMA 128B box width.
  * When ``atom_32b=True`` (required by Blackwell SM100a ``tcgen05.mma.kind::tf32``
    for transposed 32-bit MN-major operands), selects 32B-atomic 128B swizzling
    (``SWIZZLE_128B_BASE32B`` / ``CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B``, CuTe
    ``Swizzle<2, 5, 2>`` = ``col ^ ((row & 3) << 3)``).
  """
  fast_bytes = int(fast_dim) * int(elem_bytes)
  if atom_32b:
    if int(elem_bytes) != 4 or fast_bytes < 128 or (fast_bytes % 128) != 0:
      raise ValueError(
        f"32B-atomic 128B swizzle requires 4-byte elements and fast_bytes % 128 == 0, "
        f"got {fast_dim} x {elem_bytes}B = {fast_bytes}B"
      )
    slab_fast = 32
    n_slabs = int(fast_dim) // slab_fast
    slab_elems = int(slow_dim) * slab_fast
    # Blackwell SM100a SWIZZLE_128B_BASE32B (Layout_MN_SW128_32B_Atom_Bits: Shape<128B, 4>):
    # 4-row swizzle period -> SBO = 4 * 128 = 512 bytes; LBO = slow_dim * 128 (always >= 512B aligned).
    return 12832, slab_fast, n_slabs, slab_elems, int(slow_dim) * 128, 4 * 128, SMEM_DESC_SWIZZLE_128B_32B
  if fast_bytes in (32, 64, 128):
    swiz_col, stride, lbo, sbo, swiz_desc = _modern_mma_smem_swiz(fast_dim, elem_bytes)
    return swiz_col, stride, 1, int(slow_dim) * stride, lbo, sbo, swiz_desc
  if fast_bytes > 128 and (fast_bytes % 128) == 0:
    slab_fast = 128 // int(elem_bytes)
    n_slabs = int(fast_dim) // slab_fast
    slab_elems = int(slow_dim) * slab_fast
    swiz_col = 64 if int(elem_bytes) == 2 else 128
    return swiz_col, slab_fast, n_slabs, slab_elems, int(slow_dim) * 128, 8 * 128, SMEM_DESC_SWIZZLE_128B
  raise ValueError(
    f"Modern MMA SMEM tile fast dimension must be 32, 64, or a multiple of 128 bytes "
    f"(got {fast_dim} x {elem_bytes}B = {fast_bytes}B)"
  )


def _sh_slab_rd_expr(
  name: str,
  stg: str,
  slow_e: str,
  fast_e: str,
  slab_fast: int,
  slab_elems: int,
  n_slabs: int,
  swiz_m: int,
  flat_sz: int | None,
) -> str:
  from .tiled_gpu import _swizzle_col_expr

  if n_slabs == 1:
    c_idx = _swizzle_col_expr(slow_e, fast_e, swiz_m)
    if flat_sz is not None:
      return f"{name}[({stg}) * {flat_sz} + ({slow_e}) * {slab_fast} + {c_idx}]"
    return f"{name}[{stg}][({slow_e}) * {slab_fast} + {c_idx}]"
  slab_shift = slab_fast.bit_length() - 1
  slab_mask = slab_fast - 1
  rem_e = f"(({fast_e}) & {slab_mask})"
  slab_e = f"(({fast_e}) >> {slab_shift})"
  c_idx = _swizzle_col_expr(slow_e, rem_e, swiz_m)
  if flat_sz is not None:
    return f"{name}[({stg}) * {flat_sz} + ({slab_e}) * {slab_elems} + ({slow_e}) * {slab_fast} + {c_idx}]"
  return f"{name}[{stg}][({slab_e}) * {slab_elems} + ({slow_e}) * {slab_fast} + {c_idx}]"


def _analyze_modern_epilogue(
  plan: ir.SharedTilePlan,
  fold: ir.Fold,
  init_val: float,
  bufs: list[ir.Var],
  ep_full: bool,
):
  """Analyze Split-K eligibility and vectorized epilogue modes (pure FP32 ``float2``,
  fused FP32 ``float2``, packed FP16/BF16 ``uint32_t``, or piecewise Split-K)."""
  from .tiled_gpu import (
    _collect_epilogue_before,
    _collect_safe_local_defs,
    _expr_has_unit_stride_in,
    _match_lowp_unit_stride_epilogue,
    _match_piecewise_pure_store_epilogue,
    _match_pure_store_epilogue,
    _split_k_output_mask,
  )

  epilogue_before = _collect_epilogue_before(plan.before, plan.after)
  epilogue_stmts = epilogue_before + plan.after
  i_var, j_var = plan.index[-2], plan.index[-1]
  pure_ep = _match_pure_store_epilogue(plan, fold) if init_val == 0.0 else None
  piecewise_ep = _match_piecewise_pure_store_epilogue(plan, fold) if (init_val == 0.0 and pure_ep is None) else None
  split_k_out_buf = -1
  split_k_out_mask = 0
  if pure_ep is not None:
    out_uid = pure_ep[1].buf.uid
    for b_i, bv in enumerate(bufs):
      if bv.uid == out_uid:
        split_k_out_buf = b_i
        break
  elif piecewise_ep is not None:
    split_k_out_mask = _split_k_output_mask(bufs, piecewise_ep[2])
    if split_k_out_mask:
      split_k_out_buf = -2
  split_k_enabled = split_k_out_buf >= 0 or split_k_out_buf == -2

  can_vec2_f32 = (
    ep_full
    and pure_ep is not None
    and len(pure_ep[0]) == 0
    and pure_ep[1].buf.type.elt == Float32
    and isinstance(pure_ep[1].value, ir.Var)
    and pure_ep[1].value.uid == fold.result.uid
    and _expr_has_unit_stride_in(pure_ep[1].index, j_var, forbidden_uids={fold.result.uid})
  )
  fused_vec2_f32: tuple[list[ir.Stmt], ir.Store] | None = None
  if ep_full and not can_vec2_f32 and not split_k_enabled:
    non_cmt = [s for s in epilogue_stmts if not isinstance(s, ir.Comment)]
    if (
      non_cmt
      and isinstance(non_cmt[-1], ir.Store)
      and non_cmt[-1].atomic is None
      and non_cmt[-1].atomic_fold is None
      and non_cmt[-1].buf.type.elt == Float32
      and all(isinstance(s, ir.Assign) for s in non_cmt[:-1])
    ):
      st_last = non_cmt[-1]
      reserved = {fold.result.uid, i_var.uid, j_var.uid}
      ldefs, reassigned = _collect_safe_local_defs(non_cmt[:-1], reserved)
      reads_dst = any(
        isinstance(e, ir.Load) and e.buf.uid == st_last.buf.uid
        for s in non_cmt
        for ex in ir.stmt_exprs(s)
        for e in ir.walk_expr(ex)
      )
      if (
        not reads_dst
        and not (reserved & reassigned)
        and _expr_has_unit_stride_in(st_last.index, j_var, ldefs, forbidden_uids={fold.result.uid} | reassigned)
      ):
        fused_vec2_f32 = (non_cmt[:-1], st_last)

  lowp_ep = (
    _match_lowp_unit_stride_epilogue(epilogue_stmts, fold, i_var, j_var)
    if (ep_full and not can_vec2_f32 and fused_vec2_f32 is None and not split_k_enabled)
    else None
  )
  return (
    epilogue_stmts,
    pure_ep,
    piecewise_ep,
    split_k_out_buf,
    split_k_out_mask,
    split_k_enabled,
    can_vec2_f32,
    fused_vec2_f32,
    lowp_ep,
  )


def _emit_modern_epilogue_pair(
  em: CFamilyEmitter,
  plan: ir.SharedTilePlan,
  fold: ir.Fold,
  epilogue_stmts: list[ir.Stmt],
  skip_ep: set[int],
  *,
  pure_ep,
  piecewise_ep,
  split_k_enabled: bool,
  can_vec2_f32: bool,
  fused_vec2_f32,
  lowp_ep,
  ep_full: bool,
  row_expr: str,
  col_expr: str,
  v0_expr: str,
  v1_expr: str,
  lines: list[str],
  pad: str,
) -> None:
  """Emit a contiguous 2-element epilogue pair ``(row, col)`` and ``(row, col + 1)``
  using 64-bit ``float2`` stores, 32-bit packed FP16/BF16 stores, Lock-Free Split-K
  workspace / atomic writes, or general elementwise IR fallback."""
  from .tiled_gpu import _emit_decl_locals, _emit_piecewise_atomic_if, _emit_store_value_expr

  i_var, j_var = plan.index[-2], plan.index[-1]
  ind = len(pad) // 2

  if can_vec2_f32:
    assert pure_ep is not None
    _, store_ep = pure_ep
    st_buf = em.data(store_ep.buf)
    lines.append(f"{pad}const long long {i_var.name} = {row_expr};")
    lines.append(f"{pad}const long long {j_var.name} = {col_expr};")
    lines.append(f"{pad}const float parakeet_v0 = {v0_expr};")
    lines.append(f"{pad}const float parakeet_v1 = {v1_expr};")
    lines.append(f"{pad}const long long parakeet_ep_off = (long long)({em.expr(store_ep.index)});")
    if split_k_enabled:
      lines.append(f"{pad}if (parakeet_sk_ws_mode) {{")
      lines.append(f"{pad}  float* parakeet_dp = &{st_buf}[parakeet_sk * parakeet_batch_mn + parakeet_ep_off];")
      lines.append(f"{pad}  if ((((unsigned long long)parakeet_dp) & 7ULL) == 0ULL) {{")
      lines.append(f"{pad}    *(float2*)parakeet_dp = make_float2(parakeet_v0, parakeet_v1);")
      lines.append(f"{pad}  }} else {{")
      lines.append(f"{pad}    parakeet_dp[0] = parakeet_v0; parakeet_dp[1] = parakeet_v1;")
      lines.append(f"{pad}  }}")
      lines.append(f"{pad}}} else if (parakeet_split_k > 1) {{")
      lines.append(f"{pad}  atomicAdd(&{st_buf}[parakeet_ep_off], parakeet_v0);")
      lines.append(f"{pad}  atomicAdd(&{st_buf}[parakeet_ep_off + 1], parakeet_v1);")
      lines.append(f"{pad}}} else {{")
      lines.append(f"{pad}  float* parakeet_dp = &{st_buf}[parakeet_ep_off];")
      lines.append(f"{pad}  if ((((unsigned long long)parakeet_dp) & 7ULL) == 0ULL) {{")
      lines.append(f"{pad}    *(float2*)parakeet_dp = make_float2(parakeet_v0, parakeet_v1);")
      lines.append(f"{pad}  }} else {{")
      lines.append(f"{pad}    parakeet_dp[0] = parakeet_v0; parakeet_dp[1] = parakeet_v1;")
      lines.append(f"{pad}  }}")
      lines.append(f"{pad}}}")
    else:
      lines.append(f"{pad}float* parakeet_dp = &{st_buf}[parakeet_ep_off];")
      lines.append(f"{pad}if ((((unsigned long long)parakeet_dp) & 7ULL) == 0ULL) {{")
      lines.append(f"{pad}  *(float2*)parakeet_dp = make_float2(parakeet_v0, parakeet_v1);")
      lines.append(f"{pad}}} else {{")
      lines.append(f"{pad}  parakeet_dp[0] = parakeet_v0; parakeet_dp[1] = parakeet_v1;")
      lines.append(f"{pad}}}")
    return

  if fused_vec2_f32 is not None:
    prefix_ep, store_ep = fused_vec2_f32
    st_buf = em.data(store_ep.buf)
    st_idx = em.expr(store_ep.index)
    st_val = _emit_store_value_expr(em, store_ep)
    lines.append(f"{pad}const long long {i_var.name} = {row_expr};")
    lines.append(f"{pad}const long long parakeet_jb = {col_expr};")
    lines.append(f"{pad}float parakeet_v0, parakeet_v1;")
    lines.append(f"{pad}long long parakeet_ep_off;")
    lines.append(f"{pad}{{")
    lines.append(f"{pad}  const long long {j_var.name} = parakeet_jb;")
    lines.append(f"{pad}  const float {fold.result.name} = {v0_expr};")
    _emit_decl_locals(em, prefix_ep, skip_ep, lines, pad + "  ")
    em.block(prefix_ep, lines, ind + 1)
    lines.append(f"{pad}  parakeet_ep_off = (long long)({st_idx});")
    lines.append(f"{pad}  parakeet_v0 = (float)({st_val});")
    lines.append(f"{pad}}}")
    lines.append(f"{pad}{{")
    lines.append(f"{pad}  const long long {j_var.name} = parakeet_jb + 1;")
    lines.append(f"{pad}  const float {fold.result.name} = {v1_expr};")
    _emit_decl_locals(em, prefix_ep, skip_ep, lines, pad + "  ")
    em.block(prefix_ep, lines, ind + 1)
    lines.append(f"{pad}  parakeet_v1 = (float)({st_val});")
    lines.append(f"{pad}}}")
    lines.append(f"{pad}float* parakeet_dp = &{st_buf}[parakeet_ep_off];")
    lines.append(f"{pad}if ((((unsigned long long)parakeet_dp) & 7ULL) == 0ULL) {{")
    lines.append(f"{pad}  *(float2*)parakeet_dp = make_float2(parakeet_v0, parakeet_v1);")
    lines.append(f"{pad}}} else {{")
    lines.append(f"{pad}  parakeet_dp[0] = parakeet_v0; parakeet_dp[1] = parakeet_v1;")
    lines.append(f"{pad}}}")
    return

  if lowp_ep is not None:
    prefix_ep, _val_prep, _idx_prep, store_ep = lowp_ep
    st_buf = em.data(store_ep.buf)
    st_idx = em.expr(store_ep.index)
    st_val = _emit_store_value_expr(em, store_ep)
    lines.append(f"{pad}const long long {i_var.name} = {row_expr};")
    lines.append(f"{pad}const long long parakeet_jb = {col_expr};")
    lines.append(f"{pad}unsigned short parakeet_h0, parakeet_h1;")
    lines.append(f"{pad}long long parakeet_ep_off;")
    lines.append(f"{pad}{{")
    lines.append(f"{pad}  const long long {j_var.name} = parakeet_jb;")
    lines.append(f"{pad}  const float {fold.result.name} = {v0_expr};")
    _emit_decl_locals(em, prefix_ep, skip_ep, lines, pad + "  ")
    em.block(prefix_ep, lines, ind + 1)
    lines.append(f"{pad}  parakeet_ep_off = (long long)({st_idx});")
    lines.append(f"{pad}  parakeet_h0 = (unsigned short)({st_val});")
    lines.append(f"{pad}}}")
    lines.append(f"{pad}{{")
    lines.append(f"{pad}  const long long {j_var.name} = parakeet_jb + 1;")
    lines.append(f"{pad}  const float {fold.result.name} = {v1_expr};")
    _emit_decl_locals(em, prefix_ep, skip_ep, lines, pad + "  ")
    em.block(prefix_ep, lines, ind + 1)
    lines.append(f"{pad}  parakeet_h1 = (unsigned short)({st_val});")
    lines.append(f"{pad}}}")
    lines.append(f"{pad}unsigned short* parakeet_dp = &{st_buf}[parakeet_ep_off];")
    lines.append(f"{pad}if ((((unsigned long long)parakeet_dp) & 3ULL) == 0ULL) {{")
    lines.append(
      f"{pad}  *(unsigned int*)parakeet_dp = ((unsigned int)parakeet_h0) | (((unsigned int)parakeet_h1) << 16);"
    )
    lines.append(f"{pad}}} else {{")
    lines.append(f"{pad}  parakeet_dp[0] = parakeet_h0; parakeet_dp[1] = parakeet_h1;")
    lines.append(f"{pad}}}")
    return

  # General / partial-tile / piecewise Split-K fallback (arbitrary IR epilogue)
  for pe, val_e in ((0, v0_expr), (1, v1_expr)):
    lines.append(f"{pad}{{")
    ep_p = pad + "  "
    lines.append(f"{ep_p}const long long {i_var.name} = {row_expr};")
    lines.append(f"{ep_p}const long long {j_var.name} = ({col_expr}) + {pe};")
    inner_p = ep_p if ep_full else (ep_p + "  ")
    inner_ind = len(inner_p) // 2
    if not ep_full:
      lines.append(f"{ep_p}if ({i_var.name} < parakeet_M && {j_var.name} < parakeet_N) {{")
    lines.append(f"{inner_p}const float {fold.result.name} = {val_e};")
    if split_k_enabled and pure_ep is not None:
      prefix_ep, store_ep = pure_ep
      _emit_decl_locals(em, epilogue_stmts, skip_ep, lines, inner_p)
      em.block(prefix_ep, lines, inner_ind)
      st_idx = em.expr(store_ep.index)
      st_val = em.expr(store_ep.value)
      lines.append(f"{inner_p}if (parakeet_sk_ws_mode) {{")
      lines.append(f"{inner_p}  {em.data(store_ep.buf)}[parakeet_sk * parakeet_batch_mn + ({st_idx})] = {st_val};")
      lines.append(f"{inner_p}}} else if (parakeet_split_k > 1) {{")
      lines.append(f"{inner_p}  atomicAdd(&{em.data(store_ep.buf)}[{st_idx}], {st_val});")
      lines.append(f"{inner_p}}} else {{")
      lines.append(f"{inner_p}  {em.data(store_ep.buf)}[{st_idx}] = {st_val};")
      lines.append(f"{inner_p}}}")
    elif split_k_enabled and piecewise_ep is not None:
      prefix_ep, root_if, _ = piecewise_ep
      _emit_decl_locals(em, epilogue_stmts, skip_ep, lines, inner_p)
      em.block(prefix_ep, lines, inner_ind)
      lines.append(f"{inner_p}if (parakeet_split_k > 1) {{")
      _emit_piecewise_atomic_if(em, root_if, lines, inner_p + "  ")
      lines.append(f"{inner_p}}} else {{")
      em.block([root_if], lines, inner_ind + 1)
      lines.append(f"{inner_p}}}")
    else:
      _emit_decl_locals(em, epilogue_stmts, skip_ep, lines, inner_p)
      em.block(epilogue_stmts, lines, inner_ind)
    if not ep_full:
      lines.append(f"{ep_p}}}")
    lines.append(f"{pad}}}")


def _smem_desc_stride_bytes(fast_dim: int, stride_elems: int, elem_bytes: int) -> tuple[int, int, int]:
  """Return ``(lbo_bytes, sbo_bytes, swiz_mode)`` for a SMEM matrix descriptor."""
  swiz = smem_desc_swizzle_for_tile(fast_dim * elem_bytes)
  row_bytes = stride_elems * elem_bytes
  if swiz == SMEM_DESC_SWIZZLE_128B:
    return 16, 8 * 128, swiz
  if swiz == SMEM_DESC_SWIZZLE_64B:
    return 16, 8 * 64, swiz
  if swiz == SMEM_DESC_SWIZZLE_32B:
    return 16, 8 * 32, swiz
  return 128, max(16, 8 * row_bytes), SMEM_DESC_SWIZZLE_NONE


# ---------------------------------------------------------------------------
# Hopper SM90a WGMMA Configuration & Kernel Emitter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WgmmaConfig:
  """Hopper SM90a warpgroup MMA tile, instruction shape, and pipeline schedule."""

  bm: int
  bn: int
  bk: int
  wgmma_m: int
  wgmma_n: int
  wgmma_k: int
  num_compute_wgs: int
  mma_dtype: str
  wait_group: int
  swizzle_mode: int
  pipeline: PipelineBudget
  dynamic_smem_bytes: int

  @property
  def wgmma_shape(self) -> tuple[int, int, int]:
    return (self.wgmma_m, self.wgmma_n, self.wgmma_k)

  @property
  def threads(self) -> int:
    return self.num_compute_wgs * 128

  @property
  def acc_regs_per_thread(self) -> int:
    return (self.wgmma_m * self.wgmma_n) // 128


def choose_wgmma_config(
  profile: TargetProfile | None,
  mma_dtype: str = "bfloat16",
  *,
  m_hi: int | None = None,
  n_hi: int | None = None,
  k_hi: int | None = None,
  allow_dynamic_smem: bool = True,
) -> WgmmaConfig | None:
  """Select a Hopper SM90a :class:`WgmmaConfig` from ``profile`` and shape hints.

  Selects valid Hopper warpgroup shapes ``(64, N, 16)`` for FP16/BF16
  (``m64n64k16``, ``m64n128k16``, ``m64n256k16``) and ``(64, N, 8)`` for TF32
  (``m64n64k8``, ``m64n128k8``) sized against ``PipelineBudget``.
  """
  if profile is None or profile.kind != "cuda" or profile.compute_capability < (9, 0):
    return None
  if not any(mu.kind == "wgmma" and mma_dtype in mu.input_dtypes for mu in profile.matrix_units):
    return None

  is_half = mma_dtype in ("float16", "bfloat16")
  elem_bytes = 2 if is_half else 4
  wgmma_m = 64
  wgmma_k = 16 if is_half else 8
  bk_default = 32 if (not is_half or (k_hi is not None and k_hi <= 64)) else 64

  if m_hi is not None and m_hi <= 64:
    if n_hi is not None and n_hi <= 64:
      bm, bn, bk, n_wgs = 64, 64, 32, 1
    elif is_half and n_hi is not None and n_hi >= 256:
      bm, bn, bk, n_wgs = 64, 256, bk_default, 1
    else:
      bm, bn, bk, n_wgs = 64, 128, bk_default, 1
  elif n_hi is not None and n_hi <= 64:
    bm, bn, bk, n_wgs = 128, 64, bk_default, 2
  elif is_half and m_hi is not None and m_hi >= 128 and n_hi is not None and n_hi >= 512 and n_hi >= 2 * m_hi:
    bm, bn, bk, n_wgs = 128, 256, bk_default, 2
  else:
    bm, bn, bk, n_wgs = 128, 128, bk_default, 2

  wgmma_n = bn
  eff_smem = profile.effective_shared_mem_bytes(optin=allow_dynamic_smem)
  if eff_smem <= 0:
    eff_smem = STATIC_CUDA_SHARED_LIMIT
  mbar_meta = max(1024, mbarrier_smem_bytes(7, warp_specialized=True) + 16)

  in_stage_bytes = (bm * bk + bn * bk) * elem_bytes
  min_bk = 32 if is_half else 16
  while eff_smem < mbar_meta + 2 * in_stage_bytes and bk > min_bk:
    bk = max(min_bk, bk // 2)
    in_stage_bytes = (bm * bk + bn * bk) * elem_bytes

  k_tiles_hint = max(1, (k_hi + bk - 1) // bk) if (k_hi is not None and k_hi > 0) else None
  target_ctas = 1 if (bm * bn >= 128 * 128 or n_wgs >= 2) else 2

  budget = choose_pipeline_budget(
    profile,
    in_stage_bytes,
    meta_bytes=mbar_meta,
    acc_cols=0,
    k_tiles_hint=k_tiles_hint,
    target_ctas_per_sm=target_ctas,
    allow_dynamic_smem=allow_dynamic_smem,
  )
  raw_ab_bytes = budget.in_stages * in_stage_bytes
  dyn_smem = raw_ab_bytes if budget.use_dynamic_smem else 0
  swiz = smem_desc_swizzle_for_tile(bk * elem_bytes)
  return WgmmaConfig(
    bm=bm,
    bn=bn,
    bk=bk,
    wgmma_m=wgmma_m,
    wgmma_n=wgmma_n,
    wgmma_k=wgmma_k,
    num_compute_wgs=n_wgs,
    mma_dtype=mma_dtype,
    wait_group=0,
    swizzle_mode=swiz,
    pipeline=budget,
    dynamic_smem_bytes=dyn_smem,
  )


def _emit_wgmma_ptx_instruction(
  lines: list[str],
  wgmma_n: int,
  wgmma_k: int,
  mma_dtype: str,
  acc_arr: str,
  desc_a_var: str,
  desc_b_var: str,
  *,
  trans_a: int,
  trans_b: int,
  pad: str,
) -> None:
  """Emit one ``wgmma.mma_async.sync.aligned.m64n{N}k{K}`` inline PTX statement."""
  n_regs = wgmma_n // 2
  ptx_ty = "f16" if mma_dtype == "float16" else ("bf16" if mma_dtype == "bfloat16" else "tf32")
  reg_phs = ", ".join(f"%{i}" for i in range(n_regs))
  out_ops = ", ".join(f'"+f"({acc_arr}[{i}])' for i in range(n_regs))
  da_ph = f"%{n_regs}"
  db_ph = f"%{n_regs + 1}"
  lines.append(
    "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000"
  )
  if mma_dtype in ("float16", "bfloat16"):
    insn = (
      f"wgmma.mma_async.sync.aligned.m64n{wgmma_n}k{wgmma_k}.f32.{ptx_ty}.{ptx_ty} "
      f"{{{reg_phs}}}, {da_ph}, {db_ph}, 1, 1, 1, {trans_a}, {trans_b};\\n"
    )
  else:
    insn = (
      f"wgmma.mma_async.sync.aligned.m64n{wgmma_n}k{wgmma_k}.f32.tf32.tf32 {{{reg_phs}}}, {da_ph}, {db_ph}, 1, 1, 1;\\n"
    )
  lines.append(f'{pad}asm volatile("{insn}"')
  lines.append(f"{pad}  : {out_ops}")
  lines.append(f'{pad}  : "l"({desc_a_var}), "l"({desc_b_var}));')
  lines.append("#endif")


def _emit_common_epilogue_loop(
  em: CFamilyEmitter,
  plan: ir.SharedTilePlan,
  fold: ir.Fold,
  epilogue_stmts: list[ir.Stmt],
  skip_ep: set[int],
  row_expr: str,
  col_expr: str,
  val_expr: str,
  ep_full: bool,
  lines: list[str],
  pad: str,
) -> None:
  from .tiled_gpu import _emit_decl_locals

  i_var, j_var = plan.index[-2], plan.index[-1]
  lines.append(f"{pad}const long long {i_var.name} = {row_expr};")
  lines.append(f"{pad}const long long {j_var.name} = {col_expr};")
  inner_pad = pad if ep_full else (pad + "  ")
  inner_ind = len(inner_pad) // 2
  if not ep_full:
    lines.append(f"{pad}if ({i_var.name} < parakeet_M && {j_var.name} < parakeet_N) {{")
  lines.append(f"{inner_pad}const float {fold.result.name} = {val_expr};")
  _emit_decl_locals(em, epilogue_stmts, skip_ep, lines, inner_pad)
  em.block(epilogue_stmts, lines, inner_ind)
  if not ep_full:
    lines.append(f"{pad}}}")


def _maybe_attach_dense_gemm(
  tiled_info: dict,
  plan: ir.SharedTilePlan,
  fold: ir.Fold,
  init_val: float,
  row_idx: int,
  col_idx: int,
  mma_dtype: str,
  allow_blas: bool,
  em: CFamilyEmitter,
  scalars: list[ir.Var],
  bufs: list[ir.Var],
  a_unit,
  b_unit,
  profile: TargetProfile | None,
) -> None:
  from .tiled_gpu import _match_pure_store_epilogue

  if not (allow_blas and mma_dtype == "float32" and init_val == 0.0 and not em.errors and not plan.pre_checks):
    return
  pure_ep = _match_pure_store_epilogue(plan, fold)
  if pure_ep is None or len(plan.index) > 8 or not a_unit or not b_unit:
    return
  from .dense_layout import matrix_layout
  from .vendor_libs import VendorCandidate, VendorLibRegistry, VendorOpKind

  st_row = plan.stages[row_idx]
  st_col = plan.stages[col_idx]
  preparations, output = pure_ep
  layouts = [
    matrix_layout(indices, address, assigns, scalars)
    for indices, address, assigns in (
      ((*plan.index[:-2], *st_row.index), a_unit[2], a_unit[1]),
      ((*plan.index[:-2], *st_col.index[::-1]), b_unit[2], b_unit[1]),
      (plan.index, output.index, preparations),
    )
  ]
  if not all(layouts):
    return
  m_const = int(plan.shape[-2].value) if isinstance(plan.shape[-2], ir.Const) else None
  n_const = int(plan.shape[-1].value) if isinstance(plan.shape[-1], ir.Const) else None
  k_dim = plan.reduce.shape[0]
  k_const = int(k_dim.value) if isinstance(k_dim, ir.Const) else None
  batch_dims = plan.shape[:-2]
  if not batch_dims:
    batch_const: int | None = 1
  elif all(isinstance(d, ir.Const) for d in batch_dims):
    batch_const = 1
    for d in batch_dims:
      assert isinstance(d, ir.Const)
      batch_const *= int(d.value)
  else:
    batch_const = None
  decision = VendorLibRegistry.default().decide(
    "cuda",
    VendorCandidate(
      kind=VendorOpKind.BATCHED_GEMM if batch_dims else VendorOpKind.GEMM,
      dtype="float32",
      m=m_const,
      n=n_const,
      k=k_const,
      batch=batch_const,
    ),
    profile=profile,
    enabled=allow_blas,
  )
  if decision.use_vendor:
    tiled_info["dense_gemm"] = ([bufs.index(v) for v in (a_unit[0], b_unit[0], output.buf)], layouts)
    tiled_info["gemm_epilogue"] = "none"
    tiled_info["vendor_decision"] = decision


def emit_wgmma_cuda_kernel(
  loop: ir.ParLoop,
  plan: ir.SharedTilePlan,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  row_idx: int,
  col_idx: int,
  fold: ir.Fold,
  init_val: float,
  *,
  profile: TargetProfile,
  mma_dtype: str = "bfloat16",
  max_buffers: int | None = None,
  allow_blas: bool = True,
  warp_specialized: bool = False,
  config: WgmmaConfig | None = None,
) -> KernelPlan:
  """Emit a Hopper SM90a ``wgmma`` CUDA kernel for ``plan`` with exact
  lane-for-lane simulation fallback under ``PARAKEET_CUDA_SIMULATE=1``."""
  from ..transforms.contraction_layout import match_low_precision_stage
  from .tiled_gpu import (
    _emit_cuda_wmma_stage_load,
    _extract_unit_stride_load,
    _plan_tma_cluster_for_shared_tile,
    _plan_types,
    _stage_prefers_dim0_fast,
  )

  m_hi, n_hi, k_hi = _plan_dim_bounds(plan)
  cfg = config or choose_wgmma_config(profile, mma_dtype=mma_dtype, m_hi=m_hi, n_hi=n_hi, k_hi=k_hi)
  if cfg is None:
    raise Unsupported("TargetProfile does not support Hopper wgmma for this dtype")

  is_half = mma_dtype in ("float16", "bfloat16")
  elem_bytes = 2 if is_half else 4
  bm, bn, bk = cfg.bm, cfg.bn, cfg.bk
  threads = cfg.threads
  st_row = plan.stages[row_idx]
  st_col = plan.stages[col_idx]

  # Hopper TF32 wgmma requires K-major SMEM for both A and B; FP16/BF16 supports MN-major
  # via single- or multi-slab 128B swizzle tiles (including BN=128/256 row-major B[K, N]).
  a_col_major = bool(
    is_half
    and _stage_prefers_dim0_fast(st_row)
    and ((bm * elem_bytes) in (32, 64, 128) or (bm * elem_bytes) % 128 == 0)
  )
  b_col_major = bool(
    (not is_half)
    or (not _stage_prefers_dim0_fast(st_col))
    or ((bn * elem_bytes) not in (32, 64, 128) and (bn * elem_bytes) % 128 != 0)
  )

  a_slow, a_fast = (bk, bm) if a_col_major else (bm, bk)
  b_slow, b_fast = (bn, bk) if b_col_major else (bk, bn)
  a_swiz_mode, a_slab_fast, a_n_slabs, a_slab_elems, lbo_a, sbo_a, swiz_desc_a = _modern_mma_smem_layout(
    a_slow, a_fast, elem_bytes
  )
  b_swiz_mode, b_slab_fast, b_n_slabs, b_slab_elems, lbo_b, sbo_b, swiz_desc_b = _modern_mma_smem_layout(
    b_slow, b_fast, elem_bytes
  )
  # Each Hopper warpgroup reads 64 rows of A (= 1 single 128B slab when a_col_major and bm=128).
  wgmma_lbo_a = 16 if (a_col_major and a_n_slabs > 1 and a_slab_fast == 64) else lbo_a
  a_size = a_n_slabs * a_slab_elems
  b_size = b_n_slabs * b_slab_elems

  in_stage_bytes = (a_size + b_size) * elem_bytes
  k_const = int(plan.reduce.shape[0].value) if isinstance(plan.reduce.shape[0], ir.Const) else None
  k_tiles_hint = max(1, (k_const + bk - 1) // bk) if (k_const is not None and k_const > 0) else None
  wgmma_meta_bytes = max(1024, mbarrier_smem_bytes(7, warp_specialized=True) + 16)
  budget = choose_pipeline_budget(
    profile,
    in_stage_bytes,
    meta_bytes=wgmma_meta_bytes,
    acc_cols=0,
    k_tiles_hint=k_tiles_hint,
    target_ctas_per_sm=1 if (bm * bn >= 128 * 128 or cfg.num_compute_wgs >= 2) else 2,
    allow_dynamic_smem=True,
  )
  n_stages = budget.in_stages
  a_total_elems = ((n_stages * a_size * elem_bytes + 1023) // 1024) * (1024 // elem_bytes)
  dynamic_smem_bytes = (a_total_elems + n_stages * b_size) * elem_bytes if budget.use_dynamic_smem else 0

  expected_elt = Float16 if mma_dtype == "float16" else (BFloat16 if mma_dtype == "bfloat16" else Float32)
  a_unit = _extract_unit_stride_load(
    st_row, st_row.index[0] if a_col_major else st_row.index[1], expected_elt=expected_elt
  )
  b_unit = _extract_unit_stride_load(
    st_col, st_col.index[1] if b_col_major else st_col.index[0], expected_elt=expected_elt
  )
  row_low_inner = match_low_precision_stage(st_row) if is_half else None
  col_low_inner = match_low_precision_stage(st_col) if is_half else None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  if max_buffers is not None and len(bufs) > max_buffers:
    raise Unsupported(f"it uses {len(bufs)} arrays (cuda kernels are limited to {max_buffers})")

  m_div_bm = isinstance(plan.shape[-2], ir.Const) and int(plan.shape[-2].value) % bm == 0
  n_div_bn = isinstance(plan.shape[-1], ir.Const) and int(plan.shape[-1].value) % bn == 0
  k_div_bk = isinstance(plan.reduce.shape[0], ir.Const) and int(plan.reduce.shape[0].value) % bk == 0
  if plan.dim_hints is not None:
    mh, nh, kh = plan.dim_hints
    m_div_bm = m_div_bm or mh.divisible_by(bm)
    n_div_bn = n_div_bn or nh.divisible_by(bn)
    k_div_bk = k_div_bk or kh.divisible_by(bk)
  ep_full = m_div_bm and n_div_bn
  (
    epilogue_stmts,
    pure_ep,
    piecewise_ep,
    split_k_out_buf,
    split_k_out_mask,
    split_k_enabled,
    can_vec2_f32,
    fused_vec2_f32,
    lowp_ep,
  ) = _analyze_modern_epilogue(plan, fold, init_val, bufs, ep_full)

  tma_plan = _plan_tma_cluster_for_shared_tile(
    plan,
    profile,
    bm,
    bn,
    threads,
    [
      (st_row, a_unit, a_slab_fast, a_slow, elem_bytes),
      (st_col, b_unit, b_slab_fast, b_slow, elem_bytes),
    ],
    allow_tmem=False,
  )
  ws_tma_ops: tuple[dict, ...] = ()
  use_ws_tma = False
  ws_cluster_eff: ClusterPlan | None = None
  if (
    warp_specialized
    and len(plan.shape) == 2
    and tma_plan is not None
    and tma_plan[2]
    and tma_plan[1].is_specialized
    and a_unit is not None
    and b_unit is not None
  ):
    tma_elem_dtype = "tfloat32" if mma_dtype == "float32" else mma_dtype
    op_a = extract_tma_2d_operand_meta(
      st_row,
      a_unit,
      bufs,
      scalars,
      param_name="parakeet_tmap_a",
      box_fast=a_slab_fast,
      box_slow=a_slow,
      elem_dtype=tma_elem_dtype,
      swizzle_mode=_DESC_SWIZ_TO_TMA.get(swiz_desc_a, "none"),
      d0_fast=a_col_major,
    )
    op_b = extract_tma_2d_operand_meta(
      st_col,
      b_unit,
      bufs,
      scalars,
      param_name="parakeet_tmap_b",
      box_fast=b_slab_fast,
      box_slow=b_slow,
      elem_dtype=tma_elem_dtype,
      swizzle_mode=_DESC_SWIZ_TO_TMA.get(swiz_desc_b, "none"),
      d0_fast=not b_col_major,
    )
    if op_a is not None and op_b is not None:
      use_ws_tma = True
      ws_tma_ops = (op_a, op_b)
      ws_cluster_eff = tma_plan[0]
      # Use multi-CTA cluster multicast only on static known-even large non-Split-K shapes;
      # dynamic, odd, and Split-K shapes use 1-CTA WS-TMA + L2 snake swizzle (faster on B200,
      # zero fallback on odd grids like 384, and compatible with CUDA graph capture/replay).
      if split_k_enabled or m_hi is None or n_hi is None:
        ws_cluster_eff = ClusterPlan(1, 1, 1, uses_dsmem=False, uses_2sm_mma=False)
      else:
        nb_m_hi = (m_hi + bm - 1) // bm
        nb_n_hi = (n_hi + bn - 1) // bn
        if (ws_cluster_eff.cluster_m > 1 and nb_m_hi % ws_cluster_eff.cluster_m != 0) or (
          ws_cluster_eff.cluster_n > 1 and nb_n_hi % ws_cluster_eff.cluster_n != 0
        ):
          ws_cluster_eff = ClusterPlan(1, 1, 1, uses_dsmem=False, uses_2sm_mma=False)

  for t in _plan_types(plan):
    em.ctype(t)
  for v in free:
    em.ctype(v.type.elt if isinstance(v.type, BufType) else v.type)

  lines: list[str] = [prelude]
  params = ["long long parakeet_total", "long long parakeet_csize"]
  params += [f"{em.ctype(v.type)} {v.name}" for v in scalars]
  params += ["int* parakeet_flag", "long long* parakeet_info"]
  params += [f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs]
  if use_ws_tma:
    params += ["const void* parakeet_tmap_a", "const void* parakeet_tmap_b"]
  lines.append('extern "C" __global__ void parakeet_kernel(' + ",\n    ".join(params) + ") {")

  if use_ws_tma and ws_cluster_eff is not None and ws_cluster_eff.is_clustered:
    lines.append(
      "  const long long parakeet_blk = (((long long)blockIdx.z * (long long)gridDim.y + (long long)blockIdx.y) * (long long)gridDim.x) + (long long)blockIdx.x;"
    )
  else:
    lines.append("  const long long parakeet_blk = (long long)blockIdx.x;")
  lines.append("  const long long parakeet_tid = (long long)threadIdx.x;")
  lines.append("  const int parakeet_lane = (int)(parakeet_tid & 31);")
  lines.append("  const int parakeet_grp = parakeet_lane >> 2;")
  lines.append("  const int parakeet_tid4 = parakeet_lane & 3;")
  if use_ws_tma and tma_plan is not None:
    comp_lo = tma_plan[1].compute_warp_range[0]
    lines.append(
      f"  const int parakeet_comp_warp = ((int)(parakeet_tid >> 5) >= {comp_lo}) ? ((int)(parakeet_tid >> 5) - {comp_lo}) : 0;"
    )
  else:
    lines.append("  const int parakeet_comp_warp = (int)(parakeet_tid >> 5);")
  lines.append("  const int parakeet_wg_id = parakeet_comp_warp >> 2;")
  lines.append("  const int parakeet_wg_warp = parakeet_comp_warp & 3;")

  # Shape dimensions, Split-K slicing & arbitrary batch unraveling
  lines.append(f"  const long long parakeet_M = (long long)({em.expr(plan.shape[-2])});")
  lines.append(f"  const long long parakeet_N = (long long)({em.expr(plan.shape[-1])});")
  lines.append(f"  const long long parakeet_K = (long long)({em.expr(plan.reduce.shape[0])});")
  lines.append(f"  const long long parakeet_nb_n = (parakeet_N + {bn - 1}) / {bn};")
  lines.append(f"  const long long parakeet_nb_m = (parakeet_M + {bm - 1}) / {bm};")
  if split_k_enabled:
    lines.append(
      "  const long long parakeet_split_k = parakeet_csize < -1 ? -parakeet_csize : (parakeet_csize > 1 ? parakeet_csize : 1);"
    )
    lines.append("  const int parakeet_sk_ws_mode = (parakeet_csize < -1);")
    lines.append("  const long long parakeet_sk = parakeet_blk % parakeet_split_k;")
    lines.append("  const long long parakeet_tile_blk = parakeet_blk / parakeet_split_k;")
    lines.append(f"  const long long parakeet_k_tiles_tot = (parakeet_K + {bk - 1}) / {bk};")
    lines.append(
      "  const long long parakeet_k_tiles_per_sk = (parakeet_k_tiles_tot + parakeet_split_k - 1) / parakeet_split_k;"
    )
    lines.append(
      f"  const long long parakeet_k_start = (parakeet_split_k > 1) ? (parakeet_sk * parakeet_k_tiles_per_sk * {bk}) : 0LL;"
    )
    lines.append(f"  const long long parakeet_k_end_raw = parakeet_k_start + parakeet_k_tiles_per_sk * {bk};")
    lines.append(
      "  const long long parakeet_k_end = (parakeet_split_k > 1 && parakeet_k_end_raw < parakeet_K) ? parakeet_k_end_raw : parakeet_K;"
    )
    if len(plan.shape) > 2:
      bprod_expr = " * ".join(f"(long long)({em.expr(bd)})" for bd in plan.shape[:-2])
      lines.append(f"  const long long parakeet_batch_prod = {bprod_expr};")
      lines.append("  const long long parakeet_batch_mn = parakeet_batch_prod * parakeet_M * parakeet_N;")
    else:
      lines.append("  const long long parakeet_batch_mn = parakeet_M * parakeet_N;")
    blk_for_tile = "parakeet_tile_blk"
    k_start_e = "parakeet_k_start"
    k_end_e = "parakeet_k_end"
  else:
    blk_for_tile = "parakeet_blk"
    k_start_e = "0LL"
    k_end_e = "parakeet_K"

  wgmma_swizzle_group = choose_l2_swizzle_group(profile, bm, bn, elem_bytes, k_hint=k_const)
  if use_ws_tma and ws_cluster_eff is not None and ws_cluster_eff.is_clustered:
    lines.append(
      f"  const int parakeet_grid_3d = (gridDim.y > 1u || gridDim.z > 1u) && ({'parakeet_split_k == 1' if split_k_enabled else '1'});"
    )
    lines.append(
      f"  const long long parakeet_blk_m = parakeet_grid_3d ? (long long)blockIdx.x : (({blk_for_tile} / parakeet_nb_n) % parakeet_nb_m);"
    )
    lines.append(
      f"  const long long parakeet_blk_n = parakeet_grid_3d ? (long long)blockIdx.y : ({blk_for_tile} % parakeet_nb_n);"
    )
    lines.append(f"  const long long parakeet_rem0 = {blk_for_tile} / parakeet_nb_n;")
    if len(plan.shape) > 2:
      lines.append(
        "  long long parakeet_bflat = parakeet_grid_3d ? (long long)blockIdx.z : (parakeet_rem0 / parakeet_nb_m);"
      )
      batch_dims = plan.shape[:-2]
      batch_vars = plan.index[:-2]
      for b_idx in range(len(batch_dims) - 1, 0, -1):
        d_expr = em.expr(batch_dims[b_idx])
        bv = batch_vars[b_idx]
        lines.append(f"  const long long {bv.name} = parakeet_bflat % (long long)({d_expr});")
        lines.append(f"  parakeet_bflat = parakeet_bflat / (long long)({d_expr});")
      lines.append(f"  const long long {batch_vars[0].name} = parakeet_bflat;")
  else:
    if len(plan.shape) > 2:
      lines.append("  const long long parakeet_mn_tiles = parakeet_nb_m * parakeet_nb_n;")
      lines.append(f"  long long parakeet_bflat = {blk_for_tile} / parakeet_mn_tiles;")
      lines.append(f"  const long long parakeet_tile_in_batch = {blk_for_tile} - parakeet_bflat * parakeet_mn_tiles;")
      emit_c_snake_tile_coords(
        "parakeet_tile_in_batch", "parakeet_nb_m", "parakeet_nb_n", "long long", wgmma_swizzle_group, lines
      )
      batch_dims = plan.shape[:-2]
      batch_vars = plan.index[:-2]
      for b_idx in range(len(batch_dims) - 1, 0, -1):
        d_expr = em.expr(batch_dims[b_idx])
        bv = batch_vars[b_idx]
        lines.append(f"  const long long {bv.name} = parakeet_bflat % (long long)({d_expr});")
        lines.append(f"  parakeet_bflat = parakeet_bflat / (long long)({d_expr});")
      lines.append(f"  const long long {batch_vars[0].name} = parakeet_bflat;")
    else:
      emit_c_snake_tile_coords(blk_for_tile, "parakeet_nb_m", "parakeet_nb_n", "long long", wgmma_swizzle_group, lines)
  lines.append(f"  const long long parakeet_i0 = parakeet_blk_m * {bm};")
  lines.append(f"  const long long parakeet_j0 = parakeet_blk_n * {bn};")

  for chk in plan.pre_checks:
    eid = em.error_id(chk.err)
    cargs = [f"(long long)({em.expr(a)})" for a in chk.args[:4]]
    cargs += ["0LL"] * (4 - len(cargs))
    lines.append(f"  if (!({em.expr(chk.cond)})) {{")
    lines.append("    if (parakeet_M > 0 && parakeet_N > 0 && parakeet_tid == 0) {")
    lines.append(f"      parakeet_fail(parakeet_flag, parakeet_info, {eid}, {', '.join(cargs)});")
    lines.append("    }")
    lines.append("    return;")
    lines.append("  }")

  # Shared memory allocation (1024B aligned so 128B/64B/32B swizzle base_offset == 0)
  use_dyn_smem = dynamic_smem_bytes > 0
  elem_ct = "unsigned short" if is_half else "float"
  if use_dyn_smem:
    lines.append("  PARAKEET_EXTERN_SMEM_ALIGNED(parakeet_dyn_smem, 1024);")
    lines.append(f"  {elem_ct}* parakeet_sh_a = ({elem_ct}*)parakeet_dyn_smem;")
    lines.append(f"  {elem_ct}* parakeet_sh_b = parakeet_sh_a + {a_total_elems};")
  else:
    lines.append(f"  __align__(1024) __shared__ {elem_ct} parakeet_sh_a[{n_stages}][{a_size}];")
    lines.append(f"  __align__(1024) __shared__ {elem_ct} parakeet_sh_b[{n_stages}][{b_size}];")

  rb_plan = RingBufferPlan(
    in_stages=n_stages,
    bk=bk,
    barrier_kind=budget.barrier_kind,
    threads=threads,
    k_start_expr=k_start_e,
    k_end_expr=k_end_e,
    idx_t="long long",
    barrier_stmt="__syncthreads();",
  )
  if not use_ws_tma:
    emit_ring_buffer_decls(rb_plan, lines, "  ")

  # WGMMA register accumulators: acc_regs = wgmma_n // 2 floats per thread
  acc_regs = cfg.acc_regs_per_thread
  n_chunks_8 = cfg.wgmma_n // 8
  init_lit = repr(float(init_val)) + "f"
  lines.append(f"  float parakeet_d[{acc_regs}];")
  lines.append("  #pragma unroll")
  lines.append(
    f"  for (int parakeet_di = 0; parakeet_di < {acc_regs}; ++parakeet_di) parakeet_d[parakeet_di] = {init_lit};"
  )

  a_slow_v, a_fast_v = (st_row.index[1], st_row.index[0]) if a_col_major else (st_row.index[0], st_row.index[1])
  b_slow_v, b_fast_v = (st_col.index[0], st_col.index[1]) if b_col_major else (st_col.index[1], st_col.index[0])
  a_slow_lim, a_fast_lim = ("parakeet_K", "parakeet_M") if a_col_major else ("parakeet_M", "parakeet_K")
  b_slow_lim, b_fast_lim = ("parakeet_N", "parakeet_K") if b_col_major else ("parakeet_K", "parakeet_N")

  a_slow_full = k_div_bk if a_col_major else m_div_bm
  a_fast_full = m_div_bm if a_col_major else k_div_bk
  b_slow_full = n_div_bn if b_col_major else k_div_bk
  b_fast_full = k_div_bk if b_col_major else n_div_bn
  a_aligned_16 = plan.stage_align4[row_idx][0 if a_col_major else 1] if row_idx < len(plan.stage_align4) else False
  b_aligned_16 = plan.stage_align4[col_idx][1 if b_col_major else 0] if col_idx < len(plan.stage_align4) else False
  round_tf32_nonws = not is_half

  a_flat_sz = a_size if use_dyn_smem else None
  b_flat_sz = b_size if use_dyn_smem else None

  def _sh_ptr(name: str, stg: str, off_e: str, flat_sz: int | None) -> str:
    if flat_sz is not None:
      return f"(const void*)&{name}[({stg}) * {flat_sz} + ({off_e})]"
    return f"(const void*)&{name}[{stg}][{off_e}]"

  def _emit_ab_stage(stg_expr: str | None, k_expr: str, pad_s: str) -> None:
    stg_s = stg_expr if stg_expr is not None else "0"
    for a_sl in range(a_n_slabs):
      a_fb = (
        (f"(parakeet_i0 + {a_sl * a_slab_fast})" if a_sl else "parakeet_i0")
        if a_col_major
        else (f"({k_expr} + {a_sl * a_slab_fast})" if a_sl else k_expr)
      )
      _emit_cuda_wmma_stage_load(
        em,
        st_row,
        "parakeet_sh_a",
        stg_s,
        a_slow,
        a_slab_fast,
        a_slab_fast,
        a_slow_v,
        a_fast_v,
        k_expr if a_col_major else "parakeet_i0",
        a_fb,
        a_slow_lim,
        a_fast_lim,
        threads,
        a_unit,
        lines,
        pad_s,
        slow_full=a_slow_full,
        fast_full=a_fast_full,
        aligned_16=a_aligned_16,
        swiz_mode=a_swiz_mode,
        flat_tile_size=a_flat_sz,
        sh_offset=a_sl * a_slab_elems,
        mma_dtype=mma_dtype,
        low_inner=row_low_inner,
        round_tf32=round_tf32_nonws,
      )
    for b_sl in range(b_n_slabs):
      b_fb = (
        (f"({k_expr} + {b_sl * b_slab_fast})" if b_sl else k_expr)
        if b_col_major
        else (f"(parakeet_j0 + {b_sl * b_slab_fast})" if b_sl else "parakeet_j0")
      )
      _emit_cuda_wmma_stage_load(
        em,
        st_col,
        "parakeet_sh_b",
        stg_s,
        b_slow,
        b_slab_fast,
        b_slab_fast,
        b_slow_v,
        b_fast_v,
        "parakeet_j0" if b_col_major else k_expr,
        b_fb,
        b_slow_lim,
        b_fast_lim,
        threads,
        b_unit,
        lines,
        pad_s,
        slow_full=b_slow_full,
        fast_full=b_fast_full,
        aligned_16=b_aligned_16,
        swiz_mode=b_swiz_mode,
        flat_tile_size=b_flat_sz,
        sh_offset=b_sl * b_slab_elems,
        mma_dtype=mma_dtype,
        low_inner=col_low_inner,
        round_tf32=round_tf32_nonws,
      )

  trans_a = 1 if a_col_major else 0
  trans_b = 0 if b_col_major else 1
  unpack_fn = (
    "parakeet_f16_to_f32" if mma_dtype == "float16" else ("parakeet_bf16_to_f32" if mma_dtype == "bfloat16" else "")
  )

  def _unpack(expr_s: str) -> str:
    return f"{unpack_fn}({expr_s})" if unpack_fn else expr_s

  ws_has_mcast_row = bool(use_ws_tma and ws_cluster_eff is not None and ws_cluster_eff.uses_multicast_a)
  ws_has_mcast_col = bool(use_ws_tma and ws_cluster_eff is not None and ws_cluster_eff.uses_multicast_b)

  def _emit_wgmma_empty_arrive(stg_var: str, pad_a: str) -> None:
    lines.append(f"{pad_a}__syncwarp();")
    lines.append(f"{pad_a}if (parakeet_elect_one_sync()) {{")
    lines.append(f"{pad_a}  parakeet_mbarrier_arrive(&ab_empty_mbar[{stg_var}]);")
    if ws_has_mcast_row:
      lines.append(
        f"{pad_a}  if (parakeet_cta_n != 0u) parakeet_mbarrier_arrive_cluster(&ab_empty_mbar[{stg_var}], parakeet_cta_m);"
      )
    if ws_has_mcast_col and ws_cluster_eff is not None:
      lines.append(
        f"{pad_a}  if (parakeet_cta_m != 0u) parakeet_mbarrier_arrive_cluster(&ab_empty_mbar[{stg_var}], parakeet_cta_n * {ws_cluster_eff.cluster_m}u);"
      )
    lines.append(f"{pad_a}}}")

  def _emit_wgmma_compute(stg_expr: str | None, pad_c: str, *, pipelined_ws: bool = False) -> None:
    stg_s = stg_expr if stg_expr is not None else "0"
    lines.append(
      "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000"
    )
    if not pipelined_ws:
      # Generic SMEM writes (from cooperative/prologue stages) must be ordered to the async proxy before wgmma.
      lines.append(f'{pad_c}asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");')
    lines.append(f'{pad_c}asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");')
    lines.append(f"{pad_c}#pragma unroll")
    lines.append(f"{pad_c}for (int parakeet_tk = 0; parakeet_tk < {bk}; parakeet_tk += {cfg.wgmma_k}) {{")
    if a_col_major:
      a_off = (
        f"parakeet_wg_id * {a_slab_elems} + parakeet_tk * {a_slab_fast}"
        if a_n_slabs > 1
        else f"parakeet_tk * {a_slab_fast} + parakeet_wg_id * 64"
      )
    else:
      a_off = f"(parakeet_wg_id * 64) * {a_slab_fast} + parakeet_tk"
    b_off = "parakeet_tk" if b_col_major else f"parakeet_tk * {b_slab_fast}"
    lines.append(
      f"{pad_c}  const unsigned long long parakeet_desc_a = parakeet_make_smem_desc("
      f"parakeet_smem_ptr_to_u32({_sh_ptr('parakeet_sh_a', stg_s, a_off, a_flat_sz)}), "
      f"{wgmma_lbo_a}u, {sbo_a}u, {swiz_desc_a}u, 0u);"
    )
    lines.append(
      f"{pad_c}  const unsigned long long parakeet_desc_b = parakeet_make_smem_desc("
      f"parakeet_smem_ptr_to_u32({_sh_ptr('parakeet_sh_b', stg_s, b_off, b_flat_sz)}), "
      f"{lbo_b}u, {sbo_b}u, {swiz_desc_b}u, 0u);"
    )
    _emit_wgmma_ptx_instruction(
      lines,
      cfg.wgmma_n,
      cfg.wgmma_k,
      mma_dtype,
      "parakeet_d",
      "parakeet_desc_a",
      "parakeet_desc_b",
      trans_a=trans_a,
      trans_b=trans_b,
      pad=pad_c + "  ",
    )
    lines.append(f"{pad_c}}}")
    lines.append(f'{pad_c}asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");')
    if pipelined_ws:
      lines.append(f"{pad_c}if (parakeet_prev_stage >= 0) {{")
      lines.append(f'{pad_c}  asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");')
      lines.append(f"{pad_c}}}")
    else:
      lines.append(f'{pad_c}asm volatile("wgmma.wait_group.sync.aligned {cfg.wait_group};\\n" ::: "memory");')
    lines.append("#else")
    lines.append(f"{pad_c}{{")
    lines.append(f"{pad_c}  const int parakeet_wr0 = parakeet_wg_id * 64 + parakeet_wg_warp * 16 + parakeet_grp;")
    lines.append(f"{pad_c}  const int parakeet_wr1 = parakeet_wr0 + 8;")
    lines.append(f"{pad_c}  for (int parakeet_tk = 0; parakeet_tk < {bk}; ++parakeet_tk) {{")
    a_r0_e = (
      _sh_slab_rd_expr(
        "parakeet_sh_a",
        stg_s,
        "parakeet_tk",
        "parakeet_wr0",
        a_slab_fast,
        a_slab_elems,
        a_n_slabs,
        a_swiz_mode,
        a_flat_sz,
      )
      if a_col_major
      else _sh_slab_rd_expr(
        "parakeet_sh_a",
        stg_s,
        "parakeet_wr0",
        "parakeet_tk",
        a_slab_fast,
        a_slab_elems,
        a_n_slabs,
        a_swiz_mode,
        a_flat_sz,
      )
    )
    a_r1_e = (
      _sh_slab_rd_expr(
        "parakeet_sh_a",
        stg_s,
        "parakeet_tk",
        "parakeet_wr1",
        a_slab_fast,
        a_slab_elems,
        a_n_slabs,
        a_swiz_mode,
        a_flat_sz,
      )
      if a_col_major
      else _sh_slab_rd_expr(
        "parakeet_sh_a",
        stg_s,
        "parakeet_wr1",
        "parakeet_tk",
        a_slab_fast,
        a_slab_elems,
        a_n_slabs,
        a_swiz_mode,
        a_flat_sz,
      )
    )
    lines.append(f"{pad_c}    const float parakeet_av0 = {_unpack(a_r0_e)};")
    lines.append(f"{pad_c}    const float parakeet_av1 = {_unpack(a_r1_e)};")
    lines.append(f"{pad_c}    #pragma unroll")
    lines.append(f"{pad_c}    for (int parakeet_c8 = 0; parakeet_c8 < {n_chunks_8}; ++parakeet_c8) {{")
    lines.append(f"{pad_c}      const int parakeet_wc0 = parakeet_c8 * 8 + (parakeet_tid4 << 1);")
    lines.append(f"{pad_c}      const int parakeet_wc1 = parakeet_wc0 + 1;")
    b_c0_e = (
      _sh_slab_rd_expr(
        "parakeet_sh_b",
        stg_s,
        "parakeet_wc0",
        "parakeet_tk",
        b_slab_fast,
        b_slab_elems,
        b_n_slabs,
        b_swiz_mode,
        b_flat_sz,
      )
      if b_col_major
      else _sh_slab_rd_expr(
        "parakeet_sh_b",
        stg_s,
        "parakeet_tk",
        "parakeet_wc0",
        b_slab_fast,
        b_slab_elems,
        b_n_slabs,
        b_swiz_mode,
        b_flat_sz,
      )
    )
    b_c1_e = (
      _sh_slab_rd_expr(
        "parakeet_sh_b",
        stg_s,
        "parakeet_wc1",
        "parakeet_tk",
        b_slab_fast,
        b_slab_elems,
        b_n_slabs,
        b_swiz_mode,
        b_flat_sz,
      )
      if b_col_major
      else _sh_slab_rd_expr(
        "parakeet_sh_b",
        stg_s,
        "parakeet_tk",
        "parakeet_wc1",
        b_slab_fast,
        b_slab_elems,
        b_n_slabs,
        b_swiz_mode,
        b_flat_sz,
      )
    )
    lines.append(f"{pad_c}      const float parakeet_bv0 = {_unpack(b_c0_e)};")
    lines.append(f"{pad_c}      const float parakeet_bv1 = {_unpack(b_c1_e)};")
    lines.append(f"{pad_c}      parakeet_d[parakeet_c8 * 4 + 0] += parakeet_av0 * parakeet_bv0;")
    lines.append(f"{pad_c}      parakeet_d[parakeet_c8 * 4 + 1] += parakeet_av0 * parakeet_bv1;")
    lines.append(f"{pad_c}      parakeet_d[parakeet_c8 * 4 + 2] += parakeet_av1 * parakeet_bv0;")
    lines.append(f"{pad_c}      parakeet_d[parakeet_c8 * 4 + 3] += parakeet_av1 * parakeet_bv1;")
    lines.append(f"{pad_c}    }}")
    lines.append(f"{pad_c}  }}")
    lines.append(f"{pad_c}}}")
    lines.append("#endif")
    if pipelined_ws:
      lines.append(f"{pad_c}if (parakeet_prev_stage >= 0) {{")
      _emit_wgmma_empty_arrive("parakeet_prev_stage", pad_c + "  ")
      lines.append(f"{pad_c}}}")
      lines.append(f"{pad_c}parakeet_prev_stage = {stg_s};")

  i_var, j_var = plan.index[-2], plan.index[-1]
  skip_ep = {fold.result.uid, i_var.uid, j_var.uid}

  def _emit_wgmma_epilogue(ep_pad: str) -> None:
    lines.append(f"{ep_pad}#pragma unroll")
    lines.append(f"{ep_pad}for (int parakeet_c8 = 0; parakeet_c8 < {n_chunks_8}; ++parakeet_c8) {{")
    lines.append(f"{ep_pad}  #pragma unroll")
    lines.append(f"{ep_pad}  for (int parakeet_er = 0; parakeet_er < 2; ++parakeet_er) {{")
    _emit_modern_epilogue_pair(
      em,
      plan,
      fold,
      epilogue_stmts,
      skip_ep,
      pure_ep=pure_ep,
      piecewise_ep=piecewise_ep,
      split_k_enabled=split_k_enabled,
      can_vec2_f32=can_vec2_f32,
      fused_vec2_f32=fused_vec2_f32,
      lowp_ep=lowp_ep,
      ep_full=ep_full,
      row_expr="parakeet_i0 + parakeet_wg_id * 64 + parakeet_wg_warp * 16 + parakeet_grp + (parakeet_er << 3)",
      col_expr="parakeet_j0 + parakeet_c8 * 8 + (parakeet_tid4 << 1)",
      v0_expr="parakeet_d[parakeet_c8 * 4 + parakeet_er * 2]",
      v1_expr="parakeet_d[parakeet_c8 * 4 + parakeet_er * 2 + 1]",
      lines=lines,
      pad=ep_pad + "    ",
    )
    lines.append(f"{ep_pad}  }}")
    lines.append(f"{ep_pad}}}")

  if use_ws_tma:
    assert tma_plan is not None and ws_cluster_eff is not None and a_unit is not None and b_unit is not None
    ws_roles = tma_plan[1]
    ws_ops_list: list[TmaStageOperand] = []
    for a_sl in range(a_n_slabs):
      a_off_sl = a_sl * a_slab_elems
      a_c_off = a_sl * a_slab_fast
      ws_ops_list.append(
        TmaStageOperand(
          name=f"a{a_sl}" if a_n_slabs > 1 else "a",
          tmap_param="parakeet_tmap_a",
          smem_stage_expr=(
            (lambda stg, _o=a_off_sl: f"(void*)&parakeet_sh_a[({stg}) * {a_size} + {_o}]")
            if use_dyn_smem
            else (lambda stg, _o=a_off_sl: f"(void*)&parakeet_sh_a[{stg}][{_o}]")
          ),
          coord0_expr=(
            (lambda _k, _c=a_c_off: f"(parakeet_i0 + {_c})" if _c else "parakeet_i0")
            if a_col_major
            else (lambda k, _c=a_c_off: f"({k} + {_c})" if _c else k)
          ),
          coord1_expr=(lambda k: k) if a_col_major else (lambda _k: "parakeet_i0"),
          stage_bytes=a_slab_elems * elem_bytes,
          side="row",
        )
      )
    for b_sl in range(b_n_slabs):
      b_off_sl = b_sl * b_slab_elems
      b_c_off = b_sl * b_slab_fast
      ws_ops_list.append(
        TmaStageOperand(
          name=f"b{b_sl}" if b_n_slabs > 1 else "b",
          tmap_param="parakeet_tmap_b",
          smem_stage_expr=(
            (lambda stg, _o=b_off_sl: f"(void*)&parakeet_sh_b[({stg}) * {b_size} + {_o}]")
            if use_dyn_smem
            else (lambda stg, _o=b_off_sl: f"(void*)&parakeet_sh_b[{stg}][{_o}]")
          ),
          coord0_expr=(
            (lambda k, _c=b_c_off: f"({k} + {_c})" if _c else k)
            if b_col_major
            else (lambda _k, _c=b_c_off: f"(parakeet_j0 + {_c})" if _c else "parakeet_j0")
          ),
          coord1_expr=(lambda _k: "parakeet_j0") if b_col_major else (lambda k: k),
          stage_bytes=b_slab_elems * elem_bytes,
          side="col",
        )
      )

    def _emit_wgmma_before_compute(pad_b: str) -> None:
      lines.append(f"{pad_b}int parakeet_prev_stage = -1;")

    def _emit_wgmma_after_compute(pad_a: str) -> None:
      lines.append(f"{pad_a}if (parakeet_prev_stage >= 0) {{")
      lines.append(
        "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000"
      )
      lines.append(f'{pad_a}  asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");')
      lines.append("#endif")
      _emit_wgmma_empty_arrive("parakeet_prev_stage", pad_a + "  ")
      lines.append(f"{pad_a}}}")

    emit_warp_specialized_tma_pipeline(
      n_stages,
      bk,
      ws_roles,
      ws_cluster_eff,
      tuple(ws_ops_list),
      lambda stg, _kv, p: _emit_wgmma_compute(stg, p, pipelined_ws=True),
      lines,
      emit_epilogue=_emit_wgmma_epilogue,
      emit_before_compute=_emit_wgmma_before_compute,
      emit_after_compute=_emit_wgmma_after_compute,
      async_empty_commit=True,
      acc_stages=1,
      k_start_expr=k_start_e,
      k_end_expr=k_end_e,
      k_var="parakeet_k0",
      idx_t="long long",
      pad="  ",
    )
  else:
    emit_ring_buffer_loop(
      rb_plan,
      _emit_ab_stage,
      lambda stg, p: _emit_wgmma_compute(stg, p, pipelined_ws=False),
      lines,
      pad="  ",
      has_async_stage=(not round_tf32_nonws) and (a_unit is not None or b_unit is not None),
      single_stage_indexed=True,
    )
    _emit_wgmma_epilogue("  ")

  lines.append("}")

  written = {s.buf.uid for s in ir.walk_stmts(plan.after) if isinstance(s, ir.Store)}
  shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in plan.shape]
  wgmma_static_smem = 0 if dynamic_smem_bytes > 0 else (n_stages * (a_size + b_size) * elem_bytes)
  tiled_info: dict = {
    "bm": bm,
    "bn": bn,
    "bk": bk,
    "tm": 4,
    "tn": 4,
    "threads": threads,
    "dynamic_smem_bytes": dynamic_smem_bytes,
    "static_smem_bytes": wgmma_static_smem,
    "regs_per_thread": min(255, cfg.acc_regs_per_thread + 48),
    "elem_bytes": elem_bytes,
    "in_stages": n_stages,
    "epi_stages": budget.epi_stages,
    "acc_stages": 1,
    "tmem_columns_used": 0,
    "cta_group": 1,
    "barrier_kind": budget.barrier_kind,
    "ctas_per_sm": budget.ctas_per_sm,
    "matrix_unit": "wgmma",
    "wgmma_shape": cfg.wgmma_shape,
    "mma_dtype": mma_dtype,
    "swizzle_group": wgmma_swizzle_group,
    "arch_accelerated": True,
    "shape": shape_meta,
  }
  if n_stages >= 2:
    tiled_info["cp_async_stages"] = n_stages
  if split_k_enabled:
    kd = plan.reduce.shape[0]
    sk_dict: dict = {
      "k_dim": ("c", int(kd.value)) if isinstance(kd, ir.Const) else ("v", kd.name),
      "out_buf_idx": split_k_out_buf,
    }
    if split_k_out_mask:
      sk_dict["out_buf_mask"] = split_k_out_mask
    tiled_info["split_k"] = sk_dict
  if tma_plan is not None:
    tma_cluster, ws_roles, uses_tma = tma_plan
    eff_cluster = ws_cluster_eff if (use_ws_tma and ws_cluster_eff is not None) else tma_cluster
    tiled_info["cluster_shape"] = eff_cluster.cluster_shape
    tiled_info["warp_roles"] = ws_roles
    tiled_info["tma_eligible"] = uses_tma
    tiled_info["uses_tma"] = bool(use_ws_tma)
    if use_ws_tma:
      tiled_info["threads"] = ws_roles.total_threads
      tiled_info["warp_specialized"] = True
      tiled_info["tma_descriptor_params"] = ("parakeet_tmap_a", "parakeet_tmap_b")
      tiled_info["tma_operands"] = ws_tma_ops
      if eff_cluster.is_clustered:
        tiled_info["launch_cluster"] = eff_cluster.cluster_dim
      fb_plan = emit_wgmma_cuda_kernel(
        loop,
        plan,
        free,
        type(em)(),
        prelude,
        row_idx,
        col_idx,
        fold,
        init_val,
        mma_dtype=mma_dtype,
        profile=profile,
        max_buffers=max_buffers,
        allow_blas=False,
        warp_specialized=False,
        config=cfg,
      )
      fb_tiled = fb_plan.extra["tiled"]
      tiled_info["non_cluster_fallback"] = {
        "source": fb_plan.source,
        "compiled": None,
        "threads": int(fb_tiled["threads"]),
        "dynamic_smem_bytes": int(fb_tiled.get("dynamic_smem_bytes", 0)),
        "bm": int(fb_tiled["bm"]),
        "bn": int(fb_tiled["bn"]),
        "bk": int(fb_tiled.get("bk", bk)),
        "arch_accelerated": bool(fb_plan.extra.get("arch_accelerated", True)),
      }

  _maybe_attach_dense_gemm(
    tiled_info,
    plan,
    fold,
    init_val,
    row_idx,
    col_idx,
    mma_dtype,
    allow_blas,
    em,
    scalars,
    bufs,
    a_unit,
    b_unit,
    profile,
  )
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": tiled_info, "arch_accelerated": True},
  )


# ---------------------------------------------------------------------------
# Blackwell SM100a tcgen05 + Multi-Stage TMEM Accumulator Ring
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Tcgen05Config:
  """Blackwell SM100a ``tcgen05`` MMA geometry and TMEM accumulator-ring plan."""

  bm: int
  bn: int
  bk: int
  cta_group: int
  tcgen05_m: int
  tcgen05_n: int
  tcgen05_k: int
  mma_dtype: str
  acc_cols: int
  acc_stages: int
  tmem_columns_used: int
  acc_stage_stride_cols: int
  cluster_shape: tuple[int, int]
  swizzle_mode: int
  pipeline: PipelineBudget
  dynamic_smem_bytes: int

  @property
  def tcgen05_shape(self) -> tuple[int, int, int]:
    return (self.tcgen05_m, self.tcgen05_n, self.tcgen05_k)

  @property
  def threads(self) -> int:
    return 128


def choose_tcgen05_config(
  profile: TargetProfile | None,
  mma_dtype: str = "bfloat16",
  *,
  m_hi: int | None = None,
  n_hi: int | None = None,
  k_hi: int | None = None,
  allow_2sm: bool = False,
  force_cta_group: int | None = None,
  allow_dynamic_smem: bool = True,
  persistent_tiles: bool = False,
) -> Tcgen05Config | None:
  """Select a Blackwell SM100a :class:`Tcgen05Config` via ``choose_tmem_tile_tradeoff``.

  Chooses single-CTA (``cta_group=1``, e.g. ``64x128`` / ``128x128``) or two-SM
  cooperative (``cta_group=2``, e.g. ``256x128`` with ``CLUSTER_SHAPE_MN=(2, 1)``)
  MMA tiles. Single-tile CTAs (``persistent_tiles=False``, the default) allocate
  one TMEM accumulator stage (``acc_stages = 1``, ``tmem_columns_used = alloc_cols``)
  so unused TMEM columns are never reserved; persistent multi-tile callers
  (``persistent_tiles=True``) size the TMEM accumulator ring
  ``acc_stages = min(4, profile.tmem_columns // alloc_cols)``.
  """
  if profile is None or profile.kind != "cuda" or profile.tmem_columns <= 0:
    return None
  if not any(mu.kind == "tcgen05" and mma_dtype in mu.input_dtypes for mu in profile.matrix_units):
    return None

  is_half = mma_dtype in ("float16", "bfloat16")
  elem_bytes = 2 if is_half else 4
  tcgen05_k = 16 if is_half else 8
  bk_large = 32 if (not is_half or (k_hi is not None and k_hi <= 64)) else 64
  bk_small = 32

  if m_hi is not None and m_hi <= 64 and n_hi is not None and n_hi <= 64:
    candidates: list[tuple[int, int, int, int]] = [(64, 64, bk_small, 64)]
  elif m_hi is not None and m_hi <= 64:
    candidates = [(64, 128, bk_large, 128), (64, 64, bk_small, 64)]
  elif n_hi is not None and n_hi <= 64:
    candidates = [(128, 64, bk_large, 64), (64, 64, bk_small, 64)]
  elif n_hi is not None and n_hi >= 256 and k_hi is not None:
    candidates = [(128, 128, bk_large, 128), (128, 256, bk_large, 256)]
  else:
    candidates = [(128, 128, bk_large, 128), (64, 128, bk_large, 128)]

  k_tiles_hint = max(1, (k_hi + bk_large - 1) // bk_large) if (k_hi is not None and k_hi > 0) else None
  choice = choose_tmem_tile_tradeoff(
    profile,
    candidates,
    elem_bytes=elem_bytes,
    acc_elem_bytes=4,
    k_tiles_hint=k_tiles_hint,
    meta_bytes=256,
  )
  if choice is None:
    choice = choose_tmem_tile_tradeoff(
      profile,
      [(64, 64, 32 if is_half else 16, 64)],
      elem_bytes=elem_bytes,
      acc_elem_bytes=4,
      k_tiles_hint=k_tiles_hint,
      meta_bytes=256,
    )
  if choice is None:
    return None

  bm_cta, bn, bk = choice.bm, choice.bn, choice.bk
  min_alloc = max(1, int(profile.tmem_min_alloc_cols))
  alloc_cols = ((choice.acc_cols + min_alloc - 1) // min_alloc) * min_alloc
  # PTX ISA 8.7 requires tcgen05.alloc nCols to be a power of two in [32, 512].
  # Round alloc_cols to a power of two and restrict acc_stages to {1, 2, 4}.
  p2_cols = 32
  while p2_cols < alloc_cols and p2_cols < 512:
    p2_cols <<= 1
  alloc_cols = p2_cols
  if persistent_tiles:
    raw_stages = max(1, int(profile.tmem_columns) // alloc_cols)
    acc_stages = 4 if raw_stages >= 4 else (2 if raw_stages >= 2 else 1)
  else:
    acc_stages = 1
  tmem_columns_used = acc_stages * alloc_cols
  acc_stage_stride_cols = alloc_cols

  supports_2sm = (
    profile.has_dsmem
    and profile.max_cluster_size >= 2
    and any(
      mu.kind == "tcgen05" and mu.scope == "cta_group_2" and mma_dtype in mu.input_dtypes for mu in profile.matrix_units
    )
  )
  tiles_m_even = m_hi is not None and m_hi >= 2 * bm_cta and ((m_hi + bm_cta - 1) // bm_cta) % 2 == 0
  if force_cta_group == 2 and supports_2sm and bm_cta == 128:
    cta_group = 2
  elif force_cta_group == 1:
    cta_group = 1
  elif allow_2sm and supports_2sm and bm_cta == 128 and tiles_m_even:
    cta_group = 2
  else:
    cta_group = 1

  tcgen05_m = bm_cta * cta_group
  cluster_shape = (2, 1) if cta_group == 2 else (1, 1)

  in_stage_bytes = (bm_cta * bk + bn * bk) * elem_bytes
  mbar_meta = max(1024, mbarrier_smem_bytes(7, warp_specialized=True, acc_stages=acc_stages, uses_tmem=True) + 64)
  budget = choose_pipeline_budget(
    profile,
    in_stage_bytes,
    meta_bytes=mbar_meta,
    acc_cols=alloc_cols,
    k_tiles_hint=max(1, (k_hi + bk - 1) // bk) if (k_hi is not None and k_hi > 0) else None,
    target_ctas_per_sm=1,
    allow_dynamic_smem=allow_dynamic_smem,
  )
  raw_ab_bytes = budget.in_stages * in_stage_bytes
  dyn_smem = raw_ab_bytes if budget.use_dynamic_smem else 0
  swiz = smem_desc_swizzle_for_tile(bk * elem_bytes)
  return Tcgen05Config(
    bm=bm_cta,
    bn=bn,
    bk=bk,
    cta_group=cta_group,
    tcgen05_m=tcgen05_m,
    tcgen05_n=bn,
    tcgen05_k=tcgen05_k,
    mma_dtype=mma_dtype,
    acc_cols=alloc_cols,
    acc_stages=acc_stages,
    tmem_columns_used=tmem_columns_used,
    acc_stage_stride_cols=acc_stage_stride_cols,
    cluster_shape=cluster_shape,
    swizzle_mode=swiz,
    pipeline=budget,
    dynamic_smem_bytes=dyn_smem,
  )


def _emit_tcgen05_ld_16x256b_x8(lines: list[str], arr: str, addr_var: str, pad: str) -> None:
  """Emit ``tcgen05.ld.sync.aligned.16x256b.x8.b32`` + ``tcgen05.wait::ld.sync.aligned``."""
  reg_phs = ", ".join(f"%{i}" for i in range(32))
  out_ops = ", ".join(f'"=f"({arr}[{i}])' for i in range(32))
  lines.append(
    "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
  )
  lines.append(f'{pad}asm volatile("tcgen05.ld.sync.aligned.16x256b.x8.b32 {{{reg_phs}}}, [%32];\\n"')
  lines.append(f"{pad}  : {out_ops}")
  lines.append(f'{pad}  : "r"({addr_var}) : "memory");')
  lines.append(f'{pad}asm volatile("tcgen05.wait::ld.sync.aligned;\\n" ::: "memory");')
  lines.append("#endif")


def emit_tcgen05_cuda_kernel(
  loop: ir.ParLoop,
  plan: ir.SharedTilePlan,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  row_idx: int,
  col_idx: int,
  fold: ir.Fold,
  init_val: float,
  *,
  profile: TargetProfile,
  mma_dtype: str = "bfloat16",
  max_buffers: int | None = None,
  allow_blas: bool = True,
  warp_specialized: bool = False,
  config: Tcgen05Config | None = None,
) -> KernelPlan:
  """Emit a Blackwell SM100a ``tcgen05`` + multi-stage TMEM accumulator-ring
  CUDA kernel with exact lane-for-lane TMEM simulation under ``PARAKEET_CUDA_SIMULATE=1``."""
  from ..transforms.contraction_layout import match_low_precision_stage
  from .tiled_gpu import (
    _emit_cuda_wmma_stage_load,
    _extract_unit_stride_load,
    _plan_tma_cluster_for_shared_tile,
    _plan_types,
    _stage_prefers_dim0_fast,
  )

  m_hi, n_hi, k_hi = _plan_dim_bounds(plan)
  cfg = config or choose_tcgen05_config(profile, mma_dtype=mma_dtype, m_hi=m_hi, n_hi=n_hi, k_hi=k_hi)
  if cfg is None:
    raise Unsupported("TargetProfile does not support Blackwell tcgen05 for this dtype")

  is_half = mma_dtype in ("float16", "bfloat16")
  elem_bytes = 2 if is_half else 4
  bm, bn, bk = cfg.bm, cfg.bn, cfg.bk
  cta_group = cfg.cta_group
  # Each CTA executes a single output tile, so allocate exactly 1 TMEM accumulator stage
  # (never reserve unused extra TMEM columns or barrier slots).
  acc_stages = 1
  tmem_cols = cfg.acc_cols
  acc_stride = cfg.acc_cols
  threads = cfg.threads
  st_row = plan.stages[row_idx]
  st_col = plan.stages[col_idx]

  # Blackwell tcgen05 supports MN-major SMEM for FP16/BF16 (16B-atomic 128B swizzle) and
  # TF32 (32B-atomic 128B swizzle, SWIZZLE_128B_BASE32B, requiring fast_bytes % 128 == 0).
  # For cta_group == 2, keep B K-major so each CTA in the M-pair holds bn // 2 columns with 1 slab.
  a_col_major = bool(
    _stage_prefers_dim0_fast(st_row)
    and (
      ((bm * elem_bytes) in (32, 64, 128) or (bm * elem_bytes) % 128 == 0)
      if is_half
      else ((bm * elem_bytes) >= 128 and (bm * elem_bytes) % 128 == 0)
    )
  )
  b_col_major = bool(
    cta_group == 2
    or (not _stage_prefers_dim0_fast(st_col))
    or (
      ((bn * elem_bytes) not in (32, 64, 128) and (bn * elem_bytes) % 128 != 0)
      if is_half
      else ((bn * elem_bytes) < 128 or (bn * elem_bytes) % 128 != 0)
    )
  )
  a_slow, a_fast = (bk, bm) if a_col_major else (bm, bk)
  b_slow, b_fast = (bn, bk) if b_col_major else (bk, bn)
  b_hw_slow = (bn // 2) if cta_group == 2 else b_slow
  a_swiz_mode, a_slab_fast, a_n_slabs, a_slab_elems, lbo_a, sbo_a, swiz_desc_a = _modern_mma_smem_layout(
    a_slow, a_fast, elem_bytes, atom_32b=(not is_half and a_col_major)
  )
  b_swiz_mode, b_slab_fast, b_n_slabs, b_slab_elems, lbo_b, sbo_b, swiz_desc_b = _modern_mma_smem_layout(
    b_slow, b_fast, elem_bytes, atom_32b=(not is_half and not b_col_major)
  )
  a_size = a_n_slabs * a_slab_elems
  b_size = b_n_slabs * b_slab_elems

  in_stage_bytes = (a_size + b_size) * elem_bytes
  k_const = int(plan.reduce.shape[0].value) if isinstance(plan.reduce.shape[0], ir.Const) else None
  k_tiles_hint = max(1, (k_const + bk - 1) // bk) if (k_const is not None and k_const > 0) else None
  mbar_meta = max(1024, mbarrier_smem_bytes(7, warp_specialized=True, acc_stages=acc_stages, uses_tmem=True) + 128)
  budget = choose_pipeline_budget(
    profile,
    in_stage_bytes,
    meta_bytes=mbar_meta,
    acc_cols=cfg.acc_cols,
    k_tiles_hint=k_tiles_hint,
    target_ctas_per_sm=1,
    allow_dynamic_smem=True,
  )
  n_stages = budget.in_stages
  a_total_elems = ((n_stages * a_size * elem_bytes + 1023) // 1024) * (1024 // elem_bytes)
  dynamic_smem_bytes = (a_total_elems + n_stages * b_size) * elem_bytes if budget.use_dynamic_smem else 0

  expected_elt = Float16 if mma_dtype == "float16" else (BFloat16 if mma_dtype == "bfloat16" else Float32)
  a_unit = _extract_unit_stride_load(
    st_row, st_row.index[0] if a_col_major else st_row.index[1], expected_elt=expected_elt
  )
  b_unit = _extract_unit_stride_load(
    st_col, st_col.index[1] if b_col_major else st_col.index[0], expected_elt=expected_elt
  )
  row_low_inner = match_low_precision_stage(st_row) if is_half else None
  col_low_inner = match_low_precision_stage(st_col) if is_half else None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  if max_buffers is not None and len(bufs) > max_buffers:
    raise Unsupported(f"it uses {len(bufs)} arrays (cuda kernels are limited to {max_buffers})")

  m_div_bm = isinstance(plan.shape[-2], ir.Const) and int(plan.shape[-2].value) % bm == 0
  n_div_bn = isinstance(plan.shape[-1], ir.Const) and int(plan.shape[-1].value) % bn == 0
  k_div_bk = isinstance(plan.reduce.shape[0], ir.Const) and int(plan.reduce.shape[0].value) % bk == 0
  if plan.dim_hints is not None:
    mh, nh, kh = plan.dim_hints
    m_div_bm = m_div_bm or mh.divisible_by(bm)
    n_div_bn = n_div_bn or nh.divisible_by(bn)
    k_div_bk = k_div_bk or kh.divisible_by(bk)
  ep_full = m_div_bm and n_div_bn
  (
    epilogue_stmts,
    pure_ep,
    piecewise_ep,
    split_k_out_buf,
    split_k_out_mask,
    split_k_enabled,
    can_vec2_f32,
    fused_vec2_f32,
    lowp_ep,
  ) = _analyze_modern_epilogue(plan, fold, init_val, bufs, ep_full)
  if cta_group == 2:
    split_k_enabled = False
    split_k_out_buf = -1
    split_k_out_mask = 0

  tma_plan = _plan_tma_cluster_for_shared_tile(
    plan,
    profile,
    bm,
    bn,
    threads,
    [
      (st_row, a_unit, a_slab_fast, a_slow, elem_bytes),
      (st_col, b_unit, b_slab_fast, b_hw_slow, elem_bytes),
    ],
    allow_tmem=True,
  )
  ws_tma_ops: tuple[dict, ...] = ()
  use_ws_tma = False
  ws_cluster: ClusterPlan | None = None
  if (
    warp_specialized
    and len(plan.shape) == 2
    and tma_plan is not None
    and tma_plan[2]
    and tma_plan[1].is_specialized
    and a_unit is not None
    and b_unit is not None
  ):
    tma_elem_dtype = "tfloat32" if mma_dtype == "float32" else mma_dtype
    op_a = extract_tma_2d_operand_meta(
      st_row,
      a_unit,
      bufs,
      scalars,
      param_name="parakeet_tmap_a",
      box_fast=a_slab_fast,
      box_slow=a_slow,
      elem_dtype=tma_elem_dtype,
      swizzle_mode=_DESC_SWIZ_TO_TMA.get(swiz_desc_a, "none"),
      d0_fast=a_col_major,
    )
    op_b = extract_tma_2d_operand_meta(
      st_col,
      b_unit,
      bufs,
      scalars,
      param_name="parakeet_tmap_b",
      box_fast=b_slab_fast,
      box_slow=b_hw_slow,
      elem_dtype=tma_elem_dtype,
      swizzle_mode=_DESC_SWIZ_TO_TMA.get(swiz_desc_b, "none"),
      d0_fast=not b_col_major,
    )
    if op_a is not None and op_b is not None:
      use_ws_tma = True
      ws_tma_ops = (op_a, op_b)
      ws_cluster = ClusterPlan(2, 1, 1, uses_dsmem=True, uses_2sm_mma=True) if cta_group == 2 else tma_plan[0]
      if cta_group == 1:
        if split_k_enabled or m_hi is None or n_hi is None:
          ws_cluster = ClusterPlan(1, 1, 1, uses_dsmem=False, uses_2sm_mma=False)
        else:
          nb_m_hi = (m_hi + bm - 1) // bm
          nb_n_hi = (n_hi + bn - 1) // bn
          if (ws_cluster.cluster_m > 1 and nb_m_hi % ws_cluster.cluster_m != 0) or (
            ws_cluster.cluster_n > 1 and nb_n_hi % ws_cluster.cluster_n != 0
          ):
            ws_cluster = ClusterPlan(1, 1, 1, uses_dsmem=False, uses_2sm_mma=False)

  ws_has_mcast_row = bool(use_ws_tma and ws_cluster is not None and cta_group == 1 and ws_cluster.uses_multicast_a)
  ws_has_mcast_col = bool(use_ws_tma and ws_cluster is not None and cta_group == 1 and ws_cluster.uses_multicast_b)
  ws_any_mcast = ws_has_mcast_row or ws_has_mcast_col

  for t in _plan_types(plan):
    em.ctype(t)
  for v in free:
    em.ctype(v.type.elt if isinstance(v.type, BufType) else v.type)

  lines: list[str] = [prelude]
  params = ["long long parakeet_total", "long long parakeet_csize"]
  params += [f"{em.ctype(v.type)} {v.name}" for v in scalars]
  params += ["int* parakeet_flag", "long long* parakeet_info"]
  params += [f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs]
  if use_ws_tma:
    params += ["const void* parakeet_tmap_a", "const void* parakeet_tmap_b"]
  lines.append('extern "C" __global__ void parakeet_kernel(' + ",\n    ".join(params) + ") {")

  if (use_ws_tma and ws_cluster is not None and ws_cluster.is_clustered) or cta_group == 2:
    lines.append(
      "  const long long parakeet_blk = (((long long)blockIdx.z * (long long)gridDim.y + (long long)blockIdx.y) * (long long)gridDim.x) + (long long)blockIdx.x;"
    )
  else:
    lines.append("  const long long parakeet_blk = (long long)blockIdx.x;")
  lines.append("  const long long parakeet_tid = (long long)threadIdx.x;")
  lines.append("  const int parakeet_ep_warp = (int)(parakeet_tid >> 5);")
  lines.append("  const int parakeet_lane = (int)(parakeet_tid & 31);")
  lines.append("  const int parakeet_grp = parakeet_lane >> 2;")
  lines.append("  const int parakeet_tid4 = parakeet_lane & 3;")

  # Shape dimensions, Split-K slicing & arbitrary batch unraveling
  lines.append(f"  const long long parakeet_M = (long long)({em.expr(plan.shape[-2])});")
  lines.append(f"  const long long parakeet_N = (long long)({em.expr(plan.shape[-1])});")
  lines.append(f"  const long long parakeet_K = (long long)({em.expr(plan.reduce.shape[0])});")
  lines.append(f"  const long long parakeet_nb_n = (parakeet_N + {bn - 1}) / {bn};")
  lines.append(f"  const long long parakeet_nb_m = (parakeet_M + {bm - 1}) / {bm};")
  if split_k_enabled:
    lines.append(
      "  const long long parakeet_split_k = parakeet_csize < -1 ? -parakeet_csize : (parakeet_csize > 1 ? parakeet_csize : 1);"
    )
    lines.append("  const int parakeet_sk_ws_mode = (parakeet_csize < -1);")
    lines.append("  const long long parakeet_sk = parakeet_blk % parakeet_split_k;")
    lines.append("  const long long parakeet_tile_blk = parakeet_blk / parakeet_split_k;")
    lines.append(f"  const long long parakeet_k_tiles_tot = (parakeet_K + {bk - 1}) / {bk};")
    lines.append(
      "  const long long parakeet_k_tiles_per_sk = (parakeet_k_tiles_tot + parakeet_split_k - 1) / parakeet_split_k;"
    )
    lines.append(
      f"  const long long parakeet_k_start = (parakeet_split_k > 1) ? (parakeet_sk * parakeet_k_tiles_per_sk * {bk}) : 0LL;"
    )
    lines.append(f"  const long long parakeet_k_end_raw = parakeet_k_start + parakeet_k_tiles_per_sk * {bk};")
    lines.append(
      "  const long long parakeet_k_end = (parakeet_split_k > 1 && parakeet_k_end_raw < parakeet_K) ? parakeet_k_end_raw : parakeet_K;"
    )
    if len(plan.shape) > 2:
      bprod_expr = " * ".join(f"(long long)({em.expr(bd)})" for bd in plan.shape[:-2])
      lines.append(f"  const long long parakeet_batch_prod = {bprod_expr};")
      lines.append("  const long long parakeet_batch_mn = parakeet_batch_prod * parakeet_M * parakeet_N;")
    else:
      lines.append("  const long long parakeet_batch_mn = parakeet_M * parakeet_N;")
    blk_for_tile = "parakeet_tile_blk"
    k_start_e = "parakeet_k_start"
    k_end_e = "parakeet_k_end"
  else:
    blk_for_tile = "parakeet_blk"
    k_start_e = "0LL"
    k_end_e = "parakeet_K"

  tc_swizzle_group = choose_l2_swizzle_group(profile, bm, bn, elem_bytes, k_hint=k_const)
  if (use_ws_tma and ws_cluster is not None and ws_cluster.is_clustered) or cta_group == 2:
    lines.append(
      f"  const int parakeet_grid_3d = (gridDim.y > 1u || gridDim.z > 1u) && ({'parakeet_split_k == 1' if split_k_enabled else '1'});"
    )
    lines.append(
      f"  const long long parakeet_blk_m = parakeet_grid_3d ? (long long)blockIdx.x : (({blk_for_tile} / parakeet_nb_n) % parakeet_nb_m);"
    )
    lines.append(
      f"  const long long parakeet_blk_n = parakeet_grid_3d ? (long long)blockIdx.y : ({blk_for_tile} % parakeet_nb_n);"
    )
    lines.append(f"  const long long parakeet_rem0 = {blk_for_tile} / parakeet_nb_n;")
    if len(plan.shape) > 2:
      lines.append(
        "  long long parakeet_bflat = parakeet_grid_3d ? (long long)blockIdx.z : (parakeet_rem0 / parakeet_nb_m);"
      )
      batch_dims = plan.shape[:-2]
      batch_vars = plan.index[:-2]
      for b_idx in range(len(batch_dims) - 1, 0, -1):
        d_expr = em.expr(batch_dims[b_idx])
        bv = batch_vars[b_idx]
        lines.append(f"  const long long {bv.name} = parakeet_bflat % (long long)({d_expr});")
        lines.append(f"  parakeet_bflat = parakeet_bflat / (long long)({d_expr});")
      lines.append(f"  const long long {batch_vars[0].name} = parakeet_bflat;")
  else:
    if len(plan.shape) > 2:
      lines.append("  const long long parakeet_mn_tiles = parakeet_nb_m * parakeet_nb_n;")
      lines.append(f"  long long parakeet_bflat = {blk_for_tile} / parakeet_mn_tiles;")
      lines.append(f"  const long long parakeet_tile_in_batch = {blk_for_tile} - parakeet_bflat * parakeet_mn_tiles;")
      emit_c_snake_tile_coords(
        "parakeet_tile_in_batch", "parakeet_nb_m", "parakeet_nb_n", "long long", tc_swizzle_group, lines
      )
      batch_dims = plan.shape[:-2]
      batch_vars = plan.index[:-2]
      for b_idx in range(len(batch_dims) - 1, 0, -1):
        d_expr = em.expr(batch_dims[b_idx])
        bv = batch_vars[b_idx]
        lines.append(f"  const long long {bv.name} = parakeet_bflat % (long long)({d_expr});")
        lines.append(f"  parakeet_bflat = parakeet_bflat / (long long)({d_expr});")
      lines.append(f"  const long long {batch_vars[0].name} = parakeet_bflat;")
    else:
      emit_c_snake_tile_coords(blk_for_tile, "parakeet_nb_m", "parakeet_nb_n", "long long", tc_swizzle_group, lines)
  lines.append(f"  const long long parakeet_i0 = parakeet_blk_m * {bm};")
  lines.append(f"  const long long parakeet_j0 = parakeet_blk_n * {bn};")

  for chk in plan.pre_checks:
    eid = em.error_id(chk.err)
    cargs = [f"(long long)({em.expr(a)})" for a in chk.args[:4]]
    cargs += ["0LL"] * (4 - len(cargs))
    lines.append(f"  if (!({em.expr(chk.cond)})) {{")
    lines.append("    if (parakeet_M > 0 && parakeet_N > 0 && parakeet_tid == 0) {")
    lines.append(f"      parakeet_fail(parakeet_flag, parakeet_info, {eid}, {', '.join(cargs)});")
    lines.append("    }")
    lines.append("    return;")
    lines.append("  }")

  # Shared memory allocation (1024B aligned so 128B/64B/32B swizzle base_offset == 0)
  use_dyn_smem = dynamic_smem_bytes > 0
  elem_ct = "unsigned short" if is_half else "float"
  if use_dyn_smem:
    lines.append("  PARAKEET_EXTERN_SMEM_ALIGNED(parakeet_dyn_smem, 1024);")
    lines.append(f"  {elem_ct}* parakeet_sh_a = ({elem_ct}*)parakeet_dyn_smem;")
    lines.append(f"  {elem_ct}* parakeet_sh_b = parakeet_sh_a + {a_total_elems};")
  else:
    lines.append(f"  __align__(1024) __shared__ {elem_ct} parakeet_sh_a[{n_stages}][{a_size}];")
    lines.append(f"  __align__(1024) __shared__ {elem_ct} parakeet_sh_b[{n_stages}][{b_size}];")

  rb_plan = RingBufferPlan(
    in_stages=n_stages,
    bk=bk,
    barrier_kind=budget.barrier_kind,
    threads=threads,
    k_start_expr=k_start_e,
    k_end_expr=k_end_e,
    idx_t="long long",
    barrier_stmt="__syncthreads();",
  )
  use_async_nonws_tc = (not use_ws_tma) and cta_group == 1 and rb_plan.is_pipelined

  # TMEM base address slot + multi-stage accumulator ring metadata
  lines.append("  __shared__ unsigned int parakeet_tmem_addr_smem;")
  if not use_ws_tma:
    if use_async_nonws_tc:
      lines.append(f"  __shared__ unsigned long long parakeet_tc_done_mbar[{n_stages}];")
    else:
      lines.append("  __shared__ unsigned long long parakeet_tc_step_mbar;")
  if cta_group == 2:
    lines.append("  __shared__ unsigned long long parakeet_tmem_dealloc_mbar;")
    if use_ws_tma:
      lines.append(f"  __shared__ unsigned long long parakeet_peer_full_mbar[{n_stages}];")
  lines.append("#if defined(PARAKEET_CUDA_SIMULATE)")
  lines.append(f"  __shared__ float parakeet_tmem_sim[1][{bm}][{bn}];")
  lines.append("#endif")

  if not use_ws_tma:
    emit_ring_buffer_decls(rb_plan, lines, "  ")
    lines.append(f"  __shared__ unsigned long long parakeet_acc_full_mbar[{acc_stages}];")
    lines.append(f"  __shared__ unsigned long long parakeet_acc_empty_mbar[{acc_stages}];")

  # TMEM allocation & multi-stage accumulator-ring mbarrier initialization
  lines.append(f"  static const int PARAKEET_ACC_STAGES = {acc_stages};")
  lines.append(f"  static const unsigned int PARAKEET_ACC_STAGE_STRIDE_COLS = {acc_stride}u;")
  if cta_group == 2:
    lines.append("  const unsigned int parakeet_tmem_cta_rank = parakeet_cluster_rank();")
    lines.append(
      "  const unsigned short parakeet_tmem_peer_mask = (unsigned short)(0x3u << (parakeet_tmem_cta_rank & ~1u));"
    )
  lines.append("  if (parakeet_tid == 0) {")
  if not use_ws_tma:
    if use_async_nonws_tc:
      lines.append("    #pragma unroll")
      lines.append(f"    for (int parakeet_ds = 0; parakeet_ds < {n_stages}; ++parakeet_ds) {{")
      lines.append("      parakeet_mbarrier_init(&parakeet_tc_done_mbar[parakeet_ds], 1u);")
      lines.append("    }")
    else:
      lines.append("    parakeet_mbarrier_init(&parakeet_tc_step_mbar, 1u);")
    lines.append("    #pragma unroll")
    lines.append("    for (int parakeet_as = 0; parakeet_as < PARAKEET_ACC_STAGES; ++parakeet_as) {")
    lines.append("      parakeet_mbarrier_init(&parakeet_acc_full_mbar[parakeet_as], 1u);")
    lines.append("      parakeet_mbarrier_init(&parakeet_acc_empty_mbar[parakeet_as], 4u);")
    lines.append("    }")
  if cta_group == 2:
    lines.append("    parakeet_mbarrier_init(&parakeet_tmem_dealloc_mbar, 1u);")
    if use_ws_tma:
      lines.append("    #pragma unroll")
      lines.append(f"    for (int parakeet_ps = 0; parakeet_ps < {n_stages}; ++parakeet_ps) {{")
      lines.append("      parakeet_mbarrier_init(&parakeet_peer_full_mbar[parakeet_ps], 1u);")
      lines.append("    }")
  lines.append("  }")
  if cta_group == 2:
    lines.append("  parakeet_fence_mbarrier_init_cluster();")
    lines.append("  parakeet_cluster_sync();")
  lines.append("  if (parakeet_ep_warp == 0) {")
  lines.append(
    "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
  )
  lines.append("    unsigned int parakeet_tmem_s = parakeet_smem_ptr_to_u32(&parakeet_tmem_addr_smem);")
  lines.append(
    f'    asm volatile("tcgen05.alloc.cta_group::{cta_group}.sync.aligned.shared::cta.b32 [%0], %1;\\n" '
    f':: "r"(parakeet_tmem_s), "r"({tmem_cols}u) : "memory");'
  )
  lines.append(
    f'    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::{cta_group}.sync.aligned;\\n" ::: "memory");'
  )
  lines.append("#else")
  lines.append("    if (parakeet_tid == 0) parakeet_tmem_addr_smem = 0u;")
  lines.append("#endif")
  lines.append("  }")
  lines.append("  __syncthreads();")
  lines.append("  const unsigned int parakeet_tmem_base = parakeet_tmem_addr_smem;")
  if not use_ws_tma:
    if use_async_nonws_tc:
      lines.append(f"  unsigned int parakeet_tc_done_phase[{n_stages}];")
      lines.append("  #pragma unroll")
      lines.append(
        f"  for (int parakeet_ds = 0; parakeet_ds < {n_stages}; ++parakeet_ds) parakeet_tc_done_phase[parakeet_ds] = 0u;"
      )
    else:
      lines.append("  unsigned int parakeet_tc_step_phase = 0u;")
  lines.append("  const unsigned int parakeet_tmem_stage_addr = parakeet_tmem_base;")
  # Clear simulated TMEM slice for this block so SimulatorDriver never observes prior-CTA data
  lines.append("#if defined(PARAKEET_CUDA_SIMULATE)")
  sim_threads = tma_plan[1].total_threads if (use_ws_tma and tma_plan is not None) else threads
  lines.append(f"  for (int parakeet_zi = (int)parakeet_tid; parakeet_zi < {bm * bn}; parakeet_zi += {sim_threads}) {{")
  lines.append(f"    parakeet_tmem_sim[0][parakeet_zi / {bn}][parakeet_zi % {bn}] = 0.0f;")
  lines.append("  }")
  lines.append("  __syncthreads();")
  lines.append("#endif")

  a_slow_v, a_fast_v = (st_row.index[1], st_row.index[0]) if a_col_major else (st_row.index[0], st_row.index[1])
  b_slow_v, b_fast_v = (st_col.index[0], st_col.index[1]) if b_col_major else (st_col.index[1], st_col.index[0])
  a_slow_lim, a_fast_lim = ("parakeet_K", "parakeet_M") if a_col_major else ("parakeet_M", "parakeet_K")
  b_slow_lim, b_fast_lim = ("parakeet_N", "parakeet_K") if b_col_major else ("parakeet_K", "parakeet_N")

  a_slow_full = k_div_bk if a_col_major else m_div_bm
  a_fast_full = m_div_bm if a_col_major else k_div_bk
  b_slow_full = n_div_bn if b_col_major else k_div_bk
  b_fast_full = k_div_bk if b_col_major else n_div_bn
  a_aligned_16 = plan.stage_align4[row_idx][0 if a_col_major else 1] if row_idx < len(plan.stage_align4) else False
  b_aligned_16 = plan.stage_align4[col_idx][1 if b_col_major else 0] if col_idx < len(plan.stage_align4) else False
  round_tf32_nonws = not is_half

  a_flat_sz = a_size if use_dyn_smem else None
  b_flat_sz = b_size if use_dyn_smem else None

  def _sh_ptr(name: str, stg: str, off_e: str, flat_sz: int | None) -> str:
    if flat_sz is not None:
      return f"(const void*)&{name}[({stg}) * {flat_sz} + ({off_e})]"
    return f"(const void*)&{name}[{stg}][{off_e}]"

  def _emit_ab_stage(stg_expr: str | None, k_expr: str, pad_s: str) -> None:
    stg_s = stg_expr if stg_expr is not None else "0"
    if use_async_nonws_tc and stg_expr == "parakeet_pref_stage":
      lines.append(
        "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
      )
      lines.append(f"{pad_s}if (parakeet_k0 > {k_start_e}) {{")
      lines.append(
        f"{pad_s}  parakeet_mbarrier_wait(&parakeet_tc_done_mbar[parakeet_pref_stage], parakeet_tc_done_phase[parakeet_pref_stage]);"
      )
      lines.append(f"{pad_s}  parakeet_tc_done_phase[parakeet_pref_stage] ^= 1u;")
      lines.append(f"{pad_s}  __syncthreads();")
      lines.append(f"{pad_s}}}")
      lines.append("#endif")
    for a_sl in range(a_n_slabs):
      a_fb = (
        (f"(parakeet_i0 + {a_sl * a_slab_fast})" if a_sl else "parakeet_i0")
        if a_col_major
        else (f"({k_expr} + {a_sl * a_slab_fast})" if a_sl else k_expr)
      )
      _emit_cuda_wmma_stage_load(
        em,
        st_row,
        "parakeet_sh_a",
        stg_s,
        a_slow,
        a_slab_fast,
        a_slab_fast,
        a_slow_v,
        a_fast_v,
        k_expr if a_col_major else "parakeet_i0",
        a_fb,
        a_slow_lim,
        a_fast_lim,
        threads,
        a_unit,
        lines,
        pad_s,
        slow_full=a_slow_full,
        fast_full=a_fast_full,
        aligned_16=a_aligned_16,
        swiz_mode=a_swiz_mode,
        flat_tile_size=a_flat_sz,
        sh_offset=a_sl * a_slab_elems,
        mma_dtype=mma_dtype,
        low_inner=row_low_inner,
        round_tf32=round_tf32_nonws,
      )
    if cta_group == 2:
      # On SM100a cta_group::2, each CTA in the M-pair holds half of Matrix B (bn // 2 columns):
      # CTA 0 holds [j0 .. j0 + bn/2 - 1] and CTA 1 holds [j0 + bn/2 .. j0 + bn - 1].
      lines.append(
        "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
      )
      _emit_cuda_wmma_stage_load(
        em,
        st_col,
        "parakeet_sh_b",
        stg_s,
        b_hw_slow,
        b_slab_fast,
        b_slab_fast,
        b_slow_v,
        b_fast_v,
        f"(parakeet_j0 + (long long)(parakeet_tmem_cta_rank & 1u) * {b_hw_slow})",
        k_expr,
        b_slow_lim,
        b_fast_lim,
        threads,
        b_unit,
        lines,
        pad_s,
        slow_full=b_slow_full,
        fast_full=b_fast_full,
        aligned_16=b_aligned_16,
        swiz_mode=b_swiz_mode,
        flat_tile_size=b_flat_sz,
        mma_dtype=mma_dtype,
        low_inner=col_low_inner,
        round_tf32=round_tf32_nonws,
      )
      lines.append("#else")
      _emit_cuda_wmma_stage_load(
        em,
        st_col,
        "parakeet_sh_b",
        stg_s,
        b_slow,
        b_slab_fast,
        b_slab_fast,
        b_slow_v,
        b_fast_v,
        "parakeet_j0",
        k_expr,
        b_slow_lim,
        b_fast_lim,
        threads,
        b_unit,
        lines,
        pad_s,
        slow_full=b_slow_full,
        fast_full=b_fast_full,
        aligned_16=b_aligned_16,
        swiz_mode=b_swiz_mode,
        flat_tile_size=b_flat_sz,
        mma_dtype=mma_dtype,
        low_inner=col_low_inner,
        round_tf32=round_tf32_nonws,
      )
      lines.append("#endif")
    else:
      for b_sl in range(b_n_slabs):
        b_fb = (
          (f"({k_expr} + {b_sl * b_slab_fast})" if b_sl else k_expr)
          if b_col_major
          else (f"(parakeet_j0 + {b_sl * b_slab_fast})" if b_sl else "parakeet_j0")
        )
        _emit_cuda_wmma_stage_load(
          em,
          st_col,
          "parakeet_sh_b",
          stg_s,
          b_slow,
          b_slab_fast,
          b_slab_fast,
          b_slow_v,
          b_fast_v,
          "parakeet_j0" if b_col_major else k_expr,
          b_fb,
          b_slow_lim,
          b_fast_lim,
          threads,
          b_unit,
          lines,
          pad_s,
          slow_full=b_slow_full,
          fast_full=b_fast_full,
          aligned_16=b_aligned_16,
          swiz_mode=b_swiz_mode,
          flat_tile_size=b_flat_sz,
          sh_offset=b_sl * b_slab_elems,
          mma_dtype=mma_dtype,
          low_inner=col_low_inner,
          round_tf32=round_tf32_nonws,
        )

  a_major_bit = 1 if a_col_major else 0
  b_major_bit = 0 if b_col_major else 1
  idesc_val = encode_tcgen05_inst_desc(
    cfg.tcgen05_m,
    cfg.tcgen05_n,
    mma_dtype,
    a_major=a_major_bit,
    b_major=b_major_bit,
  )
  tc_kind = "f16" if is_half else "tf32"
  unpack_fn = (
    "parakeet_f16_to_f32" if mma_dtype == "float16" else ("parakeet_bf16_to_f32" if mma_dtype == "bfloat16" else "")
  )

  def _unpack(expr_s: str) -> str:
    return f"{unpack_fn}({expr_s})" if unpack_fn else expr_s

  def _emit_tcgen05_mma_step(stg_expr: str | None, pad_c: str, *, in_ws_mma_warp: bool = False) -> None:
    stg_s = stg_expr if stg_expr is not None else "0"
    base_leader = (
      "parakeet_elect_one_sync()" if in_ws_mma_warp else "(parakeet_ep_warp == 0 && parakeet_elect_one_sync())"
    )
    a_off = f"parakeet_tk * {a_slab_fast}" if a_col_major else "parakeet_tk"
    b_off = "parakeet_tk" if b_col_major else f"parakeet_tk * {b_slab_fast}"
    en_d_cond = f"(parakeet_k0 == {k_start_e} && parakeet_tk == 0) ? 0u : 1u"
    lines.append(
      "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
    )
    if not in_ws_mma_warp:
      lines.append(f'{pad_c}asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");')
      if cta_group == 2:
        # Ensure peer CTA's staged SMEM tiles are visible before CTA 0 issues cta_group::2 MMA.
        lines.append(f"{pad_c}parakeet_cluster_sync();")
      leader_cond = f"((parakeet_tmem_cta_rank & 1u) == 0u && {base_leader})" if cta_group == 2 else base_leader
      lines.append(f"{pad_c}if ({leader_cond}) {{")
      lines.append(f"{pad_c}  #pragma unroll")
      lines.append(f"{pad_c}  for (int parakeet_tk = 0; parakeet_tk < {bk}; parakeet_tk += {cfg.tcgen05_k}) {{")
      lines.append(
        f"{pad_c}    const unsigned long long parakeet_desc_a = parakeet_make_smem_desc("
        f"parakeet_smem_ptr_to_u32({_sh_ptr('parakeet_sh_a', stg_s, a_off, a_flat_sz)}), "
        f"{lbo_a}u, {sbo_a}u, {swiz_desc_a}u, 1u);"
      )
      lines.append(
        f"{pad_c}    const unsigned long long parakeet_desc_b = parakeet_make_smem_desc("
        f"parakeet_smem_ptr_to_u32({_sh_ptr('parakeet_sh_b', stg_s, b_off, b_flat_sz)}), "
        f"{lbo_b}u, {sbo_b}u, {swiz_desc_b}u, 1u);"
      )
      lines.append(f"{pad_c}    const unsigned int parakeet_en_d = {en_d_cond};")
      lines.append(
        f'{pad_c}    asm volatile("{{\\n .reg .pred p;\\n setp.ne.u32 p, %4, 0;\\n '
        f'tcgen05.mma.cta_group::{cta_group}.kind::{tc_kind} [%0], %1, %2, %3, p;\\n}}\\n"'
      )
      lines.append(
        f'{pad_c}      :: "r"(parakeet_tmem_stage_addr), "l"(parakeet_desc_a), "l"(parakeet_desc_b), '
        f'"r"({idesc_val}u), "r"(parakeet_en_d) : "memory");'
      )
      lines.append(f"{pad_c}  }}")
      if use_async_nonws_tc:
        # Asynchronously mark this stage consumed; the next cycle waits only right before overwriting it.
        lines.append(
          f"{pad_c}  const unsigned int parakeet_dn_s = parakeet_smem_ptr_to_u32(&parakeet_tc_done_mbar[{stg_s}]);"
        )
        lines.append(
          f'{pad_c}  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" '
          ':: "r"(parakeet_dn_s) : "memory");'
        )
        lines.append(f"{pad_c}}}")
      else:
        # Commit per-step SMEM-consumption barrier so RingBufferPlan never overwrites live SMEM.
        lines.append(f"{pad_c}  const unsigned int parakeet_step_s = parakeet_smem_ptr_to_u32(&parakeet_tc_step_mbar);")
        if cta_group == 2:
          lines.append(
            f'{pad_c}  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\\n" '
            ':: "r"(parakeet_step_s), "h"(parakeet_tmem_peer_mask) : "memory");'
          )
        else:
          lines.append(
            f'{pad_c}  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" '
            ':: "r"(parakeet_step_s) : "memory");'
          )
        lines.append(f"{pad_c}}}")
        lines.append(f"{pad_c}parakeet_mbarrier_wait(&parakeet_tc_step_mbar, parakeet_tc_step_phase);")
        lines.append(f"{pad_c}parakeet_tc_step_phase ^= 1u;")
    elif cta_group == 2:
      # Warp-specialized 2-SM TMA: peer CTA notifies leader CTA when its TMA stage completes;
      # leader CTA issues tcgen05.mma.cta_group::2 and asynchronously commits ab_empty_mbar to both CTAs.
      lines.append(f"{pad_c}if ((parakeet_tmem_cta_rank & 1u) != 0u) {{")
      lines.append(f"{pad_c}  if (parakeet_elect_one_sync()) {{")
      lines.append(
        f"{pad_c}    parakeet_mbarrier_arrive_cluster(&parakeet_peer_full_mbar[{stg_s}], parakeet_tmem_cta_rank ^ 1u);"
      )
      lines.append(f"{pad_c}  }}")
      lines.append(f"{pad_c}}} else {{")
      lines.append(f"{pad_c}  parakeet_mbarrier_wait(&parakeet_peer_full_mbar[{stg_s}], parakeet_cons_phase);")
      lines.append(f"{pad_c}  if (parakeet_elect_one_sync()) {{")
      lines.append(f"{pad_c}    #pragma unroll")
      lines.append(f"{pad_c}    for (int parakeet_tk = 0; parakeet_tk < {bk}; parakeet_tk += {cfg.tcgen05_k}) {{")
      lines.append(
        f"{pad_c}      const unsigned long long parakeet_desc_a = parakeet_make_smem_desc("
        f"parakeet_smem_ptr_to_u32({_sh_ptr('parakeet_sh_a', stg_s, a_off, a_flat_sz)}), "
        f"{lbo_a}u, {sbo_a}u, {swiz_desc_a}u, 1u);"
      )
      lines.append(
        f"{pad_c}      const unsigned long long parakeet_desc_b = parakeet_make_smem_desc("
        f"parakeet_smem_ptr_to_u32({_sh_ptr('parakeet_sh_b', stg_s, b_off, b_flat_sz)}), "
        f"{lbo_b}u, {sbo_b}u, {swiz_desc_b}u, 1u);"
      )
      lines.append(f"{pad_c}      const unsigned int parakeet_en_d = {en_d_cond};")
      lines.append(
        f'{pad_c}      asm volatile("{{\\n .reg .pred p;\\n setp.ne.u32 p, %4, 0;\\n '
        f'tcgen05.mma.cta_group::2.kind::{tc_kind} [%0], %1, %2, %3, p;\\n}}\\n"'
      )
      lines.append(
        f'{pad_c}        :: "r"(parakeet_tmem_stage_addr), "l"(parakeet_desc_a), "l"(parakeet_desc_b), '
        f'"r"({idesc_val}u), "r"(parakeet_en_d) : "memory");'
      )
      lines.append(f"{pad_c}    }}")
      lines.append(f"{pad_c}    const unsigned int parakeet_em_s = parakeet_smem_ptr_to_u32(&ab_empty_mbar[{stg_s}]);")
      lines.append(
        f'{pad_c}    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\\n" '
        ':: "r"(parakeet_em_s), "h"(parakeet_tmem_peer_mask) : "memory");'
      )
      lines.append(f"{pad_c}  }}")
      lines.append(f"{pad_c}}}")
    else:
      # Warp-specialized 1-SM TMA: asynchronously release ab_empty_mbar via tcgen05.commit after SMEM reads finish.
      lines.append(f"{pad_c}if (parakeet_elect_one_sync()) {{")
      lines.append(f"{pad_c}  #pragma unroll")
      lines.append(f"{pad_c}  for (int parakeet_tk = 0; parakeet_tk < {bk}; parakeet_tk += {cfg.tcgen05_k}) {{")
      lines.append(
        f"{pad_c}    const unsigned long long parakeet_desc_a = parakeet_make_smem_desc("
        f"parakeet_smem_ptr_to_u32({_sh_ptr('parakeet_sh_a', stg_s, a_off, a_flat_sz)}), "
        f"{lbo_a}u, {sbo_a}u, {swiz_desc_a}u, 1u);"
      )
      lines.append(
        f"{pad_c}    const unsigned long long parakeet_desc_b = parakeet_make_smem_desc("
        f"parakeet_smem_ptr_to_u32({_sh_ptr('parakeet_sh_b', stg_s, b_off, b_flat_sz)}), "
        f"{lbo_b}u, {sbo_b}u, {swiz_desc_b}u, 1u);"
      )
      lines.append(f"{pad_c}    const unsigned int parakeet_en_d = {en_d_cond};")
      lines.append(
        f'{pad_c}    asm volatile("{{\\n .reg .pred p;\\n setp.ne.u32 p, %4, 0;\\n '
        f'tcgen05.mma.cta_group::1.kind::{tc_kind} [%0], %1, %2, %3, p;\\n}}\\n"'
      )
      lines.append(
        f'{pad_c}      :: "r"(parakeet_tmem_stage_addr), "l"(parakeet_desc_a), "l"(parakeet_desc_b), '
        f'"r"({idesc_val}u), "r"(parakeet_en_d) : "memory");'
      )
      lines.append(f"{pad_c}  }}")
      lines.append(f"{pad_c}  const unsigned int parakeet_em_s = parakeet_smem_ptr_to_u32(&ab_empty_mbar[{stg_s}]);")
      if ws_any_mcast and ws_cluster is not None:
        lines.append(f"{pad_c}  unsigned short parakeet_em_mask = (unsigned short)(1u << parakeet_cta_rank);")
        if ws_has_mcast_row:
          lines.append(
            f"{pad_c}  if (parakeet_cta_n != 0u) parakeet_em_mask |= (unsigned short)(1u << parakeet_cta_m);"
          )
        if ws_has_mcast_col:
          lines.append(
            f"{pad_c}  if (parakeet_cta_m != 0u) parakeet_em_mask |= (unsigned short)(1u << (parakeet_cta_n * {ws_cluster.cluster_m}u));"
          )
        lines.append(
          f'{pad_c}  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\\n" '
          ':: "r"(parakeet_em_s), "h"(parakeet_em_mask) : "memory");'
        )
      else:
        lines.append(
          f'{pad_c}  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" '
          ':: "r"(parakeet_em_s) : "memory");'
        )
      lines.append(f"{pad_c}}}")
    lines.append("#elif defined(PARAKEET_CUDA_SIMULATE)")
    if in_ws_mma_warp:
      # In warp-specialized mode, single MMA warp (32 lanes) simulates the tile step
      lines.append(f"{pad_c}for (int parakeet_tr = parakeet_lane; parakeet_tr < {bm}; parakeet_tr += 32) {{")
      lines.append(f"{pad_c}  float parakeet_arow[{bk}];")
      lines.append(f"{pad_c}  for (int parakeet_tk = 0; parakeet_tk < {bk}; ++parakeet_tk) {{")
      a_sim_e = (
        _sh_slab_rd_expr(
          "parakeet_sh_a",
          stg_s,
          "parakeet_tk",
          "parakeet_tr",
          a_slab_fast,
          a_slab_elems,
          a_n_slabs,
          a_swiz_mode,
          a_flat_sz,
        )
        if a_col_major
        else _sh_slab_rd_expr(
          "parakeet_sh_a",
          stg_s,
          "parakeet_tr",
          "parakeet_tk",
          a_slab_fast,
          a_slab_elems,
          a_n_slabs,
          a_swiz_mode,
          a_flat_sz,
        )
      )
      lines.append(f"{pad_c}    parakeet_arow[parakeet_tk] = {_unpack(a_sim_e)};")
      lines.append(f"{pad_c}  }}")
      lines.append(f"{pad_c}  for (int parakeet_tc = 0; parakeet_tc < {bn}; ++parakeet_tc) {{")
      lines.append(f"{pad_c}    float parakeet_s = parakeet_tmem_sim[0][parakeet_tr][parakeet_tc];")
      lines.append(f"{pad_c}    for (int parakeet_tk = 0; parakeet_tk < {bk}; ++parakeet_tk) {{")
      b_sim_e = (
        _sh_slab_rd_expr(
          "parakeet_sh_b",
          stg_s,
          "parakeet_tc",
          "parakeet_tk",
          b_slab_fast,
          b_slab_elems,
          b_n_slabs,
          b_swiz_mode,
          b_flat_sz,
        )
        if b_col_major
        else _sh_slab_rd_expr(
          "parakeet_sh_b",
          stg_s,
          "parakeet_tk",
          "parakeet_tc",
          b_slab_fast,
          b_slab_elems,
          b_n_slabs,
          b_swiz_mode,
          b_flat_sz,
        )
      )
      lines.append(f"{pad_c}      parakeet_s += parakeet_arow[parakeet_tk] * {_unpack(b_sim_e)};")
      lines.append(f"{pad_c}    }}")
      lines.append(f"{pad_c}    parakeet_tmem_sim[0][parakeet_tr][parakeet_tc] = parakeet_s;")
      lines.append(f"{pad_c}  }}")
      lines.append(f"{pad_c}}}")
      lines.append(f"{pad_c}__syncwarp();")
      lines.append(f"{pad_c}if (parakeet_elect_one_sync()) parakeet_mbarrier_arrive(&ab_empty_mbar[{stg_s}]);")
    else:
      # Uniform 128-thread mode: partition BM x BN rows/cols across all 128 threads with zero contention
      cols_per_chunk = bn if bm == 128 else (bn // 2)
      lines.append(f"{pad_c}{{")
      if bm == 128:
        lines.append(f"{pad_c}  const int parakeet_tr = (int)parakeet_tid;")
        lines.append(f"{pad_c}  const int parakeet_tc0 = 0;")
      else:
        lines.append(f"{pad_c}  const int parakeet_tr = (int)(parakeet_tid >> 1);")
        lines.append(f"{pad_c}  const int parakeet_tc0 = (int)(parakeet_tid & 1) * {cols_per_chunk};")
      lines.append(f"{pad_c}  float parakeet_arow[{bk}];")
      lines.append(f"{pad_c}  for (int parakeet_tk = 0; parakeet_tk < {bk}; ++parakeet_tk) {{")
      a_sim_e = (
        _sh_slab_rd_expr(
          "parakeet_sh_a",
          stg_s,
          "parakeet_tk",
          "parakeet_tr",
          a_slab_fast,
          a_slab_elems,
          a_n_slabs,
          a_swiz_mode,
          a_flat_sz,
        )
        if a_col_major
        else _sh_slab_rd_expr(
          "parakeet_sh_a",
          stg_s,
          "parakeet_tr",
          "parakeet_tk",
          a_slab_fast,
          a_slab_elems,
          a_n_slabs,
          a_swiz_mode,
          a_flat_sz,
        )
      )
      lines.append(f"{pad_c}    parakeet_arow[parakeet_tk] = {_unpack(a_sim_e)};")
      lines.append(f"{pad_c}  }}")
      lines.append(
        f"{pad_c}  for (int parakeet_tc = parakeet_tc0; parakeet_tc < parakeet_tc0 + {cols_per_chunk}; ++parakeet_tc) {{"
      )
      lines.append(f"{pad_c}    float parakeet_s = parakeet_tmem_sim[0][parakeet_tr][parakeet_tc];")
      lines.append(f"{pad_c}    for (int parakeet_tk = 0; parakeet_tk < {bk}; ++parakeet_tk) {{")
      b_sim_e = (
        _sh_slab_rd_expr(
          "parakeet_sh_b",
          stg_s,
          "parakeet_tc",
          "parakeet_tk",
          b_slab_fast,
          b_slab_elems,
          b_n_slabs,
          b_swiz_mode,
          b_flat_sz,
        )
        if b_col_major
        else _sh_slab_rd_expr(
          "parakeet_sh_b",
          stg_s,
          "parakeet_tk",
          "parakeet_tc",
          b_slab_fast,
          b_slab_elems,
          b_n_slabs,
          b_swiz_mode,
          b_flat_sz,
        )
      )
      lines.append(f"{pad_c}      parakeet_s += parakeet_arow[parakeet_tk] * {_unpack(b_sim_e)};")
      lines.append(f"{pad_c}    }}")
      lines.append(f"{pad_c}    parakeet_tmem_sim[0][parakeet_tr][parakeet_tc] = parakeet_s;")
      lines.append(f"{pad_c}  }}")
      lines.append(f"{pad_c}}}")
    if in_ws_mma_warp:
      lines.append("#else")
      lines.append(f"{pad_c}__syncwarp();")
      lines.append(f"{pad_c}if (parakeet_elect_one_sync()) parakeet_mbarrier_arrive(&ab_empty_mbar[{stg_s}]);")
    lines.append("#endif")

  i_var, j_var = plan.index[-2], plan.index[-1]
  skip_ep = {fold.result.uid, i_var.uid, j_var.uid}
  m_passes = max(1, bm // 64)
  init_add = f" + {repr(float(init_val))}f" if init_val != 0.0 else ""
  # Legal Blackwell TMEM datapath ownership: warp w in 0..3 owns datapaths [32*w .. 32*w + 31].
  # Layout D (bm=128, 2 passes): dp = warp*32 + mp*16, cta_row = warp*32 + mp*16 + grp + 8*row_half.
  # Layout F (bm=64, 1 pass):    dp = warp*32,         cta_row = warp*16 + grp + 8*row_half.
  dp_expr = "(parakeet_ep_warp * 32 + parakeet_mp * 16)" if bm == 128 else "(parakeet_ep_warp * 32)"
  cta_row_expr = (
    "parakeet_ep_warp * 32 + parakeet_mp * 16 + (parakeet_lane >> 2) + 8 * parakeet_row_half"
    if bm == 128
    else "parakeet_ep_warp * 16 + (parakeet_lane >> 2) + 8 * parakeet_row_half"
  )

  def _emit_tcgen05_epilogue(ep_pad: str) -> None:
    # PTX ISA §9.7.18.6.4.2 (Example 2): order subsequent tcgen05.ld operations
    # after the mbarrier thread sync observing tcgen05.commit completion.
    lines.append(
      "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
    )
    lines.append(f'{ep_pad}asm volatile("tcgen05.fence::after_thread_sync;\\n" ::: "memory");')
    lines.append("#endif")
    lines.append(f"{ep_pad}#pragma unroll")
    lines.append(f"{ep_pad}for (int parakeet_mp = 0; parakeet_mp < {m_passes}; ++parakeet_mp) {{")
    lines.append(f"{ep_pad}  #pragma unroll")
    lines.append(f"{ep_pad}  for (int parakeet_cs = 0; parakeet_cs < {bn}; parakeet_cs += 64) {{")
    lines.append(f"{ep_pad}    float parakeet_tmem_r[32];")
    lines.append(f"{ep_pad}    if ({k_start_e} >= {k_end_e}) {{")
    lines.append(f"{ep_pad}      #pragma unroll")
    lines.append(
      f"{ep_pad}      for (int parakeet_zi = 0; parakeet_zi < 32; ++parakeet_zi) parakeet_tmem_r[parakeet_zi] = 0.0f;"
    )
    lines.append(f"{ep_pad}    }} else {{")
    lines.append(
      "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
    )
    lines.append(
      f"{ep_pad}      const unsigned int parakeet_ld_addr = parakeet_tmem_stage_addr "
      f"+ (((unsigned int){dp_expr}) << 16) + (unsigned int)parakeet_cs;"
    )
    _emit_tcgen05_ld_16x256b_x8(lines, "parakeet_tmem_r", "parakeet_ld_addr", ep_pad + "      ")
    lines.append("#elif defined(PARAKEET_CUDA_SIMULATE)")
    lines.append(f"{ep_pad}      #pragma unroll")
    lines.append(f"{ep_pad}      for (int parakeet_k8 = 0; parakeet_k8 < 8; ++parakeet_k8) {{")
    lines.append(f"{ep_pad}        #pragma unroll")
    lines.append(f"{ep_pad}        for (int parakeet_e = 0; parakeet_e < 4; ++parakeet_e) {{")
    lines.append(f"{ep_pad}          const int parakeet_row_half = parakeet_e >> 1;")
    lines.append(f"{ep_pad}          const int parakeet_cta_row = {cta_row_expr};")
    lines.append(
      f"{ep_pad}          const int parakeet_cta_col = parakeet_cs + parakeet_k8 * 8 + (parakeet_tid4 << 1) + (parakeet_e & 1);"
    )
    lines.append(
      f"{ep_pad}          parakeet_tmem_r[parakeet_k8 * 4 + parakeet_e] = parakeet_tmem_sim[0][parakeet_cta_row][parakeet_cta_col];"
    )
    lines.append(f"{ep_pad}        }}")
    lines.append(f"{ep_pad}      }}")
    lines.append("#else")
    lines.append(f"{ep_pad}      #pragma unroll")
    lines.append(
      f"{ep_pad}      for (int parakeet_zi = 0; parakeet_zi < 32; ++parakeet_zi) parakeet_tmem_r[parakeet_zi] = 0.0f;"
    )
    lines.append("#endif")
    lines.append(f"{ep_pad}    }}")
    lines.append(f"{ep_pad}    #pragma unroll")
    lines.append(f"{ep_pad}    for (int parakeet_k8 = 0; parakeet_k8 < 8; ++parakeet_k8) {{")
    lines.append(f"{ep_pad}      #pragma unroll")
    lines.append(f"{ep_pad}      for (int parakeet_row_half = 0; parakeet_row_half < 2; ++parakeet_row_half) {{")
    lines.append(f"{ep_pad}        const int parakeet_cta_row = {cta_row_expr};")
    lines.append(f"{ep_pad}        const int parakeet_cta_col = parakeet_cs + parakeet_k8 * 8 + (parakeet_tid4 << 1);")
    _emit_modern_epilogue_pair(
      em,
      plan,
      fold,
      epilogue_stmts,
      skip_ep,
      pure_ep=pure_ep,
      piecewise_ep=piecewise_ep,
      split_k_enabled=split_k_enabled,
      can_vec2_f32=can_vec2_f32,
      fused_vec2_f32=fused_vec2_f32,
      lowp_ep=lowp_ep,
      ep_full=ep_full,
      row_expr="parakeet_i0 + parakeet_cta_row",
      col_expr="parakeet_j0 + parakeet_cta_col",
      v0_expr=f"parakeet_tmem_r[parakeet_k8 * 4 + parakeet_row_half * 2]{init_add}",
      v1_expr=f"parakeet_tmem_r[parakeet_k8 * 4 + parakeet_row_half * 2 + 1]{init_add}",
      lines=lines,
      pad=ep_pad + "        ",
    )
    lines.append(f"{ep_pad}      }}")
    lines.append(f"{ep_pad}    }}")
    lines.append(f"{ep_pad}  }}")
    lines.append(f"{ep_pad}}}")

  if use_ws_tma:
    assert tma_plan is not None and ws_cluster is not None and a_unit is not None and b_unit is not None
    ws_roles = tma_plan[1]
    b_j0_expr = (
      f"(parakeet_j0 + (long long)(parakeet_tmem_cta_rank & 1u) * {b_hw_slow})" if cta_group == 2 else "parakeet_j0"
    )
    ws_ops_list: list[TmaStageOperand] = []
    for a_sl in range(a_n_slabs):
      a_off_sl = a_sl * a_slab_elems
      a_c_off = a_sl * a_slab_fast
      ws_ops_list.append(
        TmaStageOperand(
          name=f"a{a_sl}" if a_n_slabs > 1 else "a",
          tmap_param="parakeet_tmap_a",
          smem_stage_expr=(
            (lambda stg, _o=a_off_sl: f"(void*)&parakeet_sh_a[({stg}) * {a_size} + {_o}]")
            if use_dyn_smem
            else (lambda stg, _o=a_off_sl: f"(void*)&parakeet_sh_a[{stg}][{_o}]")
          ),
          coord0_expr=(
            (lambda _k, _c=a_c_off: f"(parakeet_i0 + {_c})" if _c else "parakeet_i0")
            if a_col_major
            else (lambda k, _c=a_c_off: f"({k} + {_c})" if _c else k)
          ),
          coord1_expr=(lambda k: k) if a_col_major else (lambda _k: "parakeet_i0"),
          stage_bytes=a_slab_elems * elem_bytes,
          side="row",
        )
      )
    for b_sl in range(b_n_slabs):
      b_off_sl = b_sl * b_slab_elems
      b_c_off = b_sl * b_slab_fast
      ws_ops_list.append(
        TmaStageOperand(
          name=f"b{b_sl}" if b_n_slabs > 1 else "b",
          tmap_param="parakeet_tmap_b",
          smem_stage_expr=(
            (lambda stg, _o=b_off_sl: f"(void*)&parakeet_sh_b[({stg}) * {b_size} + {_o}]")
            if use_dyn_smem
            else (lambda stg, _o=b_off_sl: f"(void*)&parakeet_sh_b[{stg}][{_o}]")
          ),
          coord0_expr=(
            (lambda k, _c=b_c_off: f"({k} + {_c})" if _c else k)
            if b_col_major
            else (lambda _k, _c=b_c_off: f"({b_j0_expr} + {_c})" if _c else b_j0_expr)
          ),
          coord1_expr=(lambda _k: b_j0_expr) if b_col_major else (lambda k: k),
          stage_bytes=(b_hw_slow * b_slab_fast * elem_bytes) if cta_group == 2 else (b_slab_elems * elem_bytes),
          side="none" if cta_group == 2 else "col",
        )
      )

    def _emit_tcgen05_ws_after_compute(pad_a: str) -> None:
      lines.append(
        "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
      )
      fin_ws_cond = (
        "(parakeet_tmem_cta_rank & 1u) == 0u && parakeet_elect_one_sync()"
        if cta_group == 2
        else "parakeet_elect_one_sync()"
      )
      lines.append(f"{pad_a}if ({fin_ws_cond}) {{")
      lines.append(f"{pad_a}  const unsigned int parakeet_cm_s = parakeet_smem_ptr_to_u32(&parakeet_acc_full_mbar[0]);")
      if cta_group == 2:
        lines.append(
          f'{pad_a}  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\\n" '
          ':: "r"(parakeet_cm_s), "h"(parakeet_tmem_peer_mask) : "memory");'
        )
      else:
        lines.append(
          f'{pad_a}  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" '
          ':: "r"(parakeet_cm_s) : "memory");'
        )
      lines.append(f"{pad_a}}}")
      lines.append("#else")
      lines.append(f"{pad_a}__syncwarp();")
      lines.append(f"{pad_a}if (parakeet_elect_one_sync()) parakeet_mbarrier_arrive(&parakeet_acc_full_mbar[0]);")
      lines.append("#endif")

    emit_warp_specialized_tma_pipeline(
      n_stages,
      bk,
      ws_roles,
      ws_cluster,
      tuple(ws_ops_list),
      lambda stg, _kv, p: _emit_tcgen05_mma_step(stg, p, in_ws_mma_warp=True),
      lines,
      emit_epilogue=_emit_tcgen05_epilogue,
      emit_after_compute=_emit_tcgen05_ws_after_compute,
      async_empty_commit=True,
      async_acc_commit=True,
      acc_stages=acc_stages,
      k_start_expr=k_start_e,
      k_end_expr=k_end_e,
      k_var="parakeet_k0",
      idx_t="long long",
      pad="  ",
    )
  else:
    emit_ring_buffer_loop(
      rb_plan,
      _emit_ab_stage,
      lambda stg, p: _emit_tcgen05_mma_step(stg, p, in_ws_mma_warp=False),
      lines,
      pad="  ",
      has_async_stage=(not round_tf32_nonws) and (a_unit is not None or b_unit is not None),
      single_stage_indexed=True,
    )
    # Commit TMEM accumulator slot onto acc_full_mbar[0]
    lines.append(
      "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
    )
    fin_cond = (
      "(parakeet_tmem_cta_rank & 1u) == 0u && parakeet_ep_warp == 0 && parakeet_elect_one_sync()"
      if cta_group == 2
      else "parakeet_ep_warp == 0 && parakeet_elect_one_sync()"
    )
    lines.append(f"  if ({fin_cond}) {{")
    lines.append("    const unsigned int parakeet_cm_s = parakeet_smem_ptr_to_u32(&parakeet_acc_full_mbar[0]);")
    if cta_group == 2:
      lines.append(
        '    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\\n" '
        ':: "r"(parakeet_cm_s), "h"(parakeet_tmem_peer_mask) : "memory");'
      )
    else:
      lines.append(
        '    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" '
        ':: "r"(parakeet_cm_s) : "memory");'
      )
    lines.append("  }")
    lines.append("  parakeet_mbarrier_wait(&parakeet_acc_full_mbar[0], 0u);")
    lines.append("#else")
    lines.append("  __syncthreads();")
    lines.append("#endif")
    _emit_tcgen05_epilogue("  ")
    lines.append("  if (parakeet_elect_one_sync()) parakeet_mbarrier_arrive(&parakeet_acc_empty_mbar[0]);")

  # TMEM deallocation (with two-CTA dealloc mbarrier handoff for cta_group == 2)
  lines.append("  __syncthreads();")
  if cta_group == 2:
    lines.append(
      "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
    )
    lines.append("  if (parakeet_tid == 0) {")
    lines.append("    parakeet_mbarrier_arrive_cluster(&parakeet_tmem_dealloc_mbar, parakeet_tmem_cta_rank ^ 1u);")
    lines.append("    parakeet_mbarrier_wait(&parakeet_tmem_dealloc_mbar, 0u);")
    lines.append("  }")
    lines.append("  parakeet_cluster_sync();")
    lines.append("#endif")
  lines.append("  if (parakeet_ep_warp == 0) {")
  lines.append(
    "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
  )
  lines.append(
    f'    asm volatile("tcgen05.dealloc.cta_group::{cta_group}.sync.aligned.b32 %0, %1;\\n" '
    f':: "r"(parakeet_tmem_base), "r"({tmem_cols}u) : "memory");'
  )
  lines.append("#endif")
  lines.append("  }")
  lines.append("}")

  written = {s.buf.uid for s in ir.walk_stmts(plan.after) if isinstance(s, ir.Store)}
  shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in plan.shape]
  tc_static_smem = 0 if dynamic_smem_bytes > 0 else (n_stages * (a_size + b_size) * elem_bytes)
  tiled_info: dict = {
    "bm": bm,
    "bn": bn,
    "bk": bk,
    "tm": 4,
    "tn": 4,
    "threads": threads,
    "dynamic_smem_bytes": dynamic_smem_bytes,
    "static_smem_bytes": tc_static_smem,
    "regs_per_thread": 96,
    "elem_bytes": elem_bytes,
    "in_stages": n_stages,
    "epi_stages": budget.epi_stages,
    "acc_stages": acc_stages,
    "tmem_columns_used": tmem_cols,
    "acc_stage_stride_cols": acc_stride,
    "cta_group": cta_group,
    "barrier_kind": budget.barrier_kind,
    "ctas_per_sm": budget.ctas_per_sm,
    "matrix_unit": "tcgen05",
    "tcgen05_shape": cfg.tcgen05_shape,
    "mma_dtype": mma_dtype,
    "swizzle_group": tc_swizzle_group,
    "arch_accelerated": True,
    "shape": shape_meta,
  }
  if n_stages >= 2:
    tiled_info["cp_async_stages"] = n_stages
  if split_k_enabled:
    kd = plan.reduce.shape[0]
    sk_dict: dict = {
      "k_dim": ("c", int(kd.value)) if isinstance(kd, ir.Const) else ("v", kd.name),
      "out_buf_idx": split_k_out_buf,
    }
    if split_k_out_mask:
      sk_dict["out_buf_mask"] = split_k_out_mask
    tiled_info["split_k"] = sk_dict
  if tma_plan is not None:
    tma_cluster, ws_roles, uses_tma = tma_plan
    eff_cluster = ws_cluster if (use_ws_tma and ws_cluster is not None) else tma_cluster
    tiled_info["cluster_shape"] = eff_cluster.cluster_shape if (use_ws_tma or not uses_tma) else cfg.cluster_shape
    tiled_info["warp_roles"] = ws_roles
    tiled_info["tma_eligible"] = uses_tma
    tiled_info["uses_tma"] = bool(use_ws_tma)
    if use_ws_tma:
      tiled_info["threads"] = ws_roles.total_threads
      tiled_info["warp_specialized"] = True
      tiled_info["tma_descriptor_params"] = ("parakeet_tmap_a", "parakeet_tmap_b")
      tiled_info["tma_operands"] = ws_tma_ops
      if eff_cluster.is_clustered:
        tiled_info["launch_cluster"] = eff_cluster.cluster_dim
    elif cta_group == 2:
      tiled_info["cluster_shape"] = cfg.cluster_shape
      tiled_info["launch_cluster"] = (cfg.cluster_shape[0], cfg.cluster_shape[1], 1)
  elif cta_group == 2:
    tiled_info["cluster_shape"] = cfg.cluster_shape
    tiled_info["launch_cluster"] = (cfg.cluster_shape[0], cfg.cluster_shape[1], 1)

  if use_ws_tma or cta_group == 2 or tiled_info.get("launch_cluster") is not None:
    fb_cfg = replace(cfg, cta_group=1, tcgen05_m=cfg.bm, cluster_shape=(1, 1)) if cta_group == 2 else cfg
    fb_plan = emit_tcgen05_cuda_kernel(
      loop,
      plan,
      free,
      type(em)(),
      prelude,
      row_idx,
      col_idx,
      fold,
      init_val,
      mma_dtype=mma_dtype,
      profile=profile,
      max_buffers=max_buffers,
      allow_blas=False,
      warp_specialized=False,
      config=fb_cfg,
    )
    fb_tiled = fb_plan.extra["tiled"]
    tiled_info["non_cluster_fallback"] = {
      "source": fb_plan.source,
      "compiled": None,
      "threads": int(fb_tiled["threads"]),
      "dynamic_smem_bytes": int(fb_tiled.get("dynamic_smem_bytes", 0)),
      "bm": int(fb_tiled["bm"]),
      "bn": int(fb_tiled["bn"]),
      "bk": int(fb_tiled.get("bk", bk)),
      "arch_accelerated": bool(fb_plan.extra.get("arch_accelerated", True)),
    }

  _maybe_attach_dense_gemm(
    tiled_info,
    plan,
    fold,
    init_val,
    row_idx,
    col_idx,
    mma_dtype,
    allow_blas,
    em,
    scalars,
    bufs,
    a_unit,
    b_unit,
    profile,
  )
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": tiled_info, "arch_accelerated": True},
  )


# ---------------------------------------------------------------------------
# Hopper WGMMA & Blackwell tcgen05 FlashAttention QK / PV Helper Builders
# ---------------------------------------------------------------------------


def emit_wgmma_monoidal_qk_pv_helpers(
  mma_dtype: str = "float32",
  *,
  qk_n: int = 64,
  pv_n: int = 64,
) -> str:
  """Build Hopper SM90a ``wgmma`` device helpers for FlashAttention ``Q @ K^T``
  and ``P @ V`` tiles (``64 x 64`` TF32 across 1 warpgroup = 128 threads) with
  exact lane-for-lane simulation fallback."""
  if mma_dtype != "float32":
    raise ValueError(f"wgmma monoidal QK/PV helpers only support mma_dtype='float32' (TF32), got {mma_dtype!r}")
  if qk_n != 64 or pv_n != 64:
    raise ValueError(f"wgmma monoidal QK/PV helpers require qk_n == 64 and pv_n == 64, got ({qk_n}, {pv_n})")
  wgmma_k = 8
  ptx_ty = "tf32"

  def _make_reg_list(frag_var: str, n_cols: int) -> tuple[str, str]:
    n_tiles16 = n_cols // 16
    ops: list[str] = []
    for rk in range(n_tiles16):
      for e in range(8):
        ops.append(f'"+f"({frag_var}[{rk}][{e}])')
    n_regs = len(ops)
    phs = ", ".join(f"%{i}" for i in range(n_regs))
    return phs, ", ".join(ops)

  qk_tiles = qk_n // 16
  pv_tiles = pv_n // 16
  qk_phs, qk_ops = _make_reg_list("s_frag", qk_n)
  pv_phs, pv_ops = _make_reg_list("o_frag", pv_n)
  qk_nregs = qk_tiles * 8
  pv_nregs = pv_tiles * 8
  qk_tail = ", 1, 1, 1"

  return f"""__device__ __forceinline__ void parakeet_wgmma_flash_qk_64x{qk_n}(
    float s_frag[{qk_tiles}][8],
    const float* sh_q,
    int q_stride,
    const float* sh_k,
    int k_stride,
    int k_len) {{
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
  // Stage each 64 x 32 TF32 slice into 1024B-aligned 128B-swizzled slabs (Swizzle<3, 4, 3>: lbo=16, sbo=1024)
  // and batch 4 consecutive k=8 wgmma ops per barrier/commit (4x fewer barriers + RNA TF32 rounding).
  __align__(1024) __shared__ float cm_q[64 * 32];
  __align__(1024) __shared__ float cm_k[{qk_n} * 32];
  const int tid = (int)threadIdx.x;
  for (int tk = 0; tk < k_len; tk += 32) {{
    for (int idx = tid; idx < 64 * 32; idx += 128) {{
      const int r = idx >> 5;
      const int c = idx & 31;
      const int sc = c ^ ((r & 7) << 2);
      cm_q[r * 32 + sc] = (tk + c < k_len) ? parakeet_round_tf32_f32(sh_q[r * q_stride + tk + c]) : 0.0f;
    }}
    for (int idx = tid; idx < {qk_n} * 32; idx += 128) {{
      const int r = idx >> 5;
      const int c = idx & 31;
      const int sc = c ^ ((r & 7) << 2);
      cm_k[r * 32 + sc] = (tk + c < k_len) ? parakeet_round_tf32_f32(sh_k[r * k_stride + tk + c]) : 0.0f;
    }}
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");
    asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");
    #pragma unroll
    for (int sk = 0; sk < 32; sk += {wgmma_k}) {{
      if (tk + sk < k_len) {{
        const unsigned long long desc_q = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&cm_q[sk]), 16u, 1024u, 1u, 0u);
        const unsigned long long desc_k = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&cm_k[sk]), 16u, 1024u, 1u, 0u);
        asm volatile(
          "wgmma.mma_async.sync.aligned.m64n{qk_n}k{wgmma_k}.f32.{ptx_ty}.{ptx_ty} {{{qk_phs}}}, %{qk_nregs}, %{qk_nregs + 1}{qk_tail};\\n"
          : {qk_ops}
          : "l"(desc_q), "l"(desc_k));
      }}
    }}
    asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");
    __syncthreads();
  }}
#else
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31u);
  const int grp = lane >> 2;
  const int col = (lane & 3) * 2;
  const int r0 = warp * 16 + grp;
  const int r1 = r0 + 8;
  for (int kk = 0; kk < k_len; ++kk) {{
    const float q0 = sh_q[r0 * q_stride + kk];
    const float q1 = sh_q[r1 * q_stride + kk];
    #pragma unroll
    for (int rk = 0; rk < {qk_tiles}; ++rk) {{
      const int c0 = rk * 16 + col;
      const int c8 = c0 + 8;
      const float k0 = sh_k[c0 * k_stride + kk];
      const float k1 = sh_k[(c0 + 1) * k_stride + kk];
      const float k2 = sh_k[c8 * k_stride + kk];
      const float k3 = sh_k[(c8 + 1) * k_stride + kk];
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
    int p_stride,
    const float* sh_v,
    int v_stride,
    int n_len) {{
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
  // Stage P[64 x 32] and transposed K-major V^T[pv_n x 32] into 1024B-aligned 128B-swizzled slabs
  // and batch 4 consecutive k=8 wgmma ops per barrier/commit (4x fewer barriers + RNA TF32 rounding).
  __align__(1024) __shared__ float cm_p[64 * 32];
  __align__(1024) __shared__ float cm_vt[{pv_n} * 32];
  const int tid = (int)threadIdx.x;
  for (int tk = 0; tk < n_len; tk += 32) {{
    for (int idx = tid; idx < 64 * 32; idx += 128) {{
      const int r = idx >> 5;
      const int c = idx & 31;
      const int sc = c ^ ((r & 7) << 2);
      cm_p[r * 32 + sc] = (tk + c < n_len) ? parakeet_round_tf32_f32(sh_p[r * p_stride + tk + c]) : 0.0f;
    }}
    for (int idx = tid; idx < {pv_n} * 32; idx += 128) {{
      const int col_v = idx >> 5;
      const int c = idx & 31;
      const int sc = c ^ ((col_v & 7) << 2);
      cm_vt[col_v * 32 + sc] = (tk + c < n_len) ? parakeet_round_tf32_f32(sh_v[(tk + c) * v_stride + col_v]) : 0.0f;
    }}
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");
    asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");
    #pragma unroll
    for (int sk = 0; sk < 32; sk += {wgmma_k}) {{
      if (tk + sk < n_len) {{
        const unsigned long long desc_p = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&cm_p[sk]), 16u, 1024u, 1u, 0u);
        const unsigned long long desc_v = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&cm_vt[sk]), 16u, 1024u, 1u, 0u);
        asm volatile(
          "wgmma.mma_async.sync.aligned.m64n{pv_n}k{wgmma_k}.f32.{ptx_ty}.{ptx_ty} {{{pv_phs}}}, %{pv_nregs}, %{pv_nregs + 1}{qk_tail};\\n"
          : {pv_ops}
          : "l"(desc_p), "l"(desc_v));
      }}
    }}
    asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");
    __syncthreads();
  }}
#else
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31u);
  const int grp = lane >> 2;
  const int col = (lane & 3) * 2;
  const int r0 = warp * 16 + grp;
  const int r1 = r0 + 8;
  for (int kk = 0; kk < n_len; ++kk) {{
    const float p0 = sh_p[r0 * p_stride + kk];
    const float p1 = sh_p[r1 * p_stride + kk];
    #pragma unroll
    for (int rn = 0; rn < {pv_tiles}; ++rn) {{
      const int c0 = rn * 16 + col;
      const int c8 = c0 + 8;
      const float v0 = sh_v[kk * v_stride + c0];
      const float v1 = sh_v[kk * v_stride + c0 + 1];
      const float v2 = sh_v[kk * v_stride + c8];
      const float v3 = sh_v[kk * v_stride + c8 + 1];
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


def emit_tcgen05_monoidal_qk_pv_helpers(
  mma_dtype: str = "float32",
  *,
  qk_n: int = 64,
  pv_n: int = 64,
) -> str:
  """Build Blackwell SM100a ``tcgen05`` + TMEM device helpers for FlashAttention
  ``Q @ K^T`` and ``P @ V`` tiles (``64 x 64`` TF32) with exact lane-for-lane
  simulation fallback."""
  if mma_dtype != "float32":
    raise ValueError(f"tcgen05 monoidal QK/PV helpers only support mma_dtype='float32' (TF32), got {mma_dtype!r}")
  if qk_n != 64 or pv_n != 64:
    raise ValueError(f"tcgen05 monoidal QK/PV helpers require qk_n == 64 and pv_n == 64, got ({qk_n}, {pv_n})")
  tc_k = 8
  tc_kind = "tf32"
  qk_tiles = qk_n // 16
  pv_tiles = pv_n // 16
  # Both QK and PV stage B in K-major 32B-swizzled core-matrix slabs (a_major=0, b_major=0).
  idesc_qk = encode_tcgen05_inst_desc(64, qk_n, mma_dtype, a_major=0, b_major=0)
  idesc_pv = encode_tcgen05_inst_desc(64, pv_n, mma_dtype, a_major=0, b_major=0)
  ld_phs = ", ".join(f"%{i}" for i in range(32))
  ld_ops = ", ".join(f'"=f"(r[{i}])' for i in range(32))

  return f"""__device__ __forceinline__ void parakeet_tcgen05_flash_qk_64x{qk_n}(
    float s_frag[{qk_tiles}][8],
    const float* sh_q,
    int q_stride,
    const float* sh_k,
    int k_stride,
    int k_len,
    unsigned int tmem_addr,
    unsigned long long* acc_mbar,
    unsigned int acc_phase) {{
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  if (k_len <= 0) {{
    if (warp == 0 && parakeet_elect_one_sync()) parakeet_mbarrier_arrive(acc_mbar);
    parakeet_mbarrier_wait(acc_mbar, acc_phase);
    return;
  }}
  __align__(1024) __shared__ float cm_q[64 * 32];
  __align__(1024) __shared__ float cm_k[{qk_n} * 32];
  __shared__ unsigned long long step_mbar;
  if (tid == 0) parakeet_mbarrier_init(&step_mbar, 1u);
  __syncthreads();
  unsigned int step_phase = 0u;
  for (int tk = 0; tk < k_len; tk += 32) {{
    for (int idx = tid; idx < 64 * 32; idx += 128) {{
      const int r = idx >> 5;
      const int c = idx & 31;
      const int sc = c ^ ((r & 7) << 2);
      cm_q[r * 32 + sc] = (tk + c < k_len) ? parakeet_round_tf32_f32(sh_q[r * q_stride + tk + c]) : 0.0f;
    }}
    for (int idx = tid; idx < {qk_n} * 32; idx += 128) {{
      const int r = idx >> 5;
      const int c = idx & 31;
      const int sc = c ^ ((r & 7) << 2);
      cm_k[r * 32 + sc] = (tk + c < k_len) ? parakeet_round_tf32_f32(sh_k[r * k_stride + tk + c]) : 0.0f;
    }}
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");
    if (warp == 0 && parakeet_elect_one_sync()) {{
      #pragma unroll
      for (int sk = 0; sk < 32; sk += {tc_k}) {{
        if (tk + sk < k_len) {{
          const unsigned long long desc_q = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&cm_q[sk]), 16u, 1024u, 1u, 1u);
          const unsigned long long desc_k = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&cm_k[sk]), 16u, 1024u, 1u, 1u);
          const unsigned int en_d = (tk == 0 && sk == 0) ? 0u : 1u;
          asm volatile(
            "{{\\n .reg .pred p;\\n setp.ne.u32 p, %4, 0;\\n "
            "tcgen05.mma.cta_group::1.kind::{tc_kind} [%0], %1, %2, %3, p;\\n}}\\n"
            :: "r"(tmem_addr), "l"(desc_q), "l"(desc_k), "r"({idesc_qk}u), "r"(en_d) : "memory");
        }}
      }}
      const unsigned int st_s = parakeet_smem_ptr_to_u32(&step_mbar);
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" :: "r"(st_s) : "memory");
    }}
    parakeet_mbarrier_wait(&step_mbar, step_phase);
    step_phase ^= 1u;
    __syncthreads();
  }}
  if (tid == 0) parakeet_mbarrier_inval(&step_mbar);
  if (warp == 0 && parakeet_elect_one_sync()) {{
    const unsigned int cm_s = parakeet_smem_ptr_to_u32(acc_mbar);
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" :: "r"(cm_s) : "memory");
  }}
  parakeet_mbarrier_wait(acc_mbar, acc_phase);
  asm volatile("tcgen05.fence::after_thread_sync;\\n" ::: "memory");
  float r[32];
  // Layout F (M=64): warp w owns datapaths [32*w .. 32*w + 31].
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
  for (int kk = 0; kk < k_len; ++kk) {{
    const float q0 = sh_q[r0 * q_stride + kk];
    const float q1 = sh_q[r1 * q_stride + kk];
    #pragma unroll
    for (int rk = 0; rk < {qk_tiles}; ++rk) {{
      const int c0 = rk * 16 + col;
      const int c8 = c0 + 8;
      const float k0 = sh_k[c0 * k_stride + kk];
      const float k1 = sh_k[(c0 + 1) * k_stride + kk];
      const float k2 = sh_k[c8 * k_stride + kk];
      const float k3 = sh_k[(c8 + 1) * k_stride + kk];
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
    int p_stride,
    const float* sh_v,
    int v_stride,
    int n_len,
    unsigned int tmem_addr,
    unsigned long long* acc_mbar,
    unsigned int acc_phase) {{
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  if (n_len <= 0) {{
    if (warp == 0 && parakeet_elect_one_sync()) parakeet_mbarrier_arrive(acc_mbar);
    parakeet_mbarrier_wait(acc_mbar, acc_phase);
    return;
  }}
  __align__(1024) __shared__ float cm_p[64 * 32];
  __align__(1024) __shared__ float cm_vt[{pv_n} * 32];
  __shared__ unsigned long long step_mbar;
  if (tid == 0) parakeet_mbarrier_init(&step_mbar, 1u);
  __syncthreads();
  unsigned int step_phase = 0u;
  for (int tk = 0; tk < n_len; tk += 32) {{
    for (int idx = tid; idx < 64 * 32; idx += 128) {{
      const int r = idx >> 5;
      const int c = idx & 31;
      const int sc = c ^ ((r & 7) << 2);
      cm_p[r * 32 + sc] = (tk + c < n_len) ? parakeet_round_tf32_f32(sh_p[r * p_stride + tk + c]) : 0.0f;
    }}
    for (int idx = tid; idx < {pv_n} * 32; idx += 128) {{
      const int col_v = idx >> 5;
      const int c = idx & 31;
      const int sc = c ^ ((col_v & 7) << 2);
      cm_vt[col_v * 32 + sc] = (tk + c < n_len) ? parakeet_round_tf32_f32(sh_v[(tk + c) * v_stride + col_v]) : 0.0f;
    }}
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");
    if (warp == 0 && parakeet_elect_one_sync()) {{
      #pragma unroll
      for (int sk = 0; sk < 32; sk += {tc_k}) {{
        if (tk + sk < n_len) {{
          const unsigned long long desc_p = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&cm_p[sk]), 16u, 1024u, 1u, 1u);
          const unsigned long long desc_v = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&cm_vt[sk]), 16u, 1024u, 1u, 1u);
          const unsigned int en_d = (tk == 0 && sk == 0) ? 0u : 1u;
          asm volatile(
            "{{\\n .reg .pred p;\\n setp.ne.u32 p, %4, 0;\\n "
            "tcgen05.mma.cta_group::1.kind::{tc_kind} [%0], %1, %2, %3, p;\\n}}\\n"
            :: "r"(tmem_addr), "l"(desc_p), "l"(desc_v), "r"({idesc_pv}u), "r"(en_d) : "memory");
        }}
      }}
      const unsigned int st_s = parakeet_smem_ptr_to_u32(&step_mbar);
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" :: "r"(st_s) : "memory");
    }}
    parakeet_mbarrier_wait(&step_mbar, step_phase);
    step_phase ^= 1u;
    __syncthreads();
  }}
  if (tid == 0) parakeet_mbarrier_inval(&step_mbar);
  if (warp == 0 && parakeet_elect_one_sync()) {{
    const unsigned int cm_s = parakeet_smem_ptr_to_u32(acc_mbar);
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" :: "r"(cm_s) : "memory");
  }}
  parakeet_mbarrier_wait(acc_mbar, acc_phase);
  asm volatile("tcgen05.fence::after_thread_sync;\\n" ::: "memory");
  float r[32];
  // Layout F (M=64): warp w owns datapaths [32*w .. 32*w + 31].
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
  for (int kk = 0; kk < n_len; ++kk) {{
    const float p0 = sh_p[r0 * p_stride + kk];
    const float p1 = sh_p[r1 * p_stride + kk];
    #pragma unroll
    for (int rn = 0; rn < {pv_tiles}; ++rn) {{
      const int c0 = rn * 16 + col;
      const int c8 = c0 + 8;
      const float v0 = sh_v[kk * v_stride + c0];
      const float v1 = sh_v[kk * v_stride + c0 + 1];
      const float v2 = sh_v[kk * v_stride + c8];
      const float v3 = sh_v[kk * v_stride + c8 + 1];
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


__all__ = [
  "SMEM_DESC_SWIZZLE_32B",
  "SMEM_DESC_SWIZZLE_64B",
  "SMEM_DESC_SWIZZLE_128B",
  "SMEM_DESC_SWIZZLE_MAP",
  "SMEM_DESC_SWIZZLE_NONE",
  "TCGEN05_ACC_F32",
  "TCGEN05_DTYPE_BF16",
  "TCGEN05_DTYPE_F16",
  "TCGEN05_DTYPE_TF32",
  "Tcgen05Config",
  "WgmmaConfig",
  "WgmmaSmemDesc",
  "choose_tcgen05_config",
  "choose_wgmma_config",
  "emit_tcgen05_cuda_kernel",
  "emit_tcgen05_monoidal_qk_pv_helpers",
  "emit_wgmma_cuda_kernel",
  "emit_wgmma_monoidal_qk_pv_helpers",
  "emit_wgmma_smem_desc_helper",
  "encode_smem_matrix_desc",
  "encode_tcgen05_inst_desc",
  "cuda_modern_mma_mode",
  "modern_mma_enabled",
  "select_cuda_matrix_unit_backend",
  "select_modern_mma_kind",
  "smem_desc_swizzle_for_tile",
]
