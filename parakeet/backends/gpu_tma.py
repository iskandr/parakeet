"""SM90+ TMA tensor map caching, CTA cluster multicast planning, and warp-specialized
producer/consumer/epilogue GPU code generation.

Provides architecture-parameterized abstractions derived strictly from
:class:`~parakeet.target.TargetProfile` capabilities (never hardcoded to a
closed list of operators or payloads):

* :class:`TensorMapCache` & :class:`TensorMapDescriptor`: host-side bounded LRU
  cache for 128-byte aligned ``CUtensorMap`` descriptors with strict TMA
  alignment and swizzle validation (returning ``None`` cleanly for non-TMA
  inputs so dispatch falls back to uniform cooperative loads).
* :class:`WarpRolePlan` & :func:`choose_warp_role_plan`: splits CTA warps into
  epilogue, TMA producer, compute/MMA, and scheduler roles with warpgroup
  register reallocation budgets (``setmaxnreg.dec`` / ``setmaxnreg.inc``) for
  SM90 Hopper and TMEM-backed SM100 Blackwell architectures.
* :class:`ClusterPlan` & :func:`choose_cluster_plan`: derives ``(cluster_m,
  cluster_n)`` cluster geometry, CTA multicast masks, and expected TMA
  transaction byte counts from ``TargetProfile.max_cluster_size`` and
  ``TargetProfile.has_dsmem``.
* :func:`stage_supports_tma`: general IR eligibility predicate rejecting
  arbitrary fused prologues while accepting arbitrary downstream payloads
  (custom semirings, fused epilogues, FlashAttention KV streaming).
* :func:`emit_warp_specialized_tma_pipeline`: composable circular ``mbarrier``
  producer/consumer/epilogue emitter shared by both ``SharedTilePlan`` and
  ``MonoidalTilePlan``.
"""

from __future__ import annotations

import ctypes
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..ndtypes import ScalarType
from ..syntax import ir
from ..target import TargetProfile

# ---------------------------------------------------------------------------
# Exact NVIDIA CUDA Driver API constants (CUDA 12.0+ / Hopper SM90+ / Blackwell SM100+)
# ---------------------------------------------------------------------------

CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4

CU_TENSOR_MAP_DATA_TYPE_UINT8 = 0
CU_TENSOR_MAP_DATA_TYPE_UINT16 = 1
CU_TENSOR_MAP_DATA_TYPE_UINT32 = 2
CU_TENSOR_MAP_DATA_TYPE_INT32 = 3
CU_TENSOR_MAP_DATA_TYPE_UINT64 = 4
CU_TENSOR_MAP_DATA_TYPE_INT64 = 5
CU_TENSOR_MAP_DATA_TYPE_FLOAT16 = 6
CU_TENSOR_MAP_DATA_TYPE_FLOAT32 = 7
CU_TENSOR_MAP_DATA_TYPE_FLOAT64 = 8
CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 = 9
CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ = 10
CU_TENSOR_MAP_DATA_TYPE_TFLOAT32 = 11
CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ = 12

CU_TENSOR_MAP_INTERLEAVE_NONE = 0
CU_TENSOR_MAP_INTERLEAVE_16B = 1
CU_TENSOR_MAP_INTERLEAVE_32B = 2

CU_TENSOR_MAP_SWIZZLE_NONE = 0
CU_TENSOR_MAP_SWIZZLE_32B = 1
CU_TENSOR_MAP_SWIZZLE_64B = 2
CU_TENSOR_MAP_SWIZZLE_128B = 3
CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B = 4

CU_TENSOR_MAP_L2_PROMOTION_NONE = 0
CU_TENSOR_MAP_L2_PROMOTION_L2_64B = 1
CU_TENSOR_MAP_L2_PROMOTION_L2_128B = 2
CU_TENSOR_MAP_L2_PROMOTION_L2_256B = 3

CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0
CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA = 1

TMA_DESCRIPTOR_BYTES = 128
TMA_DESCRIPTOR_ALIGN = 128
TMA_GLOBAL_ALIGN = 16
TMA_MAX_BOX_DIM = 256
TMA_MAX_RANK = 5
TMA_MAX_ELEM_STRIDE = 8
TMA_MAX_GLOBAL_DIM = 1 << 32
TMA_MAX_GLOBAL_STRIDE = 1 << 40

# (dtype_name) -> (CUtensorMapDataType enum, element size in bytes)
TMA_DATA_TYPE_MAP: dict[str, tuple[int, int]] = {
  "uint8": (CU_TENSOR_MAP_DATA_TYPE_UINT8, 1),
  "int8": (CU_TENSOR_MAP_DATA_TYPE_UINT8, 1),
  "bool": (CU_TENSOR_MAP_DATA_TYPE_UINT8, 1),
  "uint16": (CU_TENSOR_MAP_DATA_TYPE_UINT16, 2),
  "int16": (CU_TENSOR_MAP_DATA_TYPE_UINT16, 2),
  "uint32": (CU_TENSOR_MAP_DATA_TYPE_UINT32, 4),
  "int32": (CU_TENSOR_MAP_DATA_TYPE_INT32, 4),
  "uint64": (CU_TENSOR_MAP_DATA_TYPE_UINT64, 8),
  "int64": (CU_TENSOR_MAP_DATA_TYPE_INT64, 8),
  "float16": (CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2),
  "float32": (CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4),
  "float64": (CU_TENSOR_MAP_DATA_TYPE_FLOAT64, 8),
  "bfloat16": (CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2),
  "float32_ftz": (CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ, 4),
  "tfloat32": (CU_TENSOR_MAP_DATA_TYPE_TFLOAT32, 4),
  "tf32": (CU_TENSOR_MAP_DATA_TYPE_TFLOAT32, 4),
  "tfloat32_ftz": (CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ, 4),
}

# (swizzle_key) -> (CUtensorMapSwizzle enum, max inner box width in bytes or 0 for unbounded)
TMA_SWIZZLE_MAP: dict[str | int, tuple[int, int]] = {
  "none": (CU_TENSOR_MAP_SWIZZLE_NONE, 0),
  "NONE": (CU_TENSOR_MAP_SWIZZLE_NONE, 0),
  "32b": (CU_TENSOR_MAP_SWIZZLE_32B, 32),
  "32B": (CU_TENSOR_MAP_SWIZZLE_32B, 32),
  "64b": (CU_TENSOR_MAP_SWIZZLE_64B, 64),
  "64B": (CU_TENSOR_MAP_SWIZZLE_64B, 64),
  "128b": (CU_TENSOR_MAP_SWIZZLE_128B, 128),
  "128B": (CU_TENSOR_MAP_SWIZZLE_128B, 128),
  "128b_32b": (CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B, 128),
  "128B_32B": (CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B, 128),
  CU_TENSOR_MAP_SWIZZLE_NONE: (CU_TENSOR_MAP_SWIZZLE_NONE, 0),
  CU_TENSOR_MAP_SWIZZLE_32B: (CU_TENSOR_MAP_SWIZZLE_32B, 32),
  CU_TENSOR_MAP_SWIZZLE_64B: (CU_TENSOR_MAP_SWIZZLE_64B, 64),
  CU_TENSOR_MAP_SWIZZLE_128B: (CU_TENSOR_MAP_SWIZZLE_128B, 128),
  CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B: (CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B, 128),
}

TensorMapKey = tuple[int, tuple[int, ...], tuple[int, ...], int, tuple[int, ...], tuple[int, ...], int]


def _normalize_dtype_name(elem_dtype: str | ScalarType) -> str:
  if isinstance(elem_dtype, ScalarType):
    return elem_dtype.name
  return str(elem_dtype).strip().lower()


def tma_swizzle_for_bytes(box_width_bytes: int) -> str | None:
  """Select the widest bank-conflict-free TMA swizzle mode matching ``box_width_bytes``.

  Returns ``None`` when ``box_width_bytes`` is not a positive multiple of 16 bytes.
  """
  w = int(box_width_bytes)
  if w < TMA_GLOBAL_ALIGN or (w % TMA_GLOBAL_ALIGN) != 0:
    return None
  if w == 128:
    return "128B"
  if w == 64:
    return "64B"
  if w == 32:
    return "32B"
  return "none"


@dataclass(frozen=True)
class TensorMapSpec:
  """Validated, normalized parameters for ``cuTensorMapEncodeTiled``."""

  dptr: int
  rank: int
  global_shape: tuple[int, ...]
  global_strides: tuple[int, ...]  # length == rank - 1 (byte strides for dims 1..rank-1)
  dtype_enum: int
  elem_bytes: int
  box_shape: tuple[int, ...]
  element_strides: tuple[int, ...]
  swizzle_enum: int

  @property
  def key(self) -> TensorMapKey:
    return (
      self.dptr,
      self.global_shape,
      self.global_strides,
      self.dtype_enum,
      self.box_shape,
      self.element_strides,
      self.swizzle_enum,
    )


def validate_tma_descriptor_args(
  dptr: int,
  global_shape: Sequence[int],
  global_strides: Sequence[int],
  elem_dtype: str | ScalarType,
  box_shape: Sequence[int],
  swizzle_mode: str | int = "128B",
  *,
  element_strides: Sequence[int] | None = None,
) -> TensorMapSpec | None:
  """Validate all CUDA TMA tiled tensor-map constraints.

  ``global_shape`` and ``box_shape`` are in TMA dimension order (dim 0 is the
  innermost contiguous dimension). ``global_strides`` may supply either the
  ``rank - 1`` outer byte strides required by ``cuTensorMapEncodeTiled`` or all
  ``rank`` byte strides (in which case ``global_strides[0]`` must equal
  ``elem_bytes``).

  Returns a normalized :class:`TensorMapSpec`, or ``None`` cleanly when any
  hardware constraint is violated so callers can fall back to cooperative loads.
  """
  addr = int(dptr)
  if addr <= 0 or (addr & (TMA_GLOBAL_ALIGN - 1)) != 0:
    return None

  dt_info = TMA_DATA_TYPE_MAP.get(_normalize_dtype_name(elem_dtype))
  if dt_info is None:
    return None
  dtype_enum, elem_bytes = dt_info

  swiz_key = swizzle_mode.strip() if isinstance(swizzle_mode, str) else swizzle_mode
  swiz_info = TMA_SWIZZLE_MAP.get(swiz_key)
  if swiz_info is None:
    return None
  swizzle_enum, swizzle_max_bytes = swiz_info

  g_shape = tuple(int(d) for d in global_shape)
  b_shape = tuple(int(b) for b in box_shape)
  rank = len(g_shape)
  if rank < 1 or rank > TMA_MAX_RANK or len(b_shape) != rank:
    return None

  for d in g_shape:
    if d < 1 or d > TMA_MAX_GLOBAL_DIM:
      return None

  for b in b_shape:
    if b < 1 or b > TMA_MAX_BOX_DIM:
      return None

  raw_strides = tuple(int(s) for s in global_strides)
  if rank == 1:
    if len(raw_strides) == 0:
      outer_strides: tuple[int, ...] = ()
    elif len(raw_strides) == 1 and raw_strides[0] == elem_bytes:
      outer_strides = ()
    else:
      return None
  else:
    if len(raw_strides) == rank - 1:
      outer_strides = raw_strides
    elif len(raw_strides) == rank:
      if raw_strides[0] != elem_bytes:
        return None
      outer_strides = raw_strides[1:]
    else:
      return None
    for s in outer_strides:
      if s < TMA_GLOBAL_ALIGN or (s & (TMA_GLOBAL_ALIGN - 1)) != 0 or s >= TMA_MAX_GLOBAL_STRIDE:
        return None

  if element_strides is None:
    e_strides = (1,) * rank
  else:
    e_strides = tuple(int(e) for e in element_strides)
    if len(e_strides) != rank or any(e < 1 or e > TMA_MAX_ELEM_STRIDE for e in e_strides):
      return None

  # Swizzle-compatible inner box width constraint: must be 16-byte aligned and <= swizzle span.
  box_width_bytes = b_shape[0] * elem_bytes
  if box_width_bytes < TMA_GLOBAL_ALIGN or (box_width_bytes % TMA_GLOBAL_ALIGN) != 0:
    return None
  if swizzle_max_bytes > 0 and box_width_bytes > swizzle_max_bytes:
    return None

  return TensorMapSpec(
    dptr=addr,
    rank=rank,
    global_shape=g_shape,
    global_strides=outer_strides,
    dtype_enum=dtype_enum,
    elem_bytes=elem_bytes,
    box_shape=b_shape,
    element_strides=e_strides,
    swizzle_enum=swizzle_enum,
  )


class TensorMapDescriptor:
  """128-byte aligned host-resident ``CUtensorMap`` descriptor."""

  __slots__ = ("_backing", "_offset", "address", "key", "spec")

  def __init__(self, spec: TensorMapSpec) -> None:
    # Over-allocate by 128 bytes so the descriptor view is always 128-byte aligned.
    backing = (ctypes.c_ubyte * (TMA_DESCRIPTOR_BYTES + TMA_DESCRIPTOR_ALIGN))()
    base = ctypes.addressof(backing)
    aligned = (base + TMA_DESCRIPTOR_ALIGN - 1) & ~(TMA_DESCRIPTOR_ALIGN - 1)
    self._backing = backing
    self._offset = aligned - base
    self.address: int = aligned
    self.spec: TensorMapSpec = spec
    self.key: TensorMapKey = spec.key

  @property
  def size(self) -> int:
    return TMA_DESCRIPTOR_BYTES

  def as_c_void_p(self) -> ctypes.c_void_p:
    return ctypes.c_void_p(self.address)

  def to_bytes(self) -> bytes:
    return ctypes.string_at(self.address, TMA_DESCRIPTOR_BYTES)


TensorMapEncoderFn = Callable[
  [
    int,  # out_addr (128-byte aligned CUtensorMap*)
    int,  # data_type enum
    int,  # rank
    int,  # global_addr (dptr)
    tuple[int, ...],  # global_dim
    tuple[int, ...],  # global_strides (len == rank - 1)
    tuple[int, ...],  # box_dim
    tuple[int, ...],  # element_strides
    int,  # interleave enum
    int,  # swizzle enum
    int,  # l2_promotion enum
    int,  # oob_fill enum
  ],
  int,
]


class TensorMapCache:
  """Bounded host-side LRU cache for 128-byte aligned TMA ``CUtensorMap`` descriptors.

  Keyed by ``(dptr, global_shape, global_strides, elem_dtype, box_shape, element_strides, swizzle_mode)``.
  Invalidates cleanly by device pointer, address range, shape, or full arena reset.
  """

  def __init__(
    self,
    encoder: TensorMapEncoderFn | None = None,
    *,
    max_entries: int = 256,
    interleave: int = CU_TENSOR_MAP_INTERLEAVE_NONE,
    l2_promotion: int = CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
    oob_fill: int = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
  ) -> None:
    if max_entries < 1:
      raise ValueError(f"max_entries must be >= 1, got {max_entries}")
    self._encoder = encoder
    self.max_entries = int(max_entries)
    self.interleave = int(interleave)
    self.l2_promotion = int(l2_promotion)
    self.oob_fill = int(oob_fill)
    self._entries: OrderedDict[TensorMapKey, TensorMapDescriptor] = OrderedDict()
    self._hits = 0
    self._misses = 0
    self._encodes = 0
    self._evictions = 0
    self._invalidations = 0

  @property
  def stats(self) -> dict[str, int]:
    return {
      "hits": self._hits,
      "misses": self._misses,
      "encodes": self._encodes,
      "evictions": self._evictions,
      "invalidations": self._invalidations,
      "size": len(self._entries),
      "max_entries": self.max_entries,
    }

  def __len__(self) -> int:
    return len(self._entries)

  def __contains__(self, key: object) -> bool:
    return key in self._entries

  def set_encoder(self, encoder: TensorMapEncoderFn | None) -> None:
    self._encoder = encoder

  def get_or_encode(
    self,
    dptr: int,
    global_shape: Sequence[int],
    global_strides: Sequence[int],
    elem_dtype: str | ScalarType,
    box_shape: Sequence[int],
    swizzle_mode: str | int = "128B",
    *,
    element_strides: Sequence[int] | None = None,
  ) -> TensorMapDescriptor | None:
    """Validate TMA constraints and return a cached or freshly encoded 128B-aligned descriptor.

    Returns ``None`` cleanly when constraints fail, no TMA encoder is available,
    or the driver encoder reports an error.
    """
    spec = validate_tma_descriptor_args(
      dptr,
      global_shape,
      global_strides,
      elem_dtype,
      box_shape,
      swizzle_mode,
      element_strides=element_strides,
    )
    if spec is None:
      return None

    key = spec.key
    existing = self._entries.get(key)
    if existing is not None:
      self._entries.move_to_end(key)
      self._hits += 1
      return existing

    if self._encoder is None:
      return None

    self._misses += 1
    desc = TensorMapDescriptor(spec)
    rc = int(
      self._encoder(
        desc.address,
        spec.dtype_enum,
        spec.rank,
        spec.dptr,
        spec.global_shape,
        spec.global_strides,
        spec.box_shape,
        spec.element_strides,
        self.interleave,
        spec.swizzle_enum,
        self.l2_promotion,
        self.oob_fill,
      )
    )
    if rc != 0:
      return None

    self._encodes += 1
    self._entries[key] = desc
    while len(self._entries) > self.max_entries:
      self._entries.popitem(last=False)
      self._evictions += 1
    return desc

  def invalidate_ptr(self, dptr: int) -> int:
    """Remove all cached tensor maps associated with device pointer ``dptr``."""
    target = int(dptr)
    to_drop = [k for k in self._entries if k[0] == target]
    for k in to_drop:
      del self._entries[k]
    self._invalidations += len(to_drop)
    return len(to_drop)

  def invalidate_range(self, base_dptr: int, nbytes: int) -> int:
    """Remove all cached tensor maps whose base pointer lies in ``[base_dptr, base_dptr + nbytes)``."""
    lo = int(base_dptr)
    hi = lo + max(0, int(nbytes))
    to_drop = [k for k in self._entries if lo <= k[0] < hi]
    for k in to_drop:
      del self._entries[k]
    self._invalidations += len(to_drop)
    return len(to_drop)

  def invalidate_shape(self, dptr: int, global_shape: Sequence[int]) -> int:
    """Remove cached tensor maps matching ``(dptr, global_shape)``."""
    target_ptr = int(dptr)
    target_shape = tuple(int(d) for d in global_shape)
    to_drop = [k for k in self._entries if k[0] == target_ptr and k[1] == target_shape]
    for k in to_drop:
      del self._entries[k]
    self._invalidations += len(to_drop)
    return len(to_drop)

  def clear(self) -> int:
    """Clear all cached descriptors (hooked into GPU arena release)."""
    n = len(self._entries)
    self._entries.clear()
    self._invalidations += n
    return n


# ---------------------------------------------------------------------------
# Warp-Specialized CTA Role Plan & CTA Cluster Multicast Plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WarpRolePlan:
  """Architecture-parameterized partition of CTA warps and register budgets.

  Warp ranges are laid out contiguously in warpgroup-aligned order:
  ``[epilogue | producer | compute | scheduler]``.
  """

  epilogue_warps: int
  producer_warps: int
  compute_warps: int
  scheduler_warps: int
  producer_regs: int
  consumer_regs: int
  total_threads: int
  uses_tmem: bool = False

  @property
  def total_warps(self) -> int:
    return self.total_threads // 32

  @property
  def is_specialized(self) -> bool:
    return self.producer_warps > 0 and self.compute_warps > 0

  @property
  def uses_setmaxnreg(self) -> bool:
    return (
      self.is_specialized
      and self.producer_regs > 0
      and self.consumer_regs > 0
      and self.producer_regs != self.consumer_regs
    )

  @property
  def epilogue_warp_range(self) -> tuple[int, int]:
    return (0, self.epilogue_warps)

  @property
  def producer_warp_range(self) -> tuple[int, int]:
    lo = self.epilogue_warps
    return (lo, lo + self.producer_warps)

  @property
  def compute_warp_range(self) -> tuple[int, int]:
    lo = self.epilogue_warps + self.producer_warps
    return (lo, lo + self.compute_warps)

  @property
  def scheduler_warp_range(self) -> tuple[int, int]:
    lo = self.epilogue_warps + self.producer_warps + self.compute_warps
    return (lo, lo + self.scheduler_warps)

  @property
  def low_reg_warp_range(self) -> tuple[int, int]:
    """Warpgroup-aligned range receiving ``setmaxnreg.dec<producer_regs>()``."""
    if not self.is_specialized:
      return (0, 0)
    if self.uses_tmem:
      return (self.epilogue_warps, self.total_warps)
    return self.producer_warp_range

  @property
  def high_reg_warp_range(self) -> tuple[int, int]:
    """Warpgroup-aligned range receiving ``setmaxnreg.inc<consumer_regs>()``."""
    if not self.is_specialized:
      return (0, self.total_warps)
    if self.uses_tmem:
      return self.epilogue_warp_range
    return self.compute_warp_range


def _clamp_reg_budget(target_regs: int, high_threads: int, low_threads: int, low_regs: int, max_sm_regs: int) -> int:
  """Clamp ``target_regs`` to an 8-register-aligned legal ``setmaxnreg`` count within SM capacity."""
  if max_sm_regs <= 0 or high_threads <= 0:
    return max(24, min(256, (target_regs // 8) * 8))
  avail = max_sm_regs - low_threads * low_regs
  per_thread = min(target_regs, avail // high_threads)
  aligned = (per_thread // 8) * 8
  return max(24, min(256, aligned))


def choose_warp_role_plan(
  profile: TargetProfile | None,
  *,
  default_threads: int = 256,
  compute_warpgroups: int = 2,
  allow_tmem: bool = True,
) -> WarpRolePlan:
  """Derive a :class:`WarpRolePlan` purely from ``TargetProfile`` capabilities.

  * Pre-Hopper CUDA (SM70/SM80/SM86/SM89), Metal, and CPU fall back cleanly to
    uniform cooperative warps (``producer_warps=0, epilogue_warps=0, scheduler_warps=0``).
  * SM90 Hopper (``supports_setmaxnreg=True, tmem_columns=0``) or register-resident
    SM100 kernels (``allow_tmem=False``) assign 1 producer warpgroup (4 warps at
    40 regs/thread) + 1-2 compute+epilogue warpgroups (4 or 8 warps at 232 regs/thread).
  * SM100 Blackwell TMEM kernels (``allow_tmem=True, supports_setmaxnreg=True,
    tmem_columns>0, scheduler_kind="clc"``) assign 1 TMEM epilogue warpgroup
    (4 warps at 232 regs/thread) + 1 service warpgroup (4 warps at 40 regs/thread:
    2 TMA producer warps, 1 dedicated ``tcgen05`` MMA warp, and 1 dedicated CLC
    scheduler warp).
  """
  uniform_warps = max(1, int(default_threads) // 32)
  if profile is None or profile.kind != "cuda" or profile.async_copy_kind != "tma" or not profile.supports_setmaxnreg:
    return WarpRolePlan(
      epilogue_warps=0,
      producer_warps=0,
      compute_warps=uniform_warps,
      scheduler_warps=0,
      producer_regs=0,
      consumer_regs=0,
      total_threads=uniform_warps * 32,
      uses_tmem=False,
    )

  max_sm_regs = (profile.register_file_bytes_per_sm // 4) if profile.register_file_bytes_per_sm > 0 else 65536
  prod_regs = 40

  # SM100+ Blackwell TMEM architecture: dedicated epilogue WG + TMA/MMA/CLC service WG
  if allow_tmem and profile.tmem_columns > 0:
    epi_warps = 4
    sched_warps = 1 if profile.scheduler_kind == "clc" else 0
    comp_warps = 1
    # Keep service warpgroup aligned to 4 warps (128 threads) for legal setmaxnreg
    prod_warps = 4 - comp_warps - sched_warps
    total_warps = epi_warps + prod_warps + comp_warps + sched_warps
    cons_regs = _clamp_reg_budget(232, epi_warps * 32, (total_warps - epi_warps) * 32, prod_regs, max_sm_regs)
    return WarpRolePlan(
      epilogue_warps=epi_warps,
      producer_warps=prod_warps,
      compute_warps=comp_warps,
      scheduler_warps=sched_warps,
      producer_regs=prod_regs,
      consumer_regs=cons_regs,
      total_threads=total_warps * 32,
      uses_tmem=True,
    )

  # SM90 Hopper register-file WGMMA architecture: 1 producer WG + 1 or 2 consumer compute WGs
  n_cwg = max(1, min(2, int(compute_warpgroups)))
  prod_warps = 4
  comp_warps = n_cwg * 4
  total_warps = prod_warps + comp_warps
  cons_regs = _clamp_reg_budget(232, comp_warps * 32, prod_warps * 32, prod_regs, max_sm_regs)
  return WarpRolePlan(
    epilogue_warps=0,
    producer_warps=prod_warps,
    compute_warps=comp_warps,
    scheduler_warps=0,
    producer_regs=prod_regs,
    consumer_regs=cons_regs,
    total_threads=total_warps * 32,
    uses_tmem=False,
  )


@dataclass(frozen=True)
class ClusterPlan:
  """CTA cluster geometry and TMA multicast parameters.

  Cluster dimensions map ``(cluster_x=cluster_m, cluster_y=cluster_n, cluster_z=1)``
  so linear ``cta_rank = cta_m + cta_n * cluster_m`` aligns directly with
  Blackwell 2-SM ``tcgen05.mma.cta_group::2`` peer pairing along ``clusterDim.x``.
  """

  cluster_m: int = 1
  cluster_n: int = 1
  cluster_z: int = 1
  uses_dsmem: bool = False
  uses_2sm_mma: bool = False

  @property
  def cluster_size(self) -> int:
    return self.cluster_m * self.cluster_n * self.cluster_z

  @property
  def cluster_shape(self) -> tuple[int, int]:
    return (self.cluster_m, self.cluster_n)

  @property
  def cluster_dim(self) -> tuple[int, int, int]:
    return (self.cluster_m, self.cluster_n, self.cluster_z)

  @property
  def is_clustered(self) -> bool:
    return self.cluster_size > 1

  @property
  def uses_multicast_a(self) -> bool:
    """True when row-side operands (A/Q) are TMA-multicast across ``cluster_n`` CTAs."""
    return self.uses_dsmem and self.cluster_n > 1

  @property
  def uses_multicast_b(self) -> bool:
    """True when column-side operands (B/K/V) are TMA-multicast across ``cluster_m`` CTAs."""
    return self.uses_dsmem and self.cluster_m > 1

  def cta_coords(self, cta_rank: int) -> tuple[int, int]:
    n_ctas = self.cluster_m * self.cluster_n
    r = int(cta_rank)
    if r < 0 or r >= n_ctas:
      raise ValueError(f"cta_rank {r} out of range for cluster ({self.cluster_m}, {self.cluster_n})")
    return (r % self.cluster_m, r // self.cluster_m)

  def multicast_mask_a(self, cta_rank: int) -> int:
    """16-bit CTA bitmask sharing the same row tile (same ``cta_m``, all ``cta_n``)."""
    cta_m, _cta_n = self.cta_coords(cta_rank)
    mask = 0
    for n in range(self.cluster_n):
      mask |= 1 << (cta_m + n * self.cluster_m)
    return mask

  def multicast_mask_b(self, cta_rank: int) -> int:
    """16-bit CTA bitmask sharing the same column tile (same ``cta_n``, all ``cta_m``)."""
    _cta_m, cta_n = self.cta_coords(cta_rank)
    mask = 0
    for m in range(self.cluster_m):
      mask |= 1 << (m + cta_n * self.cluster_m)
    return mask

  def multicast_mask_for_side(self, side: str, cta_rank: int) -> int:
    """16-bit multicast mask for a stage side (``"row"``, ``"col"``, ``"k"``, or ``"none"``)."""
    if side == "row":
      return self.multicast_mask_a(cta_rank)
    if side == "col":
      return self.multicast_mask_b(cta_rank)
    if side == "k":
      self.cta_coords(cta_rank)
      return (1 << (self.cluster_m * self.cluster_n)) - 1
    self.cta_coords(cta_rank)
    return 1 << int(cta_rank)

  def tma_expected_tx_bytes(self, *stage_bytes: int) -> int:
    """Total TMA transaction bytes expected on each CTA's stage ``mbarrier``."""
    return sum(max(0, int(b)) for b in stage_bytes)


def choose_cluster_plan(
  profile: TargetProfile | None,
  *,
  tiles_m: int | None = None,
  tiles_n: int | None = None,
  allow_2d: bool = True,
) -> ClusterPlan:
  """Derive a :class:`ClusterPlan` from ``TargetProfile`` capabilities and grid hints.

  Returns ``ClusterPlan(1, 1)`` on SM80/Metal/CPU or whenever grid dimensions
  cannot legally accommodate a cluster; returns ``(2, 1)``, ``(1, 2)``, or
  ``(2, 2)`` on SM90/SM100 when ``max_cluster_size`` and ``has_dsmem`` permit.
  """
  if (
    profile is None
    or profile.kind != "cuda"
    or profile.max_cluster_size < 2
    or not profile.has_dsmem
    or profile.async_copy_kind != "tma"
  ):
    return ClusterPlan(1, 1, 1, uses_dsmem=False, uses_2sm_mma=False)

  can_m2 = tiles_m is None or (int(tiles_m) >= 2 and int(tiles_m) % 2 == 0)
  can_n2 = allow_2d and (tiles_n is None or (int(tiles_n) >= 2 and int(tiles_n) % 2 == 0))
  has_2sm = profile.tmem_columns > 0

  if can_m2 and can_n2 and profile.max_cluster_size >= 4:
    return ClusterPlan(2, 2, 1, uses_dsmem=True, uses_2sm_mma=has_2sm)
  if can_m2:
    return ClusterPlan(2, 1, 1, uses_dsmem=True, uses_2sm_mma=has_2sm)
  if can_n2:
    return ClusterPlan(1, 2, 1, uses_dsmem=True, uses_2sm_mma=False)
  return ClusterPlan(1, 1, 1, uses_dsmem=False, uses_2sm_mma=False)


# ---------------------------------------------------------------------------
# General TMA Stage Eligibility Predicate (rejects fused prologues cleanly)
# ---------------------------------------------------------------------------


def _expr_is_affine_2d(
  expr: ir.Expr,
  d0_uid: int,
  d1_uid: int,
  local_defs: dict[int, ir.Expr],
  depth: int = 12,
) -> bool:
  """Return True if ``expr`` is an affine combination of stage coordinates ``(d0, d1)``."""
  if depth <= 0:
    return False
  if isinstance(expr, ir.Const):
    return True
  if isinstance(expr, ir.Cast):
    if expr.type.kind in ("i", "u") and expr.arg.type.kind in ("i", "u"):
      return _expr_is_affine_2d(expr.arg, d0_uid, d1_uid, local_defs, depth - 1)
    return False
  if isinstance(expr, ir.Var):
    if expr.uid in (d0_uid, d1_uid):
      return True
    if expr.uid in local_defs:
      return _expr_is_affine_2d(local_defs[expr.uid], d0_uid, d1_uid, local_defs, depth - 1)
    return True
  if isinstance(expr, ir.Prim):
    if expr.op in ("add", "sub") and len(expr.args) == 2:
      return all(_expr_is_affine_2d(a, d0_uid, d1_uid, local_defs, depth - 1) for a in expr.args)
    if expr.op == "mul" and len(expr.args) == 2:
      a, b = expr.args

      def _uses_coord(e: ir.Expr, d: int = 10) -> bool:
        if d <= 0:
          return True
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var):
            if x.uid in (d0_uid, d1_uid):
              return True
            if x.uid in local_defs and _uses_coord(local_defs[x.uid], d - 1):
              return True
        return False

      a_c = _uses_coord(a)
      b_c = _uses_coord(b)
      if a_c and b_c:
        return False
      return _expr_is_affine_2d(a, d0_uid, d1_uid, local_defs, depth - 1) and _expr_is_affine_2d(
        b, d0_uid, d1_uid, local_defs, depth - 1
      )
  return False


def stage_supports_tma(
  stage: ir.TileStage,
  unit_load: tuple[ir.Var, list[ir.Stmt], ir.Expr] | None,
  swizzle: str | int | None,
  *,
  box_shape: tuple[int, int] | None = None,
  smem_elem_bytes: int | None = None,
) -> bool:
  """Return ``True`` iff ``stage`` is a pure affine 2D global load eligible for
  raw TMA bulk tensor transfer under ``swizzle``.

  Returns ``False`` for any fused prologue expression (e.g. ``sin(a)``,
  ``relu(a)``, conditional masking, multi-load gathers) so non-TMA stages
  seamlessly fall back to uniform cooperative staging without restricting
  downstream user combiners or epilogues.
  """
  if unit_load is None or len(stage.index) != 2 or swizzle is None:
    return False

  swiz_key = swizzle.strip() if isinstance(swizzle, str) else swizzle
  swiz_info = TMA_SWIZZLE_MAP.get(swiz_key)
  if swiz_info is None:
    return False
  _swiz_enum, swiz_max_bytes = swiz_info

  # Inspect stage body: allow pure integer index-preparation assigns plus at most
  # one direct Load (or widening Cast(f16/bf16 -> f32) of Load) aliasing stage.value.
  local_defs: dict[int, ir.Expr] = {}
  load_assign_uid: int | None = None
  for s in stage.body:
    if isinstance(s, ir.Comment):
      continue
    if not isinstance(s, ir.Assign):
      return False
    if s.var.type.kind in ("i", "u"):
      for x in ir.walk_expr(s.value):
        if isinstance(x, (ir.Load, ir.RtCall)):
          return False
      local_defs[s.var.uid] = s.value
    else:
      rhs = s.value
      if isinstance(rhs, ir.Cast) and rhs.type == rhs.arg.type:
        rhs = rhs.arg
      elif isinstance(rhs, ir.Cast) and rhs.type.name == "float32" and rhs.arg.type.name in ("float16", "bfloat16"):
        rhs = rhs.arg
      if not isinstance(rhs, ir.Load) or load_assign_uid is not None:
        return False
      load_assign_uid = s.var.uid
      local_defs[s.var.uid] = s.value

  # Stage value must resolve directly to a single raw Load.
  # Widening Cast(f16/bf16 -> f32) is only allowed when the SMEM tile stores the
  # raw narrow source width (smem_elem_bytes == load elem_bytes, e.g. half/bf16 MMA).
  val: ir.Expr = stage.value
  widened_load = False
  for _ in range(8):
    if isinstance(val, ir.Var) and val.uid in local_defs:
      val = local_defs[val.uid]
    elif isinstance(val, ir.Cast) and val.type == val.arg.type:
      val = val.arg
    elif isinstance(val, ir.Cast) and val.type.name == "float32" and val.arg.type.name in ("float16", "bfloat16"):
      widened_load = True
      val = val.arg
    else:
      break
  if not isinstance(val, ir.Load):
    return False

  dt_info = TMA_DATA_TYPE_MAP.get(val.buf.type.elt.name)
  if dt_info is None:
    return False
  _dt_enum, elem_bytes = dt_info
  if smem_elem_bytes is not None and int(smem_elem_bytes) != elem_bytes:
    return False
  if widened_load and smem_elem_bytes is None:
    return False

  u_buf, _u_prep, u_idx = unit_load
  if u_buf.uid != val.buf.uid:
    return False

  d0_uid, d1_uid = stage.index[0].uid, stage.index[1].uid
  if not _expr_is_affine_2d(u_idx, d0_uid, d1_uid, local_defs):
    return False

  if box_shape is not None:
    if len(box_shape) != 2:
      return False
    b0, b1 = int(box_shape[0]), int(box_shape[1])
    if b0 < 1 or b0 > TMA_MAX_BOX_DIM or b1 < 1 or b1 > TMA_MAX_BOX_DIM:
      return False
    box_width_bytes = b0 * elem_bytes
    if box_width_bytes < TMA_GLOBAL_ALIGN or (box_width_bytes % TMA_GLOBAL_ALIGN) != 0:
      return False
    if swiz_max_bytes > 0 and box_width_bytes > swiz_max_bytes:
      return False

  return True


def _tma_dim_spec(expr: ir.Expr, scalar_names: set[str]) -> tuple[str, int | str] | None:
  """Encode a compile-time constant or 64-bit signed runtime scalar ``ir.Var``."""
  if isinstance(expr, ir.Const):
    return ("c", int(expr.value))
  if isinstance(expr, ir.Var) and expr.name in scalar_names:
    if expr.type.kind == "i" and expr.type.bits == 64:
      return ("v", expr.name)
    return None
  if isinstance(expr, ir.Cast) and expr.type.kind == "i" and expr.type.bits == 64:
    if expr.arg.type.kind == "i" and expr.arg.type.bits == 64:
      return _tma_dim_spec(expr.arg, scalar_names)
  return None


def _decompose_affine_2d(
  raw_idx: ir.Expr,
  prep_stmts: Sequence[ir.Stmt],
  fast_uid: int,
  slow_uid: int,
  scalar_names: set[str],
) -> tuple[tuple[str, int | str], tuple[str, int | str]] | None:
  """Decompose ``raw_idx`` into ``1 * fast_var + stride * slow_var + offset``.

  Returns ``(stride_spec, offset_spec)`` when ``raw_idx`` is an exact affine
  2D view whose ``stride`` and ``offset`` are each a constant or runtime scalar
  in ``scalar_names``; otherwise ``None`` so TMA falls back cleanly.
  """
  local_defs: dict[int, ir.Expr] = {}
  for s in prep_stmts:
    if isinstance(s, ir.Assign):
      local_defs[s.var.uid] = s.value

  def _add_spec(
    a: tuple[str, int | str] | None,
    b: tuple[str, int | str] | None,
  ) -> tuple[str, int | str] | None:
    if a is None or b is None:
      return None
    if a == ("c", 0):
      return b
    if b == ("c", 0):
      return a
    if a[0] == "c" and b[0] == "c":
      return ("c", int(a[1]) + int(b[1]))
    return None

  def _neg_spec(a: tuple[str, int | str] | None) -> tuple[str, int | str] | None:
    if a is None:
      return None
    if a[0] == "c":
      return ("c", -int(a[1]))
    return None

  def _visit(e: ir.Expr, depth: int = 16) -> tuple[int, tuple[str, int | str], tuple[str, int | str]] | None:
    if depth <= 0:
      return None
    if isinstance(e, ir.Const):
      return (0, ("c", 0), ("c", int(e.value)))
    if isinstance(e, ir.Cast):
      if e.type.kind == "i" and e.type.bits == 64 and e.arg.type.kind == "i" and e.arg.type.bits == 64:
        return _visit(e.arg, depth - 1)
      return None
    if isinstance(e, ir.Var):
      if e.uid == fast_uid:
        return (1, ("c", 0), ("c", 0))
      if e.uid == slow_uid:
        return (0, ("c", 1), ("c", 0))
      if e.uid in local_defs:
        return _visit(local_defs[e.uid], depth - 1)
      if e.name in scalar_names:
        if e.type.kind == "i" and e.type.bits == 64:
          return (0, ("c", 0), ("v", e.name))
        return None
      return None
    if isinstance(e, ir.Prim):
      if e.op == "add" and len(e.args) == 2:
        r0 = _visit(e.args[0], depth - 1)
        r1 = _visit(e.args[1], depth - 1)
        if r0 is None or r1 is None:
          return None
        st = _add_spec(r0[1], r1[1])
        off = _add_spec(r0[2], r1[2])
        if st is None or off is None:
          return None
        return (r0[0] + r1[0], st, off)
      if e.op == "sub" and len(e.args) == 2:
        r0 = _visit(e.args[0], depth - 1)
        r1 = _visit(e.args[1], depth - 1)
        if r0 is None or r1 is None:
          return None
        st = _add_spec(r0[1], _neg_spec(r1[1]))
        off = _add_spec(r0[2], _neg_spec(r1[2]))
        if st is None or off is None:
          return None
        return (r0[0] - r1[0], st, off)
      if e.op == "mul" and len(e.args) == 2:
        r0 = _visit(e.args[0], depth - 1)
        r1 = _visit(e.args[1], depth - 1)
        if r0 is None or r1 is None:
          return None
        for lhs, rhs in ((r0, r1), (r1, r0)):
          if lhs[0] == 0 and lhs[1] == ("c", 0):
            fac = lhs[2]
            if fac == ("c", 0):
              return (0, ("c", 0), ("c", 0))
            if fac == ("c", 1):
              return rhs
            if rhs[0] == 0 and rhs[1] == ("c", 1) and rhs[2] == ("c", 0):
              return (0, fac, ("c", 0))
            if fac[0] == "c":
              k = int(fac[1])
              if rhs[1][0] == "c" and rhs[2][0] == "c":
                return (rhs[0] * k, ("c", int(rhs[1][1]) * k), ("c", int(rhs[2][1]) * k))
        return None
    return None

  res = _visit(raw_idx)
  if res is None:
    return None
  fast_c, stride_spec, offset_spec = res
  if fast_c != 1 or stride_spec == ("c", 0):
    return None
  if stride_spec[0] == "c" and int(stride_spec[1]) <= 0:
    return None
  if offset_spec[0] == "c" and int(offset_spec[1]) < 0:
    return None
  return stride_spec, offset_spec


def extract_tma_2d_operand_meta(
  stage: ir.TileStage,
  unit_load: tuple[ir.Var, list[ir.Stmt], ir.Expr] | None,
  bufs: Sequence[ir.Var],
  scalars: Sequence[ir.Var],
  *,
  param_name: str,
  box_fast: int,
  box_slow: int,
  elem_dtype: str | ScalarType,
  swizzle_mode: str | int,
  d0_fast: bool,
) -> dict | None:
  """Extract runtime TMA descriptor launch metadata for a 2D ``TileStage``.

  Returns a canonical dict consumed identically by native ``cuda_rt`` descriptor
  packing, Python ``CuPyDriver`` launches, and ``SimulatorDriver`` TMA box copies,
  or ``None`` if any addressing or TMA constraint cannot be represented cleanly.
  """
  if unit_load is None or len(stage.index) != 2 or len(stage.shape) != 2:
    return None
  buf, prep_stmts, raw_idx = unit_load
  buf_idx = next((i for i, b in enumerate(bufs) if b.uid == buf.uid), -1)
  if buf_idx < 0:
    return None
  dtype_name = _normalize_dtype_name(elem_dtype)
  dt_info = TMA_DATA_TYPE_MAP.get(dtype_name)
  if dt_info is None:
    return None
  dtype_enum, elem_bytes = dt_info
  if (buf.type.elt.bits + 7) // 8 != elem_bytes:
    return None
  swiz_key = swizzle_mode.strip() if isinstance(swizzle_mode, str) else swizzle_mode
  swiz_info = TMA_SWIZZLE_MAP.get(swiz_key)
  if swiz_info is None:
    return None
  swizzle_enum, swiz_max = swiz_info
  b0, b1 = int(box_fast), int(box_slow)
  if b0 < 1 or b0 > TMA_MAX_BOX_DIM or b1 < 1 or b1 > TMA_MAX_BOX_DIM:
    return None
  box_bytes = b0 * elem_bytes
  if box_bytes < TMA_GLOBAL_ALIGN or (box_bytes % TMA_GLOBAL_ALIGN) != 0:
    return None
  if swiz_max > 0 and box_bytes > swiz_max:
    return None

  scalar_names = {v.name for v in scalars}
  fast_var = stage.index[0] if d0_fast else stage.index[1]
  slow_var = stage.index[1] if d0_fast else stage.index[0]
  dim0_expr = stage.shape[0] if d0_fast else stage.shape[1]
  dim1_expr = stage.shape[1] if d0_fast else stage.shape[0]
  dim0_spec = _tma_dim_spec(dim0_expr, scalar_names)
  dim1_spec = _tma_dim_spec(dim1_expr, scalar_names)
  if dim0_spec is None or dim1_spec is None:
    return None
  decomp = _decompose_affine_2d(raw_idx, prep_stmts, fast_var.uid, slow_var.uid, scalar_names)
  if decomp is None:
    return None
  stride_spec, offset_spec = decomp
  if stride_spec[0] == "c":
    stride_b = int(stride_spec[1]) * elem_bytes
    if stride_b < TMA_GLOBAL_ALIGN or (stride_b % TMA_GLOBAL_ALIGN) != 0:
      return None
  if offset_spec[0] == "c":
    off_e = int(offset_spec[1])
    if off_e < 0 or ((off_e * elem_bytes) % TMA_GLOBAL_ALIGN) != 0:
      return None
  swiz_label = (
    "none"
    if swizzle_enum == CU_TENSOR_MAP_SWIZZLE_NONE
    else (
      "32B"
      if swizzle_enum == CU_TENSOR_MAP_SWIZZLE_32B
      else (
        "64B"
        if swizzle_enum == CU_TENSOR_MAP_SWIZZLE_64B
        else ("128B_32B" if swizzle_enum == CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B else "128B")
      )
    )
  )
  return {
    "param_name": param_name,
    "buf_idx": buf_idx,
    "dtype": dtype_name,
    "dtype_enum": dtype_enum,
    "elem_bytes": elem_bytes,
    "swizzle": swiz_label,
    "swizzle_enum": swizzle_enum,
    "box0": b0,
    "box1": b1,
    "dim0": dim0_spec,
    "dim1": dim1_spec,
    "stride1": stride_spec,
    "offset": offset_spec,
    "elem_strides": (1, 1),
  }


# ---------------------------------------------------------------------------
# Warp-Specialized Producer / Consumer / Epilogue Circular-mbarrier Emitter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TmaStageOperand:
  """One TMA-streamed shared-memory operand in a warp-specialized pipeline."""

  name: str
  tmap_param: str
  smem_stage_expr: Callable[[str], str]
  coord0_expr: Callable[[str], str]
  coord1_expr: Callable[[str], str]
  stage_bytes: int
  side: str = "row"  # "row" | "col" | "k" | "none"


def emit_warp_specialized_tma_decls(
  in_stages: int,
  warp_roles: WarpRolePlan,
  lines: list[str],
  *,
  acc_stages: int = 1,
  mbar_prefix: str = "ab",
  pad: str = "  ",
) -> None:
  """Emit shared-memory ``mbarrier`` queue declarations for a warp-specialized CTA."""
  s = max(2, int(in_stages))
  lines.append(f"{pad}__shared__ unsigned long long {mbar_prefix}_full_mbar[{s}];")
  lines.append(f"{pad}__shared__ unsigned long long {mbar_prefix}_empty_mbar[{s}];")
  if warp_roles.uses_tmem:
    sa = max(1, int(acc_stages))
    lines.append(f"{pad}__shared__ unsigned long long parakeet_acc_full_mbar[{sa}];")
    lines.append(f"{pad}__shared__ unsigned long long parakeet_acc_empty_mbar[{sa}];")


def emit_warp_specialized_tma_pipeline(
  in_stages: int,
  step: int,
  warp_roles: WarpRolePlan,
  cluster: ClusterPlan,
  operands: Sequence[TmaStageOperand],
  emit_compute: Callable[[str, str, str], None],
  lines: list[str],
  *,
  emit_epilogue: Callable[[str], None] | None = None,
  emit_scheduler: Callable[[str], None] | None = None,
  emit_before_compute: Callable[[str], None] | None = None,
  emit_after_compute: Callable[[str], None] | None = None,
  emit_tile_coords: Callable[[str, str], None] | None = None,
  async_empty_commit: bool = False,
  async_acc_commit: bool = False,
  acc_stages: int = 1,
  persistent_tiles: bool = False,
  total_tiles_expr: str = "1LL",
  k_start_expr: str = "0LL",
  k_end_expr: str = "parakeet_K",
  k_var: str = "parakeet_k0",
  idx_t: str = "long long",
  mbar_prefix: str = "ab",
  emit_decls: bool = True,
  pad: str = "  ",
) -> None:
  """Emit a complete SM90/SM100 warp-specialized TMA producer/consumer/epilogue
  circular ``mbarrier`` pipeline, with optional persistent multi-tile 2-stage
  TMEM accumulator ping-pong (``persistent_tiles=True, acc_stages >= 2``).

  Works uniformly for arbitrary ``SharedTilePlan`` compute payloads (Tensor Core
  GEMM, custom semirings, fused epilogues) AND ``MonoidalTilePlan`` streaming
  loops (FlashAttention KV streaming).
  """
  if not warp_roles.is_specialized:
    raise ValueError("emit_warp_specialized_tma_pipeline requires a specialized WarpRolePlan")
  s_in = max(2, int(in_stages))
  sa = max(1, int(acc_stages))
  use_persistent_tmem = bool(persistent_tiles and warp_roles.uses_tmem)
  if use_persistent_tmem and emit_tile_coords is None:
    raise ValueError("emit_warp_specialized_tma_pipeline with persistent_tiles=True requires emit_tile_coords")
  tx_bytes = cluster.tma_expected_tx_bytes(*(op.stage_bytes for op in operands))

  if emit_decls:
    emit_warp_specialized_tma_decls(s_in, warp_roles, lines, acc_stages=sa, mbar_prefix=mbar_prefix, pad=pad)

  has_mcast_row = cluster.uses_multicast_a and any(op.side == "row" for op in operands)
  has_mcast_col = cluster.uses_multicast_b and any(op.side == "col" for op in operands)
  has_mcast_k = cluster.uses_dsmem and cluster.cluster_size > 1 and any(op.side == "k" for op in operands)
  any_mcast = has_mcast_row or has_mcast_col or has_mcast_k

  comp_warps = warp_roles.compute_warps
  prod_lo, prod_hi = warp_roles.producer_warp_range
  comp_lo, comp_hi = warp_roles.compute_warp_range
  epi_lo, epi_hi = warp_roles.epilogue_warp_range
  sched_lo, sched_hi = warp_roles.scheduler_warp_range

  lines.append(f"{pad}const int parakeet_warp_id = (int)(parakeet_tid >> 5);")
  if cluster.is_clustered:
    lines.append(f"{pad}const unsigned int parakeet_cta_rank = parakeet_cluster_rank();")
    lines.append(f"{pad}const unsigned int parakeet_cta_m = parakeet_cta_rank % {cluster.cluster_m}u;")
    lines.append(f"{pad}const unsigned int parakeet_cta_n = parakeet_cta_rank / {cluster.cluster_m}u;")

  # Single-thread TMA tensor-map prefetch + mbarrier initialization
  lines.append(f"{pad}if (parakeet_tid == 0) {{")
  seen_tmaps: set[str] = set()
  for op in operands:
    if op.tmap_param not in seen_tmaps:
      seen_tmaps.add(op.tmap_param)
      lines.append(f"{pad}  parakeet_tma_prefetch_desc({op.tmap_param});")
  lines.append(f"{pad}  unsigned int parakeet_empty_cnt = {comp_warps}u;")
  if has_mcast_row:
    lines.append(f"{pad}  if (parakeet_cta_n == 0u) parakeet_empty_cnt += {(cluster.cluster_n - 1) * comp_warps}u;")
  if has_mcast_col:
    lines.append(f"{pad}  if (parakeet_cta_m == 0u) parakeet_empty_cnt += {(cluster.cluster_m - 1) * comp_warps}u;")
  if has_mcast_k:
    lines.append(
      f"{pad}  if (parakeet_cta_rank == 0u) parakeet_empty_cnt += {(cluster.cluster_size - 1) * comp_warps}u;"
    )
  lines.append(f"{pad}  #pragma unroll")
  lines.append(f"{pad}  for (int parakeet_ms = 0; parakeet_ms < {s_in}; ++parakeet_ms) {{")
  lines.append(f"{pad}    parakeet_mbarrier_init(&{mbar_prefix}_full_mbar[parakeet_ms], 1u);")
  lines.append(f"{pad}    parakeet_mbarrier_init(&{mbar_prefix}_empty_mbar[parakeet_ms], parakeet_empty_cnt);")
  lines.append(f"{pad}  }}")
  if warp_roles.uses_tmem:
    lines.append(f"{pad}  #pragma unroll")
    lines.append(f"{pad}  for (int parakeet_as = 0; parakeet_as < {sa}; ++parakeet_as) {{")
    lines.append(f"{pad}    parakeet_mbarrier_init(&parakeet_acc_full_mbar[parakeet_as], {comp_warps}u);")
    lines.append(
      f"{pad}    parakeet_mbarrier_init(&parakeet_acc_empty_mbar[parakeet_as], {max(1, warp_roles.epilogue_warps)}u);"
    )
    lines.append(f"{pad}  }}")
  lines.append(f"{pad}}}")
  if cluster.is_clustered:
    lines.append(f"{pad}parakeet_fence_mbarrier_init_cluster();")
    lines.append(f"{pad}parakeet_cluster_sync();")
  else:
    lines.append(f"{pad}__syncthreads();")

  full_mask_k = (1 << (cluster.cluster_m * cluster.cluster_n)) - 1

  def _emit_producer_k_loop(p: str) -> None:
    lines.append(f"{p}for ({idx_t} {k_var} = {k_start_expr}; {k_var} < {k_end_expr}; {k_var} += {step}) {{")
    lines.append(f"{p}  if (parakeet_prod_iter >= {s_in}) {{")
    lines.append(f"{p}    parakeet_mbarrier_wait(&{mbar_prefix}_empty_mbar[parakeet_prod_stage], parakeet_prod_phase);")
    lines.append(f"{p}  }}")
    lines.append(f"{p}  parakeet_mbarrier_expect_tx(&{mbar_prefix}_full_mbar[parakeet_prod_stage], {tx_bytes}u);")
    for op in operands:
      dst_smem = op.smem_stage_expr("parakeet_prod_stage")
      c0 = op.coord0_expr(k_var)
      c1 = op.coord1_expr(k_var)
      mbar_ptr = f"&{mbar_prefix}_full_mbar[parakeet_prod_stage]"
      if op.side == "row" and has_mcast_row:
        lines.append(f"{p}  if (parakeet_cta_n == 0u) {{")
        lines.append(
          f"{p}    parakeet_tma_load_2d_mcast({dst_smem}, {op.tmap_param}, (int)({c0}), (int)({c1}), {mbar_ptr}, parakeet_mcast_row);"
        )
        lines.append(f"{p}  }}")
      elif op.side == "col" and has_mcast_col:
        lines.append(f"{p}  if (parakeet_cta_m == 0u) {{")
        lines.append(
          f"{p}    parakeet_tma_load_2d_mcast({dst_smem}, {op.tmap_param}, (int)({c0}), (int)({c1}), {mbar_ptr}, parakeet_mcast_col);"
        )
        lines.append(f"{p}  }}")
      elif op.side == "k" and has_mcast_k:
        lines.append(f"{p}  if (parakeet_cta_rank == 0u) {{")
        lines.append(
          f"{p}    parakeet_tma_load_2d_mcast({dst_smem}, {op.tmap_param}, (int)({c0}), (int)({c1}), {mbar_ptr}, (unsigned short){full_mask_k}u);"
        )
        lines.append(f"{p}  }}")
      else:
        lines.append(f"{p}  parakeet_tma_load_2d({dst_smem}, {op.tmap_param}, (int)({c0}), (int)({c1}), {mbar_ptr});")
    lines.append(f"{p}  ++parakeet_prod_iter;")
    lines.append(f"{p}  if (++parakeet_prod_stage == {s_in}) {{")
    lines.append(f"{p}    parakeet_prod_stage = 0;")
    lines.append(f"{p}    if (parakeet_prod_iter > {s_in}) parakeet_prod_phase ^= 1u;")
    lines.append(f"{p}  }}")
    lines.append(f"{p}}}")

  def _emit_producer_loop(p: str) -> None:
    lines.append(f"{p}if (parakeet_warp_id == {prod_lo} && parakeet_elect_one_sync()) {{")
    lines.append(f"{p}  int parakeet_prod_stage = 0;")
    lines.append(f"{p}  unsigned int parakeet_prod_phase = 0u;")
    lines.append(f"{p}  int parakeet_prod_iter = 0;")
    base_mask_a = sum(1 << (n * cluster.cluster_m) for n in range(cluster.cluster_n))
    base_mask_b = (1 << cluster.cluster_m) - 1
    if has_mcast_row:
      lines.append(
        f"{p}  const unsigned short parakeet_mcast_row = (unsigned short)({base_mask_a}u << parakeet_cta_m);"
      )
    if has_mcast_col:
      lines.append(
        f"{p}  const unsigned short parakeet_mcast_col = (unsigned short)({base_mask_b}u << (parakeet_cta_n * {cluster.cluster_m}u));"
      )
    if use_persistent_tmem:
      assert emit_tile_coords is not None
      lines.append(
        f"{p}  for ({idx_t} parakeet_tile_id = parakeet_blk; parakeet_tile_id < {total_tiles_expr}; "
        f"parakeet_tile_id += ({idx_t})gridDim.x) {{"
      )
      emit_tile_coords("parakeet_tile_id", p + "    ")
      _emit_producer_k_loop(p + "    ")
      lines.append(f"{p}  }}")
    else:
      _emit_producer_k_loop(p + "  ")
    lines.append(f"{p}}}")

  def _emit_consumer_k_loop(p: str) -> None:
    lines.append(f"{p}for ({idx_t} {k_var} = {k_start_expr}; {k_var} < {k_end_expr}; {k_var} += {step}) {{")
    lines.append(f"{p}  parakeet_mbarrier_wait(&{mbar_prefix}_full_mbar[parakeet_cons_stage], parakeet_cons_phase);")
    emit_compute("parakeet_cons_stage", k_var, p + "  ")
    if not async_empty_commit:
      lines.append(f"{p}  __syncwarp();")
      lines.append(f"{p}  if (parakeet_elect_one_sync()) {{")
      lines.append(f"{p}    parakeet_mbarrier_arrive(&{mbar_prefix}_empty_mbar[parakeet_cons_stage]);")
      if has_mcast_row:
        lines.append(
          f"{p}    if (parakeet_cta_n != 0u) parakeet_mbarrier_arrive_cluster(&{mbar_prefix}_empty_mbar[parakeet_cons_stage], parakeet_cta_m);"
        )
      if has_mcast_col:
        lines.append(
          f"{p}    if (parakeet_cta_m != 0u) parakeet_mbarrier_arrive_cluster(&{mbar_prefix}_empty_mbar[parakeet_cons_stage], parakeet_cta_n * {cluster.cluster_m}u);"
        )
      if has_mcast_k:
        lines.append(
          f"{p}    if (parakeet_cta_rank != 0u) parakeet_mbarrier_arrive_cluster(&{mbar_prefix}_empty_mbar[parakeet_cons_stage], 0u);"
        )
      lines.append(f"{p}  }}")
    lines.append(f"{p}  if (++parakeet_cons_stage == {s_in}) {{")
    lines.append(f"{p}    parakeet_cons_stage = 0;")
    lines.append(f"{p}    parakeet_cons_phase ^= 1u;")
    lines.append(f"{p}  }}")
    lines.append(f"{p}}}")

  def _emit_consumer_loop(p: str) -> None:
    lines.append(f"{p}int parakeet_cons_stage = 0;")
    lines.append(f"{p}unsigned int parakeet_cons_phase = 0u;")
    _emit_consumer_k_loop(p)

  if warp_roles.uses_tmem:
    # SM100 Blackwell split: WG0 = high-reg epilogue, WG1 = low-reg (TMA producer + MMA + CLC scheduler)
    lines.append(f"{pad}if (parakeet_warp_id >= {epi_lo} && parakeet_warp_id < {epi_hi}) {{")
    if warp_roles.uses_setmaxnreg:
      lines.append(f"{pad}  parakeet_setmaxnreg_inc<{warp_roles.consumer_regs}>();")
    if use_persistent_tmem:
      assert emit_tile_coords is not None
      lines.append(f"{pad}  int parakeet_acc_stage = 0;")
      lines.append(f"{pad}  unsigned int parakeet_epi_phase = 0u;")
      lines.append(
        f"{pad}  for ({idx_t} parakeet_tile_id = parakeet_blk; parakeet_tile_id < {total_tiles_expr}; "
        f"parakeet_tile_id += ({idx_t})gridDim.x) {{"
      )
      emit_tile_coords("parakeet_tile_id", pad + "    ")
      lines.append(
        f"{pad}    const unsigned int parakeet_tmem_stage_addr = parakeet_tmem_base "
        "+ (unsigned int)parakeet_acc_stage * PARAKEET_ACC_STAGE_STRIDE_COLS;"
      )
      lines.append(f"{pad}    parakeet_mbarrier_wait(&parakeet_acc_full_mbar[parakeet_acc_stage], parakeet_epi_phase);")
      if emit_epilogue is not None:
        emit_epilogue(pad + "    ")
      lines.append(f"{pad}    __syncwarp();")
      lines.append(
        f"{pad}    if (parakeet_elect_one_sync()) parakeet_mbarrier_arrive(&parakeet_acc_empty_mbar[parakeet_acc_stage]);"
      )
      lines.append(f"{pad}    if (++parakeet_acc_stage == {sa}) {{")
      lines.append(f"{pad}      parakeet_acc_stage = 0;")
      lines.append(f"{pad}      parakeet_epi_phase ^= 1u;")
      lines.append(f"{pad}    }}")
      lines.append(f"{pad}  }}")
    else:
      lines.append(f"{pad}  parakeet_mbarrier_wait(&parakeet_acc_full_mbar[0], 0u);")
      if emit_epilogue is not None:
        emit_epilogue(pad + "  ")
      lines.append(f"{pad}  __syncwarp();")
      lines.append(f"{pad}  if (parakeet_elect_one_sync()) parakeet_mbarrier_arrive(&parakeet_acc_empty_mbar[0]);")
    lines.append(f"{pad}}} else {{")
    if warp_roles.uses_setmaxnreg:
      lines.append(f"{pad}  parakeet_setmaxnreg_dec<{warp_roles.producer_regs}>();")
    lines.append(f"{pad}  if (parakeet_warp_id >= {prod_lo} && parakeet_warp_id < {prod_hi}) {{")
    _emit_producer_loop(pad + "    ")
    lines.append(f"{pad}  }} else if (parakeet_warp_id >= {comp_lo} && parakeet_warp_id < {comp_hi}) {{")
    if use_persistent_tmem:
      lines.append(f"{pad}    int parakeet_cons_stage = 0;")
      lines.append(f"{pad}    unsigned int parakeet_cons_phase = 0u;")
      lines.append(f"{pad}    int parakeet_acc_stage = 0;")
      lines.append(f"{pad}    unsigned int parakeet_acc_empty_phase = 0u;")
      lines.append(f"{pad}    int parakeet_tile_iter = 0;")
      lines.append(
        f"{pad}    for ({idx_t} parakeet_tile_id = parakeet_blk; parakeet_tile_id < {total_tiles_expr}; "
        f"parakeet_tile_id += ({idx_t})gridDim.x) {{"
      )
      lines.append(f"{pad}      if (parakeet_tile_iter >= {sa}) {{")
      lines.append(
        f"{pad}        parakeet_mbarrier_wait(&parakeet_acc_empty_mbar[parakeet_acc_stage], parakeet_acc_empty_phase);"
      )
      lines.append(f"{pad}      }}")
      lines.append(
        f"{pad}      const unsigned int parakeet_tmem_stage_addr = parakeet_tmem_base "
        "+ (unsigned int)parakeet_acc_stage * PARAKEET_ACC_STAGE_STRIDE_COLS;"
      )
      if emit_before_compute is not None:
        emit_before_compute(pad + "      ")
      _emit_consumer_k_loop(pad + "      ")
      if emit_after_compute is not None:
        emit_after_compute(pad + "      ")
      if not async_acc_commit:
        lines.append(f"{pad}      __syncwarp();")
        lines.append(
          f"{pad}      if (parakeet_elect_one_sync()) parakeet_mbarrier_arrive(&parakeet_acc_full_mbar[parakeet_acc_stage]);"
        )
      lines.append(f"{pad}      ++parakeet_tile_iter;")
      lines.append(f"{pad}      if (++parakeet_acc_stage == {sa}) {{")
      lines.append(f"{pad}        parakeet_acc_stage = 0;")
      lines.append(f"{pad}        if (parakeet_tile_iter > {sa}) parakeet_acc_empty_phase ^= 1u;")
      lines.append(f"{pad}      }}")
      lines.append(f"{pad}    }}")
    else:
      if emit_before_compute is not None:
        emit_before_compute(pad + "    ")
      _emit_consumer_loop(pad + "    ")
      if emit_after_compute is not None:
        emit_after_compute(pad + "    ")
      if not async_acc_commit:
        lines.append(f"{pad}    __syncwarp();")
        lines.append(f"{pad}    if (parakeet_elect_one_sync()) parakeet_mbarrier_arrive(&parakeet_acc_full_mbar[0]);")
    if warp_roles.scheduler_warps > 0:
      lines.append(f"{pad}  }} else if (parakeet_warp_id >= {sched_lo} && parakeet_warp_id < {sched_hi}) {{")
      if emit_scheduler is not None:
        emit_scheduler(pad + "    ")
      else:
        lines.append(f"{pad}    /* Dedicated CLC tile scheduler warp */")
    lines.append(f"{pad}  }}")
    lines.append(f"{pad}}}")
  else:
    # SM90 Hopper split: WG0 = low-reg TMA producer, WG1..2 = high-reg compute + epilogue
    lines.append(f"{pad}if (parakeet_warp_id >= {prod_lo} && parakeet_warp_id < {prod_hi}) {{")
    if warp_roles.uses_setmaxnreg:
      lines.append(f"{pad}  parakeet_setmaxnreg_dec<{warp_roles.producer_regs}>();")
    _emit_producer_loop(pad + "  ")
    lines.append(f"{pad}}} else if (parakeet_warp_id >= {comp_lo} && parakeet_warp_id < {comp_hi}) {{")
    if warp_roles.uses_setmaxnreg:
      lines.append(f"{pad}  parakeet_setmaxnreg_inc<{warp_roles.consumer_regs}>();")
    if emit_before_compute is not None:
      emit_before_compute(pad + "  ")
    _emit_consumer_loop(pad + "  ")
    if emit_after_compute is not None:
      emit_after_compute(pad + "  ")
    if emit_epilogue is not None:
      emit_epilogue(pad + "  ")
    lines.append(f"{pad}}}")

  if cluster.is_clustered and any_mcast:
    lines.append(f"{pad}parakeet_cluster_sync();")


__all__ = [
  "CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION",
  "CU_TENSOR_MAP_DATA_TYPE_BFLOAT16",
  "CU_TENSOR_MAP_DATA_TYPE_FLOAT16",
  "CU_TENSOR_MAP_DATA_TYPE_FLOAT32",
  "CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ",
  "CU_TENSOR_MAP_DATA_TYPE_FLOAT64",
  "CU_TENSOR_MAP_DATA_TYPE_INT32",
  "CU_TENSOR_MAP_DATA_TYPE_INT64",
  "CU_TENSOR_MAP_DATA_TYPE_TFLOAT32",
  "CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ",
  "CU_TENSOR_MAP_DATA_TYPE_UINT8",
  "CU_TENSOR_MAP_DATA_TYPE_UINT16",
  "CU_TENSOR_MAP_DATA_TYPE_UINT32",
  "CU_TENSOR_MAP_DATA_TYPE_UINT64",
  "CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA",
  "CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE",
  "CU_TENSOR_MAP_INTERLEAVE_16B",
  "CU_TENSOR_MAP_INTERLEAVE_32B",
  "CU_TENSOR_MAP_INTERLEAVE_NONE",
  "CU_TENSOR_MAP_L2_PROMOTION_L2_64B",
  "CU_TENSOR_MAP_L2_PROMOTION_L2_128B",
  "CU_TENSOR_MAP_L2_PROMOTION_L2_256B",
  "CU_TENSOR_MAP_L2_PROMOTION_NONE",
  "CU_TENSOR_MAP_SWIZZLE_32B",
  "CU_TENSOR_MAP_SWIZZLE_64B",
  "CU_TENSOR_MAP_SWIZZLE_128B",
  "CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B",
  "CU_TENSOR_MAP_SWIZZLE_NONE",
  "TMA_DATA_TYPE_MAP",
  "TMA_DESCRIPTOR_ALIGN",
  "TMA_DESCRIPTOR_BYTES",
  "TMA_GLOBAL_ALIGN",
  "TMA_MAX_BOX_DIM",
  "TMA_MAX_RANK",
  "TMA_SWIZZLE_MAP",
  "ClusterPlan",
  "TensorMapCache",
  "TensorMapDescriptor",
  "TensorMapKey",
  "TensorMapSpec",
  "TmaStageOperand",
  "WarpRolePlan",
  "choose_cluster_plan",
  "choose_warp_role_plan",
  "emit_warp_specialized_tma_decls",
  "emit_warp_specialized_tma_pipeline",
  "extract_tma_2d_operand_meta",
  "stage_supports_tma",
  "tma_swizzle_for_bytes",
  "validate_tma_descriptor_args",
]
