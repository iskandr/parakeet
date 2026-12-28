"""Operator-agnostic, architecture-parameterized GPU CTA tile-order and persistence schedules.

Provides exact, bijective 2D threadblock traversal schedules and persistent
work-distribution schedulers for tiled GPU kernels (CUDA C++, Metal Shading
Language, and direct PTX) without assuming any specific operator or payload:

* :func:`choose_l2_swizzle_group`: analytically picks the boustrophedon (snake)
  strip width ``G in {1, 2, 4, 8}`` from :class:`~parakeet.target.TargetProfile`
  L2 capacity, compute-unit concurrency, and per-CTA working-set footprint.
* :func:`snake_swizzle_py`, :func:`emit_c_snake_tile_coords`, and
  :func:`emit_ptx_snake_tile_coords`: cluster-safe boustrophedon (snake) strip
  bijection across arbitrary rectangular grids including partial edge strips.
* :func:`make_gilbert_tile_order`, :func:`pack_gilbert_lut`, and
  :class:`GilbertLutCache`: Generalized Hilbert (Gilbert) Manhattan-adjacent
  Hamiltonian path generator over arbitrary rectangular cluster grids, packed
  into ``int32`` lookup tables ``(cm << 16) | cn`` with a host-side device
  buffer cache so warm launches never re-upload.
* :class:`TileSchedulerSpec`, :func:`choose_tile_scheduler`,
  :func:`emit_c_static_persistent_loop_begin` / :func:`emit_c_static_persistent_loop_end`,
  :func:`emit_c_dynamic_atomic_loop_begin` / :func:`emit_c_dynamic_atomic_loop_end`,
  and :func:`emit_c_clc_persistent_scaffold`: static persistent, dynamic atomic
  work-stealing, and SM100 Cluster Launch Control (CLC) persistent CTA schedulers.
* :func:`compute_ctas_per_sm_py` and :func:`select_tiled_variant_py`: occupancy-
  and L2-aware multi-tile variant selector matching ``parakeet_select_tiled_variant``
  in ``cuda_rt.py``.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
  from ..target import TargetProfile


def choose_l2_swizzle_group(
  profile: TargetProfile | None,
  bm: int,
  bn: int,
  elem_bytes: int,
  k_hint: int | None = None,
) -> int:
  """Analytically choose the boustrophedon (snake) strip width ``G in {1, 2, 4, 8}``.

  Balances L2 working-set capacity against concurrent compute-unit wave geometry
  so concurrent CTAs form a roughly square footprint in ``(M, N)`` tile space
  and maximize reuse of both row-side and column-side operands in L2 cache.
  """
  if bm <= 0 or bn <= 0 or elem_bytes <= 0:
    return 1
  if profile is None:
    return 4
  if profile.kind == "cpu":
    return 1

  l2_bytes = int(profile.l2_bytes)
  cu_count = int(profile.num_compute_units)

  if l2_bytes <= 0:
    # Metal does not expose SLC size through MTLDevice; use a safe mid-tier default.
    if profile.kind == "metal":
      return 4
    if cu_count == 1:
      return 1
    if cu_count >= 64:
      return 8
    return 4

  if l2_bytes < 512 * 1024 or cu_count == 1:
    return 1

  if l2_bytes >= 16 * 1024 * 1024:
    tier_g = 8
  elif l2_bytes >= 2 * 1024 * 1024:
    tier_g = 4
  else:
    tier_g = 2

  k_eff = int(k_hint) if (k_hint is not None and k_hint > 0) else 256
  cta_ws_bytes = (int(bm) + int(bn)) * k_eff * int(elem_bytes)
  fit = l2_bytes // max(cta_ws_bytes, 1)
  if fit >= 8:
    cap_g = 8
  elif fit >= 4:
    cap_g = 4
  elif fit >= 2:
    cap_g = 2
  else:
    cap_g = 1

  if cu_count > 0:
    # Target ~2 concurrent CTAs per compute unit arranged roughly square in (M, N) bytes.
    ideal = math.sqrt(max(2.0 * cu_count * (float(bn) / float(bm)), 1.0))
    if ideal >= 6.0:
      cu_g = 8
    elif ideal >= 2.5:
      cu_g = 4
    elif ideal >= 1.4:
      cu_g = 2
    else:
      cu_g = 1
  else:
    cu_g = 8

  return min(tier_g, cap_g, cu_g)


def snake_swizzle_py(
  flat_idx: int,
  grid_m: int,
  grid_n: int,
  group_m: int,
  *,
  cluster_m: int = 1,
  cluster_n: int = 1,
) -> tuple[int, int]:
  """Exact Python reference bijection for cluster-safe boustrophedon (snake) swizzling.

  Maps ``flat_idx in [0, grid_m * grid_n)`` bijectively onto
  ``(blk_m, blk_n) in [0, grid_m) x [0, grid_n)``. When
  ``(cluster_m, cluster_n) != (1, 1)``, cluster coordinates are permuted first
  (keeping every cluster's CTAs contiguous in launch order) and ``cta_in_cluster``
  coordinates are reattached afterward, handling arbitrary partial edge groups
  and non-divisible cluster dimensions cleanly.
  """
  if grid_m <= 0 or grid_n <= 0:
    raise ValueError(f"grid dimensions must be positive, got ({grid_m}, {grid_n})")
  if cluster_m <= 0 or cluster_n <= 0:
    raise ValueError(f"cluster dimensions must be positive, got ({cluster_m}, {cluster_n})")
  total = grid_m * grid_n
  if flat_idx < 0 or flat_idx >= total:
    raise ValueError(f"flat_idx {flat_idx} out of range [0, {total})")

  if cluster_m == 1 and cluster_n == 1:
    if group_m <= 1:
      return flat_idx // grid_n, flat_idx % grid_n
    group_tiles = group_m * grid_n
    group_id = flat_idx // group_tiles
    first_m = group_id * group_m
    group_size_m = min(group_m, grid_m - first_m)
    idx_in_group = flat_idx - group_id * group_tiles
    blk_m = first_m + (idx_in_group % group_size_m)
    n_raw = idx_in_group // group_size_m
    blk_n = (grid_n - 1 - n_raw) if (group_id & 1) else n_raw
    return blk_m, blk_n

  g_c = max(1, int(group_m))
  reverse_odd = group_m > 1
  strip_m_full = g_c * cluster_m
  strip_tiles_full = strip_m_full * grid_n
  group_id = flat_idx // strip_tiles_full
  first_m = group_id * strip_m_full
  strip_m = min(strip_m_full, grid_m - first_m)
  idx_in_strip = flat_idx - first_m * grid_n

  cgrid_n = (grid_n + cluster_n - 1) // cluster_n
  last_w = grid_n - (cgrid_n - 1) * cluster_n
  full_col_tiles = strip_m * cluster_n

  if reverse_odd and (group_id & 1):
    first_col_tiles = strip_m * last_w
    if idx_in_strip < first_col_tiles:
      cn = cgrid_n - 1
      ext_n = last_w
      idx_in_col = idx_in_strip
    else:
      rem_s = idx_in_strip - first_col_tiles
      step = rem_s // full_col_tiles
      cn = (cgrid_n - 2) - step
      ext_n = cluster_n
      idx_in_col = rem_s - step * full_col_tiles
  else:
    cn = idx_in_strip // full_col_tiles
    ext_n = last_w if cn == cgrid_n - 1 else cluster_n
    idx_in_col = idx_in_strip - cn * full_col_tiles

  cluster_tiles = cluster_m * ext_n
  cm_off = idx_in_col // cluster_tiles
  in_cluster = idx_in_col - cm_off * cluster_tiles
  lm = in_cluster // ext_n
  ln = in_cluster - lm * ext_n
  return first_m + cm_off * cluster_m + lm, cn * cluster_n + ln


def emit_c_snake_tile_coords(
  blk_expr: str,
  nb_m_expr: str,
  nb_n_expr: str,
  idx_t: str,
  group_m: int,
  lines: list[str],
  pad: str = "  ",
  *,
  out_m: str = "parakeet_blk_m",
  out_n: str = "parakeet_blk_n",
) -> None:
  """Emit branch-free CUDA C++ / Metal integer code unraveling ``blk_expr`` into
  ``(out_m, out_n)`` using boustrophedon (snake) strip width ``group_m``.

  All intermediate temporaries are scoped inside a nested C block ``{ ... }`` so
  repeated emissions or outer user locals can never collide or shadow each other.
  When ``group_m <= 1``, emits standard row-major unraveling. Assumes
  ``0 <= blk_expr < nb_m_expr * nb_n_expr`` with ``nb_m_expr >= 1`` and
  ``nb_n_expr >= 1``.
  """
  g = int(group_m)
  inner = f"{pad}  "
  lines.append(f"{pad}{idx_t} {out_m} = 0;")
  lines.append(f"{pad}{idx_t} {out_n} = 0;")
  lines.append(f"{pad}{{")
  lines.append(f"{inner}const {idx_t} parakeet_sw_blk = ({blk_expr});")
  lines.append(f"{inner}const {idx_t} parakeet_sw_nbn = ({nb_n_expr});")
  if g <= 1:
    lines.append(f"{inner}{out_n} = parakeet_sw_blk % parakeet_sw_nbn;")
    lines.append(f"{inner}{out_m} = parakeet_sw_blk / parakeet_sw_nbn;")
    lines.append(f"{pad}}}")
    return
  lines.append(f"{inner}const {idx_t} parakeet_sw_nbm = ({nb_m_expr});")
  lines.append(f"{inner}const {idx_t} parakeet_sw_gt = ({idx_t}){g} * parakeet_sw_nbn;")
  lines.append(f"{inner}const {idx_t} parakeet_sw_gid = parakeet_sw_blk / parakeet_sw_gt;")
  lines.append(f"{inner}const {idx_t} parakeet_sw_fm = parakeet_sw_gid * ({idx_t}){g};")
  lines.append(f"{inner}const {idx_t} parakeet_sw_rm = parakeet_sw_nbm - parakeet_sw_fm;")
  lines.append(f"{inner}const {idx_t} parakeet_sw_gm = parakeet_sw_rm < ({idx_t}){g} ? parakeet_sw_rm : ({idx_t}){g};")
  lines.append(f"{inner}const {idx_t} parakeet_sw_in = parakeet_sw_blk - parakeet_sw_gid * parakeet_sw_gt;")
  lines.append(f"{inner}{out_m} = parakeet_sw_fm + (parakeet_sw_in % parakeet_sw_gm);")
  lines.append(f"{inner}const {idx_t} parakeet_sw_nr = parakeet_sw_in / parakeet_sw_gm;")
  lines.append(f"{inner}{out_n} = (parakeet_sw_gid & 1) ? (parakeet_sw_nbn - 1 - parakeet_sw_nr) : parakeet_sw_nr;")
  lines.append(f"{pad}}}")


def emit_ptx_snake_tile_coords(
  em,
  blk_r: str,
  nb_m_r: str,
  nb_n_r: str,
  group_m: int,
) -> tuple[str, str]:
  """Emit virtual-register SSA PTX 7.8 for the exact same bijective snake swizzle.

  Returns ``(blk_m_r, blk_n_r)`` as ``.b64`` virtual registers matching
  :func:`snake_swizzle_py` and :func:`emit_c_snake_tile_coords`.
  """
  g = int(group_m)
  if g <= 1:
    blk_m = em.new_b64()
    blk_n = em.new_b64()
    em.emit(f"div.s64 {blk_m}, {blk_r}, {nb_n_r};", defs=(blk_m,), uses=(blk_r, nb_n_r))
    em.emit(f"rem.s64 {blk_n}, {blk_r}, {nb_n_r};", defs=(blk_n,), uses=(blk_r, nb_n_r))
    return blk_m, blk_n

  is_pow2 = (g & (g - 1)) == 0
  g_shift = g.bit_length() - 1

  gt_r = em.new_b64()
  if is_pow2:
    em.emit(f"shl.b64 {gt_r}, {nb_n_r}, {g_shift};", defs=(gt_r,), uses=(nb_n_r,))
  else:
    em.emit(f"mul.lo.s64 {gt_r}, {nb_n_r}, {g};", defs=(gt_r,), uses=(nb_n_r,))

  gid_r = em.new_b64()
  gid_gt_r = em.new_b64()
  in_r = em.new_b64()
  em.emit(f"div.s64 {gid_r}, {blk_r}, {gt_r};", defs=(gid_r,), uses=(blk_r, gt_r))
  em.emit(f"mul.lo.s64 {gid_gt_r}, {gid_r}, {gt_r};", defs=(gid_gt_r,), uses=(gid_r, gt_r))
  em.emit(f"sub.s64 {in_r}, {blk_r}, {gid_gt_r};", defs=(in_r,), uses=(blk_r, gid_gt_r))

  fm_r = em.new_b64()
  if is_pow2:
    em.emit(f"shl.b64 {fm_r}, {gid_r}, {g_shift};", defs=(fm_r,), uses=(gid_r,))
  else:
    em.emit(f"mul.lo.s64 {fm_r}, {gid_r}, {g};", defs=(fm_r,), uses=(gid_r,))

  rm_r = em.new_b64()
  gm_r = em.new_b64()
  em.emit(f"sub.s64 {rm_r}, {nb_m_r}, {fm_r};", defs=(rm_r,), uses=(nb_m_r, fm_r))
  em.emit(f"min.s64 {gm_r}, {rm_r}, {g};", defs=(gm_r,), uses=(rm_r,))

  nr_r = em.new_b64()
  nr_gm_r = em.new_b64()
  moff_r = em.new_b64()
  blk_m_r = em.new_b64()
  em.emit(f"div.s64 {nr_r}, {in_r}, {gm_r};", defs=(nr_r,), uses=(in_r, gm_r))
  em.emit(f"mul.lo.s64 {nr_gm_r}, {nr_r}, {gm_r};", defs=(nr_gm_r,), uses=(nr_r, gm_r))
  em.emit(f"sub.s64 {moff_r}, {in_r}, {nr_gm_r};", defs=(moff_r,), uses=(in_r, nr_gm_r))
  em.emit(f"add.s64 {blk_m_r}, {fm_r}, {moff_r};", defs=(blk_m_r,), uses=(fm_r, moff_r))

  odd_r = em.new_b64()
  p_odd = em.new_pred()
  nbn_m1_r = em.new_b64()
  nrev_r = em.new_b64()
  blk_n_r = em.new_b64()
  em.emit(f"and.b64 {odd_r}, {gid_r}, 1;", defs=(odd_r,), uses=(gid_r,))
  em.emit(f"setp.ne.u64 {p_odd}, {odd_r}, 0;", defs=(p_odd,), uses=(odd_r,))
  em.emit(f"sub.s64 {nbn_m1_r}, {nb_n_r}, 1;", defs=(nbn_m1_r,), uses=(nb_n_r,))
  em.emit(f"sub.s64 {nrev_r}, {nbn_m1_r}, {nr_r};", defs=(nrev_r,), uses=(nbn_m1_r, nr_r))
  em.emit(f"selp.s64 {blk_n_r}, {nrev_r}, {nr_r}, {p_odd};", defs=(blk_n_r,), uses=(nrev_r, nr_r, p_odd))
  return blk_m_r, blk_n_r


def _sgn(v: int) -> int:
  return -1 if v < 0 else (1 if v > 0 else 0)


def _trunc_div2(v: int) -> int:
  return v // 2 if v >= 0 else -((-v) // 2)


def make_gilbert_tile_order(
  grid_m: int,
  grid_n: int,
  *,
  cluster_m: int = 1,
  cluster_n: int = 1,
) -> list[tuple[int, int]]:
  """Construct a bijective, Manhattan-adjacent Generalized Hilbert (Gilbert)
  Hamiltonian path over the cluster grid ``(cluster_dim_m, cluster_dim_n)``.

  Handles arbitrary rectangular domains (non-power-of-2, odd, prime, tall-skinny,
  short-wide) by orienting the top-level major axis so chessboard parity always
  permits a corner-to-corner Hamiltonian traversal, and validates both bijectivity
  and unit Manhattan adjacency (``|dm| + |dn| == 1``) on host generation.
  """
  if grid_m <= 0 or grid_n <= 0:
    raise ValueError(f"grid dimensions must be positive, got ({grid_m}, {grid_n})")
  if cluster_m <= 0 or cluster_n <= 0:
    raise ValueError(f"cluster dimensions must be positive, got ({cluster_m}, {cluster_n})")

  dim_m = (grid_m + cluster_m - 1) // cluster_m
  dim_n = (grid_n + cluster_n - 1) // cluster_n

  # Orient the major axis so (aw odd, bh even) never occurs when both > 1.
  if dim_m == 1:
    root = (0, 0, 0, dim_n, 1, 0)
  elif dim_n == 1:
    root = (0, 0, dim_m, 0, 0, 1)
  elif (dim_m & 1) == 0 and (dim_n & 1) == 1:
    root = (0, 0, dim_m, 0, 0, dim_n)
  elif (dim_n & 1) == 0 and (dim_m & 1) == 1:
    root = (0, 0, 0, dim_n, dim_m, 0)
  elif dim_m >= dim_n:
    root = (0, 0, dim_m, 0, 0, dim_n)
  else:
    root = (0, 0, 0, dim_n, dim_m, 0)

  order: list[tuple[int, int]] = []
  stack: list[tuple[int, int, int, int, int, int]] = [root]
  while stack:
    x, y, ax, ay, bx, by = stack.pop()
    aw = abs(ax + ay)
    bh = abs(bx + by)
    dax, day = _sgn(ax), _sgn(ay)
    dbx, dby = _sgn(bx), _sgn(by)

    if bh == 1:
      cx, cy = x, y
      for _ in range(aw):
        order.append((cx, cy))
        cx += dax
        cy += day
      continue

    if aw == 1:
      cx, cy = x, y
      for _ in range(bh):
        order.append((cx, cy))
        cx += dbx
        cy += dby
      continue

    ax2, ay2 = _trunc_div2(ax), _trunc_div2(ay)
    bx2, by2 = _trunc_div2(bx), _trunc_div2(by)
    w2 = abs(ax2 + ay2)
    h2 = abs(bx2 + by2)

    if 2 * aw > 3 * bh:
      if (w2 & 1) and aw > 2:
        ax2 += dax
        ay2 += day
      # Push in reverse execution order (part 2 then part 1).
      stack.append((x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by))
      stack.append((x, y, ax2, ay2, bx, by))
    else:
      if (h2 & 1) and bh > 2:
        bx2 += dbx
        by2 += dby
      # Push in reverse execution order (part 3, part 2, part 1).
      stack.append(
        (
          x + (ax - dax) + (bx2 - dbx),
          y + (ay - day) + (by2 - dby),
          -bx2,
          -by2,
          -(ax - ax2),
          -(ay - ay2),
        )
      )
      stack.append((x + bx2, y + by2, ax, ay, bx - bx2, by - by2))
      stack.append((x, y, bx2, by2, ax2, ay2))

  expected = dim_m * dim_n
  if len(order) != expected:
    raise RuntimeError(f"Gilbert tile order length mismatch: got {len(order)}, expected {expected}")
  seen = bytearray(expected)
  prev_m = prev_n = -1
  for idx, (cm, cn) in enumerate(order):
    if cm < 0 or cm >= dim_m or cn < 0 or cn >= dim_n:
      raise RuntimeError(f"Gilbert coordinate ({cm}, {cn}) out of bounds for ({dim_m}, {dim_n})")
    flat = cm * dim_n + cn
    if seen[flat]:
      raise RuntimeError(f"Gilbert tile order is not bijective: duplicate ({cm}, {cn})")
    seen[flat] = 1
    if idx > 0 and (abs(cm - prev_m) + abs(cn - prev_n)) != 1:
      raise RuntimeError(
        f"Gilbert tile order broke Manhattan adjacency between ({prev_m}, {prev_n}) and ({cm}, {cn}) "
        f"on ({dim_m}, {dim_n})"
      )
    prev_m, prev_n = cm, cn

  return order


def pack_gilbert_lut(
  grid_m: int,
  grid_n: int,
  *,
  cluster_m: int = 1,
  cluster_n: int = 1,
) -> np.ndarray:
  """Generate and pack a Gilbert cluster traversal table into ``int32`` ``(cm << 16) | cn``."""
  if grid_m <= 0 or grid_n <= 0:
    raise ValueError(f"grid dimensions must be positive, got ({grid_m}, {grid_n})")
  if cluster_m <= 0 or cluster_n <= 0:
    raise ValueError(f"cluster dimensions must be positive, got ({cluster_m}, {cluster_n})")
  dim_m = (grid_m + cluster_m - 1) // cluster_m
  dim_n = (grid_n + cluster_n - 1) // cluster_n
  if dim_m > 0x7FFF or dim_n > 0xFFFF:
    raise ValueError(f"cluster grid ({dim_m}, {dim_n}) exceeds int32 packed (cm << 16) | cn range (max 32767 x 65535)")
  order = make_gilbert_tile_order(grid_m, grid_n, cluster_m=cluster_m, cluster_n=cluster_n)
  return np.array([(cm << 16) | cn for cm, cn in order], dtype=np.int32)


def unpack_gilbert_entry(packed: int) -> tuple[int, int]:
  """Unpack one ``int32`` Gilbert LUT word ``(cm << 16) | cn`` into ``(cm, cn)``."""
  val = int(packed)
  return (val >> 16) & 0x7FFF, val & 0xFFFF


def emit_c_gilbert_tile_coords(
  blk_expr: str,
  lut_expr: str,
  idx_t: str,
  lines: list[str],
  pad: str = "  ",
  *,
  out_m: str = "parakeet_blk_m",
  out_n: str = "parakeet_blk_n",
) -> None:
  """Emit CUDA C++ / Metal code decoding ``(out_m, out_n)`` from a packed ``int32`` Gilbert LUT."""
  inner = f"{pad}  "
  lines.append(f"{pad}{idx_t} {out_m} = 0;")
  lines.append(f"{pad}{idx_t} {out_n} = 0;")
  lines.append(f"{pad}{{")
  lines.append(f"{inner}const int parakeet_gl_packed = ({lut_expr})[({blk_expr})];")
  lines.append(f"{inner}{out_m} = ({idx_t})((parakeet_gl_packed >> 16) & 0x7FFF);")
  lines.append(f"{inner}{out_n} = ({idx_t})(parakeet_gl_packed & 0xFFFF);")
  lines.append(f"{pad}}}")


@dataclass(frozen=True)
class GilbertLutEntry:
  """Cached host/device entry for a packed ``int32`` Gilbert cluster traversal LUT."""

  key: tuple[int, int, int, int, int]
  host: np.ndarray
  device: object
  nbytes: int

  @property
  def device_id(self) -> int:
    return self.key[0]


class GilbertLutCache:
  """Thread-safe host-side LRU cache for packed ``int32`` Gilbert LUT device buffers.

  Keyed by ``(device_id, grid_m, grid_n, cluster_m, cluster_n)`` so multi-GPU
  contexts never alias device pointers across ordinals, and kernels opting into
  Gilbert traversal upload each shape's LUT once and reuse the device table on
  all warm launches.

  Evictions and cache clears synchronize GPU execution and invalidate captured
  CUDA graphs before freeing any device buffer. If an eviction occurs while
  CUDA graph capture is active, freeing is deferred until capture finishes.
  """

  def __init__(
    self,
    upload_fn: Callable[[np.ndarray], object] | None = None,
    free_fn: Callable[[object], None] | None = None,
    *,
    max_entries: int = 256,
    device_id_fn: Callable[[], int] | None = None,
    upload_device_fn: Callable[[np.ndarray, int], object] | None = None,
    sync_fn: Callable[[], None] | None = None,
    sync_device_fn: Callable[[int], None] | None = None,
    invalidate_graphs_fn: Callable[[], None] | None = None,
    is_capturing_fn: Callable[[], bool] | None = None,
    is_active_fn: Callable[[], bool] | None = None,
  ) -> None:
    if max_entries <= 0:
      raise ValueError(f"max_entries must be positive, got {max_entries}")
    self._upload_fn = upload_fn
    self._upload_device_fn = upload_device_fn
    self._free_fn = free_fn
    self._max_entries = int(max_entries)
    self._device_id_fn = device_id_fn
    self._sync_fn = sync_fn
    self._sync_device_fn = sync_device_fn
    self._invalidate_graphs_fn = invalidate_graphs_fn
    self._is_capturing_fn = is_capturing_fn
    self._is_active_fn = is_active_fn
    self._entries: OrderedDict[tuple[int, int, int, int, int], GilbertLutEntry] = OrderedDict()
    self._deferred_frees: list[GilbertLutEntry] = []
    self._lock = threading.Lock()
    self.hits = 0
    self.misses = 0
    self.uploads = 0
    self.evictions = 0
    self.deferred_evictions = 0

  def _resolve_device_id(self, device_id: int | None) -> int:
    if device_id is not None:
      return int(device_id)
    if self._device_id_fn is not None:
      return int(self._device_id_fn())
    return 0

  def _is_capturing(self) -> bool:
    if self._is_capturing_fn is None:
      return False
    try:
      return bool(self._is_capturing_fn())
    except Exception:  # noqa: BLE001
      return False

  def _is_active(self) -> bool:
    if self._is_active_fn is None:
      return False
    try:
      return bool(self._is_active_fn())
    except Exception:  # noqa: BLE001
      return False

  @property
  def pending_deferred_count(self) -> int:
    with self._lock:
      return len(self._deferred_frees)

  def _safe_free_entries(self, entries: list[GilbertLutEntry]) -> int:
    if not entries:
      return 0
    # Synchronize all relevant GPU streams/contexts before releasing device memory so
    # in-flight kernels or replaying graphs never experience a use-after-free.
    try:
      if self._sync_device_fn is not None:
        for dev_id in sorted({entry.device_id for entry in entries}):
          self._sync_device_fn(dev_id)
      elif self._sync_fn is not None:
        self._sync_fn()
    except Exception:  # noqa: BLE001
      # If sync fails (e.g. stream entered capture), keep entries alive and defer freeing.
      with self._lock:
        self._deferred_frees.extend(entries)
      return 0
    if self._invalidate_graphs_fn is not None:
      try:
        self._invalidate_graphs_fn()
      except Exception:  # noqa: BLE001
        pass
    freed_bytes = 0
    failed: list[GilbertLutEntry] = []
    for entry in entries:
      if self._free_fn is not None:
        try:
          self._free_fn(entry.device)
        except Exception:  # noqa: BLE001
          failed.append(entry)
          continue
      freed_bytes += entry.nbytes
    if failed:
      with self._lock:
        self._deferred_frees.extend(failed)
    return freed_bytes

  def drain_deferred(self) -> int:
    """Synchronize, invalidate captured graphs, and free any deferred evicted LUTs."""
    if self._is_capturing() or self._is_active():
      return 0
    with self._lock:
      if not self._deferred_frees:
        return 0
      items = list(self._deferred_frees)
      self._deferred_frees.clear()
    return self._safe_free_entries(items)

  def get_or_upload(
    self,
    grid_m: int,
    grid_n: int,
    *,
    cluster_m: int = 1,
    cluster_n: int = 1,
    device_id: int | None = None,
    upload_fn: Callable[[np.ndarray], object] | None = None,
  ) -> GilbertLutEntry:
    dev_id = self._resolve_device_id(device_id)
    key = (dev_id, int(grid_m), int(grid_n), int(cluster_m), int(cluster_n))
    with self._lock:
      cached = self._entries.get(key)
      if cached is not None:
        self._entries.move_to_end(key)
        self.hits += 1
        return cached

    host = pack_gilbert_lut(key[1], key[2], cluster_m=key[3], cluster_n=key[4])
    uploader = upload_fn if upload_fn is not None else self._upload_fn
    dev_uploader = None if upload_fn is not None else self._upload_device_fn
    defer_free = self._is_capturing() or self._is_active()
    to_free: list[GilbertLutEntry] = []
    with self._lock:
      # Re-check in case another thread populated the entry concurrently.
      cached = self._entries.get(key)
      if cached is not None:
        self._entries.move_to_end(key)
        self.hits += 1
        return cached
      self.misses += 1
      if dev_uploader is not None:
        dev = dev_uploader(host, dev_id)
        self.uploads += 1
      elif uploader is not None:
        dev = uploader(host)
        self.uploads += 1
      else:
        dev = host
      entry = GilbertLutEntry(key=key, host=host, device=dev, nbytes=int(host.nbytes))
      self._entries[key] = entry
      while len(self._entries) > self._max_entries:
        _, evicted = self._entries.popitem(last=False)
        self.evictions += 1
        if defer_free:
          self._deferred_frees.append(evicted)
          self.deferred_evictions += 1
        else:
          to_free.append(evicted)
      if not defer_free and self._deferred_frees:
        to_free.extend(self._deferred_frees)
        self._deferred_frees.clear()
    if to_free:
      self._safe_free_entries(to_free)
    return entry

  def get_device(
    self,
    grid_m: int,
    grid_n: int,
    *,
    cluster_m: int = 1,
    cluster_n: int = 1,
    device_id: int | None = None,
    upload_fn: Callable[[np.ndarray], object] | None = None,
  ) -> object:
    return self.get_or_upload(
      grid_m, grid_n, cluster_m=cluster_m, cluster_n=cluster_n, device_id=device_id, upload_fn=upload_fn
    ).device

  def clear(self, *, allow_active: bool = False, device_id: int | None = None) -> int:
    """Safely synchronize, invalidate graphs, and free cached LUT entries.

    Returns ``0`` without freeing if CUDA graph capture is active, or if a
    device call is currently active and ``allow_active`` is False.
    """
    if self._is_capturing():
      return 0
    if not allow_active and self._is_active():
      return 0
    with self._lock:
      if device_id is None:
        items = list(self._entries.values())
        self._entries.clear()
        if self._deferred_frees:
          items.extend(self._deferred_frees)
          self._deferred_frees.clear()
      else:
        target_dev = int(device_id)
        items = [e for e in self._entries.values() if e.device_id == target_dev]
        for e in items:
          self._entries.pop(e.key, None)
        if self._deferred_frees:
          remaining: list[GilbertLutEntry] = []
          for e in self._deferred_frees:
            if e.device_id == target_dev:
              items.append(e)
            else:
              remaining.append(e)
          self._deferred_frees = remaining
    return self._safe_free_entries(items)

  def stats(self) -> dict[str, int]:
    with self._lock:
      return {
        "entries": len(self._entries),
        "bytes": sum(e.nbytes for e in self._entries.values()),
        "hits": self.hits,
        "misses": self.misses,
        "uploads": self.uploads,
        "evictions": self.evictions,
        "deferred_frees": len(self._deferred_frees),
        "deferred_evictions": self.deferred_evictions,
      }

  def __len__(self) -> int:
    with self._lock:
      return len(self._entries)

  def __contains__(self, key: tuple[int, ...]) -> bool:
    if len(key) == 5:
      lookup: tuple[int, int, int, int, int] = (int(key[0]), int(key[1]), int(key[2]), int(key[3]), int(key[4]))
    elif len(key) == 4:
      dev_id = self._resolve_device_id(None)
      lookup = (dev_id, int(key[0]), int(key[1]), int(key[2]), int(key[3]))
    else:
      return False
    with self._lock:
      return lookup in self._entries


VALID_SCHEDULER_KINDS: tuple[str, ...] = (
  "direct_grid",
  "static_persistent",
  "dynamic_atomic_persistent",
)

VALID_SCHEDULER_OVERRIDES: tuple[str, ...] = (
  *VALID_SCHEDULER_KINDS,
  "clc",
  "clc_scaffold",
)


def dynamic_atomic_counter_fits_u32(num_tiles: int, launch_grid: int) -> bool:
  """Return True iff a 32-bit unsigned ``atomicAdd(..., 1u)`` work counter cannot wrap.

  Each logical tile claim (``num_tiles``) plus each CTA's final terminating claim
  (``launch_grid``) increments the 32-bit counter; require strict headroom below ``2**32``.
  """
  return 0 < num_tiles < (1 << 32) and 0 <= launch_grid < ((1 << 32) - num_tiles)


@dataclass(frozen=True)
class TileSchedulerSpec:
  """Architecture- and workload-parameterized GPU CTA tile scheduler specification.

  ``kind`` always names the active CTA loop emitted into the kernel body
  (``"direct_grid"``, ``"static_persistent"``, or ``"dynamic_atomic_persistent"``).
  ``clc_scaffold`` is an orthogonal flag that requests emitting the SM100
  Cluster Launch Control (CLC) helper scaffold in the kernel prelude without
  misrepresenting the active execution loop as hardware CLC work stealing.
  """

  kind: str = "direct_grid"
  ctas_per_sm: int = 1
  swizzle_group: int = 1
  clc_stages: int = 2
  clc_scaffold: bool = False

  def __post_init__(self) -> None:
    if self.kind not in VALID_SCHEDULER_KINDS:
      raise ValueError(f"unsupported tile scheduler kind {self.kind!r}; expected one of {VALID_SCHEDULER_KINDS}")
    if self.ctas_per_sm < 1:
      raise ValueError(f"ctas_per_sm must be >= 1, got {self.ctas_per_sm}")
    if self.swizzle_group < 1:
      raise ValueError(f"swizzle_group must be >= 1, got {self.swizzle_group}")
    if self.clc_stages < 1:
      raise ValueError(f"clc_stages must be >= 1, got {self.clc_stages}")
    if self.clc_scaffold and self.kind == "direct_grid":
      raise ValueError("clc_scaffold requires a persistent scheduler kind")

  @property
  def persistent_mode(self) -> int:
    """Numeric mode matching ``ParakeetCuKDesc.persistent_mode``:
    ``0`` = direct grid, ``1`` = static persistent, ``2`` = dynamic atomic persistent."""
    if self.kind == "dynamic_atomic_persistent":
      return 2
    if self.kind == "static_persistent":
      return 1
    return 0


def cuda_sm_occupancy_limits(profile: TargetProfile | None) -> tuple[int, int]:
  """Return ``(regs_per_sm, max_threads_per_sm)`` derived from ``profile`` / compute capability.

  Uses explicit profile attributes when available, otherwise architecture limits:
  * SM 7.5 (Turing / T4): 65536 regs/SM, 1024 threads/SM
  * SM 8.6 / 8.7 / 8.9 / 12.0 (Ampere GA10x, Ada Lovelace, GeForce Blackwell): 65536 regs/SM, 1536 threads/SM
  * SM 8.0 / 9.0 / 10.0+ (A100, H100/H200, B200/GB200): 65536 regs/SM, 2048 threads/SM
  """
  if profile is None:
    return 65536, 2048
  cc = getattr(profile, "compute_capability", (0, 0)) or (0, 0)
  prof_regs = int(getattr(profile, "regs_per_sm", 0) or getattr(profile, "max_registers_per_sm", 0) or 0)
  prof_thr = int(getattr(profile, "max_threads_per_sm", 0) or 0)
  if prof_regs > 0:
    regs_per_sm = prof_regs
  elif cc != (0, 0) and cc < (3, 0):
    regs_per_sm = 32768
  else:
    regs_per_sm = 65536
  if prof_thr > 0:
    max_threads_per_sm = prof_thr
  elif cc == (7, 5):
    max_threads_per_sm = 1024
  elif cc in ((8, 6), (8, 7), (8, 9), (12, 0)) or (cc != (0, 0) and cc < (3, 0)):
    max_threads_per_sm = 1536
  else:
    max_threads_per_sm = 2048
  return regs_per_sm, max_threads_per_sm


def choose_tile_scheduler(
  profile: TargetProfile | None,
  *,
  has_irregular_work: bool = False,
  allow_persistent: bool = True,
  allow_split_k: bool = False,
  allow_clc: bool = False,
  ctas_per_sm: int = 1,
  swizzle_group: int = 1,
  clc_stages: int = 2,
  num_tiles: int | None = None,
  scheduler_override: str | None = None,
) -> TileSchedulerSpec:
  """Select a GPU CTA tile scheduler from hardware profile and workload structure.

  * Selects ``"dynamic_atomic_persistent"`` for irregular / mask-pruned workloads
    on CUDA (e.g. causal or sparse masked ``MonoidalTilePlan``).
  * Selects ``"static_persistent"`` for multi-wave dense contractions on CUDA
    when ``allow_persistent=True`` and not using Split-K.
  * Sets ``clc_scaffold=True`` (while keeping ``kind`` as the actual active
    scheduler — ``"static_persistent"`` for regular tiles or
    ``"dynamic_atomic_persistent"`` for irregular workloads) only when
    explicitly requested via ``scheduler_override="clc"`` / ``"clc_scaffold"``
    (on ``profile`` or argument) or when ``allow_clc=True`` on Blackwell
    (``compute_capability >= (10, 0)``). Active hardware CLC work stealing is
    not wired into the CTA loop yet because CLC cancels tiles from a full
    problem-sized launch grid (``gridDim = num_tiles``) rather than a
    resident-CTA grid (``launch_grid = sm_count * ctas_per_sm``); emitting the
    SM100 helper scaffold is therefore tracked explicitly via ``clc_scaffold``.
  * Selects ``"direct_grid"`` for Metal, CPU, unknown/small grids, or Split-K fallback.
  """
  eff_ctas = max(1, int(ctas_per_sm))
  eff_swiz = max(1, int(swizzle_group))
  eff_clc = max(1, int(clc_stages))

  if profile is None or profile.kind != "cuda" or not allow_persistent or allow_split_k:
    return TileSchedulerSpec(
      kind="direct_grid",
      ctas_per_sm=eff_ctas,
      swizzle_group=eff_swiz,
      clc_stages=eff_clc,
    )

  req_override = scheduler_override if scheduler_override is not None else getattr(profile, "scheduler_override", None)
  if req_override is not None and req_override not in VALID_SCHEDULER_OVERRIDES:
    raise ValueError(f"unsupported scheduler_override {req_override!r}; expected one of {VALID_SCHEDULER_OVERRIDES}")
  if req_override == "direct_grid":
    return TileSchedulerSpec(
      kind="direct_grid",
      ctas_per_sm=eff_ctas,
      swizzle_group=eff_swiz,
      clc_stages=eff_clc,
    )

  sm_count = int(profile.num_compute_units)
  if sm_count <= 0:
    return TileSchedulerSpec(
      kind="direct_grid",
      ctas_per_sm=eff_ctas,
      swizzle_group=eff_swiz,
      clc_stages=eff_clc,
    )

  if num_tiles is not None and int(num_tiles) <= 0:
    return TileSchedulerSpec(
      kind="direct_grid",
      ctas_per_sm=eff_ctas,
      swizzle_group=eff_swiz,
      clc_stages=eff_clc,
    )

  active_persistent_kind = "dynamic_atomic_persistent" if has_irregular_work else "static_persistent"
  if req_override in ("clc", "clc_scaffold"):
    return TileSchedulerSpec(
      kind=active_persistent_kind,
      ctas_per_sm=eff_ctas,
      swizzle_group=eff_swiz,
      clc_stages=eff_clc,
      clc_scaffold=True,
    )
  if req_override == "dynamic_atomic_persistent":
    return TileSchedulerSpec(
      kind="dynamic_atomic_persistent",
      ctas_per_sm=eff_ctas,
      swizzle_group=eff_swiz,
      clc_stages=eff_clc,
    )
  if req_override == "static_persistent":
    return TileSchedulerSpec(
      kind="static_persistent",
      ctas_per_sm=eff_ctas,
      swizzle_group=eff_swiz,
      clc_stages=eff_clc,
    )

  if num_tiles is not None and not has_irregular_work and int(num_tiles) <= sm_count * eff_ctas:
    return TileSchedulerSpec(
      kind="direct_grid",
      ctas_per_sm=eff_ctas,
      swizzle_group=eff_swiz,
      clc_stages=eff_clc,
    )

  if allow_clc and profile.compute_capability >= (10, 0):
    return TileSchedulerSpec(
      kind=active_persistent_kind,
      ctas_per_sm=eff_ctas,
      swizzle_group=eff_swiz,
      clc_stages=eff_clc,
      clc_scaffold=True,
    )

  return TileSchedulerSpec(
    kind=active_persistent_kind,
    ctas_per_sm=eff_ctas,
    swizzle_group=eff_swiz,
    clc_stages=eff_clc,
  )


def emit_c_static_persistent_loop_begin(
  num_tiles_expr: str,
  idx_t: str,
  lines: list[str],
  pad: str = "  ",
  *,
  blk_var: str = "parakeet_blk",
  num_tiles_var: str = "parakeet_num_tiles",
) -> None:
  """Emit the opening of a grid-strided static persistent CTA tile loop."""
  lines.append(f"{pad}const {idx_t} {num_tiles_var} = ({num_tiles_expr});")
  lines.append(
    f"{pad}for ({idx_t} {blk_var} = ({idx_t})blockIdx.x; {blk_var} < {num_tiles_var}; {blk_var} += ({idx_t})gridDim.x) {{"
  )


def emit_c_static_persistent_loop_end(
  lines: list[str],
  pad: str = "  ",
  *,
  blk_var: str = "parakeet_blk",
  num_tiles_var: str = "parakeet_num_tiles",
  idx_t: str = "long long",
  barrier: str = "__syncthreads();",
  drain_cp_async: bool = False,
) -> None:
  """Emit the closing of a static persistent CTA tile loop with inter-tile barrier."""
  lines.append(f"{pad}  if ({blk_var} + ({idx_t})gridDim.x < {num_tiles_var}) {{")
  if drain_cp_async:
    lines.append(f"{pad}    parakeet_cp_async_wait();")
  lines.append(f"{pad}    {barrier}")
  lines.append(f"{pad}  }}")
  lines.append(f"{pad}}}")


def emit_c_dynamic_atomic_loop_begin(
  num_tiles_expr: str,
  counter_ptr_expr: str,
  idx_t: str,
  lines: list[str],
  pad: str = "  ",
  *,
  blk_var: str = "parakeet_blk",
  num_tiles_var: str = "parakeet_num_tiles",
  tid_expr: str = "parakeet_tid",
  active_cond_expr: str | None = None,
  barrier: str = "__syncthreads();",
) -> None:
  """Emit the opening of a dynamic atomic work-stealing persistent CTA loop.

  Thread 0 claims the next tile via ``atomicAdd(counter_ptr, 1u)``, broadcasts
  the claimed tile index through ``__shared__ long long parakeet_dyn_tile``
  using ``__syncthreads()``, and exits uniformly when ``parakeet_blk >= num_tiles``.
  When ``active_cond_expr`` evaluates to false (or ``counter_ptr`` is null),
  seamlessly falls back to strided static persistent iteration.
  """
  lines.append(f"{pad}__shared__ {idx_t} parakeet_dyn_tile;")
  lines.append(f"{pad}const {idx_t} {num_tiles_var} = ({num_tiles_expr});")
  # Guard the 32-bit unsigned atomicAdd counter against wraparound: every logical tile
  # plus each CTA's final terminating claim increments the counter, so fall back to the
  # 64-bit static strided path whenever num_tiles + gridDim.x >= 2**32.
  lines.append(
    f"{pad}const int parakeet_work_ctr_safe = ({num_tiles_var} > 0 && "
    f"(unsigned long long){num_tiles_var} < 0x100000000ULL && "
    f"(unsigned long long)gridDim.x < (0x100000000ULL - (unsigned long long){num_tiles_var}));"
  )
  if active_cond_expr is not None:
    lines.append(
      f"{pad}unsigned int* parakeet_work_ctr = (({active_cond_expr}) && parakeet_work_ctr_safe) ? "
      f"(unsigned int*)(unsigned long long)({counter_ptr_expr}) : (unsigned int*)0;"
    )
  else:
    lines.append(
      f"{pad}unsigned int* parakeet_work_ctr = parakeet_work_ctr_safe ? "
      f"(unsigned int*)({counter_ptr_expr}) : (unsigned int*)0;"
    )
  lines.append(f"{pad}{idx_t} parakeet_static_blk = ({idx_t})blockIdx.x;")
  lines.append(f"{pad}while (true) {{")
  lines.append(f"{pad}  if (parakeet_work_ctr != (unsigned int*)0) {{")
  lines.append(f"{pad}    if (({tid_expr}) == 0) {{")
  lines.append(f"{pad}      parakeet_dyn_tile = ({idx_t})atomicAdd(parakeet_work_ctr, 1u);")
  lines.append(f"{pad}    }}")
  lines.append(f"{pad}    {barrier}")
  lines.append(f"{pad}  }}")
  lines.append(
    f"{pad}  const {idx_t} {blk_var} = (parakeet_work_ctr != (unsigned int*)0) ? parakeet_dyn_tile : parakeet_static_blk;"
  )
  lines.append(f"{pad}  if ({blk_var} >= {num_tiles_var}) break;")


def emit_c_dynamic_atomic_loop_end(
  lines: list[str],
  pad: str = "  ",
  *,
  idx_t: str = "long long",
  barrier: str = "__syncthreads();",
  drain_cp_async: bool = False,
) -> None:
  """Emit the closing of a dynamic atomic persistent loop with inter-tile SMEM barrier."""
  lines.append(f"{pad}  if (parakeet_work_ctr == (unsigned int*)0) {{")
  lines.append(f"{pad}    parakeet_static_blk += ({idx_t})gridDim.x;")
  lines.append(f"{pad}  }}")
  if drain_cp_async:
    lines.append(f"{pad}  parakeet_cp_async_wait();")
  lines.append(f"{pad}  {barrier}")
  lines.append(f"{pad}}}")


def emit_c_clc_persistent_scaffold(clc_stages: int = 2) -> str:
  """Emit SM100 (Blackwell) Cluster Launch Control (CLC) query/decode/throttle
  helpers gated under ``__CUDA_ARCH__ >= 1000``, with a clean fallback for SM80,
  SM90, and the C++ CUDA simulator."""
  stages = max(1, int(clc_stages))
  return f"""
#ifndef PARAKEET_CLC_HELPERS_DEFINED
#define PARAKEET_CLC_HELPERS_DEFINED
#define PARAKEET_CLC_STAGES {stages}
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ void parakeet_clc_mbarrier_init(unsigned long long* mbar, unsigned int arrive_count) {{
  unsigned int smem_mbar;
  asm("{{\\n .reg .u64 s64;\\n cvta.to.shared.u64 s64, %1;\\n cvt.u32.u64 %0, s64;\\n}}\\n"
      : "=r"(smem_mbar) : "l"(mbar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(smem_mbar), "r"(arrive_count) : "memory");
}}
__device__ __forceinline__ void parakeet_clc_try_cancel(uint4* resp_smem, unsigned long long* mbar) {{
  unsigned int smem_resp, smem_mbar;
  asm("{{\\n .reg .u64 s64;\\n cvta.to.shared.u64 s64, %1;\\n cvt.u32.u64 %0, s64;\\n}}\\n"
      : "=r"(smem_resp) : "l"(resp_smem));
  asm("{{\\n .reg .u64 s64;\\n cvta.to.shared.u64 s64, %1;\\n cvt.u32.u64 %0, s64;\\n}}\\n"
      : "=r"(smem_mbar) : "l"(mbar));
  asm volatile(
    "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16;\\n"
    "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%1], [%0];\\n"
    :: "r"(smem_mbar), "r"(smem_resp) : "memory");
}}
__device__ __forceinline__ void parakeet_clc_wait(unsigned long long* mbar, unsigned int phase) {{
  unsigned int smem_mbar;
  asm("{{\\n .reg .u64 s64;\\n cvta.to.shared.u64 s64, %1;\\n cvt.u32.u64 %0, s64;\\n}}\\n"
      : "=r"(smem_mbar) : "l"(mbar));
  asm volatile(
    "{{\\n .reg .pred p;\\n"
    "L_parakeet_clc_wait_%=:\\n"
    "  mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n"
    "  @!p bra L_parakeet_clc_wait_%=;\\n"
    "}}\\n"
    :: "r"(smem_mbar), "r"(phase) : "memory");
}}
__device__ __forceinline__ int parakeet_clc_query_cancel(const uint4& resp, long long& out_ctaid_x) {{
  unsigned int ok = 0u;
  unsigned int cx = 0u;
  unsigned long long lo = ((unsigned long long)resp.y << 32) | (unsigned long long)resp.x;
  unsigned long long hi = ((unsigned long long)resp.w << 32) | (unsigned long long)resp.z;
  asm volatile(
    "{{\\n"
    "  .reg .b128 r128;\\n"
    "  .reg .pred p;\\n"
    "  mov.b128 r128, {{%2, %3}};\\n"
    "  clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, r128;\\n"
    "  selp.u32 %0, 1, 0, p;\\n"
    "  mov.u32 %1, 0;\\n"
    "  @p clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %1, r128;\\n"
    "}}\\n"
    : "=r"(ok), "=r"(cx) : "l"(lo), "l"(hi));
  out_ctaid_x = (long long)cx;
  return (int)ok;
}}
#else
__device__ __forceinline__ void parakeet_clc_mbarrier_init(unsigned long long* mbar, unsigned int arrive_count) {{
  *mbar = (unsigned long long)arrive_count;
}}
__device__ __forceinline__ void parakeet_clc_try_cancel(uint4* resp_smem, unsigned long long* mbar) {{
  (void)mbar;
  resp_smem->x = 0u;
  resp_smem->y = 0u;
  resp_smem->z = 0u;
  resp_smem->w = 0u;
}}
__device__ __forceinline__ void parakeet_clc_wait(unsigned long long* mbar, unsigned int phase) {{
  (void)mbar;
  (void)phase;
}}
__device__ __forceinline__ int parakeet_clc_query_cancel(const uint4& resp, long long& out_ctaid_x) {{
  if (resp.w == 0u) {{
    out_ctaid_x = 0LL;
    return 0;
  }}
  out_ctaid_x = (long long)resp.x;
  return 1;
}}
#endif
__device__ __forceinline__ int parakeet_clc_throttle_next_stage(int stage, int n_stages) {{
  const int next = stage + 1;
  return (next >= n_stages) ? 0 : next;
}}
__device__ __forceinline__ unsigned int parakeet_clc_throttle_next_phase(unsigned int phase, int stage, int n_stages) {{
  return (stage + 1 >= n_stages) ? (phase ^ 1u) : phase;
}}
#endif
"""


def compute_ctas_per_sm_py(
  threads: int,
  total_smem: int,
  regs_per_thread: int,
  *,
  smem_per_sm: int = 0,
  regs_per_sm: int = 0,
  max_threads_per_sm: int = 0,
  profile: TargetProfile | None = None,
) -> int:
  """Compute concurrent CTAs/SM matching ``parakeet_compute_ctas_per_sm`` in ``cuda_rt.py``."""
  prof_regs, prof_thr = cuda_sm_occupancy_limits(profile)
  prof_smem = int(profile.shared_mem_bytes) if (profile is not None and profile.shared_mem_bytes > 0) else 163840
  eff_smem = smem_per_sm if smem_per_sm > 0 else prof_smem
  eff_regs = regs_per_sm if regs_per_sm > 0 else prof_regs
  eff_thr = max_threads_per_sm if max_threads_per_sm > 0 else prof_thr
  ctas = 16
  if threads > 0:
    by_thr = max(1, eff_thr // threads)
    if by_thr < ctas:
      ctas = by_thr
  else:
    ctas = 1
  if total_smem > 0:
    by_smem = max(1, eff_smem // total_smem)
    if by_smem < ctas:
      ctas = by_smem
  if regs_per_thread > 0 and threads > 0:
    aligned_regs = (regs_per_thread + 7) & ~7
    regs_per_cta = aligned_regs * threads
    by_regs = max(1, eff_regs // regs_per_cta) if regs_per_cta > 0 else 1
    if by_regs < ctas:
      ctas = by_regs
  return max(1, ctas)


def select_tiled_variant_py(
  variants: list[dict] | tuple[dict, ...],
  *,
  sm_count: int,
  batch: int,
  m_dim: int,
  n_dim: int,
  k_dim: int = 0,
  sk_buf_ok: bool = False,
  lf_buf_ok: bool = False,
  l2_bytes: int = 0,
  smem_per_sm: int = 0,
  regs_per_sm: int = 0,
  max_threads_per_sm: int = 0,
  elem_bytes: int = 4,
  persistent_mode: int = 0,
  profile: TargetProfile | None = None,
) -> tuple[int, int, int, bool, int, bool]:
  """Occupancy- and L2-aware tiled variant selector matching ``parakeet_select_tiled_variant``.

  Returns ``(best_idx, launch_grid, split_k, lockfree, ctas_per_sm, use_work_counter)``.
  ``use_work_counter`` is True only when ``persistent_mode == 2``, ``split_k == 1``,
  and the logical tile count plus each CTA's terminating claim fit strictly inside
  the 32-bit unsigned work counter (``base + launch_grid < 2**32``); otherwise
  the caller leaves the counter pointer NULL so the kernel uses its 64-bit static
  grid-strided path without risking 32-bit wraparound.
  """
  if profile is not None:
    prof_regs, prof_thr = cuda_sm_occupancy_limits(profile)
    if l2_bytes <= 0:
      l2_bytes = int(profile.l2_bytes)
    if smem_per_sm <= 0:
      smem_per_sm = int(profile.shared_mem_bytes)
    if regs_per_sm <= 0:
      regs_per_sm = prof_regs
    if max_threads_per_sm <= 0:
      max_threads_per_sm = prof_thr
  eff_elem = elem_bytes if elem_bytes > 0 else 4
  exact_bytes = batch * m_dim * n_dim * 4
  best_score = -1.0
  best_idx = 0
  best_grid = 0
  best_sk = 1
  best_lf = False
  best_ctas = 1
  best_use_work_ctr = False

  for idx, v in enumerate(variants):
    bm = int(v["bm"])
    bn = int(v["bn"])
    bk = int(v.get("bk", 16))
    thr = int(v.get("threads", 256))
    vsmem = int(v.get("dynamic_smem_bytes", v.get("smem", 0)))
    vstatic = int(v.get("static_smem_bytes", 0))
    vregs = int(v.get("regs_per_thread", 0))
    b_m = (m_dim + bm - 1) // bm
    b_n = (n_dim + bn - 1) // bn
    base = batch * b_m * b_n
    if base <= 0:
      continue

    ctas_per_sm = compute_ctas_per_sm_py(
      thr,
      vsmem + vstatic,
      vregs,
      smem_per_sm=smem_per_sm,
      regs_per_sm=regs_per_sm,
      max_threads_per_sm=max_threads_per_sm,
    )

    sk = 1
    lf = False
    target_blocks = sm_count * (ctas_per_sm if ctas_per_sm < 2 else 2)
    if sk_buf_ok and sm_count > 0 and k_dim >= 256 and base < target_blocks:
      want_sk = (target_blocks + base - 1) // base
      min_k_per_split = max(64, bk * 4)
      want_sk = min(64, want_sk, k_dim // min_k_per_split)
      if want_sk > 1:
        ws_bytes = want_sk * exact_bytes
        if lf_buf_ok and 0 < ws_bytes <= (32 << 20):
          sk = want_sk
          lf = True
        elif k_dim >= 512 and base * 2 <= sm_count:
          sk = min(16, want_sk)
          lf = False

    eff = base * sk
    conc = (sm_count * ctas_per_sm) if sm_count > 0 else eff

    sm_eff = 1.0
    occ_factor = 1.0
    if sm_count > 0:
      if eff <= sm_count:
        sm_eff = eff / sm_count
      elif eff <= conc:
        per_sm_max = (eff + sm_count - 1) // sm_count
        sm_eff = eff / (per_sm_max * sm_count)
      else:
        waves = (eff + conc - 1) // conc
        sm_eff = eff / (waves * conc)
      active_per_sm = min(float(ctas_per_sm), max(1.0, eff / sm_count))
      occ_factor = 1.0 + 0.12 * (1.0 - 1.0 / active_per_sm)

    l2_fit = 1.0
    if l2_bytes > 0 and sm_count > 0:
      active_ctas = eff if eff < conc else conc
      k_tile = k_dim if (0 < k_dim < bk) else (bk if bk > 0 else 16)
      wave_ws = float(active_ctas) * float(bm * k_tile + bn * k_tile) * float(eff_elem)
      ratio = wave_ws / float(l2_bytes)
      if ratio <= 0.75:
        l2_fit = 1.05
      elif ratio <= 1.0:
        l2_fit = 1.05 - 0.20 * (ratio - 0.75)
      else:
        l2_fit = max(0.75, 1.0 / (1.0 + 0.15 * (ratio - 1.0)))

    pad_eff = (m_dim * n_dim) / ((b_m * bm) * (b_n * bn))
    reuse = (bm * bn) / (bm + bn)
    sk_pen = 1.0 if sk == 1 else (0.94 if lf else 0.86)
    bk_bonus = 1.05 if bk >= 32 else 1.0
    score = sm_eff * occ_factor * l2_fit * pad_eff * (0.65 + 0.35 * (reuse / 64.0)) * sk_pen * bk_bonus
    if smem_per_sm > 0 and (vsmem + vstatic) > smem_per_sm:
      score *= 0.01

    launch_grid = conc if (persistent_mode > 0 and sk == 1 and sm_count > 0 and base > conc) else eff
    use_work_ctr = persistent_mode == 2 and sk == 1 and dynamic_atomic_counter_fits_u32(base, launch_grid)
    if score > best_score:
      best_score = score
      best_idx = idx
      best_grid = launch_grid
      best_sk = sk
      best_lf = lf
      best_ctas = ctas_per_sm
      best_use_work_ctr = use_work_ctr

  return best_idx, best_grid, best_sk, best_lf, best_ctas, best_use_work_ctr


__all__ = [
  "VALID_SCHEDULER_KINDS",
  "VALID_SCHEDULER_OVERRIDES",
  "GilbertLutCache",
  "GilbertLutEntry",
  "TileSchedulerSpec",
  "choose_l2_swizzle_group",
  "choose_tile_scheduler",
  "compute_ctas_per_sm_py",
  "cuda_sm_occupancy_limits",
  "dynamic_atomic_counter_fits_u32",
  "emit_c_clc_persistent_scaffold",
  "emit_c_dynamic_atomic_loop_begin",
  "emit_c_dynamic_atomic_loop_end",
  "emit_c_gilbert_tile_coords",
  "emit_c_snake_tile_coords",
  "emit_c_static_persistent_loop_begin",
  "emit_c_static_persistent_loop_end",
  "emit_ptx_snake_tile_coords",
  "make_gilbert_tile_order",
  "pack_gilbert_lut",
  "select_tiled_variant_py",
  "snake_swizzle_py",
  "unpack_gilbert_entry",
]
