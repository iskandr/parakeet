"""Operator-agnostic, architecture-parameterized 2D CTA tile-order schedules.

Provides exact, bijective 2D threadblock traversal schedules for tiled GPU
kernels (CUDA C++, Metal Shading Language, and direct PTX) without assuming
any specific operator or payload:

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


__all__ = [
  "GilbertLutCache",
  "GilbertLutEntry",
  "choose_l2_swizzle_group",
  "emit_c_gilbert_tile_coords",
  "emit_c_snake_tile_coords",
  "emit_ptx_snake_tile_coords",
  "make_gilbert_tile_order",
  "pack_gilbert_lut",
  "snake_swizzle_py",
  "unpack_gilbert_entry",
]
