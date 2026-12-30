"""Unified GPU shared-memory layout, parametric XOR swizzle algebra, and hardware atom contracts.

Provides composable, operator-agnostic abstractions shared across CUDA, PTX, and
Metal tiled GPU kernel generators:

* :class:`SwizzleSpec` — parametric CuTe-style ``(bits, base, shift)`` XOR
  swizzle descriptor supporting 1B/2B/4B/8B element types across 32B/64B/128B
  shared-memory bank cycles, offline Python bijectivity and bank-conflict
  verification, C/CUDA/Metal expression emission, and direct PTX virtual-register
  emission.
* :class:`StageLayout` — physical shared-memory tile descriptor decoupling how
  an operand is staged and swizzled from how it is produced (bulk DMA via
  ``cp.async`` / TMA vs. arbitrary fused user-defined elementwise prologues).
* :class:`LoadAtom`, :class:`MmaAtom`, :class:`StoreAtom` — declarative hardware
  instruction contracts describing warp/CTA data movement and matrix-multiply
  register/TMEM accumulator ownership for arbitrary fused epilogues.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from .ptx import PtxEmitter


def _is_power_of_two(n: int) -> bool:
  return n > 0 and (n & (n - 1)) == 0


def _phase_bank_conflicts(
  accesses: list[tuple[int, int]],
  bank_count: int,
  bank_width_bytes: int,
) -> int:
  """Return the worst-case bank-conflict multiplicity for one concurrent phase.

  Multiple lanes reading the exact same ``bank_width_bytes``-aligned word are
  satisfied via hardware broadcast and do not conflict.  Returns ``0`` when
  conflict-free (at most one distinct word per bank), or ``k >= 2`` for a
  ``k``-way conflict.
  """
  bank_words: dict[int, set[int]] = {}
  for byte_addr, nbytes in accesses:
    w0 = byte_addr // bank_width_bytes
    w1 = (byte_addr + max(nbytes, 1) - 1) // bank_width_bytes
    for w in range(w0, w1 + 1):
      bank = w % bank_count
      bank_words.setdefault(bank, set()).add(w)
  max_ways = max((len(ws) for ws in bank_words.values()), default=0)
  return 0 if max_ways <= 1 else max_ways


@dataclass(frozen=True)
class SwizzleSpec:
  """Parametric XOR swizzle specification for 2D shared-memory tiles.

  Follows the CuTe ``Swizzle<bits, base, shift>`` algebra over 2D ``(row, col)``
  element coordinates:

  * ``bits``: number of XOR swizzle bits (``0`` = identity / unswizzled).
  * ``base``: number of low column bits kept contiguous (``1 << base`` elements
    per vector chunk, e.g. 16 bytes for ``cp.async.cg`` / ``ldmatrix``).
  * ``shift``: bit distance between the target chunk bits and the bank-cycle
    row bits in linear element offsets.
  * ``mode_tag``: human-readable swizzle family tag (``"identity"``,
    ``"K_SW32"``, ``"K_SW64"``, ``"K_SW64_TF32"``, ``"K_SW128"``,
    ``"K_SW128_TF32"``, ``"K_SW_V"``).
  """

  bits: int = 0
  base: int = 0
  shift: int = 0
  bank_count: int = 32
  bank_width_bytes: int = 4
  elem_bytes: int = 4
  row_stride_elts: int = 0
  mode_tag: str = "identity"

  def __post_init__(self) -> None:
    if self.bits < 0 or self.base < 0 or self.shift < 0:
      raise ValueError(f"SwizzleSpec bits/base/shift must be non-negative: {self}")
    if not _is_power_of_two(self.bank_count) or not _is_power_of_two(self.bank_width_bytes):
      raise ValueError(f"bank_count and bank_width_bytes must be positive powers of two: {self}")
    if not _is_power_of_two(self.elem_bytes):
      raise ValueError(f"elem_bytes must be a positive power of two: {self.elem_bytes}")
    if self.row_stride_elts < 0:
      raise ValueError(f"row_stride_elts must be non-negative: {self.row_stride_elts}")

  @classmethod
  def identity(
    cls,
    *,
    elem_bytes: int = 4,
    fast_dim: int = 0,
    vec_bytes: int = 16,
    bank_count: int = 32,
    bank_width_bytes: int = 4,
  ) -> SwizzleSpec:
    """Return an unswizzled identity :class:`SwizzleSpec`."""
    eff_vec = max(vec_bytes, elem_bytes)
    vec_elts = max(eff_vec // elem_bytes, 1)
    base = vec_elts.bit_length() - 1 if _is_power_of_two(vec_elts) else 0
    return cls(
      bits=0,
      base=base,
      shift=0,
      bank_count=bank_count,
      bank_width_bytes=bank_width_bytes,
      elem_bytes=elem_bytes,
      row_stride_elts=fast_dim,
      mode_tag="identity",
    )

  @classmethod
  def from_legacy_mode(cls, swiz_mode: int) -> SwizzleSpec:
    """Map legacy integer swizzle mode codes (``0``, ``1``, ``32``, ``64``) to :class:`SwizzleSpec`."""
    if swiz_mode == 0:
      return cls.identity(elem_bytes=4, fast_dim=0)
    if swiz_mode == 1:
      return cls(
        bits=3,
        base=2,
        shift=3,
        bank_count=32,
        bank_width_bytes=4,
        elem_bytes=4,
        row_stride_elts=32,
        mode_tag="K_SW128_TF32",
      )
    if swiz_mode == 64:
      return cls(
        bits=3,
        base=3,
        shift=3,
        bank_count=32,
        bank_width_bytes=4,
        elem_bytes=2,
        row_stride_elts=64,
        mode_tag="K_SW128",
      )
    if swiz_mode == 32:
      return cls(
        bits=2,
        base=3,
        shift=3,
        bank_count=32,
        bank_width_bytes=4,
        elem_bytes=2,
        row_stride_elts=32,
        mode_tag="K_SW64",
      )
    if swiz_mode == 128:
      return cls(
        bits=3,
        base=2,
        shift=3,
        bank_count=32,
        bank_width_bytes=4,
        elem_bytes=4,
        row_stride_elts=32,
        mode_tag="K_SW128_F32",
      )
    if swiz_mode == 644:
      return cls(
        bits=2,
        base=2,
        shift=3,
        bank_count=32,
        bank_width_bytes=4,
        elem_bytes=4,
        row_stride_elts=16,
        mode_tag="K_SW64_F32",
      )
    if swiz_mode == 322:
      return cls(
        bits=1,
        base=3,
        shift=3,
        bank_count=32,
        bank_width_bytes=4,
        elem_bytes=2,
        row_stride_elts=16,
        mode_tag="K_SW32_F16",
      )
    if swiz_mode == 12832:
      return cls(
        bits=2,
        base=3,
        shift=2,
        bank_count=32,
        bank_width_bytes=4,
        elem_bytes=4,
        row_stride_elts=32,
        mode_tag="K_SW128_32B",
      )
    if swiz_mode == 324:
      return cls(
        bits=1,
        base=2,
        shift=3,
        bank_count=32,
        bank_width_bytes=4,
        elem_bytes=4,
        row_stride_elts=8,
        mode_tag="K_SW32_F32",
      )
    raise ValueError(f"unknown legacy swiz_mode: {swiz_mode!r}")

  @classmethod
  def for_tile(
    cls,
    elem_bytes: int,
    fast_dim: int,
    *,
    vec_bytes: int = 16,
    bank_count: int = 32,
    bank_width_bytes: int = 4,
  ) -> SwizzleSpec:
    """Analytically derive a 0-way bank-conflict XOR swizzle for a 2D SMEM tile.

    Supports 1B, 2B, 4B, and 8B element types across arbitrary ``fast_dim``
    widths, producing:

    * ``K_SW128_TF32`` for 4B elements with ``row_bytes % 128 == 0`` (exact
      compatibility with Parakeet's 32-bit TF32 mode-1 swizzle
      ``col ^ (((row & 3) << 3) | (row & 4))``, conflict-free for both
      row-major and col-major ``mma.sync.m16n8k8`` as well as ``ldmatrix``).
    * ``K_SW64_TF32`` for 4B elements with ``span_bytes == 64`` (e.g.
      ``fast_dim == 16``), using ``col ^ (((row & 2) << 2) | (row & 4))`` so
      both row-major and col-major ``mma.sync.m16n8k8`` as well as ``ldmatrix``
      achieve 0-way bank conflicts.
    * ``K_SW128`` (128B swizzle, ``bits=3``) for 1B/2B/8B tiles with
      ``row_bytes % 128 == 0`` (exact match for 16-bit ``swiz_mode=64``).
    * ``K_SW64`` (64B swizzle, ``bits=2``) when ``row_bytes % 64 == 0`` (exact
      match for 16-bit ``swiz_mode=32``).
    * ``K_SW32`` (32B swizzle, ``bits=1``) when ``row_bytes % 32 == 0``.
    * ``identity`` when ``row_bytes <= vec_bytes`` (already conflict-free with
      zero padding for 16B rows) or when ``row_bytes`` is not vector-aligned.
    """
    if not _is_power_of_two(elem_bytes):
      raise ValueError(f"elem_bytes must be a positive power of two, got {elem_bytes}")
    if fast_dim <= 0:
      raise ValueError(f"fast_dim must be positive, got {fast_dim}")
    if not _is_power_of_two(bank_count) or not _is_power_of_two(bank_width_bytes):
      raise ValueError("bank_count and bank_width_bytes must be positive powers of two")
    eff_vec_bytes = max(vec_bytes, elem_bytes)
    if not _is_power_of_two(eff_vec_bytes):
      raise ValueError(f"vec_bytes must be a positive power of two, got {vec_bytes}")

    bank_cycle_bytes = bank_count * bank_width_bytes
    vec_elts = eff_vec_bytes // elem_bytes
    base = vec_elts.bit_length() - 1
    row_bytes = fast_dim * elem_bytes

    if eff_vec_bytes >= bank_cycle_bytes or row_bytes < 2 * eff_vec_bytes or row_bytes % eff_vec_bytes != 0:
      return cls(
        bits=0,
        base=base,
        shift=0,
        bank_count=bank_count,
        bank_width_bytes=bank_width_bytes,
        elem_bytes=elem_bytes,
        row_stride_elts=fast_dim,
        mode_tag="identity",
      )

    # Largest power-of-two swizzle span <= bank_cycle_bytes that divides row_bytes.
    low_pow2 = row_bytes & -row_bytes
    span_bytes = min(low_pow2, bank_cycle_bytes)
    chunks_in_span = span_bytes // eff_vec_bytes
    if chunks_in_span < 2:
      return cls(
        bits=0,
        base=base,
        shift=0,
        bank_count=bank_count,
        bank_width_bytes=bank_width_bytes,
        elem_bytes=elem_bytes,
        row_stride_elts=fast_dim,
        mode_tag="identity",
      )

    bits = chunks_in_span.bit_length() - 1
    shift = (bank_cycle_bytes // eff_vec_bytes).bit_length() - 1

    if elem_bytes == 4 and eff_vec_bytes == 16 and bank_count == 32 and bank_width_bytes == 4 and span_bytes == 128:
      mode_tag = "K_SW128_TF32"
    elif elem_bytes == 4 and eff_vec_bytes == 16 and bank_count == 32 and bank_width_bytes == 4 and span_bytes == 64:
      mode_tag = "K_SW64_TF32"
    else:
      mode_tag = f"K_SW{span_bytes}"

    return cls(
      bits=bits,
      base=base,
      shift=shift,
      bank_count=bank_count,
      bank_width_bytes=bank_width_bytes,
      elem_bytes=elem_bytes,
      row_stride_elts=fast_dim,
      mode_tag=mode_tag,
    )

  @property
  def is_swizzled(self) -> bool:
    return self.bits > 0

  @property
  def vec_elts(self) -> int:
    return 1 << self.base

  @property
  def row_shift(self) -> int:
    """Right shift applied to ``row`` before masking ``bits`` swizzle bits."""
    if self.bits == 0 or self.mode_tag in ("K_SW128_TF32", "K_SW64_TF32"):
      return 0
    if self.row_stride_elts > 0:
      row_pow2_bits = (self.row_stride_elts & -self.row_stride_elts).bit_length() - 1
      return max(0, (self.base + self.shift) - row_pow2_bits)
    return max(0, self.shift - self.bits)

  def apply_py(self, row: int, col: int) -> int:
    """Evaluate the swizzled column index in Python for offline verification."""
    if self.bits == 0:
      return col
    if self.mode_tag == "K_SW128_TF32":
      return col ^ (((row & 3) << 3) | (row & 4))
    if self.mode_tag == "K_SW64_TF32":
      return col ^ (((row & 2) << 2) | (row & 4))
    mask = (1 << self.bits) - 1
    r = (row >> self.row_shift) if self.row_shift > 0 else row
    return col ^ ((r & mask) << self.base)

  def c_col_expr(self, row_expr: str, col_expr: str) -> str:
    """Emit the exact C/CUDA/Metal expression for the swizzled column index."""
    if self.bits == 0:
      return f"({col_expr})"
    if self.mode_tag == "K_SW128_TF32":
      return f"(({col_expr}) ^ (((({row_expr}) & 3) << 3) | (({row_expr}) & 4)))"
    if self.mode_tag == "K_SW64_TF32":
      return f"(({col_expr}) ^ (((({row_expr}) & 2) << 2) | (({row_expr}) & 4)))"
    mask = (1 << self.bits) - 1
    r_term = f"(({row_expr}) >> {self.row_shift})" if self.row_shift > 0 else f"({row_expr})"
    m_term = f"({r_term} & {mask})"
    s_term = f"({m_term} << {self.base})" if self.base > 0 else m_term
    return f"(({col_expr}) ^ {s_term})"

  def ptx_emit_col(self, em: PtxEmitter, row_r: str, col_r: str) -> str:
    """Emit virtual-register PTX instructions computing the swizzled column index."""
    if self.bits == 0:
      return col_r

    def _reg_info(reg: str) -> tuple[str, int]:
      ty = em.reg_types.get(reg)
      if ty is None:
        if reg.startswith("%r") and not reg.startswith("%rd"):
          return ".b32", 32
        return ".b64", 64
      if ty in (".b32", ".u32", ".s32"):
        return ty, 32
      if ty in (".b64", ".u64", ".s64"):
        return ty, 64
      raise ValueError(f"SwizzleSpec.ptx_emit_col requires 32- or 64-bit integer register, got {reg}:{ty}")

    _, col_w = _reg_info(col_r)
    row_ty, row_w = _reg_info(row_r)
    is_32 = col_w == 32
    bw = "32" if is_32 else "64"
    alloc = em.new_b32 if is_32 else em.new_b64

    if row_w != col_w:
      row_conv = alloc()
      if is_32:
        if row_ty == ".s64":
          row_bits = em.new_b64()
          em.emit(f"mov.b64 {row_bits}, {row_r};", defs=(row_bits,), uses=(row_r,))
          em.emit(f"cvt.u32.u64 {row_conv}, {row_bits};", defs=(row_conv,), uses=(row_bits,))
        else:
          em.emit(f"cvt.u32.u64 {row_conv}, {row_r};", defs=(row_conv,), uses=(row_r,))
      else:
        if row_ty == ".s32":
          row_bits = em.new_b32()
          em.emit(f"mov.b32 {row_bits}, {row_r};", defs=(row_bits,), uses=(row_r,))
          em.emit(f"cvt.u64.u32 {row_conv}, {row_bits};", defs=(row_conv,), uses=(row_bits,))
        else:
          em.emit(f"cvt.u64.u32 {row_conv}, {row_r};", defs=(row_conv,), uses=(row_r,))
      r_reg = row_conv
    else:
      r_reg = row_r

    if self.mode_tag in ("K_SW128_TF32", "K_SW64_TF32"):
      lo_mask = 3 if self.mode_tag == "K_SW128_TF32" else 2
      lo_shift = 3 if self.mode_tag == "K_SW128_TF32" else 2
      r_lo = alloc()
      r_sh = alloc()
      r_b2 = alloc()
      r_msk = alloc()
      dst = alloc()
      em.emit(f"and.b{bw} {r_lo}, {r_reg}, {lo_mask};", defs=(r_lo,), uses=(r_reg,))
      em.emit(f"shl.b{bw} {r_sh}, {r_lo}, {lo_shift};", defs=(r_sh,), uses=(r_lo,))
      em.emit(f"and.b{bw} {r_b2}, {r_reg}, 4;", defs=(r_b2,), uses=(r_reg,))
      em.emit(f"or.b{bw} {r_msk}, {r_sh}, {r_b2};", defs=(r_msk,), uses=(r_sh, r_b2))
      em.emit(f"xor.b{bw} {dst}, {col_r}, {r_msk};", defs=(dst,), uses=(col_r, r_msk))
      return dst

    mask = (1 << self.bits) - 1
    if self.row_shift > 0:
      r_shifted = alloc()
      em.emit(f"shr.b{bw} {r_shifted}, {r_reg}, {self.row_shift};", defs=(r_shifted,), uses=(r_reg,))
    else:
      r_shifted = r_reg

    r_masked = alloc()
    em.emit(f"and.b{bw} {r_masked}, {r_shifted}, {mask};", defs=(r_masked,), uses=(r_shifted,))

    if self.base > 0:
      c_mask = alloc()
      em.emit(f"shl.b{bw} {c_mask}, {r_masked}, {self.base};", defs=(c_mask,), uses=(r_masked,))
    else:
      c_mask = r_masked

    dst = alloc()
    em.emit(f"xor.b{bw} {dst}, {col_r}, {c_mask};", defs=(dst,), uses=(col_r, c_mask))
    return dst

  def smem_stride(self, fast_dim: int) -> int:
    """Return a 16-byte-aligned, conflict-free SMEM row stride in elements.

    Always aligns the stride up to a multiple of ``max(16, vec_bytes) // elem_bytes``
    so every SMEM row starts on a 16-byte boundary for ``cp.async`` and ``ldmatrix``.
    When swizzled (``bits > 0``), returns the aligned ``fast_dim`` with zero
    extra bank-conflict padding; when unswizzled, adds minimal aligned padding
    until 16B-vectorized column accesses are 0-way conflict-free.
    """
    if fast_dim <= 0:
      raise ValueError(f"fast_dim must be positive, got {fast_dim}")
    vec_bytes = max(self.elem_bytes * (1 << self.base), 16, self.bank_width_bytes)
    align_elts = max(vec_bytes // self.elem_bytes, 1)
    aligned_fast = ((fast_dim + align_elts - 1) // align_elts) * align_elts
    if self.bits > 0:
      return aligned_fast
    vec_banks = max(vec_bytes // self.bank_width_bytes, 1)
    stride = aligned_fast
    while math.gcd((stride * self.elem_bytes) // self.bank_width_bytes, self.bank_count) > vec_banks:
      stride += align_elts
    return stride

  def check_bank_conflicts(
    self,
    rows: int,
    cols: int,
    access_pattern: str = "col_vector",
    *,
    stride: int | None = None,
  ) -> int:
    """Return worst-case bank-conflict multiplicity across SMEM transactions.

    Returns ``0`` when conflict-free (0-way bank conflicts, at most one distinct
    ``bank_width_bytes`` word per bank per phase) or ``k >= 2`` for a ``k``-way
    conflict.

    Supported ``access_pattern`` values:

    * ``"col_vector"``: 16B (or ``vec_elts * elem_bytes``) vectorized column
      access across consecutive rows (models ``ldmatrix`` and transposed vector
      SMEM reads).
    * ``"row_vector"``: cooperative vectorized row-major writes (models
      ``cp.async.cg`` / ``float4`` tile staging).
    * ``"ldmatrix"``: NVIDIA ``ldmatrix.sync.aligned.m8n8.x4`` 8-row × 16B phases.
    * ``"mma_tf32_row"``: 32-lane row-major ``mma.sync.m16n8k8`` fragment reads.
    * ``"mma_tf32_col"``: 32-lane col-major ``mma.sync.m16n8k8`` fragment reads.
    * ``"col_scalar"``: scalar element reads down each column across a phase of
      consecutive rows.
    """
    eff_stride = stride if stride is not None else (self.row_stride_elts if self.row_stride_elts >= cols else cols)
    bank_cycle_bytes = self.bank_count * self.bank_width_bytes
    vec_elts = min(1 << self.base, cols) if cols > 0 else (1 << self.base)
    vec_bytes = vec_elts * self.elem_bytes
    worst = 0

    if access_pattern in ("col_vector", "ldmatrix"):
      phase_rows = (
        8
        if access_pattern == "ldmatrix"
        else max(1, min(rows, bank_cycle_bytes // max(vec_bytes, self.bank_width_bytes)))
      )
      step_c = max(vec_elts, 1)
      for r0 in range(0, rows, phase_rows):
        r_end = min(r0 + phase_rows, rows)
        for c0 in range(0, cols, step_c):
          accesses = [((r * eff_stride + self.apply_py(r, c0)) * self.elem_bytes, vec_bytes) for r in range(r0, r_end)]
          worst = max(worst, _phase_bank_conflicts(accesses, self.bank_count, self.bank_width_bytes))
      return worst

    if access_pattern == "row_vector":
      phase_threads = max(1, bank_cycle_bytes // max(vec_bytes, self.bank_width_bytes))
      chunks_per_row = max(1, cols // max(vec_elts, 1))
      total_chunks = rows * chunks_per_row
      for ch0 in range(0, total_chunks, phase_threads):
        accesses = []
        for ch in range(ch0, min(ch0 + phase_threads, total_chunks)):
          r = ch // chunks_per_row
          c = (ch % chunks_per_row) * vec_elts
          accesses.append(((r * eff_stride + self.apply_py(r, c)) * self.elem_bytes, vec_bytes))
        worst = max(worst, _phase_bank_conflicts(accesses, self.bank_count, self.bank_width_bytes))
      return worst

    if access_pattern == "mma_tf32_row":
      for r0 in range(0, rows, 8):
        if r0 + 8 > rows:
          break
        for c0 in range(0, cols, 4):
          if c0 + 4 > cols:
            break
          accesses = []
          for lane in range(32):
            r = r0 + (lane >> 2)
            c = c0 + (lane & 3)
            accesses.append(((r * eff_stride + self.apply_py(r, c)) * self.elem_bytes, self.elem_bytes))
          worst = max(worst, _phase_bank_conflicts(accesses, self.bank_count, self.bank_width_bytes))
      return worst

    if access_pattern == "mma_tf32_col":
      for r0 in range(0, rows, 4):
        if r0 + 4 > rows:
          break
        for c0 in range(0, cols, 8):
          if c0 + 8 > cols:
            break
          accesses = []
          for lane in range(32):
            r = r0 + (lane & 3)
            c = c0 + (lane >> 2)
            accesses.append(((r * eff_stride + self.apply_py(r, c)) * self.elem_bytes, self.elem_bytes))
          worst = max(worst, _phase_bank_conflicts(accesses, self.bank_count, self.bank_width_bytes))
      return worst

    if access_pattern == "col_scalar":
      phase_rows = max(1, min(rows, bank_cycle_bytes // max(self.elem_bytes, self.bank_width_bytes)))
      for r0 in range(0, rows, phase_rows):
        r_end = min(r0 + phase_rows, rows)
        for c in range(cols):
          accesses = [
            ((r * eff_stride + self.apply_py(r, c)) * self.elem_bytes, self.elem_bytes) for r in range(r0, r_end)
          ]
          worst = max(worst, _phase_bank_conflicts(accesses, self.bank_count, self.bank_width_bytes))
      return worst

    raise ValueError(f"unknown access_pattern: {access_pattern!r}")


@dataclass(frozen=True)
class StageLayout:
  """Physical shared-memory staging layout for one 2D tile operand.

  Decouples physical SMEM placement and XOR swizzling from whether the tile
  producer uses bulk DMA (``cp_async_16`` / ``tma_load``) or arbitrary fused
  user-defined elementwise prologue expressions.
  """

  slow_dim: int
  fast_dim: int
  stride: int
  elem_bytes: int
  swizzle: SwizzleSpec
  col_major: bool = False
  copy_kind: str = "elementwise"

  @classmethod
  def for_operand(
    cls,
    slow_dim: int,
    fast_dim: int,
    elem_bytes: int,
    *,
    col_major: bool = False,
    copy_kind: str = "elementwise",
    swizzle: SwizzleSpec | None = None,
    use_swizzle: bool = True,
    vec_bytes: int = 16,
  ) -> StageLayout:
    """Build a :class:`StageLayout` with analytically derived swizzle and stride."""
    if swizzle is None:
      if use_swizzle:
        swizzle = SwizzleSpec.for_tile(elem_bytes, fast_dim, vec_bytes=vec_bytes)
      else:
        swizzle = SwizzleSpec.identity(elem_bytes=elem_bytes, fast_dim=fast_dim, vec_bytes=vec_bytes)
    stride = swizzle.smem_stride(fast_dim)
    return cls(
      slow_dim=slow_dim,
      fast_dim=fast_dim,
      stride=stride,
      elem_bytes=elem_bytes,
      swizzle=swizzle,
      col_major=col_major,
      copy_kind=copy_kind,
    )

  @property
  def stage_elts(self) -> int:
    return self.slow_dim * self.stride

  @property
  def stage_bytes(self) -> int:
    return self.stage_elts * self.elem_bytes

  def smem_offset_expr(
    self,
    sh_name: str,
    stage_expr: str | None,
    row_expr: str,
    col_expr: str,
    *,
    flat_tile_size: int | None = None,
  ) -> str:
    """Return the C/CUDA/Metal element reference into this staged SMEM tile."""
    c_idx = self.swizzle.c_col_expr(row_expr, col_expr)
    inner = f"({row_expr}) * {self.stride} + {c_idx}"
    if stage_expr is None:
      return f"{sh_name}[{inner}]"
    if flat_tile_size is not None:
      return f"{sh_name}[({stage_expr}) * {flat_tile_size} + {inner}]"
    return f"{sh_name}[{stage_expr}][{inner}]"


# ---------------------------------------------------------------------------
# Declarative Hardware Atom Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadAtom:
  """Declarative contract for one GPU warp/CTA/thread load instruction."""

  kind: str
  scope: str  # "thread" | "warp" | "cta"
  src_space: str  # "global" | "shared"
  dst_space: str  # "shared" | "register"
  bytes_per_inst: int
  elem_bytes: int
  align_bytes: int
  requires_swizzle: bool = False
  supported_swizzles: tuple[str, ...] = ("identity", "K_SW32", "K_SW64", "K_SW64_TF32", "K_SW128", "K_SW128_TF32")
  min_sm: tuple[int, int] = (8, 0)
  ptx_op: str = ""

  @property
  def elems_per_inst(self) -> int:
    return self.bytes_per_inst // max(self.elem_bytes, 1)


@dataclass(frozen=True)
class StoreAtom:
  """Declarative contract for one GPU warp/CTA/thread store instruction."""

  kind: str
  scope: str  # "thread" | "warp" | "cta"
  src_space: str  # "register" | "shared"
  dst_space: str  # "global" | "shared"
  bytes_per_inst: int
  elem_bytes: int
  align_bytes: int
  requires_swizzle: bool = False
  supported_swizzles: tuple[str, ...] = ("identity", "K_SW32", "K_SW64", "K_SW64_TF32", "K_SW128", "K_SW128_TF32")
  min_sm: tuple[int, int] = (0, 0)
  ptx_op: str = ""

  @property
  def elems_per_inst(self) -> int:
    return self.bytes_per_inst // max(self.elem_bytes, 1)


@dataclass(frozen=True)
class MmaAtom:
  """Declarative contract for one hardware matrix multiply-accumulate instruction.

  Provides both exact Python coordinate evaluation (:meth:`c_coord_py`) and
  C/CUDA/Metal expression emission (:meth:`c_coord_exprs`) for accumulator
  element ownership, enabling arbitrary fused epilogues without hard-coding
  per-architecture lane formulas across emitters.
  """

  kind: str
  m: int
  n: int
  k: int
  a_dtype: str
  b_dtype: str
  acc_dtype: str = "float32"
  threads: int = 32
  cta_group: int = 1
  uses_tmem: bool = False
  opaque_lane_layout: bool = False
  min_sm: tuple[int, int] = (0, 0)
  ptx_op: str = ""

  @property
  def threads_per_cta(self) -> int:
    return self.threads // max(self.cta_group, 1)

  @property
  def acc_elems_per_thread(self) -> int:
    return (self.m * self.n) // self.threads

  @property
  def vec2_epilogue_contiguous(self) -> bool:
    return not self.opaque_lane_layout and self.kind in (
      "mma_sync_m16n8k8_tf32",
      "mma_sync_m16n8k16_f16",
      "mma_sync_m16n8k16_bf16",
      "wgmma_m64nNk8",
      "wgmma_m64nNk16",
      "wgmma_m64nNk32",
    )

  def c_coord_py(self, lane: int, elem_idx: int, *, cta_rank: int | None = None) -> tuple[int, int] | None:
    """Return the exact ``(row, col)`` accumulator coordinate owned by ``(lane, elem_idx)``.

    Returns ``None`` when :attr:`opaque_lane_layout` is ``True`` (e.g. Apple
    Metal ``simdgroup_matrix``, whose register-fragment lane ownership is
    hardware-opaque and must be materialized via ``simdgroup_store``).

    For ``tcgen05_2cta`` (``cta_group == 2``), pass either the CTA-pair logical
    thread index ``lane`` in ``[0, 256)`` with ``cta_rank=None``, or the
    CTA-local thread index ``lane`` in ``[0, 128)`` with ``cta_rank`` in
    ``(0, 1)``; within each CTA, TMEM datapath ownership is ``warp * 32 + lane``.
    """
    if self.opaque_lane_layout:
      return None

    n_elems = self.acc_elems_per_thread
    if not (0 <= elem_idx < n_elems):
      raise ValueError(f"elem_idx {elem_idx} out of range [0, {n_elems}) for {self.kind}")

    if self.kind == "tcgen05_2cta":
      if cta_rank is None:
        if not (0 <= lane < self.threads):
          raise ValueError(f"lane {lane} out of range [0, {self.threads}) for {self.kind}")
        cta = (lane >> 7) & 1
        local_tid = lane & 127
      else:
        if cta_rank not in (0, 1):
          raise ValueError(f"cta_rank must be 0 or 1 for {self.kind}, got {cta_rank}")
        if not (0 <= lane < self.threads_per_cta):
          raise ValueError(f"CTA-local lane {lane} out of range [0, {self.threads_per_cta}) for {self.kind}")
        cta = cta_rank
        local_tid = lane
      warp_in_wg = (local_tid >> 5) & 3
      sub_lane = local_tid & 31
      return cta * 128 + warp_in_wg * 32 + sub_lane, elem_idx

    if not (0 <= lane < self.threads):
      raise ValueError(f"lane {lane} out of range [0, {self.threads}) for {self.kind}")

    if self.kind in ("mma_sync_m16n8k8_tf32", "mma_sync_m16n8k16_f16", "mma_sync_m16n8k16_bf16"):
      grp = lane >> 2
      tid4 = lane & 3
      row = grp + ((elem_idx >> 1) << 3)
      col = (tid4 << 1) + (elem_idx & 1)
      return row, col

    if self.kind in ("wgmma_m64nNk8", "wgmma_m64nNk16", "wgmma_m64nNk32"):
      warp_id = (lane >> 5) & 3
      sub_lane = lane & 31
      grp = sub_lane >> 2
      tid4 = sub_lane & 3
      blk = elem_idx >> 2
      sub = elem_idx & 3
      row = warp_id * 16 + grp + ((sub >> 1) << 3)
      col = blk * 8 + (tid4 << 1) + (sub & 1)
      return row, col

    if self.kind == "tcgen05_1cta":
      warp_in_wg = (lane >> 5) & 3
      sub_lane = lane & 31
      return warp_in_wg * 32 + sub_lane, elem_idx

    raise ValueError(f"unsupported MmaAtom kind for c_coord_py: {self.kind!r}")

  def c_coord_exprs(
    self,
    warp_m_base: str,
    warp_n_base: str,
    rm: str | int,
    rn: str | int,
    elem_idx: str | int,
    *,
    grp_expr: str = "parakeet_grp",
    tid4_expr: str = "parakeet_tid4",
    lane_expr: str = "parakeet_lane",
    tid_expr: str = "parakeet_tid",
    cta_rank_expr: str = "parakeet_cta_rank",
  ) -> tuple[str, str] | None:
    """Return ``(row_expr, col_expr)`` C/CUDA expressions for accumulator element ownership.

    Returns ``None`` when :attr:`opaque_lane_layout` is ``True`` (e.g. Apple
    Metal ``simdgroup_matrix``, which must be stored through threadgroup memory
    with ``simdgroup_store``).
    """
    if self.opaque_lane_layout:
      return None

    rm_s = rm if (isinstance(rm, str) and rm.isidentifier()) else f"({rm})"
    rn_s = rn if (isinstance(rn, str) and rn.isidentifier()) else f"({rn})"
    m_off = f"{rm_s} * {self.m}" if not isinstance(rm, int) else ("" if rm == 0 else str(rm * self.m))
    n_off = f"{rn_s} * {self.n}" if not isinstance(rn, int) else ("" if rn == 0 else str(rn * self.n))
    row_base = f"{warp_m_base} + {m_off}" if m_off else warp_m_base
    col_base = f"{warp_n_base} + {n_off}" if n_off else warp_n_base

    if self.kind in ("mma_sync_m16n8k8_tf32", "mma_sync_m16n8k16_f16", "mma_sync_m16n8k16_bf16"):
      if isinstance(elem_idx, int):
        r_add = (elem_idx >> 1) << 3
        c_add = elem_idx & 1
        row_e = f"{row_base} + {grp_expr}" + (f" + {r_add}" if r_add else "")
        col_e = f"{col_base} + ({tid4_expr} << 1)" + (f" + {c_add}" if c_add else "")
        return row_e, col_e
      row_e = f"{row_base} + {grp_expr} + (({elem_idx} >> 1) << 3)"
      col_e = f"{col_base} + ({tid4_expr} << 1) + ({elem_idx} & 1)"
      return row_e, col_e

    if self.kind in ("wgmma_m64nNk8", "wgmma_m64nNk16", "wgmma_m64nNk32"):
      warp_m_off = f"((({tid_expr} >> 5) & 3) << 4)"
      if isinstance(elem_idx, int):
        blk_off = (elem_idx >> 2) << 3
        sub = elem_idx & 3
        r_add = (sub >> 1) << 3
        c_add = sub & 1
        row_e = f"{row_base} + {warp_m_off} + {grp_expr}" + (f" + {r_add}" if r_add else "")
        col_e = (
          f"{col_base}"
          + (f" + {blk_off}" if blk_off else "")
          + f" + ({tid4_expr} << 1)"
          + (f" + {c_add}" if c_add else "")
        )
        return row_e, col_e
      row_e = f"{row_base} + {warp_m_off} + {grp_expr} + ((({elem_idx} & 3) >> 1) << 3)"
      col_e = f"{col_base} + (({elem_idx} >> 2) << 3) + ({tid4_expr} << 1) + ({elem_idx} & 1)"
      return row_e, col_e

    if self.kind == "tcgen05_1cta":
      tmem_lane = f"((({tid_expr} >> 5) & 3) * 32 + ({lane_expr}))"
      row_e = f"{row_base} + {tmem_lane}"
      col_e = f"{col_base} + {elem_idx}" if elem_idx != 0 else col_base
      return row_e, col_e

    if self.kind == "tcgen05_2cta":
      tmem_lane = f"((({tid_expr} >> 5) & 3) * 32 + ({lane_expr}))"
      cta_m_off = f"(({cta_rank_expr} & 1) * 128)"
      row_e = f"{row_base} + {cta_m_off} + {tmem_lane}"
      col_e = f"{col_base} + {elem_idx}" if elem_idx != 0 else col_base
      return row_e, col_e

    raise ValueError(f"unsupported MmaAtom kind for c_coord_exprs: {self.kind!r}")


def _normalize_dtype(dtype: str) -> str:
  d = dtype.strip().lower()
  aliases = {
    "f32": "float32",
    "fp32": "float32",
    "tf32": "float32",
    "float": "float32",
    "float32": "float32",
    "f16": "float16",
    "fp16": "float16",
    "half": "float16",
    "float16": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "f64": "float64",
    "fp64": "float64",
    "double": "float64",
    "float64": "float64",
    "f8": "float8",
    "fp8": "float8",
    "float8": "float8",
    "e4m3": "float8_e4m3",
    "fp8_e4m3": "float8_e4m3",
    "float8_e4m3": "float8_e4m3",
    "float8_e4m3fn": "float8_e4m3",
    "e5m2": "float8_e5m2",
    "fp8_e5m2": "float8_e5m2",
    "float8_e5m2": "float8_e5m2",
    "i8": "int8",
    "int8": "int8",
  }
  if d not in aliases:
    raise ValueError(f"unknown MMA dtype: {dtype!r}")
  return aliases[d]


MMA_SYNC_M16N8K8_TF32 = MmaAtom(
  kind="mma_sync_m16n8k8_tf32",
  m=16,
  n=8,
  k=8,
  a_dtype="float32",
  b_dtype="float32",
  acc_dtype="float32",
  threads=32,
  uses_tmem=False,
  min_sm=(8, 0),
  ptx_op="mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32",
)

MMA_SYNC_M16N8K16_F16 = MmaAtom(
  kind="mma_sync_m16n8k16_f16",
  m=16,
  n=8,
  k=16,
  a_dtype="float16",
  b_dtype="float16",
  acc_dtype="float32",
  threads=32,
  uses_tmem=False,
  min_sm=(8, 0),
  ptx_op="mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
)

MMA_SYNC_M16N8K16_BF16 = MmaAtom(
  kind="mma_sync_m16n8k16_bf16",
  m=16,
  n=8,
  k=16,
  a_dtype="bfloat16",
  b_dtype="bfloat16",
  acc_dtype="float32",
  threads=32,
  uses_tmem=False,
  min_sm=(8, 0),
  ptx_op="mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
)

SIMDGROUP_8X8X8 = MmaAtom(
  kind="simdgroup_8x8x8",
  m=8,
  n=8,
  k=8,
  a_dtype="float32",
  b_dtype="float32",
  acc_dtype="float32",
  threads=32,
  uses_tmem=False,
  opaque_lane_layout=True,
  min_sm=(0, 0),
  ptx_op="simdgroup_multiply_accumulate",
)


_WGMMA_DTYPE_SPEC: dict[str, tuple[str, int, str]] = {
  "float32": ("wgmma_m64nNk8", 8, "tf32"),
  "float16": ("wgmma_m64nNk16", 16, "f16"),
  "bfloat16": ("wgmma_m64nNk16", 16, "bf16"),
  "float8": ("wgmma_m64nNk32", 32, "e4m3"),
  "float8_e4m3": ("wgmma_m64nNk32", 32, "e4m3"),
  "float8_e5m2": ("wgmma_m64nNk32", 32, "e5m2"),
}

_TCGEN05_DTYPE_SPEC: dict[str, tuple[str, int, str]] = {
  "float32": ("tf32", 8, "float32"),
  "float16": ("f16", 16, "float32"),
  "bfloat16": ("f16", 16, "float32"),
  "float8": ("f8f6f4", 32, "float32"),
  "float8_e4m3": ("f8f6f4", 32, "float32"),
  "float8_e5m2": ("f8f6f4", 32, "float32"),
  "int8": ("i8", 32, "int32"),
}


def select_mma_atom(
  kind: str,
  dtype: str = "float32",
  *,
  shape: tuple[int, int, int] | None = None,
) -> MmaAtom:
  """Select the declarative :class:`MmaAtom` contract for ``(kind, dtype)`` and optional ``(m, n, k)`` shape."""
  norm_dt = _normalize_dtype(dtype)
  k = kind.strip()

  if k == "mma_sync_m16n8k8_tf32":
    return MMA_SYNC_M16N8K8_TF32
  if k == "mma_sync_m16n8k16_f16":
    return MMA_SYNC_M16N8K16_F16
  if k == "mma_sync_m16n8k16_bf16":
    return MMA_SYNC_M16N8K16_BF16
  if k in ("wmma", "mma_sync", "cuda"):
    if norm_dt == "float32":
      return MMA_SYNC_M16N8K8_TF32
    if norm_dt == "float16":
      return MMA_SYNC_M16N8K16_F16
    if norm_dt == "bfloat16":
      return MMA_SYNC_M16N8K16_BF16
    raise ValueError(f"unsupported dtype {dtype!r} for mma.sync")

  if k in ("wgmma", "wgmma_m64nNk8", "wgmma_m64nNk16", "wgmma_m64nNk32"):
    spec = _WGMMA_DTYPE_SPEC.get(norm_dt)
    if spec is None:
      raise ValueError(f"unsupported dtype {dtype!r} for {k}")
    atom_kind, k_dim, ptx_dt = spec
    if k != "wgmma" and k != atom_kind:
      raise ValueError(f"dtype {dtype!r} requires {atom_kind} (k={k_dim}), not {k}")
    m_dim, n_dim, eff_k = (int(shape[0]), int(shape[1]), int(shape[2])) if shape is not None else (64, 64, k_dim)
    return MmaAtom(
      kind=atom_kind,
      m=m_dim,
      n=n_dim,
      k=eff_k,
      a_dtype=norm_dt,
      b_dtype=norm_dt,
      acc_dtype="float32",
      threads=128,
      uses_tmem=False,
      min_sm=(9, 0),
      ptx_op=f"wgmma.mma_async.sync.aligned.m{m_dim}n{n_dim}k{eff_k}.f32.{ptx_dt}.{ptx_dt}",
    )

  if k in ("tcgen05", "tcgen05_1cta"):
    spec = _TCGEN05_DTYPE_SPEC.get(norm_dt)
    if spec is None:
      raise ValueError(f"unsupported dtype {dtype!r} for tcgen05_1cta")
    kind_tok, k_dim, acc_dt = spec
    m_dim, n_dim, eff_k = (int(shape[0]), int(shape[1]), int(shape[2])) if shape is not None else (128, 128, k_dim)
    return MmaAtom(
      kind="tcgen05_1cta",
      m=m_dim,
      n=n_dim,
      k=eff_k,
      a_dtype=norm_dt,
      b_dtype=norm_dt,
      acc_dtype=acc_dt,
      threads=128,
      cta_group=1,
      uses_tmem=True,
      min_sm=(10, 0),
      ptx_op=f"tcgen05.mma.cta_group::1.kind::{kind_tok}",
    )

  if k == "tcgen05_2cta":
    spec = _TCGEN05_DTYPE_SPEC.get(norm_dt)
    if spec is None:
      raise ValueError(f"unsupported dtype {dtype!r} for tcgen05_2cta")
    kind_tok, k_dim, acc_dt = spec
    m_dim, n_dim, eff_k = (int(shape[0]), int(shape[1]), int(shape[2])) if shape is not None else (256, 128, k_dim)
    return MmaAtom(
      kind="tcgen05_2cta",
      m=m_dim,
      n=n_dim,
      k=eff_k,
      a_dtype=norm_dt,
      b_dtype=norm_dt,
      acc_dtype=acc_dt,
      threads=256,
      cta_group=2,
      uses_tmem=True,
      min_sm=(10, 0),
      ptx_op=f"tcgen05.mma.cta_group::2.kind::{kind_tok}",
    )

  if k in ("simdgroup_8x8x8", "simdgroup_matrix", "metal"):
    if norm_dt == "float32":
      return SIMDGROUP_8X8X8
    return MmaAtom(
      kind="simdgroup_8x8x8",
      m=8,
      n=8,
      k=8,
      a_dtype=norm_dt,
      b_dtype=norm_dt,
      acc_dtype="float32",
      threads=32,
      uses_tmem=False,
      opaque_lane_layout=True,
      min_sm=(0, 0),
      ptx_op="simdgroup_multiply_accumulate",
    )

  raise ValueError(f"unknown MMA atom kind: {kind!r}")


def select_load_atom(kind: str, elem_bytes: int = 4) -> LoadAtom:
  """Return a canonical :class:`LoadAtom` descriptor for ``(kind, elem_bytes)``."""
  if not _is_power_of_two(elem_bytes):
    raise ValueError(f"elem_bytes must be a positive power of two, got {elem_bytes}")
  if kind == "cp_async_16":
    return LoadAtom(
      kind="cp_async_16",
      scope="thread",
      src_space="global",
      dst_space="shared",
      bytes_per_inst=16,
      elem_bytes=elem_bytes,
      align_bytes=16,
      requires_swizzle=False,
      min_sm=(8, 0),
      ptx_op="cp.async.cg.shared.global",
    )
  if kind == "ldmatrix_x4":
    return LoadAtom(
      kind="ldmatrix_x4",
      scope="warp",
      src_space="shared",
      dst_space="register",
      bytes_per_inst=512,
      elem_bytes=elem_bytes,
      align_bytes=16,
      requires_swizzle=True,
      min_sm=(7, 5),
      ptx_op="ldmatrix.sync.aligned.m8n8.x4.shared.b16",
    )
  if kind == "tma_load":
    return LoadAtom(
      kind="tma_load",
      scope="cta",
      src_space="global",
      dst_space="shared",
      bytes_per_inst=128,
      elem_bytes=elem_bytes,
      align_bytes=16,
      requires_swizzle=True,
      supported_swizzles=("identity", "K_SW32", "K_SW64", "K_SW128"),
      min_sm=(9, 0),
      ptx_op="cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes",
    )
  raise ValueError(f"unknown LoadAtom kind: {kind!r}")


def select_store_atom(kind: str, elem_bytes: int = 4) -> StoreAtom:
  """Return a canonical :class:`StoreAtom` descriptor for ``(kind, elem_bytes)``."""
  if not _is_power_of_two(elem_bytes):
    raise ValueError(f"elem_bytes must be a positive power of two, got {elem_bytes}")
  if kind == "st_global_v2":
    nbytes = 2 * elem_bytes
    return StoreAtom(
      kind="st_global_v2",
      scope="thread",
      src_space="register",
      dst_space="global",
      bytes_per_inst=nbytes,
      elem_bytes=elem_bytes,
      align_bytes=nbytes,
      requires_swizzle=False,
      min_sm=(0, 0),
      ptx_op="st.global.v2",
    )
  if kind == "st_global_v4":
    nbytes = 4 * elem_bytes
    return StoreAtom(
      kind="st_global_v4",
      scope="thread",
      src_space="register",
      dst_space="global",
      bytes_per_inst=nbytes,
      elem_bytes=elem_bytes,
      align_bytes=min(16, nbytes),
      requires_swizzle=False,
      min_sm=(0, 0),
      ptx_op="st.global.v4",
    )
  if kind == "stmatrix_x2":
    return StoreAtom(
      kind="stmatrix_x2",
      scope="warp",
      src_space="register",
      dst_space="shared",
      bytes_per_inst=256,
      elem_bytes=elem_bytes,
      align_bytes=16,
      requires_swizzle=True,
      min_sm=(9, 0),
      ptx_op="stmatrix.sync.aligned.m8n8.x2.shared::cta.b16",
    )
  if kind == "stmatrix_x4":
    return StoreAtom(
      kind="stmatrix_x4",
      scope="warp",
      src_space="register",
      dst_space="shared",
      bytes_per_inst=512,
      elem_bytes=elem_bytes,
      align_bytes=16,
      requires_swizzle=True,
      min_sm=(9, 0),
      ptx_op="stmatrix.sync.aligned.m8n8.x4.shared::cta.b16",
    )
  if kind == "tma_store":
    return StoreAtom(
      kind="tma_store",
      scope="cta",
      src_space="shared",
      dst_space="global",
      bytes_per_inst=128,
      elem_bytes=elem_bytes,
      align_bytes=16,
      requires_swizzle=True,
      supported_swizzles=("identity", "K_SW32", "K_SW64", "K_SW128"),
      min_sm=(9, 0),
      ptx_op="cp.async.bulk.tensor.2d.global.shared::cta",
    )
  raise ValueError(f"unknown StoreAtom kind: {kind!r}")


__all__ = [
  "LoadAtom",
  "MMA_SYNC_M16N8K16_BF16",
  "MMA_SYNC_M16N8K16_F16",
  "MMA_SYNC_M16N8K8_TF32",
  "MmaAtom",
  "SIMDGROUP_8X8X8",
  "StageLayout",
  "StoreAtom",
  "SwizzleSpec",
  "select_load_atom",
  "select_mma_atom",
  "select_store_atom",
]
