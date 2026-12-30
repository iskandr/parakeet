"""Columnar alignment inputs with zero-based positions, encoded CIGAR and BAM nibble order."""

from __future__ import annotations

import array
import importlib
import importlib.util
import re
import struct
import sys
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .arrow import Table, from_arrow
from .lib.adverbs import imap, parfor, scatter_add
from .ragged import RaggedArray

_BASES = "=ACMGRSVTWYHKDBN"
_CIGAR = "MIDNSHP=X"

# 256-entry ASCII -> BAM 4-bit IUPAC nibble LUT (255 = invalid character).
_BASE_LUT = np.full(256, 255, dtype=np.uint8)
for _code, _ch in enumerate(_BASES):
  _BASE_LUT[ord(_ch)] = _code
  _BASE_LUT[ord(_ch.lower())] = _code

_PACK_b = struct.Struct("<b").pack
_PACK_h = struct.Struct("<h").pack
_PACK_H = struct.Struct("<H").pack
_PACK_i = struct.Struct("<i").pack
_PACK_I = struct.Struct("<I").pack
_PACK_f = struct.Struct("<f").pack
_PACK_d = struct.Struct("<d").pack

_ARRAY_TYPECODE_TO_BAM: dict[str, tuple[int, Any]] = {
  "b": (ord("c"), _PACK_b),
  "B": (ord("C"), None),
  "h": (ord("s"), _PACK_h),
  "H": (ord("S"), _PACK_H),
  "i": (ord("i"), _PACK_i),
  "I": (ord("I"), _PACK_I),
  "f": (ord("f"), _PACK_f),
}

_IS_LITTLE_ENDIAN = sys.byteorder == "little"
_OPTIONAL_EXTRACTOR_CHECKED = False
_OPTIONAL_EXTRACTOR: Any = None


def _get_optional_pysam_extractor() -> Any:
  """Lazily discover an optional external pysam columnar extractor package if installed."""
  global _OPTIONAL_EXTRACTOR_CHECKED, _OPTIONAL_EXTRACTOR
  if _OPTIONAL_EXTRACTOR_CHECKED:
    return _OPTIONAL_EXTRACTOR
  _OPTIONAL_EXTRACTOR_CHECKED = True
  try:
    if importlib.util.find_spec("pysam_columnar") is not None:
      mod = importlib.import_module("pysam_columnar")
      fn = getattr(mod, "extract_records", None)
      if callable(fn):
        _OPTIONAL_EXTRACTOR = fn
  except Exception:  # noqa: BLE001 - optional accelerator must never break pure-Python path
    _OPTIONAL_EXTRACTOR = None
  return _OPTIONAL_EXTRACTOR


@dataclass(frozen=True, eq=False)
class AlignmentGeometry:
  """Lean core alignment view (coordinates, MAPQ, flags, CIGAR, 4-bit packed bases, qualities, validity).

  Excludes optional metadata columns (``qname``, ``aux``) so ``@par.jit`` kernels
  operating on alignment geometry share a single compiled specialization regardless
  of whether optional metadata columns are populated.
  """

  __parakeet_record__ = True
  chrom_id: Any
  pos: Any
  mapq: Any
  flag: Any
  tlen: Any
  rnext: Any
  pnext: Any
  cigar: RaggedArray
  seq: RaggedArray
  lengths: Any
  qual: RaggedArray
  has_seq: Any
  has_qual: Any
  references: tuple

  def __len__(self) -> int:
    return len(self.pos)

  def base_code(self, row, index):
    if index < 0 or index >= self.lengths[row]:
      raise IndexError("base index outside sequence")
    word = self.seq[row, index // 2]
    return (word >> (4 if index % 2 == 0 else 0)) & 15

  def passing(self, min_mapq=0, excluded_flags=4):
    return (self.mapq >= min_mapq) & ((self.flag & excluded_flags) == 0)


@dataclass(frozen=True, eq=False)
class AlignmentBatch:
  """Columnar read-alignment batch (coordinates, MAPQ, flags, CIGAR, 4-bit packed bases, qualities, optional QNAME/aux) crossing ``@par.jit`` zero-copy."""

  __parakeet_record__ = True
  chrom_id: Any
  pos: Any
  mapq: Any
  flag: Any
  tlen: Any
  rnext: Any
  pnext: Any
  cigar: RaggedArray
  seq: RaggedArray
  lengths: Any
  qual: RaggedArray
  references: tuple
  has_seq: Any = None
  has_qual: Any = None
  qname: RaggedArray | None = None
  aux: RaggedArray | None = None

  def __len__(self) -> int:
    return len(self.pos)

  @property
  def geometry(self) -> AlignmentGeometry:
    """Return a zero-copy :class:`AlignmentGeometry` view excluding optional metadata columns."""
    hs = self.has_seq if self.has_seq is not None else (self.lengths > 0)
    hq = self.has_qual if self.has_qual is not None else (np.diff(self.qual.offsets) > 0)
    return AlignmentGeometry(
      self.chrom_id,
      self.pos,
      self.mapq,
      self.flag,
      self.tlen,
      self.rnext,
      self.pnext,
      self.cigar,
      self.seq,
      self.lengths,
      self.qual,
      hs,
      hq,
      self.references,
    )

  @property
  def nbytes(self) -> int:
    """Total NumPy array payload bytes owned or referenced by this batch."""
    total = 0
    for col in (
      self.chrom_id,
      self.pos,
      self.mapq,
      self.flag,
      self.tlen,
      self.rnext,
      self.pnext,
      self.lengths,
      self.has_seq,
      self.has_qual,
    ):
      if isinstance(col, np.ndarray):
        total += int(col.nbytes)
    for rcol in (self.cigar, self.seq, self.qual, self.qname, self.aux):
      if isinstance(rcol, RaggedArray):
        total += int(rcol.values.nbytes) + int(rcol.offsets.nbytes)
    return total

  def base_code(self, row, index):
    if index < 0 or index >= self.lengths[row]:
      raise IndexError("base index outside sequence")
    word = self.seq[row, index // 2]
    return (word >> (4 if index % 2 == 0 else 0)) & 15

  def qname_str(self, row: int) -> str | None:
    """Decode the exact QNAME string for ``row``, or ``None`` if unavailable."""
    if self.qname is None:
      return None
    raw = self.qname[row]
    if len(raw) == 0:
      return None
    return bytes(raw).decode("utf-8")

  def passing(self, min_mapq=0, excluded_flags=4):
    return (self.mapq >= min_mapq) & ((self.flag & excluded_flags) == 0)


def _validate_ragged_col(col: Any, dt: Any, n: int, label: str) -> None:
  if (
    not isinstance(col, RaggedArray)
    or col.values.dtype != dt
    or col.values.ndim != 1
    or not isinstance(col.offsets, np.ndarray)
    or col.offsets.ndim != 1
    or col.offsets.dtype.kind not in "iu"
    or len(col.offsets) != n + 1
  ):
    raise ValueError(f"invalid alignment {label} ragged column type or length")
  if col.offsets[0] != 0 or col.offsets[-1] != len(col.values) or np.any(col.offsets[1:] < col.offsets[:-1]):
    raise ValueError(f"invalid alignment {label} row boundaries")


def _validated(batch: AlignmentBatch) -> AlignmentBatch:
  n = len(batch)
  for col in (batch.chrom_id, batch.pos, batch.mapq, batch.flag, batch.tlen, batch.rnext, batch.pnext, batch.lengths):
    if not isinstance(col, np.ndarray) or col.ndim != 1 or len(col) != n or col.dtype.kind not in "iu":
      raise ValueError("alignment core fields must be integer vectors of equal length")
  if len(set(batch.references)) != len(batch.references):
    raise ValueError("reference names must be unique")
  if np.any(batch.mapq < 0) or np.any(batch.mapq > 255) or np.any(batch.flag < 0) or np.any(batch.flag > 65535):
    raise ValueError("MAPQ or flags exceed the BAM core field width")
  for ids in (batch.chrom_id, batch.rnext):
    if np.any(ids < -1) or np.any(ids >= len(batch.references)):
      raise ValueError("reference id is outside the header dictionary")
  if np.any(batch.lengths < 0) or np.any(batch.pos < -1) or np.any(batch.pnext < -1):
    raise ValueError("invalid alignment length or position")
  for col, dt, label in (
    (batch.cigar, np.uint32, "cigar"),
    (batch.seq, np.uint8, "seq"),
    (batch.qual, np.uint8, "qual"),
  ):
    _validate_ragged_col(col, dt, n, label)
  if np.any(np.diff(batch.seq.offsets) != batch.lengths // 2 + batch.lengths % 2):
    raise ValueError("packed sequence rows require one high nibble per first base")
  qlen = np.diff(batch.qual.offsets)
  if np.any((qlen != 0) & (qlen != batch.lengths)):
    raise ValueError("quality row length must match its sequence")
  if batch.has_seq is not None:
    if (
      not isinstance(batch.has_seq, np.ndarray)
      or batch.has_seq.ndim != 1
      or len(batch.has_seq) != n
      or batch.has_seq.dtype != np.bool_
    ):
      raise ValueError("has_seq must be a boolean vector of length len(batch)")
    if np.any(batch.has_seq != (batch.lengths > 0)):
      raise ValueError("has_seq disagrees with sequence lengths")
  if batch.has_qual is not None:
    if (
      not isinstance(batch.has_qual, np.ndarray)
      or batch.has_qual.ndim != 1
      or len(batch.has_qual) != n
      or batch.has_qual.dtype != np.bool_
    ):
      raise ValueError("has_qual must be a boolean vector of length len(batch)")
    if batch.has_seq is not None and np.any(batch.has_qual & ~batch.has_seq):
      raise ValueError("has_qual cannot be True when sequence is missing")
    if np.any(qlen != np.where(batch.has_qual, batch.lengths, 0)):
      raise ValueError("has_qual disagrees with quality row lengths")
  if batch.qname is not None:
    _validate_ragged_col(batch.qname, np.uint8, n, "qname")
  if batch.aux is not None:
    _validate_ragged_col(batch.aux, np.uint8, n, "aux")
  if np.any((batch.cigar.values & 15) > 8) or np.any((batch.cigar.values >> 4) == 0):
    raise ValueError("invalid or unsupported CIGAR operation")
  if len(batch.cigar.values):
    words = batch.cigar.values
    consumes = np.isin(words & 15, (0, 1, 4, 7, 8))
    ends = np.cumsum(np.concatenate(([0], np.where(consumes, words >> 4, 0))), dtype=np.int64)
    used = np.diff(ends[batch.cigar.offsets])
    if np.any((batch.lengths != 0) & (np.diff(batch.cigar.offsets) != 0) & (used != batch.lengths)):
      raise ValueError("CIGAR query length disagrees with sequence length")
  return batch


def _empty_batch(references: tuple, *, include_qname: bool = False, include_aux: bool = False) -> AlignmentBatch:
  z_off = np.zeros(1, dtype=np.int64)
  return _validated(
    AlignmentBatch(
      chrom_id=np.empty(0, dtype=np.int32),
      pos=np.empty(0, dtype=np.int64),
      mapq=np.empty(0, dtype=np.uint8),
      flag=np.empty(0, dtype=np.uint16),
      tlen=np.empty(0, dtype=np.int64),
      rnext=np.empty(0, dtype=np.int32),
      pnext=np.empty(0, dtype=np.int64),
      cigar=RaggedArray(np.empty(0, dtype=np.uint32), z_off.copy()),
      seq=RaggedArray(np.empty(0, dtype=np.uint8), z_off.copy()),
      lengths=np.empty(0, dtype=np.int64),
      qual=RaggedArray(np.empty(0, dtype=np.uint8), z_off.copy()),
      references=tuple(references),
      has_seq=np.empty(0, dtype=np.bool_),
      has_qual=np.empty(0, dtype=np.bool_),
      qname=RaggedArray(np.empty(0, dtype=np.uint8), z_off.copy()) if include_qname else None,
      aux=RaggedArray(np.empty(0, dtype=np.uint8), z_off.copy()) if include_aux else None,
    )
  )


def _pack_flat_ascii_sequences(seq_ascii: bytearray) -> np.ndarray:
  """Vectorized 256-byte LUT packing of even-padded ASCII bases into BAM 4-bit nibbles."""
  if not seq_ascii:
    return np.empty(0, dtype=np.uint8)
  raw = np.frombuffer(seq_ascii, dtype=np.uint8)
  codes = _BASE_LUT[raw]
  if np.any(codes == 255):
    raise ValueError("invalid IUPAC base character in alignment sequence")
  return ((codes[0::2] << np.uint8(4)) | codes[1::2]).astype(np.uint8, copy=False)


def _encode_pysam_tags_into(tags: list[tuple[str, Any, str]], out: bytearray) -> None:
  """Encode ``segment.get_tags(with_value_type=True)`` into exact BAM v1 binary aux layout."""
  extend = out.extend
  append = out.append
  for tag, val, vt in tags:
    extend(tag.encode("ascii"))
    append(ord(vt))
    if vt == "A":
      append(ord(val) if isinstance(val, str) else int(val) & 0xFF)
    elif vt == "c":
      iv = int(val)
      if -128 <= iv <= 127:
        extend(_PACK_b(iv))
      else:
        append(iv & 0xFF)
    elif vt == "C":
      append(int(val) & 0xFF)
    elif vt == "s":
      extend(_PACK_h(int(val)))
    elif vt == "S":
      extend(_PACK_H(int(val) & 0xFFFF))
    elif vt == "i":
      extend(_PACK_i(int(val)))
    elif vt == "I":
      # pysam surfaces BAM 'I' (uint32) values > 2^31-1 as signed negative ints; mask to uint32.
      extend(_PACK_I(int(val) & 0xFFFFFFFF))
    elif vt == "f":
      extend(_PACK_f(float(val)))
    elif vt == "d":
      extend(_PACK_d(float(val)))
    elif vt == "Z" or vt == "H":
      extend(val.encode("utf-8") if isinstance(val, str) else bytes(val))
      append(0)
    elif vt == "B":
      tc = getattr(val, "typecode", None)
      if tc is None:
        arr = np.asarray(val)
        kind_size = (arr.dtype.kind, arr.dtype.itemsize)
        sub_map = {
          ("i", 1): ord("c"),
          ("u", 1): ord("C"),
          ("i", 2): ord("s"),
          ("u", 2): ord("S"),
          ("i", 4): ord("i"),
          ("u", 4): ord("I"),
          ("f", 4): ord("f"),
        }
        sub = sub_map.get(kind_size)
        if sub is None:
          raise ValueError(f"unsupported BAM B-array dtype {arr.dtype!r} for tag {tag!r}")
        append(sub)
        extend(_PACK_I(int(arr.size)))
        if arr.size:
          extend(np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<")).tobytes())
      else:
        if tc == "l" and val.itemsize == 4:
          tc = "i"
        elif tc == "L" and val.itemsize == 4:
          tc = "I"
        entry = _ARRAY_TYPECODE_TO_BAM.get(tc)
        if entry is None:
          raise ValueError(f"unsupported BAM B-array typecode {tc!r} for tag {tag!r}")
        sub_ord, packer = entry
        append(sub_ord)
        extend(_PACK_I(len(val)))
        if len(val):
          if _IS_LITTLE_ENDIAN:
            extend(val.tobytes())
          elif packer is None:
            extend(val)
          else:
            for item in val:
              extend(packer(item))
    else:
      raise ValueError(f"unsupported BAM auxiliary tag type {vt!r} for tag {tag!r}")


class _FlatAlignmentBuilder:
  """Flat-buffer accumulator producing validated, NumPy-owned :class:`AlignmentBatch` instances."""

  __slots__ = (
    "include_qname",
    "include_aux",
    "fixed_row_bytes",
    "n_rows",
    "approx_bytes",
    "chrom_id",
    "pos",
    "mapq",
    "flag",
    "tlen",
    "rnext",
    "pnext",
    "lengths",
    "has_seq",
    "has_qual",
    "cigar_vals",
    "cigar_offs",
    "cigar_off",
    "seq_ascii",
    "seq_offs",
    "seq_off",
    "qual_vals",
    "qual_offs",
    "qual_off",
    "qname_vals",
    "qname_offs",
    "qname_off",
    "aux_vals",
    "aux_offs",
    "aux_off",
  )

  def __init__(self, *, include_qname: bool = False, include_aux: bool = False) -> None:
    self.include_qname = bool(include_qname)
    self.include_aux = bool(include_aux)
    # 4+8+1+2+8+4+8+8+1+1 (core scalars) + 3*8 (cigar/seq/qual offsets) + optional 8 per extra offset
    self.fixed_row_bytes = 69 + (8 if include_qname else 0) + (8 if include_aux else 0)
    self.reset()

  def reset(self) -> None:
    self.n_rows = 0
    self.approx_bytes = 0
    self.chrom_id = array.array("i")
    self.pos = array.array("q")
    self.mapq = bytearray()
    self.flag = array.array("H")
    self.tlen = array.array("q")
    self.rnext = array.array("i")
    self.pnext = array.array("q")
    self.lengths = array.array("q")
    self.has_seq = bytearray()
    self.has_qual = bytearray()
    self.cigar_vals = array.array("I")
    self.cigar_offs = array.array("q", [0])
    self.cigar_off = 0
    self.seq_ascii = bytearray()
    self.seq_offs = array.array("q", [0])
    self.seq_off = 0
    self.qual_vals = bytearray()
    self.qual_offs = array.array("q", [0])
    self.qual_off = 0
    if self.include_qname:
      self.qname_vals = bytearray()
      self.qname_offs = array.array("q", [0])
      self.qname_off = 0
    else:
      self.qname_vals = None
      self.qname_offs = None
      self.qname_off = 0
    if self.include_aux:
      self.aux_vals = bytearray()
      self.aux_offs = array.array("q", [0])
      self.aux_off = 0
    else:
      self.aux_vals = None
      self.aux_offs = None
      self.aux_off = 0

  def append_row(
    self,
    chrom: int,
    pos: int,
    mapq: int,
    flag: int,
    tlen: int,
    rnext: int,
    pnext: int,
    cigar_words: list[int],
    seq_bytes: bytes | None,
    qual_bytes: Any,
    qname_bytes: bytes | None = None,
    aux_bytes: bytes | bytearray | None = None,
  ) -> None:
    self.chrom_id.append(chrom)
    self.pos.append(pos)
    self.mapq.append(mapq)
    self.flag.append(flag)
    self.tlen.append(tlen)
    self.rnext.append(rnext)
    self.pnext.append(pnext)

    nc = len(cigar_words)
    if nc:
      self.cigar_vals.extend(cigar_words)
      self.cigar_off += nc
    self.cigar_offs.append(self.cigar_off)

    n_seq = 0 if not seq_bytes else len(seq_bytes)
    self.lengths.append(n_seq)
    if n_seq:
      self.has_seq.append(1)
      self.seq_ascii.extend(seq_bytes)  # type: ignore[arg-type]
      if n_seq & 1:
        self.seq_ascii.append(0x3D)  # '=' -> BAM nibble 0 padding
      packed_n = (n_seq + 1) >> 1
      self.seq_off += packed_n
    else:
      self.has_seq.append(0)
      packed_n = 0
    self.seq_offs.append(self.seq_off)

    n_qual = 0 if (qual_bytes is None or len(qual_bytes) == 0) else len(qual_bytes)
    if n_qual:
      self.has_qual.append(1)
      self.qual_vals.extend(qual_bytes)
      self.qual_off += n_qual
    else:
      self.has_qual.append(0)
    self.qual_offs.append(self.qual_off)

    n_qn = 0
    if self.include_qname:
      assert self.qname_vals is not None and self.qname_offs is not None
      if qname_bytes:
        self.qname_vals.extend(qname_bytes)
        n_qn = len(qname_bytes)
        self.qname_off += n_qn
      self.qname_offs.append(self.qname_off)

    n_aux = 0
    if self.include_aux:
      assert self.aux_vals is not None and self.aux_offs is not None
      if aux_bytes:
        self.aux_vals.extend(aux_bytes)
        n_aux = len(aux_bytes)
        self.aux_off += n_aux
      self.aux_offs.append(self.aux_off)

    self.n_rows += 1
    self.approx_bytes += self.fixed_row_bytes + (nc << 2) + packed_n + n_qual + n_qn + n_aux

  def finish(self, references: tuple) -> AlignmentBatch:
    if self.n_rows == 0:
      return _empty_batch(references, include_qname=self.include_qname, include_aux=self.include_aux)
    packed_seq = _pack_flat_ascii_sequences(self.seq_ascii)
    qname_col = (
      RaggedArray(
        np.frombuffer(self.qname_vals, dtype=np.uint8),
        np.frombuffer(self.qname_offs, dtype=np.int64),
      )
      if self.include_qname and self.qname_vals is not None and self.qname_offs is not None
      else None
    )
    aux_col = (
      RaggedArray(
        np.frombuffer(self.aux_vals, dtype=np.uint8),
        np.frombuffer(self.aux_offs, dtype=np.int64),
      )
      if self.include_aux and self.aux_vals is not None and self.aux_offs is not None
      else None
    )
    return _validated(
      AlignmentBatch(
        chrom_id=np.frombuffer(self.chrom_id, dtype=np.int32),
        pos=np.frombuffer(self.pos, dtype=np.int64),
        mapq=np.frombuffer(self.mapq, dtype=np.uint8),
        flag=np.frombuffer(self.flag, dtype=np.uint16),
        tlen=np.frombuffer(self.tlen, dtype=np.int64),
        rnext=np.frombuffer(self.rnext, dtype=np.int32),
        pnext=np.frombuffer(self.pnext, dtype=np.int64),
        cigar=RaggedArray(
          np.frombuffer(self.cigar_vals, dtype=np.uint32),
          np.frombuffer(self.cigar_offs, dtype=np.int64),
        ),
        seq=RaggedArray(
          packed_seq,
          np.frombuffer(self.seq_offs, dtype=np.int64),
        ),
        lengths=np.frombuffer(self.lengths, dtype=np.int64),
        qual=RaggedArray(
          np.frombuffer(self.qual_vals, dtype=np.uint8),
          np.frombuffer(self.qual_offs, dtype=np.int64),
        ),
        references=tuple(references),
        has_seq=np.frombuffer(self.has_seq, dtype=np.bool_),
        has_qual=np.frombuffer(self.has_qual, dtype=np.bool_),
        qname=qname_col,
        aux=aux_col,
      )
    )


def from_packed_columns(source, references) -> AlignmentBatch:
  """Borrow a normalized Arrow batch with uint32 CIGAR and uint8 packed sequence lists."""
  t = source if isinstance(source, Table) else from_arrow(source)
  names = ("chrom_id", "pos", "mapq", "flag", "tlen", "rnext", "pnext", "cigar", "seq", "lengths", "qual")
  cols = [t[k] for k in names]
  lengths = cols[9]
  qual = cols[10]
  t_cols = t.columns if hasattr(t, "columns") else ()
  has_seq = t["has_seq"] if "has_seq" in t_cols else (lengths > 0)
  has_qual = t["has_qual"] if "has_qual" in t_cols else (np.diff(qual.offsets) > 0)
  qname = t["qname"] if "qname" in t_cols else None
  aux = t["aux"] if "aux" in t_cols else None
  return _validated(
    AlignmentBatch(
      *cols,
      tuple(references),
      has_seq=has_seq,
      has_qual=has_qual,
      qname=qname,
      aux=aux,
    )
  )


def _batch_from_external_dict(raw: dict[str, Any], references: tuple) -> AlignmentBatch:
  """Wrap NumPy columns returned by an optional external extractor into a validated :class:`AlignmentBatch`."""
  cigar = RaggedArray(raw["cigar_values"], raw["cigar_offsets"])
  seq = RaggedArray(raw["seq_values"], raw["seq_offsets"])
  qual = RaggedArray(raw["qual_values"], raw["qual_offsets"])
  lengths = raw["lengths"]
  has_seq = raw.get("has_seq")
  if has_seq is None:
    has_seq = lengths > 0
  has_qual = raw.get("has_qual")
  if has_qual is None:
    has_qual = np.diff(qual.offsets) > 0
  qname = (
    RaggedArray(raw["qname_values"], raw["qname_offsets"])
    if raw.get("qname_values") is not None and raw.get("qname_offsets") is not None
    else None
  )
  aux = (
    RaggedArray(raw["aux_values"], raw["aux_offsets"])
    if raw.get("aux_values") is not None and raw.get("aux_offsets") is not None
    else None
  )
  return _validated(
    AlignmentBatch(
      chrom_id=raw["chrom_id"],
      pos=raw["pos"],
      mapq=raw["mapq"],
      flag=raw["flag"],
      tlen=raw["tlen"],
      rnext=raw["rnext"],
      pnext=raw["pnext"],
      cigar=cigar,
      seq=seq,
      lengths=lengths,
      qual=qual,
      references=tuple(references),
      has_seq=has_seq,
      has_qual=has_qual,
      qname=qname,
      aux=aux,
    )
  )


def from_pysam(
  records: Iterable[Any],
  references: Sequence[str] | None = None,
  *,
  include_qname: bool = False,
  include_aux: bool = False,
) -> AlignmentBatch:
  """Snapshot pysam records into a validated columnar :class:`AlignmentBatch`.

  Args:
    records: Iterable of ``pysam.AlignedSegment`` objects (for example, an open
      ``pysam.AlignmentFile`` or ``fetch(...)`` iterator).
    references: Optional explicit reference-name sequence defining the expected
      shared header order. When omitted, uses the first record's header.
    include_qname: When ``True``, populate ``batch.qname`` with exact UTF-8 QNAME bytes.
    include_aux: When ``True``, populate ``batch.aux`` with raw BAM v1 binary auxiliary
      tag bytes matching HTSlib's ``bam_get_aux`` layout.
  """
  extractor = _get_optional_pysam_extractor()
  if extractor is not None:
    raw = extractor(records, references=references, include_qname=include_qname, include_aux=include_aux)
    if raw is not None:
      return _batch_from_external_dict(raw, tuple(raw["references"]))

  it = iter(records)
  first = next(it, None)
  if first is None:
    return _empty_batch(() if references is None else references, include_qname=include_qname, include_aux=include_aux)

  refs = tuple(first.header.references if references is None else references)
  last_header: Any = None

  # Flat accumulators with local method bindings to minimize Python per-record overhead.
  chrom_id = array.array("i")
  pos = array.array("q")
  mapq = bytearray()
  flag = array.array("H")
  tlen = array.array("q")
  rnext = array.array("i")
  pnext = array.array("q")
  lengths = array.array("q")
  has_seq = bytearray()
  has_qual = bytearray()

  cigar_vals = array.array("I")
  cigar_offs = array.array("q", [0])
  cigar_off = 0

  seq_ascii = bytearray()
  seq_offs = array.array("q", [0])
  seq_off = 0

  qual_vals = bytearray()
  qual_offs = array.array("q", [0])
  qual_off = 0

  qname_vals = bytearray() if include_qname else None
  qname_offs = array.array("q", [0]) if include_qname else None
  qname_off = 0

  aux_vals = bytearray() if include_aux else None
  aux_offs = array.array("q", [0]) if include_aux else None

  chrom_append = chrom_id.append
  pos_append = pos.append
  mapq_append = mapq.append
  flag_append = flag.append
  tlen_append = tlen.append
  rnext_append = rnext.append
  pnext_append = pnext.append
  len_append = lengths.append
  hseq_append = has_seq.append
  hqual_append = has_qual.append
  cigar_extend = cigar_vals.extend
  cigar_off_append = cigar_offs.append
  seq_extend = seq_ascii.extend
  seq_append = seq_ascii.append
  seq_off_append = seq_offs.append
  qual_extend = qual_vals.extend
  qual_off_append = qual_offs.append
  qn_extend = qname_vals.extend if qname_vals is not None else None
  qn_off_append = qname_offs.append if qname_offs is not None else None
  aux_off_append = aux_offs.append if aux_offs is not None else None

  r: Any = first
  while True:
    header = r.header
    if header is not last_header:
      if tuple(header.references) != refs:
        raise ValueError("alignment records must share a reference dictionary")
      last_header = header

    chrom_append(r.reference_id)
    pos_append(r.reference_start)
    mapq_append(r.mapping_quality)
    flag_append(r.flag)
    tlen_append(r.template_length)
    rnext_append(r.next_reference_id)
    pnext_append(r.next_reference_start)

    ct = r.cigartuples
    if ct:
      cigar_extend([(length << 4) | op for op, length in ct])
      cigar_off += len(ct)
    cigar_off_append(cigar_off)

    s = r.query_sequence
    if s:
      sb = s.encode("ascii")
      n = len(sb)
      len_append(n)
      hseq_append(1)
      seq_extend(sb)
      if n & 1:
        seq_append(0x3D)  # '=' -> nibble 0 padding
      seq_off += (n + 1) >> 1
    else:
      len_append(0)
      hseq_append(0)
    seq_off_append(seq_off)

    q = r.query_qualities
    if q is not None and len(q):
      hqual_append(1)
      qual_extend(q)
      qual_off += len(q)
    else:
      hqual_append(0)
    qual_off_append(qual_off)

    if include_qname:
      assert qn_extend is not None and qn_off_append is not None
      qn = r.query_name
      if qn:
        qb = qn.encode("utf-8")
        qn_extend(qb)
        qname_off += len(qb)
      qn_off_append(qname_off)

    if include_aux:
      assert aux_vals is not None and aux_off_append is not None
      _encode_pysam_tags_into(r.get_tags(with_value_type=True), aux_vals)
      aux_off_append(len(aux_vals))

    r = next(it, None)
    if r is None:
      break

  packed_seq = _pack_flat_ascii_sequences(seq_ascii)
  qname_col = (
    RaggedArray(
      np.frombuffer(qname_vals, dtype=np.uint8),
      np.frombuffer(qname_offs, dtype=np.int64),
    )
    if include_qname and qname_vals is not None and qname_offs is not None
    else None
  )
  aux_col = (
    RaggedArray(
      np.frombuffer(aux_vals, dtype=np.uint8),
      np.frombuffer(aux_offs, dtype=np.int64),
    )
    if include_aux and aux_vals is not None and aux_offs is not None
    else None
  )
  return _validated(
    AlignmentBatch(
      chrom_id=np.frombuffer(chrom_id, dtype=np.int32),
      pos=np.frombuffer(pos, dtype=np.int64),
      mapq=np.frombuffer(mapq, dtype=np.uint8),
      flag=np.frombuffer(flag, dtype=np.uint16),
      tlen=np.frombuffer(tlen, dtype=np.int64),
      rnext=np.frombuffer(rnext, dtype=np.int32),
      pnext=np.frombuffer(pnext, dtype=np.int64),
      cigar=RaggedArray(
        np.frombuffer(cigar_vals, dtype=np.uint32),
        np.frombuffer(cigar_offs, dtype=np.int64),
      ),
      seq=RaggedArray(
        packed_seq,
        np.frombuffer(seq_offs, dtype=np.int64),
      ),
      lengths=np.frombuffer(lengths, dtype=np.int64),
      qual=RaggedArray(
        np.frombuffer(qual_vals, dtype=np.uint8),
        np.frombuffer(qual_offs, dtype=np.int64),
      ),
      references=refs,
      has_seq=np.frombuffer(has_seq, dtype=np.bool_),
      has_qual=np.frombuffer(has_qual, dtype=np.bool_),
      qname=qname_col,
      aux=aux_col,
    )
  )


def iter_pysam(
  records: Iterable[Any],
  *,
  references: Sequence[str] | None = None,
  max_reads: int | None = 65_536,
  max_bytes: int | None = 64 * 1024 * 1024,
  oversized_record: str = "yield",
  include_qname: bool = False,
  include_aux: bool = False,
) -> Iterator[AlignmentBatch]:
  """Stream pysam records into bounded, validated :class:`AlignmentBatch` chunks.

  Bounds each emitted batch by **both** ``max_reads`` and ``max_bytes`` so long-read
  datasets (PacBio HiFi / ONT) stay within a predictable memory ceiling.

  Args:
    records: Iterable of ``pysam.AlignedSegment`` objects.
    references: Optional explicit reference-name sequence defining the shared header order.
    max_reads: Maximum number of reads per yielded batch (``None`` for no row limit).
    max_bytes: Approximate NumPy payload byte budget per yielded batch (``None`` for no byte limit).
    oversized_record: Policy when a single record alone exceeds ``max_bytes``:
      ``"yield"`` (default) flushes any accumulated batch and yields the oversized record
      alone in a 1-row batch; ``"raise"`` raises ``ValueError``.
    include_qname: When ``True``, populate ``batch.qname`` with exact UTF-8 QNAME bytes.
    include_aux: When ``True``, populate ``batch.aux`` with raw BAM v1 binary auxiliary bytes.
  """
  if max_reads is not None and (isinstance(max_reads, bool) or max_reads < 1):
    raise ValueError("max_reads must be a positive integer or None")
  if max_bytes is not None and (isinstance(max_bytes, bool) or max_bytes < 1):
    raise ValueError("max_bytes must be a positive integer or None")
  if oversized_record not in ("yield", "raise"):
    raise ValueError(f"oversized_record must be 'yield' or 'raise', got {oversized_record!r}")

  it = iter(records)
  first = next(it, None)
  if first is None:
    return

  refs = tuple(first.header.references if references is None else references)
  last_header: Any = None
  builder = _FlatAlignmentBuilder(include_qname=include_qname, include_aux=include_aux)
  fixed_row_bytes = builder.fixed_row_bytes

  r: Any = first
  while True:
    header = r.header
    if header is not last_header:
      if tuple(header.references) != refs:
        raise ValueError("alignment records must share a reference dictionary")
      last_header = header

    ct = r.cigartuples
    cigar_words = [(length << 4) | op for op, length in ct] if ct else []
    s = r.query_sequence
    seq_bytes = s.encode("ascii") if s else None
    n_seq = len(seq_bytes) if seq_bytes else 0
    q = r.query_qualities
    n_qual = len(q) if (q is not None and len(q)) else 0
    qn_bytes = (r.query_name.encode("utf-8") if r.query_name else None) if include_qname else None
    aux_tmp: bytearray | None = None
    if include_aux:
      aux_tmp = bytearray()
      _encode_pysam_tags_into(r.get_tags(with_value_type=True), aux_tmp)

    rec_bytes = (
      fixed_row_bytes
      + (len(cigar_words) << 2)
      + ((n_seq + 1) >> 1)
      + n_qual
      + (len(qn_bytes) if qn_bytes else 0)
      + (len(aux_tmp) if aux_tmp else 0)
    )

    if builder.n_rows > 0 and (
      (max_reads is not None and builder.n_rows >= max_reads)
      or (max_bytes is not None and builder.approx_bytes + rec_bytes > max_bytes)
    ):
      yield builder.finish(refs)
      builder.reset()

    if max_bytes is not None and rec_bytes > max_bytes:
      if oversized_record == "raise":
        raise ValueError(f"alignment record requires {rec_bytes} bytes, exceeding max_bytes={max_bytes}")
      builder.append_row(
        r.reference_id,
        r.reference_start,
        r.mapping_quality,
        r.flag,
        r.template_length,
        r.next_reference_id,
        r.next_reference_start,
        cigar_words,
        seq_bytes,
        q,
        qn_bytes,
        aux_tmp,
      )
      yield builder.finish(refs)
      builder.reset()
    else:
      builder.append_row(
        r.reference_id,
        r.reference_start,
        r.mapping_quality,
        r.flag,
        r.template_length,
        r.next_reference_id,
        r.next_reference_start,
        cigar_words,
        seq_bytes,
        q,
        qn_bytes,
        aux_tmp,
      )

    r = next(it, None)
    if r is None:
      break

  if builder.n_rows > 0:
    yield builder.finish(refs)


def _cigar_text(s) -> list[int]:
  if s in (None, "*", ""):
    return []
  pieces = re.findall(r"(\d+)([MIDNSHP=X])", s)
  if "".join(n + op for n, op in pieces) != s or any(not (0 < int(n) < 1 << 28) for n, _ in pieces):
    raise ValueError("invalid SAM CIGAR text")
  return [(int(n) << 4) | _CIGAR.index(op) for n, op in pieces]


def from_alignment_arrow(source, *, references=None, position_base=None) -> AlignmentBatch:
  """Read SAM text fields from an Arrow batch or stream, including oxbow dictionary columns."""
  import pyarrow as pa

  table = pa.table(source)
  names = ("rname", "pos", "mapq", "flag", "tlen", "rnext", "pnext", "cigar", "seq", "qual")
  if "rname" in table.column_names:
    position_base = 1 if position_base is None else position_base
  elif "chrom" in table.column_names:
    if position_base is None:
      raise ValueError("pass position_base to match the coordinate setting of the alignment reader")
    aliases = {
      "chrom": "rname",
      "start": "pos",
      "mapping_quality": "mapq",
      "flags": "flag",
      "mate_chrom": "rnext",
      "mate_start": "pnext",
      "template_length": "tlen",
      "sequence": "seq",
      "quality_scores": "qual",
    }
    table = table.rename_columns([aliases.get(k, k) for k in table.column_names])
    if "tlen" not in table.column_names:
      table = table.append_column("tlen", pa.nulls(len(table), type=pa.int64()))
  if position_base not in (0, 1):
    raise ValueError("position_base must be zero or one")
  projected = table.select(names)
  refs = list(references or ())
  locked = references is not None
  ids = {key: i for i, key in enumerate(refs)}
  if len(ids) != len(refs):
    raise ValueError("reference names must be unique")

  def rid(name):
    if name is None or name == "*":
      return -1
    if name not in ids:
      if locked:
        raise ValueError(f"unknown reference {name!r}")
      ids[name] = len(refs)
      refs.append(name)
    return ids[name]

  builder = _FlatAlignmentBuilder(include_qname=False, include_aux=False)
  for batch in projected.to_batches():
    for r in batch.to_pylist():
      chrom = rid(r["rname"])
      mate = chrom if r["rnext"] == "=" else rid(r["rnext"])
      pos_v, pnext_v = r["pos"], r["pnext"]
      seq_v, qual_v = r["seq"], r["qual"]
      seq_bytes = None if seq_v in (None, "*", "") else seq_v.encode("ascii")
      if qual_v in (None, "*", ""):
        qual_bytes: Any = None
      else:
        raw_q = qual_v.encode("ascii")
        qual_bytes = bytes(c - 33 for c in raw_q)
      builder.append_row(
        chrom,
        -1 if pos_v is None else pos_v - position_base,
        255 if r["mapq"] is None else r["mapq"],
        r["flag"],
        r["tlen"] or 0,
        mate,
        -1 if pnext_v is None else pnext_v - position_base,
        _cigar_text(r["cigar"]),
        seq_bytes,
        qual_bytes,
      )
  return builder.finish(tuple(refs))


def coverage(batch, chrom, start, stop, min_mapq=0):
  """Count aligned query bases in a half-open interval, omitting deletions and skipped regions."""
  if stop < start:
    raise ValueError("coverage stop precedes start")
  lo = np.zeros(len(batch.cigar.values), dtype=np.int64)
  hi = np.zeros_like(lo)
  active = batch.passing(min_mapq)

  def read(row):
    if active[row] and batch.chrom_id[row] == chrom:
      ref = batch.pos[row]
      for k in range(batch.cigar.offsets[row], batch.cigar.offsets[row + 1]):
        word = batch.cigar.values[k]
        op = int(word & 15)
        width = int(word >> 4)
        if op == 0 or op == 7 or op == 8:
          lo[k] = min(stop, max(start, ref)) - start
          hi[k] = min(stop, max(start, ref + width)) - start
          ref += width
        elif op == 2 or op == 3:
          ref += width

  parfor(read, len(batch))
  counts = np.ones(len(lo), dtype=np.int64)
  return np.cumsum(scatter_add(stop - start + 1, lo, counts) - scatter_add(stop - start + 1, hi, counts))[:-1]


def pileup_codes(batch, chrom, position, min_mapq=0):
  """Return one BAM base code per read or -1 when that read contributes no base."""
  keep = batch.passing(min_mapq)

  def read(index):
    i = index[0]
    if not keep[i] or batch.chrom_id[i] != chrom:
      return -1
    ref, query = batch.pos[i], 0
    for k in range(batch.cigar.offsets[i], batch.cigar.offsets[i + 1]):
      word = batch.cigar.values[k]
      op = int(word & 15)
      width = int(word >> 4)
      if op == 0 or op == 7 or op == 8:
        if ref <= position < ref + width and query + position - ref < batch.lengths[i]:
          return int(batch.base_code(i, query + position - ref))
        ref += width
        query += width
      elif op == 2 or op == 3:
        ref += width
      elif op == 1 or op == 4:
        query += width
    return -1

  return imap(read, (len(batch),))


# ---------------------------------------------------------------------------
# Compiled BAM v1 binary auxiliary tag extractors (#868 PR 2)
# ---------------------------------------------------------------------------

_CODE_TO_ASCII = np.frombuffer(b"=ACMGRSVTWYHKDBN", dtype=np.uint8).copy()
_CODE_TO_ASCII.setflags(write=False)


def _resolve_aux_ragged(aux_or_batch: RaggedArray | AlignmentBatch) -> RaggedArray:
  if isinstance(aux_or_batch, AlignmentBatch):
    if aux_or_batch.aux is None:
      raise ValueError("AlignmentBatch.aux is None; pass include_aux=True when reading records")
    return aux_or_batch.aux
  if isinstance(aux_or_batch, RaggedArray):
    if aux_or_batch.values.dtype != np.uint8 or aux_or_batch.values.ndim != 1:
      raise ValueError("aux RaggedArray must have 1D uint8 values")
    return aux_or_batch
  raise TypeError(f"expected RaggedArray or AlignmentBatch, got {type(aux_or_batch).__name__}")


def _encode_tag_name(tag: str) -> tuple[np.int64, np.int64]:
  if not isinstance(tag, str) or len(tag) != 2:
    raise ValueError(f"BAM auxiliary tag name must be a 2-character ASCII string, got {tag!r}")
  b0 = ord(tag[0])
  b1 = ord(tag[1])
  if b0 > 127 or b1 > 127:
    raise ValueError(f"BAM auxiliary tag name must be ASCII, got {tag!r}")
  return np.int64(b0), np.int64(b1)


def _aux_scan_integer_impl(aux_vals, aux_offs, t0, t1):
  n = len(aux_offs) - 1
  out = np.empty(n, dtype=np.int64)
  valid = np.empty(n, dtype=np.bool_)

  def row_fn(row):
    out[row] = np.int64(0)
    valid[row] = False
    p = aux_offs[row]
    end = aux_offs[row + 1]
    while p + 3 <= end:
      b0 = np.int64(aux_vals[p])
      b1 = np.int64(aux_vals[p + 1])
      vt = np.int64(aux_vals[p + 2])
      p += 3
      sz = np.int64(0)
      if vt == 65 or vt == 99 or vt == 67:
        sz = np.int64(1)
      elif vt == 115 or vt == 83:
        sz = np.int64(2)
      elif vt == 105 or vt == 73 or vt == 102:
        sz = np.int64(4)
      elif vt == 100:
        sz = np.int64(8)
      elif vt == 90 or vt == 72:
        q = p
        while q < end and np.int64(aux_vals[q]) != 0:
          q += 1
        if q >= end:
          break
        sz = (q - p) + 1
      elif vt == 66:
        if p + 5 > end:
          break
        sub = np.int64(aux_vals[p])
        cnt = (
          np.int64(aux_vals[p + 1])
          | (np.int64(aux_vals[p + 2]) << 8)
          | (np.int64(aux_vals[p + 3]) << 16)
          | (np.int64(aux_vals[p + 4]) << 24)
        )
        esz = np.int64(0)
        if sub == 99 or sub == 67:
          esz = np.int64(1)
        elif sub == 115 or sub == 83:
          esz = np.int64(2)
        elif sub == 105 or sub == 73 or sub == 102:
          esz = np.int64(4)
        else:
          break
        sz = 5 + cnt * esz
      else:
        break
      if p + sz > end:
        break
      if b0 == t0 and b1 == t1:
        if vt == 99:  # 'c' int8
          v = np.int64(aux_vals[p])
          out[row] = v - 256 if v >= 128 else v
          valid[row] = True
        elif vt == 67:  # 'C' uint8
          out[row] = np.int64(aux_vals[p])
          valid[row] = True
        elif vt == 115:  # 's' int16
          v = np.int64(aux_vals[p]) | (np.int64(aux_vals[p + 1]) << 8)
          out[row] = v - 65536 if v >= 32768 else v
          valid[row] = True
        elif vt == 83:  # 'S' uint16
          out[row] = np.int64(aux_vals[p]) | (np.int64(aux_vals[p + 1]) << 8)
          valid[row] = True
        elif vt == 105:  # 'i' int32
          v = (
            np.int64(aux_vals[p])
            | (np.int64(aux_vals[p + 1]) << 8)
            | (np.int64(aux_vals[p + 2]) << 16)
            | (np.int64(aux_vals[p + 3]) << 24)
          )
          out[row] = v - 4294967296 if v >= 2147483648 else v
          valid[row] = True
        elif vt == 73:  # 'I' uint32 (lossless in int64)
          out[row] = (
            np.int64(aux_vals[p])
            | (np.int64(aux_vals[p + 1]) << 8)
            | (np.int64(aux_vals[p + 2]) << 16)
            | (np.int64(aux_vals[p + 3]) << 24)
          )
          valid[row] = True
        break
      p += sz

  parfor(row_fn, n)
  return out, valid


def _aux_scan_float_bits_impl(aux_vals, aux_offs, t0, t1):
  n = len(aux_offs) - 1
  bits32 = np.empty(n, dtype=np.uint32)
  bits64 = np.empty(n, dtype=np.uint64)
  is_f64 = np.empty(n, dtype=np.bool_)
  valid = np.empty(n, dtype=np.bool_)

  def row_fn(row):
    bits32[row] = np.uint32(0)
    bits64[row] = np.uint64(0)
    is_f64[row] = False
    valid[row] = False
    p = aux_offs[row]
    end = aux_offs[row + 1]
    while p + 3 <= end:
      b0 = np.int64(aux_vals[p])
      b1 = np.int64(aux_vals[p + 1])
      vt = np.int64(aux_vals[p + 2])
      p += 3
      sz = np.int64(0)
      if vt == 65 or vt == 99 or vt == 67:
        sz = np.int64(1)
      elif vt == 115 or vt == 83:
        sz = np.int64(2)
      elif vt == 105 or vt == 73 or vt == 102:
        sz = np.int64(4)
      elif vt == 100:
        sz = np.int64(8)
      elif vt == 90 or vt == 72:
        q = p
        while q < end and np.int64(aux_vals[q]) != 0:
          q += 1
        if q >= end:
          break
        sz = (q - p) + 1
      elif vt == 66:
        if p + 5 > end:
          break
        sub = np.int64(aux_vals[p])
        cnt = (
          np.int64(aux_vals[p + 1])
          | (np.int64(aux_vals[p + 2]) << 8)
          | (np.int64(aux_vals[p + 3]) << 16)
          | (np.int64(aux_vals[p + 4]) << 24)
        )
        esz = np.int64(0)
        if sub == 99 or sub == 67:
          esz = np.int64(1)
        elif sub == 115 or sub == 83:
          esz = np.int64(2)
        elif sub == 105 or sub == 73 or sub == 102:
          esz = np.int64(4)
        else:
          break
        sz = 5 + cnt * esz
      else:
        break
      if p + sz > end:
        break
      if b0 == t0 and b1 == t1:
        if vt == 102:  # 'f' float32
          bits32[row] = (
            np.uint32(aux_vals[p])
            | (np.uint32(aux_vals[p + 1]) << np.uint32(8))
            | (np.uint32(aux_vals[p + 2]) << np.uint32(16))
            | (np.uint32(aux_vals[p + 3]) << np.uint32(24))
          )
          valid[row] = True
        elif vt == 100:  # 'd' float64
          lo = (
            np.uint64(aux_vals[p])
            | (np.uint64(aux_vals[p + 1]) << np.uint64(8))
            | (np.uint64(aux_vals[p + 2]) << np.uint64(16))
            | (np.uint64(aux_vals[p + 3]) << np.uint64(24))
          )
          hi = (
            np.uint64(aux_vals[p + 4])
            | (np.uint64(aux_vals[p + 5]) << np.uint64(8))
            | (np.uint64(aux_vals[p + 6]) << np.uint64(16))
            | (np.uint64(aux_vals[p + 7]) << np.uint64(24))
          )
          bits64[row] = lo | (hi << np.uint64(32))
          is_f64[row] = True
          valid[row] = True
        break
      p += sz

  parfor(row_fn, n)
  return bits32, bits64, is_f64, valid


def _aux_scan_char_impl(aux_vals, aux_offs, t0, t1):
  n = len(aux_offs) - 1
  out = np.empty(n, dtype=np.uint8)
  valid = np.empty(n, dtype=np.bool_)

  def row_fn(row):
    out[row] = np.uint8(0)
    valid[row] = False
    p = aux_offs[row]
    end = aux_offs[row + 1]
    while p + 3 <= end:
      b0 = np.int64(aux_vals[p])
      b1 = np.int64(aux_vals[p + 1])
      vt = np.int64(aux_vals[p + 2])
      p += 3
      sz = np.int64(0)
      if vt == 65 or vt == 99 or vt == 67:
        sz = np.int64(1)
      elif vt == 115 or vt == 83:
        sz = np.int64(2)
      elif vt == 105 or vt == 73 or vt == 102:
        sz = np.int64(4)
      elif vt == 100:
        sz = np.int64(8)
      elif vt == 90 or vt == 72:
        q = p
        while q < end and np.int64(aux_vals[q]) != 0:
          q += 1
        if q >= end:
          break
        sz = (q - p) + 1
      elif vt == 66:
        if p + 5 > end:
          break
        sub = np.int64(aux_vals[p])
        cnt = (
          np.int64(aux_vals[p + 1])
          | (np.int64(aux_vals[p + 2]) << 8)
          | (np.int64(aux_vals[p + 3]) << 16)
          | (np.int64(aux_vals[p + 4]) << 24)
        )
        esz = np.int64(0)
        if sub == 99 or sub == 67:
          esz = np.int64(1)
        elif sub == 115 or sub == 83:
          esz = np.int64(2)
        elif sub == 105 or sub == 73 or sub == 102:
          esz = np.int64(4)
        else:
          break
        sz = 5 + cnt * esz
      else:
        break
      if p + sz > end:
        break
      if b0 == t0 and b1 == t1:
        if vt == 65:  # 'A' single ASCII char
          out[row] = aux_vals[p]
          valid[row] = True
        break
      p += sz

  parfor(row_fn, n)
  return out, valid


def _aux_scan_varlen_bounds_impl(aux_vals, aux_offs, t0, t1, want_array):
  n = len(aux_offs) - 1
  starts = np.empty(n, dtype=np.int64)
  lens = np.empty(n, dtype=np.int64)
  subtypes = np.empty(n, dtype=np.uint8)
  valid = np.empty(n, dtype=np.bool_)

  def row_fn(row):
    starts[row] = np.int64(0)
    lens[row] = np.int64(0)
    subtypes[row] = np.uint8(0)
    valid[row] = False
    p = aux_offs[row]
    end = aux_offs[row + 1]
    while p + 3 <= end:
      b0 = np.int64(aux_vals[p])
      b1 = np.int64(aux_vals[p + 1])
      vt = np.int64(aux_vals[p + 2])
      p += 3
      sz = np.int64(0)
      sub = np.int64(0)
      if vt == 65 or vt == 99 or vt == 67:
        sz = np.int64(1)
      elif vt == 115 or vt == 83:
        sz = np.int64(2)
      elif vt == 105 or vt == 73 or vt == 102:
        sz = np.int64(4)
      elif vt == 100:
        sz = np.int64(8)
      elif vt == 90 or vt == 72:
        q = p
        while q < end and np.int64(aux_vals[q]) != 0:
          q += 1
        if q >= end:
          break
        sz = (q - p) + 1
      elif vt == 66:
        if p + 5 > end:
          break
        sub = np.int64(aux_vals[p])
        cnt = (
          np.int64(aux_vals[p + 1])
          | (np.int64(aux_vals[p + 2]) << 8)
          | (np.int64(aux_vals[p + 3]) << 16)
          | (np.int64(aux_vals[p + 4]) << 24)
        )
        esz = np.int64(0)
        if sub == 99 or sub == 67:
          esz = np.int64(1)
        elif sub == 115 or sub == 83:
          esz = np.int64(2)
        elif sub == 105 or sub == 73 or sub == 102:
          esz = np.int64(4)
        else:
          break
        sz = 5 + cnt * esz
      else:
        break
      if p + sz > end:
        break
      if b0 == t0 and b1 == t1:
        if want_array == 0 and (vt == 90 or vt == 72):
          starts[row] = p
          lens[row] = sz - 1  # exclude trailing NUL
          subtypes[row] = np.uint8(vt)
          valid[row] = True
        elif want_array != 0 and vt == 66:
          starts[row] = p + 5  # raw little-endian payload bytes
          lens[row] = sz - 5
          subtypes[row] = np.uint8(sub)
          valid[row] = True
        break
      p += sz

  parfor(row_fn, n)
  return starts, lens, subtypes, valid


def _copy_varlen_slices_impl(src_vals, starts, dst_offs):
  n = len(starts)
  total = dst_offs[n]
  out = np.empty(total, dtype=np.uint8)

  def row_fn(row):
    d0 = dst_offs[row]
    d1 = dst_offs[row + 1]
    s0 = starts[row]
    for j in range(d1 - d0):
      out[d0 + j] = src_vals[s0 + j]

  parfor(row_fn, n)
  return out


_AUX_KERNELS_CACHE: dict[str, Any] = {}


def _get_compiled_alignment_kernel(name: str, fn: Any) -> Any:
  k = _AUX_KERNELS_CACHE.get(name)
  if k is None:
    from .api import jit

    k = jit(fn)
    _AUX_KERNELS_CACHE[name] = k
  return k


def integer_tag(aux_or_batch: RaggedArray | AlignmentBatch, tag: str) -> tuple[np.ndarray, np.ndarray]:
  """Extract a BAM integer auxiliary tag (types ``c/C/s/S/i/I``) via compiled scan over ragged ``aux`` bytes.

  Returns ``(values, valid)`` with ``values`` of dtype ``int64`` (preserving full signed/unsigned
  32-bit BAM range without truncation) and ``valid`` of dtype ``bool`` distinguishing missing tags
  from valid zero values. Tag matching is strictly case-sensitive (``NM`` != ``nM``).
  """
  aux = _resolve_aux_ragged(aux_or_batch)
  t0, t1 = _encode_tag_name(tag)
  n = len(aux.offsets) - 1
  if n == 0:
    return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.bool_)
  k = _get_compiled_alignment_kernel("aux_int", _aux_scan_integer_impl)
  return k(aux.values, aux.offsets, t0, t1)


def float_tag(aux_or_batch: RaggedArray | AlignmentBatch, tag: str) -> tuple[np.ndarray, np.ndarray]:
  """Extract a BAM floating-point auxiliary tag (types ``f/d``) via compiled scan over ragged ``aux`` bytes.

  Returns ``(values, valid)`` with ``values`` of dtype ``float64`` (bit-exact IEEE-754 decode of
  BAM ``f`` float32 and ``d`` float64 payloads) and ``valid`` of dtype ``bool``.
  """
  aux = _resolve_aux_ragged(aux_or_batch)
  t0, t1 = _encode_tag_name(tag)
  n = len(aux.offsets) - 1
  if n == 0:
    return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.bool_)
  k = _get_compiled_alignment_kernel("aux_float", _aux_scan_float_bits_impl)
  bits32, bits64, is_f64, valid = k(aux.values, aux.offsets, t0, t1)
  vals = bits32.view(np.float32).astype(np.float64)
  if np.any(is_f64):
    vals = np.where(is_f64, bits64.view(np.float64), vals)
  return vals, valid


def char_tag(aux_or_batch: RaggedArray | AlignmentBatch, tag: str) -> tuple[np.ndarray, np.ndarray]:
  """Extract a BAM single-character auxiliary tag (type ``A``) via compiled scan over ragged ``aux`` bytes.

  Returns ``(codes, valid)`` where ``codes`` is ``uint8`` ASCII byte value and ``valid`` is ``bool``.
  """
  aux = _resolve_aux_ragged(aux_or_batch)
  t0, t1 = _encode_tag_name(tag)
  n = len(aux.offsets) - 1
  if n == 0:
    return np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.bool_)
  k = _get_compiled_alignment_kernel("aux_char", _aux_scan_char_impl)
  return k(aux.values, aux.offsets, t0, t1)


def string_tag(aux_or_batch: RaggedArray | AlignmentBatch, tag: str) -> tuple[RaggedArray, np.ndarray]:
  """Extract a BAM string or hex-string auxiliary tag (types ``Z/H``) via compiled scan over ragged ``aux`` bytes.

  Returns ``(strings, valid)`` where ``strings`` is a ``RaggedArray`` of ``uint8`` bytes (excluding
  the trailing NUL terminator) and ``valid`` is ``bool`` distinguishing missing tags from empty strings.
  """
  aux = _resolve_aux_ragged(aux_or_batch)
  t0, t1 = _encode_tag_name(tag)
  n = len(aux.offsets) - 1
  if n == 0:
    return RaggedArray(np.empty(0, dtype=np.uint8), np.zeros(1, dtype=np.int64)), np.empty(0, dtype=np.bool_)
  kb = _get_compiled_alignment_kernel("aux_varlen_bounds", _aux_scan_varlen_bounds_impl)
  starts, lens, _subtypes, valid = kb(aux.values, aux.offsets, t0, t1, np.int64(0))
  dst_offs = np.empty(n + 1, dtype=np.int64)
  dst_offs[0] = 0
  np.cumsum(lens, out=dst_offs[1:])
  if int(dst_offs[n]) == 0:
    return RaggedArray(np.empty(0, dtype=np.uint8), dst_offs), valid
  kc = _get_compiled_alignment_kernel("aux_varlen_copy", _copy_varlen_slices_impl)
  out_vals = kc(aux.values, starts, dst_offs)
  return RaggedArray(out_vals, dst_offs), valid


def array_tag(aux_or_batch: RaggedArray | AlignmentBatch, tag: str) -> tuple[RaggedArray, np.ndarray, np.ndarray]:
  """Extract a BAM typed numeric array auxiliary tag (type ``B``) via compiled scan over ragged ``aux`` bytes.

  Returns ``(payload, subtype, valid)`` where:
    - ``payload`` is a ``RaggedArray`` of raw little-endian ``uint8`` payload bytes for each row;
    - ``subtype`` is ``uint8[N]`` holding the exact BAM subtype ASCII code (``ord('c')``, ``ord('C')``,
      ``ord('s')``, ``ord('S')``, ``ord('i')``, ``ord('I')``, or ``ord('f')``; ``0`` when absent);
    - ``valid`` is ``bool[N]`` distinguishing missing tags from valid empty arrays.
  """
  aux = _resolve_aux_ragged(aux_or_batch)
  t0, t1 = _encode_tag_name(tag)
  n = len(aux.offsets) - 1
  if n == 0:
    return (
      RaggedArray(np.empty(0, dtype=np.uint8), np.zeros(1, dtype=np.int64)),
      np.empty(0, dtype=np.uint8),
      np.empty(0, dtype=np.bool_),
    )
  kb = _get_compiled_alignment_kernel("aux_varlen_bounds", _aux_scan_varlen_bounds_impl)
  starts, lens, subtypes, valid = kb(aux.values, aux.offsets, t0, t1, np.int64(1))
  dst_offs = np.empty(n + 1, dtype=np.int64)
  dst_offs[0] = 0
  np.cumsum(lens, out=dst_offs[1:])
  if int(dst_offs[n]) == 0:
    return RaggedArray(np.empty(0, dtype=np.uint8), dst_offs), subtypes, valid
  kc = _get_compiled_alignment_kernel("aux_varlen_copy", _copy_varlen_slices_impl)
  out_vals = kc(aux.values, starts, dst_offs)
  return RaggedArray(out_vals, dst_offs), subtypes, valid


# ---------------------------------------------------------------------------
# Composable compiled CIGAR geometry, multi-locus projection & base decoding
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CigarGeometry:
  """Precomputed gapless blocks, splice junctions, deletions, insertions, and clip bounds for a batch.

  Enables multiple downstream locus projections (``project_loci``) or analyses over the same
  fetched alignment window without re-walking CIGAR strings per variant locus.
  """

  __parakeet_record__ = True
  chrom_id: Any
  ref_start: Any
  ref_end: Any
  cigar_query_length: Any
  aligned_query_start: Any
  aligned_query_end: Any
  left_soft_clip: Any
  right_soft_clip: Any
  left_hard_clip: Any
  right_hard_clip: Any
  block_offsets: Any
  block_ref_start: Any
  block_ref_end: Any
  block_query_start: Any
  block_query_end: Any
  junction_offsets: Any
  junction_ref_start: Any
  junction_ref_end: Any
  junction_query_pos: Any
  deletion_offsets: Any
  deletion_ref_start: Any
  deletion_ref_end: Any
  deletion_query_pos: Any
  insertion_offsets: Any
  insertion_ref_pos: Any
  insertion_query_start: Any
  insertion_query_end: Any

  def __len__(self) -> int:
    return len(self.ref_start)


@dataclass(frozen=True, eq=False)
class LocusProjection:
  """Compact multi-locus projection results over a :class:`CigarGeometry` window.

  Preserves anchor status, gapless query spans, deletions, splice junctions, and
  explicit insertion boundaries without baking consumer acceptance/rescue policies.
  """

  __parakeet_record__ = True
  read_hit_offsets: Any
  locus_idx: Any
  read_idx: Any
  is_insertion_locus: Any
  query_start: Any
  query_end: Any
  has_left_anchor: Any
  has_right_anchor: Any
  spans_deletion: Any
  spans_splice: Any
  overlaps_only_splice: Any
  has_insertion: Any
  ins_query_start: Any
  ins_query_end: Any

  def __len__(self) -> int:
    return len(self.read_idx)


def _soft_clip_bounds_impl(cigar_vals, cigar_offs):
  n = len(cigar_offs) - 1
  l_soft = np.empty(n, dtype=np.int64)
  r_soft = np.empty(n, dtype=np.int64)
  l_hard = np.empty(n, dtype=np.int64)
  r_hard = np.empty(n, dtype=np.int64)

  def row_fn(row):
    l_soft[row] = np.int64(0)
    r_soft[row] = np.int64(0)
    l_hard[row] = np.int64(0)
    r_hard[row] = np.int64(0)
    s = cigar_offs[row]
    e = cigar_offs[row + 1]
    if s >= e:
      return
    k = s
    w0 = cigar_vals[k]
    op0 = np.int64(w0 & np.uint32(15))
    if op0 == 5:
      l_hard[row] = np.int64(w0 >> np.uint32(4))
      k += 1
    if k < e:
      w1 = cigar_vals[k]
      if np.int64(w1 & np.uint32(15)) == 4:
        l_soft[row] = np.int64(w1 >> np.uint32(4))
        k += 1
    j = e - 1
    if j >= k:
      we = cigar_vals[j]
      if np.int64(we & np.uint32(15)) == 5:
        r_hard[row] = np.int64(we >> np.uint32(4))
        j -= 1
    if j >= k:
      we2 = cigar_vals[j]
      if np.int64(we2 & np.uint32(15)) == 4:
        r_soft[row] = np.int64(we2 >> np.uint32(4))

  parfor(row_fn, n)
  return l_soft, r_soft, l_hard, r_hard


def _cigar_geometry_pass1_impl(chrom_id, pos, flag, cigar_vals, cigar_offs):
  n = len(pos)
  ref_start = np.empty(n, dtype=np.int64)
  ref_end = np.empty(n, dtype=np.int64)
  cigar_qlen = np.empty(n, dtype=np.int64)
  aln_q_start = np.empty(n, dtype=np.int64)
  aln_q_end = np.empty(n, dtype=np.int64)
  l_soft = np.empty(n, dtype=np.int64)
  r_soft = np.empty(n, dtype=np.int64)
  l_hard = np.empty(n, dtype=np.int64)
  r_hard = np.empty(n, dtype=np.int64)
  n_blk = np.empty(n, dtype=np.int64)
  n_jnc = np.empty(n, dtype=np.int64)
  n_del = np.empty(n, dtype=np.int64)
  n_ins = np.empty(n, dtype=np.int64)

  def row_fn(row):
    ref_start[row] = np.int64(-1)
    ref_end[row] = np.int64(-1)
    cigar_qlen[row] = np.int64(0)
    aln_q_start[row] = np.int64(0)
    aln_q_end[row] = np.int64(0)
    l_soft[row] = np.int64(0)
    r_soft[row] = np.int64(0)
    l_hard[row] = np.int64(0)
    r_hard[row] = np.int64(0)
    n_blk[row] = np.int64(0)
    n_jnc[row] = np.int64(0)
    n_del[row] = np.int64(0)
    n_ins[row] = np.int64(0)
    s = cigar_offs[row]
    e = cigar_offs[row + 1]
    if s >= e:
      return
    # Leading / trailing clip lengths (non-overlapping indices)
    k = s
    w0 = cigar_vals[k]
    if np.int64(w0 & np.uint32(15)) == 5:
      l_hard[row] = np.int64(w0 >> np.uint32(4))
      k += 1
    if k < e:
      w1 = cigar_vals[k]
      if np.int64(w1 & np.uint32(15)) == 4:
        l_soft[row] = np.int64(w1 >> np.uint32(4))
        k += 1
    j = e - 1
    if j >= k:
      we = cigar_vals[j]
      if np.int64(we & np.uint32(15)) == 5:
        r_hard[row] = np.int64(we >> np.uint32(4))
        j -= 1
    if j >= k:
      we2 = cigar_vals[j]
      if np.int64(we2 & np.uint32(15)) == 4:
        r_soft[row] = np.int64(we2 >> np.uint32(4))

    mapped = (np.int64(flag[row]) & 4) == 0 and np.int64(chrom_id[row]) >= 0 and pos[row] >= 0
    ref = pos[row]
    q = np.int64(0)
    first_aq = np.int64(-1)
    last_aq = np.int64(0)
    nb = np.int64(0)
    nj = np.int64(0)
    nd = np.int64(0)
    ni = np.int64(0)
    for idx in range(s, e):
      word = cigar_vals[idx]
      op = np.int64(word & np.uint32(15))
      width = np.int64(word >> np.uint32(4))
      if op == 0 or op == 7 or op == 8:
        if first_aq < 0:
          first_aq = q
        q += width
        last_aq = q
        if mapped:
          ref += width
          nb += 1
      elif op == 1:
        if first_aq < 0:
          first_aq = q
        q += width
        last_aq = q
        if mapped:
          ni += 1
      elif op == 2:
        if mapped:
          ref += width
          nd += 1
      elif op == 3:
        if mapped:
          ref += width
          nj += 1
      elif op == 4:
        q += width
    cigar_qlen[row] = q
    if first_aq >= 0:
      aln_q_start[row] = first_aq
      aln_q_end[row] = last_aq
    if mapped and ref > pos[row]:
      ref_start[row] = pos[row]
      ref_end[row] = ref
    elif mapped and (nb > 0 or ni > 0):
      ref_start[row] = pos[row]
      ref_end[row] = ref
    n_blk[row] = nb
    n_jnc[row] = nj
    n_del[row] = nd
    n_ins[row] = ni

  parfor(row_fn, n)
  return (
    ref_start,
    ref_end,
    cigar_qlen,
    aln_q_start,
    aln_q_end,
    l_soft,
    r_soft,
    l_hard,
    r_hard,
    n_blk,
    n_jnc,
    n_del,
    n_ins,
  )


def _cigar_geometry_pass2_impl(
  chrom_id,
  pos,
  flag,
  cigar_vals,
  cigar_offs,
  blk_offs,
  jnc_offs,
  del_offs,
  ins_offs,
):
  n = len(pos)
  blk_rs = np.empty(blk_offs[n], dtype=np.int64)
  blk_re = np.empty(blk_offs[n], dtype=np.int64)
  blk_qs = np.empty(blk_offs[n], dtype=np.int64)
  blk_qe = np.empty(blk_offs[n], dtype=np.int64)
  jnc_rs = np.empty(jnc_offs[n], dtype=np.int64)
  jnc_re = np.empty(jnc_offs[n], dtype=np.int64)
  jnc_q = np.empty(jnc_offs[n], dtype=np.int64)
  del_rs = np.empty(del_offs[n], dtype=np.int64)
  del_re = np.empty(del_offs[n], dtype=np.int64)
  del_q = np.empty(del_offs[n], dtype=np.int64)
  ins_rp = np.empty(ins_offs[n], dtype=np.int64)
  ins_qs = np.empty(ins_offs[n], dtype=np.int64)
  ins_qe = np.empty(ins_offs[n], dtype=np.int64)

  def row_fn(row):
    if (np.int64(flag[row]) & 4) != 0 or np.int64(chrom_id[row]) < 0 or pos[row] < 0:
      return
    s = cigar_offs[row]
    e = cigar_offs[row + 1]
    ref = pos[row]
    q = np.int64(0)
    bp = blk_offs[row]
    jp = jnc_offs[row]
    dp = del_offs[row]
    ip = ins_offs[row]
    for idx in range(s, e):
      word = cigar_vals[idx]
      op = np.int64(word & np.uint32(15))
      width = np.int64(word >> np.uint32(4))
      if op == 0 or op == 7 or op == 8:
        blk_rs[bp] = ref
        blk_re[bp] = ref + width
        blk_qs[bp] = q
        blk_qe[bp] = q + width
        bp += 1
        ref += width
        q += width
      elif op == 1:
        ins_rp[ip] = ref
        ins_qs[ip] = q
        ins_qe[ip] = q + width
        ip += 1
        q += width
      elif op == 2:
        del_rs[dp] = ref
        del_re[dp] = ref + width
        del_q[dp] = q
        dp += 1
        ref += width
      elif op == 3:
        jnc_rs[jp] = ref
        jnc_re[jp] = ref + width
        jnc_q[jp] = q
        jp += 1
        ref += width
      elif op == 4:
        q += width

  parfor(row_fn, n)
  return (
    blk_rs,
    blk_re,
    blk_qs,
    blk_qe,
    jnc_rs,
    jnc_re,
    jnc_q,
    del_rs,
    del_re,
    del_q,
    ins_rp,
    ins_qs,
    ins_qe,
  )


def _project_loci_count_impl(chrom_id, ref_start, ref_end, loc_chrom, loc_start, loc_end):
  n = len(ref_start)
  nl = len(loc_start)
  counts = np.empty(n, dtype=np.int64)

  def row_fn(row):
    counts[row] = np.int64(0)
    rs = ref_start[row]
    re = ref_end[row]
    if rs < 0 or re < rs:
      return
    rc = np.int64(chrom_id[row])
    c = np.int64(0)
    for li in range(nl):
      if np.int64(loc_chrom[li]) != rc:
        continue
      ls = loc_start[li]
      le = loc_end[li]
      if ls == le:
        if rs <= ls and ls <= re:
          c += 1
      else:
        if rs < le and re > ls:
          c += 1
    counts[row] = c

  parfor(row_fn, n)
  return counts


def _project_loci_fill_impl(
  chrom_id,
  ref_start,
  ref_end,
  aln_q_start,
  aln_q_end,
  blk_offs,
  blk_rs,
  blk_re,
  blk_qs,
  blk_qe,
  jnc_offs,
  jnc_rs,
  jnc_re,
  jnc_q,
  del_offs,
  del_rs,
  del_re,
  del_q,
  ins_offs,
  ins_rp,
  ins_qs,
  ins_qe,
  loc_chrom,
  loc_start,
  loc_end,
  hit_offs,
):
  n = len(ref_start)
  nl = len(loc_start)
  total = hit_offs[n]
  out_locus = np.empty(total, dtype=np.int64)
  out_read = np.empty(total, dtype=np.int64)
  out_is_ins = np.empty(total, dtype=np.bool_)
  out_qs = np.empty(total, dtype=np.int64)
  out_qe = np.empty(total, dtype=np.int64)
  out_hla = np.empty(total, dtype=np.bool_)
  out_hra = np.empty(total, dtype=np.bool_)
  out_sdel = np.empty(total, dtype=np.bool_)
  out_sjnc = np.empty(total, dtype=np.bool_)
  out_only_jnc = np.empty(total, dtype=np.bool_)
  out_hins = np.empty(total, dtype=np.bool_)
  out_iqs = np.empty(total, dtype=np.int64)
  out_iqe = np.empty(total, dtype=np.int64)

  def row_fn(row):
    h0 = hit_offs[row]
    h1 = hit_offs[row + 1]
    if h0 >= h1:
      return
    rs = ref_start[row]
    re = ref_end[row]
    rc = np.int64(chrom_id[row])
    b0 = blk_offs[row]
    b1 = blk_offs[row + 1]
    j0 = jnc_offs[row]
    j1 = jnc_offs[row + 1]
    d0 = del_offs[row]
    d1 = del_offs[row + 1]
    i0 = ins_offs[row]
    i1 = ins_offs[row + 1]
    hp = h0
    for li in range(nl):
      if np.int64(loc_chrom[li]) != rc:
        continue
      ls = loc_start[li]
      le = loc_end[li]
      if ls == le:
        if not (rs <= ls and ls <= re):
          continue
        # Zero-width insertion locus at reference boundary p = ls
        out_locus[hp] = li
        out_read[hp] = row
        out_is_ins[hp] = True
        hla = False
        hra = False
        q_pos = np.int64(-1)
        blk_hit = False
        for bi in range(b0, b1):
          brs = blk_rs[bi]
          bre = blk_re[bi]
          if brs < ls:
            hla = True
          if bre > ls:
            hra = True
          if brs <= ls and ls <= bre:
            q_pos = blk_qs[bi] + (ls - brs)
            blk_hit = True
        sdel = False
        for di in range(d0, d1):
          if del_rs[di] < ls and ls < del_re[di]:
            sdel = True
            if q_pos < 0:
              q_pos = del_q[di]
        sjnc = False
        strictly_in_jnc = False
        for ji in range(j0, j1):
          if jnc_rs[ji] <= ls and ls <= jnc_re[ji]:
            sjnc = True
            if jnc_rs[ji] < ls and ls < jnc_re[ji]:
              strictly_in_jnc = True
              if q_pos < 0:
                q_pos = jnc_q[ji]
        hins = False
        iqs = np.int64(-1)
        iqe = np.int64(-1)
        for ii in range(i0, i1):
          if ins_rp[ii] == ls:
            hins = True
            iqs = ins_qs[ii]
            iqe = ins_qe[ii]
            break
        out_hla[hp] = hla
        out_hra[hp] = hra
        out_sdel[hp] = sdel
        out_sjnc[hp] = sjnc
        out_only_jnc[hp] = strictly_in_jnc and (not blk_hit) and (not sdel) and (not hins)
        out_hins[hp] = hins
        out_iqs[hp] = iqs
        out_iqe[hp] = iqe
        if hins:
          out_qs[hp] = iqs
          out_qe[hp] = iqe
        else:
          out_qs[hp] = q_pos
          out_qe[hp] = q_pos
        hp += 1
      else:
        if not (rs < le and re > ls):
          continue
        # Nonempty half-open reference interval [ls, le)
        out_locus[hp] = li
        out_read[hp] = row
        out_is_ins[hp] = False
        hla = rs <= ls
        hra = re >= le
        qs = aln_q_start[row]
        qe = aln_q_end[row]
        found_s = False
        found_e = False
        any_blk_ov = False
        for bi in range(b0, b1):
          brs = blk_rs[bi]
          bre = blk_re[bi]
          if brs < le and bre > ls:
            any_blk_ov = True
          if brs <= ls and ls < bre:
            qs = blk_qs[bi] + (ls - brs)
            found_s = True
          if brs < le and le <= bre:
            qe = blk_qs[bi] + (le - brs)
            found_e = True
        sdel = False
        for di in range(d0, d1):
          drs = del_rs[di]
          dre = del_re[di]
          if drs < le and dre > ls:
            sdel = True
          if (not found_s) and drs <= ls and ls < dre:
            qs = del_q[di]
            found_s = True
          if (not found_e) and drs < le and le <= dre:
            qe = del_q[di]
            found_e = True
        sjnc = False
        for ji in range(j0, j1):
          jrs = jnc_rs[ji]
          jre = jnc_re[ji]
          if jrs < le and jre > ls:
            sjnc = True
          if (not found_s) and jrs <= ls and ls < jre:
            qs = jnc_q[ji]
            found_s = True
          if (not found_e) and jrs < le and le <= jre:
            qe = jnc_q[ji]
            found_e = True
        hins = False
        iqs = np.int64(-1)
        iqe = np.int64(-1)
        for ii in range(i0, i1):
          rp = ins_rp[ii]
          if ls < rp and rp < le:
            hins = True
            iqs = ins_qs[ii]
            iqe = ins_qe[ii]
            break
        out_hla[hp] = hla
        out_hra[hp] = hra
        out_qs[hp] = qs
        out_qe[hp] = qe
        out_sdel[hp] = sdel
        out_sjnc[hp] = sjnc
        out_only_jnc[hp] = sjnc and (not any_blk_ov) and (not sdel)
        out_hins[hp] = hins
        out_iqs[hp] = iqs
        out_iqe[hp] = iqe
        hp += 1

  parfor(row_fn, n)
  return (
    out_locus,
    out_read,
    out_is_ins,
    out_qs,
    out_qe,
    out_hla,
    out_hra,
    out_sdel,
    out_sjnc,
    out_only_jnc,
    out_hins,
    out_iqs,
    out_iqe,
  )


def _decode_bases_lengths_impl(read_idx, q_start, q_end, lengths):
  m = len(read_idx)
  n_reads = len(lengths)
  out_lens = np.empty(m, dtype=np.int64)

  def row_fn(k):
    out_lens[k] = np.int64(0)
    ri = read_idx[k]
    if ri < 0 or ri >= n_reads:
      return
    qs = q_start[k]
    qe = q_end[k]
    rlen = lengths[ri]
    if qs < 0:
      qs = np.int64(0)
    if qe > rlen:
      qe = rlen
    if qe > qs:
      out_lens[k] = qe - qs

  parfor(row_fn, m)
  return out_lens


def _decode_bases_fill_impl(seq_vals, seq_offs, read_idx, q_start, dst_offs, as_codes, lut):
  m = len(read_idx)
  total = dst_offs[m]
  out = np.empty(total, dtype=np.uint8)

  def row_fn(k):
    d0 = dst_offs[k]
    d1 = dst_offs[k + 1]
    if d0 >= d1:
      return
    ri = read_idx[k]
    qs = q_start[k]
    if qs < 0:
      qs = np.int64(0)
    s0 = seq_offs[ri]
    for j in range(d1 - d0):
      q = qs + j
      word = seq_vals[s0 + (q >> 1)]
      code = np.int64((word >> np.uint8(4)) & np.uint8(15)) if (q & 1) == 0 else np.int64(word & np.uint8(15))
      if as_codes != 0:
        out[d0 + j] = np.uint8(code)
      else:
        out[d0 + j] = lut[code]

  parfor(row_fn, m)
  return out


def soft_clip_bounds(
  batch_or_geom: AlignmentBatch | AlignmentGeometry | CigarGeometry,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Return compiled per-read clip bounds ``(left_soft, right_soft, left_hard, right_hard)``."""
  if isinstance(batch_or_geom, CigarGeometry):
    return (
      batch_or_geom.left_soft_clip,
      batch_or_geom.right_soft_clip,
      batch_or_geom.left_hard_clip,
      batch_or_geom.right_hard_clip,
    )
  n = len(batch_or_geom)
  if n == 0:
    e = np.empty(0, dtype=np.int64)
    return e, e.copy(), e.copy(), e.copy()
  k = _get_compiled_alignment_kernel("soft_clip_bounds", _soft_clip_bounds_impl)
  return k(batch_or_geom.cigar.values, batch_or_geom.cigar.offsets)


def cigar_geometry(batch_or_geom: AlignmentBatch | AlignmentGeometry | CigarGeometry) -> CigarGeometry:
  """Compile-walk all CIGAR operations once into a reusable :class:`CigarGeometry`."""
  if isinstance(batch_or_geom, CigarGeometry):
    return batch_or_geom
  n = len(batch_or_geom)
  if n == 0:
    e64 = np.empty(0, dtype=np.int64)
    z1 = np.zeros(1, dtype=np.int64)
    return CigarGeometry(
      chrom_id=np.empty(0, dtype=np.int32),
      ref_start=e64,
      ref_end=e64.copy(),
      cigar_query_length=e64.copy(),
      aligned_query_start=e64.copy(),
      aligned_query_end=e64.copy(),
      left_soft_clip=e64.copy(),
      right_soft_clip=e64.copy(),
      left_hard_clip=e64.copy(),
      right_hard_clip=e64.copy(),
      block_offsets=z1,
      block_ref_start=e64.copy(),
      block_ref_end=e64.copy(),
      block_query_start=e64.copy(),
      block_query_end=e64.copy(),
      junction_offsets=z1.copy(),
      junction_ref_start=e64.copy(),
      junction_ref_end=e64.copy(),
      junction_query_pos=e64.copy(),
      deletion_offsets=z1.copy(),
      deletion_ref_start=e64.copy(),
      deletion_ref_end=e64.copy(),
      deletion_query_pos=e64.copy(),
      insertion_offsets=z1.copy(),
      insertion_ref_pos=e64.copy(),
      insertion_query_start=e64.copy(),
      insertion_query_end=e64.copy(),
    )
  k1 = _get_compiled_alignment_kernel("cigar_geom_p1", _cigar_geometry_pass1_impl)
  (
    ref_start,
    ref_end,
    cigar_qlen,
    aln_q_start,
    aln_q_end,
    l_soft,
    r_soft,
    l_hard,
    r_hard,
    n_blk,
    n_jnc,
    n_del,
    n_ins,
  ) = k1(
    batch_or_geom.chrom_id,
    batch_or_geom.pos,
    batch_or_geom.flag,
    batch_or_geom.cigar.values,
    batch_or_geom.cigar.offsets,
  )
  blk_offs = np.empty(n + 1, dtype=np.int64)
  jnc_offs = np.empty(n + 1, dtype=np.int64)
  del_offs = np.empty(n + 1, dtype=np.int64)
  ins_offs = np.empty(n + 1, dtype=np.int64)
  blk_offs[0] = jnc_offs[0] = del_offs[0] = ins_offs[0] = 0
  np.cumsum(n_blk, out=blk_offs[1:])
  np.cumsum(n_jnc, out=jnc_offs[1:])
  np.cumsum(n_del, out=del_offs[1:])
  np.cumsum(n_ins, out=ins_offs[1:])

  k2 = _get_compiled_alignment_kernel("cigar_geom_p2", _cigar_geometry_pass2_impl)
  (
    blk_rs,
    blk_re,
    blk_qs,
    blk_qe,
    jnc_rs,
    jnc_re,
    jnc_q,
    del_rs,
    del_re,
    del_q,
    ins_rp,
    ins_qs,
    ins_qe,
  ) = k2(
    batch_or_geom.chrom_id,
    batch_or_geom.pos,
    batch_or_geom.flag,
    batch_or_geom.cigar.values,
    batch_or_geom.cigar.offsets,
    blk_offs,
    jnc_offs,
    del_offs,
    ins_offs,
  )
  return CigarGeometry(
    chrom_id=batch_or_geom.chrom_id,
    ref_start=ref_start,
    ref_end=ref_end,
    cigar_query_length=cigar_qlen,
    aligned_query_start=aln_q_start,
    aligned_query_end=aln_q_end,
    left_soft_clip=l_soft,
    right_soft_clip=r_soft,
    left_hard_clip=l_hard,
    right_hard_clip=r_hard,
    block_offsets=blk_offs,
    block_ref_start=blk_rs,
    block_ref_end=blk_re,
    block_query_start=blk_qs,
    block_query_end=blk_qe,
    junction_offsets=jnc_offs,
    junction_ref_start=jnc_rs,
    junction_ref_end=jnc_re,
    junction_query_pos=jnc_q,
    deletion_offsets=del_offs,
    deletion_ref_start=del_rs,
    deletion_ref_end=del_re,
    deletion_query_pos=del_q,
    insertion_offsets=ins_offs,
    insertion_ref_pos=ins_rp,
    insertion_query_start=ins_qs,
    insertion_query_end=ins_qe,
  )


def splice_junctions(
  batch_or_geom: AlignmentBatch | AlignmentGeometry | CigarGeometry,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Return per-read splice junctions ``(offsets, ref_start, ref_end, query_pos)`` from CIGAR ``N`` ops."""
  geom = cigar_geometry(batch_or_geom)
  return (
    geom.junction_offsets,
    geom.junction_ref_start,
    geom.junction_ref_end,
    geom.junction_query_pos,
  )


def project_loci(
  geom_or_batch: CigarGeometry | AlignmentBatch | AlignmentGeometry,
  locus_chrom: Any,
  locus_start: Any,
  locus_end: Any,
) -> LocusProjection:
  """Project multiple reference loci onto precomputed :class:`CigarGeometry` in one compiled pass.

  Handles both nonempty half-open intervals (``locus_start < locus_end``) and zero-width
  insertion loci (``locus_start == locus_end``) with distinct anchor and insertion-boundary
  semantics.
  """
  geom = cigar_geometry(geom_or_batch)
  lc = np.ascontiguousarray(locus_chrom, dtype=np.int32)
  ls = np.ascontiguousarray(locus_start, dtype=np.int64)
  le = np.ascontiguousarray(locus_end, dtype=np.int64)
  if lc.ndim != 1 or ls.ndim != 1 or le.ndim != 1 or not (len(lc) == len(ls) == len(le)):
    raise ValueError("locus_chrom, locus_start, and locus_end must be 1D arrays of equal length")
  if np.any(le < ls):
    raise ValueError("locus_end cannot precede locus_start")
  n = len(geom)
  if n == 0 or len(ls) == 0:
    e64 = np.empty(0, dtype=np.int64)
    eb = np.empty(0, dtype=np.bool_)
    return LocusProjection(
      read_hit_offsets=np.zeros(n + 1, dtype=np.int64),
      locus_idx=e64,
      read_idx=e64.copy(),
      is_insertion_locus=eb,
      query_start=e64.copy(),
      query_end=e64.copy(),
      has_left_anchor=eb.copy(),
      has_right_anchor=eb.copy(),
      spans_deletion=eb.copy(),
      spans_splice=eb.copy(),
      overlaps_only_splice=eb.copy(),
      has_insertion=eb.copy(),
      ins_query_start=e64.copy(),
      ins_query_end=e64.copy(),
    )
  kc = _get_compiled_alignment_kernel("project_loci_count", _project_loci_count_impl)
  counts = kc(geom.chrom_id, geom.ref_start, geom.ref_end, lc, ls, le)
  hit_offs = np.empty(n + 1, dtype=np.int64)
  hit_offs[0] = 0
  np.cumsum(counts, out=hit_offs[1:])
  if int(hit_offs[n]) == 0:
    e64 = np.empty(0, dtype=np.int64)
    eb = np.empty(0, dtype=np.bool_)
    return LocusProjection(
      read_hit_offsets=hit_offs,
      locus_idx=e64,
      read_idx=e64.copy(),
      is_insertion_locus=eb,
      query_start=e64.copy(),
      query_end=e64.copy(),
      has_left_anchor=eb.copy(),
      has_right_anchor=eb.copy(),
      spans_deletion=eb.copy(),
      spans_splice=eb.copy(),
      overlaps_only_splice=eb.copy(),
      has_insertion=eb.copy(),
      ins_query_start=e64.copy(),
      ins_query_end=e64.copy(),
    )
  kf = _get_compiled_alignment_kernel("project_loci_fill", _project_loci_fill_impl)
  (
    out_locus,
    out_read,
    out_is_ins,
    out_qs,
    out_qe,
    out_hla,
    out_hra,
    out_sdel,
    out_sjnc,
    out_only_jnc,
    out_hins,
    out_iqs,
    out_iqe,
  ) = kf(
    geom.chrom_id,
    geom.ref_start,
    geom.ref_end,
    geom.aligned_query_start,
    geom.aligned_query_end,
    geom.block_offsets,
    geom.block_ref_start,
    geom.block_ref_end,
    geom.block_query_start,
    geom.block_query_end,
    geom.junction_offsets,
    geom.junction_ref_start,
    geom.junction_ref_end,
    geom.junction_query_pos,
    geom.deletion_offsets,
    geom.deletion_ref_start,
    geom.deletion_ref_end,
    geom.deletion_query_pos,
    geom.insertion_offsets,
    geom.insertion_ref_pos,
    geom.insertion_query_start,
    geom.insertion_query_end,
    lc,
    ls,
    le,
    hit_offs,
  )
  return LocusProjection(
    read_hit_offsets=hit_offs,
    locus_idx=out_locus,
    read_idx=out_read,
    is_insertion_locus=out_is_ins,
    query_start=out_qs,
    query_end=out_qe,
    has_left_anchor=out_hla,
    has_right_anchor=out_hra,
    spans_deletion=out_sdel,
    spans_splice=out_sjnc,
    overlaps_only_splice=out_only_jnc,
    has_insertion=out_hins,
    ins_query_start=out_iqs,
    ins_query_end=out_iqe,
  )


def decode_bases(
  batch_or_geom: AlignmentBatch | AlignmentGeometry,
  read_idx: Any,
  query_start: Any,
  query_end: Any,
  *,
  as_codes: bool = False,
) -> RaggedArray:
  """Unpack 4-bit BAM nibbles for ``(read_idx[k], query_start[k]:query_end[k])`` slices via compiled kernels.

  Returns a ``RaggedArray`` of ``uint8`` ASCII IUPAC bases (``=ACMGRSVTWYHKDBN``) by default,
  or raw 4-bit BAM codes ``0..15`` when ``as_codes=True``.
  """
  ridx = np.ascontiguousarray(read_idx, dtype=np.int64)
  qs = np.ascontiguousarray(query_start, dtype=np.int64)
  qe = np.ascontiguousarray(query_end, dtype=np.int64)
  if ridx.ndim != 1 or qs.ndim != 1 or qe.ndim != 1 or not (len(ridx) == len(qs) == len(qe)):
    raise ValueError("read_idx, query_start, and query_end must be 1D arrays of equal length")
  m = len(ridx)
  if m == 0:
    return RaggedArray(np.empty(0, dtype=np.uint8), np.zeros(1, dtype=np.int64))
  kl = _get_compiled_alignment_kernel("decode_bases_lens", _decode_bases_lengths_impl)
  lens = kl(ridx, qs, qe, batch_or_geom.lengths)
  dst_offs = np.empty(m + 1, dtype=np.int64)
  dst_offs[0] = 0
  np.cumsum(lens, out=dst_offs[1:])
  if int(dst_offs[m]) == 0:
    return RaggedArray(np.empty(0, dtype=np.uint8), dst_offs)
  kf = _get_compiled_alignment_kernel("decode_bases_fill", _decode_bases_fill_impl)
  vals = kf(
    batch_or_geom.seq.values,
    batch_or_geom.seq.offsets,
    ridx,
    qs,
    dst_offs,
    np.int64(1 if as_codes else 0),
    _CODE_TO_ASCII,
  )
  return RaggedArray(vals, dst_offs)
