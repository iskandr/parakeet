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
