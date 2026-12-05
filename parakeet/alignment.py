"""Columnar alignment inputs with zero-based positions, encoded CIGAR and BAM nibble order."""

import re
from dataclasses import dataclass
from itertools import chain
from typing import Any

import numpy as np

from .arrow import Table, from_arrow
from .lib.adverbs import imap, parfor, scatter_add
from .ragged import RaggedArray

_BASES = "=ACMGRSVTWYHKDBN"
_CIGAR = "MIDNSHP=X"


@dataclass(frozen=True, eq=False)
class AlignmentBatch:
  """Columnar read-alignment batch (coordinates, MAPQ, flags, CIGAR, 4-bit packed bases, qualities) crossing ``@par.jit`` zero-copy."""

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

  def __len__(self):
    return len(self.pos)

  def base_code(self, row, index):
    if index < 0 or index >= self.lengths[row]:
      raise IndexError("base index outside sequence")
    word = self.seq[row, index // 2]
    return (word >> (4 if index % 2 == 0 else 0)) & 15

  def passing(self, min_mapq=0, excluded_flags=4):
    return (self.mapq >= min_mapq) & ((self.flag & excluded_flags) == 0)


def _validated(batch):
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
  for col, dt in ((batch.cigar, np.uint32), (batch.seq, np.uint8), (batch.qual, np.uint8)):
    if (
      not isinstance(col, RaggedArray)
      or col.values.dtype != dt
      or col.values.ndim != 1
      or not isinstance(col.offsets, np.ndarray)
      or col.offsets.ndim != 1
      or col.offsets.dtype.kind not in "iu"
      or len(col.offsets) != n + 1
    ):
      raise ValueError("invalid alignment ragged column type or length")
    if col.offsets[0] != 0 or col.offsets[-1] != len(col.values) or np.any(col.offsets[1:] < col.offsets[:-1]):
      raise ValueError("invalid alignment row boundaries")
  if np.any(np.diff(batch.seq.offsets) != batch.lengths // 2 + batch.lengths % 2):
    raise ValueError("packed sequence rows require one high nibble per first base")
  qlen = np.diff(batch.qual.offsets)
  if np.any((qlen != 0) & (qlen != batch.lengths)):
    raise ValueError("quality row length must match its sequence")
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


def from_packed_columns(source, references):
  """Borrow a normalized Arrow batch with uint32 CIGAR and uint8 packed sequence lists."""
  t = source if isinstance(source, Table) else from_arrow(source)
  names = ("chrom_id", "pos", "mapq", "flag", "tlen", "rnext", "pnext", "cigar", "seq", "lengths", "qual")
  return _validated(AlignmentBatch(*(t[k] for k in names), tuple(references)))


def _pack(seq):
  codes = [_BASES.index(ch) for ch in seq.upper()]
  return [(c << 4) | (codes[i + 1] if i + 1 < len(codes) else 0) for i, c in enumerate(codes) if i % 2 == 0]


def _records(rows, references):
  columns = [[] for _ in range(11)]
  for chrom, pos, mapq, flag, tlen, rnext, pnext, cigar, seq, qual in rows:
    data = (chrom, pos, mapq, flag, tlen, rnext, pnext, cigar, _pack(seq), len(seq), qual)
    for column, value in zip(columns, data, strict=True):
      column.append(value)
  types = (
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.int64,
    np.int32,
    np.int64,
    np.uint32,
    np.uint8,
    np.int64,
    np.uint8,
  )
  arrays = [
    RaggedArray.from_sequences(v, dtype=dt) if i in (7, 8, 10) else np.asarray(v, dtype=dt)
    for i, (v, dt) in enumerate(zip(columns, types, strict=True))
  ]
  return _validated(AlignmentBatch(*arrays, tuple(references)))


def from_pysam(records, references=None):
  """Snapshot pysam records. The optional reference list defines the shared header order."""
  records = iter(records)
  first = next(records, None)
  if first is None:
    return _records((), () if references is None else references)
  refs = tuple(first.header.references if references is None else references)

  def rows():
    for r in chain((first,), records):
      if refs != tuple(r.header.references):
        raise ValueError("alignment records must share a reference dictionary")
      yield (
        r.reference_id,
        r.reference_start,
        r.mapping_quality,
        r.flag,
        r.template_length,
        r.next_reference_id,
        r.next_reference_start,
        [(length << 4) | op for op, length in (r.cigartuples or ())],
        r.query_sequence or "",
        r.query_qualities or (),
      )

  return _records(rows(), refs)


def _cigar_text(s):
  if s in (None, "*", ""):
    return []
  pieces = re.findall(r"(\d+)([MIDNSHP=X])", s)
  if "".join(n + op for n, op in pieces) != s or any(not (0 < int(n) < 1 << 28) for n, _ in pieces):
    raise ValueError("invalid SAM CIGAR text")
  return [(int(n) << 4) | _CIGAR.index(op) for n, op in pieces]


def from_alignment_arrow(source, *, references=None, position_base=None):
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

  def rows():
    for batch in projected.to_batches():
      for r in batch.to_pylist():
        chrom = rid(r["rname"])
        mate = chrom if r["rnext"] == "=" else rid(r["rnext"])
        pos, pnext = r["pos"], r["pnext"]
        seq, qual = r["seq"], r["qual"]
        yield (
          chrom,
          -1 if pos is None else pos - position_base,
          255 if r["mapq"] is None else r["mapq"],
          r["flag"],
          r["tlen"] or 0,
          mate,
          -1 if pnext is None else pnext - position_base,
          _cigar_text(r["cigar"]),
          "" if seq in (None, "*") else seq,
          () if qual in (None, "*") else [c - 33 for c in qual.encode("ascii")],
        )

  return _records(rows(), refs)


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
