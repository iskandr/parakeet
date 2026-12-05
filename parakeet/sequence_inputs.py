"""Optional adapters for ragged scientific data and irregular event streams."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from .encoded import EncodedArray, SymbolArray, from_biotite_sequence
from .errors import UnsupportedError
from .ragged import RaggedArray


def partition(offsets, size):
  """Validate row pointers without converting an already compatible array."""
  offsets = np.asarray(offsets)
  if offsets.ndim != 1 or offsets.dtype.kind not in "iu" or not len(offsets):
    raise ValueError("row pointers must be a nonempty integer vector")
  if offsets[0] != 0 or offsets[-1] != size or np.any(offsets[1:] < offsets[:-1]):
    raise ValueError("row pointers must partition the values from zero to their length")
  return offsets


def from_awkward(array):
  """Borrow numeric CPU buffers from one or two ragged levels and named records.

  A sliced list borrows its payload and rebases a nonzero first offset. Unions
  and nullable values require an explicit choice of representation.
  """
  from awkward import contents

  def convert(layout, depth):
    if layout.backend.name != "cpu":
      raise UnsupportedError("from_awkward expects CPU buffers; convert the Awkward backend explicitly")
    if isinstance(layout, contents.NumpyArray):
      data = layout.data
      if data.dtype.kind not in "biufc":
        raise UnsupportedError("Awkward leaves require numeric or boolean buffers")
      return data
    if isinstance(layout, contents.RecordArray) and not layout.is_tuple and layout.fields:
      return {name: convert(layout.content(name)[: len(layout)], depth) for name in layout.fields}
    if isinstance(layout, contents.ListOffsetArray) and depth < 2:
      offsets = layout.offsets.data
      start, end = int(offsets[0]), int(offsets[-1])
      if start < 0 or end > len(layout.content) or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError("invalid Awkward list offsets")
      return RaggedArray(convert(layout.content[start:end], depth + 1), offsets - start if start else offsets)
    raise UnsupportedError(
      f"unsupported Awkward {type(layout).__name__}; supply numeric leaves, named records and up to two ListOffsetArray levels"
    )

  return convert(array.layout, 0)


@dataclass(frozen=True)
class EventStream:
  """Columns of events partitioned into histories with nondecreasing integer timestamps."""

  __parakeet_record__ = True
  offsets: Any
  timestamps: Any
  codes: Any
  values: Any

  @classmethod
  def from_columns(cls, offsets, timestamps, codes, values):
    ts, ids, data = map(np.asarray, (timestamps, codes, values))
    if ts.ndim != 1 or ts.dtype.kind not in "iu" or ids.ndim != 1 or ids.dtype.kind not in "iu":
      raise TypeError("timestamps and event codes must be integer vectors")
    if data.ndim < 1 or data.dtype.kind not in "biuf" or len(ids) != len(ts) or len(data) != len(ts):
      raise ValueError("event columns must have matching lengths and numeric values")
    ptr = partition(offsets, len(ts))
    if len(ts) > 1:
      inversions = ts[1:] < ts[:-1]
      # Exclude transitions between rows, including duplicate empty-row boundaries.
      boundaries = ptr[1:-1]
      inversions[boundaries[(boundaries > 0) & (boundaries < len(ts))] - 1] = False
      if np.any(inversions):
        raise ValueError("timestamps must be ordered within each history")
    return cls(ptr, ts, ids, data)


@dataclass(frozen=True)
class SequenceReads:
  """ASCII sequence rows, original record identifiers and optional numeric Phred qualities."""

  __parakeet_record__ = True
  ids: RaggedArray
  sequences: RaggedArray
  qualities: Any


def _ascii_rows(rows):
  return RaggedArray.from_sequences(
    (np.frombuffer(s.encode("ascii") if isinstance(s, str) else s, dtype=np.uint8) for s in rows), dtype=np.uint8
  )


def read_sequences(source, format):
  """Read FASTA or Sanger FASTQ from a path or open text stream using Biopython."""
  from Bio import SeqIO

  if format not in ("fasta", "fastq"):
    raise ValueError("format must be fasta or fastq")
  names, seqs, qualities = [], [], []
  for record in SeqIO.parse(source, format):
    names.append(record.id)
    seqs.append(bytes(record.seq))
    if format == "fastq":
      qualities.append(record.letter_annotations["phred_quality"])
  qual = RaggedArray.from_sequences(qualities, dtype=np.uint8) if format == "fastq" else None
  return SequenceReads(_ascii_rows(names), _ascii_rows(seqs), qual)


def from_sequence_rows(rows):
  """Pack Biotite codes while preserving their shared ordered alphabet."""
  seqs = [from_biotite_sequence(s) for s in rows]
  if not seqs:
    raise ValueError("at least one Biotite sequence is required to infer the alphabet")
  if any(s.domain != seqs[0].domain for s in seqs):
    raise ValueError("sequences must share a symbol domain; convert their alphabets before packing")
  return SymbolArray(RaggedArray.from_sequences([s.codes for s in seqs]), seqs[0].domain, None, "u")


@dataclass(frozen=True)
class SequenceAlignment:
  """Biotite multiple alignment. A trace entry of -1 represents a gap."""

  __parakeet_record__ = True
  trace: Any
  sequences: tuple
  score: Any


def from_sequence_alignment(alignment):
  """Adapt a Biotite multiple sequence alignment into a compiled :class:`SequenceAlignment` record."""
  return SequenceAlignment(
    alignment.trace, tuple(from_biotite_sequence(s) for s in alignment.sequences), alignment.score
  )


@dataclass(frozen=True)
class Intervals:
  """Zero-based half-open intervals with explicit chromosome and strand columns."""

  __parakeet_record__ = True
  chrom: EncodedArray
  start: Any
  end: Any
  strand: Any

  @classmethod
  def from_columns(cls, chrom, start, end, strand=None, *, coordinates="bed"):
    start, end = map(np.asarray, (start, end))
    if start.dtype.kind not in "iu" or end.dtype.kind not in "iu" or start.ndim != 1 or end.shape != start.shape:
      raise TypeError("interval endpoints must be equally sized integer vectors")
    if coordinates not in ("bed", "gff"):
      raise ValueError("specify bed (zero-based half-open) or gff (one-based closed)")
    minimum = int(coordinates == "gff")
    if np.any(start < minimum) or np.any(end < start):
      raise ValueError("invalid interval endpoints")
    if any(not isinstance(s, str) for s in chrom):
      raise TypeError("chromosome names must be strings")
    chrom = np.asarray(chrom)
    if chrom.shape != start.shape:
      raise ValueError("one chromosome name is required per interval")
    names, codes = np.unique(chrom, return_inverse=True)
    if strand is not None:
      strand = np.asarray(strand)
      if strand.shape != start.shape or not np.all(np.isin(strand, ["+", "-", "."])):
        raise ValueError("strands must be +, - or . for every interval")
      strand = np.where(strand == "+", 1, np.where(strand == "-", -1, 0)).astype(np.int8)
    return cls(
      EncodedArray(codes, tuple(names.tolist()), value_format="U"), start - 1 if minimum else start, end, strand
    )
