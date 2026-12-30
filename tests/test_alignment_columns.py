"""Tests for columnar alignment ingestion, geometry views, bounded streaming, and Arrow/pysam adapters."""

from __future__ import annotations

import gzip
import io
import struct

import numpy as np
import pytest

import parakeet as par
from parakeet.alignment import (
  AlignmentBatch,
  AlignmentGeometry,
  coverage,
  from_alignment_arrow,
  from_packed_columns,
  from_pysam,
  iter_pysam,
  pileup_codes,
)
from parakeet.ragged import RaggedArray

try:
  import pysam
except ImportError:  # pragma: no cover - optional dependency
  pysam = None

try:
  import pyarrow as pa
except ImportError:  # pragma: no cover - optional dependency
  pa = None

SAM = "@HD\tVN:1.6\n@SQ\tSN:r1\tLN:20\nx\t0\tr1\t3\t30\t1M1D2M\t*\t0\t0\tATC\tABC\ny\t4\t*\t0\t0\t*\t*\t0\t0\t*\t*\n"


def _segments():
  assert pysam is not None
  head = pysam.AlignmentHeader.from_references(["r1"], [20])
  return [pysam.AlignedSegment.fromstring(line, head) for line in SAM.splitlines() if not line.startswith("@")]


# ---------------------------------------------------------------------------
# Pure-NumPy core AlignmentBatch / AlignmentGeometry tests (always run in CI)
# ---------------------------------------------------------------------------


def test_core_alignment_batch_geometry_and_jit_specialization_stability():
  """Lean batch.geometry shares underlying arrays zero-copy and prevents @par.jit
  re-specialization when optional metadata columns (qname, aux) change."""
  cigar = RaggedArray(np.array([(1 << 4) | 0, (1 << 4) | 2, (2 << 4) | 0], dtype=np.uint32), np.array([0, 3, 3]))
  seq = RaggedArray(np.array([0x18, 0x20], dtype=np.uint8), np.array([0, 2, 2]))
  qual = RaggedArray(np.array([32, 33, 34], dtype=np.uint8), np.array([0, 3, 3]))
  common = dict(
    chrom_id=np.array([0, -1], dtype=np.int32),
    pos=np.array([2, -1], dtype=np.int64),
    mapq=np.array([30, 0], dtype=np.uint8),
    flag=np.array([0, 4], dtype=np.uint16),
    tlen=np.array([0, 0], dtype=np.int64),
    rnext=np.array([-1, -1], dtype=np.int32),
    pnext=np.array([-1, -1], dtype=np.int64),
    cigar=cigar,
    seq=seq,
    lengths=np.array([3, 0], dtype=np.int64),
    qual=qual,
    references=("r1",),
    has_seq=np.array([True, False], dtype=np.bool_),
    has_qual=np.array([True, False], dtype=np.bool_),
  )
  b_plain = AlignmentBatch(**common)
  b_meta = AlignmentBatch(
    **common,
    qname=RaggedArray(np.frombuffer(b"xy", dtype=np.uint8).copy(), np.array([0, 1, 2], dtype=np.int64)),
    aux=RaggedArray(np.frombuffer(b"NMC\x01", dtype=np.uint8).copy(), np.array([0, 4, 4], dtype=np.int64)),
  )
  assert b_plain.qname_str(0) is None
  assert b_meta.qname_str(0) == "x" and b_meta.qname_str(1) == "y"
  assert b_meta.nbytes > b_plain.nbytes

  g_plain = b_plain.geometry
  g_meta = b_meta.geometry
  assert isinstance(g_plain, AlignmentGeometry)
  assert g_plain.seq.values.ctypes.data == b_plain.seq.values.ctypes.data
  assert g_plain.cigar.values.ctypes.data == b_plain.cigar.values.ctypes.data

  cov_jit = par.jit(coverage, backend="c")
  pil_jit = par.jit(pileup_codes, backend="c")
  spec_plain = cov_jit.specialize(g_plain, 0, 1, 8)
  spec_meta = cov_jit.specialize(g_meta, 0, 1, 8)
  assert spec_plain is spec_meta, "batch.geometry must share one specialization regardless of qname/aux"
  out1 = cov_jit(g_plain, 0, 1, 8)
  out2 = cov_jit(g_meta, 0, 1, 8)
  np.testing.assert_array_equal(out1, [0, 1, 0, 1, 1, 0, 0])
  np.testing.assert_array_equal(out2, out1)
  np.testing.assert_array_equal(pil_jit(g_meta, 0, 4), [8, -1])


# ---------------------------------------------------------------------------
# pysam-only tests (no PyArrow required)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(pysam is None, reason="pysam not installed")
def test_pysam_core_iupac_missing_seq_qual_and_header_reuse():
  """Verify all 16 4-bit IUPAC base codes, independent missing SEQ/QUAL masks,
  empty iterables, and mismatched header rejection."""
  head = pysam.AlignmentHeader.from_references(["chr1", "chr2"], [1000, 1000])
  other_head = pysam.AlignmentHeader.from_references(["chr1"], [1000])
  iupac_seq = "=ACMGRSVTWYHKDBN"
  lines = [
    f"r_iupac\t0\tchr1\t10\t60\t16M\t*\t0\t0\t{iupac_seq}\t{'I' * 16}",
    "r_odd_noqual\t0\tchr1\t30\t40\t3M\t*\t0\t0\tatc\t*",
    "r_noseq\t4\t*\t0\t0\t*\t*\t0\t0\t*\t*",
  ]
  segs = [pysam.AlignedSegment.fromstring(ln, head) for ln in lines]
  batch = from_pysam(segs, include_qname=True)

  assert batch.references == ("chr1", "chr2")
  assert len(batch) == 3
  np.testing.assert_array_equal(batch.lengths, [16, 3, 0])
  np.testing.assert_array_equal(batch.has_seq, [True, True, False])
  np.testing.assert_array_equal(batch.has_qual, [True, False, False])
  # All 16 IUPAC codes preserved 0..15 verbatim
  assert [batch.base_code(0, j) for j in range(16)] == list(range(16))
  # Lowercase odd-length sequence packs with trailing low nibble 0
  assert list(batch.seq[1]) == [0x18, 0x20]
  assert len(batch.qual[0]) == 16 and len(batch.qual[1]) == 0 and len(batch.qual[2]) == 0
  assert [batch.qname_str(i) for i in range(3)] == ["r_iupac", "r_odd_noqual", "r_noseq"]

  # Empty iterable returns empty validated batch with requested optional columns
  empty = from_pysam([], references=("chr1",), include_qname=True, include_aux=True)
  assert len(empty) == 0 and empty.qname is not None and empty.aux is not None and empty.references == ("chr1",)

  # Header mismatch is still caught even when first records share a header object
  bad_seg = pysam.AlignedSegment.fromstring("bad\t4\t*\t0\t0\t*\t*\t0\t0\t*\t*", other_head)
  with pytest.raises(ValueError, match="reference dictionary"):
    from_pysam([*segs, bad_seg])


@pytest.mark.skipif(pysam is None, reason="pysam not installed")
def test_pysam_raw_aux_matches_bam_binary_spec_byte_for_byte(tmp_path):
  """batch.aux reproduces the exact BAM v1 binary auxiliary payload across every tag type,
  including unsigned 32-bit integers, negative ints, floats, strings, hex, and B arrays."""
  head = pysam.AlignmentHeader.from_references(["chr1"], [1000])
  lines = [
    "r1\t0\tchr1\t10\t60\t4M\t*\t0\t0\tACGT\tIIII\tNM:i:1\tRG:Z:lib1\tXS:A:+\tAS:f:1.5\tFZ:B:S,1,2,3\tUX:i:3000000000\tHX:H:01AB\tNG:i:-5\tFB:B:f,0.5,-2.25",
    "r2\t0\tchr1\t20\t60\t4M\t*\t0\t0\tTGCA\tHHHH",
    "r3\t0\tchr1\t30\t60\t4M\t*\t0\t0\tAAAA\tFFFF\tnM:i:2\tNM:i:0\tSA:Z:chr1,100,+,4M,60,0;",
  ]
  segs = [pysam.AlignedSegment.fromstring(ln, head) for ln in lines]
  bam_path = tmp_path / "tags.bam"
  with pysam.AlignmentFile(str(bam_path), "wb", header=head) as out:
    for s in segs:
      out.write(s)

  # Parse actual decompressed BAM binary aux bytes directly from BGZF stream
  raw_bam = gzip.decompress(bam_path.read_bytes())
  off = 4
  l_text = struct.unpack_from("<I", raw_bam, off)[0]
  off += 4 + l_text
  n_ref = struct.unpack_from("<I", raw_bam, off)[0]
  off += 4
  for _ in range(n_ref):
    l_name = struct.unpack_from("<I", raw_bam, off)[0]
    off += 4 + l_name + 4
  expected_aux: list[bytes] = []
  while off < len(raw_bam):
    block_size = struct.unpack_from("<I", raw_bam, off)[0]
    off += 4
    rec = raw_bam[off : off + block_size]
    off += block_size
    _, _, bin_mq_nl, flag_nc, l_seq, _, _, _ = struct.unpack_from("<iiIIiiii", rec, 0)
    l_rn = bin_mq_nl & 0xFF
    n_cig = flag_nc & 0xFFFF
    aux_off = 32 + l_rn + 4 * n_cig + ((l_seq + 1) // 2) + l_seq
    expected_aux.append(rec[aux_off:])

  with pysam.AlignmentFile(str(bam_path), "rb") as af:
    batch = from_pysam(af, include_qname=True, include_aux=True)

  assert batch.aux is not None and len(expected_aux) == 3
  for i, want in enumerate(expected_aux):
    assert bytes(batch.aux[i]) == want, f"row {i} raw aux mismatch"
  assert len(batch.aux[1]) == 0


@pytest.mark.skipif(pysam is None, reason="pysam not installed")
def test_iter_pysam_bounded_by_reads_bytes_and_oversized_policy():
  """iter_pysam enforces both max_reads and max_bytes and handles oversized records explicitly."""
  head = pysam.AlignmentHeader.from_references(["chr1"], [100_000])
  segs = [
    pysam.AlignedSegment.fromstring(
      f"r{i}\t0\tchr1\t{100 + i * 10}\t60\t100M\t*\t0\t0\t{'ACGT' * 25}\t{'I' * 100}\tNM:i:{i}", head
    )
    for i in range(10)
  ]
  full = from_pysam(segs, include_qname=True, include_aux=True)

  # 1. Row-count bounded streaming
  by_reads = list(iter_pysam(segs, max_reads=3, max_bytes=None, include_qname=True, include_aux=True))
  assert [len(b) for b in by_reads] == [3, 3, 3, 1]
  np.testing.assert_array_equal(np.concatenate([b.pos for b in by_reads]), full.pos)
  np.testing.assert_array_equal(np.concatenate([b.seq.values for b in by_reads]), full.seq.values)
  np.testing.assert_array_equal(np.concatenate([b.aux.values for b in by_reads]), full.aux.values)

  # 2. Byte-budget bounded streaming (each 100 bp read is ~245 bytes; 550 bytes fits 2 reads/batch)
  by_bytes = list(iter_pysam(segs, max_reads=100, max_bytes=550, include_qname=True, include_aux=True))
  assert len(by_bytes) == 5
  assert all(len(b) <= 2 for b in by_bytes)
  np.testing.assert_array_equal(np.concatenate([b.pos for b in by_bytes]), full.pos)

  # 3. Single oversized record policy: "yield" emits it alone, "raise" raises ValueError
  big_seg = pysam.AlignedSegment.fromstring(
    f"big\t0\tchr1\t500\t60\t4000M\t*\t0\t0\t{'ACGT' * 1000}\t{'I' * 4000}", head
  )
  mixed = [segs[0], big_seg, segs[1]]
  yielded = list(iter_pysam(mixed, max_reads=100, max_bytes=500, oversized_record="yield", include_qname=True))
  assert [len(b) for b in yielded] == [1, 1, 1]
  assert [b.qname_str(0) for b in yielded] == ["r0", "big", "r1"]

  with pytest.raises(ValueError, match="exceeding max_bytes"):
    list(iter_pysam(mixed, max_reads=100, max_bytes=500, oversized_record="raise"))

  # Empty stream yields 0 batches
  assert list(iter_pysam([], max_reads=10, max_bytes=1024)) == []


@pytest.mark.skipif(pysam is None, reason="pysam not installed")
def test_pysam_cram_roundtrip_matches_decoded_records(tmp_path):
  """Reference-backed CRAM 3.0 file read via pysam matches decoded BAM records exactly."""
  ref_seq = ("ACGTACGTNN" * 20)[:200]
  fa_path = tmp_path / "ref.fa"
  fa_path.write_text(f">chr1\n{ref_seq}\n", encoding="ascii")
  pysam.faidx(str(fa_path))

  head = pysam.AlignmentHeader.from_references(["chr1"], [len(ref_seq)])
  segs = [
    pysam.AlignedSegment.fromstring("c1\t0\tchr1\t5\t60\t10M\t*\t0\t0\tACGTNNACGT\tIIIIIIIIII\tNM:i:0", head),
    pysam.AlignedSegment.fromstring("c2\t16\tchr1\t20\t50\t4M1I3M\t*\t0\t0\tACGTACGT\tHHHHHHHH\tRG:Z:g1", head),
  ]
  cram_path = tmp_path / "reads.cram"
  with pysam.AlignmentFile(str(cram_path), "wc", header=head, reference_filename=str(fa_path)) as out:
    for s in segs:
      out.write(s)
  pysam.index(str(cram_path))

  with pysam.AlignmentFile(str(cram_path), "rc", reference_filename=str(fa_path)) as af:
    expected_segs = list(af.fetch("chr1", 0, 200))
  with pysam.AlignmentFile(str(cram_path), "rc", reference_filename=str(fa_path)) as af:
    batch = from_pysam(af.fetch("chr1", 0, 200), include_qname=True, include_aux=True)

  assert len(batch) == len(expected_segs) == 2
  np.testing.assert_array_equal(batch.pos, [r.reference_start for r in expected_segs])
  np.testing.assert_array_equal(batch.flag, [r.flag for r in expected_segs])
  assert [batch.qname_str(i) for i in range(len(batch))] == [r.query_name for r in expected_segs]


# ---------------------------------------------------------------------------
# PyArrow-only tests (no pysam required)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(pa is None, reason="pyarrow not installed")
def test_packed_arrow_and_chrom_schema_without_pysam():
  """from_packed_columns and from_alignment_arrow work with PyArrow alone (no pysam)."""
  rb = pa.record_batch(
    {
      "chrom_id": pa.array([0, -1], type=pa.int32()),
      "pos": pa.array([2, -1], type=pa.int64()),
      "mapq": pa.array([30, 0], type=pa.uint8()),
      "flag": pa.array([0, 4], type=pa.uint16()),
      "tlen": pa.array([0, 0], type=pa.int64()),
      "rnext": pa.array([-1, -1], type=pa.int32()),
      "pnext": pa.array([-1, -1], type=pa.int64()),
      "lengths": pa.array([3, 0], type=pa.int64()),
      "cigar": pa.array([[(1 << 4) | 0, (1 << 4) | 2, (2 << 4) | 0], []], type=pa.list_(pa.uint32())),
      "seq": pa.array([[0x18, 0x20], []], type=pa.list_(pa.uint8())),
      "qual": pa.array([[32, 33, 34], []], type=pa.list_(pa.uint8())),
    }
  )
  borrowed = from_packed_columns(pa.RecordBatchReader.from_batches(rb.schema, [rb]), ("r1",))
  assert borrowed.seq.values.ctypes.data == rb["seq"].values.buffers()[1].address
  np.testing.assert_array_equal(borrowed.qual.values, [32, 33, 34])
  np.testing.assert_array_equal(borrowed.has_seq, [True, False])
  np.testing.assert_array_equal(borrowed.has_qual, [True, False])
  np.testing.assert_array_equal(par.jit(coverage)(borrowed.geometry, 0, 1, 8), [0, 1, 0, 1, 1, 0, 0])

  tbl = pa.table(
    dict(
      chrom=pa.array(["r1"]).dictionary_encode(),
      start=[2],
      mapping_quality=[30],
      flags=[0],
      mate_chrom=[None],
      mate_start=[None],
      cigar=["1M1D2M"],
      sequence=["ATC"],
      quality_scores=["ABC"],
    )
  )
  with pytest.raises(ValueError, match="position_base"):
    from_alignment_arrow(tbl.to_reader())
  batch = from_alignment_arrow(tbl.to_reader(), position_base=0)
  np.testing.assert_array_equal(batch.pos, [2])
  np.testing.assert_array_equal(batch.seq.values, [0x18, 0x20])
  np.testing.assert_array_equal(batch.has_seq, [True])
  np.testing.assert_array_equal(batch.has_qual, [True])
  with pytest.raises(ValueError, match="CIGAR query length"):
    from_alignment_arrow(tbl.set_column(6, "cigar", pa.array(["2M"])).to_reader(), position_base=0)


# ---------------------------------------------------------------------------
# Combined pysam + PyArrow (+ optional oxbow) cross-adapter parity tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(pysam is None or pa is None, reason="requires both pysam and pyarrow")
def test_pysam_and_packed_arrow_parity():
  batch = from_pysam(_segments())
  assert list(batch.seq.values) == [0x18, 0x20]
  np.testing.assert_array_equal(par.jit(coverage)(batch, 0, 1, 8), [0, 1, 0, 1, 1, 0, 0])
  np.testing.assert_array_equal(par.jit(pileup_codes)(batch, 0, 4), [8, -1])
  fields = {n: getattr(batch, n) for n in ("chrom_id", "pos", "mapq", "flag", "tlen", "rnext", "pnext", "lengths")}
  for key, dt in (("cigar", pa.uint32()), ("seq", pa.uint8()), ("qual", pa.uint8())):
    rows = getattr(batch, key)
    fields[key] = pa.array([rows[i].tolist() for i in range(len(rows))], type=pa.list_(dt))
  rb = pa.record_batch(fields)
  borrowed = from_packed_columns(pa.RecordBatchReader.from_batches(rb.schema, [rb]), batch.references)
  assert borrowed.seq.values.ctypes.data == rb["seq"].values.buffers()[1].address
  np.testing.assert_array_equal(borrowed.qual.values, [32, 33, 34])


@pytest.mark.skipif(pysam is None or pa is None, reason="requires both pysam and pyarrow")
def test_oxbow_and_dictionary_stream():
  oxbow = pytest.importorskip("oxbow")
  fields = ["rname", "pos", "mapq", "flag", "tlen", "rnext", "pnext", "cigar", "seq", "qual"]
  t = pa.ipc.open_file(oxbow.read_sam(io.BytesIO(SAM.encode()), fields=fields, compressed=False)).read_all()
  batch = from_alignment_arrow(t.to_reader())
  assert batch.references == ("r1",)
  expected = from_pysam(_segments())
  for key in ("chrom_id", "pos", "mapq", "flag", "rnext", "pnext", "lengths"):
    np.testing.assert_array_equal(getattr(batch, key), getattr(expected, key))
  for key in ("cigar", "seq", "qual"):
    np.testing.assert_array_equal(getattr(batch, key).values, getattr(expected, key).values)
