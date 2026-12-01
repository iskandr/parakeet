import io

import numpy as np
import pytest

import parakeet as par
from parakeet.alignment import coverage, from_alignment_arrow, from_packed_columns, from_pysam, pileup_codes

pysam = pytest.importorskip("pysam")
pa = pytest.importorskip("pyarrow")

SAM = "@HD\tVN:1.6\n@SQ\tSN:r1\tLN:20\nx\t0\tr1\t3\t30\t1M1D2M\t*\t0\t0\tATC\tABC\ny\t4\t*\t0\t0\t*\t*\t0\t0\t*\t*\n"


def segments():
  head = pysam.AlignmentHeader.from_references(["r1"], [20])
  return [pysam.AlignedSegment.fromstring(line, head) for line in SAM.splitlines() if not line.startswith("@")]


def test_pysam_and_packed_arrow():
  batch = from_pysam(segments())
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


def test_oxbow_and_dictionary_stream():
  oxbow = pytest.importorskip("oxbow")
  fields = ["rname", "pos", "mapq", "flag", "tlen", "rnext", "pnext", "cigar", "seq", "qual"]
  t = pa.ipc.open_file(oxbow.read_sam(io.BytesIO(SAM.encode()), fields=fields, compressed=False)).read_all()
  batch = from_alignment_arrow(t.to_reader())
  assert batch.references == ("r1",)
  expected = from_pysam(segments())
  for key in ("chrom_id", "pos", "mapq", "flag", "rnext", "pnext", "lengths"):
    np.testing.assert_array_equal(getattr(batch, key), getattr(expected, key))
  for key in ("cigar", "seq", "qual"):
    np.testing.assert_array_equal(getattr(batch, key).values, getattr(expected, key).values)


def test_chrom_schema_requires_coordinate_convention():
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
  with pytest.raises(ValueError, match="CIGAR query length"):
    from_alignment_arrow(tbl.set_column(6, "cigar", pa.array(["2M"])).to_reader(), position_base=0)
