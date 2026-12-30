"""Tests for compiled BAM auxiliary tag extractors and composable multi-locus CIGAR primitives (#868 PR 2, #298)."""

from __future__ import annotations

import struct

import numpy as np
import pytest

import parakeet as par
from parakeet.alignment import (
  AlignmentBatch,
  CigarGeometry,
  LocusProjection,
  array_tag,
  char_tag,
  cigar_geometry,
  decode_bases,
  float_tag,
  from_pysam,
  integer_tag,
  project_loci,
  soft_clip_bounds,
  splice_junctions,
  string_tag,
)
from parakeet.ragged import RaggedArray

try:
  import pysam
except ImportError:  # pragma: no cover - optional dependency
  pysam = None


def _pack_seq(seq: str) -> bytes:
  bases = "=ACMGRSVTWYHKDBN"
  codes = [bases.index(ch) for ch in seq.upper()]
  return bytes((codes[i] << 4) | (codes[i + 1] if i + 1 < len(codes) else 0) for i in range(0, len(codes), 2))


def _cigar(*ops: tuple[str, int]) -> list[int]:
  table = "MIDNSHP=X"
  return [(length << 4) | table.index(op) for op, length in ops]


def _make_batch(rows: list[dict], *, refs: tuple[str, ...] = ("chr1", "chr2")) -> AlignmentBatch:
  n = len(rows)
  cigar_v: list[int] = []
  cigar_o = [0]
  seq_b = bytearray()
  seq_o = [0]
  qual_b = bytearray()
  qual_o = [0]
  aux_b = bytearray()
  aux_o = [0]
  for r in rows:
    c = r.get("cigar", [])
    cigar_v.extend(c)
    cigar_o.append(len(cigar_v))
    s = r.get("seq", "")
    ps = _pack_seq(s)
    seq_b.extend(ps)
    seq_o.append(len(seq_b))
    q = r.get("qual", b"")
    qual_b.extend(q)
    qual_o.append(len(qual_b))
    ax = r.get("aux", b"")
    aux_b.extend(ax)
    aux_o.append(len(aux_b))
  lengths = np.array([len(r.get("seq", "")) for r in rows], dtype=np.int64)
  return AlignmentBatch(
    chrom_id=np.array([r.get("chrom_id", 0) for r in rows], dtype=np.int32),
    pos=np.array([r.get("pos", 0) for r in rows], dtype=np.int64),
    mapq=np.array([r.get("mapq", 60) for r in rows], dtype=np.uint8),
    flag=np.array([r.get("flag", 0) for r in rows], dtype=np.uint16),
    tlen=np.zeros(n, dtype=np.int64),
    rnext=np.full(n, -1, dtype=np.int32),
    pnext=np.full(n, -1, dtype=np.int64),
    cigar=RaggedArray(np.array(cigar_v, dtype=np.uint32), np.array(cigar_o, dtype=np.int64)),
    seq=RaggedArray(np.frombuffer(seq_b, dtype=np.uint8).copy(), np.array(seq_o, dtype=np.int64)),
    lengths=lengths,
    qual=RaggedArray(np.frombuffer(qual_b, dtype=np.uint8).copy(), np.array(qual_o, dtype=np.int64)),
    references=refs,
    has_seq=lengths > 0,
    has_qual=np.diff(np.array(qual_o, dtype=np.int64)) > 0,
    aux=RaggedArray(np.frombuffer(aux_b, dtype=np.uint8).copy(), np.array(aux_o, dtype=np.int64)),
  )


# ---------------------------------------------------------------------------
# 1. Compiled BAM binary auxiliary tag extractors (pure-NumPy + pysam parity)
# ---------------------------------------------------------------------------


def test_compiled_bam_aux_tag_extractors_all_types_and_validity():
  """integer_tag, float_tag, char_tag, string_tag, and array_tag decode every BAM v1
  auxiliary type with exact signedness, subtype fidelity, case sensitivity, and validity masks."""
  row0 = (
    b"NMc"
    + struct.pack("<b", -7)
    + b"nMC"
    + struct.pack("<B", 0)  # valid 0, distinct from NM!
    + b"S1s"
    + struct.pack("<h", -12345)
    + b"S2S"
    + struct.pack("<H", 60000)
    + b"I1i"
    + struct.pack("<i", -2000000000)
    + b"U1I"
    + struct.pack("<I", 3_500_000_000)  # > 2^31 - 1 unsigned 32-bit!
    + b"F1f"
    + struct.pack("<f", -2.25)
    + b"D1d"
    + struct.pack("<d", 1.23456789012345)
    + b"XSA+"
    + b"RGZlibA\x00"
    + b"EMZ\x00"  # present empty string -> valid=True, len=0!
    + b"HXH01AF\x00"
    + b"FZBS"
    + struct.pack("<IHHH", 3, 10, 20, 65535)
  )
  row1 = (
    b"NMC"
    + struct.pack("<B", 0)  # valid 0
    + b"F1d"
    + struct.pack("<d", 0.0)  # float64 in same tag name as row0's float32!
    + b"XSA-"
    + b"RGZlibB_long\x00"
    + b"FZBf"
    + struct.pack("<Iff", 2, 0.5, -1.5)  # heterogeneous B subtype in same batch!
  )
  row2 = b""  # no tags at all

  aux = RaggedArray(
    np.frombuffer(row0 + row1 + row2, dtype=np.uint8).copy(),
    np.array([0, len(row0), len(row0) + len(row1), len(row0) + len(row1)], dtype=np.int64),
  )

  # Signed / unsigned integer fidelity & case sensitivity (NM vs nM)
  nm, nm_v = integer_tag(aux, "NM")
  np.testing.assert_array_equal(nm, [-7, 0, 0])
  np.testing.assert_array_equal(nm_v, [True, True, False])

  nm_low, nm_low_v = integer_tag(aux, "nM")
  np.testing.assert_array_equal(nm_low, [0, 0, 0])
  np.testing.assert_array_equal(nm_low_v, [True, False, False])

  for tag, want in (
    ("S1", [-12345, 0, 0]),
    ("S2", [60000, 0, 0]),
    ("I1", [-2000000000, 0, 0]),
    ("U1", [3_500_000_000, 0, 0]),
  ):
    vals, valid = integer_tag(aux, tag)
    np.testing.assert_array_equal(vals, want)
    np.testing.assert_array_equal(valid, [True, False, False])

  # Float32 ('f') and Float64 ('d') bit-exact decoding
  f1, f1_v = float_tag(aux, "F1")
  np.testing.assert_allclose(f1, [-2.25, 0.0, 0.0], rtol=0.0, atol=0.0)
  np.testing.assert_array_equal(f1_v, [True, True, False])

  d1, d1_v = float_tag(aux, "D1")
  assert d1[0] == pytest.approx(1.23456789012345, rel=0.0, abs=0.0)
  np.testing.assert_array_equal(d1_v, [True, False, False])

  # Single char ('A')
  xs, xs_v = char_tag(aux, "XS")
  np.testing.assert_array_equal(xs, [ord("+"), ord("-"), 0])
  np.testing.assert_array_equal(xs_v, [True, True, False])

  # String ('Z') & Hex ('H'), distinguishing present empty string vs missing
  rg, rg_v = string_tag(aux, "RG")
  np.testing.assert_array_equal(rg_v, [True, True, False])
  assert bytes(rg[0]) == b"libA" and bytes(rg[1]) == b"libB_long" and len(rg[2]) == 0

  em, em_v = string_tag(aux, "EM")
  np.testing.assert_array_equal(em_v, [True, False, False])
  assert len(em[0]) == 0 and len(em[1]) == 0

  hx, hx_v = string_tag(aux, "HX")
  np.testing.assert_array_equal(hx_v, [True, False, False])
  assert bytes(hx[0]) == b"01AF"

  # Numeric B array preserving exact subtype per row
  fz, fz_sub, fz_v = array_tag(aux, "FZ")
  np.testing.assert_array_equal(fz_v, [True, True, False])
  np.testing.assert_array_equal(fz_sub, [ord("S"), ord("f"), 0])
  np.testing.assert_array_equal(np.frombuffer(bytes(fz[0]), dtype="<u2"), [10, 20, 65535])
  np.testing.assert_array_equal(np.frombuffer(bytes(fz[1]), dtype="<f4"), [0.5, -1.5])
  assert len(fz[2]) == 0

  # Wrong-type queries do not match (e.g. querying RG with integer_tag returns valid=False)
  _, bad_v = integer_tag(aux, "RG")
  np.testing.assert_array_equal(bad_v, [False, False, False])


@pytest.mark.skipif(pysam is None, reason="pysam not installed")
def test_compiled_aux_extractors_match_pysam_on_bam():
  head = pysam.AlignmentHeader.from_references(["chr1"], [1000])
  lines = [
    "r0\t0\tchr1\t10\t60\t4M\t*\t0\t0\tACGT\tIIII\tNM:i:2\tAS:f:1.25\tRG:Z:g1\tXS:A:+\tUX:i:3000000000\tAR:B:i,-3,0,9",
    "r1\t0\tchr1\t20\t60\t4M\t*\t0\t0\tTGCA\tIIII\tNM:i:0\tnM:i:5\tSA:Z:chr1,50,-,4M,60,0;",
  ]
  batch = from_pysam([pysam.AlignedSegment.fromstring(ln, head) for ln in lines], include_aux=True)

  nm, nm_v = integer_tag(batch, "NM")
  np.testing.assert_array_equal(nm, [2, 0])
  np.testing.assert_array_equal(nm_v, [True, True])
  nml, nml_v = integer_tag(batch, "nM")
  np.testing.assert_array_equal(nml, [0, 5])
  np.testing.assert_array_equal(nml_v, [False, True])
  ux, ux_v = integer_tag(batch, "UX")
  np.testing.assert_array_equal(ux, [3_000_000_000, 0])
  np.testing.assert_array_equal(ux_v, [True, False])
  as_v, as_ok = float_tag(batch, "AS")
  np.testing.assert_allclose(as_v, [1.25, 0.0])
  np.testing.assert_array_equal(as_ok, [True, False])
  sa, sa_ok = string_tag(batch, "SA")
  np.testing.assert_array_equal(sa_ok, [False, True])
  assert bytes(sa[1]) == b"chr1,50,-,4M,60,0;"
  ar, ar_sub, ar_ok = array_tag(batch, "AR")
  np.testing.assert_array_equal(ar_ok, [True, False])
  assert ar_sub[0] == ord("i")
  np.testing.assert_array_equal(np.frombuffer(bytes(ar[0]), dtype="<i4"), [-3, 0, 9])


# ---------------------------------------------------------------------------
# 2. Composable CIGAR geometry, multi-locus projection & base decoding
# ---------------------------------------------------------------------------


def test_cigar_geometry_clips_blocks_junctions_deletions_insertions():
  """cigar_geometry and soft_clip_bounds extract gapless blocks, splice junctions,
  deletions, explicit insertion boundaries, clip lengths, and implied query length."""
  batch = _make_batch(
    [
      # Read 0: 2H 3S 4M 2I 3M 1D 2M 100N 3M 1S 4H at pos=100 (seq len = 3+4+2+3+2+3+1 = 18)
      dict(
        chrom_id=0,
        pos=100,
        cigar=_cigar(
          ("H", 2), ("S", 3), ("M", 4), ("I", 2), ("M", 3), ("D", 1), ("M", 2), ("N", 100), ("M", 3), ("S", 1), ("H", 4)
        ),
        seq="GGG" + "ACGT" + "TT" + "CCA" + "GG" + "AAA" + "C",
      ),
      # Read 1: single soft-clip only (10S, mapped pos=50) -> must not double-count left & right clip!
      dict(chrom_id=0, pos=50, cigar=_cigar(("S", 10)), seq="A" * 10),
      # Read 2: unmapped
      dict(chrom_id=-1, pos=-1, flag=4, cigar=[], seq=""),
    ]
  )
  ls, rs, lh, rh = soft_clip_bounds(batch.geometry)
  np.testing.assert_array_equal(ls, [3, 10, 0])
  np.testing.assert_array_equal(rs, [1, 0, 0])
  np.testing.assert_array_equal(lh, [2, 0, 0])
  np.testing.assert_array_equal(rh, [4, 0, 0])

  geom = cigar_geometry(batch.geometry)
  assert isinstance(geom, CigarGeometry)
  np.testing.assert_array_equal(geom.ref_start, [100, -1, -1])
  # ref_end = 100 + 4 + 3 + 1 + 2 + 100 + 3 = 213
  np.testing.assert_array_equal(geom.ref_end, [213, -1, -1])
  np.testing.assert_array_equal(geom.cigar_query_length, [18, 10, 0])
  np.testing.assert_array_equal(geom.aligned_query_start, [3, 0, 0])
  np.testing.assert_array_equal(geom.aligned_query_end, [17, 0, 0])

  # 4 gapless blocks for read 0: [100,104)->[3,7), [104,107)->[9,12), [108,110)->[12,14), [210,213)->[14,17)
  np.testing.assert_array_equal(geom.block_offsets, [0, 4, 4, 4])
  np.testing.assert_array_equal(geom.block_ref_start, [100, 104, 108, 210])
  np.testing.assert_array_equal(geom.block_ref_end, [104, 107, 110, 213])
  np.testing.assert_array_equal(geom.block_query_start, [3, 9, 12, 14])
  np.testing.assert_array_equal(geom.block_query_end, [7, 12, 14, 17])

  # 1 splice junction: [110, 210) at q=14
  j_offs, j_rs, j_re, j_q = splice_junctions(geom)
  np.testing.assert_array_equal(j_offs, [0, 1, 1, 1])
  np.testing.assert_array_equal(j_rs, [110])
  np.testing.assert_array_equal(j_re, [210])
  np.testing.assert_array_equal(j_q, [14])

  # 1 deletion: [107, 108) at q=12
  np.testing.assert_array_equal(geom.deletion_offsets, [0, 1, 1, 1])
  np.testing.assert_array_equal(geom.deletion_ref_start, [107])
  np.testing.assert_array_equal(geom.deletion_ref_end, [108])
  np.testing.assert_array_equal(geom.deletion_query_pos, [12])

  # 1 explicit insertion at ref_pos=104, query [7, 9)
  np.testing.assert_array_equal(geom.insertion_offsets, [0, 1, 1, 1])
  np.testing.assert_array_equal(geom.insertion_ref_pos, [104])
  np.testing.assert_array_equal(geom.insertion_query_start, [7])
  np.testing.assert_array_equal(geom.insertion_query_end, [9])


def test_project_loci_multi_locus_insertion_deletion_splice_and_missing_anchors():
  """project_loci handles multiple loci in one pass with distinct semantics for nonempty
  intervals vs zero-width insertion loci, anchor status, splice-only overlap, and decode_bases."""
  batch = _make_batch(
    [
      # Read 0: 4M 2I 3M 1D 2M 100N 3M at pos=100 -> ref [100, 213)
      # seq: ACGT (100..104) | TT (ins@104) | CCA (104..107) | del@107..108 | GG (108..110) | 100N | AAA (210..213)
      dict(
        chrom_id=0,
        pos=100,
        cigar=_cigar(("M", 4), ("I", 2), ("M", 3), ("D", 1), ("M", 2), ("N", 100), ("M", 3)),
        seq="ACGTTTCCAGGAAA",
      ),
      # Read 1: starts at 102 (missing left anchor for locus [100, 103), has right anchor), 5M -> [102, 107)
      dict(chrom_id=0, pos=102, cigar=_cigar(("M", 5)), seq="GTCCA"),
      # Read 2: different chromosome (chr2) -> should not match chr1 loci
      dict(chrom_id=1, pos=100, cigar=_cigar(("M", 10)), seq="A" * 10),
    ]
  )
  geom = cigar_geometry(batch.geometry)
  # Loci on chr1:
  # 0: SNV [101, 102) -> inside read 0 block 0 (q=[1,2) 'C')
  # 1: insertion locus [104, 104) -> explicit 2bp insertion 'TT' in read 0 (q=[4,6)); no insertion in read 1 (q=[2,2))
  # 2: deletion locus [107, 108) -> deletion in read 0 (q=[9,9), spans_deletion=True)
  # 3: intronic locus [150, 155) -> strictly inside 100N splice junction of read 0 (overlaps_only_splice=True)
  # 4: missing-left-anchor interval [100, 103) -> read 0 has both anchors; read 1 lacks left anchor!
  proj = project_loci(
    geom,
    locus_chrom=[0, 0, 0, 0, 0],
    locus_start=[101, 104, 107, 150, 100],
    locus_end=[102, 104, 108, 155, 103],
  )
  assert isinstance(proj, LocusProjection)
  # Read 0 hits all 5 loci; Read 1 hits loci 1 ([104,104)) and 4 ([100,103)); Read 2 hits 0
  np.testing.assert_array_equal(proj.read_hit_offsets, [0, 5, 7, 7])
  np.testing.assert_array_equal(proj.locus_idx, [0, 1, 2, 3, 4, 1, 4])
  np.testing.assert_array_equal(proj.read_idx, [0, 0, 0, 0, 0, 1, 1])

  # Hit 0: read 0 @ SNV [101, 102)
  assert not proj.is_insertion_locus[0]
  assert proj.query_start[0] == 1 and proj.query_end[0] == 2
  assert proj.has_left_anchor[0] and proj.has_right_anchor[0]
  assert not proj.spans_deletion[0] and not proj.spans_splice[0] and not proj.overlaps_only_splice[0]

  # Hit 1: read 0 @ insertion locus [104, 104) -> explicit 2bp insertion q=[4,6)
  assert proj.is_insertion_locus[1] and proj.has_insertion[1]
  assert proj.ins_query_start[1] == 4 and proj.ins_query_end[1] == 6
  assert proj.query_start[1] == 4 and proj.query_end[1] == 6
  assert proj.has_left_anchor[1] and proj.has_right_anchor[1]

  # Hit 2: read 0 @ deletion [107, 108)
  assert proj.spans_deletion[2] and not proj.overlaps_only_splice[2]
  assert proj.query_start[2] == 9 and proj.query_end[2] == 9
  assert proj.has_left_anchor[2] and proj.has_right_anchor[2]

  # Hit 3: read 0 @ intronic locus [150, 155) -> splice-only!
  assert proj.spans_splice[3] and proj.overlaps_only_splice[3]

  # Hit 5: read 1 @ insertion locus [104, 104) -> NO insertion, anchors on both sides!
  assert proj.is_insertion_locus[5] and not proj.has_insertion[5]
  assert proj.has_left_anchor[5] and proj.has_right_anchor[5]
  assert proj.query_start[5] == 2 and proj.query_end[5] == 2

  # Hit 6: read 1 @ [100, 103) -> missing left anchor (starts at 102), has right anchor (ends at 107)
  assert not proj.has_left_anchor[6] and proj.has_right_anchor[6]
  assert proj.query_start[6] == 0 and proj.query_end[6] == 1

  # Decode projected query base slices with compiled decode_bases (ASCII and 4-bit codes)
  decoded = decode_bases(batch.geometry, proj.read_idx, proj.query_start, proj.query_end)
  assert [bytes(decoded[k]) for k in range(len(proj))] == [b"C", b"TT", b"", b"", b"ACG", b"", b"G"]
  codes = decode_bases(batch.geometry, proj.read_idx[:2], proj.query_start[:2], proj.query_end[:2], as_codes=True)
  assert list(codes[0]) == [2]  # 'C' -> 2
  assert list(codes[1]) == [8, 8]  # 'TT' -> [8, 8]

  # Verify blas=False compiled path produces identical outputs
  with par.options(blas=False):
    geom_nb = cigar_geometry(batch.geometry)
    proj_nb = project_loci(geom_nb, [0, 0, 0, 0, 0], [101, 104, 107, 150, 100], [102, 104, 108, 155, 103])
    np.testing.assert_array_equal(proj_nb.query_start, proj.query_start)
    np.testing.assert_array_equal(proj_nb.query_end, proj.query_end)
    np.testing.assert_array_equal(proj_nb.overlaps_only_splice, proj.overlaps_only_splice)


def test_cigar_walk_benchmark_differential_parity():
  """Smoke-test benchmarks/cigar_walk.py differential parity across Parakeet, pure Python, and optional Numba (#869)."""
  from benchmarks.cigar_walk import (
    _run_aux_python,
    _run_cigar_python,
    make_synthetic_cigar_dataset,
    run_aux_parakeet,
    run_cigar_parakeet,
  )

  batch, lc, ls, le = make_synthetic_cigar_dataset(n_reads=400, n_loci=12, seed=7)
  ref_c = _run_cigar_python(batch, lc, ls, le)
  got_c = run_cigar_parakeet(batch, lc, ls, le)
  for a, b in zip(got_c, ref_c, strict=True):
    np.testing.assert_array_equal(a, b)

  ref_a = _run_aux_python(batch)
  got_a = run_aux_parakeet(batch)
  np.testing.assert_array_equal(got_a[0], ref_a[0])
  np.testing.assert_allclose(got_a[1], ref_a[1], rtol=0.0, atol=0.0, equal_nan=True)
  np.testing.assert_array_equal(got_a[2], ref_a[2])
  np.testing.assert_array_equal(got_a[3], ref_a[3])
