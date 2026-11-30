"""Tests for OpenVax Isovar RNA-seq variant assembly & peptide translation kernels."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from examples.isovar_assembly import (
  CLASS_ALT,
  CLASS_FILTERED,
  CLASS_OTHER,
  CLASS_REF,
  CODON_LUT,
  DNA,
  assemble_variant_sequences,
  decode_contig_cdna,
  decode_peptide,
  make_synthetic_isovar_dataset,
  partition_allele_reads,
  run_isovar_parakeet,
  translate_variant_sequences,
)


def _encode(seq: str) -> np.ndarray:
  return np.asarray(DNA.encode(seq), dtype=np.uint8)


def _ref_python_isovar(
  data: dict,
  *,
  min_mapq: int = 20,
  min_base_qual: int = 20,
  max_contigs: int = 8,
  max_flank: int = 120,
  min_coverage: int = 2,
  max_aa: int = 64,
) -> dict:
  """Independent pure-Python reference mirroring the 3 Isovar stages."""
  rb = data["read_bases"]
  rq = data["read_quals"]
  ro = data["read_offsets"]
  rs = data["read_starts"]
  rm = data["read_mapq"]
  rl = data["read_locus"]
  vp = data["var_pos"]
  ref_b, ref_o = data["ref_bases"], data["ref_offsets"]
  alt_b, alt_o = data["alt_bases"], data["alt_offsets"]
  lro = data["locus_read_offsets"]
  frame = data["frame_offset"]

  n_reads = len(rs)
  n_loci = len(vp)
  cls = np.full(n_reads, CLASS_FILTERED, dtype=np.int8)
  plen_arr = np.zeros(n_reads, dtype=np.int32)
  sstart_arr = np.zeros(n_reads, dtype=np.int32)
  slen_arr = np.zeros(n_reads, dtype=np.int32)

  for r in range(n_reads):
    if int(rm[r]) < min_mapq:
      continue
    loc = int(rl[r])
    r0, r1 = int(ro[r]), int(ro[r + 1])
    rlen = r1 - r0
    p = int(vp[loc] - rs[r])
    if p < 0 or p >= rlen:
      continue
    ref = ref_b[ref_o[loc] : ref_o[loc + 1]]
    alt = alt_b[alt_o[loc] : alt_o[loc + 1]]
    if (
      p + len(alt) <= rlen
      and np.array_equal(rb[r0 + p : r0 + p + len(alt)], alt)
      and (
        np.all(rq[r0 + p : r0 + p + len(alt)] >= min_base_qual) if len(alt) > 0 else int(rq[r0 + p]) >= min_base_qual
      )
    ):
      cls[r] = CLASS_ALT
      plen_arr[r] = p
      sstart_arr[r] = p + len(alt)
      slen_arr[r] = rlen - (p + len(alt))
    elif (
      p + len(ref) <= rlen
      and np.array_equal(rb[r0 + p : r0 + p + len(ref)], ref)
      and np.all(rq[r0 + p : r0 + p + len(ref)] >= min_base_qual)
    ):
      cls[r] = CLASS_REF
      plen_arr[r] = p
      sstart_arr[r] = p + len(ref)
      slen_arr[r] = rlen - (p + len(ref))
    else:
      span = max(1, len(ref))
      if p + span <= rlen and np.all(rq[r0 + p : r0 + p + span] >= min_base_qual):
        cls[r] = CLASS_OTHER
        plen_arr[r] = p
        sstart_arr[r] = p + span
        slen_arr[r] = rlen - (p + span)

  # Stage 2 + 3 per locus
  n_contigs = np.zeros(n_loci, dtype=np.int32)
  supports = np.zeros((n_loci, max_contigs), dtype=np.int32)
  peps_str: list[list[str]] = []

  for loc in range(n_loci):
    # Each contig: [prefix_rev_list, p_cov_list, suffix_list, s_cov_list, support]
    contigs: list[list] = []
    for r in range(int(lro[loc]), int(lro[loc + 1])):
      if cls[r] != CLASS_ALT:
        continue
      r0 = int(ro[r])
      p_len = min(int(plen_arr[r]), max_flank)
      s0 = r0 + int(sstart_arr[r])
      s_len = min(int(slen_arr[r]), max_flank)
      p_end = r0 + int(plen_arr[r])
      pre = [int(rb[p_end - 1 - k]) for k in range(p_len)]
      suf = [int(rb[s0 + k]) for k in range(s_len)]
      best_c = -1
      best_sup = -1
      for ci, c in enumerate(contigs):
        ov_p = min(len(pre), len(c[0]))
        ov_s = min(len(suf), len(c[2]))
        if pre[:ov_p] == c[0][:ov_p] and suf[:ov_s] == c[2][:ov_s]:
          if c[4] > best_sup:
            best_sup = c[4]
            best_c = ci
      if best_c >= 0:
        c = contigs[best_c]
        c[4] += 1
        for k, b in enumerate(pre):
          if k >= len(c[0]):
            c[0].append(b)
            c[1].append(1)
          else:
            c[1][k] += 1
        for k, b in enumerate(suf):
          if k >= len(c[2]):
            c[2].append(b)
            c[3].append(1)
          else:
            c[3][k] += 1
      elif len(contigs) < max_contigs:
        contigs.append([pre, [1] * len(pre), suf, [1] * len(suf), 1])

    # Iterative exact collapse
    merged = True
    while merged:
      merged = False
      for a in range(len(contigs)):
        if contigs[a][4] == 0:
          continue
        for b in range(a + 1, len(contigs)):
          if contigs[b][4] == 0:
            continue
          ca, cb = contigs[a], contigs[b]
          ov_p = min(len(ca[0]), len(cb[0]))
          ov_s = min(len(ca[2]), len(cb[2]))
          if ca[0][:ov_p] == cb[0][:ov_p] and ca[2][:ov_s] == cb[2][:ov_s]:
            ca[4] += cb[4]
            for k, val in enumerate(cb[0]):
              if k >= len(ca[0]):
                ca[0].append(val)
                ca[1].append(cb[1][k])
              else:
                ca[1][k] += cb[1][k]
            for k, val in enumerate(cb[2]):
              if k >= len(ca[2]):
                ca[2].append(val)
                ca[3].append(cb[3][k])
              else:
                ca[3][k] += cb[3][k]
            cb[4] = 0
            merged = True

    kept = []
    for c in contigs:
      if c[4] < min_coverage:
        continue
      tp = 0
      while tp < len(c[0]) and c[1][tp] >= min_coverage:
        tp += 1
      ts = 0
      while ts < len(c[2]) and c[3][ts] >= min_coverage:
        ts += 1
      kept.append((c[4], tp + ts, c[0][:tp], c[2][:ts]))
    kept.sort(key=lambda item: (item[0], item[1]), reverse=True)
    n_contigs[loc] = len(kept)
    loc_peps = []
    alt_seq = list(alt_b[alt_o[loc] : alt_o[loc + 1]])
    phase = int(frame[loc])
    for ci, (sup, _, pre_r, suf) in enumerate(kept):
      supports[loc, ci] = sup
      rem = (len(pre_r) - phase) % 3
      usable_p = len(pre_r) - rem
      cdna = list(reversed(pre_r[:usable_p])) + [int(x) for x in alt_seq] + suf
      aa_chars = []
      for i in range(0, min(len(cdna) - 2, max_aa * 3), 3):
        b0, b1, b2 = cdna[i], cdna[i + 1], cdna[i + 2]
        if b0 >= 4 or b1 >= 4 or b2 >= 4:
          break
        aa = int(CODON_LUT[(b0 << 4) | (b1 << 2) | b2])
        if aa == 0:
          break
        aa_chars.append(chr(aa))
      loc_peps.append("".join(aa_chars))
    peps_str.append(loc_peps)

  return {"allele_class": cls, "n_contigs": n_contigs, "contig_support": supports, "peptides": peps_str}


def test_partition_snv_indel_and_filters():
  # Locus 0: SNV at pos 5, REF='A', ALT='G'
  # Locus 1: 2bp insertion at pos 4, REF='C', ALT='CTT'
  reads = [
    ("AAAAAGAAAAA", 0, 60, 35, 0),  # ALT SNV
    ("AAAAAAAAAAA", 0, 60, 35, 0),  # REF SNV
    ("AAAAACAAAAA", 0, 60, 35, 0),  # OTHER SNV
    ("AAAAAGAAAAA", 0, 10, 35, 0),  # low MAPQ -> FILTERED
    ("AAAAAGAAAAA", 0, 60, 10, 0),  # low base qual -> FILTERED
    ("AAAACTTAAAA", 0, 60, 35, 1),  # ALT insertion
    ("AAAACAAAA", 0, 60, 35, 1),  # REF insertion locus
  ]
  read_bases = np.concatenate([_encode(s) for s, *_ in reads])
  read_quals = np.concatenate([np.full(len(s), q, dtype=np.uint8) for s, _, _, q, _ in reads])
  read_offsets = np.zeros(len(reads) + 1, dtype=np.int64)
  for i, (s, *_) in enumerate(reads):
    read_offsets[i + 1] = read_offsets[i] + len(s)

  cls, plen, sstart, slen = partition_allele_reads(
    read_bases,
    read_quals,
    read_offsets,
    np.array([st for _, st, *_ in reads], dtype=np.int64),
    np.array([mq for _, _, mq, *_ in reads], dtype=np.uint8),
    np.array([loc for *_, loc in reads], dtype=np.int32),
    np.array([5, 4], dtype=np.int64),
    np.concatenate([_encode("A"), _encode("C")]),
    np.array([0, 1, 2], dtype=np.int64),
    np.concatenate([_encode("G"), _encode("CTT")]),
    np.array([0, 1, 4], dtype=np.int64),
    20,
    20,
  )
  assert list(cls) == [CLASS_ALT, CLASS_REF, CLASS_OTHER, CLASS_FILTERED, CLASS_FILTERED, CLASS_ALT, CLASS_REF]
  assert int(plen[0]) == 5 and int(sstart[0]) == 6 and int(slen[0]) == 5
  assert int(plen[5]) == 4 and int(sstart[5]) == 7 and int(slen[5]) == 4


def test_assembly_two_phased_haplotypes_and_coverage_trim():
  # Variant ALT='G' at pos 10.
  # Haplotype A (4 reads): prefix='ACGTACGTAC', alt='G', suffix='CCCCCCCCCC'
  #   one read extends 3 extra bases upstream ('TTT') -> coverage 1, must be trimmed when min_coverage=2!
  # Haplotype B (2 reads): prefix='ACGTACGTAC', alt='G', suffix='TTTTTTTTTT'
  reads = [
    ("TTTACGTACGTACGCCCCCCCCCC", 13, 14, 10),  # Hap A, extra 3bp prefix
    ("ACGTACGTACGCCCCCCCCCC", 10, 11, 10),  # Hap A
    ("ACGTACGTACGCCCCCCCC", 10, 11, 8),  # Hap A
    ("GTACGTACGCCCCCCCCCC", 8, 9, 10),  # Hap A
    ("ACGTACGTACGTTTTTTTTTT", 10, 11, 10),  # Hap B
    ("ACGTACGTACGTTTTTTTT", 10, 11, 8),  # Hap B
  ]
  read_bases = np.concatenate([_encode(s) for s, *_ in reads])
  read_offsets = np.zeros(len(reads) + 1, dtype=np.int64)
  for i, (s, *_) in enumerate(reads):
    read_offsets[i + 1] = read_offsets[i] + len(s)

  nc, c_pre, c_plen, c_suf, c_slen, c_sup = assemble_variant_sequences(
    read_bases,
    read_offsets,
    np.ones(len(reads), dtype=np.int8),
    np.array([p for _, p, _, _ in reads], dtype=np.int32),
    np.array([ss for _, _, ss, _ in reads], dtype=np.int32),
    np.array([sl for _, _, _, sl in reads], dtype=np.int32),
    np.array([0, len(reads)], dtype=np.int64),
    4,
    32,
    2,
  )
  assert int(nc[0]) == 2
  # Contig 0 must be Hap A (4 reads), trimmed to prefix len 10 (the 3bp 'TTT' overhang has cov=1)
  assert int(c_sup[0, 0]) == 4
  p0, _, s0 = decode_contig_cdna(c_pre[0, 0], int(c_plen[0, 0]), "G", c_suf[0, 0], int(c_slen[0, 0]))
  assert p0 == "ACGTACGTAC"
  assert s0 == "CCCCCCCCCC"
  # Contig 1 must be Hap B (2 reads), suffix trimmed to length 8 where cov >= 2
  assert int(c_sup[0, 1]) == 2
  p1, _, s1 = decode_contig_cdna(c_pre[0, 1], int(c_plen[0, 1]), "G", c_suf[0, 1], int(c_slen[0, 1]))
  assert p1 == "ACGTACGTAC"
  assert s1 == "TTTTTTTT"


@pytest.mark.parametrize(
  ("prefix_str", "alt_str", "suffix_str", "phase", "expected_pep", "expected_stop"),
  [
    # Phase 0: ATG|GAA|CCC -> MEP (no stop)
    ("ATG", "G", "AACCC", 0, "MEP", 0),
    # Phase 1: leading 2bp trimmed so codon starts at ATG; G|A|A -> E; TAA -> stop!
    ("XXATGG", "A", "ATAAGGG", 1, "ME", 1),
    # Phase 0: ATG|GAA|CCC|CTG|AAA -> MEPLK (no stop)
    ("ATGGAA", "C", "CCCTGAAA", 0, "MEPLK", 0),
    # Phase 2: frameshift deletion creating premature TGA stop: ATG|GA|C|TGA -> MDT*
    ("AATGGA", "C", "TGACCC", 2, "MD", 1),
  ],
)
def test_translation_frames_and_stop_codons(prefix_str, alt_str, suffix_str, phase, expected_pep, expected_stop):
  pre_arr = _encode(prefix_str)
  suf_arr = _encode(suffix_str)
  alt_arr = _encode(alt_str)
  max_flank = 32
  c_pre = np.full((1, 1, max_flank), 4, dtype=np.uint8)
  c_suf = np.full((1, 1, max_flank), 4, dtype=np.uint8)
  for k in range(len(pre_arr)):
    c_pre[0, 0, k] = pre_arr[len(pre_arr) - 1 - k]
  c_suf[0, 0, : len(suf_arr)] = suf_arr

  peps, plen, _mut_idx, stopped = translate_variant_sequences(
    np.array([1], dtype=np.int32),
    c_pre,
    np.array([[len(pre_arr)]], dtype=np.int32),
    c_suf,
    np.array([[len(suf_arr)]], dtype=np.int32),
    alt_arr,
    np.array([0, len(alt_arr)], dtype=np.int64),
    np.array([0, 1], dtype=np.int64),
    np.array([phase], dtype=np.int32),
    CODON_LUT,
    32,
  )
  assert decode_peptide(peps[0, 0], int(plen[0, 0])) == expected_pep
  assert int(stopped[0, 0]) == expected_stop


def test_end_to_end_parity_against_python_reference():
  data = make_synthetic_isovar_dataset(n_loci=48, reads_per_locus=35, read_len=75, seed=123)
  ref = _ref_python_isovar(data)
  with par.options(backend="threads", num_threads=4):
    got = run_isovar_parakeet(data)

  np.testing.assert_array_equal(got["allele_class"], ref["allele_class"])
  np.testing.assert_array_equal(got["n_contigs"], ref["n_contigs"])
  for loc in range(48):
    nc = int(ref["n_contigs"][loc])
    np.testing.assert_array_equal(got["contig_support"][loc, :nc], ref["contig_support"][loc, :nc])
    for c in range(nc):
      got_pep = decode_peptide(got["peptides"][loc, c], int(got["peptide_len"][loc, c]))
      assert got_pep == ref["peptides"][loc][c]
