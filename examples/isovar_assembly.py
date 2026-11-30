"""Accelerated RNA-seq variant assembly and mutant peptide translation (OpenVax Isovar).

Implements the three core computational stages of ``openvax/isovar`` in compiled,
multi-core Parakeet Python:

1. :func:`partition_allele_reads` -- Filters overlapping RNA-seq reads by
   mapping quality and per-base Phred quality, classifies each read as
   ``REF`` (0), ``ALT`` (1), or ``OTHER`` (2), and partitions every read into
   ``(prefix, allele, suffix)`` spans around each somatic variant (SNVs,
   insertions, and deletions).
2. :func:`assemble_variant_sequences` -- Performs anchored exact-overlap
   consensus assembly across alt-supporting reads per locus (handling nearby
   phased variants, alternative splice junctions, and sequencing errors as
   distinct ranked contigs), computes per-position coverage, and applies
   monotonic outward ``trim_by_coverage(min_coverage)`` from the variant site.
3. :func:`translate_variant_sequences` -- Translates assembled mutant cDNA
   sequences in the transcript's reading frame (``frame_offset in {0, 1, 2}``)
   using a compiled 64-entry NCBI standard genetic code table, stopping at the
   first in-frame stop codon and extracting mutant-centered peptide windows for
   neoantigen prediction.

Run standalone::

    python -m examples.isovar_assembly
"""

from __future__ import annotations

import numpy as np

import parakeet as par

# 2-bit DNA encoder: A=0, C=1, G=2, T=3, unknown/N=4
DNA = par.Alphabet("ACGT", unknown=4)

# Standard NCBI genetic code table indexed by (b0 << 4) | (b1 << 2) | b2
# where A=0, C=1, G=2, T=3. Value 0 denotes a stop codon ('*').
_CODON_STR = (
  "KNKN"  # AAA, AAC, AAG, AAT
  "TTTT"  # ACA, ACC, ACG, ACT
  "RSRS"  # AGA, AGC, AGG, AGT
  "IIMI"  # ATA, ATC, ATG, ATT
  "QHQH"  # CAA, CAC, CAG, CAT
  "PPPP"  # CCA, CCC, CCG, CCT
  "RRRR"  # CGA, CGC, CGG, CGT
  "LLLL"  # CTA, CTC, CTG, CTT
  "EDED"  # GAA, GAC, GAG, GAT
  "AAAA"  # GCA, GCC, GCG, GCT
  "GGGG"  # GGA, GGC, GGG, GGT
  "VVVV"  # GTA, GTC, GTG, GTT
  "*Y*Y"  # TAA, TAC, TAG, TAT
  "SSSS"  # TCA, TCC, TCG, TCT
  "*CWC"  # TGA, TGC, TGG, TGT
  "LFLF"  # TTA, TTC, TTG, TTT
)
CODON_LUT = np.array([0 if ch == "*" else ord(ch) for ch in _CODON_STR], dtype=np.uint8)

# Read allele classes matching isovar's ref / alt / other buckets
CLASS_FILTERED = -1
CLASS_REF = 0
CLASS_ALT = 1
CLASS_OTHER = 2


# --8<-- [start:isovar_partition]
@par.jit
def partition_allele_reads(
  read_bases,
  read_quals,
  read_offsets,
  read_starts,
  read_mapq,
  read_locus,
  var_pos,
  ref_bases,
  ref_offsets,
  alt_bases,
  alt_offsets,
  min_mapq,
  min_base_qual,
):
  """Classify and partition RNA-seq reads into ``(prefix, allele, suffix)`` spans.

  Parameters
  ----------
  read_bases : uint8[total_read_bases]
      Encoded DNA bases (``A=0, C=1, G=2, T=3, N=4``) concatenated across reads.
  read_quals : uint8[total_read_bases]
      Per-base Phred quality scores concatenated across reads.
  read_offsets : int64[n_reads + 1]
      CSR row offsets into ``read_bases`` / ``read_quals``.
  read_starts : int64[n_reads]
      0-based local coordinate of each read's first base.
  read_mapq : uint8[n_reads]
      Alignment mapping quality per read.
  read_locus : int32[n_reads]
      Somatic variant index ``0 .. n_loci - 1`` overlapped by each read.
  var_pos : int64[n_loci]
      0-based local start coordinate of each variant.
  ref_bases, alt_bases : uint8[*]
      Encoded reference and alternate alleles concatenated across loci.
  ref_offsets, alt_offsets : int64[n_loci + 1]
      CSR offsets into ``ref_bases`` and ``alt_bases``.
  min_mapq, min_base_qual : int64
      Minimum mapping quality and minimum base quality over the allele span.

  Returns
  -------
  allele_class : int8[n_reads]
      ``-1`` (filtered), ``0`` (REF), ``1`` (ALT), or ``2`` (OTHER).
  prefix_len : int32[n_reads]
      Number of read bases upstream of the variant locus.
  suffix_start : int32[n_reads]
      Offset within the read where the downstream suffix begins.
  suffix_len : int32[n_reads]
      Number of read bases downstream of the variant allele.
  """
  n_reads = len(read_starts)
  allele_class = np.full(n_reads, -1, dtype=np.int8)
  prefix_len = np.zeros(n_reads, dtype=np.int32)
  suffix_start = np.zeros(n_reads, dtype=np.int32)
  suffix_len = np.zeros(n_reads, dtype=np.int32)

  def _classify_read(r):
    if np.int64(read_mapq[r]) < min_mapq:
      return
    loc = np.int64(read_locus[r])
    r0 = read_offsets[r]
    r1 = read_offsets[r + 1]
    rlen = r1 - r0
    p_len = var_pos[loc] - read_starts[r]
    if p_len < 0 or p_len >= rlen:
      return

    ref0 = ref_offsets[loc]
    ref_len = ref_offsets[loc + 1] - ref0
    alt0 = alt_offsets[loc]
    alt_len = alt_offsets[loc + 1] - alt0

    # Check ALT match first (handles SNVs, insertions, and deletions)
    alt_ok = 0
    if p_len + alt_len <= rlen:
      alt_ok = 1
      for k in range(alt_len):
        b = read_bases[r0 + p_len + k]
        q = np.int64(read_quals[r0 + p_len + k])
        if b != alt_bases[alt0 + k] or q < min_base_qual:
          alt_ok = 0
          break
      # For pure deletions (alt_len == 0), check flanking base quality
      if alt_len == 0 and p_len < rlen:
        if np.int64(read_quals[r0 + p_len]) < min_base_qual:
          alt_ok = 0

    if alt_ok == 1:
      allele_class[r] = 1
      prefix_len[r] = np.int32(p_len)
      s_start = p_len + alt_len
      suffix_start[r] = np.int32(s_start)
      suffix_len[r] = np.int32(rlen - s_start)
      return

    # Check REF match
    ref_ok = 0
    if p_len + ref_len <= rlen:
      ref_ok = 1
      for k in range(ref_len):
        b = read_bases[r0 + p_len + k]
        q = np.int64(read_quals[r0 + p_len + k])
        if b != ref_bases[ref0 + k] or q < min_base_qual:
          ref_ok = 0
          break

    if ref_ok == 1:
      allele_class[r] = 0
      prefix_len[r] = np.int32(p_len)
      s_start = p_len + ref_len
      suffix_start[r] = np.int32(s_start)
      suffix_len[r] = np.int32(rlen - s_start)
    else:
      # Verify base quality at locus before marking OTHER
      span = ref_len if ref_len > 0 else 1
      if p_len + span <= rlen:
        q_ok = 1
        for k in range(span):
          if np.int64(read_quals[r0 + p_len + k]) < min_base_qual:
            q_ok = 0
            break
        if q_ok == 1:
          allele_class[r] = 2
          prefix_len[r] = np.int32(p_len)
          s_start = p_len + span
          suffix_start[r] = np.int32(s_start)
          suffix_len[r] = np.int32(rlen - s_start)

  par.parfor(_classify_read, n_reads)
  return allele_class, prefix_len, suffix_start, suffix_len


# --8<-- [end:isovar_partition]


# --8<-- [start:isovar_assemble]
@par.jit
def assemble_variant_sequences(
  read_bases,
  read_offsets,
  allele_class,
  prefix_len,
  suffix_start,
  suffix_len,
  locus_read_offsets,
  max_contigs,
  max_flank,
  min_coverage,
):
  """Assemble alt-supporting reads per locus into trimmed consensus contigs.

  Faithfully mirrors ``isovar``'s anchored overlap assembly and monotonic
  ``trim_by_coverage``:

  * All alt reads at a locus are anchored at the mutant allele.
  * Two reads are compatible iff their overlapping prefix bases (closest to the
    variant) and overlapping suffix bases (closest to the variant) match
    base-for-base.
  * Compatible reads are merged into consensus contigs (preserving phased
    co-occurring variants and alternative splice junctions as distinct contigs),
    trimmed outward from the variant site wherever coverage drops below
    ``min_coverage``, and sorted descending by supporting read count.

  Returns
  -------
  n_contigs : int32[n_loci]
      Number of assembled contigs passing ``min_coverage`` per locus.
  contig_prefix : uint8[n_loci, max_contigs, max_flank]
      Upstream prefix bases stored closest-to-variant at index ``0`` (reversed)
      up to ``contig_prefix_len - 1``; call :func:`translate_variant_sequences`
      or reverse ``[:plen]`` for 5'-to-3' orientation.
  contig_prefix_len : int32[n_loci, max_contigs]
  contig_suffix : uint8[n_loci, max_contigs, max_flank]
      Downstream suffix bases in 5'-to-3' order from the variant.
  contig_suffix_len : int32[n_loci, max_contigs]
  contig_support : int32[n_loci, max_contigs]
      Number of supporting alt reads per assembled contig.
  """
  n_loci = len(locus_read_offsets) - 1
  n_contigs = np.zeros(n_loci, dtype=np.int32)
  # Store prefix in reverse (distance 0 = base immediately upstream of variant)
  # so extending a prefix is an O(1) append with zero shifting.
  contig_prefix = np.empty((n_loci, max_contigs, max_flank), dtype=np.uint8)
  contig_prefix_len = np.zeros((n_loci, max_contigs), dtype=np.int32)
  contig_suffix = np.empty((n_loci, max_contigs, max_flank), dtype=np.uint8)
  contig_suffix_len = np.zeros((n_loci, max_contigs), dtype=np.int32)
  contig_support = np.zeros((n_loci, max_contigs), dtype=np.int32)

  def _assemble_locus(loc):
    lo = locus_read_offsets[loc]
    hi = locus_read_offsets[loc + 1]
    # Keep per-position coverage strictly in L1-sized per-locus scratch
    p_cov = np.zeros((max_contigs, max_flank), dtype=np.int32)
    s_cov = np.zeros((max_contigs, max_flank), dtype=np.int32)
    cnt = 0

    for r in range(lo, hi):
      if allele_class[r] != 1:
        continue
      r0 = read_offsets[r]
      plen = np.int64(prefix_len[r])
      if plen > max_flank:
        plen = max_flank
      s0 = r0 + np.int64(suffix_start[r])
      slen = np.int64(suffix_len[r])
      if slen > max_flank:
        slen = max_flank
      p_end = r0 + np.int64(prefix_len[r])

      # Find best-supported compatible existing contig
      best_c = -1
      best_sup = -1
      for c in range(cnt):
        c_plen = np.int64(contig_prefix_len[loc, c])
        ov_p = plen if plen < c_plen else c_plen
        ok = 1
        for k in range(ov_p):
          rb = read_bases[p_end - 1 - k]
          cb = contig_prefix[loc, c, k]
          if rb != cb:
            ok = 0
            break
        if ok == 1:
          c_slen = np.int64(contig_suffix_len[loc, c])
          ov_s = slen if slen < c_slen else c_slen
          for k in range(ov_s):
            if read_bases[s0 + k] != contig_suffix[loc, c, k]:
              ok = 0
              break
        if ok == 1:
          sup = np.int64(contig_support[loc, c])
          if sup > best_sup:
            best_sup = sup
            best_c = c

      if best_c >= 0:
        # Merge read into contig best_c and extend prefix/suffix & coverage
        contig_support[loc, best_c] += 1
        c_plen = np.int64(contig_prefix_len[loc, best_c])
        for k in range(plen):
          if k >= c_plen:
            contig_prefix[loc, best_c, k] = read_bases[p_end - 1 - k]
          p_cov[best_c, k] += 1
        if plen > c_plen:
          contig_prefix_len[loc, best_c] = np.int32(plen)

        c_slen = np.int64(contig_suffix_len[loc, best_c])
        for k in range(slen):
          if k >= c_slen:
            contig_suffix[loc, best_c, k] = read_bases[s0 + k]
          s_cov[best_c, k] += 1
        if slen > c_slen:
          contig_suffix_len[loc, best_c] = np.int32(slen)
      elif cnt < max_contigs:
        # Start a new candidate VariantSequence contig
        c = cnt
        cnt += 1
        contig_support[loc, c] = 1
        contig_prefix_len[loc, c] = np.int32(plen)
        contig_suffix_len[loc, c] = np.int32(slen)
        for k in range(plen):
          contig_prefix[loc, c, k] = read_bases[p_end - 1 - k]
          p_cov[c, k] = 1
        for k in range(slen):
          contig_suffix[loc, c, k] = read_bases[s0 + k]
          s_cov[c, k] = 1

    # Iterative collapse of any newly compatible contigs (exact substring/overlap merge)
    merged = 1
    while merged == 1:
      merged = 0
      for a in range(cnt):
        if contig_support[loc, a] == 0:
          continue
        for b in range(a + 1, cnt):
          if contig_support[loc, b] == 0:
            continue
          pa = np.int64(contig_prefix_len[loc, a])
          pb = np.int64(contig_prefix_len[loc, b])
          ov_p = pa if pa < pb else pb
          compat = 1
          for k in range(ov_p):
            if contig_prefix[loc, a, k] != contig_prefix[loc, b, k]:
              compat = 0
              break
          if compat == 1:
            sa = np.int64(contig_suffix_len[loc, a])
            sb = np.int64(contig_suffix_len[loc, b])
            ov_s = sa if sa < sb else sb
            for k in range(ov_s):
              if contig_suffix[loc, a, k] != contig_suffix[loc, b, k]:
                compat = 0
                break
          if compat == 1:
            contig_support[loc, a] += contig_support[loc, b]
            for k in range(pb):
              if k >= pa:
                contig_prefix[loc, a, k] = contig_prefix[loc, b, k]
              p_cov[a, k] += p_cov[b, k]
            if pb > pa:
              contig_prefix_len[loc, a] = np.int32(pb)
            sa = np.int64(contig_suffix_len[loc, a])
            sb = np.int64(contig_suffix_len[loc, b])
            for k in range(sb):
              if k >= sa:
                contig_suffix[loc, a, k] = contig_suffix[loc, b, k]
              s_cov[a, k] += s_cov[b, k]
            if sb > sa:
              contig_suffix_len[loc, a] = np.int32(sb)
            contig_support[loc, b] = 0
            merged = 1

    # Monotonic outward trim_by_coverage(min_coverage) and filter below min_coverage
    kept = 0
    for c in range(cnt):
      sup = np.int64(contig_support[loc, c])
      if sup < min_coverage:
        continue
      plen = np.int64(contig_prefix_len[loc, c])
      tp = 0
      while tp < plen and np.int64(p_cov[c, tp]) >= min_coverage:
        tp += 1
      slen = np.int64(contig_suffix_len[loc, c])
      ts = 0
      while ts < slen and np.int64(s_cov[c, ts]) >= min_coverage:
        ts += 1
      if kept != c:
        contig_support[loc, kept] = np.int32(sup)
        contig_prefix_len[loc, kept] = np.int32(tp)
        contig_suffix_len[loc, kept] = np.int32(ts)
        for k in range(tp):
          contig_prefix[loc, kept, k] = contig_prefix[loc, c, k]
        for k in range(ts):
          contig_suffix[loc, kept, k] = contig_suffix[loc, c, k]
      else:
        contig_prefix_len[loc, kept] = np.int32(tp)
        contig_suffix_len[loc, kept] = np.int32(ts)
      kept += 1

    # Rank kept contigs descending by (support, total_len) via insertion sort
    for i in range(1, kept):
      key_sup = contig_support[loc, i]
      key_plen = contig_prefix_len[loc, i]
      key_slen = contig_suffix_len[loc, i]
      key_tot = np.int64(key_plen) + np.int64(key_slen)
      j = i - 1
      while j >= 0:
        jsup = contig_support[loc, j]
        jtot = np.int64(contig_prefix_len[loc, j]) + np.int64(contig_suffix_len[loc, j])
        if jsup < key_sup or (jsup == key_sup and jtot < key_tot):
          # Swap j and j + 1
          contig_support[loc, j + 1] = jsup
          contig_support[loc, j] = key_sup
          p_a = np.int64(contig_prefix_len[loc, j])
          p_b = np.int64(contig_prefix_len[loc, j + 1])
          pmax = p_a if p_a > p_b else p_b
          for k in range(pmax):
            tmp = contig_prefix[loc, j, k]
            contig_prefix[loc, j, k] = contig_prefix[loc, j + 1, k]
            contig_prefix[loc, j + 1, k] = tmp
          contig_prefix_len[loc, j + 1] = np.int32(p_a)
          contig_prefix_len[loc, j] = np.int32(p_b)

          s_a = np.int64(contig_suffix_len[loc, j])
          s_b = np.int64(contig_suffix_len[loc, j + 1])
          smax = s_a if s_a > s_b else s_b
          for k in range(smax):
            tmp = contig_suffix[loc, j, k]
            contig_suffix[loc, j, k] = contig_suffix[loc, j + 1, k]
            contig_suffix[loc, j + 1, k] = tmp
          contig_suffix_len[loc, j + 1] = np.int32(s_a)
          contig_suffix_len[loc, j] = np.int32(s_b)
          j -= 1
        else:
          break

    n_contigs[loc] = np.int32(kept)

  par.parfor(_assemble_locus, n_loci)
  return n_contigs, contig_prefix, contig_prefix_len, contig_suffix, contig_suffix_len, contig_support


# --8<-- [end:isovar_assemble]


# --8<-- [start:isovar_translate]
@par.jit
def translate_variant_sequences(
  n_contigs,
  contig_prefix,
  contig_prefix_len,
  contig_suffix,
  contig_suffix_len,
  alt_bases,
  alt_offsets,
  ref_offsets,
  frame_offset,
  codon_lut,
  max_aa,
):
  """Translate assembled mutant cDNA contigs in reading frame to peptides.

  For each assembled contig ``(prefix, alt, suffix)`` at locus ``loc``:

  * Aligns the upstream prefix to the transcript's reading frame
    (``frame_offset[loc] in {0, 1, 2}`` = codon phase of the variant's first
    nucleotide, so ``trim = (plen - frame_offset) % 3`` bases are skipped at
    the 5' end of ``prefix``).
  * Translates contiguous triplets via ``codon_lut[(b0 << 4) | (b1 << 2) | b2]``,
    stopping at the first in-frame stop codon or unknown base (``>= 4``).
  * Records the amino acid sequence (ASCII ``uint8``), length, mutated residue
    start index, and whether translation hit an in-frame stop codon.
  """
  n_loci = len(n_contigs)
  max_contigs = contig_prefix.shape[1]
  peptides = np.zeros((n_loci, max_contigs, max_aa), dtype=np.uint8)
  peptide_len = np.zeros((n_loci, max_contigs), dtype=np.int32)
  mut_aa_idx = np.full((n_loci, max_contigs), -1, dtype=np.int32)
  hit_stop = np.zeros((n_loci, max_contigs), dtype=np.int8)

  def _translate_locus(loc):
    nc = np.int64(n_contigs[loc])
    alt0 = alt_offsets[loc]
    alt_len = alt_offsets[loc + 1] - alt0
    phase = np.int64(frame_offset[loc])

    for c in range(nc):
      plen = np.int64(contig_prefix_len[loc, c])
      slen = np.int64(contig_suffix_len[loc, c])
      # Skip 0..2 leading bases so the variant starts at codon position `phase`
      rem = (plen - phase) % 3
      if rem < 0:
        rem += 3
      usable_p = plen - rem
      total_nt = usable_p + alt_len + slen
      n_codons = total_nt // 3
      if n_codons > max_aa:
        n_codons = max_aa
      mut_idx = usable_p // 3
      mut_aa_idx[loc, c] = np.int32(mut_idx)

      out_len = 0
      stopped = 0
      for aa_i in range(n_codons):
        base_pos = aa_i * 3
        # Fetch 3 consecutive nucleotides across (reversed prefix, alt, suffix)
        code = 0
        valid = 1
        for k in range(3):
          pos = base_pos + k
          if pos < usable_p:
            # 5'-to-3' index pos maps to reversed distance (usable_p - 1 - pos)
            b = np.int64(contig_prefix[loc, c, usable_p - 1 - pos])
          elif pos < usable_p + alt_len:
            b = np.int64(alt_bases[alt0 + (pos - usable_p)])
          else:
            b = np.int64(contig_suffix[loc, c, pos - usable_p - alt_len])
          if b >= 4:
            valid = 0
            break
          code = (code << 2) | b
        if valid == 0:
          break
        aa = codon_lut[code]
        if aa == 0:
          stopped = 1
          break
        peptides[loc, c, out_len] = aa
        out_len += 1

      peptide_len[loc, c] = np.int32(out_len)
      hit_stop[loc, c] = np.int8(stopped)

  par.parfor(_translate_locus, n_loci)
  return peptides, peptide_len, mut_aa_idx, hit_stop


# --8<-- [end:isovar_translate]


def decode_peptide(peptides_row, length: int) -> str:
  """Convert a ``uint8`` peptide row and length into a Python amino-acid string."""
  return bytes(peptides_row[:length]).decode("ascii")


def decode_contig_cdna(prefix_rev, plen: int, alt_seq: str, suffix, slen: int) -> tuple[str, str, str]:
  """Decode a contig's ``(prefix, alt, suffix)`` back into 5'-to-3' DNA strings."""
  bases = "ACGTN"
  p = "".join(bases[int(prefix_rev[plen - 1 - k])] for k in range(plen))
  s = "".join(bases[int(suffix[k])] for k in range(slen))
  return p, alt_seq, s


def make_synthetic_isovar_dataset(
  n_loci: int = 256,
  reads_per_locus: int = 40,
  read_len: int = 75,
  *,
  alt_fraction: float = 0.55,
  error_rate: float = 0.004,
  seed: int = 42,
) -> dict:
  """Generate realistic multi-locus somatic tumor RNA-seq reads for testing/benchmarking.

  Includes SNVs (75%), short insertions (15%), and short deletions (10%),
  realistic Phred quality scores, ~20% loci with a secondary phased haplotype
  (e.g., nearby SNP or alternative splice junction), and ~5% low-MAPQ reads.
  """
  rng = np.random.default_rng(seed)
  ref_window = 220
  var_local_pos = 110

  locus_refs = rng.integers(0, 4, size=(n_loci, ref_window), dtype=np.uint8)
  var_pos = np.full(n_loci, var_local_pos, dtype=np.int64)
  frame_offset = rng.integers(0, 3, size=n_loci, dtype=np.int32)
  # Eliminate accidental in-frame stop codons (TAA=48, TAG=50, TGA=56) in the coding
  # reference transcript so SNVs yield full-length mutant peptides (while frameshift
  # indels still naturally encounter premature downstream stop codons).
  for loc in range(n_loci):
    start_c = (var_local_pos - int(frame_offset[loc])) % 3
    for pos in range(start_c, ref_window - 2, 3):
      code = (int(locus_refs[loc, pos]) << 4) | (int(locus_refs[loc, pos + 1]) << 2) | int(locus_refs[loc, pos + 2])
      if CODON_LUT[code] == 0:
        locus_refs[loc, pos] = 1  # T -> C turns TAA/TAG/TGA into CAA/CAG/CGA (sense codons)

  ref_parts: list[np.ndarray] = []
  alt_parts: list[np.ndarray] = []
  ref_offsets = np.zeros(n_loci + 1, dtype=np.int64)
  alt_offsets = np.zeros(n_loci + 1, dtype=np.int64)

  read_base_chunks: list[np.ndarray] = []
  read_qual_chunks: list[np.ndarray] = []
  read_starts_list: list[int] = []
  read_mapq_list: list[int] = []
  read_locus_list: list[int] = []
  locus_read_offsets = np.zeros(n_loci + 1, dtype=np.int64)
  read_offsets_list = [0]
  total_bases = 0

  for loc in range(n_loci):
    kind_u = float(rng.random())
    if kind_u < 0.75:
      # SNV
      ref_b = int(locus_refs[loc, var_local_pos])
      alt_b = (ref_b + int(rng.integers(1, 4))) % 4
      ref_arr = np.array([ref_b], dtype=np.uint8)
      alt_arr = np.array([alt_b], dtype=np.uint8)
    elif kind_u < 0.90:
      # 1-2 bp insertion
      ins_len = int(rng.integers(1, 3))
      ref_arr = np.array([locus_refs[loc, var_local_pos]], dtype=np.uint8)
      alt_arr = np.concatenate([ref_arr, rng.integers(0, 4, size=ins_len, dtype=np.uint8)])
    else:
      # 1-2 bp deletion
      del_len = int(rng.integers(1, 3))
      ref_arr = locus_refs[loc, var_local_pos : var_local_pos + 1 + del_len].copy()
      alt_arr = np.array([locus_refs[loc, var_local_pos]], dtype=np.uint8)

    ref_parts.append(ref_arr)
    alt_parts.append(alt_arr)
    ref_offsets[loc + 1] = ref_offsets[loc] + len(ref_arr)
    alt_offsets[loc + 1] = alt_offsets[loc] + len(alt_arr)

    # Construct primary mutant transcript and optional secondary phased isoform
    prefix_full = locus_refs[loc, :var_local_pos]
    suffix_full = locus_refs[loc, var_local_pos + len(ref_arr) :]
    ref_tx = locus_refs[loc]
    alt_tx1 = np.concatenate([prefix_full, alt_arr, suffix_full])
    has_isoform2 = (loc % 5) == 0
    alt_tx2 = alt_tx1.copy()
    if has_isoform2:
      # Flip one base 12 nt downstream to simulate a phased SNP or alt splice
      flip_pos = var_local_pos + len(alt_arr) + 12
      if flip_pos < len(alt_tx2):
        alt_tx2[flip_pos] = (int(alt_tx2[flip_pos]) + 1) % 4

    for _ in range(reads_per_locus):
      u = float(rng.random())
      if u < alt_fraction:
        tx = alt_tx2 if (has_isoform2 and float(rng.random()) < 0.30) else alt_tx1
        a_len = len(alt_arr)
      else:
        tx = ref_tx
        a_len = len(ref_arr)

      # Pick a read start overlapping [var_local_pos, var_local_pos + a_len)
      min_start = max(0, var_local_pos + a_len - read_len + 3)
      max_start = min(len(tx) - read_len, var_local_pos - 3)
      start = int(rng.integers(min_start, max(min_start + 1, max_start + 1)))
      seq = tx[start : start + read_len].copy()

      # Inject low-rate sequencing errors away from the allele core
      if error_rate > 0.0:
        err_mask = rng.random(read_len) < error_rate
        if np.any(err_mask):
          err_idx = np.flatnonzero(err_mask)
          seq[err_idx] = (seq[err_idx] + rng.integers(1, 4, size=len(err_idx), dtype=np.uint8)) % 4

      quals = rng.integers(25, 41, size=read_len, dtype=np.uint8)
      if float(rng.random()) < 0.03:
        quals[:] = 10
      mapq = 5 if float(rng.random()) < 0.04 else 60

      read_base_chunks.append(seq)
      read_qual_chunks.append(quals)
      read_starts_list.append(start)
      read_mapq_list.append(mapq)
      read_locus_list.append(loc)
      total_bases += read_len
      read_offsets_list.append(total_bases)

    locus_read_offsets[loc + 1] = len(read_starts_list)

  return {
    "read_bases": np.concatenate(read_base_chunks),
    "read_quals": np.concatenate(read_qual_chunks),
    "read_offsets": np.array(read_offsets_list, dtype=np.int64),
    "read_starts": np.array(read_starts_list, dtype=np.int64),
    "read_mapq": np.array(read_mapq_list, dtype=np.uint8),
    "read_locus": np.array(read_locus_list, dtype=np.int32),
    "locus_read_offsets": locus_read_offsets,
    "var_pos": var_pos,
    "ref_bases": np.concatenate(ref_parts),
    "ref_offsets": ref_offsets,
    "alt_bases": np.concatenate(alt_parts),
    "alt_offsets": alt_offsets,
    "frame_offset": frame_offset,
  }


def run_isovar_parakeet(
  data: dict,
  *,
  min_mapq: int = 20,
  min_base_qual: int = 20,
  max_contigs: int = 8,
  max_flank: int = 120,
  min_coverage: int = 2,
  max_aa: int = 64,
) -> dict:
  """Run all three compiled Parakeet Isovar stages end-to-end."""
  allele_class, prefix_len, suffix_start, suffix_len = partition_allele_reads(
    data["read_bases"],
    data["read_quals"],
    data["read_offsets"],
    data["read_starts"],
    data["read_mapq"],
    data["read_locus"],
    data["var_pos"],
    data["ref_bases"],
    data["ref_offsets"],
    data["alt_bases"],
    data["alt_offsets"],
    min_mapq,
    min_base_qual,
  )
  n_contigs, c_pre, c_plen, c_suf, c_slen, c_sup = assemble_variant_sequences(
    data["read_bases"],
    data["read_offsets"],
    allele_class,
    prefix_len,
    suffix_start,
    suffix_len,
    data["locus_read_offsets"],
    max_contigs,
    max_flank,
    min_coverage,
  )
  peptides, peptide_len, mut_aa_idx, hit_stop = translate_variant_sequences(
    n_contigs,
    c_pre,
    c_plen,
    c_suf,
    c_slen,
    data["alt_bases"],
    data["alt_offsets"],
    data["ref_offsets"],
    data["frame_offset"],
    CODON_LUT,
    max_aa,
  )
  return {
    "allele_class": allele_class,
    "n_contigs": n_contigs,
    "contig_prefix": c_pre,
    "contig_prefix_len": c_plen,
    "contig_suffix": c_suf,
    "contig_suffix_len": c_slen,
    "contig_support": c_sup,
    "peptides": peptides,
    "peptide_len": peptide_len,
    "mut_aa_idx": mut_aa_idx,
    "hit_stop": hit_stop,
  }


def run_isovar_python(
  data: dict,
  *,
  min_mapq: int = 20,
  min_base_qual: int = 20,
  max_contigs: int = 8,
  max_flank: int = 120,
  min_coverage: int = 2,
  max_aa: int = 64,
) -> dict:
  """Pure-Python reference mirroring all three Isovar stages for verification & benchmarking."""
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

  n_contigs = np.zeros(n_loci, dtype=np.int32)
  supports = np.zeros((n_loci, max_contigs), dtype=np.int32)
  peps_str: list[list[str]] = []

  for loc in range(n_loci):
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


def main():
  data = make_synthetic_isovar_dataset(n_loci=64, reads_per_locus=30, read_len=75, seed=7)
  res = run_isovar_parakeet(data)
  n_alt = int(np.sum(res["allele_class"] == CLASS_ALT))
  n_ref = int(np.sum(res["allele_class"] == CLASS_REF))
  loci_with_seq = int(np.sum(res["n_contigs"] > 0))
  multi_isoform = int(np.sum(res["n_contigs"] > 1))
  top_pep = decode_peptide(res["peptides"][0, 0], int(res["peptide_len"][0, 0]))
  print(
    f"Isovar Parakeet: 64 loci, {n_alt} ALT / {n_ref} REF reads -> "
    f"{loci_with_seq}/64 assembled ({multi_isoform} multi-haplotype), "
    f"locus 0 top peptide ({int(res['contig_support'][0, 0])} reads): {top_pep}"
  )


if __name__ == "__main__":
  main()
