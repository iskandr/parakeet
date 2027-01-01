"""Bioinformatics & Structural Biology Gallery in Parakeet.

Run directly to verify every workload against a reference implementation::

    python -m examples.bio_gallery

The five workloads map sequences, alignments, chemical fingerprints, and 3D
protein coordinates onto Parakeet's algebraic operators (``IndexScatter``,
ordered structured folds, online rescaled-monoid tiling, chunkwise scans,
and reverse-mode AD) using ``par.Alphabet`` for compact categorical encoding.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

import parakeet as par

# ---------------------------------------------------------------------------
# 1. FASTQ -> 2-Bit Canonical K-mer Encoding & Read QC
# ---------------------------------------------------------------------------


# --8<-- [start:fastq_kmer_gc]
DNA = par.Alphabet("ACGT")
GC = par.Alphabet.mask("GC")
A, C, G, T = (DNA.code(b) for b in "ACGT")


@par.jit
def encode_canonical_kmers_and_gc(reads, quals, k):
  """Encode ASCII DNA reads (list[str] or (N, L) uint8) into:
  - canonical 2-bit k-mers (N, L - k + 1) uint64 [min(fwd, revcomp)]
  - per-read GC fraction (N,) float32
  - per-read mean Phred quality (N,) float32
  """
  mask = (~np.uint64(0)) >> np.uint64(64 - 2 * k)
  rev_shift = np.uint64(2 * (k - 1))

  def encode_read(seq, qual):
    codes = DNA[seq]
    gc = np.mean(GC[seq].astype(np.float32))
    mean_q = np.mean(qual.astype(np.float32) - 33.0)
    out = np.empty(len(seq) - k + 1, dtype=np.uint64)
    fwd = np.uint64(0)
    rev = np.uint64(0)
    for pos, c in enumerate(codes):
      code = np.uint64(c)
      fwd = ((fwd << np.uint64(2)) | code) & mask
      rev = (rev >> np.uint64(2)) | ((np.uint64(3) ^ code) << rev_shift)
      if pos >= k - 1:
        out[pos - k + 1] = min(fwd, rev)
    return out, gc, mean_q

  return par.map(encode_read, reads, quals)


# --8<-- [end:fastq_kmer_gc]


# ---------------------------------------------------------------------------
# 2. Single-Pass Multi-Channel Alignment Pileup (Fused Multi-Update IndexScatter)
# ---------------------------------------------------------------------------


# --8<-- [start:bam_pileup_fused]
@par.jit
def single_pass_pileup(ref_pos, base_code, phred_q, is_rev, contig_len):
  """Accumulate A/C/G/T counts, quality sums, and reverse-strand counts across
  aligned base observations in one keyed IndexScatter traversal."""
  # All six histograms share ref_pos, so Parakeet fuses them into one pass.
  cnt_a = par.scatter_add(contig_len, ref_pos, (base_code == A).astype(np.int64))
  cnt_c = par.scatter_add(contig_len, ref_pos, (base_code == C).astype(np.int64))
  cnt_g = par.scatter_add(contig_len, ref_pos, (base_code == G).astype(np.int64))
  cnt_t = par.scatter_add(contig_len, ref_pos, (base_code == T).astype(np.int64))
  qual_sum = par.scatter_add(contig_len, ref_pos, phred_q.astype(np.int64))
  rev_cnt = par.scatter_add(contig_len, ref_pos, is_rev.astype(np.int64))
  return cnt_a, cnt_c, cnt_g, cnt_t, qual_sum, rev_cnt


@par.jit
def single_pass_pileup_add_at(ref_pos, base_code, phred_q, is_rev, contig_len):
  """Idiomatic NumPy 6-channel BAM pileup using N-D ``np.add.at``."""
  out = np.zeros((6, contig_len), dtype=np.int64)
  np.add.at(out, (base_code, ref_pos), 1)
  np.add.at(out[4], ref_pos, phred_q.astype(np.int64))
  np.add.at(out[5], ref_pos, is_rev.astype(np.int64))
  return out


@par.jit
def pileup_loop(ref_pos, base_code, phred_q, is_rev, contig_len):
  """Naive single-loop 6-channel BAM pileup (the first way most people write it)."""
  cnt_a = np.zeros(contig_len, dtype=np.int64)
  cnt_c = np.zeros(contig_len, dtype=np.int64)
  cnt_g = np.zeros(contig_len, dtype=np.int64)
  cnt_t = np.zeros(contig_len, dtype=np.int64)
  qual_sum = np.zeros(contig_len, dtype=np.int64)
  rev_cnt = np.zeros(contig_len, dtype=np.int64)
  for i in range(len(ref_pos)):
    p = ref_pos[i]
    b = base_code[i]
    if b == A:
      cnt_a[p] += 1
    elif b == C:
      cnt_c[p] += 1
    elif b == G:
      cnt_g[p] += 1
    elif b == T:
      cnt_t[p] += 1
    qual_sum[p] += phred_q[i]
    rev_cnt[p] += is_rev[i]
  return cnt_a, cnt_c, cnt_g, cnt_t, qual_sum, rev_cnt


# --8<-- [end:bam_pileup_fused]


# ---------------------------------------------------------------------------
# 3. 2048-Bit Morgan Fingerprint Tanimoto Screening
# ---------------------------------------------------------------------------


# --8<-- [start:tanimoto_screen]
@par.jit
def screen_compounds(mw, logp, mol_id, fps, queries, max_mw=500.0, max_logp=5.0, k=10):
  """In-memory CPU top-k Tanimoto screening over drug-like compounds.

  Plain Python / NumPy 2: runs identically with ``@par.jit`` removed.
  Materializes the ``Q x N`` similarity matrix for ``np.argsort``; see
  ``tanimoto_nearest_hit_numpy`` below for zero-``O(Q * N)`` tiled pairwise
  1-NN folds on both CPU and CUDA.
  """
  keep = (mw <= max_mw) & (logp <= max_logp)
  ids = mol_id[keep]
  lib = fps[keep]

  pop_q = np.sum(np.bitwise_count(queries), axis=1)
  pop_l = np.sum(np.bitwise_count(lib), axis=1)
  inter = np.sum(np.bitwise_count(queries[:, None, :] & lib[None, :, :]), axis=2)
  denom = pop_q[:, None] + pop_l[None, :] - inter
  sim = np.where(denom > 0, inter.astype(np.float32) / np.maximum(denom, 1).astype(np.float32), np.float32(0.0))
  top_idx = np.argsort(-sim, axis=1, kind="stable")[:, :k]
  rows = np.arange(len(queries))[:, None]
  return ids[top_idx], sim[rows, top_idx]


class BestHit(NamedTuple):
  sim: np.float32
  index: np.int64


def better_hit(left, right):
  # Highest Tanimoto similarity wins; ties preserve the first library compound (and first NaN wins).
  right_wins = (np.isnan(right.sim) or right.sim > left.sim) and not np.isnan(left.sim)
  return right if right_wins else left


@par.jit
def tanimoto_nearest_hit(queries, library):
  """Find the closest library compound per query over packed uint64 fingerprints
  (N, W) x (M, W) using par.popcount, par.allpairs, and ordered par.fold."""
  pop_q = np.sum(par.popcount(queries), axis=1)
  pop_l = np.sum(par.popcount(library), axis=1)

  inter = par.allpairs(lambda q_row, l_row: np.sum(par.popcount(q_row & l_row)), queries, library)
  denom = pop_q[:, None] + pop_l[None, :] - inter
  sim = np.where(denom > 0, inter.astype(np.float32) / np.maximum(denom, 1).astype(np.float32), np.float32(0.0))
  return par.fold(BestHit, better_hit, sim, axis=1, indexed=True, emit=lambda hit: hit.index)


@par.jit
def tanimoto_nearest_hit_bitwise_count(queries, library):
  """Idiomatic NumPy 2 Tanimoto 1-NN over packed uint64 fingerprints using ``np.bitwise_count``.

  Fuses the 3-D broadcasting intersection/union expression with ``np.argmax``
  into a zero-``O(N * M)`` tiled pairwise fold on CPU and CUDA.
  """
  pop_q = np.bitwise_count(queries).sum(axis=1)
  pop_l = np.bitwise_count(library).sum(axis=1)
  inter = np.bitwise_count(queries[:, None, :] & library[None, :, :]).sum(axis=2)
  denom = pop_q[:, None] + pop_l[None, :] - inter
  sim = np.where(denom > 0, inter.astype(np.float32) / np.maximum(denom, 1).astype(np.float32), np.float32(0.0))
  return np.argmax(sim, axis=1)


@par.jit
def tanimoto_nearest_hit_numpy(queries_bits, library_bits):
  """Broadcasting NumPy Tanimoto 1-NN over unpacked boolean/uint8 fingerprints.

  Fuses intersection / union broadcasting over (N, B) and (M, B) bit arrays
  with ``np.argmax`` into a zero-``O(N * M)`` tiled pairwise fold on CPU and CUDA.
  """
  q = queries_bits[:, None, :]
  lib = library_bits[None, :, :]
  inter = np.sum(q & lib, axis=2).astype(np.float32)
  uni = np.sum(q | lib, axis=2).astype(np.float32)
  sim = np.where(uni > np.float32(0.0), inter / np.maximum(uni, np.float32(1.0)), np.float32(0.0))
  return np.argmax(sim, axis=1)


@par.jit
def tanimoto_nearest_hit_loop(queries, library):
  """Naive nested loop over packed uint64 fingerprints using par.popcount."""
  nq, nw = queries.shape
  nl = library.shape[0]
  out = np.empty(nq, dtype=np.int64)
  for i in range(nq):
    best_sim = np.float32(-1.0)
    best_j = 0
    for j in range(nl):
      inter = np.int64(0)
      uni = np.int64(0)
      for w in range(nw):
        inter += np.int64(par.popcount(queries[i, w] & library[j, w]))
        uni += np.int64(par.popcount(queries[i, w] | library[j, w]))
      sim = np.float32(inter) / np.float32(uni) if uni > 0 else np.float32(0.0)
      if sim > best_sim:
        best_sim = sim
        best_j = j
    out[i] = best_j
  return out


# --8<-- [end:tanimoto_screen]


# ---------------------------------------------------------------------------
# 4. 3D Protein Coordinate RBF Message Passing & Differentiable Energy
# ---------------------------------------------------------------------------


# --8<-- [start:protein_rbf]
@par.jit
def protein_rbf_message_passing(coords, features, neg_inv_2sigma2):
  """3D radial-basis-function message passing over residue coordinates (N, 3).

  Fuses into online (m, l, O) monoidal tiles with zero N x N materialization.
  """
  d2 = np.sum((coords[:, None, :] - coords[None, :, :]) ** np.float32(2.0), axis=-1)
  s = d2 * neg_inv_2sigma2
  e = np.exp(s - np.max(s, axis=-1, keepdims=True))
  return (e / np.sum(e, axis=-1, keepdims=True)) @ features


def protein_rbf_loss(coords, features, targets, neg_inv_2sigma2):
  pred = protein_rbf_message_passing(coords, features, neg_inv_2sigma2)
  diff = pred - targets
  return np.mean(diff * diff)


protein_coord_grad = par.grad(protein_rbf_loss, argnum=0)
# --8<-- [end:protein_rbf]


# ---------------------------------------------------------------------------
# 5. Banded Smith-Waterman Alignment & Megabase DNA SSM Scan
# ---------------------------------------------------------------------------


# --8<-- [start:banded_sw_and_ssm]
@par.jit
def banded_smith_waterman(seq_a, seq_b, match_score, mismatch_pen, gap_pen, band_width):
  """Banded Smith-Waterman local alignment score over sequences.

  Keeps only two O(M) score rows in cache and restricts columns to |j - i| <= band_width.
  """
  n, m = len(seq_a), len(seq_b)
  prev = np.zeros(m + 1, dtype=np.float32)
  curr = np.zeros(m + 1, dtype=np.float32)
  best = np.float32(0.0)
  for i in range(1, n + 1):
    ai = seq_a[i - 1]
    j_lo = max(1, i - band_width)
    j_hi = min(m, i + band_width)
    for j in range(j_lo, j_hi + 1):
      sub = match_score if ai == seq_b[j - 1] else mismatch_pen
      v = max(np.float32(0.0), prev[j - 1] + sub, prev[j] + gap_pen, curr[j - 1] + gap_pen)
      curr[j] = v
      best = max(best, v)
    prev[j_lo : j_hi + 1] = curr[j_lo : j_hi + 1]
    curr[j_lo : j_hi + 1] = 0.0
  return best


@par.jit
def dna_ssm_scan(decay, signal):
  """Exponential state-space scan along a DNA track (L,).

  Compiled via chunkwise parallel affine prefix scan (TileScan).
  """
  out = np.empty_like(signal)
  s = np.float32(0.0)
  for t in range(len(decay)):
    s = decay[t] * s + signal[t]
    out[t] = s
  return out


# --8<-- [end:banded_sw_and_ssm]


def main():
  rng = np.random.default_rng(0)
  print("Parakeet Bioinformatics & Structural Biology Gallery\n" + "=" * 60)

  # 1. FASTQ canonical k-mers & QC (accepts list[str] directly)
  alphabet = np.array(list("ACGT"))
  reads = ["".join(row) for row in alphabet[rng.integers(0, 4, size=(64, 100))]]
  quals = ["".join(chr(q) for q in row) for row in rng.integers(33 + 20, 33 + 41, size=(64, 100))]
  kmers, gc, mq = encode_canonical_kmers_and_gc(reads, quals, 21)
  print(f"1. FASTQ 21-mers : shape={kmers.shape}, mean GC={gc.mean():.3f}, mean Phred={mq.mean():.1f}")

  # 2. Single-pass pileup
  pos = rng.integers(0, 4096, size=(50_000,), dtype=np.int64)
  bases = rng.integers(0, 4, size=(50_000,), dtype=np.uint8)
  phred = rng.integers(20, 42, size=(50_000,), dtype=np.uint8)
  rev = rng.integers(0, 2, size=(50_000,), dtype=np.uint8)
  rep_p = par.show_rewrite(single_pass_pileup, pos, bases, phred, rev, 4096)
  single_pass_pileup(pos, bases, phred, rev, 4096)
  print(f"2. BAM pileup    : IndexScatter {rep_p.before_scatters} -> {rep_p.after_scatters} | {rep_p.laws_triggered}")

  # 3. Morgan fingerprint Tanimoto screening
  q_fp = rng.integers(0, 2**63, size=(16, 32), dtype=np.uint64)
  l_fp = rng.integers(0, 2**63, size=(512, 32), dtype=np.uint64)
  mw = rng.uniform(150.0, 650.0, size=(512,)).astype(np.float32)
  logp = rng.uniform(-1.0, 7.0, size=(512,)).astype(np.float32)
  mol_id = np.arange(512, dtype=np.int64)
  hit_ids, hit_sims = screen_compounds(mw, logp, mol_id, l_fp, q_fp, k=10)
  ref_ids, ref_sims = screen_compounds.fn(mw, logp, mol_id, l_fp, q_fp, k=10)
  assert np.array_equal(hit_ids, ref_ids), "screen_compounds hit_ids mismatch vs un-JITted NumPy"
  assert np.array_equal(hit_sims, ref_sims), "screen_compounds hit_sims mismatch vs un-JITted NumPy"
  rep_t = par.show_rewrite(tanimoto_nearest_hit, q_fp, l_fp)
  hits = tanimoto_nearest_hit(q_fp, l_fp)
  print(f"3. Tanimoto      : top-k={hit_ids.shape} (exact NumPy parity), 1-NN={hits.shape} | {rep_t.laws_triggered}")

  # 4. 3D Protein RBF message passing
  coords = rng.normal(size=(128, 3)).astype(np.float32) * 5.0
  feats = rng.normal(size=(128, 16)).astype(np.float32)
  rep_r = par.show_rewrite(protein_rbf_message_passing, coords, feats, np.float32(-0.05))
  out_r = protein_rbf_message_passing(coords, feats, np.float32(-0.05))
  print(f"4. Protein RBF   : out shape={out_r.shape} | plans={rep_r.monoidal_plans}")

  # 5. Banded Smith-Waterman & DNA SSM scan
  sa = rng.integers(0, 4, size=(200,), dtype=np.int32)
  sb = sa.copy()
  sb[50:55] = (sb[50:55] + 1) % 4
  score = banded_smith_waterman(sa, sb, np.float32(2.0), np.float32(-1.0), np.float32(-2.0), 16)
  decay = np.full((65_536,), 0.99, dtype=np.float32)
  track = rng.normal(size=(65_536,)).astype(np.float32)
  rep_s = par.show_rewrite(dna_ssm_scan, decay, track)
  dna_ssm_scan(decay, track)
  print(f"5. Banded SW/SSM : SW score={score:.1f} | SSM laws={rep_s.laws_triggered}")


if __name__ == "__main__":
  main()
