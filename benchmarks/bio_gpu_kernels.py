"""Hand-written CUDA C (CuPy RawKernel) reference baselines for irregular bio/genomics workloads.

Provides matched compiled-GPU comparators for workloads whose control flow,
bit-parallel word operations, open-addressed hash tables, or variable-length
contig assembly lack native PyTorch/JAX dense-tensor primitives:

- Myers 64-bit bit-parallel edit distance
- Affine-gap Gotoh global alignment scores
- FASTQ Q25 quality filtering + rolling canonical 21-mer extraction
- SSHash minimizer unitig extension + Spearfish delta-mapping
- RNA-seq rolling 21-mer equivalence-class construction + EM quantification
- OpenVax Isovar read partitioning, contig assembly, and peptide translation
"""

from __future__ import annotations

import numpy as np

_MYERS_SRC = r"""
extern "C" __global__ void myers_batch(
    const unsigned char* __restrict__ pats,
    const unsigned char* __restrict__ txts,
    long long* __restrict__ out,
    int n, int m) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const unsigned char* p = pats + (long long)idx * m;
  const unsigned char* t = txts + (long long)idx * m;
  const int nwords = (m + 63) / 64;
  unsigned long long peq[4][8];
  unsigned long long pv[8];
  unsigned long long mv[8];
  for (int c = 0; c < 4; ++c) {
    for (int w = 0; w < nwords; ++w) peq[c][w] = 0ULL;
  }
  for (int i = 0; i < m; ++i) {
    unsigned char ch = p[i];
    int code = (ch == 'A') ? 0 : ((ch == 'C') ? 1 : ((ch == 'G') ? 2 : 3));
    peq[code][i >> 6] |= (1ULL << (i & 63));
  }
  for (int w = 0; w < nwords; ++w) {
    pv[w] = ~0ULL;
    mv[w] = 0ULL;
  }
  unsigned long long last_bit = 1ULL << ((m - 1) & 63);
  long long score = m;
  for (int j = 0; j < m; ++j) {
    unsigned char ch = t[j];
    int code = (ch == 'A') ? 0 : ((ch == 'C') ? 1 : ((ch == 'G') ? 2 : 3));
    unsigned long long eq_carry = 0ULL;
    unsigned long long pcarry = 1ULL;
    unsigned long long mcarry = 0ULL;
    for (int w = 0; w < nwords; ++w) {
      unsigned long long eq = peq[code][w];
      unsigned long long xv = eq | mv[w];
      unsigned long long eq_m = eq | mcarry;
      unsigned long long a = eq_m & pv[w];
      unsigned long long s1 = a + pv[w];
      unsigned long long c1 = (s1 < a) ? 1ULL : 0ULL;
      unsigned long long s2 = s1 + eq_carry;
      unsigned long long c2 = (s2 < s1) ? 1ULL : 0ULL;
      eq_carry = c1 | c2;
      unsigned long long xh = (s2 ^ pv[w]) | eq_m;
      unsigned long long ph = mv[w] | ~(xh | pv[w]);
      unsigned long long mh = pv[w] & xh;
      if (w == nwords - 1) {
        if (ph & last_bit) score += 1;
        else if (mh & last_bit) score -= 1;
      }
      unsigned long long ph_out = (ph >> 63) & 1ULL;
      unsigned long long mh_out = (mh >> 63) & 1ULL;
      ph = (ph << 1) | pcarry;
      mh = (mh << 1) | mcarry;
      pv[w] = mh | ~(xv | ph);
      mv[w] = ph & xv;
      pcarry = ph_out;
      mcarry = mh_out;
    }
  }
  out[idx] = score;
}
"""

_GOTOH_SRC = r"""
extern "C" __global__ void gotoh_batch(
    const unsigned char* __restrict__ a_arr,
    const unsigned char* __restrict__ b_arr,
    int* __restrict__ out,
    int n, int L) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const unsigned char* a = a_arr + (long long)idx * L;
  const unsigned char* b = b_arr + (long long)idx * L;
  const int NEG_INF = -1000000000;
  int M_prev[257], M_curr[257];
  int Ix_prev[257], Ix_curr[257];
  int Iy_prev[257], Iy_curr[257];
  M_prev[0] = 0;
  Ix_prev[0] = NEG_INF;
  Iy_prev[0] = NEG_INF;
  for (int j = 1; j <= L; ++j) {
    M_prev[j] = NEG_INF;
    Ix_prev[j] = NEG_INF;
    Iy_prev[j] = -4 - j;
  }
  for (int i = 1; i <= L; ++i) {
    unsigned char ai = a[i - 1];
    M_curr[0] = NEG_INF;
    Ix_curr[0] = -4 - i;
    Iy_curr[0] = NEG_INF;
    for (int j = 1; j <= L; ++j) {
      int sub = (ai == b[j - 1]) ? 2 : -1;
      int pm = M_prev[j - 1];
      if (Ix_prev[j - 1] > pm) pm = Ix_prev[j - 1];
      if (Iy_prev[j - 1] > pm) pm = Iy_prev[j - 1];
      M_curr[j] = pm + sub;
      int ox = M_prev[j] - 5;
      int ex = Ix_prev[j] - 1;
      Ix_curr[j] = (ox > ex) ? ox : ex;
      int oy = M_curr[j - 1] - 5;
      int ey = Iy_curr[j - 1] - 1;
      Iy_curr[j] = (oy > ey) ? oy : ey;
    }
    for (int j = 0; j <= L; ++j) {
      M_prev[j] = M_curr[j];
      Ix_prev[j] = Ix_curr[j];
      Iy_prev[j] = Iy_curr[j];
    }
  }
  int best = M_prev[L];
  if (Ix_prev[L] > best) best = Ix_prev[L];
  if (Iy_prev[L] > best) best = Iy_prev[L];
  out[idx] = best;
}
"""

_FASTQ_SRC = r"""
extern "C" __global__ void fastq_count_kmers(
    const long long* __restrict__ r_offs,
    const unsigned char* __restrict__ q_vals,
    long long* __restrict__ counts,
    int n, double min_q, int k) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  long long lo = r_offs[i];
  long long hi = r_offs[i + 1];
  long long L = hi - lo;
  if (L < k) {
    counts[i] = 0;
    return;
  }
  long long qsum = 0;
  for (long long p = lo; p < hi; ++p) qsum += q_vals[p];
  counts[i] = ((double)qsum >= min_q * (double)L) ? (L - k + 1) : 0;
}

extern "C" __global__ void fastq_extract_kmers(
    const unsigned char* __restrict__ r_vals,
    const long long* __restrict__ r_offs,
    const long long* __restrict__ counts,
    const long long* __restrict__ out_offs,
    unsigned long long* __restrict__ kmers,
    int n, int k) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  long long cnt = counts[i];
  if (cnt <= 0) return;
  long long lo = r_offs[i];
  long long L = cnt + k - 1;
  long long out_p = out_offs[i];
  unsigned long long mask = (1ULL << (2 * k)) - 1ULL;
  unsigned int shift_rc = 2U * (unsigned int)(k - 1);
  unsigned long long fwd = 0ULL;
  unsigned long long rev = 0ULL;
  for (long long p = 0; p < k - 1; ++p) {
    unsigned char ch = r_vals[lo + p];
    unsigned long long b = (ch == 'A') ? 0ULL : ((ch == 'C') ? 1ULL : ((ch == 'G') ? 2ULL : 3ULL));
    fwd = (fwd << 2) | b;
    rev = (rev >> 2) | ((3ULL - b) << shift_rc);
  }
  for (long long p = k - 1; p < L; ++p) {
    unsigned char ch = r_vals[lo + p];
    unsigned long long b = (ch == 'A') ? 0ULL : ((ch == 'C') ? 1ULL : ((ch == 'G') ? 2ULL : 3ULL));
    fwd = ((fwd << 2) | b) & mask;
    rev = (rev >> 2) | ((3ULL - b) << shift_rc);
    kmers[out_p++] = (fwd < rev) ? fwd : rev;
  }
}
"""

_PATRO_SRC = r"""
__device__ __forceinline__ unsigned long long splitmix64_dev(unsigned long long x) {
  unsigned long long h = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
  return h ^ (h >> 31);
}

__device__ __forceinline__ long long ht_get_i64(
    const long long* __restrict__ keys,
    const long long* __restrict__ vals,
    long long cap, long long empty_key, long long qk) {
  unsigned long long mask = (unsigned long long)(cap - 1);
  long long slot = (long long)(splitmix64_dev((unsigned long long)qk) & mask);
  for (long long step = 0; step < cap; ++step) {
    long long cur = keys[slot];
    if (cur == empty_key) return -1;
    if (cur == qk) return vals[slot];
    slot = (slot + 1) & (long long)mask;
  }
  return -1;
}

extern "C" __global__ void patro_unitig_map(
    const unsigned char* __restrict__ r_vals,
    const long long* __restrict__ r_offs,
    const unsigned char* __restrict__ u_vals,
    const long long* __restrict__ u_offs,
    const long long* __restrict__ p_tx,
    const long long* __restrict__ p_pos,
    const long long* __restrict__ p_offs,
    const long long* __restrict__ ht_keys,
    const long long* __restrict__ ht_vals,
    long long ht_cap, long long ht_empty,
    const long long* __restrict__ b_offs,
    const long long* __restrict__ b_uid,
    const long long* __restrict__ b_mpos,
    int n_reads, int n_tx, int k, int m, double delta_frac,
    long long* __restrict__ out_top,
    long long* __restrict__ out_scores,
    long long* __restrict__ out_counts,
    long long* __restrict__ out_ext,
    long long* __restrict__ out_probe,
    long long* __restrict__ out_matrix,
    long long* __restrict__ work_last_diag,
    long long* __restrict__ work_last_rpos) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_reads) return;
  long long r_lo = r_offs[i];
  long long rlen = r_offs[i + 1] - r_lo;
  long long* scores = out_matrix + (long long)i * n_tx;
  long long* last_diag = work_last_diag + (long long)i * n_tx;
  long long* last_rpos = work_last_rpos + (long long)i * n_tx;
  for (int t = 0; t < n_tx; ++t) {
    scores[t] = 0;
    last_diag[t] = -1000000000LL;
    last_rpos[t] = -1000000000LL;
  }
  unsigned long long mmask = (1ULL << (2 * m)) - 1ULL;
  long long n_ext = 0;
  long long n_probe = 0;
  long long rpos = 0;
  while (rpos <= rlen - k) {
    unsigned long long best_h = ~0ULL;
    int best_off = 0;
    unsigned long long mv = 0ULL;
    for (int j = 0; j < k; ++j) {
      mv = ((mv << 2) | (unsigned long long)r_vals[r_lo + rpos + j]) & mmask;
      if (j >= m - 1) {
        unsigned long long h = splitmix64_dev(mv);
        if (h < best_h) {
          best_h = h;
          best_off = j - (m - 1);
        }
      }
    }
    n_probe += 1;
    long long bid = ht_get_i64(ht_keys, ht_vals, ht_cap, ht_empty, (long long)best_h);
    if (bid < 0) {
      rpos += 1;
      continue;
    }
    long long matched_uid = -1;
    long long matched_upos = -1;
    for (long long bi = b_offs[bid]; bi < b_offs[bid + 1]; ++bi) {
      long long uid = b_uid[bi];
      long long u_start = u_offs[uid];
      long long u_len = u_offs[uid + 1] - u_start;
      long long upos = b_mpos[bi] - best_off;
      if (upos < 0 || upos + k > u_len) continue;
      bool ok = true;
      for (int t = 0; t < k; ++t) {
        if (r_vals[r_lo + rpos + t] != u_vals[u_start + upos + t]) {
          ok = false;
          break;
        }
      }
      if (ok) {
        matched_uid = uid;
        matched_upos = upos;
        break;
      }
    }
    if (matched_uid < 0) {
      rpos += 1;
      continue;
    }
    long long u_start = u_offs[matched_uid];
    long long u_len = u_offs[matched_uid + 1] - u_start;
    long long mem_len = k;
    while ((rpos + mem_len) < rlen && (matched_upos + mem_len) < u_len) {
      if (r_vals[r_lo + rpos + mem_len] == u_vals[u_start + matched_upos + mem_len]) {
        mem_len += 1;
        n_ext += 1;
      } else {
        break;
      }
    }
    for (long long pi = p_offs[matched_uid]; pi < p_offs[matched_uid + 1]; ++pi) {
      long long tid = p_tx[pi];
      long long diag = (p_pos[pi] + matched_upos) - rpos;
      if (last_rpos[tid] < -1000) {
        scores[tid] = mem_len;
      } else {
        long long diff = diag - last_diag[tid];
        if (diff < 0) diff = -diff;
        long long pen = (diff < 250) ? diff : 250;
        if (mem_len > pen) scores[tid] += mem_len - pen;
      }
      last_diag[tid] = diag;
      last_rpos[tid] = rpos + mem_len;
    }
    if ((rpos + mem_len) < rlen && (matched_upos + mem_len) < u_len) {
      rpos += mem_len + 1;
    } else {
      rpos += mem_len - k + ((mem_len == k) ? 2 : 1);
    }
  }
  long long top_t = 0;
  long long top_s = scores[0];
  for (int t = 1; t < n_tx; ++t) {
    if (scores[t] > top_s) {
      top_s = scores[t];
      top_t = t;
    }
  }
  long long cc = 0;
  if (top_s > 0) {
    long long min_keep = top_s - (long long)((double)top_s * delta_frac);
    for (int t = 0; t < n_tx; ++t) {
      if (scores[t] >= min_keep) cc += 1;
      else scores[t] = 0;
    }
  } else {
    top_t = -1;
  }
  out_top[i] = top_t;
  out_scores[i] = top_s;
  out_counts[i] = cc;
  out_ext[i] = n_ext;
  out_probe[i] = n_probe;
}
"""

_RNASEQ_EC_SRC = r"""
__device__ __forceinline__ long long ht_get_u64(
    const unsigned long long* __restrict__ keys,
    const long long* __restrict__ vals,
    long long cap, unsigned long long ek, unsigned long long qk) {
  unsigned long long mask = (unsigned long long)(cap - 1);
  unsigned long long z = qk;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31);
  long long slot = (long long)(z & mask);
  for (long long step = 0; step < cap; ++step) {
    unsigned long long cur = keys[slot];
    if (cur == ek) return -1;
    if (cur == qk) return vals[slot];
    slot = (slot + 1) & (long long)mask;
  }
  return -1;
}

extern "C" __global__ void rnaseq_rolling_ec(
    const unsigned char* __restrict__ reads,
    const unsigned long long* __restrict__ ht_k,
    const long long* __restrict__ ht_v,
    long long ht_cap, unsigned long long ht_ek,
    const long long* __restrict__ post_offs,
    const long long* __restrict__ post_tx,
    int n_reads, int read_len,
    long long* __restrict__ cand_tx,
    long long* __restrict__ cand_cnt,
    unsigned long long* __restrict__ eq_hash) {
  int r_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (r_idx >= n_reads) return;
  const int k = 21;
  const int max_c = 8;
  long long* c_row = cand_tx + (long long)r_idx * max_c;
  for (int i = 0; i < max_c; ++i) c_row[i] = -1;
  const unsigned char* row = reads + (long long)r_idx * read_len;
  unsigned long long mask = (1ULL << (2 * k)) - 1ULL;
  unsigned int shift_rc = 2U * (unsigned int)(k - 1);
  unsigned long long fwd = 0ULL;
  unsigned long long rev = 0ULL;
  int cur_len = 0;
  bool has_seed = false;
  for (int p = 0; p < k - 1; ++p) {
    unsigned char ch = row[p];
    unsigned long long b = (ch == 'A') ? 0ULL : ((ch == 'C') ? 1ULL : ((ch == 'G') ? 2ULL : 3ULL));
    fwd = (fwd << 2) | b;
    rev = (rev >> 2) | ((3ULL - b) << shift_rc);
  }
  for (int p = k - 1; p < read_len; ++p) {
    unsigned char ch = row[p];
    unsigned long long b = (ch == 'A') ? 0ULL : ((ch == 'C') ? 1ULL : ((ch == 'G') ? 2ULL : 3ULL));
    fwd = ((fwd << 2) | b) & mask;
    rev = (rev >> 2) | ((3ULL - b) << shift_rc);
    if (((p - (k - 1)) & 3) == 0) {
      unsigned long long ck = (fwd < rev) ? fwd : rev;
      long long kid = ht_get_u64(ht_k, ht_v, ht_cap, ht_ek, ck);
      if (kid >= 0) {
        long long lo = post_offs[kid];
        long long hi = post_offs[kid + 1];
        if (!has_seed) {
          for (long long pos = lo; pos < hi; ++pos) {
            if (cur_len < max_c) c_row[cur_len++] = post_tx[pos];
          }
          has_seed = true;
          if (cur_len == 1) break;
        } else {
          int new_len = 0;
          for (int ci = 0; ci < cur_len; ++ci) {
            long long tid = c_row[ci];
            bool found = false;
            for (long long pos = lo; pos < hi; ++pos) {
              if (post_tx[pos] == tid) {
                found = true;
                break;
              }
            }
            if (found) c_row[new_len++] = tid;
          }
          if (new_len > 0) {
            cur_len = new_len;
            if (cur_len == 1) break;
          }
        }
      }
    }
  }
  cand_cnt[r_idx] = cur_len;
  unsigned long long h = (unsigned long long)cur_len;
  for (int ci = 0; ci < cur_len; ++ci) {
    h = h * 1000003ULL + (unsigned long long)(c_row[ci] + 1);
  }
  eq_hash[r_idx] = h;
}

extern "C" __global__ void rnaseq_em_step(
    const long long* __restrict__ eq_rep,
    const double* __restrict__ eq_w,
    const long long* __restrict__ cand_tx,
    const long long* __restrict__ cand_cnt,
    const double* __restrict__ theta,
    double* __restrict__ nxt,
    int n_eq) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n_eq) return;
  long long r = eq_rep[c];
  long long cnt = cand_cnt[r];
  const long long* c_row = cand_tx + r * 8LL;
  double denom = 0.0;
  for (int ci = 0; ci < cnt; ++ci) denom += theta[c_row[ci]];
  if (denom > 0.0) {
    double inv_d = eq_w[c] / denom;
    for (int ci = 0; ci < cnt; ++ci) {
      long long t = c_row[ci];
      atomicAdd(&nxt[t], theta[t] * inv_d);
    }
  }
}
"""

_ISOVAR_SRC = r"""
extern "C" __global__ void isovar_partition(
    const unsigned char* __restrict__ read_bases,
    const unsigned char* __restrict__ read_quals,
    const long long* __restrict__ read_offsets,
    const long long* __restrict__ read_starts,
    const unsigned char* __restrict__ read_mapq,
    const long long* __restrict__ read_locus,
    const long long* __restrict__ var_pos,
    const unsigned char* __restrict__ ref_bases,
    const long long* __restrict__ ref_offsets,
    const unsigned char* __restrict__ alt_bases,
    const long long* __restrict__ alt_offsets,
    int n_reads, int min_mapq, int min_base_qual,
    signed char* __restrict__ allele_class,
    int* __restrict__ prefix_len,
    int* __restrict__ suffix_start,
    int* __restrict__ suffix_len) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_reads) return;
  allele_class[r] = -1;
  prefix_len[r] = 0;
  suffix_start[r] = 0;
  suffix_len[r] = 0;
  if ((int)read_mapq[r] < min_mapq) return;
  long long loc = read_locus[r];
  long long r0 = read_offsets[r];
  long long rlen = read_offsets[r + 1] - r0;
  long long p_len = var_pos[loc] - read_starts[r];
  if (p_len < 0 || p_len >= rlen) return;
  long long ref0 = ref_offsets[loc];
  long long ref_len = ref_offsets[loc + 1] - ref0;
  long long alt0 = alt_offsets[loc];
  long long alt_len = alt_offsets[loc + 1] - alt0;

  int alt_ok = 0;
  if (p_len + alt_len <= rlen) {
    alt_ok = 1;
    for (long long k = 0; k < alt_len; ++k) {
      if (read_bases[r0 + p_len + k] != alt_bases[alt0 + k] || (int)read_quals[r0 + p_len + k] < min_base_qual) {
        alt_ok = 0;
        break;
      }
    }
    if (alt_len == 0 && p_len < rlen && (int)read_quals[r0 + p_len] < min_base_qual) alt_ok = 0;
  }
  if (alt_ok == 1) {
    allele_class[r] = 1;
    prefix_len[r] = (int)p_len;
    long long s_start = p_len + alt_len;
    suffix_start[r] = (int)s_start;
    suffix_len[r] = (int)(rlen - s_start);
    return;
  }
  int ref_ok = 0;
  if (p_len + ref_len <= rlen) {
    ref_ok = 1;
    for (long long k = 0; k < ref_len; ++k) {
      if (read_bases[r0 + p_len + k] != ref_bases[ref0 + k] || (int)read_quals[r0 + p_len + k] < min_base_qual) {
        ref_ok = 0;
        break;
      }
    }
  }
  if (ref_ok == 1) {
    allele_class[r] = 0;
    prefix_len[r] = (int)p_len;
    long long s_start = p_len + ref_len;
    suffix_start[r] = (int)s_start;
    suffix_len[r] = (int)(rlen - s_start);
  } else {
    long long span = (ref_len > 0) ? ref_len : 1;
    if (p_len + span <= rlen) {
      int q_ok = 1;
      for (long long k = 0; k < span; ++k) {
        if ((int)read_quals[r0 + p_len + k] < min_base_qual) {
          q_ok = 0;
          break;
        }
      }
      if (q_ok == 1) {
        allele_class[r] = 2;
        prefix_len[r] = (int)p_len;
        long long s_start = p_len + span;
        suffix_start[r] = (int)s_start;
        suffix_len[r] = (int)(rlen - s_start);
      }
    }
  }
}

extern "C" __global__ void isovar_assemble_translate(
    const unsigned char* __restrict__ read_bases,
    const long long* __restrict__ read_offsets,
    const signed char* __restrict__ allele_class,
    const int* __restrict__ prefix_len,
    const int* __restrict__ suffix_start,
    const int* __restrict__ suffix_len,
    const long long* __restrict__ locus_read_offsets,
    const unsigned char* __restrict__ alt_bases,
    const long long* __restrict__ alt_offsets,
    const long long* __restrict__ frame_offset,
    const unsigned char* __restrict__ codon_lut,
    int n_loci, int max_contigs, int max_flank, int min_coverage, int max_aa,
    int* __restrict__ n_contigs,
    unsigned char* __restrict__ contig_prefix,
    int* __restrict__ contig_prefix_len,
    unsigned char* __restrict__ contig_suffix,
    int* __restrict__ contig_suffix_len,
    int* __restrict__ contig_support,
    unsigned char* __restrict__ peptides,
    int* __restrict__ peptide_len) {
  int loc = blockIdx.x * blockDim.x + threadIdx.x;
  if (loc >= n_loci) return;
  long long lo = locus_read_offsets[loc];
  long long hi = locus_read_offsets[loc + 1];
  int p_cov[8][120];
  int s_cov[8][120];
  for (int c = 0; c < max_contigs; ++c) {
    contig_prefix_len[loc * max_contigs + c] = 0;
    contig_suffix_len[loc * max_contigs + c] = 0;
    contig_support[loc * max_contigs + c] = 0;
    peptide_len[loc * max_contigs + c] = 0;
    for (int k = 0; k < max_flank; ++k) {
      p_cov[c][k] = 0;
      s_cov[c][k] = 0;
    }
  }
  int cnt = 0;
  unsigned char* cp_loc = contig_prefix + (long long)loc * max_contigs * max_flank;
  unsigned char* cs_loc = contig_suffix + (long long)loc * max_contigs * max_flank;
  int* cpl = contig_prefix_len + (long long)loc * max_contigs;
  int* csl = contig_suffix_len + (long long)loc * max_contigs;
  int* csup = contig_support + (long long)loc * max_contigs;

  for (long long r = lo; r < hi; ++r) {
    if (allele_class[r] != 1) continue;
    long long r0 = read_offsets[r];
    int plen = prefix_len[r];
    if (plen > max_flank) plen = max_flank;
    long long s0 = r0 + (long long)suffix_start[r];
    int slen = suffix_len[r];
    if (slen > max_flank) slen = max_flank;
    long long p_end = r0 + (long long)prefix_len[r];
    int best_c = -1;
    int best_sup = -1;
    for (int c = 0; c < cnt; ++c) {
      int ov_p = (plen < cpl[c]) ? plen : cpl[c];
      int ok = 1;
      for (int k = 0; k < ov_p; ++k) {
        if (read_bases[p_end - 1 - k] != cp_loc[c * max_flank + k]) { ok = 0; break; }
      }
      if (ok) {
        int ov_s = (slen < csl[c]) ? slen : csl[c];
        for (int k = 0; k < ov_s; ++k) {
          if (read_bases[s0 + k] != cs_loc[c * max_flank + k]) { ok = 0; break; }
        }
      }
      if (ok && csup[c] > best_sup) {
        best_sup = csup[c];
        best_c = c;
      }
    }
    if (best_c >= 0) {
      csup[best_c] += 1;
      int c_plen = cpl[best_c];
      for (int k = 0; k < plen; ++k) {
        if (k >= c_plen) cp_loc[best_c * max_flank + k] = read_bases[p_end - 1 - k];
        p_cov[best_c][k] += 1;
      }
      if (plen > c_plen) cpl[best_c] = plen;
      int c_slen = csl[best_c];
      for (int k = 0; k < slen; ++k) {
        if (k >= c_slen) cs_loc[best_c * max_flank + k] = read_bases[s0 + k];
        s_cov[best_c][k] += 1;
      }
      if (slen > c_slen) csl[best_c] = slen;
    } else if (cnt < max_contigs) {
      int c = cnt++;
      csup[c] = 1;
      cpl[c] = plen;
      csl[c] = slen;
      for (int k = 0; k < plen; ++k) { cp_loc[c * max_flank + k] = read_bases[p_end - 1 - k]; p_cov[c][k] = 1; }
      for (int k = 0; k < slen; ++k) { cs_loc[c * max_flank + k] = read_bases[s0 + k]; s_cov[c][k] = 1; }
    }
  }
  int merged = 1;
  while (merged) {
    merged = 0;
    for (int a = 0; a < cnt; ++a) {
      if (csup[a] == 0) continue;
      for (int b = a + 1; b < cnt; ++b) {
        if (csup[b] == 0) continue;
        int pa = cpl[a], pb = cpl[b];
        int ov_p = (pa < pb) ? pa : pb;
        int compat = 1;
        for (int k = 0; k < ov_p; ++k) {
          if (cp_loc[a * max_flank + k] != cp_loc[b * max_flank + k]) { compat = 0; break; }
        }
        if (compat) {
          int sa = csl[a], sb = csl[b];
          int ov_s = (sa < sb) ? sa : sb;
          for (int k = 0; k < ov_s; ++k) {
            if (cs_loc[a * max_flank + k] != cs_loc[b * max_flank + k]) { compat = 0; break; }
          }
        }
        if (compat) {
          csup[a] += csup[b];
          for (int k = 0; k < pb; ++k) {
            if (k >= pa) cp_loc[a * max_flank + k] = cp_loc[b * max_flank + k];
            p_cov[a][k] += p_cov[b][k];
          }
          if (pb > pa) cpl[a] = pb;
          int sa = csl[a], sb = csl[b];
          for (int k = 0; k < sb; ++k) {
            if (k >= sa) cs_loc[a * max_flank + k] = cs_loc[b * max_flank + k];
            s_cov[a][k] += s_cov[b][k];
          }
          if (sb > sa) csl[a] = sb;
          csup[b] = 0;
          merged = 1;
        }
      }
    }
  }
  int kept = 0;
  for (int c = 0; c < cnt; ++c) {
    if (csup[c] < min_coverage) continue;
    int tp = 0;
    while (tp < cpl[c] && p_cov[c][tp] >= min_coverage) tp++;
    int ts = 0;
    while (ts < csl[c] && s_cov[c][ts] >= min_coverage) ts++;
    if (kept != c) {
      csup[kept] = csup[c];
      cpl[kept] = tp;
      csl[kept] = ts;
      for (int k = 0; k < tp; ++k) cp_loc[kept * max_flank + k] = cp_loc[c * max_flank + k];
      for (int k = 0; k < ts; ++k) cs_loc[kept * max_flank + k] = cs_loc[c * max_flank + k];
    } else {
      cpl[kept] = tp;
      csl[kept] = ts;
    }
    kept++;
  }
  for (int i = 1; i < kept; ++i) {
    int key_sup = csup[i], key_plen = cpl[i], key_slen = csl[i];
    int key_tot = key_plen + key_slen;
    int j = i - 1;
    while (j >= 0) {
      int jsup = csup[j], jtot = cpl[j] + csl[j];
      if (jsup < key_sup || (jsup == key_sup && jtot < key_tot)) {
        csup[j + 1] = jsup;
        csup[j] = key_sup;
        int pa = cpl[j], pb = cpl[j + 1];
        int pmax = (pa > pb) ? pa : pb;
        for (int k = 0; k < pmax; ++k) {
          unsigned char tmp = cp_loc[j * max_flank + k];
          cp_loc[j * max_flank + k] = cp_loc[(j + 1) * max_flank + k];
          cp_loc[(j + 1) * max_flank + k] = tmp;
        }
        cpl[j + 1] = pa; cpl[j] = pb;
        int sa = csl[j], sb = csl[j + 1];
        int smax = (sa > sb) ? sa : sb;
        for (int k = 0; k < smax; ++k) {
          unsigned char tmp = cs_loc[j * max_flank + k];
          cs_loc[j * max_flank + k] = cs_loc[(j + 1) * max_flank + k];
          cs_loc[(j + 1) * max_flank + k] = tmp;
        }
        csl[j + 1] = sa; csl[j] = sb;
        j--;
      } else {
        break;
      }
    }
  }
  n_contigs[loc] = kept;
  long long alt0 = alt_offsets[loc];
  long long alt_len = alt_offsets[loc + 1] - alt0;
  long long phase = frame_offset[loc];
  unsigned char* pep_loc = peptides + (long long)loc * max_contigs * max_aa;
  int* plen_loc = peptide_len + (long long)loc * max_contigs;
  for (int c = 0; c < kept; ++c) {
    long long plen = cpl[c];
    long long slen = csl[c];
    long long rem = (plen - phase) % 3;
    if (rem < 0) rem += 3;
    long long usable_p = plen - rem;
    long long n_codons = (usable_p + alt_len + slen) / 3;
    if (n_codons > max_aa) n_codons = max_aa;
    int out_len = 0;
    for (long long aa_i = 0; aa_i < n_codons; ++aa_i) {
      long long base_pos = aa_i * 3;
      int code = 0;
      int valid = 1;
      for (int k = 0; k < 3; ++k) {
        long long pos = base_pos + k;
        int b;
        if (pos < usable_p) b = (int)cp_loc[c * max_flank + (usable_p - 1 - pos)];
        else if (pos < usable_p + alt_len) b = (int)alt_bases[alt0 + (pos - usable_p)];
        else b = (int)cs_loc[c * max_flank + (pos - usable_p - alt_len)];
        if (b >= 4) { valid = 0; break; }
        code = (code << 2) | b;
      }
      if (!valid) break;
      unsigned char aa = codon_lut[code];
      if (aa == 0) break;
      pep_loc[c * max_aa + out_len++] = aa;
    }
    plen_loc[c] = out_len;
  }
}
"""


def build_myers_cuda():
  import cupy as cp

  kern = cp.RawKernel(_MYERS_SRC, "myers_batch")

  def run(pats_gpu, txts_gpu):
    n, m = pats_gpu.shape
    out = cp.empty(n, dtype=cp.int64)
    grid = ((n + 127) // 128,)
    kern(grid, (128,), (pats_gpu, txts_gpu, out, np.int32(n), np.int32(m)))
    return out

  return run


def build_gotoh_cuda():
  import cupy as cp

  kern = cp.RawKernel(_GOTOH_SRC, "gotoh_batch")

  def run(a_gpu, b_gpu):
    n, length = a_gpu.shape
    out = cp.empty(n, dtype=cp.int32)
    grid = ((n + 127) // 128,)
    kern(grid, (128,), (a_gpu, b_gpu, out, np.int32(n), np.int32(length)))
    return out

  return run


def build_fastq_kmers_cuda():
  import cupy as cp

  cnt_kern = cp.RawKernel(_FASTQ_SRC, "fastq_count_kmers")
  ext_kern = cp.RawKernel(_FASTQ_SRC, "fastq_extract_kmers")

  def run(r_vals_gpu, r_offs_gpu, q_vals_gpu, min_q: float = 25.0, k: int = 21):
    n = int(r_offs_gpu.shape[0]) - 1
    counts = cp.empty(n, dtype=cp.int64)
    grid = ((n + 127) // 128,)
    cnt_kern(grid, (128,), (r_offs_gpu, q_vals_gpu, counts, np.int32(n), np.float64(min_q), np.int32(k)))
    out_offs = cp.zeros(n + 1, dtype=cp.int64)
    cp.cumsum(counts, out=out_offs[1:])
    tot = int(out_offs[-1].item())
    kmers = cp.empty(tot, dtype=cp.uint64)
    ext_kern(grid, (128,), (r_vals_gpu, r_offs_gpu, counts, out_offs, kmers, np.int32(n), np.int32(k)))
    return tot, int(cp.unique(kmers).size)

  return run


def build_patro_cuda(idx):
  import cupy as cp

  kern = cp.RawKernel(_PATRO_SRC, "patro_unitig_map")
  u_vals = cp.asarray(idx["u_vals"], dtype=cp.uint8)
  u_offs = cp.asarray(idx["u_offs"], dtype=cp.int64)
  p_tx = cp.asarray(idx["p_tx"], dtype=cp.int64)
  p_pos = cp.asarray(idx["p_pos"], dtype=cp.int64)
  p_offs = cp.asarray(idx["p_offs"], dtype=cp.int64)
  ht = idx["min_table"]
  ht_keys = cp.asarray(ht.keys, dtype=cp.int64)
  ht_vals = cp.asarray(ht.values, dtype=cp.int64)
  ht_cap = np.int64(len(ht.keys))
  ht_empty = np.int64(ht.empty_key)
  b_offs = cp.asarray(idx["b_offs"], dtype=cp.int64)
  b_uid = cp.asarray(idx["b_uid"], dtype=cp.int64)
  b_mpos = cp.asarray(idx["b_mpos"], dtype=cp.int64)
  n_tx = int(idx["n_tx"])

  def run(reads_rag):
    r_vals = cp.asarray(reads_rag.values, dtype=cp.uint8)
    r_offs = cp.asarray(reads_rag.offsets, dtype=cp.int64)
    n = int(r_offs.shape[0]) - 1
    out_top = cp.empty(n, dtype=cp.int64)
    out_scores = cp.empty(n, dtype=cp.int64)
    out_counts = cp.empty(n, dtype=cp.int64)
    out_ext = cp.empty(n, dtype=cp.int64)
    out_probe = cp.empty(n, dtype=cp.int64)
    out_mat = cp.empty((n, n_tx), dtype=cp.int64)
    w_diag = cp.empty((n, n_tx), dtype=cp.int64)
    w_rpos = cp.empty((n, n_tx), dtype=cp.int64)
    grid = ((n + 127) // 128,)
    kern(
      grid,
      (128,),
      (
        r_vals,
        r_offs,
        u_vals,
        u_offs,
        p_tx,
        p_pos,
        p_offs,
        ht_keys,
        ht_vals,
        ht_cap,
        ht_empty,
        b_offs,
        b_uid,
        b_mpos,
        np.int32(n),
        np.int32(n_tx),
        np.int32(15),
        np.int32(9),
        np.float64(0.015),
        out_top,
        out_scores,
        out_counts,
        out_ext,
        out_probe,
        out_mat,
        w_diag,
        w_rpos,
      ),
    )
    return (
      out_top.get(),
      out_scores.get(),
      out_counts.get(),
      int(out_ext.sum().item()),
      int(out_probe.sum().item()),
      out_mat.get(),
    )

  return run


def build_rnaseq_em_cuda(kidx):
  import cupy as cp

  ec_kern = cp.RawKernel(_RNASEQ_EC_SRC, "rnaseq_rolling_ec")
  em_kern = cp.RawKernel(_RNASEQ_EC_SRC, "rnaseq_em_step")
  ht = kidx["ht"]
  ht_k = cp.asarray(ht.keys, dtype=cp.uint64)
  ht_v = cp.asarray(ht.values, dtype=cp.int64)
  ht_cap = np.int64(len(ht.keys))
  ht_ek = np.uint64(ht.empty_key)
  post_offs = cp.asarray(kidx["post_offs"], dtype=cp.int64)
  post_tx = cp.asarray(kidx["post_tx"], dtype=cp.int64)
  eff_lens = cp.asarray(kidx["eff_lens"], dtype=cp.float64)
  n_tx = int(kidx["n_tx"])

  def run(sr_reads):
    reads_g = cp.asarray(sr_reads, dtype=cp.uint8)
    n_reads, read_len = reads_g.shape
    cand_tx = cp.empty((n_reads, 8), dtype=cp.int64)
    cand_cnt = cp.empty(n_reads, dtype=cp.int64)
    eq_hash = cp.empty(n_reads, dtype=cp.uint64)
    grid = ((n_reads + 127) // 128,)
    ec_kern(
      grid,
      (128,),
      (
        reads_g,
        ht_k,
        ht_v,
        ht_cap,
        ht_ek,
        post_offs,
        post_tx,
        np.int32(n_reads),
        np.int32(read_len),
        cand_tx,
        cand_cnt,
        eq_hash,
      ),
    )
    mapped_rows = cp.nonzero(cand_cnt > 0)[0]
    order = cp.argsort(eq_hash[mapped_rows])
    s_rows = mapped_rows[order]
    s_hash = eq_hash[s_rows]
    m = int(s_rows.shape[0])
    if m == 0:
      return np.zeros(n_tx, dtype=np.float64)
    change = cp.empty(m, dtype=cp.bool_)
    change[0] = True
    if m > 1:
      change[1:] = s_hash[1:] != s_hash[:-1]
    starts = cp.nonzero(change)[0]
    ends = cp.concatenate((starts[1:], cp.array([m], dtype=cp.int64)))
    eq_rep = s_rows[starts]
    eq_w = (ends - starts).astype(cp.float64)
    n_eq = int(eq_rep.shape[0])
    alpha = cp.full(n_tx, float(m) / float(n_tx), dtype=cp.float64)
    em_grid = ((n_eq + 127) // 128,)
    for _ in range(50):
      theta = alpha / eff_lens
      nxt = cp.zeros(n_tx, dtype=cp.float64)
      em_kern(em_grid, (128,), (eq_rep, eq_w, cand_tx, cand_cnt, theta, nxt, np.int32(n_eq)))
      alpha = nxt
    return alpha.get()

  return run


def build_isovar_cuda(codon_lut):
  import cupy as cp

  part_kern = cp.RawKernel(_ISOVAR_SRC, "isovar_partition")
  asm_kern = cp.RawKernel(_ISOVAR_SRC, "isovar_assemble_translate")
  lut_g = cp.asarray(codon_lut, dtype=cp.uint8)

  def run(data):
    rb = cp.asarray(data["read_bases"], dtype=cp.uint8)
    rq = cp.asarray(data["read_quals"], dtype=cp.uint8)
    ro = cp.asarray(data["read_offsets"], dtype=cp.int64)
    rs = cp.asarray(data["read_starts"], dtype=cp.int64)
    rm = cp.asarray(data["read_mapq"], dtype=cp.uint8)
    rl = cp.asarray(data["read_locus"], dtype=cp.int64)
    vp = cp.asarray(data["var_pos"], dtype=cp.int64)
    ref_b = cp.asarray(data["ref_bases"], dtype=cp.uint8)
    ref_o = cp.asarray(data["ref_offsets"], dtype=cp.int64)
    alt_b = cp.asarray(data["alt_bases"], dtype=cp.uint8)
    alt_o = cp.asarray(data["alt_offsets"], dtype=cp.int64)
    lro = cp.asarray(data["locus_read_offsets"], dtype=cp.int64)
    fo = cp.asarray(data["frame_offset"], dtype=cp.int64)

    n_reads = int(rs.shape[0])
    n_loci = int(lro.shape[0]) - 1
    max_contigs, max_flank, min_cov, max_aa = 8, 120, 2, 64

    cls = cp.empty(n_reads, dtype=cp.int8)
    plen = cp.empty(n_reads, dtype=cp.int32)
    sstart = cp.empty(n_reads, dtype=cp.int32)
    slen = cp.empty(n_reads, dtype=cp.int32)
    part_kern(
      ((n_reads + 127) // 128,),
      (128,),
      (
        rb,
        rq,
        ro,
        rs,
        rm,
        rl,
        vp,
        ref_b,
        ref_o,
        alt_b,
        alt_o,
        np.int32(n_reads),
        np.int32(20),
        np.int32(20),
        cls,
        plen,
        sstart,
        slen,
      ),
    )
    n_contigs = cp.empty(n_loci, dtype=cp.int32)
    cp_buf = cp.empty((n_loci, max_contigs, max_flank), dtype=cp.uint8)
    cpl_buf = cp.empty((n_loci, max_contigs), dtype=cp.int32)
    cs_buf = cp.empty((n_loci, max_contigs, max_flank), dtype=cp.uint8)
    csl_buf = cp.empty((n_loci, max_contigs), dtype=cp.int32)
    csup_buf = cp.empty((n_loci, max_contigs), dtype=cp.int32)
    peps = cp.zeros((n_loci, max_contigs, max_aa), dtype=cp.uint8)
    peplen = cp.empty((n_loci, max_contigs), dtype=cp.int32)
    asm_kern(
      ((n_loci + 127) // 128,),
      (128,),
      (
        rb,
        ro,
        cls,
        plen,
        sstart,
        slen,
        lro,
        alt_b,
        alt_o,
        fo,
        lut_g,
        np.int32(n_loci),
        np.int32(max_contigs),
        np.int32(max_flank),
        np.int32(min_cov),
        np.int32(max_aa),
        n_contigs,
        cp_buf,
        cpl_buf,
        cs_buf,
        csl_buf,
        csup_buf,
        peps,
        peplen,
      ),
    )
    return {
      "allele_class": cls.get(),
      "n_contigs": n_contigs.get(),
      "contig_support": csup_buf.get(),
      "peptides": peps.get(),
      "peptide_len": peplen.get(),
    }

  return run
