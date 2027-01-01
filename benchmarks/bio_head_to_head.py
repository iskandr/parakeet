"""Reproducible head-to-head bioinformatics benchmarks: Parakeet vs C/C++/Cython bio libraries.

Compares Parakeet (serial ``c`` and ``multicore``) against installed specialist
bioinformatics libraries (``edlib``, ``biopython`` C PairwiseAligner, ``biotite``,
``rdkit``, ``scipy``, and ``numpy``), verifying exact output agreement before
timing and reporting replicate medians, IQR, and speedups.

Saves raw JSON measurements to ``--json <path>`` and optionally renders an SVG
chart to ``--svg <path>``.

Run:
    python benchmarks/bio_head_to_head.py --json docs/assets/bio-benchmarks-m1pro.json --svg docs/assets/bench-bio-m1pro.svg
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import time

import numpy as np

import parakeet as par
from benchmarks import bio_inputs as inputs
from benchmarks.harness import parakeet_only_mode, time_first_call
from examples.bio_algorithms import (
  batched_kabsch_rmsd,
  batched_kabsch_rmsd_comp,
  edit_distance_dp,
  gotoh_global_align,
  gotoh_score_naive,
  myers_edit_distance,
)
from examples.bio_extended import (
  build_kmer_tx_index,
  contact_map_cell_list,
  contact_map_comp,
  contact_map_filter_pairs,
  dihedral_backbone_comp,
  dihedral_backbone_numpy,
  dihedral_backbone_par,
  fastq_kmers_comp,
  fastq_kmers_rolling,
  make_rnaseq_dataset,
  rnaseq_quant_kmer_em,
  rnaseq_quant_kmer_em_rolling,
)
from examples.bio_gallery import (
  single_pass_pileup,
  single_pass_pileup_add_at,
  tanimoto_nearest_hit,
  tanimoto_nearest_hit_bitwise_count,
)
from examples.patro_longread_rna import (
  build_unitig_sshash_index,
  load_fasta,
  make_synthetic_isoforms,
  simulate_long_reads,
  stream_map_long_reads,
)


@par.jit
def _batched_myers(pats, txts):
  n = pats.shape[0]
  out = np.empty(n, dtype=np.int64)

  def _one(i):
    out[i] = myers_edit_distance(pats[i], txts[i])

  par.parfor(_one, n)
  return out


@par.jit
def _batched_edit_dp(pats, txts):
  n = pats.shape[0]
  out = np.empty(n, dtype=np.int64)

  def _one(i):
    out[i] = edit_distance_dp(pats[i], txts[i])

  par.parfor(_one, n)
  return out


@par.jit
def _batched_gotoh_scores(seqs_a, seqs_b, match_s=2, mismatch_s=-1, gap_open=-4, gap_ext=-1):
  """3-state affine-gap Gotoh global alignment with full traceback (CPU & CUDA).

  Uses pre-allocated batched rolling DP rows and a compact 1-byte-per-cell packed
  traceback table (2 bits each for M, Ix, Iy predecessor states) so the exact same
  code compiles and runs in parallel on both multicore CPU and CUDA GPU.
  """
  b = seqs_a.shape[0]
  n = seqs_a.shape[1]
  m = seqs_b.shape[1]
  neg_inf = np.int32(-1_000_000_000)
  scores = np.empty(b, dtype=np.int32)
  tb = np.zeros((b, n + 1, m + 1), dtype=np.uint8)
  M_row = np.full((b, 2, m + 1), neg_inf, dtype=np.int32)
  Ix_row = np.full((b, 2, m + 1), neg_inf, dtype=np.int32)
  Iy_row = np.full((b, 2, m + 1), neg_inf, dtype=np.int32)
  cigar_ops = np.zeros((b, n + m), dtype=np.uint8)
  cigar_lens = np.zeros((b, n + m), dtype=np.int32)
  cigar_counts = np.zeros(b, dtype=np.int32)

  def _one(k):
    M_row[k, 0, 0] = np.int32(0)
    for j in range(1, m + 1):
      Iy_row[k, 0, j] = np.int32(gap_open + j * gap_ext)
      tb[k, 0, j] = np.uint8(0 if j == 1 else (2 << 4))
    for i in range(1, n + 1):
      cur = i & 1
      prv = 1 - cur
      ai = seqs_a[k, i - 1]
      M_row[k, cur, 0] = neg_inf
      Ix_row[k, cur, 0] = np.int32(gap_open + i * gap_ext)
      Iy_row[k, cur, 0] = neg_inf
      tb[k, i, 0] = np.uint8(0 if i == 1 else (1 << 2))
      for j in range(1, m + 1):
        # Ix (gap in seq_b, advance i)
        from_m = M_row[k, prv, j] + np.int32(gap_open + gap_ext)
        from_ix = Ix_row[k, prv, j] + np.int32(gap_ext)
        if from_m >= from_ix:
          ix_v = from_m
          t_ix = np.uint8(0)
        else:
          ix_v = from_ix
          t_ix = np.uint8(1)
        Ix_row[k, cur, j] = ix_v

        # Iy (gap in seq_a, advance j)
        from_my = M_row[k, cur, j - 1] + np.int32(gap_open + gap_ext)
        from_iy = Iy_row[k, cur, j - 1] + np.int32(gap_ext)
        if from_my >= from_iy:
          iy_v = from_my
          t_iy = np.uint8(0)
        else:
          iy_v = from_iy
          t_iy = np.uint8(2)
        Iy_row[k, cur, j] = iy_v

        # M (align ai with seq_b[j - 1])
        sub = np.int32(match_s) if ai == seqs_b[k, j - 1] else np.int32(mismatch_s)
        best_p = M_row[k, prv, j - 1]
        t_m = np.uint8(0)
        if Ix_row[k, prv, j - 1] > best_p:
          best_p = Ix_row[k, prv, j - 1]
          t_m = np.uint8(1)
        if Iy_row[k, prv, j - 1] > best_p:
          best_p = Iy_row[k, prv, j - 1]
          t_m = np.uint8(2)
        M_row[k, cur, j] = best_p + sub
        tb[k, i, j] = t_m | (t_ix << np.uint8(2)) | (t_iy << np.uint8(4))

    last = n & 1
    best_sc = M_row[k, last, m]
    st = np.int32(0)
    if Ix_row[k, last, m] > best_sc:
      best_sc = Ix_row[k, last, m]
      st = np.int32(1)
    if Iy_row[k, last, m] > best_sc:
      best_sc = Iy_row[k, last, m]
      st = np.int32(2)

    # Full traceback & run-length encoded CIGAR
    ii = n
    jj = m
    r_cnt = np.int32(0)
    cur_op = np.uint8(255)
    cur_len = np.int32(0)
    while ii > 0 or jj > 0:
      packed = tb[k, ii, jj]
      op = np.uint8(st)
      if st == 0:
        st = np.int32(packed & np.uint8(3))
        ii -= 1
        jj -= 1
      elif st == 1:
        st = np.int32((packed >> np.uint8(2)) & np.uint8(3))
        ii -= 1
      else:
        st = np.int32((packed >> np.uint8(4)) & np.uint8(3))
        jj -= 1
      if op == cur_op:
        cur_len += np.int32(1)
      else:
        if cur_len > 0:
          cigar_ops[k, r_cnt] = cur_op
          cigar_lens[k, r_cnt] = cur_len
          r_cnt += np.int32(1)
        cur_op = op
        cur_len = np.int32(1)
    if cur_len > 0:
      cigar_ops[k, r_cnt] = cur_op
      cigar_lens[k, r_cnt] = cur_len
      r_cnt += np.int32(1)
    # Reverse CIGAR runs in-place into forward (origin -> end) order.
    lo = np.int32(0)
    hi = r_cnt - np.int32(1)
    while lo < hi:
      tmp_op = cigar_ops[k, lo]
      cigar_ops[k, lo] = cigar_ops[k, hi]
      cigar_ops[k, hi] = tmp_op
      tmp_len = cigar_lens[k, lo]
      cigar_lens[k, lo] = cigar_lens[k, hi]
      cigar_lens[k, hi] = tmp_len
      lo += np.int32(1)
      hi -= np.int32(1)
    cigar_counts[k] = r_cnt
    scores[k] = best_sc

  par.parfor(_one, b)
  return scores, cigar_ops, cigar_lens, cigar_counts


def _check_gotoh_traceback(out, seqs_a, seqs_b, ref_scores, *, n_cigar_check: int = 8) -> None:
  """Validate batched Gotoh scores and forward-order RLE CIGAR runs against ``gotoh_global_align``."""
  scores, ops, lens, counts = (np.asarray(x) for x in out)
  np.testing.assert_array_equal(scores, ref_scores)
  n_a, n_b = seqs_a.shape[1], seqs_b.shape[1]
  for i in range(len(seqs_a)):
    cnt = int(counts[i])
    assert cnt > 0
    row_ops = ops[i, :cnt]
    row_lens = lens[i, :cnt]
    consumed_a = int(np.sum(row_lens[(row_ops == 0) | (row_ops == 1)]))
    consumed_b = int(np.sum(row_lens[(row_ops == 0) | (row_ops == 2)]))
    assert consumed_a == n_a and consumed_b == n_b, (
      f"CIGAR {i} length mismatch: ({consumed_a},{consumed_b}) != ({n_a},{n_b})"
    )
  for i in range(min(n_cigar_check, len(seqs_a))):
    ref_sc, ref_ops, ref_lens = gotoh_global_align(seqs_a[i], seqs_b[i])
    cnt = int(counts[i])
    assert int(scores[i]) == int(ref_sc)
    np.testing.assert_array_equal(ops[i, :cnt], np.asarray(ref_ops))
    np.testing.assert_array_equal(lens[i, :cnt], np.asarray(ref_lens))


@par.jit
def _batched_gotoh_naive(seqs_a, seqs_b, match_s=2, mismatch_s=-1, gap_open=-4, gap_ext=-1):
  n = seqs_a.shape[0]
  out = np.empty(n, dtype=np.int32)

  def _one(i):
    out[i] = gotoh_score_naive(seqs_a[i], seqs_b[i], match_s, mismatch_s, gap_open, gap_ext)

  par.parfor(_one, n)
  return out


def _assert_eq(a, b) -> None:
  assert a == b, f"mismatch: {a!r} != {b!r}"


# Shared device-agnostic PyTorch and JAX kernels used identically on CPU and GPU.
def _bio_torch_tanimoto(qb, lb):
  inter = qb @ lb.T
  qa = qb.sum(dim=1, keepdim=True)
  la = lb.sum(dim=1).unsqueeze(0)
  return (inter / (qa + la - inter).clamp(min=1.0)).argmax(dim=1)


def _bio_jax_tanimoto(jnp_mod, qb, lb):
  inter = qb @ lb.T
  qa = jnp_mod.sum(qb, axis=1, keepdims=True)
  la = jnp_mod.sum(lb, axis=1)[None, :]
  return jnp_mod.argmax(inter / jnp_mod.maximum(qa + la - inter, 1.0), axis=1)


def _bio_torch_kabsch(torch_mod, p_batch, q_ref):
  pc = p_batch - p_batch.mean(dim=1, keepdim=True)
  qc = q_ref - q_ref.mean(dim=0, keepdim=True)
  h = torch_mod.einsum("bni,nj->bij", pc, qc)
  u, _, vh = torch_mod.linalg.svd(h)
  det = torch_mod.linalg.det(vh.transpose(1, 2) @ u.transpose(1, 2))
  sign = torch_mod.where(det < 0, -1.0, 1.0)
  vh_adj = vh.clone()
  vh_adj[:, 2, :] = vh_adj[:, 2, :] * sign.unsqueeze(1)
  r = vh_adj.transpose(1, 2) @ u.transpose(1, 2)
  diff = pc @ r.transpose(1, 2) - qc.unsqueeze(0)
  return torch_mod.sqrt((diff * diff).sum(dim=2).mean(dim=1))


def _bio_jax_kabsch(jnp_mod, p_batch, q_ref):
  pc = p_batch - jnp_mod.mean(p_batch, axis=1, keepdims=True)
  qc = q_ref - jnp_mod.mean(q_ref, axis=0, keepdims=True)
  h = jnp_mod.einsum("bni,nj->bij", pc, qc)
  u, _, vh = jnp_mod.linalg.svd(h, full_matrices=False)
  det = jnp_mod.linalg.det(jnp_mod.matmul(jnp_mod.swapaxes(vh, 1, 2), jnp_mod.swapaxes(u, 1, 2)))
  sign = jnp_mod.where(det < 0, -1.0, 1.0)
  vh_adj = vh.at[:, 2, :].multiply(sign[:, None])
  r = jnp_mod.matmul(jnp_mod.swapaxes(vh_adj, 1, 2), jnp_mod.swapaxes(u, 1, 2))
  diff = jnp_mod.matmul(pc, jnp_mod.swapaxes(r, 1, 2)) - qc[None, :, :]
  return jnp_mod.sqrt(jnp_mod.mean(jnp_mod.sum(diff * diff, axis=2), axis=1))


def _bio_torch_pileup(torch_mod, rp, bc, pq, rv, ones, contig_len):
  out = torch_mod.zeros((6, contig_len), dtype=torch_mod.int64, device=rp.device)
  out.view(-1).scatter_add_(0, bc * contig_len + rp, ones)
  out[4].scatter_add_(0, rp, pq)
  out[5].scatter_add_(0, rp, rv)
  return out


def _bio_jax_pileup(jnp_mod, rp, bc, pq, rv, contig_len):
  out = jnp_mod.zeros((6, contig_len), dtype=jnp_mod.int64)
  out = out.at[bc, rp].add(1)
  out = out.at[4, rp].add(pq)
  out = out.at[5, rp].add(rv)
  return out


def _bio_torch_dihedral(torch_mod, p0, p1, p2, p3):
  b1, b2, b3 = p1 - p0, p2 - p1, p3 - p2
  n1 = torch_mod.linalg.cross(b1, b2, dim=-1)
  n2 = torch_mod.linalg.cross(b2, b3, dim=-1)
  u2 = b2 / torch_mod.sqrt((b2 * b2).sum(dim=-1, keepdim=True))
  m1 = torch_mod.linalg.cross(u2, n1, dim=-1)
  return torch_mod.atan2((m1 * n2).sum(dim=-1), (n1 * n2).sum(dim=-1))


def _bio_torch_ramachandran(torch_mod, n_a, ca_a, c_a):
  phi = _bio_torch_dihedral(torch_mod, c_a[:, :-1], n_a[:, 1:], ca_a[:, 1:], c_a[:, 1:])
  psi = _bio_torch_dihedral(torch_mod, n_a[:, :-1], ca_a[:, :-1], c_a[:, :-1], n_a[:, 1:])
  return phi, psi


def _bio_jax_dihedral(jnp_mod, p0, p1, p2, p3):
  b1, b2, b3 = p1 - p0, p2 - p1, p3 - p2
  n1 = jnp_mod.cross(b1, b2, axis=-1)
  n2 = jnp_mod.cross(b2, b3, axis=-1)
  u2 = b2 / jnp_mod.sqrt(jnp_mod.sum(b2 * b2, axis=-1, keepdims=True))
  m1 = jnp_mod.cross(u2, n1, axis=-1)
  return jnp_mod.arctan2(jnp_mod.sum(m1 * n2, axis=-1), jnp_mod.sum(n1 * n2, axis=-1))


def _bio_jax_ramachandran(jnp_mod, n_a, ca_a, c_a):
  phi = _bio_jax_dihedral(jnp_mod, c_a[:, :-1], n_a[:, 1:], ca_a[:, 1:], c_a[:, 1:])
  psi = _bio_jax_dihedral(jnp_mod, n_a[:, :-1], ca_a[:, :-1], c_a[:, :-1], n_a[:, 1:])
  return phi, psi


def _bio_torch_contact_map(torch_mod, pts, cutoff):
  d = torch_mod.cdist(pts, pts)
  mask = torch_mod.triu(d < cutoff, diagonal=1)
  return torch_mod.nonzero(mask, as_tuple=True)


def _bio_jax_contact_mask(jnp_mod, pts, cutoff):
  d2 = jnp_mod.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
  return jnp_mod.triu(d2 < (cutoff * cutoff), k=1)


def _bench(fn, repeats: int = 5, warmup: int = 2, *, check=None) -> dict:
  first_out, first_call_s, compilation = time_first_call(fn)
  if check is not None:
    check(first_out)
  if first_call_s <= 2.0:
    for _ in range(max(0, warmup - 1)):
      fn()
  eff_repeats = max(1, int(repeats))
  samples = []
  while len(samples) < eff_repeats:
    t0 = time.perf_counter()
    fn()
    dt = time.perf_counter() - t0
    samples.append(dt * 1e3)
    if len(samples) == 1:
      if dt > 10.0:
        eff_repeats = 1
      elif dt > 2.0:
        eff_repeats = min(eff_repeats, 2)
  arr = np.asarray(samples, dtype=np.float64)
  q25, med, q75 = np.percentile(arr, [25, 50, 75])
  return {
    "first_call_compilation": compilation,
    "first_call_s": round(float(first_call_s), 4),
    "median_ms": round(float(med), 4),
    "iqr_ms": round(float(q75 - q25), 4),
    "samples_ms": [round(float(x), 4) for x in samples],
  }


def longread_dataset(fasta_path):
  if fasta_path and pathlib.Path(fasta_path).exists():
    _, seqs = load_fasta(pathlib.Path(fasta_path))
    ds_name = pathlib.Path(fasta_path).name
  else:
    _, seqs = make_synthetic_isoforms(np.random.default_rng(0))
    ds_name = "synthetic_30_isoforms"
  idx = build_unitig_sshash_index(seqs, k=15, m=9)
  reads_rag, _, _ = simulate_long_reads(seqs, n_reads=1200, sub_rate=0.015, indel_rate=0.005, seed=7)
  return idx, reads_rag, ds_name


def run_all(fasta_path: str | None = None, repeats: int = 5, *, scale: str = "default") -> dict:
  parakeet_only = parakeet_only_mode()
  bio_cfg = inputs.scale_config(scale)
  results: dict[str, dict] = {}

  # 1. Myers bit-vector edit distance
  n_ed, L_ed = bio_cfg["n_edit"], bio_cfg["l_edit"]
  pats, txts = inputs.paired_sequences(n_ed, L_ed, 0.10, 156)
  pat_strs = [bytes(p).decode("ascii") for p in pats]
  txt_strs = [bytes(t).decode("ascii") for t in txts]

  ref_ed_box: list[np.ndarray] = []
  ed_arms: dict[str, dict] = {}
  ed_arms["Parakeet (Myers 64-bit)"] = _bench(
    lambda: _batched_myers(pats, txts, _backend="multicore"), repeats, check=lambda out: ref_ed_box.append(out)
  )
  ref_ed = ref_ed_box[0]
  ed_arms["Parakeet (naive DP)"] = _bench(
    lambda: _batched_edit_dp(pats, txts, _backend="multicore"),
    repeats,
    check=lambda out: np.testing.assert_array_equal(ref_ed, out),
  )
  if not parakeet_only:
    try:
      import edlib

      ed_arms["edlib (C++ Myers)"] = _bench(
        lambda: [edlib.align(p, t)["editDistance"] for p, t in zip(pat_strs, txt_strs)],
        repeats,
        check=lambda out: np.testing.assert_array_equal(ref_ed, np.array(out, dtype=np.int64)),
      )
    except ImportError:
      pass
    try:
      from rapidfuzz.distance import Levenshtein

      ed_arms["rapidfuzz (C++ SIMD)"] = _bench(
        lambda: [Levenshtein.distance(p, t) for p, t in zip(pat_strs, txt_strs)],
        repeats,
        check=lambda out: np.testing.assert_array_equal(ref_ed, np.array(out, dtype=np.int64)),
      )
    except ImportError:
      pass
    try:
      import numba

      @numba.njit(parallel=True)
      def _nb_myers_batch(ps, ts):
        n, L = ps.shape
        out = np.empty(n, dtype=np.int64)
        nwords = (L + 63) // 64
        for idx in numba.prange(n):
          p = ps[idx]
          t = ts[idx]
          # 4-base ACGT bit-vector Myers (exact for DNA alphabet)
          peq = np.zeros((256, nwords), dtype=np.uint64)
          for i in range(L):
            peq[p[i], i >> 6] |= np.uint64(1) << np.uint64(i & 63)
          pv = np.full(nwords, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
          mv = np.zeros(nwords, dtype=np.uint64)
          score = L
          last_bit = np.uint64(1) << np.uint64((L - 1) & 63)
          for j in range(L):
            ch = t[j]
            pcarry = np.uint64(1)
            mcarry = np.uint64(0)
            eq_carry = np.uint64(0)
            for w in range(nwords):
              eq = peq[ch, w]
              xv = eq | mv[w]
              eq_m = eq | mcarry
              a = eq_m & pv[w]
              s1 = a + pv[w]
              c1 = np.uint64(1) if s1 < a else np.uint64(0)
              s2 = s1 + eq_carry
              c2 = np.uint64(1) if s2 < s1 else np.uint64(0)
              eq_carry = c1 | c2
              xh = (s2 ^ pv[w]) | eq_m
              ph = mv[w] | ~(xh | pv[w])
              mh = pv[w] & xh
              if w == nwords - 1:
                if ph & last_bit:
                  score += 1
                elif mh & last_bit:
                  score -= 1
              ph_out = (ph >> np.uint64(63)) & np.uint64(1)
              mh_out = (mh >> np.uint64(63)) & np.uint64(1)
              ph = (ph << np.uint64(1)) | pcarry
              mh = (mh << np.uint64(1)) | mcarry
              pv[w] = mh | ~(xv | ph)
              mv[w] = ph & xv
              pcarry = ph_out
              mcarry = mh_out
          out[idx] = score
        return out

      ed_arms["Numba (parallel)"] = _bench(
        lambda: _nb_myers_batch(pats, txts), repeats, check=lambda out: np.testing.assert_array_equal(ref_ed, out)
      )
    except ImportError:
      pass
  import pandas as pd

  ps, ts = (pd.Series(v, dtype="string[pyarrow]") for v in (pat_strs, txt_strs))
  ed_arms["Parakeet (list[str] to result)"] = _bench(
    lambda: inputs.edit_rows(pat_strs, txt_strs, _backend="multicore"),
    repeats,
    check=lambda y: np.testing.assert_array_equal(y, ref_ed),
  )
  ed_arms["Parakeet (pandas Arrow strings to result)"] = _bench(
    lambda: inputs.edit_series(ps, ts, _backend="multicore"),
    repeats,
    check=lambda y: np.testing.assert_array_equal(y, ref_ed),
  )

  results["edit_distance_1000x256"] = {"label": f"Edit distance ({n_ed:,} × {L_ed} bp)", "arms": ed_arms}

  # 2. Affine-gap Gotoh global alignment
  n_al, L_al = bio_cfg["n_gotoh"], bio_cfg["l_gotoh"]
  sa, sb = inputs.paired_sequences(n_al, L_al, 0.12, 260)
  sa_strs = [bytes(s).decode("ascii") for s in sa]
  sb_strs = [bytes(s).decode("ascii") for s in sb]

  ref_gotoh_box: list[np.ndarray] = []
  gotoh_arms: dict[str, dict] = {}
  gotoh_arms["Parakeet (score-only)"] = _bench(
    lambda: _batched_gotoh_naive(sa, sb, _backend="multicore"), repeats, check=lambda out: ref_gotoh_box.append(out)
  )
  ref_gotoh = ref_gotoh_box[0]
  gotoh_arms["Parakeet (full traceback)"] = _bench(
    lambda: _batched_gotoh_scores(sa, sb, _backend="multicore"),
    repeats,
    check=lambda out: _check_gotoh_traceback(out, sa, sb, ref_gotoh),
  )
  try:
    from Bio.Align import PairwiseAligner

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0  # Biopython open_gap includes the first gap char (open + extend = -4 + -1)
    aligner.extend_gap_score = -1.0
    gotoh_arms["Biopython (C PairwiseAligner)"] = _bench(
      lambda: [aligner.score(x, y) for x, y in zip(sa_strs, sb_strs)],
      repeats,
      check=lambda out: np.testing.assert_array_equal(
        ref_gotoh, np.array([int(round(v)) for v in out], dtype=np.int32)
      ),
    )
  except ImportError:
    pass
  try:
    import biotite.sequence as bseq
    import biotite.sequence.align as balign

    # Custom match=+2, mismatch=-1 matrix matching Gotoh test
    alph_nuc = bseq.NucleotideSequence.alphabet_unambiguous
    score_m = np.full((len(alph_nuc), len(alph_nuc)), -1, dtype=np.int32)
    np.fill_diagonal(score_m, 2)
    smat = balign.SubstitutionMatrix(alph_nuc, alph_nuc, score_m)
    b_sa = [bseq.NucleotideSequence(s) for s in sa_strs]
    b_sb = [bseq.NucleotideSequence(s) for s in sb_strs]
    gotoh_arms["Biotite (Cython align_optimal)"] = _bench(
      lambda: [balign.align_optimal(x, y, smat, gap_penalty=(-5, -1), max_number=1) for x, y in zip(b_sa, b_sb)],
      max(5, repeats // 2),
      warmup=1,
      check=lambda out: np.testing.assert_array_equal(ref_gotoh, np.array([r[0].score for r in out], dtype=np.int32)),
    )
  except ImportError:
    pass
  try:
    import parasail

    pmat = parasail.matrix_create("ACGT", 2, -1)
    # parasail uses positive gap_open=5 (first gap char = open + extend = 4 + 1) and gap_extend=1
    gotoh_arms["parasail (C SIMD)"] = _bench(
      lambda: [parasail.nw_trace_striped_16(x, y, 5, 1, pmat).score for x, y in zip(sa_strs, sb_strs)],
      repeats,
      check=lambda out: np.testing.assert_array_equal(ref_gotoh, np.array(out, dtype=np.int32)),
    )
  except ImportError:
    pass
  try:
    import numba

    @numba.njit(parallel=True)
    def _nb_gotoh_batch(a_arr, b_arr):
      n, L = a_arr.shape
      out = np.empty(n, dtype=np.int32)
      neg_inf = np.int32(-1000000000)
      for idx in numba.prange(n):
        a = a_arr[idx]
        b = b_arr[idx]
        M = np.empty((L + 1, L + 1), dtype=np.int32)
        Ix = np.empty((L + 1, L + 1), dtype=np.int32)
        Iy = np.empty((L + 1, L + 1), dtype=np.int32)
        M[0, 0] = 0
        Ix[0, 0] = neg_inf
        Iy[0, 0] = neg_inf
        for i in range(1, L + 1):
          M[i, 0] = neg_inf
          Ix[i, 0] = -4 - i
          Iy[i, 0] = neg_inf
        for j in range(1, L + 1):
          M[0, j] = neg_inf
          Ix[0, j] = neg_inf
          Iy[0, j] = -4 - j
        for i in range(1, L + 1):
          ai = a[i - 1]
          for j in range(1, L + 1):
            sub = 2 if ai == b[j - 1] else -1
            prev_m = M[i - 1, j - 1]
            if Ix[i - 1, j - 1] > prev_m:
              prev_m = Ix[i - 1, j - 1]
            if Iy[i - 1, j - 1] > prev_m:
              prev_m = Iy[i - 1, j - 1]
            M[i, j] = prev_m + sub
            ox = M[i - 1, j] - 5
            ex = Ix[i - 1, j] - 1
            Ix[i, j] = ox if ox > ex else ex
            oy = M[i, j - 1] - 5
            ey = Iy[i, j - 1] - 1
            Iy[i, j] = oy if oy > ey else ey
        best = M[L, L]
        if Ix[L, L] > best:
          best = Ix[L, L]
        if Iy[L, L] > best:
          best = Iy[L, L]
        out[idx] = best
      return out

    gotoh_arms["Numba (parallel)"] = _bench(
      lambda: _nb_gotoh_batch(sa, sb), repeats, check=lambda out: np.testing.assert_array_equal(ref_gotoh, out)
    )
  except ImportError:
    pass
  import biotite.sequence as seq

  native_a, native_b = ([seq.NucleotideSequence(v) for v in group] for group in (sa_strs, sb_strs))
  gotoh_arms["Parakeet (Biotite sequences to score)"] = _bench(
    lambda: inputs.gotoh_symbols(native_a, native_b, _backend="multicore"),
    repeats,
    check=lambda y: np.testing.assert_array_equal(y, ref_gotoh),
  )

  results["gotoh_align_200x128"] = {"label": f"Affine-gap Gotoh scores ({n_al:,} × {L_al} bp)", "arms": gotoh_arms}

  # 3. 2048-bit Morgan fingerprint Tanimoto 1-NN
  q_fp, l_fp = inputs.fingerprints(scale)
  nwords = q_fp.shape[1]
  ref_tan_box: list[np.ndarray] = []
  tan_arms: dict[str, dict] = {}
  tan_arms["Parakeet (tiled)"] = _bench(
    lambda: tanimoto_nearest_hit(q_fp, l_fp, _backend="multicore"), repeats, check=lambda out: ref_tan_box.append(out)
  )
  ref_tan = ref_tan_box[0]
  tan_arms["Parakeet (NumPy bitwise_count)"] = _bench(
    lambda: tanimoto_nearest_hit_bitwise_count(q_fp, l_fp, _backend="multicore"),
    repeats,
    check=lambda out: np.testing.assert_array_equal(ref_tan, out),
  )
  try:
    from rdkit import DataStructs
    from rdkit.DataStructs import ExplicitBitVect

    def _to_ebv(row):
      bv = ExplicitBitVect(nwords * 64)
      raw = row.tobytes()
      for byte_i, bval in enumerate(raw):
        if bval:
          for bit in range(8):
            if (bval >> bit) & 1:
              bv.SetBit(byte_i * 8 + bit)
      return bv

    q_bvs = [_to_ebv(r) for r in q_fp]
    l_bvs = [_to_ebv(r) for r in l_fp]
    tan_arms["RDKit (C++ BulkTanimoto)"] = _bench(
      lambda: [int(np.argmax(DataStructs.BulkTanimotoSimilarity(qb, l_bvs))) for qb in q_bvs],
      repeats,
      check=lambda out: np.testing.assert_array_equal(ref_tan, np.array(out, dtype=np.int64)),
    )
  except ImportError:
    pass
  try:
    import numba

    @numba.njit(inline="always")
    def _popcnt64(x):
      x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
      x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
      x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
      return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)

    @numba.njit(parallel=True)
    def _nb_tanimoto(q, lib):
      nq_, nw = q.shape
      nl_ = lib.shape[0]
      out = np.empty(nq_, dtype=np.int64)
      for i in numba.prange(nq_):
        best_sim = -1.0
        best_j = 0
        for j in range(nl_):
          inter = np.uint64(0)
          uni = np.uint64(0)
          for w in range(nw):
            inter += _popcnt64(q[i, w] & lib[j, w])
            uni += _popcnt64(q[i, w] | lib[j, w])
          sim = float(inter) / float(uni) if uni > 0 else 0.0
          if sim > best_sim:
            best_sim = sim
            best_j = j
        out[i] = best_j
      return out

    tan_arms["Numba (parallel)"] = _bench(
      lambda: _nb_tanimoto(q_fp, l_fp), repeats, check=lambda out: np.testing.assert_array_equal(ref_tan, out)
    )
  except ImportError:
    pass
  if not parakeet_only and scale != "suite":
    try:
      from scipy.spatial.distance import cdist

      q_bits = np.unpackbits(q_fp.view(np.uint8), axis=1).astype(bool)
      l_bits = np.unpackbits(l_fp.view(np.uint8), axis=1).astype(bool)
      tan_arms["SciPy (cdist jaccard)"] = _bench(
        lambda: np.argmin(cdist(q_bits, l_bits, metric="jaccard"), axis=1),
        max(3, repeats // 3),
        warmup=1,
        check=lambda out: np.testing.assert_array_equal(ref_tan, out),
      )
    except ImportError:
      pass
  try:
    import torch

    q_f32 = np.unpackbits(q_fp.view(np.uint8), axis=1).astype(np.float32)
    l_f32 = np.unpackbits(l_fp.view(np.uint8), axis=1).astype(np.float32)
    tq, tl = torch.from_numpy(q_f32), torch.from_numpy(l_f32)

    tan_arms["PyTorch (float32)"] = _bench(
      lambda: _bio_torch_tanimoto(tq, tl).numpy(),
      repeats,
      check=lambda out: np.testing.assert_array_equal(ref_tan, out),
    )
    torch.compiler.reset()
    _tc_tan_cpu_c = torch.compile(_bio_torch_tanimoto)
    tan_arms["PyTorch (torch.compile float32)"] = _bench(
      lambda: _tc_tan_cpu_c(tq, tl).numpy(), repeats, check=lambda out: np.testing.assert_array_equal(ref_tan, out)
    )
  except ImportError:
    pass
  try:
    import jax
    import jax.numpy as jnp

    q_f32 = np.unpackbits(q_fp.view(np.uint8), axis=1).astype(np.float32)
    l_f32 = np.unpackbits(l_fp.view(np.uint8), axis=1).astype(np.float32)
    jdev = jax.devices("cpu")[0]
    jq, jl = jax.device_put(q_f32, jdev), jax.device_put(l_f32, jdev)

    _jx_tan_cpu = jax.jit(lambda qb, lb: _bio_jax_tanimoto(jnp, qb, lb))

    tan_arms["JAX (jit float32)"] = _bench(
      lambda: np.asarray(_jx_tan_cpu(jq, jl).block_until_ready()),
      repeats,
      check=lambda out: np.testing.assert_array_equal(ref_tan, out),
    )
  except ImportError:
    pass
  results["tanimoto_256x8192"] = {
    "label": f"2048-bit Tanimoto 1-NN ({len(q_fp):,} × {len(l_fp):,})",
    "arms": tan_arms,
  }

  # 4. Batched Kabsch 3D protein superposition & RMSD
  P_batch, Q_ref = inputs.structure_inputs(scale)

  def _np_kabsch_batch():
    mu_q = Q_ref.mean(axis=0)
    Qc = Q_ref - mu_q
    mu_p = P_batch.mean(axis=1, keepdims=True)
    Pc = P_batch - mu_p
    H = np.einsum("bni,nj->bij", Pc, Qc)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.swapaxes(1, 2) @ U.swapaxes(1, 2)
    neg = np.linalg.det(R) < 0
    if np.any(neg):
      Vt[neg, 2, :] *= -1.0
      R = Vt.swapaxes(1, 2) @ U.swapaxes(1, 2)
    diff = Pc @ R.swapaxes(1, 2) - Qc[None, :, :]
    return np.sqrt(np.mean(np.sum(diff * diff, axis=2), axis=1))

  ref_rmsd = _np_kabsch_batch()
  _chk_rmsd = lambda out: np.testing.assert_allclose(ref_rmsd, out, rtol=1e-10, atol=1e-10)  # noqa: E731
  kabsch_arms: dict[str, dict] = {
    "Parakeet (per-structure map)": _bench(
      lambda: batched_kabsch_rmsd(P_batch, Q_ref, _backend="multicore"), repeats, check=_chk_rmsd
    ),
    "Parakeet (comprehension)": _bench(
      lambda: batched_kabsch_rmsd_comp(P_batch, Q_ref, _backend="multicore"), repeats, check=_chk_rmsd
    ),
    "NumPy (batched SVD)": _bench(_np_kabsch_batch, repeats),
  }
  try:
    import biotite.structure as bstruct

    def _biotite_kabsch():
      tr = bstruct.superimpose(Q_ref, P_batch)
      fitted = tr.apply(P_batch)
      return bstruct.rmsd(Q_ref, fitted)

    kabsch_arms["Biotite (batched f32)"] = _bench(
      _biotite_kabsch, repeats, check=lambda out: np.testing.assert_allclose(ref_rmsd, out, rtol=1e-5, atol=1e-5)
    )
  except ImportError:
    pass
  try:
    import torch

    Q_t = torch.from_numpy(Q_ref)
    P_t = torch.from_numpy(P_batch)

    kabsch_arms["PyTorch (batched SVD)"] = _bench(
      lambda: _bio_torch_kabsch(torch, P_t, Q_t).numpy(), repeats, check=_chk_rmsd
    )
  except ImportError:
    pass
  try:
    import numba

    @numba.njit(parallel=True)
    def _nb_kabsch(p_batch, q_ref):
      bsz, n_at, _ = p_batch.shape
      out = np.empty(bsz, dtype=np.float64)
      mq = np.zeros(3, dtype=np.float64)
      for i in range(n_at):
        for c in range(3):
          mq[c] += q_ref[i, c]
      for c in range(3):
        mq[c] /= float(n_at)
      qc = np.empty((n_at, 3), dtype=np.float64)
      q_sq = 0.0
      for i in range(n_at):
        for c in range(3):
          v = q_ref[i, c] - mq[c]
          qc[i, c] = v
          q_sq += v * v
      for b in numba.prange(bsz):
        mp0 = 0.0
        mp1 = 0.0
        mp2 = 0.0
        for i in range(n_at):
          mp0 += p_batch[b, i, 0]
          mp1 += p_batch[b, i, 1]
          mp2 += p_batch[b, i, 2]
        inv_n = 1.0 / float(n_at)
        mp0 *= inv_n
        mp1 *= inv_n
        mp2 *= inv_n
        h_mat = np.zeros((3, 3), dtype=np.float64)
        p_sq = 0.0
        for i in range(n_at):
          px = p_batch[b, i, 0] - mp0
          py = p_batch[b, i, 1] - mp1
          pz = p_batch[b, i, 2] - mp2
          p_sq += px * px + py * py + pz * pz
          qx = qc[i, 0]
          qy = qc[i, 1]
          qz = qc[i, 2]
          h_mat[0, 0] += px * qx
          h_mat[0, 1] += px * qy
          h_mat[0, 2] += px * qz
          h_mat[1, 0] += py * qx
          h_mat[1, 1] += py * qy
          h_mat[1, 2] += py * qz
          h_mat[2, 0] += pz * qx
          h_mat[2, 1] += pz * qy
          h_mat[2, 2] += pz * qz
        u, s, vt = np.linalg.svd(h_mat)
        # det(vt.T @ u.T) == det(u) * det(vt)
        r_mat = vt.T @ u.T
        det = (
          r_mat[0, 0] * (r_mat[1, 1] * r_mat[2, 2] - r_mat[1, 2] * r_mat[2, 1])
          - r_mat[0, 1] * (r_mat[1, 0] * r_mat[2, 2] - r_mat[1, 2] * r_mat[2, 0])
          + r_mat[0, 2] * (r_mat[1, 0] * r_mat[2, 1] - r_mat[1, 1] * r_mat[2, 0])
        )
        s_sum = s[0] + s[1] + (s[2] if det >= 0.0 else -s[2])
        msd = (p_sq + q_sq - 2.0 * s_sum) * inv_n
        out[b] = np.sqrt(msd) if msd > 0.0 else 0.0
      return out

    kabsch_arms["Numba (parallel)"] = _bench(
      lambda: _nb_kabsch(P_batch, Q_ref),
      repeats,
      check=lambda out: np.testing.assert_allclose(ref_rmsd, out, rtol=1e-7, atol=1e-7),
    )
  except ImportError:
    pass
  try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    jdev = jax.devices("cpu")[0]
    jp_b, jq_r = jax.device_put(P_batch, jdev), jax.device_put(Q_ref, jdev)

    _jx_kabsch = jax.jit(lambda pb, qr: _bio_jax_kabsch(jnp, pb, qr))

    kabsch_arms["JAX (jit batched SVD)"] = _bench(
      lambda: np.asarray(_jx_kabsch(jp_b, jq_r).block_until_ready()),
      repeats,
      check=_chk_rmsd,
    )
  except ImportError:
    pass
  stack, reference = inputs.structure(P_batch), inputs.structure(Q_ref)
  kabsch_arms["Parakeet (Biotite atoms to result)"] = _bench(
    lambda: inputs.structure_rmsd(stack, reference, _backend="multicore"), repeats, check=_chk_rmsd
  )
  results["kabsch_rmsd_2000x128"] = {
    "label": f"Batched Kabsch 3D RMSD ({len(P_batch):,} × {len(Q_ref)} CA)",
    "arms": kabsch_arms,
  }

  # 5. Single-pass 6-channel BAM pileup
  contig_len = inputs.PILEUP_CONTIG_LEN
  pos, bases, phred, is_rev = inputs.pileup_inputs(scale)

  def _np_pileup():
    return (
      np.bincount(pos, weights=(bases == 0).astype(np.int64), minlength=contig_len),
      np.bincount(pos, weights=(bases == 1).astype(np.int64), minlength=contig_len),
      np.bincount(pos, weights=(bases == 2).astype(np.int64), minlength=contig_len),
      np.bincount(pos, weights=(bases == 3).astype(np.int64), minlength=contig_len),
      np.bincount(pos, weights=phred, minlength=contig_len),
      np.bincount(pos, weights=is_rev, minlength=contig_len),
    )

  ref_pile_check = np.stack(_np_pileup(), axis=0).astype(np.int64)
  _chk_pile_tup = lambda out: np.testing.assert_array_equal(ref_pile_check, np.stack(out, axis=0))  # noqa: E731
  _chk_pile_arr = lambda out: np.testing.assert_array_equal(ref_pile_check, out)  # noqa: E731
  pile_arms = {
    "Parakeet (parallel pileup)": _bench(
      lambda: single_pass_pileup(pos, bases, phred, is_rev, contig_len, _backend="multicore"),
      repeats,
      check=_chk_pile_tup,
    ),
    "Parakeet (NumPy np.add.at)": _bench(
      lambda: single_pass_pileup_add_at(pos, bases, phred, is_rev, contig_len, _backend="multicore"),
      repeats,
      check=_chk_pile_arr,
    ),
    "NumPy (6× bincount)": _bench(_np_pileup, repeats),
  }
  try:
    import numba

    @numba.njit
    def _nb_pileup_1t(pos_a, base_a, phred_a, rev_a, clen):
      out = np.zeros((6, clen), dtype=np.int64)
      for i in range(len(pos_a)):
        p = pos_a[i]
        out[base_a[i], p] += 1
        out[4, p] += phred_a[i]
        out[5, p] += rev_a[i]
      return out

    @numba.njit(parallel=True)
    def _nb_pileup_par(pos_a, base_a, phred_a, rev_a, clen, nchunks):
      n = len(pos_a)
      locals_ = np.zeros((nchunks, 6, clen), dtype=np.int64)
      chunk = (n + nchunks - 1) // nchunks
      for c in numba.prange(nchunks):
        lo = c * chunk
        hi = min(n, lo + chunk)
        for i in range(lo, hi):
          p = pos_a[i]
          locals_[c, base_a[i], p] += 1
          locals_[c, 4, p] += phred_a[i]
          locals_[c, 5, p] += rev_a[i]
      out = np.zeros((6, clen), dtype=np.int64)
      for p in numba.prange(clen):
        for ch in range(6):
          acc = 0
          for c in range(nchunks):
            acc += locals_[c, ch, p]
          out[ch, p] = acc
      return out

    nchunks = min(16, max(2, os.cpu_count() or 4))
    pile_arms["Numba (1T)"] = _bench(
      lambda: _nb_pileup_1t(pos, bases, phred, is_rev, contig_len), repeats, check=_chk_pile_arr
    )
    pile_arms["Numba (parallel)"] = _bench(
      lambda: _nb_pileup_par(pos, bases, phred, is_rev, contig_len, nchunks), repeats, check=_chk_pile_arr
    )
  except ImportError:
    pass
  try:
    import torch

    pos_t = torch.from_numpy(pos)
    b_t = torch.from_numpy(bases)
    ph_t = torch.from_numpy(phred)
    rv_t = torch.from_numpy(is_rev)
    ones_t = torch.ones_like(pos_t)

    pile_arms["PyTorch (scatter_add)"] = _bench(
      lambda: _bio_torch_pileup(torch, pos_t, b_t, ph_t, rv_t, ones_t, contig_len).numpy(),
      repeats,
      check=_chk_pile_arr,
    )
  except ImportError:
    pass
  try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    jdev = jax.devices("cpu")[0]
    jp_pos, jp_b, jp_ph, jp_rv = (jax.device_put(a, jdev) for a in (pos, bases, phred, is_rev))

    _jx_pileup = jax.jit(lambda rp, bc, pq, rv: _bio_jax_pileup(jnp, rp, bc, pq, rv, contig_len))

    pile_arms["JAX (jit scatter)"] = _bench(
      lambda: np.asarray(_jx_pileup(jp_pos, jp_b, jp_ph, jp_rv).block_until_ready()),
      repeats,
      check=_chk_pile_arr,
    )
  except ImportError:
    pass
  n_pile_lbl = f"{len(pos) // 1_000_000}M" if len(pos) % 1_000_000 == 0 else f"{len(pos):,}"
  results["bam_pileup_2m"] = {"label": f"6-channel BAM pileup ({n_pile_lbl} reads)", "arms": pile_arms}

  # 6. Rob Patro SSHash + Spearfish long-read RNA alignment (1,200 reads, ~3 Mbp)
  idx, reads_rag, ds_name = longread_dataset(fasta_path)
  mbp = len(reads_rag.values) / 1e6

  from benchmarks.bio_inputs import ascii_to_two_bit, longread_arguments, numba_unitig_mapper

  args = longread_arguments(idx)
  matched = numba_unitig_mapper(idx)
  expected = matched(reads_rag)

  def check_map(out):
    for observed, reference in zip(out, expected, strict=True):
      np.testing.assert_array_equal(observed, reference)

  def run_patro(reads, backend):
    return stream_map_long_reads(reads, *args, _backend=backend)

  symbols = np.frombuffer(b"ACGT", np.uint8)
  text_reads = [bytes(symbols[row]).decode("ascii") for row in reads_rag]
  patro_arms = {
    "Parakeet (packed input to result)": _bench(lambda: run_patro(reads_rag, "multicore"), repeats, check=check_map),
    "Parakeet (list[str] to result)": _bench(
      lambda: run_patro(ascii_to_two_bit(text_reads), "multicore"), repeats, check=check_map
    ),
    "Numba (same unitig scoring, parallel)": _bench(lambda: matched(reads_rag), repeats, check=check_map),
  }
  for arm in patro_arms.values():
    arm["mbp_per_s"] = round(mbp / (arm["median_ms"] / 1e3), 1)
  results["patro_longread_rna"] = {
    "label": f"SSHash + delta-map long-read RNA ({mbp:.2f} Mbp, {idx['n_tx']} isoforms)",
    "dataset": ds_name,
    "unitig_collapse_x": round(idx["raw_bp"] / max(1, idx["unitig_bp"]), 2),
    "arms": patro_arms,
  }

  # 7. Protein backbone Ramachandran dihedral angles
  bb_N, bb_CA, bb_C = inputs.backbones(scale)

  def _np_dihedral(p0, p1, p2, p3):
    b1 = p1 - p0
    b2 = p2 - p1
    b3 = p3 - p2
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    u2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    m1 = np.cross(u2, n1)
    return np.arctan2(np.sum(m1 * n2, axis=-1), np.sum(n1 * n2, axis=-1))

  def _np_ramachandran():
    phi = _np_dihedral(bb_C[:, :-1], bb_N[:, 1:], bb_CA[:, 1:], bb_C[:, 1:])
    psi = _np_dihedral(bb_N[:, :-1], bb_CA[:, :-1], bb_C[:, :-1], bb_N[:, 1:])
    return phi, psi

  ref_phi, ref_psi = _np_ramachandran()

  def _chk_dih(out, rtol=1e-10, atol=1e-10):
    np.testing.assert_allclose(out[0], ref_phi, rtol=rtol, atol=atol)
    np.testing.assert_allclose(out[1], ref_psi, rtol=rtol, atol=atol)

  dih_arms: dict[str, dict] = {
    "Parakeet (per-chain loop)": _bench(
      lambda: dihedral_backbone_par(bb_N, bb_CA, bb_C, _backend="multicore"), repeats, check=_chk_dih
    ),
    "Parakeet (comprehension)": _bench(
      lambda: dihedral_backbone_comp(bb_N, bb_CA, bb_C, _backend="multicore"), repeats, check=_chk_dih
    ),
    "Parakeet (array expressions)": _bench(
      lambda: dihedral_backbone_numpy(bb_N, bb_CA, bb_C, _backend="multicore"), repeats, check=_chk_dih
    ),
    "NumPy (broadcast)": _bench(_np_ramachandran, repeats),
  }
  try:
    import biotite.structure as bstruct

    def _biotite_dih():
      phi = bstruct.dihedral(bb_C[:, :-1], bb_N[:, 1:], bb_CA[:, 1:], bb_C[:, 1:])
      psi = bstruct.dihedral(bb_N[:, :-1], bb_CA[:, :-1], bb_C[:, :-1], bb_N[:, 1:])
      return phi, psi

    dih_arms["Biotite (dihedral)"] = _bench(
      _biotite_dih,
      repeats,
      check=lambda out: (
        np.testing.assert_allclose(np.sin((out[0] - ref_phi) / 2), 0, atol=5e-5),
        np.testing.assert_allclose(np.sin((out[1] - ref_psi) / 2), 0, atol=5e-5),
      ),
    )
  except Exception as exc:
    dih_arms["Biotite (dihedral)"] = {"error": f"{type(exc).__name__}: {exc}"}
  try:
    import numba

    @numba.njit(parallel=True)
    def _nb_dih(N_a, CA_a, C_a):
      B, L1, _ = N_a.shape
      L = L1 - 1
      phi = np.empty((B, L), dtype=np.float64)
      psi = np.empty((B, L), dtype=np.float64)
      for b in numba.prange(B):
        for r in range(L):
          for which in range(2):
            if which == 0:
              p0x, p0y, p0z = C_a[b, r, 0], C_a[b, r, 1], C_a[b, r, 2]
              p1x, p1y, p1z = N_a[b, r + 1, 0], N_a[b, r + 1, 1], N_a[b, r + 1, 2]
              p2x, p2y, p2z = CA_a[b, r + 1, 0], CA_a[b, r + 1, 1], CA_a[b, r + 1, 2]
              p3x, p3y, p3z = C_a[b, r + 1, 0], C_a[b, r + 1, 1], C_a[b, r + 1, 2]
            else:
              p0x, p0y, p0z = N_a[b, r, 0], N_a[b, r, 1], N_a[b, r, 2]
              p1x, p1y, p1z = CA_a[b, r, 0], CA_a[b, r, 1], CA_a[b, r, 2]
              p2x, p2y, p2z = C_a[b, r, 0], C_a[b, r, 1], C_a[b, r, 2]
              p3x, p3y, p3z = N_a[b, r + 1, 0], N_a[b, r + 1, 1], N_a[b, r + 1, 2]
            b1x, b1y, b1z = p1x - p0x, p1y - p0y, p1z - p0z
            b2x, b2y, b2z = p2x - p1x, p2y - p1y, p2z - p1z
            b3x, b3y, b3z = p3x - p2x, p3y - p2y, p3z - p2z
            n1x = b1y * b2z - b1z * b2y
            n1y = b1z * b2x - b1x * b2z
            n1z = b1x * b2y - b1y * b2x
            n2x = b2y * b3z - b2z * b3y
            n2y = b2z * b3x - b2x * b3z
            n2z = b2x * b3y - b2y * b3x
            inv_b2 = 1.0 / np.sqrt(b2x * b2x + b2y * b2y + b2z * b2z)
            u2x, u2y, u2z = b2x * inv_b2, b2y * inv_b2, b2z * inv_b2
            m1x = n1z * u2y - n1y * u2z
            m1y = n1x * u2z - n1z * u2x
            m1z = n1y * u2x - n1x * u2y
            ang = np.arctan2(m1x * n2x + m1y * n2y + m1z * n2z, n1x * n2x + n1y * n2y + n1z * n2z)
            if which == 0:
              phi[b, r] = ang
            else:
              psi[b, r] = ang
      return phi, psi

    dih_arms["Numba (parallel)"] = _bench(lambda: _nb_dih(bb_N, bb_CA, bb_C), repeats, check=_chk_dih)
  except ImportError:
    pass
  try:
    import torch

    Nt, CAt, Ct = torch.from_numpy(bb_N), torch.from_numpy(bb_CA), torch.from_numpy(bb_C)

    def _torch_dih_tensor(n_a, ca_a, c_a):
      return _bio_torch_ramachandran(torch, n_a, ca_a, c_a)

    dih_arms["PyTorch (vectorized)"] = _bench(
      lambda: tuple(t.numpy() for t in _torch_dih_tensor(Nt, CAt, Ct)), repeats, check=_chk_dih
    )
    torch.compiler.reset()
    _tc_dih_c = torch.compile(_torch_dih_tensor)
    dih_arms["PyTorch (torch.compile)"] = _bench(
      lambda: tuple(t.numpy() for t in _tc_dih_c(Nt, CAt, Ct)), repeats, check=_chk_dih
    )
  except ImportError:
    pass
  try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    jdev = jax.devices("cpu")[0]
    jN, jCA, jC = (jax.device_put(a, jdev) for a in (bb_N, bb_CA, bb_C))

    _jx_rama_cpu = jax.jit(lambda n_a, ca_a, c_a: _bio_jax_ramachandran(jnp, n_a, ca_a, c_a))

    dih_arms["JAX (jit)"] = _bench(
      lambda: tuple(np.asarray(a.block_until_ready()) for a in _jx_rama_cpu(jN, jCA, jC)), repeats, check=_chk_dih
    )
  except ImportError:
    pass
  backbone = inputs.structure(np.stack((bb_N, bb_CA, bb_C), axis=2).reshape(len(bb_N), -1, 3))
  dih_arms["Parakeet (Biotite atoms to result)"] = _bench(
    lambda: inputs.angles_atoms(backbone, _backend="multicore"), repeats, check=_chk_dih
  )
  results["ramachandran_500x256"] = {
    "label": f"Backbone Ramachandran dihedrals ({bb_N.shape[0]:,} × {bb_N.shape[1]})",
    "arms": dih_arms,
  }
  print("  finished ramachandran_500x256", flush=True)

  # 8. Protein C-alpha contact map
  ca_coords = inputs.contact_input(scale)
  n_ca = len(ca_coords)
  ref_src_box: list[tuple[np.ndarray, np.ndarray]] = []

  def _chk_contacts(out):
    s_o, d_o = out
    s_r, d_r = ref_src_box[0]
    assert len(s_o) == len(s_r)
    got_enc = np.sort(s_o * n_ca + d_o)
    ref_enc = np.sort(s_r * n_ca + d_r)
    np.testing.assert_array_equal(got_enc, ref_enc)

  cm_arms: dict[str, dict] = {
    "Parakeet (cell list)": _bench(
      lambda: contact_map_cell_list(ca_coords, 8.0, _backend="multicore"),
      repeats,
      check=lambda out: ref_src_box.append(out),
    ),
    "Parakeet (comprehension)": _bench(
      lambda: contact_map_comp(ca_coords, 8.0, _backend="multicore"),
      repeats,
      check=_chk_contacts,
    ),
    "Parakeet (pair filter)": _bench(
      lambda: contact_map_filter_pairs(ca_coords, 8.0, _backend="multicore"),
      repeats,
      check=lambda out: _assert_eq(len(out.values), 2 * len(ref_src_box[0][0])),
    ),
  }
  try:
    from scipy.spatial import cKDTree

    cm_arms["SciPy (cKDTree.query_pairs)"] = _bench(
      lambda: cKDTree(ca_coords).query_pairs(r=8.0, output_type="ndarray"),
      repeats,
      check=lambda out: _chk_contacts((out[:, 0], out[:, 1])),
    )
  except ImportError:
    pass
  try:
    import biotite.structure as bstruct

    def _biotite_contacts():
      cl = bstruct.CellList(ca_coords, cell_size=8.0)
      return cl.get_atoms(ca_coords, radius=8.0)

    def _chk_bt_cm(adj):
      row_ids = np.arange(n_ca)[:, None]
      keep = adj > row_ids
      _chk_contacts((np.broadcast_to(row_ids, adj.shape)[keep], adj[keep]))

    cm_arms["Biotite (CellList)"] = _bench(_biotite_contacts, repeats, check=_chk_bt_cm)
  except Exception as exc:
    cm_arms["Biotite (CellList)"] = {"error": f"{type(exc).__name__}: {exc}"}
  try:
    import numba

    @numba.njit(parallel=True)
    def _nb_contacts(pts, cutoff):
      n = pts.shape[0]
      r2 = cutoff * cutoff
      counts = np.zeros(n, dtype=np.int64)
      for i in numba.prange(n):
        xi, yi, zi = pts[i, 0], pts[i, 1], pts[i, 2]
        c = 0
        for j in range(i + 1, n):
          dx = xi - pts[j, 0]
          dy = yi - pts[j, 1]
          dz = zi - pts[j, 2]
          if dx * dx + dy * dy + dz * dz < r2:
            c += 1
        counts[i] = c
      offs = np.zeros(n + 1, dtype=np.int64)
      for i in range(n):
        offs[i + 1] = offs[i] + counts[i]
      tot = offs[n]
      src = np.empty(tot, dtype=np.int64)
      dst = np.empty(tot, dtype=np.int64)
      for i in numba.prange(n):
        xi, yi, zi = pts[i, 0], pts[i, 1], pts[i, 2]
        p = offs[i]
        for j in range(i + 1, n):
          dx = xi - pts[j, 0]
          dy = yi - pts[j, 1]
          dz = zi - pts[j, 2]
          if dx * dx + dy * dy + dz * dz < r2:
            src[p] = i
            dst[p] = j
            p += 1
      return src, dst

    cm_arms["Numba (parallel O(N^2))"] = _bench(lambda: _nb_contacts(ca_coords, 8.0), repeats, check=_chk_contacts)
  except ImportError:
    pass
  try:
    from scipy.spatial.distance import cdist as _sp_cdist

    cm_arms["SciPy (cdist full matrix)"] = _bench(
      lambda: np.nonzero(np.triu(_sp_cdist(ca_coords, ca_coords, metric="sqeuclidean") < 64.0, k=1)),
      max(3, repeats // 3),
      warmup=1,
      check=_chk_contacts,
    )
  except ImportError:
    pass
  try:
    import torch

    tc_ca = torch.from_numpy(ca_coords)

    cm_arms["PyTorch (cdist + nonzero)"] = _bench(
      lambda: tuple(t.numpy() for t in _bio_torch_contact_map(torch, tc_ca, 8.0)),
      max(5, repeats // 2),
      warmup=1,
      check=_chk_contacts,
    )
  except ImportError:
    pass
  try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    jdev = jax.devices("cpu")[0]
    jc_ca = jax.device_put(ca_coords, jdev)

    _jx_cm_mask = jax.jit(lambda pts: _bio_jax_contact_mask(jnp, pts, 8.0))

    cm_arms["JAX (jit pairwise + nonzero)"] = _bench(
      lambda: tuple(np.asarray(a.block_until_ready()) for a in jnp.nonzero(_jx_cm_mask(jc_ca))),
      max(5, repeats // 2),
      warmup=1,
      check=_chk_contacts,
    )
  except ImportError:
    pass
  ca_table = inputs.structure(ca_coords)
  cm_arms["Parakeet (Biotite atoms to result)"] = _bench(
    lambda: inputs.contact_atoms(ca_table, 8.0, _backend="multicore"), repeats, check=_chk_contacts
  )
  results["contact_map_4096"] = {"label": f"C-alpha contact map ({n_ca:,} atoms, d < 8 Å)", "arms": cm_arms}
  print("  finished contact_map_4096", flush=True)

  # 9. FASTQ quality filter + canonical 21-mer counting (50,000 variable-length reads, ~7.5 Mbp)
  reads_fq, quals_fq = inputs.fastq_dataset()
  n_fq = len(reads_fq)
  fq_bases, fq_offs, fq_quals = reads_fq.values, reads_fq.offsets, quals_fq.values

  ref_fq_box: list[tuple[int, int]] = []
  fq_arms: dict[str, dict] = {
    "Parakeet (rolling hash)": _bench(
      lambda: fastq_kmers_rolling(reads_fq, quals_fq, 25.0, 21, _backend="multicore"),
      repeats,
      check=lambda out: ref_fq_box.append(out),
    ),
    "Parakeet (read comprehension)": _bench(
      lambda: fastq_kmers_comp(reads_fq, quals_fq, 25.0, 21, _backend="multicore"),
      repeats,
      check=lambda out: _assert_eq(out, ref_fq_box[0]),
    ),
  }
  try:
    import numba

    _nb_lut = np.zeros(256, dtype=np.uint64)
    _nb_lut[ord("A")] = 0
    _nb_lut[ord("C")] = 1
    _nb_lut[ord("G")] = 2
    _nb_lut[ord("T")] = 3

    @numba.njit(parallel=True)
    def _nb_fastq_kmers(r_vals, r_offs, q_vals, min_q, k, lut):
      n = len(r_offs) - 1
      counts = np.zeros(n, dtype=np.int64)
      for i in numba.prange(n):
        lo = r_offs[i]
        hi = r_offs[i + 1]
        L = hi - lo
        if L >= k:
          qsum = 0
          for p in range(lo, hi):
            qsum += q_vals[p]
          if float(qsum) >= min_q * float(L):
            counts[i] = L - k + 1
      offs = np.zeros(n + 1, dtype=np.int64)
      for i in range(n):
        offs[i + 1] = offs[i] + counts[i]
      tot = offs[n]
      kmers = np.empty(tot, dtype=np.uint64)
      mask = (np.uint64(1) << np.uint64(2 * k)) - np.uint64(1)
      shift_rc = np.uint64(2 * (k - 1))
      for i in numba.prange(n):
        cnt = counts[i]
        if cnt > 0:
          lo = r_offs[i]
          L = cnt + k - 1
          out_p = offs[i]
          fwd = np.uint64(0)
          rev = np.uint64(0)
          for p in range(k - 1):
            b = lut[r_vals[lo + p]]
            fwd = (fwd << np.uint64(2)) | b
            rev = (rev >> np.uint64(2)) | ((np.uint64(3) - b) << shift_rc)
          for p in range(k - 1, L):
            b = lut[r_vals[lo + p]]
            fwd = ((fwd << np.uint64(2)) | b) & mask
            rev = (rev >> np.uint64(2)) | ((np.uint64(3) - b) << shift_rc)
            kmers[out_p] = fwd if fwd < rev else rev
            out_p += 1
      return tot, len(np.unique(kmers))

    fq_arms["Numba (parallel rolling)"] = _bench(
      lambda: _nb_fastq_kmers(fq_bases, fq_offs, fq_quals, 25.0, 21, _nb_lut),
      repeats,
      check=lambda out: _assert_eq(out, ref_fq_box[0]),
    )
  except ImportError:
    pass
  if not parakeet_only and scale != "suite":
    try:
      import biotite.sequence as bseq
      from biotite.sequence.align import KmerAlphabet

      _b_alph = bseq.NucleotideSequence.alphabet_unambiguous
      _ka21 = KmerAlphabet(_b_alph, 21)
      # Build sequences once outside timer
      _fq_bseqs = [
        bseq.NucleotideSequence(bytes(fq_bases[fq_offs[i] : fq_offs[i + 1]]).decode("ascii")) for i in range(n_fq)
      ]

      def _biotite_kmers():
        all_k = []
        qmeans = np.add.reduceat(fq_quals, fq_offs[:-1], dtype=np.int64) / np.diff(fq_offs)
        for i in range(n_fq):
          if qmeans[i] >= 25.0:
            s = _fq_bseqs[i]
            f = _ka21.create_kmers(s.code)
            r = _ka21.create_kmers(s.reverse().complement().code)[::-1]
            all_k.append(np.minimum(f, r))
        flat = np.concatenate(all_k)
        return len(flat), len(np.unique(flat))

      fq_arms["Biotite (KmerAlphabet)"] = _bench(
        _biotite_kmers,
        3,
        warmup=1,
        check=lambda out: _assert_eq(out, ref_fq_box[0]),
      )
    except Exception as exc:
      fq_arms["Biotite (KmerAlphabet)"] = {"error": f"{type(exc).__name__}: {exc}"}
  text_pairs = inputs.fastq_text(reads_fq, quals_fq)
  fq_arms["Parakeet (FASTQ text pairs to result)"] = _bench(
    lambda: inputs.fastq_pairs(text_pairs), repeats, check=lambda out: _assert_eq(out, ref_fq_box[0])
  )
  results["fastq_kmers_10k"] = {
    "label": f"FASTQ Q25 filter + canonical 21-mers ({n_fq // 1000}k reads)",
    "arms": fq_arms,
  }
  print("  finished fastq_kmers_10k", flush=True)

  # 10. RNA-seq transcript quantification (pseudoalignment + EM, 100k reads x 120 isoforms)
  tx_seqs, sr_reads, true_counts = make_rnaseq_dataset(
    n_genes=40, isoforms_per_gene=3, n_reads=100_000, read_len=100, seed=7
  )
  kidx = build_kmer_tx_index(tx_seqs, k=21)

  def _chk_em(est, min_r=0.985):
    r = float(np.corrcoef(est, true_counts)[0, 1])
    assert r >= min_r, f"EM Pearson r={r:.4f} < {min_r}"

  quant_arms: dict[str, dict] = {
    "Parakeet (rolling EC + EM)": _bench(
      lambda: rnaseq_quant_kmer_em_rolling(
        sr_reads, kidx["ht"], kidx["post_offs"], kidx["post_tx"], kidx["eff_lens"], kidx["n_tx"], _backend="multicore"
      ),
      repeats,
      check=_chk_em,
    ),
    "Parakeet (k-mer + EM)": _bench(
      lambda: rnaseq_quant_kmer_em(
        sr_reads, kidx["ht"], kidx["post_offs"], kidx["post_tx"], kidx["eff_lens"], kidx["n_tx"], _backend="multicore"
      ),
      repeats,
      check=_chk_em,
    ),
  }
  try:
    import shutil
    import subprocess
    import tempfile

    salmon_bin = shutil.which("salmon")
    if salmon_bin:
      with tempfile.TemporaryDirectory() as tmpd:
        td = pathlib.Path(tmpd)
        fa_p = td / "tx.fa"
        fq_p = td / "reads.fq"
        idx_d = td / "salmon_idx"
        out_d = td / "salmon_out"
        with fa_p.open("w") as f:
          for ti, s in enumerate(tx_seqs):
            f.write(f">tx_{ti}\n{s.decode('ascii')}\n")
        q_str = "I" * sr_reads.shape[1]
        with fq_p.open("w") as f:
          for ri in range(sr_reads.shape[0]):
            f.write(f"@r{ri}\n{bytes(sr_reads[ri]).decode('ascii')}\n+\n{q_str}\n")
        n_thr = max(1, int(os.environ.get("PARAKEET_NUM_THREADS") or os.cpu_count() or 4))
        subprocess.run(
          [salmon_bin, "index", "-t", str(fa_p), "-i", str(idx_d), "-k", "21", "-p", str(n_thr)],
          check=True,
          stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL,
        )

        def _run_salmon():
          subprocess.run(
            [
              salmon_bin,
              "quant",
              "-i",
              str(idx_d),
              "-l",
              "U",
              "-r",
              str(fq_p),
              "-p",
              str(n_thr),
              "-o",
              str(out_d),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
          )
          est = np.zeros(len(tx_seqs), dtype=np.float64)
          with (out_d / "quant.sf").open() as sf:
            next(sf)
            for line in sf:
              parts = line.split("\t")
              tid = int(parts[0].split("_")[1])
              est[tid] = float(parts[4])
          return est

        quant_arms["salmon quant (C++ CLI, multithreaded)"] = _bench(
          _run_salmon, 5, warmup=1, check=lambda est: _chk_em(est, min_r=0.98)
        )
  except Exception as exc:
    quant_arms["salmon quant (C++ CLI, multithreaded)"] = {"error": f"{type(exc).__name__}: {exc}"}
  try:
    import numba

    _ht_k = kidx["ht"].keys
    _ht_v = kidx["ht"].values
    _ht_ek = np.uint64(kidx["ht"].empty_key)
    _po = kidx["post_offs"]
    _pt = kidx["post_tx"]
    _el = kidx["eff_lens"]
    _nb_lut2 = np.zeros(256, dtype=np.uint64)
    _nb_lut2[ord("A")] = 0
    _nb_lut2[ord("C")] = 1
    _nb_lut2[ord("G")] = 2
    _nb_lut2[ord("T")] = 3

    @numba.njit(inline="always")
    def _nb_ht_get(keys, vals, ek, qk):
      cap = len(keys)
      mask_h = np.uint64(cap - 1)
      mask_i = np.int64(cap - 1)
      z = qk
      z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
      z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
      z = z ^ (z >> np.uint64(31))
      slot = np.int64(z & mask_h)
      for _ in range(cap):
        cur = keys[slot]
        if cur == ek:
          return -1
        if cur == qk:
          return vals[slot]
        slot = (slot + np.int64(1)) & mask_i
      return -1

    @numba.njit(parallel=True)
    def _nb_rnaseq_em(reads, ht_k, ht_v, ht_ek, post_offs, post_tx, eff_lens, n_tx, lut):
      n_reads, read_len = reads.shape
      k = 21
      max_c = 8
      cand_tx = np.full((n_reads, max_c), -1, dtype=np.int64)
      cand_cnt = np.zeros(n_reads, dtype=np.int64)
      eq_hash = np.zeros(n_reads, dtype=np.uint64)
      mask = (np.uint64(1) << np.uint64(2 * k)) - np.uint64(1)
      shift_rc = np.uint64(2 * (k - 1))
      for r_idx in numba.prange(n_reads):
        cur_len = 0
        has_seed = False
        fwd = np.uint64(0)
        rev = np.uint64(0)
        for p in range(k - 1):
          b = lut[reads[r_idx, p]]
          fwd = (fwd << np.uint64(2)) | b
          rev = (rev >> np.uint64(2)) | ((np.uint64(3) - b) << shift_rc)
        for p in range(k - 1, read_len):
          b = lut[reads[r_idx, p]]
          fwd = ((fwd << np.uint64(2)) | b) & mask
          rev = (rev >> np.uint64(2)) | ((np.uint64(3) - b) << shift_rc)
          if ((p - (k - 1)) & 3) == 0:
            ck = fwd if fwd < rev else rev
            kid = _nb_ht_get(ht_k, ht_v, ht_ek, ck)
            if kid >= 0:
              lo = post_offs[kid]
              hi = post_offs[kid + 1]
              if not has_seed:
                for pos in range(lo, hi):
                  if cur_len < max_c:
                    cand_tx[r_idx, cur_len] = post_tx[pos]
                    cur_len += 1
                has_seed = True
                if cur_len == 1:
                  break
              else:
                new_len = 0
                for ci in range(cur_len):
                  tid = cand_tx[r_idx, ci]
                  found = False
                  for pos in range(lo, hi):
                    if post_tx[pos] == tid:
                      found = True
                      break
                  if found:
                    cand_tx[r_idx, new_len] = tid
                    new_len += 1
                if new_len > 0:
                  cur_len = new_len
                  if cur_len == 1:
                    break
        cand_cnt[r_idx] = cur_len
        h = np.uint64(cur_len)
        for ci in range(cur_len):
          h = h * np.uint64(1000003) + np.uint64(cand_tx[r_idx, ci] + 1)
        eq_hash[r_idx] = h
      mapped_rows = np.nonzero(cand_cnt > 0)[0]
      order = np.argsort(eq_hash[mapped_rows])
      s_rows = mapped_rows[order]
      s_hash = eq_hash[s_rows]
      m = len(s_rows)
      eq_rep = np.empty(m, dtype=np.int64)
      eq_w = np.empty(m, dtype=np.float64)
      n_eq = 0
      i = 0
      while i < m:
        j = i + 1
        while j < m and s_hash[j] == s_hash[i]:
          j += 1
        eq_rep[n_eq] = s_rows[i]
        eq_w[n_eq] = float(j - i)
        n_eq += 1
        i = j
      alpha = np.full(n_tx, float(m) / float(n_tx), dtype=np.float64)
      for _ in range(50):
        theta = alpha / eff_lens
        nxt = np.zeros(n_tx, dtype=np.float64)
        for c in range(n_eq):
          r = eq_rep[c]
          cnt = cand_cnt[r]
          denom = 0.0
          for ci in range(cnt):
            denom += theta[cand_tx[r, ci]]
          if denom > 0.0:
            inv_d = eq_w[c] / denom
            for ci in range(cnt):
              t = cand_tx[r, ci]
              nxt[t] += theta[t] * inv_d
        alpha = nxt
      return alpha

    expected_em = rnaseq_quant_kmer_em_rolling(sr_reads, kidx["ht"], _po, _pt, _el, kidx["n_tx"], _backend="multicore")
    quant_arms["Numba (parallel EC + EM)"] = _bench(
      lambda: _nb_rnaseq_em(sr_reads, _ht_k, _ht_v, _ht_ek, _po, _pt, _el, kidx["n_tx"], _nb_lut2),
      repeats,
      check=lambda out: np.testing.assert_allclose(out, expected_em, rtol=1e-8, atol=1e-8),
    )
  except ImportError:
    raise RuntimeError("RNA quantification requires its matched Numba baseline") from None
  text_sr = [bytes(row).decode("ascii") for row in sr_reads]
  quant_arms["Parakeet (list[str] to abundance)"] = _bench(
    lambda: inputs.quant_rows(
      text_sr, sr_reads.shape[1], kidx["ht"], _po, _pt, _el, kidx["n_tx"], _backend="multicore"
    ),
    repeats,
    check=lambda out: np.testing.assert_allclose(out, expected_em, rtol=1e-8, atol=1e-8),
  )
  results["rnaseq_quant_100k"] = {
    "label": "RNA-seq transcript quantification (100k reads × 120 isoforms)",
    "arms": quant_arms,
  }
  print("  finished rnaseq_quant_100k", flush=True)

  return {
    "machine": f"{platform.machine()} / {platform.system()} ({os.cpu_count()} cores)",
    "python": platform.python_version(),
    "numpy": np.__version__,
    "parakeet": par.__version__,
    "repeats": repeats,
    "workloads": results,
  }


def write_svg(report: dict, svg_path: pathlib.Path) -> None:
  """Render clean horizontal bar + replicate dot + IQR plot matching Parakeet benchmark SVGs."""
  workloads = report["workloads"]
  panels = [
    ("edit_distance_1000x256", "Edit distance (1,000 × 256 bp)"),
    ("gotoh_align_200x128", "Affine-gap Gotoh scores (200 × 128 bp)"),
    ("tanimoto_256x8192", "2048-bit Tanimoto 1-NN (256 × 8,192)"),
    ("kabsch_rmsd_2000x128", "Batched Kabsch 3D RMSD (2,000 × 128)"),
    ("bam_pileup_2m", "6-channel BAM pileup (2M reads)"),
    ("patro_longread_rna", workloads.get("patro_longread_rna", {}).get("label", "SSHash + delta-map RNA")),
  ]

  panels = [(key, title) for key, title in panels if key in workloads]
  W, H = 960, 560
  cols, rows = 2, 3
  pad_x, pad_y = 24, 58
  cell_w = (W - pad_x * 2 - 24) / cols
  cell_h = (H - pad_y - 36) / rows

  def color_for(name: str) -> str:
    if name.startswith("Parakeet (multicore)"):
      return "#0d9488"
    if name.startswith("Parakeet"):
      return "#14b8a6"
    if "edlib" in name or "RDKit" in name:
      return "#2563eb"
    if "Biopython" in name or "Biotite" in name:
      return "#7c3aed"
    return "#64748b"

  lines = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
    '<rect width="100%" height="100%" fill="#ffffff"/>',
    f'<text x="{pad_x}" y="26" font-family="Inter, -apple-system, sans-serif" font-size="16" font-weight="700" fill="#0f172a">Bioinformatics Head-to-Head Benchmarks (Lower is Better)</text>',
    f'<text x="{pad_x}" y="44" font-family="Inter, -apple-system, sans-serif" font-size="11" fill="#475569">{report["machine"]} | Python {report["python"]} | Parakeet {report["parakeet"]} | n={report["repeats"]} warmed replicates (median, IQR, individual dots)</text>',
  ]

  for idx, (key, title) in enumerate(panels):
    col = idx % cols
    row = idx // cols
    x0 = pad_x + col * (cell_w + 24)
    y0 = pad_y + row * cell_h
    wdata = workloads[key]
    arms = [(name, arm) for name, arm in wdata["arms"].items() if arm.get("samples_ms")]
    if not arms:
      continue
    max_med = max(a["median_ms"] for _, a in arms)
    all_s = [s for _, a in arms for s in a["samples_ms"]]
    max_val = max(max_med * 1.18, float(np.percentile(all_s, 92)), 1e-3)

    lines.append(
      f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{cell_w:.1f}" height="{cell_h - 14:.1f}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>'
    )
    lines.append(
      f'<text x="{x0 + 12:.1f}" y="{y0 + 20:.1f}" font-family="Inter, -apple-system, sans-serif" font-size="12" font-weight="700" fill="#0f172a">{title}</text>'
    )

    bar_left = x0 + 174
    bar_max_w = cell_w - 282
    step_y = min(28, (cell_h - 46) / max(1, len(arms)))
    for i, (arm_name, stats) in enumerate(arms):
      cy = y0 + 42 + i * step_y
      med = stats["median_ms"]
      iqr = stats["iqr_ms"]
      bw = max(2.0, min(bar_max_w, (med / max_val) * bar_max_w))
      col_hex = color_for(arm_name)
      lines.append(
        f'<text x="{bar_left - 8:.1f}" y="{cy + 4:.1f}" text-anchor="end" font-family="Inter, -apple-system, sans-serif" font-size="10.2" fill="#334155">{arm_name}</text>'
      )
      lines.append(
        f'<rect x="{bar_left:.1f}" y="{cy - 7:.1f}" width="{bw:.1f}" height="14" rx="3" fill="{col_hex}" fill-opacity="0.82"/>'
      )
      # Replicate dots (clamped to axis right edge)
      for s in stats["samples_ms"]:
        sx = bar_left + min(bar_max_w, (s / max_val) * bar_max_w)
        lines.append(f'<circle cx="{sx:.1f}" cy="{cy:.1f}" r="1.8" fill="#0f172a" fill-opacity="0.45"/>')
      val_txt = f"{med:.2f} ms" if med >= 1.0 else f"{med:.3f} ms"
      if "mbp_per_s" in stats:
        val_txt += f" ({stats['mbp_per_s']:.0f} Mbp/s)"
      elif iqr > 0:
        val_txt += f" (±{iqr:.2f})"
      lines.append(
        f'<text x="{bar_left + bw + 6:.1f}" y="{cy + 4:.1f}" font-family="ui-monospace, Menlo, monospace" font-size="9.3" font-weight="600" fill="#0f172a">{val_txt}</text>'
      )

  lines.append("</svg>")
  svg_path.parent.mkdir(parents=True, exist_ok=True)
  svg_path.write_text("\n".join(lines) + "\n")


def _bench_gpu(fn, repeats: int = 5, warmup: int = 2, *, sync, check=None) -> dict:
  """Measure GPU first-call (compile + run) time, verify accuracy, and record warmed replicates."""
  out, first_s, compilation = time_first_call(fn, lambda _: sync())
  if check is not None:
    check(out)
  if first_s <= 2.0:
    for _ in range(max(0, warmup - 1)):
      fn()
      sync()
  eff_repeats = max(1, int(repeats))
  samples = []
  while len(samples) < eff_repeats:
    t1 = time.perf_counter()
    fn()
    sync()
    dt = time.perf_counter() - t1
    samples.append(dt * 1e3)
    if len(samples) == 1:
      if dt > 10.0:
        eff_repeats = 1
      elif dt > 2.0:
        eff_repeats = min(eff_repeats, 2)
  samples.sort()
  med = float(np.median(samples))
  q25, q75 = float(np.percentile(samples, 25)), float(np.percentile(samples, 75))
  return {
    "first_call_compilation": compilation,
    "first_call_s": round(first_s, 4),
    "median_ms": round(med, 4),
    "iqr_ms": round(q75 - q25, 4),
    "samples_ms": [round(x, 4) for x in samples],
  }


def run_gpu(repeats: int = 5, fasta_path=None, *, scale: str = "default") -> dict:
  """Run GPU-natural data-parallel bioinformatics workloads on NVIDIA CUDA at exact CPU-matched shapes."""
  import cupy as cp

  parakeet_only = parakeet_only_mode()
  par.config.device_fallback = "error"
  par.config.device_threshold = 1
  par.config.tensor_cores = True
  cp_sync = cp.cuda.Stream.null.synchronize
  results: dict[str, dict] = {}

  def _try_arm(arms: dict, name: str, fn, *, sync, check=None):
    if parakeet_only and not name.startswith("Parakeet"):
      return
    try:
      if name.startswith("Parakeet"):
        from parakeet.backends.cuda import CudaDevice

        device = CudaDevice.get()
        launches = []

        def measured():
          before = device.launches
          result = fn()
          delta = device.launches - before
          if delta <= 0:
            raise RuntimeError("the explicit CUDA arm issued no CUDA kernel")
          launches.append(delta)
          return result

        arms[name] = _bench_gpu(measured, repeats, sync=sync, check=check)
        arms[name]["launches_per_sample"] = launches[-repeats:]
      else:
        arms[name] = _bench_gpu(fn, repeats, sync=sync, check=check)
    except Exception as exc:  # noqa: BLE001
      arms[name] = {"error": f"{type(exc).__name__}: {exc}"}
      print(f"  [skip {name}: {type(exc).__name__}: {exc}]", flush=True)

  torch = None
  try:
    import torch as _torch

    if _torch.cuda.is_available():
      torch = _torch
  except ImportError:
    pass

  jax = None
  jnp = None
  try:
    import jax as _jax
    import jax.numpy as _jnp

    _jax.config.update("jax_enable_x64", True)
    if any(d.platform == "gpu" for d in _jax.devices()):
      jax, jnp = _jax, _jnp
  except ImportError:
    pass

  # 1. Myers 64-bit Edit Distance
  bio_cfg = inputs.scale_config(scale)
  n_ed, L_ed = bio_cfg["n_edit"], bio_cfg["l_edit"]
  pats, txts = inputs.paired_sequences(n_ed, L_ed, 0.10, 156)
  ref_ed = _batched_myers(pats, txts, _backend="multicore")
  d_pats, d_txts = par.to_device(pats, backend="cuda"), par.to_device(txts, backend="cuda")
  ed_arms: dict[str, dict] = {}
  _try_arm(
    ed_arms,
    "Parakeet (Myers 64-bit)",
    lambda: _batched_myers(d_pats, d_txts, _backend="cuda"),
    sync=cp_sync,
    check=lambda out: np.testing.assert_array_equal(np.asarray(out), ref_ed),
  )
  _try_arm(
    ed_arms,
    "Parakeet (naive DP)",
    lambda: _batched_edit_dp(d_pats, d_txts, _backend="cuda"),
    sync=cp_sync,
    check=lambda out: np.testing.assert_array_equal(np.asarray(out), ref_ed),
  )
  import pandas as pd
  from biotite.sequence import NucleotideSequence

  def texts(rows):
    return [bytes(row).decode("ascii") for row in rows]

  def gpu(inputs_):
    return tuple(par.to_device(x, backend="cuda") for x in inputs_)

  def native_arm(arms, name, call, reference):
    _try_arm(
      arms,
      "Parakeet (" + name + ")",
      call,
      sync=cp_sync,
      check=lambda out: np.testing.assert_allclose(np.asarray(out), reference, rtol=1e-7, atol=1e-8),
    )

  text_a, text_b = texts(pats), texts(txts)
  series_a, series_b = (pd.Series(rows, dtype="string[pyarrow]") for rows in (text_a, text_b))
  native_arm(ed_arms, "list[str] to result", lambda: inputs.edit_rows(text_a, text_b, _backend="cuda"), ref_ed)
  native_arm(
    ed_arms, "pandas Arrow strings to result", lambda: inputs.edit_series(series_a, series_b, _backend="cuda"), ref_ed
  )

  from benchmarks import bio_gpu_kernels

  cp_pats, cp_txts = cp.asarray(pats, dtype=cp.uint8), cp.asarray(txts, dtype=cp.uint8)
  _cp_myers = bio_gpu_kernels.build_myers_cuda()
  _try_arm(
    ed_arms,
    "CuPy RawKernel (Myers 64-bit)",
    lambda: _cp_myers(cp_pats, cp_txts),
    sync=cp_sync,
    check=lambda out: np.testing.assert_array_equal(out.get(), ref_ed),
  )

  n_al, L_al = bio_cfg["n_gotoh"], bio_cfg["l_gotoh"]
  sa, sb = inputs.paired_sequences(n_al, L_al, 0.12, 260)
  da, db = gpu((sa, sb))
  native_a, native_b = ([NucleotideSequence(v) for v in texts(group)] for group in (sa, sb))
  scores = _batched_gotoh_naive(sa, sb, _backend="multicore")
  gotoh = {}
  native_arm(gotoh, "score-only", lambda: _batched_gotoh_naive(da, db, _backend="cuda"), scores)
  _try_arm(
    gotoh,
    "Parakeet (full traceback)",
    lambda: _batched_gotoh_scores(da, db, _backend="cuda"),
    sync=cp_sync,
    check=lambda out: _check_gotoh_traceback(out, sa, sb, scores),
  )
  native_arm(
    gotoh, "Biotite sequences to score", lambda: inputs.gotoh_symbols(native_a, native_b, _backend="cuda"), scores
  )
  cp_sa, cp_sb = cp.asarray(sa, dtype=cp.uint8), cp.asarray(sb, dtype=cp.uint8)
  _cp_gotoh = bio_gpu_kernels.build_gotoh_cuda()
  _try_arm(
    gotoh,
    "CuPy RawKernel (Gotoh affine DP)",
    lambda: _cp_gotoh(cp_sa, cp_sb),
    sync=cp_sync,
    check=lambda out: np.testing.assert_array_equal(out.get(), scores),
  )
  results["gotoh_align_200x128"] = {"label": f"Affine-gap Gotoh scores ({n_al:,} × {L_al} bp)", "arms": gotoh}
  results["edit_distance_1000x256"] = {"label": f"Edit distance ({n_ed:,} × {L_ed} bp)", "arms": ed_arms}

  # 2. 2048-bit Tanimoto 1-NN
  q_fp, lib_fp = inputs.fingerprints(scale)
  ref_tan_idx = np.asarray(tanimoto_nearest_hit(q_fp, lib_fp, _backend="multicore"))
  d_qfp, d_lfp = par.to_device(q_fp, backend="cuda"), par.to_device(lib_fp, backend="cuda")
  tan_arms: dict[str, dict] = {}
  _try_arm(
    tan_arms,
    "Parakeet (tiled)",
    lambda: tanimoto_nearest_hit(d_qfp, d_lfp, _backend="cuda"),
    sync=cp_sync,
    check=lambda out: np.testing.assert_array_equal(np.asarray(out), ref_tan_idx),
  )
  _try_arm(
    tan_arms,
    "Parakeet (NumPy bitwise_count)",
    lambda: tanimoto_nearest_hit_bitwise_count(d_qfp, d_lfp, _backend="cuda"),
    sync=cp_sync,
    check=lambda out: np.testing.assert_array_equal(np.asarray(out), ref_tan_idx),
  )
  if torch is not None:
    q_bits = np.unpackbits(q_fp.view(np.uint8), axis=1).astype(np.float32)
    l_bits = np.unpackbits(lib_fp.view(np.uint8), axis=1).astype(np.float32)
    tq, tl = torch.as_tensor(q_bits, device="cuda"), torch.as_tensor(l_bits, device="cuda")

    _try_arm(
      tan_arms,
      "PyTorch (float32)",
      lambda: _bio_torch_tanimoto(tq, tl),
      sync=torch.cuda.synchronize,
      check=lambda out: np.testing.assert_array_equal(out.cpu().numpy(), ref_tan_idx),
    )
    torch.compiler.reset()
    _tc_tan_c = torch.compile(_bio_torch_tanimoto)
    _try_arm(
      tan_arms,
      "PyTorch (torch.compile float32)",
      lambda: _tc_tan_c(tq, tl),
      sync=torch.cuda.synchronize,
      check=lambda out: np.testing.assert_array_equal(out.cpu().numpy(), ref_tan_idx),
    )
  if jax is not None:
    q_bits_j = np.unpackbits(q_fp.view(np.uint8), axis=1).astype(np.float32)
    l_bits_j = np.unpackbits(lib_fp.view(np.uint8), axis=1).astype(np.float32)
    jq_fp, jl_fp = jnp.asarray(q_bits_j), jnp.asarray(l_bits_j)

    _jx_tan_gpu = jax.jit(lambda qb, lb: _bio_jax_tanimoto(jnp, qb, lb))

    _try_arm(
      tan_arms,
      "JAX (jit float32)",
      lambda: _jx_tan_gpu(jq_fp, jl_fp).block_until_ready(),
      sync=lambda: None,
      check=lambda out: np.testing.assert_array_equal(np.asarray(out), ref_tan_idx),
    )
  results["tanimoto_256x8192"] = {
    "label": f"2048-bit Tanimoto 1-NN ({len(q_fp):,} × {len(lib_fp):,})",
    "arms": tan_arms,
  }

  # 3. Batched Kabsch 3D RMSD
  p_batch, q_ref = inputs.structure_inputs(scale)
  ref_kabsch = batched_kabsch_rmsd(p_batch, q_ref, _backend="multicore")
  d_pb, d_qr = par.to_device(p_batch, backend="cuda"), par.to_device(q_ref, backend="cuda")
  kabsch_arms: dict[str, dict] = {}
  for label, fn in (
    ("Parakeet (per-structure map)", batched_kabsch_rmsd),
    ("Parakeet (comprehension)", batched_kabsch_rmsd_comp),
  ):
    _try_arm(
      kabsch_arms,
      label,
      lambda f=fn: f(d_pb, d_qr, _backend="cuda"),
      sync=cp_sync,
      check=lambda out: np.testing.assert_allclose(np.asarray(out), ref_kabsch, atol=1e-5, rtol=1e-5),
    )
  stack, reference = inputs.structure(p_batch), inputs.structure(q_ref)
  native_arm(
    kabsch_arms, "Biotite atoms to result", lambda: inputs.structure_rmsd(stack, reference, _backend="cuda"), ref_kabsch
  )
  if torch is not None:
    tp, tq = torch.as_tensor(p_batch, device="cuda"), torch.as_tensor(q_ref, device="cuda")

    _try_arm(
      kabsch_arms,
      "PyTorch (batched SVD)",
      lambda: _bio_torch_kabsch(torch, tp, tq),
      sync=torch.cuda.synchronize,
      check=lambda out: np.testing.assert_allclose(out.cpu().numpy(), ref_kabsch, atol=1e-5, rtol=1e-5),
    )
  if jax is not None:
    jp_g, jq_g = jnp.asarray(p_batch), jnp.asarray(q_ref)

    _jx_kabsch_gpu = jax.jit(lambda pb, qr: _bio_jax_kabsch(jnp, pb, qr))

    _try_arm(
      kabsch_arms,
      "JAX (jit batched SVD)",
      lambda: _jx_kabsch_gpu(jp_g, jq_g).block_until_ready(),
      sync=lambda: None,
      check=lambda out: np.testing.assert_allclose(np.asarray(out), ref_kabsch, atol=1e-5, rtol=1e-5),
    )
  results["kabsch_rmsd_2000x128"] = {
    "label": f"Batched Kabsch 3D RMSD ({len(p_batch):,} × {len(q_ref)} CA)",
    "arms": kabsch_arms,
  }

  # 4. 6-channel BAM pileup
  contig_len = inputs.PILEUP_CONTIG_LEN
  ref_pos, base_code, phred_q, is_rev = inputs.pileup_inputs(scale)
  ref_pile = single_pass_pileup(ref_pos, base_code, phred_q, is_rev, contig_len, _backend="multicore")
  d_pile = tuple(par.to_device(x, backend="cuda") for x in (ref_pos, base_code, phred_q, is_rev))
  pile_arms: dict[str, dict] = {}
  _try_arm(
    pile_arms,
    "Parakeet (parallel pileup)",
    lambda: single_pass_pileup(*d_pile, contig_len, _backend="cuda"),
    sync=cp_sync,
    check=lambda out: np.testing.assert_array_equal(np.asarray(out), ref_pile),
  )
  _try_arm(
    pile_arms,
    "Parakeet (NumPy np.add.at)",
    lambda: single_pass_pileup_add_at(*d_pile, contig_len, _backend="cuda"),
    sync=cp_sync,
    check=lambda out: np.testing.assert_array_equal(np.asarray(out), np.asarray(ref_pile)),
  )
  if torch is not None:
    trp, tbc, tpq, trev = (torch.as_tensor(x, device="cuda") for x in (ref_pos, base_code, phred_q, is_rev))
    tones = torch.ones_like(trp)

    _try_arm(
      pile_arms,
      "PyTorch (scatter_add)",
      lambda: _bio_torch_pileup(torch, trp, tbc, tpq, trev, tones, contig_len),
      sync=torch.cuda.synchronize,
      check=lambda out: np.testing.assert_array_equal(out.cpu().numpy(), ref_pile),
    )
  if jax is not None:
    jrp, jbc, jpq, jrev = (jnp.asarray(x) for x in (ref_pos, base_code, phred_q, is_rev))

    _jx_pile_gpu = jax.jit(lambda rp, bc, pq, rv: _bio_jax_pileup(jnp, rp, bc, pq, rv, contig_len))

    _try_arm(
      pile_arms,
      "JAX (jit scatter)",
      lambda: _jx_pile_gpu(jrp, jbc, jpq, jrev).block_until_ready(),
      sync=lambda: None,
      check=lambda out: np.testing.assert_array_equal(np.asarray(out), ref_pile),
    )
  n_pile_lbl = f"{len(ref_pos) // 1_000_000}M" if len(ref_pos) % 1_000_000 == 0 else f"{len(ref_pos):,}"
  results["bam_pileup_2m"] = {"label": f"6-channel BAM pileup ({n_pile_lbl} reads)", "arms": pile_arms}

  # 5. Backbone Ramachandran Dihedrals
  bb_N, bb_CA, bb_C = inputs.backbones(scale)
  ref_phi, ref_psi = dihedral_backbone_comp(bb_N, bb_CA, bb_C, _backend="multicore")
  d_bb = tuple(par.to_device(x, backend="cuda") for x in (bb_N, bb_CA, bb_C))
  dih_arms: dict[str, dict] = {}
  for label, fn in (
    ("Parakeet (per-chain loop)", dihedral_backbone_par),
    ("Parakeet (comprehension)", dihedral_backbone_comp),
    ("Parakeet (array expressions)", dihedral_backbone_numpy),
  ):
    _try_arm(
      dih_arms,
      label,
      lambda f=fn: f(*d_bb, _backend="cuda"),
      sync=cp_sync,
      check=lambda out: (
        np.testing.assert_allclose(np.asarray(out[0]), ref_phi, atol=1e-6, rtol=1e-6),
        np.testing.assert_allclose(np.asarray(out[1]), ref_psi, atol=1e-6, rtol=1e-6),
      ),
    )
  stack_bb = inputs.structure(np.stack((bb_N, bb_CA, bb_C), axis=2).reshape(len(bb_N), -1, 3))
  native_arm(
    dih_arms, "Biotite atoms to result", lambda: inputs.angles_atoms(stack_bb, _backend="cuda"), (ref_phi, ref_psi)
  )
  if torch is not None:
    tN, tCA, tC = (torch.as_tensor(x, device="cuda") for x in (bb_N, bb_CA, bb_C))

    def _tc_rama(n_a, ca_a, c_a):
      return _bio_torch_ramachandran(torch, n_a, ca_a, c_a)

    _try_arm(
      dih_arms,
      "PyTorch (vectorized)",
      lambda: _tc_rama(tN, tCA, tC),
      sync=torch.cuda.synchronize,
      check=lambda out: (
        np.testing.assert_allclose(out[0].cpu().numpy(), ref_phi, atol=1e-6, rtol=1e-6),
        np.testing.assert_allclose(out[1].cpu().numpy(), ref_psi, atol=1e-6, rtol=1e-6),
      ),
    )
    torch.compiler.reset()
    _tc_rama_c = torch.compile(_tc_rama)
    _try_arm(
      dih_arms,
      "PyTorch (torch.compile)",
      lambda: _tc_rama_c(tN, tCA, tC),
      sync=torch.cuda.synchronize,
      check=lambda out: (
        np.testing.assert_allclose(out[0].cpu().numpy(), ref_phi, atol=1e-6, rtol=1e-6),
        np.testing.assert_allclose(out[1].cpu().numpy(), ref_psi, atol=1e-6, rtol=1e-6),
      ),
    )
  if jax is not None:
    jN, jCA, jC = (jnp.asarray(x) for x in (bb_N, bb_CA, bb_C))

    _jx_rama = jax.jit(lambda n_a, ca_a, c_a: _bio_jax_ramachandran(jnp, n_a, ca_a, c_a))

    _try_arm(
      dih_arms,
      "JAX (jit)",
      lambda: tuple(a.block_until_ready() for a in _jx_rama(jN, jCA, jC)),
      sync=lambda: None,
      check=lambda out: (
        np.testing.assert_allclose(np.asarray(out[0]), ref_phi, atol=1e-6, rtol=1e-6),
        np.testing.assert_allclose(np.asarray(out[1]), ref_psi, atol=1e-6, rtol=1e-6),
      ),
    )
  results["ramachandran_500x256"] = {
    "label": f"Backbone Ramachandran dihedrals ({bb_N.shape[0]:,} × {bb_N.shape[1]})",
    "arms": dih_arms,
  }

  # 6. C-alpha Contact Map
  coords = inputs.contact_input(scale)
  cutoff = 8.0
  ref_ci, ref_cj = contact_map_comp(coords, cutoff, _backend="multicore")
  ref_edges = (np.asarray(ref_ci), np.asarray(ref_cj))
  d_coords = par.to_device(coords, backend="cuda")
  cm_arms: dict[str, dict] = {}
  for label, fn in (
    ("Parakeet (cell list)", contact_map_cell_list),
    ("Parakeet (comprehension)", contact_map_comp),
    ("Parakeet (pair filter)", contact_map_filter_pairs),
  ):
    _try_arm(
      cm_arms,
      label,
      lambda f=fn: f(d_coords, cutoff, _backend="cuda"),
      sync=cp_sync,
      check=lambda out: assert_contact_edges(out, ref_edges, len(coords)),
    )
  atoms = inputs.structure(coords)
  _try_arm(
    cm_arms,
    "Parakeet (Biotite atoms to result)",
    lambda: inputs.contact_atoms(atoms, cutoff, _backend="cuda"),
    sync=cp_sync,
    check=lambda out: assert_contact_edges(out, ref_edges, len(coords)),
  )
  if torch is not None:
    tc = torch.as_tensor(coords, device="cuda")

    _try_arm(
      cm_arms,
      "PyTorch (cdist + nonzero)",
      lambda: _bio_torch_contact_map(torch, tc, cutoff),
      sync=torch.cuda.synchronize,
      check=lambda out: assert_contact_edges((out[0].cpu().numpy(), out[1].cpu().numpy()), ref_edges, len(coords)),
    )
  if jax is not None:
    jc_g = jnp.asarray(coords)

    _jx_cm_gpu = jax.jit(lambda pts: _bio_jax_contact_mask(jnp, pts, cutoff))

    _try_arm(
      cm_arms,
      "JAX (jit pairwise + nonzero)",
      lambda: tuple(a.block_until_ready() for a in jnp.nonzero(_jx_cm_gpu(jc_g))),
      sync=lambda: None,
      check=lambda out: assert_contact_edges((np.asarray(out[0]), np.asarray(out[1])), ref_edges, len(coords)),
    )
  results["contact_map_4096"] = {"label": f"C-alpha contact map ({len(coords):,} atoms, d < 8 Å)", "arms": cm_arms}

  reads, quals = inputs.fastq_dataset()
  pairs = inputs.fastq_text(reads, quals)
  expected = fastq_kmers_rolling(reads, quals, 25.0, 21, _backend="multicore")
  device_reads = par.RaggedArray(*gpu((reads.values, reads.offsets)))
  device_quals = par.RaggedArray(*gpu((quals.values, quals.offsets)))
  fastq = {}
  native_arm(
    fastq,
    "rolling hash",
    lambda: fastq_kmers_rolling(device_reads, device_quals, 25.0, 21, _backend="cuda"),
    expected,
  )
  native_arm(
    fastq,
    "read comprehension",
    lambda: fastq_kmers_comp(device_reads, device_quals, 25.0, 21, _backend="cuda"),
    expected,
  )
  native_arm(fastq, "FASTQ text pairs to result", lambda: inputs.fastq_pairs(pairs, "cuda"), expected)
  cp_fq_v, cp_fq_o, cp_fq_q = (
    cp.asarray(reads.values, dtype=cp.uint8),
    cp.asarray(reads.offsets, dtype=cp.int64),
    cp.asarray(quals.values, dtype=cp.uint8),
  )
  _cp_fastq = bio_gpu_kernels.build_fastq_kmers_cuda()
  _try_arm(
    fastq,
    "CuPy RawKernel (rolling 21-mer)",
    lambda: _cp_fastq(cp_fq_v, cp_fq_o, cp_fq_q, 25.0, 21),
    sync=cp_sync,
    check=lambda out: _assert_eq(out, expected),
  )
  results["fastq_kmers_10k"] = {
    "label": f"FASTQ Q25 filter + canonical 21-mers ({len(reads) // 1000}k reads)",
    "arms": fastq,
  }

  idx, long_reads, ds_name = longread_dataset(fasta_path)
  args = inputs.longread_arguments(idx)
  expected_long = inputs.numba_unitig_mapper(idx)(long_reads)

  def check_long(out):
    for observed, reference in zip(out, expected_long, strict=True):
      np.testing.assert_array_equal(np.asarray(observed), reference)

  long_text = [bytes(np.frombuffer(b"ACGT", np.uint8)[row]).decode("ascii") for row in long_reads]
  long_arms = {}
  # Both start at the host and include boundary transfers. The first uses existing numeric codes.
  _try_arm(
    long_arms,
    "Parakeet (packed input to result)",
    lambda: stream_map_long_reads(long_reads, *args, _backend="cuda"),
    sync=cp_sync,
    check=check_long,
  )
  _try_arm(
    long_arms,
    "Parakeet (list[str] to result)",
    lambda: stream_map_long_reads(inputs.ascii_to_two_bit(long_text, _backend="cuda"), *args, _backend="cuda"),
    sync=cp_sync,
    check=check_long,
  )
  _cp_patro = bio_gpu_kernels.build_patro_cuda(idx)
  _try_arm(
    long_arms,
    "CuPy RawKernel (unitig scoring)",
    lambda: _cp_patro(long_reads),
    sync=cp_sync,
    check=check_long,
  )
  results["patro_longread_rna"] = {"label": "SSHash + delta-map long-read RNA", "dataset": ds_name, "arms": long_arms}

  tx, sr, truth = make_rnaseq_dataset(n_genes=40, isoforms_per_gene=3, n_reads=100_000, read_len=100, seed=7)
  kidx = build_kmer_tx_index(tx, k=21)
  quant_args = tuple(kidx[key] for key in ("ht", "post_offs", "post_tx", "eff_lens", "n_tx"))
  abundances_rolling = rnaseq_quant_kmer_em_rolling(sr, *quant_args, _backend="multicore")
  abundances_kmer = rnaseq_quant_kmer_em(sr, *quant_args, _backend="multicore")
  assert np.corrcoef(truth, abundances_rolling)[0, 1] >= 0.985
  assert np.corrcoef(truth, abundances_kmer)[0, 1] >= 0.985
  seq_text = texts(sr)
  quant = {}

  def _check_quant(expected):
    def _chk(out):
      arr = np.asarray(out)
      np.testing.assert_allclose(arr, expected, rtol=1e-7, atol=1e-8)
      assert np.corrcoef(truth, arr)[0, 1] >= 0.985

    return _chk

  _try_arm(
    quant,
    "Parakeet (rolling EC + EM)",
    lambda: rnaseq_quant_kmer_em_rolling(sr, *quant_args, _backend="cuda"),
    sync=cp_sync,
    check=_check_quant(abundances_rolling),
  )
  _try_arm(
    quant,
    "Parakeet (k-mer + EM)",
    lambda: rnaseq_quant_kmer_em(sr, *quant_args, _backend="cuda"),
    sync=cp_sync,
    check=_check_quant(abundances_kmer),
  )
  native_arm(
    quant,
    "list[str] to abundance",
    lambda: inputs.quant_rows(seq_text, sr.shape[1], *quant_args, _backend="cuda"),
    abundances_rolling,
  )
  _cp_quant = bio_gpu_kernels.build_rnaseq_em_cuda(kidx)
  _try_arm(
    quant,
    "CuPy RawKernel (rolling EC + EM)",
    lambda: _cp_quant(sr),
    sync=cp_sync,
    check=_check_quant(abundances_rolling),
  )
  results["rnaseq_quant_100k"] = {
    "label": "RNA-seq transcript quantification (100k reads × 120 isoforms)",
    "arms": quant,
  }

  dev_name = str(cp.cuda.runtime.getDeviceProperties(0)["name"].decode("utf-8", errors="replace"))
  return {
    "device": "cuda",
    "machine": dev_name,
    "python": platform.python_version(),
    "numpy": np.__version__,
    "parakeet": par.__version__,
    "repeats": repeats,
    "workloads": results,
  }


def assert_contact_edges(out, reference, n_atoms: int) -> None:
  """Compare every edge, accounting for directed CSR vs. upper-triangle COO."""
  i, j = reference
  if isinstance(out, par.RaggedArray):
    offsets, dst = np.asarray(out.offsets), np.asarray(out.values)
    np.testing.assert_equal(offsets.shape, (n_atoms + 1,))
    np.testing.assert_equal(offsets[[0, -1]], [0, len(dst)])
    src = np.repeat(np.arange(n_atoms), np.diff(offsets))
    i, j = np.concatenate((i, j)), np.concatenate((j, i))
  else:
    src, dst = (np.asarray(col) for col in out)
  edges = np.ravel_multi_index((src, dst), (n_atoms, n_atoms))
  np.testing.assert_array_equal(np.sort(edges), np.sort(i * n_atoms + j))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
  ap.add_argument("--scale", choices=("default", "suite"), default="default")
  ap.add_argument("--fasta", default="/tmp/real_human_isoforms.fa")
  ap.add_argument("--repeats", type=int, default=5)
  ap.add_argument("--threads", type=int, default=None)
  ap.add_argument("--json", default=None)
  ap.add_argument("--svg", default=None)
  args = ap.parse_args()
  if args.threads is not None:
    os.environ["PARAKEET_NUM_THREADS"] = str(args.threads)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    par.config.num_threads = args.threads
    try:
      import numba

      numba.set_num_threads(args.threads)
    except ImportError:
      pass
    try:
      import torch

      torch.set_num_threads(args.threads)
    except ImportError:
      pass

  report = (
    run_gpu(repeats=args.repeats, fasta_path=args.fasta, scale=args.scale)
    if args.device == "cuda"
    else run_all(args.fasta, repeats=args.repeats, scale=args.scale)
  )
  print(
    f"\nMachine: {report['machine']} | device={args.device} | Python {report['python']} | Parakeet {report['parakeet']}\n"
  )
  for _key, w in report["workloads"].items():
    print(f"=== {w['label']} ===")
    for name, s in w["arms"].items():
      if "median_ms" not in s:
        continue
      extra = f"  ({s['mbp_per_s']} Mbp/s)" if "mbp_per_s" in s else ""
      print(f"  {name:32s}: median={s['median_ms']:8.3f} ms   IQR={s['iqr_ms']:6.3f} ms{extra}")
  if args.json:
    p = pathlib.Path(args.json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote JSON -> {p}")
  if args.svg:
    p = pathlib.Path(args.svg)
    write_svg(report, p)
    print(f"Wrote SVG  -> {p}")
  failures = [
    f"{workload} / {name}: {arm['error']}"
    for workload, w in report["workloads"].items()
    for name, arm in w["arms"].items()
    if "error" in arm
  ]
  if failures:
    raise SystemExit("\n".join(failures))


if __name__ == "__main__":
  main()
