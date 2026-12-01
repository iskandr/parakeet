"""Unit tests for extended bioinformatics & structural biology kernels in examples/bio_extended.py."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from examples.bio_extended import (
  build_kmer_tx_index,
  contact_map_cell_list,
  contact_map_comp,
  contact_map_filter_pairs,
  contact_map_loop,
  dihedral_backbone_comp,
  dihedral_backbone_loop,
  dihedral_backbone_numpy,
  dihedral_backbone_par,
  em_quantify_from_classes,
  fastq_kmers_comp,
  fastq_kmers_loop,
  fastq_kmers_rolling,
  make_rnaseq_dataset,
  rnaseq_quant_kmer_em,
  rnaseq_quant_kmer_em_rolling,
)


def _ref_dihedral_np(p0, p1, p2, p3):
  b1 = p1 - p0
  b2 = p2 - p1
  b3 = p3 - p2
  n1 = np.cross(b1, b2)
  n2 = np.cross(b2, b3)
  u2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
  m1 = np.cross(u2, n1)
  return np.arctan2(np.sum(m1 * n2, axis=-1), np.sum(n1 * n2, axis=-1))


def test_signed_dihedral_reflects_handedness():
  from examples.bio_extended import _dihedral_scalar, _dihedral_vec_np

  points = np.array([[0.0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 0, 1]])
  for z in (-1, 1):
    points[-1, -1] = z
    np.testing.assert_allclose(_dihedral_scalar(*points), z * np.pi / 2)
    np.testing.assert_allclose(_dihedral_vec_np(*points), z * np.pi / 2)


def test_ramachandran_dihedrals_all_styles():
  rng = np.random.default_rng(1)
  N = rng.standard_normal((6, 24, 3))
  CA = N + np.array([1.46, 0.0, 0.0]) + 0.1 * rng.standard_normal((6, 24, 3))
  C = CA + np.array([0.5, 1.4, 0.2]) + 0.1 * rng.standard_normal((6, 24, 3))
  ref_phi = _ref_dihedral_np(C[:, :-1], N[:, 1:], CA[:, 1:], C[:, 1:])
  ref_psi = _ref_dihedral_np(N[:, :-1], CA[:, :-1], C[:, :-1], N[:, 1:])

  for fn in (dihedral_backbone_numpy, dihedral_backbone_comp, dihedral_backbone_par, dihedral_backbone_loop):
    phi, psi = fn(N, CA, C)
    np.testing.assert_allclose(phi, ref_phi, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(psi, ref_psi, rtol=1e-12, atol=1e-12)


def test_contact_map_all_styles_and_empty():
  rng = np.random.default_rng(2)
  coords = rng.uniform(0.0, 25.0, size=(128, 3))
  d2 = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1)
  ref_s, ref_d = np.nonzero(np.triu(d2 < 64.0, k=1))
  ref_pairs = sorted(zip(ref_s.tolist(), ref_d.tolist()))

  for fn in (contact_map_comp, contact_map_cell_list, contact_map_loop):
    s, d = fn(coords, 8.0)
    assert sorted(zip(s.tolist(), d.tolist())) == ref_pairs

  fp = contact_map_filter_pairs(coords, 8.0)
  assert len(fp.values) == 2 * len(ref_pairs)

  # Empty coordinates edge case across all styles
  empty_pts = np.empty((0, 3), dtype=np.float64)
  for fn in (contact_map_comp, contact_map_cell_list, contact_map_loop):
    es, ed = fn(empty_pts, 8.0)
    assert len(es) == 0 and len(ed) == 0


def test_contact_benchmark_validates_both_edge_representations():
  from benchmarks.bio_head_to_head import assert_contact_edges

  reference = np.array([0, 1]), np.array([1, 2])
  offsets = np.array([0, 1, 3, 4])
  assert_contact_edges(reference, reference, 3)
  assert_contact_edges(par.RaggedArray(np.array([1, 0, 2, 1]), offsets), reference, 3)
  with pytest.raises(AssertionError):
    assert_contact_edges(par.RaggedArray(np.array([2, 0, 2, 1]), offsets), reference, 3)


def test_fastq_filter_and_canonical_kmers_all_styles():
  rng = np.random.default_rng(3)
  alph = np.frombuffer(b"ACGT", dtype=np.uint8)
  seqs = [alph[rng.integers(0, 4, size=int(rng.integers(50, 120)))] for _ in range(120)]
  quals = [rng.integers(12, 40, size=len(s), dtype=np.uint8) for s in seqs]
  r_rag = par.RaggedArray.from_sequences(seqs)
  q_rag = par.RaggedArray.from_sequences(quals)

  # Pure Python reference
  b2 = {ord("A"): 0, ord("C"): 1, ord("G"): 2, ord("T"): 3}
  k = 15
  ref_kmers = []
  for s, q in zip(seqs, quals):
    if float(np.mean(q)) >= 25.0:
      for j in range(len(s) - k + 1):
        fwd = 0
        rev = 0
        for t in range(k):
          fwd = (fwd << 2) | b2[int(s[j + t])]
          rev = (rev << 2) | (3 - b2[int(s[j + k - 1 - t])])
        ref_kmers.append(min(fwd, rev))
  ref_tot, ref_uniq = len(ref_kmers), len(set(ref_kmers))

  for fn in (fastq_kmers_comp, fastq_kmers_rolling, fastq_kmers_loop):
    got_tot, got_uniq = fn(r_rag, q_rag, 25.0, k)
    assert (got_tot, got_uniq) == (ref_tot, ref_uniq)

  # Edge cases: all reads filtered out, and short reads (len < k)
  short_r = par.RaggedArray.from_sequences([np.frombuffer(b"ACGT", dtype=np.uint8)])
  short_q = par.RaggedArray.from_sequences([np.full(4, 35, dtype=np.uint8)])
  for fn in (fastq_kmers_comp, fastq_kmers_rolling, fastq_kmers_loop):
    assert fn(r_rag, q_rag, 99.0, k) == (0, 0)
    assert fn(short_r, short_q, 20.0, k) == (0, 0)


def test_rnaseq_pseudoalign_em_quantification_accuracy():
  tx_seqs, reads_arr, true_counts = make_rnaseq_dataset(n_genes=8, isoforms_per_gene=3, n_reads=4000, seed=11)
  kidx = build_kmer_tx_index(tx_seqs, k=21, read_len=reads_arr.shape[1])

  for fn in (rnaseq_quant_kmer_em, rnaseq_quant_kmer_em_rolling):
    est = fn(reads_arr, kidx["ht"], kidx["post_offs"], kidx["post_tx"], kidx["eff_lens"], kidx["n_tx"])
    assert est.shape == true_counts.shape
    r = float(np.corrcoef(est, true_counts)[0, 1])
    assert r > 0.99, f"Expected Pearson r > 0.99, got {r:.4f}"

  # Verify standalone equivalence-class EM helper
  eq_tx = np.array([0, 0, 1, 1], dtype=np.int64)
  eq_offs = np.array([0, 1, 3, 4], dtype=np.int64)
  eq_weights = np.array([30.0, 20.0, 10.0], dtype=np.float64)
  eff_lens = np.array([100.0, 100.0], dtype=np.float64)
  alpha = em_quantify_from_classes(eq_tx, eq_offs, eq_weights, eff_lens, 2, n_iters=40)
  assert np.isclose(alpha.sum(), 60.0, atol=1e-6)
  assert alpha[0] > alpha[1] > 10.0
