import numpy as np
import pytest

import parakeet as par
from benchmarks import bio_inputs as inputs


def test_text_pandas_and_symbols_share_outputs():
  pd = pytest.importorskip("pandas")
  pytest.importorskip("pyarrow")
  seq = pytest.importorskip("biotite.sequence")
  a, b = ["A", "CA", "GT"], ["A", "T", "GA"]
  assert inputs.edit_rows(a, b).tolist() == [0, 2, 1]
  np.testing.assert_array_equal(
    inputs.edit_series(pd.Series(a, dtype="string[pyarrow]"), pd.Series(b, dtype="string[pyarrow]")),
    inputs.edit_rows(a, b),
  )
  syms = lambda rows: [seq.NucleotideSequence(s) for s in rows]
  np.testing.assert_array_equal(inputs.gotoh_symbols(syms(a), syms(b)), inputs.gotoh_rows(a, b))
  codes = inputs.ascii_to_two_bit(a)
  assert codes.values.tolist() == [0, 1, 0, 2, 3]


def test_native_atom_geometry_matches_same_coordinates():
  pytest.importorskip("biotite.structure")
  rng = np.random.default_rng(9)
  coords = rng.normal(size=(2, 12, 3)).astype(np.float32)
  stack = inputs.structure(coords)
  ref = inputs.structure(coords[0])
  np.testing.assert_allclose(
    inputs.structure_rmsd(stack, ref),
    inputs.batched_kabsch_rmsd(coords.astype(float), coords[0].astype(float)),
    atol=1e-6,
  )
  angles = inputs.angles_atoms(stack)
  canon = inputs.dihedral_backbone_numpy(*(coords[:, i::3].astype(float) for i in range(3)))
  for a, b in zip(angles, canon, strict=True):
    np.testing.assert_allclose(a, b, atol=1e-8)


def test_numba_unitig_reference_matches_all_outputs():
  pytest.importorskip("numba")
  from examples.patro_longread_rna import build_unitig_sshash_index, stream_map_long_reads

  seqs = [b"ACGCATGTAGTACCGTAAGGACTT", b"CACAGCGTCACACGTAAGGACTT"]
  idx = build_unitig_sshash_index(seqs, k=15, m=9)
  reads = inputs.ascii_to_two_bit([x.decode("ascii") for x in seqs] + ["A", "TTTTTTTTTTTTTTTTTTTT"])
  a = stream_map_long_reads(reads, *inputs.longread_arguments(idx))
  b = inputs.numba_unitig_mapper(idx)(reads)
  for x, y in zip(a, b, strict=True):
    np.testing.assert_array_equal(x, y)


def test_fastq_boundary_decodes_phred_scores():
  reads = ["ACGTACGTACGTACGTACGTAC", "TTTTTTTTTTTTTTTTTTTTTT"]
  qual = ["I" * len(reads[0]), "!" * len(reads[1])]
  expected = inputs.fastq_kmers_rolling(
    par.RaggedArray.from_sequences([np.frombuffer(x.encode(), np.uint8) for x in reads]),
    par.RaggedArray.from_sequences([np.frombuffer(q.encode(), np.uint8) - 33 for q in qual]),
    25.0,
    21,
  )
  assert inputs.fastq_pairs(list(zip(reads, qual, strict=True))) == expected


def test_nested_conditional_reduction_uses_local_indices():
  @par.jit
  def means(values, offsets):
    shifted = values + 17

    def row(i):
      start, stop = offsets[i], offsets[i + 1]
      if start == stop:
        return -1
      return np.sum(shifted[start:stop]) // (stop - start)

    return par.imap(row, len(offsets) - 1)

  values = np.array([0, 4, 8, 12], dtype=np.int64)
  offsets = np.array([0, 2, 2, 3, 4, 4], dtype=np.int64)
  np.testing.assert_array_equal(means(values, offsets), [19, -1, 25, 29, -1])
