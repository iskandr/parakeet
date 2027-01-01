"""Native input boundaries and matched comparators used by the biological suite."""

import numpy as np

import parakeet as par
from examples.bio_algorithms import batched_kabsch_rmsd, gotoh_score_naive, myers_edit_distance
from examples.bio_extended import (
  contact_map_comp,
  dihedral_backbone_numpy,
  fastq_kmers_rolling,
  rnaseq_quant_kmer_em_rolling,
)
from examples.patro_longread_rna import _splitmix64, score_unitig_read


def longread_arguments(index):
  return tuple(
    index[name]
    for name in ("u_vals", "u_offs", "p_tx", "p_pos", "p_offs", "min_table", "b_offs", "b_uid", "b_mpos", "n_tx")
  )


def numba_unitig_mapper(index):
  """Compile the identical per-read score function and parallelize across the same rows."""
  import numba
  from numba.experimental import jitclass
  from numba.extending import register_jitable

  register_jitable(_splitmix64)
  one = numba.njit(score_unitig_read)

  @jitclass([("keys", numba.int64[::1]), ("values", numba.int64[::1]), ("empty", numba.int64)])
  class Table:
    def __init__(self, keys, values, empty):
      self.keys, self.values, self.empty = keys, values, empty

    def get(self, key, default):
      mask = len(self.keys) - 1
      slot = np.int64(_splitmix64(np.uint64(key)) & np.uint64(mask))
      for _ in range(len(self.keys)):
        cur = self.keys[slot]
        if cur == self.empty:
          break
        if cur == key:
          return self.values[slot]
        slot = (slot + 1) & mask
      return default

  raw = index["min_table"]
  table = Table(raw.keys, raw.values, raw.empty_key)

  @numba.njit(parallel=True)
  def batch(values, offsets, uv, uo, pt, pp, po, table, bo, bu, bm, n_tx):
    n = len(offsets) - 1
    top = np.empty(n, np.int64)
    scores = np.empty(n, np.int64)
    counts = np.empty(n, np.int64)
    extensions = np.empty(n, np.int64)
    probes = np.empty(n, np.int64)
    matrix = np.empty((n, n_tx), np.int64)
    for i in numba.prange(n):
      tx, sc, ct, ext, probe, row = one(
        values[offsets[i] : offsets[i + 1]], uv, uo, pt, pp, po, table, bo, bu, bm, n_tx, 15, 9, 0.015
      )
      top[i], scores[i], counts[i], extensions[i], probes[i] = tx, sc, ct, ext, probe
      matrix[i] = row
    return top, scores, counts, extensions.sum(), probes.sum(), matrix

  args = list(longread_arguments(index))
  args[5] = table
  return lambda reads: batch(reads.values, reads.offsets, *args)


@par.jit
def ascii_to_two_bit(rows):
  lut = np.full(256, 255, dtype=np.uint8)
  lut[65], lut[67], lut[71], lut[84] = 0, 1, 2, 3
  vals = lut[rows.values]
  if np.any(vals == 255):
    raise ValueError("expected an unambiguous uppercase ACGT sequence")
  return par.RaggedArray(vals, rows.offsets)


@par.jit
def edit_rows(a, b):
  return par.imap(lambda i: myers_edit_distance(a[i], b[i]), len(a))


@par.jit
def gotoh_rows(a, b):
  return par.imap(lambda i: gotoh_score_naive(a[i], b[i], 2, -1, -4, -1), len(a))


@par.jit
def gotoh_symbols(a, b):
  return gotoh_rows(a.codes, b.codes)


@par.jit
def contact_atoms(atoms, cutoff):
  return contact_map_comp(atoms.coord.astype(np.float64), cutoff)


@par.jit
def structure_rmsd(stack, reference):
  return batched_kabsch_rmsd(stack.coord.astype(np.float64), reference.coord.astype(np.float64))


@par.jit
def angles_atoms(backbones):
  p = backbones.coord.astype(np.float64)
  return dihedral_backbone_numpy(p[:, 0::3], p[:, 1::3], p[:, 2::3])


def structure(coordinates):
  from biotite.structure import AtomArray, AtomArrayStack

  a = AtomArray(len(coordinates)) if coordinates.ndim == 2 else AtomArrayStack(*coordinates.shape[:2])
  a.coord = np.asarray(coordinates, dtype=np.float32)
  return a


def paired_sequences(n, length, substitutions, seed):
  rng = np.random.default_rng(seed)
  alphabet = np.frombuffer(b"ACGT", np.uint8)
  a = alphabet[rng.integers(0, 4, (n, length))]
  b = a.copy()
  change = rng.random(b.shape) < substitutions
  b[change] = alphabet[rng.integers(0, 4, int(change.sum()))]
  return a, b


SCALE_CONFIGS: dict[str, dict[str, int]] = {
  "default": {
    "n_edit": 1_000,
    "l_edit": 256,
    "n_gotoh": 200,
    "l_gotoh": 128,
    "n_tan_q": 256,
    "n_tan_db": 8_192,
    "n_kabsch": 2_000,
    "l_kabsch": 128,
    "n_pileup": 2_000_000,
    "n_rama": 500,
    "l_rama": 256,
    "n_contact": 4_096,
  },
  "suite": {
    "n_edit": 4_000,
    "l_edit": 256,
    "n_gotoh": 800,
    "l_gotoh": 128,
    "n_tan_q": 512,
    "n_tan_db": 32_768,
    "n_kabsch": 16_000,
    "l_kabsch": 128,
    "n_pileup": 8_000_000,
    "n_rama": 2_000,
    "l_rama": 256,
    "n_contact": 8_192,
  },
}


def scale_config(scale: str = "default") -> dict[str, int]:
  if scale not in SCALE_CONFIGS:
    raise ValueError(f"unknown bio scale {scale!r}; expected one of {tuple(SCALE_CONFIGS)}")
  return SCALE_CONFIGS[scale]


def structure_inputs(scale: str = "default"):
  cfg = scale_config(scale)
  rng = np.random.default_rng(481)
  n_struct, n_res = cfg["n_kabsch"], cfg["l_kabsch"]
  q = rng.standard_normal((n_res, 3))
  p = q[None, :, :] + 0.4 * rng.standard_normal((n_struct, n_res, 3))
  return p.astype(np.float32).astype(np.float64), q.astype(np.float32).astype(np.float64)


def backbones(scale: str = "default"):
  cfg = scale_config(scale)
  rng = np.random.default_rng(694)
  n = rng.standard_normal((cfg["n_rama"], cfg["l_rama"], 3))
  ca = n + [1.46, 0.0, 0.0] + 0.15 * rng.standard_normal(n.shape)
  c = ca + [0.52, 1.38, 0.25] + 0.15 * rng.standard_normal(n.shape)
  return tuple(x.astype(np.float32).astype(np.float64) for x in (n, ca, c))


def contact_input(scale: str = "default"):
  cfg = scale_config(scale)
  n_atoms = cfg["n_contact"]
  box_side = 60.0 * (n_atoms / 4096.0) ** (1.0 / 3.0)
  return np.random.default_rng(826).uniform(0, box_side, (n_atoms, 3)).astype(np.float32).astype(np.float64)


def fingerprints(scale: str = "default"):
  cfg = scale_config(scale)
  rng = np.random.default_rng(386)
  return tuple(rng.integers(0, 1 << 63, (rows, 32), dtype=np.uint64) for rows in (cfg["n_tan_q"], cfg["n_tan_db"]))


PILEUP_CONTIG_LEN = 100_000


def pileup_inputs(scale: str = "default"):
  cfg = scale_config(scale)
  rng = np.random.default_rng(552)
  return tuple(
    rng.integers(lo, hi, cfg["n_pileup"], dtype=np.int64)
    for lo, hi in ((0, PILEUP_CONTIG_LEN), (0, 4), (10, 42), (0, 2))
  )


def fastq_pairs(pairs, backend=None):
  """Convert real FASTQ sequence/quality text pairs during the timed call."""
  seqs, quals = zip(*pairs, strict=True)
  return fastq_columns(list(seqs), list(quals), _backend=backend)


@par.jit
def fastq_columns(reads, phred33):
  quality = par.RaggedArray(phred33.values - np.uint8(33), phred33.offsets)
  return fastq_kmers_rolling(reads, quality, 25.0, 21)


@par.jit
def edit_series(a, b):
  return edit_rows(a.values, b.values)


@par.jit
def quant_rows(rows, width, ht, post_offsets, post_tx, eff_lens, n_tx):
  if np.any(rows.offsets[1:] - rows.offsets[:-1] != width):
    raise ValueError("this fixed-length quantification benchmark requires equal read lengths")
  return rnaseq_quant_kmer_em_rolling(
    rows.values.reshape((len(rows), width)), ht, post_offsets, post_tx, eff_lens, n_tx
  )


def fastq_dataset(n_reads: int = 10_000):
  rng = np.random.default_rng(904)
  alph = np.frombuffer(b"ACGT", np.uint8)
  n_fq = int(n_reads)
  fq_lens = rng.integers(100, 201, size=n_fq, dtype=np.int64)
  fq_offs = np.zeros(n_fq + 1, dtype=np.int64)
  fq_offs[1:] = np.cumsum(fq_lens)
  fq_tot = int(fq_offs[n_fq])
  fq_bases = alph[rng.integers(0, 4, size=fq_tot)]
  # 80% high-quality reads (Phred 26..40), 20% low-quality reads (Phred 10..22)
  fq_quals = np.empty(fq_tot, dtype=np.uint8)
  high_q = rng.random(n_fq) < 0.80
  fq_quals[:] = rng.integers(26, 41, size=fq_tot, dtype=np.uint8)
  for ri in np.nonzero(~high_q)[0]:
    fq_quals[fq_offs[ri] : fq_offs[ri + 1]] = rng.integers(10, 23, size=int(fq_lens[ri]), dtype=np.uint8)
  reads_fq = par.RaggedArray(fq_bases, fq_offs)
  quals_fq = par.RaggedArray(fq_quals, fq_offs)
  return reads_fq, quals_fq


def fastq_text(reads, qualities):
  return [
    (bytes(read).decode("ascii"), bytes(qual + np.uint8(33)).decode("ascii"))
    for read, qual in zip(reads, qualities, strict=True)
  ]
