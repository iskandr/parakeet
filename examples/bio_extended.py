"""Extended bioinformatics & structural biology kernels in multiple Parakeet styles.

Showcases idiomatic Pythonic comprehensions (including ragged read filters,
nested read->k-mer flatmaps, and filtered triangular pair comprehensions),
NumPy broadcasting, ``par.parfor``, and spatial hashing across four workloads:

1. Protein backbone Ramachandran dihedral angles (phi / psi)
2. Protein C-alpha contact map / distance-cutoff neighbor search (d < 8 A)
3. FASTQ read quality filtering + canonical 2-bit k-mer counting
4. RNA-seq transcript pseudoalignment + EM isoform quantification
"""

from __future__ import annotations

import numpy as np

import parakeet as par

# ---------------------------------------------------------------------------
# 1. Protein backbone Ramachandran dihedral angles (phi / psi)
# ---------------------------------------------------------------------------


def _dihedral_scalar(p0, p1, p2, p3):
  """IUPAC signed dihedral angle (radians) for four 3D points."""
  b1x = p1[0] - p0[0]
  b1y = p1[1] - p0[1]
  b1z = p1[2] - p0[2]
  b2x = p2[0] - p1[0]
  b2y = p2[1] - p1[1]
  b2z = p2[2] - p1[2]
  b3x = p3[0] - p2[0]
  b3y = p3[1] - p2[1]
  b3z = p3[2] - p2[2]
  # n1 = b1 x b2, n2 = b2 x b3
  n1x = b1y * b2z - b1z * b2y
  n1y = b1z * b2x - b1x * b2z
  n1z = b1x * b2y - b1y * b2x
  n2x = b2y * b3z - b2z * b3y
  n2y = b2z * b3x - b2x * b3z
  n2z = b2x * b3y - b2y * b3x
  inv_b2 = 1.0 / np.sqrt(b2x * b2x + b2y * b2y + b2z * b2z)
  u2x = b2x * inv_b2
  u2y = b2y * inv_b2
  u2z = b2z * inv_b2
  # m1 = n1 x u2
  m1x = n1y * u2z - n1z * u2y
  m1y = n1z * u2x - n1x * u2z
  m1z = n1x * u2y - n1y * u2x
  x = n1x * n2x + n1y * n2y + n1z * n2z
  y = m1x * n2x + m1y * n2y + m1z * n2z
  return np.arctan2(y, x)


def _cross3_np(a, b):
  cx = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
  cy = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
  cz = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
  return np.stack((cx, cy, cz), axis=-1)


def _dihedral_vec_np(p0, p1, p2, p3):
  b1 = p1 - p0
  b2 = p2 - p1
  b3 = p3 - p2
  n1 = _cross3_np(b1, b2)
  n2 = _cross3_np(b2, b3)
  b2_norm = np.sqrt(np.sum(b2 * b2, axis=-1, keepdims=True))
  u2 = b2 / b2_norm
  m1 = _cross3_np(n1, u2)
  x = np.sum(n1 * n2, axis=-1)
  y = np.sum(m1 * n2, axis=-1)
  return np.arctan2(y, x)


@par.jit
def dihedral_backbone_numpy(N, CA, C):
  """NumPy-style batched Ramachandran phi/psi angles for ``(B, L, 3)`` backbone coords."""
  phi = _dihedral_vec_np(C[:, :-1, :], N[:, 1:, :], CA[:, 1:, :], C[:, 1:, :])
  psi = _dihedral_vec_np(N[:, :-1, :], CA[:, :-1, :], C[:, :-1, :], N[:, 1:, :])
  return phi, psi


@par.jit
def dihedral_backbone_comp(N, CA, C):
  """Comprehension-style batched Ramachandran phi/psi angles."""
  B = N.shape[0]
  L = N.shape[1] - 1
  phi = np.array(
    [[_dihedral_scalar(C[b, r], N[b, r + 1], CA[b, r + 1], C[b, r + 1]) for r in range(L)] for b in range(B)]
  )
  psi = np.array([[_dihedral_scalar(N[b, r], CA[b, r], C[b, r], N[b, r + 1]) for r in range(L)] for b in range(B)])
  return phi, psi


@par.jit
def dihedral_backbone_par(N, CA, C):
  """Explicit ``par.parfor`` batched Ramachandran phi/psi angles."""
  B = N.shape[0]
  L = N.shape[1] - 1
  phi = np.empty((B, L), dtype=np.float64)
  psi = np.empty((B, L), dtype=np.float64)

  def _one(b, r):
    phi[b, r] = _dihedral_scalar(C[b, r], N[b, r + 1], CA[b, r + 1], C[b, r + 1])
    psi[b, r] = _dihedral_scalar(N[b, r], CA[b, r], C[b, r], N[b, r + 1])

  par.parfor(_one, (B, L))
  return phi, psi


@par.jit
def dihedral_backbone_loop(N, CA, C):
  """Plain single-threaded loop Ramachandran phi/psi angles."""
  B = N.shape[0]
  L = N.shape[1] - 1
  phi = np.empty((B, L), dtype=np.float64)
  psi = np.empty((B, L), dtype=np.float64)
  for b in range(B):
    for r in range(L):
      phi[b, r] = _dihedral_scalar(C[b, r], N[b, r + 1], CA[b, r + 1], C[b, r + 1])
      psi[b, r] = _dihedral_scalar(N[b, r], CA[b, r], C[b, r], N[b, r + 1])
  return phi, psi


# ---------------------------------------------------------------------------
# 2. Protein C-alpha contact map / distance-cutoff neighbor search
# ---------------------------------------------------------------------------


@par.jit
def contact_map_comp(coords, cutoff):
  """Filtered triangular pair comprehension returning ``(src, dst)`` with ``i < j``."""
  n = coords.shape[0]
  r2 = cutoff * cutoff
  return [
    (i, j)
    for i in range(n)
    for j in range(i + 1, n)
    if (coords[i, 0] - coords[j, 0]) ** 2 + (coords[i, 1] - coords[j, 1]) ** 2 + (coords[i, 2] - coords[j, 2]) ** 2 < r2
  ]


@par.jit
def contact_map_filter_pairs(coords, cutoff):
  """``par.filter_pairs`` contact search returning directed CSR pairs."""
  r2 = cutoff * cutoff

  def _close(a, b):
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    d2 = dx * dx + dy * dy + dz * dz
    return (d2 > 0.0) & (d2 < r2)

  return par.filter_pairs(_close, coords, coords)


@par.jit
def contact_map_cell_list(coords, cutoff):
  """O(N) 3D cell-list neighbor search (27-cell stencil) compiled in Parakeet."""
  n = coords.shape[0]
  if n == 0:
    return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
  inv_c = 1.0 / cutoff
  r2 = cutoff * cutoff
  min_x = float(np.min(coords[:, 0]))
  min_y = float(np.min(coords[:, 1]))
  min_z = float(np.min(coords[:, 2]))
  gx = np.floor((coords[:, 0] - min_x) * inv_c).astype(np.int64)
  gy = np.floor((coords[:, 1] - min_y) * inv_c).astype(np.int64)
  gz = np.floor((coords[:, 2] - min_z) * inv_c).astype(np.int64)
  nx = int(np.max(gx)) + 1
  ny = int(np.max(gy)) + 1
  nz = int(np.max(gz)) + 1
  n_cells = nx * ny * nz
  cell_id = (gx * ny + gy) * nz + gz

  # Sort atoms by cell_id to build CSR cell ranges [cell_lo[c], cell_hi[c])
  order = np.argsort(cell_id)
  sorted_cells = cell_id[order]
  cell_cnt = np.bincount(sorted_cells, minlength=n_cells)
  cell_offs = np.zeros(n_cells + 1, dtype=np.int64)
  cell_offs[1:] = np.cumsum(cell_cnt)

  # Pass 1: count contacts (i < j) per atom i in parallel across 27 neighboring cells
  counts = np.zeros(n, dtype=np.int64)

  def _count_atom(i):
    cx = gx[i]
    cy = gy[i]
    cz = gz[i]
    xi = coords[i, 0]
    yi = coords[i, 1]
    zi = coords[i, 2]
    x_lo = cx - 1 if cx > 0 else 0
    x_hi = cx + 2 if cx + 2 <= nx else nx
    y_lo = cy - 1 if cy > 0 else 0
    y_hi = cy + 2 if cy + 2 <= ny else ny
    z_lo = cz - 1 if cz > 0 else 0
    z_hi = cz + 2 if cz + 2 <= nz else nz
    c = 0
    for xx in range(x_lo, x_hi):
      for yy in range(y_lo, y_hi):
        base = (xx * ny + yy) * nz
        for zz in range(z_lo, z_hi):
          cid = base + zz
          lo = cell_offs[cid]
          hi = cell_offs[cid + 1]
          for p in range(lo, hi):
            j = order[p]
            if j > i:
              dx = xi - coords[j, 0]
              dy = yi - coords[j, 1]
              dz = zi - coords[j, 2]
              if dx * dx + dy * dy + dz * dz < r2:
                c += 1
    counts[i] = c

  par.parfor(_count_atom, n)
  offs = np.zeros(n + 1, dtype=np.int64)
  offs[1:] = np.cumsum(counts)
  total = int(offs[n])
  src = np.empty(total, dtype=np.int64)
  dst = np.empty(total, dtype=np.int64)

  # Pass 2: fill (src, dst) pairs in parallel
  def _fill_atom(i):
    cx = gx[i]
    cy = gy[i]
    cz = gz[i]
    xi = coords[i, 0]
    yi = coords[i, 1]
    zi = coords[i, 2]
    x_lo = cx - 1 if cx > 0 else 0
    x_hi = cx + 2 if cx + 2 <= nx else nx
    y_lo = cy - 1 if cy > 0 else 0
    y_hi = cy + 2 if cy + 2 <= ny else ny
    z_lo = cz - 1 if cz > 0 else 0
    z_hi = cz + 2 if cz + 2 <= nz else nz
    pos = offs[i]
    for xx in range(x_lo, x_hi):
      for yy in range(y_lo, y_hi):
        base = (xx * ny + yy) * nz
        for zz in range(z_lo, z_hi):
          cid = base + zz
          lo = cell_offs[cid]
          hi = cell_offs[cid + 1]
          for p in range(lo, hi):
            j = order[p]
            if j > i:
              dx = xi - coords[j, 0]
              dy = yi - coords[j, 1]
              dz = zi - coords[j, 2]
              if dx * dx + dy * dy + dz * dz < r2:
                src[pos] = i
                dst[pos] = j
                pos += 1

  par.parfor(_fill_atom, n)
  return src, dst


@par.jit
def contact_map_loop(coords, cutoff):
  """Plain single-threaded O(N^2) contact pair loop."""
  n = coords.shape[0]
  r2 = cutoff * cutoff
  counts = np.zeros(n, dtype=np.int64)
  for i in range(n):
    xi = coords[i, 0]
    yi = coords[i, 1]
    zi = coords[i, 2]
    c = 0
    for j in range(i + 1, n):
      dx = xi - coords[j, 0]
      dy = yi - coords[j, 1]
      dz = zi - coords[j, 2]
      if dx * dx + dy * dy + dz * dz < r2:
        c += 1
    counts[i] = c
  offs = np.zeros(n + 1, dtype=np.int64)
  offs[1:] = np.cumsum(counts)
  total = int(offs[n])
  src = np.empty(total, dtype=np.int64)
  dst = np.empty(total, dtype=np.int64)
  for i in range(n):
    xi = coords[i, 0]
    yi = coords[i, 1]
    zi = coords[i, 2]
    pos = offs[i]
    for j in range(i + 1, n):
      dx = xi - coords[j, 0]
      dy = yi - coords[j, 1]
      dz = zi - coords[j, 2]
      if dx * dx + dy * dy + dz * dz < r2:
        src[pos] = i
        dst[pos] = j
        pos += 1
  return src, dst


# ---------------------------------------------------------------------------
# 3. FASTQ read quality filtering + canonical 2-bit k-mer counting (k=21)
# ---------------------------------------------------------------------------

_DNA2 = par.Alphabet("ACGT")


def _canon_kmer_at(r, start, k):
  """Canonical 2-bit k-mer ``min(fwd, revcomp)`` starting at ``r[start]``."""
  fwd = np.uint64(0)
  rev = np.uint64(0)
  for t in range(k):
    b_f = np.uint64(_DNA2[r[start + t]])
    fwd = (fwd << np.uint64(2)) | b_f
    b_r = np.uint64(3) - np.uint64(_DNA2[r[start + k - 1 - t]])
    rev = (rev << np.uint64(2)) | b_r
  return fwd if fwd < rev else rev


@par.jit
def fastq_kmers_comp(reads, quals, min_q, k):
  """Idiomatic comprehension style: filtered nested read->k-mer flatmap + unique."""
  kmers = [
    _canon_kmer_at(r, j, k)
    for r, q in zip(reads, quals)
    if np.mean(q.astype(np.float64)) >= min_q
    for j in range(len(r) - k + 1)
  ]
  u = np.unique(kmers)
  return len(kmers), len(u)


@par.jit
def fastq_kmers_rolling(reads, quals, min_q, k):
  """O(1)-per-base rolling 2-bit canonical k-mer scanner with ``par.parfor``."""
  assert 1 <= k <= 31, "2-bit uint64 k-mer encoding requires 1 <= k <= 31"
  n_reads = len(reads.offsets) - 1
  r_offs = reads.offsets
  r_vals = reads.values
  q_offs = quals.offsets
  q_vals = quals.values
  counts = np.zeros(n_reads, dtype=np.int64)

  def _pass1(i):
    lo = r_offs[i]
    hi = r_offs[i + 1]
    L = hi - lo
    if L < k:
      return
    qlo = q_offs[i]
    qsum = 0
    for p in range(L):
      qsum += int(q_vals[qlo + p])
    if float(qsum) >= min_q * float(L):
      counts[i] = L - k + 1

  par.parfor(_pass1, n_reads)
  out_offs = np.zeros(n_reads + 1, dtype=np.int64)
  out_offs[1:] = np.cumsum(counts)
  total = int(out_offs[n_reads])
  kmers = np.empty(total, dtype=np.uint64)
  mask = (np.uint64(1) << np.uint64(2 * k)) - np.uint64(1)
  shift_rc = np.uint64(2 * (k - 1))

  def _pass2(i):
    cnt = counts[i]
    if cnt == 0:
      return
    lo = r_offs[i]
    L = cnt + k - 1
    out_p = out_offs[i]
    fwd = np.uint64(0)
    rev = np.uint64(0)
    for p in range(k - 1):
      b = np.uint64(_DNA2[r_vals[lo + p]])
      fwd = (fwd << np.uint64(2)) | b
      rev = (rev >> np.uint64(2)) | ((np.uint64(3) - b) << shift_rc)
    for p in range(k - 1, L):
      b = np.uint64(_DNA2[r_vals[lo + p]])
      fwd = ((fwd << np.uint64(2)) | b) & mask
      rev = (rev >> np.uint64(2)) | ((np.uint64(3) - b) << shift_rc)
      kmers[out_p] = fwd if fwd < rev else rev
      out_p += 1

  par.parfor(_pass2, n_reads)
  u = np.unique(kmers)
  return total, len(u)


@par.jit
def fastq_kmers_loop(reads, quals, min_q, k):
  """Single-threaded rolling 2-bit canonical k-mer scanner."""
  assert 1 <= k <= 31, "2-bit uint64 k-mer encoding requires 1 <= k <= 31"
  n_reads = len(reads.offsets) - 1
  r_offs = reads.offsets
  r_vals = reads.values
  q_offs = quals.offsets
  q_vals = quals.values
  counts = np.zeros(n_reads, dtype=np.int64)
  for i in range(n_reads):
    lo = r_offs[i]
    L = r_offs[i + 1] - lo
    if L >= k:
      qlo = q_offs[i]
      qsum = 0
      for p in range(L):
        qsum += int(q_vals[qlo + p])
      if float(qsum) >= min_q * float(L):
        counts[i] = L - k + 1
  out_offs = np.zeros(n_reads + 1, dtype=np.int64)
  out_offs[1:] = np.cumsum(counts)
  total = int(out_offs[n_reads])
  kmers = np.empty(total, dtype=np.uint64)
  mask = (np.uint64(1) << np.uint64(2 * k)) - np.uint64(1)
  shift_rc = np.uint64(2 * (k - 1))
  for i in range(n_reads):
    cnt = counts[i]
    if cnt > 0:
      lo = r_offs[i]
      L = cnt + k - 1
      out_p = out_offs[i]
      fwd = np.uint64(0)
      rev = np.uint64(0)
      for p in range(k - 1):
        b = np.uint64(_DNA2[r_vals[lo + p]])
        fwd = (fwd << np.uint64(2)) | b
        rev = (rev >> np.uint64(2)) | ((np.uint64(3) - b) << shift_rc)
      for p in range(k - 1, L):
        b = np.uint64(_DNA2[r_vals[lo + p]])
        fwd = ((fwd << np.uint64(2)) | b) & mask
        rev = (rev >> np.uint64(2)) | ((np.uint64(3) - b) << shift_rc)
        kmers[out_p] = fwd if fwd < rev else rev
        out_p += 1
  u = np.unique(kmers)
  return total, len(u)


# ---------------------------------------------------------------------------
# 4. RNA-seq transcript quantification (k-mer pseudoalignment + EM)
# ---------------------------------------------------------------------------


def build_kmer_tx_index(seqs: list[bytes], k: int = 21, read_len: int = 100) -> dict:
  """Build a compact canonical k-mer -> transcript posting list index (CSR + FrozenHashTable).

  Each unique canonical k-mer maps to its posting slice ``[post_offs[id], post_offs[id + 1])``
  in ``post_tx``, enabling O(1) lookup inside ``@par.jit`` via ``FrozenHashTable``.
  """
  assert 1 <= k <= 31, "2-bit uint64 k-mer encoding requires 1 <= k <= 31"
  lut = np.zeros(256, dtype=np.uint64)
  lut[ord("A")] = 0
  lut[ord("C")] = 1
  lut[ord("G")] = 2
  lut[ord("T")] = 3
  mask = (np.uint64(1) << np.uint64(2 * k)) - np.uint64(1)
  shift_rc = np.uint64(2 * (k - 1))

  kmer_to_tx: dict[int, set[int]] = {}
  eff_lens = np.empty(len(seqs), dtype=np.float64)
  for tid, s in enumerate(seqs):
    arr = lut[np.frombuffer(s, dtype=np.uint8)]
    L = len(arr)
    eff_lens[tid] = max(1.0, float(L - read_len + 1))
    if L < k:
      continue
    fwd = np.uint64(0)
    rev = np.uint64(0)
    for p in range(k - 1):
      b = arr[p]
      fwd = (fwd << np.uint64(2)) | b
      rev = (rev >> np.uint64(2)) | ((np.uint64(3) - b) << shift_rc)
    for p in range(k - 1, L):
      b = arr[p]
      fwd = ((fwd << np.uint64(2)) | b) & mask
      rev = (rev >> np.uint64(2)) | ((np.uint64(3) - b) << shift_rc)
      ck = int(fwd if fwd < rev else rev)
      bucket = kmer_to_tx.get(ck)
      if bucket is None:
        kmer_to_tx[ck] = {tid}
      else:
        bucket.add(tid)

  n_kmers = len(kmer_to_tx)
  keys = np.empty(n_kmers, dtype=np.uint64)
  vals = np.arange(n_kmers, dtype=np.int64)
  post_offs = np.empty(n_kmers + 1, dtype=np.int64)
  post_offs[0] = 0
  post_list: list[int] = []
  for idx_k, (ck, tids) in enumerate(kmer_to_tx.items()):
    keys[idx_k] = ck
    st = sorted(tids)
    post_list.extend(st)
    post_offs[idx_k + 1] = len(post_list)

  ht = par.FrozenHashTable.from_items(keys, vals, empty_key=np.uint64(0xFFFFFFFFFFFFFFFF))
  return {
    "ht": ht,
    "post_offs": post_offs,
    "post_tx": np.asarray(post_list, dtype=np.int64),
    "eff_lens": eff_lens,
    "n_tx": len(seqs),
    "k": k,
  }


def make_rnaseq_dataset(
  n_genes: int = 40, isoforms_per_gene: int = 3, n_reads: int = 100_000, read_len: int = 100, seed: int = 7
):
  """Generate realistic multi-isoform transcripts with shared exons + simulated short reads."""
  rng = np.random.default_rng(seed)
  alph = np.frombuffer(b"ACGT", dtype=np.uint8)
  seqs: list[bytes] = []
  for _ in range(n_genes):
    # 5 exons per gene; isoforms share exons 0, 2, 4 and differ in exons 1 / 3 (realistic splicing ambiguity!)
    exons = [alph[rng.integers(0, 4, size=int(rng.integers(250, 450)))] for _ in range(5)]
    patterns = (
      (0, 1, 2, 4),
      (0, 2, 3, 4),
      (0, 1, 2, 3, 4),
    )
    for p in patterns[:isoforms_per_gene]:
      seqs.append(np.concatenate([exons[e] for e in p]).tobytes())

  n_tx = len(seqs)
  # Log-normal true abundances
  raw_w = np.exp(rng.normal(0.0, 1.4, size=n_tx))
  probs = raw_w / raw_w.sum()
  tx_choices = rng.choice(n_tx, size=n_reads, p=probs)
  true_counts = np.bincount(tx_choices, minlength=n_tx).astype(np.float64)

  reads_arr = np.empty((n_reads, read_len), dtype=np.uint8)
  seq_arrs = [np.frombuffer(s, dtype=np.uint8) for s in seqs]
  for i in range(n_reads):
    t = tx_choices[i]
    s = seq_arrs[t]
    st = int(rng.integers(0, len(s) - read_len + 1))
    reads_arr[i] = s[st : st + read_len]
  # Add 0.3% substitution errors
  err = rng.random(reads_arr.shape) < 0.003
  reads_arr[err] = alph[rng.integers(0, 4, size=int(err.sum()))]
  return seqs, reads_arr, true_counts


@par.jit
def em_quantify_from_classes(eq_tx, eq_offs, eq_weights, eff_lens, n_tx, n_iters=50):
  """Run EM isoform abundance estimation over equivalence classes."""
  n_eq = len(eq_offs) - 1
  # Initialize uniform transcript probabilities proportional to effective length
  alpha = np.full(n_tx, 1.0 / float(n_tx), dtype=np.float64)
  for _ in range(n_iters):
    theta = alpha / eff_lens
    next_alpha = np.zeros(n_tx, dtype=np.float64)
    for c in range(n_eq):
      lo = eq_offs[c]
      hi = eq_offs[c + 1]
      w = eq_weights[c]
      denom = 0.0
      for p in range(lo, hi):
        denom += theta[eq_tx[p]]
      if denom > 0.0:
        inv_d = w / denom
        for p in range(lo, hi):
          t = eq_tx[p]
          next_alpha[t] += theta[t] * inv_d
    alpha = next_alpha
  return alpha


@par.jit
def rnaseq_quant_kmer_em(reads, ht, post_offs, post_tx, eff_lens, n_tx, k=21, stride=8, n_iters=50):
  """Parallel k-mer pseudoalignment + equivalence-class EM quantification in Parakeet.

  Samples canonical ``k``-mers every ``stride`` bp across each read, intersects
  compatible transcript sets via ``FrozenHashTable`` (O(1) lookup), packs the
  per-read compatible transcript sets into a CSR buffer, and runs EM to estimate
  isoform read counts.
  """
  assert 1 <= k <= 31, "2-bit uint64 k-mer encoding requires 1 <= k <= 31"
  n_reads = reads.shape[0]
  read_len = reads.shape[1]
  n_probes = (read_len - k) // stride + 1
  max_cands = 8  # per-read candidate transcript buffer (covers multi-isoform genes)

  cand_tx = np.full((n_reads, max_cands), -1, dtype=np.int64)
  cand_cnt = np.zeros(n_reads, dtype=np.int64)
  mask = (np.uint64(1) << np.uint64(2 * k)) - np.uint64(1)

  def _map_read(r_idx):
    # First hit seeds candidate set in cand_tx[r_idx, :cur_len]; subsequent hits intersect in-place
    cur_len = 0
    has_seed = False
    for p_i in range(n_probes):
      st = p_i * stride
      fwd = np.uint64(0)
      rev = np.uint64(0)
      for t in range(k):
        bf = np.uint64(_DNA2[reads[r_idx, st + t]])
        fwd = (fwd << np.uint64(2)) | bf
        br = np.uint64(3) - np.uint64(_DNA2[reads[r_idx, st + k - 1 - t]])
        rev = (rev << np.uint64(2)) | br
      ck = (fwd if fwd < rev else rev) & mask
      kid = ht.get(ck, -1)
      if kid >= 0:
        lo = post_offs[kid]
        hi = post_offs[kid + 1]
        if not has_seed:
          for pos in range(lo, hi):
            if cur_len < max_cands:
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

  par.parfor(_map_read, n_reads)

  # Run parallelized EM directly over the per-read compatible transcript sets
  alpha = np.full(n_tx, float(n_reads) / float(n_tx), dtype=np.float64)
  for _ in range(n_iters):
    theta = alpha / eff_lens
    # Separate single-hit (fast scatter) and multi-hit fractional EM assignments
    next_alpha = np.zeros(n_tx, dtype=np.float64)
    # Build per-read fractional weights in parallel, then scatter-add
    # First pass: compute normalization denom per read
    inv_denoms = np.zeros(n_reads, dtype=np.float64)

    def _denom(r_idx):
      c = cand_cnt[r_idx]
      if c > 0:
        d = 0.0
        for ci in range(c):
          d += theta[cand_tx[r_idx, ci]]
        if d > 0.0:
          inv_denoms[r_idx] = 1.0 / d

    par.parfor(_denom, n_reads)
    # Accumulate expected counts across all candidate slots via parallel scatter_reduce
    for ci in range(max_cands):
      valid_slot = ci < cand_cnt
      tids = np.where(valid_slot, cand_tx[:, ci], 0)
      w = np.where(valid_slot, theta[tids] * inv_denoms, 0.0)
      next_alpha = next_alpha + par.scatter_reduce(n_tx, tids, w, op="add")
    alpha = next_alpha
  return alpha


@par.jit
def rnaseq_quant_kmer_em_rolling(reads, ht, post_offs, post_tx, eff_lens, n_tx, k=21, n_iters=50):
  """Rolling O(1)-per-base k-mer scan + hash-based equivalence-class collapsing + EM.

  Collapses all mapped reads into unique equivalence classes by 64-bit unsigned
  transcript-set hash first (like Salmon / kallisto) so each EM iteration loops
  over ~O(n_tx) equivalence classes instead of all 100,000 reads.
  """
  assert 1 <= k <= 31, "2-bit uint64 k-mer encoding requires 1 <= k <= 31"
  n_reads = reads.shape[0]
  read_len = reads.shape[1]
  max_cands = 8
  cand_tx = np.full((n_reads, max_cands), -1, dtype=np.int64)
  cand_cnt = np.zeros(n_reads, dtype=np.int64)
  eq_hash = np.zeros(n_reads, dtype=np.uint64)
  mask = (np.uint64(1) << np.uint64(2 * k)) - np.uint64(1)
  shift_rc = np.uint64(2 * (k - 1))

  def _map_read(r_idx):
    cur_len = 0
    has_seed = False
    fwd = np.uint64(0)
    rev = np.uint64(0)
    for p in range(k - 1):
      b = np.uint64(_DNA2[reads[r_idx, p]])
      fwd = (fwd << np.uint64(2)) | b
      rev = (rev >> np.uint64(2)) | ((np.uint64(3) - b) << shift_rc)
    for p in range(k - 1, read_len):
      b = np.uint64(_DNA2[reads[r_idx, p]])
      fwd = ((fwd << np.uint64(2)) | b) & mask
      rev = (rev >> np.uint64(2)) | ((np.uint64(3) - b) << shift_rc)
      if ((p - (k - 1)) & 3) == 0:
        ck = fwd if fwd < rev else rev
        kid = ht.get(ck, -1)
        if kid >= 0:
          lo = post_offs[kid]
          hi = post_offs[kid + 1]
          if not has_seed:
            for pos in range(lo, hi):
              if cur_len < max_cands:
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
      t = cand_tx[r_idx, ci]
      h = h * np.uint64(1000003) + np.uint64(t + 1)
    eq_hash[r_idx] = h

  par.parfor(_map_read, n_reads)

  # Collapse reads into equivalence classes via np.unique(eq_hash)
  mapped = cand_cnt > 0
  m_hashes = eq_hash[mapped]
  m_rows = np.nonzero(mapped)[0]
  if len(m_rows) == 0:
    return np.zeros(n_tx, dtype=np.float64)
  order = np.argsort(m_hashes)
  s_hash = m_hashes[order]
  s_rows = m_rows[order]
  m = len(s_hash)
  is_new = np.empty(m, dtype=np.bool_)
  is_new[0] = True
  for i in range(1, m):
    is_new[i] = s_hash[i] != s_hash[i - 1]
  starts = np.nonzero(is_new)[0]
  n_eq = len(starts)
  eq_rep = s_rows[starts]
  eq_weights = np.empty(n_eq, dtype=np.float64)
  for c in range(n_eq):
    nxt_s = starts[c + 1] if c + 1 < n_eq else m
    eq_weights[c] = float(nxt_s - starts[c])

  # EM over the tiny collapsed equivalence-class table (fast!)
  alpha = np.full(n_tx, float(m) / float(n_tx), dtype=np.float64)
  for _ in range(n_iters):
    theta = alpha / eff_lens
    next_alpha = np.zeros(n_tx, dtype=np.float64)
    for c in range(n_eq):
      r = eq_rep[c]
      cnt = cand_cnt[r]
      w = eq_weights[c]
      denom = 0.0
      for ci in range(cnt):
        denom += theta[cand_tx[r, ci]]
      if denom > 0.0:
        inv_d = w / denom
        for ci in range(cnt):
          t = cand_tx[r, ci]
          next_alpha[t] += theta[t] * inv_d
    alpha = next_alpha
  return alpha


def main() -> None:
  rng = np.random.default_rng(0)
  N = rng.standard_normal((4, 16, 3))
  CA = N + np.array([1.46, 0.0, 0.0]) + 0.1 * rng.standard_normal((4, 16, 3))
  C = CA + np.array([0.5, 1.4, 0.2]) + 0.1 * rng.standard_normal((4, 16, 3))
  phi, psi = dihedral_backbone_comp(N, CA, C)
  assert phi.shape == (4, 15) and psi.shape == (4, 15)

  coords = rng.uniform(0.0, 20.0, size=(64, 3))
  s, d = contact_map_cell_list(coords, 8.0)
  s_c, d_c = contact_map_comp(coords, 8.0)
  assert len(s) == len(s_c) and len(d) == len(d_c)

  alph = np.frombuffer(b"ACGT", dtype=np.uint8)
  seqs = [alph[rng.integers(0, 4, size=48)] for _ in range(32)]
  quals = [rng.integers(20, 40, size=48, dtype=np.uint8) for _ in range(32)]
  r_rag = par.RaggedArray.from_sequences(seqs)
  q_rag = par.RaggedArray.from_sequences(quals)
  tot_c, uniq_c = fastq_kmers_comp(r_rag, q_rag, 25.0, 15)
  tot_r, uniq_r = fastq_kmers_rolling(r_rag, q_rag, 25.0, 15)
  assert (tot_c, uniq_c) == (tot_r, uniq_r)

  tx_seqs, reads_arr, true_counts = make_rnaseq_dataset(n_genes=4, isoforms_per_gene=3, n_reads=1000, seed=0)
  kidx = build_kmer_tx_index(tx_seqs, k=21, read_len=reads_arr.shape[1])
  est = rnaseq_quant_kmer_em_rolling(
    reads_arr, kidx["ht"], kidx["post_offs"], kidx["post_tx"], kidx["eff_lens"], kidx["n_tx"]
  )
  assert float(np.corrcoef(est, true_counts)[0, 1]) > 0.98
  print(f"bio_extended OK: {len(s)} contacts, {uniq_c} unique 15-mers, RNA-seq EM r>0.98")


if __name__ == "__main__":
  main()
