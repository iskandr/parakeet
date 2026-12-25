"""Optional atomistic and molecular inputs with explicit topology and periodic images."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from .encoded import EncodedArray
from .errors import UnsupportedError
from .lib.adverbs import imap, parfor, scatter_add
from .packed import BitPackedArray


def _annotation(array):
  array = np.asarray(array)
  if array.dtype.kind in "biuf":
    return array
  if array.dtype.kind not in "SU":
    raise UnsupportedError("atom annotations require numeric or fixed-width string columns")
  labels, codes = np.unique(array, return_inverse=True)
  return EncodedArray(codes, tuple(labels.tolist()), value_format="U" if array.dtype.kind == "U" else "Z")


@dataclass(eq=False)
class AtomTable:
  """Borrowed coordinates and numeric annotations, with packed string domains."""

  __parakeet_record__ = True
  __parakeet_ad_fields__ = ("coord",)
  coord: Any
  arrays: dict
  box: Any
  pbc: Any
  residue_offsets: Any
  chain_offsets: Any
  bonds: Any
  source: str

  def __len__(self):
    return len(self.coord)

  def array_length(self):
    return self.coord.shape[-2]

  def __getattr__(self, name):
    if name in self.arrays:
      return self.arrays[name]
    raise AttributeError(name)

  @property
  def positions(self):
    return self.coord

  @property
  def _coord(self):
    return self.coord

  @property
  def _annot(self):
    return self.arrays

  @staticmethod
  def __parakeet_method_source__(record):
    if record.source == "ase":
      from ase import Atoms

      return Atoms
    from biotite.structure import AtomArray, AtomArrayStack

    return AtomArray if record.source == "biotite" else AtomArrayStack


def from_atoms(value):
  """Import ASE Atoms or Biotite AtomArray/Stack without copying coordinates."""
  if any(c.__module__.startswith("ase.") and c.__name__ == "Atoms" for c in type(value).__mro__):
    arrays = {k: _annotation(v) for k, v in value.arrays.items() if k != "positions"}
    # Both the upstream method and the canonical coord field refer to this buffer.
    arrays["positions"] = value.positions
    return AtomTable(value.positions, arrays, np.asarray(value.cell), value.pbc, None, None, None, "ase")
  from biotite import structure as st

  if not isinstance(value, (st.AtomArray, st.AtomArrayStack)):
    raise TypeError("expected an ASE Atoms or Biotite AtomArray or AtomArrayStack")
  arrays = {k: _annotation(value.get_annotation(k)) for k in value.get_annotation_categories()}
  n = value.array_length()
  res = st.get_residue_starts(value, add_exclusive_stop=True) if n else np.array([0])
  chains = st.get_chain_starts(value, add_exclusive_stop=True) if n else np.array([0])
  bonds = None if value.bonds is None else value.bonds.as_array()
  kind = "biotite" if isinstance(value, st.AtomArray) else "biotite_stack"
  return AtomTable(value.coord, arrays, value.box, None, res, chains, bonds, kind)


@dataclass(eq=False)
class MolGraph:
  """Batched directed edges. ptr partitions the node-feature matrix by molecule."""

  __parakeet_record__ = True
  x: Any
  edge_index: Any
  edge_attr: Any
  ptr: Any
  pos: Any = None
  extra: Any = None


def from_molecules(molecules):
  """Snapshot RDKit atom and bond properties, emitting both directions for each bond."""
  from rdkit import Chem

  if isinstance(molecules, Chem.Mol):
    molecules = (molecules,)
  nodes, ends, bonds, features = [], [0], [], []
  for mol in molecules:
    if not isinstance(mol, Chem.Mol):
      raise TypeError("expected RDKit molecule objects")
    base = len(nodes)
    for atom in mol.GetAtoms():
      nodes.append((atom.GetAtomicNum(), atom.GetFormalCharge(), atom.GetIsAromatic(), atom.GetIsotope()))
    for edge in mol.GetBonds():
      i, j = base + edge.GetBeginAtomIdx(), base + edge.GetEndAtomIdx()
      bonds.extend(((i, j), (j, i)))
      features.extend([(edge.GetBondTypeAsDouble(), float(edge.GetIsConjugated()))] * 2)
    ends.append(len(nodes))
  return MolGraph(
    np.asarray(nodes, np.int32).reshape(-1, 4),
    np.asarray(bonds, np.int64).reshape(-1, 2).T,
    np.asarray(features, np.float32).reshape(-1, 2),
    np.asarray(ends, np.int64),
  )


def from_graph(value):
  """Borrow homogeneous PyG Data/Batch tensor fields, including ordinary attributes."""
  from .torch import from_torch

  fields = {k: from_torch(t).values for k, t in value.to_dict().items() if hasattr(t, "detach")}
  other = set(value.to_dict()) - fields.keys() - {"num_nodes"}
  if other:
    raise UnsupportedError(f"unsupported graph metadata fields: {sorted(other)}")
  nodes = fields.pop("x", None)
  edges = fields.pop("edge_index", None)
  if (
    nodes is None
    or nodes.ndim != 2
    or edges is None
    or edges.ndim != 2
    or edges.shape[0] != 2
    or edges.dtype.kind not in "iu"
  ):
    raise ValueError("graph requires x[N,F] and integer edge_index[2,E]")
  attr = fields.pop("edge_attr", None)
  if attr is not None and len(attr) != edges.shape[1]:
    raise ValueError("one edge attribute row is required per edge")
  ptr = fields.pop("ptr", None)
  if ptr is None:
    ptr = np.array([0, nodes.shape[0]], np.int64)
  return MolGraph(nodes, edges, attr, ptr, fields.pop("pos", None), fields)


def from_fingerprint(value):
  """Snapshot a native RDKit bit vector, preserving its exact logical bit length."""
  from rdkit import DataStructs

  raw = np.frombuffer(DataStructs.BitVectToBinaryText(value), dtype=np.uint8)
  if raw.size % 8 == 0:
    raw = raw.view("<u8") if np.little_endian else raw
  return BitPackedArray(raw, value.GetNumBits(), 1, order="lsb")


def message_sum(graph, features, weight):
  """Project each node once and sum its messages at every destination."""
  h = features @ weight
  src, dst = graph.edge_index
  n, channels = h.shape
  offsets = (dst[:, None] * channels + np.arange(channels)).reshape(-1)
  return scatter_add(n * channels, offsets, h[src].reshape(-1)).reshape((n, channels))


@dataclass(eq=False)
class Neighbors:
  """CSR periodic neighbor list (``offsets``, ``source``, ``target``, ``shifts``) produced by :func:`periodic_neighbors`."""

  __parakeet_record__ = True
  offsets: Any
  source: Any
  target: Any
  shifts: Any


def _neighbors_of_range(pos, cell, frac, radii, pbc, cutoff2, i, j_start, j_stop, offset, target, shifts, write):
  count = 0
  for j in range(j_start, j_stop):
    dx = frac[j, 0] - frac[i, 0]
    dy = frac[j, 1] - frac[i, 1]
    dz = frac[j, 2] - frac[i, 2]
    lo0 = int(np.ceil(-dx - radii[0])) if pbc[0] else 0
    hi0 = int(np.floor(-dx + radii[0])) if pbc[0] else 0
    lo1 = int(np.ceil(-dy - radii[1])) if pbc[1] else 0
    hi1 = int(np.floor(-dy + radii[1])) if pbc[1] else 0
    lo2 = int(np.ceil(-dz - radii[2])) if pbc[2] else 0
    hi2 = int(np.floor(-dz + radii[2])) if pbc[2] else 0
    for a in range(lo0, hi0 + 1):
      for b in range(lo1, hi1 + 1):
        for c in range(lo2, hi2 + 1):
          if i == j and a == 0 and b == 0 and c == 0:
            continue
          norm = 0.0
          for k in range(3):
            d = pos[j, k] - pos[i, k] + a * cell[0, k] + b * cell[1, k] + c * cell[2, k]
            norm += d * d
          if norm < cutoff2:
            if write:
              at = offset + count
              target[at] = j
              shifts[at, 0] = a
              shifts[at, 1] = b
              shifts[at, 2] = c
            count += 1
  return count


def periodic_neighbors(pos, cell, inverse, pbc, cutoff):
  """Build directed CSR including distinct periodic images inside a strict cutoff.

  Cell vectors are rows. Supply the inverse of the same full-rank cell. The
  reciprocal-vector norms bound each image coordinate even for skewed cells.
  """
  if cutoff <= 0 or not np.isfinite(cutoff):
    raise ValueError("cutoff must be positive and finite")
  if pos.shape[1] != 3 or cell.shape != (3, 3) or inverse.shape != (3, 3) or len(pbc) != 3:
    raise ValueError("expected three-dimensional positions, cell and periodic axes")
  if not np.all(np.abs(cell @ inverse - np.eye(3)) < 1e-6):
    raise ValueError("inverse does not match the periodic cell")
  n = len(pos)
  frac = pos @ inverse
  radii = np.sqrt(np.sum(inverse * inverse, axis=0)) * cutoff
  cutoff2 = cutoff * cutoff
  empty = np.empty(0, dtype=np.int64)
  shifts0 = np.empty((0, 3), dtype=np.int64)
  block = 32
  n_blocks = (n + block - 1) // block
  if n == 0:
    return Neighbors(np.zeros(1, dtype=np.int64), empty, np.empty(0, dtype=np.int64), shifts0)
  counts_2d = imap(
    lambda ix: _neighbors_of_range(
      pos,
      cell,
      frac,
      radii,
      pbc,
      cutoff2,
      ix[0],
      ix[1] * block,
      min((ix[1] + 1) * block, n),
      0,
      empty,
      shifts0,
      False,
    ),
    (n, n_blocks),
  )
  flat_counts = counts_2d.reshape(-1)
  flat_ends = np.cumsum(flat_counts)
  ptr = np.concatenate((np.zeros(1, dtype=np.int64), flat_ends[n_blocks - 1 :: n_blocks]))
  end = ptr[-1]
  dest = np.empty(end, dtype=np.int64)
  shift = np.empty((end, 3), dtype=np.int64)
  source = np.empty(end, dtype=np.int64)

  def fill(tile):
    cnt = flat_counts[tile]
    if cnt > 0:
      i = tile // n_blocks
      b = tile - i * n_blocks
      j0 = b * block
      j1 = min(j0 + block, n)
      en = flat_ends[tile]
      st = en - cnt
      _neighbors_of_range(pos, cell, frac, radii, pbc, cutoff2, i, j0, j1, st, dest, shift, True)
      for row in range(st, en):
        source[row] = i

  parfor(fill, n * n_blocks)
  return Neighbors(ptr, source, dest, shift)


def edge_vectors(pos, cell, neighbors):
  return pos[neighbors.target] - pos[neighbors.source] + neighbors.shifts @ cell


def pair_energy(pos, cell, neighbors):
  """Lennard-Jones pair energy with sigma=epsilon=1 and both directed edges."""
  disp = edge_vectors(pos, cell, neighbors)
  r2 = np.sum(disp * disp, axis=1)
  q = 1.0 / (r2 * r2 * r2)
  return 2 * np.sum(q * (q - 1.0))


def radial_vectors(pos, cell, neighbors):
  """First-order equivariant moment: sum Gaussian-weighted directions per atom."""
  disp = edge_vectors(pos, cell, neighbors)
  r2 = np.sum(disp * disp, axis=1)
  msg = disp * (np.exp(-r2) / np.sqrt(r2))[:, None]
  flat = (3 * neighbors.source[:, None] + np.arange(3)).reshape(-1)
  return scatter_add(3 * len(pos), flat, msg.reshape(-1)).reshape((len(pos), 3))


def angular_energy(pos, cell, neighbors):
  """Rotation-invariant energy from squared first-order spherical moments."""
  moment = radial_vectors(pos, cell, neighbors)
  return 0.5 * np.sum(moment * moment)
