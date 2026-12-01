import numpy as np
import pytest

import parakeet as par
from parakeet.atomistic import (
  from_atoms,
  from_molecules,
  from_graph,
  from_fingerprint,
  radial_vectors,
  pair_energy,
  periodic_neighbors,
  message_sum,
)


def test_optional_atom_tables_borrow_and_inline():
  st = pytest.importorskip("biotite.structure")
  a = st.AtomArray(4)
  a.coord = np.arange(12, dtype=np.float32).reshape(4, 3)
  a.element = np.array(["C", "O", "O", "C"])
  a.res_id = np.array([1, 1, 2, 2])
  a.chain_id = np.array(["A", "A", "B", "B"])
  v = from_atoms(a)
  assert np.shares_memory(a.coord, v.coord) and np.shares_memory(a.res_id, v.arrays["res_id"])
  np.testing.assert_array_equal(v.residue_offsets, [0, 2, 4])
  np.testing.assert_array_equal(v.chain_offsets, [0, 2, 4])

  @par.jit
  def select(obj):
    return obj.coord[obj.element == "O"], obj.get_annotation("res_id")

  for x, y in zip(select(a), select.fn(a), strict=True):
    np.testing.assert_array_equal(x, y)
  stack = st.stack((a, a))
  assert np.shares_memory(from_atoms(stack).coord, stack.coord)


def test_ase_python_method():
  ase = pytest.importorskip("ase")
  a = ase.Atoms("Ar2", [[1.0, 0, 0], [2.5, 0, 0]], cell=np.eye(3) * 4, pbc=True)
  assert np.shares_memory(from_atoms(a).coord, a.positions)

  @par.jit
  def info(obj):
    return obj.get_atomic_numbers(), obj.positions + 1

  for x, y in zip(info(a), info.fn(a), strict=True):
    np.testing.assert_array_equal(x, y)


def test_pyg_batch_and_rdkit_graph_message():
  chem = pytest.importorskip("rdkit.Chem")
  a = chem.MolFromSmiles("CO")
  b = chem.MolFromSmiles("N=C=O")
  g = from_molecules([a, b])
  np.testing.assert_array_equal(g.ptr, [0, 2, 5])

  @par.jit
  def native(mol):
    return mol.edge_attr[:, 0].sum()

  assert native(b) == 8
  x = g.x.astype(np.float32)
  w = np.arange(12, dtype=np.float32).reshape(4, 3)
  ref = np.zeros((len(x), 3), dtype=np.float32)
  np.add.at(ref, g.edge_index[1], (x @ w)[g.edge_index[0]])
  np.testing.assert_array_equal(par.jit(message_sum)(g, x, w), ref)


def test_native_graph_buffers():
  torch = pytest.importorskip("torch")
  pyg = pytest.importorskip("torch_geometric.data")
  g = pyg.Data(x=torch.arange(8.0).view(4, 2), edge_index=torch.tensor([[0, 1, 3], [1, 3, 0]]))
  batch = pyg.Batch.from_data_list([g, g])
  view = from_graph(batch)
  assert view.x.ctypes.data == batch.x.data_ptr()
  np.testing.assert_array_equal(view.ptr, [0, 4, 8])

  @par.jit
  def outgoing(graph):
    return np.sum(graph.x[graph.edge_index[0]])

  assert outgoing(batch) == batch.x[batch.edge_index[0]].sum().item()


def test_fingerprint_padding():
  ds = pytest.importorskip("rdkit.DataStructs")
  from parakeet.packed import packed_tanimoto

  for size in (9, 64, 2048):
    a, b = ds.ExplicitBitVect(size), ds.ExplicitBitVect(size)
    a.SetBit(size - 1)
    b.SetBit(size - 1)
    b.SetBit(0)
    assert len(from_fingerprint(a)) == size
    assert par.jit(packed_tanimoto)(a, b) == ds.TanimotoSimilarity(a, b)


def test_skew_cell_images_and_forces():
  ase = pytest.importorskip("ase")
  from ase.neighborlist import neighbor_list

  pos = np.array([[0.2, 0.1, 0], [1.6, 0.2, 0], [2.2, 1.0, 0.1]])
  cell = np.array([[3.0, 0, 0], [1.4, 2.3, 0], [0, 0, 5]])
  for pbc, cut in [([True, True, False], 3.2), ([False] * 3, 0.2)]:
    atoms = ase.Atoms("Ar3", positions=pos, cell=cell, pbc=pbc)
    expected = neighbor_list("ijS", atoms, cut)
    edges = par.jit(periodic_neighbors)(pos, cell, np.linalg.inv(cell), np.array(pbc), cut)

    def edgeset(i, j, s):
      return sorted((int(a), int(b), *map(int, shift)) for a, b, shift in zip(i, j, s, strict=True))

    assert edgeset(edges.source, edges.target, edges.shifts) == edgeset(*expected)
    disp = pos[edges.target] - pos[edges.source] + edges.shifts @ cell
    r2 = np.sum(disp * disp, axis=1)
    q = 1 / (r2**3)
    e, g = par.value_and_grad(pair_energy)(pos, cell, edges)
    np.testing.assert_allclose(e, 2 * np.sum(q * (q - 1)))
    analytical = np.zeros_like(pos)
    dg = (-12 * q * (2 * q - 1) / r2)[:, None] * disp
    np.add.at(analytical, edges.source, -dg)
    np.add.at(analytical, edges.target, dg)
    np.testing.assert_allclose(g, analytical, atol=1e-7)
    theta = 0.42
    rot = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1.0]])
    moments = par.jit(radial_vectors)
    np.testing.assert_allclose(moments(pos @ rot, cell @ rot, edges), moments(pos, cell, edges) @ rot, atol=1e-8)


def test_angular_forces_and_dense_fingerprint_query():
  from parakeet.atomistic import angular_energy
  from benchmarks.atomistic_inputs import angular_reference, lattice_neighbors, similarity

  pos = np.array([[0.0, 0.0, 0.0], [1.05, 0.1, 0], [0.3, 1.13, 0.2]])
  cell = np.eye(3) * 6
  edges = lattice_neighbors(np, pos, 6.0, 1.8)
  e, g = par.value_and_grad(angular_energy)(pos, cell, edges)
  ref_e, ref_g = angular_reference(np, pos, 6.0, edges)
  np.testing.assert_allclose(e, ref_e)
  np.testing.assert_allclose(g, ref_g, atol=1e-7)
  data = np.array([[3, 0], [1, 1], [0, 0]], np.uint64)
  np.testing.assert_allclose(similarity(data, data[0]), [1, 1 / 3, 0])
