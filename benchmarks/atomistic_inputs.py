"""Periodic geometry, energy gradients, graph messages and molecular fingerprints."""

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import time_callable, write_json
from parakeet.atomistic import Neighbors, angular_energy, message_sum, pair_energy, periodic_neighbors, radial_vectors


def lattice_neighbors(xp, positions, side, cutoff):
  delta = positions[None, :, :] - positions[:, None, :]
  shifts = -xp.rint(delta / side).astype(xp.int64)
  disp = delta + shifts * side
  source, target = xp.nonzero((xp.sum(disp * disp, axis=2) < cutoff**2) & ~xp.eye(len(positions), dtype=bool))
  offsets = xp.concatenate((xp.zeros(1, dtype=xp.int64), xp.cumsum(xp.bincount(source, minlength=len(positions)))))
  return Neighbors(offsets, source, target, shifts[source, target])


def analytic(xp, pos, side, edges, moment=False):
  disp = pos[edges.target] - pos[edges.source] + edges.shifts * side
  r2 = xp.sum(disp * disp, axis=1)
  result = xp.zeros_like(pos)
  if moment:
    xp.add.at(result, edges.source, disp * (xp.exp(-r2) / xp.sqrt(r2))[:, None])
    return result
  q = 1 / (r2**3)
  derivative = (-12 * q * (2 * q - 1) / r2)[:, None] * disp
  xp.add.at(result, edges.source, -derivative)
  xp.add.at(result, edges.target, derivative)
  return 2 * xp.sum(q * (q - 1)), result


def angular_reference(xp, pos, side, edges):
  moment = analytic(xp, pos, side, edges, True)
  disp = pos[edges.target] - pos[edges.source] + edges.shifts * side
  r2 = xp.sum(disp * disp, axis=1)
  radial = xp.exp(-r2) / xp.sqrt(r2)
  adj = moment[edges.source]
  derivative = radial[:, None] * (adj - disp * ((2 + 1 / r2) * xp.sum(disp * adj, axis=1))[:, None])
  gradient = xp.zeros_like(pos)
  xp.add.at(gradient, edges.source, -derivative)
  xp.add.at(gradient, edges.target, derivative)
  return 0.5 * xp.sum(moment * moment), gradient


def messages(xp, src, dst, x, weight):
  mapped = x @ weight
  result = xp.zeros_like(mapped)
  xp.add.at(result, dst, mapped[src])
  return result


@par.jit
def similarity(words, query):
  common = par.popcount(words & query).sum(axis=1)
  total = par.popcount(words | query).sum(axis=1)
  return np.where(total == 0, 1.0, common / np.maximum(1, total))


def run(device, threads, repeats):
  from rdkit import Chem, DataStructs
  from rdkit.Chem import rdFingerprintGenerator

  cuda = device == "cuda"
  xp, sync = np, None
  if cuda:
    import cupy as xp

    from parakeet.backends.cuda import CudaDevice

    sync = xp.cuda.runtime.deviceSynchronize
  ref_label = "CuPy" if cuda else "NumPy"
  rng = np.random.default_rng(167)
  side, cut = 7.2, 1.85
  pos = np.indices((6, 6, 6)).reshape(3, -1).T * (side / 6) + rng.uniform(-0.04, 0.04, (216, 3))
  cell = np.eye(3) * side
  expected_edges = lattice_neighbors(np, pos, side, cut)
  expected_grad = analytic(np, pos, side, expected_edges)
  expected_moment = analytic(np, pos, side, expected_edges, True)
  smiles = ("CCO", "CC(=O)O", "c1ccccc1", "CCCC", "C1CCCCC1", "CO", "O=C=O", "CCN") * 32
  generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

  def parse():
    return [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]

  def pack(fps):
    return np.stack([par.from_fingerprint(f).words for f in fps])

  vectors = parse()
  expected_sim = np.asarray(DataStructs.BulkTanimotoSimilarity(vectors[0], vectors))
  graph = par.from_molecules([Chem.MolFromSmiles(s) for s in smiles])
  x = rng.normal(size=(graph.x.shape[0], 16)).astype(np.float32)
  weight = rng.normal(size=(16, 16)).astype(np.float32)
  src, dst = graph.edge_index
  expected_msg = messages(np, src, dst, x, weight)

  def host(value):
    return value.get() if cuda and isinstance(value, xp.ndarray) else np.asarray(value)

  def check(result, expected):
    if isinstance(expected, Neighbors):
      for field in ("offsets", "source", "target", "shifts"):
        np.testing.assert_array_equal(host(getattr(result, field)), getattr(expected, field))
    elif isinstance(expected, tuple):
      for a, b in zip(result, expected, strict=True):
        check(a, b)
    else:
      np.testing.assert_allclose(host(result), expected, rtol=1e-5, atol=3e-6)

  def timed(func, expected, compiled=False):
    def once():
      before = CudaDevice.get().launches if cuda and compiled else 0
      result = func()
      if cuda and compiled and CudaDevice.get().launches <= before:
        raise AssertionError("atomistic workload did not launch a CUDA kernel")
      return result

    return time_callable(once, repeats=repeats, sync=sync, check=lambda result: check(result, expected))

  def resident(obj):
    return par.to_device(obj, backend="cuda") if cuda else obj

  def bulk(fps):
    return DataStructs.BulkTanimotoSimilarity(fps[0], fps)

  def from_smiles():
    w = pack(parse())
    return similarity(*resident((w, w[0])))

  with par.options(
    backend="cuda" if cuda else "multicore", num_threads=threads, device_threshold=1, device_fallback="error"
  ):
    neighbors = par.jit(periodic_neighbors)
    grad = par.value_and_grad(pair_energy)
    moment = par.jit(radial_vectors)
    angular = par.value_and_grad(angular_energy)
    project = par.jit(message_sum)
    args = resident((pos, cell, np.linalg.inv(cell), np.ones(3, dtype=bool)))
    positions, box = args[:2]
    edges = resident(expected_edges)
    ref_pos = xp.asarray(pos)
    ref_edges = Neighbors(*(xp.asarray(getattr(expected_edges, s)) for s in ("offsets", "source", "target", "shifts")))
    gargs = resident((graph, x, weight))
    ref_args = tuple(xp.asarray(a) for a in (src, dst, x, weight))
    w = pack(vectors)
    wargs = resident((w, w[0]))
    rows = {}

    def pair(name, label, compiled, alternative, expected, comparator=ref_label):
      rows[name] = {
        "label": label,
        "arms": {"Parakeet": timed(compiled, expected, True), comparator: timed(alternative, expected)},
      }

    pair(
      "neighbors",
      "Periodic neighbors (216 atoms)",
      lambda: neighbors(*args, cut),
      lambda: lattice_neighbors(xp, ref_pos, side, cut),
      expected_edges,
    )
    pair(
      "gradient",
      "Pair energy and coordinate gradient",
      lambda: grad(positions, box, edges),
      lambda: analytic(xp, ref_pos, side, ref_edges),
      expected_grad,
    )
    pair(
      "moments",
      "Gaussian-weighted direction sums",
      lambda: moment(positions, box, edges),
      lambda: analytic(xp, ref_pos, side, ref_edges, True),
      expected_moment,
    )
    pair(
      "angular",
      "Angular energy and coordinate gradient",
      lambda: angular(positions, box, edges),
      lambda: angular_reference(xp, ref_pos, side, ref_edges),
      angular_reference(np, pos, side, expected_edges),
    )
    pair(
      "messages",
      "Graph message passing (16 features)",
      lambda: project(*gargs),
      lambda: messages(xp, *ref_args),
      expected_msg,
    )
    pair(
      "resident",
      "Resident fingerprint query (256 molecules)",
      lambda: similarity(*wargs),
      lambda: bulk(vectors),
      expected_sim,
      "RDKit bulk (CPU)",
    )
    pair(
      "ingest",
      "SMILES to fingerprint similarities",
      from_smiles,
      lambda: bulk(parse()),
      expected_sim,
      "RDKit parse and bulk (CPU)",
    )
    return {"workloads": rows}


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
  parser.add_argument("--threads", type=int, required=True)
  parser.add_argument("--repeats", type=int, required=True)
  parser.add_argument("--json", type=Path, required=True)
  args = parser.parse_args()
  write_json(args.json, run(args.device, args.threads, args.repeats))
