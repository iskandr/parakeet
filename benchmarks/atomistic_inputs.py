"""Periodic geometry, energy gradients, graph messages and molecular fingerprints."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.harness import make_scale_config, time_callable, write_json
from parakeet.atomistic import Neighbors, angular_energy, message_sum, pair_energy, periodic_neighbors, radial_vectors

SCALE_CONFIGS: dict[str, dict[str, int]] = {
  "default": {"grid": 6, "mol_rep": 32, "msg_mol_rep": 32, "msg_feat": 16, "res_tile": 1},
  "suite": {"grid": 16, "mol_rep": 128, "msg_mol_rep": 1024, "msg_feat": 64, "res_tile": 64},
}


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


@par.jit
def similarity_numpy(words, query):
  common = np.bitwise_count(words & query).sum(axis=1)
  total = np.bitwise_count(words | query).sum(axis=1)
  return np.where(total == 0, 1.0, common / np.maximum(1, total))


def pair_energy_numpy(pos, box, edges):
  disp = pos[edges.target] - pos[edges.source] + edges.shifts @ box
  r2 = np.sum(disp * disp, axis=1)
  q = 1.0 / (r2 * r2 * r2)
  return 2.0 * np.sum(q * (q - 1.0))


@par.jit
def moments_numpy(pos, box, edges):
  disp = pos[edges.target] - pos[edges.source] + edges.shifts @ box
  r2 = np.sum(disp * disp, axis=1)
  out = np.zeros_like(pos)
  np.add.at(out, edges.source, disp * (np.exp(-r2) / np.sqrt(r2))[:, None])
  return out


def angular_energy_numpy(pos, box, edges):
  disp = pos[edges.target] - pos[edges.source] + edges.shifts @ box
  r2 = np.sum(disp * disp, axis=1)
  mom = np.zeros_like(pos)
  np.add.at(mom, edges.source, disp * (np.exp(-r2) / np.sqrt(r2))[:, None])
  return 0.5 * np.sum(mom * mom)


@par.jit
def messages_numpy(src, dst, features, weight):
  mapped = features @ weight
  out = np.zeros_like(mapped)
  np.add.at(out, dst, mapped[src])
  return out


def run(device, threads, repeats, *, scale: str = "default"):
  from rdkit import Chem, DataStructs
  from rdkit.Chem import rdFingerprintGenerator

  cfg = make_scale_config(scale, SCALE_CONFIGS)
  grid = cfg["grid"]
  n_atoms = grid**3
  cuda = device == "cuda"
  xp, sync = np, None
  if cuda:
    import cupy as xp

    from parakeet.backends.cuda import CudaDevice

    sync = xp.cuda.runtime.deviceSynchronize
  ref_label = "CuPy" if cuda else "NumPy"
  rng = np.random.default_rng(167)
  side, cut = 1.2 * grid, 1.85
  pos = np.indices((grid, grid, grid)).reshape(3, -1).T * (side / grid) + rng.uniform(-0.04, 0.04, (n_atoms, 3))
  cell = np.eye(3) * side
  expected_edges = lattice_neighbors(np, pos, side, cut)
  expected_grad = analytic(np, pos, side, expected_edges)
  expected_moment = analytic(np, pos, side, expected_edges, True)
  expected_angular = angular_reference(np, pos, side, expected_edges)
  base_smiles = ("CCO", "CC(=O)O", "c1ccccc1", "CCCC", "C1CCCCC1", "CO", "O=C=O", "CCN")
  smiles = base_smiles * cfg["mol_rep"]
  generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

  def parse():
    return [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]

  def pack(fps):
    return np.stack([par.from_fingerprint(f).words for f in fps])

  vectors = parse()
  res_tile = cfg["res_tile"]
  res_vectors = vectors * res_tile if res_tile > 1 else vectors
  expected_ingest_sim = np.asarray(DataStructs.BulkTanimotoSimilarity(vectors[0], vectors))
  expected_sim = np.tile(expected_ingest_sim, res_tile) if res_tile > 1 else expected_ingest_sim
  base_mols = [Chem.MolFromSmiles(s) for s in base_smiles]
  graph = par.from_molecules(base_mols * cfg["msg_mol_rep"])
  msg_feat = cfg["msg_feat"]
  x = rng.normal(size=(graph.x.shape[0], msg_feat)).astype(np.float32)
  weight = rng.normal(size=(msg_feat, msg_feat)).astype(np.float32)
  src, dst = graph.edge_index
  expected_msg = messages(np, src, dst, x, weight)

  def host(value):
    if hasattr(value, "detach"):
      return value.detach().cpu().numpy()
    return value.get() if cuda and isinstance(value, xp.ndarray) else np.asarray(value)

  def check(result, expected):
    if isinstance(expected, Neighbors):
      for field in ("offsets", "source", "target", "shifts"):
        np.testing.assert_array_equal(host(getattr(result, field)), getattr(expected, field))
    elif isinstance(expected, tuple):
      for a, b in zip(result, expected, strict=True):
        check(a, b)
    else:
      arr = np.asarray(expected)
      if arr.dtype == np.float32:
        np.testing.assert_allclose(host(result), expected, rtol=1e-4, atol=3e-5)
      else:
        np.testing.assert_allclose(host(result), expected, rtol=1e-5, atol=3e-6)

  def timed(func, expected, compiled=False, *, sync_fn=sync):
    def once():
      before = CudaDevice.get().launches if cuda and compiled else 0
      result = func()
      if cuda and compiled and CudaDevice.get().launches <= before:
        raise AssertionError("atomistic workload did not launch a CUDA kernel")
      return result

    return time_callable(once, repeats=repeats, sync=sync_fn, check=lambda result: check(result, expected))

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
    grad_np = par.value_and_grad(pair_energy_numpy)
    moment = par.jit(radial_vectors)
    angular = par.value_and_grad(angular_energy)
    angular_np = par.value_and_grad(angular_energy_numpy)
    project = par.jit(message_sum)
    args = resident((pos, cell, np.linalg.inv(cell), np.ones(3, dtype=bool)))
    positions, box = args[:2]
    edges = resident(expected_edges)
    ref_pos = xp.asarray(pos)
    ref_edges = Neighbors(*(xp.asarray(getattr(expected_edges, s)) for s in ("offsets", "source", "target", "shifts")))
    gargs = resident((graph, x, weight))
    msg_np_args = resident((src, dst, x, weight))
    ref_args = tuple(xp.asarray(a) for a in (src, dst, x, weight))
    w_ingest = pack(vectors)
    w = np.tile(w_ingest, (res_tile, 1)) if res_tile > 1 else w_ingest
    wargs = resident((w, w[0]))
    rows = {}

    def pair(name, label, compiled, alternative, expected, comparator=ref_label, extra_pk=None):
      arms_d = {"Parakeet": timed(compiled, expected, True)}
      if extra_pk:
        for pk_lbl, pk_fn in extra_pk:
          arms_d[pk_lbl] = timed(pk_fn, expected, True)
      arms_d[comparator] = timed(alternative, expected)
      rows[name] = {"label": label, "arms": arms_d}

    pair(
      "neighbors",
      f"Periodic neighbors ({n_atoms:,} atoms)",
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
      extra_pk=(("Parakeet (NumPy + value_and_grad)", lambda: grad_np(positions, box, edges)),),
    )
    pair(
      "moments",
      "Gaussian-weighted direction sums",
      lambda: moment(positions, box, edges),
      lambda: analytic(xp, ref_pos, side, ref_edges, True),
      expected_moment,
      extra_pk=(("Parakeet (NumPy np.add.at)", lambda: moments_numpy(positions, box, edges)),),
    )
    pair(
      "angular",
      "Angular energy and coordinate gradient",
      lambda: angular(positions, box, edges),
      lambda: angular_reference(xp, ref_pos, side, ref_edges),
      expected_angular,
      extra_pk=(("Parakeet (NumPy np.add.at + value_and_grad)", lambda: angular_np(positions, box, edges)),),
    )
    pair(
      "messages",
      f"Graph message passing ({len(base_smiles) * cfg['msg_mol_rep']:,} mols × {msg_feat} features)",
      lambda: project(*gargs),
      lambda: messages(xp, *ref_args),
      expected_msg,
      extra_pk=(("Parakeet (NumPy np.add.at)", lambda: messages_numpy(*msg_np_args)),),
    )
    pair(
      "resident",
      f"Resident fingerprint query ({len(res_vectors):,} molecules)",
      lambda: similarity(*wargs),
      lambda: bulk(res_vectors),
      expected_sim,
      "RDKit bulk (CPU)",
      extra_pk=(("Parakeet (NumPy bitwise_count)", lambda: similarity_numpy(*wargs)),),
    )
    pair(
      "ingest",
      f"SMILES to fingerprint similarities ({len(smiles):,} molecules)",
      from_smiles,
      lambda: bulk(parse()),
      expected_ingest_sim,
      "RDKit parse and bulk (CPU)",
    )

  try:
    import torch

    if not cuda:
      torch.set_num_threads(threads)
    t_sync = torch.cuda.synchronize if cuda else None
    t_pos = torch.as_tensor(pos, dtype=torch.float64, device=device)
    t_eye = torch.eye(n_atoms, dtype=torch.bool, device=device)
    t_zero1 = torch.zeros(1, dtype=torch.int64, device=device)
    t_e_src = torch.as_tensor(expected_edges.source, dtype=torch.int64, device=device)
    t_e_dst = torch.as_tensor(expected_edges.target, dtype=torch.int64, device=device)
    t_e_shifts = torch.as_tensor(expected_edges.shifts, dtype=torch.float64, device=device)

    def _tc_neighbors():
      delta = t_pos.unsqueeze(0) - t_pos.unsqueeze(1)
      shifts = -torch.round(delta / side).to(torch.int64)
      disp = delta + shifts.to(torch.float64) * side
      source, target = torch.nonzero(((disp * disp).sum(dim=2) < cut**2) & ~t_eye, as_tuple=True)
      offsets = torch.cat((t_zero1, torch.cumsum(torch.bincount(source, minlength=n_atoms), dim=0)))
      return Neighbors(offsets, source, target, shifts[source, target])

    rows["neighbors"]["arms"]["PyTorch (eager)"] = timed(_tc_neighbors, expected_edges, sync_fn=t_sync)

    def _tc_grad():
      p = t_pos.detach().requires_grad_(True)
      disp = p[t_e_dst] - p[t_e_src] + t_e_shifts * side
      r2 = (disp * disp).sum(dim=1)
      q = 1.0 / (r2 * r2 * r2)
      energy = 2.0 * torch.sum(q * (q - 1.0))
      (g,) = torch.autograd.grad(energy, p)
      return energy.detach(), g

    rows["gradient"]["arms"]["PyTorch (autograd)"] = timed(_tc_grad, expected_grad, sync_fn=t_sync)

    def _tc_moments(p, src_idx, dst_idx, sh):
      disp = p[dst_idx] - p[src_idx] + sh * side
      r2 = (disp * disp).sum(dim=1)
      out = torch.zeros_like(p)
      out.index_add_(0, src_idx, disp * (torch.exp(-r2) / torch.sqrt(r2)).unsqueeze(1))
      return out

    rows["moments"]["arms"]["PyTorch (eager)"] = timed(
      lambda: _tc_moments(t_pos, t_e_src, t_e_dst, t_e_shifts), expected_moment, sync_fn=t_sync
    )
    torch.compiler.reset()
    _tc_moments_c = torch.compile(_tc_moments)
    rows["moments"]["arms"]["PyTorch (torch.compile)"] = timed(
      lambda: _tc_moments_c(t_pos, t_e_src, t_e_dst, t_e_shifts), expected_moment, sync_fn=t_sync
    )

    def _tc_angular():
      p = t_pos.detach().requires_grad_(True)
      disp = p[t_e_dst] - p[t_e_src] + t_e_shifts * side
      r2 = (disp * disp).sum(dim=1)
      mom = torch.zeros_like(p)
      mom = mom.index_add(0, t_e_src, disp * (torch.exp(-r2) / torch.sqrt(r2)).unsqueeze(1))
      energy = 0.5 * torch.sum(mom * mom)
      (g,) = torch.autograd.grad(energy, p)
      return energy.detach(), g

    rows["angular"]["arms"]["PyTorch (autograd)"] = timed(_tc_angular, expected_angular, sync_fn=t_sync)

    t_src = torch.as_tensor(src, dtype=torch.int64, device=device)
    t_dst = torch.as_tensor(dst, dtype=torch.int64, device=device)
    t_x = torch.as_tensor(x, device=device)
    t_w = torch.as_tensor(weight, device=device)

    def _tc_msg(src_idx, dst_idx, feat, mat):
      mapped = feat @ mat
      out = torch.zeros_like(mapped)
      out.index_add_(0, dst_idx, mapped[src_idx])
      return out

    rows["messages"]["arms"]["PyTorch (eager)"] = timed(
      lambda: _tc_msg(t_src, t_dst, t_x, t_w), expected_msg, sync_fn=t_sync
    )
    torch.compiler.reset()
    _tc_msg_c = torch.compile(_tc_msg)
    rows["messages"]["arms"]["PyTorch (torch.compile)"] = timed(
      lambda: _tc_msg_c(t_src, t_dst, t_x, t_w), expected_msg, sync_fn=t_sync
    )

    byte_pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    t_lut = torch.as_tensor(byte_pop, device=device)
    w_bytes = np.ascontiguousarray(w).view(np.uint8).reshape(w.shape[0], -1)
    t_wb = torch.as_tensor(w_bytes, dtype=torch.uint8, device=device)
    t_qb = t_wb[0]

    def _tc_tanimoto(wb, qb, lut):
      common = lut[(wb & qb).to(torch.int64)].sum(dim=1).to(torch.float64)
      total = lut[(wb | qb).to(torch.int64)].sum(dim=1).to(torch.float64)
      return torch.where(total == 0, torch.ones_like(common), common / torch.clamp(total, min=1.0))

    rows["resident"]["arms"]["PyTorch (LUT popcount)"] = timed(
      lambda: _tc_tanimoto(t_wb, t_qb, t_lut), expected_sim, sync_fn=t_sync
    )
    torch.compiler.reset()
    _tc_tan_c = torch.compile(_tc_tanimoto)
    rows["resident"]["arms"]["PyTorch (torch.compile)"] = timed(
      lambda: _tc_tan_c(t_wb, t_qb, t_lut), expected_sim, sync_fn=t_sync
    )
  except ImportError:
    pass

  try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    jdev = jax.devices("gpu" if cuda else "cpu")[0]
    j_pos = jax.device_put(pos, jdev)
    j_e_src = jax.device_put(expected_edges.source, jdev)
    j_e_dst = jax.device_put(expected_edges.target, jdev)
    j_e_shifts = jax.device_put(expected_edges.shifts.astype(np.float64), jdev)

    @jax.jit
    def _jx_neighbor_mask(p):
      delta = p[None, :, :] - p[:, None, :]
      shifts = -jnp.rint(delta / side).astype(jnp.int64)
      disp = delta + shifts * side
      mask = (jnp.sum(disp * disp, axis=2) < cut**2) & ~jnp.eye(n_atoms, dtype=jnp.bool_)
      return mask, shifts

    @jax.jit
    def _jx_offsets(source):
      return jnp.concatenate((jnp.zeros(1, dtype=jnp.int64), jnp.cumsum(jnp.bincount(source, length=n_atoms))))

    def _jx_neighbors():
      mask, shifts = _jx_neighbor_mask(j_pos)
      source, target = jnp.nonzero(mask)
      offsets = _jx_offsets(source)
      sh = shifts[source, target]
      return jax.block_until_ready(Neighbors(offsets, source, target, sh))

    rows["neighbors"]["arms"]["JAX (jit)"] = timed(_jx_neighbors, expected_edges, sync_fn=None)

    def _jx_pair_energy(p):
      disp = p[j_e_dst] - p[j_e_src] + j_e_shifts * side
      r2 = jnp.sum(disp * disp, axis=1)
      q = 1.0 / (r2 * r2 * r2)
      return 2.0 * jnp.sum(q * (q - 1.0))

    _jx_grad_fn = jax.jit(jax.value_and_grad(_jx_pair_energy))
    rows["gradient"]["arms"]["JAX (jit value_and_grad)"] = timed(
      lambda: jax.block_until_ready(_jx_grad_fn(j_pos)), expected_grad, sync_fn=None
    )

    @jax.jit
    def _jx_moments(p):
      disp = p[j_e_dst] - p[j_e_src] + j_e_shifts * side
      r2 = jnp.sum(disp * disp, axis=1)
      return jax.ops.segment_sum(disp * (jnp.exp(-r2) / jnp.sqrt(r2))[:, None], j_e_src, num_segments=n_atoms)

    rows["moments"]["arms"]["JAX (jit)"] = timed(
      lambda: jax.block_until_ready(_jx_moments(j_pos)), expected_moment, sync_fn=None
    )

    def _jx_angular_energy(p):
      mom = _jx_moments(p)
      return 0.5 * jnp.sum(mom * mom)

    _jx_ang_fn = jax.jit(jax.value_and_grad(_jx_angular_energy))
    rows["angular"]["arms"]["JAX (jit value_and_grad)"] = timed(
      lambda: jax.block_until_ready(_jx_ang_fn(j_pos)), expected_angular, sync_fn=None
    )

    j_src, j_dst, j_x, j_w = jax.device_put((src, dst, x, weight), jdev)
    n_nodes = int(x.shape[0])

    @jax.jit
    def _jx_msg(s_idx, d_idx, feat, mat):
      mapped = jnp.matmul(feat, mat, precision=jax.lax.Precision.HIGHEST)
      return jax.ops.segment_sum(mapped[s_idx], d_idx, num_segments=n_nodes)

    rows["messages"]["arms"]["JAX (jit)"] = timed(
      lambda: jax.block_until_ready(_jx_msg(j_src, j_dst, j_x, j_w)), expected_msg, sync_fn=None
    )

    j_words = jax.device_put(w, jdev)
    j_query = jax.device_put(w[0], jdev)

    @jax.jit
    def _jx_tanimoto(words_arr, q_arr):
      common = jnp.sum(jax.lax.population_count(words_arr & q_arr), axis=1).astype(jnp.float64)
      total = jnp.sum(jax.lax.population_count(words_arr | q_arr), axis=1).astype(jnp.float64)
      return jnp.where(total == 0, 1.0, common / jnp.maximum(1.0, total))

    rows["resident"]["arms"]["JAX (jit popcount)"] = timed(
      lambda: jax.block_until_ready(_jx_tanimoto(j_words, j_query)), expected_sim, sync_fn=None
    )
  except ImportError:
    pass

  if not cuda:
    try:
      import numba

      numba.set_num_threads(threads)

      @numba.njit(parallel=True)
      def _nb_neighbors(p, box_side, cutoff):
        n = len(p)
        cut2 = cutoff * cutoff
        inv_side = 1.0 / box_side
        counts = np.zeros(n, dtype=np.int64)
        for i in numba.prange(n):
          pi0, pi1, pi2 = p[i, 0], p[i, 1], p[i, 2]
          c = 0
          for j in range(n):
            if i == j:
              continue
            d0 = p[j, 0] - pi0
            d1 = p[j, 1] - pi1
            d2 = p[j, 2] - pi2
            s0 = -np.rint(d0 * inv_side)
            s1 = -np.rint(d1 * inv_side)
            s2 = -np.rint(d2 * inv_side)
            dx = d0 + s0 * box_side
            dy = d1 + s1 * box_side
            dz = d2 + s2 * box_side
            if dx * dx + dy * dy + dz * dz < cut2:
              c += 1
          counts[i] = c
        offsets = np.zeros(n + 1, dtype=np.int64)
        for i in range(n):
          offsets[i + 1] = offsets[i] + counts[i]
        total = offsets[n]
        source = np.empty(total, dtype=np.int64)
        target = np.empty(total, dtype=np.int64)
        shifts = np.empty((total, 3), dtype=np.int64)
        for i in numba.prange(n):
          pi0, pi1, pi2 = p[i, 0], p[i, 1], p[i, 2]
          pos_out = offsets[i]
          for j in range(n):
            if i == j:
              continue
            d0 = p[j, 0] - pi0
            d1 = p[j, 1] - pi1
            d2 = p[j, 2] - pi2
            s0 = np.int64(-np.rint(d0 * inv_side))
            s1 = np.int64(-np.rint(d1 * inv_side))
            s2 = np.int64(-np.rint(d2 * inv_side))
            dx = d0 + s0 * box_side
            dy = d1 + s1 * box_side
            dz = d2 + s2 * box_side
            if dx * dx + dy * dy + dz * dz < cut2:
              source[pos_out] = i
              target[pos_out] = j
              shifts[pos_out, 0] = s0
              shifts[pos_out, 1] = s1
              shifts[pos_out, 2] = s2
              pos_out += 1
        return offsets, source, target, shifts

      rows["neighbors"]["arms"]["Numba (parallel)"] = timed(
        lambda: Neighbors(*_nb_neighbors(pos, side, cut)), expected_edges, sync_fn=None
      )

      @numba.njit(parallel=True)
      def _nb_grad(p, box_side, offsets, target, shifts):
        n = len(p)
        energies = np.zeros(n, dtype=np.float64)
        grad_out = np.zeros((n, 3), dtype=np.float64)
        for i in numba.prange(n):
          pi0, pi1, pi2 = p[i, 0], p[i, 1], p[i, 2]
          e_i = 0.0
          g0, g1, g2 = 0.0, 0.0, 0.0
          for e in range(offsets[i], offsets[i + 1]):
            j = target[e]
            dx = p[j, 0] - pi0 + shifts[e, 0] * box_side
            dy = p[j, 1] - pi1 + shifts[e, 1] * box_side
            dz = p[j, 2] - pi2 + shifts[e, 2] * box_side
            r2 = dx * dx + dy * dy + dz * dz
            q = 1.0 / (r2 * r2 * r2)
            e_i += q * (q - 1.0)
            fac = 24.0 * q * (2.0 * q - 1.0) / r2
            g0 += fac * dx
            g1 += fac * dy
            g2 += fac * dz
          energies[i] = e_i
          grad_out[i, 0] = g0
          grad_out[i, 1] = g1
          grad_out[i, 2] = g2
        return 2.0 * np.sum(energies), grad_out

      rows["gradient"]["arms"]["Numba (parallel)"] = timed(
        lambda: _nb_grad(pos, side, expected_edges.offsets, expected_edges.target, expected_edges.shifts),
        expected_grad,
        sync_fn=None,
      )

      @numba.njit(parallel=True)
      def _nb_moments(p, box_side, offsets, target, shifts):
        n = len(p)
        out = np.zeros((n, 3), dtype=np.float64)
        for i in numba.prange(n):
          pi0, pi1, pi2 = p[i, 0], p[i, 1], p[i, 2]
          m0, m1, m2 = 0.0, 0.0, 0.0
          for e in range(offsets[i], offsets[i + 1]):
            j = target[e]
            dx = p[j, 0] - pi0 + shifts[e, 0] * box_side
            dy = p[j, 1] - pi1 + shifts[e, 1] * box_side
            dz = p[j, 2] - pi2 + shifts[e, 2] * box_side
            r2 = dx * dx + dy * dy + dz * dz
            w_rad = np.exp(-r2) / np.sqrt(r2)
            m0 += dx * w_rad
            m1 += dy * w_rad
            m2 += dz * w_rad
          out[i, 0] = m0
          out[i, 1] = m1
          out[i, 2] = m2
        return out

      rows["moments"]["arms"]["Numba (parallel)"] = timed(
        lambda: _nb_moments(pos, side, expected_edges.offsets, expected_edges.target, expected_edges.shifts),
        expected_moment,
        sync_fn=None,
      )

      @numba.njit(parallel=True)
      def _nb_angular(p, box_side, offsets, target, shifts):
        n = len(p)
        mom = _nb_moments(p, box_side, offsets, target, shifts)
        grad_out = np.zeros((n, 3), dtype=np.float64)
        for i in numba.prange(n):
          pi0, pi1, pi2 = p[i, 0], p[i, 1], p[i, 2]
          mi0, mi1, mi2 = mom[i, 0], mom[i, 1], mom[i, 2]
          g0, g1, g2 = 0.0, 0.0, 0.0
          for e in range(offsets[i], offsets[i + 1]):
            j = target[e]
            dx = p[j, 0] - pi0 + shifts[e, 0] * box_side
            dy = p[j, 1] - pi1 + shifts[e, 1] * box_side
            dz = p[j, 2] - pi2 + shifts[e, 2] * box_side
            r2 = dx * dx + dy * dy + dz * dz
            w_rad = np.exp(-r2) / np.sqrt(r2)
            a0 = mom[j, 0] - mi0
            a1 = mom[j, 1] - mi1
            a2 = mom[j, 2] - mi2
            dot = dx * a0 + dy * a1 + dz * a2
            coeff = (2.0 + 1.0 / r2) * dot
            g0 += w_rad * (a0 - dx * coeff)
            g1 += w_rad * (a1 - dy * coeff)
            g2 += w_rad * (a2 - dz * coeff)
          grad_out[i, 0] = g0
          grad_out[i, 1] = g1
          grad_out[i, 2] = g2
        energy = 0.0
        for i in range(n):
          energy += mom[i, 0] * mom[i, 0] + mom[i, 1] * mom[i, 1] + mom[i, 2] * mom[i, 2]
        return 0.5 * energy, grad_out

      rows["angular"]["arms"]["Numba (parallel)"] = timed(
        lambda: _nb_angular(pos, side, expected_edges.offsets, expected_edges.target, expected_edges.shifts),
        expected_angular,
        sync_fn=None,
      )

      n_chunks = max(1, min(int(threads), 16))

      @numba.njit(parallel=True)
      def _nb_messages(s_idx, d_idx, feat, mat, chunks):
        mapped = feat @ mat
        n_nodes, n_feat = mapped.shape
        n_edges = len(s_idx)
        partials = np.zeros((chunks, n_nodes, n_feat), dtype=np.float32)
        chunk_sz = (n_edges + chunks - 1) // chunks
        for c in numba.prange(chunks):
          lo = c * chunk_sz
          hi = min(n_edges, lo + chunk_sz)
          for e in range(lo, hi):
            s = s_idx[e]
            d = d_idx[e]
            for f in range(n_feat):
              partials[c, d, f] += mapped[s, f]
        out = np.zeros((n_nodes, n_feat), dtype=np.float32)
        for v in numba.prange(n_nodes):
          for c in range(chunks):
            for f in range(n_feat):
              out[v, f] += partials[c, v, f]
        return out

      rows["messages"]["arms"]["Numba (parallel)"] = timed(
        lambda: _nb_messages(src, dst, x, weight, n_chunks), expected_msg, sync_fn=None
      )

      @numba.njit(inline="always")
      def _popcnt64(val):
        v = val - ((val >> np.uint64(1)) & np.uint64(0x5555555555555555))
        v = (v & np.uint64(0x3333333333333333)) + ((v >> np.uint64(2)) & np.uint64(0x3333333333333333))
        v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return np.int64((v * np.uint64(0x0101010101010101)) >> np.uint64(56))

      @numba.njit(parallel=True)
      def _nb_tanimoto(words_arr, q_arr):
        m, nw = words_arr.shape
        out = np.empty(m, dtype=np.float64)
        for i in numba.prange(m):
          common = np.int64(0)
          total = np.int64(0)
          for k in range(nw):
            a = words_arr[i, k]
            b = q_arr[k]
            common += _popcnt64(a & b)
            total += _popcnt64(a | b)
          out[i] = 1.0 if total == 0 else float(common) / float(total)
        return out

      rows["resident"]["arms"]["Numba (parallel)"] = timed(lambda: _nb_tanimoto(w, w[0]), expected_sim, sync_fn=None)
    except ImportError:
      pass

  return {"workloads": rows}


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
  parser.add_argument("--scale", choices=tuple(SCALE_CONFIGS), default="default")
  parser.add_argument("--threads", type=int, required=True)
  parser.add_argument("--repeats", type=int, required=True)
  parser.add_argument("--json", type=Path, required=True)
  args = parser.parse_args()
  write_json(args.json, run(args.device, args.threads, args.repeats, scale=args.scale))
