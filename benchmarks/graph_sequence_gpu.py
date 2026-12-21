"""Matched A100 arms for the CPU graph and sequence benchmark inputs."""

from __future__ import annotations

import numpy as np

import parakeet as par
from benchmarks.diverse_suite import dtw_inputs, jax_viterbi, numpy_viterbi, viterbi_inputs
from benchmarks.harness import time_callable
from examples.diverse_algorithms import (
  dtw_batch_par,
  make_pagerank_graph,
  pagerank_csr_comp,
  pagerank_csr_par,
  viterbi_batch_par,
)


def _dtw_diagonals(x, y):
  import jax
  import jax.numpy as jnp

  batch, steps = x.shape
  i = jnp.arange(steps + 1)
  empty = jnp.full((batch, steps + 1), jnp.inf)
  start = empty.at[:, 0].set(0.0)

  def diagonal(d, state):
    old, prev = state
    j = d - i
    west = prev
    north = jnp.roll(prev, 1, axis=1)
    nw = jnp.roll(old, 1, axis=1)
    cost = (x[:, jnp.clip(i - 1, 0, steps - 1)] - y[:, jnp.clip(j - 1, 0, steps - 1)]) ** 2
    best = jnp.minimum(west, jnp.minimum(north, nw))
    return prev, jnp.where((i > 0) & (j > 0) & (j <= steps), cost + best, jnp.inf)

  _, last = jax.lax.fori_loop(2, 2 * steps + 1, diagonal, (start, empty))
  return jnp.sqrt(last[:, -1])


def _numpy_dtw(xs, ys):
  batch, length = xs.shape
  prev = np.full((batch, length + 1), np.inf)
  prev[:, 0] = 0
  for xi in xs.T:
    curr = np.full_like(prev, np.inf)
    for j, yj in enumerate(ys.T, start=1):
      curr[:, j] = (xi - yj) ** 2 + np.minimum(curr[:, j - 1], np.minimum(prev[:, j], prev[:, j - 1]))
    prev = curr
  return np.sqrt(prev[:, -1])


def _torch_dtw_step(old, prev, x_t, y_t, i_idx, d_idx: int, steps: int):
  import torch

  j = d_idx - i_idx
  west = prev
  north = torch.roll(prev, 1, dims=1)
  nw = torch.roll(old, 1, dims=1)
  cost = (x_t[:, (i_idx - 1).clamp(0, steps - 1)] - y_t[:, (j - 1).clamp(0, steps - 1)]).square()
  best = torch.minimum(west, torch.minimum(north, nw))
  mask = (i_idx > 0) & (j > 0) & (j <= steps)
  nxt = torch.where(mask, cost + best, torch.full_like(prev, float("inf")))
  return prev, nxt


def _torch_dtw_run(x_t, y_t, step_fn):
  import torch

  batch, steps = x_t.shape
  i_idx = torch.arange(steps + 1, device=x_t.device, dtype=torch.int64)
  empty = torch.full((batch, steps + 1), float("inf"), dtype=x_t.dtype, device=x_t.device)
  start = empty.clone()
  start[:, 0] = 0.0
  old, prev = start, empty
  for d_idx in range(2, 2 * steps + 1):
    old, prev = step_fn(old, prev, x_t, y_t, i_idx, d_idx, steps)
  return torch.sqrt(prev[:, -1])


def _torch_viterbi_step(dp, lt, emit_t):
  sc = dp.unsqueeze(2) + lt.unsqueeze(0)
  mx, arg = sc.max(dim=1)
  return mx + emit_t, arg


def _torch_viterbi_run(t_li, t_lt, t_le, step_fn):
  import torch

  b_size, t_len, k = t_le.shape
  t_ar = torch.arange(b_size, device=t_le.device)
  dp = t_li.unsqueeze(0) + t_le[:, 0, :]
  bp = torch.empty((b_size, t_len, k), dtype=torch.int64, device=t_le.device)
  bp[:, 0, :] = 0
  for t in range(1, t_len):
    dp, arg = step_fn(dp, t_lt, t_le[:, t, :])
    bp[:, t, :] = arg
  scores, last = dp.max(dim=1)
  paths = torch.empty((b_size, t_len), dtype=torch.int64, device=t_le.device)
  paths[:, -1] = last
  for t in range(t_len - 1, 0, -1):
    paths[:, t - 1] = bp[t_ar, t, paths[:, t]]
  return paths, scores


def run_graph_sequence(repeats):
  import cupy
  import cupyx.scipy.sparse as cupy_sp
  import jax
  import jax.numpy as jnp
  import torch
  from scipy.sparse import csr_matrix

  from parakeet.backends.cuda import CudaDevice

  target = jax.devices("gpu")[0]
  jax.config.update("jax_enable_x64", True)
  sync = cupy.cuda.runtime.deviceSynchronize
  torch_sync = torch.cuda.synchronize
  workloads = {}

  def _make_check(expected):
    def check(result):
      results = result if isinstance(result, tuple) else (result,)
      refs = expected if isinstance(expected, tuple) else (expected,)
      for output, ref in zip(results, refs, strict=True):
        if isinstance(output, torch.Tensor):
          arr = output.detach().cpu().numpy()
        elif isinstance(output, cupy.ndarray):
          arr = output.get()
        else:
          arr = np.asarray(output)
        if ref.dtype.kind in "iu":
          np.testing.assert_array_equal(arr, ref)
        else:
          np.testing.assert_allclose(arr, ref, rtol=1e-8, atol=1e-9)

    return check

  def _try(arms: dict, name: str, fn, *, check, arm_sync=None):
    try:
      arms[name] = time_callable(fn, repeats=repeats, check=check, sync=arm_sync)
    except Exception as exc:  # noqa: BLE001
      arms[name] = {"error": f"{type(exc).__name__}: {exc}"}

  def measure(key, label, pk_variants, args, alternative, alt_args, alt_name, expected, extra_arms=None):
    check = _make_check(expected)
    arms: dict[str, dict] = {}
    with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
      inputs = tuple(par.to_device(v, backend="cuda") for v in args)
      gpu = CudaDevice.get()
      for pk_label, pk_fn in pk_variants:
        start = gpu.launches
        pk = time_callable(lambda f=pk_fn: f(*inputs), repeats=repeats, check=check, sync=sync)
        pk["launches_per_call"] = (gpu.launches - start) / (repeats + 2)
        if pk["launches_per_call"] < 1:
          raise AssertionError(f"{key} ({pk_label}) did not launch CUDA kernels")
        arms[pk_label] = pk
    j_inputs = jax.block_until_ready(jax.device_put(alt_args, target))
    comp = jax.jit(alternative)
    arms[alt_name] = time_callable(lambda: jax.block_until_ready(comp(*j_inputs)), repeats=repeats, check=check)
    if extra_arms:
      for arm_name, arm_fn, arm_sync in extra_arms:
        _try(arms, arm_name, arm_fn, check=check, arm_sync=arm_sync)
    workloads[key] = {"label": label, "arms": arms}

  # 1. Sparse Graph PageRank
  offsets, src, weights, dangling = make_pagerank_graph(100_000, 20, seed=0)
  n = len(offsets) - 1
  mat = csr_matrix((weights, src, offsets), shape=(n, n))
  scores = np.full(n, 1 / n)
  for _ in range(25):
    scores = 0.15 / n + 0.85 * (scores[dangling].sum() / n + mat @ scores)
  dst = np.repeat(np.arange(n, dtype="i"), np.diff(offsets))

  def scatter_rank(dst_a, src_a, wts, dang):
    def power(_, ranks):
      incoming = jax.ops.segment_sum(wts * ranks[src_a], dst_a, n, indices_are_sorted=True)
      return 0.15 / n + 0.85 * (jnp.sum(ranks[dang]) / n + incoming)

    return jax.lax.fori_loop(0, 25, power, jnp.full(n, 1 / n, dtype=jnp.float64))

  cp_mat = cupy_sp.csr_matrix(mat)
  cp_dang = cupy.asarray(dangling)

  def cupy_pr():
    r = cupy.full(n, 1.0 / n, dtype=cupy.float64)
    for _ in range(25):
      r = 0.15 / n + 0.85 * (cupy.sum(r[cp_dang]) / n + cp_mat @ r)
    return r

  t_mat = torch.sparse_csr_tensor(
    torch.from_numpy(offsets).cuda(),
    torch.from_numpy(src).cuda(),
    torch.from_numpy(weights).cuda(),
    size=(n, n),
  )
  t_dang = torch.from_numpy(dangling).cuda()

  def torch_pr():
    r = torch.full((n, 1), 1.0 / n, dtype=torch.float64, device="cuda")
    for _ in range(25):
      r = 0.15 / n + 0.85 * (r[t_dang].sum() / n + torch.sparse.mm(t_mat, r))
    return r.squeeze(1)

  measure(
    "pagerank_100k_gpu",
    "Sparse graph PageRank (100,000 nodes, 2,000,000 edges)",
    (("Parakeet (par.parfor)", pagerank_csr_par), ("Parakeet (comprehension)", pagerank_csr_comp)),
    (offsets, src, weights, dangling),
    scatter_rank,
    (dst, src, weights, dangling),
    "JAX (sorted segment sum)",
    scores,
    extra_arms=(
      ("CuPy (CSR SpMV)", cupy_pr, sync),
      ("PyTorch (CUDA sparse CSR mm)", torch_pr, torch_sync),
    ),
  )

  # 2. Batched Dynamic Time Warping
  dtw_args = dtw_inputs()
  tx_dtw, ty_dtw = torch.from_numpy(dtw_args[0]).cuda(), torch.from_numpy(dtw_args[1]).cuda()
  torch.compiler.reset()
  tc_dtw_step = torch.compile(_torch_dtw_step)
  measure(
    "dtw_1000x128_gpu",
    "Batched Dynamic Time Warping (1,000 × 128)",
    (("Parakeet (par.parfor)", dtw_batch_par),),
    dtw_args,
    _dtw_diagonals,
    dtw_args,
    "JAX (batched anti-diagonals)",
    _numpy_dtw(*dtw_args),
    extra_arms=(
      ("PyTorch (CUDA anti-diagonals)", lambda: _torch_dtw_run(tx_dtw, ty_dtw, _torch_dtw_step), torch_sync),
      ("PyTorch (CUDA torch.compile)", lambda: _torch_dtw_run(tx_dtw, ty_dtw, tc_dtw_step), torch_sync),
    ),
  )

  # 3. Batched HMM Viterbi
  vit_args = viterbi_inputs()
  t_li, t_lt, t_le = (torch.from_numpy(a).cuda() for a in vit_args)
  torch.compiler.reset()
  tc_vit_step = torch.compile(_torch_viterbi_step)
  measure(
    "viterbi_2000x128_gpu",
    "Batched HMM Viterbi (2,000 × 128 × 16)",
    (("Parakeet (par.parfor)", viterbi_batch_par),),
    vit_args,
    jax_viterbi,
    vit_args,
    "JAX (jit + lax.scan)",
    numpy_viterbi(*vit_args),
    extra_arms=(
      (
        "PyTorch (CUDA batched vectorized)",
        lambda: _torch_viterbi_run(t_li, t_lt, t_le, _torch_viterbi_step),
        torch_sync,
      ),
      ("PyTorch (CUDA torch.compile)", lambda: _torch_viterbi_run(t_li, t_lt, t_le, tc_vit_step), torch_sync),
    ),
  )
  return workloads
