"""Matched A100 arms for the CPU graph and sequence benchmark inputs."""

from __future__ import annotations

import numpy as np

import parakeet as par
from benchmarks.diverse_suite import (
  dtw_inputs,
  jax_dtw_diagonals,
  jax_pagerank_fn,
  jax_viterbi,
  numpy_viterbi,
  torch_dtw_run,
  torch_dtw_step,
  torch_pagerank_run,
  torch_viterbi_run,
  torch_viterbi_step,
  viterbi_inputs,
)
from benchmarks.harness import parakeet_only_mode, time_callable
from examples.diverse_algorithms import (
  dtw_batch_par,
  make_pagerank_graph,
  pagerank_csr_comp,
  pagerank_csr_par,
  viterbi_batch_par,
)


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


def run_graph_sequence(repeats):
  import cupy
  import cupyx.scipy.sparse as cupy_sp
  import jax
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
    if not parakeet_only_mode():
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
    return jax_pagerank_fn(dst_a, src_a, wts, dang, n_nodes=n, n_iters=25, damping=0.85)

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
      ("PyTorch (CUDA sparse CSR mm)", lambda: torch_pagerank_run(t_mat, t_dang, n, 25, 0.85), torch_sync),
    ),
  )

  # 2. Batched Dynamic Time Warping
  dtw_args = dtw_inputs()
  tx_dtw, ty_dtw = torch.from_numpy(dtw_args[0]).cuda(), torch.from_numpy(dtw_args[1]).cuda()
  torch.compiler.reset()
  tc_dtw_step = torch.compile(torch_dtw_step)
  measure(
    "dtw_1000x128_gpu",
    "Batched Dynamic Time Warping (1,000 × 128)",
    (("Parakeet (par.parfor)", dtw_batch_par),),
    dtw_args,
    jax_dtw_diagonals,
    dtw_args,
    "JAX (batched anti-diagonals)",
    _numpy_dtw(*dtw_args),
    extra_arms=(
      ("PyTorch (CUDA anti-diagonals)", lambda: torch_dtw_run(tx_dtw, ty_dtw, torch_dtw_step), torch_sync),
      ("PyTorch (CUDA torch.compile)", lambda: torch_dtw_run(tx_dtw, ty_dtw, tc_dtw_step), torch_sync),
    ),
  )

  # 3. Batched HMM Viterbi
  vit_args = viterbi_inputs()
  t_li, t_lt, t_le = (torch.from_numpy(a).cuda() for a in vit_args)
  torch.compiler.reset()
  tc_vit_step = torch.compile(torch_viterbi_step)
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
        lambda: torch_viterbi_run(t_li, t_lt, t_le, torch_viterbi_step),
        torch_sync,
      ),
      ("PyTorch (CUDA torch.compile)", lambda: torch_viterbi_run(t_li, t_lt, t_le, tc_vit_step), torch_sync),
    ),
  )
  return workloads
