"""Matched A100 arms for the CPU graph and sequence benchmark inputs."""

import numpy as np

import parakeet as par
from benchmarks.diverse_suite import dtw_inputs, jax_viterbi, numpy_viterbi, viterbi_inputs
from benchmarks.harness import time_callable
from examples.diverse_algorithms import dtw_batch_par, make_pagerank_graph, pagerank_csr_par, viterbi_batch_par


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


def run_graph_sequence(repeats):
  import cupy
  import jax
  import jax.numpy as jnp
  from scipy.sparse import csr_matrix

  from parakeet.backends.cuda import CudaDevice

  target = jax.devices("gpu")[0]
  jax.config.update("jax_enable_x64", True)
  sync = cupy.cuda.runtime.deviceSynchronize
  workloads = {}

  def measure(key, label, fn, args, alternative, alt_args, alt_name, expected):
    def check(result):
      results = result if isinstance(result, tuple) else (result,)
      refs = expected if isinstance(expected, tuple) else (expected,)
      for output, ref in zip(results, refs, strict=True):
        if ref.dtype.kind in "iu":
          np.testing.assert_array_equal(np.asarray(output), ref)
        else:
          np.testing.assert_allclose(np.asarray(output), ref, rtol=1e-8, atol=1e-9)

    with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
      inputs = tuple(par.to_device(v, backend="cuda") for v in args)
      gpu = CudaDevice.get()
      start = gpu.launches
      pk = time_callable(lambda: fn(*inputs), repeats=repeats, check=check, sync=sync)
      pk["launches_per_call"] = (gpu.launches - start) / (repeats + 2)
      if pk["launches_per_call"] < 1:
        raise AssertionError(f"{key} did not launch CUDA kernels")
    inputs = jax.block_until_ready(jax.device_put(alt_args, target))
    comp = jax.jit(alternative)
    alt = time_callable(lambda: jax.block_until_ready(comp(*inputs)), repeats=repeats, check=check)
    workloads[key] = {"label": label, "arms": {"Parakeet (par.parfor)": pk, alt_name: alt}}

  offsets, src, weights, dangling = make_pagerank_graph(100_000, 20, seed=0)
  n = len(offsets) - 1
  mat = csr_matrix((weights, src, offsets), shape=(n, n))
  scores = np.full(n, 1 / n)
  for _ in range(25):
    scores = 0.15 / n + 0.85 * (scores[dangling].sum() / n + mat @ scores)
  dst = np.repeat(np.arange(n, dtype="i"), np.diff(offsets))

  def scatter_rank(dst, src, weights, dang):
    def power(_, ranks):
      incoming = jax.ops.segment_sum(weights * ranks[src], dst, n, indices_are_sorted=True)
      return 0.15 / n + 0.85 * (jnp.sum(ranks[dang]) / n + incoming)

    return jax.lax.fori_loop(0, 25, power, jnp.full(n, 1 / n, dtype=jnp.float64))

  measure(
    "pagerank_100k_gpu",
    "Sparse graph PageRank (100,000 nodes, 2,000,000 edges)",
    pagerank_csr_par,
    (offsets, src, weights, dangling),
    scatter_rank,
    (dst, src, weights, dangling),
    "JAX (sorted segment sum)",
    scores,
  )
  args = dtw_inputs()
  measure(
    "dtw_1000x128_gpu",
    "Batched Dynamic Time Warping (1,000 × 128)",
    dtw_batch_par,
    args,
    _dtw_diagonals,
    args,
    "JAX (batched anti-diagonals)",
    _numpy_dtw(*args),
  )
  args = viterbi_inputs()
  measure(
    "viterbi_2000x128_gpu",
    "Batched HMM Viterbi (2,000 × 128 × 16)",
    viterbi_batch_par,
    args,
    jax_viterbi,
    args,
    "JAX (jit + lax.scan)",
    numpy_viterbi(*args),
  )
  return workloads
