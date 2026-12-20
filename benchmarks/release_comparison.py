"""Reference-checked cross-framework benchmarks on CPU or GPU.

Evaluates five workloads (exact 1-NN, RBF kernel regression, causal attention,
cut cross-entropy, and GBDT histogram split) across distinct Parakeet surface
implementations and installed baselines (NumPy, Numba, SciPy, scikit-learn,
Faiss, PyKeOps, CuPy, PyTorch eager/SDPA/compile, JAX jit).

Usage::

    python -m benchmarks.release_comparison cpu out_cpu.json --threads 32
    python -m benchmarks.release_comparison array out_gpu.json --scale release
    python -m benchmarks.release_comparison array out_gpu_tf32.json --scale large --tensor-cores
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np


def cases(scale: str = "release"):
  """Yield ``(task, host_args, reference)`` benchmark cases.

  ``scale="release"`` matches the standard comparison shapes.
  ``scale="large"`` targets larger GPU shapes where materializing pairwise or
  score matrices allocates 1-4 GiB intermediates.
  ``scale="suite"`` calibrates all 5 workloads so even the fastest NVIDIA A100
  comparator runs > 10 ms while using the exact same problem shapes on CPU.
  """
  rng = np.random.default_rng(123)
  if scale in ("large", "suite"):
    if scale == "suite":
      n, m, d = 24576, 98304, 32
      attn_shape = (3, 8, 16, 4096, 64)
      cce_m, cce_k, cce_v = 16384, 512, 65536
      split_n = 40_000_000
    else:
      n, m, d = 16384, 65536, 32
      attn_shape = (3, 4, 16, 4096, 64)
      cce_m, cce_k, cce_v = 4096, 512, 65536
      split_n = 10_000_000

    x = rng.standard_normal((n, d), dtype=np.float32)
    y = rng.standard_normal((m, d), dtype=np.float32)
    v = rng.standard_normal((m, 4), dtype=np.float32)
    sample_idx = np.linspace(0, n - 1, 64, dtype=np.int64)
    y64, v64 = y.astype("d"), v.astype("d")
    nn_ref, rbf_ref = [], []
    for q_row in x[sample_idx]:
      dist = np.square(y64 - q_row).sum(1)
      nn_ref.append(dist.argmin())
      p = np.exp(dist.min() - dist)
      rbf_ref.append((p @ v64) / p.sum())
    yield "nn", (x, y), (sample_idx, np.asarray(nn_ref))
    yield "rbf", (x, y, v), (sample_idx, np.asarray(rbf_ref))

    q, k, va = rng.standard_normal(attn_shape, dtype=np.float32) * np.float32(0.2)
    t_len = attn_shape[3]
    t_idx = np.concatenate([np.arange(32), np.arange(t_len - 32, t_len)])
    q0, k0, v0 = q[0, 0, t_idx].astype("d"), k[0, 0].astype("d"), va[0, 0].astype("d")
    scores = (q0 @ k0.T) / 8.0
    scores = np.where(t_idx[:, None] >= np.arange(t_len)[None, :], scores, -np.inf)
    probs = np.exp(scores - scores.max(-1, keepdims=True))
    yield "causal", (q, k, va), (t_idx, (probs / probs.sum(-1, keepdims=True)) @ v0)

    h = rng.standard_normal((cce_m, cce_k), dtype=np.float32) * np.float32(0.05)
    w = rng.standard_normal((cce_k, cce_v), dtype=np.float32) * np.float32(0.05)
    targets = rng.integers(cce_v, size=cce_m, dtype=np.int64)
    losses = []
    w64 = w.astype("d")
    for start in range(0, cce_m, 256):
      hb = h[start : start + 256].astype("d")
      tb = targets[start : start + 256]
      lg = hb @ w64
      z = lg - lg.max(1, keepdims=True)
      losses.append(np.log(np.exp(z).sum(1)) - z[np.arange(len(hb)), tb])
    yield "cce", (h, w, targets), np.mean(np.concatenate(losses))

    ids = rng.integers(256, size=split_n, dtype=np.int64)
    g = rng.standard_normal(len(ids), dtype=np.float32) + np.where(ids < 71, -0.25, 0.25).astype("f")
    hessian = rng.uniform(0.1, 1.0, len(ids)).astype("f")
    gl, hl = [np.bincount(ids, weights=a, minlength=256).cumsum() for a in (g, hessian)]
    gain = gl**2 / (hl + 1) + (gl[-1] - gl) ** 2 / (hl[-1] - hl + 1)
    yield "split", (ids, g, hessian), np.array([gain.argmax(), gain.max()])
    return

  for n, m, d in [(256, 1024, 3), (1024, 4096, 32)]:
    x = rng.standard_normal((n, d), dtype=np.float32)
    y = rng.standard_normal((m, d), dtype=np.float32)
    v = rng.standard_normal((m, 4), dtype=np.float32)
    y64, v64 = y.astype("d"), v.astype("d")
    nn_ref, rbf_ref = [], []
    for q_row in x:
      dist = np.square(y64 - q_row).sum(1)
      nn_ref.append(dist.argmin())
      p = np.exp(dist.min() - dist)
      rbf_ref.append((p @ v64) / p.sum())
    yield "nn", (x, y), np.asarray(nn_ref)
    yield "rbf", (x, y, v), np.asarray(rbf_ref)

  q, k, v = rng.standard_normal((3, 1, 4, 512, 64), dtype=np.float32)
  scores = (q.astype("d") @ k.astype("d").swapaxes(-2, -1)) / 8
  scores = np.where(np.tri(512, dtype=bool), scores, -np.inf)
  probs = np.exp(scores - scores.max(-1, keepdims=True))
  yield "causal", (q, k, v), (probs / probs.sum(-1, keepdims=True)) @ v

  h = rng.standard_normal((512, 128), dtype=np.float32)
  w = rng.standard_normal((128, 2048), dtype=np.float32)
  targets = rng.integers(2048, size=512, dtype=np.int64)
  logits = h.astype("d") @ w.astype("d")
  z = logits - logits.max(1, keepdims=True)
  yield "cce", (h, w, targets), np.mean(np.log(np.exp(z).sum(1)) - z[np.arange(512), targets])

  ids = rng.integers(256, size=262144, dtype=np.int64)
  g = rng.standard_normal(len(ids), dtype=np.float32) + np.where(ids < 71, -0.25, 0.25).astype("f")
  hessian = rng.uniform(0.1, 1.0, len(ids)).astype("f")
  gl, hl = [np.bincount(ids, weights=a, minlength=256).cumsum() for a in (g, hessian)]
  gain = gl**2 / (hl + 1) + (gl[-1] - gl) ** 2 / (hl[-1] - hl + 1)
  yield "split", (ids, g, hessian), np.array([gain.argmax(), gain.max()])


def broadcast(xp, task: str, args):
  """Reference array-API expression shared by NumPy, CuPy, and JAX."""
  x, y, *rest = args
  if task == "cce":
    z = x @ y
    z = z - z.max(1, keepdims=True)
    return (xp.log(xp.exp(z).sum(1)) - z[xp.arange(x.shape[0]), rest[0]]).mean()
  if task == "split":

    def histogram(weights):
      h = xp.zeros(256, dtype=weights.dtype)
      if hasattr(h, "at"):
        return h.at[x].add(weights)
      xp.add.at(h, x, weights)
      return h

    gl, hl = histogram(y).cumsum(), histogram(rest[0]).cumsum()
    gain = gl**2 / (hl + 1) + (gl[-1] - gl) ** 2 / (hl[-1] - hl + 1)
    idx = gain.argmax()
    return xp.stack((idx.astype(gl.dtype), gain[idx]))
  if task == "nn":
    return xp.argmin(xp.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1), axis=1)
  if task == "rbf":
    scores = -xp.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
  else:
    scores = xp.where(xp.tri(x.shape[-2], dtype=bool), (x @ y.swapaxes(-1, -2)) / 8, -float("inf"))
  probs = xp.exp(scores - scores.max(-1, keepdims=True))
  return (probs / probs.sum(-1, keepdims=True)) @ rest[0]


_NUMBA_CPU_KERNELS: dict[str, object] = {}


def _numba_cpu_adapter(task: str, args, num_threads: int):
  """Optional Numba ``@njit(parallel=True)`` baseline for CPU comparisons."""
  import numba

  numba.set_num_threads(num_threads)

  if task == "nn":
    nb_1nn = _NUMBA_CPU_KERNELS.get("nn")
    if nb_1nn is None:

      @numba.njit(parallel=True, fastmath=False)
      def nb_1nn(x, y):
        n, d = x.shape
        m = y.shape[0]
        out = np.empty(n, dtype=np.int64)
        for i in numba.prange(n):
          best_d = np.float32(np.inf)
          best_j = 0
          for j in range(m):
            acc = np.float32(0.0)
            for k in range(d):
              diff = x[i, k] - y[j, k]
              acc += diff * diff
            if acc < best_d:
              best_d = acc
              best_j = j
          out[i] = best_j
        return out

      _NUMBA_CPU_KERNELS["nn"] = nb_1nn

    x, y = args
    return "numba-parallel", lambda: nb_1nn(x, y)

  if task == "rbf":
    nb_rbf = _NUMBA_CPU_KERNELS.get("rbf")
    if nb_rbf is None:

      @numba.njit(parallel=True, fastmath=False)
      def nb_rbf(x, y, v):
        n, d = x.shape
        m = y.shape[0]
        c = v.shape[1]
        out = np.empty((n, c), dtype=np.float32)
        for i in numba.prange(n):
          max_s = np.float32(-np.inf)
          denom = np.float32(0.0)
          acc = np.zeros(c, dtype=np.float32)
          for j in range(m):
            dist = np.float32(0.0)
            for k in range(d):
              diff = x[i, k] - y[j, k]
              dist += diff * diff
            s = -dist
            if s > max_s:
              scale = np.float32(np.exp(max_s - s)) if max_s > -np.inf else np.float32(0.0)
              denom = denom * scale + np.float32(1.0)
              for col in range(c):
                acc[col] = acc[col] * scale + v[j, col]
              max_s = s
            else:
              w = np.float32(np.exp(s - max_s))
              denom += w
              for col in range(c):
                acc[col] += w * v[j, col]
          for col in range(c):
            out[i, col] = acc[col] / denom
        return out

      _NUMBA_CPU_KERNELS["rbf"] = nb_rbf

    x, y, v = args
    return "numba-parallel", lambda: nb_rbf(x, y, v)

  if task == "split":

    @numba.njit(parallel=False)
    def nb_split(ids, grads, hess):
      g_hist = np.zeros(256, dtype=np.float32)
      h_hist = np.zeros(256, dtype=np.float32)
      for i in range(len(ids)):
        b = ids[i]
        g_hist[b] += grads[i]
        h_hist[b] += hess[i]
      gl = np.cumsum(g_hist)
      hl = np.cumsum(h_hist)
      g_tot = gl[255]
      h_tot = hl[255]
      best_gain = np.float32(-np.inf)
      best_bin = 0
      for b in range(256):
        gr = g_tot - gl[b]
        hr = h_tot - hl[b]
        gain = (gl[b] * gl[b]) / (hl[b] + np.float32(1.0)) + (gr * gr) / (hr + np.float32(1.0))
        if gain > best_gain:
          best_gain = gain
          best_bin = b
      out = np.empty(2, dtype=np.float32)
      out[0] = np.float32(best_bin)
      out[1] = best_gain
      return out

    @numba.njit(parallel=True)
    def nb_split_parallel(ids, grads, hess, nchunks):
      n = len(ids)
      g_loc = np.zeros((nchunks, 256), dtype=np.float32)
      h_loc = np.zeros((nchunks, 256), dtype=np.float32)
      chunk = (n + nchunks - 1) // nchunks
      for c in numba.prange(nchunks):
        lo = c * chunk
        hi = min(n, lo + chunk)
        for i in range(lo, hi):
          b = ids[i]
          g_loc[c, b] += grads[i]
          h_loc[c, b] += hess[i]
      g_hist = np.zeros(256, dtype=np.float32)
      h_hist = np.zeros(256, dtype=np.float32)
      for c in range(nchunks):
        for b in range(256):
          g_hist[b] += g_loc[c, b]
          h_hist[b] += h_loc[c, b]
      gl = np.cumsum(g_hist)
      hl = np.cumsum(h_hist)
      g_tot = gl[255]
      h_tot = hl[255]
      best_gain = np.float32(-np.inf)
      best_bin = 0
      for b in range(256):
        gr = g_tot - gl[b]
        hr = h_tot - hl[b]
        gain = (gl[b] * gl[b]) / (hl[b] + np.float32(1.0)) + (gr * gr) / (hr + np.float32(1.0))
        if gain > best_gain:
          best_gain = gain
          best_bin = b
      out = np.empty(2, dtype=np.float32)
      out[0] = np.float32(best_bin)
      out[1] = best_gain
      return out

    ids, grads, hess = args
    nchunks = max(2, min(num_threads, 32))
    return [
      ("numba-parallel", lambda: nb_split_parallel(ids, grads, hess, nchunks)),
      ("numba", lambda: nb_split(ids, grads, hess)),
    ]

  if task == "causal":
    nb_causal = _NUMBA_CPU_KERNELS.get("causal")
    if nb_causal is None:

      @numba.njit(parallel=True, fastmath=False)
      def nb_causal(q, k, v):
        bsz, n_heads, seq_len, dim = q.shape
        out = np.empty_like(q)
        scale = np.float32(1.0 / 8.0)
        total_rows = bsz * n_heads * seq_len
        for flat in numba.prange(total_rows):
          b = flat // (n_heads * seq_len)
          rem = flat - b * (n_heads * seq_len)
          h = rem // seq_len
          t = rem - h * seq_len
          max_s = np.float32(-np.inf)
          denom = np.float32(0.0)
          acc = np.zeros(dim, dtype=np.float32)
          for j in range(t + 1):
            dot = np.float32(0.0)
            for d in range(dim):
              dot += q[b, h, t, d] * k[b, h, j, d]
            s = dot * scale
            if s > max_s:
              sc = np.float32(np.exp(max_s - s)) if max_s > -np.inf else np.float32(0.0)
              denom = denom * sc + np.float32(1.0)
              for d in range(dim):
                acc[d] = acc[d] * sc + v[b, h, j, d]
              max_s = s
            else:
              w = np.float32(np.exp(s - max_s))
              denom += w
              for d in range(dim):
                acc[d] += w * v[b, h, j, d]
          inv_d = np.float32(1.0) / denom
          for d in range(dim):
            out[b, h, t, d] = acc[d] * inv_d
        return out

      _NUMBA_CPU_KERNELS["causal"] = nb_causal

    q, k, v = args
    return "numba-parallel", lambda: nb_causal(q, k, v)

  if task == "cce":
    nb_cce_tile = _NUMBA_CPU_KERNELS.get("cce_tile")
    if nb_cce_tile is None:

      @numba.njit(parallel=True, fastmath=False)
      def nb_cce_tile(logits, targets):
        n_rows, vocab = logits.shape
        row_losses = np.empty(n_rows, dtype=np.float64)
        for i in numba.prange(n_rows):
          mx = logits[i, 0]
          for j in range(1, vocab):
            val = logits[i, j]
            if val > mx:
              mx = val
          se = 0.0
          for j in range(vocab):
            se += np.exp(np.float64(logits[i, j] - mx))
          row_losses[i] = np.log(se) - np.float64(logits[i, targets[i]] - mx)
        total = 0.0
        for i in range(n_rows):
          total += row_losses[i]
        return total

      _NUMBA_CPU_KERNELS["cce_tile"] = nb_cce_tile

    h, w, targets = args

    def _run_nb_cce():
      m = h.shape[0]
      blk = 256
      total = 0.0
      for lo in range(0, m, blk):
        hi = min(m, lo + blk)
        logits = h[lo:hi] @ w
        total += nb_cce_tile(logits, targets[lo:hi])
      return np.float32(total / float(m))

    return "numba-parallel", _run_nb_cce

  return None


def _parakeet_implementations(task: str, *, include_loops: bool = True):
  import parakeet as pk
  from examples.algebraic_gallery import (
    causal_attention_helpers,
    causal_attention_numpy,
    causal_attention_par,
    cross_entropy_helpers,
    cross_entropy_numpy,
    cross_entropy_par,
    exact_1nn,
    gbdt_split_comp,
    gbdt_split_loop,
    gbdt_split_numpy,
    gbdt_split_par,
    nearest_comp,
    nearest_loop,
    nearest_numpy,
    nearest_par,
    rbf_regression_comp,
    rbf_regression_helpers,
    rbf_regression_loop,
    rbf_regression_numpy,
    rbf_regression_par,
  )

  impls = {
    "nn": [
      ("parakeet-numpy", nearest_numpy),
      ("parakeet-comp", nearest_comp),
      ("parakeet-par", nearest_par),
      ("parakeet-map", exact_1nn),
    ],
    "rbf": [
      ("parakeet-numpy", rbf_regression_numpy),
      ("parakeet-helpers", rbf_regression_helpers),
      ("parakeet-comp", rbf_regression_comp),
      ("parakeet-par", rbf_regression_par),
    ],
    "causal": [
      ("parakeet-numpy", causal_attention_numpy),
      ("parakeet-helpers", causal_attention_helpers),
      ("parakeet-par", causal_attention_par),
    ],
    "cce": [
      ("parakeet-numpy", pk.jit(cross_entropy_numpy)),
      ("parakeet-helpers", pk.jit(cross_entropy_helpers)),
      ("parakeet-par", cross_entropy_par),
    ],
    "split": [
      ("parakeet-par", gbdt_split_par),
      ("parakeet-comp", gbdt_split_comp),
      ("parakeet-numpy", gbdt_split_numpy),
      ("parakeet-loop", gbdt_split_loop),
    ],
  }[task]
  if include_loops and task == "nn":
    impls = [*impls, ("parakeet-loop", nearest_loop)]
  elif include_loops and task == "rbf":
    impls = [*impls, ("parakeet-loop", rbf_regression_loop)]
  return impls


def _extra_args_for_parakeet(task: str) -> tuple:
  if task == "rbf":
    return (np.float32(-1.0),)
  if task == "split":
    return (256, np.float32(1.0))
  return ()


def cpu_adapters(task: str, args, num_threads: int, *, include_loops: bool = True):
  import parakeet as pk

  x, y, *rest = args
  extra = _extra_args_for_parakeet(task)

  with pk.options(backend="threads", num_threads=num_threads):
    for name, fn in _parakeet_implementations(task, include_loops=include_loops):
      yield name, (lambda f=fn, a=args, ex=extra: f(*a, *ex))

  try:
    nb = _numba_cpu_adapter(task, args, num_threads)
    if isinstance(nb, list):
      yield from nb
    elif nb is not None:
      yield nb
  except ImportError:
    pass

  if task == "nn":
    try:
      import faiss

      faiss.omp_set_num_threads(num_threads)
      flat = faiss.IndexFlatL2(x.shape[1])
      flat.add(y)
      yield "faiss-flat", lambda: flat.search(x, 1)[1].ravel()
    except ImportError:
      pass

    try:
      from scipy.spatial import cKDTree

      tree = cKDTree(y)
      yield "scipy-tree", lambda: tree.query(x, k=1, eps=0, workers=num_threads)[1]
    except ImportError:
      pass

    try:
      from sklearn.neighbors import NearestNeighbors

      brute = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=num_threads).fit(y)
      yield "sklearn-brute", lambda: brute.kneighbors(x, return_distance=False).ravel()
    except ImportError:
      pass

  if task in ("nn", "rbf"):
    try:
      from pykeops.numpy import Genred

      aliases = [f"X=Vi({x.shape[1]})", f"Y=Vj({y.shape[1]})"]
      if task == "nn":
        reduce = Genred("SqDist(X,Y)", aliases, reduction_op="ArgMin", axis=1)
        yield "keops", lambda: reduce(x, y, backend="CPU").ravel()
      else:
        reduce = Genred("-SqDist(X,Y)", aliases + ["V=Vj(4)"], reduction_op="SumSoftMaxWeight", formula2="V", axis=1)
        yield "keops", lambda: reduce(*args, backend="CPU")
    except ImportError:
      pass

  if task == "rbf":
    pair_bytes = x.shape[0] * y.shape[0] * 4
    if pair_bytes <= 4_000_000_000:
      try:
        from scipy.spatial.distance import cdist

        v = rest[0]

        def _scipy_rbf():
          s = -cdist(x, y, metric="sqeuclidean").astype(np.float32)
          w = np.exp(s - s.max(axis=1, keepdims=True))
          return (w @ v) / w.sum(axis=1, keepdims=True)

        yield "scipy-cdist", _scipy_rbf
      except ImportError:
        pass

  try:
    import torch

    torch.set_num_threads(num_threads)
    targs = tuple(torch.from_numpy(a) for a in args)

    def _torch_blocked_row_step(q_blk, y_mat, v_mat=None):
      d = torch.cdist(q_blk, y_mat)
      if v_mat is None:
        return d.argmin(dim=1)
      return torch.softmax(-d.square(), dim=1) @ v_mat

    def _torch_blocked_eval(x_mat, y_mat, v_mat, step_fn, block_rows: int = 256):
      outs = []
      for lo in range(0, x_mat.shape[0], block_rows):
        hi = min(x_mat.shape[0], lo + block_rows)
        outs.append(step_fn(x_mat[lo:hi], y_mat) if v_mat is None else step_fn(x_mat[lo:hi], y_mat, v_mat))
      return torch.cat(outs, dim=0).numpy()

    if task == "nn":
      if x.shape[0] * y.shape[0] * 4 <= 4_000_000_000:
        fn_nn = lambda a, b: torch.cdist(a, b).argmin(dim=1)  # noqa: E731
        yield "torch-cdist", lambda: fn_nn(targs[0], targs[1]).numpy()
        torch.compiler.reset()
        compiled_nn = torch.compile(fn_nn, fullgraph=True)
        yield "torch-compile", lambda: compiled_nn(targs[0], targs[1]).numpy()
      else:
        yield "torch-blocked-gemm", lambda: _torch_blocked_eval(targs[0], targs[1], None, _torch_blocked_row_step)
        torch.compiler.reset()
        compiled_blk = torch.compile(lambda q, y_m: torch.cdist(q, y_m).argmin(dim=1), fullgraph=True)
        yield "torch-compile-blocked", lambda: _torch_blocked_eval(targs[0], targs[1], None, compiled_blk)
    elif task == "rbf":
      if x.shape[0] * y.shape[0] * 4 <= 4_000_000_000:

        def _torch_rbf(a, b, val):
          d2 = torch.cdist(a, b).square()
          return torch.softmax(-d2, dim=1) @ val

        yield "torch-cdist", lambda: _torch_rbf(*targs).numpy()
        torch.compiler.reset()
        compiled_rbf = torch.compile(_torch_rbf, fullgraph=True)
        yield "torch-compile", lambda: compiled_rbf(*targs).numpy()
      else:
        yield "torch-blocked-gemm", lambda: _torch_blocked_eval(targs[0], targs[1], targs[2], _torch_blocked_row_step)
        torch.compiler.reset()
        compiled_blk = torch.compile(
          lambda q, y_m, v_m: torch.softmax(-torch.cdist(q, y_m).square(), dim=1) @ v_m,
          fullgraph=True,
        )
        yield "torch-compile-blocked", lambda: _torch_blocked_eval(targs[0], targs[1], targs[2], compiled_blk)
    elif task == "split":

      def _torch_split_fn(ids_t, g_t, h_t):
        gh = torch.zeros(256, dtype=torch.float32).scatter_add_(0, ids_t, g_t)
        hh = torch.zeros(256, dtype=torch.float32).scatter_add_(0, ids_t, h_t)
        gl = gh.cumsum(0)
        hl = hh.cumsum(0)
        gt, ht = gl[-1], hl[-1]
        gr, hr = gt - gl, ht - hl
        gain = (gl * gl) / (hl + 1.0) + (gr * gr) / (hr + 1.0)
        idx = gain.argmax()
        return torch.stack((idx.to(torch.float32), gain.gather(0, idx.reshape(1))[0]))

      yield "torch-scatter", lambda: _torch_split_fn(*targs).numpy()
      torch.compiler.reset()
      compiled_sp = torch.compile(_torch_split_fn, fullgraph=True)
      yield "torch-compile", lambda: compiled_sp(*targs).numpy()
    elif task == "causal":

      def _torch_sdpa_fn(q_t, k_t, v_t):
        return torch.nn.functional.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)

      yield "torch-sdpa", lambda: _torch_sdpa_fn(*targs).numpy()
      torch.compiler.reset()
      compiled_sdpa = torch.compile(_torch_sdpa_fn, fullgraph=True)
      yield "torch-compile", lambda: compiled_sdpa(*targs).numpy()
    elif task == "cce":

      def _torch_cce_fn(h_t, w_t, tgt_t):
        return torch.nn.functional.cross_entropy(h_t @ w_t, tgt_t)

      yield "torch-cross-entropy", lambda: _torch_cce_fn(*targs).numpy()
      torch.compiler.reset()
      compiled_cce = torch.compile(_torch_cce_fn, fullgraph=True)
      yield "torch-compile", lambda: compiled_cce(*targs).numpy()
  except ImportError:
    pass

  # Estimate materialized NumPy broadcast intermediate size to prevent Linux OOM-kill on suite scale
  est_bytes = 0
  if task in ("nn", "rbf"):
    est_bytes = x.shape[0] * y.shape[0] * x.shape[1] * 4
  elif task == "causal":
    est_bytes = x.shape[0] * x.shape[1] * x.shape[2] * x.shape[2] * 4
  elif task == "cce":
    est_bytes = x.shape[0] * y.shape[1] * 4
  if est_bytes <= 4_000_000_000:
    yield "numpy", lambda: broadcast(np, task, args)
  else:

    def _oom_numpy(gb=est_bytes / 1e9):
      raise MemoryError(f"NumPy broadcast would allocate {gb:.1f} GB")

    yield "numpy", _oom_numpy


def _noop_sync(_out):
  return None


def _torch_sync(_out):
  import torch

  torch.cuda.synchronize()


def _torch_to_cpu(out):
  return out.detach().cpu().numpy()


def _jax_comparisons(task, host, device, tensor_cores):
  import jax
  import jax.numpy as jnp
  from jax import lax

  target = jax.devices(device)[0]
  args = jax.device_put(host, target)
  jax.block_until_ready(args)
  with jax.default_matmul_precision("tensorfloat32" if tensor_cores else "highest"):
    if device == "gpu":
      baseline = jax.jit(lambda *a: broadcast(jnp, task, a))
      yield "jax-jit", lambda: baseline(*args), jax.block_until_ready, np.asarray

    if task in ("nn", "rbf"):

      def blocked(x, y, *values):
        # The query norm cancels in both argmin and row softmax. Batch query rows
        # to bound the score matrix, keeping the shared reference matrix resident.
        y_norm = jnp.sum(y * y, axis=1)

        def query_block(q):
          scores = 2 * jnp.matmul(q, y.T, precision=lax.Precision.HIGHEST) - y_norm
          if task == "nn":
            return jnp.argmax(scores, axis=1)
          return jax.nn.softmax(scores, axis=1) @ values[0]

        return _jax_row_blocks(x, query_block)

      fn = blocked
      name = "jax-blocked-gemm"
    elif task == "causal":

      def attention(q, k, v):
        # JAX SDPA uses (batch, sequence, head, depth).
        q, k, v = (a.swapaxes(1, 2) for a in (q, k, v))
        return jax.nn.dot_product_attention(q, k, v, is_causal=True).swapaxes(1, 2)

      fn = attention
      name = "jax-sdpa"
    elif task == "cce":

      def loss(x, w, targets):
        def log_partition(block):
          return jax.nn.logsumexp(block @ w, axis=1)

        log_z = _jax_row_blocks(x, log_partition)
        target_scores = jnp.sum(x * w.T[targets], axis=1)
        return jnp.mean(log_z - target_scores)

      fn = loss
      name = "jax-blocked-logsumexp"
    else:

      def histogram(ids, grad, hess):
        totals = jax.ops.segment_sum(jnp.stack((grad, hess), axis=1), ids, num_segments=256)
        gl, hl = totals.cumsum(axis=0).T
        gain = gl**2 / (hl + 1) + (gl[-1] - gl) ** 2 / (hl[-1] - hl + 1)
        idx = gain.argmax()
        return jnp.stack((idx, gain[idx]))

      fn = histogram
      name = "jax-segment-sum"
    tuned = jax.jit(fn)
    yield name, lambda: tuned(*args), jax.block_until_ready, np.asarray


def _jax_row_blocks(x, fn):
  import jax
  import jax.numpy as jnp

  n, d = x.shape
  rows = min(128, max(1, n))
  padded = jnp.pad(x, ((0, -n % rows), (0, 0)))
  result = jax.lax.map(fn, padded.reshape(-1, rows, d))
  return result.reshape((padded.shape[0], *result.shape[2:]))[:n]


def adapters(
  provider: str,
  task: str,
  host,
  *,
  tensor_cores: bool = False,
  num_threads: int = 4,
  cuda_compiler: str = "nvrtc",
  include_loops: bool = True,
):
  if provider == "cpu":
    for name, fn in cpu_adapters(task, host, num_threads, include_loops=include_loops):
      yield name, fn, _noop_sync, np.asarray
    try:
      import jax  # noqa: F401
    except ImportError:
      return
    yield from _jax_comparisons(task, host, "cpu", False)
    return

  if provider == "array":
    import cupy as cp

    import parakeet as pk

    def sync(_out):
      cp.cuda.runtime.deviceSynchronize()

    extra = _extra_args_for_parakeet(task)
    with pk.options(
      backend="cuda",
      blas=False,
      device_fallback="error",
      device_threshold=1,
      tensor_cores=tensor_cores,
      cuda_compiler=cuda_compiler,
    ):
      dargs = pk.to_device(host, backend="cuda")
      for name, fn in _parakeet_implementations(task, include_loops=False):
        yield name, (lambda f=fn, a=dargs, ex=extra: f(*a, *ex)), sync, pk.to_host

    cp_args = tuple(cp.asarray(a) for a in host)
    yield "cupy", lambda: broadcast(cp, task, cp_args), sync, cp.asnumpy
    return

  if provider == "jax":
    yield from _jax_comparisons(task, host, "gpu", tensor_cores)
    return

  import torch

  torch.set_float32_matmul_precision("high" if tensor_cores else "highest")
  torch.backends.cuda.matmul.allow_tf32 = bool(tensor_cores)
  targs = tuple(torch.from_numpy(a).cuda() for a in host)
  x, y, *_rest = targs

  if provider == "faiss" and task == "nn":
    import faiss
    import faiss.contrib.torch_utils  # noqa: F401 - registers PyTorch GPU tensor interop

    assert faiss.get_num_gpus() > 0
    resources = faiss.StandardGpuResources()
    resources.setDefaultNullStreamAllDevices()
    index = faiss.GpuIndexFlatL2(resources, x.shape[1])
    index.add(y)
    yield "faiss-flat", lambda: index.search(x, 1)[1].ravel(), _torch_sync, _torch_to_cpu
    return

  if provider == "keops" and task in ("nn", "rbf"):
    from pykeops.torch import Genred

    variables = [f"X=Vi({x.shape[1]})", f"Y=Vj({y.shape[1]})"]
    if task == "nn":
      nn = Genred("SqDist(X,Y)", variables, reduction_op="ArgMin", axis=1)
      yield "keops", lambda: nn(x, y, backend="GPU").ravel(), _torch_sync, _torch_to_cpu
    else:
      rbf = Genred("-SqDist(X,Y)", variables + ["V=Vj(4)"], reduction_op="SumSoftMaxWeight", formula2="V", axis=1)
      yield "keops", lambda: rbf(*targs, backend="GPU"), _torch_sync, _torch_to_cpu
    return

  if provider == "torch":
    if task == "cce":

      def fn(a, b, tgt):
        return torch.nn.functional.cross_entropy(a @ b, tgt)

      eager_name = "torch-cross-entropy"
    elif task == "split":

      def fn(ids, grads, hess):
        gl = torch.zeros(256, device=ids.device).scatter_add_(0, ids, grads).cumsum(0)
        hl = torch.zeros_like(gl).scatter_add_(0, ids, hess).cumsum(0)
        gain = gl.square() / (hl + 1) + (gl[-1] - gl).square() / (hl[-1] - hl + 1)
        idx = gain.argmax()
        return torch.stack((idx, gain.gather(0, idx.reshape(1))[0]))

      eager_name = "torch-scatter"
    elif task == "causal":

      def fn(q, k, val):
        return torch.nn.functional.scaled_dot_product_attention(q, k, val, is_causal=True)

      eager_name = "torch-sdpa"
    elif task == "nn":

      def fn(a, b):
        return torch.cdist(a, b).argmin(1)

      eager_name = "torch-cdist"
    else:

      def fn(a, b, val):
        return torch.softmax(-torch.cdist(a, b).square(), -1) @ val

      eager_name = "torch-cdist"

    yield eager_name, lambda: fn(*targs), _torch_sync, _torch_to_cpu
    compiled = torch.compile(fn, fullgraph=True)
    yield "torch-compile", lambda: compiled(*targs), _torch_sync, _torch_to_cpu

    if task in ("nn", "rbf"):

      def _blocked_gpu(a, b, *val):
        block_rows = 512
        outs = []
        for lo in range(0, a.shape[0], block_rows):
          hi = min(a.shape[0], lo + block_rows)
          d = torch.cdist(a[lo:hi], b)
          outs.append(d.argmin(dim=1) if task == "nn" else torch.softmax(-d.square(), dim=-1) @ val[0])
        return torch.cat(outs, dim=0)

      yield "torch-blocked-gemm", lambda: _blocked_gpu(*targs), _torch_sync, _torch_to_cpu

      def formula(a, b, *val):
        d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
        return d.argmin(1) if task == "nn" else torch.softmax(-d, -1) @ val[0]

      direct = torch.compile(formula, fullgraph=True)
      yield "torch-compile-broadcast", lambda: direct(*targs), _torch_sync, _torch_to_cpu


def _installed_packages() -> dict[str, str]:
  packages = {}
  for pkg in (
    "numpy",
    "numba",
    "cupy-cuda12x",
    "torch",
    "faiss-gpu-cu12",
    "pykeops",
    "jax",
    "jaxlib",
    "faiss-cpu",
    "scipy",
    "scikit-learn",
  ):
    try:
      packages[pkg] = importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
      pass
  return packages


def _cpu_model_name() -> str:
  try:
    with open("/proc/cpuinfo", encoding="utf-8") as fh:
      for line in fh:
        if line.startswith("model name"):
          return line.split(":", 1)[1].strip()
  except OSError:
    pass
  return platform.processor() or platform.machine()


def run(
  provider: str,
  *,
  scale: str = "release",
  tensor_cores: bool = False,
  num_threads: int | None = None,
  cpu_all_tasks: bool = False,
  cuda_compiler: str = "nvrtc",
  repeats: int | None = None,
  only_tasks: set[str] | None = None,
) -> dict:
  threads = num_threads or (os.cpu_count() or 1)
  unsupported: tuple[type[BaseException], ...] = ()
  if provider == "array":
    from parakeet.errors import BackendUnavailable

    unsupported = (BackendUnavailable,)

  result: dict = {
    "packages": _installed_packages(),
    "scale": scale,
    "tensor_cores": tensor_cores,
    "cuda_compiler": cuda_compiler,
    "rows": [],
  }
  if provider == "cpu":
    result["cpu"] = _cpu_model_name()
    result["threads"] = threads
  else:
    result["gpu"] = subprocess.check_output(
      ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True
    ).strip()

  atol, rtol = (3e-3, 5e-3) if tensor_cores else (3e-5, 5e-4)
  for task, host, ref in cases(scale=scale):
    if only_tasks and task not in only_tasks:
      continue
    if provider == "faiss" and task != "nn":
      continue
    if provider == "keops" and task not in ("nn", "rbf"):
      continue
    if provider == "cpu" and not cpu_all_tasks and task not in ("nn", "rbf"):
      continue

    row = {"task": task, "shapes": [list(a.shape) for a in host], "provider": provider}
    try:
      for name, call, sync, to_host in adapters(
        provider,
        task,
        host,
        tensor_cores=tensor_cores,
        num_threads=threads,
        cuda_compiler=cuda_compiler,
        include_loops=(scale != "suite"),
      ):
        item = dict(row, method=name)
        try:
          if provider != "jax":
            sync(None)
          if name.startswith("parakeet-"):
            from benchmarks.harness import time_first_call

            out, item["first_call_s"], item["first_call_compilation"] = time_first_call(call, sync)
          else:
            start = time.perf_counter()
            out = call()
            sync(out)
            item["first_call_s"] = time.perf_counter() - start
          actual = np.asarray(to_host(out))
          if isinstance(ref, tuple):
            sample_idx, ref_vals = ref
            actual_cmp = actual[0, 0, sample_idx] if task == "causal" else actual[sample_idx]
          else:
            actual_cmp, ref_vals = actual, ref

          if task == "split":
            np.testing.assert_equal(actual_cmp[0], ref_vals[0])
          if task == "nn":
            np.testing.assert_array_equal(actual_cmp, ref_vals)
          else:
            np.testing.assert_allclose(actual_cmp, ref_vals, atol=atol, rtol=rtol)
          item["max_abs_error"] = float(np.abs(actual_cmp - ref_vals).max())

          is_slow_cpu = provider == "cpu" and item["first_call_s"] > 10.0
          n_warm = 0 if is_slow_cpu else (1 if (provider == "cpu" and scale in ("large", "suite")) else 3)
          for _ in range(n_warm):
            sync(call())

          device = None
          counters = (0, 0, 0)
          if provider == "array" and name.startswith(("parakeet-", "pk-")):
            from parakeet.backends.cuda import CudaDevice

            device = CudaDevice.get()
            counters = (device.launches, device.uploads, device.downloads)

          n_samples = (
            repeats
            if repeats is not None
            else (5 if (provider == "cpu" and scale in ("large", "suite")) else (11 if provider == "cpu" else 21))
          )
          if is_slow_cpu:
            n_samples = min(n_samples, 3)
          samples = []
          for _ in range(n_samples):
            t0 = time.perf_counter_ns()
            sync(call())
            samples.append((time.perf_counter_ns() - t0) / 1e6)

          if device is not None:
            after = (device.launches, device.uploads, device.downloads)
            for key, old, new in zip(("launches", "uploads", "downloads"), counters, after):
              item[f"{key}_per_call"] = (new - old) / len(samples)
            if not item["launches_per_call"]:
              raise AssertionError("no CUDA kernel launched")

          item.update(median_ms=statistics.median(samples), samples_ms=samples)
        except unsupported as exc:
          if (
            name in ("parakeet-map", "parakeet-dsl", "pk-map", "pk-dsl")
            and task == "nn"
            and "temporary arrays inside the loop" in str(exc)
          ):
            item["unsupported"] = str(exc)
          else:
            item["error"] = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
          item["error"] = f"{type(exc).__name__}: {exc}"[:1600]

        print(task, name, item.get("median_ms", item.get("unsupported", item.get("error"))), flush=True)
        result["rows"].append(item)
    except Exception as exc:
      result["rows"].append(dict(row, error=f"{type(exc).__name__}: {exc}"[:1600]))
  return result


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("provider", choices=("cpu", "array", "faiss", "keops", "torch", "jax"))
  parser.add_argument("output", type=Path)
  parser.add_argument("--scale", choices=("release", "large", "suite"), default="release")
  parser.add_argument("--tensor-cores", action="store_true")
  parser.add_argument("--threads", type=int, default=None, help="CPU thread count (default: all cores)")
  parser.add_argument("--all-tasks", action="store_true", help="Include causal, cce, and split on CPU")
  parser.add_argument("--cuda-compiler", choices=("nvrtc", "ptx", "nvcc"), default="nvrtc")
  parser.add_argument("--repeats", type=int, default=None, help="Override timed sample count")
  parser.add_argument("--tasks", nargs="+", default=None, help="Optional task subset (nn rbf causal cce split)")
  cli = parser.parse_args(argv)
  cli.output.parent.mkdir(parents=True, exist_ok=True)
  cli.output.write_text(
    json.dumps(
      run(
        cli.provider,
        scale=cli.scale,
        tensor_cores=cli.tensor_cores,
        num_threads=cli.threads,
        cpu_all_tasks=cli.all_tasks,
        cuda_compiler=cli.cuda_compiler,
        repeats=cli.repeats,
        only_tasks=set(cli.tasks) if cli.tasks else None,
      ),
      indent=2,
    )
    + "\n"
  )


if __name__ == "__main__":
  main()
