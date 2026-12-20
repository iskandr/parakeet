"""Head-to-head benchmarks for 7 diverse scientific, graph, vision, ML, and sequence algorithms.

Inspired by classic examples from Numba, scikit-learn, SciPy, scikit-image,
PyTorch, and JAX documentation. Every workload compares idiomatic Parakeet code
against both dedicated domain libraries (SciPy sparse, scikit-image,
scikit-learn, SciPy special/spatial) and ML/JIT frameworks (Numba, PyTorch,
JAX, NumPy).

Usage
-----
  python benchmarks/diverse_suite.py --repeats 7 --json /tmp/diverse_cpu.json
  python benchmarks/diverse_suite.py --gpu --repeats 7 --json /tmp/diverse_gpu.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import parakeet as par
from benchmarks.harness import time_first_call
from examples.diverse_algorithms import (
  bilateral_filter_comp,
  bilateral_filter_par,
  dtw_batch_loop,
  dtw_batch_par,
  logreg_train_fused_par,
  logreg_train_grad,
  logreg_train_manual,
  lorenz_rk4_numpy,
  lorenz_rk4_par,
  make_pagerank_graph,
  pagerank_csr_comp,
  pagerank_csr_loop,
  pagerank_csr_par,
  sinkhorn_online_par,
  sinkhorn_precomp_numpy,
  viterbi_batch_par,
)

# Shared registry of Parakeet implementations for every cross-tier (CPU + GPU)
# workload so CPU and GPU always benchmark the exact same variant set and names.
PARAKEET_VARIANTS: dict[str, tuple[tuple[str, object], ...]] = {
  "bilateral": (
    ("Parakeet (par.parfor)", bilateral_filter_par),
    ("Parakeet (2D comprehension)", bilateral_filter_comp),
  ),
  "sinkhorn": (
    ("Parakeet (NumPy precomputed C)", sinkhorn_precomp_numpy),
    ("Parakeet (online parfor, O(N) mem)", sinkhorn_online_par),
  ),
  "lorenz": (
    ("Parakeet (par.parfor)", lorenz_rk4_par),
    ("Parakeet (NumPy vectorized)", lorenz_rk4_numpy),
  ),
  "logreg": (
    ("Parakeet (fused 1-pass parfor)", logreg_train_fused_par),
    ("Parakeet (par.value_and_grad)", logreg_train_grad),
    ("Parakeet (closed-form grad)", logreg_train_manual),
  ),
}


def _time_fn(fn, repeats: int, sync=None) -> dict:
  """Measure first-call (compile + run) time, then warmed median/IQR."""
  out, first_s, compilation = time_first_call(fn, (lambda _: sync()) if sync is not None else None)
  # Extra warmup (skip if a single slow CPU baseline already exceeded 25s)
  if first_s <= 25.0:
    fn()
    if sync is not None:
      sync()
  eff_repeats = min(repeats, 3) if first_s > 12.0 else repeats
  samples_ms: list[float] = []
  for _ in range(eff_repeats):
    t1 = time.perf_counter()
    fn()
    if sync is not None:
      sync()
    samples_ms.append((time.perf_counter() - t1) * 1e3)
  samples_ms.sort()
  med = statistics.median(samples_ms)
  q1 = samples_ms[len(samples_ms) // 4]
  q3 = samples_ms[(3 * len(samples_ms)) // 4]
  return {
    "first_call_compilation": compilation,
    "first_call_s": round(first_s, 4),
    "median_ms": round(med, 4),
    "iqr_ms": round(q3 - q1, 4),
    "samples_ms": [round(x, 4) for x in samples_ms],
    "_out": out,
  }


def _strip_out(arm: dict) -> dict:
  return {k: v for k, v in arm.items() if k != "_out"}


def _record(arms: dict, name: str, fn, repeats: int, verify=None, sync=None):
  try:
    res = _time_fn(fn, repeats, sync=sync)
    if verify is not None:
      verify(res["_out"])
    arms[name] = _strip_out(res)
    print(f"    {name:42s}  {res['median_ms']:9.3f} ms  (cold {res['first_call_s']:.2f} s)")
    return res["_out"]
  except Exception as exc:  # noqa: BLE001
    arms[name] = {"error": f"{type(exc).__name__}: {exc}"}
    print(f"    {name:42s}  FAILED ({exc})")
    return None


def _try_import(mod: str):
  try:
    return __import__(mod)
  except Exception:  # noqa: BLE001
    return None


# ---------------------------------------------------------------------------
# CPU Benchmarks
# ---------------------------------------------------------------------------


def dtw_inputs():
  rng = np.random.default_rng(4)
  b_size, t_len = 1000, 128
  xs = np.cumsum(rng.standard_normal((b_size, t_len)) * 0.1, axis=1)
  ys = np.cumsum(rng.standard_normal((b_size, t_len)) * 0.1, axis=1)
  return xs, ys


def viterbi_inputs():
  rng = np.random.default_rng(5)
  b_size, t_len, k = 2000, 128, 16
  init = rng.uniform(0.1, 1.0, size=k)
  log_init = np.log(init / init.sum())
  tr = rng.uniform(0.1, 1.0, size=(k, k))
  log_trans = np.log(tr / tr.sum(axis=1, keepdims=True))
  log_emit = rng.standard_normal((b_size, t_len, k))
  return log_init, log_trans, log_emit


def numpy_viterbi(log_init, log_trans, log_emit):
  b_size, t_len, k = log_emit.shape
  dp = log_init[None, :] + log_emit[:, 0, :]
  bp = np.empty((b_size, t_len, k), dtype=np.int64)
  bp[:, 0, :] = 0
  for t in range(1, t_len):
    sc = dp[:, :, None] + log_trans[None, :, :]
    bp[:, t, :] = np.argmax(sc, axis=1)
    dp = np.max(sc, axis=1) + log_emit[:, t, :]
  scores = np.max(dp, axis=1)
  paths = np.empty((b_size, t_len), dtype=np.int64)
  paths[:, -1] = np.argmax(dp, axis=1)
  ar = np.arange(b_size)
  for t in range(t_len - 1, 0, -1):
    paths[:, t - 1] = bp[ar, t, paths[:, t]]
  return paths, scores


def jax_viterbi(li, lt, le):
  import jax
  import jax.numpy as jnp

  b_size = le.shape[0]

  def _fwd(dp_prev, emit_t):
    sc = dp_prev[:, :, None] + lt[None, :, :]
    bp_t = jnp.argmax(sc, axis=1)
    dp_next = jnp.max(sc, axis=1) + emit_t
    return dp_next, bp_t

  dp0 = li[None, :] + le[:, 0, :]
  # Scan over time dimension (transpose le[:, 1:] to (T-1, B, K))
  dp_final, bps = jax.lax.scan(_fwd, dp0, jnp.swapaxes(le[:, 1:, :], 0, 1))
  scores = jnp.max(dp_final, axis=1)
  last = jnp.argmax(dp_final, axis=1)

  def _bwd(cur, bp_t):
    nxt = bp_t[jnp.arange(b_size), cur]
    return nxt, nxt

  _, rev_prev = jax.lax.scan(_bwd, last, bps, reverse=True)
  paths = jnp.concatenate([rev_prev.T, last[:, None]], axis=1)
  return paths, scores


def bench_pagerank(repeats: int) -> dict:
  print("\n[1/7] Sparse Graph PageRank (100,000 nodes, 2,000,000 edges, 25 iters)")
  n_nodes, avg_deg, n_iters, damping = 100_000, 20, 25, 0.85
  in_offs, in_src, in_w, dang = make_pagerank_graph(n_nodes=n_nodes, avg_deg=avg_deg, seed=0)

  arms: dict = {}
  ref = _record(
    arms,
    "Parakeet (par.parfor)",
    lambda: pagerank_csr_par(in_offs, in_src, in_w, dang, n_iters=n_iters, damping=damping),
    repeats,
  )

  def _verify(out):
    arr = np.asarray(out, dtype=np.float64)
    err = float(np.max(np.abs(arr - ref)))
    assert err < 1e-6, f"PageRank max_abs err={err:.3e}"

  _record(
    arms,
    "Parakeet (comprehension)",
    lambda: pagerank_csr_comp(in_offs, in_src, in_w, dang, n_iters=n_iters, damping=damping),
    repeats,
    _verify,
  )
  _record(
    arms,
    "Parakeet (loop, 1T)",
    lambda: pagerank_csr_loop(in_offs, in_src, in_w, dang, n_iters=n_iters, damping=damping),
    repeats,
    _verify,
  )

  scipy_sparse = _try_import("scipy.sparse")
  if scipy_sparse is not None:
    import scipy.sparse as sp

    mat = sp.csr_matrix((in_w, in_src, in_offs), shape=(n_nodes, n_nodes))
    inv_n = 1.0 / float(n_nodes)
    base = (1.0 - damping) * inv_n

    def _scipy_pr():
      r = np.full(n_nodes, inv_n, dtype=np.float64)
      for _ in range(n_iters):
        d_sum = float(np.sum(r[dang]))
        r = base + damping * (d_sum * inv_n + mat.dot(r))
      return r

    _record(arms, "SciPy (scipy.sparse CSR)", _scipy_pr, repeats, _verify)

  numba = _try_import("numba")
  if numba is not None:

    @numba.njit(parallel=True)
    def _nb_pr(offs, cols, wts, dang_idx, iters, damp):
      n = len(offs) - 1
      nd = len(dang_idx)
      inv_n = 1.0 / float(n)
      base_v = (1.0 - damp) * inv_n
      r = np.full(n, inv_n, dtype=np.float64)
      r_next = np.empty(n, dtype=np.float64)
      for _ in range(iters):
        ds = 0.0
        for k in range(nd):
          ds += r[dang_idx[k]]
        dc = damp * ds * inv_n + base_v
        for i in numba.prange(n):
          lo = offs[i]
          hi = offs[i + 1]
          acc = 0.0
          for e in range(lo, hi):
            acc += wts[e] * r[cols[e]]
          r_next[i] = dc + damp * acc
        r, r_next = r_next, r
      return r

    _record(arms, "Numba (parallel)", lambda: _nb_pr(in_offs, in_src, in_w, dang, n_iters, damping), repeats, _verify)

  torch = _try_import("torch")
  if torch is not None:
    t_crow = torch.from_numpy(in_offs)
    t_col = torch.from_numpy(in_src)
    t_val = torch.from_numpy(in_w)
    t_mat = torch.sparse_csr_tensor(t_crow, t_col, t_val, size=(n_nodes, n_nodes))
    t_dang = torch.from_numpy(dang)
    inv_n = 1.0 / float(n_nodes)
    base = (1.0 - damping) * inv_n

    def _torch_pr():
      r = torch.full((n_nodes, 1), inv_n, dtype=torch.float64)
      for _ in range(n_iters):
        d_sum = r[t_dang].sum()
        r = base + damping * (d_sum * inv_n + torch.sparse.mm(t_mat, r))
      return r.squeeze(1).numpy()

    _record(arms, "PyTorch (sparse CSR mm)", _torch_pr, repeats, _verify)

  jax = _try_import("jax")
  if jax is not None:
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    row_counts = np.diff(in_offs)
    dst_j = jnp.asarray(np.repeat(np.arange(n_nodes, dtype=np.int32), row_counts))
    src_j = jnp.asarray(in_src.astype(np.int32))
    w_j = jnp.asarray(in_w)
    dang_j = jnp.asarray(dang)

    @jax.jit
    def _jax_pr(dst_i, src_i, wts, d_idx):
      inv_n = 1.0 / float(n_nodes)
      base_v = (1.0 - damping) * inv_n
      r = jnp.full(n_nodes, inv_n, dtype=jnp.float64)

      def _step(_, cur):
        ds = jnp.sum(cur[d_idx])
        acc = jax.ops.segment_sum(wts * cur[src_i], dst_i, num_segments=n_nodes, indices_are_sorted=True)
        return base_v + damping * (ds * inv_n + acc)

      return jax.lax.fori_loop(0, n_iters, _step, r)

    _record(
      arms,
      "JAX (jit segment_sum)",
      lambda: np.asarray(_jax_pr(dst_j, src_j, w_j, dang_j).block_until_ready()),
      repeats,
      _verify,
    )

  return {"label": "Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)", "arms": arms}


def bench_bilateral(repeats: int, *, scale: str = "default") -> dict:
  if scale == "suite":
    size, radius = 6144, 6
  else:
    size, radius = 512, 3
  win = 2 * radius + 1
  print(f"\n[2/7] 2D Bilateral Edge-Preserving Image Filter ({size:,} x {size:,}, {win}x{win} window)")
  rng = np.random.default_rng(1)
  img = rng.random((size, size), dtype=np.float32)
  # Add sharp edges so range weighting is realistic
  q0, q1 = size // 4, (3 * size) // 4
  img[q0:q1, q0:q1] += np.float32(0.5)
  img = np.clip(img, 0.0, 1.0)
  sigma_s, sigma_r = 2.0, 0.1

  arms: dict = {}
  ref = None
  for idx, (label, fn) in enumerate(PARAKEET_VARIANTS["bilateral"]):
    if idx == 0:
      ref = _record(
        arms,
        label,
        lambda f=fn: f(img, radius=radius, sigma_spatial=sigma_s, sigma_range=sigma_r),
        repeats,
      )
    else:

      def _verify(out):
        arr = np.asarray(out, dtype=np.float32)
        err = float(np.max(np.abs(arr - ref)))
        assert err < 2e-3, f"Bilateral max_abs err={err:.3e}"

      _record(
        arms,
        label,
        lambda f=fn: f(img, radius=radius, sigma_spatial=sigma_s, sigma_range=sigma_r),
        repeats,
        _verify,
      )

  def _verify(out):
    arr = np.asarray(out, dtype=np.float32)
    err = float(np.max(np.abs(arr - ref)))
    assert err < 2e-3, f"Bilateral max_abs err={err:.3e}"

  skimage_rest = _try_import("skimage.restoration")
  if skimage_rest is not None and scale != "suite":
    from skimage.restoration import denoise_bilateral

    _record(
      arms,
      "scikit-image (denoise_bilateral)",
      lambda: denoise_bilateral(
        img, win_size=2 * radius + 1, sigma_color=sigma_r, sigma_spatial=sigma_s, mode="edge", bins=10000
      ),
      repeats,
      verify=lambda out: np.testing.assert_allclose(np.asarray(out, dtype=np.float32), ref, atol=5e-2, rtol=5e-2),
    )

  cv2 = _try_import("cv2")
  if cv2 is not None:
    _record(
      arms,
      "OpenCV (cv2.bilateralFilter)",
      lambda: cv2.bilateralFilter(
        img, d=2 * radius + 1, sigmaColor=sigma_r, sigmaSpace=sigma_s, borderType=cv2.BORDER_REPLICATE
      ),
      repeats,
      verify=lambda out: np.testing.assert_allclose(np.asarray(out, dtype=np.float32), ref, atol=5e-2, rtol=5e-2),
    )

  numba = _try_import("numba")
  if numba is not None:

    @numba.njit(parallel=True)
    def _nb_bilateral(im, r, ss, sr):
      h, w = im.shape
      out = np.empty((h, w), dtype=np.float32)
      inv_2sr2 = np.float32(-0.5 / (sr * sr))
      inv_2ss2 = np.float32(-0.5 / (ss * ss))
      ksize = 2 * r + 1
      sp_w = np.empty((ksize, ksize), dtype=np.float32)
      for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
          sp_w[dy + r, dx + r] = np.exp(np.float32(dy * dy + dx * dx) * inv_2ss2)
      for y in numba.prange(h):
        for x in range(w):
          c = im[y, x]
          ws = np.float32(0.0)
          vs = np.float32(0.0)
          for dy in range(-r, r + 1):
            yy = y + dy
            if yy < 0:
              yy = 0
            elif yy >= h:
              yy = h - 1
            for dx in range(-r, r + 1):
              xx = x + dx
              if xx < 0:
                xx = 0
              elif xx >= w:
                xx = w - 1
              v = im[yy, xx]
              df = v - c
              wt = sp_w[dy + r, dx + r] * np.exp(df * df * inv_2sr2)
              ws += wt
              vs += wt * v
          out[y, x] = vs / ws
      return out

    _record(arms, "Numba (parallel)", lambda: _nb_bilateral(img, radius, sigma_s, sigma_r), repeats, _verify)

  torch = _try_import("torch")
  if torch is not None:
    import torch.nn.functional as F

    t_img = torch.from_numpy(img)
    inv_2sr2 = -0.5 / (sigma_r * sigma_r)
    inv_2ss2 = -0.5 / (sigma_s * sigma_s)

    def _torch_bf_accum(wsum, vsum, nb, im, sp: float):
      df = nb - im
      wt = sp * torch.exp(df * df * inv_2sr2)
      return wsum + wt, vsum + wt * nb

    def _torch_bf(accum_fn):
      h, w = t_img.shape
      pad = F.pad(t_img.unsqueeze(0).unsqueeze(0), (radius, radius, radius, radius), mode="replicate")[0, 0]
      wsum = torch.zeros_like(t_img)
      vsum = torch.zeros_like(t_img)
      for d_y in range(-radius, radius + 1):
        for d_x in range(-radius, radius + 1):
          sp = float(np.exp((d_y * d_y + d_x * d_x) * inv_2ss2))
          nb = pad[radius + d_y : radius + d_y + h, radius + d_x : radius + d_x + w]
          wsum, vsum = accum_fn(wsum, vsum, nb, t_img, sp)
      return (vsum / wsum).numpy()

    _record(arms, "PyTorch (shifted stencil)", lambda: _torch_bf(_torch_bf_accum), repeats, _verify)
    torch.compiler.reset()
    _tc_bf_accum = torch.compile(_torch_bf_accum)
    _record(arms, "PyTorch (torch.compile)", lambda: _torch_bf(_tc_bf_accum), repeats, _verify)

  jax = _try_import("jax")
  if jax is not None:
    import jax.numpy as jnp

    j_img = jnp.asarray(img)
    inv_2sr2 = jnp.float32(-0.5 / (sigma_r * sigma_r))
    inv_2ss2 = jnp.float32(-0.5 / (sigma_s * sigma_s))

    @jax.jit
    def _jax_bf(im):
      h, w = im.shape
      pad = jnp.pad(im, radius, mode="edge")
      wsum = jnp.zeros_like(im)
      vsum = jnp.zeros_like(im)
      for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
          sp = jnp.exp(jnp.float32(dy * dy + dx * dx) * inv_2ss2)
          nb = pad[radius + dy : radius + dy + h, radius + dx : radius + dx + w]
          df = nb - im
          wt = sp * jnp.exp(df * df * inv_2sr2)
          wsum = wsum + wt
          vsum = vsum + wt * nb
      return vsum / wsum

    _record(arms, "JAX (jit shifted stencil)", lambda: np.asarray(_jax_bf(j_img).block_until_ready()), repeats, _verify)

  return {"label": f"2D Bilateral Image Filter ({size:,} × {size:,}, {win}×{win})", "arms": arms}


def bench_sinkhorn(repeats: int, *, scale: str = "default") -> dict:
  if scale == "suite":
    n, m, d, eps, n_iters = 4096, 4096, 16, 0.5, 60
  else:
    n, m, d, eps, n_iters = 2048, 2048, 16, 0.5, 20
  print(f"\n[3/7] Log-Stabilized Sinkhorn Optimal Transport ({n:,} x {m:,}, D={d}, {n_iters} iters)")
  rng = np.random.default_rng(2)
  x = rng.standard_normal((n, d)).astype(np.float32)
  y = rng.standard_normal((m, d)).astype(np.float32)

  arms: dict = {}
  ref_f = ref_g = None

  def _verify(out):
    f, g = out
    ef = float(np.max(np.abs(np.asarray(f) - ref_f)))
    eg = float(np.max(np.abs(np.asarray(g) - ref_g)))
    assert max(ef, eg) < 2e-3, f"Sinkhorn max_abs err={max(ef, eg):.3e}"

  for idx, (label, fn) in enumerate(PARAKEET_VARIANTS["sinkhorn"]):
    out = _record(
      arms,
      label,
      lambda f=fn: f(x, y, eps=eps, n_iters=n_iters),
      repeats,
      None if idx == 0 else _verify,
    )
    if idx == 0:
      ref_f, ref_g = out

  scipy_sp = _try_import("scipy.special")
  if scipy_sp is not None:
    from scipy.spatial.distance import cdist
    from scipy.special import logsumexp

    def _scipy_sinkhorn():
      inv_e = np.float32(-1.0 / eps)
      c_mat = cdist(x, y, metric="sqeuclidean").astype(np.float32) * inv_e
      c_t = np.ascontiguousarray(c_mat.T)
      la = np.full(n, np.float32(-np.log(float(n))), dtype=np.float32)
      lb = np.full(m, np.float32(-np.log(float(m))), dtype=np.float32)
      f = np.zeros(n, dtype=np.float32)
      g = np.zeros(m, dtype=np.float32)
      for _ in range(n_iters):
        f = np.float32(eps) * (la - logsumexp(c_mat + g[None, :], axis=1))
        g = np.float32(eps) * (lb - logsumexp(c_t + f[None, :], axis=1))
      return f, g

    _record(arms, "SciPy (cdist + logsumexp)", _scipy_sinkhorn, repeats, _verify)

  numba = _try_import("numba")
  if numba is not None:

    @numba.njit(parallel=True)
    def _nb_sinkhorn(xa, ya, e_val, iters):
      nn, dd = xa.shape
      mm = ya.shape[0]
      eps32 = np.float32(e_val)
      inv_e = np.float32(-1.0 / e_val)
      la = np.float32(-np.log(float(nn)))
      lb = np.float32(-np.log(float(mm)))
      f = np.zeros(nn, dtype=np.float32)
      g = np.zeros(mm, dtype=np.float32)
      for _ in range(iters):
        for i in numba.prange(nn):
          mx = np.float32(-1e30)
          se = np.float32(0.0)
          for j in range(mm):
            d2 = np.float32(0.0)
            for k in range(dd):
              df = xa[i, k] - ya[j, k]
              d2 += df * df
            v = d2 * inv_e + g[j]
            if v > mx:
              se = se * np.exp(mx - v) + np.float32(1.0)
              mx = v
            else:
              se += np.exp(v - mx)
          f[i] = eps32 * (la - (mx + np.log(se)))
        for j in numba.prange(mm):
          mx = np.float32(-1e30)
          se = np.float32(0.0)
          for i in range(nn):
            d2 = np.float32(0.0)
            for k in range(dd):
              df = ya[j, k] - xa[i, k]
              d2 += df * df
            v = d2 * inv_e + f[i]
            if v > mx:
              se = se * np.exp(mx - v) + np.float32(1.0)
              mx = v
            else:
              se += np.exp(v - mx)
          g[j] = eps32 * (lb - (mx + np.log(se)))
      return f, g

    _record(arms, "Numba (parallel online)", lambda: _nb_sinkhorn(x, y, eps, n_iters), repeats, _verify)

  torch = _try_import("torch")
  if torch is not None:
    tx = torch.from_numpy(x)
    ty = torch.from_numpy(y)

    def _torch_sk_step(c_mat, c_t, la, lb, f, g):
      f = eps * (la - torch.logsumexp(c_mat + g.unsqueeze(0), dim=1))
      g = eps * (lb - torch.logsumexp(c_t + f.unsqueeze(0), dim=1))
      return f, g

    def _torch_sinkhorn(step_fn):
      c_mat = torch.cdist(tx, ty).square() * (-1.0 / eps)
      c_t = c_mat.T.contiguous()
      la = torch.full((n,), -np.log(float(n)), dtype=torch.float32)
      lb = torch.full((m,), -np.log(float(m)), dtype=torch.float32)
      f = torch.zeros(n, dtype=torch.float32)
      g = torch.zeros(m, dtype=torch.float32)
      for _ in range(n_iters):
        f, g = step_fn(c_mat, c_t, la, lb, f, g)
      return f.numpy(), g.numpy()

    _record(arms, "PyTorch (cdist + logsumexp)", lambda: _torch_sinkhorn(_torch_sk_step), repeats, _verify)
    torch.compiler.reset()
    _tc_sk_step = torch.compile(_torch_sk_step)
    _record(arms, "PyTorch (torch.compile)", lambda: _torch_sinkhorn(_tc_sk_step), repeats, _verify)

  jax = _try_import("jax")
  if jax is not None:
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp as j_lse

    jx = jnp.asarray(x)
    jy = jnp.asarray(y)

    @jax.jit
    def _jax_sinkhorn(xa, ya):
      c_mat = jnp.sum((xa[:, None, :] - ya[None, :, :]) ** 2, axis=-1) * jnp.float32(-1.0 / eps)
      c_t = c_mat.T
      la = jnp.full((n,), jnp.float32(-np.log(float(n))), dtype=jnp.float32)
      lb = jnp.full((m,), jnp.float32(-np.log(float(m))), dtype=jnp.float32)
      f0 = jnp.zeros(n, dtype=jnp.float32)
      g0 = jnp.zeros(m, dtype=jnp.float32)

      def _step(_, fg):
        f, g = fg
        f = jnp.float32(eps) * (la - j_lse(c_mat + g[None, :], axis=1))
        g = jnp.float32(eps) * (lb - j_lse(c_t + f[None, :], axis=1))
        return (f, g)

      return jax.lax.fori_loop(0, n_iters, _step, (f0, g0))

    def _run_jax_sk():
      f, g = _jax_sinkhorn(jx, jy)
      f.block_until_ready()
      g.block_until_ready()
      return np.asarray(f), np.asarray(g)

    _record(arms, "JAX (jit + logsumexp)", _run_jax_sk, repeats, _verify)

  return {"label": f"Sinkhorn Optimal Transport ({n:,} × {m:,}, D={d}, {n_iters} iters)", "arms": arms}


def bench_logreg(repeats: int, *, scale: str = "default") -> dict:
  if scale == "suite":
    n, d, lr, lam, n_steps = 250_000, 256, 0.5, 1e-3, 50
  else:
    n, d, lr, lam, n_steps = 100_000, 64, 0.5, 1e-3, 50
  print(f"\n[4/7] L2-Regularized Logistic Regression ({n:,} x {d}, {n_steps} GD steps)")
  rng = np.random.default_rng(3)
  X = rng.standard_normal((n, d))
  w_true = rng.standard_normal(d) * 0.4
  probs_true = 1.0 / (1.0 + np.exp(-(X @ w_true + 0.1)))
  y = (rng.random(n) < probs_true).astype(np.float64)

  # Exact NumPy reference
  def _np_logreg():
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    inv_n = 1.0 / float(n)
    for _ in range(n_steps):
      z = X @ w + b
      p = 1.0 / (1.0 + np.exp(-z))
      diff = (p - y) * inv_n
      w = w - lr * (X.T @ diff + lam * w)
      b = b - lr * float(np.sum(diff))
    return w, b

  ref_w, ref_b = _np_logreg()

  def _verify(out):
    w, b = out
    ew = float(np.max(np.abs(np.asarray(w) - ref_w)))
    eb = abs(float(b) - ref_b)
    assert max(ew, eb) < 1e-6, f"LogReg max_abs err={max(ew, eb):.3e}"

  arms: dict = {}
  for label, fn in PARAKEET_VARIANTS["logreg"]:
    _record(
      arms,
      label,
      lambda f=fn: f(X, y, lr=lr, lam=lam, n_steps=n_steps),
      repeats,
      _verify,
    )
  _record(arms, "NumPy (vectorized GD)", _np_logreg, repeats, _verify)

  numba = _try_import("numba")
  if numba is not None:

    @numba.njit(parallel=True)
    def _nb_logreg(Xm, ym, lr_v, lam_v, steps):
      nn, dd = Xm.shape
      inv_n = 1.0 / float(nn)
      w = np.zeros(dd, dtype=np.float64)
      b = 0.0
      n_chunks = 64
      chunk = (nn + n_chunks - 1) // n_chunks
      part_w = np.empty((n_chunks, dd), dtype=np.float64)
      part_b = np.empty(n_chunks, dtype=np.float64)
      for _ in range(steps):
        for c in numba.prange(n_chunks):
          lo = c * chunk
          hi = min(nn, lo + chunk)
          gb_c = 0.0
          for j in range(dd):
            part_w[c, j] = 0.0
          for i in range(lo, hi):
            z = b
            for j in range(dd):
              z += Xm[i, j] * w[j]
            diff = (1.0 / (1.0 + np.exp(-z)) - ym[i]) * inv_n
            gb_c += diff
            for j in range(dd):
              part_w[c, j] += Xm[i, j] * diff
          part_b[c] = gb_c
        gb = 0.0
        for c in range(n_chunks):
          gb += part_b[c]
        b -= lr_v * gb
        for j in range(dd):
          gw_j = lam_v * w[j]
          for c in range(n_chunks):
            gw_j += part_w[c, j]
          w[j] -= lr_v * gw_j
      return w, b

    _record(arms, "Numba (parallel)", lambda: _nb_logreg(X, y, lr, lam, n_steps), repeats, _verify)

  torch = _try_import("torch")
  if torch is not None:
    tX = torch.from_numpy(X)
    ty = torch.from_numpy(y)

    def _torch_logreg():
      w = torch.zeros(d, dtype=torch.float64, requires_grad=True)
      b = torch.zeros((), dtype=torch.float64, requires_grad=True)
      for _ in range(n_steps):
        z = tX @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, ty) + 0.5 * lam * (w * w).sum()
        gw, gb = torch.autograd.grad(loss, (w, b))
        w = (w - lr * gw).detach().requires_grad_(True)
        b = (b - lr * gb).detach().requires_grad_(True)
      return w.detach().numpy(), float(b.detach().item())

    _record(arms, "PyTorch (autograd GD)", _torch_logreg, repeats, _verify)

    def _torch_lr_loss(w, b, Xm, ym):
      z = Xm @ w + b
      return torch.nn.functional.binary_cross_entropy_with_logits(z, ym) + 0.5 * lam * (w * w).sum()

    _torch_lr_grad = torch.func.grad(_torch_lr_loss, argnums=(0, 1))

    def _torch_lr_step(w, b, Xm, ym):
      gw, gb = _torch_lr_grad(w, b, Xm, ym)
      return w - lr * gw, b - lr * gb

    torch.compiler.reset()
    _tc_lr_step = torch.compile(_torch_lr_step)

    def _torch_logreg_compiled():
      w = torch.zeros(d, dtype=torch.float64)
      b = torch.zeros((), dtype=torch.float64)
      for _ in range(n_steps):
        w, b = _tc_lr_step(w, b, tX, ty)
      return w.numpy(), float(b.item())

    _record(arms, "PyTorch (torch.compile)", _torch_logreg_compiled, repeats, _verify)

  jax = _try_import("jax")
  if jax is not None:
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    jX = jnp.asarray(X)
    jy = jnp.asarray(y)

    def _j_loss(wb, Xm, ym):
      w, b = wb
      z = Xm @ w + b
      return jnp.mean(jnp.logaddexp(0.0, z) - ym * z) + 0.5 * lam * jnp.sum(w * w)

    _j_vg = jax.value_and_grad(_j_loss)

    @jax.jit
    def _jax_logreg(Xm, ym):
      wb0 = (jnp.zeros(d, dtype=jnp.float64), jnp.float64(0.0))

      def _step(_, wb):
        _, (gw, gb) = _j_vg(wb, Xm, ym)
        return (wb[0] - lr * gw, wb[1] - lr * gb)

      return jax.lax.fori_loop(0, n_steps, _step, wb0)

    def _run_jax_lr():
      w, b = _jax_logreg(jX, jy)
      w.block_until_ready()
      return np.asarray(w), float(b)

    _record(arms, "JAX (jit + value_and_grad)", _run_jax_lr, repeats, _verify)

  sklearn_lm = _try_import("sklearn.linear_model")
  if sklearn_lm is not None:
    from sklearn.linear_model import LogisticRegression

    # Note: scikit-learn uses C = 1 / (n * lam) for exact equivalent L2 objective; L-BFGS solves to convergence.
    def _sk_lr():
      clf = LogisticRegression(C=1.0 / (n * lam), solver="lbfgs", max_iter=50)
      clf.fit(X, y)
      return clf.coef_[0], float(clf.intercept_[0])

    _record(arms, "scikit-learn (L-BFGS solver)", _sk_lr, repeats)

  return {"label": f"L2 Logistic Regression ({n:,} × {d:,}, {n_steps} GD steps)", "arms": arms}


def bench_dtw(repeats: int) -> dict:
  print("\n[5/7] Batched Dynamic Time Warping (1,000 pairs x length 128)")
  xs, ys = dtw_inputs()
  b_size, t_len = xs.shape

  arms: dict = {}
  ref = _record(arms, "Parakeet (par.parfor)", lambda: dtw_batch_par(xs, ys), repeats)

  def _verify(out):
    arr = np.asarray(out, dtype=np.float64)
    err = float(np.max(np.abs(arr - ref)))
    assert err < 1e-6, f"DTW max_abs err={err:.3e}"

  _record(arms, "Parakeet (loop, 1T)", lambda: dtw_batch_loop(xs, ys), repeats, _verify)

  numba = _try_import("numba")
  if numba is not None:

    @numba.njit(parallel=True)
    def _nb_dtw(xa, ya):
      bs, tl = xa.shape
      out = np.empty(bs, dtype=np.float64)
      for b in numba.prange(bs):
        prev = np.full(tl + 1, 1e30, dtype=np.float64)
        curr = np.full(tl + 1, 1e30, dtype=np.float64)
        prev[0] = 0.0
        for i in range(1, tl + 1):
          xi = xa[b, i - 1]
          curr[0] = 1e30
          for j in range(1, tl + 1):
            d = xi - ya[b, j - 1]
            c = prev[j]
            if curr[j - 1] < c:
              c = curr[j - 1]
            if prev[j - 1] < c:
              c = prev[j - 1]
            curr[j] = d * d + c
          for j in range(tl + 1):
            prev[j] = curr[j]
        out[b] = np.sqrt(prev[tl])
      return out

    _record(arms, "Numba (parallel)", lambda: _nb_dtw(xs, ys), repeats, _verify)

  # Anti-diagonal vectorized NumPy (exact DP across batch B)
  def _np_dtw():
    dp = np.full((b_size, t_len + 1, t_len + 1), 1e30, dtype=np.float64)
    dp[:, 0, 0] = 0.0
    cost = (xs[:, :, None] - ys[:, None, :]) ** 2
    for d_idx in range(2, 2 * t_len + 1):
      i_lo = max(1, d_idx - t_len)
      i_hi = min(t_len, d_idx - 1)
      ii = np.arange(i_lo, i_hi + 1)
      jj = d_idx - ii
      c = np.minimum(dp[:, ii - 1, jj], np.minimum(dp[:, ii, jj - 1], dp[:, ii - 1, jj - 1]))
      dp[:, ii, jj] = cost[:, ii - 1, jj - 1] + c
    return np.sqrt(dp[:, t_len, t_len])

  _record(arms, "NumPy (anti-diagonal batched)", _np_dtw, repeats, _verify)

  torch = _try_import("torch")
  if torch is not None:
    txs = torch.from_numpy(xs)
    tys = torch.from_numpy(ys)
    diags = [(torch.arange(max(1, d_idx - t_len), min(t_len, d_idx - 1) + 1)) for d_idx in range(2, 2 * t_len + 1)]
    diags_j = [d_idx - ii for d_idx, ii in zip(range(2, 2 * t_len + 1), diags)]

    def _torch_dtw():
      dp = torch.full((b_size, t_len + 1, t_len + 1), 1e30, dtype=torch.float64)
      dp[:, 0, 0] = 0.0
      cost = (txs.unsqueeze(2) - tys.unsqueeze(1)).square()
      for ii, jj in zip(diags, diags_j):
        c = torch.minimum(dp[:, ii - 1, jj], torch.minimum(dp[:, ii, jj - 1], dp[:, ii - 1, jj - 1]))
        dp[:, ii, jj] = cost[:, ii - 1, jj - 1] + c
      return torch.sqrt(dp[:, t_len, t_len]).numpy()

    _record(arms, "PyTorch (anti-diagonal batched)", _torch_dtw, repeats, _verify)

    t_i_idx = torch.arange(t_len + 1, dtype=torch.int64)

    def _torch_dtw_diag_step(old, prev, x_t, y_t, d_idx):
      j = d_idx - t_i_idx
      west = prev
      north = torch.roll(prev, 1, dims=1)
      nw = torch.roll(old, 1, dims=1)
      cost = (x_t[:, (t_i_idx - 1).clamp(0, t_len - 1)] - y_t[:, (j - 1).clamp(0, t_len - 1)]).square()
      best = torch.minimum(west, torch.minimum(north, nw))
      mask = (t_i_idx > 0) & (j > 0) & (j <= t_len)
      nxt = torch.where(mask, cost + best, torch.full_like(prev, float("inf")))
      return prev, nxt

    torch.compiler.reset()
    _tc_dtw_step = torch.compile(_torch_dtw_diag_step)

    def _torch_dtw_compiled():
      empty = torch.full((b_size, t_len + 1), float("inf"), dtype=torch.float64)
      start = empty.clone()
      start[:, 0] = 0.0
      old, prev = start, empty
      for d_idx in range(2, 2 * t_len + 1):
        old, prev = _tc_dtw_step(old, prev, txs, tys, d_idx)
      return torch.sqrt(prev[:, -1]).numpy()

    _record(arms, "PyTorch (torch.compile)", _torch_dtw_compiled, repeats, _verify)

  jax = _try_import("jax")
  if jax is not None:
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    jxs = jnp.asarray(xs)
    jys = jnp.asarray(ys)

    @jax.jit
    def _jax_dtw(xa, ya):
      # vmap over batch; nested lax.scan over (i, j) on padded 2-row DP
      def _one(x_seq, y_seq):
        prev0 = jnp.full(t_len + 1, 1e30, dtype=jnp.float64).at[0].set(0.0)

        def _row_step(prev, xi):
          def _col_step(left, pair):
            yj, up, diag = pair
            best = jnp.minimum(left, jnp.minimum(up, diag))
            val = (xi - yj) ** 2 + best
            return val, val

          _, vals = jax.lax.scan(_col_step, jnp.float64(1e30), (y_seq, prev[1:], prev[:-1]))
          nxt = jnp.concatenate([jnp.array([1e30]), vals])
          return nxt, None

        final_row, _ = jax.lax.scan(_row_step, prev0, x_seq)
        return jnp.sqrt(final_row[t_len])

      return jax.vmap(_one)(xa, ya)

    _record(arms, "JAX (vmap + lax.scan)", lambda: np.asarray(_jax_dtw(jxs, jys).block_until_ready()), repeats, _verify)

  return {"label": "Batched Dynamic Time Warping (1,000 × 128)", "arms": arms}


def bench_viterbi(repeats: int) -> dict:
  print("\n[6/7] Batched HMM Viterbi Decoding (2,000 seqs x 128 steps x 16 states)")
  log_init, log_trans, log_emit = viterbi_inputs()
  b_size, t_len, k = log_emit.shape
  _np_viterbi = lambda: numpy_viterbi(log_init, log_trans, log_emit)  # noqa: E731
  ref_paths, ref_scores = _np_viterbi()

  def _verify(out):
    paths, scores = out
    assert np.array_equal(np.asarray(paths), ref_paths), "Viterbi paths mismatch"
    err = float(np.max(np.abs(np.asarray(scores) - ref_scores)))
    assert err < 1e-6, f"Viterbi scores max_abs err={err:.3e}"

  arms: dict = {}
  _record(
    arms,
    "Parakeet (par.parfor)",
    lambda: viterbi_batch_par(log_init, log_trans, log_emit),
    repeats,
    _verify,
  )
  _record(arms, "NumPy (batched vectorized)", _np_viterbi, repeats, _verify)

  numba = _try_import("numba")
  if numba is not None:

    @numba.njit(parallel=True)
    def _nb_viterbi(li, lt, le):
      bs, tl, ks = le.shape
      paths = np.empty((bs, tl), dtype=np.int64)
      scores = np.empty(bs, dtype=np.float64)
      for b in numba.prange(bs):
        dp_prev = np.empty(ks, dtype=np.float64)
        dp_curr = np.empty(ks, dtype=np.float64)
        bp = np.empty((tl, ks), dtype=np.int64)
        for s in range(ks):
          dp_prev[s] = li[s] + le[b, 0, s]
          bp[0, s] = 0
        for t in range(1, tl):
          for s in range(ks):
            bv = dp_prev[0] + lt[0, s]
            bi = 0
            for p in range(1, ks):
              c = dp_prev[p] + lt[p, s]
              if c > bv:
                bv = c
                bi = p
            dp_curr[s] = bv + le[b, t, s]
            bp[t, s] = bi
          for s in range(ks):
            dp_prev[s] = dp_curr[s]
        bl = dp_prev[0]
        bs_idx = 0
        for s in range(1, ks):
          if dp_prev[s] > bl:
            bl = dp_prev[s]
            bs_idx = s
        scores[b] = bl
        paths[b, tl - 1] = bs_idx
        cur = bs_idx
        for step in range(tl - 1):
          ti = tl - 1 - step
          cur = bp[ti, cur]
          paths[b, ti - 1] = cur
      return paths, scores

    _record(arms, "Numba (parallel)", lambda: _nb_viterbi(log_init, log_trans, log_emit), repeats, _verify)

  torch = _try_import("torch")
  if torch is not None:
    t_li = torch.from_numpy(log_init)
    t_lt = torch.from_numpy(log_trans)
    t_le = torch.from_numpy(log_emit)
    t_ar = torch.arange(b_size)

    def _torch_vit_step(dp, lt, emit_t):
      sc = dp.unsqueeze(2) + lt.unsqueeze(0)
      mx, arg = sc.max(dim=1)
      return mx + emit_t, arg

    def _torch_viterbi(step_fn):
      dp = t_li.unsqueeze(0) + t_le[:, 0, :]
      bp = torch.empty((b_size, t_len, k), dtype=torch.int64)
      bp[:, 0, :] = 0
      for t in range(1, t_len):
        dp, arg = step_fn(dp, t_lt, t_le[:, t, :])
        bp[:, t, :] = arg
      scores, last = dp.max(dim=1)
      paths = torch.empty((b_size, t_len), dtype=torch.int64)
      paths[:, -1] = last
      for t in range(t_len - 1, 0, -1):
        paths[:, t - 1] = bp[t_ar, t, paths[:, t]]
      return paths.numpy(), scores.numpy()

    _record(arms, "PyTorch (batched vectorized)", lambda: _torch_viterbi(_torch_vit_step), repeats, _verify)
    torch.compiler.reset()
    _tc_vit_step = torch.compile(_torch_vit_step)
    _record(arms, "PyTorch (torch.compile)", lambda: _torch_viterbi(_tc_vit_step), repeats, _verify)

  jax = _try_import("jax")
  if jax is not None:
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    j_li = jnp.asarray(log_init)
    j_lt = jnp.asarray(log_trans)
    j_le = jnp.asarray(log_emit)

    _jax_viterbi = jax.jit(jax_viterbi)

    def _run_jax_vit():
      p, s = _jax_viterbi(j_li, j_lt, j_le)
      p.block_until_ready()
      s.block_until_ready()
      return np.asarray(p), np.asarray(s)

    _record(arms, "JAX (jit + lax.scan)", _run_jax_vit, repeats, _verify)

  return {"label": "Batched HMM Viterbi (2,000 × 128 × 16)", "arms": arms}


def bench_lorenz(repeats: int, *, scale: str = "default") -> dict:
  if scale == "suite":
    n, dt, n_steps = 2_000_000, 0.01, 500
  else:
    n, dt, n_steps = 100_000, 0.01, 500
  print(f"\n[7/7] Batched RK4 Lorenz Chaotic ODE Ensemble ({n:,} trajectories x {n_steps} steps)")
  rng = np.random.default_rng(6)
  sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
  init_xyz = rng.uniform(-10.0, 10.0, size=(n, 3))

  arms: dict = {}
  ref = None

  def _verify(out):
    arr = np.asarray(out, dtype=np.float64)
    err = float(np.max(np.abs(arr - ref)))
    assert err < 1e-6, f"Lorenz RK4 max_abs err={err:.3e}"

  for idx, (label, fn) in enumerate(PARAKEET_VARIANTS["lorenz"]):
    out = _record(
      arms,
      label,
      lambda f=fn: f(init_xyz, dt=dt, n_steps=n_steps),
      repeats,
      None if idx == 0 else _verify,
    )
    if idx == 0:
      ref = out

  def _np_lorenz():
    x = init_xyz[:, 0].copy()
    y = init_xyz[:, 1].copy()
    z = init_xyz[:, 2].copy()
    hdt, sdt = 0.5 * dt, dt / 6.0
    for _ in range(n_steps):
      k1x = sigma * (y - x)
      k1y = x * (rho - z) - y
      k1z = x * y - beta * z
      x2, y2, z2 = x + hdt * k1x, y + hdt * k1y, z + hdt * k1z
      k2x = sigma * (y2 - x2)
      k2y = x2 * (rho - z2) - y2
      k2z = x2 * y2 - beta * z2
      x3, y3, z3 = x + hdt * k2x, y + hdt * k2y, z + hdt * k2z
      k3x = sigma * (y3 - x3)
      k3y = x3 * (rho - z3) - y3
      k3z = x3 * y3 - beta * z3
      x4, y4, z4 = x + dt * k3x, y + dt * k3y, z + dt * k3z
      k4x = sigma * (y4 - x4)
      k4y = x4 * (rho - z4) - y4
      k4z = x4 * y4 - beta * z4
      x += sdt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
      y += sdt * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
      z += sdt * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
    return np.stack([x, y, z], axis=1)

  _record(arms, "NumPy (vectorized RK4)", _np_lorenz, repeats, _verify)

  numba = _try_import("numba")
  if numba is not None:

    @numba.njit(parallel=True)
    def _nb_lorenz(xyz, dt_v, steps):
      nn = xyz.shape[0]
      out = np.empty((nn, 3), dtype=np.float64)
      hdt, sdt = 0.5 * dt_v, dt_v / 6.0
      sg, rh, bt = 10.0, 28.0, 8.0 / 3.0
      for i in numba.prange(nn):
        x, y, z = xyz[i, 0], xyz[i, 1], xyz[i, 2]
        for _ in range(steps):
          k1x, k1y, k1z = sg * (y - x), x * (rh - z) - y, x * y - bt * z
          x2, y2, z2 = x + hdt * k1x, y + hdt * k1y, z + hdt * k1z
          k2x, k2y, k2z = sg * (y2 - x2), x2 * (rh - z2) - y2, x2 * y2 - bt * z2
          x3, y3, z3 = x + hdt * k2x, y + hdt * k2y, z + hdt * k2z
          k3x, k3y, k3z = sg * (y3 - x3), x3 * (rh - z3) - y3, x3 * y3 - bt * z3
          x4, y4, z4 = x + dt_v * k3x, y + dt_v * k3y, z + dt_v * k3z
          k4x, k4y, k4z = sg * (y4 - x4), x4 * (rh - z4) - y4, x4 * y4 - bt * z4
          x += sdt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
          y += sdt * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
          z += sdt * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
        out[i, 0], out[i, 1], out[i, 2] = x, y, z
      return out

    _record(arms, "Numba (parallel)", lambda: _nb_lorenz(init_xyz, dt, n_steps), repeats, _verify)

  torch = _try_import("torch")
  if torch is not None:
    txyz = torch.from_numpy(init_xyz)

    hdt_c, sdt_c = 0.5 * dt, dt / 6.0

    def _torch_lor_step(x, y, z):
      k1x, k1y, k1z = sigma * (y - x), x * (rho - z) - y, x * y - beta * z
      x2, y2, z2 = x + hdt_c * k1x, y + hdt_c * k1y, z + hdt_c * k1z
      k2x, k2y, k2z = sigma * (y2 - x2), x2 * (rho - z2) - y2, x2 * y2 - beta * z2
      x3, y3, z3 = x + hdt_c * k2x, y + hdt_c * k2y, z + hdt_c * k2z
      k3x, k3y, k3z = sigma * (y3 - x3), x3 * (rho - z3) - y3, x3 * y3 - beta * z3
      x4, y4, z4 = x + dt * k3x, y + dt * k3y, z + dt * k3z
      k4x, k4y, k4z = sigma * (y4 - x4), x4 * (rho - z4) - y4, x4 * y4 - beta * z4
      return (
        x + sdt_c * (k1x + 2.0 * k2x + 2.0 * k3x + k4x),
        y + sdt_c * (k1y + 2.0 * k2y + 2.0 * k3y + k4y),
        z + sdt_c * (k1z + 2.0 * k2z + 2.0 * k3z + k4z),
      )

    def _torch_lorenz(step_fn):
      x, y, z = txyz[:, 0].clone(), txyz[:, 1].clone(), txyz[:, 2].clone()
      for _ in range(n_steps):
        x, y, z = step_fn(x, y, z)
      return torch.stack([x, y, z], dim=1).numpy()

    _record(arms, "PyTorch (vectorized RK4)", lambda: _torch_lorenz(_torch_lor_step), repeats, _verify)
    torch.compiler.reset()
    _tc_lor_step = torch.compile(_torch_lor_step)
    _record(arms, "PyTorch (torch.compile)", lambda: _torch_lorenz(_tc_lor_step), repeats, _verify)

  jax = _try_import("jax")
  if jax is not None:
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    jxyz = jnp.asarray(init_xyz)

    @jax.jit
    def _jax_lorenz(xyz):
      hdt, sdt = 0.5 * dt, dt / 6.0

      def _step(_, st):
        x, y, z = st
        k1x, k1y, k1z = sigma * (y - x), x * (rho - z) - y, x * y - beta * z
        x2, y2, z2 = x + hdt * k1x, y + hdt * k1y, z + hdt * k1z
        k2x, k2y, k2z = sigma * (y2 - x2), x2 * (rho - z2) - y2, x2 * y2 - beta * z2
        x3, y3, z3 = x + hdt * k2x, y + hdt * k2y, z + hdt * k2z
        k3x, k3y, k3z = sigma * (y3 - x3), x3 * (rho - z3) - y3, x3 * y3 - beta * z3
        x4, y4, z4 = x + dt * k3x, y + dt * k3y, z + dt * k3z
        k4x, k4y, k4z = sigma * (y4 - x4), x4 * (rho - z4) - y4, x4 * y4 - beta * z4
        return (
          x + sdt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x),
          y + sdt * (k1y + 2.0 * k2y + 2.0 * k3y + k4y),
          z + sdt * (k1z + 2.0 * k2z + 2.0 * k3z + k4z),
        )

      xf, yf, zf = jax.lax.fori_loop(0, n_steps, _step, (xyz[:, 0], xyz[:, 1], xyz[:, 2]))
      return jnp.stack([xf, yf, zf], axis=1)

    _record(
      arms,
      "JAX (jit + fori_loop)",
      lambda: np.asarray(_jax_lorenz(jxyz).block_until_ready()),
      repeats,
      _verify,
    )

  return {"label": f"Batched RK4 Lorenz ODE ({n:,} × {n_steps} steps)", "arms": arms}


# ---------------------------------------------------------------------------
# GPU Benchmarks (NVIDIA A100)
# ---------------------------------------------------------------------------


def run_gpu_suite(repeats: int, *, scale: str = "default") -> dict:
  """Run GPU-parallel subset (Sinkhorn, Bilateral, LogReg AD, Lorenz RK4) on CUDA."""
  import torch
  import torch.nn.functional as F

  assert torch.cuda.is_available(), "CUDA GPU required for --gpu"
  gpu_name = torch.cuda.get_device_name(0)
  print(f"\n=== GPU Diverse Suite ({scale}) on {gpu_name} ===")
  workloads: dict = {}

  def _sync_cuda():
    torch.cuda.synchronize()

  def _assert_cuda_out(out):
    first = out[0] if isinstance(out, tuple) else out
    assert type(first).__name__ == "DeviceArray", f"Expected CUDA DeviceArray, got {type(first).__name__}"

  with par.options(backend="cuda"):
    # 1. Bilateral
    bf_size, radius = (6144, 6) if scale == "suite" else (1024, 3)
    bf_win = 2 * radius + 1
    print(f"\n[GPU 1/4] 2D Bilateral Image Filter ({bf_size:,} x {bf_size:,}, {bf_win}x{bf_win})")
    rng = np.random.default_rng(1)
    img = rng.random((bf_size, bf_size), dtype=np.float32)
    q0, q1 = bf_size // 4, (3 * bf_size) // 4
    img[q0:q1, q0:q1] += np.float32(0.5)
    img = np.clip(img, 0.0, 1.0)
    ss, sr = 2.0, 0.1
    d_img = par.to_device(img, backend="cuda")
    arms_bf: dict = {}
    ref_bf = None
    for label, fn in PARAKEET_VARIANTS["bilateral"]:
      out_v = _record(
        arms_bf,
        label,
        lambda f=fn: f(d_img, radius=radius, sigma_spatial=ss, sigma_range=sr),
        repeats,
        verify=(
          lambda out, r=ref_bf: (
            _assert_cuda_out(out),
            np.testing.assert_allclose(np.asarray(par.to_host(out)), r, atol=2e-3, rtol=2e-3),
          )
        )
        if ref_bf is not None
        else _assert_cuda_out,
        sync=_sync_cuda,
      )
      if ref_bf is None and out_v is not None:
        ref_bf = np.asarray(par.to_host(out_v))
    t_img = torch.from_numpy(img).cuda()
    inv_2sr2 = -0.5 / (sr * sr)
    inv_2ss2 = -0.5 / (ss * ss)

    def _torch_bf_gpu(im):
      h, w = im.shape
      pad = F.pad(im.unsqueeze(0).unsqueeze(0), (radius, radius, radius, radius), mode="replicate")[0, 0]
      wsum = torch.zeros_like(im)
      vsum = torch.zeros_like(im)
      for d_y in range(-radius, radius + 1):
        for d_x in range(-radius, radius + 1):
          sp = float(np.exp((d_y * d_y + d_x * d_x) * inv_2ss2))
          nb = pad[radius + d_y : radius + d_y + h, radius + d_x : radius + d_x + w]
          df = nb - im
          wt = sp * torch.exp(df * df * inv_2sr2)
          wsum = wsum + wt
          vsum = vsum + wt * nb
      return vsum / wsum

    _record(
      arms_bf,
      "PyTorch (CUDA eager)",
      lambda: _torch_bf_gpu(t_img),
      repeats,
      verify=(lambda out: np.testing.assert_allclose(out.cpu().numpy(), ref_bf, atol=2e-3, rtol=2e-3))
      if ref_bf is not None
      else None,
      sync=_sync_cuda,
    )
    _tc_bf = torch.compile(_torch_bf_gpu)
    _record(
      arms_bf,
      "PyTorch (CUDA torch.compile)",
      lambda: _tc_bf(t_img),
      repeats,
      verify=(lambda out: np.testing.assert_allclose(out.cpu().numpy(), ref_bf, atol=2e-3, rtol=2e-3))
      if ref_bf is not None
      else None,
      sync=_sync_cuda,
    )
    jax = _try_import("jax")
    if jax is not None:
      import jax.numpy as jnp

      j_im = jnp.asarray(img)

      @jax.jit
      def _jax_bf_gpu(im):
        h, w = im.shape
        pad = jnp.pad(im, radius, mode="edge")
        wsum = jnp.zeros_like(im)
        vsum = jnp.zeros_like(im)
        for d_y in range(-radius, radius + 1):
          for d_x in range(-radius, radius + 1):
            sp = jnp.exp(jnp.float32(d_y * d_y + d_x * d_x) * jnp.float32(inv_2ss2))
            nb = pad[radius + d_y : radius + d_y + h, radius + d_x : radius + d_x + w]
            df = nb - im
            wt = sp * jnp.exp(df * df * jnp.float32(inv_2sr2))
            wsum = wsum + wt
            vsum = vsum + wt * nb
        return vsum / wsum

      _record(
        arms_bf,
        "JAX (CUDA jit)",
        lambda: _jax_bf_gpu(j_im).block_until_ready(),
        repeats,
        verify=(lambda out: np.testing.assert_allclose(np.asarray(out), ref_bf, atol=2e-3, rtol=2e-3))
        if ref_bf is not None
        else None,
      )
    bf_key = "bilateral_suite_gpu" if scale == "suite" else "bilateral_1024_gpu"
    workloads[bf_key] = {
      "label": f"2D Bilateral Filter ({bf_size:,} × {bf_size:,}, {bf_win}×{bf_win}, GPU)",
      "arms": arms_bf,
    }

    # 2. Sinkhorn
    n_sk, d_sk, eps, it_sk = (4096, 16, 0.5, 60) if scale == "suite" else (4096, 16, 0.5, 20)
    print(f"\n[GPU 2/4] Sinkhorn Optimal Transport ({n_sk:,} x {n_sk:,}, D={d_sk}, {it_sk} iters)")
    x_sk = rng.standard_normal((n_sk, d_sk)).astype(np.float32)
    y_sk = rng.standard_normal((n_sk, d_sk)).astype(np.float32)
    dx_sk, dy_sk = par.to_device(x_sk, backend="cuda"), par.to_device(y_sk, backend="cuda")
    arms_sk: dict = {}
    ref_sf = ref_sg = None

    def _verify_sk_pair(f_arr, g_arr):
      np.testing.assert_allclose(f_arr, ref_sf, atol=5e-3, rtol=5e-3)
      np.testing.assert_allclose(g_arr, ref_sg, atol=5e-3, rtol=5e-3)

    for label, fn in PARAKEET_VARIANTS["sinkhorn"]:
      out_sk = _record(
        arms_sk,
        label,
        lambda f=fn: f(dx_sk, dy_sk, eps=eps, n_iters=it_sk),
        repeats,
        verify=(
          lambda out: (
            _assert_cuda_out(out),
            _verify_sk_pair(np.asarray(par.to_host(out[0])), np.asarray(par.to_host(out[1]))),
          )
        )
        if ref_sf is not None
        else _assert_cuda_out,
        sync=_sync_cuda,
      )
      if ref_sf is None and out_sk is not None:
        ref_sf = np.asarray(par.to_host(out_sk[0]))
        ref_sg = np.asarray(par.to_host(out_sk[1]))
    tx_sk, ty_sk = torch.from_numpy(x_sk).cuda(), torch.from_numpy(y_sk).cuda()

    def _torch_sk_gpu(xa, ya):
      c_mat = torch.cdist(xa, ya).square() * (-1.0 / eps)
      c_t = c_mat.T.contiguous()
      la = torch.full((n_sk,), -np.log(float(n_sk)), dtype=torch.float32, device=xa.device)
      f = torch.zeros(n_sk, dtype=torch.float32, device=xa.device)
      g = torch.zeros(n_sk, dtype=torch.float32, device=xa.device)
      for _ in range(it_sk):
        f = eps * (la - torch.logsumexp(c_mat + g.unsqueeze(0), dim=1))
        g = eps * (la - torch.logsumexp(c_t + f.unsqueeze(0), dim=1))
      return f, g

    _record(
      arms_sk,
      "PyTorch (CUDA eager)",
      lambda: _torch_sk_gpu(tx_sk, ty_sk),
      repeats,
      verify=(lambda out: _verify_sk_pair(out[0].cpu().numpy(), out[1].cpu().numpy())) if ref_sf is not None else None,
      sync=_sync_cuda,
    )
    _tc_sk = torch.compile(_torch_sk_gpu)
    _record(
      arms_sk,
      "PyTorch (CUDA torch.compile)",
      lambda: _tc_sk(tx_sk, ty_sk),
      repeats,
      verify=(lambda out: _verify_sk_pair(out[0].cpu().numpy(), out[1].cpu().numpy())) if ref_sf is not None else None,
      sync=_sync_cuda,
    )
    if jax is not None:
      from jax.scipy.special import logsumexp as j_lse

      jx_sk, jy_sk = jnp.asarray(x_sk), jnp.asarray(y_sk)

      @jax.jit
      def _jax_sk_gpu(xa, ya):
        c_mat = jnp.sum((xa[:, None, :] - ya[None, :, :]) ** 2, axis=-1) * jnp.float32(-1.0 / eps)
        c_t = c_mat.T
        la = jnp.full((n_sk,), jnp.float32(-np.log(float(n_sk))), dtype=jnp.float32)

        def _st(_, fg):
          f, g = fg
          f = jnp.float32(eps) * (la - j_lse(c_mat + g[None, :], axis=1))
          g = jnp.float32(eps) * (la - j_lse(c_t + f[None, :], axis=1))
          return (f, g)

        return jax.lax.fori_loop(0, it_sk, _st, (jnp.zeros(n_sk, jnp.float32), jnp.zeros(n_sk, jnp.float32)))

      def _run_jsk():
        f, g = _jax_sk_gpu(jx_sk, jy_sk)
        f.block_until_ready()
        g.block_until_ready()
        return f, g

      _record(
        arms_sk,
        "JAX (CUDA jit)",
        _run_jsk,
        repeats,
        verify=(lambda out: _verify_sk_pair(np.asarray(out[0]), np.asarray(out[1]))) if ref_sf is not None else None,
      )
    sk_key = "sinkhorn_suite_gpu" if scale == "suite" else "sinkhorn_4096_gpu"
    workloads[sk_key] = {
      "label": f"Sinkhorn Optimal Transport ({n_sk:,} × {n_sk:,}, {it_sk} iters, GPU)",
      "arms": arms_sk,
    }

    # 3. Lorenz RK4
    n_lor, dt, steps_lor = (2_000_000, 0.01, 500) if scale == "suite" else (250_000, 0.01, 500)
    print(f"\n[GPU 3/4] Batched RK4 Lorenz ODE Ensemble ({n_lor:,} trajectories x {steps_lor} steps)")
    xyz_lor = rng.uniform(-10.0, 10.0, size=(n_lor, 3))
    d_xyz = par.to_device(xyz_lor, backend="cuda")
    arms_lor: dict = {}
    ref_lor = None
    for label, fn in PARAKEET_VARIANTS["lorenz"]:
      out_lor = _record(
        arms_lor,
        label,
        lambda f=fn: f(d_xyz, dt=dt, n_steps=steps_lor),
        repeats,
        verify=(
          lambda out, r=ref_lor: (
            _assert_cuda_out(out),
            np.testing.assert_allclose(np.asarray(par.to_host(out)), r, atol=1e-6, rtol=1e-6),
          )
        )
        if ref_lor is not None
        else _assert_cuda_out,
        sync=_sync_cuda,
      )
      if ref_lor is None and out_lor is not None:
        ref_lor = np.asarray(par.to_host(out_lor))
    t_xyz = torch.from_numpy(xyz_lor).cuda()
    sg, rh, bt = 10.0, 28.0, 8.0 / 3.0

    hdt_g, sdt_g = 0.5 * dt, dt / 6.0

    def _torch_lor_gpu_step(x, y, z):
      k1x, k1y, k1z = sg * (y - x), x * (rh - z) - y, x * y - bt * z
      x2, y2, z2 = x + hdt_g * k1x, y + hdt_g * k1y, z + hdt_g * k1z
      k2x, k2y, k2z = sg * (y2 - x2), x2 * (rh - z2) - y2, x2 * y2 - bt * z2
      x3, y3, z3 = x + hdt_g * k2x, y + hdt_g * k2y, z + hdt_g * k2z
      k3x, k3y, k3z = sg * (y3 - x3), x3 * (rh - z3) - y3, x3 * y3 - bt * z3
      x4, y4, z4 = x + dt * k3x, y + dt * k3y, z + dt * k3z
      k4x, k4y, k4z = sg * (y4 - x4), x4 * (rh - z4) - y4, x4 * y4 - bt * z4
      return (
        x + sdt_g * (k1x + 2.0 * k2x + 2.0 * k3x + k4x),
        y + sdt_g * (k1y + 2.0 * k2y + 2.0 * k3y + k4y),
        z + sdt_g * (k1z + 2.0 * k2z + 2.0 * k3z + k4z),
      )

    def _torch_lor_gpu(xyz, step_fn):
      x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
      for _ in range(steps_lor):
        x, y, z = step_fn(x, y, z)
      return torch.stack([x, y, z], dim=1)

    _record(
      arms_lor,
      "PyTorch (CUDA eager)",
      lambda: _torch_lor_gpu(t_xyz, _torch_lor_gpu_step),
      repeats,
      verify=(lambda out: np.testing.assert_allclose(out.cpu().numpy(), ref_lor, atol=1e-6, rtol=1e-6))
      if ref_lor is not None
      else None,
      sync=_sync_cuda,
    )
    torch.compiler.reset()
    _tc_lor_gpu_step = torch.compile(_torch_lor_gpu_step)
    _record(
      arms_lor,
      "PyTorch (CUDA torch.compile)",
      lambda: _torch_lor_gpu(t_xyz, _tc_lor_gpu_step),
      repeats,
      verify=(lambda out: np.testing.assert_allclose(out.cpu().numpy(), ref_lor, atol=1e-6, rtol=1e-6))
      if ref_lor is not None
      else None,
      sync=_sync_cuda,
    )
    if jax is not None:
      jax.config.update("jax_enable_x64", True)
      j_xyz = jnp.asarray(xyz_lor)

      @jax.jit
      def _jax_lor_gpu(xyz):
        hdt, sdt = 0.5 * dt, dt / 6.0

        def _st(_, s):
          x, y, z = s
          k1x, k1y, k1z = sg * (y - x), x * (rh - z) - y, x * y - bt * z
          x2, y2, z2 = x + hdt * k1x, y + hdt * k1y, z + hdt * k1z
          k2x, k2y, k2z = sg * (y2 - x2), x2 * (rh - z2) - y2, x2 * y2 - bt * z2
          x3, y3, z3 = x + hdt * k2x, y + hdt * k2y, z + hdt * k2z
          k3x, k3y, k3z = sg * (y3 - x3), x3 * (rh - z3) - y3, x3 * y3 - bt * z3
          x4, y4, z4 = x + dt * k3x, y + dt * k3y, z + dt * k3z
          k4x, k4y, k4z = sg * (y4 - x4), x4 * (rh - z4) - y4, x4 * y4 - bt * z4
          return (
            x + sdt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x),
            y + sdt * (k1y + 2.0 * k2y + 2.0 * k3y + k4y),
            z + sdt * (k1z + 2.0 * k2z + 2.0 * k3z + k4z),
          )

        xf, yf, zf = jax.lax.fori_loop(0, steps_lor, _st, (xyz[:, 0], xyz[:, 1], xyz[:, 2]))
        return jnp.stack([xf, yf, zf], axis=1)

      _record(
        arms_lor,
        "JAX (CUDA jit)",
        lambda: _jax_lor_gpu(j_xyz).block_until_ready(),
        repeats,
        verify=(lambda out: np.testing.assert_allclose(np.asarray(out), ref_lor, atol=1e-6, rtol=1e-6))
        if ref_lor is not None
        else None,
      )
    lor_key = "lorenz_suite_gpu" if scale == "suite" else "lorenz_rk4_250k_gpu"
    workloads[lor_key] = {"label": f"Batched RK4 Lorenz ODE ({n_lor:,} × {steps_lor}, GPU)", "arms": arms_lor}

    # 4. Logistic Regression
    n_lr, d_lr, lr_v, lam_v, st_lr = (250_000, 256, 0.5, 1e-3, 50) if scale == "suite" else (200_000, 64, 0.5, 1e-3, 50)
    print(f"\n[GPU 4/4] L2-Regularized Logistic Regression ({n_lr:,} x {d_lr}, {st_lr} GD steps)")
    X_lr = rng.standard_normal((n_lr, d_lr))
    w_t = rng.standard_normal(d_lr) * 0.4
    y_lr = (rng.random(n_lr) < (1.0 / (1.0 + np.exp(-(X_lr @ w_t + 0.1))))).astype(np.float64)
    dX_lr, dy_lr = par.to_device(X_lr, backend="cuda"), par.to_device(y_lr, backend="cuda")
    arms_lr: dict = {}
    ref_w_np = ref_b_np = None

    def _verify_lr_pair(w_arr, b_val):
      np.testing.assert_allclose(w_arr, ref_w_np, atol=1e-6, rtol=1e-6)
      np.testing.assert_allclose(float(b_val), ref_b_np, atol=1e-6, rtol=1e-6)

    for label, fn in PARAKEET_VARIANTS["logreg"]:
      out_lr = _record(
        arms_lr,
        label,
        lambda f=fn: f(dX_lr, dy_lr, lr=lr_v, lam=lam_v, n_steps=st_lr),
        repeats,
        verify=(
          lambda out: (
            _assert_cuda_out(out),
            _verify_lr_pair(np.asarray(par.to_host(out[0])), par.to_host(out[1])),
          )
        )
        if ref_w_np is not None
        else _assert_cuda_out,
        sync=_sync_cuda,
      )
      if ref_w_np is None and out_lr is not None:
        ref_w_np = np.asarray(par.to_host(out_lr[0]))
        ref_b_np = float(par.to_host(out_lr[1]))
    tX_lr, ty_lr = torch.from_numpy(X_lr).cuda(), torch.from_numpy(y_lr).cuda()

    def _torch_lr_gpu():
      w = torch.zeros(d_lr, dtype=torch.float64, device="cuda", requires_grad=True)
      b = torch.zeros((), dtype=torch.float64, device="cuda", requires_grad=True)
      for _ in range(st_lr):
        z = tX_lr @ w + b
        loss = F.binary_cross_entropy_with_logits(z, ty_lr) + 0.5 * lam_v * (w * w).sum()
        gw, gb = torch.autograd.grad(loss, (w, b))
        w = (w - lr_v * gw).detach().requires_grad_(True)
        b = (b - lr_v * gb).detach().requires_grad_(True)
      return w, b

    _record(
      arms_lr,
      "PyTorch (CUDA autograd)",
      _torch_lr_gpu,
      repeats,
      verify=(lambda out: _verify_lr_pair(out[0].detach().cpu().numpy(), out[1].detach().item()))
      if ref_w_np is not None
      else None,
      sync=_sync_cuda,
    )

    def _torch_lr_gpu_loss(w, b, Xm, ym):
      z = Xm @ w + b
      return F.binary_cross_entropy_with_logits(z, ym) + 0.5 * lam_v * (w * w).sum()

    _torch_lr_gpu_grad = torch.func.grad(_torch_lr_gpu_loss, argnums=(0, 1))

    def _torch_lr_gpu_step(w, b, Xm, ym):
      gw, gb = _torch_lr_gpu_grad(w, b, Xm, ym)
      return w - lr_v * gw, b - lr_v * gb

    torch.compiler.reset()
    _tc_lr_gpu_step = torch.compile(_torch_lr_gpu_step)

    def _torch_lr_gpu_compiled():
      w = torch.zeros(d_lr, dtype=torch.float64, device="cuda")
      b = torch.zeros((), dtype=torch.float64, device="cuda")
      for _ in range(st_lr):
        w, b = _tc_lr_gpu_step(w, b, tX_lr, ty_lr)
      return w, b

    _record(
      arms_lr,
      "PyTorch (CUDA torch.compile)",
      _torch_lr_gpu_compiled,
      repeats,
      verify=(lambda out: _verify_lr_pair(out[0].detach().cpu().numpy(), out[1].detach().item()))
      if ref_w_np is not None
      else None,
      sync=_sync_cuda,
    )
    if jax is not None:
      jax.config.update("jax_enable_x64", True)
      jX_lr, jy_lr = jnp.asarray(X_lr), jnp.asarray(y_lr)

      def _jl(wb, Xm, ym):
        w, b = wb
        z = Xm @ w + b
        return jnp.mean(jnp.logaddexp(0.0, z) - ym * z) + 0.5 * lam_v * jnp.sum(w * w)

      _jvg = jax.value_and_grad(_jl)

      @jax.jit
      def _jax_lr_gpu(Xm, ym):
        def _st(_, wb):
          _, (gw, gb) = _jvg(wb, Xm, ym)
          return (wb[0] - lr_v * gw, wb[1] - lr_v * gb)

        return jax.lax.fori_loop(0, st_lr, _st, (jnp.zeros(d_lr, jnp.float64), jnp.float64(0.0)))

      def _run_jlr():
        w, b = _jax_lr_gpu(jX_lr, jy_lr)
        w.block_until_ready()
        return w, b

      _record(
        arms_lr,
        "JAX (CUDA jit + value_and_grad)",
        _run_jlr,
        repeats,
        verify=(lambda out: _verify_lr_pair(np.asarray(out[0]), float(out[1]))) if ref_w_np is not None else None,
      )
    lr_key = "logreg_suite_gpu" if scale == "suite" else "logreg_200k_gpu"
    workloads[lr_key] = {"label": f"L2 Logistic Regression ({n_lr:,} × {d_lr}, {st_lr} steps, GPU)", "arms": arms_lr}

  from benchmarks.graph_sequence_gpu import run_graph_sequence

  workloads.update(run_graph_sequence(repeats))
  return {
    "machine": {"gpu": gpu_name, "cpu": platform.processor(), "cores": os.cpu_count()},
    "scale": scale,
    "python": platform.python_version(),
    "numpy": np.__version__,
    "parakeet": par.__version__,
    "repeats": repeats,
    "workloads": workloads,
  }


def main() -> None:
  ap = argparse.ArgumentParser(description="Run diverse algorithm head-to-head benchmarks")
  ap.add_argument("--repeats", type=int, default=7)
  ap.add_argument("--gpu", action="store_true", help="Run GPU subset on CUDA (A100)")
  ap.add_argument("--scale", choices=("default", "suite"), default="default")
  ap.add_argument("--json", type=str, default=None, help="Output JSON path")
  args = ap.parse_args()

  if args.gpu:
    payload = run_gpu_suite(args.repeats, scale=args.scale)
  else:
    # Ensure JAX benchmarks on CPU even when hosted on a TPU VM
    os.environ["JAX_PLATFORMS"] = "cpu"
    if args.scale == "suite":
      workloads = {
        "pagerank_100k": bench_pagerank(args.repeats),
        "bilateral_suite": bench_bilateral(args.repeats, scale="suite"),
        "sinkhorn_suite": bench_sinkhorn(args.repeats, scale="suite"),
        "logreg_suite": bench_logreg(args.repeats, scale="suite"),
        "dtw_1000x128": bench_dtw(args.repeats),
        "viterbi_2000x128": bench_viterbi(args.repeats),
        "lorenz_suite": bench_lorenz(args.repeats, scale="suite"),
      }
    else:
      workloads = {
        "pagerank_100k": bench_pagerank(args.repeats),
        "bilateral_512": bench_bilateral(args.repeats),
        "sinkhorn_2048": bench_sinkhorn(args.repeats),
        "logreg_100k": bench_logreg(args.repeats),
        "dtw_1000x128": bench_dtw(args.repeats),
        "viterbi_2000x128": bench_viterbi(args.repeats),
        "lorenz_rk4_100k": bench_lorenz(args.repeats),
      }
    payload = {
      "machine": {"system": platform.system(), "machine": platform.machine(), "cores": os.cpu_count()},
      "scale": args.scale,
      "python": platform.python_version(),
      "numpy": np.__version__,
      "parakeet": par.__version__,
      "repeats": args.repeats,
      "workloads": workloads,
    }

  if args.json:
    out_p = Path(args.json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out_p}")


if __name__ == "__main__":
  main()
