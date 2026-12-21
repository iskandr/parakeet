"""Classic scientific computing & Numba benchmark suite in Parakeet.

Benchmarks six canonical workloads from the Numba / Pythran / Julia literature
in multiple idiomatic Parakeet styles against Numba (1T & parallel), NumPy,
SciPy, PyTorch (eager & ``torch.compile``), JAX (``jit``), and scikit-learn
at exact matched inputs and dtypes on both CPU and CUDA GPU:

1. Black-Scholes option pricing (transcendental math fusion, float64)
2. Mandelbrot set (data-dependent per-pixel while loop, float64)
3. Direct N-body gravitational force (pairwise O(N^2) without N x N matrix, float32)
4. 2D 5-point Jacobi heat stencil (float32)
5. Exponential moving average / 1D IIR filter (chunkwise parallel affine scan, float32)
6. K-means Lloyd iteration (pairwise argmin + centroid scatter, float32)

Run::

    python -m benchmarks.scientific_suite --device cpu --threads 32 --scale suite --json out.json
    python -m benchmarks.scientific_suite --device cuda --scale suite --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import platform
from typing import Any

import numpy as np

import parakeet as par
import parakeet.scipy as psp
from benchmarks.harness import make_scale_config, time_callable

SCALE_CONFIGS: dict[str, dict[str, int]] = {
  "tiny": {
    "n_bs": 4_096,
    "mb_size": 64,
    "mb_iters": 40,
    "n_nbody": 128,
    "jac_size": 64,
    "jac_steps": 5,
    "n_ema": 4_096,
    "n_km": 1_024,
    "km_dim": 16,
    "km_k": 16,
  },
  "default": {
    "n_bs": 2_000_000,
    "mb_size": 1_024,
    "mb_iters": 100,
    "n_nbody": 4_096,
    "jac_size": 1_024,
    "jac_steps": 20,
    "n_ema": 10_000_000,
    "n_km": 200_000,
    "km_dim": 32,
    "km_k": 64,
  },
  "suite": {
    "n_bs": 20_000_000,
    "mb_size": 4_096,
    "mb_iters": 100,
    "n_nbody": 12_288,
    "jac_size": 2_048,
    "jac_steps": 50,
    "n_ema": 40_000_000,
    "n_km": 1_000_000,
    "km_dim": 32,
    "km_k": 64,
  },
}

# ---------------------------------------------------------------------------
# 1. Black-Scholes option pricing (float64)
# ---------------------------------------------------------------------------


def _cnd(x):
  # Abramowitz & Stegun 7.1.26 polynomial approximation to standard normal CDF
  a1 = 0.319381530
  a2 = -0.356563782
  a3 = 1.781477937
  a4 = -1.821255978
  a5 = 1.330274429
  inv_sqrt_2pi = 0.3989422804014327
  ax = np.abs(x)
  k = 1.0 / (1.0 + 0.2316419 * ax)
  poly = k * (a1 + k * (a2 + k * (a3 + k * (a4 + k * a5))))
  w = 1.0 - inv_sqrt_2pi * np.exp(-0.5 * ax * ax) * poly
  return np.where(x < 0.0, 1.0 - w, w)


@par.jit
def black_scholes_numpy(price, strike, t, rate, vol):
  sqrt_t = np.sqrt(t)
  vol_sqrt_t = vol * sqrt_t
  d1 = (np.log(price / strike) + (rate + 0.5 * vol * vol) * t) / vol_sqrt_t
  d2 = d1 - vol_sqrt_t
  return price * _cnd(d1) - strike * np.exp(-rate * t) * _cnd(d2)


@par.jit
def black_scholes_comp(price, strike, t, rate, vol):
  return np.array(
    [
      p * _cnd((np.log(p / k) + (rate + 0.5 * v * v) * ti) / (v * np.sqrt(ti)))
      - k * np.exp(-rate * ti) * _cnd((np.log(p / k) + (rate + 0.5 * v * v) * ti) / (v * np.sqrt(ti)) - v * np.sqrt(ti))
      for p, k, ti, v in zip(price, strike, t, vol)
    ]
  )


def _bs_one(p, k, ti, rate, v):
  st = math.sqrt(ti)
  vst = v * st
  d1 = (math.log(p / k) + (rate + 0.5 * v * v) * ti) / vst
  d2 = d1 - vst
  return p * _cnd(d1) - k * math.exp(-rate * ti) * _cnd(d2)


@par.jit
def black_scholes_par(price, strike, t, rate, vol):
  return par.map(lambda p, k, ti, v: _bs_one(p, k, ti, rate, v), price, strike, t, vol)


@par.jit
def black_scholes_loop(price, strike, t, rate, vol):
  n = len(price)
  out = np.empty(n, dtype=np.float64)
  for i in range(n):
    out[i] = _bs_one(price[i], strike[i], t[i], rate, vol[i])
  return out


# ---------------------------------------------------------------------------
# 2. Mandelbrot set (float64)
# ---------------------------------------------------------------------------


def _mandel_escape(cr, ci, max_iter):
  zr = 0.0
  zi = 0.0
  it = 0
  while it < max_iter and zr * zr + zi * zi <= 4.0:
    zr_new = zr * zr - zi * zi + cr
    zi = 2.0 * zr * zi + ci
    zr = zr_new
    it += 1
  return it


@par.jit
def mandelbrot_par(xs, ys, max_iter):
  return par.allpairs(lambda y, x: _mandel_escape(x, y, max_iter), ys, xs)


@par.jit
def mandelbrot_comp(xs, ys, max_iter):
  return np.array([[_mandel_escape(x, y, max_iter) for x in xs] for y in ys])


@par.jit
def mandelbrot_loop(xs, ys, max_iter):
  h, w = len(ys), len(xs)
  out = np.empty((h, w), dtype=np.int64)
  for i in range(h):
    cy = ys[i]
    for j in range(w):
      out[i, j] = _mandel_escape(xs[j], cy, max_iter)
  return out


# ---------------------------------------------------------------------------
# 3. Direct N-body gravitational force (3D float32)
# ---------------------------------------------------------------------------


@par.jit
def nbody_numpy(pos, mass, eps2):
  delta = pos[None, :, :] - pos[:, None, :]
  r2 = np.sum(delta * delta, axis=2) + eps2
  inv_r3 = mass[None, :] / (r2 * np.sqrt(r2))
  return np.sum(delta * inv_r3[:, :, None], axis=1)


@par.jit
def nbody_par(pos, mass, eps2):
  n = len(pos)
  out = np.empty((n, 3), dtype=np.float32)

  def _body(i):
    xi, yi, zi = pos[i, 0], pos[i, 1], pos[i, 2]
    fx = np.float32(0.0)
    fy = np.float32(0.0)
    fz = np.float32(0.0)
    for j in range(n):
      dx = pos[j, 0] - xi
      dy = pos[j, 1] - yi
      dz = pos[j, 2] - zi
      r2 = dx * dx + dy * dy + dz * dz + eps2
      s = mass[j] / (r2 * np.sqrt(r2))
      fx += dx * s
      fy += dy * s
      fz += dz * s
    out[i, 0] = fx
    out[i, 1] = fy
    out[i, 2] = fz

  par.parfor(_body, n)
  return out


@par.jit
def nbody_comp(pos, mass, eps2):
  def _force_i(pi):
    d = pos - pi[None, :]
    r2 = np.sum(d * d, axis=1) + eps2
    inv_r3 = mass / (r2 * np.sqrt(r2))
    return np.sum(d * inv_r3[:, None], axis=0)

  return np.array([_force_i(pi) for pi in pos])


@par.jit
def nbody_loop(pos, mass, eps2):
  n = len(pos)
  out = np.empty((n, 3), dtype=np.float32)
  for i in range(n):
    xi, yi, zi = pos[i, 0], pos[i, 1], pos[i, 2]
    fx = np.float32(0.0)
    fy = np.float32(0.0)
    fz = np.float32(0.0)
    for j in range(n):
      dx = pos[j, 0] - xi
      dy = pos[j, 1] - yi
      dz = pos[j, 2] - zi
      r2 = dx * dx + dy * dy + dz * dz + eps2
      s = mass[j] / (r2 * np.sqrt(r2))
      fx += dx * s
      fy += dy * s
      fz += dz * s
    out[i, 0] = fx
    out[i, 1] = fy
    out[i, 2] = fz
  return out


# ---------------------------------------------------------------------------
# 4. 2D 5-point Jacobi heat stencil (float32)
# ---------------------------------------------------------------------------


@par.jit
def jacobi_numpy(grid, steps):
  u = grid.copy()
  nxt = grid.copy()
  quarter = np.float32(0.25)
  for _ in range(steps):
    nxt[1:-1, 1:-1] = quarter * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])
    u, nxt = nxt, u
  return u


@par.jit
def jacobi_par(grid, steps):
  h, w = grid.shape
  u = grid.copy()
  nxt = grid.copy()
  quarter = np.float32(0.25)
  for _ in range(steps):

    def _row(i):
      r = i + 1
      for j in range(1, w - 1):
        nxt[r, j] = quarter * (u[r - 1, j] + u[r + 1, j] + u[r, j - 1] + u[r, j + 1])

    par.parfor(_row, h - 2)
    u, nxt = nxt, u
  return u


@par.jit
def jacobi_comp(grid, steps):
  h, w = grid.shape
  u = grid.copy()
  nxt = grid.copy()
  quarter = np.float32(0.25)
  for _ in range(steps):
    nxt[1:-1, 1:-1] = np.array(
      [
        [quarter * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1]) for j in range(1, w - 1)]
        for i in range(1, h - 1)
      ]
    )
    u, nxt = nxt, u
  return u


@par.jit
def jacobi_loop(grid, steps):
  h, w = grid.shape
  u = grid.copy()
  nxt = grid.copy()
  quarter = np.float32(0.25)
  for _ in range(steps):
    for i in range(1, h - 1):
      for j in range(1, w - 1):
        nxt[i, j] = quarter * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])
    u, nxt = nxt, u
  return u


# ---------------------------------------------------------------------------
# 5. Exponential moving average / 1D IIR filter (chunkwise parallel affine scan)
# ---------------------------------------------------------------------------


@par.jit
def ema_scan(x, alpha):
  n = len(x)
  out = np.empty(n, dtype=np.float32)
  decay = np.float32(1.0) - alpha
  s = np.float32(0.0)
  for t in range(n):
    s = decay * s + alpha * x[t]
    out[t] = s
  return out


@par.jit
def ema_scipy(x, alpha):
  b = np.array([alpha], dtype=np.float32)
  a = np.array([np.float32(1.0), -(np.float32(1.0) - alpha)], dtype=np.float32)
  return psp.signal.lfilter(b, a, x)


# ---------------------------------------------------------------------------
# 6. K-means Lloyd iteration (float32)
# ---------------------------------------------------------------------------


@par.jit
def kmeans_step_numpy(points, centroids):
  k = centroids.shape[0]
  d = centroids.shape[1]
  delta = points[:, None, :] - centroids[None, :, :]
  labels = np.argmin(np.sum(delta * delta, axis=2), axis=1)
  counts = par.scatter_add(k, labels, np.ones(len(points), dtype=np.float32))
  sums = np.empty((k, d), dtype=np.float32)
  for col in range(d):
    sums[:, col] = par.scatter_add(k, labels, points[:, col])
  return sums / np.maximum(counts[:, None], np.float32(1.0))


@par.jit
def kmeans_step_comp(points, centroids):
  k = centroids.shape[0]
  d = centroids.shape[1]
  labels = np.array([np.argmin(np.sum((centroids - p[None, :]) ** 2, axis=1)) for p in points])
  counts = par.scatter_add(k, labels, np.ones(len(points), dtype=np.float32))
  sums = np.empty((k, d), dtype=np.float32)
  for col in range(d):
    sums[:, col] = par.scatter_add(k, labels, points[:, col])
  return sums / np.maximum(counts[:, None], np.float32(1.0))


@par.jit
def kmeans_step_loop(points, centroids):
  n, d = points.shape
  k = centroids.shape[0]
  sums = np.zeros((k, d), dtype=np.float32)
  counts = np.zeros(k, dtype=np.float32)
  for i in range(n):
    best_d = np.float32(1e30)
    best_j = 0
    for j in range(k):
      acc = np.float32(0.0)
      for f in range(d):
        diff = points[i, f] - centroids[j, f]
        acc += diff * diff
      if acc < best_d:
        best_d = acc
        best_j = j
    counts[best_j] += np.float32(1.0)
    for f in range(d):
      sums[best_j, f] += points[i, f]
  out = np.empty((k, d), dtype=np.float32)
  for j in range(k):
    denom = counts[j] if counts[j] > np.float32(1.0) else np.float32(1.0)
    for f in range(d):
      out[j, f] = sums[j, f] / denom
  return out


# ---------------------------------------------------------------------------
# Pure-PyTorch parallel blocked affine scan helper (works on CPU & CUDA)
# ---------------------------------------------------------------------------


def _build_torch_ema_fn(torch_mod, n: int, alpha: float, device: str):
  """Construct a static-graph blocked Toeplitz parallel affine scan in PyTorch.

  Computes ``s[t] = (1 - alpha) * s[t - 1] + alpha * x[t]`` using recursive
  block-Toeplitz contractions (block size 256) so both eager PyTorch and
  ``torch.compile`` execute parallel BLAS/GEMM work on CPU and CUDA without
  any Python loop over ``N``.
  """
  block = 256
  decay = 1.0 - float(alpha)

  def _toeplitz_level(length: int, d_val: float, scale: float):
    b = min(block, length)
    idx = torch_mod.arange(b, device=device, dtype=torch_mod.int64)
    diff = idx[None, :] - idx[:, None]  # diff[j, i] = i - j
    valid = diff >= 0
    safe = diff.clamp(min=0).to(torch_mod.float64)
    mat = torch_mod.where(valid, (d_val**safe) * scale, torch_mod.zeros_like(safe)).to(torch_mod.float32)
    pows = (d_val ** (idx.to(torch_mod.float64) + 1.0)).to(torch_mod.float32)
    return b, mat, pows

  levels: list[tuple[int, int, int, Any, Any]] = []
  cur_len = n
  cur_d = decay
  cur_scale = float(alpha)
  while True:
    b, mat, pows = _toeplitz_level(cur_len, cur_d, cur_scale)
    pad = (-cur_len) % b
    n_blocks = (cur_len + pad) // b
    levels.append((cur_len, b, pad, mat, pows))
    if n_blocks <= 1:
      break
    cur_len = n_blocks
    cur_d = cur_d**b
    cur_scale = 1.0

  def _scan_level(vec, level_idx: int):
    orig_len, b, pad, mat, pows = levels[level_idx]
    if pad:
      vec = torch_mod.nn.functional.pad(vec, (0, pad))
    blocks = vec.reshape(-1, b)
    local = blocks @ mat
    if level_idx + 1 >= len(levels):
      return local.reshape(-1)[:orig_len]
    block_ends = local[:, -1]
    scanned_ends = _scan_level(block_ends, level_idx + 1)
    carry = torch_mod.zeros_like(scanned_ends)
    carry[1:] = scanned_ends[:-1]
    out = local + carry[:, None] * pows[None, :]
    return out.reshape(-1)[:orig_len]

  def _ema(x):
    return _scan_level(x, 0)

  return _ema


# ---------------------------------------------------------------------------
# Unified CPU & CUDA benchmark runner
# ---------------------------------------------------------------------------


def _bench(fn, repeats: int = 11, warmup: int = 2, *, check=None) -> dict:
  return time_callable(fn, repeats=repeats, warmup=warmup, check=check)


def _bench_gpu(fn, repeats: int = 11, warmup: int = 3, *, sync, check=None) -> dict:
  return time_callable(fn, repeats=repeats, warmup=warmup, sync=sync, check=check)


def _run_suite(*, device: str = "cpu", threads: int = 24, repeats: int = 5, scale: str = "default") -> dict:
  from benchmarks.harness import parakeet_only_mode

  parakeet_only = parakeet_only_mode()
  cfg = make_scale_config(scale, SCALE_CONFIGS)
  cuda = device == "cuda"
  parakeet_backend = "cuda" if cuda else "multicore"
  rng = np.random.default_rng(42)
  workloads: dict[str, dict] = {}

  if cuda:
    import cupy as cp

    par.config.device_fallback = "error"
    par.config.device_threshold = 1
    par.config.tensor_cores = True
    pk_sync = cp.cuda.Stream.null.synchronize
    machine = str(cp.cuda.runtime.getDeviceProperties(0)["name"].decode("utf-8", errors="replace"))
  else:
    pk_sync = None
    machine = f"{platform.machine()} / {platform.system()} ({os.cpu_count()} cores)"

  def _try_arm(arms: dict, name: str, fn, *, sync=None, check=None, arm_repeats: int | None = None, warmup: int = 2):
    if parakeet_only and not name.lower().startswith("parakeet"):
      return
    try:
      arms[name] = time_callable(
        fn,
        repeats=arm_repeats if arm_repeats is not None else repeats,
        warmup=warmup,
        sync=sync,
        check=check,
      )
    except Exception as exc:  # noqa: BLE001
      arms[name] = {"error": f"{type(exc).__name__}: {exc}"}
      print(f"  [error {name}: {type(exc).__name__}: {exc}]", flush=True)

  def _stage_pk(arr):
    return par.to_device(arr, backend="cuda") if cuda else arr

  numba = None
  if not cuda and not parakeet_only:
    try:
      import numba as _numba

      _numba.set_num_threads(threads)
      numba = _numba
    except ImportError:
      pass

  torch = None
  torch_sync = None
  if not parakeet_only:
    try:
      import torch as _torch

      if not cuda:
        _torch.set_num_threads(threads)
        torch = _torch
      elif _torch.cuda.is_available():
        torch = _torch
        torch_sync = _torch.cuda.synchronize
    except ImportError:
      pass

  jax = None
  jnp = None
  jax_dev = None
  if not parakeet_only:
    try:
      import jax as _jax
      import jax.numpy as _jnp

      _jax.config.update("jax_enable_x64", True)
      platform_name = "gpu" if cuda else "cpu"
      devs = [d for d in _jax.devices() if d.platform == platform_name]
      if devs:
        jax, jnp, jax_dev = _jax, _jnp, devs[0]
    except Exception:  # noqa: BLE001
      pass

  def _to_host_torch(t):
    return t.detach().cpu().numpy()

  def _compile_torch(fn):
    torch.compiler.reset()
    return torch.compile(fn)

  # -------------------------------------------------------------------------
  # 1. Black-Scholes (float64)
  # -------------------------------------------------------------------------
  n_bs = cfg["n_bs"]
  price = rng.uniform(50.0, 150.0, size=n_bs)
  strike = rng.uniform(50.0, 150.0, size=n_bs)
  t_exp = rng.uniform(0.1, 3.0, size=n_bs)
  vol = rng.uniform(0.1, 0.5, size=n_bs)
  rate = 0.05

  def _np_bs():
    st = np.sqrt(t_exp)
    vst = vol * st
    d1 = (np.log(price / strike) + (rate + 0.5 * vol * vol) * t_exp) / vst
    d2 = d1 - vst
    return price * _cnd(d1) - strike * np.exp(-rate * t_exp) * _cnd(d2)

  ref_bs = _np_bs()
  _chk_bs_exact = lambda out: np.testing.assert_allclose(np.asarray(out), ref_bs, rtol=1e-10, atol=1e-12)  # noqa: E731
  _chk_bs_erf = lambda out: np.testing.assert_allclose(np.asarray(out), ref_bs, rtol=1e-3, atol=5e-5)  # noqa: E731

  d_price, d_strike, d_t, d_vol = (_stage_pk(a) for a in (price, strike, t_exp, vol))
  bs_arms: dict[str, dict] = {}
  with par.options(backend=parakeet_backend, num_threads=threads):
    for label, fn in (
      ("Parakeet (NumPy)", black_scholes_numpy),
      ("Parakeet (comprehension)", black_scholes_comp),
      ("Parakeet (par.map)", black_scholes_par),
    ):
      _try_arm(
        bs_arms,
        label,
        lambda f=fn: f(d_price, d_strike, d_t, rate, d_vol),
        sync=pk_sync,
        check=_chk_bs_exact,
      )
    if not cuda:
      _try_arm(
        bs_arms,
        "Parakeet (loop, 1T)",
        lambda: black_scholes_loop(price, strike, t_exp, rate, vol),
        arm_repeats=max(3, repeats // 2),
        warmup=1,
        check=_chk_bs_exact,
      )
      _try_arm(bs_arms, "NumPy (broadcast)", _np_bs)
  if numba is not None:

    @numba.njit(inline="always")
    def _nb_cnd(x):
      ax = abs(x)
      k = 1.0 / (1.0 + 0.2316419 * ax)
      poly = k * (0.319381530 + k * (-0.356563782 + k * (1.781477937 + k * (-1.821255978 + k * 1.330274429))))
      w = 1.0 - 0.3989422804014327 * math.exp(-0.5 * ax * ax) * poly
      return 1.0 - w if x < 0.0 else w

    @numba.njit(parallel=True)
    def _nb_bs_par(p, k, t_, r, v):
      out = np.empty(len(p), dtype=np.float64)
      for i in numba.prange(len(p)):
        st = math.sqrt(t_[i])
        vst = v[i] * st
        d1 = (math.log(p[i] / k[i]) + (r + 0.5 * v[i] * v[i]) * t_[i]) / vst
        d2 = d1 - vst
        out[i] = p[i] * _nb_cnd(d1) - k[i] * math.exp(-r * t_[i]) * _nb_cnd(d2)
      return out

    @numba.njit
    def _nb_bs_1t(p, k, t_, r, v):
      out = np.empty(len(p), dtype=np.float64)
      for i in range(len(p)):
        st = math.sqrt(t_[i])
        vst = v[i] * st
        d1 = (math.log(p[i] / k[i]) + (r + 0.5 * v[i] * v[i]) * t_[i]) / vst
        d2 = d1 - vst
        out[i] = p[i] * _nb_cnd(d1) - k[i] * math.exp(-r * t_[i]) * _nb_cnd(d2)
      return out

    _try_arm(bs_arms, "Numba (parallel)", lambda: _nb_bs_par(price, strike, t_exp, rate, vol), check=_chk_bs_exact)
    _try_arm(
      bs_arms,
      "Numba (1T)",
      lambda: _nb_bs_1t(price, strike, t_exp, rate, vol),
      arm_repeats=max(3, repeats // 2),
      warmup=1,
      check=_chk_bs_exact,
    )
  if torch is not None:
    tp, tk, tt, tv = (torch.as_tensor(a, device=device) for a in (price, strike, t_exp, vol))

    def _tc_bs(p, k, ti, v):
      sr = torch.sqrt(ti)
      d1 = (torch.log(p / k) + (rate + 0.5 * v * v) * ti) / (v * sr)
      d2 = d1 - v * sr
      inv_s2 = 0.7071067811865475
      c1 = 0.5 * (1.0 + torch.erf(d1 * inv_s2))
      c2 = 0.5 * (1.0 + torch.erf(d2 * inv_s2))
      return p * c1 - k * torch.exp(-rate * ti) * c2

    _try_arm(
      bs_arms,
      "PyTorch (eager)",
      lambda: _tc_bs(tp, tk, tt, tv),
      sync=torch_sync,
      check=lambda out: _chk_bs_erf(_to_host_torch(out)),
    )
    _tc_bs_c = _compile_torch(_tc_bs)
    _try_arm(
      bs_arms,
      "PyTorch (torch.compile)",
      lambda: _tc_bs_c(tp, tk, tt, tv),
      sync=torch_sync,
      check=lambda out: _chk_bs_erf(_to_host_torch(out)),
    )
  if jax is not None:
    jp, jk, jt, jv = (jax.device_put(a, jax_dev) for a in (price, strike, t_exp, vol))

    @jax.jit
    def _jx_bs(p, k, ti, v):
      sr = jnp.sqrt(ti)
      d1 = (jnp.log(p / k) + (rate + 0.5 * v * v) * ti) / (v * sr)
      d2 = d1 - v * sr
      inv_s2 = 0.7071067811865475
      c1 = 0.5 * (1.0 + jax.lax.erf(d1 * inv_s2))
      c2 = 0.5 * (1.0 + jax.lax.erf(d2 * inv_s2))
      return p * c1 - k * jnp.exp(-rate * ti) * c2

    _try_arm(bs_arms, "JAX (jit)", lambda: _jx_bs(jp, jk, jt, jv).block_until_ready(), check=_chk_bs_erf)
  workloads["black_scholes_2m"] = {
    "label": f"Black-Scholes Option Pricing ({n_bs:,} float64)",
    "arms": bs_arms,
  }

  # -------------------------------------------------------------------------
  # 2. Mandelbrot (float64)
  # -------------------------------------------------------------------------
  mb_size = cfg["mb_size"]
  max_iter = cfg["mb_iters"]
  xs = np.linspace(-2.0, 1.0, mb_size, dtype=np.float64)
  ys = np.linspace(-1.2, 1.2, mb_size, dtype=np.float64)

  def _np_mandel():
    c = xs[None, :] + 1j * ys[:, None]
    z = np.zeros_like(c)
    out = np.zeros(c.shape, dtype=np.int64)
    for _ in range(max_iter):
      active = (z.real * z.real + z.imag * z.imag) <= 4.0
      out += active
      z = np.where(active, z * z + c, z)
    return out

  with par.options(backend="multicore", num_threads=threads):
    ref_mb = mandelbrot_par(xs, ys, max_iter)

  def _chk_mb(out):
    arr = np.asarray(out)
    assert arr.shape == ref_mb.shape, f"Mandelbrot shape mismatch {arr.shape} vs {ref_mb.shape}"
    diff = np.abs(arr.astype(np.int64) - ref_mb.astype(np.int64))
    max_diff = int(diff.max())
    n_bad = int(np.count_nonzero(diff))
    # Float32 FMA rounding (e.g. Triton vs scalar CUDA) can flip at most 1 iteration on escape-boundary pixels.
    assert max_diff <= 1 and n_bad <= max(4, arr.size // 100_000), (
      f"Mandelbrot mismatch: {n_bad}/{arr.size} pixels differ (max_diff={max_diff})"
    )

  d_xs, d_ys = _stage_pk(xs), _stage_pk(ys)
  mb_arms: dict[str, dict] = {}
  with par.options(backend=parakeet_backend, num_threads=threads):
    for label, fn in (
      ("Parakeet (par.allpairs)", mandelbrot_par),
      ("Parakeet (comprehension)", mandelbrot_comp),
    ):
      _try_arm(mb_arms, label, lambda f=fn: f(d_xs, d_ys, max_iter), sync=pk_sync, check=_chk_mb)
    if not cuda:
      _try_arm(
        mb_arms,
        "Parakeet (loop, 1T)",
        lambda: mandelbrot_loop(xs, ys, max_iter),
        arm_repeats=max(3, repeats // 2),
        warmup=1,
        check=_chk_mb,
      )
      if mb_size <= 2048:
        _try_arm(mb_arms, "NumPy (vectorized)", _np_mandel, arm_repeats=max(3, repeats // 3), warmup=1, check=_chk_mb)
      else:
        _try_arm(mb_arms, "NumPy (vectorized)", _np_mandel, arm_repeats=1, warmup=0, check=_chk_mb)
  if numba is not None:

    @numba.njit(parallel=True)
    def _nb_mandel_par(xs_, ys_, mi):
      h, w = len(ys_), len(xs_)
      out = np.empty((h, w), dtype=np.int64)
      for i in numba.prange(h):
        ci = ys_[i]
        for j in range(w):
          cr = xs_[j]
          zr = 0.0
          zi = 0.0
          it = 0
          while it < mi and zr * zr + zi * zi <= 4.0:
            zr_new = zr * zr - zi * zi + cr
            zi = 2.0 * zr * zi + ci
            zr = zr_new
            it += 1
          out[i, j] = it
      return out

    @numba.njit
    def _nb_mandel_1t(xs_, ys_, mi):
      h, w = len(ys_), len(xs_)
      out = np.empty((h, w), dtype=np.int64)
      for i in range(h):
        ci = ys_[i]
        for j in range(w):
          cr = xs_[j]
          zr = 0.0
          zi = 0.0
          it = 0
          while it < mi and zr * zr + zi * zi <= 4.0:
            zr_new = zr * zr - zi * zi + cr
            zi = 2.0 * zr * zi + ci
            zr = zr_new
            it += 1
          out[i, j] = it
      return out

    _try_arm(mb_arms, "Numba (parallel)", lambda: _nb_mandel_par(xs, ys, max_iter), check=_chk_mb)
    _try_arm(
      mb_arms,
      "Numba (1T)",
      lambda: _nb_mandel_1t(xs, ys, max_iter),
      arm_repeats=max(3, repeats // 2),
      warmup=1,
      check=_chk_mb,
    )
  if torch is not None:
    txs, tys = torch.as_tensor(xs, device=device), torch.as_tensor(ys, device=device)

    def _tc_mb_step(zr, zi, cnt, cr, ci):
      active = (zr * zr + zi * zi) <= 4.0
      cnt = cnt + active.to(torch.int64)
      nr = zr * zr - zi * zi + cr
      ni = 2.0 * zr * zi + ci
      return torch.where(active, nr, zr), torch.where(active, ni, zi), cnt

    def _tc_mb_run(x, y, step_fn):
      cr = x[None, :]
      ci = y[:, None]
      zr = torch.zeros((y.shape[0], x.shape[0]), dtype=torch.float64, device=x.device)
      zi = torch.zeros_like(zr)
      cnt = torch.zeros((y.shape[0], x.shape[0]), dtype=torch.int64, device=x.device)
      for _ in range(max_iter):
        zr, zi, cnt = step_fn(zr, zi, cnt, cr, ci)
      return cnt

    mb_torch_reps = max(3, repeats // 3) if (not cuda and mb_size >= 2048) else repeats
    _try_arm(
      mb_arms,
      "PyTorch (eager)",
      lambda: _tc_mb_run(txs, tys, _tc_mb_step),
      sync=torch_sync,
      arm_repeats=mb_torch_reps,
      warmup=1,
      check=lambda out: _chk_mb(_to_host_torch(out)),
    )
    _tc_mb_step_c = _compile_torch(_tc_mb_step)
    _try_arm(
      mb_arms,
      "PyTorch (torch.compile)",
      lambda: _tc_mb_run(txs, tys, _tc_mb_step_c),
      sync=torch_sync,
      arm_repeats=mb_torch_reps,
      warmup=1,
      check=lambda out: _chk_mb(_to_host_torch(out)),
    )
  if jax is not None:
    jxs, jys = jax.device_put(xs, jax_dev), jax.device_put(ys, jax_dev)

    @jax.jit
    def _jx_mb(x, y):
      cr = x[None, :]
      ci = y[:, None]
      zr = jnp.zeros((y.shape[0], x.shape[0]), dtype=jnp.float64)
      zi = jnp.zeros_like(zr)
      cnt = jnp.zeros((y.shape[0], x.shape[0]), dtype=jnp.int64)

      def _body(_i, state):
        r, im, c = state
        active = (r * r + im * im) <= 4.0
        nr = jnp.where(active, r * r - im * im + cr, r)
        ni = jnp.where(active, 2.0 * r * im + ci, im)
        return (nr, ni, c + active.astype(jnp.int64))

      _, _, out = jax.lax.fori_loop(0, max_iter, _body, (zr, zi, cnt))
      return out

    _try_arm(mb_arms, "JAX (jit)", lambda: _jx_mb(jxs, jys).block_until_ready(), check=_chk_mb)
  workloads["mandelbrot_1024"] = {
    "label": f"Mandelbrot Set ({mb_size:,} × {mb_size:,}, {max_iter} iters)",
    "arms": mb_arms,
  }

  # -------------------------------------------------------------------------
  # 3. Direct N-body gravitational force (3D float32)
  # -------------------------------------------------------------------------
  n_nb = cfg["n_nbody"]
  pos = rng.standard_normal((n_nb, 3)).astype(np.float32)
  mass = rng.uniform(0.5, 2.0, size=n_nb).astype(np.float32)
  eps2 = np.float32(1e-2)

  def _np_nbody():
    if n_nb <= 4096:
      d = pos[None, :, :] - pos[:, None, :]
      r2 = np.sum(d * d, axis=2) + eps2
      inv_r3 = mass[None, :] / (r2 * np.sqrt(r2))
      return np.sum(d * inv_r3[:, :, None], axis=1)
    # Row-chunked broadcast keeps temporary footprint bounded on large suite sizes.
    out = np.empty_like(pos)
    step = 512
    for lo in range(0, n_nb, step):
      hi = min(n_nb, lo + step)
      d = pos[None, :, :] - pos[lo:hi, None, :]
      r2 = np.sum(d * d, axis=2) + eps2
      inv_r3 = mass[None, :] / (r2 * np.sqrt(r2))
      out[lo:hi] = np.sum(d * inv_r3[:, :, None], axis=1)
    return out

  with par.options(backend="multicore", num_threads=threads):
    ref_nb = nbody_par(pos, mass, eps2)
  _chk_nb = lambda out: np.testing.assert_allclose(np.asarray(out), ref_nb, rtol=1e-3, atol=1e-3)  # noqa: E731

  d_pos, d_mass = _stage_pk(pos), _stage_pk(mass)
  nb_arms: dict[str, dict] = {}
  with par.options(backend=parakeet_backend, num_threads=threads):
    for label, fn in (
      ("Parakeet (par.parfor)", nbody_par),
      ("Parakeet (NumPy)", nbody_numpy),
      ("Parakeet (comprehension)", nbody_comp),
    ):
      _try_arm(nb_arms, label, lambda f=fn: f(d_pos, d_mass, eps2), sync=pk_sync, check=_chk_nb)
    if not cuda:
      _try_arm(
        nb_arms,
        "Parakeet (loop, 1T)",
        lambda: nbody_loop(pos, mass, eps2),
        arm_repeats=max(3, repeats // 2),
        warmup=1,
        check=_chk_nb,
      )
      _try_arm(nb_arms, "NumPy (broadcast)", _np_nbody, arm_repeats=max(3, repeats // 3), warmup=1, check=_chk_nb)
  if numba is not None:

    @numba.njit(parallel=True)
    def _nb_nbody(p, m, e2):
      n = len(p)
      out = np.empty((n, 3), dtype=np.float32)
      for i in numba.prange(n):
        xi, yi, zi = p[i, 0], p[i, 1], p[i, 2]
        fx = np.float32(0.0)
        fy = np.float32(0.0)
        fz = np.float32(0.0)
        for j in range(n):
          dx = p[j, 0] - xi
          dy = p[j, 1] - yi
          dz = p[j, 2] - zi
          r2 = dx * dx + dy * dy + dz * dz + e2
          s = m[j] / (r2 * math.sqrt(r2))
          fx += dx * s
          fy += dy * s
          fz += dz * s
        out[i, 0] = fx
        out[i, 1] = fy
        out[i, 2] = fz
      return out

    _try_arm(nb_arms, "Numba (parallel)", lambda: _nb_nbody(pos, mass, eps2), check=_chk_nb)
  if torch is not None:
    tpos, tmass = torch.as_tensor(pos, device=device), torch.as_tensor(mass, device=device)
    eps2_f = float(eps2)
    nb_chunk = 512 if n_nb > 4096 else n_nb

    def _tc_nb(p, m):
      if p.shape[0] <= nb_chunk:
        d = p[None, :, :] - p[:, None, :]
        r2 = (d * d).sum(dim=2) + eps2_f
        inv_r3 = m[None, :] / (r2 * torch.sqrt(r2))
        return (d * inv_r3[:, :, None]).sum(dim=1)
      parts = []
      for lo in range(0, p.shape[0], nb_chunk):
        hi = min(p.shape[0], lo + nb_chunk)
        d = p[None, :, :] - p[lo:hi, None, :]
        r2 = (d * d).sum(dim=2) + eps2_f
        inv_r3 = m[None, :] / (r2 * torch.sqrt(r2))
        parts.append((d * inv_r3[:, :, None]).sum(dim=1))
      return torch.cat(parts, dim=0)

    nb_torch_reps = max(3, repeats // 2) if not cuda else repeats
    _try_arm(
      nb_arms,
      "PyTorch (eager)",
      lambda: _tc_nb(tpos, tmass),
      sync=torch_sync,
      arm_repeats=nb_torch_reps,
      warmup=1,
      check=lambda out: _chk_nb(_to_host_torch(out)),
    )
    _tc_nb_c = _compile_torch(_tc_nb)
    _try_arm(
      nb_arms,
      "PyTorch (torch.compile)",
      lambda: _tc_nb_c(tpos, tmass),
      sync=torch_sync,
      arm_repeats=nb_torch_reps,
      warmup=1,
      check=lambda out: _chk_nb(_to_host_torch(out)),
    )
  if jax is not None:
    jpos, jmass = jax.device_put(pos, jax_dev), jax.device_put(mass, jax_dev)
    jeps2 = jnp.float32(eps2)

    if n_nb <= 4096:

      @jax.jit
      def _jx_nb(p, m):
        d = p[None, :, :] - p[:, None, :]
        r2 = jnp.sum(d * d, axis=2) + jeps2
        inv_r3 = m[None, :] / (r2 * jnp.sqrt(r2))
        return jnp.sum(d * inv_r3[:, :, None], axis=1)
    else:

      @jax.jit
      def _jx_nb(p, m):
        # Blocked query rows keep temporary footprint bounded at suite scale.
        blocks = p.reshape(-1, 512, 3)

        def _blk(pi):
          d = p[None, :, :] - pi[:, None, :]
          r2 = jnp.sum(d * d, axis=2) + jeps2
          inv_r3 = m[None, :] / (r2 * jnp.sqrt(r2))
          return jnp.sum(d * inv_r3[:, :, None], axis=1)

        return jax.lax.map(_blk, blocks).reshape(-1, 3)

    _try_arm(nb_arms, "JAX (jit)", lambda: _jx_nb(jpos, jmass).block_until_ready(), check=_chk_nb)
  pairs_m = (n_nb * n_nb) / 1e6
  workloads["nbody_4096"] = {
    "label": f"Direct N-Body Force ({n_nb:,} Bodies, {pairs_m:.1f}M Pairs)",
    "arms": nb_arms,
  }

  # -------------------------------------------------------------------------
  # 4. 2D 5-point Jacobi stencil (float32)
  # -------------------------------------------------------------------------
  jac_size = cfg["jac_size"]
  j_steps = cfg["jac_steps"]
  grid = rng.standard_normal((jac_size, jac_size)).astype(np.float32)

  def _np_jacobi():
    u = grid.copy()
    nxt = grid.copy()
    for _ in range(j_steps):
      nxt[1:-1, 1:-1] = np.float32(0.25) * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])
      u, nxt = nxt, u
    return u

  ref_jac = _np_jacobi()
  _chk_jac = lambda out: np.testing.assert_allclose(np.asarray(out), ref_jac, rtol=1e-5, atol=1e-5)  # noqa: E731

  d_grid = _stage_pk(grid)
  jac_arms: dict[str, dict] = {}
  with par.options(backend=parakeet_backend, num_threads=threads):
    for label, fn in (
      ("Parakeet (NumPy)", jacobi_numpy),
      ("Parakeet (par.parfor)", jacobi_par),
      ("Parakeet (comprehension)", jacobi_comp),
    ):
      _try_arm(jac_arms, label, lambda f=fn: f(d_grid, j_steps), sync=pk_sync, check=_chk_jac)
    if not cuda:
      _try_arm(
        jac_arms,
        "Parakeet (loop, 1T)",
        lambda: jacobi_loop(grid, j_steps),
        arm_repeats=max(3, repeats // 2),
        warmup=1,
        check=_chk_jac,
      )
      _try_arm(jac_arms, "NumPy (slicing)", _np_jacobi, check=_chk_jac)
  if numba is not None:

    @numba.njit(parallel=True)
    def _nb_jacobi(g, st):
      h, w = g.shape
      u = g.copy()
      nxt = g.copy()
      q = np.float32(0.25)
      for _ in range(st):
        for i in numba.prange(1, h - 1):
          for j in range(1, w - 1):
            nxt[i, j] = q * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])
        u, nxt = nxt, u
      return u

    _try_arm(jac_arms, "Numba (parallel)", lambda: _nb_jacobi(grid, j_steps), check=_chk_jac)
  if torch is not None:
    tg = torch.as_tensor(grid, device=device)

    def _tc_jac_step(cur, nxt):
      nxt[1:-1, 1:-1] = 0.25 * (cur[:-2, 1:-1] + cur[2:, 1:-1] + cur[1:-1, :-2] + cur[1:-1, 2:])
      return nxt

    def _tc_jac_run(g, step_fn):
      cur = g.clone()
      nxt = g.clone()
      for _ in range(j_steps):
        nxt = step_fn(cur, nxt)
        cur, nxt = nxt, cur
      return cur

    _try_arm(
      jac_arms,
      "PyTorch (eager)",
      lambda: _tc_jac_run(tg, _tc_jac_step),
      sync=torch_sync,
      check=lambda out: _chk_jac(_to_host_torch(out)),
    )
    _tc_jac_step_c = _compile_torch(_tc_jac_step)
    _try_arm(
      jac_arms,
      "PyTorch (torch.compile)",
      lambda: _tc_jac_run(tg, _tc_jac_step_c),
      sync=torch_sync,
      check=lambda out: _chk_jac(_to_host_torch(out)),
    )
  if jax is not None:
    jg = jax.device_put(grid, jax_dev)

    @jax.jit
    def _jx_jac(g):
      def _step(_i, cur):
        mid = jnp.float32(0.25) * (cur[:-2, 1:-1] + cur[2:, 1:-1] + cur[1:-1, :-2] + cur[1:-1, 2:])
        return cur.at[1:-1, 1:-1].set(mid)

      return jax.lax.fori_loop(0, j_steps, _step, g)

    _try_arm(jac_arms, "JAX (jit)", lambda: _jx_jac(jg).block_until_ready(), check=_chk_jac)
  workloads["jacobi_2d_1024"] = {
    "label": f"2D 5-Point Jacobi Stencil ({jac_size:,} × {jac_size:,}, {j_steps} steps)",
    "arms": jac_arms,
  }

  # -------------------------------------------------------------------------
  # 5. Exponential moving average scan (float32)
  # -------------------------------------------------------------------------
  n_ema = cfg["n_ema"]
  x_ema = rng.standard_normal(n_ema).astype(np.float32)
  alpha = np.float32(0.05)

  with par.options(backend="multicore", num_threads=threads):
    ref_ema = ema_scan(x_ema, alpha)
  _chk_ema = lambda out: np.testing.assert_allclose(np.asarray(out), ref_ema, rtol=1e-4, atol=1e-4)  # noqa: E731

  d_ema = _stage_pk(x_ema)
  ema_arms: dict[str, dict] = {}
  with par.options(backend=parakeet_backend, num_threads=threads):
    _try_arm(ema_arms, "Parakeet (par.scan)", lambda: ema_scan(d_ema, alpha), sync=pk_sync, check=_chk_ema)
    _try_arm(ema_arms, "Parakeet (SciPy lfilter)", lambda: ema_scipy(d_ema, alpha), sync=pk_sync, check=_chk_ema)
  if not cuda:
    with par.options(backend="c"):
      _try_arm(ema_arms, "Parakeet (1T)", lambda: ema_scan(x_ema, alpha), check=_chk_ema)
    try:
      from scipy.signal import lfilter

      b_f32 = np.array([alpha], dtype=np.float32)
      a_f32 = np.array([np.float32(1.0), -(np.float32(1.0) - alpha)], dtype=np.float32)
      _try_arm(ema_arms, "SciPy (lfilter)", lambda: lfilter(b_f32, a_f32, x_ema), check=_chk_ema)
    except ImportError:
      pass
  if numba is not None:

    @numba.njit
    def _nb_ema_1t(x_, a):
      n = len(x_)
      out = np.empty(n, dtype=np.float32)
      decay = np.float32(1.0) - a
      s = np.float32(0.0)
      for t in range(n):
        s = decay * s + a * x_[t]
        out[t] = s
      return out

    @numba.njit(parallel=True)
    def _nb_ema_par(x_, a, nchunks):
      n = len(x_)
      out = np.empty(n, dtype=np.float32)
      decay = np.float32(1.0) - a
      chunk = (n + nchunks - 1) // nchunks
      chunk_end = np.zeros(nchunks, dtype=np.float32)
      chunk_pow = np.ones(nchunks, dtype=np.float32)
      for c in numba.prange(nchunks):
        lo = c * chunk
        hi = min(n, lo + chunk)
        s = np.float32(0.0)
        pw = np.float32(1.0)
        for t in range(lo, hi):
          s = decay * s + a * x_[t]
          out[t] = s
          pw *= decay
        chunk_end[c] = s
        chunk_pow[c] = pw
      carry = np.zeros(nchunks, dtype=np.float32)
      for c in range(1, nchunks):
        carry[c] = chunk_pow[c - 1] * carry[c - 1] + chunk_end[c - 1]
      for c in numba.prange(1, nchunks):
        lo = c * chunk
        hi = min(n, lo + chunk)
        p = carry[c] * decay
        for t in range(lo, hi):
          out[t] += p
          p *= decay
      return out

    _try_arm(ema_arms, "Numba (1T)", lambda: _nb_ema_1t(x_ema, alpha), check=_chk_ema)
    _try_arm(ema_arms, "Numba (parallel)", lambda: _nb_ema_par(x_ema, alpha, max(2, threads)), check=_chk_ema)
  if torch is not None:
    tx_ema = torch.as_tensor(x_ema, device=device)
    _tc_ema = _build_torch_ema_fn(torch, n_ema, float(alpha), device)
    _try_arm(
      ema_arms,
      "PyTorch (parallel scan)",
      lambda: _tc_ema(tx_ema),
      sync=torch_sync,
      check=lambda out: _chk_ema(_to_host_torch(out)),
    )
    _tc_ema_c = _compile_torch(_tc_ema)
    _try_arm(
      ema_arms,
      "PyTorch (torch.compile)",
      lambda: _tc_ema_c(tx_ema),
      sync=torch_sync,
      check=lambda out: _chk_ema(_to_host_torch(out)),
    )
  if jax is not None:
    jsig = jax.device_put(x_ema, jax_dev)
    ja = jnp.float32(alpha)

    @jax.jit
    def _jx_ema(x):
      a_arr = jnp.full_like(x, jnp.float32(1.0) - ja)
      b_arr = ja * x

      def _comb(left, right):
        a1, b1 = left
        a2, b2 = right
        return (a2 * a1, a2 * b1 + b2)

      _, out = jax.lax.associative_scan(_comb, (a_arr, b_arr))
      return out

    _try_arm(ema_arms, "JAX (associative_scan)", lambda: _jx_ema(jsig).block_until_ready(), check=_chk_ema)
  workloads["ema_scan_10m"] = {
    "label": f"Exponential Moving Average Scan ({n_ema:,} float32)",
    "arms": ema_arms,
  }

  # -------------------------------------------------------------------------
  # 6. K-means Lloyd iteration (float32)
  # -------------------------------------------------------------------------
  n_km, km_dim, km_k = cfg["n_km"], cfg["km_dim"], cfg["km_k"]
  pts = rng.standard_normal((n_km, km_dim)).astype(np.float32)
  cents = pts[:km_k].copy()

  def _np_kmeans():
    d2 = np.sum(pts * pts, axis=1, keepdims=True) + np.sum(cents * cents, axis=1)[None, :] - 2.0 * (pts @ cents.T)
    lbl = np.argmin(d2, axis=1)
    cnt = np.bincount(lbl, minlength=km_k).astype(np.float32)
    out = np.zeros_like(cents)
    np.add.at(out, lbl, pts)
    return out / np.maximum(cnt[:, None], np.float32(1.0))

  ref_km = _np_kmeans()
  _chk_km = lambda out: np.testing.assert_allclose(np.asarray(out), ref_km, rtol=1e-2, atol=1e-2)  # noqa: E731

  d_pts, d_cents = _stage_pk(pts), _stage_pk(cents)
  km_arms: dict[str, dict] = {}
  with par.options(backend=parakeet_backend, num_threads=threads):
    for label, fn in (
      ("Parakeet (NumPy)", kmeans_step_numpy),
      ("Parakeet (comprehension)", kmeans_step_comp),
    ):
      _try_arm(km_arms, label, lambda f=fn: f(d_pts, d_cents), sync=pk_sync, check=_chk_km)
    if not cuda:
      _try_arm(
        km_arms,
        "Parakeet (loop, 1T)",
        lambda: kmeans_step_loop(pts, cents),
        arm_repeats=max(3, repeats // 2),
        warmup=1,
        check=_chk_km,
      )
      _try_arm(km_arms, "NumPy (matmul + add.at)", _np_kmeans, arm_repeats=max(3, repeats // 2), warmup=1)
  if numba is not None:

    @numba.njit(parallel=True)
    def _nb_kmeans(p, c, nchunks):
      n, d = p.shape
      k = c.shape[0]
      loc_sum = np.zeros((nchunks, k, d), dtype=np.float32)
      loc_cnt = np.zeros((nchunks, k), dtype=np.float32)
      chunk = (n + nchunks - 1) // nchunks
      for ch in numba.prange(nchunks):
        lo = ch * chunk
        hi = min(n, lo + chunk)
        for i in range(lo, hi):
          best_d = np.float32(1e30)
          best_j = 0
          for j in range(k):
            acc = np.float32(0.0)
            for f in range(d):
              diff = p[i, f] - c[j, f]
              acc += diff * diff
            if acc < best_d:
              best_d = acc
              best_j = j
          loc_cnt[ch, best_j] += np.float32(1.0)
          for f in range(d):
            loc_sum[ch, best_j, f] += p[i, f]
      out = np.zeros((k, d), dtype=np.float32)
      for j in range(k):
        cnt = np.float32(0.0)
        for ch in range(nchunks):
          cnt += loc_cnt[ch, j]
        inv = np.float32(1.0) / (cnt if cnt > np.float32(1.0) else np.float32(1.0))
        for f in range(d):
          s = np.float32(0.0)
          for ch in range(nchunks):
            s += loc_sum[ch, j, f]
          out[j, f] = s * inv
      return out

    _try_arm(km_arms, "Numba (parallel)", lambda: _nb_kmeans(pts, cents, max(1, threads)), check=_chk_km)
  if torch is not None:
    tpts, tc = torch.as_tensor(pts, device=device), torch.as_tensor(cents, device=device)

    def _tc_km(p, c):
      d2 = torch.cdist(p, c)
      lbl = torch.argmin(d2, dim=1)
      k = c.shape[0]
      sums = torch.zeros_like(c)
      sums.index_add_(0, lbl, p)
      cnt = torch.bincount(lbl, minlength=k).to(p.dtype).clamp(min=1.0)
      return sums / cnt[:, None]

    _try_arm(
      km_arms,
      "PyTorch (cdist + scatter)",
      lambda: _tc_km(tpts, tc),
      sync=torch_sync,
      check=lambda out: _chk_km(_to_host_torch(out)),
    )
    _tc_km_c = _compile_torch(_tc_km)
    _try_arm(
      km_arms,
      "PyTorch (torch.compile)",
      lambda: _tc_km_c(tpts, tc),
      sync=torch_sync,
      check=lambda out: _chk_km(_to_host_torch(out)),
    )
  if jax is not None:
    jpts, jc = jax.device_put(pts, jax_dev), jax.device_put(cents, jax_dev)

    @jax.jit
    def _jx_km(p, c):
      d2 = jnp.sum(p * p, axis=1, keepdims=True) + jnp.sum(c * c, axis=1)[None, :] - 2.0 * (p @ c.T)
      lbl = jnp.argmin(d2, axis=1)
      sums = jnp.zeros_like(c).at[lbl].add(p)
      cnt = jnp.maximum(jnp.zeros((c.shape[0],), dtype=p.dtype).at[lbl].add(1.0), 1.0)
      return sums / cnt[:, None]

    _try_arm(km_arms, "JAX (jit)", lambda: _jx_km(jpts, jc).block_until_ready(), check=_chk_km)
  if not cuda:
    try:
      from sklearn.cluster import KMeans

      def _sk_kmeans():
        km = KMeans(n_clusters=km_k, init=cents, n_init=1, max_iter=1, algorithm="lloyd")
        km.fit(pts)
        return km.cluster_centers_

      _try_arm(
        km_arms,
        "scikit-learn (KMeans, 1 iter)",
        _sk_kmeans,
        arm_repeats=max(3, repeats // 2),
        warmup=1,
        check=_chk_km,
      )
    except ImportError:
      pass
  workloads["kmeans_200k"] = {
    "label": f"K-Means Lloyd Step ({n_km:,} × {km_dim}, K = {km_k})",
    "arms": km_arms,
  }

  return {
    "device": device,
    "scale": scale,
    "machine": machine,
    "threads": threads,
    "python": platform.python_version(),
    "numpy": np.__version__,
    "parakeet": par.__version__,
    "repeats": repeats,
    "workloads": workloads,
  }


def run_all(threads: int = 24, repeats: int = 11, *, scale: str = "default") -> dict:
  """Run all 6 scientific workloads on CPU with matched cross-framework baselines."""
  return _run_suite(device="cpu", threads=threads, repeats=repeats, scale=scale)


def run_gpu(repeats: int = 11, *, scale: str = "default") -> dict:
  """Run all 6 scientific workloads on NVIDIA CUDA GPU at exact CPU-matched shapes and dtypes."""
  return _run_suite(device="cuda", threads=os.cpu_count() or 8, repeats=repeats, scale=scale)


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
  ap.add_argument("--scale", choices=tuple(SCALE_CONFIGS), default="default")
  ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
  ap.add_argument("--repeats", type=int, default=11)
  ap.add_argument("--json", default=None)
  args = ap.parse_args()

  report = (
    run_gpu(repeats=args.repeats, scale=args.scale)
    if args.device == "cuda"
    else run_all(threads=args.threads, repeats=args.repeats, scale=args.scale)
  )
  print(f"\nMachine: {report['machine']} | device={args.device} | scale={args.scale} | Parakeet {report['parakeet']}\n")
  for _key, w in report["workloads"].items():
    print(f"=== {w['label']} ===")
    timings = [(name, st) for name, st in w["arms"].items() if "median_ms" in st]
    for name, st in sorted(timings, key=lambda kv: kv[1]["median_ms"]):
      print(f"  {name:32s}: median={st['median_ms']:8.3f} ms   IQR={st['iqr_ms']:6.3f} ms")
    for name, st in w["arms"].items():
      if "error" in st:
        print(f"  FAILED {name:25s}: {st['error']}")
  if args.json:
    p = pathlib.Path(args.json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote JSON -> {p}")


if __name__ == "__main__":
  main()
