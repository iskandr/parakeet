"""Classic scientific computing & Numba benchmark suite in Parakeet.

Benchmarks six canonical workloads from the Numba / Pythran / Julia literature
in multiple idiomatic Parakeet styles against Numba (1T & parallel), NumPy,
SciPy, PyTorch, and scikit-learn / PyKeOps:

1. Black-Scholes option pricing (transcendental math fusion, N = 2,000,000)
2. Mandelbrot set (data-dependent per-pixel while loop, 1,024 x 1,024)
3. Direct N-body gravitational force (pairwise O(N^2) without N x N matrix, N = 4,096)
4. 2D 5-point Jacobi heat stencil (1,024 x 1,024, 20 iterations)
5. Exponential moving average / 1D IIR filter (Law 4 parallel affine scan, N = 10,000,000)
6. K-means Lloyd iteration (pairwise argmin + centroid scatter, 200,000 x 32, K = 64)

Run::

    python -m benchmarks.scientific_suite --threads 24 --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import platform
import time

import numpy as np

import parakeet as par

# ---------------------------------------------------------------------------
# 1. Black-Scholes option pricing (2,000,000 float64 options)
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


# ---------------------------------------------------------------------------
# 2. Mandelbrot set (1,024 x 1,024, max_iter = 100)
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
# 3. Direct N-body gravitational force (N = 4,096 bodies, 3D float32)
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


# ---------------------------------------------------------------------------
# 4. 2D 5-point Jacobi heat stencil (1,024 x 1,024, 20 steps)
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


# ---------------------------------------------------------------------------
# 5. Exponential moving average / 1D IIR filter (Law 4 parallel affine scan)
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


# ---------------------------------------------------------------------------
# 6. K-means Lloyd iteration (200,000 x 32, K = 64)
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


# ---------------------------------------------------------------------------
# Timing harness & baselines
# ---------------------------------------------------------------------------


def _bench(fn, repeats: int = 11, warmup: int = 2) -> dict:
  for _ in range(warmup):
    fn()
  samples = []
  for _ in range(repeats):
    t0 = time.perf_counter()
    fn()
    samples.append((time.perf_counter() - t0) * 1e3)
  arr = np.asarray(samples, dtype=np.float64)
  q25, med, q75 = np.percentile(arr, [25, 50, 75])
  return {
    "median_ms": round(float(med), 4),
    "iqr_ms": round(float(q75 - q25), 4),
    "samples_ms": [round(float(x), 4) for x in samples],
  }


def run_all(threads: int = 24, repeats: int = 11) -> dict:
  rng = np.random.default_rng(42)
  workloads: dict[str, dict] = {}
  try:
    import numba

    numba.set_num_threads(threads)
    has_numba = True
  except ImportError:
    has_numba = False
  try:
    import torch

    torch.set_num_threads(threads)
    has_torch = True
  except ImportError:
    has_torch = False

  # 1. Black-Scholes (2,000,000 float64)
  n_bs = 2_000_000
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
  with par.options(backend="threads", num_threads=threads):
    np.testing.assert_allclose(black_scholes_numpy(price, strike, t_exp, rate, vol), ref_bs, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(black_scholes_comp(price, strike, t_exp, rate, vol), ref_bs, rtol=1e-10, atol=1e-12)
    bs_arms = {
      "Parakeet (NumPy)": _bench(lambda: black_scholes_numpy(price, strike, t_exp, rate, vol), repeats),
      "Parakeet (comprehension)": _bench(lambda: black_scholes_comp(price, strike, t_exp, rate, vol), repeats),
      "NumPy (broadcast)": _bench(_np_bs, repeats),
    }
  if has_numba:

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

    np.testing.assert_allclose(_nb_bs_par(price, strike, t_exp, rate, vol), ref_bs, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(_nb_bs_1t(price, strike, t_exp, rate, vol), ref_bs, rtol=1e-10, atol=1e-12)
    bs_arms["Numba (parallel)"] = _bench(lambda: _nb_bs_par(price, strike, t_exp, rate, vol), repeats)
    bs_arms["Numba (1T)"] = _bench(lambda: _nb_bs_1t(price, strike, t_exp, rate, vol), repeats)
  if has_torch:
    pt, kt, tt, vt = (torch.from_numpy(a) for a in (price, strike, t_exp, vol))

    def _torch_bs():
      st = torch.sqrt(tt)
      vst = vt * st
      d1 = (torch.log(pt / kt) + (rate + 0.5 * vt * vt) * tt) / vst
      d2 = d1 - vst
      c1 = 0.5 * (1.0 + torch.erf(d1 * 0.7071067811865475))
      c2 = 0.5 * (1.0 + torch.erf(d2 * 0.7071067811865475))
      return (pt * c1 - kt * torch.exp(-rate * tt) * c2).numpy()

    np.testing.assert_allclose(_torch_bs(), ref_bs, rtol=1e-5, atol=1e-5)
    bs_arms["PyTorch (CPU)"] = _bench(_torch_bs, repeats)
  workloads["black_scholes_2m"] = {"label": "Black-Scholes Option Pricing (2,000,000 float64)", "arms": bs_arms}

  # 2. Mandelbrot (1,024 x 1,024, max_iter = 100)
  xs = np.linspace(-2.0, 1.0, 1024, dtype=np.float64)
  ys = np.linspace(-1.2, 1.2, 1024, dtype=np.float64)
  max_iter = 100

  def _np_mandel():
    c = xs[None, :] + 1j * ys[:, None]
    z = np.zeros_like(c)
    out = np.zeros(c.shape, dtype=np.int64)
    for _ in range(max_iter):
      active = (z.real * z.real + z.imag * z.imag) <= 4.0
      out += active
      z = np.where(active, z * z + c, z)
    return out

  ref_mb = _np_mandel()
  with par.options(backend="threads", num_threads=threads):
    np.testing.assert_array_equal(mandelbrot_par(xs, ys, max_iter), ref_mb)
    np.testing.assert_array_equal(mandelbrot_comp(xs, ys, max_iter), ref_mb)
    np.testing.assert_array_equal(mandelbrot_loop(xs, ys, max_iter), ref_mb)
    mb_arms = {
      "Parakeet (par operators)": _bench(lambda: mandelbrot_par(xs, ys, max_iter), repeats),
      "Parakeet (comprehension)": _bench(lambda: mandelbrot_comp(xs, ys, max_iter), repeats),
      "Parakeet (loop, 1T)": _bench(lambda: mandelbrot_loop(xs, ys, max_iter), max(5, repeats // 2), warmup=1),
      "NumPy (vectorized)": _bench(_np_mandel, max(3, repeats // 3), warmup=1),
    }
  if has_numba:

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

    np.testing.assert_array_equal(_nb_mandel_par(xs, ys, max_iter), ref_mb)
    np.testing.assert_array_equal(_nb_mandel_1t(xs, ys, max_iter), ref_mb)
    mb_arms["Numba (parallel)"] = _bench(lambda: _nb_mandel_par(xs, ys, max_iter), repeats)
    mb_arms["Numba (1T)"] = _bench(lambda: _nb_mandel_1t(xs, ys, max_iter), max(5, repeats // 2), warmup=1)
  workloads["mandelbrot_1024"] = {"label": "Mandelbrot Set (1,024 × 1,024, 100 iters)", "arms": mb_arms}

  # 3. Direct N-body gravitational force (N = 4,096 bodies, 3D float32)
  n_nb = 4096
  pos = rng.standard_normal((n_nb, 3)).astype(np.float32)
  mass = rng.uniform(0.5, 2.0, size=n_nb).astype(np.float32)
  eps2 = np.float32(1e-2)

  def _np_nbody():
    d = pos[None, :, :] - pos[:, None, :]
    r2 = np.sum(d * d, axis=2) + eps2
    inv_r3 = mass[None, :] / (r2 * np.sqrt(r2))
    return np.sum(d * inv_r3[:, :, None], axis=1)

  ref_nb = _np_nbody()
  with par.options(backend="threads", num_threads=threads):
    np.testing.assert_allclose(nbody_numpy(pos, mass, eps2), ref_nb, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(nbody_par(pos, mass, eps2), ref_nb, rtol=1e-3, atol=1e-3)
    nb_arms = {
      "Parakeet (par operators)": _bench(lambda: nbody_par(pos, mass, eps2), repeats),
      "Parakeet (NumPy)": _bench(lambda: nbody_numpy(pos, mass, eps2), repeats),
      "NumPy (broadcast)": _bench(_np_nbody, max(3, repeats // 3), warmup=1),
    }
  if has_numba:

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

    np.testing.assert_allclose(_nb_nbody(pos, mass, eps2), ref_nb, rtol=1e-3, atol=1e-3)
    nb_arms["Numba (parallel)"] = _bench(lambda: _nb_nbody(pos, mass, eps2), repeats)
  if has_torch:
    pt_nb, mt_nb = torch.from_numpy(pos), torch.from_numpy(mass)

    def _torch_nbody():
      d = pt_nb.unsqueeze(0) - pt_nb.unsqueeze(1)
      r2 = (d * d).sum(dim=2) + float(eps2)
      inv_r3 = mt_nb.unsqueeze(0) / (r2 * torch.sqrt(r2))
      return (d * inv_r3.unsqueeze(2)).sum(dim=1).numpy()

    np.testing.assert_allclose(_torch_nbody(), ref_nb, rtol=1e-3, atol=1e-3)
    nb_arms["PyTorch (broadcast)"] = _bench(_torch_nbody, max(5, repeats // 2), warmup=1)
  workloads["nbody_4096"] = {"label": "Direct N-Body Force (4,096 Bodies, 16.8M Pairs)", "arms": nb_arms}

  # 4. 2D 5-point Jacobi stencil (1,024 x 1,024, 20 steps)
  grid = rng.standard_normal((1024, 1024)).astype(np.float32)
  j_steps = 20

  def _np_jacobi():
    u = grid.copy()
    nxt = grid.copy()
    for _ in range(j_steps):
      nxt[1:-1, 1:-1] = np.float32(0.25) * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])
      u, nxt = nxt, u
    return u

  ref_jac = _np_jacobi()
  with par.options(backend="threads", num_threads=threads):
    np.testing.assert_allclose(jacobi_numpy(grid, j_steps), ref_jac, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(jacobi_par(grid, j_steps), ref_jac, rtol=1e-5, atol=1e-5)
    jac_arms = {
      "Parakeet (NumPy)": _bench(lambda: jacobi_numpy(grid, j_steps), repeats),
      "Parakeet (par operators)": _bench(lambda: jacobi_par(grid, j_steps), repeats),
      "NumPy (slicing)": _bench(_np_jacobi, repeats),
    }
  if has_numba:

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

    np.testing.assert_allclose(_nb_jacobi(grid, j_steps), ref_jac, rtol=1e-5, atol=1e-5)
    jac_arms["Numba (parallel)"] = _bench(lambda: _nb_jacobi(grid, j_steps), repeats)
  if has_torch:
    g_t = torch.from_numpy(grid).unsqueeze(0).unsqueeze(0)
    k_t = torch.tensor([[[[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]]]], dtype=torch.float32)

    def _torch_jacobi():
      u = g_t.clone()
      nxt = g_t.clone()
      for _ in range(j_steps):
        nxt[:, :, 1:-1, 1:-1] = torch.nn.functional.conv2d(u, k_t)
        u, nxt = nxt, u
      return u[0, 0].numpy()

    np.testing.assert_allclose(_torch_jacobi(), ref_jac, rtol=1e-5, atol=1e-5)
    jac_arms["PyTorch (conv2d)"] = _bench(_torch_jacobi, repeats)
  workloads["jacobi_2d_1024"] = {"label": "2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)", "arms": jac_arms}

  # 5. Exponential moving average / 1D IIR filter (10,000,000 float32, Law 4 parallel scan)
  x_ema = rng.standard_normal(10_000_000).astype(np.float32)
  alpha = np.float32(0.05)
  ema_arms: dict[str, dict] = {}
  with par.options(backend="threads", num_threads=threads):
    ref_ema = ema_scan(x_ema, alpha)
    ema_arms["Parakeet (parallel scan)"] = _bench(lambda: ema_scan(x_ema, alpha), repeats)
  with par.options(backend="c"):
    np.testing.assert_allclose(ema_scan(x_ema, alpha), ref_ema, rtol=1e-4, atol=1e-4)
    ema_arms["Parakeet (1T)"] = _bench(lambda: ema_scan(x_ema, alpha), repeats)
  try:
    from scipy.signal import lfilter

    b_f32 = np.array([alpha], dtype=np.float32)
    a_f32 = np.array([np.float32(1.0), -(np.float32(1.0) - alpha)], dtype=np.float32)
    got_sc = lfilter(b_f32, a_f32, x_ema)
    np.testing.assert_allclose(got_sc, ref_ema, rtol=1e-4, atol=1e-4)
    ema_arms["SciPy (lfilter)"] = _bench(lambda: lfilter(b_f32, a_f32, x_ema), repeats)
  except ImportError:
    pass
  if has_numba:

    @numba.njit
    def _nb_ema(x_, a):
      n = len(x_)
      out = np.empty(n, dtype=np.float32)
      decay = np.float32(1.0) - a
      s = np.float32(0.0)
      for t in range(n):
        s = decay * s + a * x_[t]
        out[t] = s
      return out

    np.testing.assert_allclose(_nb_ema(x_ema, alpha), ref_ema, rtol=1e-4, atol=1e-4)
    ema_arms["Numba (1T)"] = _bench(lambda: _nb_ema(x_ema, alpha), repeats)
  workloads["ema_scan_10m"] = {"label": "Exponential Moving Average Scan (10,000,000 float32)", "arms": ema_arms}

  # 6. K-means Lloyd iteration (200,000 x 32, K = 64)
  pts = rng.standard_normal((200_000, 32)).astype(np.float32)
  cents = rng.standard_normal((64, 32)).astype(np.float32)

  def _np_kmeans():
    d2 = np.sum(pts * pts, axis=1, keepdims=True) + np.sum(cents * cents, axis=1)[None, :] - 2.0 * (pts @ cents.T)
    lbl = np.argmin(d2, axis=1)
    cnt = np.bincount(lbl, minlength=64).astype(np.float32)
    out = np.zeros_like(cents)
    np.add.at(out, lbl, pts)
    return out / np.maximum(cnt[:, None], np.float32(1.0))

  ref_km = _np_kmeans()
  with par.options(backend="threads", num_threads=threads):
    np.testing.assert_allclose(kmeans_step_numpy(pts, cents), ref_km, rtol=1e-3, atol=1e-3)
    km_arms = {
      "Parakeet (NumPy)": _bench(lambda: kmeans_step_numpy(pts, cents), repeats),
      "NumPy (matmul + add.at)": _bench(_np_kmeans, max(5, repeats // 2), warmup=1),
    }
  if has_numba:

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

    nch = threads
    np.testing.assert_allclose(_nb_kmeans(pts, cents, nch), ref_km, rtol=1e-3, atol=1e-3)
    km_arms["Numba (parallel)"] = _bench(lambda: _nb_kmeans(pts, cents, nch), repeats)
  if has_torch:
    pt_km, ct_km = torch.from_numpy(pts), torch.from_numpy(cents)

    def _torch_kmeans():
      lbl = torch.cdist(pt_km, ct_km).argmin(dim=1)
      sums = torch.zeros_like(ct_km)
      sums.index_add_(0, lbl, pt_km)
      cnt = torch.bincount(lbl, minlength=64).to(torch.float32).clamp(min=1.0)
      return (sums / cnt.unsqueeze(1)).numpy()

    np.testing.assert_allclose(_torch_kmeans(), ref_km, rtol=1e-3, atol=1e-3)
    km_arms["PyTorch (cdist + scatter)"] = _bench(_torch_kmeans, repeats)
  try:
    from sklearn.cluster import KMeans

    def _sk_kmeans():
      km = KMeans(n_clusters=64, init=cents, n_init=1, max_iter=1, algorithm="lloyd")
      km.fit(pts)
      return km.cluster_centers_

    np.testing.assert_allclose(_sk_kmeans(), ref_km, rtol=1e-2, atol=1e-2)
    km_arms["scikit-learn (KMeans, 1 iter)"] = _bench(_sk_kmeans, max(5, repeats // 2), warmup=1)
  except ImportError:
    pass
  workloads["kmeans_200k"] = {"label": "K-Means Lloyd Step (200,000 × 32, K = 64)", "arms": km_arms}

  return {
    "machine": f"{platform.machine()} / {platform.system()} ({os.cpu_count()} cores)",
    "threads": threads,
    "python": platform.python_version(),
    "numpy": np.__version__,
    "parakeet": par.__version__,
    "repeats": repeats,
    "workloads": workloads,
  }


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
  ap.add_argument("--repeats", type=int, default=11)
  ap.add_argument("--json", default=None)
  args = ap.parse_args()

  report = run_all(threads=args.threads, repeats=args.repeats)
  print(f"\nMachine: {report['machine']} | threads={report['threads']} | Parakeet {report['parakeet']}\n")
  for _key, w in report["workloads"].items():
    print(f"=== {w['label']} ===")
    for name, st in sorted(w["arms"].items(), key=lambda kv: kv[1]["median_ms"]):
      print(f"  {name:32s}: median={st['median_ms']:8.3f} ms   IQR={st['iqr_ms']:6.3f} ms")
  if args.json:
    p = pathlib.Path(args.json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote JSON -> {p}")


if __name__ == "__main__":
  main()
