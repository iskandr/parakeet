"""Workloads a GPU is for: a lot of arithmetic per element, on a lot of elements.

    python benchmarks/gpu_showcase.py [--scale 1.0] [--json out.json]

Each kernel is timed in NumPy (where it can be written that way without
running out of memory), on one core, on all cores and on the GPU backend of
this machine, in float32.  The same Python source runs everywhere.
"""

import argparse
import json
import pathlib
import platform
import sys
import time
import warnings

import numpy as np

import parakeet
from parakeet import jit, parfor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from benchmarks import suite  # noqa: E402

F = np.float32


def black_scholes(price, strike, years, rate, vol):
  """European call prices: an element-wise formula with a dozen transcendental functions."""
  root = vol * np.sqrt(years)
  d1 = (np.log(price / strike) + (rate + 0.5 * vol * vol) * years) / root
  d2 = d1 - root
  cdf1 = 0.5 * (1.0 + np.tanh(0.8 * d1))  # a smooth stand-in for the normal CDF
  cdf2 = 0.5 * (1.0 + np.tanh(0.8 * d2))
  return price * cdf1 - strike * np.exp(-rate * years) * cdf2


def pull(i, pos, mass, out):
  ax = ay = az = F(0.0)
  for j in range(len(mass)):
    dx, dy, dz = pos[j, 0] - pos[i, 0], pos[j, 1] - pos[i, 1], pos[j, 2] - pos[i, 2]
    r2 = dx * dx + dy * dy + dz * dz + F(1e-3)
    w = mass[j] / (r2 * np.sqrt(r2))
    ax, ay, az = ax + dx * w, ay + dy * w, az + dz * w
  out[i, 0], out[i, 1], out[i, 2] = ax, ay, az


def nbody(pos, mass):
  """Gravitational acceleration of every body from every other: n squared interactions."""
  out = np.zeros_like(pos)
  parfor(lambda i: pull(i, pos, mass, out), len(mass))
  return out


def nbody_numpy(pos, mass):
  d = pos[None, :, :] - pos[:, None, :]
  r2 = (d * d).sum(-1) + F(1e-3)
  return (d * (mass[None, :] / (r2 * np.sqrt(r2)))[:, :, None]).sum(1)


def nearest(i, X, C, out):
  best, where = F(np.inf), 0
  for c in range(C.shape[0]):
    d = F(0.0)
    for k in range(C.shape[1]):
      t = X[i, k] - C[c, k]
      d += t * t
    if d < best:
      best, where = d, c
  out[i] = where


def assign(X, C):
  """The assignment step of k-means: the nearest of the centers for every point."""
  out = np.zeros(X.shape[0], dtype=np.int32)
  parfor(lambda i: nearest(i, X, C, out), X.shape[0])
  return out


def assign_numpy(X, C):
  return np.argmin((X * X).sum(1)[:, None] - 2 * X @ C.T + (C * C).sum(1)[None, :], axis=1).astype(np.int32)


def heat(u, steps):
  """Many small steps of a stencil: the grid never has to leave the device."""
  for _ in range(steps):
    v = u.copy()
    v[1:-1, 1:-1] = u[1:-1, 1:-1] + F(0.2) * (
      u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - F(4.0) * u[1:-1, 1:-1]
    )
    u = v
  return u


def cases(rng, scale):
  f = lambda a: a.astype(F)  # noqa: E731
  n = int(20_000_000 * scale)
  opts = (f(rng.uniform(10, 200, n)), f(rng.uniform(10, 200, n)), f(rng.uniform(0.1, 3, n)), F(0.03), F(0.25))
  yield "Black-Scholes", f"{n:,} options", black_scholes, black_scholes, opts
  side = int(4096 * scale**0.5)
  yield "Julia set", f"{side} x {side}", suite.julia, None, (-0.8, 0.156, side)
  bodies = int(16_384 * scale**0.5)
  pos, mass = f(rng.normal(size=(bodies, 3))), f(rng.uniform(0.5, 2, bodies))
  yield "n-body forces", f"{bodies:,} bodies", nbody, nbody_numpy if bodies <= 8192 else None, (pos, mass)
  points = int(2_000_000 * scale)
  X, C = f(rng.random((points, 16))), f(rng.random((256, 16)))
  yield "k-means assignment", f"{points:,} x 256 x 16", assign, assign_numpy, (X, C)
  grid = int(2048 * scale**0.5)
  yield "heat equation", f"{grid}², 200 steps", heat, heat, (f(rng.random((grid, grid))), 200)


def best(fn, args, repeat):
  out = float("inf")
  for _ in range(repeat):
    start = time.perf_counter()
    fn(*args)
    out = min(out, time.perf_counter() - start)
  return out * 1e3


def _torch_showcase_run(torch, name: str, args, dev: str):
  """Device-agnostic PyTorch implementations for all 5 showcase kernels (CPU or CUDA)."""
  if name == "Black-Scholes":
    p, k, y, r, v = (torch.as_tensor(a, device=dev) if isinstance(a, np.ndarray) else float(a) for a in args)
    root = v * torch.sqrt(y)
    d1 = (torch.log(p / k) + (r + 0.5 * v * v) * y) / root
    d2 = d1 - root
    c1 = 0.5 * (1.0 + torch.tanh(0.8 * d1))
    c2 = 0.5 * (1.0 + torch.tanh(0.8 * d2))
    res = p * c1 - k * torch.exp(-r * y) * c2
    return res.cpu().numpy() if dev == "cuda" else res.numpy()
  if name == "Julia set":
    cr, ci, n = float(args[0]), float(args[1]), int(args[2])
    bound, lim, cutoff = 1.5, 1000.0, 100
    grid = -bound + torch.arange(n, device=dev, dtype=torch.float64) * (2.0 * bound / n)
    x = grid[:, None].expand(n, n).clone()
    y = grid[None, :].expand(n, n).clone()
    count = torch.zeros((n, n), device=dev, dtype=torch.int64)
    for _ in range(cutoff):
      active = (x * x + y * y) < lim
      count += active.to(torch.int64)
      nx = x * x - y * y + cr
      ny = 2.0 * x * y + ci
      x = torch.where(active, nx, x)
      y = torch.where(active, ny, y)
    return count.cpu().numpy() if dev == "cuda" else count.numpy()
  if name == "n-body forces":
    pos = torch.as_tensor(args[0], device=dev)
    mass = torch.as_tensor(args[1], device=dev)
    n = pos.shape[0]
    out = torch.empty_like(pos)
    chunk = min(1024, n)
    for start in range(0, n, chunk):
      end = min(start + chunk, n)
      d = pos[None, :, :] - pos[start:end, None, :]
      r2 = (d * d).sum(dim=-1) + 1e-3
      w = mass[None, :] / (r2 * torch.sqrt(r2))
      out[start:end] = (d * w.unsqueeze(-1)).sum(dim=1)
    return out.cpu().numpy() if dev == "cuda" else out.numpy()
  if name == "k-means assignment":
    x_t = torch.as_tensor(args[0], device=dev)
    c_t = torch.as_tensor(args[1], device=dev)
    c2 = (c_t * c_t).sum(dim=1)
    n = x_t.shape[0]
    chunk = min(262_144, n)
    out = torch.empty(n, dtype=torch.int32, device=dev)
    for start in range(0, n, chunk):
      end = min(start + chunk, n)
      out[start:end] = torch.argmin(c2.unsqueeze(0) - 2.0 * (x_t[start:end] @ c_t.T), dim=1).to(torch.int32)
    return out.cpu().numpy() if dev == "cuda" else out.numpy()
  if name == "heat equation":
    u_t = torch.as_tensor(args[0], device=dev).clone()
    steps = int(args[1])
    for _ in range(steps):
      v_t = u_t.clone()
      v_t[1:-1, 1:-1] = u_t[1:-1, 1:-1] + 0.2 * (
        u_t[2:, 1:-1] + u_t[:-2, 1:-1] + u_t[1:-1, 2:] + u_t[1:-1, :-2] - 4.0 * u_t[1:-1, 1:-1]
      )
      u_t = v_t
    return u_t.cpu().numpy() if dev == "cuda" else u_t.numpy()
  return None


def _build_jax_showcase_fn(jax, jnp, name: str):
  """Device-agnostic JAX (jit) implementations for all 5 showcase kernels (CPU or GPU)."""
  if name == "Black-Scholes":

    @jax.jit
    def _jx_bs(p, k, y, r, v):
      root = v * jnp.sqrt(y)
      d1 = (jnp.log(p / k) + (r + jnp.float32(0.5) * v * v) * y) / root
      d2 = d1 - root
      c1 = jnp.float32(0.5) * (jnp.float32(1.0) + jnp.tanh(jnp.float32(0.8) * d1))
      c2 = jnp.float32(0.5) * (jnp.float32(1.0) + jnp.tanh(jnp.float32(0.8) * d2))
      return p * c1 - k * jnp.exp(-r * y) * c2

    return _jx_bs
  if name == "Julia set":

    def _jx_julia(cr, ci, n):
      bound, lim, cutoff = 1.5, 1000.0, 100
      grid = -bound + jnp.arange(n, dtype=jnp.float64) * (2.0 * bound / n)
      x0 = jnp.broadcast_to(grid[:, None], (n, n))
      y0 = jnp.broadcast_to(grid[None, :], (n, n))
      c0 = jnp.zeros((n, n), dtype=jnp.int64)

      def _step(_, carry):
        x, y, cnt = carry
        active = (x * x + y * y) < lim
        nx = jnp.where(active, x * x - y * y + cr, x)
        ny = jnp.where(active, 2.0 * x * y + ci, y)
        return nx, ny, cnt + active.astype(jnp.int64)

      _, _, count = jax.lax.fori_loop(0, cutoff, _step, (x0, y0, c0))
      return count

    return jax.jit(_jx_julia, static_argnums=(2,))
  if name == "n-body forces":

    @jax.jit
    def _jx_nbody_chunk(pos_i, pos_all, mass_all):
      d = pos_all[None, :, :] - pos_i[:, None, :]
      r2 = jnp.sum(d * d, axis=-1) + jnp.float32(1e-3)
      w = mass_all[None, :] / (r2 * jnp.sqrt(r2))
      return jnp.sum(d * w[:, :, None], axis=1)

    def _jx_nbody(pos, mass):
      n = pos.shape[0]
      chunk = min(1024, n)
      parts = [_jx_nbody_chunk(pos[s : min(s + chunk, n)], pos, mass) for s in range(0, n, chunk)]
      return jnp.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

    return _jx_nbody
  if name == "k-means assignment":

    @jax.jit
    def _jx_km_chunk(x_part, c_t, c2):
      dots = jnp.matmul(x_part, c_t.T, precision=jax.lax.Precision.HIGHEST)
      return jnp.argmin(c2[None, :] - jnp.float32(2.0) * dots, axis=1).astype(jnp.int32)

    def _jx_km(x_t, c_t):
      c2 = jnp.sum(c_t * c_t, axis=1)
      n = x_t.shape[0]
      chunk = min(262_144, n)
      parts = [_jx_km_chunk(x_t[s : min(s + chunk, n)], c_t, c2) for s in range(0, n, chunk)]
      return jnp.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

    return _jx_km
  if name == "heat equation":

    def _jx_heat(u_in, steps):
      def _step(_, u):
        upd = u[1:-1, 1:-1] + jnp.float32(0.2) * (
          u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - jnp.float32(4.0) * u[1:-1, 1:-1]
        )
        return u.at[1:-1, 1:-1].set(upd)

      return jax.lax.fori_loop(0, steps, _step, u_in)

    return jax.jit(_jx_heat, static_argnums=(1,))
  return None


def _showcase_baselines(name: str, args, want, repeat: int, gpu: str | None) -> dict[str, float | None]:
  """Optionally measure Numba (CPU), PyTorch (CPU or CUDA), and JAX (CPU or GPU) on showcase workloads."""
  out: dict[str, float | None] = {}
  if gpu is None:
    try:
      import numba

      numba.set_num_threads(parakeet.config.num_threads)
      nb_fn = None
      if name == "Black-Scholes":

        @numba.njit(parallel=True)
        def _nb_bs(price, strike, years, rate, vol):
          n = len(price)
          res = np.empty(n, dtype=np.float32)
          for i in numba.prange(n):
            root = vol * np.sqrt(years[i])
            d1 = (np.log(price[i] / strike[i]) + (rate + F(0.5) * vol * vol) * years[i]) / root
            d2 = d1 - root
            cdf1 = F(0.5) * (F(1.0) + np.tanh(F(0.8) * d1))
            cdf2 = F(0.5) * (F(1.0) + np.tanh(F(0.8) * d2))
            res[i] = price[i] * cdf1 - strike[i] * np.exp(-rate * years[i]) * cdf2
          return res

        nb_fn = _nb_bs
      elif name == "Julia set":

        @numba.njit(parallel=True)
        def _nb_julia(cr, ci, n):
          bound, lim, cutoff = 1.5, 1000.0, 100
          step = 2.0 * bound / n
          res = np.empty((n, n), dtype=np.int64)
          for i in numba.prange(n):
            x0 = -bound + i * step
            for j in range(n):
              x, y = x0, -bound + j * step
              cnt = 0
              while cnt < cutoff and x * x + y * y < lim:
                x, y = x * x - y * y + cr, 2.0 * x * y + ci
                cnt += 1
              res[i, j] = cnt
          return res

        nb_fn = _nb_julia
      elif name == "n-body forces":

        @numba.njit(parallel=True)
        def _nb_nbody(pos, mass):
          n = len(mass)
          res = np.empty((n, 3), dtype=np.float32)
          for i in numba.prange(n):
            px, py, pz = pos[i, 0], pos[i, 1], pos[i, 2]
            ax = ay = az = F(0.0)
            for j in range(n):
              dx, dy, dz = pos[j, 0] - px, pos[j, 1] - py, pos[j, 2] - pz
              r2 = dx * dx + dy * dy + dz * dz + F(1e-3)
              w = mass[j] / (r2 * np.sqrt(r2))
              ax += dx * w
              ay += dy * w
              az += dz * w
            res[i, 0], res[i, 1], res[i, 2] = ax, ay, az
          return res

        nb_fn = _nb_nbody
      elif name == "k-means assignment":

        @numba.njit(parallel=True)
        def _nb_km(x_arr, c_arr):
          n_p, d = x_arr.shape
          n_c = c_arr.shape[0]
          res = np.empty(n_p, dtype=np.int32)
          for i in numba.prange(n_p):
            best_d = F(np.inf)
            best_c = np.int32(0)
            for c in range(n_c):
              s = F(0.0)
              for k in range(d):
                t = x_arr[i, k] - c_arr[c, k]
                s += t * t
              if s < best_d:
                best_d = s
                best_c = np.int32(c)
            res[i] = best_c
          return res

        nb_fn = _nb_km
      elif name == "heat equation":

        @numba.njit(parallel=True)
        def _nb_heat(u_in, steps):
          h, w = u_in.shape
          a = u_in.copy()
          b = u_in.copy()
          for _ in range(steps):
            for i in numba.prange(1, h - 1):
              for j in range(1, w - 1):
                b[i, j] = a[i, j] + F(0.2) * (a[i + 1, j] + a[i - 1, j] + a[i, j + 1] + a[i, j - 1] - F(4.0) * a[i, j])
            a, b = b, a
          return a

        nb_fn = _nb_heat

      if nb_fn is not None:
        got = nb_fn(*args)
        np.testing.assert_allclose(got, want, rtol=5e-3, atol=5e-3)
        out["numba"] = best(nb_fn, args, repeat)
    except Exception:  # noqa: BLE001
      out["numba"] = None

  def _check_showcase(got_arr):
    if name == "Julia set":
      diff = np.abs(np.asarray(got_arr, dtype=np.int64) - np.asarray(want, dtype=np.int64))
      assert int(diff.max()) <= 1 and int(np.count_nonzero(diff)) <= max(4, diff.size // 10_000)
    elif name == "k-means assignment":
      got_i = np.asarray(got_arr, dtype=np.int64)
      want_i = np.asarray(want, dtype=np.int64)
      mismatch = np.flatnonzero(got_i != want_i)
      if len(mismatch):
        x_pts, c_pts = args[0][mismatch].astype(np.float64), args[1].astype(np.float64)
        d_got = np.sum((x_pts - c_pts[got_i[mismatch]]) ** 2, axis=1)
        d_want = np.sum((x_pts - c_pts[want_i[mismatch]]) ** 2, axis=1)
        np.testing.assert_allclose(d_got, d_want, rtol=1e-4, atol=1e-4)
    else:
      np.testing.assert_allclose(got_arr, want, rtol=5e-3, atol=5e-3)

  try:
    import torch

    dev = "cuda" if gpu == "cuda" and torch.cuda.is_available() else "cpu"
    if dev == "cpu":
      torch.set_num_threads(parakeet.config.num_threads)
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)

    got = _torch_showcase_run(torch, name, args, dev)
    if got is not None:
      sync()
      _check_showcase(got)
      t_best = float("inf")
      for _ in range(repeat):
        t0 = time.perf_counter()
        _torch_showcase_run(torch, name, args, dev)
        sync()
        t_best = min(t_best, time.perf_counter() - t0)
      out["torch"] = t_best * 1e3
  except Exception:  # noqa: BLE001
    out["torch"] = None

  try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    plat = "gpu" if gpu == "cuda" else "cpu"
    devs = [d for d in jax.devices() if d.platform == plat]
    if devs:
      jdev = devs[0]
      j_fn = _build_jax_showcase_fn(jax, jnp, name)
      if j_fn is not None:

        def _run_jax():
          j_args = tuple(
            jax.device_put(a, jdev)
            if isinstance(a, np.ndarray)
            else (
              jnp.float64(a)
              if (name == "Julia set" and isinstance(a, (float, np.floating)))
              else (jnp.float32(a) if isinstance(a, (float, np.floating)) else int(a))
            )
            for a in args
          )
          return np.asarray(j_fn(*j_args).block_until_ready())

        got = _run_jax()
        _check_showcase(got)
        j_best = float("inf")
        for _ in range(repeat):
          t0 = time.perf_counter()
          _run_jax()
          j_best = min(j_best, time.perf_counter() - t0)
        out["jax"] = j_best * 1e3
  except Exception:  # noqa: BLE001
    out["jax"] = None

  return out


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--scale", type=float, default=1.0)
  p.add_argument("--repeat", type=int, default=2)
  p.add_argument("--json", default="")
  p.add_argument("-k", "--filter", default="")
  p.add_argument(
    "--baselines", action="store_true", help="also time Numba, PyTorch, and JAX comparators where installed"
  )
  opts = p.parse_args(argv)
  gpu = None
  for candidate in ("cuda", "metal"):
    try:
      parakeet.api.get_backend(candidate).runtime()
      gpu = candidate
      break
    except Exception:  # noqa: BLE001
      pass
  backends = ["c", "multicore"] + ([gpu] if gpu else [])
  print(f"# {platform.platform()} / {parakeet.config.num_threads} threads / gpu backend: {gpu} / float32")
  print(f"{'kernel':20s} {'size':>22s} {'numpy':>10s} " + " ".join(f"{b:>11s}" for b in backends) + "   gpu vs cores")
  rows = []
  for name, size, fn, reference, args in cases(np.random.default_rng(0), opts.scale):
    if opts.filter not in name:
      continue
    row = {"kernel": name, "size": size, "numpy": best(reference, args, 1) if reference else None}
    cells = [f"{row['numpy']:8.1f}ms" if reference else "       n/a"]
    want = None
    for backend in backends:
      compiled = jit(fn, backend=backend)
      with warnings.catch_warnings():
        warnings.simplefilter("ignore", parakeet.FallbackWarning)
        got = compiled(*args)
        if want is None:
          want = got
        elif not np.allclose(got, want, rtol=5e-3, atol=5e-3):
          raise AssertionError(f"{name}: backend {backend} disagrees with {backends[0]}")
        row[backend] = best(compiled, args, 1 if backend == "c" else opts.repeat)
      cells.append(f"{row[backend]:9.1f}ms")
    if opts.baselines:
      row.update(_showcase_baselines(name, args, want, opts.repeat, gpu))
    ratio = row["multicore"] / row[gpu] if gpu else float("nan")
    row["gpu_speedup"] = ratio
    rows.append(row)
    print(f"{name:20s} {size:>22s} " + " ".join(cells) + f"   {ratio:9.1f}x", flush=True)
  if opts.json:
    pathlib.Path(opts.json).write_text(
      json.dumps({"platform": platform.platform(), "gpu": gpu, "rows": rows}, indent=1)
    )
  return rows


if __name__ == "__main__":
  main()
