"""Time the benchmark suite: NumPy versus Parakeet on each available backend.

    python benchmarks/run.py                 # all benchmarks, CPU backends
    python benchmarks/run.py --gpu           # also Metal / CUDA (float32 data)
    python benchmarks/run.py -k julia --scale 0.25

Times are best-of-N wall-clock milliseconds, excluding compilation.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import parakeet  # noqa: E402
from benchmarks import suite  # noqa: E402
from parakeet import jit  # noqa: E402


def copy_args(args):
  return tuple(a.copy() if isinstance(a, np.ndarray) else a for a in args)


def best_time(fn, args, repeat: int) -> float:
  best = float("inf")
  for _ in range(repeat):
    a = copy_args(args)
    start = time.perf_counter()
    fn(*a)
    best = min(best, time.perf_counter() - start)
  return best * 1e3


def _baseline_times(name: str, numpy_fn, fn, args, expected, repeat: int) -> dict[str, float | None]:
  """Optionally measure Numba, PyTorch, and JAX baselines on the same CPU microbenchmark."""
  extra: dict[str, float | None] = {}
  # Numba parallel / nopython baseline on functions it supports directly.
  try:
    import numba

    numba.set_num_threads(parakeet.config.num_threads)
    nb_target = None
    if name in ("tanh_rescale", "euclidean_norm", "arc_distance", "rosenbrock_derivative", "harris", "sum_loop"):
      nb_target = numba.njit(parallel=(name != "sum_loop"))(fn)
    elif name == "diffuse (20 steps)":
      nb_target = numba.njit(fn)
    elif name == "matmult 300x300":
      nb_target = numba.njit(lambda a, b: a @ b)
    elif name == "allpairs_distances":

      @numba.njit(parallel=True)
      def _nb_allpairs(x_arr, c_arr):
        n_x, d = x_arr.shape
        n_c = c_arr.shape[0]
        out = np.empty((n_x, n_c), dtype=x_arr.dtype)
        for i in numba.prange(n_x):
          for j in range(n_c):
            acc = x_arr.dtype.type(0)
            for k in range(d):
              diff = x_arr[i, k] - c_arr[j, k]
              acc += diff * diff
            out[i, j] = acc
        return out

      nb_target = _nb_allpairs
    elif name == "convolution_3x3":

      @numba.njit(parallel=True)
      def _nb_conv(x_arr, w_arr):
        h, w_dim = x_arr.shape
        out = np.empty((h - 2, w_dim - 2), dtype=x_arr.dtype)
        for i in numba.prange(1, h - 1):
          for j in range(1, w_dim - 1):
            acc = x_arr.dtype.type(0)
            for a in range(3):
              for b in range(3):
                acc += w_arr[a, b] * x_arr[i - a + 1, j - b + 1]
            out[i - 1, j - 1] = acc
        return out

      nb_target = _nb_conv
    elif name == "julia set":

      @numba.njit(parallel=True)
      def _nb_julia(cr, ci, n):
        bound, lim, cutoff = 1.5, 1000.0, 100
        step = 2.0 * bound / n
        out = np.empty((n, n), dtype=np.int64)
        for i in numba.prange(n):
          x0 = -bound + i * step
          for j in range(n):
            x, y = x0, -bound + j * step
            count = 0
            while count < cutoff and x * x + y * y < lim:
              x, y = x * x - y * y + cr, 2.0 * x * y + ci
              count += 1
            out[i, j] = count
        return out

      nb_target = _nb_julia
    elif name == "growcut 64x64":

      @numba.njit(parallel=True)
      def _nb_growcut(img, st, rad):
        h, w_dim = img.shape[0], img.shape[1]
        out = np.empty((h, w_dim, 2), dtype=img.dtype)
        inv_s3 = 1.0 / np.sqrt(3.0)
        for i in numba.prange(h):
          for j in range(w_dim):
            wc = st[i, j, 0]
            ds = st[i, j, 1]
            for jj in range(max(0, j - rad), min(w_dim, j + rad + 1)):
              for ii in range(max(0, i - rad), min(h, i + rad + 1)):
                if ii != i or jj != j:
                  d0 = img[i, j, 0] - img[ii, jj, 0]
                  d1 = img[i, j, 1] - img[ii, jj, 1]
                  d2 = img[i, j, 2] - img[ii, jj, 2]
                  gval = 1.0 - np.sqrt(d0 * d0 + d1 * d1 + d2 * d2) * inv_s3
                  atk = gval * st[ii, jj, 1]
                  if atk > ds:
                    ds = atk
                    wc = st[ii, jj, 0]
            out[i, j, 0] = wc
            out[i, j, 1] = ds
        return out

      nb_target = _nb_growcut

    if nb_target is not None:
      got = nb_target(*copy_args(args))
      np.testing.assert_allclose(got, expected, rtol=1e-3, atol=1e-3)
      extra["numba"] = best_time(nb_target, args, repeat)
  except Exception:  # noqa: BLE001
    extra["numba"] = None

  # PyTorch CPU baseline for tensor-expressible workloads.
  try:
    import torch

    torch.set_num_threads(parakeet.config.num_threads)
    t_args = tuple(torch.as_tensor(a) if isinstance(a, np.ndarray) else a for a in args)
    t_fn = None
    if name == "tanh_rescale":
      t_fn = lambda x, a, b: torch.tanh(x * float(a)) + float(b)  # noqa: E731
    elif name == "euclidean_norm":
      t_fn = lambda x, y: torch.sqrt(torch.sum((x - y) ** 2))  # noqa: E731
    elif name == "arc_distance":

      def t_fn(t1, p1, t2, p2):
        tmp = torch.sin((t2 - t1) / 2) ** 2 + torch.cos(t1) * torch.cos(t2) * torch.sin((p2 - p1) / 2) ** 2
        return 2 * torch.atan2(torch.sqrt(tmp), torch.sqrt(1 - tmp))
    elif name == "allpairs_distances":
      t_fn = lambda x, c: torch.cdist(x, c).square()  # noqa: E731
    elif name == "matmult 300x300":
      t_fn = lambda a, b: a @ b  # noqa: E731
    elif name == "sum_loop":
      t_fn = lambda x: torch.sum(x)  # noqa: E731
    elif name == "harris":

      def t_fn(img):
        m, n = img.shape
        dx = (img[1:, :] - img[: m - 1, :])[:, 1:]
        dy = (img[:, 1:] - img[:, : n - 1])[1:, :]
        a, b, c = dx * dx, dy * dy, dx * dy
        tr = a + b
        return (a * b - c * c) - 0.05 * tr * tr
    elif name == "convolution_3x3":

      def t_fn(img, w):
        return torch.nn.functional.conv2d(img[None, None], w.flip(0, 1)[None, None])[0, 0]

    if t_fn is not None:
      got = t_fn(*t_args)
      np.testing.assert_allclose(got.numpy(), expected, rtol=1e-3, atol=1e-3)
      best_t = float("inf")
      for _ in range(repeat):
        t0 = time.perf_counter()
        t_fn(*t_args)
        best_t = min(best_t, time.perf_counter() - t0)
      extra["torch"] = best_t * 1e3
  except Exception:  # noqa: BLE001
    extra["torch"] = None

  return extra


def main(argv=None) -> list[dict]:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("-k", "--filter", default="", help="only run benchmarks whose name contains this")
  p.add_argument("--scale", type=float, default=1.0, help="problem size multiplier")
  p.add_argument("--repeat", type=int, default=5)
  p.add_argument("--gpu", action="store_true", help="include GPU backends and use float32 data")
  p.add_argument("--backends", default="", help="comma separated list (default: c, multicore[, gpu])")
  p.add_argument("--baselines", action="store_true", help="also time Numba and PyTorch comparators where installed")
  opts = p.parse_args(argv)

  if opts.backends:
    backends = opts.backends.split(",")
  else:
    backends = ["c", "multicore"]
    if opts.gpu:
      available = parakeet.available_backends()
      backends += [b for b in ("metal", "cuda") if available.get(b) == "ok"]
  dtype = np.float32 if opts.gpu else np.float64
  print(
    f"# {platform.platform()} / {platform.processor() or platform.machine()} / "
    f"Python {platform.python_version()} / NumPy {np.__version__} / Parakeet {parakeet.__version__}"
  )
  print(
    f"# {parakeet.config.num_threads} threads, dtype {np.dtype(dtype).name}, scale {opts.scale}, best of {opts.repeat}"
  )
  extra_cols = ["numba", "torch"] if opts.baselines else []
  header = f"{'benchmark':24s} {'numpy':>10s} " + " ".join(f"{b:>12s}" for b in (*backends, *extra_cols))
  print(header)
  print("-" * len(header))
  rows = []
  for name, (fn, numpy_fn, args) in suite.make(dtype, opts.scale).items():
    if opts.filter not in name:
      continue
    row = {"name": name}
    if numpy_fn == "python":
      base = None
    else:
      base = best_time(numpy_fn or fn, args, max(2, opts.repeat // 2))
    row["numpy"] = base
    cells = [f"{base:8.2f}ms" if base is not None else "       n/a"]
    expected = None
    for backend in backends:
      compiled = jit(fn, backend=backend)
      with warnings.catch_warnings():
        warnings.simplefilter("ignore", parakeet.FallbackWarning)
        result = compiled(*copy_args(args))  # compile + warm up
        if expected is None:
          expected = result
        elif not np.allclose(result, expected, rtol=1e-3, atol=1e-3):
          raise AssertionError(f"{name}: backend {backend} disagrees")
        t = best_time(compiled, args, opts.repeat)
      row[backend] = t
      speed = f"{base / t:5.1f}x" if base else "     "
      cells.append(f"{t:7.2f}ms{speed}"[:14].rjust(12) if not base else f"{t:6.2f}ms {speed.strip():>5s}".rjust(12))
    if opts.baselines:
      extras = _baseline_times(name, numpy_fn, fn, args, expected, opts.repeat)
      for col in extra_cols:
        val = extras.get(col)
        row[col] = val
        cells.append(f"{val:10.2f}ms" if val is not None else "         n/a")
    rows.append(row)
    print(f"{name:24s} {cells[0]} " + " ".join(f"{c:>12s}" for c in cells[1:]))
  return rows


if __name__ == "__main__":
  main()
