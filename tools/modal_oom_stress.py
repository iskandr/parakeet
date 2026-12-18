"""Reproducible out-of-core GPU OOM stress & validation harness (#272 / #274).

Validates Parakeet's ``vram_budget_bytes`` out-of-core chunked streaming across
all 8 workloads (maps, reductions, axis-0 reductions / ``X.T @ Y``, exact
bounded periodic ``int32`` prefix scan, 2D softmax, negative soundness checks,
2-stage MLP VJP ``par.grad`` wrt ``(W1, W2)``, and pairwise 1-NN both warm
after Cases 1-7 and in a fresh cold process).

Every case performs real numerical assertions (``np.testing.assert_allclose`` /
``np.testing.assert_array_equal``) straddling actual chunk boundaries AND in
the short uneven final chunk, records chunk extents, predicted footprint bytes,
allocator counters (Parakeet arena/freelist vs CuPy pool), and continuously
polled device-wide ``cuMemGetInfo`` peak VRAM, and exits non-zero on any failure.

Usage::

    # Physical 16 GB Tesla T4 stress test on Modal (20-36 GB workloads):
    modal run tools/modal_oom_stress.py

    # Local deterministic smoke run (CPU / simulated CUDA):
    python tools/modal_oom_stress.py --local
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

try:
  import numpy as np
except ImportError:  # Allow `uvx modal run` submission from a venv without local NumPy
  np = None  # type: ignore[assignment]


def _ensure_numpy():
  global np
  if np is None:
    import numpy as _np

    np = _np
  return np


# ---------------------------------------------------------------------------
# Continuous device-wide cuMemGetInfo peak VRAM + allocator high-water sampler
# ---------------------------------------------------------------------------

# Physical VRAM cap contract for CUDA validation:
# ``peak_delta_bytes = mon.peak_used_bytes - mon.baseline_used_bytes`` measures
# the incremental device-wide VRAM consumed above the pre-case baseline (driver
# context + loaded modules). Because ``cuMemGetInfo`` polling is a sampled lower
# bound at ``poll_interval_s``, we also track allocator high-water counters
# (Parakeet arena/freelist + CuPy pool) alongside it and enforce:
#   peak_delta_bytes <= budget_bytes + PERMITTED_RUNTIME_OVERHEAD_BYTES
# where ``PERMITTED_RUNTIME_OVERHEAD_BYTES`` (512 MiB) covers CuPy pool block
# alignment, NVRTC/cuBLASLt workspace overhead (~32 MiB), and driver page tables.
PERMITTED_RUNTIME_OVERHEAD_BYTES = 512 * 1024 * 1024


class _VramPeakMonitor:
  """Background thread polling ``cuMemGetInfo`` and allocator high-water counters during a case.

  Never swallows monitor errors: any sampling/init failure is recorded in ``errors`` so
  callers can fail or mark the case ``UNVERIFIED``.
  """

  def __init__(
    self,
    *,
    enabled: bool,
    interval_s: float = 0.01,
    mem_info_fn=None,
    alloc_stats_fn=None,
  ) -> None:
    self.enabled = enabled
    self.poll_interval_s = float(interval_s)
    self._stop = threading.Event()
    self._thread: threading.Thread | None = None
    self._mem_info_fn = mem_info_fn
    self._alloc_stats_fn = alloc_stats_fn
    self.total_bytes = 0
    self.baseline_used_bytes = 0
    self.peak_used_bytes = 0
    self.sample_count = 0
    self.errors: list[str] = []
    self.allocator_peak: dict[str, int] = {
      "parakeet_arena_bytes": 0,
      "parakeet_freelist_bytes": 0,
      "parakeet_splitk_ws_bytes": 0,
      "cupy_used_bytes": 0,
      "cupy_total_bytes": 0,
    }

  @property
  def peak_delta_bytes(self) -> int:
    return max(self.peak_used_bytes - self.baseline_used_bytes, 0)

  def _sample(self) -> int:
    if self._mem_info_fn is None:
      raise RuntimeError("VRAM monitor mem_info_fn is not initialized")
    free_b, total_b = self._mem_info_fn()
    used_b = int(total_b) - int(free_b)
    self.total_bytes = int(total_b)
    if self.sample_count == 0 or used_b > self.peak_used_bytes:
      self.peak_used_bytes = used_b
    self.sample_count += 1
    if self._alloc_stats_fn is not None:
      st = self._alloc_stats_fn()
      for k in self.allocator_peak:
        v = int(st.get(k, 0))
        if v > self.allocator_peak[k]:
          self.allocator_peak[k] = v
    return used_b

  def _loop(self) -> None:
    while not self._stop.is_set():
      try:
        self._sample()
      except Exception as exc:  # noqa: BLE001
        self.errors.append(f"poll: {type(exc).__name__}: {exc}")
        break
      self._stop.wait(self.poll_interval_s)

  def __enter__(self) -> _VramPeakMonitor:
    if not self.enabled:
      return self
    try:
      if self._mem_info_fn is None:
        import cupy as cp

        self._mem_info_fn = cp.cuda.runtime.memGetInfo
      if self._alloc_stats_fn is None:
        from parakeet.backends.cuda import cuda_allocator_stats

        self._alloc_stats_fn = cuda_allocator_stats
      self.baseline_used_bytes = self._sample()
      self.peak_used_bytes = self.baseline_used_bytes
      self._thread = threading.Thread(target=self._loop, daemon=True)
      self._thread.start()
    except Exception as exc:  # noqa: BLE001
      self.errors.append(f"init: {type(exc).__name__}: {exc}")
    return self

  def __exit__(self, *_exc) -> None:
    if self._thread is not None:
      self._stop.set()
      self._thread.join(timeout=2.0)
      try:
        self._sample()
      except Exception as exc:  # noqa: BLE001
        self.errors.append(f"final: {type(exc).__name__}: {exc}")


def _verify_physical_vram_cap(
  name: str,
  mon: _VramPeakMonitor,
  budget_bytes: int,
  permitted_overhead_bytes: int = PERMITTED_RUNTIME_OVERHEAD_BYTES,
) -> str:
  """Check physical CUDA VRAM telemetry and cap; raises on missing telemetry or cap breach.

  Returns ``"PASS"`` if verified within cap (or if monitor is disabled on CPU/sim).
  """
  if not mon.enabled:
    return "PASS"
  if mon.errors or mon.sample_count < 1:
    raise RuntimeError(
      f"{name}: UNVERIFIED — physical VRAM telemetry incomplete "
      f"(sample_count={mon.sample_count}, poll_interval_s={mon.poll_interval_s}, errors={mon.errors})"
    )
  cap = int(budget_bytes) + int(permitted_overhead_bytes)
  delta = mon.peak_delta_bytes
  if delta > cap:
    gib = 1024**3
    raise AssertionError(
      f"{name}: FAIL — observed physical VRAM delta {delta / gib:.3f} GiB "
      f"(peak={mon.peak_used_bytes / gib:.3f} GiB - baseline={mon.baseline_used_bytes / gib:.3f} GiB, "
      f"samples={mon.sample_count}, interval={mon.poll_interval_s}s) exceeds cap {cap / gib:.3f} GiB "
      f"(budget={budget_bytes / gib:.3f} GiB + permitted_overhead={permitted_overhead_bytes / gib:.3f} GiB); "
      f"allocator_peak={mon.allocator_peak}"
    )
  return "PASS"


def _host_input_bytes(args: tuple) -> int:
  """Return total byte size of host NumPy array inputs passed to a workload."""
  return sum(int(a.nbytes) for a in args if isinstance(a, np.ndarray))


def _cuda_dispatch_counters(backend: str) -> dict[str, int]:
  """Snapshot cumulative CUDA device kernel/vendor dispatch and transfer counters."""
  zeros = {
    "launches": 0,
    "vendor_calls": 0,
    "uploads": 0,
    "downloads": 0,
    "upload_bytes": 0,
    "download_bytes": 0,
  }
  if backend != "cuda":
    return zeros
  from parakeet.backends.cuda import CudaDevice

  dev = CudaDevice._instance
  if dev is None:
    return zeros
  return {
    "launches": int(dev.launches),
    "vendor_calls": int(getattr(dev, "vendor_calls", 0)),
    "uploads": int(dev.uploads),
    "downloads": int(dev.downloads),
    "upload_bytes": int(getattr(dev, "upload_bytes", 0)),
    "download_bytes": int(getattr(dev, "download_bytes", 0)),
  }


def _diff_dispatch_counters(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
  return {k: int(after.get(k, 0)) - int(before.get(k, 0)) for k in after}


def _verify_cuda_dispatch(name: str, backend: str, delta: dict[str, int], *, required: bool = True) -> None:
  """Assert that a positive CUDA workload recorded real GPU launches or vendor calls."""
  if backend != "cuda" or not required:
    return
  gpu_ops = int(delta.get("launches", 0)) + int(delta.get("vendor_calls", 0))
  if gpu_ops <= 0:
    raise AssertionError(
      f"{name}: FAIL — expected GPU execution under backend='cuda', but recorded "
      f"0 kernel launches and 0 vendor calls (possible silent CPU fallback); dispatch_delta={delta}"
    )


# ---------------------------------------------------------------------------
# Workloads (top-level functions so Parakeet reads clean Python source)
# ---------------------------------------------------------------------------


def _affine_relu_map(x, w):
  return np.maximum(x @ w, np.float32(0.0))


def _sum_sq_reduce(x):
  return np.sum(x * x)


def _xty_reduce(x, y):
  return x.T @ y


def _prefix_sum_i32(a):
  return np.cumsum(a)


def _softmax_2d(x):
  m = np.max(x, axis=-1, keepdims=True)
  e = np.exp(x - m)
  return e / np.sum(e, axis=-1, keepdims=True)


def _mean_axis0(x):
  return np.mean(x, axis=0)


def _mlp_sum_loss(x, w1, w2):
  h = np.maximum(x @ w1, np.float32(0.0))
  return np.sum(h @ w2)


def _mlp_mean_loss(x, w1, w2):
  h = np.maximum(x @ w1, np.float32(0.0))
  return np.mean(h @ w2)


def _exp_mean_bad(x):
  return np.exp(np.mean(x))


def _batch_norm_bad(x):
  m = np.mean(x, axis=0, keepdims=True)
  v = np.mean((x - m) ** 2, axis=0, keepdims=True)
  return (x - m) / np.sqrt(v + np.float32(1e-5))


def _scatter_add_hist(idx, vals):
  h = np.zeros(128, dtype=np.float32)
  np.add.at(h, idx, vals)
  return h


def _filter_gt_thresh(x):
  return x[x > np.float32(0.5)]


def _pairwise_1nn(q, r):
  d2 = np.sum((q[:, None, :] - r[None, :, :]) ** 2, axis=-1)
  return np.argmin(d2, axis=-1)


# ---------------------------------------------------------------------------
# Independent NumPy references & chunk-boundary verification helpers
# ---------------------------------------------------------------------------


def _boundary_probe_indices(extent: int, chunk_sz: int, margin: int = 4) -> list[int]:
  """Return indices straddling EVERY chunk boundary plus start and the short final chunk."""
  idxs: set[int] = set()
  for k in range(min(margin, extent)):
    idxs.add(k)
    idxs.add(extent - 1 - k)
  if 0 < chunk_sz < extent:
    for boundary in range(chunk_sz, extent, chunk_sz):
      for d in range(-margin, margin):
        p = boundary + d
        if 0 <= p < extent:
          idxs.add(p)
  return sorted(idxs)


def _numpy_mlp_grad_ref(
  x: np.ndarray, w1: np.ndarray, w2: np.ndarray, step: int = 4096
) -> tuple[np.ndarray, np.ndarray]:
  """Independent float64 chunked NumPy reference for grad(sum(relu(X @ W1) @ W2)) wrt (W1, W2)."""
  n = x.shape[0]
  d_in, d_hid = w1.shape
  d_out = w2.shape[1]
  w1_64 = w1.astype(np.float64)
  w2_64 = w2.astype(np.float64)
  w2_row_sum = np.sum(w2_64, axis=1)  # (d_hid,) = (ones_d_out @ W2.T)
  dw1 = np.zeros((d_in, d_hid), dtype=np.float64)
  dw2 = np.zeros((d_hid, d_out), dtype=np.float64)
  for s in range(0, n, step):
    e = min(s + step, n)
    xb = x[s:e].astype(np.float64)
    z = xb @ w1_64
    h = np.maximum(z, 0.0)
    # dL/dW2 = H^T @ ones(B, d_out) -> each column equals sum_i H[i, :]
    h_col_sum = np.sum(h, axis=0)
    dw2 += h_col_sum[:, None]
    # dL/dZ = (ones @ W2.T) * (Z >= 0)
    dz = (z >= 0.0).astype(np.float64) * w2_row_sum[None, :]
    dw1 += xb.T @ dz
  return dw1.astype(np.float32), dw2.astype(np.float32)


def _predict_chunk_plan(jfn, args: tuple, backend: str, budget: int) -> tuple[int, int, int, int, tuple[str, ...]]:
  """Return ``(full_peak, chunk_sz, num_chunks, tail_chunk, unknown_allocs)``."""
  from parakeet.transforms.memory_budget import (
    _choose_chunk_size,
    _identify_stream_candidates,
    _spec_max_device_chunks,
    estimate_peak_footprint,
  )

  spec, leaves, _ = jfn._prepare(args, {}, backend)
  max_dc = _spec_max_device_chunks(spec)
  rep = estimate_peak_footprint(spec.function, leaves, max_device_chunks=max_dc)
  if rep.unknown_allocs:
    return rep.peak_bytes, 0, 0, 0, rep.unknown_allocs
  if rep.peak_bytes <= budget:
    extent = args[0].shape[0] if isinstance(args[0], np.ndarray) and args[0].ndim >= 1 else 0
    return rep.peak_bytes, extent, 1, extent, rep.unknown_allocs
  cands = _identify_stream_candidates(args)
  if not cands:
    return rep.peak_bytes, 0, 0, 0, rep.unknown_allocs
  axis, extent, mask = cands[0]
  chunk_sz = (
    _choose_chunk_size(spec.function, args, mask, axis, extent, budget, rep.peak_bytes, max_device_chunks=max_dc) or 0
  )
  if chunk_sz <= 0:
    return rep.peak_bytes, 0, 0, 0, rep.unknown_allocs
  n_chunks = (extent + chunk_sz - 1) // chunk_sz
  tail = extent - (n_chunks - 1) * chunk_sz
  return rep.peak_bytes, chunk_sz, n_chunks, tail, rep.unknown_allocs


@dataclass
class CaseRecord:
  name: str
  status: str
  elapsed_s: float
  extent: int
  chunk_sz: int
  num_chunks: int
  tail_chunk: int
  predicted_full_bytes: int
  predicted_chunk_bytes: int
  budget_bytes: int
  permitted_overhead_bytes: int
  unknown_allocs: tuple[str, ...]
  allocator_before: dict[str, int]
  allocator_peak: dict[str, int]
  allocator_after: dict[str, int]
  baseline_device_used_bytes: int
  vram_peak_bytes: int
  peak_delta_bytes: int
  vram_total_bytes: int
  poll_interval_s: float
  sample_count: int
  monitor_errors: tuple[str, ...]
  host_input_bytes: int = 0
  cuda_launches: int = 0
  cuda_vendor_calls: int = 0
  cuda_uploads: int = 0
  cuda_downloads: int = 0
  cuda_upload_bytes: int = 0
  cuda_download_bytes: int = 0


def _make_periodic_i32(n: int) -> tuple[np.ndarray, np.ndarray]:
  """Exact bounded periodic ``int32`` fixture whose cumulative sum never overflows ``int32``
  and has unambiguous non-zero carries across every chunk boundary."""
  # Period length 7, sum = +1 per period; max prefix value <= ceil(n/7) + 6 << 2^31-1 for n <= 1e10
  pat = np.array([1, 2, -1, 3, -2, -1, -1], dtype=np.int32)
  # Adjust last element so period sum is +1
  pat[-1] = np.int32(1 - int(np.sum(pat[:-1])))
  reps = (n + len(pat) - 1) // len(pat)
  arr = np.tile(pat, reps)[:n].astype(np.int32, copy=True)
  return arr, pat


def _exact_periodic_prefix_sum_at(indices: list[int], pat: np.ndarray) -> np.ndarray:
  """Compute exact closed-form ``int32`` prefix sum at arbitrary indices without materializing full sum."""
  p = len(pat)
  p_prefix = np.cumsum(pat, dtype=np.int64)
  p_sum = int(p_prefix[-1])
  out = np.empty(len(indices), dtype=np.int32)
  for k, idx in enumerate(indices):
    q, rem = divmod(idx, p)
    out[k] = np.int32(q * p_sum + int(p_prefix[rem]))
  return out


def _make_nonuniform_matrix(n: int, d: int, seed: int) -> np.ndarray:
  """Generate varied, non-uniform float32 rows efficiently (scales cleanly to multi-GB)."""
  rng = np.random.default_rng(seed)
  # Tile a rich 1024-row random block with a smooth per-block deterministic sign/scale variation
  # so every row and every chunk differs non-trivially without spending minutes in RNG at 20 GB.
  base_n = min(n, 4097)
  base = rng.normal(0.0, 0.5, size=(base_n, d)).astype(np.float32)
  if n <= base_n:
    return base[:n].copy()
  out = np.empty((n, d), dtype=np.float32)
  scales = rng.uniform(0.6, 1.4, size=((n + base_n - 1) // base_n,)).astype(np.float32)
  for bi, s in enumerate(range(0, n, base_n)):
    e = min(s + base_n, n)
    np.multiply(base[: e - s], scales[bi], out=out[s:e])
  return out


def run_single_1nn_case(
  *,
  n_q: int,
  n_r: int,
  d: int,
  budget_bytes: int,
  backend: str,
  case_name: str = "case8_1nn",
  auto_budget: bool = False,
) -> CaseRecord:
  """Execute Case 8 (Pairwise 1-NN) with real chunk-boundary and tail-chunk verification."""
  _ensure_numpy()
  import parakeet as par
  from parakeet.backends.cuda import cuda_allocator_stats, override_cuda_mem_info, query_cuda_mem_info
  from parakeet.transforms.memory_budget import estimate_peak_footprint, run_with_vram_budget

  rng = np.random.default_rng(27208)
  r = rng.normal(0.0, 1.0, size=(n_r, d)).astype(np.float32)
  q = _make_nonuniform_matrix(n_q, d, seed=27209)

  real_cuda = backend == "cuda" and os.environ.get("PARAKEET_CUDA_SIMULATE", "0") != "1"
  eff_budget = budget_bytes
  if auto_budget and real_cuda:
    info = query_cuda_mem_info()
    if info is not None and info[1] > 0:
      eff_budget = max(1, int(info[0] * 0.80))

  j_1nn = par.jit(_pairwise_1nn, backend=backend)
  full_peak, chunk_sz, n_chunks, tail_chunk, unk = _predict_chunk_plan(j_1nn, (q, r), backend, eff_budget)
  assert unk == (), f"pairwise_1nn had unknown_allocs={unk}"
  assert chunk_sz > 0, f"pairwise_1nn could not choose a chunk size within budget={eff_budget}"
  assert n_chunks >= 2, (
    f"expected multi-chunk streaming (got n_chunks={n_chunks}, full_peak={full_peak}, budget={eff_budget})"
  )

  spec = j_1nn.specialize(q, r)
  from parakeet.transforms.memory_budget import _spec_max_device_chunks

  chunk_peak = estimate_peak_footprint(
    spec.function, [q[:chunk_sz], r], max_device_chunks=_spec_max_device_chunks(spec)
  ).peak_bytes
  assert chunk_peak <= eff_budget, f"chunk_peak={chunk_peak} exceeds budget={eff_budget}"

  alloc_before = cuda_allocator_stats()
  disp_before = _cuda_dispatch_counters(backend)
  t0 = time.perf_counter()
  with _VramPeakMonitor(enabled=real_cuda) as mon:
    if auto_budget:
      if real_cuda:
        with par.options(memory_budget="auto", vram_budget_bytes=0, backend=backend):
          got = np.asarray(j_1nn(q, r))
      else:
        sim_free = int(budget_bytes / 0.80)
        with override_cuda_mem_info(lambda: (sim_free, sim_free * 2)):
          with par.options(memory_budget="auto", vram_budget_bytes=0, backend=backend):
            got = np.asarray(run_with_vram_budget(j_1nn, (q, r), backend, auto_mode=True))
    else:
      with par.options(vram_budget_bytes=budget_bytes, backend=backend):
        got = np.asarray(j_1nn(q, r))
  elapsed = time.perf_counter() - t0
  alloc_after = cuda_allocator_stats()
  disp_delta = _diff_dispatch_counters(disp_before, _cuda_dispatch_counters(backend))

  status = _verify_physical_vram_cap(case_name, mon, eff_budget, PERMITTED_RUNTIME_OVERHEAD_BYTES)
  require_gpu = backend == "cuda" and (
    real_cuda or par.config.device_threshold <= max(chunk_sz, int(q.size // max(n_chunks, 1)))
  )
  _verify_cuda_dispatch(case_name, backend, disp_delta, required=require_gpu)
  assert got.shape == (n_q,)
  probes = _boundary_probe_indices(n_q, chunk_sz, margin=4)
  q_p = q[probes]
  d2_ref = np.sum((q_p[:, None, :].astype(np.float64) - r[None, :, :].astype(np.float64)) ** 2, axis=-1)
  ref_idx = np.argmin(d2_ref, axis=-1)
  np.testing.assert_array_equal(got[probes], ref_idx)

  return CaseRecord(
    name=case_name,
    status=status,
    elapsed_s=elapsed,
    extent=n_q,
    chunk_sz=chunk_sz,
    num_chunks=n_chunks,
    tail_chunk=tail_chunk,
    predicted_full_bytes=full_peak,
    predicted_chunk_bytes=chunk_peak,
    budget_bytes=eff_budget,
    permitted_overhead_bytes=PERMITTED_RUNTIME_OVERHEAD_BYTES,
    unknown_allocs=unk,
    allocator_before=alloc_before,
    allocator_peak=dict(mon.allocator_peak),
    allocator_after=alloc_after,
    baseline_device_used_bytes=mon.baseline_used_bytes,
    vram_peak_bytes=mon.peak_used_bytes,
    peak_delta_bytes=mon.peak_delta_bytes,
    vram_total_bytes=mon.total_bytes,
    poll_interval_s=mon.poll_interval_s,
    sample_count=mon.sample_count,
    monitor_errors=tuple(mon.errors),
    host_input_bytes=_host_input_bytes((q, r)),
    cuda_launches=disp_delta["launches"],
    cuda_vendor_calls=disp_delta["vendor_calls"],
    cuda_uploads=disp_delta["uploads"],
    cuda_downloads=disp_delta["downloads"],
    cuda_upload_bytes=disp_delta["upload_bytes"],
    cuda_download_bytes=disp_delta["download_bytes"],
  )


def run_oom_stress_suite(
  *,
  scale: str = "small",
  backend: str = "c",
  run_cold_1nn: bool = False,
  auto_budget: bool = False,
) -> list[CaseRecord]:
  """Run all out-of-core validation cases with strict numerical assertions.

  ``scale="small"`` runs a fast local deterministic fixture (~4-8 MiB inputs
  under a ~512 KiB budget, forcing uneven multi-chunk streaming with short final
  chunks). ``scale="t4_16gb"`` runs the full 20-36 GB stress suite under a
  budget sized for a physical 16 GB Tesla T4. ``auto_budget=True`` exercises
  ``memory_budget="auto"`` with zero explicit ``vram_budget_bytes``.
  """
  _ensure_numpy()
  import parakeet as par
  from parakeet.backends.cuda import cuda_allocator_stats, override_cuda_mem_info, query_cuda_mem_info
  from parakeet.transforms.memory_budget import estimate_peak_footprint, run_with_vram_budget

  if scale == "t4_16gb":
    budget = 3 * 1024**3  # 3 GiB strict budget on 16 GB T4
    n_map, d_map, d_out = 40_000_000, 128, 16  # 20.48 GB input
    n_red, d_red = 40_000_000, 128
    n_xty, d_xty, k_xty = 25_000_000, 128, 32  # 12.8 GB + 3.2 GB
    n_scan = 5_000_000_003  # 20 GB int32 (non-multiple for uneven tail)
    n_sm, d_sm = 30_000_003, 128
    n_mlp, d_in, d_hid, d_mlp_out = 39_062_503, 128, 32, 16  # ~20 GB X
    n_q, n_r, d_nn = 140_625_003, 512, 32  # ~18 GB Q x 512 R
    n_scatter = 2_000_000_003  # ~24 GB (int64 idx + float32 vals)
    n_filter = 5_000_000_003  # ~20 GB float32
  else:
    # Deterministic local fixture: prime/uneven leading extents guarantee a short final chunk!
    budget = 512 * 1024  # 512 KiB
    n_map, d_map, d_out = 10_003, 64, 16  # ~2.56 MiB
    n_red, d_red = 10_003, 64
    n_xty, d_xty, k_xty = 8_003, 64, 16
    n_scan = 400_003  # ~1.6 MiB int32
    n_sm, d_sm = 4_003, 64  # ~1.0 MiB
    n_mlp, d_in, d_hid, d_mlp_out = 10_003, 64, 16, 8  # ~2.56 MiB
    n_q, n_r, d_nn = 6_003, 129, 32  # non-multiple of 64 R=129!
    n_scatter = 160_003  # ~1.92 MiB (int64 idx + float32 vals)
    n_filter = 200_003  # ~0.8 MiB float32 (~3.2 MiB worst-case with idx + out)

  real_cuda = backend == "cuda" and os.environ.get("PARAKEET_CUDA_SIMULATE", "0") != "1"
  records: list[CaseRecord] = []

  def _run_case(name: str, jfn, args: tuple, check_fn) -> CaseRecord:
    eff_budget = budget
    if auto_budget and real_cuda:
      info = query_cuda_mem_info()
      if info is not None and info[1] > 0:
        eff_budget = max(1, int(info[0] * 0.80))
    full_peak, chunk_sz, n_chunks, tail_chunk, unk = _predict_chunk_plan(jfn, args, backend, eff_budget)
    assert chunk_sz > 0, f"{name}: failed to choose chunk size for budget={eff_budget}"
    assert n_chunks >= 2, f"{name}: expected >=2 chunks (got {n_chunks}, full_peak={full_peak}, budget={eff_budget})"
    assert tail_chunk != chunk_sz or (args[0].shape[0] % chunk_sz == 0), f"{name}: invalid tail_chunk"
    spec = jfn.specialize(*args)
    from parakeet.transforms.memory_budget import _spec_max_device_chunks

    cands = [isinstance(a, np.ndarray) and a.ndim >= 1 and a.shape[0] == args[0].shape[0] for a in args]
    sample_args = [a[:chunk_sz] if m else a for a, m in zip(args, cands, strict=True)]
    chunk_peak = estimate_peak_footprint(
      spec.function, sample_args, max_device_chunks=_spec_max_device_chunks(spec)
    ).peak_bytes
    assert chunk_peak <= eff_budget, f"{name}: chunk_peak={chunk_peak} > budget={eff_budget}"

    alloc_before = cuda_allocator_stats()
    disp_before = _cuda_dispatch_counters(backend)
    t0 = time.perf_counter()
    with _VramPeakMonitor(enabled=real_cuda) as mon:
      if auto_budget:
        if real_cuda:
          with par.options(memory_budget="auto", vram_budget_bytes=0, backend=backend):
            got = jfn(*args)
        else:
          sim_free = int(budget / 0.80)
          with override_cuda_mem_info(lambda: (sim_free, sim_free * 2)):
            with par.options(memory_budget="auto", vram_budget_bytes=0, backend=backend):
              got = run_with_vram_budget(jfn, args, backend, auto_mode=True)
      else:
        with par.options(vram_budget_bytes=budget, backend=backend):
          got = jfn(*args)
    elapsed = time.perf_counter() - t0
    alloc_after = cuda_allocator_stats()
    disp_delta = _diff_dispatch_counters(disp_before, _cuda_dispatch_counters(backend))

    status = _verify_physical_vram_cap(name, mon, eff_budget, PERMITTED_RUNTIME_OVERHEAD_BYTES)
    per_chunk_elems = max(chunk_sz, int(args[0].size // max(n_chunks, 1)))
    require_gpu = backend == "cuda" and (scale != "small" or par.config.device_threshold <= per_chunk_elems)
    _verify_cuda_dispatch(name, backend, disp_delta, required=require_gpu)
    check_fn(got, chunk_sz, args)
    rec = CaseRecord(
      name=name,
      status=status,
      elapsed_s=elapsed,
      extent=int(args[0].shape[0]),
      chunk_sz=chunk_sz,
      num_chunks=n_chunks,
      tail_chunk=tail_chunk,
      predicted_full_bytes=full_peak,
      predicted_chunk_bytes=chunk_peak,
      budget_bytes=eff_budget,
      permitted_overhead_bytes=PERMITTED_RUNTIME_OVERHEAD_BYTES,
      unknown_allocs=unk,
      allocator_before=alloc_before,
      allocator_peak=dict(mon.allocator_peak),
      allocator_after=alloc_after,
      baseline_device_used_bytes=mon.baseline_used_bytes,
      vram_peak_bytes=mon.peak_used_bytes,
      peak_delta_bytes=mon.peak_delta_bytes,
      vram_total_bytes=mon.total_bytes,
      poll_interval_s=mon.poll_interval_s,
      sample_count=mon.sample_count,
      monitor_errors=tuple(mon.errors),
      host_input_bytes=_host_input_bytes(args),
      cuda_launches=disp_delta["launches"],
      cuda_vendor_calls=disp_delta["vendor_calls"],
      cuda_uploads=disp_delta["uploads"],
      cuda_downloads=disp_delta["downloads"],
      cuda_upload_bytes=disp_delta["upload_bytes"],
      cuda_download_bytes=disp_delta["download_bytes"],
    )
    records.append(rec)
    return rec

  # Case 1: Pointwise map with boundary + tail checks
  rng = np.random.default_rng(27201)
  x1 = _make_nonuniform_matrix(n_map, d_map, seed=27201)
  w1 = (rng.normal(size=(d_map, d_out)) * 0.2).astype(np.float32)
  j_map = par.jit(_affine_relu_map, backend=backend)

  def _chk_map(got, csz, case_args):
    x_in, w_in = case_args
    got_np = np.asarray(got)
    assert got_np.shape == (n_map, d_out)
    probes = _boundary_probe_indices(n_map, csz, margin=4)
    ref_p = np.maximum(x_in[probes].astype(np.float64) @ w_in.astype(np.float64), 0.0).astype(np.float32)
    np.testing.assert_allclose(got_np[probes], ref_p, rtol=1e-4, atol=1e-4)

  _run_case("case1_affine_relu_map", j_map, (x1, w1), _chk_map)
  del x1

  # Case 2: Sum-of-squares reduction
  x2 = _make_nonuniform_matrix(n_red, d_red, seed=27202)
  j_red = par.jit(_sum_sq_reduce, backend=backend)

  def _chk_red(got, _csz, case_args):
    (x_in,) = case_args
    ref = 0.0
    for s in range(0, n_red, 8192):
      xb = x_in[s : min(s + 8192, n_red)].astype(np.float64)
      ref += float(np.sum(xb * xb))
    # Summing 5.12B float32 values in float32 incurs ~1.5e-3 rounding drift vs float64
    tol = 5e-3 if scale == "t4_16gb" else 1e-3
    np.testing.assert_allclose(float(got), ref, rtol=tol, atol=1e-2)

  _run_case("case2_sum_sq_reduce", j_red, (x2,), _chk_red)
  del x2

  # Case 3: X.T @ Y (transposed axis-0 reduction)
  x3 = _make_nonuniform_matrix(n_xty, d_xty, seed=27203)
  y3 = _make_nonuniform_matrix(n_xty, k_xty, seed=27204)
  j_xty = par.jit(_xty_reduce, backend=backend)

  def _chk_xty(got, _csz, case_args):
    x_in, y_in = case_args
    ref = np.zeros((d_xty, k_xty), dtype=np.float64)
    for s in range(0, n_xty, 8192):
      e = min(s + 8192, n_xty)
      ref += x_in[s:e].astype(np.float64).T @ y_in[s:e].astype(np.float64)
    np.testing.assert_allclose(np.asarray(got), ref.astype(np.float32), rtol=1e-3, atol=1e-2)

  _run_case("case3_xty_reduce", j_xty, (x3, y3), _chk_xty)
  del x3, y3

  # Case 4: Exact bounded periodic int32 prefix scan across chunk boundaries & uneven tail
  a4, pat4 = _make_periodic_i32(n_scan)
  j_scan = par.jit(_prefix_sum_i32, backend=backend)

  def _chk_scan(got, csz, _case_args):
    got_np = np.asarray(got)
    assert got_np.shape == (n_scan,)
    probes = _boundary_probe_indices(n_scan, csz, margin=4)
    expected = _exact_periodic_prefix_sum_at(probes, pat4)
    np.testing.assert_array_equal(got_np[probes], expected)

  _run_case("case4_periodic_int32_scan", j_scan, (a4,), _chk_scan)
  del a4

  # Case 5: 2D Softmax across chunk boundaries & uneven tail
  x5 = _make_nonuniform_matrix(n_sm, d_sm, seed=27205)
  j_sm = par.jit(_softmax_2d, backend=backend)

  def _chk_sm(got, csz, case_args):
    (x_in,) = case_args
    got_np = np.asarray(got)
    assert got_np.shape == (n_sm, d_sm)
    probes = _boundary_probe_indices(n_sm, csz, margin=4)
    xp = x_in[probes].astype(np.float64)
    m = np.max(xp, axis=-1, keepdims=True)
    e = np.exp(xp - m)
    ref = (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)
    np.testing.assert_allclose(got_np[probes], ref, rtol=1e-4, atol=1e-4)

  _run_case("case5_softmax_2d", j_sm, (x5,), _chk_sm)
  del x5

  # Case 6: Negative soundness — nonlinear post-mean & batch-coupled ops MUST decline cleanly
  x6 = _make_nonuniform_matrix(n_mlp, d_in, seed=27206)
  w1_6 = (rng.normal(size=(d_in, d_hid)) * 0.1).astype(np.float32)
  w2_6 = (rng.normal(size=(d_hid, d_mlp_out)) * 0.1).astype(np.float32)
  j_exp_mean = par.jit(_exp_mean_bad, backend=backend)
  j_bn_bad = par.jit(_batch_norm_bad, backend=backend)

  disp_neg_before = _cuda_dispatch_counters(backend)
  t0 = time.perf_counter()
  with par.options(vram_budget_bytes=budget, backend=backend):
    declined_exp_mean = False
    try:
      j_exp_mean(x6)
    except MemoryError:
      declined_exp_mean = True
    assert declined_exp_mean, "exp(mean(x)) MUST decline under tight vram_budget_bytes!"

    declined_bn = False
    try:
      j_bn_bad(x6)
    except MemoryError:
      declined_bn = True
    assert declined_bn, "batch_norm(x) MUST decline under tight vram_budget_bytes!"
  disp_neg_delta = _diff_dispatch_counters(disp_neg_before, _cuda_dispatch_counters(backend))
  records.append(
    CaseRecord(
      name="case6_negative_soundness",
      status="EXPECTED_REFUSAL",
      elapsed_s=time.perf_counter() - t0,
      extent=n_mlp,
      chunk_sz=0,
      num_chunks=0,
      tail_chunk=0,
      predicted_full_bytes=0,
      predicted_chunk_bytes=0,
      budget_bytes=budget,
      permitted_overhead_bytes=PERMITTED_RUNTIME_OVERHEAD_BYTES,
      unknown_allocs=(),
      allocator_before=cuda_allocator_stats(),
      allocator_peak={},
      allocator_after=cuda_allocator_stats(),
      baseline_device_used_bytes=0,
      vram_peak_bytes=0,
      peak_delta_bytes=0,
      vram_total_bytes=0,
      poll_interval_s=0.0,
      sample_count=0,
      monitor_errors=(),
      host_input_bytes=_host_input_bytes((x6,)),
      cuda_launches=disp_neg_delta["launches"],
      cuda_vendor_calls=disp_neg_delta["vendor_calls"],
      cuda_uploads=disp_neg_delta["uploads"],
      cuda_downloads=disp_neg_delta["downloads"],
      cuda_upload_bytes=disp_neg_delta["upload_bytes"],
      cuda_download_bytes=disp_neg_delta["download_bytes"],
    )
  )

  # Case 7: 2-stage MLP VJP par.grad wrt (W1, W2) — check BOTH dw1 and dw2 against independent NumPy!
  sum_grad_fn = par.grad(_mlp_sum_loss, argnum=(1, 2))

  @par.jit(backend=backend)
  def j_mlp_grad(x, w1_p, w2_p):
    return sum_grad_fn(x, w1_p, w2_p)

  def _chk_mlp_grad(got, _csz, case_args):
    x_in, w1_in, w2_in = case_args
    dw1, dw2 = got
    ref_dw1, ref_dw2 = _numpy_mlp_grad_ref(x_in, w1_in, w2_in)
    # Summing 39M non-negative ReLU activations in float32 approaches 2^23 (ULP=1.0 -> ~0.7% drift vs float64)
    rtol = 1.5e-2 if scale == "t4_16gb" else 1e-3
    np.testing.assert_allclose(np.asarray(dw1), ref_dw1, rtol=rtol, atol=1e-2)
    np.testing.assert_allclose(np.asarray(dw2), ref_dw2, rtol=rtol, atol=1e-2)

  _run_case("case7_mlp_vjp_grad", j_mlp_grad, (x6, w1_6, w2_6), _chk_mlp_grad)

  # Case 7B: Weighted-mean streaming — mean(x, axis=0) & MLP VJP with np.mean loss!
  j_mean0 = par.jit(_mean_axis0, backend=backend)

  def _chk_mean0(got, _csz, case_args):
    (x_in,) = case_args
    ref_sum = np.zeros((d_in,), dtype=np.float64)
    for s in range(0, n_mlp, 8192):
      ref_sum += np.sum(x_in[s : min(s + 8192, n_mlp)].astype(np.float64), axis=0)
    ref_mean = (ref_sum / float(n_mlp)).astype(np.float32)
    tol = 2e-3 if scale == "t4_16gb" else 1e-4
    np.testing.assert_allclose(np.asarray(got), ref_mean, rtol=tol, atol=tol)

  _run_case("case7b_mean_axis0", j_mean0, (x6,), _chk_mean0)

  mean_grad_fn = par.grad(_mlp_mean_loss, argnum=(1, 2))

  @par.jit(backend=backend)
  def j_mlp_mean_grad(x, w1_p, w2_p):
    return mean_grad_fn(x, w1_p, w2_p)

  def _chk_mlp_mean_grad(got, _csz, case_args):
    x_in, w1_in, w2_in = case_args
    dw1, dw2 = got
    ref_dw1_s, ref_dw2_s = _numpy_mlp_grad_ref(x_in, w1_in, w2_in)
    denom = float(n_mlp * d_mlp_out)
    rtol = 1.5e-2 if scale == "t4_16gb" else 1e-3
    np.testing.assert_allclose(
      np.asarray(dw1), (ref_dw1_s.astype(np.float64) / denom).astype(np.float32), rtol=rtol, atol=1e-4
    )
    np.testing.assert_allclose(
      np.asarray(dw2), (ref_dw2_s.astype(np.float64) / denom).astype(np.float32), rtol=rtol, atol=1e-4
    )

  _run_case("case7c_mlp_mean_vjp_grad", j_mlp_mean_grad, (x6, w1_6, w2_6), _chk_mlp_mean_grad)
  del x6

  # Case 8A (WARM): Pairwise 1-NN directly after Cases 1-7 to verify arena eviction prevents starvation!
  rec_warm = run_single_1nn_case(
    n_q=n_q, n_r=n_r, d=d_nn, budget_bytes=budget, backend=backend, case_name="case8a_1nn_warm", auto_budget=auto_budget
  )
  records.append(rec_warm)

  # Case 8B (COLD subprocess): Fresh process 1-NN to isolate retention vs warm run
  if run_cold_1nn:
    cmd = [
      sys.executable,
      str(pathlib.Path(__file__).resolve()),
      "--cold-1nn-only",
      "--scale",
      scale,
      "--backend",
      backend,
    ]
    if auto_budget:
      cmd.append("--auto-budget")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
      raise RuntimeError(f"Cold 1-NN subprocess failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    # Parse last JSON line emitted by cold subprocess
    cold_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("COLD_1NN_JSON:")][-1]
    cold_dict = json.loads(cold_line.removeprefix("COLD_1NN_JSON:"))
    cold_dict["unknown_allocs"] = tuple(cold_dict["unknown_allocs"])
    cold_dict["monitor_errors"] = tuple(cold_dict["monitor_errors"])
    records.append(CaseRecord(**cold_dict))

  # Case 9: Out-of-core IndexScatter histogram (scatter_add) over uneven chunks
  sc_rng = np.random.default_rng(27209)
  sc_idx = sc_rng.integers(0, 128, size=(n_scatter,), dtype=np.int64)
  sc_vals = sc_rng.normal(0.0, 1.0, size=(n_scatter,)).astype(np.float32)
  j_hist = par.jit(_scatter_add_hist, backend=backend)

  def _chk_hist(got, _csz, case_args):
    idx_in, vals_in = case_args
    ref_h = np.zeros(128, dtype=np.float64)
    for s in range(0, n_scatter, 65536):
      e = min(s + 65536, n_scatter)
      np.add.at(ref_h, idx_in[s:e], vals_in[s:e].astype(np.float64))
    atol = 1e-1 if scale == "t4_16gb" else 1e-2
    np.testing.assert_allclose(np.asarray(got), ref_h.astype(np.float32), rtol=2e-3, atol=atol)

  _run_case("case9_scatter_add_hist", j_hist, (sc_idx, sc_vals), _chk_hist)
  del sc_idx, sc_vals

  # Case 10: Out-of-core IndexFilter (`x[x > 0.5]`) over uneven chunks
  flt_rng = np.random.default_rng(27210)
  flt_x = flt_rng.normal(0.0, 1.0, size=(n_filter,)).astype(np.float32)
  j_flt = par.jit(_filter_gt_thresh, backend=backend)

  def _chk_flt(got, _csz, case_args):
    (x_in,) = case_args
    got_np = np.asarray(got)
    ref_parts = []
    for s in range(0, n_filter, 65536):
      xb = x_in[s : min(s + 65536, n_filter)]
      ref_parts.append(xb[xb > np.float32(0.5)])
    ref_np = np.concatenate(ref_parts, axis=0)
    np.testing.assert_array_equal(got_np, ref_np)

  _run_case("case10_filter_gt_thresh", j_flt, (flt_x,), _chk_flt)
  del flt_x

  return records


def _format_records(records: list[CaseRecord]) -> str:
  gib = 1024**3
  mib = 1024**2
  n_pass = sum(1 for r in records if r.status == "PASS")
  n_refusal = sum(1 for r in records if r.status == "EXPECTED_REFUSAL")
  n_fail = len(records) - n_pass - n_refusal
  lines = [f"=== Out-of-Core OOM Stress Summary ({n_pass} passed, {n_refusal} expected_refusal, {n_fail} failed) ==="]
  for r in records:
    lines.append(
      f"  [{r.status}] {r.name:30s} time={r.elapsed_s:6.2f}s "
      f"extent={r.extent} chunk={r.chunk_sz} (n={r.num_chunks}, tail={r.tail_chunk}) "
      f"host_in={r.host_input_bytes / mib:.1f}MiB "
      f"pred_unchunked={r.predicted_full_bytes / mib:.1f}MiB pred_chunk={r.predicted_chunk_bytes / mib:.1f}MiB "
      f"vram_delta={r.peak_delta_bytes / gib:.2f}GiB (base={r.baseline_device_used_bytes / gib:.2f}GiB, "
      f"peak={r.vram_peak_bytes / gib:.2f}GiB, budget={r.budget_bytes / gib:.2f}GiB, "
      f"cap={(r.budget_bytes + r.permitted_overhead_bytes) / gib:.2f}GiB, "
      f"dev_total={r.vram_total_bytes / mib:.0f}MiB, "
      f"samples={r.sample_count}@{r.poll_interval_s * 1000:.0f}ms) "
      f"gpu(launches={r.cuda_launches}, vendor={r.cuda_vendor_calls}, "
      f"up={r.cuda_uploads}/{r.cuda_upload_bytes / mib:.1f}MiB, "
      f"down={r.cuda_downloads}/{r.cuda_download_bytes / mib:.1f}MiB) "
      f"hwm(arena={r.allocator_peak.get('parakeet_arena_bytes', 0) / mib:.1f}MiB, "
      f"fl={r.allocator_peak.get('parakeet_freelist_bytes', 0) / mib:.1f}MiB, "
      f"cupy={r.allocator_peak.get('cupy_total_bytes', 0) / mib:.1f}MiB) "
      f"after(arena={r.allocator_after.get('parakeet_arena_bytes', 0) / mib:.1f}MiB, "
      f"fl={r.allocator_after.get('parakeet_freelist_bytes', 0) / mib:.1f}MiB, "
      f"cupy={r.allocator_after.get('cupy_total_bytes', 0) / mib:.1f}MiB)"
    )
  return "\n".join(lines)


# ---------------------------------------------------------------------------
# Optional Modal entry point for physical 16 GB Tesla T4 validation
# ---------------------------------------------------------------------------

try:
  import modal
except ImportError:
  modal = None  # type: ignore[assignment]

if modal is not None:
  REPO = pathlib.Path(__file__).resolve().parents[1]
  IGNORE = [".git", ".venv", "__pycache__", "docs/assets/*.svg", "out", "site", "*.pyc"]
  app = modal.App("parakeet-oom-stress-272")
  gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu24.04", add_python="3.12")
    .apt_install("gcc", "g++", "git")
    .pip_install("numpy>=2.2", "cupy-cuda12x", "ml_dtypes", "pytest")
    .add_local_dir(REPO, remote_path="/opt/parakeet", ignore=IGNORE)
  )

  @app.function(image=gpu_image, gpu="T4", cpu=8, memory=65536, timeout=1800)
  def run_modal_t4_stress(scale: str = "t4_16gb", auto_budget: bool = False) -> list[dict[str, Any]]:
    sys.path.insert(0, "/opt/parakeet")
    os.environ["PYTHONPATH"] = "/opt/parakeet"
    os.environ["PARAKEET_CUDA_SIMULATE"] = "0"
    subprocess.run(["nvidia-smi"], check=False)
    recs = run_oom_stress_suite(scale=scale, backend="cuda", run_cold_1nn=True, auto_budget=auto_budget)
    print(_format_records(recs), flush=True)
    return [asdict(r) for r in recs]

  @app.local_entrypoint()
  def modal_main(scale: str = "t4_16gb", auto_budget: bool = False):
    recs = run_modal_t4_stress.remote(scale=scale, auto_budget=auto_budget)
    print(f"Completed {len(recs)} cases cleanly.")


def _cli() -> int:
  parser = argparse.ArgumentParser(description="Parakeet out-of-core GPU OOM stress & validation harness.")
  parser.add_argument("--local", action="store_true", help="Run local deterministic small fixture")
  parser.add_argument("--scale", choices=("small", "t4_16gb"), default="small")
  parser.add_argument("--backend", default="c")
  parser.add_argument(
    "--auto-budget",
    action="store_true",
    help="Test memory_budget='auto' mode with zero explicit vram_budget_bytes",
  )
  parser.add_argument("--cold-1nn-only", action="store_true", help="Internal flag for cold subprocess 1-NN run")
  args = parser.parse_args()

  if args.cold_1nn_only:
    if args.scale == "t4_16gb":
      rec = run_single_1nn_case(
        n_q=140_625_003,
        n_r=512,
        d=32,
        budget_bytes=3 * 1024**3,
        backend=args.backend,
        case_name="case8b_1nn_cold",
        auto_budget=args.auto_budget,
      )
    else:
      rec = run_single_1nn_case(
        n_q=6_003,
        n_r=129,
        d=32,
        budget_bytes=512 * 1024,
        backend=args.backend,
        case_name="case8b_1nn_cold",
        auto_budget=args.auto_budget,
      )
    print("COLD_1NN_JSON:" + json.dumps(asdict(rec)), flush=True)
    return 0 if rec.status == "PASS" else 1

  recs = run_oom_stress_suite(scale=args.scale, backend=args.backend, run_cold_1nn=True, auto_budget=args.auto_budget)
  print(_format_records(recs))
  return 0 if all(r.status in ("PASS", "EXPECTED_REFUSAL") for r in recs) else 1


if __name__ == "__main__":
  raise SystemExit(_cli())
