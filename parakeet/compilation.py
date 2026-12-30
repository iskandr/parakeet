"""Wall-clock accounting for specialization and deferred CUDA preparation."""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from time import perf_counter

# A first call can compile several specializations, including nested ones.
# Observers live only for the requested scope. Warm dispatch never consults them.
_observers: ContextVar[tuple[_Timings, ...]] = ContextVar("compilation_observers", default=())
_cache_events: ContextVar[list[str] | None] = ContextVar("cuda_cache_events", default=None)
_lock = threading.Lock()

# Global Tier-1 @core_op compilation & cache counters (protected by _lock).
core_op_compile_count: int = 0
core_op_cache_hits: int = 0
core_op_cache_misses: int = 0
core_op_inline_count: int = 0
core_op_outline_count: int = 0


def reset_core_op_stats() -> None:
  """Reset global Tier-1 ``@core_op`` compile and cache hit/miss counters."""
  global core_op_compile_count, core_op_cache_hits, core_op_cache_misses
  global core_op_inline_count, core_op_outline_count
  with _lock:
    core_op_compile_count = 0
    core_op_cache_hits = 0
    core_op_cache_misses = 0
    core_op_inline_count = 0
    core_op_outline_count = 0


def get_core_op_stats() -> dict[str, int]:
  """Return a snapshot of global Tier-1 ``@core_op`` compile and cache counters."""
  with _lock:
    return {
      "core_op_compile_count": core_op_compile_count,
      "core_op_cache_hits": core_op_cache_hits,
      "core_op_cache_misses": core_op_cache_misses,
      "core_op_inline_count": core_op_inline_count,
      "core_op_outline_count": core_op_outline_count,
    }


def record_core_op_event(event: str) -> None:
  """Record a Tier-1 ``@core_op`` event (``'compile'``, ``'hit'``, ``'miss'``, ``'inline'``, ``'outline'``)."""
  global core_op_compile_count, core_op_cache_hits, core_op_cache_misses
  global core_op_inline_count, core_op_outline_count
  with _lock:
    if event == "compile":
      core_op_compile_count += 1
    elif event == "hit":
      core_op_cache_hits += 1
    elif event == "miss":
      core_op_cache_misses += 1
    elif event == "inline":
      core_op_inline_count += 1
    elif event == "outline":
      core_op_outline_count += 1
    for observer in _observers.get():
      if observer.active:
        observer.cache[f"core_op_{event}"] += 1


def _elapsed(spans: list[tuple[float, float]]) -> float:
  """Length of the union, even when concurrent calls finish out of order."""
  end = float("-inf")
  seconds = 0.0
  for start, stop in sorted(spans):
    seconds += max(0.0, stop - max(start, end))
    end = max(end, stop)
  return seconds


class _Timings:
  def __init__(self):
    self.active = True
    self.host: list[tuple[float, float]] = []
    self.cuda: list[tuple[float, float]] = []
    self.spec_disk_load: list[tuple[float, float]] = []
    self.cache: Counter[str] = Counter()

  def summary(self) -> dict[str, float | int]:
    host = _elapsed(self.host)
    combined = _elapsed(self.host + self.cuda)
    disk_load = _elapsed(self.spec_disk_load)
    return {
      "total_compile_ms": round(host * 1000, 3),
      "deferred_cuda_ms": round((combined - host) * 1000, 3),
      "combined_compile_ms": round(combined * 1000, 3),
      "specializations": len(self.host),
      "cuda_preparations": len(self.cuda),
      "cuda_kernel_cache_hits": self.cache["kernel_hit"],
      "cuda_binary_cache_hits": self.cache["binary_hit"],
      "cuda_binary_cache_misses": self.cache["binary_miss"],
      "core_op_compile_count": self.cache["core_op_compile"],
      "core_op_cache_hits": self.cache["core_op_hit"],
      "core_op_cache_misses": self.cache["core_op_miss"],
      "spec_disk_cache_hits": self.cache["spec_disk_hit"],
      "spec_disk_cache_misses": self.cache["spec_disk_miss"],
      "spec_disk_cache_load_ms": round(disk_load * 1000, 3),
    }


@contextmanager
def measure_compilation() -> Iterator[dict[str, float | int]]:
  """Measure compilation work triggered inside a block, including deferred CUDA work.

  The dictionary is populated on exit. Times are wall-clock milliseconds.
  Overlapping intervals count once. Calls reusing an already prepared
  specialization contribute zero. This measures work in the current context
  and includes the time spent waiting for the compiler's parallel workers.
  """
  stats = _Timings()
  result = {}
  token = _observers.set((*_observers.get(), stats))
  try:
    yield result
  finally:
    _observers.reset(token)
    with _lock:
      result.update(stats.summary())
      # A task created inside the scope can keep a copied context indefinitely.
      stats.active = False
      stats.host.clear()
      stats.cuda.clear()
      stats.spec_disk_load.clear()
      stats.cache.clear()


def record_spec_disk_hit(start: float, stop: float, spec=None) -> None:
  """Record a frontend ``@par.jit`` specialization disk cache hit and load span."""
  with _lock:
    if spec is not None:
      stats = getattr(spec, "_compilation", None)
      if stats is not None:
        stats.spec_disk_load.append((start, stop))
        stats.cache["spec_disk_hit"] += 1
        spec.compile_phases_ms.update(stats.summary())
    for observer in _observers.get():
      if observer.active:
        observer.spec_disk_load.append((start, stop))
        observer.cache["spec_disk_hit"] += 1


def record_spec_disk_miss(spec=None) -> None:
  """Record a frontend ``@par.jit`` specialization disk cache miss."""
  with _lock:
    if spec is not None:
      stats = getattr(spec, "_compilation", None)
      if stats is not None:
        stats.cache["spec_disk_miss"] += 1
        spec.compile_phases_ms.update(stats.summary())
    for observer in _observers.get():
      if observer.active:
        observer.cache["spec_disk_miss"] += 1


def record_specialization(spec, start: float, stop: float, *, disk_hit: bool = False, disk_miss: bool = False) -> None:
  stats = _Timings()
  stats.host.append((start, stop))
  if disk_hit:
    stats.spec_disk_load.append((start, stop))
    stats.cache["spec_disk_hit"] += 1
  if disk_miss:
    stats.cache["spec_disk_miss"] += 1
  spec._compilation = stats
  spec.compile_phases_ms.update(stats.summary())
  with _lock:
    for observer in _observers.get():
      if observer.active:
        observer.host.append((start, stop))
        if disk_hit:
          observer.spec_disk_load.append((start, stop))
          observer.cache["spec_disk_hit"] += 1
        if disk_miss:
          observer.cache["spec_disk_miss"] += 1


def cache_worker_initializer():
  """Let a module's private compiler pool report cache lookups to its caller."""
  return partial(_cache_events.set, _cache_events.get())


def record_cache_event(event: str) -> None:
  events = _cache_events.get()
  if events is not None:
    events.append(event)


@contextmanager
def cuda_preparation(spec):
  """Time the outer driver call, never the sum of its individual chunk builds."""
  events: list[str] = []
  token = _cache_events.set(events)
  start = perf_counter()
  try:
    yield
  finally:
    span = (start, perf_counter())
    _cache_events.reset(token)
    # Another thread may be preparing the same specialization concurrently.
    with _lock:
      stats = getattr(spec, "_compilation", None)
      if stats is not None:
        stats.cuda.append(span)
        stats.cache.update(events)
        spec.compile_phases_ms.update(stats.summary())
      for observer in _observers.get():
        if observer.active:
          observer.cuda.append(span)
          observer.cache.update(events)
