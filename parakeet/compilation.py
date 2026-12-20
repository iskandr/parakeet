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
    self.cache: Counter[str] = Counter()

  def summary(self) -> dict[str, float | int]:
    host = _elapsed(self.host)
    combined = _elapsed(self.host + self.cuda)
    return {
      "total_compile_ms": round(host * 1000, 3),
      "deferred_cuda_ms": round((combined - host) * 1000, 3),
      "combined_compile_ms": round(combined * 1000, 3),
      "specializations": len(self.host),
      "cuda_preparations": len(self.cuda),
      "cuda_kernel_cache_hits": self.cache["kernel_hit"],
      "cuda_binary_cache_hits": self.cache["binary_hit"],
      "cuda_binary_cache_misses": self.cache["binary_miss"],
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
      stats.cache.clear()


def record_specialization(spec, start: float, stop: float) -> None:
  stats = _Timings()
  stats.host.append((start, stop))
  spec._compilation = stats
  spec.compile_phases_ms.update(stats.summary())
  with _lock:
    for observer in _observers.get():
      if observer.active:
        observer.host.append((start, stop))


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
