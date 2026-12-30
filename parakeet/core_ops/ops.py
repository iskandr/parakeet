"""High-level data-parallel Tier-1 ``@core_op`` library.

All operators here are authored in Parakeet's high-level data-parallel
primitives (never hardcoded scalar allowlists) and declare explicit
fuse-vs-outline policies:

- :func:`core_radix_argsort` (``policy="outlined"``): shape-polymorphic stable
  1-D radix argsort across all numeric dtypes, NaNs, ties, negative values,
  empty arrays, and strided views.
- :func:`core_mat_all_finite` (``policy="outlined"``): 2-D strided finiteness
  check across CPU and CUDA.
- :func:`core_group_index` (``policy="outlined"``): shape-polymorphic unique
  key indexing and group-ordinal mapping ``(unique_keys, group_ids, counts)``.
- :func:`core_online_lse` (``policy="inline"``): single-pass online log-sum-exp
  building block that fuses directly into caller :class:`~parakeet.AlgebraicGraph`
  trees.
- :func:`core_segmented_sum` (``policy="adaptive"``): segmented reduction over
  CSR ``(values, offsets)`` accepting general user-defined combiners; outlines
  by default and inlines when the caller has a fusible producer or consumer and
  body size is within ``max_inline_ops``.
"""

from __future__ import annotations

import numpy as np

from .. import prims
from ..lib.ragged_lib import segmented_reduce
from ..ragged import RaggedArray
from .registry import PrewarmSpec, core_op


@core_op(
  policy="outlined",
  op_id="radix_argsort",
  prewarm_specs=(PrewarmSpec((("*", 1),), targets=("cpu", "cuda")),),
)
def core_radix_argsort(x):
  """Shape-polymorphic stable 1-D radix argsort over arbitrary strided numeric arrays."""
  if x.shape[0] == 0:
    return np.empty(0, dtype=np.int64)
  return np.argsort(x, kind="stable")


@core_op(
  policy="outlined",
  op_id="mat_all_finite",
  prewarm_specs=(PrewarmSpec((("*", 2),), targets=("cpu", "cuda", "metal")),),
)
def core_mat_all_finite(a):
  """Shape-polymorphic 2-D strided finiteness check returning ``True`` iff every element is finite."""
  if a.shape[0] == 0 or a.shape[1] == 0:
    return True
  return bool(np.all(np.isfinite(a)))


@core_op(
  policy="outlined",
  op_id="group_index",
  prewarm_specs=(PrewarmSpec((("*", 1),), targets=("cpu",)),),
)
def core_group_index(keys):
  """Shape-polymorphic key indexing returning ``(unique_keys, group_ids, counts)``.

  - ``unique_keys``: sorted unique keys (with floating-point NaNs grouped together).
  - ``group_ids``: ``int64`` group ordinal in ``0..G-1`` for each input key.
  - ``counts``: ``int64`` cardinality of each group ``0..G-1``.
  """
  if keys.shape[0] == 0:
    return np.empty(0, dtype=keys.dtype), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
  return np.unique(keys, return_inverse=True, return_counts=True)


@core_op(policy="inline", op_id="online_lse")
def core_online_lse(x):
  """Single-pass online log-sum-exp along the last axis, designed to fuse into caller graphs."""
  if x.shape[-1] == 0:
    if x.ndim == 1:
      return x.dtype.type(-np.inf)
    return np.full(x.shape[:-1], -np.inf, dtype=x.dtype)
  zero = x.dtype.type(0.0)
  m = np.max(x, axis=-1, keepdims=True)
  m_safe = np.where(np.isfinite(m), m, zero)
  s = np.sum(np.exp(x - m_safe), axis=-1)
  if x.ndim == 1:
    return m_safe[0] + np.log(s)
  return np.squeeze(m_safe, axis=-1) + np.log(s)


@core_op(
  policy="adaptive",
  op_id="segmented_sum",
  max_inline_ops=4,
  prewarm_specs=(PrewarmSpec((("*", 1), ("int64", 1)), targets=("cpu",)),),
)
def core_segmented_sum(values, offsets, op=prims.add, init=None):
  """Adaptive CSR segmented reduction (defaults to additive sum, accepts any user combiner ``op``).

  Outlines into ``PARAKEET_CACHE_DIR/core/core_ops/`` by default; inlines into
  the caller when a provably fusible producer or consumer exists and the body
  is within ``max_inline_ops``.
  """
  if init is None:
    return segmented_reduce(op, RaggedArray(values, offsets), init=0)
  return segmented_reduce(op, RaggedArray(values, offsets), init=init)


__all__ = [
  "core_group_index",
  "core_mat_all_finite",
  "core_online_lse",
  "core_radix_argsort",
  "core_segmented_sum",
]
