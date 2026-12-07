"""Einops-compatible tensor manipulation helpers for Parakeet.

Provides :func:`rearrange`, :func:`repeat`, and :func:`reduce`, usable both
inside ``@par.jit`` (lowering directly onto Parakeet's zero-copy views and
general data-parallel reductions) and standalone in eager NumPy code without
requiring the optional third-party ``einops`` package.

When the third-party ``einops`` package is imported, ``einops.rearrange``,
``einops.repeat``, and ``einops.reduce`` automatically compile through the
same staged lowering inside ``@par.jit``.
"""

from __future__ import annotations

from .lib.einops_lib import rearrange, reduce, repeat

__all__ = ["rearrange", "reduce", "repeat"]
