"""Explicit NumPy wrapper submodule for Parakeet.

All functions, ufuncs, dtypes, and submodules (:data:`linalg`, :data:`random`)
exported here are compiled natively inside ``@par.jit`` (and run as standard
NumPy outside ``@par.jit``).

Inside ``@par.jit``, you may import either ``import numpy as np`` or
``import parakeet.numpy as pnp``; both resolve to the exact same staged
implementations in ``parakeet/lib/{numpy_lib,linalg_lib,random_lib,complex_lib}.py``.

API versioning policy
---------------------
* **Canonical contract:** NumPy 2.x (NEP 50 weak-scalar promotion) and the
  Python Array API standard.
* **Cross-version parameters:** renamed or newly added optional NumPy kwargs
  (such as ``reshape(shape= / newshape=)``, ``clip(min=/max= / a_min=/a_max=)``,
  ``std/var(correction= / ddof=)``, and no-op defaults like ``device=None`` or
  ``copy=None``) are normalized via lightweight ``aliases`` / ``compat_defaults``
  declarations on :func:`parakeet.lib.core.register`.
* **Newer function aliases:** Array API aliases added in newer NumPy 2.x
  releases (``concat``, ``cumulative_sum``, ``cumulative_prod``,
  ``matrix_transpose``, ``acos``/``asin``/``atan``, ``pow``, etc.) are
  registered conditionally via ``getattr(np, name, None)``.
"""

from __future__ import annotations

import types as _types

import numpy as _np

from . import lib as _lib
from . import prims as _prims

# NumPy kwargs accepted by NumPy that Parakeet does not yet implement.
UNSUPPORTED_KWARGS: dict[str, str] = {
  "out": "in-place output buffer kwarg on ufuncs and reductions (use explicit slice assignment)",
  "where": "ufunc-level where= mask kwarg (use np.where(mask, f(x), default) or par.filter_reduce)",
  "order": "memory layout kwarg ('C'/'F'/'A'/'K') on constructors and reshape",
  "subok": "ndarray subclass preservation kwarg",
  "casting": "ufunc casting policy kwarg",
  "initial (non-scalar)": "array-valued initial= on reductions",
  "like": "NEP 35 __array_function__ dispatch kwarg",
}

UNSUPPORTED_SUBMODULES: dict[str, str] = {
  "numpy.fft": "not built in (see examples/fft.py for a compiled radix-2 Cooley-Tukey FFT)",
  "numpy.ma": "use parakeet.arrow.MaskedArray(data, valid) instead",
  "numpy.polynomial": "not built in (evaluate polynomials directly in compiled code)",
  "numpy.char / numpy.strings": "use uint8 arrays, RaggedArray[uint8], par.Alphabet, and par.split_bytes",
  "numpy.datetime64 / timedelta64": "not built in (pass integer epoch timestamps)",
}


def _collect_supported(mod, exclude: set[str] | None = None) -> list[str]:
  found: list[str] = []
  skip = exclude or set()
  for name in dir(mod):
    if name.startswith("_") or name in skip:
      continue
    obj = getattr(mod, name)
    try:
      ok = _lib.lookup(obj) is not None
    except TypeError:
      ok = False
    if ok:
      found.append(name)
  return sorted(found)


# Populate module-level re-exports directly from the live staged registry so
# parakeet.numpy stays 100% synchronized with what @par.jit compiles.
_DTYPES = (
  "bool_",
  "int8",
  "int16",
  "int32",
  "int64",
  "uint8",
  "uint16",
  "uint32",
  "uint64",
  "float32",
  "float64",
  "complex64",
  "complex128",
  "dtype",
  "inf",
  "nan",
  "pi",
  "e",
  "newaxis",
)

_UFUNC_NAMES = sorted({u.__name__ for u in _prims.BY_NUMPY})
_FUNC_NAMES = _collect_supported(_np, exclude=set(_UFUNC_NAMES))
_LINALG_NAMES = _collect_supported(_np.linalg)
_RANDOM_NAMES = _collect_supported(_np.random)

for _n in (*_DTYPES, *_UFUNC_NAMES, *_FUNC_NAMES):
  if hasattr(_np, _n):
    globals()[_n] = getattr(_np, _n)

linalg = _types.ModuleType("parakeet.numpy.linalg")
linalg.__doc__ = "Supported subset of ``numpy.linalg`` compiled by Parakeet."
for _n in _LINALG_NAMES:
  setattr(linalg, _n, getattr(_np.linalg, _n))
linalg.__all__ = list(_LINALG_NAMES)

random = _types.ModuleType("parakeet.numpy.random")
random.__doc__ = "Supported subset of ``numpy.random`` compiled by Parakeet."
for _n in _RANDOM_NAMES:
  setattr(random, _n, getattr(_np.random, _n))
random.__all__ = list(_RANDOM_NAMES)


API_BASELINE: dict[str, str] = {
  "library": "numpy",
  "target_api": "NumPy 2.0+ (NEP 50) & Python Array API",
  "version_strategy": "Conditional getattr registration + lightweight aliases/compat_defaults in parakeet.lib.core.register",
}


SUPPORTED_OPERATIONS = {
  "ufuncs": list(_UFUNC_NAMES),
  "functions": list(_FUNC_NAMES),
  "linalg": list(_LINALG_NAMES),
  "random": list(_RANDOM_NAMES),
}
UNSUPPORTED_OPERATIONS = {**UNSUPPORTED_SUBMODULES, **UNSUPPORTED_KWARGS}


def api_info() -> dict[str, str]:
  """Return the NumPy API baseline and cross-version compatibility contract."""
  return dict(API_BASELINE)


def supported() -> dict[str, list[str]]:
  """Return every compiled NumPy ufunc, function, ``linalg``, and ``random`` entry."""
  return {group: list(names) for group, names in SUPPORTED_OPERATIONS.items()}


def unsupported_kwargs() -> dict[str, str]:
  """Return NumPy keyword arguments not yet implemented in Parakeet."""
  return dict(UNSUPPORTED_KWARGS)


def unsupported_submodules() -> dict[str, str]:
  """Return NumPy submodules not supported in Parakeet, with alternatives."""
  return dict(UNSUPPORTED_SUBMODULES)


__all__ = sorted(
  {
    *_DTYPES,
    *_UFUNC_NAMES,
    *_FUNC_NAMES,
    "API_BASELINE",
    "SUPPORTED_OPERATIONS",
    "UNSUPPORTED_OPERATIONS",
    "UNSUPPORTED_KWARGS",
    "UNSUPPORTED_SUBMODULES",
    "api_info",
    "linalg",
    "random",
    "supported",
    "unsupported_kwargs",
    "unsupported_submodules",
  }
)
