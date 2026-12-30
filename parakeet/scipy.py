"""Explicit SciPy wrapper submodule for Parakeet (zero SciPy install required).

Provides compiled SciPy-compatible routines organized into SciPy's standard
submodule hierarchy, lowering directly onto Parakeet's core primitives and
algebraic optimizations:

* :data:`special`: ``digamma``, ``erf``, ``erfc``, ``gamma``, ``gammaln``,
  ``expit``, ``logit``, ``logsumexp``, ``softmax``, ``ndtr``, ``xlogy``
* :data:`linalg`: ``cholesky``, ``det``, ``eigh``, ``eigvalsh``, ``inv``,
  ``lstsq``, ``norm``, ``pinv``, ``qr``, ``solve``, ``svd``
* :data:`spatial` (``spatial.distance``): ``cdist``, ``pdist`` (compile via
  indexified pairwise reductions instead of allocating Python loops)
* :data:`signal`: ``lfilter`` (1st-order IIR triggers Parakeet's chunkwise
  parallel affine scan)

Every function works both inside ``@par.jit`` (inlined and fused with
surrounding array math) and directly from ordinary Python. If ``scipy`` is
installed in the user's environment, matching ``scipy.*`` callables are also
registered automatically for compilation inside ``@par.jit``.
"""

from __future__ import annotations

import math as _math
import types as _types

import numpy as _np

from . import prims as _prims
from .lib.core import register as _register
from .lib.core import source as _source

# ---------------------------------------------------------------------------
# parakeet.scipy.special
# ---------------------------------------------------------------------------


def _unary_special(math_fn, ufunc_name: str, x):
  if _np.ndim(x) == 0:
    val = math_fn(float(x))
    if isinstance(x, _np.floating) and x.dtype == _np.float32:
      return _np.float32(val)
    return val
  arr = _np.asarray(x)
  out_dt = _np.float32 if arr.dtype == _np.float32 else _np.float64
  flat = [math_fn(float(v)) for v in arr.ravel()]
  return _np.asarray(flat, dtype=out_dt).reshape(arr.shape)


def erf(x):
  """Error function (preserves ``float32``; compiled via ``prims.UFUNCS['erf']``)."""
  return _unary_special(_math.erf, "erf", x)


def erfc(x):
  """Complementary error function ``1 - erf(x)`` (preserves ``float32``)."""
  return _unary_special(_math.erfc, "erfc", x)


def _safe_gamma_scalar(v: float) -> float:
  if _math.isnan(v):
    return float("nan")
  if v == 0.0:
    return _math.copysign(float("inf"), v)
  if _math.isinf(v):
    return float("inf") if v > 0.0 else float("nan")
  if v < 0.0 and v == _math.floor(v):
    return float("nan")
  try:
    return _math.gamma(v)
  except OverflowError:
    return float("inf")
  except ValueError:
    return float("nan")


def _safe_lgamma_scalar(v: float) -> float:
  if _math.isnan(v):
    return float("nan")
  if v <= 0.0 and (_math.isinf(v) or v == _math.floor(v)):
    return float("inf")
  if _math.isinf(v):
    return float("inf")
  try:
    return _math.lgamma(v)
  except ValueError:
    return float("inf")


def gamma(x):
  """Gamma function (preserves ``float32``)."""
  return _unary_special(_safe_gamma_scalar, "tgamma", x)


def gammaln(x):
  """Logarithm of the absolute value of the gamma function (``lgamma``, preserves ``float32``)."""
  return _unary_special(_safe_lgamma_scalar, "lgamma", x)


for _fn_obj, _uf_name, _pub_name in (
  (erf, "erf", "scipy.special.erf"),
  (erfc, "erfc", "scipy.special.erfc"),
  (gamma, "tgamma", "scipy.special.gamma"),
  (gammaln, "lgamma", "scipy.special.gammaln"),
):

  def _make_special_impl(uf_key: str):
    spec = _prims.UFUNCS[uf_key]

    def _impl(el, x):
      return el.apply_ufunc(spec, [x])

    return _impl

  _register(_fn_obj, name=_pub_name)(_make_special_impl(_uf_name))


def expit(x):
  """Logistic sigmoid ``1 / (1 + exp(-x))``."""
  return 1.0 / (1.0 + _np.exp(-x))


def logit(p):
  """Log-odds ``log(p / (1 - p))``."""
  pf = _np.float64(p) if _np.ndim(p) == 0 else p
  return _np.log(pf / (1.0 - pf))


def ndtr(x):
  """Standard normal cumulative distribution function ``0.5 * erfc(-x / sqrt(2))``."""
  return 0.5 * erfc(-x * 0.7071067811865475)


def digamma(x):
  """Digamma (psi) function ``d/dx lgamma(x)`` (preserves ``float32``; differentiable to all orders)."""
  x_arr = _np.float64(x) if _np.ndim(x) == 0 else x
  reflect = x_arr < 0.5
  z0 = _np.where(reflect, 1.0 - x_arr, x_arr)
  use_shift = z0 < 8.0
  z = _np.where(use_shift, z0 + 8.0, z0)
  shift_sum = (
    1.0 / z0
    + 1.0 / (z0 + 1.0)
    + 1.0 / (z0 + 2.0)
    + 1.0 / (z0 + 3.0)
    + 1.0 / (z0 + 4.0)
    + 1.0 / (z0 + 5.0)
    + 1.0 / (z0 + 6.0)
    + 1.0 / (z0 + 7.0)
  )
  corr = _np.where(use_shift, -shift_sum, 0.0)
  inv_z = 1.0 / z
  inv_z2 = inv_z * inv_z
  poly = -1.0 / 12.0 + inv_z2 * (
    1.0 / 120.0
    + inv_z2
    * (
      -1.0 / 252.0
      + inv_z2 * (1.0 / 240.0 + inv_z2 * (-1.0 / 132.0 + inv_z2 * (691.0 / 32760.0 + inv_z2 * (-1.0 / 12.0))))
    )
  )
  psi_pos = _np.log(z) - 0.5 * inv_z + inv_z2 * poly + corr
  rx = _np.where(reflect, x_arr, 0.25)
  pi_c = 3.141592653589793
  refl = pi_c / _np.tan(pi_c * rx)
  res = _np.where(reflect, psi_pos - refl, psi_pos)
  if _np.ndim(x) == 0 and isinstance(x, _np.floating) and x.dtype == _np.float32:
    return _np.float32(res)
  return res


def xlogy(x, y):
  """Compute ``x * log(y)`` returning ``0`` where ``x == 0`` (and ``nan`` when ``y`` is ``nan``)."""
  zero_x = (x == 0) & _np.logical_not(_np.isnan(y))
  safe_y = _np.where(zero_x, 1.0, y)
  return _np.where(zero_x, 0.0, x * _np.log(safe_y))


def logsumexp(a, axis=None, keepdims=False):
  """Numerically stable ``log(sum(exp(a)))`` (handles empty and all-``-inf`` slices without NaN)."""
  if a.size == 0:
    out_dt = _np.float32 if a.dtype == _np.float32 else _np.float64
    if axis is None:
      if keepdims:
        return _np.full((1,) * a.ndim, -_np.inf, dtype=out_dt)
      return out_dt(-_np.inf)
    ax = axis + a.ndim if axis < 0 else axis
    if keepdims:
      shape = a.shape[:ax] + (1,) + a.shape[ax + 1 :]
    else:
      shape = a.shape[:ax] + a.shape[ax + 1 :]
    return _np.full(shape, -_np.inf, dtype=out_dt)
  m = _np.max(a, axis=axis, keepdims=True)
  finite = _np.isfinite(m)
  m_safe = _np.where(finite, m, 0.0)
  expsum = _np.sum(_np.exp(a - m_safe), axis=axis, keepdims=True)
  s = _np.log(_np.where(finite, expsum, 1.0)) + m_safe
  s = _np.where(finite, s, m)
  if keepdims:
    return s
  if axis is None:
    return _np.sum(s)
  return _np.squeeze(s, axis=axis)


def softmax(x, axis=None):
  """Numerically stable ``exp(x) / sum(exp(x))`` along ``axis``."""
  m = _np.max(x, axis=axis, keepdims=True)
  e = _np.exp(x - m)
  return e / _np.sum(e, axis=axis, keepdims=True)


# ---------------------------------------------------------------------------
# parakeet.scipy.linalg helpers
# ---------------------------------------------------------------------------


def cholesky(a, lower=False):
  """Cholesky decomposition matching ``scipy.linalg.cholesky`` (default: upper triangular ``U``)."""
  if lower:
    return _np.linalg.cholesky(a)
  # SciPy reads the upper triangle when lower=False (U^H @ U = A); transposing puts the
  # upper triangle into the lower position and yields L L^H = A^T => U = L^T satisfies U^H U = A.
  return _np.swapaxes(_np.linalg.cholesky(_np.swapaxes(a, -1, -2)), -1, -2)


def qr(a, mode="full"):
  """QR factorization matching ``scipy.linalg.qr`` (default: ``mode='full'``)."""
  if mode == "full":
    return _np.linalg.qr(a, mode="complete")
  if mode == "economic":
    return _np.linalg.qr(a, mode="reduced")
  if mode == "r":
    _, r = _np.linalg.qr(a, mode="complete")
    return (r,)
  raise ValueError(f"unsupported qr mode {mode!r}; supported: full, economic, r")


def lstsq(a, b, cond=None):
  """Linear least-squares matching ``scipy.linalg.lstsq`` residual shape conventions."""
  x, residuals, rank, s = _np.linalg.lstsq(a, b, rcond=-1.0 if cond is None else cond)
  if b.ndim == 1:
    return x, residuals[0] if len(residuals) == 1 else _np.sum(residuals), rank, s
  return x, residuals, rank, s


# ---------------------------------------------------------------------------
# parakeet.scipy.spatial.distance
# ---------------------------------------------------------------------------


def cdist(XA, XB, metric="euclidean"):
  """Pairwise distance matrix between rows of ``XA`` and ``XB``.

  Supported metrics: ``"euclidean"``, ``"sqeuclidean"``, ``"cityblock"``,
  ``"cosine"``. Inside ``@par.jit``, indexification fuses downstream reductions
  (such as ``np.argmin`` or kernel sums) without allocating the full ``M × N``
  distance matrix.
  """
  if XA.dtype.kind != "f":
    XA = XA.astype(_np.float64)
  if XB.dtype.kind != "f":
    XB = XB.astype(_np.float64)
  if metric == "sqeuclidean":
    diff = XA[:, None, :] - XB[None, :, :]
    return _np.sum(diff * diff, axis=2)
  if metric == "euclidean":
    diff = XA[:, None, :] - XB[None, :, :]
    return _np.sqrt(_np.sum(diff * diff, axis=2))
  if metric == "cityblock":
    diff = XA[:, None, :] - XB[None, :, :]
    return _np.sum(_np.abs(diff), axis=2)
  if metric == "cosine":
    na = _np.sqrt(_np.sum(XA * XA, axis=1, keepdims=True))
    nb = _np.sqrt(_np.sum(XB * XB, axis=1, keepdims=True))
    return 1.0 - (XA @ XB.T) / (na @ nb.T)
  raise ValueError(f"unsupported metric {metric!r}; supported: euclidean, sqeuclidean, cityblock, cosine")


def pdist(X, metric="euclidean"):
  """Condensed pairwise distances between rows of ``X`` (length ``N*(N-1)//2``)."""
  full = cdist(X, X, metric=metric)
  n = X.shape[0]
  total = n * (n - 1) // 2
  out = _np.empty(total, dtype=full.dtype)
  k = 0
  for i in range(n):
    for j in range(i + 1, n):
      out[k] = full[i, j]
      k += 1
  return out


# ---------------------------------------------------------------------------
# parakeet.scipy.signal
# ---------------------------------------------------------------------------


def lfilter(b, a, x):
  """1D digital IIR/FIR linear filter ``a[0]*y[n] = sum(b[k]*x[n-k]) - sum(a[k]*y[n-k])``.

  For 1st-order IIR filters (``len(a) == 2, len(b) == 1``), emits a canonical
  affine recurrence ``s = decay * s + gain * x[t]`` that automatically triggers
  Parakeet's chunkwise parallel affine prefix scan across all CPU cores and GPUs.
  """
  n = x.shape[0]
  out_dt = _np.result_type(b, a, x, _np.float32)
  nb = len(b)
  na = len(a)
  zero_f = out_dt.type(0)
  if na == 2 and nb == 1:
    out = _np.empty(n, dtype=out_dt)
    if n > 0:
      a0 = a[0]
      decay = -a[1] / a0
      gain = b[0] / a0
      s = zero_f
      for t in range(n):
        s = decay * s + gain * x[t]
        out[t] = s
    return out
  out = _np.empty(n, dtype=out_dt)
  if n == 0:
    return out
  a0 = a[0]
  for t in range(n):
    acc = zero_f
    for k in range(nb):
      if t >= k:
        acc = acc + b[k] * x[t - k]
    for k in range(1, na):
      if t >= k:
        acc = acc - a[k] * out[t - k]
    out[t] = acc / a0
  return out


# ---------------------------------------------------------------------------
# Submodule namespaces (parakeet.scipy.{special,linalg,spatial,signal})
# ---------------------------------------------------------------------------

special = _types.ModuleType("parakeet.scipy.special")
special.__doc__ = "Supported subset of ``scipy.special`` compiled by Parakeet."
_SPECIAL_FUNCS = {
  "digamma": digamma,
  "erf": erf,
  "erfc": erfc,
  "gamma": gamma,
  "gammaln": gammaln,
  "expit": expit,
  "logit": logit,
  "logsumexp": logsumexp,
  "softmax": softmax,
  "ndtr": ndtr,
  "xlogy": xlogy,
}
for _k, _v in _SPECIAL_FUNCS.items():
  setattr(special, _k, _v)
special.__all__ = sorted(_SPECIAL_FUNCS)

linalg = _types.ModuleType("parakeet.scipy.linalg")
linalg.__doc__ = "Supported subset of ``scipy.linalg`` compiled by Parakeet."
_LINALG_NAMES = ("cholesky", "det", "eigh", "eigvalsh", "inv", "lstsq", "norm", "pinv", "qr", "solve", "svd")
_LINALG_OVERRIDES = {"cholesky": cholesky, "qr": qr, "lstsq": lstsq}
for _n in _LINALG_NAMES:
  setattr(linalg, _n, _LINALG_OVERRIDES.get(_n, getattr(_np.linalg, _n)))
linalg.__all__ = list(_LINALG_NAMES)

_distance = _types.ModuleType("parakeet.scipy.spatial.distance")
_distance.__doc__ = "Supported subset of ``scipy.spatial.distance`` compiled by Parakeet."
_distance.cdist = cdist
_distance.pdist = pdist
_distance.__all__ = ["cdist", "pdist"]

spatial = _types.ModuleType("parakeet.scipy.spatial")
spatial.__doc__ = "Supported subset of ``scipy.spatial`` compiled by Parakeet."
spatial.distance = _distance
spatial.__all__ = ["distance"]

signal = _types.ModuleType("parakeet.scipy.signal")
signal.__doc__ = "Supported subset of ``scipy.signal`` compiled by Parakeet."
signal.lfilter = lfilter
signal.__all__ = ["lfilter"]

UNSUPPORTED_SUBMODULES: dict[str, str] = {
  "scipy.optimize": "not built in (write gradient-based loops with par.value_and_grad inside @par.jit)",
  "scipy.integrate": "not built in (write RK4/trapezoid loops directly in @par.jit)",
  "scipy.interpolate": "not built in (use np.searchsorted + linear/cubic formulas in @par.jit)",
  "scipy.sparse": "use parakeet.RaggedArray (CSR) + par.segmented_* / par.scatter_add",
  "scipy.stats": "not built in (ndtr, erf, gammaln available in parakeet.scipy.special)",
  "scipy.fft": "not built in (see examples/fft.py for a compiled radix-2 FFT)",
  "scipy.ndimage": "not built in (write stencil/convolution maps directly with par.imap)",
  "scipy.cluster": "not built in (see benchmarks/scientific_suite.py for compiled K-means)",
}


_SCIPY_REGISTERED = False


def _register_optional_scipy() -> None:
  """Lazily register matching ``scipy.*`` callables once the user imports SciPy."""
  global _SCIPY_REGISTERED
  if _SCIPY_REGISTERED:
    return
  _SCIPY_REGISTERED = True
  try:
    import scipy.linalg as _sp_linalg
    import scipy.signal as _sp_signal
    import scipy.spatial.distance as _sp_dist
    import scipy.special as _sp_special
  except ImportError:
    return

  from .lib.core import FUNCTIONS as _LIB_FUNCTIONS
  from .lib.core import lookup as _lib_lookup

  for name, fn in _SPECIAL_FUNCS.items():
    target = getattr(_sp_special, name, None)
    if target is None:
      continue
    direct_impl = _LIB_FUNCTIONS.get(fn)
    if direct_impl is not None:
      _register(target, name=f"scipy.special.{name}")(direct_impl)
    else:
      _source(target, name=f"scipy.special.{name}")(fn)
  for name in _LINALG_NAMES:
    target = getattr(_sp_linalg, name, None)
    if target is None:
      continue
    if name in _LINALG_OVERRIDES:
      _source(target, name=f"scipy.linalg.{name}")(_LINALG_OVERRIDES[name])
      continue
    np_target = getattr(_np.linalg, name, None)
    if np_target is not None:
      impl = _lib_lookup(np_target)
      if impl is not None:
        _register(target, name=f"scipy.linalg.{name}")(impl)
  _source(_sp_dist.cdist, name="scipy.spatial.distance.cdist")(cdist)
  _source(_sp_dist.pdist, name="scipy.spatial.distance.pdist")(pdist)
  _source(_sp_signal.lfilter, name="scipy.signal.lfilter")(lfilter)


API_BASELINE: dict[str, str] = {
  "library": "scipy",
  "target_api": "SciPy 1.13+",
  "semantics": "cholesky defaults to lower=False (upper U); special ufuncs preserve float32; signal.lfilter promotes integers to float",
  "version_strategy": "Zero-dependency plain-Python implementations + lazy getattr registration when scipy is imported",
}


SUPPORTED_OPERATIONS = {
  "special": sorted(_SPECIAL_FUNCS),
  "linalg": list(_LINALG_NAMES),
  "spatial.distance": ["cdist", "pdist"],
  "signal": ["lfilter"],
}
UNSUPPORTED_OPERATIONS = UNSUPPORTED_SUBMODULES


def api_info() -> dict[str, str]:
  """Return the SciPy API baseline and compatibility contract."""
  return dict(API_BASELINE)


def supported() -> dict[str, list[str]]:
  """Return every compiled SciPy function grouped by submodule."""
  return {group: list(names) for group, names in SUPPORTED_OPERATIONS.items()}


def unsupported_submodules() -> dict[str, str]:
  """Return SciPy submodules not supported in Parakeet, with alternatives."""
  return dict(UNSUPPORTED_SUBMODULES)


__all__ = [
  "API_BASELINE",
  "SUPPORTED_OPERATIONS",
  "UNSUPPORTED_OPERATIONS",
  "UNSUPPORTED_SUBMODULES",
  "api_info",
  "linalg",
  "signal",
  "spatial",
  "special",
  "supported",
  "unsupported_submodules",
]
