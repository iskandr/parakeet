"""Compiled linear algebra functions (``np.linalg.*``) in Parakeet's Python subset.

Provides self-contained, unboxed ``cholesky``, ``solve``, ``inv``, ``det``,
``qr``, ``eigh`` (cyclic Jacobi), and ``svd`` (one-sided Hestenes Jacobi)
that compile directly into native C / multicore loops with zero ``PyObject``
or external LAPACK dependency, work in both ``float32`` and ``float64``, and
compose inside ``par.parfor`` / ``par.map`` for batched small matrices (such
as 3x3 Kabsch protein superposition).
"""

import numpy as np

from . import adverbs as _adverbs
from .core import register, source

__parakeet_lib__ = True


def _as_float_mat(a):
  if a.ndim != 2:
    raise ValueError("linear algebra routine expects a 2-d array")
  if a.dtype == np.float32:
    return a.copy()
  return a.astype(np.float64)


def _lu_factor(a):
  """In-place LU factorization with partial pivoting; returns ``(lu, piv, sign)``."""
  n = a.shape[0]
  if a.shape[1] != n:
    raise ValueError("matrix must be square")
  lu = _as_float_mat(a)
  piv = np.arange(n, dtype=np.int64)
  sign = 1.0
  for k in range(n):
    best_r = k
    best_v = abs(lu[k, k])
    for r in range(k + 1, n):
      v = abs(lu[r, k])
      if v > best_v:
        best_v = v
        best_r = r
    if best_r != k:
      sign = -sign
      tmp_p = piv[k]
      piv[k] = piv[best_r]
      piv[best_r] = tmp_p
      for c in range(n):
        tmp = lu[k, c]
        lu[k, c] = lu[best_r, c]
        lu[best_r, c] = tmp
    piv_val = lu[k, k]
    if piv_val == 0.0:
      continue
    for r in range(k + 1, n):
      factor = lu[r, k] / piv_val
      lu[r, k] = factor
      for c in range(k + 1, n):
        lu[r, c] = lu[r, c] - factor * lu[k, c]
  return lu, piv, sign


def _lu_solve_vec(lu, piv, b):
  n = lu.shape[0]
  y = np.empty(n, dtype=lu.dtype)
  for i in range(n):
    s = b[piv[i]]
    for j in range(i):
      s = s - lu[i, j] * y[j]
    y[i] = s
  x = np.empty(n, dtype=lu.dtype)
  for i in range(n - 1, -1, -1):
    s = y[i]
    for j in range(i + 1, n):
      s = s - lu[i, j] * x[j]
    if lu[i, i] == 0.0:
      raise ValueError("singular matrix")
    x[i] = s / lu[i, i]
  return x


def _cholesky_2d(a):
  if a.ndim != 2 or a.shape[0] != a.shape[1]:
    raise ValueError("cholesky() expects a square 2-d matrix")
  n = a.shape[0]
  af = _as_float_mat(a)
  L = np.zeros((n, n), dtype=af.dtype)
  for i in range(n):
    for j in range(i + 1):
      s = af[i, j]
      for k in range(j):
        s = s - L[i, k] * L[j, k]
      if i == j:
        if s <= 0.0:
          raise ValueError("Matrix is not positive definite")
        L[i, j] = np.sqrt(s)
      else:
        L[i, j] = s / L[j, j]
  return L


@source(np.linalg.cholesky)
def cholesky(a):
  """Lower-triangular Cholesky decomposition ``L @ L.T == a`` (2-d or batched 3-d)."""
  if a.ndim == 3:
    return _adverbs.map(_cholesky_2d, a)
  return _cholesky_2d(a)


def _det_2d(a):
  lu, _, sign = _lu_factor(a)
  n = lu.shape[0]
  prod = lu.dtype.type(sign)
  for i in range(n):
    prod = prod * lu[i, i]
  return prod


@source(np.linalg.det)
def det(a):
  """Determinant of a square 2-d or batched 3-d matrix via LU with partial pivoting."""
  if a.ndim == 3:
    return _adverbs.map(_det_2d, a)
  return _det_2d(a)


def _slogdet_2d(a):
  lu, _, sign = _lu_factor(a)
  n = lu.shape[0]
  dt = lu.dtype
  s = dt.type(sign)
  logabs = dt.type(0.0)
  for i in range(n):
    d = lu[i, i]
    if np.isnan(d):
      return dt.type(np.nan), dt.type(np.nan)
    if d == dt.type(0.0):
      return dt.type(0.0), dt.type(-np.inf)
    if d < dt.type(0.0):
      s = -s
    logabs = logabs + np.log(np.abs(d))
  return s, logabs


@source(np.linalg.slogdet)
def slogdet(a):
  """Sign and natural logarithm of the absolute value of the determinant (2-d or batched 3-d)."""
  if a.ndim == 3:
    return _adverbs.map(_slogdet_2d, a)
  return _slogdet_2d(a)


def _solve_2d(a, b):
  lu, piv, _ = _lu_factor(a)
  n = lu.shape[0]
  if b.ndim == 1:
    if b.shape[0] != n:
      raise ValueError("solve() shape mismatch")
    bf = b.astype(lu.dtype)
    return _lu_solve_vec(lu, piv, bf)
  if b.ndim == 2:
    if b.shape[0] != n:
      raise ValueError("solve() shape mismatch")
    m = b.shape[1]
    bf = b.astype(lu.dtype)
    out = np.empty((n, m), dtype=lu.dtype)
    for col in range(m):
      out[:, col] = _lu_solve_vec(lu, piv, bf[:, col])
    return out
  raise ValueError("solve() expects a 1-d or 2-d right-hand side")


@source(np.linalg.solve)
def solve(a, b):
  """Solve ``a @ x = b`` for square 2-d or batched 3-d ``a``."""
  if a.ndim == 3:
    return _adverbs.map(_solve_2d, a, b)
  return _solve_2d(a, b)


def _inv_2d(a):
  lu, piv, _ = _lu_factor(a)
  n = lu.shape[0]
  eye = np.eye(n, dtype=lu.dtype)
  out = np.empty((n, n), dtype=lu.dtype)
  for col in range(n):
    out[:, col] = _lu_solve_vec(lu, piv, eye[:, col])
  return out


@source(np.linalg.inv)
def inv(a):
  """Inverse of a square 2-d or batched 3-d matrix via LU with partial pivoting."""
  if a.ndim == 3:
    return _adverbs.map(_inv_2d, a)
  return _inv_2d(a)


def _qr_2d(a, mode="reduced"):
  af = _as_float_mat(a)
  m, n = af.shape[0], af.shape[1]
  k = min(m, n)
  R = af.copy()
  Q = np.eye(m, dtype=af.dtype)
  for j in range(k):
    col_max = af.dtype.type(0.0)
    for i in range(j, m):
      av = np.abs(R[i, j])
      if av > col_max:
        col_max = av
    if col_max == 0.0:
      continue
    inv_max = af.dtype.type(1.0) / col_max
    norm_sq = af.dtype.type(0.0)
    for i in range(j, m):
      s_ij = R[i, j] * inv_max
      norm_sq = norm_sq + s_ij * s_ij
    norm_scaled = np.sqrt(norm_sq)
    if norm_scaled == 0.0:
      continue
    r0_s = R[j, j] * inv_max
    alpha_s = -norm_scaled if r0_s >= 0.0 else norm_scaled
    v0 = r0_s - alpha_s
    v = np.zeros(m, dtype=af.dtype)
    v[j] = v0
    v_sq = v0 * v0
    for i in range(j + 1, m):
      s_ij = R[i, j] * inv_max
      v[i] = s_ij
      v_sq = v_sq + s_ij * s_ij
    if v_sq == 0.0:
      continue
    beta = af.dtype.type(2.0) / v_sq
    for col in range(j, n):
      dot = af.dtype.type(0.0)
      for i in range(j, m):
        dot = dot + v[i] * R[i, col]
      scale = beta * dot
      for i in range(j, m):
        R[i, col] = R[i, col] - scale * v[i]
    for row in range(m):
      dot = af.dtype.type(0.0)
      for i in range(j, m):
        dot = dot + Q[row, i] * v[i]
      scale = beta * dot
      for i in range(j, m):
        Q[row, i] = Q[row, i] - scale * v[i]
  if mode == "complete":
    return Q, R
  return Q[:, :k], R[:k, :]


def _qr_3d(a, mode="reduced"):
  return _adverbs.map(lambda mat: _qr_2d(mat, mode), a)


@source(np.linalg.qr)
def qr(a, mode="reduced"):
  """Householder QR factorization ``a == Q @ R`` (2-d or batched 3-d)."""
  if a.ndim == 3:
    return _qr_3d(a, mode)
  return _qr_2d(a, mode)


def _eigh_jacobi_core(A, V, w, n, use_upper):
  raise NotImplementedError("staged helper for compiled np.linalg.eigh")


@register(_eigh_jacobi_core)
def _eigh_jacobi_core_staged(el, A, V, w, n, use_upper):
  from ..ndtypes import Float32
  from ..syntax.ir import Assign, Const, Expr, RtCall, Var
  from ..syntax.ops import ONE, I, cast

  A = el.as_concrete(A)
  V = el.as_concrete(V)
  w = el.as_concrete(w)
  fn_name = "eigh_jacobi_f32" if A.elt == Float32 else "eigh_jacobi_f64"
  n_e = cast(n if isinstance(n, Expr) else Const(int(n), I), I)
  uu_e = cast(use_upper if isinstance(use_upper, Expr) else Const(int(bool(use_upper)), I), I)
  el.emit(
    Assign(
      Var("eigh_ok", I),
      RtCall(
        fn_name,
        (A.buf, A.offset, ONE, V.buf, V.offset, ONE, w.buf, w.offset, ONE, n_e, uu_e),
        I,
        pure=False,
      ),
    )
  )
  for arr in (A, V, w):
    el.record_store(arr)
  return None


def _svd_tall_core(B, V, S, U, cand, m, n, u_cols, compute_uv):
  raise NotImplementedError("staged helper for compiled np.linalg.svd")


@register(_svd_tall_core)
def _svd_tall_core_staged(el, B, V, S, U, cand, m, n, u_cols, compute_uv):
  from ..ndtypes import Float32
  from ..syntax.ir import Assign, Const, Expr, RtCall, Var
  from ..syntax.ops import ONE, I, cast

  B = el.as_concrete(B)
  V = el.as_concrete(V)
  S = el.as_concrete(S)
  U = el.as_concrete(U)
  cand = el.as_concrete(cand)
  fn_name = "svd_tall_f32" if B.elt == Float32 else "svd_tall_f64"
  m_e = cast(m if isinstance(m, Expr) else Const(int(m), I), I)
  n_e = cast(n if isinstance(n, Expr) else Const(int(n), I), I)
  uc_e = cast(u_cols if isinstance(u_cols, Expr) else Const(int(u_cols), I), I)
  cu_e = cast(compute_uv if isinstance(compute_uv, Expr) else Const(int(bool(compute_uv)), I), I)
  el.emit(
    Assign(
      Var("svd_ok", I),
      RtCall(
        fn_name,
        (
          B.buf,
          B.offset,
          ONE,
          V.buf,
          V.offset,
          ONE,
          S.buf,
          S.offset,
          ONE,
          U.buf,
          U.offset,
          ONE,
          cand.buf,
          cand.offset,
          ONE,
          m_e,
          n_e,
          uc_e,
          cu_e,
        ),
        I,
        pure=False,
      ),
    )
  )
  for arr in (B, V, S, U, cand):
    el.record_store(arr)
  return None


def _eigh_2d(a, UPLO="L"):
  if a.ndim != 2 or a.shape[0] != a.shape[1]:
    raise ValueError("eigh() expects a square 2-d matrix")
  n = a.shape[0]
  A = _as_float_mat(a)
  dt = A.dtype
  V = np.empty((n, n), dtype=dt)
  w = np.empty(n, dtype=dt)
  use_upper = 1 if (UPLO == "U" or UPLO == "u") else 0
  _eigh_jacobi_core(A, V, w, n, use_upper)
  return w, V


@source(np.linalg.eigh)
def eigh(a, UPLO="L"):
  """Symmetric eigendecomposition ``a == V @ diag(w) @ V.T`` (2-d or batched 3-d)."""
  if a.ndim == 3:
    return _adverbs.map(lambda mat: _eigh_2d(mat, UPLO), a)
  return _eigh_2d(a, UPLO)


@source(np.linalg.eigvalsh)
def eigvalsh(a, UPLO="L"):
  """Eigenvalues of a symmetric 2-d or batched 3-d matrix in ascending order."""
  if a.ndim == 3:
    return _adverbs.map(lambda mat: _eigh_2d(mat, UPLO)[0], a)
  w, _ = _eigh_2d(a, UPLO)
  return w


def _svd_tall_inplace(B, full_matrices, compute_uv=True):
  """One-sided Hestenes Jacobi SVD mutating ``B`` (``m >= n``) in place; returns ``(U, S, Vt)``."""
  m, n = B.shape[0], B.shape[1]
  dt = B.dtype
  S = np.empty(n, dtype=dt)
  if compute_uv:
    u_cols = m if full_matrices else n
    V = np.empty((n, n), dtype=dt)
    U = np.empty((m, u_cols), dtype=dt)
    cand = np.empty(m, dtype=dt)
    _svd_tall_core(B, V, S, U, cand, m, n, u_cols, 1)
    return U, S, V
  V = np.empty(1, dtype=dt)
  U = np.empty(1, dtype=dt)
  cand = np.empty(1, dtype=dt)
  _svd_tall_core(B, V, S, U, cand, m, n, 0, 0)
  return U, S, V


def _svd_2d(a, full_matrices=True, compute_uv=True):
  if a.ndim != 2:
    raise ValueError("linear algebra routine expects a 2-d array")
  m, n = a.shape[0], a.shape[1]
  dt = np.float32 if a.dtype == np.float32 else np.float64
  transposed = m < n
  wm = n if transposed else m
  wn = m if transposed else n
  work = np.empty((wm, wn), dtype=dt)
  if transposed:
    for i in range(wm):
      for j in range(wn):
        work[i, j] = dt.type(a[j, i])
  else:
    for i in range(wm):
      for j in range(wn):
        work[i, j] = dt.type(a[i, j])
  U_w, S, Vt_w = _svd_tall_inplace(work, full_matrices, compute_uv)
  if not compute_uv:
    return S
  u_cols = m if full_matrices else wn
  vt_rows = n if full_matrices else wn
  U = np.empty((m, u_cols), dtype=dt)
  Vt = np.empty((vt_rows, n), dtype=dt)
  if transposed:
    for i in range(m):
      for j in range(u_cols):
        U[i, j] = Vt_w[j, i]
    for i in range(vt_rows):
      for j in range(n):
        Vt[i, j] = U_w[j, i]
  else:
    for i in range(m):
      for j in range(u_cols):
        U[i, j] = U_w[i, j]
    for i in range(vt_rows):
      for j in range(n):
        Vt[i, j] = Vt_w[i, j]
  return U, S, Vt


@source(np.linalg.svd)
def svd(a, full_matrices=True, compute_uv=True):
  """Singular value decomposition ``a == U @ diag(S) @ Vt`` (2-d or batched 3-d)."""
  if a.ndim == 3:
    if compute_uv:
      return _adverbs.map(lambda mat: _svd_2d(mat, full_matrices, True), a)
    return _adverbs.map(lambda mat: _svd_2d(mat, full_matrices, False), a)
  return _svd_2d(a, full_matrices, compute_uv)


def _pinv_2d(a, rcond=1e-15):
  U, S, Vt = _svd_2d(a, False, True)
  dt = S.dtype
  cutoff = dt.type(rcond) * (S[0] if len(S) > 0 else dt.type(0.0))
  inv_s = np.where(S > cutoff, dt.type(1.0) / np.where(S > cutoff, S, dt.type(1.0)), dt.type(0.0))
  return (Vt.T * inv_s[None, :]) @ U.T


@source(np.linalg.pinv)
def pinv(a, rcond=1e-15):
  """Moore-Penrose pseudoinverse via SVD (2-d or batched 3-d)."""
  if a.ndim == 3:
    return _adverbs.map(lambda mat: _pinv_2d(mat, rcond), a)
  return _pinv_2d(a, rcond)


@source(np.linalg.lstsq)
def lstsq(a, b, rcond=-1.0):
  """Minimum-norm least-squares solution to ``a @ x = b`` via SVD.

  Returns ``(x, residuals, rank, s)`` matching NumPy's tuple contract.
  """
  U, S, Vt = _svd_2d(a, False, True)
  dt = S.dtype
  m, n = a.shape[0], a.shape[1]
  eps = dt.type(1.1920929e-7) if dt == np.float32 else dt.type(2.220446049250313e-16)
  rc = dt.type(max(m, n)) * eps if rcond < 0.0 else dt.type(rcond)
  cutoff = rc * (S[0] if len(S) > 0 else dt.type(0.0))
  mask = S > cutoff
  rank = np.sum(mask.astype(np.int64))
  inv_s = np.where(mask, dt.type(1.0) / np.where(mask, S, dt.type(1.0)), dt.type(0.0))
  bf = b.astype(dt)
  if bf.ndim == 1:
    x = Vt.T @ (inv_s * (U.T @ bf))
    diff = a.astype(dt) @ x - bf
    res = np.array([np.sum(diff * diff)], dtype=dt) if m > n and rank == n else np.empty(0, dtype=dt)
    return x, res, rank, S
  x = Vt.T @ (inv_s[:, None] * (U.T @ bf))
  diff = a.astype(dt) @ x - bf
  res = np.sum(diff * diff, axis=0) if m > n and rank == n else np.empty(0, dtype=dt)
  return x, res, rank, S


# ---------------------------------------------------------------------------
# Analytical custom VJP / JVP rules for compiled np.linalg routines
# ---------------------------------------------------------------------------


def _phi_tril(M):
  """Lower triangle of square matrix ``M`` with diagonal entries halved."""
  n = M.shape[0]
  idx = np.arange(n)
  lower = idx[:, None] > idx[None, :]
  diag = idx[:, None] == idx[None, :]
  dt = M.dtype
  return np.where(lower, M, np.where(diag, dt.type(0.5) * M, dt.type(0.0)))


@_adverbs.vjp_for(_det_2d)
def _det_2d_vjp(a):
  d = _det_2d(a)

  def pullback(g):
    return g * d * _inv_2d(a).T

  return d, pullback


@_adverbs.jvp_for(_det_2d)
def _det_2d_jvp(a, da):
  d = _det_2d(a)
  return d, d * np.sum(_inv_2d(a).T * da)


@_adverbs.vjp_for(_slogdet_2d)
def _slogdet_2d_vjp(a):
  s, logabs = _slogdet_2d(a)

  def pullback(g):
    _, g_logabs = g
    return g_logabs * _inv_2d(a).T

  return (s, logabs), pullback


@_adverbs.jvp_for(_slogdet_2d)
def _slogdet_2d_jvp(a, da):
  s, logabs = _slogdet_2d(a)
  dt = logabs.dtype
  return (s, logabs), (dt.type(0.0), np.sum(_inv_2d(a).T * da))


@_adverbs.vjp_for(_inv_2d)
def _inv_2d_vjp(a):
  ai = _inv_2d(a)

  def pullback(g):
    return -(ai.T @ g @ ai.T)

  return ai, pullback


@_adverbs.jvp_for(_inv_2d)
def _inv_2d_jvp(a, da):
  ai = _inv_2d(a)
  return ai, -(ai @ da @ ai)


@_adverbs.vjp_for(_solve_2d)
def _solve_2d_vjp(a, b):
  x = _solve_2d(a, b)

  def pullback(g):
    db = _solve_2d(a.T, g)
    if b.ndim == 1:
      dA = -(db[:, None] * x[None, :])
    else:
      dA = -(db @ x.T)
    return dA, db

  return x, pullback


@_adverbs.jvp_for(_solve_2d)
def _solve_2d_jvp(a, b, da, db):
  x = _solve_2d(a, b)
  return x, _solve_2d(a, db - da @ x)


@_adverbs.vjp_for(_cholesky_2d)
def _cholesky_2d_vjp(a):
  L = _cholesky_2d(a)

  def pullback(g):
    Li = _inv_2d(L)
    P = _phi_tril(L.T @ g)
    return L.dtype.type(0.5) * (Li.T @ (P + P.T) @ Li)

  return L, pullback


@_adverbs.jvp_for(_cholesky_2d)
def _cholesky_2d_jvp(a, da):
  L = _cholesky_2d(a)
  Li = _inv_2d(L)
  return L, L @ _phi_tril(Li @ da @ Li.T)


@_adverbs.vjp_for(_eigh_2d)
def _eigh_2d_vjp(a, UPLO="L"):
  w, V = _eigh_2d(a, UPLO)

  def pullback(g):
    dw, dV = g
    n = w.shape[0]
    dt = w.dtype
    diff = w[None, :] - w[:, None]
    idx = np.arange(n)
    off = (idx[:, None] != idx[None, :]) & (np.abs(diff) > dt.type(1e-12))
    safe_diff = np.where(off, diff, dt.type(1.0))
    F = np.where(off, dt.type(1.0) / safe_diff, dt.type(0.0))
    diag_dw = np.where(idx[:, None] == idx[None, :], dw[:, None], dt.type(0.0))
    G_sym = V @ (diag_dw + F * (V.T @ dV)) @ V.T
    dA = dt.type(0.5) * (G_sym + G_sym.T)
    return dA, None

  return (w, V), pullback


@_adverbs.jvp_for(_eigh_2d)
def _eigh_2d_jvp(a, UPLO, da, _duplo):
  w, V = _eigh_2d(a, UPLO)
  n = w.shape[0]
  dt = w.dtype
  daf = da.astype(dt)
  da_sym = dt.type(0.5) * (daf + daf.T)
  M = V.T @ da_sym @ V
  idx = np.arange(n)
  dw = np.sum(np.where(idx[:, None] == idx[None, :], M, dt.type(0.0)), axis=1)
  diff = w[None, :] - w[:, None]
  off = (idx[:, None] != idx[None, :]) & (np.abs(diff) > dt.type(1e-12))
  safe_diff = np.where(off, diff, dt.type(1.0))
  F = np.where(off, dt.type(1.0) / safe_diff, dt.type(0.0))
  dV = V @ (F * M)
  return (w, V), (dw, dV)


@_adverbs.vjp_for(_svd_2d)
def _svd_2d_vjp(a, full_matrices=True, compute_uv=True):
  U, S, Vt = _svd_2d(a, full_matrices, True)
  k = S.shape[0]
  U_k = U[:, :k]
  Vt_k = Vt[:k, :]

  if not compute_uv:

    def pullback_s(dS):
      return (U_k * dS[None, :]) @ Vt_k, None, None

    return S, pullback_s

  def pullback(g):
    dU, dS, dVt = g
    dt = S.dtype
    dU_k = dU[:, :k]
    dVt_k = dVt[:k, :]
    idx = np.arange(k)
    s2 = S * S
    diff = s2[None, :] - s2[:, None]
    off = (idx[:, None] != idx[None, :]) & (np.abs(diff) > dt.type(1e-12))
    safe_diff = np.where(off, diff, dt.type(1.0))
    F = np.where(off, dt.type(1.0) / safe_diff, dt.type(0.0))

    ut_du = U_k.T @ dU_k
    vt_dvt = Vt_k @ dVt_k.T
    J_U = F * (ut_du - ut_du.T)
    J_V = F * (vt_dvt - vt_dvt.T)
    diag_dS = np.where(idx[:, None] == idx[None, :], dS[:, None], dt.type(0.0))
    core = diag_dS + J_U * S[None, :] + S[:, None] * J_V
    s_inv = np.where(S > dt.type(1e-12), dt.type(1.0) / np.where(S > dt.type(1e-12), S, dt.type(1.0)), dt.type(0.0))
    dU_perp = dU_k - U_k @ ut_du
    dVt_perp = dVt_k - vt_dvt.T @ Vt_k
    dA = U_k @ core @ Vt_k + (dU_perp * s_inv[None, :]) @ Vt_k + U_k @ (s_inv[:, None] * dVt_perp)
    return dA, None, None

  return (U, S, Vt), pullback


@_adverbs.jvp_for(_svd_2d)
def _svd_2d_jvp(a, full_matrices, compute_uv, da, _df, _dc):
  U, S, Vt = _svd_2d(a, full_matrices, True)
  m, n = a.shape[0], a.shape[1]
  k = S.shape[0]
  dt = S.dtype
  daf = da.astype(dt)
  U_k = U[:, :k]
  Vt_k = Vt[:k, :]
  P = U_k.T @ daf @ Vt_k.T
  idx = np.arange(k)
  dS = np.sum(np.where(idx[:, None] == idx[None, :], P, dt.type(0.0)), axis=1)
  if not compute_uv:
    return S, dS
  s2 = S * S
  diff = s2[None, :] - s2[:, None]
  off = (idx[:, None] != idx[None, :]) & (np.abs(diff) > dt.type(1e-12))
  safe_diff = np.where(off, diff, dt.type(1.0))
  F = np.where(off, dt.type(1.0) / safe_diff, dt.type(0.0))
  C_U = F * (P * S[None, :] + S[:, None] * P.T)
  C_V = F * (S[:, None] * P + P.T * S[None, :])
  s_inv = np.where(S > dt.type(1e-12), dt.type(1.0) / np.where(S > dt.type(1e-12), S, dt.type(1.0)), dt.type(0.0))
  dU_perp = (daf @ Vt_k.T - U_k @ P) * s_inv[None, :]
  dV_perp = (daf.T @ U_k - Vt_k.T @ P.T) * s_inv[None, :]
  dU_k = U_k @ C_U + dU_perp
  dVt_k = (Vt_k.T @ C_V + dV_perp).T
  if full_matrices and m > k:
    U_2 = U[:, k:]
    dU_2 = -(U_k @ (dU_perp.T @ U_2))
    dU = np.concatenate((dU_k, dU_2), axis=1)
  else:
    dU = dU_k
  if full_matrices and n > k:
    Vt_2 = Vt[k:, :]
    dVt_2 = -((Vt_2 @ dV_perp) @ Vt_k)
    dVt = np.concatenate((dVt_k, dVt_2), axis=0)
  else:
    dVt = dVt_k
  return (U, S, Vt), (dU, dS, dVt)


def _sym_upper(M):
  """Symmetric matrix copying upper triangle (including diagonal) of ``M`` to lower triangle."""
  n = M.shape[0]
  idx = np.arange(n)
  upper = idx[:, None] <= idx[None, :]
  return np.where(upper, M, M.T)


def _skew_lower(M):
  """Skew-symmetric matrix ``tril(M, -1) - tril(M, -1).T``."""
  n = M.shape[0]
  idx = np.arange(n)
  lower = idx[:, None] > idx[None, :]
  L = np.where(lower, M, M.dtype.type(0.0))
  return L - L.T


def _qr_2d_pullback(af, Q, R, dQ, dR, mode="reduced"):
  m, n = af.shape[0], af.shape[1]
  if m >= n:
    Q_k = Q[:, :n]
    R_k = R[:n, :]
    dQ_eff = dQ[:, :n]
    dR_k = dR[:n, :]
    if mode == "complete" and m > n:
      Q_2 = Q[:, n:]
      dQ_2 = dQ[:, n:]
      dQ_eff = dQ_eff - Q_2 @ (dQ_2.T @ Q_k)
    M = dR_k @ R_k.T - Q_k.T @ dQ_eff
    rhs = dQ_eff + Q_k @ _sym_upper(M)
    return _solve_2d(R_k, rhs.T).T
  R_1 = R[:, :m]
  dR_1 = dR[:, :m]
  dR_2 = dR[:, m:]
  A_2 = af[:, m:]
  dA_2 = Q @ dR_2
  dQ_eff = dQ + A_2 @ dR_2.T
  M = dR_1 @ R_1.T - Q.T @ dQ_eff
  rhs = dQ_eff + Q @ _sym_upper(M)
  dA_1 = _solve_2d(R_1, rhs.T).T
  return np.concatenate((dA_1, dA_2), axis=1)


@_adverbs.vjp_for(_qr_2d)
def _qr_2d_vjp(a, mode="reduced"):
  Q, R = _qr_2d(a, mode)
  af = _as_float_mat(a)

  def pullback(g):
    dQ, dR = g
    return _qr_2d_pullback(af, Q, R, dQ, dR, mode), None

  return (Q, R), pullback


@_adverbs.vjp_for(_qr_3d)
def _qr_3d_vjp(a, mode="reduced"):
  Q, R = _qr_3d(a, mode)
  af = a.copy() if a.dtype == np.float32 else a.astype(np.float64)

  def pullback(g):
    dQ, dR = g
    dA = _adverbs.map(lambda ai, qi, ri, dqi, dri: _qr_2d_pullback(ai, qi, ri, dqi, dri, mode), af, Q, R, dQ, dR)
    return dA, None

  return (Q, R), pullback


def _qr_2d_jvp_one(a, da, mode="reduced"):
  Q, R = _qr_2d(a, mode)
  af = _as_float_mat(a)
  m, n = af.shape[0], af.shape[1]
  dt = Q.dtype
  daf = da.astype(dt)
  if m >= n:
    Q_k = Q[:, :n]
    R_k = R[:n, :]
    X = _solve_2d(R_k.T, daf.T).T
    B = Q_k.T @ X
    omega = _skew_lower(B)
    idx = np.arange(n)
    dR_k = np.where(idx[:, None] <= idx[None, :], (B - omega) @ R_k, dt.type(0.0))
    dQ_k = X - Q_k @ (B - omega)
    if mode == "complete" and m > n:
      Q_2 = Q[:, n:]
      dQ_2 = -Q_k @ (dQ_k.T @ Q_2)
      dQ_full = np.concatenate((dQ_k, dQ_2), axis=1)
      dR_full = np.concatenate((dR_k, np.zeros((m - n, n), dtype=dt)), axis=0)
      return Q, R, dQ_full, dR_full
    return Q, R, dQ_k, dR_k
  R_1 = R[:, :m]
  A_2 = af[:, m:]
  da_1 = daf[:, :m]
  da_2 = daf[:, m:]
  X = _solve_2d(R_1.T, da_1.T).T
  B = Q.T @ X
  omega = _skew_lower(B)
  idx = np.arange(m)
  dR_1 = np.where(idx[:, None] <= idx[None, :], (B - omega) @ R_1, dt.type(0.0))
  dQ = X - Q @ (B - omega)
  dR_2 = dQ.T @ A_2 + Q.T @ da_2
  dR = np.concatenate((dR_1, dR_2), axis=1)
  return Q, R, dQ, dR


@_adverbs.jvp_for(_qr_2d)
def _qr_2d_jvp(a, mode, da, _dmode):
  Q, R, dQ, dR = _qr_2d_jvp_one(a, da, mode)
  return (Q, R), (dQ, dR)


@_adverbs.jvp_for(_qr_3d)
def _qr_3d_jvp(a, mode, da, _dmode):
  Q, R, dQ, dR = _adverbs.map(lambda ai, dai: _qr_2d_jvp_one(ai, dai, mode), a, da)
  return (Q, R), (dQ, dR)
