"""Tests for #696: nested-loop rematerialization AD and dependent-shape ragged/sparse reduction AD."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from parakeet import scipy as psp
from parakeet import sparse as psp_sparse
from parakeet.ragged import RaggedArray


def _fd_grad(fn, x, eps=1e-6):
  jf = par.jit(fn)
  fd = np.zeros_like(x, dtype=np.float64)
  for idx in np.ndindex(x.shape):
    xp = x.copy()
    xm = x.copy()
    xp[idx] += eps
    xm[idx] -= eps
    fd[idx] = (jf(xp) - jf(xm)) / (2.0 * eps)
  return fd


# ---------------------------------------------------------------------------
# 1. Nested loops reading rematerialized intermediate tensors (pdist & general)
# ---------------------------------------------------------------------------


def test_pdist_grad_all_metrics():
  rng = np.random.default_rng(11)
  P = rng.normal(size=(5, 3))

  def f_sq(a):
    return np.sum(psp.spatial.distance.pdist(a, metric="sqeuclidean"))

  def f_euc(a):
    return np.sum(psp.spatial.distance.pdist(a, metric="euclidean"))

  def f_cb(a):
    return np.sum(psp.spatial.distance.pdist(a, metric="cityblock"))

  def f_cos(a):
    return np.sum(psp.spatial.distance.pdist(a, metric="cosine"))

  for fn in (f_sq, f_euc, f_cb, f_cos):
    g = par.grad(fn)(P)
    fd = _fd_grad(fn, P)
    np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-5)
    # Also verify JVP matches VJP dot product
    v = rng.normal(size=P.shape)
    _, tan = par.jvp(fn, (P,), (v,))
    np.testing.assert_allclose(tan, np.sum(g * v), rtol=1e-5, atol=1e-6)


def test_nested_for_and_while_reading_remat_tensor():
  rng = np.random.default_rng(19)
  A = rng.normal(size=(4, 4))

  def nested_for_remat(x):
    # Multi-element intermediate tensor that gets placed in remat_set
    M = np.sin(x) * np.cos(x.T) + x * x
    n = x.shape[0]
    acc = 0.0
    for i in range(n):
      for j in range(i, n):
        acc = acc + M[i, j] * (i + j + 1.0)
    return acc

  def nested_while_remat(x):
    M = np.exp(0.2 * x) + x @ x.T
    n = x.shape[0]
    acc = 0.0
    i = 0
    while i < n:
      j = 0
      while j <= i:
        acc = acc + M[i, j] * M[j, i]
        j += 1
      i += 1
    return acc

  for fn in (nested_for_remat, nested_while_remat):
    g = par.grad(fn)(A)
    fd = _fd_grad(fn, A)
    np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-5)


def test_nested_for_slice_view_of_remat_tensor():
  rng = np.random.default_rng(29)
  X = rng.normal(size=(5, 4))

  def f(x):
    M = np.tanh(x) + 0.5 * x * x
    n = x.shape[0]
    out = np.zeros(n, dtype=x.dtype)
    for i in range(n):
      row = M[i, 1:4]
      s = 0.0
      for j in range(3):
        s = s + row[j] * (j + 1.0)
      out[i] = s
    return np.sum(out * out)

  g = par.grad(f)(X)
  fd = _fd_grad(f, X)
  np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Dependent-shape inner Reduce inside Map (RaggedArray & CSR Sparse)
# ---------------------------------------------------------------------------


def test_ragged_segmented_softmax_and_logsumexp_grad():
  vals = np.array([1.0, 2.0, -0.5, 3.0, 0.25, 4.0], dtype=np.float64)
  offs = np.array([0, 0, 2, 2, 6, 6], dtype=np.int64)
  w = np.array([0.5, -1.0, 2.0, 0.3, -0.7, 1.5], dtype=np.float64)

  def f_sm(v):
    r = RaggedArray(v, offs)
    return np.sum(par.segmented_softmax(r).values * w)

  def f_lse(v):
    r = RaggedArray(v, offs)
    lse = par.segmented_logsumexp(r)
    return np.sum(np.where(np.isfinite(lse), lse * lse, 0.0))

  def f_map_sum(v):
    r = RaggedArray(v, offs)
    return np.sum(par.map(lambda seg: np.sum(seg * seg), r))

  def f_map_max(v):
    r = RaggedArray(v, offs)
    return np.sum(par.map(lambda seg: np.max(seg) if len(seg) > 0 else 0.0, r))

  def f_map_prod(v):
    r = RaggedArray(v, offs)
    return np.sum(par.map(lambda seg: np.prod(seg), r))

  for fn in (f_sm, f_lse, f_map_sum, f_map_prod):
    g = par.grad(fn)(vals)
    fd = _fd_grad(fn, vals)
    np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-5)

  # Test max with non-empty segments and tie splitting
  vals_tie = np.array([2.0, 2.0, 1.0, 5.0, 3.0], dtype=np.float64)
  offs_ne = np.array([0, 2, 5], dtype=np.int64)

  def f_seg_max(v):
    r = RaggedArray(v, offs_ne)
    return np.sum(par.map(lambda seg: np.max(seg) * 2.0, r))

  g_max = par.grad(f_seg_max)(vals_tie)
  np.testing.assert_allclose(g_max, [1.0, 1.0, 0.0, 2.0, 0.0], rtol=1e-6, atol=1e-6)


def test_ragged_custom_combiner_and_scalar_grad():
  """General user-defined combiner over RaggedArray + outer scalar gradient."""
  vals = np.array([0.5, 1.2, -0.3, 2.0, 0.8], dtype=np.float64)
  offs = np.array([0, 2, 2, 5], dtype=np.int64)
  scale = 1.75

  def soft_combine(a, b):
    return a + b + 0.1 * a * b

  def f_custom(v, s):
    r = RaggedArray(v * s, offs)
    return np.sum(par.map(lambda seg: par.reduce(soft_combine, seg, init=0.0), r) ** 2)

  gv, gs = par.grad(f_custom, argnum=(0, 1))(vals, scale)
  fd_v = _fd_grad(lambda v: f_custom(v, scale), vals)
  eps = 1e-6
  fd_s = (par.jit(f_custom)(vals, scale + eps) - par.jit(f_custom)(vals, scale - eps)) / (2.0 * eps)
  np.testing.assert_allclose(gv, fd_v, rtol=1e-4, atol=1e-5)
  np.testing.assert_allclose(gs, fd_s, rtol=1e-4, atol=1e-5)


def test_sparse_csr_matvec_grad_vec_and_data():
  dense = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0], [4.0, 0.0, 5.0]], dtype=np.float64)
  indptr = np.array([0, 2, 3, 5], dtype=np.int64)
  indices = np.array([0, 2, 1, 0, 2], dtype=np.int64)
  data = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
  v = np.array([1.0, 2.0, 3.0], dtype=np.float64)
  w = np.array([0.5, -1.5, 2.0], dtype=np.float64)

  def f_both(d, vec):
    cm = psp_sparse.CompressedMatrix(d, indices, indptr, (3, 3), "csr")
    return np.sum((cm @ vec) * w)

  gd, gv = par.grad(f_both, argnum=(0, 1))(data, v)
  np.testing.assert_allclose(gv, dense.T @ w, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gd, _fd_grad(lambda d: f_both(d, v), data), rtol=1e-4, atol=1e-5)

  # Also test with blas=False
  with par.options(blas=False):
    gd_nb, gv_nb = par.grad(f_both, argnum=(0, 1))(data, v)
  np.testing.assert_allclose(gv_nb, dense.T @ w, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gd_nb, gd, rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator runs on POSIX")
def test_cuda_sim_pdist_and_sparse_grad(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(7)
  P = rng.normal(size=(4, 3))

  def f_pd(a):
    return np.sum(psp.spatial.distance.pdist(a, metric="sqeuclidean"))

  g_cpu = par.grad(f_pd)(P)
  with par.options(backend="cuda"):
    g_gpu = par.grad(f_pd)(P)
  np.testing.assert_allclose(g_gpu, g_cpu, rtol=1e-6, atol=1e-6)

  indptr = np.array([0, 2, 3, 5], dtype=np.int64)
  indices = np.array([0, 2, 1, 0, 2], dtype=np.int64)
  data = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
  v = np.array([1.0, 2.0, 3.0], dtype=np.float64)

  def f_sp(vec):
    cm = psp_sparse.CompressedMatrix(data, indices, indptr, (3, 3), "csr")
    return np.sum((cm @ vec) ** 2)

  gs_cpu = par.grad(f_sp)(v)
  with par.options(backend="cuda"):
    gs_gpu = par.grad(f_sp)(v)
  np.testing.assert_allclose(gs_gpu, gs_cpu, rtol=1e-6, atol=1e-6)
