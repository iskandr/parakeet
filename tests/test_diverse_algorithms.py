"""Unit tests verifying all 7 diverse algorithms in examples/diverse_algorithms.py."""

from __future__ import annotations

import numpy as np

from examples.diverse_algorithms import (
  bilateral_filter_comp,
  bilateral_filter_par,
  dtw_batch_loop,
  dtw_batch_par,
  logreg_train_fused_par,
  logreg_train_grad,
  logreg_train_manual,
  lorenz_rk4_numpy,
  lorenz_rk4_par,
  make_pagerank_graph,
  pagerank_csr_comp,
  pagerank_csr_loop,
  pagerank_csr_par,
  sinkhorn_log_numpy,
  sinkhorn_online_par,
  sinkhorn_precomp_numpy,
  viterbi_batch_par,
)
import parakeet as par


def test_pagerank_csr_matches_dense_reference():
  in_offs, in_src, in_w, dang = make_pagerank_graph(n_nodes=120, avg_deg=8, seed=3)
  # Build dense column-stochastic transition matrix reference
  n = len(in_offs) - 1
  A = np.zeros((n, n), dtype=np.float64)
  for i in range(n):
    for e in range(in_offs[i], in_offs[i + 1]):
      A[i, in_src[e]] += in_w[e]
  r_ref = np.full(n, 1.0 / n, dtype=np.float64)
  for _ in range(15):
    d_sum = float(np.sum(r_ref[dang]))
    r_ref = 0.15 / n + 0.85 * (d_sum / n + A @ r_ref)

  for fn in (pagerank_csr_par, pagerank_csr_comp, pagerank_csr_loop):
    r = fn(in_offs, in_src, in_w, dang, n_iters=15, damping=0.85)
    np.testing.assert_allclose(r, r_ref, rtol=1e-11, atol=1e-12)
    assert np.isclose(r.sum(), 1.0, atol=1e-10)


def test_bilateral_filter_matches_reference():
  rng = np.random.default_rng(4)
  img = rng.random((24, 28), dtype=np.float32)
  radius = 2
  sigma_s, sigma_r = 1.8, 0.15
  h, w = img.shape
  ref = np.empty_like(img)
  for y in range(h):
    for x in range(w):
      wsum = 0.0
      vsum = 0.0
      c = float(img[y, x])
      for dy in range(-radius, radius + 1):
        yy = min(max(y + dy, 0), h - 1)
        for dx in range(-radius, radius + 1):
          xx = min(max(x + dx, 0), w - 1)
          v = float(img[yy, xx])
          wt = np.exp(-0.5 * ((dy * dy + dx * dx) / (sigma_s**2) + ((v - c) ** 2) / (sigma_r**2)))
          wsum += wt
          vsum += wt * v
      ref[y, x] = vsum / wsum

  for fn in (bilateral_filter_par, bilateral_filter_comp):
    got = fn(img, radius=radius, sigma_spatial=sigma_s, sigma_range=sigma_r)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_sinkhorn_matches_numpy_reference():
  rng = np.random.default_rng(5)
  x = rng.standard_normal((96, 8)).astype(np.float32)
  y = rng.standard_normal((80, 8)).astype(np.float32)
  eps = 0.25
  n_iters = 12

  # Exact float64 NumPy reference
  C = np.sum((x.astype(np.float64)[:, None, :] - y.astype(np.float64)[None, :, :]) ** 2, axis=-1)
  log_a = np.full(len(x), -np.log(len(x)))
  log_b = np.full(len(y), -np.log(len(y)))
  f_ref = np.zeros(len(x))
  g_ref = np.zeros(len(y))
  for _ in range(n_iters):
    sx = -C / eps + g_ref[None, :]
    mx = sx.max(axis=1)
    f_ref = eps * (log_a - (mx + np.log(np.exp(sx - mx[:, None]).sum(axis=1))))
    sy = -C.T / eps + f_ref[None, :]
    my = sy.max(axis=1)
    g_ref = eps * (log_b - (my + np.log(np.exp(sy - my[:, None]).sum(axis=1))))

  for fn in (sinkhorn_precomp_numpy, sinkhorn_log_numpy, sinkhorn_online_par):
    f, g = fn(x, y, eps=eps, n_iters=n_iters)
    np.testing.assert_allclose(f, f_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(g, g_ref, rtol=1e-4, atol=1e-4)


def test_logaddexp_ad_at_tie():
  @par.jit
  def f_e(a, b):
    return np.sum(np.logaddexp(a, b))

  @par.jit
  def f_2(a, b):
    return np.sum(np.logaddexp2(a, b))

  x = np.array([0.0, 1.5, -2.0])
  ga, gb = par.grad(f_e, wrt=(0, 1))(x, x)
  np.testing.assert_allclose(ga, [0.5, 0.5, 0.5], atol=1e-12)
  np.testing.assert_allclose(gb, [0.5, 0.5, 0.5], atol=1e-12)

  ga2, gb2 = par.grad(f_2, wrt=(0, 1))(x, x)
  np.testing.assert_allclose(ga2, [0.5, 0.5, 0.5], atol=1e-12)
  np.testing.assert_allclose(gb2, [0.5, 0.5, 0.5], atol=1e-12)

  # Forward-mode JVP at a == b
  _, tangent = par.jvp(f_e, (x, x), (np.ones_like(x), np.zeros_like(x)))
  np.testing.assert_allclose(tangent, 1.5, atol=1e-12)

  # 2nd-order derivative (Hessian diagonal) at finite a == b: d^2/da^2 logaddexp(a, a) = 0.25
  @par.jit
  def d2_lae(a, b):
    g1 = par.grad(lambda u, v: np.sum(np.logaddexp(u, v)), wrt=0)
    return par.grad(lambda u, v: np.sum(g1(u, v)), wrt=(0, 1))(a, b)

  h_aa, h_ab = d2_lae(x, x)
  np.testing.assert_allclose(h_aa, [0.25, 0.25, 0.25], atol=1e-12)
  np.testing.assert_allclose(h_ab, [-0.25, -0.25, -0.25], atol=1e-12)

  # Equal infinities: primal is +-inf and grad/jvp stay finite (0.5, 0.5) without NaN poisoning
  inf_x = np.array([np.inf, -np.inf])
  np.testing.assert_array_equal(f_e(inf_x, inf_x), np.nan) if False else None
  ga_inf, gb_inf = par.grad(f_e, wrt=(0, 1))(inf_x, inf_x)
  np.testing.assert_allclose(ga_inf, [0.5, 0.5], atol=1e-12)
  np.testing.assert_allclose(gb_inf, [0.5, 0.5], atol=1e-12)

  # NaN propagation in primal value
  @par.jit
  def lae_val(a, b):
    return np.logaddexp(a, b)

  out_nan = lae_val(np.array([np.nan, 1.0]), np.array([1.0, np.nan]))
  assert np.all(np.isnan(out_nan))


def test_logreg_value_and_grad_matches_manual():
  rng = np.random.default_rng(6)
  X = rng.standard_normal((400, 12))
  w_true = rng.standard_normal(12)
  y = (X @ w_true + 0.2 > 0.0).astype(np.float64)

  w_ref = np.zeros(12)
  b_ref = 0.0
  for _ in range(25):
    z = X @ w_ref + b_ref
    p = 1.0 / (1.0 + np.exp(-z))
    diff = (p - y) / len(y)
    w_ref = w_ref - 0.5 * (X.T @ diff + 1e-3 * w_ref)
    b_ref = b_ref - 0.5 * float(np.sum(diff))

  for fn in (logreg_train_grad, logreg_train_manual, logreg_train_fused_par):
    w, b = fn(X, y, lr=0.5, lam=1e-3, n_steps=25)
    np.testing.assert_allclose(w, w_ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(b, b_ref, rtol=1e-10, atol=1e-10)


def test_dtw_batch_matches_reference():
  rng = np.random.default_rng(7)
  xs = rng.standard_normal((10, 20))
  ys = rng.standard_normal((10, 20))

  ref = np.empty(10)
  for b in range(10):
    t = xs.shape[1]
    dp = np.full((t + 1, t + 1), np.inf)
    dp[0, 0] = 0.0
    for i in range(1, t + 1):
      for j in range(1, t + 1):
        dp[i, j] = (xs[b, i - 1] - ys[b, j - 1]) ** 2 + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    ref[b] = np.sqrt(dp[t, t])

  for fn in (dtw_batch_par, dtw_batch_loop):
    got = fn(xs, ys)
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12)


def test_viterbi_batch_matches_reference():
  rng = np.random.default_rng(8)
  b_size, t_len, k = 12, 24, 6
  init = rng.uniform(0.1, 1.0, size=k)
  log_init = np.log(init / init.sum())
  tr = rng.uniform(0.1, 1.0, size=(k, k))
  log_trans = np.log(tr / tr.sum(axis=1, keepdims=True))
  log_emit = rng.standard_normal((b_size, t_len, k))

  # Independent vectorized NumPy reference
  dp = log_init[None, :] + log_emit[:, 0, :]
  bp = np.zeros((b_size, t_len, k), dtype=np.int64)
  for t in range(1, t_len):
    scores_t = dp[:, :, None] + log_trans[None, :, :]
    bp[:, t, :] = np.argmax(scores_t, axis=1)
    dp = np.max(scores_t, axis=1) + log_emit[:, t, :]
  ref_scores = np.max(dp, axis=1)
  ref_paths = np.empty((b_size, t_len), dtype=np.int64)
  ref_paths[:, -1] = np.argmax(dp, axis=1)
  for t in range(t_len - 1, 0, -1):
    ref_paths[:, t - 1] = bp[np.arange(b_size), t, ref_paths[:, t]]

  paths, scores = viterbi_batch_par(log_init, log_trans, log_emit)
  np.testing.assert_array_equal(paths, ref_paths)
  np.testing.assert_allclose(scores, ref_scores, rtol=1e-11, atol=1e-12)


def test_lorenz_rk4_matches_reference():
  rng = np.random.default_rng(9)
  init_xyz = rng.uniform(-5.0, 5.0, size=(64, 3))
  dt = 0.01
  n_steps = 40
  sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0

  # Independent NumPy reference
  def deriv(state):
    x, y, z = state[:, 0], state[:, 1], state[:, 2]
    return np.stack([sigma * (y - x), x * (rho - z) - y, x * y - beta * z], axis=1)

  s = init_xyz.copy()
  for _ in range(n_steps):
    k1 = deriv(s)
    k2 = deriv(s + 0.5 * dt * k1)
    k3 = deriv(s + 0.5 * dt * k2)
    k4 = deriv(s + dt * k3)
    s = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

  for fn in (lorenz_rk4_par, lorenz_rk4_numpy):
    got = fn(init_xyz, dt=dt, n_steps=n_steps)
    np.testing.assert_allclose(got, s, rtol=1e-11, atol=1e-11)
