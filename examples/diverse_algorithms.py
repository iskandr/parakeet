"""Diverse scientific, graph, vision, ML, and sequence algorithms in Parakeet.

Inspired by classic examples from the Numba, scikit-learn, SciPy, scikit-image,
PyTorch, and JAX documentation. Every workload is written in short, idiomatic
Python/NumPy and compared head-to-head against both dedicated domain libraries
and ML/JIT frameworks in ``benchmarks/diverse_suite.py``.

Workloads
---------
1. **Sparse Graph PageRank** (CSR SpMV power iteration)
2. **2D Bilateral Image Filter** (nonlinear edge-preserving spatial + range stencil)
3. **Log-Stabilized Sinkhorn Optimal Transport** (matrix-free online log-sum-exp)
4. **L2-Regularized Logistic Regression** (automatic differentiation via ``par.value_and_grad``)
5. **Batched Dynamic Time Warping (DTW)** (two-row O(T) sequence alignment DP)
6. **Batched HMM Viterbi Decoding** (log-space forward max-product + traceback)
7. **Batched RK4 Lorenz Chaotic ODE Ensemble** (500-step 4th-order Runge-Kutta)
"""

from __future__ import annotations

import numpy as np

import parakeet as par

# ---------------------------------------------------------------------------
# 1. Sparse Graph PageRank (CSR SpMV Power Iteration)
# ---------------------------------------------------------------------------


def make_pagerank_graph(n_nodes: int = 100_000, avg_deg: int = 20, seed: int = 0):
  """Generate a deterministic directed graph in transposed CSR format for PageRank.

  Stores incoming edges per destination node ``i`` in ``[in_offs[i], in_offs[i+1])``
  with precomputed source inverse out-degree weights ``in_weights[e] = 1 / out_deg[src]``,
  matching the exact SpMV structure used by ``scipy.sparse.csr_matrix``.
  """
  rng = np.random.default_rng(seed)
  n_edges = n_nodes * avg_deg
  # Power-law-like source/destination distribution via skewed indices + uniform mix
  src = rng.integers(0, n_nodes, size=n_edges, dtype=np.int64)
  dst = rng.integers(0, n_nodes, size=n_edges, dtype=np.int64)
  # Ensure some dangling nodes (no outgoing edges) for realistic PageRank handling
  n_dangling = 0 if n_nodes <= 1 else max(1, n_nodes // 50)
  if n_dangling > 0:
    src = np.where(src >= n_nodes - n_dangling, src % (n_nodes - n_dangling), src)
  out_deg = np.bincount(src, minlength=n_nodes).astype(np.float64)
  dangling = np.nonzero(out_deg == 0.0)[0].astype(np.int64)

  # Sort edges by destination node to form transposed CSR (pull-based SpMV)
  order = np.argsort(dst, kind="mergesort")
  dst_s = dst[order]
  src_s = src[order]
  counts = np.bincount(dst_s, minlength=n_nodes)
  in_offs = np.zeros(n_nodes + 1, dtype=np.int64)
  in_offs[1:] = np.cumsum(counts)
  in_weights = (1.0 / out_deg[src_s]).astype(np.float64)
  return in_offs, src_s, in_weights, dangling


@par.jit
def pagerank_csr_par(in_offs, in_src, in_weights, dangling, n_iters=25, damping=0.85):
  """Parallel pull-based CSR PageRank power iteration via ``par.parfor``."""
  n = len(in_offs) - 1
  n_dang = len(dangling)
  inv_n = 1.0 / float(n)
  base = (1.0 - damping) * inv_n
  r = np.full(n, inv_n, dtype=np.float64)
  r_next = np.empty(n, dtype=np.float64)

  for _ in range(n_iters):
    d_sum = 0.0
    for k in range(n_dang):
      d_sum += r[dangling[k]]
    d_contrib = damping * d_sum * inv_n + base

    def _row(i):
      lo = in_offs[i]
      hi = in_offs[i + 1]
      acc = 0.0
      for e in range(lo, hi):
        acc += in_weights[e] * r[in_src[e]]
      r_next[i] = d_contrib + damping * acc

    par.parfor(_row, n)
    r, r_next = r_next, r
  return r


@par.jit
def pagerank_csr_comp(in_offs, in_src, in_weights, dangling, n_iters=25, damping=0.85):
  """Comprehension-style CSR PageRank power iteration."""
  n = len(in_offs) - 1
  inv_n = 1.0 / float(n)
  base = (1.0 - damping) * inv_n
  r = np.full(n, inv_n, dtype=np.float64)
  for _ in range(n_iters):
    d_sum = np.sum(r[dangling]) if len(dangling) > 0 else 0.0
    d_contrib = damping * d_sum * inv_n + base
    r = np.array(
      [
        d_contrib + damping * np.sum(in_weights[in_offs[i] : in_offs[i + 1]] * r[in_src[in_offs[i] : in_offs[i + 1]]])
        for i in range(n)
      ]
    )
  return r


@par.jit
def pagerank_csr_loop(in_offs, in_src, in_weights, dangling, n_iters=25, damping=0.85):
  """Single-threaded CSR PageRank loop."""
  n = len(in_offs) - 1
  n_dang = len(dangling)
  inv_n = 1.0 / float(n)
  base = (1.0 - damping) * inv_n
  r = np.full(n, inv_n, dtype=np.float64)
  r_next = np.empty(n, dtype=np.float64)
  for _ in range(n_iters):
    d_sum = 0.0
    for k in range(n_dang):
      d_sum += r[dangling[k]]
    d_contrib = damping * d_sum * inv_n + base
    for i in range(n):
      lo = in_offs[i]
      hi = in_offs[i + 1]
      acc = 0.0
      for e in range(lo, hi):
        acc += in_weights[e] * r[in_src[e]]
      r_next[i] = d_contrib + damping * acc
    r, r_next = r_next, r
  return r


# ---------------------------------------------------------------------------
# 2. 2D Bilateral Edge-Preserving Image Filter
# ---------------------------------------------------------------------------


@par.jit
def bilateral_filter_par(img, radius=3, sigma_spatial=2.0, sigma_range=0.1):
  """Parallel 2D bilateral filter with clamped edge padding (``par.parfor``)."""
  h = img.shape[0]
  w = img.shape[1]
  out = np.empty((h, w), dtype=np.float32)
  inv_2sr2 = np.float32(-0.5 / (sigma_range * sigma_range))
  inv_2ss2 = np.float32(-0.5 / (sigma_spatial * sigma_spatial))

  ksize = 2 * radius + 1
  spatial = np.empty((ksize, ksize), dtype=np.float32)
  for dy in range(-radius, radius + 1):
    for dx in range(-radius, radius + 1):
      spatial[dy + radius, dx + radius] = np.exp(np.float32(dy * dy + dx * dx) * inv_2ss2)

  def _row(y):
    for x in range(w):
      center = img[y, x]
      wsum = np.float32(0.0)
      vsum = np.float32(0.0)
      for dy in range(-radius, radius + 1):
        yy = y + dy
        if yy < 0:
          yy = 0
        elif yy >= h:
          yy = h - 1
        for dx in range(-radius, radius + 1):
          xx = x + dx
          if xx < 0:
            xx = 0
          elif xx >= w:
            xx = w - 1
          val = img[yy, xx]
          diff = val - center
          wt = spatial[dy + radius, dx + radius] * np.exp(diff * diff * inv_2sr2)
          wsum += wt
          vsum += wt * val
      out[y, x] = vsum / wsum

  par.parfor(_row, h)
  return out


@par.jit
def bilateral_filter_comp(img, radius=3, sigma_spatial=2.0, sigma_range=0.1):
  """2D list-comprehension bilateral filter (maps cleanly to CPU & GPU threads)."""
  h = img.shape[0]
  w = img.shape[1]
  inv_2sr2 = np.float32(-0.5 / (sigma_range * sigma_range))
  inv_2ss2 = np.float32(-0.5 / (sigma_spatial * sigma_spatial))

  def _pixel(y, x):
    center = img[y, x]
    wsum = np.float32(0.0)
    vsum = np.float32(0.0)
    for dy in range(-radius, radius + 1):
      yy = y + dy
      if yy < 0:
        yy = 0
      elif yy >= h:
        yy = h - 1
      for dx in range(-radius, radius + 1):
        xx = x + dx
        if xx < 0:
          xx = 0
        elif xx >= w:
          xx = w - 1
        val = img[yy, xx]
        diff = val - center
        wt = np.exp(np.float32(dy * dy + dx * dx) * inv_2ss2 + diff * diff * inv_2sr2)
        wsum += wt
        vsum += wt * val
    return vsum / wsum

  return np.array([_pixel(y, x) for y in range(h) for x in range(w)]).reshape((h, w))


# ---------------------------------------------------------------------------
# 3. Log-Stabilized Sinkhorn Optimal Transport (Matrix-Free)
# ---------------------------------------------------------------------------


@par.jit
def sinkhorn_precomp_numpy(x, y, eps=0.1, n_iters=20):
  """Precomputed-cost log-stabilized Sinkhorn in pure NumPy (matches SciPy/PyTorch/JAX)."""
  n = x.shape[0]
  m = y.shape[0]
  eps32 = np.float32(eps)
  inv_eps = np.float32(-1.0 / eps)
  c_xy = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1) * inv_eps
  c_yx = np.ascontiguousarray(c_xy.T)
  log_a = np.full(n, np.float32(-np.log(float(n))), dtype=np.float32)
  log_b = np.full(m, np.float32(-np.log(float(m))), dtype=np.float32)
  f = np.zeros(n, dtype=np.float32)
  g = np.zeros(m, dtype=np.float32)

  for _ in range(n_iters):
    s_x = c_xy + g[None, :]
    m_x = np.max(s_x, axis=1)
    f = eps32 * (log_a - (m_x + np.log(np.sum(np.exp(s_x - m_x[:, None]), axis=1))))

    s_y = c_yx + f[None, :]
    m_y = np.max(s_y, axis=1)
    g = eps32 * (log_b - (m_y + np.log(np.sum(np.exp(s_y - m_y[:, None]), axis=1))))
  return f, g


@par.jit
def sinkhorn_log_numpy(x, y, eps=0.1, n_iters=20):
  """Idiomatic NumPy log-stabilized Sinkhorn dual potentials (matrix-free via monoidal fusion).

  Parakeet fuses the pairwise squared distance + log-sum-exp reduction in O(N + M)
  memory without materializing the N x M cost matrix.
  """
  n = x.shape[0]
  m = y.shape[0]
  eps32 = np.float32(eps)
  inv_eps = np.float32(-1.0 / eps)
  log_a = np.full(n, np.float32(-np.log(float(n))), dtype=np.float32)
  log_b = np.full(m, np.float32(-np.log(float(m))), dtype=np.float32)
  f = np.zeros(n, dtype=np.float32)
  g = np.zeros(m, dtype=np.float32)

  for _ in range(n_iters):
    d2_xy = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    s_x = d2_xy * inv_eps + g[None, :]
    m_x = np.max(s_x, axis=1)
    f = eps32 * (log_a - (m_x + np.log(np.sum(np.exp(s_x - m_x[:, None]), axis=1))))

    d2_yx = np.sum((y[:, None, :] - x[None, :, :]) ** 2, axis=-1)
    s_y = d2_yx * inv_eps + f[None, :]
    m_y = np.max(s_y, axis=1)
    g = eps32 * (log_b - (m_y + np.log(np.sum(np.exp(s_y - m_y[:, None]), axis=1))))
  return f, g


@par.jit
def sinkhorn_online_par(x, y, eps=0.1, n_iters=20):
  """Explicit streaming online log-sum-exp Sinkhorn via ``par.parfor`` (O(N+M) memory)."""
  n = x.shape[0]
  m = y.shape[0]
  d = x.shape[1]
  eps32 = np.float32(eps)
  inv_eps = np.float32(-1.0 / eps)
  log_a = np.float32(-np.log(float(n)))
  log_b = np.float32(-np.log(float(m)))
  f = np.zeros(n, dtype=np.float32)
  g = np.zeros(m, dtype=np.float32)

  for _ in range(n_iters):

    def _update_f(i):
      mx = np.float32(-1e30)
      se = np.float32(0.0)
      for j in range(m):
        dist2 = np.float32(0.0)
        for k in range(d):
          diff = x[i, k] - y[j, k]
          dist2 += diff * diff
        v = dist2 * inv_eps + g[j]
        if v > mx:
          se = se * np.exp(mx - v) + np.float32(1.0)
          mx = v
        else:
          se += np.exp(v - mx)
      f[i] = eps32 * (log_a - (mx + np.log(se)))

    par.parfor(_update_f, n)

    def _update_g(j):
      mx = np.float32(-1e30)
      se = np.float32(0.0)
      for i in range(n):
        dist2 = np.float32(0.0)
        for k in range(d):
          diff = y[j, k] - x[i, k]
          dist2 += diff * diff
        v = dist2 * inv_eps + f[i]
        if v > mx:
          se = se * np.exp(mx - v) + np.float32(1.0)
          mx = v
        else:
          se += np.exp(v - mx)
      g[j] = eps32 * (log_b - (mx + np.log(se)))

    par.parfor(_update_g, m)
  return f, g


# ---------------------------------------------------------------------------
# 4. L2-Regularized Logistic Regression (par.value_and_grad)
# ---------------------------------------------------------------------------


def _logreg_loss(w, b, X, y, lam):
  logits = X @ w + b
  data_loss = np.mean(np.logaddexp(0.0, logits) - y * logits)
  return data_loss + 0.5 * lam * np.sum(w * w)


@par.jit
def logreg_train_grad(X, y, lr=0.5, lam=1e-3, n_steps=50):
  """Train L2-regularized logistic regression with ``par.value_and_grad``."""
  d = X.shape[1]
  w = np.zeros(d, dtype=np.float64)
  b = 0.0
  vg = par.value_and_grad(_logreg_loss, wrt=(0, 1))
  for _ in range(n_steps):
    _, (gw, gb) = vg(w, b, X, y, lam)
    w = w - lr * gw
    b = b - lr * gb
  return w, b


@par.jit
def logreg_train_manual(X, y, lr=0.5, lam=1e-3, n_steps=50):
  """Explicit closed-form vectorized gradient descent for logistic regression."""
  n = X.shape[0]
  d = X.shape[1]
  inv_n = 1.0 / float(n)
  w = np.zeros(d, dtype=np.float64)
  b = 0.0
  for _ in range(n_steps):
    logits = X @ w + b
    probs = 1.0 / (1.0 + np.exp(-logits))
    diff = (probs - y) * inv_n
    gw = X.T @ diff + lam * w
    gb = np.sum(diff)
    w = w - lr * gw
    b = b - lr * gb
  return w, b


@par.jit
def logreg_train_fused_par(X, y, lr=0.5, lam=1e-3, n_steps=50):
  """Single-pass chunked ``par.parfor`` logistic regression (reads X once per step)."""
  n = X.shape[0]
  d = X.shape[1]
  inv_n = 1.0 / float(n)
  w = np.zeros(d, dtype=np.float64)
  b = 0.0
  n_chunks = 64
  chunk = (n + n_chunks - 1) // n_chunks
  part_w = np.empty((n_chunks, d), dtype=np.float64)
  part_b = np.empty(n_chunks, dtype=np.float64)
  for _ in range(n_steps):

    def _chunk(c):
      lo = c * chunk
      hi = lo + chunk
      if hi > n:
        hi = n
      gb_c = 0.0
      for j in range(d):
        part_w[c, j] = 0.0
      for i in range(lo, hi):
        z = b
        for j in range(d):
          z += X[i, j] * w[j]
        diff = (1.0 / (1.0 + np.exp(-z)) - y[i]) * inv_n
        gb_c += diff
        for j in range(d):
          part_w[c, j] += X[i, j] * diff
      part_b[c] = gb_c

    par.parfor(_chunk, n_chunks)
    gb = 0.0
    for c in range(n_chunks):
      gb += part_b[c]
    b = b - lr * gb
    for j in range(d):
      gw_j = lam * w[j]
      for c in range(n_chunks):
        gw_j += part_w[c, j]
      w[j] = w[j] - lr * gw_j
  return w, b


# ---------------------------------------------------------------------------
# 5. Batched Dynamic Time Warping (DTW)
# ---------------------------------------------------------------------------


@par.jit
def dtw_batch_par(xs, ys):
  """Parallel batched exact Euclidean DTW using two rolling O(T) rows."""
  b_size = xs.shape[0]
  t_len = xs.shape[1]
  out = np.empty(b_size, dtype=np.float64)

  def _one(b):
    prev = np.full(t_len + 1, 1e30, dtype=np.float64)
    curr = np.full(t_len + 1, 1e30, dtype=np.float64)
    prev[0] = 0.0
    for i in range(1, t_len + 1):
      xi = xs[b, i - 1]
      curr[0] = 1e30
      for j in range(1, t_len + 1):
        d = xi - ys[b, j - 1]
        c = prev[j]
        if curr[j - 1] < c:
          c = curr[j - 1]
        if prev[j - 1] < c:
          c = prev[j - 1]
        curr[j] = d * d + c
      for j in range(t_len + 1):
        prev[j] = curr[j]
    out[b] = np.sqrt(prev[t_len])

  par.parfor(_one, b_size)
  return out


def _dtw_one_seq(x_row, y_row):
  t_len = x_row.shape[0]
  prev = np.full(t_len + 1, 1e30, dtype=np.float64)
  curr = np.full(t_len + 1, 1e30, dtype=np.float64)
  prev[0] = 0.0
  for i in range(1, t_len + 1):
    xi = x_row[i - 1]
    curr[0] = 1e30
    for j in range(1, t_len + 1):
      d = xi - y_row[j - 1]
      c = prev[j]
      if curr[j - 1] < c:
        c = curr[j - 1]
      if prev[j - 1] < c:
        c = prev[j - 1]
      curr[j] = d * d + c
    for j in range(t_len + 1):
      prev[j] = curr[j]
  return np.sqrt(prev[t_len])


@par.jit
def dtw_batch_comp(xs, ys):
  """Idiomatic comprehension batched exact Euclidean DTW."""
  return [_dtw_one_seq(xs[b], ys[b]) for b in range(xs.shape[0])]


@par.jit
def dtw_batch_loop(xs, ys):
  """Single-threaded batched DTW."""
  b_size = xs.shape[0]
  t_len = xs.shape[1]
  out = np.empty(b_size, dtype=np.float64)
  prev = np.empty(t_len + 1, dtype=np.float64)
  curr = np.empty(t_len + 1, dtype=np.float64)
  for b in range(b_size):
    for j in range(t_len + 1):
      prev[j] = 1e30
    prev[0] = 0.0
    for i in range(1, t_len + 1):
      xi = xs[b, i - 1]
      curr[0] = 1e30
      for j in range(1, t_len + 1):
        d = xi - ys[b, j - 1]
        c = prev[j]
        if curr[j - 1] < c:
          c = curr[j - 1]
        if prev[j - 1] < c:
          c = prev[j - 1]
        curr[j] = d * d + c
      for j in range(t_len + 1):
        prev[j] = curr[j]
    out[b] = np.sqrt(prev[t_len])
  return out


# ---------------------------------------------------------------------------
# 6. Batched HMM Viterbi Decoding (Log-Space Forward + Traceback)
# ---------------------------------------------------------------------------


@par.jit
def viterbi_batch_par(log_init, log_trans, log_emit):
  """Parallel batched log-space HMM Viterbi decoding.

  Args:
    log_init: ``(K,)`` initial state log-probabilities.
    log_trans: ``(K, K)`` transition log-probabilities ``log P(s_t = j | s_{t-1} = i)``.
    log_emit: ``(B, T, K)`` emission log-probabilities ``log P(o_t | s_t = k)``.

  Returns:
    ``(paths, scores)`` where ``paths`` has shape ``(B, T)`` (``int64``) and
    ``scores`` has shape ``(B,)`` (``float64``).
  """
  b_size = log_emit.shape[0]
  t_len = log_emit.shape[1]
  k_states = log_emit.shape[2]
  paths = np.empty((b_size, t_len), dtype=np.int64)
  scores = np.empty(b_size, dtype=np.float64)

  def _decode(b):
    dp_prev = np.empty(k_states, dtype=np.float64)
    dp_curr = np.empty(k_states, dtype=np.float64)
    bp = np.empty((t_len, k_states), dtype=np.int64)
    for s in range(k_states):
      dp_prev[s] = log_init[s] + log_emit[b, 0, s]
      bp[0, s] = 0
    for t in range(1, t_len):
      for s in range(k_states):
        best_v = dp_prev[0] + log_trans[0, s]
        best_i = 0
        for p in range(1, k_states):
          cand = dp_prev[p] + log_trans[p, s]
          if cand > best_v:
            best_v = cand
            best_i = p
        dp_curr[s] = best_v + log_emit[b, t, s]
        bp[t, s] = best_i
      for s in range(k_states):
        dp_prev[s] = dp_curr[s]
    best_last = dp_prev[0]
    best_s = 0
    for s in range(1, k_states):
      if dp_prev[s] > best_last:
        best_last = dp_prev[s]
        best_s = s
    scores[b] = best_last
    paths[b, t_len - 1] = best_s
    cur = best_s
    for step in range(t_len - 1):
      t_idx = t_len - 1 - step
      cur = bp[t_idx, cur]
      paths[b, t_idx - 1] = cur

  par.parfor(_decode, b_size)
  return paths, scores


def _viterbi_one_seq(log_init, log_trans, emit_b):
  t_len = emit_b.shape[0]
  k_states = emit_b.shape[1]
  dp_prev = np.empty(k_states, dtype=np.float64)
  dp_curr = np.empty(k_states, dtype=np.float64)
  bp = np.empty((t_len, k_states), dtype=np.int64)
  path = np.empty(t_len, dtype=np.int64)
  for s in range(k_states):
    dp_prev[s] = log_init[s] + emit_b[0, s]
    bp[0, s] = 0
  for t in range(1, t_len):
    for s in range(k_states):
      best_v = dp_prev[0] + log_trans[0, s]
      best_i = 0
      for p in range(1, k_states):
        cand = dp_prev[p] + log_trans[p, s]
        if cand > best_v:
          best_v = cand
          best_i = p
      dp_curr[s] = best_v + emit_b[t, s]
      bp[t, s] = best_i
    for s in range(k_states):
      dp_prev[s] = dp_curr[s]
  best_last = dp_prev[0]
  best_s = 0
  for s in range(1, k_states):
    if dp_prev[s] > best_last:
      best_last = dp_prev[s]
      best_s = s
  path[t_len - 1] = best_s
  cur = best_s
  for step in range(t_len - 1):
    t_idx = t_len - 1 - step
    cur = bp[t_idx, cur]
    path[t_idx - 1] = cur
  return path, best_last


@par.jit
def viterbi_batch_comp(log_init, log_trans, log_emit):
  """Idiomatic comprehension batched log-space HMM Viterbi decoding."""
  return [_viterbi_one_seq(log_init, log_trans, log_emit[b]) for b in range(log_emit.shape[0])]


# ---------------------------------------------------------------------------
# 7. Batched RK4 Lorenz Chaotic ODE Ensemble
# ---------------------------------------------------------------------------


@par.jit
def lorenz_rk4_par(init_xyz, dt=0.01, n_steps=500, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
  """Integrate an ensemble of 3D Lorenz chaotic ODEs via 4th-order Runge-Kutta.

  Each trajectory evolves in scalar registers across all ``n_steps`` with zero
  intermediate array allocations.
  """
  n = init_xyz.shape[0]
  out = np.empty((n, 3), dtype=np.float64)
  half_dt = 0.5 * dt
  sixth_dt = dt / 6.0

  def _traj(i):
    x = init_xyz[i, 0]
    y = init_xyz[i, 1]
    z = init_xyz[i, 2]
    for _ in range(n_steps):
      k1x = sigma * (y - x)
      k1y = x * (rho - z) - y
      k1z = x * y - beta * z

      x2 = x + half_dt * k1x
      y2 = y + half_dt * k1y
      z2 = z + half_dt * k1z
      k2x = sigma * (y2 - x2)
      k2y = x2 * (rho - z2) - y2
      k2z = x2 * y2 - beta * z2

      x3 = x + half_dt * k2x
      y3 = y + half_dt * k2y
      z3 = z + half_dt * k2z
      k3x = sigma * (y3 - x3)
      k3y = x3 * (rho - z3) - y3
      k3z = x3 * y3 - beta * z3

      x4 = x + dt * k3x
      y4 = y + dt * k3y
      z4 = z + dt * k3z
      k4x = sigma * (y4 - x4)
      k4y = x4 * (rho - z4) - y4
      k4z = x4 * y4 - beta * z4

      x += sixth_dt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
      y += sixth_dt * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
      z += sixth_dt * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
    out[i, 0] = x
    out[i, 1] = y
    out[i, 2] = z

  par.parfor(_traj, n)
  return out


@par.jit
def lorenz_rk4_numpy(init_xyz, dt=0.01, n_steps=500, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
  """Idiomatic NumPy-vectorized RK4 Lorenz ODE ensemble."""
  x = init_xyz[:, 0]
  y = init_xyz[:, 1]
  z = init_xyz[:, 2]
  half_dt = 0.5 * dt
  sixth_dt = dt / 6.0
  for _ in range(n_steps):
    k1x = sigma * (y - x)
    k1y = x * (rho - z) - y
    k1z = x * y - beta * z

    x2 = x + half_dt * k1x
    y2 = y + half_dt * k1y
    z2 = z + half_dt * k1z
    k2x = sigma * (y2 - x2)
    k2y = x2 * (rho - z2) - y2
    k2z = x2 * y2 - beta * z2

    x3 = x + half_dt * k2x
    y3 = y + half_dt * k2y
    z3 = z + half_dt * k2z
    k3x = sigma * (y3 - x3)
    k3y = x3 * (rho - z3) - y3
    k3z = x3 * y3 - beta * z3

    x4 = x + dt * k3x
    y4 = y + dt * k3y
    z4 = z + dt * k3z
    k4x = sigma * (y4 - x4)
    k4y = x4 * (rho - z4) - y4
    k4z = x4 * y4 - beta * z4

    x = x + sixth_dt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
    y = y + sixth_dt * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
    z = z + sixth_dt * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
  return np.stack((x, y, z), axis=1)


def main() -> None:
  rng = np.random.default_rng(0)

  in_offs, in_src, in_w, dang = make_pagerank_graph(n_nodes=500, avg_deg=8, seed=0)
  pr = pagerank_csr_par(in_offs, in_src, in_w, dang, n_iters=10)
  assert np.isclose(pr.sum(), 1.0, atol=1e-6)

  img = rng.random((32, 32), dtype=np.float32)
  bf = bilateral_filter_par(img, radius=2)
  assert bf.shape == (32, 32)

  x = rng.standard_normal((64, 8)).astype(np.float32)
  y = rng.standard_normal((64, 8)).astype(np.float32)
  f, g = sinkhorn_log_numpy(x, y, eps=0.5, n_iters=5)
  assert f.shape == (64,) and g.shape == (64,)

  X = rng.standard_normal((512, 8))
  w_true = rng.standard_normal(8)
  y_bin = (X @ w_true > 0).astype(np.float64)
  w_est, _ = logreg_train_grad(X, y_bin, lr=0.5, lam=1e-3, n_steps=10)
  assert w_est.shape == (8,)

  xs = rng.standard_normal((16, 24))
  ys = rng.standard_normal((16, 24))
  dtw = dtw_batch_par(xs, ys)
  assert dtw.shape == (16,) and np.all(dtw >= 0.0)

  log_init = np.log(np.full(6, 1.0 / 6.0))
  tr = rng.uniform(0.1, 1.0, size=(6, 6))
  log_trans = np.log(tr / tr.sum(axis=1, keepdims=True))
  log_emit = rng.standard_normal((16, 20, 6))
  paths, scores = viterbi_batch_par(log_init, log_trans, log_emit)
  assert paths.shape == (16, 20) and scores.shape == (16,)

  init_xyz = rng.uniform(-5.0, 5.0, size=(128, 3))
  end_xyz = lorenz_rk4_par(init_xyz, dt=0.01, n_steps=50)
  assert end_xyz.shape == (128, 3) and np.all(np.isfinite(end_xyz))
  print("diverse_algorithms OK: all 7 workloads verified")


if __name__ == "__main__":
  main()
