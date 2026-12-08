"""Peak-memory / OOM stress regression suite (#266).

Verifies that:
1. Symbolic compilation (``.specialize()``) keeps ``spec.footprint.peak_temp_bytes``
   strictly bounded across large-shape workloads (1–309 GB naive intermediates)
   with zero O(N^2) or redundant full-tensor materialization.
2. Every fixed pattern (CCE forward ``lse - correct`` and ``lse + reg``, 2D
   softmax on CPU, ALiBi attention VJP including mixed-dtype bias promotion,
   and Pairwise LSE VJP) matches NumPy / finite differences numerically,
   including ``-inf``/``NaN``/extreme/out-of-bounds edge cases.
3. Runtime ``vram_budget_bytes`` chunked streaming executes maps, reductions,
   scans, and 2D softmax strictly within tight memory budgets with exact
   numerical parity against NumPy.
"""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par

MIB = 1024 * 1024


def _peak_temps_mib(fn, *args, **opts) -> float:
  """Compile ``fn`` symbolically (without executing) and return peak temp MiB."""
  jfn = fn if isinstance(fn, par.jit) else par.jit(fn)
  if opts:
    with par.options(**opts):
      spec = jfn.specialize(*args)
  else:
    spec = jfn.specialize(*args)
  return spec.footprint.peak_temp_bytes / MIB


def _vjp_peak_temps_mib(loss_fn, argnum, *args, **opts) -> float:
  """Compile ``par.grad(loss_fn, argnum=argnum)`` symbolically and return peak temp MiB."""
  grad_fn = par.grad(loss_fn, argnum=argnum)

  @par.jit
  def wrapper(*xs):
    return grad_fn(*xs)

  if opts:
    with par.options(**opts):
      spec = wrapper.specialize(*args)
  else:
    spec = wrapper.specialize(*args)
  return spec.footprint.peak_temp_bytes / MIB


# ---------------------------------------------------------------------------
# Workload definitions (top-level so Parakeet can read Python source cleanly)
# ---------------------------------------------------------------------------


def _nn_l2(x, y):
  d2 = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
  return np.argmin(d2, axis=-1)


def _nn_l1(x, y):
  d1 = np.sum(np.abs(x[:, None, :] - y[None, :, :]), axis=-1)
  return np.argmin(d1, axis=-1)


def _nn_cosine(x, y):
  nx = np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + np.float32(1e-8))
  ny = np.sqrt(np.sum(y * y, axis=-1, keepdims=True) + np.float32(1e-8))
  return np.argmax((x @ y.T) / (nx * ny.T), axis=-1)


def _nn_cosine_prenorm(x, y):
  xn = x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + np.float32(1e-8))
  yn = y / np.sqrt(np.sum(y * y, axis=-1, keepdims=True) + np.float32(1e-8))
  return np.argmax(xn @ yn.T, axis=-1)


def _nn_min_max(x, y):
  d2 = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
  return np.min(d2, axis=-1), np.max(d2, axis=-1)


def _rbf_fwd(x, y, v):
  d2 = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
  k = np.exp(-np.float32(0.5) * d2)
  return k @ v


def _rbf_loss(x, y, v):
  return np.sum(_rbf_fwd(x, y, v))


def _full_attn(q, k, v):
  scale = np.float32(1.0 / np.sqrt(64.0))
  s = (q @ k.transpose((0, 1, 3, 2))) * scale
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  return (e / np.sum(e, axis=-1, keepdims=True)) @ v


def _full_attn_loss(q, k, v):
  return np.sum(_full_attn(q, k, v))


def _causal_attn(q, k, v):
  scale = np.float32(1.0 / np.sqrt(64.0))
  s = (q @ k.transpose((0, 1, 3, 2))) * scale
  i = np.arange(q.shape[2])[:, None]
  j = np.arange(k.shape[2])[None, :]
  s = np.where(j <= i, s, np.float32(-1e9))
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  return (e / np.sum(e, axis=-1, keepdims=True)) @ v


def _causal_attn_loss(q, k, v):
  return np.sum(_causal_attn(q, k, v))


def _softcap_attn(q, k, v):
  scale = np.float32(1.0 / np.sqrt(64.0))
  cap = np.float32(30.0)
  s = cap * np.tanh(((q @ k.transpose((0, 1, 3, 2))) * scale) / cap)
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  return (e / np.sum(e, axis=-1, keepdims=True)) @ v


def _softcap_attn_loss(q, k, v):
  return np.sum(_softcap_attn(q, k, v))


def _alibi_attn_f32(q, k, v, slopes):
  scale = np.float32(1.0 / np.sqrt(64.0))
  s = (q @ k.transpose((0, 1, 3, 2))) * scale
  i = np.arange(q.shape[2])[:, None]
  j = np.arange(k.shape[2])[None, :]
  bias = slopes[:, None, None] * (j - i).astype(np.float32)
  s = s + bias
  s = np.where(j <= i, s, np.float32(-1e9))
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  return (e / np.sum(e, axis=-1, keepdims=True)) @ v


def _alibi_attn_f32_loss(q, k, v, slopes):
  return np.sum(_alibi_attn_f32(q, k, v, slopes))


def _alibi_attn_mixed(q, k, v, slopes):
  """ALiBi attention where ``slopes * (j - i)`` promotes to float64 before ``where``."""
  scale = np.float32(1.0 / np.sqrt(64.0))
  s = (q @ k.transpose((0, 1, 3, 2))) * scale
  i = np.arange(q.shape[2])[:, None]
  j = np.arange(k.shape[2])[None, :]
  bias = slopes[:, None, None] * (j - i)
  s = s + bias
  s = np.where(j <= i, s, np.float32(-1e9))
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  return (e / np.sum(e, axis=-1, keepdims=True)) @ v


def _alibi_attn_mixed_loss(q, k, v, slopes):
  return np.sum(_alibi_attn_mixed(q, k, v, slopes))


def _cce_fwd(h, w, target):
  logits = h @ w.T
  m = np.max(logits, axis=-1, keepdims=True)
  lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=-1))
  correct = np.sum(h * w[target], axis=-1)
  return np.mean(lse - correct)


def _cce_lse_plus_reg(h, w):
  logits = h @ w.T
  m = np.max(logits, axis=-1, keepdims=True)
  lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=-1))
  reg = np.sum(h * h, axis=-1)
  return np.mean(lse + reg)


def _weighted_lse_plus_reg(h, w, b):
  s = h @ w.T
  m = np.max(s, axis=-1, keepdims=True)
  lse = m[:, 0] + np.log(np.sum(b * np.exp(s - m), axis=-1))
  return lse + np.sum(h * h, axis=-1)


def _standalone_weighted_lse(h, w, b):
  scores = h @ w.T
  m = np.max(scores, axis=-1, keepdims=True)
  return m[:, 0] + np.log(np.sum(b * np.exp(scores - m), axis=-1))


def _pairwise_lse(x, y):
  d2 = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
  s = -d2
  m = np.max(s, axis=-1, keepdims=True)
  lse = m[:, 0] + np.log(np.sum(np.exp(s - m), axis=-1))
  return np.sum(lse)


def _outer_sum(a, b):
  return np.sum(a[:, None] * b[None, :])


def _sin_outer_sum(a, b):
  return np.sum(np.sin(a[:, None] + b[None, :]))


def _sin_outer_rowmax(a, b):
  return np.max(np.sin(a[:, None] + b[None, :]), axis=-1)


def _three_matmul_sum(a, b, c):
  return np.sum((a @ b) @ c)


def _cumsum_last(x):
  return np.cumsum(x)[-1]


def _softmax_2d(x):
  m = np.max(x, axis=-1, keepdims=True)
  e = np.exp(x - m)
  return e / np.sum(e, axis=-1, keepdims=True)


def _sinkhorn_2iter(x, y):
  c = -np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
  u = np.zeros((x.shape[0],), dtype=np.float32)
  v = np.zeros((y.shape[0],), dtype=np.float32)
  for _ in range(2):
    s1 = c + v[None, :]
    m1 = np.max(s1, axis=1, keepdims=True)
    u = -(m1[:, 0] + np.log(np.sum(np.exp(s1 - m1), axis=1)))
    s2 = c + u[:, None]
    m2 = np.max(s2, axis=0, keepdims=True)
    v = -(m2[0, :] + np.log(np.sum(np.exp(s2 - m2), axis=0)))
  return u, v


def _wavefront_2d_seq(a, b, bias):
  def step(p, coord):
    i, j = coord
    return np.tanh(0.3 * p[0] + 0.3 * p[1] + 0.2 * p[2] + a[i] * b[j])

  return par.wavefront(step, (a.shape[0], b.shape[0]), bias, offsets=((1, 0), (0, 1), (1, 1)))


def _wavefront_3d_seq(a, b, c, bias):
  def step(p, coord):
    i, j, k = coord
    return np.tanh(0.25 * p[0] + 0.25 * p[1] + 0.25 * p[2] + a[i] + b[j] + c[k])

  return par.wavefront(step, (a.shape[0], b.shape[0], c.shape[0]), bias, offsets=((1, 0, 0), (0, 1, 0), (0, 0, 1)))


def _l1_rowmin_colmax(x, y):
  d1 = np.sum(np.abs(x[:, None, :] - y[None, :, :]), axis=-1)
  return np.min(d1, axis=1), np.max(d1, axis=0)


def _nonlinear_pairwise_rowsum_colmax(x, y):
  s = np.sin(np.sum(np.tanh(x[:, None, :] - y[None, :, :]), axis=-1))
  return np.sum(s, axis=1), np.max(s, axis=0)


def _nonlinear_outer_rowmin_colmax(a, b):
  w = np.sin(a[:, None] - b[None, :])
  return np.min(w, axis=1), np.max(w, axis=0)


# ---------------------------------------------------------------------------
# 1. Static peak-temp bounds on large-shape workloads (zero giant allocs!)
# ---------------------------------------------------------------------------


def test_peak_temps_1nn_l2_l1_cosine_minmax():
  """24576 x 98304 x 32 pairwise queries (309 GB naive) must stay < 1 MiB temps."""
  x = np.empty((24576, 32), dtype=np.float32)
  y = np.empty((98304, 32), dtype=np.float32)

  assert _peak_temps_mib(_nn_l2, x, y) < 1.0
  assert _peak_temps_mib(_nn_l1, x, y) < 1.0
  assert _peak_temps_mib(_nn_cosine, x, y) < 1.0
  assert _peak_temps_mib(_nn_cosine_prenorm, x, y) < 20.0  # only normalized x/y (15 MiB), zero 9.6 GiB dot matrix
  assert _peak_temps_mib(_nn_min_max, x, y) < 1.0


def test_peak_temps_rbf_fwd_and_vjp():
  """16384 x 16384 x 32 RBF kernel matmul (34 GB naive) stays < 16 MiB in fwd & VJP."""
  x = np.empty((16384, 32), dtype=np.float32)
  y = np.empty((16384, 32), dtype=np.float32)
  v = np.empty((16384, 32), dtype=np.float32)

  assert _peak_temps_mib(_rbf_fwd, x, y, v) < 16.0
  assert _vjp_peak_temps_mib(_rbf_loss, (0, 1, 2), x, y, v) < 16.0


def test_peak_temps_attention_full_causal_softcap_alibi():
  """8 x 8 x 4096 x 64 attention (4.3 GB S naive) never materializes S in fwd or VJP."""
  b, h, t, d = 8, 8, 4096, 64
  q = np.empty((b, h, t, d), dtype=np.float32)
  k = np.empty((b, h, t, d), dtype=np.float32)
  v = np.empty((b, h, t, d), dtype=np.float32)
  slopes = np.empty((h,), dtype=np.float32)

  assert _peak_temps_mib(_full_attn, q, k, v) < 100.0
  assert _vjp_peak_temps_mib(_full_attn_loss, (0, 1, 2), q, k, v) < 300.0

  assert _peak_temps_mib(_causal_attn, q, k, v) < 100.0
  assert _vjp_peak_temps_mib(_causal_attn_loss, (0, 1, 2), q, k, v) < 300.0

  assert _peak_temps_mib(_softcap_attn, q, k, v) < 100.0
  assert _vjp_peak_temps_mib(_softcap_attn_loss, (0, 1, 2), q, k, v) < 300.0

  # ALiBi float32 bias
  assert _peak_temps_mib(_alibi_attn_f32, q, k, v, slopes) < 100.0
  assert _vjp_peak_temps_mib(_alibi_attn_f32_loss, (0, 1, 2), q, k, v, slopes) < 300.0

  # ALiBi mixed float32/float64 bias (previously leaked 12,292 MiB in VJP!)
  assert _peak_temps_mib(_alibi_attn_mixed, q, k, v, slopes) < 200.0
  assert _vjp_peak_temps_mib(_alibi_attn_mixed_loss, (0, 1, 2), q, k, v, slopes) < 400.0


def test_peak_temps_cce_fwd_and_vjp():
  """16384 x 65536 x 256 CCE (4.3 GB logits naive) must stay < 16 MiB fwd (8 MiB BLAS tile) & < 200 MiB VJP."""
  h = np.empty((16384, 256), dtype=np.float32)
  w = np.empty((65536, 256), dtype=np.float32)
  target = np.zeros((16384,), dtype=np.int64)

  # Previously leaked 4,096 MiB due to mixed lse + correct consumer map;
  # tiled BLAS score scratch cs_tile (1024 x 2048 x 4 = 8 MiB) inside `if (h_n0 > 0 and w_n0 > 0)` is now counted.
  assert _peak_temps_mib(_cce_fwd, h, w, target) < 16.0
  # Vertically-fused 1-map variant (lse + sum(h * h)) stays < 16 MiB
  assert _peak_temps_mib(_cce_lse_plus_reg, h, w) < 16.0
  assert _vjp_peak_temps_mib(_cce_fwd, (0, 1), h, w, target) < 200.0


def test_peak_temps_pairwise_lse_fwd_and_vjp():
  """16384 x 16384 x 16 pairwise LSE (17 GB naive, 1 GB cost matrix) stays < 1 MiB fwd & < 8 MiB VJP."""
  x = np.empty((16384, 16), dtype=np.float32)
  y = np.empty((16384, 16), dtype=np.float32)

  assert _peak_temps_mib(_pairwise_lse, x, y) < 1.0
  # Previously leaked 1,024 MiB cost matrix in VJP
  assert _vjp_peak_temps_mib(_pairwise_lse, (0, 1), x, y) < 8.0


def test_peak_temps_outer_nonlinear_3matmul_cumsum():
  """Outer reductions, nonlinear sin(a+b), 3-matmul sum, and 16M cumsum[-1] stay < 1 MiB."""
  a = np.empty((16384,), dtype=np.float32)
  b = np.empty((16384,), dtype=np.float32)
  assert _peak_temps_mib(_outer_sum, a, b) < 1.0
  assert _peak_temps_mib(_sin_outer_sum, a, b) < 1.0
  assert _peak_temps_mib(_sin_outer_rowmax, a, b) < 1.0

  m1 = np.empty((4096, 4096), dtype=np.float32)
  m2 = np.empty((4096, 4096), dtype=np.float32)
  m3 = np.empty((4096, 4096), dtype=np.float32)
  assert _peak_temps_mib(_three_matmul_sum, m1, m2, m3) < 1.0

  v = np.empty((16 * 1024 * 1024,), dtype=np.float32)
  assert _peak_temps_mib(_cumsum_last, v) < 1.0


def test_peak_temps_softmax_2d_cpu():
  """8192 x 8192 2D softmax (256 MiB output) must NOT allocate an extra 256 MiB exp buffer."""
  x = np.empty((8192, 8192), dtype=np.float32)
  # Previously allocated 512 MiB (256 MiB for e = exp(x - m) + 256 MiB for output)
  assert _peak_temps_mib(_softmax_2d, x, backend="multicore") <= 270.0
  assert _peak_temps_mib(_softmax_2d, x, backend="c") <= 270.0


def test_peak_temps_sinkhorn_2iter_reused_cost_matrix():
  """Sinkhorn 2-iter reusing C across row/col LSE passes rematerializes C (< 1 MiB temps)."""
  x = np.empty((16384, 16), dtype=np.float32)
  y = np.empty((16384, 16), dtype=np.float32)
  assert _peak_temps_mib(_sinkhorn_2iter, x, y) < 1.0


def test_peak_temps_reused_general_pairwise_multi_axis():
  """Arbitrary reused expanding pairwise matrices across row+col reductions stay < 1 MiB."""
  x = np.empty((16384, 16), dtype=np.float32)
  y = np.empty((16384, 16), dtype=np.float32)
  a = np.empty((16384,), dtype=np.float32)
  b = np.empty((16384,), dtype=np.float32)
  assert _peak_temps_mib(_l1_rowmin_colmax, x, y) < 1.0
  assert _peak_temps_mib(_nonlinear_pairwise_rowsum_colmax, x, y) < 1.0
  assert _peak_temps_mib(_nonlinear_outer_rowmin_colmax, a, b) < 1.0


# ---------------------------------------------------------------------------
# 2. Exact numerical parity tests for every fixed pattern
# ---------------------------------------------------------------------------


def test_numerical_parity_cce_fwd_and_lse_reg():
  rng = np.random.default_rng(100)
  h = rng.normal(size=(48, 24)).astype(np.float32)
  w = rng.normal(size=(96, 24)).astype(np.float32)
  target = rng.integers(0, 96, size=(48,), dtype=np.int64)

  ref_cce = _cce_fwd(h, w, target)
  ref_reg = _cce_lse_plus_reg(h, w)

  j_cce = par.jit(_cce_fwd)
  j_reg = par.jit(_cce_lse_plus_reg)

  for backend in ("c", "multicore"):
    for blas in (False, True):
      with par.options(backend=backend, blas=blas, verify=True):
        np.testing.assert_allclose(j_cce(h, w, target), ref_cce, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(j_reg(h, w), ref_reg, rtol=1e-4, atol=1e-4)

  # Exception semantics preserved when target is out of bounds
  bad_target = target.copy()
  bad_target[3] = 500
  with pytest.raises(IndexError):
    j_cce(h, w, bad_target)


def test_numerical_parity_weighted_lse_mixed_consumer_no_spurious_overflow():
  """Unrestricted runtime weights in a mixed-consumer LSE must NOT spuriously
  overflow under default fast_math=False (#266 / PR #268 review)."""
  h = np.ones((2, 1), dtype=np.float64)
  w = np.array([[0.0], [0.0], [2.0]], dtype=np.float64)
  b = np.array([1e308, 1e308, 1.0], dtype=np.float64)

  ref = _weighted_lse_plus_reg(h, w, b)
  assert np.all(np.isfinite(ref))

  j_wlse = par.jit(_weighted_lse_plus_reg)
  for backend in ("c", "multicore"):
    with par.options(backend=backend, blas=False, fast_math=False, verify=True):
      got = j_wlse(h, w, b)
      assert np.all(np.isfinite(got))
      np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("ncols", [3, 65, 129])
def test_numerical_parity_standalone_weighted_lse_no_spurious_overflow(ncols):
  """Standalone pure row-wise weighted LSE with unrestricted runtime weights must
  NOT spuriously overflow under default fast_math=False (#269)."""
  h = np.ones((2, 1), dtype=np.float64)
  w = np.zeros((ncols, 1), dtype=np.float64)
  w[-1, 0] = 2.0
  b = np.zeros((ncols,), dtype=np.float64)
  b[0] = 1e308
  b[1] = 1e308
  b[-1] = 1.0

  ref = _standalone_weighted_lse(h, w, b)
  assert np.all(np.isfinite(ref))

  j_fn = par.jit(_standalone_weighted_lse)
  for backend in ("c", "multicore"):
    with par.options(backend=backend, blas=False, fast_math=False, verify=True):
      got = j_fn(h, w, b)
      assert np.all(np.isfinite(got))
      np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_numerical_parity_softmax_2d_edge_cases():
  rng = np.random.default_rng(101)
  x = rng.normal(size=(32, 64)).astype(np.float32) * np.float32(5.0)
  x[0, :] = np.float32(-np.inf)  # all -inf row -> NaN
  x[1, 5] = np.float32(np.nan)  # NaN propagation
  x[2, :] = np.float32(80.0)  # large uniform values (overflow without max-shift)
  x[3, :] = np.float32(-80.0)
  x[3, 11] = np.float32(80.0)  # one-hot spike

  with np.errstate(invalid="ignore"):
    ref = _softmax_2d(x)

  j_sm = par.jit(_softmax_2d)
  for backend in ("c", "multicore"):
    with par.options(backend=backend, verify=True):
      got = j_sm(x)
      np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5, equal_nan=True)


def test_numerical_parity_alibi_mixed_vjp_and_pairwise_lse_vjp():
  rng = np.random.default_rng(102)
  eps = 1e-6

  # ALiBi mixed float32/float64 VJP (compare float32 VJP against exact float64 central finite diffs)
  q = rng.normal(size=(2, 2, 10, 8)).astype(np.float32) * np.float32(0.3)
  k = rng.normal(size=(2, 2, 10, 8)).astype(np.float32) * np.float32(0.3)
  v = rng.normal(size=(2, 2, 10, 8)).astype(np.float32) * np.float32(0.3)
  slopes = np.array([0.25, 0.5], dtype=np.float32)

  with par.options(verify=True):
    val_a, (dq, dk, dv) = par.value_and_grad(_alibi_attn_mixed_loss, argnum=(0, 1, 2))(q, k, v, slopes)
  np.testing.assert_allclose(val_a, _alibi_attn_mixed_loss(q, k, v, slopes), rtol=1e-5, atol=1e-5)

  q64, k64, v64, sl64 = (
    q.astype(np.float64),
    k.astype(np.float64),
    v.astype(np.float64),
    slopes.astype(np.float64),
  )

  def _alibi_mixed_f64(qq, kk, vv, sl):
    scale = float(np.float32(1.0 / np.sqrt(64.0)))
    s = (qq @ kk.transpose((0, 1, 3, 2))) * scale
    i = np.arange(qq.shape[2])[:, None]
    j = np.arange(kk.shape[2])[None, :]
    bias = sl[:, None, None] * (j - i)
    s = np.where(j <= i, s + bias, float(np.float32(-1e9)))
    m = np.max(s, axis=-1, keepdims=True)
    e = np.exp(s - m)
    return float(np.sum((e / np.sum(e, axis=-1, keepdims=True)) @ vv))

  for pos, arr64, grad_arr in [(0, q64, dq), (1, k64, dk), (2, v64, dv)]:
    for idx in [(0, 0, 2, 1), (1, 1, 6, 4), (0, 1, 0, 0)]:
      ap, am = arr64.copy(), arr64.copy()
      ap[idx] += eps
      am[idx] -= eps
      args_p, args_m = [q64, k64, v64, sl64], [q64, k64, v64, sl64]
      args_p[pos], args_m[pos] = ap, am
      fd = (_alibi_mixed_f64(*args_p) - _alibi_mixed_f64(*args_m)) / (2.0 * eps)
      np.testing.assert_allclose(grad_arr[idx], fd, rtol=1e-4, atol=1e-4)

  # Pairwise LSE VJP (compare float32 VJP against exact float64 central finite diffs)
  xp = rng.normal(size=(16, 6)).astype(np.float32) * np.float32(0.5)
  yp = rng.normal(size=(12, 6)).astype(np.float32) * np.float32(0.5)
  with par.options(verify=True):
    val_p, (dx, dy) = par.value_and_grad(_pairwise_lse, argnum=(0, 1))(xp, yp)
  np.testing.assert_allclose(val_p, _pairwise_lse(xp, yp), rtol=1e-4, atol=1e-4)

  xp64, yp64 = xp.astype(np.float64), yp.astype(np.float64)
  for pos, arr64, grad_arr in [(0, xp64, dx), (1, yp64, dy)]:
    for idx in [(0, 0), (5, 3), (11, 5)]:
      ap, am = arr64.copy(), arr64.copy()
      ap[idx] += eps
      am[idx] -= eps
      args_p, args_m = [xp64, yp64], [xp64, yp64]
      args_p[pos], args_m[pos] = ap, am
      fd = (float(_pairwise_lse(*args_p)) - float(_pairwise_lse(*args_m))) / (2.0 * eps)
      np.testing.assert_allclose(grad_arr[idx], fd, rtol=1e-4, atol=1e-4)


def test_numerical_parity_sinkhorn_2iter_and_general_reused_pairwise():
  """Verify exact numerical parity for rematerialized Sinkhorn 2-iter and general multi-axis pairwise reductions."""
  rng = np.random.default_rng(104)
  x = rng.normal(size=(48, 8)).astype(np.float32) * np.float32(0.5)
  y = rng.normal(size=(40, 8)).astype(np.float32) * np.float32(0.5)
  a = rng.normal(size=(64,)).astype(np.float32)
  b = rng.normal(size=(48,)).astype(np.float32)

  ref_sk = _sinkhorn_2iter(x, y)
  ref_l1 = _l1_rowmin_colmax(x, y)
  ref_nl = _nonlinear_pairwise_rowsum_colmax(x, y)
  ref_out = _nonlinear_outer_rowmin_colmax(a, b)

  j_sk = par.jit(_sinkhorn_2iter)
  j_l1 = par.jit(_l1_rowmin_colmax)
  j_nl = par.jit(_nonlinear_pairwise_rowsum_colmax)
  j_out = par.jit(_nonlinear_outer_rowmin_colmax)

  for backend in ("c", "multicore"):
    with par.options(backend=backend, verify=True):
      u_got, v_got = j_sk(x, y)
      np.testing.assert_allclose(u_got, ref_sk[0], rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(v_got, ref_sk[1], rtol=1e-4, atol=1e-4)

      rmin_got, cmax_got = j_l1(x, y)
      np.testing.assert_allclose(rmin_got, ref_l1[0], rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(cmax_got, ref_l1[1], rtol=1e-4, atol=1e-4)

      rsum_got, nlmax_got = j_nl(x, y)
      np.testing.assert_allclose(rsum_got, ref_nl[0], rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(nlmax_got, ref_nl[1], rtol=1e-4, atol=1e-4)

      omin_got, omax_got = j_out(a, b)
      np.testing.assert_allclose(omin_got, ref_out[0], rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(omax_got, ref_out[1], rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Runtime vram_budget_bytes chunked streaming tests
# ---------------------------------------------------------------------------


def test_vram_budget_streaming_map_reduce_scan_and_2d_softmax():
  rng = np.random.default_rng(103)
  x_map = rng.normal(size=(4096, 32)).astype(np.float32)  # 512 KiB
  w_map = rng.normal(size=(32, 16)).astype(np.float32)
  v_scan = rng.normal(size=(16384,)).astype(np.float32)  # 64 KiB
  x_sm = rng.normal(size=(1024, 128)).astype(np.float32)  # 512 KiB

  @par.jit
  def map_fn(a, b):
    return np.maximum(a @ b, np.float32(0.0))

  @par.jit
  def red_fn(a):
    return np.sum(a * a)

  @par.jit
  def scan_fn(a):
    return np.cumsum(a)

  j_sm = par.jit(_softmax_2d)

  ref_map = np.maximum(x_map @ w_map, np.float32(0.0))
  ref_red = np.sum(x_map * x_map)
  ref_scan = np.cumsum(v_scan)
  ref_sm = _softmax_2d(x_sm)

  with par.options(vram_budget_bytes=128 * 1024):
    got_map = map_fn(x_map, w_map)
    got_red = red_fn(x_map)
    got_sm = j_sm(x_sm)

  with par.options(vram_budget_bytes=24 * 1024):
    got_scan = scan_fn(v_scan)

  np.testing.assert_allclose(got_map, ref_map, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_red, ref_red, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_scan, ref_scan, rtol=1e-3, atol=1e-3)
  np.testing.assert_allclose(got_sm, ref_sm, rtol=1e-5, atol=1e-5)


def test_peak_temps_checkpointed_nd_wavefront_vjp():
  """Checkpointed O(sqrt(span)) hyperplane-band VJP for 2D (2048x2048) and 3D (64x64x64)
  scalar-returning wavefronts (#116) stays strictly sub-quadratic / sub-cubic."""
  a2d = np.empty(2048, dtype=np.float64)
  b2d = np.empty(2048, dtype=np.float64)
  # Naive 2048x2048 f64 full-grid VJP allocates > 160 MiB; checkpointed is ~3.3 MiB (< 8 MiB)
  assert _vjp_peak_temps_mib(_wavefront_2d_seq, (0, 1, 2), a2d, b2d, 0.1) < 8.0

  a3d = np.empty(64, dtype=np.float64)
  b3d = np.empty(64, dtype=np.float64)
  c3d = np.empty(64, dtype=np.float64)
  # Naive 64^3 f64 full-grid VJP allocates > 10 MiB; checkpointed is ~1.3 MiB (< 3 MiB)
  assert _vjp_peak_temps_mib(_wavefront_3d_seq, (0, 1, 2, 3), a3d, b3d, c3d, 0.1) < 3.0
