import numpy as np
import pytest

import parakeet as par
import parakeet.dsl as dsl

_BACKENDS = pytest.mark.parametrize("backend", [None, "stablehlo"])


def _run(prog, args, backend, *, snippets=()):
  if backend == "stablehlo":
    pytest.importorskip("jax")
    out = prog(*args, backend="stablehlo")
    text = prog.stablehlo()
    for snippet in snippets:
      assert snippet in text, f"expected {snippet!r} in StableHLO IR:\n{text}"
    if isinstance(out, tuple):
      return tuple(np.asarray(x) for x in out)
    return np.asarray(out)
  return prog(*args)


def test_source_free_program_reuses_nodes_and_checks_shapes():
  left = dsl.TensorSpec((4, 5))
  weight = dsl.TensorSpec((5, 3))
  builder = eval("lambda a, w: (a @ w + 1).tanh().sum(axis=0)")
  kernel = dsl.program(left, weight)(builder)
  a = np.arange(20, dtype="f").reshape(4, 5) / 10
  w = np.arange(15, dtype="f").reshape(5, 3) / 8
  expected = np.tanh(a @ w + 1).sum(axis=0)
  np.testing.assert_allclose(kernel(a, w), expected, rtol=1e-5)
  with pytest.raises(TypeError, match="signature"):
    kernel(a[:2], w)
  with pytest.raises(ValueError, match="contraction"):
    dsl.program(weight, left)(builder)
  pytest.importorskip("jax")
  dot = next(line for line in kernel.stablehlo().splitlines() if "stablehlo.dot_general" in line)
  assert "precision = [HIGHEST, HIGHEST]" in dot


def test_views_predication_and_export():
  spec = dsl.TensorSpec((2, 3))

  @dsl.program(spec)
  def kernel(x):
    y = x.transpose().reshape((3, 2))
    z = (y > 0).select(y, 0)
    return z, z.sum(axis=1, keepdims=True).broadcast_to((3, 2))

  x = np.array([[1.0, -2.0, 3.0], [-3.0, 2.0, 0.0]], dtype="f")
  z = np.maximum(x.T, 0.0)
  expected = z, np.broadcast_to(z.sum(axis=1, keepdims=True), (3, 2))
  for got, ref in zip(kernel(x), expected, strict=True):
    np.testing.assert_array_equal(got, ref)
  pytest.importorskip("jax")
  for got, ref in zip(kernel(x, backend="stablehlo"), expected, strict=True):
    np.testing.assert_array_equal(got, ref)
  text = kernel.stablehlo()
  assert "stablehlo.reduce" in text and "stablehlo.transpose" in text


def test_native_composition_and_gradient():
  @dsl.program(dsl.TensorSpec((7,)))
  def square(x):
    return x * x

  @par.jit
  def loss(x):
    return np.sum(square(x))

  x = np.arange(7, dtype=np.float32)
  np.testing.assert_array_equal(par.grad(loss)(x), 2 * x)


def test_dynamic_closed_loop_and_empty_domain():
  @dsl.program(dsl.TensorSpec((), np.int32), dsl.TensorSpec((5,)), dsl.TensorSpec((5,)))
  def advance(n, x, velocity):
    return dsl.for_loop(n, lambda i, state, v: (state + v).tanh(), x, velocity)

  x = np.arange(5, dtype="f") / 7
  v = np.ones(5, dtype="f") / 4
  for count in (0, 4):
    ref = x.copy()
    for _ in range(count):
      ref = np.tanh(ref + v)
    args = np.array(count, dtype="i"), x, v
    np.testing.assert_allclose(advance(*args), ref, rtol=1e-5)
    pytest.importorskip("jax")
    np.testing.assert_allclose(advance(*args, backend="stablehlo"), ref, rtol=1e-5)
  assert "stablehlo.while" in advance.stablehlo()


@_BACKENDS
def test_float16_and_astype_casting(backend):
  @dsl.program(dsl.TensorSpec((3, 4), np.float16), dsl.TensorSpec((3, 4), np.int32))
  def mixed(x16, idx):
    x32 = x16.astype(np.float32)
    shifted = x32 + idx.astype(np.float32) * 0.25
    out16 = shifted.silu().astype(np.float16)
    mask_f32 = (out16 > 0).astype(np.float32)
    return out16, mask_f32

  rng = np.random.default_rng(0)
  x16 = rng.normal(size=(3, 4)).astype(np.float16)
  idx = rng.integers(-2, 3, size=(3, 4), dtype=np.int32)
  shifted = x16.astype(np.float32) + idx.astype(np.float32) * np.float32(0.25)
  ref_out16 = (shifted / (1.0 + np.exp(-shifted))).astype(np.float16)
  ref_mask = (ref_out16 > 0).astype(np.float32)

  got_out16, got_mask = _run(mixed, (x16, idx), backend, snippets=("f16", "stablehlo.convert"))
  assert got_out16.dtype == np.float16
  assert got_mask.dtype == np.float32
  np.testing.assert_allclose(got_out16, ref_out16, rtol=1e-2, atol=1e-2)
  np.testing.assert_array_equal(got_mask, ref_mask)


@_BACKENDS
def test_bfloat16_and_astype(backend):
  ml_dtypes = pytest.importorskip("ml_dtypes")
  bf16 = ml_dtypes.bfloat16

  @dsl.program(dsl.TensorSpec((2, 4), bf16))
  def bf16_kernel(x):
    y = (x + 1.0).astype(np.float32)
    z = (y * 0.5).astype(bf16)
    return z, z.sum(axis=1)

  x = np.array([[0.5, -1.0, 2.0, 0.25], [-0.5, 1.5, -2.0, 0.75]], dtype=bf16)
  ref_z = ((x.astype(np.float32) + 1.0) * 0.5).astype(bf16)
  ref_s = ref_z.astype(np.float32).sum(axis=1).astype(bf16)

  got_z, got_s = _run(bf16_kernel, (x,), backend, snippets=("bf16", "stablehlo.convert"))
  assert got_z.dtype == np.dtype(bf16)
  assert got_s.dtype == np.dtype(bf16)
  np.testing.assert_allclose(got_z.astype(np.float32), ref_z.astype(np.float32), rtol=2e-2, atol=2e-2)
  np.testing.assert_allclose(got_s.astype(np.float32), ref_s.astype(np.float32), rtol=2e-2, atol=2e-2)


@_BACKENDS
def test_elementwise_ops(backend):
  spec = dsl.TensorSpec((3, 4), np.float32)

  @dsl.program(spec, spec)
  def elem_ops(x, y):
    pos = x.abs() + 0.5
    return (
      pos.log(),
      pos.rsqrt(),
      x.sigmoid(),
      x.silu(),
      abs(x),
      x.maximum(y),
      x.minimum(y),
      x.clip(-0.75, 0.75),
      x.clip(lo=0.0),
      x.clip(hi=0.5),
    )

  rng = np.random.default_rng(1)
  x = rng.normal(size=(3, 4)).astype(np.float32)
  y = rng.normal(size=(3, 4)).astype(np.float32)
  pos = np.abs(x) + np.float32(0.5)
  sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-x))
  expected = (
    np.log(pos),
    np.float32(1.0) / np.sqrt(pos),
    sig,
    x * sig,
    np.abs(x),
    np.maximum(x, y),
    np.minimum(x, y),
    np.clip(x, -0.75, 0.75),
    np.maximum(x, np.float32(0.0)),
    np.minimum(x, np.float32(0.5)),
  )

  got = _run(
    elem_ops,
    (x, y),
    backend,
    snippets=("stablehlo.log", "stablehlo.rsqrt", "stablehlo.abs", "stablehlo.maximum", "stablehlo.minimum"),
  )
  for g, ref in zip(got, expected, strict=True):
    np.testing.assert_allclose(g, ref, rtol=1e-5, atol=1e-6)


@_BACKENDS
def test_reductions_logsumexp_and_softmax(backend):
  spec = dsl.TensorSpec((2, 3, 4), np.float32)

  @dsl.program(spec)
  def red_ops(x):
    return (
      x.max(axis=-1),
      x.min(axis=1, keepdims=True),
      x.mean(axis=(1, 2)),
      x.logsumexp(axis=-1),
      x.logsumexp(axis=-1, keepdims=True),
      x.logsumexp(),
      x.softmax(axis=-1),
      x.softmax(axis=1),
    )

  rng = np.random.default_rng(2)
  # Offset by +50 to verify numerical stability of logsumexp and softmax.
  x = (rng.normal(size=(2, 3, 4)) + 50.0).astype(np.float32)

  def np_lse(arr, axis=None, keepdims=False):
    m = np.max(arr, axis=axis, keepdims=True)
    res = np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=keepdims))
    return (m if keepdims else np.squeeze(m, axis=axis)) + res

  def np_softmax(arr, axis=-1):
    m = np.max(arr, axis=axis, keepdims=True)
    e = np.exp(arr - m)
    return e / np.sum(e, axis=axis, keepdims=True)

  expected = (
    np.max(x, axis=-1),
    np.min(x, axis=1, keepdims=True),
    np.mean(x, axis=(1, 2)),
    np_lse(x, axis=-1),
    np_lse(x, axis=-1, keepdims=True),
    np_lse(x, axis=None),
    np_softmax(x, axis=-1),
    np_softmax(x, axis=1),
  )

  got = _run(red_ops, (x,), backend, snippets=("stablehlo.reduce",))
  for g, ref in zip(got, expected, strict=True):
    np.testing.assert_allclose(g, ref, rtol=1e-5, atol=1e-5)


@_BACKENDS
def test_einsum_contractions(backend):
  @dsl.program(
    dsl.TensorSpec((3, 4)),
    dsl.TensorSpec((4, 5)),
    dsl.TensorSpec((2, 3, 4)),
    dsl.TensorSpec((2, 4, 5)),
    dsl.TensorSpec((2, 5, 4)),
  )
  def contractions(a, b, ba, bb, bk):
    mm = dsl.einsum("ij,jk->ik", a, b)
    bmm = dsl.einsum("bij,bjk->bik", ba, bb)
    attn_scores = dsl.einsum("btd,bsd->bts", ba, bk)
    implicit = dsl.einsum("ij,jk", a, b)
    return mm, bmm, attn_scores, implicit

  rng = np.random.default_rng(3)
  a = rng.normal(size=(3, 4)).astype(np.float32)
  b = rng.normal(size=(4, 5)).astype(np.float32)
  ba = rng.normal(size=(2, 3, 4)).astype(np.float32)
  bb = rng.normal(size=(2, 4, 5)).astype(np.float32)
  bk = rng.normal(size=(2, 5, 4)).astype(np.float32)
  expected = (
    np.einsum("ij,jk->ik", a, b),
    np.einsum("bij,bjk->bik", ba, bb),
    np.einsum("btd,bsd->bts", ba, bk),
    np.einsum("ij,jk", a, b),
  )

  got = _run(contractions, (a, b, ba, bb, bk), backend, snippets=("stablehlo.dot_general",))
  for g, ref in zip(got, expected, strict=True):
    np.testing.assert_allclose(g, ref, rtol=1e-5, atol=1e-5)


@_BACKENDS
def test_gather_and_scatter_add(backend):
  @dsl.program(
    dsl.TensorSpec((6, 4), np.float32),
    dsl.TensorSpec((2, 3), np.int32),
    dsl.TensorSpec((2, 5, 4), np.float32),
    dsl.TensorSpec((3,), np.int32),
    dsl.TensorSpec((5,), np.int32),
    dsl.TensorSpec((5,), np.float32),
    dsl.TensorSpec((), np.int32),
  )
  def index_ops(table, tok_ids, seq, pos_ids, s_idx, s_vals, scalar_idx):
    emb = dsl.gather(table, tok_ids, axis=0)
    picked = dsl.gather(seq, pos_ids, axis=1)
    row = dsl.gather(table, scalar_idx, axis=0)
    # Scatter-add 1D (with duplicate indices), 2D axis=0 (embedding gradient), 3D axis=1, and scalar index.
    sc1d = dsl.scatter_add((4,), s_idx, s_vals, axis=0)
    sc2d = dsl.scatter_add((6, 4), tok_ids, emb, axis=0)
    sc3d = dsl.scatter_add((2, 5, 4), pos_ids, picked, axis=1)
    sc_row = dsl.scatter_add((6, 4), scalar_idx, row, axis=0)
    return emb, picked, row, sc1d, sc2d, sc3d, sc_row

  rng = np.random.default_rng(4)
  table = rng.normal(size=(6, 4)).astype(np.float32)
  tok_ids = np.array([[0, 3, -1], [3, 0, 2]], dtype=np.int32)
  seq = rng.normal(size=(2, 5, 4)).astype(np.float32)
  pos_ids = np.array([4, 1, -2], dtype=np.int32)
  s_idx = np.array([1, 0, 1, -1, 1], dtype=np.int32)
  s_vals = np.array([1.25, 2.0, -0.5, 3.0, 0.75], dtype=np.float32)
  scalar_idx = np.array(2, dtype=np.int32)

  ref_emb = np.take(table, tok_ids, axis=0)
  ref_picked = np.take(seq, pos_ids, axis=1)
  ref_row = np.take(table, scalar_idx, axis=0)
  ref_sc1d = np.zeros((4,), dtype=np.float32)
  np.add.at(ref_sc1d, s_idx, s_vals)
  ref_sc2d = np.zeros((6, 4), dtype=np.float32)
  np.add.at(ref_sc2d, tok_ids, ref_emb)
  ref_sc3d = np.zeros((2, 5, 4), dtype=np.float32)
  np.add.at(ref_sc3d, (slice(None), pos_ids), ref_picked)
  ref_sc_row = np.zeros((6, 4), dtype=np.float32)
  np.add.at(ref_sc_row, scalar_idx, ref_row)
  expected = (ref_emb, ref_picked, ref_row, ref_sc1d, ref_sc2d, ref_sc3d, ref_sc_row)

  args = (table, tok_ids, seq, pos_ids, s_idx, s_vals, scalar_idx)
  got = _run(index_ops, args, backend, snippets=("stablehlo.gather", "stablehlo.scatter"))
  for g, ref in zip(got, expected, strict=True):
    np.testing.assert_allclose(g, ref, rtol=1e-5, atol=1e-6)


@_BACKENDS
def test_cond_single_and_tuple_outputs(backend):
  @dsl.program(dsl.TensorSpec((), np.bool_), dsl.TensorSpec((4,), np.float32), dsl.TensorSpec((4,), np.float32))
  def branch(pred, x, y):
    single = dsl.cond(pred, lambda a: a * 2.0 + 1.0, lambda a: -a, x)
    pair_a, pair_b = dsl.cond(
      pred,
      lambda xy: (xy[0] + xy[1], xy[0].sum()),
      lambda xy: (xy[0] - xy[1], xy[1].sum()),
      (x, y),
    )
    return single, pair_a, pair_b

  x = np.array([1.0, -2.0, 3.0, 0.5], dtype=np.float32)
  y = np.array([0.25, 1.5, -1.0, 2.0], dtype=np.float32)

  for flag in (True, False):
    p = np.array(flag, dtype=np.bool_)
    expected = (
      x * 2.0 + 1.0 if flag else -x,
      x + y if flag else x - y,
      np.array(x.sum() if flag else y.sum(), dtype=np.float32),
    )
    got = _run(branch, (p, x, y), backend, snippets=("stablehlo.case",))
    for g, ref in zip(got, expected, strict=True):
      np.testing.assert_allclose(g, ref, rtol=1e-5, atol=1e-6)

  if backend is None:
    rep = dsl.show_rewrite(branch.__parakeet_fn__, np.array(True, dtype=np.bool_), x, y)
    assert "if " in rep.before_ir


@_BACKENDS
def test_scan_carry_passing_nested_cond_and_empty(backend):
  @dsl.program(
    dsl.TensorSpec((3,), np.float32),
    dsl.TensorSpec((5, 3), np.float32),
    dsl.TensorSpec((5, 3), np.float32),
    dsl.TensorSpec((5,), np.bool_),
  )
  def gated_scan(init_h, xs, gates, resets):
    def step(carry, inputs):
      h, running_sum = carry
      x_t, g_t, r_t = inputs
      alpha = g_t.sigmoid()
      updated = alpha * h + (1.0 - alpha) * x_t
      new_h = dsl.cond(r_t, lambda pair: pair[0], lambda pair: pair[1], (x_t, updated))
      new_sum = running_sum + new_h.sum()
      return (new_h, new_sum), new_h

    (final_h, final_sum), ys = dsl.scan(step, (init_h, init_h.sum()), (xs, gates, resets))
    return final_h, final_sum, ys

  rng = np.random.default_rng(5)
  init_h = rng.normal(size=(3,)).astype(np.float32)
  xs = rng.normal(size=(5, 3)).astype(np.float32)
  gates = rng.normal(size=(5, 3)).astype(np.float32)
  resets = np.array([False, True, False, False, True], dtype=np.bool_)

  h = init_h.copy()
  running = np.float32(h.sum())
  ys_ref = []
  for t in range(5):
    alpha = np.float32(1.0) / (np.float32(1.0) + np.exp(-gates[t]))
    updated = alpha * h + (np.float32(1.0) - alpha) * xs[t]
    h = xs[t].copy() if resets[t] else updated
    running = running + h.sum()
    ys_ref.append(h.copy())
  expected = (h, np.array(running, dtype=np.float32), np.stack(ys_ref, axis=0))

  got = _run(gated_scan, (init_h, xs, gates, resets), backend, snippets=("stablehlo.while", "stablehlo.case"))
  for g, ref in zip(got, expected, strict=True):
    np.testing.assert_allclose(g, ref, rtol=1e-5, atol=1e-5)

  if backend is None:
    rep = dsl.show_rewrite(gated_scan.__parakeet_fn__, init_h, xs, gates, resets)
    assert "for " in rep.before_ir and "if " in rep.before_ir

  # Empty scan (length 0) preserves init carry and produces leading-0 ys.
  @dsl.program(dsl.TensorSpec((3,), np.float32), dsl.TensorSpec((0, 3), np.float32))
  def empty_scan(init_c, empty_xs):
    return dsl.scan(lambda c, x: (c + x, c), init_c, empty_xs)

  empty_xs = np.zeros((0, 3), dtype=np.float32)
  c_out, y_out = _run(empty_scan, (init_h, empty_xs), backend)
  np.testing.assert_array_equal(c_out, init_h)
  assert y_out.shape == (0, 3)


def test_array_program_validation_errors():
  with pytest.raises(ValueError, match="dimension mismatch"):
    dsl.program(dsl.TensorSpec((3, 4)), dsl.TensorSpec((5, 2)))(lambda x, y: dsl.einsum("ij,jk->ik", x, y))
  with pytest.raises(ValueError, match="ellipsis"):
    dsl.program(dsl.TensorSpec((3, 4)), dsl.TensorSpec((4, 2)))(lambda x, y: dsl.einsum("...ij,...jk->...ik", x, y))
  with pytest.raises(TypeError, match="integer"):
    dsl.program(dsl.TensorSpec((4, 3)), dsl.TensorSpec((2,), np.float32))(lambda p, i: dsl.gather(p, i))
  with pytest.raises(ValueError, match="updates shape"):
    dsl.program(dsl.TensorSpec((3,), np.int32), dsl.TensorSpec((4,), np.float32))(
      lambda i, u: dsl.scatter_add((5,), i, u)
    )
  with pytest.raises(TypeError, match="matching shapes and dtypes"):
    dsl.program(dsl.TensorSpec((), np.bool_), dsl.TensorSpec((3,)))(
      lambda p, x: dsl.cond(p, lambda a: a, lambda a: a.sum(), x)
    )
  with pytest.raises(TypeError, match="carry shapes and dtypes"):
    dsl.program(dsl.TensorSpec((3,)), dsl.TensorSpec((4, 3)))(
      lambda c, xs: dsl.scan(lambda carry, x: (carry.sum(), x), c, xs)
    )
  with pytest.raises(TypeError, match="floating-point"):
    dsl.program(dsl.TensorSpec((4,), np.int32))(lambda x: x.rsqrt())
  with pytest.raises(TypeError, match="unsupported array-program dtype"):
    dsl.program(dsl.TensorSpec((4,), np.float32))(lambda x: x.astype(np.uint8))


@_BACKENDS
def test_end_to_end_mini_transformer_block(backend):
  B, T, D, H = 2, 6, 8, 16

  def rms_norm(x, weight, eps=1e-5):
    return x * ((x * x).mean(axis=-1, keepdims=True) + eps).rsqrt() * weight

  @dsl.program(
    dsl.TensorSpec((B, T, D), np.float32),
    dsl.TensorSpec((D,), np.float32),
    dsl.TensorSpec((D, D), np.float32),
    dsl.TensorSpec((D, D), np.float32),
    dsl.TensorSpec((D, D), np.float32),
    dsl.TensorSpec((D, D), np.float32),
    dsl.TensorSpec((T, T), np.bool_),
    dsl.TensorSpec((D,), np.float32),
    dsl.TensorSpec((D, H), np.float32),
    dsl.TensorSpec((D, H), np.float32),
    dsl.TensorSpec((H, D), np.float32),
  )
  def transformer_block(x, w_norm1, wq, wk, wv, wo, causal_mask, w_norm2, w_gate, w_up, w_down):
    # Pre-norm causal self-attention
    h = rms_norm(x, w_norm1)
    q = dsl.einsum("btd,df->btf", h, wq)
    k = dsl.einsum("btd,df->btf", h, wk)
    v = dsl.einsum("btd,df->btf", h, wv)
    scale = float(D**-0.5)
    scores = dsl.einsum("btd,bsd->bts", q, k) * scale
    masked = causal_mask.select(scores, -1e9)
    probs = masked.softmax(axis=-1)
    ctx = dsl.einsum("bts,bsd->btd", probs, v)
    x = x + dsl.einsum("btd,df->btf", ctx, wo)

    # Pre-norm SwiGLU residual MLP
    h2 = rms_norm(x, w_norm2)
    gate = dsl.einsum("btd,dh->bth", h2, w_gate).silu()
    up = dsl.einsum("btd,dh->bth", h2, w_up)
    mlp = dsl.einsum("bth,hd->btd", gate * up, w_down)
    return x + mlp

  rng = np.random.default_rng(42)
  x = rng.normal(size=(B, T, D)).astype(np.float32) * 0.5
  w_norm1 = (1.0 + 0.1 * rng.normal(size=(D,))).astype(np.float32)
  wq = (rng.normal(size=(D, D)) * 0.25).astype(np.float32)
  wk = (rng.normal(size=(D, D)) * 0.25).astype(np.float32)
  wv = (rng.normal(size=(D, D)) * 0.25).astype(np.float32)
  wo = (rng.normal(size=(D, D)) * 0.25).astype(np.float32)
  causal_mask = np.tril(np.ones((T, T), dtype=np.bool_))
  w_norm2 = (1.0 + 0.1 * rng.normal(size=(D,))).astype(np.float32)
  w_gate = (rng.normal(size=(D, H)) * 0.25).astype(np.float32)
  w_up = (rng.normal(size=(D, H)) * 0.25).astype(np.float32)
  w_down = (rng.normal(size=(H, D)) * 0.25).astype(np.float32)

  def np_rms_norm(arr, w, eps=1e-5):
    return arr / np.sqrt(np.mean(arr * arr, axis=-1, keepdims=True) + np.float32(eps)) * w

  h = np_rms_norm(x, w_norm1)
  q = np.einsum("btd,df->btf", h, wq)
  k = np.einsum("btd,df->btf", h, wk)
  v = np.einsum("btd,df->btf", h, wv)
  scores = np.einsum("btd,bsd->bts", q, k) * np.float32(D**-0.5)
  masked = np.where(causal_mask, scores, np.float32(-1e9))
  m = np.max(masked, axis=-1, keepdims=True)
  probs = np.exp(masked - m)
  probs = probs / np.sum(probs, axis=-1, keepdims=True)
  ctx = np.einsum("bts,bsd->btd", probs, v)
  x_ref = x + np.einsum("btd,df->btf", ctx, wo)
  h2 = np_rms_norm(x_ref, w_norm2)
  g = np.einsum("btd,dh->bth", h2, w_gate)
  gate = g / (np.float32(1.0) + np.exp(-g))
  up = np.einsum("btd,dh->bth", h2, w_up)
  expected = x_ref + np.einsum("bth,hd->btd", gate * up, w_down)

  args = (x, w_norm1, wq, wk, wv, wo, causal_mask, w_norm2, w_gate, w_up, w_down)
  got = _run(
    transformer_block,
    args,
    backend,
    snippets=("stablehlo.dot_general", "stablehlo.rsqrt", "stablehlo.exponential", "stablehlo.select"),
  )
  np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-5)
