"""Tests for par.nn, par.optim, par.tree_map, and par.Alphabet / par.Vocab."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par


def test_alphabet_and_vocab_python_and_jit():
  dna = par.Alphabet("ACGT")
  gc = par.Alphabet.mask("GC")

  assert len(dna) == 4
  assert dna.code("A") == 0 and dna.code("T") == 3
  codes = dna.encode("ACGTacgtN")
  np.testing.assert_array_equal(codes, np.array([0, 1, 2, 3, 0, 1, 2, 3, 4], dtype=np.uint8))
  assert dna.decode(codes) == "ACGTACGT?"

  # Works on list[str] directly inside @par.jit with zero IntEnum/dict boilerplate
  @par.jit
  def gc_and_codes(reads):
    return par.map(lambda seq: (dna[seq], np.mean(gc[seq].astype(np.float32))), reads)

  reads = ["ACGTACGT", "GGGGCCCC", "AAAATTTT"]
  out_codes, out_gc = gc_and_codes(reads)
  np.testing.assert_array_equal(out_codes[0], np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.uint8))
  np.testing.assert_allclose(out_gc, np.array([0.5, 1.0, 0.0], dtype=np.float32))

  # RaggedArray encoding
  rag = dna.encode(["ACG", "TTTTA"])
  assert isinstance(rag, par.RaggedArray)
  assert len(rag) == 2
  np.testing.assert_array_equal(rag[0], np.array([0, 1, 2], dtype=np.uint8))
  np.testing.assert_array_equal(rag[1], np.array([3, 3, 3, 3, 0], dtype=np.uint8))

  # Vocab roundtrip (Python + inside @par.jit)
  text = "parakeet compiles python!"
  vocab = par.Vocab.from_text(text)
  ids = vocab.encode(text)
  assert vocab.decode(ids) == text

  @par.jit
  def jit_encode(raw_bytes):
    return vocab[raw_bytes]

  np.testing.assert_array_equal(jit_encode(text.encode("ascii")), ids)


def test_nn_module_normal_init_autodiff_and_compiled_adam():
  class TinyGPT(par.nn.Module):
    def __init__(self, vocab: int, context: int, width: int, heads: int, layers: int, rng):
      self.wte = par.nn.Embedding(vocab, width, rng=rng)
      self.wpe = rng.normal(0.0, 0.02, (context, width)).astype(np.float32)
      self.blocks = tuple(par.nn.TransformerBlock(width, heads, rng=rng) for _ in range(layers))
      self.ln_f = par.nn.LayerNorm(width)
      self.head = par.nn.Linear(width, vocab, bias=False, rng=rng, std=0.02)

    def __call__(self, tokens, mask=None):
      x = self.wte(tokens) + self.wpe
      for blk in self.blocks:
        x = blk(x, mask=mask)
      return self.head(self.ln_f(x))

  rng = np.random.default_rng(0)
  model = TinyGPT(vocab=32, context=16, width=32, heads=2, layers=2, rng=rng)
  assert len(model.parameters()) > 10

  tokens = rng.integers(0, 32, size=(4, 16), dtype=np.int64)
  targets = rng.integers(0, 32, size=(4, 16), dtype=np.int64)
  mask = par.nn.causal_mask(16)

  def loss_fn(m, tok, tgt, cas):
    return par.nn.cross_entropy(m(tok, mask=cas), tgt)

  vg = par.value_and_grad(loss_fn)

  # 1. Host Python Adam via par.optim.Adam
  opt = par.optim.Adam(model, lr=3e-3)
  m_host = par.tree_map_arrays(np.copy, model)
  losses_host = []
  for _ in range(4):
    lv, grads = vg(m_host, tokens, targets, mask)
    losses_host.append(float(lv))
    m_host = opt.update(m_host, grads)

  # 2. Compiled Adam step via par.optim.adam_step inside @par.jit
  @par.jit
  def compiled_step(m, st_m, st_v, step, tok, tgt, cas):
    lv, grads = vg(m, tok, tgt, cas)
    m, st_m, st_v = par.optim.adam_step(m, grads, st_m, st_v, step, lr=3e-3)
    return lv, m, st_m, st_v

  m_jit = par.tree_map_arrays(np.copy, model)
  st_m, st_v = par.optim.adam_init(m_jit)
  losses_jit = []
  for s in range(1, 5):
    lv, m_jit, st_m, st_v = compiled_step(m_jit, st_m, st_v, np.float32(s), tokens, targets, mask)
    losses_jit.append(float(lv))

  assert losses_host[-1] < losses_host[0]
  np.testing.assert_allclose(losses_jit, losses_host, rtol=1e-4, atol=1e-4)
  assert m_host.head.weight.dtype == np.float32
  assert m_jit.head.weight.dtype == np.float32


def test_optim_preserves_float32_and_non_floating_buffers():
  class MaskedLinear(par.nn.Module):
    def __init__(self, rng):
      self.linear = par.nn.Linear(4, 4, rng=rng, dtype=np.float32)
      self.mask = par.nn.causal_mask(4)

    def __call__(self, x):
      return np.where(self.mask, self.linear(x), np.float32(0.0))

  rng = np.random.default_rng(1)
  mod = MaskedLinear(rng)
  assert all(p.dtype == np.float32 for p in mod.parameters())
  assert len(mod.parameters()) == 2  # weight + bias, NOT bool mask

  x = rng.standard_normal((4, 4)).astype(np.float32)
  vg = par.value_and_grad(lambda m, inp: np.mean(m(inp) ** 2))
  _, grads = vg(mod, x)

  # Host Adam with integer step keeps float32 and preserves bool mask
  opt = par.optim.Adam(mod, lr=1e-2)
  mod_h = opt.update(mod, grads)
  assert mod_h.linear.weight.dtype == np.float32
  assert mod_h.mask.dtype == np.bool_
  np.testing.assert_array_equal(mod_h.mask, mod.mask)

  # Compiled adam_step with integer step keeps float32 and preserves bool mask
  @par.jit
  def jit_adam(m, g, sm, sv, step):
    return par.optim.adam_step(m, g, sm, sv, step, lr=1e-2)

  sm, sv = par.optim.adam_init(mod)
  mod_j, _, _ = jit_adam(mod, grads, sm, sv, 1)
  assert mod_j.linear.weight.dtype == np.float32
  assert mod_j.mask.dtype == np.bool_
  np.testing.assert_array_equal(mod_j.mask, mod.mask)


def test_tree_map_complex_and_vocab_edge_cases():
  @par.jit
  def shift_complex(z):
    return par.tree_map_arrays(lambda a: a + np.complex64(1j), z)

  z = np.ones(4, dtype=np.complex64)
  out = shift_complex(z)
  np.testing.assert_allclose(out, np.full(4, 1.0 + 1.0j, dtype=np.complex64))

  dna = par.Alphabet("ACGT")
  assert dna.encode([]).shape == (0,)
  np.testing.assert_array_equal(dna.encode([65, 67, 71, 84]), np.array([0, 1, 2, 3], dtype=np.uint8))
  assert dna.code("é") == dna.unknown

  gc = par.Alphabet.mask("GC")
  with pytest.raises(ValueError, match="custom indicator masks"):
    gc.decode([0, 1])

  vocab = par.Vocab.from_text("abc")
  with pytest.raises(KeyError):
    vocab.encode("az")
  with pytest.raises(KeyError):
    vocab.encode("aé")
  with pytest.raises(IndexError):
    vocab.decode([-1])

  with pytest.raises(ValueError, match="unsupported activation"):
    par.nn.MLP(4, activation="swish")


@pytest.mark.parametrize("backend", [None, "c", "multicore"])
def test_rectangular_attention_intersects_masks_and_excludes_values(backend):
  def attention(q, k, v, mask):
    return par.nn.scaled_dot_product_attention(q, k, v, causal=True, mask=mask)

  def causal(q, k, v):
    return par.nn.scaled_dot_product_attention(q, k, v, causal=True)

  def masked(q, k, v, mask):
    return par.nn.scaled_dot_product_attention(q, k, v, mask=mask)

  run = par.jit(attention, backend=backend) if backend else attention
  triangular = par.jit(causal, backend=backend) if backend else causal
  filtered = par.jit(masked, backend=backend) if backend else masked
  q = np.zeros((2, 1))
  k = np.zeros((3, 1))
  v = np.array([[2.0], [6.0], [16.0]])
  allow = np.ones((2, 3), dtype=bool)
  np.testing.assert_allclose(triangular(q, k, v), [[2.0], [4.0]])
  np.testing.assert_allclose(triangular(q[:1], k, v), [[2.0]])
  np.testing.assert_allclose(run(q, k, v, allow), [[2.0], [4.0]])
  allow[0] = False
  v[2] = 1e20
  np.testing.assert_allclose(run(q, k, v, allow), [[0.0], [4.0]])
  np.testing.assert_allclose(filtered(q, k, v, np.zeros_like(allow)), np.zeros_like(q))
  np.testing.assert_allclose(triangular(q, k[:0], v[:0]), np.zeros_like(q))


def test_attention_excluded_values_have_zero_gradient():
  def loss(v, q, k, mask):
    return np.sum(par.nn.scaled_dot_product_attention(q, k, v, causal=True, mask=mask))

  v = np.array([[2.0], [6.0], [16.0]])
  mask = np.array([[False, False, False], [True, True, True]])
  grad = par.grad(loss)(v, np.zeros((2, 1)), np.zeros((3, 1)), mask)
  np.testing.assert_allclose(grad, [[0.5], [0.5], [0.0]])


@pytest.mark.parametrize("backend", [None, "c", "multicore"])
@pytest.mark.parametrize("axis", [0, -2, -1])
def test_normalization_vector_axis(backend, axis):
  def first(x, g, b):
    return par.nn.layer_norm(x, g, b, axis=0), par.nn.rms_norm(x, g, axis=0)

  def negative(x, g, b):
    return par.nn.layer_norm(x, g, b, axis=-2), par.nn.rms_norm(x, g, axis=-2)

  def last(x, g, b):
    return par.nn.layer_norm(x, g, b), par.nn.rms_norm(x, g)

  norms = {0: first, -2: negative, -1: last}[axis]
  run = par.jit(norms, backend=backend) if backend else norms
  for shape in [(2, 1), (2, 2), (2, 3)]:
    x = np.arange(1, 1 + np.prod(shape), dtype=np.float64).reshape(shape)
    g = np.arange(1.0, 1.0 + shape[axis])
    b = 3 * g
    gain, bias = (g, b) if axis == -1 else (g[:, None], b[:, None])
    delta = x - np.mean(x, axis=axis, keepdims=True)
    layer, rms = run(x, g, b)
    assert layer.shape == rms.shape == x.shape
    np.testing.assert_allclose(layer, delta / np.sqrt(np.mean(delta**2, axis=axis, keepdims=True) + 1e-5) * gain + bias)
    np.testing.assert_allclose(rms, x / np.sqrt(np.mean(x**2, axis=axis, keepdims=True) + 1e-5) * gain)
  with pytest.raises(ValueError, match="normalization vector"):
    run(x, np.ones(4), b)


@pytest.mark.parametrize("backend", [None, "c", "multicore"])
def test_causal_attention_shared_and_per_head_masks(backend):
  model = par.nn.CausalSelfAttention(4, 2, rng=np.random.default_rng(1))
  model.wq.weight[:] = 0
  model.wk.weight[:] = 0
  model.wv.weight[:] = np.eye(4)
  model.wo.weight[:] = np.eye(4)

  def attend(layer, x, mask):
    return layer(x, mask)

  run = par.jit(attend, backend=backend) if backend else attend
  x = np.arange(1, 13, dtype=np.float32).reshape(3, 4)
  shared = np.array([[False, False, False], [False, True, True], [True, False, True]])
  expected = np.stack([np.zeros_like(x[0]), x[1], (x[0] + x[2]) / 2])
  for batch in (x, x[None]):
    np.testing.assert_allclose(run(model, batch, shared), expected.reshape(batch.shape))
    per_head = np.stack([shared, np.zeros_like(shared)])
    partial = expected.copy()
    partial[:, 2:] = 0
    np.testing.assert_allclose(run(model, batch, per_head), partial.reshape(batch.shape))
