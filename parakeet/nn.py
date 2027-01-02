"""Minimal, composable neural-network primitives and Pythonic modules.

Every functional helper is plain NumPy so Parakeet's algebraic passes
(monoidal FlashAttention, cut cross-entropy, warp-row LayerNorm, and fused
elementwise loops) trigger automatically.  Every `Module` subclass is a
normal Python object with a standard `__init__` that crosses `@par.jit`,
`par.value_and_grad`, `par.to_device`, and `par.tree_map` with zero
`PyObject` overhead.
"""

from __future__ import annotations

import numpy as np

from .tree import tree_floating_leaves

# ---------------------------------------------------------------------------
# Functional primitives
# ---------------------------------------------------------------------------


def relu(x):
  """Rectified linear unit: `np.maximum(x, 0)`."""
  return np.maximum(x, 0)


def gelu(x):
  """Tanh-approximated GELU activation."""
  c = np.float32(0.7978845608) if x.dtype == np.float32 else 0.7978845608
  k = np.float32(0.044715) if x.dtype == np.float32 else 0.044715
  half = np.float32(0.5) if x.dtype == np.float32 else 0.5
  one = np.float32(1.0) if x.dtype == np.float32 else 1.0
  return half * x * (one + np.tanh(c * (x + k * x * x * x)))


def silu(x):
  """SiLU / Swish activation: `x / (1 + exp(-x))`."""
  one = np.float32(1.0) if x.dtype == np.float32 else 1.0
  return x / (one + np.exp(-x))


def softmax(x, axis: int = -1):
  """Numerically stable softmax along `axis` (compiles to fused 1-pass online rescaled reduction)."""
  shifted = x - np.max(x, axis=axis, keepdims=True)
  exps = np.exp(shifted)
  return exps / np.sum(exps, axis=axis, keepdims=True)


def log_softmax(x, axis: int = -1):
  """Numerically stable log-softmax along `axis`."""
  shifted = x - np.max(x, axis=axis, keepdims=True)
  return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def _norm_parameter(x, parameter, axis):
  if np.ndim(parameter) != 1 or isinstance(axis, tuple):
    return parameter
  if parameter.shape[0] != x.shape[axis]:
    raise ValueError("normalization vector length must match the selected axis")
  if axis == -1 or axis == x.ndim - 1:
    return parameter
  vector = parameter.reshape((1,) * (x.ndim - 1) + (parameter.shape[0],))
  return np.swapaxes(vector, -1, axis)


def layer_norm(x, gain, bias, eps=1e-5, axis: int = -1):
  """Normalize along `axis`. Vector gain and bias index that axis, including non-final axes."""
  gain = _norm_parameter(x, gain, axis)
  bias = _norm_parameter(x, bias, axis)
  mu = np.mean(x, axis=axis, keepdims=True)
  diff = x - mu
  var = np.mean(diff * diff, axis=axis, keepdims=True)
  eps_v = np.float32(eps) if x.dtype == np.float32 else eps
  return diff / np.sqrt(var + eps_v) * gain + bias


def rms_norm(x, gain, eps=1e-5, axis: int = -1):
  """Normalize by the root mean square along `axis`. Vector gain indexes that axis."""
  gain = _norm_parameter(x, gain, axis)
  ms = np.mean(x * x, axis=axis, keepdims=True)
  eps_v = np.float32(eps) if x.dtype == np.float32 else eps
  return x / np.sqrt(ms + eps_v) * gain


def causal_mask(seq_len: int):
  """Lower-triangular boolean mask of shape `(seq_len, seq_len)`."""
  return _causal_mask(seq_len, seq_len)


def _causal_mask(queries, keys):
  return np.arange(queries)[:, None] >= np.arange(keys)[None, :]


def _masked_softmax(scores):
  # A fully masked row has peak -inf and zero mass. Avoid both -inf - -inf and 0/0.
  peak = np.max(scores, axis=-1, keepdims=True)
  weights = np.exp(scores - np.where(peak == -np.inf, 0, peak))
  total = np.sum(weights, axis=-1, keepdims=True)
  return weights / np.where(total == 0, 1, total)


def scaled_dot_product_attention(q, k, v, *, causal: bool = False, mask=None):
  """Attend to keys allowed by a boolean mask, returning zeros for fully masked rows.

  Causality is upper-left aligned. Query i can attend only to keys j <= i,
  even for unequal lengths or when an additional mask is supplied.
  """
  if k.shape[-2] == 0:
    return np.zeros(q.shape[:-1] + (v.shape[-1],), dtype=q.dtype)
  out, valid = _attention_output(q, k, v, causal, mask)
  return out if valid is None else np.where(valid, out, 0)


def _attention_output(q, k, v, causal, mask):
  head_dim = q.shape[-1]
  scale = np.float32(1.0 / np.sqrt(np.float32(head_dim))) if q.dtype == np.float32 else (1.0 / np.sqrt(head_dim))
  scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
  valid = None
  if mask is not None:
    allowed = (_causal_mask(q.shape[-2], k.shape[-2]) & mask) if causal else mask
    valid = np.any(allowed, axis=-1, keepdims=True)
    # Permit a finite softmax on empty rows and discard its value and gradient.
    scores = np.where(allowed | ~valid, scores, -np.inf)
  elif causal:
    scores = np.where(_causal_mask(q.shape[-2], k.shape[-2]), scores, -np.inf)
  return np.matmul(softmax(scores, axis=-1), v), valid


def cross_entropy(logits, targets):
  """Mean cross-entropy loss for `(N, V)` or `(B, T, V)` logits and integer targets."""
  if logits.ndim == 3:
    b, t, v = logits.shape
    flat_logits = logits.reshape((b * t, v))
    flat_targets = targets.reshape((b * t,))
  else:
    flat_logits = logits
    flat_targets = targets
  shifted = flat_logits - np.max(flat_logits, axis=1, keepdims=True)
  log_denom = np.log(np.sum(np.exp(shifted), axis=1))
  picked = shifted[np.arange(flat_logits.shape[0]), flat_targets]
  return -np.mean(picked - log_denom)


# ---------------------------------------------------------------------------
# Pythonic Module hierarchy
# ---------------------------------------------------------------------------


def _default_rng(rng):
  return np.random.default_rng() if rng is None else rng


class Module:
  """Base class for trainable Parakeet modules with ordinary Python `__init__`."""

  __parakeet_record__ = True

  def parameters(self) -> list:
    """Return all floating/complex parameter arrays in deterministic depth-first order."""
    return tree_floating_leaves(self)

  def __repr__(self) -> str:
    parts = [
      f"{k}={type(v).__name__}{tuple(v.shape)}" if isinstance(v, np.ndarray) else f"{k}={v!r}"
      for k, v in self.__dict__.items()
    ]
    return f"{type(self).__name__}({', '.join(parts)})"


class Linear(Module):
  """Affine linear projection `x @ weight (+ bias)`."""

  def __init__(
    self,
    in_features: int,
    out_features: int,
    *,
    bias: bool = True,
    rng=None,
    dtype=np.float32,
    std: float | None = None,
  ):
    g = _default_rng(rng)
    scale = (1.0 / np.sqrt(in_features)) if std is None else float(std)
    self.weight = g.normal(0.0, scale, (in_features, out_features)).astype(dtype)
    self.bias = np.zeros(out_features, dtype=dtype) if bias else None

  def __call__(self, x):
    y = x @ self.weight
    if self.bias is not None:
      return y + self.bias
    return y


class LayerNorm(Module):
  """Learnable last-axis layer normalization module (`gain`, `bias`, `eps`)."""

  def __init__(self, width: int, *, eps: float = 1e-5, dtype=np.float32):
    self.gain = np.ones(width, dtype=dtype)
    self.bias = np.zeros(width, dtype=dtype)
    self.eps = float(eps)

  def __call__(self, x):
    return layer_norm(x, self.gain, self.bias, eps=self.eps, axis=-1)


class Embedding(Module):
  """Lookup table mapping integer token indices to dense vectors of size `width`."""

  def __init__(self, num_embeddings: int, width: int, *, rng=None, dtype=np.float32, std: float = 0.02):
    g = _default_rng(rng)
    self.weight = g.normal(0.0, std, (num_embeddings, width)).astype(dtype)

  def __call__(self, indices):
    if indices.ndim == 2:
      b, t = indices.shape
      return self.weight[indices.reshape((b * t,))].reshape((b, t, self.weight.shape[1]))
    return self.weight[indices]


class MLP(Module):
  """Two-layer feed-forward network `fc2(act(fc1(x)))` with `tanh`/`gelu`/`silu`/`relu` activation."""

  def __init__(
    self,
    width: int,
    hidden: int | None = None,
    *,
    activation: str = "tanh",
    rng=None,
    dtype=np.float32,
    std: float = 0.02,
  ):
    if activation not in ("tanh", "gelu", "silu", "relu"):
      raise ValueError(f"unsupported activation {activation!r}; expected one of 'tanh', 'gelu', 'silu', 'relu'")
    g = _default_rng(rng)
    h = 4 * width if hidden is None else hidden
    self.fc1 = Linear(width, h, rng=g, dtype=dtype, std=std)
    self.fc2 = Linear(h, width, rng=g, dtype=dtype, std=std)
    self.activation = activation

  def __call__(self, x):
    h = self.fc1(x)
    if self.activation == "tanh":
      h = np.tanh(h)
    elif self.activation == "gelu":
      h = gelu(h)
    elif self.activation == "silu":
      h = silu(h)
    else:
      h = relu(h)
    return self.fc2(h)


class CausalSelfAttention(Module):
  """Multi-head causal self-attention compiling automatically to fused FlashAttention."""

  def __init__(self, width: int, heads: int, *, rng=None, dtype=np.float32, std: float = 0.02):
    if width % heads != 0:
      raise ValueError(f"width ({width}) must be divisible by heads ({heads})")
    g = _default_rng(rng)
    self.heads = int(heads)
    self.wq = Linear(width, width, bias=False, rng=g, dtype=dtype, std=std)
    self.wk = Linear(width, width, bias=False, rng=g, dtype=dtype, std=std)
    self.wv = Linear(width, width, bias=False, rng=g, dtype=dtype, std=std)
    self.wo = Linear(width, width, bias=False, rng=g, dtype=dtype, std=std)

  def __call__(self, x, mask=None):
    heads = x.shape[:-1] + (self.heads, x.shape[-1] // self.heads)
    q = np.swapaxes(self.wq(x).reshape(heads), -3, -2)
    k = np.swapaxes(self.wk(x).reshape(heads), -3, -2)
    v = np.swapaxes(self.wv(x).reshape(heads), -3, -2)
    out, valid = _attention_output(q, k, v, True, mask)
    # Head-specific masks must be applied before projection. A shared row
    # mask commutes with the bias-free projection, keeping the transpose
    # adjacent to the attention output so it can be folded into the tile.
    if valid is not None and valid.ndim > 2:
      out = np.where(valid, out, 0)
    projected = self.wo(np.swapaxes(out, -3, -2).reshape(x.shape))
    if valid is not None and valid.ndim <= 2:
      projected = np.where(valid, projected, 0)
    return projected


class TransformerBlock(Module):
  """Pre-norm Transformer block combining `LayerNorm`, `CausalSelfAttention`, and `MLP`."""

  def __init__(
    self,
    width: int,
    heads: int,
    *,
    mlp_ratio: int = 4,
    activation: str = "tanh",
    rng=None,
    dtype=np.float32,
    std: float = 0.02,
  ):
    g = _default_rng(rng)
    self.ln1 = LayerNorm(width, dtype=dtype)
    self.attn = CausalSelfAttention(width, heads, rng=g, dtype=dtype, std=std)
    self.ln2 = LayerNorm(width, dtype=dtype)
    self.mlp = MLP(width, mlp_ratio * width, activation=activation, rng=g, dtype=dtype, std=std)

  def __call__(self, x, mask=None):
    x = x + self.attn(self.ln1(x), mask=mask)
    return x + self.mlp(self.ln2(x))
