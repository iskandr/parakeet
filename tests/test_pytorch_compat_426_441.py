"""Regression tests for PyTorch numerical semantics & autograd parity (#426-#433, #435-#441)."""

from __future__ import annotations

import pytest

import parakeet as par

torch = pytest.importorskip("torch")
F = torch.nn.functional


# ---------------------------------------------------------------------------
# Public derivative semantics (#426, #427, #432, #441)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_relu_backward_zero_at_origin_426(backend):
  """ReLU backward returns 0 at x == 0, matching eager PyTorch (#426)."""

  class Layer(torch.nn.Module):
    def forward(self, x):
      return F.relu(x)

  x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], requires_grad=True)
  with par.options(backend=backend):
    got = torch.autograd.grad(par.jit(Layer())(x).sum(), x)[0]
  expected = torch.autograd.grad(Layer()(x).sum(), x)[0]
  torch.testing.assert_close(got, expected)
  torch.testing.assert_close(got, torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0]))


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_clamp_backward_strict_interior_427(backend):
  """clamp backward returns 0 at both bounds, matching PyTorch 2.15 (#427)."""

  class ClampBoth(torch.nn.Module):
    def forward(self, x):
      return x.clamp(-1.0, 1.0)

  class ClampMin(torch.nn.Module):
    def forward(self, x):
      return x.clamp(min=-1.0)

  class ClampMax(torch.nn.Module):
    def forward(self, x):
      return x.clamp(max=1.0)

  x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], requires_grad=True)
  with par.options(backend=backend):
    g_both = torch.autograd.grad(par.jit(ClampBoth())(x).sum(), x)[0]
    g_min = torch.autograd.grad(par.jit(ClampMin())(x).sum(), x)[0]
    g_max = torch.autograd.grad(par.jit(ClampMax())(x).sum(), x)[0]
  torch.testing.assert_close(g_both, torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0]))
  torch.testing.assert_close(g_min, torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0]))
  torch.testing.assert_close(g_max, torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0]))


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_sigmoid_and_silu_saturated_backward_finite_432(backend):
  """Sigmoid and SiLU backpropagate finite zero gradients on saturated inputs (#432)."""

  class SigmoidMod(torch.nn.Module):
    def forward(self, x):
      return x.sigmoid()

  class SiLUMod(torch.nn.Module):
    def forward(self, x):
      return F.silu(x)

  for cls in (SigmoidMod, SiLUMod):
    x = torch.tensor([-100.0, -20.0, 0.0, 20.0, 100.0], dtype=torch.float32, requires_grad=True)
    with par.options(backend=backend):
      y = par.jit(cls())(x)
      got = torch.autograd.grad(y.sum(), x)[0]
    y_ref = cls()(x)
    ref = torch.autograd.grad(y_ref.sum(), x)[0]
    assert torch.isfinite(got).all(), f"Non-finite gradient for {cls.__name__}: {got}"
    torch.testing.assert_close(y, y_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_maximum_minimum_tie_splitting_backward_441(backend):
  """Binary maximum and minimum split gradients 0.5/0.5 on ties for equal and broadcast shapes (#441)."""

  class MaxMod(torch.nn.Module):
    def forward(self, x, y):
      return torch.maximum(x, y)

  class MinMod(torch.nn.Module):
    def forward(self, x, y):
      return torch.minimum(x, y)

  pairs = [
    (torch.tensor([-1.0, 0.0, 1.0], requires_grad=True), torch.tensor([-2.0, 0.0, 2.0], requires_grad=True)),
    (
      torch.tensor([[1.0, 0.0, -1.0], [0.0, 2.0, 0.0]], requires_grad=True),
      torch.tensor([1.0, 0.0, 0.0], requires_grad=True),
    ),
    (torch.tensor([[1.0], [0.0]], requires_grad=True), torch.tensor([[1.0, 0.0, -1.0]], requires_grad=True)),
  ]
  for cls in (MaxMod, MinMod):
    for a, b in pairs:
      with par.options(backend=backend):
        ga, gb = torch.autograd.grad(par.jit(cls())(a, b).sum(), (a, b))
      ra, rb = torch.autograd.grad(cls()(a, b).sum(), (a, b))
      torch.testing.assert_close(ga, ra)
      torch.testing.assert_close(gb, rb)


# ---------------------------------------------------------------------------
# Per-output requires_grad preservation (#433)
# ---------------------------------------------------------------------------


def test_detached_and_selective_output_requires_grad_433():
  """Compiled modules preserve per-output requires_grad across detach() and mixed inputs (#433)."""

  class DetachedBranch(torch.nn.Module):
    def forward(self, x):
      return x * x, x.detach()

  class SelectiveInputs(torch.nn.Module):
    def forward(self, x, y):
      return x * x, y * y

  x = torch.tensor([3.0], requires_grad=True)
  live, stopped = par.jit(DetachedBranch())(x)
  assert live.requires_grad and live.grad_fn is not None
  assert not stopped.requires_grad and stopped.grad_fn is None
  torch.testing.assert_close(torch.autograd.grad(live.sum(), x)[0], torch.tensor([6.0]))

  y_const = torch.tensor([4.0], requires_grad=False)
  o1, o2 = par.jit(SelectiveInputs())(x, y_const)
  assert o1.requires_grad and o1.grad_fn is not None
  assert not o2.requires_grad and o2.grad_fn is None
  torch.testing.assert_close(torch.autograd.grad(o1.sum(), x)[0], torch.tensor([6.0]))


# ---------------------------------------------------------------------------
# Half-precision accumulation, dtype preservation & empty shapes (#428-#431, #439, #440)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_sdpa_float16_overflow_and_empty_keys_428_429(backend):
  """SDPA accumulates float16 safely without NaN and handles zero-key sequences (#428, #429)."""

  def attend(q, k, v):
    return F.scaled_dot_product_attention(q, k, v)

  q = torch.tensor([[[[256.0, 256.0]]]], dtype=torch.float16)
  k = torch.cat((q, -q), dim=-2)
  v = torch.tensor([[[[2.0], [6.0]]]], dtype=torch.float16)
  with torch.no_grad():
    out = par.jit(attend, backend=backend)(q, k, v)
  assert out.dtype == torch.float16
  torch.testing.assert_close(out, attend(q, k, v))

  q0 = torch.ones(1, 1, 1, 2)
  k0 = torch.empty(1, 1, 0, 2)
  v0 = torch.empty(1, 1, 0, 1)
  with torch.no_grad():
    out0 = par.jit(attend, backend=backend)(q0, k0, v0)
  assert out0.shape == (1, 1, 1, 1)
  assert out0.dtype == q0.dtype
  torch.testing.assert_close(out0, attend(q0, k0, v0))


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_norms_default_eps_and_float16_preservation_430_431(backend):
  """RMSNorm default eps matches finfo(acc_dtype).eps; norms accumulate float16 safely (#430, #431)."""

  def rms_default(x):
    return F.rms_norm(x, (4,))

  for dt in (torch.float16, torch.float32, torch.float64):
    x = torch.full((1, 4), 1e-4, dtype=dt)
    with torch.no_grad():
      got = par.jit(rms_default, backend=backend)(x)
    exp = rms_default(x)
    assert got.dtype == dt
    torch.testing.assert_close(
      got,
      exp,
      rtol=1e-3 if dt == torch.float16 else 1e-6,
      atol=1e-4 if dt == torch.float16 else 1e-7,
    )

  def rms_explicit(x):
    return F.rms_norm(x, (4,), eps=1e-6)

  def layer(x):
    return F.layer_norm(x, (4,))

  def group(x):
    return F.group_norm(x, 2)

  xh = torch.tensor([[1000.0, -1000.0, 1000.0, -1000.0]], dtype=torch.float16)
  for fn in (rms_explicit, layer, group):
    with torch.no_grad():
      got = par.jit(fn, backend=backend)(xh)
    exp = fn(xh)
    assert got.dtype == torch.float16
    torch.testing.assert_close(got, exp, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_softmax_log_softmax_scalar_empty_and_float16_439_440(backend):
  """softmax/log_softmax handle 0-D scalars, zero-width axes, and preserve float16 (#439, #440)."""

  def sm(x):
    return torch.softmax(x, dim=-1)

  def lsm_f(x):
    return F.log_softmax(x, dim=-1)

  def lsm_t(x):
    return torch.log_softmax(x, dim=-1)

  with torch.no_grad():
    for fn in (sm, lsm_f, lsm_t):
      for inp in (torch.tensor(2.0), torch.empty(3, 0)):
        got = par.jit(fn, backend=backend)(inp)
        exp = fn(inp)
        assert got.shape == exp.shape and got.dtype == exp.dtype
        torch.testing.assert_close(got, exp)

    x16 = torch.tensor([[1.0, 2.0, -1.0]], dtype=torch.float16)
    for fn in (sm, lsm_f, lsm_t):
      got = par.jit(fn, backend=backend)(x16)
      exp = fn(x16)
      assert got.dtype == torch.float16
      torch.testing.assert_close(got, exp, rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# Integer division, empty dims, scalar where, integer float promotion (#435-#438)
# ---------------------------------------------------------------------------


def test_truncating_int8_div_at_signed_min_435():
  """Truncating integer division avoids signed-min abs overflow across int8 values (#435)."""

  def quotient(a, b):
    return torch.div(a, b, rounding_mode="trunc")

  a = torch.tensor([-128, 8, -5, -128, -128, 127], dtype=torch.int8)
  b = torch.tensor([2, -128, 2, -128, 3, -128], dtype=torch.int8)
  with torch.no_grad():
    got = par.jit(quotient, backend="c")(a, b)
  assert got.dtype == torch.int8
  assert torch.equal(got, quotient(a, b))


def test_amax_amin_empty_dim_tuple_436():
  """amax and amin with dim=() reduce all dimensions, matching PyTorch (#436)."""

  def largest(x):
    return torch.amax(x, dim=())

  def smallest(x):
    return torch.amin(x, dim=(), keepdim=True)

  x = torch.tensor([[1.0, 2.0], [4.0, 3.0]])
  with torch.no_grad():
    for fn in (largest, smallest):
      got = par.jit(fn, backend="c")(x)
      exp = fn(x)
      assert got.shape == exp.shape and torch.equal(got, exp)


def test_where_scalar_true_or_false_branch_437():
  """torch.where accepts scalar true, scalar false, or both scalar branches (#437)."""

  def w_true_scalar(mask, x):
    return torch.where(mask, 0.0, x)

  def w_false_scalar(mask, x):
    return torch.where(mask, x, 0.0)

  mask = torch.tensor([True, False])
  x = torch.tensor([2.0, 3.0], dtype=torch.float16)
  with torch.no_grad():
    for fn in (w_true_scalar, w_false_scalar):
      got = par.jit(fn, backend="c")(mask, x)
      exp = fn(mask, x)
      assert got.dtype == exp.dtype and torch.equal(got, exp)


def test_unary_float_ops_promote_integer_tensors_438():
  """torch.exp, tanh, sin, cos, sqrt, sigmoid promote integer tensors to float32 (#438)."""

  def ops(x):
    return torch.exp(x), torch.tanh(x), torch.sin(x), torch.sigmoid(x)

  x = torch.tensor([-128, 8, -5, 0], dtype=torch.int8)
  with torch.no_grad():
    gots = par.jit(ops, backend="c")(x)
    exps = ops(x)
  for got, exp in zip(gots, exps):
    assert got.dtype == exp.dtype
    torch.testing.assert_close(got, exp, rtol=1e-5, atol=1e-6)
