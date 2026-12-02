import numpy as np
import pytest

import parakeet as par

torch = pytest.importorskip("torch")
from parakeet import torch as bridge


@par.jit
def forward(x, w, b):
  return torch.tanh(torch.nn.functional.linear(x, w, b)).sum(dim=-1), x.transpose(0, 1)


def test_shared_storage_forward_views_and_inference():
  x = torch.arange(48, dtype=torch.float32).reshape(6, 8)[::2, ::2]
  w = torch.ones((3, 4))
  bias = torch.ones(3)
  wrapped = bridge.from_torch(x)
  assert wrapped.values.ctypes.data == x.data_ptr()
  actual, view = forward(x, w, bias)
  expected, orig = forward.fn(x, w, bias)
  torch.testing.assert_close(actual, expected)
  torch.testing.assert_close(view, orig)
  assert view.data_ptr() == orig.data_ptr() and view.stride() == orig.stride()
  assert np.shares_memory(bridge.to_torch(wrapped).numpy(), x.numpy())


def test_reductions_and_composed_functionals():
  @par.jit
  def layer(x, w, b, ids):
    data = torch.nn.functional.embedding(ids, x)
    norm = torch.nn.functional.layer_norm(data, (4,), w, b)
    return torch.sin(norm) + torch.cos(norm), torch.softmax(data, dim=-1), ids.sum()

  inputs = (
    torch.arange(24, dtype=torch.float32).reshape(6, 4) * 0.12,
    torch.full((4,), 0.8),
    torch.ones(4),
    torch.tensor([1, 4], dtype=torch.int32),
  )
  for a, b in zip(layer(*inputs), layer.fn(*inputs)):
    torch.testing.assert_close(a, b)


def test_refuse_live_eager_tape_and_unsupported_dtypes():
  from parakeet.errors import UnsupportedError

  with pytest.raises(UnsupportedError, match="grad"):
    bridge.from_torch(torch.ones(3, requires_grad=True))
  with pytest.raises(UnsupportedError, match="dtype"):
    bridge.from_torch(torch.ones(3, dtype=torch.complex64))


def test_public_keyword_names_and_rank_three_transpose():
  @par.jit
  def dims(x):
    y = torch.transpose(input=x, dim0=0, dim1=2)
    return torch.sum(input=y, dim=(0, 2), keepdim=True)

  x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
  torch.testing.assert_close(dims(x), dims.fn(x))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_storage_and_accumulation(dtype):
  @par.jit
  def product(x, w):
    return x @ w, x.transpose(0, 1)

  x = torch.arange(96, dtype=torch.float32).reshape(12, 8).mul(0.03).to(dtype)[::2, ::2]
  w = torch.linspace(-1.23, 0.65, 20).reshape(4, 5).to(dtype)
  alias = bridge.to_torch(bridge.from_torch(x))
  assert alias.data_ptr() == x.data_ptr() and alias.stride() == x.stride()
  result, view = product(x, w)
  assert view.data_ptr() == x.data_ptr() and view.stride() == x.T.stride()
  torch.testing.assert_close(result, (x.float() @ w.float()).to(dtype), atol=0, rtol=0)


def test_core_creation_and_cast_ops():
  @par.jit
  def create_and_cast(x):
    z1 = torch.zeros(2, 3)
    z2 = torch.zeros((2, 3), dtype=torch.float64)
    o1 = torch.ones(2, 3, dtype=torch.int32)
    e1 = torch.empty(2, 3)
    f1 = torch.full((2, 3), 2.5)
    f2 = torch.full((2, 3), 7)
    a1 = torch.arange(5)
    a2 = torch.arange(1, 6, 2)
    a3 = torch.arange(0.0, 1.0, 0.25)
    ls = torch.linspace(0.0, 2.0, 5)
    zl = torch.zeros_like(x)
    ol = torch.ones_like(x, dtype=torch.float64)
    el = torch.empty_like(x)
    casts = (
      x.to(torch.float64),
      x.to(dtype=torch.float16),
      x.bfloat16(),
      x.int(),
      x.long(),
      (x > 0).bool(),
    )
    return z1, z2, o1, e1.shape == (2, 3), f1, f2, a1, a2, a3, ls, zl, ol, el.shape == x.shape, casts

  x = torch.tensor([[-1.5, 0.0, 2.25], [3.5, -0.5, 4.0]], dtype=torch.float32)
  got = create_and_cast(x)
  ref = create_and_cast.fn(x)
  for a, b in zip(got[:-1], ref[:-1], strict=True):
    if isinstance(a, torch.Tensor):
      assert a.dtype == b.dtype and a.shape == b.shape
      torch.testing.assert_close(a, b)
    else:
      assert a == b
  for a, b in zip(got[-1], ref[-1], strict=True):
    assert a.dtype == b.dtype and a.shape == b.shape
    torch.testing.assert_close(a, b)


def test_core_elementwise_linalg_nn_and_indexing_ops():
  import torch.nn.functional as F

  @par.jit
  def elementwise_and_linalg(a, b, m1, m2, b1, b2, v1, v2, ints):
    d_true = torch.div(a, b)
    d_floor = torch.div(a, b, rounding_mode="floor")
    d_trunc = torch.div(a, b, rounding_mode="trunc")
    d_int = torch.div(ints, 2)
    d_int_trunc = torch.div(ints, 2, rounding_mode="trunc")
    p1 = torch.pow(a.abs() + 0.5, 2.0)
    p2 = torch.pow(2.0, a)
    mx = torch.maximum(a, b)
    mn = torch.minimum(a, b)
    cs = torch.cumsum(a, dim=1)
    cs_i = torch.cumsum(ints, dim=0)
    cs_d = torch.cumsum(a, dim=1, dtype=torch.float64)
    r_mm = torch.mm(m1, m2)
    r_bmm = torch.bmm(b1, b2)
    r_mv = torch.mv(m1, v1)
    r_dot = torch.dot(v1, v2)
    mse_m = F.mse_loss(a, b)
    mse_s = F.mse_loss(a, b, reduction="sum")
    mse_n = F.mse_loss(a, b, reduction="none")
    p_pos = F.pad(a, (1, 2, 1, 0), mode="constant", value=3.0)
    p_neg = F.pad(a, (-1, 1), mode="constant", value=0.0)
    return (
      d_true,
      d_floor,
      d_trunc,
      d_int,
      d_int_trunc,
      p1,
      p2,
      mx,
      mn,
      cs,
      cs_i,
      cs_d,
      r_mm,
      r_bmm,
      r_mv,
      r_dot,
      mse_m,
      mse_s,
      mse_n,
      p_pos,
      p_neg,
    )

  a = torch.tensor([[-3.5, 2.0, 5.25], [1.5, -4.0, 0.5]], dtype=torch.float32)
  b = torch.tensor([[2.0, -1.5, 2.5], [-0.5, 3.0, 2.0]], dtype=torch.float32)
  m1 = torch.randn(3, 4)
  m2 = torch.randn(4, 5)
  b1 = torch.randn(2, 3, 4)
  b2 = torch.randn(2, 4, 5)
  v1 = torch.randn(4)
  v2 = torch.randn(4)
  ints = torch.tensor([-5, -3, 2, 7], dtype=torch.int32)
  for got, ref in zip(
    elementwise_and_linalg(a, b, m1, m2, b1, b2, v1, v2, ints),
    elementwise_and_linalg.fn(a, b, m1, m2, b1, b2, v1, v2, ints),
    strict=True,
  ):
    assert got.dtype == ref.dtype and got.shape == ref.shape
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def test_indexing_ops_forward_and_autograd():
  import torch.nn.functional as F

  class IndexingNet(torch.nn.Module):
    def forward(self, x, src, ia_src, g_idx, sel_idx, s_idx, ia_idx):
      g = torch.gather(x, 1, g_idx)
      sel = torch.index_select(x, 0, sel_idx)
      sa = torch.scatter_add(x, 1, s_idx, src)
      ia = torch.index_add(x, 0, ia_idx, ia_src, alpha=0.5)
      pd = F.pad(g, (1, 1), value=1.0)
      return F.mse_loss(sa, ia) + sel.sum() + pd.sum()

  mod = IndexingNet()
  compiled = par.jit(mod)
  x = torch.randn(4, 5, requires_grad=True)
  src = torch.randn(4, 3, requires_grad=True)
  ia_src = torch.randn(2, 5, requires_grad=True)
  x_ref = x.detach().clone().requires_grad_()
  src_ref = src.detach().clone().requires_grad_()
  ia_src_ref = ia_src.detach().clone().requires_grad_()
  g_idx = torch.tensor([[0, 2, 1], [4, 1, 3], [2, 2, 0], [1, 0, 4]], dtype=torch.int64)
  sel_idx = torch.tensor([2, 0, 2], dtype=torch.int64)
  s_idx = torch.tensor([[0, 0, 2], [1, 3, 1], [4, 2, 4], [0, 1, 2]], dtype=torch.int64)
  ia_idx = torch.tensor([1, 1], dtype=torch.int64)

  out = compiled(x, src, ia_src, g_idx, sel_idx, s_idx, ia_idx)
  ref = mod(x_ref, src_ref, ia_src_ref, g_idx, sel_idx, s_idx, ia_idx)
  torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
  g_got = torch.autograd.grad(out, (x, src, ia_src))
  g_ref = torch.autograd.grad(ref, (x_ref, src_ref, ia_src_ref))
  for a, b in zip(g_got, g_ref, strict=True):
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
