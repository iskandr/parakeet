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
