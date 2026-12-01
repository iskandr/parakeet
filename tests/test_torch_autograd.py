import numpy as np
import pytest

import parakeet as par

torch = pytest.importorskip("torch")


@par.torch_op
def gated(x, offsets, w):
  selected = x[offsets]
  return np.tanh(selected * w), selected + w


def test_torch_vjp():
  x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
  w = torch.tensor([0.4, 0.8], dtype=torch.float64, requires_grad=True)
  ids = torch.tensor([2, 2])
  assert torch.autograd.gradcheck(lambda a, b: gated(a, ids, b), (x, w))
  a, _ = gated(x, ids, w)
  a.sum().backward()
  expected = (1 - torch.tanh(x[ids] * w) ** 2) * w
  torch.testing.assert_close(x.grad, torch.zeros_like(x).index_add(0, ids, expected))


def test_autocast_and_optimizer():
  @par.torch_op
  def squared(x):
    return x * x

  x = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.bfloat16))
  opt = torch.optim.AdamW([x], lr=0.1)
  with torch.autocast("cpu"):
    y = squared(x)
  assert y.dtype == torch.float32
  y.sum().backward()
  torch.testing.assert_close(x.grad, 2 * x)
  opt.step()
  assert torch.all(x < torch.tensor([1.0, 2.0]))


def test_dlpack_cpu_and_mutation():
  x = torch.arange(6.0).reshape(2, 3).T
  shared = par.from_dlpack(x)
  assert shared.ctypes.data == x.data_ptr()
  np.testing.assert_array_equal(shared, x.numpy())

  @par.torch_op
  def mutated(a):
    a[0] = 1
    return a

  with pytest.raises(par.UnsupportedError, match="read-only"):
    mutated(x)
  assert x[0, 0] == 0
