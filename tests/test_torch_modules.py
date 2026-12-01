import pytest

import parakeet as par

torch = pytest.importorskip("torch")


def test_native_module_gradients_and_parameter_replacement():
  class Block(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.linear = torch.nn.Linear(4, 4)
      self.chain = torch.nn.Sequential(torch.nn.Tanh(), torch.nn.Linear(4, 2))
      self.register_buffer("offset", torch.tensor(0.25))

    def forward(self, x):
      return self.chain(self.linear(x) + self.offset)

  model = Block()
  ref = torch.randn(3, 4, requires_grad=True)
  actual = ref.detach().clone().requires_grad_()
  compiled = par.jit(model)
  for step in range(2):
    a, b = model(ref), compiled(actual)
    torch.testing.assert_close(a, b)
    leaves = tuple(model.parameters())
    for x, y in zip(torch.autograd.grad(a.sum(), (ref, *leaves)), torch.autograd.grad(b.sum(), (actual, *leaves))):
      torch.testing.assert_close(x, y)
    if step == 0:
      model.linear.weight = torch.nn.Parameter(model.linear.weight.detach() + 0.5)


def test_module_list_tied_gradient_and_hooks():
  class Tied(torch.nn.Module):
    def __init__(self):
      super().__init__()
      layer = torch.nn.Linear(4, 4, bias=False)
      self.layers = torch.nn.ModuleList([layer, layer])

    def forward(self, x):
      for layer in self.layers:
        x = layer(x)
      return x

  mod = Tied()
  x = torch.randn((5, 4))
  compiled = par.jit(mod)
  forward, reference = compiled(x), mod(x)
  torch.testing.assert_close(
    torch.autograd.grad(forward.sum(), mod.layers[0].weight)[0],
    torch.autograd.grad(reference.sum(), mod.layers[0].weight)[0],
  )
  mod.layers[0].register_forward_hook(lambda m, a, result: result + 1)
  with pytest.raises(par.UnsupportedError, match="hooks"):
    compiled(x)


def test_module_as_parameter_tree():
  model = torch.nn.Linear(3, 2)

  @par.jit
  def projection(m, x):
    return m(x)

  with torch.no_grad():
    x = torch.randn(4, 3)
    torch.testing.assert_close(projection(model, x), model(x))


@pytest.mark.parametrize("sdpa", [True, False])
def test_native_nanogpt_forward_and_backward(sdpa):
  from benchmarks.nanogpt_bench import GPTConfig, init_gpt, torch_model

  cfg = GPTConfig("tiny", 2, 4, 8, 2, 1, 9)
  model = torch_model(cfg, init_gpt(cfg), torch.device("cpu"), use_sdpa=sdpa)
  inputs = (
    torch.arange(8).reshape(2, 4),
    torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]),
    torch.ones(4, 4, dtype=torch.bool).tril(),
  )
  expect, result = model(*inputs), par.jit(model)(*inputs)
  torch.testing.assert_close(result, expect)
  for grad, ref in zip(
    torch.autograd.grad(result, tuple(model.parameters())),
    torch.autograd.grad(expect, tuple(model.parameters())),
    strict=True,
  ):
    torch.testing.assert_close(grad, ref, rtol=5e-5, atol=3e-6)


def test_vjp_of_lazy_outputs_including_zero_dimensional_loss():
  import numpy as np

  def pair(x):
    return np.asarray(np.mean(x)), np.asarray(np.sum(x * x))

  x = np.array([1.0, -2.0, 4.0])
  _, backward = par.vjp(pair, x)
  (grad,) = backward((np.asarray(2.0), np.asarray(3.0)))
  np.testing.assert_allclose(grad, 2 / len(x) + 6 * x)


@pytest.mark.parametrize("targets", [[-100, 2, 1, -100], [-100] * 4, []])
def test_cross_entropy_keeps_ignored_classes_out_of_the_gradient(targets):
  class Loss(torch.nn.Module):
    def forward(self, scores, classes):
      return torch.nn.functional.cross_entropy(scores, classes)

  x = torch.linspace(-1, 1, len(targets) * 3).reshape(len(targets), 3).requires_grad_()
  y = torch.tensor(targets, dtype=torch.int64)
  mod = Loss()
  actual, expected = par.jit(mod)(x, y), mod(x, y)
  torch.testing.assert_close(actual, expected, equal_nan=True)
  torch.testing.assert_close(torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0])


def test_cross_entropy_rejects_nonignored_out_of_bounds_labels():
  @par.jit
  def loss(x, y):
    return torch.nn.functional.cross_entropy(x, y)

  with torch.no_grad():
    for bad in (-1, 4):
      with pytest.raises(ValueError, match="target out of range"):
        loss(torch.ones(2, 4), torch.tensor([bad, -100]))
