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


def test_module_static_kwargs_moduledict_and_modern_ops():
  class ModernBlock(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.projs = torch.nn.ModuleDict({"q": torch.nn.Linear(8, 8, bias=False), "k": torch.nn.Linear(8, 8, bias=False)})
      self.norm = torch.nn.RMSNorm(8) if hasattr(torch.nn, "RMSNorm") else torch.nn.LayerNorm(8)
      self.conv1 = torch.nn.Conv1d(4, 6, kernel_size=3, padding=1)
      self.conv2 = torch.nn.Conv2d(2, 3, kernel_size=3, padding=1)
      self.gn = torch.nn.GroupNorm(2, 4)

    def forward(self, x, mask=None, scale=1.0, apply_gate=True):
      h = self.norm(x)
      q = self.projs["q"](h)
      k = self.projs["k"](h)
      scores = torch.einsum("btd,bsd->bts", q, k) * scale
      if mask is not None:
        scores = scores.masked_fill(mask, -1e9)
      if apply_gate:
        out = torch.sigmoid(scores.clamp(-5.0, 5.0))
      else:
        out = scores
      return out.sum(dim=-1)

  mod = ModernBlock()
  compiled = par.jit(mod)
  x = torch.randn(2, 5, 8, requires_grad=True)
  x_ref = x.detach().clone().requires_grad_()
  mask = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)

  # Static kwargs with mask=None and with tensor mask
  for kw in (dict(mask=None, scale=0.5, apply_gate=True), dict(mask=mask, scale=0.25, apply_gate=False)):
    got = compiled(x, **kw)
    ref = mod(x_ref, **kw)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)
    g_got = torch.autograd.grad(got.sum(), x, retain_graph=True)[0]
    g_ref = torch.autograd.grad(ref.sum(), x_ref, retain_graph=True)[0]
    torch.testing.assert_close(g_got, g_ref, rtol=1e-4, atol=1e-5)

  # Conv1d, Conv2d, GroupNorm, chunk/split/rsqrt
  c1_mod = par.jit(mod.conv1)
  x1 = torch.randn(2, 4, 10, requires_grad=True)
  x1_ref = x1.detach().clone().requires_grad_()
  y1, y1_ref = c1_mod(x1), mod.conv1(x1_ref)
  torch.testing.assert_close(y1, y1_ref, rtol=1e-4, atol=1e-5)
  torch.testing.assert_close(
    torch.autograd.grad(y1.sum(), x1)[0], torch.autograd.grad(y1_ref.sum(), x1_ref)[0], rtol=1e-4, atol=1e-5
  )

  c2_mod = par.jit(mod.conv2)
  x2 = torch.randn(2, 2, 6, 6, requires_grad=True)
  x2_ref = x2.detach().clone().requires_grad_()
  y2, y2_ref = c2_mod(x2), mod.conv2(x2_ref)
  torch.testing.assert_close(y2, y2_ref, rtol=1e-4, atol=1e-5)
  torch.testing.assert_close(
    torch.autograd.grad(y2.sum(), x2)[0], torch.autograd.grad(y2_ref.sum(), x2_ref)[0], rtol=1e-4, atol=1e-5
  )

  gn_mod = par.jit(mod.gn)
  xg = torch.randn(2, 4, 5, 5)
  torch.testing.assert_close(gn_mod(xg), mod.gn(xg), rtol=1e-4, atol=1e-5)


def test_cuda_dlpack_buffer_view_uses_signed_int64_host_address():
  import numpy as np
  from parakeet.dlpack import CudaDLPackBuffer

  buf = CudaDLPackBuffer._make_view((64, 32), (128, 4), np.dtype(np.float32), 64 * 32 * 4, device=None, bytes_=None)
  assert 0 < buf._addr < (1 << 63)
  assert buf._host.shape == (64, 32)
  assert buf._host.strides == (128, 4)
  assert buf._host.ctypes.data == buf._addr
  assert buf._nbytes == 64 * 32 * 4

  # Verify shadow pooling reuses virtual address after release and never collides across live buffers.
  buf2 = CudaDLPackBuffer._make_view((64, 32), (128, 4), np.dtype(np.float32), 64 * 32 * 4, device=None, bytes_=None)
  assert buf2._addr != buf._addr
  addr1 = buf._addr
  del buf
  buf3 = CudaDLPackBuffer._make_view((64, 32), (128, 4), np.dtype(np.float32), 64 * 32 * 4, device=None, bytes_=None)
  assert buf3._addr == addr1
  del buf2, buf3


def test_tensor_expand_right_alignment():
  import numpy as np
  import parakeet.torch as ptorch

  class ExpandMod(torch.nn.Module):
    def forward(self, x):
      return x.expand(3, 4, -1), x.expand(3, -1, 8), x.expand((3, 4, -1))

  x = torch.arange(32, dtype=torch.float32).reshape(4, 8).requires_grad_()
  x_ref = x.detach().clone().requires_grad_()
  mod = ExpandMod()
  compiled = par.jit(mod)

  got = compiled(x)
  ref = mod(x_ref)
  for a, b in zip(got, ref, strict=True):
    torch.testing.assert_close(a, b)

  g_got = torch.autograd.grad(sum(t.sum() for t in got), x)[0]
  g_ref = torch.autograd.grad(sum(t.sum() for t in ref), x_ref)[0]
  torch.testing.assert_close(g_got, g_ref)

  # Eager parakeet.torch.Tensor and invalid expand error cases
  pt_eager = ptorch.Tensor(np.arange(32, dtype=np.float32).reshape(4, 8))
  np.testing.assert_array_equal(pt_eager.expand(3, 4, -1).values, x_ref.detach().expand(3, 4, -1).numpy())
  np.testing.assert_array_equal(pt_eager.expand(3, -1, 8).values, x_ref.detach().expand(3, -1, 8).numpy())

  with pytest.raises(ValueError, match="prepended"):
    pt_eager.expand(-1, 4, 8)
  with pytest.raises(ValueError, match="ndim"):
    pt_eager.expand(8)
  with pytest.raises(ValueError, match="target size"):
    pt_eager.expand(3, 5, 8)


def test_native_nanogpt_flash_attention_monoid_tile_and_nograd_bypass():
  from benchmarks.nanogpt_bench import DEFAULT_CONFIGS, init_gpt, torch_model
  from parakeet.syntax import ir

  cfg = DEFAULT_CONFIGS["small"]
  model = torch_model(cfg, init_gpt(cfg), torch.device("cpu"), use_sdpa=True)
  tok = torch.randint(cfg.vocab, (cfg.batch, cfg.context))
  tgt = torch.randint(cfg.vocab, (cfg.batch, cfg.context))
  mask = torch.ones(cfg.context, cfg.context, dtype=torch.bool).tril()
  compiled = par.jit(model)

  def _monoidal_kinds(fn):
    kinds = [
      st.monoidal_tile.kind
      for st in ir.walk_stmts(fn.body)
      if isinstance(st, ir.ParLoop) and st.monoidal_tile is not None
    ]
    for sf in fn.subfunctions:
      kinds.extend(
        st.monoidal_tile.kind
        for st in ir.walk_stmts(sf.body)
        if isinstance(st, ir.ParLoop) and st.monoidal_tile is not None
      )
    return kinds

  with torch.no_grad():
    inf_out = compiled(tok, tgt, mask)
    assert not inf_out.requires_grad
    torch.testing.assert_close(inf_out, model(tok, tgt, mask), rtol=1e-4, atol=3e-6)

  out = compiled(tok, tgt, mask)
  assert out.requires_grad
  ref = model(tok, tgt, mask)
  torch.testing.assert_close(out, ref, rtol=1e-4, atol=3e-6)
  for g, rg in zip(
    torch.autograd.grad(out, tuple(model.parameters())),
    torch.autograd.grad(ref, tuple(model.parameters())),
    strict=True,
  ):
    torch.testing.assert_close(g, rg, rtol=1e-4, atol=3e-6)

  # Confirm SplitVJP compiled both forward FlashAttention and backward FlashAttention + CCE.
  op_cache = next(c.cell_contents for c in compiled.__closure__ if isinstance(c.cell_contents, dict))
  op = next(iter(op_cache.values()))
  split = None
  for cell in op.__closure__:
    val = cell.cell_contents
    if isinstance(val, type) and issubclass(val, torch.autograd.Function):
      for fc in val.forward.__closure__:
        if callable(fc.cell_contents) and fc.cell_contents.__name__ == "_lookup_split":
          for sc in fc.cell_contents.__closure__:
            if isinstance(sc.cell_contents, dict) and sc.cell_contents:
              split = next(iter(sc.cell_contents.values()))[0]
  assert split is not None
  fwd_kinds = _monoidal_kinds(split.fwd_spec.function)
  bwd_kinds = _monoidal_kinds(split.bwd_spec.function)
  assert "flash_monoid" in fwd_kinds, fwd_kinds
  assert "flash_monoid_bwd" in bwd_kinds, bwd_kinds
  assert "cce_bwd" in bwd_kinds, bwd_kinds


def test_compile_module_layout_cache_invalidation_on_attr_change():
  class Toggle(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.w = torch.nn.Parameter(torch.ones(3, 3))
      self.scale = 1.0

    def forward(self, x):
      return (x @ self.w) * self.scale

  mod = Toggle()
  compiled = par.jit(mod)
  x = torch.randn(2, 3)
  with torch.no_grad():
    torch.testing.assert_close(compiled(x), mod(x))
    mod.scale = 3.0
    torch.testing.assert_close(compiled(x), mod(x))
