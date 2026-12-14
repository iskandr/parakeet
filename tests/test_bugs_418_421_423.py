"""Regression tests for PyTorch (#418), einops (#421, #422), and opt_einsum (#423)."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet import torch as ptorch
from parakeet.lib import einops_lib


def test_parakeet_torch_squeeze_view_flatten_contracts_418():
  # Non-singleton squeeze(0) is a no-op (does not raise ValueError).
  @par.jit(backend="c")
  def t_squeeze(x):
    return x.squeeze(0).values

  @par.jit(backend="c")
  def t_squeeze_singleton(x):
    return x.squeeze(1).values

  x = ptorch.Tensor(np.arange(6.0, dtype=np.float32).reshape(2, 3))
  out = t_squeeze(x)
  assert out.shape == (2, 3)
  np.testing.assert_allclose(out, x.values)

  x_unit = ptorch.Tensor(np.arange(6.0, dtype=np.float32).reshape(2, 1, 3))
  out_u = t_squeeze_singleton(x_unit)
  assert out_u.shape == (2, 3)
  np.testing.assert_allclose(out_u, x_unit.values.reshape(2, 3))

  # Transpose followed by view(-1) must reject non-viewable strides with RuntimeError.
  @par.jit(backend="c")
  def t_bad_view(a):
    return a.transpose(0, 1).view(-1).values

  with pytest.raises(RuntimeError):
    t_bad_view(x)

  # Same-shape view and contiguous view still succeed.
  @par.jit(backend="c")
  def t_good_view(a):
    return a.view(-1).values

  np.testing.assert_allclose(t_good_view(x), np.arange(6.0, dtype=np.float32))

  @par.jit(backend="c")
  def t_same_shape_view(a):
    return a.transpose(0, 1).view(3, 2).values

  np.testing.assert_allclose(t_same_shape_view(x), x.values.T)

  # Delayed transpose followed by view(-1) also rejects non-viewable strides.
  @par.jit(backend="c")
  def t_delayed_bad_view(a):
    return (a + 1.0).transpose(0, 1).view(-1).values

  with pytest.raises(RuntimeError):
    t_delayed_bad_view(x)

  # Scalar flatten() returns a 1-element 1-D tensor.
  @par.jit(backend="c")
  def t_flatten_scalar(s):
    return s.flatten().values

  s = ptorch.Tensor(np.array(2.0, dtype=np.float32))
  flat_s = t_flatten_scalar(s)
  assert flat_s.shape == (1,)
  np.testing.assert_allclose(flat_s, np.array([2.0], dtype=np.float32))


def test_torch_squeeze_view_flatten_interop_418():
  torch = pytest.importorskip("torch")

  @par.jit(backend="c")
  def t_squeeze(x):
    return x.squeeze(0)

  @par.jit(backend="c")
  def t_view(x):
    return x.transpose(0, 1).view(-1)

  @par.jit(backend="c")
  def t_flatten(x):
    return x.flatten()

  x = torch.arange(6.0).reshape(2, 3)
  assert tuple(t_squeeze(x).shape) == tuple(x.squeeze(0).shape) == (2, 3)
  with pytest.raises(RuntimeError):
    t_view(x)
  s = torch.tensor(2.0)
  out_s = t_flatten(s)
  assert tuple(out_s.shape) == (1,)
  assert float(out_s[0]) == 2.0


def test_einops_grouped_ellipsis_421():
  x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)

  # Eager
  np.testing.assert_allclose(einops_lib.rearrange(x, "b ... -> b (...)"), x.reshape(2, 12))
  np.testing.assert_allclose(einops_lib.rearrange(x, "b ... -> (... b)"), np.transpose(x, (1, 2, 0)).reshape(24))
  np.testing.assert_allclose(
    einops_lib.rearrange(np.arange(3, dtype=np.float32), "b ... -> b (...)"), np.arange(3).reshape(3, 1)
  )

  # Compiled
  @par.jit(backend="c")
  def flat_trail(a):
    return einops_lib.rearrange(a, "b ... -> b (...)")

  @par.jit(backend="c")
  def flat_repeat(a):
    return einops_lib.repeat(a, "b ... -> b (... k)", k=2)

  @par.jit(backend="c")
  def flat_reduce(a):
    return einops_lib.reduce(a, "b ... c -> b (...)", "sum")

  np.testing.assert_allclose(flat_trail(x), x.reshape(2, 12))
  np.testing.assert_allclose(flat_repeat(x), np.repeat(x.reshape(2, 12, 1), 2, axis=2).reshape(2, 24))
  np.testing.assert_allclose(flat_reduce(x), x.sum(axis=-1))


def test_einops_parse_shape_pack_unpack_422():
  # Eager
  x = np.arange(6, dtype=np.float32).reshape(2, 3)
  assert einops_lib.parse_shape(x, "b t") == {"b": 2, "t": 3}
  assert einops_lib.parse_shape(np.ones((2, 3, 4, 5)), "_ ... c") == {"c": 5}
  packed, ps = einops_lib.pack([x, x], "b *")
  assert packed.shape == (2, 6)
  assert ps == [(3,), (3,)]
  u0, u1 = einops_lib.unpack(packed, ps, "b *")
  np.testing.assert_allclose(u0, x)
  np.testing.assert_allclose(u1, x)

  # Compiled via parakeet.lib.einops_lib
  @par.jit(backend="c")
  def f_parse(a):
    return einops_lib.parse_shape(a, "b t")["b"]

  @par.jit(backend="c")
  def f_pack(a):
    return einops_lib.pack([a, a], "b *")[0]

  @par.jit(backend="c")
  def f_unpack(a):
    return einops_lib.unpack(a, [(2,), (1,)], "b *")[0]

  @par.jit(backend="c")
  def f_roundtrip(a, b):
    p, shapes = einops_lib.pack([a, b], "b *")
    ra, rb = einops_lib.unpack(p, shapes, "b *")
    return ra + rb.reshape(a.shape)

  assert int(f_parse(x)) == 2
  np.testing.assert_allclose(f_pack(x), np.concatenate([x, x], axis=1))
  np.testing.assert_allclose(f_unpack(np.ones((2, 3), dtype=np.float32)), np.ones((2, 2), dtype=np.float32))
  np.testing.assert_allclose(f_roundtrip(x, x.reshape(2, 1, 3)), 2.0 * x)


def test_einops_third_party_interop_421_422():
  einops = pytest.importorskip("einops")

  @par.jit(backend="c")
  def einops_flat(x):
    return einops.rearrange(x, "b ... -> b (...)")

  @par.jit(backend="c")
  def einops_parse(x):
    return einops.parse_shape(x, "b t")["b"]

  @par.jit(backend="c")
  def einops_pack(x):
    return einops.pack([x, x], "b *")[0]

  @par.jit(backend="c")
  def einops_unpack(x):
    return einops.unpack(x, [(2,), (1,)], "b *")[0]

  x24 = np.arange(24).reshape(2, 3, 4)
  np.testing.assert_allclose(einops_flat(x24), einops.rearrange(x24, "b ... -> b (...)"))

  x23 = np.arange(6).reshape(2, 3)
  assert int(einops_parse(x23)) == einops.parse_shape(x23, "b t")["b"]
  np.testing.assert_allclose(einops_pack(x23), einops.pack([x23, x23], "b *")[0])
  np.testing.assert_allclose(einops_unpack(np.ones((2, 3))), einops.unpack(np.ones((2, 3)), [(2,), (1,)], "b *")[0])


def test_opt_einsum_contract_path_and_expression_staged_423():
  # Test staged handlers directly even when optional opt_einsum package is absent.
  import types

  fake_oe = types.ModuleType("opt_einsum")
  fake_oe.contract = lambda *a, **kw: None
  fake_oe.contract_path = lambda *a, **kw: None
  fake_oe.contract_expression = lambda *a, **kw: None

  from parakeet.lib.core import register

  register(fake_oe.contract_path, name="opt_einsum.contract_path")(einops_lib._opt_einsum_contract_path_staged)
  register(fake_oe.contract_expression, name="opt_einsum.contract_expression")(
    einops_lib._opt_einsum_contract_expression_staged
  )

  @par.jit(backend="c")
  def f_path(x):
    return fake_oe.contract_path("ij,jk->ik", x, x)[0][0][0]

  @par.jit(backend="c")
  def f_expr(x):
    return fake_oe.contract_expression("ij,jk->ik", (2, 2), (2, 2))(x, x)

  a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
  assert int(f_path(a)) == 0
  np.testing.assert_allclose(f_expr(a), a @ a)


def test_opt_einsum_third_party_interop_423():
  oe = pytest.importorskip("opt_einsum")

  @par.jit(backend="c")
  def oe_path(x):
    return oe.contract_path("ij,jk->ik", x, x)[0][0][0]

  @par.jit(backend="c")
  def oe_expr(x):
    return oe.contract_expression("ij,jk->ik", (2, 2), (2, 2))(x, x)

  ext_expr = oe.contract_expression("ij,jk->ik", (2, 2), (2, 2))

  @par.jit(backend="c")
  def oe_ext_expr(x):
    return ext_expr(x, x)

  x = np.eye(2)
  assert int(oe_path(x)) == oe.contract_path("ij,jk->ik", x, x)[0][0][0]
  np.testing.assert_allclose(oe_expr(x), oe.contract_expression("ij,jk->ik", (2, 2), (2, 2))(x, x))
  np.testing.assert_allclose(oe_ext_expr(x), ext_expr(x, x))
