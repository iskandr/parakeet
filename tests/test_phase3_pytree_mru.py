"""Unit tests for Phase 3 compiled PyTree MRU, fast argument marshaling, and fast decoding."""

from __future__ import annotations

import gc
import types as pytypes
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pytest

import parakeet as par
from parakeet.ndtypes import StaticInt


@dataclass
class _Layer:
  w: np.ndarray
  b: np.ndarray


@dataclass
class _Model:
  layers: tuple[_Layer, ...]
  scale: np.ndarray


class _PairNT(NamedTuple):
  x: np.ndarray
  y: np.ndarray


class _PlainRec:
  def __init__(self, a, b):
    self.a = a
    self.b = b


def test_pytree_mru_hits_nested_containers_and_defaults():
  @par.jit
  def fn(model: _Model, extra: dict, nt: _PairNT, step: int, lr: float = 0.1, tag: str = "ok", opt=None):
    out = model.layers[0].w + model.layers[0].b + model.layers[1].w + model.scale
    out = out + extra["k1"] * np.float32(lr) + nt.x - nt.y
    if tag == "ok" and opt is None:
      return _Model(
        layers=(_Layer(out, model.layers[0].b), _Layer(model.layers[1].w, model.layers[1].b)),
        scale=model.scale + np.float32(step),
      )
    return model

  a = np.arange(8, dtype=np.float32)
  m = _Model(layers=(_Layer(a, a + 1), _Layer(a + 2, a + 3)), scale=np.ones(8, dtype=np.float32))
  ex = {"k1": np.full(8, 2.0, dtype=np.float32)}
  nt = _PairNT(a * 0.5, a * 0.25)

  res1 = fn(m, ex, nt, 1)
  assert fn._mru is not None

  # Steady-state step with changed step counter must hit MRU with same_shapes=True
  args2 = (res1, ex, nt, 2)
  hit = fn._check_mru(fn._mru, args2, None)
  assert hit is not None
  spec, passed, same_shapes = hit
  assert same_shapes is True
  assert spec._fast_args_fn is not None
  assert spec._fast_decode_fn is not None

  res2 = fn(*args2)
  expected_w0 = (
    res1.layers[0].w + res1.layers[0].b + res1.layers[1].w + res1.scale + ex["k1"] * np.float32(0.1) + nt.x - nt.y
  )
  np.testing.assert_allclose(res2.layers[0].w, expected_w0, atol=1e-5)
  np.testing.assert_allclose(res2.scale, res1.scale + np.float32(2.0), atol=1e-5)


def test_pytree_mru_invalidations():
  @par.jit
  def fn(d: dict, rec, s: str, flag, k):
    val = d["a"] + d["b"] + rec.x + rec.y
    if s == "inc":
      val = val + np.float32(1.0)
    if flag is not None:
      val = val * np.float32(2.0)
    return val + np.float32(k)

  a = np.ones((4, 3), dtype=np.float32)
  b = np.full((4, 3), 2.0, dtype=np.float32)
  ns = pytypes.SimpleNamespace(x=a, y=b)
  d = {"a": a, "b": b}

  out0 = fn(d, ns, "inc", None, StaticInt(3))
  assert fn._mru is not None
  np.testing.assert_allclose(out0, np.full((4, 3), 10.0, dtype=np.float32))

  # Exact steady-state hit
  hit = fn._check_mru(fn._mru, (d, ns, "inc", None, StaticInt(3)), None)
  assert hit is not None and hit[2] is True

  # Dynamic shape change (no unit dims changed) hits MRU with same_shapes=False
  a2 = np.ones((6, 5), dtype=np.float32)
  b2 = np.full((6, 5), 2.0, dtype=np.float32)
  hit_dyn = fn._check_mru(
    fn._mru, ({"a": a2, "b": b2}, pytypes.SimpleNamespace(x=a2, y=b2), "inc", None, StaticInt(3)), None
  )
  assert hit_dyn is not None and hit_dyn[2] is False
  out_dyn = fn({"a": a2, "b": b2}, pytypes.SimpleNamespace(x=a2, y=b2), "inc", None, StaticInt(3))
  np.testing.assert_allclose(out_dyn, np.full((6, 5), 10.0, dtype=np.float32))

  # Re-anchor MRU on (4, 3)
  fn(d, ns, "inc", None, StaticInt(3))
  mru = fn._mru
  assert mru is not None

  # Unit-dim change -> miss
  a_unit = np.ones((1, 3), dtype=np.float32)
  assert fn._check_mru(mru, ({"a": a_unit, "b": b}, ns, "inc", None, StaticInt(3)), None) is None
  # Rank change -> miss
  a_1d = np.ones((12,), dtype=np.float32)
  assert fn._check_mru(mru, ({"a": a_1d, "b": b}, ns, "inc", None, StaticInt(3)), None) is None
  # Dtype change -> miss
  a_f64 = a.astype(np.float64)
  assert fn._check_mru(mru, ({"a": a_f64, "b": b}, ns, "inc", None, StaticInt(3)), None) is None
  # Fortran layout change -> miss
  a_f = np.asfortranarray(a)
  assert fn._check_mru(mru, ({"a": a_f, "b": b}, ns, "inc", None, StaticInt(3)), None) is None
  # Dead-field / order-independent masking (#895): fn only reads d["a"], d["b"], rec.x, rec.y,
  # so dict key reorder, extra unused dict key, and extra unused record attr all HIT MRU.
  hit_dict_reord = fn._check_mru(mru, ({"b": b, "a": a}, ns, "inc", None, StaticInt(3)), None)
  assert hit_dict_reord is not None and hit_dict_reord[2] is True
  np.testing.assert_allclose(
    fn({"b": b, "a": a}, ns, "inc", None, StaticInt(3)), np.full((4, 3), 10.0, dtype=np.float32)
  )
  hit_dict_extra = fn._check_mru(mru, ({"a": a, "b": b, "c": a}, ns, "inc", None, StaticInt(3)), None)
  assert hit_dict_extra is not None and hit_dict_extra[2] is True
  hit_rec_extra = fn._check_mru(mru, (d, pytypes.SimpleNamespace(x=a, y=b, z=a), "inc", None, StaticInt(3)), None)
  assert hit_rec_extra is not None and hit_rec_extra[2] is True
  # Plain record renamed/missing live attr -> miss
  assert fn._check_mru(mru, (d, pytypes.SimpleNamespace(x=a, z=b), "inc", None, StaticInt(3)), None) is None
  # Plain record different __dict__ insertion order with SAME keys -> HIT!
  ns_reordered = pytypes.SimpleNamespace(y=b, x=a)
  hit_reord = fn._check_mru(mru, (d, ns_reordered, "inc", None, StaticInt(3)), None)
  assert hit_reord is not None and hit_reord[2] is True
  # String change -> miss
  assert fn._check_mru(mru, (d, ns, "other", None, StaticInt(3)), None) is None
  # None -> non-None -> miss
  assert fn._check_mru(mru, (d, ns, "inc", 1, StaticInt(3)), None) is None
  # StaticInt change -> miss
  assert fn._check_mru(mru, (d, ns, "inc", None, StaticInt(4)), None) is None

  # When a function observes dict key order/length or returns the whole record,
  # dict key reorder, extra dict keys, and extra record attrs MUST still miss MRU.
  @par.jit
  def fn_obs(d: dict, rec):
    acc = np.zeros_like(d["a"])
    w = np.float32(1.0)
    for k in d:
      acc = acc + d[k] * w
      w = w * np.float32(2.0)
    return acc, rec

  fn_obs(d, ns)
  mru_obs = fn_obs._mru
  assert mru_obs is not None
  # Dict key reorder -> miss (iteration order affects weights)
  assert fn_obs._check_mru(mru_obs, ({"b": b, "a": a}, ns), None) is None
  # Dict extra key -> miss
  assert fn_obs._check_mru(mru_obs, ({"a": a, "b": b, "c": a}, ns), None) is None
  # Plain record extra attr -> miss (whole record is returned)
  assert fn_obs._check_mru(mru_obs, (d, pytypes.SimpleNamespace(x=a, y=b, z=a)), None) is None


def test_pytree_mru_plain_class_and_keyword_simplenamespace():
  @par.jit
  def swap_plain(r):
    return _PlainRec(r.b + np.float32(1.0), r.a * np.float32(2.0))

  x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
  y = np.array([4.0, 5.0, 6.0], dtype=np.float32)
  r1 = swap_plain(_PlainRec(x, y))
  assert swap_plain._mru is not None
  r2 = swap_plain(r1)
  np.testing.assert_allclose(r2.a, x * 2.0 + 1.0)
  np.testing.assert_allclose(r2.b, (y + 1.0) * 2.0)

  # SimpleNamespace with a Python keyword field name ("from") must compile fast_decode without SyntaxError
  @par.jit
  def echo_kw_ns(ns):
    return ns

  kw_ns = pytypes.SimpleNamespace(
    **{"from": np.array([1.0, 2.0], dtype=np.float32), "ok": np.array([3.0, 4.0], dtype=np.float32)}
  )
  out = echo_kw_ns(kw_ns)
  assert echo_kw_ns._mru is not None
  np.testing.assert_allclose(getattr(out, "from"), np.array([1.0, 2.0], dtype=np.float32))
  np.testing.assert_allclose(out.ok, np.array([3.0, 4.0], dtype=np.float32))


def test_pytree_mru_default_mutation_and_closure_invalidation():
  def raw(x, scale=2.0):
    return x * np.float32(scale)

  fn = par.jit(raw)
  x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
  np.testing.assert_allclose(fn(x), x * 2.0)
  assert fn._mru is not None

  # Mutating __defaults__ must invalidate MRU
  raw.__defaults__ = (5.0,)
  assert fn._check_mru(fn._mru, (x,), None) is None
  np.testing.assert_allclose(fn(x), x * 5.0)

  # Closure cell mutation must invalidate MRU
  bias = 1.0

  @par.jit
  def closed(v):
    return v + np.float32(bias)

  np.testing.assert_allclose(closed(x), x + 1.0)
  assert closed._mru is not None
  bias = 10.0
  assert closed._check_mru(closed._mru, (x,), None) is None
  np.testing.assert_allclose(closed(x), x + 10.0)


def test_pytree_mru_alias_sensitivity_and_readonly_write_error():
  @par.jit
  def add_inplace(dst, src):
    dst[:] = dst + src
    return dst

  a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
  b = np.array([10.0, 20.0, 30.0], dtype=np.float32)
  add_inplace(a, b)
  assert add_inplace._mru is not None
  # Distinct arrays hit MRU
  assert add_inplace._check_mru(add_inplace._mru, (a, b), None) is not None
  # Aliased arrays must miss MRU when spec is alias-sensitive
  c = np.array([2.0, 3.0, 4.0], dtype=np.float32)
  out_alias = add_inplace(c, c)
  np.testing.assert_allclose(out_alias, np.array([4.0, 6.0, 8.0], dtype=np.float32))

  # Read-only destination must raise ValueError on _fast_args_fn too
  ro = np.array([1.0, 2.0, 3.0], dtype=np.float32)
  ro.setflags(write=False)
  with pytest.raises(ValueError, match="read-only"):
    add_inplace(ro, b)


def test_pytree_mru_value_and_grad_and_nn_module():
  class TinyNet(par.nn.Module):
    def __init__(self):
      rng = np.random.default_rng(0)
      self.fc1 = par.nn.Linear(4, 4, rng=rng, dtype=np.float32)
      self.fc2 = par.nn.Linear(4, 2, rng=rng, dtype=np.float32)

    def __call__(self, x):
      return self.fc2(np.tanh(self.fc1(x)))

  def loss_fn(model, x):
    return np.mean(model(x) ** 2)

  vg = par.value_and_grad(loss_fn)

  @par.jit
  def step_fn(model, m, v, step, x, lr=1e-2, b1=0.9, b2=0.99):
    loss, grads = vg(model, x)
    model, m, v = par.optim.adam_step(model, grads, m, v, step, lr=lr, b1=b1, b2=b2)
    return loss, model, m, v

  mod = TinyNet()
  m, v = par.optim.adam_init(mod)
  x = np.ones((3, 4), dtype=np.float32)

  l1, mod, m, v = step_fn(mod, m, v, 1, x)
  assert step_fn._mru is not None
  hit = step_fn._check_mru(step_fn._mru, (mod, m, v, 2, x), None)
  assert hit is not None
  assert hit[2] is True
  l2, mod, m, v = step_fn(mod, m, v, 2, x)
  assert float(l2) < float(l1)

  # Repeated calls exercise _Memory.__del__ decref without crashing or leaking
  for s in range(3, 15):
    l_s, mod, m, v = step_fn(mod, m, v, s, x)
  gc.collect()
  assert np.isfinite(float(l_s))


def test_fast_args_and_decode_scalars_and_uint64():
  @par.jit
  def mix(u: np.uint64, i: int, f: float, b: bool, arr: np.ndarray):
    return (u + np.uint64(1), i + 2, f * 3.0, not b, arr + np.float32(1.0))

  big_u = np.uint64((1 << 63) + 42)
  arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
  r1 = mix(big_u, 7, 1.5, True, arr)
  assert mix._mru is not None
  r2 = mix(big_u, 7, 1.5, True, arr)
  for r in (r1, r2):
    assert r[0] == np.uint64((1 << 63) + 43)
    assert r[1] == 9
    assert r[2] == pytest.approx(4.5)
    assert bool(r[3]) is False
    np.testing.assert_allclose(r[4], arr + 1.0)
