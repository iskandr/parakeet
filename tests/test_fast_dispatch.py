"""Soundness and cache-invalidation tests for warm-call dispatch optimizations."""

from __future__ import annotations

import gc
import weakref
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pytest

import parakeet as par
from parakeet.frontend import signature as sig
from parakeet.lib.adverbs import LibFunction
from parakeet.syntax.records import is_plain_record_class, record_type

_GLOBAL_SCALE = 2.0
_GLOBAL_STATIC_AXIS = 0
_GLOBAL_ARR = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)


def _helper_add(a, b):
  return a + b


def test_records_cache_invalidation_and_weakref_gc():
  class Plain:
    __module__ = "user_pkg"

    def __init__(self, x, y):
      self.x = x
      self.y = y

  class Slotted:
    __module__ = "user_pkg"
    __slots__ = ("a", "b")

    def __init__(self, a, b):
      self.a = a
      self.b = b

  @dataclass
  class DC:
    w: object
    b: object

  class NT(NamedTuple):
    u: object
    v: object

  assert is_plain_record_class(Plain)
  assert is_plain_record_class(Plain)  # cache hit
  assert record_type(Plain(1, 2)).names == ("x", "y")
  assert record_type(Slotted(1, 2)).names == ("a", "b")
  r_dc1 = record_type(DC(1, 2))
  r_dc2 = record_type(DC(3, 4))
  assert r_dc1 is r_dc2 and r_dc1.names == ("w", "b")
  assert record_type(NT(1, 2)).names == ("u", "v")
  assert record_type(_helper_add) is None
  assert record_type(int) is None
  assert record_type(np) is None

  # Dynamic @par.record applied AFTER first negative check must invalidate cache
  class HiddenInParakeet:
    __module__ = "parakeet.fake_mod"

    def __init__(self, v):
      self.v = v

  inst = HiddenInParakeet(3.0)
  assert not is_plain_record_class(HiddenInParakeet)
  assert record_type(inst) is None
  par.record(HiddenInParakeet)
  assert is_plain_record_class(HiddenInParakeet)
  assert record_type(inst).names == ("v",)

  # Weakref cache must not leak ephemeral classes
  def make_ephemeral():
    class Temp:
      __module__ = "user_pkg"

    is_plain_record_class(Temp)
    record_type(Temp())
    return weakref.ref(Temp)

  ref = make_ephemeral()
  gc.collect()
  assert ref() is None


def test_signature_dtype_and_unit_dim_fast_paths():
  a = np.ones((4, 8), dtype=np.float32)
  b = np.ones((1, 8), dtype=np.float32)
  c = np.asfortranarray(a)
  d = a.astype(">f4")  # big-endian (non-native on x86/arm64) or swapped

  lv: list = []
  ka = sig.classify(a, lv)
  kb = sig.classify(b, lv)
  kc = sig.classify(c, lv)
  assert ka[4] == (False, False)
  assert kb[4] == (True, False)
  assert ka != kb
  assert ka[3] == ("P", (0, 1))
  assert kc[3] == ("P", (1, 0))

  # Byte-swapped array must NOT falsely hit native _DTYPE_TO_ELT
  swapped = a.astype(a.dtype.newbyteorder())
  fixups: list = []
  lv2: list = []
  ks = sig.classify(swapped, lv2, fixups)
  assert ks == ka
  assert len(fixups) == 1
  assert lv2[0].dtype.isnative

  # Non-native dtype never pollutes _DTYPE_TO_ELT
  assert swapped.dtype not in sig._DTYPE_TO_ELT
  del d


def test_mru_and_implicit_cache_global_mutations():
  global _GLOBAL_SCALE, _GLOBAL_STATIC_AXIS, _GLOBAL_ARR

  @par.jit(backend="c")
  def scaled(x):
    return _helper_add(x, 1.0) * _GLOBAL_SCALE

  x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
  _GLOBAL_SCALE = 2.0
  np.testing.assert_allclose(scaled(x), (x + 1.0) * 2.0)
  assert scaled._mru is not None
  # Hit MRU
  np.testing.assert_allclose(scaled(x), (x + 1.0) * 2.0)

  # Reassign global scalar (same type, different value) -> must see new value!
  _GLOBAL_SCALE = 5.0
  np.testing.assert_allclose(scaled(x), (x + 1.0) * 5.0)

  # Reassign global scalar to different type (int) -> must recompile cleanly!
  _GLOBAL_SCALE = 3
  np.testing.assert_allclose(scaled(x), (x + 1.0) * 3)
  _GLOBAL_SCALE = 2.0

  # Static global used as axis must recompile when changed!
  @par.jit(backend="c")
  def sum_axis(m):
    return np.sum(m, axis=_GLOBAL_STATIC_AXIS)

  m = np.arange(6, dtype=np.float32).reshape(2, 3)
  _GLOBAL_STATIC_AXIS = 0
  np.testing.assert_allclose(sum_axis(m), m.sum(axis=0))
  _GLOBAL_STATIC_AXIS = 1
  np.testing.assert_allclose(sum_axis(m), m.sum(axis=1))
  _GLOBAL_STATIC_AXIS = 0

  # Mutable global array MUST NOT be stale-cached (in-place mutation + replacement)
  @par.jit(backend="c")
  def add_global_arr(v):
    return v + _GLOBAL_ARR

  _GLOBAL_ARR = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
  v = np.ones(4, dtype=np.float32)
  np.testing.assert_allclose(add_global_arr(v), [2.0, 3.0, 4.0, 5.0])
  assert add_global_arr._mru is None  # mutable global array disables MRU
  _GLOBAL_ARR[:] = 10.0
  np.testing.assert_allclose(add_global_arr(v), [11.0, 11.0, 11.0, 11.0])
  _GLOBAL_ARR = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
  out = add_global_arr(v)
  assert out.dtype == np.float64
  np.testing.assert_allclose(out, [2.0, 3.0, 4.0, 5.0])
  _GLOBAL_ARR = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)


def test_mru_closure_mutation_and_config_and_tables_clear():
  offset = 1.0

  @par.jit(backend="c")
  def f(x):
    return x + offset

  x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
  np.testing.assert_allclose(f(x), [2.0, 3.0, 4.0])
  assert f._mru is not None
  # Warm MRU hit
  np.testing.assert_allclose(f(x), [2.0, 3.0, 4.0])

  # Mutate closure cell via nonlocal
  offset = 10.0
  np.testing.assert_allclose(f(x), [11.0, 12.0, 13.0])

  # Config change (`options(backend="python")` / `fusion=False`) must bypass MRU
  with par.options(fusion=False):
    np.testing.assert_allclose(f(x), [11.0, 12.0, 13.0])

  # Clearing _tables must invalidate MRU
  par.api._tables.pop(f.fn.__code__, None)
  np.testing.assert_allclose(f(x), [11.0, 12.0, 13.0])


def test_mru_guards_aliasing_shapes_layouts_and_static_scalars():
  # 1. Alias sensitivity: disjoint call installs MRU; aliased call must miss MRU!
  @par.jit(backend="c")
  def shift_into(dst, src):
    for i in range(1, len(dst)):
      dst[i] = src[i - 1] + 1.0
    return dst

  a = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
  b = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
  shift_into(a, b)
  np.testing.assert_allclose(a, [0.0, 11.0, 21.0, 31.0])
  assert shift_into._mru is not None
  # Now call with aliased dst is src (recurrence!)
  c = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
  shift_into(c, c)
  np.testing.assert_allclose(c, [0.0, 1.0, 2.0, 3.0])

  # 2. Layout change: C-contiguous -> F-contiguous -> strided view
  @par.jit(backend="c")
  def mat_sum(m):
    return np.sum(m, axis=1)

  mc = np.arange(12, dtype=np.float32).reshape(3, 4)
  mf = np.asfortranarray(mc)
  ms = mc[:, ::2]
  np.testing.assert_allclose(mat_sum(mc), mc.sum(axis=1))
  assert mat_sum._mru is not None
  np.testing.assert_allclose(mat_sum(mf), mf.sum(axis=1))
  np.testing.assert_allclose(mat_sum(ms), ms.sum(axis=1))

  # 3. Unit-dim vs non-unit-dim broadcast guard
  @par.jit(backend="c")
  def add_bcast(x, y):
    return x + y

  x2 = np.ones((4, 8), dtype=np.float32)
  y2 = np.ones((4, 8), dtype=np.float32)
  y1 = np.ones((1, 8), dtype=np.float32) * 3.0
  np.testing.assert_allclose(add_bcast(x2, y2), x2 + y2)
  assert add_bcast._mru is not None
  np.testing.assert_allclose(add_bcast(x2, y1), x2 + y1)

  # 4. Static scalar argument (axis)
  @par.jit(backend="c")
  def reduce_ax(m, ax):
    return np.sum(m, axis=ax)

  np.testing.assert_allclose(reduce_ax(mc, 0), mc.sum(axis=0))
  assert reduce_ax._mru is not None
  np.testing.assert_allclose(reduce_ax(mc, 1), mc.sum(axis=1))

  # 5. Dynamic shape specialization / dim_guards
  @par.jit(backend="c")
  def mm(x, w):
    return x @ w.T

  x32 = np.ones((32, 32), dtype=np.float32)
  w32 = np.ones((32, 32), dtype=np.float32)
  np.testing.assert_allclose(mm(x32, w32), x32 @ w32.T)
  assert mm._mru is not None
  x33 = np.ones((33, 32), dtype=np.float32)
  np.testing.assert_allclose(mm(x33, w32), x33 @ w32.T)

  # 6. Read-only array destination still raises ValueError on MRU hit
  ro = np.zeros(4, dtype=np.float64)
  ro.flags.writeable = False
  with pytest.raises(ValueError, match="read-only"):
    shift_into(ro, b)


def test_varargs_closure_and_libfunction_mru():
  """Mirrors torch_modules._operation: varargs *leaves + schema type closure + LibFunction global."""

  def _impl(el, schema, leaves):
    return el.call(np.add, [leaves[0], leaves[1]])

  _op = LibFunction("_test_varargs_op", _impl)
  schema = type("TestSchema", (), {"tag": 1})

  @par.jit(backend="c")
  def forward(*leaves):
    return _op(schema, leaves)

  a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
  b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
  np.testing.assert_allclose(forward(a, b), [5.0, 7.0, 9.0])
  assert forward._mru is not None
  # Warm hit on MRU
  np.testing.assert_allclose(forward(a, b), [5.0, 7.0, 9.0])
  # Different arg count misses MRU cleanly
  c = np.array([7.0, 8.0, 9.0], dtype=np.float32)
  np.testing.assert_allclose(forward(a, b, c), [5.0, 7.0, 9.0])
