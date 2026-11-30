from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

import parakeet as pk
from parakeet.testing import test_backends


class Pair(NamedTuple):
  x: object
  y: object


@dataclass(frozen=True)
class Encoder:
  weight: object


def test_namedtuple_and_fixed_record_tree():
  @pk.jit
  def swap(p):
    return Pair(p.y, p.x)

  @pk.jit
  def tree(params):
    return params, params["encoder"].weight[1:]

  a = np.arange(5.0)
  p = swap(Pair(a, 2))
  assert type(p) is Pair and p.y is a and p.x == 2
  original = {"encoder": Encoder(a), "bias": a}
  restored, view = tree(original)
  assert list(restored) == list(original)
  assert type(restored["encoder"]) is Encoder
  assert restored["encoder"].weight is restored["bias"] is a
  assert np.shares_memory(view, a)


def test_paired_histogram_fusion():
  from examples.algebraic_gallery import gbdt_best_split
  from parakeet import dsl

  @pk.jit
  def hist(i, a, b):
    return pk.scatter_add(13, i, a), pk.scatter_add(13, i, b)

  rng = np.random.default_rng(15)
  for n in (0, 8, 15000):
    i = rng.integers(0, 13, n)
    a, b = rng.normal(size=n), rng.integers(0, 20, n, dtype=np.int32)
    gh, hh = hist(i, a, b)
    np.testing.assert_allclose(gh, np.bincount(i, weights=a, minlength=13))
    np.testing.assert_array_equal(hh, np.bincount(i, weights=b, minlength=13))
  args = i, a.astype("f"), b.astype("f"), 13, np.float32(1)
  report = dsl.show_rewrite(gbdt_best_split, *args)
  assert (report.before_scatters, report.after_scatters) == (2, 1)
  assert "2 updates in one keyed traversal" in report.summary()
  with pk.options(skip_transforms=("sibling fusion",)):
    expected = gbdt_best_split(*args)
  np.testing.assert_allclose(gbdt_best_split(*args), expected)
  with np.testing.assert_raises(IndexError):
    hist(np.array([15]), np.array([1]), np.array([]))


def test_structured_fold_keeps_chunk_order_and_applies_seed_once():
  from parakeet import dsl

  def compose(left, right):
    return Pair(right.x * left.x, right.x * left.y + right.y)

  @pk.jit
  def recurrence(x):
    return dsl.fold(lambda v: Pair(np.int64(-1), v), compose, x, init=Pair(np.int64(2), np.int64(7)))

  for n in (0, 1, 10001):
    x = np.arange(n, dtype=np.int64)
    expected = Pair(2, 7)
    for v in x:
      expected = compose(expected, Pair(-1, v))
    for backend in test_backends():
      got = recurrence(x, _backend=backend)
      assert type(got) is Pair and got == expected


class Moments(NamedTuple):
  count: int
  mean: float
  m2: float


def test_welford_and_leftmost_argmin_folds():
  from parakeet import dsl

  def join(a, b):
    n = a.count + b.count
    delta = b.mean - a.mean
    return Moments(n, a.mean + delta * b.count / n, a.m2 + b.m2 + delta * delta * a.count * b.count / n)

  @pk.jit
  def variance(x):
    seed = Moments(np.int64(0), np.float64(0), np.float64(0))
    s = dsl.fold(lambda v: Moments(np.int64(1), v, np.float64(0)), join, x, seed)
    return s.m2 / s.count

  @pk.jit
  def lowest(rows):
    def merge(left, right):
      return left if left.x <= right.x else right

    seed = Pair(np.int64(2**62), np.int64(-1))
    return dsl.fold(lambda row: Pair(row[0], row[1]), merge, rows, seed).y

  rng = np.random.default_rng(120)
  x = rng.normal(1e6, 1, 24000)
  keys = rng.integers(1, 10, len(x))
  keys[[19, 21000]] = 0
  rows = np.column_stack((keys, np.arange(len(x))))
  for backend in test_backends():
    np.testing.assert_allclose(variance(x, _backend=backend), np.var(x), rtol=1e-7)
    assert lowest(rows, _backend=backend) == np.argmin(keys)


def test_par_record_object_class_construction_methods_and_grad():
  @pk.record
  class LinearModel:
    def __init__(self, w, b):
      self.w = w
      self.b = b

    @property
    def n_features(self):
      return len(self.w)

    def scale_weights(self, alpha):
      self.w = self.w * alpha
      return self

    def __call__(self, x):
      return np.sum(self.w * x) + self.b

  @pk.jit
  def build_and_eval(w, b, x, alpha):
    m = LinearModel(w, b)
    m = m.scale_weights(alpha)
    return m, m(x), m.n_features

  w = np.array([1.0, 2.0, 3.0], dtype=np.float64)
  x = np.array([4.0, 5.0, 6.0], dtype=np.float64)
  m_out, pred, nf = build_and_eval(w, 0.5, x, 2.0)
  assert isinstance(m_out, LinearModel)
  np.testing.assert_allclose(m_out.w, [2.0, 4.0, 6.0])
  assert np.isclose(m_out.b, 0.5)
  assert np.isclose(pred, 2.0 * 4.0 + 4.0 * 5.0 + 6.0 * 6.0 + 0.5)
  assert nf == 3

  # Passing a Python-constructed @pk.record instance into @pk.jit and differentiating
  def loss(w_in):
    m = LinearModel(w_in, 1.0)
    m = m.scale_weights(3.0)
    return m(x) ** 2

  g = pk.grad(loss)(w)
  # d/dw (3 * dot(w, x) + 1)^2 = 2 * (3 * dot(w, x) + 1) * 3 * x
  expected_g = 2.0 * (3.0 * float(np.dot(w, x)) + 1.0) * 3.0 * x
  np.testing.assert_allclose(g, expected_g)

  # Passing an already-constructed instance in and rebinding an attribute inside @pk.jit
  @pk.jit
  def shift_bias(model, delta):
    model.b = model.b + delta
    return model

  m_shifted = shift_bias(LinearModel(w, 2.0), 5.0)
  assert isinstance(m_shifted, LinearModel)
  assert np.isclose(m_shifted.b, 7.0)
  np.testing.assert_allclose(m_shifted.w, w)


def test_par_record_init_early_return_posonly_and_slots():
  @pk.record
  class EarlyRetBoth:
    def __init__(self, x):
      self.x = x
      if x > 0.0:
        self.x = x * 2.0
        return
      else:
        self.x = 0.0
        return

  @pk.record
  class EarlyRetOne:
    def __init__(self, x):
      self.x = 0.0
      if x < 0.0:
        self.x = 42.0
        return
      self.x = x * 2.0

  @pk.record
  class PosOnlySelf:
    def __init__(self, /, x):
      self.x = x + 1.0

  @pk.record
  class SlottedRec:
    __slots__ = ("a", "b")

    def __init__(self, a, b):
      self.a = a
      self.b = b

  @pk.jit
  def check_all(x):
    r1 = EarlyRetBoth(x)
    r2 = EarlyRetOne(x)
    r3 = PosOnlySelf(x)
    r4 = SlottedRec(x, x + 2.0)
    return r1.x, r2.x, r3.x, r4.a + r4.b

  assert check_all(3.0) == (6.0, 6.0, 4.0, 8.0)
  assert check_all(-3.0) == (0.0, 42.0, -2.0, -4.0)

  # Passing a Python-constructed __slots__ @pk.record into @pk.jit
  @pk.jit
  def read_slotted(r):
    return r.a * r.b

  assert np.isclose(read_slotted(SlottedRec(3.0, 4.0)), 12.0)

  # Returning a non-None value from __init__ must raise TypeInferenceError
  @pk.record
  class BadInit:
    def __init__(self, x):
      self.x = x
      return 42

  @pk.jit
  def make_bad(x):
    return BadInit(x)

  import pytest

  with pytest.raises(pk.TypeInferenceError):
    make_bad(1.0)


def test_plain_undecorated_python_classes_and_fieldless_objects():
  import pytest

  # 1. Completely fieldless class with only methods and class constants (no @par.record, no __init__)
  class ScaleBias:
    scale = 2.5
    bias = -1.0

    def apply(self, x):
      return x * self.scale + self.bias

  # 2. Truly empty class with zero fields and zero class attributes
  class Tag:
    pass

  # 3. Ordinary Python class (no decorator, no annotations, no __slots__)
  class AffineLayer:
    def __init__(self, w, b):
      self.w = w
      self.b = b

    @property
    def width(self):
      return len(self.w)

    def __call__(self, x):
      return np.sum(self.w * x) + self.b

    def shift(self, delta):
      self.b = self.b + delta
      return self

  # 4. Plain class whose __init__ assigns fields in different orders across branches
  class BranchOrder:
    def __init__(self, x, flip):
      if flip:
        self.a = x
        self.b = x * 2.0
      else:
        self.b = x * 3.0
        self.a = x + 1.0

  # 5. Plain class with __slots__ (no @par.record)
  class SlottedPlain:
    __slots__ = ("u", "v")

    def __init__(self, u, v):
      self.u = u
      self.v = v

  @pk.jit
  def run_all(w, b, x, flip):
    sb = ScaleBias()
    t = Tag()
    layer = AffineLayer(w, b).shift(0.5)
    bo = BranchOrder(b, flip)
    sp = SlottedPlain(b, b + 1.0)
    return sb.apply(x), t, layer, layer(x), layer.width, bo.a + bo.b, sp.u * sp.v

  w = np.array([1.0, 2.0, 3.0])
  x = np.array([4.0, 5.0, 6.0])
  scaled, tag_out, layer_out, pred, width, bo_sum, sp_prod = run_all(w, 2.0, x, True)
  np.testing.assert_allclose(scaled, x * 2.5 - 1.0)
  assert isinstance(tag_out, Tag)
  assert isinstance(layer_out, AffineLayer)
  assert np.isclose(layer_out.b, 2.5)
  assert np.isclose(pred, float(np.dot(w, x)) + 2.5)
  assert width == 3
  assert np.isclose(bo_sum, 6.0)
  assert np.isclose(sp_prod, 6.0)

  # Passing Python-constructed undecorated instances (including fieldless & dynamic-attr) into @pk.jit
  @pk.jit
  def eval_passed(sb, tag, layer, dyn, x_in):
    return sb.apply(x_in) + layer(x_in) + dyn.extra, tag

  dyn_obj = Tag()
  dyn_obj.extra = 7.0
  res, tag_rt = eval_passed(ScaleBias(), Tag(), AffineLayer(w, 1.0), dyn_obj, x)
  np.testing.assert_allclose(res, x * 2.5 - 1.0 + float(np.dot(w, x)) + 1.0 + 7.0)
  assert isinstance(tag_rt, Tag)

  # Bound method on undecorated Python class passed to pk.map
  xs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
  layer_py = AffineLayer(w, 0.25)
  np.testing.assert_allclose(pk.map(layer_py.__call__, xs), [1.25, 2.25, 3.25])

  # Automatic differentiation (grad + jvp) through undecorated Python classes
  def loss(w_in):
    m = AffineLayer(w_in, 1.0).shift(0.5)
    return m(x) ** 2

  g = pk.grad(loss)(w)
  np.testing.assert_allclose(g, 2.0 * (float(np.dot(w, x)) + 1.5) * x)
  _, dv = pk.jvp(loss, (w,), (np.ones_like(w),))
  assert np.isclose(dv, float(np.sum(g)))

  # Cyclic Python object must fail cleanly with TypeError (not RecursionError)
  class Node:
    pass

  cyc = Node()
  cyc.nxt = cyc
  with pytest.raises(TypeError, match="cyclic"):

    @pk.jit
    def id_fn(obj):
      return obj

    id_fn(cyc)

  # Assigning to a non-existent slot on a __slots__ plain class raises TypeInferenceError
  @pk.jit
  def bad_slot(x_in):
    s = SlottedPlain(x_in, x_in)
    s.missing = 1.0
    return s

  with pytest.raises(pk.TypeInferenceError):
    bad_slot(1.0)


def test_simple_namespace_and_super_inheritance():
  from types import SimpleNamespace

  class Base:
    scale = 2.0

    def __init__(self, x):
      self.x = x

    def eval(self, v):
      return self.x * v * self.scale

  class Child(Base):
    def __init__(self, x, bias):
      super().__init__(x)
      self.bias = bias

    def eval(self, v):
      return super().eval(v) + self.bias

  class GrandChild(Child):
    def __init__(self, x, bias, extra):
      super(GrandChild, self).__init__(x, bias)
      self.extra = extra

    def eval(self, v):
      return super().eval(v) + self.extra

  @pk.jit
  def use_ns_and_oop(x, bias, extra, v, ns_in):
    ns = SimpleNamespace(a=x + ns_in.offset, b=bias * 2.0)
    ns.a = ns.a + 1.0
    gc = GrandChild(x, bias, extra)
    return gc.eval(v), gc, ns

  ns_in = SimpleNamespace(offset=3.0)
  out_v, gc_out, ns_out = use_ns_and_oop(2.0, 5.0, 7.0, 4.0, ns_in)
  # Base: 2.0 * 4.0 * 2.0 = 16.0; + bias 5.0 = 21.0; + extra 7.0 = 28.0
  assert np.isclose(out_v, 28.0)
  assert isinstance(gc_out, GrandChild) and gc_out.x == 2.0 and gc_out.bias == 5.0 and gc_out.extra == 7.0
  assert isinstance(ns_out, SimpleNamespace) and ns_out.a == 6.0 and ns_out.b == 10.0

  # Autodiff through inherited class hierarchy with super().__init__ and super().eval
  def loss(x_arr):
    c = Child(x_arr, 1.5)
    return np.sum(c.eval(3.0) ** 2)

  x_vec = np.array([1.0, -2.0, 4.0])
  g = pk.grad(loss)(x_vec)
  # eval = 6*x + 1.5, d/dx sum((6x+1.5)^2) = 12 * (6x + 1.5)
  np.testing.assert_allclose(g, 12.0 * (6.0 * x_vec + 1.5))


def test_plain_class_edge_cases_and_safety():
  import io
  import queue
  import re
  import sqlite3
  import threading
  import pytest
  from parakeet.syntax.records import is_plain_record_class, record_type

  # Stdlib & PEP 630 C-extension heaptypes must NOT be treated as plain records
  for obj in (
    re.compile("abc"),
    threading.Lock(),
    queue.Queue(),
    io.StringIO("hello"),
  ):
    assert not is_plain_record_class(type(obj)), f"unexpected plain record: {type(obj)}"
    assert record_type(obj) is None

  conn = sqlite3.connect(":memory:")
  try:
    assert not is_plain_record_class(type(conn))
    assert record_type(conn) is None
  finally:
    conn.close()

  # Classes with custom __getattr__ / __setattr__ must NOT be auto-treated as plain records
  class DynamicGetAttr:
    def __getattr__(self, name):
      return 1.0

  class CustomSetAttr:
    def __setattr__(self, name, value):
      object.__setattr__(self, name, value * 2)

  assert not is_plain_record_class(DynamicGetAttr)
  assert not is_plain_record_class(CustomSetAttr)

  # Name-mangled private __slots__ on plain classes
  class PrivateSlots:
    __slots__ = ("__secret", "scale")

    def __init__(self, secret, scale):
      self.__secret = secret
      self.scale = scale

    def eval(self, x):
      return x * self.scale + self.__secret

  ps = PrivateSlots(3.0, 2.0)

  @pk.jit
  def use_private_slots(obj, x):
    built = PrivateSlots(x, obj.scale)
    return obj.eval(x), obj, built.eval(2.0)

  val, ps_out, built_val = use_private_slots(ps, 5.0)
  assert np.isclose(val, 13.0)
  assert np.isclose(built_val, 9.0)
  assert isinstance(ps_out, PrivateSlots) and np.isclose(ps_out.eval(5.0), 13.0)

  # super() inside @classmethod and slotted base attribute lookup via super().x
  class SlottedBase:
    __slots__ = ("x",)

    def __init__(self, x):
      self.x = x

    @classmethod
    def factor(cls):
      return 2.0

  class SlottedChild(SlottedBase):
    __slots__ = ("y",)

    def __init__(self, x, y):
      super().__init__(x)
      self.y = y

    @classmethod
    def factor(cls):
      return super().factor() + 1.0

    def compute(self):
      return super().x * self.factor() + self.y

  @pk.jit
  def use_slotted_super(x, y):
    c = SlottedChild(x, y)
    return c.compute()

  assert np.isclose(use_slotted_super(4.0, 5.0), 17.0)

  # Explicit super(Child, non_var_expr).__init__(...) must raise UnsupportedError (not silently drop mutations)
  class PlainBase:
    def __init__(self, x):
      self.x = x

  class PlainChild(PlainBase):
    def __init__(self, x):
      self.x = x

  @pk.jit
  def bad_super_init(a, b):
    pair = (PlainChild(a), PlainChild(b))
    super(PlainChild, pair[0]).__init__(9.0)
    return pair[0].x

  with pytest.raises(pk.UnsupportedError):
    bad_super_init(1.0, 2.0)

  # Cyclic object reachable via class attribute / closure in Elaborator.lift fails cleanly
  class CycleHolder:
    pass

  holder = CycleHolder()
  holder.self_ref = holder

  @pk.jit
  def lift_cycle(x):
    return holder.self_ref

  with pytest.raises(TypeError, match="cyclic"):
    lift_cycle(1.0)

  # Structural pattern matching on plain class without __match_args__ rejects positional sub-patterns
  class PlainPt:
    def __init__(self, x, y):
      self.x = x
      self.y = y

  @pk.jit
  def match_kw(p):
    match p:
      case PlainPt(x=a, y=b):
        return a + b
      case _:
        return 0.0

  assert np.isclose(match_kw(PlainPt(3.0, 4.0)), 7.0)

  @pk.jit
  def match_pos_fail(p):
    match p:
      case PlainPt(a, b):
        return a + b
      case _:
        return 0.0

  with pytest.raises(pk.TypeInferenceError, match="0 positional sub-patterns"):
    match_pos_fail(PlainPt(3.0, 4.0))
