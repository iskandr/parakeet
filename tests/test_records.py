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
