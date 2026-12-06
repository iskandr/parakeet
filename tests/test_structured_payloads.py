"""Regression tests for structured payloads in reduce/scan (#319), wide fold (#320), and nested map (#326)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pytest

import parakeet as par
from parakeet import dsl
from parakeet.errors import TypeInferenceError, UnsupportedError
from parakeet.syntax import ir


@dataclass(frozen=True)
class Moments:
  s1: object
  s2: object


@par.record
@dataclass(frozen=True)
class InnerStats:
  sq: object
  count: object


@par.record
@dataclass(frozen=True)
class OuterStats:
  total: object
  inner: object


class Pair(NamedTuple):
  first: object
  second: object


@dataclass(frozen=True)
class WideState:
  buf: object
  count: object


# ---------------------------------------------------------------------------
# Issue #319: Structured accumulator seeds over scalar inputs in reduce & scan
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_319_reduce_and_scan_tuple_seed(backend):
  def step(s, v):
    return (s[0] + v, s[1] + v * v)

  @par.jit
  def total(x):
    return par.reduce(step, x, init=(0.0, 0.0))

  @par.jit
  def prefixes(x):
    return par.scan(step, x, init=(0.0, 0.0))

  x = np.array([0.1, 0.2], dtype=np.float64)
  empty = np.array([], dtype=np.float64)

  with par.options(backend=backend, verify=True):
    s1, s2 = total(x)
    assert np.isclose(s1, 0.3)
    assert np.isclose(s2, 0.05)

    e1, e2 = total(empty)
    assert e1 == 0.0 and e2 == 0.0

    p1, p2 = prefixes(x)
    np.testing.assert_allclose(p1, [0.1, 0.3])
    np.testing.assert_allclose(p2, [0.01, 0.05])

    pe1, pe2 = prefixes(empty)
    assert pe1.shape == (0,) and pe1.dtype == np.float64
    assert pe2.shape == (0,) and pe2.dtype == np.float64


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_319_record_and_nested_seeds(backend):
  def step_moments(s, v):
    return Moments(s.s1 + v, s.s2 + v * v)

  def step_nested(s, v):
    return OuterStats(s.total + v, InnerStats(s.inner.sq + v * v, s.inner.count + np.int64(1)))

  def step_nt(s, v):
    return Pair(s.first + v, (s.second[0] + v * v, s.second[1] + np.int64(1)))

  @par.jit
  def red_moments(x):
    return par.reduce(step_moments, x, init=Moments(0.0, 0.0))

  @par.jit
  def scan_moments(x):
    return par.scan(step_moments, x, init=Moments(0.0, 0.0))

  @par.jit
  def red_nested(x):
    return par.reduce(step_nested, x, init=OuterStats(0.0, InnerStats(0.0, np.int64(0))))

  @par.jit
  def scan_nested(x):
    return par.scan(step_nested, x, init=OuterStats(0.0, InnerStats(0.0, np.int64(0))))

  @par.jit
  def red_nt(x):
    return par.reduce(step_nt, x, init=Pair(0.0, (0.0, np.int64(0))))

  @par.jit
  def scan_nt(x):
    return par.scan(step_nt, x, init=Pair(0.0, (0.0, np.int64(0))))

  x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
  empty = np.array([], dtype=np.float64)

  with par.options(backend=backend, verify=True):
    rm = red_moments(x)
    assert type(rm) is Moments
    assert np.isclose(rm.s1, 6.0) and np.isclose(rm.s2, 14.0)

    rm_e = red_moments(empty)
    assert type(rm_e) is Moments and rm_e.s1 == 0.0 and rm_e.s2 == 0.0

    sm = scan_moments(x)
    assert type(sm) is Moments
    np.testing.assert_allclose(sm.s1, [1.0, 3.0, 6.0])
    np.testing.assert_allclose(sm.s2, [1.0, 5.0, 14.0])

    sm_e = scan_moments(empty)
    assert type(sm_e) is Moments and sm_e.s1.shape == (0,) and sm_e.s2.shape == (0,)

    rn = red_nested(x)
    assert type(rn) is OuterStats and type(rn.inner) is InnerStats
    assert np.isclose(rn.total, 6.0) and np.isclose(rn.inner.sq, 14.0) and rn.inner.count == 3

    rn_e = red_nested(empty)
    assert type(rn_e) is OuterStats and type(rn_e.inner) is InnerStats
    assert rn_e.total == 0.0 and rn_e.inner.sq == 0.0 and rn_e.inner.count == 0

    sn = scan_nested(x)
    assert type(sn) is OuterStats and type(sn.inner) is InnerStats
    np.testing.assert_allclose(sn.total, [1.0, 3.0, 6.0])
    np.testing.assert_allclose(sn.inner.sq, [1.0, 5.0, 14.0])
    np.testing.assert_array_equal(sn.inner.count, [1, 2, 3])

    sn_e = scan_nested(empty)
    assert type(sn_e) is OuterStats and type(sn_e.inner) is InnerStats
    assert sn_e.total.shape == (0,) and sn_e.inner.sq.shape == (0,) and sn_e.inner.count.shape == (0,)
    assert sn_e.inner.count.dtype == np.int64

    rnt = red_nt(x)
    assert type(rnt) is Pair and isinstance(rnt.second, tuple)
    assert np.isclose(rnt.first, 6.0) and np.isclose(rnt.second[0], 14.0) and rnt.second[1] == 3

    snt = scan_nt(x)
    assert type(snt) is Pair and isinstance(snt.second, tuple)
    np.testing.assert_allclose(snt.first, [1.0, 3.0, 6.0])
    np.testing.assert_allclose(snt.second[0], [1.0, 5.0, 14.0])
    np.testing.assert_array_equal(snt.second[1], [1, 2, 3])


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_319_type_promotion_swaps_and_runtime_seeds(backend):
  def step_swap(s, v):
    return (s[1], s[0] + v)

  def step_bool_and_sum(s, v):
    return (s[0] or (v > 2.0), s[1] + v)

  def step_single_assoc(s, v):
    return (s[0] + v,)

  @par.jit
  def red_promo(x):
    return par.reduce(lambda s, v: (s[0] + v, s[1] + v * v), x, init=(0, 0))

  @par.jit
  def scan_promo(x):
    return par.scan(lambda s, v: (s[0] + v, s[1] + v * v), x, init=(0, 0))

  @par.jit
  def red_swap(x, a, b):
    return par.reduce(step_swap, x, init=(a, b))

  @par.jit
  def scan_swap(x, a, b):
    return par.scan(step_swap, x, init=(a, b))

  @par.jit
  def red_mixed(x):
    return par.reduce(step_bool_and_sum, x, init=(False, 0.0))

  @par.jit
  def scan_mixed(x):
    return par.scan(step_bool_and_sum, x, init=(False, 0.0))

  @par.jit
  def red_single(x):
    return par.reduce(step_single_assoc, x, init=(0.0,))

  @par.jit
  def scan_single(x):
    return par.scan(step_single_assoc, x, init=(0.0,))

  x32 = np.array([0.5, 1.5, 2.0], dtype=np.float32)
  e32 = np.array([], dtype=np.float32)
  x64 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

  with par.options(backend=backend, verify=True):
    r0, r1 = red_promo(x32)
    assert np.dtype(type(r0)) == np.float32 and np.dtype(type(r1)) == np.float32
    assert np.isclose(r0, 4.0) and np.isclose(r1, 6.5)

    re0, re1 = red_promo(e32)
    assert np.dtype(type(re0)) == np.float32 and re0 == 0.0 and re1 == 0.0

    sp0, sp1 = scan_promo(x32)
    assert sp0.dtype == np.float32 and sp1.dtype == np.float32
    np.testing.assert_allclose(sp0, [0.5, 2.0, 4.0])
    np.testing.assert_allclose(sp1, [0.25, 2.5, 6.5])

    # Swap recurrence with runtime init=(10, 20):
    # i=0 (v=1): (20, 11)
    # i=1 (v=2): (11, 22)
    # i=2 (v=3): (22, 14)
    # i=3 (v=4): (14, 26)
    sw = red_swap(x64, 10.0, 20.0)
    np.testing.assert_allclose(sw, (14.0, 26.0))
    sw_e = red_swap(np.array([], dtype=np.float64), 10.0, 20.0)
    np.testing.assert_allclose(sw_e, (10.0, 20.0))

    ss0, ss1 = scan_swap(x64, 10.0, 20.0)
    np.testing.assert_allclose(ss0, [20.0, 11.0, 22.0, 14.0])
    np.testing.assert_allclose(ss1, [11.0, 22.0, 14.0, 26.0])

    flag, total = red_mixed(np.array([1.0, 3.0, 0.5]))
    assert bool(flag) is True and np.isclose(total, 4.5)
    flags, totals = scan_mixed(np.array([1.0, 3.0, 0.5]))
    np.testing.assert_array_equal(flags, [False, True, True])
    np.testing.assert_allclose(totals, [1.0, 4.0, 4.5])

    (rs0,) = red_single(x64)
    assert np.isclose(rs0, 10.0)
    (ss_single,) = scan_single(x64)
    np.testing.assert_allclose(ss_single, [1.0, 3.0, 6.0, 10.0])


def test_issue_319_axis_and_emit_and_errors():
  def step(s, v):
    return (s[0] + v, s[1] + v * v)

  @par.jit
  def red_axis1(x):
    return par.reduce(step, x, init=(0.0, 0.0), axis=1)

  @par.jit
  def red_all(x):
    return par.reduce(step, x, init=(0.0, 0.0))

  @par.jit
  def scan_axis1(x):
    return par.scan(step, x, init=(0.0, 0.0), axis=1)

  @par.jit
  def scan_emit(x):
    return par.scan(step, x, init=(0.0, 0.0), emit=lambda s: s[1] - s[0])

  x2 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
  with par.options(verify=True):
    s1, s2 = red_axis1(x2)
    np.testing.assert_allclose(s1, [6.0, 15.0])
    np.testing.assert_allclose(s2, [14.0, 77.0])

    a1, a2 = red_all(x2)
    assert np.isclose(a1, 21.0) and np.isclose(a2, 91.0)

    p1, p2 = scan_axis1(x2)
    np.testing.assert_allclose(p1, [[1.0, 3.0, 6.0], [4.0, 9.0, 15.0]])
    np.testing.assert_allclose(p2, [[1.0, 5.0, 14.0], [16.0, 41.0, 77.0]])

    em = scan_emit(np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(em, [0.0, 2.0, 8.0])

  @par.jit
  def bad_struct(x):
    return par.reduce(lambda s, v: s[0] + v, x, init=(0.0, 0.0))

  @par.jit
  def bad_empty_tuple(x):
    return par.reduce(lambda s, v: (), x, init=())

  @par.jit
  def bad_scan_array_init(x):
    return par.scan(lambda s, v: s + v, x, init=np.zeros(3))

  with pytest.raises(TypeInferenceError):
    bad_struct(np.array([1.0, 2.0]))
  with pytest.raises(TypeInferenceError):
    bad_empty_tuple(np.array([1.0, 2.0]))
  with pytest.raises(UnsupportedError, match="array-valued"):
    bad_scan_array_init(np.array([1.0, 2.0]))


# ---------------------------------------------------------------------------
# Issue #320: Wide fold payloads (> 64 scalar fields)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_320_fold_widths_across_64_boundary(backend):
  @par.jit
  def f16(x):
    return par.fold(lambda v: (np.full(16, v),), lambda a, b: (a[0] + b[0],), x, emit=lambda s: s[0][0])

  @par.jit
  def f64(x):
    return par.fold(lambda v: (np.full(64, v),), lambda a, b: (a[0] + b[0],), x, emit=lambda s: s[0][0])

  @par.jit
  def f65(x):
    return par.fold(lambda v: (np.full(65, v),), lambda a, b: (a[0] + b[0],), x, emit=lambda s: s[0][0])

  @par.jit
  def f128(x):
    return par.fold(lambda v: (np.full(128, v),), lambda a, b: (a[0] + b[0],), x, emit=lambda s: s[0][0])

  x = np.array([0.1, 0.2], dtype=np.float64)
  x_long = np.linspace(0.5, 3.5, 50, dtype=np.float64)

  with par.options(backend=backend, verify=True):
    for fn in (f16, f64, f65, f128):
      assert np.isclose(fn(x), 0.3)
      assert np.isclose(fn(x_long), float(np.sum(x_long)))


def test_issue_320_fast_path_preserved_up_to_64():
  @par.jit
  def f64(x):
    return par.fold(lambda v: (np.full(64, v),), lambda a, b: (a[0] + b[0],), x, emit=lambda s: s[0][0])

  @par.jit
  def f65(x):
    return par.fold(lambda v: (np.full(65, v),), lambda a, b: (a[0] + b[0],), x, emit=lambda s: s[0][0])

  seen_64: list[bool] = []
  seen_65: list[bool] = []

  def check(dest):
    def _trace(name, fn):
      if name == "before passes":
        dest.append(
          any(isinstance(s, ir.IndexReduce) and len(s.folds[0].carries) == 63 for s in ir.walk_stmts(fn.body))
        )

    return _trace

  x = np.array([0.1, 0.2], dtype=np.float64)
  f64.trace_passes(x, _trace=check(seen_64))
  f65.trace_passes(x, _trace=check(seen_65))
  assert seen_64 == [True]
  assert seen_65 == [False]


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_320_wide_fold_axis_seeded_empty_and_records(backend):
  @par.jit
  def f65_raw(x):
    return par.fold(lambda v: (np.full(65, v),), lambda a, b: (a[0] + b[0],), x)

  @par.jit
  def f65_axis_scalar(x):
    return par.fold(lambda v: (np.full(65, v),), lambda a, b: (a[0] + b[0],), x, axis=1, emit=lambda s: s[0][64])

  @par.jit
  def f65_axis_array(x):
    return par.fold(lambda v: (np.full(65, v),), lambda a, b: (a[0] + b[0],), x, axis=1, emit=lambda s: s[0])

  @par.jit
  def f65_axis_seeded(x):
    return par.fold(
      lambda v: WideState(np.full(65, v), np.int64(1)),
      lambda a, b: WideState(a.buf + b.buf, a.count + b.count),
      x,
      init=WideState(np.full(65, 2.0), np.int64(10)),
      axis=1,
      emit=lambda s: (s.buf, s.count),
    )

  @par.jit
  def f72_2d_state(x):
    return par.fold(
      lambda v: WideState(np.full((9, 8), v), np.int64(1)),
      lambda a, b: WideState(a.buf + b.buf, a.count + b.count),
      x,
      init=WideState(np.zeros((9, 8)), np.int64(0)),
      emit=lambda s: (s.buf[8, 7], s.count),
    )

  @par.jit
  def f70_dynamic_rows(mat):
    return par.fold(
      lambda row: (row,),
      lambda a, b: (a[0] + b[0],),
      mat,
      init=(np.zeros(70),),
      emit=lambda s: s[0],
    )

  x1 = np.array([1.0, 2.0, 3.0])
  x2 = np.arange(12.0).reshape(3, 4)
  empty1 = np.array([], dtype=np.float64)
  empty_axis = np.zeros((3, 0), dtype=np.float64)
  zero_lanes = np.zeros((0, 4), dtype=np.float64)
  mat70 = np.arange(210.0).reshape(3, 70)

  with par.options(backend=backend, verify=True):
    (raw65,) = f65_raw(x1)
    assert raw65.shape == (65,)
    np.testing.assert_allclose(raw65, np.full(65, 6.0))

    # Single-element input
    (raw65_one,) = f65_raw(np.array([4.5]))
    np.testing.assert_allclose(raw65_one, np.full(65, 4.5))

    # Unseeded empty input raises ValueError
    with pytest.raises(ValueError, match="empty"):
      f65_raw(empty1)

    np.testing.assert_allclose(f65_axis_scalar(x2), x2.sum(axis=1))
    arr_out = f65_axis_array(x2)
    assert arr_out.shape == (3, 65)
    np.testing.assert_allclose(arr_out, np.broadcast_to(x2.sum(axis=1, keepdims=True), (3, 65)))

    bufs, counts = f65_axis_seeded(x2)
    assert bufs.shape == (3, 65)
    np.testing.assert_allclose(bufs, np.broadcast_to(2.0 + x2.sum(axis=1, keepdims=True), (3, 65)))
    np.testing.assert_array_equal(counts, [14, 14, 14])

    # Empty axis with seed
    ebufs, ecounts = f65_axis_seeded(empty_axis)
    assert ebufs.shape == (3, 65)
    np.testing.assert_allclose(ebufs, np.full((3, 65), 2.0))
    np.testing.assert_array_equal(ecounts, [10, 10, 10])

    # Zero leading lanes
    zbufs, zcounts = f65_axis_seeded(zero_lanes)
    assert zbufs.shape == (0, 65) and zcounts.shape == (0,)

    # 2D fixed-size array state (9x8 = 72 fields)
    val72, cnt72 = f72_2d_state(x1)
    assert np.isclose(val72, 6.0) and cnt72 == 3
    val72_e, cnt72_e = f72_2d_state(empty1)
    assert val72_e == 0.0 and cnt72_e == 0

    # Dynamic row slice matched against fixed-shape wide init
    got70 = f70_dynamic_rows(mat70)
    np.testing.assert_allclose(got70, mat70.sum(axis=0))


def test_issue_320_wide_fold_order_sensitive_and_purity():
  # Order-sensitive affine composition over 65-element vectors (130 scalar fields)
  def lift(v, i):
    return (np.full(65, np.int64(-1)), np.full(65, v + i))

  def compose(left, right):
    return (right[0] * left[0], right[0] * left[1] + right[1])

  @par.jit
  def run(x):
    return par.fold(
      lift,
      compose,
      x,
      init=(np.full(65, np.int64(2)), np.full(65, np.int64(7))),
      axis=1,
      indexed=True,
      emit=lambda pair: pair[1][64],
    )

  x = np.arange(20, dtype=np.int64).reshape(4, 5)
  expected = np.full(4, 7, dtype=np.int64)
  for j in range(5):
    expected = -expected + x[:, j] + j
  with par.options(verify=True):
    np.testing.assert_array_equal(run(x), expected)

  # Purity check on wide fold rejects scatter side effects
  @par.jit
  def impure_wide(arr):
    return dsl.fold(
      lambda v: (np.full(65, v) + dsl.iscatter(3, np.arange(3), np.ones(3))[0],),
      lambda a, b: (a[0] + b[0],),
      arr,
      emit=lambda s: s[0][0],
    )

  with pytest.raises(UnsupportedError, match="pure"):
    impure_wide(np.array([1.0, 2.0]))


# ---------------------------------------------------------------------------
# Issue #326: Nested tuple and record payloads in map
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_326_map_nested_tuples_and_records(backend):
  @par.jit
  def mapped_nested_tuple(x):
    return par.map(lambda v: (v, (v * v, v + 1.0)), x)

  @par.jit
  def mapped_deep_tuple(x):
    return par.map(lambda v: ((v, v + 1.0), ((v * 2.0, v * 3.0), v * 4.0)), x)

  @par.jit
  def mapped_nested_records(x):
    return par.map(lambda v: Pair(v, OuterStats(v + 1.0, InnerStats(v * v, np.int64(1)))), x)

  @par.jit
  def mapped_mixed_scalar_and_array(x):
    return par.map(lambda v: (v, (np.full(3, v), Moments(v * 2.0, np.full(2, v + 1.0)))), x)

  @par.jit
  def mapped_2d(mat):
    return par.map(lambda row: (np.sum(row), (row[0], row * 2.0)), mat, axis=0)

  x = np.array([0.1, 0.2, 0.3], dtype=np.float64)
  empty = np.array([], dtype=np.float64)
  mat = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)

  with par.options(backend=backend, verify=True):
    a, (b, c) = mapped_nested_tuple(x)
    np.testing.assert_allclose(a, x)
    np.testing.assert_allclose(b, x * x)
    np.testing.assert_allclose(c, x + 1.0)

    ea, (eb, ec) = mapped_nested_tuple(empty)
    assert ea.shape == (0,) and eb.shape == (0,) and ec.shape == (0,)

    (d0, d1), ((d2, d3), d4) = mapped_deep_tuple(x)
    np.testing.assert_allclose(d0, x)
    np.testing.assert_allclose(d1, x + 1.0)
    np.testing.assert_allclose(d2, x * 2.0)
    np.testing.assert_allclose(d3, x * 3.0)
    np.testing.assert_allclose(d4, x * 4.0)

    rec = mapped_nested_records(x)
    assert type(rec) is Pair and type(rec.second) is OuterStats and type(rec.second.inner) is InnerStats
    np.testing.assert_allclose(rec.first, x)
    np.testing.assert_allclose(rec.second.total, x + 1.0)
    np.testing.assert_allclose(rec.second.inner.sq, x * x)
    np.testing.assert_array_equal(rec.second.inner.count, [1, 1, 1])

    rec_e = mapped_nested_records(empty)
    assert type(rec_e) is Pair and type(rec_e.second) is OuterStats and type(rec_e.second.inner) is InnerStats
    assert rec_e.first.shape == (0,) and rec_e.second.inner.count.dtype == np.int64

    s_out, (arr3, mom) = mapped_mixed_scalar_and_array(x)
    assert type(mom) is Moments
    np.testing.assert_allclose(s_out, x)
    assert arr3.shape == (3, 3)
    np.testing.assert_allclose(arr3, np.repeat(x[:, None], 3, axis=1))
    np.testing.assert_allclose(mom.s1, x * 2.0)
    assert mom.s2.shape == (3, 2)
    np.testing.assert_allclose(mom.s2, np.repeat((x + 1.0)[:, None], 2, axis=1))

    es_out, (earr3, emom) = mapped_mixed_scalar_and_array(empty)
    assert type(emom) is Moments
    assert es_out.shape == (0,) and earr3.shape == (0, 3) and emom.s1.shape == (0,) and emom.s2.shape == (0, 2)

    row_sums, (firsts, doubled) = mapped_2d(mat)
    np.testing.assert_allclose(row_sums, [3.0, 7.0])
    np.testing.assert_allclose(firsts, [1.0, 3.0])
    np.testing.assert_allclose(doubled, mat * 2.0)


def test_issue_326_map_errors_preserved():
  @par.jit
  def empty_tuple(x):
    return par.map(lambda v: (), x)

  @par.jit
  def bad_leaf(x):
    return par.map(lambda v: (v, (v, "bad")), x)

  with pytest.raises(UnsupportedError, match="empty tuple"):
    empty_tuple(np.array([1.0, 2.0]))
  with pytest.raises(TypeInferenceError, match="scalars or arrays"):
    bad_leaf(np.array([1.0, 2.0]))
