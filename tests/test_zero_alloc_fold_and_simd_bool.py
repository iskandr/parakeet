"""Tests for read-only zero-alloc folding and non-short-circuiting SIMD boolean lowering."""

from __future__ import annotations

import contextlib
import io
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.c import HostEmitter
from parakeet.ndtypes import Bool, BufType, Float32, Int8, Int64
from parakeet.syntax import ir
from parakeet.transforms.simplify import dead_code, fold_readonly_zero_allocs


def _emit_c_source(fn_jit, *args, backend="multicore") -> str:
  buf = io.StringIO()
  with par.options(backend=backend, num_threads=2, print_code=True):
    with contextlib.redirect_stdout(buf):
      fn_jit(*args)
  return buf.getvalue()


def _entry_section(c_source: str) -> str:
  idx = c_source.index("parakeet_entry(")
  return c_source[idx:]


def _body_section(c_source: str, name: str = "parakeet_body_0") -> str:
  idx = c_source.index(f"{name}(")
  end = c_source.index("\n}\n", idx)
  return c_source[idx : end + 3]


def test_encoded_array_equality_elides_zero_alloc_and_short_circuit():
  labels = ("blue", "silver", "ochre", "red")
  codes = np.random.default_rng(165).integers(-1, len(labels), size=1024, dtype=np.int8)
  valid = codes >= 0
  expected = codes == labels.index("silver")
  static = par.EncodedArray(codes, labels, valid, "u")

  @par.jit
  def matches(col):
    return col == "silver"

  c_src = _emit_c_source(matches, static, backend="multicore")
  entry = _entry_section(c_src)
  # No zero-initialized allocation (4th arg == 1) should remain in parakeet_entry
  assert "parakeet_alloc(rt, " in entry
  assert ", 1);" not in entry
  body = _body_section(c_src)
  assert " && " not in body
  assert " || " not in body
  assert " & " in body

  for backend in ("c", "multicore"):
    with par.options(backend=backend, num_threads=2):
      out = np.asarray(matches(static))
      np.testing.assert_array_equal(out, expected)


def test_encoded_array_equality_cuda_sim(monkeypatch):
  if sys.platform == "win32":
    pytest.skip("CUDA simulator requires a POSIX C++ toolchain")
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  labels = ("blue", "silver", "ochre", "red")
  codes = np.random.default_rng(7).integers(-1, len(labels), size=256, dtype=np.int8)
  valid = codes >= 0
  expected = codes == labels.index("silver")
  static = par.EncodedArray(codes, labels, valid, "u")

  @par.jit
  def matches(col):
    return col == "silver"

  with par.options(backend="cuda", device_threshold=1):
    out = np.asarray(matches(static))
    np.testing.assert_array_equal(out, expected)


def test_fold_readonly_zero_allocs_general_dtypes():
  @par.jit
  def add_zero_int(x):
    z = np.zeros(x.shape[0], dtype=np.int64)
    return z + x

  @par.jit
  def or_zero_bool(m):
    z = np.zeros(m.shape[0], dtype=np.bool_)
    return np.logical_or(z, m)

  @par.jit
  def add_zero_f32(x):
    z = np.zeros(x.shape[0], dtype=np.float32)
    return z + x

  xi = np.arange(64, dtype=np.int64)
  mb = np.array([i % 3 == 0 for i in range(64)], dtype=np.bool_)
  xf = np.linspace(-3.0, 3.0, 64, dtype=np.float32)

  for fn, arg, expected in ((add_zero_int, xi, xi), (or_zero_bool, mb, mb), (add_zero_f32, xf, xf)):
    c_src = _emit_c_source(fn, arg, backend="c")
    assert ", 1);" not in _entry_section(c_src)
    with par.options(backend="c"):
      np.testing.assert_array_equal(np.asarray(fn(arg)), expected)


def test_fold_readonly_zero_allocs_preserves_escaping_and_mutated():
  @par.jit
  def return_zeros(n):
    return np.zeros(n, dtype=np.float32)

  @par.jit
  def mutate_then_add(x):
    z = np.zeros(x.shape[0], dtype=np.int64)
    z[0] = 42
    return z + x

  with par.options(backend="c"):
    np.testing.assert_array_equal(np.asarray(return_zeros(16)), np.zeros(16, dtype=np.float32))
    x = np.arange(16, dtype=np.int64)
    expected = x.copy()
    expected[0] += 42
    np.testing.assert_array_equal(np.asarray(mutate_then_add(x)), expected)


def test_simd_bitwise_bool_for_array_logical_ops():
  @par.jit
  def both_in_range(a, b):
    return np.logical_and(a > 0.0, b < 5.0)

  @par.jit
  def either_flag(m1, m2):
    return np.logical_or(m1, m2)

  a = np.linspace(-2.0, 4.0, 512, dtype=np.float32)
  b = np.linspace(0.0, 10.0, 512, dtype=np.float32)
  m1 = a > 0.0
  m2 = b < 5.0

  c_and = _emit_c_source(both_in_range, a, b, backend="multicore")
  body_and = _body_section(c_and)
  assert " && " not in body_and
  assert " & " in body_and

  c_or = _emit_c_source(either_flag, m1, m2, backend="multicore")
  body_or = _body_section(c_or)
  assert " || " not in body_or
  assert " | " in body_or

  with par.options(backend="multicore", num_threads=2):
    np.testing.assert_array_equal(np.asarray(both_in_range(a, b)), np.logical_and(a > 0.0, b < 5.0))
    np.testing.assert_array_equal(np.asarray(either_flag(m1, m2)), np.logical_or(m1, m2))


def test_simd_bool_preserves_short_circuit_for_guarded_load_and_div():
  """Construct low-level IR with ForRange(simd=True) containing:
  (1) a bounds-guarded load ``(i < k) && (a[i] > 0)``
  (2) a zero-guarded division ``(d[i] != 0) && (x[i] / d[i] > 1)``
  (3) a local-var-guarded load ``in_bounds && (a[safe_pos] == 1)``
  and verify HostEmitter keeps ``&&`` for all three."""
  n_v = ir.Var("n", Int64)
  k_v = ir.Var("k", Int64)
  a_buf = ir.Var("a", BufType(Int8))
  a_off = ir.Var("a_off", Int64)
  d_buf = ir.Var("d", BufType(Float32))
  d_off = ir.Var("d_off", Int64)
  x_buf = ir.Var("x", BufType(Float32))
  x_off = ir.Var("x_off", Int64)
  out_buf = ir.Var("out", BufType(Bool))
  out_off = ir.Var("out_off", Int64)
  i_v = ir.Var("i", Int64)

  # Case 1: (i < k) and (a[i] == 1)
  guarded_load = ir.Prim(
    "and",
    (
      ir.Prim("lt", (i_v, k_v), Bool),
      ir.Prim("eq", (ir.Load(a_buf, i_v), ir.Const(1, Int8)), Bool),
    ),
    Bool,
  )
  # Case 2: (d[i] != 0.0) and (x[i] / d[i] > 1.0)
  guarded_div = ir.Prim(
    "and",
    (
      ir.Prim("ne", (ir.Load(d_buf, i_v), ir.Const(0.0, Float32)), Bool),
      ir.Prim(
        "gt",
        (ir.Prim("div", (ir.Load(x_buf, i_v), ir.Load(d_buf, i_v)), Float32), ir.Const(1.0, Float32)),
        Bool,
      ),
    ),
    Bool,
  )
  # Case 3: in_bounds = (i < k); safe_pos = select(in_bounds, i, 0); in_bounds and (a[safe_pos] == 1)
  inb_v = ir.Var("in_bounds", Bool)
  spos_v = ir.Var("safe_pos", Int64)
  guarded_local_load = ir.Prim(
    "and",
    (
      inb_v,
      ir.Prim("eq", (ir.Load(a_buf, spos_v), ir.Const(1, Int8)), Bool),
    ),
    Bool,
  )

  loop = ir.ForRange(
    i_v,
    ir.Const(0, Int64),
    n_v,
    ir.Const(1, Int64),
    [
      ir.Store(out_buf, i_v, guarded_load),
      ir.Store(out_buf, i_v, guarded_div),
      ir.Assign(inb_v, ir.Prim("lt", (i_v, k_v), Bool)),
      ir.Assign(spos_v, ir.Prim("select", (inb_v, i_v, ir.Const(0, Int64)), Int64)),
      ir.Store(out_buf, i_v, guarded_local_load),
    ],
    ir.Scope("loop"),
    simd=True,
  )
  fn = ir.Function(
    "guard_test",
    [
      ir.ArrayParam(a_buf, a_off, (n_v,), None),
      ir.ArrayParam(d_buf, d_off, (n_v,), None),
      ir.ArrayParam(x_buf, x_off, (n_v,), None),
      ir.ArrayParam(out_buf, out_off, (n_v,), None),
      k_v,
    ],
    [loop],
    [],
    ir.Scope("fn"),
  )
  c_src = HostEmitter(fn).module()
  assert _entry_section(c_src).count("&&") == 3


def test_fold_readonly_zero_allocs_ir_unit():
  """Direct IR test verifying zero-store zeroed Alloc folds and disappears under dead_code."""
  n_v = ir.Var("n", Int64)
  x_buf = ir.Var("x", BufType(Bool))
  x_off = ir.Var("x_off", Int64)
  z_buf = ir.Var("z", BufType(Bool))
  out_buf = ir.Var("out", BufType(Bool))
  i_v = ir.Var("i", Int64)
  fn_scope = ir.Scope("fn")
  fn_scope.owned.extend([z_buf, out_buf])
  body = [
    ir.Alloc(z_buf, n_v, zero=True),
    ir.Alloc(out_buf, n_v, zero=False),
    ir.IndexMap(
      (n_v,),
      (i_v,),
      [
        ir.Store(
          out_buf,
          i_v,
          ir.Prim("or", (ir.Load(z_buf, i_v), ir.Load(x_buf, i_v)), Bool),
        )
      ],
      ir.Scope("map"),
    ),
    ir.Incref(out_buf),
  ]
  fn = ir.Function(
    "f",
    [ir.ArrayParam(x_buf, x_off, (n_v,), None)],
    body,
    [ir.ArrayResult(out_buf, ir.Const(0, Int64), (n_v,), None, Bool)],
    fn_scope,
  )
  assert fold_readonly_zero_allocs(fn) is True
  dead_code(fn, None)
  allocs = [s for s in ir.walk_stmts(fn.body) if isinstance(s, ir.Alloc)]
  assert [a.var.uid for a in allocs] == [out_buf.uid]
  stores = [s for s in ir.walk_stmts(fn.body) if isinstance(s, ir.Store)]
  assert len(stores) == 1
  assert isinstance(stores[0].value, ir.Load) and stores[0].value.buf.uid == x_buf.uid


def test_sorted_index_empty_keys_safety():
  """Ensure empty SortedIndex lookup keeps short-circuit safety and does not fault."""
  idx = par.SortedIndex(np.array([], dtype=np.int64), np.array([], dtype=np.float64))
  queries = np.array([1, 2, 3, 4], dtype=np.int64)

  @par.jit
  def lookup(index, q):
    out = np.empty(q.shape[0], dtype=np.float64)
    for i in range(q.shape[0]):
      out[i] = index.get(q[i], -1.0)
    return out

  with par.options(backend="multicore", num_threads=2):
    res = np.asarray(lookup(idx, queries))
    np.testing.assert_array_equal(res, np.full(4, -1.0))
