"""Regression tests for v1.55.9 compiler bug fixes (#670, #661, #662, #663, #671)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.errors import CompileError
from parakeet.index import SortedIndex

# ---------------------------------------------------------------------------
# 1. #670 — Conditional / merged array alias mutations must not silently drop
# ---------------------------------------------------------------------------


@par.jit
def _alias_ifexp_local(n, flag):
  x = np.ones(n, dtype=np.float64)
  y = np.full(n, 2.0, dtype=np.float64)
  r = x if flag > 0 else y
  r[0] = 99.0
  return x[0], y[0]


@par.jit
def _alias_if_stmt_local(n, flag):
  x = np.ones(n, dtype=np.float64)
  y = np.full(n, 2.0, dtype=np.float64)
  if flag > 0:
    r = x
  else:
    r = y
  r[0] = 99.0
  return x[0], y[0]


@par.jit
def _alias_ifexp_param(x, flag):
  y = np.full(len(x), 2.0, dtype=np.float64)
  r = x if flag > 0 else y
  r[0] = 99.0
  return x[0], y[0]


@par.jit
def _alias_setslice(n, flag):
  x = np.ones(n, dtype=np.float64)
  y = np.full(n, 2.0, dtype=np.float64)
  r = x if flag > 0 else y
  r[:] = 55.0
  return x[0], x[n - 1], y[0]


@par.jit
def _alias_view_slice(n, flag):
  x = np.ones(n, dtype=np.float64)
  y = np.full(n, 2.0, dtype=np.float64)
  r = x[1:3] if flag > 0 else y[1:3]
  r[0] = 77.0
  return x[1], y[1]


@par.jit
def _alias_scatter(n, flag):
  x = np.ones(n, dtype=np.float64)
  y = np.full(n, 2.0, dtype=np.float64)
  r = x if flag > 0 else y
  idx = np.array([0, 2, 0], dtype=np.int64)
  np.add.at(r, idx, 5.0)
  return x[0], x[2], y[0]


@par.jit
def _alias_3way(n, sel):
  x = np.ones(n, dtype=np.float64)
  y = np.full(n, 2.0, dtype=np.float64)
  z = np.full(n, 3.0, dtype=np.float64)
  if sel == 0:
    r = x
  elif sel == 1:
    r = y
  else:
    r = z
  r[1] = 42.0
  return x[1], y[1], z[1]


@par.jit
def _alias_loop_rebind(n):
  x = np.ones(n, dtype=np.float64)
  y = np.full(n, 2.0, dtype=np.float64)
  r = x
  for i in range(2):
    r[i] = 88.0
    r = y
  return x[0], x[1], y[0], y[1]


@par.jit
def _alias_readonly_stays_ssa(n, flag):
  x = np.ones(n, dtype=np.float64)
  y = np.full(n, 2.0, dtype=np.float64)
  r = x if flag > 0 else y
  return float(np.sum(r))


def test_670_conditional_array_alias_mutations():
  assert _alias_ifexp_local(4, 1) == (99.0, 2.0)
  assert _alias_ifexp_local(4, 0) == (1.0, 99.0)

  assert _alias_if_stmt_local(4, 1) == (99.0, 2.0)
  assert _alias_if_stmt_local(4, 0) == (1.0, 99.0)

  x_in = np.ones(4, dtype=np.float64)
  assert _alias_ifexp_param(x_in, 1) == (99.0, 2.0)
  assert x_in[0] == 99.0
  x_in2 = np.ones(4, dtype=np.float64)
  assert _alias_ifexp_param(x_in2, 0) == (1.0, 99.0)
  assert x_in2[0] == 1.0

  assert _alias_setslice(4, 1) == (55.0, 55.0, 2.0)
  assert _alias_setslice(4, 0) == (1.0, 1.0, 55.0)

  assert _alias_view_slice(4, 1) == (77.0, 2.0)
  assert _alias_view_slice(4, 0) == (1.0, 77.0)

  assert _alias_scatter(4, 1) == (11.0, 6.0, 2.0)
  assert _alias_scatter(4, 0) == (1.0, 1.0, 12.0)

  assert _alias_3way(4, 0) == (42.0, 2.0, 3.0)
  assert _alias_3way(4, 1) == (1.0, 42.0, 3.0)
  assert _alias_3way(4, 2) == (1.0, 2.0, 42.0)

  assert _alias_loop_rebind(4) == (88.0, 1.0, 2.0, 88.0)

  # Read-only conditional selection stays cleanly on the pure SSA path
  assert _alias_readonly_stays_ssa(4, 1) == 4.0
  assert _alias_readonly_stays_ssa(4, 0) == 8.0


# ---------------------------------------------------------------------------
# 2. #661 — par.grad and par.jvp through np.searchsorted
# ---------------------------------------------------------------------------


def _searchsorted_vec_loss(bins, w, x):
  idx = np.searchsorted(bins, x)
  return np.sum(w[idx] * x)


def _searchsorted_right_loss(bins, w, x):
  idx = np.searchsorted(bins, x, side="right")
  return np.sum(w[idx] * (x * x))


def _searchsorted_scalar_loss(bins, w, x):
  idx = np.searchsorted(bins, x)
  return w[idx] * x


def _searchsorted_with_sorter(bins, sorter, w, x):
  idx = np.searchsorted(bins, x, sorter=sorter)
  return np.sum(w[idx] * x)


def test_661_grad_and_jvp_through_searchsorted():
  bins = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
  w = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
  x = np.array([0.5, 1.5, 2.5], dtype=np.float64)

  g_bins, g_w, g_x = par.grad(_searchsorted_vec_loss, wrt=(0, 1, 2))(bins, w, x)
  np.testing.assert_allclose(g_bins, np.zeros_like(bins))
  np.testing.assert_allclose(g_w, np.array([0.0, 0.5, 1.5, 2.5, 0.0]))
  np.testing.assert_allclose(g_x, np.array([20.0, 30.0, 40.0]))

  # side="right" at exact bin boundaries
  x_eq = np.array([0.0, 1.0, 2.0], dtype=np.float64)
  val, (gw_r, gx_r) = par.value_and_grad(_searchsorted_right_loss, wrt=(1, 2))(bins, w, x_eq)
  # indices for side="right" are [1, 2, 3] -> w = [20, 30, 40], x^2 = [0, 1, 4]
  assert np.isclose(float(val), 20.0 * 0.0 + 30.0 * 1.0 + 40.0 * 4.0)
  np.testing.assert_allclose(gw_r, np.array([0.0, 0.0, 1.0, 4.0, 0.0]))
  np.testing.assert_allclose(gx_r, np.array([0.0, 60.0, 160.0]))

  # Scalar searchsorted grad
  gs_b, gs_w, gs_x = par.grad(_searchsorted_scalar_loss, wrt=(0, 1, 2))(bins, w, 1.5)
  np.testing.assert_allclose(gs_b, np.zeros_like(bins))
  np.testing.assert_allclose(gs_w, np.array([0.0, 0.0, 1.5, 0.0, 0.0]))
  assert np.isclose(float(gs_x), 30.0)

  # Sorter argument
  unsorted_bins = np.array([2.0, 0.0, 3.0, 1.0], dtype=np.float64)
  sorter = np.argsort(unsorted_bins)
  gw_s, gx_s = par.grad(_searchsorted_with_sorter, wrt=(2, 3))(unsorted_bins, sorter, w, x)
  np.testing.assert_allclose(gw_s, np.array([0.0, 0.5, 1.5, 2.5, 0.0]))
  np.testing.assert_allclose(gx_s, np.array([20.0, 30.0, 40.0]))

  # Forward-mode JVP
  primal, tangent = par.jvp(
    _searchsorted_vec_loss,
    (bins, w, x),
    (np.ones_like(bins), np.ones_like(w), np.ones_like(x)),
  )
  assert np.isclose(float(primal), 155.0)
  assert np.isclose(float(tangent), 94.5)


# ---------------------------------------------------------------------------
# 3. #662 — Walrus := in filtered comprehensions and short-circuit if/while
# ---------------------------------------------------------------------------


@par.jit
def _walrus_comp_runtime(x):
  return np.array([y * 2.0 for xi in x if (y := xi + 1.0) > 0.0])


@par.jit
def _walrus_comp_multi_if(x):
  return np.array([y + z for xi in x if (y := xi + 1.0) > 0.0 if (z := y * 2.0) < 6.0])


@par.jit
def _walrus_comp_static():
  return np.array([y * 2 for xi in (-2, -1, 0, 1, 2) if (y := xi + 1) > 0])


@par.jit
def _walrus_dict_comp(x):
  d = {y: y * 10 for xi in x if (y := xi + 1) > 0}
  return np.sum(d.keys()), np.sum(d.values())


@par.jit
def _walrus_if_and(x):
  if len(x) > 0 and (y := x[0] * 2.0) > 0.0:
    return y + 1.0
  return -1.0


@par.jit
def _walrus_if_and_chain(x):
  if len(x) > 0 and (y := x[0] + 1.0) > 0.0 and (z := y * 3.0) < 20.0:
    return y + z
  return -1.0


@par.jit
def _walrus_if_and_merge_after(x):
  if len(x) > 0 and (y := x[0] * 2.0) > 0.0:
    bonus = 10.0
  else:
    y = -5.0
    bonus = 0.0
  return y + bonus


@par.jit
def _walrus_if_not_guard(x):
  if not (len(x) > 0 and (y := x[0] * 2.0) > 0.0):
    return -1.0
  return y + 1.0


@par.jit
def _walrus_if_or_else(flag, x):
  if flag > 0 or (y := x * 2.0) > 10.0:
    return 1.0
  else:
    return y


@par.jit
def _walrus_if_and_array(x):
  if len(x) > 0 and float(np.sum(v := x * 2.0)) > 0.0:
    return v[0]
  return -1.0


@par.jit
def _walrus_if_and_bad_else(x):
  if len(x) > 0 and (y := x[0]) > 0.0:
    return y
  return y  # Must still fail: y is not defined on every path


@par.jit
def _walrus_while_and(x):
  i = 0
  s = 0.0
  while i < len(x) and (y := x[i]) > 0.0:
    s += y
    i += 1
  return s


@par.jit
def _walrus_while_and_chain(x):
  i = 0
  s = 0.0
  while i < len(x) and (y := x[i]) > 0.0 and (z := y * 2.0) < 10.0:
    s += z
    i += 1
  return s


def test_662_walrus_comprehensions_and_short_circuit():
  arr = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
  np.testing.assert_allclose(_walrus_comp_runtime(arr), [2.0, 4.0, 6.0])
  np.testing.assert_allclose(_walrus_comp_multi_if(arr), [3.0, 6.0])
  np.testing.assert_array_equal(_walrus_comp_static(), [2, 4, 6])
  assert _walrus_dict_comp(np.array([-2, -1, 0, 1, 2], dtype=np.int64)) == (6, 60)

  assert _walrus_if_and(np.array([3.0, 4.0])) == 7.0
  assert _walrus_if_and(np.array([-3.0, 4.0])) == -1.0
  assert _walrus_if_and(np.array([], dtype=np.float64)) == -1.0

  assert _walrus_if_and_chain(np.array([2.0])) == 12.0  # y=3, z=9 -> 12
  assert _walrus_if_and_chain(np.array([10.0])) == -1.0  # y=11, z=33 >= 20

  assert _walrus_if_and_merge_after(np.array([3.0])) == 16.0
  assert _walrus_if_and_merge_after(np.array([-3.0])) == -5.0
  assert _walrus_if_and_merge_after(np.array([], dtype=np.float64)) == -5.0

  assert _walrus_if_not_guard(np.array([3.0])) == 7.0
  assert _walrus_if_not_guard(np.array([], dtype=np.float64)) == -1.0

  assert _walrus_if_or_else(1, 3.0) == 1.0
  assert _walrus_if_or_else(0, 6.0) == 1.0
  assert _walrus_if_or_else(0, 3.0) == 6.0

  assert _walrus_if_and_array(np.array([3.0, 4.0])) == 6.0
  assert _walrus_if_and_array(np.array([], dtype=np.float64)) == -1.0

  with pytest.raises(CompileError):
    _walrus_if_and_bad_else(np.array([1.0, 2.0]))

  assert _walrus_while_and(np.array([1.0, 2.0, -1.0, 5.0])) == 3.0
  assert _walrus_while_and(np.array([], dtype=np.float64)) == 0.0
  assert _walrus_while_and_chain(np.array([1.0, 4.0, 6.0, 2.0])) == 10.0


# ---------------------------------------------------------------------------
# 4. #663 — SortedIndex / runtime dict comprehension .keys()/.values()/.items()
# ---------------------------------------------------------------------------


@par.jit
def _dictcomp_methods(keys, vals):
  d = {keys[i]: vals[i] for i in range(len(keys))}
  sk = np.sum(d.keys())
  sv = np.sum(d.values())
  tot = 0.0
  for k, v in d.items():
    tot += k * v
  k_loop = 0
  for k in d:
    k_loop += k
  return sk, sv, tot, k_loop, len(d), bool(d)


@par.jit
def _sorted_index_input_methods(si):
  # Attribute reads (.keys / .values) and method calls (.keys() / .values() / .items()) must both work
  attr_sum = np.sum(si.keys) + np.sum(si.values)
  meth_sum = np.sum(si.keys()) + np.sum(si.values())
  dot = 0.0
  for k, v in si.items():
    dot += k * v
  return attr_sum, meth_sum, dot, np.sum(sorted(si))


def test_663_sorted_index_and_dictcomp_methods():
  keys = np.array([3, 1, 2, 1], dtype=np.int64)
  vals = np.array([30.0, 5.0, 20.0, 10.0], dtype=np.float64)  # key 1 overwritten by last -> 10.0
  sk, sv, tot, k_loop, n, nonempty = _dictcomp_methods(keys, vals)
  assert (sk, sv, tot, k_loop, n, nonempty) == (6, 60.0, 140.0, 6, 3, True)

  si = SortedIndex.from_unsorted(np.array([2, 1, 3], dtype=np.int64), np.array([20.0, 10.0, 30.0]))
  attr_sum, meth_sum, dot, s_sum = _sorted_index_input_methods(si)
  assert (attr_sum, meth_sum, dot, s_sum) == (66.0, 66.0, 140.0, 6)


# ---------------------------------------------------------------------------
# 5. #671 — Empty {} and dynamic-key local runtime dict promotion & methods
# ---------------------------------------------------------------------------


@par.jit
def _local_dict_count_and_sum(keys, vals):
  d = {}
  for i in range(len(keys)):
    k = keys[i]
    d[k] = d.get(k, 0.0) + vals[i]
  total = 0.0
  for i in range(len(keys)):
    total += d[keys[i]]
  return total, len(d), bool(d)


@par.jit
def _local_dict_widen_int_to_float(keys, vals):
  d = {}
  for i in range(len(keys)):
    k = keys[i]
    d[k] = d.get(k, 0) + vals[i]
  return np.sum(d.values())


@par.jit
def _local_dict_in_and_augassign(keys, vals):
  d = dict()
  for i in range(len(keys)):
    k = keys[i]
    if k in d:
      d[k] += vals[i]
    else:
      d[k] = vals[i]
  dot = 0.0
  for k, v in d.items():
    dot += k * v
  return dot, np.sum(sorted(d)), len(d)


@par.jit
def _local_dict_int_literal(x):
  d = {1: 10.0, 2: 20.0, 3: 30.0}
  total = 0.0
  for i in range(len(x)):
    total += d.get(x[i], -1.0)
  return total


@par.jit
def _local_dict_tuple_keys(n):
  d = {}
  for i in range(n):
    for j in range(n):
      d[(i, j)] = float(i * 10 + j)
  total = 0.0
  for i in range(n):
    total += d[(i, n - 1 - i)]
  return total, len(d)


@par.jit
def _local_dict_pop_del_clear(keys, vals):
  d = {}
  for i in range(len(keys)):
    d[keys[i]] = vals[i]
  v1 = d.pop(keys[0])
  v_miss = d.pop(-999, -1.0)
  del d[keys[1]]
  rem_len = len(d)
  # Re-insert into tombstone slot
  d[keys[0]] = 123.0
  re_val = d[keys[0]]
  d.clear()
  return v1, v_miss, rem_len, re_val, len(d), bool(d)


@par.jit
def _local_dict_return_python_dict(keys, vals):
  d = {}
  for i in range(len(keys)):
    k = keys[i]
    d[k] = d.get(k, 0.0) + vals[i]
  return d


@par.jit
def _local_dict_missing_key(keys):
  d = {1: 10.0}
  return d[keys[0]]


@par.jit
def _static_str_dict_unchanged(x):
  d = {}
  d["a"] = x + 1.0
  d["b"] = x * 2.0
  return d["a"] + d.get("b", 0.0)


def test_671_local_runtime_dict_promotion_and_ops():
  keys = np.array([10, 20, 10, 30], dtype=np.int64)
  vals = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
  assert _local_dict_count_and_sum(keys, vals) == (14.0, 3, True)

  # Widening from default=0 (int) to float
  assert np.isclose(float(_local_dict_widen_int_to_float(keys, vals)), 10.0)

  # dict() + `in` before first write + += + items() + sorted()
  dot, sk, n = _local_dict_in_and_augassign(keys, vals)
  assert (dot, sk, n) == (10 * 4.0 + 20 * 2.0 + 30 * 4.0, 60, 3)

  # Non-string dict literal
  assert _local_dict_int_literal(np.array([1, 2, 5, 3], dtype=np.int64)) == 59.0

  # Large dict triggering multiple _grow() doublings + negative/zero keys
  big_keys = np.arange(-150, 350, dtype=np.int64)
  big_vals = np.ones(len(big_keys), dtype=np.float64) * 2.5
  tot_b, len_b, nonempty_b = _local_dict_count_and_sum(big_keys, big_vals)
  assert len_b == 500
  assert nonempty_b is True
  assert np.isclose(float(tot_b), 500 * 2.5)

  # Tuple keys
  t_tot, t_len = _local_dict_tuple_keys(6)
  assert t_len == 36
  assert np.isclose(float(t_tot), sum(i * 10 + (5 - i) for i in range(6)))

  # pop, del, tombstone reuse, clear
  v1, v_miss, rem_len, re_val, after_clear, nonempty_clear = _local_dict_pop_del_clear(
    np.array([10, 20, 30], dtype=np.int64), np.array([1.5, 2.5, 3.5])
  )
  assert (v1, v_miss, rem_len, re_val, after_clear, nonempty_clear) == (1.5, -1.0, 1, 123.0, 0, False)

  # Returning runtime dict converts cleanly to Python dict
  py_d = _local_dict_return_python_dict(keys, vals)
  assert py_d == {10: 4.0, 20: 2.0, 30: 4.0}

  # Missing key raises KeyError
  with pytest.raises(KeyError):
    _local_dict_missing_key(np.array([99], dtype=np.int64))

  # Static string-keyed dicts continue working identically
  assert _static_str_dict_unchanged(5.0) == 16.0


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires a POSIX C++ toolchain")
def test_670_and_661_cuda_simulator_parity(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    assert _alias_setslice(8, 1) == (55.0, 55.0, 2.0)
    assert _alias_setslice(8, 0) == (1.0, 1.0, 55.0)
    bins = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    w = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
    x = np.array([0.5, 1.5, 2.5], dtype=np.float64)
    gw, gx = par.grad(_searchsorted_vec_loss, wrt=(1, 2))(bins, w, x)
    np.testing.assert_allclose(np.asarray(gw), np.array([0.0, 0.5, 1.5, 2.5, 0.0]))
    np.testing.assert_allclose(np.asarray(gx), np.array([20.0, 30.0, 40.0]))
