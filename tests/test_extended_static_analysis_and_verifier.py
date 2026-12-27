"""Tests for extended zero-runtime-cost static analysis, symbolic/bounded model checking,
AD partial derivative soundness verification, and real aliasing/loop-cost regressions."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import parakeet as par
from parakeet.transforms.contracts import (
  audit_ad_partials_soundness,
  audit_backend_stmt_coverage,
  audit_bounds_and_algebra_soundness,
  audit_delayed_roots_and_cost,
  audit_id_memo_pinning,
  audit_prim_op_coverage,
  audit_rtcall_runtime_symbols,
  audit_ssa_visitor_completeness,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Clean codebase verification for every extended offline audit
# ---------------------------------------------------------------------------


def test_extended_static_audits_clean():
  assert audit_ssa_visitor_completeness() == []
  assert audit_backend_stmt_coverage() == []
  assert audit_prim_op_coverage() == []
  assert audit_rtcall_runtime_symbols() == []
  assert audit_ad_partials_soundness() == []
  assert audit_delayed_roots_and_cost() == []
  assert audit_id_memo_pinning() == []
  assert audit_bounds_and_algebra_soundness() == []


# ---------------------------------------------------------------------------
# 2. Fault-injection tests proving each AST audit catches real bug classes
# ---------------------------------------------------------------------------


def test_audit_delayed_roots_and_cost_catches_injected_bugs(tmp_path: Path):
  lib_dir = tmp_path / "lib"
  lib_dir.mkdir()
  (lib_dir / "bad_delayed.py").write_text(
    """
def f(el, arr):
  def _body(ix):
    return el.elem(arr, ix)
  return el.delayed(arr.shape, arr.elt, _body)

def g(el, arr):
  def _loop_body(ix):
    return _searchsorted_scalar(el, arr, ix)
  return el.delayed(arr.shape, arr.elt, _loop_body, roots=(arr,), cost=8)
""",
    encoding="utf-8",
  )
  errs = audit_delayed_roots_and_cost(root_dir=tmp_path)
  assert any("without passing roots=" in e for e in errs), errs
  assert any("cost <= CHEAP_COST" in e for e in errs), errs


def test_audit_id_memo_pinning_catches_direct_and_aliased_id_keys(tmp_path: Path):
  tr_dir = tmp_path / "transforms"
  tr_dir.mkdir()
  (tr_dir / "bad_memo.py").write_text(
    """
def rebuild(a, b):
  return Prim("add", (a, b), a.type)

def direct_leak(e, memo):
  val = 42
  memo[id(e)] = val
  return val

def aliased_leak(e, cache):
  eid = id(e)
  ok = True
  cache[eid] = ok
  return ok

def pinned_safe(e, memo):
  eid = id(e)
  ok = True
  memo[eid] = (e, ok)
  return ok
""",
    encoding="utf-8",
  )
  errs = audit_id_memo_pinning(root_dir=tmp_path)
  assert any("direct_leak" in e for e in errs), errs
  assert any("aliased_leak" in e for e in errs), errs
  assert not any("pinned_safe" in e for e in errs), errs


def test_audit_rtcall_runtime_symbols_catches_undefined_symbol(tmp_path: Path):
  tr_dir = tmp_path / "transforms"
  be_dir = tmp_path / "backends"
  tr_dir.mkdir()
  be_dir.mkdir()
  (be_dir / "runtime_c.py").write_text("parakeet_known_helper()\n", encoding="utf-8")
  (tr_dir / "bad_rtcall.py").write_text(
    """
def emit():
  a = ir.RtCall("known_helper", (), Int64, pure=True)
  b = ir.RtCall("missing_runtime_symbol_xyz", (), Int64, pure=True)
  return a, b
""",
    encoding="utf-8",
  )
  errs = audit_rtcall_runtime_symbols(root_dir=tmp_path)
  assert len(errs) == 1
  assert "missing_runtime_symbol_xyz" in errs[0]


# ---------------------------------------------------------------------------
# 3. Regression tests for aliasing / loop-cost / bounds bugs caught by audits
# ---------------------------------------------------------------------------


@par.jit
def _quantile_then_mutate(a, q):
  out = np.quantile(a, q)
  q[0] = 0.99
  a[0] = 999.0
  return out


@par.jit
def _select_dynamic_then_mutate(conds, choices, default):
  out = np.select(conds, choices, default=default)
  conds[0, 0] = False
  choices[0, 0] = 999.0
  return out + out * 0.5


@par.jit
def _sorted_reverse_then_mutate(x):
  out = sorted(x, reverse=True)
  x[0] = -999.0
  return out


@par.jit
def _unique_then_mutate(x):
  out = np.unique(x)
  x[0] = -999
  return out


@par.jit
def _tiled_clamped_copy(x):
  n = x.shape[0]
  out = np.empty(n, dtype=np.float64)
  nblocks = (n + 3) // 4
  for b in range(nblocks):
    rem = n - 4 * b
    lim = 4 if 4 < rem else rem
    for t in range(lim):
      out[4 * b + t] = x[4 * b + t] * 2.0 + 1.0
  return out


def test_delayed_roots_aliasing_fixes():
  a = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
  q = np.array([0.25, 0.5, 0.75], dtype=np.float64)
  expected_q = np.quantile(a.copy(), q.copy())
  with par.options(verify_contracts=True):
    got_q = np.asarray(_quantile_then_mutate(a.copy(), q.copy()))
  np.testing.assert_allclose(got_q, expected_q, rtol=1e-12, atol=1e-12)

  conds = np.array([[True, False, True, False], [False, True, False, False]])
  choices = np.array([[10.0, 20.0, 30.0, 40.0], [1.0, 2.0, 3.0, 4.0]], dtype=np.float64)
  expected_sel = np.select(conds.copy(), choices.copy(), default=-5.0) * 1.5
  with par.options(verify_contracts=True):
    got_sel = np.asarray(_select_dynamic_then_mutate(conds.copy(), choices.copy(), -5.0))
  np.testing.assert_allclose(got_sel, expected_sel, rtol=1e-12, atol=1e-12)

  xs = np.array([3.0, 1.0, 4.0, 1.5, 2.0], dtype=np.float64)
  with par.options(verify_contracts=True):
    got_sr = np.asarray(_sorted_reverse_then_mutate(xs.copy()))
  np.testing.assert_allclose(got_sr, np.sort(xs)[::-1], rtol=1e-12, atol=1e-12)

  xi = np.array([5, 2, 5, 1, 3, 2], dtype=np.int64)
  with par.options(verify_contracts=True):
    got_uq = np.asarray(_unique_then_mutate(xi.copy()))
  np.testing.assert_array_equal(got_uq, np.unique(xi))


@pytest.mark.parametrize("n", [0, 1, 3, 4, 5, 13, 17])
def test_tiled_clamped_bounds_proof_and_parity(n: int):
  x = np.arange(n, dtype=np.float64) - 2.5
  with par.options(verify_contracts=True):
    got = np.asarray(_tiled_clamped_copy(x))
  np.testing.assert_allclose(got, x * 2.0 + 1.0, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. End-to-end CLI smoke check for tools/self_check.py (static + fuzzer)
# ---------------------------------------------------------------------------


def test_self_check_cli_static_and_fuzzer(tmp_path: Path):
  env = dict(os.environ)
  env["PARAKEET_CACHE_DIR"] = str(tmp_path / "cache")
  res_static = subprocess.run(
    [sys.executable, str(REPO_ROOT / "tools" / "self_check.py"), "--static-only"],
    cwd=str(REPO_ROOT),
    env=env,
    capture_output=True,
    text=True,
    check=False,
  )
  assert res_static.returncode == 0, res_static.stdout + "\n" + res_static.stderr

  res_fuzz = subprocess.run(
    [sys.executable, str(REPO_ROOT / "tools" / "self_check.py"), "--fuzz", "4", "--seed", "1234"],
    cwd=str(REPO_ROOT),
    env=env,
    capture_output=True,
    text=True,
    check=False,
  )
  assert res_fuzz.returncode == 0, res_fuzz.stdout + "\n" + res_fuzz.stderr
  assert "PASS self_check" in res_fuzz.stdout
