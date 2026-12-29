"""Tests for O(1) IndexFacts invalidation, cached AST scans, unified PCH, and incremental parakeet_gemm.o."""

from __future__ import annotations

import ast
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import c as c_backend
from parakeet.backends import blas, runtime_c, toolchain
from parakeet.frontend import source as src_mod
from parakeet.ndtypes import Int64
from parakeet.syntax import ir, ops
from parakeet.transforms.analysis import IndexFacts


def test_index_facts_cow_reverse_dep_invalidation_exact():
  """Indexed _invalidate_var_refs drops stale dependent defs/eqs in child forks without mutating parent."""
  x = ir.Var("x", Int64)
  y = ir.Var("y", Int64)
  z = ir.Var("z", Int64)
  w = ir.Var("w", Int64)
  k = ir.Var("k", Int64)

  # Build a function with a mutable scalar `x`, dependent local `y = x + 1`, independent `z = k * 2`.
  body = [
    ir.Assign(x, ops.const(0)),
    ir.Assign(z, ops.imul(k, ops.const(2))),
    ir.Assign(y, ops.iadd(x, ops.const(1))),
    ir.Assign(w, ops.iadd(y, ops.const(3))),
    ir.Assign(x, ops.iadd(x, ops.const(1))),
  ]
  fn = ir.Function("f", [k], body, [], ir.Scope("fn"))
  parent = IndexFacts.from_function(fn)
  assert x.uid in parent.mutable
  assert z.uid in parent.defs
  assert y.uid not in parent.defs  # reads mutable x, excluded from function-wide pure defs

  # Simulate sequential loop-body recording on a forked child:
  child = parent.fork()
  child.record_stmt(ir.Assign(y, ops.iadd(x, ops.const(1))))
  child.record_equality(ops.iadd(x, ops.const(2)), ops.iadd(k, ops.const(2)))
  assert y.uid in child.defs
  assert y.uid not in parent.defs
  assert child.expr_eqs and not parent.expr_eqs

  # Reassigning x in child must drop y (which reads x) and the equality mentioning x,
  # while keeping independent z and leaving parent untouched.
  child.record_stmt(ir.Assign(x, ops.iadd(x, ops.const(1))))
  assert y.uid not in child.defs
  assert z.uid in child.defs
  assert not child.expr_eqs
  assert z.uid in parent.defs

  # Also test an initially-immutable variable becoming mutable dynamically in a child fork.
  child2 = parent.fork()
  a = ir.Var("a", Int64)
  b = ir.Var("b", Int64)
  child2.record_stmt(ir.Assign(a, ops.const(5)))
  child2.record_stmt(ir.Assign(b, ops.imul(a, ops.const(3))))
  assert a.uid in child2.defs and b.uid in child2.defs
  child2.record_stmt(ir.Assign(a, ops.const(7)))
  assert a.uid in child2.mutable
  assert a.uid not in child2.defs and b.uid not in child2.defs
  assert a.uid not in parent.mutable


def test_source_loads_outside_and_assigned_caches_exact():
  """Counter-based loads_outside and WeakKeyDictionary assigned/subscript caches match raw AST walks."""
  code = """
def sample(a, b, c):
  total = a
  for i in range(b):
    tmp = total + i
    a[i] = tmp
    for j in range(c):
      inner = tmp + j
      b[j] = inner
  return total + c
"""
  fn_node = ast.parse(code).body[0]
  assert isinstance(fn_node, ast.FunctionDef)
  fsrc = src_mod.FunctionSource(fn_node, "<test>", "sample")
  outer_for = fn_node.body[1]
  assert isinstance(outer_for, ast.For)
  inner_for = outer_for.body[2]
  assert isinstance(inner_for, ast.For)

  def _ref_outside(loop: ast.AST) -> frozenset[str]:
    inside = {id(n) for n in ast.walk(loop)}
    return frozenset(
      n.id for n in ast.walk(fn_node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and id(n) not in inside
    )

  for lp in (outer_for, inner_for):
    got1 = fsrc.loads_outside(lp)
    got2 = fsrc.loads_outside(lp)
    assert got1 == _ref_outside(lp)
    assert got2 is got1

  assert src_mod.assigned_names(outer_for.body) == frozenset({"tmp", "j", "inner"})
  assert src_mod.assigned_names(outer_for.body) == frozenset({"tmp", "j", "inner"})
  assert src_mod.subscript_assigned_names(outer_for.body) == frozenset({"a", "b"})
  assert src_mod.subscript_assigned_names(inner_for.body) == frozenset({"b"})


@pytest.mark.skipif(sys.platform == "win32", reason="unified PCH and incremental gemm.o require ELF or Mach-O")
def test_unified_pch_incremental_gemm_obj_and_shared_worker_key(tmp_path, monkeypatch):
  """GEMM and non-GEMM modules share one -O3 PCH, one pool.o, one worker tc key, and build incremental gemm.o."""
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  tc = toolchain.get_toolchain()
  if tc.kind not in ("gcc", "clang"):
    pytest.skip("requires gcc or clang")

  core_dir = tmp_path / "core"
  pch_base, objs_base = toolchain._module_support(tc, runtime_c.PRELUDE, uses_gemm=False)
  assert pch_base is not None and len(objs_base) == 1
  (pool_obj,) = core_dir.glob("parakeet_pool_*.o")
  pool_mtime = pool_obj.stat().st_mtime_ns
  assert not list(core_dir.glob("parakeet_gemm_*.o"))

  pch_gemm, objs_gemm = toolchain._module_support(tc, runtime_c.PRELUDE, uses_gemm=True)
  assert pch_gemm == pch_base, "GEMM and non-GEMM must share one single unified PCH"
  assert len(objs_gemm) == 2 and objs_gemm[0] == objs_base[0]
  assert pool_obj.stat().st_mtime_ns == pool_mtime, "parakeet_pool.o must not be rebuilt for uses_gemm=True"
  (gemm_obj,) = core_dir.glob("parakeet_gemm_*.o")
  assert gemm_obj.stat().st_size > 0
  assert toolchain._worker_tc_key(tc, uses_gemm=False) == toolchain._worker_tc_key(tc, uses_gemm=True)

  # Loop-free CPU GEMM wrapper builds cleanly at -O0 while executing GEMM/GEMV at -O3 in parakeet_gemm.o
  @par.jit
  def matvec_pair(a, b, v):
    return a @ (b @ v)

  rng = np.random.default_rng(725)
  a = rng.standard_normal((64, 64)).astype(np.float32)
  b = rng.standard_normal((64, 64)).astype(np.float32)
  v = rng.standard_normal(64).astype(np.float32)
  with par.options(backend="multicore", num_threads=4, blas=True, device_threshold=1):
    spec = matvec_pair.specialize(a, b, v)
    em = c_backend.HostEmitter(spec.function)
    em.module()
    if blas.available():
      assert not em.has_host_loops and em.uses_gemm
    np.testing.assert_allclose(np.asarray(matvec_pair(a, b, v)), a @ (b @ v), rtol=1e-4, atol=1e-5)
