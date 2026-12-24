"""Tests for copy-on-write _DirectBufState snapshotting in DirectSSAEmitter."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.frontend.ssa_emit import _DirectBufState, _DirectFunctionBuilder
from parakeet.ndtypes import BufType, Float32
from parakeet.ssa import ir as ssa
from parakeet.syntax import ir, ops


def test_cow_snapshot_shares_unmodified_and_isolates_mutations():
  """_snapshot() shares unmodified _DirectBufState records and isolates writes on _mut_buf()."""
  b = _DirectFunctionBuilder.__new__(_DirectFunctionBuilder)
  b._buf_cow_gen = 0
  b.var_to_ssa = {}
  b.var_subst = {}
  b.claimed_ir_vars = set()
  b.val_to_ir_var = {}
  b.defined_ir_bufs = set()
  b.synced_buf_vals = {}
  b.defined_ir_scalars = set()
  b.synced_scalar_vals = {}
  b.skipped_gc_inits = set()
  b.legacy_bufs = set()
  b.legacy_stmt_counts = {}
  b.materialized_bufs = set()
  b._aliased_origins = set()
  b.legacy_buf_aliases = {}

  ty = ssa.TensorType(Float32, (ops.const(4),))
  v0 = ssa.Val("v0", ty)
  v1 = ssa.Val("v1", ty)
  v2 = ssa.Val("v2", ty)
  v3 = ssa.Val("v3", ty)
  buf_a = ir.Var("a", BufType(Float32))
  buf_b = ir.Var("b", BufType(Float32))
  st_a = _DirectBufState(buf_var=buf_a, shape=(ops.const(4),), offset=ops.ZERO, strides=(ops.ONE,), current_val=v0)
  st_b = _DirectBufState(buf_var=buf_b, shape=(ops.const(4),), offset=ops.ZERO, strides=(ops.ONE,), current_val=v0)
  b.buf_states = {buf_a.uid: st_a, buf_b.uid: st_b}

  snap = b._snapshot()
  # Unmodified records are shared by identity (no O(N) deep-copy on _snapshot).
  assert snap[2][buf_a.uid] is st_a
  assert snap[2][buf_b.uid] is st_b

  # Mutating only buf_a via _mut_buf allocates a fresh copy and leaves snap + buf_b intact.
  b._mut_buf(buf_a.uid).current_val = v1
  assert b.buf_states[buf_a.uid] is not st_a
  assert b.buf_states[buf_a.uid].current_val is v1
  assert snap[2][buf_a.uid].current_val is v0
  assert b.buf_states[buf_b.uid] is st_b

  # Restoring snap twice (as in _emit_if then/else branches) must not corrupt snap on the first restore.
  b._restore(snap)
  assert b.buf_states[buf_a.uid].current_val is v0
  b._mut_buf(buf_a.uid).current_val = v2
  assert b.buf_states[buf_a.uid].current_val is v2
  assert snap[2][buf_a.uid].current_val is v0

  b._restore(snap)
  assert b.buf_states[buf_a.uid].current_val is v0
  b._mut_buf(buf_b.uid).current_val = v3
  assert snap[2][buf_b.uid].current_val is v0


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_branch_and_loop_in_place_buffer_mutations_match_numpy(backend):
  """In-place buffer mutations across nested if/else and while loops preserve branch isolation."""

  def fn(x, flag1, flag2, n_iters):
    a = x.copy()
    b = x * np.float32(2.0)
    if flag1 > 0:
      a[0] = a[0] + np.float32(10.0)
      if flag2 > 0:
        b[1] = b[1] - np.float32(5.0)
      else:
        a[2] = a[2] * np.float32(3.0)
    else:
      b[0] = b[0] + np.float32(7.0)
    i = 0
    while i < n_iters:
      if i % 2 == 0:
        a[i % 4] = a[i % 4] + np.float32(1.5)
      else:
        b[i % 4] = b[i % 4] - np.float32(0.5)
      i = i + 1
    return a + b

  compiled = par.jit(fn)
  x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
  for flag1 in (0, 1):
    for flag2 in (0, 1):
      expected = fn(x, flag1, flag2, 5)
      with par.options(backend=backend):
        actual = compiled(x, flag1, flag2, 5)
      np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
