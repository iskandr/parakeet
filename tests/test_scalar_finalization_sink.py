"""Regression tests for ``sink_deferred_host_reads`` on GPU lowering."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.syntax import ir

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX C++ toolchain")


def _last_gpu_launch_idx(fn: ir.Function) -> int:
  last = -1
  for i, s in enumerate(fn.body):
    if any(isinstance(sub, (ir.ParLoop, ir.CallSub)) for sub in ir.walk_stmts([s])):
      last = i
  return last


def _host_read_indices(fn: ir.Function) -> list[int]:
  out = []
  for i, s in enumerate(fn.body):
    if isinstance(s, (ir.ParLoop, ir.CallSub)):
      continue
    if isinstance(s, ir.ForRange):
      if any(isinstance(x, ir.Load) for sub in ir.walk_stmts([s]) for e in ir.stmt_exprs(sub) for x in ir.walk_expr(e)):
        out.append(i)
    elif isinstance(s, ir.Assign) and any(isinstance(x, ir.Load) for x in ir.walk_expr(s.value)):
      out.append(i)
  return out


@pytest.fixture
def sim_cuda(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  return par.options(backend="cuda", device_threshold=1, verify=True)


def test_sink_scalar_loss_past_independent_gpu_work(sim_cuda):
  """A scalar reduction returned alongside independent array ops sinks past all ParLoops."""

  @par.jit
  def step(x, w):
    loss = np.sum(x * x) / float(x.shape[0])
    y = x * w + 1.0
    z = np.sin(y) + w * 0.5
    return loss, z

  rng = np.random.default_rng(0)
  x = rng.standard_normal(512).astype(np.float32)
  w = rng.standard_normal(512).astype(np.float32)

  with sim_cuda:
    spec = step.specialize(x, w)
    loss, z = step(x, w)

  fn = spec.function
  last_gpu = _last_gpu_launch_idx(fn)
  host_reads = _host_read_indices(fn)
  assert last_gpu >= 0
  assert host_reads, "expected host partial-combine ForRange for returned scalar"
  assert all(idx > last_gpu for idx in host_reads), f"host reads {host_reads} not sunk past last GPU launch {last_gpu}"

  ref_loss = float(np.sum(x * x) / x.shape[0])
  ref_z = np.sin(x * w + 1.0) + w * 0.5
  np.testing.assert_allclose(float(loss), ref_loss, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(np.asarray(z), ref_z, rtol=1e-5, atol=1e-5)


def test_sink_custom_user_combiner_past_gpu_work(sim_cuda):
  """Works for arbitrary user-defined associative combiners, not just built-in reductions."""

  def combine(a, b):
    return np.maximum(a, b) + np.log1p(np.exp(-np.abs(a - b)))

  @par.jit
  def f(x, w):
    lse = par.reduce(combine, x)
    out = x * w - 2.0
    return lse, out

  rng = np.random.default_rng(1)
  x = rng.standard_normal(256).astype(np.float32)
  w = rng.standard_normal(256).astype(np.float32)

  with sim_cuda:
    spec = f.specialize(x, w)
    lse, out = f(x, w)

  fn = spec.function
  last_gpu = _last_gpu_launch_idx(fn)
  host_reads = _host_read_indices(fn)
  assert host_reads and all(idx > last_gpu for idx in host_reads)

  ref_lse = float(np.log(np.sum(np.exp(x.astype(np.float64)))))
  np.testing.assert_allclose(float(lse), ref_lse, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(np.asarray(out), x * w - 2.0, rtol=1e-5, atol=1e-5)


def test_sink_respects_flow_dependence_into_later_gpu_kernel(sim_cuda):
  """When a later GPU kernel consumes the reduced scalar, the host read stops before it."""

  @par.jit
  def f(x, w):
    s = np.sum(x)
    y = w + s
    return s, y

  rng = np.random.default_rng(2)
  x = rng.standard_normal(256).astype(np.float32)
  w = rng.standard_normal(256).astype(np.float32)

  with sim_cuda:
    s, y = f(x, w)

  ref_s = float(np.sum(x))
  np.testing.assert_allclose(float(s), ref_s, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(np.asarray(y), w + ref_s, rtol=1e-5, atol=1e-5)


def test_sink_respects_buffer_mutation_barrier(sim_cuda):
  """A host load must never sink past a later mutation of the same buffer."""

  @par.jit
  def f(x):
    a = x.copy()
    first = a[0]
    a[0] = np.float32(999.0)
    b = a * np.float32(2.0)
    return first, b

  x = np.arange(128, dtype=np.float32) + np.float32(3.0)
  with sim_cuda:
    first, b = f(x)

  assert float(first) == 3.0
  assert float(np.asarray(b)[0]) == 1998.0
  assert float(np.asarray(b)[1]) == 8.0


def test_sink_multiple_independent_returned_scalars(sim_cuda):
  """Multiple independent scalar reductions all sink past subsequent GPU work."""

  @par.jit
  def f(x, y):
    s1 = np.sum(x)
    s2 = np.sum(y)
    z = (x + y) * np.float32(0.5)
    return s1, s2, z

  rng = np.random.default_rng(3)
  x = rng.standard_normal(256).astype(np.float32)
  y = rng.standard_normal(256).astype(np.float32)

  with sim_cuda:
    spec = f.specialize(x, y)
    s1, s2, z = f(x, y)

  fn = spec.function
  last_gpu = _last_gpu_launch_idx(fn)
  host_reads = _host_read_indices(fn)
  assert len(host_reads) >= 1 and all(idx > last_gpu for idx in host_reads)
  np.testing.assert_allclose(float(s1), float(np.sum(x)), rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(float(s2), float(np.sum(y)), rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(np.asarray(z), (x + y) * np.float32(0.5), rtol=1e-5, atol=1e-5)


def test_sink_stops_before_conditional_branch_using_scalar(sim_cuda):
  """A scalar read used in a branch condition stops before the branch."""

  @par.jit
  def f(x):
    s = np.sum(x)
    y = x * np.float32(2.0)
    if s > np.float32(0.0):
      z = y + np.float32(1.0)
    else:
      z = y - np.float32(1.0)
    return s, z

  x_pos = np.ones(128, dtype=np.float32)
  x_neg = -np.ones(128, dtype=np.float32)
  with sim_cuda:
    sp, zp = f(x_pos)
    sn, zn = f(x_neg)

  np.testing.assert_allclose(float(sp), 128.0)
  np.testing.assert_allclose(np.asarray(zp), np.full(128, 3.0, dtype=np.float32))
  np.testing.assert_allclose(float(sn), -128.0)
  np.testing.assert_allclose(np.asarray(zn), np.full(128, -3.0, dtype=np.float32))
