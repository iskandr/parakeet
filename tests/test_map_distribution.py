"""Check rectangular map distribution through the public CUDA JIT entry point."""

import sys

import numpy as np
import pytest

import parakeet as par
from examples.algebraic_gallery import causal_attention_par, rbf_regression_comp
from parakeet.syntax import ir


@par.jit
def centered_distances(x, y):
  def center(row):
    values = np.array([np.sum((row + other) ** 2) for other in y])
    return values - np.max(values)

  return par.map(center, x)


@par.jit
def sum_centered_distances(x, y):
  def center(row):
    values = np.array([np.sum((row + other) ** 2) for other in y])
    return np.sum(values - np.max(values))

  return par.map(center, x)


def _check_cuda():
  from parakeet.backends.cuda import CudaDevice

  rng = np.random.default_rng(825)

  def normal(shape):
    return rng.normal(size=shape).astype(np.float32)

  def check(fn, args, scores, values):
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    expected = (weights / weights.sum(axis=-1, keepdims=True)) @ values
    device = CudaDevice.get()
    before = device.launches
    result = fn(*args)
    assert device.launches > before
    np.testing.assert_allclose(result, expected, rtol=4e-3, atol=4e-3)
    lowered = fn.trace_passes(*args)
    assert any(isinstance(s, ir.ParLoop) and s.monoidal_tile for s in ir.walk_stmts(lowered.body))

  with par.options(backend="cuda", device_threshold=1, device_fallback="error", tensor_cores=True):
    x, y, targets = normal((5, 4)), normal((17, 4)), normal((17, 3))
    gamma = np.float32(-0.3)
    check(rbf_regression_comp, (x, y, targets, gamma), ((x[:, None] - y) ** 2).sum(axis=-1) * gamma, targets)
    distances = ((x[:, None] + y) ** 2).sum(axis=-1)
    expected = distances - distances.max(axis=1, keepdims=True)
    before = CudaDevice.get().launches
    np.testing.assert_allclose(centered_distances(x, y), expected, atol=1e-5)
    assert CudaDevice.get().launches > before

    # A scalar result per row cannot justify a materialized all-pairs buffer.
    allocations = {}

    def inspect(stage, fn):
      if stage in ("normalize", "map distribution"):
        allocations[stage] = [s.var for s in fn.body if isinstance(s, ir.Alloc)]

    with par.options(device_fallback="silent"):
      sum_centered_distances.trace_passes(x, y, _trace=inspect)
    assert allocations["normalize"] == allocations["map distribution"]
    q, k, v = normal((2, 3, 7, 4)), normal((2, 3, 7, 4)), normal((2, 3, 7, 2))
    scores = (q @ k.swapaxes(-1, -2)) * np.float32(q.shape[-1] ** -0.5)
    check(causal_attention_par, (q, k, v), np.where(np.tri(7, dtype=bool), scores, -1e9), v)
    assert rbf_regression_comp(x[:0], y[:0], targets[:0], gamma).shape == (0, 3)
    with pytest.raises(ValueError, match="zero-size"):
      rbf_regression_comp(x, y[:0], targets[:0], gamma)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires a POSIX C++ toolchain")
def test_distributed_maps_cuda_sim(tmp_path):
  from tests.test_backends import run_script

  proc = run_script(
    tmp_path, "from tests.test_map_distribution import _check_cuda\n_check_cuda()", PARAKEET_CUDA_SIMULATE="1"
  )
  assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.skipif(par.available_backends().get("cuda") != "ok", reason="CUDA device required")
def test_distributed_maps_cuda_device():
  _check_cuda()


def _check_partial_tiles():
  from benchmarks.scientific_suite import nbody_comp
  from examples.algebraic_gallery import cross_entropy_par
  from parakeet.backends.cuda import CudaDevice
  from parakeet.transforms import map_distribution

  rng = np.random.default_rng(1631)
  pos = rng.normal(size=(7, 3)).astype("f")
  mass = rng.uniform(size=7).astype("f")
  delta = pos[None, :, :] - pos[:, None, :]
  radius2 = np.sum(delta**2, axis=-1) + 0.1
  force = (delta * (mass / (radius2 * np.sqrt(radius2)))[:, :, None]).sum(1)
  w = rng.normal(size=(3, 11)).astype("f")
  labels = np.array([0, -1, 2, 3, 4, 6, 5])
  logits = pos @ w
  ce = np.mean(np.logaddexp.reduce(logits, axis=1) - logits[np.arange(len(labels)), labels])
  pos_hi = rng.normal(size=(7, 12)).astype("f")
  delta_hi = pos_hi[None, :, :] - pos_hi[:, None, :]
  r2_hi = np.sum(delta_hi**2, axis=-1) + 0.1
  force_hi = (delta_hi * (mass / (r2_hi * np.sqrt(r2_hi)))[:, :, None]).sum(1)

  with pytest.MonkeyPatch.context() as patch, par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    implement = map_distribution._bounded_distribution
    patch.setattr(
      map_distribution, "_bounded_distribution", lambda *args, **kwargs: implement(*args[:-1], 80, **kwargs)
    )
    for fn, args, expected, min_launches in [
      (cross_entropy_par, (pos, w, labels), ce, 2),
      # D=3 nbody_comp fuses completely into 1 single-pass kernel (Issue #271);
      # D=12 still exercises bounded partial-tile workspace distribution (>= 2 launches).
      (nbody_comp, (pos, mass, np.float32(0.1)), force, 1),
      (nbody_comp, (pos_hi, mass, np.float32(0.1)), force_hi, 2),
    ]:
      before = CudaDevice.get().launches
      result = fn(*args)
      np.testing.assert_allclose(result, expected, rtol=2e-4, atol=1e-5)
      assert CudaDevice.get().launches - before >= min_launches
    labels[-1] = w.shape[1]
    with pytest.raises(IndexError):
      cross_entropy_par(pos, w, labels)
    assert nbody_comp(pos[:0], mass[:0], np.float32(0.1)).shape == (0, 3)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires a POSIX C++ toolchain")
def test_bounded_workspace_and_data_dependent_checks(tmp_path):
  from tests.test_backends import run_script

  proc = run_script(
    tmp_path,
    "from tests.test_map_distribution import _check_partial_tiles\n_check_partial_tiles()",
    PARAKEET_CUDA_SIMULATE="1",
  )
  assert proc.returncode == 0, proc.stdout + proc.stderr


def _check_private_recurrence_workspace():
  from benchmarks.diverse_suite import numpy_viterbi
  from benchmarks.graph_sequence_gpu import _numpy_dtw
  from examples.diverse_algorithms import dtw_batch_par, viterbi_batch_par
  from parakeet.backends.cuda import CudaDevice

  rng = np.random.default_rng(176)
  dtw = rng.normal(size=(5, 7)), rng.normal(size=(5, 7))
  hmm = rng.normal(size=3), rng.normal(size=(3, 3)), rng.normal(size=(5, 7, 3))
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    for fn, args, expected in [
      (dtw_batch_par, dtw, (_numpy_dtw(*dtw),)),
      (viterbi_batch_par, hmm, numpy_viterbi(*hmm)),
    ]:
      before = CudaDevice.get().launches
      value = fn(*args)
      assert CudaDevice.get().launches > before
      for actual, ref in zip(value if isinstance(value, tuple) else (value,), expected, strict=True):
        np.testing.assert_allclose(actual, ref, rtol=1e-10, atol=1e-12)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires a POSIX C++ toolchain")
def test_private_recurrence_workspace(tmp_path):
  from tests.test_backends import run_script

  proc = run_script(
    tmp_path,
    "from tests.test_map_distribution import _check_private_recurrence_workspace\n_check_private_recurrence_workspace()",
    PARAKEET_CUDA_SIMULATE="1",
  )
  assert proc.returncode == 0, proc.stdout + proc.stderr


def _check_conditional_private_buffers():
  from benchmarks.bio_head_to_head import _batched_gotoh_naive, _batched_myers, batched_kabsch_rmsd
  from benchmarks.bio_inputs import edit_rows
  from parakeet.backends.cuda import CudaDevice

  rng = np.random.default_rng(163)
  a, b = rng.integers(65, 69, (2, 3, 5), dtype=np.uint8)
  points = rng.normal(size=(3, 5, 3))
  ref = rng.normal(size=(5, 3))
  for fn, args in (
    (_batched_myers, (a, b)),
    (_batched_gotoh_naive, (a, b)),
    (edit_rows, (["", "AC", "AAA"], ["A", "AG", ""])),
    (batched_kabsch_rmsd, (points, ref)),
  ):
    expected = fn(*args, _backend="c")
    with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
      before = CudaDevice.get().launches
      result = fn(*args)
      assert CudaDevice.get().launches > before
      np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires a POSIX C++ toolchain")
def test_conditional_lane_storage_offsets(tmp_path):
  from tests.test_backends import run_script

  proc = run_script(
    tmp_path,
    "from tests.test_map_distribution import _check_conditional_private_buffers\n_check_conditional_private_buffers()",
    PARAKEET_CUDA_SIMULATE="1",
  )
  assert proc.returncode == 0, proc.stdout + proc.stderr


def test_private_buffer_from_previous_iteration_cannot_share_its_storage():
  from parakeet.ndtypes import BufType
  from parakeet.syntax import ir, ops
  from parakeet.transforms.private_storage import lift_private_storage

  owner = ir.Scope("function")
  scope = ir.Scope("map", owner)
  loop = ir.Scope("loop", scope)
  data, previous = (ir.Var(name, BufType(ops.I)) for name in ("data", "previous"))
  i, j = (ir.Var(name, ops.I) for name in ("i", "j"))
  body = [ir.Alloc(data, ops.ONE), ir.Assign(previous, data)]
  m = ir.IndexMap((ops.ONE,), (i,), [ir.ForRange(j, ops.ZERO, ops.ONE, ops.ONE, body, loop)], scope)
  assert lift_private_storage(m, owner, 1024, set(), set()) is None


def test_exact_runtime_product_bounds_private_storage():
  from parakeet.syntax import ir, ops
  from parakeet.transforms.private_storage import _bound

  x, y = ir.Var("x", ops.I), ir.Var("y", ops.I)
  product = ops.imul(x, y)
  for upper in (False, True):
    assert ir.same(_bound(product, {}, set(), set(), upper), product)
  # A lane-dependent signed interval needs both signs considered. It cannot
  # use the product of two interval endpoints as a bound.
  assert _bound(product, {x.uid: (ir.Const(-3, ops.I), ir.Const(2, ops.I))}, {x.uid}, set(), True) is None
