import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.syntax import ir


@par.jit
def siblings(x, a, b, c):
  return x @ a, x @ b, x @ c


@par.jit
def dependent(x, a, b):
  first = x @ a
  return first, first @ b


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulation requires POSIX")
@pytest.mark.parametrize("fn,expected_groups", [(siblings, 1), (dependent, 0)])
def test_virtual_column_groups_and_rectangular_tails(monkeypatch, fn, expected_groups):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  sizes = ((32, 17), (17, 19), (17, 22), (17, 33)) if fn is siblings else ((32, 17), (17, 19), (19, 22))
  rng = np.random.default_rng(93)
  args = tuple(rng.normal(size=s).astype("f") for s in sizes)
  groups = []

  def trace(stage, fn_ir):
    if stage == "tiling":
      groups.extend(
        t
        for t in fn_ir.body
        if isinstance(t, ir.IndexTile) and t.shared_tile and any(isinstance(s, ir.If) for s in t.shared_tile.after)
      )

  with par.options(backend="cuda", tensor_cores=True, verify=True, device_threshold=1):
    fn.trace_passes(*args, _backend="cuda", _trace=trace)
    assert len(groups) == expected_groups
    for got, ref in zip(fn(*args), fn.fn(*args), strict=True):
      np.testing.assert_allclose(got, ref, atol=2e-5, rtol=1e-4)


@par.jit
def projected_moments(a, b):
  return np.sum(a * b, axis=(0, 1)), np.sum(b * b, axis=(0, 1))


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulation requires POSIX")
@pytest.mark.parametrize("rows", [3, 0])
def test_projected_folds_keep_multiple_accumulators_and_column_tails(monkeypatch, rows):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  a = np.arange(rows * 5 * 7, dtype=np.float32).reshape(rows, 5, 7) * 0.1
  b = np.cos(a)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    spec = projected_moments.specialize(a, b)
    assert any(k.loop.column_reduce for k in spec.module.kernels)
    from parakeet.backends.ptx import emit_ptx_kernel, verify_ptx

    for kernel in spec.module.kernels:
      if kernel.loop.column_reduce:
        source = emit_ptx_kernel(kernel.device)
        assert source and "bar.sync" in source and "ld.shared" in source
        verify_ptx(source)

    result = projected_moments(a, b)
  for actual, expected in zip(result, projected_moments.fn(a, b), strict=True):
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_native_buffer_materializes_once_for_host_or_python_use():
  from parakeet.backends.device import DeviceArray, NativeDeviceBuffer

  class Pending(NativeDeviceBuffer):
    def __init__(self):
      self.calls = 0

    @property
    def ptr(self):
      return 123

    def materialize(self, device, nbytes):
      self.calls += 1
      return device.backing

  class Device:
    downloads = 0
    backing = object()

    def download(self, buffer, addr, nbytes):
      assert buffer is self.backing

  host = np.array([1.0, 4.0], dtype="f")
  device, pending = Device(), Pending()
  value = DeviceArray(host, device, pending, dirty=True)
  assert value.on_device and pending.calls == 0
  assert value.sync_host() is host
  assert value.ensure_device() is device.backing
  assert pending.calls == device.downloads == 1


@par.jit
def flatten_and_sum(a, b):
  totals = np.sum(a * b + 1, axis=(0, 1))
  elements = (a * b + 1).reshape((a.shape[0] * a.shape[1], a.shape[2])).copy()
  return totals, elements


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulation requires POSIX")
@pytest.mark.parametrize("rows", [0, 3])
def test_reshaped_map_shares_projected_fold_input(monkeypatch, rows):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  a = np.arange(rows * 5 * 7, dtype=np.float32).reshape(rows, 5, 7) / 53
  b = np.cos(a)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    spec = flatten_and_sum.specialize(a, b)
    assert any(
      isinstance(st, ir.ParLoop)
      and st.column_reduce
      and any(isinstance(s, ir.Store) for s in st.column_reduce.reduce.body)
      for st in ir.walk_stmts(spec.function.body)
    )
    actual = flatten_and_sum(a, b)
  for observed, expected in zip(actual, flatten_and_sum.fn(a, b), strict=True):
    np.testing.assert_allclose(observed, expected, rtol=1e-5, atol=1e-5)


def test_reshape_preserves_strided_and_broadcast_coordinates():
  a = np.arange(3 * 5 * 14, dtype=np.float32).reshape(3, 5, 14)[:, :, ::2]
  b = np.arange(7, dtype=np.float32)[None, None, :]
  with par.options(backend="c"):
    actual = flatten_and_sum(a, b)
  for observed, expected in zip(actual, flatten_and_sum.fn(a, b), strict=True):
    np.testing.assert_array_equal(observed, expected)


def test_packed_tree_rebuilds_views_and_preserves_metadata():
  from parakeet.tree import ravel_tree

  model = {"weights": np.arange(12, dtype="f").reshape(3, 4), "other": (np.ones(2, "f"), "frozen")}
  flat, unpack = ravel_tree(model)
  fields = unpack(flat)
  assert np.shares_memory(flat, fields["weights"]) and fields["other"][1] == "frozen"
  np.testing.assert_array_equal(fields["weights"], model["weights"])
  with pytest.raises(ValueError, match="shape"):
    unpack(flat[1:])
  with pytest.raises(TypeError, match="dtype"):
    unpack(flat.astype("d"))
  with pytest.raises(TypeError, match="common dtype"):
    ravel_tree((np.ones(2, "i"), np.ones(2, "f")))

  @par.jit
  def objective(p):
    m = unpack(p)
    return np.sum(m["weights"] ** 2) + 3 * np.sum(m["other"][0])

  with par.options(backend="c"):
    value, gradient = par.value_and_grad(objective)(flat)
  assert value == np.sum(model["weights"] ** 2) + 6
  np.testing.assert_array_equal(unpack(gradient)["weights"], 2 * model["weights"])
  np.testing.assert_array_equal(unpack(gradient)["other"][0], np.full(2, 3))


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulation requires POSIX")
@pytest.mark.parametrize("rows", [0, 35])
def test_partitioned_shared_output_traversal(monkeypatch, rows):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def derivative(a, b):
    z = a * (1 - b * b)
    return z, z.sum(axis=(0, 1))

  rng = np.random.default_rng(113)
  a, b = (rng.random((3, rows, 13), dtype=np.float32) for _ in range(2))
  with par.options(backend="cuda", device_threshold=1):
    spec = derivative.specialize(a, b)
    assert any(k.loop.column_reduce and k.loop.column_reduce.partitions > 1 for k in spec.module.kernels)
    from parakeet.backends.ptx import emit_ptx_kernel, verify_ptx

    for kernel in spec.module.kernels:
      if kernel.loop.column_reduce:
        source = emit_ptx_kernel(kernel.device)
        assert source and "bar.sync" in source and "ld.shared" in source
        verify_ptx(source)

    actual = derivative(a, b)
  for got, ref in zip(actual, derivative.fn(a, b), strict=True):
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulation requires POSIX")
def test_dynamic_cuda_divmod_full_signed_domain(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def divmod_arrays(a, b):
    return a // b, a % b

  ns = np.array([-(2**63), -(2**40), -17, -1, 0, 1, 17, 2**32 - 1, 2**32 + 1, 2**63 - 1], dtype=np.int64)
  ds = np.array([-7, -1, 1, 2, 7, 2**24, 2**32 + 1, 2**60], dtype=np.int64)
  x, y = np.broadcast_arrays(ns[:, None], ds)
  with par.options(backend="cuda", device_threshold=1), np.errstate(over="ignore"):
    actual = divmod_arrays(x.copy(), y.copy())
    for v, ref in zip(actual, (x // y, x % y), strict=True):
      np.testing.assert_array_equal(v, ref)


def test_bound_runtime_scalars_and_live_buffers():
  @par.jit
  def accumulate(model, step, factor):
    model["w"][:] = model["w"] * factor + step
    return model["w"].sum()

  w = np.array([1.0, 2.0])
  model = {"w": w}
  with par.options(backend="c"):
    fn = accumulate.bind(model, 1, 1.0, varying=("factor", "step"))
    model["w"] = np.array([-100.0])
    assert fn(2.0, 3) == 12.0
    assert fn(1.0, -2) == 8.0
    np.testing.assert_array_equal(w, [3.0, 5.0])
    with pytest.raises(TypeError, match="scalar type"):
      fn(1, 2)
    w.flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
      fn(1.0, 2)


def test_bound_dimensions_are_isolated_from_polymorphic_calls():
  @par.jit
  def last_column(x):
    return x[:, x.shape[1] - 1] + x.shape[0]

  for shape in [(2, 7), (4, 2), (2, 7)]:
    a = np.arange(np.prod(shape)).reshape(shape)
    view = last_column.bind(a)
    expected = a[:, -1] + shape[0]
    np.testing.assert_array_equal(view(), expected)
    np.testing.assert_array_equal(last_column(a), expected)
    a[:, -1] += 3
    np.testing.assert_array_equal(view(), expected + 3)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulation requires POSIX")
def test_dense_epilogue_schedule_depends_on_work(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def post(x, w, b):
    return np.tanh(x @ w + b)

  with par.options(backend="cuda", device_threshold=1, tensor_cores=True, verify=True):
    for size, expected in ((8, False), (256, True)):
      x = np.ones((size, size), np.float32)
      w = x.copy()
      b = x[0].copy()
      bound = post.bind(x, w, b)
      spec = next(c.cell_contents for c in bound.__closure__ if isinstance(c.cell_contents, par.api.Specialization))
      split = any(
        isinstance(t, ir.Alloc) and t.var.name.startswith("contraction_values")
        for t in ir.walk_stmts(spec.function.body)
      )
      assert split is expected
      if size == 8:
        np.testing.assert_allclose(bound(), np.tanh(x @ w + b))


def test_bound_integer_values_and_varying_partitions_have_separate_keys():
  @par.jit
  def pick(x, axis, offset):
    return x.sum(axis=axis) + offset

  x = np.arange(12).reshape(3, 4)
  rows = pick.bind(x, 1, 2, varying="offset")
  columns = pick.bind(x, 0, 2, varying="offset")
  np.testing.assert_array_equal(rows(5), x.sum(axis=1) + 5)
  np.testing.assert_array_equal(columns(-1), x.sum(axis=0) - 1)

  @par.jit
  def affine(x, multiplier, bias):
    return x * multiplier + bias

  scale = affine.bind(x, 2, 3, varying="multiplier")
  translate = affine.bind(x, 2, 3, varying="bias")
  np.testing.assert_array_equal(scale(5), x * 5 + 3)
  np.testing.assert_array_equal(translate(6), x * 2 + 6)
  np.testing.assert_array_equal(affine(x, 4, 5), x * 4 + 5)


def test_gpu_lane_order_uses_common_unit_stride():
  from parakeet.ndtypes import BufType, Float32
  from parakeet.syntax import ir, ops
  from parakeet.transforms.analysis import IndexFacts
  from parakeet.transforms.schedule import _coalesce_map

  head, feature, row = (ir.Var(n, ops.I) for n in ("head", "feature", "row"))
  src, dst = (ir.Var(n, BufType(Float32)) for n in ("src", "dst"))
  width, rows = ir.Const(64, ops.I), ir.Const(256, ops.I)

  def addr(stride):
    return ops.iadd(ops.imul(head, width), ops.iadd(feature, ops.imul(row, ir.Const(stride, ops.I))))

  body = [ir.Store(dst, addr(1152), ir.Load(src, addr(384)))]
  m = ir.IndexMap((ir.Const(6, ops.I), width, rows), (head, feature, row), body, ir.Scope("map"))
  assert _coalesce_map(m, IndexFacts())
  assert m.index == (head, row, feature)
  assert not _coalesce_map(m, IndexFacts())
  # Conflicting layouts have no unanimously contiguous direction.
  body.append(ir.Store(dst, ops.iadd(row, ops.imul(feature, rows)), ir.Load(src, addr(384))))
  assert not _coalesce_map(m, IndexFacts())


@par.jit
def _interleaved_qkv_bwd(x, dq, dk, dv, wq, wk, wv):
  dx_v = dv @ wv.T
  dwv = x.T @ dv
  dx_k = dk @ wk.T
  dwk = x.T @ dk
  dx_q = dq @ wq.T
  dwq = x.T @ dq
  dx = dx_v + dx_k + dx_q
  return dx, dwq, dwk, dwv


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulation requires POSIX")
def test_interleaved_shared_factors_and_virtual_k_sum_fusion(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(208)
  x = rng.standard_normal((48, 32)).astype(np.float32)
  dq, dk, dv = (rng.standard_normal((48, 32)).astype(np.float32) for _ in range(3))
  wq, wk, wv = (rng.standard_normal((32, 32)).astype(np.float32) for _ in range(3))

  tiles = []

  def trace(stage, fn_ir):
    if stage == "tiling":
      tiles.extend(t for t in fn_ir.body if isinstance(t, ir.IndexTile))

  with par.options(backend="cuda", tensor_cores=False, verify=True, device_threshold=1):
    _interleaved_qkv_bwd.trace_passes(x, dq, dk, dv, wq, wk, wv, _backend="cuda", _trace=trace)
    # 6 contractions collapse to 2 tiled GEMMs: 1 virtual-K sum (dx) + 1 virtual-N sibling group (dwq, dwk, dwv)
    assert len(tiles) == 2
    got = _interleaved_qkv_bwd(x, dq, dk, dv, wq, wk, wv)
  ref = _interleaved_qkv_bwd.fn(x, dq, dk, dv, wq, wk, wv)
  for g, r in zip(got, ref, strict=True):
    np.testing.assert_allclose(g, r, rtol=1e-4, atol=2e-4)


@par.jit
def _linear_tanh_row_mean(x, w, b):
  return np.tanh(x @ w.T + b).mean(axis=-1)


def test_contraction_not_inlined_into_row_reduce(monkeypatch):
  rng = np.random.default_rng(146)
  x = rng.standard_normal((64, 32)).astype(np.float32)
  w = rng.standard_normal((48, 32)).astype(np.float32) / np.float32(8)
  b = rng.standard_normal(48).astype(np.float32)
  ref = np.tanh(x.astype(np.float64) @ w.T + b).mean(axis=-1)

  # On CPU, the contraction hits BLAS @gemm (or IndexTile when blas=False) rather than inlining into the 1D row mean.
  tiles_cpu = []
  has_gemm = []

  def trace_cpu(stage, fn_ir):
    if stage == "tiling":
      tiles_cpu.extend(t for t in ir.walk_stmts(fn_ir.body) if isinstance(t, ir.IndexTile))
      has_gemm.extend(
        e
        for s in ir.walk_stmts(fn_ir.body)
        for expr in ir.stmt_exprs(s)
        for e in ir.walk_expr(expr)
        if isinstance(e, ir.RtCall) and e.name == "gemm"
      )

  with par.options(backend="multicore", verify=True):
    _linear_tanh_row_mean.trace_passes(x, w, b, _backend="multicore", _trace=trace_cpu)
    assert len(tiles_cpu) >= 1 or len(has_gemm) >= 1
    got_cpu = _linear_tanh_row_mean(x, w, b)
  np.testing.assert_allclose(got_cpu, ref, rtol=5e-5, atol=3e-7)

  if sys.platform != "win32":
    monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
    with par.options(backend="cuda", verify=True, device_threshold=1):
      spec = _linear_tanh_row_mean.specialize(x, w, b, _backend="cuda")
      assert any(k.device and k.device.extra.get("tiled", {}).get("bm", 0) >= 32 for k in spec.module.kernels)
      got_cuda = _linear_tanh_row_mean(x, w, b)
    np.testing.assert_allclose(got_cuda, ref, rtol=5e-5, atol=3e-7)


@par.jit
def _jacobi_parfor_2d(grid, steps):
  h, w = grid.shape
  u = grid.copy()
  nxt = grid.copy()
  q = np.float64(0.25)
  for _ in range(steps):

    def _row(i):
      r = i + 1
      for j in range(1, w - 1):
        nxt[r, j] = q * (u[r - 1, j] + u[r + 1, j] + u[r, j - 1] + u[r, j + 1])

    par.parfor(_row, h - 2)
    u, nxt = nxt, u
  return u


def test_parfor_inner_doall_collapses_to_2d_index_map(monkeypatch):
  rng = np.random.default_rng(17)
  grid = rng.uniform(0.0, 1.0, (32, 32)).astype(np.float64)
  u = grid.copy()
  nxt = grid.copy()
  for _ in range(4):
    nxt[1:-1, 1:-1] = 0.25 * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])
    u, nxt = nxt, u

  maps_after_lift = []

  def trace(stage, fn_ir):
    if stage == "loop lift":
      maps_after_lift.extend(s for s in ir.walk_stmts(fn_ir.body) if isinstance(s, ir.IndexMap) and len(s.shape) == 2)

  with par.options(backend="multicore", verify=True):
    _jacobi_parfor_2d.trace_passes(grid, 4, _backend="multicore", _trace=trace)
    # Both initial copy and collapsed 2D stencil IndexMap must be 2D!
    assert len(maps_after_lift) >= 2
    np.testing.assert_allclose(_jacobi_parfor_2d(grid, 4), u, rtol=1e-12, atol=1e-12)

  if sys.platform != "win32":
    monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
    with par.options(backend="cuda", verify=True, device_threshold=1):
      np.testing.assert_allclose(_jacobi_parfor_2d(grid, 4), u, rtol=1e-12, atol=1e-12)
