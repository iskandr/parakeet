"""Regression and correctness tests for v1.55.11 (#679, #660, #646)."""

from __future__ import annotations

import ctypes
import gc
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.atomistic import periodic_neighbors
from parakeet.backends.cuda_rt import NativeCudaRuntime, ParakeetCuKDesc
from parakeet.syntax import ir

_LINUX_OR_MAC = sys.platform.startswith(("linux", "darwin"))


class _ParakeetBuf(ctypes.Structure):
  _fields_ = [
    ("data", ctypes.c_void_p),
    ("nbytes", ctypes.c_int64),
    ("rc", ctypes.c_int64),
    ("flags", ctypes.c_int64),
  ]


class _Ctx3(ctypes.Structure):
  _fields_ = [
    ("b0", ctypes.POINTER(_ParakeetBuf)),
    ("b1", ctypes.POINTER(_ParakeetBuf)),
    ("b2", ctypes.POINTER(_ParakeetBuf)),
  ]


def _make_mock_rt():
  rt = NativeCudaRuntime(init_driver=False)
  state = {"freed": [], "launches": [], "launch_dptrs": [], "htods": [], "fallbacks": [], "next_dptr": 0x900000}

  @ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_uint,
    ctypes.c_uint,
    ctypes.c_uint,
    ctypes.c_uint,
    ctypes.c_uint,
    ctypes.c_uint,
    ctypes.c_uint,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
  )
  def mock_launch(fn, gx, gy, gz, bx, by, bz, smem, stream, kparams, extra):
    state["launches"].append((int(fn or 0), gx, bx))
    if kparams:
      # Kernel args layout: [k_total, k_csize, flag_ptr, info_ptr, dptr0, dptr1, dptr2]
      ptrs = ctypes.cast(kparams, ctypes.POINTER(ctypes.c_void_p))
      d0 = ctypes.cast(ptrs[4], ctypes.POINTER(ctypes.c_uint64))[0]
      d1 = ctypes.cast(ptrs[5], ctypes.POINTER(ctypes.c_uint64))[0]
      d2 = ctypes.cast(ptrs[6], ctypes.POINTER(ctypes.c_uint64))[0]
      state["launch_dptrs"].append((int(d0), int(d1), int(d2)))
    return 0

  @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
  def mock_alloc(p, n):
    p[0] = state["next_dptr"]
    state["next_dptr"] += ((n + 255) & ~255) + 256
    return 0

  @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64)
  def mock_free(dptr):
    state["freed"].append(int(dptr))
    return 0

  @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t, ctypes.c_void_p)
  def mock_memset(*_a):
    return 0

  @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
  def mock_htod(_dst, _src, n, _s):
    state["htods"].append(int(n))
    return 0

  @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p)
  def mock_dtoh(*_a):
    return 0

  @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
  def mock_sync(_s):
    return 0

  @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)
  def mock_fb(k, _ctx, total, nchunks):
    state["fallbacks"].append((int(k), int(total), int(nchunks)))
    return 0

  rt.lib.parakeet_cu_init_custom(mock_launch, mock_alloc, mock_free, mock_memset, mock_htod, mock_dtoh, mock_sync)
  # Keep ctypes callback objects alive for the duration of the test
  state["_cbs"] = (mock_launch, mock_alloc, mock_free, mock_memset, mock_htod, mock_dtoh, mock_sync, mock_fb)
  return rt, state, mock_fb


@pytest.mark.skipif(not _LINUX_OR_MAC, reason="Native CUDA C runtime mock tests require POSIX")
def test_cuda_rt_aliasing_readonly_pinned_and_unpinned_678():
  """#678: aliasing read-only pinned (w, w[0]) and unpinned (x, x) stay on native C fast path,
  while overlapping written buffers still safely fall back."""
  rt, state, mock_fb = _make_mock_rt()

  w_host = np.zeros((1024, 32), dtype=np.uint64)
  q_host = w_host[0]
  out_host = np.zeros(1024, dtype=np.float64)
  assert w_host.ctypes.data == q_host.ctypes.data

  descs = (ParakeetCuKDesc * 1)()
  descs[0].cu_fn = 0x1234
  descs[0].is_map = 1
  descs[0].block_threads = 256
  descs[0].n_bufs = 3
  descs[0].buf_offsets[0] = _Ctx3.b0.offset
  descs[0].buf_offsets[1] = _Ctx3.b1.offset
  descs[0].buf_offsets[2] = _Ctx3.b2.offset
  descs[0].buf_written[0] = 0
  descs[0].buf_written[1] = 0
  descs[0].buf_written[2] = 1

  # Case 1: Both w and w[0] pinned with distinct GPU dptrs and identical host_addr
  b0 = _ParakeetBuf(w_host.ctypes.data, w_host.nbytes, 1, 0)
  b1 = _ParakeetBuf(q_host.ctypes.data, q_host.nbytes, 1, 0)
  b2 = _ParakeetBuf(out_host.ctypes.data, out_host.nbytes, 1, 2)
  ctx = _Ctx3(ctypes.pointer(b0), ctypes.pointer(b1), ctypes.pointer(b2))

  pin_fields = (ctypes.c_uint64 * 6)(
    w_host.ctypes.data,
    0x100000,
    w_host.nbytes,
    q_host.ctypes.data,
    0x200000,
    q_host.nbytes,
  )
  out_dirty = (ctypes.c_int32 * 2)()
  out_inval = (ctypes.c_int32 * 2)()
  out_stats = (ctypes.c_int64 * 16)()
  out_err_n = ctypes.c_int32(0)
  out_err_k = (ctypes.c_int32 * 16)()

  rt.lib.parakeet_cu_begin_call_fast(
    0x5000,
    108,
    ctypes.cast(mock_fb, ctypes.c_void_p),
    ctypes.addressof(descs),
    1,
    0x100,
    0x200,
    0x300,
    0x400,
    16,
    0x67800001,
    0,
    0,
    0,
    pin_fields,
    bytes([0, 0]),
    2,
  )
  assert rt.lib.parakeet_cu_dispatch(0, ctypes.byref(ctx), 1024, 1) == 0
  rt.lib.parakeet_cu_end_call_fast(out_dirty, out_inval, 2, out_stats, ctypes.byref(out_err_n), out_err_k)

  assert out_stats[0] == 1  # launches
  assert out_stats[1] == 0 and state["htods"] == []  # 0 uploads
  assert out_stats[3] == 0 and out_stats[4] == 0 and state["fallbacks"] == []  # 0 fallbacks
  assert state["launch_dptrs"][-1][:2] == (0x100000, 0x200000)  # distinct GPU dptrs preserved!

  # Case 2: Unpinned identical read-only f(x, x) deduplicates to 1 upload and 0 fallbacks
  b0_u = _ParakeetBuf(w_host.ctypes.data, w_host.nbytes, 1, 0)
  b1_u = _ParakeetBuf(w_host.ctypes.data, w_host.nbytes, 1, 0)
  b2_u = _ParakeetBuf(out_host.ctypes.data, out_host.nbytes, 1, 2)
  ctx2 = _Ctx3(ctypes.pointer(b0_u), ctypes.pointer(b1_u), ctypes.pointer(b2_u))
  rt.lib.parakeet_cu_begin_call_fast(
    0x5000,
    108,
    ctypes.cast(mock_fb, ctypes.c_void_p),
    ctypes.addressof(descs),
    1,
    0x100,
    0x200,
    0x300,
    0x400,
    16,
    0x67800002,
    0,
    0,
    0,
    None,
    None,
    0,
  )
  assert rt.lib.parakeet_cu_dispatch(0, ctypes.byref(ctx2), 1024, 1) == 0
  rt.lib.parakeet_cu_end_call_fast(out_dirty, out_inval, 0, out_stats, ctypes.byref(out_err_n), out_err_k)
  assert out_stats[0] == 1 and out_stats[1] == 1 and state["htods"] == [w_host.nbytes]
  assert out_stats[14] == w_host.nbytes  # upload_bytes packed in fast end_call
  assert out_stats[3] == 0 and state["fallbacks"] == []
  d0_u, d1_u, _ = state["launch_dptrs"][-1]
  assert d0_u == d1_u and d0_u != 0

  # Case 3: Overlapping written buffer (w written while w[0] read) MUST still fall back safely (reason=3)
  descs[0].buf_written[0] = 1
  b0_w = _ParakeetBuf(w_host.ctypes.data, w_host.nbytes, 1, 0)
  b1_w = _ParakeetBuf(q_host.ctypes.data, q_host.nbytes, 1, 0)
  b2_w = _ParakeetBuf(out_host.ctypes.data, out_host.nbytes, 1, 2)
  ctx3 = _Ctx3(ctypes.pointer(b0_w), ctypes.pointer(b1_w), ctypes.pointer(b2_w))
  rt.lib.parakeet_cu_begin_call_fast(
    0x5000,
    108,
    ctypes.cast(mock_fb, ctypes.c_void_p),
    ctypes.addressof(descs),
    1,
    0x100,
    0x200,
    0x300,
    0x400,
    16,
    0x67800003,
    0,
    0,
    0,
    pin_fields,
    bytes([0, 0]),
    2,
  )
  rt.lib.parakeet_cu_dispatch(0, ctypes.byref(ctx3), 1024, 1)
  rt.lib.parakeet_cu_end_call_fast(out_dirty, out_inval, 2, out_stats, ctypes.byref(out_err_n), out_err_k)
  assert out_stats[4] == 3 and len(state["fallbacks"]) == 1


@pytest.mark.skipif(not _LINUX_OR_MAC, reason="Native CUDA C runtime mock tests require POSIX")
def test_cblock_pure_c_dlpack_export_and_refcounting():
  """#646: _CBlockOwner.to_dlpack builds a spec-compliant GIL-free DLManagedTensor PyCapsule."""
  rt, state, _ = _make_mock_rt()

  # Unconsumed capsule frees cleanly after both owner and capsule are dropped
  arr = np.arange(12, dtype=np.float32).reshape(3, 4)
  own = rt.make_owner(arr.ctypes.data, arr.nbytes, 0, 999999, device_id=0)
  cap = own.to_dlpack(arr.shape, arr.strides, arr.dtype, True, device_type=1)
  assert cap is not None
  del own
  gc.collect()
  assert state["freed"] == []
  del cap
  gc.collect()
  assert state["freed"] == [arr.ctypes.data]
  state["freed"].clear()

  # Consumed capsules via np.from_dlpack across dtypes + 0-D + strided
  for dt in (
    np.dtype("float32"),
    np.dtype("float64"),
    np.dtype("float16"),
    np.dtype("int64"),
    np.dtype("uint64"),
    np.dtype("bool"),
  ):
    a = (np.arange(12) % 2 if dt == np.dtype("bool") else np.arange(12)).astype(dt).reshape(3, 4)
    own = rt.make_owner(a.ctypes.data, a.nbytes, 0, 999999, device_id=0)

    class _Holder:
      def __dlpack__(self, stream=None):
        return own.to_dlpack(a.shape, a.strides, a.dtype, True, device_type=1)

      def __dlpack_device__(self):
        return (1, 0)

    got = np.from_dlpack(_Holder())
    assert got.dtype == dt and got.shape == (3, 4) and got.ctypes.data == a.ctypes.data
    del own
    gc.collect()
    assert state["freed"] == []
    np.testing.assert_array_equal(got, a)
    del got
    gc.collect()
    assert state["freed"] == [a.ctypes.data]
    state["freed"].clear()

  # Strided non-contiguous view
  a_t = np.arange(12, dtype=np.float32).reshape(3, 4).T
  own_t = rt.make_owner(a_t.ctypes.data, a_t.base.nbytes, 0, 999999, device_id=0)

  class _StridedHolder:
    def __dlpack__(self, stream=None):
      return own_t.to_dlpack(a_t.shape, a_t.strides, a_t.dtype, False, device_type=1)

    def __dlpack_device__(self):
      return (1, 0)

  got_t = np.from_dlpack(_StridedHolder())
  np.testing.assert_array_equal(got_t, a_t)
  del own_t, got_t
  gc.collect()
  assert state["freed"] == [a_t.ctypes.data]
  state["freed"].clear()

  # 0-D scalar tensor
  a0 = np.array(3.5, dtype=np.float64)
  own0 = rt.make_owner(a0.ctypes.data, a0.nbytes, 0, 999999, device_id=0)

  class _ScalarHolder:
    def __dlpack__(self, stream=None):
      return own0.to_dlpack(a0.shape, a0.strides, a0.dtype, True, device_type=1)

    def __dlpack_device__(self):
      return (1, 0)

  got0 = np.from_dlpack(_ScalarHolder())
  assert got0.shape == () and float(got0) == 3.5
  del own0, got0
  gc.collect()
  assert state["freed"] == [a0.ctypes.data]
  state["freed"].clear()

  # Verify bfloat16 produces kDLBfloat (code=4, bits=16, lanes=1)
  class _BfDtype:
    kind = "V"
    name = "bfloat16"
    itemsize = 2

  buf_bf = np.zeros((2, 3), dtype=np.uint16)
  own_bf = rt.make_owner(buf_bf.ctypes.data, buf_bf.nbytes, 0, 999999, device_id=0)
  cap_bf = own_bf.to_dlpack((2, 3), (6, 2), _BfDtype(), True, device_type=2)
  assert cap_bf is not None
  get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
  get_ptr.restype = ctypes.c_void_p
  get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]

  class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]

  class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]

  class _DLTensor(ctypes.Structure):
    _fields_ = [
      ("data", ctypes.c_void_p),
      ("device", _DLDevice),
      ("ndim", ctypes.c_int32),
      ("dtype", _DLDataType),
      ("shape", ctypes.POINTER(ctypes.c_int64)),
      ("strides", ctypes.POINTER(ctypes.c_int64)),
      ("byte_offset", ctypes.c_uint64),
    ]

  dl_ptr = get_ptr(cap_bf, b"dltensor")
  dl_t = _DLTensor.from_address(dl_ptr)
  assert dl_t.data == buf_bf.ctypes.data
  assert dl_t.device.device_type == 2 and dl_t.device.device_id == 0
  assert dl_t.ndim == 2 and dl_t.shape[0] == 2 and dl_t.shape[1] == 3
  assert not dl_t.strides  # compact NULL strides for C-contiguous
  assert dl_t.dtype.code == 4 and dl_t.dtype.bits == 16 and dl_t.dtype.lanes == 1
  del own_bf, cap_bf
  gc.collect()
  assert state["freed"] == [buf_bf.ctypes.data]


def test_tendency_cpu_interchange_and_matmul_preservation():
  """#660: dominant unit-stride map-axis 3-D finite-difference reductions interchange on CPU
  while genuine 2-D contractions keep tiled/BLAS lowering."""

  @par.jit
  def tendency_fn(temp, adj):
    return np.mean(np.diff(temp * adj.T[None, :, :], axis=0), axis=1)

  @par.jit
  def matmul_fn(a, b):
    return a @ b

  rng = np.random.default_rng(7)
  temp = rng.standard_normal((16, 48, 64), dtype=np.float32)
  adj = rng.random((64, 48), dtype=np.float32)
  got = tendency_fn(temp, adj)
  ref = np.diff(temp.astype("d") * adj.T, axis=0).mean(axis=1)
  np.testing.assert_allclose(got, ref, rtol=3e-5, atol=2e-7)
  ir_txt = ir.fmt_function(tendency_fn.specializations[0].function)
  assert "tile_acc" in ir_txt and "jam_end" not in ir_txt

  a = rng.standard_normal((64, 48), dtype=np.float32)
  b = rng.standard_normal((48, 64), dtype=np.float32)
  np.testing.assert_allclose(matmul_fn(a, b), a @ b, rtol=1e-4, atol=1e-4)
  mm_ir = ir.fmt_function(matmul_fn.specializations[0].function)
  assert "tile_acc" not in mm_ir


def test_periodic_neighbors_2d_chunked_bit_exact():
  """#660: 2-D (N, n_blocks) chunked periodic_neighbors preserves exact CSR ordering across edge cases."""
  nb_jit = par.jit(periodic_neighbors)
  rng = np.random.default_rng(19)

  # Empty atoms
  cell = np.eye(3) * 5.0
  inv = np.linalg.inv(cell)
  pbc = np.ones(3, dtype=bool)
  empty = nb_jit(np.empty((0, 3), dtype=np.float64), cell, inv, pbc, 1.5)
  np.testing.assert_array_equal(empty.offsets, np.array([0], dtype=np.int64))
  assert len(empty.source) == 0 and len(empty.target) == 0 and empty.shifts.shape == (0, 3)

  # Single atom with periodic self-images
  single = nb_jit(np.array([[0.1, 0.2, 0.3]], dtype=np.float64), np.eye(3) * 1.2, np.eye(3) / 1.2, pbc, 1.5)
  assert single.offsets.tolist() == [0, 6]
  assert np.all(single.source == 0) and np.all(single.target == 0)

  # Skewed cell with partial PBC across >1 block (>32 atoms)
  skew = np.array([[4.0, 0.4, 0.0], [0.2, 4.2, 0.3], [0.0, 0.1, 4.5]], dtype=np.float64)
  skew_inv = np.linalg.inv(skew)
  pos = rng.uniform(0.0, 1.0, size=(75, 3)) @ skew
  part_pbc = np.array([True, False, True], dtype=bool)
  got = nb_jit(pos, skew, skew_inv, part_pbc, 1.8)
  # Reference brute force in exact (i, j, a, b, c) order
  ref_t, ref_s, ref_sh, ref_off = [], [], [], [0]
  radii = np.sqrt(np.sum(skew_inv * skew_inv, axis=0)) * 1.8
  frac = pos @ skew_inv
  for i in range(len(pos)):
    cnt = 0
    for j in range(len(pos)):
      d = frac[j] - frac[i]
      bounds = [
        (int(np.ceil(-d[k] - radii[k])), int(np.floor(-d[k] + radii[k]))) if part_pbc[k] else (0, 0) for k in range(3)
      ]
      for a in range(bounds[0][0], bounds[0][1] + 1):
        for b in range(bounds[1][0], bounds[1][1] + 1):
          for c in range(bounds[2][0], bounds[2][1] + 1):
            if i == j and a == 0 and b == 0 and c == 0:
              continue
            disp = pos[j] - pos[i] + a * skew[0] + b * skew[1] + c * skew[2]
            if float(np.dot(disp, disp)) < 1.8**2:
              ref_s.append(i)
              ref_t.append(j)
              ref_sh.append((a, b, c))
              cnt += 1
    ref_off.append(ref_off[-1] + cnt)
  np.testing.assert_array_equal(got.offsets, np.array(ref_off, dtype=np.int64))
  np.testing.assert_array_equal(got.source, np.array(ref_s, dtype=np.int64))
  np.testing.assert_array_equal(got.target, np.array(ref_t, dtype=np.int64))
  np.testing.assert_array_equal(got.shifts, np.array(ref_sh, dtype=np.int64).reshape(-1, 3))


@pytest.mark.skipif(not _LINUX_OR_MAC, reason="CUDA simulator requires POSIX")
def test_gpu_row_scatter_and_column_reduce_sm_scaling():
  """#646: large-SM GPUs scale row-scatter stripes and dynamic column-reduce partitions to 64."""
  from parakeet.backends.cuda import CudaDevice
  from parakeet.backends.kernel_lower_collectives import generate_row_scatter_cuda_kernel

  def gate_loss(x, ids, w, dy):
    return np.sum(np.tanh(x[ids] * w) * dy)

  @par.jit
  def vg(x, ids, w, dy):
    return par.value_and_grad(gate_loss, argnum=(0, 2))(x, ids, w, dy)

  rng = np.random.default_rng(3)
  x = rng.standard_normal((128, 64), dtype=np.float32)
  ids = rng.integers(0, 128, size=(256,), dtype=np.int64)
  w = rng.standard_normal((64,), dtype=np.float32)
  dy = rng.standard_normal((256, 64), dtype=np.float32)

  import os
  from dataclasses import replace
  from parakeet.api import _backends, get_backend

  prev_inst = CudaDevice._instance
  prev_backend = _backends.get("cuda")
  prev_backend_dev = prev_backend._device if prev_backend is not None else None
  prev_sim = os.environ.get("PARAKEET_CUDA_SIMULATE")
  backend = None
  dev = None
  old_profile = None
  try:
    os.environ["PARAKEET_CUDA_SIMULATE"] = "1"
    backend = get_backend("cuda")
    dev = backend.device()
    old_profile = dev.profile
    dev.profile = replace(dev.profile, num_compute_units=108)
    with par.options(backend="cuda", device_threshold=1):
      spec = vg.specialize(x, ids, w, dy)
    shapes = [k.device.extra.get("tiled", {}).get("shape") for k in spec.module.kernels if k.device]
    assert any(sh and sh[0] == ("c", 64) for sh in shapes), f"Expected 64 row stripes on 108-SM GPU, got {shapes}"
    # Also verify ColumnReduce partitions scaled to 64 on 108-SM GPU
    sources = [k.device.source for k in spec.module.kernels if k.device]
    assert any("blockIdx.x / 64" in src for src in sources), "Expected 64 column-reduce partitions on 108-SM GPU"
  finally:
    if dev is not None and old_profile is not None:
      dev.profile = old_profile
    if prev_sim is None:
      os.environ.pop("PARAKEET_CUDA_SIMULATE", None)
    else:
      os.environ["PARAKEET_CUDA_SIMULATE"] = prev_sim
    if backend is not None:
      backend._device = prev_backend_dev
    CudaDevice._instance = prev_inst
  assert callable(generate_row_scatter_cuda_kernel)
