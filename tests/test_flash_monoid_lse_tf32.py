"""Regression tests for Flash-monoid LSE/TF32 optimization and approx_math NVRTC flags."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.cuda import CuPyDriver
from parakeet.backends.device import KernelPlan


def _causal_attention_ref(q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray, fill: float) -> np.ndarray:
  scale = np.float32(1.0 / np.sqrt(q.shape[-1]))
  scores = np.einsum("bhtd,bhsd->bhts", q, k) * scale
  scores = np.where(mask[None, None, :, :], scores, np.float32(fill))
  m = scores.max(axis=-1, keepdims=True)
  e = np.exp(scores - m)
  return np.einsum("bhts,bhsd->bhtd", e / e.sum(axis=-1, keepdims=True), v)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX C++")
@pytest.mark.parametrize("d_head", [32, 64, 80])
@pytest.mark.parametrize("fill", [-1e9, -np.inf])
def test_flash_monoid_fwd_bwd_sh_lse2_tf32_parity(monkeypatch, d_head: int, fill: float):
  """Verify Flash-monoid forward/backward with precomputed sh_lse2, hoisted mask, and TF32 SMEM."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(100 + d_head)
  b, h, t = 1, 2, 32
  q = rng.standard_normal((b, h, t, d_head)).astype(np.float32) * 0.25
  k = rng.standard_normal((b, h, t, d_head)).astype(np.float32) * 0.25
  v = rng.standard_normal((b, h, t, d_head)).astype(np.float32) * 0.25
  mask = np.tril(np.ones((t, t), dtype=bool))
  scale = np.float32(1.0 / np.sqrt(d_head))
  fill32 = np.float32(fill)

  @par.jit
  def loss_fn(q_, k_, v_, m_):
    s = np.einsum("bhtd,bhsd->bhts", q_, k_) * scale
    s = np.where(m_[None, None, :, :], s, fill32)
    mx = np.max(s, axis=-1, keepdims=True)
    e = np.exp(s - mx)
    o = np.einsum("bhts,bhsd->bhtd", e / np.sum(e, axis=-1, keepdims=True), v_)
    return np.sum(o * o)

  with par.options(backend="cuda", device_threshold=1, device_fallback="error", tensor_cores=True, blas=False):
    val, (dq, dk, dv) = par.value_and_grad(loss_fn, argnum=(0, 1, 2))(q, k, v, mask)

  out_ref = _causal_attention_ref(q, k, v, mask, fill)
  val_ref = float(np.sum(out_ref * out_ref))
  np.testing.assert_allclose(float(val), val_ref, rtol=1e-2, atol=1e-2)

  # Finite-difference check on a few elements of q, k, v
  eps = np.float32(1e-3)
  for arr, grad, name in ((q, dq, "dq"), (k, dk, "dk"), (v, dv, "dv")):
    assert grad.shape == arr.shape
    assert np.all(np.isfinite(grad)), f"{name} has non-finite values"
    idx = (0, 0, t // 2, d_head // 2)
    orig = arr[idx]
    arr[idx] = orig + eps
    f_plus = float(np.sum(_causal_attention_ref(q, k, v, mask, fill) ** 2))
    arr[idx] = orig - eps
    f_minus = float(np.sum(_causal_attention_ref(q, k, v, mask, fill) ** 2))
    arr[idx] = orig
    fd = (f_plus - f_minus) / (2.0 * float(eps))
    np.testing.assert_allclose(float(grad[idx]), fd, rtol=3e-2, atol=3e-2, err_msg=f"{name} FD mismatch")


def test_flash_monoid_emits_sh_lse2_and_tf32_preconvert():
  """Check that Flash-monoid codegen emits sh_lse2 in bwd and TF32 SMEM preconversion."""
  from parakeet.backends import monoidal_gpu

  src_text = open(monoidal_gpu.__file__, encoding="utf-8").read()
  assert "parakeet_sh_lse2" in src_text
  assert "((unsigned int*)parakeet_sh_a)" in src_text
  assert "((unsigned int*)parakeet_sh_k)" in src_text
  assert "((unsigned int*)parakeet_sh_v)" in src_text


def test_nvrtc_approx_math_flags_and_chunk_separation(monkeypatch):
  """Verify CuPyDriver passes fast div/sqrt flags only for approx_math=True kernels and separates chunks."""
  recorded_opts: list[tuple[str, list[str]]] = []

  class _FakeNVRTC:
    def createProgram(self, code, name, headers, include_names):
      return code

    def compileProgram(self, prog, opts):
      recorded_opts.append((prog, list(opts)))

    def getCUBIN(self, prog):
      return f"cubin:{len(prog)}".encode()

    def destroyProgram(self, prog):
      pass

  class _FakeModule:
    def __init__(self):
      self.bin = None

    def load(self, binary):
      self.bin = binary

    def get_function(self, name):
      return (self.bin, name)

  class _FakeRuntime:
    @staticmethod
    def getDevice():
      return 0

  class _FakeDevice:
    def __init__(self, dev_id):
      self.dev_id = dev_id

    def __enter__(self):
      return self

    def __exit__(self, *args):
      return False

  class _FakeCuda:
    nvrtc = _FakeNVRTC()
    Module = _FakeModule
    runtime = _FakeRuntime
    Device = _FakeDevice

  class _FakeCP:
    cuda = _FakeCuda()

  class _FakeCache:
    last_error = None

    def key_for(self, s):
      return s

    def get(self, k):
      return None

    def put(self, k, v):
      pass

  drv = object.__new__(CuPyDriver)
  drv.cp = _FakeCP()
  drv.profile = type("P", (), {"compute_capability": (8, 0)})()
  drv._binary_cache = _FakeCache()
  drv._compiled_cache = {}
  drv._loaded_modules = []
  import threading

  drv._cache_lock = threading.Lock()
  drv._ptx_arch = "sm_80"
  drv.ptx_compiled_count = 0
  drv.nvcc_compiled_count = 0
  drv.nvrtc_compiled_count = 0
  monkeypatch.setattr(drv, "_effective_compiler", lambda: "nvrtc")

  marker = 'extern "C" __global__ void parakeet_kernel('
  p_strict = KernelPlan(
    loop=None,
    source=f"{marker}float* a) {{ a[0] = 12345.0f; }}",
    scalars=[],
    bufs=[],
    errors=[],
    written=set(),
    extra={"approx_math": False},
  )
  p_fast = KernelPlan(
    loop=None,
    source=f"{marker}float* a) {{ a[0] = 67890.0f; }}",
    scalars=[],
    bufs=[],
    errors=[],
    written=set(),
    extra={"approx_math": True},
  )

  drv.compile_module([p_strict, p_fast])
  assert p_strict.compiled is not None
  assert p_fast.compiled is not None
  assert len(recorded_opts) == 2

  strict_calls = [opts for code, opts in recorded_opts if "12345.0f" in code]
  fast_calls = [opts for code, opts in recorded_opts if "67890.0f" in code]
  assert len(strict_calls) == 1 and len(fast_calls) == 1
  assert "-prec-div=false" not in strict_calls[0]
  assert "-prec-sqrt=false" not in strict_calls[0]
  assert "-ftz=true" not in strict_calls[0]
  assert "-prec-div=false" in fast_calls[0]
  assert "-prec-sqrt=false" in fast_calls[0]
  assert "-ftz=true" in fast_calls[0]
