"""Apple GPU backend: parallel loops become Metal compute kernels.

The host program is the ordinary C module; each eligible parallel loop also
gets a Metal Shading Language kernel.  At run time the C code asks this module
(through a callback) to run the loop on the GPU; loops that cannot be expressed
in Metal - most importantly anything touching ``float64``, which Apple GPUs do
not support - transparently run on the CPU thread pool instead.
"""

from __future__ import annotations

import ctypes
import hashlib
import sys
import threading

from ..config import config
from ..errors import BackendUnavailable, InternalError
from ..ndtypes import BufType, ScalarType
from ..syntax import ir
from ..target import MatrixUnit, TargetProfile
from . import runtime_c
from .cfamily import CFamilyEmitter, Unsupported, defined_vars, expr_types, used_vars
from .device import (
  DeviceBase,
  DevicePlanner,
  KernelPlan,
  ctype_of,
  make_runtime_error,
  merge_regions,
  untouched_regions,
)
from .kernel_lower_monoidal import generate_monoidal_gpu_kernel
from .kernel_lower_tiled import BLOCK_THREADS, generate_tiled_gpu_kernel, tiled_num_blocks

_MATH = {
    "sqrt": "sqrt", "exp": "exp", "exp2": "exp2", "log": "log", "log10": "log10", "log2": "log2",
    "sin": "sin", "cos": "cos", "tan": "tan", "arcsin": "asin", "arccos": "acos", "arctan": "atan",
    "sinh": "sinh", "cosh": "cosh", "tanh": "parakeet_tanh", "arcsinh": "asinh", "arccosh": "acosh",
    "arctanh": "atanh", "floor": "floor", "ceil": "ceil", "trunc": "trunc", "rint": "rint",
    "arctan2": "atan2", "copysign": "copysign",
    # not in the Metal standard library: implemented in the prelude below
    "log1p": "parakeet_log1p", "expm1": "parakeet_expm1", "erf": "parakeet_erf", "cbrt": "parakeet_cbrt", "hypot": "parakeet_hypot",
}  # fmt: skip

PRELUDE = (
  r"""
#include <metal_stdlib>
using namespace metal;

#define PARAKEET_INLINE static inline
#define INT64_C(x) (x##L)
#define UINT64_C(x) (x##UL)
#ifndef INT64_MIN
#define INT64_MIN (-9223372036854775807L - 1L)
#endif
#define fmodf fmod
#define floorf floor
#define copysignf copysign
#define sqrtf sqrt
#define fabsf fabs
#define PARAKEET_LINALG_FN static inline
#define PARAKEET_LINALG_PTR device
"""
  + runtime_c.HELPERS_INT
  + runtime_c.HELPERS_BITOPS
  + runtime_c.HELPERS_FLOAT_DEF
  + runtime_c.HELPERS_F32
  + runtime_c.HELPERS_RNG
  + r"""
PARAKEET_INLINE float parakeet_tanh(float x) {
  /* Apple Metal's built-in tanh(x) overflows to NaN for x > ~44 in float32. */
  if (x > 20.0f) return 1.0f;
  if (x < -20.0f) return -1.0f;
  return tanh(x);
}
PARAKEET_INLINE float parakeet_log1p(float x) {
  float u = 1.0f + x;
  return (u == 1.0f) ? x : (log(u) * (x / (u - 1.0f)));
}
PARAKEET_INLINE float parakeet_expm1(float x) {
  float u = exp(x);
  if (u == 1.0f) return x;
  if (u - 1.0f == -1.0f) return -1.0f;
  return isinf(u) ? u : ((u - 1.0f) * (x / log(u)));
}
PARAKEET_INLINE float parakeet_erf(float x) {
  /* Abramowitz & Stegun 7.1.26: absolute error below 1.5e-7 */
  float a = fabs(x);
  float t = 1.0f / (1.0f + 0.3275911f * a);
  float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
  return (x != x) ? x : copysign(y, x);
}
PARAKEET_INLINE float parakeet_cbrt(float x) { return (x == 0.0f || x != x) ? x : copysign(pow(fabs(x), 1.0f / 3.0f), x); }
PARAKEET_INLINE float parakeet_hypot(float x, float y) {
  float a = fabs(x), b = fabs(y);
  float hi = max(a, b), lo = min(a, b);
  if (isinf(a) || isinf(b)) return INFINITY;
  if (hi == 0.0f) return hi + lo;
  float r = lo / hi;
  return hi * sqrt(1.0f + r * r);
}
PARAKEET_INLINE void parakeet_fail(device atomic_int* flag, device long* info, int id, long a0, long a1, long a2, long a3) {
  int expected = 0;
  if (atomic_compare_exchange_weak_explicit(flag, &expected, id + 1, memory_order_relaxed, memory_order_relaxed)) {
    info[0] = a0; info[1] = a1; info[2] = a2; info[3] = a3;
  }
}
"""
)


class MetalEmitter(CFamilyEmitter):
  float32_suffix = ""

  def ctype(self, t: ScalarType) -> str:
    if t.name == "float64":
      raise Unsupported("it uses float64, which Apple GPUs do not support (use float32 arrays and np.float32 scalars)")
    return t.ctype

  def math_fn(self, op: str, t: ScalarType) -> str:
    name = _MATH.get(op)
    if name is None:
      raise Unsupported(f"the function '{op}' is not available in Metal")
    return name

  def float_prim(self, op: str, a: list[str], t: ScalarType) -> str:
    self.ctype(t)
    if op == "abs":
      return f"fabs({a[0]})"
    if op == "fmod":
      return f"fmod({a[0]}, {a[1]})"
    if op == "pow":
      return f"pow({a[0]}, {a[1]})"
    return super().float_prim(op, a, t)

  def predicate(self, op: str, x: str, t: ScalarType) -> str:
    self.ctype(t)
    return f"{op}({x})"

  def float_to_int(self, x: str, src: ScalarType, dst: ScalarType) -> str:
    self.ctype(src)
    if dst.name == "uint64":
      return f"parakeet_f2u64f((float){x})"
    if dst.name == "int64":
      return f"parakeet_f2i64f((float){x})"
    return f"(({self.ctype(dst)})parakeet_f2i64f((float){x}))"

  def cast(self, e: ir.Cast) -> str:
    self.ctype(e.type)
    self.ctype(e.arg.type)
    return super().cast(e)

  def const(self, c: ir.Const) -> str:
    self.ctype(c.type)
    return super().const(c)

  _METAL_LINALG_RTCALLS = frozenset({"svd_tall_f32", "eigh_jacobi_f32"})

  def rtcall(self, e: ir.RtCall) -> str:
    if e.name in self._METAL_LINALG_RTCALLS:
      largs = ", ".join(
        self.data(a) if isinstance(a, ir.Var) and isinstance(a.type, BufType) else self.expr(a) for a in e.args
      )
      return f"parakeet_{e.name}({largs})"
    if not e.pure or e.name == "rand_f64":
      raise Unsupported(f"the runtime function '{e.name}' is not available on the GPU")
    return f"parakeet_{e.name}({', '.join(self.expr(a) for a in e.args)})"

  def check(self, s: ir.Check, out: list[str], pad: str) -> None:
    eid = self.error_id(s.err)
    args = [f"(long)({self.expr(a)})" for a in s.args[:4]]
    args += ["0L"] * (4 - len(args))
    out.append(
      f"{pad}if (!({self.expr(s.cond)})) {{ parakeet_fail(parakeet_flag, parakeet_info, {eid}, {', '.join(args)}); return; }}"
    )

  def release(self, v: ir.Var, out: list[str], pad: str) -> None:
    raise Unsupported("it allocates temporary arrays inside the loop")

  def alloc(self, s: ir.Alloc, out: list[str], pad: str) -> None:
    if s.stack and isinstance(s.count, ir.Const) and 1 <= int(s.count.value) <= 4096:
      if s.zero:
        z = "false" if s.var.type.elt.kind == "b" else "0"
        out.append(f"{pad}for (int _zi = 0; _zi < {int(s.count.value)}; _zi++) {s.var.name}_d[_zi] = {z};")
      return
    raise Unsupported("it allocates temporary arrays inside the loop")

  def assign_buf(self, s: ir.Assign, out: list[str], pad: str) -> None:
    raise Unsupported("it selects between arrays at run time inside the loop")

  def incref(self, s: ir.Incref, out: list[str], pad: str) -> None:
    raise Unsupported("it keeps references to temporary arrays inside the loop")


class MetalPlanner(DevicePlanner):
  name = "Metal"
  max_buffers = 28

  def generate(self, loop: ir.ParLoop, free: list[ir.Var]) -> KernelPlan:
    em = MetalEmitter()
    if loop.monoidal_tile is not None:
      mon_plan = generate_monoidal_gpu_kernel(
        loop, free, "metal", em, PRELUDE, max_buffers=self.max_buffers, profile=self.profile
      )
      if mon_plan is not None:
        return mon_plan
    if loop.shared_tile is not None:
      tiled_plan = generate_tiled_gpu_kernel(
        loop,
        free,
        "metal",
        em,
        PRELUDE,
        max_buffers=self.max_buffers,
        profile=self.profile,
      )
      if tiled_plan is not None:
        return tiled_plan
    defined = defined_vars(loop.body, into_parloops=True)
    scalars = [v for v in free if not isinstance(v.type, BufType)]
    bufs = [v for v in free if isinstance(v.type, BufType)]
    if len(bufs) > self.max_buffers:
      raise Unsupported(f"it uses {len(bufs)} arrays (Metal kernels are limited to {self.max_buffers})")
    for t in expr_types(loop.body):
      em.ctype(t)
    for v in free:
      em.ctype(v.type.elt if isinstance(v.type, BufType) else v.type)
    body: list[str] = []
    em.block(loop.body, body, 1)
    # uniforms, largest first so the layout has no surprising padding
    scalars = sorted(scalars, key=lambda v: -v.type.itemsize)
    lines = [PRELUDE, "struct parakeet_args {", "  long total;", "  long csize;"]
    for v in scalars:
      lines.append(f"  {em.ctype(v.type)} {v.name};")
    lines.append("};")
    params = [
      "constant parakeet_args& parakeet_a [[buffer(0)]]",
      "device atomic_int* parakeet_flag [[buffer(1)]]",
      "device long* parakeet_info [[buffer(2)]]",
    ]
    for k, v in enumerate(bufs):
      params.append(f"device {em.ctype(v.type.elt)}* {v.name}_d [[buffer({k + 3})]]")
    params.append("uint3 parakeet_gid [[thread_position_in_grid]]")
    lines.append("kernel void parakeet_kernel(" + ",\n    ".join(params) + ") {")
    lines.append(f"  const long {loop.chunk.name} = (long)parakeet_gid.x;")
    lines.append(f"  const long {loop.start.name} = {loop.chunk.name} * parakeet_a.csize;")
    lines.append(f"  if ({loop.start.name} >= parakeet_a.total) return;")
    lines.append(f"  const long {loop.stop.name} = min({loop.start.name} + parakeet_a.csize, parakeet_a.total);")
    for v in scalars:
      lines.append(f"  const {em.ctype(v.type)} {v.name} = parakeet_a.{v.name};")
    linalg_buf_uids: set[int] = set()
    linalg_names: set[str] = set()
    written = {s.buf.uid for s in ir.walk_stmts(loop.body) if isinstance(s, ir.Store)}
    for s in ir.walk_stmts(loop.body):
      for e in ir.stmt_exprs(s):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.RtCall) and not x.pure:
            if x.name in MetalEmitter._METAL_LINALG_RTCALLS:
              linalg_names.add(x.name)
            for a in x.args:
              if isinstance(a, ir.Var) and isinstance(a.type, BufType):
                written.add(a.uid)
                if x.name in MetalEmitter._METAL_LINALG_RTCALLS:
                  linalg_buf_uids.add(a.uid)
    stack_bufs = {
      s.var.uid: int(s.count.value)
      for s in ir.walk_stmts(loop.body)
      if isinstance(s, ir.Alloc)
      and s.stack
      and isinstance(s.count, ir.Const)
      and 1 <= int(s.count.value) <= 4096
      and s.var.uid not in linalg_buf_uids
    }
    for _uid, v in sorted(defined.items()):
      if v is loop.chunk or v is loop.start or v is loop.stop:
        continue
      if isinstance(v.type, BufType):
        if v.uid in stack_bufs:
          lines.append(f"  {em.ctype(v.type.elt)} {v.name}_d[{stack_bufs[v.uid]}];")
          continue
        raise Unsupported("it creates arrays inside the loop")
      init = "false" if v.type.kind == "b" else "0"
      lines.append(f"  {em.ctype(v.type)} {v.name} = {init};")
    if linalg_names:
      extra_helpers = []
      if "svd_tall_f32" in linalg_names:
        extra_helpers.append(runtime_c.HELPER_SVD_F32)
      if "eigh_jacobi_f32" in linalg_names:
        extra_helpers.append(runtime_c.HELPER_EIGH_F32)
      lines[0] = lines[0] + "\n".join(extra_helpers)
    lines += body
    lines.append("}")
    return KernelPlan(
            loop=loop, source="\n".join(lines), scalars=scalars, bufs=bufs, errors=em.errors,
            written={v.uid for v in bufs if v.uid in written},
        )  # fmt: skip


class _Launch(threading.local):
  def __init__(self) -> None:
    self.stack: list = []


class MetalDevice(DeviceBase):
  """The system's default Metal device (a process-wide singleton)."""

  name = "metal"
  _instance: MetalDevice | None = None
  _lock = threading.Lock()

  @classmethod
  def get(cls) -> MetalDevice:
    with cls._lock:
      if cls._instance is None:
        cls._instance = cls()
      return cls._instance

  def __init__(self) -> None:
    if sys.platform != "darwin":
      raise BackendUnavailable(
        "the Metal backend only exists on macOS; on this platform use backend='multicore' "
        "(or backend='cuda' with an NVIDIA GPU)"
      )
    try:
      import Metal
    except ImportError as e:
      raise BackendUnavailable(
        "the Metal backend needs the PyObjC Metal bindings, which are not installed. "
        'Install them with: pip install "parakeet[metal]"  (or: pip install pyobjc-framework-Metal)'
      ) from e
    self.Metal = Metal
    self.dev = Metal.MTLCreateSystemDefaultDevice()
    if self.dev is None:
      raise BackendUnavailable(
        "Metal is installed but this machine has no usable GPU device "
        "(MTLCreateSystemDefaultDevice returned nil; this happens in some virtual machines and "
        "over SSH without a GUI session). Use backend='multicore' instead."
      )
    self.queue = self.dev.newCommandQueue()
    self.device_name = str(self.dev.name())
    self._compiled_cache: dict[str, object] = {}
    self._binary_store = None
    self.profile = self._query_profile()
    super().__init__()

  def _get_binary_store(self):
    if self._binary_store is None:
      from .spec_cache import DeviceBinaryStore

      self._binary_store = DeviceBinaryStore("metal")
    return self._binary_store

  def _archive_digest(self, source: str) -> str:
    return hashlib.sha256(f"{self.device_name}|v1|{source}".encode()).hexdigest()[:24]

  def _compile_pso_with_archive(self, fn, source: str):
    """Create a Metal compute pipeline state, reusing or saving a ``MTLBinaryArchive``
    in ``user/device_bins/metal/`` when supported by the macOS Metal runtime."""
    Metal = self.Metal
    store = self._get_binary_store()
    digest = self._archive_digest(source)
    arch_path = store.path_for(digest, ext=".metalarchive")
    has_archive_api = hasattr(Metal, "MTLBinaryArchiveDescriptor") and hasattr(
      self.dev, "newBinaryArchiveWithDescriptor_error_"
    )
    if has_archive_api and hasattr(Metal, "MTLComputePipelineDescriptor"):
      try:
        from Foundation import NSURL

        desc = Metal.MTLComputePipelineDescriptor.alloc().init()
        desc.setComputeFunction_(fn)
        if arch_path.is_file() and arch_path.stat().st_size > 0:
          adesc = Metal.MTLBinaryArchiveDescriptor.alloc().init()
          adesc.setUrl_(NSURL.fileURLWithPath_(str(arch_path)))
          archive, _err = self.dev.newBinaryArchiveWithDescriptor_error_(adesc, None)
          if archive is not None:
            desc.setBinaryArchives_([archive])
            pso, _perr = self.dev.newComputePipelineStateWithDescriptor_options_reflection_error_(desc, 0, None, None)
            if pso is not None:
              from .spec_cache import _touch_if_stale

              _touch_if_stale(arch_path)
              return pso
        # Miss: build pipeline and persist archive atomically
        pso, err = self.dev.newComputePipelineStateWithFunction_error_(fn, None)
        if pso is not None:
          try:
            adesc = Metal.MTLBinaryArchiveDescriptor.alloc().init()
            archive, _err = self.dev.newBinaryArchiveWithDescriptor_error_(adesc, None)
            if archive is not None and hasattr(archive, "addComputePipelineFunctionsWithDescriptor_error_"):
              ok, _aerr = archive.addComputePipelineFunctionsWithDescriptor_error_(desc, None)
              if ok:
                arch_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = arch_path.with_suffix(f".{threading.get_ident()}.tmp")
                ok2, _serr = archive.serializeToURL_error_(NSURL.fileURLWithPath_(str(tmp)), None)
                if ok2 and tmp.is_file():
                  from . import toolchain as _tc

                  _tc._publish_file(tmp, arch_path)
                tmp.unlink(missing_ok=True)
          except Exception:  # noqa: BLE001
            pass
          return pso
      except Exception:  # noqa: BLE001
        pass
    pso, err = self.dev.newComputePipelineStateWithFunction_error_(fn, None)
    if pso is None:
      raise InternalError(f"Metal could not create a pipeline for a generated kernel: {err}")
    return pso

  def _query_profile(self) -> TargetProfile:
    Metal = self.Metal
    smem = int(getattr(self.dev, "maxThreadgroupMemoryLength", lambda: 32 * 1024)())
    mt = self.dev.maxThreadsPerThreadgroup()
    max_threads = int(mt.width) if hasattr(mt, "width") else 1024
    unified = bool(getattr(self.dev, "hasUnifiedMemory", lambda: True)())
    has_sg = False
    for fam_name in ("MTLGPUFamilyApple7", "MTLGPUFamilyMetal3"):
      fam = getattr(Metal, fam_name, None)
      if fam is not None:
        try:
          if self.dev.supportsFamily_(fam):
            has_sg = True
            break
        except Exception:  # noqa: BLE001
          pass
    mat = MatrixUnit("simdgroup_matrix", 8, 8, 8, ("float32",), ("float32",), scope="simdgroup") if has_sg else None
    mat_units = (
      (
        mat,
        MatrixUnit("simdgroup_matrix", 8, 8, 8, ("float16",), ("float32", "float16"), scope="simdgroup"),
      )
      if mat is not None
      else ()
    )
    return TargetProfile(
      kind="metal",
      name=self.device_name,
      num_compute_units=0,
      vector_width=32,
      l1_bytes=smem,
      l2_bytes=0,
      tile_bytes=config.tile_bytes,
      shared_mem_bytes=smem,
      max_threads_per_block=max_threads,
      unified_memory=unified,
      supports_float64=False,
      matrix_unit=mat,
      matrix_units=mat_units,
      prefer_interchange=False,
      optin_shared_mem_bytes=0,
      smem_bank_count=32,
      smem_bank_width_bytes=4,
      register_file_bytes_per_sm=0,
      tmem_bytes=0,
      tmem_columns=0,
      tmem_min_alloc_cols=0,
      async_copy_kind="sync",
      barrier_kind="bar_sync",
      supports_tma_store=False,
      supports_stmatrix=False,
      max_cluster_size=1,
      has_dsmem=False,
      supports_setmaxnreg=False,
      scheduler_kind="grid",
      ptx_version="",
      ptx_target="",
    )

  def planner(self, profile: TargetProfile | None = None) -> MetalPlanner:
    return MetalPlanner(self, profile or self.profile)

  # ---- kernels -----------------------------------------------------------------

  def compile(self, plan: KernelPlan):
    cached = self._compiled_cache.get(plan.source)
    if cached is not None:
      return cached
    Metal = self.Metal
    opts = Metal.MTLCompileOptions.alloc().init()
    if hasattr(opts, "setMathMode_") and hasattr(Metal, "MTLMathModeSafe"):
      opts.setMathMode_(Metal.MTLMathModeSafe)
    else:
      opts.setFastMathEnabled_(False)
    lib, err = self.dev.newLibraryWithSource_options_error_(plan.source, opts, None)
    if lib is None:
      raise InternalError(f"Metal rejected a generated kernel:\n{err}\n--- kernel source ---\n{plan.source}")
    fn = lib.newFunctionWithName_("parakeet_kernel")
    pso = self._compile_pso_with_archive(fn, plan.source)
    self._compiled_cache[plan.source] = pso
    return pso

  def compile_module(self, plans: list[KernelPlan]) -> None:
    """Compile all unique uncompiled Metal kernels of a module in ONE Metal
    library invocation."""
    todo: list[KernelPlan] = []
    seen_src: set[str] = set()
    for p in plans:
      if p.compiled is not None:
        continue
      cached = self._compiled_cache.get(p.source)
      if cached is not None:
        p.compiled = cached
        continue
      if p.source not in seen_src:
        seen_src.add(p.source)
        todo.append(p)
    if len(todo) <= 1:
      for p in todo:
        p.compiled = self.compile(p)
      return
    marker = "struct parakeet_args {"
    needs_sg = any("#include <metal_simdgroup_matrix>" in p.source for p in todo)
    hdr = (
      PRELUDE.replace("#include <metal_stdlib>", "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>", 1)
      if needs_sg
      else PRELUDE
    )
    parts: list[str] = [hdr]
    ok = True
    for idx, p in enumerate(todo):
      pos = p.source.find(marker)
      if pos < 0:
        ok = False
        break
      body = (
        p.source[pos:]
        .replace("parakeet_args", f"parakeet_args_{idx}")
        .replace("parakeet_kernel", f"parakeet_kernel_{idx}", 1)
      )
      parts.append(body)
    if not ok:
      for p in todo:
        p.compiled = self.compile(p)
      return
    Metal = self.Metal
    opts = Metal.MTLCompileOptions.alloc().init()
    if hasattr(opts, "setMathMode_") and hasattr(Metal, "MTLMathModeSafe"):
      opts.setMathMode_(Metal.MTLMathModeSafe)
    else:
      opts.setFastMathEnabled_(False)
    lib, err = self.dev.newLibraryWithSource_options_error_("\n".join(parts), opts, None)
    if lib is None:
      for p in todo:
        p.compiled = self.compile(p)
      return
    for idx, p in enumerate(todo):
      fn = lib.newFunctionWithName_(f"parakeet_kernel_{idx}")
      pso, err = self.dev.newComputePipelineStateWithFunction_error_(fn, None)
      if pso is None:
        raise InternalError(f"Metal could not create a pipeline for a generated kernel: {err}")
      self._compiled_cache[p.source] = pso
      p.compiled = pso
    for p in plans:
      if p.compiled is None:
        p.compiled = self._compiled_cache.get(p.source)

  def _buffer(self, addr: int, nbytes: int, shared: bool):
    """A Metal buffer for host memory: zero-copy when page aligned."""
    Metal = self.Metal
    opts = Metal.MTLResourceStorageModeShared
    length = max(nbytes, 16)
    if shared and addr % runtime_c.PAGE == 0 and nbytes % runtime_c.PAGE == 0 and nbytes > 0:
      mem = (ctypes.c_char * nbytes).from_address(addr)
      buf = self.dev.newBufferWithBytesNoCopy_length_options_deallocator_(mem, nbytes, opts, None)
      if buf is not None:
        return buf, True
    if nbytes >= length:
      mem = (ctypes.c_char * nbytes).from_address(addr)
      buf = self.dev.newBufferWithBytes_length_options_(mem, length, opts)
    else:
      buf = self.dev.newBufferWithLength_options_(length, opts)
    if buf is None:
      raise MemoryError(f"Metal could not allocate a {length}-byte buffer")
    if 0 < nbytes < length:  # smaller than the smallest buffer: copy what there is
      ctypes.memmove(self._address(buf), addr, nbytes)
    return buf, False

  def upload(self, addr: int, nbytes: int, external: bool, untouched: int = 0):
    if untouched == 4 and nbytes > 0:
      ctypes.memset(addr, 0, nbytes)
    return self._buffer(addr, nbytes, shared=not external)

  def download(self, dev, addr: int, nbytes: int) -> None:
    buf, zero_copy = dev
    if not zero_copy:
      ctypes.memmove(addr, self._address(buf), nbytes)

  def run(self, plan: KernelPlan, ctx_addr: int, total: int, nchunks: int) -> None:
    if plan.compiled is None:
      if self._state.stack:
        mod_plans = [k.device for k in self._state.stack[-1].spec.module.kernels if k.device is not None]
        self.compile_module(mod_plans)
      if plan.compiled is None:
        plan.compiled = self.compile(plan)
    pso = plan.compiled
    Metal = self.Metal
    ctx = plan.host_struct.from_address(ctx_addr)
    tiled_meta = plan.extra.get("tiled")
    if tiled_meta is not None:
      num_blocks = tiled_num_blocks(tiled_meta, ctx)
      if num_blocks <= 0:
        return
      n, csize = num_blocks, 1
    else:
      if plan.loop.kind == "map":
        n = min(total, 1 << 22)  # one GPU thread per element when possible
      else:
        n = nchunks
      csize = -(-total // n)
      n = -(-total // csize)
    args = plan.arg_struct()
    args.total, args.csize = total, csize
    for v in plan.scalars:
      setattr(args, v.name, getattr(ctx, v.name))
    arg_buf = self.dev.newBufferWithBytes_length_options_(
      bytes(args), ctypes.sizeof(args), Metal.MTLResourceStorageModeShared
    )
    flag_buf = self.dev.newBufferWithLength_options_(16, Metal.MTLResourceStorageModeShared)
    info_buf = self.dev.newBufferWithLength_options_(64, Metal.MTLResourceStorageModeShared)
    ctypes.memset(self._address(flag_buf), 0, 16)

    # one Metal buffer per group of overlapping host ranges (see merge_regions)
    pks = [_PkBuf.from_address(getattr(ctx, v.name)) for v in plan.bufs]
    regions, where = merge_regions([(pk.data or 0, pk.nbytes) for pk in pks])
    external = [False] * len(regions)
    written = set()
    for v, pk, (r, _) in zip(plan.bufs, pks, where):
      external[r] = external[r] or bool(pk.flags & 1)
      if v.uid in plan.written:
        written.add(r)
    device_bufs = self.acquire(regions, written, external, untouched_regions(pks, where, len(regions)))
    bound = [(device_bufs[r][0], off) for r, off in where]

    cb = self.queue.commandBuffer()
    enc = cb.computeCommandEncoder()
    enc.setComputePipelineState_(pso)
    for k, (b, off) in enumerate([(arg_buf, 0), (flag_buf, 0), (info_buf, 0), *bound]):
      enc.setBuffer_offset_atIndex_(b, off, k)
    if tiled_meta is not None:
      tpg = int(tiled_meta.get("threads", BLOCK_THREADS))
      enc.dispatchThreadgroups_threadsPerThreadgroup_(Metal.MTLSizeMake(n, 1, 1), Metal.MTLSizeMake(tpg, 1, 1))
    else:
      width = min(int(pso.maxTotalThreadsPerThreadgroup()), n)
      enc.dispatchThreads_threadsPerThreadgroup_(Metal.MTLSizeMake(n, 1, 1), Metal.MTLSizeMake(max(width, 1), 1, 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if cb.error() is not None:
      raise RuntimeError(f"Metal failed to run a kernel: {cb.error()}")
    flag = ctypes.c_int32.from_address(self._address(flag_buf)).value
    if flag:
      info = (ctypes.c_int64 * 4).from_address(self._address(info_buf))
      raise make_runtime_error(plan.errors[flag - 1], list(info))

  @staticmethod
  def _address(buf) -> int:
    contents = buf.contents()
    # PyObjC hands back an objc.varlist; its buffer view gives the address
    view = contents.as_buffer(1)
    return ctypes.addressof(ctypes.c_char.from_buffer(view))


class _PkBuf(ctypes.Structure):
  _fields_ = [
    ("data", ctypes.c_void_p),
    ("nbytes", ctypes.c_int64),
    ("refcount", ctypes.c_int64),
    ("flags", ctypes.c_int64),
  ]


_ = (config, used_vars, ctype_of)
